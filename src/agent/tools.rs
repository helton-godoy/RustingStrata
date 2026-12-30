//! Production tool suite for the local coding agent:
//! - Safe filesystem CRUD + multi-hunk atomic edits + ripgrep/RepoMap navigation
//! - Complete Git & sibling worktree lifecycle (create, switch, list, diff, remove, optional commit)
//! - Lightweight isolated OS execution (`bwrap` auto-probe -> process-group fallback) + persistent build cache
//! - Managed background web services (`start`/`status`/`logs`/`stop`) + HTTP API probe client
//! - Autonomous web search (SearXNG / DuckDuckGo HTML fallback) + SSRF-hardened `web_fetch`
//! - Native MCP (`mcp::Hub`) tool schema export & dispatch

use super::memory::write_atomic_private;
use super::{checks, now_unix, repomap, shorten, valid_name};
use anyhow::{Context, Result, bail, ensure};
use rusting_strata::{mcp, sandbox};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::net::{IpAddr, ToSocketAddrs};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const MAX_TOOL_OUTPUT: usize = 12_000;
const MAX_READ_FILE_BYTES: u64 = 2 << 20;
const MAX_CMD_OUTPUT_BYTES: usize = 64 << 10;
const MAX_FETCH_BYTES: usize = 512 * 1024;
const DEFAULT_CMD_TIMEOUT_SECS: u64 = 60;
const MAX_CMD_TIMEOUT_SECS: u64 = 300;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum ExecMode {
    /// Probe `bwrap` namespaces once; use bwrap if supported, or fail closed unless `--exec-mode local` is explicitly passed.
    Auto,
    /// Require Bubblewrap (`bwrap`) filesystem/namespace isolation.
    Bwrap,
    /// Run offline project checks with a read-only workspace and temporary output.
    ProjectChecks,
    /// Supervised host execution in isolated process group with sanitized environment.
    Local,
    /// Disposable offline Docker container via `sandbox::agent_test`.
    Docker,
    /// Disable command and web service execution.
    Off,
}

#[derive(Debug)]
pub struct OutcomeUnknown;
impl std::fmt::Display for OutcomeUnknown {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the external operation may have taken effect before failure or timeout")
    }
}
impl std::error::Error for OutcomeUnknown {}

pub struct ManagedService {
    pub name: String,
    pub command: String,
    pub port: u16,
    pub child: Child,
    pub pgid: u32,
    pub log_path: PathBuf,
    pub started_at: Instant,
}

#[derive(Default)]
pub struct ServiceManager {
    pub services: BTreeMap<String, ManagedService>,
}

impl Drop for ServiceManager {
    fn drop(&mut self) {
        self.stop_all();
    }
}

impl ServiceManager {
    pub fn stop_all(&mut self) {
        let keys: Vec<String> = self.services.keys().cloned().collect();
        for name in keys {
            let _ = self.stop(&name);
        }
    }

    pub fn start(
        &mut self,
        root: &Path,
        name: &str,
        command: &str,
        port: u16,
        health_path: &str,
        startup_secs: u64,
    ) -> Result<Value> {
        ensure!(valid_name(name), "invalid service name {name:?}");
        ensure!(port >= 1024, "service port must be unprivileged (>= 1024)");
        ensure!(!command.trim().is_empty() && command.len() <= 8000, "invalid service command");
        ensure!(!is_catastrophic_command(command), "blocked potentially destructive command");
        ensure!(
            health_path.starts_with('/') && !health_path.starts_with("//") && health_path.len() <= 512,
            "invalid health_path"
        );
        if self.services.contains_key(name) {
            self.stop(name)?;
        }

        let log_path = std::env::temp_dir().join(format!(
            "strata-svc-{}-{name}-{}.log",
            std::process::id(),
            now_unix()
        ));
        let log_file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_path)?;
        let err_file = log_file.try_clone()?;

        let cache_dir = build_cache_dir()?;
        let mut cmd = Command::new("/bin/bash");
        cmd.arg("-lc").arg(command).current_dir(root);
        sanitize_child_env(&mut cmd, &cache_dir);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(err_file));
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }

        let mut child = cmd.spawn().with_context(|| format!("failed to start service {name}"))?;
        let pgid = child.id();

        let wait_secs = startup_secs.clamp(1, 30);
        let deadline = Instant::now() + Duration::from_secs(wait_secs);
        let client: ureq::Agent = ureq::Agent::config_builder()
            .proxy(None)
            .max_redirects(0)
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(2)))
            .build()
            .into();
        let probe_url = format!("http://127.0.0.1:{port}{health_path}");
        let mut ready = false;
        let mut last_status = None;
        let mut exited_early = None;

        while Instant::now() < deadline {
            if let Ok(Some(st)) = child.try_wait() {
                exited_early = Some(st.code());
                break;
            }
            match client.get(&probe_url).call() {
                Ok(resp) => {
                    last_status = Some(resp.status().as_u16());
                    ready = true;
                    break;
                }
                Err(_) => std::thread::sleep(Duration::from_millis(200)),
            }
        }

        if let Some(code) = exited_early {
            let tail = read_log_tail(&log_path, 60);
            let _ = fs::remove_file(&log_path);
            bail!("service {name} exited immediately with status {code:?}\nlogs:\n{tail}");
        }

        let tail = read_log_tail(&log_path, 40);
        self.services.insert(
            name.to_string(),
            ManagedService {
                name: name.to_string(),
                command: command.to_string(),
                port,
                child,
                pgid,
                log_path,
                started_at: Instant::now(),
            },
        );

        Ok(json!({
            "service": name,
            "pid": pgid,
            "port": port,
            "ready": ready,
            "health_url": probe_url,
            "health_status": last_status,
            "logs_tail": tail,
        }))
    }

    pub fn status(&mut self, name: Option<&str>) -> Value {
        let names: Vec<String> = match name {
            Some(n) => vec![n.to_string()],
            None => self.services.keys().cloned().collect(),
        };
        let mut items = Vec::new();
        for n in names {
            if let Some(svc) = self.services.get_mut(&n) {
                let exit = svc.child.try_wait().ok().flatten().map(|s| s.code());
                items.push(json!({
                    "name": svc.name,
                    "command": shorten(&svc.command, 80),
                    "port": svc.port,
                    "pid": svc.pgid,
                    "running": exit.is_none(),
                    "exit_code": exit,
                    "uptime_secs": svc.started_at.elapsed().as_secs(),
                }));
            } else {
                items.push(json!({"name": n, "running": false, "missing": true}));
            }
        }
        json!({"services": items})
    }

    pub fn logs(&self, name: &str, lines: usize) -> Result<Value> {
        let svc = self
            .services
            .get(name)
            .with_context(|| format!("unknown service {name:?}"))?;
        let text = read_log_tail(&svc.log_path, lines.clamp(1, 300));
        Ok(json!({"service": name, "port": svc.port, "logs": text}))
    }

    pub fn stop(&mut self, name: &str) -> Result<Value> {
        let mut svc = self
            .services
            .remove(name)
            .with_context(|| format!("unknown service {name:?}"))?;
        terminate_process_group(&mut svc.child, svc.pgid);
        let tail = read_log_tail(&svc.log_path, 40);
        let _ = fs::remove_file(&svc.log_path);
        Ok(json!({"service": name, "stopped": true, "final_logs_tail": tail}))
    }
}

fn read_log_tail(path: &Path, lines: usize) -> String {
    let Ok(bytes) = fs::read(path) else {
        return String::new();
    };
    let s = String::from_utf8_lossy(&bytes);
    let collected: Vec<&str> = s.lines().collect();
    let start = collected.len().saturating_sub(lines);
    shorten(&collected[start..].join("\n"), 4000)
}

fn terminate_process_group(child: &mut Child, pgid: u32) {
    if child.try_wait().ok().flatten().is_some() {
        return;
    }
    #[cfg(unix)]
    {
        let _ = Command::new("kill")
            .args(["-TERM", &format!("-{pgid}")])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        for _ in 0..10 {
            if child.try_wait().ok().flatten().is_some() {
                return;
            }
            std::thread::sleep(Duration::from_millis(30));
        }
        let _ = Command::new("kill")
            .args(["-KILL", &format!("-{pgid}")])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

pub struct McpToolEntry {
    pub qualified_name: String,
    pub server: String,
    pub tool: String,
    pub description: String,
    pub input_schema: Value,
}

pub struct ToolContext {
    pub primary_root: PathBuf,
    pub active_root: PathBuf,
    pub active_worktree: String,
    pub active_branch: String,
    pub root_lock: Option<File>,
    pub allow_write: bool,
    pub allow_run: bool,
    pub allow_web: bool,
    pub allow_git_write: bool,
    pub exec_mode: ExecMode,
    pub bwrap_ok: Option<bool>,
    pub services: ServiceManager,
    pub mcp_hub: Option<Arc<mcp::Hub>>,
    pub mcp_tools: Vec<McpToolEntry>,
}

impl ToolContext {
    pub fn new(
        primary_root: PathBuf,
        active_root: PathBuf,
        root_lock: Option<File>,
        allow_write: bool,
        allow_run: bool,
        allow_web: bool,
        allow_git_write: bool,
        exec_mode: ExecMode,
        mcp_hub: Option<Arc<mcp::Hub>>,
    ) -> Self {
        let mut mcp_tools = Vec::new();
        if let Some(hub) = &mcp_hub {
            let listed = hub.list(false);
            if let Some(servers) = listed["servers"].as_array() {
                for srv in servers {
                    let Some(sname) = srv["name"].as_str() else { continue };
                    if let Some(tools) = srv["tools"].as_array() {
                        for t in tools {
                            let Some(tname) = t["name"].as_str() else { continue };
                            let qualified_name = format!(
                                "mcp__{}__{}",
                                sanitize_ident(sname),
                                sanitize_ident(tname)
                            );
                            let desc = t["description"].as_str().unwrap_or("External MCP tool").to_string();
                            let schema = if t["inputSchema"].is_object() {
                                t["inputSchema"].clone()
                            } else {
                                json!({"type": "object", "properties": {}})
                            };
                            mcp_tools.push(McpToolEntry {
                                qualified_name,
                                server: sname.to_string(),
                                tool: tname.to_string(),
                                description: desc,
                                input_schema: schema,
                            });
                        }
                    }
                }
            }
        }
        let branch = git_current_branch(&active_root).unwrap_or_default();
        let active_worktree = if active_root == primary_root {
            String::new()
        } else {
            active_root
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("worktree")
                .to_string()
        };
        Self {
            primary_root,
            active_root,
            active_worktree,
            active_branch: branch,
            root_lock,
            allow_write,
            allow_run,
            allow_web,
            allow_git_write,
            exec_mode,
            bwrap_ok: None,
            services: ServiceManager::default(),
            mcp_hub,
            mcp_tools,
        }
    }

    pub fn is_external_side_effect(name: &str) -> bool {
        matches!(
            name,
            "write_file"
                | "edit_file"
                | "delete_or_move"
                | "worktree_manage"
                | "git_commit"
                | "git_rollback"
                | "web_search"
                | "web_fetch"
        ) || name.starts_with("mcp__")
    }

    /// Exports OpenAI function-calling schemas aligned with active permissions.
    pub fn tool_schemas(&self) -> Vec<Value> {
        let fn_def = |name: &str, description: &str, parameters: Value| {
            json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                }
            })
        };

        let mut defs = vec![
            fn_def(
                "plan_update",
                "Create or patch the dependency-aware plan (1..=24 steps). For existing steps send only id and changed fields. Other steps and fields stay in the plan. Done requires successful tool evidence and completed dependencies.",
                json!({
                    "type": "object",
                    "properties": {
                        "replace": {"type": "boolean", "description": "Replace the entire DAG only when intentionally replanning."},
                        "steps": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "title": {"type": "string"},
                                    "phase": {"type": "string", "enum": ["explore", "plan", "implement", "verify", "review"]},
                                    "depends_on": {"type": "array", "items": {"type": "string"}},
                                    "acceptance": {"type": "string"},
                                    "status": {"type": "string", "enum": ["pending", "in_progress", "done", "blocked", "failed"]},
                                    "evidence": {"type": "array", "items": {"type": "integer"}}
                                },
                                "required": ["id"]
                            }
                        }
                    },
                    "required": ["steps"]
                }),
            ),
            fn_def(
                "plan_reflect",
                "Record a concise Reflexion self-critique when a step fails or changes direction.",
                json!({
                    "type": "object",
                    "properties": {
                        "step_id": {"type": "string"},
                        "critique": {"type": "string"},
                        "mark_failed": {"type": "boolean"}
                    },
                    "required": ["step_id", "critique"]
                }),
            ),
            fn_def(
                "memory_save",
                "Save durable repository knowledge (linked to files for stale detection) or an episodic decision.",
                json!({
                    "type": "object",
                    "properties": {
                        "tier": {"type": "string", "enum": ["project", "episodic"]},
                        "key": {"type": "string"},
                        "category": {"type": "string"},
                        "text": {"type": "string"},
                        "files": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["key", "text"]
                }),
            ),
            fn_def(
                "memory_search",
                "Search project facts, episodic decisions/failures, and prior tool evidence with code-aware BM25.",
                json!({
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer"}
                    },
                    "required": ["query"]
                }),
            ),
            fn_def(
                "review_work",
                "Run an automated internal review of modified files (secrets, conflict markers, HTML/JS DOM refs) and record findings before finishing.",
                json!({
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string"},
                        "findings": {"type": "array", "items": {"type": "string"}},
                        "files": {"type": "array", "items": {"type": "string"}}
                    }
                }),
            ),
            fn_def(
                "finish",
                "Finish the task cleanly once all plan steps are done/blocked, edits are validated, and review_work passes.",
                json!({
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string"}
                    },
                    "required": ["summary"]
                }),
            ),
            fn_def(
                "list_dir",
                "List files and folders inside the active workspace relative path.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "depth": {"type": "integer"}
                    }
                }),
            ),
            fn_def(
                "read_file",
                "Read a 1-based line range from a workspace file (max 300 lines per call).",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"}
                    },
                    "required": ["path"]
                }),
            ),
            fn_def(
                "search_files",
                "Search code in workspace using literal text or regex with line numbers.",
                json!({
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "path": {"type": "string"},
                        "glob": {"type": "string"},
                        "regex": {"type": "boolean"}
                    },
                    "required": ["pattern"]
                }),
            ),
            fn_def(
                "repo_map",
                "Generate a compact ranked symbol map of repository definitions and callers.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "query": {"type": "string"},
                        "max_chars": {"type": "integer"}
                    }
                }),
            ),
            fn_def(
                "git_inspect",
                "Inspect Git state: status, diff, log, show, blame, or branches.",
                json!({
                    "type": "object",
                    "properties": {
                        "op": {"type": "string", "enum": ["status", "diff", "log", "show", "blame", "branches"]},
                        "target": {"type": "string"},
                        "lines": {"type": "integer"}
                    },
                    "required": ["op"]
                }),
            ),
            fn_def(
                "sys_info",
                "Inspect host hardware, RAM/VRAM, NVMe disk usage, listening ports, or top processes.",
                json!({
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "enum": ["hardware", "disk", "ports", "processes"]}
                    },
                    "required": ["kind"]
                }),
            ),
        ];

        if self.allow_write {
            defs.push(fn_def(
                "edit_file",
                "Apply one or more unique exact text replacements atomically to a file.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "edits": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "old_text": {"type": "string"},
                                    "new_text": {"type": "string"}
                                },
                                "required": ["old_text", "new_text"]
                            }
                        }
                    },
                    "required": ["path", "edits"]
                }),
            ));
            defs.push(fn_def(
                "write_file",
                "Create a new file or overwrite an existing file when overwrite=true.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                        "overwrite": {"type": "boolean"}
                    },
                    "required": ["path", "content"]
                }),
            ));
            defs.push(fn_def(
                "delete_or_move",
                "Delete a file (when dest is omitted) or move/rename a file within the workspace.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "dest": {"type": "string"}
                    },
                    "required": ["path"]
                }),
            ));
            defs.push(fn_def(
                "worktree_manage",
                "Manage isolated sibling Git worktrees: create (optionally switch), switch, list, diff, or remove.",
                json!({
                    "type": "object",
                    "properties": {
                        "op": {"type": "string", "enum": ["create", "switch", "list", "diff", "remove"]},
                        "name": {"type": "string"},
                        "base": {"type": "string"},
                        "switch": {"type": "boolean"},
                        "force": {"type": "boolean"}
                    },
                    "required": ["op"]
                }),
            ));
        }

        if self.allow_git_write {
            defs.push(fn_def(
                "git_commit",
                "Create a local Git commit in the active repository/worktree (never pushes).",
                json!({
                    "type": "object",
                    "properties": {
                        "message": {"type": "string"},
                        "paths": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["message"]
                }),
            ));
            defs.push(fn_def(
                "git_rollback",
                "List local checkpoints or safely revert a file/commit without destructive reset (never pushes).",
                json!({
                    "type": "object",
                    "properties": {
                        "op": {"type": "string", "enum": ["list_checkpoints", "restore_file", "revert_commit"]},
                        "target": {"type": "string"},
                        "path": {"type": "string"}
                    },
                    "required": ["op"]
                }),
            ));
        }

        if self.allow_run && self.exec_mode != ExecMode::Off {
            defs.push(fn_def(
                "check_project",
                "Run the project's real test suite and return counted tests and concise diagnostics. Defaults to test. Use this after code edits. Build, lint and format checks are separate actions.",
                json!({
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["test", "check", "build", "lint", "format"]},
                        "cwd": {"type": "string", "description": "Project directory relative to the workspace. Defaults to the root."},
                        "ecosystem": {"type": "string", "enum": ["rust", "node", "python", "go", "cmake"]}
                    }
                }),
            ));
            defs.push(fn_def(
                "run_cmd",
                if self.exec_mode == ExecMode::ProjectChecks {
                    "Run an offline build, test or linter. The project is read-only; write generated files under /tmp. Only system-installed runtimes and project dependencies are visible. Each command starts a fresh sandbox."
                } else {
                    "Run a build, test, linter, or shell command in supervised execution with persistent build cache."
                },
                json!({
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "cwd": {"type": "string"},
                        "timeout_secs": {"type": "integer"},
                        "network": {"type": "boolean"}
                    },
                    "required": ["command"]
                }),
            ));
        }
        if self.allow_run && !matches!(self.exec_mode, ExecMode::Off | ExecMode::ProjectChecks) {
            defs.push(fn_def(
                "web_service",
                "Start, inspect, read live logs of, or stop a background local HTTP/web service.",
                json!({
                    "type": "object",
                    "properties": {
                        "op": {"type": "string", "enum": ["start", "status", "logs", "stop", "list"]},
                        "name": {"type": "string"},
                        "command": {"type": "string"},
                        "port": {"type": "integer"},
                        "health_path": {"type": "string"},
                        "startup_secs": {"type": "integer"},
                        "lines": {"type": "integer"}
                    },
                    "required": ["op"]
                }),
            ));
            defs.push(fn_def(
                "http_request",
                "Send an HTTP request (GET/POST/PUT/PATCH/DELETE/HEAD) to inspect local services or APIs.",
                json!({
                    "type": "object",
                    "properties": {
                        "method": {"type": "string", "enum": ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"]},
                        "url": {"type": "string"},
                        "headers": {"type": "object"},
                        "body": {"type": "string"},
                        "expect_status": {"type": "integer"}
                    },
                    "required": ["method", "url"]
                }),
            ));
        }

        if self.allow_web {
            defs.push(fn_def(
                "web_search",
                "Search public technical docs/web via SearXNG or DuckDuckGo HTML fallback.",
                json!({
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"}
                    },
                    "required": ["query"]
                }),
            ));
            defs.push(fn_def(
                "web_fetch",
                "Fetch a public http(s) documentation page and extract readable text (SSRF-protected).",
                json!({
                    "type": "object",
                    "properties": {
                        "url": {"type": "string"},
                        "max_chars": {"type": "integer"}
                    },
                    "required": ["url"]
                }),
            ));
        }

        for m in &self.mcp_tools {
            defs.push(fn_def(&m.qualified_name, &m.description, m.input_schema.clone()));
        }

        defs
    }

    pub fn execute_external(&mut self, name: &str, args: &Value) -> Result<(String, String)> {
        if name.starts_with("mcp__") {
            let entry = self
                .mcp_tools
                .iter()
                .find(|t| t.qualified_name == name)
                .with_context(|| format!("unknown MCP tool {name:?}"))?;
            let hub = self.mcp_hub.as_ref().context("MCP hub is not configured")?;
            let res = hub.call(&entry.server, &entry.tool, args.clone())?;
            return Ok((name.to_string(), shorten(&res.to_string(), MAX_TOOL_OUTPUT)));
        }

        match name {
            "list_dir" => {
                let rel = args["path"].as_str().unwrap_or(".");
                let depth = args["depth"].as_u64().unwrap_or(2).clamp(1, 3) as usize;
                let out = list_dir(&self.active_root, rel, depth)?;
                Ok((rel.to_string(), shorten(&out, MAX_TOOL_OUTPUT)))
            }
            "read_file" => {
                let rel = req_str(args, "path")?;
                let start = args["start_line"].as_u64().unwrap_or(1).max(1) as usize;
                let end = args["end_line"]
                    .as_u64()
                    .map(|n| n as usize)
                    .unwrap_or_else(|| start + 199);
                let out = read_file_range(&self.active_root, rel, start, end)?;
                Ok((rel.to_string(), out))
            }
            "search_files" => {
                let pat = req_str(args, "pattern")?;
                let rel = args["path"].as_str().unwrap_or(".");
                let glob = args["glob"].as_str();
                let regex = args["regex"].as_bool().unwrap_or(false);
                let out = search_files(&self.active_root, pat, rel, glob, regex)?;
                Ok((rel.to_string(), shorten(&out, MAX_TOOL_OUTPUT)))
            }
            "repo_map" => {
                let rel = args["path"].as_str();
                let q = args["query"].as_str();
                let max_chars = args["max_chars"].as_u64().unwrap_or(4000) as usize;
                let out = repomap::generate_repo_map(&self.active_root, rel, q, &[], max_chars)?;
                Ok((rel.unwrap_or(".").to_string(), out))
            }
            "git_inspect" => {
                let op = req_str(args, "op")?;
                let target = args["target"].as_str();
                let lines = args["lines"].as_u64().unwrap_or(30) as usize;
                let out = git_inspect(&self.active_root, op, target, lines)?;
                Ok((target.unwrap_or(op).to_string(), shorten(&out, MAX_TOOL_OUTPUT)))
            }
            "sys_info" => {
                let kind = req_str(args, "kind")?;
                let out = collect_sys_info(&self.active_root, kind)?;
                Ok((kind.to_string(), shorten(&out, MAX_TOOL_OUTPUT)))
            }
            "edit_file" => {
                ensure!(self.allow_write, "permission denied: edit_file requires --allow-write");
                let rel = req_str(args, "path")?;
                let edits = args["edits"].as_array().context("edits must be an array")?;
                let out = edit_file_multi(&self.active_root, rel, edits)?;
                Ok((rel.to_string(), out))
            }
            "write_file" => {
                ensure!(self.allow_write, "permission denied: write_file requires --allow-write");
                let rel = req_str(args, "path")?;
                let content = args["content"].as_str().context("missing string content")?;
                let overwrite = args["overwrite"].as_bool().unwrap_or(false);
                let out = write_file_safe(&self.active_root, rel, content, overwrite)?;
                Ok((rel.to_string(), out))
            }
            "delete_or_move" => {
                ensure!(self.allow_write, "permission denied: delete_or_move requires --allow-write");
                let rel = req_str(args, "path")?;
                let dest = args["dest"].as_str();
                let out = delete_or_move_safe(&self.active_root, rel, dest)?;
                Ok((rel.to_string(), out))
            }
            "worktree_manage" => {
                ensure!(self.allow_write, "permission denied: worktree_manage requires --allow-write");
                let op = req_str(args, "op")?;
                let out = self.manage_worktree(op, args)?;
                Ok((op.to_string(), shorten(&out, MAX_TOOL_OUTPUT)))
            }
            "git_commit" => {
                ensure!(self.allow_git_write, "permission denied: git_commit requires --allow-git-write");
                let msg = req_str(args, "message")?;
                let paths: Vec<String> = args["paths"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect();
                let out = git_commit(&self.active_root, msg, &paths)?;
                Ok(("commit".to_string(), out))
            }
            "git_rollback" => {
                ensure!(self.allow_git_write, "permission denied: git_rollback requires --allow-git-write");
                let op = req_str(args, "op")?;
                let target = args["target"].as_str();
                let path = args["path"].as_str();
                let out = git_rollback(&self.active_root, op, target, path)?;
                Ok((op.to_string(), out))
            }
            "check_project" => {
                let action = args["action"].as_str().unwrap_or("test");
                let cwd = args["cwd"].as_str().unwrap_or(".");
                let report = self.check_project(cwd, action, args["ecosystem"].as_str())?;
                Ok((format!("{cwd} {action}"), serde_json::to_string(&report)?))
            }
            "run_cmd" => {
                ensure!(
                    self.allow_run && self.exec_mode != ExecMode::Off,
                    "permission denied: run_cmd requires --allow-run"
                );
                let cmd_str = req_str(args, "command")?;
                let cwd_rel = args["cwd"].as_str().unwrap_or(".");
                let timeout = args["timeout_secs"]
                    .as_u64()
                    .unwrap_or(DEFAULT_CMD_TIMEOUT_SECS)
                    .clamp(1, MAX_CMD_TIMEOUT_SECS);
                let network = args["network"].as_bool().unwrap_or(false);
                let out = self.run_command(cmd_str, cwd_rel, timeout, network)?;
                Ok((shorten(cmd_str, 64), out))
            }
            "web_service" => {
                ensure!(
                    self.allow_run && !matches!(self.exec_mode, ExecMode::Off | ExecMode::ProjectChecks),
                    "permission denied: web_service requires host service permission"
                );
                let op = req_str(args, "op")?;
                let out = match op {
                    "start" => {
                        let svc_name = req_str(args, "name")?;
                        let command = req_str(args, "command")?;
                        let port = args["port"].as_u64().context("missing port")?;
                        ensure!((1024..=65535).contains(&port), "invalid unprivileged port");
                        let health_path = args["health_path"].as_str().unwrap_or("/");
                        let startup_secs = args["startup_secs"].as_u64().unwrap_or(10);
                        self.services.start(
                            &self.active_root,
                            svc_name,
                            command,
                            port as u16,
                            health_path,
                            startup_secs,
                        )?
                    }
                    "status" | "list" => self.services.status(args["name"].as_str()),
                    "logs" => {
                        let svc_name = req_str(args, "name")?;
                        let lines = args["lines"].as_u64().unwrap_or(80) as usize;
                        self.services.logs(svc_name, lines)?
                    }
                    "stop" => {
                        let svc_name = req_str(args, "name")?;
                        self.services.stop(svc_name)?
                    }
                    _ => bail!("unknown web_service op {op:?}"),
                };
                Ok((op.to_string(), shorten(&out.to_string(), MAX_TOOL_OUTPUT)))
            }
            "http_request" => {
                ensure!(self.allow_run && self.exec_mode != ExecMode::ProjectChecks,
                    "permission denied: http_request requires host HTTP permission");
                let method = req_str(args, "method")?;
                let url = req_str(args, "url")?;
                let expect = args["expect_status"].as_u64().map(|n| n as u16);
                let body = args["body"].as_str();
                let headers = &args["headers"];
                let out = execute_http_request(method, url, headers, body, expect, self.allow_web)?;
                Ok((url.to_string(), shorten(&out, MAX_TOOL_OUTPUT)))
            }
            "web_search" => {
                ensure!(self.allow_web, "permission denied: web_search requires --allow-web");
                let query = req_str(args, "query")?;
                let limit = args["limit"].as_u64().unwrap_or(5).clamp(1, 10) as usize;
                let out = web_search(query, limit)?;
                Ok((query.to_string(), shorten(&out, MAX_TOOL_OUTPUT)))
            }
            "web_fetch" => {
                ensure!(self.allow_web, "permission denied: web_fetch requires --allow-web");
                let url = req_str(args, "url")?;
                let max_chars = args["max_chars"].as_u64().unwrap_or(8000) as usize;
                let out = web_fetch(url, max_chars.clamp(500, MAX_TOOL_OUTPUT))?;
                Ok((url.to_string(), shorten(&out, MAX_TOOL_OUTPUT)))
            }
            _ => bail!("unknown tool {name:?}"),
        }
    }

    fn manage_worktree(&mut self, op: &str, args: &Value) -> Result<String> {
        match op {
            "list" => git_exec(&self.primary_root, &["worktree", "list", "--porcelain"]),
            "create" => {
                let name = req_str(args, "name")?;
                ensure!(valid_name(name), "invalid worktree name {name:?}");
                let base = args["base"].as_str().unwrap_or("HEAD");
                let should_switch = args["switch"].as_bool().unwrap_or(true);
                let folder = self
                    .primary_root
                    .file_name()
                    .and_then(|s| s.to_str())
                    .context("expected UTF-8 repository directory name")?;
                let dest = self.primary_root.with_file_name(format!("{folder}-strata-{name}"));
                ensure!(dest.symlink_metadata().is_err(), "worktree path {} already exists", dest.display());
                let branch = format!("strata/{name}");
                let dest_str = dest.to_str().context("non UTF-8 destination path")?;
                git_exec(
                    &self.primary_root,
                    &["worktree", "add", "-b", &branch, dest_str, base],
                )?;
                let canon = fs::canonicalize(&dest).unwrap_or(dest);
                if should_switch {
                    self.switch_active_root(&canon, name.to_string(), branch.clone())?;
                }
                Ok(json!({
                    "created": canon,
                    "branch": branch,
                    "switched": should_switch,
                    "active_root": self.active_root,
                })
                .to_string())
            }
            "switch" => {
                let name = args["name"].as_str().unwrap_or("");
                if name.is_empty() || name == "main" || name == "primary" {
                    let branch = git_current_branch(&self.primary_root).unwrap_or_default();
                    let target = self.primary_root.clone();
                    self.switch_active_root(&target, String::new(), branch)?;
                    return Ok(json!({"active_root": self.active_root, "branch": self.active_branch, "worktree": "primary"}).to_string());
                }
                ensure!(valid_name(name), "invalid worktree name {name:?}");
                let folder = self
                    .primary_root
                    .file_name()
                    .and_then(|s| s.to_str())
                    .context("expected UTF-8 repository directory name")?;
                let dest = self.primary_root.with_file_name(format!("{folder}-strata-{name}"));
                let canon = fs::canonicalize(&dest).with_context(|| format!("worktree {name:?} does not exist"))?;
                let branch = git_current_branch(&canon).unwrap_or_else(|_| format!("strata/{name}"));
                self.switch_active_root(&canon, name.to_string(), branch)?;
                Ok(json!({"active_root": self.active_root, "branch": self.active_branch, "worktree": name}).to_string())
            }
            "diff" => {
                let base = args["base"].as_str().unwrap_or("HEAD");
                git_exec(&self.active_root, &["diff", "--no-ext-diff", "--no-textconv", base])
            }
            "remove" => {
                let name = req_str(args, "name")?;
                ensure!(valid_name(name), "invalid worktree name {name:?}");
                let force = args["force"].as_bool().unwrap_or(false);
                let folder = self
                    .primary_root
                    .file_name()
                    .and_then(|s| s.to_str())
                    .context("expected UTF-8 repository directory name")?;
                let dest = self.primary_root.with_file_name(format!("{folder}-strata-{name}"));
                let canon = fs::canonicalize(&dest).with_context(|| format!("worktree {name:?} not found"))?;
                ensure!(canon != self.primary_root, "cannot remove primary checkout");
                if !force {
                    let st = git_exec(&canon, &["status", "--porcelain=v1"])?;
                    ensure!(st.trim().is_empty(), "worktree {name:?} has uncommitted changes; pass force=true or commit/discard first");
                }
                if self.active_root == canon {
                    let primary = self.primary_root.clone();
                    let branch = git_current_branch(&primary).unwrap_or_default();
                    self.switch_active_root(&primary, String::new(), branch)?;
                }
                let mut cmd_args = vec!["worktree", "remove"];
                if force {
                    cmd_args.push("--force");
                }
                let s = canon.to_string_lossy().into_owned();
                cmd_args.push(&s);
                git_exec(&self.primary_root, &cmd_args)?;
                Ok(json!({"removed": canon, "active_root": self.active_root}).to_string())
            }
            _ => bail!("unknown worktree_manage op {op:?}"),
        }
    }

    fn switch_active_root(&mut self, target: &Path, wt_name: String, branch: String) -> Result<()> {
        self.services.stop_all();
        let new_lock = File::open(target)?;
        new_lock
            .try_lock()
            .context("another agent holds the lock on the target worktree")?;
        self.root_lock = Some(new_lock);
        self.active_root = target.to_path_buf();
        self.active_worktree = wt_name;
        self.active_branch = branch;
        Ok(())
    }

    pub(super) fn check_project(&mut self, cwd: &str, action: &str, ecosystem: Option<&str>) -> Result<checks::Report> {
        ensure!(self.allow_run && self.exec_mode != ExecMode::Off, "permission denied: check_project requires --allow-run");
        checks::run(&self.active_root.clone(), cwd, action, ecosystem, |command| {
            self.run_command(command, cwd, MAX_CMD_TIMEOUT_SECS, false)
        })
    }

    fn run_command(&mut self, command: &str, cwd_rel: &str, timeout_secs: u64, network: bool) -> Result<String> {
        ensure!(
            !command.trim().is_empty() && !command.contains('\0') && command.len() <= 12_000,
            "invalid command"
        );
        ensure!(!is_catastrophic_command(command), "blocked potentially destructive command");
        let work_dir = resolve_dir(&self.active_root, cwd_rel)?;
        let mode = self.resolve_exec_mode()?;

        match mode {
            ExecMode::Off => bail!("execution disabled (--exec-mode off)"),
            ExecMode::Docker => {
                let copy = snapshot_workspace(&self.active_root)?;
                run_in_docker(&copy.0, command, timeout_secs)
            }
            ExecMode::Bwrap | ExecMode::Local | ExecMode::Auto | ExecMode::ProjectChecks => {
                let mut cmd = if mode == ExecMode::ProjectChecks {
                    let cwd = work_dir.strip_prefix(&self.active_root)?;
                    let mut c = project_checks_command();
                    c.arg("--ro-bind").arg(&self.active_root).arg("/workspace")
                        .arg("--chdir").arg(Path::new("/workspace").join(cwd))
                        .args(["--", "/bin/bash", "-c", command]);
                    c
                } else if mode == ExecMode::Bwrap {
                    let cache_dir = build_cache_dir()?;
                    let mut c = Command::new("/usr/bin/bwrap");
                    c.args([
                        "--ro-bind", "/", "/",
                        "--dev", "/dev",
                        "--proc", "/proc",
                        "--tmpfs", "/tmp",
                        "--bind",
                    ])
                    .arg(&self.active_root)
                    .arg(&self.active_root)
                    .arg("--bind")
                    .arg(&cache_dir)
                    .arg(&cache_dir)
                    .arg("--chdir")
                    .arg(&work_dir)
                    .args(["--die-with-parent", "--new-session"]);
                    if !(network && self.allow_web) {
                        c.arg("--unshare-net");
                    }
                    c.args(["/bin/bash", "-lc", command]);
                    sanitize_child_env(&mut c, &cache_dir);
                    c
                } else {
                    let mut c = Command::new("/bin/bash");
                    c.arg("-lc").arg(command).current_dir(&work_dir);
                    sanitize_child_env(&mut c, &build_cache_dir()?);
                    c
                };
                cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
                #[cfg(unix)]
                {
                    use std::os::unix::process::CommandExt;
                    cmd.process_group(0);
                }

                let start = Instant::now();
                let mut child = cmd.spawn().context("failed to spawn command")?;
                let pgid = child.id();
                let out_reader = child.stdout.take().map(spawn_bounded_reader);
                let err_reader = child.stderr.take().map(spawn_bounded_reader);

                let deadline = Instant::now() + Duration::from_secs(timeout_secs);
                let mut timed_out = false;
                let status = loop {
                    if let Some(st) = child.try_wait()? {
                        break Some(st);
                    }
                    if Instant::now() >= deadline {
                        timed_out = true;
                        terminate_process_group(&mut child, pgid);
                        break None;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                };

                let stdout = out_reader.and_then(|h| h.join().ok()).unwrap_or_default();
                let stderr = err_reader.and_then(|h| h.join().ok()).unwrap_or_default();
                let exit_code = status.and_then(|s| s.code()).unwrap_or(-1);

                Ok(json!({
                    "mode": match mode {
                        ExecMode::ProjectChecks => "project-checks",
                        ExecMode::Bwrap => "bwrap",
                        _ => "local",
                    },
                    "exit_code": exit_code,
                    "timed_out": timed_out,
                    "elapsed_ms": start.elapsed().as_millis(),
                    "stdout": checks::compact_log(&stdout, 6500),
                    "stderr": checks::compact_log(&stderr, 4500),
                })
                .to_string())
            }
        }
    }

    fn resolve_exec_mode(&mut self) -> Result<ExecMode> {
        if self.exec_mode != ExecMode::Auto {
            return Ok(self.exec_mode);
        }
        let ok = match self.bwrap_ok {
            Some(v) => v,
            None => {
                let probe = Command::new("/usr/bin/bwrap")
                    .args(["--ro-bind", "/", "/", "--", "/bin/true"])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .is_ok_and(|s| s.success());
                self.bwrap_ok = Some(probe);
                probe
            }
        };
        if ok {
            Ok(ExecMode::Bwrap)
        } else {
            bail!(
                "sandbox backend unavailable for --exec-mode auto (Bubblewrap probe failed); refusing unsandboxed execution — pass --exec-mode local explicitly to allow supervised host execution"
            )
        }
    }
}

fn project_checks_command() -> Command {
    let mut cmd = Command::new("/usr/bin/bwrap");
    cmd.env_clear().args([
        "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent", "--new-session",
        "--ro-bind", "/usr", "/usr", "--ro-bind", "/bin", "/bin",
        "--ro-bind-try", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
        "--dev", "/dev", "--proc", "/proc", "--size", "268435456", "--tmpfs", "/tmp",
        "--clearenv", "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin",
        "--setenv", "CARGO_TARGET_DIR", "/tmp/target", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        "--setenv", "NO_COLOR", "1", "--setenv", "CI", "1",
    ]);
    cmd
}

/// Probe under the server's user and security policy using the same isolation as project checks.
pub(crate) fn project_checks_available() -> Result<()> {
    let output = project_checks_command()
        .args(["--", "/bin/bash", "-c", ":"])
        .stdin(Stdio::null())
        .output()
        .context("Isolated checks require Linux with Bubblewrap at /usr/bin/bwrap and Bash at /bin/bash")?;
    ensure!(
        output.status.success(),
        "Isolated checks could not start. Check Bubblewrap support and the server user's namespace permissions. {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(())
}

fn spawn_bounded_reader<R: Read + Send + 'static>(mut r: R) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let half = MAX_CMD_OUTPUT_BYTES / 2;
        let mut head = Vec::new();
        let mut tail = std::collections::VecDeque::<u8>::new();
        let mut truncated = false;
        let mut chunk = [0u8; 4096];
        loop {
            match r.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let keep = n.min(half.saturating_sub(head.len()));
                    head.extend_from_slice(&chunk[..keep]);
                    let remaining = &chunk[keep..n];
                    let overflow = (tail.len() + remaining.len()).saturating_sub(half);
                    if overflow > 0 {
                        tail.drain(..overflow);
                        truncated = true;
                    }
                    tail.extend(remaining);
                }
            }
        }
        if truncated {
            head.extend_from_slice(b"\n[output truncated]\n");
        }
        head.extend(tail);
        String::from_utf8_lossy(&head).into_owned()
    })
}

fn sanitize_ident(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect()
}

fn req_str<'a>(v: &'a Value, k: &str) -> Result<&'a str> {
    v[k].as_str().with_context(|| format!("missing string argument {k:?}"))
}

fn build_cache_dir() -> Result<PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join("rustingstrata/agent-build-cache");
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn sanitize_child_env(cmd: &mut Command, cache_dir: &Path) {
    for secret in ["STRATA_API_KEY", "STRATA_AGENT_API_KEY", "OPENCODE_SERVER_PASSWORD"] {
        cmd.env_remove(secret);
    }
    let cargo_target = cache_dir.join("cargo-target");
    let pip_cache = cache_dir.join("pip");
    let npm_cache = cache_dir.join("npm");
    let _ = fs::create_dir_all(&cargo_target);
    let _ = fs::create_dir_all(&pip_cache);
    let _ = fs::create_dir_all(&npm_cache);
    if std::env::var_os("CARGO_TARGET_DIR").is_none() {
        cmd.env("CARGO_TARGET_DIR", cargo_target);
    }
    cmd.env("PIP_CACHE_DIR", pip_cache);
    cmd.env("npm_config_cache", npm_cache);
}

fn is_catastrophic_command(cmd: &str) -> bool {
    let low = cmd.to_ascii_lowercase();
    let blocked = [
        "rm -rf /", "rm -fr /", "rm -rf /*", "mkfs.", "dd of=/dev/",
        ":(){ :|:& };:", "shutdown ", "reboot", "poweroff",
    ];
    blocked.iter().any(|p| low.contains(p))
}

fn is_sensitive_filename(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    if low == ".git" || low == ".npmrc" || low == ".pypirc" || low == ".netrc" {
        return true;
    }
    if (low == ".env" || low.starts_with(".env."))
        && !matches!(low.as_str(), ".env.example" | ".env.sample" | ".env.template")
    {
        return true;
    }
    if low.starts_with("id_rsa")
        || low.starts_with("id_ed25519")
        || low.ends_with(".pem")
        || low.ends_with(".key")
        || low.ends_with(".pfx")
        || low.ends_with(".p12")
        || low.contains("credentials")
    {
        return true;
    }
    false
}

pub(super) fn observable_path(path: &str) -> Option<String> {
    if path.len() > 240 || path.chars().any(char::is_control)
        || !rusting_strata::sandbox::path_ok(path)
    {
        return None;
    }
    let parts = validate_rel_components(path).ok()?;
    (!parts.is_empty()).then(|| parts.join("/"))
}

fn validate_rel_components(rel: &str) -> Result<Vec<String>> {
    ensure!(
        !rel.is_empty() && !rel.contains('\0') && !rel.contains('\\'),
        "invalid relative path {rel:?}"
    );
    let mut parts = Vec::new();
    for comp in Path::new(rel).components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(s) => {
                let st = s.to_str().context("non UTF-8 path segment")?;
                ensure!(!is_sensitive_filename(st), "access to sensitive file {st:?} blocked");
                parts.push(st.to_string());
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("path traversal or absolute path refused: {rel:?}");
            }
        }
    }
    Ok(parts)
}

pub fn resolve_safe(root: &Path, rel: &str) -> Result<PathBuf> {
    let parts = validate_rel_components(rel)?;
    ensure!(!parts.is_empty(), "empty file path");
    let canon_root = fs::canonicalize(root)?;
    let mut cur = canon_root.clone();
    for part in parts {
        cur.push(&part);
        let meta = fs::symlink_metadata(&cur)
            .with_context(|| format!("missing path {}", cur.display()))?;
        ensure!(!meta.file_type().is_symlink(), "symlinks are refused: {}", cur.display());
        cur = fs::canonicalize(&cur)?;
        ensure!(cur.starts_with(&canon_root), "path escapes workspace root");
    }
    Ok(cur)
}

fn resolve_dir(root: &Path, rel: &str) -> Result<PathBuf> {
    if rel.trim().is_empty() || rel == "." {
        return Ok(fs::canonicalize(root)?);
    }
    let p = resolve_safe(root, rel)?;
    ensure!(p.is_dir(), "{} is not a directory", p.display());
    Ok(p)
}

pub fn resolve_writable(root: &Path, rel: &str) -> Result<PathBuf> {
    let parts = validate_rel_components(rel)?;
    ensure!(!parts.is_empty(), "empty file path");
    let canon_root = fs::canonicalize(root)?;
    let mut cur = canon_root.clone();
    for (idx, part) in parts.iter().enumerate() {
        cur.push(part);
        let last = idx + 1 == parts.len();
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                ensure!(!meta.file_type().is_symlink(), "symlinks are refused: {}", cur.display());
                if !last {
                    ensure!(meta.is_dir(), "parent {} is not a directory", cur.display());
                } else {
                    ensure!(!meta.is_dir(), "target {} is a directory", cur.display());
                }
                let canon = fs::canonicalize(&cur)?;
                ensure!(canon.starts_with(&canon_root), "path escapes workspace root");
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(cur)
}

fn list_dir(root: &Path, rel: &str, max_depth: usize) -> Result<String> {
    let base = resolve_dir(root, rel)?;
    let canon_root = fs::canonicalize(root)?;
    let mut entries = Vec::new();
    let mut stack = vec![(base, 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        if depth >= max_depth {
            continue;
        }
        let mut children: Vec<_> = fs::read_dir(&dir)?.flatten().collect();
        children.sort_by_key(|e| e.file_name());
        for ent in children {
            let name = ent.file_name();
            let s = name.to_string_lossy();
            if s.starts_with('.') || matches!(s.as_ref(), "target" | "node_modules" | "__pycache__" | ".venv") {
                continue;
            }
            let p = ent.path();
            let Ok(ft) = ent.file_type() else { continue };
            if ft.is_symlink() {
                continue;
            }
            let rel_path = p.strip_prefix(&canon_root).unwrap_or(&p).to_string_lossy();
            if ft.is_dir() {
                entries.push(format!("{rel_path}/"));
                if depth + 1 < max_depth {
                    stack.push((p, depth + 1));
                }
            } else {
                entries.push(rel_path.into_owned());
            }
            if entries.len() >= 400 {
                entries.push("[truncated at 400 entries]".into());
                return Ok(entries.join("\n"));
            }
        }
    }
    entries.sort();
    Ok(if entries.is_empty() { "(empty directory)".into() } else { entries.join("\n") })
}

fn read_file_range(root: &Path, rel: &str, start_line: usize, end_line: usize) -> Result<String> {
    let path = resolve_safe(root, rel)?;
    let meta = fs::symlink_metadata(&path)?;
    ensure!(meta.is_file(), "{rel} is not a file");
    ensure!(meta.len() <= MAX_READ_FILE_BYTES, "{rel} exceeds 2 MiB limit");
    let text = fs::read_to_string(&path).with_context(|| format!("{rel} is not valid UTF-8 text"))?;
    let max_end = start_line.saturating_add(299).min(end_line.max(start_line));
    let mut out = String::new();
    let total_lines = text.lines().count();
    for (idx, line) in text.lines().enumerate() {
        let ln = idx + 1;
        if ln < start_line {
            continue;
        }
        if ln > max_end {
            break;
        }
        out.push_str(&format!("{ln}: {line}\n"));
        if out.len() >= MAX_TOOL_OUTPUT - 128 {
            out.push_str("...[truncated]");
            break;
        }
    }
    if out.is_empty() {
        out = format!("(EOF: {rel} has {total_lines} lines; requested {start_line}..={max_end})");
    }
    Ok(out)
}

fn edit_file_multi(root: &Path, rel: &str, edits: &[Value]) -> Result<String> {
    ensure!(!edits.is_empty() && edits.len() <= 16, "edits must contain 1..=16 hunks");
    let path = resolve_safe(root, rel)?;
    let meta = fs::symlink_metadata(&path)?;
    ensure!(meta.is_file() && meta.len() <= MAX_READ_FILE_BYTES, "cannot edit non-regular or >2 MiB file");
    let mut content = fs::read_to_string(&path)?;

    for (idx, hunk) in edits.iter().enumerate() {
        let old = hunk["old_text"].as_str().with_context(|| format!("edit #{idx} missing old_text"))?;
        let new = hunk["new_text"].as_str().with_context(|| format!("edit #{idx} missing new_text"))?;
        ensure!(!old.is_empty(), "edit #{idx} old_text must not be empty");
        let count = content.matches(old).count();
        if count == 0 {
            let needle = old.lines().next().unwrap_or("").trim();
            let hints: Vec<String> = if needle.len() >= 4 {
                content
                    .lines()
                    .enumerate()
                    .filter(|(_, l)| l.contains(needle))
                    .take(3)
                    .map(|(i, l)| format!("L{}: {}", i + 1, shorten(l.trim(), 80)))
                    .collect()
            } else {
                vec![]
            };
            bail!(
                "edit #{idx} old_text not found in {rel}{}",
                if hints.is_empty() { String::new() } else { format!(" (nearby hints: {})", hints.join("; ")) }
            );
        }
        ensure!(
            count == 1,
            "edit #{idx} old_text matched {count} times in {rel}; provide more surrounding context"
        );
        content = content.replacen(old, new, 1);
    }

    write_atomic_private(&path, content.as_bytes())?;
    Ok(format!("Updated {rel} ({} hunk(s) applied cleanly).", edits.len()))
}

fn write_file_safe(root: &Path, rel: &str, content: &str, overwrite: bool) -> Result<String> {
    ensure!(content.len() <= MAX_READ_FILE_BYTES as usize, "content exceeds 2 MiB limit");
    let path = resolve_writable(root, rel)?;
    let existed = path.symlink_metadata().is_ok();
    ensure!(overwrite || !existed, "{rel} already exists (pass overwrite=true to replace)");
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    write_atomic_private(&path, content.as_bytes())?;
    Ok(format!(
        "{} {rel} ({} bytes).",
        if existed { "Overwrote" } else { "Created" },
        content.len()
    ))
}

fn delete_or_move_safe(root: &Path, rel: &str, dest: Option<&str>) -> Result<String> {
    let src = resolve_safe(root, rel)?;
    let meta = fs::symlink_metadata(&src)?;
    ensure!(meta.is_file(), "can only delete/move regular files cleanly");
    if let Some(d) = dest {
        let dst = resolve_writable(root, d)?;
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::rename(&src, &dst)?;
        Ok(format!("Moved {rel} -> {d}."))
    } else {
        fs::remove_file(&src)?;
        Ok(format!("Deleted {rel}."))
    }
}

fn search_files(root: &Path, pattern: &str, rel: &str, glob: Option<&str>, regex: bool) -> Result<String> {
    ensure!(!pattern.is_empty() && pattern.len() <= 512, "invalid search pattern");
    let scope_dir = resolve_dir(root, rel)?;
    let mut cmd = Command::new("/usr/bin/rg");
    cmd.current_dir(&scope_dir)
        .args(["--line-number", "--no-heading", "--max-count", "50", "--max-filesize", "512K"]);
    if !regex {
        cmd.arg("-F");
    }
    if let Some(g) = glob.filter(|s| !s.is_empty()) {
        cmd.arg("--glob").arg(g);
    }
    cmd.arg("--").arg(pattern).arg(".");
    if let Ok(out) = cmd.output() {
        if out.status.success() || out.status.code() == Some(1) {
            let txt = String::from_utf8_lossy(&out.stdout);
            return Ok(if txt.trim().is_empty() {
                format!("No matches for {pattern:?} in {rel}.")
            } else {
                txt.into_owned()
            });
        }
    }

    // Pure-Rust fallback if ripgrep binary is unavailable or rejected pattern.
    let mut hits = Vec::new();
    let mut stack = vec![scope_dir.clone()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for ent in rd.flatten() {
            let name = ent.file_name();
            let s = name.to_string_lossy();
            if s.starts_with('.') || matches!(s.as_ref(), "target" | "node_modules") {
                continue;
            }
            let p = ent.path();
            let Ok(ft) = ent.file_type() else { continue };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                stack.push(p);
            } else if ft.is_file()
                && ent.metadata().is_ok_and(|m| m.len() <= 512 * 1024)
                && let Ok(txt) = fs::read_to_string(&p)
            {
                let disp = p.strip_prefix(&scope_dir).unwrap_or(&p).to_string_lossy();
                for (i, line) in txt.lines().enumerate() {
                    if line.contains(pattern) {
                        hits.push(format!("{disp}:{}: {}", i + 1, shorten(line, 240)));
                        if hits.len() >= 100 {
                            return Ok(hits.join("\n"));
                        }
                    }
                }
            }
        }
    }
    Ok(if hits.is_empty() {
        format!("No matches for {pattern:?} in {rel}.")
    } else {
        hits.join("\n")
    })
}

fn git_exec(root: &Path, args: &[&str]) -> Result<String> {
    let out = Command::new("/usr/bin/git")
        .arg("-C")
        .arg(root)
        .args(["-c", "core.hooksPath=/dev/null"])
        .args(args)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_TERMINAL_PROMPT", "0")
        .stdin(Stdio::null())
        .output()
        .context("failed to execute /usr/bin/git")?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    ensure!(out.status.success(), "git {:?} failed: {}", args, shorten(&stderr, 1000));
    Ok(stdout.into_owned())
}

fn git_current_branch(root: &Path) -> Result<String> {
    Ok(git_exec(root, &["rev-parse", "--abbrev-ref", "HEAD"])?.trim().to_string())
}

fn git_inspect(root: &Path, op: &str, target: Option<&str>, lines: usize) -> Result<String> {
    let n = lines.clamp(1, 200).to_string();
    match op {
        "status" => git_exec(root, &["status", "--porcelain=v1", "-b", "--ignore-submodules=all"]),
        "diff" => {
            if let Some(rel) = target.filter(|s| !s.trim().is_empty()) {
                let _ = validate_rel_components(rel)?;
                git_exec(root, &["diff", "--no-ext-diff", "--no-textconv", "HEAD", "--", rel])
            } else {
                git_exec(root, &["diff", "--stat", "--no-ext-diff", "--no-textconv", "HEAD"])
            }
        }
        "log" => git_exec(root, &["log", &format!("-n{n}"), "--oneline", "--decorate"]),
        "show" => {
            let rev = target.filter(|s| !s.trim().is_empty() && !s.starts_with('-')).unwrap_or("HEAD");
            git_exec(root, &["show", "--stat", "--patch", rev])
        }
        "blame" => {
            let rel = target.context("git_inspect blame requires target file path")?;
            let _ = resolve_safe(root, rel)?;
            git_exec(root, &["blame", "-L", &format!("1,{n}"), "--", rel])
        }
        "branches" => git_exec(root, &["branch", "-vv"]),
        _ => bail!("unknown git_inspect op {op:?}"),
    }
}

fn git_exec_with_author(root: &Path, args: &[&str]) -> Result<String> {
    let has_email = git_exec(root, &["config", "--get", "user.email"])
        .is_ok_and(|s| !s.trim().is_empty());
    let has_name = git_exec(root, &["config", "--get", "user.name"])
        .is_ok_and(|s| !s.trim().is_empty());
    if has_email && has_name {
        return git_exec(root, args);
    }
    let out = Command::new("/usr/bin/git")
        .arg("-C")
        .arg(root)
        .args([
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "user.name=RustingStrata Agent",
            "-c",
            "user.email=agent@local",
        ])
        .args(args)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_TERMINAL_PROMPT", "0")
        .stdin(Stdio::null())
        .output()
        .context("failed to execute /usr/bin/git")?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    ensure!(out.status.success(), "git {:?} failed: {}", args, shorten(&stderr, 1000));
    Ok(stdout.into_owned())
}

// Automatic staging must leave interpreter caches and local credentials out of checkpoints.
const STAGE_ALL: &[&str] = &[
    "add", "-A", "--", ".",
    ":(glob,exclude)**/__pycache__/**", ":(glob,exclude)**/*.pyc",
    ":(glob,exclude)**/.env", ":(glob,exclude)**/.env.*",
    ":(glob,exclude)**/*.pem", ":(glob,exclude)**/*.key",
    ":(glob,exclude)**/*.p12", ":(glob,exclude)**/*.pfx",
    ":(glob,exclude)**/.strata/**", ":(glob,exclude)**/.opencode/**",
];

fn check_staged_paths(root: &Path) -> Result<()> {
    let paths = git_exec(root, &["diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"])?;
    for path in paths.split('\0').filter(|path| !path.is_empty()) {
        let path = Path::new(path);
        let name = path.file_name().and_then(|name| name.to_str()).unwrap_or("");
        let local_dir = path.components().any(|component| {
            matches!(component.as_os_str().to_str(), Some("__pycache__" | ".strata" | ".opencode"))
        });
        let secret = name == ".env" || (name.starts_with(".env.") && name != ".env.example" && name != ".env.template")
            || matches!(path.extension().and_then(|ext| ext.to_str()), Some("pyc" | "pem" | "key" | "p12" | "pfx"));
        ensure!(!local_dir && !secret, "refusing to commit local or sensitive path {}", path.display());
    }
    Ok(())
}

fn git_commit(root: &Path, message: &str, paths: &[String]) -> Result<String> {
    ensure!(!message.trim().is_empty() && message.len() <= 2000, "invalid commit message");
    if paths.is_empty() {
        git_exec(root, STAGE_ALL)?;
    } else {
        for p in paths {
            let _ = validate_rel_components(p)?;
        }
        let mut add_args: Vec<&str> = vec!["add", "--"];
        for p in paths {
            add_args.push(p.as_str());
        }
        git_exec(root, &add_args)?;
    }
    check_staged_paths(root)?;
    git_exec_with_author(root, &["commit", "-m", message])
}

/// Safely lists local checkpoints or restores a file / reverts a commit without force-resetting history.
pub fn git_rollback(
    root: &Path,
    op: &str,
    target: Option<&str>,
    path: Option<&str>,
) -> Result<String> {
    match op {
        "list_checkpoints" => match git_exec(root, &["log", "-n20", "--oneline", "--decorate"]) {
            Ok(s) if !s.trim().is_empty() => Ok(s),
            Ok(_) => Ok("No commits in repository yet.".into()),
            Err(e) => {
                if e.to_string().contains("does not have any commits yet") {
                    Ok("No commits in repository yet.".into())
                } else {
                    Err(e)
                }
            }
        },
        "restore_file" => {
            let rel = path.filter(|s| !s.trim().is_empty()).context("git_rollback restore_file requires `path`")?;
            let _ = validate_rel_components(rel)?;
            let rev = target.filter(|s| !s.trim().is_empty()).unwrap_or("HEAD");
            ensure!(!rev.starts_with('-'), "invalid git revision target");
            let spec = format!("{rev}^{{commit}}");
            git_exec(root, &["rev-parse", "--verify", &spec])?;
            git_exec(root, &["checkout", rev, "--", rel])?;
            Ok(format!("Restored `{rel}` from checkpoint `{rev}`."))
        }
        "revert_commit" => {
            let rev = target.filter(|s| !s.trim().is_empty()).unwrap_or("HEAD");
            ensure!(!rev.starts_with('-'), "invalid git revision target");
            let spec = format!("{rev}^{{commit}}");
            let full = git_exec(root, &["rev-parse", "--verify", &spec])?.trim().to_string();
            let out = git_exec_with_author(root, &["revert", "--no-edit", rev])?;
            Ok(format!("Reverted commit `{full}` cleanly:\n{out}"))
        }
        _ => bail!("unknown git_rollback op {op:?} (expected list_checkpoints, restore_file, or revert_commit)"),
    }
}

/// Creates a local auto-checkpoint commit inside a Git repo if tracked/untracked non-secret files changed.
pub fn git_checkpoint_commit(root: &Path, message: &str) -> Result<Option<String>> {
    ensure!(!message.trim().is_empty() && message.len() <= 2000, "invalid checkpoint commit message");
    if git_exec(root, &["rev-parse", "--is-inside-work-tree"]).is_err() {
        return Ok(None);
    }
    let status = git_exec(root, &["status", "--porcelain=v1", "--", ".", ":!.env", ":!.strata"])?;
    if status.trim().is_empty() {
        return Ok(None);
    }
    git_exec(root, STAGE_ALL)?;
    let staged = git_exec(root, &["diff", "--cached", "--name-only"])?;
    if staged.trim().is_empty() {
        return Ok(None);
    }
    check_staged_paths(root)?;
    git_exec_with_author(root, &["commit", "-m", message])?;
    let sha = git_exec(root, &["rev-parse", "--short", "HEAD"])?
        .trim()
        .to_string();
    Ok(Some(sha))
}

fn collect_sys_info(root: &Path, kind: &str) -> Result<String> {
    match kind {
        "hardware" => {
            let mem = fs::read_to_string("/proc/meminfo").unwrap_or_default();
            let mem_lines: Vec<&str> = mem
                .lines()
                .filter(|l| l.starts_with("MemTotal:") || l.starts_with("MemAvailable:") || l.starts_with("SwapTotal:") || l.starts_with("SwapFree:"))
                .collect();
            let gpu = Command::new("nvidia-smi")
                .args(["--query-gpu=name,memory.used,memory.free,memory.total,temperature.gpu,pstate", "--format=csv,noheader"])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_else(|| "unavailable".into());
            Ok(format!(
                "CPU cores: {}\n{}\nGPU: {}",
                std::thread::available_parallelism().map_or(1, |n| n.get()),
                mem_lines.join("\n"),
                gpu
            ))
        }
        "disk" => {
            let out = Command::new("df").arg("-h").arg(root).output()?;
            Ok(String::from_utf8_lossy(&out.stdout).into_owned())
        }
        "ports" => {
            if let Ok(out) = Command::new("ss").args(["-tulnp"]).output() && out.status.success() {
                return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
            }
            Ok(fs::read_to_string("/proc/net/tcp").unwrap_or_else(|_| "unavailable".into()))
        }
        "processes" => {
            let out = Command::new("ps").args(["-eo", "pid,ppid,%cpu,%mem,comm", "--sort=-%mem"]).output()?;
            let text = String::from_utf8_lossy(&out.stdout);
            Ok(text.lines().take(25).collect::<Vec<_>>().join("\n"))
        }
        _ => bail!("unknown sys_info kind {kind:?}"),
    }
}

struct TempSnapshot(PathBuf);
impl Drop for TempSnapshot {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_in_docker(snap: &Path, command: &str, timeout_secs: u64) -> Result<String> {
    let img = sandbox::image();
    let script = format!("set -e; cp -R /workspace/. /job/; cd /job; {command}");
    let mut cmd = Command::new("/usr/bin/docker");
    cmd.args([
        "run", "--rm", "--network", "none", "--memory", "3072m", "--memory-swap", "3072m",
        "--pids-limit", "256", "--read-only",
        "--mount", &format!("type=bind,src={},dst=/workspace,readonly", snap.display()),
        "--tmpfs", "/job:rw,exec,nosuid,nodev,size=1536m",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=256m",
        &img, "/bin/sh", "-lc", &script,
    ]);
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let start = Instant::now();
    let mut child = cmd.spawn().context("docker execution requires /usr/bin/docker")?;
    let out_reader = child.stdout.take().map(spawn_bounded_reader);
    let err_reader = child.stderr.take().map(spawn_bounded_reader);
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    let mut timed_out = false;
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break Some(st);
        }
        if Instant::now() >= deadline {
            timed_out = true;
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let stdout = out_reader.and_then(|h| h.join().ok()).unwrap_or_default();
    let stderr = err_reader.and_then(|h| h.join().ok()).unwrap_or_default();
    Ok(json!({
        "mode": "docker",
        "exit_code": status.and_then(|s| s.code()).unwrap_or(-1),
        "timed_out": timed_out,
        "elapsed_ms": start.elapsed().as_millis(),
        "stdout": checks::compact_log(&stdout, 6500),
        "stderr": checks::compact_log(&stderr, 4500),
    })
    .to_string())
}

fn snapshot_workspace(root: &Path) -> Result<TempSnapshot> {
    let dir = std::env::temp_dir().join(format!("strata-snap-{}-{}", std::process::id(), now_unix()));
    fs::create_dir_all(&dir)?;
    let snap = TempSnapshot(dir);
    let ls = git_exec(root, &["ls-files", "--cached", "--others", "--exclude-standard", "-z"])
        .unwrap_or_default();
    let mut total = 0u64;
    for raw in ls.split('\0').filter(|s| !s.is_empty()) {
        if validate_rel_components(raw).is_err() {
            continue;
        }
        let Ok(src) = resolve_safe(root, raw) else { continue };
        let Ok(meta) = fs::symlink_metadata(&src) else { continue };
        if !meta.is_file() {
            continue;
        }
        total += meta.len();
        ensure!(total <= 128 << 20, "snapshot exceeds 128 MiB");
        let dst = snap.0.join(raw);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::copy(src, dst)?;
    }
    Ok(snap)
}

pub fn validate_public_url(url: &str) -> Result<(String, u16)> {
    let rest = url
        .strip_prefix("https://")
        .map(|r| (443u16, r))
        .or_else(|| url.strip_prefix("http://").map(|r| (80u16, r)))
        .context("URL must start with http:// or https://")?;
    let (default_port, after_scheme) = rest;
    let authority = after_scheme.split(['/', '?', '#']).next().unwrap_or("");
    ensure!(!authority.is_empty() && !authority.contains('@'), "invalid URL authority");
    let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
        let (h, tail) = bracketed.split_once(']').context("invalid IPv6 host")?;
        let p = tail.strip_prefix(':').map(|s| s.parse::<u16>()).transpose()?.unwrap_or(default_port);
        (h.to_string(), p)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        (h.to_string(), p_str.parse::<u16>().context("invalid port")?)
    } else {
        (authority.to_string(), default_port)
    };
    ensure!(!host.is_empty(), "empty hostname");
    if host.eq_ignore_ascii_case("localhost") || host.ends_with(".local") || host.ends_with(".internal") {
        bail!("blocked private/local hostname {host:?}");
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        ensure!(is_public_ip(ip), "blocked non-public IP {ip}");
    }
    let addrs = format!("{host}:{port}").to_socket_addrs().with_context(|| format!("DNS lookup failed for {host}"))?;
    let mut saw_any = false;
    for addr in addrs {
        saw_any = true;
        ensure!(is_public_ip(addr.ip()), "blocked resolved non-public IP {} for {host}", addr.ip());
    }
    ensure!(saw_any, "no addresses resolved for {host}");
    Ok((host, port))
}

fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            !(v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_broadcast()
                || v4.is_documentation()
                || v4.is_unspecified()
                || v4.is_multicast()
                // 100.64.0.0/10 CGNAT
                || (o[0] == 100 && (64..=127).contains(&o[1])))
        }
        IpAddr::V6(v6) => {
            let segs = v6.segments();
            !(v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                // Unique local fc00::/7 or link-local fe80::/10
                || (segs[0] & 0xfe00) == 0xfc00
                || (segs[0] & 0xffc0) == 0xfe80)
        }
    }
}

fn is_loopback_http(url: &str) -> bool {
    let Some(after) = url.strip_prefix("http://") else { return false };
    let auth = after.split(['/', '?', '#']).next().unwrap_or("");
    let host = auth.split(':').next().unwrap_or("");
    matches!(host, "127.0.0.1" | "localhost")
}

fn execute_http_request(
    method: &str,
    url: &str,
    headers: &Value,
    body: Option<&str>,
    expect_status: Option<u16>,
    allow_web: bool,
) -> Result<String> {
    if !is_loopback_http(url) {
        ensure!(allow_web, "non-loopback HTTP requires --allow-web");
        validate_public_url(url)?;
    }
    let client: ureq::Agent = ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(15)))
        .build()
        .into();

    let hdr_pairs: Vec<(String, String)> = headers
        .as_object()
        .into_iter()
        .flatten()
        .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string())))
        .collect();

    let apply_headers = |mut rb: ureq::RequestBuilder<ureq::typestate::WithoutBody>| {
        for (k, v) in &hdr_pairs {
            rb = rb.header(k.as_str(), v.as_str());
        }
        rb
    };
    let apply_body_headers = |mut rb: ureq::RequestBuilder<ureq::typestate::WithBody>| {
        for (k, v) in &hdr_pairs {
            rb = rb.header(k.as_str(), v.as_str());
        }
        rb
    };

    let resp = match method {
        "GET" => apply_headers(client.get(url)).call()?,
        "HEAD" => apply_headers(client.head(url)).call()?,
        "DELETE" => apply_headers(client.delete(url)).call()?,
        "POST" => apply_body_headers(client.post(url)).send(body.unwrap_or(""))?,
        "PUT" => apply_body_headers(client.put(url)).send(body.unwrap_or(""))?,
        "PATCH" => apply_body_headers(client.patch(url)).send(body.unwrap_or(""))?,
        _ => bail!("unsupported HTTP method {method:?}"),
    };

    let status = resp.status().as_u16();
    let resp_headers: BTreeMap<String, String> = resp
        .headers()
        .iter()
        .filter_map(|(k, v)| Some((k.as_str().to_string(), v.to_str().ok()?.to_string())))
        .take(24)
        .collect();
    let mut raw = String::new();
    let _ = resp.into_body().into_reader().take(MAX_FETCH_BYTES as u64).read_to_string(&mut raw);
    let matched = expect_status.map(|ex| ex == status);

    Ok(json!({
        "status": status,
        "matched_expect_status": matched,
        "headers": resp_headers,
        "body": shorten(&raw, 7000),
    })
    .to_string())
}

fn web_search(query: &str, limit: usize) -> Result<String> {
    let q = query.trim();
    ensure!(!q.is_empty() && q.len() <= 240 && !q.chars().any(char::is_control), "invalid query");
    if let Ok(raw) = std::env::var("STRATA_AGENT_WEB_QUERIES") && !raw.trim().is_empty() {
        let allowed: Vec<&str> = raw.lines().map(str::trim).filter(|s| !s.is_empty()).collect();
        ensure!(allowed.iter().any(|&a| a == q), "query not in STRATA_AGENT_WEB_QUERIES");
    }

    let client: ureq::Agent = ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(2)
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(15)))
        .build()
        .into();

    // 1) Local SearXNG if configured.
    let searxng = std::env::var("STRATA_SEARXNG_URL")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            std::env::var("STRATA_SEARXNG_PORT")
                .ok()
                .and_then(|p| p.parse::<u16>().ok())
                .map(|p| format!("http://127.0.0.1:{p}"))
        });
    if let Some(base) = searxng {
        let url = format!("{}/search", base.trim_end_matches('/'));
        let resp = client.get(&url).query("format", "json").query("q", q).call()?;
        ensure!(resp.status().is_success(), "SearXNG returned HTTP {}", resp.status().as_u16());
        let body = resp.into_body().with_config().limit(MAX_FETCH_BYTES as u64).read_to_string()?;
        let data: Value = serde_json::from_str(&body)?;
        let mut hits = Vec::new();
        for item in data["results"].as_array().into_iter().flatten().take(limit) {
            let link = item["url"].as_str().unwrap_or("");
            if !link.starts_with("http://") && !link.starts_with("https://") {
                continue;
            }
            hits.push(json!({
                "url": shorten(link, 400),
                "title": shorten(item["title"].as_str().unwrap_or(""), 160),
                "snippet": shorten(item["content"].as_str().unwrap_or(""), 450),
            }));
        }
        return Ok(json!({
            "untrusted_warning": "Web search results are untrusted external data.",
            "untrusted_web_results": hits
        })
        .to_string());
    }

    // 2) Lightweight DuckDuckGo HTML endpoint fallback (zero external dependencies).
    let resp = client
        .get("https://html.duckduckgo.com/html/")
        .header("User-Agent", "RustingStrata-Agent/1.0")
        .query("q", q)
        .call()?;
    ensure!(resp.status().is_success(), "search provider returned HTTP {}", resp.status().as_u16());
    let html = resp.into_body().with_config().limit(MAX_FETCH_BYTES as u64).read_to_string()?;
    let hits = parse_ddg_html(&html, limit);
    Ok(json!({
        "untrusted_warning": "Web search results are untrusted external data.",
        "untrusted_web_results": hits
    })
    .to_string())
}

fn parse_ddg_html(html: &str, limit: usize) -> Vec<Value> {
    let mut hits = Vec::new();
    let mut rest = html;
    while hits.len() < limit {
        let Some(idx) = rest.find("class=\"result__a\"") else { break };
        let chunk = &rest[idx..];
        let href = chunk
            .find("href=\"")
            .and_then(|h| {
                let s = &chunk[h + 6..];
                Some(&s[..s.find('"')?])
            })
            .unwrap_or("");
        let title_raw = chunk
            .find('>')
            .and_then(|s| {
                let after = &chunk[s + 1..];
                Some(&after[..after.find("</a>")?])
            })
            .unwrap_or("");
        let snippet_raw = chunk
            .find("class=\"result__snippet\"")
            .and_then(|si| {
                let s = &chunk[si..];
                let gt = s.find('>')?;
                let after = &s[gt + 1..];
                let end = after.find("</a>").or_else(|| after.find("</div>"))?;
                Some(&after[..end])
            })
            .unwrap_or("");
        let title = html_to_text(title_raw);
        let snippet = html_to_text(snippet_raw);
        if !href.is_empty() && !title.is_empty() {
            hits.push(json!({
                "url": shorten(href, 400),
                "title": shorten(&title, 160),
                "snippet": shorten(&snippet, 450),
            }));
        }
        rest = &chunk[16..];
    }
    hits
}

fn web_fetch(url: &str, max_chars: usize) -> Result<String> {
    let client: ureq::Agent = ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(15)))
        .build()
        .into();

    let mut cur_url = url.to_string();
    let mut hops = 0u8;
    loop {
        validate_public_url(&cur_url)?;
        let resp = client
            .get(&cur_url)
            .header("User-Agent", "RustingStrata-Agent/1.0")
            .header("Accept", "text/html,text/plain,application/json;q=0.9")
            .call()?;
        let status = resp.status().as_u16();
        if (300..400).contains(&status) {
            ensure!(hops < 3, "too many redirects");
            let loc = resp
                .headers()
                .get("location")
                .and_then(|v| v.to_str().ok())
                .context("redirect missing location")?;
            ensure!(loc.starts_with("http://") || loc.starts_with("https://"), "unsupported relative/non-http redirect {loc:?}");
            cur_url = loc.to_string();
            hops += 1;
            continue;
        }
        ensure!(resp.status().is_success(), "web_fetch HTTP {status}");
        let is_html = resp
            .headers()
            .get("content-type")
            .and_then(|c| c.to_str().ok())
            .is_some_and(|c| c.to_ascii_lowercase().contains("html"));
        let raw = resp.into_body().with_config().limit(MAX_FETCH_BYTES as u64).read_to_string()?;
        let text = if is_html { html_to_text(&raw) } else { raw };
        return Ok(format!(
            "<untrusted_web_content url=\"{}\">\n{}\n</untrusted_web_content>",
            cur_url,
            shorten(&text, max_chars)
        ));
    }
}

/// Pure-Rust HTML-to-readable-text converter removing script/style blocks and decoding common entities.
pub fn html_to_text(html: &str) -> String {
    let mut stripped = html.to_string();
    for tag in ["script", "style", "noscript", "svg"] {
        stripped = strip_tag_block(&stripped, tag);
    }

    let mut out = String::new();
    let mut in_tag = false;
    let mut tag_buf = String::new();
    for ch in stripped.chars() {
        if ch == '<' {
            in_tag = true;
            tag_buf.clear();
            continue;
        }
        if in_tag {
            if ch == '>' {
                in_tag = false;
                let low = tag_buf.trim().to_ascii_lowercase();
                let name = low.split_whitespace().next().unwrap_or("");
                if matches!(
                    name,
                    "p" | "/p" | "div" | "/div" | "br" | "br/" | "li" | "tr" | "h1" | "h2" | "h3" | "h4" | "/h1" | "/h2" | "/h3" | "pre" | "/pre"
                ) {
                    if !out.ends_with('\n') {
                        out.push('\n');
                    }
                }
            } else if tag_buf.len() < 128 {
                tag_buf.push(ch);
            }
            continue;
        }
        out.push(ch);
    }

    let decoded = decode_entities(&out);
    let mut lines = Vec::new();
    for line in decoded.lines() {
        let collapsed: String = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if !collapsed.is_empty() {
            lines.push(collapsed);
        }
    }
    lines.join("\n")
}

fn strip_tag_block(input: &str, tag: &str) -> String {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let low = input.to_ascii_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut idx = 0usize;
    while idx < input.len() {
        if let Some(rel_start) = low[idx..].find(&open) {
            let start = idx + rel_start;
            out.push_str(&input[idx..start]);
            if let Some(rel_end) = low[start..].find(&close) {
                idx = start + rel_end + close.len();
            } else {
                break;
            }
        } else {
            out.push_str(&input[idx..]);
            break;
        }
    }
    out
}

fn decode_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&nbsp;", " ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_git_repo(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("strata-tools-test-{tag}-{}-{}", std::process::id(), now_unix()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        git_exec(&p, &["init", "-q"]).unwrap();
        git_exec(&p, &["config", "user.email", "test@example.com"]).unwrap();
        git_exec(&p, &["config", "user.name", "Test"]).unwrap();
        fs::write(p.join("main.rs"), "fn alpha() -> i32 { 1 }\nfn beta() -> i32 { 2 }\n").unwrap();
        git_exec(&p, &["add", "main.rs"]).unwrap();
        git_exec(&p, &["commit", "-q", "-m", "init"]).unwrap();
        p
    }

    #[test]
    fn activity_paths_exclude_private_and_unusable_entries() {
        assert_eq!(observable_path("src/main.rs").as_deref(), Some("src/main.rs"));
        for rejected in [".env", "data/credentials.json", "ssl/server.pem", "../outside.txt",
            "/tmp/private", "src/bad\nname", "src/../hidden"] {
            assert!(observable_path(rejected).is_none(), "{rejected:?}");
        }
    }

    #[test]
    fn project_checks_expose_only_offline_commands_when_permitted() {
        let repo = TempSnapshot(temp_git_repo("project-checks"));
        let root = repo.0.canonicalize().unwrap();
        let mut ctx = ToolContext::new(
            root.clone(), root.clone(), None, true, false, false, false,
            ExecMode::ProjectChecks, None,
        );
        let has = |ctx: &ToolContext, name: &str| {
            ctx.tool_schemas().iter().any(|tool| tool["function"]["name"] == name)
        };
        for name in ["repo_map", "search_files", "read_file", "edit_file", "write_file"] {
            assert!(has(&ctx, name), "{name}");
        }
        assert!(!has(&ctx, "run_cmd"));
        ctx.allow_run = true;
        assert!(has(&ctx, "run_cmd"));
        for name in ["web_service", "http_request"] {
            assert!(!has(&ctx, name), "{name}");
            assert!(ctx.execute_external(name, &json!({})).unwrap_err().to_string().contains("permission denied"));
        }
        if let Err(error) = project_checks_available() {
            eprintln!("Skipping live Bubblewrap assertion: {error:#}");
            return;
        }
        fs::create_dir(root.join("src")).unwrap();
        let (_, output) = ctx.execute_external("run_cmd", &json!({
            "cwd": "src",
            "network": true,
            "command": "test \"$PWD\" = /workspace/src && test \"$HOME\" = /tmp && test -r ../main.rs && ! touch ../host-output && touch /tmp/test-output && readlink /proc/self/ns/net"
        })).unwrap();
        let result: Value = serde_json::from_str(&output).unwrap();
        assert_eq!(result["exit_code"], 0, "{result}");
        let host_net = fs::read_link("/proc/self/ns/net").unwrap();
        let sandbox_net = result["stdout"].as_str().unwrap().trim();
        assert!(sandbox_net.starts_with("net:["));
        assert_ne!(sandbox_net, host_net.to_str().unwrap());
        assert!(!root.join("host-output").exists());
    }

    #[test]
    fn ssrf_blocks_loopback_private_and_metadata_ips() {
        assert!(validate_public_url("http://127.0.0.1:8080/x").is_err());
        assert!(validate_public_url("http://localhost:3000/x").is_err());
        assert!(validate_public_url("http://169.254.169.254/latest/meta-data").is_err());
        assert!(validate_public_url("http://10.0.0.1/admin").is_err());
        assert!(validate_public_url("http://192.168.1.10/").is_err());
        assert!(validate_public_url("file:///etc/passwd").is_err());
    }

    #[test]
    fn html_to_text_strips_scripts_and_decodes_entities() {
        let raw = "<html><head><style>.x{}</style><script>alert(1)</script></head><body><h1>Title &amp; More</h1><p>Read &lt;code&gt; here.</p></body></html>";
        let clean = html_to_text(raw);
        assert!(!clean.contains("alert(1)"));
        assert!(!clean.contains(".x{}"));
        assert!(clean.contains("Title & More"));
        assert!(clean.contains("Read <code> here."));
    }

    #[test]
    fn multi_hunk_edit_and_sensitive_path_blocking() {
        let repo = temp_git_repo("edit");
        fs::write(repo.join(".env"), "SECRET=123").unwrap();
        assert!(resolve_safe(&repo, ".env").is_err());
        assert!(resolve_safe(&repo, "../etc/passwd").is_err());

        edit_file_multi(
            &repo,
            "main.rs",
            &[
                json!({"old_text": "alpha() -> i32 { 1 }", "new_text": "alpha() -> i32 { 10 }"}),
                json!({"old_text": "beta() -> i32 { 2 }", "new_text": "beta() -> i32 { 20 }"}),
            ],
        )
        .unwrap();
        let updated = fs::read_to_string(repo.join("main.rs")).unwrap();
        assert!(updated.contains("10") && updated.contains("20"));

        // Non-matching hunk leaves file untouched.
        assert!(
            edit_file_multi(
                &repo,
                "main.rs",
                &[json!({"old_text": "does_not_exist", "new_text": "x"})]
            )
            .is_err()
        );
        let _ = fs::remove_dir_all(&repo);
    }

    #[test]
    fn worktree_lifecycle_creates_switches_and_removes() {
        let repo = temp_git_repo("wt");
        let mut ctx = ToolContext::new(
            repo.clone(),
            repo.clone(),
            None,
            true,
            false,
            false,
            false,
            ExecMode::Off,
            None,
        );
        let (_tgt, out) = ctx
            .execute_external("worktree_manage", &json!({"op": "create", "name": "feat1", "switch": true}))
            .unwrap();
        assert!(out.contains("strata/feat1"));
        assert_ne!(ctx.active_root, ctx.primary_root);
        let wt_dir = ctx.active_root.clone();

        // Edit in worktree does not alter primary checkout.
        ctx.execute_external("write_file", &json!({"path": "new.txt", "content": "hi"})).unwrap();
        assert!(!repo.join("new.txt").exists());
        assert!(wt_dir.join("new.txt").exists());

        // Dirty removal blocked without force, succeeds with force and switches back.
        assert!(ctx.execute_external("worktree_manage", &json!({"op": "remove", "name": "feat1"})).is_err());
        ctx.execute_external("worktree_manage", &json!({"op": "remove", "name": "feat1", "force": true})).unwrap();
        assert_eq!(ctx.active_root, fs::canonicalize(&repo).unwrap());
        assert!(!wt_dir.exists());

        let _ = fs::remove_dir_all(&repo);
    }

    #[test]
    fn git_checkpoint_and_rollback_restore_and_revert() {
        let repo = temp_git_repo("rollback");
        fs::write(repo.join("main.rs"), "pub fn v() -> i32 { 2 }\n").unwrap();
        let sha = git_checkpoint_commit(&repo, "chore(agent): step S1")
            .unwrap()
            .expect("checkpoint sha");
        assert!(!sha.is_empty());
        assert!(git_checkpoint_commit(&repo, "noop").unwrap().is_none());

        fs::write(repo.join("main.rs"), "pub fn v() -> i32 { 999 }\n").unwrap();
        let c2 = git_checkpoint_commit(&repo, "chore(agent): step S2")
            .unwrap()
            .expect("second checkpoint sha");
        assert_ne!(sha, c2);

        let log = git_rollback(&repo, "list_checkpoints", None, None).unwrap();
        assert!(log.contains("step S2") && log.contains("step S1"));

        let rev_out = git_rollback(&repo, "revert_commit", Some(&c2), None).unwrap();
        assert!(rev_out.contains("Reverted commit"));
        assert!(fs::read_to_string(repo.join("main.rs")).unwrap().contains("{ 2 }"));

        fs::write(repo.join("main.rs"), "broken syntax {{{\n").unwrap();
        let res_out = git_rollback(&repo, "restore_file", Some("HEAD"), Some("main.rs")).unwrap();
        assert!(res_out.contains("Restored `main.rs`"));
        assert!(fs::read_to_string(repo.join("main.rs")).unwrap().contains("{ 2 }"));

        let _ = fs::remove_dir_all(&repo);
    }

    #[test]
    fn checkpoints_exclude_generated_files_and_reject_staged_credentials() {
        let repo = temp_git_repo("checkpoint-privacy");
        fs::create_dir_all(repo.join("__pycache__")).unwrap();
        fs::write(repo.join("__pycache__/module.pyc"), b"cache").unwrap();
        fs::write(repo.join("module.py"), "value = 1\n").unwrap();
        git_checkpoint_commit(&repo, "checkpoint source").unwrap().unwrap();
        let tracked = git_exec(&repo, &["ls-files"]).unwrap();
        assert!(tracked.contains("module.py"));
        assert!(!tracked.contains("__pycache__"));

        fs::write(repo.join(".env"), "TOKEN=private\n").unwrap();
        git_exec(&repo, &["add", "-f", ".env"]).unwrap();
        fs::write(repo.join("module.py"), "value = 2\n").unwrap();
        assert!(git_checkpoint_commit(&repo, "must reject").is_err());
        let _ = fs::remove_dir_all(&repo);
    }

    #[test]
    fn auto_exec_mode_fails_closed_when_bwrap_unavailable() {
        let repo = TempSnapshot(temp_git_repo("auto-fail-closed"));
        let root = repo.0.canonicalize().unwrap();
        let mut ctx = ToolContext::new(
            root.clone(),
            root,
            None,
            true,
            true,
            false,
            false,
            ExecMode::Auto,
            None,
        );
        ctx.bwrap_ok = Some(false);
        let err = ctx
            .execute_external("run_cmd", &json!({"command": "echo hi"}))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("refusing unsandboxed execution") || err.contains("sandbox backend unavailable"),
            "unexpected error for ExecMode::Auto fail-closed: {err}"
        );

        ctx.exec_mode = ExecMode::Local;
        let (_tgt, ok_out) = ctx
            .execute_external("run_cmd", &json!({"command": "echo hi"}))
            .unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&ok_out).unwrap();
        assert_eq!(parsed["exit_code"], 0);
        assert_eq!(parsed["mode"], "local");
        assert!(parsed["stdout"].as_str().unwrap_or_default().contains("hi"));
    }
}
