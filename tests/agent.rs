use serde_json::{Value, json};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, atomic::{AtomicU64, Ordering}};
use std::time::{SystemTime, UNIX_EPOCH};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_rustingstrata")
}

fn temp_dir(tag: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    let p = std::env::temp_dir().join(format!("strata-agent-int-{tag}-{}-{ts}-{seq}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn init_git(root: &Path) {
    for args in [
        &["init", "-q"][..],
        &["config", "user.email", "agent@example.com"],
        &["config", "user.name", "Agent Test"],
    ] {
        let st = Command::new("/usr/bin/git").arg("-C").arg(root).args(args).status().unwrap();
        assert!(st.success(), "git {args:?} failed");
    }
    let st = Command::new("/usr/bin/git").arg("-C").arg(root).args(["add", "."]).status().unwrap();
    assert!(st.success());
    let st = Command::new("/usr/bin/git").arg("-C").arg(root).args(["commit", "-q", "-m", "initial"]).status().unwrap();
    assert!(st.success());
}

type Handler = Arc<dyn Fn(usize, &Value) -> Value + Send + Sync>;

struct MockServer {
    port: u16,
    stop: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(format!("127.0.0.1:{}", self.port));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl MockServer {
    fn start(ctx_len: usize, chars_per_token: usize, handler: Handler) -> Self {
        Self::start_with_status(ctx_len, chars_per_token, Arc::new(move |idx, req| (200, handler(idx, req))))
    }

    fn start_with_status(ctx_len: usize, chars_per_token: usize,
        handler: Arc<dyn Fn(usize, &Value) -> (u16, Value) + Send + Sync>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(false).unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_c = Arc::clone(&stop);

        let handle = std::thread::spawn(move || {
            let mut turn_idx = 0usize;
            for stream in listener.incoming() {
                if stop_c.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(mut s) = stream else { continue };
                let Some((method, path, body)) = read_http_req(&mut s) else { continue };
                if method == "GET" && path == "/v1/models" {
                    write_http_json(&mut s, 200, &json!({"object": "list", "data": [{"id": "qwen4-test-model", "object": "model"}]}));
                    continue;
                }
                if method == "POST" && path == "/v1/chat/count_tokens" {
                    let v: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
                    let chars = v.to_string().len();
                    let tokens = chars.div_ceil(chars_per_token);
                    write_http_json(&mut s, 200, &json!({"input_tokens": tokens, "context_length": ctx_len}));
                    continue;
                }
                if method == "POST" && path == "/v1/chat/completions" {
                    let v: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
                    // Check if summarizer call (temp=0 and no tools).
                    let is_sum = v["tools"].is_null() && v["messages"][0]["content"].as_str().unwrap_or("").contains("handoff summaries");
                    if is_sum {
                        write_http_json(&mut s, 200, &json!({
                            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Structured compacted summary preserving milestones."}}]
                        }));
                        continue;
                    }
                    let idx = turn_idx;
                    turn_idx += 1;
                    let (status, resp) = handler(idx, &v);
                    write_http_json(&mut s, status, &resp);
                } else {
                    write_http_json(&mut s, 404, &json!({"error": "not found"}));
                }
            }
        });

        Self { port, stop, handle: Some(handle) }
    }
}

fn read_http_req(stream: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut first = String::new();
    if reader.read_line(&mut first).ok()? == 0 {
        return None;
    }
    let mut parts = first.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let mut len = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).ok()?;
        let t = line.trim();
        if t.is_empty() {
            break;
        }
        if let Some((k, v)) = t.split_once(':') && k.eq_ignore_ascii_case("content-length") {
            len = v.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body).ok()?;
    Some((method, path, body))
}

fn write_http_json(stream: &mut TcpStream, status: u16, v: &Value) {
    let b = v.to_string();
    let hdr = format!(
        "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        b.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(b.as_bytes());
    let _ = stream.flush();
}

fn tool_reply(id: &str, name: &str, args: Value) -> Value {
    json!({
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": id,
                    "type": "function",
                    "function": {"name": name, "arguments": args.to_string()}
                }]
            }
        }]
    })
}

fn last_tool_result_text(req: &Value) -> String {
    let msgs = req["messages"].as_array().unwrap();
    msgs.iter()
        .rev()
        .find(|m| m["role"] == "tool")
        .and_then(|m| m["content"].as_str())
        .unwrap_or("")
        .to_string()
}

fn root_hash_hex(path: &Path) -> String {
    let canon = fs::canonicalize(path).unwrap();
    let mut h: u64 = 0xcbf29ce484222325;
    for b in canon.to_string_lossy().as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

#[test]
fn cli_info_does_not_panic_on_missing_device_flag() {
    let out = Command::new(bin())
        .args(["info", "--model", "/nonexistent_strata_test.gguf"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!err.contains("panicked"), "unexpected panic: {err}");
    assert!(!err.contains("contains_id"), "clap id error: {err}");
}

#[test]
fn inference_outage_saves_checkpoint_and_resume_recovers() {
    let ws = temp_dir("inference-outage");
    let state_home = temp_dir("inference-state");
    let repo = ws.join("repo");
    fs::create_dir_all(&repo).unwrap();
    fs::write(repo.join("calc.py"), "value = 42\n").unwrap();
    let available = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let ready = available.clone();
    let srv = MockServer::start_with_status(16384, 4, Arc::new(move |idx, req| {
        if !ready.load(Ordering::Relaxed) {
            return (503, json!({"error": "engine restarting"}));
        }
        assert!(req["messages"].to_string().contains("Inspect calc.py"));
        let reply = match idx {
            3 => tool_reply("r1", "read_file", json!({"path": "calc.py"})),
            4 => tool_reply("r2", "plan_update", json!({"steps": [
                {"id": "S1", "title": "Inspect", "phase": "explore", "acceptance": "Read file", "status": "done", "evidence": [1]}
            ]})),
            _ => tool_reply("r3", "finish", json!({"summary": "Inspection completed after reconnecting."})),
        };
        (200, reply)
    }));
    let invoke = |resume: bool| {
        let mut cmd = Command::new(bin());
        cmd.args(["agent", "--root", repo.to_str().unwrap(), "--session", "outagetest", "--port", &srv.port.to_string()]);
        if resume { cmd.arg("--resume"); } else { cmd.args(["--task", "Inspect calc.py"]); }
        cmd.env("XDG_STATE_HOME", &state_home).output().unwrap()
    };
    let failed = invoke(false);
    assert!(!failed.status.success());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("inference unavailable: HTTP 503"));
    available.store(true, Ordering::Relaxed);
    let resumed = invoke(true);
    assert!(resumed.status.success(), "{}", String::from_utf8_lossy(&resumed.stderr));
    assert!(String::from_utf8_lossy(&resumed.stdout).contains("Inspection completed after reconnecting"));
    assert_eq!(fs::read_to_string(repo.join("calc.py")).unwrap(), "value = 42\n");
    drop(srv);
    let _ = fs::remove_dir_all(ws);
    let _ = fs::remove_dir_all(state_home);
}

#[test]
fn native_tools_workflow_with_auto_model_discovery_and_verify_gate() {
    let ws = temp_dir("workflow");
    let state_home = temp_dir("state1");
    let repo = ws.join("proj");
    fs::create_dir_all(repo.join("src")).unwrap();
    fs::write(repo.join("Cargo.toml"), "[package]\nname='agent-fixture'\nversion='0.1.0'\nedition='2024'\n").unwrap();
    fs::write(repo.join("src/lib.rs"), "pub fn val_a() -> i32 { 1 }\npub fn val_b() -> i32 { 2 }\n#[test]\nfn values() { assert_eq!((val_a(), val_b()), (10, 42)); }\n").unwrap();
    init_git(&repo);

    let srv = MockServer::start(16384, 4, Arc::new(|idx, req| {
        match idx {
            0 => {
                // Auto-discovered model name must match GET /v1/models.
                assert_eq!(req["model"], "qwen4-test-model");
                assert!(!req["tools"].as_array().unwrap().is_empty());
                json!({
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "repo_map", "arguments": "{}"}},
                                {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"src/lib.rs\"}"}}
                            ]
                        }
                    }]
                })
            }
            1 => {
                // Create 2-step DAG plan using real tool IDs from turn 0 (IDs 1 and 2).
                tool_reply("c3", "plan_update", json!({
                    "steps": [
                        {"id": "S1", "title": "Inspect code", "phase": "explore", "acceptance": "Read lib.rs", "status": "done", "evidence": [1, 2]},
                        {"id": "S2", "title": "Update values", "phase": "implement", "depends_on": ["S1"], "acceptance": "Change to 42", "status": "in_progress"}
                    ]
                }))
            }
            2 => {
                // Effort should automatically drop to "low" during clean Implement phase!
                assert_eq!(req["reasoning_effort"], "low");
                tool_reply("c4", "edit_file", json!({
                    "path": "src/lib.rs",
                    "edits": [
                        {"old_text": "val_a() -> i32 { 1 }", "new_text": "val_a() -> i32 { 10 }"},
                        {"old_text": "val_b() -> i32 { 2 }", "new_text": "val_b() -> i32 { 42 }"}
                    ]
                }))
            }
            3 => {
                // Patch the changed step and let finish run the test and review hooks.
                json!({
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [
                                {"id": "c5", "type": "function", "function": {"name": "plan_update", "arguments": json!({"steps": [
                                    {"id": "S2", "status": "done", "evidence": [4]}
                                ]}).to_string()}},
                                {"id": "c6", "type": "function", "function": {"name": "finish", "arguments": "{\"summary\":\"Updated val_a=10 and val_b=42\"}"}}
                            ]
                        }
                    }]
                })
            }
            _ => panic!("expected the automatic finish hook to complete the task"),
        }
    }));

    let out = Command::new(bin())
        .args([
            "agent",
            "--root", repo.to_str().unwrap(),
            "--session", "s_workflow",
            "--port", &srv.port.to_string(),
            "--effort", "auto",
            "--task", "Update val_a and val_b",
            "--allow-write",
            "--allow-run",
            "--exec-mode", "local",
        ])
        .env("XDG_STATE_HOME", &state_home)
        .env("XDG_CACHE_HOME", &ws)
        .output()
        .unwrap();

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout={stdout}\nstderr={stderr}");
    assert!(stdout.contains("Updated val_a=10 and val_b=42"));
    assert!(stdout.contains("1 testes aprovados"), "stdout={stdout}");
    let src = fs::read_to_string(repo.join("src/lib.rs")).unwrap();
    assert!(src.contains("val_a() -> i32 { 10 }") && src.contains("val_b() -> i32 { 42 }"));

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state_home);
}

#[test]
fn worktree_isolates_edits_from_primary_checkout() {
    let ws = temp_dir("wt_parent");
    let state_home = temp_dir("state_wt");
    let repo = ws.join("app");
    fs::create_dir_all(&repo).unwrap();
    fs::write(repo.join("hello.txt"), "before\n").unwrap();
    init_git(&repo);

    let srv = MockServer::start(16384, 4, Arc::new(|idx, _| match idx {
        0 => tool_reply("w1", "edit_file", json!({
            "path": "hello.txt",
            "edits": [{"old_text": "before", "new_text": "after-in-worktree"}]
        })),
        1 => tool_reply("w2", "plan_update", json!({
            "steps": [{"id": "S1", "title": "Edit in worktree", "phase": "implement", "acceptance": "Modified file", "status": "done", "evidence": [1]}]
        })),
        2 => tool_reply("w3", "review_work", json!({"summary": "Worktree edit clean"})),
        _ => tool_reply("w4", "finish", json!({"summary": "Done inside isolated worktree."})),
    }));

    let out = Command::new(bin())
        .args([
            "agent",
            "--root", repo.to_str().unwrap(),
            "--session", "s_wt",
            "--port", &srv.port.to_string(),
            "--worktree", "exp1",
            "--allow-write",
            "--task", "Edit hello.txt in worktree",
        ])
        .env("XDG_STATE_HOME", &state_home)
        .output()
        .unwrap();

    assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
    // Primary checkout remains clean; sibling worktree holds edit.
    assert_eq!(fs::read_to_string(repo.join("hello.txt")).unwrap(), "before\n");
    let wt_path = ws.join("app-strata-exp1");
    assert_eq!(fs::read_to_string(wt_path.join("hello.txt")).unwrap(), "after-in-worktree\n");

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state_home);
}

#[test]
fn live_web_service_http_request_logs_and_cleanup() {
    let ws = temp_dir("web_svc");
    let state_home = temp_dir("state_web");
    let repo = ws.join("site");
    fs::create_dir_all(&repo).unwrap();
    fs::write(repo.join("hello.txt"), "hello-from-web-service\n").unwrap();
    init_git(&repo);

    // Reserve an ephemeral port briefly so python http.server has a free port.
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let web_port = probe.local_addr().unwrap().port();
    drop(probe);

    let srv = MockServer::start(16384, 4, Arc::new(move |idx, req| match idx {
        0 => tool_reply("h1", "web_service", json!({
            "op": "start",
            "name": "demo",
            "command": format!("python3 -m http.server {web_port} --bind 127.0.0.1"),
            "port": web_port,
            "health_path": "/hello.txt",
            "startup_secs": 10
        })),
        1 => tool_reply("h2", "http_request", json!({
            "method": "GET",
            "url": format!("http://127.0.0.1:{web_port}/hello.txt"),
            "expect_status": 200
        })),
        2 => {
            let txt = last_tool_result_text(req);
            assert!(txt.contains("hello-from-web-service"), "body mismatch: {txt}");
            tool_reply("h3", "web_service", json!({"op": "logs", "name": "demo", "lines": 20}))
        }
        3 => tool_reply("h4", "web_service", json!({"op": "stop", "name": "demo"})),
        4 => tool_reply("h5", "plan_update", json!({
            "steps": [{"id": "S1", "title": "Test live HTTP", "phase": "verify", "acceptance": "200 OK", "status": "done", "evidence": [2]}]
        })),
        _ => tool_reply("h6", "finish", json!({"summary": "Live web service verified and stopped cleanly."})),
    }));

    let out = Command::new(bin())
        .args([
            "agent",
            "--root", repo.to_str().unwrap(),
            "--session", "s_web",
            "--port", &srv.port.to_string(),
            "--allow-run",
            "--exec-mode", "local",
            "--task", "Start web server, verify GET /hello.txt, check logs, stop.",
        ])
        .env("XDG_STATE_HOME", &state_home)
        .output()
        .unwrap();

    assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
    // Stopped service must no longer listen on web_port.
    assert!(TcpStream::connect(format!("127.0.0.1:{web_port}")).is_err());

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state_home);
}

#[test]
fn tight_ctx_triggers_compaction_and_auto_handoff_without_aborting() {
    let ws = temp_dir("handoff");
    let state_home = temp_dir("state_ho");
    let repo = ws.join("big");
    fs::create_dir_all(&repo).unwrap();
    // Each read ~ 3500 chars (~583 tok at chars_per_token=6). With base (~700 tok) and ctx=2048 (trigger=1474),
    // multiple reads must trigger multi-stage compaction and preserve omitted_turns > 0.
    fs::write(repo.join("a.txt"), format!("alpha\n{}", "A".repeat(3400))).unwrap();
    fs::write(repo.join("b.txt"), format!("beta\n{}", "B".repeat(3400))).unwrap();
    fs::write(repo.join("c.txt"), format!("gamma\n{}", "C".repeat(3400))).unwrap();
    init_git(&repo);

    let srv = MockServer::start(2048, 6, Arc::new(|idx, req| match idx {
        0 => tool_reply("t1", "read_file", json!({"path": "a.txt"})),
        1 => tool_reply("t2", "read_file", json!({"path": "b.txt"})),
        2 => tool_reply("t3", "read_file", json!({"path": "c.txt"})),
        3 => {
            let tail = req["messages"].as_array().unwrap().last().unwrap()["content"].as_str().unwrap_or("");
            assert!(!tail.contains("omitted=\"0\"") || req.to_string().contains("[pruned result"), "expected compaction: {tail}");
            tool_reply("t4", "plan_update", json!({
                "steps": [{"id": "S1", "title": "Inspect files", "phase": "explore", "acceptance": "Read files", "status": "done", "evidence": [1]}]
            }))
        }
        _ => tool_reply("t5", "finish", json!({"summary": "Completed seamlessly across tight-context compaction."})),
    }));

    let out = Command::new(bin())
        .args([
            "agent",
            "--root", repo.to_str().unwrap(),
            "--session", "s_handoff",
            "--port", &srv.port.to_string(),
            "--ctx", "2048",
            "--max-tokens", "256",
            "--max-handoffs", "3",
            "--task", "Inspect a.txt, b.txt, and c.txt",
        ])
        .env("XDG_STATE_HOME", &state_home)
        .output()
        .unwrap();

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout={stdout}\nstderr={stderr}");
    assert!(stdout.contains("Completed seamlessly across tight-context compaction."));

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state_home);
}

#[test]
fn resume_moves_pending_external_action_to_uncertain_without_replay() {
    let ws = temp_dir("crash");
    let state_home = temp_dir("state_crash");
    let repo = ws.join("repo");
    fs::create_dir_all(&repo).unwrap();
    fs::write(repo.join("file.txt"), "safe\n").unwrap();
    init_git(&repo);

    let canon = fs::canonicalize(&repo).unwrap();
    let sdir = state_home.join("rustingstrata/agent").join(root_hash_hex(&canon));
    fs::create_dir_all(&sdir).unwrap();
    let checkpoint = sdir.join("s_crash.json");

    let state_json = json!({
        "version": 2,
        "primary_root": canon,
        "active_root": canon,
        "active_worktree": "",
        "session": "s_crash",
        "conv": {
            "task": "Write file safely",
            "compacted_summary": "",
            "history": [],
            "omitted_turns": 0
        },
        "plan": {"steps": [], "revision": 0},
        "memory": {
            "working": {"goal": "Write file safely", "active_branch": "master", "active_worktree": "", "modified_files": [], "last_error": null, "open_questions": []},
            "episodic": [],
            "project": {"version": 1, "repo_root": canon, "entries": []},
            "evidence": [],
            "next_episodic_id": 1
        },
        "valid_evidence_ids": [1],
        "decisions": 1,
        "next_tool_id": 2,
        "handoffs": 0,
        "last_write_id": null,
        "last_verify_pass_id": null,
        "last_verify_attempt_id": null,
        "pending_external": {"id": 9, "tool": "write_file", "args": {"path": "danger.txt", "content": "boom"}},
        "uncertain_ops": [],
        "finished": null
    });
    fs::write(&checkpoint, serde_json::to_vec_pretty(&state_json).unwrap()).unwrap();

    let srv = MockServer::start(16384, 4, Arc::new(|idx, req| match idx {
        // Model attempts to replay the interrupted write_file.
        0 => tool_reply("r1", "write_file", json!({"path": "danger.txt", "content": "boom"})),
        1 => {
            let txt = last_tool_result_text(req);
            assert!(txt.contains("Blocked: identical external operation was interrupted earlier"), "got: {txt}");
            tool_reply("r2", "plan_update", json!({
                "steps": [{"id": "S1", "title": "Inspect post-crash", "phase": "explore", "acceptance": "Checked", "status": "done", "evidence": [1]}]
            }))
        }
        _ => tool_reply("r3", "finish", json!({"summary": "Recovered safely without replaying uncertain write."})),
    }));

    let out = Command::new(bin())
        .args([
            "agent",
            "--root", repo.to_str().unwrap(),
            "--session", "s_crash",
            "--resume",
            "--allow-write",
            "--port", &srv.port.to_string(),
        ])
        .env("XDG_STATE_HOME", &state_home)
        .output()
        .unwrap();

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout={stdout}\nstderr={stderr}");
    assert!(!repo.join("danger.txt").exists(), "uncertain pending write_file must not be replayed!");

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state_home);
}

#[test]
fn default_effort_and_append_only_messages_preserve_full_kv_prefix() {
    let ws = temp_dir("kv_prefix");
    let state_home = temp_dir("state_kv");
    let repo = ws.join("app");
    fs::create_dir_all(repo.join("src")).unwrap();
    fs::write(repo.join("src/lib.rs"), "pub fn id(x: i32) -> i32 { x }\n").unwrap();
    init_git(&repo);

    let seen_msgs = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Vec<Value>>::new()));
    let seen_c = Arc::clone(&seen_msgs);

    let srv = MockServer::start(16384, 4, Arc::new(move |idx, req| {
        assert_eq!(req["reasoning_effort"], "high");
        assert_eq!(req["chat_template_kwargs"]["preserve_thinking"], true);

        let cur = req["messages"].as_array().unwrap().clone();
        let mut hist = seen_c.lock().unwrap();
        if let Some(prev) = hist.last() {
            assert!(cur.len() > prev.len(), "expected append-only message growth: {} vs {}", cur.len(), prev.len());
            assert_eq!(&cur[..prev.len()], &prev[..], "prior turns must stay byte-identical on turn {idx}");
            assert_ne!(cur.last().unwrap()["role"], "user", "must not append volatile trailing user block");
        }
        hist.push(cur.clone());
        drop(hist);

        match idx {
            0 => json!({
                "choices": [{
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "reasoning_content": "Pensamento turno 0",
                        "tool_calls": [{
                            "id": "call_0",
                            "type": "function",
                            "function": {"name": "repo_map", "arguments": "{}"}
                        }]
                    }
                }]
            }),
            1 => {
                assert_eq!(cur[2]["reasoning_content"], "Pensamento turno 0");
                assert!(cur[3]["content"].as_str().unwrap().contains("<runtime_state"));
                json!({
                    "choices": [{
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "reasoning_content": "Pensamento turno 1",
                            "tool_calls": [{
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "plan_update",
                                    "arguments": json!({"steps": [{
                                        "id": "S1",
                                        "title": "Inspect",
                                        "phase": "explore",
                                        "acceptance": "Mapped repo",
                                        "status": "done",
                                        "evidence": [1]
                                    }]}).to_string()
                                }
                            }]
                        }
                    }]
                })
            }
            _ => {
                assert_eq!(cur[4]["reasoning_content"], "Pensamento turno 1");
                tool_reply("call_2", "finish", json!({"summary": "Prefix stayed append-only cleanly."}))
            }
        }
    }));

    let out = Command::new(bin())
        .args([
            "agent",
            "--root", repo.to_str().unwrap(),
            "--session", "s_kv_prefix",
            "--port", &srv.port.to_string(),
            "--task", "Check repository layout",
        ])
        .env("XDG_STATE_HOME", &state_home)
        .env("XDG_CACHE_HOME", &ws)
        .output()
        .unwrap();

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout={stdout}\nstderr={stderr}");
    assert_eq!(seen_msgs.lock().unwrap().len(), 3);

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state_home);
}

#[test]
fn review_gate_catches_dom_mismatch_and_blocks_secrets() {
    let ws = temp_dir("review_gate");
    let state_home = temp_dir("state_rg");
    let repo = ws.join("web");
    fs::create_dir_all(&repo).unwrap();
    fs::write(repo.join("README.md"), "# Demo\n").unwrap();
    init_git(&repo);

    let synthetic_tok = ["ghp_", "0123456789abcdef012345"].concat();
    let tok_c = synthetic_tok.clone();
    let srv = MockServer::start(16384, 4, Arc::new(move |idx, req| match idx {
        0 => json!({
            "choices": [{
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {
                            "id": "g1",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json!({"path": "index.html", "content": "<canvas id=\"game-canvas\"></canvas><script src=\"game.js\"></script>", "overwrite": true}).to_string()
                            }
                        },
                        {
                            "id": "g2",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json!({"path": "game.js", "content": "const c = document.getElementById('game');", "overwrite": true}).to_string()
                            }
                        }
                    ]
                }
            }]
        }),
        1 => tool_reply("g3", "plan_update", json!({
            "steps": [{"id": "S1", "title": "Write HTML and JS", "phase": "implement", "acceptance": "Files saved", "status": "done", "evidence": [1, 2]}]
        })),
        2 => tool_reply("g4", "review_work", json!({"summary": "Initial check"})),
        3 => {
            let err_txt = last_tool_result_text(req);
            assert!(err_txt.contains("DOM mismatch") && err_txt.contains("game"), "expected DOM mismatch, got: {err_txt}");
            let bad_js = format!("const c = document.getElementById('game-canvas');\nconst tok = '{tok_c}';\n");
            tool_reply("g5", "write_file", json!({"path": "game.js", "content": bad_js, "overwrite": true}))
        }
        4 => tool_reply("g6", "review_work", json!({"summary": "Recheck after DOM fix"})),
        5 => {
            let err_txt = last_tool_result_text(req);
            assert!(err_txt.contains("GitHub token"), "expected secret blocker, got: {err_txt}");
            tool_reply("g7", "write_file", json!({"path": "game.js", "content": "const c = document.getElementById('game-canvas');\n", "overwrite": true}))
        }
        6 => tool_reply("g8", "review_work", json!({"summary": "DOM contract and secret check pass cleanly"})),
        _ => tool_reply("g9", "finish", json!({"summary": "Cleanly fixed DOM contract drift and removed secret before finish."})),
    }));

    let out = Command::new(bin())
        .args([
            "agent",
            "--root", repo.to_str().unwrap(),
            "--session", "s_review_gate",
            "--port", &srv.port.to_string(),
            "--allow-write",
            "--task", "Build game UI and script cleanly",
        ])
        .env("XDG_STATE_HOME", &state_home)
        .output()
        .unwrap();

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout={stdout}\nstderr={stderr}");
    assert!(!fs::read_to_string(repo.join("game.js")).unwrap().contains("ghp_"));

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state_home);
}

#[test]
fn auto_checkpoint_and_git_rollback_recover_from_regression() {
    let ws = temp_dir("rollback_flow");
    let state_home = temp_dir("state_rb");
    let repo = ws.join("pyapp");
    fs::create_dir_all(&repo).unwrap();
    fs::write(repo.join("app.py"), "def add(a, b):\n    return 0\n").unwrap();
    fs::write(repo.join("test_app.py"), "import unittest\nimport app\n\nclass AddTest(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(app.add(2, 3), 5)\n").unwrap();
    init_git(&repo);

    let srv = MockServer::start(16384, 4, Arc::new(|idx, req| match idx {
        0 => tool_reply("r1", "write_file", json!({
            "path": "app.py",
            "content": "def add(a, b):\n    return a + b\n",
            "overwrite": true
        })),
        1 => tool_reply("r2", "run_cmd", json!({"command": "python3 -B -c \"import app; assert app.add(2, 3) == 5\""})),
        2 => tool_reply("r3", "plan_update", json!({
            "steps": [
                {"id": "S1", "title": "Implement add()", "phase": "implement", "acceptance": "add passes", "status": "done", "evidence": [1, 2]},
                {"id": "S2", "title": "Refine add()", "phase": "verify", "depends_on": ["S1"], "acceptance": "Tests green", "status": "in_progress"}
            ]
        })),
        3 => {
            let txt = last_tool_result_text(req);
            assert!(txt.contains("Checkpoint: "), "expected auto-checkpoint in plan_update: {txt}");
            // Introduce a regression.
            tool_reply("r4", "write_file", json!({
                "path": "app.py",
                "content": "def add(a, b):\n    return a - b - 10\n",
                "overwrite": true
            }))
        }
        4 => tool_reply("r5", "run_cmd", json!({"command": "python3 -B -c \"import app; assert app.add(2, 3) == 5\""})),
        5 => tool_reply("r6", "run_cmd", json!({"command": "python3 -B -c \"import app; assert app.add(2, 3) == 5\""})),
        6 => {
            let txt = last_tool_result_text(req);
            assert!(txt.contains("[RECOVERY HINT]") && txt.contains("git_rollback"), "expected rollback hint: {txt}");
            tool_reply("r7", "git_rollback", json!({"op": "restore_file", "target": "HEAD", "path": "app.py"}))
        }
        7 => tool_reply("r8", "run_cmd", json!({"command": "python3 -B -c \"import app; assert app.add(2, 3) == 5\""})),
        8 => tool_reply("r9", "plan_update", json!({
            "steps": [
                {"id": "S1", "title": "Implement add()", "phase": "implement", "acceptance": "add passes", "status": "done", "evidence": [1, 2]},
                {"id": "S2", "title": "Refine add()", "phase": "verify", "depends_on": ["S1"], "acceptance": "Tests green", "status": "done", "evidence": [8]}
            ]
        })),
        9 => tool_reply("r10", "review_work", json!({"summary": "Restored good checkpoint and re-verified add()"})),
        _ => tool_reply("r11", "finish", json!({"summary": "Recovered from regression via git_rollback checkpoint."})),
    }));

    let out = Command::new(bin())
        .args([
            "agent",
            "--root", repo.to_str().unwrap(),
            "--session", "s_rb",
            "--port", &srv.port.to_string(),
            "--allow-write",
            "--allow-run",
            "--allow-git-write",
            "--exec-mode", "local",
            "--task", "Implement add() and keep tests passing",
        ])
        .env("XDG_STATE_HOME", &state_home)
        .output()
        .unwrap();

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout={stdout}\nstderr={stderr}");
    assert!(fs::read_to_string(repo.join("app.py")).unwrap().contains("a + b"));

    let git_log = Command::new("/usr/bin/git")
        .arg("-C")
        .arg(&repo)
        .args(["log", "--oneline"])
        .output()
        .unwrap();
    let log_str = String::from_utf8_lossy(&git_log.stdout);
    assert!(log_str.contains("chore(agent): checkpoint rev"), "git log missing auto-checkpoint: {log_str}");

    let _ = fs::remove_dir_all(&ws);
    let _ = fs::remove_dir_all(&state_home);
}
