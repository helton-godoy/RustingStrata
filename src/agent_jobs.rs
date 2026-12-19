//! Persistent, single-worker tasks owned by the inference server.
use crate::agent;
use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fs, path::{Path, PathBuf}, sync::{Arc, Mutex}, time::Duration};

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Job {
    id: String,
    project: String,
    root: PathBuf,
    task: String,
    run_checks: bool,
    status: Status,
    message: String,
    #[serde(default)]
    generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Status { Queued, Running, Paused, Cancelled, Completed, Blocked }

#[derive(Parser)]
struct AgentInvocation {
    #[command(flatten)]
    args: agent::Args,
}

pub(super) struct Queue {
    state: PathBuf,
    store: PathBuf,
    jobs: Mutex<Vec<Job>>,
    _lock: fs::File,
}

impl Queue {
    pub(super) fn open(store: &Path, address: std::net::SocketAddr, keys: Arc<std::sync::RwLock<crate::serve::Keys>>) -> Result<Arc<Self>> {
        let dir = store.join("agent-jobs");
        fs::create_dir_all(&dir)?;
        let lock = fs::OpenOptions::new().create(true).truncate(false).write(true).open(dir.join("queue.lock"))?;
        lock.try_lock().context("agent queue is owned by another server")?;
        let state = dir.join("queue.json");
        let jobs: Vec<Job> = match fs::read(&state) {
            Ok(bytes) => serde_json::from_slice(&bytes).context("agent queue file is invalid")?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e.into()),
        };
        let queue = Arc::new(Self { state, store: store.to_owned(), jobs: Mutex::new(jobs), _lock: lock });
        queue.update(|jobs| {
            for job in jobs {
                if job.status == Status::Running {
                    job.status = Status::Queued;
                    job.message = "Recovered after server restart. Checking project and checkpoint.".into();
                }
            }
            Ok(())
        })?;
        let worker = queue.clone();
        let address = if address.ip().is_unspecified() {
            std::net::SocketAddr::new(
                if address.is_ipv4() { std::net::Ipv4Addr::LOCALHOST.into() } else { std::net::Ipv6Addr::LOCALHOST.into() },
                address.port(),
            )
        } else { address };
        std::thread::Builder::new().name("agent-queue".into()).spawn(move || {
            loop {
                match worker.next() {
                    Ok(Some(job)) => {
                        let key = keys.read().unwrap_or_else(|e| e.into_inner()).admin.clone();
                        let outcome = worker.execute(&job, &format!("http://{address}"), key);
                        if let Err(error) = worker.update(|jobs| {
                            let current = jobs.iter_mut().find(|current| current.id == job.id).context("job disappeared")?;
                            if current.status == Status::Running && current.generation == job.generation {
                                (current.status, current.message) = match &outcome {
                                    Ok(summary) => (Status::Completed, summary.clone()),
                                    Err(error) => (Status::Blocked, format!("{error:#}")),
                                };
                            }
                            Ok(())
                        }) {
                            eprintln!("Could not persist agent job result: {error:#}");
                            return;
                        }
                    }
                    Ok(None) => std::thread::sleep(Duration::from_millis(250)),
                    Err(error) => {
                        eprintln!("Could not claim agent job: {error:#}");
                        return;
                    }
                }
            }
        })?;
        Ok(queue)
    }

    fn update<T>(&self, apply: impl FnOnce(&mut Vec<Job>) -> Result<T>) -> Result<T> {
        let mut guarded = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let mut candidate = guarded.clone();
        let result = apply(&mut candidate)?;
        agent::write_server_state(&self.state, &serde_json::to_vec(&candidate)?)?;
        *guarded = candidate;
        Ok(result)
    }

    fn next(&self) -> Result<Option<Job>> {
        if !self.jobs.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|job| job.status == Status::Queued) {
            return Ok(None);
        }
        self.update(|jobs| {
            let Some(job) = jobs.iter_mut().find(|job| job.status == Status::Queued) else { return Ok(None) };
            job.status = Status::Running;
            job.generation += 1;
            job.message = "Running".into();
            Ok(Some(job.clone()))
        })
    }

    fn project_root(&self, project: &str) -> Result<PathBuf> {
        let record = rusting_strata::chats::read(&self.store, "projects", project).map_err(|(_, error)| anyhow::anyhow!(error))?;
        let folder = record["folder"].as_str().filter(|path| !path.is_empty()).context("Prepare or adopt a persistent project folder first")?;
        rusting_strata::sandbox::project_folder(&self.store, project, folder).map_err(|(_, error)| anyhow::anyhow!(error))
    }

    fn execute(&self, job: &Job, url: &str, key: Option<String>) -> Result<String> {
        ensure!(self.project_root(&job.project)? == job.root, "project root has changed since the job was queued");
        let _workspace = rusting_strata::sandbox::Busy::run(&job.root.to_string_lossy()).map_err(|(_, error)| anyhow::anyhow!(error))?;
        let ctx = rusting_strata::CTX.load(std::sync::atomic::Ordering::Relaxed);
        ensure!(ctx >= 1024, "the inference server has no configured context");
        let root = job.root.to_str().context("project path is not valid UTF-8")?;
        let context = ctx.to_string();
        let output = (ctx / 4).min(3072).to_string();
        let mut cmd = vec!["agent", "--root", root, "--session", &job.id, "--url", url,
            "--ctx", &context, "--max-tokens", &output, "--allow-write"];
        if job.run_checks {
            cmd.extend(["--allow-run", "--exec-mode", "bwrap"]);
        }
        if agent::has_checkpoint(&job.root, &job.id)? {
            cmd.push("--resume");
        } else {
            // Inline form permits prompts that start with a dash.
            let task = format!("--task={}", job.task);
            cmd.push(&task);
            let args = AgentInvocation::try_parse_from(cmd)?.args;
            return self.run_job(job, args, key);
        }
        self.run_job(job, AgentInvocation::try_parse_from(cmd)?.args, key)
    }

    fn run_job(&self, job: &Job, args: agent::Args, key: Option<String>) -> Result<String> {
        agent::run_controlled(args, key, &|| {
            self.jobs.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|current| {
                current.id == job.id && current.generation == job.generation && current.status == Status::Running
            }) && self.project_root(&job.project).is_ok_and(|root| root == job.root)
        })
    }

    pub(super) fn answer(&self, method: &str, body: &[u8]) -> Result<Value> {
        if method == "GET" {
            let jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
            return Ok(json!({"jobs": *jobs}));
        }
        let data: Value = serde_json::from_slice(body)?;
        let id = data["id"].as_str().filter(|id| rusting_strata::sandbox::chat_ok(id)).context("invalid job id")?;
        let action = data["action"].as_str().context("missing action")?;
        if action == "start" {
            let project = data["project"].as_str().context("missing project id")?;
            let task = data["task"].as_str().filter(|t| !t.trim().is_empty() && t.len() <= 32000).context("invalid task")?;
            let root = self.project_root(project)?;
            return self.update(|jobs| {
                if let Some(job) = jobs.iter().find(|job| job.id == id) {
                    ensure!(job.project == project && job.task == task && job.run_checks == (data["run_checks"] == true), "job id belongs to another request");
                    return Ok(json!(job));
                }
                ensure!(!jobs.iter().any(|job| job.project == project && matches!(job.status, Status::Queued | Status::Running | Status::Paused)), "project already has an active job");
                let job = Job {
                    id: id.into(), project: project.into(), root, task: task.into(),
                    run_checks: data["run_checks"] == true, status: Status::Queued,
                    message: "Queued".into(), generation: 0,
                };
                let result = json!(job);
                jobs.push(job);
                Ok(result)
            });
        }
        self.update(|jobs| {
            let job = jobs.iter_mut().find(|job| job.id == id).context("unknown job")?;
            job.status = match (action, job.status) {
                ("pause", Status::Queued | Status::Running) => Status::Paused,
                ("cancel", Status::Queued | Status::Running | Status::Paused | Status::Blocked) => Status::Cancelled,
                ("resume", Status::Paused | Status::Blocked) => Status::Queued,
                _ => bail!("cannot {action} job in state {:?}", job.status),
            };
            job.message = format!("Requested {action}; running tools reach a checkpoint before stopping.");
            Ok(json!(job))
        })
    }
}
