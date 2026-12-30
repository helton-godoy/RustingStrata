//! Persistent, single-worker tasks owned by the inference server.
mod activity;
mod artifacts;
mod archive;

use crate::agent;
use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};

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
enum Status {
    Queued,
    Running,
    Paused,
    Cancelled,
    Completed,
    Blocked,
}

#[derive(Parser)]
struct AgentInvocation {
    #[command(flatten)]
    args: agent::Args,
}

pub(super) struct Queue {
    state: PathBuf,
    store: PathBuf,
    jobs: Mutex<Vec<Job>>,
    checks: OnceLock<std::result::Result<(), String>>,
    _lock: fs::File,
}

fn activity_enabled() -> bool {
    std::env::var_os("STRATA_AGENT_ACTIVITY").as_deref() != Some(std::ffi::OsStr::new("0"))
}

fn retry_inference<T>(
    mut attempt: impl FnMut(bool) -> Result<T>,
    mut wait: impl FnMut(Duration) -> bool,
) -> Result<T> {
    // Bound the total wait and retry only failures identified by the inference client.
    let delays = [2, 4, 8, 16, 30, 30];
    for index in 0..=delays.len() {
        match attempt(index != 0) {
            Ok(value) => return Ok(value),
            Err(error) if error.downcast_ref::<agent::InferenceUnavailable>().is_some() => {
                let Some(delay) = delays.get(index) else { return Err(error) };
                if !wait(Duration::from_secs(*delay)) {
                    return Err(error.context("inference recovery interrupted"));
                }
            }
            Err(error) => return Err(error),
        }
    }
    unreachable!()
}

fn plan_projection(plan: &agent::plan::Plan) -> Value {
    let ready: std::collections::BTreeSet<&str> = plan
        .ready_steps()
        .into_iter()
        .map(|step| step.id.as_str())
        .collect();
    let steps: Vec<_> = plan
        .steps
        .iter()
        .map(|step| {
            json!({
                "id": step.id,
                "title": step.title.chars().take(240).collect::<String>(),
                "phase": step.phase,
                "status": step.status,
                "depends_on": step.depends_on,
                "evidence": step.evidence,
                "acceptance": step.acceptance.chars().take(512).collect::<String>(),
                "attempts": step.attempts,
                "reflection": step.reflection.as_ref().map(|text| text.chars().take(512).collect::<String>()),
                "ready": ready.contains(step.id.as_str()),
            })
        })
        .collect();
    json!({"revision": plan.revision, "steps": steps})
}

impl Queue {
    pub(super) fn open(
        store: &Path,
        address: std::net::SocketAddr,
        keys: Arc<std::sync::RwLock<crate::serve::Keys>>,
    ) -> Result<Arc<Self>> {
        let dir = store.join("agent-jobs");
        fs::create_dir_all(&dir)?;
        let lock = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.join("queue.lock"))?;
        lock.try_lock()
            .context("agent queue is owned by another server")?;
        let state = dir.join("queue.json");
        let jobs: Vec<Job> = match fs::read(&state) {
            Ok(bytes) => serde_json::from_slice(&bytes).context("agent queue file is invalid")?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e.into()),
        };
        for job in &jobs {
            if rusting_strata::sandbox::chat_ok(&job.id) {
                let history_path = dir.join("activity").join(&job.id).with_extension("json");
                if let Err(error) = activity::History::purge_expired(&history_path) {
                    eprintln!("Could not expire agent activity for {}: {error:#}", job.id);
                }
            }
        }
        let projects: std::collections::BTreeSet<_> = jobs.iter().map(|job| &job.project).collect();
        for project in projects {
            if let Err(error) = artifacts::purge_project(&state, project) {
                eprintln!("Could not expire agent artifacts: {error:#}");
            }
            if let Err(error) = archive::purge_project(&state, project) {
                eprintln!("Could not expire archived agent activity: {error:#}");
            }
        }
        let queue = Arc::new(Self {
            state,
            store: store.to_owned(),
            jobs: Mutex::new(jobs),
            checks: OnceLock::new(),
            _lock: lock,
        });
        queue.update(|jobs| {
            for job in jobs {
                if job.status == Status::Running {
                    job.status = Status::Queued;
                    job.message =
                        "Recovered after server restart. Checking project and checkpoint.".into();
                }
            }
            Ok(())
        })?;
        let worker = queue.clone();
        let address = if address.ip().is_unspecified() {
            std::net::SocketAddr::new(
                if address.is_ipv4() {
                    std::net::Ipv4Addr::LOCALHOST.into()
                } else {
                    std::net::Ipv6Addr::LOCALHOST.into()
                },
                address.port(),
            )
        } else {
            address
        };
        std::thread::Builder::new()
            .name("agent-queue".into())
            .spawn(move || {
                loop {
                    match worker.next() {
                        Ok(Some(job)) => {
                            let key = keys.read().unwrap_or_else(|e| e.into_inner()).admin.clone();
                            let outcome = worker.execute(&job, &format!("http://{address}"), key);
                            if let Err(error) = worker.update(|jobs| {
                                let current = jobs
                                    .iter_mut()
                                    .find(|current| current.id == job.id)
                                    .context("job disappeared")?;
                                if current.status == Status::Running
                                    && current.generation == job.generation
                                {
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
        if !self
            .jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|job| job.status == Status::Queued)
        {
            return Ok(None);
        }
        self.update(|jobs| {
            let Some(job) = jobs.iter_mut().find(|job| job.status == Status::Queued) else {
                return Ok(None);
            };
            job.status = Status::Running;
            job.generation += 1;
            job.message = "Running".into();
            Ok(Some(job.clone()))
        })
    }

    fn project_root(&self, project: &str) -> Result<PathBuf> {
        let record = rusting_strata::chats::read(&self.store, "projects", project)
            .map_err(|(_, error)| anyhow::anyhow!(error))?;
        let folder = record["folder"]
            .as_str()
            .filter(|path| !path.is_empty())
            .context("Prepare or adopt a persistent project folder first")?;
        rusting_strata::sandbox::project_folder(&self.store, project, folder)
            .map_err(|(_, error)| anyhow::anyhow!(error))
    }

    fn is_running(&self, job: &Job) -> bool {
        self.jobs.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|current| {
            current.id == job.id && current.generation == job.generation && current.status == Status::Running
        }) && self.project_root(&job.project).is_ok_and(|root| root == job.root)
    }

    fn execute(&self, job: &Job, url: &str, key: Option<String>) -> Result<String> {
        ensure!(
            self.project_root(&job.project)? == job.root,
            "project root has changed since the job was queued"
        );
        let _workspace = rusting_strata::sandbox::Busy::run(&job.root.to_string_lossy())
            .map_err(|(_, error)| anyhow::anyhow!(error))?;
        let ctx = rusting_strata::CTX.load(std::sync::atomic::Ordering::Relaxed);
        ensure!(
            ctx >= 1024,
            "the inference server has no configured context"
        );
        let root = job
            .root
            .to_str()
            .context("project path is not valid UTF-8")?;
        let context = ctx.to_string();
        let output = (ctx / 4).min(3072).to_string();
        // Persisted jobs stop on completion, intervention, or failed recovery.
        // The interactive CLI's absolute turn cap would also block their resume.
        let turns = usize::MAX.to_string();
        let mut cmd = vec![
            "agent",
            "--root",
            root,
            "--session",
            &job.id,
            "--url",
            url,
            "--ctx",
            &context,
            "--max-tokens",
            &output,
            "--max-steps",
            &turns,
            "--allow-write",
        ];
        if job.run_checks {
            self.require_checks()?;
            cmd.extend(["--allow-run", "--exec-mode", "project-checks"]);
        }
        let task = format!("--task={}", job.task);
        if agent::has_checkpoint(&job.root, &job.id)? {
            cmd.push("--resume");
        } else {
            // Inline form permits prompts that start with a dash.
            cmd.push(&task);
        }
        let args = AgentInvocation::try_parse_from(cmd)?.args;
        retry_inference(|retry| {
            ensure!(self.is_running(job), "execution paused at checkpoint");
            let mut invocation = args.clone();
            if retry {
                ensure!(agent::has_checkpoint(&job.root, &job.id)?, "inference recovery requires a checkpoint");
                invocation.resume = true;
                invocation.task = None;
            }
            self.run_job(job, invocation, key.clone())
        }, |delay| {
            let _ = self.update(|jobs| {
                if let Some(current) = jobs.iter_mut().find(|current| current.id == job.id
                    && current.generation == job.generation && current.status == Status::Running) {
                    current.message = format!("Inference unavailable. Retrying from checkpoint in {}s.", delay.as_secs());
                }
                Ok(())
            });
            let deadline = std::time::Instant::now() + delay;
            while std::time::Instant::now() < deadline {
                if !self.is_running(job) { return false; }
                std::thread::sleep(Duration::from_millis(250).min(deadline.saturating_duration_since(std::time::Instant::now())));
            }
            self.is_running(job)
        })
    }

    fn run_job(&self, job: &Job, args: agent::Args, key: Option<String>) -> Result<String> {
        ensure!(rusting_strata::sandbox::chat_ok(&job.id), "invalid stored job id");
        let observation_enabled = activity_enabled();
        let history_path = self.state.with_file_name("activity").join(&job.id).with_extension("json");
        let plan_path = history_path.with_extension("plan.json");
        let published_plan = std::cell::Cell::new(None);
        let history = std::cell::RefCell::new(if observation_enabled {
            match activity::History::load(&history_path) {
                Ok(mut history) => {
                    if history.events.len() >= activity::HOT_LIMIT
                        && let Some(oldest) = history.events.front()
                        && let Err(error) = archive::append(&self.state, &job.project, &job.id, oldest)
                    {
                        eprintln!("Could not archive agent activity before recovery: {error:#}");
                    }
                    if let Some(event) = history.reconcile(job.generation) {
                        if let Ok(json) = serde_json::to_string(event) {
                            eprintln!("agent activity job={} {json}", job.id);
                        }
                        if let Err(error) = history.save(&history_path) {
                            eprintln!("Could not persist interrupted agent activity: {error:#}");
                        }
                    }
                    Some(history)
                }
                Err(error) => {
                    eprintln!("agent activity unavailable: {error:#}");
                    None
                }
            }
        } else {
            None
        });
        let observe = |activity: agent::events::Activity| {
            let mut history = history.borrow_mut();
            if let Some(records) = history.as_mut() {
                if records.events.len() >= activity::HOT_LIMIT
                    && let Some(oldest) = records.events.front()
                    && let Err(error) = archive::append(&self.state, &job.project, &job.id, oldest)
                {
                    eprintln!("Could not archive agent activity: {error:#}");
                }
                let persisted = records
                    .record(job.generation, activity.clone())
                    .and_then(|event| {
                        if let Some(payload) = activity.artifact.as_ref() {
                            let evidence = json!({"activity": event.activity, "evidence": payload});
                            match artifacts::save(&self.state, &job.project, &job.id, event.seq, &evidence) {
                                Ok(()) => event.artifact = true,
                                Err(error) => eprintln!("Could not store agent evidence: {error:#}"),
                            }
                        }
                        Ok(serde_json::to_string(event)?)
                    })
                    .and_then(|json| {
                        records.save(&history_path)?;
                        Ok(json)
                    });
                match persisted {
                    Ok(json) => {
                        eprintln!("agent activity job={} {json}", job.id);
                        return;
                    }
                    Err(error) => {
                        eprintln!("agent activity could not be saved: {error:#}");
                        *history = None;
                    }
                }
            }
            if let Ok(json) = serde_json::to_string(&activity) {
                eprintln!("agent activity job={} generation={} {json}", job.id, job.generation);
            }
        };
        agent::run_controlled(
            args,
            key,
            true,
            &|| self.is_running(job),
            &|turn, next, plan| {
                if observation_enabled && published_plan.get() != Some(plan.revision) {
                    let projection = plan_projection(plan);
                    match serde_json::to_vec(&projection)
                        .map_err(anyhow::Error::from)
                        .and_then(|bytes| agent::write_server_state(&plan_path, &bytes))
                    {
                        Ok(()) => published_plan.set(Some(plan.revision)),
                        Err(error) => eprintln!("Could not publish agent plan: {error:#}"),
                    }
                }
                if let Err(error) = self.update(|jobs| {
                    if let Some(current) = jobs.iter_mut().find(|current| {
                        current.id == job.id
                            && current.generation == job.generation
                            && current.status == Status::Running
                    }) {
                        current.message = if next.is_empty() {
                            format!("Checkpoint after turn {turn}")
                        } else {
                            format!("Checkpoint after turn {turn}. Next step: {next}")
                        };
                    }
                    Ok(())
                }) {
                    eprintln!("Could not persist agent progress: {error:#}");
                }
            },
            observation_enabled.then_some(&observe as &dyn Fn(agent::events::Activity)),
        )
    }

    fn checks(&self) -> &std::result::Result<(), String> {
        self.checks.get_or_init(|| agent::tools::project_checks_available().map_err(|err| format!("{err:#}")))
    }

    fn require_checks(&self) -> Result<()> {
        self.checks().as_ref().map(|_| ()).map_err(|err| anyhow::anyhow!("{err}"))
    }

    pub(super) fn observe(&self, path: &str) -> Result<Value> {
        let (route, query) = path.split_once('?').unwrap_or((path, ""));
        let tail = route.strip_prefix("/api/agent/jobs/").context("invalid activity route")?;
        let (id, view) = tail.split_once('/').context("missing activity view")?;
        ensure!(rusting_strata::sandbox::chat_ok(id), "invalid job id");
        let job = self.jobs.lock().unwrap_or_else(|e| e.into_inner())
            .iter().find(|job| job.id == id).cloned().context("unknown job")?;
        ensure!(self.project_root(&job.project)? == job.root, "project root changed");

        if let Some(seq) = view.strip_prefix("artifacts/") {
            let seq = seq.parse::<u64>().context("invalid artifact sequence")?;
            return artifacts::read(&self.state, &job.project, id, seq);
        }
        if view == "pinned" {
            return Ok(json!({"sequences": artifacts::pinned_for_job(&self.state, &job.project, id)?}));
        }
        if view == "archive" {
            let before = query.split('&').filter_map(|part| part.split_once('='))
                .find(|(key, _)| *key == "before")
                .context("missing archive cursor")?.1.parse::<u64>().context("invalid archive cursor")?;
            return archive::page(&self.state, &job.project, id, before);
        }

        let history_path = self.state.with_file_name("activity").join(id).with_extension("json");
        let history = activity::History::load(&history_path);
        if view == "snapshot" {
            let plan = fs::read(history_path.with_extension("plan.json")).ok()
                .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok());

            return Ok(json!({
                "id": job.id, "project": job.project, "generation": job.generation,
                "status": job.status, "plan": plan, "latest": history.as_ref().ok().map(|h| h.latest),
                "activity_available": history.is_ok(),
                "activity_enabled": activity_enabled(),
                "activity": history.as_ref().ok().and_then(|h| h.events.back()),
                "synced_at": activity::unix_ms(),
            }));
        }
        ensure!(view == "events", "unknown activity view");
        let history = history.context("activity history unavailable")?;
        let (mut after, mut limit) = (0_u64, 100_usize);
        for (key, value) in query.split('&').filter_map(|part| part.split_once('=')) {
            match key {
                "after" => after = value.parse().context("invalid activity cursor")?,
                "limit" => limit = value.parse::<usize>().context("invalid activity limit")?.clamp(1, 100),
                _ => {}
            }
        }
        let earliest = history.events.front().map_or(history.latest.saturating_add(1), |event| event.seq);
        let gap = after > history.latest || after.saturating_add(1) < earliest;
        let cursor = if after > history.latest { 0 } else { after };
        let events: Vec<_> = history.events.iter().filter(|event| event.seq > cursor)
            .take(limit).collect();
        let next = events.last().map_or(history.latest, |event| event.seq);
        Ok(json!({
            "events": events, "next": next, "latest": history.latest, "gap": gap,
            "has_more": next < history.latest,
        }))
    }

    pub(super) fn answer(&self, method: &str, body: &[u8]) -> Result<Value> {
        if method == "GET" {
            let checks = self.checks();
            let jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
            return Ok(json!({
                "jobs": *jobs,
                "checks": {"available": checks.is_ok(), "error": checks.as_ref().err()}
            }));
        }
        let data: Value = serde_json::from_slice(body)?;
        let id = data["id"]
            .as_str()
            .filter(|id| rusting_strata::sandbox::chat_ok(id))
            .context("invalid job id")?;
        let action = data["action"].as_str().context("missing action")?;
        if action == "pin_artifact" {
            let job = self.jobs.lock().unwrap_or_else(|e| e.into_inner())
                .iter().find(|job| job.id == id).cloned().context("unknown job")?;
            ensure!(self.project_root(&job.project)? == job.root, "project root changed");
            let seq = data["seq"].as_u64().context("invalid artifact sequence")?;
            let pinned = data["pinned"].as_bool().context("invalid pin state")?;
            artifacts::set_pin(&self.state, &job.project, id, seq, pinned)?;
            return Ok(json!({"seq": seq, "pinned": pinned}));
        }
        if action == "start" {
            let project = data["project"].as_str().context("missing project id")?;
            let task = data["task"]
                .as_str()
                .filter(|t| !t.trim().is_empty() && t.len() <= 32000)
                .context("invalid task")?;
            let root = self.project_root(project)?;
            let run_checks = data["run_checks"] == true;
            return self.update(|jobs| {
                if let Some(job) = jobs.iter().find(|job| job.id == id) {
                    ensure!(
                        job.project == project
                            && job.task == task
                            && job.run_checks == run_checks,
                        "job id belongs to another request"
                    );
                    return Ok(json!(job));
                }
                if run_checks {
                    self.require_checks()?;
                }
                ensure!(
                    !jobs.iter().any(|job| job.project == project
                        && matches!(
                            job.status,
                            Status::Queued | Status::Running | Status::Paused
                        )),
                    "project already has an active job"
                );
                let job = Job {
                    id: id.into(),
                    project: project.into(),
                    root,
                    task: task.into(),
                    run_checks,
                    status: Status::Queued,
                    message: "Queued".into(),
                    generation: 0,
                };
                let result = json!(job);
                jobs.push(job);
                Ok(result)
            });
        }
        self.update(|jobs| {
            let job = jobs
                .iter_mut()
                .find(|job| job.id == id)
                .context("unknown job")?;
            job.status = match (action, job.status) {
                ("pause", Status::Queued | Status::Running) => Status::Paused,
                ("cancel", Status::Queued | Status::Running | Status::Paused | Status::Blocked) => {
                    Status::Cancelled
                }
                ("resume", Status::Paused | Status::Blocked) => Status::Queued,
                _ => bail!("cannot {action} job in state {:?}", job.status),
            };
            job.message =
                format!("Requested {action}; running tools reach a checkpoint before stopping.");
            Ok(json!(job))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_projection_keeps_blocking_context_and_attempts() {
        let plan: agent::plan::Plan = serde_json::from_value(json!({
            "revision": 3,
            "steps": [{
                "id": "audit-notes",
                "title": "Auditar critérios",
                "phase": "explore",
                "depends_on": [],
                "acceptance": "Ler notes1.md até notes8.md",
                "status": "blocked",
                "evidence": [],
                "attempts": 2,
                "reflection": "notes4.md não pôde ser lido"
            }, {
                "id": "fix-title",
                "title": "Corrigir título",
                "phase": "implement",
                "depends_on": ["audit-notes"],
                "acceptance": "Título esperado",
                "status": "pending",
                "evidence": []
            }, {
                "id": "independent",
                "title": "Atualizar documentação",
                "phase": "plan",
                "depends_on": [],
                "acceptance": "Documentação revisada",
                "status": "pending",
                "evidence": []
            }]
        })).unwrap();
        let projection = plan_projection(&plan);
        assert_eq!(projection["revision"], 3);
        assert_eq!(projection["steps"][0]["phase"], "explore");
        assert_eq!(projection["steps"][0]["acceptance"], "Ler notes1.md até notes8.md");
        assert_eq!(projection["steps"][0]["attempts"], 2);
        assert_eq!(projection["steps"][0]["reflection"], "notes4.md não pôde ser lido");
        assert_eq!(projection["steps"][0]["ready"], false);
        assert_eq!(projection["steps"][1]["attempts"], 0);
        assert_eq!(projection["steps"][1]["reflection"], Value::Null);
        assert_eq!(projection["steps"][1]["ready"], false);
        assert_eq!(projection["steps"][2]["ready"], true);
    }

    #[test]
    fn inference_recovery_resumes_only_transient_failures_and_is_bounded() {
        let mut attempts = Vec::new();
        let mut delays = Vec::new();
        let result = retry_inference(|resume| {
            attempts.push(resume);
            if attempts.len() < 3 {
                Err(agent::InferenceUnavailable("HTTP 503".into()).into())
            } else {
                Ok("done")
            }
        }, |delay| { delays.push(delay.as_secs()); true });
        assert_eq!(result.unwrap(), "done");
        assert_eq!(attempts, [false, true, true]);
        assert_eq!(delays, [2, 4]);

        let mut count = 0;
        let result: Result<()> = retry_inference(|_| {
            count += 1;
            Err(agent::InferenceUnavailable("offline".into()).into())
        }, |_| true);
        assert!(result.is_err());
        assert_eq!(count, 7);

        let result: Result<()> = retry_inference(|_| bail!("invalid request"), |_| panic!("unexpected retry"));
        assert!(result.unwrap_err().to_string().contains("invalid request"));
        let result: Result<()> = retry_inference(|_| Err(agent::InferenceUnavailable("offline".into()).into()), |_| false);
        assert!(result.unwrap_err().to_string().contains("interrupted"));
    }

    #[test]
    fn queue_reconnects_to_restarted_inference() {
        // Isolate checkpoint environment and global context from other tests.
        let Some(base) = std::env::var_os("STRATA_RECONNECT_CHILD").map(PathBuf::from) else {
            let base = std::env::temp_dir().join(format!("strata-reconnect-{}", std::process::id()));
            fs::create_dir_all(&base).unwrap();
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "agent_jobs::tests::queue_reconnects_to_restarted_inference"])
                .env("STRATA_RECONNECT_CHILD", &base)
                .env("XDG_STATE_HOME", base.join("state"))
                .output().unwrap();
            let _ = fs::remove_dir_all(&base);
            assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            return;
        };
        use std::io::{BufRead, Read, Write};
        use std::sync::atomic::{AtomicBool, Ordering};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_server = stop.clone();
        let server = std::thread::spawn(move || {
            let mut completions = 0;
            for stream in listener.incoming() {
                if stop_server.load(Ordering::Relaxed) { break; }
                let mut stream = stream.unwrap();
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let route = line.split_whitespace().nth(1).unwrap().to_owned();
                let mut length = 0;
                loop {
                    line.clear();
                    reader.read_line(&mut line).unwrap();
                    if line.trim().is_empty() { break; }
                    if let Some((key, value)) = line.split_once(':') && key.eq_ignore_ascii_case("content-length") {
                        length = value.trim().parse::<usize>().unwrap();
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                let (status, response) = if route == "/v1/models" {
                    (200, json!({"data": [{"id": "mock"}]}))
                } else if route == "/v1/chat/count_tokens" {
                    (200, json!({"input_tokens": body.len().div_ceil(4), "context_length": 16384}))
                } else {
                    completions += 1;
                    if completions <= 3 {
                        (503, json!({"error": "restarting"}))
                    } else {
                        let (name, args) = match completions {
                            4 => ("read_file", json!({"path": "calc.py"})),
                            5 => ("plan_update", json!({"steps": [{"id": "S1", "title": "Inspect", "phase": "explore", "acceptance": "Read file", "status": "done", "evidence": [1]}]})),
                            _ => ("finish", json!({"summary": "Recovered"})),
                        };
                        (200, json!({"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [{"id": "call", "type": "function", "function": {"name": name, "arguments": args.to_string()}}]}}]}))
                    }
                };
                let body = response.to_string();
                write!(stream, "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            }
        });
        let store = base.join("store");
        let root = base.join("work");
        fs::create_dir_all(store.join("projects")).unwrap();
        fs::create_dir_all(&root).unwrap();
        let root = root.canonicalize().unwrap();
        fs::write(root.join("calc.py"), "value = 42\n").unwrap();
        fs::write(store.join("projects/pilotproject.json"), json!({"folder": root}).to_string()).unwrap();
        let job = Job { id: "reconnectjob".into(), project: "pilotproject".into(), root: root.clone(),
            task: "Inspect calc.py".into(), run_checks: false, status: Status::Running, message: String::new(), generation: 1 };
        let queue = Queue { state: store.join("agent-jobs/queue.json"), store: store.clone(), jobs: Mutex::new(vec![job.clone()]),
            checks: OnceLock::new(), _lock: fs::File::create(store.join("lock")).unwrap() };
        rusting_strata::CTX.store(16384, Ordering::Relaxed);
        let result = queue.execute(&job, &format!("http://{address}"), None);
        stop.store(true, Ordering::Relaxed);
        let _ = std::net::TcpStream::connect(address);
        server.join().unwrap();
        assert!(result.unwrap().contains("Recovered"));
        assert_eq!(fs::read_to_string(root.join("calc.py")).unwrap(), "value = 42\n");
    }

    #[test]
    fn agent_queue_lifecycle_is_durable_and_start_is_idempotent() {
        let base = std::env::temp_dir().join(format!("strata-queue-unit-{}", std::process::id()));
        let store = base.join("store");
        let root = base.join("work");
        fs::create_dir_all(store.join("projects")).unwrap();
        fs::create_dir_all(&root).unwrap();
        fs::write(
            store.join("projects/pilotproject.json"),
            json!({"id":"pilotproject","folder":root}).to_string(),
        )
        .unwrap();
        let queue = Queue {
            store: store.clone(),
            state: store.join("queue.json"),
            jobs: Mutex::new(Vec::new()),
            checks: OnceLock::from(Err("Bubblewrap unavailable on test host".into())),
            _lock: fs::File::create(store.join("test.lock")).unwrap(),
        };
        assert_eq!(queue.answer("GET", b"").unwrap()["checks"]["available"], false);
        let rejected = queue.answer("POST", br#"{"action":"start","id":"checkjob","project":"pilotproject","task":"Run tests","run_checks":true}"#);
        assert!(rejected.unwrap_err().to_string().contains("Bubblewrap unavailable"));
        let start =
            br#"{"action":"start","id":"pilotjob","project":"pilotproject","task":"Edit fixture"}"#;
        assert_eq!(
            queue.answer("POST", start).unwrap(),
            queue.answer("POST", start).unwrap()
        );
        let current = queue.next().unwrap().unwrap();
        assert_eq!(current.status, Status::Running);
        assert_eq!(current.generation, 1);
        assert!(queue.next().unwrap().is_none());
        assert!(queue.answer("POST", br#"{"action":"start","id":"anotherjob","project":"pilotproject","task":"Other edit"}"#).is_err());
        queue
            .answer("POST", br#"{"action":"pause","id":"pilotjob"}"#)
            .unwrap();
        assert!(queue.next().unwrap().is_none());
        queue
            .answer("POST", br#"{"action":"resume","id":"pilotjob"}"#)
            .unwrap();
        assert_eq!(queue.next().unwrap().unwrap().generation, 2);
        queue
            .answer("POST", br#"{"action":"cancel","id":"pilotjob"}"#)
            .unwrap();
        let persisted: Vec<Job> = serde_json::from_slice(&fs::read(&queue.state).unwrap()).unwrap();
        assert_eq!(persisted.len(), 1);
        assert_eq!(persisted[0].status, Status::Cancelled);
        let snapshot = queue.observe("/api/agent/jobs/pilotjob/snapshot").unwrap();
        assert_eq!(snapshot["status"], "cancelled");
        assert_eq!(snapshot["generation"], 2);
        assert!(snapshot.get("root").is_none());
        assert!(snapshot.get("task").is_none());
        artifacts::save(&queue.state, "pilotproject", "pilotjob", 7, &json!({"status":"passed"})).unwrap();
        let evidence = queue.observe("/api/agent/jobs/pilotjob/artifacts/7").unwrap();
        assert_eq!(evidence["data"]["status"], "passed");
        assert_eq!(evidence["pinned"], false);
        queue.answer("POST", br#"{"action":"pin_artifact","id":"pilotjob","seq":7,"pinned":true}"#).unwrap();
        assert_eq!(queue.observe("/api/agent/jobs/pilotjob/pinned").unwrap()["sequences"], json!([7]));
        assert_eq!(queue.observe("/api/agent/jobs/pilotjob/artifacts/7").unwrap()["pinned"], true);
        assert!(queue.observe("/api/agent/jobs/otherjob/artifacts/7").is_err());
        assert!(queue.answer("POST", br#"{"action":"pin_artifact","id":"otherjob","seq":7,"pinned":true}"#).is_err());
        let mut history = activity::History::default();
        for stage in ["started", "ended"] {
            history.record(2, agent::events::Activity {
                operation: "tool", stage, turn: 1, tool_id: Some(1), detail: None,
                artifact: None,
            }).unwrap();
        }
        history.save(&store.join("activity/pilotjob.json")).unwrap();
        let first = queue.observe("/api/agent/jobs/pilotjob/events?limit=1").unwrap();
        assert_eq!(first["next"], 1);
        assert_eq!(first["has_more"], true);
        let rest = queue.observe("/api/agent/jobs/pilotjob/events?after=1").unwrap();
        assert_eq!(rest["events"][0]["activity"]["stage"], "ended");
        assert_eq!(rest["has_more"], false);
        assert_eq!(queue.observe("/api/agent/jobs/pilotjob/events?after=99").unwrap()["gap"], true);
        // An expired replay window still advances a client to the durable cursor.
        for event in &mut history.events {
            event.unix_ms = 0;
        }
        history.save(&store.join("activity/pilotjob.json")).unwrap();
        let history_path = store.join("activity/pilotjob.json");
        activity::History::purge_expired(&history_path).unwrap();
        let on_disk: Value = serde_json::from_slice(&fs::read(&history_path).unwrap()).unwrap();
        assert_eq!(on_disk["latest"], 2);
        assert_eq!(on_disk["events"], json!([]));
        let expired = queue.observe("/api/agent/jobs/pilotjob/events?after=0").unwrap();
        assert_eq!(expired["events"], json!([]));
        assert_eq!(expired["next"], 2);
        assert_eq!(expired["gap"], true);
        assert_eq!(expired["has_more"], false);
        drop(queue);
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    #[ignore = "requires a local Qwen4 server and a deliberately interrupted CLI checkpoint"]
    fn agent_queue_recovers_real_qwen4_checkpoint() {
        let base =
            PathBuf::from(std::env::var_os("STRATA_QUEUE_PILOT").expect("isolated pilot root"));
        let root = base.join("work").canonicalize().unwrap();
        let store = base.join("store");
        let projects = store.join("projects");
        fs::create_dir_all(&projects).unwrap();
        fs::write(
            projects.join("pilotproject.json"),
            json!({
                "id": "pilotproject", "folder": root, "name": "Pilot"
            })
            .to_string(),
        )
        .unwrap();
        let id = "qhubpilot";
        assert!(agent::has_checkpoint(&root, id).unwrap());
        agent::write_server_state(
            &store.join("agent-jobs/queue.json"),
            &serde_json::to_vec(&vec![Job {
                id: id.into(),
                project: "pilotproject".into(),
                root: root.clone(),
                task: "Fix addition".into(),
                run_checks: false,
                status: Status::Running,
                message: "Interrupted before queue restart".into(),
                generation: 1,
            }])
            .unwrap(),
        )
        .unwrap();
        let addr = std::env::var("STRATA_QUEUE_INFERENCE_ADDR")
            .unwrap_or_else(|_| "127.0.0.1:8080".into())
            .parse()
            .unwrap();
        rusting_strata::CTX.store(16384, std::sync::atomic::Ordering::Relaxed);
        let queue = Queue::open(
            &store,
            addr,
            Arc::new(std::sync::RwLock::new(crate::serve::Keys {
                admin: None,
                users: Vec::new(),
            })),
        )
        .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(240);
        loop {
            let jobs = queue.answer("GET", b"").unwrap();
            let job = &jobs["jobs"][0];
            if job["status"] == "completed" {
                assert_eq!(job["generation"], 2);
                break;
            }
            assert_ne!(job["status"], "blocked", "{job}");
            assert!(std::time::Instant::now() < deadline, "{job}");
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        assert!(
            fs::read_to_string(root.join("calc.py"))
                .unwrap()
                .contains("return a + b")
        );
    }
}

#[derive(clap::Args)]
pub(super) struct ClientArgs {
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    url: String,
    #[command(subcommand)]
    action: ClientAction,
}

#[derive(clap::Subcommand)]
enum ClientAction {
    List,
    Start {
        #[arg(long)]
        id: String,
        #[arg(long)]
        project: String,
        #[arg(long)]
        task: String,
        #[arg(long)]
        run_checks: bool,
    },
    Pause {
        id: String,
    },
    Resume {
        id: String,
    },
    Cancel {
        id: String,
    },
}

pub(super) fn client(args: ClientArgs) -> Result<()> {
    let url = format!("{}/api/agent/jobs", args.url.trim_end_matches('/'));
    let request = match args.action {
        ClientAction::List => None,
        ClientAction::Start {
            id,
            project,
            task,
            run_checks,
        } => Some(
            json!({"action": "start", "id": id, "project": project, "task": task, "run_checks": run_checks}),
        ),
        ClientAction::Pause { id } => Some(json!({"action": "pause", "id": id})),
        ClientAction::Resume { id } => Some(json!({"action": "resume", "id": id})),
        ClientAction::Cancel { id } => Some(json!({"action": "cancel", "id": id})),
    };
    let http: ureq::Agent = ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(30)))
        .build()
        .into();
    let key = std::env::var("STRATA_AGENT_API_KEY")
        .ok()
        .filter(|k| !k.is_empty());
    let (status, value): (_, Value) = if let Some(data) = request {
        let mut req = http.post(&url).header("Content-Type", "application/json");
        if let Some(key) = key {
            req = req.header("Authorization", format!("Bearer {key}"));
        }
        let mut response = req.send(data.to_string())?;
        (
            response.status(),
            serde_json::from_str(&response.body_mut().read_to_string()?)?,
        )
    } else {
        let mut req = http.get(&url);
        if let Some(key) = key {
            req = req.header("Authorization", format!("Bearer {key}"));
        }
        let mut response = req.call()?;
        (
            response.status(),
            serde_json::from_str(&response.body_mut().read_to_string()?)?,
        )
    };
    ensure!(
        status.is_success(),
        "{}",
        value["error"]["message"]
            .as_str()
            .unwrap_or("agent job request failed")
    );
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}
