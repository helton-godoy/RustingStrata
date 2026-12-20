//! Cold activity history, segmented by sequence for bounded replay.

use super::activity::{Event, unix_ms};
use crate::agent::write_server_state;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Mutex,
    time::SystemTime,
};

const SEGMENT_EVENTS: u64 = 128;
const MAX_EVENT_BYTES: usize = 8_000;
const MAX_SEGMENT_BYTES: u64 = 1_048_576;
const PROJECT_LIMIT: u64 = 256 * 1024 * 1024;
const MAX_AGE_MS: u64 = 30 * 24 * 60 * 60 * 1_000;
static ARCHIVE_LOCK: Mutex<()> = Mutex::new(());

fn project_dir(state: &Path, project: &str) -> Result<PathBuf> {
    ensure!(rusting_strata::sandbox::chat_ok(project), "invalid project");
    Ok(state.with_file_name("archive").join(project))
}

fn job_dir(state: &Path, project: &str, job: &str) -> Result<PathBuf> {
    ensure!(rusting_strata::sandbox::chat_ok(job), "invalid job");
    Ok(project_dir(state, project)?.join(job))
}

fn segments(dir: &Path) -> Result<Vec<PathBuf>> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry?;
        if entry.file_type()?.is_file()
            && entry.path().extension().and_then(|v| v.to_str()) == Some("json")
            && entry
                .file_name()
                .to_string_lossy()
                .trim_end_matches(".json")
                .parse::<u64>()
                .is_ok()
        {
            paths.push(entry.path());
        }
    }
    paths.sort();
    Ok(paths)
}

fn load(path: &Path) -> Result<Vec<Event>> {
    let metadata = fs::symlink_metadata(path)?;
    ensure!(
        metadata.is_file() && metadata.len() <= MAX_SEGMENT_BYTES,
        "invalid archive segment"
    );
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

pub(super) fn append(state: &Path, project: &str, job: &str, event: &Event) -> Result<()> {
    let _guard = ARCHIVE_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    ensure!(
        event.seq > 0 && serde_json::to_vec(event)?.len() <= MAX_EVENT_BYTES,
        "invalid archive event"
    );
    let dir = job_dir(state, project, job)?;
    let number = (event.seq - 1) / SEGMENT_EVENTS;
    let path = dir.join(format!("{number:020}.json"));
    let mut events = if path.exists() {
        load(&path)?
    } else {
        // Reserve a whole segment before creating it, keeping the project under its cap.
        prune(
            &project_dir(state, project)?,
            PROJECT_LIMIT - MAX_SEGMENT_BYTES,
        )?;
        Vec::new()
    };
    if events.iter().any(|existing| existing.seq == event.seq) {
        return Ok(());
    }
    ensure!(
        (events.len() as u64) < SEGMENT_EVENTS,
        "archive segment is full"
    );
    events.push(event.clone());
    events.sort_by_key(|entry| entry.seq);
    let bytes = serde_json::to_vec(&events)?;
    ensure!(
        bytes.len() as u64 <= MAX_SEGMENT_BYTES,
        "archive segment exceeds limit"
    );
    write_server_state(&path, &bytes)
}

fn prune(dir: &Path, limit: u64) -> Result<()> {
    let jobs = match fs::read_dir(dir) {
        Ok(jobs) => jobs,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    let cutoff = SystemTime::now().checked_sub(std::time::Duration::from_millis(MAX_AGE_MS));
    let mut retained = Vec::new();
    let mut bytes = 0_u64;
    for job in jobs {
        let job = job?;
        if !job.file_type()?.is_dir()
            || !rusting_strata::sandbox::chat_ok(&job.file_name().to_string_lossy())
        {
            continue;
        }
        for path in segments(&job.path())? {
            let meta = fs::symlink_metadata(&path)?;
            let modified = meta.modified()?;
            if cutoff.is_some_and(|cutoff| modified < cutoff) {
                fs::remove_file(path)?;
            } else {
                bytes = bytes.saturating_add(meta.len());
                retained.push((modified, path, meta.len()));
            }
        }
    }
    retained.sort_unstable();
    for (_, path, size) in retained {
        if bytes <= limit {
            break;
        }
        fs::remove_file(path)?;
        bytes = bytes.saturating_sub(size);
    }
    Ok(())
}

pub(super) fn purge_project(state: &Path, project: &str) -> Result<()> {
    let _guard = ARCHIVE_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    prune(&project_dir(state, project)?, PROJECT_LIMIT)
}

pub(super) fn page(state: &Path, project: &str, job: &str, before: u64) -> Result<Value> {
    let _guard = ARCHIVE_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    ensure!(before > 0, "invalid archive cursor");
    let mut paths = segments(&job_dir(state, project, job)?)?;
    paths.reverse();
    let cutoff = unix_ms().saturating_sub(MAX_AGE_MS);
    let mut result = Vec::new();
    for path in paths {
        let number = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .and_then(|stem| stem.parse::<u64>().ok())
            .context("invalid archive segment name")?;
        if number > (before - 1) / SEGMENT_EVENTS {
            continue;
        }
        for event in load(&path)
            .context("invalid archive segment")?
            .into_iter()
            .rev()
        {
            if event.seq < before && event.unix_ms >= cutoff {
                result.push(event);
                if result.len() > 100 {
                    break;
                }
            }
        }
        if result.len() > 100 {
            break;
        }
    }
    let has_more = result.len() > 100;
    result.truncate(100);
    result.reverse();
    Ok(json!({"events": result, "has_more": has_more}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent_jobs::activity::History;

    #[test]
    fn replay_is_scoped_paginated_and_idempotent() -> Result<()> {
        let base = std::env::temp_dir().join(format!("strata-archive-unit-{}", std::process::id()));
        let state = base.join("queue.json");
        let mut history = History::default();
        for _ in 0..135 {
            let event = history.record(
                1,
                crate::agent::events::Activity {
                    operation: "tool",
                    stage: "ended",
                    turn: 1,
                    tool_id: None,
                    detail: None,
                    artifact: None,
                },
            )?;
            append(&state, "project1", "pilotjob", event)?;
        }
        append(
            &state,
            "project1",
            "pilotjob",
            history.events.back().unwrap(),
        )?;
        let first = page(&state, "project1", "pilotjob", 136)?;
        assert_eq!(first["events"].as_array().unwrap().len(), 100);
        assert_eq!(first["events"][0]["seq"], 36);
        assert_eq!(first["has_more"], true);
        let next = page(&state, "project1", "pilotjob", 36)?;
        assert_eq!(next["events"].as_array().unwrap().len(), 35);
        assert_eq!(next["has_more"], false);
        assert_eq!(
            page(&state, "project2", "pilotjob", 136)?["events"],
            json!([])
        );
        assert!(page(&state, "project1", "../bad", 136).is_err());
        fs::remove_dir_all(base)?;
        Ok(())
    }

    #[test]
    fn expired_events_are_never_replayed() -> Result<()> {
        let base = std::env::temp_dir().join(format!("strata-archive-expiry-{}", std::process::id()));
        let state = base.join("queue.json");
        let event = Event {
            seq: 1, generation: 1, unix_ms: 0, artifact: false,
            activity: json!({"operation":"tool", "stage":"ended"}),
        };
        append(&state, "project1", "pilotjob", &event)?;
        assert_eq!(page(&state, "project1", "pilotjob", 2)?["events"], json!([]));
        let path = job_dir(&state, "project1", "pilotjob")?.join("00000000000000000000.json");
        fs::File::open(&path)?.set_modified(SystemTime::UNIX_EPOCH)?;
        purge_project(&state, "project1")?;
        assert!(!path.exists());
        fs::remove_dir_all(base)?;
        Ok(())
    }
}
