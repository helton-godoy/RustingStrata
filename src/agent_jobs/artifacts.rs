//! Retention of private, structured evidence stored apart from the timeline.

use crate::agent::write_server_state;
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    sync::Mutex,
    time::{Duration, SystemTime},
};

const MAX_PROJECT_BYTES: u64 = 256 * 1024 * 1024;
const MAX_ARTIFACT_BYTES: u64 = 64 * 1024;
const MAX_AGE: Duration = Duration::from_secs(30 * 24 * 60 * 60);
static STORAGE_LOCK: Mutex<()> = Mutex::new(());

fn pins(dir: &Path) -> Result<BTreeSet<String>> {
    match fs::read(dir.join("_pins.json")) {
        Ok(bytes) => Ok(serde_json::from_slice(&bytes)?),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(BTreeSet::new()),
        Err(error) => Err(error.into()),
    }
}

fn directory(state: &Path, project: &str) -> Result<PathBuf> {
    ensure!(
        rusting_strata::sandbox::chat_ok(project),
        "invalid artifact project"
    );
    Ok(state.with_file_name("artifacts").join(project))
}

fn filename(job: &str, seq: u64) -> Result<String> {
    ensure!(
        rusting_strata::sandbox::chat_ok(job) && seq > 0,
        "invalid artifact identifier"
    );
    Ok(format!("{job}-{seq}.json"))
}

pub(super) fn save(state: &Path, project: &str, job: &str, seq: u64, data: &Value) -> Result<()> {
    let _guard = STORAGE_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let dir = directory(state, project)?;
    let path = dir.join(filename(job, seq)?);
    let bytes = serde_json::to_vec(data)?;
    ensure!(
        bytes.len() as u64 <= MAX_ARTIFACT_BYTES,
        "artifact exceeds size limit"
    );
    write_server_state(&path, &bytes)?;
    prune(&dir, SystemTime::now(), MAX_PROJECT_BYTES)?;
    ensure!(path.is_file(), "artifact was removed by retention policy");
    Ok(())
}

pub(super) fn read(state: &Path, project: &str, job: &str, seq: u64) -> Result<Value> {
    let _guard = STORAGE_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let dir = directory(state, project)?;
    let name = filename(job, seq)?;
    let pinned = pins(&dir)?.contains(&name);
    let path = dir.join(name);
    let file = fs::symlink_metadata(&path).context("artifact unavailable or expired")?;
    ensure!(
        file.is_file() && file.len() <= MAX_ARTIFACT_BYTES,
        "invalid artifact file"
    );
    ensure!(
        pinned
            || SystemTime::now()
                .duration_since(file.modified()?)
                .unwrap_or_default()
                <= MAX_AGE,
        "artifact expired"
    );
    Ok(
        serde_json::json!({"pinned": pinned, "data": serde_json::from_slice::<Value>(&fs::read(path)?)?}),
    )
}

pub(super) fn purge_project(state: &Path, project: &str) -> Result<()> {
    let _guard = STORAGE_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    prune(
        &directory(state, project)?,
        SystemTime::now(),
        MAX_PROJECT_BYTES,
    )
}

pub(super) fn set_pin(
    state: &Path,
    project: &str,
    job: &str,
    seq: u64,
    pinned: bool,
) -> Result<()> {
    let _guard = STORAGE_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let dir = directory(state, project)?;
    let name = filename(job, seq)?;
    let mut saved = pins(&dir)?;
    let metadata = fs::symlink_metadata(dir.join(&name)).context("artifact unavailable")?;
    ensure!(
        metadata.is_file() && metadata.len() <= MAX_ARTIFACT_BYTES,
        "invalid artifact"
    );
    if pinned {
        ensure!(
            saved.contains(&name)
                || SystemTime::now()
                    .duration_since(metadata.modified()?)
                    .unwrap_or_default()
                    <= MAX_AGE,
            "artifact expired"
        );
        saved.insert(name);
    } else {
        saved.remove(&name);
    }
    write_server_state(&dir.join("_pins.json"), &serde_json::to_vec(&saved)?)?;
    prune(&dir, SystemTime::now(), MAX_PROJECT_BYTES)
}

pub(super) fn pinned_for_job(state: &Path, project: &str, job: &str) -> Result<Vec<u64>> {
    let _guard = STORAGE_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    ensure!(rusting_strata::sandbox::chat_ok(job), "invalid job");
    let dir = directory(state, project)?;
    let prefix = format!("{job}-");
    let mut result: Vec<_> = pins(&dir)?
        .iter()
        .filter_map(|name| {
            let seq = name
                .strip_prefix(&prefix)?
                .strip_suffix(".json")?
                .parse::<u64>()
                .ok()?;
            (seq > 0 && dir.join(name).is_file()).then_some(seq)
        })
        .collect();
    result.sort_unstable();
    Ok(result)
}

fn prune(dir: &Path, now: SystemTime, limit: u64) -> Result<()> {
    let saved = pins(dir)?;
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    let mut retained = Vec::new();
    let mut size = 0_u64;
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if !entry.file_type()?.is_file()
            || path.extension().and_then(|value| value.to_str()) != Some("json")
            || name == "_pins.json"
        {
            continue;
        }
        let metadata = entry.metadata()?;
        let modified = metadata.modified()?;
        if saved.contains(&name) {
            size = size.saturating_add(metadata.len());
        } else if now.duration_since(modified).unwrap_or_default() > MAX_AGE {
            fs::remove_file(path)?;
        } else {
            size = size.saturating_add(metadata.len());
            retained.push((modified, path, metadata.len()));
        }
    }
    if size > limit {
        retained.sort_unstable();
        for (_, path, len) in retained {
            fs::remove_file(path)?;
            size = size.saturating_sub(len);
            if size <= limit {
                break;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quota_and_job_scope_are_enforced() -> Result<()> {
        let base =
            std::env::temp_dir().join(format!("strata-artifact-unit-{}", std::process::id()));
        let state = base.join("queue.json");
        let data = serde_json::json!({"status": "passed", "tests": 2});
        save(&state, "project1", "pilotjob", 1, &data)?;
        assert_eq!(read(&state, "project1", "pilotjob", 1)?["data"], data);
        assert!(read(&state, "project2", "pilotjob", 1).is_err());
        assert!(read(&state, "project1", "../bad", 1).is_err());
        let dir = directory(&state, "project1")?;
        set_pin(&state, "project1", "pilotjob", 1, true)?;
        assert_eq!(pinned_for_job(&state, "project1", "pilotjob")?, vec![1]);
        let old = SystemTime::now() - Duration::from_secs(31 * 24 * 60 * 60);
        fs::File::open(dir.join(filename("pilotjob", 1)?))?.set_modified(old)?;
        prune(&dir, SystemTime::now(), 0)?;
        assert_eq!(read(&state, "project1", "pilotjob", 1)?["pinned"], true);
        set_pin(&state, "project1", "pilotjob", 1, false)?;
        prune(&dir, SystemTime::now(), 0)?;
        assert!(read(&state, "project1", "pilotjob", 1).is_err());
        fs::remove_dir_all(base)?;
        Ok(())
    }
}
