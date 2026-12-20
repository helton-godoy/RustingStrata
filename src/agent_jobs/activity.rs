//! Bounded operational history. Queue checkpoints remain authoritative.

use crate::agent::{events::Activity, write_server_state};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::VecDeque, fs, path::Path, time::SystemTime};

const MAX_EVENTS: usize = 512;
pub(super) const HOT_LIMIT: usize = MAX_EVENTS;
const MAX_AGE_MS: u64 = 30 * 24 * 60 * 60 * 1_000;

pub(super) fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_millis() as u64)
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct Event {
    pub seq: u64,
    pub generation: u64,
    pub unix_ms: u64,
    pub activity: Value,
    #[serde(default)]
    pub artifact: bool,
}

#[derive(Default, Deserialize, Serialize)]
pub(super) struct History {
    pub latest: u64,
    pub events: VecDeque<Event>,
}

impl History {
    pub fn load(path: &Path) -> Result<Self> {
        match fs::read(path) {
            Ok(bytes) => {
                let mut history: Self = serde_json::from_slice(&bytes)?;
                history.expire(unix_ms());
                Ok(history)
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(error) => Err(error.into()),
        }
    }

    /// Rewrite the retained history on startup when disk contents have expired.
    pub fn purge_expired(path: &Path) -> Result<()> {
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error.into()),
        };
        let mut history: Self = serde_json::from_slice(&bytes)?;
        let old_count = history.events.len();
        history.expire(unix_ms());
        if old_count != history.events.len() {
            history.save(path)?;
        }
        Ok(())
    }

    pub fn record(&mut self, generation: u64, activity: Activity) -> Result<&mut Event> {
        Ok(self.append(generation, serde_json::to_value(activity)?))
    }

    /// The old process may have stopped after an action took effect.
    /// Record the uncertainty without manufacturing a success or rerunning it.
    pub fn reconcile(&mut self, generation: u64) -> Option<&Event> {
        let prior = self
            .events
            .iter()
            .rev()
            .find(|event| event.activity["stage"] != "observed")?;
        if prior.generation >= generation || prior.activity["stage"] != "started" {
            return None;
        }
        let mut interrupted = prior.activity.clone();
        interrupted["stage"] = Value::String("interrupted".into());
        interrupted["previous_generation"] = Value::from(prior.generation);
        Some(self.append(generation, interrupted))
    }

    fn append(&mut self, generation: u64, activity: Value) -> &mut Event {
        let now = unix_ms();
        self.expire(now);
        self.latest += 1;
        self.events.push_back(Event {
            seq: self.latest,
            generation,
            unix_ms: now,
            activity,
            artifact: false,
        });
        if self.events.len() > MAX_EVENTS {
            self.events.pop_front();
        }
        self.events.back_mut().expect("event was just inserted")
    }

    fn expire(&mut self, now: u64) {
        let cutoff = now.saturating_sub(MAX_AGE_MS);
        while self
            .events
            .front()
            .is_some_and(|event| event.unix_ms < cutoff)
        {
            self.events.pop_front();
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        write_server_state(path, &serde_json::to_vec(self)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retention_expiry_preserves_the_high_water_mark() -> Result<()> {
        let mut history = History::default();
        history.record(
            1,
            Activity {
                operation: "tool",
                stage: "ended",
                turn: 1,
                tool_id: None,
                detail: None,
                artifact: None,
            },
        )?;
        let then = history.events[0].unix_ms;
        history.expire(then + MAX_AGE_MS + 1);
        assert!(history.events.is_empty());
        assert_eq!(history.latest, 1);
        Ok(())
    }

    #[test]
    fn restart_records_interruption_only_once() -> Result<()> {
        let mut history = History::default();
        history.record(
            1,
            Activity {
                operation: "inference",
                stage: "started",
                turn: 2,
                tool_id: None,
                detail: None,
                artifact: None,
            },
        )?;
        let recovered = history.reconcile(2).unwrap();
        assert_eq!(recovered.seq, 2);
        assert_eq!(recovered.activity["stage"], "interrupted");
        assert_eq!(recovered.activity["previous_generation"], 1);
        assert!(history.reconcile(2).is_none());
        assert!(history.reconcile(3).is_none());
        Ok(())
    }

    #[test]
    fn rotation_preserves_the_cursor_across_reload() -> Result<()> {
        let directory =
            std::env::temp_dir().join(format!("strata-activity-test-{}", std::process::id()));
        let path = directory.join("activity.json");
        let mut history = History::load(&path)?;
        let activity = Activity {
            operation: "tool",
            stage: "started",
            turn: 4,
            tool_id: Some(2),
            detail: None,
                artifact: None,
        };
        for _ in 0..=MAX_EVENTS {
            history.record(1, activity.clone())?;
        }
        history.save(&path)?;
        let mut history = History::load(&path)?;
        assert_eq!(history.events.front().unwrap().seq, 2);
        assert_eq!(history.record(2, activity)?.seq, MAX_EVENTS as u64 + 2);
        fs::remove_dir_all(directory)?;
        Ok(())
    }
}
