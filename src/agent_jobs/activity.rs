//! Bounded operational history. Queue checkpoints remain authoritative.

use crate::agent::{events::Activity, write_server_state};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::VecDeque, fs, path::Path, time::SystemTime};

const MAX_EVENTS: usize = 512;

#[derive(Debug, Deserialize, Serialize)]
pub(super) struct Event {
    pub seq: u64,
    pub generation: u64,
    pub unix_ms: u64,
    pub activity: Value,
}

#[derive(Default, Deserialize, Serialize)]
pub(super) struct History {
    pub latest: u64,
    pub events: VecDeque<Event>,
}

impl History {
    pub fn load(path: &Path) -> Result<Self> {
        match fs::read(path) {
            Ok(bytes) => Ok(serde_json::from_slice(&bytes)?),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(error) => Err(error.into()),
        }
    }

    pub fn record(&mut self, generation: u64, activity: Activity) -> Result<&Event> {
        let activity = serde_json::to_value(activity)?;
        self.latest += 1;
        self.events.push_back(Event {
            seq: self.latest,
            generation,
            unix_ms: SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map_or(0, |elapsed| elapsed.as_millis() as u64),
            activity,
        });
        if self.events.len() > MAX_EVENTS {
            self.events.pop_front();
        }
        Ok(self.events.back().expect("event was just inserted"))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        write_server_state(path, &serde_json::to_vec(self)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        };
        for _ in 0..=MAX_EVENTS {
            history.record(1, activity)?;
        }
        history.save(&path)?;
        let mut history = History::load(&path)?;
        assert_eq!(history.events.front().unwrap().seq, 2);
        assert_eq!(history.record(2, activity)?.seq, MAX_EVENTS as u64 + 2);
        fs::remove_dir_all(directory)?;
        Ok(())
    }
}
