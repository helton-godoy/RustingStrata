//! Structured observations of agent operations. These are independent of checkpoints.

use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub(crate) struct Activity {
    pub operation: &'static str,
    pub stage: &'static str,
    pub turn: u64,
    pub tool_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<Detail>,
    /// Private evidence is stored separately and never serialized into the timeline or logs.
    #[serde(skip)]
    pub artifact: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum Detail {
    Verification {
        status: &'static str,
        tests: Option<u64>,
    },
    Compaction {
        before: usize,
        after: usize,
        dropped: usize,
    },
    Inference {
        prompt_tokens: u64,
        completion_tokens: u64,
        decode_tps: f64,
    },
    Command {
        exit_code: Option<i64>,
        timed_out: bool,
    },
    Plan {
        revision: u32,
        done: usize,
        total: usize,
    },
    Review {
        passed: bool,
    },
    FileChange {
        path: String,
    },
    Change,
}

/// Expose only known names. A malformed tool call can carry arbitrary text.
pub(super) fn tool_label(name: &str) -> &'static str {
    match name {
        "plan_update" => "plan_update",
        "plan_reflect" => "plan_reflect",
        "list_dir" => "list_dir",
        "search_files" => "search_files",
        "read_file" => "read_file",
        "edit_file" => "edit_file",
        "write_file" => "write_file",
        "delete_or_move" => "delete_or_move",
        "check_project" => "check_project",
        "run_cmd" => "run_cmd",
        "review_work" => "review_work",
        "finish" => "finish",
        "git_inspect" => "git_inspect",
        _ => "tool",
    }
}

pub(super) fn evidence(
    observer: Option<&dyn Fn(Activity)>,
    operation: &'static str,
    turn: u64,
    tool_id: Option<u64>,
    detail: Detail,
) {
    if let Some(emit) = observer {
        emit(Activity {
            operation,
            stage: "observed",
            turn,
            tool_id,
            detail: Some(detail),
            artifact: None,
        });
    }
}

pub(super) fn evidence_with_artifact(
    observer: Option<&dyn Fn(Activity)>,
    operation: &'static str,
    turn: u64,
    tool_id: Option<u64>,
    detail: Detail,
    artifact: serde_json::Value,
) {
    if let Some(emit) = observer {
        emit(Activity {
            operation,
            stage: "observed",
            turn,
            tool_id,
            detail: Some(detail),
            artifact: Some(artifact),
        });
    }
}

pub(super) struct Operation<'a> {
    observer: Option<&'a dyn Fn(Activity)>,
    activity: Activity,
}

impl<'a> Operation<'a> {
    pub(super) fn start(
        observer: Option<&'a dyn Fn(Activity)>,
        operation: &'static str,
        turn: u64,
        tool_id: Option<u64>,
    ) -> Self {
        let activity = Activity {
            operation,
            stage: "started",
            turn,
            tool_id,
            detail: None,
            artifact: None,
        };
        if let Some(emit) = observer {
            emit(activity.clone());
        }
        Self { observer, activity }
    }
}

impl Drop for Operation<'_> {
    fn drop(&mut self) {
        if let Some(emit) = self.observer {
            // Leaving the scope does not imply the operation succeeded.
            emit(Activity {
                stage: "ended",
                ..self.activity.clone()
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn tool_label_does_not_expose_unrecognized_model_text() {
        assert_eq!(tool_label("read_file"), "read_file");
        assert_eq!(tool_label("private arbitrary text"), "tool");
    }

    #[test]
    fn observation_brackets_the_operation() {
        let events = RefCell::new(Vec::new());
        let emit = |event| events.borrow_mut().push(event);
        {
            let _operation = Operation::start(Some(&emit), "tool", 2, Some(4));
            assert_eq!(events.borrow()[0].stage, "started");
            assert_eq!(events.borrow().len(), 1);
        }
        assert_eq!(events.borrow()[1].stage, "ended");
        assert_eq!(events.borrow()[1].tool_id, Some(4));
    }

    #[test]
    fn private_artifacts_never_appear_in_serialized_activity() {
        let events = RefCell::new(Vec::new());
        let emit = |event| events.borrow_mut().push(event);
        evidence_with_artifact(
            Some(&emit), "review_result", 1, Some(2), Detail::Review { passed: true },
            serde_json::json!({"report": "private evidence"}),
        );
        let events = events.into_inner();
        assert!(events[0].artifact.is_some());
        assert!(!serde_json::to_string(&events[0]).unwrap().contains("private evidence"));
    }
}
