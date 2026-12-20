//! Structured observations of agent operations. These are independent of checkpoints.

use serde::Serialize;

#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct Activity {
    pub operation: &'static str,
    pub stage: &'static str,
    pub turn: u64,
    pub tool_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<Detail>,
}

#[derive(Clone, Copy, Debug, Serialize)]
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
    Change,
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
        };
        if let Some(emit) = observer {
            emit(activity);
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
                ..self.activity
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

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
}
