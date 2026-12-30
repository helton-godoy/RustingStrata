//! Dependency-aware DAG task planner with Plan-Anchored Compaction digests,
//! Reflexion failure tracking, phase-driven reasoning effort routing, and post-edit verification gates.

use super::shorten;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

pub const MAX_PLAN_STEPS: usize = 24;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Explore,
    Plan,
    Implement,
    Verify,
    Review,
}

impl Phase {
    pub fn as_str(self) -> &'static str {
        match self {
            Phase::Explore => "explore",
            Phase::Plan => "plan",
            Phase::Implement => "implement",
            Phase::Verify => "verify",
            Phase::Review => "review",
        }
    }

    pub fn is_high_reasoning(self) -> bool {
        matches!(self, Phase::Explore | Phase::Plan | Phase::Review)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    Pending,
    InProgress,
    Done,
    Blocked,
    Failed,
}

impl StepStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            StepStatus::Pending => "pending",
            StepStatus::InProgress => "in_progress",
            StepStatus::Done => "done",
            StepStatus::Blocked => "blocked",
            StepStatus::Failed => "failed",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PlanStep {
    pub id: String,
    pub title: String,
    pub phase: Phase,
    #[serde(default)]
    pub depends_on: Vec<String>,
    pub acceptance: String,
    pub status: StepStatus,
    #[serde(default)]
    pub evidence: Vec<u64>,
    #[serde(default)]
    pub attempts: u32,
    #[serde(default)]
    pub reflection: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub steps: Vec<PlanStep>,
    #[serde(default)]
    pub revision: u32,
}

fn valid_step_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 32
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}

impl Plan {
    /// Apply only the supplied fields of each step. A compact tool call typically
    /// closes one step at a time and must retain the rest of the DAG and evidence.
    pub fn revised(&self, updates: &serde_json::Value, replace: bool) -> Result<Self> {
        let updates = updates.as_array().context("steps must be an array")?;
        ensure!(!updates.is_empty() && updates.len() <= MAX_PLAN_STEPS, "invalid number of plan updates");
        let mut steps = if replace { Vec::new() } else { self.steps.clone() };
        let mut seen = HashSet::new();
        for change in updates {
            let id = change["id"].as_str().context("plan update requires a step id")?;
            ensure!(seen.insert(id), "duplicate plan update for {id}");
            if let Some(existing) = steps.iter_mut().find(|step| step.id == id) {
                let mut merged = serde_json::to_value(&*existing)?;
                merged.as_object_mut().context("invalid persisted plan step")?
                    .extend(change.as_object().context("plan step must be an object")?.clone());
                *existing = serde_json::from_value(merged).context("invalid plan step update")?;
            } else {
                steps.push(serde_json::from_value(change.clone()).context("new plan step requires title, phase, acceptance and status")?);
            }
        }
        Ok(Self { steps, revision: self.revision.saturating_add(1) })
    }

    /// Validates structural bounds, evidence grounding, dependency statuses, and DAG acyclicity.
    pub fn validate(&self, valid_evidence_ids: &BTreeSet<u64>) -> Result<()> {
        ensure!(
            !self.steps.is_empty() && self.steps.len() <= MAX_PLAN_STEPS,
            "plan must contain between 1 and {MAX_PLAN_STEPS} steps"
        );

        let mut index_by_id = HashMap::<&str, usize>::with_capacity(self.steps.len());
        for (idx, step) in self.steps.iter().enumerate() {
            ensure!(valid_step_id(&step.id), "invalid step id {:?}", step.id);
            ensure!(
                !step.title.trim().is_empty() && step.title.len() <= 256,
                "invalid title for step {}",
                step.id
            );
            ensure!(
                !step.acceptance.trim().is_empty() && step.acceptance.len() <= 512,
                "invalid acceptance criteria for step {}",
                step.id
            );
            ensure!(
                step.evidence.len() <= 8,
                "step {} has too many evidence IDs",
                step.id
            );
            for &eid in &step.evidence {
                ensure!(
                    valid_evidence_ids.contains(&eid),
                    "step {} references unknown or unsuccessful evidence id {eid}",
                    step.id
                );
            }
            if step.status == StepStatus::Done {
                ensure!(
                    !step.evidence.is_empty(),
                    "step {} cannot be marked done without valid tool evidence",
                    step.id
                );
            }
            if index_by_id.insert(step.id.as_str(), idx).is_some() {
                bail!("duplicate step id {:?}", step.id);
            }
        }

        // Validate edges and topological acyclicity via Kahn's algorithm.
        let n = self.steps.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut indegree: Vec<usize> = vec![0; n];

        for (i, step) in self.steps.iter().enumerate() {
            let mut seen_deps = HashSet::<&str>::new();
            for dep_id in &step.depends_on {
                ensure!(
                    dep_id != &step.id,
                    "step {} cannot depend on itself",
                    step.id
                );
                let &dep_idx = index_by_id
                    .get(dep_id.as_str())
                    .with_context(|| format!("step {} depends on missing step {:?}", step.id, dep_id))?;
                if seen_deps.insert(dep_id.as_str()) {
                    adj[dep_idx].push(i);
                    indegree[i] += 1;
                }
                if step.status == StepStatus::Done && self.steps[dep_idx].status != StepStatus::Done {
                    bail!(
                        "step {} cannot be marked done while dependency {} is {:?}",
                        step.id,
                        dep_id,
                        self.steps[dep_idx].status
                    );
                }
            }
        }

        let mut q: VecDeque<usize> = indegree
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| (d == 0).then_some(i))
            .collect();
        let mut visited = 0usize;
        while let Some(u) = q.pop_front() {
            visited += 1;
            for &v in &adj[u] {
                indegree[v] -= 1;
                if indegree[v] == 0 {
                    q.push_back(v);
                }
            }
        }
        ensure!(visited == n, "plan dependency graph contains a cycle");
        Ok(())
    }

    /// Returns steps in `Pending` or `InProgress` whose dependencies are all `Done`.
    pub fn ready_steps(&self) -> Vec<&PlanStep> {
        let done: HashSet<&str> = self
            .steps
            .iter()
            .filter(|s| s.status == StepStatus::Done)
            .map(|s| s.id.as_str())
            .collect();
        self.steps
            .iter()
            .filter(|s| {
                matches!(s.status, StepStatus::Pending | StepStatus::InProgress | StepStatus::Failed)
                    && s.depends_on.iter().all(|d| done.contains(d.as_str()))
            })
            .collect()
    }

    /// Selects dynamic Qwen4 `reasoning_effort` ("high" vs "low") without loading a second model.
    /// High effort is used on Explore/Plan/Review, recovery, repetition loops, or reflecting steps;
    /// low effort cuts decode latency during straightforward Implement/Verify forward execution.
    pub fn recommended_effort(&self, repeat_count: usize, recovering: bool) -> &'static str {
        if recovering || repeat_count > 0 || self.steps.is_empty() {
            return "high";
        }
        let active: Vec<&PlanStep> = self
            .steps
            .iter()
            .filter(|s| s.status == StepStatus::InProgress)
            .collect();
        let focus = if !active.is_empty() {
            active
        } else {
            self.ready_steps()
        };
        if focus.is_empty() {
            return "high";
        }
        let needs_high = focus
            .iter()
            .any(|s| s.phase.is_high_reasoning() || s.reflection.is_some());
        if needs_high { "high" } else { "low" }
    }

    /// Records a Reflexion self-critique after a failed command/edit attempt on a step.
    pub fn record_reflection(&mut self, step_id: &str, critique: &str, mark_failed: bool) {
        if let Some(step) = self.steps.iter_mut().find(|s| s.id == step_id) {
            step.attempts = step.attempts.saturating_add(1);
            let trimmed = critique.trim();
            if !trimmed.is_empty() {
                step.reflection = Some(shorten(trimmed, 512));
            }
            if mark_failed {
                step.status = StepStatus::Failed;
            }
            self.revision = self.revision.saturating_add(1);
        }
    }

    /// Enforces Plan-Act-Verify completion gates: no pending/in-progress/failed steps,
    /// and code edits must be followed by a passing verification command when `allow_run` is enabled.
    pub fn can_finish(
        &self,
        allow_run: bool,
        last_write_id: Option<u64>,
        last_verify_pass_id: Option<u64>,
        require_review: bool,
        last_review_id: Option<u64>,
    ) -> Result<(), String> {
        if self.steps.is_empty() {
            return Err("finish requires a non-empty plan".into());
        }
        if let Some(incomplete) = self
            .steps
            .iter()
            .find(|s| s.status != StepStatus::Done)
        {
            return Err(format!(
                "step {} is still {} (all required steps must be done)",
                incomplete.id,
                incomplete.status.as_str()
            ));
        }
        if allow_run && let Some(write_id) = last_write_id {
            let passed_after = last_verify_pass_id.is_some_and(|v| v > write_id);
            if !passed_after {
                return Err(
                    "validation required after edits: run tests/checks successfully"
                        .into(),
                );
            }
        }
        if require_review && let Some(write_id) = last_write_id {
            let reviewed_after = last_review_id.is_some_and(|r| r > write_id);
            if !reviewed_after {
                return Err(
                    "internal review required after edits: call `review_work` before `finish`"
                        .into(),
                );
            }
        }
        Ok(())
    }

    /// Plan-Anchored Compaction digest (`level`: 0=full DAG, 1=collapse done steps, 2=minimal frontier).
    pub fn compact_digest(&self, level: usize) -> String {
        if self.steps.is_empty() {
            return "Plan: (none yet — define DAG steps first)".into();
        }
        let done_count = self.steps.iter().filter(|s| s.status == StepStatus::Done).count();
        let ready_ids: HashSet<&str> = self.ready_steps().into_iter().map(|s| s.id.as_str()).collect();
        let mut out = format!("Plan rev={} ({done_count}/{} done):", self.revision, self.steps.len());
        match level {
            0 => {
                for s in &self.steps {
                    let ready = if ready_ids.contains(s.id.as_str()) { "*" } else { "" };
                    out.push_str(&format!(
                        "\n- [{}{}] ({}, {}) {} | accept: {}",
                        s.id,
                        ready,
                        s.phase.as_str(),
                        s.status.as_str(),
                        s.title,
                        s.acceptance
                    ));
                    if !s.depends_on.is_empty() {
                        out.push_str(&format!(" | deps:[{}]", s.depends_on.join(",")));
                    }
                    if !s.evidence.is_empty() {
                        let ev: Vec<String> = s.evidence.iter().map(u64::to_string).collect();
                        out.push_str(&format!(" | ev:[{}]", ev.join(",")));
                    }
                    if s.attempts > 0 {
                        out.push_str(&format!(" | tries:{}", s.attempts));
                    }
                    if let Some(refl) = &s.reflection {
                        out.push_str(&format!(" | refl: {}", shorten(refl, 220)));
                    }
                }
            }
            1 => {
                let done_ids: Vec<&str> = self
                    .steps
                    .iter()
                    .filter(|s| s.status == StepStatus::Done)
                    .map(|s| s.id.as_str())
                    .collect();
                if !done_ids.is_empty() {
                    out.push_str(&format!("\n- Done: [{}]", done_ids.join(", ")));
                }
                for s in self.steps.iter().filter(|s| s.status != StepStatus::Done) {
                    let ready = if ready_ids.contains(s.id.as_str()) { "*" } else { "" };
                    out.push_str(&format!(
                        "\n- [{}{}] ({}, {}) {} | accept: {}",
                        s.id,
                        ready,
                        s.phase.as_str(),
                        s.status.as_str(),
                        shorten(&s.title, 96),
                        shorten(&s.acceptance, 128)
                    ));
                    if !s.depends_on.is_empty() {
                        out.push_str(&format!(" | deps:[{}]", s.depends_on.join(",")));
                    }
                    if let Some(refl) = &s.reflection {
                        out.push_str(&format!(" | refl: {}", shorten(refl, 140)));
                    }
                }
            }
            _ => {
                let active: Vec<String> = self
                    .steps
                    .iter()
                    .filter(|s| matches!(s.status, StepStatus::InProgress | StepStatus::Failed) || ready_ids.contains(s.id.as_str()))
                    .take(4)
                    .map(|s| format!("{}({}:{})", s.id, s.status.as_str(), shorten(&s.title, 48)))
                    .collect();
                let blocked: Vec<&str> = self
                    .steps
                    .iter()
                    .filter(|s| s.status == StepStatus::Blocked)
                    .map(|s| s.id.as_str())
                    .collect();
                if !active.is_empty() {
                    out.push_str(&format!(" next=[{}]", active.join(", ")));
                }
                if !blocked.is_empty() {
                    out.push_str(&format!(" blocked=[{}]", blocked.join(", ")));
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(id: &str, phase: Phase, deps: &[&str], status: StepStatus, ev: &[u64]) -> PlanStep {
        PlanStep {
            id: id.into(),
            title: format!("Task {id}"),
            phase,
            depends_on: deps.iter().map(|d| (*d).into()).collect(),
            acceptance: format!("Check {id}"),
            status,
            evidence: ev.to_vec(),
            attempts: 0,
            reflection: None,
        }
    }

    #[test]
    fn dag_rejects_cycles_and_missing_dependencies() {
        let ev: BTreeSet<u64> = [1, 2].into_iter().collect();
        let cyclic = Plan {
            steps: vec![
                step("S1", Phase::Explore, &["S2"], StepStatus::Pending, &[]),
                step("S2", Phase::Implement, &["S1"], StepStatus::Pending, &[]),
            ],
            revision: 1,
        };
        assert!(cyclic.validate(&ev).unwrap_err().to_string().contains("cycle"));

        let missing = Plan {
            steps: vec![step("S1", Phase::Explore, &["S99"], StepStatus::Pending, &[])],
            revision: 1,
        };
        assert!(missing.validate(&ev).unwrap_err().to_string().contains("missing"));
    }

    #[test]
    fn partial_plan_update_preserves_existing_dependencies_and_evidence() {
        let plan = Plan {
            steps: vec![
                step("inspect", Phase::Explore, &[], StepStatus::Done, &[1]),
                step("edit", Phase::Implement, &["inspect"], StepStatus::Done, &[2]),
                step("verify", Phase::Verify, &["edit"], StepStatus::InProgress, &[]),
            ],
            revision: 1,
        };
        let revised = plan.revised(&serde_json::json!([{"id":"verify", "status":"done", "evidence":[3]}]), false).unwrap();
        revised.validate(&[1, 2, 3].into_iter().collect()).unwrap();
        assert_eq!(revised.steps.len(), 3);
        assert_eq!(revised.steps[..2], plan.steps[..2]);
        assert_eq!(revised.steps[2].depends_on, ["edit"]);
        assert!(revised.can_finish(false, None, None, false, None).is_ok());
    }

    #[test]
    fn done_requires_evidence_and_completed_dependencies() {
        let ev: BTreeSet<u64> = [10, 11].into_iter().collect();
        let no_ev = Plan {
            steps: vec![step("S1", Phase::Explore, &[], StepStatus::Done, &[])],
            revision: 1,
        };
        assert!(no_ev.validate(&ev).is_err());

        let dep_pending = Plan {
            steps: vec![
                step("S1", Phase::Explore, &[], StepStatus::Pending, &[]),
                step("S2", Phase::Implement, &["S1"], StepStatus::Done, &[10]),
            ],
            revision: 1,
        };
        assert!(dep_pending.validate(&ev).is_err());

        let valid = Plan {
            steps: vec![
                step("S1", Phase::Explore, &[], StepStatus::Done, &[10]),
                step("S2", Phase::Implement, &["S1"], StepStatus::Pending, &[]),
            ],
            revision: 1,
        };
        valid.validate(&ev).unwrap();
    }

    #[test]
    fn blocked_step_does_not_prevent_independent_work_or_count_as_success() {
        let mut plan = Plan {
            steps: vec![
                step("blocked", Phase::Explore, &[], StepStatus::Blocked, &[]),
                step("dependent", Phase::Implement, &["blocked"], StepStatus::Pending, &[]),
                step("independent", Phase::Implement, &[], StepStatus::Pending, &[]),
            ],
            revision: 1,
        };
        assert_eq!(plan.ready_steps().iter().map(|s| s.id.as_str()).collect::<Vec<_>>(), ["independent"]);
        plan.steps[1].status = StepStatus::Blocked;
        plan.steps[2].status = StepStatus::Done;
        assert!(plan.can_finish(false, None, None, false, None).unwrap_err().contains("blocked"));
    }

    #[test]
    fn ready_frontier_effort_reflection_and_digest_shrink() {
        let mut plan = Plan {
            steps: vec![
                step("S1", Phase::Explore, &[], StepStatus::Done, &[1]),
                step("S2", Phase::Implement, &["S1"], StepStatus::InProgress, &[]),
                step("S3", Phase::Verify, &["S2"], StepStatus::Pending, &[]),
            ],
            revision: 2,
        };
        let ready: Vec<_> = plan.ready_steps().into_iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ready, ["S2"]);

        // Clean Implement step -> low effort; after reflection / repeat / recovery -> high effort.
        assert_eq!(plan.recommended_effort(0, false), "low");
        assert_eq!(plan.recommended_effort(1, false), "high");
        assert_eq!(plan.recommended_effort(0, true), "high");

        plan.record_reflection("S2", "Compile failed: missing lifetime on Foo", false);
        assert_eq!(plan.steps[1].attempts, 1);
        assert_eq!(plan.recommended_effort(0, false), "high");

        // Verify post-edit validation and review gates.
        let all_done = Plan {
            steps: vec![
                step("S1", Phase::Explore, &[], StepStatus::Done, &[1]),
                step("S2", Phase::Implement, &["S1"], StepStatus::Done, &[2]),
                step("S3", Phase::Verify, &["S2"], StepStatus::Done, &[3]),
            ],
            revision: 3,
        };
        assert!(all_done.can_finish(true, Some(5), Some(3), true, Some(7)).is_err());
        assert!(all_done.can_finish(true, Some(5), Some(6), true, Some(4)).is_err());
        assert!(all_done.can_finish(true, Some(5), Some(6), true, Some(7)).is_ok());
        assert!(all_done.can_finish(true, Some(5), Some(6), false, None).is_ok());

        let d0 = plan.compact_digest(0);
        let d1 = plan.compact_digest(1);
        let d2 = plan.compact_digest(2);
        assert!(d0.len() > d1.len() && d1.len() > d2.len());
    }
}
