//! Four-stage KV-cache-friendly compaction and seamless handoff signaling.
//! Keeps the fixed prefix byte-identical between compactions so server KV prefix cache hits stay high,
//! prunes stale verbose tool outputs before touching dialogue turns, uses plan-anchored LLM summarization
//! with a deterministic extractive fallback on failure, and signals clean handoffs before hard OOM.

use super::memory::{EpisodicKind, MemoryStore};
use super::plan::Plan;
use super::shorten;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolResultRecord {
    pub id: u64,
    pub tool: String,
    #[serde(default)]
    pub target: String,
    pub raw_len: usize,
    pub content: String,
    #[serde(default)]
    pub pruned: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TurnRecord {
    pub id: u64,
    pub assistant_content: String,
    #[serde(default)]
    pub reasoning_content: String,
    #[serde(default)]
    pub tool_calls: Vec<Value>,
    #[serde(default)]
    pub tool_results: Vec<ToolResultRecord>,
    #[serde(default)]
    pub state_footer: String,
}

#[derive(Clone, Debug)]
pub struct CompactionConfig {
    pub ctx: usize,
    pub max_tokens: usize,
    pub trigger_pct: usize,
    pub target_pct: usize,
    pub safety_margin: usize,
    pub keep_recent_turns: usize,
    pub prune_result_chars: usize,
}

impl CompactionConfig {
    pub fn for_window(ctx: usize, max_tokens: usize) -> Self {
        Self {
            ctx,
            max_tokens,
            trigger_pct: 72,
            target_pct: 45,
            safety_margin: (ctx / 20).max(256),
            keep_recent_turns: 4,
            prune_result_chars: 600,
        }
    }

    pub fn hard_limit(&self, effective_ctx: usize) -> usize {
        let margin = self.safety_margin.max(256).max(effective_ctx / 20);
        effective_ctx.saturating_sub(self.max_tokens.saturating_add(margin))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompactionReport {
    pub before_tokens: usize,
    pub after_tokens: usize,
    pub ctx: usize,
    pub stage_reached: u8,
    pub pruned_outputs: usize,
    pub dropped_turns: usize,
    pub used_llm_summary: bool,
    pub needs_handoff: bool,
    pub degradation_warnings: Vec<String>,
}

pub trait TokenCounter {
    fn count_tokens(&self, messages: &[Value]) -> Result<(usize, usize)>;
}

pub trait Summarizer {
    fn summarize_turns(&self, previous_summary: &str, turns: &[TurnRecord], plan_digest: &str) -> Result<String>;
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ConversationState {
    pub task: String,
    #[serde(default)]
    pub initial_context: String,
    #[serde(default)]
    pub compacted_summary: String,
    #[serde(default)]
    pub history: Vec<TurnRecord>,
    #[serde(default)]
    pub omitted_turns: u64,
}

impl ConversationState {
    pub fn new(task: String) -> Self {
        Self {
            task,
            initial_context: String::new(),
            compacted_summary: String::new(),
            history: Vec::new(),
            omitted_turns: 0,
        }
    }
}

/// Formats the `<runtime_state>` snapshot block (working memory, plan digest, and BM25 memory hits)
/// anchored to Turn 0's prompt or appended to a turn's final tool output so history stays append-only.
pub fn format_state_footer(
    plan: &Plan,
    memory: &MemoryStore,
    root: &Path,
    digest_level: usize,
    memory_budget_chars: usize,
    turn_num: u64,
    omitted_turns: u64,
) -> String {
    let plan_text = plan.compact_digest(digest_level);
    let working_text = memory.working.render(1200);
    let auto_mem = memory.auto_context(root, &plan_text, memory_budget_chars);

    let mut tail = format!(
        "<runtime_state turn=\"{turn_num}\" omitted=\"{omitted_turns}\">\n{working_text}\n\n{plan_text}"
    );
    if !auto_mem.is_empty() {
        tail.push_str("\n\nRelevant memory:\n");
        tail.push_str(&auto_mem);
    }
    tail.push_str("\n</runtime_state>");
    tail
}

/// Builds the full chat messages array in strictly append-only order so server KV prefix caches
/// hit across consecutive turns, preserving `reasoning_content` and embedding state footers inline.
pub fn build_messages(
    system_prompt: &str,
    conv: &ConversationState,
    plan: &Plan,
    memory: &MemoryStore,
    root: &Path,
    digest_level: usize,
    memory_budget_chars: usize,
    turn_num: u64,
) -> Vec<Value> {
    let mut user_body = format!("<task>\n{}\n</task>", conv.task);
    if conv.history.is_empty() && (conv.initial_context.is_empty() || digest_level > 0) {
        let init = format_state_footer(
            plan,
            memory,
            root,
            digest_level,
            memory_budget_chars,
            turn_num,
            conv.omitted_turns,
        );
        user_body.push_str("\n\n");
        user_body.push_str(&init);
    } else if !conv.initial_context.is_empty() {
        user_body.push_str("\n\n");
        user_body.push_str(&conv.initial_context);
    }
    if !conv.compacted_summary.is_empty() {
        user_body.push_str(&format!(
            "\n\n<compacted_episodic_summary>\n{}\n</compacted_episodic_summary>",
            conv.compacted_summary
        ));
    }

    let mut msgs = vec![
        json!({"role": "system", "content": system_prompt}),
        json!({"role": "user", "content": user_body}),
    ];

    for t in &conv.history {
        if t.tool_calls.is_empty() {
            let mut amsg = json!({"role": "assistant", "content": t.assistant_content});
            if !t.reasoning_content.is_empty() {
                amsg["reasoning_content"] = json!(t.reasoning_content);
            }
            msgs.push(amsg);
            for (idx, res) in t.tool_results.iter().enumerate() {
                let mut content = format!(
                    "<tool_result id=\"{}\" tool=\"{}\" target=\"{}\">\n{}\n</tool_result>",
                    res.id, res.tool, res.target, res.content
                );
                if idx + 1 == t.tool_results.len() && !t.state_footer.is_empty() {
                    content.push_str("\n\n");
                    content.push_str(&t.state_footer);
                }
                msgs.push(json!({"role": "user", "content": content}));
            }
        } else {
            let mut amsg = json!({"role": "assistant", "tool_calls": t.tool_calls});
            if !t.assistant_content.is_empty() {
                amsg["content"] = json!(t.assistant_content);
            } else {
                amsg["content"] = Value::Null;
            }
            if !t.reasoning_content.is_empty() {
                amsg["reasoning_content"] = json!(t.reasoning_content);
            }
            msgs.push(amsg);
            for (idx, res) in t.tool_results.iter().enumerate() {
                let call_id = t
                    .tool_calls
                    .get(idx)
                    .and_then(|c| c["id"].as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("call_{}_{}", t.id, res.id));
                let mut content = res.content.clone();
                if idx + 1 == t.tool_results.len() && !t.state_footer.is_empty() {
                    content.push_str("\n\n");
                    content.push_str(&t.state_footer);
                }
                msgs.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": content
                }));
            }
        }
    }

    msgs
}

/// Deterministic fallback summary used when the LLM summarizer errors or times out.
pub fn deterministic_summary(
    previous: &str,
    turns: &[TurnRecord],
    plan_digest: &str,
    memory: &MemoryStore,
) -> String {
    let mut actions = Vec::new();
    let mut targets = BTreeSet::new();
    let mut failures = Vec::new();
    for t in turns {
        for r in &t.tool_results {
            if !r.target.is_empty() {
                targets.insert(r.target.clone());
            }
            let lower = r.content.to_ascii_lowercase();
            if lower.contains("error") || lower.contains("failed") || lower.contains("rejected") {
                failures.push(format!("#{} {} {}: {}", r.id, r.tool, r.target, shorten(&r.content, 120)));
            } else {
                actions.push(format!("#{} {}({})", r.id, r.tool, r.target));
            }
        }
    }
    let mut doc = String::new();
    if !previous.trim().is_empty() {
        doc.push_str("Prior digest:\n");
        doc.push_str(&shorten(previous.trim(), 1200));
        doc.push_str("\n\n");
    }
    doc.push_str("Plan snapshot:\n");
    doc.push_str(&shorten(plan_digest, 800));
    if !targets.is_empty() {
        let list: Vec<String> = targets.into_iter().take(16).collect();
        doc.push_str(&format!("\nFiles/targets touched: {}", list.join(", ")));
    }
    if !actions.is_empty() {
        let kept: Vec<String> = actions.into_iter().rev().take(10).rev().collect();
        doc.push_str(&format!("\nCompleted actions: {}", kept.join("; ")));
    }
    if !failures.is_empty() {
        let kept: Vec<String> = failures.into_iter().rev().take(4).rev().collect();
        doc.push_str(&format!("\nObserved errors: {}", kept.join(" | ")));
    }
    if !memory.working.modified_files.is_empty() {
        doc.push_str(&format!("\nModified files: {}", memory.working.modified_files.join(", ")));
    }
    shorten(&doc, 3200)
}

/// Runs the 4-stage KV-cache-friendly compaction algorithm and returns finalized chat messages + report.
#[allow(clippy::too_many_arguments)]
pub fn compact_to_fit(
    system_prompt: &str,
    conv: &mut ConversationState,
    plan: &Plan,
    memory: &mut MemoryStore,
    root: &Path,
    cfg: &CompactionConfig,
    turn_num: u64,
    force: bool,
    counter: &dyn TokenCounter,
    summarizer: &dyn Summarizer,
) -> Result<(Vec<Value>, CompactionReport)> {
    let mut digest_level = 0usize;
    let mut mem_budget = 1600usize;

    let build = |c: &ConversationState, m: &MemoryStore, dl: usize, mb: usize| {
        build_messages(system_prompt, c, plan, m, root, dl, mb, turn_num)
    };

    let mut msgs = build(conv, memory, digest_level, mem_budget);
    let (mut input, server_ctx) = counter.count_tokens(&msgs)?;
    let effective_ctx = if server_ctx > 0 { cfg.ctx.min(server_ctx) } else { cfg.ctx };
    let hard_limit = cfg.hard_limit(effective_ctx);
    let trigger = (effective_ctx * cfg.trigger_pct / 100).min(hard_limit);
    let target = (effective_ctx * cfg.target_pct / 100).min(hard_limit);

    let mut report = CompactionReport {
        before_tokens: input,
        after_tokens: input,
        ctx: effective_ctx,
        ..Default::default()
    };

    if input >= trigger * 90 / 100 {
        report.degradation_warnings.push(format!(
            "context pressure at {input}/{effective_ctx} tokens (trigger {trigger}, hard limit {hard_limit})"
        ));
    }

    // Stage 0: fits below trigger -> zero mutation, preserves KV cache prefix byte-for-byte.
    if !force && input <= trigger {
        return Ok((msgs, report));
    }

    // Stage 1: prune verbose tool outputs older than `keep_recent_turns` without invoking the LLM.
    if conv.history.len() > cfg.keep_recent_turns {
        let cutoff = conv.history.len() - cfg.keep_recent_turns;
        let mut pruned_now = 0usize;
        let mut touched_old_turn = false;
        for turn in &mut conv.history[..cutoff] {
            if !turn.state_footer.is_empty() {
                turn.state_footer.clear();
                touched_old_turn = true;
            }
            for res in &mut turn.tool_results {
                if !res.pruned && res.content.len() > cfg.prune_result_chars {
                    res.content = format!(
                        "[pruned result #{} ({} {}, {} chars) — inspect via memory_search or read_file]",
                        res.id, res.tool, res.target, res.raw_len
                    );
                    res.pruned = true;
                    pruned_now += 1;
                    touched_old_turn = true;
                }
            }
        }
        if touched_old_turn {
            report.stage_reached = 1;
            report.pruned_outputs += pruned_now;
            msgs = build(conv, memory, digest_level, mem_budget);
            input = counter.count_tokens(&msgs)?.0;
            report.after_tokens = input;
            if !force && input <= trigger {
                return Ok((msgs, report));
            }
        }
    }

    // Stage 2: Plan-anchored semantic summarization of oldest history half (keeps newest tail).
    while (input > target || (force && input > hard_limit)) && conv.history.len() > 1 {
        report.stage_reached = report.stage_reached.max(2);
        let drop_n = (conv.history.len() / 2).max(1).min(conv.history.len() - 1);
        let dropped_slice: Vec<TurnRecord> = conv.history[..drop_n].to_vec();
        let plan_digest = plan.compact_digest(1);
        let new_summary = match summarizer.summarize_turns(&conv.compacted_summary, &dropped_slice, &plan_digest) {
            Ok(s) if !s.trim().is_empty() => {
                report.used_llm_summary = true;
                shorten(s.trim(), 3200)
            }
            Ok(_) | Err(_) => {
                report.degradation_warnings.push(
                    "LLM summarizer unavailable; applied deterministic plan-anchored digest".into(),
                );
                deterministic_summary(&conv.compacted_summary, &dropped_slice, &plan_digest, memory)
            }
        };

        let touched: Vec<String> = dropped_slice
            .iter()
            .flat_map(|t| t.tool_results.iter().map(|r| r.target.clone()))
            .filter(|s| !s.is_empty())
            .collect();
        let tool_ids: Vec<u64> = dropped_slice
            .iter()
            .flat_map(|t| t.tool_results.iter().map(|r| r.id))
            .collect();
        memory.push_episodic(
            EpisodicKind::Milestone,
            format!("Compacted {drop_n} turns: {}", shorten(&new_summary, 320)),
            touched,
            tool_ids,
            turn_num,
        );

        conv.compacted_summary = new_summary;
        conv.history.drain(..drop_n);
        conv.omitted_turns += drop_n as u64;
        conv.initial_context = format_state_footer(
            plan,
            memory,
            root,
            digest_level,
            mem_budget,
            turn_num,
            conv.omitted_turns,
        );
        report.dropped_turns += drop_n;

        msgs = build(conv, memory, digest_level, mem_budget);
        input = counter.count_tokens(&msgs)?.0;
        report.after_tokens = input;
        if input <= target && (!force || input <= hard_limit) {
            break;
        }
    }

    if !force && input <= hard_limit {
        return Ok((msgs, report));
    }

    // Stage 3: Emergency core trim (shrink plan digest & memory, shorten remaining single turn, or request handoff).
    if input > hard_limit {
        report.stage_reached = 3;
        for (dl, mb) in [(1, 800), (2, 0)] {
            digest_level = dl;
            mem_budget = mb;
            if !conv.initial_context.is_empty() {
                conv.initial_context = format_state_footer(
                    plan,
                    memory,
                    root,
                    digest_level,
                    mem_budget,
                    turn_num,
                    conv.omitted_turns,
                );
            }
            msgs = build(conv, memory, digest_level, mem_budget);
            input = counter.count_tokens(&msgs)?.0;
            report.after_tokens = input;
            if input <= hard_limit {
                report.degradation_warnings.push("emergency trim shrank volatile plan/memory digest".into());
                return Ok((msgs, report));
            }
        }

        if let Some(last) = conv.history.last_mut() {
            last.state_footer.clear();
            for r in &mut last.tool_results {
                if r.content.len() > 512 {
                    r.content = shorten(&r.content, 512);
                    r.pruned = true;
                }
            }
            msgs = build(conv, memory, digest_level, mem_budget);
            input = counter.count_tokens(&msgs)?.0;
            report.after_tokens = input;
            if input <= hard_limit {
                report.degradation_warnings.push("truncated oversized tool result in latest turn".into());
                return Ok((msgs, report));
            }
        }

        if !conv.history.is_empty() {
            let plan_digest = plan.compact_digest(2);
            let dropped: Vec<TurnRecord> = conv.history.drain(..).collect();
            let dropped_len = dropped.len();
            conv.compacted_summary =
                deterministic_summary(&conv.compacted_summary, &dropped, &plan_digest, memory);
            conv.omitted_turns += dropped_len as u64;
            conv.initial_context = format_state_footer(
                plan,
                memory,
                root,
                digest_level,
                mem_budget,
                turn_num,
                conv.omitted_turns,
            );
            report.dropped_turns += dropped_len;
            msgs = build(conv, memory, digest_level, mem_budget);
            input = counter.count_tokens(&msgs)?.0;
            report.after_tokens = input;
            if input <= hard_limit {
                return Ok((msgs, report));
            }
        }

        if !conv.compacted_summary.is_empty() {
            conv.compacted_summary = shorten(&conv.compacted_summary, 600);
            msgs = build(conv, memory, digest_level, mem_budget);
            input = counter.count_tokens(&msgs)?.0;
            report.after_tokens = input;
        }

        if input > hard_limit {
            report.needs_handoff = true;
            report.degradation_warnings.push(format!(
                "core prompt ({input} tokens) exceeds safe ceiling ({hard_limit}); session handoff needed"
            ));
        }
    }

    Ok((msgs, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::memory::ProjectMemory;
    use crate::agent::plan::{Phase, PlanStep, StepStatus};
    use anyhow::bail;
    use std::cell::Cell;

    struct CharCounter {
        ctx: usize,
        chars_per_token: usize,
    }

    impl TokenCounter for CharCounter {
        fn count_tokens(&self, messages: &[Value]) -> Result<(usize, usize)> {
            let chars: usize = messages
                .iter()
                .map(|m| {
                    let s = m.to_string();
                    s.len()
                })
                .sum();
            Ok((chars.div_ceil(self.chars_per_token), self.ctx))
        }
    }

    struct StubSummarizer {
        fail: bool,
        calls: Cell<usize>,
    }

    impl Summarizer for StubSummarizer {
        fn summarize_turns(&self, _prev: &str, turns: &[TurnRecord], _plan: &str) -> Result<String> {
            self.calls.set(self.calls.get() + 1);
            if self.fail {
                bail!("simulated summarizer failure");
            }
            Ok(format!("Summarized {} turns cleanly.", turns.len()))
        }
    }

    fn sample_plan() -> Plan {
        Plan {
            steps: vec![PlanStep {
                id: "S1".into(),
                title: "Inspect parser".into(),
                phase: Phase::Explore,
                depends_on: vec![],
                acceptance: "Understand token parser".into(),
                status: StepStatus::InProgress,
                evidence: vec![],
                attempts: 0,
                reflection: None,
            }],
            revision: 1,
        }
    }

    fn make_turn(id: u64, payload_len: usize) -> TurnRecord {
        TurnRecord {
            id,
            assistant_content: format!("step {id}"),
            reasoning_content: format!("reasoning step {id}"),
            tool_calls: vec![json!({"id": format!("call_{id}"), "type": "function", "function": {"name": "read_file", "arguments": "{}"}})],
            tool_results: vec![ToolResultRecord {
                id,
                tool: "read_file".into(),
                target: format!("src/f{id}.rs"),
                raw_len: payload_len,
                content: "x".repeat(payload_len),
                pruned: false,
            }],
            state_footer: String::new(),
        }
    }

    #[test]
    fn stage0_preserves_byte_identical_prefix() {
        let root = std::env::temp_dir();
        let mut mem = MemoryStore::new(root.clone(), "Solve task".into(), ProjectMemory::new(root.clone()));
        let plan = sample_plan();
        let mut conv = ConversationState::new("Solve task".into());
        conv.initial_context = format_state_footer(&plan, &mem, &root, 0, 1200, 1, 0);
        let mut t1 = make_turn(1, 50);
        t1.state_footer = format_state_footer(&plan, &mem, &root, 0, 1200, 2, 0);
        conv.history.push(t1);
        let cfg = CompactionConfig::for_window(16384, 3072);
        let counter = CharCounter { ctx: 16384, chars_per_token: 4 };
        let sum = StubSummarizer { fail: false, calls: Cell::new(0) };

        let (m1, r1) = compact_to_fit("SYS", &mut conv, &plan, &mut mem, &root, &cfg, 2, false, &counter, &sum).unwrap();
        assert_eq!(r1.stage_reached, 0);
        assert_eq!(sum.calls.get(), 0);
        assert_eq!(m1[2]["reasoning_content"], "reasoning step 1");

        let mut t2 = make_turn(2, 50);
        t2.state_footer = format_state_footer(&plan, &mem, &root, 0, 1200, 3, 0);
        conv.history.push(t2);
        let (m2, r2) = compact_to_fit("SYS", &mut conv, &plan, &mut mem, &root, &cfg, 3, false, &counter, &sum).unwrap();
        assert_eq!(r2.stage_reached, 0);
        assert_eq!(&m1[..], &m2[..m1.len()]);
        assert!(m2.last().unwrap()["content"].as_str().unwrap().contains("<runtime_state"));
    }

    #[test]
    fn stage1_prunes_old_outputs_without_calling_llm_summarizer() {
        let root = std::env::temp_dir();
        let mut conv = ConversationState::new("Solve task".into());
        // 3 old turns with verbose outputs + 3 recent compact turns.
        for i in 1..=3 {
            conv.history.push(make_turn(i, 2500));
        }
        for i in 4..=6 {
            conv.history.push(make_turn(i, 200));
        }
        let mut mem = MemoryStore::new(root.clone(), "Solve task".into(), ProjectMemory::new(root.clone()));
        let plan = sample_plan();
        // Total ~8900 chars (~2225 tok) > trigger (2500*72/100 = 1800).
        // After pruning old 3 turns, remaining drops to ~1400 chars (~350 tok) <= trigger.
        let mut cfg = CompactionConfig::for_window(2500, 200);
        cfg.keep_recent_turns = 3;
        cfg.prune_result_chars = 300;
        let counter = CharCounter { ctx: 2500, chars_per_token: 4 };
        let sum = StubSummarizer { fail: false, calls: Cell::new(0) };

        let (_msgs, rep) = compact_to_fit("SYS", &mut conv, &plan, &mut mem, &root, &cfg, 7, false, &counter, &sum).unwrap();
        assert_eq!(rep.stage_reached, 1);
        assert_eq!(rep.pruned_outputs, 3);
        assert_eq!(sum.calls.get(), 0);
        assert!(conv.history[0].tool_results[0].pruned);
        assert!(!conv.history.last().unwrap().tool_results[0].pruned);
    }

    #[test]
    fn stage2_summarizes_and_falls_back_cleanly_when_llm_fails() {
        let root = std::env::temp_dir();
        let mut conv = ConversationState::new("Solve task".into());
        for i in 1..=6 {
            conv.history.push(make_turn(i, 400));
        }
        let mut mem = MemoryStore::new(root.clone(), "Solve task".into(), ProjectMemory::new(root.clone()));
        let plan = sample_plan();
        let mut cfg = CompactionConfig::for_window(1000, 150);
        cfg.keep_recent_turns = 1;
        cfg.prune_result_chars = 500; // prevent stage 1 from shrinking enough alone
        let counter = CharCounter { ctx: 1000, chars_per_token: 4 };
        let sum = StubSummarizer { fail: true, calls: Cell::new(0) };

        let (_msgs, rep) = compact_to_fit("SYS", &mut conv, &plan, &mut mem, &root, &cfg, 7, false, &counter, &sum).unwrap();
        assert!(rep.stage_reached >= 2);
        assert!(sum.calls.get() >= 1);
        assert!(!rep.used_llm_summary);
        assert!(rep.dropped_turns >= 1);
        assert!(!conv.compacted_summary.is_empty());
        assert!(!mem.episodic.is_empty());
        assert!(rep.degradation_warnings.iter().any(|w| w.contains("deterministic")));
    }

    #[test]
    fn stage3_signals_handoff_cleanly_when_core_exceeds_hard_limit() {
        let root = std::env::temp_dir();
        let mut conv = ConversationState::new("A".repeat(4000));
        let mut mem = MemoryStore::new(root.clone(), "Goal".into(), ProjectMemory::new(root.clone()));
        let plan = sample_plan();
        let cfg = CompactionConfig::for_window(1024, 300); // hard_limit = 1024 - (300 + 256) = 468 tokens (< 1000 tokens of task!)
        let counter = CharCounter { ctx: 1024, chars_per_token: 4 };
        let sum = StubSummarizer { fail: false, calls: Cell::new(0) };

        let (_msgs, rep) = compact_to_fit("SYS", &mut conv, &plan, &mut mem, &root, &cfg, 1, false, &counter, &sum).unwrap();
        assert_eq!(rep.stage_reached, 3);
        assert!(rep.needs_handoff);
        assert!(rep.after_tokens > cfg.hard_limit(1024));
    }
}
