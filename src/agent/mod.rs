#![allow(dead_code)]
//! Autonomous local coding agent runtime and planning/memory/compaction modules.

pub mod compact;
pub mod memory;
pub mod plan;

use anyhow::{Result, bail};
use clap::Args as ClapArgs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub(super) enum Sampling {
    /// Deterministic control sampler (temp 0.0 unless overridden).
    Control,
    /// Qwen4 balanced coding sampler (temp 0.3 / 0.6, top_k 20, top_p 0.85, presence 0.2).
    Qwen,
    /// Qwen4 deep thinking sampler for reasoning phases.
    Swift,
}

#[derive(ClapArgs, Debug)]
pub(super) struct Args {
    /// Git repository root.
    #[arg(long)]
    pub root: PathBuf,
    /// Session name (ASCII letters, digits, hyphens, underscores).
    #[arg(long)]
    pub session: String,
    /// Task prompt for a new session.
    #[arg(long, conflicts_with = "resume", required_unless_present = "resume")]
    pub task: Option<String>,
    /// Resume an existing checkpointed session (or handoff).
    #[arg(long)]
    pub resume: bool,
    /// Loopback server port for rustingstrata serve.
    #[arg(long, default_value_t = 8080)]
    pub port: u16,
    /// Model alias or identifier sent in chat requests.
    #[arg(long, default_value = "qwen4-devops-ptbr")]
    pub model: String,
    /// Upper bound on effective context window (tokens).
    #[arg(long, default_value_t = 16384)]
    pub ctx: usize,
    /// Maximum agent decisions per run.
    #[arg(long, default_value_t = 100)]
    pub max_steps: usize,
    /// Maximum output tokens reserved per turn.
    #[arg(long, default_value_t = 3072)]
    pub max_tokens: usize,
    /// Sampling preset (can be overridden by --temperature).
    #[arg(long, value_enum, default_value_t = Sampling::Qwen)]
    pub sampling: Sampling,
    /// Override sampling temperature.
    #[arg(long)]
    pub temperature: Option<f64>,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Start in an isolated sibling Git worktree (requires --allow-write).
    #[arg(long, conflicts_with = "resume", requires = "allow_write")]
    pub worktree: Option<String>,
    /// Enable file edits, writes, deletes, renames, and git worktrees.
    #[arg(long)]
    pub allow_write: bool,
    /// Enable supervised command and web-server test execution.
    #[arg(long)]
    pub allow_run: bool,
    /// Enable web search and sanitized web page fetching.
    #[arg(long)]
    pub allow_web: bool,
    /// Optional MCP config JSON (`mcpServers`) to expose external tools to the agent.
    #[arg(long)]
    pub mcp: Option<PathBuf>,
    /// Maximum automatic session handoffs on context exhaustion [default: 4].
    #[arg(long, default_value_t = 4)]
    pub max_handoffs: usize,
}

/// UTF-8 safe character truncation adding `...` when shortened.
pub(super) fn shorten(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut it = s.char_indices();
    if it.nth(max_chars).is_none() {
        return s.to_string();
    }
    let keep = max_chars.saturating_sub(3);
    let mut out: String = s.chars().take(keep).collect();
    if max_chars >= 3 {
        out.push_str("...");
    }
    out
}

/// Validate safe session/worktree identifier (`1..=64`, ASCII `[A-Za-z0-9_-]`, no leading `-`).
pub(super) fn valid_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && !s.starts_with('-')
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}

pub(super) fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

pub(super) fn run(_args: Args) -> Result<()> {
    bail!("agent orchestrator loop will be completed in Milestone 2")
}
