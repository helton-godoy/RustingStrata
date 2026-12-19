//! Three-tier pure-Rust memory engine with code-aware BM25 retrieval,
//! file-fingerprint stale invalidation, atomic persistence, and OpenCode continuity bridging.

use super::{now_unix, shorten};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};

pub const MAX_EPISODIC: usize = 128;
pub const MAX_PROJECT_FACTS: usize = 256;
pub const MAX_EVIDENCE_ARCHIVE: usize = 256;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct FileFingerprint {
    pub len: u64,
    pub hash: u64,
}

fn fnv1a_file(path: &Path) -> Option<FileFingerprint> {
    let meta = fs::symlink_metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let f = fs::File::open(path).ok()?;
    let mut reader = BufReader::new(f);
    let mut hash: u64 = 0xcbf29ce484222325;
    let mut len: u64 = 0;
    let mut buf = [0u8; 4096];
    loop {
        let n = reader.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        len += n as u64;
        for &b in &buf[..n] {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    Some(FileFingerprint { len, hash })
}

pub fn safe_rel_path(rel: &str) -> bool {
    let p = Path::new(rel);
    !rel.is_empty()
        && !p.is_absolute()
        && p.components().all(|c| matches!(c, Component::Normal(_)))
}

pub fn fingerprint_rel(root: &Path, rel: &str) -> Option<FileFingerprint> {
    if !safe_rel_path(rel) {
        return None;
    }
    fnv1a_file(&root.join(rel))
}

fn short_sha(sha: &str) -> String {
    sha.chars().take(12).collect()
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkingMemory {
    pub goal: String,
    #[serde(default)]
    pub active_branch: String,
    #[serde(default)]
    pub active_worktree: String,
    #[serde(default)]
    pub modified_files: Vec<String>,
    #[serde(default)]
    pub last_error: Option<String>,
    #[serde(default)]
    pub open_questions: Vec<String>,
    #[serde(default)]
    pub last_checkpoint_sha: Option<String>,
    #[serde(default)]
    pub file_contracts: Vec<(String, String)>,
}

impl WorkingMemory {
    pub fn note_modified(&mut self, rel: &str) {
        if !rel.is_empty() && !self.modified_files.iter().any(|f| f == rel) {
            self.modified_files.push(rel.to_string());
        }
    }

    pub fn note_contract(&mut self, rel: &str, summary: &str) {
        if rel.is_empty() || summary.trim().is_empty() {
            return;
        }
        let compact = shorten(summary.trim(), 160);
        if let Some(entry) = self.file_contracts.iter_mut().find(|(f, _)| f == rel) {
            entry.1 = compact;
        } else {
            self.file_contracts.push((rel.to_string(), compact));
            if self.file_contracts.len() > 16 {
                let drop_n = self.file_contracts.len() - 16;
                self.file_contracts.drain(0..drop_n);
            }
        }
    }

    pub fn render(&self, max_chars: usize) -> String {
        let mut s = format!("Goal: {}", shorten(&self.goal, 240));
        if !self.active_branch.is_empty() || !self.active_worktree.is_empty() {
            s.push_str(&format!(
                "\nRepo: branch={} worktree={}",
                if self.active_branch.is_empty() { "-" } else { &self.active_branch },
                if self.active_worktree.is_empty() { "main" } else { &self.active_worktree }
            ));
        }
        if let Some(sha) = &self.last_checkpoint_sha {
            s.push_str(&format!("\nCheckpoint: {}", short_sha(sha)));
        }
        if !self.modified_files.is_empty() {
            let files: Vec<&str> = self.modified_files.iter().rev().take(12).map(String::as_str).collect();
            s.push_str(&format!("\nModified: {}", files.join(", ")));
        }
        if !self.file_contracts.is_empty() {
            let contracts: Vec<String> = self
                .file_contracts
                .iter()
                .rev()
                .take(8)
                .map(|(f, c)| format!("{f}: {}", shorten(c, 90)))
                .collect();
            s.push_str(&format!("\nContracts:\n- {}", contracts.join("\n- ")));
        }
        if let Some(err) = &self.last_error {
            s.push_str(&format!("\nLast error: {}", shorten(err, 220)));
        }
        if !self.open_questions.is_empty() {
            let qs: Vec<String> = self.open_questions.iter().take(3).map(|q| shorten(q, 100)).collect();
            s.push_str(&format!("\nOpen questions: {}", qs.join("; ")));
        }
        shorten(&s, max_chars)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EpisodicKind {
    Decision,
    Milestone,
    FailedAttempt,
    Finding,
}

impl EpisodicKind {
    pub fn as_str(self) -> &'static str {
        match self {
            EpisodicKind::Decision => "decision",
            EpisodicKind::Milestone => "milestone",
            EpisodicKind::FailedAttempt => "failed_attempt",
            EpisodicKind::Finding => "finding",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct EpisodicEntry {
    pub id: u64,
    pub kind: EpisodicKind,
    pub summary: String,
    #[serde(default)]
    pub files: Vec<String>,
    #[serde(default)]
    pub tool_ids: Vec<u64>,
    pub turn: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProjectFact {
    pub key: String,
    pub category: String,
    pub text: String,
    #[serde(default)]
    pub files: Vec<(String, FileFingerprint)>,
    pub updated_unix: u64,
}

impl ProjectFact {
    /// Returns `true` if no files are linked or every linked file still matches its recorded fingerprint.
    pub fn check_freshness(&self, root: &Path) -> bool {
        self.files
            .iter()
            .all(|(rel, expected)| fingerprint_rel(root, rel).is_some_and(|live| live == *expected))
    }

    pub fn stale_files(&self, root: &Path) -> Vec<String> {
        self.files
            .iter()
            .filter_map(|(rel, expected)| {
                let fresh = fingerprint_rel(root, rel).is_some_and(|live| live == *expected);
                (!fresh).then(|| rel.clone())
            })
            .collect()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProjectMemory {
    pub version: u32,
    pub repo_root: PathBuf,
    #[serde(default)]
    pub entries: Vec<ProjectFact>,
}

impl ProjectMemory {
    pub fn new(repo_root: PathBuf) -> Self {
        Self { version: 1, repo_root, entries: Vec::new() }
    }

    pub fn upsert(
        &mut self,
        root: &Path,
        key: &str,
        category: &str,
        text: &str,
        linked_files: &[String],
    ) {
        let mut fps = Vec::new();
        for rel in linked_files.iter().take(8) {
            if let Some(fp) = fingerprint_rel(root, rel) {
                fps.push((rel.clone(), fp));
            }
        }
        let fact = ProjectFact {
            key: shorten(key.trim(), 96),
            category: shorten(category.trim(), 32),
            text: shorten(text.trim(), 2048),
            files: fps,
            updated_unix: now_unix(),
        };
        if self.entries.iter().any(|e| e.key == fact.key) {
            if let Some(existing) = self.entries.iter_mut().find(|e| e.key == fact.key) {
                *existing = fact;
            }
            return;
        }
        while self.entries.len() >= MAX_PROJECT_FACTS {
            let Some((oldest_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.updated_unix)
            else {
                break;
            };
            self.entries.remove(oldest_idx);
        }
        self.entries.push(fact);
    }

    pub fn load(path: &Path, root: &Path) -> Self {
        let Ok(bytes) = fs::read(path) else {
            return Self::new(root.to_path_buf());
        };
        serde_json::from_slice::<Self>(&bytes)
            .ok()
            .filter(|pm| pm.version == 1)
            .unwrap_or_else(|| Self::new(root.to_path_buf()))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let parent = path.parent().context("project memory path missing parent")?;
        create_private_dir(parent)?;
        let data = serde_json::to_vec_pretty(self)?;
        write_atomic_private(path, &data)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArchivedEvidence {
    pub id: u64,
    pub action: String,
    #[serde(default)]
    pub target: String,
    #[serde(default)]
    pub detail: String,
    pub excerpt: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MemoryHit {
    pub source: &'static str,
    pub title: String,
    pub text: String,
    pub stale: bool,
    pub score: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryStore {
    pub working: WorkingMemory,
    #[serde(default)]
    pub episodic: Vec<EpisodicEntry>,
    pub project: ProjectMemory,
    #[serde(default)]
    pub evidence: Vec<ArchivedEvidence>,
    #[serde(default)]
    next_episodic_id: u64,
}

impl MemoryStore {
    pub fn new(_root: PathBuf, goal: String, project: ProjectMemory) -> Self {
        Self {
            working: WorkingMemory { goal, ..Default::default() },
            episodic: Vec::new(),
            project,
            evidence: Vec::new(),
            next_episodic_id: 1,
        }
    }

    pub fn push_episodic(
        &mut self,
        kind: EpisodicKind,
        summary: String,
        files: Vec<String>,
        tool_ids: Vec<u64>,
        turn: u64,
    ) {
        let trimmed = summary.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.episodic.len() >= MAX_EPISODIC {
            let evict_idx = self
                .episodic
                .iter()
                .position(|e| e.kind == EpisodicKind::Finding)
                .or_else(|| self.episodic.iter().position(|e| e.kind == EpisodicKind::Decision))
                .unwrap_or(0);
            self.episodic.remove(evict_idx);
        }
        let id = self.next_episodic_id;
        self.next_episodic_id += 1;
        self.episodic.push(EpisodicEntry {
            id,
            kind,
            summary: shorten(trimmed, 512),
            files,
            tool_ids,
            turn,
        });
    }

    pub fn push_evidence(&mut self, item: ArchivedEvidence) {
        if self.evidence.len() >= MAX_EVIDENCE_ARCHIVE {
            self.evidence.remove(0);
        }
        self.evidence.push(item);
    }

    /// Code-aware BM25 search across Tier 3 project facts, Tier 2 episodic entries, and archived evidence.
    pub fn search(&self, root: &Path, query: &str, top_k: usize) -> Vec<MemoryHit> {
        let q_terms = tokenize_code(query);
        if q_terms.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let q_unique: HashSet<&str> = q_terms.iter().map(String::as_str).collect();

        struct Doc {
            source: &'static str,
            title: String,
            text: String,
            stale: bool,
            boost: f64,
            tokens: Vec<String>,
            tf: HashMap<String, usize>,
        }

        let mut docs = Vec::new();
        for f in &self.project.entries {
            let fresh = f.check_freshness(root);
            let stale_tag = if fresh {
                String::new()
            } else {
                format!(" [stale: file changed] ({})", f.stale_files(root).join(", "))
            };
            let raw = format!("{} {} {}{}", f.key, f.category, f.text, stale_tag);
            let tokens = tokenize_code(&format!("{} {} {}", f.key, f.category, f.text));
            let mut tf = HashMap::new();
            for t in &tokens {
                *tf.entry(t.clone()).or_insert(0) += 1;
            }
            docs.push(Doc {
                source: "project",
                title: f.key.clone(),
                text: raw,
                stale: !fresh,
                boost: if fresh { 1.25 } else { 0.45 },
                tokens,
                tf,
            });
        }
        for e in &self.episodic {
            let raw = format!("[{}] {} ({})", e.kind.as_str(), e.summary, e.files.join(", "));
            let tokens = tokenize_code(&raw);
            let mut tf = HashMap::new();
            for t in &tokens {
                *tf.entry(t.clone()).or_insert(0) += 1;
            }
            let boost = match e.kind {
                EpisodicKind::FailedAttempt | EpisodicKind::Milestone => 1.15,
                EpisodicKind::Decision => 1.05,
                EpisodicKind::Finding => 0.95,
            };
            docs.push(Doc {
                source: "episodic",
                title: format!("{}#t{}", e.kind.as_str(), e.turn),
                text: e.summary.clone(),
                stale: false,
                boost,
                tokens,
                tf,
            });
        }
        for ev in &self.evidence {
            let raw = format!("{} {} {} {}", ev.action, ev.target, ev.detail, ev.excerpt);
            let tokens = tokenize_code(&raw);
            let mut tf = HashMap::new();
            for t in &tokens {
                *tf.entry(t.clone()).or_insert(0) += 1;
            }
            docs.push(Doc {
                source: "evidence",
                title: format!("#{} {} {}", ev.id, ev.action, ev.target),
                text: shorten(&ev.excerpt, 320),
                stale: false,
                boost: 1.0,
                tokens,
                tf,
            });
        }

        if docs.is_empty() {
            return Vec::new();
        }

        let n_docs = docs.len() as f64;
        let avg_dl = (docs.iter().map(|d| d.tokens.len()).sum::<usize>() as f64 / n_docs).max(1.0);
        let mut df = HashMap::<&str, usize>::new();
        for &term in &q_unique {
            let count = docs.iter().filter(|d| d.tf.contains_key(term)).count();
            df.insert(term, count);
        }

        const K1: f64 = 1.5;
        const B: f64 = 0.75;
        let mut hits: Vec<MemoryHit> = docs
            .into_iter()
            .filter_map(|d| {
                let dl = (d.tokens.len() as f64).max(1.0);
                let mut score = 0.0;
                for &term in &q_unique {
                    let tf_val = *d.tf.get(term).unwrap_or(&0) as f64;
                    if tf_val == 0.0 {
                        continue;
                    }
                    let df_val = *df.get(term).unwrap_or(&0) as f64;
                    let idf = ((n_docs - df_val + 0.5) / (df_val + 0.5) + 1.0).ln();
                    let denom = tf_val + K1 * (1.0 - B + B * (dl / avg_dl));
                    score += idf * (tf_val * (K1 + 1.0) / denom);
                }
                if score <= 0.0 {
                    return None;
                }
                Some(MemoryHit {
                    source: d.source,
                    title: d.title,
                    text: d.text,
                    stale: d.stale,
                    score: score * d.boost,
                })
            })
            .collect();

        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits.truncate(top_k);
        hits
    }

    /// Automatically retrieves high-signal context (recent failed attempts + top-K BM25 matches)
    /// within a strict character budget, avoiding wasted tool turns on manual `recall`.
    pub fn auto_context(&self, root: &Path, active_query: &str, max_chars: usize) -> String {
        if max_chars == 0 {
            return String::new();
        }
        let mut lines = Vec::new();
        let failed: Vec<&EpisodicEntry> = self
            .episodic
            .iter()
            .rev()
            .filter(|e| e.kind == EpisodicKind::FailedAttempt)
            .take(2)
            .collect();
        for f in failed {
            lines.push(format!("- [avoid-repeat t{}] {}", f.turn, shorten(&f.summary, 180)));
        }
        let query = if active_query.trim().is_empty() {
            &self.working.goal
        } else {
            active_query
        };
        for hit in self.search(root, query, 5) {
            let stale_mark = if hit.stale && !hit.text.contains("[stale") {
                " [stale: file changed]"
            } else {
                ""
            };
            lines.push(format!(
                "- [{} {}]{} {}",
                hit.source,
                shorten(&hit.title, 48),
                stale_mark,
                shorten(&hit.text, 220)
            ));
        }
        if lines.is_empty() {
            return String::new();
        }
        shorten(&lines.join("\n"), max_chars)
    }
}

/// Code-aware tokenizer: splits identifiers on non-alphanumeric separators (`_`, `-`, `/`, `.`, `::`)
/// and camelCase / acronym boundaries, returning lowercased terms.
pub fn tokenize_code(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for segment in text.split(|c: char| !c.is_ascii_alphanumeric()) {
        if segment.is_empty() {
            continue;
        }
        let bytes = segment.as_bytes();
        let mut start = 0usize;
        for i in 1..bytes.len() {
            let prev = bytes[i - 1];
            let cur = bytes[i];
            let next = bytes.get(i + 1).copied();
            let camel = (prev.is_ascii_lowercase() || prev.is_ascii_digit()) && cur.is_ascii_uppercase();
            let acronym_end = prev.is_ascii_uppercase()
                && cur.is_ascii_uppercase()
                && next.is_some_and(|n| n.is_ascii_lowercase());
            if camel || acronym_end {
                push_lower(&segment[start..i], &mut out);
                start = i;
            }
        }
        push_lower(&segment[start..], &mut out);
    }
    out
}

fn push_lower(tok: &str, out: &mut Vec<String>) {
    let low = tok.to_ascii_lowercase();
    if low.len() >= 2 || low.bytes().all(|b| b.is_ascii_digit()) {
        out.push(low);
    }
}

/// Writes `.opencode/continuity.md` only when `.opencode/` already exists in `root`,
/// bridging checkpoints without adding untracked config folders to clean repositories.
pub fn sync_opencode_continuity(
    root: &Path,
    working: &WorkingMemory,
    plan_digest: &str,
    episodic: &[EpisodicEntry],
) -> Result<()> {
    let oc_dir = root.join(".opencode");
    if !oc_dir.is_dir() {
        return Ok(());
    }
    write_opencode_continuity(&oc_dir.join("continuity.md"), working, plan_digest, episodic)
}

pub fn write_opencode_continuity(
    path: &Path,
    working: &WorkingMemory,
    plan_digest: &str,
    episodic: &[EpisodicEntry],
) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut doc = String::from("# Continuidade do Agente Local (RustingStrata)\n\n");
    doc.push_str(&format!("## Objetivo\n{}\n\n", working.goal));
    if !working.active_branch.is_empty() || !working.active_worktree.is_empty() {
        doc.push_str(&format!(
            "## Ambiente Git\n- Branch: `{}`\n- Worktree: `{}`\n\n",
            working.active_branch,
            if working.active_worktree.is_empty() { "principal" } else { &working.active_worktree }
        ));
    }
    if let Some(sha) = &working.last_checkpoint_sha {
        doc.push_str(&format!("- Último checkpoint Git: `{}`\n\n", short_sha(sha)));
    }
    if !working.modified_files.is_empty() {
        doc.push_str("## Arquivos modificados\n");
        for f in &working.modified_files {
            doc.push_str(&format!("- `{f}`\n"));
        }
        doc.push('\n');
    }
    if !working.file_contracts.is_empty() {
        doc.push_str("## Contratos de Interface\n");
        for (f, c) in &working.file_contracts {
            doc.push_str(&format!("- `{f}`: {c}\n"));
        }
        doc.push('\n');
    }
    doc.push_str("## Estado do Plano\n");
    doc.push_str(plan_digest);
    doc.push_str("\n\n## Marcos e Falhas Recentes\n");
    for e in episodic.iter().rev().take(8).rev() {
        doc.push_str(&format!("- [{} t{}] {}\n", e.kind.as_str(), e.turn, e.summary));
    }
    if let Some(err) = &working.last_error {
        doc.push_str(&format!("\n## Último erro pendente\n{err}\n"));
    }
    write_atomic_private(path, doc.as_bytes())
}

pub fn create_private_dir(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new().recursive(true).mode(0o700).create(path)?;
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(path)?;
    }
    Ok(())
}

pub fn write_atomic_private(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let parent = path.parent().context("missing parent dir")?;
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(
        ".tmp-{}-{}-{seq}.json",
        std::process::id(),
        now_unix()
    ));
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(&tmp)?;
    let write_res = (|| -> Result<()> {
        f.write_all(bytes)?;
        f.flush()?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    drop(f);
    fs::rename(&tmp, path).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })?;
    #[cfg(unix)]
    fs::File::open(parent)?.sync_all()?;
    Ok(())
}

fn push_unique(out: &mut Vec<String>, item: &str, max_items: usize) {
    let trimmed = item.trim();
    if trimmed.is_empty() || out.len() >= max_items || out.iter().any(|x| x == trimmed) {
        return;
    }
    out.push(trimmed.to_string());
}

fn extract_quoted_after(text: &str, marker: &str, out: &mut Vec<String>, max_items: usize) {
    let mut rest = text;
    while let Some(pos) = rest.find(marker) {
        rest = &rest[pos + marker.len()..];
        let after = rest.trim_start();
        let Some(q) = after.chars().next().filter(|c| *c == '"' || *c == '\'') else {
            continue;
        };
        let tail = &after[q.len_utf8()..];
        if let Some(end) = tail.find(q) {
            let val = &tail[..end];
            if !val.is_empty() && val.len() <= 80 && !val.contains('\n') {
                push_unique(out, val, max_items);
            }
            rest = &tail[end + q.len_utf8()..];
        } else {
            break;
        }
    }
}

fn extract_ident_after_prefix(text: &str, prefixes: &[&str], out: &mut Vec<String>, max_items: usize) {
    for line in text.lines() {
        let trimmed = line.trim_start();
        for p in prefixes {
            if let Some(rest) = trimmed.strip_prefix(p) {
                let ident: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !ident.is_empty() {
                    push_unique(out, &ident, max_items);
                }
                break;
            }
        }
    }
}

fn collect_html_ids_and_refs(text: &str) -> (Vec<String>, Vec<String>) {
    let mut ids = Vec::new();
    for m in ["id=\"", "id='", "id = \"", "id = '", ".id = \"", ".id = '", ".id=\"", ".id='"] {
        let q = if m.ends_with('"') { '"' } else { '\'' };
        let mut rest = text;
        while let Some(pos) = rest.find(m) {
            // Avoid matching `data-id="` or `grid="` as DOM `id=`.
            let prev_ok = pos == 0
                || !rest.as_bytes()[pos - 1].is_ascii_alphanumeric()
                    && rest.as_bytes()[pos - 1] != b'-'
                    && rest.as_bytes()[pos - 1] != b'_';
            rest = &rest[pos + m.len()..];
            if !prev_ok && !m.starts_with('.') {
                continue;
            }
            if let Some(end) = rest.find(q) {
                let val = &rest[..end];
                if !val.is_empty()
                    && val.len() <= 64
                    && val.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
                {
                    push_unique(&mut ids, val, 32);
                }
                rest = &rest[end + 1..];
            } else {
                break;
            }
        }
    }
    let mut refs = Vec::new();
    extract_quoted_after(text, "src=", &mut refs, 8);
    extract_quoted_after(text, "href=", &mut refs, 8);
    (ids, refs)
}

fn collect_js_dom_queries(text: &str) -> Vec<String> {
    let mut dom = Vec::new();
    extract_quoted_after(text, "getElementById(", &mut dom, 24);
    let mut selectors = Vec::new();
    extract_quoted_after(text, "querySelector(", &mut selectors, 24);
    for sel in selectors {
        if let Some(stripped) = sel.strip_prefix('#') {
            let id: String = stripped
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
                .collect();
            push_unique(&mut dom, &id, 24);
        }
    }
    dom
}

/// Builds a compact one-line structural interface summary of a source/asset file
/// so cross-file names and DOM IDs survive short-context compactions.
pub fn extract_file_contract(rel: &str, text: &str) -> String {
    let ext = Path::new(rel)
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let lines = text.lines().filter(|l| !l.trim().is_empty()).count();
    let summary = match ext.as_str() {
        "html" | "htm" => {
            let (ids, refs) = collect_html_ids_and_refs(text);
            let mut parts = Vec::new();
            if !ids.is_empty() {
                parts.push(format!("ids=[{}]", ids.into_iter().take(10).collect::<Vec<_>>().join(",")));
            }
            if !refs.is_empty() {
                parts.push(format!("refs=[{}]", refs.join(",")));
            }
            if parts.is_empty() {
                format!("html lines={lines}")
            } else {
                parts.join(" ")
            }
        }
        "js" | "mjs" | "ts" | "jsx" | "tsx" => {
            let dom = collect_js_dom_queries(text);
            let mut defs = Vec::new();
            extract_ident_after_prefix(
                text,
                &[
                    "export function ",
                    "export async function ",
                    "export class ",
                    "function ",
                    "async function ",
                    "class ",
                ],
                &mut defs,
                10,
            );
            let mut parts = Vec::new();
            if !dom.is_empty() {
                parts.push(format!("dom=[{}]", dom.into_iter().take(10).collect::<Vec<_>>().join(",")));
            }
            if !defs.is_empty() {
                parts.push(format!("defs=[{}]", defs.join(",")));
            }
            if parts.is_empty() {
                format!("js lines={lines}")
            } else {
                parts.join(" ")
            }
        }
        "rs" => {
            let mut defs = Vec::new();
            extract_ident_after_prefix(
                text,
                &["pub fn ", "pub async fn ", "pub struct ", "pub enum ", "pub trait ", "fn "],
                &mut defs,
                10,
            );
            if defs.is_empty() {
                format!("rs lines={lines}")
            } else {
                format!("rust=[{}]", defs.join(","))
            }
        }
        "py" => {
            let mut defs = Vec::new();
            extract_ident_after_prefix(text, &["def ", "async def ", "class "], &mut defs, 10);
            if defs.is_empty() {
                format!("py lines={lines}")
            } else {
                format!("py=[{}]", defs.join(","))
            }
        }
        _ => format!("lines={lines}"),
    };
    shorten(&summary, 160)
}

/// Scans text for high-confidence credential or private key patterns.
pub fn scan_text_for_secrets(text: &str) -> Vec<&'static str> {
    let mut findings = Vec::new();
    let bytes = text.as_bytes();
    let is_token_char = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
    let is_word_boundary = |idx: usize| idx == 0 || !is_token_char(bytes[idx - 1]);

    let has_prefixed_token = |prefix: &str, min_tail: usize, allow_dash: bool| -> bool {
        let mut offset = 0;
        while let Some(pos) = text[offset..].find(prefix) {
            let start = offset + pos;
            if is_word_boundary(start) {
                let tail = &bytes[start + prefix.len()..];
                let count = tail
                    .iter()
                    .take_while(|&&b| b.is_ascii_alphanumeric() || (allow_dash && (b == b'_' || b == b'-')))
                    .count();
                if count >= min_tail {
                    let preview = String::from_utf8_lossy(&tail[..count]).to_ascii_lowercase();
                    if !preview.contains("example_placeholder") && !preview.chars().all(|c| c == 'x') {
                        return true;
                    }
                }
            }
            offset = start + prefix.len();
        }
        false
    };

    if has_prefixed_token("AKIA", 16, false) {
        findings.push("AWS access key (AKIA...)");
    }
    if has_prefixed_token("ghp_", 16, false)
        || has_prefixed_token("gho_", 16, false)
        || has_prefixed_token("github_pat_", 16, true)
    {
        findings.push("GitHub token");
    }
    if has_prefixed_token("hf_", 20, false) {
        findings.push("HuggingFace token (hf_...)");
    }
    if has_prefixed_token("sk-", 20, true) {
        findings.push("API secret key (sk-...)");
    }
    if text.contains("-----BEGIN ") && text.contains("PRIVATE KEY-----") {
        findings.push("PEM private key");
    }
    findings
}

/// Detects unresolved Git merge conflict markers.
pub fn has_conflict_markers(text: &str) -> bool {
    let mut saw_ours = false;
    for line in text.lines() {
        if line.starts_with("<<<<<<< ") || line.starts_with(">>>>>>> ") {
            return true;
        }
        if line.trim_end() == "=======" {
            saw_ours = true;
        } else if saw_ours && line.starts_with("||||||| ") {
            return true;
        }
    }
    false
}

/// Checks modified workspace files for secrets, merge conflict markers, and HTML/JS DOM mismatches.
pub fn check_modified_contracts(root: &Path, modified_files: &[String]) -> (Vec<String>, Vec<String>) {
    let mut blockers = Vec::new();
    let mut warnings = Vec::new();
    let mut html_ids = Vec::new();
    let mut has_html = false;
    let mut js_queries: Vec<(String, Vec<String>)> = Vec::new();

    // Collect HTML files both from modified_files and top-level/subfiles (depth <= 2) if modified includes JS.
    let mut html_candidates: Vec<String> = modified_files
        .iter()
        .filter(|f| {
            let l = f.to_ascii_lowercase();
            l.ends_with(".html") || l.ends_with(".htm")
        })
        .cloned()
        .collect();
    if html_candidates.is_empty()
        && let Ok(rd) = fs::read_dir(root)
    {
        for ent in rd.flatten() {
            if let Some(name) = ent.file_name().to_str() {
                let l = name.to_ascii_lowercase();
                if l.ends_with(".html") || l.ends_with(".htm") {
                    html_candidates.push(name.to_string());
                }
            }
        }
    }

    for rel in &html_candidates {
        if !safe_rel_path(rel) {
            continue;
        }
        let path = root.join(rel);
        if let Ok(meta) = fs::metadata(&path)
            && meta.is_file()
            && meta.len() <= 512 * 1024
            && let Ok(text) = fs::read_to_string(&path)
        {
            has_html = true;
            let (ids, _) = collect_html_ids_and_refs(&text);
            for id in ids {
                push_unique(&mut html_ids, &id, 128);
            }
        }
    }

    for rel in modified_files {
        if !safe_rel_path(rel) {
            continue;
        }
        let path = root.join(rel);
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if !meta.is_file() || meta.len() > 512 * 1024 {
            continue;
        }
        let Ok(text) = fs::read_to_string(&path) else {
            continue;
        };
        if has_conflict_markers(&text) {
            blockers.push(format!("merge conflict marker found in `{rel}`"));
        }
        for secret_kind in scan_text_for_secrets(&text) {
            blockers.push(format!("potential secret ({secret_kind}) found in `{rel}`"));
        }
        let lower = rel.to_ascii_lowercase();
        if lower.ends_with(".js") || lower.ends_with(".mjs") || lower.ends_with(".ts") {
            let (dyn_ids, _) = collect_html_ids_and_refs(&text);
            for id in dyn_ids {
                push_unique(&mut html_ids, &id, 128);
            }
            let queries = collect_js_dom_queries(&text);
            if !queries.is_empty() {
                js_queries.push((rel.clone(), queries));
            }
        }
    }

    if has_html && !html_ids.is_empty() {
        for (rel, queries) in js_queries {
            for q in queries {
                if !html_ids.iter().any(|id| id == &q) {
                    blockers.push(format!(
                        "DOM mismatch in `{rel}`: queries `#{q}` not found in HTML `id=` attributes (defined: [{}])",
                        html_ids.iter().take(10).cloned().collect::<Vec<_>>().join(", ")
                    ));
                }
            }
        }
    } else if !js_queries.is_empty() && !has_html {
        warnings.push("JS references DOM IDs but no `.html` file was checked in root/modified files".to_string());
    }

    (blockers, warnings)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "strata-mem-test-{tag}-{}-{}",
            std::process::id(),
            now_unix()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn tokenize_code_splits_camel_case_acronyms_and_paths() {
        assert_eq!(
            tokenize_code("src/agent/BusMakespanRouter::HTTPServer_v2"),
            vec!["src", "agent", "bus", "makespan", "router", "http", "server", "v2"]
        );
    }

    #[test]
    fn bm25_ranks_relevant_technical_entries_highest() {
        let root = temp_dir("bm25");
        let f1 = root.join("src_bus.rs");
        fs::write(&f1, b"fn pick_cpu_experts() {}").unwrap();

        let mut pm = ProjectMemory::new(root.clone());
        pm.upsert(
            &root,
            "readme_note",
            "docs",
            "Repository uses markdown files and standard formatting conventions.",
            &[],
        );
        pm.upsert(
            &root,
            "bus_router_bug",
            "architecture",
            "BusMakespanRouter pick_cpu_experts keeps missed expert IDs sorted ascending.",
            &["src_bus.rs".to_string()],
        );

        let mut store = MemoryStore::new(root.clone(), "Fix sorting in bus router".into(), pm);
        store.push_episodic(
            EpisodicKind::FailedAttempt,
            "Unordered missed slice inverted hi - lo range in prefill".into(),
            vec!["src_bus.rs".into()],
            vec![4],
            2,
        );

        let hits = store.search(&root, "pick_cpu_experts BusMakespanRouter", 3);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].title, "bus_router_bug");
        assert!(!hits[0].stale);

        let ctx = store.auto_context(&root, "BusMakespanRouter", 800);
        assert!(ctx.contains("avoid-repeat"));
        assert!(ctx.contains("bus_router_bug"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn stale_detection_flags_modified_files_immediately() {
        let root = temp_dir("stale");
        let file = root.join("lib.rs");
        fs::write(&file, b"pub fn alpha() -> i32 { 1 }").unwrap();

        let mut pm = ProjectMemory::new(root.clone());
        pm.upsert(&root, "alpha_sig", "api", "alpha returns 1", &["lib.rs".into()]);
        assert!(pm.entries[0].check_freshness(&root));

        fs::write(&file, b"pub fn alpha() -> i32 { 2 }").unwrap();
        assert!(!pm.entries[0].check_freshness(&root));

        let store = MemoryStore::new(root.clone(), "Check alpha".into(), pm);
        let hits = store.search(&root, "alpha", 2);
        assert_eq!(hits.len(), 1);
        assert!(hits[0].stale);
        assert!(hits[0].text.contains("[stale: file changed]"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn project_memory_atomic_round_trip_and_bounds() {
        let root = temp_dir("roundtrip");
        let mem_path = root.join("state/project_memory.json");
        let mut pm = ProjectMemory::new(root.clone());
        for i in 0..(MAX_PROJECT_FACTS + 10) {
            pm.entries.push(ProjectFact {
                key: format!("k{i}"),
                category: "note".into(),
                text: format!("fact {i}"),
                files: vec![],
                updated_unix: i as u64,
            });
        }
        pm.upsert(&root, "newest", "note", "latest fact", &[]);
        assert_eq!(pm.entries.len(), MAX_PROJECT_FACTS);

        pm.save(&mem_path).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&mem_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        let reloaded = ProjectMemory::load(&mem_path, &root);
        assert_eq!(reloaded.entries.len(), MAX_PROJECT_FACTS);
        assert!(reloaded.entries.iter().any(|e| e.key == "newest"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn working_memory_contracts_detect_dom_drift_conflicts_and_secrets() {
        let root = temp_dir("contracts");
        let html = r#"<html><body><canvas id="game-canvas"></canvas><span id="score"></span><script src="game.js"></script></body></html>"#;
        let bad_js = r#"const c = document.getElementById("game"); function loop() {}"#;
        fs::write(root.join("index.html"), html).unwrap();
        fs::write(root.join("game.js"), bad_js).unwrap();

        let mut wm = WorkingMemory {
            goal: "Build racer".into(),
            last_checkpoint_sha: Some("abcdef1234567890".into()),
            ..Default::default()
        };
        wm.note_modified("index.html");
        wm.note_contract("index.html", &extract_file_contract("index.html", html));
        wm.note_modified("game.js");
        wm.note_contract("game.js", &extract_file_contract("game.js", bad_js));

        let rendered = wm.render(1200);
        assert!(rendered.contains("Checkpoint: abcdef123456"));
        assert!(rendered.contains("game-canvas"));
        assert!(rendered.contains("dom=[game]"));

        let (blockers, _warnings) =
            check_modified_contracts(&root, &["index.html".into(), "game.js".into()]);
        assert!(blockers.iter().any(|b| b.contains("DOM mismatch") && b.contains("game")));

        // Fix DOM id and verify clean pass, then inject secret & conflict marker.
        fs::write(
            root.join("game.js"),
            r#"const c = document.getElementById("game-canvas");"#,
        )
        .unwrap();
        let (blockers_ok, _) =
            check_modified_contracts(&root, &["index.html".into(), "game.js".into()]);
        assert!(blockers_ok.is_empty(), "unexpected blockers: {blockers_ok:?}");

        let synthetic_tok = ["ghp_", "0123456789abcdef012345"].concat();
        fs::write(
            root.join("game.js"),
            format!("<<<<<<< HEAD\nconst tok = \"{synthetic_tok}\";\n"),
        )
        .unwrap();
        let (blockers_bad, _) = check_modified_contracts(&root, &["game.js".into()]);
        assert!(blockers_bad.iter().any(|b| b.contains("merge conflict")));
        assert!(blockers_bad.iter().any(|b| b.contains("GitHub token")));

        let _ = fs::remove_dir_all(&root);
    }
}
