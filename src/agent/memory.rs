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

fn safe_rel_path(rel: &str) -> bool {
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
}

impl WorkingMemory {
    pub fn note_modified(&mut self, rel: &str) {
        if !rel.is_empty() && !self.modified_files.iter().any(|f| f == rel) {
            self.modified_files.push(rel.to_string());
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
        if !self.modified_files.is_empty() {
            let files: Vec<&str> = self.modified_files.iter().rev().take(12).map(String::as_str).collect();
            s.push_str(&format!("\nModified: {}", files.join(", ")));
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
    if !working.modified_files.is_empty() {
        doc.push_str("## Arquivos modificados\n");
        for f in &working.modified_files {
            doc.push_str(&format!("- `{f}`\n"));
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
    Ok(())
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
}
