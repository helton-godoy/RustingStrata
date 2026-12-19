//! Pure-Rust repository map: enumerates source files, extracts top-level symbol declarations
//! across Rust, Python, JS/TS, Go, C/C++/CUDA, and Bash, and ranks them by cross-file references.

use super::memory::tokenize_code;
use super::shorten;
use anyhow::Result;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};

const MAX_FILES_SCAN: usize = 2_000;
const MAX_SCAN_BYTES: usize = 16 << 20;
const MAX_FILE_BYTES: u64 = 512 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
struct SymbolDecl {
    line: usize,
    name: String,
    signature: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lang {
    Rust,
    Python,
    JsTs,
    Go,
    CFamily,
    Shell,
}

fn detect_lang(rel: &str) -> Option<Lang> {
    let ext = Path::new(rel).extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "rs" => Some(Lang::Rust),
        "py" | "pyi" => Some(Lang::Python),
        "js" | "jsx" | "mjs" | "cjs" | "ts" | "tsx" | "mts" => Some(Lang::JsTs),
        "go" => Some(Lang::Go),
        "c" | "h" | "cc" | "cpp" | "cxx" | "hpp" | "hh" | "cu" | "cuh" => Some(Lang::CFamily),
        "sh" | "bash" => Some(Lang::Shell),
        _ => None,
    }
}

fn skip_rel_component(c: &str) -> bool {
    matches!(
        c,
        ".git" | "target" | "node_modules" | ".venv" | "venv" | "dist" | "build" | "__pycache__" | ".next"
    )
}

fn enumerate_files(root: &Path, sub_path: Option<&str>) -> Vec<String> {
    let scope = sub_path.filter(|s| !s.trim().is_empty() && *s != ".").unwrap_or(".");
    if Path::new(scope).is_absolute()
        || Path::new(scope).components().any(|c| matches!(c, Component::ParentDir))
    {
        return Vec::new();
    }

    // Prefer git ls-files with safe flags (honors .gitignore automatically).
    let git_out = Command::new("/usr/bin/git")
        .args(["-C", &root.to_string_lossy(), "-c", "core.hooksPath=/dev/null", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", scope])
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_TERMINAL_PROMPT", "0")
        .stdin(Stdio::null())
        .output();

    let mut rels = Vec::new();
    if let Ok(out) = git_out && out.status.success() {
        for raw in out.stdout.split(|&b| b == 0) {
            if raw.is_empty() {
                continue;
            }
            if let Ok(s) = std::str::from_utf8(raw)
                && !s.split('/').any(skip_rel_component)
                && detect_lang(s).is_some()
            {
                rels.push(s.to_string());
                if rels.len() >= MAX_FILES_SCAN {
                    break;
                }
            }
        }
        rels.sort_unstable();
        rels.dedup();
        return rels;
    }

    // Fallback directory walk when outside a Git checkout.
    let start_dir = if scope == "." { root.to_path_buf() } else { root.join(scope) };
    let mut stack = vec![start_dir];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for entry in rd.flatten() {
            let p = entry.path();
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if skip_rel_component(&name_str) || name_str.starts_with('.') {
                continue;
            }
            let Ok(ft) = entry.file_type() else { continue };
            if ft.is_dir() {
                stack.push(p);
            } else if ft.is_file()
                && let Ok(rel) = p.strip_prefix(root)
            {
                let rel_str = rel.to_string_lossy().into_owned();
                if detect_lang(&rel_str).is_some() {
                    rels.push(rel_str);
                    if rels.len() >= MAX_FILES_SCAN {
                        rels.sort_unstable();
                        return rels;
                    }
                }
            }
        }
    }
    rels.sort_unstable();
    rels
}

fn take_ident(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    let end = bytes
        .iter()
        .position(|&b| !(b.is_ascii_alphanumeric() || b == b'_'))
        .unwrap_or(bytes.len());
    (end > 0).then_some(&s[..end])
}

fn clean_sig(line: &str) -> String {
    let s = line.trim();
    let cut = s.find(" {").or_else(|| s.find(" {")).or_else(|| s.ends_with('{').then(|| s.len() - 1));
    let base = match cut {
        Some(idx) => s[..idx].trim_end(),
        None => s.trim_end_matches(';').trim_end(),
    };
    shorten(base, 110)
}

fn extract_symbols(lang: Lang, text: &str) -> Vec<SymbolDecl> {
    let mut out = Vec::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim_start();
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with('#')
            || trimmed.starts_with("/*")
            || trimmed.starts_with('*')
        {
            continue;
        }
        let indent = raw_line.len() - trimmed.len();
        let name_opt = match lang {
            Lang::Rust => extract_rust(trimmed, indent),
            Lang::Python => extract_python(trimmed, indent),
            Lang::JsTs => extract_jsts(trimmed),
            Lang::Go => extract_go(trimmed),
            Lang::CFamily => extract_cfamily(trimmed, indent),
            Lang::Shell => extract_shell(trimmed),
        };
        if let Some(name) = name_opt
            && name.len() >= 2
            && !matches!(name, "if" | "for" | "while" | "match" | "switch" | "return" | "else")
        {
            out.push(SymbolDecl {
                line: line_no,
                name: name.to_string(),
                signature: clean_sig(raw_line),
            });
        }
    }
    out
}

fn extract_rust(trimmed: &str, indent: usize) -> Option<&str> {
    if indent > 8 {
        return None;
    }
    let mut s = trimmed;
    for vis in ["pub(crate) ", "pub(super) ", "pub "] {
        if let Some(rest) = s.strip_prefix(vis) {
            s = rest.trim_start();
            break;
        }
    }
    for qual in ["async ", "unsafe ", "const ", "extern \"C\" "] {
        if let Some(rest) = s.strip_prefix(qual) {
            s = rest.trim_start();
        }
    }
    for kw in ["fn ", "struct ", "enum ", "trait ", "mod ", "type "] {
        if let Some(rest) = s.strip_prefix(kw) {
            return take_ident(rest.trim_start());
        }
    }
    if let Some(rest) = s.strip_prefix("impl ") {
        let mut r = rest.trim_start();
        if r.starts_with('<') {
            if let Some(close) = r.find('>') {
                r = r[close + 1..].trim_start();
            }
        }
        return r.split_whitespace().next().and_then(|tok| take_ident(tok.trim_start_matches('&')));
    }
    None
}

fn extract_python(trimmed: &str, indent: usize) -> Option<&str> {
    if indent > 4 {
        return None;
    }
    let s = trimmed.strip_prefix("async ").unwrap_or(trimmed).trim_start();
    if let Some(rest) = s.strip_prefix("def ") {
        return take_ident(rest.trim_start());
    }
    if let Some(rest) = s.strip_prefix("class ") {
        return take_ident(rest.trim_start());
    }
    None
}

fn extract_jsts(trimmed: &str) -> Option<&str> {
    let mut s = trimmed;
    for prefix in ["export default ", "export ", "declare ", "async "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim_start();
        }
    }
    for kw in ["function ", "class ", "interface ", "type ", "enum "] {
        if let Some(rest) = s.strip_prefix(kw) {
            return take_ident(rest.trim_start());
        }
    }
    if let Some(rest) = s.strip_prefix("const ") {
        if rest.contains("=>") || rest.contains("function(") {
            return take_ident(rest.trim_start());
        }
    }
    None
}

fn extract_go(trimmed: &str) -> Option<&str> {
    if let Some(rest) = trimmed.strip_prefix("func ") {
        let mut r = rest.trim_start();
        if r.starts_with('(') {
            if let Some(close) = r.find(')') {
                r = r[close + 1..].trim_start();
            }
        }
        return take_ident(r);
    }
    if let Some(rest) = trimmed.strip_prefix("type ") {
        return take_ident(rest.trim_start());
    }
    None
}

fn extract_cfamily(trimmed: &str, indent: usize) -> Option<&str> {
    if indent > 0 {
        return None;
    }
    for kw in ["struct ", "class ", "enum "] {
        if let Some(rest) = trimmed.strip_prefix(kw) && trimmed.contains('{') {
            return take_ident(rest.trim_start());
        }
    }
    if (trimmed.contains('(') && !trimmed.ends_with(';')) || trimmed.contains("__global__ void ") {
        let before_paren = trimmed.split('(').next()?.trim_end();
        let last = before_paren.split_whitespace().last()?;
        return take_ident(last.trim_start_matches('*'));
    }
    None
}

fn extract_shell(trimmed: &str) -> Option<&str> {
    if let Some(rest) = trimmed.strip_prefix("function ") {
        return take_ident(rest.trim_start());
    }
    if let Some(head) = trimmed.split("()").next()
        && trimmed.contains("()")
        && !head.contains(' ')
    {
        return take_ident(head.trim());
    }
    None
}

fn collect_word_set(text: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    for seg in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        if seg.len() >= 2 {
            set.insert(seg.to_string());
        }
    }
    set
}

/// Generates a compact, importance-ranked symbol map bounded strictly to `max_chars`.
pub fn generate_repo_map(
    root: &Path,
    sub_path: Option<&str>,
    query: Option<&str>,
    focus_files: &[String],
    max_chars: usize,
) -> Result<String> {
    let budget = max_chars.clamp(400, 12_000);
    let rels = enumerate_files(root, sub_path);
    if rels.is_empty() {
        return Ok("RepoMap: (no matching source files found)".into());
    }

    struct FileInfo {
        rel: String,
        decls: Vec<SymbolDecl>,
        words: HashSet<String>,
    }

    let mut files = Vec::new();
    let mut total_bytes = 0usize;
    let mut global_file_freq: HashMap<String, usize> = HashMap::new();

    for rel in &rels {
        let full = PathBuf::from(root).join(rel);
        let Ok(meta) = fs::symlink_metadata(&full) else { continue };
        if !meta.is_file() || meta.len() > MAX_FILE_BYTES {
            continue;
        }
        if total_bytes + meta.len() as usize > MAX_SCAN_BYTES {
            break;
        }
        let Ok(text) = fs::read_to_string(&full) else { continue };
        total_bytes += text.len();
        let Some(lang) = detect_lang(rel) else { continue };
        let decls = extract_symbols(lang, &text);
        if decls.is_empty() {
            continue;
        }
        let words = collect_word_set(&text);
        for w in &words {
            *global_file_freq.entry(w.clone()).or_insert(0) += 1;
        }
        files.push(FileInfo {
            rel: rel.clone(),
            decls,
            words,
        });
    }

    if files.is_empty() {
        return Ok(format!("RepoMap: scanned {} source files, no top-level symbols extracted", rels.len()));
    }

    let q_terms: HashSet<String> = query
        .map(tokenize_code)
        .unwrap_or_default()
        .into_iter()
        .collect();
    let focus_set: HashSet<&str> = focus_files.iter().map(String::as_str).collect();

    struct RankedFile {
        rel: String,
        score: f64,
        ranked_decls: Vec<(f64, SymbolDecl)>,
    }

    let mut ranked: Vec<RankedFile> = files
        .into_iter()
        .map(|f| {
            let mut file_score = if focus_set.contains(f.rel.as_str()) { 25.0 } else { 0.0 };
            if !q_terms.is_empty() {
                let path_tokens = tokenize_code(&f.rel);
                for t in &path_tokens {
                    if q_terms.contains(t) {
                        file_score += 8.0;
                    }
                }
                for w in &f.words {
                    for sub in tokenize_code(w) {
                        if q_terms.contains(&sub) {
                            file_score += 1.5;
                        }
                    }
                }
            }
            let mut ranked_decls: Vec<(f64, SymbolDecl)> = f
                .decls
                .into_iter()
                .map(|d| {
                    let cross_refs = global_file_freq.get(&d.name).copied().unwrap_or(1).saturating_sub(1);
                    let mut sym_score = (cross_refs as f64) * 3.0 + 0.5;
                    if !q_terms.is_empty() {
                        for sub in tokenize_code(&d.name) {
                            if q_terms.contains(&sub) {
                                sym_score += 10.0;
                            }
                        }
                    }
                    file_score += sym_score * 0.25;
                    (sym_score, d)
                })
                .collect();
            ranked_decls.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.line.cmp(&b.1.line)));
            RankedFile {
                rel: f.rel,
                score: file_score,
                ranked_decls,
            }
        })
        .collect();

    ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.rel.cmp(&b.rel)));

    let mut out = format!("RepoMap ({} indexed files):", ranked.len());
    for rf in ranked {
        let mut section = format!("\n{}:", rf.rel);
        let mut shown = 0usize;
        for (_, d) in &rf.ranked_decls {
            if shown >= 12 {
                section.push_str(&format!("\n  ... (+{} more symbols)", rf.ranked_decls.len() - shown));
                break;
            }
            section.push_str(&format!("\n  L{}: {}", d.line, d.signature));
            shown += 1;
        }
        if out.len() + section.len() > budget {
            if out.len() + 60 < budget {
                out.push_str("\n[RepoMap truncated to fit budget]");
            }
            break;
        }
        out.push_str(&section);
    }
    Ok(shorten(&out, budget))
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::now_unix;

    #[test]
    fn extracts_symbols_across_rust_python_and_ts_and_ranks_cross_refs() {
        let root = std::env::temp_dir().join(format!(
            "strata-repomap-test-{}-{}",
            std::process::id(),
            now_unix()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("src")).unwrap();

        fs::write(
            root.join("src/core.rs"),
            "pub fn hot_router(x: i32) -> i32 { x }\npub fn unused_leaf() {}\npub struct EngineState { pub id: u64 }\n",
        )
        .unwrap();
        fs::write(
            root.join("src/caller.rs"),
            "use crate::core::{hot_router, EngineState};\npub fn dispatch() { let _ = hot_router(1); let _: Option<EngineState> = None; }\n",
        )
        .unwrap();
        fs::write(
            root.join("helper.py"),
            "class PyWorker:\n    pass\nasync def run_job():\n    return hot_router()\n",
        )
        .unwrap();
        fs::write(
            root.join("web.ts"),
            "export interface RouteCfg { port: number }\nexport function bootServer() { return 1; }\n",
        )
        .unwrap();

        let map = generate_repo_map(&root, None, None, &[], 4000).unwrap();
        assert!(map.contains("src/core.rs:"));
        assert!(map.contains("L1: pub fn hot_router(x: i32) -> i32"));
        assert!(map.contains("helper.py:"));
        assert!(map.contains("L1: class PyWorker:"));
        assert!(map.contains("L3: async def run_job():"));
        assert!(map.contains("web.ts:"));
        assert!(map.contains("L2: export function bootServer()"));

        // hot_router (referenced in core, caller, helper.py) must rank ahead of unused_leaf inside core.rs.
        let pos_hot = map.find("hot_router").unwrap();
        let pos_leaf = map.find("unused_leaf").unwrap();
        assert!(pos_hot < pos_leaf);

        let tight = generate_repo_map(&root, None, Some("bootServer"), &[], 420).unwrap();
        assert!(tight.len() <= 420);
        assert!(tight.contains("bootServer"));

        let _ = fs::remove_dir_all(&root);
    }
}
