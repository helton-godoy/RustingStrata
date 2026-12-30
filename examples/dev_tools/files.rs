//! Ferramentas de contexto de projeto, leitura inteligente, busca e edição cirúrgica
//! projetadas para reduzir carga cognitiva e desperdício de tokens em modelos pequenos (2B+).

use crate::dev_tools::context::{
    check_delimiters, compact_output, format_numbered, format_snippet,
};
use crate::dev_tools::ecosystems::{detect_adapter, detect_all_summaries};
use crate::dev_tools::history::HistoryManager;
use crate::dev_tools::runner::run_command_spec;
use crate::dev_tools::security::{DevPolicy, PathGuard, ResourceLimits, is_ignored_dir, is_sensitive_rel};
use crate::dev_tools::symbols::{extract_symbols, find_symbol, format_outline};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

/// `project_map`: visão instantânea do projeto (ecossistema, árvore filtrada, linhas, símbolos).
pub fn tool_project_map(
    guard: &PathGuard,
    limits: &ResourceLimits,
    history: &HistoryManager,
    subpath: Option<&str>,
    max_depth: usize,
    include_symbols: bool,
) -> Result<String> {
    let base = guard.resolve(subpath.unwrap_or("."), true)?;
    anyhow::ensure!(base.is_dir(), "caminho não é um diretório: {}", guard.rel_display(&base));

    let ecos = detect_all_summaries(guard.root());
    let mut out = String::new();
    out.push_str(&format!("WORKSPACE: {}\n", guard.rel_display(&base)));
    out.push_str("STACK: ");
    out.push_str(
        &ecos
            .iter()
            .map(|(_, s)| s.as_str())
            .collect::<Vec<_>>()
            .join(" | "),
    );
    out.push('\n');

    let changed = history.recent_changed_files();
    if !changed.is_empty() {
        out.push_str(&format!(
            "MODIFICADOS: {}\n",
            changed.iter().take(8).cloned().collect::<Vec<_>>().join(", ")
        ));
    }

    let mut files = Vec::new();
    collect_files(guard.root(), &base, 0, max_depth.clamp(1, 6), 200, &mut files);
    files.sort();

    out.push_str(&format!("ARQUIVOS ({}):\n", files.len()));
    let show_syms = include_symbols && files.len() <= 60;
    for path in &files {
        let rel = guard.rel_display(path);
        let meta = std::fs::metadata(path).ok();
        let bytes = meta.map(|m| m.len()).unwrap_or(0);
        if bytes <= 256 * 1024 {
            if let Ok(raw) = std::fs::read(path) {
                if !looks_binary(&raw) {
                    let text = String::from_utf8_lossy(&raw);
                    let n_lines = text.lines().count();
                    if show_syms {
                        let syms = extract_symbols(path, &text);
                        if !syms.is_empty() {
                            let names: Vec<String> = syms
                                .iter()
                                .take(8)
                                .map(|s| format!("{}@L{}", s.name, s.start_line))
                                .collect();
                            let more = if syms.len() > 8 {
                                format!(", +{}", syms.len() - 8)
                            } else {
                                String::new()
                            };
                            out.push_str(&format!(
                                "  {rel} ({n_lines}L) [{}{}]\n",
                                names.join(", "),
                                more
                            ));
                            continue;
                        }
                    }
                    out.push_str(&format!("  {rel} ({n_lines}L)\n"));
                    continue;
                }
            }
        }
        out.push_str(&format!("  {rel} ({bytes} B, binário/grande)\n"));
    }

    if files.is_empty() {
        out.push_str("  (diretório vazio — use `scaffold` para criar um projeto inicial)\n");
    }

    Ok(compact_output(&out, limits.max_output_bytes))
}

/// `code_read`: leitura cirúrgica com números de linha, busca direta por `symbol`
/// ou resumo estrutural (outline + topo) quando o arquivo é grande.
pub fn tool_code_read(
    guard: &PathGuard,
    limits: &ResourceLimits,
    path_str: &str,
    start_line: Option<usize>,
    end_line: Option<usize>,
    symbol: Option<&str>,
) -> Result<String> {
    let path = guard.resolve(path_str, true)?;
    anyhow::ensure!(path.is_file(), "não é um arquivo: {}", guard.rel_display(&path));
    let raw = read_text_file(&path, limits.max_file_bytes)?;
    let rel = guard.rel_display(&path);
    let total = raw.lines().count();

    if let Some(sym_query) = symbol.filter(|s| !s.trim().is_empty()) {
        let syms = extract_symbols(&path, &raw);
        if let Some(found) = find_symbol(&syms, sym_query) {
            let s = found.start_line.saturating_sub(1).max(1);
            let e = (found.end_line + 1).min(total).min(s + 150);
            let body = format_numbered(&raw, s, e);
            return Ok(compact_output(
                &format!(
                    "FILE: {rel} ({total}L) | SYMBOL: {} {} (L{}-L{})\n{}",
                    found.kind, found.name, found.start_line, found.end_line, body
                ),
                limits.max_output_bytes,
            ));
        }
        let outline = format_outline(&syms, 40);
        bail!(
            "símbolo {sym_query:?} não encontrado em {rel} ({total}L).\nSímbolos disponíveis:\n{outline}"
        );
    }

    if start_line.is_some() || end_line.is_some() {
        let s = start_line.unwrap_or(1).max(1);
        let e = end_line.unwrap_or(s + 119).min(s + 159).min(total.max(1));
        let body = format_numbered(&raw, s, e);
        return Ok(compact_output(
            &format!("FILE: {rel} (linhas {s}-{e} de {total})\n{body}"),
            limits.max_output_bytes,
        ));
    }

    // Sem faixa nem símbolo: arquivo pequeno vai inteiro; grande entrega outline + topo para economizar contexto.
    if total <= 120 && raw.len() <= limits.max_output_bytes {
        return Ok(format!(
            "FILE: {rel} ({total}L)\n{}",
            format_numbered(&raw, 1, total)
        ));
    }

    let syms = extract_symbols(&path, &raw);
    let mut out = format!(
        "FILE: {rel} ({total}L — modo resumo para economizar contexto; use `symbol` ou `start_line`/`end_line` para ler trechos)\n"
    );
    if !syms.is_empty() {
        out.push_str("OUTLINE:\n");
        out.push_str(&format_outline(&syms, 40));
    }
    out.push_str("INÍCIO (L1-L40):\n");
    out.push_str(&format_numbered(&raw, 1, 40.min(total)));
    Ok(compact_output(&out, limits.max_output_bytes))
}

/// `code_search`: busca rápida em Rust puro (literal ou curingas `*`/`?` + alternância `|`),
/// ignorando diretórios pesados e arquivos binários/sensíveis.
pub fn tool_code_search(
    guard: &PathGuard,
    limits: &ResourceLimits,
    query: &str,
    subpath: Option<&str>,
    file_ext: Option<&str>,
    case_sensitive: bool,
    max_matches: usize,
) -> Result<String> {
    let q = query.trim();
    anyhow::ensure!(!q.is_empty(), "parâmetro `query` não pode ser vazio");
    let base = guard.resolve(subpath.unwrap_or("."), true)?;
    let ext_filter = file_ext
        .map(|s| s.trim().trim_start_matches('.').to_ascii_lowercase())
        .filter(|s| !s.is_empty());

    let mut files = Vec::new();
    if base.is_file() {
        files.push(base);
    } else {
        collect_files(guard.root(), &base, 0, 8, 800, &mut files);
        files.sort();
    }

    let cap = max_matches.clamp(1, 80);
    let patterns: Vec<String> = q
        .split('|')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| if case_sensitive { s.to_string() } else { s.to_ascii_lowercase() })
        .collect();
    if patterns.is_empty() {
        bail!("query inválida");
    }

    let mut total_hits = 0usize;
    let mut out = String::new();
    let mut files_with_hits = 0usize;

    for path in files {
        if let Some(want_ext) = &ext_filter {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            if &ext != want_ext {
                continue;
            }
        }
        let Ok(raw) = std::fs::read(&path) else {
            continue;
        };
        if raw.len() > limits.max_file_bytes || looks_binary(&raw) {
            continue;
        }
        let text = String::from_utf8_lossy(&raw);
        let mut file_hits = Vec::new();
        for (idx, line) in text.lines().enumerate() {
            let hay = if case_sensitive {
                std::borrow::Cow::Borrowed(line)
            } else {
                std::borrow::Cow::Owned(line.to_ascii_lowercase())
            };
            let matched = patterns.iter().any(|p| match_pattern(&hay, p));
            if matched {
                let snippet = line.trim();
                let short = if snippet.len() > 140 {
                    format!("{}…", &snippet[..snippet.floor_char_boundary(140)])
                } else {
                    snippet.to_string()
                };
                file_hits.push((idx + 1, short));
                total_hits += 1;
                if total_hits >= cap {
                    break;
                }
            }
        }
        if !file_hits.is_empty() {
            files_with_hits += 1;
            let rel = guard.rel_display(&path);
            out.push_str(&format!("{rel}:\n"));
            for (ln, txt) in file_hits {
                out.push_str(&format!("  L{ln}: {txt}\n"));
            }
        }
        if total_hits >= cap {
            break;
        }
    }

    if total_hits == 0 {
        return Ok(format!("SEARCH {q:?}: 0 ocorrências."));
    }
    let header = format!(
        "SEARCH {q:?}: {total_hits} ocorrência(s) em {files_with_hits} arquivo(s){}\n",
        if total_hits >= cap { " (limite atingido; refine com `path` ou `ext`)" } else { "" }
    );
    Ok(compact_output(&format!("{header}{out}"), limits.max_output_bytes))
}

/// `code_write`: cria ou sobrescreve arquivo com snapshot automático, validação de delimitadores
/// e verificação rápida opcional de sintaxe.
pub fn tool_code_write(
    guard: &PathGuard,
    limits: &ResourceLimits,
    history: &HistoryManager,
    policy: DevPolicy,
    path_str: &str,
    content: &str,
    verify: bool,
) -> Result<String> {
    anyhow::ensure!(policy.can_write(), "escrita bloqueada: ambiente está em política readonly");
    anyhow::ensure!(
        content.len() <= limits.max_file_bytes,
        "conteúdo excede limite de {} bytes",
        limits.max_file_bytes
    );
    let path = guard.resolve(path_str, false)?;
    let rel = guard.rel_display(&path);
    let snap_id = history.record_before_edit(guard, &format!("write {rel}"), std::slice::from_ref(&path))?;

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&path, content).with_context(|| format!("falha ao gravar {rel}"))?;

    let n_lines = content.lines().count();
    let mut out = format!("WRITE OK: {rel} ({n_lines}L, {} B, snapshot #{snap_id})\n", content.len());
    append_post_edit_checks(guard, limits, &path, content, verify, &mut out);
    Ok(compact_output(&out, limits.max_output_bytes))
}

/// Parâmetros de edição flexível (`code_edit`).
pub struct EditParams<'a> {
    pub path: &'a str,
    pub old_text: Option<&'a str>,
    pub new_text: &'a str,
    pub start_line: Option<usize>,
    pub end_line: Option<usize>,
    pub insert_after_line: Option<usize>,
    pub occurrence: Option<usize>,
    pub verify: bool,
}

/// `code_edit`: edição cirúrgica multi-modo com fallback tolerante à indentação,
/// snapshot automático, checagem de delimitadores e retorno de mini-diff numerado.
pub fn tool_code_edit(
    guard: &PathGuard,
    limits: &ResourceLimits,
    history: &HistoryManager,
    policy: DevPolicy,
    p: EditParams<'_>,
) -> Result<String> {
    anyhow::ensure!(policy.can_write(), "edição bloqueada: ambiente está em política readonly");
    let path = guard.resolve(p.path, true)?;
    anyhow::ensure!(path.is_file(), "arquivo não encontrado: {}", guard.rel_display(&path));
    let rel = guard.rel_display(&path);
    let original = read_text_file(&path, limits.max_file_bytes)?;
    let had_trailing_nl = original.ends_with('\n');

    let (updated, focus_start, focus_end, mode_note) = if let Some(after) = p.insert_after_line {
        let mut lines: Vec<String> = original.lines().map(String::from).collect();
        let insert_at = after.min(lines.len());
        let new_lines: Vec<String> = p.new_text.lines().map(String::from).collect();
        let n_new = new_lines.len().max(1);
        for (k, nl) in new_lines.into_iter().enumerate() {
            lines.insert(insert_at + k, nl);
        }
        let mut joined = lines.join("\n");
        if had_trailing_nl || !joined.is_empty() {
            joined.push('\n');
        }
        (joined, insert_at + 1, insert_at + n_new, "insert_after_line")
    } else if let Some(s_line) = p.start_line {
        let mut lines: Vec<String> = original.lines().map(String::from).collect();
        anyhow::ensure!(!lines.is_empty(), "arquivo {rel} está vazio; use `code_write`");
        let s = s_line.max(1).min(lines.len());
        let e = p.end_line.unwrap_or(s).max(s).min(lines.len());
        let replacement: Vec<String> = if p.new_text.is_empty() {
            Vec::new()
        } else {
            p.new_text.lines().map(String::from).collect()
        };
        let n_rep = replacement.len().max(1);
        lines.splice((s - 1)..e, replacement);
        let mut joined = lines.join("\n");
        if had_trailing_nl && !joined.is_empty() {
            joined.push('\n');
        }
        (joined, s, s + n_rep - 1, "line_range")
    } else if let Some(old_text) = p.old_text {
        anyhow::ensure!(!old_text.is_empty(), "`old_text` não pode ser vazio");
        apply_text_replace(&rel, &original, old_text, p.new_text, p.occurrence)?
    } else {
        bail!("forneça `old_text` + `new_text`, OU `start_line`/`end_line` + `new_text`, OU `insert_after_line` + `new_text`");
    };

    let snap_id = history.record_before_edit(guard, &format!("edit {rel}"), std::slice::from_ref(&path))?;
    std::fs::write(&path, &updated).with_context(|| format!("falha ao salvar edição em {rel}"))?;

    let total_lines = updated.lines().count();
    let ctx_s = focus_start.saturating_sub(3).max(1);
    let ctx_e = (focus_end + 3).min(total_lines.max(1));

    let mut out = format!(
        "EDIT OK: {rel} ({mode_note}, {total_lines}L, snapshot #{snap_id})\nTRECHO ATUALIZADO (L{ctx_s}-L{ctx_e}):\n{}",
        format_numbered(&updated, ctx_s, ctx_e)
    );
    append_post_edit_checks(guard, limits, &path, &updated, p.verify, &mut out);
    Ok(compact_output(&out, limits.max_output_bytes))
}

fn apply_text_replace(
    rel: &str,
    original: &str,
    old_text: &str,
    new_text: &str,
    occurrence: Option<usize>,
) -> Result<(String, usize, usize, &'static str)> {
    // 1) Match exato.
    let matches: Vec<usize> = original.match_indices(old_text).map(|(i, _)| i).collect();
    if !matches.is_empty() {
        let idx = if matches.len() == 1 {
            matches[0]
        } else if let Some(occ) = occurrence {
            anyhow::ensure!(
                occ >= 1 && occ <= matches.len(),
                "ocorrência {occ} fora do intervalo (1..={}) em {rel}",
                matches.len()
            );
            matches[occ - 1]
        } else {
            let locs: Vec<String> = matches
                .iter()
                .take(8)
                .map(|&pos| format!("L{}", line_of_offset(original, pos)))
                .collect();
            bail!(
                "`old_text` aparece {}x em {rel} ({}). Inclua mais 1-2 linhas de contexto ou informe `occurrence` (1..={}) ou use `start_line`/`end_line`.",
                matches.len(),
                locs.join(", "),
                matches.len()
            );
        };
        let mut updated = String::with_capacity(original.len() + new_text.len());
        updated.push_str(&original[..idx]);
        updated.push_str(new_text);
        updated.push_str(&original[idx + old_text.len()..]);
        let start_line = line_of_offset(&updated, idx);
        let end_line = start_line + new_text.lines().count().saturating_sub(1);
        return Ok((updated, start_line, end_line, "exact_replace"));
    }

    // 2) Fallback tolerante para modelos pequenos: ignora diferenças de indentação e espaços à direita.
    let orig_lines: Vec<&str> = original.lines().collect();
    let old_lines: Vec<&str> = old_text.lines().collect();
    if !old_lines.is_empty() && old_lines.len() <= orig_lines.len() {
        let trimmed_old: Vec<&str> = old_lines.iter().map(|l| l.trim()).collect();
        let mut flex_hits = Vec::new();
        for start in 0..=orig_lines.len() - old_lines.len() {
            let ok = (0..old_lines.len())
                .all(|k| orig_lines[start + k].trim() == trimmed_old[k]);
            if ok {
                flex_hits.push(start);
            }
        }
        if flex_hits.len() == 1 || (flex_hits.len() > 1 && occurrence.is_some()) {
            let start = if flex_hits.len() == 1 {
                flex_hits[0]
            } else {
                let occ = occurrence.unwrap();
                anyhow::ensure!(
                    occ >= 1 && occ <= flex_hits.len(),
                    "ocorrência {occ} fora do intervalo (1..={})",
                    flex_hits.len()
                );
                flex_hits[occ - 1]
            };
            // Re-indenta `new_text` preservando a indentação real da primeira linha não vazia do bloco alvo.
            let target_indent = leading_ws(orig_lines[start]);
            let old_indent = leading_ws(old_lines[0]);
            let reindented = reindent_block(new_text, old_indent, target_indent);

            let mut out_lines: Vec<String> = orig_lines.iter().map(|s| (*s).to_string()).collect();
            let rep_lines: Vec<String> = if reindented.is_empty() {
                Vec::new()
            } else {
                reindented.lines().map(String::from).collect()
            };
            let n_rep = rep_lines.len().max(1);
            out_lines.splice(start..(start + old_lines.len()), rep_lines);
            let mut updated = out_lines.join("\n");
            if original.ends_with('\n') && !updated.is_empty() {
                updated.push('\n');
            }
            return Ok((updated, start + 1, start + n_rep, "fuzzy_indent_replace"));
        }
    }

    // 3) Falha didática: encontra a linha mais parecida no arquivo e já devolve snippet ±3 linhas!
    let anchor = old_lines
        .iter()
        .map(|l| l.trim())
        .find(|l| l.len() >= 4)
        .unwrap_or(old_text.trim());
    let hint_snippet = if !anchor.is_empty() {
        orig_lines
            .iter()
            .enumerate()
            .find(|(_, l)| l.trim().contains(anchor) || anchor.contains(l.trim()) && l.trim().len() >= 4)
            .map(|(i, _)| {
                format!(
                    "\nRegião mais próxima encontrada em {rel} (L{}):\n{}",
                    i + 1,
                    format_snippet(original, i + 1, 3)
                )
            })
            .unwrap_or_default()
    } else {
        String::new()
    };
    bail!(
        "`old_text` não encontrado em {rel}. Use `code_read` ou `start_line`/`end_line` para editar com precisão.{hint_snippet}"
    )
}

fn append_post_edit_checks(
    guard: &PathGuard,
    limits: &ResourceLimits,
    path: &Path,
    content: &str,
    verify: bool,
    out: &mut String,
) {
    let delim_warns = check_delimiters(path, content);
    if !delim_warns.is_empty() {
        out.push_str("AVISO SINTÁTICO (delimitadores):\n");
        for w in delim_warns {
            out.push_str(&format!("  - {w}\n"));
        }
    }
    if !verify {
        return;
    }
    let adapter = detect_adapter(guard.root(), None);
    // Evita rodar `cargo check` inteiro automaticamente em `code_write`/`code_edit` se já há aviso óbvio
    // ou quando o modelo prefere editar múltiplos arquivos antes de chamar `check(action="check")`.
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    let is_fast_single_file = matches!(ext, "py" | "js" | "mjs" | "cjs" | "sh" | "bash" | "c" | "cpp");
    if !is_fast_single_file {
        return;
    }
    if let Some(spec) = adapter.quick_syntax_cmd(guard.root(), path) {
        if let Ok(res) = run_command_spec(guard.root(), &spec, limits, Some(10)) {
            if res.success {
                out.push_str(&format!("SYNTAX CHECK: OK ({})\n", spec.program));
            } else {
                let err = compact_output(&format!("{}\n{}", res.stdout, res.stderr), 800);
                out.push_str(&format!("SYNTAX CHECK FALHOU ({}):\n{err}\n", spec.program));
            }
        }
    }
}

fn read_text_file(path: &Path, max_bytes: usize) -> Result<String> {
    let meta = std::fs::metadata(path)?;
    anyhow::ensure!(
        meta.len() as usize <= max_bytes,
        "arquivo muito grande ({} bytes > limite {} bytes)",
        meta.len(),
        max_bytes
    );
    let raw = std::fs::read(path)?;
    anyhow::ensure!(!looks_binary(&raw), "arquivo parece ser binário e não texto UTF-8");
    Ok(String::from_utf8_lossy(&raw).to_string())
}

fn looks_binary(bytes: &[u8]) -> bool {
    let probe = &bytes[..bytes.len().min(4096)];
    probe.contains(&0)
}

fn collect_files(
    root: &Path,
    dir: &Path,
    depth: usize,
    max_depth: usize,
    cap: usize,
    out: &mut Vec<PathBuf>,
) {
    if depth > max_depth || out.len() >= cap {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for path in entries {
        if out.len() >= cap {
            break;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if path.is_symlink() {
            continue;
        }
        if path.is_dir() {
            if is_ignored_dir(name) {
                continue;
            }
            collect_files(root, &path, depth + 1, max_depth, cap, out);
        } else if path.is_file() {
            if let Ok(rel) = path.strip_prefix(root) {
                if is_sensitive_rel(rel) {
                    continue;
                }
            }
            out.push(path);
        }
    }
}

fn line_of_offset(s: &str, byte_idx: usize) -> usize {
    s[..byte_idx.min(s.len())].bytes().filter(|&b| b == b'\n').count() + 1
}

fn leading_ws(s: &str) -> &str {
    let n = s.len() - s.trim_start_matches([' ', '\t']).len();
    &s[..n]
}

fn reindent_block(block: &str, old_base: &str, new_base: &str) -> String {
    if old_base == new_base {
        return block.to_string();
    }
    let mut out = Vec::new();
    for line in block.lines() {
        if line.trim().is_empty() {
            out.push(String::new());
        } else if let Some(rest) = line.strip_prefix(old_base) {
            out.push(format!("{new_base}{rest}"));
        } else {
            out.push(format!("{new_base}{}", line.trim_start()));
        }
    }
    out.join("\n")
}

/// Matching simples com suporte a literal ou curingas `*` e `?`.
fn match_pattern(hay: &str, pat: &str) -> bool {
    if !pat.contains('*') && !pat.contains('?') {
        return hay.contains(pat);
    }
    // Transforma padrão em partes separadas por `*` (matching por subsequência ordenada).
    let parts: Vec<&str> = pat.split('*').filter(|p| !p.is_empty()).collect();
    if parts.is_empty() {
        return true;
    }
    let mut pos = 0usize;
    for part in parts {
        if !part.contains('?') {
            if let Some(found) = hay[pos..].find(part) {
                pos += found + part.len();
            } else {
                return false;
            }
        } else {
            // Substring com `?` (1 char qualquer).
            let hchars: Vec<char> = hay[pos..].chars().collect();
            let pchars: Vec<char> = part.chars().collect();
            if pchars.len() > hchars.len() {
                return false;
            }
            let mut matched_at = None;
            for i in 0..=hchars.len() - pchars.len() {
                if pchars.iter().enumerate().all(|(j, &pc)| pc == '?' || pc == hchars[i + j]) {
                    matched_at = Some(i + pchars.len());
                    break;
                }
            }
            let Some(adv) = matched_at else {
                return false;
            };
            let byte_adv: usize = hchars[..adv].iter().map(|c| c.len_utf8()).sum();
            pos += byte_adv;
        }
    }
    true
}
