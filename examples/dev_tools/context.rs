//! Compactação, limpeza e pré-processamento de saídas para maximizar a eficiência
//! de modelos pequenos (2B–35B) em janelas de contexto reduzidas.

use std::path::Path;

/// Remove códigos de cor/controle ANSI e normaliza barras de progresso com `\r`.
pub fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == 0x1b {
            i += 1;
            if i < bytes.len() && bytes[i] == b'[' {
                i += 1;
                while i < bytes.len() && !(0x40..=0x7e).contains(&bytes[i]) {
                    i += 1;
                }
                if i < bytes.len() {
                    i += 1;
                }
            } else if i < bytes.len() && bytes[i] == b']' {
                i += 1;
                while i < bytes.len() && bytes[i] != 0x07 {
                    if bytes[i] == 0x1b && i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                        i += 2;
                        break;
                    }
                    i += 1;
                }
                if i < bytes.len() && bytes[i] == 0x07 {
                    i += 1;
                }
            }
            continue;
        }
        // Decodifica um char UTF-8 preservando texto válido.
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    // Colapsa `\r` dentro de uma mesma linha (progresso de compiladores/instaladores),
    // mantendo apenas o último estado visível de cada linha.
    let mut cleaned = String::with_capacity(out.len());
    for (idx, raw_line) in out.split('\n').enumerate() {
        if idx > 0 {
            cleaned.push('\n');
        }
        let line = raw_line.trim_end_matches('\r');
        if let Some((_, last)) = line.rsplit_once('\r') {
            cleaned.push_str(last);
        } else {
            cleaned.push_str(line);
        }
    }
    cleaned
}

/// Colapsa linhas consecutivas idênticas para economizar tokens em logs repetitivos.
pub fn dedup_lines(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev: Option<&str> = None;
    let mut count = 0usize;

    let flush = |out: &mut String, prev: Option<&str>, count: usize| {
        if let Some(line) = prev {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(line);
            if count > 1 {
                out.push_str(&format!("\n  ... (linha repetida {}x)", count - 1));
            }
        }
    };

    for line in input.lines() {
        if prev == Some(line) {
            count += 1;
        } else {
            flush(&mut out, prev, count);
            prev = Some(line);
            count = 1;
        }
    }
    flush(&mut out, prev, count);
    out
}

/// Trunca preservando 65% do início e 35% do final (em fronteiras UTF-8 e de linha),
/// mantendo tanto o primeiro erro quanto o sumário final.
pub fn truncate_smart(input: &str, max_bytes: usize) -> String {
    if input.len() <= max_bytes || max_bytes < 128 {
        if input.len() <= max_bytes {
            return input.to_string();
        }
        let end = floor_char_boundary(input, max_bytes);
        return input[..end].to_string();
    }
    let head_budget = (max_bytes * 65) / 100;
    let tail_budget = max_bytes.saturating_sub(head_budget).saturating_sub(80);

    let mut head_end = floor_char_boundary(input, head_budget);
    if let Some(nl) = input[..head_end].rfind('\n') {
        if nl > head_budget / 2 {
            head_end = nl;
        }
    }
    let tail_start_raw = input.len().saturating_sub(tail_budget);
    let mut tail_start = ceil_char_boundary(input, tail_start_raw);
    if let Some(nl) = input[tail_start..].find('\n') {
        if tail_start + nl + 1 < input.len() {
            tail_start += nl + 1;
        }
    }
    if tail_start <= head_end {
        return input.to_string();
    }
    let omitted_bytes = tail_start - head_end;
    let omitted_lines = input[head_end..tail_start].bytes().filter(|&b| b == b'\n').count();
    format!(
        "{}\n... [omitidos {} bytes / {} linhas] ...\n{}",
        &input[..head_end],
        omitted_bytes,
        omitted_lines,
        &input[tail_start..]
    )
}

/// Limpa ANSI, remove repetições e aplica orçamento de bytes para o LLM.
pub fn compact_output(raw: &str, max_bytes: usize) -> String {
    let clean = strip_ansi(raw);
    let dedup = dedup_lines(clean.trim());
    truncate_smart(&dedup, max_bytes)
}

/// Extrai um trecho numerado (`start_line..=end_line`, 1-based) pronto para leitura/edição.
pub fn format_numbered(content: &str, start_line: usize, end_line: usize) -> String {
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return "(arquivo vazio)".to_string();
    }
    let start = start_line.max(1).min(lines.len());
    let end = end_line.max(start).min(lines.len());
    let width = end.to_string().len().max(2);
    let mut out = String::new();
    for idx in start..=end {
        out.push_str(&format!("{idx:>width$}| {}\n", lines[idx - 1]));
    }
    out
}

/// Extrai snippet compacto (±`radius` linhas) destacando a linha exata de um erro com `>>`.
pub fn format_snippet(content: &str, target_line: usize, radius: usize) -> String {
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() || target_line == 0 {
        return String::new();
    }
    let clamped = target_line.min(lines.len());
    let start = clamped.saturating_sub(radius).max(1);
    let end = (clamped + radius).min(lines.len());
    let width = end.to_string().len().max(2);
    let mut out = String::new();
    for idx in start..=end {
        let mark = if idx == clamped { ">>" } else { "  " };
        out.push_str(&format!("{mark}{idx:>width$}| {}\n", lines[idx - 1]));
    }
    out
}

/// Checagem sintática ultraleve em Rust puro (balanceamento de `{}`, `[]`, `()`),
/// ignorando strings e comentários conforme a extensão do arquivo.
/// Evita que modelos pequenos percam ciclos de compilação por delimitadores esquecidos.
pub fn check_delimiters(path: &Path, content: &str) -> Vec<String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let hash_comments = matches!(
        ext.as_str(),
        "py" | "sh" | "bash" | "zsh" | "toml" | "yaml" | "yml" | "rb" | "r" | "mk"
    );
    let slash_comments = matches!(
        ext.as_str(),
        "rs" | "c" | "h" | "cpp" | "cc" | "hpp" | "js" | "jsx" | "ts" | "tsx" | "mjs" | "cjs" | "go" | "java" | "kt" | "css" | "jsonc"
    );
    if !hash_comments && !slash_comments && ext != "json" {
        return Vec::new();
    }
    let is_rust = ext == "rs";

    let mut stack: Vec<(char, usize)> = Vec::new();
    let mut warnings = Vec::new();
    let chars: Vec<char> = content.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut in_block_comment = false;

    while i < n {
        let c = chars[i];
        if c == '\n' {
            line += 1;
            i += 1;
            continue;
        }
        if in_block_comment {
            if c == '*' && i + 1 < n && chars[i + 1] == '/' {
                in_block_comment = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if slash_comments && c == '/' && i + 1 < n {
            if chars[i + 1] == '/' {
                while i < n && chars[i] != '\n' {
                    i += 1;
                }
                continue;
            }
            if chars[i + 1] == '*' {
                in_block_comment = true;
                i += 2;
                continue;
            }
        }
        if hash_comments && c == '#' {
            while i < n && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        // Strings com aspas duplas ou simples (em Rust pula lifetimes `'a` / `'static`).
        if c == '"' || (c == '\'' && !is_rust) || c == '`' {
            let quote = c;
            // Trata triple quotes em Python (`"""` ou `'''`).
            let triple = hash_comments && i + 2 < n && chars[i + 1] == quote && chars[i + 2] == quote;
            i += if triple { 3 } else { 1 };
            while i < n {
                if chars[i] == '\\' && i + 1 < n {
                    if chars[i + 1] == '\n' {
                        line += 1;
                    }
                    i += 2;
                    continue;
                }
                if chars[i] == '\n' {
                    line += 1;
                    if !triple && quote != '`' {
                        break;
                    }
                }
                if triple {
                    if i + 2 < n && chars[i] == quote && chars[i + 1] == quote && chars[i + 2] == quote {
                        i += 3;
                        break;
                    }
                } else if chars[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        // Em Rust, pula literais de char como `'x'` ou `'\n'` sem confundir com lifetimes `'a`.
        if is_rust && c == '\'' {
            if i + 2 < n && chars[i + 1] != '\\' && chars[i + 2] == '\'' {
                i += 3;
                continue;
            }
            if i + 3 < n && chars[i + 1] == '\\' && chars[i + 3] == '\'' {
                i += 4;
                continue;
            }
            i += 1;
            continue;
        }

        match c {
            '{' | '[' | '(' => stack.push((c, line)),
            '}' | ']' | ')' => {
                let want = match c {
                    '}' => '{',
                    ']' => '[',
                    ')' => '(',
                    _ => unreachable!(),
                };
                match stack.pop() {
                    Some((open, _)) if open == want => {}
                    Some((open, open_line)) => {
                        warnings.push(format!(
                            "linha {line}: fechamento '{c}' não casa com '{open}' aberto na linha {open_line}"
                        ));
                        if warnings.len() >= 3 {
                            return warnings;
                        }
                    }
                    None => {
                        warnings.push(format!("linha {line}: fechamento '{c}' sem abertura correspondente"));
                        if warnings.len() >= 3 {
                            return warnings;
                        }
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }

    if in_block_comment {
        warnings.push("comentário de bloco `/*` não fechado até o fim do arquivo".to_string());
    }
    for (open, open_line) in stack.into_iter().rev().take(3) {
        warnings.push(format!("linha {open_line}: delimitador '{open}' aberto sem fechamento"));
    }
    warnings
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_ansi_and_progress_lines() {
        let raw = "\x1b[31merror\x1b[0m: fail\nloading 10%\rloading 100%\nok";
        assert_eq!(strip_ansi(raw), "error: fail\nloading 100%\nok");
    }

    #[test]
    fn smart_truncation_keeps_head_and_tail() {
        let mut s = String::new();
        for i in 1..=200 {
            s.push_str(&format!("linha {i:03} conteudo de teste\n"));
        }
        let out = truncate_smart(&s, 500);
        assert!(out.len() <= 620);
        assert!(out.contains("linha 001"));
        assert!(out.contains("linha 200"));
        assert!(out.contains("omitidos"));
    }

    #[test]
    fn delimiter_checker_catches_unclosed_brace_and_ignores_rust_lifetimes() {
        let ok = "fn foo<'a>(s: &'a str) -> char { let c = '{'; s.chars().next().unwrap_or(c) }";
        assert!(check_delimiters(Path::new("a.rs"), ok).is_empty());

        let bad = "fn bar() {\n  let x = (1 + 2;\n}\n";
        let warns = check_delimiters(Path::new("a.rs"), bad);
        assert!(!warns.is_empty());
    }
}
