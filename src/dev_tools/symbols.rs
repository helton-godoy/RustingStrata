//! Extrator ultraleve de símbolos (funções, structs, classes, traits, impls) em Rust puro.
//! Evita dependência de servidores LSP pesados em máquinas locais e permite que modelos pequenos
//! naveguem arquivos grandes e leiam funções exatas pelo nome (`code_read(symbol=...)`).

use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Symbol {
    pub kind: &'static str,
    pub name: String,
    /// Linha inicial (1-based).
    pub start_line: usize,
    /// Linha final estimada do bloco (1-based, inclusiva).
    pub end_line: usize,
    /// Assinatura resumida para o outline compacto.
    pub signature: String,
}

/// Extrai símbolos de alto nível de um arquivo de código-fonte conforme a extensão.
pub fn extract_symbols(path: &Path, content: &str) -> Vec<Symbol> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }
    match ext.as_str() {
        "rs" => extract_rust(&lines),
        "py" => extract_python(&lines),
        "js" | "jsx" | "ts" | "tsx" | "mjs" | "cjs" => extract_js_ts(&lines),
        "go" => extract_go(&lines),
        "c" | "h" | "cpp" | "cc" | "cxx" | "hpp" | "java" | "kt" => extract_c_family(&lines),
        "sh" | "bash" => extract_shell(&lines),
        _ => Vec::new(),
    }
}

/// Formata um outline enxuto (uma linha por símbolo) para caber facilmente em contextos pequenos.
pub fn format_outline(symbols: &[Symbol], limit: usize) -> String {
    if symbols.is_empty() {
        return "(sem símbolos estruturais detectados)".to_string();
    }
    let mut out = String::new();
    for sym in symbols.iter().take(limit) {
        out.push_str(&format!(
            "  L{}-L{} [{}] {}\n",
            sym.start_line, sym.end_line, sym.kind, sym.name
        ));
    }
    if symbols.len() > limit {
        out.push_str(&format!("  ... (+{} símbolos)\n", symbols.len() - limit));
    }
    out
}

/// Encontra um símbolo pelo nome exato (prioridade) ou correspondência parcial case-insensitive.
pub fn find_symbol<'a>(symbols: &'a [Symbol], query: &str) -> Option<&'a Symbol> {
    let q = query.trim();
    if q.is_empty() {
        return None;
    }
    if let Some(exact) = symbols.iter().find(|s| s.name == q) {
        return Some(exact);
    }
    let q_low = q.to_ascii_lowercase();
    if let Some(ci) = symbols.iter().find(|s| s.name.to_ascii_lowercase() == q_low) {
        return Some(ci);
    }
    symbols
        .iter()
        .find(|s| s.name.to_ascii_lowercase().contains(&q_low))
}

fn extract_rust(lines: &[&str]) -> Vec<Symbol> {
    let mut out = Vec::new();
    for (i, raw) in lines.iter().enumerate() {
        let t = raw.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with('#') || t.starts_with('*') {
            continue;
        }
        let rest = strip_rust_vis(t);
        let (kind, after) = if let Some(a) = rest.strip_prefix("fn ") {
            ("fn", a)
        } else if let Some(a) = rest.strip_prefix("async fn ") {
            ("fn", a)
        } else if let Some(a) = rest.strip_prefix("unsafe fn ") {
            ("fn", a)
        } else if let Some(a) = rest.strip_prefix("const fn ") {
            ("fn", a)
        } else if let Some(a) = rest.strip_prefix("struct ") {
            ("struct", a)
        } else if let Some(a) = rest.strip_prefix("enum ") {
            ("enum", a)
        } else if let Some(a) = rest.strip_prefix("trait ") {
            ("trait", a)
        } else if let Some(a) = rest.strip_prefix("mod ") {
            ("mod", a)
        } else if let Some(a) = rest.strip_prefix("impl") {
            if a.starts_with(' ') || a.starts_with('<') {
                ("impl", a.trim_start())
            } else {
                continue;
            }
        } else {
            continue;
        };
        let name = if kind == "impl" {
            extract_impl_name(after)
        } else {
            take_ident(after)
        };
        if name.is_empty() {
            continue;
        }
        let end_line = find_brace_block_end(lines, i);
        out.push(Symbol {
            kind,
            name,
            start_line: i + 1,
            end_line,
            signature: trim_sig(t),
        });
    }
    out
}

fn strip_rust_vis(mut s: &str) -> &str {
    if let Some(after_pub) = s.strip_prefix("pub") {
        if let Some(a) = after_pub.strip_prefix(' ') {
            s = a.trim_start();
        } else if let Some(after_paren) = after_pub.strip_prefix('(') {
            if let Some((_, rest)) = after_paren.split_once(')') {
                s = rest.trim_start();
            }
        }
    }
    s
}

fn extract_impl_name(s: &str) -> String {
    let head = s.split('{').next().unwrap_or(s).split("where").next().unwrap_or(s).trim();
    if head.len() <= 48 {
        head.to_string()
    } else {
        format!("{}…", &head[..head.floor_char_boundary(48)])
    }
}

fn extract_python(lines: &[&str]) -> Vec<Symbol> {
    let mut out = Vec::new();
    for (i, raw) in lines.iter().enumerate() {
        let t = raw.trim_start();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let (kind, after) = if let Some(a) = t.strip_prefix("def ") {
            ("def", a)
        } else if let Some(a) = t.strip_prefix("async def ") {
            ("def", a)
        } else if let Some(a) = t.strip_prefix("class ") {
            ("class", a)
        } else {
            continue;
        };
        let name = take_ident(after);
        if name.is_empty() {
            continue;
        }
        let indent = raw.len() - t.len();
        let end_line = find_indent_block_end(lines, i, indent);
        out.push(Symbol {
            kind,
            name,
            start_line: i + 1,
            end_line,
            signature: trim_sig(t),
        });
    }
    out
}

fn extract_js_ts(lines: &[&str]) -> Vec<Symbol> {
    let mut out = Vec::new();
    for (i, raw) in lines.iter().enumerate() {
        let t = raw.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with('*') {
            continue;
        }
        let s = t
            .strip_prefix("export default ")
            .or_else(|| t.strip_prefix("export "))
            .unwrap_or(t);
        let (kind, name) = if let Some(a) = s.strip_prefix("async function ") {
            ("fn", take_ident(a))
        } else if let Some(a) = s.strip_prefix("function ") {
            ("fn", take_ident(a))
        } else if let Some(a) = s.strip_prefix("class ") {
            ("class", take_ident(a))
        } else if let Some(a) = s.strip_prefix("interface ") {
            ("interface", take_ident(a))
        } else if let Some(a) = s.strip_prefix("type ") {
            ("type", take_ident(a))
        } else if let Some(a) = s.strip_prefix("const ").or_else(|| s.strip_prefix("let ")) {
            if a.contains("=>") || a.contains("= function") {
                ("fn", take_ident(a))
            } else {
                continue;
            }
        } else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        let end_line = find_brace_block_end(lines, i);
        out.push(Symbol {
            kind,
            name,
            start_line: i + 1,
            end_line,
            signature: trim_sig(t),
        });
    }
    out
}

fn extract_go(lines: &[&str]) -> Vec<Symbol> {
    let mut out = Vec::new();
    for (i, raw) in lines.iter().enumerate() {
        let t = raw.trim();
        if let Some(a) = t.strip_prefix("func ") {
            let after_recv = if a.starts_with('(') {
                a.split_once(')').map(|(_, r)| r.trim_start()).unwrap_or(a)
            } else {
                a
            };
            let name = take_ident(after_recv);
            if !name.is_empty() {
                out.push(Symbol {
                    kind: "func",
                    name,
                    start_line: i + 1,
                    end_line: find_brace_block_end(lines, i),
                    signature: trim_sig(t),
                });
            }
        } else if let Some(a) = t.strip_prefix("type ") {
            let name = take_ident(a);
            if !name.is_empty() {
                out.push(Symbol {
                    kind: "type",
                    name,
                    start_line: i + 1,
                    end_line: find_brace_block_end(lines, i),
                    signature: trim_sig(t),
                });
            }
        }
    }
    out
}

fn extract_c_family(lines: &[&str]) -> Vec<Symbol> {
    let mut out = Vec::new();
    for (i, raw) in lines.iter().enumerate() {
        let t = raw.trim();
        if t.is_empty()
            || t.starts_with("//")
            || t.starts_with('#')
            || t.starts_with('*')
            || t.starts_with("if")
            || t.starts_with("for")
            || t.starts_with("while")
            || t.starts_with("switch")
            || t.starts_with("return")
        {
            continue;
        }
        if let Some(a) = t
            .strip_prefix("struct ")
            .or_else(|| t.strip_prefix("class "))
            .or_else(|| t.strip_prefix("public class "))
            .or_else(|| t.strip_prefix("enum "))
        {
            let name = take_ident(a);
            if !name.is_empty() {
                out.push(Symbol {
                    kind: "type",
                    name,
                    start_line: i + 1,
                    end_line: find_brace_block_end(lines, i),
                    signature: trim_sig(t),
                });
                continue;
            }
        }
        // Heurística leve para definição de função C/C++/Java: contém `(` e `{` (ou `{` na próxima linha).
        if let Some(lp) = t.find('(') {
            let has_brace = t.contains('{') || lines.get(i + 1).is_some_and(|n| n.trim().starts_with('{'));
            if has_brace && !t.ends_with(';') {
                let before = t[..lp].trim();
                let name = before
                    .split(|c: char| c.is_whitespace() || c == '*' || c == '&' || c == ':')
                    .filter(|s| !s.is_empty())
                    .next_back()
                    .unwrap_or("");
                if !name.is_empty() && name.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_') {
                    out.push(Symbol {
                        kind: "fn",
                        name: name.to_string(),
                        start_line: i + 1,
                        end_line: find_brace_block_end(lines, i),
                        signature: trim_sig(t),
                    });
                }
            }
        }
    }
    out
}

fn extract_shell(lines: &[&str]) -> Vec<Symbol> {
    let mut out = Vec::new();
    for (i, raw) in lines.iter().enumerate() {
        let t = raw.trim();
        if t.starts_with('#') {
            continue;
        }
        if let Some(a) = t.strip_prefix("function ") {
            let name = take_ident(a);
            if !name.is_empty() {
                out.push(Symbol {
                    kind: "fn",
                    name,
                    start_line: i + 1,
                    end_line: find_brace_block_end(lines, i),
                    signature: trim_sig(t),
                });
            }
        } else if let Some((left, _)) = t.split_once("()") {
            let name = left.trim();
            if !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
                out.push(Symbol {
                    kind: "fn",
                    name: name.to_string(),
                    start_line: i + 1,
                    end_line: find_brace_block_end(lines, i),
                    signature: trim_sig(t),
                });
            }
        }
    }
    out
}

fn take_ident(s: &str) -> String {
    s.trim_start()
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '$')
        .collect()
}

fn trim_sig(s: &str) -> String {
    let clean = s.split('{').next().unwrap_or(s).trim();
    if clean.len() <= 80 {
        clean.to_string()
    } else {
        format!("{}…", &clean[..clean.floor_char_boundary(80)])
    }
}

fn find_brace_block_end(lines: &[&str], start_idx: usize) -> usize {
    let mut depth = 0i32;
    let mut saw_open = false;
    let max_scan = (start_idx + 400).min(lines.len());
    for (idx, line) in lines.iter().enumerate().take(max_scan).skip(start_idx) {
        let t = line.trim();
        if idx == start_idx && t.ends_with(';') && !t.contains('{') {
            return idx + 1;
        }
        let mut in_str = false;
        let mut prev_esc = false;
        for ch in line.chars() {
            if in_str {
                if prev_esc {
                    prev_esc = false;
                } else if ch == '\\' {
                    prev_esc = true;
                } else if ch == '"' {
                    in_str = false;
                }
                continue;
            }
            if ch == '"' {
                in_str = true;
            } else if ch == '{' {
                depth += 1;
                saw_open = true;
            } else if ch == '}' {
                depth -= 1;
                if saw_open && depth <= 0 {
                    return idx + 1;
                }
            }
        }
    }
    (start_idx + 1).min(lines.len())
}

fn find_indent_block_end(lines: &[&str], start_idx: usize, base_indent: usize) -> usize {
    let mut last_non_empty = start_idx + 1;
    let max_scan = (start_idx + 300).min(lines.len());
    for (idx, line) in lines.iter().enumerate().take(max_scan).skip(start_idx + 1) {
        let t = line.trim_start();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let indent = line.len() - t.len();
        if indent <= base_indent {
            break;
        }
        last_non_empty = idx + 1;
    }
    last_non_empty
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_rust_and_python_symbols_with_ranges() {
        let rs = "pub struct App {\n    x: i32,\n}\n\npub fn compute(a: i32) -> i32 {\n    a * 2\n}\n";
        let syms = extract_symbols(Path::new("lib.rs"), rs);
        assert_eq!(syms.len(), 2);
        assert_eq!(syms[0].name, "App");
        assert_eq!((syms[0].start_line, syms[0].end_line), (1, 3));
        assert_eq!(syms[1].name, "compute");
        assert_eq!((syms[1].start_line, syms[1].end_line), (5, 7));

        let py = "class Calc:\n    def add(self, a, b):\n        return a + b\n\ndef main():\n    print(1)\n";
        let psyms = extract_symbols(Path::new("app.py"), py);
        assert_eq!(psyms.len(), 3);
        assert_eq!(psyms[0].name, "Calc");
        assert_eq!((psyms[0].start_line, psyms[0].end_line), (1, 3));
        assert_eq!(psyms[2].name, "main");
        assert_eq!((psyms[2].start_line, psyms[2].end_line), (5, 6));
    }
}
