//! Ferramentas opcionais e seguras de pesquisa (`web_search`) e leitura (`web_fetch`) na web.
//!
//! Habilitadas apenas sob opt-in explícito (`--dev-web` / `STRATA_DEV_WEB=1` ou política `full`),
//! usando o cliente HTTP `ureq` já incluso no `RustingStrata`, sem dependências extras:
//! - Proteção SSRF contra endereços locais/privados (`localhost`, `127.0.0.0/8`, `10/8`, `172.16/12`,
//!   `192.168/16`, `169.254/16`, `::1`, ULA/link-local).
//! - Remoção de `<script>`, `<style>`, tags HTML e entidades comuns para retornar texto ultracompacto.
//! - Limite rígido de tempo (15 s) e tamanho baixado (512 KiB).

use crate::dev_tools::context::compact_output;
use anyhow::{Context, Result, bail};
use std::io::Read;
use std::net::{IpAddr, ToSocketAddrs};
use std::time::Duration;

const WEB_TIMEOUT_SECS: u64 = 15;
const MAX_DOWNLOAD_BYTES: u64 = 512 * 1024;
const USER_AGENT: &str = "RustingStrata-Dev/1.4 (+local-llm-dev)";

/// Executa busca na web via DuckDuckGo HTML e devolve resultados compactos (título, URL e resumo).
pub fn tool_web_search(query: &str, max_results: usize, max_output_bytes: usize) -> Result<String> {
    let q = query.trim();
    anyhow::ensure!(!q.is_empty(), "parâmetro `query` não pode ser vazio");
    let limit = max_results.clamp(1, 8);
    let url = format!("https://html.duckduckgo.com/html/?q={}", url_encode(q));

    let html = fetch_text_public(&url, false)?;
    let items = parse_ddg_html(&html, limit);
    if items.is_empty() {
        return Ok(format!(
            "WEB_SEARCH ({q}): nenhum resultado extraído (o mecanismo pode ter limitado a consulta ou não houve resultados)."
        ));
    }
    let mut out = format!("WEB_SEARCH ({q}) — {} resultado(s):\n", items.len());
    for (i, it) in items.iter().enumerate() {
        out.push_str(&format!("{}. {}\n   URL: {}\n", i + 1, it.title, it.url));
        if !it.snippet.is_empty() {
            out.push_str(&format!("   {}\n", it.snippet));
        }
    }
    Ok(compact_output(&out, max_output_bytes))
}

/// Baixa uma URL pública `http(s)` e devolve o texto legível limpo de HTML no orçamento de contexto.
pub fn tool_web_fetch(url: &str, max_output_bytes: usize) -> Result<String> {
    let raw = url.trim();
    validate_public_url(raw)?;
    let body = fetch_text_public(raw, true)?;
    let trimmed = body.trim_start();
    let cleaned = if trimmed.starts_with('<') && (trimmed.contains("<html") || trimmed.contains("<HTML") || trimmed.contains("<body") || trimmed.contains("<p>")) {
        html_to_text(&body)
    } else {
        body
    };
    let header = format!("WEB_FETCH: {raw}\n---\n");
    let budget = max_output_bytes.saturating_sub(header.len()).max(512);
    Ok(format!("{header}{}", compact_output(&cleaned, budget)))
}

fn fetch_text_public(url: &str, verify_dns: bool) -> Result<String> {
    let host_port = validate_public_url(url)?;
    if verify_dns {
        verify_resolved_ips(&host_port)?;
    }
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(8)))
        .timeout_global(Some(Duration::from_secs(WEB_TIMEOUT_SECS)))
        .max_redirects(3)
        .http_status_as_error(false)
        .build()
        .into();

    let resp = agent
        .get(url)
        .header("User-Agent", USER_AGENT)
        .header("Accept", "text/html,application/xhtml+xml,text/plain,application/json;q=0.9,*/*;q=0.5")
        .call()
        .with_context(|| format!("falha HTTP ao acessar {url}"))?;

    let status = resp.status().as_u16();
    if status >= 400 {
        bail!("HTTP {status} ao acessar {url}");
    }
    let mut buf = Vec::new();
    resp.into_body()
        .into_reader()
        .take(MAX_DOWNLOAD_BYTES)
        .read_to_end(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

/// Valida esquema `http`/`https` e bloqueia hosts locais/privados literais (proteção SSRF).
pub fn validate_public_url(url: &str) -> Result<String> {
    let rest = url
        .strip_prefix("https://")
        .map(|r| (r, 443u16))
        .or_else(|| url.strip_prefix("http://").map(|r| (r, 80u16)))
        .context("URL deve começar com http:// ou https://")?;
    let authority = rest.0.split(['/', '?', '#']).next().unwrap_or("");
    anyhow::ensure!(!authority.is_empty(), "URL sem host");
    anyhow::ensure!(!authority.contains('@'), "URL com credenciais embutidas não é permitida");

    let (host, port) = if authority.starts_with('[') {
        let (h, tail) = authority[1..]
            .split_once(']')
            .context("host IPv6 inválido na URL")?;
        let p = tail
            .strip_prefix(':')
            .map(|s| s.parse::<u16>().context("porta inválida na URL"))
            .transpose()?
            .unwrap_or(rest.1);
        (h.to_ascii_lowercase(), p)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        let p = p_str.parse::<u16>().context("porta inválida na URL")?;
        (h.to_ascii_lowercase(), p)
    } else {
        (authority.to_ascii_lowercase(), rest.1)
    };

    anyhow::ensure!(!host.is_empty(), "URL sem host");
    if host == "localhost"
        || host.ends_with(".localhost")
        || host.ends_with(".local")
        || host.ends_with(".internal")
        || host == "metadata.google.internal"
    {
        bail!("acesso bloqueado por segurança SSRF: host local/interno ({host})");
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        anyhow::ensure!(
            is_public_ip(ip),
            "acesso bloqueado por segurança SSRF: IP não público ({ip})"
        );
    }
    Ok(format!("{host}:{port}"))
}

fn verify_resolved_ips(host_port: &str) -> Result<()> {
    let addrs = host_port
        .to_socket_addrs()
        .with_context(|| format!("falha ao resolver DNS de {host_port}"))?;
    let mut saw_any = false;
    for addr in addrs {
        saw_any = true;
        if !is_public_ip(addr.ip()) {
            bail!(
                "acesso bloqueado por segurança SSRF: {host_port} resolveu para IP privado/local ({})",
                addr.ip()
            );
        }
    }
    anyhow::ensure!(saw_any, "DNS não retornou endereços para {host_port}");
    Ok(())
}

fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            !(v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_broadcast()
                || v4.is_documentation()
                || v4.is_unspecified()
                || v4.is_multicast()
                || (o[0] == 100 && (64..=127).contains(&o[1]))) // CGNAT 100.64.0.0/10
        }
        IpAddr::V6(v6) => {
            let s = v6.segments();
            !(v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (s[0] & 0xfe00) == 0xfc00 // fc00::/7 ULA
                || (s[0] & 0xffc0) == 0xfe80 // fe80::/10 link-local
                || v6.to_ipv4_mapped().is_some_and(|v4| !is_public_ip(IpAddr::V4(v4))))
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct SearchItem {
    title: String,
    url: String,
    snippet: String,
}

fn parse_ddg_html(html: &str, limit: usize) -> Vec<SearchItem> {
    let mut out = Vec::new();
    let mut rest = html;
    while out.len() < limit {
        let Some(pos) = rest.find("result__a") else {
            break;
        };
        // Recua até o `<a ` que abre o link do resultado.
        let prefix = &rest[..pos];
        let a_start = prefix.rfind("<a ").unwrap_or(pos);
        let tail = &rest[a_start..];
        let Some(gt) = tail.find('>') else {
            rest = &rest[pos + 9..];
            continue;
        };
        let open_tag = &tail[..gt];
        let after_open = &tail[gt + 1..];
        let Some(end_a) = after_open.find("</a>") else {
            rest = after_open;
            continue;
        };
        let title = collapse_ws(&decode_html_entities(&strip_tags(&after_open[..end_a])));
        let href = extract_attr(open_tag, "href").unwrap_or_default();
        let url = unwrap_ddg_redirect(&decode_html_entities(&href));

        let next_chunk = &after_open[end_a + 4..];
        let window_end = next_chunk.find("result__a").unwrap_or(next_chunk.len().min(3000));
        let window = &next_chunk[..window_end];
        let snippet = extract_class_text(window, "result__snippet").unwrap_or_default();

        if !title.is_empty() && (url.starts_with("http://") || url.starts_with("https://")) {
            out.push(SearchItem { title, url, snippet });
        }
        rest = next_chunk;
    }
    out
}

fn extract_class_text(html: &str, class_marker: &str) -> Option<String> {
    let pos = html.find(class_marker)?;
    let tail = &html[pos..];
    let gt = tail.find('>')?;
    let inner = &tail[gt + 1..];
    let end = inner.find("</a>").or_else(|| inner.find("</div>")).or_else(|| inner.find("</span>"))?;
    let clean = collapse_ws(&decode_html_entities(&strip_tags(&inner[..end])));
    (!clean.is_empty()).then_some(clean)
}

fn extract_attr(tag: &str, attr: &str) -> Option<String> {
    for q in ['"', '\''] {
        let pat = format!("{attr}={q}");
        if let Some(p) = tag.find(&pat) {
            let v = &tag[p + pat.len()..];
            if let Some(end) = v.find(q) {
                return Some(v[..end].to_string());
            }
        }
    }
    None
}

fn unwrap_ddg_redirect(href: &str) -> String {
    if let Some(p) = href.find("uddg=") {
        let enc = &href[p + 5..];
        let end = enc.find('&').unwrap_or(enc.len());
        let decoded = url_decode(&enc[..end]);
        if decoded.starts_with("http://") || decoded.starts_with("https://") {
            return decoded;
        }
    }
    if href.starts_with("//") {
        format!("https:{href}")
    } else {
        href.to_string()
    }
}

/// Remove `<script>`, `<style>`, `<noscript>` e tags HTML, preservando quebras de parágrafo.
pub fn html_to_text(html: &str) -> String {
    let no_blocks = strip_block_tags(html, &["script", "style", "noscript", "svg", "head"]);
    let raw = strip_tags(&no_blocks);
    let decoded = decode_html_entities(&raw);
    let mut lines = Vec::new();
    for line in decoded.lines() {
        let c = collapse_ws(line);
        if !c.is_empty() {
            lines.push(c);
        }
    }
    lines.join("\n")
}

fn strip_block_tags(html: &str, tags: &[&str]) -> String {
    let mut cur = html.to_string();
    for tag in tags {
        let open_pat = format!("<{tag}");
        let close_pat = format!("</{tag}>");
        loop {
            let lower = cur.to_ascii_lowercase();
            let Some(start) = lower.find(&open_pat) else {
                break;
            };
            let end = lower[start..]
                .find(&close_pat)
                .map(|rel| start + rel + close_pat.len())
                .unwrap_or(cur.len());
            cur.replace_range(start..end, "\n");
        }
    }
    cur
}

fn strip_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    let mut tag_buf = String::new();
    for ch in s.chars() {
        if in_tag {
            if ch == '>' {
                in_tag = false;
                let t = tag_buf.trim().to_ascii_lowercase();
                let name = t.trim_start_matches('/').split_whitespace().next().unwrap_or("");
                if matches!(name, "p" | "div" | "br" | "li" | "tr" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "pre" | "section" | "article") {
                    out.push('\n');
                }
                tag_buf.clear();
            } else if tag_buf.len() < 32 {
                tag_buf.push(ch);
            }
        } else if ch == '<' {
            in_tag = true;
            tag_buf.clear();
        } else {
            out.push(ch);
        }
    }
    out
}

fn decode_html_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&nbsp;", " ")
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push('+');
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(if bytes[i] == b'+' { b' ' } else { bytes[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssrf_guard_blocks_local_and_private_urls() {
        assert!(validate_public_url("https://docs.rs/serde").is_ok());
        assert!(validate_public_url("http://127.0.0.1:8080/api/stats").is_err());
        assert!(validate_public_url("http://localhost:3000").is_err());
        assert!(validate_public_url("http://192.168.1.1/admin").is_err());
        assert!(validate_public_url("http://10.0.0.1/").is_err());
        assert!(validate_public_url("http://169.254.169.254/latest/meta-data").is_err());
        assert!(validate_public_url("http://[::1]:8080").is_err());
        assert!(validate_public_url("file:///etc/passwd").is_err());
    }

    #[test]
    fn html_extractor_strips_scripts_styles_and_parses_ddg() {
        let html = r#"<html><head><title>x</title><style>body{color:red}</style></head>
            <body><script>alert(1)</script><h1>Doc API</h1><p>Use &lt;foo&gt; &amp; bar.</p></body></html>"#;
        let txt = html_to_text(html);
        assert!(txt.contains("Doc API"));
        assert!(txt.contains("Use <foo> & bar."));
        assert!(!txt.contains("alert(1)"));
        assert!(!txt.contains("color:red"));

        let ddg = r#"<div class="result">
            <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.rs%2Fserde">Serde Docs</a>
            <a class="result__snippet">Serialization framework for Rust.</a>
        </div>"#;
        let items = parse_ddg_html(ddg, 5);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].title, "Serde Docs");
        assert_eq!(items[0].url, "https://docs.rs/serde");
        assert_eq!(items[0].snippet, "Serialization framework for Rust.");
    }
}
