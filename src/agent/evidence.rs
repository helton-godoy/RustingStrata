//! Bounded, private evidence for the activity inspector. Never sent in timeline events.

use super::{checks, memory};
use serde_json::{Value, json};
use std::path::Path;

const MAX_SOURCE_BYTES: u64 = 256 * 1024;
const MAX_LINES: usize = 80;

fn sensitive_line(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    [
        "password",
        "passwd",
        "secret",
        "token",
        "api_key",
        "apikey",
        "api-key",
        "authorization",
        "bearer ",
        "credential",
        "private key",
        "access_key",
        "access-key",
        "://",
        "-----begin",
        "-----end",
    ]
    .iter()
    .any(|word| lower.contains(word))
        || line
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
            .any(|word| word.len() >= 32)
}

pub(super) fn filtered_text(text: &str, max_lines: usize) -> String {
    if !memory::scan_text_for_secrets(text).is_empty() {
        return "[content omitted: possible credential]".into();
    }
    let mut lines: Vec<String> = text
        .lines()
        .take(max_lines)
        .map(|line| {
            if sensitive_line(line) {
                "[redacted]".into()
            } else {
                line.chars().take(240).collect()
            }
        })
        .collect();
    if text.lines().count() > max_lines {
        lines.push("[truncated]".into());
    }
    lines.join("\n")
}

pub(super) fn verification(report: &checks::Report) -> Value {
    // Filter every free-text field, including command and diagnostics.
    let mut data = serde_json::to_value(report).unwrap_or(Value::Null);
    for key in ["command", "diagnostics", "output"] {
        if let Some(text) = data[key].as_str() {
            data[key] = json!(filtered_text(text, 40));
        }
    }
    data
}

pub(super) struct Snapshot {
    text: Option<String>,
}

/// Only inspect bounded regular files via the same path restrictions as file tools.
pub(super) fn snapshot(root: &Path, rel: &str) -> Option<Snapshot> {
    if !memory::safe_rel_path(rel) || sensitive_path(rel) {
        return None;
    }
    let path = rusting_strata::sandbox::inside(root, rel).ok()?;
    match std::fs::symlink_metadata(&path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Some(Snapshot { text: None }),
        Ok(meta) if meta.is_file() && meta.len() <= MAX_SOURCE_BYTES => {
            let bytes = rusting_strata::sandbox::read(root, rel).ok()?;
            let text = String::from_utf8(bytes).ok()?;
            Some(Snapshot { text: Some(text) })
        }
        _ => None,
    }
}

fn sensitive_path(rel: &str) -> bool {
    rel.split('/').any(|part| {
        let lower = part.to_ascii_lowercase();
        lower == ".env"
            || lower.starts_with(".env.")
            || lower == ".git"
            || matches!(lower.as_str(), ".npmrc" | ".pypirc" | ".netrc")
            || lower.starts_with("id_rsa")
            || lower.starts_with("id_ed25519")
            || lower.contains("credential")
            || lower.contains("secret")
            || lower.ends_with(".pem")
            || lower.ends_with(".key")
            || lower.ends_with(".p12")
            || lower.ends_with(".pfx")
    })
}

/// Represent the changed range, with line numbers, without claiming a unified diff.
pub(super) fn change(before: Snapshot, after: Snapshot) -> Option<Value> {
    if before.text == after.text {
        return None;
    }
    let old = before.text.as_deref().unwrap_or_default();
    let new = after.text.as_deref().unwrap_or_default();
    if !memory::scan_text_for_secrets(old).is_empty()
        || !memory::scan_text_for_secrets(new).is_empty()
    {
        return Some(json!({"format":"changed_lines", "omitted":"possible credential"}));
    }
    let a: Vec<_> = old.lines().collect();
    let b: Vec<_> = new.lines().collect();
    let prefix = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let suffix = a[prefix..]
        .iter()
        .rev()
        .zip(b[prefix..].iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    let removed = &a[prefix..a.len() - suffix];
    let added = &b[prefix..b.len() - suffix];
    let render = |lines: &[&str]| {
        lines
            .iter()
            .take(MAX_LINES)
            .map(|line| filtered_text(line, 1))
            .collect::<Vec<_>>()
    };
    Some(json!({
        "format": "changed_lines",
        "first_line": prefix + 1,
        "removed_count": removed.len(),
        "added_count": added.len(),
        "removed": render(removed),
        "added": render(added),
        "truncated": removed.len() > MAX_LINES || added.len() > MAX_LINES,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_credentials_and_bounds_output() {
        let token = format!("ghp_{}", "a".repeat(24));
        assert!(!filtered_text(&token, 10).contains(&token));
        assert_eq!(
            filtered_text("password=example\nokay", 10),
            "[redacted]\nokay"
        );
        assert!(filtered_text("one\ntwo", 1).contains("[truncated]"));
        assert!(sensitive_path("config/.env.local"));
        assert!(sensitive_path("certs/service.key"));
    }

    #[test]
    fn changed_range_is_bounded_and_secret_safe() {
        let snapshot = |text: &str| Snapshot {
            text: Some(text.into()),
        };
        let diff = change(snapshot("same\nold\nend"), snapshot("same\nnew\nend")).unwrap();
        assert_eq!(diff["first_line"], 2);
        assert_eq!(diff["removed"][0], "old");
        assert_eq!(diff["added"][0], "new");
        let secret = format!("ghp_{}", "a".repeat(24));
        let diff = change(snapshot("old"), snapshot(&secret)).unwrap();
        assert_eq!(diff["omitted"], "possible credential");
        assert!(!diff.to_string().contains(&secret));
        assert!(change(snapshot("same"), snapshot("same")).is_none());
    }
}
