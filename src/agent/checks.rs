//! Ecosystem adapters and evidence from real test runners. Command execution
//! stays in ToolContext so these adapters use the same permissions as run_cmd.
use super::{shorten, tools::resolve_safe};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{fs, path::Path};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ecosystem {
    Rust,
    Node,
    Python,
    Go,
    CMake,
}

impl Ecosystem {
    const ALL: [Self; 5] = [Self::Rust, Self::Node, Self::Python, Self::Go, Self::CMake];

    fn name(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Node => "node",
            Self::Python => "python",
            Self::Go => "go",
            Self::CMake => "cmake",
        }
    }

    fn detects(self, root: &Path) -> bool {
        let has = |name: &str| root.join(name).is_file();
        match self {
            Self::Rust => has("Cargo.toml"),
            Self::Node => has("package.json"),
            Self::Python => {
                [
                    "pyproject.toml",
                    "pytest.ini",
                    "requirements.txt",
                    "setup.cfg",
                ]
                .into_iter()
                .any(has)
                    || ["tests", "."].into_iter().any(|dir| {
                        fs::read_dir(root.join(dir))
                            .into_iter()
                            .flatten()
                            .flatten()
                            .any(|entry| {
                                entry.file_type().is_ok_and(|kind| kind.is_file())
                                    && entry.file_name().to_str().is_some_and(|name| {
                                        name.starts_with("test_") && name.ends_with(".py")
                                    })
                            })
                    })
            }
            Self::Go => has("go.mod"),
            Self::CMake => has("CMakeLists.txt"),
        }
    }

    fn command(self, root: &Path, action: &str) -> Option<Vec<&'static str>> {
        let has = |name: &str| root.join(name).is_file();
        let args = match (self, action) {
            (Self::Rust, "check") => vec!["cargo", "check", "-j", "2", "--message-format=json"],
            (Self::Rust, "build") => vec!["cargo", "build", "-j", "2", "--message-format=json"],
            (Self::Rust, "test") => {
                vec!["cargo", "test", "-j", "2", "--offline", "--color", "never"]
            }
            (Self::Rust, "lint") => vec!["cargo", "clippy", "-j", "2", "--message-format=json"],
            (Self::Rust, "format") => vec!["cargo", "fmt", "--all", "--", "--check"],
            (Self::Python, "test") if has("pytest.ini") => vec![
                "python3",
                "-m",
                "pytest",
                "-q",
                "--tb=short",
                "-p",
                "no:cacheprovider",
            ],
            (Self::Python, "test") if root.join("tests").is_dir() => {
                vec!["python3", "-m", "unittest", "discover", "-s", "tests", "-v"]
            }
            (Self::Python, "test") => vec!["python3", "-m", "unittest", "discover", "-v"],
            (Self::Python, "check" | "lint") => {
                vec!["ruff", "check", "--output-format=concise", "."]
            }
            (Self::Python, "format") => vec!["ruff", "format", "--check", "."],
            (Self::Go, "check" | "lint") => vec!["go", "vet", "./..."],
            (Self::Go, "build") => vec!["go", "build", "-o", "/tmp/strata-go-build/", "./..."],
            (Self::Go, "test") => vec!["go", "test", "-count=1", "-json", "./..."],
            (Self::Go, "format") => vec!["gofmt", "-l", "."],
            (Self::CMake, "test") => vec![
                "ctest",
                "--test-dir",
                "/tmp/strata-cmake",
                "--output-on-failure",
                "--no-tests=error",
            ],
            (Self::CMake, "check" | "build") => {
                vec!["cmake", "--build", "/tmp/strata-cmake", "-j", "2"]
            }
            (Self::Node, action) => {
                let manifest: Value =
                    serde_json::from_slice(&fs::read(root.join("package.json")).ok()?).ok()?;
                let manager = if has("pnpm-lock.yaml") {
                    "pnpm"
                } else if has("yarn.lock") {
                    "yarn"
                } else if has("bun.lock") || has("bun.lockb") {
                    "bun"
                } else {
                    "npm"
                };
                return match action {
                    "test" if manifest["scripts"]["test"].as_str().is_some() => {
                        Some(vec![manager, "run", "test"])
                    }
                    "test" => Some(vec!["node", "--test"]),
                    "check" if manifest["scripts"]["check"].as_str().is_some() => {
                        Some(vec![manager, "run", "check"])
                    }
                    "check" if manifest["scripts"]["typecheck"].as_str().is_some() => {
                        Some(vec![manager, "run", "typecheck"])
                    }
                    "build" if manifest["scripts"]["build"].as_str().is_some() => {
                        Some(vec![manager, "run", "build"])
                    }
                    "lint" if manifest["scripts"]["lint"].as_str().is_some() => {
                        Some(vec![manager, "run", "lint"])
                    }
                    "format" if manifest["scripts"]["format:check"].as_str().is_some() => {
                        Some(vec![manager, "run", "format:check"])
                    }
                    _ => None,
                };
            }
            _ => return None,
        };
        Some(args)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Report {
    pub ecosystem: String,
    pub action: String,
    pub status: String,
    pub tests_executed: Option<u64>,
    command: String,
    exit_code: Option<i64>,
    elapsed_ms: Option<u64>,
    diagnostics: String,
    output: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CheckSpec {
    #[serde(default = "root_directory")]
    pub cwd: String,
    pub ecosystem: Option<String>,
    pub actions: Vec<String>,
}

fn root_directory() -> String {
    ".".into()
}

pub(super) const CONFIG: &str = ".strata-checks.json";

pub(super) fn project_recipe(root: &Path) -> Result<Vec<CheckSpec>> {
    if !root.join(CONFIG).exists() {
        return Ok(vec![CheckSpec {
            cwd: root_directory(),
            ecosystem: None,
            actions: vec!["test".into()],
        }]);
    }
    let config = resolve_safe(root, CONFIG)?;
    ensure!(
        fs::metadata(&config)?.len() <= 16 * 1024,
        "{CONFIG} exceeds 16 KiB"
    );
    let checks: Vec<CheckSpec> =
        serde_json::from_slice(&fs::read(config)?).with_context(|| format!("invalid {CONFIG}"))?;
    ensure!(
        checks
            .iter()
            .map(|check| check.actions.len())
            .sum::<usize>()
            <= 12
            && checks
                .iter()
                .any(|check| check.actions.iter().any(|action| action == "test")),
        "{CONFIG} requires a test action and supports up to 12 actions"
    );
    for spec in &checks {
        ensure!(
            !spec.actions.is_empty(),
            "{CONFIG} has an empty actions list"
        );
        ensure!(
            spec.actions.iter().all(|action| matches!(
                action.as_str(),
                "test" | "check" | "build" | "lint" | "format"
            )),
            "{CONFIG} has an unknown action"
        );
        ensure!(
            spec.ecosystem
                .as_ref()
                .is_none_or(|name| Ecosystem::ALL.iter().any(|eco| eco.name() == name)),
            "{CONFIG} has an unknown ecosystem"
        );
        if spec.cwd != "." {
            ensure!(
                resolve_safe(root, &spec.cwd)?.is_dir(),
                "{CONFIG} expects a project directory"
            );
        }
    }
    Ok(checks)
}

impl Report {
    pub fn passed(&self) -> bool {
        self.status == "passed"
    }

    pub fn tests_passed(&self) -> bool {
        self.action == "test" && self.passed() && self.tests_executed.is_some_and(|n| n > 0)
    }
}

pub(super) fn run(
    root: &Path,
    cwd: &str,
    action: &str,
    requested: Option<&str>,
    execute: impl FnMut(&str) -> Result<String>,
) -> Result<Report> {
    let dir = if cwd == "." {
        root.to_path_buf()
    } else {
        resolve_safe(root, cwd)?
    };
    ensure!(dir.is_dir(), "not a project directory: {cwd}");
    ensure!(
        matches!(action, "test" | "check" | "build" | "lint" | "format"),
        "unknown check action {action:?}"
    );
    let candidates: Vec<_> = Ecosystem::ALL
        .into_iter()
        .filter(|eco| eco.detects(&dir))
        .collect();
    let eco = match requested {
        Some(name) => Ecosystem::ALL.into_iter().find(|eco| eco.name() == name),
        None => candidates.first().copied(),
    };
    let Some(eco) = eco else {
        let status = if requested.is_some() {
            "unknown_ecosystem"
        } else {
            "no_adapter"
        };
        return Ok(unavailable(
            action,
            "unknown",
            status,
            "No test adapter detected. Add a project test suite with a supported runner, or select its subdirectory.",
        ));
    };
    run_adapter(&dir, eco, action, execute)
}

fn unavailable(action: &str, ecosystem: &str, status: &str, details: &str) -> Report {
    Report {
        ecosystem: ecosystem.into(),
        action: action.into(),
        status: status.into(),
        tests_executed: None,
        command: String::new(),
        exit_code: None,
        elapsed_ms: None,
        diagnostics: details.into(),
        output: String::new(),
    }
}

fn run_adapter(
    root: &Path,
    eco: Ecosystem,
    action: &str,
    mut execute: impl FnMut(&str) -> Result<String>,
) -> Result<Report> {
    let Some(mut args) = eco.command(root, action) else {
        return Ok(unavailable(
            action,
            eco.name(),
            "unsupported_action",
            "No command configured for this action.",
        ));
    };
    if eco == Ecosystem::Rust
        && matches!(action, "test" | "check" | "build" | "lint")
        && root.join("Cargo.lock").is_file()
    {
        args.push("--locked");
    }
    let mut command = args.join(" ");
    if eco == Ecosystem::CMake {
        let setup = "cmake -S . -B /tmp/strata-cmake";
        let build = "cmake --build /tmp/strata-cmake -j 2";
        command = if action == "test" {
            format!("{setup} && {build} && {command}")
        } else {
            format!("{setup} && {command}")
        };
    }
    let raw = execute(&command).with_context(|| format!("could not run {command}"))?;
    let result: Value = serde_json::from_str(&raw).context("invalid result from check executor")?;
    let stdout = result["stdout"].as_str().unwrap_or_default();
    let stderr = result["stderr"].as_str().unwrap_or_default();
    let log = format!("{stdout}\n{stderr}");
    let exit_code = result["exit_code"].as_i64();
    let tests = (action == "test").then(|| count_tests(eco, &log)).flatten();
    let status = if result["timed_out"] == true {
        "timed_out"
    } else if exit_code == Some(127) {
        "missing_runtime"
    } else if action == "test" && eco == Ecosystem::Python && exit_code == Some(5) {
        "no_tests"
    } else if exit_code != Some(0) {
        "failed"
    } else if tests == Some(0) {
        "no_tests"
    } else if action == "test" && tests.is_none() {
        "unverified"
    } else if eco == Ecosystem::Go && action == "format" && !stdout.trim().is_empty() {
        "failed"
    } else {
        "passed"
    };
    Ok(Report {
        ecosystem: eco.name().into(),
        action: action.into(),
        status: status.into(),
        tests_executed: tests,
        command,
        exit_code,
        elapsed_ms: result["elapsed_ms"].as_u64(),
        diagnostics: diagnostics(root, &log),
        output: compact_log(&log, 2400),
    })
}

fn count_tests(eco: Ecosystem, log: &str) -> Option<u64> {
    let mut total = None;
    for line in log.lines().map(str::trim) {
        let found = match eco {
            Ecosystem::Rust => line
                .strip_prefix("test result: ")
                .and_then(|text| text.split_once(". "))
                .and_then(|(_, text)| text.split_whitespace().next())
                .and_then(|n| n.parse().ok()),
            Ecosystem::Node => line
                .strip_prefix("# pass ")
                .and_then(|n| n.trim().parse().ok())
                .or_else(|| {
                    line.strip_prefix("Tests:")
                        .or_else(|| line.strip_prefix("Tests "))
                        .and_then(|text| word_count(text, "passed"))
                }),
            Ecosystem::Python => line
                .strip_prefix("Ran ")
                .and_then(|text| text.split_whitespace().next())
                .and_then(|n| n.parse::<u64>().ok())
                .map(|count| count.saturating_sub(python_skips(log)))
                .or_else(|| {
                    line.contains(" in ")
                        .then(|| word_count(line, "passed"))
                        .flatten()
                }),
            Ecosystem::Go => {
                if let Ok(event) = serde_json::from_str::<Value>(line) {
                    if event["Action"] == "pass" && event["Test"].is_string() {
                        Some(1)
                    } else if event["Action"] == "pass" || event["Action"] == "skip" {
                        Some(0)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            Ecosystem::CMake => {
                line.split_once("tests failed out of ")
                    .and_then(|(before, after)| {
                        let failed = before.split_whitespace().last()?.parse::<u64>().ok()?;
                        after.trim().parse::<u64>().ok()?.checked_sub(failed)
                    })
            }
        };
        if let Some(count) = found {
            total = Some(total.unwrap_or(0u64).saturating_add(count));
        }
    }
    total
}

fn word_count(text: &str, label: &str) -> Option<u64> {
    let mut words = text.split_whitespace();
    let mut previous = words.next()?;
    for word in words {
        if word.trim_end_matches(',') == label {
            return previous.parse().ok();
        }
        previous = word;
    }
    None
}

fn python_skips(log: &str) -> u64 {
    log.lines()
        .find_map(|line| {
            let suffix = line.trim().strip_prefix("OK (")?;
            Some(
                ["skipped=", "expected failures=", "unexpected successes="]
                    .into_iter()
                    .filter_map(|key| {
                        suffix
                            .split_once(key)?
                            .1
                            .split([',', ')'])
                            .next()?
                            .trim()
                            .parse::<u64>()
                            .ok()
                    })
                    .sum(),
            )
        })
        .unwrap_or(0)
}

fn diagnostics(root: &Path, log: &str) -> String {
    let mut items = Vec::new();
    for line in log.lines().map(str::trim) {
        let rust = serde_json::from_str::<Value>(line).ok();
        let loc = rust
            .as_ref()
            .and_then(|record| {
                let message = &record["message"];
                let level = message["level"].as_str()?;
                if !matches!(level, "error" | "warning") {
                    return None;
                }
                let span = message["spans"]
                    .as_array()?
                    .iter()
                    .find(|span| span["is_primary"] == true)?;
                Some((
                    span["file_name"].as_str()?,
                    span["line_start"].as_u64()? as usize,
                    message["message"].as_str()?,
                ))
            })
            .or_else(|| diagnostic_location(line));
        let Some((path, row, message)) = loc else {
            continue;
        };
        let relative = path
            .strip_prefix("/workspace/")
            .or_else(|| {
                Path::new(path)
                    .strip_prefix(root)
                    .ok()
                    .and_then(Path::to_str)
            })
            .unwrap_or(path);
        let item = format!("{relative}:{row}: {}", shorten(message.trim(), 180));
        if items
            .iter()
            .any(|existing: &String| existing.starts_with(&item))
        {
            continue;
        }
        let snippet = resolve_safe(root, relative)
            .ok()
            .filter(|path| fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() <= 256 * 1024))
            .and_then(|path| fs::read_to_string(path).ok())
            .map(|text| {
                text.lines()
                    .enumerate()
                    .skip(row.saturating_sub(2))
                    .take(3)
                    .map(|(idx, line)| format!("\n  {} | {}", idx + 1, shorten(line, 140)))
                    .collect::<String>()
            })
            .unwrap_or_default();
        items.push(item + &snippet);
        if items.len() == 4 {
            break;
        }
    }
    items.join("\n")
}

fn diagnostic_location(line: &str) -> Option<(&str, usize, &str)> {
    if let Some(trace) = line.strip_prefix("File \"") {
        let (path, tail) = trace.split_once("\", line ")?;
        let (row, message) = tail.split_once(',').unwrap_or((tail, "Python traceback"));
        return Some((path, row.parse().ok()?, message));
    }
    let (path, rest) = line.split_once(':')?;
    if !path.contains('.') || path.chars().any(char::is_whitespace) {
        return None;
    }
    let (row, message) = rest.split_once(':')?;
    Some((path, row.parse().ok()?, message))
}

pub(super) fn compact_log(log: &str, max_chars: usize) -> String {
    if log.chars().count() <= max_chars {
        return log.trim().to_string();
    }
    let tail: String = log
        .chars()
        .rev()
        .take(max_chars / 2)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("{}\n…\n{}", shorten(log, max_chars / 2), tail.trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn counts_tests_and_excludes_skips() {
        assert_eq!(
            count_tests(
                Ecosystem::Rust,
                "test result: ok. 2 passed; 0 failed; 3 ignored"
            ),
            Some(2)
        );
        assert_eq!(
            count_tests(Ecosystem::Node, "# tests 4\n# pass 0\n# skipped 4"),
            Some(0)
        );
        assert_eq!(
            count_tests(Ecosystem::Node, "Tests: 1 skipped, 2 passed, 3 total"),
            Some(2)
        );
        assert_eq!(
            count_tests(Ecosystem::Python, "Ran 4 tests in 0.1s\n\nOK (skipped=3)"),
            Some(1)
        );
        assert_eq!(
            count_tests(Ecosystem::Python, "=== 2 passed, 1 skipped in 0.1s ==="),
            Some(2)
        );
        assert_eq!(
            count_tests(
                Ecosystem::Go,
                r#"{"Action":"pass","Test":"TestFoo"}
{"Action":"skip","Test":"TestBar"}
{"Action":"pass","Package":"app"}"#
            ),
            Some(1)
        );
        assert_eq!(
            count_tests(
                Ecosystem::CMake,
                "100% tests passed, 0 tests failed out of 2"
            ),
            Some(2)
        );
    }

    #[test]
    fn successful_exit_does_not_count_as_qualified_tests() {
        let root = std::env::temp_dir();
        for (output, expected) in [
            ("Script reached its end", "unverified"),
            ("Ran 0 tests in 0.000s\nOK", "no_tests"),
            ("Ran 1 test in 0.001s\nOK", "passed"),
        ] {
            let report = run_adapter(&root, Ecosystem::Python, "test", |_| {
                Ok(json!({"exit_code": 0, "stderr": output}).to_string())
            })
            .unwrap();
            assert_eq!(report.status, expected);
            assert_eq!(report.tests_passed(), expected == "passed");
        }
    }
}
