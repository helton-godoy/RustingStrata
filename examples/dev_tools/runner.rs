//! Executor isolado de subprocessos e ferramentas de verificação (`check`),
//! depuração (`debug`), dependências (`deps`), terminal seguro (`exec`) e `scaffold`.

use crate::dev_tools::context::{compact_output, format_snippet};
use crate::dev_tools::ecosystems::{
    CheckAction, CommandSpec, DepOp, Diagnostic, detect_adapter, parse_generic_diagnostics,
    scaffold_files, suggest_hint,
};
use crate::dev_tools::history::HistoryManager;
use crate::dev_tools::security::{CommandGuard, DevPolicy, PathGuard, ResourceLimits};
use crate::dev_tools::symbols::extract_symbols;
use anyhow::{Context, Result, bail};
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::process::CommandExt;

pub struct RunOutcome {
    pub success: bool,
    pub exit_code: i32,
    pub timed_out: bool,
    pub flooded: bool,
    pub elapsed_ms: u128,
    pub stdout: String,
    pub stderr: String,
}

/// Executa um `CommandSpec` confinado ao diretório `cwd`, em process group isolado (Unix),
/// com limite de tempo, teto de threads de build e proteção streaming contra flood de saída.
pub fn run_command_spec(
    cwd: &Path,
    spec: &CommandSpec,
    limits: &ResourceLimits,
    timeout_override_secs: Option<u64>,
) -> Result<RunOutcome> {
    let mut cmd = Command::new(&spec.program);
    cmd.args(&spec.args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        // Ambiente limpo e econômico para não competir com a inferência local nem poluir logs com ANSI.
        .env("NO_COLOR", "1")
        .env("CLICOLOR", "0")
        .env("CARGO_TERM_COLOR", "never")
        .env("TERM", "dumb")
        .env("CI", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("CARGO_BUILD_JOBS", limits.max_jobs.to_string())
        .env("RAYON_NUM_THREADS", limits.max_jobs.to_string())
        .env("OMP_NUM_THREADS", limits.max_jobs.to_string());

    for (k, v) in &spec.extra_env {
        cmd.env(k, v);
    }

    #[cfg(unix)]
    {
        // Coloca o subprocesso no próprio grupo de processos (`pgid == pid`) para matar toda a árvore em timeout.
        cmd.process_group(0);
    }

    let t0 = Instant::now();
    let mut child = cmd
        .spawn()
        .with_context(|| format!("falha ao iniciar `{}`", spec.program))?;
    let pid = child.id();

    let stdout_pipe = child.stdout.take().unwrap();
    let stderr_pipe = child.stderr.take().unwrap();
    let flood_flag = Arc::new(AtomicBool::new(false));

    let out_reader = spawn_capped_reader(
        stdout_pipe,
        limits.max_capture_bytes,
        limits.max_flood_bytes,
        flood_flag.clone(),
    );
    let err_reader = spawn_capped_reader(
        stderr_pipe,
        limits.max_capture_bytes,
        limits.max_flood_bytes,
        flood_flag.clone(),
    );

    let timeout = Duration::from_secs(timeout_override_secs.unwrap_or(limits.timeout_secs).max(1));
    let mut timed_out = false;
    let mut flooded = false;

    let status = loop {
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if flood_flag.load(Ordering::Relaxed) {
            flooded = true;
            kill_tree(pid, &mut child);
            break child.wait()?;
        }
        if t0.elapsed() >= timeout {
            timed_out = true;
            kill_tree(pid, &mut child);
            break child.wait()?;
        }
        std::thread::sleep(Duration::from_millis(20));
    };

    let stdout = out_reader.join().unwrap_or_default();
    let stderr = err_reader.join().unwrap_or_default();
    flooded = flooded || flood_flag.load(Ordering::Relaxed);
    let exit_code = status.code().unwrap_or(if timed_out || flooded { 124 } else { 1 });

    Ok(RunOutcome {
        success: status.success() && !timed_out && !flooded,
        exit_code,
        timed_out,
        flooded,
        elapsed_ms: t0.elapsed().as_millis(),
        stdout,
        stderr,
    })
}

fn spawn_capped_reader<R: Read + Send + 'static>(
    mut reader: R,
    cap_bytes: usize,
    flood_bytes: usize,
    flood_flag: Arc<AtomicBool>,
) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let mut buf = Vec::with_capacity(cap_bytes.min(16384));
        let mut chunk = [0u8; 4096];
        let mut total = 0usize;
        loop {
            match reader.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    total += n;
                    if buf.len() < cap_bytes {
                        let take = (cap_bytes - buf.len()).min(n);
                        buf.extend_from_slice(&chunk[..take]);
                    }
                    if total >= flood_bytes {
                        flood_flag.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            }
        }
        String::from_utf8_lossy(&buf).to_string()
    })
}

fn kill_tree(pid: u32, child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        let _ = Command::new("kill")
            .args(["-KILL", &format!("-{pid}")])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
}

/// `check`: pipeline zero-config (`check`, `build`, `test`, `lint`, `format`, `run`)
/// que parseia os erros e já embute snippets de código + dicas de correção.
pub fn tool_check(
    guard: &PathGuard,
    limits: &ResourceLimits,
    policy: DevPolicy,
    action_str: &str,
    target: Option<&str>,
    eco_override: Option<&str>,
) -> Result<String> {
    anyhow::ensure!(policy.can_exec(), "execução bloqueada: ambiente está em política readonly");
    let action = CheckAction::parse(action_str)?;
    let adapter = detect_adapter(guard.root(), eco_override);
    let Some(spec) = adapter.command_for(guard.root(), action, target, limits.max_jobs) else {
        bail!(
            "nenhum comando padrão de `{}` encontrado para o ecossistema `{}`. Use `exec` ou `scaffold`.",
            action.as_str(),
            adapter.id()
        );
    };

    let res = run_command_spec(guard.root(), &spec, limits, None)?;
    Ok(format_check_report(
        guard.root(),
        adapter.id(),
        action.as_str(),
        &spec.display,
        &res,
        &adapter.parse_diagnostics(guard.root(), &res.stdout, &res.stderr),
        limits.max_output_bytes,
    ))
}

/// `debug`: executa um teste/alvo focado com diagnósticos verbosos OU analisa um erro/traceback
/// correlacionando automaticamente arquivos, símbolos, snippets e mudanças recentes.
pub fn tool_debug(
    guard: &PathGuard,
    limits: &ResourceLimits,
    policy: DevPolicy,
    history: &HistoryManager,
    target: Option<&str>,
    error_text: Option<&str>,
    eco_override: Option<&str>,
) -> Result<String> {
    let adapter = detect_adapter(guard.root(), eco_override);
    let mut out = String::new();

    if let Some(err_blob) = error_text.filter(|s| !s.trim().is_empty()) {
        let mut diags = adapter.parse_diagnostics(guard.root(), err_blob, "");
        if diags.is_empty() {
            diags = parse_generic_diagnostics(guard.root(), err_blob, "");
        }
        out.push_str(&format!("DEBUG ANALYSIS (eco={})\n", adapter.id()));
        if diags.is_empty() {
            out.push_str("Nenhuma localização `arquivo:linha` identificada no texto. Dica: ");
            out.push_str(
                suggest_hint(err_blob, adapter.id())
                    .unwrap_or("use `code_search` com o nome da função/mensagem principal."),
            );
            out.push('\n');
        } else {
            append_enriched_diagnostics(guard.root(), adapter.id(), &diags, 5, true, &mut out);
        }
    } else {
        anyhow::ensure!(policy.can_exec(), "execução de teste de depuração bloqueada em política readonly");
        let Some(spec) = adapter.debug_test_command(guard.root(), target, limits.max_jobs) else {
            bail!(
                "ecossistema `{}` sem comando de teste para debug; passe `error_text` para análise estática.",
                adapter.id()
            );
        };
        let res = run_command_spec(guard.root(), &spec, limits, None)?;
        let diags = adapter.parse_diagnostics(guard.root(), &res.stdout, &res.stderr);
        out.push_str(&format_check_report(
            guard.root(),
            adapter.id(),
            "debug-test",
            &spec.display,
            &res,
            &diags,
            (limits.max_output_bytes * 75) / 100,
        ));
        out.push('\n');
    }

    let changed = history.recent_changed_files();
    if !changed.is_empty() {
        out.push_str(&format!(
            "ARQUIVOS ALTERADOS RECENTEMENTE: {}\n",
            changed.iter().take(8).cloned().collect::<Vec<_>>().join(", ")
        ));
        out.push_str("Se a regressão veio da última edição, você pode reverter com `history(action=\"undo\")`.\n");
    }

    Ok(compact_output(&out, limits.max_output_bytes))
}

/// `deps`: lista, adiciona ou remove dependências usando o gerenciador nativo do projeto.
pub fn tool_deps(
    guard: &PathGuard,
    limits: &ResourceLimits,
    policy: DevPolicy,
    action: &str,
    package: Option<&str>,
    dev: bool,
    eco_override: Option<&str>,
) -> Result<String> {
    let adapter = detect_adapter(guard.root(), eco_override);
    match action.trim().to_ascii_lowercase().as_str() {
        "list" | "ls" => {
            let list = adapter.deps_list(guard.root())?;
            Ok(compact_output(
                &format!("DEPS ({}):\n{list}", adapter.id()),
                limits.max_output_bytes,
            ))
        }
        "add" | "install" => {
            anyhow::ensure!(policy.can_write(), "instalação de dependências bloqueada em política readonly");
            let pkg = CommandGuard::validate_package_name(
                package.context("informe `package` para adicionar")?,
            )?;
            let spec = adapter.deps_cmd(guard.root(), DepOp::Add, &pkg, dev)?;
            let res = run_command_spec(guard.root(), &spec, limits, Some(limits.timeout_secs.max(90)))?;
            let status = if res.success { "OK" } else { "FAIL" };
            let tail = compact_output(&format!("{}\n{}", res.stdout, res.stderr), limits.max_output_bytes / 2);
            Ok(compact_output(
                &format!(
                    "DEPS ADD {pkg}: {status} (exit={}, {:.1}s)\nCMD: {}\n{tail}",
                    res.exit_code,
                    res.elapsed_ms as f64 / 1000.0,
                    spec.display
                ),
                limits.max_output_bytes,
            ))
        }
        "remove" | "rm" | "uninstall" => {
            anyhow::ensure!(policy.can_write(), "remoção de dependências bloqueada em política readonly");
            let pkg = CommandGuard::validate_package_name(
                package.context("informe `package` para remover")?,
            )?;
            let spec = adapter.deps_cmd(guard.root(), DepOp::Remove, &pkg, dev)?;
            let res = run_command_spec(guard.root(), &spec, limits, None)?;
            let status = if res.success { "OK" } else { "FAIL" };
            let tail = compact_output(&format!("{}\n{}", res.stdout, res.stderr), limits.max_output_bytes / 2);
            Ok(compact_output(
                &format!(
                    "DEPS REMOVE {pkg}: {status} (exit={}, {:.1}s)\nCMD: {}\n{tail}",
                    res.exit_code,
                    res.elapsed_ms as f64 / 1000.0,
                    spec.display
                ),
                limits.max_output_bytes,
            ))
        }
        other => bail!("ação inválida em `deps`: {other:?}. Use list, add ou remove."),
    }
}

/// `exec`: terminal controlado dentro do workspace com validação de segurança e compactação.
pub fn tool_exec(
    guard: &PathGuard,
    limits: &ResourceLimits,
    policy: DevPolicy,
    command: &str,
    cwd: Option<&str>,
    timeout_secs: Option<u64>,
) -> Result<String> {
    CommandGuard::check_exec(policy, command)?;
    let dir = guard.resolve(cwd.unwrap_or("."), true)?;
    anyhow::ensure!(dir.is_dir(), "cwd não é um diretório: {}", guard.rel_display(&dir));

    let spec = if cfg!(windows) {
        CommandSpec::new("cmd", vec!["/C".into(), command.to_string()])
    } else {
        CommandSpec::new("sh", vec!["-c".into(), command.to_string()])
    };
    let eff_timeout = timeout_secs
        .unwrap_or(limits.exec_timeout_secs)
        .clamp(1, limits.timeout_secs.max(limits.exec_timeout_secs));
    let res = run_command_spec(&dir, &spec, limits, Some(eff_timeout))?;

    let status = if res.flooded {
        "ABORTED (excesso de saída / possível loop infinito)"
    } else if res.timed_out {
        "TIMEOUT"
    } else if res.success {
        "OK"
    } else {
        "FAIL"
    };
    let combined = match (res.stdout.trim().is_empty(), res.stderr.trim().is_empty()) {
        (true, true) => "(sem saída)".to_string(),
        (false, true) => res.stdout.clone(),
        (true, false) => res.stderr.clone(),
        (false, false) => format!("{}\n--- stderr ---\n{}", res.stdout.trim_end(), res.stderr.trim_start()),
    };
    let body = compact_output(&combined, limits.max_output_bytes.saturating_sub(180));
    Ok(format!(
        "EXEC {status} (exit={}, {:.2}s, cwd={})\n{body}",
        res.exit_code,
        res.elapsed_ms as f64 / 1000.0,
        guard.rel_display(&dir)
    ))
}

/// `scaffold`: cria estrutura inicial pronta para compilar e testar em 1 chamada.
pub fn tool_scaffold(
    guard: &PathGuard,
    history: &HistoryManager,
    policy: DevPolicy,
    template: &str,
    name: &str,
    subdir: Option<&str>,
    overwrite: bool,
) -> Result<String> {
    anyhow::ensure!(policy.can_write(), "scaffold bloqueado: ambiente está em política readonly");
    let base = guard.resolve(subdir.unwrap_or("."), false)?;
    let files = scaffold_files(template, name)?;
    let mut targets = Vec::new();
    for (rel, _) in &files {
        let dest = base.join(rel);
        let rel_full = guard.rel_display(&dest);
        let checked = guard.resolve(&rel_full, false)?;
        if checked.exists() && !overwrite {
            bail!(
                "arquivo já existe: {rel_full}. Passe `overwrite: true` ou escolha outro `subdir`."
            );
        }
        targets.push(checked);
    }
    let snap_id = history.record_before_edit(guard, &format!("scaffold {template}/{name}"), &targets)?;
    let mut created = Vec::new();
    for (dest, (_, content)) in targets.iter().zip(&files) {
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(dest, content)?;
        created.push(guard.rel_display(dest));
    }
    Ok(format!(
        "SCAFFOLD OK ({template}, projeto={name}, snapshot #{snap_id})\nARQUIVOS CRIADOS:\n  {}\nPRÓXIMO PASSO: execute `check(action=\"test\")` para validar o ambiente.",
        created.join("\n  ")
    ))
}

fn format_check_report(
    root: &Path,
    eco_id: &str,
    action: &str,
    cmd_display: &str,
    res: &RunOutcome,
    diags: &[Diagnostic],
    max_bytes: usize,
) -> String {
    let status = if res.flooded {
        "ABORTED (loop infinito / excesso de saída)"
    } else if res.timed_out {
        "TIMEOUT"
    } else if res.success {
        "PASS"
    } else {
        "FAIL"
    };
    let n_err = diags.iter().filter(|d| d.severity == "error").count();
    let n_warn = diags.iter().filter(|d| d.severity == "warning").count();

    let mut out = format!(
        "STATUS: {status} (action={action}, eco={eco_id}, exit={}, {:.2}s)\nCMD: {cmd_display}\n",
        res.exit_code,
        res.elapsed_ms as f64 / 1000.0
    );

    if res.success {
        if n_warn > 0 {
            out.push_str(&format!("AVISOS: {n_warn}\n"));
            append_enriched_diagnostics(root, eco_id, diags, 3, false, &mut out);
        } else {
            // Mostra apenas o sumário compacto de saída (ex.: `test result: ok. 5 passed`).
            let summary_lines: Vec<&str> = res
                .stdout
                .lines()
                .chain(res.stderr.lines())
                .map(str::trim)
                .filter(|l| {
                    !l.is_empty()
                        && !l.starts_with('{')
                        && (l.contains("passed")
                            || l.contains("PASS")
                            || l.contains("OK")
                            || l.contains("Ran ")
                            || l.starts_with("test "))
                })
                .take(10)
                .collect();
            if !summary_lines.is_empty() {
                out.push_str("RESUMO:\n  ");
                out.push_str(&summary_lines.join("\n  "));
                out.push('\n');
            } else if !res.stdout.trim().is_empty() && !res.stdout.trim_start().starts_with('{') {
                out.push_str(&compact_output(&res.stdout, max_bytes / 2));
                out.push('\n');
            }
        }
        return compact_output(&out, max_bytes);
    }

    // Em caso de falha: prioriza diagnósticos estruturados COM snippet de código já embutido!
    if !diags.is_empty() {
        out.push_str(&format!("DIAGNÓSTICOS: {n_err} erro(s), {n_warn} aviso(s)\n"));
        append_enriched_diagnostics(root, eco_id, diags, 5, true, &mut out);
    } else {
        let raw = if res.stderr.trim().is_empty() {
            &res.stdout
        } else if res.stdout.trim().is_empty() {
            &res.stderr
        } else {
            &format!("{}\n--- stderr ---\n{}", res.stdout.trim_end(), res.stderr.trim_start())
        };
        out.push_str("SAÍDA:\n");
        out.push_str(&compact_output(raw, max_bytes.saturating_sub(240)));
        out.push('\n');
        if let Some(hint) = suggest_hint(raw, eco_id) {
            out.push_str(&format!("DICA: {hint}\n"));
        }
    }
    compact_output(&out, max_bytes)
}

fn append_enriched_diagnostics(
    root: &Path,
    eco_id: &str,
    diags: &[Diagnostic],
    max_items: usize,
    include_snippets: bool,
    out: &mut String,
) {
    // Erros vêm antes de avisos.
    let mut ordered: Vec<&Diagnostic> = diags.iter().filter(|d| d.severity == "error").collect();
    if ordered.is_empty() {
        ordered.extend(diags.iter());
    } else {
        ordered.extend(diags.iter().filter(|d| d.severity != "error"));
    }

    for (idx, d) in ordered.iter().take(max_items).enumerate() {
        let loc = match (&d.file, d.line, d.col) {
            (Some(f), Some(l), Some(c)) => format!("{f}:{l}:{c}"),
            (Some(f), Some(l), None) => format!("{f}:{l}"),
            (Some(f), None, _) => f.clone(),
            _ => "(sem arquivo)".into(),
        };
        let code = d
            .code
            .as_deref()
            .map(|c| format!(" [{c}]"))
            .unwrap_or_default();
        out.push_str(&format!(
            "\n[{}] {}{} {} — {}\n",
            idx + 1,
            d.severity.to_ascii_uppercase(),
            code,
            loc,
            d.message
        ));
        if let Some(sug) = &d.suggestion {
            out.push_str(&format!("  sugestão: {sug}\n"));
        }
        if let Some(hint) = suggest_hint(&d.message, eco_id) {
            out.push_str(&format!("  dica: {hint}\n"));
        }
        if include_snippets {
            if let (Some(file), Some(line)) = (&d.file, d.line) {
                let full = root.join(file);
                if let Ok(content) = std::fs::read_to_string(&full) {
                    // Indica qual símbolo contém a linha do erro (ajuda modelos pequenos a se localizar).
                    let syms = extract_symbols(&full, &content);
                    if let Some(sym) = syms
                        .iter()
                        .filter(|s| s.start_line <= line && line <= s.end_line)
                        .min_by_key(|s| s.end_line - s.start_line)
                    {
                        out.push_str(&format!("  em {} `{}` (L{}-L{}):\n", sym.kind, sym.name, sym.start_line, sym.end_line));
                    }
                    out.push_str(&format_snippet(&content, line, 3));
                }
            }
        }
    }
    if ordered.len() > max_items {
        out.push_str(&format!(
            "\n... (+{} diagnósticos omitidos; corrija os primeiros e re-execute `check`)\n",
            ordered.len() - max_items
        ));
    }
}
