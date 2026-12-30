//! Adaptadores extensíveis por linguagem/ecossistema (`EcosystemAdapter`).
//! Automatiza detecção de stack, comandos de build/test/lint/deps, parsing estruturado de erros
//! com dicas acionáveis e scaffolding inicial de projetos.

use anyhow::{Result, bail};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Ações de alto nível suportadas por `check` (evita que modelos pequenos precisem decorar flags).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckAction {
    Check,
    Build,
    Test,
    Lint,
    Format,
    Run,
}

impl CheckAction {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "check" | "typecheck" | "syntax" => Ok(Self::Check),
            "build" | "compile" => Ok(Self::Build),
            "test" | "tests" => Ok(Self::Test),
            "lint" | "clippy" => Ok(Self::Lint),
            "format" | "fmt" => Ok(Self::Format),
            "run" | "start" => Ok(Self::Run),
            other => bail!("ação inválida {other:?}: use check, build, test, lint, format ou run"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Check => "check",
            Self::Build => "build",
            Self::Test => "test",
            Self::Lint => "lint",
            Self::Format => "format",
            Self::Run => "run",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepOp {
    Add,
    Remove,
}

/// Especificação portátil de comando sem depender de shell intermediário quando não necessário.
#[derive(Clone, Debug)]
pub struct CommandSpec {
    pub program: String,
    pub args: Vec<String>,
    pub extra_env: Vec<(String, String)>,
    pub display: String,
}

impl CommandSpec {
    pub fn new(program: impl Into<String>, args: Vec<String>) -> Self {
        let program = program.into();
        let display = if args.is_empty() {
            program.clone()
        } else {
            format!("{program} {}", args.join(" "))
        };
        Self {
            program,
            args,
            extra_env: Vec::new(),
            display,
        }
    }
}

/// Diagnóstico estruturado pronto para ser enriquecido com snippet de código ±N linhas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub severity: &'static str,
    pub file: Option<String>,
    pub line: Option<usize>,
    pub col: Option<usize>,
    pub code: Option<String>,
    pub message: String,
    pub suggestion: Option<String>,
}

/// Interface extensível: adicionar uma nova linguagem/framework exige apenas implementar esta trait
/// e registrá-la em `all_adapters()`.
pub trait EcosystemAdapter: Send + Sync {
    fn id(&self) -> &'static str;
    fn detect(&self, root: &Path) -> bool;
    fn summary(&self, root: &Path) -> String;
    fn command_for(&self, root: &Path, action: CheckAction, target: Option<&str>, max_jobs: usize) -> Option<CommandSpec>;
    fn debug_test_command(&self, root: &Path, target: Option<&str>, max_jobs: usize) -> Option<CommandSpec> {
        self.command_for(root, CheckAction::Test, target, max_jobs)
    }
    fn quick_syntax_cmd(&self, root: &Path, file: &Path) -> Option<CommandSpec>;
    fn parse_diagnostics(&self, root: &Path, stdout: &str, stderr: &str) -> Vec<Diagnostic>;
    fn deps_list(&self, root: &Path) -> Result<String>;
    fn deps_cmd(&self, root: &Path, op: DepOp, pkg: &str, dev: bool) -> Result<CommandSpec>;
}

/// Registro central de adaptadores (ordem de prioridade para projetos híbridos).
pub fn all_adapters() -> Vec<Box<dyn EcosystemAdapter>> {
    vec![
        Box::new(RustAdapter),
        Box::new(NodeAdapter),
        Box::new(PythonAdapter),
        Box::new(GoAdapter),
        Box::new(CppAdapter),
        Box::new(GenericAdapter),
    ]
}

/// Detecta o adaptador principal do workspace (ou escolhe explicitamente por nome).
pub fn detect_adapter(root: &Path, override_id: Option<&str>) -> Box<dyn EcosystemAdapter> {
    let adapters = all_adapters();
    if let Some(wanted) = override_id {
        let w = wanted.trim().to_ascii_lowercase();
        for a in adapters {
            if a.id() == w {
                return a;
            }
        }
        return Box::new(GenericAdapter);
    }
    for a in adapters {
        if a.id() != "generic" && a.detect(root) {
            return a;
        }
    }
    Box::new(GenericAdapter)
}

/// Lista todos os ecossistemas presentes no workspace (útil em monorepos).
pub fn detect_all_summaries(root: &Path) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for a in all_adapters() {
        if a.id() != "generic" && a.detect(root) {
            out.push((a.id().to_string(), a.summary(root)));
        }
    }
    if out.is_empty() {
        let g = GenericAdapter;
        out.push((g.id().to_string(), g.summary(root)));
    }
    out
}

/// Gera uma dica curta e acionável com base na mensagem de erro para guiar modelos pequenos (2B+).
pub fn suggest_hint(msg: &str, eco_id: &str) -> Option<&'static str> {
    let l = msg.to_ascii_lowercase();
    if l.contains("modulenotfounderror") || l.contains("no module named") || l.contains("cannot find module") {
        return Some("módulo/pacote ausente: verifique o import ou instale com `deps(action=\"add\")`.");
    }
    if l.contains("unresolved import") || l.contains("use of undeclared crate") || l.contains("cannot find crate") {
        return Some("crate ou símbolo não importado: verifique `use` ou adicione a dependência via `deps(action=\"add\")`.");
    }
    if l.contains("cannot borrow") || l.contains("borrow of moved value") || l.contains("does not live long enough") {
        return Some("conflito de ownership/borrow em Rust: reordene o empréstimo, passe por referência ou clone o valor.");
    }
    if l.contains("mismatched types") || l.contains("is not assignable to type") || l.contains("typeerror") {
        return Some("incompatibilidade de tipos: confira assinatura da função e conversões na linha destacada.");
    }
    if l.contains("syntaxerror") || l.contains("unexpected token") || l.contains("expected `;`") || l.contains("expected one of") {
        return Some("erro de sintaxe: verifique delimitadores `{}[]()`, vírgulas ou ponto-e-vírgula na linha destacada ou anterior.");
    }
    if l.contains("indentationerror") {
        return Some("erro de indentação em Python: padronize espaços (4 espaços) no bloco indicado.");
    }
    if l.contains("assertionerror") || l.contains("assertion `left == right` failed") || l.contains("panicked at") {
        return Some("falha de asserção em teste: compare o valor esperado vs obtido e revise a lógica da função testada.");
    }
    if l.contains("not found in this scope") || l.contains("nameerror") || l.contains("is not defined") {
        return Some("identificador fora de escopo ou digitado incorretamente: use `code_search` para localizar a definição exata.");
    }
    if eco_id == "rust" && l.contains("trait bound") {
        return Some("trait não implementada para o tipo: adicione `#[derive(...)]`, `use` da trait ou ajuste o tipo.");
    }
    None
}

// ---------------------------------------------------------------------------
// 1. Rust / Cargo
// ---------------------------------------------------------------------------

struct RustAdapter;

impl EcosystemAdapter for RustAdapter {
    fn id(&self) -> &'static str {
        "rust"
    }

    fn detect(&self, root: &Path) -> bool {
        root.join("Cargo.toml").is_file()
    }

    fn summary(&self, root: &Path) -> String {
        let text = std::fs::read_to_string(root.join("Cargo.toml")).unwrap_or_default();
        let name = extract_toml_field(&text, "name").unwrap_or_else(|| "cargo".to_string());
        let edition = extract_toml_field(&text, "edition").unwrap_or_else(|| "?".to_string());
        format!("rust (crate={name}, edition={edition}, Cargo.toml)")
    }

    fn command_for(&self, _root: &Path, action: CheckAction, target: Option<&str>, max_jobs: usize) -> Option<CommandSpec> {
        let j = max_jobs.max(1).to_string();
        let mut args: Vec<String> = match action {
            CheckAction::Check => vec!["check", "--message-format=json", "--color=never", "-j", &j],
            CheckAction::Build => vec!["build", "--message-format=json", "--color=never", "-j", &j],
            CheckAction::Test => vec!["test", "--color=never", "-j", &j],
            CheckAction::Lint => vec!["clippy", "--message-format=json", "--color=never", "-j", &j],
            CheckAction::Format => vec!["fmt", "--check"],
            CheckAction::Run => vec!["run", "--color=never", "-j", &j],
        }
        .into_iter()
        .map(String::from)
        .collect();
        if let Some(t) = target.filter(|t| !t.trim().is_empty()) {
            match action {
                CheckAction::Test => {
                    args.push(t.trim().to_string());
                    args.push("--".into());
                    args.push("--nocapture".into());
                }
                CheckAction::Run => {
                    args.push("--".into());
                    args.extend(t.split_whitespace().map(String::from));
                }
                _ => {
                    args.push("-p".into());
                    args.push(t.trim().to_string());
                }
            }
        }
        Some(CommandSpec::new("cargo", args))
    }

    fn debug_test_command(&self, _root: &Path, target: Option<&str>, max_jobs: usize) -> Option<CommandSpec> {
        let j = max_jobs.max(1).to_string();
        let mut args = vec!["test".into(), "--color=never".into(), "-j".into(), j];
        if let Some(t) = target.filter(|t| !t.trim().is_empty()) {
            args.push(t.trim().to_string());
        }
        args.extend(["--".into(), "--nocapture".into(), "--test-threads=1".into()]);
        let mut spec = CommandSpec::new("cargo", args);
        spec.extra_env.push(("RUST_BACKTRACE".into(), "1".into()));
        Some(spec)
    }

    fn quick_syntax_cmd(&self, root: &Path, file: &Path) -> Option<CommandSpec> {
        if file.extension().and_then(|e| e.to_str()) != Some("rs") {
            return None;
        }
        if root.join("Cargo.toml").is_file() {
            return Some(CommandSpec::new(
                "cargo",
                vec![
                    "check".into(),
                    "--message-format=json".into(),
                    "--color=never".into(),
                    "-j".into(),
                    "2".into(),
                ],
            ));
        }
        None
    }

    fn parse_diagnostics(&self, root: &Path, stdout: &str, stderr: &str) -> Vec<Diagnostic> {
        let mut out = Vec::new();
        // 1) Tenta JSON nativo do `cargo --message-format=json`.
        for line in stdout.lines() {
            let trimmed = line.trim();
            if !trimmed.starts_with('{') {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            if v["reason"].as_str() != Some("compiler-message") {
                continue;
            }
            let msg = &v["message"];
            let level = msg["level"].as_str().unwrap_or("note");
            if !matches!(level, "error" | "warning") {
                continue;
            }
            let text = msg["message"].as_str().unwrap_or("").trim().to_string();
            if text.is_empty() || text.starts_with("aborting due to") || text.starts_with("could not compile") {
                continue;
            }
            let code = msg["code"]["code"].as_str().map(String::from);
            let spans = msg["spans"].as_array();
            let primary = spans
                .and_then(|arr| arr.iter().find(|s| s["is_primary"] == true).or_else(|| arr.first()));
            let file = primary
                .and_then(|s| s["file_name"].as_str())
                .map(|f| relativize(root, f));
            let line_num = primary.and_then(|s| s["line_start"].as_u64()).map(|n| n as usize);
            let col = primary.and_then(|s| s["column_start"].as_u64()).map(|n| n as usize);
            let suggestion = primary
                .and_then(|s| s["suggested_replacement"].as_str())
                .filter(|s| !s.is_empty())
                .map(|s| format!("substituir por `{s}`"))
                .or_else(|| {
                    msg["children"]
                        .as_array()
                        .and_then(|ch| {
                            ch.iter()
                                .find(|c| c["level"].as_str() == Some("help"))
                                .and_then(|c| c["message"].as_str())
                                .map(String::from)
                        })
                });
            out.push(Diagnostic {
                severity: if level == "error" { "error" } else { "warning" },
                file,
                line: line_num,
                col,
                code,
                message: text,
                suggestion,
            });
        }
        if !out.is_empty() {
            return out;
        }
        // 2) Fallback para saída textual de `cargo test` (erros + panics).
        parse_generic_diagnostics(root, stdout, stderr)
    }

    fn deps_list(&self, root: &Path) -> Result<String> {
        let text = std::fs::read_to_string(root.join("Cargo.toml"))?;
        let mut out = String::new();
        let mut in_deps = false;
        for line in text.lines() {
            let t = line.trim();
            if t.starts_with('[') {
                in_deps = t.contains("dependencies");
                if in_deps {
                    out.push_str(t);
                    out.push('\n');
                }
                continue;
            }
            if in_deps && !t.is_empty() && !t.starts_with('#') {
                out.push_str("  ");
                out.push_str(t);
                out.push('\n');
            }
        }
        if out.is_empty() {
            Ok("(nenhuma dependência declarada em Cargo.toml)".into())
        } else {
            Ok(out)
        }
    }

    fn deps_cmd(&self, _root: &Path, op: DepOp, pkg: &str, dev: bool) -> Result<CommandSpec> {
        let mut args = match op {
            DepOp::Add => vec!["add".into(), pkg.to_string()],
            DepOp::Remove => vec!["remove".into(), pkg.to_string()],
        };
        if dev {
            args.push("--dev".into());
        }
        Ok(CommandSpec::new("cargo", args))
    }
}

// ---------------------------------------------------------------------------
// 2. Node.js / TypeScript
// ---------------------------------------------------------------------------

struct NodeAdapter;

impl NodeAdapter {
    fn pm(root: &Path) -> &'static str {
        if root.join("pnpm-lock.yaml").is_file() {
            "pnpm"
        } else if root.join("yarn.lock").is_file() {
            "yarn"
        } else if root.join("bun.lock").is_file() || root.join("bun.lockb").is_file() {
            "bun"
        } else {
            "npm"
        }
    }

    fn pkg_json(root: &Path) -> Option<Value> {
        let s = std::fs::read_to_string(root.join("package.json")).ok()?;
        serde_json::from_str(&s).ok()
    }

    fn has_script(root: &Path, name: &str) -> bool {
        Self::pkg_json(root)
            .and_then(|v| v["scripts"][name].as_str().map(|s| !s.is_empty()))
            .unwrap_or(false)
    }
}

impl EcosystemAdapter for NodeAdapter {
    fn id(&self) -> &'static str {
        "node"
    }

    fn detect(&self, root: &Path) -> bool {
        root.join("package.json").is_file()
    }

    fn summary(&self, root: &Path) -> String {
        let pm = Self::pm(root);
        let ts = if root.join("tsconfig.json").is_file() { ", TypeScript" } else { "" };
        let scripts: Vec<String> = Self::pkg_json(root)
            .and_then(|v| v["scripts"].as_object().map(|m| m.keys().cloned().collect()))
            .unwrap_or_default();
        let sc = if scripts.is_empty() {
            String::new()
        } else {
            format!(", scripts=[{}]", scripts.into_iter().take(6).collect::<Vec<_>>().join(", "))
        };
        format!("node (pm={pm}{ts}{sc})")
    }

    fn command_for(&self, root: &Path, action: CheckAction, target: Option<&str>, _max_jobs: usize) -> Option<CommandSpec> {
        let pm = Self::pm(root);
        match action {
            CheckAction::Check => {
                if root.join("tsconfig.json").is_file() {
                    return Some(CommandSpec::new(
                        "npx",
                        vec!["--no-install".into(), "tsc".into(), "--noEmit".into(), "--pretty".into(), "false".into()],
                    ));
                }
                if Self::has_script(root, "check") {
                    return Some(CommandSpec::new(pm, vec!["run".into(), "check".into()]));
                }
                if Self::has_script(root, "typecheck") {
                    return Some(CommandSpec::new(pm, vec!["run".into(), "typecheck".into()]));
                }
                // Fallback: node --check em index.js/src/index.js
                for cand in ["index.js", "src/index.js", "main.js", "app.js"] {
                    if root.join(cand).is_file() {
                        return Some(CommandSpec::new("node", vec!["--check".into(), cand.into()]));
                    }
                }
                None
            }
            CheckAction::Build => {
                if Self::has_script(root, "build") {
                    Some(CommandSpec::new(pm, vec!["run".into(), "build".into()]))
                } else if root.join("tsconfig.json").is_file() {
                    Some(CommandSpec::new("npx", vec!["--no-install".into(), "tsc".into()]))
                } else {
                    None
                }
            }
            CheckAction::Test => {
                if Self::has_script(root, "test") {
                    let mut args = vec!["test".into()];
                    if let Some(t) = target.filter(|t| !t.trim().is_empty()) {
                        args.push("--".into());
                        args.push(t.trim().to_string());
                    }
                    Some(CommandSpec::new(pm, args))
                } else {
                    let mut args = vec!["--test".into()];
                    if let Some(t) = target.filter(|t| !t.trim().is_empty()) {
                        args.push(t.trim().to_string());
                    }
                    Some(CommandSpec::new("node", args))
                }
            }
            CheckAction::Lint => Self::has_script(root, "lint")
                .then(|| CommandSpec::new(pm, vec!["run".into(), "lint".into()])),
            CheckAction::Format => Self::has_script(root, "format")
                .then(|| CommandSpec::new(pm, vec!["run".into(), "format".into()])),
            CheckAction::Run => {
                if Self::has_script(root, "start") {
                    Some(CommandSpec::new(pm, vec!["run".into(), "start".into()]))
                } else if let Some(t) = target.filter(|t| !t.trim().is_empty()) {
                    Some(CommandSpec::new("node", vec![t.trim().to_string()]))
                } else {
                    None
                }
            }
        }
    }

    fn quick_syntax_cmd(&self, _root: &Path, file: &Path) -> Option<CommandSpec> {
        let ext = file.extension().and_then(|e| e.to_str())?;
        if matches!(ext, "js" | "mjs" | "cjs") {
            return Some(CommandSpec::new(
                "node",
                vec!["--check".into(), file.to_string_lossy().to_string()],
            ));
        }
        None
    }

    fn parse_diagnostics(&self, root: &Path, stdout: &str, stderr: &str) -> Vec<Diagnostic> {
        parse_generic_diagnostics(root, stdout, stderr)
    }

    fn deps_list(&self, root: &Path) -> Result<String> {
        let Some(v) = Self::pkg_json(root) else {
            bail!("não foi possível ler package.json");
        };
        let mut out = String::new();
        for key in ["dependencies", "devDependencies"] {
            if let Some(obj) = v[key].as_object() {
                if !obj.is_empty() {
                    out.push_str(&format!("[{key}]\n"));
                    for (k, ver) in obj {
                        out.push_str(&format!("  {k}: {}\n", ver.as_str().unwrap_or("*")));
                    }
                }
            }
        }
        if out.is_empty() {
            Ok("(nenhuma dependência em package.json)".into())
        } else {
            Ok(out)
        }
    }

    fn deps_cmd(&self, root: &Path, op: DepOp, pkg: &str, dev: bool) -> Result<CommandSpec> {
        let pm = Self::pm(root);
        let mut args = match (pm, op) {
            ("npm", DepOp::Add) => vec!["install".into(), pkg.to_string()],
            ("npm", DepOp::Remove) => vec!["uninstall".into(), pkg.to_string()],
            (_, DepOp::Add) => vec!["add".into(), pkg.to_string()],
            (_, DepOp::Remove) => vec!["remove".into(), pkg.to_string()],
        };
        if dev && op == DepOp::Add {
            args.push(if pm == "npm" { "--save-dev".into() } else { "-D".into() });
        }
        Ok(CommandSpec::new(pm, args))
    }
}

// ---------------------------------------------------------------------------
// 3. Python
// ---------------------------------------------------------------------------

struct PythonAdapter;

impl PythonAdapter {
    fn python_bin(root: &Path) -> String {
        for rel in [".venv/bin/python", "venv/bin/python", ".venv/Scripts/python.exe", "venv/Scripts/python.exe"] {
            let p = root.join(rel);
            if p.is_file() {
                return p.to_string_lossy().to_string();
            }
        }
        "python3".to_string()
    }

    fn has_pytest(root: &Path) -> bool {
        root.join(".venv/bin/pytest").is_file()
            || root.join("venv/bin/pytest").is_file()
            || root.join("pytest.ini").is_file()
            || std::fs::read_to_string(root.join("pyproject.toml"))
                .map(|s| s.contains("pytest"))
                .unwrap_or(false)
            || which_exists("pytest")
    }

    fn has_uv(root: &Path) -> bool {
        root.join("uv.lock").is_file() && which_exists("uv")
    }
}

impl EcosystemAdapter for PythonAdapter {
    fn id(&self) -> &'static str {
        "python"
    }

    fn detect(&self, root: &Path) -> bool {
        root.join("pyproject.toml").is_file()
            || root.join("requirements.txt").is_file()
            || root.join("setup.py").is_file()
            || has_ext_in_top(root, "py")
    }

    fn summary(&self, root: &Path) -> String {
        let py = Self::python_bin(root);
        let runner = if Self::has_pytest(root) { "pytest" } else { "unittest" };
        let venv = if py.contains("venv") { ", venv ativo" } else { "" };
        format!("python (test={runner}{venv})")
    }

    fn command_for(&self, root: &Path, action: CheckAction, target: Option<&str>, _max_jobs: usize) -> Option<CommandSpec> {
        let py = Self::python_bin(root);
        match action {
            CheckAction::Check | CheckAction::Build => {
                // Valida sintaxe de todos os .py em memória com `ast.parse` (sem gravar .pyc em __pycache__).
                let script = "import ast, os, sys; skip={'.git','.venv','venv','__pycache__','node_modules','target','.strata-dev','build','dist'}; errs=0\nfor r,ds,fs in os.walk('.'):\n ds[:]=[d for d in ds if d not in skip]\n for f in fs:\n  if f.endswith('.py'):\n   p=os.path.join(r,f)\n   try: ast.parse(open(p, encoding='utf-8').read(), filename=p)\n   except SyntaxError as e: print(f'{p}:{e.lineno or 1}:{e.offset or 1}: SyntaxError: {e.msg}', file=sys.stderr); errs+=1\nsys.exit(1 if errs else 0)";
                Some(CommandSpec::new(py, vec!["-c".into(), script.into()]))
            }
            CheckAction::Test => {
                if Self::has_pytest(root) {
                    let mut args = vec!["-m".into(), "pytest".into(), "-q".into(), "--tb=short".into()];
                    if let Some(t) = target.filter(|t| !t.trim().is_empty()) {
                        args.push(t.trim().to_string());
                    }
                    Some(CommandSpec::new(py, args))
                } else {
                    let mut args = vec!["-m".into(), "unittest".into()];
                    if let Some(t) = target.filter(|t| !t.trim().is_empty()) {
                        args.push(t.trim().to_string());
                    } else {
                        args.extend(["discover".into(), "-v".into()]);
                    }
                    Some(CommandSpec::new(py, args))
                }
            }
            CheckAction::Lint => {
                if which_exists("ruff") {
                    Some(CommandSpec::new("ruff", vec!["check".into(), "--output-format=concise".into(), ".".into()]))
                } else {
                    self.command_for(root, CheckAction::Check, target, 1)
                }
            }
            CheckAction::Format => {
                if which_exists("ruff") {
                    Some(CommandSpec::new("ruff", vec!["format".into(), "--check".into(), ".".into()]))
                } else {
                    None
                }
            }
            CheckAction::Run => {
                let entry = target
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .or_else(|| {
                        ["main.py", "app.py", "src/main.py"]
                            .into_iter()
                            .find(|p| root.join(p).is_file())
                            .map(String::from)
                    })?;
                Some(CommandSpec::new(py, vec![entry]))
            }
        }
    }

    fn debug_test_command(&self, root: &Path, target: Option<&str>, _max_jobs: usize) -> Option<CommandSpec> {
        let py = Self::python_bin(root);
        if Self::has_pytest(root) {
            let mut args = vec!["-m".into(), "pytest".into(), "-vv".into(), "--tb=short".into(), "-s".into()];
            if let Some(t) = target.filter(|t| !t.trim().is_empty()) {
                args.push(t.trim().to_string());
            }
            Some(CommandSpec::new(py, args))
        } else {
            self.command_for(root, CheckAction::Test, target, 1)
        }
    }

    fn quick_syntax_cmd(&self, root: &Path, file: &Path) -> Option<CommandSpec> {
        if file.extension().and_then(|e| e.to_str()) != Some("py") {
            return None;
        }
        Some(CommandSpec::new(
            Self::python_bin(root),
            vec![
                "-c".into(),
                "import ast, sys; ast.parse(open(sys.argv[1], encoding='utf-8').read(), filename=sys.argv[1])".into(),
                file.to_string_lossy().to_string(),
            ],
        ))
    }

    fn parse_diagnostics(&self, root: &Path, stdout: &str, stderr: &str) -> Vec<Diagnostic> {
        let mut out = parse_python_diagnostics(root, stdout, stderr);
        if out.is_empty() {
            out = parse_generic_diagnostics(root, stdout, stderr);
        }
        out
    }

    fn deps_list(&self, root: &Path) -> Result<String> {
        if let Ok(req) = std::fs::read_to_string(root.join("requirements.txt")) {
            let lines: Vec<&str> = req.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
            return Ok(format!("[requirements.txt]\n  {}\n", lines.join("\n  ")));
        }
        if let Ok(pyp) = std::fs::read_to_string(root.join("pyproject.toml")) {
            let mut out = String::from("[pyproject.toml]\n");
            let mut in_dep = false;
            for line in pyp.lines() {
                let t = line.trim();
                if t.starts_with("dependencies") || t.contains("dependencies]") {
                    in_dep = true;
                }
                if in_dep {
                    out.push_str("  ");
                    out.push_str(t);
                    out.push('\n');
                    if t == "]" {
                        in_dep = false;
                    }
                }
            }
            return Ok(out);
        }
        Ok("(sem requirements.txt ou pyproject.toml)".into())
    }

    fn deps_cmd(&self, root: &Path, op: DepOp, pkg: &str, dev: bool) -> Result<CommandSpec> {
        if Self::has_uv(root) {
            let mut args = match op {
                DepOp::Add => vec!["add".into(), pkg.to_string()],
                DepOp::Remove => vec!["remove".into(), pkg.to_string()],
            };
            if dev {
                args.push("--dev".into());
            }
            return Ok(CommandSpec::new("uv", args));
        }
        let py = Self::python_bin(root);
        let args = match op {
            DepOp::Add => vec!["-m".into(), "pip".into(), "install".into(), pkg.to_string()],
            DepOp::Remove => vec!["-m".into(), "pip".into(), "uninstall".into(), "-y".into(), pkg.to_string()],
        };
        Ok(CommandSpec::new(py, args))
    }
}

// ---------------------------------------------------------------------------
// 4. Go
// ---------------------------------------------------------------------------

struct GoAdapter;

impl EcosystemAdapter for GoAdapter {
    fn id(&self) -> &'static str {
        "go"
    }

    fn detect(&self, root: &Path) -> bool {
        root.join("go.mod").is_file()
    }

    fn summary(&self, _root: &Path) -> String {
        "go (go.mod)".into()
    }

    fn command_for(&self, _root: &Path, action: CheckAction, target: Option<&str>, _max_jobs: usize) -> Option<CommandSpec> {
        let pkg = target.filter(|s| !s.trim().is_empty()).unwrap_or("./...");
        let args = match action {
            CheckAction::Check | CheckAction::Lint => vec!["vet".into(), pkg.into()],
            CheckAction::Build => vec!["build".into(), pkg.into()],
            CheckAction::Test => vec!["test".into(), "-v".into(), pkg.into()],
            CheckAction::Format => return Some(CommandSpec::new("gofmt", vec!["-l".into(), ".".into()])),
            CheckAction::Run => vec!["run".into(), target.unwrap_or(".").into()],
        };
        Some(CommandSpec::new("go", args))
    }

    fn quick_syntax_cmd(&self, _root: &Path, file: &Path) -> Option<CommandSpec> {
        (file.extension().and_then(|e| e.to_str()) == Some("go"))
            .then(|| CommandSpec::new("go", vec!["vet".into(), "./...".into()]))
    }

    fn parse_diagnostics(&self, root: &Path, stdout: &str, stderr: &str) -> Vec<Diagnostic> {
        parse_generic_diagnostics(root, stdout, stderr)
    }

    fn deps_list(&self, root: &Path) -> Result<String> {
        let s = std::fs::read_to_string(root.join("go.mod"))?;
        Ok(s.lines().take(60).collect::<Vec<_>>().join("\n"))
    }

    fn deps_cmd(&self, _root: &Path, op: DepOp, pkg: &str, _dev: bool) -> Result<CommandSpec> {
        let target = match op {
            DepOp::Add => pkg.to_string(),
            DepOp::Remove => format!("{pkg}@none"),
        };
        Ok(CommandSpec::new("go", vec!["get".into(), target]))
    }
}

// ---------------------------------------------------------------------------
// 5. C / C++
// ---------------------------------------------------------------------------

struct CppAdapter;

impl EcosystemAdapter for CppAdapter {
    fn id(&self) -> &'static str {
        "cpp"
    }

    fn detect(&self, root: &Path) -> bool {
        root.join("CMakeLists.txt").is_file()
            || root.join("Makefile").is_file()
            || has_ext_in_top(root, "c")
            || has_ext_in_top(root, "cpp")
    }

    fn summary(&self, root: &Path) -> String {
        if root.join("CMakeLists.txt").is_file() {
            "c/c++ (CMake)".into()
        } else if root.join("Makefile").is_file() {
            "c/c++ (Makefile)".into()
        } else {
            "c/c++ (fontes avulsos)".into()
        }
    }

    fn command_for(&self, root: &Path, action: CheckAction, _target: Option<&str>, max_jobs: usize) -> Option<CommandSpec> {
        let j = max_jobs.max(1).to_string();
        if root.join("CMakeLists.txt").is_file() {
            return match action {
                CheckAction::Check | CheckAction::Build => {
                    Some(CommandSpec::new("cmake", vec!["--build".into(), "build".into(), "-j".into(), j]))
                }
                CheckAction::Test => {
                    Some(CommandSpec::new("ctest", vec!["--test-dir".into(), "build".into(), "--output-on-failure".into()]))
                }
                _ => None,
            };
        }
        if root.join("Makefile").is_file() {
            return match action {
                CheckAction::Check | CheckAction::Build => Some(CommandSpec::new("make", vec!["-j".into(), j])),
                CheckAction::Test => Some(CommandSpec::new("make", vec!["test".into()])),
                _ => None,
            };
        }
        None
    }

    fn quick_syntax_cmd(&self, _root: &Path, file: &Path) -> Option<CommandSpec> {
        let ext = file.extension().and_then(|e| e.to_str())?;
        match ext {
            "c" => Some(CommandSpec::new("cc", vec!["-fsyntax-only".into(), "-Wall".into(), file.to_string_lossy().into()])),
            "cpp" | "cc" | "cxx" => Some(CommandSpec::new("c++", vec!["-fsyntax-only".into(), "-Wall".into(), file.to_string_lossy().into()])),
            _ => None,
        }
    }

    fn parse_diagnostics(&self, root: &Path, stdout: &str, stderr: &str) -> Vec<Diagnostic> {
        parse_generic_diagnostics(root, stdout, stderr)
    }

    fn deps_list(&self, _root: &Path) -> Result<String> {
        Ok("(gerenciamento automático de dependências C/C++ varia por sistema; confira CMakeLists.txt ou Makefile)".into())
    }

    fn deps_cmd(&self, _root: &Path, _op: DepOp, _pkg: &str, _dev: bool) -> Result<CommandSpec> {
        bail!("adicione bibliotecas C/C++ no CMakeLists.txt/Makefile ou gerenciador do projeto (vcpkg/conan/pkg-config)")
    }
}

// ---------------------------------------------------------------------------
// 6. Fallback Genérico
// ---------------------------------------------------------------------------

struct GenericAdapter;

impl EcosystemAdapter for GenericAdapter {
    fn id(&self) -> &'static str {
        "generic"
    }

    fn detect(&self, _root: &Path) -> bool {
        true
    }

    fn summary(&self, _root: &Path) -> String {
        "generic (sem manifesto padrão; use `scaffold` para iniciar um projeto ou `exec` para comandos específicos)".into()
    }

    fn command_for(&self, _root: &Path, _action: CheckAction, _target: Option<&str>, _max_jobs: usize) -> Option<CommandSpec> {
        None
    }

    fn quick_syntax_cmd(&self, _root: &Path, file: &Path) -> Option<CommandSpec> {
        let ext = file.extension().and_then(|e| e.to_str())?;
        match ext {
            "py" => Some(CommandSpec::new(
                "python3",
                vec![
                    "-c".into(),
                    "import ast, sys; ast.parse(open(sys.argv[1], encoding='utf-8').read(), filename=sys.argv[1])".into(),
                    file.to_string_lossy().into(),
                ],
            )),
            "js" | "mjs" | "cjs" => Some(CommandSpec::new("node", vec!["--check".into(), file.to_string_lossy().into()])),
            "sh" | "bash" => Some(CommandSpec::new("bash", vec!["-n".into(), file.to_string_lossy().into()])),
            _ => None,
        }
    }

    fn parse_diagnostics(&self, root: &Path, stdout: &str, stderr: &str) -> Vec<Diagnostic> {
        parse_generic_diagnostics(root, stdout, stderr)
    }

    fn deps_list(&self, _root: &Path) -> Result<String> {
        Ok("(nenhum gerenciador de dependências detectado neste workspace)".into())
    }

    fn deps_cmd(&self, _root: &Path, _op: DepOp, _pkg: &str, _dev: bool) -> Result<CommandSpec> {
        bail!("nenhum gerenciador de dependências suportado detectado (Cargo.toml, package.json, pyproject.toml/requirements.txt ou go.mod)")
    }
}

// ---------------------------------------------------------------------------
// Parsers de diagnósticos compartilhados (Python, TS, GCC/Clang, Rust texto, Go)
// ---------------------------------------------------------------------------

fn parse_python_diagnostics(root: &Path, stdout: &str, stderr: &str) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    let combined = format!("{stdout}\n{stderr}");
    let lines: Vec<&str> = combined.lines().collect();
    for i in 0..lines.len() {
        let l = lines[i].trim();
        // Traceback padrão: File "/path/app.py", line 42, in func
        if let Some(rest) = l.strip_prefix("File \"") {
            if let Some((file_part, after_file)) = rest.split_once("\", line ") {
                let line_num = after_file
                    .chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect::<String>()
                    .parse::<usize>()
                    .ok();
                // Procura a mensagem da exceção logo abaixo no bloco do traceback.
                let mut msg = String::new();
                for look in lines.iter().skip(i + 1).take(8) {
                    let lt = look.trim();
                    if lt.contains("Error:") || lt.contains("Exception:") || lt.starts_with("E   ") {
                        msg = lt.trim_start_matches("E   ").to_string();
                        break;
                    }
                }
                if msg.is_empty() {
                    msg = lines.get(i + 1).map(|s| s.trim().to_string()).unwrap_or_default();
                }
                let rel = relativize(root, file_part);
                // Prioriza arquivos que pertencem ao workspace.
                if root.join(&rel).exists() || !file_part.starts_with('/') {
                    out.push(Diagnostic {
                        severity: "error",
                        file: Some(rel),
                        line: line_num,
                        col: None,
                        code: None,
                        message: msg,
                        suggestion: None,
                    });
                }
            }
        }
        // Pytest `--tb=short`: `test_app.py:12: in test_sum` ou `app.py:5: AssertionError`
        if let Some(d) = parse_colon_location(root, l, true) {
            out.push(d);
        }
    }
    dedup_diagnostics(out)
}

pub fn parse_generic_diagnostics(root: &Path, stdout: &str, stderr: &str) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    let combined = format!("{stdout}\n{stderr}");
    for raw in combined.lines() {
        let l = raw.trim();
        if l.is_empty() {
            continue;
        }
        // TypeScript: `src/app.ts(12,5): error TS2322: ...`
        if let Some((head, msg)) = l.split_once("): error ") {
            if let Some((file, coords)) = head.rsplit_once('(') {
                let mut it = coords.split(',');
                let line = it.next().and_then(|s| s.parse::<usize>().ok());
                let col = it.next().and_then(|s| s.parse::<usize>().ok());
                let (code, text) = msg
                    .split_once(':')
                    .map(|(c, m)| (Some(c.trim().to_string()), m.trim().to_string()))
                    .unwrap_or((None, msg.trim().to_string()));
                out.push(Diagnostic {
                    severity: "error",
                    file: Some(relativize(root, file.trim())),
                    line,
                    col,
                    code,
                    message: text,
                    suggestion: None,
                });
                continue;
            }
        }
        if let Some(d) = parse_colon_location(root, l, false) {
            out.push(d);
        }
    }
    dedup_diagnostics(out)
}

fn parse_colon_location(root: &Path, l: &str, python_mode: bool) -> Option<Diagnostic> {
    // Evita falsos positivos em URLs ou timestamps.
    if l.starts_with("http://") || l.starts_with("https://") {
        return None;
    }
    // Rust panic: `thread 'x' panicked at src/lib.rs:14:9:`
    let candidate = if let Some((_, after)) = l.split_once("panicked at ") {
        after.trim_matches('\'')
    } else if let Some((_, after)) = l.split_once("--> ") {
        after
    } else {
        l
    };

    let parts: Vec<&str> = candidate.splitn(4, ':').collect();
    if parts.len() < 3 {
        return None;
    }
    let file_raw = parts[0].trim();
    if file_raw.is_empty() || file_raw.contains(' ') {
        return None;
    }
    let line = parts[1].trim().parse::<usize>().ok()?;
    let (col, msg): (Option<usize>, String) =
        if parts.len() == 4 && parts[2].trim().chars().all(|c| c.is_ascii_digit()) && !parts[2].trim().is_empty() {
            (parts[2].trim().parse::<usize>().ok(), parts[3].trim().to_string())
        } else {
            (None, parts[2..].join(":").trim().to_string())
        };
    let lower = msg.to_ascii_lowercase();
    let is_diag = lower.contains("error")
        || lower.contains("fail")
        || lower.contains("panic")
        || lower.contains("exception")
        || lower.contains("undefined")
        || lower.contains("cannot")
        || (python_mode && (lower.starts_with("in ") || lower.contains("assert")));
    if !is_diag && !l.contains("panicked at") && !l.contains("--> ") {
        return None;
    }
    let rel = relativize(root, file_raw);
    if !root.join(&rel).exists() && !looks_like_source_file(&rel) {
        return None;
    }
    Some(Diagnostic {
        severity: if lower.starts_with("warning") { "warning" } else { "error" },
        file: Some(rel),
        line: Some(line),
        col,
        code: None,
        message: if msg.is_empty() { l.to_string() } else { msg.to_string() },
        suggestion: None,
    })
}

fn dedup_diagnostics(mut list: Vec<Diagnostic>) -> Vec<Diagnostic> {
    let mut seen = std::collections::HashSet::new();
    list.retain(|d| {
        let key = (d.file.clone(), d.line, d.message.clone());
        seen.insert(key)
    });
    list
}

fn looks_like_source_file(p: &str) -> bool {
    Path::new(p).extension().and_then(|e| e.to_str()).is_some_and(|e| {
        matches!(
            e.to_ascii_lowercase().as_str(),
            "rs" | "py" | "js" | "jsx" | "ts" | "tsx" | "go" | "c" | "h" | "cpp" | "cc" | "hpp" | "java" | "kt" | "sh"
        )
    })
}

fn relativize(root: &Path, raw: &str) -> String {
    let p = Path::new(raw);
    if let Ok(rel) = p.strip_prefix(root) {
        return rel.to_string_lossy().replace('\\', "/");
    }
    raw.trim_start_matches("./").replace('\\', "/")
}

fn extract_toml_field(text: &str, key: &str) -> Option<String> {
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix(key) {
            if let Some(val) = rest.trim_start().strip_prefix('=') {
                let cleaned = val.trim().trim_matches('"').trim_matches('\'');
                if !cleaned.is_empty() {
                    return Some(cleaned.to_string());
                }
            }
        }
    }
    None
}

fn has_ext_in_top(root: &Path, ext: &str) -> bool {
    let Ok(rd) = std::fs::read_dir(root) else {
        return false;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some(ext) {
            return true;
        }
    }
    false
}

fn which_exists(bin: &str) -> bool {
    let Some(path) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path).any(|dir| dir.join(bin).is_file())
}

// ---------------------------------------------------------------------------
// Scaffolder: cria projetos prontos para compilar e testar em 1 chamada
// ---------------------------------------------------------------------------

/// Gera arquivos iniciais enxutos e testáveis para o template escolhido.
pub fn scaffold_files(template: &str, name: &str) -> Result<Vec<(PathBuf, String)>> {
    let safe_name: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();
    let pkg = if safe_name.is_empty() { "app".to_string() } else { safe_name };
    match template.trim().to_ascii_lowercase().as_str() {
        "rust" | "cargo" => {
            let mod_name = pkg.replace('-', "_");
            Ok(vec![
                (
                    PathBuf::from("Cargo.toml"),
                    format!(
                        "[package]\nname = \"{pkg}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\n"
                    ),
                ),
                (
                    PathBuf::from("src/lib.rs"),
                    "pub fn add(a: i64, b: i64) -> i64 {\n    a + b\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn adds_numbers() {\n        assert_eq!(add(2, 3), 5);\n    }\n}\n".into(),
                ),
                (
                    PathBuf::from("src/main.rs"),
                    format!("fn main() {{\n    println!(\"2 + 3 = {{}}\", {mod_name}::add(2, 3));\n}}\n"),
                ),
            ])
        }
        "python" | "py" => Ok(vec![
            (
                PathBuf::from("pyproject.toml"),
                format!("[project]\nname = \"{pkg}\"\nversion = \"0.1.0\"\nrequires-python = \">=3.10\"\ndependencies = []\n"),
            ),
            (
                PathBuf::from("src/app.py"),
                "def add(a: int, b: int) -> int:\n    return a + b\n\n\nif __name__ == \"__main__\":\n    print(f\"2 + 3 = {add(2, 3)}\")\n".into(),
            ),
            (
                PathBuf::from("tests/test_app.py"),
                "import unittest\nfrom src.app import add\n\n\nclass TestApp(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n\n\nif __name__ == \"__main__\":\n    unittest.main()\n".into(),
            ),
            (PathBuf::from("src/__init__.py"), String::new()),
            (PathBuf::from("tests/__init__.py"), String::new()),
        ]),
        "node" | "js" => Ok(vec![
            (
                PathBuf::from("package.json"),
                format!(
                    "{{\n  \"name\": \"{pkg}\",\n  \"version\": \"0.1.0\",\n  \"type\": \"module\",\n  \"scripts\": {{\n    \"start\": \"node src/index.js\",\n    \"test\": \"node --test\"\n  }}\n}}\n"
                ),
            ),
            (
                PathBuf::from("src/index.js"),
                "export function add(a, b) {\n  return a + b;\n}\n\nif (import.meta.url === `file://${process.argv[1]}`) {\n  console.log(`2 + 3 = ${add(2, 3)}`);\n}\n".into(),
            ),
            (
                PathBuf::from("tests/index.test.js"),
                "import test from 'node:test';\nimport assert from 'node:assert/strict';\nimport { add } from '../src/index.js';\n\ntest('add sums two numbers', () => {\n  assert.equal(add(2, 3), 5);\n});\n".into(),
            ),
        ]),
        "go" => Ok(vec![
            (PathBuf::from("go.mod"), format!("module {pkg}\n\ngo 1.22\n")),
            (
                PathBuf::from("main.go"),
                "package main\n\nimport \"fmt\"\n\nfunc Add(a, b int) int {\n\treturn a + b\n}\n\nfunc main() {\n\tfmt.Printf(\"2 + 3 = %d\\n\", Add(2, 3))\n}\n".into(),
            ),
            (
                PathBuf::from("main_test.go"),
                "package main\n\nimport \"testing\"\n\nfunc TestAdd(t *testing.T) {\n\tif got := Add(2, 3); got != 5 {\n\t\tt.Fatalf(\"esperado 5, obtido %d\", got)\n\t}\n}\n".into(),
            ),
        ]),
        "c" => Ok(vec![
            (
                PathBuf::from("Makefile"),
                "CC ?= cc\nCFLAGS ?= -Wall -Wextra -O2\n\nall: app\n\napp: src/main.c\n\t$(CC) $(CFLAGS) -o app src/main.c\n\ntest: app\n\t./app\n\nclean:\n\trm -f app\n".into(),
            ),
            (
                PathBuf::from("src/main.c"),
                "#include <assert.h>\n#include <stdio.h>\n\nstatic int add(int a, int b) {\n    return a + b;\n}\n\nint main(void) {\n    assert(add(2, 3) == 5);\n    printf(\"OK: 2 + 3 = %d\\n\", add(2, 3));\n    return 0;\n}\n".into(),
            ),
        ]),
        "web" | "html" => Ok(vec![
            (
                PathBuf::from("index.html"),
                format!("<!doctype html>\n<html lang=\"pt-BR\">\n<head>\n  <meta charset=\"utf-8\">\n  <title>{pkg}</title>\n  <link rel=\"stylesheet\" href=\"style.css\">\n</head>\n<body>\n  <main id=\"app\"><h1>{pkg}</h1></main>\n  <script type=\"module\" src=\"app.js\"></script>\n</body>\n</html>\n"),
            ),
            (
                PathBuf::from("style.css"),
                "body { font-family: system-ui, sans-serif; margin: 2rem; }\n".into(),
            ),
            (
                PathBuf::from("app.js"),
                "export function greet(name) {\n  return `Olá, ${name}!`;\n}\nconsole.log(greet('mundo'));\n".into(),
            ),
        ]),
        other => bail!("template desconhecido {other:?}: use rust, python, node, go, c ou web"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_rustc_json_diagnostic() {
        let root = Path::new("/tmp/proj");
        let json_line = r#"{"reason":"compiler-message","message":{"message":"cannot find value `x` in this scope","code":{"code":"E0425"},"level":"error","spans":[{"file_name":"src/main.rs","line_start":4,"column_start":12,"is_primary":true,"suggested_replacement":"y"}],"children":[]}}"#;
        let diags = RustAdapter.parse_diagnostics(root, json_line, "");
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0].file.as_deref(), Some("src/main.rs"));
        assert_eq!(diags[0].line, Some(4));
        assert_eq!(diags[0].code.as_deref(), Some("E0425"));
        assert!(diags[0].suggestion.as_deref().unwrap().contains("`y`"));
    }

    #[test]
    fn parses_python_traceback() {
        let root = Path::new("/tmp/pyproj");
        let tb = "Traceback (most recent call last):\n  File \"src/app.py\", line 7, in add\n    return a + c\nNameError: name 'c' is not defined\n";
        let diags = PythonAdapter.parse_diagnostics(root, "", tb);
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0].file.as_deref(), Some("src/app.py"));
        assert_eq!(diags[0].line, Some(7));
        assert!(diags[0].message.contains("NameError"));
    }
}
