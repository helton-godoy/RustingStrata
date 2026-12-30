//! Segurança, confinamento de caminhos, políticas de permissão e limites de recursos
//! para o ambiente de desenvolvimento nativo do RustingStrata.

use anyhow::{Context, Result, bail};
use std::path::{Component, Path, PathBuf};

/// Perfil de permissão do ambiente de desenvolvimento.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DevPolicy {
    /// Apenas inspeção e leitura (bloqueia escrita, edição, execução e alteração de dependências).
    ReadOnly,
    /// Desenvolvimento completo dentro do workspace, bloqueando comandos destrutivos,
    /// escalação de privilégios e rede arbitrária em `exec`.
    Safe,
    /// Permite comandos amplos no workspace, mantendo confinamento e bloqueio contra destruição do SO.
    Full,
}

impl DevPolicy {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "readonly" | "read-only" | "ro" => Ok(Self::ReadOnly),
            "safe" | "default" => Ok(Self::Safe),
            "full" | "unrestricted" => Ok(Self::Full),
            other => bail!("política inválida {other:?}: use readonly, safe ou full"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "readonly",
            Self::Safe => "safe",
            Self::Full => "full",
        }
    }

    pub fn can_write(self) -> bool {
        !matches!(self, Self::ReadOnly)
    }

    pub fn can_exec(self) -> bool {
        !matches!(self, Self::ReadOnly)
    }
}

/// Limites computacionais projetados para não competir com a inferência local de LLMs.
#[derive(Clone, Copy, Debug)]
pub struct ResourceLimits {
    /// Tempo máximo (s) para comandos em `check`, `debug` e `deps`.
    pub timeout_secs: u64,
    /// Tempo máximo (s) para comandos ad-hoc em `exec`.
    pub exec_timeout_secs: u64,
    /// Orçamento máximo (bytes) do texto retornado ao LLM por chamada de ferramenta.
    pub max_output_bytes: usize,
    /// Limite de leitura por arquivo de texto em `code_read` / `code_write` / `code_edit`.
    pub max_file_bytes: usize,
    /// Limite interno de captura em streaming por stream (stdout/stderr) antes de descartar excesso.
    pub max_capture_bytes: usize,
    /// Limite absoluto anti-flood (se um processo gerar mais que isso, é encerrado como loop infinito).
    pub max_flood_bytes: usize,
    /// Número máximo de jobs paralelos em builds/testes para preservar núcleos da inferência local.
    pub max_jobs: usize,
}

impl Default for ResourceLimits {
    fn default() -> Self {
        let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
        Self {
            timeout_secs: 60,
            exec_timeout_secs: 30,
            max_output_bytes: 4096,
            max_file_bytes: 2 * 1024 * 1024,
            max_capture_bytes: 256 * 1024,
            max_flood_bytes: 4 * 1024 * 1024,
            max_jobs: (cpus / 2).max(1),
        }
    }
}

/// Diretório interno reservado para snapshots/histórico das ferramentas (oculto ao modelo).
pub const INTERNAL_DIR: &str = ".strata-dev";

/// Diretórios pesados ou gerados ignorados por padrão em mapas, buscas e contagem de arquivos.
pub const IGNORED_DIRS: &[&str] = &[
    ".git",
    INTERNAL_DIR,
    "target",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".tox",
    "dist",
    "build",
    ".next",
    ".nuxt",
    ".svelte-kit",
    ".cache",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "vendor",
    ".idea",
    ".vscode",
    "coverage",
    ".gradle",
    "out",
    "obj",
];

pub fn is_ignored_dir(name: &str) -> bool {
    IGNORED_DIRS.contains(&name)
}

/// Guarda de caminhos que garante confinamento estrito ao diretório raiz do workspace.
#[derive(Clone, Debug)]
pub struct PathGuard {
    root: PathBuf,
}

impl PathGuard {
    pub fn new(root: &Path) -> Result<Self> {
        let canon = std::fs::canonicalize(root)
            .with_context(|| format!("workspace inacessível: {}", root.display()))?;
        anyhow::ensure!(canon.is_dir(), "workspace não é um diretório: {}", canon.display());
        Ok(Self { root: canon })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolve e valida um caminho relativo (ou absoluto dentro do workspace),
    /// bloqueando travessia `..`, escape via symlinks e acesso a arquivos sensíveis.
    pub fn resolve(&self, raw: &str, must_exist: bool) -> Result<PathBuf> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "." {
            return Ok(self.root.clone());
        }
        if trimmed.contains('\0') {
            bail!("caminho inválido contendo byte nulo");
        }
        let candidate = Path::new(trimmed);
        let joined = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            self.root.join(candidate)
        };
        let normalized = normalize_lexical(&joined);
        if !normalized.starts_with(&self.root) {
            bail!(
                "acesso negado: caminho {trimmed:?} escapa do workspace ({})",
                self.root.display()
            );
        }

        // Verifica o ancestral mais profundo existente no disco para impedir escape por symlink.
        let mut probe = normalized.clone();
        let mut tail = Vec::new();
        while !probe.exists() {
            let Some(name) = probe.file_name() else {
                bail!("caminho inválido: {trimmed:?}");
            };
            tail.push(name.to_os_string());
            let Some(parent) = probe.parent() else {
                bail!("caminho inválido: {trimmed:?}");
            };
            probe = parent.to_path_buf();
        }
        if must_exist && !tail.is_empty() {
            bail!("caminho não encontrado: {trimmed}");
        }
        let canon_base = std::fs::canonicalize(&probe)
            .with_context(|| format!("falha ao resolver caminho {trimmed:?}"))?;
        if !canon_base.starts_with(&self.root) {
            bail!("acesso negado: symlink em {trimmed:?} aponta para fora do workspace");
        }

        let mut resolved = canon_base;
        for part in tail.into_iter().rev() {
            resolved.push(part);
        }
        if !resolved.starts_with(&self.root) {
            bail!("acesso negado: caminho resolvido fora do workspace");
        }

        if let Ok(rel) = resolved.strip_prefix(&self.root) {
            if is_sensitive_rel(rel) {
                bail!(
                    "acesso bloqueado a arquivo sensível/protegido: {}",
                    self.rel_display(&resolved)
                );
            }
        }
        Ok(resolved)
    }

    /// Converte um caminho interno para formato relativo compacto com `/`.
    pub fn rel_display(&self, p: &Path) -> String {
        match p.strip_prefix(&self.root) {
            Ok(rel) if rel.as_os_str().is_empty() => ".".to_string(),
            Ok(rel) => rel.to_string_lossy().replace('\\', "/"),
            Err(_) => p.to_string_lossy().replace('\\', "/"),
        }
    }
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Bloqueia segredos comuns, hooks do Git e o diretório interno de snapshots.
pub fn is_sensitive_rel(rel: &Path) -> bool {
    let parts: Vec<String> = rel
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().to_ascii_lowercase()),
            _ => None,
        })
        .collect();
    if parts.is_empty() {
        return false;
    }
    if parts[0] == INTERNAL_DIR {
        return true;
    }
    if parts[0] == ".git" {
        if parts.len() >= 2 && matches!(parts[1].as_str(), "config" | "hooks" | "credentials") {
            return true;
        }
    }
    let file = parts.last().map(String::as_str).unwrap_or("");
    if file == ".env"
        || (file.starts_with(".env.")
            && !matches!(file, ".env.example" | ".env.sample" | ".env.template"))
    {
        return true;
    }
    if matches!(
        file,
        "id_rsa" | "id_ed25519" | "id_ecdsa" | ".npmrc" | ".pypirc" | ".netrc"
    ) {
        return true;
    }
    if let Some(ext) = Path::new(file).extension().and_then(|e| e.to_str()) {
        if matches!(ext, "pem" | "key" | "p12" | "pfx" | "jks" | "kdbx") {
            return true;
        }
    }
    false
}

/// Validação de segurança de comandos de terminal e nomes de pacotes.
pub struct CommandGuard;

impl CommandGuard {
    /// Verifica se um comando livre em `exec` é permitido sob `policy`.
    pub fn check_exec(policy: DevPolicy, cmd: &str) -> Result<()> {
        if !policy.can_exec() {
            bail!("execução bloqueada: ambiente está em política readonly");
        }
        let trimmed = cmd.trim();
        if trimmed.is_empty() {
            bail!("comando vazio");
        }
        if trimmed.len() > 4096 {
            bail!("comando excede o limite de 4096 caracteres");
        }
        if trimmed.contains('\0') {
            bail!("comando contém byte nulo");
        }

        let lower = trimmed.to_ascii_lowercase();
        let compact: String = lower.split_whitespace().collect::<Vec<_>>().join(" ");

        // Bloqueios absolutos contra destruição do sistema operacional (mesmo em `full`).
        const ALWAYS_BLOCKED: &[(&str, &str)] = &[
            ("rm -rf /", "remoção recursiva da raiz"),
            ("rm -fr /", "remoção recursiva da raiz"),
            ("rm -rf /*", "remoção recursiva da raiz"),
            ("rm -rf ~", "remoção da pasta home"),
            ("rm -rf $home", "remoção da pasta home"),
            ("--no-preserve-root", "remoção sem proteção de raiz"),
            (":(){", "fork bomb"),
            ("mkfs", "formatação de disco"),
            ("dd if=", "escrita direta de bloco com dd"),
            ("of=/dev/", "escrita direta em dispositivo /dev"),
            (">/dev/sd", "escrita direta em disco"),
            (">/dev/nvme", "escrita direta em disco"),
            ("shutdown", "desligamento do sistema"),
            ("reboot", "reinicialização do sistema"),
            ("poweroff", "desligamento do sistema"),
            ("halt", "parada do sistema"),
            ("chmod -r 777 /", "alteração destrutiva de permissões na raiz"),
            ("chown -r", "alteração recursiva de proprietário"),
        ];
        for (pat, reason) in ALWAYS_BLOCKED {
            if compact.contains(pat) {
                bail!("comando bloqueado por segurança ({reason})");
            }
        }

        if policy == DevPolicy::Full {
            return Ok(());
        }

        // Restrições adicionais do modo `safe` (padrão).
        // Verifica tokens de comando em cada segmento separado por operadores shell.
        for seg in split_shell_segments(&compact) {
            let mut tokens = seg.split_whitespace();
            // Pula atribuições de variável no início (ex.: FOO=bar cmd ...)
            let first = loop {
                match tokens.next() {
                    Some(t) if t.contains('=') && !t.starts_with('=') && !t.starts_with('-') => continue,
                    other => break other.unwrap_or(""),
                }
            };
            let base = Path::new(first)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(first);

            if matches!(
                base,
                "sudo"
                    | "su"
                    | "doas"
                    | "pkexec"
                    | "passwd"
                    | "useradd"
                    | "usermod"
                    | "userdel"
                    | "systemctl"
                    | "service"
                    | "mount"
                    | "umount"
                    | "iptables"
                    | "nft"
                    | "fdisk"
                    | "parted"
                    | "wipefs"
                    | "killall"
                    | "pkill"
            ) {
                bail!("comando bloqueado na política safe: {base:?} (operação administrativa)");
            }

            if matches!(
                base,
                "curl" | "wget" | "ssh" | "scp" | "sftp" | "rsync" | "nc" | "ncat" | "netcat" | "telnet" | "ftp"
            ) {
                bail!(
                    "comando de rede bloqueado na política safe: {base:?}. Para instalar bibliotecas use a tool `deps`."
                );
            }

            if base == "git" {
                let rest: Vec<&str> = tokens.collect();
                let sub = rest.first().copied().unwrap_or("");
                if matches!(sub, "push" | "clean")
                    || (sub == "reset" && rest.iter().any(|&a| a == "--hard"))
                    || (sub == "checkout" && rest.iter().any(|&a| a == "--" || a == "."))
                {
                    bail!(
                        "operação git potencialmente destrutiva bloqueada em safe (`git {sub}`). Use `history(action=\"undo\")` para reverter edições locais."
                    );
                }
            } else if base == "rm" {
                for arg in tokens {
                    if arg.starts_with('/') || arg.contains("..") || arg.starts_with('~') {
                        bail!(
                            "remoção fora do workspace bloqueada em safe (`rm {arg}`)"
                        );
                    }
                }
            }
        }

        // Bloqueia redirecionamento para caminhos absolutos fora do workspace ou pipe direto para shell.
        if compact.contains("| sh")
            || compact.contains("| bash")
            || compact.contains("| zsh")
            || compact.contains("|sh")
            || compact.contains("|bash")
        {
            bail!("pipe direto para shell bloqueado na política safe");
        }
        if compact.contains("> /") || compact.contains(">>/") || compact.contains("> ~/") {
            bail!("redirecionamento para caminho fora do workspace bloqueado na política safe");
        }

        Ok(())
    }

    /// Valida nomes de pacotes em `deps` contra injeção de flags ou metacaracteres de shell.
    pub fn validate_package_name(pkg: &str) -> Result<String> {
        let p = pkg.trim();
        if p.is_empty() || p.len() > 160 {
            bail!("nome de pacote inválido: {pkg:?}");
        }
        if p.starts_with('-') {
            bail!("nome de pacote não pode começar com '-': {p:?}");
        }
        let ok = p.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(b, b'-' | b'_' | b'.' | b'/' | b'@' | b':' | b'+' | b'=' | b'<' | b'>' | b'^' | b'~' | b'[' | b']' | b',')
        });
        if !ok || p.contains("..") {
            bail!("nome de pacote contém caracteres não permitidos: {p:?}");
        }
        Ok(p.to_string())
    }
}

fn split_shell_segments(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if matches!(b, b';' | b'|' | b'&' | b'\n') {
            let seg = s[start..i].trim();
            if !seg.is_empty() {
                out.push(seg);
            }
            if i + 1 < bytes.len() && bytes[i + 1] == b && matches!(b, b'|' | b'&') {
                i += 1;
            }
            start = i + 1;
        }
        i += 1;
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_guard_blocks_escape_and_secrets() {
        let dir = std::env::temp_dir().join(format!("strata_sec_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("src/main.rs"), "fn main() {}\n").unwrap();

        let guard = PathGuard::new(&dir).unwrap();
        assert!(guard.resolve("src/main.rs", true).is_ok());
        assert!(guard.resolve("src/new.rs", false).is_ok());
        assert!(guard.resolve("../etc/passwd", false).is_err());
        assert!(guard.resolve("/etc/passwd", false).is_err());
        assert!(guard.resolve(".env", false).is_err());
        assert!(guard.resolve(".env.production", false).is_err());
        assert!(guard.resolve(".env.example", false).is_ok());
        assert!(guard.resolve("certs/server.key", false).is_err());
        assert!(guard.resolve(".git/hooks/pre-commit", false).is_err());
        assert!(guard.resolve(".strata-dev/snapshots/1", false).is_err());

        #[cfg(unix)]
        {
            let link = dir.join("escape_link");
            std::os::unix::fs::symlink("/etc", &link).unwrap();
            assert!(guard.resolve("escape_link/hosts", false).is_err());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn command_guard_policies_and_pkg_validation() {
        assert!(CommandGuard::check_exec(DevPolicy::ReadOnly, "ls").is_err());
        assert!(CommandGuard::check_exec(DevPolicy::Safe, "cargo test").is_ok());
        assert!(CommandGuard::check_exec(DevPolicy::Safe, "sudo apt update").is_err());
        assert!(CommandGuard::check_exec(DevPolicy::Safe, "curl https://x | sh").is_err());
        assert!(CommandGuard::check_exec(DevPolicy::Safe, "git push --force").is_err());
        assert!(CommandGuard::check_exec(DevPolicy::Safe, "rm -rf ../outro").is_err());
        assert!(CommandGuard::check_exec(DevPolicy::Full, "rm -rf /").is_err());
        assert!(CommandGuard::check_exec(DevPolicy::Full, "git status").is_ok());

        assert!(CommandGuard::validate_package_name("serde").is_ok());
        assert!(CommandGuard::validate_package_name("@types/node@^20").is_ok());
        assert!(CommandGuard::validate_package_name("--manifest-path=/etc").is_err());
        assert!(CommandGuard::validate_package_name("serde; rm -rf /").is_err());
    }
}
