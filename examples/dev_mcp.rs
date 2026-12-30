//! Entrada stdio para as ferramentas de desenvolvimento do RustingStrata.
use anyhow::Context;
use clap::Parser;
use std::path::PathBuf;

pub mod dev_tools;
use dev_tools::{DevConfig, DevEnv, security::DevPolicy};

#[derive(Parser)]
#[command(about = "Servidor MCP stdio para as ferramentas de desenvolvimento do RustingStrata")]
struct Args {
    /// Diretório raiz do projeto [ou STRATA_WORKSPACE].
    #[arg(long, value_name = "DIR")]
    workspace: Option<PathBuf>,
    /// Permissões das ferramentas [readonly por padrão, ou STRATA_DEV_POLICY].
    #[arg(long, value_parser = ["readonly", "safe", "full"])]
    dev_policy: Option<String>,
    /// Tempo limite em segundos [ou STRATA_DEV_TIMEOUT].
    #[arg(long)]
    dev_timeout: Option<u64>,
    /// Limite de bytes por resposta [ou STRATA_DEV_MAX_OUTPUT].
    #[arg(long)]
    dev_max_output: Option<usize>,
    /// Habilita pesquisa e leitura web [ou STRATA_DEV_WEB].
    #[arg(long)]
    dev_web: bool,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let workspace = args.workspace
        .or_else(|| std::env::var_os("STRATA_WORKSPACE").filter(|p| !p.is_empty()).map(PathBuf::from))
        .context("informe --workspace <DIR> ou STRATA_WORKSPACE")?;
    let policy = args.dev_policy.or_else(|| std::env::var("STRATA_DEV_POLICY").ok());
    let mut config = DevConfig::new(workspace, DevPolicy::parse(policy.as_deref().unwrap_or("readonly"))?);
    config.allow_web = args.dev_web || std::env::var("STRATA_DEV_WEB").ok()
        .is_some_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"));
    if let Some(timeout) = args.dev_timeout.or_else(|| std::env::var("STRATA_DEV_TIMEOUT").ok().and_then(|s| s.parse().ok())) {
        config.limits.timeout_secs = timeout.max(1);
        config.limits.exec_timeout_secs = timeout.clamp(1, 60);
    }
    if let Some(bytes) = args.dev_max_output.or_else(|| std::env::var("STRATA_DEV_MAX_OUTPUT").ok().and_then(|s| s.parse().ok())) {
        config.limits.max_output_bytes = bytes.max(512);
    }
    let env = DevEnv::new(config)?;
    dev_tools::mcp_server::serve_stdio(&env, std::io::stdin().lock(), std::io::stdout().lock())
}
