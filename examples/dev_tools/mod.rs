//! Ambiente de desenvolvimento nativo em Rust integrado ao RustingStrata.
//!
//! Projetado para LLMs locais em hardware limitado (incluindo modelos pequenos de 2B+):
//! - Zero dependências externas extras (Rust puro, sem LSP pesado em segundo plano).
//! - 11 tools coesas de schema plano (~800 tokens no total).
//! - Retornos compactos, sem ANSI, com diagnósticos parseados + snippets ±3 linhas + dicas.
//! - Confinamento estrito ao workspace, políticas `readonly|safe|full`, limites de CPU/saída/timeout
//!   e snapshots locais automáticos com `undo`.

pub mod context;
pub mod ecosystems;
pub mod files;
pub mod history;
pub mod mcp_server;
pub mod runner;
pub mod security;
pub mod state;
pub mod symbols;
pub mod web;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::path::Path;

use crate::dev_tools::files::EditParams;
use crate::dev_tools::history::HistoryManager;
use crate::dev_tools::security::{DevPolicy, PathGuard, ResourceLimits};
use crate::dev_tools::state::StateStore;

/// Nome do servidor embutido registrado no `mcp::Hub` quando `--workspace` está ativo.
pub const BUILTIN_SERVER_NAME: &str = "dev";

/// Configuração do ambiente de desenvolvimento nativo.
#[derive(Clone, Debug)]
pub struct DevConfig {
    pub workspace: std::path::PathBuf,
    pub policy: DevPolicy,
    pub limits: ResourceLimits,
    /// Habilita ferramentas controladas de leitura/pesquisa na internet (`web_search`, `web_fetch`).
    /// Em `DevPolicy::Full`, também fica ativo automaticamente.
    pub allow_web: bool,
}

impl DevConfig {
    pub fn new(workspace: impl AsRef<Path>, policy: DevPolicy) -> Self {
        Self {
            workspace: workspace.as_ref().to_path_buf(),
            policy,
            limits: ResourceLimits::default(),
            allow_web: false,
        }
    }
}

/// Instância ativa do ambiente de desenvolvimento vinculada a um workspace confinado.
pub struct DevEnv {
    guard: PathGuard,
    policy: DevPolicy,
    limits: ResourceLimits,
    allow_web: bool,
    history: HistoryManager,
    state: StateStore,
}

impl DevEnv {
    pub fn new(cfg: DevConfig) -> Result<Self> {
        let guard = PathGuard::new(&cfg.workspace)?;
        let history = HistoryManager::new(guard.root());
        let state = StateStore::new(guard.root());
        Ok(Self {
            guard,
            policy: cfg.policy,
            limits: cfg.limits,
            allow_web: cfg.allow_web,
            history,
            state,
        })
    }

    pub fn workspace(&self) -> &Path {
        self.guard.root()
    }

    pub fn policy(&self) -> DevPolicy {
        self.policy
    }

    pub fn limits(&self) -> ResourceLimits {
        self.limits
    }

    pub fn web_enabled(&self) -> bool {
        self.allow_web || self.policy == DevPolicy::Full
    }

    /// Metadados resumidos expostos em `GET /api/mcp` para a interface web.
    pub fn info_json(&self) -> Value {
        let ecos = ecosystems::detect_all_summaries(self.guard.root());
        let (open, done, total) = self.state.progress_counts();
        json!({
            "server": BUILTIN_SERVER_NAME,
            "workspace": self.guard.root().display().to_string(),
            "policy": self.policy.as_str(),
            "web_enabled": self.web_enabled(),
            "timeout_secs": self.limits.timeout_secs,
            "max_output_bytes": self.limits.max_output_bytes,
            "max_jobs": self.limits.max_jobs,
            "task_progress": {"open": open, "done": done, "total": total},
            "ecosystems": ecos.into_iter().map(|(id, s)| json!({"id": id, "summary": s})).collect::<Vec<_>>(),
            "system_prompt": self.recommended_system_prompt(),
        })
    }

    /// System prompt compacto e orientado à execução autônoma contínua (sem paradas desnecessárias).
    pub fn recommended_system_prompt(&self) -> String {
        let eco = ecosystems::detect_adapter(self.guard.root(), None).summary(self.guard.root());
        let web_note = if self.web_enabled() {
            "\n7) Para consultar documentação externa ou erros recentes, use `web_search` e `web_fetch`."
        } else {
            ""
        };
        format!(
            "Você é um engenheiro de software autônomo operando no workspace local ({eco}, política={}).\n\
             Os nomes das ferramentas podem aparecer com prefixo do servidor (ex.: `dev__code_read`).\n\
             Regras de execução contínua (obrigatório):\n\
             - NUNCA encerre um turno apenas anunciando o que vai fazer (ex.: \"agora vou ler/verificar X\"). Se precisar ler, buscar, editar ou testar, EMITA a chamada de ferramenta imediatamente no mesmo turno.\n\
             - Agrupe múltiplas leituras ou buscas independentes em paralelo no mesmo turno (2 a 4 chamadas por vez) para economizar rodadas.\n\
             - Só responda ao usuário sem chamar ferramentas quando a tarefa estiver concluída e validada, ou quando houver bloqueio real que exija decisão humana.\n\
             Fluxo de trabalho:\n\
             1) Em tarefas com 3+ etapas, verifique ou registre o plano persistente com `task_state` (`get` / `set_plan` / `update`).\n\
             2) Mapeie com `project_map` (ou `scaffold` se vazio) e leia apenas o necessário com `code_read` (por `symbol` ou `start_line`/`end_line`) e `code_search`.\n\
             3) Faça edições cirúrgicas com `code_edit` (evite reescrever arquivos inteiros).\n\
             4) Sempre valide com `check` (`action=\"check\"` e `action=\"test\"`) antes de concluir.\n\
             5) Em erros, use os snippets retornados ou `debug`; se piorar, reverta com `history(action=\"undo\")`.\n\
             6) Para bibliotecas use `deps`. Baseie-se apenas no que observou nas ferramentas.{web_note}",
            self.policy.as_str()
        )
    }

    /// Lista das tools em formato MCP (`name`, `description`, `inputSchema`),
    /// filtradas conforme a política (`readonly` oculta tools de escrita/execução para não confundir modelos 2B).
    pub fn tool_schemas(&self) -> Vec<Value> {
        let mut tools = vec![
            tool_def(
                "project_map",
                "Mapeia o projeto: detecta stack, arquivos modificados, árvore filtrada e símbolos principais.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Subpasta opcional (padrão: raiz)."},
                        "max_depth": {"type": "integer", "description": "Profundidade máxima (1-6, padrão 4)."},
                        "include_symbols": {"type": "boolean", "description": "Incluir índice de funções/structs (padrão true)."}
                    }
                }),
            ),
            tool_def(
                "code_read",
                "Lê código com números de linha: por `symbol`, por faixa (`start_line`/`end_line`) ou resumo automático.",
                json!({
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": {"type": "string", "description": "Caminho relativo do arquivo."},
                        "symbol": {"type": "string", "description": "Nome da função/struct/classe para ler apenas esse bloco."},
                        "start_line": {"type": "integer", "description": "Linha inicial (1-based)."},
                        "end_line": {"type": "integer", "description": "Linha final (1-based)."}
                    }
                }),
            ),
            tool_def(
                "code_search",
                "Busca texto ou padrões (*, ?, a|b) nos arquivos do workspace ignorando diretórios de build.",
                json!({
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": {"type": "string", "description": "Termo ou padrão (suporta `*`, `?` e `a|b`)."},
                        "path": {"type": "string", "description": "Arquivo ou pasta opcional."},
                        "ext": {"type": "string", "description": "Filtrar por extensão (ex.: rs, py, ts)."},
                        "case_sensitive": {"type": "boolean", "description": "Diferenciar maiúsculas (padrão false)."},
                        "max_matches": {"type": "integer", "description": "Máximo de resultados (padrão 30)."}
                    }
                }),
            ),
            tool_def(
                "deps",
                "Gerencia dependências do projeto automaticamente (Cargo, npm/pnpm/bun, pip/uv, Go).",
                json!({
                    "type": "object",
                    "required": ["action"],
                    "properties": {
                        "action": {"type": "string", "enum": if self.policy.can_write() { vec!["list", "add", "remove"] } else { vec!["list"] }},
                        "package": {"type": "string", "description": "Nome do pacote (para add/remove)."},
                        "dev": {"type": "boolean", "description": "Dependência de desenvolvimento (padrão false)."},
                        "ecosystem": {"type": "string", "description": "Override opcional (rust, node, python, go)."}
                    }
                }),
            ),
            tool_def(
                "history",
                "Inspeciona git status/diff ou gerencia checkpoints e `undo` instantâneo via snapshots locais.",
                json!({
                    "type": "object",
                    "required": ["action"],
                    "properties": {
                        "action": {"type": "string", "enum": if self.policy.can_write() { vec!["status", "diff", "list", "checkpoint", "undo"] } else { vec!["status", "diff", "list"] }},
                        "path": {"type": "string", "description": "Arquivo opcional para `diff` ou `checkpoint`."},
                        "label": {"type": "string", "description": "Rótulo opcional para `checkpoint`."},
                        "snapshot_id": {"type": "integer", "description": "ID opcional para `undo` (padrão: último snapshot)."}
                    }
                }),
            ),
            tool_def(
                "debug",
                "Depuração guiada: roda teste com backtrace/verbose ou analisa stacktrace embutindo snippets e mudanças recentes.",
                json!({
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "description": "Nome do teste ou arquivo alvo para rodar com verbose."},
                        "error_text": {"type": "string", "description": "Texto de erro/traceback para analisar sem re-executar."},
                        "ecosystem": {"type": "string", "description": "Override opcional do ecossistema."}
                    }
                }),
            ),
            tool_def(
                "task_state",
                "Persiste plano, checklist, decisões técnicas e próximo passo em disco (.strata-dev) para continuidade entre compactações e sessões.",
                json!({
                    "type": "object",
                    "required": ["action"],
                    "properties": {
                        "action": {"type": "string", "enum": if self.policy.can_write() { vec!["get", "set_plan", "update", "clear"] } else { vec!["get"] }},
                        "goal": {"type": "string", "description": "Objetivo principal (para `set_plan`)."},
                        "tasks": {"type": "array", "items": {"type": "string"}, "description": "Lista ordenada de etapas (para `set_plan`)."},
                        "decisions": {"type": "array", "items": {"type": "string"}, "description": "Decisões/restrições técnicas (opcional em `set_plan`)."},
                        "task_id": {"type": "integer", "description": "ID numérico da tarefa (para `update`)."},
                        "status": {"type": "string", "enum": ["pending", "in_progress", "done", "blocked"], "description": "Novo status da tarefa (para `update`)."},
                        "notes": {"type": "string", "description": "Nota curta sobre a tarefa (para `update`)."},
                        "add_task": {"type": "string", "description": "Nova tarefa a anexar ao plano (para `update`)."},
                        "decision": {"type": "string", "description": "Nova decisão técnica a registrar (para `update`)."},
                        "next_step": {"type": "string", "description": "Próximo passo imediato (para `set_plan` ou `update`)."}
                    }
                }),
            ),
        ];

        if self.web_enabled() {
            tools.push(tool_def(
                "web_search",
                "Pesquisa na internet (DuckDuckGo) e devolve títulos, URLs e resumos compactos de documentação ou erros.",
                json!({
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": {"type": "string", "description": "Termos de busca (ex.: documentação, mensagem de erro, API)."},
                        "max_results": {"type": "integer", "description": "Máximo de resultados (1-8, padrão 5)."}
                    }
                }),
            ));
            tools.push(tool_def(
                "web_fetch",
                "Lê uma página pública http(s) removendo HTML/scripts e devolve texto limpo no orçamento de contexto.",
                json!({
                    "type": "object",
                    "required": ["url"],
                    "properties": {
                        "url": {"type": "string", "description": "URL pública http:// ou https:// a ler."}
                    }
                }),
            ));
        }

        if self.policy.can_write() {
            tools.push(tool_def(
                "code_write",
                "Cria ou sobrescreve arquivo com snapshot automático para undo e verificação leve de sintaxe.",
                json!({
                    "type": "object",
                    "required": ["path", "content"],
                    "properties": {
                        "path": {"type": "string", "description": "Caminho relativo do arquivo."},
                        "content": {"type": "string", "description": "Conteúdo completo do arquivo."},
                        "verify": {"type": "boolean", "description": "Rodar checagem rápida de sintaxe (padrão true)."}
                    }
                }),
            ));
            tools.push(tool_def(
                "code_edit",
                "Edição cirúrgica com snapshot automático: substitui `old_text` (tolerante à indentação), faixa `start_line..end_line` ou `insert_after_line`.",
                json!({
                    "type": "object",
                    "required": ["path", "new_text"],
                    "properties": {
                        "path": {"type": "string", "description": "Caminho relativo do arquivo."},
                        "old_text": {"type": "string", "description": "Trecho atual a substituir."},
                        "new_text": {"type": "string", "description": "Novo conteúdo."},
                        "start_line": {"type": "integer", "description": "Linha inicial para substituição por faixa (1-based)."},
                        "end_line": {"type": "integer", "description": "Linha final para substituição por faixa (1-based)."},
                        "insert_after_line": {"type": "integer", "description": "Inserir após esta linha (0 = início do arquivo)."},
                        "occurrence": {"type": "integer", "description": "Qual ocorrência substituir (1-based) se houver múltiplas."},
                        "verify": {"type": "boolean", "description": "Checagem rápida de sintaxe após editar (padrão true)."}
                    }
                }),
            ));
            tools.push(tool_def(
                "scaffold",
                "Cria um projeto inicial pronto para compilar e testar (rust, python, node, go, c, web).",
                json!({
                    "type": "object",
                    "required": ["template", "name"],
                    "properties": {
                        "template": {"type": "string", "enum": ["rust", "python", "node", "go", "c", "web"]},
                        "name": {"type": "string", "description": "Nome do projeto/pacote."},
                        "subdir": {"type": "string", "description": "Subdiretório opcional (padrão: raiz)."},
                        "overwrite": {"type": "boolean", "description": "Sobrescrever arquivos existentes (padrão false)."}
                    }
                }),
            ));
        }

        if self.policy.can_exec() {
            tools.push(tool_def(
                "check",
                "Executa check/build/test/lint/format/run detectando a stack e devolve erros parseados com snippets e dicas.",
                json!({
                    "type": "object",
                    "required": ["action"],
                    "properties": {
                        "action": {"type": "string", "enum": ["check", "build", "test", "lint", "format", "run"]},
                        "target": {"type": "string", "description": "Teste, pacote ou arquivo alvo opcional."},
                        "ecosystem": {"type": "string", "description": "Override opcional (rust, node, python, go, cpp)."}
                    }
                }),
            ));
            tools.push(tool_def(
                "exec",
                "Executa comando seguro no workspace com timeout, kill de árvore de processos e saída compactada.",
                json!({
                    "type": "object",
                    "required": ["command"],
                    "properties": {
                        "command": {"type": "string", "description": "Comando a executar dentro do workspace."},
                        "cwd": {"type": "string", "description": "Subdiretório opcional."},
                        "timeout_secs": {"type": "integer", "description": "Timeout opcional em segundos."}
                    }
                }),
            ));
        }

        tools
    }

    /// Executa uma tool pelo nome e devolve `(conteudo_textual, is_error)` compatível com MCP.
    pub fn call(&self, name: &str, args: &Value) -> (String, bool) {
        match self.dispatch(name, args) {
            Ok(text) => (text, false),
            Err(err) => (format!("ERRO ({name}): {err:#}"), true),
        }
    }

    fn dispatch(&self, name: &str, args: &Value) -> Result<String> {
        let str_opt = |k: &str| args.get(k).and_then(Value::as_str);
        let usize_opt = |k: &str| args.get(k).and_then(Value::as_u64).map(|n| n as usize);
        let u64_opt = |k: &str| args.get(k).and_then(Value::as_u64);
        let bool_or = |k: &str, def: bool| args.get(k).and_then(Value::as_bool).unwrap_or(def);

        match name {
            "project_map" => files::tool_project_map(
                &self.guard,
                &self.limits,
                &self.history,
                str_opt("path"),
                usize_opt("max_depth").unwrap_or(4),
                bool_or("include_symbols", true),
            ),
            "code_read" => files::tool_code_read(
                &self.guard,
                &self.limits,
                str_opt("path").context("parâmetro obrigatório: `path`")?,
                usize_opt("start_line"),
                usize_opt("end_line"),
                str_opt("symbol"),
            ),
            "code_search" => files::tool_code_search(
                &self.guard,
                &self.limits,
                str_opt("query").context("parâmetro obrigatório: `query`")?,
                str_opt("path"),
                str_opt("ext"),
                bool_or("case_sensitive", false),
                usize_opt("max_matches").unwrap_or(30),
            ),
            "code_write" => files::tool_code_write(
                &self.guard,
                &self.limits,
                &self.history,
                self.policy,
                str_opt("path").context("parâmetro obrigatório: `path`")?,
                str_opt("content").context("parâmetro obrigatório: `content`")?,
                bool_or("verify", true),
            ),
            "code_edit" => files::tool_code_edit(
                &self.guard,
                &self.limits,
                &self.history,
                self.policy,
                EditParams {
                    path: str_opt("path").context("parâmetro obrigatório: `path`")?,
                    old_text: str_opt("old_text"),
                    new_text: str_opt("new_text").context("parâmetro obrigatório: `new_text`")?,
                    start_line: usize_opt("start_line"),
                    end_line: usize_opt("end_line"),
                    insert_after_line: usize_opt("insert_after_line"),
                    occurrence: usize_opt("occurrence"),
                    verify: bool_or("verify", true),
                },
            ),
            "check" => runner::tool_check(
                &self.guard,
                &self.limits,
                self.policy,
                str_opt("action").context("parâmetro obrigatório: `action`")?,
                str_opt("target"),
                str_opt("ecosystem"),
            ),
            "debug" => runner::tool_debug(
                &self.guard,
                &self.limits,
                self.policy,
                &self.history,
                str_opt("target"),
                str_opt("error_text"),
                str_opt("ecosystem"),
            ),
            "deps" => runner::tool_deps(
                &self.guard,
                &self.limits,
                self.policy,
                str_opt("action").context("parâmetro obrigatório: `action`")?,
                str_opt("package"),
                bool_or("dev", false),
                str_opt("ecosystem"),
            ),
            "history" => self.dispatch_history(
                str_opt("action").context("parâmetro obrigatório: `action`")?,
                str_opt("path"),
                str_opt("label"),
                u64_opt("snapshot_id"),
            ),
            "exec" => runner::tool_exec(
                &self.guard,
                &self.limits,
                self.policy,
                str_opt("command").context("parâmetro obrigatório: `command`")?,
                str_opt("cwd"),
                u64_opt("timeout_secs"),
            ),
            "scaffold" => runner::tool_scaffold(
                &self.guard,
                &self.history,
                self.policy,
                str_opt("template").context("parâmetro obrigatório: `template`")?,
                str_opt("name").context("parâmetro obrigatório: `name`")?,
                str_opt("subdir"),
                bool_or("overwrite", false),
            ),
            "task_state" => self.dispatch_task_state(args),
            "web_search" => {
                anyhow::ensure!(
                    self.web_enabled(),
                    "pesquisa na internet desabilitada: inicie o servidor com `--dev-web` (ou `STRATA_DEV_WEB=1`) ou use `--dev-policy full`."
                );
                web::tool_web_search(
                    str_opt("query").context("parâmetro obrigatório: `query`")?,
                    usize_opt("max_results").unwrap_or(5),
                    self.limits.max_output_bytes,
                )
            }
            "web_fetch" => {
                anyhow::ensure!(
                    self.web_enabled(),
                    "leitura web desabilitada: inicie o servidor com `--dev-web` (ou `STRATA_DEV_WEB=1`) ou use `--dev-policy full`."
                );
                web::tool_web_fetch(
                    str_opt("url").context("parâmetro obrigatório: `url`")?,
                    self.limits.max_output_bytes,
                )
            }
            other => bail!("ferramenta desconhecida: {other:?}"),
        }
    }

    fn dispatch_task_state(&self, args: &Value) -> Result<String> {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .context("parâmetro obrigatório: `action`")?;
        let str_opt = |k: &str| args.get(k).and_then(Value::as_str);
        let str_vec = |k: &str| -> Option<Vec<String>> {
            args.get(k).and_then(Value::as_array).map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect()
            })
        };
        match action.trim().to_ascii_lowercase().as_str() {
            "get" | "show" | "status" => Ok(self.state.get_summary(self.limits.max_output_bytes)),
            "set_plan" | "init" | "plan" => {
                anyhow::ensure!(self.policy.can_write(), "set_plan bloqueado em política readonly");
                let goal = str_opt("goal").context("parâmetro obrigatório para `set_plan`: `goal`")?;
                let tasks = str_vec("tasks").unwrap_or_default();
                self.state.set_plan(
                    goal,
                    tasks,
                    str_vec("decisions"),
                    str_opt("next_step"),
                    self.limits.max_output_bytes,
                )
            }
            "update" => {
                anyhow::ensure!(self.policy.can_write(), "update bloqueado em política readonly");
                let task_id = args.get("task_id").and_then(Value::as_u64).map(|n| n as u32);
                self.state.update(
                    task_id,
                    str_opt("status"),
                    str_opt("notes"),
                    str_opt("add_task"),
                    str_opt("decision"),
                    str_opt("next_step"),
                    self.limits.max_output_bytes,
                )
            }
            "clear" | "reset" => {
                anyhow::ensure!(self.policy.can_write(), "clear bloqueado em política readonly");
                self.state.clear()
            }
            other => bail!("ação inválida em `task_state`: {other:?}. Use get, set_plan, update ou clear."),
        }
    }

    fn dispatch_history(
        &self,
        action: &str,
        path: Option<&str>,
        label: Option<&str>,
        snapshot_id: Option<u64>,
    ) -> Result<String> {
        match action.trim().to_ascii_lowercase().as_str() {
            "status" => Ok(self.history.status(self.limits.max_output_bytes)),
            "diff" => Ok(self.history.diff(path, self.limits.max_output_bytes)),
            "list" | "list_snapshots" => Ok(format!("SNAPSHOTS:\n{}", self.history.list_summary(20))),
            "checkpoint" => {
                anyhow::ensure!(self.policy.can_write(), "checkpoint bloqueado em política readonly");
                let targets = if let Some(p) = path.filter(|s| !s.trim().is_empty()) {
                    vec![self.guard.resolve(p, true)?]
                } else {
                    let changed = self.history.recent_changed_files();
                    anyhow::ensure!(
                        !changed.is_empty(),
                        "nenhum arquivo modificado detectado; informe `path` para salvar um checkpoint específico."
                    );
                    changed
                        .into_iter()
                        .filter_map(|rel| self.guard.resolve(&rel, true).ok())
                        .collect()
                };
                let id = self.history.record_before_edit(
                    &self.guard,
                    label.unwrap_or("checkpoint manual"),
                    &targets,
                )?;
                Ok(format!(
                    "CHECKPOINT OK: snapshot #{id} ({} arquivo(s) salvos)",
                    targets.len()
                ))
            }
            "undo" | "rollback" => {
                anyhow::ensure!(self.policy.can_write(), "undo bloqueado em política readonly");
                self.history.undo(&self.guard, snapshot_id)
            }
            other => bail!("ação inválida em `history`: {other:?}. Use status, diff, list, checkpoint ou undo."),
        }
    }
}

fn tool_def(name: &str, description: &str, input_schema: Value) -> Value {
    json!({
        "name": name,
        "description": description,
        "inputSchema": input_schema,
    })
}

#[cfg(test)]
mod e2e_tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_ws(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("strata_dev_{tag}_{}_{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn python_end_to_end_scaffold_edit_fail_diagnose_fix_undo() {
        let dir = temp_ws("py");
        let env = DevEnv::new(DevConfig::new(&dir, DevPolicy::Safe)).unwrap();

        // 1. Scaffold projeto Python completo
        let (out, err) = env.call("scaffold", &json!({"template": "python", "name": "calc"}));
        assert!(!err, "scaffold falhou: {out}");
        assert!(out.contains("SCAFFOLD OK"));

        // 2. Mapa do projeto detecta Python e símbolos
        let (map, err) = env.call("project_map", &json!({}));
        assert!(!err, "project_map falhou: {map}");
        assert!(map.contains("python"));
        assert!(map.contains("add@L"));

        // 3. Leitura cirúrgica por símbolo
        let (rd, err) = env.call("code_read", &json!({"path": "src/app.py", "symbol": "add"}));
        assert!(!err, "code_read falhou: {rd}");
        assert!(rd.contains("def add"));

        // 4. Introduz bug com indentação propositalmente desalinhada para testar fallback tolerante
        let (ed, err) = env.call("code_edit", &json!({
            "path": "src/app.py",
            "old_text": "return a + b",
            "new_text": "return a - b"
        }));
        assert!(!err, "code_edit falhou: {ed}");
        assert!(ed.contains("EDIT OK"));

        // 5. `check(action="test")` deve falhar e devolver diagnóstico estruturado com snippet
        let (chk, err) = env.call("check", &json!({"action": "test"}));
        assert!(!err, "tool check retornou erro de protocolo: {chk}");
        assert!(chk.contains("STATUS: FAIL"), "esperado FAIL: {chk}");

        // 6. `history(action="undo")` desfaz o bug instantaneamente
        let (undo, err) = env.call("history", &json!({"action": "undo"}));
        assert!(!err, "undo falhou: {undo}");
        assert!(undo.contains("UNDO OK"));

        // 7. Re-executa testes -> PASS!
        let (chk2, err) = env.call("check", &json!({"action": "test"}));
        assert!(!err, "check pós-undo falhou: {chk2}");
        assert!(chk2.contains("STATUS: PASS"), "esperado PASS: {chk2}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exec_enforces_timeout_and_flood_protection() {
        let dir = temp_ws("limits");
        let mut cfg = DevConfig::new(&dir, DevPolicy::Safe);
        cfg.limits.exec_timeout_secs = 1;
        cfg.limits.timeout_secs = 2;
        cfg.limits.max_flood_bytes = 64 * 1024;
        let env = DevEnv::new(cfg).unwrap();

        let (t_out, err) = env.call("exec", &json!({"command": "sleep 5", "timeout_secs": 1}));
        assert!(!err);
        assert!(t_out.contains("TIMEOUT"), "esperado TIMEOUT: {t_out}");

        let (f_out, err) = env.call("exec", &json!({"command": "python3 -c \"print('A'*100000)\""}));
        assert!(!err);
        assert!(f_out.contains("ABORTED"), "esperado ABORTED por flood: {f_out}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn readonly_policy_hides_and_blocks_mutations() {
        let dir = temp_ws("ro");
        let env = DevEnv::new(DevConfig::new(&dir, DevPolicy::ReadOnly)).unwrap();
        let schemas = env.tool_schemas();
        let names: Vec<&str> = schemas
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert!(names.contains(&"project_map"));
        assert!(!names.contains(&"code_edit"));
        assert!(!names.contains(&"exec"));

        let (_, is_err) = env.call("code_write", &json!({"path": "a.txt", "content": "x"}));
        assert!(is_err);
        let (_, is_err) = env.call("exec", &json!({"command": "echo oi"}));
        assert!(is_err);
        // `web_search` / `web_fetch` ficam ocultos e bloqueados sem `--dev-web`.
        assert!(!names.contains(&"web_search"));
        let (_, is_err) = env.call("web_search", &json!({"query": "rust"}));
        assert!(is_err);

        let mut cfg_web = DevConfig::new(&dir, DevPolicy::Safe);
        cfg_web.allow_web = true;
        let env_web = DevEnv::new(cfg_web).unwrap();
        let web_names: Vec<String> = env_web
            .tool_schemas()
            .iter()
            .filter_map(|t| t["name"].as_str().map(String::from))
            .collect();
        assert!(web_names.contains(&"task_state".into()));
        assert!(web_names.contains(&"web_search".into()));
        assert!(web_names.contains(&"web_fetch".into()));
        let (st_out, err) = env_web.call("task_state", &json!({
            "action": "set_plan",
            "goal": "Testar persistência",
            "tasks": ["Passo 1", "Passo 2"]
        }));
        assert!(!err, "task_state set_plan falhou: {st_out}");
        assert!(st_out.contains("[>] #1: Passo 1"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rust_end_to_end_scaffold_compile_error_snippet_and_fix() {
        let dir = temp_ws("rs");
        let env = DevEnv::new(DevConfig::new(&dir, DevPolicy::Safe)).unwrap();

        let (out, err) = env.call("scaffold", &json!({"template": "rust", "name": "mini_calc"}));
        assert!(!err, "scaffold rust falhou: {out}");

        // Introduz erro de compilação proposital (variável inexistente `z`)
        let (ed, err) = env.call("code_edit", &json!({
            "path": "src/lib.rs",
            "old_text": "    a + b",
            "new_text": "    a + z"
        }));
        assert!(!err, "code_edit rust falhou: {ed}");

        // `check(action="check")` deve parsear o JSON do rustc e já embutir snippet com `>>` e símbolo `add`
        let (chk, err) = env.call("check", &json!({"action": "check"}));
        assert!(!err, "check falhou: {chk}");
        assert!(chk.contains("STATUS: FAIL"), "esperado FAIL: {chk}");
        assert!(chk.contains("E0425"), "esperado código E0425: {chk}");
        assert!(chk.contains("src/lib.rs"), "esperado arquivo no diagnóstico: {chk}");
        assert!(chk.contains(">>"), "esperado snippet destacado: {chk}");
        assert!(chk.contains("`add`"), "esperado nome do símbolo afetado: {chk}");

        // Corrige usando substituição por faixa de linhas
        let (fix, err) = env.call("code_edit", &json!({
            "path": "src/lib.rs",
            "start_line": 2,
            "end_line": 2,
            "new_text": "    a + b"
        }));
        assert!(!err, "correção por linha falhou: {fix}");

        // Valida com `check(action="test")`
        let (tst, err) = env.call("check", &json!({"action": "test"}));
        assert!(!err, "test falhou: {tst}");
        assert!(tst.contains("STATUS: PASS"), "esperado PASS: {tst}");

        // Testa `debug` com análise estática de stacktrace + histórico de arquivos alterados
        let (dbg, err) = env.call("debug", &json!({
            "error_text": "thread 'tests::adds_numbers' panicked at src/lib.rs:9:9: assertion failed"
        }));
        assert!(!err, "debug falhou: {dbg}");
        assert!(dbg.contains("src/lib.rs:9"), "esperado localização no debug: {dbg}");
        assert!(dbg.contains(">>"), "esperado snippet no debug: {dbg}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
