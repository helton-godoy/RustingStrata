//! Persistência de plano e estado de tarefas no workspace (`.strata-dev/task_state.json`).
//!
//! Permite que modelos locais (2B–35B) desenvolvam software de forma autônoma e contínua
//! sem perder o fio da meada após compactações de contexto, limites de rodadas, reinícios
//! do servidor ou troca de cliente (WebUI, OpenCode, Kilo, dev-mcp).

use crate::dev_tools::context::compact_output;
use crate::dev_tools::security::INTERNAL_DIR;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_TASKS: usize = 30;
const MAX_DECISIONS: usize = 20;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskItem {
    pub id: u32,
    pub title: String,
    /// `"pending"`, `"in_progress"`, `"done"` ou `"blocked"`.
    pub status: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub notes: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TaskState {
    #[serde(default)]
    pub goal: String,
    #[serde(default)]
    pub next_step: String,
    #[serde(default)]
    pub tasks: Vec<TaskItem>,
    #[serde(default)]
    pub decisions: Vec<String>,
    #[serde(default)]
    pub updated_at: u64,
}

pub struct StateStore {
    root: PathBuf,
    lock: Mutex<()>,
}

impl StateStore {
    pub fn new(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            lock: Mutex::new(()),
        }
    }

    fn path(&self) -> PathBuf {
        self.root.join(INTERNAL_DIR).join("task_state.json")
    }

    fn ensure_git_exclude(&self) {
        let exclude = self.root.join(".git/info/exclude");
        if !exclude.is_file() {
            return;
        }
        let Ok(content) = std::fs::read_to_string(&exclude) else {
            return;
        };
        let entry = format!("{INTERNAL_DIR}/");
        if content.lines().any(|l| l.trim() == entry || l.trim() == INTERNAL_DIR) {
            return;
        }
        let mut updated = content;
        if !updated.is_empty() && !updated.ends_with('\n') {
            updated.push('\n');
        }
        updated.push_str(&format!("# Estado local das dev tools do RustingStrata\n{entry}\n"));
        let _ = std::fs::write(&exclude, updated);
    }

    fn load_unlocked(&self) -> TaskState {
        let p = self.path();
        std::fs::read(&p)
            .ok()
            .and_then(|b| serde_json::from_slice::<TaskState>(&b).ok())
            .unwrap_or_default()
    }

    fn save_unlocked(&self, state: &TaskState) -> Result<()> {
        self.ensure_git_exclude();
        let p = self.path();
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&p, serde_json::to_vec_pretty(state)?)
            .with_context(|| format!("falha ao salvar {}", p.display()))
    }

    /// Lê o estado atual em formato ultracompacto pronto para o LLM (~150–300 tokens).
    pub fn get_summary(&self, max_bytes: usize) -> String {
        let _g = self.lock.lock().unwrap();
        let st = self.load_unlocked();
        if st.goal.is_empty() && st.tasks.is_empty() && st.decisions.is_empty() && st.next_step.is_empty() {
            return "TASK_STATE: vazio (nenhum plano salvo ainda). Use `task_state(action=\"set_plan\", goal=..., tasks=[...])` para iniciar um plano persistente.".into();
        }
        format_state(&st, max_bytes)
    }

    /// Define ou substitui o plano atual de desenvolvimento.
    pub fn set_plan(
        &self,
        goal: &str,
        tasks: Vec<String>,
        decisions: Option<Vec<String>>,
        next_step: Option<&str>,
        max_bytes: usize,
    ) -> Result<String> {
        let _g = self.lock.lock().unwrap();
        let goal = goal.trim();
        anyhow::ensure!(!goal.is_empty(), "parâmetro `goal` não pode ser vazio");

        let mut prev = self.load_unlocked();
        prev.goal = goal.to_string();
        if !tasks.is_empty() {
            prev.tasks = tasks
                .into_iter()
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .take(MAX_TASKS)
                .enumerate()
                .map(|(i, title)| TaskItem {
                    id: (i + 1) as u32,
                    title,
                    status: if i == 0 { "in_progress".into() } else { "pending".into() },
                    notes: String::new(),
                })
                .collect();
        }
        if let Some(decs) = decisions {
            prev.decisions = decs
                .into_iter()
                .map(|d| d.trim().to_string())
                .filter(|d| !d.is_empty())
                .take(MAX_DECISIONS)
                .collect();
        }
        if let Some(ns) = next_step {
            prev.next_step = ns.trim().to_string();
        } else if prev.next_step.is_empty() {
            prev.next_step = prev
                .tasks
                .iter()
                .find(|t| t.status != "done")
                .map(|t| t.title.clone())
                .unwrap_or_default();
        }
        prev.updated_at = now_unix();
        self.save_unlocked(&prev)?;
        Ok(format!("TASK_STATE SALVO:\n{}", format_state(&prev, max_bytes)))
    }

    /// Atualiza uma tarefa existente (por `task_id`), adiciona decisão ou atualiza `next_step`.
    pub fn update(
        &self,
        task_id: Option<u32>,
        status: Option<&str>,
        notes: Option<&str>,
        add_task: Option<&str>,
        decision: Option<&str>,
        next_step: Option<&str>,
        max_bytes: usize,
    ) -> Result<String> {
        let _g = self.lock.lock().unwrap();
        let mut st = self.load_unlocked();

        if let Some(st_raw) = status {
            let norm = normalize_status(st_raw)?;
            let id = task_id.context("informe `task_id` ao atualizar `status`")?;
            let item = st
                .tasks
                .iter_mut()
                .find(|t| t.id == id)
                .with_context(|| format!("tarefa #{id} não encontrada no plano"))?;
            item.status = norm.to_string();
            if let Some(n) = notes {
                item.notes = n.trim().to_string();
            }
            // Se a tarefa atual foi concluída e não há outra em andamento, promove a próxima pendente.
            if norm == "done" && !st.tasks.iter().any(|t| t.status == "in_progress") {
                if let Some(next_item) = st.tasks.iter_mut().find(|t| t.status == "pending") {
                    next_item.status = "in_progress".into();
                }
            }
        } else if let (Some(id), Some(n)) = (task_id, notes) {
            let item = st
                .tasks
                .iter_mut()
                .find(|t| t.id == id)
                .with_context(|| format!("tarefa #{id} não encontrada no plano"))?;
            item.notes = n.trim().to_string();
        }

        if let Some(title) = add_task.map(str::trim).filter(|s| !s.is_empty()) {
            anyhow::ensure!(st.tasks.len() < MAX_TASKS, "limite de {MAX_TASKS} tarefas atingido");
            let next_id = st.tasks.iter().map(|t| t.id).max().unwrap_or(0) + 1;
            st.tasks.push(TaskItem {
                id: next_id,
                title: title.to_string(),
                status: "pending".into(),
                notes: String::new(),
            });
        }

        if let Some(dec) = decision.map(str::trim).filter(|s| !s.is_empty()) {
            if !st.decisions.iter().any(|d| d == dec) {
                st.decisions.push(dec.to_string());
                if st.decisions.len() > MAX_DECISIONS {
                    let drop_n = st.decisions.len() - MAX_DECISIONS;
                    st.decisions.drain(..drop_n);
                }
            }
        }

        if let Some(ns) = next_step {
            st.next_step = ns.trim().to_string();
        } else if status.is_some() {
            st.next_step = st
                .tasks
                .iter()
                .find(|t| t.status == "in_progress")
                .or_else(|| st.tasks.iter().find(|t| t.status == "pending"))
                .map(|t| format!("#{} {}", t.id, t.title))
                .unwrap_or_else(|| "Todas as tarefas concluídas; rodar validação final.".into());
        }

        st.updated_at = now_unix();
        self.save_unlocked(&st)?;
        Ok(format!("TASK_STATE ATUALIZADO:\n{}", format_state(&st, max_bytes)))
    }

    /// Remove o arquivo de estado ao concluir um ciclo de desenvolvimento.
    pub fn clear(&self) -> Result<String> {
        let _g = self.lock.lock().unwrap();
        let p = self.path();
        if p.exists() {
            std::fs::remove_file(&p)?;
        }
        Ok("TASK_STATE LIMPO: plano anterior removido.".into())
    }

    /// Retorna contagem `(pendentes_ou_em_andamento, concluidas, total)` para metadados da UI.
    pub fn progress_counts(&self) -> (usize, usize, usize) {
        let _g = self.lock.lock().unwrap();
        let st = self.load_unlocked();
        let total = st.tasks.len();
        let done = st.tasks.iter().filter(|t| t.status == "done").count();
        let open = st.tasks.iter().filter(|t| matches!(t.status.as_str(), "pending" | "in_progress")).count();
        (open, done, total)
    }
}

fn normalize_status(raw: &str) -> Result<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "pending" | "todo" | "open" => Ok("pending"),
        "in_progress" | "doing" | "active" | "wip" => Ok("in_progress"),
        "done" | "completed" | "finished" | "ok" => Ok("done"),
        "blocked" | "paused" => Ok("blocked"),
        other => bail!("status inválido {other:?}: use pending, in_progress, done ou blocked"),
    }
}

fn format_state(st: &TaskState, max_bytes: usize) -> String {
    let mut out = String::new();
    if !st.goal.is_empty() {
        out.push_str(&format!("OBJETIVO: {}\n", st.goal));
    }
    let done = st.tasks.iter().filter(|t| t.status == "done").count();
    let total = st.tasks.len();
    if total > 0 {
        out.push_str(&format!("PROGRESSO: {done}/{total} concluídas\n"));
        for t in &st.tasks {
            let mark = match t.status.as_str() {
                "done" => "[x]",
                "in_progress" => "[>]",
                "blocked" => "[!]",
                _ => "[ ]",
            };
            if t.notes.is_empty() {
                out.push_str(&format!("  {mark} #{}: {}\n", t.id, t.title));
            } else {
                out.push_str(&format!("  {mark} #{}: {} ({})\n", t.id, t.title, t.notes));
            }
        }
    }
    if !st.decisions.is_empty() {
        out.push_str("DECISÕES:\n");
        for d in &st.decisions {
            out.push_str(&format!("  - {d}\n"));
        }
    }
    if !st.next_step.is_empty() {
        out.push_str(&format!("PRÓXIMO PASSO: {}\n", st.next_step));
    }
    compact_output(&out, max_bytes)
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_state_persists_plan_updates_and_auto_advances() {
        let dir = std::env::temp_dir().join(format!("strata_state_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let store = StateStore::new(&dir);
        assert!(store.get_summary(4096).contains("vazio"));

        let s1 = store
            .set_plan(
                "Implementar tabela domain_events",
                vec!["Ler especificação".into(), "Criar migração SQL".into(), "Rodar testes".into()],
                Some(vec!["Usar PostgreSQL JSONB para payload".into()]),
                None,
                4096,
            )
            .unwrap();
        assert!(s1.contains("[>] #1: Ler especificação"));
        assert!(s1.contains("[ ] #2: Criar migração SQL"));

        let s2 = store
            .update(Some(1), Some("done"), Some("docs lidos"), None, None, None, 4096)
            .unwrap();
        assert!(s2.contains("[x] #1: Ler especificação (docs lidos)"));
        assert!(s2.contains("[>] #2: Criar migração SQL"));
        assert!(s2.contains("PROGRESSO: 1/3"));

        // Novo StateStore no mesmo diretório lê o estado persistido em disco.
        let reloaded = StateStore::new(&dir);
        assert_eq!(reloaded.progress_counts(), (2, 1, 3));
        assert!(reloaded.get_summary(4096).contains("PostgreSQL JSONB"));

        reloaded.clear().unwrap();
        assert_eq!(reloaded.progress_counts(), (0, 0, 0));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
