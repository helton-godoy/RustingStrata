//! Snapshots locais automáticos e integração leve com Git.
//! Garante reversibilidade instantânea (`undo`) mesmo em workspaces sem repositório Git,
//! protegendo contra edições destrutivas de modelos pequenos.

use crate::dev_tools::context::compact_output;
use crate::dev_tools::security::{INTERNAL_DIR, PathGuard};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_SNAPSHOTS: usize = 40;

#[derive(Clone, Serialize, Deserialize)]
struct SnapshotFile {
    rel: String,
    /// `None` significa que o arquivo não existia antes da edição (no undo, será removido).
    existed: bool,
    /// Nome do blob salvo dentro da pasta do snapshot (quando `existed == true`).
    blob: Option<String>,
}

#[derive(Clone, Serialize, Deserialize)]
struct SnapshotMeta {
    id: u64,
    at_unix: u64,
    label: String,
    files: Vec<SnapshotFile>,
}

pub struct HistoryManager {
    root: PathBuf,
    lock: Mutex<()>,
}

impl HistoryManager {
    pub fn new(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            lock: Mutex::new(()),
        }
    }

    fn snap_root(&self) -> PathBuf {
        self.root.join(INTERNAL_DIR).join("snapshots")
    }

    /// Garante que `.strata-dev/` não suje `git status` em repositórios Git, usando `.git/info/exclude`.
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
        updated.push_str(&format!("# Snapshots locais das dev tools do RustingStrata\n{entry}\n"));
        let _ = std::fs::write(&exclude, updated);
    }

    /// Salva um snapshot de um ou mais caminhos antes de modificá-los. Retorna o ID do snapshot.
    pub fn record_before_edit(&self, guard: &PathGuard, label: &str, targets: &[PathBuf]) -> Result<u64> {
        let _g = self.lock.lock().unwrap();
        self.ensure_git_exclude();
        let dir = self.snap_root();
        std::fs::create_dir_all(&dir)?;

        let next_id = self.list_meta_unlocked().last().map_or(1, |m| m.id + 1);
        let snap_dir = dir.join(format!("{next_id:06}"));
        std::fs::create_dir_all(&snap_dir)?;

        let mut files = Vec::new();
        for (idx, path) in targets.iter().enumerate() {
            let rel = guard.rel_display(path);
            if path.is_file() {
                let bytes = std::fs::read(path)
                    .with_context(|| format!("falha ao capturar snapshot de {rel}"))?;
                let blob_name = format!("f{idx:04}.blob");
                std::fs::write(snap_dir.join(&blob_name), bytes)?;
                files.push(SnapshotFile {
                    rel,
                    existed: true,
                    blob: Some(blob_name),
                });
            } else {
                files.push(SnapshotFile {
                    rel,
                    existed: false,
                    blob: None,
                });
            }
        }

        let at_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let meta = SnapshotMeta {
            id: next_id,
            at_unix,
            label: label.to_string(),
            files,
        };
        std::fs::write(snap_dir.join("meta.json"), serde_json::to_vec_pretty(&meta)?)?;
        self.prune_unlocked();
        Ok(next_id)
    }

    /// Restaura o último snapshot (ou um ID específico) revertendo os arquivos salvos.
    pub fn undo(&self, guard: &PathGuard, target_id: Option<u64>) -> Result<String> {
        let _g = self.lock.lock().unwrap();
        let list = self.list_meta_unlocked();
        if list.is_empty() {
            bail!("não há snapshots locais disponíveis para desfazer");
        }
        let chosen = match target_id {
            Some(id) => list
                .iter()
                .find(|m| m.id == id)
                .cloned()
                .with_context(|| format!("snapshot #{id} não encontrado"))?,
            None => list.last().unwrap().clone(),
        };
        let snap_dir = self.snap_root().join(format!("{:06}", chosen.id));
        let mut restored = Vec::new();
        let mut removed = Vec::new();

        for f in &chosen.files {
            let abs = guard.resolve(&f.rel, false)?;
            if f.existed {
                let blob = f
                    .blob
                    .as_deref()
                    .context("snapshot corrompido: blob ausente")?;
                let data = std::fs::read(snap_dir.join(blob))
                    .with_context(|| format!("falha ao ler blob do snapshot #{}", chosen.id))?;
                if let Some(parent) = abs.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&abs, data)?;
                restored.push(f.rel.clone());
            } else if abs.exists() {
                std::fs::remove_file(&abs)?;
                removed.push(f.rel.clone());
            }
        }

        // Remove o snapshot aplicado se era o mais recente para que chamadas consecutivas de `undo`
        // caminhem para trás na pilha naturalmente.
        if list.last().is_some_and(|m| m.id == chosen.id) {
            let _ = std::fs::remove_dir_all(&snap_dir);
        }

        let mut out = format!("UNDO OK: snapshot #{} ({})\n", chosen.id, chosen.label);
        if !restored.is_empty() {
            out.push_str(&format!("  restaurados: {}\n", restored.join(", ")));
        }
        if !removed.is_empty() {
            out.push_str(&format!("  removidos (criados após snapshot): {}\n", removed.join(", ")));
        }
        Ok(out)
    }

    pub fn list_summary(&self, limit: usize) -> String {
        let _g = self.lock.lock().unwrap();
        let list = self.list_meta_unlocked();
        if list.is_empty() {
            return "(sem snapshots locais)".into();
        }
        let mut out = String::new();
        for m in list.iter().rev().take(limit) {
            let files: Vec<&str> = m.files.iter().map(|f| f.rel.as_str()).take(5).collect();
            let extra = if m.files.len() > 5 {
                format!(" (+{})", m.files.len() - 5)
            } else {
                String::new()
            };
            out.push_str(&format!(
                "  #{} [{}] -> {}{}\n",
                m.id,
                m.label,
                files.join(", "),
                extra
            ));
        }
        out
    }

    pub fn recent_changed_files(&self) -> Vec<String> {
        if let Some(out) = self.git(&["status", "--porcelain"]) {
            let files: Vec<String> = out
                .lines()
                .filter_map(|l| l.get(3..).map(|s| s.trim().to_string()))
                .filter(|s| !s.is_empty())
                .collect();
            if !files.is_empty() {
                return files;
            }
        }
        let _g = self.lock.lock().unwrap();
        let list = self.list_meta_unlocked();
        let mut seen = std::collections::BTreeSet::new();
        for m in list.iter().rev().take(5) {
            for f in &m.files {
                seen.insert(f.rel.clone());
            }
        }
        seen.into_iter().collect()
    }

    pub fn status(&self, max_bytes: usize) -> String {
        let mut out = String::new();
        if let Some(st) = self.git(&["status", "-sb"]) {
            out.push_str("[git status]\n");
            out.push_str(&compact_output(&st, max_bytes / 2));
            out.push('\n');
        } else {
            out.push_str("[git] workspace não é um repositório git\n");
        }
        out.push_str("[snapshots locais]\n");
        out.push_str(&self.list_summary(8));
        compact_output(&out, max_bytes)
    }

    pub fn diff(&self, path: Option<&str>, max_bytes: usize) -> String {
        if self.root.join(".git").exists() {
            let mut args = vec!["diff", "--no-color", "--stat"];
            if let Some(p) = path.filter(|s| !s.trim().is_empty()) {
                args.push("--");
                args.push(p.trim());
            }
            let stat = self.git(&args).unwrap_or_default();
            let mut dargs = vec!["diff", "--no-color", "-U2"];
            if let Some(p) = path.filter(|s| !s.trim().is_empty()) {
                dargs.push("--");
                dargs.push(p.trim());
            }
            let body = self.git(&dargs).unwrap_or_default();
            if stat.trim().is_empty() && body.trim().is_empty() {
                return "DIFF: nenhuma alteração pendente no git (working tree limpo).".into();
            }
            let combined = format!("[diff --stat]\n{}\n\n[diff]\n{}", stat.trim(), body.trim());
            return compact_output(&combined, max_bytes);
        }
        format!(
            "Workspace sem Git. Últimos snapshots locais:\n{}",
            self.list_summary(8)
        )
    }

    fn git(&self, args: &[&str]) -> Option<String> {
        if !self.root.join(".git").exists() {
            return None;
        }
        let out = Command::new("git")
            .args(args)
            .current_dir(&self.root)
            .env("GIT_PAGER", "cat")
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        Some(String::from_utf8_lossy(&out.stdout).to_string())
    }

    fn list_meta_unlocked(&self) -> Vec<SnapshotMeta> {
        let dir = self.snap_root();
        let Ok(rd) = std::fs::read_dir(&dir) else {
            return Vec::new();
        };
        let mut metas = Vec::new();
        for entry in rd.flatten() {
            let p = entry.path().join("meta.json");
            if let Ok(bytes) = std::fs::read(&p) {
                if let Ok(m) = serde_json::from_slice::<SnapshotMeta>(&bytes) {
                    metas.push(m);
                }
            }
        }
        metas.sort_by_key(|m| m.id);
        metas
    }

    fn prune_unlocked(&self) {
        let metas = self.list_meta_unlocked();
        if metas.len() <= MAX_SNAPSHOTS {
            return;
        }
        let remove_n = metas.len() - MAX_SNAPSHOTS;
        for m in metas.into_iter().take(remove_n) {
            let _ = std::fs::remove_dir_all(self.snap_root().join(format!("{:06}", m.id)));
        }
    }
}
