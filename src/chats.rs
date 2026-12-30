//! The chat page's chats and projects on disk: `chats/<id>.json` and `projects/<id>.json`, one per file, beside the
//! sandbox's `workspaces/`. A project `{id, name, at, system, folder?}` groups chats (a chat's `project`); its chats
//! share its instructions and one folder (see `sandbox::workspace`).
use crate::sandbox::{Fail, chat_ok};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

type R<T> = Result<T, Fail>;
const CHATS: &str = "chats";
const PROJECTS: &str = "projects";

/// The file of `id` in folder `dir` (`chats` or `projects`).
fn file(root: &Path, dir: &str, id: &str) -> R<PathBuf> {
    if !chat_ok(id) {
        let kind = if dir == CHATS { "chat" } else { "project" };
        return Err(("400 Bad Request", format!("{kind} id must be 6 to 40 letters a-z and digits")));
    }
    Ok(root.join(dir).join(format!("{id}.json")))
}

fn io(e: std::io::Error) -> Fail { ("500 Internal Server Error", e.to_string()) }

/// Every object in `dir`, whole, with `id` from its file name, newest first; with `q`, only files that hold it (any case).
fn all(root: &Path, dir: &str, q: Option<&str>) -> Vec<Value> {
    let q = q.map(str::to_lowercase).filter(|q| !q.is_empty());
    let mut out: Vec<Value> = std::fs::read_dir(root.join(dir)).into_iter().flatten().flatten().filter_map(|e| {
        let id = e.file_name().to_str()?.strip_suffix(".json")?.to_string();
        if !chat_ok(&id) || !e.file_type().ok()?.is_file() { return None; }
        let t = std::fs::read_to_string(e.path()).ok()?;
        if let Some(q) = &q && !t.to_lowercase().contains(q.as_str()) { return None; }
        let mut v: Value = serde_json::from_str(&t).ok()?;
        v.as_object_mut()?.insert("id".into(), id.into());
        Some(v)
    }).collect();
    out.sort_by(|a, b| b["at"].as_f64().unwrap_or(0.).total_cmp(&a["at"].as_f64().unwrap_or(0.)));
    out
}

/// `{id, title, at, project}` of each chat, newest first; with `q`, only chats whose file holds it (any case).
pub fn list(root: &Path, q: Option<&str>) -> Vec<Value> {
    all(root, CHATS, q).into_iter().map(|v| json!({"id": v["id"], "title": v["title"], "at": v["at"], "project": v["project"]})).collect()
}

/// Every project, whole, newest first.
pub fn projects(root: &Path) -> Vec<Value> { all(root, PROJECTS, None) }

pub fn read(root: &Path, dir: &str, id: &str) -> R<Value> {
    let t = std::fs::read_to_string(file(root, dir, id)?).map_err(|_| ("404 Not Found", format!("no {} {id}", &dir[..dir.len() - 1])))?;
    serde_json::from_str(&t).map_err(|e| ("500 Internal Server Error", format!("{id}: {e}")))
}

/// Saves `v` (an object with a valid `id`) in `dir` through a temporary file renamed into place.
pub fn write(root: &Path, dir: &str, v: &Value) -> R<()> {
    if !v.is_object() { return Err(("400 Bad Request", "must be an object".into())); }
    let f = file(root, dir, v["id"].as_str().unwrap_or_default())?;
    std::fs::create_dir_all(f.parent().unwrap()).map_err(io)?;
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = f.with_extension(format!("{}.{seq}.tmp", std::process::id()));
    let result = (|| {
        use std::io::Write;
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut out = options.open(&tmp)?;
        out.write_all(v.to_string().as_bytes())?;
        out.sync_all()?;
        drop(out);
        std::fs::rename(&tmp, &f)?;
        #[cfg(unix)]
        std::fs::File::open(f.parent().unwrap())?.sync_all()?;
        Ok(())
    })();
    result.map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        io(e)
    })
}

pub fn delete(root: &Path, dir: &str, id: &str) -> R<()> {
    match std::fs::remove_file(file(root, dir, id)?) {
        Err(e) if dir == CHATS && e.kind() == std::io::ErrorKind::NotFound => Err(("404 Not Found", "chat not found".into())),
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(io(e)),
        _ => Ok(()),
    }
}

/// Saves a project. A `folder` (a folder on this computer the project's commands work in) must pass
/// `sandbox::project_folder` (no other project's folder overlaps it); it is kept as its full real path.
pub fn project_write(root: &Path, p: &Value) -> R<()> {
    if !p.is_object() { return Err(("400 Bad Request", "must be an object".into())); }
    let id = p["id"].as_str().unwrap_or_default();
    let _ = file(root, PROJECTS, id)?;
    let mut p = p.clone();
    match &p["folder"] {
        Value::Null => {}
        Value::String(f) if f.is_empty() => {}
        Value::String(f) => { let r = crate::sandbox::project_folder(root, id, f)?; p["folder"] = r.to_string_lossy().into(); }
        _ => return Err(("400 Bad Request", "folder must be a path".into())),
    }
    write(root, PROJECTS, &p)
}

/// Deletes a project and its managed folder `workspaces/<id>`. Its chats stay, without a project. A folder on this
/// computer is never touched.
pub fn project_delete(root: &Path, id: &str) -> R<()> {
    let has_migration_backup = read(root, PROJECTS, id).is_ok_and(|p| p["migration_backup"] == true);
    delete(root, PROJECTS, id)?;
    for mut c in all(root, CHATS, None).into_iter().filter(|c| c["project"] == id) {
        c.as_object_mut().unwrap().remove("project");
        write(root, CHATS, &c)?;
    }
    if has_migration_backup { return Ok(()); }
    match std::fs::remove_dir_all(root.join("workspaces").join(id)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(io(e)),
        _ => Ok(()),
    }
}

const PROJECT_SETTINGS: &str = "settings";
const PROJECT_ROOT_ID: &str = "projectroot";
static PROVISION: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn provision(root: &Path, request: &Value) -> R<Value> {
    let _guard = PROVISION.lock().unwrap_or_else(|poison| poison.into_inner());
    let id = request["id"].as_str().unwrap_or_default();
    let mut project = read(root, PROJECTS, id)?;
    if let Some(folder) = project["folder"].as_str().filter(|f| !f.is_empty()) {
        let path = crate::sandbox::project_folder(root, id, folder)?;
        return Ok(json!({"folder": path}));
    }
    let settings = read(root, PROJECT_SETTINGS, PROJECT_ROOT_ID)?;
    let base = crate::sandbox::real_folder(root, settings["folder"].as_str().unwrap_or_default())?;
    let name = request["name"].as_str().unwrap_or_else(|| project["name"].as_str().unwrap_or("project"));
    let slug: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' }).take(48).collect();
    let destination = base.join(format!("{}-{id}", slug.trim_matches('-')));
    let source = root.join("workspaces").join(id);
    let _source = crate::sandbox::Busy::run(&crate::sandbox::lock_key(&source))?;
    let source_exists = std::fs::symlink_metadata(&source).is_ok();
    if source_exists && request["migrate"] != true {
        return Err(("409 Conflict", format!("Existing workspace {}. Confirm migration to {}. The original will be retained.", source.display(), destination.display())));
    }
    std::fs::create_dir(&destination).map_err(io)?;
    let result = (|| {
        if source_exists {
            copy_workspace(&source, &destination).map_err(io)?;
        }
        project["folder"] = destination.to_string_lossy().into();
        project["migration_backup"] = source_exists.into();
        project_write(root, &project)?;
        Ok(json!({"folder": destination, "backup": source_exists.then_some(source)}))
    })();
    // After a save error, the rename may already have happened. Preserve the
    // destination whenever the published project record points to it.
    if result.is_err() && !read(root, PROJECTS, id).is_ok_and(|p| p["folder"] == project["folder"]) {
        let _ = std::fs::remove_dir_all(&destination);
    }
    result
}

fn copy_workspace(source: &Path, destination: &Path) -> std::io::Result<()> {
    if !std::fs::symlink_metadata(source)?.file_type().is_dir() {
        return Err(std::io::Error::other("workspace is not a real directory"));
    }
    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        let target = destination.join(entry.file_name());
        let kind = entry.file_type()?;
        if kind.is_dir() {
            std::fs::create_dir(&target)?;
            copy_workspace(&entry.path(), &target)?;
        } else if kind.is_file() {
            let from = entry.path();
            let before = entry.metadata()?.len();
            if std::fs::copy(&from, &target)? != before || std::fs::metadata(&from)?.len() != before {
                return Err(std::io::Error::other("workspace changed during copy"));
            }
            std::fs::File::open(&target)?.sync_all()?;
            verify_copy(&from, &target)?;
        } else {
            return Err(std::io::Error::other("migration refuses links and special files"));
        }
    }
    #[cfg(unix)]
    std::fs::File::open(destination)?.sync_all()?;
    Ok(())
}

fn verify_copy(source: &Path, target: &Path) -> std::io::Result<()> {
    use std::io::{BufRead, BufReader};
    let mut a = BufReader::new(std::fs::File::open(source)?);
    let mut b = BufReader::new(std::fs::File::open(target)?);
    loop {
        let left = a.fill_buf()?;
        let right = b.fill_buf()?;
        let n = left.len().min(right.len());
        if left[..n] != right[..n] || (n == 0 && left.len() != right.len()) {
            return Err(std::io::Error::other("migration copy does not match the original"));
        }
        if n == 0 { return Ok(()); }
        a.consume(n);
        b.consume(n);
    }
}

/// A route this module answers.
pub fn route(method: &str, route: &str) -> bool {
    matches!((method, route), ("GET", "/api/chats" | "/api/chat" | "/api/projects" | "/api/project-root") | ("POST", "/api/chat" | "/api/chat/delete" | "/api/project" | "/api/project/delete" | "/api/project-root" | "/api/project/provision"))
}

/// Answers one request (the caller has checked who may ask): status and JSON body.
pub fn answer(root: &Path, method: &str, path: &str, body: &[u8]) -> (&'static str, Value) {
    let route = path.split('?').next().unwrap_or_default();
    let v: Value = serde_json::from_slice(body).unwrap_or_default();
    let id = v["id"].as_str().unwrap_or_default();
    let ok = |_| json!({"ok": true});
    let r = match (method, route) {
        ("GET", "/api/chats") => Ok(json!({"chats": list(root, crate::sandbox::query(path, "q").as_deref())})),
        ("GET", "/api/chat") => read(root, CHATS, &crate::sandbox::query(path, "id").unwrap_or_default()),
        ("POST", "/api/chat") => write(root, CHATS, &v).map(ok),
        ("POST", "/api/chat/delete") => delete(root, CHATS, id).map(ok),
        ("GET", "/api/projects") => Ok(json!({"projects": projects(root)})),
        ("GET", "/api/project-root") => match read(root, PROJECT_SETTINGS, PROJECT_ROOT_ID) {
            Err(("404 Not Found", _)) => Ok(json!({"folder": null, "suggestion": std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(|h| PathBuf::from(h).join("RustingStrata").join("Projetos"))})),
            result => result,
        },
        ("POST", "/api/project-root") if v["confirmed"] == true => crate::sandbox::create_project_base(root, v["folder"].as_str().unwrap_or_default())
            .and_then(|folder| {
                let settings = json!({"id": PROJECT_ROOT_ID, "folder": folder});
                write(root, PROJECT_SETTINGS, &settings)?;
                Ok(settings)
            }),
        ("POST", "/api/project/provision") => provision(root, &v),
        ("POST", "/api/project") => project_write(root, &v).map(ok),
        ("POST", "/api/project/delete") => project_delete(root, id).map(ok),
        _ => Err(("404 Not Found", "no such route".into())),
    };
    r.map_or_else(|(st, m)| (st, json!({"error": {"message": m, "type": if st.starts_with('4') { "invalid_request_error" } else { "server_error" }}})), |v| ("200 OK", v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migration_requires_confirmation_retains_source_and_is_idempotent() {
        let base = std::env::temp_dir().join(format!("strata-migration-{}", std::process::id()));
        let root = base.join("store");
        let projects = base.join("projects");
        let source = root.join("workspaces/proj0001");
        std::fs::create_dir_all(&projects).unwrap();
        std::fs::create_dir_all(&source).unwrap();
        std::fs::write(source.join("game.js"), "existing").unwrap();
        write(&root, PROJECT_SETTINGS, &json!({"id": PROJECT_ROOT_ID, "folder": projects})).unwrap();
        project_write(&root, &json!({"id":"proj0001", "name":"Game"})).unwrap();
        assert_eq!(provision(&root, &json!({"id":"proj0001"})).unwrap_err().0, "409 Conflict");
        let result = provision(&root, &json!({"id":"proj0001", "migrate":true})).unwrap();
        let dest = Path::new(result["folder"].as_str().unwrap());
        assert_eq!(std::fs::read_to_string(dest.join("game.js")).unwrap(), "existing");
        assert_eq!(provision(&root, &json!({"id":"proj0001"})).unwrap()["folder"], result["folder"]);
        project_delete(&root, "proj0001").unwrap();
        assert!(source.join("game.js").exists() && dest.join("game.js").exists());
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn store_round_trip() {
        let root = std::env::temp_dir().join(format!("strata-chats-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        assert!(list(&root, None).is_empty());
        let a = json!({"id": "chat0001", "title": "Old", "at": 1, "nodes": [{"role": "user", "content": "Hello Brass"}]});
        let b = json!({"id": "chat0002", "title": "New", "at": 2, "nodes": [], "project": "proj0001"});
        write(&root, CHATS, &a).unwrap();
        write(&root, CHATS, &b).unwrap();
        assert_eq!(read(&root, CHATS, "chat0001").unwrap(), a);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let permissions = std::fs::metadata(file(&root, CHATS, "chat0001").unwrap())
                .unwrap()
                .permissions();
            assert_eq!(permissions.mode() & 0o777, 0o600);
        }
        let (ia, ib) = (json!({"id": "chat0001", "title": "Old", "at": 1, "project": null}), json!({"id": "chat0002", "title": "New", "at": 2, "project": "proj0001"}));
        assert_eq!(list(&root, None), [ib.clone(), ia.clone()]);
        assert_eq!(list(&root, Some("bRASS")), [ia]);
        assert!(list(&root, Some("nothing")).is_empty());
        write(&root, CHATS, &json!({"id": "chat0001", "title": "Changed", "at": 3})).unwrap();
        assert_eq!(read(&root, CHATS, "chat0001").unwrap()["title"], "Changed");
        assert!(write(&root, CHATS, &json!({"id": "../x", "at": 1})).is_err());
        assert!(read(&root, CHATS, "../../etc/passwd").is_err());
        assert_eq!(read(&root, CHATS, "chat9999").unwrap_err().0, "404 Not Found");
        delete(&root, CHATS, "chat0001").unwrap();
        assert_eq!(delete(&root, CHATS, "chat0001").unwrap_err().0, "404 Not Found");
        assert_eq!(list(&root, None).len(), 1);
        assert_eq!(answer(&root, "GET", "/api/chat?id=chat0002", b"").1["title"], "New");
        assert_eq!(answer(&root, "POST", "/api/chat/delete", br#"{"id": "BAD"}"#).0, "400 Bad Request");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn projects_round_trip_and_delete() {
        let root = std::env::temp_dir().join(format!("strata-projects-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let p = |id: &str, at: u64, folder: &str| json!({"id": id, "name": "P", "at": at, "system": "Be brief.", "folder": folder});
        assert_eq!(answer(&root, "POST", "/api/project", p("proj0001", 1, "").to_string().as_bytes()).0, "200 OK");
        assert_eq!(answer(&root, "POST", "/api/project", p("proj0002", 2, "").to_string().as_bytes()).0, "200 OK");
        let got = answer(&root, "GET", "/api/projects", b"").1;
        assert_eq!(got["projects"].as_array().unwrap().iter().map(|p| p["id"].as_str().unwrap()).collect::<Vec<_>>(), ["proj0002", "proj0001"]);
        assert_eq!(got["projects"][1]["system"], "Be brief.");
        // A folder that is not one, a relative path, the store and the disk root are refused.
        for f in ["relative/x", "/no/such/folder/here", "/"] { assert_eq!(project_write(&root, &p("proj0003", 3, f)).unwrap_err().0, "400 Bad Request", "{f}"); }
        assert!(project_write(&root, &p("proj0003", 3, &root.to_string_lossy())).is_err());
        assert!(project_write(&root, &json!({"id": "proj0003", "folder": 5})).is_err());
        assert!(project_write(&root, &p("BAD", 3, "")).is_err());
        // A real folder is kept as its full path; deleting its project leaves it alone.
        let real = std::env::temp_dir().join(format!("strata-projects-real-{}/r", std::process::id()));
        std::fs::create_dir_all(real.join("sub")).unwrap();
        std::fs::write(real.join("keep.txt"), "k").unwrap();
        project_write(&root, &p("proj0003", 3, &format!("{}/sub/..", real.display()))).unwrap();
        assert_eq!(read(&root, PROJECTS, "proj0003").unwrap()["folder"], std::fs::canonicalize(&real).unwrap().to_string_lossy().as_ref());
        // Another project cannot take the same folder, one inside it or one around it.
        std::fs::create_dir_all(real.join("in")).unwrap();
        for f in [real.clone(), real.join("in"), real.join("..")] {
            assert_eq!(project_write(&root, &p("proj0004", 4, &f.to_string_lossy())).unwrap_err().1, "another project already uses this folder");
        }
        project_write(&root, &p("proj0003", 5, &real.to_string_lossy())).unwrap();
        std::fs::create_dir_all(root.join("workspaces/proj0003")).unwrap();
        project_delete(&root, "proj0003").unwrap();
        assert!(real.join("keep.txt").exists() && !root.join("workspaces/proj0003").exists());
        // Deleting a project deletes its managed folder; its chats stay, without a project.
        write(&root, CHATS, &json!({"id": "chat0001", "title": "c", "at": 1, "project": "proj0001"})).unwrap();
        write(&root, CHATS, &json!({"id": "chat0002", "title": "d", "at": 2, "project": "proj0002"})).unwrap();
        std::fs::create_dir_all(root.join("workspaces/proj0001")).unwrap();
        std::fs::write(root.join("workspaces/proj0001/f.txt"), "x").unwrap();
        assert_eq!(answer(&root, "POST", "/api/project/delete", br#"{"id": "proj0001"}"#).0, "200 OK");
        assert!(!root.join("workspaces/proj0001").exists());
        assert!(read(&root, CHATS, "chat0001").unwrap().get("project").is_none());
        assert_eq!(read(&root, CHATS, "chat0002").unwrap()["project"], "proj0002");
        assert_eq!(projects(&root).len(), 1);
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(real.parent().unwrap());
    }

    #[test]
    fn concurrent_writes_to_same_chat_never_collide() {
        let root = std::env::temp_dir().join(format!("strata-chats-conc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let root = std::sync::Arc::new(root);
        let handles: Vec<_> = (0..8).map(|t| {
            let root = root.clone();
            std::thread::spawn(move || {
                for n in 0..40 {
                    let payload = "x".repeat(64 + (t * 17 + n) % 512);
                    let v = json!({"id": "chat0001", "title": format!("t{t}-{n}"), "at": n, "body": payload});
                    write(&root, CHATS, &v).unwrap_or_else(|e| panic!("thread {t} iter {n}: {e:?}"));
                }
            })
        }).collect();
        for h in handles { h.join().unwrap(); }
        let saved = read(&root, CHATS, "chat0001").unwrap();
        assert_eq!(saved["id"], "chat0001");
        let leftover_tmp: Vec<_> = std::fs::read_dir(root.join(CHATS)).unwrap().flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp")).collect();
        assert!(leftover_tmp.is_empty(), "leftover tmp files: {leftover_tmp:?}");
        let _ = std::fs::remove_dir_all(&*root);
    }

    #[test]
    fn project_write_validates_object_and_id_before_folder() {
        let root = std::env::temp_dir().join(format!("strata-projects-order-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(project_write(&root, &json!("not-an-object")).unwrap_err(), ("400 Bad Request", "must be an object".into()));
        assert_eq!(
            project_write(&root, &json!({"id": "BAD", "folder": "/no/such/folder/here"})).unwrap_err(),
            ("400 Bad Request", "project id must be 6 to 40 letters a-z and digits".into())
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
