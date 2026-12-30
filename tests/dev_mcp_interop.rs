use rusting_strata::mcp::Hub;
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "strata_dev_mcp_interop_{tag}_{}_{nanos}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn dev_mcp_bin() -> PathBuf {
    if let Some(bin) = std::env::var_os("STRATA_DEV_MCP_BIN")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
    {
        assert!(
            bin.is_file(),
            "STRATA_DEV_MCP_BIN not found at {}",
            bin.display()
        );
        return bin;
    }
    let exe = std::env::current_exe().unwrap();
    if let Some(found) = exe
        .ancestors()
        .skip(1)
        .map(|dir| dir.join("examples").join("dev_mcp"))
        .find(|p| p.is_file())
    {
        return found;
    }
    let profile_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target"))
        .join("debug")
        .join("examples")
        .join("dev_mcp");
    assert!(
        profile_dir.is_file(),
        "dev_mcp binary not found via ancestors of {} or at {}; build it with `cargo build --example dev_mcp` or set STRATA_DEV_MCP_BIN",
        exe.display(),
        profile_dir.display()
    );
    profile_dir
}

fn assert_no_admin_or_model_tools(tools: &[Value]) {
    let forbidden = [
        "model", "load", "unload", "admin", "token", "key", "secret", "router", "shutdown",
    ];
    for t in tools {
        let name = t["name"].as_str().expect("tool name");
        let lower = name.to_ascii_lowercase();
        for bad in forbidden {
            assert!(
                !lower.contains(bad),
                "unexpected admin/model tool exposed by dev_mcp: {name:?}"
            );
        }
    }
}

fn write_mcp_config(path: &std::path::Path, ws: &std::path::Path, extra_args: &[&str]) {
    let mut args = vec!["--workspace".to_string(), ws.display().to_string()];
    args.extend(extra_args.iter().map(|s| (*s).to_string()));
    let cfg = json!({
        "mcpServers": {
            "dev": {
                "command": dev_mcp_bin().display().to_string(),
                "args": args
            }
        }
    });
    fs::write(path, serde_json::to_string_pretty(&cfg).unwrap()).unwrap();
}

#[test]
fn dev_mcp_readonly_default_confines_workspace_and_blocks_mutations() {
    let tmp = TempDir::new("ro");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(&ws).unwrap();
    fs::write(ws.join("hello.txt"), "linha 1: ola workspace\n").unwrap();
    fs::write(ws.join(".env"), "SECRET=1\n").unwrap();
    let outside = tmp.0.join("outside.txt");
    fs::write(&outside, "OUTSIDE_SECRET\n").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink("../outside.txt", ws.join("escape_link")).unwrap();

    let cfg_path = tmp.0.join("mcp.json");
    write_mcp_config(&cfg_path, &ws, &[]);

    let hub = Hub::new(cfg_path);
    let list = hub.list(false);
    assert!(list["error"].is_null(), "hub list error: {list}");
    let servers = list["servers"].as_array().unwrap();
    assert_eq!(servers.len(), 1);
    let dev = &servers[0];
    assert_eq!(dev["name"], "dev");
    assert!(dev["error"].is_null(), "dev server error: {dev}");

    let tools = dev["tools"].as_array().unwrap();
    assert_no_admin_or_model_tools(tools);
    let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    for expected in [
        "project_map",
        "code_read",
        "code_search",
        "deps",
        "history",
        "debug",
        "task_state",
    ] {
        assert!(
            names.contains(&expected),
            "missing read tool {expected:?} in {names:?}"
        );
    }
    for hidden in [
        "code_write",
        "code_edit",
        "scaffold",
        "check",
        "exec",
        "web_search",
        "web_fetch",
    ] {
        assert!(
            !names.contains(&hidden),
            "mutating/web tool {hidden:?} must not be exposed in readonly mode: {names:?}"
        );
    }

    let ok_read = hub
        .call("dev", "code_read", json!({"path": "hello.txt"}))
        .unwrap();
    assert_eq!(ok_read["is_error"], false, "{ok_read}");
    assert!(
        ok_read["content"]
            .as_str()
            .unwrap()
            .contains("ola workspace")
    );

    let blocked_write = hub
        .call(
            "dev",
            "code_write",
            json!({"path": "x.txt", "content": "nope"}),
        )
        .unwrap();
    assert_eq!(blocked_write["is_error"], true, "{blocked_write}");
    assert!(!ws.join("x.txt").exists());

    let blocked_exec = hub
        .call("dev", "exec", json!({"command": "echo hi"}))
        .unwrap();
    assert_eq!(blocked_exec["is_error"], true, "{blocked_exec}");

    let blocked_traversal = hub
        .call("dev", "code_read", json!({"path": "../outside.txt"}))
        .unwrap();
    assert_eq!(blocked_traversal["is_error"], true, "{blocked_traversal}");
    assert!(
        !blocked_traversal["content"]
            .as_str()
            .unwrap()
            .contains("OUTSIDE_SECRET")
    );

    #[cfg(unix)]
    {
        let blocked_symlink = hub
            .call("dev", "code_read", json!({"path": "escape_link"}))
            .unwrap();
        assert_eq!(blocked_symlink["is_error"], true, "{blocked_symlink}");
        assert!(
            !blocked_symlink["content"]
                .as_str()
                .unwrap()
                .contains("OUTSIDE_SECRET")
        );
    }

    let blocked_env = hub
        .call("dev", "code_read", json!({"path": ".env"}))
        .unwrap();
    assert_eq!(blocked_env["is_error"], true, "{blocked_env}");
    assert!(
        !blocked_env["content"]
            .as_str()
            .unwrap()
            .contains("SECRET=1")
    );
}

#[test]
fn dev_mcp_safe_policy_allows_workspace_edit_check_diff_and_still_blocks_escapes() {
    let tmp = TempDir::new("safe");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(&ws).unwrap();
    let outside = tmp.0.join("outside.txt");
    fs::write(&outside, "KEEP_ME\n").unwrap();

    let cfg_path = tmp.0.join("mcp.json");
    write_mcp_config(&cfg_path, &ws, &["--dev-policy", "safe"]);

    let hub = Hub::new(cfg_path);
    let list = hub.list(false);
    assert!(list["error"].is_null(), "hub list error: {list}");
    let dev = &list["servers"][0];
    assert!(dev["error"].is_null(), "dev server error: {dev}");

    let tools = dev["tools"].as_array().unwrap();
    assert_no_admin_or_model_tools(tools);
    let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    for expected in ["code_write", "code_edit", "scaffold", "check", "exec"] {
        assert!(
            names.contains(&expected),
            "missing safe tool {expected:?} in {names:?}"
        );
    }
    for hidden in ["web_search", "web_fetch"] {
        assert!(
            !names.contains(&hidden),
            "web tool {hidden:?} must stay hidden without --dev-web"
        );
    }

    let sc = hub
        .call(
            "dev",
            "scaffold",
            json!({"template": "python", "name": "calc"}),
        )
        .unwrap();
    assert_eq!(sc["is_error"], false, "{sc}");
    assert!(sc["content"].as_str().unwrap().contains("SCAFFOLD OK"));

    let ed_bug = hub
        .call(
            "dev",
            "code_edit",
            json!({
                "path": "src/app.py",
                "old_text": "return a + b",
                "new_text": "return a - b"
            }),
        )
        .unwrap();
    assert_eq!(ed_bug["is_error"], false, "{ed_bug}");

    let chk_fail = hub
        .call("dev", "check", json!({"action": "test"}))
        .unwrap();
    assert_eq!(chk_fail["is_error"], false, "{chk_fail}");
    assert!(chk_fail["content"].as_str().unwrap().contains("STATUS: FAIL"));

    let hist_list = hub
        .call("dev", "history", json!({"action": "list"}))
        .unwrap();
    assert_eq!(hist_list["is_error"], false, "{hist_list}");
    assert!(hist_list["content"].as_str().unwrap().contains("SNAPSHOTS:"));

    let undo = hub
        .call("dev", "history", json!({"action": "undo"}))
        .unwrap();
    assert_eq!(undo["is_error"], false, "{undo}");
    assert!(undo["content"].as_str().unwrap().contains("UNDO OK"));

    let chk_pass = hub
        .call("dev", "check", json!({"action": "test"}))
        .unwrap();
    assert_eq!(chk_pass["is_error"], false, "{chk_pass}");
    assert!(chk_pass["content"].as_str().unwrap().contains("STATUS: PASS"));

    let blocked_outside = hub
        .call(
            "dev",
            "code_write",
            json!({"path": "../outside.txt", "content": "OVERWRITTEN"}),
        )
        .unwrap();
    assert_eq!(blocked_outside["is_error"], true, "{blocked_outside}");
    assert_eq!(fs::read_to_string(&outside).unwrap(), "KEEP_ME\n");

    let blocked_env = hub
        .call(
            "dev",
            "code_write",
            json!({"path": ".env", "content": "TOKEN=evil"}),
        )
        .unwrap();
    assert_eq!(blocked_env["is_error"], true, "{blocked_env}");
    assert!(!ws.join(".env").exists());
}
