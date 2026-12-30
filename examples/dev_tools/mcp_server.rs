//! Servidor MCP (Model Context Protocol, JSON-RPC 2.0 sobre stdio) expondo `DevEnv`
//! para qualquer cliente compatível (Claude Code, OpenCode, Cursor, Continue, Cline, etc.)
//! via `target/release/examples/dev_mcp --workspace <DIR>`.

use crate::dev_tools::DevEnv;
use anyhow::Result;
use serde_json::{Value, json};
use std::io::{BufRead, Write};

const PROTOCOL_VERSION: &str = "2025-06-18";

/// Processa uma única linha JSON-RPC 2.0; retorna `None` para notificações sem `id`.
pub fn handle_rpc(env: &DevEnv, req: &Value) -> Option<Value> {
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let id = req.get("id").cloned();

    // Notificações (sem `id`) não recebem resposta.
    let id = id?;

    let result = match method {
        "initialize" => Ok(json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": { "tools": { "listChanged": false } },
            "serverInfo": {
                "name": "rustingstrata-dev",
                "version": env!("CARGO_PKG_VERSION"),
            },
            "instructions": env.recommended_system_prompt(),
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": env.tool_schemas() })),
        "tools/call" => {
            let params = &req["params"];
            let tool = params["name"].as_str().unwrap_or("");
            let args = if params["arguments"].is_object() {
                &params["arguments"]
            } else {
                &Value::Null
            };
            let (text, is_error) = env.call(tool, args);
            Ok(json!({
                "content": [{"type": "text", "text": text}],
                "isError": is_error,
            }))
        }
        other => Err((-32601, format!("método não suportado: {other}"))),
    };

    Some(match result {
        Ok(val) => json!({"jsonrpc": "2.0", "id": id, "result": val}),
        Err((code, msg)) => json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": msg}}),
    })
}

/// Loop principal do servidor MCP stdio (lê JSON-RPC linha a linha de `reader` e responde em `writer`).
pub fn serve_stdio<R: BufRead, W: Write>(env: &DevEnv, reader: R, mut writer: W) -> Result<()> {
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(req) = serde_json::from_str::<Value>(trimmed) else {
            let err = json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": "JSON inválido"}});
            writeln!(writer, "{err}")?;
            writer.flush()?;
            continue;
        };
        if let Some(resp) = handle_rpc(env, &req) {
            writeln!(writer, "{resp}")?;
            writer.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dev_tools::security::DevPolicy;
    use crate::dev_tools::DevConfig;

    #[test]
    fn mcp_stdio_initialize_list_and_call() {
        let dir = std::env::temp_dir().join(format!("strata_mcp_srv_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("hello.py"), "def hi():\n    return 'ok'\n").unwrap();

        let env = DevEnv::new(DevConfig::new(&dir, DevPolicy::Safe)).unwrap();
        let input = concat!(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#, "\n",
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#, "\n",
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#, "\n",
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"code_read","arguments":{"path":"hello.py","symbol":"hi"}}}"#, "\n"
        );
        let mut out = Vec::new();
        serve_stdio(&env, input.as_bytes(), &mut out).unwrap();
        let lines: Vec<Value> = String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0]["id"], 1);
        assert!(lines[1]["result"]["tools"].as_array().unwrap().len() >= 10);
        let text = lines[2]["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("def hi():"));
        assert_eq!(lines[2]["result"]["isError"], false);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
