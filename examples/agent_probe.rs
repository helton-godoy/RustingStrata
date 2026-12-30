//! Pure-Rust effective context, KV-cache reuse, and boundary-budget probe for a live server.
//! Runs a cold distant-row retrieval followed by a warm edit request sharing the prefix.

use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ProbeMode {
    Control,
    Qwen,
}

impl ProbeMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Control => "control",
            Self::Qwen => "qwen",
        }
    }
}

#[derive(Parser)]
struct Args {
    /// Server base URL.
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    url: String,
    /// Loopback port shortcut overriding `--url` to `http://127.0.0.1:<PORT>`.
    #[arg(long)]
    port: Option<u16>,
    /// Explicit model ID/alias; auto-discovered from `GET /v1/models` if omitted.
    #[arg(long)]
    model: Option<String>,
    /// Must equal the server's configured `--ctx`.
    #[arg(long)]
    ctx: usize,
    /// Number of cold+warm trials.
    #[arg(long, default_value_t = 3)]
    reps: u32,
    /// Initial deterministic seed.
    #[arg(long, default_value_t = 42)]
    seed: u32,
    /// Target percentage of rendered input window.
    #[arg(long, default_value_t = 70)]
    fill: usize,
    /// Maximum generated tokens per turn.
    #[arg(long, default_value_t = 192)]
    max_tokens: usize,
    /// Sampling / reasoning preset.
    #[arg(long, value_enum, default_value_t = ProbeMode::Control)]
    mode: ProbeMode,
    /// Also issue a final boundary budget check (`max_tokens == --ctx` near context limit).
    #[arg(long)]
    budget_probe: bool,
    /// Allow wrong/non-JSON answers on synthetic/random-weight fixtures while still validating HTTP/token parity.
    #[arg(long)]
    allow_wrong_answer: bool,
}

fn resolve_base_url(url: &str, port: Option<u16>) -> String {
    if let Some(p) = port {
        format!("http://127.0.0.1:{p}")
    } else {
        url.trim().trim_end_matches('/').to_string()
    }
}

fn extract_cache_metrics(usage: &Value, timings: &Value, prompt_tokens: usize) -> (usize, f64) {
    let cached = usage["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .or_else(|| timings["cache_n"].as_u64())
        .unwrap_or(0) as usize;
    let pct = if prompt_tokens == 0 {
        0.0
    } else {
        (cached.min(prompt_tokens) as f64 / prompt_tokens as f64) * 100.0
    };
    (cached, (pct * 100.0).round() / 100.0)
}

struct Probe {
    client: ureq::Agent,
    base_url: String,
    model: String,
    key: Option<String>,
}

impl Probe {
    fn new(args: &Args) -> Self {
        let client: ureq::Agent = ureq::Agent::config_builder()
            .proxy(None)
            .max_redirects(0)
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(1800)))
            .build()
            .into();
        let base_url = resolve_base_url(&args.url, args.port);
        let key = std::env::var("STRATA_AGENT_API_KEY")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| std::env::var("STRATA_API_KEY").ok().filter(|s| !s.is_empty()));
        let model = args
            .model
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| discover_model(&client, &base_url, key.as_deref()));
        Self {
            client,
            base_url,
            model,
            key,
        }
    }

    fn post(&self, path: &str, body: &Value) -> Result<ureq::http::Response<ureq::Body>> {
        let url = format!("{}/v1/chat/{path}", self.base_url);
        let mut r = self
            .client
            .post(&url)
            .header("Content-Type", "application/json");
        if let Some(k) = &self.key {
            r = r.header("Authorization", format!("Bearer {k}"));
        }
        r.send(body.to_string())
            .with_context(|| format!("request failed: {url}"))
    }

    fn count(&self, body: &Value, ctx: usize) -> Result<usize> {
        let mut resp = self.post("count_tokens", body)?;
        let status = resp.status().as_u16();
        let text = resp
            .body_mut()
            .with_config()
            .limit(4 << 20)
            .read_to_string()?;
        ensure!(
            (200..300).contains(&status),
            "count_tokens HTTP {status}: {text}"
        );
        let v: Value = serde_json::from_str(&text).context("invalid count_tokens JSON")?;
        ensure!(
            v["context_length"] == ctx,
            "server must be restarted with --ctx {ctx} (reported {})",
            v["context_length"]
        );
        Ok(v["input_tokens"].as_u64().context("missing input_tokens")? as usize)
    }

    fn generate(&self, body: &Value, expected_input: usize) -> Result<(String, Value)> {
        let start = Instant::now();
        let mut response = self.post("completions", body)?;
        let status = response.status().as_u16();
        if !(200..300).contains(&status) {
            let err_text = response
                .body_mut()
                .with_config()
                .limit(1 << 20)
                .read_to_string()
                .unwrap_or_default();
            anyhow::bail!("completions HTTP {status}: {err_text}");
        }

        let mut answer = String::new();
        let mut first = None;
        let mut final_meta: Option<Value> = None;

        for line in BufReader::new(response.body_mut().as_reader().take(4 << 20)).lines() {
            let line = line?;
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                break;
            }
            let v: Value = serde_json::from_str(data)?;
            let choice = &v["choices"][0];
            let delta = &choice["delta"];
            if delta["content"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
                || delta["reasoning_content"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty())
            {
                first.get_or_insert_with(|| start.elapsed().as_secs_f64());
            }
            if let Some(s) = delta["content"].as_str() {
                answer.push_str(s);
            }
            if choice["finish_reason"].is_string() {
                if let Some(prompt_tokens) = v["usage"]["prompt_tokens"].as_u64() {
                    ensure!(
                        prompt_tokens as usize == expected_input,
                        "preflight/generation mismatch: count_tokens={expected_input}, completions.usage.prompt_tokens={prompt_tokens}"
                    );
                }
                let (cached_tokens, cache_reuse_pct) =
                    extract_cache_metrics(&v["usage"], &v["timings"], expected_input);
                final_meta = Some(json!({
                    "model": v["model"],
                    "ttft_s": first,
                    "elapsed_s": start.elapsed().as_secs_f64(),
                    "finish": choice["finish_reason"],
                    "cached_tokens": cached_tokens,
                    "prompt_cache_reuse_pct": cache_reuse_pct,
                    "usage": v["usage"],
                    "timings": v["timings"],
                }));
            }
        }
        let meta = final_meta.context("missing final SSE event")?;
        Ok((answer, meta))
    }

    fn run_budget_probe(&self, args: &Args) -> Result<Value> {
        let goal = args.ctx.saturating_sub(64).max(args.ctx / 2);
        let (body, want, prompt_tokens) = size_prompt_near(
            self,
            args.seed.wrapping_add(1000),
            &self.model,
            args.mode,
            args.ctx,
            goal,
            args.ctx,
            0,
            true,
        )?;
        let _ = want;
        let mut req = body;
        req["stream"] = json!(false);
        req["max_tokens"] = json!(args.ctx);

        let mut resp = self.post("completions", &req)?;
        let status = resp.status().as_u16();
        let text = resp
            .body_mut()
            .with_config()
            .limit(2 << 20)
            .read_to_string()?;
        let parsed: Value = serde_json::from_str(&text).unwrap_or_else(|_| json!({"raw": text}));
        if status == 400 {
            let msg = parsed["error"]["message"].as_str().unwrap_or("");
            return Ok(json!({
                "kind": "budget_probe",
                "ok": !msg.is_empty(),
                "http_status": status,
                "ctx": args.ctx,
                "prompt_tokens": prompt_tokens,
                "requested_max_tokens": args.ctx,
                "rejected_with_400": true,
                "message": msg,
            }));
        }
        if (200..300).contains(&status) {
            let finish = parsed["choices"][0]["finish_reason"]
                .as_str()
                .unwrap_or("");
            let got_prompt = parsed["usage"]["prompt_tokens"]
                .as_u64()
                .unwrap_or(prompt_tokens as u64);
            let completion_tokens = parsed["usage"]["completion_tokens"].as_u64().unwrap_or(0);
            let bounded = got_prompt as usize + completion_tokens as usize <= args.ctx;
            return Ok(json!({
                "kind": "budget_probe",
                "ok": !finish.is_empty() && bounded,
                "http_status": status,
                "ctx": args.ctx,
                "prompt_tokens": got_prompt,
                "completion_tokens": completion_tokens,
                "requested_max_tokens": args.ctx,
                "rejected_with_400": false,
                "finish": finish,
            }));
        }
        Ok(json!({
            "kind": "budget_probe",
            "ok": false,
            "http_status": status,
            "ctx": args.ctx,
            "prompt_tokens": prompt_tokens,
            "reason": format!("unexpected HTTP {status}: {text}"),
        }))
    }
}

fn discover_model(client: &ureq::Agent, base_url: &str, api_key: Option<&str>) -> String {
    let mut req = client.get(&format!("{base_url}/v1/models"));
    if let Some(k) = api_key {
        req = req.header("Authorization", format!("Bearer {k}"));
    }
    let Ok(mut resp) = req.call() else {
        return "local".to_string();
    };
    if !resp.status().is_success() {
        return "local".to_string();
    }
    let Ok(text) = resp
        .body_mut()
        .with_config()
        .limit(1 << 20)
        .read_to_string()
    else {
        return "local".to_string();
    };
    serde_json::from_str::<Value>(&text)
        .ok()
        .and_then(|v| v["data"].as_array()?.first()?["id"].as_str().map(str::to_string))
        .unwrap_or_else(|| "local".to_string())
}

fn registry(seed: u32, n: usize, model: &str, mode: ProbeMode, max_tokens: usize) -> (Value, Value) {
    let mut s = format!(
        "Trial {seed}. Read the build IDs. Return only JSON with action=select and ids, an array of three strings for rows 2, {} and {} in that order. Rows follow.\n",
        n / 2,
        n - 2
    );
    let mut ids = Vec::new();
    let mut x = seed;
    for i in 0..n {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        let id = format!("{x:08x}");
        s.push_str(&format!("row {i} build {id}\n"));
        if [2, n / 2, n - 2].contains(&i) {
            ids.push(id);
        }
    }
    let mut body = json!({
        "model": model,
        "messages": [
            {"role": "system", "content": "Use one JSON action, without Markdown."},
            {"role": "user", "content": s}
        ],
        "stream": true,
        "seed": seed,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"}
    });
    match mode {
        ProbeMode::Control => {
            body["temperature"] = json!(0);
            body["reasoning_effort"] = json!("off");
            body["chat_template_kwargs"] = json!({"enable_thinking": false});
        }
        ProbeMode::Qwen => {
            body["temperature"] = json!(0.2);
            body["reasoning_effort"] = json!("low");
        }
    }
    (body, json!({"action": "select", "ids": ids}))
}

#[allow(clippy::too_many_arguments)]
fn size_prompt_near(
    probe: &Probe,
    seed: u32,
    model: &str,
    mode: ProbeMode,
    ctx: usize,
    goal: usize,
    max_tokens: usize,
    min_headroom: usize,
    allow_at_or_above_ctx: bool,
) -> Result<(Value, Value, usize)> {
    let mut n = (goal / 13).max(8);
    let mut best: Option<(usize, Value, Value, usize)> = None;
    let tight_tol = (goal / 50).max(24);
    let loose_tol = (goal / 12).max(96);

    for _ in 0..8 {
        let (body, want) = registry(seed, n, model, mode, max_tokens);
        let input = probe.count(&body, ctx)?;
        let room_ok = if allow_at_or_above_ctx {
            input <= ctx + 256
        } else {
            input + min_headroom <= ctx
        };
        let diff = input.abs_diff(goal);
        if room_ok && best.as_ref().is_none_or(|b| diff < b.0) {
            best = Some((diff, body.clone(), want.clone(), input));
        }
        if room_ok && diff <= tight_tol {
            return Ok((body, want, input));
        }
        let next = (n.saturating_mul(goal) / input.max(1)).clamp(8, goal.max(8));
        if next == n {
            if room_ok && diff <= loose_tol {
                return Ok((body, want, input));
            }
            break;
        }
        n = next;
    }

    if let Some((diff, body, want, input)) = best {
        if diff <= loose_tol {
            return Ok((body, want, input));
        }
    }
    anyhow::bail!("could not reach target prompt size ~{goal} tokens inside ctx {ctx}")
}

fn trial(probe: &Probe, args: &Args, seed: u32) -> Result<Value> {
    let goal = args.ctx * args.fill / 100;
    let headroom = args.max_tokens + 256;
    let (mut body, want, input) = size_prompt_near(
        probe,
        seed,
        &probe.model,
        args.mode,
        args.ctx,
        goal,
        args.max_tokens,
        headroom,
        false,
    )?;
    let (first, cold) = probe.generate(&body, input)?;
    let retrieved = serde_json::from_str::<Value>(&first).ok().as_ref() == Some(&want)
        && cold["finish"] == "stop";

    let msgs = body["messages"].as_array_mut().unwrap();
    msgs.push(json!({"role": "assistant", "content": first}));
    msgs.push(json!({
        "role": "user",
        "content": format!(
            "For build {} fix a Rust overflow. In src/lib.rs the body of fn increment(x: u8) -> u8 is x + 1. Return one edit JSON action with exactly action, path, old and new. Replace only the expression, using the saturating method on x with numeric argument 1. No spaces in new.",
            want["ids"][1].as_str().unwrap_or("")
        )
    }));
    let count = probe.count(&body, args.ctx)?;
    ensure!(
        count + args.max_tokens <= args.ctx,
        "warm input ({count} + {}) would overflow ctx ({})",
        args.max_tokens,
        args.ctx
    );
    let (second, warm) = probe.generate(&body, count)?;
    let edited = serde_json::from_str::<Value>(&second).ok()
        == Some(json!({
            "action": "edit",
            "path": "src/lib.rs",
            "old": "x + 1",
            "new": "x.saturating_add(1)"
        }))
        && warm["finish"] == "stop";

    Ok(json!({
        "kind": "trial",
        "seed": seed,
        "model": probe.model,
        "mode": args.mode.as_str(),
        "ctx": args.ctx,
        "fill_percent": args.fill,
        "input_tokens": input,
        "followup_input_tokens": count,
        "retrieval_ok": retrieved,
        "edit_ok": edited,
        "pass": retrieved && edited,
        "prompt_cache_reuse_pct": warm["prompt_cache_reuse_pct"],
        "first": cold,
        "followup": warm,
        "answers": [first, second],
    }))
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        (4096..=1_048_576).contains(&args.ctx)
            && (25..=85).contains(&args.fill)
            && (16..=8192).contains(&args.max_tokens)
            && (1..=1000).contains(&args.reps),
        "invalid --ctx (4096..=1048576), --fill (25..=85), --max-tokens (16..=8192), or --reps (1..=1000)"
    );
    let probe = Probe::new(&args);
    ensure!(!probe.base_url.is_empty(), "server URL cannot be empty");

    let mut passed = 0u32;
    for i in 0..args.reps {
        let seed = args.seed.wrapping_add(i);
        match trial(&probe, &args, seed) {
            Ok(v) => {
                println!("{v}");
                if v["pass"] == true {
                    passed += 1;
                }
            }
            Err(e) => {
                println!(
                    "{}",
                    json!({"kind": "trial", "seed": seed, "ctx": args.ctx, "pass": false, "error": format!("{e:#}")})
                );
                return Err(e);
            }
        }
    }

    if args.budget_probe {
        let budget = probe.run_budget_probe(&args)?;
        println!("{budget}");
        ensure!(
            budget["ok"] == true,
            "budget probe failed: {}",
            budget["reason"].as_str().unwrap_or("unknown failure")
        );
    }

    if !args.allow_wrong_answer {
        ensure!(
            passed == args.reps,
            "{passed}/{} passed; inspect the emitted JSONL",
            args.reps
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ground_truth_preserves_three_distant_rows() {
        let (body, want) = registry(42, 4096, "qwen4-local", ProbeMode::Control, 192);
        let lines: Vec<_> = body["messages"][1]["content"]
            .as_str()
            .unwrap()
            .lines()
            .skip(1)
            .collect();
        for (i, n) in [2, 2048, 4094].into_iter().enumerate() {
            assert_eq!(
                lines[n],
                format!("row {n} build {}", want["ids"][i].as_str().unwrap())
            );
        }
        assert_ne!(registry(43, 4096, "qwen4-local", ProbeMode::Control, 192).1, want);
    }

    #[test]
    fn extract_cache_metrics_reads_timings_and_usage() {
        let usage = json!({"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 925}});
        let timings = json!({"cache_n": 100});
        assert_eq!(extract_cache_metrics(&usage, &timings, 1000), (925, 92.5));

        let usage_no_details = json!({"prompt_tokens": 500});
        let timings_only = json!({"cache_n": 400});
        assert_eq!(extract_cache_metrics(&usage_no_details, &timings_only, 500), (400, 80.0));
        assert_eq!(extract_cache_metrics(&usage_no_details, &json!({}), 0), (0, 0.0));
    }

    #[test]
    fn resolve_base_url_prefers_port_and_trims_slash() {
        assert_eq!(
            resolve_base_url("http://127.0.0.1:8080/", None),
            "http://127.0.0.1:8080"
        );
        assert_eq!(
            resolve_base_url("http://10.0.0.5:9000/", Some(18989)),
            "http://127.0.0.1:18989"
        );
    }
}
