#!/usr/bin/env bash
# Reproducible effective-context and KV-cache sweep harness for Qwen4-35B-A3B (or CPU mini fixture).
# Uses the native Rust `agent_probe` example for request generation, prompt token parity, and scoring.
set -euo pipefail
umask 077

usage() {
  cat <<'EOF'
Usage:
  tools/agent-context-sweep.sh [OPTIONS] MODEL.gguf NEW_RESULTS_DIR [8192 16384 24576 32768 ...]

Options:
  --mode auto|vram|long-ctx|cpu   Placement mode per window [default: auto]
                                  auto uses vram for <=16384 and switches to long-ctx
                                  (STRATA_KV_HOST=all --kv f16 --kv-block-cache-mib 64) >16384.
  --quality                       Disable dense requantization (REQUANT=off) and use KV=q8 in vram mode.
  --port N                        Loopback port for isolated sweep servers [default: 18989]
  --reps N                        Trials per context size [default: 3]
  --fill N                        Target context fill percentage [default: 70]
  --max-tokens N                  Max output tokens per probe turn [default: 192]
  --threads N                     CPU MoE worker threads [default: 4]
  --chunk N                       Prefill chunk size [default: 512]
  --cache-ram N                   Prompt cache RAM in MiB [default: 0]
  --budget-probe                  Also run a boundary --max-tokens == ctx probe per window.
  --allow-wrong-answer            Allow non-matching answers (for random-weight mini smoke checks).
  -h, --help                      Show this help.

Environment overrides:
  BIN, PROBE, PLE, DEVICE (0), MARGIN (384), PIN_MODE (physical-all), PLE_CACHE_MIB (256),
  KV, KV_BLOCK_CACHE_MIB (64), REQUANT (q4_0+head).
EOF
}

MODE="auto"
PORT="${PORT:-18989}"
REPS="${REPS:-3}"
FILL="${FILL:-70}"
MAX_TOKENS="${MAX_TOKENS:-192}"
THREADS="${THREADS:-4}"
CHUNK="${CHUNK:-512}"
CACHE_RAM="${CACHE_RAM:-0}"
REQUANT="${REQUANT:-q4_0+head}"
KV="${KV:-}"
BUDGET_PROBE=0
ALLOW_WRONG=0
POSITIONAL=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --mode) MODE="${2:?--mode requires a value}"; shift 2 ;;
    --mode=*) MODE="${1#*=}"; shift ;;
    --quality) REQUANT="off"; KV="${KV:-q8}"; shift ;;
    --port) PORT="${2:?--port requires a value}"; shift 2 ;;
    --port=*) PORT="${1#*=}"; shift ;;
    --reps) REPS="${2:?--reps requires a value}"; shift 2 ;;
    --reps=*) REPS="${1#*=}"; shift ;;
    --fill) FILL="${2:?--fill requires a value}"; shift 2 ;;
    --fill=*) FILL="${1#*=}"; shift ;;
    --max-tokens) MAX_TOKENS="${2:?--max-tokens requires a value}"; shift 2 ;;
    --max-tokens=*) MAX_TOKENS="${1#*=}"; shift ;;
    --threads) THREADS="${2:?--threads requires a value}"; shift 2 ;;
    --threads=*) THREADS="${1#*=}"; shift ;;
    --chunk) CHUNK="${2:?--chunk requires a value}"; shift 2 ;;
    --chunk=*) CHUNK="${1#*=}"; shift ;;
    --cache-ram) CACHE_RAM="${2:?--cache-ram requires a value}"; shift 2 ;;
    --cache-ram=*) CACHE_RAM="${1#*=}"; shift ;;
    --budget-probe) BUDGET_PROBE=1; shift ;;
    --allow-wrong-answer) ALLOW_WRONG=1; shift ;;
    --) shift; POSITIONAL+=("$@"); break ;;
    -*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done

if (( ${#POSITIONAL[@]} < 2 )); then
  usage >&2
  exit 2
fi

case "$MODE" in
  auto|vram|long-ctx|cpu) ;;
  *) echo "Invalid --mode: $MODE" >&2; exit 2 ;;
esac

model=$(realpath -- "${POSITIONAL[0]}")
out_raw="${POSITIONAL[1]}"
sizes=("${POSITIONAL[@]:2}")
if (( ${#sizes[@]} == 0 )); then
  sizes=(8192 16384 24576 32768)
fi

[[ -f "$model" ]] || { echo "Missing model: $model" >&2; exit 2; }
[[ $PORT =~ ^[0-9]{4,5}$ ]] && (( 10#$PORT >= 1024 && 10#$PORT <= 65535 )) || { echo "Invalid --port: $PORT" >&2; exit 2; }
for size in "${sizes[@]}"; do
  [[ "$size" =~ ^[1-9][0-9]{3,6}$ ]] && (( size >= 4096 && size <= 1048576 )) || { echo "Invalid window size: $size" >&2; exit 2; }
done

root=$(cd -- "$(dirname -- "$0")/.." && pwd)
bin="${BIN:-$root/target/release/rustingstrata}"
probe="${PROBE:-$root/target/release/examples/agent_probe}"
[[ -x "$bin" && -x "$probe" ]] || {
  echo "Build release binaries first: cargo build --offline --locked --release --bin rustingstrata --example agent_probe" >&2
  exit 2
}

for tool in curl awk sha256sum; do
  command -v "$tool" >/dev/null || { echo "Missing required tool: $tool" >&2; exit 2; }
done
if [[ "$MODE" != "cpu" ]]; then
  command -v nvidia-smi >/dev/null || { echo "nvidia-smi required for GPU sweep mode ($MODE); use --mode cpu otherwise" >&2; exit 2; }
fi

ple=${PLE:-}
if [[ -z "$ple" && $model == *-00001-of-00002.gguf ]]; then
  candidate="${model%-00001-of-00002.gguf}-00002-of-00002.gguf"
  [[ -f "$candidate" ]] && ple="$candidate"
fi
[[ -z "$ple" || -f "$ple" ]] || { echo "Second shard missing: $ple" >&2; exit 2; }

mkdir -p -- "$(dirname -- "$out_raw")"
mkdir -- "$out_raw"
out=$(realpath -- "$out_raw")
CUBIN_DIR="${STRATA_CUBIN_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/rusting_strata}"
ANY_FAIL=0

pids=()
cleanup() {
  for pid in "${pids[@]}"; do
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  done
  for pid in "${pids[@]}"; do
    for _ in {1..30}; do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.2
    done
    kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
  pids=()
}
trap cleanup EXIT
trap 'exit 130' INT TERM

{
  date -Ins
  git -C "$root" rev-parse HEAD 2>/dev/null || echo "git-unknown"
  "$bin" --version
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv 2>/dev/null || true
  fi
  grep -m1 'model name' /proc/cpuinfo || true
  grep -E 'MemTotal|SwapTotal' /proc/meminfo || true
  sha256sum "$bin" "$probe" "$model"
  [[ -n "$ple" ]] && sha256sum "$ple"
} >"$out/manifest.txt"

for size in "${sizes[@]}"; do
  dir="$out/ctx-$size"
  mkdir -- "$dir"

  eff_mode="$MODE"
  if [[ "$MODE" == "auto" ]]; then
    if (( size <= 16384 )); then
      eff_mode="vram"
    else
      eff_mode="long-ctx"
    fi
  fi
  printf '%s\n' "$eff_mode" >"$dir/mode.txt"

  for name in "${!STRATA_@}"; do
    unset "$name"
  done
  export XDG_CACHE_HOME="$dir/cache"
  export STRATA_CUBIN_CACHE_DIR="$CUBIN_DIR"
  export STRATA_PREFILL_PROTECT=1
  export STRATA_DIRECT_ROWS=0
  export STRATA_NO_UPDATE_CHECK=1
  export STRATA_VERBOSE=1

  flags=(
    serve
    --addr "127.0.0.1:$PORT"
    --model "$model"
    --threads "$THREADS"
    --ctx "$size"
    --parallel 1
    --chunk "$CHUNK"
    --cache-ram "$CACHE_RAM"
    --temp 0
    --seed 42
    --mtp 0
    --spec-type none
    --max-tokens 3072
    --min-output-tokens 3072
    --usage-log "$dir/usage.jsonl"
  )

  case "$eff_mode" in
    vram)
      flags+=(
        --gpu
        --backend cuda
        --device "${DEVICE:-0}"
        --kv "${KV:-q5}"
        --vram-margin "${MARGIN:-384}"
        --pin-mode "${PIN_MODE:-physical-all}"
        --ple-cache-mib "${PLE_CACHE_MIB:-256}"
        --prefill-cpu
      )
      if [[ -n "$REQUANT" && "${REQUANT,,}" != "off" && "${REQUANT,,}" != "none" ]]; then
        flags+=(--dense-requant "$REQUANT")
      fi
      ;;
    long-ctx)
      export STRATA_KV_HOST=all
      flags+=(
        --gpu
        --backend cuda
        --device "${DEVICE:-0}"
        --kv f16
        --kv-block-cache-mib "${KV_BLOCK_CACHE_MIB:-64}"
        --vram-margin "${MARGIN:-384}"
        --pin-mode "${PIN_MODE:-physical-all}"
        --ple-cache-mib "${PLE_CACHE_MIB:-256}"
        --prefill-cpu
      )
      if [[ -n "$REQUANT" && "${REQUANT,,}" != "off" && "${REQUANT,,}" != "none" ]]; then
        flags+=(--dense-requant "$REQUANT")
      fi
      ;;
    cpu)
      flags+=(--kv "${KV:-q8}")
      ;;
  esac
  [[ -n "$ple" ]] && flags+=(--ple "$ple")

  {
    [[ "$eff_mode" == "long-ctx" ]] && printf 'STRATA_KV_HOST=all '
    printf '%q ' "$bin" "${flags[@]}"
    printf '\n'
  } >"$dir/command.txt"

  if curl --noproxy '*' -s --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo "Port $PORT already in use" >&2
    exit 1
  fi

  if [[ "$eff_mode" != "cpu" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -i "${DEVICE:-0}" \
      --query-gpu=timestamp,memory.used,memory.free,temperature.gpu,clocks.sm,utilization.gpu \
      --format=csv -lms 500 >"$dir/gpu.csv" &
    pids+=("$!")
  fi
  if command -v vmstat >/dev/null 2>&1; then
    vmstat -w 1 >"$dir/vmstat.txt" &
    pids+=("$!")
  fi

  "$bin" "${flags[@]}" >"$dir/server.log" 2>&1 &
  server=$!
  pids+=("$server")

  deadline=$((SECONDS + 1200))
  server_failed=0
  until curl --noproxy '*' -fs --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null; do
    if ! kill -0 "$server" 2>/dev/null || (( SECONDS > deadline )); then
      echo "Server failed to become healthy for ctx=$size:" >&2
      tail -n 30 "$dir/server.log" >&2 || true
      server_failed=1
      break
    fi
    sleep 1
  done

  if (( server_failed == 1 )); then
    printf 'server_failed\n' >"$dir/status.txt"
    ANY_FAIL=1
    cleanup
    echo "Skipped remaining checks for ctx=$size after server failure."
    continue
  fi

  probe_flags=(
    --port "$PORT"
    --ctx "$size"
    --reps "$REPS"
    --seed 42
    --fill "$FILL"
    --max-tokens "$MAX_TOKENS"
    --mode control
  )
  (( BUDGET_PROBE == 1 )) && probe_flags+=(--budget-probe)
  (( ALLOW_WRONG == 1 )) && probe_flags+=(--allow-wrong-answer)

  probe_rc=0
  "$probe" "${probe_flags[@]}" | tee "$dir/probe.jsonl" || probe_rc=$?
  if (( probe_rc == 0 )); then
    printf 'ok\n' >"$dir/status.txt"
  else
    printf 'probe_failed:%d\n' "$probe_rc" >"$dir/status.txt"
    ANY_FAIL=1
  fi
  cleanup
  echo "Completed ctx=$size ($eff_mode, status=$(cat "$dir/status.txt"))."
done

if command -v python3 >/dev/null 2>&1; then
  python3 - "$out" <<'PY' | tee "$out/summary.md"
import csv
import glob
import json
import os
import statistics
import sys

out_dir = sys.argv[1]
ctx_dirs = sorted(
    glob.glob(os.path.join(out_dir, "ctx-*")),
    key=lambda p: int(os.path.basename(p).split("-", 1)[1]),
)

lines = [
    "# Agent Context Sweep Summary",
    "",
    "| Window | Mode | Pass | Cold TTFT (s) | Warm TTFT (s) | Cache Reuse (%) | Peak VRAM (MiB) | Max Swap si+so | Budget |",
    "|---:|---|---:|---:|---:|---:|---:|---:|---|",
]

recommended = None
for d in ctx_dirs:
    ctx = int(os.path.basename(d).split("-", 1)[1])
    mode_path = os.path.join(d, "mode.txt")
    mode = open(mode_path, encoding="utf-8").read().strip() if os.path.isfile(mode_path) else "?"
    status_path = os.path.join(d, "status.txt")
    status = open(status_path, encoding="utf-8").read().strip() if os.path.isfile(status_path) else ""

    trials = []
    budget_recs = []
    probe_path = os.path.join(d, "probe.jsonl")
    if os.path.isfile(probe_path):
        with open(probe_path, encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                if rec.get("kind") == "trial":
                    trials.append(rec)
                elif rec.get("kind") == "budget_probe":
                    budget_recs.append(rec)

    passed = sum(1 for t in trials if t.get("pass") is True)
    total = len(trials)
    pass_s = "server-fail" if status == "server_failed" else f"{passed}/{total}"
    cold_ttfts = [t["first"]["ttft_s"] for t in trials if isinstance((t.get("first") or {}).get("ttft_s"), (int, float))]
    warm_ttfts = [t["followup"]["ttft_s"] for t in trials if isinstance((t.get("followup") or {}).get("ttft_s"), (int, float))]
    reuses = [t["prompt_cache_reuse_pct"] for t in trials if isinstance(t.get("prompt_cache_reuse_pct"), (int, float))]

    cold_s = f"{statistics.median(cold_ttfts):.2f}" if cold_ttfts else "-"
    warm_s = f"{statistics.median(warm_ttfts):.2f}" if warm_ttfts else "-"
    reuse_s = f"{statistics.median(reuses):.1f}%" if reuses else "-"

    if budget_recs:
        b = budget_recs[-1]
        if b.get("ok") is True:
            budget_s = "400-ok" if b.get("rejected_with_400") else "200-ok"
        else:
            budget_s = "fail"
    else:
        budget_s = "-"

    peak_vram = None
    gpu_csv = os.path.join(d, "gpu.csv")
    if os.path.isfile(gpu_csv):
        with open(gpu_csv, encoding="utf-8") as fh:
            reader = csv.reader(fh)
            next(reader, None)
            for row in reader:
                if len(row) >= 2:
                    num = row[1].strip().split()[0]
                    try:
                        val = float(num)
                        peak_vram = val if peak_vram is None else max(peak_vram, val)
                    except ValueError:
                        pass
    vram_s = f"{peak_vram:.0f}" if peak_vram is not None else "cpu"

    max_swap = None
    vm_path = os.path.join(d, "vmstat.txt")
    if os.path.isfile(vm_path):
        si_idx, so_idx = None, None
        with open(vm_path, encoding="utf-8") as fh:
            for line in fh:
                cols = line.split()
                if "si" in cols and "so" in cols:
                    si_idx, so_idx = cols.index("si"), cols.index("so")
                    continue
                if si_idx is not None and len(cols) > max(si_idx, so_idx):
                    try:
                        tot = int(cols[si_idx]) + int(cols[so_idx])
                        max_swap = tot if max_swap is None else max(max_swap, tot)
                    except ValueError:
                        pass
    swap_s = str(max_swap) if max_swap is not None else "-"

    lines.append(f"| {ctx} | {mode} | {pass_s} | {cold_s} | {warm_s} | {reuse_s} | {vram_s} | {swap_s} | {budget_s} |")

    reuse_ok = bool(reuses) and statistics.median(reuses) >= 80.0
    swap_ok = max_swap in (None, 0)
    vram_ok = peak_vram is None or peak_vram <= 3750.0
    if status != "server_failed" and total > 0 and passed == total and reuse_ok and swap_ok and vram_ok:
        recommended = ctx

lines.append("")
lines.append("## Gate Recommendations")
lines.append("- Promote a window only if **Pass = 100%**, median warm **Cache Reuse >= 80%**, **Max Swap si+so == 0**, and **Peak VRAM <= 3750 MiB** (4 GiB card with desktop active).")
if recommended is not None:
    lines.append(f"- Highest gated window in this sweep: **{recommended}**.")
else:
    lines.append("- No window passed all strict accuracy/resource gates in this run.")

print("\n".join(lines))
PY
fi
exit "$ANY_FAIL"
