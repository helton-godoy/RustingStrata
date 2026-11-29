#!/usr/bin/env bash
# Safe start/stop wrapper for rustingstrata serve during benchmarks.
# Uses a dedicated PIDFILE and graceful SIGTERM (never pkill -f or kill -9 during batches).
set -euo pipefail

PIDFILE="${SRV_PIDFILE:-/tmp/rustingstrata-exp.pid}"
LOGFILE="${SRV_LOGFILE:-/home/helton/git/RustingStrata/exp-inkling2/server.log}"
PORT="${SRV_PORT:-8080}"
BIN="/home/helton/git/RustingStrata/target/release/rustingstrata"
MODEL="/home/helton/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf"

cmd="${1:-}"
shift || true

stop_srv() {
  if [[ -f "$PIDFILE" ]]; then
    local pid
    pid=$(cat "$PIDFILE" 2>/dev/null || true)
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
      for _ in $(seq 1 30); do
        if ! kill -0 "$pid" 2>/dev/null; then
          break
        fi
        sleep 0.5
      done
      if kill -0 "$pid" 2>/dev/null; then
        kill -KILL "$pid" 2>/dev/null || true
        sleep 1
      fi
    fi
    rm -f "$PIDFILE"
  fi
}

case "$cmd" in
  stop)
    stop_srv
    ;;
  start)
    stop_srv
    # Usage: srv.sh start [ENV_K=V ...] -- [rustingstrata serve args...]
    envs=()
    while [[ $# -gt 0 && "$1" != "--" ]]; do
      envs+=("$1")
      shift
    done
    [[ "${1:-}" == "--" ]] && shift
    mkdir -p "$(dirname "$LOGFILE")"
    : > "$LOGFILE"
    if [[ ${#envs[@]} -gt 0 ]]; then
      nohup env "${envs[@]}" "$BIN" serve --model "$MODEL" --addr "127.0.0.1:${PORT}" "$@" >> "$LOGFILE" 2>&1 < /dev/null &
    else
      nohup "$BIN" serve --model "$MODEL" --addr "127.0.0.1:${PORT}" "$@" >> "$LOGFILE" 2>&1 < /dev/null &
    fi
    echo $! > "$PIDFILE"
    ;;
  *)
    echo "usage: $0 {start [K=V ...] -- [args...]|stop}" >&2
    exit 1
    ;;
esac
