#!/usr/bin/env bash
# Generate greedy reference results with a local llama.cpp server.
set -euo pipefail
: "${LLAMA_BIN_DIR:?Set LLAMA_BIN_DIR to the llama.cpp binary directory}"
: "${DEEPSEEK_MODEL:?Set DEEPSEEK_MODEL to the GGUF model path}"
D=$(cd "$(dirname "$0")" && pwd)
GPU_LOCK=${GPU_LOCK:-${XDG_RUNTIME_DIR:-${TMPDIR:-/tmp}}/rustingstrata-gpu.lock}
exec 9>"$GPU_LOCK"
flock 9
"$LLAMA_BIN_DIR/llama-server" -m "$DEEPSEEK_MODEL" -ngl 99 --cpu-moe -c 4096 --port 8199 --temp 0 > "$D/server.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
ready=0
for attempt in $(seq 1 300); do
  if curl -fsS http://127.0.0.1:8199/health | grep -q ok; then ready=1; break; fi
  kill -0 "$server_pid" 2>/dev/null || break
  sleep 5
done
[[ "$ready" == 1 ]] || { echo 'Reference server did not become ready' >&2; exit 1; }
index=0
while IFS= read -r prompt; do
  index=$((index + 1))
  jq -n --arg p "$prompt" '{prompt:$p,n_predict:64,temperature:0,top_k:1,n_probs:5,cache_prompt:false}' \
    | curl -fsS http://127.0.0.1:8199/completion -d @- > "$D/ref_$index.json"
done < "$D/prompts.txt"
