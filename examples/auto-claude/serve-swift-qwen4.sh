#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
export PORT="${STRATA_PORT:-8080}"
export HOST=127.0.0.1
export ALIAS=qwen4-swift-35b-a3b
model_args=()
if [[ -n "${SWIFT_QWEN4_MODEL:-}" ]]; then
  model_args+=(--model "$SWIFT_QWEN4_MODEL")
else
  model_args+=(--swift)
fi

exec python3 "$ROOT/tools/run_qwen4.py" serve --agent-serve --coding-quality "${model_args[@]}" "$@"
