#!/usr/bin/env bash
# Validate queue recovery against an already-running local Qwen4 server.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

pilot=$(mktemp -d)
mkdir -- "$pilot/work" "$pilot/state"
printf '%s\n' 'def add(a, b):' '    return a - b' > "$pilot/work/calc.py"
export XDG_STATE_HOME="$pilot/state"
export STRATA_QUEUE_PILOT="$pilot"
export STRATA_QUEUE_INFERENCE_ADDR="${STRATA_QUEUE_INFERENCE_ADDR:-127.0.0.1:8080}"
binary="${STRATA_QUEUE_PILOT_BIN:-${CARGO_TARGET_DIR:-target}/release/rustingstrata}"

printf 'Pilot files and logs are kept in %s\n' "$pilot"
if "$binary" agent --root "$pilot/work" --session qhubpilot \
    --url "http://$STRATA_QUEUE_INFERENCE_ADDR" --ctx 16384 --max-tokens 3072 \
    --max-steps 1 --effort off --allow-write \
    --task 'Fix calc.py so add returns a + b. Read the file before editing and call review_work. Only modify calc.py.' \
    > "$pilot/initial.log" 2>&1; then
    printf 'Expected a checkpoint and an intentional step-limit stop.\n' >&2
    exit 1
fi
if ! rg -q 'step limit.*checkpoint saved' "$pilot/initial.log"; then
    cat "$pilot/initial.log" >&2
    exit 1
fi

CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_TEST_OPT_LEVEL=0 \
    cargo test --locked --bin rustingstrata agent_queue_recovers_real_qwen4_checkpoint -- --ignored --nocapture
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$pilot/work" \
    python3 -c 'from calc import add; assert add(2, 3) == 5; assert add(-2, 3) == 1'
