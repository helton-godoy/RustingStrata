#!/usr/bin/env bash
set -euo pipefail

BIN="/media/helton/arquivos/RustingStrata-1.6.1/target/release/rustingstrata"
MODEL="/media/helton/arquivos/model/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf"
PRESET="/media/helton/arquivos/RustingStrata-1.6.1/inkling2-gtx1650.preset"

MODE="${1:-serve}"
if [[ $# -gt 0 ]]; then
    shift
fi

# Configuracao otimizada 100% lossless para RustingStrata 1.6.1 portado (394 NVFP4 + 36 Q8_0 na GTX 1650)
export STRATA_INK_POOL_POLICY="${STRATA_INK_POOL_POLICY:-joint}"
export STRATA_DS_FAST_KERNELS="${STRATA_DS_FAST_KERNELS:-1}"
if [[ "$MODE" == "serve" && -z "${STRATA_INK_ADAPT:-}" ]]; then
    export STRATA_INK_ADAPT=1
fi
# Opcional (ESTRICTAMENTE OPT-IN, lossy): passe `--tail-skip 4` (CLI 1.6.1) ou `STRATA_INK_MAX_CPU_MISS=2`.

# Prioridade de escalonamento sem travar afinidade de CPU (EEVDF gerencia 0-7; nunca usar taskset -c 0-3)
PRIO_PREFIX=()
if [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
    PRIO_PREFIX+=(nice -n -15)
    if command -v ionice >/dev/null 2>&1; then
        PRIO_PREFIX+=(ionice -c 2 -n 0)
    fi
    if [[ -n "${SUDO_UID:-}" && -n "${SUDO_GID:-}" ]] && command -v setpriv >/dev/null 2>&1; then
        USER_HOME="$(getent passwd "$SUDO_UID" | cut -d: -f6 || true)"
        if [[ -n "$USER_HOME" ]]; then
            export HOME="$USER_HOME"
        fi
        PRIO_PREFIX+=(setpriv --reuid="$SUDO_UID" --regid="$SUDO_GID" --init-groups)
    fi
else
    if command -v systemd-run >/dev/null 2>&1 && systemd-run --user --scope --quiet true 2>/dev/null; then
        PRIO_PREFIX+=(systemd-run --user --scope --quiet -p CPUWeight=10000 -p IOWeight=10000)
    fi
    if [[ "$(nice -n -15 nice 2>/dev/null || echo 0)" == "-15" ]]; then
        PRIO_PREFIX+=(nice -n -15)
    fi
    if command -v ionice >/dev/null 2>&1; then
        PRIO_PREFIX+=(ionice -c 2 -n 0)
    fi
fi

if [[ "$MODE" == "serve" ]]; then
    HAS_ADDR=0
    for arg in "$@"; do
        if [[ "$arg" == "--addr" || "$arg" == --addr=* ]]; then
            HAS_ADDR=1
            break
        fi
    done
    if [[ "$HAS_ADDR" -eq 0 ]]; then
        exec "${PRIO_PREFIX[@]}" "$BIN" serve --model "$MODEL" --preset "$PRESET" --addr 127.0.0.1:8080 "$@"
    else
        exec "${PRIO_PREFIX[@]}" "$BIN" serve --model "$MODEL" --preset "$PRESET" "$@"
    fi
elif [[ "$MODE" == "bench" ]]; then
    exec "${PRIO_PREFIX[@]}" "$BIN" bench --model "$MODEL" --gpu --backend cuda --device 0 --ctx 8192 --kv q4 --vram-margin 64 --threads 4 "$@"
else
    exec "${PRIO_PREFIX[@]}" "$BIN" "$MODE" --model "$MODEL" --preset "$PRESET" "$@"
fi
