#!/usr/bin/env bash
set -euo pipefail

BIN="/home/helton/git/RustingStrata/target/release/rustingstrata"
MODEL="/home/helton/git/RustingStrata/exp-qwen4/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PRESET="/home/helton/git/RustingStrata/exp-qwen4/qwen4-gtx1650.preset"

MODE="${1:-serve}"
if [[ $# -gt 0 ]]; then
    shift
fi

export STRATA_CUDA_MTP_SHORTLIST=1
export STRATA_DIRECT_ROWS=0
export STRATA_PREFILL_PROTECT=1
export STRATA_KV_HOST="${STRATA_KV_HOST:-all}"
# Opcional: defina STRATA_WORKSPACE=/caminho/do/projeto e STRATA_DEV_WEB=1 para ativar dev tools + web.
if [[ -n "${STRATA_WORKSPACE:-}" ]]; then
    export STRATA_WORKSPACE
fi
if [[ -n "${STRATA_DEV_WEB:-}" ]]; then
    export STRATA_DEV_WEB
fi

# Constrói o prefixo de prioridade sem travar afinidade de CPU (EEVDF gerencia 0-7)
# e sem jamais executar o binário LLM com privilégios de root.
PRIO_PREFIX=()
if [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
    PRIO_PREFIX+=(nice -n -15)
    if command -v ionice >/dev/null 2>&1; then
        PRIO_PREFIX+=(ionice -c 2 -n 0)
    fi
    if [[ -n "${SUDO_UID:-}" && -n "${SUDO_GID:-}" ]] && command -v setpriv >/dev/null 2>&1; then
        # Restaura HOME do usuário original para reutilizar ~/.cache/rusting_strata/ (cubin e perfil de experts)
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
else
    exec "${PRIO_PREFIX[@]}" "$BIN" "$MODE" --model "$MODEL" --preset "$PRESET" "$@"
fi
