#!/usr/bin/env bash
set -euo pipefail

BIN="/media/helton/arquivos/RustingStrata-1.6.1/target/release/rustingstrata"
PRESET="/media/helton/arquivos/RustingStrata-1.6.1/qwen4-gtx1650.preset"
DEFAULT_MODEL="/media/helton/arquivos/RustingStrata/exp-qwen4/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"

MODE="${1:-serve}"
if [[ $# -gt 0 ]]; then
    shift
fi

# Permite passar o caminho do shard 1 como segundo argumento posicional ou via `MODEL=...`.
MODEL="${MODEL:-$DEFAULT_MODEL}"
if [[ $# -gt 0 && "${1:-}" != -* && -f "${1:-}" ]]; then
    MODEL="$1"
    shift
fi

if [[ ! -x "$BIN" ]]; then
    echo "Erro: binário release não encontrado em $BIN. Execute: cargo build --release" >&2
    exit 1
fi

# Garante AVX-512VL+VNNI 256-bit (`avx2::vl`) + `rows_x8` + `dot2/dot3` ativos na 1.6.1.
unset STRATA_AVX512 || true

# Otimizações específicas para Qwen4-35B-A3B em GTX 1650 4 GiB (PCIe 3.0 x4) + 32 GiB RAM:
# - Protege o page cache do shard 1 contra eviction aleatória do shard 2 (PLE 11,5-14,3 GiB)
export STRATA_DIRECT_ROWS="${STRATA_DIRECT_ROWS:-1}"
# - Cache associativo 2-way em RAM para linhas PLE quentes (reduz leituras O_DIRECT repetidas)
export STRATA_PLE_CACHE_MB="${STRATA_PLE_CACHE_MB:-128}"
# - Reduz staging de prefill de 48 para 12 slots (~70 MiB extras para experts residentes na GTX 1650)
export STRATA_PF_STAGE="${STRATA_PF_STAGE:-4}"
# - Inicia fração CPU alta no prefill híbrido (evita 20 camadas lentas no PCIe 3.0 x4)
export STRATA_PF_CPU_FRAC="${STRATA_PF_CPU_FRAC:-0.85}"
# - Mantém 100% dos slots VRAM de ExpertCache dedicados às 40 camadas do tronco
export STRATA_MTP_EXPERT_WEIGHT="${STRATA_MTP_EXPERT_WEIGHT:-0}"
# - Reduz stalls de troca adaptativa de experts no barramento PCIe 3.0 x4 (3,05 GB/s)
export STRATA_ADAPT_EVERY="${STRATA_ADAPT_EVERY:-32}"
export STRATA_ADAPT_SWAPS="${STRATA_ADAPT_SWAPS:-8}"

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
    exec "${PRIO_PREFIX[@]}" "$BIN" bench --model "$MODEL" --preset "$PRESET" "$@"
else
    exec "${PRIO_PREFIX[@]}" "$BIN" "$MODE" --model "$MODEL" --preset "$PRESET" "$@"
fi
