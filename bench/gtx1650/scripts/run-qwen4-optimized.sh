#!/usr/bin/env bash
# =============================================================================
# run-qwen4-optimized.sh — launcher unificado do Qwen4-35B-A3B no RustingStrata
# =============================================================================
# Localização: bench/gtx1650/scripts/run-qwen4-optimized.sh
# Alvo: i5-11300H (4C/8T AVX-512) + GTX 1650 4 GiB + Iris Xe + 32 GiB RAM + NVMe
#
# O que este launcher automatiza (validado nos Marcos 1–4 + agente + Swift NVMe):
#   * Hardware/GPU/CPU:
#       --gpu --backend cuda --device 0
#       --pin-mode physical-all      -> satura DDR4 nos 4 núcleos físicos
#       --ple-cache-mib 256          -> cache CLOCK do PLE na VRAM
#       --vram-margin 384            -> margem segura com desktop na Intel Iris Xe
#       --dense-requant              -> DESLIGADO por padrão (opt-in lossy: q5_0+head / q4_0+head)
#       --kv q5|q8 --ctx 16384..49k  -> 4 GiB VRAM (com --kv-stream --kv-resident-mib 128 em long-ctx)
#       --chunk 1024 --mtp 0 --short 32 --threads 4 (em --coding: --chunk 512 --mtp 2 --spec-type ngram-cache)
#   * Variáveis de runtime (alinhadas ao tune_system_qwen4.sh --apply-user):
#       CUDA_DEVICE_ORDER=PCI_BUS_ID, STRATA_CUDA_PARALLEL_UPLOAD=0 (evita contenção em 4C)
#       STRATA_PREFILL_PROTECT=1, STRATA_PRELOAD=0, STRATA_CPU_PREFETCH=0
#       STRATA_COLD_KEEP=1, STRATA_NO_PAGEOUT=1, STRATA_DIRECT_ROWS=0
#       STRATA_SSD_KEEPALIVE=100, STRATA_CUDA_TRIM_STACK=1
#       STRATA_CUBIN_CACHE_DIR=$CACHE_DIR, STRATA_NO_UPDATE_CHECK=1
#   * Salvaguarda automática de contexto longo:
#       Para CTX > 16384 em modos KV, ativa automaticamente --long-ctx
#       (--kv-stream --kv-resident-mib 128 --kv q8), ou respeita STRATA_KV_HOST explícito,
#       salvo se --no-auto-long-ctx ou --kv explícito for informado.
#   * Perfis de trabalho, calibração, agente e validação:
#       --coding, --coding-quality (--opencode), --ctx-24k, --ctx-32k,
#       --coding-q5-32k (velocidade de código no IQ2_S),
#       --max-context (--ctx-256k, Swift IQ2_S + KV q2),
#       --low-ram, --calibrate-coding, --calibrate-quick, --swift, --ud,
#       além dos modos: serve, agent, calibrate, calibrate spec, bench,
#       sweep, probe, tune, check, build, chat, generate, score, info.
#
# A calibração (strata-<modelo>.json) é lida automaticamente pelo engine e
# nunca sobrescrita silenciosamente. Use --calibrated para aplicá-la.
#
# Requisitos: bash 4+, binário release do RustingStrata, modelo GGUF real.
# =============================================================================

set -Eeuo pipefail
IFS=$'\n\t'

VERSION="2.1 (2026-12-29)"

# =============================================================================
# 1. Caminhos, detecção de overrides explícitos e configuração principal
# =============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${ROOT:-}" ]]; then
  if [[ -f "$SCRIPT_DIR/../../../Cargo.toml" && -d "$SCRIPT_DIR/../../../src" ]]; then
    ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
  else
    ROOT="$SCRIPT_DIR"
  fi
fi

# Load persistent preferences before detecting explicit overrides or applying defaults.
if [[ "${STRATA_PREFERENCES_LOADED:-}" != "1" ]]; then
  exec python3 "$SCRIPT_DIR/../../../tools/run_qwen4.py" "$@"
fi
unset STRATA_PREFERENCES_LOADED

# Registra variáveis definidas pelo usuário no ambiente antes dos defaults,
# garantindo aplicação de perfis independente da ordem na CLI.
ENV_KV_SET=0;          [[ "${KV+set}" == "set" && -n "${KV:-}" ]] && ENV_KV_SET=1
ENV_REQUANT_SET=0;     [[ "${REQUANT+set}" == "set" ]] && ENV_REQUANT_SET=1
ENV_CTX_SET=0;         [[ "${CTX+set}" == "set" && -n "${CTX:-}" ]] && ENV_CTX_SET=1
ENV_PORT_SET=0;        [[ "${PORT+set}" == "set" && -n "${PORT:-}" ]] && ENV_PORT_SET=1
ENV_LONG_CTX_SET=0;    [[ "${LONG_CTX+set}" == "set" ]] && ENV_LONG_CTX_SET=1
ENV_CACHE_RAM_SET=0;   [[ "${CACHE_RAM+set}" == "set" && -n "${CACHE_RAM:-}" ]] && ENV_CACHE_RAM_SET=1
ENV_PLE_CACHE_SET=0;   [[ "${PLE_CACHE_MIB+set}" == "set" && -n "${PLE_CACHE_MIB:-}" ]] && ENV_PLE_CACHE_SET=1
ENV_RAM_MARGIN_SET=0;  [[ "${RAM_MARGIN+set}" == "set" && -n "${RAM_MARGIN:-}" ]] && ENV_RAM_MARGIN_SET=1
ENV_KV_BCACHE_SET=0;   [[ "${KV_BLOCK_CACHE_MIB+set}" == "set" && -n "${KV_BLOCK_CACHE_MIB:-}" ]] && ENV_KV_BCACHE_SET=1
ENV_KV_HOST_SET=0;     [[ "${STRATA_KV_HOST+set}" == "set" && -n "${STRATA_KV_HOST:-}" ]] && ENV_KV_HOST_SET=1
ENV_KV_RESIDENT_SET=0; [[ "${KV_RESIDENT_MIB+set}" == "set" && -n "${KV_RESIDENT_MIB:-}" ]] && ENV_KV_RESIDENT_SET=1
ENV_CHUNK_SET=0;       [[ "${CHUNK+set}" == "set" && -n "${CHUNK:-}" ]] && ENV_CHUNK_SET=1
ENV_MTP_SET=0;         [[ "${MTP+set}" == "set" && -n "${MTP:-}" ]] && ENV_MTP_SET=1
ENV_SPEC_TYPE_SET=0;   [[ "${SPEC_TYPE+set}" == "set" && -n "${SPEC_TYPE:-}" ]] && ENV_SPEC_TYPE_SET=1
ENV_PREFILL_CPU_SET=0; [[ "${PREFILL_CPU+set}" == "set" ]] && ENV_PREFILL_CPU_SET=1

# Binários e utilitários do repositório.
SATA_BUILD_BIN="/media/helton/arquivos/inference_engine/builds/strata-1.9.1-helton/bin"
if [[ -z "${BIN:-}" ]]; then
  if [[ -n "${CARGO_TARGET_DIR:-}" && -x "${CARGO_TARGET_DIR}/release/rustingstrata" ]]; then
    BIN="${CARGO_TARGET_DIR}/release/rustingstrata"
  elif [[ -x "$SATA_BUILD_BIN/rustingstrata-1.9.1-helton.2" ]]; then
    BIN="$SATA_BUILD_BIN/rustingstrata-1.9.1-helton.2"
  elif [[ -x "$HOME/.local/lib/rustingstrata/1.9.1-helton.2/rustingstrata" ]]; then
    BIN="$HOME/.local/lib/rustingstrata/1.9.1-helton.2/rustingstrata"
  elif [[ -x "$SATA_BUILD_BIN/rustingstrata-1.9.1-helton.1" ]]; then
    BIN="$SATA_BUILD_BIN/rustingstrata-1.9.1-helton.1"
  elif [[ -x "$HOME/.local/lib/rustingstrata/1.9.1-helton.1/rustingstrata" ]]; then
    BIN="$HOME/.local/lib/rustingstrata/1.9.1-helton.1/rustingstrata"
  else
    BIN="$ROOT/target/release/rustingstrata"
  fi
fi
if [[ -z "${PROBE_BIN:-}" ]]; then
  if [[ -n "${CARGO_TARGET_DIR:-}" && -x "${CARGO_TARGET_DIR}/release/examples/agent_probe" ]]; then
    PROBE_BIN="${CARGO_TARGET_DIR}/release/examples/agent_probe"
  elif [[ -x "$SATA_BUILD_BIN/agent_probe" ]]; then
    PROBE_BIN="$SATA_BUILD_BIN/agent_probe"
  elif [[ -x "$HOME/.local/lib/rustingstrata/1.9.1-helton.2/agent_probe" ]]; then
    PROBE_BIN="$HOME/.local/lib/rustingstrata/1.9.1-helton.2/agent_probe"
  elif [[ -x "$HOME/.local/lib/rustingstrata/1.9.1-helton.1/agent_probe" ]]; then
    PROBE_BIN="$HOME/.local/lib/rustingstrata/1.9.1-helton.1/agent_probe"
  else
    PROBE_BIN="$ROOT/target/release/examples/agent_probe"
  fi
fi
SWEEP_SCRIPT="${SWEEP_SCRIPT:-$ROOT/tools/agent-context-sweep.sh}"
TUNE_SCRIPT="${TUNE_SCRIPT:-$SCRIPT_DIR/tune_system_qwen4.sh}"

# Modelo e atalhos opcionais (MODEL continua vazio por padrão para portabilidade).
MODEL="${MODEL:-}"
QWEN4_SWIFT_MODEL="${QWEN4_SWIFT_MODEL:-}"
QWEN4_UD_MODEL="${QWEN4_UD_MODEL:-}"
STRATA_DEFAULT_MODEL="${STRATA_DEFAULT_MODEL:-}"

# Modo padrão.
MODE="${MODE:-serve}"

# Rede do servidor.
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
ADDR="${ADDR:-}"

# Contexto, KV e decodificação.
CTX="${CTX:-16384}"
KV="${KV:-}"                       # vazio: q5 no normal, q8 no --quality, f16 no --long-ctx
CHUNK="${CHUNK:-1024}"             # "auto" = calibração
MTP="${MTP:-0}"                    # "auto" = calibração
SHORT="${SHORT:-32}"               # "auto" = calibração
THREADS="${THREADS:-4}"            # "auto" = calibração / cores físicos

# VRAM e memória do host.
VRAM_MARGIN="${VRAM_MARGIN:-384}"
PLE_CACHE_MIB="${PLE_CACHE_MIB:-256}"
KV_STREAM="${KV_STREAM:-0}"
KV_RESIDENT_MIB="${KV_RESIDENT_MIB:-}"
KV_BLOCK_CACHE_MIB="${KV_BLOCK_CACHE_MIB:-}"  # legado: tolerado sem efeito na 1.9.1
RAM_MARGIN="${RAM_MARGIN:-512}"
CACHE_RAM="${CACHE_RAM:-}"         # vazio: padrão do engine (4096) ou 2048 em --agent-serve
MAX_RAM="${MAX_RAM:-}"

# Qualidade x velocidade (lossless por padrão; opt-in explícito via --requant=q5_0+head).
REQUANT="${REQUANT:-}"

# CPU / GPU.
PREFILL_CPU="${PREFILL_CPU:-1}"
PIN_MODE="${PIN_MODE:-physical-all}"
BACKEND="${BACKEND:-cuda}"
DEVICE="${DEVICE:-0}"
AVX512="${AVX512:-0}"

# Runtime / tuning OS alinhado ao tune_system_qwen4.sh.
CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
STRATA_SSD_KEEPALIVE="${STRATA_SSD_KEEPALIVE:-100}"
STRATA_CUDA_TRIM_STACK="${STRATA_CUDA_TRIM_STACK:-1}"
NO_UPDATE_CHECK="${NO_UPDATE_CHECK:-1}"
USE_NICE="${USE_NICE:-1}"
NICE_LEVEL="${NICE_LEVEL:-auto}"   # auto: tenta -15, depois -5
AUTO_LONG_CTX="${AUTO_LONG_CTX:-1}"
PREFLIGHT_HEALTH="${PREFLIGHT_HEALTH:-1}"

# Limiares de alerta no preflight.
MIN_FREE_RAM_MB="${MIN_FREE_RAM_MB:-2048}"
VRAM_WARN_FREE_MB="${VRAM_WARN_FREE_MB:-3500}"
SWAP_WARN_MB="${SWAP_WARN_MB:-2048}"
NVME_WARN_FREE_GB="${NVME_WARN_FREE_GB:-30}"

# Extras de serve/common.
SPEC_TYPE="${SPEC_TYPE:-none}"
SPEC_NGRAM_SIZE_M="${SPEC_NGRAM_SIZE_M:-}"
SPEC_DRAFT_N_MAX="${SPEC_DRAFT_N_MAX:-}"
STRP_PROFILE="${STRP_PROFILE:-}"
PRESET="${PRESET:-}"
PROMPT_CACHE="${PROMPT_CACHE:-}"
PLE="${PLE:-}"
ALIAS="${ALIAS:-}"
MAX_TOKENS="${MAX_TOKENS:-}"
MIN_OUTPUT_TOKENS="${MIN_OUTPUT_TOKENS:-}"
PARALLEL="${PARALLEL:-}"
REASONING_EFFORT="${REASONING_EFFORT:-}"
PRESERVE_THINKING="${PRESERVE_THINKING:-}"
THINKING_BUDGET="${THINKING_BUDGET:-}"
AGENT_SERVE="${AGENT_SERVE:-0}"
HEAD_HOST="${HEAD_HOST:-0}"
JINJA="${JINJA:-0}"
NO_WEBUI="${NO_WEBUI:-0}"
OPEN="${OPEN:-0}"
USAGE_LOG="${USAGE_LOG:-}"
SLOT_SAVE_PATH="${SLOT_SAVE_PATH:-}"
AUTO_UNLOAD="${AUTO_UNLOAD:-}"
LONG_CTX="${LONG_CTX:-0}"
LOG_FILE="${LOG_FILE:-}"
OUT_DIR="${OUT_DIR:-}"

# Agente nativo (MODE=agent).
AGENT_EFFORT="${AGENT_EFFORT:-}"
AGENT_SAMPLING="${AGENT_SAMPLING:-}"
AGENT_PROTOCOL="${AGENT_PROTOCOL:-}"
AGENT_LANG="${AGENT_LANG:-}"
AGENT_EXEC_MODE="${AGENT_EXEC_MODE:-}"
AGENT_MAX_STEPS="${AGENT_MAX_STEPS:-}"
AGENT_MAX_HANDOFFS="${AGENT_MAX_HANDOFFS:-}"

# Benchmark (MODE=bench).
BENCH_PP="${BENCH_PP:-512,2048}"
BENCH_TG="${BENCH_TG:-64}"
BENCH_REPS="${BENCH_REPS:-3}"
BENCH_JSON="${BENCH_JSON:-}"
BENCH_PROMPT_FILE="${BENCH_PROMPT_FILE:-}"

# Calibração (MODE=calibrate).
CAL_SAMPLES="${CAL_SAMPLES:-24}"
CAL_MINUTES="${CAL_MINUTES:-30}"
CAL_PP="${CAL_PP:-128,512,2048,4096}"
CAL_TG="${CAL_TG:-64}"
CAL_CHUNK_VALUES="${CAL_CHUNK_VALUES:-256,512,1024,2048,4096}"
CAL_REPS="${CAL_REPS:-2}"
CAL_WARMUP="${CAL_WARMUP:-0}"
CAL_SEED="${CAL_SEED:-1}"
CAL_TIMEOUT="${CAL_TIMEOUT:-0}"
CAL_TASK="${CAL_TASK:-}"
CAL_OUT="${CAL_OUT:-}"
CAL_DRY_RUN="${CAL_DRY_RUN:-0}"

# Calibração especulativa (MODE=calibrate-spec / "calibrate spec").
CAL_SPEC_TASKS="${CAL_SPEC_TASKS:-coding}"
CAL_SPEC_TYPES="${CAL_SPEC_TYPES:-none,ngram-simple,ngram-mod,ngram-cache}"
CAL_SPEC_DRAFT_MAX="${CAL_SPEC_DRAFT_MAX:-4,8,16}"
CAL_SPEC_NGRAM_N="${CAL_SPEC_NGRAM_N:-3,6,12}"
CAL_SPEC_MTP="${CAL_SPEC_MTP:-0,2}"
CAL_SPEC_PP="${CAL_SPEC_PP:-512}"
CAL_SPEC_TG="${CAL_SPEC_TG:-128}"
CAL_SPEC_REPS="${CAL_SPEC_REPS:-3}"
CAL_SPEC_SAMPLES="${CAL_SPEC_SAMPLES:-24}"

# Context sweep (MODE=sweep).
SWEEP_MODE="${SWEEP_MODE:-auto}"
SWEEP_PORT="${SWEEP_PORT:-18989}"
SWEEP_REPS="${SWEEP_REPS:-2}"
SWEEP_FILL="${SWEEP_FILL:-70}"
SWEEP_MAX_TOKENS="${SWEEP_MAX_TOKENS:-192}"
SWEEP_BUDGET_PROBE="${SWEEP_BUDGET_PROBE:-1}"
SWEEP_OUT="${SWEEP_OUT:-}"

# Agent probe (MODE=probe).
PROBE_REPS="${PROBE_REPS:-2}"
PROBE_FILL="${PROBE_FILL:-70}"
PROBE_MAX_TOKENS="${PROBE_MAX_TOKENS:-192}"
PROBE_MODE="${PROBE_MODE:-control}"
PROBE_BUDGET_PROBE="${PROBE_BUDGET_PROBE:-1}"

# Build (MODE=build).
BUILD_OFFLINE="${BUILD_OFFLINE:-1}"
BUILD_CLEAN_DEBUG="${BUILD_CLEAN_DEBUG:-0}"

# Argumentos extras repassados ao engine/subcomando.
EXTRA_ARGS="${EXTRA_ARGS:-}"

# =============================================================================
# 2. Funções de apoio
# =============================================================================

say()  { printf '%s\n' "$*"; }
info() { printf '  %s\n' "$*"; }
warn() { printf 'aviso: %s\n' "$*" >&2; }
die()  { printf 'erro: %s\n' "$*" >&2; exit 1; }

is_uint() {
  [[ "${1:-}" =~ ^[0-9]+$ ]]
}

join_space() {
  local IFS=' '
  printf '%s\n' "$*"
}

arr_has_arg() {
  local arr_name="$1" needle="$2" a
  local -n arr="$arr_name"
  for a in "${arr[@]}"; do
    [[ "$a" == "$needle" || "$a" == "$needle="* ]] && return 0
  done
  return 1
}

has_arg() {
  arr_has_arg ARGS "$1"
}

get_arg_value() {
  local needle="$1" i=0 a next
  while (( i < ${#ARGS[@]} )); do
    a="${ARGS[$i]}"
    if [[ "$a" == "$needle="* ]]; then
      printf '%s\n' "${a#*=}"
      return 0
    elif [[ "$a" == "$needle" ]]; then
      if (( i + 1 < ${#ARGS[@]} )); then
        next="${ARGS[$((i + 1))]}"
        printf '%s\n' "$next"
        return 0
      fi
      return 1
    fi
    i=$((i + 1))
  done
  return 1
}

human_size() {
  local n="$1"
  if command -v numfmt >/dev/null 2>&1; then
    numfmt --to=iec --suffix=B "$n" 2>/dev/null || printf '%s B' "$n"
  else
    awk -v n="$n" 'BEGIN { split("B KiB MiB GiB TiB", u, " "); i=1; while (n>=1024 && i<5) { n/=1024; i++ } printf "%.1f %s\n", n, u[i] }'
  fi
}

cal_num() {
  local file="$1" key="$2"
  sed -n "s/.*\"$key\": *\([0-9][0-9]*\).*/\1/p" "$file" 2>/dev/null | head -n1 || true
}

cal_float() {
  local file="$1" key="$2"
  sed -n "s/.*\"$key\": *\([0-9][0-9.]*\).*/\1/p" "$file" 2>/dev/null | head -n1 || true
}

cal_str() {
  local file="$1" key="$2"
  sed -n "s/.*\"$key\": *\"\([^\"]*\)\".*/\1/p" "$file" 2>/dev/null | head -n1 || true
}

# GNU `nice` retorna status 0 mesmo quando setpriority() falha com EPERM;
# comparar o valor reportado pelo próprio `nice` evita falsos positivos.
can_nice() {
  local lvl="$1" got
  got="$(nice -n "$lvl" nice 2>/dev/null || true)"
  [[ "$got" == "$lvl" ]]
}

find_swift_model() {
  local c
  if [[ -n "$QWEN4_SWIFT_MODEL" && -f "$QWEN4_SWIFT_MODEL" ]]; then
    printf '%s\n' "$QWEN4_SWIFT_MODEL"; return 0
  fi
  for c in \
    /home/helton/models/qwen4-swift-quasar-q4km/Swift-Qwen4-35B-A3B-QUASAR-Q4_K_M-00001-of-00002.gguf \
    /home/helton/models/qwen4-swift-iq4xs/Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf \
    "${XDG_DATA_HOME:-$HOME/.local/share}/rusting_strata/models"/*Swift*Qwen4*00001-of-00002.gguf \
    "$HOME"/models*/*Swift*Qwen4*00001-of-00002.gguf; do
    if [[ -f "$c" ]]; then
      printf '%s\n' "$c"; return 0
    fi
  done
  return 1
}

find_ud_model() {
  local c
  if [[ -n "$QWEN4_UD_MODEL" && -f "$QWEN4_UD_MODEL" ]]; then
    printf '%s\n' "$QWEN4_UD_MODEL"; return 0
  fi
  for c in \
    /media/helton/arquivos/models/rusting_strata/*Qwen4*UD*00001-of-00002.gguf \
    "${XDG_DATA_HOME:-$HOME/.local/share}/rusting_strata/models"/*Qwen4*UD*00001-of-00002.gguf; do
    if [[ -f "$c" ]]; then
      printf '%s\n' "$c"; return 0
    fi
  done
  return 1
}

resolve_model_alias() {
  local resolved=""
  case "$MODEL" in
    swift)
      resolved="$(find_swift_model || true)"
      [[ -n "$resolved" ]] || die "modelo 'swift' não encontrado localmente; informe --model CAMINHO.gguf ou QWEN4_SWIFT_MODEL"
      MODEL="$resolved"
      ;;
    ud)
      resolved="$(find_ud_model || true)"
      [[ -n "$resolved" ]] || die "modelo 'ud' não encontrado localmente; monte o volume SATA ou informe --model CAMINHO.gguf / QWEN4_UD_MODEL"
      MODEL="$resolved"
      ;;
    auto)
      if [[ -n "$STRATA_DEFAULT_MODEL" && -f "$STRATA_DEFAULT_MODEL" ]]; then
        MODEL="$STRATA_DEFAULT_MODEL"
      else
        resolved="$(find_swift_model || true)"
        if [[ -z "$resolved" ]]; then
          resolved="$(find_ud_model || true)"
        fi
        [[ -n "$resolved" ]] || die "nenhum modelo Qwen4 encontrado automaticamente; informe --model CAMINHO.gguf ou MODEL=..."
        MODEL="$resolved"
      fi
      ;;
  esac
  if [[ -z "$PLE" && -f "$MODEL" && "$MODEL" == *Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf ]]; then
    local sib="${MODEL%-00001-of-00002.gguf}-00002-of-00002.gguf"
    local shared_ple="/home/helton/models/qwen4-swift-quasar-q4km/Swift-Qwen4-35B-A3B-QUASAR-Q4_K_M-00002-of-00002.gguf"
    if [[ ! -f "$sib" && -f "$shared_ple" ]]; then
      PLE="$shared_ple"
    fi
  fi
}

detect_storage_medium() {
  local path="$1" src tran rota pk
  command -v df >/dev/null 2>&1 || { printf 'unknown\n'; return 0; }
  src="$(df --output=source "$path" 2>/dev/null | tail -n1 | tr -d ' ' || true)"
  if [[ -z "$src" || "$src" != /dev/* ]] || ! command -v lsblk >/dev/null 2>&1; then
    printf 'unknown\n'; return 0
  fi
  IFS=$' \t\n' read -r tran rota <<<"$(lsblk -ndo TRAN,ROTA "$src" 2>/dev/null | head -n1 || true)"
  if [[ -z "${tran:-}" ]]; then
    pk="$(lsblk -ndo PKNAME "$src" 2>/dev/null | head -n1 | tr -d ' ' || true)"
    if [[ -n "$pk" ]]; then
      IFS=$' \t\n' read -r tran rota <<<"$(lsblk -ndo TRAN,ROTA "/dev/$pk" 2>/dev/null | head -n1 || true)"
    fi
  fi
  case "${tran:-}" in
    nvme) printf 'nvme\n' ;;
    sata)
      if [[ "${rota:-0}" == "0" ]]; then printf 'sata-ssd\n'; else printf 'hdd\n'; fi
      ;;
    *)
      if [[ "${rota:-}" == "1" ]]; then printf 'hdd\n'
      elif [[ -n "${tran:-}" ]]; then printf '%s\n' "$tran"
      else printf 'unknown\n'
      fi
      ;;
  esac
}

check_server_health() {
  local base_url="$1"
  command -v curl >/dev/null 2>&1 || return 1
  curl --noproxy '*' -fs --max-time 2 "${base_url%/}/health" >/dev/null 2>&1
}

usage() {
  cat <<'EOF'
Uso:
  bench/gtx1650/scripts/run-qwen4-optimized.sh [MODO] [OPÇÕES] [ARGS...]

Modos:
  serve           (padrão) servidor OpenAI/Anthropic compatível em 127.0.0.1:8080
  agent           cliente autônomo nativo em Rust conectado ao servidor local
  calibrate       mede chunk/mtp/short/threads e grava calibração do modelo
  calibrate spec  (ou calibrate-spec) mede spec_type/draft_max/ngram_n por tarefa
  bench           benchmark de prefill/decode
  sweep           varredura controlada de contexto (tools/agent-context-sweep.sh)
  probe           executa agent_probe contra o servidor ativo
  tune            auditoria/ajuste do sistema (tools: bench/gtx1650/scripts/tune_system_qwen4.sh)
  check           atalho para `tune --check` (auditoria somente leitura)
  build           compila binário release + agent_probe (--offline --locked)
  chat            chat interativo no terminal
  generate        geração única de texto
  score           teacher-forcing de token ids (--input ou stdin)
  info            mostra configuração e histograma de tensores do GGUF

Perfis de trabalho e contexto (combináveis; flags explícitas sempre vencem):
  --coding                Perfil de agente no serve (--agent-serve) ou task=coding no calibrate
  --coding-quality        Equivale ao preset OpenCode GTX 1650 (REQUANT=off, KV=q5,
  (ou --opencode)         --cache-ram 2048, --max-tokens 12288, --min-output-tokens 3072,
                          --thinking-budget 2048, --reasoning-effort high,
                          --preserve-thinking=true)
  --coding-q5-32k         Swift IQ2_S: perfil calibrado de código, ctx=32768, KV q5, chunk 1024, MTP 0
  --agent-serve           Perfil contínuo no serve (--max-tokens 12288 --min-output-tokens 3072
                          --thinking-budget 2048 --parallel 1 --alias qwen4-devops-ptbr
                          --cache-ram 2048 --reasoning-effort high --preserve-thinking=true)
  --long-ctx              KV streamed em host (--kv-stream --kv-resident-mib 128 --kv q8)
  --kv-stream             Ativa paged KV streamed em RAM com janela residente na VRAM
  --kv-resident-mib N     MiB residentes na VRAM para --kv-stream (padrão 128 em --long-ctx)
  --ctx-24k               Define --ctx 24576 + --long-ctx
  --ctx-32k               Define --ctx 32768 + --long-ctx (teto prático em 32 GiB RAM)
  --max-context           Swift IQ2_S: perfil medido em 262144 tokens com KV q2, chunk 1024 e MTP 0
  --ctx-256k              Alias de --max-context
  --no-auto-long-ctx      Desativa a promoção automática para --long-ctx quando CTX > 16384
  --calibrated            CHUNK/MTP/SHORT/THREADS=auto (aplica valores calibrados)
  --quality               REQUANT=off e KV=q8 (ou q8 streamed com --long-ctx)
  --fast                  Opt-in lossy (troca qualidade por +tok/s): REQUANT=q5_0+head, MTP=1, CHUNK=512
  --low-ram / --low-mem   Economiza RAM do host (CACHE_RAM=0, RAM_MARGIN=1024, PLE=128)
  --calibrate-coding      Defaults de calibração focados em código (task=coding, 20 min, 16 amostras)
  --calibrate-quick       Calibração rápida (10 min, 8 amostras, reps=1)

Atalhos de modelo:
  --swift                 Usa o checkpoint Swift-Qwen4-35B-A3B-QUASAR-Q4_K_M (fallback IQ4_XS)
  --ud                    Usa o checkpoint Qwen4-35B-A3B-UD-IQ4_XS (SATA/local)
  --auto-model            Seleciona Swift (NVMe) se presente, senão UD
  --model CAMINHO|ALIAS   Outro GGUF (swift|ud|auto nos modos GGUF, ou alias no modo agent)

Principais opções do engine e servidor:
  --ctx N                 Janela de contexto (padrão 16384; >16384 ativa --long-ctx automático)
  --kv TIPO               f16, q8, q5, q4, q2 (padrão q5; q8 em --quality / --long-ctx)
  --kv-block-cache-mib N  Legado (ignorado na 1.9.1; use --kv-resident-mib)
  --chunk N|dynamic|auto  Chunk de prefill (padrão 512; auto = calibração)
  --mtp [N]               Drafts MTP (padrão 0; auto = calibração)
  --short N|auto          Limiar de prompt curto (padrão 32; auto = calibração)
  --threads N|auto        Threads de especialistas CPU (padrão 4; auto = calibração)
  --vram-margin N         VRAM livre por GPU em MiB (padrão 384; <384 arrisca OOM no desktop)
  --ple-cache-mib N       Cache CLOCK do PLE em MiB (padrão 256; 0 desliga)
  --ple CAMINHO           GGUF alternativo contendo per_layer_token_embd
  --cache-ram N           Cache de prefixos em RAM em MiB (padrão 2048 em --agent-serve)
  --ram-margin N          Margem mínima livre de RAM no host em MiB (padrão 512)
  --max-ram N             Teto absoluto de RAM do processo em MiB
  --no-requant            Desativa --dense-requant
  --requant[=SPEC]        Define --dense-requant (padrão q4_0+head)
  --pin-mode MODO         physical-all (padrão), dedicated-host, pcores, pcores-smt, off
  --backend cuda|vulkan|hip|auto
  --device N              Índice da GPU (padrão 0)
  --avx512 / --no-avx512  Força/desativa STRATA_AVX512=1
  --alias NOME            Alias do modelo no servidor (/v1/models)
  --max-tokens N          Máximo de tokens gerados por turno
  --min-output-tokens N   Reserva mínima garantida de saída no serve
  --parallel N            Slots simultâneos no serve
  --reasoning-effort LVL  Esforço padrão de raciocínio no serve (off, low, medium, high)
  --preserve-thinking[=B] Mantém blocos <think> antigos (B=true|false) no serve
  --thinking-budget N     Limita tokens dentro de <think> no serve (0 = ilimitado)
  --usage-log ARQUIVO     Grava JSONL de tokens/latência por requisição no serve
  --slot-save-path DIR    Diretório para POST /slots/{id}?action=save|restore
  --auto-unload SEGUNDOS  Descarrega modelo após N segundos ocioso
  --host HOST             Host do servidor (padrão 127.0.0.1)
  --port N                Porta do servidor (padrão 8080; sweep usa 18989)
  --addr HOST:PORT        Endereço completo do servidor
  --log ARQUIVO           Também grava stdout/stderr em ARQUIVO (via tee)
  --out DIR               Diretório de saída (calibrate, calibrate spec, sweep)
  --no-preflight-health   Ignora verificação HTTP /health em agent/probe/serve
  --no-nice               Não aplica nice/ionice
  --dry-run               Exibe ambiente + comando efetivo sem executar
  --version               Mostra versões deste launcher e do binário
  -h, --help              Mostra esta ajuda

Opções úteis de `agent` e `build`:
  --effort LVL            Estratégia no `agent`: high (padrão qwen/swift), medium, low, off, auto
  --sampling PRESET       `qwen`, `control` ou `swift`
  --protocol PROTO        `native-tools` ou `json`
  --lang pt-br|en         Idioma do agente (padrão no binário: pt-br)
  --exec-mode MODO        `auto`, `bwrap`, `local`, `docker` ou `off`
  --max-steps N           Máximo de turnos no agente
  --max-handoffs N        Máximo de auto-handoffs
  --online                No modo `build`, permite acesso de rede (remove --offline)
  --clean-debug           No modo `build`, remove target/debug antes do build para poupar NVMe

Exemplos:
  # 1) Subir servidor de agente contínuo com Swift no NVMe (melhor velocidade):
  bench/gtx1650/scripts/run-qwen4-optimized.sh serve --swift --coding

  # 2) Servidor com fidelidade máxima de código (sem dense-requant, paridade OpenCode):
  bench/gtx1650/scripts/run-qwen4-optimized.sh serve --swift --coding-quality

  # 3) Sessão autônoma do agente em worktree isolado:
  bench/gtx1650/scripts/run-qwen4-optimized.sh agent \
    --root /caminho/repo --session feat-auth --worktree feat-auth \
    --allow-write --allow-run --task "Implemente e teste a feature."

  # 4) Calibrar chunk/mtp/short/threads para código em 16K:
  bench/gtx1650/scripts/run-qwen4-optimized.sh calibrate --swift --calibrate-coding --ctx 16384

  # 5) Calibrar especulação N-gram + MTP para código:
  bench/gtx1650/scripts/run-qwen4-optimized.sh calibrate spec --swift --ctx 16384

  # 6) Auditar sistema e executar sweep 8K..32K reproduzível:
  bench/gtx1650/scripts/run-qwen4-optimized.sh check
  bench/gtx1650/scripts/run-qwen4-optimized.sh sweep --swift 8192 16384 24576 32768
EOF
}

# =============================================================================
# 3. Parser da linha de comando
# =============================================================================

ARGS=()
FLAGS=()
CAL_FLAGS=()
CAL_ARGS=()
PRIO_PREFIX=()
EXPORTED_ENV=()

MODEL_SET=0
MODEL_VIA_SHORTCUT=0
MODE_SET=0
DRY_RUN=0
SPEC_SUBCMD_CONSUMED=0

KV_EXPLICIT="$ENV_KV_SET"
REQUANT_EXPLICIT="$ENV_REQUANT_SET"
CTX_EXPLICIT="$ENV_CTX_SET"
PORT_EXPLICIT="$ENV_PORT_SET"
LONG_CTX_EXPLICIT="$ENV_LONG_CTX_SET"
CACHE_RAM_EXPLICIT="$ENV_CACHE_RAM_SET"
PLE_CACHE_EXPLICIT="$ENV_PLE_CACHE_SET"
RAM_MARGIN_EXPLICIT="$ENV_RAM_MARGIN_SET"
KV_BCACHE_EXPLICIT="$ENV_KV_BCACHE_SET"
CHUNK_EXPLICIT="$ENV_CHUNK_SET"
MTP_EXPLICIT="$ENV_MTP_SET"
SPEC_TYPE_EXPLICIT="$ENV_SPEC_TYPE_SET"
PREFILL_CPU_EXPLICIT="$ENV_PREFILL_CPU_SET"

PROFILE_CODING=0
PROFILE_CODING_QUALITY=0
PROFILE_CODING_Q5=0
PROFILE_MAX_CONTEXT=0
PROFILE_QUALITY=0
PROFILE_FAST=0
PROFILE_LOW_RAM=0
PROFILE_CAL_CODING=0
PROFILE_CAL_QUICK=0

AUTO_LONG_CTX_TRIGGERED=0
LONG_CTX_RISK_WARN=0

if [[ -n "$EXTRA_ARGS" ]]; then
  IFS=$' \t\n' read -r -a EXTRA_ARGV <<< "$EXTRA_ARGS"
  set -- "${EXTRA_ARGV[@]}" "$@"
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --version)
      say "run-qwen4-optimized.sh $VERSION"
      if [[ -x "$BIN" ]]; then
        "$BIN" --version 2>/dev/null || true
      else
        say "binário não encontrado: $BIN"
      fi
      exit 0
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --long-ctx)
      LONG_CTX=1; LONG_CTX_EXPLICIT=1
      shift
      ;;
    --no-auto-long-ctx)
      AUTO_LONG_CTX=0
      shift
      ;;
    --no-preflight-health)
      PREFLIGHT_HEALTH=0
      shift
      ;;
    --agent-serve)
      AGENT_SERVE=1
      shift
      ;;
    --coding)
      PROFILE_CODING=1
      shift
      ;;
    --coding-q5-32k|--coding-fast)
      PROFILE_CODING=1
      PROFILE_CODING_Q5=1
      shift
      ;;
    --coding-quality|--opencode)
      PROFILE_CODING_QUALITY=1
      shift
      ;;
    --ctx-24k)
      CTX="24576"; CTX_EXPLICIT=1
      LONG_CTX=1; LONG_CTX_EXPLICIT=1
      shift
      ;;
    --ctx-32k)
      CTX="32768"; CTX_EXPLICIT=1
      LONG_CTX=1; LONG_CTX_EXPLICIT=1
      shift
      ;;
    --max-context|--ctx-256k)
      PROFILE_MAX_CONTEXT=1
      shift
      ;;
    --calibrated)
      CHUNK="auto"; MTP="auto"; SHORT="auto"; THREADS="auto"
      CHUNK_EXPLICIT=1; MTP_EXPLICIT=1
      shift
      ;;
    --quality)
      PROFILE_QUALITY=1
      shift
      ;;
    --fast)
      PROFILE_FAST=1
      MTP="1"; CHUNK="512"
      MTP_EXPLICIT=1; CHUNK_EXPLICIT=1
      if [[ "$REQUANT_EXPLICIT" -eq 0 ]]; then REQUANT="q5_0+head"; fi
      shift
      ;;
    --low-ram|--low-mem)
      PROFILE_LOW_RAM=1
      shift
      ;;
    --calibrate-coding)
      PROFILE_CAL_CODING=1
      shift
      ;;
    --calibrate-quick)
      PROFILE_CAL_QUICK=1
      shift
      ;;
    --swift)
      MODEL="swift"; MODEL_SET=1; MODEL_VIA_SHORTCUT=1
      shift
      ;;
    --ud)
      MODEL="ud"; MODEL_SET=1; MODEL_VIA_SHORTCUT=1
      shift
      ;;
    --auto-model)
      MODEL="auto"; MODEL_SET=1; MODEL_VIA_SHORTCUT=1
      shift
      ;;
    --no-requant)
      REQUANT=""; REQUANT_EXPLICIT=1
      shift
      ;;
    --requant)
      if [[ $# -ge 2 && "$2" != -* ]]; then
        REQUANT="$2"; REQUANT_EXPLICIT=1; shift 2
      else
        REQUANT="q4_0+head"; REQUANT_EXPLICIT=1; shift
      fi
      ;;
    --requant=*)
      REQUANT="${1#*=}"; REQUANT_EXPLICIT=1
      shift
      ;;
    --model)
      [[ $# -ge 2 ]] || die "--model exige um caminho"
      MODEL="$2"; MODEL_SET=1; MODEL_VIA_SHORTCUT=0
      shift 2
      ;;
    --model=*)
      MODEL="${1#*=}"; MODEL_SET=1; MODEL_VIA_SHORTCUT=0
      shift
      ;;
    --ctx)
      [[ $# -ge 2 ]] || die "--ctx exige um valor"
      CTX="$2"; CTX_EXPLICIT=1; shift 2
      ;;
    --ctx=*)
      CTX="${1#*=}"; CTX_EXPLICIT=1; shift
      ;;
    --kv)
      [[ $# -ge 2 ]] || die "--kv exige um valor"
      KV="$2"; KV_EXPLICIT=1; shift 2
      ;;
    --kv=*)
      KV="${1#*=}"; KV_EXPLICIT=1; shift
      ;;
    --kv-stream)
      KV_STREAM=1; shift
      ;;
    --no-kv-stream)
      KV_STREAM=0; shift
      ;;
    --kv-resident-mib)
      [[ $# -ge 2 ]] || die "--kv-resident-mib exige um valor"
      KV_RESIDENT_MIB="$2"; ENV_KV_RESIDENT_SET=1; KV_STREAM=1; shift 2
      ;;
    --kv-resident-mib=*)
      KV_RESIDENT_MIB="${1#*=}"; ENV_KV_RESIDENT_SET=1; KV_STREAM=1; shift
      ;;
    --kv-block-cache-mib)
      [[ $# -ge 2 ]] || die "--kv-block-cache-mib exige um valor"
      KV_BLOCK_CACHE_MIB="$2"; KV_BCACHE_EXPLICIT=1; shift 2
      ;;
    --kv-block-cache-mib=*)
      KV_BLOCK_CACHE_MIB="${1#*=}"; KV_BCACHE_EXPLICIT=1; shift
      ;;
    --chunk)
      [[ $# -ge 2 ]] || die "--chunk exige um valor"
      CHUNK="$2"; CHUNK_EXPLICIT=1; shift 2
      ;;
    --chunk=*)
      CHUNK="${1#*=}"; CHUNK_EXPLICIT=1; shift
      ;;
    --mtp)
      if [[ $# -ge 2 && "$2" != -* ]]; then
        MTP="$2"; MTP_EXPLICIT=1; shift 2
      else
        MTP="1"; MTP_EXPLICIT=1; shift
      fi
      ;;
    --mtp=*)
      MTP="${1#*=}"; MTP_EXPLICIT=1; shift
      ;;
    --short)
      [[ $# -ge 2 ]] || die "--short exige um valor"
      SHORT="$2"; shift 2
      ;;
    --short=*)
      SHORT="${1#*=}"; shift
      ;;
    --threads)
      [[ $# -ge 2 ]] || die "--threads exige um valor"
      THREADS="$2"; shift 2
      ;;
    --threads=*)
      THREADS="${1#*=}"; shift
      ;;
    --vram-margin)
      [[ $# -ge 2 ]] || die "--vram-margin exige um valor"
      VRAM_MARGIN="$2"; shift 2
      ;;
    --vram-margin=*)
      VRAM_MARGIN="${1#*=}"; shift
      ;;
    --ple-cache-mib)
      [[ $# -ge 2 ]] || die "--ple-cache-mib exige um valor"
      PLE_CACHE_MIB="$2"; PLE_CACHE_EXPLICIT=1; shift 2
      ;;
    --ple-cache-mib=*)
      PLE_CACHE_MIB="${1#*=}"; PLE_CACHE_EXPLICIT=1; shift
      ;;
    --ple)
      [[ $# -ge 2 ]] || die "--ple exige um caminho"
      PLE="$2"; shift 2
      ;;
    --ple=*)
      PLE="${1#*=}"; shift
      ;;
    --dense-requant)
      [[ $# -ge 2 ]] || die "--dense-requant exige um valor"
      REQUANT="$2"; REQUANT_EXPLICIT=1; shift 2
      ;;
    --dense-requant=*)
      REQUANT="${1#*=}"; REQUANT_EXPLICIT=1; shift
      ;;
    --pin-mode)
      [[ $# -ge 2 ]] || die "--pin-mode exige um valor"
      PIN_MODE="$2"; shift 2
      ;;
    --pin-mode=*)
      PIN_MODE="${1#*=}"; shift
      ;;
    --backend)
      [[ $# -ge 2 ]] || die "--backend exige um valor"
      BACKEND="$2"; shift 2
      ;;
    --backend=*)
      BACKEND="${1#*=}"; shift
      ;;
    --device)
      [[ $# -ge 2 ]] || die "--device exige um valor"
      DEVICE="$2"; shift 2
      ;;
    --device=*)
      DEVICE="${1#*=}"; shift
      ;;
    --avx512)
      AVX512=1; shift
      ;;
    --no-avx512)
      AVX512=0; shift
      ;;
    --spec-type)
      [[ $# -ge 2 ]] || die "--spec-type exige um valor"
      SPEC_TYPE="$2"; SPEC_TYPE_EXPLICIT=1; shift 2
      ;;
    --spec-type=*)
      SPEC_TYPE="${1#*=}"; SPEC_TYPE_EXPLICIT=1; shift
      ;;
    --ram-margin)
      [[ $# -ge 2 ]] || die "--ram-margin exige um valor"
      RAM_MARGIN="$2"; RAM_MARGIN_EXPLICIT=1; shift 2
      ;;
    --ram-margin=*)
      RAM_MARGIN="${1#*=}"; RAM_MARGIN_EXPLICIT=1; shift
      ;;
    --cache-ram)
      [[ $# -ge 2 ]] || die "--cache-ram exige um valor"
      CACHE_RAM="$2"; CACHE_RAM_EXPLICIT=1; shift 2
      ;;
    --cache-ram=*)
      CACHE_RAM="${1#*=}"; CACHE_RAM_EXPLICIT=1; shift
      ;;
    --max-ram)
      [[ $# -ge 2 ]] || die "--max-ram exige um valor"
      MAX_RAM="$2"; shift 2
      ;;
    --max-ram=*)
      MAX_RAM="${1#*=}"; shift
      ;;
    --strp-profile)
      [[ $# -ge 2 ]] || die "--strp-profile exige um caminho"
      STRP_PROFILE="$2"; shift 2
      ;;
    --strp-profile=*)
      STRP_PROFILE="${1#*=}"; shift
      ;;
    --prompt-cache)
      [[ $# -ge 2 ]] || die "--prompt-cache exige um caminho"
      PROMPT_CACHE="$2"; shift 2
      ;;
    --prompt-cache=*)
      PROMPT_CACHE="${1#*=}"; shift
      ;;
    --preset)
      [[ $# -ge 2 ]] || die "--preset exige um caminho"
      PRESET="$2"; shift 2
      ;;
    --preset=*)
      PRESET="${1#*=}"; shift
      ;;
    --alias)
      [[ $# -ge 2 ]] || die "--alias exige um nome"
      ALIAS="$2"; shift 2
      ;;
    --alias=*)
      ALIAS="${1#*=}"; shift
      ;;
    --max-tokens)
      [[ $# -ge 2 ]] || die "--max-tokens exige um valor"
      MAX_TOKENS="$2"; shift 2
      ;;
    --max-tokens=*)
      MAX_TOKENS="${1#*=}"; shift
      ;;
    --min-output-tokens)
      [[ $# -ge 2 ]] || die "--min-output-tokens exige um valor"
      MIN_OUTPUT_TOKENS="$2"; shift 2
      ;;
    --min-output-tokens=*)
      MIN_OUTPUT_TOKENS="${1#*=}"; shift
      ;;
    --parallel)
      [[ $# -ge 2 ]] || die "--parallel exige um valor"
      PARALLEL="$2"; shift 2
      ;;
    --parallel=*)
      PARALLEL="${1#*=}"; shift
      ;;
    --reasoning-effort)
      [[ $# -ge 2 ]] || die "--reasoning-effort exige um nível"
      REASONING_EFFORT="$2"; shift 2
      ;;
    --reasoning-effort=*)
      REASONING_EFFORT="${1#*=}"; shift
      ;;
    --preserve-thinking)
      if [[ $# -ge 2 && ( "$2" == "true" || "$2" == "false" ) ]]; then
        PRESERVE_THINKING="$2"; shift 2
      else
        PRESERVE_THINKING="true"; shift
      fi
      ;;
    --preserve-thinking=*)
      PRESERVE_THINKING="${1#*=}"; shift
      ;;
    --no-preserve-thinking)
      PRESERVE_THINKING="false"; shift
      ;;
    --thinking-budget)
      [[ $# -ge 2 ]] || die "--thinking-budget exige um valor"
      THINKING_BUDGET="$2"; shift 2
      ;;
    --thinking-budget=*)
      THINKING_BUDGET="${1#*=}"; shift
      ;;
    --usage-log)
      [[ $# -ge 2 ]] || die "--usage-log exige um caminho"
      USAGE_LOG="$2"; shift 2
      ;;
    --usage-log=*)
      USAGE_LOG="${1#*=}"; shift
      ;;
    --slot-save-path)
      [[ $# -ge 2 ]] || die "--slot-save-path exige um diretório"
      SLOT_SAVE_PATH="$2"; shift 2
      ;;
    --slot-save-path=*)
      SLOT_SAVE_PATH="${1#*=}"; shift
      ;;
    --auto-unload)
      [[ $# -ge 2 ]] || die "--auto-unload exige segundos"
      AUTO_UNLOAD="$2"; shift 2
      ;;
    --auto-unload=*)
      AUTO_UNLOAD="${1#*=}"; shift
      ;;
    --out)
      [[ $# -ge 2 ]] || die "--out exige um diretório"
      OUT_DIR="$2"; shift 2
      ;;
    --out=*)
      OUT_DIR="${1#*=}"; shift
      ;;
    --effort)
      [[ $# -ge 2 ]] || die "--effort exige um valor"
      AGENT_EFFORT="$2"; shift 2
      ;;
    --effort=*)
      AGENT_EFFORT="${1#*=}"; shift
      ;;
    --sampling)
      [[ $# -ge 2 ]] || die "--sampling exige um preset"
      AGENT_SAMPLING="$2"; shift 2
      ;;
    --sampling=*)
      AGENT_SAMPLING="${1#*=}"; shift
      ;;
    --protocol)
      [[ $# -ge 2 ]] || die "--protocol exige um valor"
      AGENT_PROTOCOL="$2"; shift 2
      ;;
    --protocol=*)
      AGENT_PROTOCOL="${1#*=}"; shift
      ;;
    --lang)
      [[ $# -ge 2 ]] || die "--lang exige pt-br ou en"
      AGENT_LANG="$2"; shift 2
      ;;
    --lang=*)
      AGENT_LANG="${1#*=}"; shift
      ;;
    --exec-mode)
      [[ $# -ge 2 ]] || die "--exec-mode exige um valor"
      AGENT_EXEC_MODE="$2"; shift 2
      ;;
    --exec-mode=*)
      AGENT_EXEC_MODE="${1#*=}"; shift
      ;;
    --max-steps)
      [[ $# -ge 2 ]] || die "--max-steps exige um valor"
      AGENT_MAX_STEPS="$2"; shift 2
      ;;
    --max-steps=*)
      AGENT_MAX_STEPS="${1#*=}"; shift
      ;;
    --max-handoffs)
      [[ $# -ge 2 ]] || die "--max-handoffs exige um valor"
      AGENT_MAX_HANDOFFS="$2"; shift 2
      ;;
    --max-handoffs=*)
      AGENT_MAX_HANDOFFS="${1#*=}"; shift
      ;;
    --online)
      BUILD_OFFLINE=0; shift
      ;;
    --clean-debug)
      BUILD_CLEAN_DEBUG=1; shift
      ;;
    --nice)
      USE_NICE=1; shift
      ;;
    --no-nice)
      USE_NICE=0; shift
      ;;
    --head-host)
      HEAD_HOST=1; shift
      ;;
    --jinja)
      JINJA=1; shift
      ;;
    --no-webui)
      NO_WEBUI=1; shift
      ;;
    --open)
      OPEN=1; shift
      ;;
    --prefill-cpu)
      PREFILL_CPU=1; PREFILL_CPU_EXPLICIT=1; shift
      ;;
    --no-prefill-cpu)
      PREFILL_CPU=0; PREFILL_CPU_EXPLICIT=1; shift
      ;;
    --host)
      [[ $# -ge 2 ]] || die "--host exige um valor"
      HOST="$2"; shift 2
      ;;
    --host=*)
      HOST="${1#*=}"; shift
      ;;
    --port)
      [[ $# -ge 2 ]] || die "--port exige um valor"
      PORT="$2"; PORT_EXPLICIT=1; shift 2
      ;;
    --port=*)
      PORT="${1#*=}"; PORT_EXPLICIT=1; shift
      ;;
    --addr)
      [[ $# -ge 2 ]] || die "--addr exige um valor"
      ADDR="$2"; shift 2
      ;;
    --addr=*)
      ADDR="${1#*=}"; shift
      ;;
    --log)
      [[ $# -ge 2 ]] || die "--log exige um caminho"
      LOG_FILE="$2"; shift 2
      ;;
    --log=*)
      LOG_FILE="${1#*=}"; shift
      ;;
    --)
      shift
      ARGS+=("$@")
      break
      ;;
    serve|agent|chat|bench|generate|score|calibrate|calibrate-spec|info|sweep|probe|tune|check|build)
      if [[ "$MODE_SET" -eq 0 ]]; then
        MODE="$1"; MODE_SET=1
      else
        ARGS+=("$1")
      fi
      shift
      ;;
    spec)
      if [[ "$MODE" == "calibrate" && "$SPEC_SUBCMD_CONSUMED" -eq 0 ]]; then
        MODE="calibrate-spec"
        SPEC_SUBCMD_CONSUMED=1
      else
        ARGS+=("$1")
      fi
      shift
      ;;
    *.gguf)
      if [[ "$MODEL_SET" -eq 0 ]]; then
        MODEL="$1"; MODEL_SET=1; MODEL_VIA_SHORTCUT=0
      else
        ARGS+=("$1")
      fi
      shift
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

# =============================================================================
# 4. Normalização independente de ordem e exportação de ambiente
# =============================================================================

case "$MODE" in
  serve|agent|chat|bench|generate|score|calibrate|calibrate-spec|info|sweep|probe|tune|check|build) ;;
  *) die "modo inválido: $MODE" ;;
esac

if [[ "$PROFILE_CODING_Q5" -eq 1 && "$PROFILE_MAX_CONTEXT" -eq 1 ]]; then
  die "escolha um perfil: --coding-q5-32k prioriza latência; --max-context prioriza janela de 256k"
fi

# Perfis de trabalho e código.
if [[ "$PROFILE_CODING_Q5" -eq 1 ]]; then
  # Perfil calibrado em Swift Qwen4 IQ2_S para código com menor latência.
  if [[ "$CTX_EXPLICIT" -eq 0 ]]; then CTX="32768"; fi
  if [[ "$KV_EXPLICIT" -eq 0 ]]; then KV="q5"; KV_EXPLICIT=1; fi
  if [[ "$CHUNK_EXPLICIT" -eq 0 ]]; then CHUNK="1024"; CHUNK_EXPLICIT=1; fi
  if [[ "$MTP_EXPLICIT" -eq 0 ]]; then MTP="0"; MTP_EXPLICIT=1; fi
  if [[ "$SPEC_TYPE_EXPLICIT" -eq 0 ]]; then SPEC_TYPE="none"; SPEC_TYPE_EXPLICIT=1; fi
  if [[ "$LONG_CTX_EXPLICIT" -eq 0 ]]; then LONG_CTX=0; LONG_CTX_EXPLICIT=1; fi
  if [[ "$REQUANT_EXPLICIT" -eq 0 ]]; then REQUANT=""; fi
  if [[ "$PREFILL_CPU_EXPLICIT" -eq 0 ]]; then PREFILL_CPU=0; fi
fi

if [[ "$PROFILE_MAX_CONTEXT" -eq 1 ]]; then
  # Perfil já calibrado em Swift Qwen4 IQ2_S, GTX 1650 sm_75, com 384 MiB de margem.
  # Os valores explícitos do usuário continuam vencendo o perfil.
  if [[ "$CTX_EXPLICIT" -eq 0 ]]; then CTX="262144"; fi
  if [[ "$KV_EXPLICIT" -eq 0 ]]; then KV="q2"; KV_EXPLICIT=1; fi
  if [[ "$CHUNK_EXPLICIT" -eq 0 ]]; then CHUNK="1024"; CHUNK_EXPLICIT=1; fi
  if [[ "$MTP_EXPLICIT" -eq 0 ]]; then MTP="0"; MTP_EXPLICIT=1; fi
  if [[ "$SPEC_TYPE_EXPLICIT" -eq 0 ]]; then SPEC_TYPE="none"; SPEC_TYPE_EXPLICIT=1; fi
  if [[ "$LONG_CTX_EXPLICIT" -eq 0 ]]; then LONG_CTX=0; LONG_CTX_EXPLICIT=1; fi
  if [[ "$REQUANT_EXPLICIT" -eq 0 ]]; then REQUANT=""; fi
  if [[ "$PREFILL_CPU_EXPLICIT" -eq 0 ]]; then PREFILL_CPU=0; fi
fi

if [[ "$PROFILE_CODING" -eq 1 ]]; then
  if [[ "$MODE" == "calibrate" ]]; then
    PROFILE_CAL_CODING=1
  elif [[ "$MODE" == "serve" || "$MODE" == "sweep" ]]; then
    AGENT_SERVE=1
  fi
  if [[ "$PROFILE_CODING_QUALITY" -eq 0 && "$PROFILE_QUALITY" -eq 0 && "$MODE" =~ ^(serve|bench|generate)$ ]]; then
    if [[ "$MTP_EXPLICIT" -eq 0 ]]; then MTP="2"; fi
    if [[ "$SPEC_TYPE_EXPLICIT" -eq 0 ]]; then SPEC_TYPE="ngram-cache"; fi
    if [[ "$CHUNK_EXPLICIT" -eq 0 ]]; then CHUNK="512"; fi
    SPEC_NGRAM_SIZE_M="${SPEC_NGRAM_SIZE_M:-4}"
    SPEC_DRAFT_N_MAX="${SPEC_DRAFT_N_MAX:-4}"
    export STRATA_MTP_ADAPT_THRESH="${STRATA_MTP_ADAPT_THRESH:-9,6}"
    export STRATA_SNAP_MAX="${STRATA_SNAP_MAX:-4}"
  fi
fi

if [[ "$PROFILE_CODING_QUALITY" -eq 1 ]]; then
  AGENT_SERVE=1
  if [[ "$REQUANT_EXPLICIT" -eq 0 ]]; then
    REQUANT=""
  fi
fi

if [[ "$PROFILE_QUALITY" -eq 1 && "$REQUANT_EXPLICIT" -eq 0 ]]; then
  REQUANT=""
fi

if [[ "$PROFILE_LOW_RAM" -eq 1 ]]; then
  if [[ "$CACHE_RAM_EXPLICIT" -eq 0 ]]; then CACHE_RAM="0"; fi
  if [[ "$RAM_MARGIN_EXPLICIT" -eq 0 ]]; then RAM_MARGIN="1024"; fi
  if [[ "$PLE_CACHE_EXPLICIT" -eq 0 ]]; then PLE_CACHE_MIB="128"; fi
fi

if [[ "$AGENT_SERVE" -eq 1 ]]; then
  MAX_TOKENS="${MAX_TOKENS:-12288}"
  MIN_OUTPUT_TOKENS="${MIN_OUTPUT_TOKENS:-3072}"
  THINKING_BUDGET="${THINKING_BUDGET:-2048}"
  PARALLEL="${PARALLEL:-1}"
  ALIAS="${ALIAS:-qwen4-devops-ptbr}"
  if [[ "$CACHE_RAM_EXPLICIT" -eq 0 ]]; then CACHE_RAM="${CACHE_RAM:-2048}"; fi
  REASONING_EFFORT="${REASONING_EFFORT:-high}"
  if [[ -z "$PRESERVE_THINKING" ]]; then PRESERVE_THINKING="true"; fi
fi

if [[ "$PROFILE_CAL_CODING" -eq 1 ]]; then
  CAL_TASK="${CAL_TASK:-coding}"
  CAL_PP="128,512,2048,4096"
  CAL_TG="64"
  CAL_CHUNK_VALUES="256,512,1024,2048"
  CAL_MINUTES="20"
  CAL_SAMPLES="16"
fi

if [[ "$PROFILE_CAL_QUICK" -eq 1 ]]; then
  CAL_MINUTES="10"
  CAL_SAMPLES="8"
  CAL_REPS="1"
  CAL_PP="128,512,2048"
  CAL_CHUNK_VALUES="256,512,1024,2048"
fi

# Promoção automática para --long-ctx em janelas > 16384 quando KV cabe melhor em RAM.
case "$MODE" in
  serve|chat|bench|generate|score|calibrate|calibrate-spec)
    if is_uint "$CTX" && (( CTX > 16384 )); then
      if [[ "$LONG_CTX" -eq 0 ]]; then
        if [[ "$AUTO_LONG_CTX" -eq 1 && "$KV_EXPLICIT" -eq 0 && "$LONG_CTX_EXPLICIT" -eq 0 ]]; then
          LONG_CTX=1
          AUTO_LONG_CTX_TRIGGERED=1
        else
          LONG_CTX_RISK_WARN=1
        fi
      fi
    fi
    ;;
esac

# Definição determinística do KV e caminho streamed.
if [[ "$LONG_CTX" -eq 1 ]]; then
  if [[ "$ENV_KV_HOST_SET" -eq 1 ]]; then
    if [[ -z "$KV" ]]; then KV="f16"; fi
    export STRATA_KV_HOST
  else
    KV_STREAM=1
    if [[ -z "$KV_RESIDENT_MIB" ]]; then KV_RESIDENT_MIB="128"; fi
    if [[ -z "$KV" ]]; then KV="q8"; fi
  fi
else
  if [[ -z "$KV" ]]; then
    if [[ "$PROFILE_QUALITY" -eq 1 && "$PROFILE_CODING_QUALITY" -eq 0 ]]; then
      KV="q8"
    else
      KV="q5"
    fi
  fi
fi
if [[ "$KV_STREAM" -eq 1 && -z "$KV_RESIDENT_MIB" ]]; then
  KV_RESIDENT_MIB="128"
fi

ADDR="${ADDR:-$HOST:$PORT}"

case "${REQUANT,,}" in
  off|none|0|"") REQUANT="" ;;
esac

CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/rusting_strata"

# Exporta variáveis de runtime validadas (alinhadas ao tune_system_qwen4.sh).
export CUDA_DEVICE_ORDER
export STRATA_CUDA_PARALLEL_UPLOAD="${STRATA_CUDA_PARALLEL_UPLOAD:-0}"
export STRATA_PREFILL_PROTECT="${STRATA_PREFILL_PROTECT:-1}"
export STRATA_PRELOAD="${STRATA_PRELOAD:-0}"
export STRATA_CPU_PREFETCH="${STRATA_CPU_PREFETCH:-0}"
export STRATA_COLD_KEEP="${STRATA_COLD_KEEP:-1}"
export STRATA_NO_PAGEOUT="${STRATA_NO_PAGEOUT:-1}"
export STRATA_DIRECT_ROWS="${STRATA_DIRECT_ROWS:-0}"
export STRATA_SSD_KEEPALIVE
export STRATA_CUDA_TRIM_STACK
export STRATA_CUBIN_CACHE_DIR="${STRATA_CUBIN_CACHE_DIR:-$CACHE_DIR}"

EXPORTED_ENV+=(
  "CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER"
  "STRATA_CUDA_PARALLEL_UPLOAD=$STRATA_CUDA_PARALLEL_UPLOAD"
  "STRATA_PREFILL_PROTECT=$STRATA_PREFILL_PROTECT"
  "STRATA_PRELOAD=$STRATA_PRELOAD"
  "STRATA_CPU_PREFETCH=$STRATA_CPU_PREFETCH"
  "STRATA_COLD_KEEP=$STRATA_COLD_KEEP"
  "STRATA_NO_PAGEOUT=$STRATA_NO_PAGEOUT"
  "STRATA_DIRECT_ROWS=$STRATA_DIRECT_ROWS"
  "STRATA_SSD_KEEPALIVE=$STRATA_SSD_KEEPALIVE"
  "STRATA_CUDA_TRIM_STACK=$STRATA_CUDA_TRIM_STACK"
  "STRATA_CUBIN_CACHE_DIR=$STRATA_CUBIN_CACHE_DIR"
)
if [[ -n "${STRATA_MTP_ADAPT_THRESH:-}" ]]; then
  export STRATA_MTP_ADAPT_THRESH
  EXPORTED_ENV+=("STRATA_MTP_ADAPT_THRESH=$STRATA_MTP_ADAPT_THRESH")
fi
if [[ -n "${STRATA_SNAP_MAX:-}" ]]; then
  export STRATA_SNAP_MAX
  EXPORTED_ENV+=("STRATA_SNAP_MAX=$STRATA_SNAP_MAX")
fi

if [[ "$NO_UPDATE_CHECK" -eq 1 ]]; then
  export STRATA_NO_UPDATE_CHECK=1
  EXPORTED_ENV+=("STRATA_NO_UPDATE_CHECK=1")
fi
if [[ "$AVX512" -eq 1 ]]; then
  export STRATA_AVX512=1
  EXPORTED_ENV+=("STRATA_AVX512=1")
fi
if [[ "$LONG_CTX" -eq 1 && "$ENV_KV_HOST_SET" -eq 1 ]]; then
  EXPORTED_ENV+=("STRATA_KV_HOST=$STRATA_KV_HOST")
fi

# Atalhos de modelo (--swift / --ud / --auto-model) valem apenas para modos GGUF.
case "$MODE" in
  agent|probe|tune|check|build)
    if [[ "$MODEL_VIA_SHORTCUT" -eq 1 ]]; then
      MODEL=""
    fi
    ;;
  *)
    resolve_model_alias
    ;;
esac

# Lista de perfis ativos para resumo legível.
ACTIVE_PROFILES=()
[[ "$AGENT_SERVE" -eq 1 ]] && ACTIVE_PROFILES+=("agent-serve")
[[ "$PROFILE_CODING" -eq 1 ]] && ACTIVE_PROFILES+=("coding")
[[ "$PROFILE_CODING_QUALITY" -eq 1 ]] && ACTIVE_PROFILES+=("coding-quality")
[[ "$PROFILE_CODING_Q5" -eq 1 ]] && ACTIVE_PROFILES+=("coding-q5-32k")
[[ "$PROFILE_MAX_CONTEXT" -eq 1 ]] && ACTIVE_PROFILES+=("max-context-q2")
[[ "$PROFILE_QUALITY" -eq 1 ]] && ACTIVE_PROFILES+=("quality")
[[ "$PROFILE_FAST" -eq 1 ]] && ACTIVE_PROFILES+=("fast")
[[ "$PROFILE_LOW_RAM" -eq 1 ]] && ACTIVE_PROFILES+=("low-ram")
[[ "$LONG_CTX" -eq 1 ]] && ACTIVE_PROFILES+=("long-ctx")
[[ "$PROFILE_CAL_CODING" -eq 1 ]] && ACTIVE_PROFILES+=("calibrate-coding")
[[ "$PROFILE_CAL_QUICK" -eq 1 ]] && ACTIVE_PROFILES+=("calibrate-quick")
[[ "$CHUNK" == "auto" && "$MTP" == "auto" && "$SHORT" == "auto" ]] && ACTIVE_PROFILES+=("calibrated")

# =============================================================================
# 5. Preflight: binário, modelo, disco, GPU, RAM/swap, calibração, porta
# =============================================================================

say "== Qwen4-35B-A3B no RustingStrata =="

USES_GGUF=0
USES_PRIO=0
case "$MODE" in
  tune|check|build) ;;
  agent|probe) USES_PRIO=1 ;;
  *) USES_GGUF=1; USES_PRIO=1 ;;
esac

if [[ "$MODE" == "tune" || "$MODE" == "check" ]]; then
  [[ -x "$TUNE_SCRIPT" ]] || die "script de tuning não encontrado ou sem execução: $TUNE_SCRIPT"
  info "Tuning  : $TUNE_SCRIPT"
elif [[ "$MODE" == "build" ]]; then
  command -v cargo >/dev/null 2>&1 || die "'cargo' não encontrado no PATH"
  info "Raiz    : $ROOT"
  if command -v df >/dev/null 2>&1; then
    NVME_AVAIL_GB="$(df -BG --output=avail "$ROOT" 2>/dev/null | awk 'NR==2 {gsub(/[^0-9]/,""); print $1}' || echo 0)"
    NVME_USED_PCT="$(df --output=pcent "$ROOT" 2>/dev/null | awk 'NR==2 {gsub(/[^0-9]/,""); print $1}' || echo 0)"
    info "Disco   : ${NVME_AVAIL_GB} GiB livres (${NVME_USED_PCT}% usado)"
    if is_uint "${NVME_AVAIL_GB:-}" && (( NVME_AVAIL_GB < NVME_WARN_FREE_GB || NVME_USED_PCT > 80 )); then
      warn "espaço livre baixo no NVMe (${NVME_AVAIL_GB} GiB, ${NVME_USED_PCT}% usado); compilando com CARGO_PROFILE_*_DEBUG=0"
    fi
  fi
else
  if [[ "$MODE" == "probe" ]]; then
    [[ -x "$PROBE_BIN" ]] || die "binário agent_probe não encontrado: $PROBE_BIN
       compile com: bench/gtx1650/scripts/run-qwen4-optimized.sh build"
    PROBE_BIN="$(readlink -f "$PROBE_BIN" 2>/dev/null || printf '%s' "$PROBE_BIN")"
    info "Probe   : $PROBE_BIN"
  else
    [[ -x "$BIN" ]] || die "binário não encontrado ou sem execução: $BIN
       compile com: bench/gtx1650/scripts/run-qwen4-optimized.sh build"
    BIN="$(readlink -f "$BIN" 2>/dev/null || printf '%s' "$BIN")"
    BIN_SHA="$(sha256sum "$BIN" 2>/dev/null | cut -c1-12 || echo '?')"
    info "Binário : $BIN (sha256 $BIN_SHA…)"
    if [[ "$MODE" == "sweep" ]]; then
      [[ -x "$PROBE_BIN" ]] || die "binário agent_probe necessário para sweep: $PROBE_BIN
       compile com: bench/gtx1650/scripts/run-qwen4-optimized.sh build"
      [[ -x "$SWEEP_SCRIPT" ]] || die "script sweep não encontrado: $SWEEP_SCRIPT"
      info "Sweep   : $SWEEP_SCRIPT"
    fi
  fi

  # Frescor do binário em relação ao último commit.
  if [[ -x "$BIN" ]] && command -v git >/dev/null 2>&1 && git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1; then
    COMMIT_TS="$(git -C "$ROOT" log -1 --format=%ct 2>/dev/null || echo 0)"
    BIN_TS="$(stat -c %Y "$BIN" 2>/dev/null || echo 0)"
    if [[ "$COMMIT_TS" -gt 0 && "$BIN_TS" -gt 0 && "$BIN_TS" -lt "$COMMIT_TS" ]]; then
      COMMIT_DESC="$(git -C "$ROOT" log -1 --format='%h %s' 2>/dev/null || true)"
      warn "o binário é anterior ao último commit ($COMMIT_DESC)"
      warn "recompile com: bench/gtx1650/scripts/run-qwen4-optimized.sh build"
    fi
  fi
fi

# Checagem de saúde HTTP para modos cliente/serve.
if [[ "$DRY_RUN" -eq 0 && "$PREFLIGHT_HEALTH" -eq 1 ]]; then
  if [[ "$MODE" == "agent" || "$MODE" == "probe" ]]; then
    CHECK_URL="http://$ADDR"
    if has_arg --url; then
      CHECK_URL="$(get_arg_value --url || printf '%s' "$CHECK_URL")"
    elif has_arg --port; then
      CHECK_PORT="$(get_arg_value --port || printf '%s' "$PORT")"
      CHECK_URL="http://127.0.0.1:$CHECK_PORT"
    fi
    if ! check_server_health "$CHECK_URL"; then
      die "servidor não respondeu em ${CHECK_URL%/}/health
       suba antes com: bench/gtx1650/scripts/run-qwen4-optimized.sh serve --coding --auto-model
       (ou ignore esta verificação com --no-preflight-health)"
    fi
    info "Servidor: ${CHECK_URL%/} (online)"
  elif [[ "$MODE" == "serve" && "$OPEN" -eq 0 ]]; then
    if check_server_health "http://$ADDR"; then
      die "já existe um servidor respondendo em http://$ADDR/health (porta em uso); pare o anterior ou use --port OUTRA_PORTA"
    fi
  fi
fi

if [[ "$USES_GGUF" -eq 1 ]]; then
  CAL_SUFFIX=""
  if [[ "$BACKEND" != "cuda" && "$BACKEND" != "auto" ]]; then
    CAL_SUFFIX="-$BACKEND"
  fi
  if [[ "$DEVICE" == *,* ]]; then
    CAL_SUFFIX+="-dev${DEVICE//,/-}"
  fi

  if [[ -z "$MODEL" ]]; then
    AVAIL_HINTS=()
    HINT_S="$(find_swift_model || true)"
    HINT_U="$(find_ud_model || true)"
    [[ -n "$HINT_S" ]] && AVAIL_HINTS+=("--swift ($HINT_S)")
    [[ -n "$HINT_U" ]] && AVAIL_HINTS+=("--ud ($HINT_U)")
    if (( ${#AVAIL_HINTS[@]} > 0 )); then
      die "informe o modelo com --model CAMINHO.gguf, MODEL=..., ou atalho ($(join_space "${AVAIL_HINTS[@]}") / --auto-model)"
    else
      die "informe o modelo com --model CAMINHO.gguf ou pela variável MODEL (nenhum checkpoint local padrão detectado)"
    fi
  fi
  [[ -f "$MODEL" ]] || die "modelo não encontrado: $MODEL"
  MODEL="$(readlink -f "$MODEL" 2>/dev/null || printf '%s' "$MODEL")"
  CALIB_PATH="$CACHE_DIR/strata-$(basename "$MODEL" .gguf)${CAL_SUFFIX}.json"

  MODEL_SIZE="$(stat -c %s "$MODEL" 2>/dev/null || echo 0)"
  MODEL_SIZE_H="$(human_size "$MODEL_SIZE")"
  STORAGE_TIER="$(detect_storage_medium "$MODEL")"

  info "Modelo  : $MODEL ($MODEL_SIZE_H, disco=$STORAGE_TIER)"
  if [[ "$STORAGE_TIER" == "sata-ssd" || "$STORAGE_TIER" == "hdd" ]]; then
    info "Nota I/O: modelo em $STORAGE_TIER (em medições pareadas, Swift no NVMe foi 2,57x mais rápido no agente)"
  fi

  if [[ "$MODEL" =~ -00001-of-00002\.gguf$ ]]; then
    SHARD2="${MODEL/-00001-of-00002/-00002-of-00002}"
    if [[ -f "$SHARD2" ]]; then
      info "Shard 2 : $SHARD2 ($(human_size "$(stat -c %s "$SHARD2")"))"
    elif [[ -n "$PLE" && -f "$PLE" ]]; then
      info "PLE     : $PLE ($(human_size "$(stat -c %s "$PLE")"))"
    else
      warn "segundo shard não encontrado: $SHARD2"
    fi
  fi

  # GPU.
  GPU_NAME=""
  GPU_FREE=""
  if [[ "$BACKEND" == "cuda" || "$BACKEND" == "auto" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
      DEVICE0="${DEVICE%%,*}"
      GPU_LINE="$(nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits -i "$DEVICE0" 2>/dev/null | head -n1 || true)"
      if [[ -n "$GPU_LINE" ]]; then
        GPU_NAME="$(printf '%s' "$GPU_LINE" | cut -d, -f1 | sed 's/^ *//;s/ *$//')"
        GPU_TOTAL="$(printf '%s' "$GPU_LINE" | cut -d, -f2 | tr -d ' ')"
        GPU_FREE="$(printf '%s' "$GPU_LINE" | cut -d, -f3 | tr -d ' ')"
        info "GPU     : $GPU_NAME, ${GPU_TOTAL} MiB totais, ${GPU_FREE} MiB livres"
        if is_uint "${GPU_FREE:-}" && (( GPU_FREE < VRAM_WARN_FREE_MB )); then
          warn "VRAM livre (${GPU_FREE} MiB) abaixo de ${VRAM_WARN_FREE_MB} MiB; mantenha compositor/browser/IDE na Intel Iris Xe"
          GPU_PROCS="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader -i "$DEVICE0" 2>/dev/null || true)"
          [[ -n "$GPU_PROCS" ]] && info "Processos GPU: $GPU_PROCS"
        fi
      else
        warn "nvidia-smi não retornou a GPU $DEVICE0"
      fi
    else
      warn "nvidia-smi não encontrado; não foi possível verificar a GPU CUDA"
    fi
  else
    info "GPU     : backend $BACKEND (verificação CUDA ignorada)"
  fi

  # RAM & Swap.
  if [[ -r /proc/meminfo ]]; then
    MEM_TOTAL="$(awk '/^MemTotal:/ {printf "%d", $2/1024}' /proc/meminfo)"
    MEM_AVAIL="$(awk '/^MemAvailable:/ {printf "%d", $2/1024}' /proc/meminfo)"
    SWAP_USED="$(awk '/^SwapTotal:/ {t=$2} /^SwapFree:/ {f=$2} END {printf "%d", (t-f)/1024}' /proc/meminfo)"
    info "RAM     : ${MEM_TOTAL} MiB total, ${MEM_AVAIL} MiB disponível, swap usado=${SWAP_USED} MiB"
    if is_uint "${MEM_AVAIL:-}" && (( MEM_AVAIL < MIN_FREE_RAM_MB )); then
      warn "RAM disponível abaixo de ${MIN_FREE_RAM_MB} MiB; o modelo tem ~31,7 GB e pode thrashar"
    fi
    if is_uint "${SWAP_USED:-}" && (( SWAP_USED > SWAP_WARN_MB )); then
      warn "swap já em uso (${SWAP_USED} MiB > ${SWAP_WARN_MB} MiB); risco de si/so durante prefill com page-cache"
    fi
  fi

  # Espaço em disco (NVMe do projeto / cache).
  if command -v df >/dev/null 2>&1; then
    NVME_AVAIL_GB="$(df -BG --output=avail "$ROOT" 2>/dev/null | awk 'NR==2 {gsub(/[^0-9]/,""); print $1}' || echo 0)"
    NVME_USED_PCT="$(df --output=pcent "$ROOT" 2>/dev/null | awk 'NR==2 {gsub(/[^0-9]/,""); print $1}' || echo 0)"
    if is_uint "${NVME_AVAIL_GB:-}" && (( NVME_AVAIL_GB < NVME_WARN_FREE_GB || NVME_USED_PCT > 80 )); then
      warn "espaço livre em $ROOT baixo (${NVME_AVAIL_GB} GiB livres, ${NVME_USED_PCT}% usado); mantenha >= 20% livres no NVMe"
    fi
  fi

  # Calibração.
  CAL_CHUNK=""; CAL_MTP=""; CAL_SHORT=""; CAL_THREADS=""; CAL_CTX=""; CAL_GPU=""; CAL_BYTES=""
  CAL_PF_TOKS=""; CAL_DEC_TOKS=""
  if [[ -f "$CALIB_PATH" ]]; then
    CAL_CHUNK="$(cal_num "$CALIB_PATH" chunk)"
    CAL_MTP="$(cal_num "$CALIB_PATH" mtp)"
    CAL_SHORT="$(cal_num "$CALIB_PATH" short)"
    CAL_THREADS="$(cal_num "$CALIB_PATH" threads)"
    CAL_CTX="$(cal_num "$CALIB_PATH" ctx)"
    CAL_GPU="$(cal_str "$CALIB_PATH" gpu)"
    CAL_BYTES="$(cal_num "$CALIB_PATH" bytes)"
    CAL_PF_TOKS="$(cal_float "$CALIB_PATH" prefill_tok_s)"
    CAL_DEC_TOKS="$(cal_float "$CALIB_PATH" decode_tok_s)"

    info "Calibração: $CALIB_PATH"
    info "  chunk=${CAL_CHUNK:-?} mtp=${CAL_MTP:-?} short=${CAL_SHORT:-?} threads=${CAL_THREADS:-auto} ctx_medido=${CAL_CTX:-?} (pf=${CAL_PF_TOKS:-?} dec=${CAL_DEC_TOKS:-?} tok/s)"

    if [[ -n "$CAL_BYTES" && "$CAL_BYTES" != "$MODEL_SIZE" ]]; then
      warn "a calibração foi medida em outro arquivo ($CAL_BYTES bytes); o engine vai ignorá-la"
    fi
    if [[ -n "$CAL_GPU" && -n "$GPU_NAME" && "$CAL_GPU" != "$GPU_NAME" ]]; then
      warn "a calibração foi medida em '$CAL_GPU' e a GPU atual é '$GPU_NAME'; o engine pode ignorá-la"
    fi
    if [[ "$MODE" != "calibrate" && "$MODE" != "calibrate-spec" && -n "$CAL_CTX" && "$CAL_CTX" != "$CTX" ]]; then
      if [[ "$PROFILE_CODING_Q5" -eq 1 && "$CTX" == "32768" && "$KV" == "q5" \
          && "$CHUNK" == "1024" && "$MTP" == "0" && "$SPEC_TYPE" == "none" ]]; then
        info "Dica    : cache global mede ctx=$CAL_CTX; coding-q5-32k usa a calibração q5/32k preservada, com seus valores fixos"
      else
        info "Dica    : calibração medida em ctx=$CAL_CTX (atual ctx=$CTX); re-calibre se desejar com: run-qwen4-optimized.sh calibrate --calibrate-coding --ctx $CTX"
      fi
    fi

    if [[ "$CHUNK" != "auto" && -n "$CAL_CHUNK" && "$CHUNK" != "$CAL_CHUNK" ]]; then
      warn "CHUNK=$CHUNK explícito sobrepõe o chunk calibrado ($CAL_CHUNK); use --calibrated ou CHUNK=auto para aplicar"
    fi
    if [[ "$MTP" != "auto" && -n "$CAL_MTP" && "$MTP" != "$CAL_MTP" ]]; then
      warn "MTP=$MTP explícito sobrepõe o mtp calibrado ($CAL_MTP); use --calibrated ou MTP=auto para aplicar"
    fi
    if [[ "$SHORT" != "auto" && -n "$CAL_SHORT" && "$SHORT" != "$CAL_SHORT" ]]; then
      warn "SHORT=$SHORT explícito sobrepõe o short calibrado ($CAL_SHORT); use --calibrated ou SHORT=auto para aplicar"
    fi
    if [[ "$THREADS" != "auto" && -n "$CAL_THREADS" && "$THREADS" != "$CAL_THREADS" ]]; then
      warn "THREADS=$THREADS explícito sobrepõe o threads calibrado ($CAL_THREADS); use --calibrated ou THREADS=auto para aplicar"
    fi
  else
    warn "sem calibração em $CALIB_PATH; o engine usará defaults internos (chunk 4096, mtp 0, short 32)"
    warn "rode 'bench/gtx1650/scripts/run-qwen4-optimized.sh calibrate --calibrate-coding' para medir esta máquina"
  fi

  # Perfil de especialistas.
  if [[ -d "$CACHE_DIR" ]]; then
    PROFILE_COUNT="$(find "$CACHE_DIR" -maxdepth 1 -type f -name 'profile-qwen4exp-*.f32' 2>/dev/null | wc -l | tr -d ' ')"
  else
    PROFILE_COUNT="0"
  fi
  if [[ "$PROFILE_COUNT" -gt 0 ]]; then
    info "Perfil  : $PROFILE_COUNT perfil(is) qwen4exp em $CACHE_DIR"
  else
    info "Perfil  : nenhum perfil qwen4exp em $CACHE_DIR; a primeira execução será fria"
  fi

  # ulimit memlock.
  ULIMIT_L="$(ulimit -l 2>/dev/null || echo '?')"
  if [[ "$ULIMIT_L" != "unlimited" ]]; then
    if ulimit -l unlimited 2>/dev/null; then
      info "ulimit -l: ajustado para unlimited"
    else
      warn "ulimit -l=$ULIMIT_L; memória pinada pode falhar (configure /etc/security/limits.d/99-rustingstrata-llm.conf)"
    fi
  fi

  # Avisos de segurança, VRAM e trade-off.
  if [[ -n "$REQUANT" ]]; then
    warn "REQUANT=$REQUANT ativo (opt-in lossy: troca fidelidade por velocidade; padrão lossless sem --dense-requant)"
  fi
  if [[ "$BACKEND" == "cuda" || "$BACKEND" == "auto" ]] && is_uint "${VRAM_MARGIN:-}" && (( VRAM_MARGIN < 384 )); then
    warn "VRAM_MARGIN=$VRAM_MARGIN < 384 MiB arrisca CUDA OOM na GTX 1650 com desktop ativo (256 MiB falhou no Marco 2/3)"
  fi
  if [[ "$AUTO_LONG_CTX_TRIGGERED" -eq 1 ]]; then
    if [[ "$KV_STREAM" -eq 1 ]]; then
      info "Auto    : --long-ctx ativado automaticamente para CTX=$CTX (>16384): --kv-stream --kv-resident-mib ${KV_RESIDENT_MIB:-128}, KV=$KV (desative com --no-auto-long-ctx)"
    else
      info "Auto    : --long-ctx ativado automaticamente para CTX=$CTX (>16384): STRATA_KV_HOST=${STRATA_KV_HOST:-all}, KV=$KV"
    fi
  elif [[ "$LONG_CTX" -eq 1 ]]; then
    if [[ "$KV_STREAM" -eq 1 ]]; then
      info "Long-ctx: --kv-stream --kv-resident-mib ${KV_RESIDENT_MIB:-128}, KV=$KV"
    else
      info "Long-ctx: STRATA_KV_HOST=${STRATA_KV_HOST:-?}, KV=$KV"
    fi
  elif [[ "$LONG_CTX_RISK_WARN" -eq 1 ]] \
      && ! { [[ "$PROFILE_MAX_CONTEXT" -eq 1 && "$CTX" == "262144" && "$KV" == "q2" ]] \
          || [[ "$PROFILE_CODING_Q5" -eq 1 && "$CTX" == "32768" && "$KV" == "q5" ]]; }; then
    warn "CTX=$CTX > 16384 com LONG_CTX=0 e KV=$KV: alto risco de esgotar 4 GiB VRAM ou expulsar especialistas!"
  fi
  if [[ "$PROFILE_MAX_CONTEXT" -eq 1 ]]; then
    info "Max-context: validado em Swift IQ2_S, KV q2, ctx=262144, chunk=1024, MTP=0; perfil não validado com outras quants"
    if [[ "$MODEL" != *IQ2_S* && "$MODEL" != *IQ2-S* ]]; then
      warn "--max-context foi medido com Swift IQ2_S; confirme que --model aponta para esse quant antes de iniciar"
    fi
    if [[ "$LONG_CTX" -eq 1 ]]; then
      warn "--max-context usa KV q2 na GPU; --long-ctx/STRATA_KV_HOST=all muda o perfil medido"
    fi
    if [[ "$CTX" != "262144" || "$KV" != "q2" || "$CHUNK" != "1024" \
        || "$MTP" != "0" || "$SPEC_TYPE" != "none" || "$LONG_CTX" -eq 1 \
        || -n "$REQUANT" || "$PREFILL_CPU" -eq 1 ]]; then
      warn "perfil max-context alterado: a validação cobre ctx=262144, KV q2, chunk 1024, MTP 0, sem especulação, requantização densa ou prefill-cpu"
    fi
  fi
  if [[ "$PROFILE_CODING_Q5" -eq 1 ]]; then
    info "Coding-q5: calibrado em Swift IQ2_S com KV q5, ctx=32768, chunk=1024 e MTP=0"
    if [[ "$MODEL" != *IQ2_S* && "$MODEL" != *IQ2-S* ]]; then
      warn "--coding-q5-32k foi calibrado com Swift IQ2_S; confirme que --model aponta para esse quant"
    fi
    if [[ "$CTX" != "32768" || "$KV" != "q5" || "$CHUNK" != "1024" \
        || "$MTP" != "0" || "$SPEC_TYPE" != "none" || "$LONG_CTX" -eq 1 \
        || -n "$REQUANT" || "$PREFILL_CPU" -eq 1 ]]; then
      warn "perfil coding-q5-32k alterado: a calibração cobre ctx=32768, KV q5, chunk 1024, MTP 0, sem especulação, requantização densa ou prefill-cpu"
    fi
  fi
  if is_uint "${CTX:-}" && (( CTX > 32768 )) && [[ "$MODE" != "info" ]] \
      && ! { [[ "$PROFILE_MAX_CONTEXT" -eq 1 && "$CTX" == "262144" && "$KV" == "q2" ]]; }; then
    warn "CTX=$CTX ultrapassa o teto prático validado (32768) para 32 GiB RAM com modelo de ~31,7 GB; risco severo de paginação NVMe"
  fi
  if [[ -n "$PRESET" ]]; then
    warn "--preset $PRESET informado: flags explícitas passadas pelo launcher sobrescrevem chaves do arquivo (para paridade exata use --coding-quality)"
  fi
fi

# Prioridade de processo (nice/ionice). Sweep/tune/check/build não recebem wrapper.
if [[ "$USES_PRIO" -eq 1 && "$MODE" != "sweep" && "$USE_NICE" -eq 1 ]]; then
  if [[ "$NICE_LEVEL" == "auto" ]]; then
    if can_nice -15; then
      PRIO_PREFIX+=(nice -n -15)
    elif can_nice -5; then
      PRIO_PREFIX+=(nice -n -5)
    fi
  elif can_nice "$NICE_LEVEL"; then
    PRIO_PREFIX+=(nice -n "$NICE_LEVEL")
  fi
  if command -v ionice >/dev/null 2>&1 && ionice -c 2 -n 0 true 2>/dev/null; then
    PRIO_PREFIX+=(ionice -c 2 -n 0)
  fi
fi

# =============================================================================
# 6. Montagem das flags por modo
# =============================================================================

add_common_flags() {
  local flags_name="$1"
  local -n flags="$flags_name"

  [[ "$BACKEND" != "auto" ]] && flags+=(--backend "$BACKEND")
  [[ "$DEVICE" != "auto" ]] && flags+=(--device "$DEVICE")
  [[ "$PIN_MODE" != "off" && -n "$PIN_MODE" ]] && flags+=(--pin-mode "$PIN_MODE")
  [[ -n "$PLE_CACHE_MIB" && "$PLE_CACHE_MIB" != "auto" ]] && flags+=(--ple-cache-mib "$PLE_CACHE_MIB")
  [[ -n "$VRAM_MARGIN" && "$VRAM_MARGIN" != "auto" ]] && flags+=(--vram-margin "$VRAM_MARGIN")
  if [[ "$KV_STREAM" -eq 1 ]]; then
    flags+=(--kv-stream --kv-resident-mib "${KV_RESIDENT_MIB:-128}")
  fi
  [[ -n "$KV" && "$KV" != "auto" ]] && flags+=(--kv "$KV")
  [[ -n "$CTX" && "$CTX" != "auto" ]] && flags+=(--ctx "$CTX")
  [[ -n "$THREADS" && "$THREADS" != "auto" ]] && flags+=(--threads "$THREADS")
  [[ -n "$CHUNK" && "$CHUNK" != "auto" ]] && flags+=(--chunk "$CHUNK")
  [[ -n "$MTP" && "$MTP" != "auto" ]] && flags+=(--mtp "$MTP")
  [[ -n "$SHORT" && "$SHORT" != "auto" ]] && flags+=(--short "$SHORT")
  [[ -n "$SPEC_TYPE" && "$SPEC_TYPE" != "auto" ]] && flags+=(--spec-type "$SPEC_TYPE")
  [[ -n "$SPEC_NGRAM_SIZE_M" ]] && flags+=(--spec-ngram-size-m "$SPEC_NGRAM_SIZE_M")
  [[ -n "$SPEC_DRAFT_N_MAX" ]] && flags+=(--spec-draft-n-max "$SPEC_DRAFT_N_MAX")
  [[ -n "$RAM_MARGIN" && "$RAM_MARGIN" != "auto" ]] && flags+=(--ram-margin "$RAM_MARGIN")
  [[ -n "$MAX_RAM" && "$MAX_RAM" != "auto" ]] && flags+=(--max-ram "$MAX_RAM")
  [[ -n "$CACHE_RAM" && "$CACHE_RAM" != "auto" ]] && flags+=(--cache-ram "$CACHE_RAM")
  [[ -n "$REQUANT" ]] && flags+=(--dense-requant "$REQUANT")
  [[ -n "$PLE" ]] && flags+=(--ple "$PLE")
  [[ "$PREFILL_CPU" -eq 1 ]] && flags+=(--prefill-cpu)
  [[ "$HEAD_HOST" -eq 1 ]] && flags+=(--head-host)
  [[ -n "$STRP_PROFILE" ]] && flags+=(--strp-profile "$STRP_PROFILE")
  [[ -n "$PROMPT_CACHE" ]] && flags+=(--prompt-cache "$PROMPT_CACHE")
  [[ -n "$PRESET" ]] && flags+=(--preset "$PRESET")
  return 0
}

add_calibrate_common_flags() {
  local flags_name="$1"
  local -n cflags="$flags_name"

  cflags=(--model "$MODEL")
  [[ "$BACKEND" != "auto" ]] && cflags+=(--backend "$BACKEND")
  [[ "$DEVICE" != "auto" ]] && cflags+=(--device "$DEVICE")
  [[ -n "$CTX" && "$CTX" != "auto" ]] && cflags+=(--ctx "$CTX")
  if [[ -n "$KV" && "$KV" != "auto" ]]; then
    case "${KV,,}" in
      q5) cflags+=(--k q5 --v q5) ;;
      q5-*) cflags+=(--k q5 --v "${KV#*-}") ;;
      *-q5) cflags+=(--k "${KV%-*}" --v q5) ;;
      *) cflags+=(--kv "$KV") ;;
    esac
  fi
  [[ -n "$PLE" ]] && cflags+=(--ple "$PLE")
  [[ -n "$PLE_CACHE_MIB" && "$PLE_CACHE_MIB" != "auto" ]] && cflags+=(--ple-cache-mib "$PLE_CACHE_MIB")
  [[ -n "$VRAM_MARGIN" && "$VRAM_MARGIN" != "auto" ]] && cflags+=(--vram-margin "$VRAM_MARGIN")
  [[ -n "$THREADS" && "$THREADS" != "auto" ]] && cflags+=(--threads "$THREADS")
  [[ -n "$RAM_MARGIN" && "$RAM_MARGIN" != "auto" ]] && cflags+=(--ram-margin "$RAM_MARGIN")
  [[ -n "$MAX_RAM" && "$MAX_RAM" != "auto" ]] && cflags+=(--max-ram "$MAX_RAM")
  [[ -n "$CACHE_RAM" && "$CACHE_RAM" != "auto" ]] && cflags+=(--cache-ram "$CACHE_RAM")
  [[ -n "$REQUANT" ]] && cflags+=(--dense-requant "$REQUANT")
  [[ "$PREFILL_CPU" -eq 1 ]] && cflags+=(--prefill-cpu)
  [[ "$PIN_MODE" != "off" && -n "$PIN_MODE" ]] && cflags+=(--pin-mode "$PIN_MODE")
  return 0
}

mkdir_on_exec=()

case "$MODE" in
  agent)
    FLAGS=()
    if ! has_arg --url && ! has_arg --port; then
      FLAGS+=(--url "http://$ADDR")
    fi
    if ! has_arg --ctx; then
      FLAGS+=(--ctx "$CTX")
    fi
    if ! has_arg --max-tokens; then
      FLAGS+=(--max-tokens "${MAX_TOKENS:-4608}")
    fi
    if [[ -n "$AGENT_SAMPLING" ]] && ! has_arg --sampling; then
      FLAGS+=(--sampling "$AGENT_SAMPLING")
    fi
    EFF_SAMPLING="${AGENT_SAMPLING:-$(get_arg_value --sampling || true)}"
    EFF_SAMPLING="${EFF_SAMPLING:-qwen}"
    if [[ -n "$AGENT_EFFORT" ]] && ! has_arg --effort; then
      FLAGS+=(--effort "$AGENT_EFFORT")
    elif [[ "$EFF_SAMPLING" != "control" ]] && ! has_arg --effort; then
      FLAGS+=(--effort high)
    fi
    if [[ -n "$AGENT_PROTOCOL" ]] && ! has_arg --protocol; then FLAGS+=(--protocol "$AGENT_PROTOCOL"); fi
    if [[ -n "$AGENT_LANG" ]] && ! has_arg --lang; then FLAGS+=(--lang "$AGENT_LANG"); fi
    if [[ -n "$AGENT_EXEC_MODE" ]] && ! has_arg --exec-mode; then FLAGS+=(--exec-mode "$AGENT_EXEC_MODE"); fi
    if [[ -n "$AGENT_MAX_STEPS" ]] && ! has_arg --max-steps; then FLAGS+=(--max-steps "$AGENT_MAX_STEPS"); fi
    if [[ -n "$AGENT_MAX_HANDOFFS" ]] && ! has_arg --max-handoffs; then FLAGS+=(--max-handoffs "$AGENT_MAX_HANDOFFS"); fi
    if [[ -n "$MODEL" ]] && ! has_arg --model; then FLAGS+=(--model "$MODEL"); fi
    if [[ -n "$PRESET" ]] && ! has_arg --preset; then FLAGS+=(--preset "$PRESET"); fi
    FULL_CMD=("$BIN" agent "${FLAGS[@]}" "${ARGS[@]}")
    ;;

  probe)
    FLAGS=()
    if ! has_arg --url && ! has_arg --port; then
      FLAGS+=(--url "http://$ADDR")
    fi
    has_arg --ctx        || FLAGS+=(--ctx "$CTX")
    has_arg --reps       || FLAGS+=(--reps "$PROBE_REPS")
    has_arg --fill       || FLAGS+=(--fill "$PROBE_FILL")
    has_arg --max-tokens || FLAGS+=(--max-tokens "$PROBE_MAX_TOKENS")
    has_arg --mode       || FLAGS+=(--mode "$PROBE_MODE")
    if [[ "$PROBE_BUDGET_PROBE" -eq 1 ]] && ! has_arg --budget-probe; then
      FLAGS+=(--budget-probe)
    fi
    if [[ -n "$MODEL" ]] && ! has_arg --model; then
      FLAGS+=(--model "$MODEL")
    fi
    FULL_CMD=("$PROBE_BIN" "${FLAGS[@]}" "${ARGS[@]}")
    ;;

  info)
    FLAGS=(--model "$MODEL")
    if [[ -n "$PRESET" ]]; then FLAGS+=(--preset "$PRESET"); fi
    FULL_CMD=("$BIN" info "${FLAGS[@]}" "${ARGS[@]}")
    ;;

  calibrate)
    add_calibrate_common_flags CAL_FLAGS
    [[ -n "$PRESET" ]] && CAL_FLAGS+=(--preset "$PRESET")

    has_arg --samples       || CAL_ARGS+=(--samples "$CAL_SAMPLES")
    has_arg --minutes       || CAL_ARGS+=(--minutes "$CAL_MINUTES")
    has_arg --pp            || CAL_ARGS+=(--pp "$CAL_PP")
    has_arg --tg            || CAL_ARGS+=(--tg "$CAL_TG")
    has_arg --reps          || CAL_ARGS+=(--reps "$CAL_REPS")
    has_arg --chunk-values  || CAL_ARGS+=(--chunk-values "$CAL_CHUNK_VALUES")
    has_arg --seed          || CAL_ARGS+=(--seed "$CAL_SEED")
    has_arg --timeout       || CAL_ARGS+=(--timeout "$CAL_TIMEOUT")
    if [[ "$CAL_WARMUP" -gt 0 ]] && ! has_arg --warmup; then CAL_ARGS+=(--warmup "$CAL_WARMUP"); fi
    if [[ -n "$CAL_TASK" ]] && ! has_arg --task; then CAL_ARGS+=(--task "$CAL_TASK"); fi
    CAL_OUT_EFF="${OUT_DIR:-${CAL_OUT:-$ROOT/bench/gtx1650/runs/calibration-$(date +%Y%m%d-%H%M%S)}}"
    if ! has_arg --out; then
      CAL_ARGS+=(--out "$CAL_OUT_EFF")
      mkdir_on_exec+=("$(dirname -- "$CAL_OUT_EFF")")
    fi
    if [[ "$CAL_DRY_RUN" -eq 1 ]] && ! has_arg --dry-run; then CAL_ARGS+=(--dry-run); fi
    FULL_CMD=("$BIN" calibrate "${CAL_FLAGS[@]}" "${CAL_ARGS[@]}" "${ARGS[@]}")
    ;;

  calibrate-spec)
    add_calibrate_common_flags CAL_FLAGS

    has_arg --tasks      || CAL_ARGS+=(--tasks "$CAL_SPEC_TASKS")
    has_arg --spec-types || CAL_ARGS+=(--spec-types "$CAL_SPEC_TYPES")
    has_arg --draft-max  || CAL_ARGS+=(--draft-max "$CAL_SPEC_DRAFT_MAX")
    has_arg --ngram-n    || CAL_ARGS+=(--ngram-n "$CAL_SPEC_NGRAM_N")
    has_arg --mtp        || CAL_ARGS+=(--mtp "$CAL_SPEC_MTP")
    has_arg --pp         || CAL_ARGS+=(--pp "$CAL_SPEC_PP")
    has_arg --tg         || CAL_ARGS+=(--tg "$CAL_SPEC_TG")
    has_arg --reps       || CAL_ARGS+=(--reps "$CAL_SPEC_REPS")
    has_arg --samples    || CAL_ARGS+=(--samples "$CAL_SPEC_SAMPLES")
    has_arg --seed       || CAL_ARGS+=(--seed "$CAL_SEED")
    CAL_OUT_EFF="${OUT_DIR:-${CAL_OUT:-$ROOT/bench/gtx1650/runs/calibration-spec-$(date +%Y%m%d-%H%M%S)}}"
    if ! has_arg --out; then
      CAL_ARGS+=(--out "$CAL_OUT_EFF")
      mkdir_on_exec+=("$(dirname -- "$CAL_OUT_EFF")")
    fi
    if [[ "$CAL_DRY_RUN" -eq 1 ]] && ! has_arg --dry-run; then CAL_ARGS+=(--dry-run); fi
    FULL_CMD=("$BIN" calibrate spec "${CAL_FLAGS[@]}" "${CAL_ARGS[@]}" "${ARGS[@]}")
    ;;

  sweep)
    SWEEP_EXTRA_OPTS=()
    SWEEP_SIZES=()
    i=0
    while (( i < ${#ARGS[@]} )); do
      a="${ARGS[$i]}"
      case "$a" in
        --mode|--port|--reps|--fill|--max-tokens|--threads|--chunk|--cache-ram)
          SWEEP_EXTRA_OPTS+=("$a")
          if (( i + 1 < ${#ARGS[@]} )); then
            i=$((i + 1))
            SWEEP_EXTRA_OPTS+=("${ARGS[$i]}")
          fi
          ;;
        --mode=*|--port=*|--reps=*|--fill=*|--max-tokens=*|--threads=*|--chunk=*|--cache-ram=*|--quality|--budget-probe|--allow-wrong-answer)
          SWEEP_EXTRA_OPTS+=("$a")
          ;;
        *)
          if is_uint "$a" && (( a >= 4096 )); then
            SWEEP_SIZES+=("$a")
          else
            SWEEP_EXTRA_OPTS+=("$a")
          fi
          ;;
      esac
      i=$((i + 1))
    done
    if (( ${#SWEEP_SIZES[@]} == 0 )); then
      SWEEP_SIZES=(8192 16384 24576 32768)
    fi

    SWEEP_MODE_EFF="$SWEEP_MODE"
    if [[ "$LONG_CTX" -eq 1 && "$SWEEP_MODE_EFF" == "auto" ]]; then
      SWEEP_MODE_EFF="long-ctx"
    fi
    if [[ "$PORT_EXPLICIT" -eq 1 ]]; then
      SWEEP_PORT_EFF="$PORT"
    else
      SWEEP_PORT_EFF="$SWEEP_PORT"
    fi
    SWEEP_OUT_EFF="${OUT_DIR:-${SWEEP_OUT:-$ROOT/bench/gtx1650/runs/agent-ctx-sweep-$(date +%Y%m%d-%H%M%S)}}"
    if [[ "$CACHE_RAM_EXPLICIT" -eq 1 ]]; then
      SWEEP_CACHE_RAM="${CACHE_RAM:-0}"
    else
      SWEEP_CACHE_RAM="0"
    fi
    if [[ "$KV_BCACHE_EXPLICIT" -eq 1 ]]; then
      SWEEP_KV_BCACHE="${KV_BLOCK_CACHE_MIB:-64}"
    else
      SWEEP_KV_BCACHE="64"
    fi

    SWEEP_FLAGS=()
    arr_has_arg SWEEP_EXTRA_OPTS --mode       || SWEEP_FLAGS+=(--mode "$SWEEP_MODE_EFF")
    arr_has_arg SWEEP_EXTRA_OPTS --port       || SWEEP_FLAGS+=(--port "$SWEEP_PORT_EFF")
    arr_has_arg SWEEP_EXTRA_OPTS --reps       || SWEEP_FLAGS+=(--reps "$SWEEP_REPS")
    arr_has_arg SWEEP_EXTRA_OPTS --fill       || SWEEP_FLAGS+=(--fill "$SWEEP_FILL")
    arr_has_arg SWEEP_EXTRA_OPTS --max-tokens || SWEEP_FLAGS+=(--max-tokens "$SWEEP_MAX_TOKENS")
    arr_has_arg SWEEP_EXTRA_OPTS --threads    || SWEEP_FLAGS+=(--threads "${THREADS/auto/4}")
    arr_has_arg SWEEP_EXTRA_OPTS --chunk      || SWEEP_FLAGS+=(--chunk "${CHUNK/auto/512}")
    arr_has_arg SWEEP_EXTRA_OPTS --cache-ram  || SWEEP_FLAGS+=(--cache-ram "$SWEEP_CACHE_RAM")
    if [[ "$SWEEP_BUDGET_PROBE" -eq 1 ]] && ! arr_has_arg SWEEP_EXTRA_OPTS --budget-probe; then
      SWEEP_FLAGS+=(--budget-probe)
    fi
    if [[ ( "$PROFILE_QUALITY" -eq 1 || "$PROFILE_CODING_QUALITY" -eq 1 ) ]] && ! arr_has_arg SWEEP_EXTRA_OPTS --quality; then
      SWEEP_FLAGS+=(--quality)
    fi

    export BIN PROBE="$PROBE_BIN" DEVICE PIN_MODE PLE_CACHE_MIB
    export MARGIN="$VRAM_MARGIN"
    export KV_BLOCK_CACHE_MIB="$SWEEP_KV_BCACHE"
    export REQUANT="${REQUANT:-off}"
    EXPORTED_ENV+=(
      "BIN=$BIN"
      "PROBE=$PROBE_BIN"
      "DEVICE=$DEVICE"
      "MARGIN=$VRAM_MARGIN"
      "PIN_MODE=$PIN_MODE"
      "PLE_CACHE_MIB=$PLE_CACHE_MIB"
      "KV_BLOCK_CACHE_MIB=$SWEEP_KV_BCACHE"
      "REQUANT=$REQUANT"
    )
    if [[ -n "$PLE" ]]; then
      export PLE
      EXPORTED_ENV+=("PLE=$PLE")
    fi
    if [[ "$KV_EXPLICIT" -eq 1 && -n "$KV" ]]; then
      export KV
      EXPORTED_ENV+=("KV=$KV")
    fi

    mkdir_on_exec+=("$(dirname -- "$SWEEP_OUT_EFF")")
    FULL_CMD=("$SWEEP_SCRIPT" "${SWEEP_FLAGS[@]}" "${SWEEP_EXTRA_OPTS[@]}" "$MODEL" "$SWEEP_OUT_EFF" "${SWEEP_SIZES[@]}")
    ;;

  tune|check)
    TUNE_ARGS=("${ARGS[@]}")
    if (( ${#TUNE_ARGS[@]} == 0 )); then
      TUNE_ARGS=(--check)
    fi
    FULL_CMD=("$TUNE_SCRIPT" "${TUNE_ARGS[@]}")
    ;;

  build)
    export CARGO_PROFILE_DEV_DEBUG=0
    export CARGO_PROFILE_TEST_DEBUG=0
    EXPORTED_ENV+=("CARGO_PROFILE_DEV_DEBUG=0" "CARGO_PROFILE_TEST_DEBUG=0")
    FULL_CMD=(cargo build)
    [[ "$BUILD_OFFLINE" -eq 1 ]] && FULL_CMD+=(--offline)
    FULL_CMD+=(--locked --release --bin rustingstrata --example agent_probe)
    if (( ${#ARGS[@]} > 0 )); then
      FULL_CMD+=("${ARGS[@]}")
    fi
    ;;

  *)
    FLAGS=(--model "$MODEL" --gpu)
    add_common_flags FLAGS
    [[ "$JINJA" -eq 1 ]] && FLAGS+=(--jinja)
    if [[ "$MODE" == "serve" ]]; then
      FLAGS+=(--addr "$ADDR")
      [[ "$NO_WEBUI" -eq 1 ]] && FLAGS+=(--no-webui)
      [[ "$OPEN" -eq 1 ]] && FLAGS+=(--open)
      [[ -n "$ALIAS" ]] && ! has_arg --alias && FLAGS+=(--alias "$ALIAS")
      [[ -n "$MAX_TOKENS" ]] && ! has_arg --max-tokens && FLAGS+=(--max-tokens "$MAX_TOKENS")
      [[ -n "$MIN_OUTPUT_TOKENS" ]] && ! has_arg --min-output-tokens && FLAGS+=(--min-output-tokens "$MIN_OUTPUT_TOKENS")
      [[ -n "$PARALLEL" ]] && ! has_arg --parallel && FLAGS+=(--parallel "$PARALLEL")
      [[ -n "$REASONING_EFFORT" ]] && ! has_arg --reasoning-effort && FLAGS+=(--reasoning-effort "$REASONING_EFFORT")
      [[ -n "$PRESERVE_THINKING" ]] && ! has_arg --preserve-thinking && FLAGS+=("--preserve-thinking=$PRESERVE_THINKING")
      [[ -n "$THINKING_BUDGET" ]] && ! has_arg --thinking-budget && FLAGS+=(--thinking-budget "$THINKING_BUDGET")
      [[ -n "$USAGE_LOG" ]] && ! has_arg --usage-log && FLAGS+=(--usage-log "$USAGE_LOG")
      [[ -n "$SLOT_SAVE_PATH" ]] && ! has_arg --slot-save-path && FLAGS+=(--slot-save-path "$SLOT_SAVE_PATH")
      [[ -n "$AUTO_UNLOAD" ]] && ! has_arg --auto-unload && FLAGS+=(--auto-unload "$AUTO_UNLOAD")
    fi
    if [[ "$MODE" == "bench" ]]; then
      has_arg --pp   || FLAGS+=(--pp "$BENCH_PP")
      has_arg --tg   || FLAGS+=(--tg "$BENCH_TG")
      has_arg --reps || FLAGS+=(--reps "$BENCH_REPS")
      [[ -n "$BENCH_JSON" ]] && ! has_arg --json-out && FLAGS+=(--json-out "$BENCH_JSON")
      [[ -n "$BENCH_PROMPT_FILE" ]] && ! has_arg --prompt-file && FLAGS+=(--prompt-file "$BENCH_PROMPT_FILE")
    fi
    [[ -n "$OUT_DIR" ]] && ! has_arg --out && ARGS+=(--out "$OUT_DIR")
    FULL_CMD=("$BIN" "$MODE" "${FLAGS[@]}" "${ARGS[@]}")
    ;;
esac

# =============================================================================
# 7. Resumo, dry-run (sem efeitos colaterais) e execução
# =============================================================================

say ""
say "Modo    : $MODE"
if (( ${#ACTIVE_PROFILES[@]} > 0 )); then
  say "Perfis  : $(join_space "${ACTIVE_PROFILES[@]}")"
fi

case "$MODE" in
  agent)
    say "Servidor: http://$ADDR"
    say "Agente  : ctx=$CTX max-tokens=${MAX_TOKENS:-4608} effort=${AGENT_EFFORT:-$( [[ "${EFF_SAMPLING:-qwen}" == "control" ]] && echo off || echo high )} sampling=${EFF_SAMPLING:-qwen}"
    ;;
  probe)
    say "Servidor: http://$ADDR"
    say "Probe   : ctx=$CTX reps=$PROBE_REPS fill=${PROBE_FILL}% max-tokens=$PROBE_MAX_TOKENS mode=$PROBE_MODE budget=$PROBE_BUDGET_PROBE"
    ;;
  sweep)
    say "Saída   : $SWEEP_OUT_EFF"
    say "Janelas : $(join_space "${SWEEP_SIZES[@]}") (modo=${SWEEP_MODE_EFF}, porta=${SWEEP_PORT_EFF}, reps=${SWEEP_REPS}, fill=${SWEEP_FILL}%)"
    say "Qualidade: requant=${REQUANT:-off} quality=$(( PROFILE_QUALITY || PROFILE_CODING_QUALITY ))"
    ;;
  tune|check)
    say "Ação    : $(join_space "${TUNE_ARGS[@]}")"
    ;;
  build)
    say "Offline : $BUILD_OFFLINE (clean_debug=$BUILD_CLEAN_DEBUG)"
    ;;
  *)
    case "$MODE" in
      serve)
        say "Endereço: $ADDR"
        if [[ "$AGENT_SERVE" -eq 1 ]]; then
          say "Agente  : alias=${ALIAS:-qwen4-devops-ptbr} max-tokens=${MAX_TOKENS:-} min-output-tokens=${MIN_OUTPUT_TOKENS:-} thinking-budget=${THINKING_BUDGET:-} parallel=${PARALLEL:-} cache-ram=${CACHE_RAM:-} effort=${REASONING_EFFORT:-} preserve_thinking=${PRESERVE_THINKING:-}"
        fi
        ;;
      calibrate|calibrate-spec)
        say "Saída   : ${CAL_OUT_EFF:-$ROOT/bench/gtx1650/runs/calibration-...}"
        ;;
    esac
    say "Contexto: ctx=$CTX kv=$KV chunk=$CHUNK mtp=$MTP short=$SHORT threads=$THREADS"
    say "VRAM    : margem=$VRAM_MARGIN MiB ple-cache=$PLE_CACHE_MIB MiB kv-stream=$KV_STREAM kv-resident=${KV_RESIDENT_MIB:-0} MiB"
    say "CPU/GPU : backend=$BACKEND device=$DEVICE pin=$PIN_MODE prefill-cpu=$PREFILL_CPU"
    say "Qualidade: requant=${REQUANT:-off} spec=${SPEC_TYPE:-none}"
    if [[ "$LONG_CTX" -eq 1 && "$ENV_KV_HOST_SET" -eq 1 ]]; then say "Long-ctx: STRATA_KV_HOST=${STRATA_KV_HOST:-?}"; fi
    ;;
esac

if [[ "$DRY_RUN" -eq 1 ]]; then
  say ""
  if (( ${#EXPORTED_ENV[@]} > 0 )); then
    printf 'ambiente:'
    for kv in "${EXPORTED_ENV[@]}"; do printf ' %q' "$kv"; done
    printf '\n'
  fi
  printf 'comando:'
  for a in "${PRIO_PREFIX[@]}" "${FULL_CMD[@]}"; do printf ' %q' "$a"; done
  printf '\n'
  exit 0
fi

for d in "${mkdir_on_exec[@]}"; do
  mkdir -p -- "$d"
done

if [[ "$MODE" == "calibrate" ]]; then
  say ""
  warn "a calibração é demorada (limite padrão: ${CAL_MINUTES} min; use --minutes para ajustar) e grava em $CACHE_DIR"
elif [[ "$MODE" == "calibrate-spec" ]]; then
  say ""
  warn "o 'calibrate spec' testa combinações de especulação ($CAL_SPEC_TYPES) e grava em $CACHE_DIR"
fi

if [[ "$MODE" == "build" ]]; then
  cd -- "$ROOT"
  if [[ "$BUILD_CLEAN_DEBUG" -eq 1 && -d "$ROOT/target/debug" ]]; then
    info "Limpando $ROOT/target/debug antes do build para poupar espaço no NVMe..."
    rm -rf -- "$ROOT/target/debug"
  fi
fi

if [[ -n "$LOG_FILE" ]]; then
  mkdir -p -- "$(dirname -- "$LOG_FILE")"
  say "Log     : $LOG_FILE"
  exec "${PRIO_PREFIX[@]}" "${FULL_CMD[@]}" > >(tee -a "$LOG_FILE") 2>&1
else
  exec "${PRIO_PREFIX[@]}" "${FULL_CMD[@]}"
fi
