#!/usr/bin/env bash
# =============================================================================
# run-qwen4-optimized.sh — launcher do Qwen4-35B-A3B (UD-IQ4_XS) no RustingStrata
# =============================================================================
# Localização: bench/gtx1650/scripts/run-qwen4-optimized.sh
# Alvo: i5-11300H (4C/8T, AVX-512) + GTX 1650 4 GiB + 32 GiB RAM, desktop ativo.
#
# O que este script aplica por padrão (validado no Marco 1–4):
#   --gpu --backend cuda --device 0
#   --pin-mode physical-all      -> +32,1% em pp512 no Marco 2
#   --ple-cache-mib 256          -> +4,5% pf / +2,2% dec vs cache desligado
#   --prefill-cpu                -> especialistas ausentes da VRAM no prefill
#   --vram-margin 384            -> evita OOM com o desktop ativo (256 falhou)
#   --dense-requant q4_0+head    -> menos VRAM; ALTERA a qualidade (ver aviso)
#   --kv q5 --ctx 16384          -> configuração segura para 4 GiB de VRAM
#   --chunk 512 --mtp 0 --short 32 --threads 4
#   STRATA_PREFILL_PROTECT=1, STRATA_DIRECT_ROWS=0
#
# A calibração do modelo (strata-<modelo>.json) é lida automaticamente pelo
# engine. Este script NÃO a sobrescreve por acidente: ele mostra o que foi
# calibrado e avisa quando uma flag explícita (ex.: --chunk 512) a substitui.
# Use --calibrated para deixar chunk/mtp/short/threads virem da calibração.
#
# PONTOS DE AJUSTE: BIN, MODEL, CTX, KV, CHUNK, MTP, SHORT, THREADS,
# VRAM_MARGIN, PLE_CACHE_MIB, REQUANT, PREFILL_CPU, PIN_MODE, BACKEND, DEVICE,
# LONG_CTX, KV_BLOCK_CACHE_MIB, SPEC_TYPE, RAM_MARGIN, CACHE_RAM,
# STRP_PROFILE, PRESET, AVX512, NO_UPDATE_CHECK, USE_NICE, LOG_FILE.
# Todos podem ser definidos por variável de ambiente ou pelas opções abaixo.
#
# Exemplos:
#   bench/gtx1650/scripts/run-qwen4-optimized.sh                         # serve em 127.0.0.1:8080
#   bench/gtx1650/scripts/run-qwen4-optimized.sh --long-ctx              # KV em RAM + cache de blocos
#   bench/gtx1650/scripts/run-qwen4-optimized.sh --calibrated            # usa chunk/mtp/short/threads calibrados
#   bench/gtx1650/scripts/run-qwen4-optimized.sh --quality               # sem requant, KV q8
#   bench/gtx1650/scripts/run-qwen4-optimized.sh bench --pp 512,2048 --tg 64
#   bench/gtx1650/scripts/run-qwen4-optimized.sh calibrate --minutes 30
#   bench/gtx1650/scripts/run-qwen4-optimized.sh --dry-run               # mostra o comando sem executar
#
# Requisitos: bash 4+, binário release do RustingStrata, modelo GGUF real.
# =============================================================================

set -Eeuo pipefail
IFS=$'\n\t'

VERSION="1.0 (2026-12-18)"

# =============================================================================
# 1. Caminhos e configuração principal (AJUSTE AQUI se necessário)
# =============================================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Dentro do repositório (bench/gtx1650/scripts), a raiz fica três níveis acima.
if [[ -z "${ROOT:-}" ]]; then
  if [[ -f "$SCRIPT_DIR/../../../Cargo.toml" && -d "$SCRIPT_DIR/../../../src" ]]; then
    ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
  else
    ROOT="$SCRIPT_DIR"
  fi
fi

# Binário: o release do checkout atual. Recompile com:
#   (cd "$ROOT" && cargo build --release)
BIN="${BIN:-$ROOT/target/release/rustingstrata}"
# Compatibilidade com o layout antigo (inference_engine/RustingStrata).
if [[ ! -x "$BIN" && -x "$ROOT/RustingStrata/target/release/rustingstrata" ]]; then
  BIN="$ROOT/RustingStrata/target/release/rustingstrata"
fi

# Modelo real (Qwen4-35B-A3B UD-IQ4_XS, dois shards). Informe com --model
# ou pela variável MODEL; não há caminho padrão para manter o script portátil.
MODEL="${MODEL:-}"

# Modo: serve (padrão), agent, chat, bench, generate, score, calibrate ou info.
MODE="${MODE:-serve}"

# Rede do serve.
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
ADDR="${ADDR:-}"

# Contexto e KV. 16384 é o valor validado em pesos reais; o preset antigo
# sugeria 65536, mas com 32 GiB de RAM e KV f16 na RAM isso é arriscado.
CTX="${CTX:-16384}"
KV="${KV:-}"                       # vazio: q5 no modo normal, f16 no --long-ctx
CHUNK="${CHUNK:-512}"              # "auto" = usa a calibração
MTP="${MTP:-0}"                    # "auto" = usa a calibração
SHORT="${SHORT:-32}"               # "auto" = usa a calibração
THREADS="${THREADS:-4}"            # "auto" = usa a calibração/cpu física

# VRAM / memória.
VRAM_MARGIN="${VRAM_MARGIN:-384}"
PLE_CACHE_MIB="${PLE_CACHE_MIB:-256}"
KV_BLOCK_CACHE_MIB="${KV_BLOCK_CACHE_MIB:-}"  # vazio: 64 no --long-ctx, 0 no normal
RAM_MARGIN="${RAM_MARGIN:-512}"
CACHE_RAM="${CACHE_RAM:-}"         # vazio: default do engine (4096 MiB)
MAX_RAM="${MAX_RAM:-}"

# Qualidade x velocidade. "off" desativa a requantização.
REQUANT="${REQUANT:-q4_0+head}"

# CPU/GPU.
PREFILL_CPU="${PREFILL_CPU:-1}"
PIN_MODE="${PIN_MODE:-physical-all}"
BACKEND="${BACKEND:-cuda}"
DEVICE="${DEVICE:-0}"
AVX512="${AVX512:-0}"              # 1 ativa kernels AVX-512 dos especialistas CPU

# Extras.
SPEC_TYPE="${SPEC_TYPE:-none}"
STRP_PROFILE="${STRP_PROFILE:-}"
PRESET="${PRESET:-}"
PROMPT_CACHE="${PROMPT_CACHE:-}"
ALIAS="${ALIAS:-}"
MAX_TOKENS="${MAX_TOKENS:-}"
MIN_OUTPUT_TOKENS="${MIN_OUTPUT_TOKENS:-}"
PARALLEL="${PARALLEL:-}"
REASONING_EFFORT="${REASONING_EFFORT:-}"
AGENT_SERVE="${AGENT_SERVE:-0}"
HEAD_HOST="${HEAD_HOST:-0}"
JINJA="${JINJA:-0}"
NO_WEBUI="${NO_WEBUI:-0}"
OPEN="${OPEN:-0}"
USAGE_LOG="${USAGE_LOG:-}"
LONG_CTX="${LONG_CTX:-0}"
NO_UPDATE_CHECK="${NO_UPDATE_CHECK:-1}"
USE_NICE="${USE_NICE:-1}"
LOG_FILE="${LOG_FILE:-}"
MIN_FREE_RAM_MB="${MIN_FREE_RAM_MB:-2048}"

# Bench (só MODE=bench).
BENCH_PP="${BENCH_PP:-512,2048}"
BENCH_TG="${BENCH_TG:-64}"
BENCH_REPS="${BENCH_REPS:-3}"
BENCH_JSON="${BENCH_JSON:-}"
BENCH_PROMPT_FILE="${BENCH_PROMPT_FILE:-}"

# Calibração (só MODE=calibrate).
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

# Argumentos extras repassados ao engine (ambiente). Entram antes da CLI.
EXTRA_ARGS="${EXTRA_ARGS:-}"

# =============================================================================
# 2. Funções de apoio
# =============================================================================

say()  { printf '%s\n' "$*"; }
info() { printf '  %s\n' "$*"; }
warn() { printf 'aviso: %s\n' "$*" >&2; }
die()  { printf 'erro: %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<'EOF'
Uso:
  bench/gtx1650/scripts/run-qwen4-optimized.sh [MODO] [OPÇÕES] [ARGS DO ENGINE...]

Modos:
  serve       (padrão) servidor OpenAI-compatible em 127.0.0.1:8080
  agent       cliente autônomo nativo Rust conectado ao servidor local
  chat        chat interativo no terminal
  bench       benchmark de prefill/decode
  generate    geração de texto
  score       teacher-forcing de token ids (JSON em --input ou stdin)
  calibrate   mede chunk/mtp/short/threads e grava a calibração do modelo
  info        mostra a configuração e o histograma de tensores do GGUF

Opções deste launcher:
  --long-ctx              KV em RAM (STRATA_KV_HOST=all), --kv f16 e
                          --kv-block-cache-mib 64; mantenha CTX=16384 ou
                          aumente com cautela (KV f16 ~80 KiB/token).
  --agent-serve           Ativa perfil de agente no serve (--max-tokens 3072,
                          --min-output-tokens 3072, --parallel 1,
                          --alias qwen4-devops-ptbr, --cache-ram 2048).
  --calibrated            CHUNK/MTP/SHORT/THREADS=auto (usa a calibração).
  --quality               REQUANT=off e KV=q8 (qualidade máxima; mais VRAM).
  --fast                  REQUANT=q4_0+head, MTP=1, CHUNK=512.
  --no-requant            desativa --dense-requant.
  --requant[=SPEC]        liga a requantização (padrão: q4_0+head).
  --model CAMINHO         outro GGUF (ou alias no modo agent).
  --ctx N                 contexto (padrão 16384).
  --kv TIPO               f16, q8, q5, q4, q2 (padrão q5; f16 no --long-ctx).
  --chunk N|dynamic|auto  chunk de prefill (padrão 512; auto = calibração).
  --mtp [N]               drafts MTP (padrão 0; auto = calibração).
  --short N|auto          limiar de prompt curto (padrão 32; auto = calibração).
  --threads N|auto        threads de especialistas (padrão 4; auto = calibração).
  --vram-margin N         VRAM livre por GPU (padrão 384).
  --ple-cache-mib N       cache PLE (padrão 256; 0 desliga).
  --cache-ram N           cache de prompt em RAM em MiB (padrão 2048 em --agent-serve).
  --max-tokens N          limite de tokens gerados por resposta.
  --min-output-tokens N   reserva mínima garantida de saída no serve.
  --parallel N            slots simultâneos no serve.
  --reasoning-effort LVL  nível de raciocínio no serve (ex.: off, low, high).
  --pin-mode MODO         physical-all (padrão), dedicated-host, pcores, off.
  --backend cuda|vulkan|hip|auto
  --device N              GPU (padrão 0).
  --host HOST             endereço do serve (padrão 127.0.0.1).
  --port N                porta do serve (padrão 8080).
  --addr HOST:PORT        endereço completo do serve.
  --log ARQUIVO           também grava a saída do engine em ARQUIVO.
  --dry-run               mostra a configuração e o comando, sem executar.
  --version               mostra a versão deste script e do binário.
  -h, --help              esta ajuda.

Variáveis principais (ambiente ou opções):
  BIN MODEL CTX KV CHUNK MTP SHORT THREADS VRAM_MARGIN PLE_CACHE_MIB
  REQUANT PREFILL_CPU PIN_MODE BACKEND DEVICE LONG_CTX KV_BLOCK_CACHE_MIB
  SPEC_TYPE RAM_MARGIN CACHE_RAM MAX_TOKENS MIN_OUTPUT_TOKENS PARALLEL REASONING_EFFORT
  AGENT_SERVE STRP_PROFILE PRESET ALIAS AVX512 NO_UPDATE_CHECK USE_NICE LOG_FILE EXTRA_ARGS
  Calibrate: CAL_SAMPLES CAL_MINUTES CAL_PP CAL_TG CAL_CHUNK_VALUES CAL_REPS
             CAL_WARMUP CAL_SEED CAL_TIMEOUT CAL_TASK CAL_OUT CAL_DRY_RUN
  EXTRA_ARGS: argumentos extras repassados ao engine (separados por espaço).

Exemplos:
  bench/gtx1650/scripts/run-qwen4-optimized.sh
  bench/gtx1650/scripts/run-qwen4-optimized.sh --long-ctx --ctx 16384
  bench/gtx1650/scripts/run-qwen4-optimized.sh --calibrated
  bench/gtx1650/scripts/run-qwen4-optimized.sh --quality --ctx 8192
  bench/gtx1650/scripts/run-qwen4-optimized.sh bench --pp 512,2048 --tg 64 --reps 3
  bench/gtx1650/scripts/run-qwen4-optimized.sh calibrate --minutes 30
  CHUNK=dynamic bench/gtx1650/scripts/run-qwen4-optimized.sh --dry-run

Notas:
  * --dense-requant q4_0+head economiza VRAM e pode acelerar, mas ALTERA a
    qualidade. Na validação real, a PPL subiu +1,88% (5,4280 -> 5,5298) em
    4 chunks/1020 tokens. Use --quality ou REQUANT=off para fidelidade.
  * A calibração atual deste modelo recomenda chunk=2048, mtp=0, short=32.
    O padrão do script é chunk=512 (launcher de produção do Marco 4). Se
    quiser a calibração, use --calibrated ou CHUNK=auto.
  * --long-ctx move o KV para a RAM. Com 32 GiB, 16k é seguro; 32k (~2,6 GiB)
    e 64k (~5,2 GiB) exigem monitorar a RAM e o swap.
  * O modelo tem ~31,7 GB. A primeira execução é fria (page cache) e o perfil
    de especialistas é aprendido; as execuções seguintes tendem a ser melhores.
  * O script tenta elevar ulimit -l e usa nice/ionice quando permitido. Não
    altera sysctl, driver NVIDIA nem requer root.
EOF
}

has_arg() {
  local needle="$1" a
  for a in "${ARGS[@]}"; do
    [[ "$a" == "$needle" || "$a" == "$needle="* ]] && return 0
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

# Extrai um campo numérico simples do JSON de calibração (sem jq).
cal_num() {
  local file="$1" key="$2"
  sed -n "s/.*\"$key\": *\([0-9][0-9]*\).*/\1/p" "$file" 2>/dev/null | head -n1
}

cal_str() {
  local file="$1" key="$2"
  sed -n "s/.*\"$key\": *\"\([^\"]*\)\".*/\1/p" "$file" 2>/dev/null | head -n1
}

# =============================================================================
# 3. Parser da linha de comando
# =============================================================================

ARGS=()
FLAGS=()
CAL_FLAGS=()
CAL_ARGS=()
PRIO_PREFIX=()
MODEL_SET=0
MODE_SET=0
DRY_RUN=0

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
      LONG_CTX=1
      shift
      ;;
    --agent-serve)
      AGENT_SERVE=1
      shift
      ;;
    --calibrated)
      CHUNK="auto"; MTP="auto"; SHORT="auto"; THREADS="auto"
      shift
      ;;
    --quality)
      REQUANT="off"
      if [[ -z "$KV" ]]; then KV="q8"; fi
      shift
      ;;
    --fast)
      REQUANT="q4_0+head"; MTP="1"; CHUNK="512"
      shift
      ;;
    --no-requant)
      REQUANT="off"
      shift
      ;;
    --requant)
      if [[ $# -ge 2 && "$2" != -* ]]; then
        REQUANT="$2"; shift 2
      else
        REQUANT="q4_0+head"; shift
      fi
      ;;
    --requant=*)
      REQUANT="${1#*=}"
      shift
      ;;
    --model)
      [[ $# -ge 2 ]] || die "--model exige um caminho"
      MODEL="$2"; MODEL_SET=1
      shift 2
      ;;
    --model=*)
      MODEL="${1#*=}"; MODEL_SET=1
      shift
      ;;
    --ctx)
      [[ $# -ge 2 ]] || die "--ctx exige um valor"
      CTX="$2"; shift 2
      ;;
    --ctx=*)
      CTX="${1#*=}"; shift
      ;;
    --kv)
      [[ $# -ge 2 ]] || die "--kv exige um valor"
      KV="$2"; shift 2
      ;;
    --kv=*)
      KV="${1#*=}"; shift
      ;;
    --chunk)
      [[ $# -ge 2 ]] || die "--chunk exige um valor"
      CHUNK="$2"; shift 2
      ;;
    --chunk=*)
      CHUNK="${1#*=}"; shift
      ;;
    --mtp)
      if [[ $# -ge 2 && "$2" != -* ]]; then
        MTP="$2"; shift 2
      else
        MTP="1"; shift
      fi
      ;;
    --mtp=*)
      MTP="${1#*=}"; shift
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
      PLE_CACHE_MIB="$2"; shift 2
      ;;
    --ple-cache-mib=*)
      PLE_CACHE_MIB="${1#*=}"; shift
      ;;
    --kv-block-cache-mib)
      [[ $# -ge 2 ]] || die "--kv-block-cache-mib exige um valor"
      KV_BLOCK_CACHE_MIB="$2"; shift 2
      ;;
    --kv-block-cache-mib=*)
      KV_BLOCK_CACHE_MIB="${1#*=}"; shift
      ;;
    --dense-requant)
      [[ $# -ge 2 ]] || die "--dense-requant exige um valor"
      REQUANT="$2"; shift 2
      ;;
    --dense-requant=*)
      REQUANT="${1#*=}"; shift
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
    --spec-type)
      [[ $# -ge 2 ]] || die "--spec-type exige um valor"
      SPEC_TYPE="$2"; shift 2
      ;;
    --spec-type=*)
      SPEC_TYPE="${1#*=}"; shift
      ;;
    --ram-margin)
      [[ $# -ge 2 ]] || die "--ram-margin exige um valor"
      RAM_MARGIN="$2"; shift 2
      ;;
    --ram-margin=*)
      RAM_MARGIN="${1#*=}"; shift
      ;;
    --cache-ram)
      [[ $# -ge 2 ]] || die "--cache-ram exige um valor"
      CACHE_RAM="$2"; shift 2
      ;;
    --cache-ram=*)
      CACHE_RAM="${1#*=}"; shift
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
      PREFILL_CPU=1; shift
      ;;
    --no-prefill-cpu)
      PREFILL_CPU=0; shift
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
      PORT="$2"; shift 2
      ;;
    --port=*)
      PORT="${1#*=}"; shift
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
    serve|agent|chat|bench|generate|score|calibrate|info)
      if [[ "$MODE_SET" -eq 0 ]]; then
        MODE="$1"; MODE_SET=1
      else
        ARGS+=("$1")
      fi
      shift
      ;;
    *.gguf)
      if [[ "$MODEL_SET" -eq 0 ]]; then
        MODEL="$1"; MODEL_SET=1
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
# 4. Normalização da configuração
# =============================================================================

case "$MODE" in
  serve|agent|chat|bench|generate|score|calibrate|info) ;;
  *) die "modo inválido: $MODE (use serve, agent, chat, bench, generate, score, calibrate ou info)" ;;
esac

if [[ "$AGENT_SERVE" -eq 1 ]]; then
  MAX_TOKENS="${MAX_TOKENS:-3072}"
  MIN_OUTPUT_TOKENS="${MIN_OUTPUT_TOKENS:-3072}"
  PARALLEL="${PARALLEL:-1}"
  ALIAS="${ALIAS:-qwen4-devops-ptbr}"
  CACHE_RAM="${CACHE_RAM:-2048}"
fi

# Contexto longo: KV f16 na RAM + cache de blocos QSA em VRAM.
if [[ "$LONG_CTX" -eq 1 ]]; then
  if [[ -z "$KV" ]]; then KV="f16"; fi
  if [[ -z "$KV_BLOCK_CACHE_MIB" ]]; then KV_BLOCK_CACHE_MIB="64"; fi
  export STRATA_KV_HOST="${STRATA_KV_HOST:-all}"
else
  if [[ -z "$KV" ]]; then KV="q5"; fi
  if [[ -z "$KV_BLOCK_CACHE_MIB" ]]; then KV_BLOCK_CACHE_MIB="0"; fi
fi

ADDR="${ADDR:-$HOST:$PORT}"

case "${REQUANT,,}" in
  off|none|0|"") REQUANT="" ;;
esac

if [[ "$AVX512" -eq 1 ]]; then
  export STRATA_AVX512=1
fi

export STRATA_PREFILL_PROTECT="${STRATA_PREFILL_PROTECT:-1}"
export STRATA_DIRECT_ROWS="${STRATA_DIRECT_ROWS:-0}"
if [[ "$NO_UPDATE_CHECK" -eq 1 ]]; then
  export STRATA_NO_UPDATE_CHECK=1
fi

CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/rusting_strata"

# =============================================================================
# 5. Preflight: binário, modelo, GPU, RAM, calibração, perfil
# =============================================================================

say "== Qwen4-35B-A3B no RustingStrata =="

[[ -x "$BIN" ]] || die "binário não encontrado ou sem execução: $BIN
       compile com: (cd \"$ROOT\" && cargo build --release)"
BIN="$(readlink -f "$BIN" 2>/dev/null || printf '%s' "$BIN")"
BIN_SHA="$(sha256sum "$BIN" 2>/dev/null | cut -c1-12 || echo '?')"
info "Binário : $BIN (sha256 $BIN_SHA…)"

if [[ "$MODE" != "agent" ]]; then
  # Sufixo do backend/dispositivos no nome do arquivo de calibração
  # (CUDA em uma GPU não tem sufixo; espelha calibration_path() do engine).
  CAL_SUFFIX=""
  if [[ "$BACKEND" != "cuda" && "$BACKEND" != "auto" ]]; then
    CAL_SUFFIX="-$BACKEND"
  fi
  if [[ "$DEVICE" == *,* ]]; then
    CAL_SUFFIX+="-dev${DEVICE//,/-}"
  fi

  [[ -n "$MODEL" ]] || die "informe o modelo com --model CAMINHO.gguf ou pela variável MODEL"
  [[ -f "$MODEL" ]] || die "modelo não encontrado: $MODEL"
  MODEL="$(readlink -f "$MODEL" 2>/dev/null || printf '%s' "$MODEL")"
  CALIB_PATH="$CACHE_DIR/strata-$(basename "$MODEL" .gguf)${CAL_SUFFIX}.json"

  MODEL_SIZE="$(stat -c %s "$MODEL" 2>/dev/null || echo 0)"
  MODEL_SIZE_H="$(human_size "$MODEL_SIZE")"

  info "Modelo  : $MODEL ($MODEL_SIZE_H)"

  # Segundo shard, quando o nome segue o padrão -00001-of-00002.
  if [[ "$MODEL" =~ -00001-of-00002\.gguf$ ]]; then
    SHARD2="${MODEL/-00001-of-00002/-00002-of-00002}"
    if [[ -f "$SHARD2" ]]; then
      info "Shard 2 : $SHARD2 ($(human_size "$(stat -c %s "$SHARD2")"))"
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
      else
        warn "nvidia-smi não retornou a GPU $DEVICE0"
      fi
    else
      warn "nvidia-smi não encontrado; não foi possível verificar a GPU CUDA"
    fi
  else
    info "GPU     : backend $BACKEND (verificação CUDA ignorada)"
  fi

  # RAM.
  if [[ -r /proc/meminfo ]]; then
    MEM_TOTAL="$(awk '/^MemTotal:/ {printf "%d", $2/1024}' /proc/meminfo)"
    MEM_AVAIL="$(awk '/^MemAvailable:/ {printf "%d", $2/1024}' /proc/meminfo)"
    info "RAM     : ${MEM_TOTAL} MiB total, ${MEM_AVAIL} MiB disponível"
    if [[ -n "$MEM_AVAIL" && "$MEM_AVAIL" -lt "$MIN_FREE_RAM_MB" ]]; then
      warn "RAM disponível abaixo de ${MIN_FREE_RAM_MB} MiB; o modelo tem ~31,7 GB e pode thrashar"
    fi
  fi

  # Calibração.
  CAL_CHUNK=""; CAL_MTP=""; CAL_SHORT=""; CAL_THREADS=""; CAL_CTX=""; CAL_GPU=""; CAL_BYTES=""
  if [[ -f "$CALIB_PATH" ]]; then
    CAL_CHUNK="$(cal_num "$CALIB_PATH" chunk)"
    CAL_MTP="$(cal_num "$CALIB_PATH" mtp)"
    CAL_SHORT="$(cal_num "$CALIB_PATH" short)"
    CAL_THREADS="$(cal_num "$CALIB_PATH" threads)"
    CAL_CTX="$(cal_num "$CALIB_PATH" ctx)"
    CAL_GPU="$(cal_str "$CALIB_PATH" gpu)"
    CAL_BYTES="$(cal_num "$CALIB_PATH" bytes)"

    info "Calibração: $CALIB_PATH"
    info "  chunk=${CAL_CHUNK:-?} mtp=${CAL_MTP:-?} short=${CAL_SHORT:-?} threads=${CAL_THREADS:-auto} ctx_medido=${CAL_CTX:-?}"

    if [[ -n "$CAL_BYTES" && "$CAL_BYTES" != "$MODEL_SIZE" ]]; then
      warn "a calibração foi medida em outro arquivo ($CAL_BYTES bytes); o engine vai ignorá-la"
    fi
    if [[ -n "$CAL_GPU" && -n "$GPU_NAME" && "$CAL_GPU" != "$GPU_NAME" ]]; then
      warn "a calibração foi medida em '$CAL_GPU' e a GPU atual é '$GPU_NAME'; o engine pode ignorá-la"
    fi

    if [[ "$CHUNK" != "auto" && -n "$CAL_CHUNK" && "$CHUNK" != "$CAL_CHUNK" ]]; then
      warn "CHUNK=$CHUNK explícito sobrepõe o chunk calibrado ($CAL_CHUNK); use CHUNK=auto para aplicar a calibração"
    fi
    if [[ "$MTP" != "auto" && -n "$CAL_MTP" && "$MTP" != "$CAL_MTP" ]]; then
      warn "MTP=$MTP explícito sobrepõe o mtp calibrado ($CAL_MTP); use MTP=auto para aplicar a calibração"
    fi
    if [[ "$SHORT" != "auto" && -n "$CAL_SHORT" && "$SHORT" != "$CAL_SHORT" ]]; then
      warn "SHORT=$SHORT explícito sobrepõe o short calibrado ($CAL_SHORT); use SHORT=auto para aplicar a calibração"
    fi
    if [[ "$THREADS" != "auto" && -n "$CAL_THREADS" && "$THREADS" != "$CAL_THREADS" ]]; then
      warn "THREADS=$THREADS explícito sobrepõe o threads calibrado ($CAL_THREADS); use THREADS=auto para aplicar a calibração"
    fi
  else
    warn "sem calibração em $CALIB_PATH; o engine usará chunk 4096, mtp 0 e short 32"
    warn "rode 'bench/gtx1650/scripts/run-qwen4-optimized.sh calibrate' para medir a máquina"
  fi

  # Perfil de especialistas (informativo).
  PROFILE_COUNT="$(find "$CACHE_DIR" -maxdepth 1 -type f -name 'profile-qwen4exp-*.f32' 2>/dev/null | wc -l | tr -d ' ')"
  if [[ "$PROFILE_COUNT" -gt 0 ]]; then
    info "Perfil  : $PROFILE_COUNT perfil(is) qwen4exp em $CACHE_DIR"
  else
    info "Perfil  : nenhum perfil qwen4exp; a primeira execução será fria"
  fi
fi

# Frescor do binário em relação ao último commit.
if command -v git >/dev/null 2>&1 && git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1; then
  COMMIT_TS="$(git -C "$ROOT" log -1 --format=%ct 2>/dev/null || echo 0)"
  BIN_TS="$(stat -c %Y "$BIN" 2>/dev/null || echo 0)"
  if [[ "$COMMIT_TS" -gt 0 && "$BIN_TS" -gt 0 && "$BIN_TS" -lt "$COMMIT_TS" ]]; then
    COMMIT_DESC="$(git -C "$ROOT" log -1 --format='%h %s' 2>/dev/null || true)"
    warn "o binário é anterior ao último commit ($COMMIT_DESC)"
    warn "recompile com: (cd \"$ROOT\" && cargo build --release)"
  fi
fi

if [[ "$MODE" != "agent" ]]; then
  # ulimit de memória pinada.
  ULIMIT_L="$(ulimit -l 2>/dev/null || echo '?')"
  if [[ "$ULIMIT_L" != "unlimited" ]]; then
    if ulimit -l unlimited 2>/dev/null; then
      info "ulimit -l: ajustado para unlimited"
    else
      warn "ulimit -l=$ULIMIT_L; memória pinada pode falhar (ajuste com 'ulimit -l unlimited' ou /etc/security/limits.conf)"
    fi
  fi

  # Avisos de trade-off.
  if [[ -n "$REQUANT" ]]; then
    warn "REQUANT=$REQUANT ativo: menos VRAM/mais velocidade, mas altera a qualidade (PPL real +1,88% com q4_0+head)"
  fi
  if [[ "$LONG_CTX" -eq 1 ]]; then
    info "Long-ctx: STRATA_KV_HOST=${STRATA_KV_HOST:-?}, KV=$KV, blocos=$KV_BLOCK_CACHE_MIB MiB"
    info "  KV f16 ~80 KiB/token: 16k ~1,3 GiB, 32k ~2,6 GiB, 64k ~5,2 GiB de RAM"
  fi
fi

# Prioridade (nice/ionice) sem root.
if [[ "$USE_NICE" -eq 1 ]]; then
  if nice -n -5 true 2>/dev/null; then
    PRIO_PREFIX+=(nice -n -5)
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
  [[ -n "$KV_BLOCK_CACHE_MIB" && "$KV_BLOCK_CACHE_MIB" != "0" && "$KV_BLOCK_CACHE_MIB" != "auto" ]] && flags+=(--kv-block-cache-mib "$KV_BLOCK_CACHE_MIB")
  [[ -n "$KV" && "$KV" != "auto" ]] && flags+=(--kv "$KV")
  [[ -n "$CTX" && "$CTX" != "auto" ]] && flags+=(--ctx "$CTX")
  [[ -n "$THREADS" && "$THREADS" != "auto" ]] && flags+=(--threads "$THREADS")
  [[ -n "$CHUNK" && "$CHUNK" != "auto" ]] && flags+=(--chunk "$CHUNK")
  [[ -n "$MTP" && "$MTP" != "auto" ]] && flags+=(--mtp "$MTP")
  [[ -n "$SHORT" && "$SHORT" != "auto" ]] && flags+=(--short "$SHORT")
  [[ -n "$SPEC_TYPE" && "$SPEC_TYPE" != "auto" ]] && flags+=(--spec-type "$SPEC_TYPE")
  [[ -n "$RAM_MARGIN" && "$RAM_MARGIN" != "auto" ]] && flags+=(--ram-margin "$RAM_MARGIN")
  [[ -n "$MAX_RAM" && "$MAX_RAM" != "auto" ]] && flags+=(--max-ram "$MAX_RAM")
  [[ -n "$CACHE_RAM" && "$CACHE_RAM" != "auto" ]] && flags+=(--cache-ram "$CACHE_RAM")
  [[ -n "$REQUANT" ]] && flags+=(--dense-requant "$REQUANT")
  [[ "$PREFILL_CPU" -eq 1 ]] && flags+=(--prefill-cpu)
  [[ "$HEAD_HOST" -eq 1 ]] && flags+=(--head-host)
  [[ -n "$STRP_PROFILE" ]] && flags+=(--strp-profile "$STRP_PROFILE")
  [[ -n "$PROMPT_CACHE" ]] && flags+=(--prompt-cache "$PROMPT_CACHE")
  [[ -n "$PRESET" ]] && flags+=(--preset "$PRESET")
  return 0
}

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
      FLAGS+=(--max-tokens "${MAX_TOKENS:-3072}")
    fi
    if [[ -n "$MODEL" ]] && ! has_arg --model; then
      FLAGS+=(--model "$MODEL")
    fi
    ;;
  info)
    FLAGS=(--model "$MODEL")
    if [[ -n "$PRESET" ]]; then FLAGS+=(--preset "$PRESET"); fi
    ;;
  calibrate)
    CAL_FLAGS=(--model "$MODEL")
    [[ "$BACKEND" != "auto" ]] && CAL_FLAGS+=(--backend "$BACKEND")
    [[ "$DEVICE" != "auto" ]] && CAL_FLAGS+=(--device "$DEVICE")
    [[ -n "$CTX" && "$CTX" != "auto" ]] && CAL_FLAGS+=(--ctx "$CTX")
    if [[ -n "$KV" && "$KV" != "auto" ]]; then
      case "${KV,,}" in
        q5) CAL_FLAGS+=(--k q5 --v q5) ;;
        q5-*) CAL_FLAGS+=(--k q5 --v "${KV#*-}") ;;
        *-q5) CAL_FLAGS+=(--k "${KV%-*}" --v q5) ;;
        *) CAL_FLAGS+=(--kv "$KV") ;;
      esac
    fi
    [[ -n "$VRAM_MARGIN" && "$VRAM_MARGIN" != "auto" ]] && CAL_FLAGS+=(--vram-margin "$VRAM_MARGIN")
    [[ -n "$THREADS" && "$THREADS" != "auto" ]] && CAL_FLAGS+=(--threads "$THREADS")
    [[ -n "$RAM_MARGIN" && "$RAM_MARGIN" != "auto" ]] && CAL_FLAGS+=(--ram-margin "$RAM_MARGIN")
    [[ -n "$MAX_RAM" && "$MAX_RAM" != "auto" ]] && CAL_FLAGS+=(--max-ram "$MAX_RAM")
    [[ -n "$CACHE_RAM" && "$CACHE_RAM" != "auto" ]] && CAL_FLAGS+=(--cache-ram "$CACHE_RAM")
    [[ "$PREFILL_CPU" -eq 1 ]] && CAL_FLAGS+=(--prefill-cpu)
    [[ "$PIN_MODE" != "off" && -n "$PIN_MODE" ]] && CAL_FLAGS+=(--pin)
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
    if ! has_arg --out; then
      [[ -n "$CAL_OUT" ]] || CAL_OUT="$ROOT/bench/gtx1650/runs/calibration-$(date +%Y%m%d-%H%M%S)"
      CAL_ARGS+=(--out "$CAL_OUT")
    fi
    if [[ "$CAL_DRY_RUN" -eq 1 ]] && ! has_arg --dry-run; then CAL_ARGS+=(--dry-run); fi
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
      [[ -n "$USAGE_LOG" ]] && FLAGS+=(--usage-log "$USAGE_LOG")
    fi
    if [[ "$MODE" == "bench" ]]; then
      has_arg --pp   || FLAGS+=(--pp "$BENCH_PP")
      has_arg --tg   || FLAGS+=(--tg "$BENCH_TG")
      has_arg --reps || FLAGS+=(--reps "$BENCH_REPS")
      [[ -n "$BENCH_JSON" ]] && ! has_arg --json-out && FLAGS+=(--json-out "$BENCH_JSON")
      [[ -n "$BENCH_PROMPT_FILE" ]] && ! has_arg --prompt-file && FLAGS+=(--prompt-file "$BENCH_PROMPT_FILE")
    fi
    ;;
esac

# =============================================================================
# 7. Resumo, dry-run e execução
# =============================================================================

say ""
say "Modo    : $MODE"
if [[ "$MODE" == "agent" ]]; then
  say "Servidor: http://$ADDR"
  say "Contexto: ctx=$CTX max-tokens=${MAX_TOKENS:-3072}"
else
  case "$MODE" in
    serve)
      say "Endereço: $ADDR"
      if [[ "$AGENT_SERVE" -eq 1 ]]; then
        say "Agente  : alias=${ALIAS:-qwen4-devops-ptbr} max-tokens=${MAX_TOKENS:-} min-output-tokens=${MIN_OUTPUT_TOKENS:-} parallel=${PARALLEL:-} cache-ram=${CACHE_RAM:-}"
      fi
      ;;
    calibrate) say "Saída   : ${CAL_OUT:-$ROOT/bench/gtx1650/runs/calibration-...}" ;;
  esac
  say "Contexto: ctx=$CTX kv=$KV chunk=$CHUNK mtp=$MTP short=$SHORT threads=$THREADS"
  say "VRAM    : margem=$VRAM_MARGIN MiB ple-cache=$PLE_CACHE_MIB MiB blocos=$KV_BLOCK_CACHE_MIB MiB"
  say "CPU/GPU : backend=$BACKEND device=$DEVICE pin=$PIN_MODE prefill-cpu=$PREFILL_CPU"
  say "Qualidade: requant=${REQUANT:-off} spec=${SPEC_TYPE:-none}"
  if [[ "$LONG_CTX" -eq 1 ]]; then say "Long-ctx: STRATA_KV_HOST=${STRATA_KV_HOST:-?}"; fi
fi

# Comando efetivo.
if [[ "$MODE" == "calibrate" ]]; then
  FULL_CMD=("$BIN" calibrate "${CAL_FLAGS[@]}" "${CAL_ARGS[@]}" "${ARGS[@]}")
  [[ -n "$CAL_OUT" ]] && mkdir -p "$(dirname -- "$CAL_OUT")"
else
  FULL_CMD=("$BIN" "$MODE" "${FLAGS[@]}" "${ARGS[@]}")
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  say ""
  printf 'comando:'
  for a in "${PRIO_PREFIX[@]}" "${FULL_CMD[@]}"; do printf ' %q' "$a"; done
  printf '\n'
  exit 0
fi

if [[ "$MODE" == "calibrate" ]]; then
  say ""
  warn "a calibração é demorada (limite padrão: ${CAL_MINUTES} min; use --minutes para ajustar) e grava em $CACHE_DIR"
  if [[ -n "$REQUANT" ]]; then warn "o calibrate não aceita --dense-requant; a medição será sem requant"; fi
fi

if [[ -n "$LOG_FILE" ]]; then
  mkdir -p "$(dirname -- "$LOG_FILE")"
  say "Log     : $LOG_FILE"
  exec "${PRIO_PREFIX[@]}" "${FULL_CMD[@]}" > >(tee -a "$LOG_FILE") 2>&1
else
  exec "${PRIO_PREFIX[@]}" "${FULL_CMD[@]}"
fi