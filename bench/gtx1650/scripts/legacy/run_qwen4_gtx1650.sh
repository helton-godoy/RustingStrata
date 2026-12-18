#!/usr/bin/env bash
# LEGADO: prefira bench/gtx1650/scripts/run-qwen4-optimized.sh.
set -euo pipefail

LEGACY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$LEGACY_DIR/../../../.." && pwd)"
BIN="${RUSTINGSTRATA_BIN:-$REPO_DIR/target/release/rustingstrata}"

usage() {
  cat <<'EOF'
Uso: run_qwen4_gtx1650.sh [subcomando] [opcoes] [--model <CAMINHO.gguf> | <CAMINHO.gguf>] [args extras...]

Subcomandos suportados: serve (padrao), chat, bench, generate, score

Opcoes deste launcher:
  --long-ctx            Ativa STRATA_KV_HOST=all + --kv f16 --kv-block-cache-mib 64
                        (otimizado para contexto longo com KV QSA em RAM e cache em VRAM)
  --strp-profile <PATH> Passa perfil STRP v1 para posicionamento inicial de especialistas
  -h, --help            Exibe esta ajuda

Preset padrao aplicado (i5-11300H + GTX 1650 4 GiB + 31 GiB RAM):
  --gpu --backend cuda --dense-requant q4_0+head --pin-mode physical-all
  --ple-cache-mib 256 --vram-margin 384 --prefill-cpu --threads 4 --chunk 512
  (modo padrao usa --kv q5; modo --long-ctx usa STRATA_KV_HOST=all --kv f16 --kv-block-cache-mib 64)
EOF
}

if [[ ! -x "$BIN" ]]; then
  echo "Erro: binario release nao encontrado ou sem permissao de execucao: $BIN" >&2
  exit 1
fi

SUBCMD=""
LONG_CTX=0
HAS_MODEL=0
HAS_KV=0
HAS_CHUNK=0
HAS_MARGIN=0
HAS_THREADS=0
HAS_PIN=0
HAS_PLE=0
HAS_REQUANT=0
HAS_KV_CACHE=0
HAS_BACKEND=0
MODEL_POS=""
PASS_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    serve|chat|bench|generate|score)
      if [[ -z "$SUBCMD" ]]; then
        SUBCMD="$1"
      else
        PASS_ARGS+=("$1")
      fi
      shift
      ;;
    --long-ctx)
      LONG_CTX=1
      shift
      ;;
    --model)
      HAS_MODEL=1
      PASS_ARGS+=("$1" "${2:-}")
      shift 2
      ;;
    --model=*)
      HAS_MODEL=1
      PASS_ARGS+=("$1")
      shift
      ;;
    --kv|--kv=*)
      HAS_KV=1
      if [[ "$1" == --kv=* ]]; then
        PASS_ARGS+=("$1")
        shift
      else
        PASS_ARGS+=("$1" "${2:-}")
        shift 2
      fi
      ;;
    --kv-block-cache-mib|--kv-block-cache-mib=*)
      HAS_KV_CACHE=1
      if [[ "$1" == --kv-block-cache-mib=* ]]; then
        PASS_ARGS+=("$1")
        shift
      else
        PASS_ARGS+=("$1" "${2:-}")
        shift 2
      fi
      ;;
    --chunk|--chunk=*)
      HAS_CHUNK=1
      if [[ "$1" == --chunk=* ]]; then
        PASS_ARGS+=("$1")
        shift
      else
        PASS_ARGS+=("$1" "${2:-}")
        shift 2
      fi
      ;;
    --vram-margin|--vram-margin=*)
      HAS_MARGIN=1
      if [[ "$1" == --vram-margin=* ]]; then
        PASS_ARGS+=("$1")
        shift
      else
        PASS_ARGS+=("$1" "${2:-}")
        shift 2
      fi
      ;;
    --threads|--threads=*)
      HAS_THREADS=1
      if [[ "$1" == --threads=* ]]; then
        PASS_ARGS+=("$1")
        shift
      else
        PASS_ARGS+=("$1" "${2:-}")
        shift 2
      fi
      ;;
    --pin-mode|--pin-mode=*)
      HAS_PIN=1
      if [[ "$1" == --pin-mode=* ]]; then
        PASS_ARGS+=("$1")
        shift
      else
        PASS_ARGS+=("$1" "${2:-}")
        shift 2
      fi
      ;;
    --ple-cache-mib|--ple-cache-mib=*)
      HAS_PLE=1
      if [[ "$1" == --ple-cache-mib=* ]]; then
        PASS_ARGS+=("$1")
        shift
      else
        PASS_ARGS+=("$1" "${2:-}")
        shift 2
      fi
      ;;
    --dense-requant|--dense-requant=*)
      HAS_REQUANT=1
      if [[ "$1" == --dense-requant=* ]]; then
        PASS_ARGS+=("$1")
        shift
      else
        PASS_ARGS+=("$1" "${2:-}")
        shift 2
      fi
      ;;
    --strp-profile|--strp-profile=*)
      if [[ "$1" == --strp-profile=* ]]; then
        PASS_ARGS+=("$1")
        shift
      else
        PASS_ARGS+=("$1" "${2:-}")
        shift 2
      fi
      ;;
    --backend|--backend=*)
      HAS_BACKEND=1
      if [[ "$1" == *=* ]]; then
        PASS_ARGS+=("$1")
        shift
      else
        PASS_ARGS+=("$1" "${2:-}")
        shift 2
      fi
      ;;
    --ctx|--ctx=*|--port|--port=*|--host|--host=*)
      if [[ "$1" == *=* ]]; then
        PASS_ARGS+=("$1")
        shift
      else
        PASS_ARGS+=("$1" "${2:-}")
        shift 2
      fi
      ;;
    *)
      if [[ "$HAS_MODEL" -eq 0 && -z "$MODEL_POS" && "$1" != -* && "$1" == *.gguf ]]; then
        MODEL_POS="$1"
      else
        PASS_ARGS+=("$1")
      fi
      shift
      ;;
  esac
done

SUBCMD="${SUBCMD:-serve}"

BASE_FLAGS=(
  --gpu
  --prefill-cpu
)

[[ "$HAS_BACKEND" -eq 0 ]] && BASE_FLAGS+=(--backend cuda)

[[ "$HAS_REQUANT" -eq 0 ]] && BASE_FLAGS+=(--dense-requant q4_0+head)
[[ "$HAS_PIN" -eq 0 ]]     && BASE_FLAGS+=(--pin-mode physical-all)
[[ "$HAS_PLE" -eq 0 ]]     && BASE_FLAGS+=(--ple-cache-mib 256)
[[ "$HAS_MARGIN" -eq 0 ]]  && BASE_FLAGS+=(--vram-margin 384)
[[ "$HAS_THREADS" -eq 0 ]] && BASE_FLAGS+=(--threads 4)
[[ "$HAS_CHUNK" -eq 0 ]]   && BASE_FLAGS+=(--chunk 512)

if [[ "$LONG_CTX" -eq 1 ]]; then
  export STRATA_KV_HOST=all
  [[ "$HAS_KV" -eq 0 ]]       && BASE_FLAGS+=(--kv f16)
  [[ "$HAS_KV_CACHE" -eq 0 ]] && BASE_FLAGS+=(--kv-block-cache-mib 64)
else
  [[ "$HAS_KV" -eq 0 ]]       && BASE_FLAGS+=(--kv q5)
fi

if [[ -n "$MODEL_POS" ]]; then
  BASE_FLAGS+=(--model "$MODEL_POS")
fi

exec "$BIN" "$SUBCMD" "${BASE_FLAGS[@]}" "${PASS_ARGS[@]}"
