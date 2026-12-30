#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LAUNCHER="$ROOT/tools/run_qwen4.py"
export BIN="${BIN:-$ROOT/target/release/rustingstrata}"
export STRATA_MODELS_DIR="${STRATA_MODELS_DIR:-/media/helton/arquivos/models/rusting_strata}"
# A instância anterior usa 8080.
export PORT="${PORT:-8081}"
# Mantém as sessões e a fila separadas da instância anterior.
export XDG_DATA_HOME="${STRATA_HELTON_DATA_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/rustingstrata-helton}"

profile="${1:-help}"
if (( $# > 0 )); then shift; fi

case "$profile" in
  qwen4)
    model_args=()
    if [[ -z "${MODEL:-}" ]]; then model_args+=(--swift); fi
    exec python3 "$LAUNCHER" serve "${model_args[@]}" --coding-quality --agent-serve --no-prefill-cpu "$@"
    ;;
  swift32|swift256)
    if [[ -z "${MODEL:-}" ]]; then
      MODEL="$ROOT/../.bench_cache/Swift-Qwen4-35B-A3B-IQ2_S-13978aa0/IQ2_S/Swift-Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf"
      export MODEL
    fi
    if [[ "$profile" == swift32 ]]; then
      exec python3 "$LAUNCHER" serve --coding-q5-32k --agent-serve "$@"
    fi
    exec python3 "$LAUNCHER" serve --max-context --coding --agent-serve "$@"
    ;;
  inkling2)
    mode=serve
    if [[ -n "${1:-}" && "$1" != -* ]]; then mode="$1"; shift; fi
    case "$mode" in
      serve|chat|bench|generate) ;;
      *) printf 'Modo Inkling 2 inválido: %s\n' "$mode" >&2; exit 2 ;;
    esac
    if [[ ! -f "${MODEL:-}" ]]; then
      printf 'Informe o GGUF alvo do Inkling 2 em MODEL. O draft DSpark é opcional.\n' >&2
      exit 2
    fi
    args=("$mode" --model "$MODEL" --preset "$ROOT/bench/gtx1650/inkling2-helton.preset")
    if [[ "$mode" == serve ]]; then args+=(--addr "127.0.0.1:$PORT"); fi
    if [[ "${1:-}" == --dry-run ]]; then
      shift
      printf '%q ' "$BIN" "${args[@]}" "$@"; printf '\n'
      exit 0
    fi
    exec "$BIN" "${args[@]}" "$@"
    ;;
  build)
    cd "$ROOT"
    exec cargo build --release --locked --bin rustingstrata --example requant_dspark --example dev_mcp "$@"
    ;;
  help|-h|--help)
    cat <<'HELP'
Uso: tools/helton.sh {build|qwen4|swift32|swift256|inkling2} [opções]
  qwen4                  Swift IQ4_XS, serviço de programação e agente
  swift32                Swift IQ2_S, KV q5 e contexto de 32k
  swift256               Swift IQ2_S, KV q2 e contexto experimental de 256k
  inkling2 [modo]        Perfil CUDA, requer MODEL com o GGUF alvo
  build                  Compila o motor e os utilitários DSpark e MCP
Use --dry-run nos perfis para conferir o comando. PORT pode definir a porta.
HELP
    ;;
  *)
    printf 'Perfil desconhecido: %s\n' "$profile" >&2
    exit 2
    ;;
esac
