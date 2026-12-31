#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LAUNCHER="$ROOT/tools/run_qwen4.py"
SATA_BIN="/media/helton/arquivos/inference_engine/builds/strata-1.9.1-helton/bin/rustingstrata-1.9.1-helton.2"
INSTALLED_BIN="${HOME}/.local/lib/rustingstrata/1.9.1-helton.2/rustingstrata"
if [[ -z "${BIN:-}" ]]; then
  if [[ -n "${CARGO_TARGET_DIR:-}" && -x "${CARGO_TARGET_DIR}/release/rustingstrata" ]]; then
    BIN="${CARGO_TARGET_DIR}/release/rustingstrata"
  elif [[ -x "$SATA_BIN" ]]; then
    BIN="$SATA_BIN"
  elif [[ -x "$INSTALLED_BIN" ]]; then
    BIN="$INSTALLED_BIN"
  else
    BIN="$ROOT/target/release/rustingstrata"
  fi
fi
export BIN
export STRATA_MODELS_DIR="${STRATA_MODELS_DIR:-/home/helton/models/qwen4-swift-quasar-q4km}"
# A instância anterior usa 8080.
export PORT="${PORT:-8081}"
# Mantém as sessões, fila e estado de agente separados da instância anterior.
export XDG_DATA_HOME="${STRATA_HELTON_DATA_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/rustingstrata-helton}"
export XDG_STATE_HOME="${STRATA_HELTON_STATE_HOME:-${XDG_STATE_HOME:-$HOME/.local/state}/rustingstrata-helton}"

profile="${1:-help}"
if (( $# > 0 )); then shift; fi

case "$profile" in
  qwen4)
    model_args=()
    if [[ -z "${MODEL:-}" ]]; then model_args+=(--swift); fi
    exec python3 "$LAUNCHER" serve "${model_args[@]}" --coding-quality --agent-serve "$@"
    ;;
  swift32|swift256)
    if [[ -z "${MODEL:-}" ]]; then
      MODEL="/home/helton/models/qwen4-swift-quasar-q4km/Swift-Qwen4-35B-A3B-QUASAR-Q4_K_M-00001-of-00002.gguf"
      export MODEL
    fi
    if [[ "$profile" == swift32 ]]; then
      exec python3 "$LAUNCHER" serve --coding-q5-32k --agent-serve "$@"
    fi
    exec python3 "$LAUNCHER" serve --max-context --coding --agent-serve "$@"
    ;;
  preset)
    preset_name="${1:-}"
    if [[ -z "$preset_name" || "$preset_name" == -* ]]; then
      printf 'Uso: tools/helton.sh preset <nome> [--dry-run|opções]\n' >&2
      exit 2
    fi
    shift
    preset_file="$preset_name"
    if [[ ! -f "$preset_file" ]]; then
      preset_file="$ROOT/deploy/helton/profiles/${preset_name%.preset}.preset"
    fi
    if [[ ! -f "$preset_file" ]]; then
      printf 'Preset não encontrado: %s\n' "$preset_name" >&2
      exit 2
    fi
    export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
    export STRATA_NO_UPDATE_CHECK="${STRATA_NO_UPDATE_CHECK:-1}"
    export STRATA_CUDA_PARALLEL_UPLOAD="${STRATA_CUDA_PARALLEL_UPLOAD:-0}"
    export STRATA_DIRECT_ROWS="${STRATA_DIRECT_ROWS:-0}"
    export STRATA_SNAP_MAX="${STRATA_SNAP_MAX:-4}"
    args=(serve --preset "$preset_file" --addr "127.0.0.1:$PORT" --models-dir "$STRATA_MODELS_DIR")
    if [[ "${1:-}" == --dry-run ]]; then
      shift
      printf '%q ' "$BIN" "${args[@]}" "$@"; printf '\n'
      exit 0
    fi
    exec "$BIN" "${args[@]}" "$@"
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
    if [[ -d /media/helton/arquivos/inference_engine/builds/strata-1.9.1-helton ]]; then
      export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/media/helton/arquivos/inference_engine/builds/strata-1.9.1-helton/target}"
      export TMPDIR="${TMPDIR:-/media/helton/arquivos/inference_engine/builds/strata-1.9.1-helton/tmp}"
      mkdir -p "$CARGO_TARGET_DIR" "$TMPDIR"
    fi
    export RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}"
    exec cargo build --release --locked --bin rustingstrata --example requant_dspark --example dev_mcp --example agent_probe "$@"
    ;;
  help|-h|--help)
    cat <<'HELP'
Uso: tools/helton.sh {build|qwen4|swift32|swift256|preset <nome>|inkling2} [opções]
  qwen4                  Swift QUASAR-Q4_K_M, serviço de programação e agente (lossless)
  swift32                Swift QUASAR-Q4_K_M, KV q5 e contexto de 32k
  swift256               Swift QUASAR-Q4_K_M, KV q2 e contexto experimental de 256k
  preset <nome>          Sobe um arquivo de deploy/helton/profiles/<nome>.preset
  inkling2 [modo]        Perfil CUDA, requer MODEL com o GGUF alvo
  build                  Compila o motor, dev_mcp, requant_dspark e agent_probe na SATA
Use --dry-run nos perfis para conferir o comando. PORT pode definir a porta.
HELP
    ;;
  *)
    printf 'Perfil desconhecido: %s\n' "$profile" >&2
    exit 2
    ;;
esac
