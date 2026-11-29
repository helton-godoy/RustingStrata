#!/usr/bin/env bash
set -euo pipefail
BIN=/home/helton/git/RustingStrata/target/release/rustingstrata
MODEL=/media/helton/arquivos/model/Qwen3.8-35B-A3B-Q4_K_M.gguf
PROMPT=/home/helton/git/RustingStrata/exp-qwen38/prompt_short.txt
RUN="python3 /home/helton/git/RustingStrata/exp-qwen38/run_case.py"
BASE="$BIN generate --model $MODEL --gpu --backend vulkan --device 1 --ctx 32768 --kv q8 --chunk 512 --threads 4 --vram-margin 512"

echo "=== Starting Intel Iris Xe iGPU budget sweep ==="
$RUN --name igpu-exp0-avx2 --prompt-file "$PROMPT" --max-tokens 96 --env STRATA_EXPERT_MB=0 -- $BASE
$RUN --name igpu-exp0-avx512 --prompt-file "$PROMPT" --max-tokens 96 --env STRATA_EXPERT_MB=0 --env STRATA_AVX512=1 -- $BASE
$RUN --name igpu-exp4096-nopreload --prompt-file "$PROMPT" --max-tokens 96 --env STRATA_EXPERT_MB=4096 --env STRATA_PRELOAD=0 --env STRATA_AVX512=1 -- $BASE
$RUN --name igpu-exp8192-nopreload --prompt-file "$PROMPT" --max-tokens 96 --env STRATA_EXPERT_MB=8192 --env STRATA_PRELOAD=0 --env STRATA_AVX512=1 -- $BASE
$RUN --name igpu-exp11500-nopreload --prompt-file "$PROMPT" --max-tokens 96 --env STRATA_EXPERT_MB=11500 --env STRATA_PRELOAD=0 --env STRATA_AVX512=1 -- $BASE
$RUN --name igpu-exp11500-default-preload --prompt-file "$PROMPT" --max-tokens 96 --env STRATA_EXPERT_MB=11500 --env STRATA_AVX512=1 -- $BASE
echo "=== Done Intel Iris Xe iGPU budget sweep ==="
