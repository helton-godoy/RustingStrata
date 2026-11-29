# Plano de Otimização (`PLAN.md`) — Inkling-2-Mini no RustingStrata

## 1. Configuração do Alvo e Ambiente

- **Modelo alvo:** `/home/helton/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf` (`GGUF Q4_K_M`, 17,466 GB, arch `inkling2_loop`)
- **Arquivos auxiliares no disco (opcionais, NÃO carregados por padrão):**
  - `mmproj`: `/home/helton/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/mmproj-Inkling-2-Mini-BF16.gguf` (613 MiB — apenas se visão for solicitada)
  - `dspark` (rascunho DFlash): `/home/helton/git/Inkling-2-Mini-GGUF/Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf` (492 MB, 3 camadas, `block_size=8`, `target_layers=[5, 23, 41, 48]`)
- **Motor:** `/home/helton/git/RustingStrata`
  - **Commit base:** `9428041` (`main`), com modificações locais implementando suporte completo CPU + GPU/híbrido de alto desempenho para `inkling2_loop`
  - **Perfil de compilação:** `cargo build --release` (`opt-level = 3`, `codegen-units = 1`, `lto = "thin"`, `.cargo/config.toml` -> `rustflags = ["-C", "target-cpu=native"]`)
  - **Toolchain:** `rustc 1.100.1`, `nvcc 13.5`, Driver NVIDIA `595.91.07` (CUDA 13.2)
  - **Backend alvo:** CUDA (`sm_75` GTX 1650 Mobile TU117M) + CPU MoE híbrido (`CpuWorker` + `ExpertCache` físico + AVX2/AVX-512 VNNI)
- **Execução inicial encontrada:** Nenhum servidor `rustingstrata` em execução ao iniciar o experimento; servidor será servido em `http://127.0.0.1:8000`.

## 2. Restrições Rígidas e Metas

- **Memória:** `< 28 GiB` total da pilha (`MemTotal - MemAvailable + VRAM`, medido pelo watchdog `scripts/mem.sh stack` a cada 3 s) em máquina com `31,11 GiB` RAM + `3,63 GiB` VRAM utilizáveis.
- **Contexto:** `65536` tokens estáveis (medir capacidade máxima real estável de KV).
- **Concorrência:** `c1` com contexto completo obrigatório; `c2` testado e reportado.
- **Qualidade:** Sem perda (`lossless`) em relação ao `Q4_K_M`; quantização de KV (`q8` / `q4`) permitida se validada por verificação de equivalência greedy + needle retrieval (`~50%` e `~100%` do contexto) + ausência de loops degenerados (`flags: []`).
- **Segurança:** 1 job por GPU (`scripts/queue.sh` com `flock`), AC online = 1, governor `performance`, monitoramento de temperatura CPU/GPU, shutdown gracioso (`SIGTERM` + drain, nunca `kill -9` durante batch).

## 3. Fases de Implementação e Validação de Paridade

1. **Paridade CPU + Tokenizer + Chat Template (Pré-requisito de corretude):**
   - Corrigir `src/tokenizer.rs` (`GPT4O_RE` para `inkling2`, EOS `200006`).
   - Adicionar `Template::Inkling` em `src/chat.rs` e integração de thinking (`<|content_thinking|>` / `<|content_text|>`) em `src/main.rs`.
   - Corrigir bugs da referência CPU em `src/config.rs` e `src/model.rs` (SWA multi-stream, ordem clip->tau, V rms_norm em todas as camadas, inversão de taps na `dynamic_sconv`, `vocab_size_unpadded`, `expert_weights_scale`, `sum + 1e-20f`).
   - Validar 100% de paridade greedy contra `/home/helton/git/llama.cpp/build/bin/llama-completion`.
2. **Motor GPU + Híbrido CPU/GPU de Alto Desempenho (`inkling2_loop` em `GpuModel`):**
   - Kernels CUDA fundidos dedicados em `src/cuda/kernels.cu` + `src/cuda/mod.rs` + `src/backend.rs`.
   - Suporte a ring buffer SWA (`cap = 1024`) no KV cache + `KV_MODE` (`f16`/`q8`/`q4`).
   - Fix TU117M (`sm_75` sem Tensor Cores): habilitar caminho CUDA-core FMA (`GEMM_TC=0`) para evitar `mma.sync` emulado a 0,45 TFLOPS.
   - `ExpertCache` físico (`0..24`, nunca duplicar passes do loop `6..18`) com suporte nativo a `ffn_gate_up_exps` fundido.
   - `CpuWorker` e `cpu_moe` com suporte a `ffn_gate_up_exps` + SITU + `phys_layer` + buffers sem alocação por chamada + otimização multi-row / AVX-512 VNNI.
   - CUDA Graphs no decode e suporte a prefix caching + `--parallel`.
   - Validar paridade GPU vs CPU vs `llama.cpp`.

## 4. Fila de Alavancas (Hill-Climbing A/B — Uma Alteração por Vez)

Cada candidato será testado entre dois controles (`scripts/queue.sh ctl-a cand ctl-b`), com `>= 6` amostras `c1` (mediana), `temperature=0.6`, `enable_thinking: false` (e teste separado com thinking se relevante):

1. **Baseline (`ctl-base`):** `rustingstrata serve` com `inkling2_loop` GPU+CPU híbrido, `--kv f16`, `--ctx 65536`, `--threads 4`, `GEMM_TC=1` (ou configuração inicial padrão), sem adaptações extras.
2. **L1 — Fix TU117M FMA (`STRATA_GEMM_FMA=1` em `sm_75`):** eliminar gargalo de `mma.sync` a 0,45 TFLOPS no prefill -> espera-se salto massivo em `prefill_4096` e `prefill_65536`.
3. **L2 — CUDA Graphs no decode `inkling2_loop`:** eliminar overhead de lançamento de ~400+ kernels por token -> ganho em `c1_decode` e `ttft_short_ms`.
4. **L3 — KV Cache Quantizado (`--kv q8`, depois `--kv q4`):** reduz KV de 65K de `2208 MiB` para `1173 MiB` (`q8`) ou `624 MiB` (`q4`), liberando `+1,0` a `+1,6 GiB` de VRAM para **`ExpertCache` físico no núcleo do loop `6..18`**! Validar cada um com greedy equivalence + needle retrieval 32K/65K.
5. **L4 — Otimização CPU MoE (`STRATA_AVX512=1` vs AVX2 + kernel multi-row Q4_K/Q5_0/Q8_0 + `--threads 4`):** maximizar taxa de leitura efetiva de RAM nos experts misses.
6. **L5 — Sintonia de `ExpertCache` para PCIe 3.0 x4 (`adapt_every`, `adapt_swaps`, pré-alocação focada no loop `6..18`):** evitar stalls de 1,7 ms/swap no PCIe x4 e maximizar hit rate no loop 3x.
7. **L6 — Tuning de Prefill (`--chunk` 256 / 512 / 1024 / 2048 + dispatch híbrido CPU VNNI vs GPU hits para MoE no prefill):** maximizar `prefill_4096`, `prefill_8192` e `prefill_65536`.
8. **L7 — Concorrência `c2` (`--parallel 2`) e Capacidade Máxima de KV:** medir `c2_aggregate` e testar limite real estável de KV (`65536` e acima).
9. **L8 — Alavanca de Decodificação Especulativa (n-gram / DSpark):** avaliar ganho líquido vs penalidade de union de experts em RAM limitada.
10. **L9 (Se platô) — Profiling por estágio + micro-otimizações de kernel** (ex.: `loop_ctrl` em FP16, split-K / tile sizes para 14 SMs da TU117M).

## 5. Registro de Experimentos (Ledger & Decisões)

### Baseline (`ctl-base`) — `--gpu --ctx 65536 --kv f16 --chunk 512 --threads 4 --vram-margin 256` (`m16n8k8`)
- **Run 1 (16:43):** `c1_decode = 7,20 tok/s` (`[7.14, 7.22, 7.21, 7.19, 7.21, 7.19]`), `prefill_4096 = 42,7 tok/s` (3300 tok), `prefill_8192 = 44,1 tok/s` (6488 tok), `ttft_short_ms = 1871 ms`, `startup_s = 1,0 s`, `mem_peak = 7,01 GiB`, VRAM = `3520 MiB` (`0/3072` experts em VRAM), GPU `46->57 °C` (25,4 W), CPU `50->61 °C`, `flags: []`.
- **Run 2 (17:01):** `c1_decode = 7,11 tok/s` (`[7.21, 7.15, 7.03, 7.02, 7.11, 7.11]`), `prefill_4096 = 42,7 tok/s`, `prefill_8192 = 43,9 tok/s`, `ttft_short_ms = 1782 ms`, `startup_s = 1,0 s`, `mem_peak = 7,03 GiB`, `flags: []`.
- **Nota de porta:** No ambiente atual, `127.0.0.1:8000` apresentou `EADDRINUSE` (`connect` recusado); o servidor de benchmark roda na porta padrão do RustingStrata `127.0.0.1:8080`.

### Tentativa `l1-fma` sobre `f16` (`STRATA_GEMM_FMA=1` + `--kv f16 --vram-margin 256`) — **ADIADA para pós-KV Q8**
- **Motivo:** O cubin `FMA` ocupa ~6 MB adicionais de contexto CUDA, deixando `250 MB` livres em 65K `f16` (abaixo da margem `--vram-margin 256`). Será testado assim que `--kv q8` liberar >1 GiB de VRAM.

### Ciclo 2 — Alavanca L1 (`--kv q8`): `ctl-base` -> `l1-kvq8` -> `ctl-base`
- *Em execução.*
