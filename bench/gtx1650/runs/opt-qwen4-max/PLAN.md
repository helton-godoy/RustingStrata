# PLAN.md — Otimização Completa Qwen4-35B-A3B (Swift IQ4_XS + GTX 1650 4 GiB)

Data de início: 2026-12-18 20:50 (-03)  
Alvo: Intel Core i5-11300H (4C/8T AVX-512) + GTX 1650 Mobile 4 GiB (`sm_75`, sem Tensor Cores) + 31 GiB RAM + NVMe (`nvme0n1`) + SATA SSD (`sda`).  
Modelo principal: `/home/helton/git/inference_engine/.bench_cache/Swift-Qwen4-660ec6cb/IQ4_XS/Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf`  
Commit base: `5048081383bccb2d9fb3a9439c391905feb4f656` (`feat/qwen4-max-perf-gtx1650`)  
Binário baseline preservado: `.bench_cache/rustingstrata_opt_baseline` (`sha256: 4d63ee95abbf6517ed3b1c1171d5f00762a86490525b593624bb282a3bdb9527`)

---

## Log Cronológico de Experimentos

- **2026-12-18 20:50 — Fase 0: Preparação**
  - GPU liberada graciosamente (`PID 131424` debug antigo e `PID 335434` serve ocioso `0% GPU-Util` encerrados com `SIGTERM`). VRAM pós-limpeza: `6 MiB / 3719 MiB`.
  - Energia AC `online=1`, governor `performance`, `scaling_cur_freq` ~3,8–4,0 GHz.
  - Prompts fixos gerados: `prompts/prompt_code_1k.txt` (código Rust real) e `prompts/prompt_prose_1k.txt` (prosa técnica real).
- **2026-12-18 20:52 — Fase 0: Perfilamento e Baseline (`control-0`)**
  - **`STRATA_PF_PROF=1` (`ctrl0-pfprof`)**:
    - Chunk 512 aquecido (`pos 512..1536` em `pp 2048`): total `2775–2983 ms`, **`moe` = `1790–2072 ms` (64–69%)**, `delta = 362 ms` (12–13%), `pre = 233–246 ms` (8–9%), `attn = 53–198 ms` (2–7%), `post = 123 ms` (4%), `attn_proj = 60 ms` (2%), `qsa_idx = 11 ms`.
    - GPU memory: `1783 MB` pesos/estado (`KV 110 MB` 16k, `prefill 182 MB`) + `870/10240` especialistas (`1414 MB`). `dense requant Q4_0` economizou `649.5 MiB`.
  - **`STRATA_KPROF=1` (`ctrl0-kprof`)**:
    - `moe_combine`: `2665.0 ms` (`20.7%`, espera em `CpuWorker`), `gemmi_q4_0`/`gemmis_q4_0`: `2464 ms` (`19.1%`), **`gemv_q4_0` total: `2573.6 ms` (`20.0%` — incluindo `output.weight` `3880×1` a `1.90 ms/call`)**, `attn_prefill_256`: `436 ms` (`3.4%`), `moe_gemv_q4_k`: `373 ms` (`2.9%`), `deltanet_seq`: `299 ms` (`2.3%`).
  - **Baseline `control-0` (`n=6` quentes após warmup, binário `.bench_cache/rustingstrata_opt_baseline`)**:
    - `default` (`pp 512,2048 / tg 128`): `pp512_pf = 176.90` `[144.20–193.40]`, `pp512_dec = 27.10` `[24.00–27.70]`, `pp2048_pf = 245.60` `[228.50–254.10]`, `pp2048_dec = 33.15` `[27.60–34.80]`, `vram = 3337 MiB`, `hit = 66.65%`, `resident = 870`.
    - `code` (`pp 1024 / tg 128`, Rust real): `pp1024_pf = 134.85` `[82.20–164.10]`, `pp1024_dec = 25.60` `[17.60–26.50]`, `vram = 3327 MiB`, `hit = 61.30%`.
    - `prose` (`pp 1024 / tg 128`, docs): `pp1024_pf = 175.80` `[148.20–187.00]`, `pp1024_dec = 24.35` `[24.00–25.30]`, `vram = 3327 MiB`, `hit = 56.65%`.
  - **Diagnóstico adicional**: paginação ativa (`swap si/so > 0` em todas as execuções; ex. `ctrl0-code-2` teve `so=624880` páginas e queda para `82.2 tok/s`) por pressão de page cache vs RAM anônima sem ZRAM (será tratado na Fase 4).
- **2026-12-18 21:28–21:47 — Fase 1: Kernels CPU MoE (`iq4xs_x8`, `q4k_x8` em `MultiExpertScratch`, `dot8_iq4xs`)**
  - **Alterações em `src/cpu_moe.rs`**:
    - Conectado `repack_q4k_x8` + `q4k_x8::<T, V>` (`ffn_down_exps.weight` Q4_K) em `MultiExpertScratch::run_fused_pairs` para `gl >= 6` (VNNI `vpdpbusd`).
    - Implementado `KVALUES_IQ4NL_U8`, `IQ4XS_X8_BLOCK = 2144`, `repack_iq4xs_x8` e `iq4xs_x8::<T, V>` (AVX-512VL/VNNI `vpdpbusd` com subtração de `128 * bs` para `V=true`, XOR/abs/sign seguro para `V=false`) conectados em `run_fused_pairs` para `gl >= 6` em `gate`/`up` IQ4_XS.
    - Adicionado `avx2::dot8_iq4xs` + `avx2::vl::dot8_iq4xs` em `int_dot8(GgmlType::IQ4XS)`.
  - **Unit tests**: `cargo test --offline --lib cpu_moe` — `28 passed; 0 failed; 1 ignored` (0 warnings).
  - **A/B Intercalado (`control-0` vs `exp2-1-cpu-x8`, `n=6`, VRAM idêntica 3327/3337 MiB)**:
    - `default`: `pp512_pf` **182.30 -> 201.05** (**+10.29%** `[+4.85%; +15.22%]`, `5/6`), `pp512_dec` 25.30 -> 25.40 (`+0.40%`), `pp2048_pf` **239.05 -> 269.80** (**+12.86%** `[+9.63%; +28.22%]`, `5/6`), `pp2048_dec` 30.88 -> 30.50 (`-1.21%`).
    - `code`: `pp1024_pf` **144.22 -> 178.85** (`+24.01%` `[-11.19%; +74.52%]`, `4/6`; `c4` sofreu tempestade de I/O com `preload` em background de 19,5 GB caindo para 29.2/0.9), `pp1024_dec` 23.53 -> 26.95 (`+14.56%`).
    - `prose`: `pp1024_pf` **179.38 -> 201.30** (**+12.22%** `[+7.70%; +15.00%]`, **`6/6`**), `pp1024_dec` **24.00 -> 25.45** (`+6.04%` `[+0.09%; +10.08%]`, `4/6`).
  - **Decisão**: **APROVADO** (binário preservado em `.bench_cache/rustingstrata_p1_winner`). Observação: `reading 19565 MB into page cache` disparou em `code` quando `MemAvailable > 23.5 GiB` porque `mapped_bytes()` omite a tabela PLE de 11 GiB — testar `STRATA_PRELOAD=0` na Fase 3.
- **2026-12-18 22:02–22:31 — Fase 2: Kernels CUDA TU117 (`deltanet_strided`, `QR<2>`, `QR<20>`, `gemv_rows_q`, `GEMVN_ROWS`, `STRATA_SNAP_MAX`)**
  - **Alterações em `src/cuda/kernels.cu`, `src/cuda/mod.rs`, `src/hip/mod.rs`, `src/gpu_model.rs`, `tests/kernels.rs`**:
    - `deltanet_seq` + `Cuda::deltanet_strided` (`SNAP_STRIDE=4`): reduz VRAM de rollback em `mtp-2`/`mtp-3` (112–169 MiB -> 56 MiB) e `--spec-type` (900 MiB -> 225 MiB ou 56 MiB com `STRATA_SNAP_MAX=4`). `Hip::deltanet` atualizado com `snap_stride=1`.
    - Adicionados `QR<2>` (`Q4_0`) e `QR<20>` (`IQ4_NL`), ativado `gemv_rows_q` (`T==2 || T==20 || T==143`) e `gemv_rows_qn` / `GEMVN_ROWS` (`T==2 || T==20`) no backend CUDA.
  - **Testes CUDA**: `STRATA_TEST_BACKENDS=cuda cargo test --offline --test kernels -- --test-threads=1` -> **50 passed; 0 CUDA failures** (4 ignored, e `vulkan_type_matrix` pré-existente no Vulkan SPIR-V por truncamento FP16). Novo teste `deltanet_strided(stride=4)` passou (`<= 1e-5`).
  - **KPROF (`exp2-2-kprof`)**: `gemv_q4_0` caiu **2573.6 -> 2445.5 ms (-5.0%)**; `output.weight` (`g3880x1z1`) caiu **1902.0 -> 1746.2 us/call (-8.2%)**; `g512x1z1` **29.05 -> 26.91 us/call (-7.4%)**.
  - **A/B Intercalado (`p1-winner` vs `exp2-2-cuda`, `n=6`, ambos `STRATA_PRELOAD=0`, VRAM 3329/3339 MiB)**:
    - `default`: `pp512_pf` 194.40 -> 193.35 (`-0.54%`), `pp512_dec` **23.47 -> 25.65 (`+9.27%`, 4/6)**, `pp2048_pf` **250.88 -> 260.90 (`+4.00%`)**, `pp2048_dec` 29.60 -> 29.60 (`+0.00%`).
    - `code`: `pp1024_pf` **178.52 -> 186.80 (`+4.64%`, 5/6)**, `pp1024_dec` **21.73 -> 22.30 (`+2.65%`)**.
    - `prose`: `pp1024_pf` 191.05 -> 193.75 (`+1.41%`), `pp1024_dec` **20.50 -> 21.30 (`+3.90%` `[+1.68%; +5.85%]`)**.
  - **Decisão**: **APROVADO** (preservado em `.bench_cache/rustingstrata_p2_winner`).
- **2026-12-18 22:38 — Fase 2.3: Qualidade/PPL de Requantização Densa (`prompts/prompt_ppl_eval.txt`, `6 × 512`, 1530 tokens avaliados)**
  - Sem requantização (`runs_raw/ppl-none.log`, 520 especialistas na VRAM, 2334 MB): **`PPL = 5.8712`**
  - `--dense-requant q4_0+head` (`runs_raw/ppl-q4_0+head.log`, 870 especialistas na VRAM, 1783 MB, `-649.5 MiB`): **`PPL = 6.1677`** (`+5.05%` em code+prose; preset documenta `+1.88%` em WikiText)
  - `--dense-requant iq4_nl+head` (`runs_raw/ppl-iq4_nl+head.log`, 837 MB): **`PPL = 9.0786`** (`+54.6%` vs sem requant, `+47.2%` vs `q4_0+head`)
  - **Causa-raiz**: kernels CUDA `QR<20>`/`lut16h` coincidem bit a bit com `QI<20>` (verificados em `tests/kernels.rs`). A perda está em `src/quant/requant.rs:58` (`quantize_row_iq4_nl` usa `peak(x) / -127.0`, gerando escalas FP16 muito pequenas/subnormais e distorção pela tabela assimétrica `KVALUES_IQ4NL` `[-127..+113]`).
  - **Decisão**: **MANTER `--dense-requant q4_0+head`** e **REJEITAR `iq4_nl+head`** (manter `QR<20>` em `kernels.cu` para GGUFs IQ4_NL nativos; A/B de velocidade em `iq4_nl` pulado).
- **2026-12-18 22:44–23:20 — Fase 3.0: Correção de Contenção do `CpuWorker` Prefetch + Políticas de Page Cache (`src/cpu_worker.rs`)**
  - **Diagnóstico**: `CpuWorker::start` iniciava `Prefetch::start()` dentro de `pool.install(...)`, herdando a máscara de afinidade de um único núcleo físico do worker Rayon e disputando CPU + `mmap_lock` com ~1.900 `madvise(MADV_WILLNEED)`/token; além disso, com `fits_ram() == false`, `cold()` (`MADV_DONTNEED`) e `drop_cached()` (`MADV_PAGEOUT`) despejavam páginas quentes de especialistas gerando re-faltas no decode.
  - **Alteração em `src/cpu_worker.rs`**: `Prefetch::start()` movido para fora de `pool.install(...)`, novo knob `STRATA_CPU_PREFETCH=0|1` e teste unitário (`cargo test --offline --lib cpu_worker`: `10 passed; 0 failed`).
  - **Triagem (`n=2 --warmup`, `code` / `prose`)**:
    - `exp3-0a-unpin` (prefetch fora do pool): `code` `dec=25.35`, `prose` `dec=24.20`
    - `exp3-0b-noprefetch` (`STRATA_CPU_PREFETCH=0`): `code` `dec=25.65`, `prose` `dec=24.25`
    - `exp3-0c-noprefetch-thp` (`+STRATA_HUGEPAGE=1`): `code` `dec=23.00`, `prose` `dec=22.25` (`so=8662/4449` — THP rejeitado)
    - `exp3-0d-noprefetch-keepall` (`+HUGEPAGE=1 +COLD_KEEP=1 +NO_PAGEOUT=1`): `code` `dec=27.75`, `prose` `dec=26.90`
    - `exp3-0e-noprefetch-keep` (`COLD_KEEP=1 + NO_PAGEOUT=1 + CPU_PREFETCH=0`, sem THP): **`code pf=192.15, dec=29.60`**, **`prose pf=199.55, dec=28.90`**, `so=0`
  - **A/B Intercalado (`p2-winner` vs `exp3-0-mem`, `n=6`, VRAM idêntica `3339`/`3329 MiB`, `so=0`)**:
    - `default`: `pp512_pf` 209.12 -> 206.90 (`-1.06%`), **`pp512_dec` 26.73 -> 30.85 (`+15.43%` `[+11.22%; +20.98%]`, `6/6`)**, **`pp2048_pf` 278.48 -> 288.40 (`+3.56%`, `6/6`)**, **`pp2048_dec` 33.22 -> 36.20 (`+8.95%` `[+6.96%; +13.92%]`, `6/6`)**
    - `code`: `pp1024_pf` 186.43 -> 192.20 (`+3.10%`), **`pp1024_dec` 24.15 -> 29.10 (`+20.50%` `[+15.98%; +20.75%]`, `6/6`)**
    - `prose`: `pp1024_pf` 193.12 -> 198.30 (`+2.68%`), **`pp1024_dec` 23.57 -> 27.55 (`+16.86%` `[+15.16%; +20.95%]`, `6/6`)**
  - **Decisão**: **APROVADO** (preservado em `.bench_cache/rustingstrata_p3_winner`).
- **2026-12-18 23:20–23:44 — Fase 3.1: Decodificação Especulativa (`MTP`, `N-gram` e `Híbrido`)**
  - **Triagem (`n=1 --warmup`, `code` / `prose`, vs `p3-base` `code=31.20 / prose=29.95`)**:
    - `mtp1` (`res=789`): `code dec=27.7` (`91.0%`), `prose dec=27.0` (`78.9%`)
    - `mtp2-adapt` (`res=789`): `code dec=28.3` (`76.7%`), `prose dec=25.5` (`67.1%`)
    - `mtp2-t96` (`STRATA_MTP_ADAPT_THRESH=9,6`): `code dec=29.2` (`73.1%`), `prose dec=24.4` (`51.2%`)
    - `mtp2-noadapt` (`STRATA_MTP_ADAPT=0`): `code dec=30.1` (`75.5%`), `prose dec=21.4` (`49.2%`)
    - `mtp3-t96`: `code dec=29.6` (`73.3%`), `prose dec=23.5` (`53.1%`)
    - `ngram-cache` / `ngram-mod` / `ngram-simple` (`res=820`, `STRATA_SNAP_MAX=4`): `code` `23.0 / 25.0 / 23.6`, `prose` `23.7 / 25.9 / 23.7`
    - **`exp3-1-hybrid` (`--mtp 2 --spec-type ngram-cache --spec-ngram-size-m 4 --spec-draft-n-max 4`, `STRATA_MTP_ADAPT_THRESH=9,6`, `STRATA_SNAP_MAX=4`, `res=789`)**: **`code dec=33.7`** (`76.2%`, `vram=3349 MiB`), `prose dec=24.3` (`45.4%`)
  - **A/B Intercalado (`p3-base` vs `exp3-1-hybrid`, `n=6`, VRAM `3329–3359 MiB`)**:
    - `default`: `pp512_dec` **33.20 -> 43.20 (`+30.12%`, `6/6`)**, `pp2048_dec` **38.88 -> 54.15 (`+39.29%`, `6/6`)**, `pp2048_pf` `297.30 -> 287.40` (`-3.33%`)
    - `code`: `pp1024_pf` 200.00 -> 199.75 (`-0.12%`), **`pp1024_dec` 31.20 -> 32.75 (`+4.97%` `[+3.80%; +14.22%]`, `6/6`, aceitação `71.44%`)**
    - `prose`: `pp1024_pf` 207.35 -> 206.45 (`-0.43%`), **`pp1024_dec` 29.95 -> 25.80 (`-13.86%` `[-15.69%; -12.98%]`, `0/6`)**
  - **Decisão**: **USO SELETIVO NO PERFIL `--coding`** (`--mtp 2 --spec-type ngram-cache` ganha `6/6` em código `+4.97%` e texto repetitivo `+30–39%`, mas regride `-13.86%` em prosa livre pela perda de `81` slots na VRAM `870 -> 789`); manter `--mtp 0 --spec-type none` como padrão geral.
    - Sanidade gulosa (`generate --temp 0 -n 128` em `prompt_code_1k.txt`, 3694 tokens): saída Rust coerente e válida (`34.63` vs `35.24 tok/s`, aceitação `66.1%`, com pequena diferença de ponto flutuante na verificação em lote).
- **2026-12-18 23:46–00:20 — Fase 3.2: Varredura de Runtime e Kernels CUDA (`Batch A` + `Batch B` + A/B `--chunk 1024`)**
  - **Batch A Runtime (`n=2 --warmup`, vs `p3-base` `code 200.00 / 31.20`, `prose 207.35 / 29.95`)**:
    - `STRATA_DIRECT_ROWS=1`: `code 193.00 / 30.80`, `prose 203.90 / 30.40` (mantido `0`)
    - `--ple-cache-mib 128`: `code 199.25 / 31.20`, `prose 206.30 / 29.80` (neutro, mantido `256`)
    - `--ple-cache-mib 512`: `code 198.70 / 30.75`, `prose 207.40 / 30.20` (neutro, mantido `256`)
    - `--chunk 256` (`res=920`): `code 155.50 / 31.60`, `prose 163.65 / 30.50` (`-21%` prefill — rejeitado)
    - `--chunk dynamic` (`res=780`, `vram=3105`): `code 196.95 / 30.95`, `prose 205.60 / 30.15` (rejeitado)
    - **`--chunk 1024`** (`res=780`): `code 242.30 / 30.70`, `prose 265.35 / 29.35` (promovido para A/B `n=6`)
  - **Batch B Kernels CUDA NVRTC (`n=1 --warmup`)**:
    - `GEMV_BLOCK_DENSE=128` (`code 196.6/31.9`, `prose 209.4/30.4`), `512` (`194.1/30.3`, `211.8/30.3`), `RPW_DENSE=2` (`197.7/31.1`, `205.8/31.7`), `RPW_DENSE=4` (`197.9/29.6`, `208.7/29.1`), `GEMV_LOADW=1` (`195.9/30.8`, `200.4/29.8`), `STRATA_SK=1` (`197.3/30.5`, `213.5/30.2`), `QSA_SCORE_ROWS=8` (`199.5/31.1`, `210.4/29.5`) — mantidos padrões CUDA (`block=256`, `rpw=2`).
  - **A/B Intercalado `--chunk 1024` (`p3-base` `--chunk 512` vs `exp3-2e-chunk1024`, `n=6`, VRAM idêntica `3339`/`3329 MiB`)**:
    - `default`: `pp512_pf` 215.45 -> 212.35 (`-1.44%`), `pp512_dec` 32.90 -> 32.80 (`-0.30%`), **`pp2048_pf` 298.40 -> 333.65 (`+11.81%`, `6/6`)**, `pp2048_dec` 38.48 -> 37.95 (`-1.36%`)
    - `code`: **`pp1024_pf` 198.47 -> 239.35 (`+20.59%` `[+18.89%; +26.41%]`, `6/6`)**, `pp1024_dec` 31.12 -> 30.85 (`-0.88%`)
    - `prose`: **`pp1024_pf` 208.30 -> 250.25 (`+20.14%` `[+16.62%; +23.47%]`, `6/6`)**, `pp1024_dec` 30.33 -> 30.35 (`+0.08%`)
  - **Decisão**: **APROVADO `--chunk 1024`** como padrão geral (`--mtp 0`), mantendo `--chunk 512` especificamente no perfil `--coding` híbrido para preservar `789` slots na VRAM.
- **2026-12-19 00:22–00:34 — Fase 4: `CalibSetup`, LTO, Sintonização OS/ZRAM/NVMe, Launcher v2.1 e Cache**
  - **`CalibSetup` (`src/gguf.rs`, `src/gpu_model/requant.rs`, `src/main.rs`)**: propagação de `--dense-requant`, `--pin-mode` e `--ple-cache-mib` para `calibrate` (`cargo test --offline --bin rustingstrata calib`: `42 passed; 0 failed`; `calibrate --help` verificado).
  - **`Cargo.toml` `lto = "fat"` vs `"thin"`**: triagem `n=2` com `chunk 1024` obteve `code 238.10 / 30.75` vs `239.35 / 30.85` e `prose 258.35 / 30.40` vs `265.35` (screen `thin`) / `250.25 / 30.35` (`n=6`). Sem ganho `>= +1,5%`, revertido para `lto = "thin"`.
  - **Cache de calibração e wrapper raiz**: backup `.bak` criado e reparado `~/.cache/rusting_strata/strata-Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.json` (`short: 4097 -> 32`, `chunk: 1024`, `mtp: 0`); script obsoleto `/home/helton/git/inference_engine/run-qwen4-optimized.sh` substituído por wrapper direto.
  - **Scripts `tune_system_qwen4.sh` e `run-qwen4-optimized.sh` (v2.1)**: adicionados ZRAM 8 GiB prio 100 (`zstd`/`lz4`), `swappiness=10` + `page-cluster=0`, `nvme0n1` (`read_ahead_kb=8`, `iostats=0`, `scheduler=none`, `nr_requests=1023`), `sda` (`read_ahead_kb=16`, `iostats=0`), `intel_pstate/hwp_dynamic_boost=1`, `nvidia-smi -pm 1`, modo persistente `--install-persistent`/`--uninstall-persistent`, preset `--coding` híbrido seletivo (`--chunk 512 --mtp 2 --spec-type ngram-cache`), e flags completas no `calibrate`.
- **2026-12-19 07:38–07:55 — Fase 5: Qualificação Final `n=6` (`control-0` vs `final-winner`)**
  - **Build e Testes**: release `lto="thin"` + `agent_probe` compilados; `cpu_moe` `28/28` (1 ignored), `cpu_worker` `10/10`, `calib` `42/42`, `agent` `7/7`, `bash -n` OK, `kernels` CUDA `50 passed` / `0 CUDA failures` (`vulkan_type_matrix` pré-existente FP16 Vulkan).
  - **A/B Intercalado no sistema sintonizado (`control-0` vs `final-winner`, `n=6`, VRAM `3337/3339 MiB`)**:
    - `default`: **`pp512_pf` 185.85 -> 210.75 (`+13.40%`, `6/6`)**, `pp512_dec` 30.88 -> 31.05 (`+0.57%`), **`pp2048_pf` 269.25 -> 326.90 (`+21.41%`, `6/6`)**, **`pp2048_dec` 35.68 -> 37.00 (`+3.71%`, `4/6`)**
    - `code`: **`pp1024_pf` 181.10 -> 241.40 (`+33.30%` `[+30.12%; +39.96%]`, `6/6`)**, `pp1024_dec` 30.82 -> 30.90 (`+0.24%`)
    - `prose`: **`pp1024_pf` 187.28 -> 247.15 (`+31.97%` `[+26.15%; +40.64%]`, `6/6`)**, `pp1024_dec` 29.88 -> 29.70 (`-0.59%`)
  - **Ganho acumulado vs `control-0` inicial da Fase 0 (pré-tuning/kernel)**:
    - `pp512_pf` **176.90 -> 210.75 (`+19.1%`)**, `pp512_dec` **27.10 -> 31.05 (`+14.6%`)**
    - `pp2048_pf` **245.60 -> 326.90 (`+33.1%`)**, `pp2048_dec` **33.15 -> 37.00 (`+11.6%`)**
    - `code`: **`pp1024_pf` 134.85 -> 241.40 (`+79.0%`)**, **`pp1024_dec` 25.60 -> 30.90 (`+20.7%`)** (e **`32.75`** com `--coding`)
    - `prose`: **`pp1024_pf` 175.80 -> 247.15 (`+40.6%`)**, **`pp1024_dec` 24.35 -> 29.70 (`+22.0%`)**
  - **Servidor Ao Vivo & 5 Gates de Aceitação (`127.0.0.1:8080`, `PID 411450`, `--swift --coding`)**:
    1. Load `/v1/models`: OK (`qwen4-devops-ptbr`)
    2. Chat `stop`: OK (`finish_reason='stop'`, 257 tok em 11,39 s)
    3. Reasoning separado: OK (`reasoning_len=562`, `content_len=448`, sem tags vazadas)
    4. `agent_probe --ctx 16384 --fill 75 --reps 2 --budget-probe`: OK (`98,98%` e `99,01%` cached_tokens; TTFT 67,39 s -> 1,54–1,63 s; budget 400 OK)
    5. Decode contínuo >= 30 s: OK (`1600 tok` em `59,74 s` = **`26,78 tok/s` wall**, pico VRAM **`3515 MiB`**, temp max `67°C`, 0 erros)
