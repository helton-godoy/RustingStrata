# Consolidação e Qualificação — RustingStrata `1.9.1-helton.1` na GTX 1650

Relatório técnico da consolidação dos recursos locais da edição Helton (`1.8.6-helton.1`, branch `helton/implantacao-gtx1650`, commit `9f078eb2`) sobre a linha atual do `RustingStudio/RustingStrata` pós-`1.9.1` (`d4874de9291f436185b0b6a2301eca752c72305a`), executada no repositório `/media/helton/arquivos/inference_engine/RustingStrata-1.9.1-Helton` (branch `helton/1.9.1-gtx1650`).

## 1. Resumo Executivo e Decisão de Virada

- **Base upstream:** `d4874de9291f436185b0b6a2301eca752c72305a` (`origin/main`, pós-tag `1.9.1`).
- **Versão consolidada:** `1.9.1-helton.1` (compilada com `RUSTFLAGS="-C target-cpu=native"` na SATA para o Intel Core i5-11300H + GTX 1650 Mobile 4 GiB + 31 GiB RAM).
- **Veredito em produção (`rustingstrata-swift.service`, `127.0.0.1:8080`):** **Aprovado e promovido** com o perfil lossless **`swift-atual.preset`** (`ctx=49152`, `kv=q8`, `--kv-stream --kv-resident-mib 128`, `--prefill-cpu`, `--pin-mode physical-all`, `--ple-cache-mib 256`, `MTP 1/suffix`, **sem `--dense-requant`**) + `STRATA_CUDA_PARALLEL_UPLOAD=0` e proteções de memória do `99-helton.conf`.
  - No A/B intercalado contra o serviço ativo anterior (`1.8.6-helton.1` com `q5_0+head` e `kv-host=all`), a `1.9.1-helton.1` lossless entregou **`+29,37%` em `pf_512`**, **`+16,25%` em `tg_512`**, **`+20,55%` em `pf_2048`**, **`+4,85%` em `tg_2048`**, menor pico de VRAM (`3.314` vs `3.348 MiB`; e `3.354` vs `3.478 MiB` no servidor HTTP em contexto longo), startup **`5,02 s` vs `7,20 s`**, **`swap_out = 0`** no A/B (`n=6`) e **paridade bit-exata** (`max |dlogit| = 0.000000e+00`, `mean KLD = 0.000000e+00`) com o upstream quando com mesmos residentes.

## 2. Matriz de Porte por Componente (P0–P3)

| Etapa | Escopo portado e reconciliado com a 1.9.1 | Commits |
|---|---|---|
| **P0** | Branch `helton/1.9.1-gtx1650` sobre `d4874de9`, compilação em `/media/helton/arquivos/inference_engine/builds/strata-1.9.1-helton/`, sondas de teto (`hw_ceiling_probe`: 4C pinned `32,85 GB/s`, CUDA D2D `174,66 GB/s`, PCIe H2D/D2H `2,98/3,27 GB/s`) e baselines `1.8.6-helton.1` vs `d4874de9`. Preservação intacta de `~/.local/lib/rustingstrata/1.8.6-helton.1/`. | `THEORY.md`, `PLAN.md` |
| **P1a** | `trim_context_limits` automático para GPUs `<= 6 GiB`, kernel CUDA `deltanet_strided`, `QR<2>/<20>` em `fp16_moe`, controle de THP (`hugepage`/`no_hugepage`), `PinMode` (`physical-all`, `dedicated-host`, `pcores`, `pcores-smt`, `off`), `header_hash`/STRP adaptativo e correção de `set_kv_env_for`. | `3216a532` |
| **P1b** | Roteador de barramento `bus_router` (estritamente **opt-in** via `STRATA_BUS_ROUTER=1`), toggle `STRATA_CUDA_PARALLEL_UPLOAD` e kernels AVX-512VL `iq4xs_x8`/`q4k_x8`. | `b2aaa97a` |
| **P1c** | `io_uring_direct`, `--ple-cache-mib`, prefetcher PLE reconciliado ao invariante de cache único do PR #682. | `f80d0927` |
| **P1d** | Fix Vulkan `!coop && dp_tile` no `kv_runtime` (`dp_tile` desabilitado somente com `kv_stream::enabled()`, `STRATA_VK_DP_OLD=1` sob `LOCK` no helper de testes + teste de regressão `attn_prefill_m_paged_runs_when_dp_tile_enabled`), `--dense-requant` / `--head-host` opt-in e T-MAC `--cold-lut` opt-in. | `443d928a`, `3e0d2e7b` |
| **P2** | Subsistema autônomo (`src/agent/*`, `src/agent_jobs.rs`, `src/agent_jobs/*`), fila persistente, hardening de `src/sandbox.rs` + `src/chats.rs` (`0o600` + `sync_all`, `/api/project-root`, `/api/project/provision`), merge triplo de `src/web/index.html` preservando PR #703, e correção fail-closed em `ExecMode::Auto` (recusa fallback sem sandbox se `bwrap` falhar). Sem colisão com `src/crew.rs` (apenas helper paralelo `strata-copy-*`). | `6e591ab9` |
| **P3** | `examples/dev_mcp.rs` + `dev_tools/*` (`DevPolicy::ReadOnly` padrão, `PathGuard` estrito, bloqueio de `.env`/`.git/config\|hooks\|credentials`/`.strata-dev`, zero ferramentas de administração/troca de modelo), teste de interoperabilidade JSON-RPC `tests/dev_mcp_interop.rs`, `requant_dspark`, `agent_probe`, perfis `examples/opencode/` e `auto-claude/`, launchers (`tools/helton.sh`, `run-qwen4-optimized.sh`, `run_qwen4.py`, `launcher_preferences.py`, `opencode_continuity.py`), 11 `.preset` + systemd drops sob `deploy/helton/` e bump para `1.9.1-helton.1`. | `b9bec0a8` |

## 3. Recursos Opt-In, Trade-Offs e Opções Descartadas na GTX 1650

| Opção | Decisão na GTX 1650 | Evidência medida |
|---|---|---|
| `STRATA_CUDA_PARALLEL_UPLOAD=0` | **Ativo no serviço e presets** (default upstream `1` mantido no binário) | Em CPU 4C (`physical-all`), desativar `crew::copy` paralelo durante upload elimina contenção de memória: `+4,54%` em `pf_512` (16k) e `+1,89%` em `pf_2048` (49k). |
| `STRATA_PRELOAD=0`, `STRATA_COLD_KEEP=1`, `STRATA_NO_PAGEOUT=1` | **Ativo em `99-helton.conf` e `rustingstrata-perfil@.service`** | Evita preload em background de `19,6 GiB` (`Swift-IQ4_XS`) competir com desktop/IDE em 31 GiB RAM: eliminou pico de `swap_out=349.586` págs (`t6`) para `swap_out=0` no A/B `n=6`. |
| `--dense-requant q5_0+head` | **Estritamente opt-in** (`swift-atual-q5head-optin.preset`) | Eleva `tg` para ~`36,8–37,4 tok/s` (358 vs 133 especialistas na GPU), porém introduz perda mensurada (`mean KLD = 4,20e-2 nats`, `top1 = 90,62%`, `top5 = 87,50%` vs lossless). Mantido fora do perfil ativo padrão. |
| `STRATA_BUS_ROUTER=1` | **Desligado** (opt-in) | A/B em 16k neutro/levemente negativo (`-0,12%` a `-0,75%`). |
| `STRATA_DIRECT_ROWS=1` | **Desligado** (`0`) | A/B em 49k mostrou `-0,91%` prefill / `-2,37%` decode vs `0`. |
| `--head-host` | **Descartado** neste hardware | Degrada decode em `-70,4%` (`31,8 -> 9,4 tok/s`) por tráfego PCIe 3.0 x4. |
| `--cold-lut` (T-MAC) | **Desqualificado** para `Swift-IQ4_XS` em 31 GiB RAM | LUTs descompactadas dos ~19,5 GiB frios estouram 31 GiB RAM (`17.343.032` páginas de `swap_out`, `-90%` em velocidade). |

## 4. Paridade Lossless e Testes Automatizados

### 4.1 Paridade de logits (`score --full-logits`, 64 posições, `vocab=248.320`, `nonfinite=0`)
- **`16k_trim0_same_residency`** (`upstream` 310 exp vs `1.9.1` com `STRATA_CUDA_TRIM_STACK=0 STRATA_FIXED_EXPERTS=1`, 310 exp): `max |dlogit| = 0.000000e+00`, `mean KLD = 0.000000e+00`, `top1 = 100.00%`, `top5 = 100.00%`.
- **`49k_kvstream128_fixed`** (`upstream` 230 exp vs `1.9.1` `--kv-stream --kv-resident-mib 128 --ple-cache-mib 256 PAR_UPLOAD=0 FIXED=1`, 230 exp): `max |dlogit| = 0.000000e+00`, `mean KLD = 0.000000e+00`, `top1 = 100.00%`, `top5 = 100.00%`, `generate diff` vazio.
- **`49k_kvstream128_adapt`** (STRP adaptativo 27,0% hit vs fixo 2,5% hit, 230 exp): `mean KLD = 5.874e-3`, `top1 = 100.00%`, `top5 = 91.56%`.

### 4.2 Suítes offline e clean-GPU
- **Offline (versão `1.9.1-helton.1`):** `--lib -- chats sandbox` (`15/15`), `--bin rustingstrata` (`192/192` + `1 ignored` live), `--test agent` (`10/10`), `--test quant` (`28/28`), `--test serve` (`74/74`), `--example dev_mcp` (`16/16`), `--test dev_mcp_interop` (`2/2`), `--example agent_probe` (`3/3`), `node --test tests/web_continuity.test.cjs` (`22/22`), `unittest` Python (`test_launcher_preferences.py` + `test_opencode_continuity.py`: `14 ok`, `1 skipped` live).
- **Clean-GPU (P1d, GTX 1650):** CUDA (`deltanet_chunk_matches_steps` `1/1`, `gpu_model_paged` `6/6`, `kv_paged_attn` `8/8`, `kv_runtime` `9/9`) e Vulkan sem `STRATA_VK_DP_OLD` no chamador (`kv_paged` `5/5`, `kv_paged_attn` `9/9`, `kv_runtime` `9/9`, `gpu_model_paged` `6/6` com `max |dlogit|=0.000000`, `vulkan_split_kv` com `STRATA_VK_TURBO=1` `5/5`, `vulkan::tests` `42/42`).

## 5. Resultados da Qualificação Final no Hardware (P4)

### 5.1 Benchmarks A/B Intercalados (`ab_bench.py`, `pp=512,2048`, `tg=128`, `--prompt code_1k`)

| Experimento | Controle (`1.8.6-helton.1`) | Candidato (`1.9.1-helton.1`) | `pf_512` | `tg_512` | `pf_2048` | `tg_2048` | Pico VRAM / Swap |
|---|---|---|---|---|---|---|---|
| `p4-swift-atual-lossless-env` (`n=6`) | `swift-atual` (`q5_0+head`, `kv-host=all`) | `swift-atual` (**lossless**, `--kv-stream 128`) | `178,4 -> 230,8` (**+29,37%**, 6/6) | `24,0 -> 27,9` (**+16,25%**, 6/6) | `245,2 -> 295,6` (**+20,55%**, 6/6) | `26,8 -> 28,1` (**+4,85%**, 4/6) | `3348 -> 3314 MiB` / **`0` -> `0` págs** |
| `p4-swift-16k` (`n=4`) | `swift-16k` (res=390) | `swift-16k` (res=320) | `107,9 -> 114,6` (**+6,21%**, 4/4) | `25,1 -> 24,5` (`-2,59%`, 0/4) | `164,6 -> 169,1` (**+2,73%**, 4/4) | `26,8 -> 26,3` (`-2,05%`, 0/4) | `3330 -> 3332 MiB` / `0` -> `0` págs |
| `p4-swift-32k` (`n=4`, `IQ2_S`) | `swift-32k` (res=781, 2371 MB estado) | `swift-32k` (res=680, 2474 MB estado) | `155,4 -> 159,5` (**+2,64%**, 3/4) | `20,3 -> 19,2` (`-5,67%`, 0/4) | `220,3 -> 225,9` (**+2,54%**, 4/4) | `20,6 -> 19,7` (`-4,37%`, 0/4) | `3330 -> 3332 MiB` / `0` -> `33` págs |
| `p4-swift-256k-exp-kvstream` (`single`, `tg=64`) | — | `swift-256k-exp` (`--kv-stream 64`) | `151,3` | `13,6` | `217,8` | `16,8` | `3310 MiB` / `1552` págs (~6 MiB) |

> **Nota sobre `swift-256k-experimental` e `swift-32k`:** em `1.9.1`, pesos+estado ocupam `+103 MiB` adicionais frente à `1.8.6`. Em `swift-32k` (`IQ2_S`), isso reduz especialistas residentes de 781 para 680 (`-4,4%` em decode, mantendo ganho em prefill e 99,64% de reuso em 24k tokens). Já `ctx=262144, kv=q2` sem `--kv-stream` falha por OOM ao carregar dentro de `--vram-margin 384`; o perfil `swift-256k-experimental.preset` foi atualizado com `kv-stream = true` + `kv-resident-mib = 64` e segue marcado como estritamente experimental.

### 5.2 Servidor ao Vivo (`127.0.0.1:18084`), Contexto Longo e Agente Autônomo E2E
- **Startup e streaming (`swift-atual`, `99-helton.conf` env):**
  - Startup até `/health` + `/v1/models`: **`5,022 s`** na `1.9.1-helton.1` vs `7,195 s` na `1.8.6-helton.1` (`-30,2%`).
  - Pico de VRAM no ciclo completo: **`3.354 MiB`** (`max_temp 70 °C`) vs `3.478 MiB` na `1.8.6` (`-124 MiB`); pico de RSS `21.716,7 MiB` vs `19.463,7 MiB` (`swap_out=856` págs ≈ 3,3 MiB ao longo de ~8 min de estresse contínuo junto ao desktop).
  - Prompts (`temp=0, reasoning_effort=off`): `short_ok` TTFT `1,074 -> 0,828 s`; `ptbr_kv` `23,44 -> 26,25 tok/s`; `code_1k` TTFT `3,306 -> 3,063 s`, prefill `168,27 -> 185,87 tok/s`, decode `17,76 -> 25,12 tok/s`.
- **Contrato OpenCode (`tests/opencode_e2e.py`):** **PASS** (streaming PT-BR multi-chunk + round-trip `tool_calls`).
- **Recuperação em contexto longo + orçamento (`agent_probe`):**
  - `swift-atual` (`49152`): `50%` (24.431 tok) **PASS** (`99,48%` reuso, `222,3 pp/s`); `80%` (39.119 tok) **PASS** (`99,68%` reuso, `197,6 pp/s`); `--budget-probe` (`48.906/49.152`) HTTP 400 **PASS**.
  - `swift-16k` (`16384`): `75%` + `--budget-probe` **PASS** (`99,28%` reuso, pico `3.394 MiB`).
  - `swift-32k` (`32768`, `IQ2_S`): `75%` + `--budget-probe` **PASS** (`99,64%` reuso, pico `3.394 MiB`).
- **Fluxo autônomo E2E (`cand_191_swift_atual`, `e2e_swap_out_pages = 0`):**
  - CLI `agent` (`--exec-mode auto` com `bwrap`): parada em `--max-steps 1` gravou checkpoint `p4resume.json`/`p4resume.lock`; retomada via `--resume` concluiu (`rc=0`), corrigiu `calc.py`, passou `python3 -m unittest test_calc.py` e deixou `git diff` limpo.
  - `POST /api/mcp/call` (`dev_mcp --dev-policy safe`): `history(action="diff")` retornou o diff e `code_read("../etc/passwd")` foi bloqueado (`is_error=true`).
  - Fila persistente (`POST /api/project` + `POST /api/agent/jobs` `p4job01`): concluiu em `completed` com 3/3 etapas `done`, 71 eventos, `"Verificação do harness: 1 testes aprovados"` e `git diff` revisável.

## 6. Layout em Disco e Procedimento de Rollback

- **Binários ativos:** `/home/helton/.local/lib/rustingstrata/1.9.1-helton.1/{rustingstrata,dev_mcp,requant_dspark,agent_probe}` com symlink `~/.local/bin/rustingstrata`.
- **Artefatos de build e qualificação (SATA):** `/media/helton/arquivos/inference_engine/builds/strata-1.9.1-helton/{target,tmp,bin,qualificacao}`.
- **Rollback preservado:** `~/.local/lib/rustingstrata/1.8.6-helton.1/` (SHA-256 intactos) + backup systemd em `~/.local/lib/rustingstrata/rollback-1.8.6-systemd/` + checkout `/media/helton/arquivos/inference_engine/RustingStrata-Helton`.
- **Comandos de rollback imediato:**
  ```sh
  cp ~/.local/lib/rustingstrata/rollback-1.8.6-systemd/99-helton.conf \
     ~/.config/systemd/user/rustingstrata-swift.service.d/99-helton.conf
  cp ~/.local/lib/rustingstrata/rollback-1.8.6-systemd/rustingstrata-perfil@.service \
     ~/.config/systemd/user/rustingstrata-perfil@.service
  ln -sfn ~/.local/lib/rustingstrata/1.8.6-helton.1/rustingstrata ~/.local/bin/rustingstrata
  systemctl --user daemon-reload && systemctl --user restart rustingstrata-swift.service
  ```

## 7. Auditoria `kaiLLM`, Otimizações `1.9.1-helton.2`, Limpeza Qwen4 e Avaliação QUASAR

- **Otimizações portadas do `kaiLLM` (`1.9.1-helton.2` staged na SATA):**
  1. `auto_ple_tile` / `tight_ple` (`src/gpu_model/prefill.rs`, `src/gpu_model.rs`): fatiamento automático sem perdas dos temporários PLE (`pk..pv`) dentro da folga existente do slab de mixer/FFN em cenários de VRAM apertada no CUDA (`tight_vram && gpu.name() == "cuda"`), respeitando override `STRATA_PLE_TILE`.
  2. `saved_on_host` (`STRATA_SAVED_HOST`, `src/gpu_model.rs`): aloca o estado DeltaNet salvo (`saved`) de slot único em memória pinned do host (`gpu.host_buf()`) quando `tight_vram` e `!uma`, contabilizando em `DeviceLedger::host_pinned` em vez de `SavedState` em VRAM.
  3. `gdn_deferred` (`STRATA_GDN_DEFERRED`, `src/backend.rs`, `src/cuda/kernels.cu`, `src/cuda/mod.rs`, `src/gpu_model.rs`, `src/gpu_model/prefill.rs`): modo diferido de 1 slot na verificação especulativa DeltaNet (`snap_stride == 0 && nsnap > 0 && T > 1`), eliminando os checkpoints intermediários do estado recorrente em VRAM (`ss_len = 1` float) e reexecutando apenas os tokens aceitos em `rollback`/`flush_gdn_pending`. Inclui guarda defensivo `nsnap_arg = if save_snap { ns } else { 0 }`.
  4. `STRATA_CUDA_MULTIROW` (`0..3`, default `0`, `src/cuda/mod.rs`, `src/cuda/kernels.cu`): gate de leitura multi-row por warp nos kernels GEMV/MoE integrado à chave de cache `.cubin` (`Tune`).
- **Status de verificação até o momento:**
  - **Build e testes offline na versão final (CPU):** `cargo build --release --bin rustingstrata --example dev_mcp --example agent_probe` concluído sem warnings (binários em `/media/helton/arquivos/inference_engine/builds/strata-1.9.1-helton/bin/`). Passaram `3/3` unitários `--lib` (`auto_ple_tile`, `saved_on_host_and_gdn_deferred`, `full_source_variants_have_distinct_cubin_cache_keys`) e `114/114` testes de integração (`agent` 10, `dev_mcp_interop` 2, `quant` 28, `serve` 74).
  - **Testes em GPU executados antes das correções defensivas e do bloqueio do driver:** passaram `ple_tiled_matches_untiled_bits` (CUDA+Vulkan), `deltanet_chunk_matches_steps` (CUDA+Vulkan), `deltanet_deferred_matches_steps` (CUDA), `rollback_matches_step` (CUDA+Vulkan, `max |dlogit| 0.0000`) e `verify_matches_steps` (CUDA+Vulkan, `max |dlogit| 0.0000`). Em `prefill_cached_reuses_history`, CUDA passou (`2246 MiB`, `510/10240` experts) e Vulkan sofreu `SIGBUS` pós-carga; logo depois, `1.9.1-helton.1 score` (`PID 529707`) e `timeout 5 nvidia-smi` expiraram (`rc=124`), motivando parada de segurança de todos os testes em GPU e o gating `tight_ple` exclusivo para CUDA.
  - **Pendente pós-recuperação do driver `nvidia_rs`:** revalidar `prefill_cached_reuses_history` (CUDA+Vulkan), executar `score --full-logits` (64 posições, `STRATA_PRELOAD=0 --prefill-cpu`), rodar `ab_bench.py` com `configs/cand-1.9.1-helton2-base.json` e só promover para `~/.local/lib/rustingstrata/1.9.1-helton.2/` se vencer com segurança a `1.9.1-helton.1` ativa.
- **Limpeza Qwen4 e seleção `QUASAR-QAT` (`i5-11300H` + `GTX 1650 sm_75`):**
  - Removidas variações Qwen4 `< 4 bits` (`IQ2_S`, stale HuggingFace `GSQ-RCO`/`unsloth`, configs/caches associados), liberando `+14 GiB` no `/home` (`29G` livres, `85%` de uso; `/media/helton/arquivos` com `25G` livres, `89%`) e preservando o `Swift-Qwen4-35B-A3B-IQ4_XS` ativo.
  - Alternativa recomendada no repositório `QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF`: **`QUASAR-Q4_K_M`** (`20,06 GiB` shard 1, `2.213,7 MiB` densos em VRAM, apenas `119,0 MiB` em `BF16`, experts médios de `1,750 MiB`), compatível nativamente com CUDA `__dp4a` + CPU `AVX2`/`AVX-512VNNI` e com reuso direto do shard 2 `per_layer_token_embd.weight` (`IQ4_NL`) já existente via `--ple` (`-10,73 GiB` de download/disco).

