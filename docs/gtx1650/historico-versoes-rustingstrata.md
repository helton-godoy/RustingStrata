# Histórico Consolidado das Versões do RustingStrata (Edição Helton — GTX 1650)

Este documento registra a linhagem completa das versões locais do RustingStrata mantidas durante a evolução de desempenho e autonomia na máquina de referência (**Intel Core i5-11300H** 4C/8T com AVX-512/VNNI, **NVIDIA GeForce GTX 1650 Mobile 4 GiB**, **31 GiB RAM DDR4**, armazenamento misto **NVMe + SSD SATA**), agora consolidadas em branches nomeadas no repositório único local e sincronizadas com `https://github.com/helton-godoy/RustingStrata.git`.

---

## 1. Mapa de Branches Preservadas (`origin` = `helton-godoy/RustingStrata`)

| Branch | Commit Head | Base Upstream | Conteúdo e Papel Histórico |
|---|---|---|---|
| `archive/v1-local` | `5af57a32` | `2d7d0ff1` (v1 local) | Primeira linha com ajustes híbridos GTX 1650 (`exp-inkling2/`), servidor chat (`src/chat.rs`), utilitário `tools/workspace_mcp.py`, guias iniciais (`docs/DEVELOPMENT-CLIENTS.md`, `docs/USAGE.md`) e demos HTML (`fighting-game.html`, `tetris.html`). |
| `archive/v1.4.3-local` | `492aa299` | `b2828b7e` (`v1.4.3`) | Ajustes iniciais para Qwen4/GTX 1650 sobre a 1.4.3: primeiros kernels CPU/CUDA locais (`src/cpu_moe.rs`, `src/cpu_worker.rs`, `src/cuda/`), launcher `run-qwen4.sh` e extensões em `src/chat.rs`. |
| `archive/v1.5-e145a23-local` | `feaa8579` | `e145a23` (pós-`v1.4.6`) | Snapshot sobre `e145a23` (Inkling 2 com DSpark, GigaChat4, Kolibri, Raon, HIP, KV em RAM) + módulos locais `src/dev_tools/`, `examples/requant_dspark.rs`, campanha `exp-qwen4/optim/` (configs `00`–`42b`, `ledger.jsonl`, `linux-llm-tune.sh`), além da separação de `$STRATA_MODELS_DIR` via `data_dir_default()` preservada em `feaa8579`. *(Os pesos pesados GGUF de `exp-inkling2-udq4` ficaram fora do Git em `/media/helton/arquivos/models/inkling2-dspark-exp/`.)* |
| `archive/v1.6.1-local` | `738d7137` | `f7375279` (`v1.6.1`) | Snapshot local da 1.6.1 (22 arquivos): ajustes de CPU MoE, kernels CUDA (`kernels.cu`, `mod.rs`), cache de especialistas, prefill em `gpu_model/`, otimizações para Inkling 2 (`forward/{device,pool,worker}.rs`), presets/launchers (`qwen4-gtx1650.preset`, `inkling2-gtx1650.preset`) e patch final de caminhos (`$STRATA_MODELS_DIR` + scripts) preservado em `738d7137`. |
| `feat/qwen4-max-perf-gtx1650` | `a120518c` | `c8fcf101` (pós-`v1.8.6`, ancestral GitHub `1a1df339`) | **118 commits locais** sobre `c8fcf101` (e 206 após `v1.8.6`): otimizações de inferência Marcos 1–3 (`e193e063`, `30ac62bb`, `4cfd12d8`) e autonomia/observabilidade completa em `src/agent/` + `src/agent_jobs/` + WebUI (`7d65c339`, `d9b1f62e`, `62eed7b3`, `d15171da`–`a120518c`). |
| `archive/v1.8.6-helton` | `2dc6e765` | `a120518c` (`feat/qwen4-max-perf-gtx1650`) | Edição **`1.8.6-helton.1`** (+3 commits: `9f078eb2`, `7762fb0c`, `2dc6e765`): adiciona `src/crew.rs`, `STRATA_CUDA_PARALLEL_UPLOAD`, fix Vulkan `NVIDIA_PROPRIETARY`, `examples/dev_mcp.rs` + `examples/dev_tools/*`, perfis `deploy/helton/profiles/`, unidades systemd e relatórios em `docs/gtx1650/`. Executável preservado em `~/.local/lib/rustingstrata/1.8.6-helton.1/` para rollback. |
| `publish/sanitized` | `1921cdfe` | `c8fcf101` | Branch sanitizada de publicação preservada exatamente como estava no `origin` do GitHub (31 commits após `c8fcf101`, incluindo validação Turbo Racer). |
| `main` | `d4874de9` | `RustingStudio/RustingStrata` (`upstream/main`) | Espelho limpo do upstream pós-`v1.9.1` (346 commits após `v1.9.1`, avançando sobre `ac53d84a` até `d4874de9` `#677`), com `gpu_arena`, `--kv-stream`, pools segmentados, streaming de pesos, Metal/Vulkan/HIP, Mellum e PR #682/#703. |
| **`helton/1.9.1-gtx1650`** *(ativa)* | *(HEAD)* | `d4874de9` (`main`) | **Edição consolidada atual (`1.9.1-helton.2`)**: porte completo e reconciliado de desempenho GTX 1650 + agente autônomo + `dev_mcp` sobre `d4874de9`, otimizações `kaiLLM`, suporte padrão ao `QUASAR-Q4_K_M` no NVMe sem symlinks e referência `ukisai Swift-IQ4_XS` via `--ple`. |

---

## 2. Evolução Técnica por Versão Local

### 2.1 Linha inicial (`archive/v1-local` → `archive/v1.4.3-local` → `archive/v1.5-e145a23-local` → `archive/v1.6.1-local`)
- **Desempenho e memória:** experimentos sistemáticos em 4 núcleos físicos Tiger Lake + 4 GiB VRAM (`exp-qwen4/optim/` configs `00`–`42b`), controle de threads (`phys4`), chunks de prefill, MTP/suffix, cache de especialistas e caminhos iniciais de KV na RAM; suporte dedicado a **Inkling 2 Mini** + drafts DSpark (`examples/requant_dspark.rs`) e coleta de dados de calibração.
- **Infraestrutura local:** introdução antecipada do servidor de desenvolvimento em `src/dev_tools/`, adaptação dos scripts de execução e separação explícita do diretório de modelos (`$STRATA_MODELS_DIR`) dos dados persistentes em `~/.local/share/rusting_strata`.

### 2.2 Linha `1.8.6` (`feat/qwen4-max-perf-gtx1650` → `archive/v1.8.6-helton` / `1.8.6-helton.1`)
- **Motor e hardware GTX 1650 / i5-11300H:**
  - `trim_context_limits` automático para GPUs `<= 6 GiB`, `PinMode` (`physical-all`, `dedicated-host`, `pcores`, `pcores-smt`, `off`), suporte a THP, kernel CUDA `deltanet_strided`, caminhos `QR<2>/<20>` em `fp16_moe`, kernels `avx512`/`iq4xs_x8`/`q4k_x8`, `io_uring_direct` + cache CLOCK de PLE (`--ple-cache-mib`), `bus_router` e T-MAC `--cold-lut` (desqualificado na prática para `Swift-IQ4_XS` em 31 GiB RAM).
  - Fix Vulkan (`f871042d`) para evitar família compute-only no driver proprietário NVIDIA e toggle `STRATA_CUDA_PARALLEL_UPLOAD` (`src/crew.rs`).
- **Agente autônomo e tooling:**
  - Planejador DAG, `repomap`, memória BM25, compactação em 4 estágios, fila persistente (`src/agent_jobs*`), recuperação após reinício/queda, timeline paginada de atividades, `/api/count_tokens`, `/api/project-root`, `/api/project/provision`, `examples/dev_mcp.rs` (padrão `readonly` com `PathGuard`), `agent_probe` e integração completa com OpenCode / Auto-Claude / MetaGPT.

### 2.3 Linha atual (`helton/1.9.1-gtx1650`: `1.9.1-helton.1` → `1.9.1-helton.2`)
1. **Consolidação sobre `d4874de9` (`1.9.1-helton.1`, commits `3216a532`–`9f152fb2`):**
   - Portados e reconciliados todos os subsistemas locais de CPU, CUDA, `io_uring_direct` + PLE (PR #682), Vulkan (`dp_tile` alinhado ao `--kv-stream`), agente autônomo (fila persistente, `ExecMode::Auto` fail-closed com `bwrap`, WebUI mesclada com PR #703), `dev_mcp`, launchers e 11 `.preset` + systemd.
   - Em A/B pareado contra a `1.8.6-helton.1`, a `1.9.1-helton.1` lossless (`swift-atual.preset`: `ctx=49152`, `kv=q8 --kv-stream --kv-resident-mib 128`, `--prefill-cpu`, `STRATA_CUDA_PARALLEL_UPLOAD=0`, `STRATA_PRELOAD=0`) obteve **`+29,37%` em `pf_512`**, **`+16,25%` em `tg_512`**, **`+20,55%` em `pf_2048`**, **`+4,85%` em `tg_2048`**, VRAM de pico menor (`3.314 MiB` vs `3.348 MiB`), `swap_out = 0` e paridade lossless bit-exata (`max |dlogit| = 0.0`, `mean KLD = 0.0`).
2. **Otimizações `kaiLLM` (`1.9.1-helton.2`, commit `c9ffc216`):**
   - `auto_ple_tile` / `tight_ple`: fatiamento automático sem perdas dos temporários PLE (`pk..pv`) dentro da folga do slab em VRAM apertada CUDA (`PLE tiled in 224 rows a slice`).
   - `saved_on_host` (`STRATA_SAVED_HOST`): alocação pinned no host do estado DeltaNet salvo único (`DeviceLedger::host_pinned`).
   - `gdn_deferred` (`STRATA_GDN_DEFERRED`): verificação especulativa DeltaNet diferida de 1 slot com guarda `nsnap_arg = if save_snap { ns } else { 0 }`.
   - Gate `STRATA_CUDA_MULTIROW` (`0..3`) integrado à chave de cache `.cubin`.
3. **Padronização `QUASAR-Q4_K_M` + NVMe sem symlinks (`6211b597` e commits atuais):**
   - Migração dos clientes locais e systemd para **`Swift-Qwen4-35B-A3B-QUASAR-Q4_K_M-00001-of-00002.gguf`** com a tabela n-gram (`00002-of-00002.gguf`, `IQ4_NL`, `10,73 GiB`) e a referência **`ukisai Swift-IQ4_XS`** exclusivamente no NVMe (`/home/helton/models/`), **zero symlinks**, leitura sob demanda do SSD NVMe (`STRATA_PRELOAD=0`, `STRATA_PRELOAD_PLE=0`, `STRATA_DIRECT_ROWS=0`, `--ple-cache-mib 256`, `MemorySwapMax=0`) e compartilhamento nativo da tabela n-gram com o `IQ4_XS` via `ple = ...` / `--ple` (`swift-iq4xs-ref.preset`).
   - Modelos sem tabela n-gram (`Tiel-Coder`, `Qwen3.5-2B/4B`, `S5-nano`, `openset-llm`, `Inkling-2-Mini`) permanecem na SATA (`/media/helton/arquivos/models/`) referenciados por caminho real direto.

---

## 3. Política de Preservação Pós-Sincronização

- **Repositório local único:** `/media/helton/arquivos/inference_engine/RustingStrata-1.9.1-Helton` (branch ativa `helton/1.9.1-gtx1650`, com todas as branches históricas e upstream acessíveis no mesmo `.git` e espelhadas no GitHub em `https://github.com/helton-godoy/RustingStrata.git`).
- **Rollbacks preservados fora do Git:**
  - Binários: `~/.local/lib/rustingstrata/{1.8.6-helton.1,1.9.1-helton.1,1.9.1-helton.2}/`.
  - Pacote de evidências históricas e patches antigos: `/media/helton/arquivos/RustingStrata-arquivo-2026-12-30.tfk785/`.
