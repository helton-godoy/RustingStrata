# Agente autônomo local em Rust (`rustingstrata agent`) — Guia técnico e GTX 1650

Este documento descreve a arquitetura nativa em Rust do subcomando `rustingstrata agent`, analisa os limites práticos da janela de contexto para programação contínua na bancada alvo (**Intel Core i5-11300H**, **NVIDIA GTX 1650 Mobile 4 GiB**, **Intel Iris Xe**, **32 GiB DDR4-3200**, **256 GiB NVMe** em **Debian / Deepin / Ubuntu**) e detalha o fluxo de calibração e tuning de sistema.

---

## 1. Arquitetura nativa em Rust (`src/agent/`)

O runtime de agente foi construído diretamente dentro do binário `rustingstrata` sem adicionar dependências ao `Cargo.toml`, preservando builds `--offline --locked` e pegada mínima de memória:

| Módulo | Responsabilidade | Mecanismos principais |
| --- | --- | --- |
| [`src/agent/mod.rs`](../src/agent/mod.rs) | Orquestrador principal (`Cmd::Agent`) | Auto-descoberta em `GET /v1/models`, presets de sampling (`--sampling qwen\|control\|swift`), controle de raciocínio (`--effort high\|medium\|low\|off\|auto`, padrão estável `high` em `qwen`/`swift` para máximo reúso de prefixo KV), `preserve_thinking: true`, captura de `reasoning_content`, parser OpenAI `tool_calls` + fallback `<tool_call>` XML e JSON, loop guard (`identical_streak`), fallback de truncamento (`finish_reason == "length"`), auto-handoff (`--max-handoffs`), modo `--interactive`, recovery pós-crash (`pending_external` → `uncertain_ops`) e gravação privada `0600`. |
| [`src/agent/plan.rs`](../src/agent/plan.rs) | Planejador DAG e reflexão (`Plan`) | Até 24 etapas (`explore`, `plan`, `implement`, `verify`, `review`), detecção de ciclos via algoritmo de Kahn, *evidence gating* (etapa `done` exige IDs válidos em `evidence`), portão pós-edição no `finish` exigindo verificação bem-sucedida após a última escrita, crítica *Reflexion* (`plan_reflect`), seleção de esforço adaptativo (`recommended_effort` em `--effort auto`) e *Plan-Anchored Compaction digests* (níveis 0/1/2). |
| [`src/agent/memory.rs`](../src/agent/memory.rs) | Memória em 3 camadas e busca BM25 | Camada de trabalho (`WorkingMemory`), episódica limitada (`MAX_EPISODIC = 128`) e factual persistente (`ProjectMemory`, `MAX_PROJECT_FACTS = 256`) + arquivo de evidências (`256`). Tokenizador code-aware (`camelCase`, `snake_case`, caminhos), hash FNV-1a para marcar fatos obsoletos (`[stale: file changed]`), escrita atômica `0600` e ponte bidirecional com `.opencode/continuity.md`. |
| [`src/agent/compact.rs`](../src/agent/compact.rs) | Compactação KV-friendly em 4 estágios | **Estágio 0:** histórico estritamente *append-only* (`initial_context` no turno 0 e `<runtime_state>` embutido no fechamento de cada turno, preservando `reasoning_content` e prefixo byte-idêntico). **Estágio 1:** poda de saídas e rodapés antigos fora da janela recente (`keep_recent_turns = 4`). **Estágio 2:** sumarização semântica via LLM ancorada no plano, com fallback extrativo determinístico se o servidor falhar. **Estágio 3:** corte de emergência e sinalização `needs_handoff`. |
| [`src/agent/repomap.rs`](../src/agent/repomap.rs) | Mapa estrutural multi-linguagem | Extração pura em Rust (Git-aware) de símbolos em Rust, Python, JS/TS, Go, C/C++/CUDA e Shell, com ranqueamento por referências cruzadas dentro de orçamento configurável (`max_chars`). |
| [`src/agent/tools.rs`](../src/agent/tools.rs) | Suite de ferramentas e ponte MCP | Navegação/FS (`list_dir`, `read_file`, `write_file`, `edit_file` atômico multi-hunk, `delete_or_move`, `search_files`, `repo_map`), Git e worktrees (`git_inspect`, `worktree_manage`, `git_commit` opt-in, `git_rollback` para `list_checkpoints`/`restore_file`/`revert_commit`), revisão interna (`review_work`), execução OS (`run_cmd` com `--exec-mode auto\|bwrap\|local\|docker\|off` e caches persistentes `CARGO_TARGET_DIR`/`PIP_CACHE_DIR`/`npm_config_cache`), serviços web (`web_service` com limpeza automática em `Drop` + `http_request`), pesquisa web (`web_search` SearXNG/DDG + `web_fetch` com bloqueio SSRF) e ponte `mcp__*` via `--mcp`. |

Além disso, [`src/main.rs`](../src/main.rs) fornece `POST /v1/chat/count_tokens` usando a mesma função `rendered_input(...)` do endpoint `/v1/chat/completions`, garantindo paridade exata de contagem entre preflight do agente e execução do servidor. Consulte também [`docs/HARNESS.md`](HARNESS.md) para o fluxo autônomo completo (`file_contracts`, `review_work`, `--auto-checkpoint`, `--max-handoffs 12` e WebUI `auto_continue`).

---

## 2. Análise prática da janela de contexto em uso contínuo

Os limites efetivos do agente combinam o teto de VRAM da GTX 1650 (4 GiB físicos, ≈ 3,6–3,7 GiB livres com desktop ativo), o uso de RAM pelo modelo (~31,7 GB no Qwen4-35B-A3B em dois shards), a reserva de saída (`--max-tokens 3072`, `--min-output-tokens 3072`) e a política de compactação do `CompactionConfig` (`trigger_pct = 72%`, `target_pct = 45%`, `safety_margin = max(256, ctx / 20)`).

Formulações no código ([`src/agent/compact.rs`](../src/agent/compact.rs)):

- `hard_limit = effective_ctx - (max_tokens + max(256, effective_ctx / 20))`
- `trigger = min(effective_ctx * 72 / 100, hard_limit)`
- `target = min(effective_ctx * 45 / 100, hard_limit)`

### 2.1 Trade-offs por tamanho de janela (`--max-tokens 3072`)

| Janela (`--ctx`) | Posicionamento de KV e modo | Memória extra de KV | `hard_limit` (tokens) | Gatilho 72% / Alvo 45% | Avaliação prática em uso contínuo |
| ---: | --- | --- | ---: | --- | --- |
| **8.192** | VRAM (`--kv q5`, `--vram-margin 384`) | Baixa (VRAM) | 4.711 | 4.711 / 3.686 | Muito seguro em VRAM e RAM, mas compacta com frequência alta (~1.000 tokens de trabalho úteis entre alvo e gatilho). Bom para tarefas curtas. |
| **16.384** *(padrão)* | VRAM (`--kv q5`, `--vram-margin 384`) | ~0,34 GiB VRAM (Q5) | **12.493** | **11.796 / 7.372** | **Melhor equilíbrio padrão** na GTX 1650: mantém ~840+ especialistas na GPU sem depender do barramento PCIe para KV e oferece ~4,4 mil tokens úteis por ciclo. |
| **24.576** | Host RAM (`--long-ctx`: `STRATA_KV_HOST=all --kv f16 --kv-block-cache-mib 64`) | ~1,92 GiB RAM (~80 KiB/tok F16) | **20.276** | **17.694 / 11.059** | Boa expansão para refatorações multi-arquivo. Reduz ~40 slots de especialistas para o cache QSA de 64 MiB e exige monitorar troca em disco (`si`/`so`). |
| **32.768** *(teto prático)* | Host RAM (`--long-ctx`) | ~2,56 GiB RAM F16 | **28.058** | **23.592 / 14.745** | **Teto recomendável** após aprovação no sweep (`tools/agent-context-sweep.sh`). Acima deste ponto, prefill e pressão de page-cache crescem com risco de paginação. |
| **65.536+** *(desaconselhado)* | Host RAM (`--long-ctx`) | ~5,12+ GiB RAM F16 | 59.208 | 47.185 / 29.491 | Inadequado para uso contínuo com 32 GiB de RAM e modelo de ~31,7 GB: compete com o page cache dos shards e tende a gerar thrashing de NVMe. |

### 2.2 Riscos ao se aproximar do limite superior

1. **Falha de compactação sob teto cheio:** se a sumarização via LLM falhar por estouro de contexto ou erro HTTP no servidor, o agente ainda evita interrupção brusca usando `deterministic_summary(...)` no Estágio 2 e `needs_handoff` no Estágio 3 (salvando checkpoint e iniciando nova sessão limpa). O risco residual ocorre apenas se tarefa + plano + sistema sozinhos já ultrapassarem `hard_limit`.
2. **Rejeição HTTP 400 pelo orçamento reservado (`--min-output-tokens`):** o servidor rejeita qualquer requisição em que `ctx - prompt_tokens < min(requested, server_max, min_output_tokens)`. O preflight via `count_tokens` + `hard_limit` impede que turnos normais atinjam essa barreira; o retry forçado em HTTP 400/413 recompacta imediatamente.
3. **Invalidação acidental do prefixo KV no template Qwen4:** [`src/chat.rs`](../src/chat.rs) inclui `Reasoning effort is set to {effort}.` logo no bloco `system` inicial. Alternar `effort` a cada turno descarta o KV cache do prefixo inteiro. O planejador mantém o esforço estável dentro de sequências contínuas de `implement`/`verify`, elevando para `high` apenas em planejamento, revisão, exploração ou recuperação.
4. **Pressão de RAM/swap e OOM na VRAM:** manter navegador, IDE pesada ou compositor na GTX 1650 reduz a VRAM disponível abaixo da margem de 384 MiB e provoca `CUDA_ERROR_OUT_OF_MEMORY`; em `--long-ctx` ou `--cache-ram` muito alto, a competição por RAM expulsa páginas mapeadas dos especialistas para o NVMe.

### 2.3 Sinais objetivos de degradação de qualidade e desempenho

- **Reúso de prefixo KV < 80%** em turnos seguidos (`usage.prompt_tokens_details.cached_tokens` / `timings.cache_n`), indicando quebra de prefixo ou despejo em RAM/VRAM.
- **Salto > 2× no TTFT quente** entre ciclos consecutivos do mesmo tamanho de prompt.
- **Paginação ativa (`si > 0` ou `so > 0` no `vmstat`)** durante inferência — sinal imediato de thrashing na RAM.
- **Repetições e loops (`identical_streak >= 2`)** ou múltiplos alertas `[compaction warn]` / retomadas de auto-handoff em poucas iterações.
- **Truncamentos (`finish_reason == "length"`)** em edições grandes (indicam que `--max-tokens 3072` foi atingido ou o modelo perdeu concisão).
- **Fatos marcados como `[stale: file changed]`** na memória após mudanças externas ou falhas nos critérios exatos de recuperação/edição no `agent_probe`.

### 2.4 Critérios objetivos para escolher e promover uma janela

Antes de promover qualquer janela acima de `16384` no fluxo diário, execute o sweep com [`tools/agent-context-sweep.sh`](../tools/agent-context-sweep.sh) e [`examples/agent_probe.rs`](../examples/agent_probe.rs) e exija **todos** os critérios abaixo no `summary.md`:

1. **Precisão 100%** nas tentativas (`retrieval_ok && edit_ok` ao longo de `--reps 3` com preenchimento `--fill 70`).
2. **Reúso mediano de KV >= 80%** na pergunta de continuação.
3. **Zero paginação de swap (`Max Swap si+so == 0`)** no `vmstat.txt` durante prefill e decode.
4. **Pico de VRAM <= 3.750 MiB** no `gpu.csv` (preservando folga estável com o desktop ativo).
5. **Latência interativa aceitável:** TTFT quente compatível com ciclos de edição contínuos (sem escalada acentuada frente a `16384`).

### 2.5 Recomendações para uso contínuo confiável

- Comece sempre em **`16384` com `--kv q5 --vram-margin 384 --min-output-tokens 3072 --cache-ram 2048`** no servidor (`--max-tokens 12288` na WebUI e `--max-tokens 4608`, `--max-handoffs 12`, `--require-review`, `--auto-checkpoint` como padrão no `rustingstrata agent`).
- Use **`--worktree NOME`** ao rodar `rustingstrata agent` em tarefas grandes para isolar alterações de código do checkout principal (`--allow-git-write` habilita auto-checkpoints e `git_rollback`).
- Prefira **`examples/opencode/rustingstrata-gtx1650.toml`** ou `run-qwen4-optimized.sh --quality` quando fidelidade exata de patches importar mais que velocidade bruta (`q4_0+head` custa +1,88% de PPL em pesos reais).
- Mantenha apenas **um controlador ativo por sessão** no mesmo diretório (`rustingstrata agent` **ou** `opencode` + `tools/opencode_continuity.py`), aproveitando a sincronização automática via `.opencode/CONTINUITY.md`.
- Leia [`docs/HARNESS.md`](HARNESS.md) para detalhes de recuperação de falhas, contratos entre arquivos (`file_contracts`) e revisão pré-entrega (`review_work`).

---

## 3. Otimização do sistema operacional (Debian / Deepin / Ubuntu)

Hardware alvo: **i5-11300H** (4C/8T AVX-512), **GTX 1650 Mobile 4 GiB**, **Intel Iris Xe**, **32 GiB DDR4-3200**, **NVMe 256 GiB (`UMIS RPJTJ256MEE1OWX`)**.

### 3.1 GPU dedicada à inferência vs Intel Iris Xe para desktop

- Mantenha compositor gráfico (Xorg/Wayland/Deepin KWin), navegador, terminal e IDE na **Intel Iris Xe**, reservando a **GTX 1650** para CUDA/inferência (`CUDA_DEVICE_ORDER=PCI_BUS_ID` e `--device 0`).
- Em laptops com render offload (PRIME), não exporte `__NV_PRIME_RENDER_OFFLOAD=1` nem `DRI_PRIME=1` globalmente na sessão gráfica; aplique apenas se quiser forçar outro processo específico.
- Verifique com `bench/gtx1650/scripts/tune_system_qwen4.sh --check` quanta VRAM está livre; abaixo de ~3.500 MiB livres, identifique processos gráficos usando VRAM (`nvidia-smi`) antes de carregar o modelo com `--vram-margin 384`.

### 3.2 Memória RAM (32 GiB `2×16 GiB DDR4-3200`) e Swap/ZRAM

- **Canal de memória:** confirme em campo com `sudo dmidecode -t memory` ou com a sonda [`hw_ceiling_probe.cu`](../bench/gtx1650/scripts/hw_ceiling_probe.cu) se os dois módulos operam em **dual-channel** (banda próxima de ~40–50 GB/s) ou em **single-channel** (~25 GB/s, teto observado anteriormente na bancada). A política do motor adapta o número de threads físicos automaticamente via `--threads 4 --pin-mode physical-all`.
- **Memlock e THP seletivo:** crie `/etc/security/limits.d/99-rustingstrata.conf`:
  ```text
  * soft memlock unlimited
  * hard memlock unlimited
  ```
  Mantenha `/sys/kernel/mm/transparent_hugepage/enabled` e `defrag` em `madvise` (padrão aplicado pelo `--apply-root`) para que apenas buffers de especialistas recebam `MADV_HUGEPAGE`, evitando fragmentação no PLE (`MADV_NOHUGEPAGE`).
- **Swappiness e cache de prompts:** use `vm.swappiness = 1` (`/etc/sysctl.d/99-rustingstrata.conf`) para não expulsar pesos ativos para o NVMe, e mantenha `--cache-ram 2048` (em vez de 4096+) para preservar RAM livre para especialistas mmapados e para o próprio build/teste Rust executado pelo agente. Se usar swap, priorize **ZRAM** comprimido sobre swap em disco NVMe.

### 3.3 Armazenamento SSD NVMe 256 GiB (`UMIS RPJTJ256MEE1OWX`)

- **Espaço livre mínimo:** SSDs NVMe de 256 GiB perdem desempenho de escrita/garbage-collection e arriscam `ENOSPC` rapidamente quando passam de 80% de ocupação (especialmente com shards de ~30–32 GiB e artefatos de compilação Rust). Mantenha **pelo menos 20% (~40 GiB) livres**.
- **Builds Rust enxutos durante desenvolvimento:** compile suítes de teste com `CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0` (economiza vários GiB em `target/debug`) e limpe artefatos de debug antigos ao terminar.
- **I/O e latência de APST:** `bench/gtx1650/scripts/tune_system_qwen4.sh --apply-root` configura `scheduler=none`, `nr_requests=1023` e `read_ahead_kb=8` em `nvme0n1` (reversível via `--revert`), enquanto o motor utiliza `STRATA_SSD_KEEPALIVE=100` e leitor `io_uring`/`O_DIRECT` (com fallback automático para `pread` paralelo se o ambiente restringir `io_uring_setup`).

### 3.4 CPU i5-11300H

- Use **`--threads 4 --pin-mode physical-all`** (os 4 núcleos físicos já saturam a banda de memória; threads SMT adicionais aumentam contenção de L1/L2).
- Use `scaling_governor=performance` (via `tune_system_qwen4.sh --apply-root`) ligado à tomada AC, e `nice -n -5` / `ionice -c 2 -n 0` aplicados pelo `run-qwen4-optimized.sh`.

---

## 4. Fluxos de uso rápido

### 4.1 Auditoria, build e ajuste do sistema

```sh
# Auditoria somente leitura e recomendações via launcher unificado (ou direto via tune_system_qwen4.sh):
bench/gtx1650/scripts/run-qwen4-optimized.sh check
eval "$(bench/gtx1650/scripts/run-qwen4-optimized.sh tune --apply-user)"
sudo bench/gtx1650/scripts/run-qwen4-optimized.sh tune --apply-root   # opcional, reversível com --revert

# Compilar binários release com economia de espaço no NVMe:
bench/gtx1650/scripts/run-qwen4-optimized.sh build --clean-debug
```

O `run-qwen4-optimized.sh` exporta automaticamente as variáveis validadas de runtime (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `STRATA_PREFILL_PROTECT=1`, `STRATA_DIRECT_ROWS=0`, `STRATA_SSD_KEEPALIVE=100`, `STRATA_CUDA_TRIM_STACK=1`, `STRATA_CUBIN_CACHE_DIR`) e ativa `--long-ctx` automaticamente sempre que `--ctx > 16384` (salvo `--no-auto-long-ctx`).

### 4.2 Iniciar o servidor local para agente e calibrar

```sh
# Perfil padrão de coding contínuo com checkpoint Swift no NVMe (use --model CAMINHO.gguf se preferir):
bench/gtx1650/scripts/run-qwen4-optimized.sh serve --swift --coding

# Perfil de fidelidade máxima para patches (sem requantização densa, paridade OpenCode):
bench/gtx1650/scripts/run-qwen4-optimized.sh serve --swift --coding-quality

# Janelas estendidas em RAM (ativam STRATA_KV_HOST=all + --kv f16 + --kv-block-cache-mib 64):
bench/gtx1650/scripts/run-qwen4-optimized.sh serve --swift --coding --ctx-24k
bench/gtx1650/scripts/run-qwen4-optimized.sh serve --swift --coding --ctx-32k

# Calibração focada em código (chunk/mtp/short/threads) e especulação N-gram + MTP:
bench/gtx1650/scripts/run-qwen4-optimized.sh calibrate --swift --calibrate-coding --ctx 16384
bench/gtx1650/scripts/run-qwen4-optimized.sh calibrate spec --swift --ctx 16384
```

*(Para compatibilidade com setups manuais, `MODEL=/caminho/Qwen4-...gguf bench/gtx1650/scripts/run-qwen4-optimized.sh serve --agent-serve` e `./target/release/rustingstrata serve --preset examples/opencode/rustingstrata-gtx1650.toml --model ...` seguem idênticos.)*

### 4.3 Executar e retomar o agente autônomo em Rust

```sh
# Sessão isolada em worktree com acesso a ferramentas completas (sem git push):
bench/gtx1650/scripts/run-qwen4-optimized.sh agent \
  --root /caminho/projeto \
  --session feature-auth \
  --worktree feature-auth \
  --allow-write --allow-run --allow-web \
  --task "Implemente validação de token e execute os testes da suíte."

# Retomar após checkpoint, interrupção ou auto-handoff:
bench/gtx1650/scripts/run-qwen4-optimized.sh agent \
  --root /caminho/projeto \
  --session feature-auth \
  --allow-write --allow-run --allow-web \
  --resume

# Modo conversacional contínuo no terminal:
bench/gtx1650/scripts/run-qwen4-optimized.sh agent \
  --root /caminho/projeto \
  --session dev-loop \
  --allow-write --allow-run --interactive
```

### 4.4 Probe rápido e sweep controlado de janela (`8K` → `32K`)

```sh
# Probe rápido contra o servidor ativo em 127.0.0.1:8080:
bench/gtx1650/scripts/run-qwen4-optimized.sh probe --ctx 16384

# Sweep completo na GTX 1650 via launcher (<=16K em VRAM; >16K alterna para --long-ctx):
bench/gtx1650/scripts/run-qwen4-optimized.sh sweep --swift 8192 16384 24576 32768
```

---

## 5. Validação em hardware real (GTX 1650 + Qwen4-35B-A3B-UD-IQ4_XS)

Executada em 18/12/2026 com o desktop gráfico ativo (`i5-11300H`, `GTX 1650 4 GiB` inicialmente com `4090 MiB` livres, `31 GiB` RAM úteis, `Qwen4-35B-A3B-UD-IQ4_XS` em dois shards de `20G + 11G`).

### 5.1 Sweep real de contexto (`tools/agent-context-sweep.sh --mode auto --reps 2 --fill 70 --budget-probe`)

| Janela | Modo | Pass | Cold TTFT (s) | Warm TTFT (s) | Cache Reuse (%) | Pico VRAM (MiB) | Max Swap `si+so` | Budget | Esp. GPU |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| **8.192** | `vram` (`--kv q5`) | **2/2** | 40,43 | 3,00 (1,38–4,61) | 98,5% | 3.453 | 16.240 | `400-ok` | 910/10.240 |
| **16.384** | `vram` (`--kv q5`) | **2/2** | 75,32 | 3,43 (2,29–4,57) | 99,2% | 3.453 | 209.604 | `400-ok` | 870/10.240 |
| **24.576** | `long-ctx` (`--kv f16`, host) | **2/2** | 146,59 | 7,42 (6,69–8,16) | 99,5% | 3.421 | 251.844 | `400-ok` | 860/10.240 |
| **32.768** | `long-ctx` (`--kv f16`, host) | **2/2** | 145,00 | 5,03 (1,85–8,21) | 99,6% | 3.453 | 622.616 | `400-ok` | 850/10.240 |

Observações medidas na campanha:
- **Acurácia e contrato HTTP 100% em todas as janelas:** todas acertaram 2/2 na recuperação distante (70% da janela) + edição JSON quente e na rejeição HTTP 400 do `--budget-probe` (`8125`, `16164`, `24367` e `32516` tokens com `--min-output-tokens 3072`), mantendo pico de VRAM estável entre `3.421` e `3.453 MiB` (`<= 3.750 MiB`).
- **Pressão de RAM/swap em sessão multi-app:** nenhuma janela zerou `Max Swap si+so` nesta sessão com ambiente gráfico completo (`10–14 GiB` em uso prévio e `2,6–4,0 GiB` em swap), com salto nítido em `32.768` (`622.616`), confirmando **`16.384`** como padrão operacional mais equilibrado e **`32.768`** como teto prático em máquina com pouca folga anônima.

### 5.2 Teste autônomo ponta a ponta (`rustingstrata agent` com `--ctx 16384 --worktree fix-overflow`)

Sobre um repositório Rust temporário (`safe_math`, com bug `a + b` em `add_bounded` e apenas `clamps_on_overflow`), comparamos na GTX 1650 o fluxo **antes** (`v1`, Marco 4) e **depois** (`v2`, histórico estritamente *append-only*, `reasoning_content` + `preserve_thinking: true` e `--effort high` estável por padrão):

- **Execução e isolamento (`v1` e `v2`):** ambos concluíram autonomamente em **7 turnos (`exit code 0`)** dentro do worktree isolado (`strata/fix-overflow`), deixando o checkout principal (`main`) limpo, corrigindo `add_bounded` para `a.saturating_add(b)`, adicionando o segundo teste unitário e aprovando `cargo test` (`2 passed; 0 failed`).
- **Comparação A/B de reúso do prefixo KV e latência de prefill (`usage.jsonl`):**

| Turno | `v1` `prompt` / `cached` (`effort`) | `v1` `prefill_ms` | `v2` `prompt` / `cached` (`effort=high`) | `v2` `prefill_ms` |
|---:|---|---:|---|---:|
| T1 | 2.542 / 0 (`0,0%`, `high`) | 91.500 ms | 2.538 / 0 (`0,0%`) | 62.648 ms |
| T2 | 2.753 / 2.393 (`86,9%`, `high`) | 8.916 ms | 2.769 / **2.597** (**93,8%**) | 6.556 ms |
| T3 | 2.906 / 2.393 (`82,3%`, `high`) | 12.066 ms | 3.010 / **2.796** (**92,9%**) | 9.781 ms |
| T4 | 3.467 / **0** (**0,0%**, troca `high→low`) | **41.531 ms** | 3.750 / **3.190** (**85,1%**) | 13.319 ms |
| T5 | 3.717 / 2.393 (`64,4%`, `low`) | 15.323 ms | 4.490 / **3.986** (**88,8%**) | 7.062 ms |
| T6 | 4.104 / 2.393 (`58,3%`, `low`) | 12.089 ms | 5.348 / **4.537** (**84,8%**) | 16.711 ms |
| T7 | 4.400 / 2.393 (`54,4%`, `high`) | 12.916 ms | 6.181 / **5.511** (**89,2%**) | 8.228 ms |

- **Ganho medido na prática:** em `v1`, a troca de cabeçalho `Reasoning effort` e o bloco volátil no final travavam o cache em `2.393` tokens (`system+tools`) e causaram descarga total no turno 4 (`9.382` tokens re-prefillados em T2–T7; `102,84 s` de prefill acumulado nos turnos de continuação). Em `v2`, `cached_tokens` cresceu monotonicamente (**`0 → 2.597 → 2.796 → 3.190 → 3.986 → 4.537 → 5.511`**), cortando os tokens não-cacheados em T2–T7 para `2.931` (**−68,8%**), o tempo de prefill em T2–T7 para `61,66 s` (**−40,0%**) e o prefill total da sessão de `194,34 s` para `124,31 s` (**−36,0%**), com paridade exata `count_tokens == usage.prompt_tokens` nos 7 turnos.

### 5.3 Inventário de armazenamento e tuning ativo no host

- **Armazenamento dos modelos:** os shards `UD-IQ4_XS` utilizados nesta validação ficam no SSD SATA **`KINGSTON SUV400S37240G`** (`/dev/sda1`, `<DATA_DISK>`), enquanto os shards `Swift-Qwen4-35B-A3B-IQ4_XS` e o repositório residem no NVMe **`UMIS RPJTJ256MEE1OWX`** (`/dev/nvme0n1`).
- **Ajustes já ativos no sistema operacional:** `/etc/sysctl.d/99-rustingstrata-llm.conf` (`vm.swappiness = 1`, `vm.vfs_cache_pressure = 50`, `vm.compaction_proactiveness = 0`, `vm.watermark_boost_factor = 0`, `vm.page-cluster = 0`, `vm.dirty_background_ratio = 5`, `vm.dirty_ratio = 20`, `kernel.sched_autogroup_enabled = 0`) e `/etc/security/limits.d/99-rustingstrata-llm.conf` (`nice -15`, `memlock unlimited` para `<USER>`).

### 5.4 Comparativo pareado: Qwen4-35B-A3B-UD-IQ4_XS (SATA) vs Swift-Qwen4-35B-A3B-IQ4_XS (NVMe)

Ambos os GGUFs possuem exatamente a mesma arquitetura (`qwen4exp`, 40 camadas, 256 especialistas, `n_vocab = 248.320`) e a mesma distribuição de tensores (`24 BF16`, `1 F16`, `335 F32`, `1 IQ4_NL`, `80 IQ4_XS`, `40 Q4_K`, `48 Q5_K`, `81 Q6_K`, `302 Q8_0`, shards de `20G + 11G`). Repetimos no **Swift-Qwen4-35B-A3B-IQ4_XS** (`ukisai/Swift-Qwen4-35B-A3B-GGUF@660ec6cb`, no NVMe) exatamente os mesmos protocolos das seções 5.1 e 5.2:

#### Sweep de contexto (`--mode auto --reps 2 --fill 70 --budget-probe`, perfis frios isolados por janela)

| Janela | Modo | Pass (UD / Swift) | Cold TTFT UD vs Swift | Warm TTFT UD vs Swift | Cold Prefill (tok/s) | Decode Warm (tok/s) | Pico VRAM (MiB) | Budget |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| **8.192** | `vram` (`--kv q5`) | **2/2 / 2/2** | 40,43 s / 41,73 s | 3,00 s / **1,97 s** | 154,1 / 151,2 | 20,6 / **20,8** | 3.453 / 3.453 | `400-ok` |
| **16.384** | `vram` (`--kv q5`) | **2/2 / 2/2** | 75,32 s / **67,92 s** | 3,43 s / **1,92 s** | 152,8 / **169,7** | 18,9 / **21,2** | 3.453 / 3.453 | `400-ok` |
| **24.576** | `long-ctx` (`--kv f16`, host) | **2/2 / 2/2** | 146,59 s / **96,34 s** | 7,42 s / **1,89 s** | 125,6 / **177,5** | 11,3 / **18,1** | 3.421 / 3.421 | `400-ok` |
| **32.768** | `long-ctx` (`--kv f16`, host) | **2/2 / 2/2** | 145,00 s / **131,31 s** | 5,03 s / **1,76 s** | 157,4 / **173,7** | 14,8 / **17,5** | 3.453 / 3.453 | `400-ok` |

#### Tarefa autônoma ponta a ponta (`safe_math`, `--ctx 16384 --worktree fix-overflow`, KV append-only `v2`)

| Métrica | `UD-IQ4_XS` (SATA SSD) | `Swift-IQ4_XS` (NVMe) | Diferença |
|---|---:|---:|---:|
| Resultado + `cargo test` (`2/2`) | OK (`exit 0`, `main` limpo) | OK (`exit 0`, `main` limpo) | Empate (100% correto) |
| Turnos até concluir | 7 | **6** (`plan_update` + `edit_file` paralelos no T3) | **−1 turno** |
| Tokens gerados totais | 822 | **730** | **−11,2%** |
| Tokens não-cacheados em continuação (`T2..TN`) | 2.931 (em 6 turnos) | **2.461** (em 5 turnos) | **−16,0%** |
| Prefill frio (`T1`, 2.538 tokens) | 62,65 s (40,5 tok/s) | **19,58 s** (**129,6 tok/s**) | **3,20× mais rápido** |
| Prefill de continuação (`T2..TN`) | 61,66 s (47,5 tok/s) | **19,25 s** (**127,8 tok/s**) | **3,20× mais rápido** |
| Prefill total (`T1..TN`) | 124,31 s | **38,83 s** | **−68,8%** |
| Decode acumulado / taxa média | 58,46 s (`14,1 tok/s`) | **32,35 s** (**`22,6 tok/s`**) | **+60,3% tok/s** |
| Tempo total de inferência (`prefill + decode`) | 182,77 s | **71,19 s** (`72 s` relógio) | **2,57× mais rápido** |

**O que explica o ganho real (separando checkpoint de disco/perfil):**
1. **Diferença intrínseca de checkpoint:** com perfis frios idênticos no sweep de `8K`, `UD-IQ4_XS` e `Swift-IQ4_XS` empataram em taxa de acerto no cache da GPU (`27,1%–59,0%` vs `27,1%–58,9%`), em VRAM (`3.453 MiB`) e em acurácia (`8/8`). Já no fluxo de agente de código, o **Swift** planejou e executou a edição no mesmo turno (`plan_update` + `edit_file`), terminando em **6 turnos (730 tokens)** contra **7 turnos (822 tokens)** do `UD-IQ4_XS`.
2. **Efeito do meio físico (NVMe vs SATA) + perfil aquecido:** já a partir de `16K–32K` no sweep (mesmo com perfil frio), o **Swift no NVMe** superou o `UD-IQ4_XS` no SATA em **+10% a +41%** no prefill frio, **+12% a +60%** no decode de contexto longo (`16K`/`24K`/`32K`) e manteve **Warm TTFT abaixo de 2,0 s (`1,76–1,97 s`)** em todas as janelas. Na tarefa autônoma `v2`, somado ao perfil de especialistas já aquecido em `~/.cache/rusting_strata` (`41,6%` de *hit rate* logo no T1), o ganho combinado reduziu o tempo total de inferência de **182,77 s para 71,19 s** (**2,57×**).


