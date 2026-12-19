# Changelog — otimizações para GTX 1650 4 GiB

Registro cronológico das campanhas e commits da branch
`feat/qwen4-max-perf-gtx1650` do fork `helton-godoy/RustingStrata`, construída
sobre o upstream `RustingStudio/RustingStrata` 1.8.6. Os hashes abaixo são os
da branch atual, depois do rebase sobre `fork/main` (`0daaefff`); os textos em
[`archive/`](archive/README.md) preservam os hashes anteriores ao rebase.

## Organização da documentação e dos dados

- `docs/gtx1650/`: visão geral, [`optimizations.md`](optimizations.md),
  [`benchmarks.md`](benchmarks.md), [`hardware.md`](hardware.md), este
  changelog e [`archive/`](archive/README.md) com os relatórios originais.
- `bench/gtx1650/`: scripts adaptados para caminhos relativos ao repositório
  (launcher, harness de medição, gerador sintético, sonda de hardware, análise
  Swift e legado), dados brutos organizados por campanha, manifests e
  [`README.md`](../../bench/gtx1650/README.md).
- `.gitignore` do repositório passa a excluir caches Python, `.bench_cache/`,
  execuções não versionadas em `bench/gtx1650/runs/` e o binário compilado da
  sonda.
- `README.md` da raiz ganha uma seção curta em pt-BR apontando para
  `docs/gtx1650/README.md` e [`docs/HARNESS.md`](../HARNESS.md).

## 19/12/2026 — Harness autônomo em contexto curto, higiene de repositório e campanha `opt-qwen4-max`

| Commit / Etapa | Assunto |
| --- | --- |
| `50480813..bf12f771` | `feat(calib)`: propaga `--dense-requant`, `--pin-mode`, `--ple-cache-mib`; campanha `opt-qwen4-max` (`--chunk 1024`, `--coding` híbrido, ZRAM/NVMe tuning) |
| `e8b12361..62eed7b3` | `fix(agent,serve,web)`: orçamento Qwen4 estendido (`max_tokens=12288` / agente `4608`), `preserve_thinking`, `auto_continue=true` (`12` continuações) na WebUI |
| Esta entrega (`feat(agent)`, `chore(repo)`, `docs(harness)`) | Contratos `file_contracts`, revisão obrigatória (`review_work`), `--auto-checkpoint` + `git_rollback`, sanitização de paths pessoais, relocação para `bench/gtx1650/data/opt-qwen4-max/` e `tools/repo_audit.py` no CI |

**Resultados consolidados (`opt-qwen4-max`, GTX 1650 4 GiB, `n=6` vs `control-0` inicial da Fase 0):**

- `default`: `pp512` `176,90 / 27,10` → **`210,75 / 31,05 tok/s`** (`+19,1%` prefill, `+14,6%` decode); `pp2048` `245,60 / 33,15` → **`326,90 / 37,00 tok/s`** (`+33,1%` prefill, `+11,6%` decode; VRAM `3339 MiB`, `780` especialistas GPU).
- `code` (`--chunk 1024`): `pp1024` `134,85 / 25,60` → **`241,40 / 30,90 tok/s`** (`+79,0%` prefill, `+20,7%` decode). No perfil `--coding` (`--chunk 512 --mtp 2 --spec-type ngram-cache`, `789` especialistas): **`199,75 / 32,75 tok/s`** (`71,44%` aceitação de draft) e decode `default` até **`43,20 / 54,15 tok/s`**.
- `prose`: `pp1024` `175,80 / 24,35` → **`247,15 / 29,70 tok/s`** (`+40,6%` prefill, `+22,0%` decode; VRAM `3329 MiB`).

**Experimentos rejeitados (registrados para evitar retrabalho e regressões):**

| Candidato | Motivo da rejeição |
|---|---|
| `--dense-requant iq4_nl+head` | Degradação severa de qualidade em pesos reais (PPL `5,8712 → 9,0786`, `+54,6%`). |
| `STRATA_HUGEPAGE=1` | Pressão excessiva de paginação (`dec=23,00 tok/s`, `so=8662`). |
| `STRATA_DIRECT_ROWS=1` | Efeito neutro/negativo no pareado contra `STRATA_DIRECT_ROWS=0`. |
| `--chunk 256` | Queda de **`-21%`** no prefill (`code 155,50 / 31,60`, `prose 163,65 / 30,50`). |
| `--vram-margin 256` | OOM (`CUDA_ERROR_OUT_OF_MEMORY`) com compositor gráfico ativo (`m2m3-c-full-2`). |
| T-MAC `--cold-q2-lut` / `--cold-q3-lut` | Sem ganho líquido sustentável (`71,80 / 22,50` e `40,40 / 27,90`) frente ao executor padrão. |
| Kernel VNNI IQ4_XS (`vpdpwssd`) & cache de perfil Swift | Sem ganho confirmado em `n=6` (`0/6` no candidato de perfil). |
| `Cargo.toml` `lto = "fat"` | Sem ganho `>= +1,5%` sobre `lto = "thin"` (`code 238,10 / 30,75` vs `239,35 / 30,85`). |

## 18/12/2026 — Swift IQ4_XS, isolamento de perfis e operação OpenCode

| Commit | Assunto |
| --- | --- |
| `1266c93c` | `docs(bench): pin Swift IQ4_XS shards and record GTX 1650 baseline` |
| `a53b3574` | `test(kernels): cover IQ4_XS GPU matvec, expert routing and prefill` |
| `a1090562` | `fix(moe): key persistent expert profiles by GGUF identity` |
| `21dab096` | `feat(serve): adiciona reserva de saída e supervisor de sessões OpenCode` |
| `bf848541` | `docs(opencode): adiciona perfil Qwen4 em PT-BR e instruções de continuidade` |

**Resultados e decisões:**

- Baseline do Swift-Qwen4-35B-A3B IQ4_XS (revisão `660ec6cb`, shards
  verificados por SHA-256) em 6 processos por modo: chunk 512 com
  170,80 tok/s de prefill e 31,90 de decode no prompt 512 (242,55/33,45 no
  2048); dinâmico com 144,70/31,30 (512) e 228,30/32,60 (2048). Pico de
  3465 MiB no fixo e 3263 MiB no dinâmico.
- Candidato VNNI de 256 bits (`vpdpwssd` em IQ4_XS): paridade bit a bit, mas
  A/B pareado de 6 processos sem ganho confirmado (IC 95% incluindo zero);
  retirado sem commit, patch preservado em
  `bench/gtx1650/data/swift/swift-vnni-rejected.patch`.
- A/B do perfil de especialistas (controle `383b1a7e` vs candidato
  `34d26f8a`): ganho inconsistente entre frio e aquecido, sem atingir o gate;
  scores idênticos byte a byte. O efeito de aquecer o perfil foi grande só no
  pp512 com chunk 512 (+21,4% no controle) e não se generaliza a prompts
  inéditos. Nenhuma alteração em CUDA foi adotada.
- `a1090562` corrige o compartilhamento indevido de perfil entre checkpoints
  Qwen4 (Swift × Unsloth) incluindo a assinatura dos cabeçalhos e tamanhos dos
  shards na chave; 12 testes unitários do cache passaram e o teste curto de
  isolamento/recarga passou.
- `--min-output-tokens` no servidor reserva a saída solicitada e rejeita
  requisições sem espaço mínimo, com logs `budget`; o supervisor
  `tools/opencode_continuity.py` grava checkpoint e retoma sessões OpenCode em
  falha de compactação/contexto/comprimento. `tests/test_opencode_continuity.py`
  passou (9 ok, 1 skipped).

## 17/12/2026 — M2/M3: CPU, PLE e QSA host-KV

| Commit | Assunto |
| --- | --- |
| `30ac62bb` | `feat(m2): add T-MAC cold LUT, Tiger Lake pinning/THP, and DMA\|\|CPU bus router` |
| `4cfd12d8` | `feat(m3): add PLE row cache/prefetch, QSA host-KV VRAM block cache, and bus_router sort fix` |
| `b6361bf1` | `test(cuda): update kernel_names counts for M3.2 QSA host-KV cache kernels` |
| `a9ad00f7` | `chore(checkpoint): preserve RustingStrata state before Swift-Qwen4 inference optimizations` (checkpoint sem alteração funcional) |

**Mudanças:**

- **M2:** `src/tmac.rs` (LUTs bit-plane sem `vpgather`, formatos 2/3/4 bits e
  cache `TMAC\x00\x01`), `--pin-mode physical-all` e parentes, `MADV_HUGEPAGE`
  seletivo em especialistas/T-MAC e `MADV_NOHUGEPAGE` no PLE, e
  `src/bus_router.rs` (roteador de makespan `DMA ‖ CPU` medido em runtime).
- **M3.1:** `io_uring`/`O_DIRECT` com fallback por pool de `pread`, cache
  CLOCK de 64 shards do PLE (`--ple-cache-mib`, padrão 256) e `PlePrefetcher`
  assíncrono.
- **M3.2:** cache associativo de 32 vias em VRAM para blocos F16 do host-KV
  (`--kv-block-cache-mib`; kernels `hk_reset_cache`, `hk_probe_resolve`,
  `hk_fill`; invalidação em reset/rollback/restore; bit 53 na chave do grafo
  CUDA). Correção da ordenação de `missed` em `pick_cpu_experts`.
- **Paridade:** `mini` com `--ple-cache-mib 16` vs `0` e
  `--kv-block-cache-mib 16/1` vs `0` produz saída idêntica bit a bit.

**Resultados (suíte `m2m3f-`, `full-mixed`, n = 3, `--vram-margin 384`, build
nativo AVX-512):**

- Baseline nativo: 123,90/18,50 tok/s (pp512/decode) e 151,20/18,20 (pp2048),
  pico 3311 MiB, 210 especialistas.
- M1 AVX-512: 185,60/41,50 e 304,40/41,50, pico 3337 MiB, 840 especialistas.
- M1+M2+M3: **245,20/41,90** e **316,50/41,60**, pico 3337 MiB, 840
  especialistas. Sobre M1 AVX-512: +32,1% em pp512 e +4,0% em pp2048; sobre o
  baseline nativo: +97,9% e +109,3%, decode 2,26×–2,29×.
- PLE 256 vs 0: +4,5%/+2,2% (512) e +9,3%/+1,7% (2048) em prefill/decode.
- QSA host-KV (`pp4096`, `--kv f16`, `STRATA_KV_HOST=all`): hk64 vs hk0
  264,20/34,20 vs 261,00/27,30 tok/s, decode **+25,3%**, pico 3327 MiB.
- T-MAC `--cold-q2-lut` e `--cold-q3-lut` regrediram em RAM anônima (71,80/22,50
  e 40,40/27,90 no pp512/decode; swap/mais misses) e não são padrão.
- A campanha exploratória com margem 256 (`m2m3-*`, `m2m3v-*`) sofreu OOM
  (`m2m3-c-full-2` e `m2m3v-c-full-1`, exit 1); a suíte oficial adotou 384.

## 17/12/2026 — M1: VRAM, correção do modo dinâmico e validação

| Commit | Assunto |
| --- | --- |
| `e193e063` | `Implementa otimizações de VRAM do Marco 1 no RustingStrata` (antes do rebase: `7c8e5ef2`) |
| `17c98a0e` | `Corrige regressão de prefill do modo dinâmico` (antes do rebase: `69224823`) |

**Mudanças:** requantização de densos no carregamento
(`--dense-requant FORMAT[+head]`), projeção de saída em host (`--head-host`),
perfil STRP v1 somente leitura (`--strp-profile`), staging de prefill de 16
para 8 slots em placas ≤ 6 GiB, dimensionamento da arena dinâmica com
reservas de cache/QSA/scratch e limites CUDA. A correção limita o crescimento
do slab de prefill a 1/16 do pool e escolhe o chunk máximo por busca binária
(595 tokens nesta GPU).

**Resultados (A/B sem AVX2, 6 pares por modo, `full-mixed`):**

- Chunk 512 (corrigido): pp512 155,75 vs 129,30 (+20,46%), pp2048 285,50 vs
  237,75 (+20,08%), decode +43,85%/+38,89%, pico 3465 vs 3439 MiB.
- Dinâmico (corrigido): pp2048 273,90 vs 181,70 (+50,74%), pico 3263 vs
  3439 MiB (−5,12%), decode +28,30%/+27,49%.
- Antes da correção, o dinâmico havia regredido −17,19% no pp2048
  (154,35 vs 186,40 tok/s) por expulsar especialistas com o buffer de 530 MB;
  a campanha inicial e a corrigida estão em `data/m1/` e `data/m1-fix/`.
- Requantização: 1015,6 MiB de densos reduzidos no `full-mixed` e 3092,8 MiB
  no `full-bench` BF16. Em pesos reais, PPL 5,4280 → 5,5298 (+1,88%) em 1020
  tokens controlados.
- `full-bench` BF16: o baseline falha ao carregar (exit 1); o M1 carrega e gera
  nos dois modos. `m1fix-bf16-dynamic` (execução única, sem telemetria):
  pp512 150,2/39,7, pp2048 311,4/40,6 tok/s, 830 residentes, hit 97,9%,
  chunk máximo 595.
- Mini: 7/8 argmax iguais CPU/CUDA; KLD média 0,001269 nat na perturbação
  `q4_0+head` + STRP + head em host + dinâmico.
- Campanha `fix-*` (24 execuções) foi rejeitada por misturar B com AVX2 e A
  sem AVX2; artefatos isolados em `data/rejected-avx2/`, fora do ledger
  oficial.
- Validação: `cargo check --workspace --locked` passou; suíte sem AVX2 com 838
  aprovados, 11 falhas (10 pré-existentes + flake de `serve_without_a_model`) e
  21 ignorados; clippy e fmt já falhavam no upstream. `python3
  tests/test_opencode_continuity.py -v`: 9 ok, 1 skipped.

## 17/12/2026 — linha de base

- RustingStrata 1.8.6; no rebase, `fork/main` em `0daaefff`.
- Benchmarks iniciais com `full-bench` (BF16, falha de carga) e `full-mixed`
  (controle), gerados por `gen_synth_qwen4.py`; `mini` para validação
  funcional/numérica; perfis STRP e hashes em `data/manifests/`.
- Sonda de hardware executada em 17/12; saída em `data/baseline/hardware.log`.
  O baseline do Swift-Qwen4 IQ4_XS foi registrado em 18/12 (ver seção própria).