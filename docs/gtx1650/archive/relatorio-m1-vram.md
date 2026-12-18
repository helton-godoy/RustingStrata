# Marco 1 — Otimizações de VRAM: implementação e medição

Data: 17/12/2026  
Repositório: `/home/helton/git/inference_engine/RustingStrata`  
Branch: `feat/qwen4-max-perf-gtx1650`  
HEAD: `69224823750a59210eb6de05058c7388220fb33f` (commit local da correção; sem push)  
Commits locais: `7c8e5ef2` (Marco 1) e `69224823` (correção da regressão)  
Estado: working tree limpo; sem push.

## 1. Veredito

**PARCIALMENTE CONCLUÍDO — regressão de prefill corrigida e validada.** O escopo de VRAM carrega o sintético BF16 que o binário de linha de base não consegue carregar. Na campanha inicial, o modo dinâmico regrediu o prefill de 2048 tokens em 17,2%; a correção limita o crescimento do buffer de prefill a 1/16 do pool de especialistas e, em novo A/B pareado, o modo dinâmico passa a render +50,74% no pp2048 (273,90 vs 181,70 tok/s) com pico 176 MiB menor. Restam lacunas registradas em §10 e em `PENDENCIAS-MARCO-2.md`: o A/B oficial usa modelo sintético; a lacuna de pesos reais foi parcialmente fechada (§6.1: +1,88% de PPL controlado), e o template e a checklist de aceitação foram recuperados, mas a thread original com critérios numéricos não foi localizada.

**Autorização para Marco 2: NÃO autorizada pelo usuário nesta sessão (Marco 2 não iniciado).**

## 2. Escopo implementado

- Requantização opcional no carregamento de matrizes densas elegíveis para Q4_0, Q5_0, Q8_0 ou IQ4_NL; `+head` inclui `output.weight`. Tensores já menores ou do mesmo tamanho, roteadores e especialistas roteados são preservados. O GGUF é aberto somente para leitura.
- Projeção de saída em RAM fixada/mapeada (`--head-host`), inclusive após requantização. A seleção automática considera CUDA com até 6 GiB e a folga para especialistas.
- Perfil STRP v1 somente leitura (`--strp-profile`), com prioridades globais preservadas e adaptação em execução ativa.
- Staging de prefill de 16 para 8 slots por grupo em placas de até 6 GiB.
- Dimensionamento dinâmico da arena com reservas de cache, QSA e scratch; limites de contexto CUDA (pilha 512 B, printf 256 KiB, heap 4 MiB nesta GTX).
- Flags e documentação em `docs/USAGE.md`.
- **Correção da regressão do modo dinâmico:** o crescimento do slab de prefill passa a ser limitado ao slab de repouso mais 1/16 do pool de especialistas da arena. O `pf_max` é o maior chunk viável para as reservas que aquele chunk exige, encontrado por busca binária (monotônica), em vez de dimensionar reservas e host cache para o teto de 4096. No GTX 1650 da bancada isso limita o chunk a 595 tokens; prompts de 512 e 2048 usam buffer de 512 tokens (132 MB), deslocam 37 slots e reservam 87 MB de host cache. O M1 anterior crescia até 2048/530 MB, deslocava 268 slots e reservava 993 MB.

## 3. Arquivos alterados

| Arquivo | Linhas | Papel |
| --- | ---: | --- |
| `src/gpu_model/requant.rs` (novo) | 54 | Requantização de densos no carregamento |
| `src/quant/requant.rs` (novo) | 107 | Primitivas de requantização |
| `src/gpu_model.rs` | +164/−73 | Integração do requant, head em host, arena dinâmica |
| `src/cuda/mod.rs` | +74/−22 | Buffers e limites CUDA |
| `src/expert_cache.rs` | +67/−14 | Perfil STRP, prioridades e adaptação |
| `src/gpu_model/prefill.rs` | +30/−22 | Staging 16→8 |
| `src/main.rs` | +30/−2 | Flags `--dense-requant`, `--head-host`, `--strp-profile` |
| `src/backend.rs` | +3/−0 | Fiação |
| `src/quant/mod.rs` | +2/−0 | Fiação |
| `docs/USAGE.md` | +12/−0 | Documentação |

Total: 8 arquivos rastreados (+382/−133) e 2 novos (161 linhas); o diff completo tem 959 linhas em `/tmp/opencode/m1.diff`.

Correção subsequente (commit local `69224823`, sem push): `src/gpu_model.rs` (+48/−15) e `docs/USAGE.md` (+4/−2), incluindo `dynamic_prefill_slab_budget`, busca binária do maior chunk viável, comentários e teste unitário.

## 4. Protocolo A/B

A = `.bench_cache/rustingstrata_baseline` (sha256 `96d6ee…`). B = `.bench_cache/rustingstrata_m1` (sha256 `3c6a52…`). Ambos compilados sem AVX2, perfil release.

Comando base (idêntico nos dois, exceto as flags do M1 em B):

```
bench --model .bench_cache/full-mixed-00001-of-00002.gguf --gpu --backend cuda \
  --pp 512,2048 --tg 64 --reps 1 --ctx 16384 --kv q5 --chunk {512|dynamic} \
  --vram-margin 256 --mtp 0 --prefill-cpu --threads 4 --temp 0
```

B acrescenta:

```
--dense-requant=q4_0+head \
--strp-profile=/home/helton/git/inference_engine/Strata/terminal/data/qwen4_strp_ranks.bin
```

Seis pares por modo, processos independentes, ordem A/B alternada, telemetria `nvidia-smi` a 1 s. Todos os 24 processos terminaram com código 0. Registros brutos em `ledger.jsonl`; comandos e resultados por execução em `m1-{a,b}-{512,dynamic}-{1..6}.json`.

**Campanha da correção:** B = `.bench_cache/rustingstrata_m1fix` (sha256 `d6cf326b4b1ffc1ecc8d6b8aaa9ef0b6ce55467f513c46bdc38dedb521c2e235`), também compilado sem AVX2 com `RUSTFLAGS="" cargo build --release --locked --config 'build.rustflags=[]'` (o `.cargo/config.toml` do repositório liga `target-cpu=native`, o que ativaria AVX2). O protocolo, as flags de B, a alternância A/B e a telemetria foram idênticos; os 24 processos são `m1fix-{a,b}-{512,dynamic}-{1..6}`. Uma campanha preliminar de 24 execuções (`fix-*`) foi rejeitada porque B havia sido compilado com AVX2 contra A sem AVX2; seus artefatos estão em `rejected-avx2/` e as linhas foram retiradas de `ledger.jsonl`.

## 5. Resultados A/B

Medianas [mínimo–máximo] de 6 execuções independentes por modo. A é o binário preservado `rustingstrata_baseline` (sem AVX2); B é a release do M1 (original ou corrigida) com `--dense-requant=q4_0+head` e o perfil STRP. A campanha inicial expôs a regressão do modo dinâmico; a campanha da correção é a referência do estado atual.

### 5.1 Campanha da correção (estado atual)

B = `.bench_cache/rustingstrata_m1fix` (sha256 `d6cf326b…`), compilado sem AVX2 como A. Todos os 24 processos `m1fix-*` terminaram com código 0.

#### Chunk fixo 512

| Métrica | A (baseline) | B (M1 corrigido) | Δ | Δ% |
| --- | ---: | ---: | ---: | ---: |
| Pico amostrado (MiB) | 3439 | 3465 | +26 | +0,76% |
| Prefill 512 (tok/s) | 129,30 [124,5–137,5] | 155,75 [150,2–157,1] | +26,45 | +20,46% |
| Geração 512 (tok/s) | 28,05 [27,9–29,1] | 40,35 [40,1–40,6] | +12,30 | +43,85% |
| Prefill 2048 (tok/s) | 237,75 [236,6–241,2] | 285,50 [281,7–288,2] | +47,75 | +20,08% |
| Geração 2048 (tok/s) | 28,80 [27,8–29,3] | 40,00 [39,6–40,5] | +11,20 | +38,89% |

#### Chunk dinâmico

| Métrica | A (baseline) | B (M1 corrigido) | Δ | Δ% |
| --- | ---: | ---: | ---: | ---: |
| Pico amostrado (MiB) | 3439 | 3263 | −176 | −5,12% |
| Prefill 512 (tok/s) | 124,30 [120,3–128,2] | 150,15 [148,6–156,2] | +25,85 | +20,80% |
| Geração 512 (tok/s) | 31,10 [30,8–31,9] | 39,90 [39,4–40,0] | +8,80 | +28,30% |
| Prefill 2048 (tok/s) | 181,70 [180,8–187,8] | 273,90 [272,0–278,6] | +92,20 | +50,74% |
| Geração 2048 (tok/s) | 31,10 [30,7–31,8] | 39,65 [39,3–40,0] | +8,55 | +27,49% |

#### Especialistas e tráfego

| Modo | Residentes A | Residentes B | Hit rate A | Hit rate B |
| --- | ---: | ---: | ---: | ---: |
| 512 | 290/10240 | 920/10240 | 83,9% | 97,5% |
| dynamic | 330/10240 | 830/10240 | 91,3% | 97,3% |

A requantização reduziu 1015,6 MiB dos pesos densos enviados à GPU no `full-mixed`. No modo dinâmico corrigido o log registra `prefill host cache: 87 MB`, arena de 1472 MB (pool de 1400 MB; 523 MB fora da arena), chunk máximo de 595 tokens e buffer efetivo de 512 tokens/132 MB; o prefill desloca 37 slots (pool de 793 slots durante o buffer) e reserva 87 MB de host cache, contra 268 slots deslocados e 993 MB no M1 anterior. O pico do dinâmico sobe 29 MiB em relação aos 3234 MiB do M1 anterior, mas continua 176 MiB abaixo da linha de base.

#### Interpretação

- **Regressão do dinâmico corrigida.** Na campanha inicial o B dinâmico fazia 154,35 tok/s no pp2048 contra 186,40 do A (−17,19%); agora faz 273,90 contra 181,70 do A (+50,74%) no mesmo protocolo pareado. O mecanismo da regressão (buffer de 2048 tokens/530 MB expulsando especialistas) foi eliminado pelo limite de 1/16 e pelo dimensionamento por busca binária.
- **Chunk fixo 512:** código do caminho inalterado; o A/B pareado mede +20,46% no pp512, +20,08% no pp2048 e +43,85%/+38,89% na geração, com +26 MiB de pico. As taxas absolutas do pp512 subiram entre campanhas (A 114,85→129,30; B 139,25→155,75), enquanto pp2048 ficou estável; por isso a comparação válida é a pareada dentro de cada campanha, não a mistura de valores absolutos de épocas diferentes.
- **Trade-off entre modos:** o fixo 512 continua mais rápido no prefill (285,50 vs 273,90 no pp2048; 155,75 vs 150,15 no pp512), enquanto o dinâmico usa 202 MiB menos de pico (3263 vs 3465 MiB) e empata na geração (~40 tok/s). Ambos superam a linha de base.

### 5.2 Campanha inicial do M1 (antes da correção)

Medianas [mínimo–máximo] de 6 execuções. Δ = B − A; percentual sobre A.

#### Chunk fixo 512

| Métrica | A (baseline) | B (M1) | Δ | Δ% |
| --- | ---: | ---: | ---: | ---: |
| Pico amostrado (MiB) | 3440 | 3466 | +26 | +0,76% |
| Prefill 512 (tok/s) | 114,85 [105,6–125,2] | 139,25 [137,5–141,0] | +24,40 | +21,25% |
| Geração 512 (tok/s) | 26,90 [24,9–29,0] | 39,80 [39,3–40,2] | +12,90 | +47,96% |
| Prefill 2048 (tok/s) | 238,15 [233,5–241,6] | 284,20 [282,6–291,6] | +46,05 | +19,34% |
| Geração 2048 (tok/s) | 28,30 [27,4–29,5] | 39,80 [38,2–40,2] | +11,50 | +40,64% |

#### Chunk dinâmico

| Métrica | A (baseline) | B (M1) | Δ | Δ% |
| --- | ---: | ---: | ---: | ---: |
| Pico amostrado (MiB) | 3440 | 3234 | −206 | −5,99% |
| Prefill 512 (tok/s) | 113,75 [111,8–117,2] | 134,25 [122,1–139,9] | +20,50 | +18,02% |
| Geração 512 (tok/s) | 30,55 [25,8–31,4] | 39,15 [38,2–39,4] | +8,60 | +28,15% |
| Prefill 2048 (tok/s) | 186,40 [182,8–190,3] | 154,35 [140,4–157,4] | −32,05 | −17,19% |
| Geração 2048 (tok/s) | 31,00 [29,0–31,3] | 39,75 [39,2–40,1] | +8,75 | +28,23% |

#### Especialistas e tráfego

| Modo | Residentes A | Residentes B | Hit rate A | Hit rate B |
| --- | ---: | ---: | ---: | ---: |
| 512 | 290/10240 | 920/10240 | 83,9% | 97,5% |
| dynamic | 330/10240 | 780/10240 | 91,3% | 97,2% |

A requantização reduziu 1015,6 MiB dos pesos densos enviados à GPU no `full-mixed` e 3092,8 MiB no `full-bench` BF16. O espaço liberado virou cache de especialistas: no chunk 512 o pico sobe 26 MiB porque a cache preenche a folga; no dinâmico o pico cai 206 MiB porque a arena é dimensionada com reservas mais justas.

#### Interpretação

- **Chunk 512:** ganho em todas as métricas de velocidade (19–48%), com custo de 26 MiB de pico. É a melhor configuração absoluta: prefill 2048 em 284,2 tok/s e geração estável em ~39,8 tok/s.
- **Dinâmico:** o pico cai 6,0% e a geração sobe 28–40%, mas o prefill de 2048 regride 17,2%. O log mostra o mecanismo: a arena dinâmica cresce o buffer de prefill para 2048/4096 tokens (530 MB), expulsando 268 slots de especialistas para a RAM a ~3,1 GB/s e trazendo-os de volta. O baseline, preso ao chunk 256, mantinha 330 especialistas quentes e não pagava esse tráfego. É uma regressão de ajuste, não um erro numérico.
- **Comparação com a campanha anterior:** as medianas de A nesta campanha ficaram 3–11% acima da tabela registrada em `PLAN.md` (ex.: pp512 114,85 vs 110,75). A/B foram intercalados no mesmo período, então os deltas pareados são a referência; valores absolutos de campanhas diferentes não devem ser misturados.
- **Natureza do ganho:** B não é apenas um escalonador melhor. A requantização Q4_0 altera os pesos por projeto; parte do ganho vem de menos tráfego de pesos e mais especialistas residentes. A equivalência numérica não é esperada; a perturbação é medida no item 7.

## 6. Validação do BF16

O `full-bench` é o sintético denso BF16 (4462,36 MiB de tensores densos, acima dos 4096 MiB físicos).

| Binário | Modo | Resultado | Pico |
| --- | --- | --- | ---: |
| Baseline | 512 | exit 1 — alocação de 32 MiB com 131 MiB livres violaria a margem de 256 MiB | 3548 MiB |
| Baseline | dynamic | exit 1 — reduziu o chunk até 256 e ainda falhou | 3100 MiB |
| M1 | 512 | exit 0 — pp512 175,9; geração 39,7; pp2048 309,3; geração 41,8 tok/s | 3466 MiB |
| M1 | dynamic | exit 0 — pp512 175,4; geração 38,8; pp2048 313,1; geração 41,4 tok/s | 3234 MiB |

O M1 carrega e gera nos dois modos, com 920 (512) e 780 (dynamic) especialistas residentes, hit rate 98,1%/97,9% e 3092,8 MiB de redução por requantização. São execuções únicas (`--reps 1`), sem par A/B possível porque o baseline não carrega. O critério validado é “carregar e produzir tokens”; não há comparação de velocidade pareada para o BF16.

Revalidação após a correção (execução única com `rustingstrata_m1fix`, `m1fix-bf16-dynamic.{log,json}`): exit 0, 830 especialistas residentes, hit rate 97,9%, pp2048 311,4 tok/s, geração 39,7/40,6 tok/s e chunk máximo 595 (buffer efetivo 512). A primeira execução imediatamente após a suíte de testes teve pp512 60,2 tok/s (provável leitura fria do arquivo de 20 GB); a segunda, com cache morno, deu pp512 150,2 tok/s. O carregamento e a geração do BF16 continuam funcionando com o limite de 1/16.

### Validação em pesos reais do Qwen4 (fechamento de lacuna)

Em 17/12/2026 os pesos reais foram localizados em `/media/helton/arquivos/RustingStrata/exp-qwen4/Qwen4-35B-A3B/UD-IQ4_XS/` (`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, 20.516.282.464 bytes; `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`, 11.520.258.240 bytes), com nomes e tamanhos iguais aos do repositório HF `unsloth/Qwen4-35B-A3B-GGUF` (SHA-256 dos shards não verificado). `info` reconhece `arch: qwen4exp`, 40 camadas, 256 especialistas (8 usados), `n_embd 2048` e tipos densos Q8_0, F32/BF16 e F16.

- **Funcional (`rustingstrata_m1fix`, sem AVX2):** `bench --gpu --pp 512 --tg 32 --reps 1 --ctx 4096 --kv q5 --chunk dynamic --vram-margin 256 --mtp 0 --prefill-cpu --threads 4 --temp 0`: exit 0; chunk dinâmico 256 até 461; 520/10240 especialistas residentes, hit 47,1%; pp512 12,0 tok/s e geração 8,5 tok/s (lento porque o binário oficial não tem AVX2 e o trabalho de CPU fica ~10x mais lento). Logs: `m1real-dynamic.log` e `m1real-dynamic.json`.
- **Qualidade controlada (`rustingstrata_m1fix_avx2`, sha256 `5684bdfe40e7a4b02388e90468d124e1083deec98502babff1ca2b4ccd460f54`, mesma correção com AVX2):** `perplexity --file .../exp-qwen4/prompt_4k.txt --ctx-len 512 --chunks 4 --gpu --kv q5 --chunk 512 --vram-margin 256 --mtp 0 --fixed-experts --prefill-cpu --threads 4`, com `STRATA_EXPERT_MB=845` para fixar 520 especialistas nos dois lados. Sem requant: PPL 5,4280; com `--dense-requant=q4_0+head`: PPL 5,5298 (+1,88% em 1020 tokens pontuados); a requantização reduziu 649,5 MiB de pesos densos enviados à GPU. Ambos exit 0. Logs: `m1real-ppl-ref.log` e `m1real-ppl-requant.log`.
- **Leitura:** em 1 chunk (255 tokens) o PPL oscilou (25,17 → 24,10 no controle; 28,58 → 21,81 no modo dinâmico sem controle, onde a requantização ainda eleva os especialistas residentes de 520 para 910 e altera o caminho `--prefill-cpu`); por isso a avaliação de qualidade usa os 4 chunks controlados. O custo medido da requantização em pesos treinados é pequeno mas real (+1,88% PPL); não foram medidas retenção em contexto longo nem KLD contra o modelo não requantizado.

## 7. Verificação numérica do mini

Sequência fixa de 576 tokens, 287 posições pontuadas, vocabulário de 4096 IDs, pesos aleatórios.

- Caminho host: valores codificados idênticos ao controle nas 287 posições (287/287 top-1).
- `q4_0+head` + perfil STRP + head em host + chunk dinâmico: KLD média 0,001269 nat; MSE 0,002538; maior diferença absoluta 0,3734 nat; top-1 104/287.

O teste mede a perturbação da requantização, não a qualidade do Qwen4 treinado. Como os pesos são aleatórios, a KLD e o top-1 não são representativos do modelo real.

## 8. Build e testes

### Estado atual (correção da regressão)

- Release sem AVX2: `RUSTFLAGS="" cargo build --release --locked --config 'build.rustflags=[]'` concluído em 2m57s, 1 warning pré-existente (`ptq1r_tiles` nunca usado). Binário copiado para `.bench_cache/rustingstrata_m1fix`, sha256 `d6cf326b4b1ffc1ecc8d6b8aaa9ef0b6ce55467f513c46bdc38dedb521c2e235`. `ymm=28894`, idêntico aos binários A e B originais, confirmando ausência de AVX2; o override foi necessário porque `.cargo/config.toml` do repositório liga `target-cpu=native`. O runtime emite o mesmo aviso de binário sem AVX2 observado em A/B.
- `cargo check --workspace --locked --config 'build.rustflags=[]'`: passou (EXIT 0, 22,65 s), 1 warning.
- Teste unitário novo `gpu_model::tests::dynamic_prefill_growth_takes_at_most_a_sixteenth_of_the_pool`: passou (1 passed; 0 failed; 416 filtrados na lib sem AVX2).
- `cargo test --workspace --locked --config 'build.rustflags=[]' --no-fail-fast` (log `/tmp/opencode/fix-tests-all.log`): **838 aprovados, 11 falharam, 21 ignorados** (870 testes; 9 testes condicionados a AVX2 não são compilados nesta configuração, contra 879 no M1). As 10 falhas pré-existentes se repetiram: SenseNova na lib, 3 de tolerância Vulkan em `kernels`, `turboquant_kv_modes` e os 5 de `vulkan_split_kv`. A 11ª, `serve_without_a_model` (`ConnectionReset` em `tests/serve.rs:920`), passou 3/3 em execuções isoladas — flake de conexão sob carga da suíte paralela, não relacionado ao código alterado. Lib isolada: 408 passaram, 1 falhou (SenseNova), 8 ignorados.
- `cargo clippy` e `cargo fmt --check` não foram repetidos após a correção; os resultados do M1 original estão abaixo.

### Marco 1 (histórico)

- Release do M1: `cargo build --release --locked` concluído em 3m12s, 1 warning (`ptq1r_tiles` nunca usado), binário `3c6a52…`, 19:09.
- `cargo check --workspace --locked`: passou (EXIT 0, 54,3 s) após a suíte. O log anterior (`m1-check.log`, 19:01) registrava um erro transitório em `expert_cache.rs:341` já corrigido antes do build de 19:09.
- `cargo clippy --workspace --all-targets --locked`: falhou (EXIT 101) por 1 erro pré-existente em `src/host_attn.rs:63` (`clippy::approx_constant` em `LN_2`, negado por padrão; arquivo não tocado pelo M1), com 757 avisos. Avisos no código novo: `quant/requant.rs` (`chunks_exact` com tamanho constante, `is_multiple_of` manual) e `gpu_model.rs` (linha vazia após doc comment, precedência de operador). Nenhum erro nos arquivos do M1.
- `cargo fmt --all -- --check`: o repositório já não é rustfmt-clean no HEAD (centenas de diffs em `main.rs`, `backend.rs`, `examples/`). O diff do M1 não foi passado por rustfmt; o CI do projeto só executa `cargo build --release --locked`, sem fmt, clippy ou testes.
- `cargo test --workspace --locked --no-fail-fast`: **848 aprovados, 10 falharam, 21 ignorados**, EXIT 101, 4 alvos com falha (log `/tmp/opencode/m1-tests-all.log`):
  - `--lib` (417/1/8): `model::tests::sensenova_loop_mhc_cpu_matches_gpu` — divergência CPU/GPU (max_err 0,0215), já presente na linha de base (corrida de referência da lib: 404/2/8).
  - `--test kernels` (48/3/4): `f16_weight_uploads_as_f32` (Vulkan `gemm_dense` rel err 6,54e-5), `gemv_partial_superblocks_and_q2_0` (Vulkan TQ2_T rel err 4,94e-4) e `vulkan_type_matrix` (Vulkan F32 `gemm_dense` rel err 4,71e-4) — todos falhas de tolerância do backend Vulkan.
  - `--test kv_turbo` (3/1/0): `turboquant_kv_modes` — hash de prefill `q8 4 2 64` = `38727a463707a03a`, fora dos dois valores registrados para T4 e GTX 1660 SUPER; a tabela foi gravada em `main @ e145a23`.
  - `--test vulkan_split_kv` (0/5/0): os cinco testes falham na guarda explícita `--kv turbo* is not ready on Vulkan yet`.

**Atribuição das falhas.** Reconstruí o HEAD (`git archive HEAD`) em `/tmp/opencode/baseline-src` e rodei os testes representativos das falhas não-lib: `f16_weight_uploads_as_f32`, `gemv_partial_superblocks_and_q2_0`, `vulkan_type_matrix`, `turboquant_kv_modes` e `vulkan_split_legacy_and_turbo`. Todos falharam no HEAD com os mesmos valores do M1 (Vulkan rel err 6,54e-5 / 4,94e-4 / 4,71e-4, prefill `38727a463707a03a`, guarda do Vulkan turbo). Somados à falha SenseNova já registrada na linha de base, as 10 falhas são pré-existentes; o M1 acrescentou 12 testes à lib (426 vs 414), todos aprovados.

## 9. Riscos

1. **Pico +26 MiB no chunk 512.** A cache de especialistas ocupa a folga; restam ~630 MiB até 4096 MiB. Configurações com contexto maior ou KV mais largo podem reduzir a margem.
2. **Modo dinâmico ainda ~4% abaixo do fixo 512 no prefill, com 202 MiB menos de pico.** A regressão de −17,2% foi corrigida; restam 273,90 vs 285,50 tok/s no pp2048 e 150,15 vs 155,75 no pp512 entre dinâmico e fixo. O teto de 1/16 foi validado no `full-mixed` sintético desta GTX 1650; prompts muito longos ou outros modelos podem pedir outro teto, ajustável por `calibrate`.
3. **A/B oficial em modelo sintético; qualidade em teste curto real.** As taxas de velocidade do A/B principal usam os pesos aleatórios de `full-mixed`. Em pesos reais do Qwen4 o carregamento e a geração funcionaram e a requantização controlada elevou o PPL em 1,88% (5,4280→5,5298 em 1020 tokens); não há ainda avaliação longa (agulha 8k/16k), KLD contra referência de maior precisão nem A/B de velocidade pareado no modelo real.
4. **Sem AVX2 por comparabilidade.** Os binários A e B foram compilados sem AVX2, com as mesmas flags; o trabalho de CPU dos especialistas fica mais lento que um build nativo. Um build com `target-cpu=native` (AVX2) precisa de comparação própria. A campanha preliminar que misturou B com AVX2 e A sem AVX2 foi rejeitada e está isolada em `rejected-avx2/`.
5. **Requantização é lossy por projeto.** O A/B mede velocidade com pesos alterados; não é uma comparação de mesma saída numérica.
6. **Dez falhas pré-existentes na suíte e um flake de rede.** Uma na lib (`sensenova_loop_mhc_cpu_matches_gpu`, max_err 0,0215) e nove em kernels/prefill Vulkan; reproduzidas no HEAD com os mesmos valores. A suíte atual também registrou uma falha intermitente em `serve_without_a_model` (`ConnectionReset` sob carga da suíte), que passou 3/3 em execuções isoladas. Nenhuma é regressão do M1, mas a suíte não fica verde.

## 10. Lacunas e bloqueios

- **Thread original não recuperada; template e checklist recuperados.** O template obrigatório da seção 24 e a lista de critérios da seção 20 foram recuperados do banco local do OpenCode (`opencode.db`, sessão `ses_d79e88bfaffed0wFQO2H3q9yHX`) e preservados em `PLANO-ENCAMINHAMENTO-RECUPERADO.md`. A thread ChatGPT `6b245f72-9030-83e9-be07-743cee4746b4` continua disponível só como prévia; critérios numéricos/thresholds originais e detalhes do protocolo baseline não foram localizados. O relatório usa o escopo da thread Codex/handoff e do `PLAN.md`; falta o usuário ratificar esse conjunto ou fornecer a thread original.
- **Pesos reais do Qwen4 localizados e validados parcialmente.** Estão em `/media/helton/arquivos/RustingStrata/exp-qwen4/Qwen4-35B-A3B/UD-IQ4_XS/` (tamanhos batem com `unsloth/Qwen4-35B-A3B-GGUF`; hash dos shards não verificado). A validação funcional e de PPL controlado está em §6.1; faltam hash, avaliação de contexto longo/agulha, KLD e A/B de velocidade pareado no modelo real (o A/B oficial do M1 continua sobre o sintético).
- **Commit e autorização.** O commit do Marco 1 (`7c8e5ef2`) e o da correção da regressão (`69224823`) são locais, sem push. O usuário optou por não autorizar o Marco 2 nesta sessão; o Marco 2 não foi iniciado.

## 11. Reprodutibilidade

Hashes (sha256):

- Binário A: `96d6eeecc67686ec432a1e308ffc405cfee9a233d1434a44e369b363176aac57`
- Binário B (M1 inicial): `3c6a526857060da4176900955c37c28ecaf7f7c6592d17177cbcb35068437b16`
- Binário B corrigido (`rustingstrata_m1fix`): `d6cf326b4b1ffc1ecc8d6b8aaa9ef0b6ce55467f513c46bdc38dedb521c2e235`
- Binário B corrigido com AVX2 (`rustingstrata_m1fix_avx2`, usado só na validação de qualidade): `5684bdfe40e7a4b02388e90468d124e1083deec98502babff1ca2b4ccd460f54`
- `full-mixed-00001`: `8c2e35539e9981571fd94228f31b7c570172d56c2e9f10794ed699e16a11ba2e`
- `full-mixed-00002`: `66cb94ec8a89e6577a0f8487d99eae33b818ced3a786ed6ce1cf227932341b5b`
- `full-bench-00001`: `999c7e2b58484228f6c0e89e9242b3328c41e324207fa26bd3391666a62ad137`
- `full-bench-00002`: `66cb94ec8a89e6577a0f8487d99eae33b818ced3a786ed6ce1cf227932341b5b`
- Perfil STRP: `0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628`
- Commit do Marco 1: `7c8e5ef27949b45beb0a4b5a5cdd563be8b8f0cb`
- Commit da correção: `69224823750a59210eb6de05058c7388220fb33f`
- `PLANO-ENCAMINHAMENTO-RECUPERADO.md`: `5a3deb6aa36f6ff83cab272a5bfddf5ec512dd98f5e291f469ad65cd29f176f7`
- `PENDENCIAS-MARCO-2.md`: `293a6fd7b48684e9b58964b34088e3e1d2f96e6e3ec1db2ad303eaf63522f77c`

Ambiente: i5-11300H (4C/8T), 32 GB RAM, GTX 1650 4096 MiB, driver 595.91.07, CUDA/NVRTC 13.5, Rust 1.100.1, AC ligado, governor performance.

Artefatos: `ledger.jsonl` (bruto, 70 execuções: 46 da campanha inicial + 24 `m1fix-*`), `ab-analysis.json` (medianas das duas campanhas), `m1-*.log/json` e `m1fix-*.log/json` (inclui `m1-check.log` e `m1-clippy.log`), `m1real-*.log/json` e `m1real-ppl-*.log` (validação em pesos reais), `PLANO-ENCAMINHAMENTO-RECUPERADO.md`, telemetria `*-gpu.csv`, `m1-mini-numerics.json`, `m1.sha256`, `baseline.sha256`, `M1-REPORT.md`, `PENDENCIAS-MARCO-2.md`, `rejected-avx2/` (campanha descartada e nota).

## 12. Decisão

A regressão de prefill do modo dinâmico foi corrigida no commit local `69224823` e validada em A/B pareado com o mesmo protocolo e as mesmas flags de compilação do Marco 1: o dinâmico agora supera a linha de base em +50,74% no pp2048 e usa 5,12% menos pico, enquanto o chunk 512 mantém os ganhos do M1. O requisito que bloqueava a decisão de continuidade está atendido. A lacuna de pesos reais foi fechada parcialmente em 17/12 (§6.1: o modelo real carrega e gera; a requantização controlada custa +1,88% de PPL); permanecem a ratificação do protocolo/critérios recuperados, a validação longa em pesos reais e os gates de qualidade/AVX2/testes listados em `PENDENCIAS-MARCO-2.md`. O usuário optou por não autorizar o Marco 2 nesta sessão.

**Autorização para Marco 2: NÃO (decisão do usuário; Marco 2 não iniciado).**
