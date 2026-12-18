# Benchmarks e validação

Todos os números vêm dos dados brutos em [`bench/gtx1650/data/`](../../bench/gtx1650/data/).
Os relatórios originais que descrevem cada campanha estão em
[`archive/`](archive/README.md). Este documento consolida os resultados em
pt-BR e aponta as ressalvas de cada comparação.

## Como ler os resultados

- **Bancada:** Intel Core i5-11300H (4C/8T), 32 GiB de RAM, GTX 1650 Mobile
  4096 MiB, driver 595.91.07, CUDA/NVRTC 13.5, Rust 1.100.1, alimentação AC,
  governor `performance`, desktop ativo.
- **Comando base do `bench`:** `--gpu --backend cuda --pp 512,2048 --tg 64
  --reps 1 --ctx 16384 --kv q5 --mtp 0 --prefill-cpu --threads 4 --temp 0`,
  mais `--chunk 512` ou `--chunk dynamic`, `--vram-margin` conforme a campanha e
  `--json-out`. Os tempos internos excluem carga e compilação de kernels.
- **Protocolo:** processos independentes, perfis de execução isolados por
  processo, cache de cubins compartilhado e telemetria `nvidia-smi` a 1 s. O
  pico de VRAM é o máximo amostrado (pode subestimar o pico instantâneo).
- **Amostras:** o M1 tem 6 pares A/B por modo, com ordem alternada; o M2/M3 tem
  3 rodadas alternadas (n = 3) para o comparativo principal e para as ablações;
  o Swift tem 6 processos por modo/estado.
- **Modelo sintético:** `full-mixed` tem 40 camadas, 256 especialistas (8
  ativos), 10 240 especialistas totais, densos em Q4_0 dentro do próprio GGUF
  (2385,18 MiB de densos enviados à GPU) e PLE de ≈ 4 GiB. `full-bench` tem os
  mesmos especialistas, mas densos BF16 (4462,36 MiB). Os pesos e prompts são
  aleatórios; os números medem desempenho e memória, não qualidade de linguagem.
- **Pareamento:** só faz sentido comparar braços da mesma campanha. Valores
  absolutos variam de uma campanha para outra; o relatório M1 mostra, por
  exemplo, o A de uma campanha em 129,30 tok/s no pp512 e o de outra em 114,85.

## Qualidade e validação funcional

### Mini: CPU × CUDA e perturbação numérica

O `mini` tem 4 camadas, 4 de 16 especialistas ativos por camada e vocabulário
sintético de 4096 IDs.

- `generate` com o prompt `The quick fox`, 4 threads, temperatura zero e 8
  tokens: CPU e CUDA produziram a mesma sequência (`mini-cpu.out` e
  `mini-cuda.out`).
- `score` com 96 IDs de prompt e 8 posições de continuação: os 8 top-5 de
  ambos os backends tiveram log-probabilidades finitas; o argmax coincidiu em
  **7 de 8** posições. Na sétima, CPU escolheu 2050 e CUDA 2885, ambos no
  top-3 nos dois backends (vantagem de 0,01837 nat na CPU e 0,01787 nat em
  CUDA). A maior diferença absoluta entre log-probabilidades dos tokens em
  comum no top-5 foi 0,05675 nat (`mini-input.json`, `mini-*-score.json`).
- Teste numérico com sequência fixa de 576 tokens e 287 posições pontuadas,
  pesos aleatórios: o caminho host reproduziu os valores codificados do
  controle em **287/287** posições. A configuração `q4_0+head` + STRP + head
  em host + chunk dinâmico gerou valores finitos em todas as posições, com KLD
  média de **0,001269 nat**, MSE de 0,002538, maior diferença absoluta de
  0,3734 nat e top-1 coincidente em 104/287 posições
  (`m1-mini-numerics.json`). Como os pesos são aleatórios, isso mede a
  perturbação da requantização, não a qualidade do Qwen4 treinado.

### PPL em pesos reais

Modelo Qwen4-35B-A3B UD-IQ4_XS (Unsloth), `rustingstrata_m1fix_avx2`, 4 chunks
de 512 tokens (1020 pontuados) de `prompt_4k.txt`, `--fixed-experts`,
`STRATA_EXPERT_MB=845` (520 especialistas nos dois lados), `--ctx 4096`,
`--kv q5`, `--chunk 512`, `--vram-margin 256`, `--mtp 0`, `--prefill-cpu`,
`--threads 4` (`m1real-ppl-ref.log`, `m1real-ppl-requant.log`).

| Configuração | PPL (1020 tokens) | Δ | Densos reduzidos |
| --- | ---: | ---: | ---: |
| Sem requantização | 5,4280 | — | — |
| `--dense-requant=q4_0+head` | 5,5298 | **+1,88%** | 649,5 MiB |

Em 1 chunk (255 tokens) o PPL oscilou (25,17 → 24,10 no controle; 28,58 →
21,81 no dinâmico sem controle), por isso a avaliação usa os 4 chunks
controlados. A validação funcional com o binário sem AVX2
(`m1real-dynamic`, 520 especialistas residentes, hit 47,1%) também terminou
com código 0, mas a 12,0 tok/s de prefill e 8,5 tok/s de decode — lentidão
esperada de um build sem AVX2, não um resultado de desempenho.

## M1 — VRAM e requantização

### Campanha da correção (referência do estado atual)

A = `rustingstrata_baseline` (sha256 `96d6ee…`), B = `rustingstrata_m1fix`
(sha256 `d6cf32…`), ambos release sem AVX2. B usa
`--dense-requant=q4_0+head` e `--strp-profile` (perfil STRP v1). 6 pares por
modo, ordem A/B alternada; todos os 24 processos terminaram com código 0.

**Chunk fixo 512** (medianas [mín–máx] em tok/s):

| Métrica | A (baseline) | B (M1 corrigido) | Δ% |
| --- | ---: | ---: | ---: |
| Pico amostrado (MiB) | 3439 | 3465 | +0,76% |
| Prefill 512 | 129,30 [124,5–137,5] | 155,75 [150,2–157,1] | **+20,46%** |
| Geração 512 | 28,05 [27,9–29,1] | 40,35 [40,1–40,6] | **+43,85%** |
| Prefill 2048 | 237,75 [236,6–241,2] | 285,50 [281,7–288,2] | **+20,08%** |
| Geração 2048 | 28,80 [27,8–29,3] | 40,00 [39,6–40,5] | **+38,89%** |

**Chunk dinâmico:**

| Métrica | A (baseline) | B (M1 corrigido) | Δ% |
| --- | ---: | ---: | ---: |
| Pico amostrado (MiB) | 3439 | 3263 | **−5,12%** |
| Prefill 512 | 124,30 [120,3–128,2] | 150,15 [148,6–156,2] | **+20,80%** |
| Geração 512 | 31,10 [30,8–31,9] | 39,90 [39,4–40,0] | **+28,30%** |
| Prefill 2048 | 181,70 [180,8–187,8] | 273,90 [272,0–278,6] | **+50,74%** |
| Geração 2048 | 31,10 [30,7–31,8] | 39,65 [39,3–40,0] | **+27,49%** |

| Modo | Residentes A | Residentes B | Hit rate A | Hit rate B |
| --- | ---: | ---: | ---: | ---: |
| 512 | 290/10240 | 920/10240 | 83,9% | 97,5% |
| dynamic | 330/10240 | 830/10240 | 91,3% | 97,3% |

A requantização reduziu **1015,6 MiB** de densos no `full-mixed`. No modo
dinâmico corrigido, o log registra `prefill host cache: 87 MB`, arena de
1472 MB (pool de 1400 MB; 523 MB fora da arena), chunk máximo de 595 tokens e
buffer efetivo de 512 tokens/132 MB; o prefill desloca 37 slots (pool de 793
slots durante o buffer) e reserva 87 MB de host cache, contra 268 slots
deslocados e 993 MB no M1 anterior.

### Campanha inicial (antes da correção)

A mesma comparação, antes do commit `17c98a0e`, expôs a regressão do modo
dinâmico (o buffer de 2048 tokens/530 MB expulsava 268 slots de especialistas
para a RAM). Números das medianas:

| Chunk / métrica | A (baseline) | B (M1 inicial) | Δ% |
| --- | ---: | ---: | ---: |
| 512 — pico (MiB) | 3440 | 3466 | +0,76% |
| 512 — prefill 512 | 114,85 | 139,25 | +21,25% |
| 512 — geração 512 | 26,90 | 39,80 | +47,96% |
| 512 — prefill 2048 | 238,15 | 284,20 | +19,34% |
| 512 — geração 2048 | 28,30 | 39,80 | +40,64% |
| dynamic — pico (MiB) | 3440 | 3234 | −5,99% |
| dynamic — prefill 512 | 113,75 | 134,25 | +18,02% |
| dynamic — geração 512 | 30,55 | 39,15 | +28,15% |
| dynamic — prefill 2048 | 186,40 | 154,35 | **−17,19%** |
| dynamic — geração 2048 | 31,00 | 39,75 | +28,23% |

A campanha inicial foi preservada em `data/m1/` (`m1-*`, `ab-analysis.json`);
a corrigida, em `data/m1-fix/` (`m1fix-*`). A campanha preliminar `fix-*`,
que misturou B compilado com AVX2 e A sem AVX2, foi **rejeitada** e está
isolada em `data/rejected-avx2/`, com `NOTE.md`; suas linhas não estão no
`ledger.jsonl` principal.

### BF16 (`full-bench`)

O `full-bench` tem 4462,36 MiB de tensores densos, acima dos 4096 MiB
físicos.

| Binário / modo | Resultado | Pico |
| --- | --- | ---: |
| Baseline fixo 512 | exit 1 — alocação de 32 MiB com 131 MiB livres violaria a margem de 256 MiB | 3548 MiB |
| Baseline dinâmico | exit 1 — reduziu o chunk até 256 e ainda falhou | 3100 MiB |
| M1 fixo 512 | exit 0 — pp512 175,9; geração 39,7; pp2048 309,3; geração 41,8 tok/s; 920 residentes; hit 98,1% | 3466 MiB |
| M1 dinâmico | exit 0 — pp512 175,4; geração 38,8; pp2048 313,1; geração 41,4 tok/s; 780 residentes; hit 97,9% | 3234 MiB |
| M1 corrigido dinâmico | exit 0 — pp512 150,2/39,7; pp2048 311,4/40,6 tok/s; 830 residentes; hit 97,9%; chunk máximo 595 | n/d (sem telemetria) |

O relatório original registra 3234 MiB para o dinâmico do M1 inicial; a execução
`m1fix-bf16-dynamic` foi única, sem par A/B e sem CSV de telemetria ou linha no
`ledger.jsonl`, por isso o pico não está disponível. A primeira execução logo
após a suíte de testes teve leitura fria (pp512 60,2 tok/s) contra 150,2 tok/s
na segunda execução com cache morno; o log preservado é o da segunda. O critério
validado no BF16 é “carregar e produzir tokens”, não velocidade pareada.

## M2/M3 — CPU, PLE e host-KV

Binário candidato `rustingstrata_m2m3_native` (sha256 `ce14df…`), build
release full-LTO nativo (`-C target-cpu=native`, AVX-512F/BW/VL/VBMI/VNNI).
Baseline nativo `rustingstrata_baseline_native` (sha256 `3faf26…`). Protocolo
pareado em `full-mixed`, `--chunk 512`, `--pp 512,2048`, `--tg 64`,
`--prefill-cpu`, `--threads 4`, **`--vram-margin 384`**, n = 3 alternado.

> Por que margem 384: com 256 MiB, a campanha exploratória `m2m3-*` deixou
> 920 especialistas na GPU e apenas ≈ 252 MiB livres; `m2m3-c-full-2` falhou
> com `CUDA_ERROR_OUT_OF_MEMORY` a 3445 MiB durante captura/decode (exit 1).
> A variante `m2m3v-*` (também margem 256) falhou em `m2m3v-c-full-1` (exit 1).
> Com 384 MiB, 840 especialistas e pico estável de 3337 MiB, não houve OOM. As
> campanhas exploratórias ficam em `data/m2-m3/` apenas como registro.

### Suíte A — comparativo principal (`--kv q5`)

| Braço | Prompt | Prefill (tok/s) | Decode (tok/s) | GPU esp. / hit | Pico |
| --- | ---: | ---: | ---: | ---: | ---: |
| `m2m3f-a-base` (baseline nativo) | 512 | 123,90 [122,7–124,9] | 18,50 [18,2–18,8] | 210 / 60,9% | 3311 MiB |
| `m2m3f-b-m1avx2` (M1 + AVX-512) | 512 | 185,60 [174,3–191,7] | 41,50 [41,4–41,8] | 840 / 97,3% | 3337 MiB |
| `m2m3f-c-full` (M1+M2+M3) | 512 | **245,20** [244,3–246,9] | **41,90** [41,2–42,0] | 840 / 97,2% | 3337 MiB |
| `m2m3f-a-base` | 2048 | 151,20 [150,7–151,5] | 18,20 [18,0–18,7] | 210 / 60,9% | 3311 MiB |
| `m2m3f-b-m1avx2` | 2048 | 304,40 [304,3–307,5] | 41,50 [41,5–41,7] | 840 / 97,3% | 3337 MiB |
| `m2m3f-c-full` | 2048 | **316,50** [316,1–319,5] | **41,60** [41,3–41,8] | 840 / 97,2% | 3337 MiB |

Ganhos de `c-full`: sobre `b-m1avx2`, **+32,1%** em pp512 e **+4,0%** em
pp2048, com decode ≈ igual (41,9 vs 41,5 e 41,6 vs 41,5) e mesmo pico; sobre
`a-base`, **+97,9%** em pp512 e **+109,3%** em pp2048, com decode **2,26×**
em 512 (41,9/18,5) e **2,29×** em 2048 (41,6/18,2).

### Suíte B — PLE e T-MAC (`--pin-mode physical-all --ple-cache-mib 256` no full)

| Configuração | Prompt | Prefill (tok/s) | Geração (tok/s) | GPU esp. / hit | Observação |
| --- | ---: | ---: | ---: | ---: | --- |
| `c-full` (`--ple-cache-mib 256`) | 512 | 245,20 | 41,90 | 840 / 97,2% | referência |
| `m2m3f-ple0` (`--ple-cache-mib 0`) | 512 | 234,70 [191,5–236,1] | 41,00 [37,6–41,4] | 840 / 97,3% | PLE 256 ganha +4,5% pf / +2,2% dec |
| `c-full` | 2048 | 316,50 | 41,60 | 840 / 97,2% | referência |
| `m2m3f-ple0` | 2048 | 289,50 [283,1–295,8] | 40,90 [40,7–41,0] | 840 / 97,3% | PLE 256 ganha +9,3% pf / +1,7% dec |
| `m2m3f-q2lut` (`--cold-q2-lut`) | 512 | 71,80 [43,6–104,1] | 22,50 [16,8–28,0] | 840 / 92,2% | 9,6 GiB anônimos; 3× mais misses |
| `m2m3f-q2lut` | 2048 | 199,30 [198,6–294,5] | 27,80 [21,8–34,1] | 840 / 92,2% | roteamento alterado em Q4_0 sintético |
| `m2m3f-q3lut` (`--cold-q3-lut`) | 512 | 40,40 [35,8–52,9] | 27,90 [23,2–28,4] | 840 / 93,7% | 13,4 GiB anônimos → swap |
| `m2m3f-q3lut` | 2048 | 213,30 [145,6–235,4] | 10,60 [6,9–12,9] | 840 / 93,7% | thrash de swap (`swpd` ≈ 1,6 GiB) |

O T-MAC com 2 e 3 bits regrediu neste cenário (RAM anônima, modelo inteiro em
Q4_0, 31 GiB de RAM) e não é usado por padrão.

### Suíte C — QSA host-KV em VRAM (`STRATA_KV_HOST=all --kv f16 --pp 4096`)

| Configuração | Prefill (tok/s) | Decode (tok/s) | GPU esp. / hit | Pico |
| --- | ---: | ---: | ---: | ---: |
| `m2m3f-hk0` (`--kv-block-cache-mib 0`) | 261,00 [260,8–264,1] | 27,30 [26,2–27,7] | 890 / 97,5% | 3327 MiB |
| `m2m3f-hk64` (`--kv-block-cache-mib 64`) | **264,20** [264,1–267,6] | **34,20** [34,0–34,3] | 850 / 97,4% | 3327 MiB |

O cache de 64 MiB acelerou o decode em **+25,3%** (34,20/27,30) cedendo 40
slots de especialistas, sem aumentar o pico.

## Swift-Qwen4-35B-A3B IQ4_XS

Shards da revisão `660ec6cb` verificados por SHA-256 e baseline de 6
processos registrados em [`docs/swift-qwen4-iq4-xs.md`](../swift-qwen4-iq4-xs.md).
Cada processo usou perfil de roteamento novo e cache de cubins
compartilhado; o primeiro processo de chunk 512 compilou kernels CUDA antes de
medir e leu disco durante a inferência, o que explica os mínimos baixos.

| Chunk | Prompt | Prefill (tok/s) | Decode (tok/s) | Pico |
| --- | ---: | ---: | ---: | ---: |
| 512 | 512 | 170,80 [23,9–186,1] | 31,90 [2,5–33,9] | 3465 MiB |
| 512 | 2048 | 242,55 [38,7–266,0] | 33,45 [4,2–35,2] | 3465 MiB |
| dynamic | 512 | 144,70 [132,0–158,8] | 31,30 [29,0–33,5] | 3263 MiB |
| dynamic | 2048 | 228,30 [210,7–243,1] | 32,60 [30,6–34,2] | 3263 MiB |

### VNNI de 256 bits (candidato rejeitado)

Controle sha256 `07e6bcb3…`, candidato `ecf4913a…`; 6 processos pareados por
modo, ordem alternada, aquecimentos excluídos. Diferenças com IC 95% percentil
de bootstrap pareado:

| Chunk / prompt | Δ prefill | Δ decode |
| --- | ---: | ---: |
| 512 / 512 | +3,6% [−0,7%; +9,8%] | −2,2% [−5,9%; +8,9%] |
| 512 / 2048 | +0,5% [−3,6%; +5,3%] | +0,3% [−6,1%; +3,1%] |
| dynamic / 512 | +2,2% [−2,5%; +13,8%] | +1,6% [−3,6%; +11,7%] |
| dynamic / 2048 | +2,1% [−2,4%; +5,4%] | +0,9% [−0,9%; +4,5%] |

Microbenchmark `dotn_bench` (1 núcleo, 6 amostras intercaladas, IQ4_XS com
2048 colunas, 8 dots por linha): 588,0 → 603,5 ns; o caminho com dois dots de
quatro ativações ficou em 337,5 ns nos dois. As diferenças de throughput não
sustentam adoção; o patch foi retirado sem commit
(`data/swift/swift-vnni-rejected.patch`).

### A/B do perfil de especialistas (não adotado)

Controle `383b1a7e`, candidato `34d26f8a`, 6 pares por modo e estado. “Frio”
é perfil ausente; “aquecido” é a cópia idêntica do perfil do Swift produzida
pelo baseline fixo (sha256 `ead0a5af…`). A tabela abaixo resume as medianas e
o IC 95% do commit (controle → candidato); a tabela completa está em
[`archive/plano-de-desenvolvimento.md`](archive/plano-de-desenvolvimento.md).

| Estado | Chunk / prompt | Δ prefill | Δ decode |
| --- | --- | ---: | ---: |
| frio | 512 / 512 | +4,1% [+0,2%; +7,0%] | −1,3% [−2,3%; +0,7%] |
| frio | 512 / 2048 | +2,5% [+0,6%; +5,2%] | +0,3% [−1,1%; +1,6%] |
| frio | dynamic / 512 | +1,3% [−4,9%; +8,9%] | −0,8% [−3,0%; +0,3%] |
| frio | dynamic / 2048 | +0,1% [−4,9%; +7,4%] | +0,2% [−1,9%; +2,2%] |
| aquecido | 512 / 512 | −1,8% [−5,5%; +4,3%] | +0,3% [−0,9%; +2,4%] |
| aquecido | 512 / 2048 | −0,9% [−4,9%; +4,3%] | +0,8% [−0,9%; +3,5%] |
| aquecido | dynamic / 512 | −2,8% [−7,0%; +6,5%] | +1,9% [−1,1%; +3,6%] |
| aquecido | dynamic / 2048 | −1,0% [−4,7%; +6,9%] | +0,3% [−4,4%; +1,3%] |

O efeito de **estado** (frio → aquecido, mesmo binário de controle) foi
grande apenas no pp512 com chunk 512: 169,65 → 206,00 tok/s (+21,4%
[+14,0%; +25,8%]); no candidato, 176,65 → 202,35 (+14,5% [+11,1%; +18,8%]).
No dinâmico, 141,90 → 167,90 (+18,3%) no controle e 143,80 → 163,15 (+13,5%)
no candidato. Esse ganho não se generaliza: o perfil foi aprendido no mesmo
workload e o teste usou fração de CPU 0,5 para congelar a escolha CPU/GPU.
Os scores completos (argmax e top-5 em 8 posições) foram idênticos byte a byte
entre os binários em cada estado; frio e aquecido coincidiram em 6/8 argmax.
O gate de melhoria consistente e paridade entre estados não foi atingido.
Nenhuma alteração em CUDA foi feita nessa etapa.

### Isolamento de perfis entre checkpoints

O commit `a1090562` inclui a assinatura dos cabeçalhos e tamanhos dos shards
na chave do perfil. O teste em cache isolado (Swift → Unsloth → Swift) com
`--pp 32` e 8 tokens preservou o perfil Swift e recarregou o perfil correto
na repetição; 12 testes unitários do cache passaram. É um teste curto de
correção, não uma medição de throughput de produção.

## Onde os dados brutos estão

| Pasta em `bench/gtx1650/data/` | Conteúdo |
| --- | --- |
| `baseline/` | `control-*`, `full-bf16-*`, `bf16-*`, `full-info.log`, `hardware.log` — primeiros ensaios e controle do `full-mixed`. |
| `m1/` | `m1-a-*`, `m1-b-*`, `ab-analysis.json` e numerics do mini — campanha inicial do M1. |
| `m1-fix/` | `m1fix-*` (campanha corrigida), `m1fix-bf16-dynamic`, `m1real-*` (funcional e PPL em pesos reais). |
| `m2-m3/` | `m2m3-*` (exploratória), `m2m3v-*` (variante com margem 256), `m2m3f-*` (suíte oficial), `m2m3-native.sha256`. |
| `swift/` | `swift-660ec6cb-base-*`, `swift-vnni-*`, `swift-cache-*`, `swift-cache-score-*.jsonl` e `swift-vnni-rejected.patch`. |
| `mini/` | Logs, saídas e scores `mini-{cpu,cuda}` e `mini-input.json`. |
| `rejected-avx2/` | Campanha `fix-*` descartada, `NOTE.md`, `ab-fix-analysis.json` e `ledger.jsonl` próprio. |
| `manifests/` | SHA-256 de binários baseline/M1/M2-M3 nativos e dos GGUFs sintéticos. |
| `ledger.jsonl` | Linhas de comando, código de saída, pico amostrado, estado de energia e resultado de cada execução oficial. |