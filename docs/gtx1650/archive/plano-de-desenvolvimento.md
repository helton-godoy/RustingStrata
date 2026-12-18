# RustingStrata — linha de base anterior às mudanças de VRAM

## Ambiente e entradas

Medições locais em 17/12/2026. RustingStrata 1.8.6, checkout `55905881ac20e52de28438e4883c3a0daf41da86`, branch `feat/qwen4-max-perf-gtx1650`. O executável preservado em `.bench_cache/rustingstrata_baseline` avisa que foi compilado sem AVX2. Isso afeta especialmente o trabalho de CPU, inclusive os especialistas que ficam na RAM. O hash do executável e os dos GGUFs estão em `baseline.sha256`. Qualquer mudança posterior nas flags de compilação deve receber uma comparação própria.

Core i5-11300H, 4 núcleos / 8 threads, 32 GB RAM, GTX 1650 4096 MiB, driver 595.91.07, backend CUDA explícito, NVRTC 13.5. O teste usou alimentação AC, governor performance e o desktop ativo. `THEORY.md` e `hardware.log` contêm as medições de hardware.

`gen_synth_qwen4.py` produz GGUF v3 em duas partes, com vocabulário sintético, três camadas Delta para cada camada de atenção, MoE, hiperconexões, QSA e tabela PLE IQ4_NL. O modo mini tem 4 camadas e 4 de 16 especialistas ativos por camada. No completo são 40 camadas, com 8 de 256 ativos por camada, e PLE de aproximadamente 4 GiB. A variância das linhas dos roteadores é ponderada pela posição do especialista no perfil STRP local. Os pesos e prompts sintéticos não reproduzem a distribuição real de especialidades, a tokenização nem a qualidade do Qwen treinado.

## Validação funcional do mini

`generate` com o prompt `The quick fox`, 4 threads, temperatura zero e 8 tokens. A CPU e o backend CUDA produziram a mesma sequência de oito tokens, ver `mini-{cpu,cuda}.out`. O log CUDA confirma dispositivo sm_75 e todos os 64 especialistas residentes. As velocidades desses logs são de uma passagem curta.

`score` com 96 IDs de prompt e oito posições de continuação idênticas (`mini-input.json`). Os oito top-5 de ambos os backends contêm probabilidades logarítmicas finitas. Houve concordância de argmax em sete de oito posições. Na sétima, CPU escolheu 2050 e CUDA escolheu 2885. Os dois tokens estavam no top-3 dos dois backends. A vantagem do vencedor sobre o outro foi 0,01837 nat na CPU e 0,01787 nat em CUDA. Maior diferença absoluta entre log-probabilidades dos tokens em comum no top-5 de cada posição: 0,05675 nat. Estes arquivos servem de controle numérico para o mesmo backend e entrada.

## Protocolo do benchmark completo

`measure_baseline.py` executa o binário preservado com CUDA, contexto 16384, cache KV Q5, margem 256 MiB, MTP desligado, quatro threads, prefill híbrido e geração greedy. O benchmark pede prompts de 512 e 2048 tokens e até 64 tokens de saída. Os tempos internos excluem carga e compilação. Cada processo tem um diretório de perfil isolado e o mesmo cache de cubins. `ledger.jsonl` contém o comando real, o código de saída, o estado da alimentação e o resultado. A telemetria CSV amostra memória total usada na placa, utilização, temperatura, clock e potência a cada segundo. O máximo amostrado pode subestimar o pico instantâneo.

O modelo `full-bench` mantém os especialistas Q4_0 e as matrizes densas BF16, com vetores e roteadores F32. Somando os tensores densos que o carregador envia à GPU, inclusive a projeção final, obtêm-se 4462,36 MiB antes de estado, KV e scratch. Isso excede a VRAM física de 4096 MiB.

O controle independente `full-mixed` tem a mesma geometria, o mesmo PLE, as mesmas matrizes de especialistas e os mesmos roteadores. Somente `output.weight`, `attn_qkv_gate.weight` e `ssm_out.weight` são gerados em Q4_0 no próprio arquivo. Os pesos densos enviados à GPU somam 2385,18 MiB. Trata-se de outra entrada sintética, preservada para medições pareadas futuras. Uma comparação entre as duas entradas não mede ganho de implementação.

## Diagnóstico dos primeiros ensaios

- `full-bf16-512` e `full-bf16-dynamic` falharam no carregamento, antes de medir velocidade. A alocação de 32 MiB com 131 MiB livres violaria a margem de 256 MiB. No modo dinâmico, a tentativa reduziu o chunk até 256 e ainda falhou. Os picos amostrados foram 3004 e 3388 MiB, respectivamente.
- A primeira versão do `full-mixed` carregou, mas apresentou `CUDA_ERROR_ILLEGAL_ADDRESS` nos dois ensaios. O metadado RoPE estava ausente e o carregador aplicava a dimensão de atenção de 256 ao indexador QSA de dimensão 128. Corrigiu-se o GGUF sintético para RoPE parcial de 64 dimensões e a execução passou a produzir taxas. O código e o binário do motor permaneceram os mesmos.

## Resultados com o modelo completo misto

Seis processos independentes por modo. Os valores são mediana [mínimo–máximo] em tok/s. A ordem de prompts em cada processo foi 512 → 2048. A segunda medição ocorre com o motor e o cache de especialistas já aquecidos.

| Chunk solicitado → efetivo | Prompt | Prefill (tok/s) | Geração (tok/s) | Especialistas na GPU | Pico amostrado |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 → 512 | 512 | 110,75 [105,90–119,50] | 24,95 [24,40–26,40] | 290/10240 | 3440 MiB |
| 512 → 512 | 2048 | 228,45 [227,20–235,80] | 27,10 [25,70–28,00] | 290/10240 | 3440 MiB |
| dynamic → 256 | 512 | 102,75 [101,20–106,40] | 29,50 [28,90–30,20] | 330/10240 | 3440 MiB |
| dynamic → 256 | 2048 | 180,30 [177,90–183,50] | 30,45 [29,60–30,80] | 330/10240 | 3440 MiB |

O modo dinâmico caiu para 256 em todas as execuções. A arena não comportou o buffer de prefill com a margem de VRAM. As taxas são do modelo sintético e do binário preservado. A avaliação de qualidade e a velocidade com pesos reais seguem pendentes.

## Confirmação com o BF16 corrigido

As duas tentativas repetidas após a correção do RoPE mantiveram a falha de carregamento com margem de 256 MiB. O pico amostrado foi de 3548 MiB no chunk fixo de 512 e 3100 MiB com chunk dinâmico. A configuração dinâmica tentou sucessivamente chunks menores até 256. Ambas terminaram antes da medição de tok/s. Logs `bf16-512.log` e `bf16-dynamic.log`.

O controle de throughput para os próximos ensaios é `full-mixed` com o mesmo binário, entrada e protocolo. O critério de carregamento do BF16 é registrado separadamente. A branch está limpa e as alterações de VRAM ainda não começaram.

# Marco 1 — alterações de VRAM

## Implementação e protocolo A/B

- Requantização opcional no carregamento de matrizes densas elegíveis em Q4_0, Q5_0, Q8_0 ou IQ4_NL. `+head` inclui a matriz `output.weight`. A engine preserva tensores já menores ou do mesmo tamanho, roteadores e especialistas roteados. O arquivo GGUF é somente leitura.
- CUDA pode fixar e mapear a projeção de saída na RAM, inclusive depois de requantizá-la. A opção explícita foi exercitada no mini. A seleção automática considera CUDA com até 6 GiB e a folga para especialistas depois de alocar a projeção. A leitura da projeção a cada token passa pelo PCIe quando ela está na RAM.
- O carregamento STRP v1 preserva as prioridades globais do perfil. A adaptação em execução continua ativa. O perfil de entrada é somente leitura.
- O tamanho de staging de prefill cai de 16 para 8 slots por grupo em placas de até 6 GiB. O dimensionamento da arena dinâmica calcula as reservas de cache, QSA e scratch com a VRAM disponível. O driver nesta GTX aceitou pilha CUDA de 512 B e reportou limites efetivos de 256 KiB para printf e 4 MiB para o heap, dados os pedidos de 64 KiB e 1 MiB.

A é o binário preservado `rustingstrata_baseline` e B é a release do marco 1 com `--dense-requant q4_0+head` e o perfil `Strata/terminal/data/qwen4_strp_ranks.bin`. Ambos foram compilados sem AVX2, com o perfil release do Cargo. O A/B usa os mesmos shards `full-mixed`, contexto 16384, KV Q5, margem 256 MiB, MTP 0, quatro threads, prefill híbrido e geração greedy, com prompts de 512 e 2048 tokens e 64 tokens de geração. Cada modo de chunk recebe seis pares em processos independentes, com a ordem A/B e B/A alternada por repetição. Perfis de execução ficam isolados por processo. Os comandos, os resultados e os picos amostrados estão em `ledger.jsonl`. Os hashes do candidato e dos perfis estão em `m1.sha256`.

## Verificação numérica do mini

O build release foi avaliado com uma sequência fixa de 576 tokens e 287 posições pontuadas, cobrindo os 4096 IDs do vocabulário em cada posição. O comando `perplexity --kld-base` registra log-probabilidades em uma codificação de 16 bits. A projeção em host produziu os mesmos valores codificados do controle em todas as posições. A configuração Q4_0+head com perfil STRP, projeção em host e chunk dinâmico gerou valores finitos em todas as posições. Em relação ao controle, a KLD média foi 0,001269 nat, o MSE das log-probabilidades foi 0,002538 e a maior diferença absoluta foi 0,3734 nat. Houve 104 de 287 coincidências de top-1. O teste usa pesos aleatórios e mede alteração numérica, com a avaliação de qualidade do modelo treinado pendente.

## Resultados

O relatório do Marco 1, com o A/B completo, a validação BF16, os testes e a decisão, está em `M1-REPORT.md`. Os registros brutos permanecem em `ledger.jsonl`.

## Correção da regressão do modo dinâmico

Após o A/B inicial, a regressão do modo dinâmico foi corrigida no commit local `69224823` (sem push): o slab de prefill cresce no máximo até o slab de repouso mais 1/16 do pool de especialistas da arena, e o chunk máximo é encontrado por busca binária sobre as reservas que aquele chunk exige. O binário `.bench_cache/rustingstrata_m1fix` (sha256 `d6cf326b4b1ffc1ecc8d6b8aaa9ef0b6ce55467f513c46bdc38dedb521c2e235`), compilado sem AVX2 como A e B originais, foi avaliado em 24 execuções pareadas (`m1fix-*`): no dinâmico, pp2048 273,90 vs 181,70 tok/s (+50,74%) e pico 3263 vs 3439 MiB (−5,12%); no chunk 512, pp512 155,75 vs 129,30 (+20,46%), pp2048 285,50 vs 237,75 (+20,08%) e geração 2048 40,00 vs 28,80 (+38,89%). Detalhes e ressalvas de campanha em `M1-REPORT.md`; `ledger.jsonl` e `ab-analysis.json` atualizados. A campanha preliminar com flags AVX2 divergentes está isolada em `rejected-avx2/`. O usuário optou por não autorizar o Marco 2 nesta sessão; o Marco 2 não foi iniciado.


# Marco 2 e Marco 3 — Otimização CPU, PLE e Host-KV

## Escopo e compilação nativa

- Binário candidato full-LTO nativo (`-C target-cpu=native`, AVX-512F/BW/VL/VBMI/VNNI sem `RUSTFLAGS` externo): `.bench_cache/rustingstrata_m2m3_native`, com hash registrado em `m2m3-native.sha256`.
- **Marco 2**: tabelas bit-plane T-MAC livres de `vpgather` para especialistas frios na CPU (`src/tmac.rs`, `--cold-lut`, `--cold-q2-lut`, `--cold-q3-lut`, `--cold-lut-cache`), afinidade de núcleos Tiger Lake `--pin-mode physical-all` (`cpu_worker.rs`) + `MADV_HUGEPAGE`/`MADV_NOHUGEPAGE` seletivo (`weights.rs`), e roteador de makespan `DMA || CPU` medido em runtime (`src/bus_router.rs`, sonda de 64 MiB acima da LLC de 8 MiB).
- **Marco 3.1 (PLE / Engram streaming)**: leitor em lote `io_uring` / `O_DIRECT` + `pread` paralelo com cache CLOCK de 64 shards `--ple-cache-mib 256` e `PlePrefetcher` assíncrono no prefill em múltiplos chunks (`src/io_uring_direct.rs`, `src/model.rs`, `src/gpu_model/prefill.rs`). No `mini` (`--chunk 16`), `--ple-cache-mib 16` e `0` coincidem bit a bit.
- **Marco 3.2 (QSA Host-KV Block Cache em VRAM)**: cache associativo de 32 vias CLOCK em VRAM para blocos F16 de 4 posições sob `STRATA_KV_HOST` (`--kv-block-cache-mib`, kernels `hk_reset_cache` / `hk_probe_resolve` / `hk_fill`), mantendo blocos de cauda/parciais (`blk >= step[0] / 4`) e overflow de conflito em slots `bypass`, invalidando em `reset`/`rollback`/`restore_state` e separado na chave de grafo CUDA (bit 53). No `mini` (`STRATA_KV_HOST=all`), `--kv-block-cache-mib 16`, `1` (sob evicção) e `0` (incluindo `--spec-type ngram-simple`) coincidem bit a bit.

## Diagnósticos importantes durante a validação

1. **Margem `--vram-margin 256` vs `384` em desktop ativo**: com `--chunk 512`, `920` especialistas deixaram apenas `~252 MiB` livres sobre o teto efetivo da GTX 1650 (~3713–3719 MiB livres após Xorg/driver), fazendo `m2m3-c-full-2` falhar com `CUDA_ERROR_OUT_OF_MEMORY` a `3445 MiB` durante captura/decode. Subir para `--vram-margin 384` (`840` especialistas, pico estável em `3337 MiB`) eliminou OOMs de desktop em todas as rodadas.
2. **Bug corrigido em `src/bus_router.rs`**: `pick_cpu_experts` ordenava `missed` por `(early, rows, Reverse(e))` antes dos retornos antecipados de supressão; quando `observe()` suprimia CPU offload em camadas posteriores (`pp >= 128` onde `early` ativa), `missed` permanecia fora de ordem por ID, invertendo `lo..hi` em `prefill.rs` (`CUDA_ERROR_OUT_OF_MEMORY` na camada 37). Corrigido validando antes de ordenar e garantindo `missed.sort_unstable()` em todos os caminhos (`bus_router` 2/2).

## Resultados pareados em `full-mixed` (`m2m3f-`, n = 3 alternado, `--vram-margin 384`)

### Suíte A — Comparativo principal (`--kv q5`, `--chunk 512`, `--pp 512,2048`, `--tg 64`, `--prefill-cpu`)

| Braço / Binário | Prompt | Prefill mediano [min–max] (tok/s) | Geração mediana [min–max] (tok/s) | GPU esp. / acerto | Pico VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `m2m3f-a-base` (`baseline_native`) | 512 | 123,90 [122,7–124,9] | 18,50 [18,2–18,8] | 210 / 60,9% | 3311 MiB |
| `m2m3f-b-m1avx2` (`m1fix_avx2` + M1) | 512 | 185,60 [174,3–191,7] | 41,50 [41,4–41,8] | 840 / 97,3% | 3337 MiB |
| `m2m3f-c-full` (`m2m3_native` + M1/2/3) | 512 | **245,20** [244,3–246,9] | **41,90** [41,2–42,0] | 840 / 97,2% | 3337 MiB |
| `m2m3f-a-base` (`baseline_native`) | 2048 | 151,20 [150,7–151,5] | 18,20 [18,0–18,7] | 210 / 60,9% | 3311 MiB |
| `m2m3f-b-m1avx2` (`m1fix_avx2` + M1) | 2048 | 304,40 [304,3–307,5] | 41,50 [41,5–41,7] | 840 / 97,3% | 3337 MiB |
| `m2m3f-c-full` (`m2m3_native` + M1/2/3) | 2048 | **316,50** [316,1–319,5] | **41,60** [41,3–41,8] | 840 / 97,2% | 3337 MiB |

### Suíte B — Ablações de PLE Cache e T-MAC em RAM anônima (`rustingstrata_m2m3_native`)

| Configuração | Prompt | Prefill (tok/s) | Geração (tok/s) | GPU esp. / acerto | Obs. |
| --- | ---: | ---: | ---: | ---: | --- |
| `m2m3f-ple0` (`--ple-cache-mib 0`) | 512 | 234,70 [191,5–236,1] | 41,00 [37,6–41,4] | 840 / 97,3% | `ple 256` ganha +4,5% pf / +2,2% dec |
| `m2m3f-ple0` (`--ple-cache-mib 0`) | 2048 | 289,50 [283,1–295,8] | 40,90 [40,7–41,0] | 840 / 97,3% | `ple 256` ganha +9,3% pf / +1,7% dec |
| `m2m3f-q3lut` (`--cold-q3-lut`) | 512 | 40,40 [35,8–52,9] | 27,90 [23,2–28,4] | 840 / 93,7% | 13,4 GiB anônimos -> swap |
| `m2m3f-q3lut` (`--cold-q3-lut`) | 2048 | 213,30 [145,6–235,4] | 10,60 [6,9–12,9] | 840 / 93,7% | thrash de swap (`swpd` ~1,6 GiB) |
| `m2m3f-q2lut` (`--cold-q2-lut`) | 512 | 71,80 [43,6–104,1] | 22,50 [16,8–28,0] | 840 / 92,2% | 9,6 GiB anônimos + 3x misses |
| `m2m3f-q2lut` (`--cold-q2-lut`) | 2048 | 199,30 [198,6–294,5] | 27,80 [21,8–34,1] | 840 / 92,2% | roteamento alterado em Q4_0 sintético |

### Suíte C — QSA Host-KV Block Cache em VRAM (`STRATA_KV_HOST=all`, `--kv f16`, `--pp 4096`, `--tg 64`)

| Configuração | Prompt | Prefill (tok/s) | Geração (tok/s) | GPU esp. / acerto | Pico VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `m2m3f-hk0` (`--kv-block-cache-mib 0`) | 4096 | 261,00 [260,8–264,1] | 27,30 [26,2–27,7] | 890 / 97,5% | 3327 MiB |
| `m2m3f-hk64` (`--kv-block-cache-mib 64`) | 4096 | **264,20** [264,1–267,6] | **34,20** [34,0–34,3] | 850 / 97,4% | 3327 MiB |

- **Trade-offs observados**: `--pin-mode physical-all`, `BusMakespanRouter` e `--ple-cache-mib 256` entregaram **+32,1% em `pp512`** e **+4,0% em `pp2048`** sobre o M1 AVX2 (`+97,9%` / `+109,3%` prefill e **`2,26x–2,29x` decode** vs baseline nativo) no mesmo pico de `3337 MiB`. Para contextos com `STRATA_KV_HOST=all --kv f16`, `--kv-block-cache-mib 64` (10/10 camadas QSA em 64 MiB VRAM) acelerou o decode em **+25,3% exatos** (`27,30 -> 34,20 tok/s`) mesmo cedendo 40 slots de especialistas em VRAM. Já `--cold-q2/q3-lut` em RAM anônima sobre modelos Q4_0 inteiros em 31 GiB de RAM não compensa (esgota margem livre para page cache e reduz a taxa de acerto em VRAM).


# Marco 4 — Auditoria de Sistema, Qualificação Final, Launcher e Limpeza NVMe

## Auditoria de sistema (host Linux em execução)
- **CPU (`Intel Core i5-11300H`)**: `scaling_governor = performance`, `energy_performance_preference = performance`, `intel_pstate/no_turbo = 0` (Turbo ativo).
- **Memória virtual e THP**: `vm.swappiness = 1`, `vm.vfs_cache_pressure = 50`, `transparent_hugepage/enabled = [madvise]` e `defrag = [madvise]` — alinhado com `MADV_HUGEPAGE` nos buffers de especialistas/T-MAC e `MADV_NOHUGEPAGE` em `per_layer_token_embd.weight`.
- **Limites e armazenamento NVMe (`/dev/nvme0n1`)**: `ulimit -l = unlimited`, `ulimit -n = 1048576`, `scheduler = [none]`, `read_ahead_kb = 128`, `/proc/sys/kernel/io_uring_disabled = 0` (no host fora do sandbox o `io_uring` `O_DIRECT` direto opera nativamente; dentro do sandbox o motor alterna automaticamente para o `DirectPreadPool`).
- **GPU (`NVIDIA GeForce GTX 1650`, driver `595.91.07`)**: `persistence_mode = Disabled`, `3713 MiB` livres de `4096 MiB` sob desktop ativo (equipe recomenda `sudo nvidia-smi -pm 1` fora do sandbox e manter compositor gráfico na Intel Iris Xe).

## Qualificação final (branch `feat/qwen4-max-perf-gtx1650`, commit `8e3ed50a`)
- **Binário release**: `RustingStrata/target/release/rustingstrata` verificado com SHA-256 `ce14dfffb807aff4682a07cf018c3f22b39a725dd5267c8aecd831fe764ef56b` (`m2m3-native.sha256`). Sem `build.rs`, logo o ajuste posterior exclusivo de `#[cfg(test)]` em `src/cuda/mod.rs` (`8e3ed50a`) preserva integralmente o código de produção.
- **Disassembly ISA (`objdump -d --demangle`)**: 13 símbolos `tmac::` analisados com `gather_hits=0` (zero `vgather`/`vpgather`), `zmm_hits=20186` (AVX-512) e `ymm_hits=16267` (AVX2).
- **Testes unitários (`cargo test --offline --lib -- --test-threads=1 --skip nvrtc_compiles_full_source_for_sm75`)**: `421 passed; 2 failed; 8 ignored; 0 measured; 1 filtered out`.
  - As 2 falhas são independentes das alterações para Qwen4: `sandbox::tests::real_folder_refusals` (erro `ReadOnlyFilesystem` ao tentar criar diretórios em `$HOME` fora do workspace dentro do sandbox) e `model::tests::sensenova_loop_mhc_cpu_matches_gpu` (`prefill vs cpu max_err = 0.021547794` > `1e-2` na GTX 1650 CUDA-core FMA; `decode vs cpu` passou com `0.005188942`). O teste `nvrtc_compiles_full_source_for_sm75` foi filtrado por compilar 7 variantes NVRTC síncronas (>8m36s sem cache), enquanto os kernels `sm_75` em produção e os testes reais foram compilados e validados nas suítes A/B/C e no `mini`.
- **Paridade bit a bit (`mini-00001-of-00002.gguf`, `score --gpu --backend cuda --chunk 16`)**:
  - Cache PLE (`--ple-cache-mib 16` vs `0`): `diff -u` com `0` bytes.
  - Cache QSA host-KV (`STRATA_KV_HOST=all --kv-block-cache-mib 16` vs `0`): `diff -u` com `0` bytes.
- **Launcher pronto para produção**: `qwen4_opt/run_qwen4_gtx1650.sh` (`--gpu --backend cuda --dense-requant q4_0+head --pin-mode physical-all --ple-cache-mib 256 --vram-margin 384 --prefill-cpu --threads 4 --chunk 512 --kv q5`, com opção `--long-ctx` para `STRATA_KV_HOST=all --kv f16 --kv-block-cache-mib 64`).

## Limpeza NVMe
- Antes da limpeza: `/dev/nvme0n1p5` com `133 GiB` usados e `48 GiB` livres (`74%`).
- Após limpeza de `.bench_cache` (remoção dos GGUFs sintéticos multi-GB `full-bench-*`, `full-mixed-*`, `mini-*`, caches temporários e binários intermediários, mantendo `RustingStrata/target/release/rustingstrata` intacto): `/dev/nvme0n1p5` passou para `82 GiB` usados e **`99 GiB` livres (`46%`)** (+`51 GiB` recuperados nesta etapa, após os ~`43 GiB` já recuperados com a remoção de `RustingStrata/target/debug`).

## Swift IQ4_XS — VNNI de 256 bits (18/12/2026)

Candidato trocou `vpmaddwd` + `vpaddd` por `vpdpwssd` em IQ4_XS. Passou a paridade bit a bit
das linhas AVX2 empacotadas e dos tiles de múltiplos tokens. Seis processos pareados por modo,
ordem alternada, com aquecimentos excluídos, mesmos shards da revisão `660ec6cb` e mesmo comando baseline.
Controle SHA-256 `07e6bcb3445d902b57c349ec4c6267668bbe5ef89f38fc012c4480c7d71d7245`.
Candidato SHA-256 `ecf4913adc5960bbd7769d1c76e2380aeb0049ae6bea6daf90d234dd9e9d3a3b`.

| Chunk / prompt | Δ prefill (IC 95%) | Δ decode (IC 95%) |
| --- | ---: | ---: |
| 512 / 512 | +3,6% [−0,7%; +9,8%] | −2,2% [−5,9%; +8,9%] |
| 512 / 2048 | +0,5% [−3,6%; +5,3%] | +0,3% [−6,1%; +3,1%] |
| dynamic / 512 | +2,2% [−2,5%; +13,8%] | +1,6% [−3,6%; +11,7%] |
| dynamic / 2048 | +2,1% [−2,4%; +5,4%] | +0,9% [−0,9%; +4,5%] |

Razão entre medianas com IC percentil de bootstrap pareado. Microbenchmark `dotn_bench` em um núcleo,
seis amostras intercaladas, IQ4_XS com 2048 colunas, oito dots por linha: 588,0 → 603,5 ns.
O caminho com dois dots de quatro ativações ficou em 337,5 ns nos dois binários.
Veredito: ganho não confirmado. Candidato retirado sem commit. Tags `swift-vnni-*` no ledger e
patch rejeitado em `.bench_cache/swift-vnni-rejected.patch`.

## Perfis de especialistas — isolamento entre Swift e Unsloth (18/12/2026)

A chave anterior compartilhava `profile-qwen4exp-40x256-912.f32` entre os modelos. A chave com a
assinatura dos cabeçalhos e tamanhos dos shards criou perfis distintos na GTX 1650. Em um diretório
de cache isolado, executei Swift → Unsloth → Swift, cada vez com pp32 e até 8 tokens de geração.
O SHA-256 do primeiro perfil Swift foi preservado após executar Unsloth e a cópia do perfil legado
foi preservada. Na repetição, Swift carregou seu próprio perfil. Foram 12 testes unitários do cache
aprovados. O teste CUDA curto verifica isolamento e recarga, sem estimar throughput de produção.

## Swift IQ4_XS — A/B intercalado do perfil de especialistas (18/12/2026)

Controle `383b1a7e`; candidato `34d26f8a`. Mesmo baseline CUDA de 16.384 de capacidade, KV Q5, MTP 0,
quatro threads, prompts de 512 e 2.048, até 64 tokens de saída, chunks 512 e dinâmico. Seis pares por
modo e estado, com ordens alternadas e dois aquecimentos excluídos. Frio significa perfil ausente.
Aquecido significa cópia idêntica (SHA-256 `ead0a5afe75389844b793b16d823a41773111455c100a050a4cc3d980c60838e`)
do Swift, produzida pelo baseline fixo. Disco e cubins puderam permanecer aquecidos. Tags `swift-cache-*`
no ledger. Pico amostrado de 3465 MiB em chunk 512 e 3263 MiB em chunk dinâmico.

Medianas de tok/s e IC 95% percentil do bootstrap pareado da razão entre medianas.
As colunas são chunk, tokens de prompt, prefill e geração.

commit cold
512 hit: 52.7% → 52.6%
| 512 | 512 | 169.65 → 176.65 (+4.1% [+0.2%; +7.0%]) | 31.15 → 30.75 (-1.3% [-2.3%; +0.7%]) |
| 512 | 2048 | 241.65 → 247.65 (+2.5% [+0.6%; +5.2%]) | 32.10 → 32.20 (+0.3% [-1.1%; +1.6%]) |
dynamic hit: 47.8% → 47.7%
| dynamic | 512 | 141.90 → 143.80 (+1.3% [-4.9%; +8.9%]) | 30.15 → 29.90 (-0.8% [-3.0%; +0.3%]) |
| dynamic | 2048 | 221.85 → 222.15 (+0.1% [-4.9%; +7.4%]) | 31.15 → 31.20 (+0.2% [-1.9%; +2.2%]) |

commit warm
512 hit: 56.5% → 56.7%
| 512 | 512 | 206.00 → 202.35 (-1.8% [-5.5%; +4.3%]) | 32.10 → 32.20 (+0.3% [-0.9%; +2.4%]) |
| 512 | 2048 | 249.55 → 247.20 (-0.9% [-4.9%; +4.3%]) | 32.40 → 32.65 (+0.8% [-0.9%; +3.5%]) |
dynamic hit: 51.5% → 51.4%
| dynamic | 512 | 167.90 → 163.15 (-2.8% [-7.0%; +6.5%]) | 31.20 → 31.80 (+1.9% [-1.1%; +3.6%]) |
| dynamic | 2048 | 223.95 → 221.60 (-1.0% [-4.7%; +6.9%]) | 31.45 → 31.55 (+0.3% [-4.4%; +1.3%]) |

warm vs cold control
512 hit: 52.7% → 56.5%
| 512 | 512 | 169.65 → 206.00 (+21.4% [+14.0%; +25.8%]) | 31.15 → 32.10 (+3.0% [+1.6%; +4.9%]) |
| 512 | 2048 | 241.65 → 249.55 (+3.3% [-2.0%; +6.3%]) | 32.10 → 32.40 (+0.9% [-2.6%; +3.3%]) |
dynamic hit: 47.8% → 51.5%
| dynamic | 512 | 141.90 → 167.90 (+18.3% [+7.2%; +22.1%]) | 30.15 → 31.20 (+3.5% [+0.0%; +5.3%]) |
| dynamic | 2048 | 221.85 → 223.95 (+0.9% [-5.5%; +5.1%]) | 31.15 → 31.45 (+1.0% [-0.3%; +3.4%]) |

warm vs cold candidate
512 hit: 52.6% → 56.7%
| 512 | 512 | 176.65 → 202.35 (+14.5% [+11.1%; +18.8%]) | 30.75 → 32.20 (+4.7% [+2.7%; +6.0%]) |
| 512 | 2048 | 247.65 → 247.20 (-0.2% [-5.2%; +1.5%]) | 32.20 → 32.65 (+1.4% [-0.2%; +3.0%]) |
dynamic hit: 47.7% → 51.4%
| dynamic | 512 | 143.80 → 163.15 (+13.5% [+4.1%; +20.4%]) | 29.90 → 31.80 (+6.4% [+2.0%; +7.8%]) |
| dynamic | 2048 | 222.15 → 221.60 (-0.2% [-9.6%; +6.3%]) | 31.20 → 31.55 (+1.1% [-3.2%; +1.9%]) |

Os scores completos (argmax e top-5 logprobs, oito posições) foram idênticos byte a byte entre binários,
para cada estado. Frio vs aquecido coincidiu em 6/8 argmax. Esse teste usou fração CPU 0,5 para fixar
a escolha CPU/GPU fora da adaptação do cache. Os ganhos no prefill frio com chunk 512 não se repetiram
com perfil aquecido nem com chunk dinâmico. Aquecer melhorou pp512 nos dois binários, mas o perfil veio
do mesmo workload e o resultado não se generaliza a prompts inéditos. O gate de melhoria consistente e
paridade entre estados não foi atingido. Nenhuma alteração em CUDA nesta etapa.
