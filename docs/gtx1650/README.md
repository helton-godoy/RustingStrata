# Otimizações para GTX 1650 4 GiB e Core i5-11300H

A [edição Helton](edicao-helton.md) reúne o inventário local, a decisão de base e o uso de `tools/helton.sh`.

Esta pasta reúne a documentação das otimizações do RustingStrata para a bancada
de desenvolvimento com **Intel Core i5-11300H** (4 núcleos/8 threads, Tiger Lake,
AVX-512) + **NVIDIA GeForce GTX 1650 Mobile** (TU117, sm_75, 4 GiB) + **32 GiB de
RAM** + SSD NVMe, com o desktop ativo. O objetivo foi executar o **Qwen4-35B-A3B**
(40 camadas, 256 especialistas, 8 ativos por camada; ≈ 31,7 GB em dois shards) em
4 GiB de VRAM sem esconder os custos de qualidade e de memória.

O trabalho está na branch `feat/qwen4-max-perf-gtx1650` do fork,
construída sobre o upstream `RustingStudio/RustingStrata` 1.8.6. O código de
produção ficou em `src/`; os scripts e os dados brutos de cada campanha ficam em
[`bench/gtx1650/`](../../bench/gtx1650/README.md).

Consulte também o [procedimento de atualização e persistência](update-continuity.md).

## Resultados em uma página

Para comparar o merge com a versão anterior e executar o gate de decode, consulte
[Recuperação do decode](merge-recovery.md). O comparativo mais recente está na
[qualificação por carga do release de continuidade](continuity-decode-qualification.md).

| Frente | Comparação | Resultado principal |
| --- | --- | --- |
| **M1 — VRAM** (`e193e063`, `17c98a0e`) | `full-mixed`, 6 pares A/B, mesmo build sem AVX2 | Chunk 512: pp512 **+20,46%**, pp2048 **+20,08%**, decode **+38,9% a +43,9%**. Dinâmico: pp2048 **+50,74%** (273,90 vs 181,70 tok/s), pico **−5,12%** (3263 vs 3439 MiB). |
| **M2/M3 — CPU, PLE e host-KV** (`30ac62bb`, `4cfd12d8`) | `full-mixed`, 3 rodadas alternadas, build nativo AVX-512, margem 384 MiB | **+32,1%** em pp512 e **+4,0%** em pp2048 sobre o M1 AVX-512; **+97,9%** e **+109,3%** sobre o baseline nativo; decode **2,26×–2,29×**; pico estável de 3337 MiB. |
| **M3.2 — PLE e QSA host-KV** | ablações no build nativo | PLE 256 MiB: **+4,5%/+2,2%** (512) e **+9,3%/+1,7%** (2048) em prefill/decode. Host-KV 64 MiB (pp4096, `--kv f16`): decode **+25,3%** (34,20 vs 27,30 tok/s). |
| **M4 — operação** | launcher de produção e servidor | Launcher `bench/gtx1650/scripts/run-qwen4-optimized.sh` com defaults validados; `serve --min-output-tokens` e supervisor OpenCode para continuidade de sessões. |
| **Swift IQ4_XS** | baseline de 6 processos (`660ec6cb`) e experimentos | Baseline registrado em [`docs/swift-qwen4-iq4-xs.md`](../swift-qwen4-iq4-xs.md): 170,80/31,90 tok/s (pp512/decode, chunk 512) e 144,70/31,30 tok/s (dinâmico). VNNI e cache de perfil não atingiram o gate; nenhum foi adotado. |
| **Qualidade** | `mini` sintético e pesos reais | Mini CPU/CUDA: 7/8 argmax iguais, 0,05675 nat de diferença máxima. Em 1020 tokens reais, a requantização Q4_0+head levou a PPL de 5,4280 para 5,5298 (**+1,88%**). |

Os números absolutos variam entre campanhas e modelos; as comparações válidas
são as pareadas de cada campanha. Detalhes e ressalvas estão em
[`benchmarks.md`](benchmarks.md).

## O que foi implementado

- **VRAM e requantização (M1):** `--dense-requant` (Q4_0/Q5_0/Q8_0/IQ4_NL, com
  `+head`), `--head-host`, `--strp-profile` somente leitura, staging de prefill de
  16 para 8 slots em placas ≤ 6 GiB e dimensionamento da arena dinâmica com
  reservas explícitas. A correção `17c98a0e` limita o crescimento do slab de
  prefill a 1/16 do pool de especialistas e escolhe o maior chunk viável por
  busca binária.
- **CPU e barramento (M2):** tabelas bit-plane T-MAC sem `vpgather`
  (`src/tmac.rs`), opções `--cold-lut`, `--cold-q2-lut`, `--cold-q3-lut` e
  `--cold-lut-cache`; afinidade `--pin-mode physical-all`; `MADV_HUGEPAGE` e
  `MADV_NOHUGEPAGE` seletivos; roteador de makespan `DMA || CPU` medido em
  runtime (`src/bus_router.rs`).
- **PLE e QSA (M3):** leitor `io_uring`/`O_DIRECT` com fallback por `pread`
  paralelo, cache CLOCK do PLE (`--ple-cache-mib`, padrão 256) e prefetch
  assíncrono; cache associativo de 32 vias em VRAM para blocos F16 do host-KV
  (`--kv-block-cache-mib`, kernels `hk_*`), com invalidação em
  reset/rollback/restore.
- **Operação (M4 e OpenCode):** launcher com defaults de produção e opções
  `--long-ctx`, `--quality` e `--calibrated`; `--min-output-tokens` no servidor
  para reservar a saída solicitada e logs `budget`; supervisor de continuidade
  de sessões OpenCode (`tools/opencode_continuity.py`) e perfil PT-BR em
  [`examples/opencode/`](../../examples/opencode/README.md).
- **Correções de suporte:** perfis persistentes de especialistas passam a ser
  identificados pela assinatura dos shards (`a1090562`), evitando que o perfil
  de um modelo Qwen4 seja reutilizado por outro; `tests/kernels.rs` cobre
  matvec IQ4_XS na GPU, roteamento e prefill.

## Documentos

| Documento | Conteúdo |
| --- | --- |
| [`optimizations.md`](optimizations.md) | O que cada otimização faz, flags, arquivos de código e decisões de projeto. |
| [`benchmarks.md`](benchmarks.md) | Protocolos, tabelas completas, ablações, qualidade e experimentos não adotados. |
| [`hardware.md`](hardware.md) | Sondas de banda, latência, PCIe, GPU, NVMe e a relação com os limites do modelo. |
| [`CHANGELOG.md`](CHANGELOG.md) | Linha do tempo das campanhas, commits e resultados. |
| [`archive/README.md`](archive/README.md) | Relatórios originais preservados, incluindo material histórico de processo. |
| [`bench/gtx1650/README.md`](../../bench/gtx1650/README.md) | Scripts, dados brutos, manifests e como reproduzir. |
| [`docs/swift-qwen4-iq4-xs.md`](../swift-qwen4-iq4-xs.md) | Shards Swift IQ4_XS fixados por SHA-256 e baseline CUDA. |
| [`examples/opencode/README.md`](../../examples/opencode/README.md) | Perfil OpenCode em PT-BR, reserva de saída e continuidade. |
| [`docs/LOCAL_AGENT.md`](../LOCAL_AGENT.md) | Agente autônomo nativo em Rust, análise prática da janela de contexto, sweep e tuning Debian/Deepin/Ubuntu. |

## Uso rápido

```sh
# compilar os binários release (rustingstrata + agent_probe, nativo AVX-512 e offline)
bench/gtx1650/scripts/run-qwen4-optimized.sh build

# servir com os defaults de produção da GTX 1650 (informe o GGUF ou use --swift/--ud)
MODEL=/caminho/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  bench/gtx1650/scripts/run-qwen4-optimized.sh

# perfis de agente autônomo / código contínuo e calibração
bench/gtx1650/scripts/run-qwen4-optimized.sh serve --swift --coding
bench/gtx1650/scripts/run-qwen4-optimized.sh serve --swift --coding-quality
bench/gtx1650/scripts/run-qwen4-optimized.sh calibrate --swift --calibrate-coding
bench/gtx1650/scripts/run-qwen4-optimized.sh calibrate spec --swift

# benchmark pareado, probe rápido, sweep 8K..32K e auditoria do sistema
MODEL=/caminho/Qwen4-...gguf bench/gtx1650/scripts/run-qwen4-optimized.sh \
  bench --pp 512,2048 --tg 64 --reps 3
bench/gtx1650/scripts/run-qwen4-optimized.sh check
bench/gtx1650/scripts/run-qwen4-optimized.sh sweep --swift 8192 16384 24576 32768

# contexto longo (auto >16384 ou via --long-ctx / --ctx-24k / --ctx-32k), qualidade ou economia de RAM
bench/gtx1650/scripts/run-qwen4-optimized.sh --long-ctx
bench/gtx1650/scripts/run-qwen4-optimized.sh --quality
bench/gtx1650/scripts/run-qwen4-optimized.sh --low-ram

# conferir ambiente e comando sem executar
MODEL=/caminho/Qwen4-...gguf bench/gtx1650/scripts/run-qwen4-optimized.sh --dry-run
```

O launcher aplica por padrão: `--gpu --backend cuda --device 0`,
`--pin-mode physical-all`, `--ple-cache-mib 256`, `--prefill-cpu`,
`--vram-margin 384`, `--dense-requant q4_0+head`, `--ctx 16384`, `--kv q5`,
`--chunk 512`, `--mtp 0`, `--short 32` e `--threads 4`, além de exportar
`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `STRATA_PREFILL_PROTECT=1`,
`STRATA_DIRECT_ROWS=0`, `STRATA_SSD_KEEPALIVE=100`, `STRATA_CUDA_TRIM_STACK=1`
e promover janelas `> 16384` automaticamente para `--long-ctx`. O caminho do
modelo não tem valor padrão portátil: use `--model`, `MODEL`, `--swift`, `--ud`
ou `--auto-model`.

## Escopo e limitações

- O A/B oficial de velocidade usa o **GGUF sintético** `full-mixed` (pesos
  aleatórios, mesma geometria do Qwen4); o modelo real foi usado para carga,
  geração curta e PPL com `--fixed-experts`. Não há A/B pareado de velocidade
  no modelo real.
- A requantização é **lossy** por projeto; o custo medido foi +1,88% de PPL em
  1020 tokens. Contexto longo/agulha e KLD contra referência de maior precisão
  não foram avaliados.
- O A/B do M1 usa builds **sem AVX2** para comparabilidade; o M2/M3 usa o build
  **nativo AVX-512**, sem baseline equivalente para separar só as mudanças de
  compilação. As campanhas são comparadas dentro da própria campanha.
- A suíte de testes tem falhas pré-existentes (Vulkan, SenseNova, `kv_turbo`,
  `vulkan_split_kv`) e um flake de rede em `serve_without_a_model`; `clippy` e
  `fmt` já falhavam no upstream. Nenhuma falha foi atribuída às mudanças.
- Os logs/JSONs em `bench/gtx1650/data/` substituíram caminhos pessoais da máquina
  original pelos placeholders portáteis `<WORKSPACE>`, `<HOME>`, `<DATA_DISK>` e
  `<MEDIA>`, mantendo intactos os nomes de arquivos e as referências aos GGUFs
  que não são versionados. O host-KV e o PLE foram validados em fixtures sintéticas e no
  `mini`; o VNNI e o cache de perfil do Swift foram **rejeitados/não adotados**.
- O perfil STRP `qwen4_strp_ranks.bin` não é distribuído neste repositório; seu
  SHA-256 está em [`bench/gtx1650/data/manifests/m1.sha256`](../../bench/gtx1650/data/manifests/m1.sha256).
- Veja [`docs/HARNESS.md`](../HARNESS.md) para os detalhes do harness autônomo em
  contexto curto (`review_work`, `file_contracts`, `git_rollback`) e [`tools/repo_audit.py`](../../tools/repo_audit.py)
  para auditoria de higiene antes de publicar commits.
