# Bench e dados — GTX 1650 4 GiB (Qwen4)

Esta pasta reúne os scripts e os dados brutos das campanhas de otimização do
Qwen4-35B-A3B para a bancada i5-11300H + GTX 1650 4 GiB + 32 GiB de RAM. A
documentação consolidada (resultados, método e limitações) está em
[`docs/gtx1650/`](../../docs/gtx1650/README.md); aqui ficam o material de
reprodução e a evidência bruta.

## Estrutura

```text
bench/gtx1650/
├── README.md
├── runs/                  # execuções locais novas (ignorado pelo Git)
├── scripts/
│   ├── run-qwen4-optimized.sh
│   ├── measure_baseline.py
│   ├── gen_synth_qwen4.py
│   ├── tune_system_qwen4.sh
│   ├── hw_ceiling_probe.cu
│   ├── swift-cache-analysis.py
│   └── legacy/run_qwen4_gtx1650.sh
└── data/
    ├── ledger.jsonl       # 189 linhas oficiais (exceto a campanha rejeitada)
    ├── opt-qwen4-max/     # campanha opt-qwen4-max: PLAN.md, THEORY.md, best-config.json, configs/, prompts/
    ├── baseline/          # primeiros ensaios, controle full-mixed, BF16 inicial, hardware.log
    ├── m1/                # campanha inicial do M1 + ab-analysis.json + numerics do mini
    ├── m1-fix/            # campanha corrigida (m1fix-*), BF16 corrigido e m1real-* (pesos reais)
    ├── m2-m3/             # m2m3-* (exploratória), m2m3v-* (margem 256) e m2m3f-* (oficial)
    ├── swift/             # baseline 660ec6cb, VNNI, cache de perfil, scores, patch rejeitado
    ├── mini/              # logs, saídas e scores CPU/CUDA do GGUF mini
    ├── rejected-avx2/     # campanha fix-* descartada, nota e ledger próprio (24 linhas)
    └── manifests/         # SHA-256 de binários e GGUFs sintéticos
```

São 684 arquivos de dados (~3,6 MB). Pastas e arquivos de dados são somente
leitura: para novas medições use `bench/gtx1650/runs/` ou outro diretório
(`BENCH_OUT`), e nunca sobrescreva as tags originais.

## Scripts

### `run-qwen4-optimized.sh` — launcher de produção

Substitui o launcher legado. Aplica por padrão:

```text
--gpu --backend cuda --device 0 --pin-mode physical-all --ple-cache-mib 256
--prefill-cpu --vram-margin 384 --dense-requant q4_0+head
--ctx 16384 --kv q5 --chunk 512 --mtp 0 --short 32 --threads 4
```

Na revisão `2.1`, também exporta automaticamente as variáveis de runtime
(`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `STRATA_PREFILL_PROTECT=1`,
`STRATA_DIRECT_ROWS=0`, `STRATA_SSD_KEEPALIVE=100`, `STRATA_CUDA_TRIM_STACK=1`,
`STRATA_CUBIN_CACHE_DIR`) e promove janelas `--ctx > 16384` para `--long-ctx`
(`--no-auto-long-ctx` desativa).

O binário é `target/release/rustingstrata` na raiz do checkout (ou `BIN`), e o
modelo continua sem caminho padrão portátil — informe por `--model CAMINHO.gguf`,
`MODEL`, ou pelos atalhos `--swift` / `--ud` / `--auto-model`.

Modos suportados: `serve` (padrão), `agent`, `calibrate`, `calibrate spec`
(`calibrate-spec`), `bench`, `sweep`, `probe`, `tune`, `check`, `build`, `chat`,
`generate`, `score` e `info`. Perfis de trabalho: `--coding`,
`--coding-quality` (`--opencode`), `--agent-serve`, `--long-ctx` (`--ctx-24k`,
`--ctx-32k`), `--coding-q5-32k`, `--max-context` (`--ctx-256k`), `--quality`,
`--low-ram`, `--calibrated`, `--fast`,
`--calibrate-coding`, `--calibrate-quick`, `--no-requant`, `--requant[=SPEC]`,
`--dry-run`, `--version` e `--log`. A calibração do modelo é lida, não
sobrescrita; o script avisa quando uma flag explícita substitui um valor
calibrado.

```sh
bench/gtx1650/scripts/run-qwen4-optimized.sh build

MODEL=/caminho/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  bench/gtx1650/scripts/run-qwen4-optimized.sh --dry-run

MODEL=/caminho/Qwen4-...gguf bench/gtx1650/scripts/run-qwen4-optimized.sh
MODEL=/caminho/Qwen4-...gguf bench/gtx1650/scripts/run-qwen4-optimized.sh --long-ctx
MODEL=/caminho/Qwen4-...gguf bench/gtx1650/scripts/run-qwen4-optimized.sh --quality
bench/gtx1650/scripts/run-qwen4-optimized.sh serve --swift --coding-quality
bench/gtx1650/scripts/run-qwen4-optimized.sh calibrate --swift --calibrate-coding
```

Para a janela máxima medida nesta máquina, informe o checkpoint Swift `IQ2_S`
e use `--max-context` (alias `--ctx-256k`). O perfil fixa `ctx=262144`, KV
`q2/q2`, chunk `1024`, MTP `0`, especulação desligada, 4 threads, afinidade
`physical-all`, cache PLE de 256 MiB, margem VRAM de 384 MiB, sem requantização
densa e sem `prefill-cpu` por padrão. Esse ponto passou
na calibração e em uma geração curta; ainda não passou por um teste de retrieval
e soak de 256k. Comando:

```sh
MODEL=/caminho/Swift-Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf
bench/gtx1650/scripts/run-qwen4-optimized.sh serve --model "$MODEL" --coding --max-context
```

O perfil é específico ao IQ2_S medido. Com outra quantização, ou com `--kv`,
`--ctx`, `--chunk`, `--mtp` ou `--long-ctx` explícitos, os parâmetros explícitos
prevalecem e o launcher avisa que a combinação não corresponde ao ponto
validado. O perfil de 256k prioriza contexto e cai para cerca de 5,3 tok/s de
decode no agregado da calibração; para menor latência use a janela q5 de 32k.

Para o perfil de programação diário, `--coding-q5-32k` seleciona o ponto de
menor latência da calibração IQ2_S: `ctx=32768`, KV q5, chunk 1024, MTP 0,
especulação desligada, sem requantização densa e sem `prefill-cpu`. A matriz de calibração mediu
73,6 tok/s de prefill e 20,7 tok/s de decode no agregado, com 14 amostras até
o limite de 30 minutos. Ele ativa as opções de serviço para código e não deve
ser combinado com `--max-context`.

```sh
MODEL=/caminho/Swift-Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf
bench/gtx1650/scripts/run-qwen4-optimized.sh serve --model "$MODEL" --coding-q5-32k
```

`--dense-requant q4_0+head` é *lossy* (PPL +1,88% em 1020 tokens reais); use
`--quality` ou `--coding-quality` quando precisar de fidelidade. O script
tenta elevar `ulimit -l` e aplicar `nice`/`ionice` (testando `nice -15` / `-5`
sem falso positivo) quando permitido.

### `measure_baseline.py` — harness de uma medição (protocolo M1)

Executa um processo do `bench` com o protocolo do M1 e preserva comando,
resultado, log e telemetria. Uso:

```text
measure_baseline.py [--reps N] [--binary BIN] [--flag FLAG]... [--env KEY=VALUE]...
                    MODEL {512,dynamic} TAG
```

O comando fixo é `bench --model MODEL --gpu --backend cuda --pp 512,2048
--tg 64 --reps N --ctx 16384 --kv q5 --chunk {512|dynamic} --vram-margin 256
--mtp 0 --prefill-cpu --threads 4 --temp 0 --json-out OUT/TAG.json`, mais as
flags extras (`--flag=--strp-profile=/caminho/...`, `--flag=--dense-requant=q4_0+head`,
etc.). `--env` aceita `CHAVE=VALOR` (por exemplo `STRATA_EXPERT_MB=845`).

- **Saída:** `OUT/TAG.json`, `OUT/TAG.log`, `OUT/TAG-gpu.csv` e
  `OUT/ledger.jsonl`, com `OUT = $BENCH_OUT` (padrão `bench/gtx1650/runs/`).
  Recusa sobrescrever uma tag existente; o lock `CACHE/baseline.lock` serializa
  as medições.
- **Cache:** `CACHE = $BENCH_CACHE` (padrão `<repo>/.bench_cache`), usado para
  `cubin_cache` e para o `XDG_CACHE_HOME` isolado de cada tag.
- **Pré-condições:** o harness verifica AC (`/sys/class/power_supply/AC*/online`)
  e governor `performance` (padrão seguro se os arquivos não existirem), e
  monitora a memória livre do host; aborta se a energia/governor mudar ou se
  restar menos de 1 GiB de RAM. A telemetria é coletada com `nvidia-smi` a cada
  1 s.
- **Protocolo:** no M1 foram 6 processos independentes por modo com
  `--reps 1` e ordem A/B alternada (o `bench` também aceita `--reps N`). O
  padrão do argparse é `--reps 6`, que repete o benchmark dentro do mesmo
  processo — não é o protocolo pareado do M1.
- **Outras campanhas:** o harness fixa `--vram-margin 256`, `--kv q5` e
  `--pp 512,2048`. As campanhas M2/M3 usaram margem 384 e a suíte de host-KV
  usou `--kv f16 --pp 4096`; os comandos exatos de cada execução estão em
  `data/ledger.jsonl` (campo `command`) e podem ser reproduzidos diretamente
  com o binário. O harness continua sendo a forma mais simples de reproduzir
  o A/B do M1 e de criar campanhas novas no mesmo formato.

Exemplo de uma execução no protocolo M1:

```sh
BENCH_CACHE=/tmp/qwen4-cache BENCH_OUT=/tmp/qwen4-runs \
python3 bench/gtx1650/scripts/measure_baseline.py \
  --reps 1 --binary target/release/rustingstrata \
  --flag=--dense-requant=q4_0+head \
  --flag=--strp-profile=/caminho/qwen4_strp_ranks.bin \
  /caminho/full-mixed-00001-of-00002.gguf 512 teste-m1-b
```

### `gen_synth_qwen4.py` — gerador dos GGUFs sintéticos

Gera GGUF v3 em dois shards, com Python padrão, nos modos `mini` (4 camadas,
4 de 16 especialistas ativos), `full-bench` (40 camadas, 8 de 256 ativos,
densos BF16) e `full-mixed` (mesma geometria, densos Q4_0 no arquivo). O
segundo shard contém o PLE (≈ 4 GiB); no `full-mixed`, se
`full-bench-00002-of-00002.gguf` já existir no diretório de saída, ele é
reaproveitado por hardlink — por isso gerar `full-bench` antes torna a geração
do `full-mixed` mais rápida.

```sh
python3 bench/gtx1650/scripts/gen_synth_qwen4.py --mode mini --output /tmp/qwen4-fixtures
python3 bench/gtx1650/scripts/gen_synth_qwen4.py --mode full-bench --output /tmp/qwen4-fixtures
python3 bench/gtx1650/scripts/gen_synth_qwen4.py --mode full-mixed --output /tmp/qwen4-fixtures
```

`--output` tem padrão `.bench_cache` relativo ao diretório atual.
`--strp-profile` (ou `QWEN4_STRP_PROFILE`) é opcional: com o perfil STRP v1,
a variância dos roteadores é ponderada pela posição do especialista no perfil;
sem ele, o script avisa e usa a ordem identidade. Os resultados originais
usaram o perfil `qwen4_strp_ranks.bin` com SHA-256
`0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628`, registrado
em `data/manifests/m1.sha256`; o arquivo **não** é distribuído aqui. Os pesos e
prompts são sintéticos e não representam a qualidade do Qwen4 treinado.

### `tune_system_qwen4.sh` — auditoria e ajustes do sistema

Utilitário separado para a bancada Linux:

```sh
bench/gtx1650/scripts/tune_system_qwen4.sh --check         # somente leitura
bench/gtx1650/scripts/tune_system_qwen4.sh --apply-user    # recomendações de usuário/processo
sudo bench/gtx1650/scripts/tune_system_qwen4.sh --apply-root
sudo bench/gtx1650/scripts/tune_system_qwen4.sh --revert
```

`--apply-root` grava backup em `${XDG_STATE_HOME:-$HOME/.local/state}/qwen4_opt_backup`
para permitir `--revert`. O dispositivo NVMe é `QWEN4_NVME_DEV` (padrão
`nvme0n1`). O script é conservador: `--check` apenas lê o estado.

### `hw_ceiling_probe.cu` — sonda de hardware

Requer `nvcc`; o binário compilado não é versionado. Compilação e uso estão em
[`docs/gtx1650/hardware.md`](../../docs/gtx1650/hardware.md#como-reproduzir-a-sonda).
O argumento opcional é o caminho do arquivo usado no teste de NVMe (padrão
`/tmp/qwen4_nvme_probe.bin`). O resultado original está em
`data/baseline/hardware.log`.

### `swift-cache-analysis.py` — análise do A/B de perfil do Swift

Lê os JSONs de `data/swift/swift-cache-*` (ou o diretório em `GTX1650_DATA`) e
imprime as tabelas de commit (controle vs candidato) e de estado (frio vs
aquecido) com IC 95% de bootstrap pareado:

```sh
python3 bench/gtx1650/scripts/swift-cache-analysis.py
GTX1650_DATA=/outro/diretorio python3 bench/gtx1650/scripts/swift-cache-analysis.py
```

Os scores completos por estado estão em `data/swift/swift-cache-score-*.jsonl`
e os logs em `data/swift/swift-cache-score-*.log`.

### `legacy/run_qwen4_gtx1650.sh`

Launcher legado, mantido apenas para consulta. Ele foi ajustado para encontrar
o binário na raiz do repositório, mas não recebeu as opções novas
(`--long-ctx`, `--quality`, `--calibrated`) nem os defaults revisados. Prefira
`scripts/run-qwen4-optimized.sh`.

## Dados brutos e manifests

| Pasta/arquivo | Conteúdo |
| --- | --- |
| `data/ledger.jsonl` | 189 execuções oficiais: `command`, `run`, `exit_code`, `peak_device_mib_sampled`, `power_start/end`, `log`, `telemetry`, `env_overrides` e `result`. |
| `data/baseline/` | `control-*` (M1 A), `full-bf16-*`, `bf16-*` (falhas de carga), `full-info.log`, `hardware.log`. |
| `data/m1/` | `m1-a-*`/`m1-b-*` (campanha inicial), `ab-analysis.json`, logs numéricos do mini (`m1-mini-*`, `m1-release-mini-*`). |
| `data/m1-fix/` | `m1fix-a-*`/`m1fix-b-*` (campanha corrigida), `m1fix-bf16-dynamic.*`, `m1real-*` (funcional e PPL em pesos reais). |
| `data/m2-m3/` | `m2m3-*` (exploratória), `m2m3v-*` (margem 256, inclui falha), `m2m3f-*` (oficial: `a-base`, `b-m1avx2`, `c-full`, `ple0`, `hk0`, `hk64`, `q2lut`, `q3lut`), `m2m3-native.sha256`. |
| `data/swift/` | `swift-660ec6cb-base-*`, `swift-vnni-*`, `swift-cache-*`, `swift-cache-score-*`, `swift-vnni-rejected.patch`. |
| `data/mini/` | `mini-cpu.*`/`mini-cuda.*` (`generate`), `mini-*-score.*` e `mini-input.json` (`score`). |
| `data/rejected-avx2/` | `fix-*` (24 execuções descartadas), `NOTE.md`, `ab-fix-analysis.json` e `ledger.jsonl` próprio. |
| `data/manifests/` | `baseline.sha256` (baseline sem AVX2 + GGUFs sintéticos), `baseline-native.sha256`, `m1.sha256` (M1, M1 corrigido e perfil STRP), `m2m3-native.sha256`. |

## Requisitos, avisos e o que não está incluído

- **Modelos não são versionados.** Nem os GGUFs sintéticos (`mini-*`,
  `full-bench-*`, `full-mixed-*`), nem o Qwen4 real (Unsloth
  `UD-IQ4_XS`, dois shards de 20 516 282 464 e 11 520 258 240 bytes), nem o
  Swift-Qwen4 IQ4_XS (revisão `660ec6cb`; SHA-256 dos shards em
  [`docs/swift-qwen4-iq4-xs.md`](../../docs/swift-qwen4-iq4-xs.md)). Os
  sintéticos podem ser gerados com `gen_synth_qwen4.py`; os shards dos modelos
  reais precisam ser baixados da origem e conferidos contra os hashes dos
  documentos/manifests.
- **Binários não são versionados.** `rustingstrata_baseline` (sem AVX2),
  `rustingstrata_baseline_native`, `rustingstrata_m1`, `rustingstrata_m1fix`,
  `rustingstrata_m1fix_avx2` e `rustingstrata_m2m3_native` são preservados
  apenas por SHA-256 em `data/manifests/`. Para reproduzir, compile o commit
  correspondente. Atenção: `.cargo/config.toml` liga `target-cpu=native`; o
  A/B do M1 usou builds **sem AVX2** com
  `RUSTFLAGS="" cargo build --release --locked --config 'build.rustflags=[]'`,
  enquanto M2/M3 usaram o build nativo AVX-512. Não misture builds de flags
  diferentes na mesma comparação.
- **Caminhos absolutos e privacidade.** Logs e JSONs originais tiveram caminhos
  pessoais da máquina de testes substituídos pelos placeholders portáteis
  `<WORKSPACE>`, `<HOME>`, `<DATA_DISK>` e `<MEDIA>`, preservando apenas os
  comandos executados e métricas sem credenciais ou dados privados (verificado por
  `tools/repo_audit.py`). Os scripts desta pasta usam caminhos relativos ao
  repositório ou variáveis de ambiente (`BENCH_OUT`, `BENCH_CACHE`, `MODEL`).
- **Perfil STRP.** O `qwen4_strp_ranks.bin` usado nas campanhas oficiais não
  está incluído; sem ele o `gen_synth_qwen4.py` usa ordem identidade e os
  resultados não reproduzem exatamente os dados originais. O SHA-256 do perfil
  original está em `data/manifests/m1.sha256`.
- **Hardware e sistema.** Os números foram coletados em Linux x86_64 com GPU
  NVIDIA sm_75 (GTX 1650), driver 595.91.07, CUDA/NVRTC 13.5, AC ligado e
  governor `performance`, com desktop ativo. Outra GPU, contexto ou desktop
  muda o pico de VRAM e as taxas; o launcher usa margem 384 MiB justamente
  porque 256 MiB causou OOM com o desktop ativo (`m2m3-c-full-2`).
- **Validação de ferramentas.** Antes de usar após edições, rode
  `bash -n` nos scripts shell e `python3 -m py_compile` nos Python; a sonda
  CUDA precisa de `nvcc` e não é executada em CPU.

## Relação com os documentos consolidados

- [`docs/gtx1650/benchmarks.md`](../../docs/gtx1650/benchmarks.md): tabelas e
  interpretação de cada campanha, incluindo as rejeitadas.
- [`docs/gtx1650/optimizations.md`](../../docs/gtx1650/optimizations.md): o que
  cada flag faz e por que foi adotada ou não.
- [`docs/gtx1650/hardware.md`](../../docs/gtx1650/hardware.md): a sonda de
  hardware e seus limites.
- [`docs/gtx1650/CHANGELOG.md`](../../docs/gtx1650/CHANGELOG.md): cronologia dos
  commits e campanhas.
