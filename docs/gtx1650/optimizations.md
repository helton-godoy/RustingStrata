# Otimizações implementadas

Este documento descreve o que foi mudado no código, por que cada mudança
existe e como ela é acionada. Os números completos estão em
[`benchmarks.md`](benchmarks.md); os relatórios originais, em
[`archive/`](archive/README.md).

O princípio comum às quatro frentes é o mesmo: a GTX 1650 tem 4 GiB físicos
(≈ 3.713 MiB livres com o desktop ativo), o modelo tem ≈ 31,7 GB e a RAM
DDR4 single-channel da bancada entrega ≈ 25–33 GB/s. O ganho vem de manter o
que é quente na VRAM, mover para a CPU apenas o que compensa, cortar bytes
transferidos e sobrepor I/O, DMA e CPU sem esconder o custo numérico.

## M1 — VRAM e requantização

Commits: `e193e063` (implementação) e `17c98a0e` (correção da regressão do
modo dinâmico). Principais arquivos: `src/gpu_model/requant.rs`,
`src/quant/requant.rs`, `src/gpu_model.rs`, `src/gpu_model/prefill.rs`,
`src/expert_cache.rs`, `src/cuda/mod.rs`, `src/backend.rs`, `src/main.rs`,
`src/quant/mod.rs` e `docs/USAGE.md`.

### Requantização de matrizes densas no carregamento

`--dense-requant FORMAT[+head]` reencoda matrizes densas elegíveis para
`q4_0`, `q5_0`, `q8_0` ou `iq4_nl` durante a carga. O sufixo `+head` inclui
`output.weight`. O motor preserva tensores que já são menores ou do mesmo
tamanho, roteadores e especialistas roteados; o GGUF é aberto somente para
leitura e nada é regravado em disco.

- No `full-mixed`, a requantização `q4_0+head` reduziu **1015,6 MiB** dos
  pesos densos enviados à GPU; no `full-bench` BF16, **3092,8 MiB**.
- O espaço liberado vira cache de especialistas (290 → 920 residentes no
  chunk 512 do `full-mixed`).
- É uma transformação **com perda**: em pesos reais, a PPL de 1020 tokens
  passou de 5,4280 para 5,5298 (+1,88%) com 649,5 MiB de densos reduzidos.
  Por isso o launcher oferece `--quality` (desliga a requantização e usa
  `--kv q8`) e `--no-requant`.

### Projeção de saída em host (`--head-host`)

A projeção `output.weight` pode ser fixada e mapeada em RAM, inclusive depois
de requantizada. A seleção automática considera CUDA com até 6 GiB e a folga
restante para especialistas. O custo é ler a projeção pelo PCIe a cada token
(≈ 2,8–3,3 GB/s na bancada); o benefício é abrir espaço na VRAM.

### Perfil STRP somente leitura (`--strp-profile`)

O motor aceita um perfil STRP v1 que semeia a ordem inicial dos especialistas
no cache de GPU (`--strp-profile PATH` ou `STRATA_STRP_PROFILE`). O arquivo
não é modificado; as prioridades globais são preservadas e a adaptação em
execução continua ativa. O launcher repassa `--strp-profile` quando definido.

### Staging de prefill e arena dinâmica

- Em placas de até 6 GiB, o staging de prefill cai de 16 para 8 slots por
  grupo, reduzindo buffers temporários.
- O dimensionamento da arena dinâmica passou a calcular explicitamente as
  reservas de cache, QSA e scratch conforme a VRAM disponível, em vez de
  superdimensionar tudo para o teto de contexto.
- A correção `17c98a0e` (após a regressão de −17,2% em pp2048 no modo
  dinâmico) limita o crescimento do slab de prefill a
  `repouso + pool/16` e encontra por busca binária o maior chunk viável para
  aquelas reservas. Na GTX 1650, isso limita o chunk a **595 tokens**; prompts
  de 512 e 2048 usam buffer efetivo de 512 tokens (132 MB), deslocam 37 slots
  e reservam 87 MB de host cache, contra 2048 tokens/530 MB, 268 slots e
  993 MB antes da correção.
- Limites CUDA observados nesta GTX: pilha de 512 B, printf de 256 KiB e
  heap de 4 MiB.

## M2 — CPU, memória e barramento

Commit: `30ac62bb`. Principais arquivos: `src/tmac.rs` (novo),
`src/bus_router.rs` (novo), `src/cpu_moe.rs`, `src/cpu_worker.rs`,
`src/weights.rs`, `src/gguf.rs`, `src/gpu_model/prefill.rs`, `src/main.rs`.

### T-MAC: tabelas bit-plane sem gather

`src/tmac.rs` implementa GEMV de especialistas frios na CPU com tabelas de
consulta (*lookup tables*) em vez de multiplicação direta:

- cada bloco de 32 linhas é empacotado em planos de bits do MSB ao LSB, em
  grupos de 32 ou 64 elementos, com escalas FP16 em pares ímpar/par e vieses
  afins opcionais;
- as ativações são quantizadas uma vez por vetor em LUTs `u8` de soma de 4
  pesos, indexadas por `vpermb` (AVX-512VBMI), `vpshufb` (AVX-512BW) ou
  equivalentes AVX2 — sem `vpgather*`;
- há um formato de cache `TMAC\x00\x01` alinhado a páginas para `mmap`
  persistente.

Flags: `--cold-lut` (precisão automática de 2 a 4 bits),
`--cold-q2-lut` (≈ 2,5 bpw), `--cold-q3-lut` (≈ 3,5 bpw) e
`--cold-lut-cache PATH`.

**Veredito na bancada:** os testes com `--cold-q2-lut` e `--cold-q3-lut` em
RAM anônima com o `full-mixed` (11,8 GiB de especialistas Q4_0 + 31 GiB de
RAM) regrediram de forma acentuada (pp512 71,8 e 40,4 tok/s contra 245,2 do
modo normal; thrash de swap e mais misses). O T-MAC permanece disponível
como opção explícita, mas **não** é ligado pelo launcher nem pelo padrão do
motor.

### Afinidade Tiger Lake (`--pin-mode`)

`--pin-mode` aceita `off`, `physical-all`, `dedicated-host`, `pcores` e
`pcores-smt`. O launcher usa `physical-all`: os workers de especialistas são
fixados nos 4 núcleos físicos (0..3), sem dedicar o núcleo 0 ao driver. O
modo `dedicated-host` (alias de `--pin`) reserva o núcleo físico 0 e irmãos
SMT para a thread do host. Na sonda, quatro núcleos fixos superaram a execução
sem pinagem em ≈ 10,5% de banda. O ganho de M2/M3 com `physical-all` +
roteador + PLE foi de +32,1% em pp512 sobre o M1 AVX-512.

### Huge pages seletivas

Buffers de especialistas e T-MAC recebem `MADV_HUGEPAGE`; o tensor
`per_layer_token_embd.weight` (PLE) recebe `MADV_NOHUGEPAGE` para não
fragmentar a memória com páginas gigantes. O sistema da bancada está com
`transparent_hugepage/enabled=[madvise]` e `defrag=[madvise]`, então as
políticas são aplicadas no `mmap` sem depender de THP global `always`.

### Roteador de makespan `DMA || CPU` (`src/bus_router.rs`)

O `BusMakespanRouter` mede na carga `DMA sozinho`, `DMA || CPU` e o trabalho
concorrente com um buffer de 64 MiB (acima da LLC de 8 MiB) e estima a banda
conjunta. A partir de um modelo de custo residual, escolhe o subconjunto de
especialistas faltantes que minimiza o makespan do prefill (e a fatia de host
share), suprimindo o offload de CPU quando a contenção no barramento custa
mais do que a CPU adiciona.

Um bug de ordenação foi corrigido em `pick_cpu_experts`: os retornos
antecipados de supressão aconteciam depois de ordenar `missed` por
`(early, rows, Reverse(e))`, deixando o vetor fora de ordem por ID quando
`observe()` suprimia o offload em camadas tardias; isso invertia `lo..hi`
em `prefill.rs` e causava `CUDA_ERROR_OUT_OF_MEMORY` na camada 37. A
validação passou a ocorrer antes da ordenação e há `sort_unstable()` em
todos os caminhos.

## M3 — PLE e QSA host-KV

Commit: `4cfd12d8` (mais ajuste de contagem de kernels em `b6361bf1`).
Principais arquivos: `src/io_uring_direct.rs` (novo), `src/model.rs`,
`src/gpu_model.rs`, `src/gpu_model/prefill.rs`, `src/cuda/kernels.cu`,
`src/cuda/mod.rs`, `src/backend.rs`, `src/main.rs`.

### M3.1 — Cache e prefetch do PLE

O PLE (`per_layer_token_embd.weight`, ≈ 4 GiB no Qwen4 real) é lido de forma
esparsa a cada token. O motor agora combina:

- leitor em lote com `io_uring` e `O_DIRECT`, com fallback automático para um
  pool de 8 threads fazendo `pread` paralelo quando `io_uring` não está
  disponível (na caixa de execução o `io_uring_setup` retornava `ENOSYS`);
- cache CLOCK de 64 shards de linhas comprimidas, orçado por
  `--ple-cache-mib` (padrão 256 MiB; `0` desliga);
- `PlePrefetcher` assíncrono que antecipa linhas durante o prefill em
  múltiplos chunks, sem bloquear a GPU.

Com `--ple-cache-mib 0` como controle, o cache de 256 MiB rendeu +4,5% de
prefill e +2,2% de decode em prompt 512, e +9,3%/+1,7% em prompt 2048. No
`mini`, `--ple-cache-mib 16` e `0` produziram saída idêntica bit a bit.

O launcher usa `--ple-cache-mib 256` por padrão e `--long-ctx` combina
`STRATA_KV_HOST=all`, `--kv f16` e `--kv-block-cache-mib 64`.

### M3.2 — Cache de blocos do host-KV em VRAM

Quando o KV vive na RAM (`STRATA_KV_HOST`), a QSA precisa buscar blocos a
cada passo. O motor ganhou um cache associativo de 32 vias em VRAM, com
substituição CLOCK, para blocos F16 de 4 posições:

- `--kv-block-cache-mib N` define o orçamento (padrão `0`; o launcher usa
  `64` em `--long-ctx`);
- kernels CUDA `hk_reset_cache`, `hk_probe_resolve` e `hk_fill` resolvem e
  preenchem os blocos;
- blocos de cauda/parciais (`blk >= step[0] / 4`) e conflitos de overflow vão
  para slots `bypass`, preservando a correção;
- o cache é invalidado em `reset`, `rollback` e `restore_state` e entra na
  chave do grafo CUDA (bit 53) para não reutilizar um grafo com layout
  diferente.

No `mini` (`STRATA_KV_HOST=all`), `--kv-block-cache-mib 16`, `1` (sob
evicção) e `0` (inclusive com `--spec-type ngram-simple`) produziram saída
idêntica bit a bit. Em `pp4096` com `--kv f16`, `64` MiB elevou o decode de
27,30 para 34,20 tok/s (+25,3%), com 850 especialistas residentes contra 890
e o mesmo pico de 3327 MiB.

## M4 — Operação, launcher e extras

### Launcher `run-qwen4-optimized.sh`

`bench/gtx1650/scripts/run-qwen4-optimized.sh` substitui o launcher legado
(`scripts/legacy/run_qwen4_gtx1650.sh`). Defaults de produção:

```text
--gpu --backend cuda --device 0
--pin-mode physical-all
--ple-cache-mib 256
--prefill-cpu
--vram-margin 384
--dense-requant q4_0+head
--ctx 16384 --kv q5 --chunk 512 --mtp 0 --short 32 --threads 4
```

Ele aceita `--long-ctx` (KV em RAM + `--kv f16` + cache de blocos de 64 MiB),
`--quality` (sem requantização, `--kv q8`), `--calibrated` (usa chunk, MTP,
short e threads da calibração do modelo), `--dry-run`, `--version`, `--log`,
`--model`, `--host`, `--port` e repassa argumentos extras ao motor. Lê a
calibração do modelo sem sobrescrevê-la e avisa quando uma flag explícita
substitui um valor calibrado. Eleva `ulimit -l` e aplica `nice`/`ionice`
quando permitido. O caminho do binário é o `target/release/rustingstrata` da
raiz do checkout; o modelo deve ser informado por `--model` ou `MODEL`.

`bench/gtx1650/scripts/tune_system_qwen4.sh` é um utilitário separado
(`--check`, `--apply-user`, `--apply-root`, `--revert`) para auditar e ajustar
governor, `vm.swappiness`, THP, `io_uring`, scheduler/read-ahead do NVMe e
persistência da GPU, com backup das mudanças de root.

### Reserva de saída no servidor e continuidade OpenCode

Dois commits de operação foram adicionados à branch:

- `21dab096` — `--min-output-tokens N` no servidor: rejeita com HTTP 400 uma
  requisição cuja saída disponível (`contexto − prompt`, limitada por
  `--max-tokens` e pelo pedido) seja menor que o mínimo configurado, em vez
  de gerar uma resposta truncada sem aviso. Logs `budget` registram contexto,
  prompt, pedido, efetivo e o motivo de término (`context`, `server`,
  `request`). O preset OpenCode reserva até 3072 tokens de saída. O supervisor
  `tools/opencode_continuity.py` acompanha eventos de sessão, grava
  checkpoint local (objetivo, resumo, referências, estado do Git) e retoma a
  sessão em falha de compactação, estouro de contexto ou término por
  comprimento, respeitando um limite de retomadas.
- `bf848541` — perfil OpenCode em PT-BR em `examples/opencode/`
  (`opencode.json`, `opencode-ptbr.md`, `rustingstrata.toml`, README).

Essas mudanças não alteram o cálculo dos modelos; melhoram a confiabilidade
de sessões longas de agente no servidor local.

## Swift IQ4_XS — experimentos avaliados e não adotados

O baseline do Swift-Qwen4-35B-A3B IQ4_XS (revisão `660ec6cb`) foi registrado
em [`docs/swift-qwen4-iq4-xs.md`](../swift-qwen4-iq4-xs.md) com os shards
fixados por SHA-256 e o log de 6 processos. Sobre ele foram testados dois
candidatos, nenhum adotado:

1. **VNNI de 256 bits (`_mm256_dpwssd_epi32` no lugar de `vpmaddwd` +
   `vpaddd` em IQ4_XS).** Passou a paridade bit a bit das linhas AVX2
   empacotadas e dos tiles de múltiplos tokens, mas o A/B pareado de 6
   processos por modo não confirmou ganho: as diferenças de prefill e decode
   tiveram intervalos de confiança incluindo zero e o microbenchmark ficou em
   588,0 → 603,5 ns. O candidato foi retirado sem commit; o patch está em
   `bench/gtx1650/data/swift/swift-vnni-rejected.patch`.
2. **A/B do perfil de especialistas.** O candidato reutilizava um perfil de
   cache; não houve ganho consistente (cold e warm alternando sinais) e o
   gate de melhoria consistente e paridade entre estados não foi atingido.
   Os scores completos (argmax e top-5) foram idênticos byte a byte entre os
   binários, para cada estado, e frio vs aquecido coincidiu em 6/8 argmax.

O único cambio de produção dessa frente foi o **isolamento de perfis**
(`a1090562`): a chave do perfil persistente passou a incluir a assinatura dos
cabeçalhos e tamanhos dos shards. Antes, modelos Qwen4 diferentes (Swift e
Unsloth) compartilhavam `profile-qwen4exp-40x256-912.f32`. O teste de
isolamento em cache (Swift → Unsloth → Swift) preservou o perfil e os 12
testes unitários do cache passaram. O teste CUDA adicional cobre IQ4_XS GPU
matvec, roteamento e prefill (`a53b3574`).

## Decisões e trade-offs

| Decisão | Motivo |
| --- | --- |
| Margem de VRAM **384 MiB** no launcher e no A/B de M2/M3 | Com 256 MiB, o desktop ativo deixou ≈ 252 MiB livres e o `full-mixed` com 920 especialistas falhou por OOM (`CUDA_ERROR_OUT_OF_MEMORY` a 3445 MiB). Com 384 MiB, 840 especialistas e pico de 3337 MiB, sem OOM. |
| Requantização **ligada por padrão** no launcher, mas com `--quality` | Ganho de VRAM e velocidade é grande, mas o custo é perda de qualidade mensurável (+1,88% de PPL). O launcher avisa no `--help`; quem precisa de fidelidade usa `--quality`. |
| `--chunk 512` no launcher | O modo fixo 512 é ≈ 4% mais rápido no prefill que o dinâmico (285,5 vs 273,9 tok/s no pp2048, M1 sem AVX2) e tem pico 3465 vs 3263 MiB. O dinâmico ajuda quando a prioridade é VRAM; use `--chunk dynamic`. |
| `--ple-cache-mib 256` | Ganho pequeno porém consistente em prefill e decode, com custo de 256 MiB de RAM; desligável com `--ple-cache-mib 0`. |
| `--kv-block-cache-mib 64` só em `--long-ctx` | O cache só faz sentido com KV na RAM; em 64 MiB acelera o decode em +25,3% e cede 40 slots de especialistas sem alterar o pico. |
| T-MAC 2/3 bits **não** padrão | Em RAM anônima com o modelo inteiro em Q4_0, o ganho de banda não compensa o aumento de misses e a pressão de swap. Fica como opt-in para cenários com especialistas realmente frios. |
| VNNI e cache de perfil Swift **não** adotados | Ganho não confirmado com IC 95% incluindo zero. |
| A/B do M1 sem AVX2; M2/M3 nativo | O build do repositório liga `target-cpu=native`; para comparar M1 sem contaminar por flags, A e B foram compilados com `RUSTFLAGS="" cargo build --release --locked --config 'build.rustflags=[]'`. O M2/M3 foi medido no build nativo AVX-512, com o baseline nativo correspondente (`baseline-native`). |