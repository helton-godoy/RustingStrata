# Hardware e limites da bancada

Duas passagens da sonda `hw_ceiling_probe` foram feitas em 17/12/2026 na
bancada (Intel Core i5-11300H, 32 GiB DDR4 em canal único, GTX 1650 Mobile
4096 MiB, SSD NVMe, desktop ativo, AC ligado e governor `performance`):

- a **sonda inicial**, cuja saída original está em
  [`bench/gtx1650/data/baseline/hardware.log`](../../bench/gtx1650/data/baseline/hardware.log)
  e em [`archive/sonda-hardware.md`](archive/sonda-hardware.md);
- a **re-verificação** na caixa de execução, registrada na parte inferior de
  `archive/sonda-hardware.md`.

As duas medem a mesma máquina em contextos de execução diferentes (a segunda
impõe pinagem e políticas de hugepage explícitas). Por isso os valores
absolutos não devem ser misturados; o que importa aqui são as ordens de
grandeza e o efeito relativo de pinagem, THP e concorrência.

## Sonda inicial

Unidades decimais de banda (GB/s = 10⁹ bytes/s).

| Operação | Resultado |
| --- | ---: |
| AVX-512, 1 núcleo fixo | 17,26 GB/s |
| AVX-512, 2 núcleos fixos | 28,54 GB/s |
| AVX-512, 3 núcleos fixos | 31,30 GB/s |
| AVX-512, 4 núcleos fixos, com hugepages | 32,64 GB/s |
| AVX-512, 4 núcleos fixos, sem hugepages | 33,43 GB/s |
| AVX2, 4 núcleos fixos, com hugepages | 34,58 GB/s |
| AVX-512, 4 threads sem pinagem, com hugepages | 21,07 GB/s |
| AVX-512, 8 threads sem pinagem, com hugepages | 29,09 GB/s |
| Cópia na GPU (D2D, leitura + escrita) | 174,60 GB/s |
| GPU FP16 FMA sintético | 4,92 TFLOPS |
| GPU INT8 DP4A sintético | 9,80 TOPS |
| PCIe, memória fixada, host → GPU | 2,79 GB/s |
| PCIe, memória fixada, GPU → host | 3,27 GB/s |
| Concorrente DMA ‖ 3 CPUs | CPU 36,31 GB/s + DMA 2,85 GB/s |
| Concorrente DMA ‖ 4 CPUs | CPU 33,60 GB/s + DMA 2,71 GB/s |
| NVMe `O_DIRECT`, 16 × 4 KiB, `pread` sequencial | mediana 885,3 µs (18 074 IOPS), p95 972,9 µs |
| NVMe `O_DIRECT`, 16 × 4 KiB, `pread` com 16 threads | mediana 342,7 µs (46 686 IOPS), p95 477,9 µs |
| NVMe `O_DIRECT`, 16 × 4 KiB, `io_uring` (1 syscall) | mediana 226,1 µs (70 758 IOPS), p95 299,1 µs |
| NVMe `mmap` `MADV_RANDOM` + `MADV_NOHUGEPAGE` | mediana 1,0 µs*, p95 40,9 µs |

\* O `mmap` mede apenas o acesso à página, possivelmente já presente no page
cache; não representa I/O real de disco. A sonda também não confere cada
resultado individual de I/O. O ensaio térmico de 20 s terminou em 53 °C na
GPU, 1785 MHz de SM e 6000 MHz de memória, com os quatro núcleos amostrados
entre 3688 e 4000 MHz.

## Re-verificação na caixa de execução

| Medição | Valor observado |
| --- | ---: |
| CPU DDR4 AVX-512, 1 thread fixo, sem hugepages | 13,25 GB/s |
| CPU DDR4 AVX-512, 2 threads fixos | 21,20 GB/s |
| CPU DDR4 AVX-512, 3 threads fixos | 24,22 GB/s |
| CPU DDR4 AVX-512, 4 threads fixos, sem hugepages | 25,17 GB/s |
| CPU DDR4 AVX-512, 4 threads fixos, com hugepages | 24,85 GB/s |
| CPU DDR4 AVX2, 4 threads fixos, com hugepages | 24,15 GB/s |
| CPU DDR4 AVX-512, 4 threads sem pinagem | 22,24 GB/s (−10,5%) |
| CPU DDR4 AVX-512, 8 threads sem pinagem | 23,28 GB/s |
| GPU GDDR6 D2D (3,63 GiB alocados) | 174,66 GB/s |
| GPU FP16 FMA | 4,93 TFLOPS |
| GPU INT8 DP4A | 9,83 TOPS |
| PCIe Gen3 ×4 fixada (H2D / D2H) | 2,78 / 3,27 GB/s |
| `DMA ‖ 3 CPU` | CPU 21,92 GB/s, DMA 2,48 GB/s (−10,9%), conjunto 24,40 GB/s |
| `DMA ‖ 4 CPU` | CPU 23,32 GB/s, DMA 2,39 GB/s (−13,9%), conjunto 25,71 GB/s |
| NVMe 16 × 4 KiB `O_DIRECT` aleatório, `pread` sequencial | mediana 920,9 µs (17 374 IOPS), p95 1 221,8 µs |
| NVMe `O_DIRECT` aleatório, `pread` com 16 threads | mediana 392,7 µs (40 746 IOPS), p95 847,5 µs |
| `io_uring_setup` | `ENOSYS` dentro do sandbox; fallback automático para pool de `pread` |
| Ensaio térmico de 20 s | CPU 3,8–4,0 GHz; GPU 1785 MHz, memória 6000 MHz, 51 °C, 19,7 W |

A diferença de banda absoluta entre as duas passagens (por exemplo, 1 thread
fixo em 17,26 vs 13,25 GB/s e 4 threads fixos em 32,64–33,43 vs 25,17 GB/s)
reflete o contexto de execução e a política de memória de cada ensaio. Na
re-verificação, perder a pinagem custou ≈ 10,5% (4 threads sem pinagem: 22,24
vs 24,85 GB/s com hugepages); na sonda inicial a queda foi maior (21,07 vs
32,64 GB/s). Nas duas, 4 threads fixos já saturam o canal.

## O que esses números significam

- **RAM em canal único.** O teto teórico de DDR4-3200 em um canal é ≈ 25,6
  GB/s; a medição de 4 threads fixos (25,17 GB/s na re-verificação) confirma
  que a bancada está limitada por um canal. Quatro núcleos físicos já
  saturam o barramento; adicionar threads SMT não aumenta a banda.
- **Tamanho de um especialista.** Os três tensores Q4_0 de um especialista
  (2048 × 512, 18/32 bytes por peso) somam
  `3 × 2048 × 512 × 18/32 = 1 769 472 bytes` (≈ 1,77 MB). Com 8 especialistas
  ativos em cada uma de 40 camadas, cada token movimenta
  **566 231 040 bytes (≈ 566,2 MB)** de especialistas.
- **Teto condicional de decode lendo tudo da RAM.** A 25,17 GB/s,
  566,2 MB/token daria ≈ **44,5 tok/s** (`25,17 × 10⁹ / 566,2 × 10⁶`). Esse
  número é um teto de leitura fria: se parte dos especialistas está na VRAM,
  o tráfego cai; se todos atravessam o PCIe, o mesmo cálculo a 2,78–3,27 GB/s
  daria ≈ **4,9–5,8 tok/s**.
- **Teto aritmético de prefill.** Para ≈ 3 bilhões de parâmetros ativos e 2
  operações por parâmetro, são ≈ 6 GFLOP por token. Com 4,92 TFLOPS de FP16,
  o teto idealizado é ≈ **820 tok/s** de prefill (6 GFLOP / 4,92 TFLOPS × 10³),
  ignorando dequantização, GEMM real, atenção e sobreposição. Na prática o
  melhor pp512 observado no `full-mixed` nativo foi 245,2 tok/s.
- **Memória da GPU.** A GTX 1650 aparece com 3,63 GiB (3 713–3 719 MiB livres
  com o desktop ativo); o driver reserva o restante. Isso fundamenta a margem
  de 384 MiB do launcher e das campanhas oficiais, bem como o limite de 4 GiB
  para a arena e o cache de especialistas.
- **PCIe e concorrência.** O barramento Gen3 ×4 entrega ≈ 2,8 GB/s de H2D e
  ≈ 3,3 GB/s de D2H. A sonda inicial viu pouco impacto de CPU concorrente
  sobre o DMA (até +2% no total), enquanto a re-verificação mediu 11–14% de
  queda no DMA quando 3–4 núcleos leem RAM ao mesmo tempo. Daí o
  `BusMakespanRouter` medir a contenção na carga em vez de assumir um valor
  fixo.
- **NVMe.** Leituras aleatórias de 4 KiB escalam bem de 1 para 16 threads
  (≈ 885 → 343–393 µs por rajada de 16). No sandbox o `io_uring_setup`
  retornava `ENOSYS`; o motor cai para o pool de `pread` `O_DIRECT` paralelo.
  Fora do sandbox o `io_uring` opera nativamente (o launcher não depende dele).
- **Thermal.** O ensaio de 20 s não mostrou throttling (CPU perto de 4 GHz,
  GPU a 1785 MHz / 6000 MHz e 51–53 °C), mas cobre apenas uma carga curta;
  sessões longas podem reduzir clock por temperatura/potência.

## Implicações para as otimizações

| Evidência | Decisão de projeto |
| --- | --- |
| Banda limitada por um canal e sensível a pinagem | `--pin-mode physical-all` no launcher, workers nos 4 núcleos físicos; `dedicated-host` disponível para isolar o driver. |
| 4 threads fixos saturam a RAM; 8 threads SMT não ajudam | `--threads 4` e pool de CPU do motor dimensionado para os núcleos físicos. |
| Cada especialista frio custa ≈ 1,77 MB e cada token ≈ 566 MB | Cache de especialistas em VRAM (`--vram-margin`), requantização para liberar VRAM e leitura em lote do PLE no NVMe (`--ple-cache-mib`). |
| RAID de H2D ≈ 2,8 GB/s torna o tráfego repetido caro | Preferir residentes em VRAM e usar `--head-host` só quando a projeção em RAM libera espaço útil; requantizar densos reduzindo transferências. |
| `MADV_HUGEPAGE` ajuda em buffers grandes, mas fragmenta | THP seletivo: hugepage em especialistas/T-MAC, `MADV_NOHUGEPAGE` no PLE. |
| NVMe aleatório é latência, não banda | Cache CLOCK de 64 shards e prefetch assíncrono; `io_uring` com fallback por `pread`. |
| Concorrência DMA × CPU varia de ≈ 0% a 14% | `BusMakespanRouter` medido em runtime com sonda de 64 MiB (> LLC de 8 MiB). |
| T-MAC corta bytes, mas aumenta misses/swap | `--cold-q2-lut`/`--cold-q3-lut` ficam opt-in; não são padrão. |

## Como reproduzir a sonda

O binário `bench/gtx1650/scripts/hw_ceiling_probe` não é versionado (é gerado
pelo comando abaixo; o `.gitignore` o exclui). Requer CUDA toolkit (`nvcc`) e,
para o teste de NVMe, um arquivo de escrita temporário (o argumento é
opcional; sem ele, o padrão é `/tmp/qwen4_nvme_probe.bin`).

```sh
nvcc -O3 -arch=sm_75 -Xcompiler "-O3 -march=native -pthread" \
  bench/gtx1650/scripts/hw_ceiling_probe.cu \
  -o bench/gtx1650/scripts/hw_ceiling_probe

# AC ligado, governor performance; execute fora de um sandbox se quiser medir io_uring
bench/gtx1650/scripts/hw_ceiling_probe /tmp/qwen4_nvme_probe.bin
```

A sonda mede banda de RAM com AVX-512/AVX2, D2D e FMA/DP4A na GPU, PCIe
fixado, concorrência DMA‖CPU, 20 s de carga combinada e leituras aleatórias
de NVMe; ela não mede o modelo nem substitui os benchmarks de `bench`.