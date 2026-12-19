# Sonda de hardware — 17 de dezembro de 2026

Uma execução em alimentação AC, governor performance e GPU sem processo de computação no início. Máquina com desktop ativo. Saída original em `hardware.log`. Unidades decimais de banda.

| Operação | Resultado |
| --- | ---: |
| AVX-512, 1 / 2 / 3 / 4 núcleos fixos | 17,26 / 28,54 / 31,30 / 32,64 GB/s |
| AVX-512, quatro núcleos fixos, sem hugepages | 33,43 GB/s |
| AVX2, quatro núcleos fixos, hugepages solicitadas | 34,58 GB/s |
| Cópia na GPU, leitura + escrita | 174,60 GB/s |
| Kernels sintéticos FP16 FMA / INT8 DP4A | 4,92 TFLOPS / 9,80 TOPS |
| PCIe, memória fixada, host → GPU / GPU → host | 2,79 / 3,27 GB/s |
| CPU + DMA concorrentes, 3 núcleos / 4 núcleos | 36,31 + 2,85 / 33,60 + 2,71 GB/s |
| Leitura direta NVMe, 16 × 4 KiB, mediana sequencial / 16 threads / io_uring | 885,3 / 342,7 / 226,1 µs |

O ensaio térmico de 20 s terminou em 53 °C na GPU, a 1785 MHz, e entre 3688 e 4000 MHz nos quatro núcleos amostrados. Isso cobre apenas carga curta. A latência de mmap inclui páginas possivelmente presentes no page cache. Os microkernels FMA e DP4A medem operações simples, e a sonda não confere cada resultado de I/O individualmente.

## Relação com o modelo sintético completo

Os três tensores Q4_0 de um especialista somam 3 × 2048 × 512 × 18/32 = 1.769.472 bytes. Com oito escolhas em cada uma de quarenta camadas, são 566.231.040 bytes de pesos de especialistas por token. Se todos fossem lidos só na RAM a 33,43 GB/s, o limite desse componente seria 59,0 tok/s. Se todos atravessassem PCIe a cada token, seria 4,93 tok/s. Residência em VRAM, cálculo na CPU, pesos densos, atenção e sobreposição mudam o tempo real. Esses limites condicionais não predizem a taxa de geração.

Para 3 bilhões de parâmetros ativos e duas operações por parâmetro, 4,92 TFLOPS / 6 GFLOP por token ≈ 820 tok/s seria o teto aritmético idealizado de prefill só em FP16. O ensaio não mede GEMM de prefill com dequantização ou execução híbrida.

## Re-verificação `hw_ceiling_probe` (caixa de execução, AC + governor `performance`)

| Medição | Valor observado |
| --- | ---: |
| CPU DDR4 AVX-512, 1t / 2t fixo / 3t fixo / 4t fixo (0..3) sem hugepages | 13,25 / 21,20 / 24,22 / 25,17 GB/s |
| CPU DDR4 4t fixo hugepages / 4t AVX2 fixo / 4t sem pin / 8t sem pin | 24,85 / 24,15 / 22,24 (-10,5%) / 23,28 GB/s |
| GPU CUDA (3,63 GiB): GDDR6 D2D / FP16 FMA / INT8 DP4A | 174,66 GB/s / 4,93 TFLOPS / 9,83 TOPS |
| PCIe Gen3 x4 (pinned): H2D / D2H | 2,78 / 3,27 GB/s |
| Concorrente `DMA \|\| 3 CPU` | CPU = 21,92 GB/s, DMA = 2,48 GB/s (-10,9%), conjunta = 24,40 GB/s |
| Concorrente `DMA \|\| 4 CPU` | CPU = 23,32 GB/s, DMA = 2,39 GB/s (-13,9%), conjunta = 25,71 GB/s |
| NVMe 16 × 4 KiB `O_DIRECT` aleatório (`pread` seq / `pread` 16 threads) | mediana 920,9 µs (17.374 IOPS, p95 1.221,8 µs) / 392,7 µs (40.746 IOPS, p95 847,5 µs) |
| `io_uring_setup` dentro do sandbox | `ENOSYS` (exige pool paralelo `pread` `O_DIRECT` como fallback automático) |
| Ensaio térmico de 20 s | CPU 3,8–4,0 GHz; GPU 1785 MHz / 6000 MHz mem / 51 °C / 19,7 W |

Nota sobre o barramento DDR4: 25,17 GB/s em 4 núcleos físicos é compatível com DDR4 single-channel (teto teórico DDR4-3200 = 25,6 GB/s). Com 566,2 MB de pesos Q4_0 por token (8 especialistas ativos × 40 camadas), o teto teórico de leitura fria cai para ≈ 44,5 tok/s em Q4_0 e sobe proporcionalmente ao reduzir bits/peso (ex.: `--cold-q2-lut` em M2 corta o tráfego de especialistas frios em ~53%) e ao evitar perda de pinagem (-10,5%).

