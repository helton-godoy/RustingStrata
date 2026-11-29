# Limites medidos desta máquina

Medição com blocos de 256 MiB e eventos CUDA. A GTX 1650 atingiu 173,24 GB/s de tráfego agregado numa cópia VRAM → VRAM (leitura mais escrita) e 3,05 GB/s numa cópia RAM pinned → VRAM. O SGEMM 4096³ sustentou 1,85 TFLOP/s em FP32 via cuBLAS. São tetos de componentes, com acesso regular e sintético.

- Decode a 40 tok/s exige 25 ms por token. A referência de 35,92 tok/s usa cerca de 27,84 ms. São necessários pelo menos 2,84 ms/token de redução na medição fim a fim.
- Cerca de 581 MiB em pesos roteados seriam acessados por um passo simples do alvo sem reutilização, somando CPU e GPU. Em um caso com aproximadamente 48% dos acessos fora da VRAM, a ordem de grandeza de 280 MiB por passo já custaria aproximadamente 96 ms se fosse transferida pelo PCIe. Daí a importância de manter a execução de misses na CPU.
- Com cerca de 3B parâmetros ativos, somente as multiplicações densas equivalentes dão cerca de 6 GFLOPs por token. Dividir 1,85 TFLOP/s por 6 GFLOPs dá um teto de cálculo idealizado de ~308 tok/s. Atenção, dequantização, preenchimento dos tiles MoE e transferências do prefill reduzem esse número. Os limites de cálculo e de cópia podem se sobrepor parcialmente.

Leitura sequencial da RAM em 512 MiB, com afinidade OpenMP aos núcleos, chegou a 43,06 GB/s em quatro threads. Os dots Q4_K/Q6_K também dequantizam blocos e seguem padrões de acesso ditados pelo roteador. O tempo observado de CPU de 14,63 ms por token gerado inclui o efeito da especulação e da sobreposição.

## Tamanho real dos tensores no GGUF

| Componente | Tráfego de pesos por forward simples |
| --- | ---: |
| Projeções densas do alvo, sem embedding nem saída | 905,05 MiB |
| LM head do alvo, Q6_K | 397,85 MiB |
| Experts selecionados do alvo | 581,25 MiB |
| Projeções densas do MTP, sem LM head | 23,38 MiB |
| Experts selecionados do MTP | 15,56 MiB |

O head tem 248.320 linhas de 2.048 valores. Mesmo supondo 173,24 GB/s de leitura efetiva, só o head custa pelo menos 2,41 ms por chamada de vocabulário completo. No prefill, a projeção de saída roda apenas para a última linha. No decode especulativo, o cálculo do alvo continua completo e os logits do rascunho podem ser restritos a uma lista. O benefício máximo depende de quantas linhas a lista cobre e quantos drafts permanecem aceitos.
