# Clocks e desempenho do Swift Qwen 4

## Conclusão

O turbo nativo já opera. Na amostra de carga a GTX 1650 manteve 1.785 MHz no núcleo e 6.000 MHz na memória. Não houve indicação de limitação por potência ou temperatura nas amostras. Não foi aplicado overclock. O serviço voltou à configuração original de 49.152 tokens, KV q8, quatro threads e MTP 1.

## Evidências

- GPU: limite padrão de 50 W, máximo informado de 85 W. A amostra ativa apresentou 22,05–42,31 W e 40–54 °C. O máximo anunciado pelo driver não estabelece capacidade térmica ou elétrica sustentada do notebook. A tentativa de fixar 1.785 MHz foi recusada por falta de permissão. O teste não modificou clocks.
- CPU: i5-11300H, quatro núcleos físicos, oito threads, turbo habilitado, `intel_pstate=performance`, EPP performance, perfil ACPI performance e fonte conectada. O máximo anunciado pela Intel é 4,40 GHz em um núcleo. O Linux informa limites RAPL de 60 W e 64 W para o pacote. Esses valores não comprovam a potência sustentada real. Em 25 amostras a temperatura chegou a 84 °C e os contadores de throttle não aumentaram. O valor de frequência em sysfs é uma estimativa do driver.
- `hwp_dynamic_boost=0` atua em tarefas que retornam de espera de E/S, conforme a [documentação Linux](https://docs.kernel.org/admin-guide/pm/intel_pstate.html). Não foi alterado. O processo atual tem `NoNewPrivs=1` e não pode elevar privilégios via sudo.
- A [Intel](https://www.intel.com/content/www/us/en/products/sku/196656/intel-core-i511300h-processor-8m-cache-up-to-4-40-ghz-with-ipu/specifications.html) especifica TDP configurável de 28–35 W e DDR4-3200 com dois canais possíveis. Não foi confirmado o modo de canais instalado nem suporte a multiplicador desbloqueado. Não há evidência de overclock de CPU suportado neste notebook.
- A [documentação NVIDIA sobre clocks](https://docs.nvidia.com/deploy/nvidia-smi/) condiciona controles a suporte e permissões. A documentação histórica de [Coolbits](https://download.nvidia.com/XFree86/Linux-x86_64/190.53/README/appendix-b.html) descreve limitações em GPUs móveis. Não foram alterados VBIOS, tensão, limites de potência ou firmware.

## Memória

Leitura sequencial AVX-512, buffer de 128 MiB, três execuções curtas. Medianas em GB/s decimais, sem servidor atendendo solicitações.

| Threads | GB/s |
| --- | ---: |
| 1 fixada | 23,81 |
| 2 fixadas | 39,55 |
| 3 fixadas | 44,13 |
| 4 fixadas | 45,51 |
| 8 sem fixação | 38,24 |

O teto condicional para DDR4-3200 em dois canais é 51,2 GB/s. A leitura sequencial não reproduz a desquantização MoE nem mede diretamente o decode. O resultado favorece manter quatro núcleos físicos.

## Experimentos do runtime

Seis respostas de 96 tokens por linha após aquecimento, com os mesmos prompts sintéticos. Taxas medianas em tokens/s. O teste valida respostas não vazias, sem qualificação ampla de qualidade.

| Perfil | Prefill | Decode |
| --- | ---: | ---: |
| Controle inicial | 193,80 | 28,10 |
| `STRATA_DENSE_PREFETCH=0` | 193,87 | 29,42 |
| `STRATA_DENSE_PREFETCH=96` | 192,35 | 28,98 |
| Controle restaurado | 194,31 | 28,85 |
| `STRATA_MOE_PREFETCH=1` | 197,56 | 28,42 |
| Controle final | 204,03 | 28,87 |

**Limitação importante** — A inspeção posterior mostrou que `dense_prefetch_supported()` retorna falso no backend CUDA. Os ensaios 0 e 96 foram controles equivalentes, sem ativar prefetch denso. A diferença observada mostra ruído e não sustenta ganho. O prefetch MoE tem implementação CUDA, mas não apresentou ganho consistente. Nenhuma dessas opções foi mantida.

Os dados brutos e scripts estão em `~/.local/state/rustingstrata/profiles/2026-12-20-clock/`. As medições curtas não qualificam estabilidade térmica prolongada ou qualidade geral de código.

## Prioridades

1. Manter turbo, perfil performance, quatro threads, contexto 49.152, KV q8, MTP 1 e margem de VRAM 384 MiB. Confirmar comportamento em tarefas longas antes de promover alterações.
2. Investigar os kernels `gemmi_q` e a desquantização CPU, conforme o [perfil anterior](swift-hardware-profile-2026-12-20.md). Reduzir acessos dispersos e spills pode melhorar desempenho sem alterar a precisão. Medir cada variante com controles.
3. Evitar elevar limites de potência ou tensão sem evidência de limitação e documentação do fabricante. Um limite maior não cria largura de banda adicional nem elimina dependências de memória. Overclock de memória, quando suportado, exige validação de erros e pode piorar a estabilidade.
4. Se a carga sustentada passar a apresentar throttle, medir temperatura ambiente e verificar refrigeração. Ajustes de BIOS dependem das opções disponibilizadas pela Lenovo. Não há ganho de overclock demonstrado neste ensaio.
