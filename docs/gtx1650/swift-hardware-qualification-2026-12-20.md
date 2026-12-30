# Swift Qwen 4 no i5-11300H e GTX 1650

## Perfil aplicado

O serviço usa IQ4_XS, requantização densa Q5_0+head, KV q8 em RAM, contexto 49.152, CUDA, quatro threads, chunk 512, margem de VRAM 384 MiB, cache de sessões 1.024 MiB e cache PLE 256 MiB. O processo tem `MemorySwapMax=0`. A tabela PLE original é IQ4_NL. O perfil anterior foi salvo em `~/.config/systemd/user/rustingstrata-swift.service.d/60-swift-tuned.conf.bak-20261220`.

## Hardware e implementação

O Linux expõe AVX2, AVX-512F/BW/VL, VNNI, VBMI, FMA e F16C. O binário contém instruções VNNI de 512 bits e o código tem despacho para esses kernels. Não há flags AVX-512 BF16, FP16 ou AMX. A GTX 1650 móvel é TU117, compute 7.5, 4 GiB, 14 SM e barramento de 128 bits. O runtime escolhe CUDA-core FMA e possui caminhos DP4A e FP16x2. Não há Tensor Cores. A ligação ativa e a capacidade do porto raiz são PCIe 3.0 x4, aproximadamente 3,94 GB/s por direção antes de overhead. A largura de banda teórica da VRAM é cerca de 192 GB/s pelos valores informados pelo driver.

A Iris Xe aparece no Vulkan, mas não participa do serviço CUDA. Compartilha a RAM do sistema. O GNA não é um acelerador geral adequado a este modelo. A velocidade real da RAM e o número de canais não foram confirmados. A CPU suporta AVX-512, mas a frequência sustentada depende de temperatura e potência.

O kernel Linux usa `intel_pstate` ativo, governor e preferência `performance`, turbo habilitado e THP `madvise`. O serviço dispõe das CPUs 0–7 e o launcher usa `physical-all` com quatro threads. Não foram alterados parâmetros globais do Linux ou clocks. O driver NVIDIA é 595.91.07 e anuncia CUDA 13.2. O NVRTC instalado é 13.5. O código gera cubin nativo, e os kernels foram carregados com sucesso neste sistema. Uma troca de driver ou toolkit exige nova validação.

## Resultados locais

O teste de código usa seis problemas sintéticos Python, 33 verificações, temperatura zero e respostas com cache de prefixo parcial. As medianas variaram bastante entre rodadas. Elas não garantem qualidade geral nem velocidade sustentada.

| Perfil | Verificações | Decode mediano |
| --- | ---: | ---: |
| IQ4_XS Q4_0+head, 32K, antes | 30/33 | 26,04 t/s |
| IQ4_XS Q4_0+head, 32K, depois | 33/33 | 36,39 t/s |
| IQ4_XS Q5_0+head, 32K | 33/33 | 26,92 t/s |
| IQ4_XS Q5_0+head, 48K ativo | 33/33 | 33,9 t/s |
| IQ4_XS sem requantização, 32K | 30/33 | 20,57 t/s |
| GSQ IQ3_S, PLE IQ4_NL, Q4_0+head, cache PLE 256 MiB | 33/33 | 21,12 t/s |
| GSQ IQ3_S, PLE IQ4_NL, Q4_0+head, cache PLE 1.024 MiB | 33/33 | 25,25 t/s |
| GSQ IQ3_S, PLE Q8_0, Q4_0+head, cache PLE 1.024 MiB | 33/33 | 24,98 t/s |
| GSQ IQ3_S, PLE IQ4_NL, Q5_0+head | 33/33 | 20,02 t/s |
| GSQ IQ3_S, PLE IQ4_NL, sem requantização | 33/33 | 16,71 t/s |

Os pesos do GSQ e a tabela Q8 foram copiados para o NVMe durante os testes. O GSQ ocupa 15,47 GiB de pesos e 20,27 GiB de PLE, total 35,74 GiB. O IQ4_XS ocupa 19,11 GiB de pesos e 10,73 GiB de PLE, total 29,84 GiB. As tabelas são mapeadas e lidas sob demanda. O tamanho total em disco não equivale à VRAM usada.

As provas de recuperação longa usaram três códigos e 24 tokens de saída. Todos os códigos foram encontrados. Cada linha é uma única execução com cache de prefixo frio.

| Perfil e entrada | Prefill | Decode |
| --- | ---: | ---: |
| IQ4_XS Q5_0+head, janela 49.152, entrada 44.999 | 132,6 t/s | 21,3 t/s |
| GSQ Q4_0+head, PLE IQ4_NL, janela 49.152, entrada 44.969 | 110,7 t/s | 9,7 t/s |
| IQ4_XS Q5_0+head, janela 65.536, entrada 59.985 | 125,6 t/s | 18,4 t/s |
| IQ4_XS Q5_0+head, KV q8, entrada 15.996 | 177,3 t/s | 24,9 t/s |
| IQ4_XS Q5_0+head, KV f16, entrada 15.997 | 171,2 t/s | 24,5 t/s |

O teste f16 ativou cache QSA de 400,6 MiB para 10/10 camadas. Restaram 358 especialistas na GPU, contra 645 no teste q8 com Q5 e 32K. A diferença de velocidade nesse ensaio isolado é pequena. O f16 não foi qualificado em 48K ou 64K.

## Plano de manutenção

1. Manter q8 e 48K como perfil equilibrado. Usar 32K quando latência for prioritária e 64K apenas quando o contexto adicional justificar o prefill mais longo.
2. Manter o backend CUDA em sm_75 e a compilação nativa da CPU. O código seleciona VNNI e DP4A onde aplicáveis. O binário contém VNNI, mas não foi feita contagem de instruções em execução.
3. Para qualidade máxima dos pesos disponíveis, comparar `--no-requant` em tarefas reais. Q5_0+head ainda introduz erro adicional. O cache KV q8 também é com perdas.
4. Investigar cache QSA quantizado na GPU como desenvolvimento futuro. Hoje o cache de blocos QSA requer KV f16. O caminho `STRATA_HA_Q8_FAST` atende atenção densa em CPU e não é aplicável às camadas QSA deste modelo.
5. Repetir ensaios de contexto e ferramentas após atualizações do driver, NVRTC ou runtime. Medir com o computador ligado à tomada e sem outras cargas de GPU. Não habilitar opções de Tensor Cores, BF16 ou FP8 como se existissem nesta GPU.

A validação final incluiu 33/33 verificações sintéticas e uma chamada de ferramenta com argumentos válidos. Não houve teste prolongado de produção. Os resultados individuais estão em [JSON](swift-hardware-qualification-2026-12-20.json).

OpenCode e Qwen Code foram alinhados a 49.152 tokens nas configurações locais. O OpenCode reconheceu o identificador do modelo. As duas configurações anteriores têm cópias com sufixo `.bak-20261220`. A API e uma chamada de ferramenta foram verificadas após a aplicação.

A cópia temporária do GSQ permanece no NVMe para testes adicionais, conforme solicitado. A cópia original permanece no SATA. O espaço livre no volume `/home` ficou em aproximadamente 6,1 GiB durante a retenção. Evite novos downloads grandes nesse volume.
