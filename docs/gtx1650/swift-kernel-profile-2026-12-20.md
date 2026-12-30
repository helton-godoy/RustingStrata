# Perfil de execução do Swift Qwen 4 na GTX 1650

## 1. Diagnóstico inicial

Foi capturada uma execução local com Nsight Systems 2026.5.2, CUDA, grafos e amostragem de CPU em espaço de usuário. A carga sintética combinou um prompt de 3.749 tokens e uma geração de código de 160 tokens. A captura representa essas cargas, sem reproduzir a tarefa interrompida do RustingStrata.

O serviço usa IQ4_XS, pesos densos requantizados em q5_0+head, KV q8 em RAM, contexto de 49.152, quatro threads e MTP com suffix. A GPU é a GTX 1650 de 4 GiB, sm_75. A CPU executa parte dos especialistas MoE.

Na referência sem perfilador, o prefill registrou 94,0 tokens/s e o decode de código 15,4 tokens/s. Na captura, foram 170,7 e 24,7 tokens/s, respectivamente. A diferença não demonstra ganho. O estado dos caches e a instrumentação variaram entre as execuções. O perfil contém aproximadamente 30,9 s de atividade amostrada.

## 2. Possíveis gargalos identificados

| Evidência | Observação |
| --- | --- |
| CPU | 114.200 de 236.648 amostras periódicas de folha caíram em `run_fused_pairs`, sobretudo no caminho de desquantização e produto IQ4_XS. |
| Espera CUDA | 39.848 amostras caíram no intervalo de instruções `pause` de `Gpu::wait`, incorporado em `dtoh`. O relatório registra 1.550.464 chamadas a `cuEventQuery`. |
| Kernels | 168.532 lançamentos. `moe_combine` acumulou 4,03 s em 3.981 lançamentos. `gemmi_q5_k`, `gemmis_q5_0` e `gemmi_q5_0` acumularam 1,75 s, 1,67 s e 1,42 s. |
| Transferências | Host para GPU movimentou 21,97 GB em 22.385 operações, somando 7,48 s de duração das operações. GPU para host movimentou 1,53 GB. |
| CPU sem perfilador | No decode de 160 tokens, os contadores de usuário registraram cerca de 72,5 bilhões de instruções e 108,3 bilhões de ciclos, aproximadamente 0,67 instrução por ciclo. No prefill, aproximadamente 0,95. |

As amostras são estatísticas e abrangem as fases juntas. Os tempos de kernels e cópias podem se sobrepor e não devem ser somados como tempo de parede. A espera no kernel `moe_combine` pode incluir a espera pelo resultado dos especialistas na CPU. O código contém essa espera em caso de falta de especialistas residentes. A captura não demonstra que toda a duração do kernel foi gasta esperando.

A desmontagem do binário correspondente confirmou instruções `pause` nas amostras da espera. A região quente de IQ4_XS contém operações BMI2 e vetoriais, incluindo `pdep` e embaralhamento de bytes. A amostragem de endereços tem imprecisão e não mede latência individual dessas instruções.

Não foi possível medir contadores de GPU com Nsight Compute. Uma sonda CUDA mínima falhou com `ERR_NVGPUCTRPERM`. O driver está configurado com `RmProfilingAdminOnly=1`. O perfil também não coletou amostras de instruções do kernel Linux, devido ao nível 2 de `perf_event_paranoid`. Não há dados de ocupação, stalls, tráfego de memória interno ou SASS dinâmico da GPU.

## 3. Ajustes recomendados

1. Manter a configuração atual enquanto se testa uma espera CUDA adaptativa em um binário experimental. Em `src/cuda/mod.rs`, comparar o polling atual com uma espera curta seguida de espera bloqueante por evento. Medir a latência de despertar e o tempo total de prefill e decode. Validar caminhos de cópia e sincronização antes de promover a mudança.
2. Instrumentar separadamente o cálculo dos especialistas na CPU, a publicação dos resultados e a espera no `moe_combine`. Isso permite distinguir trabalho útil, espera e transferências. A otimização da combinação deve seguir essa medição.
3. Avaliar reutilização ou pré-cálculo das escalas IQ4_XS em especialistas frequentes. O caminho atual já utiliza vetorização. Medir o custo adicional de RAM e de cache antes de ampliar a representação.
4. Após autorização administrativa específica, coletar uma amostra curta dos kernels `moe_combine` e dos GEMM mais caros com Nsight Compute. Investigar ocupação, stalls e tráfego antes de alterar o kernel CUDA.

## 4. Impacto esperado

O ganho da espera adaptativa e do pré-cálculo permanece desconhecido. A espera adaptativa pode liberar ciclos para o cálculo MoE. O pré-cálculo pode reduzir instruções de desempacotamento, ao custo de memória. São hipóteses a testar.

Foi realizado um teste de três contra quatro threads, com duas rodadas curtas por configuração. O prefill de cerca de 2.220 tokens apresentou medianas de 197,8 tokens/s com quatro threads e 203,2 com três. O decode de apenas 29 tokens apresentou medianas de 36,9 e 34,2 tokens/s, respectivamente. A amostra é pequena e o segundo prompt de código teve cache. O teste não justifica reduzir permanentemente as threads.

## 5. Prioridade de implementação

Priorizar a instrumentação da espera e o teste controlado de espera adaptativa. Depois, medir a desquantização e a comunicação CPU/GPU. A análise interna dos kernels depende de acesso autorizado aos contadores NVIDIA.

## 6. Riscos e compromissos

A espera bloqueante pode adicionar latência a cada sincronização. Pré-cálculo aumenta o consumo de RAM e pode pressionar o cache. Aumentar o cache de sessões não reduz automaticamente o tempo de cálculo dos especialistas. Alterações de quantização podem afetar a qualidade e exigem avaliação de código.

As respostas curtas de código foram idênticas nos testes de threads e continham a mesma função de soma de pares. Isso é uma verificação limitada, sem substituir a suíte de qualificação de programação. O prompt longo usado na captura não foi validado como teste de recuperação de códigos.

## 7. Conclusão

Manter quatro threads, contexto 49.152, KV q8 e a quantização atual. O serviço original foi restaurado e respondeu a uma nova requisição. A sessão verificada utiliza a Intel Iris Xe para a tela interna. A NVIDIA está disponível para CUDA e permanece como dispositivo de offload gráfico, com cerca de 4 MiB associados ao Xorg. Desativar o driver NVIDIA impediria o uso de CUDA.

A estratégia mais promissora é reduzir a espera ativa quando ela competir com os especialistas na CPU, preservando o caminho numérico. Nenhum ganho de desempenho dessa mudança foi demonstrado ainda. A promoção deve exigir medições repetidas e testes de qualidade de código.

## Evidências

O relatório nativo e as métricas brutas foram preservados em uma pasta privada de estado local. O SHA-256 do relatório é `8a48f2c677e714595f65a07bf8ffb1875edef8d3731937c0396a350a1a8402dd`. A captura foi feita com grafos no nível de nó, amostragem de processo e rastreamento CUDA. A sessão não inclui faixas NVTX nem métricas de hardware da GPU.
