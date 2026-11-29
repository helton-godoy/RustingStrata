# Otimização do Qwen3.8-35B-A3B na GTX 1650

Meta por sessão de **100 tok/s no prefill longo e 40 tok/s no decode**. O contexto inicial de trabalho é 16.384 tokens, com KV Q8 e geração greedy. Testar prompts curtos, o prompt de 4.744 tokens e recuperação de informação no limite do contexto. O modelo de referência é o GGUF Q4_K_M local de 20,22 GiB.

O binário anterior às alterações foi copiado para `/tmp/strata-qwen-baseline/rustingstrata`. A árvore contém alterações locais anteriores sobre `9428041`. A GTX 1650 tem 4 GiB e o i5-11300H tem 4 núcleos físicos e 8 threads. O host estava na tomada, com governor `performance` e com link GPU Gen3 ×4 em carga.

## Ensaios

| Execução | N | Prefill | Decode | Observação |
| --- | ---: | ---: | ---: | --- |
| `initial-short` | 6 | 29,23 tok/s | 35,92 tok/s | 94 tokens processados, 192 gerados, 911 experts residentes, hash de saída idêntico nas seis amostras |

`run.py` restaura o perfil inicial de experts a cada processo. `ledger.jsonl` registra opções, hash do binário, hash do perfil, hash de saída, estado da GPU e stderr. As primeiras amostras incluem aquecimento de disco/cache. O prefill curto e o de 4.744 tokens são métricas distintas.
| `fixed-verify-screen` | 1 | 29,28 | 36,62 | Mesma saída da referência. Teste AVX-512 bit a bit passou |
| `no-readahead-screen` | 1 | 29,25 | 36,41 | Mesma saída. Sem ganho evidente. Política atual mantida como padrão |
| `stage8-short-screen` | 1 | 29,35 | 35,26 | Scratch de prefill caiu de 206 para 159 MiB e slots subiram de 911 para 946. Saída mudou com a colocação |
| `threads-6-screen` | 1 | 29,57 | 38,48 | Mesma saída. Worker em 13,19 ms/token |
| `threads-8-screen` | 1 | 29,38 | 39,36 | Mesma saída. Worker em 12,70 ms/token |
| `adapt0-screen` | 1 | 29,28 | 36,71 | Nenhuma promoção. Saída mudou com a colocação. Requer evidência adicional |
| `adapt16-screen` | 1 | 29,35 | 37,00 | 169 promoções, mesma saída |
| `candidate-2048-screen` | 1 | 143,91 | 29,88 | 4.744 tokens de entrada, 192 de saída. 858 experts residentes |
| `candidate-6144-screen` | 1 | 192,06 | 30,72 | Prefill em um único chunk. 611 experts residentes |

As amostras com N=1 servem para triagem. O resultado principal deve reunir seis amostras, controles adjacentes e recuperação no contexto escolhido.

## Verify com blocos contíguos por matriz

Com oito threads, Q8 em 16k, chunk 1024 e o mesmo perfil inicial, as medianas A/B/A de decode foram **38,06 / 39,80 / 38,72 tok/s**. Cada ponto tem seis amostras. As 18 saídas de 192 tokens coincidiram byte a byte. O candidato superou os controles em 2,8–4,6%. Testes `avx512_dots_match_avx2_and_dequant` e `experts_multi_matches_experts` passaram. O primeiro comparou kernels e o segundo executou com o GGUF Q4_K_M local.

| Outras triagens | Prefill | Decode | Resultado |
| --- | ---: | ---: | --- |
| Chunk 1024 com prompt de 4.744 tokens, quatro threads | 111,21 | 33,32 | Opção de menor scratch acima da meta de prefill |
| Contexto máximo de 8.192, prompt de 94 tokens e oito threads | 28,21 | 38,67 | Aproximadamente mesma taxa de decode, saída diferente |
| Sem readahead da CPU, 16k e oito threads | 29,67 | 41,17 | Mesma saída. Repetir comparando a quente |
| Chunk 2048, prompt de 94 tokens e oito threads | 28,92 | 37,72 | Mais scratch e menor taxa de decode curto |

## Prefill longo e novo caminho CUDA para o MTP

No prompt de 4.744 tokens e com oito threads, a triagem chegou a **145,94 tok/s** com chunk 2048 e **191,95 tok/s** com chunk 6144. O decode do mesmo prompt foi 31,52 e 33,08 tok/s, respectivamente. Uma rodada de staging com oito experts deu 146,24 tok/s e 33,35 tok/s com chunk 2048. Como essa rodada também mudou a residência e o texto gerado, ela não isola a velocidade do pipeline de cópia.

O rascunho MTP agora pode calcular somente 143.038 linhas de um head Q6_K de 248.320 linhas no CUDA, usando a lista que já existia no motor. Isso representa até 168,7 MiB de pesos a menos por chamada do head de rascunho para este arquivo. O alvo mantém os logits completos. A opção usa `STRATA_CUDA_MTP_SHORTLIST=1`. O teste GPU `gemvn_matches_gemv` confirmou que os logits indexados coincidem com as linhas correspondentes da multiplicação completa na GTX 1650. O primeiro teste com NVRTC 13.5 criou o cubin em aproximadamente 168 s incluindo o teste. As medições seguintes usam o cubin em cache.

## Configuração validada

A/B/A com o mesmo binário e perfil inicial de experts. O controle com vocabulário completo usou os mesmos argumentos do candidato. Cada rodada tem seis execuções de 192 tokens. As 18 saídas coincidiram byte a byte. No prompt curto, as duas variantes aceitaram 82 de 101 drafts por execução. A mediana de decode foi **39,80 → 41,09 → 39,88 tok/s**, equivalente a +3,0–3,2% contra os controles e +14,4% contra o ponto inicial de quatro threads.

| Carga | Amostras | Prefill | Decode | Validação |
| --- | ---: | ---: | ---: | --- |
| 94 tokens | 6 | 29,88 tok/s | **41,09 tok/s** | Mesmo texto do controle de vocabulário completo |
| 4.744 tokens | 3 | **111,09 tok/s** | 35,75 tok/s | Mesmo texto nas três amostras |
| 8.955 tokens | 1 | 104,75 tok/s | 30,43 tok/s | Recuperou o valor exato |
| 14.995 tokens | 1 | 96,37 tok/s | 28,71 tok/s | Recuperou o valor exato |

O perfil em `best-config.json` usa oito threads, AVX-512, CUDA FMA, contexto 16.384, KV Q8, chunk 1.024, margem de 64 MiB, MTP de um token e shortlist habilitado. O pico observado de VRAM foi 3.651 MiB no perfil validado. A meta foi interpretada como taxa absoluta. As taxas variam com a profundidade do contexto e a aceitação especulativa.
