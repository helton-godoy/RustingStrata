# Tiel-Coder e Swift no computador local

Em 21/12/2026, foram comparados os GGUFs locais Tiel-Coder-35B-A3B-MTP-UD-IQ4_XS e Swift-Qwen4-35B-A3B-IQ4_XS na GTX 1650 4 GiB e i5-11300H, com 32 GiB de RAM. O serviço principal permaneceu parado. Os testes usaram uma cópia temporária do Tiel no NVMe e o Swift já presente no NVMe.

## Resultados

| Modelo | Decode mediano | Prefill mediano | 24 traduções | Código |
| --- | ---: | ---: | ---: | ---: |
| Tiel-Coder IQ4_XS | 23,0 tok/s | 58,8 tok/s | 34,92 s | 2/2 |
| Swift Qwen4 IQ4_XS | 33,7 tok/s | 50,1 tok/s | 31,06 s | 2/2 |
| Maritaca S5-nano Q4_K_M | 43,8 tok/s* | 273,7 tok/s* | 12,40 s* | 0/2 |
| Qwen3.5 4B UD Q4_K_XL | 42,1 tok/s* | 263,5 tok/s* | 14,00 s* | 1/2 |

*Os modelos pequenos usam o perfil de tradução anterior, com MTP desativado e sem requantização adicional. Os testes de código usam as mesmas duas tarefas, com limite de 320 tokens por resposta.

O Tiel teve decode aproximadamente 32% menor que o Swift neste ensaio. A diferença no tempo total foi menor, pois as respostas têm comprimentos e tokenizações diferentes. O prefill mediano foi maior no Tiel nesta amostra curta, sem repetições suficientes para estabelecer uma vantagem.

## Qualidade

As duas tarefas de código pediam união de intervalos sem alterar a entrada e validação de delimitadores aninhados. Ambos os modelos grandes passaram nas verificações executadas em ambiente isolado. Os modelos pequenos falharam na união por modificar a entrada. O S5 também gerou uma expressão regular inválida no segundo exercício.

Nas 24 traduções, com proteção de marcadores e atalhos, Tiel e Swift preservaram os marcadores. O Tiel gerou “Conversação limpa” para “Conversation cleared” e manteve “provider” em inglês. O Swift gerou “Conversa limpa” e “provedor”. Ambos preservaram “marketplace”. A amostra não estabelece superioridade geral em tradução.

## Método

RustingStrata CUDA, contexto 4096, quatro threads, chunk 512, KV q8, MTP 1, suffix, margem de 384 MiB, cache de 1024 MiB e requantização q5_0+head nos modelos grandes. Temperatura zero e raciocínio desativado. A medição foi uma rodada por modelo, com cache de prefixos ativo. O perfil habitual do Swift usa contexto maior e outros ajustes. Para afirmar uma diferença estável, seriam necessárias rodadas alternadas e mais tarefas.

Resultados brutos em `/home/helton/.local/state/rustingstrata/tiel-comparison-2026-12-21/`. O script `tools/compare_tiel_swift.py` usa a cópia temporária do Tiel se presente e recorre ao arquivo original no SATA se ela tiver sido removida.

O [cartão do Tiel-Coder](https://huggingface.co/peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF-MTP) descreve foco em programação agêntica. A avaliação publicada pelo autor não mede este hardware nem esta tradução.
