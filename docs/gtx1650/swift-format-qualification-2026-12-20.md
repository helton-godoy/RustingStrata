# Qualificação de formatos Swift em GTX 1650

Em 20/12/2026, com 32 GiB de RAM e GTX 1650 de 4 GiB, foram comparados seis exercícios sintéticos de Python com 33 verificações. Temperatura zero, serviço aquecido e contexto de 32.768 tokens. As velocidades são medianas por resposta e variam com o comprimento e a carga do sistema.

| Perfil | Verificações | Decode mediano |
| --- | ---: | ---: |
| IQ4_XS, requant q4_0+head, ngram IQ4_NL | 30/33 | 30,42 tok/s |
| GSQ-RCO IQ3_S, ngram Q8_0, sem requant adicional | 33/33 | 21,41 tok/s |
| GSQ-RCO IQ3_S, ngram Q8_0, requant q4_0+head | 30/33 | 25,43 tok/s |

Os dois perfis com requant falharam em três verificações da ordenação topológica. Os testes são pequenos e não estabelecem superioridade geral em programação. Para um prompt de 3.980 tokens, o perfil original mediu 130,3 tok/s de prefill e 15,7 tok/s de decode. O GSQ com requant mediu 142,3 e 12,7 tok/s respectivamente. São amostras únicas, com 24 tokens gerados.

Recomendação de velocidade e uso de memória neste equipamento: manter IQ4_XS com o perfil original. GSQ sem requant merece avaliação em projetos reais quando qualidade justificar a redução de velocidade. Q4_K_XL e Q3_K_XL são alternativas do repositório convencional, sem medição local neste teste. O tamanho maior de Q4_K_XL pode aumentar a pressão de memória.

O modelo original foi restaurado no NVMe e o GSQ permanece em `/media/helton/arquivos/models/swift-qwen4-gsq-rco-test`. O serviço está com `MemorySwapMax=0` em configuração de execução. Durante a restauração houve 37 páginas de swapout no sistema como um todo, enquanto o processo do serviço estava com `VmSwap=0` na verificação final. Foram removidos 449 MiB de metadados regeneráveis do pnpm. Nenhum aplicativo do usuário foi encerrado.

Resultados individuais de cada perfil estão em `swift-format-qualification-2026-12-20.json`.
