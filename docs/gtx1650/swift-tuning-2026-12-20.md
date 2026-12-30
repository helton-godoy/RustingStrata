# Ajuste do Swift Qwen 4 35B A3B

O serviço de usuário `rustingstrata-swift.service` usa contexto de 32.768 tokens, KV q8 em RAM, margem de 384 MiB de VRAM, cache de prefixos de 1.024 MiB, MTP 1 e spec-type suffix. O perfil permanece ativo após reinicialização por meio de `~/.config/systemd/user/rustingstrata-swift.service.d/60-swift-tuned.conf`.

## Medições

Seis respostas de 96 tokens por perfil, após aquecimento, com o mesmo conjunto de prompts sintéticos de 664 tokens. Os perfis foram executados em sequência. Os valores são medianas em tokens/s.

| Perfil | Decode | Prefill |
| --- | ---: | ---: |
| Anterior, f16, MTP 2, ngram-cache | 19,2 | 172,2 |
| Proposto, q8, margem 512, cache 6144, MTP 1, suffix | 26,8 | 183,8 |
| Ajustado, q8, margem 384, cache 1024, MTP 1, suffix | 27,5 | 189,2 |

O perfil ajustado colocou 809 de 10.496 especialistas na GPU, contra 738 no perfil f16. A diferença entre os dois perfis q8 é pequena e pode refletir ruído. Como vários parâmetros mudaram juntos, os ganhos não podem ser atribuídos a um único parâmetro.

Um ensaio adicional de 29.998 tokens recuperou os três códigos de verificação. O prefill foi 163,2 t/s em 183,7 s e o decode foi 25,3 t/s em apenas 24 tokens. Esse ensaio não representa todas as tarefas longas. Duas chamadas sintéticas de ferramenta produziram argumentos válidos, enquanto uma tentativa anterior terminou sem chamada.

Resultados completos em [swift-tuning-2026-12-20.json](swift-tuning-2026-12-20.json).

## Operação

```bash
systemctl --user status rustingstrata-swift.service
curl http://127.0.0.1:8080/health
```

Para repetir uma rodada no serviço ocioso, a partir de `RustingStrata`, execute `python3 tools/benchmark_swift_profile.py nome /tmp/resultados.jsonl`. O programa envia uma requisição de aquecimento e seis medidas. O teste não altera a configuração do servidor.

O argumento `--cache-ram` limita estados de conversas substituídas em RAM. Não fixa pesos do modelo em RAM nem transfere especialistas à GPU. Aumentá-lo ajuda quando há retomadas de históricos distintos e pode competir por memória com os pesos mapeados. A margem de VRAM reserva espaço livre e influencia os slots de especialistas disponíveis.

O KV q8 altera a precisão numérica. Para restaurar o perfil anterior, aguarde o serviço ficar ocioso, remova o arquivo `60-swift-tuned.conf`, execute `systemctl --user daemon-reload` e reinicie o serviço. A carga inicial de kernels CUDA pode demorar alguns minutos.
