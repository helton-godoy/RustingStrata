# Ajuste de prefill do Swift Qwen 4

## Aplicado

O serviço `rustingstrata-swift.service` usa `--chunk 1024` por meio de `~/.config/systemd/user/rustingstrata-swift.service.d/95-swift-prefill.conf`. Permanecem 49.152 tokens, KV q8, quatro threads, MTP 1 e margem de 384 MiB. O serviço está ativo, com `MemorySwapMax=0`.

## Medições

Seis amostras por perfil após aquecimento. Os prompts sintéticos tinham aproximadamente 1.310 tokens e prefixos novos. As taxas são medianas do servidor em tokens/s.

| Perfil | Prefill | Decode |
| --- | ---: | ---: |
| Controle, chunk 512 | 213,75 | 21,83 |
| Chunk 256 | 172,52 | 21,89 |
| Chunk 1024 | 241,46 | 21,65 |
| Chunk 1024, repetição | 237,34 | 21,44 |

O ganho de prefill foi de 11–13%. Na repetição o decode ficou 1,8% abaixo do controle. Com chunk 1024, o buffer de prefill cresceu de 182 para 315 MiB e o número de especialistas residentes caiu de 615 para 522. O impacto em decode longo ainda precisa de mais amostras.

Na prova de contexto longo, a entrada teve 44.981 tokens. O servidor recuperou os três códigos, com prefill de 182,85 t/s e decode de 26,07 t/s em 24 tokens. É uma execução isolada, sem controle longo pareado. Três tarefas sintéticas de programação passaram em 15 de 15 verificações.

## Alternativas descartadas

- Mais registradores no `gemmi_q5_k` produziram 206,73 t/s de prefill e 20,90 t/s de decode. A variante compilou com 168 registradores e zero bytes de pilha estática, mas não melhorou o tempo completo.
- Desenrolamento limitado do laço CUDA produziu 208,67 t/s de prefill e 21,76 t/s de decode. Não foi mantido.
- O caminho AVX-512 opt-in produziu 173,03 t/s de prefill e 21,13 t/s de decode. Foi descartado.

As variantes CUDA foram testadas em cópias separadas do binário com alterações no texto dos kernels incorporados. O código-fonte e o binário de produção permaneceram intactos. As medições não abrangem todas as cargas e não comprovam equivalência numérica geral.

## Repetição e reversão

O [benchmark](../../tools/benchmark_swift_cold.py) recebe um nome e o caminho do arquivo JSONL de saída. Os dados brutos estão em `~/.local/state/rustingstrata/profiles/2026-12-20-kernel-opt/`.

Para voltar ao lote 512, com o serviço ocioso, mova o arquivo `95-swift-prefill.conf` para um nome terminado em `.disabled`, recarregue o systemd de usuário e reinicie o serviço. O perfil original permanece em `60-swift-tuned.conf`.
