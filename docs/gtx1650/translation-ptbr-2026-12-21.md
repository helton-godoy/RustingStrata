# Tradução do Qwen Code para pt-BR

Teste local em 21/12/2026, GTX 1650 4 GiB, i5-11300H e 32 GiB de RAM. Foram usadas 24 mensagens da interface em quatro lotes, com marcadores, atalhos e termos técnicos. Os modelos já estavam no SSD SATA. Nenhum download foi necessário.

## Resultados

| Modelo GGUF | Decode mediano | Prefill mediano | Tempo dos quatro lotes | Inicialização |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5 4B UD Q4_K_XL, com proteção | 42,1 tok/s | 263,5 tok/s | 14,00 s | 10,10 s |
| Qwen3.5 2B UD Q4_K_XL, com proteção | 88,3 tok/s | 603,4 tok/s | 6,86 s | 2,02 s |
| Qwen3.5 4B UD Q4_K_XL, sem proteção | 42,1 tok/s | 230,1 tok/s | 12,73 s | 9,10 s |
| Qwen3.5 2B UD Q4_K_XL, sem proteção | 88,8 tok/s | 526,3 tok/s | 6,33 s | 5,06 s |

Valores de uma execução por configuração. Os tempos dos lotes incluem a comunicação HTTP. A inicialização é separada e sofre influência do cache de arquivos. O teste não mediu o Swift Qwen4 com a mesma carga, portanto não estabelece um ganho direto de tradução sobre ele.

## Qualidade e integridade

O 4B preservou os marcadores em 24/24 mensagens. Sem proteção, traduziu nomes de teclas em um atalho. Com proteção, preservou os literais em 24/24 mensagens e retornou quatro objetos JSON válidos. Ainda há escolhas de terminologia para revisar, como “Árvore de trabalho” para “Worktree”.

O 2B foi cerca de duas vezes mais rápido no decode, mas confundiu “Conversation cleared” com “Conversão limpa”, “Unfocused” com “desatualizada” e “Update available” com “Atualizar disponível”. Com proteção, perdeu um literal MCP e os quatro objetos vieram entre cercas Markdown. O analisador remove cercas antes de validar JSON. O 2B sem proteção também retornou quatro objetos cercados por Markdown.

O 2B Q8_K_XL não carregou na GPU com a configuração testada. O runtime informou falta de VRAM. Não foi possível medir sua qualidade ou velocidade.

## Recomendação

Priorizar o 4B Q4_K_XL para tradução, com proteção dos marcadores, comandos, nomes de teclas e identificadores. Validar chaves e literais após a tradução e revisar a terminologia com um glossário do projeto. Não aceitar automaticamente resultados com marcadores ausentes. Os 24 exemplos são uma amostra pequena e não garantem a qualidade de toda a localização.

## Método e reprodução

RustingStrata CUDA, contexto 4096, quatro threads, chunk 512, KV q8, MTP desativado, margem VRAM 384 MiB, temperatura zero e raciocínio desativado. Um serviço transitório por modelo, com limite de 12 GiB de RAM e swap desativado, foi encerrado após cada teste. O serviço Swift principal permaneceu parado.

O script está em `tools/benchmark_translation_ptbr.py`. Os resultados completos estão em `/home/helton/.local/state/rustingstrata/translation-ptbr-2026-12-21/`.

Referência do modelo [Qwen3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B).
