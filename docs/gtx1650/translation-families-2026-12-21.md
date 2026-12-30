# Modelos locais para tradução do Qwen Code

Testes em 21/12/2026 na GTX 1650 4 GiB, i5-11300H e 32 GiB de RAM. Amostra de 24 mensagens da interface, em inglês para pt-BR. Os pesos foram baixados para o SSD SATA. Os serviços transitórios foram encerrados e o Swift permaneceu parado.

| Modelo | Runtime | Tempo com proteção | Marcadores sem proteção | Marcadores com proteção |
| --- | --- | ---: | ---: | ---: |
| Maritaca S5-nano Q4_K_M | RustingStrata CUDA | 12,40 s | 24/24 | 24/24 |
| Qwen3.5 4B UD Q4_K_XL | RustingStrata CUDA | 14,00 s | 24/24 | 24/24 |
| TranslateGemma 4B Q4_K_M | llama.cpp CUDA | 21,00 s | 21/24 | 24/24 |
| NLLB 600M | Transformers CPU | 17,13 s | 13/24 | 24/24 |
| OPUS-MT tc-big en-pt | Transformers CPU | 5,60 s | 12/24 | 24/24 |

Os tempos somam as traduções com proteção de marcadores e atalhos e excluem a inicialização. O teste usa uma execução por configuração. Os modelos Qwen e S5 recebem quatro lotes JSON, Gemma recebe uma mensagem por requisição e NLLB e OPUS recebem lotes de seis. Os tempos refletem esses modos de execução e não medem isoladamente o custo dos pesos. Os tokenizadores são diferentes.

## S5-nano

O [S5-nano da Maritaca](https://huggingface.co/maritaca-ai/S5-nano-GGUF) é um Qwen3.5-4B com treinamento adicional voltado ao português brasileiro. O GGUF Q4_K_M rodou no RustingStrata. Com proteção, o decode mediano foi 43,8 tok/s e o prefill 273,7 tok/s. O Qwen de referência mediu 42,1 e 263,5 tok/s. A diferença pequena requer repetições para confirmar.

O S5 traduziu “Cleared authentication” como “Autenticação removida” sem proteção. Também traduziu “marketplace” como “loja”, uma perda de precisão no contexto de extensões. O Qwen preservou o termo no teste com proteção.

Um teste adicional protegeu Worktree, marketplace e Sources nos dois modelos. S5 levou 12,65 s e Qwen 14,39 s. Ambos preservaram os literais em 24/24 mensagens. Ambos produziram “uma marketplace”, que exige correção de gênero para “um marketplace”. Essa etapa requer glossário e revisão.

## Demais modelos

O TranslateGemma confundiu “Cleared authentication” com “Autenticação concluída” e gerou uma instrução indevida para cancelar. O NLLB produziu “Conversão resolvida” para “Conversation cleared”. O OPUS foi o mais rápido, mas gerou “Conversa livre” e “Alternador focado” para mensagens de interface. O OPUS usou o seletor >>pob<< para português brasileiro. O NLLB usou por_Latn, sem seleção regional.

## Configuração e limites

S5 e Qwen usaram contexto 4096, quatro threads, chunk 512, KV q8, MTP 0, raciocínio desativado e temperatura zero. O teste de proteção mascara literais antes da inferência, restaura e verifica sua presença. A geração de JSON e a preservação de marcadores não comprovam fidelidade semântica.

Recomenda-se testar o S5-nano como tradutor local e manter o Qwen como referência. Validar chaves e marcadores, aplicar um glossário revisado e revisar mensagens que alterem ações ou estados. A amostra é pequena e não comprova superioridade geral. Não foram alteradas traduções nem configurações do Qwen Code.

Os resultados brutos estão em `/home/helton/.local/state/rustingstrata/translation-families-2026-12-21/`. Os scripts estão em `tools/benchmark_translation_ptbr.py` e `tools/benchmark_translation_families.py`.

Referências dos modelos [TranslateGemma](https://huggingface.co/google/translategemma-4b-it), [NLLB](https://huggingface.co/facebook/nllb-200-distilled-600M), [OPUS-MT](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-pt). O NLLB declara licença CC BY-NC 4.0 e o TranslateGemma está sujeito aos termos Gemma.
