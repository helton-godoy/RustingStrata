# Qualificação do plano de arquitetura

## Referência e decisões

A inspeção começou em `a120518c`, na branch `feat/qwen4-max-perf-gtx1650`.
O plano de arquitetura já estava presente como arquivo não rastreado e foi
preservado. As mudanças desta rodada permanecem locais, sem commit ou envio.
O perfil vencedor e os pesos não foram alterados.

A GTX 1650 tinha 3.485 de 4.096 MiB ocupados por um servidor existente.
O processo foi preservado. Não houve ensaio de queda do CUDA, reinicialização
da máquina ou comparação nova de desempenho com GPU exclusiva.

## Mudanças e evidências

| Área | Resultado |
| --- | --- |
| Recuperação | A fila tenta retomar o checkpoint após falhas de transporte ou HTTP 429, 502, 503 e 504. As tentativas têm espera limitada e respeitam pausa e cancelamento. Erros não transitórios continuam bloqueando a tarefa. |
| Preferências | O launcher aceita um arquivo de projeto indicado explicitamente, com precedência inferior às preferências do usuário e ao ambiente da sessão. A migração explícita de arquivos legados sem versão cria backup privado e substitui o arquivo atomicamente. Versões desconhecidas são recusadas. |
| Interface | A instrução de ativação manual das ferramentas da fila foi corrigida no Harness. |
| Inferência | Os testes de integração usam servidores HTTP simulados que retornam 503 antes de voltar. Eles verificam a retomada da CLI e a reconexão da fila pelo checkpoint. Esses ensaios não comprovam recarga de pesos CUDA. |

## Verificações

| Comando | Resultado |
| --- | --- |
| `cargo test --locked --bin rustingstrata` | 157 aprovados e 1 ignorado, incluindo reconexão da fila com HTTP simulado. |
| `cargo test --locked --test agent` | 10 aprovados, incluindo interrupção HTTP e retomada da CLI. |
| `node --test tests/web_continuity.test.cjs` | 22 aprovados. |
| `OPENCODE_LIVE_TEST=1 python3 -m unittest discover -s tests` | 18 executados, 1 ignorado por exigir `STRATA_TEST_MODEL`. O OpenCode instalado foi exercitado com provedor simulado e estado isolado. |
| `python3 tools/repo_audit.py --verbose` | Auditoria inicial sem ocorrências. Reexecutar antes de publicar. |

## Pendências de qualificação

| Prioridade | Ensaio | Estado e evidência |
| --- | --- | --- |
| P0 | Queda e recarga do motor CUDA | Pendente. A recuperação com HTTP simulado e os pilotos anteriores de reinício do controlador não cobrem a recarga dos pesos. Requer janela exclusiva. |
| P0 | Reinício da máquina | Pendente. Exige janela autorizada e verificação posterior do estado. |
| P0 | OpenCode com modelo real | Parcial. O [relatório anterior](../gtx1650/merge-recovery.md) registra um piloto com o modelo real. O teste desta rodada usa provedor simulado. |
| P0 | Migração de preferências | Testes locais cobrem precedência, preservação, backup, interrupção e versões desconhecidas. A versão 1 permanece compatível. |
| P1 | Decode pré-merge | O [relatório por carga](../gtx1650/continuity-decode-qualification.md) registra 39 rodadas válidas de `119fff8e` contra o release `a7eb267a`. A comparação cobre prompts de até 2.048 tokens. A revisão atual contém mudanças posteriores no harness e no servidor. Faixas longas e o executável atual seguem sem comparação equivalente. |
| P1 | Suíte completa de GPU | Pendente. As três falhas descritas no [piloto](agent-observability-pilot.md) exigem GPU livre e investigação da tolerância numérica. |
| P2 | Histórico e publicação | A suíte web cobre paginação e evidências. A publicação exige revisão do destino e autorização explícita. Nenhum envio foi realizado. |

Os pilotos anteriores de [continuidade](agent-observability-pilot.md) servem
como evidência histórica para fechamento da aba, compactação e reinício do
controlador com CUDA ativo. As alterações atuais no tratamento de falhas de
inferência exigem um novo piloto real quando houver recursos disponíveis.
