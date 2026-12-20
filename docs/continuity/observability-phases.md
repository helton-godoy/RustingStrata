# Rastreabilidade da observabilidade do agente

O ponto local de reversão anterior ao trabalho é `cbaf5d17`.
As fases abaixo agrupam os commits de implementação por responsabilidade.
O perfil de inferência e a calibração da GTX 1650 permanecem inalterados.

| Fase | Entrega | Commits de referência |
| --- | --- | --- |
| 1 | Eventos estruturados de ciclo de vida | `40f11115` |
| 2 | Persistência, retenção e reconciliação após interrupção | `f9693875`, `035042a6`, `3cd80541`, `fab64948` |
| 3 | Consulta incremental e evidências de execução | `a1cd6854`, `7967eeae`, `57e9c553`, `7c2441a3` |
| 4 | Resumo no chat e acompanhamento de estado | `b55ea1ad`, `3c36b899`, `ac3e0271` |
| 5 | Painel adaptativo, divisão e filtros | `5f9c392d`, `13e118de`, `aa6e0146`, `d19796cc` |
| 6 | Controles, recuperação e inspeção de arquivos | `2237ef12`, `15167d79`, `496a7bb4` |
| 7 | Testes web e qualificação com Qwen4 | `78418834`, `c6ba4940`, `43a4eb6f`, `1bb11cc1` |

As evidências de execução real estão em
[Ensaio com Turbo Racer](agent-observability-pilot.md). O ensaio de pressão
registrou oito compactações com contexto de 16.384 tokens e retomada após
reinicialização do controlador. O processo de inferência permaneceu ativo
nesse ensaio. A inicialização completa do motor e do controlador é um
cenário distinto, descrito no registro do piloto.

As extensões posteriores de arquivo histórico e anexos são descritas em
[Harness](../HARNESS.md). Para reverter uma entrega, examine os commits
posteriores e reverta os commits correspondentes em ordem inversa, mantendo
os dados privados do servidor em backup separado. A reversão do código não
restaura anexos removidos pela política de retenção.

O ensaio final e a comparação de desempenho estão registrados em
[Qualificação com Qwen4](agent-observability-pilot.md).
