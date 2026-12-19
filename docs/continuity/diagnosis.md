# Interrupção do desenvolvimento no chat web

A sessão do Turbo Racer começou com uma mensagem comum. A interface mostrou
3.183 tokens gerados, contexto em 100% e parada por limite. O número exibido
não permite distinguir sozinho o teto configurado para a resposta do espaço
que restava na janela. A revisão exata do binário da captura não foi identificada.

## Reprodução isolada

Em `e561ced4`, execute `node --test tests/web_continuity.test.cjs` para
reproduzir o comportamento original. O teste usa o JavaScript da interface
com SSE simulado. Uma resposta com motivo `length` e 16.384 tokens ocupados
termina sem nova requisição. Com 129 tokens livres, a mesma resposta dispara
uma continuação. Com 128, fica parada. Os testes nas revisões seguintes
validam a recuperação corrigida.

Na versão de referência, a continuação reaproveita o prefixo e exige mais
de 128 tokens livres. A compactação automática só é chamada por `send`,
antes de enviar outra mensagem. Um objetivo ativo pode gerar esse envio.
Uma mensagem comum não entra no ciclo de objetivo. A continuação textual
e a solicitação de resumo não incluem ferramentas. A compactação também
envia o histórico de inferência com uma instrução adicional, o que pode
impedir a geração do resumo se não houver espaço suficiente.

## Ferramentas históricas

| Revisão ou cópia | Evidência | Decisão para implementação |
| --- | --- | --- |
| `v1.4.3` em `b2828b7`, `snapshot/v1-local` em `5af57a3` e `snapshot/v1.4.3-local` em `492aa29` | As árvores verificadas não contêm os módulos atuais de sandbox e agente. | Usar como contraste histórico. |
| `release-1.6.1` em `f737527` e `wip/1.6.1-local` em `cb37a0e` | Cadastro de projetos, pasta compartilhada, sandbox, ferramentas MCP e comandos de chat. A linhagem contém `8fc59b0`, `9a1d24c`, `2be4aec` e `6e72bec`. | Reutilizar as proteções e autotestes já integrados à interface atual. |
| Worktree `main` em `e145a23` e snapshot local `461acae` | O worktree possui `src/dev_tools/` não rastreado. O snapshot mantém a implementação. Inclui guardas de caminho e comandos, snapshots antes de edição, estado de tarefas e compactação de resultados de comandos. | Adaptar a ideia de registrar a intenção antes da edição e limitar resultados. O snapshot anterior à edição não identifica sozinho se uma execução interrompida aplicou todos os efeitos. |
| Agente atual | `compact.rs`, `memory.rs`, `plan.rs`, `repomap.rs` e `tools.rs` já oferecem recursos equivalentes e testes de retomada. São usados pelo ciclo da CLI. | Compartilhar o ciclo e acrescentar persistência de operações, verificação de efeitos e coordenação por projeto. |

O perfil de inferência e a calibração ficam fora do escopo do diagnóstico.
A reprodução não usa o modelo real, portanto não mede desempenho nem prova
que a sessão original tinha ferramentas de projeto habilitadas.
