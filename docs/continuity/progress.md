# Registro da implementação de continuidade

A referência local `safety/autonomous-continuity` aponta para `45d86ae1`.
O perfil vencedor, o launcher e o carregador de preferências foram comparados
com essa referência e mantêm os mesmos conteúdos.

| Fase | Resultado registrado |
| --- | --- |
| 1. Diagnóstico | `e561ced4` reproduz a parada em 16.384 tokens com SSE simulado e compara as ferramentas anteriores. Ver [diagnóstico](diagnosis.md). A sessão original do Turbo Racer ainda precisa de validação com o modelo real. |
| 2. Persistência por projeto | `d15171da` grava metadados em arquivo privado, com sincronização e troca atômica. Faltam configuração inicial de raiz, provisionamento e adoção ou migração assistida de homônimos. |
| 3. Controlador no servidor | Pendente. O servidor ainda depende da aba para o ciclo web. Faltam a fila persistente, reconexão, pausa e retomada automática após reiniciar o servidor. |
| 4. Memória e recuperação | `f97afb93` e `fa37405f` usam uma entrada limitada para o resumo quando falta espaço e retomam em nova rodada com as ferramentas habilitadas pelo usuário. Faltam memória adaptativa compartilhada com o servidor e renovação automática de sessão após falha de resumo. |
| 5. Planejamento e revisão | `df10d03a` registra o resultado de operações persistentes antes de seguir. Etapas independentes continuam elegíveis e etapas bloqueadas impedem declarar sucesso. A retomada da CLI ainda exige `--resume`. |
| 6. Interfaces | O fluxo web de truncamento foi corrigido. Pendente a adoção do mesmo controlador pela Web, CLI e OpenCode e a identificação automática de tarefas de desenvolvimento. |
| 7. Qualificação | `dd68bfc1` adiciona as verificações Web e de preferências à CI. Faltam a campanha real de continuidade e as medições de desempenho após integrar o controlador. |

## Verificação local

- Cinco cenários Web com SSE simulado. Incluem resumo bem-sucedido, resumo
  truncado, continuação por prefixo, ferramentas desligadas e cancelamento.
- Quatro testes de armazenamento de chats e projetos.
- 23 testes unitários do agente e nove testes de integração.
- Teste de preservação das preferências ao trocar de checkout.
- Auditoria de arquivos e conferência do diff com a referência de segurança.

Para desfazer uma entrega, reverta seus commits na ordem inversa de
dependências. Preserve o armazenamento dos projetos e os checkpoints do
agente ao alternar versões. Os resultados acima não incluem um benchmark
com o Qwen4 nem um teste com a aba fechada.
