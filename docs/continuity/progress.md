# Registro da implementação de continuidade

A referência local `safety/autonomous-continuity` aponta para `45d86ae1`.
O perfil vencedor, o launcher e o carregador de preferências foram comparados
com essa referência. As calibrações permanecem fora da atualização.

| Fase | Implementação e evidência |
| --- | --- |
| 1. Diagnóstico | `e561ced4` reproduz a interrupção em 16.384 tokens com SSE simulado e compara o histórico das ferramentas. [Diagnóstico](diagnosis.md). |
| 2. Pastas persistentes | `d15171da` e `d888d203` persistem metadados, pedem confirmação antes de gravar a primeira raiz e provisionam uma pasta por projeto. A migração de um workspace interno compara os arquivos copiados antes de publicar o vínculo e mantém o original. Um projeto externo existente pode ser adotado. |
| 3. Controlador no servidor | `9a1d7f38` adiciona fila persistente, execução única, comandos de controle e recuperação de tarefas que estavam em execução. Nos testes, o controlador retomou um checkpoint contra o Qwen4 real, com uma entrada de fila previamente marcada como interrompida. |
| 4. Contexto e memória | `f97afb93`, `fa37405f` e `9c5babbb` recuperam respostas truncadas, usam os mecanismos de compactação do agente no servidor e renovam a sessão diante de repetição. A reconstrução usa decisões e evidências relevantes recuperadas por BM25, omitindo resultados reconhecidos como desatualizados. |
| 5. Revisão e a recuperação de efeitos | `df10d03a` impede concluir com etapas obrigatórias bloqueadas e preserva ações concluídas. `822d5877` confirma uma gravação interrompida quando o conteúdo já coincide com o solicitado. Efeitos que não podem ser confirmados ficam marcados como incertos. |
| 6. Interfaces | `de8a5079`, `9c5babbb` e `e846fa60` encaminham pedidos de desenvolvimento pelo chat web, adicionam a CLI `agent-jobs` e permitem acompanhar a tarefa pelo supervisor do OpenCode. O OpenCode continua com sua própria integração de inferência e supervisão de sessões. |
| 7. Validação | Testes de migração, Web, agente e ciclo da fila. Teste HTTP com um servidor separado, sem modelo, para configurar raiz, criar pasta e consultar a fila pela CLI. Teste do OpenCode instalado com provedor simulado. Dois pilotos com Qwen4 real usando o servidor de inferência existente. |

## Uso

Continue iniciando o servidor com o launcher habitual e `serve --agent-serve`.
A versão nova entra em uso na próxima inicialização. As tarefas persistentes não usam o limite total de rodadas da CLI interativa (`897cc76e`). No chat web, selecione o
projeto, habilite as ferramentas e descreva a alteração. O encaminhamento
automático cobre pedidos de desenvolvimento reconhecidos pela interface, como
“Melhore a renderização do jogo”. A página do projeto mostra tarefas e controles.
Fechar a aba não encerra a fila. Uma pausa ou um cancelamento explícito é
atendido no próximo limite de execução e não desfaz alterações já aplicadas.

No primeiro projeto novo, confirme o diretório base ou informe outro caminho.
Se o nome já existir, a interface permite adotar o projeto encontrado, escolher
um nome de diretório diferente ou migrar o workspace interno. A migração
recusa links e arquivos especiais e preserva a origem como backup. Se uma
cópia foi interrompida antes da publicação do vínculo, examine o destino
parcial antes de reutilizá-lo. Uma pasta externa vinculada continua disponível
para adoção e o fluxo de migração implementado cobre workspaces internos.

A CLI usa a mesma fila. Escolha um identificador de 6 a 40 letras minúsculas
ou dígitos. Para um servidor autenticado, use `STRATA_AGENT_API_KEY`.

```sh
rustingstrata agent-jobs start --id gamefix01 --project PROJECT_ID --task 'Corrija as colisões'
rustingstrata agent-jobs list
rustingstrata agent-jobs pause gamefix01
rustingstrata agent-jobs resume gamefix01
rustingstrata agent-jobs cancel gamefix01
python3 tools/opencode_continuity.py --server-job gamefix01
```

No modo `--server-job`, o supervisor acompanha a fila sem criar uma segunda
sessão de edição. Use o modo nativo de sessões do OpenCode para tarefas que
ele próprio controla. Evite executar dois agentes sobre os mesmos arquivos.

As tarefas da fila podem editar a raiz aprovada. Pesquisa externa, commits
Git e troca de worktree ficam desabilitados nessas tarefas. A execução de
testes requer autorização na página do projeto ou `--run-checks` na CLI e
usa Bubblewrap. Quando a execução de testes está desabilitada, a revisão
interna continua ativa e a validação por comando pode ser feita externamente.

## Evidências e limites da validação

Com o Qwen4 ativo no servidor local, execute
`bash tools/test_agent_queue_live.sh` para reproduzir a retomada da fila.
O teste usa uma pasta temporária e registra o caminho dos artefatos.

O piloto da CLI foi interrompido após uma rodada e retomado com `--resume`.
No piloto da fila, um novo controlador leu um registro persistido em execução
e carregou o checkpoint existente na geração seguinte. O Qwen4 corrigiu
`calc.py`, executou a revisão e concluiu. Dois testes externos verificaram
a função. O piloto da fila chegou a cerca de 5.600 tokens de contexto.
Um piloto adicional com histórico sintético atingiu 15.129 de 16.384 tokens.
A compactação reduziu o contexto da rodada seguinte a 5.762 tokens. O modelo
rejeitou várias atualizações de plano por referências inválidas. Após
interromper o piloto, retomamos o mesmo checkpoint com as mensagens de
evidência corrigidas em `d9ae0a88`. O modelo editou o arquivo na rodada 12,
revisou na rodada 15 e concluiu na 17. Os dois testes externos passaram.
A renovação automática diante de falhas e a segunda compactação ainda não
foram observadas nesse piloto.

A execução persistente foi testada sem uma conexão de navegador, e a
recuperação usou uma fila persistida com estado de interrupção. Ainda faltam
um ensaio de queda do processo completo com GPU, o cenário prolongado do
Turbo Racer atravessando duas compactações com Qwen4 real e um benchmark
de decode por carga. A configuração vencedora permanece a referência.

Faça backup de `agent-jobs/`, dos registros de projetos e do estado XDG do
agente antes de alternar versões. Pare a fila antes de reverter o código.
O histórico local conserva o checkpoint inicial e cada entrega.
