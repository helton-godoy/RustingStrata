# Compactação de conversas curtas e painéis web

Um ramo do Turbo Racer tinha só duas mensagens e já ocupava 13.192 tokens
da janela de 16.384. A compactação preventiva era acionada ao ultrapassar
80%. Como a retenção pedia duas mensagens, a interface não encontrava uma
parte antiga para resumir e devolvia a nova mensagem ao campo de envio.

O envio automático usa agora o resumo limitado também quando todas as
mensagens do ramo cairiam na retenção. Essa exceção libera contexto para
aquela requisição. O padrão continua em duas mensagens, a preferência do
usuário não é regravada e o histórico original continua visível. Quando
há mensagens mais antigas que podem ser compactadas, aplica-se a retenção
normal.

O [teste de regressão](../../tests/web_continuity.test.cjs) envia uma mensagem
comum a um ramo de duas mensagens que já ocupa 13.192 tokens. Ele verifica
que o histórico preserva as duas entradas, a retenção continua em dois e
a mensagem pendente segue depois do resumo. O mesmo teste falha na versão
anterior porque o envio retorna `false`. Um segundo teste protege o caminho
normal de retenção quando há mensagens mais antigas disponíveis.

## Controles e layout

- Arraste os separadores entre os painéis e o chat para ajustar as larguras.
  As setas também ajustam a largura, `Shift` acelera, `Home` e `End` usam os
  limites, e `Enter` ou um clique duplo restaura o padrão.
- A largura é lembrada pelo navegador. No desktop, os limites reservam
  espaço para o chat. Em telas estreitas, os painéis passam a se sobrepor
  ao conteúdo e se mantêm dentro da largura disponível.
- A janela de configurações aproveita a altura e largura disponíveis,
  mantém as abas e o botão de fechar visíveis e rola o conteúdo internamente.
- `Esc` com as configurações abertas fecha a janela. Um segundo `Esc` pode
  fechar o painel que ficou atrás dela. Na versão anterior, o primeiro já
  fechava o painel de arquivos.

No Chromium, foram verificados arraste, redimensionamento por teclado,
larguras preservadas após recarregar, troca entre arquivos, execução e
servidor, e abertura e fechamento da janela. Os testes abrangeram 320, 768,
1.100 e 1.440 px de largura. Em 320 px as três abas da janela de configurações
mantiveram largura de conteúdo igual à largura disponível, com rolagem
vertical quando necessária. O autoteste da interface e a suíte Node passaram.

## Teste no histórico original do Turbo Racer

Em 19/12/2026, o binário release com o código de `72d6680f` foi iniciado
com o launcher habitual e `serve --agent-serve`, usando o Swift Qwen4
35B A3B IQ4_XS real em 16.384 tokens. O navegador enviou uma mensagem
comum em cada ramo da conversa original, aberta em uma cópia isolada.
O limite da compactação permaneceu em 80% e a retenção em duas mensagens
em ambos os envios.

| Ramo original | Contexto antes | Resumo | Contexto após resposta | Resultado |
| --- | ---: | ---: | ---: | --- |
| 81% | 13.192 | 403 | 999 | A mensagem seguiu automaticamente e a resposta terminou. |
| 100% | 16.352 | 558 | 1.065 | A mensagem seguiu automaticamente e a resposta terminou. |

O HTML servido foi comparado byte a byte com a fonte corrigida. Os
checksums dos arquivos do projeto, do cadastro e da conversa original
permaneceram iguais. O HTML do jogo na cópia também ficou intacto. O perfil
vencedor, o launcher e as preferências de inferência mantiveram os valores
anteriores.

## Piloto autônomo com o projeto recriado pela Web

O servidor usou o Swift Qwen4 35B A3B IQ4_XS na GTX 1650, com a janela de
16.384 tokens. Para testar as correções de interface enquanto o binário
local era recompilado, a interface atual foi servida por um proxy local
para o servidor de inferência. Nenhuma requisição do teste saiu do
computador. O fluxo selecionou um diretório temporário, criou Turbo Racer
com o botão de novo projeto e enviou uma cópia de `Turbo_Racer-v1.html`
e o teste de foco pelo painel de arquivos. Uma mensagem comum iniciada
por “Melhore” entrou na fila com comandos isolados explicitamente
habilitados e sem operações de escrita Git.

A aba foi fechada com a tarefa em execução. O agente avançou até a rodada
7 e compactou de 14.562 para 7.220 tokens antes de gravar o checkpoint.
O processo de teste foi então encerrado com a GPU ativa e reiniciado
com o mesmo diretório de estado. A fila preservou o identificador,
mudou da geração 1 para a 2 e avançou na rodada 8, sem outro envio.
Houve seis compactações adicionais nas rodadas 9, 11, 13, 15, 19 e 20,
e a tarefa concluiu na rodada 22. Ao reabrir a página, o projeto mostrou
esta mesma tarefa como concluída.

O agente adicionou `tabindex="0"` ao canvas e uma regra de foco visível.
A comparação confirmou que somente o HTML da cópia mudou, com o
JavaScript idêntico. O teste de foco falhou na cópia de referência e
passou na edição, com códigos de saída conferidos separadamente.
No Chromium, Tab colocou o foco em `gameCanvas` e o estilo calculado
mostrou contorno sólido de 3 px. Os checksums do cadastro, da conversa
e dos arquivos originais permaneceram iguais.

| Componente | Evidência desta validação |
| --- | --- |
| Memória | Consulta e gravação foram chamadas. A regra de preservar o original persistiu. Testes unitários cobriram recuperação BM25 e detecção de arquivos alterados. |
| Compactação | O Qwen4 comprimiu o contexto e retomou ferramentas na mesma tarefa. O fallback e a renovação de contexto também passaram em testes automatizados isolados. |
| Planejamento | O agente atualizou etapas e registrou evidências de edição, teste e revisão. O checkpoint final guardou só a etapa de revisão no plano ativo. A trilha de ações continuou disponível, mas a substituição do plano pode apagar etapas da visualização corrente. |
| Ferramentas | Leitura, edição, comando Bubblewrap, inspeção Git e revisão foram executados. Worktree, checkpoints e reversão passaram em testes nativos isolados, fora da tarefa web. |
| Mapa do repositório | `repo_map` foi chamado no Turbo Racer. O teste unitário de classificação e referências cruzadas passou. |
| Sandbox | O painel fez upload para a cópia e os comandos rodaram com Bubblewrap. As validações de pasta, caminhos e links passaram em testes automatizados. Docker não estava instalado. |
| Servidor e interface | Criação, fila, avanço sem navegador, recuperação após reinicialização e visualização do estado final passaram. |

O perfil de tarefas web não expôs pesquisa na internet, gravações Git,
reversão ou mudança de worktree. Não havia servidor MCP configurado.
Esses itens ficaram fora da validação ponta a ponta pela Web.

Para desbloquear o piloto, duas correções locais foram registradas.
`deefec50` separa a função que monta o prompt da caixa de diálogo do
navegador. `4e8ab491` exibe o controle de ferramentas do projeto mesmo
sem Docker ou MCP, pois a fila usa um executor diferente. Os dez testes
Node passaram, incluindo regressões para essas duas falhas. Também
passaram os testes selecionados do agente, da integração nativa, do
sandbox e do armazenamento de chats e projetos.

## Pedidos que começam pelo sintoma

A mensagem real “O jogo não inicia, verifique o problema e corrija.”
caiu no chat comum porque a versão anterior exigia um verbo de ação no
começo do texto. O cadastro do chat não tinha identificador de tarefa
na fila. Naquele servidor não havia Docker nem MCP, então a resposta
comum não dispunha das ferramentas do agente persistente. As hipóteses
da resposta sobre o jogo não foram confirmadas por inspeção.

O roteamento agora reconhece um pedido explícito depois da descrição do
problema. Se o projeto estiver selecionado e as ferramentas de
desenvolvimento estiverem desligadas, o envio é interrompido com aviso,
preservando o texto. Com autorização, a mesma mensagem entra na fila.
O teste protege os dois caminhos e verifica que perguntas explicativas
podem continuar no chat comum.

Em um teste de navegador com API simulada, a frase exata permaneceu no
campo de envio enquanto as ferramentas estavam desligadas. Após a
ativação, houve uma única chamada à fila e nenhuma chamada ao chat comum.
Uma cópia do HTML atual do projeto também foi aberta na prévia isolada.
Os cliques em JOGAR e CORRER avançaram da tela inicial até a corrida.
A cópia usa `gameCanvas`, inicializa o canvas no script após o elemento
e já limita `dt` a 0,05 s. Nenhum arquivo do jogo foi alterado.
