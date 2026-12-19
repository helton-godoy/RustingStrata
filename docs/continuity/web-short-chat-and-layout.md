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
