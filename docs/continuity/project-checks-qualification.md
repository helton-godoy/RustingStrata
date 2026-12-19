# Qualificação da verificação de projetos na Web

## Condições do piloto

- Qwen4 local em CUDA, com janela de 16.384 tokens. A interface, a fila e o diretório de tarefas rodaram numa instância de teste. Apenas a inferência foi encaminhada ao servidor Qwen4 que já estava ativo. O perfil de inferência e o servidor habitual foram preservados.
- O Turbo Racer foi criado pela interface Web e recebeu uma cópia do HTML original. O piloto adicionou à cópia uma suíte Python com duas asserções, para o título e o canvas, e uma configuração de verificação com a ação `test`.
- O teste do título falhou na linha de base. O teste do canvas passou. A tarefa enviada como mensagem comum pedia a mudança de apenas uma linha, mantendo a lógica, os testes e a configuração.

## Primeiro piloto

O Qwen4 inspecionou a cópia, aplicou a edição no título e solicitou a finalização. O gatilho `pre_finish_test` executou `python3 -m unittest discover -s tests -v` via Bubblewrap. O registro da fila contém código de saída 0, dois testes aprovados e o resultado individual de cada teste. O modelo não chamou o terminal nem o adaptador de testes nessa execução.

Na prévia Web, o primeiro clique abriu a seleção e o segundo iniciou a corrida. A distância observada após o início foi de aproximadamente 77 metros. A comparação byte a byte confirmou que só o título mudou. A soma SHA-256 do jogo original continuou igual. A configuração e a suíte da cópia tiveram conteúdo idêntico antes e depois da tarefa.

O registro do primeiro piloto revelou que uma atualização parcial do plano removia etapas anteriores. As chamadas seguintes passaram a mesclar atualizações por ID, conservando dependências e evidências omitidas no envio. Há uma regressão automatizada para a atualização parcial.

## Revalidação com o plano preservado

A versão com a correção executou uma segunda tarefa via Web, sobre outra cópia do mesmo jogo. O Qwen4 concluiu as etapas de inspeção e edição. A atualização enviada pelo modelo omitiu as dependências, e o checkpoint final conservou a dependência da edição com relação à inspeção, além das evidências das duas etapas.

O gatilho voltou a executar os dois testes com código de saída 0. O agente concluiu em sete turnos, usando 7.605 dos 16.384 tokens de contexto no turno de finalização. Novamente, apenas o título mudou. A soma do original, a suíte e a configuração da cópia foram verificadas. A compilação release iniciou uma instância de teste e informou o executor Bubblewrap disponível sem instalação do Docker.

## Verificações automatizadas

- 141 testes do binário aprovados, com um teste de recuperação real ignorado por depender de um checkpoint interrompido.
- 9 testes de integração do agente aprovados, cobrindo o gatilho de finalização, revisão, retomada e reversão.
- 12 testes da interface Web aprovados.
- A regressão do gatilho de finalização executou uma suíte vazia, uma suíte com falha e uma suíte com sucesso. Só a última liberou a conclusão. A falha incluiu local e trecho da asserção.
