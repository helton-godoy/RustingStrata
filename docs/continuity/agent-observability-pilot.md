# Piloto de observabilidade com Turbo Racer

## Ambiente

Piloto web de 20 de dezembro de 2026. Qwen4 com 16.384 tokens e backend
CUDA na GTX 1650. O servidor web isolado encaminhou a inferência ao
processo que já tinha o modelo carregado. Essa configuração de teste
preservou o perfil de inferência e separou a reinicialização do controlador
da reinicialização do processo da GPU. O ensaio com a pilha inteira no
mesmo processo fica pendente.

A solicitação comum no chat pediu corrigir o título da página, verificar
os testes antes e depois e preservar a suíte. O projeto foi associado a uma
cópia independente. A checagem de SHA-256 do HTML original passou antes
e após a interrupção. A suíte da cópia de referência executou dois testes,
com falha esperada no título e aprovação do canvas.

## Evidência observada

- O cartão web mostrou a preparação do contexto na sequência 1, antes
  de qualquer checkpoint de turno. O painel recuperou a mesma atividade.
- O navegador manteve o painel aberto sem rolagem horizontal em 360,
  768, 1366 e 1920 px de largura. A divisão com Arquivos apareceu em
  1366 e 1920 px. Abaixo de 1100 px, o painel mostrou uma aba por vez.
  A divisão voltou automaticamente ao restaurar a largura. Pelo teclado,
  a seta esquerda no separador aumentou a largura de 460 para 476 px,
  manteve o foco no separador e atualizou a indicação acessível.
- A aba inicial foi fechada enquanto a tarefa estava ativa. Após reabrir,
  o mesmo chat mostrou o histórico e o estado da tarefa sem reenviar a
  solicitação.
- O servidor web isolado foi encerrado durante a inferência do turno 2,
  após já concluir o turno 1. A última atividade era a sequência 11,
  geração 1. O mesmo identificador retomou na sequência 12, geração 2,
  e concluiu chamadas de leitura no turno 2.
- Na geração 2, o agente publicou um plano de cinco etapas, com inspeção
  concluída, teste inicial em curso e correção pendente. O cartão e o
  painel completo reproduziram esses estados.
- O checkpoint registra a execução inicial dos testes pelo próprio agente
  no sandbox project-checks. O comando retornou código 1, com dois testes
  executados e uma falha no título. O teste do canvas passou.
- A suíte web, incluindo reconexão e troca de chat, passou com 13 testes.

## Correção e verificação funcional

O Qwen4 alterou apenas a linha do título em Turbo_Racer-v1.html.
O diff contra a referência confirmou que os testes permaneceram intactos.
A execução independente da suíte passou com dois testes. No turno 5,
o agente também executou check_project e gravou dois testes aprovados
no evento 40. No navegador, os cliques no canvas abriram a seleção e
iniciaram uma corrida que percorreu mais de 14 metros. A verificação
posterior do SHA-256 confirmou a integridade do HTML original.

No turno 7, o agente executou review_work após inspecionar o diff.
O checkpoint registrou a aprovação da revisão de um arquivo.

No turno 9, a tarefa terminou no estado completed, com o plano em 5/5 e
dois testes aprovados pela verificação automática do encerramento. A API
retornou 68 eventos consecutivos, de duas gerações, sem lacunas. O contexto
reportado no último turno foi de 10.212/16.384 tokens.

## Correções pontuais da fase 7

- A verificação que estoura o tempo (`timed_out`) agora chega à linha do
  tempo como `timed_out`, em vez de cair em `unverified`; há teste unitário
  cobrindo o mapeamento.
- A projeção do plano no snapshot inclui fase, critérios de aceitação,
  tentativas, reflexão/causa e indicador de etapa pronta. O cartão mostra
  última sincronização e revisão do plano; o painel filtra por atividade,
  arquivo, ferramenta e falhas, mostra contexto de bloqueio e trabalho
  independente, e persiste largura, seleção e rolagem por projeto.
- A retenção atual guarda até 512 eventos por tarefa e limita a
  consulta aos últimos 30 dias. A política de anexos detalhados e o
  limite de 256 MiB por projeto ainda estão pendentes.
- A suíte web passou de 13 para 19 testes, cobrindo plano vazio, falha
  parcial, replanejamento, desconexão e persistência separada por projeto.
  Os testes Rust direcionados e a suíte unitária do binário passam
  (149 testes, 1 ignorado).

## Ensaio de pressão concluído

O Qwen4 retomou a tarefa na geração 2 com CUDA ativo e contexto de
16.384 tokens. O histórico persistido contém 225 eventos. Foram
observadas oito compactações reais na mesma execução. No turno 7, o
contexto passou de 13.079 para 7.611 tokens. No turno 9, passou de
15.651 para 7.654 tokens. A tarefa terminou no turno 29, com plano 3/3,
revisão aprovada e dois testes aprovados pela verificação automática.
Uma execução independente da suíte confirmou os dois resultados.
O SHA-256 do HTML original permaneceu igual.

A comparação com atividade ligada e desligada continua pendente.

## Comparação de desempenho

O commit `e21755a4` permite iniciar o controlador com
`STRATA_AGENT_ACTIVITY=0` para desligar eventos e projeção do plano.
Os checkpoints, a fila e as verificações de qualidade continuam ativos.
Use armazenamentos independentes e cópias derivadas da mesma referência.

Alterne as execuções com e sem gravação. Compare cargas equivalentes
no mesmo processo de inferência e sem outra tarefa concorrente. Registre
tokens gerados, tempo de decode, tempo até o primeiro token e duração
total. Se o modelo escolher ferramentas ou tamanhos de saída diferentes,
registre a diferença e não atribua o tempo total à instrumentação.

Durante o piloto, o servidor de inferência já atendia uma tarefa de
desenvolvimento independente. Uma preparação de contexto do primeiro
piloto durou cerca de 144 segundos, conforme os eventos 62 e 63. Esse
intervalo inclui espera pelo servidor compartilhado. Não o usar como
medida de decode ou de sobrecarga da gravação de eventos. A comparação
de desempenho aguarda a conclusão das tarefas e um intervalo sem
inferências concorrentes.

Em uma instância de verificação sem inferência, importei apenas a tarefa
já concluída e o histórico do piloto. A ação **View activity** abriu
o plano em 5/5 sem enfileirar nova execução. O filtro de verificações
mostrou somente os dois resultados com dois testes aprovados.

Validei a prévia de arquivos com uma cópia do histórico que recebeu uma
referência sintética ao HTML já corrigido. Clicar no arquivo da linha do
tempo abriu **Preview of Turbo_Racer-v1.html** na área **Files**, enquanto
o plano continuou visível em **Agent**. A referência sintética verifica a
integração da interface. Ela não constitui evidência de uma nova edição
pelo agente.

## Latência da atualização no navegador

Medi 20 eventos sintéticos em uma cópia do histórico, com a tarefa
marcada como pausada para a fila não executar inferência. A medição
começou na gravação atômica do evento e terminou na primeira leitura
que o encontrou na linha do tempo da aba ativa. A consulta mantinha o
intervalo normal de dois segundos. A leitura do DOM teve resolução
aproximada de 75 ms.

| Amostras | Mediana | P95 | Máximo |
|---|---:|---:|---:|
| 20 | 1,538 s | 1,928 s | 1,929 s |

Os 20 eventos apareceram em menos de três segundos. O resultado valida o
trajeto do registro persistido até a interface local. A medição não inclui
o tempo anterior à gravação nem substitui o ensaio com inferência ativa.
