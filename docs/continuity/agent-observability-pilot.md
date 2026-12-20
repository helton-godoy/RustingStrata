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
- A divisão com Arquivos apareceu em 1366 × 850. Em 360 × 800, o painel
  mostrou uma aba por vez.
- A aba inicial foi fechada enquanto a tarefa estava ativa. Após reabrir,
  o mesmo chat mostrou o histórico e o estado da tarefa sem reenviar a
  solicitação.
- O servidor web isolado foi encerrado durante a inferência do turno 2,
  após já concluir o turno 1. A última atividade era a sequência 11,
  geração 1. O mesmo identificador retomou na sequência 12, geração 2,
  e concluiu chamadas de leitura no turno 2.
- A suíte web, incluindo reconexão e troca de chat, passou com 13 testes.

## Qualificação pendente

Ainda é necessário confirmar o resultado final da tarefa, a revisão e a
corrida no navegador. O ensaio de duas compactações na mesma execução,
a comparação de decode por carga e a validação dos limites de latência
também continuam pendentes.
