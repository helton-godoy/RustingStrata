# Qualificação real do Turbo Racer

Em 19/12/2026, a versão release `a7eb267a` executou o Swift Qwen4 35B A3B
IQ4_XS em CUDA na GTX 1650 de 4 GiB, driver 595.91.07, com 16.384 tokens.
O teste usou uma cópia controlada do cenário Turbo Racer. A tarefa precisava
ler oito arquivos de requisitos, corrigir a aceleração, registrar o último
caso de cada arquivo e revisar os dois arquivos produzidos. Todas as ações
ocorreram na mesma tarefa da fila persistente.

## Queda e retomada

O servidor de teste foi encerrado com `SIGKILL` depois da primeira rodada
persistida, enquanto iniciava a segunda geração. Havia 3.386 MiB alocados
no processo pela GPU. Um novo servidor abriu o mesmo armazenamento,
carregou o modelo em CUDA e retomou automaticamente o mesmo identificador de
tarefa na geração 2 da fila. A primeira ação após a queda foi a leitura da
segunda rodada. A tarefa concluiu na rodada 20, com quatro etapas do plano
concluídas e revisão interna aprovada.

A verificação externa confirmou a soma do boost em dois casos e os oito
identificadores terminais no relatório. O agente tinha permissão para editar.
A execução de comandos pelo agente ficou desabilitada, por isso os testes
foram executados pelo piloto após a conclusão.

## Compactação na mesma tarefa

| Rodada | Tokens antes | Tokens depois |
| ---: | ---: | ---: |
| 5 | 13.821 | 6.998 |
| 7 | 14.225 | 7.195 |
| 9 | 14.420 | 7.155 |
| 11 | 12.109 | 4.968 |
| 14 | 14.299 | 7.494 |
| 19 | 12.703 | 9.034 |

As reduções usam a contagem de tokens do servidor e os valores anteriores
à geração devolvidos ao agente. O checkpoint final contabilizou 12 rodadas
arquivadas e nenhuma renovação completa de sessão. A janela permaneceu em
16.384 tokens. Os [resultados estruturados](turbo-live-qualification.json)
incluem memória de GPU e estado da recuperação.

O launcher e os valores vencedores foram preservados. A calibração foi
conferida byte a byte. O servidor de teste atualizou o perfil local de
roteamento de especialistas no encerramento normal. A cópia anterior foi
restaurada e conferida byte a byte. O piloto reproduzível usa cópias
isoladas desses caches para evitar essa atualização no cache principal.

## Como repetir

Com a GPU disponível e o binário release atualizado, aponte `MODEL` para
o primeiro shard do mesmo GGUF e execute:

```sh
MODEL="$MODELO_GGUF" python3 tools/test_turbo_continuity_live.py
```

O piloto cria uma pasta temporária, confirma a alocação CUDA do processo
que iniciou e encerra apenas esse processo para simular a queda. O projeto
original do Turbo Racer não participa do teste. Os logs e o armazenamento
da fila ficam na pasta temporária indicada pelo piloto.
