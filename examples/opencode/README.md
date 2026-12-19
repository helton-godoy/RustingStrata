# OpenCode com Qwen4 para software e DevOps

O perfil usa OpenCode v2, a API local de Chat Completions e instruções de trabalho em português do Brasil.

1. Obtenha os dois shards `UD-Q4_K_M` do [Qwen4-35B-A3B da Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B/tree/main/UD-Q4_K_M) da mesma revisão. Mantenha-os no mesmo diretório e informe o primeiro shard em `MODELO_GGUF`.
2. Na máquina de inferência, inicie o servidor com o alias usado pelo perfil.

   ```sh
   rustingstrata serve --preset examples/opencode/rustingstrata.toml --model "$MODELO_GGUF"
   ```

3. Coloque [opencode.json](opencode.json) e [opencode-ptbr.md](opencode-ptbr.md) na raiz do projeto onde o agente vai trabalhar. Se já houver configuração, incorpore o provider, o modelo e a entrada em `instructions`. Inicie `opencode` nesse projeto. O perfil usa o servidor em loopback. Se você habilitar autenticação no servidor com `STRATA_API_KEY`, configure `settings.apiKey` no provider para ler `{env:STRATA_API_KEY}` e exporte a variável também no ambiente do cliente.

A janela do servidor inclui a entrada e a saída. Se reduzir `--ctx` ou alterar `--max-tokens`, ajuste também `limit.context`, `limit.output` e `min-output-tokens` no preset. O nível de raciocínio `high` é o padrão de trabalho do servidor. Os testes de protocolo usam `off` e temperatura zero para manter as respostas curtas.

O preset reserva até 3072 tokens para a saída solicitada. Quando o espaço disponível fica abaixo desse valor, o servidor responde HTTP 400 antes de gerar uma resposta incompleta. Solicitações menores exigem apenas o espaço solicitado. A opção `--min-output-tokens` é opcional e se aplica ao motor principal. Sem ela, o comportamento anterior é preservado. Os logs `budget` mostram os limites e o motivo de uma finalização por comprimento.

## Continuidade automática

Use OpenCode v2 com um servidor persistente no mesmo computador. Na raiz do projeto em que o agente vai trabalhar, instale o perfil acima. Em outro terminal, inicie o servidor OpenCode com uma senha local e mantenha-o em execução.

```sh
read -rs -p 'Senha local do OpenCode: ' OPENCODE_SERVER_PASSWORD
export OPENCODE_SERVER_PASSWORD
export OPENCODE_SERVER_USERNAME=opencode
opencode serve --hostname 127.0.0.1 --port 4096
```

No terminal do supervisor, exporte as mesmas credenciais. Informe o caminho absoluto do RustingStrata e o diretório do projeto.

```sh
python3 /caminho/RustingStrata/tools/opencode_continuity.py \
  --url http://127.0.0.1:4096 --directory "$PWD" \
  --task 'Implemente a tarefa e execute os testes pertinentes.'
```

Para acompanhar uma sessão existente, substitua `--task` por `--session ID_DA_SESSAO`. A interface pode conectar-se ao mesmo servidor com `opencode --server http://127.0.0.1:4096 --session ID_DA_SESSAO`. Evite enviar instruções simultâneas pela interface enquanto o supervisor controla a retomada.

O supervisor observa os eventos de sessão e compactação. Ao detectar falha de compactação, erro de limite de contexto ou resposta encerrada por comprimento, grava um checkpoint local, interrompe a sessão anterior e inicia outra com o mesmo agente, modelo e permissões quando disponíveis. O encerramento por comprimento também pode indicar um limite de saída. O checkpoint reúne o objetivo, o último resumo disponível, referências de ferramentas, estado do Git e notas opcionais de `.opencode/continuity.md`. Para tarefas longas, mantenha nesse arquivo um resumo breve de decisões, arquivos e testes pendentes. O agente deve conferir o estado real antes de repetir operações.

O estado fica por padrão em `${XDG_STATE_HOME:-$HOME/.local/state}/rustingstrata/opencode/`. Contém texto da tarefa e pode conter comandos. O arquivo é criado com permissão 0600. Para retomar após fechar o supervisor, execute o mesmo comando com `--directory` e `--url`, sem `--task` ou `--session`. Use `--state /caminho/arquivo.json` para separar tarefas e retome com o mesmo caminho. O padrão permite duas retomadas. Ajuste com `--max-recoveries`. Uma falha de outra natureza encerra a supervisão com erro e preserva o estado.

O supervisor precisa permanecer em execução para detectar falhas. Ele tenta reconectar após erros transitórios e retoma sessões sem atividade nem conclusão após 120 segundos. Ajuste esse intervalo com `--stall-seconds` ou use 0 para desativá-lo. O supervisor não reinicia o serviço OpenCode ou o servidor de inferência. Se fechar o supervisor, execute-o novamente após restaurar o serviço. A retomada pode perder detalhes antigos e não garante a conclusão de operações interrompidas. Confira efeitos externos antes de repeti-los. A nova sessão mantém as permissões do OpenCode e não aprova ações automaticamente.

## Testes de continuidade

```sh
python3 tests/test_opencode_continuity.py -v
OPENCODE_LIVE_TEST=1 python3 tests/test_opencode_continuity.py -v
```

O segundo comando requer OpenCode v2 e usa um provedor HTTP simulado para provocar uma falha real de compactação na API do OpenCode. Verifica a criação da sessão de retomada e o envio do checkpoint. Os testes unitários cobrem classificação, gravação privada e repetição segura do envio.

Para testar a reserva de saída no servidor compilado, informe um GGUF local. O teste inicia uma instância isolada em CPU.

```sh
STRATA_TEST_MODEL="$MODELO_GGUF" python3 tests/test_opencode_budget.py -v
```

O binário padrão é `target/debug/rustingstrata`. Use `STRATA_TEST_BINARY` para selecionar outro. Para ativar a reserva no servidor em uso, compile e reinicie o RustingStrata com `--max-tokens 3072 --min-output-tokens 3072`, preservando os demais parâmetros de hardware e o alias configurado no OpenCode. O servidor já em execução não recebe a alteração automaticamente.

## Testes com o servidor em execução

Na raiz do RustingStrata, execute:

```sh
python3 tests/opencode_e2e.py -v
```

O teste verifica a descoberta do alias, os deltas SSE de texto com acentos, a marca `[DONE]`, a chamada com argumentos estruturados e o retorno da ferramenta correlacionado pelo ID. A segunda resposta precisa incorporar um valor criado pelo teste depois da chamada. Use `STRATA_E2E_URL` para outro endereço ou porta, incluindo `/v1`.

Com o OpenCode v2 instalado, inclua o teste do cliente real:

```sh
STRATA_E2E_OPENCODE=1 python3 tests/opencode_e2e.py -v
```

O teste inicia o OpenCode num diretório temporário, carrega o perfil, verifica a execução da ferramenta `read` e confere se a resposta reproduziu a linha com um código criado para aquela execução.

## Agente nativo em Rust (`rustingstrata agent`)

Como alternativa mais leve em memória e sem dependências Node.js externas, o binário inclui o subcomando nativo `rustingstrata agent` (ver [`docs/LOCAL_AGENT.md`](../../docs/LOCAL_AGENT.md)). Ele compartilha automaticamente `.opencode/continuity.md` (lendo notas ao iniciar/compactar e espelhando progresso nos marcos de planejamento), usa o mesmo orçamento `--ctx 16384 --max-tokens 3072` e o mesmo servidor `rustingstrata serve --preset examples/opencode/rustingstrata-gtx1650.toml` (ou `bench/gtx1650/scripts/run-qwen4-optimized.sh serve --agent-serve`). Use apenas **um controlador por sessão** no mesmo diretório de trabalho: `opencode` + `opencode_continuity.py` **ou** `rustingstrata agent`.

## Alternativa em máquinas com pouca memória (GTX 1650 4 GiB)

O Swift-Qwen4-35B-A3B `IQ4_XS` e o UD-IQ4_XS usam o mesmo perfil OpenCode e o mesmo alias. Aponte `MODELO_GGUF` para o primeiro shard. Com desktop ativo em 4 GiB de VRAM, `--vram-margin 256` falhou por OOM (`CUDA_ERROR_OUT_OF_MEMORY`) em cargas reais; use **margem de 384 MiB** pelo preset validado [`rustingstrata-gtx1650.toml`](rustingstrata-gtx1650.toml) ou pelo launcher com `--agent-serve`, mantendo `limit.context` em `16384`:

```sh
# Opção A: preset dedicado à GTX 1650 (preserva precisão sem requantização densa)
rustingstrata serve --preset examples/opencode/rustingstrata-gtx1650.toml --model "$MODELO_GGUF"

# Opção B: launcher GTX 1650 com modo agente (--dense-requant q4_0+head padrão; use --quality para desligar)
MODEL="$MODELO_GGUF" bench/gtx1650/scripts/run-qwen4-optimized.sh serve --agent-serve
```

O [benchmark local do Swift](../../docs/swift-qwen4-iq4-xs.md) mede desempenho com prompts de até 2048 tokens e [`docs/LOCAL_AGENT.md`](../../docs/LOCAL_AGENT.md) documenta a análise de janela de contexto e o sweep em `tools/agent-context-sweep.sh`. Para decidir qual checkpoint usar como padrão, compare os dois com as mesmas tarefas em PT-BR, ferramentas e orçamento de contexto. Registre acerto do patch, verificações executadas, chamadas válidas e tempo total por tarefa.

## Preferências persistentes no launcher

O comando `MODEL="$MODELO_GGUF" bench/gtx1650/scripts/run-qwen4-optimized.sh serve --agent-serve`
carrega automaticamente as preferências locais antes dos padrões validados.
O mesmo ocorre em `bench/gtx1650/scripts/run-qwen4-optimized.sh agent`.
O OpenCode recebe esses ajustes pelo servidor RustingStrata ao qual se conecta.
Reinicie o servidor para aplicar mudanças. Não é necessário alterar o comando
de carregamento existente. O ambiente explícito, incluindo `MODEL`, prevalece
sobre o arquivo persistente. Consulte o
[procedimento de persistência e atualização](../../docs/gtx1650/update-continuity.md).
