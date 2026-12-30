# Swift Qwen 4 35B A3B no OpenCode e Qwen Code

Configuração local validada em 20/12/2026 na GTX 1650 de 4 GiB e 32 GiB de RAM.
O modelo é o Swift Qwen 4 35B A3B IQ4_XS, servido pelo RustingStrata em
`http://127.0.0.1:8080/v1`, com o identificador `qwen4-swift-35b-a3b`.

## Configuração aplicada

1. O serviço de usuário `rustingstrata-swift.service` inicia o launcher com o
   primeiro fragmento GGUF em `MODEL` e os argumentos
   `serve --agent-serve --coding --ctx-32k --alias qwen4-swift-35b-a3b`.
   Ele está habilitado para iniciar com o gerenciador de serviços do usuário.
2. Em `~/.config/opencode/opencode.json`, o provedor `rustingstrata` usa a
   API compatível com OpenAI. O modelo principal aponta para
   `rustingstrata/qwen4-swift-35b-a3b`. O limite de contexto é 32.768 e a
   saída configurada é 6.144 tokens.
3. Em `~/.qwen/settings.json`, o provedor OpenAI local usa o mesmo modelo
   e `generationConfig.contextWindowSize=32768`. A saída configurada é
   6.144 tokens. O Qwen Code 0.30.8 limitou a 4.000 o pedido curto no teste
   de captura HTTP. Os demais provedores foram preservados.
4. Os dois arquivos de configuração anteriores foram guardados ao lado dos
   originais com o sufixo `.before-swift-20261220-153447`. Os backups têm
   permissão 600. O OpenCode recebeu `opencode reload`.

## Parâmetros e limites

| Parâmetro | Valor |
| --- | --- |
| Contexto total | 32.768 tokens |
| KV | f16 em RAM, cache de blocos de 64 MiB |
| CPU | 4 threads, pinagem physical-all |
| CUDA | dispositivo 0, margem de 384 MiB, cache PLE de 256 MiB |
| Prefill | chunk 512, CPU para especialistas ausentes |
| Decodificação | MTP 2, ngram-cache, draft máximo 4 |
| Amostragem dos clientes | temperatura 0,6, top_p 0,95, esforço high |
| Requantização | q4_0+head, com alteração numérica em relação aos pesos originais |

O contexto inclui entrada e saída. A janela de 32.768 é o maior perfil
recomendado pelo launcher para esta máquina. O limite de treinamento anunciado
pelo modelo é maior e não foi qualificado neste hardware. Em contexto longo,
prefill e pressão de memória aumentam bastante. Para uma sessão mais rápida,
use o perfil de 16.384 tokens do launcher com KV q5 e ajuste os limites dos
dois clientes para corresponder ao servidor.

## Validação realizada

- OpenCode 2.4.4 respondeu `SWIFT_OK` e leu um arquivo de teste pela ferramenta
  `read`. Qwen Code 0.30.8 respondeu `SWIFT_OK` e leu o mesmo arquivo pela
  ferramenta `read_file`. Os arquivos de teste eram locais e descartáveis.
- A API anunciou `n_ctx=32768`. Um prompt de 29.998 tokens recuperou os três
  códigos inseridos em posições distintas. O prefill levou aproximadamente
  214 segundos, a 140 tokens/s. Um segundo ensaio com 32.493 tokens também
  recuperou os três códigos e levou 444 segundos, a aproximadamente 74 tokens/s.
  Ambos usaram saída de até 128 tokens. Esses resultados não garantem
  recuperação de todo conteúdo em toda tarefa.
- Em seis amostras de 128 tokens por rodada, o perfil coding obteve medianas
  de 24,50 e 33,68 tokens/s. A rodada sem MTP obteve 34,04 tokens/s. A
  diferença entre as rodadas de coding foi grande e não permite atribuir
  ganho ao MTP. O perfil coding foi mantido por ter passado também no teste
  de contexto longo. Não foi estabelecido um máximo global de velocidade.
- As amostras estão em [swift-client-benchmark.json](swift-client-benchmark.json).
  A captura HTTP isolada do Qwen confirmou modelo, temperatura, top_p e
  os campos de raciocínio enviados.
- O Qwen Code informou falha de inicialização do MCP opcional SonarQube e
  avisos de extensões existentes. A leitura de arquivos e a resposta do
  modelo funcionaram. Para uma sessão sem extensões e MCPs, use
  `qwen --safe-mode`, lembrando que isso também desativa personalizações.
  A leitura de arquivo também passou nesse modo.

## Uso e diagnóstico

```bash
systemctl --user status rustingstrata-swift.service
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
opencode
qwen
```

Após alterar os arquivos, use `opencode reload` e abra uma nova sessão do
Qwen Code. Para consultar logs ou reiniciar o serviço quando estiver ocioso

```bash
journalctl --user -u rustingstrata-swift.service -n 50
systemctl --user restart rustingstrata-swift.service
```

Para repetir os ensaios, execute um por vez com a GPU livre. O ensaio de
contexto pode levar vários minutos.

```bash
python3 tools/qualify_swift_decode.py coding
python3 tools/qualify_swift_context.py --target 30000
```

Para restaurar um cliente, copie seu backup sobre o arquivo correspondente
e recarregue a configuração. Para desabilitar o serviço,
`systemctl --user disable --now rustingstrata-swift.service` encerra a API
local após a drenagem das requisições.
