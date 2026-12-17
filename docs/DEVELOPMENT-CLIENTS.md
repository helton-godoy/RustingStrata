# RustingStrata com agentes de programação locais

Os clientes compartilham o servidor correspondente ao modelo selecionado. Para usar o Qwen3.6 na
GTX 1650, inicie `rustingstrata-qwen3.6.service` e execute o agente a partir da pasta do projeto.

```bash
systemctl --user start rustingstrata-qwen3.6.service
curl -fsS http://127.0.0.1:8080/v1/models
cd /home/helton/git/RustingStrata
```

Endpoint `http://127.0.0.1:8080/v1`, protocolo OpenAI Chat Completions, modelo
`Qwen3.6-35B-A3B-UD-Q4_K_XL`. O perfil atende uma sessão por vez e expõe aos clientes uma janela de
49.152 tokens e até 8.192 tokens de saída. A faixa de trabalho de cerca de 39 mil tokens veio de
medições com o GGUF anterior. O token literal `local-rustingstrata` é um preenchimento para
clientes que exigem chave quando o servidor local opera sem autenticação. Para um servidor autenticado,
configure a chave real no mecanismo de credenciais de cada cliente e mantenha-a fora do Git.

## Serviços por modelo

| Modelo | Unidade de usuário | Porta | Perfil |
| --- | --- | --- | --- |
| Qwen3.6 35B A3B | `rustingstrata-qwen3.6.service` | 8080 | GTX 1650 via CUDA, contexto 65.536, KV Q4, MTP 1 |
| Qwen3-Coder 30B A3B | `rustingstrata-qwen3-coder.service` | 8081 | GTX 1650 via CUDA, contexto 24.576, KV Q8, MTP desligado |
| Qwen3.5 2B | `rustingstrata-qwen3.5-2b.service` | 8082 | GTX 1650 via CUDA, contexto 262.144, KV Q8 |
| Qwen3.5 4B | `rustingstrata-qwen3.5-4b.service` | 8083 | GTX 1650 via CUDA, contexto 49.152, KV Q4 |
| Inkling-2-Mini | `llamacpp-inkling-2-mini.service` | 8000 | CPU, 4 threads, uma sessão, contexto 65.536, KV Q8_0 |

Use `systemctl --user start <unidade>` para iniciar, `systemctl --user stop <unidade>`
para parar e `journalctl --user -u <unidade> -f` para acompanhar o carregamento.
Consulte `/health` na porta correspondente para confirmar que o modelo está pronto.
As unidades têm início manual. Encerre as requisições antes da troca entre perfis CUDA,
pois o systemd para automaticamente o outro perfil. O Inkling pode iniciar separadamente,
com possível disputa por RAM e CPU quando usado junto com um Qwen.

## Clientes desta máquina

| Cliente | Configuração global | Comando inicial no projeto |
| --- | --- | --- |
| OpenCode 2.4 | `~/.config/opencode/opencode.json` | `opencode run --agent rustingstrata --model rustingstrata/Qwen3.6-35B-A3B-UD-Q4_K_XL "Leia Cargo.toml e resuma o projeto"` |
| Grok Build | `~/.grok/config.toml` | `grok --model rustingstrata-local` |
| Crush | `~/.config/crush/crush.json` | `crush run --model rustingstrata/Qwen3.6-35B-A3B-UD-Q4_K_XL --small-model rustingstrata/Qwen3.6-35B-A3B-UD-Q4_K_XL "Leia Cargo.toml e resuma o projeto"` |
| Kilo Desktop ou CLI | `~/.config/kilo/kilo.json` | `kilo --agent rustingstrata --model rustingstrata/Qwen3.6-35B-A3B-UD-Q4_K_XL` |
| Pi | `~/.pi/agent/models.json` e `settings.json` | `pi --offline` |

O OpenCode 2 usa `providers`, `package` e `settings.baseURL`. O Kilo instalado usa o formato
`provider`, `npm` e `options.baseURL`, mesmo compartilhando origens com o OpenCode. No Kilo Desktop,
o provedor deve aparecer como **RustingStrata local**. Também é possível usar **Settings → Providers → Custom provider**
com o formato **OpenAI Compatible**. Os comandos `opencode` e `kilo` desta instalação apontam para os binários
que acompanham os respectivos aplicativos desktop. Grok Build usa `[model.rustingstrata-local]` e
`api_backend = "chat_completions"`. O Crush v0.104 usa o provedor `type: "completions"`.
Versões que usam `crushrc` podem declarar o mesmo provedor com `provider add rustingstrata --type completions`
e fixar os limites com `model add`.

## Qwen3-Coder 30B no RustingStrata

O GGUF `/media/helton/arquivos/model/Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf`
é servido em `http://127.0.0.1:8081/v1`. O serviço de usuário é
`rustingstrata-qwen3-coder.service` e depende de o volume do modelo estar montado.
Ele alterna com `rustingstrata-qwen3.6.service` por conflito de recursos. Inicie a
troca após concluir as requisições em curso, pois a GTX 1650 tem 4 GiB e apenas
um dos dois serviços RustingStrata permanece ativo.

```bash
test -r /media/helton/arquivos/model/Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf &&
  systemctl --user start rustingstrata-qwen3-coder.service
curl --retry 30 --retry-delay 2 --retry-connrefused -fsS http://127.0.0.1:8081/health
```

Aguarde a resposta de prontidão em `/health` antes de abrir o cliente. O perfil
usa CUDA, uma sessão, 24.576 tokens de contexto, KV em Q8, margem de VRAM
de 640 MiB e MTP desativado. O OpenCode solicita até 4.096 tokens de saída.
O teto do servidor continua em 8.192 para os demais clientes. A
primeira inicialização lê aproximadamente 16,1 GiB de pesos do disco. A interface web do
Coder fica em `http://127.0.0.1:8081/`.

O OpenCode e os padrões do servidor usam temperatura 0,25, top-p 0,85,
penalidade de presença 0,6 e penalidade de frequência 0,1. No OpenCode,
`build` e `rustingstrata-coder` têm 12 passos por turno, e `plan` tem seis.
O último passo pede um resumo em texto. As penalidades atuam durante a
geração da resposta. O limite de passos contém repetições entre chamadas.

O serviço usa um binário próprio com o template de chat do Qwen3-Coder.
O teste pelo Pi confirmou uma leitura de arquivo com streaming, aproveitamento
do resultado da ferramenta e resposta final em pt-BR.
Se precisar reconstruí-lo, execute na raiz deste repositório:

```bash
cargo build --locked --release --target-dir target/coder
```

O bloco de prefill ficou em 2.048 tokens. Em seis respostas curtas de código
por rodada, as medianas de geração foram 20,40 e 23,57 tokens/s nos controles
com 2.048 e 21,59 tokens/s com 1.024. A rodada com 1.024 ficou entre os
controles, então o teste não confirmou ganho. Essas medições usaram o GGUF IQ4_NL anterior
e excluem o carregamento e o prefill.

```bash
coder='rustingstrata-coder/Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL'

OPENCODE_CONFIG_CONTENT='{"agents":{"title":{"model":{"providerID":"rustingstrata-coder","model":"Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL"}}}}' \
  opencode run --standalone --agent rustingstrata-coder --model "$coder" "Leia Cargo.toml e resuma o projeto"
KILO_CONFIG_CONTENT="{\"small_model\":\"$coder\"}" kilo --agent rustingstrata-coder --model "$coder"
crush run --model "$coder" --small-model "$coder" "Leia Cargo.toml e resuma o projeto"
pi --offline --model "$coder"
grok --model qwen3-coder-local --disable-web-search --no-memory --no-subagents
```

Os comandos do OpenCode e do Kilo usam o Coder também nas funções auxiliares
da sessão. Nas versões desktop, selecione o Coder também no modelo auxiliar
se o aplicativo usar o Qwen3.6 para essa função. As instruções de pt-BR são as
mesmas do perfil padrão.

Para voltar ao Qwen3.6:

```bash
systemctl --user stop rustingstrata-qwen3-coder.service
systemctl --user start rustingstrata-qwen3.6.service
```

## Qwen3-Coder 64k com KV na RAM

O serviço experimental `rustingstrata-qwen3-coder-kv-ram.service` usa o
RustingStrata 1.4.3 compilado em `/home/helton/git/RustingStrata-v1.4.3`.
Ele oferece 65.536 tokens de contexto total, KV Q4 e `STRATA_KV_HOST=all`.
O OpenCode já tem o agente `rustingstrata-coder-64k` cadastrado em
`http://127.0.0.1:8084/v1`, com 65.536 tokens de contexto total e até
4.096 tokens de saída. O ID retornado por `/v1/models` termina em
`UD-Q4_K_XL`. O OpenCode espera até 20 minutos pelos cabeçalhos e
entre partes da resposta neste perfil, para acomodar o prefill de
históricos grandes. Para abrir uma sessão com esse perfil:

```bash
systemctl --user start rustingstrata-qwen3-coder-kv-ram.service
curl --retry 150 --retry-delay 2 --retry-connrefused -fsS http://127.0.0.1:8084/health
curl -fsS http://127.0.0.1:8084/v1/models

coder_id='Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL'
OPENCODE_CONFIG_CONTENT="{\"agents\":{\"title\":{\"model\":{\"providerID\":\"rustingstrata-coder-64k\",\"model\":\"$coder_id\"}}}}" \
  opencode run --standalone --agent rustingstrata-coder-64k \
  --model "rustingstrata-coder-64k/$coder_id" "Leia Cargo.toml e informe o nome do pacote."
```

O serviço tem início manual. Conclua as requisições antes de trocar de
perfil CUDA, pois o systemd para o outro serviço RustingStrata ativo.
Os perfis padrão continuam na versão anterior. A GPU permanece em uso
para os pesos residentes e para o prefill com buffers na VRAM. A CPU
calcula a atenção de geração sobre o KV em RAM. A janela cheia precisa
de validação de desempenho e recuperação antes de uso como padrão.
No primeiro carregamento sem o cache CUDA compilado, o NVRTC pode levar
alguns minutos.

## Qwen3.5 2B e 4B no RustingStrata

O 2B usa toda a janela declarada pelo GGUF, com KV Q8 e bloco de prefill
de 1.024 tokens. Os clientes reservam até 4.096 tokens de saída. Use o
agente `qwen3.5-2b` para tarefas pequenas e consultas focadas.

O 4B usa KV Q4, bloco de prefill de 256 tokens e até 8.192 tokens de saída.
O perfil de 65.536 tokens ficou abaixo da margem de 256 MiB de VRAM na GTX
1650. O de 49.152 carregou com a margem configurada. Use o agente
`qwen3.5-4b` para alterações mais elaboradas.

Os serviços usam uma sessão, temperatura 0,2, top-p 0,9 e raciocínio e
MTP desligados. Para tarefas longas, mantenha a mesma sessão para reaproveitar
o prefixo em cache e registre objetivo, arquivos, testes e próximo passo
antes da compactação. Os limites incluem a saída.

Na GTX 1650, a mediana de seis gerações curtas foi de 91,3 tokens/s no 2B
e 43,4 tokens/s no 4B. A recuperação de um código inserido no prompt passou
com 9.789 tokens no 2B e 4.914 no 4B. A prontidão dos serviços confirma a
alocação das janelas configuradas. A recuperação no limite de cada janela
ainda precisa ser testada.

Selecione o tamanho desejado e inicie o serviço antes de abrir o cliente:

```bash
size=2  # ou 4
port=$((8081 + size / 2))
agent="qwen3.5-${size}b"
model="rustingstrata-$agent/Qwen3.5-${size}B-UD-Q4_K_XL"
systemctl --user start "rustingstrata-$agent.service"
curl --retry 30 --retry-delay 1 --retry-connrefused -fsS "http://127.0.0.1:$port/health"

OPENCODE_CONFIG_CONTENT="{\"agents\":{\"title\":{\"model\":{\"providerID\":\"rustingstrata-$agent\",\"model\":\"Qwen3.5-${size}B-UD-Q4_K_XL\"}}}}" \
  opencode run --standalone --agent "$agent" --model "$model" "Resuma a estrutura do projeto"
KILO_CONFIG_CONTENT="{\"small_model\":\"$model\"}" kilo --agent "$agent" --model "$model"
crush run --model "$model" --small-model "$model" "Resuma a estrutura do projeto"
pi --offline --model "$model"
grok --model "qwen35-${size}b-local" --disable-web-search --no-memory --no-subagents
```

Inicie um perfil CUDA por vez e conclua as requisições antes da troca.

## Inkling-2-Mini no llama.cpp

O Inkling-2-Mini Q4_K_M usa o servidor llama.cpp em `http://127.0.0.1:8000/v1`.
Nos clientes, ele é uma opção separada do Qwen servido pelo RustingStrata na porta 8080.
Os limites configurados para o Inkling são 49.152 tokens de contexto e 4.096 de saída.
O servidor local está executando em CPU e anuncia 65.536 tokens de contexto. As
instruções globais de idioma abaixo também valem para esse modelo.

Selecione **Inkling-2-Mini Q4_K_M · llama.cpp** no seletor do cliente. Para usar pelo
terminal, obtenha o identificador atual da API, pois o servidor anuncia o caminho do GGUF.

```bash
inkling_id="$(curl -fsS http://127.0.0.1:8000/v1/models | python3 -c 'import json, sys; print(json.load(sys.stdin)["data"][0]["id"])')"
inkling_model="llamacpp/$inkling_id"

opencode run --model "$inkling_model" "Leia Cargo.toml e resuma o projeto"
kilo --model "$inkling_model"
crush run --model "$inkling_model" --small-model "$inkling_model" "Leia Cargo.toml e resuma o projeto"
pi --offline --provider llamacpp --model Inkling-2-Mini-Q4_K_M
grok --model inkling-local --disable-web-search --no-memory --no-subagents
```

Para iniciar, acompanhar e parar o Inkling pelo systemd:

```bash
systemctl --user start llamacpp-inkling-2-mini.service
curl --retry 60 --retry-delay 2 --retry-connrefused -fsS http://127.0.0.1:8000/health
systemctl --user stop llamacpp-inkling-2-mini.service
```

O valor `local-llamacpp` é um preenchimento para os adaptadores que exigem chave.
Se mudar o caminho do GGUF ou passar `--alias`, atualize o ID nos clientes de acordo
com `/v1/models`. Evite inferência simultânea nos dois servidores ao avaliar latência,
pois eles compartilham CPU e RAM. O Grok Build pode usar serviços auxiliares próprios.

## Idioma dos agentes

Nesta máquina, a regra de idioma também está no arquivo local `AGENTS.md` da raiz, ignorado
pelo Git. Para reproduzir a configuração em outra máquina, acrescente o bloco abaixo aos
arquivos globais dos clientes que você usa.

> Use sempre português do Brasil (pt-BR) em respostas, perguntas, planos, atualizações,
> instruções e documentação que você escrever, inclusive quando o pedido estiver em outro
> idioma. Aplique a mesma regra a comentários explicativos, descrições de commits, issues e
> pull requests, e textos de interface que você criar.
>
> Mantenha código, identificadores, nomes de APIs, comandos e formatos técnicos conforme
> exigido pelo projeto. Preserve o texto original em citações, logs, mensagens de erro e
> saídas de ferramentas reproduzidos literalmente. Explique esses trechos em pt-BR.

| Cliente | Arquivo de instruções globais |
| --- | --- |
| OpenCode | `~/.config/opencode/AGENTS.md` |
| Grok Build | `~/.grok/AGENTS.md` |
| Crush | `~/.config/crush/CRUSH.md` |
| Kilo | `~/.config/kilo/AGENTS.md` |
| Pi | `~/.pi/agent/AGENTS.md` |

Se já houver instruções globais, incorpore a seção de idioma ao conteúdo existente. A regra
também está no template compacto do Crush, para uso quando o prompt padrão for substituído.
Abra uma nova sessão para aplicar as instruções. A configuração vale para os modelos escolhidos
no cliente. O idioma dos menus e das mensagens emitidas pelo próprio CLI depende do aplicativo.

## Rotina de desenvolvimento

- Abra o agente na raiz do repositório. Use um `AGENTS.md` curto, quando o cliente o reconhecer,
  para comandos de build e teste e convenções do projeto. Mantenha configurações compartilháveis
  separadas dos arquivos locais e das credenciais.
- Para RustingStrata, tenha Git, Cargo/Rust e o binário do servidor disponíveis. Use
  `cargo check --locked` durante as edições e testes dirigidos como
  `cargo test --locked --lib` para mudanças na biblioteca. Revise `git diff` antes de publicar.
- Mantenha o mesmo cliente e a mesma sessão em cada tarefa. Trocar de agente ou carregar muitas
  ferramentas externas altera o prefixo do prompt e pode obrigar o servidor a processá-lo de novo.
- Prefira ferramentas nativas do cliente para ler e editar o projeto. O MCP configurado na
  interface web é separado e só precisa ser registrado no CLI se você quiser o mesmo escopo restrito.
- Para outros clientes, escolha um adaptador de Chat Completions e configure a URL, o ID e os mesmos
  limites. Um cliente em contêiner, WSL ou máquina remota pode ter outro loopback. Em uma máquina
  remota, encaminhe a porta via SSH e use a URL local do túnel.
- Se houver `404`, confira se o adaptador usa `/v1/chat/completions`. O RustingStrata também tem
  `/v1/messages`. O servidor não expõe `/v1/responses`. Se o agente parecer parado, veja o tempo de
  prefill e os tokens em cache no log antes de mudar o limite de saída.

```bash
journalctl --user -u rustingstrata-qwen3.6.service -f
```

Para SDKs e clientes que leem as variáveis de ambiente do OpenAI SDK, passe-as apenas ao comando local.

```bash
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=local-rustingstrata cliente
```

Essas variáveis são do cliente. As opções de CUDA, AVX-512, KV e MTP estão no
serviço do RustingStrata. O endpoint local garante o destino da inferência configurada.
Contagem de tokens, catálogos, conectores, extensões e telemetria podem usar serviços próprios do cliente.
Para um fluxo sem rede externa, o Pi permite iniciar com `--offline` e desativar extensões, skills e MCP
com `--no-extensions --no-skills --no-mcp`.

Referências de configuração:
[OpenCode 2](https://opencode.ai/docs/providers/),
[Grok Build](https://github.com/xai-org/grok-build/blob/main/crates/codegen/xai-grok-pager/docs/user-guide/11-custom-models.md),
[Crush](https://github.com/charmbracelet/crush#custom-providers)
e [Kilo CLI](https://kilo.ai/docs/code-with-ai/platforms/cli).

## Perfil compacto para OpenCode e Kilo

Selecione o agente `rustingstrata` para um prompt de sistema curto e um fluxo centrado em
busca, leitura, edição e testes. Ele mantém o modelo local fixado e desabilita pesquisa web
e delegação a outros agentes. Os demais perfis continuam disponíveis nos seletores.

```bash
opencode run --agent rustingstrata --model rustingstrata/Qwen3.6-35B-A3B-UD-Q4_K_XL "Leia Cargo.toml e resuma o projeto"
kilo --agent rustingstrata --model rustingstrata/Qwen3.6-35B-A3B-UD-Q4_K_XL
```

Os perfis ficam em `~/.config/opencode/agents/rustingstrata.md` e
`~/.config/kilo/agents/rustingstrata.md`. Use `opencode reload` se o serviço
do OpenCode já estiver rodando. Abra uma sessão nova no Kilo para aplicar a configuração.

No terminal, o Crush também aceita um template curto de instruções. O arquivo local já está disponível.

```bash
crush --prompt "coder=$HOME/.config/rusting-strata-pi/crush-coder.md.tpl" run \
  --model rustingstrata/Qwen3.6-35B-A3B-UD-Q4_K_XL \
  --small-model rustingstrata/Qwen3.6-35B-A3B-UD-Q4_K_XL "Leia Cargo.toml e resuma o projeto"

GROK_XAI_API_BASE_URL=http://127.0.0.1:8080 grok \
  --model rustingstrata-local --disable-web-search --no-memory --no-subagents
```

A variável no comando do Grok é específica dessa sessão. Ela aponta a base xAI auxiliar para a
máquina local. O modelo continua usando a base `/v1` da sua entrada TOML. O RustingStrata não
implementa o endpoint xAI de tokenização auxiliar. Use a contagem do servidor como referência.
