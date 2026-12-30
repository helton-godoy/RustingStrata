# Harness Autônomo para Contexto Curto (Qwen4 35B A3B + GTX 1650)

Este documento descreve a arquitetura de execução autônoma do `rustingstrata agent` (implementada em [`src/agent/`](../src/agent/mod.rs)) e as garantias equivalentes da interface Web para operar de ponta a ponta em **janelas de contexto curtas** (padrão `16.384` tokens, `--max-tokens 4608`) sobre hardware limitado (`GTX 1650 4 GiB VRAM`, `32 GiB RAM`, `NVMe 256 GiB`).

O objetivo central é permitir que modelos locais como o **Qwen4-35B-A3B** (e perfis `--swift` / `--qwen`) concluam projetos multiarquivo e ciclos longos de desenvolvimento **como se a limitação de contexto não existisse**, preservando contratos entre arquivos, rastreabilidade e capacidade de reversão contra regressões.

---

## 1. Arquitetura do Loop Autônomo

Cada tarefa executa um ciclo estruturado com travas verificáveis em código:

```text
Explore (repo_map / search_files / read_file)
   │
   ▼
Plan (plan_update DAG: phase, depends_on, acceptance, evidence IDs)
   │
   ▼
Act (write_file / edit_file multi-hunk / worktree_manage / web_search / web_fetch)
   │         └─ extrai file_contracts automaticamente para sobreviver à compactação
   ▼
Verify (run_cmd / web_service + http_request / sys_info)
   │         ├─ >= 2 falhas seguidas -> [RECOVERY HINT] sugere git_rollback + plan_reflect
   │         └─ etapa marcada `done` + --allow-git-write -> auto-checkpoint Git local
   ▼
Review (review_work)
   │         ├─ verifica conflitos (<<<<<<< / >>>>>>>), segredos e contratos HTML/JS DOM
   │         └─ bloqueia `finish` até que a revisão passe APÓS a última edição
   ▼
Finish (finish -> resumo final + .opencode/CONTINUITY.md atualizado)
```

---

## 2. Mitigação de Contexto Curto (Anti-Deriva & Reúso de KV)

| Mecanismo | Módulo | O que garante na janela de 16K |
|---|---|---|
| **Prefixo KV *append-only*** | [`src/agent/compact.rs`](../src/agent/compact.rs) | Turnos já emitidos (incluindo `reasoning_content` + `preserve_thinking: true`) permanecem idênticos em bytes; estado dinâmico só entra em resultados novos (`<runtime_state>`), preservando ~85–99% de reúso KV em continuações. |
| **Compactação em 4 estágios + auto-handoff** | [`src/agent/compact.rs`](../src/agent/compact.rs), [`src/agent/mod.rs`](../src/agent/mod.rs) | Poda incremental de saídas antigas, resumo estruturado e até `--max-handoffs 12` handoffs limpos por sessão (`--ctx 16384`). |
| **Contratos automáticos (`file_contracts`)** | [`src/agent/memory.rs`](../src/agent/memory.rs) | Toda escrita/edição via `write_file` ou `edit_file` extrai assinaturas compactas (IDs/scripts de HTML, seletores DOM/funções JS/TS, símbolos `pub fn`/`struct` Rust, `def`/`class` Python) e as mantém no bloco compacto de memória mesmo após compressão de turnos antigos. |
| **Memória em 3 camadas (BM25 + stale check)** | [`src/agent/memory.rs`](../src/agent/memory.rs) | `WorkingMemory` (estado ativo + último checkpoint Git), `EpisodicMemory` (decisões e falhas) e `ProjectMemory` (fatos com fingerprint FNV-1a que sinaliza `[stale: file changed]` se o arquivo mudar). |
| **Continuidade cross-sessão** | [`src/agent/memory.rs`](../src/agent/memory.rs), [`tests/test_opencode_continuity.py`](../tests/test_opencode_continuity.py) | Atualiza atomicamente `.opencode/CONTINUITY.md` em `plan_update`, `perform_handoff` e `finish`, e mantém continuidade no cliente OpenCode via `POST /v1/chat/completions`. |

---

## 3. Ferramentas Embutidas e Reversão Segura

- **Planejamento e reflexão:** `plan_update` (DAG acíclico com dependências e IDs reais em `evidence`), `plan_reflect` (crítica estruturada e adaptação de estratégia).
- **Edição e código:** `list_dir`, `read_file` (até 300 linhas por chamada), `search_files`, `repo_map`, `edit_file` (multi-hunk atômico), `write_file`, `delete_or_move`, `worktree_manage` (isolamento por worktree Git).
- **Pesquisa local e na internet:** `search_files`/`repo_map` localmente; `web_search` e `web_fetch` com proteção SSRF (bloqueia loopback, redes privadas RFC1918 e metadados cloud) quando `--allow-web` estiver habilitado.
- **Execução e verificação web:** `run_cmd` (sandbox `bwrap` quando disponível ou grupo local), `web_service` (`start`/`status`/`logs`/`stop`), `http_request`, `sys_info` (RAM/VRAM/disco/portas).
- **Qualidade e reversão (`review_work` & `git_rollback`):**
  - `review_work`: valida automaticamente arquivos modificados contra marcadores de conflito Git, vazamento de credenciais (`AKIA...`, `ghp_...`, `hf_...`, `sk-...`, chaves PEM privadas) e desalinhamento de IDs DOM entre HTML e JS/TS antes de liberar `finish`.
  - `--auto-checkpoint` (padrão `true`): sempre que `--allow-git-write` estiver ativo e uma etapa nova do plano for concluída (`done`), cria um commit local (`chore(agent): checkpoint rev ...`) e salva o SHA curto em `WorkingMemory::last_checkpoint_sha`.
  - Os checkpoints excluem caches Python, arquivos de credenciais e diretórios locais do preparo automático. Commits com esses caminhos já preparados são recusados. A revisão de conteúdo continua necessária para detectar segredos em outros arquivos.
  - `git_rollback`: permite listar checkpoints (`list_checkpoints`), restaurar um arquivo pontualmente (`restore_file`) ou reverter um commit sem reescrever histórico (`revert_commit`, nunca faz push). Após 2 falhas consecutivas em `run_cmd`/`web_service`/`http_request`, o harness injeta `[RECOVERY HINT]` sugerindo inspeção de diff e `git_rollback`.

---

## 4. Comandos de Uso e WebUI

### 4.1 Modo Agente CLI (recomendado para desenvolvimento autônomo)

```sh
# Sessão autônoma completa em worktree isolado, checkpoints Git e revisão obrigatória:
bench/gtx1650/scripts/run-qwen4-optimized.sh agent \
  --root /caminho/do/projeto \
  --session feature-xyz \
  --worktree feat-xyz \
  --allow-write --allow-run --allow-web --allow-git-write
```

Flags principais do subcomando `rustingstrata agent`:
- `--ctx 16384` (padrão), `--max-tokens 4608` (padrão), `--max-handoffs 12` (padrão)
- `--require-review[=true|false]` (padrão `true`): exige `review_work` após a última edição antes de aceitar `finish`
- `--auto-checkpoint[=true|false]` (padrão `true`): cria commit local automático quando etapas do plano atingem `done` (exige `--allow-git-write`)
- `--resume`: retoma sessão interrompida sem reexecutar efeito colateral incerto (`pending_external -> uncertain_ops`)

### 4.2 Interface Web (`serve`) e Continuidade

Por padrão, o servidor WebUI em [`src/web/index.html`](../src/web/index.html) aplica:
- Orçamento estendido compatível com Qwen4 (`max_tokens = 12288`, `min_output_tokens = 3072`, `thinking_budget = 2048`)
- `auto_continue = true`, até **12 continuações automáticas** (`max_auto_continues = 12`) e limpeza automática de cache/prefixo quando o modelo atinge o teto de saída (`finish_reason = "length"`), entregando respostas longas completas sem exigir "continue" manual do usuário.

### Desenvolvimento Web sem Docker

1. Inicie o servidor com o comando habitual `run-qwen4-optimized.sh serve --agent-serve`. Abra ou crie um projeto e vincule a pasta do projeto. Envie uma solicitação comum, por exemplo “O jogo não inicia, verifique o problema e corrija”. A fila ativa as ferramentas de desenvolvimento para pedidos reconhecidos e a interface informa que a tarefa entrou na fila do servidor.
2. A fila fornece `repo_map`, `search_files`, `read_file`, `write_file`, `edit_file`, planejamento, memória e revisão sem Docker e sem MCP. A conta do servidor precisa ler e gravar na pasta vinculada. Para conferir o que foi executado, veja o progresso da tarefa e as evidências da revisão.
3. Para conceder `run_cmd`, habilite **Allow isolated test commands for new tasks** na seção **Development tasks** antes do envio. No Linux, o mínimo é Bubblewrap recente em `/usr/bin/bwrap`, Bash em `/bin/bash` e namespaces de usuário, rede e processos permitidos para a conta do servidor. O diagnóstico nessa seção usa o mesmo isolamento do executor. Reinicie o servidor após instalar dependências ou mudar a política de namespaces para atualizar o diagnóstico. Se o executor estiver indisponível, desative a opção para continuar com inspeção, edição e revisão.
4. Disponibilize os runtimes que o projeto usa em `/usr/bin` ou `/usr/local/bin` e as dependências do projeto na pasta vinculada. Por exemplo, para `node --check`, tenha Node.js instalado em um desses diretórios. O executor tem rede desativada, projeto em modo somente leitura e um `/tmp` temporário de 256 MiB. Direcione artefatos e caches ao `/tmp`. Testes que exigem gravar ao lado dos fontes podem copiar os arquivos necessários para lá no mesmo comando. Toolchains instalados apenas na pasta pessoal e dependências que exigem download ficam fora desse ambiente.

O sandbox Docker em **Settings → Tools** é uma opção para conversas fora da fila de desenvolvimento. Na CLI nativa, `--allow-run --exec-mode project-checks` usa o mesmo executor offline. A pesquisa pública na CLI requer `--allow-web`. Serviços HTTP do host e commits ou reversões Git exigem permissões próprias no fluxo da CLI. O OpenCode gerencia suas ferramentas localmente e usa o RustingStrata como servidor de inferência.

### Verificação de desenvolvimento

`check_project` usa o runner do projeto e devolve o comando, o estado, a contagem de testes e trechos dos erros. Os adaptadores detectam Cargo, Node, Python, Go e CMake. A disponibilidade de compilação, lint e formatação varia com o projeto. Por exemplo, lint Python requer Ruff, e formatação Node exige o script `format:check`. Um HTML avulso precisa de uma suíte de testes própria.

Ao receber `finish` depois de uma alteração, o harness exige testes com contagem positiva se houver permissão para executar comandos. Um código de saída zero com zero testes, um resultado sem contagem, um runtime ausente ou uma falha de verificação impedem a conclusão. Com a revisão habilitada, o mesmo gatilho verifica todos os arquivos modificados. Uma execução anterior da suíte padrão pode ser reaproveitada dentro da sessão se não houve novas edições ou comandos capazes de modificar a pasta. Na retomada, a evidência é renovada.

`plan_update` aplica mudanças por ID. Em etapas existentes, basta enviar os campos alterados, como estado e IDs de evidência. As demais etapas e dependências são preservadas. Use `replace: true` para substituir deliberadamente o plano inteiro.

Para escolher subprojetos ou tornar lint, formatação e build obrigatórios, mantenha um arquivo `.strata-checks.json` na raiz. Use nomes de ações e adaptadores, sem scripts shell no arquivo. Inclua pelo menos uma ação `test`. Sem esse arquivo, o gatilho roda os testes do ecossistema principal detectado na raiz.

```json
[
  {"cwd": ".", "ecosystem": "python", "actions": ["lint", "format", "test"]}
]
```

---

## 5. Auditoria de Repositório e CI

Antes de publicar commits no GitHub, execute a auditoria estática sem dependências externas:

```sh
python3 tools/repo_audit.py --verbose
```

O script verifica todos os arquivos rastreados e não-ignorados no Git contra:
- credenciais e chaves privadas (`PEM`, `AKIA...`, `ghp_...`, `github_pat_...`, `hf_...`, `sk-...`)
- caminhos pessoais de máquina (`/home/<user>`, `/media/<user>`, `/Users/<user>`) fora de logs upstream permitidos
- conflitos com `.gitignore`, extensões pesadas/sensíveis (`.gguf`, `.safetensors`, `.bin`, `.pem`, `.key`, `.env*`) e arquivos acima de `10 MiB`.

O mesmo check roda automaticamente em Pull Requests e pushes no workflow [`.github/workflows/ci.yml`](../.github/workflows/ci.yml).

## Acompanhamento de tarefas na web

Uma solicitação de desenvolvimento enviada pelo chat de um projeto aparece
no cartão de progresso. O cartão separa a atividade atual da última
sincronização bem-sucedida (**Last sync**) e mostra a revisão do plano
(**Plan revision**). Use **Details** para abrir o painel **Agent** e
acompanhar o plano, as dependências, os resultados e a linha do tempo. A
lista de tarefas do projeto também oferece **View activity**, inclusive
para tarefas iniciadas pela API ou CLI. Em uma janela ampla, **Split with
files** mantém **Agent** e **Files** visíveis lado a lado.

O painel filtra a linha do tempo por atividade, arquivo, ferramenta e
somente falhas. Ao selecionar uma etapa, ou quando uma etapa está
bloqueada ou falhou, o painel mostra seus critérios de aceitação, número
de tentativas e reflexão/causa registrada; se houver etapas independentes
prontas, ele também indica quais podem seguir. Largura do painel direito,
divisão com arquivos, etapa selecionada e rolagem ficam guardadas por
projeto, enquanto a largura da lista de conversas continua global.

O servidor mantém a execução quando a aba fecha. Ao voltar, o navegador
reconsulta a tarefa e busca os eventos posteriores ao último cursor
conhecido. Uma perda de conexão indica que a interface está mostrando o
último estado conhecido. Os botões de controle enviam pedidos à fila,
e o cartão acompanha o estado que ela reporta.

Se a inferência retornar 429, 502, 503, 504 ou falhar no transporte, a fila
tenta retomar o checkpoint após esperas de 2, 4, 8, 16, 30 e 30 segundos.
A espera pode ser interrompida por pausa ou cancelamento. Após esgotar as
tentativas, a tarefa fica bloqueada e pode ser retomada pelo controle da fila.
O checkpoint mantém a proteção contra repetição de operações externas incertas.
Na CLI, use `--resume` para retomar após uma falha de inferência. O reinício do
processo do servidor exige a recuperação da fila persistida na nova instância.

### Histórico e retenção

O histórico recente guarda até **512 eventos por tarefa**. Antes de
remover o evento mais antigo, o servidor o grava em segmentos privados.
Use **Load older activity** para recuperar páginas anteriores e **Return
to latest** para voltar ao acompanhamento recente. O arquivo tem cota
de 256 MiB por projeto e retenção de 30 dias. A remoção ocorre pelos
segmentos mais antigos. Eventos vencidos deixam de aparecer na consulta.
A interface mantém até 4.096 eventos antigos carregados por vez.
Os checkpoints permanecem em armazenamento próprio.

Os novos eventos de verificação, revisão, comando e alteração de arquivo
podem incluir **Stored evidence**. O painel consulta esse anexo somente
quando a seção é aberta. Os anexos incluem resultados de verificações,
saídas filtradas ou o trecho alterado de arquivos de texto pequenos.
O trecho mostra linhas removidas e adicionadas e pode ser truncado.
Os anexos têm limite de 64 KiB por registro, expiração em 30 dias e
cota própria de 256 MiB por projeto. A remoção começa pelos mais antigos.
Use **Pin evidence** para preservar um anexo da expiração e da remoção
automática. **Pinned evidence** permite recuperá-lo mesmo após a rotação
do histórico. Anexos fixados também contam para a cota. Se ocuparem toda
a cota, novos anexos podem deixar de ser armazenados.

Alterações também podem incluir um caminho relativo validado para abrir
a prévia quando o arquivo ainda está disponível. A filtragem de texto
omite padrões conhecidos de credenciais e linhas suspeitas. Ela é
heurística. Restrinja o acesso ao diretório de estado e revise anexos
antes de compartilhá-los. Falhas de gravação podem gerar lacunas no
arquivo histórico, registradas no terminal do servidor.

Defina `STRATA_AGENT_ACTIVITY=0` ao iniciar um servidor de teste para medir
a execução sem gravação de atividade. Essa opção mantém a fila, os
checkpoints e as verificações de qualidade ativos.
