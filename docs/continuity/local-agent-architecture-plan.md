# Plano de arquitetura para programação autônoma local

## Contexto para revisão

Este documento é um plano de implementação e qualificação. A referência local é
`feat/qwen4-max-perf-gtx1650` em `a120518c`, com árvore limpa na inspeção de
20/12/2026. Confira o estado atual antes de trabalhar. O perfil considerado usa
Swift Qwen 4 35B A3B IQ4_XS, contexto de 16.384 tokens, GTX 1650 de 4 GiB e
32 GiB de RAM. O nome identifica o artefato local. Verifique os hashes e a
procedência dos dois fragmentos GGUF antes de reproduzir medições.

O piloto documentado em [agent-observability-pilot.md](agent-observability-pilot.md)
qualificou cinco compactações, retomada do controlador e fechamento da aba em
uma cópia do Turbo Racer. O motor CUDA permaneceu ativo durante o reinício do
controlador. A queda do processo CUDA e a reinicialização da máquina ainda
precisam de ensaios próprios. Os testes direcionados passaram. Três testes de GPU
falharam também no checkpoint de segurança com a GPU ocupada. Consulte o relatório
antes de declarar a suíte completa aprovada. A comparação de decode tem amostras
limitadas e não estabelece ganho causal.

## 1. Arquitetura geral do ambiente

**Objetivo.** Sustentar tarefas longas com estado recuperável, ferramentas reais
e resultados verificáveis dentro do orçamento de contexto.

**Elementos e decisões.** O motor de inferência serve o modelo local. O agente
nativo controla ferramentas, plano e memória. A fila web persiste a tarefa e
executa um trabalhador independente da aba. A CLI usa o mesmo núcleo. O OpenCode
consome a API compatível e mantém seu próprio ciclo e suas permissões. Documente
as diferenças de continuidade entre os clientes. A fonte de verdade do plano
web é o estado persistido do agente. A interface projeta esse estado em um cartão
e em um painel expansível. Separe configuração do modelo, política do projeto e
estado de cada tarefa.

**Dependências críticas.** Disco persistente, API local e identidade estável do
projeto. O núcleo precisa receber chamadas de ferramentas válidas do modelo.
**Atenção.** O processo único simplifica a operação e compartilha o destino de
falha da inferência. Um supervisor externo ou trabalhador separado pode melhorar
o isolamento depois da qualificação do desenho atual.
**Validação.** Fechar a aba não interrompe a fila. Reiniciar o controlador recupera
a mesma tarefa. Reiniciar o motor exige reconexão e verificação explícita.

O contrato proposto contém identificador da tarefa, raiz canônica, geração,
revisão do plano, etapas e dependências, último checkpoint e operações pendentes.
Eventos recebem sequência por tarefa e referência a evidências. A gravação do
estado deve usar substituição atômica e validação de versão. Após queda, a fila
reconcilia arquivos e efeitos antes de retomar. Se o resultado de uma operação
externa for desconhecido, registre a incerteza e solicite revisão quando não houver
uma verificação segura. Um processo por controlador é a opção inicial de menor
custo. Separar trabalhador e inferência aumenta isolamento e exige supervisão.

## 2. Componentes essenciais e suas funções

**Objetivo.** Tornar cada ação rastreável e reduzir decisões frágeis do modelo.

**Elementos e decisões.**

- `src/agent/tools.rs` fornece leitura, busca, edição, execução e revisão com
  permissões. `repomap.rs` seleciona a estrutura relevante. `checks.rs` detecta
  ecossistemas e executa verificações reais com evidência de saída e contagem.
- `plan.rs` organiza dependências e critérios de aceitação. `memory.rs` guarda
  estado de trabalho, episódios e fatos recuperáveis por BM25 com indicação de
  desatualização. `compact.rs` reduz histórico e prepara a transferência de sessão.
- `src/agent_jobs.rs` mantém a fila e a projeção de eventos. `src/web/index.html`
  apresenta estado, histórico e arquivos. `src/sandbox.rs` limita execução.
- Versione um perfil de inferência validado e aplique preferências pessoais em
  camada separada. Migrações devem preservar valores e registrar conflitos.
- Hooks exigem verificação após a última edição e revisão antes de concluir.
  Testes sem casos executados não contam como aprovação. Registre comandos,
  resultados e arquivos alterados.

**Dependências críticas.** Ferramentas registradas no protocolo e capacidades
habilitadas para a tarefa. Dependências dos projetos devem estar disponíveis.
**Atenção.** A presença do código não prova acesso do modelo. O antigo caminho
`src/dev_tools` não existe nesta árvore; os adaptadores atuais estão em
`src/agent/checks.rs`. Docker é opcional. O modo restrito deve falhar com diagnóstico
se o isolamento exigido estiver indisponível.
**Validação.** Uma tarefa real demonstra leitura, edição, teste com falha e sucesso,
revisão e recuperação. Teste separadamente as permissões de cada cliente.

Mantenha o perfil vencedor identificado por versão do motor, hash dos pesos,
hardware, parâmetros e medição por faixa de contexto. A ordem proposta de
precedência é opção explícita da sessão, preferência do usuário, padrão do
projeto e perfil validado. Registre a origem do valor efetivo. Uma migração
preserva campos desconhecidos e preferências existentes, cria backup e aponta
conflitos. Atualizações de defaults afetam apenas campos sem valor explícito.
Valide esse contrato em todas as entradas, incluindo CLI e configuração usada
pelo OpenCode. O cliente OpenCode tem permissões próprias e precisa de ensaio
de continuidade específico.

## 3. Dependências e pré-requisitos

**Objetivo.** Reproduzir o ambiente sem comprometer o perfil vencedor.
**Elementos e decisões.** Registre versão do motor, driver CUDA, hash dos GGUF,
perfil de carregamento, contexto, parâmetros, memória e versões das toolchains.
Rust e Cargo são necessários para o motor. Node, Python, Go e CMake são necessários
conforme o projeto. Em Linux, verificar Bubblewrap e namespaces para isolamento.
Docker pode ser habilitado quando houver necessidade de imagem reproduzível.
OpenCode precisa de endpoint compatível e configuração própria de modelo e
permissões, ajustada à versão instalada.

**Dependências críticas.** Espaço para pesos, caches e artefatos, memória livre
para carga e testes, permissões de leitura e escrita na pasta isolada.
**Atenção.** Teste toolchains dentro do ambiente de execução. Não altere o perfil
automaticamente em resposta a falha de inicialização.
**Validação.** Comando habitual carrega os pesos corretos em 16.384 tokens, uma
chamada de ferramenta é reconhecida e um teste mínimo roda no isolamento.

Exemplo de inicialização a partir da raiz do repositório, substituindo o caminho
local pelo primeiro fragmento do modelo.

```sh
MODEL=/caminho/local/modelo-00001-of-00002.gguf \
  bench/gtx1650/scripts/run-qwen4-optimized.sh serve --agent-serve
```

Registre também `cargo --version`, `rustc --version`, `node --version`,
`python3 --version` e `nvidia-smi`. Confira `bwrap` e a disponibilidade de
namespaces no ambiente real. Para OpenCode, consulte a documentação da versão
instalada sobre [provedores](https://opencode.ai/docs/providers/) e
[permissões](https://opencode.ai/docs/permissions/). Valide a emissão de chamadas
e a resposta das ferramentas com o endpoint local.

## 4. Fluxo de implementação passo a passo

**Objetivo.** Entregar incrementos pequenos com evidência e reversão.
**Elementos e decisões.** Reaproveite o código existente e feche lacunas após a
inspeção. Cada fase termina com teste, registro de decisão e commit local quando
autorizado.

1. **Inventário e segurança.** Confira status, histórico, remotos sem expor tokens,
   configurações e relatórios. Preserve alterações do usuário e crie checkpoint
   local autorizado. Valide que a reversão não elimina trabalho existente.
2. **Perfil e compatibilidade.** Identifique o perfil vencedor por carga e versão.
   Teste migração com preferências existentes, valores ausentes, versões antigas
   e gravação interrompida. Atualizações devem deixar cópia de segurança e pedir
   decisão em conflitos que alterem valores validados.
3. **Ferramentas e isolamento.** Verifique registro, permissões, edição atômica,
   pesquisa, testes e revisão. Use cópia do projeto, limites de recursos e rede
   desligada por padrão. Teste caminhos e links simbólicos fora da raiz.
4. **Continuidade.** Exercite compactação repetida, retomada da fila, corrupção
   de estado e operação externa de resultado incerto. Preserve evidências e
   decisões. Após esgotar tentativas, bloqueie a etapa e prossiga nas independentes.
5. **Interfaces.** Valide CLI, web e OpenCode separadamente. Mostre estados e
   eventos na web com detalhes expansíveis, painel redimensionável e layout
   adaptativo. Verifique troca de projeto e reconexão.
6. **Qualificação real.** Use uma cópia do Turbo Racer e uma mensagem comum.
   Force pressão de contexto, feche a aba, reinicie o controlador e compare os
   hashes dos originais. Depois ensaie queda e recarga do motor CUDA com recursos
   reservados. Execute a suíte independente e inspecione o diff.
7. **Publicação.** Rode auditoria de segredos, testes direcionados e matriz de
   desempenho. Documente falhas e limites. Revise histórico e destino antes de
   qualquer envio autorizado ao GitHub.

**Dependências críticas.** O checkpoint precede mudanças. O contrato de estado
precede testes de recuperação. Medições de desempenho exigem cargas comparáveis.
**Atenção.** Falhas de GPU podem exigir janela exclusiva. Não considere uma fase
concluída com resultado apenas simulado.
**Validação.** Registre em cada fase comandos, versões, resultados, riscos e SHA
quando houver commit. Marque como pendente tudo que não foi executado.

### Evidências mínimas de qualificação

1. Execute `cargo test --bin rustingstrata`, `cargo test --test agent` e
   `node --test tests/web_continuity.test.cjs`. Execute também
   `python3 -m unittest discover -s tests` quando os testes Python aplicáveis
   estiverem configurados. Registre casos executados e falhas.
2. Em uma cópia do Turbo Racer, envie uma mensagem comum pela web. Confirme
   leitura real, edição limitada, teste antes e depois, revisão e hash do
   original. Force duas ou mais compactações e reabra a aba durante a tarefa.
3. Reinicie o controlador e confira o mesmo identificador, a nova geração e
   a sequência de eventos. Em ensaio separado, interrompa o motor CUDA e valide
   recarga, reconexão e retomada. Um teste de reinício da máquina exige janela
   autorizada e confirmação de integridade do estado.
4. Repita pela CLI e pelo OpenCode. Registre diferenças de recursos e de
   recuperação. Teste migração com preferências existentes e confirme os valores
   efetivos após reiniciar cada cliente.
5. Compare o perfil pré-merge e o atual por faixas de contexto e carga, com
   inferências alternadas, GPU sem concorrência e mesmo modelo. Registre decode,
   tempo até o primeiro token, duração, memória, tamanho da saída e dispersão.
   Defina a tolerância antes de promover qualquer candidato.

O relatório de observabilidade registra medianas de 27,884 tok/s sem gravação
e 28,214 tok/s com gravação, em 12 e 14 requisições. A amostra é pequena e não
inclui comparação equivalente acima de 8.000 tokens. Recupere o baseline de
cada carga antes de concluir que o desempenho pré-merge foi recuperado.

## 5. Segurança, estabilidade e desempenho

**Objetivo.** Limitar efeitos de erros e preservar o desempenho medido.
**Elementos e decisões.** Restrinja caminhos e comandos, valide links simbólicos,
proteja segredos e use isolamento para código não confiável. Mantenha API em
loopback por padrão. Use permissões explícitas para rede, commits e ações externas.
Trate arquivos e páginas como dados não confiáveis. Salve estado de forma atômica,
com versão e verificação de integridade. Reconciliar operações incertas exige
inspeção antes de repetir efeitos. Limite logs e retenção, preservando evidências
fixadas conforme a política documentada.

**Dependências críticas.** Isolamento funcional, espaço em disco e backup fora da
área de trabalho. **Atenção.** A detecção de segredos é incompleta. Monitore uso
de RAM/VRAM, tempo até o primeiro token, decode por carga e fila. Não troque o
perfil padrão por uma medição isolada.
**Validação.** Testes negativos negam acesso fora da raiz e publicação indevida.
Compare baseline e candidato com o mesmo modelo, carga, backend e condições.

## 6. Riscos, limitações e gargalos

**Objetivo.** Identificar condições que impedem uma garantia operacional.
**Elementos e decisões.** Contexto limitado pode causar perda de detalhes. O
modelo pode emitir chamadas inválidas ou encerrar cedo. A fila de um trabalhador
limita concorrência. GPU de 4 GiB pode ficar sem memória em testes grandes.
Compilações, downloads e ferramentas ausentes afetam o sandbox. Logs podem conter
dados sensíveis. Prefira recuperação verificável, limites de tentativas e
diagnósticos legíveis.
**Dependências críticas.** Disponibilidade de memória, disco e versões compatíveis.
**Atenção.** Uma execução após falha pode conter efeitos incertos. Sem verificação
do estado externo, encaminhe para revisão. A latência da fila afeta TTFT e não
representa decode.
**Validação.** Simule interrupções em pontos diferentes, falhas de ferramentas,
disco cheio, saída inválida e tarefas independentes após bloqueio.

## 7. Lacunas, pendências e pontos que merecem validação

**Objetivo.** Delimitar o que ainda carece de evidência.
**Elementos e decisões.** Qualificar reinício integral da GPU e da máquina;
verificar persistência e retomada reais no OpenCode; investigar os três testes
de GPU com recursos livres; recuperar o baseline pré-merge por carga; testar
migrações de preferências entre versões. Conferir configuração web e docs, pois
há instruções antigas de ativação manual de ferramentas.
**Dependências críticas.** Acesso a baselines históricos, janela de GPU livre e
versões anteriores de configuração. **Atenção.** Não prometer decode acima de
30 tok/s em toda carga. A comparação registrada não cobre cargas equivalentes
acima de 8.000 tokens. Definir tolerâncias de regressão antes da qualificação.
**Validação.** Cada pendência recebe responsável, evidência, resultado e limite
explícito. Confirmar com o usuário políticas de rede, execução e publicação.

## 8. Melhorias e otimizações futuras

**Objetivo.** Evoluir após estabilizar o fluxo básico.
**Elementos e decisões.** Priorize diagnósticos de ferramentas e recuperação de
memória quando consultas simples falharem. Considere índice incremental e busca
semântica somente após medir a recuperação. Compare polling com SSE se a latência
de dois segundos se tornar insuficiente. Avalie trabalhador separado se falhas
do motor afetarem a fila. Teste Docker como opção para projetos com dependências
complexas. Faça ajustes de inferência em cópia do perfil com comparação controlada.
**Dependências críticas.** Métricas de referência e dados de falhas reais.
**Atenção.** Cada camada aumenta consumo de memória, manutenção e possibilidades
de falha. Preserve o caminho simples e a reversão de configuração.
**Validação.** Aceite mudanças por qualidade, recuperação, custo e desempenho
medidos em cargas equivalentes.

## Síntese executiva

- **Indispensável** — perfil preservado, ferramentas verificadas, estado persistente,
  compactação com retomada, revisão, testes reais, isolamento e reversão local.
- **Opcional** — Docker, busca semântica, SSE e processos separados, conforme
  necessidade demonstrada.
- **Confirmar** — permissões para rede e execução, política de retenção, publicação
  externa, tolerâncias de desempenho e janela para testes exclusivos de GPU.
- **Riscos e mitigação** — perda de contexto exige memória e evidências verificáveis.
  Efeitos incertos exigem reconciliação. Falta de VRAM exige ensaios isolados.
  Atualizações exigem migração versionada e comparação com o perfil preservado.

O próximo agente deve ler [Harness](../HARNESS.md), os relatórios ligados acima
e o histórico Git. Revalide o estado antes de alterar arquivos. Este plano não
autoriza publicação nem substitui resultados de testes ainda pendentes.
