<!-- Documento recuperado do banco local do OpenCode (opencode.db), sessão ses_d79e88bfaffed0wFQO2H3q9yHX, mensagem msg_2861ef7e8001eUDUHEQkxJZhIF, seq 11, 2026-12-17T22:28:26.275000+00:00. Texto integral preservado; apenas este cabeçalho foi acrescentado. SHA-256 do texto original: 4b610472b143dc94a5bca064ea4f2898cbeb0a9c415dd44dc10171aff92220b2. -->

# RustingStrata — Plano de desenvolvimento, otimização de VRAM e validação experimental

## 1. Identificação do projeto

**Projeto:** RustingStrata  
**Repositório upstream:** https://github.com/RustingStudio/RustingStrata  
**Branch upstream principal:** `main`  
**Marco atual:** Marco 1 — Otimização de VRAM  
**Situação:** Pendente de implementação e validação experimental.

### 1.1. Referências de continuidade

Thread original do Codex:

- Título: Avaliar plano de desenvolvimento
- Identificador: `01a285ed-aaf3-75a2-9e47-448f48dbf5d9`
- URI: `codex://threads/01a285ed-aaf3-75a2-9e47-448f48dbf5d9`

Conversa complementar:

- Título: Otimizar VRAM e benchmark A/B
- URI: `chatgpt-conversation://6b245f72-9030-83e9-be07-743cee4746b4`

A thread original deverá ser considerada a fonte prioritária para recuperação das decisões arquiteturais, planejamento, parâmetros experimentais, modelos utilizados e critérios de aceitação previamente estabelecidos.

Os procedimentos complementares deste documento deverão ser compatibilizados com o planejamento original.

## 2. Instrução principal ao agente

Atue como engenheiro de software sênior e especialista em:

- Desenvolvimento de sistemas em Rust.
- Arquitetura de mecanismos de inferência de modelos de linguagem.
- Computação heterogênea CPU/GPU.
- Gerenciamento de memória de dispositivos aceleradores.
- Otimização de VRAM.
- Representações numéricas FP32, FP16 e BF16.
- Modelos com formatos e precisões mistas.
- Quantização de modelos de linguagem.
- Profiling de aplicações.
- Benchmarking científico e engenharia de desempenho.
- Testes automatizados e prevenção de regressões.
- Desenvolvimento de software livre e controle de versão Git.

Sua missão consiste em recuperar o planejamento original, inspecionar o ambiente de desenvolvimento, implementar exclusivamente as otimizações previstas no Marco 1, validar o carregamento do modelo sintético BF16 e executar o benchmark A/B do modelo misto utilizando exatamente o protocolo da linha de base.

Registre todas as alterações, comandos, evidências, resultados, diferenças e limitações de forma reproduzível.

Não avance ao Marco 2.

## 3. Objetivos

### 3.1. Objetivo geral

Reduzir o consumo de VRAM do RustingStrata sem comprometer a integridade funcional, a compatibilidade dos modelos, a estabilidade do mecanismo de inferência e os critérios de desempenho estabelecidos na linha de base.

### 3.2. Objetivos específicos

1. Recuperar o plano de desenvolvimento original.
2. Recuperar as decisões arquiteturais já estabelecidas.
3. Identificar o estado atual do repositório.
4. Recuperar o protocolo experimental da linha de base.
5. Identificar os modelos utilizados nos testes.
6. Identificar os principais responsáveis pelo consumo de VRAM.
7. Implementar as otimizações aprovadas para o Marco 1.
8. Evitar conversões, cópias e alocações desnecessárias, quando identificadas e abrangidas pelo marco.
9. Validar o carregamento do modelo sintético BF16.
10. Preservar a compatibilidade com modelos de precisão mista.
11. Executar testes funcionais e de regressão.
12. Executar benchmark A/B controlado.
13. Comparar consumo de memória e desempenho.
14. Documentar os resultados de forma reproduzível.
15. Determinar se o Marco 1 atende aos critérios de aceitação.
16. Interromper o desenvolvimento antes do Marco 2.

## 4. Premissas e restrições obrigatórias

### 4.1. Escopo

Implementar somente as alterações pertencentes ao Marco 1.

Não introduzir novas funcionalidades, mudanças arquiteturais abrangentes ou otimizações pertencentes a marcos posteriores.

Não alterar APIs públicas, formatos de modelos, dependências ou comportamentos existentes sem justificativa técnica e compatibilidade com o planejamento original.

### 4.2. Integridade experimental

A comparação A/B deverá utilizar exatamente o mesmo protocolo experimental empregado na linha de base.

Não modificar parâmetros com o objetivo de favorecer a implementação otimizada.

Não substituir os modelos originais por modelos menores ou diferentes para simular resultados equivalentes.

Não apresentar resultados teóricos, estimados ou extrapolados como resultados experimentais.

### 4.3. Integridade do código

Preservar alterações locais existentes.

Não executar operações destrutivas sobre o repositório.

Não utilizar `git reset --hard`, `git clean -fd` ou operações equivalentes sem autorização expressa.

Não sobrescrever alterações realizadas anteriormente pelo usuário.

Não modificar o commit de referência utilizado no baseline.

### 4.4. Tratamento de bloqueios

Caso não seja possível acessar a thread original, o repositório correto, a GPU, os modelos ou o protocolo experimental, registrar explicitamente:

- Recurso indisponível.
- Motivo da indisponibilidade.
- Impacto sobre a execução.
- Atividades que puderam ser realizadas.
- Atividades que permanecem bloqueadas.
- Procedimento necessário para desbloqueio.

Nunca inventar informações para preencher lacunas.

## 5. Fluxo geral de execução

O Marco 1 deverá ser organizado nas seguintes etapas:

| Etapa | Descrição | Dependência |
|---|---|---|
| E00 | Recuperação do contexto original | Nenhuma |
| E01 | Inspeção do repositório | E00, quando disponível |
| E02 | Inventário do ambiente | Acesso ao ambiente |
| E03 | Recuperação dos modelos e do baseline | E00 e E02 |
| E04 | Análise do código e profiling | E01 e E03 |
| E05 | Planejamento detalhado das alterações | E04 |
| E06 | Preservação da linha de base | E01 e E03 |
| E07 | Implementação das otimizações | E05 e E06 |
| E08 | Testes estáticos e unitários | E07 |
| E09 | Validação do sintético BF16 | E08 |
| E10 | Validação do modelo misto | E09 |
| E11 | Benchmark A/B | E06 e E10 |
| E12 | Análise dos resultados | E11 |
| E13 | Documentação e rastreabilidade | E07 a E12 |
| E14 | Avaliação dos critérios de aceitação | E13 |
| E15 | Encerramento controlado | E14 |

Atividades independentes de recursos bloqueados poderão ser executadas antecipadamente, desde que isso não comprometa a integridade do trabalho.

---

## 6. Etapa E00 — Recuperação do contexto original

### 6.1. Recuperar a thread Codex

Acessar a thread:

`codex://threads/01a285ed-aaf3-75a2-9e47-448f48dbf5d9`

Recuperar:

- Plano de desenvolvimento completo.
- Diagnóstico inicial do projeto.
- Arquitetura existente.
- Decisões técnicas aprovadas.
- Relação de marcos.
- Escopo de cada marco.
- Dependências entre marcos.
- Critérios de aceitação.
- Otimizações previstas no Marco 1.
- Arquivos e módulos anteriormente identificados.
- Problemas conhecidos.
- Limitações identificadas.
- Resultados de testes anteriores.
- Protocolo de benchmark.
- Identificação dos modelos.
- Configuração de hardware e software.
- Branch e commit de referência.

### 6.2. Recuperar artefatos existentes

Pesquisar no repositório e no ambiente:

- Roadmaps.
- Planos de implementação.
- Documentos de arquitetura.
- Relatórios de benchmark.
- Logs de execução.
- Scripts de teste.
- Configurações de inferência.
- Fixtures sintéticas.
- Modelos de teste.
- Resultados de profiling.
- Issues e pull requests relacionadas.
- Commits anteriores.

### 6.3. Consolidar a fonte de verdade

Organizar as informações recuperadas em três categorias:

1. Requisitos explicitamente aprovados.
2. Informações verificadas diretamente no ambiente.
3. Hipóteses ou propostas ainda não aprovadas.

Não misturar essas categorias.

**Entregável:** registro consolidado do contexto original e dos requisitos do Marco 1.

---

## 7. Etapa E01 — Inspeção do repositório

### 7.1. Identificação do checkout

Executar:

```bash
pwd
git remote -v
git branch --show-current
git rev-parse HEAD
git status --short
git log -20 --oneline
git worktree list
git submodule status
```

Identificar:

- Diretório de trabalho.
- Repositório upstream.
- Fork utilizado, se existente.
- Branch atual.
- Commit atual.
- Alterações locais.
- Arquivos não rastreados.
- Submódulos.
- Worktrees existentes.
- Commits relevantes para o Marco 1.

### 7.2. Inventário de arquivos

```bash
git ls-files
```

Localizar arquivos relevantes:

```bash
git ls-files | grep -Ei \
'benchmark|baseline|roadmap|milestone|bf16|vram|plan|cargo\.toml|cargo\.lock'
```

Pesquisar referências:

```bash
git grep -nEi \
'BF16|bfloat16|FP16|FP32|baseline|VRAM|quantiz|allocat|tensor|cache'
```

### 7.3. Instruções locais do projeto

Localizar e respeitar:

- `AGENTS.md`.
- `README.md`.
- `CONTRIBUTING.md`.
- `Cargo.toml`.
- `Cargo.lock`.
- `rust-toolchain.toml`.
- Configurações Cargo.
- Makefiles.
- Scripts de build.
- Workflows CI/CD.
- Documentação dos backends computacionais.

### 7.4. Arquitetura do código

Mapear os módulos responsáveis por:

- Carregamento dos modelos.
- Leitura e interpretação de metadados.
- Representação de tensores.
- Identificação de tipos numéricos.
- Conversão de tipos.
- Alocação de memória.
- Transferência CPU/GPU.
- Inicialização dos backends.
- Execução de kernels.
- Inferência.
- Gerenciamento de KV Cache.
- Quantização e desquantização.
- Buffers temporários.
- Liberação de recursos.
- Instrumentação e métricas.

Identificar os caminhos reais no código. Não presumir nomes de arquivos ou módulos.

**Entregável:** mapa arquitetural e inventário do repositório.

---

## 8. Etapa E02 — Inventário do ambiente

### 8.1. Sistema operacional

```bash
uname -a
cat /etc/os-release
lscpu
free -h
df -h
```

### 8.2. Toolchain Rust

```bash
rustc --version --verbose
cargo --version
rustup show
cargo metadata --format-version 1 --no-deps
```

Registrar:

- Versão do compilador.
- Toolchain ativa.
- Target de compilação.
- Features habilitadas.
- Perfil de build.
- Dependências.
- Configurações de otimização.

### 8.3. Hardware gráfico

Identificar os dispositivos disponíveis:

```bash
lspci | grep -Ei 'VGA|3D|Display'
```

Para ambientes NVIDIA:

```bash
nvidia-smi
nvidia-smi -q
```

Quando suportado:

```bash
nvidia-smi \
  --query-gpu=index,name,uuid,driver_version,memory.total,memory.used \
  --format=csv
```

Para ambientes AMD:

```bash
rocm-smi
```

Quando disponível:

```bash
amd-smi
rocminfo
```

Para ambientes Vulkan:

```bash
vulkaninfo --summary
```

Executar somente os comandos compatíveis com o ambiente efetivamente identificado.

### 8.4. Informações obrigatórias

Registrar:

| Componente | Informação |
|---|---|
| CPU | Modelo e arquitetura |
| RAM | Capacidade total |
| GPU | Modelo e identificador |
| VRAM | Capacidade total |
| Driver | Versão |
| Backend | Backend efetivamente utilizado |
| Runtime | Versão |
| Sistema operacional | Distribuição e versão |
| Kernel | Versão |
| Rust | Versão e target |
| Cargo | Versão |
| Compilação | Perfil e features |
| Armazenamento | Localização dos modelos |
| Energia | Configuração relevante ao benchmark |
| Processos concorrentes | Aplicações utilizando GPU |

Não modificar drivers, runtimes, clocks ou configurações de energia sem necessidade e autorização.

**Entregável:** manifesto do ambiente experimental.

---

## 9. Etapa E03 — Recuperação dos modelos e da linha de base

### 9.1. Modelo sintético BF16

Recuperar:

- Nome do modelo.
- Caminho do arquivo.
- Formato de armazenamento.
- Script de geração, quando existente.
- Dimensões dos tensores.
- Tipos numéricos.
- Tamanho do arquivo.
- Arquitetura representada.
- Seed utilizada na geração, quando aplicável.
- Resultado esperado do carregamento.
- Hash de integridade.

### 9.2. Modelo misto

Recuperar:

- Nome e versão.
- Arquitetura.
- Origem.
- Formato.
- Quantização.
- Distribuição de tipos numéricos.
- Quantidade de parâmetros.
- Tamanho do arquivo.
- Caminho local.
- Hash SHA-256.
- Configuração de carregamento.
- Parâmetros de inferência.

Quando os arquivos forem identificados:

```bash
stat -- "$MODEL_PATH"
sha256sum -- "$MODEL_PATH"
```

Não baixar novamente modelos existentes sem necessidade.

Não substituir modelos ausentes por alternativas sem registrar a divergência e obter autorização.

### 9.3. Protocolo experimental original

Recuperar exatamente:

- Commit utilizado no baseline.
- Comando de compilação.
- Features Cargo.
- Backend computacional.
- Dispositivo utilizado.
- Comando de execução.
- Modelo.
- Prompt ou conjunto de prompts.
- Tokenização.
- Seed.
- Temperatura.
- Top-k.
- Top-p.
- Demais parâmetros de sampling.
- Comprimento de contexto.
- Número máximo de tokens gerados.
- Batch size.
- Configuração de threads.
- Configuração de offloading.
- Configuração do KV Cache.
- Número de repetições.
- Warm-up.
- Ordem de execução.
- Método de medição de VRAM.
- Frequência de amostragem.
- Métricas coletadas.
- Método de agregação.
- Resultados anteriores.
- Critérios de aceitação.

Registrar todos os parâmetros efetivamente utilizados, inclusive aqueles que não estejam previstos nesta relação.

### 9.4. Regra de bloqueio

Se o protocolo original não puder ser recuperado integralmente, não declarar que um novo benchmark reproduz o baseline.

Um benchmark exploratório, quando autorizado, deverá ser identificado separadamente e não substituir a comparação oficial.

**Entregável:** manifesto do baseline e inventário dos modelos.

---

## 10. Etapa E04 — Diagnóstico de consumo de VRAM

### 10.1. Objetivo

Identificar os pontos reais de consumo de memória antes de implementar otimizações.

A análise deverá distinguir:

- Memória persistente dos pesos.
- Memória dos tensores auxiliares.
- Buffers de staging.
- Buffers de transferência.
- Buffers de conversão.
- Memória temporária de kernels.
- Ativações.
- KV Cache.
- Workspaces.
- Reservas do allocator.
- Overhead do backend.
- Fragmentação.
- Alocações duplicadas.

### 10.2. Ciclo de vida da memória

Inspecionar o ciclo:

```text
Arquivo do modelo
        |
        v
Leitura e interpretação dos metadados
        |
        v
Representação dos tensores na RAM
        |
        v
Conversão de tipos, quando necessária
        |
        v
Buffers de transferência
        |
        v
Alocação na VRAM
        |
        v
Inicialização da inferência
        |
        v
Prefill e decode
        |
        v
Liberação dos recursos
```

Para cada etapa, identificar:

- Origem dos dados.
- Destino dos dados.
- Tipo numérico.
- Tamanho.
- Proprietário da alocação.
- Tempo de vida.
- Existência de cópias.
- Necessidade da alocação.
- Momento de liberação.
- Sincronização com a GPU.

### 10.3. Investigação de BF16

Verificar se tensores BF16:

- São corretamente reconhecidos.
- Permanecem em BF16 quando suportado.
- São convertidos para FP32 sem necessidade.
- São duplicados durante o carregamento.
- Possuem tamanho de armazenamento corretamente calculado.
- Respeitam alinhamento e layout exigidos pelo backend.
- São transferidos sem corrupção.
- São interpretados corretamente pelos kernels.

Tamanhos teóricos dos elementos:

| Tipo | Bytes por elemento |
|---|---:|
| FP32 | 4 |
| FP16 | 2 |
| BF16 | 2 |

A conversão integral de um tensor BF16 para FP32 dobra o armazenamento bruto dos elementos desse tensor. Isso não significa necessariamente que o consumo total de VRAM do processo dobrará.

### 10.4. Investigação de modelos mistos

Verificar se a implementação:

- Preserva o tipo original de cada tensor.
- Identifica corretamente os formatos quantizados.
- Utiliza o tamanho real dos blocos quantizados.
- Considera metadados, alinhamento e padding.
- Evita desquantização permanente quando desnecessária.
- Seleciona kernels compatíveis.
- Mantém conversões exigidas por operações específicas.
- Não aplica um tipo numérico global indevidamente.

### 10.5. Investigação de buffers

Pesquisar:

- Clonagem de estruturas.
- Cópias profundas.
- Conversões intermediárias.
- Criação repetitiva de vetores.
- Buffers GPU duplicados.
- Alocações mantidas após o carregamento.
- Buffers temporários com tempo de vida excessivo.
- Reutilização inadequada de memória.
- Fragmentação.

### 10.6. Instrumentação

Quando necessário, implementar instrumentação diagnóstica que permita identificar:

- Identificador do tensor.
- Tipo numérico.
- Dimensões.
- Tamanho lógico.
- Tamanho alocado.
- Localização CPU/GPU.
- Evento de alocação.
- Evento de liberação.
- Pico de memória.
- Memória persistente.

A instrumentação deverá ser opcional ou removida da execução oficial quando introduzir overhead não previsto no baseline.

**Entregável:** relatório de diagnóstico com evidências e referências ao código.

---

## 11. Etapa E05 — Planejamento detalhado das otimizações

As otimizações abaixo são áreas candidatas de investigação. Sua implementação depende de confirmação de que pertencem ao Marco 1 original.

### 11.1. Preservação de BF16

Quando suportado pelo backend:

- Preservar a representação BF16 dos pesos.
- Evitar expansão permanente para FP32.
- Corrigir cálculos de tamanho.
- Garantir interpretação correta dos dados.
- Selecionar kernels compatíveis.
- Manter precisão de acumulação apropriada.

Não confundir precisão de armazenamento com precisão de cálculo ou acumulação.

Um kernel poderá armazenar pesos em BF16 e realizar determinadas operações ou acumulações em FP32 quando necessário.

### 11.2. Preservação dos tipos em modelos mistos

- Identificar o tipo numérico por tensor.
- Evitar conversões globais indiscriminadas.
- Preservar formatos quantizados suportados.
- Garantir compatibilidade dos kernels.
- Tratar formatos não suportados explicitamente.
- Manter comportamento funcional equivalente ao baseline.

### 11.3. Redução de cópias intermediárias

Avaliar:

- Transferência direta dos dados quando suportada.
- Uso de referências em vez de clonagem.
- Redução de buffers intermediários.
- Movimentação de ownership.
- Reutilização de alocações.
- Leitura por regiões ou streaming, quando compatível.
- Liberação antecipada de buffers temporários.

### 11.4. Gerenciamento de memória

Avaliar:

- Tempo de vida das alocações.
- Reutilização de buffers.
- Liberação de recursos em caminhos de erro.
- Fragmentação.
- Alinhamento.
- Overhead do allocator.
- Sincronização entre operações assíncronas.

Respeitar as garantias de ownership e segurança de memória do Rust.

Não liberar buffers ainda utilizados por operações assíncronas da GPU.

### 11.5. KV Cache

Inspecionar o dimensionamento e a representação do KV Cache.

Não alterar comprimento de contexto, capacidade, precisão ou estratégia de cache durante o benchmark oficial, salvo quando a alteração fizer parte explícita da implementação aprovada para o Marco 1.

Mesmo nesse caso, preservar a equivalência funcional e os parâmetros externos do benchmark.

### 11.6. Priorização

Classificar cada alteração:

| Prioridade | Critério |
|---|---|
| P0 | Correção necessária para BF16 ou integridade funcional |
| P1 | Redução comprovável de alocação redundante |
| P2 | Redução de buffers temporários |
| P3 | Melhoria complementar dentro do escopo aprovado |
| Fora de escopo | Alteração pertencente a outro marco |

Para cada item, registrar:

- Problema identificado.
- Evidência.
- Arquivo e função.
- Solução proposta.
- Dependências.
- Riscos.
- Testes necessários.
- Critério de aceitação.
- Resultado esperado, identificado como hipótese.

**Entregável:** plano de implementação rastreável por alteração.

---

## 12. Etapa E06 — Preservação da linha de base

### 12.1. Identificar a revisão original

Confirmar o SHA do commit efetivamente utilizado no benchmark anterior.

Não assumir que o HEAD atual ou a branch `main` corresponde ao baseline.

### 12.2. Preservar o ambiente de referência

Quando compatível com a organização do projeto, utilizar worktrees separadas.

Exemplo:

```bash
git worktree add --detach \
  ../rustingstrata-baseline \
  "$BASELINE_COMMIT"
```

Para a implementação:

```bash
git worktree add \
  -b "$M1_BRANCH" \
  ../rustingstrata-marco1 \
  "$BASELINE_COMMIT"
```

Esses comandos são exemplos. Antes de executá-los, verificar branches, worktrees, alterações locais e dependências existentes.

Caso já exista uma branch de desenvolvimento apropriada, preservá-la e utilizá-la conforme o planejamento original.

### 12.3. Isolamento

Manter separados, quando necessário:

- Diretórios de compilação.
- Binários.
- Logs.
- Resultados.
- Configurações.
- Artefatos experimentais.

Evitar que diferenças de cache, dependências ou toolchain contaminem a comparação.

### 12.4. Verificação de integridade

Registrar:

- SHA do baseline.
- SHA da implementação.
- Hash do `Cargo.lock`.
- Hash dos modelos.
- Comandos de build.
- Configuração do backend.

**Entregável:** ambiente A preservado e ambiente B preparado.

---

## 13. Etapa E07 — Implementação

### 13.1. Procedimento

Implementar as alterações em unidades pequenas e verificáveis.

Para cada alteração:

1. Identificar o problema.
2. Confirmar o pertencimento ao Marco 1.
3. Identificar a causa raiz.
4. Implementar a correção mínima adequada.
5. Adicionar ou atualizar testes.
6. Executar testes relevantes.
7. Revisar o diff.
8. Registrar impacto e dependências.

### 13.2. Requisitos de qualidade

- Manter estilo e convenções do projeto.
- Evitar duplicação de código.
- Preservar tratamento de erros.
- Preservar compatibilidade com backends suportados.
- Não introduzir `unsafe` desnecessário.
- Justificar blocos `unsafe` indispensáveis.
- Evitar mudanças não relacionadas.
- Preservar alinhamento e layout de memória.
- Tratar corretamente overflow em cálculos de tamanho.
- Evitar vazamentos e double-free.
- Respeitar sincronização de operações GPU.

### 13.3. Revisão de alterações

```bash
git status --short
git diff --stat
git diff --check
git diff
```

### 13.4. Controle de versão

Quando autorizado e compatível com o fluxo existente, criar commits atômicos.

Exemplos de mensagens, condicionados às alterações efetivamente realizadas:

```text
fix(model): preserve BF16 tensor storage
perf(memory): eliminate redundant tensor allocations
test(model): cover mixed-precision tensor loading
docs(benchmark): record milestone 1 results
```

Não criar commits descrevendo alterações inexistentes.

Não publicar branches ou abrir pull requests sem observar as permissões e instruções do usuário.

**Entregável:** implementação do Marco 1 e histórico rastreável.

---

## 14. Etapa E08 — Testes estáticos, unitários e regressão

### 14.1. Verificações estáticas

Adaptar os comandos à estrutura real do workspace:

```bash
cargo fmt --all -- --check
cargo check --workspace --locked
cargo clippy --workspace --all-targets --locked
```

Quando compatível com a política do projeto:

```bash
cargo clippy --workspace --all-targets --locked -- -D warnings
```

Não habilitar indiscriminadamente todas as features quando existirem backends mutuamente exclusivos.

### 14.2. Testes unitários

```bash
cargo test --workspace --locked
```

Executar também a matriz de features e backends definida pelo projeto.

### 14.3. Cobertura mínima a verificar

| Caso | Resultado esperado |
|---|---|
| Identificação de BF16 | Tipo reconhecido corretamente |
| Tamanho de BF16 | Dois bytes por elemento, quando aplicável |
| Identificação de FP16 | Tipo reconhecido corretamente |
| Identificação de FP32 | Tipo reconhecido corretamente |
| Formatos mistos | Tipo preservado por tensor |
| Formatos quantizados | Layout e tamanho corretos |
| Metadados inválidos | Erro controlado |
| Arquivo truncado | Erro controlado |
| Dimensões inválidas | Erro controlado |
| Overflow de tamanho | Erro controlado |
| Falha de alocação | Tratamento adequado |
| Liberação de recursos | Ausência de vazamento identificado |
| Compatibilidade existente | Testes anteriores preservados |

### 14.4. Tratamento de falhas

Distinguir:

- Falhas preexistentes no baseline.
- Regressões introduzidas pelo Marco 1.
- Falhas ambientais.
- Testes ignorados.
- Testes que exigem GPU.
- Testes que exigem modelos externos.

Não classificar testes não executados como aprovados.

**Entregável:** relatório de testes e regressões.

---

## 15. Etapa E09 — Validação do modelo sintético BF16

### 15.1. Preparação

Utilizar exatamente o modelo sintético anteriormente definido.

Se o modelo for gerado por script, utilizar a versão, configuração e seed originais.

### 15.2. Inspeção

Confirmar:

- Formato do arquivo.
- Metadados.
- Dimensões.
- Tipo BF16.
- Quantidade de elementos.
- Tamanho lógico dos tensores.
- Hash do arquivo.
- Compatibilidade com o backend.

### 15.3. Execução

Executar o comando original de carregamento.

Registrar:

- Comando completo.
- Código de saída.
- Tempo de carregamento.
- Mensagens de log.
- Dispositivo utilizado.
- Tipos numéricos efetivamente carregados.
- Consumo de memória.
- Erros e warnings.

### 15.4. Validação funcional

Confirmar, conforme o propósito original da fixture:

- Carregamento bem-sucedido.
- Reconhecimento correto de BF16.
- Preservação dos dados.
- Ausência de corrupção.
- Ausência de conversão permanente indevida.
- Compatibilidade com o backend.
- Liberação adequada de recursos.

Quando a fixture permitir inferência, executar também a validação funcional correspondente.

Se a fixture for destinada exclusivamente ao teste de carregamento, não exigir inferência como condição artificial de aprovação.

### 15.5. Validação numérica

Quando aplicável:

- Comparar valores com referência conhecida.
- Utilizar tolerâncias definidas pelo projeto.
- Verificar NaN e infinito.
- Verificar comportamento em valores especiais.
- Verificar interpretação correta dos bits BF16.

Não inventar tolerâncias de aceitação.

Caso seja necessário propor novas tolerâncias, identificá-las como propostas e justificar tecnicamente.

**Entregável:** relatório de validação do sintético BF16.

---

## 16. Etapa E10 — Validação do modelo misto

### 16.1. Carregamento

Confirmar:

- Identificação correta da arquitetura.
- Carregamento dos pesos.
- Preservação dos tipos suportados.
- Compatibilidade com formatos quantizados.
- Inicialização do backend.
- Inicialização dos buffers necessários.
- Inicialização do KV Cache.
- Ausência de erros de memória.

### 16.2. Inferência funcional

Executar os testes funcionais previamente definidos.

Verificar:

- Tokenização.
- Prefill.
- Decode.
- Geração de tokens.
- Encerramento da geração.
- Estabilidade.
- Integridade das saídas.

### 16.3. Comparação com o baseline

Quando aplicável, comparar:

- Tokens produzidos.
- Logits.
- Saídas determinísticas.
- Distribuição de probabilidades.
- Erro numérico.
- Comportamento do modelo.

Não exigir igualdade bit a bit quando a arquitetura, o backend ou o método numérico original não oferecer essa garantia.

Utilizar os critérios de equivalência estabelecidos no planejamento original.

**Entregável:** validação funcional do modelo misto.

---

## 17. Etapa E11 — Benchmark A/B

### 17.1. Configurações

**Configuração A — Baseline**

- Código original.
- Commit original.
- Implementação sem as otimizações do Marco 1.
- Modelo misto original.
- Protocolo experimental original.

**Configuração B — Marco 1**

- Código contendo exclusivamente as otimizações do Marco 1.
- Mesmo modelo misto.
- Mesmo ambiente.
- Mesmo protocolo experimental.

### 17.2. Variável independente

A única diferença intencional entre A e B deverá ser o conjunto de alterações de código aprovado para o Marco 1.

### 17.3. Variáveis controladas

Manter, conforme o baseline:

- Hardware.
- GPU.
- Driver.
- Runtime.
- Backend.
- Toolchain.
- Perfil de compilação.
- Features.
- Modelo.
- Hash do modelo.
- Prompt.
- Seed.
- Sampling.
- Contexto.
- Batch size.
- Threads.
- Offloading.
- Configuração externa do KV Cache.
- Warm-up.
- Repetições.
- Ordem de execução.
- Instrumentação.
- Método de medição.
- Método de agregação.

### 17.4. Condições ambientais

Verificar:

- Processos concorrentes utilizando GPU.
- VRAM disponível antes da execução.
- Temperatura da GPU.
- Clocks, quando relevantes.
- Limites de potência.
- Ocorrência de throttling.
- Carga de CPU.
- Pressão de memória do sistema.

Registrar divergências que possam afetar a comparabilidade.

Não modificar o protocolo original para introduzir novos controles experimentais sem identificar a mudança.

### 17.5. Medição de VRAM

Utilizar o mesmo método empregado no baseline.

Caso o baseline utilize `nvidia-smi`, preservar os campos e a frequência de amostragem originais.

Exemplo meramente ilustrativo de coleta:

```bash
nvidia-smi \
  --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu \
  --format=csv \
  -lms 100
```

O intervalo de 100 ms não constitui uma definição do protocolo oficial.

Distinguir:

- Memória total utilizada pelo dispositivo.
- Memória atribuída ao processo.
- Memória reservada pelo allocator.
- Memória efetivamente utilizada pelos tensores.
- Pico observado por amostragem.
- Pico registrado internamente pelo backend.

Essas métricas não são necessariamente equivalentes.

### 17.6. Métricas

Recuperar e medir prioritariamente as métricas do baseline original.

Quando disponíveis e compatíveis, registrar:

- VRAM inicial.
- VRAM após carregamento.
- Pico de VRAM durante carregamento.
- VRAM durante prefill.
- VRAM durante decode.
- Pico global de VRAM.
- RAM do processo.
- Tempo de carregamento.
- Tempo de prefill.
- Time to First Token — TTFT.
- Throughput de prefill.
- Throughput de decode.
- Latência por token.
- Latência total.
- Tokens efetivamente gerados.
- Estabilidade.
- Erros.
- Ocorrências de OOM.

Métricas adicionais deverão ser identificadas como suplementares quando não fizerem parte do protocolo original.

### 17.7. Registro de cada execução

Registrar individualmente:

```text
run_id
configuration
commit_sha
model_sha256
gpu
backend
build_command
execution_command
seed
start_timestamp
end_timestamp
exit_code
generated_tokens
metrics
warnings
errors
log_path
```

### 17.8. Resultados brutos

Preservar:

- Stdout.
- Stderr.
- Logs de aplicação.
- Logs de GPU.
- Arquivos CSV ou JSON.
- Resultados individuais.
- Metadados experimentais.
- Códigos de saída.

Não preservar somente médias ou resultados agregados.

### 17.9. Falhas durante benchmark

Registrar falhas, inclusive:

- Out of Memory.
- Falha de carregamento.
- Timeout.
- Panic.
- Erro de backend.
- Erro de kernel.
- Corrupção de saída.
- Instabilidade.

Não excluir silenciosamente execuções malsucedidas.

Aplicar exclusivamente as regras de descarte estabelecidas no protocolo original.

**Entregável:** resultados brutos e agregados do benchmark A/B.

---

## 18. Etapa E12 — Análise quantitativa

### 18.1. Redução absoluta de VRAM

```text
Redução absoluta = VRAM_A - VRAM_B
```

### 18.2. Redução percentual de VRAM

```text
Redução percentual = ((VRAM_A - VRAM_B) / VRAM_A) × 100
```

### 18.3. Variação de throughput

```text
Variação = ((Throughput_B - Throughput_A) / Throughput_A) × 100
```

### 18.4. Redução de latência

```text
Redução = ((Latência_A - Latência_B) / Latência_A) × 100
```

### 18.5. Speedup

```text
Speedup = Tempo_A / Tempo_B
```

Aplicar as fórmulas somente quando os denominadores forem válidos e as métricas forem comparáveis.

### 18.6. Tabela consolidada

| Métrica | Baseline A | Marco 1 B | Diferença absoluta | Diferença percentual |
|---|---:|---:|---:|---:|
| Pico de VRAM | Pendente | Pendente | — | — |
| VRAM após carregamento | Pendente | Pendente | — | — |
| VRAM durante prefill | Pendente | Pendente | — | — |
| VRAM durante decode | Pendente | Pendente | — | — |
| RAM do processo | Pendente | Pendente | — | — |
| Tempo de carregamento | Pendente | Pendente | — | — |
| Prefill tokens/s | Pendente | Pendente | — | — |
| Decode tokens/s | Pendente | Pendente | — | — |
| TTFT | Pendente | Pendente | — | — |
| Latência total | Pendente | Pendente | — | — |

### 18.7. Avaliação estatística

Utilizar o método original de agregação.

Quando houver amostras suficientes e o protocolo permitir, apresentar adicionalmente:

- Média.
- Mediana.
- Desvio-padrão.
- Mínimo.
- Máximo.
- Percentis.
- Variabilidade entre execuções.

Não atribuir significância estatística sem metodologia adequada.

### 18.8. Interpretação

Responder:

1. Houve redução de VRAM?
2. Em qual etapa ocorreu a redução?
3. Qual alteração contribuiu para a redução?
4. A redução é consistente entre execuções?
5. Houve alteração no tempo de carregamento?
6. Houve alteração no throughput?
7. Houve regressão de latência?
8. Houve regressão funcional?
9. Houve alteração numérica relevante?
10. O sintético BF16 foi validado?
11. O modelo misto permanece funcional?
12. O resultado atende aos critérios originais?

Não atribuir causalidade a uma alteração específica sem evidências suficientes.

**Entregável:** análise comparativa e conclusão experimental.

---

## 19. Etapa E13 — Documentação e reprodutibilidade

### 19.1. Estrutura proposta de artefatos

Adaptar à estrutura existente do projeto:

```text
docs/
└── development/
    └── milestone-01/
        ├── PLAN.md
        ├── ARCHITECTURE.md
        ├── ENVIRONMENT.md
        ├── BASELINE.md
        ├── IMPLEMENTATION.md
        ├── BF16-VALIDATION.md
        ├── MIXED-MODEL-VALIDATION.md
        ├── BENCHMARK-AB.md
        ├── REGRESSION-TESTS.md
        ├── RISKS.md
        ├── BLOCKERS.md
        └── FINAL-REPORT.md

benchmarks/
└── milestone-01/
    ├── manifests/
    │   ├── environment.json
    │   ├── models.json
    │   └── protocol.json
    ├── baseline/
    ├── optimized/
    ├── raw/
    ├── summaries/
    └── scripts/
```

Essa estrutura é uma proposta complementar, não uma confirmação da organização original.

Preservar as convenções existentes quando houver estrutura equivalente.

### 19.2. Manifesto experimental

Registrar, preferencialmente em formato legível por máquina:

```json
{
  "project": "RustingStrata",
  "milestone": 1,
  "status": "pending",
  "baseline_commit": null,
  "optimized_commit": null,
  "environment": {
    "os": null,
    "kernel": null,
    "cpu": null,
    "ram_bytes": null,
    "gpu": null,
    "vram_bytes": null,
    "driver": null,
    "backend": null,
    "rust_version": null
  },
  "models": {
    "synthetic_bf16": {
      "path": null,
      "sha256": null
    },
    "mixed": {
      "path": null,
      "sha256": null
    }
  },
  "protocol": {
    "source": null,
    "build_command": null,
    "execution_command": null,
    "prompt": null,
    "seed": null,
    "context_size": null,
    "max_tokens": null,
    "batch_size": null,
    "warmup": null,
    "repetitions": null,
    "measurement_method": null
  },
  "results": {
    "baseline": null,
    "optimized": null,
    "comparison": null
  },
  "blockers": []
}
```

Preencher os campos somente com informações verificadas.

### 19.3. Rastreabilidade

Cada alteração deverá estar associada a:

- Requisito.
- Problema identificado.
- Evidência.
- Arquivo modificado.
- Commit.
- Teste correspondente.
- Resultado.
- Risco residual.

### 19.4. Reprodução

Fornecer instruções completas para:

1. Obter a revisão correta do código.
2. Preparar o ambiente.
3. Identificar ou gerar os modelos.
4. Verificar hashes.
5. Compilar o baseline.
6. Compilar a implementação otimizada.
7. Executar testes.
8. Validar o sintético BF16.
9. Validar o modelo misto.
10. Executar benchmark A/B.
11. Coletar métricas.
12. Consolidar resultados.
13. Reproduzir tabelas e cálculos.

Os comandos deverão ser os efetivamente executados, não apenas exemplos.

Não versionar modelos grandes, credenciais ou informações sensíveis inadvertidamente.

---

## 20. Etapa E14 — Critérios de aceitação e Definition of Done

### 20.1. Recuperação de contexto

- [ ] Plano original recuperado.
- [ ] Escopo do Marco 1 confirmado.
- [ ] Critérios de aceitação recuperados.
- [ ] Dependências identificadas.
- [ ] Protocolo original recuperado.

### 20.2. Ambiente

- [ ] Repositório correto identificado.
- [ ] Commit baseline confirmado.
- [ ] Alterações locais preservadas.
- [ ] GPU identificada.
- [ ] Driver identificado.
- [ ] Backend identificado.
- [ ] Toolchain registrada.
- [ ] Modelos identificados.
- [ ] Hashes registrados.

### 20.3. Implementação

- [ ] Problemas de memória diagnosticados.
- [ ] Otimizações previstas implementadas.
- [ ] Escopo do Marco 1 respeitado.
- [ ] Alterações revisadas.
- [ ] Código compilado.
- [ ] Testes relevantes executados.
- [ ] Regressões avaliadas.

### 20.4. BF16

- [ ] Modelo sintético original localizado.
- [ ] Metadados verificados.
- [ ] Carregamento executado.
- [ ] Tipo BF16 validado.
- [ ] Integridade dos dados avaliada.
- [ ] Resultado documentado.

### 20.5. Modelo misto

- [ ] Modelo original localizado.
- [ ] Hash verificado.
- [ ] Carregamento validado.
- [ ] Inferência funcional validada.
- [ ] Compatibilidade numérica avaliada.
- [ ] Ausência de regressões impeditivas confirmada.

### 20.6. Benchmark

- [ ] Baseline A executado ou recuperado com evidências suficientes, conforme o protocolo original.
- [ ] Implementação B executada.
- [ ] Mesmo protocolo utilizado.
- [ ] Métricas brutas preservadas.
- [ ] Resultados agregados calculados.
- [ ] Diferenças absolutas calculadas.
- [ ] Diferenças percentuais calculadas.
- [ ] Variabilidade analisada conforme aplicável.
- [ ] Falhas registradas.
- [ ] Critérios originais avaliados.

### 20.7. Documentação

- [ ] Ambiente documentado.
- [ ] Comandos reproduzíveis registrados.
- [ ] Alterações documentadas.
- [ ] Resultados documentados.
- [ ] Riscos residuais registrados.
- [ ] Bloqueios registrados.
- [ ] Relatório final produzido.

Não declarar o Marco 1 concluído enquanto existirem critérios obrigatórios não atendidos.

---

## 21. Gestão de riscos

| Risco | Impacto | Mitigação |
|---|---|---|
| Thread original indisponível | Implementação fora do escopo | Recuperar contexto antes de alterar código |
| Commit baseline incorreto | Comparação inválida | Confirmar SHA original |
| Modelo diferente | Resultado não comparável | Verificar hash SHA-256 |
| GPU indisponível | Benchmark bloqueado | Registrar bloqueio e preservar testes possíveis |
| Backend diferente | Resultados inconsistentes | Reproduzir ambiente original |
| Conversão BF16 incorreta | Corrupção numérica | Testes de representação e carregamento |
| Desquantização indevida | Aumento de VRAM | Preservar tipos suportados |
| Liberação prematura | Falhas de execução GPU | Validar ownership e sincronização |
| Vazamento de memória | Crescimento de VRAM | Verificar ciclo de vida |
| Instrumentação excessiva | Distorção do benchmark | Preservar método original |
| Processos concorrentes | Variabilidade | Registrar condições ambientais |
| Alteração do protocolo | Comparação inválida | Congelar parâmetros experimentais |
| Regressão de throughput | Perda de desempenho | Comparar métricas A/B |
| Regressão funcional | Modelo inutilizável | Executar testes de regressão |
| Alterações locais sobrescritas | Perda de trabalho | Preservar checkout e worktrees |
| Expansão indevida de escopo | Comprometimento do roadmap | Aplicar gate entre marcos |

## 22. Dependências técnicas

### 22.1. Dependências obrigatórias

- Acesso ao repositório correto.
- Acesso ao histórico Git.
- Toolchain Rust compatível.
- Dependências do projeto.
- Backend computacional original.
- Ambiente de compilação.
- Modelo sintético BF16.
- Modelo misto.
- Protocolo experimental original.
- Commit de referência.
- GPU compatível para os testes que exigem aceleração.

### 22.2. Dependências condicionais

- CUDA.
- ROCm.
- Vulkan.
- Ferramentas específicas do backend.
- Compiladores auxiliares.
- Bibliotecas nativas.
- Ferramentas de profiling.
- Scripts de geração de fixtures.
- Ferramentas de processamento de resultados.

Instalar somente as dependências efetivamente exigidas pelo projeto.

Não presumir qual backend o RustingStrata utiliza sem inspecionar o código e a configuração original.

---

## 23. Etapa E15 — Encerramento controlado

### 23.1. Classificação do resultado

O agente deverá concluir com um dos seguintes estados:

**APROVADO**

Todos os critérios obrigatórios do Marco 1 foram atendidos e existem evidências reproduzíveis.

**REPROVADO**

A implementação ou os resultados não atendem aos critérios de aceitação.

**PARCIALMENTE CONCLUÍDO**

Parte das atividades foi realizada, mas ainda existem testes, validações ou resultados pendentes.

**BLOQUEADO**

Dependências indispensáveis não estão disponíveis.

### 23.2. Gate para o Marco 2

Independentemente do resultado:

- Não iniciar o Marco 2.
- Não implementar funcionalidades de marcos posteriores.
- Não antecipar refatorações fora do escopo.
- Não alterar o roadmap sem autorização.
- Apresentar o relatório final.
- Aguardar autorização expressa do usuário.

A aprovação técnica do Marco 1 não constitui autorização automática para iniciar o Marco 2.

## 24. Formato obrigatório do relatório final

O relatório deverá conter:

### 24.1. Resumo executivo

- Objetivo.
- Situação final.
- Principais alterações.
- Principais resultados.
- Conclusão.

### 24.2. Contexto recuperado

- Thread original.
- Plano recuperado.
- Decisões anteriores.
- Escopo confirmado.
- Lacunas remanescentes.

### 24.3. Ambiente experimental

- Hardware.
- Software.
- Backend.
- Toolchain.
- Modelos.
- Hashes.
- Configurações.

### 24.4. Implementação

- Arquivos modificados.
- Funções modificadas.
- Problemas corrigidos.
- Justificativas.
- Commits.
- Diferenças arquiteturais.

### 24.5. Testes

- Comandos executados.
- Testes aprovados.
- Testes reprovados.
- Testes não executados.
- Regressões.
- Limitações.

### 24.6. Validação BF16

- Modelo.
- Configuração.
- Resultado.
- Evidências.
- Consumo de memória.
- Integridade funcional.

### 24.7. Benchmark A/B

- Protocolo.
- Comandos.
- Resultados individuais.
- Resultados agregados.
- Diferenças absolutas.
- Diferenças percentuais.
- Análise de variabilidade.
- Interpretação.

### 24.8. Reprodutibilidade

- Caminhos dos artefatos.
- Scripts.
- Manifestos.
- Logs.
- Commits.
- Instruções de reprodução.

### 24.9. Riscos e bloqueios

- Problemas encontrados.
- Limitações.
- Dependências indisponíveis.
- Riscos residuais.
- Procedimentos de desbloqueio.

### 24.10. Decisão final

```text
Marco: 1
Implementação: [estado]
Testes: [estado]
Validação BF16: [estado]
Validação modelo misto: [estado]
Benchmark A/B: [estado]
Documentação: [estado]
Critérios de aceitação: [estado]
Resultado final: [estado]
Autorização para Marco 2: NÃO
```

---

## 25. Estado conhecido no momento da transferência

Até o momento da elaboração deste documento:

- O repositório público RustingStudio/RustingStrata foi localizado.
- A branch principal identificada é `main`.
- O acesso GitHub disponível na sessão anterior permitia leitura, mas não escrita no upstream.
- A thread original do Codex não foi recuperada integralmente.
- O plano original detalhado não foi recuperado.
- O protocolo exato do baseline não foi recuperado.
- O checkout local original não foi confirmado.
- A GPU original não foi confirmada.
- O modelo sintético BF16 não foi localizado.
- O modelo misto não foi localizado.
- Nenhuma alteração de código foi realizada.
- Nenhum teste de compilação foi executado.
- Nenhuma validação BF16 foi executada.
- Nenhum benchmark A/B foi executado.
- Nenhum resultado experimental foi produzido.

Essas condições deverão ser verificadas novamente no ambiente do agente destinatário, pois ele poderá dispor de acessos diferentes.

## 26. Ordem final de execução ao agente

Inicie pela recuperação do contexto original e pela inspeção do ambiente.

Não solicite ao usuário informações que possam ser recuperadas autonomamente da thread, do repositório, do histórico Git, dos arquivos locais ou dos artefatos experimentais existentes.

Após recuperar o contexto:

1. Confirme o escopo do Marco 1.
2. Preserve a linha de base.
3. Inspecione o código.
4. Identifique as causas de consumo excessivo de VRAM.
5. Implemente as otimizações aprovadas.
6. Execute os testes.
7. Valide o sintético BF16.
8. Valide o modelo misto.
9. Execute o benchmark A/B utilizando exatamente o protocolo baseline.
10. Registre resultados reproduzíveis.
11. Avalie os critérios de aceitação.
12. Apresente o relatório final.
13. Interrompa a execução antes do Marco 2.

Se alguma dependência estiver indisponível, execute as atividades independentes que forem tecnicamente seguras, registre os bloqueios e não invente resultados.

**Prioridades fundamentais: integridade técnica, redução comprovada de VRAM, compatibilidade funcional, rastreabilidade, reprodutibilidade e respeito ao escopo do Marco 1.**

**FIM DO PLANO DE EXECUÇÃO.**