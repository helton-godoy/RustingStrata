# RustingStrata Helton — inventário e consolidação

Inventário em 30 de dezembro de 2026. Foram procurados manifestos Cargo com o nome do motor ou do app homônimo em `/media/helton/arquivos` e `/home/helton`, inclusive em diretórios ocultos. Diretórios de build, dependências instaladas e cópias de toolchain ficaram fora da contagem. O inventário abaixo registra o estado anterior à criação da edição Helton.

## 1. Inventário das versões encontradas

### 1.2.6 — backup de 21/11
`/media/helton/arquivos/Backup_Cutefish_2026-11-21/05-Projetos-git/RustingStrata` · `9428041` · `main` · clone limpo.

Núcleo inicial com CUDA, Vulkan, DeepSeek, Gemma 4, GLM, Hy4, quantização e servidor com WebUI/MCP. O commit é ancestral de `e145a23`, com 411 commits entre eles. O rótulo vem do Cargo. A tag `v1.2.6` disponível no repositório da home aponta para outra linhagem nesse trecho e não é ancestral de `9428041`. O binário antigo emitiu aviso de símbolo fraco `GLIBC_2.39` contra a glibc 2.38 instalada e retornou versão com status 0. Inferência com esse binário ficou sem verificação.

### 1.4.6 — árvore de trabalho da mídia, 03/12
`/media/helton/arquivos/RustingStrata` · `e145a23` · `main` · 39 commits depois da tag · 29 arquivos rastreados modificados e arquivos novos.

Adiciona Inkling 2 com DSpark, GigaChat4, Kolibri, Raon, HIP, gramáticas, calibração e caminhos de KV em RAM. O trabalho local contém `src/dev_tools/`, o conversor de drafts e as campanhas Qwen4 e Inkling 2. Dois drafts GGUF ocupam 665 MB decimais. Eles são dados de modelo e foram mantidos nos caminhos originais.

### 1.6.1 — snapshot local da mídia, 17/12
`/media/helton/arquivos/RustingStrata-1.6.1` · `cb37a0e` · `wip/1.6.1-local` · worktree da 1.4.6 · três arquivos modificados.

O snapshot é um commit sobre `f737527` (release 1.6.1), com 22 arquivos alterados. Reúne mudanças locais de CPU/CUDA e de prefill, pool e cache para Inkling 2, além dos launchers/presets Qwen4 e Inkling 2. As edições posteriores separam o diretório de modelos dos dados persistentes via `STRATA_MODELS_DIR`. O commit `cb37a0e` estava apenas no Git da mídia e agora também está no bundle.

### 1.8.6 — merge intermediário, 19/12
`/home/helton/git/inference_engine/RustingStrata-merge-upstream` · `1a1df339` · `merge/upstream-c8fcf101` · worktree limpa.

Ponto de integração de `c8fcf101`, com partes da infraestrutura local de inferência/agente e a fase inicial da fila persistente. É ancestral da 1.8.6 local, a 92 commits dela. Útil como referência para bissecção e recuperação.

### 1.8.6 — ramo de desempenho e autonomia, 20/12
`/home/helton/git/inference_engine/RustingStrata` · `a120518c` · `feat/qwen4-max-perf-gtx1650` · 206 commits depois da tag · 9 arquivos rastreados modificados e 28 entradas novas no status resumido.

Concentra roteamento CPU/DMA, T-MAC de especialistas frios, cache e prefetch de PLE, cache QSA em VRAM para KV no host, afinidade Tiger Lake, requantização densa opcional e I/O direto. O agente local integra ferramentas de projeto, mapa de repositório, plano, memória, compactação, verificação, fila persistente, recuperação, atividade e evidências. O material de benchmark mistura evidência rastreada e resultados brutos locais. Foi a base da edição Helton.

### 1.9.1 — tag upstream, 27/12
`/home/helton/git/inference_engine/RustingStrata-v1.9.1` · `5090dc56` · worktree limpa em HEAD destacado.

Acrescenta `gpu_arena`, `cascade`, `crew`, `cvec`, `muse_glimmer`, Spark/Score, RPC, caminhos de visão/vídeo e kernels CPU/Vulkan adicionais. É o ponto de referência da release para A/B. A fila e as ferramentas de autonomia da 1.8.6 local vivem no ramo divergente.

### 1.9.1 pós-release — snapshot upstream, 29/12
`/home/helton/git/inference_engine/RustingStrata-main-ac53d84` · `ac53d84a` · worktree limpa em HEAD destacado.

209 commits após a tag, com Cargo e CLI ainda em 1.9.1. Inclui Mellum, mudanças no orçamento de VRAM, pools segmentados de especialistas, streaming de pesos opt-in, atenção/rollback de KV, melhorias de DeepSeek e shaders Vulkan de Inkling 2/DSpark. É a referência para portes novos, identificada pelo commit.

### Artefatos correlatos
O manifesto também encontrou duas cópias do app eframe/egui `rustingstrata-spec` 0.1.0 em `Documents/Craft Anything/kiro-ide-1-6-42-stable-linux-x64/app` e `git/OmniAdmin/kiro-ide-1-6-42-stable-linux-x64/app`. São o mesmo app na prática, com SHA-256 idêntico de `src/main.rs` e diferenças em documentação/captura. Há builds do motor em `.codex-builds` e candidatos em `.bench_cache`, além de um binário 1.6.1 stock identificado no anexo. Esses artefatos são referências para reproduzir resultados. O Git da home contém tags sem árvore ativa, como 1.5.0–1.5.2, 1.6.0, 1.7.0 e 1.8.0–1.8.5. A listagem local passa da tag 1.8.6 para a 1.9.1. O ZIP `Evidencias-RustingStrata-GTX1650.zip` guarda um ensaio de migração do agente e um teste de permissões HTTP. A edição atual já integra a contagem de tokens para Chat Completions e a guarda de argumentos CLI demonstradas pelo ensaio.

## 2. Diferenças entre as versões

O backup 1.2.6 é um clone próprio. A 1.4.6 e a 1.6.1 compartilham o Git da mídia. As quatro árvores originais da home compartilham outro Git. `e145a23` é ancestral da tag 1.9.1. O ponto comum entre `a120518c` e `ac53d84a` é `c8fcf101`, com 118 commits exclusivos do lado local e 552 do upstream. A simulação de merge registrou 13 arquivos em conflito, incluindo kernels CUDA, CPU MoE, cache de especialistas, model, CLI e WebUI.

Comparação por SHA-256 dos arquivos existentes em `src/`, `Cargo.toml` e `Cargo.lock` que são rastreados ou visíveis ao Git como novos. Os números são restritos a esse conjunto e incluem as edições locais.

| Par | Iguais | Diferentes no mesmo caminho | Só no primeiro | Só no segundo |
|---|---:|---:|---:|---:|
| 1.2.6 × 1.4.6 | 47 | 114 | 0 | 108 |
| 1.4.6 × 1.6.1 | 210 | 48 | 11 | 7 |
| 1.6.1 × 1.8.6 local | 108 | 157 | 0 | 68 |
| 1.8.6 merge × 1.8.6 local | 317 | 9 | 0 | 7 |
| 1.8.6 local × 1.9.1 tag | 126 | 188 | 19 | 75 |
| 1.8.6 local × 1.9.1 pós-release | 111 | 203 | 19 | 153 |
| 1.9.1 tag × 1.9.1 pós-release | 285 | 104 | 0 | 78 |

## 3. Itens duplicados e reaproveitamento possível

As sete árvores do motor são distintas. O merge intermediário é o checkout mais redundante e pode ser recriado de sua branch. Para recuperar espaço depois, o app `rustingstrata-spec` e os builds descartáveis são candidatos mais simples que as árvores com trabalho local. Reproduzir um binário de benchmark exige a fonte exata, incluindo eventuais edições sem commit, a toolchain e os flags. Guarde seu manifesto de execução antes de descartá-lo.

| Origem e recurso | Possibilidade de porte | Situação na edição Helton |
|---|---|---|
| 1.4.6 · drafts GGUF DSpark Q4_0 e Q8_0 | Alta como dados, condicionada ao GGUF alvo e à arquitetura suportada | Arquivos referenciáveis por `--draft-model`. Inferência real depende do alvo Inkling 2 correspondente |
| 1.4.6 · conversor DSpark | Alta, exemplo Rust autônomo | Incluído, com publicação do arquivo completo sem sobrescrever um GGUF existente |
| 1.4.6 · `dev_tools`, presets/JSON de experimentos | Alta via MCP stdio. A antiga integração interna com `serve` exigiria duplicar o agente e sua política. Matrizes e JSON antigos dependem da CLI e do modelo | Adaptador `dev_mcp` incluído para clientes MCP, com `readonly` como padrão. Matrizes, perfis e scripts de experimentos preservados no arquivo da mídia |
| 1.6.1 · perfis Qwen4/Inkling 2 e diretório de modelos | Alta para flags válidas. Cache, pool conjunto adaptativo e fast paths da 1.6.1 exigem paridade de tensores, testes e o alvo real | `STRATA_MODELS_DIR` integrado. Qwen4 usa os perfis mais recentes. Perfil Inkling 2 usa CUDA, 4 threads, KV q4/8k e margem de 384 MiB, ajustada dos 64 MiB originais |
| 1.8.6 · T-MAC, `io_uring_direct`, CPU/DMA, cache PLE e QSA host-KV, requantização | Já integrados no ramo local. Porte para 1.9.1 tem esforço médio/alto, incluindo interfaces de memória, modelos e quantização | Herdados da base, juntamente com diagnóstico e bench. Ativação conforme a configuração |
| 1.8.6 · CLI, WebUI, fila do agente, compactação, recuperação, evidências e OpenCode | Média/alta para o upstream, com adaptação de rotas, execução de ferramentas, modelos e estado | Herdados com as edições locais, as preferências e o exemplo Auto-Claude revisado |
| 1.9.1 · fila Vulkan NVIDIA e cópia CPU paralela para ring CUDA | Alta: os pontos de integração equivalentes existem na base local | Fila Vulkan portada de `f871042d`. Cópia paralela de `85ba5282` disponível com `STRATA_CUDA_PARALLEL_UPLOAD=1`, para medir carregamento |
| 1.9.1/pós-release · `gpu_arena`, KV dinâmico, pools segmentados, Mellum, Vulkan Inkling/DSpark, `cvec`, Spark e DFlash | Baixa para copiar isoladamente. Porte viável em séries com suas dependências | Permanecem na referência upstream. O fix MXFP4 `4ebe76b2`/ `aa7c89db` pressupõe o caminho MXFP4 compartilhado, ausente nesta base |
| Binários antigos e perfis `.f32` | Binários dependem de ABI/CPU. Perfis dependem do GGUF, do formato e do motor | Build nativo local e calibração vinculada ao modelo |

## 4. Melhor versão para o hardware

A **1.8.6 local é a melhor base comprovada para Qwen4 e trabalho autônomo** neste i5-11300H (4 núcleos/8 threads, AVX-512/VNNI), GTX 1650 de 4 GiB, 31 GiB de RAM reportados e SSD NVMe para os shards Swift. O driver reportou 595.91.07. O SSD SATA da mídia tem mais espaço livre e guarda outros modelos, incluindo Tiel. Os perfis locais usam 4 threads físicas, margem CUDA de 384 MiB, chunk de 1024 e cache PLE de 256 MiB. A capacidade de VRAM, o tráfego CPU/GPU e o tamanho do modelo pesam mais para a escolha que a data da tag.

Campanha histórica no mesmo computador, Swift IQ4_XS, CUDA, KV q5, 16k, 4 threads, seis pares intercalados por carga. Variações da 1.8.6 local frente ao snapshot `ac53d84a`.

| Carga | Prefill | Decode |
|---|---:|---:|
| Geral, 512 tokens de entrada | −4,84% | +7,19% (27,80 → 29,80 tok/s) |
| Geral, 2.048 tokens | +3,12% | +4,53%, intervalo inclui zero |
| Código, 1.024 tokens | −7,08% | +6,64% (26,73 → 28,50 tok/s) |
| Prosa, 1.024 tokens | −7,56% | +2,95% (27,93 → 28,75 tok/s) |

No geral, o cache local reteve 390/10.240 especialistas contra 310 no upstream. O pico da campanha ficou em 3.336 MiB. O upstream codifica alguns prompts mais rápido. As campanhas de 29 e 30 de dezembro usaram configurações distintas e alguns sinais mudam entre elas. A campanha pareada padrão tem 45 execuções registradas e não mede qualidade do texto. Seus números são da árvore local anterior à edição Helton.

## 5. Proposta e execução da reorganização

- **Edição de uso** em `/home/helton/git/inference_engine/RustingStrata-Helton`, branch `helton/gtx1650`, Cargo/CLI `1.8.6-helton.1`. Inclui trabalho local rastreado e ferramentas novas da 1.8.6. O launcher usa preferências existentes, porta 8081 e armazenamento próprio por padrão. É possível definir `STRATA_HELTON_DATA_HOME` e `STRATA_MODELS_DIR`. Uma configuração explícita de MCP pode escolher outro armazenamento.
- **Arquivo recuperável** em `/media/helton/arquivos/RustingStrata-arquivo-2026-12-30.tfk785`. O bundle da mídia inclui `cb37a0e`, patches das duas árvores, guias locais e arquivos novos/experimentos. Verifiquei o bundle, os checksums e a aplicação dos dois patches em checkout restaurado. Os pesos têm seus caminhos e SHA-256 registrados. O arquivo também contém cópia das campanhas da GTX 1650 e do ZIP de compatibilidade do agente.
- **Referências de qualificação** mantidas nas worktrees da tag, do pós-release e no histórico `1a1df339`. O trabalho da home continua acessível no checkout anterior. Presets, evidências e resultados de campanhas devem viajar junto de seus commits, modelos e flags.
- **Próxima etapa de integração** em séries independentes, a partir do estado funcional. Para portar GPU Arena e pools de especialistas, primeiro medir pico de VRAM, crescimento e recuperação do KV e residência de especialistas. Medir a cópia CUDA paralela pelo tempo de carregamento. Para decidir sobre os caminhos Inkling 2 antigos, é necessário o GGUF alvo e revalidar a sequência de tokens com e sem draft.
- A consolidação cobre o conjunto de trabalho local e os portes descritos na matriz. A fusão completa do upstream, o perfil Inkling 2 do motor antigo e os caminhos experimentais de kernels ainda exigem qualificação.

## 6. Recomendações práticas finais

Execute na raiz da edição Helton. A variante padrão usa Swift IQ4_XS com o perfil de agente, 16k/Q5 e requantização densa desligada. `swift32` e `swift256` usam o primeiro shard IQ2_S local e seu segundo shard vinculado. Se mover os modelos, preserve o par e ajuste o caminho com `MODEL` ou `--model`.

```sh
./tools/helton.sh build --offline
./tools/helton.sh qwen4 --dry-run
./tools/helton.sh swift32 --dry-run
./tools/helton.sh swift256 --dry-run
./target/release/rustingstrata agent-jobs --url http://127.0.0.1:8081 list
```

Clientes MCP podem iniciar `target/release/examples/dev_mcp --workspace /caminho/do/projeto` como processo stdio. Informe `--dev-policy safe` quando o cliente precisar editar ou executar as verificações suportadas. Para converter um draft de ponto flutuante, use `target/release/examples/requant_dspark origem.gguf destino.gguf q4_0` ou `q8_0`.

Com capacidade de GPU disponível, remova `--dry-run` para iniciar o perfil escolhido. Use `swift32` para sessões longas de trabalho. Reserve `swift256` para avaliação de contexto. A calibração anterior do perfil de 256k registrou cerca de 5,3 tok/s no decode e ainda falta verificar recuperação da informação em posições distantes e estabilidade prolongada. O alvo padrão Inkling 2 da 1.6.1 deixou de existir no caminho gravado. Teste o preset novo com `MODEL=/caminho/do/alvo.gguf ./tools/helton.sh inkling2 serve` e, quando aplicável, inclua `--draft-model`.

O volume da home tinha cerca de 14 GiB livres. A GPU estava ocupada pela instância existente em `127.0.0.1:8080` com cerca de 3.540 MiB alocados e somente 177 MiB livres. Para aprovar uma troca, use um A/B com o mesmo GGUF e perfil, prompts de código/prosa, warmup separado e registros de prefill, decode, pico de VRAM, swap, paridade/qualidade e retomada da fila. Preserve o controle histórico até a nova medição.

### Evidência local
- [Relatório anterior anexado](</home/helton/.codex/attachments/a9675fa7-5859-47dd-9d5e-bc3bcb62ba93/Texto colado.txt>)
- [A/B de 29/12, configuração e métricas](/home/helton/git/inference_engine/.codex-builds/rs-ab-qwen4-main-ac53d84/PLAN.md)
- [Ledger da comparação com o main](/home/helton/git/inference_engine/.codex-builds/rs-ab-qwen4-main-ac53d84/results/ledger.jsonl)
- [Revisão de desempenho de 30/12](/home/helton/git/inference_engine/.codex-builds/rs-maxperf-qwen4/ENGINE_REVIEW_AND_ROADMAP.md)

### Validação da edição Helton

- Build release offline, com Rust 1.100.1, `target-cpu=native`, LTO thin e lockfile. CLI reportou `1.8.6-helton.1`.
- Passaram 10 testes do agente, 27 de quantização, três do harness de benchmark, 16 das ferramentas MCP legadas, três da cópia paralela em RAM e 22 da WebUI. A suíte Python registrou 16 aprovações e dois casos condicionais, incluindo a reserva de saída, aprovada em execução posterior com o servidor e a fixture. Docker ficou indisponível para o teste de container.
- O Qwen4 mini sintético rodou prefill e geração em CPU. O servidor confirmou reserva de saída, streaming, permissões da rota de contagem e precedência de `--models-dir` sobre a variável de ambiente. Testei os comandos efetivos dos três perfis Swift em dry-run e converti um GGUF sintético em Q4_0 e Q8_0 com o utilitário compilado.
- SHA-256 do binário local de release `94e150b09062abb802b7f51c8543b677d90eddcc0d60042059ba954dcff3c945`. A instância anterior continuou ocupando a GPU durante a sessão. A qualificação de throughput, latência, qualidade e estabilidade da edição Helton em CUDA/Vulkan fica pendente.
