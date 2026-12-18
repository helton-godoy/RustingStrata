# Pendências para o Marco 2 — lista priorizada

Data: 17/12/2026  
Escopo: lacunas conhecidas do Marco 1 (VRAM/RustingStrata) que precisam ser resolvidas ou explicitamente aceitas antes de iniciar o Marco 2.  
Marco 2: **não iniciado e não autorizado** pelo usuário.

## Fechado nesta rodada (evidências)

- **Template da seção 24 e checklist da seção 20 recuperados:** a mensagem original da sessão anterior foi extraída do banco local do OpenCode (`opencode.db`, sessão `ses_d79e88bfaffed0wFQO2H3q9yHX`) e preservada em `PLANO-ENCAMINHAMENTO-RECUPERADO.md`. O template §24 e a lista §20 existem integralmente; a thread ChatGPT original continuou indisponível como texto completo.
- **Pesos reais do Qwen4 localizados:** `/media/helton/arquivos/RustingStrata/exp-qwen4/Qwen4-35B-A3B/UD-IQ4_XS/` contém os dois shards (20.516.282.464 e 11.520.258.240 bytes), com nomes e tamanhos iguais aos do repo HF `unsloth/Qwen4-35B-A3B-GGUF`. Não estavam sob `~/.cache` nem em `models/`, por isso a busca anterior concluiu “indisponíveis”.
- **Validação funcional em peso real:** `rustingstrata_m1fix` (sem AVX2), `bench --gpu --pp 512 --tg 32 --reps 1 --ctx 4096 --kv q5 --chunk dynamic --vram-margin 256 --mtp 0 --prefill-cpu --threads 4 --temp 0`: exit 0, 520 especialistas residentes, hit 47,1%, pp512 12,0 tok/s, geração 8,5 tok/s (lentidão esperada do binário sem AVX2). Logs: `m1real-dynamic.{log,json}`.
- **Qualidade controlada em peso real:** `rustingstrata_m1fix_avx2` (sha256 `5684bdfe40e7a4b02388e90468d124e1083deec98502babff1ca2b4ccd460f54`), 4 chunks × 512 tokens (1020 pontuados) de `exp-qwen4/prompt_4k.txt`, `--fixed-experts` e `STRATA_EXPERT_MB=845` (520 especialistas nos dois lados), chunk 512, kv q5, ctx 4096: PPL 5,4280 sem requant vs 5,5298 com `--dense-requant=q4_0+head` (**+1,88% de PPL**); a requantização reduziu 649,5 MiB de densos enviados à GPU. Logs: `m1real-ppl-ref.log`, `m1real-ppl-requant.log`. Em 1 chunk o PPL oscilou (25,17→24,10 no controle; 28,58→21,81 no dinâmico sem controle, onde 520→910 especialistas residentes também muda o caminho `--prefill-cpu`); por isso não se usa 1 chunk como medida de qualidade.

## Pendências priorizadas

### P0 — bloqueia declarar o Marco 1 fechado / autorizar o Marco 2

#### 1. Ratificação da fonte de verdade e dos critérios/protocolo originais
- **Descrição:** o template §24 e a checklist §20 foram recuperados, mas a thread ChatGPT `6b245f72-9030-83e9-be07-743cee4746b4` só existe como prévia no ambiente; não há texto integral com critérios numéricos/thresholds originais nem confirmação de que o protocolo baseline reconstruído (6 repetições pareadas, alternância A/B, mediana, telemetria de 1 s, flags sem AVX2) é exatamente o original. O próprio plano (§9.4) proíbe declarar reprodução do baseline se o protocolo original não for recuperado integralmente.
- **Impacto:** não é possível afirmar conformidade com os critérios originais de aceitação; um gate pode ser aberto com base em critérios reconstruídos, não ratificados. Risco de escopo e de decisão sobre o Marco 2 sem fonte de verdade.
- **Causa provável:** thread original não exportada/acessível; o que sobrou foi o plano de encaminhamento/derivado recuperado do OpenCode e a avaliação dos “cinco motores” no Antigravity, sem o texto dos marcos.
- **Ação corretiva recomendada:** usuário fornece o texto/export da thread original ou ratifica formalmente `PLANO-ENCAMINHAMENTO-RECUPERADO.md` + protocolo descrito em `PLAN.md`/`M1-REPORT.md` como fonte de verdade; registrar a decisão em `PLAN.md`/`M1-REPORT.md`. Se houver thresholds numéricos na thread, anexá-los e reavaliar §20.6/§24.10.
- **Prioridade:** **P0 (bloqueador de decisão).**
- **Suposições/dúvidas:** assume-se que a mensagem extraída do `opencode.db` é o handoff legítimo da sessão anterior; não se sabe se existiam thresholds numéricos explícitos em `6b245f72...` ou se a aceitação era só pela checklist §20.

#### 2. Autorização explícita para iniciar o Marco 2
- **Descrição:** o usuário já decidiu **não** autorizar o Marco 2 nesta sessão (registrado em `M1-REPORT.md` §12 e `PLAN.md`); o plano (§23.2) proíbe iniciar o Marco 2 sem autorização expressa, mesmo com aprovação técnica.
- **Impacto:** qualquer implementação do Marco 2 seria violação direta do gate e do escopo congelado.
- **Causa provável:** decisão deliberada do usuário de interromper após o Marco 1 até as pendências serem apreciadas.
- **Ação corretiva recomendada:** após decidir/referendar os itens P0/P1, o usuário autoriza ou mantém o bloqueio por escrito; registrar em `M1-REPORT.md`/`PLAN.md` antes de qualquer alteração do Marco 2.
- **Prioridade:** **P0 (gate de processo).**
- **Suposições/dúvidas:** não há dúvida técnica; falta apenas a decisão expressa do usuário.

### P1 — alto impacto técnico antes de seguir

#### 3. Validação em pesos reais do Qwen4 ainda parcial
- **Descrição:** já há carregamento, geração e PPL controlado em 4 chunks, mas faltam: hash SHA-256 dos dois shards (a procedência foi confirmada só por nome/tamanho iguais aos do HF `unsloth/Qwen4-35B-A3B-GGUF`); avaliação de contexto longo/agulha (os prompts `prompt_needle_8k/16k/30k.txt` e referências da otimização anterior estão em `exp-qwen4/`); KLD contra referência de maior precisão ou llama.cpp; e A/B de velocidade pareado no modelo real (o A/B oficial do M1 continua no sintético `full-mixed`).
- **Impacto:** a qualidade medida cobre só 1020 tokens de um texto (o PPL piorou 1,88% com a requantização); a afirmação de que o M1 mantém qualidade em contexto longo e em uso real não tem evidência completa. O A/B oficial de velocidade não representa pesos treinados.
- **Causa provável:** os pesos estavam em `/media/helton/arquivos/RustingStrata/exp-qwen4` (descobertos só nesta rodada) e a validação foi iniciada agora; o binário oficial sem AVX2 é ~10x mais lento em CPU, e o build nativo usado na qualidade (`rustingstrata_m1fix_avx2`) não tem par baseline nativo salvo.
- **Ação corretiva recomendada:** (a) calcular SHA-256 dos shards e registrar; (b) rodar agulha 8k/16k/30k ou ao menos 8k/16k com `rustingstrata_m1fix_avx2` nas configs comparáveis do `exp-qwen4` e registrar recuperação exata; (c) calcular PPL/KLD em mais chunks e, se possível, comparar com `llama-perplexity`/referência; (d) após resolver o P1-4 (build AVX2 pareado), rodar A/B de velocidade real em pp512/pp2048 e decode; manter o A/B sintético oficial separado e rotulado.
- **Prioridade:** **P1.**
- **Suposições/dúvidas:** assume-se que `prompt_4k.txt` é texto adequado para qualidade e que `exp-qwen4/prompt_needle_*.txt` servem de fixture; não se sabe se o gate exige métrica numérica de qualidade (ex.: PPL/KLD máximo) ou só ausência de regressão funcional. O SHA-256 dos shards não foi verificado; a referência de precisão maior (BF16 do Qwen4 real) não está localizada.

#### 4. Build nativo AVX2 sem A/B pareado válido
- **Descrição:** o A/B oficial usa A e B compilados **sem AVX2** (`RUSTFLAGS="" --config build.rustflags=[]`, porque `.cargo/config.toml` liga `target-cpu=native`). O build de produção tende a usar AVX2; a campanha preliminar que comparou A sem AVX2 com B AVX2 foi rejeitada e está isolada em `rejected-avx2/`. O binário `rustingstrata_m1fix_avx2` existe e tem a correção, mas não há binário A baseline equivalente AVX2 nem campanha pareada.
- **Impacto:** os ganhos oficiais (+50,74% dinâmico pp2048 etc.) foram medidos sem AVX2; o comportamento relativo no build nativo de produção (especialmente caminhos CPU dos especialistas) não foi validado. Usar números AVX2 misturados seria inválido.
- **Causa provável:** o baseline preservado `rustingstrata_baseline` foi compilado sem AVX2 para controlar flags; o override global de `target-cpu=native` no repositório tornou fácil misturar flags; a campanha fix-* foi descartada por essa mistura.
- **Ação corretiva recomendada:** reconstruir o binário A a partir do commit baseline com o mesmo `RUSTFLAGS` nativo/AVX2 do B, verificar hashes e registrar; executar 6 repetições por modo (512 e dynamic) com alternância A/B, mesmas flags e telemetria; salvar como campanha complementar sem substituir o A/B oficial sem AVX2. Alternativamente, documentar formalmente que o protocolo oficial exige build sem AVX2 e que o build nativo fica como validação qualitativa.
- **Prioridade:** **P1.**
- **Suposições/dúvidas:** assume-se que o código baseline compila com `target-cpu=native` sem alterações; não há critério de aceitação definido para o delta AVX2 vs não-AVX2.

### P2 — dívida de qualidade/robustez a resolver ou aceitar formalmente

#### 5. Suíte de testes e gates estáticos não verdes
- **Descrição:** `cargo test --workspace --locked --config 'build.rustflags=[]' --no-fail-fast`: 838 passaram, 11 falharam, 21 ignorados. Dez falhas são pré-existentes (reproduzidas no HEAD: SenseNova da lib, 3 de tolerância Vulkan em `kernels`, `turboquant_kv_modes` e 5 de `vulkan_split_kv`) e uma é o flake `serve_without_a_model` (passou 3/3 isolado). `cargo clippy --workspace --all-targets --locked` falha por erro pré-existente em `src/host_attn.rs:63` (`approx_constant`) e tem avisos novos em `quant/requant.rs` e `gpu_model.rs`. `cargo fmt --all -- --check` já falha no HEAD (centenas de diffs; o repo não é rustfmt-clean).
- **Impacto:** não é possível declarar suíte/estática verdes; flake de rede pode mascarar regressões de `serve` e avisos no código novo aumentam ruído; um gate rígido de qualidade fica bloqueado, embora nenhuma falha tenha sido atribuída ao M1.
- **Causa provável:** o CI do projeto só roda `cargo build --release --locked`; falhas pré-existentes de tolerância de backend/quantização; formatação nunca normalizada; flake de conexão sob carga paralela.
- **Ação corretiva recomendada:** corrigir os avisos de clippy introduzidos pelo M1 (`chunks_exact`/`is_multiple_of` em `quant/requant.rs`, linha após doc comment e precedência em `gpu_model.rs`) e rodar clippy/fmt nos arquivos alterados; decidir política para o erro pré-existente de `host_attn.rs` (corrigir em tarefa separada ou allowlist documentada) e para fmt do repositório inteiro; registrar as 10 falhas pré-existentes como débito conhecido com reprodução; estabilizar ou marcar o flake de `serve` (timeout/retry/serial). Repetir após qualquer alteração e salvar logs no relatório.
- **Prioridade:** **P2** (pré-existentes; elevar para P1 se o gate do Marco 2 exigir suíte/clippy verdes).
- **Suposições/dúvidas:** não se sabe se o usuário aceita falhas pré-existentes documentadas como condição de saída ou se quer corrigi-las antes do Marco 2.

#### 6. Trade-off e generalização do modo dinâmico (teto de 1/16)
- **Descrição:** a correção do modo dinâmico limita o crescimento do slab de prefill a `rest + (arena - rest)/16`; no GTX 1650/full-mixed isso dá chunk máximo 595 e valida a campanha atual. Ainda assim o dinâmico é ~4% mais lento no prefill que o fixo 512 (273,90 vs 285,50 tok/s no pp2048) e troca 202 MiB de pico por isso. O teto foi validado só no modelo sintético `full-mixed` nesta GPU; não foi testado em outros contextos/KV/modelo real.
- **Impacto:** um default/heurística calibrado em um único ponto pode regredir em prompts longos, contextos maiores, `--kv` diferente ou no Qwen4 real; a escolha entre modo fixo e dinâmico não tem regra documentada.
- **Causa provável:** heurística 1/16 derivada do diagnóstico de regressão desta bancada; calibração original e ausência de testes multi-configuração.
- **Ação corretiva recomendada:** rodar matriz curta (pp512/2048/8192, `--kv q5/q8`, fixo vs dinâmico, `--ctx` 16k/64k) no sintético e no Qwen4 real; verificar se o teto continua adequado; se necessário expor/configurar o orçamento do slab (ou ajustar via calibração) e documentar a regra de escolha do modo no `USAGE.md`/relatório; registrar risco residual.
- **Prioridade:** **P2** (não bloqueia o gate atual, pois o modo fixo 512 não regrediu e a correção já supera a linha de base).
- **Suposições/dúvidas:** não há threshold original para o trade-off pico×prefill; o valor 1/16 pode não ser ótimo para o Qwen4 real.

## Suposições e dúvidas globais

- O que foi recuperado do `opencode.db` é o plano de encaminhamento/derivado da sessão anterior; a thread ChatGPT `6b245f72...` com critérios numéricos originais não foi localizada. Ratificação do usuário é necessária.
- Os pesos reais localizados em `/media/helton/arquivos/RustingStrata/exp-qwen4/` têm nomes/tamanhos iguais aos do HF `unsloth/Qwen4-35B-A3B-GGUF`, mas o SHA-256 dos arquivos não foi calculado nesta rodada.
- O PPL controlado de 4 chunks (1020 tokens) é a melhor evidência de qualidade obtida; 1 chunk não é estável e o modo dinâmico sem controle mistura requantização com aumento de especialistas residentes.
- O Marco 2 não foi iniciado; qualquer próximo passo de implementação depende de autorização expressa do usuário e da decisão sobre os itens P0.