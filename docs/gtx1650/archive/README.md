# Relatórios originais preservados

Esta pasta guarda, **sem reescrita**, os relatórios produzidos durante o
desenvolvimento em `qwen4_opt/` e no workspace `/home/helton/git/inference_engine`.
Eles são a fonte primária de auditoria; a documentação consolidada e revisada
está nos arquivos vizinhos ([`../README.md`](../README.md),
[`../optimizations.md`](../optimizations.md),
[`../benchmarks.md`](../benchmarks.md), [`../hardware.md`](../hardware.md) e
[`../CHANGELOG.md`](../CHANGELOG.md)).

## Arquivos

| Arquivo aqui | Original | Conteúdo e natureza |
| --- | --- | --- |
| [`plano-de-desenvolvimento.md`](plano-de-desenvolvimento.md) | `qwen4_opt/PLAN.md` | Plano de desenvolvimento e registro incremental das campanhas: M1 inicial e corrigido, M2/M3, M4, limpeza do NVMe e experimentos Swift (VNNI e cache de perfis). Foi atualizado ao longo do trabalho, então reúne tanto plano quanto resultados. |
| [`relatorio-m1-vram.md`](relatorio-m1-vram.md) | `qwen4_opt/M1-REPORT.md` | Relatório formal do Marco 1 (VRAM): escopo, arquivos, protocolo A/B, resultados iniciais e corrigidos, BF16, PPL em pesos reais, verificação numérica do mini, testes, riscos, reprodutibilidade e decisão. |
| [`pendencias-marco-2.md`](pendencias-marco-2.md) | `qwen4_opt/PENDENCIAS-MARCO-2.md` | Lista priorizada (P0/P1/P2) das lacunas conhecidas do Marco 1 antes de autorizar o Marco 2. Parte foi fechada depois (pesos reais localizados, PPL controlado, M2/M3 executados); o restante continua como registro de riscos e limites. |
| [`sonda-hardware.md`](sonda-hardware.md) | `qwen4_opt/THEORY.md` | Resultados da sonda de hardware (banda de RAM, GPU, PCIe, concorrência, NVMe, térmica) e a re-verificação na caixa de execução, com a relação com os limites do modelo. |
| [`handoff-recuperado.md`](handoff-recuperado.md) | `qwen4_opt/PLANO-ENCAMINHAMENTO-RECUPERADO.md` | **Material histórico de processo**: mensagem extraída do banco local do OpenCode (sessão `ses_d79e88bfaffed0wFQO2H3q9yHX`), com o template §24 e a checklist §20 recuperados. A thread original (ChatGPT `6b245f72…`) nunca foi localizada por inteiro; este texto não é especificação vigente nem contrato de aceitação. |

## Hashes e caminhos nos textos originais

- Os relatórios foram escritos **antes do rebase** da branch sobre
  `fork/main` (`0daaefff`) e mantêm os hashes de commit daquele momento. Na
  branch publicada, o Marco 1 corresponde a `e193e063` (antes `7c8e5ef2`) e a
  correção da regressão a `17c98a0e` (antes `69224823`); a qualificação do M4
  cita `8e3ed50a`, que corresponde ao ajuste de teste hoje em `b6361bf1`. A
  cronologia completa está em [`../CHANGELOG.md`](../CHANGELOG.md).
- Os textos citam caminhos absolutos da máquina de desenvolvimento
  (`/home/helton/git/inference_engine`, `/media/helton/...`), binários em
  `.bench_cache/` e GGUFs sintéticos que **não** são versionados. Os hashes
  disponíveis estão em [`bench/gtx1650/data/manifests/`](../../bench/gtx1650/data/manifests)
  e as instruções portáteis em
  [`bench/gtx1650/README.md`](../../bench/gtx1650/README.md).
- Os números e tabelas destes arquivos foram conferidos contra os dados
  brutos ao consolidar `benchmarks.md`; em caso de divergência de formatação,
  valem os dados em `bench/gtx1650/data/` e a consolidação.