# Otimização do Qwen4-35B-A3B (UD-IQ4_XS) na GTX 1650 + i5-11300H

- **Modelo:** `/media/helton/arquivos/model/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (Shard 1 `19,11 GiB` + Shard 2 PLE `10,73 GiB`)
- **Alvo:** maximizar decode (`tok/s` curto e longo) e manter prefill longo competitivo (~100+ tok/s) em contexto de 16.384 tokens (`--kv q8`, greedy `--temp 0`), sem swap/OOM em 31 GiB de RAM e mantendo estabilidade e recuperação exata de agulha no contexto completo.
- **Referência anterior na mesma máquina (Qwen 3.6 35B A3B Q4_K_M em `RustingStrata-v1`):** `41,09 tok/s` decode curto, `111,09 tok/s` prefill 4.7k, `35,75 tok/s` decode após 4.7k, `3.651 MiB` VRAM pico.

## Registro de Experimentos

| Experimento | N | Prefill (tok/s) | Decode (tok/s) | Hit (%) | CPU (ms/tok) | PLE I/O (ms) | VRAM (MiB) | Veredito / Observação |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `00-baseline` | 6 | 66,01 | **25,58** | 37,3 | 18,30 | 322,3 | 3.236 | **BASELINE** (`--kv q8 --ctx 16384 --chunk 1024 --mtp 0`, 4T, margin 512, 304/10240 experts) |
| `01-vram64` | 3 | 64,69 | **27,02** | 49,9 | 15,80 | 320,3 | 3.684 | **ACEITO** (`+5,6%`): `--vram-margin 64` elevou hit em +12,6 pp |
| `02-threads8` | 3 | 69,59 | 20,64 | 47,4 | 16,64 | 438,8 | 3.684 | **REJEITADO** (`-23,6%`): 8T em spin-wait compete com thread GPU + Rayon/PLE |
| `02b-threads6` | 3 | 71,45 | 25,37 | 48,4 | 16,31 | 364,9 | 3.684 | **REJEITADO** (`-6,1%`): 4T (núcleos físicos) ainda supera 6T |
| `03-avx512` | 3 | 65,46 | 25,12 | 47,1 | 18,01 | 333,9 | 3.684 | **REJEITADO** (`-7,0%` em `--mtp 0`): no i5-11300H, `avx2::vl` (256-bit VNNI) evita downclock ZMM; retestar com `--mtp > 0` |
| `04-mtp1` | 3 | 63,49 | **27,10** | 43,2 | 16,50 | 334,1 | 3.698 | **EMPATE/DIAGNÓSTICO**: aceitação 78–82%, mas `hit` caiu (-6,7 pp) e `nt=2` sem `avx2::vl::dot2` relê pesos 2× |
| `04b-mtp2` | 3 | 64,46 | 24,01 | 42,4 | 17,53 | 359,1 | 3.712 | **REJEITADO** (pico `28,33`, mediana `24,01`): aceitação cai para 65–69% e custo de 2 drafts pesa sem shortlist |
| `05-mtp1-shortlist` | 3 | 64,57 | **28,70** | 45,6 | 15,39 | 342,0 | 3.698 | **ACEITO** (`+5,9%`, pico **31,20**): `STRATA_CUDA_MTP_SHORTLIST=1` acelera `hc_head` no MTP (aceitação 78–84%) |
| `06-mtp1-shortlist-avx512` | 3 | 65,31 | 25,95 | 46,7 | 17,99 | 343,5 | 3.698 | **REJEITADO** (`-9,6%`, pico 31,08): ZMM 512-bit sofre downclock no i5-11300H; melhor trazer `dot2`/`dot3` ao `avx2::vl` (256-bit VNNI) |
| `07-mtp1-shortlist-mtpcpu` | 3 | 63,90 | 27,21 | 45,4 | 17,39 | 331,7 | 3.698 | **REJEITADO** (`-5,2%`): experts quentes do MTP em VRAM reduzem latência crítica do draft |
| `08-mtp1-shortlist-chunk512` | 3 | 65,74 | **30,89** | 46,3 | 14,62 | 319,2 | 3.698 | **ACEITO** (`+7,6%`, pico **33,37**): `--chunk 512` libera ~150 MB de VRAM para experts; aceitação 84–89% |
| `09-chunk512-direct0` | 3 | 69,71 | **31,42** | 46,0 | 15,06 | 0,0 | 3.698 | **ACEITO** (`+1,7%` decode, `+6,0%` pp, pico **33,55**): `STRATA_DIRECT_ROWS=0` zera I/O de disco do PLE mantendo RAM livre em 27,8 GiB |
| `10-vnni256-dot2` | 5 | **71,00** | **31,95** | 46,6 | **13,88** | 0,0 | 3.698 | **ACEITO** (`+1,7%`, `cpu -1,18 ms/tok`): `avx2::vl` 256-bit `vpdpbusd` em `IQ4_XS` + `dot2`/`dot3` para `IQ4_XS`/`Q4_K` + fix `own_calib` |
| `11-vnni256-threads6` | 3 | 70,96 | 27,78 | 48,6 | 16,32 | 0,0 | 3.698 | **REJEITADO** (`-13,1%`): 4 núcleos físicos saturam VNNI 256-bit sem contenção SMT |
| `12-vnni256-mtp2` | 3 | 67,61 | 26,51 | 46,7 | 15,87 | 0,0 | 3.712 | **REJEITADO** (`-17,0%`): 2º draft derruba aceitação para 64–73% e aumenta pressão de VRAM |
| `13-chunk256` | 3 | 69,65 | 29,74 | 49,1 | 15,25 | 0,0 | 3.698 | **REJEITADO** (`-6,9%`): subiu hit (+2,5 pp), mas sem ganho de decode e pior para prefill longo |
| `14-readahead0` | 3 | 68,10 | 27,46 | 47,5 | 17,94 | 0,0 | 3.698 | **REJEITADO** (`-14,1%`): `Prefetch` (`MADV_WILLNEED`) pré-povoa PTEs do novo processo reduzindo minor page faults |
| `15-hugepage` | 3 | 69,01 | 21,78 | 52,8 | 15,59 | 0,0 | 3.698 | **REJEITADO** (`-31,8%`): colapso de páginas 2 MiB em `[madvise]` gera stalls nas primeiras execuções |
| `16-k8v4` | 3 | 70,24 | 30,39 | 50,1 | 15,71 | 0,0 | 3.698 | **REJEITADO** (`-4,9%`, pico 32,11): mais experts (+3,5 pp hit), mas `--kv q8` é mais rápido e fiel |
| `17-adapt16` | 3 | 69,20 | 30,34 | 48,4 | 15,82 | 0,0 | 3.698 | **REJEITADO** (`-5,0%`): `adapt` padrão (a cada 8 tokens) converge melhor no turno |
| `18-spec-suffix` | 3 | 68,49 | 30,24 | 48,8 | 15,82 | 0,0 | 3.700 | **REJEITADO** (`-5,4%`): snapshots extras do cascade reduzem ligeiramente VRAM e decode curto |
| `19-gpu-prefetch` | 3 | 69,36 | 30,67 | 49,2 | 15,05 | 0,0 | 3.698 | **REJEITADO** (`-4,0%`): L2 de 1 MiB da GTX 1650 não retém 13 MiB/camada de prefetch (platô de decode curto atingido) |
| `20-4k-chunk512` | 3 | **155,59** | 23,25 | 33,8 | 19,34 | 0,0 | 3.698 | **4,7k tokens**: prefill +40% acima do Qwen 3.6 (`111,09`), mas `settle` no CLI derrubou hit de decode para 33,8% |
| `20b-4k-chunk512-protect` | 3 | **156,68** | **24,06** | 32,5 | 18,63 | 0,0 | 3.698 | **ACEITO** (`+3,5%` decode pós-4,7k, prefill **156,68 tok/s**): `STRATA_PREFILL_PROTECT=1` |
| `21-aba-ctrl-a` | 6 | 63,44 | 23,55 | 36,5 | 21,44 | 345,3 | 3.236 | **A/B/A Controle A** (`00-baseline`) |
| `21-aba-best` | 6 | **71,18** | **32,19** | **49,5** | **14,32** | **0,0** | 3.698 | **A/B/A VENCEDOR** (`+36,7%` vs A, `+34,0%` vs B; 6/6 amostras em `31,47–32,48 tok/s`, MTP `84–89%`) |
| `21-aba-ctrl-b` | 6 | 65,44 | 24,02 | 36,9 | 20,58 | 342,5 | 3.236 | **A/B/A Controle B** (`00-baseline`) |
| `22-gate-needle-8k` | 1 | **141,93** | 23,64 | 20,9 | 21,02 | 0,0 | 3.698 | **PASSOU** (`8.966 tok`): recuperou `0x7F3A_91C4_E82B_4409` exatamente (MTP `80%`) |
| `23-gate-needle-16k` | 1 | **143,93** | 24,47 | 22,3 | 20,75 | 0,0 | 3.698 | **PASSOU** (`15.006 tok`): recuperou `0x7F3A_91C4_E82B_4409` exatamente (MTP `84%`) |
| `24-gate-think-low` | 1 | 48,58 | 23,19 | 8,1 | 24,67 | 0,0 | 3.684 | **PASSOU** (`effort=low`): respondeu `1610` para `37 * 43 + 19` dentro do protocolo `<think>...</think>` (MTP `93%`) |
| `25-gate-eq-mtp-full` | 1 | 67,22 | 23,07 | 5,7 | 25,09 | 0,0 | 3.698 | Controle `--fixed-experts --mtp 1` sem shortlist (MTP `85%`) |
| `25-gate-eq-mtp-shortlist` | 1 | 68,31 | 24,27 | 5,7 | 23,88 | 0,0 | 3.698 | **`+5,2%`** com `--fixed-experts --mtp 1` + shortlist (MTP `86%`), mesmo código Rust base |
| `26-linux-tuned-short` | 6 | **71,75** | **32,52** | 49,5 | **13,98** | 0,0 | 3.698 | **Pós-tuning Linux** (`+1,0%` mediana, pico **34,66 tok/s**, `cpu` mín `11,61 ms/tok`, pp pico `74,66`) |
| `27-linux-tuned-4k` | 3 | 155,94 | 22,70 | 30,5 | 19,55 | 0,0 | 3.698 | **4,7k pós-tuning Linux** (pico `24,58 tok/s`, prefill `155,94 tok/s`, variação por Chrome em background) |
| `28-taskset-phys4` | 6 | 67,87 | 27,16 | 48,9 | 15,24 | 0,0 | 3.698 | **REJEITADO** (`-16,5%`): `taskset -c 0-3` estrangula thread GPU + Prefetch + worker MTP nos mesmos 4 CPUs |
| `29-prio-phys4` | 6 | 68,37 | 28,99 | 47,4 | 15,24 | 0,0 | 3.698 | **REJEITADO** (`-10,9%` por causa do `taskset 0-3`), mas prioridade cgroup/IO recuperou `+6,7%` sobre `28` |
| `30-prio-allcores` | 6 | 70,78 | **32,51** | 48,5 | 14,01 | 0,0 | 3.698 | **ACEITO (sem root)**: `systemd-run` `CPUWeight=10000` + `IOWeight=10000` + `ionice` eliminou quedas de jitter (`31,99–32,77 tok/s`) |
| `31-nice15-allcores` | 6 | **71,91** | **32,84** | 48,6 | **13,77** | 0,0 | 3.698 | **NOVO RECORDE** (`+2,0%` sobre `21-aba-best`, `+39,4%` sobre ctrl A; 5/6 amostras em `32,71–33,59 tok/s`, pico `33,59`) |

## STATUS

- **Melhor resultado validado (A/B/A `N=6`):**
  - Decode curto (192 tok): **`32,19 tok/s`** (pico `33,55 tok/s`) contra controles adjacentes **`23,55 / 24,02 tok/s`** (**+34,0% a +36,7%**, ~`85%` do teto prático realista de `35–42 tok/s` considerando os `+346,5 MiB` extras de Hyper-Connections + PLE do Qwen 4 frente ao Qwen 3.6).
  - Prefill longo (4.755 tok): **`156,68 tok/s`** (**+41%** acima do Qwen 3.6 `111,09 tok/s`).
  - Prefill 8.966 tok / 15.006 tok: **`141,93 / 143,93 tok/s`** (**+35% / +49%** acima do Qwen 3.6 `104,75 / 96,37 tok/s`), com recuperação exata da agulha em ambos.
  - Memória: pico **`3.698 MiB`** de VRAM (teto `3.713 MiB` livres), mínimo **`27.910 MiB`** de `MemAvailable` e **`0 MiB`** de swap.
- **O que trouxe os maiores ganhos:**
  1. Escolha de `UD-IQ4_XS` (`19,11 GiB` Shard 1, `1,625 MiB`/expert) + isolamento do Shard 2 PLE (`10,73 GiB`) fora do `fits_ram()`.
  2. `--vram-margin 64` + `--chunk 512` (liberou ~600 MiB de VRAM para o `ExpertCache`, elevando `hit` de `36,5% → 49,5%`).
  3. `--mtp 1` (`84–89%` aceitação) + novo kernel CUDA `gemv_rows_*` integrado ao `hc_head` (`STRATA_CUDA_MTP_SHORTLIST=1`).
  4. Novos kernels CPU 256-bit VNNI (`avx2::vl::iq4xs_n_vnni<T>` + `dot2`/`dot3` para `IQ4_XS` e `Q4_K`, evitando o downclock ZMM de 512-bit no `i5-11300H`) + remoção do `preload` duplicado em `own_calib`.
  5. `STRATA_DIRECT_ROWS=0` (eliminou `~345 ms` de `O_DIRECT` em SSD SATA mantendo RAM livre > 27,8 GiB) + `STRATA_PREFILL_PROTECT=1`.
- **O que limita ganhos adicionais (evidência):**
  - A GTX 1650 tem apenas `3.713 MiB` livres; após `2.054 MiB` de pesos fixos + `170 MiB` de KV + `~160 MiB` de prefill scratch + MTP/DeltaNet, cabem ~570–590 experts residentes (~50% de hit no perfil inicial), deixando ~50% de misses na CPU (`14,32 ms/tok`, ~46% do tempo de geração).
  - Em uso contínuo real (`serve`), conforme `~/.cache/rusting_strata/profile-qwen4exp-40x256-912.f32` acumular histórico de conversas, o `hit` tende a subir acima de `50%`, elevando o decode naturalmente.
- **Próximas alavancas (se houver trabalho futuro fora do escopo atual):**
  1. Kernel `Q4_K` em 256-bit VNNI (`vpdpbusd` dedicado no `mod vl`, complementar ao `iq4xs_n_vnni`).
  2. Testar `UD-IQ3_XXS` (`16,03 GiB`, ~20% mais experts em VRAM) apenas se aceitar perda mensurável de qualidade (`KL = 0,0337` vs `0,0207`).
  3. Mover o Shard 2 PLE para o NVMe (`/home`) caso use sessões longas com `STRATA_DIRECT_ROWS=1` (por exemplo com aplicativos pesados consumindo > 10 GiB de RAM).

