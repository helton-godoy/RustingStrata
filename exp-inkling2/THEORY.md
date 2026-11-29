# Limites Teóricos (`THEORY.md`) — Inkling-2-Mini Q4_K_M

## 1. Hardware Medido Empiricamente (Nunca Ficha Técnica)

Medições realizadas diretamente nesta máquina (AC conectado, governor `performance` nos 8 núcleos lógicos, GPU ociosa antes dos testes):

| Componente | Medição Real | Observação Crítica |
| :--- | :--- | :--- |
| **CPU** | Intel Core i5-11300H (4C/8T, Tiger Lake, AVX2 + AVX-512 + VNNI) | |
| **RAM Read (4T físicas)** | **24,80 GB/s média / 28,23 GB/s pico** (unroll 64B); AVX2 4T: 19,5–22,3 GB/s; AVX-512 4T: 16,2–17,9 GB/s | 8T (SMT) degrada para 19,4 GB/s. Usar **4 threads físicas**. |
| **CPU Compute (4T)** | **0,907 TFLOPS** FP32 (AVX-512 FMA); **3,164 TOPS** INT8 (AVX-512 VNNI) | INT8 VNNI excelente para MoE em prefill CPU. |
| **GPU Dedicada (dGPU)** | NVIDIA GeForce GTX 1650 Mobile (TU117M, `sm_75`, 14 SMs, 3718 MiB utilizáveis, 50 W TDP) | Sem Tensor Cores físicos (`mma.sync` emulado!). |
| **VRAM D2D Bandwidth** | **174,40 GB/s média / 174,65 GB/s pico** | ~6,6x mais rápida que a RAM do sistema. |
| **PCIe Pinned (H2D / D2H)** | **3,05 GB/s H2D / 3,28 GB/s D2H** | Link efetivo **PCIe 3.0 x4**. Swaps excessivos ou streaming de todos os experts são proibitivos. |
| **GPU Compute** | `Peak CUDA-core FP32 FMA`: **2,47 TFLOPS**; `FP16x2 FMA`: **4,65 TFLOPS**; `cuBLAS SGEMM`: **1,66 TFLOPS**; **`mma.sync.m16n8k8`: 0,450 TFLOPS**; `cuBLAS HGEMM`: **0,34–0,37 TFLOPS** | **Descoberta crítica:** na TU117M (`sm_75`), `mma.sync` é ~5,5x mais lento que CUDA-core FP32 FMA e ~10x mais lento que FP16x2! Forçar caminho FMA (`GEMM_TC=0`) é obrigatório em TU117M. |
| **RAM Host Livre** | `MemTotal = 31,11 GiB`, usado pelo SO/ambiente = `~12,3–14,3 GiB`, disponível = `~16,8–18,4 GiB` | Watchdog `< 28 GiB` sobre pilha total (`MemTotal - MemAvailable + VRAM`). |

## 2. Perfil Exato do Modelo (`Inkling-2-Mini-Q4_K_M.gguf`)

- **Arquitetura:** `inkling2_loop` — 24 camadas físicas (`0..24`), loop `6..18` x 3 passes -> **48 camadas virtuais**.
- **Parâmetros:** 26,4B totais, ~3,4B ativos físicos / **~5,4B efetivos por token** (devido aos 3 passes do loop).
- **MoE:** 128 experts, top-8 ativos (`ffn_gate_up_exps` Q4_K + `ffn_down_exps` Q8_0/Q5_0).
- **Atenção:** `n_head = 24`, `n_head_kv = 8`, `head_dim = 128`, sem RoPE, bias relativo (`d_rel = 16`, `rel_extent = 1024`), sinks por query, `sliding_window = 1024`.
  - Nas 48 camadas virtuais: **40 camadas SWA (janela 1024)** e **apenas 8 camadas Full Attention** (camadas físicas `5, 11, 17, 23`).
- **Bytes no checkpoint (17,466 GB total):**
  - `experts` (24 camadas físicas): `16,3075 GB` (média `5,31 MB/expert`; no núcleo do loop `6..17`, média `4,97 MB/expert`).
  - `lm_head` (`output.weight`, Q6_K): `0,3799 GB` (`362 MiB`).
  - `attn_dense` (24 camadas físicas): `0,3748 GB` (`358 MiB`).
  - `loop_ctrl` (12 camadas físicas `6..17`, F32): `0,1137 GB` (`109 MiB`).
  - `other_dense` (router, norms, convs, res_queries, F32): `0,0297 GB` (`29 MiB`).
  - `token_embd` (Q4_K, permanece na CPU): `0,2605 GB`.
  - **Total de pesos residentes na VRAM (todos os densos + loop_ctrl + lm_head):** **~858 MiB**.
- **Tráfego virtual por token (48 camadas virtuais):**
  - Experts ativos (`8/128` x 48): **`2,0066 GB`**
  - Densos atenção + router + convs (48 visitas): **`0,8065 GB`**
  - `loop_ctrl` (passes 1 e 2, 24 visitas): **`0,2274 GB`**
  - `lm_head`: **`0,3799 GB`**
  - **Total de pesos lidos por token:** **`3,4204 GB`** (sem KV).

## 3. Saída Oficial de `scripts/ceiling.py` (Modelo Unificado em RAM @ 26,5 GB/s)

Executado via `python3 exp-inkling2/scripts/ceiling.py exp-inkling2/model.json`:

```text
bandwidth 26.5 GB/s, peak 2.47 TFLOPS, MFU 0.5

Decode ceiling, concurrency 1 (aggregate tok/s):
  drafts accept       4K       8K      32K      64K
       0    1.0     7.45     7.18     5.90     4.76
       1    1.7     7.14     6.99     6.22     5.41
       4    2.8     5.34     5.29     5.00     4.67
       7    3.5     4.50     4.47     4.31     4.10

Decode ceiling, concurrency 2 (aggregate tok/s):
  drafts accept       4K       8K      32K      64K
       0    1.0    19.03    18.15    14.23    11.05
       1    1.7    16.79    16.38    14.29    12.21
       4    2.8    12.40    12.27    11.50    10.62
       7    3.5    10.73    10.65    10.18     9.61

Prefill ceiling (tok/s, practical):
     4K    112.3
     8K    110.2
    32K     99.5
    64K     88.1

KV: 2.15 GB per 64K-token stream
```

## 4. Refinamento Híbrido de Dois Domínios (VRAM 174,5 GB/s + RAM 26,5 GB/s)

Como o sistema possui GPU dedicada com VRAM 6,6x mais rápida que a RAM, o teto físico real da execução híbrida (`RustingStrata` CUDA + CPU MoE + ExpertCache físico) é superior ao modelo unificado em RAM pura:

### 4.1 Orçamento de VRAM (GTX 1650: 3718 MiB disponíveis) com Ring Buffer SWA (`cap=1024`)

Sem ring buffer SWA, 48 camadas x 65536 tokens exigiriam `12,88 GiB` (OOM). Com ring buffer SWA nas 40 camadas SWA + contexto completo nas 8 camadas Full Attention:

| Modo KV | 40x SWA (1024) | 8x Full (65536) | KV Total (65K) | Densos + Scratch | VRAM Livre para `ExpertCache` | Experts Físicos no Núcleo do Loop (`~4,97 MB`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP16 (`f16`)** | 160 MiB | 2048 MiB | 2208 MiB | ~958 MiB | ~350–450 MiB | ~70–90 experts |
| **Q8 (`q8`)** | 85 MiB | 1088 MiB | 1173 MiB | ~958 MiB | **~1380–1480 MiB** | **~275–295 experts** |
| **Q4 (`q4`)** | 48 MiB | 576 MiB | 624 MiB | ~958 MiB | **~1930–2030 MiB** | **~385–405 experts** |

*Com `--kv q4` ou `--kv q8`, é possível até suportar `c2` com `2 x 65536` em `q4` (1248 MiB KV) ou `2 x 32768` em `q8`!*

### 4.2 Teto de Decode `c1` no Modelo Híbrido (Tempo = `T_vram + T_ram`)

Assumindo `BW_vram = 174,5 GB/s` e `BW_ram = 26,5 GB/s` (entre parênteses: com pico de RAM `28,2 GB/s`):

- **Custo fixo na VRAM por token** (densos `0,8065 GB` + `loop_ctrl` `0,2274 GB` + `lm_head` `0,3799 GB` + SWA KV `0,168 GB` = `1,582 GB`):
  - Contexto curto (4K): `+0,134 GB` -> `9,8 ms`
  - Contexto 65K (`f16`): `+2,147 GB` -> `21,4 ms`
  - Contexto 65K (`q8`): `+1,141 GB` -> `15,6 ms`
  - Contexto 65K (`q4`): `+0,604 GB` -> `12,5 ms`
- **Custo de experts ativos (`2,0066 GB` virtuais/token) em função da taxa de acerto (`hit_rate`) no `ExpertCache` físico:**

| Hit Rate em VRAM | RAM Lida / tok | Tempo RAM (26,5 / 28,2 GB/s) | Teto Híbrido `c1` Curto (4K) | Teto Híbrido `c1` 65K (`q8`) | Teto Híbrido `c1` 65K (`q4`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **0%** (sem cache) | 2,007 GB | 75,7 / 71,1 ms | **11,7** (12,4) tok/s | **11,0** (11,5) tok/s | **11,3** (12,0) tok/s |
| **20%** | 1,605 GB | 60,6 / 56,9 ms | **13,8** (14,5) tok/s | **12,7** (13,4) tok/s | **13,2** (13,9) tok/s |
| **35%** | 1,304 GB | 49,2 / 46,2 ms | **15,9** (16,7) tok/s | **14,5** (15,2) tok/s | **15,2** (16,0) tok/s |
| **50%** | 1,003 GB | 37,9 / 35,6 ms | **18,8** (19,7) tok/s | **17,0** (17,7) tok/s | **17,8** (18,7) tok/s |

### 4.3 Análise Honesta da Meta Sugerida ("100 tok/s c1") e Meta Realista

- **Veredito sobre "100 tok/s c1":** **Fisicamente inatingível neste hardware.** Mesmo colocando todos os pesos densos e 50% dos experts quentes na VRAM (174,5 GB/s), os 50% restantes dos experts ativos (`~1,0 GB/token`) ainda trafegam na RAM a `26,5–28,2 GB/s` (~36–38 ms/token só de leitura em RAM). Para atingir 100 tok/s `c1` sem perda (Q4_K_M), seriam necessários **~342 GB/s** de largura de banda sobre os `3,42 GB` de pesos ativos (ou ~16 GB de VRAM a >350 GB/s para hospedar o modelo inteiro na GPU) — uma lacuna de **~6x a ~12x** que otimizações de kernel não podem eliminar.
- **Meta ambiciosa realista definida para este experimento:**
  - **Decode `c1` curto (sem especulativa):** `>= 10,0 tok/s` (alvo estendido `>= 12,5 tok/s` com `ExpertCache` físico + `--kv q8`/`q4` + AVX-512/multi-row CPU).
  - **Decode `c1` estável a 65K:** `>= 9,5 tok/s` com `3/3` em needle retrieval e `< 28 GiB` de memória total.
  - **Prefill (4K / 8K):** `>= 40 tok/s` (alvo estendido `>= 60 tok/s` com FMA GPU na TU117M + MoE híbrido/VNNI CPU).
  - **Concorrência `c2`:** validar e maximizar throughput agregado (`> c1`, alvo `>= 14–16 tok/s` agregados).
  - **Decodificação especulativa:** testar alavancas viáveis (n-gram / DSpark) observando rigorosamente o trade-off da união de experts em RAM (como mostra `ceiling.py`, na RAM pura o aumento do union de experts pode anular ou reverter ganhos de especulativa salvo se a taxa de aceitação for alta e a união acertar experts quentes na VRAM!).
