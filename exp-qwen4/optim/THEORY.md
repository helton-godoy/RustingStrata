# Tetos Teóricos — Qwen4-35B-A3B (UD-IQ4_XS) na GTX 1650 + i5-11300H

## Hardware medido (mesma máquina de `exp-qwen38`)
- **GPU:** `NVIDIA GeForce GTX 1650 Mobile / Max-Q` (`sm_75`, 4096 MiB VRAM, 3713 MiB livres, sem Tensor Cores)
  - Banda VRAM medida: **173,24 GB/s** (`165,21 MiB/ms`)
  - Banda PCIe Gen3 ×4 (pinned host → VRAM): **3,05 GB/s**
  - Throughput FP32 cuBLAS SGEMM: **1,85 TFLOP/s**
- **CPU:** `Intel Core i5-11300H` (4C/8T, AVX-512F/BW/VL/DQ/VBMI/VNNI, governador `performance`)
  - Banda DDR4 medida (4T): **43,06 GB/s** (`41,07 MiB/ms`)
  - RAM total: **31 GiB** (~26 GiB disponíveis)
- **Armazenamento do modelo:** `/media/helton/arquivos/model/Qwen4-35B-A3B/UD-IQ4_XS/` (`/dev/sda1`, SSD SATA; `/home` em NVMe PCIe 3.0 com 44 GB livres).

## Anatomia exata do GGUF `Qwen4-35B-A3B-UD-IQ4_XS`

Inspecionado diretamente nos dois shards baixados (`20.516.282.464` B + `11.520.258.240` B):

| Componente | Total no arquivo (MiB) | Tráfego por passo simples (MiB) | Onde reside |
| :--- | ---: | ---: | :--- |
| Projeções densas do trunk (sem HC nem PLE) | 1.266,85 | 1.266,85 | VRAM |
| Projeções Hyper-Connections (`hc_*`, 40 camadas) | 306,41 | 306,41 | VRAM |
| Projeções densas PLE (`ple_*`) | 40,16 | 40,16 | VRAM |
| LM head (`output.weight` + `output_hc_*`) | 402,13 | 402,13 | VRAM |
| Experts roteados do trunk (`40 × 256`, top-8) | 16.640,00 | 520,00 | VRAM (cache) + RAM (page cache) |
| Projeções densas MTP (`blk.40`, sem experts) | 38,37 | 38,37 | VRAM (se `--mtp > 0`) |
| Experts MTP (`blk.40`, 256, top-8) | 528,00 | 16,50 | VRAM ou CPU (`STRATA_MTP_CPU_EXPERTS`) |
| `token_embd.weight` | 333,44 | < 0,01 | RAM |
| Tabela PLE (`per_layer_token_embd.weight`, Shard 2 `IQ4_NL`) | 10.986,57 | 0,0011 (16 × 72 B) | Disco (`O_DIRECT`) + `PleCache` em RAM |

- **Tamanho de 1 expert do trunk (`blk.0..39`):** `557.056` B (`gate`, `IQ4_XS`) + `557.056` B (`up`, `IQ4_XS`) + `589.824` B (`down`, `Q4_K`) = **`1.703.936` B (`1,625 MiB`)**.
- **Pesos fixos em VRAM:** `2.015,55 MiB` (sem MTP) / `2.053,92 MiB` (com MTP). Com `3.713 MiB` livres, `--kv q8 --ctx 16384` (~160 MiB), `--chunk 1024` (~200 MiB) e `--vram-margin 64`, restam **~1.230 MiB** para slots de experts (**~756 experts residentes**, ~7,4% do total de 10.240, capturando os mais quentes do perfil zipfiano).

## Tetos de desempenho estimados

### 1. Decode sem MTP (`--mtp 0`)
- Leitura mínima em VRAM (densos + HC + PLE + LM head + ~55% dos experts em VRAM = `2.301 MiB`):
  - `2.301 MiB / 165,21 MiB/ms` = **`13,93 ms/tok`** → teto idealizado de GPU = **71,8 tok/s**.
- Leitura de experts em miss na CPU (~45% de `520 MiB` = `234 MiB`):
  - Piso puramente de banda DDR4: `234 / 41,07` = **`5,70 ms/tok`**; com dequantização real + sincronização por camada (40 barreiras): ~**10–14 ms/tok** (parcialmente sobrepostos à GPU).
- **Piso combinado realista (sem MTP):** ~`22–28 ms/tok` (**35–45 tok/s** de teto teórico de decode puro; prático esperado de ~**24–34 tok/s**).

### 2. Decode com MTP (`--mtp 1..3`) + Shortlist + AVX-512 multi-token
- No verify de `K + 1` tokens, o peso denso (`1.613,42 MiB`) e os experts compartilhados são lidos **uma única vez** para `K + 1` tokens, enquanto cada draft MTP adiciona `38,37 MiB` (denso) + `~230 MiB` (LM head com `STRATA_CUDA_MTP_SHORTLIST=1`, economizando `~170 MiB` / `~1,03 ms` por draft) + `16,5 MiB` (experts MTP).
- Com aceitação típica de 65–80% em `--mtp 1` ou `2`:
  - **Teto prático realista de decode curto:** **~34–48 tok/s** (faixa comparável aos **41,09 tok/s** atingidos no Qwen 3.6 Q4_K_M, compensando os `346,5 MiB` extras de HC + PLE do Qwen 4 com experts 10,5% menores em `IQ4_XS` e maior residência em VRAM).

### 3. Prefill (4.7k tokens)
- ~6,5 GFLOPs/token em `1,85 TFLOP/s` → teto idealizado de ~285 tok/s; teto prático em GTX 1650 (~35–50% de utilização com atenção + `dp4a` GEMM + experts): **~100–150 tok/s**.
