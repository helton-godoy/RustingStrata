# Tetos Teóricos — Swift-Qwen4-35B-A3B-IQ4_XS (i5-11300H + GTX 1650 4 GiB)

Calculado a partir da inspeção real dos tensores GGUF do checkpoint `Swift-Qwen4-35B-A3B-IQ4_XS` (`660ec6cb`) e das medições reais da sonda de hardware (`docs/gtx1650/hardware.md`).

## 1. Hardware medido (`hw_ceiling_probe`)

| Recurso | Especificação nominal | Medição real na bancada |
|---|---:|---:|
| GPU VRAM (GTX 1650 Mobile TU117, `sm_75`) | 4096 MiB GDDR6 | ~3713–3719 MiB livres c/ Xorg (4 MiB Xorg, ~377 MiB driver) |
| Banda GDDR6 D2D | 128 GB/s (nominal 8 Gbps) | **174,66 GB/s** (cópia leitura+escrita medida) |
| Compute GPU | Sem Tensor Cores (`TU117`) | **4,93 TFLOPS** FP16 FMA / **9,83 TOPS** INT8 `__dp4a` |
| CPU (`i5-11300H`) | 4C/8T Tiger Lake AVX-512 | **25,17–34,58 GB/s** DDR4 (4 núcleos fixos; single-channel ~25,6 GB/s teto) |
| PCIe Gen3 ×4 | ~3,94 GB/s teórico | **2,78 GB/s** H2D / **3,27 GB/s** D2H (`2,39 GB/s` H2D c/ 4 CPUs) |
| NVMe (`nvme0n1`, `UMIS RPJTJ256MEE1OWX`) | PCIe NVMe | 40,7k IOPS `pread` 16T / 70,8k IOPS `io_uring` (host) |

## 2. Anatomia exata dos tensores (`Swift-Qwen4-35B-A3B-IQ4_XS`)

- **Arquitetura**: `qwen4exp`, 40 camadas (30 DeltaNet + 10 Full-Attention QSA) + 1 camada MTP (`blk.40`, Attn).
- `n_embd = 2048`, `n_head = 16`, `n_head_kv = 2`, `head_dim = 256`, `n_rot = 64`, `n_vocab = 248.320`.
- `n_expert = 256`, `n_expert_used = 8`, `n_ff_exp = 512`, `n_ff_shexp = 512`, `hc_n = 4`, `hc_rank = 256`.

| Componente | Formato original | Tamanho real (MiB) | Com `--dense-requant q4_0+head` / `iq4_nl+head` |
|---|---|---:|---:|
| Pesos densos (camadas 0..39) | Q5_K / Q8_0 / Q6_K / BF16 / F32 | 1617,69 MiB | ~1100–1130 MiB (redução ~500 MiB) |
| `output.weight` (LM head, `248320×2048`) | Q6_K | 397,85 MiB | 272,81 MiB (economia de 125,04 MiB) |
| Especialistas roteados (`gate` + `up` IQ4_XS; `down` Q4_K) | 40 × 256 = 10.240 | 16.640,00 MiB | 16.640,00 MiB (1,625 MiB/esp.; 520,00 MiB/token ativo) |
| `blk.40` MTP (denso + 256 especialistas Q5_K) | Q5_K / BF16 / F32 | 566,37 MiB (38,37 denso + 528 esp.) | ~28–30 MiB denso se requantizado |
| `per_layer_token_embd.weight` (PLE) | IQ4_NL | 10.986,57 MiB | 10.986,57 MiB (NVMe + cache CLOCK 256 MiB) |
| `token_embd.weight` | Q5_K | 333,44 MiB | 333,44 MiB (host) |
| **Total do modelo** | — | **30.541,93 MiB (32,026 GB)** | — |

## 3. Tetos teóricos para Decode c1 (memória-bound)

Com `--dense-requant q4_0+head` (`ctx 16384`, `--kv q5`, `--vram-margin 384`), cabem em VRAM os pesos densos + `output.weight` (~1,4 GB), estado/KV/scratch (~0,3 GB) e cerca de **~840–900 / 10.240 especialistas** (~1,45 GB), resultando em hit rate típico de ~52% (cold) a ~65–75% (warm/código) em pesos reais:

1. **Pesos residentes na VRAM (174,7 GB/s GDDR6)**:
   - Densos + `output.weight` ≈ 1,45 GB/token → `1,45 GB / 174,7 GB/s = 8,3 ms/tok`.
   - Especialistas acertados na VRAM (`h × 545,3 MB`): a `h = 55%` (~300 MB) → `1,7 ms`; a `h = 75%` (~409 MB) → `2,3 ms`.
   - KV Q5 (10 camadas Attn × 2 KV heads × 256 dim, ~6,8 KiB/tok): desprezível a 1K–4K (`< 0,2 ms`), ~0,6 ms a 16K.
   - **Tempo mínimo só de GPU (100% hit teórico)**: `~11,4 ms/tok` → **~87 tok/s** (impossível com 90% dos especialistas fora da VRAM).

2. **Especialistas faltantes (CPU DDR4 a 25,2–34,6 GB/s vs PCIe 2,78 GB/s)**:
   - `1 − h` dos `545,3 MB/token` são computados na CPU (ou transferidos via PCIe se não houver sobreposição).
   - A `h = 55%` (45% misses = `245,4 MB/tok` na RAM):
     - A 25,2 GB/s DDR4: `9,7 ms/tok` só de leitura de especialistas frios + `~10 ms` GPU = `~20 ms/tok` → **Teto prático c1 sem especulação ≈ 45–50 tok/s**.
     - A `h = 70%` (30% misses = `163,6 MB/tok` na RAM): `6,5 ms` CPU + `~10,6 ms` GPU = `~17,1 ms/tok` → **Teto prático c1 sem especulação ≈ 58 tok/s**.
   - Se os misses fossem transferidos via PCIe (2,78 GB/s) sem fallback CPU: `245 MB / 2,78 GB/s = 88 ms` → `~10 tok/s` (evitado via `CpuWorker` + `BusMakespanRouter`).

3. **Decode c1 com Especulação MTP (`k` drafts, comprimento médio aceito `a = 1 + acc × k`)**:
   - Na calibração preliminar de 18/12, `--mtp 2` obteve `284/354 = 80,2%` de aceitação (`a ≈ 2,60` tokens/passo, ou conservador `a ≈ 2,2–2,5` com `verify` em lote de `k+1 = 3` tokens).
   - **Custo do draft MTP (1 camada com `shortlist`)**:
     - `blk.40` denso ≈ 30–38 MB + `shortlist` (~25% do vocab ≈ 70 MB de `output.weight` em Q4_0/IQ4_NL) + 8 especialistas Q5_K (`17,3 MB` se misses na CPU → `0,6 ms`). Total por passo de draft ≈ `1,5–2,5 ms` na GPU/CPU.
   - **Custo do verify (`k+1` tokens)**: a união de especialistas ativos cresce sublinearmente (`1 − (1 − 8/256)^3 ≈ 9,1%` vs `3,1%` para 1 token, ~`2,7×` especialistas únicos se independentes, mas tokens adjacentes compartilham especialistas e reutilizam leituras de pesos densos!).
   - **Teto prático c1 com MTP `k=2` (`a = 2,2–2,5`)**: `~45–55 tok/s` em texto geral, **`~65–85 tok/s` em código estruturado** (dependendo do hit rate de VRAM e aceitação).

## 4. Tetos teóricos para Prefill (compute + CPU-MoE bound)

- Parâmetros ativos ≈ `3,0B` → **~6,0 GFLOP/token** de projeções lineares + atenção QSA.
- Teto aritmético idealizado na GTX 1650 (4,93 TFLOPS FP16 / 9,83 TOPS INT8 `__dp4a` sem Tensor Cores):
  - 50% de 4,93 TFLOPS = **2,46 TFLOPS efetivos** → teto se 100% na GPU ≈ `2460 / 6 ≈ 410 tok/s` (ou até ~800 tok/s onde `__dp4a` domina os lineares quantizados).
- **Gargalo real no prefill em 4 GiB VRAM**: ~45–50% dos especialistas ativados no chunk de prefill faltam da VRAM e executam na CPU (`i5-11300H`) ou cruzam PCIe (`2,39 GB/s` concorrente). Acelerar o kernel CPU multi-token (`IQ4_XS` + `Q4_K` em tiles de 8 linhas com AVX-512VL/VNNI `vpdpbusd`) reduz diretamente o tempo do `CpuWorker` e reduz o gargalo de makespan `DMA || CPU`.

## 5. Orçamento de memória (RAM 31 GiB / VRAM 3719 MiB)

- **VRAM (`--ctx 16384`, `--kv q5`, `--vram-margin 384`)**:
  - ~3719 MiB úteis − 384 MiB margem = ~3335 MiB orçamento total (`~3400 MiB` pico observado).
  - KV Q5 (10 camadas QSA): ~110 MiB.
  - MTP `blk.40` densos + buffers: ~45–55 MiB (~25–30 slots de especialistas cedidos).
- **RAM (31 GiB físicos)**:
  - Sistema + desktop + Chrome/IDE: ~11–14 GiB residentes.
  - Alocações anônimas do `rustingstrata` (`--cache-ram 2048` + arena host/buffers + `ple-cache 256`): ~3–4 GiB.
  - Restante (~13–17 GiB) fica livre para **page cache** do Shard 1 (`19,1 GiB`) + Shard 2 PLE (`10,7 GiB`). Sem ZRAM, picos empurram páginas anônimas para o swap NVMe (`/dev/nvme0n1p3`, 4,5 GiB atualmente). Com ZRAM em prioridade alta, evita-se paginação em disco sem matar o sistema.
