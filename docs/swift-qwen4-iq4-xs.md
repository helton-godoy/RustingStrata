# Swift-Qwen4 IQ4_XS on Tiger Lake and TU117

Control commit `8ea1399b957a34aa01c0e6bb6209436c525f660c`, native release executable SHA-256
`ce14dfffb807aff4682a07cf018c3f22b39a725dd5267c8aecd831fe764ef56b`.
The two files in the [UkisAI IQ4_XS revision](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/tree/660ec6cb76afef682697c24d03c331ee2d9c0d05/IQ4_XS)
were downloaded and independently checked using SHA-256.

| Shard | Bytes | SHA-256 |
| --- | ---: | --- |
| 00001-of-00002 | 20516282336 | `5789d454f5edafd01ad383212d223d30ed7c6859c1525f98f8c251adb45bb2b3` |
| 00002-of-00002 | 11520258240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

## Baseline on 2026-12-18

Core i5-11300H, 32 GB RAM, GTX 1650 Mobile 4096 MiB, AC power and performance governor.
The local `qwen4_opt/measure_baseline.py` harness ran six fresh processes per chunk setting, alternating fixed and
dynamic. Each process used a fresh routing profile and a shared cubin cache. It ran the built-in benchmark prompt
at 512 then 2048 tokens, greedy decode up to 64 tokens per prompt. Equivalent engine arguments:

```sh
rustingstrata bench --model "$SHARD_ONE" --gpu --backend cuda --pp 512,2048 --tg 64 --reps 1 \
  --ctx 16384 --kv q5 --chunk "$CHUNK" --vram-margin 256 --mtp 0 --prefill-cpu --threads 4 --temp 0
```

Medians across all six processes, with the complete observed range in brackets. VRAM is total device use sampled
once per second. The dynamic chunk rested at 256 and could grow to 438 for prefill.

| Requested chunk | Prompt tokens | Prefill tok/s | Decode tok/s | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: |
| 512 | 512 | 170.80 [23.9–186.1] | 31.90 [2.5–33.9] | 3465 |
| 512 | 2048 | 242.55 [38.7–266.0] | 33.45 [4.2–35.2] | 3465 |
| dynamic | 512 | 144.70 [132.0–158.8] | 31.30 [29.0–33.5] | 3263 |
| dynamic | 2048 | 228.30 [210.7–243.1] | 32.60 [30.6–34.2] | 3263 |

The first fixed-chunk process compiled CUDA kernels before timing and showed heavy disk reads during inference.
It supplied the minimum in all four fixed-chunk measurements. Subsequent runs reused the OS page cache.
The local ledger and telemetry use tags `swift-660ec6cb-base-{512,dynamic}-{1..6}`.
Context capacity was 16384. The longest prompt measured was 2048 tokens.
