# Campanha rejeitada: confusão de flags AVX2

Data: 17/12/2026, 21:06–21:15.

A campanha fix-* (24 execuções, 6 pares por modo) comparou A = rustingstrata_baseline (sem AVX2) com B =
rustingstrata_m1fix compilado com target-cpu=native (com AVX2, sha256
5684bdfe40e7a4b02388e90468d124e1083deec98502babff1ca2b4ccd460f54). O log de A traz o aviso de binário sem
AVX2; o de B não. A diferença de flags explica o ganho de ~+45 tok/s no caminho fixo 512, que não foi alterado.

Os artefatos foram preservados aqui, o binário renomeado para .bench_cache/rustingstrata_m1fix_avx2, e as
linhas foram retiradas de qwen4_opt/ledger.jsonl para não contaminar a análise oficial. Nenhum desses números
entra no relatório do Marco 1 nem na decisão da correção.
