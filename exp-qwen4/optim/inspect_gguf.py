#!/usr/bin/env python3
"""Le o cabecalho GGUF dos shards do Qwen4-35B-A3B-UD-IQ4_XS e calcula o trafego de bytes por token e os tetos teoricos."""
import json
import struct
import sys
from pathlib import Path

# Tamanho em bytes por bloco e elementos por bloco dos tipos GGML usados
GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
}

SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def skip_val(f, vtype):
    if vtype == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vtype == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        if et in SCALAR_SIZES:
            f.seek(SCALAR_SIZES[et] * n, 1)
        else:
            for _ in range(n):
                skip_val(f, et)
    else:
        f.seek(SCALAR_SIZES[vtype], 1)


def read_gguf_tensors(path: Path):
    tensors = []
    with path.open("rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Magic invalido em {path}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            klen = struct.unpack("<Q", f.read(8))[0]
            f.seek(klen, 1)
            vtype = struct.unpack("<I", f.read(4))[0]
            skip_val(f, vtype)
        for _ in range(n_tensors):
            nlen = struct.unpack("<Q", f.read(8))[0]
            name = f.read(nlen).decode()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ty, off = struct.unpack("<IQ", f.read(12))
            tname, bsz, bbytes = GGML_TYPES.get(ty, (f"T{ty}", 1, 1))
            elems = 1
            for d in dims:
                elems *= d
            nbytes = (elems // bsz) * bbytes
            tensors.append((name, tname, dims, nbytes))
    return tensors


def main():
    paths = [Path(p) for p in sys.argv[1:]]
    buckets = {
        "trunk_dense_no_hc": 0,
        "trunk_hc": 0,
        "trunk_ple_dense": 0,
        "trunk_exps_total": 0,
        "output": 0,
        "token_embd": 0,
        "ple_table": 0,
        "mtp_dense": 0,
        "mtp_exps_total": 0,
    }
    ty_counts = {}
    exp_sizes = []
    for p in paths:
        for name, tname, dims, nb in read_gguf_tensors(p):
            ty_counts[tname] = ty_counts.get(tname, 0) + nb
            if name == "per_layer_token_embd.weight":
                buckets["ple_table"] += nb
            elif name == "token_embd.weight":
                buckets["token_embd"] += nb
            elif name == "output.weight" or name.startswith("output_hc_"):
                buckets["output"] += nb
            elif name.startswith("blk.40."):
                if "_exps." in name:
                    buckets["mtp_exps_total"] += nb
                else:
                    buckets["mtp_dense"] += nb
            elif "_exps." in name:
                buckets["trunk_exps_total"] += nb
                if name.startswith("blk.0."):
                    exp_sizes.append((name, tname, dims, nb // 256))
            elif ".hc_" in name:
                buckets["trunk_hc"] += nb
            elif ".ple_" in name:
                buckets["trunk_ple_dense"] += nb
            else:
                buckets["trunk_dense_no_hc"] += nb

    print(json.dumps({
        "buckets_mib": {k: round(v / 1048576, 2) for k, v in buckets.items()},
        "types_mib": {k: round(v / 1048576, 2) for k, v in sorted(ty_counts.items(), key=lambda kv: -kv[1])},
        "blk0_expert_bytes": exp_sizes,
    }, indent=2))


if __name__ == "__main__":
    main()
