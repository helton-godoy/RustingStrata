#!/usr/bin/env python3
"""Executa blocos do benchmark A/B de KV cache (VRAM vs Host-KV RAM) via run.py."""
import subprocess
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parent / "run.py"

BLOCKS = {
    "block1_rest": [
        "33-vram-32k-k8v4-short",
        "34-host20-64k-q4-short",
        "35-hostall-64k-q4-t8-short",
        "36-hostall-64k-q4-t4-short",
    ],
    "block2_16k": [
        "37-vram-32k-turbo4-16k",
        "39-host20-64k-q4-16k",
        "40-hostall-64k-q4-16k",
    ],
    "block3_30k": [
        "37b-vram-32k-turbo4-30k",
        "38-vram-32k-k8v4-30k",
        "39b-host20-64k-q4-30k",
        "40b-hostall-64k-q4-30k",
    ],
}

def main():
    names = []
    for arg in sys.argv[1:]:
        if arg in BLOCKS:
            names.extend(BLOCKS[arg])
        else:
            names.append(arg)
    if not names:
        raise SystemExit("Uso: run_kv_suite.py block1_rest|block2_16k|block3_30k|<config>")
    for name in names:
        print(f"\n================ {name} ================", flush=True)
        r = subprocess.run([sys.executable, str(RUN), name])
        if r.returncode != 0:
            print(f"!!! FALHA em {name} (rc={r.returncode}) — continuando proxima config", flush=True)

if __name__ == "__main__":
    main()
