"""Generate reproducible split synthetic GGUF fixtures for RustingStrata, using stdlib."""
import argparse
import hashlib
import math
import os
import random
import struct
import sys
from pathlib import Path


def pack(fmt, *values):
    return struct.pack("<" + fmt, *values)


def string(value):
    data = value.encode()
    return pack("Q", len(data)) + data


def field(key, value):
    if isinstance(value, list):
        kind = 8 if isinstance(value[0], str) else 4
        data = b"".join(map(string, value)) if kind == 8 else pack(f"{len(value)}I", *value)
        return string(key) + pack("IIQ", 9, kind, len(value)) + data
    if isinstance(value, str):
        return string(key) + pack("I", 8) + string(value)
    if isinstance(value, float):
        return string(key) + pack("If", 6, value)
    return string(key) + pack("II", 4, value)


def tensor_size(shape, dtype):
    count = math.prod(shape)
    if dtype in (2, 20):
        assert shape[0] % 32 == 0
        return count // 32 * 18
    return count * (4 if dtype == 0 else 2)


def write_values(f, name, shape, dtype, ranks):
    rng = random.Random(hashlib.sha256(name.encode()).digest())
    size = tensor_size(shape, dtype)
    if name.endswith("ffn_gate_inp.weight"):
        # Change variance by rank, preserving input-dependent routing.
        layer = int(name.split(".")[1])
        width, experts = shape
        for expert in range(experts):
            scale = 0.018 / (1 + 0.8 * ranks[layer][expert] / experts)
            f.write(pack(f"{width}f", *(rng.uniform(-scale, scale) for _ in range(width))))
        return
    if dtype == 0:
        if "norm" in name:
            data = pack("f", 1.0)
        elif name.endswith("ssm_a"):
            data = pack("f", -1.0)
        else:
            data = pack("4096f", *(rng.uniform(-0.03, 0.03) for _ in range(4096)))
    elif dtype == 30:
        # Interleave random sign/exponent and mantissa bits in finite small BF16 values.
        data = bytearray(1 << 20)
        data[::2] = rng.randbytes(len(data)//2)
        data[1::2] = rng.randbytes(len(data)//2).translate(bytes([0x3b,0x3c,0xbb,0xbc])*64)
    else:
        scale = 0.00015 if dtype == 20 else 0.005
        data = b"".join(pack("e", scale) + rng.randbytes(16) for _ in range(16384))
    # Rotate on a block boundary to avoid identical rows across repeated banks.
    block = {0:4, 30:2, 2:18, 20:18}[dtype]
    while size:
        origin = rng.randrange(len(data)//block)*block
        chunk = data[origin:] + data[:origin]
        written = f.write(chunk[:size])
        size -= written


def shard(path, metadata, tensors, ranks):
    header = bytearray(b"GGUF" + pack("IQQ", 3, len(tensors), len(metadata)))
    for key, value in metadata.items():
        header.extend(field(key, value))
    offset = 0
    for name, shape, dtype in tensors:
        header.extend(string(name) + pack("I",len(shape)) + pack(f"{len(shape)}Q",*shape) + pack("IQ",dtype,offset))
        offset = (offset + tensor_size(shape, dtype) + 31) & ~31
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        f.write(header)
        f.write(bytes(-f.tell() % 32))
        for name, shape, dtype in tensors:
            write_values(f, name, shape, dtype, ranks)
            f.write(bytes(-f.tell() % 32))
    tmp.replace(path)
    print(path, path.stat().st_size, flush=True)


def generate(mode, directory, strp_profile=None):
    mini = mode == "mini"
    n, layers, heads, dim, inner, state, groups, dt, rank, ne, used, ff, vocab = (
        (512,4,8,128,512,64,4,8,64,16,4,256,4096) if mini else
        (2048,40,16,256,4096,128,16,32,256,256,8,512,248320))
    ple_rows = 4096 if mini else (2**32 // 72 // 16 * 16)
    args = {"block_count":layers,"embedding_length":n,"attention.head_count":heads,
            "attention.head_count_kv":2,"attention.key_length":dim,"attention.layer_norm_rms_epsilon":1e-6,
            "full_attention_interval":4,"ssm.inner_size":inner,"ssm.state_size":state,"ssm.group_count":groups,
            "ssm.time_step_rank":dt,"ssm.conv_kernel":4,"expert_count":ne,"expert_used_count":used,
            "expert_feed_forward_length":ff,"expert_shared_feed_forward_length":ff,"hyper_connection.count":4,
            "hyper_connection.low_rank":rank,"attention.indexer.head_count":4,"attention.indexer.key_length":128,
            "attention.indexer.top_k":16 if mini else 2048,"embedding_length_per_layer_input":n//16,
            "ple.ngram_size":3,"ple.conv_kernel":4,"ple.heads_per_ngram":8,"ple.eos_token_id":2,
            "ple.layer_multipliers":[1,1009,65537],"ple.head_offsets":[i*ple_rows//16 for i in range(16)],
            "ple.head_vocab_sizes":[ple_rows//16]*16}
    if not mini:
        # The attention heads are wider than the 128-wide QSA indexer heads.
        args["rope.dimension_count"] = 64
    plain = list(range(33,127))+list(range(161,173))+list(range(174,256))
    tokens = ["<|pad|>","<|im_end|>","<|endoftext|>"] + [chr(i) for i in plain] + [chr(256+i) for i in range(256-len(plain))]
    tokens += ["th"] + [f"synth{i}" for i in range(len(tokens)+1,vocab)]
    meta = {"general.architecture":"qwen4exp","split.count":2,"split.no":0,"tokenizer.ggml.model":"gpt2",
            "tokenizer.ggml.pre":"qwen4","tokenizer.ggml.tokens":tokens,"tokenizer.ggml.merges":["t h"],
            "tokenizer.ggml.token_type":[3]*3+[1]*(vocab-3),"tokenizer.ggml.eos_token_id":2}
    meta.update({"qwen4exp."+key:value for key,value in args.items()})
    tensors = []
    def add(name,*shape,dtype=30):
        # Alternative input file for the 4 GiB card. The baseline engine never requantizes.
        if mode == "full-mixed" and (name == "output.weight" or
                name.endswith((".ssm_out.weight", ".attn_qkv_gate.weight"))):
            dtype = 2
        tensors.append((name,shape,dtype))
    add("token_embd.weight",n,vocab)
    add("output.weight",n,vocab)
    add("output_hc_norm.weight",n,4,dtype=0)
    add("output_hc_down.weight",4*n,rank)
    add("output_hc_up.weight",rank,4*n)
    for il in range(layers):
        def weight(name,*shape,dtype=30):
            add(f"blk.{il}.{name}.weight",*shape,dtype=dtype)
        for part in ("hc_attn","hc_ffn"):
            weight(part+"_norm",n,4,dtype=0)
            weight(part+"_up",rank,4*n)
            weight(part+"_down_inject",4*n,rank+4)
        if il % 4 == 3:
            for name, width in (("attn_q",2*heads*dim),("attn_k",2*dim),("attn_v",2*dim),
                                ("indexer.q_proj",512),("indexer.k_proj",128)):
                weight(name,n,width)
            weight("attn_output",heads*dim,n)
            for name in ("attn_q_norm","attn_k_norm","indexer.q_norm","indexer.k_norm"):
                weight(name,128 if name.startswith("indexer") else dim,dtype=0)
        else:
            channels = inner + 2*groups*state
            weight("attn_qkv_gate",n,channels+inner)
            weight("ssm_beta_alpha",n,2*dt)
            weight("ssm_conv1d",4,channels,dtype=0)
            weight("ssm_norm",inner//dt,dtype=0)
            add(f"blk.{il}.ssm_dt.bias",dt,dtype=0)
            add(f"blk.{il}.ssm_a",dt,dtype=0)
            weight("ssm_out",inner,n)
        if il == 1:
            weight("ple_key",n,4*n)
            weight("ple_value",n,n)
            for name in ("ple_norm_key","ple_norm_query","ple_norm_conv"):
                weight(name,n,4,dtype=0)
            weight("ple_conv1d",4,1,4*n,dtype=0)
        weight("ffn_gate_inp",n,ne,dtype=0)
        weight("ffn_gate_inp_shexp",n,dtype=0)
        for name in ("gate","up","down"):
            shape = (ff,n) if name=="down" else (n,ff)
            weight("ffn_"+name+"_exps",*shape,ne,dtype=2)
            weight("ffn_"+name+"_shexp",*shape)
    if strp_profile:
        profile = Path(strp_profile)
        pairs = struct.iter_unpack("<HH", profile.read_bytes()[24:24+40*256*4])
        orders = [[] for _ in range(layers)]
        for il, e in pairs:
            if il < layers and e < ne:
                orders[il].append(e)
        ranks = [[order.index(e) if e in order else e for e in range(ne)] for order in orders]
    else:
        print("aviso: sem perfil STRP; usando ordem identidade dos especialistas", file=sys.stderr)
        ranks = [list(range(ne)) for _ in range(layers)]
    directory.mkdir(exist_ok=True,parents=True)
    shard(directory/f"{mode}-00001-of-00002.gguf",meta,tensors,ranks)
    original_ple = directory/"full-bench-00002-of-00002.gguf"
    if mode == "full-mixed" and original_ple.is_file():
        target = directory/f"{mode}-00002-of-00002.gguf"
        if target.exists() and target.samefile(original_ple):
            return
        if not target.exists():
            os.link(original_ple,target)
            return
    shard(directory/f"{mode}-00002-of-00002.gguf",{"general.architecture":"qwen4exp","split.count":2,"split.no":1},
          [("per_layer_token_embd.weight",(n//16,ple_rows),20)],ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["mini","full-bench","full-mixed"],required=True)
    parser.add_argument("--output",type=Path,default=Path(".bench_cache"))
    parser.add_argument("--strp-profile",type=Path,default=os.environ.get("QWEN4_STRP_PROFILE") or None,
                        help="perfil STRP v1 opcional (arquivo qwen4_strp_ranks.bin)")
    options = parser.parse_args()
    generate(options.mode, options.output, options.strp_profile)
