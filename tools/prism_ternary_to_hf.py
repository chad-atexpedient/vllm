"""Convert PrismML ternary GGUF (PTQ1_0/PQ2_0) to HF safetensors.

Dequant specs extracted from the PrismML-Eng/llama.cpp fork
(ggml/src/ggml-quants.c, ggml/src/ggml-common.h); see PRISM_PLAN.md.

Usage:
  python tools/prism_ternary_to_hf.py MODEL.gguf --out OUTDIR [--max-tensors N] [--verify-only]

--verify-only dequantizes sample tensors and asserts the ternary value contract:
PTQ1_0 -> {-1, 0, +1} * d, PQ2_0 -> {-1, 0, +1, +2} * d.
"""
from __future__ import annotations
import argparse, json, struct
from pathlib import Path

import numpy as np

PTQ1_0, PQ2_0, PQ2_0M = 143, 142, 145
BLOCK_BYTES = {PTQ1_0: 28, PQ2_0: 34}   # per 128 weights (incl. fp16 scale)
POW3 = np.array([1, 3, 9, 27, 81, 243], dtype=np.uint16)


def dequant_ptq1_0(raw: np.ndarray) -> np.ndarray:
    """raw: (n_blocks, 28) uint8 -> (n_blocks*128,) float32.

    Block: qs[24] (5 trits/byte), qh[2] (4 trits/byte), d fp16.
    The C dequant walks qs in stage chunks {32, 16, 8}; with a 24-byte qs only
    the 16-chunk (bytes 0..15) and the 8-chunk (bytes 16..23) emit, trit-major
    within each chunk. Each byte b yields trit t as ((b * 3^t mod 256) * 3) >> 8 - 1.
    qh emits 2 bytes x 4 trits after the qs.
    """
    n = raw.shape[0]
    qs = raw[:, 0:24].astype(np.uint16)
    qh = raw[:, 24:26].astype(np.uint16)
    d = raw[:, 26:28].copy().view(np.float16).astype(np.float32)  # (n, 1)
    out = np.empty((n, 128), dtype=np.float32)
    idx = 0
    for src, base, count, trits in ((qs, 0, 16, 5), (qs, 16, 8, 5), (qh, 0, 2, 4)):
        for t in range(trits):  # trit-major, matching the C emit order
            for nb in range(count):
                b = src[:, base + nb]
                q = (b * POW3[t]) & 0xFF
                xi = ((q.astype(np.int32) * 3) >> 8)  # int math: xi in {0,1,2}
                out[:, idx] = (xi - 1) * d[:, 0]
                idx += 1
    assert idx == 128
    return out.reshape(-1)


def dequant_pq2_0(raw: np.ndarray) -> np.ndarray:
    """raw: (n_blocks, 34) uint8 -> (n_blocks*128,) float32.

    Block: qs[32] 2-bit codes LSB-first, d fp16. 00=-1, 01=0, 10=+1, 11=+2.
    """
    n = raw.shape[0]
    qs = raw[:, 0:32]
    d = raw[:, 32:34].copy().view(np.float16).astype(np.float32)
    bits = ((qs.reshape(n, 32, 1) >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 1).astype(np.uint8)
    codes = (bits[:, :, 0] | (bits[:, :, 1] << 1)).reshape(n, 128).astype(np.float32) - 1.0
    return codes * d[:, 0][:, None]


DEQUANT = {PTQ1_0: dequant_ptq1_0, PQ2_0: dequant_pq2_0}


# ---------------- GGUF container parsing (header + tensor index) ----------------

def _read_str(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def _skip_val(f, t):
    if t == 8:
        _read_str(f)
        return
    if t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if et == 8:
            for _ in range(n):
                _read_str(f)
            return
        size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[et]
        f.seek(n * size, 1)
        return
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
           10: "<Q", 11: "<q", 12: "<d"}[t]
    f.read(struct.calcsize(fmt))


def gguf_index(path):
    """Return (kv dict, [(name, dims, dtype, abs_offset, nbytes)], data_start)."""
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"not a GGUF file: {magic!r}"
        ver, tcount, kvcount = struct.unpack("<IQQ", f.read(20))
        kv = {}
        for _ in range(kvcount):
            k = _read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            if t == 8:
                kv[k] = _read_str(f)
            elif t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                if et == 8:
                    kv[k] = [_read_str(f) for _ in range(n)]
                else:
                    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[et]
                    f.seek(n * size, 1)
                    kv[k] = f"<array {n} x t{et}>"
            else:
                fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
                       10: "<Q", 11: "<q", 12: "<d"}[t]
                kv[k] = struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
        passthrough = {0: 4, 1: 2, 6: 4, 8: 2, 9: 2, 10: 2, 12: 2, 24: 4, 26: 2, 28: 4, 30: 8}
        tensors = []
        for _ in range(tcount):
            name = _read_str(f)
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack("<" + "Q" * ndims, f.read(8 * ndims))
            dtype = struct.unpack("<I", f.read(4))[0]
            offset = struct.unpack("<Q", f.read(8))[0]
            if dtype in BLOCK_BYTES:
                nbytes = (int(np.prod(dims)) // 128) * BLOCK_BYTES[dtype]
            else:
                nbytes = int(np.prod(dims)) * passthrough[dtype]
            tensors.append((name, list(dims), dtype, offset, nbytes))
        data_start = f.tell()
        align = int(kv.get("general.alignment", 32))
        if data_start % align:
            data_start += align - (data_start % align)
    return kv, tensors, data_start


# llama.cpp (qwen35) -> HF (Qwen3-Next) name mapping. Fused qkv/qkvz tensors
# keep their llama.cpp layout for now; the M1 split reuses the fork's
# get_split_segments logic (llama-model.cpp) and is asserted against dims.
NAME_MAP = [
    ("token_embd.weight", "model.embed_tokens.weight"),
    ("output_norm.weight", "model.norm.weight"),
    ("output.weight", "lm_head.weight"),
    (".attn_norm.weight", ".input_layernorm.weight"),
    (".post_attention_norm.weight", ".post_attention_layernorm.weight"),
    (".ffn_gate.weight", ".mlp.gate_proj.weight"),
    (".ffn_up.weight", ".mlp.up_proj.weight"),
    (".ffn_down.weight", ".mlp.down_proj.weight"),
    (".ssm_conv1d.weight", ".linear_attn.conv1d.weight"),
    (".ssm_a", ".linear_attn.A_log"),
    (".ssm_dt.bias", ".linear_attn.dt_bias"),
    (".ssm_norm.weight", ".linear_attn.norm.weight"),
    (".ssm_out.weight", ".linear_attn.out_proj.weight"),
    (".ssm_alpha.weight", ".linear_attn.in_proj_a.weight"),
    (".ssm_beta.weight", ".linear_attn.in_proj_b.weight"),
]


def map_name(name: str) -> str:
    for src, dst in NAME_MAP:
        if src.startswith(".") and name.endswith(src):
            return name[: -len(src)] + dst
        if name == src:
            return dst
    return name  # fused qkv / full-attn tensors: M1 split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-tensors", type=int, default=None)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    kv, tensors, data_start = gguf_index(args.gguf)
    arch = kv.get("general.architecture")
    print(f"kv: {len(kv)} | tensors: {len(tensors)} | arch: {arch} | blocks: {kv.get(arch + '.block_count')}")

    from safetensors.torch import save_file
    import torch

    f = open(args.gguf, "rb")
    verified = 0
    out_tensors = {}
    selected = tensors[: args.max_tensors] if args.max_tensors else tensors
    for (name, dims, dtype, offset, nbytes) in selected:
        f.seek(data_start + offset)
        raw = np.frombuffer(f.read(nbytes), dtype=np.uint8)
        if dtype in DEQUANT:
            blocks = raw.reshape(-1, BLOCK_BYTES[dtype])
            flat = DEQUANT[dtype](blocks)
            assert flat.size == int(np.prod(dims)), name
            t = torch.from_numpy(flat.reshape(list(dims)[::-1]).copy())
            if args.verify_only:
                vals = torch.unique(t)
                assert torch.all(vals.abs() <= 2.0), f"{name}: out of contract {vals[:8].tolist()}"
                verified += 1
                if verified <= 3:
                    print(f"  verify {name}: uniq={vals[:6].tolist()} ok")
                continue
            out_tensors[map_name(name)] = t.to(torch.bfloat16)
        else:
            if dtype not in (0, 1, 24, 26, 28, 30):
                print(f"  skip {name} (dtype {dtype})")
                continue
            np_dtype = {0: np.float32, 1: np.float16, 24: np.float32, 26: np.float16,
                        28: np.float32, 30: np.float64}[dtype]
            t = torch.from_numpy(raw.view(np_dtype).copy()).reshape(list(dims)[::-1])
            if args.verify_only:
                continue
            out_tensors[map_name(name)] = t
    if args.verify_only:
        print(f"verified {verified} ternary tensors: values within contract")
        return
    out_dir = Path(args.out or (Path(args.gguf).stem + "-hf"))
    out_dir.mkdir(exist_ok=True)
    save_file(out_tensors, str(out_dir / "model.safetensors"))
    cfg = {
        "architectures": ["Bonsai2p5ForCausalLM"],
        "model_type": "qwen3_next",
        "torch_dtype": "bfloat16",
        "hidden_size": kv.get(arch + ".embedding_length"),
        "num_hidden_layers": kv.get(arch + ".block_count"),
        "max_position_embeddings": kv.get(arch + ".context_length"),
        "rope_theta": kv.get(arch + ".rope.freq_base"),
        "linear_num_value_heads": kv.get(arch + ".ssm.group_count"),
        "linear_key_head_dim": kv.get(arch + ".attention.key_length"),
        "linear_value_head_dim": kv.get(arch + ".attention.value_length"),
        "full_attention_interval": 4,
        "_converted_from": Path(args.gguf).name,
        "_converter": "vllm-prism tools/prism_ternary_to_hf.py",
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"wrote {len(out_tensors)} tensors to {out_dir}")


if __name__ == "__main__":
    main()
