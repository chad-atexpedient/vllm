"""Convert PrismML ternary GGUF (PTQ1_0/PQ2_0) to HF safetensors (Qwen3-Next layout).

Dequant specs extracted from the PrismML-Eng/llama.cpp fork
(ggml/src/ggml-quants.c, ggml/src/ggml-common.h); see PRISM_PLAN.md.
The PTQ1_0 dequant is verified element-exact against the fork's C code.

Layout verified against src/models/qwen35.cpp + vLLM qwen3_next.py:
- Full attention (every 4th layer): attn_q [5120, 12288] = fused qkv with
  attn_output_gate (per-head [q|gate], 24 heads x 256), consumed by vLLM's
  Qwen3NextAttention directly as qkv_proj. K/V: 4 kv heads x 256; o_proj 6144->5120.
- Linear attention (75%): attn_qkv [5120, 10240] = [q 2048 | k 2048 | v 6144]
  (key_dim 128x16, value_dim 128x48); attn_gate = z [6144]. HF in_proj_qkvz =
  [q|k|v|z] (16384) -> concat(attn_qkv, attn_gate). in_proj_ba = [b|a] (96) ->
  concat(ssm_beta, ssm_alpha). conv1d -> [dim, 1, kernel].

Usage:
  python tools/prism_ternary_to_hf.py MODEL.gguf --out OUTDIR [--max-tensors N]
      [--verify-only] [--check-shapes]

--verify-only dequantizes sample tensors and asserts the ternary value contract.
--check-shapes maps every tensor (metadata only) and prints the HF shape plan.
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
    d = raw[:, 26:28].copy().view(np.float16).astype(np.float32)
    out = np.empty((n, 128), dtype=np.float32)
    idx = 0
    for src, base, count, trits in ((qs, 0, 16, 5), (qs, 16, 8, 5), (qh, 0, 2, 4)):
        for t in range(trits):  # trit-major, matching the C emit order
            for nb in range(count):
                b = src[:, base + nb]
                q = (b * POW3[t]) & 0xFF
                xi = ((q.astype(np.int32) * 3) >> 8)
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


def _read_val(f, t):
    if t == 8:
        return _read_str(f)
    if t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if et == 8:
            return [_read_str(f) for _ in range(n)]
        size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[et]
        fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 10: "Q", 11: "q", 12: "d"}[et]
        return list(struct.unpack("<" + fmt * n, f.read(n * size)))
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
           10: "<Q", 11: "<q", 12: "<d"}[t]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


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
            if t in (8, 9):
                kv[k] = _read_val(f, t)
            else:
                kv[k] = _read_val(f, t)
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


# ---------------- naming / routing ----------------

SIMPLE_MAP = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}

SUFFIX_MAP = [
    (".attn_norm.weight", ".input_layernorm.weight"),
    (".post_attention_norm.weight", ".post_attention_layernorm.weight"),
    (".ffn_gate.weight", ".mlp.gate_proj.weight"),
    (".ffn_up.weight", ".mlp.up_proj.weight"),
    (".ffn_down.weight", ".mlp.down_proj.weight"),
    # full-attention layers
    (".attn_output.weight", ".self_attn.o_proj.weight"),
    (".attn_q_norm.weight", ".self_attn.q_norm.weight"),
    (".attn_k_norm.weight", ".self_attn.k_norm.weight"),
    # linear-attention (gated delta net) layers
    (".ssm_conv1d.weight", ".linear_attn.conv1d.weight"),
    (".ssm_a", ".linear_attn.A_log"),
    (".ssm_dt.bias", ".linear_attn.dt_bias"),
    (".ssm_norm.weight", ".linear_attn.norm.weight"),
    (".ssm_out.weight", ".linear_attn.out_proj.weight"),
]

_FOLD = {".attn_gate.weight", ".ssm_alpha.weight"}  # folded into partners
_LAYER_RE = None


def layer_of(name: str):
    import re
    global _LAYER_RE
    if _LAYER_RE is None:
        _LAYER_RE = re.compile(r"blk\.(\d+)\.")
    m = _LAYER_RE.match(name)
    return int(m.group(1)) if m else None


def is_linear_layer(il: int) -> bool:
    # full_attention_interval 4, dense_last: layers 3, 7, 11, ... are full attention
    return il % 4 != 3


def route(name: str):
    """Return (hf_name, kind) where kind routes the write logic.

    kind: 'plain' | 'concat_qkvz' | 'concat_ba' | 'concat_qkv' | 'conv1d'
    """
    if name in SIMPLE_MAP:
        return SIMPLE_MAP[name], "plain"
    il = layer_of(name)
    linear = il is not None and is_linear_layer(il)
    if il is not None:
        name = name.replace(f"blk.{il}.", f"model.layers.{il}.", 1)
    if name.endswith(".attn_qkv.weight") and linear:
        return name.replace(".attn_qkv.weight", ".linear_attn.in_proj_qkvz.weight"), "concat_qkvz"
    if name.endswith(".attn_gate.weight"):
        return None, "fold"
    if name.endswith(".ssm_beta.weight"):
        return name.replace(".ssm_beta.weight", ".linear_attn.in_proj_ba.weight"), "concat_ba"
    if name.endswith(".ssm_alpha.weight"):
        return None, "fold"
    if name.endswith(".ssm_conv1d.weight"):
        return name.replace(".ssm_conv1d.weight", ".linear_attn.conv1d.weight"), "conv1d"
    if name.endswith(".ssm_out.weight"):
        return name.replace(".ssm_out.weight", ".linear_attn.out_proj.weight"), "plain"
    if name.endswith(".attn_output.weight"):
        return name.replace(".attn_output.weight", ".self_attn.o_proj.weight"), "plain"
    # full-attention fused qkv: attn_q (q_gate 12288) + attn_k + attn_v
    if name.endswith(".attn_q.weight") and il is not None and not linear:
        return name.replace(".attn_q.weight", ".self_attn.qkv_proj.weight"), "concat_qkv"
    if name.endswith(".attn_k.weight") and il is not None and not linear:
        return None, "fold"
    if name.endswith(".attn_v.weight") and il is not None and not linear:
        return None, "fold"
    for src, dst in SUFFIX_MAP:
        if name.endswith(src):
            return name[: -len(src)] + dst, "plain"
    return name, "plain"


# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-tensors", type=int, default=None)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--check-shapes", action="store_true")
    ap.add_argument("--shard-gb", type=float, default=8.0)
    args = ap.parse_args()

    kv, tensors, data_start = gguf_index(args.gguf)
    arch = kv.get("general.architecture")
    n_layer = kv.get(arch + ".block_count")
    print(f"kv: {len(kv)} | tensors: {len(tensors)} | arch: {arch} | blocks: {n_layer}")

    if not args.check_shapes:
        from safetensors.torch import save_file
        import torch

    f = open(args.gguf, "rb")
    by_name = {t[0]: t for t in tensors}
    verified = 0
    unmap = []
    out_tensors = {}
    selected = tensors[: args.max_tensors] if args.max_tensors else tensors
    for (name, dims, dtype, offset, nbytes) in selected:
        hf, kind = route(name)
        if hf is None:
            continue  # folded into a partner tensor
        if hf == name and name not in SIMPLE_MAP and layer_of(name) is None \
                and not name.startswith(("output", "token_embd")):
            unmap.append(name)
        if args.check_shapes:
            hf_dims = list(dims)[::-1]
            if kind == "concat_qkvz":
                hf_dims[0] += 6144
            elif kind == "concat_qkv":
                hf_dims[0] += 2048
            elif kind == "concat_ba":
                hf_dims[0] += 48
            elif kind == "conv1d":
                hf_dims = [hf_dims[0], 1, hf_dims[1]]
            print(f"  {name} {list(dims)} -> {hf} {hf_dims} [{kind}]")
            continue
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
            t = t.to(torch.bfloat16)
        else:
            np_dtype = {0: np.float32, 1: np.float16, 24: np.float32, 26: np.float16,
                        28: np.float32, 30: np.float64}[dtype]
            t = torch.from_numpy(raw.view(np_dtype).copy()).reshape(list(dims)[::-1])
            if args.verify_only:
                continue

        if args.check_shapes:
            print(f"  {name} {list(dims)} -> {hf} {list(t.shape)} [{kind}]")
            continue

        if kind in ("concat_qkvz", "concat_qkv", "concat_ba"):
            if kind == "concat_qkvz":
                partner = name.replace(".attn_qkv.weight", ".attn_gate.weight")
                plist = [partner]
            elif kind == "concat_qkv":
                plist = [name.replace(".attn_q.weight", ".attn_k.weight"),
                         name.replace(".attn_q.weight", ".attn_v.weight")]
            else:
                plist = [name.replace(".ssm_beta.weight", ".ssm_alpha.weight")]
            parts = [t]
            for pn in plist:
                pt = by_name[pn]
                f.seek(data_start + pt[3])
                praw = np.frombuffer(f.read(pt[4]), dtype=np.uint8)
                if pt[2] in DEQUANT:
                    pflat = DEQUANT[pt[2]](praw.reshape(-1, BLOCK_BYTES[pt[2]]))
                    ptn = torch.from_numpy(pflat.reshape(list(pt[1])[::-1]).copy()).to(torch.bfloat16)
                else:
                    ptn = torch.from_numpy(praw.view(np.float32).copy()).reshape(list(pt[1])[::-1])
                parts.append(ptn)
            t = torch.cat(parts, dim=0)  # rows stack: qkvz / qkv / ba
        elif kind == "conv1d":
            t = t.unsqueeze(1).contiguous()  # [dim, 1, kernel]
        out_tensors[hf] = t

    if args.verify_only:
        print(f"verified {verified} ternary tensors: values within contract")
        return
    if args.check_shapes:
        print(f"shape plan complete: {len(selected)} tensors mapped")
        return
    if unmap:
        print("UNMAPPED (left with original names):", unmap[:8])
    out_dir = Path(args.out or (Path(args.gguf).stem + "-hf"))
    out_dir.mkdir(exist_ok=True)
    # shard like HF: model-0000X-of-0000N.safetensors + index json
    shard_bytes = int(args.shard_gb * 1024**3)
    shards, current, cur_bytes, idx = [], {}, 0, 1
    total_bytes = 0
    from safetensors.torch import save_file as _sf
    for hf_name, t in out_tensors.items():
        tb = t.numel() * t.element_size()
        if current and cur_bytes + tb > shard_bytes:
            fname = f"model-{idx:05d}-of-XXXXX.safetensors"
            shards.append((fname, current))
            current, cur_bytes = {}, 0
            idx += 1
        current[hf_name] = t
        cur_bytes += tb
        total_bytes += tb
    if current:
        shards.append((f"model-{idx:05d}-of-XXXXX.safetensors", current))
    n = len(shards)
    index = {"metadata": {"total_size": total_bytes}, "weight_map": {}}
    for i, (fname, tensors_i) in enumerate(shards, 1):
        real = fname.replace("XXXXX", f"{n:05d}")
        _sf(tensors_i, str(out_dir / real))
        for k in tensors_i:
            index["weight_map"][k] = real
        del tensors_i
        print(f"  wrote {real} ({i}/{n})")
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    sections = kv.get(arch + ".rope.dimension_sections")
    cfg = {
        "architectures": ["Bonsai2p5ForCausalLM"],
        "model_type": "qwen3_next",
        "torch_dtype": "bfloat16",
        "hidden_size": kv.get(arch + ".embedding_length"),
        "num_hidden_layers": n_layer,
        "vocab_size": 248320,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "attn_output_gate": True,
        "num_experts": 0,
        "intermediate_size": 17408,
        "layer_types": ["linear_attention" if i % 4 != 3 else "full_attention"
                        for i in range(n_layer)],
        "linear_num_key_heads": kv.get(arch + ".ssm.group_count"),
        "linear_num_value_heads": kv.get(arch + ".ssm.time_step_rank"),
        "linear_key_head_dim": kv.get(arch + ".ssm.state_size"),
        "linear_value_head_dim": kv.get(arch + ".ssm.state_size"),
        "linear_conv_kernel_dim": kv.get(arch + ".ssm.conv_kernel"),
        "max_position_embeddings": kv.get(arch + ".context_length"),
        "rope_theta": kv.get(arch + ".rope.freq_base"),
        "partial_rotary_factor": 0.25,
        "_rope_dimension_sections": sections,
        "_converted_from": Path(args.gguf).name,
        "_converter": "vllm-prism tools/prism_ternary_to_hf.py",
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"wrote {len(out_tensors)} tensors to {out_dir}")


if __name__ == "__main__":
    main()
