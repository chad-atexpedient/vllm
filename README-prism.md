# vllm-prism

Fork of [vLLM](https://github.com/vllm-project/vllm) adding support for
PrismML ternary models — **Bonsai 2.5 27B** (`qwen35` arch) and
**CTRL-35B-A3B** (`qwen4exp` arch) — including on a single NVIDIA L40S (46 GB)
with YaRN long-context profiles.

Branch: `bonsai-ternary` (from v0.35.0). See [`PRISM_PLAN.md`](PRISM_PLAN.md)
for the measured blockers, the extracted ternary dequant specs, and milestones.

## Why

Neither model runs on stock vLLM today (verified Dec 16, 2026 on a pit2 L40S pod):

- Bonsai 2.5 ships **GGUF-only** with ternary GGML types (PTQ1_0 = 143,
  PQ2_0 = 142) that stock llama.cpp and vLLM reject; the packings require the
  PrismML llama.cpp fork.
- CTRL-35B's BF16 safetensors are ~115 GB (over one L40S), its GGUF quants are
  llama.cpp-only, and `qwen4exp` (MoE 256 + recurrent layers + per-layer
  embeddings + MTP) has no upstream vLLM implementation.

## Status

- **M1 (done, verified):** `tools/prism_ternary_to_hf.py` converts ternary GGUF
  → BF16 safetensors. The PTQ1_0 dequant is verified **element-exact against
  the PrismML fork's C implementation** on live model bytes (0 mismatches,
  blk.0 and blk.63 tensors, full per-block ternary contract).
- **M2 (in progress):** `vllm/model_executor/models/bonsai_ternary.py`
  registers `Bonsai2p5ForCausalLM` on the Qwen3Next hybrid-attention engine
  (same 75% linear / 25% full pattern); fused-qkv splits, multi-section RoPE,
  and the registry entry are pending — see the checklist in that file.
- **M3 (planned):** FP8 checkpoint (~27 GB, fits one L40S), YaRN serving
  profile, generation-parity gate against llama.cpp.

## Usage (converter)

```sh
python tools/prism_ternary_to_hf.py Ternary-Bonsai-2.5-27B-PTQ1_0.gguf \
  --out ./bonsai-2.5-hf            # full conversion
python tools/prism_ternary_to_hf.py MODEL.gguf --verify-only   # dequant contract check
```

Benchmarks and measurement context: converted models are gated on answer parity
with the llama.cpp pod runs before any serving claim.
