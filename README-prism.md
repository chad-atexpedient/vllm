# vllm-prism

Fork of [vLLM](https://github.com/vllm-project/vllm) adding support for
PrismML ternary models, beginning with **Bonsai 2.5 27B** (`qwen35`) and later
**CTRL-35B-A3B** (`qwen4exp`).

- Repository: <https://github.com/chad-atexpedient/vllm>
- Branch: `bonsai-ternary` (based on vLLM v0.35.0)
- Status date: 2026-12-16

## Current status

### What is verified

- `tools/prism_ternary_to_hf.py` converts PTQ1_0/PQ2_0 GGUF weights into
  Hugging Face safetensors.
- PTQ1_0 dequantization is **element-exact against the PrismML llama.cpp fork's
  C implementation** on live Bonsai 2.5 model bytes (0 sampled mismatches; full
  per-block ternary contract passed).
- The converter produced a 51 GB BF16 checkpoint: **723 tensors, 7 shards**.
- Tensor-layout mapping was implemented for:
  - full attention: fused gated Q + K + V -> `self_attn.qkv_proj`;
  - linear attention: `[q|k|v|z]` -> `in_proj_qkvz`;
  - `[b|a]` -> `in_proj_ba`;
  - `conv1d`, `A_log`, `dt_bias`, normalization, attention/MLP projections;
  - GGUF `blk.N.*` -> HF `model.layers.N.*`.
- `Bonsai2p5ForCausalLM` imports on vLLM 0.35.0 and handles Bonsai's dense FFNs
  (the upstream Qwen3Next class otherwise assumes at least one MoE layer).
- The converted model **boots under vLLM** with dynamic FP8 at `max_model_len=16384`
  on one NVIDIA L40S, using **40,475 MiB** of VRAM. `/v1/models` returns 200.

### What is not verified / not ready

The first completion did **not** pass semantic parity:

- Prompt: `What is 17% of 2400? Answer with just the number.`
- Expected: `408`
- Observed: an invalid/gibberish multilingual-token sequence through the
  80-token cap.

Therefore the fork is **experimental and not deployment-ready**. A successful
server boot is not a successful model port. The next gate is to locate the
remaining tensor/config mismatch and pass deterministic arithmetic plus the
same staircase tasks used against llama.cpp.

## Why this fork exists

Stock vLLM cannot load the released artifacts directly:

- Bonsai 2.5 ships GGUF/MLX, including ternary GGML types PTQ1_0 (143) and
  PQ2_0 (142). Stock tooling does not implement these packed kernels.
- CTRL-35B's BF16 safetensors are roughly 115 GB, larger than one 46 GB L40S,
  while its available GGUF quants are not a native vLLM serving format.
- CTRL's `qwen4exp` architecture adds 256-expert MoE, recurrent layers,
  per-layer embeddings, and MTP; it remains future work.

## Converter usage

```sh
python tools/prism_ternary_to_hf.py Ternary-Bonsai-2.5-27B-PTQ1_0.gguf \
  --out ./bonsai-2.5-hf --shard-gb 8

python tools/prism_ternary_to_hf.py MODEL.gguf --verify-only
python tools/prism_ternary_to_hf.py MODEL.gguf --check-shapes
```

## Next engineering gates

1. Compare mapped tensor names/shapes against the instantiated vLLM parameter
   inventory and identify the source of semantic corruption.
2. Add layer-by-layer activation parity against the PrismML llama.cpp fork on a
   deterministic one-token probe.
3. Pass `408` arithmetic smoke test.
4. Pass 8K/16K staircase answer parity.
5. Only then add the YaRN serving profile and make any performance claim.

See [`PRISM_PLAN.md`](PRISM_PLAN.md) for architecture details and measured context results.
