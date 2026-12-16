# vllm-prism: ternary Bonsai/CTRL support for vLLM

Branch: `bonsai-ternary` (from vLLM v0.35.0). Goal: serve PrismML ternary models
(Bonsai 2.5 27B, CTRL-35B-A3B) on vLLM, including on a single L40S, with YaRN
long-context profiles.

## Why (measured Dec 16, 2026)

Stock vLLM cannot load either model (verified on the pit2 GPU pod):

| Blocker | Evidence |
|---|---|
| Bonsai 2.5 GGUF types 142/143 unknown | `ggml type 143 not in [0,44)` from stock llama.cpp b13002; vLLM GGUF loader reads the same container |
| No HF unpacked release for 2.5 | prism-ml publishes GGUF/MLX only; older models have community unpacks |
| CTRL-35B BF16 ~115 GB | exceeds one L40S (46 GB); GGUF quants are llama.cpp-only formats |
| CTRL arch `qwen4exp` | MoE(256, 8 used) + recurrent layers + per-layer embeddings + MTP — no upstream vLLM arch |

## What the PrismML fork gave us (extracted, verified against source)

- `GGML_TYPE_PTQ1_0 = 143` ("Prism-private ternary, group 128"): block = 24 B qs
  (5 trits/byte, TQ1_0 base-3 trick) + 2 B qh (4 trits/byte) + fp16 scale per 128
  weights. Decode order: stage chunks {32, 16, 8} over qs (24 B -> chunks of 16
  then 8 actually emit; trit-major within a chunk), then qh. Value = `(byte * 3^n
  mod 256) * 3 >> 8 - 1` scaled by `d`.
- `GGML_TYPE_PQ2_0 = 142`: 2-bit codes little-endian per byte, `00=-1, 01=0, 10=+1, 11=+2`,
  fp16 scale per 128 weights.
- `qwen35` arch = Qwen3-Next family: gated delta net (ssm conv 4, state 128,
  groups 16, inner 6144, dt rank 48) + full attention layers, pattern
  "every 4th layer dense" (`set_recr_pattern(4, dense_first=false)`; blocks 0-2
  linear, block 3 full, ...). Multi-section RoPE (`rope.dimension_sections`),
  freq_base 1e7, native context 262,144.
- `qwen4exp` arch (CTRL-35B-A3B): 41 blocks, 256 experts / 8 used + shared FFN,
  explicit `attention.recurrent_layers` bool array, per-layer input embeddings
  (PLE, 128), 1 MTP (nextn) layer, native context 1,048,576.

## Milestones

- **M1 — weights converter** (`tools/prism_ternary_to_hf.py`): PTQ1_0/PQ2_0/Q2_0
  GGUF -> BF16 safetensors in Qwen3-Next-compatible layout + `config.json`.
  Dequant implemented from the extracted specs above; verify mode dequantizes
  sample tensors and asserts values in {-1,0,1} x d (PTQ1_0) / {-1..2} x d (PQ2_0).
- **M2 — arch registration**: `Bonsai2p5ForCausalLM` subclassing
  `Qwen3NextForCausalLM` (same hybrid, different tensor naming/fused-qkv split and
  multi-section RoPE). CTRL `Qwen4ExpForCausalLM` starts from Qwen3-Next-MoE +
  PLE + MTP add-ons.
- **M3 — serving profile**: FP8 checkpoint (Bonsai 2.5 unpacked BF16 ~54 GB does
  not fit one L40S; FP8 ~27 GB does), YaRN defaults, docs, accuracy parity gate
  against the pod's llama.cpp answers (staircase tasks as the test set).

## Non-goals / notes

- No fork of llama.cpp needed — it already works there (PrismML fork for ternary
  kernels; official builds for Q2_0 >= b11556).
- vLLM prefix caching + continuous batching are the reason for this port
  (multi-user serving), not single-user throughput: measured llama.cpp prefill
  ~255 tok/s at 1M context on one L40S; vLLM value-add is concurrency + the
  OpenAI server surface.
