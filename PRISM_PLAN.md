# vllm-prism: ternary Bonsai / CTRL support

Branch: `bonsai-ternary`, based on vLLM v0.35.0.

## Executive status — 2026-12-16

| Milestone | Status | Evidence |
|---|---|---|
| PTQ1_0 dequant | **Passed** | Element-exact vs PrismML fork C dequant on live model blocks; signed-wrap and GGUF-alignment bugs found and fixed |
| GGUF -> HF conversion | **Passed structurally** | 723 tensors, seven safetensors shards, 51 GB BF16; zero `blk.`-prefixed keys after rewrite |
| vLLM class registration | **Passed structurally** | `Bonsai2p5ForCausalLM` imports on vLLM 0.35.0; dense-FFN override added |
| vLLM server boot | **Passed** | Dynamic FP8, 16K model length, one L40S, 40,475 MiB VRAM, `/v1/models` 200 |
| Semantic parity | **Failed** | Arithmetic prompt expected `408`; completion was gibberish through the 80-token cap |
| Deployment readiness | **No** | Blocked until deterministic + staircase parity pass |

## Measured runtime results outside vLLM

Terrabeam + llama.cpp on one NVIDIA L40S (46 GB):

| Model / quant | Verified context ceiling | YaRN | KV | VRAM |
|---|---:|---:|---|---:|
| Bonsai 2.5 27B PTQ1_0 | 4,194,304 | x16 | q4_0 | 40.6 GB |
| CTRL-35B IQ1_M | 4,194,304 | x4 | q4_0 | 41.6 GB |
| CTRL-35B Q4_K_XL | 524,288 | native | q4_0 | 28.3 GB |

Staircase recall through 256K remained 90-100% for Bonsai 2.5 and 80-100%
for CTRL-35B; CTRL ledger-on recall improved the 256K endpoint from 80% to 90%
and calculation accuracy from 72.7% to 90.9%.

## Extracted format and architecture facts

### PTQ1_0 (GGML type 143)

- Group size 128.
- Block: 24-byte `qs` (five base-3 trits/byte), 2-byte `qh` (four
  trits/byte), fp16 scale `d`.
- Effective decode stages: 16-byte chunk, 8-byte chunk, then qh; trit-major.
- Value: `((((byte * 3^n) & 0xff) * 3) >> 8) - 1`, multiplied by `d`.
- Converter correctness depends on signed integer arithmetic and 32-byte GGUF
  data-section alignment; both produced real bugs during implementation and are
  now covered by the exact-match gate.

### PQ2_0 (GGML type 142)

- Group size 128.
- 32 bytes of 2-bit values plus fp16 scale.
- Little-endian 2-bit codes: `00=-1, 01=0, 10=+1, 11=+2`.

### Bonsai 2.5 `qwen35`

- 64 dense blocks, hidden size 5120, vocabulary 248,320.
- Native context 262,144; RoPE theta 1e7; sections `[11, 11, 10, 0]`.
- 75% gated-delta-net linear layers and 25% full-attention layers (every fourth
  layer full, dense-last pattern).
- Full attention: 24 query heads, four KV heads, head dimension 256, gated
  query output. GGUF full-layer Q is `[q|gate]`; K/V are separate.
- Linear attention: key dim 2048, value dim 6144, qkv dim 10240, separate
  6144-dimensional z gate; SSM state 128, 16 key groups, 48 value heads,
  convolution kernel four.

### CTRL `qwen4exp`

- 41 blocks, 256 experts / eight active, shared expert, recurrent-layer array,
  per-layer embeddings, one MTP layer, native context 1,048,576.
- A separate model implementation is required after Bonsai parity is achieved.

## Implementation state

### M1 — converter

Complete structurally:

- `tools/prism_ternary_to_hf.py`
- PTQ1_0 / PQ2_0 dequant
- GGUF parser that tolerates private type IDs
- sharded safetensors output + index
- tokenizer extracted from GGUF into HF files
- config generation
- full/linear attention tensor mapping and folding

### M2 — Bonsai vLLM model

Partially complete:

- `Bonsai2p5ForCausalLM` on the Qwen3Next engine
- dense-FFN handling (upstream class assumes MoE metadata)
- registry entry patched in the test venv
- server boots under dynamic FP8

Blocked on semantic parity. Highest-priority checks:

1. Validate every converted parameter name against the instantiated parameter
   inventory; fail on missing/unexpected keys rather than allowing a permissive
   load.
2. Revisit ordering in `in_proj_qkvz`, `in_proj_ba`, and full gated QKV.
3. Verify A-log transform/sign convention and gated-delta-net normalization.
4. Verify config values expected by vLLM vs names emitted by the converter.
5. Add layer-by-layer activation comparison against llama.cpp.

### M3 — parity and serving

Not complete:

- arithmetic smoke (`408`)
- 8K/16K staircase parity
- production FP8 artifact
- YaRN vLLM serving profile
- throughput/concurrency benchmark

No performance or deployment claim should be made until M3 parity passes.
