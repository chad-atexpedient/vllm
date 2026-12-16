"""Bonsai 2.5 27B (PrismML `qwen35` ternary) — vLLM model registration stub.

The `qwen35` architecture is Qwen3-Next-family hybrid attention: gated delta net
(linear) layers with a full-attention layer every 4th block (blocks 0-2 linear,
block 3 full, ..., 75% linear / 25% full), multi-section RoPE, native context
262,144. vLLM's Qwen3NextForCausalLM implements the same hybrid; this module
adapts it to the Bonsai tensor naming and config surface (see PRISM_PLAN.md).

Weights arrive via tools/prism_ternary_to_hf.py (ternary GGUF -> BF16 safetensors,
dequant verified element-exact against the PrismML fork's C implementation).

M2 checklist (do not mark complete until each is verified):
- [ ] fused `attn_qkv` split for linear layers (qkvz layout: fork's
      get_split_segments in llama-model.cpp — n_embd doubled for the Q gate)
- [ ] fused `attn_qkv` split for full-attention layers (n_embd doubled + 2*n_kv)
- [ ] multi-section RoPE (rope.dimension_sections = 4 values) mapping
- [ ] `attn_gate` handling (z gate) on linear layers
- [ ] config.json produced by the converter validated against the GGUF metadata
- [ ] generation parity vs the pod's llama.cpp on staircase 8k/16k tasks
"""
from __future__ import annotations

from vllm.config import VllmConfig
from vllm.model_executor.models.qwen3_next import (
    Qwen3NextForCausalLM,
    Qwen3NextSparseMoeBlock,
)


class Bonsai2p5ConfigMixin:
    """Config normalization from the converter's config.json to Qwen3Next fields.

    Converter output (from GGUF metadata):
      hidden_size 5120, num_hidden_layers 64, full_attention_interval 4,
      linear_num_value_heads 16, linear_key/value_head_dim 256,
      rope_theta 1e7, max_position_embeddings 262144, vocab_size 248320.
    """

    @classmethod
    def normalize(cls, config):
        config.layer_types = [
            "linear_attention" if i % 4 != 3 else "full_attention"
            for i in range(config.num_hidden_layers)
        ]
        config.hidden_act = config.__dict__.get("hidden_act", "gelu")
        return config


class Bonsai2p5ForCausalLM(Bonsai2p5ConfigMixin, Qwen3NextForCausalLM):
    """Bonsai 2.5 27B on the Qwen3Next hybrid attention engine."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        vllm_config.model_config.hf_config = Bonsai2p5ConfigMixin.normalize(
            vllm_config.model_config.hf_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def set_moe_parameters(self):
        """Bonsai 2.5 27B has dense FFNs everywhere; the base class asserts at
        least one Qwen3NextSparseMoeBlock (Qwen3-Next-80B is all-MoE)."""
        moe_layers = [
            layer.mlp.experts
            for layer in self.model.layers
            if isinstance(layer.mlp, Qwen3NextSparseMoeBlock)
        ]
        if not moe_layers:
            self.moe_layers = []
            return
        super().set_moe_parameters()


# Registration: vLLM resolves architectures through the static dict in
# vllm/model_executor/models/registry.py (_TEXT_GENERATION_MODELS). Add:
#   "Bonsai2p5ForCausalLM": ("bonsai_ternary", "Bonsai2p5ForCausalLM"),
# next to the Qwen3Next entry (line ~114) once M2 checklist items pass.
