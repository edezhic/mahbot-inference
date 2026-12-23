// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! LLaMA-style prefill layer composed from small blocks.

use mahbot_rlx_ir::RopeStyle;

use super::SelfAttnPrefillSpec;
use crate::layer::LayerStack;
use crate::stage::FlowStage;

/// Configuration of a LLaMA-style decoder layer.
#[derive(Debug, Clone)]
pub struct LlamaDecoderSpec {
    pub num_heads: usize,
    pub head_dim: usize,
    /// Leading per-head dims that get rotary-rotated (`head_dim` for plain RoPE; smaller for Phi-3 partial RoPE).
    pub n_rot: usize,
    pub num_kv_heads: usize,
    pub eps: f32,
    /// RoPE pairing flavor (GGUF Llama → [`mahbot_rlx_ir::RopeStyle::GptJ`]).
    pub rope_style: RopeStyle,
}

/// Composed from small blocks — swap individual stages in recipes without touching IR.
pub fn llama_prefill_layer_composed(layer_idx: usize, spec: LlamaDecoderSpec) -> FlowStage {
    let prefix = format!("model.layers.{layer_idx}");
    LayerStack::named(format!("layer{layer_idx}"))
        .residual_save()
        .rms_norm(format!("{prefix}.input_layernorm.weight"), spec.eps)
        .self_attn_prefill(
            SelfAttnPrefillSpec::hf_layer(
                &prefix,
                spec.num_heads,
                spec.head_dim,
                spec.num_kv_heads,
            )
            .with_n_rot(spec.n_rot)
            // Match the (style-aware) decode path so GGUF-Llama prefill rotates GPT-J-style, not NeoX.
            .with_rope_style(spec.rope_style),
        )
        .linear(format!("{prefix}.self_attn.o_proj.weight"), true)
        .residual_add()
        .residual_save()
        .rms_norm(
            format!("{prefix}.post_attention_layernorm.weight"),
            spec.eps,
        )
        // `SwiGluStage::hf_mlp` appends `.gate_proj`/`.up_proj`/`.down_proj` to the prefix as-is, so the HF `.mlp.` infix must be included here.
        .swiglu_hf_mlp(format!("{prefix}.mlp"))
        .residual_add()
        .build()
}
