// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Configurable transformer encoder layer matching PyTorch `nn.TransformerEncoderLayer`.

use super::{FfnActivation, GeluFfnStage, VitSelfAttnSpec, VitSelfAttnStage};
use crate::layer::LayerStack;
use crate::stage::FlowStage;

/// Standard `nn.TransformerEncoder` per-layer weight prefix (`layers.{idx}`).
fn layer_prefix(idx: usize) -> String {
    format!("layers.{idx}")
}

/// Configurable `nn.TransformerEncoderLayer` block.
pub fn transformer_encoder_layer(
    layer_idx: usize,
    hidden_size: usize,
    num_heads: usize,
    eps: f32,
    norm_first: bool,
    act: FfnActivation,
) -> FlowStage {
    let lp = layer_prefix(layer_idx);

    let attn = FlowStage::VitSelfAttn(VitSelfAttnStage::new(VitSelfAttnSpec {
        qkv_weight: format!("{lp}.self_attn.in_proj_weight"),
        qkv_bias: format!("{lp}.self_attn.in_proj_bias"),
        out_weight: format!("{lp}.self_attn.out_proj.weight"),
        out_bias: format!("{lp}.self_attn.out_proj.bias"),
        hidden_size,
        num_heads,
        head_dim: hidden_size / num_heads,
    }));
    let ffn = FlowStage::GeluFfn(GeluFfnStage::with_activation(
        format!("{lp}.linear1.weight"),
        format!("{lp}.linear1.bias"),
        format!("{lp}.linear2.weight"),
        format!("{lp}.linear2.bias"),
        act,
    ));

    let (n1w, n1b) = (format!("{lp}.norm1.weight"), format!("{lp}.norm1.bias"));
    let (n2w, n2b) = (format!("{lp}.norm2.weight"), format!("{lp}.norm2.bias"));

    let stack = LayerStack::named(format!("layer{layer_idx}"));
    let stack = if norm_first {
        // pre-norm: x + attn(LN(x)); x + FFN(LN(x))
        stack
            .residual_save()
            .layer_norm(n1w, n1b, eps)
            .stage(attn)
            .residual_add()
            .residual_save()
            .layer_norm(n2w, n2b, eps)
            .stage(ffn)
            .residual_add()
    } else {
        // post-norm: LN(x + attn(x)); LN(x + FFN(x))
        stack
            .residual_save()
            .stage(attn)
            .residual_add()
            .layer_norm(n1w, n1b, eps)
            .residual_save()
            .stage(ffn)
            .residual_add()
            .layer_norm(n2w, n2b, eps)
    };
    stack.build()
}
