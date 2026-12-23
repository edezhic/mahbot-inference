// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod attention_stage;
mod attn_mask;
mod bert_layer;
mod bind_decode;
mod cls_pool;
mod custom;
mod decode_rope_params;
mod dit_modulation;
mod embed;
mod embed_scale;
mod gather_decode_rope;
mod gather_from_input;
mod gather_last_token;
mod gdn_scan;
mod geglu;
mod gelu_ffn;
mod gemma_decode_layer;
mod gemma_kv_tap;
mod gemma_layer;
mod gemma_rms_norm;
mod kv_cache;
mod layer_norm;
mod layer_scale;
mod linear;
mod llama_decode_layer;
mod llama_decoder;
mod llama_kv_tap;
mod llama_layer;
mod lm_head;
mod logit_softcap;
mod mla_attn;
mod moe;
mod nomic_layer;
mod qwen3_decode_layer;
mod qwen3_decoder;
mod repeat;
mod residual;
mod rms_norm;
mod rope;
mod self_attn;
mod swiglu;
mod vision_layer;
mod vit_attn;

pub use attn_mask::{ATTN_MASK, AttnMaskStage};
pub use bert_layer::{BertEncoderLayerSpec, BertEncoderLayerStage, BertQkvStyle};
pub use bind_decode::BindDecodeInputsStage;
pub use cls_pool::ClsTokenPoolStage;
pub use custom::CustomStage;
pub use decode_rope_params::DecodeRopeParamsStage;
pub use dit_modulation::{AdaLayerNormStage, GatedResidualStage};
pub use embed::EmbedStage;
pub use embed_scale::EmbedScaleStage;
pub use gather_decode_rope::GatherDecodeRopeStage;
pub use gather_from_input::{GatherAddStage, GatherFromInputStage};
pub use gather_last_token::{GatherLastTokenStage, gather_rows_axis1};
pub use gdn_scan::GdnScanStage;
pub use geglu::GeGluStage;
pub use gelu_ffn::{FfnActivation, GeluFfnStage};
pub use gemma_decode_layer::{GemmaDecodeLayerSpec, GemmaDecodeLayerStage};
pub use gemma_kv_tap::GemmaKvTapStage;
pub use gemma_layer::{
    GemmaLayerStyle, gemma_moe_decode_layer_composed, gemma_moe_prefill_layer_composed,
    gemma_prefill_layer_composed,
};
pub use gemma_rms_norm::GemmaRmsNormStage;
pub use kv_cache::{
    NO_INPLACE_KV, append_kv_row, kv_append_can_alias, kv_spare_rows, with_kv_append_any_batch,
};
pub use layer_norm::LayerNormStage;
pub use layer_scale::LayerScaleStage;
pub use linear::LinearStage;
pub use llama_decode_layer::{LlamaDecodeLayerSpec, LlamaDecodeLayerStage};
pub use llama_decoder::{LlamaDecoderSpec, LlamaDecoderStage};
pub use llama_kv_tap::LlamaKvTapStage;
pub use llama_layer::{llama_prefill_layer_composed, llama_prefill_layer_fused};
pub use lm_head::LmHeadStage;
pub use logit_softcap::LogitSoftcapStage;
pub use mla_attn::{MlaAttnDecodeStage, MlaAttnPrefillSpec, MlaAttnPrefillStage};
pub use moe::{MoeFfnStage, Qwen3Moe};
pub use nomic_layer::{NomicEncoderLayerSpec, NomicEncoderLayerStage};
pub use qwen3_decode_layer::{Qwen3DecodeLayerSpec, Qwen3DecodeLayerStage};
pub use qwen3_decoder::{Qwen3DecoderSpec, Qwen3DecoderStage};
pub use repeat::RepeatStage;
pub use residual::{ResidualAddStage, ResidualSaveStage};
pub use rms_norm::RmsNormStage;
pub use rope::RopeTablesStage;
pub use self_attn::{HeadNormSpec, SelfAttnPrefillSpec, SelfAttnPrefillStage};
pub use swiglu::SwiGluStage;
pub use vision_layer::VisionSwiGluFfnStage;
pub use vit_attn::{VitSelfAttnSpec, VitSelfAttnStage};

use anyhow::Result;
use mahbot_rlx_ir::hir::{HirModule, HirNodeId, HirOp};

use crate::context::FlowCtx;
use crate::value::FlowValue;

pub(crate) fn find_input(hir: &HirModule, name: &str) -> Result<HirNodeId> {
    for node in hir.nodes() {
        if let HirOp::Input { name: n } = &node.op {
            if n == name {
                return Ok(node.id);
            }
        }
    }
    Err(anyhow::anyhow!("flow missing input: {name}"))
}

/// Internal trait for block emission.
pub(crate) trait BlockStage {
    fn emit(&self, ctx: &mut FlowCtx<'_>, input: FlowValue) -> Result<Option<FlowValue>>;
}
