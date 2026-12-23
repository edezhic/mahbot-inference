// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod bert_layer;
mod linear;
mod llama_layer;
mod residual;
mod rms_norm;
mod rope;
mod self_attn;
mod swiglu;

pub use bert_layer::{BertEncoderLayerSpec, BertEncoderLayerStage, BertQkvStyle};
pub use linear::LinearStage;
pub use llama_layer::{LlamaDecoderSpec, llama_prefill_layer_composed};
pub use residual::{ResidualAddStage, ResidualSaveStage};
pub use rms_norm::RmsNormStage;
pub use rope::RopeTablesStage;
pub use self_attn::{SelfAttnPrefillSpec, SelfAttnPrefillStage};
pub use swiglu::SwiGluStage;

use anyhow::Result;

use crate::context::FlowCtx;
use crate::value::FlowValue;

/// Internal trait for block emission.
pub(crate) trait BlockStage {
    fn emit(&self, ctx: &mut FlowCtx<'_>, input: FlowValue) -> Result<Option<FlowValue>>;
}
