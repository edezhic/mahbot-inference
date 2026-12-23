// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Common imports for model flow authors.

pub use crate::blocks::{
    BertEncoderLayerSpec, BertEncoderLayerStage, BertQkvStyle, LinearStage, LlamaDecoderSpec,
    ResidualAddStage, ResidualSaveStage, RmsNormStage, RopeTablesStage, SelfAttnPrefillSpec,
    SwiGluStage, llama_prefill_layer_composed,
};
pub use crate::context::FlowState;
pub use crate::{
    BuiltModel, CompileProfile, FlowStage, FlowValue, LayerStack, ModelFlow, WeightSource,
    WeightSourceExt,
};
// Downstream extension seam: implement `LayerStage` for a custom block and drop it into any flow via `ModelFlow::layer_stage` — no core `FlowStage` variant needed.
pub use crate::{FlowCtx, LayerStage, StageArtifacts};
