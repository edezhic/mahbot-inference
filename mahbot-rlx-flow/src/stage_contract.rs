// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Typed stage contracts — associated artifacts per layer (Slang-style associated types).

use std::sync::Arc;

use anyhow::Result;
use mahbot_rlx_ir::Shape;

use crate::context::FlowCtx;
use crate::value::FlowValue;

/// Outputs a layer stage may publish beyond the main hidden tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageArtifacts {
    pub hidden: Shape,
    pub side_outputs: Vec<(String, Shape)>,
}

impl StageArtifacts {
    pub fn hidden_only(shape: Shape) -> Self {
        Self {
            hidden: shape,
            side_outputs: Vec::new(),
        }
    }
}

/// Layer block with an explicit artifact contract (for new blocks and plugins).
pub trait LayerStage: Send + Sync {
    fn name(&self) -> &str;

    fn emit_layer(
        &self,
        ctx: &mut FlowCtx<'_>,
        input: FlowValue,
    ) -> Result<(FlowValue, StageArtifacts)>;
}

/// Type-erased [`LayerStage`] handle embedded in `FlowStage::Dynamic`.
#[derive(Clone)]
pub struct DynStage(pub Arc<dyn LayerStage>);

impl DynStage {
    pub fn new(stage: impl LayerStage + 'static) -> Self {
        Self(Arc::new(stage))
    }

    pub fn name(&self) -> &str {
        self.0.name()
    }
}

impl std::fmt::Debug for DynStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("DynStage").field(&self.0.name()).finish()
    }
}
