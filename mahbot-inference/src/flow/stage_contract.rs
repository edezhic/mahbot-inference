// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Layer stage contract — the extension seam for model-specific stages.

use std::sync::Arc;

use anyhow::Result;

use crate::flow::context::FlowCtx;
use crate::flow::value::FlowValue;

/// Layer stage that transforms the primary hidden tensor.
pub trait LayerStage: Send + Sync {
    fn emit_layer(&self, ctx: &mut FlowCtx<'_>, input: FlowValue) -> Result<FlowValue>;
}

/// Type-erased [`LayerStage`] handle stored by [`crate::flow::ModelFlow`].
#[derive(Clone)]
pub struct DynStage(pub Arc<dyn LayerStage>);

impl DynStage {
    pub fn new(stage: impl LayerStage + 'static) -> Self {
        Self(Arc::new(stage))
    }
}
