// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Tensor handle flowing through layer stages — wraps internal HIR node id.

use mahbot_rlx_ir::{HirNodeId, Shape};

/// Output of a layer stage.
#[derive(Debug, Clone)]
pub struct FlowValue {
    pub(crate) id: HirNodeId,
    pub shape: Shape,
}

impl FlowValue {
    pub fn new(id: HirNodeId, shape: Shape) -> Self {
        Self { id, shape }
    }

    /// Tier-2 escape: read the internal HIR node id.
    pub fn hir_id(&self) -> HirNodeId {
        self.id
    }
}
