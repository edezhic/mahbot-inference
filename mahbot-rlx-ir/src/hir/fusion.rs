// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fusion policy for HIR → MIR lowering.

/// How HIR block ops lower to MIR.
///
/// Fusion is a first-class concern at the HIR layer: model builders
/// choose whether to express **intent** (`Fusable`) or emit **fused
/// MIR ops directly** (`Direct`).
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FusionPolicy {
    /// Lower to primitive chains the optimizer recognizes (`MatMul →
    /// Add → Silu`, shared-input matmul pairs, …). Fusion passes in
    /// `mahbot_rlx_fusion` collapse them to fused ops.
    #[default]
    Fusable,
    /// Lower straight to fused MIR ops (`FusedMatMulBiasAct`,
    /// `FusedSwiGLU`, `FusedResidualRmsNorm`, …). Passes still run for
    /// escape-hatch `HirOp::Mir` nodes and opportunistic cleanup.
    Direct,
}

impl FusionPolicy {
    pub fn is_direct(self) -> bool {
        matches!(self, Self::Direct)
    }
}
