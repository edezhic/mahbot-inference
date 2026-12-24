// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! OpKinds this backend claims for legalization (`Backend::supported_ops`).

use mahbot_rlx_ir::OpKind;

pub const SUPPORTED_OPS: &[OpKind] = &[
    OpKind::Input,
    OpKind::Param,
    OpKind::Constant,
    OpKind::Activation,
    OpKind::Cast,
    OpKind::Quantize,
    OpKind::Dequantize,
    OpKind::RoundToFormat,
    OpKind::DoubleSingle,
    OpKind::Binary,
    OpKind::ElementwiseRegion,
    OpKind::BatchElementwiseRegion,
    OpKind::MatMul,
    OpKind::LayerNorm,
    OpKind::LayerNorm2d,
    OpKind::RmsNorm,
    OpKind::Attention,
    OpKind::Rope,
    OpKind::Reshape,
    OpKind::Transpose,
    OpKind::Narrow,
    OpKind::Concat,
    OpKind::KvAppend,
    OpKind::KvPack,
    OpKind::KvUnpack,
    OpKind::Expand,
    OpKind::Gather,
    OpKind::Reverse,
    OpKind::Reduce,
    OpKind::Softmax,
    OpKind::ArgMax,
    OpKind::Sample,
    OpKind::Conv,
    OpKind::ConvTranspose2d,
    OpKind::DequantMatMul,
    OpKind::ScaledMatMul,
    OpKind::ScaledQuantize,
    OpKind::ScaledQuantScale,
    OpKind::FusedSwiGLU,
    OpKind::FusedMatMulBiasAct,
    OpKind::FusedConvBiasAct,
    OpKind::FusedResidualLN,
    OpKind::FusedResidualRmsNorm,
    OpKind::GatedResidual,
    OpKind::Custom,
];

pub fn routes_to_cpu_host(op: &mahbot_rlx_ir::Op) -> bool {
    use mahbot_rlx_ir::Op;
    matches!(
        op,
        // The native low-precision / INT8 family (`scaled_lowp.wgsl`, `quant_i8.wgsl`) keeps this route as
        // a RESIDUAL, and listing it is load-bearing rather than conservative: those kernels address the
        // arena with absolute offsets, so their lowering arms are guarded by `arena_binds_whole_at_zero`,
        // and a failed guard falls through to the catch-all below. Drop them from this list and that
        // fall-through becomes a no-kernel panic.
        Op::ScaledMatMul { .. }
            | Op::ScaledQuantize { .. }
            | Op::ScaledQuantScale { .. }
            | Op::Quantize { .. }
            | Op::Dequantize { .. }
    )
}

pub const ABSOLUTE_OFFSET_KINDS: &[OpKind] = &[
    OpKind::Sample,
    OpKind::ScaledMatMul,
    OpKind::ScaledQuantize,
    OpKind::ScaledQuantScale,
    OpKind::Quantize,
    OpKind::Dequantize,
];

pub fn addresses_arena_by_absolute_offset(op: &mahbot_rlx_ir::Op) -> bool {
    ABSOLUTE_OFFSET_KINDS.contains(&op.kind())
}

/// Can the engine's generic host route (`Step::HostOp` → mahbot-rlx-cpu) run this op? The authority
/// is the CPU backend itself: mahbot-rlx-cpu **claims** the kind and has a real **thunk** for it
/// (`mahbot_rlx_cpu::SUPPORTED_OPS` minus `mahbot_rlx_cpu::NO_THUNK_ARM`). That is what closes the
/// route by default — an op the CPU cannot run is false here even if it was added to
/// [`ABSOLUTE_OFFSET_KINDS`], and the rule refuses it loudly instead of dispatching it to a silent
/// `Thunk::Nop` (which is what the catch-all thunk arm produces for a claimed-but-unthunked kind,
/// the failure mode `mahbot_rlx_cpu::NO_THUNK_ARM` names).
pub fn has_generic_cpu_route(kind: OpKind) -> bool {
    mahbot_rlx_cpu::SUPPORTED_OPS.contains(&kind) && !mahbot_rlx_cpu::NO_THUNK_ARM.contains(&kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_route_closure_covers_the_family() {
        for kind in ABSOLUTE_OFFSET_KINDS {
            assert!(
                mahbot_rlx_cpu::SUPPORTED_OPS.contains(kind),
                "{kind:?} is in the absolute-offset family but mahbot-rlx-cpu does not claim it — \
                 the rule would refuse it loudly; either the CPU route gains the kind, or the \
                 op is handled explicitly instead of being handed to this route"
            );
            assert!(
                !mahbot_rlx_cpu::NO_THUNK_ARM.contains(kind),
                "{kind:?} is in the absolute-offset family and mahbot-rlx-cpu claims it, but has no \
                 thunk arm for it (it expands it away) — Step::HostOp would write a zeroed \
                 output slot"
            );
        }
    }
}
