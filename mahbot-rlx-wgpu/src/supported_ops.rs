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
    OpKind::Binary,
    OpKind::Compare,
    OpKind::Where,
    OpKind::Fma,
    OpKind::ElementwiseRegion,
    OpKind::TransformRegion,
    OpKind::BatchElementwiseRegion,
    OpKind::MatMul,
    OpKind::DotGeneral,
    OpKind::LayerNorm,
    OpKind::LayerNorm2d,
    OpKind::GroupNorm,
    OpKind::ResizeNearest2x,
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
    OpKind::ArgMin,
    OpKind::Cumsum,
    OpKind::CumProd,
    OpKind::CumMax,
    OpKind::TopK,
    OpKind::Sample,
    OpKind::Conv,
    OpKind::Im2Col,
    OpKind::Pool,
    OpKind::GroupedMatMul,
    OpKind::DequantGroupedMatMul,
    OpKind::DequantGroupedMatMulMlx,
    OpKind::DequantMoEWeights,
    OpKind::ScatterAdd,
    OpKind::ScatterNd,
    OpKind::ScatterElements,
    OpKind::GatherNd,
    OpKind::GatherElements,
    OpKind::SelectiveScan,
    OpKind::Lstm,
    OpKind::Gru,
    OpKind::Rnn,
    OpKind::Mamba2,
    OpKind::GatedDeltaNet,
    OpKind::ConvTranspose2d,
    OpKind::Conv3d,
    OpKind::ConvTranspose3d,
    OpKind::DequantMatMul,
    OpKind::FusedMatMulBiasAct,
    OpKind::FusedResidualLN,
    OpKind::FusedResidualRmsNorm,
    OpKind::AdaLayerNorm,
    OpKind::GatedResidual,
    OpKind::FusedSwiGLU,
    OpKind::FusedAttentionBlock,
    OpKind::FusedTransformerLayer,
    OpKind::Fft,
    // Fixed-point `Op::FftQ`, host fallback.
    OpKind::FftQ,
    // Op::Scan (arbitrary-body recurrence) via readback host fallback — compile the body once, loop it
    // on the CPU against an arena readback.
    OpKind::Scan,
    OpKind::LogMel,
    OpKind::WelchPeaks,
    OpKind::Custom,
    OpKind::RngNormal,
    OpKind::RngUniform,
    OpKind::AxialRope2d,
    OpKind::BatchNormInference,
    OpKind::ScaledMatMul,
    OpKind::ScaledQuantize,
    OpKind::ScaledQuantScale,
    OpKind::RoundToFormat,
    OpKind::DoubleSingle,
    OpKind::Quantize,
    OpKind::Dequantize,
    OpKind::ComplexNormSq,
    OpKind::Conjugate,
    OpKind::FftButterflyStage,
    OpKind::FusedConvBiasAct,
    OpKind::CustomFn,
    OpKind::If,
    OpKind::While,
];

pub fn routes_to_cpu_host(op: &mahbot_rlx_ir::Op) -> bool {
    use mahbot_rlx_ir::Op;
    matches!(
        op,
        Op::BatchNormInference { .. }
            // The native low-precision / INT8 family (`scaled_lowp.wgsl`, `quant_i8.wgsl`) keeps this route as
            // a RESIDUAL, and listing it is load-bearing rather than conservative: those kernels address the
            // arena with absolute offsets, so their lowering arms are guarded by `arena_binds_whole_at_zero`,
            // and a failed guard falls through to the catch-all below. Drop them from this list and that
            // fall-through becomes a no-kernel panic.
            | Op::ScaledMatMul { .. }
            | Op::ScaledQuantize { .. }
            | Op::ScaledQuantScale { .. }
            | Op::Quantize { .. }
            | Op::Dequantize { .. }
            | Op::CustomFn { .. }
    )
}

pub const ABSOLUTE_OFFSET_KINDS: &[OpKind] = &[
    OpKind::Sample,
    OpKind::Pool,
    OpKind::Cumsum,
    OpKind::CumProd,
    OpKind::CumMax,
    OpKind::WelchPeaks,
    OpKind::SelectiveScan,
    OpKind::Mamba2,
    OpKind::Gru,
    OpKind::Rnn,
    OpKind::Lstm,
    OpKind::GroupedMatMul,
    OpKind::TopK,
    OpKind::ScatterAdd,
    OpKind::BatchNormInference,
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

pub const NARROW_RNN_HIDDEN_MAX: u32 = 256;

#[derive(Debug, PartialEq, Eq)]
pub enum CarryLowering {
    NotCarrying,
    /// `hidden_size <= NARROW_RNN_HIDDEN_MAX`. `HostOpDesc` carries one `out_byte_off` and no field can
    /// express an input mutation, so hosting returns a plausible `y` while the state silently never
    /// advances.
    WindowedKernel,
    /// Wider than that bound. The rule refuses those two geometries loudly rather than leave this step
    /// to them.
    WholeArenaHostStep,
}

pub fn carry_lowering(op: &mahbot_rlx_ir::Op) -> CarryLowering {
    use mahbot_rlx_ir::Op;
    let (hidden_size, carry) = match op {
        Op::Lstm {
            hidden_size, carry, ..
        }
        | Op::Gru {
            hidden_size, carry, ..
        }
        | Op::Rnn {
            hidden_size, carry, ..
        } => (*hidden_size, *carry),
        _ => return CarryLowering::NotCarrying,
    };
    if !carry {
        return CarryLowering::NotCarrying;
    }
    if hidden_size as u32 <= NARROW_RNN_HIDDEN_MAX {
        CarryLowering::WindowedKernel
    } else {
        CarryLowering::WholeArenaHostStep
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::Op;

    #[test]
    fn carry_lowering_splits_on_the_narrow_kernel_bound() {
        let rnn = |hidden_size: usize, carry: bool| {
            [
                Op::Lstm {
                    hidden_size,
                    num_layers: 1,
                    bidirectional: false,
                    carry,
                },
                Op::Gru {
                    hidden_size,
                    num_layers: 1,
                    bidirectional: false,
                    carry,
                },
                Op::Rnn {
                    hidden_size,
                    num_layers: 1,
                    bidirectional: false,
                    carry,
                    relu: false,
                },
            ]
        };
        for op in rnn(NARROW_RNN_HIDDEN_MAX as usize, true) {
            assert_eq!(carry_lowering(&op), CarryLowering::WindowedKernel, "{op:?}");
        }
        for op in rnn(NARROW_RNN_HIDDEN_MAX as usize + 1, true) {
            assert_eq!(
                carry_lowering(&op),
                CarryLowering::WholeArenaHostStep,
                "{op:?}"
            );
        }
        for op in rnn(NARROW_RNN_HIDDEN_MAX as usize, false)
            .into_iter()
            .chain(rnn(1024, false))
        {
            assert_eq!(carry_lowering(&op), CarryLowering::NotCarrying, "{op:?}");
        }
        for op in [
            Op::Cumsum {
                axis: -1,
                exclusive: false,
            },
            Op::Sample {
                top_k: 0,
                top_p: 1.0,
                temperature: 1.0,
                seed: 0,
            },
            Op::GroupedMatMul,
        ] {
            assert_eq!(carry_lowering(&op), CarryLowering::NotCarrying, "{op:?}");
        }
    }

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
