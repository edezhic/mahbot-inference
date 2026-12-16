// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! One table describing what every [`OpKind`] *is*.

use crate::op::{Op, OpKind};

/// Number of [`OpKind`] variants.
pub const N_KINDS: usize = 104;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OpCaps(u32);

impl OpCaps {
    /// No static capability. The honest answer for most ops: they are neither
    /// elementwise nor BLAS nor anything else the optimizer special-cases.
    pub const NONE: Self = Self(0);

    /// A graph root with no tensor inputs (`Input` / `Param` / `Constant`).
    pub const LEAF: Self = Self(1 << 0);

    /// Same shape in, same shape out, computed independently per element —
    /// the prime fusion candidate.
    pub const ELEMENTWISE: Self = Self(1 << 1);

    pub const CONST_FOLDABLE: Self = Self(1 << 2);

    /// Compute-intensive and dispatched to a tuned library / kernel
    /// (matmul, conv, solves).
    pub const BLAS: Self = Self(1 << 3);

    /// Elementwise fusion must not span across this op.
    pub const FUSION_BOUNDARY: Self = Self(1 << 4);

    /// Collapses one or more axes; drives loop iteration in a fused kernel.
    pub const REDUCTION: Self = Self(1 << 5);

    /// May appear in an [`Op::TransformRegion`] chain.
    pub const TRANSFORM: Self = Self(1 << 6);

    /// A composite op with a decomposition into primitives — the backend
    /// rewriter can unfuse it when a target lacks the native kernel.
    pub const FUSED: Self = Self(1 << 7);

    /// Carries one or more nested [`Graph`](crate::Graph) bodies. Consumers
    /// that walk the IR recursively must descend via [`Op::subgraphs`].
    pub const NESTED_BODY: Self = Self(1 << 8);

    /// Output is not a function of the inputs alone (RNG / sampling). Never
    /// const-foldable, never CSE-able, and a hard root for hoisting.
    pub const NONDETERMINISTIC: Self = Self(1 << 9);

    /// Union of two sets (`const`-friendly, so the table can be built in a
    /// `const fn`).
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Does this set contain every flag in `other`?
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Does this set share any flag with `other`?
    pub const fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    /// True when no capability is set.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl core::ops::BitOr for OpCaps {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl OpKind {
    pub const ALL: [OpKind; N_KINDS] = [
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
        OpKind::BatchNormInference,
        OpKind::RmsNorm,
        OpKind::ResizeNearest2x,
        OpKind::Attention,
        OpKind::Rope,
        OpKind::AxialRope2d,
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
        OpKind::Pad,
        OpKind::Slice,
        OpKind::Roll,
        OpKind::Clamp,
        OpKind::Tile,
        OpKind::Trilu,
        OpKind::Reduce,
        OpKind::Histogram,
        OpKind::Softmax,
        OpKind::Cumsum,
        OpKind::CumProd,
        OpKind::CumMax,
        OpKind::ArgMax,
        OpKind::ArgMin,
        OpKind::TopK,
        OpKind::Sample,
        OpKind::RngNormal,
        OpKind::RngUniform,
        OpKind::Conv,
        OpKind::Im2Col,
        OpKind::ConvTranspose2d,
        OpKind::Conv3d,
        OpKind::ConvTranspose3d,
        OpKind::Pool,
        OpKind::ComplexNormSq,
        OpKind::Conjugate,
        OpKind::GroupedMatMul,
        OpKind::DequantGroupedMatMul,
        OpKind::DequantGroupedMatMulMlx,
        OpKind::DequantMoEWeights,
        OpKind::ScatterAdd,
        OpKind::ScatterNd,
        OpKind::ScatterElements,
        OpKind::GatherNd,
        OpKind::GatherElements,
        OpKind::DequantMatMul,
        OpKind::ScaledMatMul,
        OpKind::ScaledQuantize,
        OpKind::ScaledQuantScale,
        OpKind::SelectiveScan,
        OpKind::GatedDeltaNet,
        OpKind::Lstm,
        OpKind::Gru,
        OpKind::Rnn,
        OpKind::Mamba2,
        OpKind::FusedSwiGLU,
        OpKind::FusedMatMulBiasAct,
        OpKind::FusedMatMulResidual,
        OpKind::FusedConvBiasAct,
        OpKind::FusedResidualLN,
        OpKind::FusedResidualRmsNorm,
        OpKind::FusedAttentionBlock,
        OpKind::FusedTransformerLayer,
        OpKind::If,
        OpKind::While,
        OpKind::Scan,
        OpKind::Custom,
        OpKind::CustomFn,
        OpKind::Fft,
        OpKind::FftPocketFft,
        OpKind::FftQ,
        OpKind::FftButterflyStage,
        OpKind::LogMel,
        OpKind::WelchPeaks,
        OpKind::AdaLayerNorm,
        OpKind::GatedResidual,
        OpKind::DynamicUpdateSlice,
    ];

    pub const fn caps(self) -> OpCaps {
        use OpKind::*;
        match self {
            Input | Param | Constant => OpCaps::LEAF,
            Activation | Cast | Binary | Compare => {
                OpCaps::ELEMENTWISE.union(OpCaps::CONST_FOLDABLE)
            }
            Where | Fma | ElementwiseRegion | BatchElementwiseRegion => OpCaps::ELEMENTWISE,
            MatMul
            | DotGeneral
            | Conv
            | Im2Col
            | ConvTranspose2d
            | Conv3d
            | ConvTranspose3d
            | GroupedMatMul
            | DequantGroupedMatMul
            | DequantGroupedMatMulMlx
            | DequantMoEWeights
            | DequantMatMul
            | ScaledMatMul
            | FusedMatMulResidual => OpCaps::BLAS.union(OpCaps::FUSION_BOUNDARY),
            ResizeNearest2x => OpCaps::TRANSFORM,
            Reshape | Expand => OpCaps::CONST_FOLDABLE,
            Reduce | Softmax | TopK => OpCaps::REDUCTION,
            Sample | RngNormal | RngUniform => OpCaps::NONDETERMINISTIC,
            FusedMatMulBiasAct | FusedConvBiasAct => {
                OpCaps::BLAS.union(OpCaps::FUSION_BOUNDARY.union(OpCaps::FUSED))
            }
            SelectiveScan
            | GatedDeltaNet
            | Lstm
            | Gru
            | Rnn
            | Mamba2
            | FusedSwiGLU
            | FusedResidualLN
            | FusedResidualRmsNorm
            | FusedAttentionBlock
            | FusedTransformerLayer
            | AdaLayerNorm
            | GatedResidual => OpCaps::FUSED,
            If | While | Scan | CustomFn => OpCaps::NESTED_BODY,
            Quantize | Dequantize | RoundToFormat | DoubleSingle | TransformRegion | LayerNorm
            | LayerNorm2d | GroupNorm | BatchNormInference | RmsNorm | Attention | Rope
            | AxialRope2d | Transpose | Narrow | Concat | KvAppend | KvPack | KvUnpack | Gather
            | Reverse | Pad | Slice | Roll | Clamp | Tile | Trilu | Histogram | Cumsum
            | CumProd | CumMax | ArgMax | ArgMin | Pool | ComplexNormSq | Conjugate
            | ScatterAdd | ScatterNd | ScatterElements | GatherNd | GatherElements
            | ScaledQuantize | ScaledQuantScale | Custom | Fft | FftPocketFft | FftQ
            | FftButterflyStage | LogMel | WelchPeaks | DynamicUpdateSlice => OpCaps::NONE,
        }
    }

    /// Convenience: does this kind have all of `caps`?
    pub const fn has(self, caps: OpCaps) -> bool {
        self.caps().contains(caps)
    }
}

impl Op {
    /// True if this op is element-wise (same shape in, same shape out).
    /// Element-wise ops are prime fusion candidates.
    pub fn is_elementwise(&self) -> bool {
        self.kind().has(OpCaps::ELEMENTWISE)
    }

    /// True if this op may appear in a [`Op::TransformRegion`] chain.
    pub fn is_transform_eligible(&self) -> bool {
        self.kind().has(OpCaps::TRANSFORM)
    }

    /// True if this op is a BLAS/compute-intensive op that forms a fusion boundary.
    pub fn is_blas(&self) -> bool {
        self.kind().has(OpCaps::BLAS)
    }

    /// True if element-wise fusion must not span across this op.
    pub fn is_fusion_boundary(&self) -> bool {
        self.kind().has(OpCaps::FUSION_BOUNDARY)
    }

    /// True if this op is a reduction (drives loop iteration in fused kernels).
    pub fn is_reduction(&self) -> bool {
        self.kind().has(OpCaps::REDUCTION)
    }

    /// True if this op is a graph root with no tensor inputs.
    pub fn is_leaf(&self) -> bool {
        self.kind().has(OpCaps::LEAF)
    }

    /// True if the constant folder can evaluate this op on the host.
    pub fn is_const_foldable(&self) -> bool {
        self.kind().has(OpCaps::CONST_FOLDABLE)
    }

    /// True if this is a composite op with a decomposition into primitives.
    pub fn is_fused(&self) -> bool {
        self.kind().has(OpCaps::FUSED)
    }

    /// True if this op carries nested [`Graph`](crate::Graph) bodies.
    /// Equivalent to `!self.subgraphs().is_empty()`, without the walk.
    pub fn has_nested_body(&self) -> bool {
        self.kind().has(OpCaps::NESTED_BODY)
    }

    /// True if the output is not a function of the inputs alone (RNG /
    /// sampling), so it must never be folded, CSE'd or hoisted.
    pub fn is_nondeterministic(&self) -> bool {
        self.kind().has(OpCaps::NONDETERMINISTIC)
    }
}

/// Every kind carrying [`OpCaps::FUSED`] — the set the backend rewriter tries
/// to unfuse when a target lacks the native kernel.
pub fn fused_kinds() -> Vec<OpKind> {
    OpKind::ALL
        .into_iter()
        .filter(|k| k.has(OpCaps::FUSED))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_is_complete_and_duplicate_free() {
        let mut seen = std::collections::HashSet::new();
        for kind in OpKind::ALL {
            assert!(seen.insert(kind), "{kind:?} appears twice in OpKind::ALL");
        }
        assert_eq!(seen.len(), N_KINDS);
    }

    #[test]
    fn nondeterministic_ops_are_never_const_foldable() {
        for kind in OpKind::ALL {
            if kind.has(OpCaps::NONDETERMINISTIC) {
                assert!(!kind.has(OpCaps::CONST_FOLDABLE), "{kind:?}");
            }
        }
    }

    #[test]
    fn nested_body_flag_agrees_with_the_subgraph_accessor() {
        let g = || Box::new(crate::Graph::new("b"));
        let cases: Vec<Op> = vec![
            Op::MatMul,
            Op::If {
                then_branch: g(),
                else_branch: g(),
            },
            Op::While {
                cond: g(),
                body: g(),
                max_iterations: None,
            },
            Op::Scan {
                body: g(),
                length: 1,
                save_trajectory: false,
                num_bcast: 0,
                num_xs: 0,
            },
            Op::CustomFn {
                fwd_body: g(),
                num_inputs: 1,
            },
        ];
        for op in cases {
            assert_eq!(
                op.has_nested_body(),
                !op.subgraphs().is_empty(),
                "{:?} disagrees with its subgraph accessor",
                op.kind()
            );
        }
    }

    #[test]
    fn fused_kinds_matches_the_flag() {
        let listed = fused_kinds();
        assert!(!listed.is_empty());
        for kind in &listed {
            assert!(kind.has(OpCaps::FUSED));
        }
        assert_eq!(
            listed.len(),
            OpKind::ALL.iter().filter(|k| k.has(OpCaps::FUSED)).count()
        );
    }
}
