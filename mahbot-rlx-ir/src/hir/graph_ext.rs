// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shape-inferred HIR builder — mirrors [`crate::infer::GraphExt`] for [`super::HirModule`].

use crate::hir::{HirModule, HirNodeId};
use crate::op::*;
use crate::shape;
use crate::{DType, Op, Shape};

/// Mutable HIR builder view — implements [`HirGraphExt`] without conflicting
/// with [`HirModule`]'s block-level `rms_norm` / `rope` methods.
pub struct HirMut<'a>(pub &'a mut HirModule);

impl<'a> HirMut<'a> {
    pub fn new(hir: &'a mut HirModule) -> Self {
        Self(hir)
    }

    pub fn inner(&mut self) -> &mut HirModule {
        self.0
    }

    pub fn input(&mut self, name: impl Into<String>, shape: Shape) -> HirNodeId {
        self.0.input(name, shape)
    }

    pub fn param(&mut self, name: impl Into<String>, shape: Shape) -> HirNodeId {
        self.0.param(name, shape)
    }

    pub fn set_outputs(&mut self, outputs: Vec<HirNodeId>) {
        self.0.set_outputs(outputs);
    }

    /// Scaled dot-product attention with a caller-supplied mask tensor
    /// (matches legacy [`crate::Graph::attention`]).
    pub fn attention(
        &mut self,
        q: HirNodeId,
        k: HirNodeId,
        v: HirNodeId,
        mask: HirNodeId,
        num_heads: usize,
        head_dim: usize,
        shape: Shape,
    ) -> HirNodeId {
        self.0.mir(
            crate::ops::attention::attention_kind_op(
                num_heads,
                head_dim,
                None,
                MaskKind::Custom,
                None,
                None,
            ),
            vec![q, k, v, mask],
            shape,
        )
    }

    /// [`Self::attention`] over packed key and value planes, read where they lie — see
    /// [`crate::op::KvPack`].
    pub fn attention_packed(
        &mut self,
        q: HirNodeId,
        k: HirNodeId,
        v: HirNodeId,
        mask: HirNodeId,
        num_heads: usize,
        head_dim: usize,
        kv_pack: crate::op::KvPack,
        shape: Shape,
    ) -> HirNodeId {
        self.0.mir(
            crate::ops::attention::attention_packed_op(num_heads, head_dim, kv_pack),
            vec![q, k, v, mask],
            shape,
        )
    }

    /// Pack one f32 row into the form a resident plane holds it in — see [`crate::op::KvPack`].
    pub fn kv_pack(&mut self, row: HirNodeId, pack: crate::op::KvPack, shape: Shape) -> HirNodeId {
        self.0.mir(crate::Op::KvPack { pack }, vec![row], shape)
    }

    /// Unpack packed plane rows back to f32 — the inverse of [`Self::kv_pack`].
    pub fn kv_unpack(
        &mut self,
        rows: HirNodeId,
        pack: crate::op::KvPack,
        shape: Shape,
    ) -> HirNodeId {
        self.0.mir(crate::Op::KvUnpack { pack }, vec![rows], shape)
    }

    /// Additive attention bias `[batch, num_heads, query_len, key_len]`.
    pub fn attention_bias(
        &mut self,
        q: HirNodeId,
        k: HirNodeId,
        v: HirNodeId,
        bias: HirNodeId,
        num_heads: usize,
        head_dim: usize,
        shape: Shape,
    ) -> HirNodeId {
        self.0.mir(
            crate::ops::attention::attention_kind_op(
                num_heads,
                head_dim,
                None,
                MaskKind::Bias,
                None,
                None,
            ),
            vec![q, k, v, bias],
            shape,
        )
    }
}

/// Ergonomic shape-inferred building on [`HirMut`].
pub trait HirGraphExt {
    fn shape(&self, id: HirNodeId) -> &Shape;

    fn add_node(&mut self, op: Op, inputs: Vec<HirNodeId>, shape: Shape) -> HirNodeId;

    fn mm(&mut self, lhs: HirNodeId, rhs: HirNodeId) -> HirNodeId;

    fn add(&mut self, lhs: HirNodeId, rhs: HirNodeId) -> HirNodeId;
    fn sub(&mut self, lhs: HirNodeId, rhs: HirNodeId) -> HirNodeId;
    fn mul(&mut self, lhs: HirNodeId, rhs: HirNodeId) -> HirNodeId;
    fn div(&mut self, lhs: HirNodeId, rhs: HirNodeId) -> HirNodeId;

    fn gelu(&mut self, x: HirNodeId) -> HirNodeId;
    fn gelu_approx(&mut self, x: HirNodeId) -> HirNodeId;
    fn silu(&mut self, x: HirNodeId) -> HirNodeId;
    fn relu(&mut self, x: HirNodeId) -> HirNodeId;
    fn exp(&mut self, x: HirNodeId) -> HirNodeId;
    fn recip(&mut self, x: HirNodeId) -> HirNodeId;
    fn sqrt(&mut self, x: HirNodeId) -> HirNodeId;
    fn neg(&mut self, x: HirNodeId) -> HirNodeId;
    fn tanh(&mut self, x: HirNodeId) -> HirNodeId;

    fn ln(&mut self, x: HirNodeId, gamma: HirNodeId, beta: HirNodeId, eps: f32) -> HirNodeId;
    fn layer_norm2d(
        &mut self,
        x: HirNodeId,
        gamma: HirNodeId,
        beta: HirNodeId,
        eps: f32,
    ) -> HirNodeId;
    fn conv2d(
        &mut self,
        x: HirNodeId,
        weight: HirNodeId,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        groups: usize,
        out_shape: Shape,
    ) -> HirNodeId;
    fn conv_transpose2d(
        &mut self,
        x: HirNodeId,
        weight: HirNodeId,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        output_padding: [usize; 2],
        groups: usize,
        out_shape: Shape,
    ) -> HirNodeId;
    fn rms_norm(&mut self, x: HirNodeId, gamma: HirNodeId, beta: HirNodeId, eps: f32) -> HirNodeId;

    /// DiT gated residual: `x + gate·y`.
    fn gated_residual(&mut self, x: HirNodeId, y: HirNodeId, gate: HirNodeId) -> HirNodeId;

    fn sum(&mut self, x: HirNodeId, axes: Vec<usize>, keep_dim: bool) -> HirNodeId;
    fn mean(&mut self, x: HirNodeId, axes: Vec<usize>, keep_dim: bool) -> HirNodeId;
    fn sm(&mut self, x: HirNodeId, axis: i32) -> HirNodeId;

    fn reshape_(&mut self, x: HirNodeId, new_shape: Vec<i64>) -> HirNodeId;
    fn transpose_(&mut self, x: HirNodeId, perm: Vec<usize>) -> HirNodeId;
    fn expand_(&mut self, x: HirNodeId, target_shape: Vec<i64>) -> HirNodeId;
    fn narrow_(&mut self, x: HirNodeId, axis: usize, start: usize, len: usize) -> HirNodeId;
    /// Pad each axis by `[low, high]` using `mode` (twin of `Graph::pad_`).
    fn pad_(&mut self, x: HirNodeId, pads: Vec<[usize; 2]>, mode: PadMode) -> HirNodeId;
    fn concat_(&mut self, inputs: Vec<HirNodeId>, axis: usize) -> HirNodeId;
    fn kv_append(&mut self, cache: HirNodeId, row: HirNodeId, axis: usize, pos: usize)
    -> HirNodeId;
    fn gather_(&mut self, table: HirNodeId, indices: HirNodeId, axis: usize) -> HirNodeId;

    fn attention_(
        &mut self,
        q: HirNodeId,
        k: HirNodeId,
        v: HirNodeId,
        mask: HirNodeId,
        num_heads: usize,
        head_dim: usize,
    ) -> HirNodeId;

    fn attention_kind(
        &mut self,
        q: HirNodeId,
        k: HirNodeId,
        v: HirNodeId,
        num_heads: usize,
        head_dim: usize,
        mask_kind: MaskKind,
        shape: Shape,
    ) -> HirNodeId {
        self.attention_kind_opts(q, k, v, num_heads, head_dim, mask_kind, shape, None, None)
    }

    fn attention_kind_opts(
        &mut self,
        q: HirNodeId,
        k: HirNodeId,
        v: HirNodeId,
        num_heads: usize,
        head_dim: usize,
        mask_kind: MaskKind,
        shape: Shape,
        score_scale: Option<f32>,
        attn_logit_softcap: Option<f32>,
    ) -> HirNodeId;

    fn rope(&mut self, x: HirNodeId, cos: HirNodeId, sin: HirNodeId, head_dim: usize) -> HirNodeId;
    /// RoPE with an explicit pairing flavor ([`crate::op::RopeStyle`]).
    fn rope_styled(
        &mut self,
        x: HirNodeId,
        cos: HirNodeId,
        sin: HirNodeId,
        head_dim: usize,
        style: crate::op::RopeStyle,
    ) -> HirNodeId;
    fn rope_n(
        &mut self,
        x: HirNodeId,
        cos: HirNodeId,
        sin: HirNodeId,
        head_dim: usize,
        n_rot: usize,
    ) -> HirNodeId;
    /// Partial RoPE (`n_rot`) with an explicit pairing flavor.
    fn rope_n_styled(
        &mut self,
        x: HirNodeId,
        cos: HirNodeId,
        sin: HirNodeId,
        head_dim: usize,
        n_rot: usize,
        style: crate::op::RopeStyle,
    ) -> HirNodeId;

    fn cast(&mut self, x: HirNodeId, to: DType) -> HirNodeId;
    fn activation(&mut self, act: Activation, input: HirNodeId, shape: Shape) -> HirNodeId;
}

impl HirGraphExt for HirMut<'_> {
    fn shape(&self, id: HirNodeId) -> &Shape {
        &self.0.node(id).shape
    }

    fn add_node(&mut self, op: Op, inputs: Vec<HirNodeId>, shape: Shape) -> HirNodeId {
        self.0.mir(op, inputs, shape)
    }

    fn mm(&mut self, lhs: HirNodeId, rhs: HirNodeId) -> HirNodeId {
        let s =
            shape::matmul_shape(self.shape(lhs), self.shape(rhs)).expect("matmul shape inference");
        self.0.mir(Op::MatMul, vec![lhs, rhs], s)
    }

    fn add(&mut self, lhs: HirNodeId, rhs: HirNodeId) -> HirNodeId {
        let s = shape::binary_shape(self.shape(lhs), self.shape(rhs)).expect("add shape inference");
        self.0.mir(Op::Binary(BinaryOp::Add), vec![lhs, rhs], s)
    }

    fn sub(&mut self, lhs: HirNodeId, rhs: HirNodeId) -> HirNodeId {
        let s = shape::binary_shape(self.shape(lhs), self.shape(rhs)).expect("sub shape inference");
        self.0.mir(Op::Binary(BinaryOp::Sub), vec![lhs, rhs], s)
    }

    fn mul(&mut self, lhs: HirNodeId, rhs: HirNodeId) -> HirNodeId {
        let s = shape::binary_shape(self.shape(lhs), self.shape(rhs)).expect("mul shape inference");
        self.0.mir(Op::Binary(BinaryOp::Mul), vec![lhs, rhs], s)
    }

    fn div(&mut self, lhs: HirNodeId, rhs: HirNodeId) -> HirNodeId {
        let s = shape::binary_shape(self.shape(lhs), self.shape(rhs)).expect("div shape inference");
        self.0.mir(Op::Binary(BinaryOp::Div), vec![lhs, rhs], s)
    }

    fn gelu(&mut self, x: HirNodeId) -> HirNodeId {
        let s = shape::unary_shape(self.shape(x));
        self.0.mir(Op::Activation(Activation::Gelu), vec![x], s)
    }

    fn gelu_approx(&mut self, x: HirNodeId) -> HirNodeId {
        let s = shape::unary_shape(self.shape(x));
        self.0
            .mir(Op::Activation(Activation::GeluApprox), vec![x], s)
    }

    fn silu(&mut self, x: HirNodeId) -> HirNodeId {
        let s = shape::unary_shape(self.shape(x));
        self.0.mir(Op::Activation(Activation::Silu), vec![x], s)
    }

    fn relu(&mut self, x: HirNodeId) -> HirNodeId {
        let s = shape::unary_shape(self.shape(x));
        self.0.mir(Op::Activation(Activation::Relu), vec![x], s)
    }

    fn exp(&mut self, x: HirNodeId) -> HirNodeId {
        let s = shape::unary_shape(self.shape(x));
        self.0.mir(Op::Activation(Activation::Exp), vec![x], s)
    }

    fn recip(&mut self, x: HirNodeId) -> HirNodeId {
        let s = shape::unary_shape(self.shape(x));
        self.0.mir(Op::Activation(Activation::Recip), vec![x], s)
    }

    fn sqrt(&mut self, x: HirNodeId) -> HirNodeId {
        let s = shape::unary_shape(self.shape(x));
        self.0.mir(Op::Activation(Activation::Sqrt), vec![x], s)
    }

    fn neg(&mut self, x: HirNodeId) -> HirNodeId {
        let s = shape::unary_shape(self.shape(x));
        self.0.mir(Op::Activation(Activation::Neg), vec![x], s)
    }

    fn tanh(&mut self, x: HirNodeId) -> HirNodeId {
        let s = shape::unary_shape(self.shape(x));
        self.0.mir(Op::Activation(Activation::Tanh), vec![x], s)
    }

    fn ln(&mut self, x: HirNodeId, gamma: HirNodeId, beta: HirNodeId, eps: f32) -> HirNodeId {
        let s = shape::unary_shape(self.shape(x));
        self.0
            .mir(Op::LayerNorm { axis: -1, eps }, vec![x, gamma, beta], s)
    }

    fn layer_norm2d(
        &mut self,
        x: HirNodeId,
        gamma: HirNodeId,
        beta: HirNodeId,
        eps: f32,
    ) -> HirNodeId {
        let s = shape::unary_shape(self.shape(x));
        self.0.mir(Op::LayerNorm2d { eps }, vec![x, gamma, beta], s)
    }

    fn conv2d(
        &mut self,
        x: HirNodeId,
        weight: HirNodeId,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        groups: usize,
        out_shape: Shape,
    ) -> HirNodeId {
        self.0.mir(
            Op::Conv {
                kernel_size: kernel_size.to_vec(),
                stride: stride.to_vec(),
                padding: padding.to_vec(),
                dilation: vec![1, 1],
                groups,
            },
            vec![x, weight],
            out_shape,
        )
    }

    fn conv_transpose2d(
        &mut self,
        x: HirNodeId,
        weight: HirNodeId,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        output_padding: [usize; 2],
        groups: usize,
        out_shape: Shape,
    ) -> HirNodeId {
        self.0.mir(
            Op::ConvTranspose2d {
                kernel_size: kernel_size.to_vec(),
                stride: stride.to_vec(),
                padding: padding.to_vec(),
                dilation: dilation.to_vec(),
                output_padding: output_padding.to_vec(),
                groups,
            },
            vec![x, weight],
            out_shape,
        )
    }

    fn rms_norm(&mut self, x: HirNodeId, gamma: HirNodeId, beta: HirNodeId, eps: f32) -> HirNodeId {
        let s = shape::unary_shape(self.shape(x));
        self.0
            .mir(Op::RmsNorm { axis: -1, eps }, vec![x, gamma, beta], s)
    }

    fn gated_residual(&mut self, x: HirNodeId, y: HirNodeId, gate: HirNodeId) -> HirNodeId {
        let s = shape::unary_shape(self.shape(x));
        self.0.mir(Op::GatedResidual, vec![x, y, gate], s)
    }

    fn sum(&mut self, x: HirNodeId, axes: Vec<usize>, keep_dim: bool) -> HirNodeId {
        let s =
            shape::reduce_shape(self.shape(x), &axes, keep_dim).expect("reduce shape inference");
        self.0.mir(
            Op::Reduce {
                op: ReduceOp::Sum,
                axes,
                keep_dim,
            },
            vec![x],
            s,
        )
    }

    fn mean(&mut self, x: HirNodeId, axes: Vec<usize>, keep_dim: bool) -> HirNodeId {
        let s =
            shape::reduce_shape(self.shape(x), &axes, keep_dim).expect("reduce shape inference");
        self.0.mir(
            Op::Reduce {
                op: ReduceOp::Mean,
                axes,
                keep_dim,
            },
            vec![x],
            s,
        )
    }

    fn sm(&mut self, x: HirNodeId, axis: i32) -> HirNodeId {
        let s = shape::softmax_shape(self.shape(x));
        self.0.mir(Op::Softmax { axis }, vec![x], s)
    }

    fn reshape_(&mut self, x: HirNodeId, new_shape: Vec<i64>) -> HirNodeId {
        let s = shape::reshape_shape(self.shape(x), &new_shape).expect("reshape shape inference");
        self.0.mir(Op::Reshape { new_shape }, vec![x], s)
    }

    fn expand_(&mut self, x: HirNodeId, target_shape: Vec<i64>) -> HirNodeId {
        let s = shape::expand_shape(self.shape(x), &target_shape).expect("expand shape inference");
        self.0.mir(Op::Expand { target_shape }, vec![x], s)
    }

    fn transpose_(&mut self, x: HirNodeId, perm: Vec<usize>) -> HirNodeId {
        let s = shape::transpose_shape(self.shape(x), &perm).expect("transpose shape inference");
        self.0.mir(Op::Transpose { perm }, vec![x], s)
    }

    fn narrow_(&mut self, x: HirNodeId, axis: usize, start: usize, len: usize) -> HirNodeId {
        let s = shape::narrow_shape(self.shape(x), axis, len).expect("narrow shape inference");
        self.0.mir(Op::Narrow { axis, start, len }, vec![x], s)
    }

    fn pad_(&mut self, x: HirNodeId, pads: Vec<[usize; 2]>, mode: PadMode) -> HirNodeId {
        let s = shape::pad_shape(self.shape(x), &pads).expect("pad shape inference");
        self.0.mir(Op::Pad { pads, mode }, vec![x], s)
    }

    fn concat_(&mut self, inputs: Vec<HirNodeId>, axis: usize) -> HirNodeId {
        let shapes: Vec<&Shape> = inputs.iter().map(|&id| self.shape(id)).collect();
        let s = shape::concat_shape(&shapes, axis).expect("concat shape inference");
        self.0.mir(Op::Concat { axis }, inputs, s)
    }

    fn kv_append(
        &mut self,
        cache: HirNodeId,
        row: HirNodeId,
        axis: usize,
        pos: usize,
    ) -> HirNodeId {
        let s = shape::kv_append_shape(self.shape(cache), self.shape(row), axis, pos)
            .expect("kv_append shape inference");
        self.0.mir(Op::KvAppend { axis, pos }, vec![cache, row], s)
    }

    fn gather_(&mut self, table: HirNodeId, indices: HirNodeId, axis: usize) -> HirNodeId {
        let s = shape::gather_shape(self.shape(table), self.shape(indices), axis)
            .expect("gather shape inference");
        self.0.mir(Op::Gather { axis }, vec![table, indices], s)
    }

    fn attention_(
        &mut self,
        q: HirNodeId,
        k: HirNodeId,
        v: HirNodeId,
        mask: HirNodeId,
        num_heads: usize,
        head_dim: usize,
    ) -> HirNodeId {
        let s = shape::attention_shape(self.shape(q));
        HirMut::attention(self, q, k, v, mask, num_heads, head_dim, s)
    }

    fn attention_kind_opts(
        &mut self,
        q: HirNodeId,
        k: HirNodeId,
        v: HirNodeId,
        num_heads: usize,
        head_dim: usize,
        mask_kind: MaskKind,
        shape: Shape,
        score_scale: Option<f32>,
        attn_logit_softcap: Option<f32>,
    ) -> HirNodeId {
        self.0.mir(
            crate::ops::attention::attention_kind_op(
                num_heads,
                head_dim,
                None,
                mask_kind,
                score_scale,
                attn_logit_softcap,
            ),
            vec![q, k, v],
            shape,
        )
    }

    fn rope(&mut self, x: HirNodeId, cos: HirNodeId, sin: HirNodeId, head_dim: usize) -> HirNodeId {
        self.rope_styled(x, cos, sin, head_dim, crate::op::RopeStyle::NeoX)
    }

    /// RoPE with an explicit pairing flavor ([`crate::op::RopeStyle`]).
    fn rope_styled(
        &mut self,
        x: HirNodeId,
        cos: HirNodeId,
        sin: HirNodeId,
        head_dim: usize,
        style: crate::op::RopeStyle,
    ) -> HirNodeId {
        let s = shape::unary_shape(self.shape(x));
        self.0.mir(
            Op::Rope {
                head_dim,
                n_rot: head_dim,
                style,
            },
            vec![x, cos, sin],
            s,
        )
    }

    fn rope_n(
        &mut self,
        x: HirNodeId,
        cos: HirNodeId,
        sin: HirNodeId,
        head_dim: usize,
        n_rot: usize,
    ) -> HirNodeId {
        let s = shape::unary_shape(self.shape(x));
        HirModule::rope(self.0, x, cos, sin, head_dim, n_rot, s)
    }

    fn rope_n_styled(
        &mut self,
        x: HirNodeId,
        cos: HirNodeId,
        sin: HirNodeId,
        head_dim: usize,
        n_rot: usize,
        style: crate::op::RopeStyle,
    ) -> HirNodeId {
        let s = shape::unary_shape(self.shape(x));
        self.0.mir(
            Op::Rope {
                head_dim,
                n_rot,
                style,
            },
            vec![x, cos, sin],
            s,
        )
    }

    fn cast(&mut self, x: HirNodeId, to: DType) -> HirNodeId {
        let s = self.shape(x).clone().with_dtype(to);
        self.0.mir(Op::Cast { to }, vec![x], s)
    }

    fn activation(&mut self, act: Activation, input: HirNodeId, shape: Shape) -> HirNodeId {
        self.0.mir(Op::Activation(act), vec![input], shape)
    }
}
