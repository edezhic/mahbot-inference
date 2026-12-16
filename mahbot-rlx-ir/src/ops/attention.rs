// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Attention builders: SDPA with custom or kernel-synthesized masks.

use crate::op::MaskKind;
use crate::{Graph, NodeId, Op, Shape};

/// [`attention_kind_op`] over packed key and value planes, with a caller-supplied mask.
pub fn attention_packed_op(num_heads: usize, head_dim: usize, kv_pack: crate::op::KvPack) -> Op {
    Op::Attention {
        num_heads,
        head_dim,
        v_head_dim: None,
        mask_kind: MaskKind::Custom,
        score_scale: None,
        attn_logit_softcap: None,
        kv_pack: Some(kv_pack),
    }
}

/// Build an [`Op::Attention`] with optional score scale and logit softcap.
/// `v_head_dim = None` ⇒ V/output width equals `head_dim` (the common case).
pub fn attention_kind_op(
    num_heads: usize,
    head_dim: usize,
    v_head_dim: Option<usize>,
    mask_kind: MaskKind,
    score_scale: Option<f32>,
    attn_logit_softcap: Option<f32>,
) -> Op {
    Op::Attention {
        num_heads,
        head_dim,
        v_head_dim,
        mask_kind,
        score_scale,
        attn_logit_softcap,
        kv_pack: None,
    }
}

impl Graph {
    /// Scaled dot-product attention over packed key and value planes: the two operands are
    /// [`crate::op::KvPack`] rows, read where they lie rather than widened back.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_packed(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        mask: NodeId,
        num_heads: usize,
        head_dim: usize,
        kv_pack: crate::op::KvPack,
        shape: Shape,
    ) -> NodeId {
        self.push(
            attention_packed_op(num_heads, head_dim, kv_pack),
            vec![q, k, v, mask],
            shape,
            None,
        )
    }

    /// Pack one f32 row into the form a resident plane holds it in — see [`Op::KvPack`].
    pub fn kv_pack(&mut self, row: NodeId, pack: crate::op::KvPack, shape: Shape) -> NodeId {
        self.push(Op::KvPack { pack }, vec![row], shape, None)
    }

    /// Unpack packed plane rows back to f32 — the inverse of [`Self::kv_pack`].
    pub fn kv_unpack(&mut self, rows: NodeId, pack: crate::op::KvPack, shape: Shape) -> NodeId {
        self.push(Op::KvUnpack { pack }, vec![rows], shape, None)
    }

    /// Scaled dot-product attention with a custom (caller-supplied) mask.
    /// Equivalent to `attention_kind(.., MaskKind::Custom, ..)`.
    pub fn attention(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        mask: NodeId,
        num_heads: usize,
        head_dim: usize,
        shape: Shape,
    ) -> NodeId {
        self.attention_opts(q, k, v, mask, num_heads, head_dim, shape, None, None)
    }

    /// Like [`Self::attention`] with optional score scale and logit softcap.
    pub fn attention_opts(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        mask: NodeId,
        num_heads: usize,
        head_dim: usize,
        shape: Shape,
        score_scale: Option<f32>,
        attn_logit_softcap: Option<f32>,
    ) -> NodeId {
        self.push(
            attention_kind_op(
                num_heads,
                head_dim,
                None,
                MaskKind::Custom,
                score_scale,
                attn_logit_softcap,
            ),
            vec![q, k, v, mask],
            shape,
            None,
        )
    }

    pub fn attention_kind(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        num_heads: usize,
        head_dim: usize,
        mask_kind: MaskKind,
        shape: Shape,
    ) -> NodeId {
        self.attention_kind_opts(q, k, v, num_heads, head_dim, mask_kind, shape, None, None)
    }

    /// Like [`Self::attention_kind`] with optional score scale and logit softcap.
    pub fn attention_kind_opts(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        num_heads: usize,
        head_dim: usize,
        mask_kind: MaskKind,
        shape: Shape,
        score_scale: Option<f32>,
        attn_logit_softcap: Option<f32>,
    ) -> NodeId {
        debug_assert!(
            !matches!(mask_kind, MaskKind::Custom | MaskKind::Bias),
            "attention_kind() requires a non-tensor MaskKind; use attention() for Custom or attention_bias() for Bias"
        );
        self.push(
            attention_kind_op(
                num_heads,
                head_dim,
                None,
                mask_kind,
                score_scale,
                attn_logit_softcap,
            ),
            vec![q, k, v],
            shape,
            None,
        )
    }

    pub fn attention_bias(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        bias: NodeId,
        num_heads: usize,
        head_dim: usize,
        shape: Shape,
    ) -> NodeId {
        self.attention_bias_opts(q, k, v, bias, num_heads, head_dim, shape, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_bias_opts(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        bias: NodeId,
        num_heads: usize,
        head_dim: usize,
        shape: Shape,
        score_scale: Option<f32>,
        attn_logit_softcap: Option<f32>,
    ) -> NodeId {
        self.push(
            attention_kind_op(
                num_heads,
                head_dim,
                None,
                MaskKind::Bias,
                score_scale,
                attn_logit_softcap,
            ),
            vec![q, k, v, bias],
            shape,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_kind_vdim(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        num_heads: usize,
        head_dim: usize,
        v_head_dim: usize,
        mask_kind: MaskKind,
        shape: Shape,
    ) -> NodeId {
        debug_assert!(
            !matches!(mask_kind, MaskKind::Custom | MaskKind::Bias),
            "attention_kind_vdim() requires a non-tensor MaskKind"
        );
        self.push(
            attention_kind_op(num_heads, head_dim, Some(v_head_dim), mask_kind, None, None),
            vec![q, k, v],
            shape,
            None,
        )
    }
}
