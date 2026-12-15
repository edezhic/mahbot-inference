// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared attention Q/K/V layout detection for backends.

use crate::graph::{Graph, NodeId};
use crate::op::Op;
use crate::shape::{Dim, Shape};

/// Resolved batch / sequence / head geometry for an attention op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionGeom {
    pub batch: usize,
    pub seq_q: usize,
    pub seq_k: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// `true` when Q/K/V are `[B, H, S, D]`; `false` for `[B, S, H, D]`.
    pub bhsd: bool,
}

impl AttentionGeom {
    /// `true` when Q/K/V are `[B, S, H, D]` (EEG-DINO / CPU convention).
    pub const fn is_bshd(self) -> bool {
        !self.bhsd
    }
}

fn dim_usize(d: Dim) -> usize {
    d.unwrap_static()
}

/// Infer attention geometry from Q and K shapes (rank 3 or 4).
pub fn attention_geom(
    q_shape: &Shape,
    k_shape: &Shape,
    num_heads: usize,
    head_dim: usize,
) -> AttentionGeom {
    let rank = q_shape.rank();
    let (batch, seq_q, seq_k, heads, bhsd) = if rank == 4 {
        let d1 = dim_usize(q_shape.dim(1));
        let d2 = dim_usize(q_shape.dim(2));
        if d1 == num_heads {
            (
                dim_usize(q_shape.dim(0)),
                d2,
                dim_usize(k_shape.dim(2)),
                num_heads,
                true,
            )
        } else {
            (
                dim_usize(q_shape.dim(0)),
                d1,
                dim_usize(k_shape.dim(1)),
                num_heads,
                false,
            )
        }
    } else if rank >= 3 {
        (
            dim_usize(q_shape.dim(0)),
            dim_usize(q_shape.dim(1)),
            dim_usize(k_shape.dim(1)),
            num_heads,
            false,
        )
    } else {
        (
            1,
            dim_usize(q_shape.dim(0)),
            dim_usize(k_shape.dim(0)),
            num_heads,
            false,
        )
    };
    AttentionGeom {
        batch,
        seq_q,
        seq_k,
        heads,
        head_dim,
        bhsd,
    }
}

/// The layout a rank-4 query operand reads in: heads-first `[B, H, S, D]` or rows-first
/// `[B, S, H, D]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rank4Layout {
    HeadsFirst,
    RowsFirst,
}

impl Rank4Layout {
    pub const fn flipped(self) -> Self {
        match self {
            Self::HeadsFirst => Self::RowsFirst,
            Self::RowsFirst => Self::HeadsFirst,
        }
    }
}

/// Why a rank-4 query's layout has no reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rank4Undecided {
    /// A dim the reading must read is not static.
    NonStatic,
    /// Both middle axes are the head count, and nothing on the operand's path declares which
    /// layout it is.
    Undeclared,
}

fn static_dim(d: Dim) -> Option<usize> {
    d.is_static().then(|| d.unwrap_static())
}

fn static_dims(shape: &Shape) -> Option<Vec<usize>> {
    shape.dims().iter().map(|d| static_dim(*d)).collect()
}

/// The layout the graph declares for a rank-4 operand, or `None` where nothing on the operand's own
/// path says which one it is; `Err(())` where a dim the walk reads is dynamic. A producer the graph
/// does not hold and a producer loop declare nothing: the walk answers rather than indexing.
fn declared_rank4_layout(
    graph: &Graph,
    id: NodeId,
    heads: usize,
    head_dim: usize,
) -> Result<Option<Rank4Layout>, ()> {
    declared_rank4_layout_walk(graph, id, heads, head_dim, &mut Vec::new())
}

fn declared_rank4_layout_walk(
    graph: &Graph,
    id: NodeId,
    heads: usize,
    head_dim: usize,
    seen: &mut Vec<NodeId>,
) -> Result<Option<Rank4Layout>, ()> {
    if (id.0 as usize) >= graph.len() || seen.contains(&id) {
        return Ok(None);
    }
    seen.push(id);
    let node = graph.node(id);
    if node.shape.rank() != 4 {
        return Ok(None);
    }
    match &node.op {
        Op::Reshape { .. } => {
            let Some(src_id) = node.inputs.first().copied() else {
                return Ok(None);
            };
            if (src_id.0 as usize) >= graph.len() {
                return Ok(None);
            }
            let src = static_dims(&graph.node(src_id).shape).ok_or(())?;
            let dims = static_dims(&node.shape).ok_or(())?;
            let unrolled = match src.len() {
                n if (1..4).contains(&n) => {
                    src[n - 1] == heads * head_dim
                        && dims[2..4] == [heads, head_dim]
                        && src[..n - 1]
                            .iter()
                            .filter(|&&d| d != 1)
                            .eq(dims[..2].iter().filter(|&&d| d != 1))
                }
                // `[B, S, 1, H, D] → [B, S, H, D]`: the packed QKV parent's axis-2 narrow unrolled.
                5 => src[2] == 1 && [src[0], src[1], src[3], src[4]] == dims[..4],
                _ => false,
            };
            if unrolled {
                return Ok(Some(Rank4Layout::RowsFirst));
            }
            if src != dims {
                return Ok(None);
            }
            declared_rank4_layout_walk(graph, src_id, heads, head_dim, seen)
        }
        Op::Transpose { perm } if perm.len() == 4 => {
            let swaps = match perm[..] {
                [0, 2, 1, 3] => true,
                [0, 1, 2, 3] => false,
                _ => return Ok(None),
            };
            let Some(src_id) = node.inputs.first().copied() else {
                return Ok(None);
            };
            let Some(src) = declared_rank4_layout_walk(graph, src_id, heads, head_dim, seen)?
            else {
                return Ok(None);
            };
            Ok(Some(if swaps { src.flipped() } else { src }))
        }
        _ => match node.inputs.first().copied() {
            Some(src) => declared_rank4_layout_walk(graph, src, heads, head_dim, seen),
            None => Ok(None),
        },
    }
}

/// The layout a rank-4 query operand reads in. Extents settle it unless both middle axes are the
/// head count; there the two layouts are shape-identical and only what the graph declares tells
/// them apart — a reading from the extents alone would be heads-first whatever the operand is, and
/// the key length would then be read off the head axis (the KV-head count in place of the number
/// of keys). An operand of any other rank has no rank-4 layout and answers
/// [`Rank4Undecided::Undeclared`].
pub fn rank4_layout(
    graph: &Graph,
    q_id: NodeId,
    heads: usize,
    head_dim: usize,
) -> Result<Rank4Layout, Rank4Undecided> {
    if (q_id.0 as usize) >= graph.len() {
        return Err(Rank4Undecided::Undeclared);
    }
    let q = &graph.node(q_id).shape;
    if q.rank() != 4 {
        return Err(Rank4Undecided::Undeclared);
    }
    let (Some(axis1), Some(axis2)) = (static_dim(q.dim(1)), static_dim(q.dim(2))) else {
        return Err(Rank4Undecided::NonStatic);
    };
    if axis1 != heads {
        return Ok(Rank4Layout::RowsFirst);
    }
    if axis2 != heads {
        return Ok(Rank4Layout::HeadsFirst);
    }
    match declared_rank4_layout(graph, q_id, heads, head_dim) {
        Ok(Some(layout)) => Ok(layout),
        Ok(None) => Err(Rank4Undecided::Undeclared),
        Err(()) => Err(Rank4Undecided::NonStatic),
    }
}

/// Strides passed to GPU attention kernels (Q/K/V/out + mask).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionLaunchStrides {
    pub q_batch: u32,
    pub q_head: u32,
    pub q_seq: u32,
    pub k_batch: u32,
    pub k_head: u32,
    pub k_seq: u32,
    pub v_batch: u32,
    pub v_head: u32,
    pub v_seq: u32,
    pub o_batch: u32,
    pub o_head: u32,
    pub o_seq: u32,
    pub mask_batch: u32,
    pub mask_head: u32,
    pub mask_q: u32,
    pub mask_k: u32,
}

/// Canonical `[B, H, S_q, S_k]` mask strides (unused when mask_kind is causal/none).
pub fn mask_strides_bhsd(heads: u32, seq_q: u32, seq_k: u32) -> (u32, u32, u32, u32) {
    (heads * seq_q * seq_k, seq_q * seq_k, seq_k, 1)
}

pub fn mask_strides_for_shape(
    m_dims: &[Dim],
    heads: u32,
    seq_q: u32,
    seq_k: u32,
) -> (u32, u32, u32, u32) {
    let dim = |i: usize| m_dims[i].unwrap_static() as u32;
    // `stride` unless this axis is broadcast, in which case 0.
    let bc = |d: u32, stride: u32| if d == 1 { 0 } else { stride };
    match m_dims.len() {
        2 => (bc(dim(0), dim(1)), 0, 0, bc(dim(1), 1)),
        3 => (
            bc(dim(0), dim(1) * dim(2)),
            0,
            bc(dim(1), dim(2)),
            bc(dim(2), 1),
        ),
        4 => (
            bc(dim(0), dim(1) * dim(2) * dim(3)),
            bc(dim(1), dim(2) * dim(3)),
            bc(dim(2), dim(3)),
            bc(dim(3), 1),
        ),
        _ => mask_strides_bhsd(heads, seq_q, seq_k),
    }
}

/// Q/K/V/out strides for a forward attention launch.
pub fn attention_launch_strides(
    geom: AttentionGeom,
    q_shape: &[Dim],
    k_shape: &[Dim],
    v_shape: &[Dim],
    out_shape: &[Dim],
    mask_shape: Option<&[Dim]>,
) -> AttentionLaunchStrides {
    let h = geom.heads as u32;
    let hd = geom.head_dim as u32;
    let sq = geom.seq_q as u32;
    let sk = geom.seq_k as u32;
    let stride = |shape: &[Dim], seq: u32| strides_for_shape(shape, h, hd, seq, geom.bhsd);
    let (qb, qh, qs) = stride(q_shape, sq);
    let (kb, kh, ks) = stride(k_shape, sk);
    let (vb, vh, vs) = stride(v_shape, sk);
    let (ob, oh, os) = stride(out_shape, sq);
    let (mb, mh, mq, mk) = mask_shape
        .map(|m| mask_strides_for_shape(m, h, sq, sk))
        .unwrap_or_else(|| mask_strides_bhsd(h, sq, sk));
    AttentionLaunchStrides {
        q_batch: qb,
        q_head: qh,
        q_seq: qs,
        k_batch: kb,
        k_head: kh,
        k_seq: ks,
        v_batch: vb,
        v_head: vh,
        v_seq: vs,
        o_batch: ob,
        o_head: oh,
        o_seq: os,
        mask_batch: mb,
        mask_head: mh,
        mask_q: mq,
        mask_k: mk,
    }
}

/// Per-axis strides (batch, head, seq) in f32 elements for `[B, H, S, D]`.
pub fn strides_bhsd(heads: u32, head_dim: u32, seq_extent: u32) -> (u32, u32, u32) {
    let hd = heads * head_dim;
    (hd * seq_extent, seq_extent * head_dim, head_dim)
}

/// Per-axis strides (batch, head, seq) in f32 elements for `[B, S, H, D]`.
pub fn strides_bshd(heads: u32, head_dim: u32, seq_extent: u32) -> (u32, u32, u32) {
    let hd = heads * head_dim;
    (seq_extent * hd, head_dim, hd)
}

/// Strides for a tensor with the given rank and layout flag.
pub fn strides_for_shape(
    shape: &[Dim],
    heads: u32,
    head_dim: u32,
    seq_extent: u32,
    bhsd: bool,
) -> (u32, u32, u32) {
    let last = shape[shape.len() - 1].unwrap_static() as u32;
    let hd_total = heads * head_dim;
    if (shape.len() == 3 && last == hd_total) || (shape.len() == 4 && !bhsd) {
        strides_bshd(heads, head_dim, seq_extent)
    } else {
        strides_bhsd(heads, head_dim, seq_extent)
    }
}

/// `FMB → [B,S,3,H,D] → Narrow×3 (axis 2) → Attention` packed QKV pattern.
/// Returns `(parent, head_width_elems, [q_narrow, k_narrow, v_narrow])`.
pub fn detect_packed_bshd_qkv_attention(
    graph: &Graph,
    q_id: NodeId,
    k_id: NodeId,
    v_id: NodeId,
) -> Option<(NodeId, usize, [NodeId; 3])> {
    fn narrow_on_axis_2(graph: &Graph, id: NodeId) -> Option<(NodeId, usize, usize, NodeId)> {
        let mut cur = id;
        loop {
            let node = graph.node(cur);
            match &node.op {
                Op::Reshape { .. } | Op::Cast { .. } => {
                    if node.inputs.is_empty() {
                        return None;
                    }
                    cur = node.inputs[0];
                }
                Op::Narrow {
                    axis: 2,
                    start,
                    len,
                } => {
                    if node.inputs.is_empty() {
                        return None;
                    }
                    return Some((node.inputs[0], *start, *len, cur));
                }
                _ => return None,
            }
        }
    }
    let (parent, qs, ql, q_n) = narrow_on_axis_2(graph, q_id)?;
    let (parent_k, ks, kl, k_n) = narrow_on_axis_2(graph, k_id)?;
    let (parent_v, vs, vl, v_n) = narrow_on_axis_2(graph, v_id)?;
    if parent != parent_k || parent != parent_v {
        return None;
    }
    if qs != 0 || ks != 1 || vs != 2 {
        return None;
    }
    if ql != kl || ql != vl {
        return None;
    }
    let p_shape = graph.node(parent).shape.dims();
    if p_shape.len() != 5 || p_shape[2].unwrap_static() != 3 {
        return None;
    }
    let head_width = ql * p_shape[3].unwrap_static() * p_shape[4].unwrap_static();
    Some((parent, head_width, [q_n, k_n, v_n]))
}

pub fn packed_bshd_narrow_elidable(
    graph: &crate::Graph,
    narrow_id: NodeId,
    attn_id: NodeId,
) -> bool {
    use crate::op::Op;
    use std::collections::HashSet;

    let mut stack = vec![narrow_id];
    let mut seen = HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if graph.outputs.contains(&id) {
            return false;
        }
        for user in graph.users(id) {
            if user == attn_id {
                continue;
            }
            match &graph.node(user).op {
                Op::Reshape { .. } | Op::Cast { .. } => stack.push(user),
                Op::Attention { .. } => {}
                _ => return false,
            }
        }
    }
    true
}

/// Strides for reading Q/K/V from a packed `[B,S,3,H,D]` parent (CPU fused_strided_attn).
pub fn packed_bshd_qkv_strides(head_width: usize, head_dim: u32, seq_q: u32) -> (u32, u32, u32) {
    let pack_seq = head_width as u32 * 3;
    (seq_q * pack_seq, head_dim, pack_seq)
}

/// Reference SDPA on separate `[B,S,H,D]` tensors (backend parity tests).
pub fn cpu_attention_bshd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    seq: usize,
    num_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let hs = num_heads * head_dim;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; batch * seq * hs];
    for bi in 0..batch {
        for qi in 0..seq {
            for hi in 0..num_heads {
                let q_base = bi * seq * hs + qi * hs + hi * head_dim;
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                let mut acc = vec![0.0f32; head_dim];
                for ki in 0..seq {
                    let k_base = bi * seq * hs + ki * hs + hi * head_dim;
                    let mut score = 0.0f32;
                    for d in 0..head_dim {
                        score += q[q_base + d] * k[k_base + d];
                    }
                    score *= scale;
                    let m_new = m.max(score);
                    let e_old = (m - m_new).exp();
                    let e_cur = (score - m_new).exp();
                    l = e_old * l + e_cur;
                    let v_base = bi * seq * hs + ki * hs + hi * head_dim;
                    for d in 0..head_dim {
                        acc[d] = e_old * acc[d] + e_cur * v[v_base + d];
                    }
                    m = m_new;
                }
                let inv_l = 1.0 / l;
                let o_base = bi * seq * hs + qi * hs + hi * head_dim;
                for d in 0..head_dim {
                    out[o_base + d] = acc[d] * inv_l;
                }
            }
        }
    }
    out
}

/// Reference SDPA reading Q/K/V from packed `[B,S,3,H,D]` row-major storage.
pub fn cpu_attention_packed_bshd_qkv(
    packed: &[f32],
    batch: usize,
    seq: usize,
    num_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let hs = num_heads * head_dim;
    let qrs = hs * 3;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; batch * seq * hs];
    for bi in 0..batch {
        for hi in 0..num_heads {
            let mut qh = vec![0.0f32; seq * head_dim];
            let mut kh = vec![0.0f32; seq * head_dim];
            let mut vh = vec![0.0f32; seq * head_dim];
            for si in 0..seq {
                let q_off = bi * seq * qrs + si * qrs + hi * head_dim;
                let k_off = q_off + hs;
                let v_off = q_off + 2 * hs;
                qh[si * head_dim..(si + 1) * head_dim]
                    .copy_from_slice(&packed[q_off..q_off + head_dim]);
                kh[si * head_dim..(si + 1) * head_dim]
                    .copy_from_slice(&packed[k_off..k_off + head_dim]);
                vh[si * head_dim..(si + 1) * head_dim]
                    .copy_from_slice(&packed[v_off..v_off + head_dim]);
            }
            for qi in 0..seq {
                let o_off = bi * seq * hs + qi * hs + hi * head_dim;
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                let mut acc = vec![0.0f32; head_dim];
                for ki in 0..seq {
                    let mut score = 0.0f32;
                    for d in 0..head_dim {
                        score += qh[qi * head_dim + d] * kh[ki * head_dim + d];
                    }
                    score *= scale;
                    let m_new = m.max(score);
                    let e_old = (m - m_new).exp();
                    let e_cur = (score - m_new).exp();
                    l = e_old * l + e_cur;
                    for d in 0..head_dim {
                        acc[d] = e_old * acc[d] + e_cur * vh[ki * head_dim + d];
                    }
                    m = m_new;
                }
                let inv_l = 1.0 / l;
                for d in 0..head_dim {
                    out[o_off + d] = acc[d] * inv_l;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::op::{MaskKind, Op};
    use crate::{DType, Graph, GraphExt, Shape};

    #[test]
    fn bhsd_geom_detected_on_axis1_heads() {
        let f = DType::F32;
        let shape = Shape::new(&[2, 8, 64, 32], f);
        let geom = attention_geom(&shape, &shape, 8, 32);
        assert!(geom.bhsd);
        assert!(!geom.is_bshd());
        let (qb, qh, qs) = strides_bhsd(8, 32, 64);
        assert_eq!(
            (qb, qh, qs),
            strides_for_shape(shape.dims(), 8, 32, 64, true)
        );
    }

    #[test]
    fn narrow_elidable_only_when_not_graph_output() {
        let (b, s, nh, dh) = (1usize, 4, 2, 3);
        let hd = nh * dh;
        let f = DType::F32;
        let mut g = Graph::new("packed_qkv");
        let x = g.input("x", Shape::new(&[b, s, hd], f));
        let w = g.param("w", Shape::new(&[hd, 3 * hd], f));
        let qkv = g.add_node(
            Op::FusedMatMulBiasAct { activation: None },
            vec![x, w],
            Shape::new(&[b, s, 3 * hd], f),
        );
        let qkv4 = g.reshape_(qkv, vec![b as i64, s as i64, 3, nh as i64, dh as i64]);
        let q0 = g.narrow_(qkv4, 2, 0, 1);
        let k0 = g.narrow_(qkv4, 2, 1, 1);
        let v0 = g.narrow_(qkv4, 2, 2, 1);
        let q = g.reshape_(q0, vec![b as i64, s as i64, nh as i64, dh as i64]);
        let k = g.reshape_(k0, vec![b as i64, s as i64, nh as i64, dh as i64]);
        let v = g.reshape_(v0, vec![b as i64, s as i64, nh as i64, dh as i64]);
        let attn = g.add_node(
            Op::Attention {
                num_heads: nh,
                head_dim: dh,
                v_head_dim: None,
                mask_kind: MaskKind::None,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q, k, v],
            Shape::new(&[b, s, nh, dh], f),
        );
        g.set_outputs(vec![q]);
        assert!(!packed_bshd_narrow_elidable(&g, q0, attn));
        assert!(packed_bshd_narrow_elidable(&g, k0, attn));
        assert!(packed_bshd_narrow_elidable(&g, v0, attn));
    }
}
