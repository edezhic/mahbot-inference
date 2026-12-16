// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(unsafe_op_in_unsafe_fn)]

//! Attention: the SDPA thunk's mask synthesis and key span, and the fused attention block.
//!
//! Every route the product can take stops at the keys its mask hides, and the bound is that same
//! mask: a `SlidingWindow(w)` kind reaches back `w` keys from the row, and a `Custom` mask's first
//! visible key is where the walk starts. The BLAS route (the product's prompt and decode) walks the
//! query in blocks of `SCORE_BLOCK_ROWS` rows and reads each block's `[lo, hi)` span; the NEON route
//! (one batch, `max(q, k)` within `RLX_SDPA_THRESHOLD`) walks the same blocks and reads each row's
//! span whole, with the keys outside it pre-filled as masked; the head-major route reads the span a
//! row at a time; the x86 live-key decode route compacts to the keys the mask keeps. So the scratch
//! is bounded by the block rather than by the query's square — a whole-context prompt that reads
//! every key would otherwise be the largest term on the processor. A `Bias` mask keeps its
//! `q_s × k_s` matrix — its branch adds the whole bias in one piece — and so does a window at least
//! as wide as the query, which the window bounds. Three paths also read every key: the f64 reference
//! kernels (`src/f64_kernels.rs`, the reproducible path); `Op::FusedAttentionBlock`, the prefill-only
//! fused-qkv layout this family never emits; and `Thunk::FusedAttnBlock`, the thunk-level prefill
//! fusion that rebuilds a matching QKV→rope→attention chain and asks for no span — none of them is a
//! route a windowed layer takes.
//!
//! A bound changes how a row's summation groups — a block's span is one gemm and one softmax — but
//! every key it leaves out is one the mask hides, and a hidden key's weight is exactly zero, so the
//! answer and the tokens that come out are the ones the unbounded walk gave.
//!
//! A ringed plane is the one thing that moves a row: the span still leaves out only hidden keys, but
//! the keys it keeps reach the sum in the plane's slot order rather than the position's, so a
//! wrapped plane's rounding can differ from an unringed one's. The span itself stays contiguous —
//! `key_span` walks from the first visible key to the end — so a ring's hole in the middle of it is
//! stood down by the mask as any other hidden key is, or, on the x86 live-key route, dropped from
//! the live set before the walk; no route here may assume the keys a mask keeps are one run.
use crate::thunk::*;

/// The first key a `Custom` mask keeps. Every key below it is hidden by that same mask, so a walk
/// may start there, and a mask that hides everything answers `mask.len()` — nothing to start at.
#[inline]
pub(crate) fn mask_floor(mask: &[f32], thr: f32) -> usize {
    mask.iter().position(|&m| m >= thr).unwrap_or(mask.len())
}

/// The keys one query row may read, `[lo, hi)` in absolute key indices: a causal window reaches back
/// `window` keys and no further forward than the row itself, and a `Custom` mask's floor (see
/// [`mask_floor`]) can only raise the low edge. A kind without such an edge reads the whole range.
#[inline]
pub(crate) fn key_span(
    abs_q: usize,
    k_s: usize,
    kind: mahbot_rlx_ir::op::MaskKind,
    floor: usize,
) -> (usize, usize) {
    match kind {
        mahbot_rlx_ir::op::MaskKind::SlidingWindow(w) => {
            let (lo, hi) = (abs_q.saturating_sub(w), (abs_q + 1).min(k_s));
            // A query past the cache's last key has no window over it: the mask hides every key, so
            // the row reads the whole range and answers what the unbounded walk answered.
            if lo < hi { (lo, hi) } else { (0, k_s) }
        }
        // A mask that keeps nothing bounds nothing: the walk is the whole range, and the softmax
        // answers over the keys the mask hides exactly as it did before there was a span.
        mahbot_rlx_ir::op::MaskKind::Custom if floor < k_s => (floor, k_s),
        _ => (0, k_s),
    }
}

/// Apply a synthetic (kernel-generated) attention mask to a `[q_seq, k_seq]` scores matrix whose first
/// column is the absolute key `k_base`, for queries starting at the absolute position `q_offset`.
#[inline]
pub(crate) fn apply_synthetic_mask(
    scores: &mut [f32],
    q_seq: usize,
    k_seq: usize,
    q_offset: usize,
    k_base: usize,
    kind: mahbot_rlx_ir::op::MaskKind,
) {
    let neg = crate::config::RuntimeConfig::global().attn_mask_neg_inf;
    for qi in 0..q_seq {
        apply_synthetic_mask_row(
            &mut scores[qi * k_seq..][..k_seq],
            q_offset + qi,
            k_base,
            neg,
            kind,
        );
    }
}

/// [`apply_synthetic_mask`] for one row whose query position is `abs_q` and whose column `0` is the
/// absolute key `k_base`: the key the row sits at, from which each mask kind derives its own window.
#[inline]
pub(crate) fn apply_synthetic_mask_row(
    row: &mut [f32],
    abs_q: usize,
    k_base: usize,
    neg: f32,
    kind: mahbot_rlx_ir::op::MaskKind,
) {
    let k_seq = row.len();
    // Only a `SlidingWindow` is ever bounded, so it is the only kind whose columns can start at a key
    // other than 0; the others derive their edges from absolute positions and would mask the wrong
    // columns under a base.
    debug_assert!(
        k_base == 0 || matches!(kind, mahbot_rlx_ir::op::MaskKind::SlidingWindow(_)),
        "only a sliding-window mask is offset by a key base"
    );
    match kind {
        mahbot_rlx_ir::op::MaskKind::None
        | mahbot_rlx_ir::op::MaskKind::Custom
        | mahbot_rlx_ir::op::MaskKind::Bias => {}
        mahbot_rlx_ir::op::MaskKind::Causal => {
            row[(abs_q + 1).min(k_seq)..].fill(neg);
        }
        mahbot_rlx_ir::op::MaskKind::SlidingWindow(w) => {
            let lo = abs_q.saturating_sub(w).saturating_sub(k_base).min(k_seq);
            let hi = (abs_q + 1).saturating_sub(k_base).min(k_seq);
            row[..lo].fill(neg);
            row[hi..].fill(neg);
        }
        mahbot_rlx_ir::op::MaskKind::Window(w) => {
            row[..abs_q.saturating_sub(w).min(k_seq)].fill(neg);
            row[(abs_q + w + 1).min(k_seq)..].fill(neg);
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_axial_rope2d(
    node: &mahbot_rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<mahbot_rlx_ir::RngOptions>>,
    rng: mahbot_rlx_ir::RngOptions,
) -> Thunk {
    let Op::AxialRope2d {
        end_x,
        end_y,
        head_dim,
        num_heads,
        theta,
        repeat_factor,
    } = &node.op
    else {
        unreachable!()
    };
    {
        let in_shape = &graph.node(node.inputs[0]).shape;
        let batch = in_shape.dim(0).unwrap_static() as u32;
        let seq = in_shape.dim(1).unwrap_static() as u32;
        let hidden = in_shape.dim(2).unwrap_static() as u32;
        Thunk::AxialRope2d {
            src: node_offset(arena, node.inputs[0]),
            dst: node_offset(arena, node.id),
            batch,
            seq,
            hidden,
            end_x: *end_x as u32,
            end_y: *end_y as u32,
            head_dim: *head_dim as u32,
            num_heads: *num_heads as u32,
            theta: *theta,
            repeat_factor: *repeat_factor as u32,
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_attention(
    node: &mahbot_rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<mahbot_rlx_ir::RngOptions>>,
    rng: mahbot_rlx_ir::RngOptions,
) -> Thunk {
    let Op::Attention {
        num_heads,
        head_dim,
        v_head_dim,
        mask_kind,
        score_scale,
        attn_logit_softcap,
        kv_pack,
        ..
    } = &node.op
    else {
        unreachable!()
    };
    // V/output per-head width; == head_dim unless asymmetric (MLA).
    let v_head_dim = v_head_dim.unwrap_or(*head_dim);
    {
        // Layout dispatch: rank-4 input could be either `[B, S, H, D]` (CPU's historical convention) or `[B,
        // H, S, D]` (the convention the GPU backend shares).
        let q_shape = &graph.node(node.inputs[0]).shape;
        let k_shape = &graph.node(node.inputs[1]).shape;
        let rank = q_shape.rank();
        let (batch, seq, kv_seq, bhsd) = if rank == 4 {
            let d1 = q_shape.dim(1).unwrap_static();
            let d2 = q_shape.dim(2).unwrap_static();
            // The shared rank-4 reading: the extents, and where they coincide what the graph
            // declares. A coincident query nothing settles reads heads-first, the CPU's own
            // historical reading.
            let heads_first =
                mahbot_rlx_ir::rank4_layout(graph, node.inputs[0], *num_heads, *head_dim)
                    .map_or(true, |layout| {
                        layout == mahbot_rlx_ir::Rank4Layout::HeadsFirst
                    });
            if heads_first {
                // [B, H, S, D]
                (
                    q_shape.dim(0).unwrap_static(),
                    d2,
                    k_shape.dim(2).unwrap_static(),
                    true,
                )
            } else {
                // [B, S, H, D]
                (
                    q_shape.dim(0).unwrap_static(),
                    d1,
                    k_shape.dim(1).unwrap_static(),
                    false,
                )
            }
        } else if rank >= 3 {
            (
                q_shape.dim(0).unwrap_static(),
                q_shape.dim(1).unwrap_static(),
                k_shape.dim(1).unwrap_static(),
                false,
            )
        } else {
            (
                1,
                q_shape.dim(0).unwrap_static(),
                k_shape.dim(0).unwrap_static(),
                false,
            )
        };
        let (m_b, m_h, m_q, m_k, m_elems) = if matches!(
            mask_kind,
            mahbot_rlx_ir::op::MaskKind::Custom | mahbot_rlx_ir::op::MaskKind::Bias
        ) && node.inputs.len() > 3
        {
            let mask_shape = &graph.node(node.inputs[3]).shape;
            let (mb, mh, mq, mk) = mahbot_rlx_ir::mask_strides_for_shape(
                mask_shape.dims(),
                *num_heads as u32,
                seq as u32,
                kv_seq as u32,
            );
            (
                mb,
                mh,
                mq,
                mk,
                mask_shape.num_elements().unwrap_or(0) as u32,
            )
        } else {
            (0, 0, 0, 1, 0)
        };
        let mask_off = if matches!(
            mask_kind,
            mahbot_rlx_ir::op::MaskKind::Custom | mahbot_rlx_ir::op::MaskKind::Bias
        ) && node.inputs.len() > 3
        {
            node_offset(arena, node.inputs[3])
        } else {
            0
        };
        let hs = (*num_heads * *head_dim) as u32;
        // GQA/MQA: KV-head count from K's element count over B·S_k·D (layout- independent). A packed
        // plane's row is bytes, so its element count cannot answer this — the pack states the heads.
        let k_numel = k_shape
            .num_elements()
            .unwrap_or(batch * kv_seq * *num_heads * *head_dim);
        let nkv = match kv_pack {
            Some(pack) => pack.kv_heads as u32,
            None => (k_numel / (batch.max(1) * kv_seq.max(1) * (*head_dim).max(1))).max(1) as u32,
        };
        let kv_hs = nkv * *head_dim as u32;
        let kv_hs_v = nkv * v_head_dim as u32; // V rows are v_head_dim-wide
        // The plane's own width: a packed half cache is read where it lies, and a slot the plan
        // widened is read as the f32 it holds.
        let (k_dtype, v_dtype) = (k_shape.dtype(), graph.node(node.inputs[2]).shape.dtype());
        let half = |dt: mahbot_rlx_ir::DType| dt == mahbot_rlx_ir::DType::F16;
        let bf16 = |dt: mahbot_rlx_ir::DType| dt == mahbot_rlx_ir::DType::BF16;
        let codes = |dt: mahbot_rlx_ir::DType| dt == mahbot_rlx_ir::DType::U8;
        let (k_wide, v_wide) = (
            slot_is_widened(graph, arena, node.inputs[1]),
            slot_is_widened(graph, arena, node.inputs[2]),
        );
        // Codes and words are not interchangeable: only the packed route reads a u8 plane, and the
        // routes below would walk four times its slot. A packed pair is one head layout on both
        // sides, so an asymmetric value width is refused here too.
        if bf16(k_dtype)
            || bf16(v_dtype)
            || half(k_dtype) != half(v_dtype)
            || k_wide != v_wide
            || codes(k_dtype) != kv_pack.is_some()
            || codes(v_dtype) != kv_pack.is_some()
            || (kv_pack.is_some() && v_head_dim != *head_dim)
        {
            panic!(
                "attention node {} reads a {k_dtype:?} key plane and a {v_dtype:?} value plane, and its plan stores the pair at one width — f32, f16 or packed codes, a packed pair being one {head_dim}-wide head layout",
                node.id.0
            );
        }
        if let Some(pack) = kv_pack {
            let v_shape = &graph.node(node.inputs[2]).shape;
            // The pack's own geometry (its block, head width and KV heads) first, then the step's:
            // the pack's head is the step's, the query heads group its KV heads, both planes' rows
            // are the pack's bytes, and the strides are the row-major ones.
            if let Some(message) = pack.geometry_error() {
                panic!("attention node {}: a pack that {message}", node.id.0);
            }
            assert!(
                pack.head_dim == *head_dim
                    && (*num_heads).is_multiple_of(pack.kv_heads)
                    && k_shape.dims().last().is_some_and(|d| {
                        d.is_static() && d.unwrap_static() == pack.row_bytes()
                    })
                    && v_shape.dims().last().is_some_and(|d| {
                        d.is_static() && d.unwrap_static() == pack.row_bytes()
                    })
                    && !bhsd,
                "attention node {}: a pack of {}-element blocks at head width {} and {} KV heads \
                 does not hold a {}-head query row in the row-major layout the packed strides state",
                node.id.0,
                pack.block,
                pack.head_dim,
                pack.kv_heads,
                *num_heads,
            );
        }
        let (k_row_stride, v_row_stride) = match kv_pack {
            Some(pack) => {
                let row = pack.row_bytes() as u32;
                (row, row)
            }
            None => (kv_hs, kv_hs_v),
        };
        Thunk::Attention {
            q: node_offset(arena, node.inputs[0]),
            k: node_offset(arena, node.inputs[1]),
            v: node_offset(arena, node.inputs[2]),
            mask: mask_off,
            out: node_offset(arena, node.id),
            batch: batch as u32,
            seq: seq as u32,
            kv_seq: kv_seq as u32,
            heads: *num_heads as u32,
            kv_heads: nkv,
            head_dim: *head_dim as u32,
            v_head_dim: v_head_dim as u32,
            mask_kind: *mask_kind,
            mask_batch_stride: m_b,
            mask_head_stride: m_h,
            mask_query_stride: m_q,
            mask_key_stride: m_k,
            mask_elems: m_elems,
            scale: score_scale.unwrap_or((*head_dim as f32).powf(-0.5)),
            softcap: attn_logit_softcap.unwrap_or(0.0),
            // Defaults: each input is its own contiguous buffer with row stride = hidden. A packed
            // plane's row stride is bytes, not elements.
            q_row_stride: hs,
            k_row_stride,
            v_row_stride,
            bhsd,
            kv_half: half(k_dtype) && !k_wide,
            kv_pack: *kv_pack,
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_fused_attention_block(
    node: &mahbot_rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<mahbot_rlx_ir::RngOptions>>,
    rng: mahbot_rlx_ir::RngOptions,
) -> Thunk {
    let Op::FusedAttentionBlock {
        num_heads,
        head_dim,
        has_bias,
        has_rope,
    } = &node.op
    else {
        unreachable!()
    };
    {
        let x_shape = &graph.node(node.inputs[0]).shape;
        let (batch, seq) = if x_shape.rank() >= 3 {
            (
                x_shape.dim(0).unwrap_static(),
                x_shape.dim(1).unwrap_static(),
            )
        } else {
            let total = x_shape.num_elements().unwrap();
            let s = x_shape.dim(x_shape.rank() - 2).unwrap_static();
            (total / (s * num_heads * head_dim), s)
        };
        let hs = (*num_heads * *head_dim) as u32;
        // Inputs: hidden, qkv_w, out_w, mask, [qkv_b, out_b], [cos, sin]
        let mut idx = 4;
        let (qkv_b_off, out_b_off) = if *has_bias {
            let qb = node_offset(arena, node.inputs[idx]);
            let ob = node_offset(arena, node.inputs[idx + 1]);
            idx += 2;
            (qb, ob)
        } else {
            (0, 0)
        };
        let (cos_off, sin_off, cl) = if *has_rope {
            let c = node_offset(arena, node.inputs[idx]);
            let s = node_offset(arena, node.inputs[idx + 1]);
            let clen = get_len(graph, node.inputs[idx]);
            (c, s, clen as u32)
        } else {
            (0, 0, 0)
        };

        Thunk::FusedAttnBlock {
            hidden: node_offset(arena, node.inputs[0]),
            qkv_w: node_offset(arena, node.inputs[1]),
            out_w: node_offset(arena, node.inputs[2]),
            mask: node_offset(arena, node.inputs[3]),
            // The MIR `Op::FusedAttentionBlock` is emitted only for the BERT-style per-key padding mask (the MIR
            // fusion pass is `Custom`-only), so the buffer mask is authoritative here.
            mask_kind: mahbot_rlx_ir::op::MaskKind::Custom,
            out: node_offset(arena, node.id),
            qkv_b: qkv_b_off,
            out_b: out_b_off,
            cos: cos_off,
            sin: sin_off,
            cos_len: cl,
            batch: batch as u32,
            seq: seq as u32,
            hs,
            nh: *num_heads as u32,
            dh: *head_dim as u32,
            // The MIR `Op::FusedAttentionBlock` is BERT-shaped: hidden == hs.
            in_dim: hs,
            out_dim: hs,
            has_bias: *has_bias,
            has_rope: *has_rope,
            // The MIR `Op::FusedAttentionBlock` is BERT-only (NeoX rope).
            interleaved: false,
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_rope(
    node: &mahbot_rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<mahbot_rlx_ir::RngOptions>>,
    rng: mahbot_rlx_ir::RngOptions,
) -> Thunk {
    let Op::Rope {
        head_dim,
        n_rot,
        style,
    } = &node.op
    else {
        unreachable!()
    };
    {
        let x_shape = &graph.node(node.inputs[0]).shape;
        let (batch, seq, hidden) = if x_shape.rank() >= 3 {
            // `exec_rope` walks `[batch, seq, hidden]`: positions index the second-to-last axis and each row holds
            // `hidden / head_dim` heads.
            let rank = x_shape.rank();
            let hidden = x_shape.dim(rank - 1).unwrap_static();
            let seq = x_shape.dim(rank - 2).unwrap_static();
            let batch: usize = (0..rank - 2)
                .map(|i| x_shape.dim(i).unwrap_static())
                .product();
            (batch, seq, hidden)
        } else {
            let total = x_shape.num_elements().unwrap();
            (
                1,
                x_shape.dim(0).unwrap_static(),
                total / x_shape.dim(0).unwrap_static(),
            )
        };
        let cos_len = get_len(graph, node.inputs[1]);
        // The table's own row width (see `Thunk::Rope::cos_row_stride`).
        let cos_row_stride =
            mahbot_rlx_ir::shape::rope_table_stride(&graph.node(node.inputs[1]).shape, *n_rot)
                as u32;
        Thunk::Rope {
            src: node_offset(arena, node.inputs[0]),
            cos: node_offset(arena, node.inputs[1]),
            sin: node_offset(arena, node.inputs[2]),
            dst: node_offset(arena, node.id),
            batch: batch as u32,
            seq: seq as u32,
            hidden: hidden as u32,
            head_dim: *head_dim as u32,
            n_rot: *n_rot as u32,
            cos_len: cos_len as u32,
            cos_row_stride,
            // Default: source rows are tightly packed (rewritten by the Narrow→Rope fusion pass below if Rope ends
            // up reading from a wider parent like QKV).
            src_row_stride: hidden as u32,
            interleaved: matches!(style, mahbot_rlx_ir::op::RopeStyle::GptJ),
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_fused_swi_g_l_u(
    node: &mahbot_rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<mahbot_rlx_ir::RngOptions>>,
    rng: mahbot_rlx_ir::RngOptions,
) -> Thunk {
    let Op::FusedSwiGLU {
        cast_to: _,
        gate_first,
    } = &node.op
    else {
        unreachable!()
    };
    {
        let n_half = node.shape.dim(node.shape.rank() - 1).unwrap_static();
        let total = node.shape.num_elements().unwrap();
        Thunk::FusedSwiGLU {
            src: node_offset(arena, node.inputs[0]),
            dst: node_offset(arena, node.id),
            n_half: n_half as u32,
            total: total as u32,
            gate_first: *gate_first,
        }
    }
}

#[inline(always)]
pub(crate) fn exec_axial_rope2d(t: &Thunk, base: *mut u8) {
    let Thunk::AxialRope2d {
        src,
        dst,
        batch,
        seq,
        hidden,
        end_x,
        end_y,
        head_dim,
        num_heads,
        theta,
        repeat_factor,
    } = t
    else {
        unreachable!()
    };
    {
        let b = *batch as usize;
        let s = *seq as usize;
        let hdim = *head_dim as usize;
        let nh = *num_heads as usize;
        let plane = s * (*hidden as usize);
        // `base` is a byte pointer; advance per-batch by element-stride bytes.
        let plane_bytes = plane * std::mem::size_of::<f32>();
        unsafe {
            for bi in 0..b {
                let input = sl(*src, base.add(bi * plane_bytes), plane);
                let output = sl_mut(*dst, base.add(bi * plane_bytes), plane);
                let rotated = mahbot_rlx_ir::ops::axial_rope2d::apply_axial_rope2d(
                    input,
                    nh,
                    s,
                    hdim,
                    *end_x as usize,
                    *end_y as usize,
                    *theta,
                    *repeat_factor as usize,
                );
                output.copy_from_slice(&rotated);
            }
        }
    }
}

#[inline(always)]
pub(crate) fn exec_rope(t: &Thunk, base: *mut u8) {
    let Thunk::Rope {
        src,
        cos,
        sin,
        dst,
        batch,
        seq,
        hidden,
        head_dim,
        n_rot,
        cos_len,
        cos_row_stride,
        src_row_stride,
        interleaved,
    } = t
    else {
        unreachable!()
    };
    {
        let interleaved = *interleaved;
        let (b, s, hs, dh, nr) = (
            *batch as usize,
            *seq as usize,
            *hidden as usize,
            *head_dim as usize,
            *n_rot as usize,
        );
        let rot_half = nr / 2;
        let nh = hs / dh;
        let cl = *cos_len as usize;
        let src_rs = *src_row_stride as usize;
        // Row stride comes from the table's own last dimension.
        let tab_stride = (*cos_row_stride as usize).max(1);
        let cos_rows = cl / tab_stride;
        let per_token = cos_rows == b * s && cos_rows != s;
        unsafe {
            let x = sl(*src, base, b * s * src_rs);
            let cos_tab = sl(*cos, base, cl);
            let sin_tab = sl(*sin, base, cl);
            let out = sl_mut(*dst, base, b * s * hs);

            let total = b * s;
            let x_ptr = x.as_ptr() as usize;
            let o_ptr = out.as_mut_ptr() as usize;
            let c_ptr = cos_tab.as_ptr() as usize;
            let s_ptr = sin_tab.as_ptr() as usize;

            crate::pool::par_for(total, 4, &|off, cnt| {
                for idx in off..off + cnt {
                    let bi = idx / s;
                    let si = idx % s;
                    let tab_off = if per_token { idx } else { si } * tab_stride;

                    for hi in 0..nh {
                        let src_base = bi * s * src_rs + si * src_rs + hi * dh;
                        let dst_base = bi * s * hs + si * hs + hi * dh;
                        let xp = (x_ptr as *const f32).add(src_base);
                        let op = (o_ptr as *mut f32).add(dst_base);
                        let cp = (c_ptr as *const f32).add(tab_off);
                        let sp = (s_ptr as *const f32).add(tab_off);

                        if interleaved {
                            // GPT-J / llama.cpp-NORM: rotate adjacent pairs (2i, 2i+1) by angle i.
                            for i in 0..rot_half {
                                let x1 = *xp.add(2 * i);
                                let x2 = *xp.add(2 * i + 1);
                                let cv = *cp.add(i);
                                let sv = *sp.add(i);
                                *op.add(2 * i) = x1 * cv - x2 * sv;
                                *op.add(2 * i + 1) = x2 * cv + x1 * sv;
                            }
                        } else {
                            // HF / NeoX rotate-half: pair (i, i+rot_half).
                            for i in 0..rot_half {
                                let x1 = *xp.add(i);
                                let x2 = *xp.add(rot_half + i);
                                let cv = *cp.add(i);
                                let sv = *sp.add(i);
                                *op.add(i) = x1 * cv - x2 * sv;
                                *op.add(rot_half + i) = x2 * cv + x1 * sv;
                            }
                        }
                        for j in nr..dh {
                            *op.add(j) = *xp.add(j);
                        }
                    }
                }
            });
        }
    }
}

#[inline(always)]
pub(crate) fn exec_fused_swi_g_l_u(t: &Thunk, base: *mut u8) {
    let Thunk::FusedSwiGLU {
        src,
        dst,
        n_half,
        total,
        gate_first,
    } = t
    else {
        unreachable!()
    };
    {
        let n = *n_half as usize;
        let t = *total as usize;
        let outer = t / n;
        let in_total = outer * 2 * n;
        let gate_first = *gate_first;
        unsafe {
            let inp = sl(*src, base, in_total);
            let out = sl_mut(*dst, base, t);
            crate::kernels::swiglu_rows(inp, out, outer, n, gate_first);
        }
    }
}

/// Host axial 2-D RoPE for the unified-memory host fallback.
pub unsafe fn execute_axial_rope2d_f32(
    src: usize,
    dst: usize,
    batch: usize,
    seq: usize,
    hidden: usize,
    end_x: usize,
    end_y: usize,
    head_dim: usize,
    num_heads: usize,
    theta: f32,
    repeat_factor: usize,
    base: *mut u8,
) {
    let plane = seq * hidden;
    let plane_bytes = plane * std::mem::size_of::<f32>();
    for bi in 0..batch {
        let in_off = src + bi * plane_bytes;
        let input = unsafe { sl(in_off, base, plane) };
        let rotated = mahbot_rlx_ir::ops::axial_rope2d::apply_axial_rope2d(
            input,
            num_heads,
            seq,
            head_dim,
            end_x,
            end_y,
            theta,
            repeat_factor,
        );
        let out_off = dst + bi * plane_bytes;
        let output = unsafe { sl_mut(out_off, base, plane) };
        output.copy_from_slice(&rotated);
    }
}
