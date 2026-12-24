// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! IR-level "unfusion" pass for the wgpu backend.
//!
//! Decomposes composed ops into primitives and gives Binary a
//! broadcast prologue when input shapes mismatch. Device divergence is confined
//! to [`DecomposePolicy`]; the default is a neutral all-off policy. The processor
//! does not run [`unfuse`] (it uses `mahbot_rlx_fusion::unfuse::unfuse_fused_ops`),
//! but still uses [`simple_broadcast`].

use std::collections::HashMap;

use mahbot_rlx_ir::op::{Activation, BinaryOp, MaskKind};
use mahbot_rlx_ir::{DType, Graph, NodeId, Op, Shape};

/// Knobs that steer the decompose pass; wgpu overrides only the decisions
/// where its lowering diverges.
pub trait DecomposePolicy {
    fn should_unfuse(&self, op: &Op) -> bool {
        match op {
            Op::FusedSwiGLU { .. } => !self.swiglu_native(),
            _ => false,
        }
    }

    /// Keep `Op::FusedSwiGLU` for a native kernel; default decomposes to Narrow + Silu + Mul.
    fn swiglu_native(&self) -> bool {
        false
    }

    /// True when the backend's `Op::Binary` kernel broadcasts via `(i/rep)%len`
    /// itself, so no `Expand` prologue is needed. See [`simple_broadcast`].
    fn binary_broadcast_native(&self) -> bool {
        false
    }

    /// True when the Attention kernel reads rank-3 `[B, S, H·D]` via per-axis
    /// strides, skipping the rank-4 promotion. Default: false ⇒ materialize rank-4.
    fn attention_accepts_rank3(&self) -> bool {
        false
    }
}

pub fn unfuse(graph: Graph, policy: &dyn DecomposePolicy) -> Graph {
    // Rebuild only when some op needs rewriting: the element-wise kernels are
    // strict-shape-matched, so a shape mismatch needs a broadcast prologue.
    let needs_rewrite = graph.nodes().iter().any(|n| {
        policy.should_unfuse(&n.op)
            || needs_broadcast_prologue(&graph, n, policy)
            || needs_attn_rank3_promotion(&graph, n)
    });
    if !needs_rewrite {
        return graph;
    }

    let mut out = Graph::new(&graph.name);
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();

    for node in graph.nodes() {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|&id| id_map[&id]).collect();

        let new_id = match &node.op {
            Op::FusedSwiGLU { gate_first, .. } => expand_swiglu(
                &mut out,
                &graph,
                node.inputs[0],
                &new_inputs,
                &node.shape,
                *gate_first,
            ),
            // Promote rank-3 [B, S, H*D] Attention inputs to rank-4 unless the
            // kernel accepts rank-3.
            Op::Attention {
                num_heads,
                head_dim,
                v_head_dim,
                mask_kind,
                score_scale,
                attn_logit_softcap,
                kv_pack,
                ..
            } => {
                let q_dims = graph.node(node.inputs[0]).shape.dims();
                // A packed plane is bytes a head, not a head of elements, so it is read in the
                // rank-3 spelling it was written in and the rank-4 promotion does not apply.
                if q_dims.len() == 3 && kv_pack.is_none() {
                    // Trap: the rank-4 promotion reshapes V with `head_dim` and
                    // cannot express an asymmetric (MLA) v_head_dim.
                    assert!(
                        v_head_dim.is_none_or(|v| v == *head_dim)
                            || policy.attention_accepts_rank3(),
                        "unfuse: asymmetric v_head_dim (MLA) needs a rank-3-capable \
                         Attention kernel (rank-4 promotion can't reshape asymmetric V)"
                    );
                    expand_attention_rank3(
                        &mut out,
                        &graph,
                        &node.inputs,
                        &new_inputs,
                        &node.shape,
                        *num_heads,
                        *head_dim,
                        *v_head_dim,
                        *mask_kind,
                        *score_scale,
                        *attn_logit_softcap,
                        policy,
                    )
                } else {
                    out.add_node(node.op.clone(), new_inputs, node.shape.clone())
                }
            }
            // Element-wise kernels are strict-shape-matched; others auto-broadcast.
            Op::Binary(_) => {
                // A lane-wise Expand would corrupt the interleaved `[re, im]` lanes;
                // the backend's complex kernel broadcasts in complex-element units.
                if node.shape.dtype().is_complex() {
                    out.add_node(node.op.clone(), new_inputs, node.shape.clone())
                } else {
                    let native = matches!(node.op, Op::Binary(_))
                        && policy.binary_broadcast_native()
                        && node.inputs.iter().all(|&id| {
                            simple_broadcast(&node.shape, &graph.node(id).shape).is_some()
                        });
                    if native {
                        out.add_node(node.op.clone(), new_inputs, node.shape.clone())
                    } else {
                        let broadcasted = broadcast_inputs(&mut out, &new_inputs, &node.shape);
                        out.add_node(node.op.clone(), broadcasted, node.shape.clone())
                    }
                }
            }
            _ => out.add_node(node.op.clone(), new_inputs, node.shape.clone()),
        };
        id_map.insert(node.id, new_id);
    }

    out.set_outputs(graph.outputs.iter().map(|&id| id_map[&id]).collect());
    elide_layout_preserving_transposes(out)
}

/// Rewrite layout-preserving `Transpose` nodes into zero-copy `Reshape`s: a
/// permutation whose axes of size > 1 keep their relative order moves only
/// row-major bytes, so the rewrite is bit-identical and drops a copy kernel.
///
/// `RLX_DISABLE_TRANSPOSE_ELISION=1` keeps the transposes (A/B + safety valve).
pub fn elide_layout_preserving_transposes(mut graph: Graph) -> Graph {
    if mahbot_rlx_ir::env::flag("RLX_DISABLE_TRANSPOSE_ELISION") {
        return graph;
    }
    let mut rewrites: Vec<(NodeId, Vec<i64>)> = Vec::new();
    for node in graph.nodes() {
        let Op::Transpose { perm } = &node.op else {
            continue;
        };
        // Complex tensors pack `[re, im]` lanes innermost; leave them to the
        // backend's lane-aware kernel.
        if node.shape.dtype().is_complex() {
            continue;
        }
        let in_shape = &graph.node(node.inputs[0]).shape;
        if !in_shape.is_static() || perm.len() != in_shape.rank() {
            continue;
        }
        let in_dims: Vec<usize> = in_shape.static_dims();
        // Layout-preserving ⇔ the axes of size > 1 keep ascending original order.
        let non_unit: Vec<usize> = (0..in_dims.len()).filter(|&i| in_dims[i] != 1).collect();
        let permuted: Vec<usize> = perm.iter().copied().filter(|&i| in_dims[i] != 1).collect();
        if non_unit != permuted {
            continue;
        }
        let new_shape: Vec<i64> = perm.iter().map(|&i| in_dims[i] as i64).collect();
        rewrites.push((node.id, new_shape));
    }
    for (id, new_shape) in rewrites {
        graph.node_mut(id).op = Op::Reshape { new_shape };
    }
    graph
}

/// Collapse redundant `Reshape`s and drop the ones that become dead.
///
/// wgpu aliases a view onto its parent's slot, so a long no-op reshape chain
/// defeats slot reuse; eliding it tightens liveness and the arena.
pub fn collapse_reshapes(graph: Graph) -> Graph {
    use std::collections::HashSet;
    let resolve = |redir: &HashMap<NodeId, NodeId>, mut id: NodeId| -> NodeId {
        while let Some(&r) = redir.get(&id) {
            id = r;
        }
        id
    };
    let mut redir: HashMap<NodeId, NodeId> = HashMap::new();
    for node in graph.nodes() {
        if matches!(node.op, Op::Reshape { .. }) {
            let src = resolve(&redir, node.inputs[0]);
            if graph.node(src).shape.dims() == node.shape.dims() {
                redir.insert(node.id, src);
            }
        }
    }
    if redir.is_empty() {
        return graph;
    }
    // Reachability (through redirects) from the outputs, for DCE.
    let mut keep: HashSet<NodeId> = HashSet::new();
    let mut stack: Vec<NodeId> = graph.outputs.iter().map(|&o| resolve(&redir, o)).collect();
    while let Some(id) = stack.pop() {
        if !keep.insert(id) {
            continue;
        }
        for &inp in &graph.node(id).inputs {
            stack.push(resolve(&redir, inp));
        }
    }
    let mut out = Graph::new(&graph.name);
    let mut map: HashMap<NodeId, NodeId> = HashMap::new();
    for node in graph.nodes() {
        if redir.contains_key(&node.id) || !keep.contains(&node.id) {
            continue;
        }
        let new_inputs: Vec<NodeId> = node
            .inputs
            .iter()
            .map(|&i| map[&resolve(&redir, i)])
            .collect();
        let nid = out.add_node(node.op.clone(), new_inputs, node.shape.clone());
        map.insert(node.id, nid);
    }
    out.set_outputs(
        graph
            .outputs
            .iter()
            .map(|&o| map[&resolve(&redir, o)])
            .collect(),
    );
    out
}

/// A broadcast expressible as one contiguous run of `len` values, each repeated
/// `rep` times: `idx = (i / rep) % len`.
///
/// Trap: this is not the plain `i % n` some kernels use — for a `[1,C,1]` bias
/// against `[1,C,T]`, `i % C` walks the channel with time and corrupts it.
pub fn simple_broadcast(target: &Shape, src: &Shape) -> Option<(u32, u32)> {
    let t: Vec<usize> = target.static_dims();
    let s0: Vec<usize> = src.static_dims();
    if s0.len() > t.len() || t.is_empty() {
        return None;
    }
    let mut s = vec![1usize; t.len() - s0.len()];
    s.extend(s0);
    if s.iter().zip(&t).any(|(a, b)| *a != 1 && a != b) {
        return None;
    }
    let Some(first) = s.iter().zip(&t).position(|(a, b)| a == b && *b != 1) else {
        return Some((1, 1)); // every axis is 1 — a scalar
    };
    let last = (first..t.len())
        .rfind(|&i| s[i] == t[i] && t[i] != 1)
        .unwrap_or(first);
    // The kept axes have to be contiguous, and nothing after them may be kept.
    if (first..=last).any(|i| s[i] != t[i]) || ((last + 1)..t.len()).any(|i| s[i] != 1) {
        return None;
    }
    let rep: usize = t[(last + 1)..].iter().product();
    let len: usize = t[first..=last].iter().product();
    Some((rep as u32, len as u32))
}

/// True if `node` is element-wise with mismatched input element counts.
fn needs_broadcast_prologue(
    graph: &Graph,
    node: &mahbot_rlx_ir::Node,
    policy: &dyn DecomposePolicy,
) -> bool {
    let is_elt = matches!(node.op, Op::Binary(_));
    if !is_elt {
        return false;
    }
    // Complex ops broadcast in complex-element units inside the backend's
    // complex kernel; a lane-wise Expand would corrupt the `[re, im]` pairing.
    if node.shape.dtype().is_complex() {
        return false;
    }
    let target_n = node.shape.num_elements().unwrap_or(0);
    let mismatched = node
        .inputs
        .iter()
        .any(|&id| graph.node(id).shape.num_elements().unwrap_or(0) != target_n);
    if !mismatched {
        return false;
    }
    // Skipping the prologue is the difference between a scalar and a full copy
    // of the output tensor.
    if matches!(node.op, Op::Binary(_)) && policy.binary_broadcast_native() {
        let all_simple = node
            .inputs
            .iter()
            .all(|&id| simple_broadcast(&node.shape, &graph.node(id).shape).is_some());
        if all_simple {
            return false;
        }
    }
    true
}

/// True if the node is a rank-3 attention op a rank-4-only kernel can't take.
fn needs_attn_rank3_promotion(graph: &Graph, node: &mahbot_rlx_ir::Node) -> bool {
    if !matches!(node.op, Op::Attention { kv_pack: None, .. }) {
        return false;
    }
    graph.node(node.inputs[0]).shape.rank() == 3
}

// ── Expansions ───────────────────────────────────────────────────

fn expand_swiglu(
    out: &mut Graph,
    src_graph: &Graph,
    orig_src_id: NodeId,
    inputs: &[NodeId],
    out_shape: &Shape,
    // Passed in by the caller: `orig_src_id` is the FusedSwiGLU's input, not the
    // node, so the flag cannot be recovered here.
    gate_first: bool,
) -> NodeId {
    // Input is concatenated [up, gate], last dim half: y = up * silu(gate).
    // Trap: `gate_first` flips that to [gate, up]; ignoring it silently computes
    // `gate · silu(up)`.
    let src_dims = src_graph.node(orig_src_id).shape.dims();
    let last_idx = src_dims.len() - 1;
    let last = src_dims[last_idx].unwrap_static();
    let half = last / 2;

    let mut half_dims: Vec<usize> = src_graph.node(orig_src_id).shape.static_dims();
    half_dims[last_idx] = half;
    let half_shape = Shape::new(&half_dims, src_graph.node(orig_src_id).shape.dtype());

    let (up_start, gate_start) = if gate_first { (half, 0) } else { (0, half) };
    let up = out.add_node(
        Op::Narrow {
            axis: last_idx,
            start: up_start,
            len: half,
        },
        vec![inputs[0]],
        half_shape.clone(),
    );
    let gate = out.add_node(
        Op::Narrow {
            axis: last_idx,
            start: gate_start,
            len: half,
        },
        vec![inputs[0]],
        half_shape.clone(),
    );
    let silu_g = out.activation(Activation::Silu, gate, half_shape.clone());
    out.binary(BinaryOp::Mul, up, silu_g, out_shape.clone())
}

/// `[B, S, H·D] → [B, H, S, D]`: reshape then transpose heads ahead of sequence.
fn to_bhsd(
    out: &mut Graph,
    t: NodeId,
    batch: usize,
    seq: usize,
    heads: usize,
    hd: usize,
    dtype: DType,
) -> NodeId {
    let r = out.reshape(
        t,
        vec![batch as i64, seq as i64, heads as i64, hd as i64],
        Shape::new(&[batch, seq, heads, hd], dtype),
    );
    out.add_node(
        Op::Transpose {
            perm: vec![0, 2, 1, 3],
        },
        vec![r],
        Shape::new(&[batch, heads, seq, hd], dtype),
    )
}

/// `[B, H, S, D] → [B, S, H·D]`: the inverse of [`to_bhsd`].
fn from_bhsd(
    out: &mut Graph,
    t: NodeId,
    batch: usize,
    seq: usize,
    heads: usize,
    hd: usize,
    out_shape: Shape,
) -> NodeId {
    let bsd = out.add_node(
        Op::Transpose {
            perm: vec![0, 2, 1, 3],
        },
        vec![t],
        Shape::new(&[batch, seq, heads, hd], out_shape.dtype()),
    );
    out.reshape(
        bsd,
        vec![batch as i64, seq as i64, (heads * hd) as i64],
        out_shape,
    )
}

fn broadcast_inputs(out: &mut Graph, inputs: &[NodeId], target: &Shape) -> Vec<NodeId> {
    inputs
        .iter()
        .map(|&id| broadcast_to(out, id, target))
        .collect()
}

/// Broadcast `src` to `target_shape` by left-padding with 1s, then `Expand`.
fn broadcast_to(out: &mut Graph, src: NodeId, target: &Shape) -> NodeId {
    let target_dims: Vec<usize> = target.static_dims();
    let src_dims: Vec<usize> = out.node(src).shape.static_dims();
    if src_dims == target_dims {
        return src;
    }

    let dtype = target.dtype();
    let target_rank = target_dims.len();
    let src_rank = src_dims.len();
    debug_assert!(
        src_rank <= target_rank,
        "broadcast_to: src rank exceeds target"
    );

    let padded: Vec<usize> = std::iter::repeat_n(1usize, target_rank - src_rank)
        .chain(src_dims.iter().copied())
        .collect();
    let reshaped = if padded.len() == src_rank {
        src
    } else {
        let new_shape_dims: Vec<i64> = padded.iter().map(|&d| d as i64).collect();
        out.reshape(src, new_shape_dims, Shape::new(&padded, dtype))
    };

    if padded == target_dims {
        return reshaped;
    }

    let target_i64: Vec<i64> = target_dims.iter().map(|&d| d as i64).collect();
    out.add_node(
        Op::Expand {
            target_shape: target_i64,
        },
        vec![reshaped],
        target.clone(),
    )
}

/// Promote (or pass through) a rank-3 `[B, S, H·D]` Attention call.
///
/// A rank-4-only kernel gets reshape+transpose to `[B, H, S, D]` and an
/// expanded `[B, H, S_q, S_k]` mask; a stride-capable one takes the rank-3
/// tensors and the mask on its native strides.
fn expand_attention_rank3(
    out: &mut Graph,
    src: &Graph,
    orig_inputs: &[NodeId],
    new_inputs: &[NodeId],
    out_shape: &Shape,
    num_heads: usize,
    head_dim: usize,
    v_head_dim: Option<usize>,
    mask_kind: MaskKind,
    score_scale: Option<f32>,
    attn_logit_softcap: Option<f32>,
    policy: &dyn DecomposePolicy,
) -> NodeId {
    let dtype = out_shape.dtype();
    let q_dims: Vec<usize> = src.node(orig_inputs[0]).shape.static_dims();
    let k_dims: Vec<usize> = src.node(orig_inputs[1]).shape.static_dims();
    let batch = q_dims[0];
    let seq_q = q_dims[1];
    let seq_k = k_dims[1];

    if policy.attention_accepts_rank3() {
        // The kernel's per-axis strides handle either canonical [B, H, S, D] or
        // transpose-elided [B, S, H·D], so no Transpose dispatch is emitted; the
        // mask rides its native strides too.
        let mut attn_inputs = vec![new_inputs[0], new_inputs[1], new_inputs[2]];
        if matches!(mask_kind, MaskKind::Custom | MaskKind::Bias) {
            let mask_id = new_inputs[3];
            let mask_dims: Vec<usize> = src.node(orig_inputs[3]).shape.static_dims();
            let mask_b = match mask_dims.len() {
                // [B, S]: stride math (S, 0, 0, 1) handles broadcast.
                2 => mask_id,
                // [B, S_q, S_k]: stride math (S_q·S_k, 0, S_k, 1).
                3 => mask_id,
                // [B, H, S_q, S_k]: canonical layout, strides are full.
                4 => mask_id,
                _ => {
                    // Unusual shape — materialize [B, H, S_q, S_k] instead.
                    let target_i64: Vec<i64> =
                        vec![batch as i64, num_heads as i64, seq_q as i64, seq_k as i64];
                    out.add_node(
                        Op::Expand {
                            target_shape: target_i64,
                        },
                        vec![mask_id],
                        Shape::new(&[batch, num_heads, seq_q, seq_k], dtype),
                    )
                }
            };
            attn_inputs.push(mask_b);
        }

        // Output stays in the input's [B, S, H·D] layout, saving the inverse pair.
        out.add_node(
            Op::Attention {
                num_heads,
                head_dim,
                v_head_dim,
                mask_kind,
                score_scale,
                attn_logit_softcap,
                kv_pack: None,
            },
            attn_inputs,
            out_shape.clone(),
        )
    } else {
        let q4 = to_bhsd(out, new_inputs[0], batch, seq_q, num_heads, head_dim, dtype);
        let k4 = to_bhsd(out, new_inputs[1], batch, seq_k, num_heads, head_dim, dtype);
        let v4 = to_bhsd(out, new_inputs[2], batch, seq_k, num_heads, head_dim, dtype);

        let bhsd = Shape::new(&[batch, num_heads, seq_q, head_dim], dtype);
        let mut attn_inputs = vec![q4, k4, v4];
        // Trap: a `Bias` mask must be forwarded too — dropping it leaves the
        // kernel indexing a fourth input that is not there.
        if matches!(mask_kind, MaskKind::Custom | MaskKind::Bias) {
            // BERT passes [B, S], the kernel reads [B, H, S_q, S_k]: expand
            // across heads and queries (an additive padding mask gates per (q, k)).
            let mask_id = new_inputs[3];
            let mask_dims: Vec<usize> = src.node(orig_inputs[3]).shape.static_dims();
            let target = Shape::new(&[batch, num_heads, seq_q, seq_k], dtype);
            let target_dims = vec![batch, num_heads, seq_q, seq_k];
            let mask_b = if mask_dims == target_dims {
                mask_id
            } else {
                let padded_dims = match mask_dims.len() {
                    2 => vec![mask_dims[0], 1, 1, mask_dims[1]],
                    3 => vec![mask_dims[0], mask_dims[1], 1, mask_dims[2]],
                    _ => mask_dims.clone(),
                };
                let reshaped = if padded_dims.len() != mask_dims.len() {
                    let new_shape_i64: Vec<i64> = padded_dims.iter().map(|&d| d as i64).collect();
                    out.reshape(
                        mask_id,
                        new_shape_i64,
                        Shape::new(&padded_dims, src.node(orig_inputs[3]).shape.dtype()),
                    )
                } else {
                    mask_id
                };
                let target_i64: Vec<i64> = target_dims.iter().map(|&d| d as i64).collect();
                out.add_node(
                    Op::Expand {
                        target_shape: target_i64,
                    },
                    vec![reshaped],
                    target.clone(),
                )
            };
            attn_inputs.push(mask_b);
        }
        let attn_4d = out.add_node(
            Op::Attention {
                num_heads,
                head_dim,
                v_head_dim,
                mask_kind,
                score_scale,
                attn_logit_softcap,
                kv_pack: None,
            },
            attn_inputs,
            bhsd.clone(),
        );

        // Inverse: [B, H, S, D] → [B, S, H, D] → [B, S, H*D].
        from_bhsd(
            out,
            attn_4d,
            batch,
            seq_q,
            num_heads,
            head_dim,
            out_shape.clone(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Defaults;
    impl DecomposePolicy for Defaults {}

    #[test]
    fn rank4_promotion_keeps_a_bias_mask() {
        let f = |d: &[usize]| Shape::new(d, DType::F32);
        let mut g = Graph::new("verify");
        let q = g.input("q", f(&[1, 2, 8]));
        let k = g.input("k", f(&[1, 5, 8]));
        let v = g.input("v", f(&[1, 5, 8]));
        let bias = g.input("bias", f(&[1, 4, 2, 5]));
        let a = g.add_node(
            Op::Attention {
                num_heads: 4,
                head_dim: 2,
                v_head_dim: None,
                mask_kind: MaskKind::Bias,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q, k, v, bias],
            f(&[1, 2, 8]),
        );
        g.set_outputs(vec![a]);
        let out = unfuse(g, &Defaults);
        let attn: Vec<_> = out
            .nodes()
            .iter()
            .filter(|n| matches!(n.op, Op::Attention { .. }))
            .collect();
        assert_eq!(attn.len(), 1);
        assert_eq!(attn[0].inputs.len(), 4, "the bias input was dropped");
        assert!(mahbot_rlx_ir::verify::verify_all(&out).is_empty());
    }
}
