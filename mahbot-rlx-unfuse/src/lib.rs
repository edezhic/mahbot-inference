// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! IR-level "unfusion" pass for the wgpu backend and the processor.
//!
//! Decomposes composed ops into primitives and gives Binary / Compare / Where a
//! broadcast prologue when input shapes mismatch. Device divergence is confined
//! to [`DecomposePolicy`]; the default is the processor's (no native fused kernels).

use std::collections::HashMap;

use mahbot_rlx_ir::op::{Activation, BinaryOp, MaskKind};
use mahbot_rlx_ir::{DType, Graph, NodeId, Op, Shape};

/// Per-device knobs that steer the shared decompose pass; wgpu overrides only
/// the decisions where its lowering diverges.
pub trait DecomposePolicy {
    /// `FusedAttentionBlock` is listed so the driver *visits* it and expands it.
    fn should_unfuse(&self, op: &Op) -> bool {
        match op {
            Op::FusedSwiGLU { .. } => !self.swiglu_native(),
            Op::FusedAttentionBlock { .. }
            | Op::FusedTransformerLayer { .. }
            | Op::DotGeneral { .. }
            | Op::If { .. } => true,
            Op::While { .. } => !self.while_native(),
            _ => false,
        }
    }

    /// Keep `Op::While` as a runtime loop; default is to unroll to `max_iterations`.
    fn while_native(&self) -> bool {
        false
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

    /// Fold biased projections into `Op::FusedMatMulBiasAct`. Default: false.
    fn fold_matmul_bias_act(&self) -> bool {
        false
    }

    /// Fold residual+norm pairs into `Op::FusedResidualLN`. Default: false.
    fn fold_residual_ln(&self) -> bool {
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
            Op::FusedAttentionBlock {
                num_heads,
                head_dim,
                has_bias,
                has_rope,
            } => expand_fab(
                &mut out,
                &graph,
                &node.inputs,
                &new_inputs,
                &node.shape,
                *num_heads,
                *head_dim,
                *has_bias,
                *has_rope,
                policy,
            ),
            Op::FusedTransformerLayer {
                num_heads,
                head_dim,
                intermediate_size: _,
                eps1,
                eps2,
                activation,
                has_bias,
            } => expand_ftl(
                &mut out,
                &graph,
                &node.inputs,
                &new_inputs,
                &node.shape,
                *num_heads,
                *head_dim,
                *eps1,
                *eps2,
                *activation,
                *has_bias,
                policy,
            ),
            Op::DotGeneral {
                lhs_contracting,
                rhs_contracting,
                lhs_batch,
                rhs_batch,
            } => expand_dot_general(
                &mut out,
                &graph,
                node.inputs[0],
                node.inputs[1],
                &new_inputs,
                &node.shape,
                lhs_contracting,
                rhs_contracting,
                lhs_batch,
                rhs_batch,
            ),
            Op::If {
                then_branch,
                else_branch,
            } => expand_if(&mut out, &new_inputs, then_branch, else_branch, &node.shape),
            Op::While {
                cond,
                body,
                max_iterations,
            } => expand_while(
                &mut out,
                &new_inputs,
                cond,
                body,
                *max_iterations,
                &node.shape,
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
            Op::Binary(_) | Op::Compare(_) | Op::Where => {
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
        let in_dims: Vec<usize> = in_shape.dims().iter().map(|d| d.unwrap_static()).collect();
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
    let t: Vec<usize> = target.dims().iter().map(|d| d.unwrap_static()).collect();
    let s0: Vec<usize> = src.dims().iter().map(|d| d.unwrap_static()).collect();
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
    let is_elt = matches!(node.op, Op::Binary(_) | Op::Compare(_) | Op::Where);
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

    let mut half_dims: Vec<usize> = src_dims.iter().map(|d| d.unwrap_static()).collect();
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

#[allow(clippy::too_many_arguments)]
fn expand_fab(
    out: &mut Graph,
    src_graph: &Graph,
    orig_inputs: &[NodeId],
    inputs: &[NodeId],
    out_shape: &Shape,
    num_heads: usize,
    head_dim: usize,
    has_bias: bool,
    has_rope: bool,
    policy: &dyn DecomposePolicy,
) -> NodeId {
    // Inputs: hidden, qkv_w, out_w, mask, [qkv_b, out_b] if has_bias,
    // [rope_cos, rope_sin] if has_rope.
    let h_shape = src_graph.node(orig_inputs[0]).shape.dims();
    let batch = h_shape[0].unwrap_static();
    let seq = h_shape[1].unwrap_static();
    let inner = num_heads * head_dim;
    let dtype = out_shape.dtype();

    let qkv_shape = Shape::new(&[batch, seq, 3 * inner], dtype);
    let proj_shape = Shape::new(&[batch, seq, inner], dtype);
    let bhsd_shape = Shape::new(&[batch, num_heads, seq, head_dim], dtype);

    let mut next = 4;
    let (qkv_b_idx, out_b_idx) = if has_bias {
        let r = (next, next + 1);
        next += 2;
        r
    } else {
        (usize::MAX, usize::MAX)
    };
    let (cos_idx, sin_idx) = if has_rope {
        (next, next + 1)
    } else {
        (usize::MAX, usize::MAX)
    };

    // Fold bias into the matmul epilogue when the backend lowers it natively.
    let qkv = if has_bias {
        if policy.fold_matmul_bias_act() {
            out.add_node(
                Op::FusedMatMulBiasAct { activation: None },
                vec![inputs[0], inputs[1], inputs[qkv_b_idx]],
                qkv_shape.clone(),
            )
        } else {
            let qkv = out.matmul(inputs[0], inputs[1], qkv_shape.clone());
            out.binary(BinaryOp::Add, qkv, inputs[qkv_b_idx], qkv_shape.clone())
        }
    } else {
        out.matmul(inputs[0], inputs[1], qkv_shape.clone())
    };

    let q = out.add_node(
        Op::Narrow {
            axis: 2,
            start: 0,
            len: inner,
        },
        vec![qkv],
        proj_shape.clone(),
    );
    let k = out.add_node(
        Op::Narrow {
            axis: 2,
            start: inner,
            len: inner,
        },
        vec![qkv],
        proj_shape.clone(),
    );
    let v = out.add_node(
        Op::Narrow {
            axis: 2,
            start: 2 * inner,
            len: inner,
        },
        vec![qkv],
        proj_shape.clone(),
    );

    // Rope requires rank-4 [B, H, S, D]; only the no-rope path can stay rank-3.
    let attn = if has_rope || !policy.attention_accepts_rank3() {
        let to_bhsd = |out: &mut Graph, t: NodeId| -> NodeId {
            let r = out.reshape(
                t,
                vec![batch as i64, seq as i64, num_heads as i64, head_dim as i64],
                Shape::new(&[batch, seq, num_heads, head_dim], dtype),
            );
            out.add_node(
                Op::Transpose {
                    perm: vec![0, 2, 1, 3],
                },
                vec![r],
                bhsd_shape.clone(),
            )
        };
        let mut q4 = to_bhsd(out, q);
        let mut k4 = to_bhsd(out, k);
        let v4 = to_bhsd(out, v);

        if has_rope {
            q4 = out.add_node(
                Op::Rope {
                    head_dim,
                    n_rot: head_dim,
                    style: mahbot_rlx_ir::op::RopeStyle::NeoX,
                },
                vec![q4, inputs[cos_idx], inputs[sin_idx]],
                bhsd_shape.clone(),
            );
            k4 = out.add_node(
                Op::Rope {
                    head_dim,
                    n_rot: head_dim,
                    style: mahbot_rlx_ir::op::RopeStyle::NeoX,
                },
                vec![k4, inputs[cos_idx], inputs[sin_idx]],
                bhsd_shape.clone(),
            );
        }

        let attn_4d = out.add_node(
            Op::Attention {
                num_heads,
                head_dim,
                v_head_dim: None,
                mask_kind: mahbot_rlx_ir::op::MaskKind::Custom,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q4, k4, v4, inputs[3]],
            bhsd_shape.clone(),
        );

        // [B, H, S, D] → [B, S, H, D] → [B, S, H*D].
        let bsd = out.add_node(
            Op::Transpose {
                perm: vec![0, 2, 1, 3],
            },
            vec![attn_4d],
            Shape::new(&[batch, seq, num_heads, head_dim], dtype),
        );
        out.reshape(
            bsd,
            vec![batch as i64, seq as i64, inner as i64],
            proj_shape.clone(),
        )
    } else {
        // Rank-3 in, rank-3 out (BERT-style, no rope).
        out.add_node(
            Op::Attention {
                num_heads,
                head_dim,
                v_head_dim: None,
                mask_kind: mahbot_rlx_ir::op::MaskKind::Custom,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q, k, v, inputs[3]],
            proj_shape.clone(),
        )
    };

    if has_bias {
        if policy.fold_matmul_bias_act() {
            out.add_node(
                Op::FusedMatMulBiasAct { activation: None },
                vec![attn, inputs[2], inputs[out_b_idx]],
                out_shape.clone(),
            )
        } else {
            let out_proj = out.matmul(attn, inputs[2], out_shape.clone());
            out.binary(
                BinaryOp::Add,
                out_proj,
                inputs[out_b_idx],
                out_shape.clone(),
            )
        }
    } else {
        out.matmul(attn, inputs[2], out_shape.clone())
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_ftl(
    out: &mut Graph,
    src_graph: &Graph,
    orig_inputs: &[NodeId],
    inputs: &[NodeId],
    out_shape: &Shape,
    num_heads: usize,
    head_dim: usize,
    eps1: f32,
    eps2: f32,
    activation: Activation,
    has_bias: bool,
    policy: &dyn DecomposePolicy,
) -> NodeId {
    // BERT-style post-norm layer. Inputs with bias (14): hidden, qkv_w, qkv_b,
    // out_w, out_b, ln1_g, ln1_b, fc1_w, fc1_b, fc2_w, fc2_b, ln2_g, ln2_b, mask;
    // without bias (8): hidden, qkv_w, out_w, ln1_g, fc1_w, fc2_w, ln2_g, mask.
    let dtype = out_shape.dtype();
    let h_shape = src_graph.node(orig_inputs[0]).shape.dims();
    let batch = h_shape[0].unwrap_static();
    let seq = h_shape[1].unwrap_static();

    let (
        hidden,
        qkv_w,
        qkv_b,
        out_w,
        out_b,
        ln1_g,
        ln1_b,
        fc1_w,
        fc1_b,
        fc2_w,
        fc2_b,
        ln2_g,
        ln2_b,
        mask,
    ) = if has_bias {
        (
            inputs[0],
            inputs[1],
            Some(inputs[2]),
            inputs[3],
            Some(inputs[4]),
            inputs[5],
            Some(inputs[6]),
            inputs[7],
            Some(inputs[8]),
            inputs[9],
            Some(inputs[10]),
            inputs[11],
            Some(inputs[12]),
            inputs[13],
        )
    } else {
        // layer_norm requires a beta input; synthesize a zero constant.
        let zero = make_zero_const(out, &[h_shape[2].unwrap_static()], dtype);
        (
            inputs[0],
            inputs[1],
            None,
            inputs[2],
            None,
            inputs[3],
            Some(zero),
            inputs[4],
            None,
            inputs[5],
            None,
            inputs[6],
            Some(zero),
            inputs[7],
        )
    };

    let h_dim = h_shape[2].unwrap_static();
    let inner = num_heads * head_dim;
    let proj_shape = Shape::new(&[batch, seq, inner], dtype);
    let qkv_shape = Shape::new(&[batch, seq, 3 * inner], dtype);

    let qkv = match qkv_b {
        Some(b) => {
            if policy.fold_matmul_bias_act() {
                out.add_node(
                    Op::FusedMatMulBiasAct { activation: None },
                    vec![hidden, qkv_w, b],
                    qkv_shape.clone(),
                )
            } else {
                let qkv = out.matmul(hidden, qkv_w, qkv_shape.clone());
                out.binary(BinaryOp::Add, qkv, b, qkv_shape.clone())
            }
        }
        None => out.matmul(hidden, qkv_w, qkv_shape.clone()),
    };
    let q = out.add_node(
        Op::Narrow {
            axis: 2,
            start: 0,
            len: inner,
        },
        vec![qkv],
        proj_shape.clone(),
    );
    let k = out.add_node(
        Op::Narrow {
            axis: 2,
            start: inner,
            len: inner,
        },
        vec![qkv],
        proj_shape.clone(),
    );
    let v = out.add_node(
        Op::Narrow {
            axis: 2,
            start: 2 * inner,
            len: inner,
        },
        vec![qkv],
        proj_shape.clone(),
    );

    // BERT-style: no Rope, so rank-3 attention is possible.
    let attn = if policy.attention_accepts_rank3() {
        out.add_node(
            Op::Attention {
                num_heads,
                head_dim,
                v_head_dim: None,
                mask_kind: mahbot_rlx_ir::op::MaskKind::Custom,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q, k, v, mask],
            proj_shape.clone(),
        )
    } else {
        let bhsd = Shape::new(&[batch, num_heads, seq, head_dim], dtype);
        let to_bhsd = |out: &mut Graph, t: NodeId| -> NodeId {
            let r = out.reshape(
                t,
                vec![batch as i64, seq as i64, num_heads as i64, head_dim as i64],
                Shape::new(&[batch, seq, num_heads, head_dim], dtype),
            );
            out.add_node(
                Op::Transpose {
                    perm: vec![0, 2, 1, 3],
                },
                vec![r],
                bhsd.clone(),
            )
        };
        let q = to_bhsd(out, q);
        let k = to_bhsd(out, k);
        let v = to_bhsd(out, v);
        let attn_4d = out.add_node(
            Op::Attention {
                num_heads,
                head_dim,
                v_head_dim: None,
                mask_kind: mahbot_rlx_ir::op::MaskKind::Custom,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q, k, v, mask],
            bhsd.clone(),
        );
        let attn_bsd = out.add_node(
            Op::Transpose {
                perm: vec![0, 2, 1, 3],
            },
            vec![attn_4d],
            Shape::new(&[batch, seq, num_heads, head_dim], dtype),
        );
        out.reshape(
            attn_bsd,
            vec![batch as i64, seq as i64, inner as i64],
            proj_shape.clone(),
        )
    };

    let attn_out = match out_b {
        Some(b) => {
            if policy.fold_matmul_bias_act() {
                out.add_node(
                    Op::FusedMatMulBiasAct { activation: None },
                    vec![attn, out_w, b],
                    out_shape.clone(),
                )
            } else {
                let attn_out = out.matmul(attn, out_w, out_shape.clone());
                out.binary(BinaryOp::Add, attn_out, b, out_shape.clone())
            }
        }
        None => out.matmul(attn, out_w, out_shape.clone()),
    };

    let h1 = if policy.fold_residual_ln() {
        out.add_node(
            Op::FusedResidualLN {
                has_bias: false,
                eps: eps1,
            },
            vec![attn_out, hidden, ln1_g, ln1_b.unwrap()],
            out_shape.clone(),
        )
    } else {
        let pre1 = out.binary(BinaryOp::Add, hidden, attn_out, out_shape.clone());
        out.layer_norm(pre1, ln1_g, ln1_b.unwrap(), -1, eps1, out_shape.clone())
    };

    // FFN: act(h1 @ fc1_w + fc1_b) @ fc2_w + fc2_b. fc1_w is [in, intermediate].
    let fc1_w_shape = src_graph
        .node(if has_bias {
            orig_inputs[7]
        } else {
            orig_inputs[4]
        })
        .shape
        .dims();
    let inter_dim = fc1_w_shape[1].unwrap_static();
    let inter_shape = Shape::new(&[batch, seq, inter_dim], dtype);
    // The activation rides the matmul epilogue when it is folded.
    let fc1_act = match fc1_b {
        Some(b) => {
            if policy.fold_matmul_bias_act() {
                out.add_node(
                    Op::FusedMatMulBiasAct {
                        activation: Some(activation),
                    },
                    vec![h1, fc1_w, b],
                    inter_shape.clone(),
                )
            } else {
                let fc1_out = out.matmul(h1, fc1_w, inter_shape.clone());
                let fc1_out = out.binary(BinaryOp::Add, fc1_out, b, inter_shape.clone());
                out.activation(activation, fc1_out, inter_shape.clone())
            }
        }
        None => {
            let fc1_out = out.matmul(h1, fc1_w, inter_shape.clone());
            out.activation(activation, fc1_out, inter_shape.clone())
        }
    };
    let ffn_out = match fc2_b {
        Some(b) => {
            if policy.fold_matmul_bias_act() {
                out.add_node(
                    Op::FusedMatMulBiasAct { activation: None },
                    vec![fc1_act, fc2_w, b],
                    out_shape.clone(),
                )
            } else {
                let fc2_out = out.matmul(fc1_act, fc2_w, out_shape.clone());
                out.binary(BinaryOp::Add, fc2_out, b, out_shape.clone())
            }
        }
        None => out.matmul(fc1_act, fc2_w, out_shape.clone()),
    };

    let _ = h_dim;
    if policy.fold_residual_ln() {
        out.add_node(
            Op::FusedResidualLN {
                has_bias: false,
                eps: eps2,
            },
            vec![ffn_out, h1, ln2_g, ln2_b.unwrap()],
            out_shape.clone(),
        )
    } else {
        let pre2 = out.binary(BinaryOp::Add, h1, ffn_out, out_shape.clone());
        out.layer_norm(pre2, ln2_g, ln2_b.unwrap(), -1, eps2, out_shape.clone())
    }
}

/// Broadcast every input of a strict-shape element-wise op to `target_shape`.
fn broadcast_inputs(out: &mut Graph, inputs: &[NodeId], target: &Shape) -> Vec<NodeId> {
    inputs
        .iter()
        .map(|&id| broadcast_to(out, id, target))
        .collect()
}

/// Broadcast `src` to `target_shape` by left-padding with 1s, then `Expand`.
fn broadcast_to(out: &mut Graph, src: NodeId, target: &Shape) -> NodeId {
    let src_dims_dim = out.node(src).shape.dims().to_vec();
    let target_dims: Vec<usize> = target.dims().iter().map(|d| d.unwrap_static()).collect();
    let src_dims: Vec<usize> = src_dims_dim.iter().map(|d| d.unwrap_static()).collect();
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

/// Lower DotGeneral to (Transpose + Reshape +) batched MatMul + Reshape: LHS to
/// `[B, M, K]`, RHS to `[B, K, N]`, then back to the declared output shape.
///
/// Multi-axis contracting needs no special case: K is their product.
#[allow(clippy::too_many_arguments)]
fn expand_dot_general(
    out: &mut Graph,
    src: &Graph,
    orig_lhs: NodeId,
    orig_rhs: NodeId,
    inputs: &[NodeId],
    out_shape: &Shape,
    lhs_contracting: &[usize],
    rhs_contracting: &[usize],
    lhs_batch: &[usize],
    rhs_batch: &[usize],
) -> NodeId {
    let dtype = out_shape.dtype();
    let lhs_dims: Vec<usize> = src
        .node(orig_lhs)
        .shape
        .dims()
        .iter()
        .map(|d| d.unwrap_static())
        .collect();
    let rhs_dims: Vec<usize> = src
        .node(orig_rhs)
        .shape
        .dims()
        .iter()
        .map(|d| d.unwrap_static())
        .collect();

    assert_eq!(
        lhs_batch.len(),
        rhs_batch.len(),
        "DotGeneral: lhs_batch and rhs_batch lengths must match"
    );
    assert_eq!(
        lhs_contracting.len(),
        rhs_contracting.len(),
        "DotGeneral: lhs and rhs contracting lengths must match"
    );

    let lhs_outer: Vec<usize> = (0..lhs_dims.len())
        .filter(|i| !lhs_contracting.contains(i) && !lhs_batch.contains(i))
        .collect();
    let rhs_outer: Vec<usize> = (0..rhs_dims.len())
        .filter(|i| !rhs_contracting.contains(i) && !rhs_batch.contains(i))
        .collect();

    let lhs_perm: Vec<usize> = lhs_batch
        .iter()
        .chain(lhs_outer.iter())
        .chain(lhs_contracting.iter())
        .copied()
        .collect();
    let rhs_perm: Vec<usize> = rhs_batch
        .iter()
        .chain(rhs_contracting.iter())
        .chain(rhs_outer.iter())
        .copied()
        .collect();

    let permute_if_needed =
        |out: &mut Graph, x: NodeId, dims: &[usize], perm: &[usize]| -> NodeId {
            let identity: Vec<usize> = (0..dims.len()).collect();
            if perm == identity.as_slice() {
                return x;
            }
            let new_dims: Vec<usize> = perm.iter().map(|&i| dims[i]).collect();
            out.add_node(
                Op::Transpose {
                    perm: perm.to_vec(),
                },
                vec![x],
                Shape::new(&new_dims, dtype),
            )
        };

    let lhs_t = permute_if_needed(out, inputs[0], &lhs_dims, &lhs_perm);
    let rhs_t = permute_if_needed(out, inputs[1], &rhs_dims, &rhs_perm);

    let b: usize = lhs_batch
        .iter()
        .map(|&i| lhs_dims[i])
        .product::<usize>()
        .max(1);
    let m: usize = lhs_outer
        .iter()
        .map(|&i| lhs_dims[i])
        .product::<usize>()
        .max(1);
    let k: usize = lhs_contracting
        .iter()
        .map(|&i| lhs_dims[i])
        .product::<usize>()
        .max(1);
    let n: usize = rhs_outer
        .iter()
        .map(|&i| rhs_dims[i])
        .product::<usize>()
        .max(1);

    let mm_node = if lhs_batch.is_empty() {
        let lhs_2d = if lhs_outer.len() == 1 && lhs_contracting.len() == 1 {
            lhs_t
        } else {
            out.reshape(lhs_t, vec![m as i64, k as i64], Shape::new(&[m, k], dtype))
        };
        let rhs_2d = if rhs_outer.len() == 1 && rhs_contracting.len() == 1 {
            rhs_t
        } else {
            out.reshape(rhs_t, vec![k as i64, n as i64], Shape::new(&[k, n], dtype))
        };
        out.matmul(lhs_2d, rhs_2d, Shape::new(&[m, n], dtype))
    } else {
        // Batched [B, M, K] × [B, K, N] → [B, M, N].
        let lhs_3d = out.reshape(
            lhs_t,
            vec![b as i64, m as i64, k as i64],
            Shape::new(&[b, m, k], dtype),
        );
        let rhs_3d = out.reshape(
            rhs_t,
            vec![b as i64, k as i64, n as i64],
            Shape::new(&[b, k, n], dtype),
        );
        out.matmul(lhs_3d, rhs_3d, Shape::new(&[b, m, n], dtype))
    };

    let out_dims_i64: Vec<i64> = out_shape
        .dims()
        .iter()
        .map(|d| d.unwrap_static() as i64)
        .collect();
    let out_dims_usize: Vec<usize> = out_shape.dims().iter().map(|d| d.unwrap_static()).collect();
    let canonical_dims: Vec<usize> = if lhs_batch.is_empty() {
        vec![m, n]
    } else {
        vec![b, m, n]
    };
    if out_dims_usize == canonical_dims {
        mm_node
    } else {
        out.reshape(mm_node, out_dims_i64, out_shape.clone())
    }
}

fn mask_dims_dtype(src: &Graph, id: NodeId) -> DType {
    src.node(id).shape.dtype()
}

/// Promote (or pass through) a rank-3 `[B, S, H·D]` Attention call.
///
/// A rank-4-only kernel gets reshape+transpose to `[B, H, S, D]` and an
/// expanded `[B, H, S_q, S_k]` mask; a stride-capable one takes the rank-3
/// tensors and the mask on its native strides.
#[allow(clippy::too_many_arguments)]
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
    let q_dims: Vec<usize> = src
        .node(orig_inputs[0])
        .shape
        .dims()
        .iter()
        .map(|d| d.unwrap_static())
        .collect();
    let k_dims: Vec<usize> = src
        .node(orig_inputs[1])
        .shape
        .dims()
        .iter()
        .map(|d| d.unwrap_static())
        .collect();
    let batch = q_dims[0];
    let seq_q = q_dims[1];
    let seq_k = k_dims[1];

    if policy.attention_accepts_rank3() {
        // The kernel's per-axis strides handle either canonical [B, H, S, D] or
        // transpose-elided [B, S, H·D], so no Transpose dispatch is emitted; the
        // mask rides its native strides too.
        let bsd_q = Shape::new(&[batch, seq_q, num_heads * head_dim], dtype);
        let bsd_k = Shape::new(&[batch, seq_k, num_heads * head_dim], dtype);

        let mut attn_inputs = vec![new_inputs[0], new_inputs[1], new_inputs[2]];
        if matches!(mask_kind, MaskKind::Custom | MaskKind::Bias) {
            let mask_id = new_inputs[3];
            let mask_dims: Vec<usize> = src
                .node(orig_inputs[3])
                .shape
                .dims()
                .iter()
                .map(|d| d.unwrap_static())
                .collect();
            let mask_b = match mask_dims.len() {
                // [B, S]: stride math (S, 0, 0, 1) handles broadcast.
                2 => mask_id,
                // [B, S_q, S_k]: stride math (S_q·S_k, 0, S_k, 1).
                3 => mask_id,
                // [B, H, S_q, S_k]: canonical layout, strides are full.
                4 => mask_id,
                _ => {
                    // Unusual shape — materialize [B, H, S_q, S_k] instead.
                    let _ = mask_dims; // unused fallback path
                    let reshaped = mask_id;
                    let target_i64: Vec<i64> =
                        vec![batch as i64, num_heads as i64, seq_q as i64, seq_k as i64];
                    out.add_node(
                        Op::Expand {
                            target_shape: target_i64,
                        },
                        vec![reshaped],
                        Shape::new(&[batch, num_heads, seq_q, seq_k], dtype),
                    )
                }
            };
            attn_inputs.push(mask_b);
        }
        let _ = bsd_k;
        let _ = bsd_q;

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
        let to_bhsd = |out: &mut Graph, x: NodeId, seq: usize| -> NodeId {
            let r = out.reshape(
                x,
                vec![batch as i64, seq as i64, num_heads as i64, head_dim as i64],
                Shape::new(&[batch, seq, num_heads, head_dim], dtype),
            );
            out.add_node(
                Op::Transpose {
                    perm: vec![0, 2, 1, 3],
                },
                vec![r],
                Shape::new(&[batch, num_heads, seq, head_dim], dtype),
            )
        };

        let q4 = to_bhsd(out, new_inputs[0], seq_q);
        let k4 = to_bhsd(out, new_inputs[1], seq_k);
        let v4 = to_bhsd(out, new_inputs[2], seq_k);

        let bhsd = Shape::new(&[batch, num_heads, seq_q, head_dim], dtype);
        let mut attn_inputs = vec![q4, k4, v4];
        // Trap: a `Bias` mask must be forwarded too — dropping it leaves the
        // kernel indexing a fourth input that is not there.
        if matches!(mask_kind, MaskKind::Custom | MaskKind::Bias) {
            // BERT passes [B, S], the kernel reads [B, H, S_q, S_k]: expand
            // across heads and queries (an additive padding mask gates per (q, k)).
            let mask_id = new_inputs[3];
            let mask_dims: Vec<usize> = src
                .node(orig_inputs[3])
                .shape
                .dims()
                .iter()
                .map(|d| d.unwrap_static())
                .collect();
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
                        Shape::new(&padded_dims, mask_dims_dtype(src, orig_inputs[3])),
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
        let bsd = out.add_node(
            Op::Transpose {
                perm: vec![0, 2, 1, 3],
            },
            vec![attn_4d],
            Shape::new(&[batch, seq_q, num_heads, head_dim], dtype),
        );
        out.reshape(
            bsd,
            vec![batch as i64, seq_q as i64, (num_heads * head_dim) as i64],
            out_shape.clone(),
        )
    }
}

/// Inline a sub-graph into `out`, binding `Op::Input` nodes positionally to
/// `captures` and `Op::Param` nodes by name (a fresh Param still needs
/// `set_param` by the graph's eventual user).
fn inline_subgraph(out: &mut Graph, subgraph: &Graph, captures: &[NodeId]) -> Vec<NodeId> {
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    let mut input_idx: usize = 0;
    for sub_node in subgraph.nodes() {
        let new_id = match &sub_node.op {
            Op::Input { .. } => {
                let cap = captures.get(input_idx).copied().unwrap_or_else(|| {
                    panic!(
                        "inline_subgraph: subgraph has more Op::Input nodes \
                         than captures provided ({} > {})",
                        input_idx + 1,
                        captures.len()
                    )
                });
                input_idx += 1;
                cap
            }
            Op::Param { name } => {
                let existing = out.nodes().iter().find_map(|n| match &n.op {
                    Op::Param { name: n2 } if n2 == name => Some(n.id),
                    _ => None,
                });
                match existing {
                    Some(id) => id,
                    None => out.param(name.clone(), sub_node.shape.clone()),
                }
            }
            other => {
                let new_inputs: Vec<NodeId> =
                    sub_node.inputs.iter().map(|&id| id_map[&id]).collect();
                out.add_node(other.clone(), new_inputs, sub_node.shape.clone())
            }
        };
        id_map.insert(sub_node.id, new_id);
    }
    subgraph.outputs.iter().map(|&id| id_map[&id]).collect()
}

/// Expand `Op::If` to Where(predicate, then_out, else_out).
fn expand_if(
    out: &mut Graph,
    inputs: &[NodeId],
    then_branch: &Graph,
    else_branch: &Graph,
    out_shape: &Shape,
) -> NodeId {
    if inputs.is_empty() {
        panic!("expand_if: missing predicate input");
    }
    let pred = inputs[0];
    let captures = &inputs[1..];
    let then_outs = inline_subgraph(out, then_branch, captures);
    let else_outs = inline_subgraph(out, else_branch, captures);
    if then_outs.len() != 1 || else_outs.len() != 1 {
        panic!(
            "expand_if: each branch must produce exactly 1 output \
                (then={}, else={})",
            then_outs.len(),
            else_outs.len()
        );
    }
    out.add_node(
        Op::Where,
        vec![pred, then_outs[0], else_outs[0]],
        out_shape.clone(),
    )
}

/// Expand `Op::While` to a bounded unroll, gating updates with
/// Where(active && cond, body_out, carried) so the carried value freezes once
/// `cond` flips. `max_iterations` is required: without a static bound the unroll
/// has no terminating count.
fn expand_while(
    out: &mut Graph,
    inputs: &[NodeId],
    cond: &Graph,
    body: &Graph,
    max_iterations: Option<usize>,
    out_shape: &Shape,
) -> NodeId {
    let max_iter = max_iterations.unwrap_or_else(|| {
        panic!(
            "expand_while: max_iterations is required \
                — this backend has no runtime loop primitive"
        )
    });
    if inputs.is_empty() {
        panic!("expand_while: at least one loop-carried value required");
    }

    // Active mask starts at all-ones, same shape as the carried value.
    let mut carried: Vec<NodeId> = inputs.to_vec();
    let active_shape = out.node(carried[0]).shape.clone();
    let n_elems: usize = active_shape
        .dims()
        .iter()
        .map(|d| d.unwrap_static())
        .product();
    let ones = vec![1.0f32; n_elems];
    let ones_bytes: Vec<u8> = ones.iter().flat_map(|f| f.to_le_bytes()).collect();
    let mut active = out.add_node(
        Op::Constant { data: ones_bytes },
        vec![],
        active_shape.clone(),
    );

    for _ in 0..max_iter {
        let cond_outs = inline_subgraph(out, cond, &carried);
        if cond_outs.len() != 1 {
            panic!(
                "expand_while: cond sub-graph must produce 1 output \
                    (got {})",
                cond_outs.len()
            );
        }
        let cond_f = cond_outs[0];
        // cond's output is already f32 0.0/1.0 in the f32-uniform arena.
        let cond_b = broadcast_to(out, cond_f, &active_shape);
        active = out.binary(BinaryOp::Mul, active, cond_b, active_shape.clone());

        let body_outs = inline_subgraph(out, body, &carried);
        if body_outs.len() != carried.len() {
            panic!(
                "expand_while: body produced {} outputs but {} \
                    loop-carried values were expected",
                body_outs.len(),
                carried.len()
            );
        }
        let mut next: Vec<NodeId> = Vec::with_capacity(carried.len());
        for (b_out, c_in) in body_outs.into_iter().zip(carried.iter()) {
            let n = out.add_node(
                Op::Where,
                vec![active, b_out, *c_in],
                out.node(*c_in).shape.clone(),
            );
            next.push(n);
        }
        carried = next;
    }

    // Single-output convention: return carried[0], reshaped if the declared
    // output shape differs.
    let final_id = carried[0];
    let final_shape = out.node(final_id).shape.clone();
    let want_dims: Vec<usize> = out_shape.dims().iter().map(|d| d.unwrap_static()).collect();
    let have_dims: Vec<usize> = final_shape
        .dims()
        .iter()
        .map(|d| d.unwrap_static())
        .collect();
    if want_dims == have_dims {
        final_id
    } else {
        let want_i64: Vec<i64> = want_dims.iter().map(|&d| d as i64).collect();
        out.reshape(final_id, want_i64, out_shape.clone())
    }
}

/// Allocate a zero Constant of the given shape (f32-uniform arena).
fn make_zero_const(out: &mut Graph, dims: &[usize], dtype: DType) -> NodeId {
    let n: usize = dims.iter().product();
    // F32-only constants (f32-uniform arena); any other dtype is coerced.
    let _ = dtype;
    let bytes = vec![0u8; n * 4];
    out.add_node(
        Op::Constant { data: bytes },
        vec![],
        Shape::new(dims, DType::F32),
    )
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
