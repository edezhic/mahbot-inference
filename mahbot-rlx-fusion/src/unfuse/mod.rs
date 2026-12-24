// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fused-op decomposition and structural unfusing for the backends.
//!
//! One policy-driven engine ([`unfuse`]) expands the tier-2 fused ops a backend cannot run and
//! applies the structural rewrites it needs: broadcast prologues, rank-3 attention promotion and
//! transpose elision. [`unfuse_fused_ops`] is that traversal with a policy that expands every
//! fused op and skips the structural rewrites; [`inline_unfused_op`] expands one op.

use mahbot_rlx_ir::op::*;
use mahbot_rlx_ir::shape::Shape as IrShape;
use mahbot_rlx_ir::{Graph, NodeId, Op};
use std::collections::HashMap;

mod fused;
mod structural;

use fused::expand_fused;
use structural::{
    broadcast_inputs, elide_layout_preserving_transposes, expand_attention_rank3,
    needs_attn_rank3_promotion, needs_broadcast_prologue,
};
pub use structural::{collapse_reshapes, simple_broadcast};

/// Knobs that steer the decompose pass; wgpu overrides only the decisions
/// where its lowering diverges.
pub trait DecomposePolicy {
    /// Expand this tier-2 fused op into primitives; false keeps it for a native kernel.
    /// Default decomposes `Op::FusedSwiGLU` to Narrow + Silu + Mul.
    fn should_unfuse(&self, op: &Op) -> bool {
        matches!(op, Op::FusedSwiGLU { .. })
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

    /// Whether the structural rewrites (broadcast prologues, rank-3 attention promotion,
    /// transpose elision) run alongside fused-op expansion.
    fn structural_rewrites(&self) -> bool {
        true
    }
}

/// Expand every tier-2 fused op and leave the structural rewrites off.
struct FusedOpsPolicy;

impl DecomposePolicy for FusedOpsPolicy {
    fn should_unfuse(&self, op: &Op) -> bool {
        op.kind().has(mahbot_rlx_ir::OpCaps::FUSED)
    }

    fn structural_rewrites(&self) -> bool {
        false
    }
}

pub fn unfuse(graph: Graph, policy: &dyn DecomposePolicy) -> Graph {
    let structural = policy.structural_rewrites();
    let needs_rewrite = graph.nodes().iter().any(|n| {
        policy.should_unfuse(&n.op)
            || (structural
                && (needs_broadcast_prologue(&graph, n, policy)
                    || needs_attn_rank3_promotion(&graph, n)))
    });
    if !needs_rewrite {
        return graph;
    }

    let mut out = Graph::new(&graph.name);
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();

    for node in graph.nodes() {
        let new_inputs: Vec<NodeId> = node
            .inputs
            .iter()
            .map(|i| {
                *id_map.get(i).unwrap_or_else(|| {
                    panic!(
                        "unfuse: node {:?} ({}) references input {i:?} which has not been \
                         mapped — graph is not in strict topological order at the start of \
                         this pass.",
                        node.id, node.op,
                    )
                })
            })
            .collect();

        let new_id = if policy.should_unfuse(&node.op) {
            expand_fused(node, new_inputs, &mut out)
        } else if structural {
            match &node.op {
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
                        let native = policy.binary_broadcast_native()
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
            }
        } else {
            out.add_node(node.op.clone(), new_inputs, node.shape.clone())
        };
        id_map.insert(node.id, new_id);
    }

    out.set_outputs(graph.outputs.iter().map(|&id| id_map[&id]).collect());
    if structural {
        elide_layout_preserving_transposes(out)
    } else {
        out
    }
}

pub fn unfuse_fused_ops(g: Graph) -> Graph {
    unfuse(g, &FusedOpsPolicy)
}

/// Unfuse `op` in isolation and inline the result into `out`, returning its output node.
///
/// `inputs` are `out` nodes standing in for `op`'s operands, in operand order. The expanded
/// graph's `Op::Input` nodes are mapped onto them positionally.
pub fn inline_unfused_op(out: &mut Graph, op: &Op, inputs: &[NodeId], shape: &IrShape) -> NodeId {
    let mut mini = Graph::new("unfuse_op");
    let mut mini_ins = Vec::with_capacity(inputs.len());
    for (i, &src) in inputs.iter().enumerate() {
        let sh = out.node(src).shape.clone();
        mini_ins.push(mini.append_node(
            Op::Input {
                name: format!("arg{i}"),
            },
            vec![],
            sh,
            None,
        ));
    }
    let out_id = mini.append_node(op.clone(), mini_ins, shape.clone(), None);
    mini.set_outputs(vec![out_id]);
    let expanded = unfuse_fused_ops(mini);
    inline_subgraph_into(&expanded, inputs, out)
}

fn inline_subgraph_into(sub: &Graph, captures: &[NodeId], out: &mut Graph) -> NodeId {
    let mut sub_to_parent: HashMap<NodeId, NodeId> = HashMap::new();
    let mut input_idx = 0usize;
    for sub_node in sub.nodes() {
        let new_id = match &sub_node.op {
            Op::Input { .. } => {
                let parent_id = captures[input_idx];
                input_idx += 1;
                parent_id
            }
            _ => {
                let new_inputs: Vec<NodeId> =
                    sub_node.inputs.iter().map(|i| sub_to_parent[i]).collect();
                out.add_node(sub_node.op.clone(), new_inputs, sub_node.shape.clone())
            }
        };
        sub_to_parent.insert(sub_node.id, new_id);
    }
    assert_eq!(
        input_idx,
        captures.len(),
        "inline_subgraph_into: {} Op::Input nodes but {} captures",
        input_idx,
        captures.len()
    );
    sub_to_parent[&sub.outputs[0]]
}
