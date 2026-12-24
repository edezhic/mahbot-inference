// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Decompose tier-2 fused MIR ops into primitives for the backends.

use mahbot_rlx_ir::op::*;
use mahbot_rlx_ir::shape::Shape as IrShape;
use mahbot_rlx_ir::{Graph, NodeId, Op};
use std::collections::HashMap;

mod fused;

use fused::*;

pub fn unfuse_fused_ops(g: Graph) -> Graph {
    let mut out = Graph::new(g.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();

    // Snapshot inputs so we don't double-borrow during iteration.
    let original_outputs = g.outputs.clone();
    let nodes: Vec<mahbot_rlx_ir::Node> = g.nodes().to_vec();

    for node in &nodes {
        let new_inputs: Vec<NodeId> = node
            .inputs
            .iter()
            .map(|i| {
                *id_map.get(i).unwrap_or_else(|| {
                    panic!(
                        "unfuse_fused_ops: node {:?} ({}) references input {i:?} \
                 which has not been mapped — graph is not in strict topological \
                 order at the start of this pass. Run \
                 `legalize_multi_axis_reduce` before this pass if the input came \
                 from a user-built multi-axis `Op::Reduce`, or check for an \
                 upstream rewriter that left a dangling NodeId.",
                        node.id, node.op,
                    )
                })
            })
            .collect();
        let new_id = match &node.op {
            Op::FusedMatMulBiasAct { .. } => {
                unfuse_fused_mat_mul_bias_act(node, new_inputs, &mut out)
            }
            Op::FusedConvBiasAct { .. } => unfuse_fused_conv_bias_act(node, new_inputs, &mut out),
            Op::FusedResidualLN { .. } => unfuse_fused_residual_l_n(node, new_inputs, &mut out),
            Op::FusedResidualRmsNorm { .. } => {
                unfuse_fused_residual_rms_norm(node, new_inputs, &mut out)
            }
            Op::FusedSwiGLU { .. } => unfuse_fused_swi_g_l_u(node, new_inputs, &mut out),
            _ => {
                // GatedResidual keeps its fused form.
                out.add_node(node.op.clone(), new_inputs, node.shape.clone())
            }
        };
        id_map.insert(node.id, new_id);
    }

    let new_outputs: Vec<NodeId> = original_outputs.iter().map(|i| id_map[i]).collect();
    out.set_outputs(new_outputs);
    out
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
