// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Decompose tier-2 fused MIR ops into primitives for the backends.

use mahbot_rlx_ir::op::*;
use mahbot_rlx_ir::shape::Shape as IrShape;
use mahbot_rlx_ir::{Dim, Graph, NodeId, Op};
use std::collections::HashMap;

mod fused;
mod rnn;

use fused::*;
use rnn::*;

/// Expand **only** `Op::GatedDeltaNet` into its primitive chain.
///
/// [`unfuse_fused_ops`] keeps GDN fused because unrolling the time loop costs
/// ~32× on a backend that *has* a GDN kernel. A device with no GDN kernel at
/// all has no such trade to make: leaving the node fused means it reaches the
/// scheduler and panics.
///
/// A `carry_state` node updates its state input IN PLACE: the fused kernels
/// leave the final state in that buffer, and graphs read it back through the
/// same input node after the scan (Qwen3.5's prefill and decode export it that
/// way). The expansion computes the final state as a new value, so every node
/// after the scan that reads the state input is pointed at it instead — or
/// those reads would silently return the initial state.
pub fn unfuse_gated_delta_net_always(g: Graph) -> Graph {
    let mut out = Graph::new(g.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    let original_outputs = g.outputs.clone();
    let nodes: Vec<mahbot_rlx_ir::Node> = g.nodes().to_vec();
    for node in &nodes {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = match &node.op {
            Op::GatedDeltaNet { carry_state, .. } => {
                let (y, final_state) =
                    unfuse_gated_delta_net_with_state(node, new_inputs, &mut out);
                if *carry_state && let Some(fs) = final_state {
                    id_map.insert(node.inputs[5], fs);
                }
                y
            }
            _ => out.add_node(node.op.clone(), new_inputs, node.shape.clone()),
        };
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(original_outputs.iter().map(|i| id_map[i]).collect());
    out
}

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
            Op::FusedAttentionBlock { .. } => {
                unfuse_fused_attention_block(node, new_inputs, &mut out)
            }
            Op::FusedTransformerLayer { .. } => {
                unfuse_fused_transformer_layer(node, new_inputs, &mut out)
            }
            Op::FusedSwiGLU { .. } => unfuse_fused_swi_g_l_u(node, new_inputs, &mut out),
            Op::Lstm { .. } => unfuse_lstm(node, new_inputs, &mut out),
            Op::Gru { .. } => unfuse_gru(node, new_inputs, &mut out),
            Op::Rnn { .. } => unfuse_rnn(node, new_inputs, &mut out),
            Op::Mamba2 { .. } => unfuse_mamba2(node, new_inputs, &mut out),
            Op::SelectiveScan { .. } => unfuse_selective_scan(node, new_inputs, &mut out),
            _ => {
                // AdaLayerNorm / GatedResidual / GatedDeltaNet keep their fused form.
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
    crate::control_flow::inline_subgraph_into(&expanded, inputs, out)
}

pub fn expand_attention_block(
    out: &mut Graph,
    new_inputs: &[NodeId],
    num_heads: usize,
    head_dim: usize,
    has_bias: bool,
    has_rope: bool,
) -> NodeId {
    let nh = num_heads;
    let dh = head_dim;
    let hd = nh * dh;
    let in_hidden = new_inputs[0];
    let in_qkv_w = new_inputs[1];
    let in_out_w = new_inputs[2];
    let in_mask = new_inputs[3];
    let mut next_idx = 4;
    let (in_qkv_b, in_out_b) = if has_bias {
        let qb = new_inputs[next_idx];
        let ob = new_inputs[next_idx + 1];
        next_idx += 2;
        (Some(qb), Some(ob))
    } else {
        (None, None)
    };
    let (in_rope_cos, in_rope_sin) = if has_rope {
        let c = new_inputs[next_idx];
        let s = new_inputs[next_idx + 1];
        (Some(c), Some(s))
    } else {
        (None, None)
    };

    let h_shape = out.node(in_hidden).shape.clone();
    let dtype = h_shape.dtype();
    let b = h_shape.dim(0);
    let s = h_shape.dim(1);

    let qkv_shape = IrShape::from_dims(&[b, s, Dim::Static(3 * hd)], dtype);
    let mut qkv = out.matmul(in_hidden, in_qkv_w, qkv_shape.clone());
    if let Some(qb) = in_qkv_b {
        let qb_b = out.add_node(
            Op::Expand {
                target_shape: qkv_shape
                    .dims()
                    .iter()
                    .map(|d| match d {
                        Dim::Static(n) => *n as i64,
                        _ => -1,
                    })
                    .collect(),
            },
            vec![qb],
            qkv_shape.clone(),
        );
        qkv = out.binary(BinaryOp::Add, qkv, qb_b, qkv_shape);
    }

    let qkv_part_shape = IrShape::from_dims(&[b, s, Dim::Static(hd)], dtype);
    let q = out.add_node(
        Op::Narrow {
            axis: 2,
            start: 0,
            len: hd,
        },
        vec![qkv],
        qkv_part_shape.clone(),
    );
    let k = out.add_node(
        Op::Narrow {
            axis: 2,
            start: hd,
            len: hd,
        },
        vec![qkv],
        qkv_part_shape.clone(),
    );
    let v = out.add_node(
        Op::Narrow {
            axis: 2,
            start: 2 * hd,
            len: hd,
        },
        vec![qkv],
        qkv_part_shape,
    );

    let r4_shape = IrShape::from_dims(&[b, s, Dim::Static(nh), Dim::Static(dh)], dtype);
    let bhsd_shape = IrShape::from_dims(&[b, Dim::Static(nh), s, Dim::Static(dh)], dtype);

    let s_static = match s {
        Dim::Static(n) => n,
        _ => panic!("FAB unfuse: dyn S"),
    };
    let b_static = match b {
        Dim::Static(n) => n,
        _ => panic!("FAB unfuse: dyn B"),
    };
    let r4_dims_i64 = vec![b_static as i64, s_static as i64, nh as i64, dh as i64];

    let q_4d = out.reshape(q, r4_dims_i64.clone(), r4_shape.clone());
    let k_4d = out.reshape(k, r4_dims_i64.clone(), r4_shape.clone());
    let v_4d = out.reshape(v, r4_dims_i64, r4_shape);

    let q_h = out.add_node(
        Op::Transpose {
            perm: vec![0, 2, 1, 3],
        },
        vec![q_4d],
        bhsd_shape.clone(),
    );
    let k_h = out.add_node(
        Op::Transpose {
            perm: vec![0, 2, 1, 3],
        },
        vec![k_4d],
        bhsd_shape.clone(),
    );
    let v_h = out.add_node(
        Op::Transpose {
            perm: vec![0, 2, 1, 3],
        },
        vec![v_4d],
        bhsd_shape.clone(),
    );

    let (q_h, k_h) = if let (Some(rc), Some(rs)) = (in_rope_cos, in_rope_sin) {
        let q_rot = out.add_node(
            Op::Rope {
                head_dim: dh,
                n_rot: dh,
                style: RopeStyle::NeoX,
            },
            vec![q_h, rc, rs],
            bhsd_shape.clone(),
        );
        let k_rot = out.add_node(
            Op::Rope {
                head_dim: dh,
                n_rot: dh,
                style: RopeStyle::NeoX,
            },
            vec![k_h, rc, rs],
            bhsd_shape.clone(),
        );
        (q_rot, k_rot)
    } else {
        (q_h, k_h)
    };

    let attn_h = out.attention(q_h, k_h, v_h, in_mask, nh, dh, bhsd_shape);

    let bshd_shape = IrShape::from_dims(&[b, s, Dim::Static(nh), Dim::Static(dh)], dtype);
    let attn_back = out.add_node(
        Op::Transpose {
            perm: vec![0, 2, 1, 3],
        },
        vec![attn_h],
        bshd_shape,
    );
    let bsh_shape = IrShape::from_dims(&[b, s, Dim::Static(hd)], dtype);
    let attn_2d = out.reshape(
        attn_back,
        vec![b_static as i64, s_static as i64, hd as i64],
        bsh_shape.clone(),
    );

    let mut out_node = out.matmul(attn_2d, in_out_w, bsh_shape.clone());
    if let Some(ob) = in_out_b {
        let ob_b = out.add_node(
            Op::Expand {
                target_shape: bsh_shape
                    .dims()
                    .iter()
                    .map(|d| match d {
                        Dim::Static(n) => *n as i64,
                        _ => -1,
                    })
                    .collect(),
            },
            vec![ob],
            bsh_shape.clone(),
        );
        out_node = out.binary(BinaryOp::Add, out_node, ob_b, bsh_shape);
    }
    out_node
}

pub fn unfuse_dit_modulation(g: Graph) -> Graph {
    if !g
        .nodes()
        .iter()
        .any(|n| matches!(n.op, Op::AdaLayerNorm { .. } | Op::GatedResidual))
    {
        return g;
    }

    let mut out = Graph::new(g.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    let original_outputs = g.outputs.clone();
    let nodes: Vec<mahbot_rlx_ir::Node> = g.nodes().to_vec();

    for node in &nodes {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = match &node.op {
            Op::AdaLayerNorm { .. } => unfuse_ada_layer_norm(node, new_inputs, &mut out),
            Op::GatedResidual => unfuse_gated_residual(node, new_inputs, &mut out),
            other => out.add_node(other.clone(), new_inputs, node.shape.clone()),
        };
        id_map.insert(node.id, new_id);
    }

    let new_outputs: Vec<NodeId> = original_outputs.iter().map(|i| id_map[i]).collect();
    out.set_outputs(new_outputs);
    out
}
