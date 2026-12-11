// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::pass::Pass;
use mahbot_rlx_ir::infer::GraphExt;
use mahbot_rlx_ir::op::ReduceOp;
use mahbot_rlx_ir::*;
use std::collections::HashMap;

const NEG_SENTINEL: f32 = -3.0e38;

fn static_dims(g: &Graph, x: NodeId) -> Vec<usize> {
    g.shape(x)
        .dims()
        .iter()
        .map(|d| d.unwrap_static())
        .collect()
}

fn prefix_mask(g: &mut Graph, rank: usize, axis: usize, len: usize, exclusive: bool) -> NodeId {
    let mut mask = vec![0f32; len * len];
    for i in 0..len {
        for j in 0..len {
            let keep = if exclusive { j < i } else { j <= i };
            mask[i * len + j] = keep as u8 as f32;
        }
    }
    let data: Vec<u8> = mask.iter().flat_map(|v| v.to_le_bytes()).collect();
    let node = g.add_node(
        Op::Constant { data },
        vec![],
        Shape::new(&[len, len], DType::F32),
    );
    let mut bshape = vec![1i64; rank + 1];
    bshape[axis] = len as i64;
    bshape[axis + 1] = len as i64;
    g.reshape_(node, bshape)
}

fn reduce_key(
    g: &mut Graph,
    x: NodeId,
    key_axis: usize,
    out_dims: &[usize],
    op: ReduceOp,
) -> NodeId {
    let dtype = g.shape(x).dtype();
    g.reduce(x, op, vec![key_axis], false, Shape::new(out_dims, dtype))
}

pub fn lower_cumprod(g: &mut Graph, x: NodeId, axis: i32, exclusive: bool) -> NodeId {
    let dims = static_dims(g, x);
    let rank = dims.len();
    let axis = if axis < 0 {
        (axis + rank as i32).max(0) as usize
    } else {
        axis as usize
    };
    let len = dims[axis];
    let dtype = g.shape(x).dtype();

    let mut q_dims: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
    q_dims.insert(axis, 1);
    let xq = g.reshape_(x, q_dims);

    let keep = prefix_mask(g, rank, axis, len, exclusive);
    let one = g.full(&[1], 1.0, dtype);
    let x_m1 = g.sub(xq, one);
    let scaled = g.mul(keep, x_m1);
    let one2 = g.full(&[1], 1.0, dtype);
    let masked = g.add(scaled, one2);

    reduce_key(g, masked, axis + 1, &dims, ReduceOp::Prod)
}

pub fn lower_cummax(g: &mut Graph, x: NodeId, axis: i32, exclusive: bool) -> NodeId {
    let dims = static_dims(g, x);
    let rank = dims.len();
    let axis = if axis < 0 {
        (axis + rank as i32).max(0) as usize
    } else {
        axis as usize
    };
    let len = dims[axis];
    let dtype = g.shape(x).dtype();

    let mut q_dims: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
    q_dims.insert(axis, 1);
    let xq = g.reshape_(x, q_dims);

    let keep = prefix_mask(g, rank, axis, len, exclusive);
    let kx = g.mul(keep, xq);
    let one = g.full(&[1], 1.0, dtype);
    let inv = g.sub(one, keep); // 1 - keep
    let sent = g.full(&[1], NEG_SENTINEL, dtype);
    let masked_gap = g.mul(inv, sent);
    let masked = g.add(kx, masked_gap);

    reduce_key(g, masked, axis + 1, &dims, ReduceOp::Max)
}

pub struct LowerCumulative;

impl Pass for LowerCumulative {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::CumProd, OpKind::CumMax]
    }

    fn name(&self) -> &str {
        "lower_cumulative"
    }

    fn run(&self, graph: Graph) -> Graph {
        if !graph
            .nodes()
            .iter()
            .any(|n| matches!(n.op, Op::CumProd { .. } | Op::CumMax { .. }))
        {
            return graph;
        }

        let mut new_graph = Graph::new(&graph.name);
        let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();

        for node in graph.nodes() {
            let inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
            let new_id = match &node.op {
                Op::CumProd { axis, exclusive } => {
                    lower_cumprod(&mut new_graph, inputs[0], *axis, *exclusive)
                }
                Op::CumMax { axis, exclusive } => {
                    lower_cummax(&mut new_graph, inputs[0], *axis, *exclusive)
                }
                _ => new_graph.add_node(node.op.clone(), inputs, node.shape.clone()),
            };
            id_map.insert(node.id, new_id);
        }

        let new_outputs: Vec<NodeId> = graph.outputs.iter().map(|i| id_map[i]).collect();
        new_graph.set_outputs(new_outputs);
        new_graph
    }
}
