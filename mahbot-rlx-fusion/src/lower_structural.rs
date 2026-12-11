// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::pass::Pass;
use mahbot_rlx_ir::infer::GraphExt;
use mahbot_rlx_ir::op::BinaryOp;
use mahbot_rlx_ir::*;
use std::collections::HashMap;

fn static_dims(g: &Graph, x: NodeId) -> Vec<usize> {
    g.shape(x)
        .dims()
        .iter()
        .map(|d| d.unwrap_static())
        .collect()
}

pub fn lower_clamp(g: &mut Graph, x: NodeId, min: f32, max: f32) -> NodeId {
    let dtype = g.shape(x).dtype();
    let shape = g.shape(x).clone();
    let lo = g.full(&[1], min, dtype);
    let hi = g.full(&[1], max, dtype);
    let m = g.add_node(Op::Binary(BinaryOp::Max), vec![x, lo], shape.clone());
    g.add_node(Op::Binary(BinaryOp::Min), vec![m, hi], shape)
}

pub fn lower_tile(g: &mut Graph, mut cur: NodeId, reps: &[usize]) -> NodeId {
    for (axis, &r) in reps.iter().enumerate() {
        if r <= 1 {
            continue;
        }
        let copies = vec![cur; r];
        cur = g.concat_(copies, axis);
    }
    cur
}

pub fn lower_trilu(g: &mut Graph, x: NodeId, upper: bool, diagonal: i64) -> NodeId {
    let dims = static_dims(g, x);
    let rank = dims.len();
    let dtype = g.shape(x).dtype();
    let (rows, cols) = (dims[rank - 2], dims[rank - 1]);
    let mut mask = vec![0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let keep = if upper {
                (c as i64 - r as i64) >= diagonal
            } else {
                (c as i64 - r as i64) <= diagonal
            };
            mask[r * cols + c] = keep as u8 as f32;
        }
    }
    let data: Vec<u8> = mask.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mask_node = g.add_node(
        Op::Constant { data },
        vec![],
        Shape::new(&[rows, cols], dtype),
    );
    let mut bshape = vec![1i64; rank];
    bshape[rank - 2] = rows as i64;
    bshape[rank - 1] = cols as i64;
    let mask_b = g.reshape_(mask_node, bshape);
    let shape = g.shape(x).clone();
    g.add_node(Op::Binary(BinaryOp::Mul), vec![x, mask_b], shape)
}

pub struct LowerStructural;

impl Pass for LowerStructural {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::Clamp, OpKind::Tile, OpKind::Trilu]
    }

    fn name(&self) -> &str {
        "lower_structural"
    }

    fn run(&self, graph: Graph) -> Graph {
        if !graph
            .nodes()
            .iter()
            .any(|n| matches!(n.op, Op::Clamp { .. } | Op::Tile { .. } | Op::Trilu { .. }))
        {
            return graph;
        }

        let mut new_graph = Graph::new(&graph.name);
        let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();

        for node in graph.nodes() {
            let inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
            let new_id = match &node.op {
                Op::Clamp { min, max } => lower_clamp(&mut new_graph, inputs[0], *min, *max),
                Op::Tile { reps } => lower_tile(&mut new_graph, inputs[0], reps),
                Op::Trilu { upper, diagonal } => {
                    lower_trilu(&mut new_graph, inputs[0], *upper, *diagonal)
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
