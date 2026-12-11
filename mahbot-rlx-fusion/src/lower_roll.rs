// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::pass::Pass;
use mahbot_rlx_ir::infer::GraphExt;
use mahbot_rlx_ir::*;
use std::collections::HashMap;

pub fn lower_roll(g: &mut Graph, x: NodeId, shifts: &[i64], dims: &[usize]) -> NodeId {
    let mut cur = x;
    for (&shift, &axis) in shifts.iter().zip(dims.iter()) {
        let n = match g.shape(cur).dims().get(axis).copied() {
            Some(Dim::Static(n)) => n,
            // A dynamic axis has no compile-time length, so the split point is
            // unknown. Leaving the node alone is wrong (no backend runs it), so
            // this is a hard error rather than a silent pass-through.
            _ => panic!("roll: axis {axis} must have a static length"),
        };
        if n == 0 {
            continue;
        }
        let k = shift.rem_euclid(n as i64) as usize;
        if k == 0 {
            continue;
        }
        let tail = g.narrow_(cur, axis, n - k, k);
        let head = g.narrow_(cur, axis, 0, n - k);
        cur = g.concat_(vec![tail, head], axis);
    }
    cur
}

pub struct LowerRoll;

impl Pass for LowerRoll {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::Roll]
    }

    fn name(&self) -> &str {
        "lower_roll"
    }

    fn run(&self, graph: Graph) -> Graph {
        if !graph
            .nodes()
            .iter()
            .any(|n| matches!(n.op, Op::Roll { .. }))
        {
            return graph;
        }

        let mut new_graph = Graph::new(&graph.name);
        let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();

        for node in graph.nodes() {
            let new_id = if let Op::Roll { shifts, dims } = &node.op {
                let x = id_map[&node.inputs[0]];
                lower_roll(&mut new_graph, x, shifts, dims)
            } else {
                let inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
                new_graph.add_node(node.op.clone(), inputs, node.shape.clone())
            };
            id_map.insert(node.id, new_id);
        }

        let new_outputs: Vec<NodeId> = graph.outputs.iter().map(|i| id_map[i]).collect();
        new_graph.set_outputs(new_outputs);
        new_graph
    }
}
