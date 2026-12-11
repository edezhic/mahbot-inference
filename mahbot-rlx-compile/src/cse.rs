// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Common subexpression elimination: value-number each interior node in
//! topological order and collapse duplicates onto the first occurrence.
//!
//! Leaves are never merged (two inputs of one shape are different values), and
//! nondeterministic ops are never merged even when configured identically.

use mahbot_rlx_fusion::pass::Pass;
use mahbot_rlx_ir::{Graph, NodeId};
use std::collections::HashMap;

pub struct CommonSubexpressionElimination;

impl Pass for CommonSubexpressionElimination {
    fn name(&self) -> &str {
        "common_subexpression_elimination"
    }

    fn run(&self, graph: Graph) -> Graph {
        let mut new_graph = Graph::new(&graph.name);
        let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
        let mut buckets: HashMap<u64, Vec<NodeId>> = HashMap::new();

        for node in graph.nodes() {
            let new_inputs: Vec<NodeId> = node.inputs.iter().map(|id| id_map[id]).collect();

            if !new_inputs.is_empty() && !node.op.is_nondeterministic() {
                let key = mahbot_rlx_ir::node_value_key(&node.op, &new_inputs, &node.shape);
                let existing = buckets.get(&key).and_then(|candidates| {
                    candidates.iter().copied().find(|&cand| {
                        let c = new_graph.node(cand);
                        c.inputs == new_inputs
                            && c.shape == node.shape
                            && mahbot_rlx_ir::ops_deep_eq(
                                &c.op,
                                &node.op,
                                mahbot_rlx_ir::IgnoreConfig::SEMANTIC,
                            )
                    })
                });
                if let Some(existing) = existing {
                    id_map.insert(node.id, existing);
                    continue;
                }
                let new_id = new_graph.add_node(node.op.clone(), new_inputs, node.shape.clone());
                if node.name.is_some() || node.origin.is_some() {
                    let n = new_graph.node_mut(new_id);
                    n.name = node.name.clone();
                    n.origin = node.origin.clone();
                }
                buckets.entry(key).or_default().push(new_id);
                id_map.insert(node.id, new_id);
            } else {
                let new_id = new_graph.add_node(node.op.clone(), new_inputs, node.shape.clone());
                if node.name.is_some() || node.origin.is_some() {
                    let n = new_graph.node_mut(new_id);
                    n.name = node.name.clone();
                    n.origin = node.origin.clone();
                }
                id_map.insert(node.id, new_id);
            }
        }

        let new_outputs: Vec<NodeId> = graph.outputs.iter().map(|id| id_map[id]).collect();
        new_graph.set_outputs(new_outputs);
        new_graph
    }
}

#[cfg(test)]
mod key_equivalence_tests {
    use super::*;
    use mahbot_rlx_ir::op::{Activation, BinaryOp};
    use mahbot_rlx_ir::{DType, IgnoreConfig, Op, Shape};
    use std::collections::HashMap;

    /// The previous algorithm verbatim — an exact `(Debug(op), inputs,
    /// Debug(shape))` key — as the oracle the hash-bucketed version must agree
    /// with: the rewrite trades allocations for a hash, not exactness.
    fn cse_with_exact_string_keys(graph: Graph) -> Graph {
        let mut new_graph = Graph::new(&graph.name);
        let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
        let mut seen: HashMap<(String, Vec<NodeId>, String), NodeId> = HashMap::new();

        for node in graph.nodes() {
            let new_inputs: Vec<NodeId> = node.inputs.iter().map(|id| id_map[id]).collect();
            if !new_inputs.is_empty() {
                let key = (
                    format!("{:?}", node.op),
                    new_inputs.clone(),
                    format!("{:?}", node.shape),
                );
                if let Some(&existing) = seen.get(&key) {
                    id_map.insert(node.id, existing);
                    continue;
                }
                let new_id = new_graph.add_node(node.op.clone(), new_inputs, node.shape.clone());
                seen.insert(key, new_id);
                id_map.insert(node.id, new_id);
            } else {
                let new_id = new_graph.add_node(node.op.clone(), new_inputs, node.shape.clone());
                id_map.insert(node.id, new_id);
            }
        }
        new_graph.set_outputs(graph.outputs.iter().map(|id| id_map[id]).collect());
        new_graph
    }

    fn duplicate_rich_graph() -> Graph {
        let mut g = Graph::new("dups");
        let f32s = Shape::new(&[4, 4], DType::F32);
        let f16s = Shape::new(&[4, 4], DType::F16);
        let x = g.input("x", f32s.clone());
        let y = g.input("y", f32s.clone());

        let mut tail = Vec::new();
        for _ in 0..8 {
            tail.push(g.binary(BinaryOp::Add, x, y, f32s.clone()));
            tail.push(g.binary(BinaryOp::Mul, x, y, f32s.clone()));
            tail.push(g.binary(BinaryOp::Sub, y, x, f32s.clone()));
            tail.push(g.binary(BinaryOp::Sub, x, y, f32s.clone()));
            tail.push(g.add_node(Op::Activation(Activation::Gelu), vec![x], f32s.clone()));
            tail.push(g.add_node(Op::Activation(Activation::Relu), vec![x], f32s.clone()));
            tail.push(g.add_node(Op::Cast { to: DType::F16 }, vec![x], f16s.clone()));
        }
        let mut acc = tail[0];
        for &t in &tail[1..] {
            acc = g.binary(BinaryOp::Add, acc, t, f32s.clone());
        }
        g.set_outputs(vec![acc]);
        g
    }

    #[test]
    fn hash_bucketed_keys_agree_with_exact_string_keys() {
        let graph = duplicate_rich_graph();
        let fast = CommonSubexpressionElimination.run(graph.clone());
        let oracle = cse_with_exact_string_keys(graph);
        assert!(
            fast.structurally_eq(&oracle, IgnoreConfig::SEMANTIC),
            "hash-bucketed CSE diverged from the exact-key oracle\n--- fast ---\n{fast}\n--- oracle ---\n{oracle}"
        );
    }
}
