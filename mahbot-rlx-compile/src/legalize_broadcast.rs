// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Rewrite a non-trailing broadcast into an explicit `Op::Expand`, so every
//! `Op::Binary` is element-wise over identically-shaped operands.
//!
//! A modulo-style binary kernel (`rhs[i % rhs_len]`) is correct only when the
//! operand's shape is identical to the output's, a scalar, or a *trailing* slice
//! of it.

use mahbot_rlx_ir::shape::Dim;
use mahbot_rlx_ir::{Graph, Node, NodeId, Op, Shape};
use std::collections::HashMap;

use mahbot_rlx_fusion::pass::Pass;

pub struct LegalizeBroadcast;

impl LegalizeBroadcast {
    pub fn new() -> Self {
        Self
    }
}

impl Default for LegalizeBroadcast {
    fn default() -> Self {
        Self::new()
    }
}

impl Pass for LegalizeBroadcast {
    fn name(&self) -> &str {
        "legalize_broadcast"
    }
    fn run(&self, graph: Graph) -> Graph {
        run(graph)
    }
}

pub fn run(graph: Graph) -> Graph {
    legalize_custom_attention_mask(run_with_remap(graph).0)
}

pub fn run_with_remap(graph: Graph) -> (Graph, HashMap<NodeId, NodeId>) {
    let mut out = Graph::new(&graph.name);
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();

    for node in graph.nodes() {
        let new_id = legalize_node(node, &graph, &id_map, &mut out);
        id_map.insert(node.id, new_id);
    }

    let new_outputs: Vec<NodeId> = graph.outputs.iter().map(|id| id_map[id]).collect();
    out.set_outputs(new_outputs);
    (out, id_map)
}

fn legalize_node(
    node: &Node,
    fwd_graph: &Graph,
    id_map: &HashMap<NodeId, NodeId>,
    out: &mut Graph,
) -> NodeId {
    let new_inputs: Vec<NodeId> = node.inputs.iter().map(|id| id_map[id]).collect();

    if matches!(node.op, Op::Binary(_)) && node.inputs.len() == 2 {
        let out_shape = &node.shape;
        let lhs_shape = fwd_graph.node(node.inputs[0]).shape.clone();
        let rhs_shape = fwd_graph.node(node.inputs[1]).shape.clone();

        let lhs_id = maybe_expand(new_inputs[0], &lhs_shape, out_shape, out);
        let rhs_id = maybe_expand(new_inputs[1], &rhs_shape, out_shape, out);
        return out.add_node(node.op.clone(), vec![lhs_id, rhs_id], node.shape.clone());
    }

    out.add_node(node.op.clone(), new_inputs, node.shape.clone())
}

/// Rewrite a custom attention mask so the dense-read path skips the rest of
/// that pass.
pub fn legalize_custom_attention_mask(graph: Graph) -> Graph {
    let needs = graph.nodes().iter().any(|n| {
        matches!(
            n.op,
            Op::Attention {
                mask_kind: mahbot_rlx_ir::op::MaskKind::Custom,
                ..
            }
        )
    });
    if !needs {
        return graph;
    }
    let mut out = Graph::new(&graph.name);
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    for node in graph.nodes() {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|id| id_map[id]).collect();
        let new_id = widen_custom_mask(node, &graph, &new_inputs, &mut out)
            .unwrap_or_else(|| out.add_node(node.op.clone(), new_inputs, node.shape.clone()));
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(graph.outputs.iter().map(|i| id_map[i]).collect());
    out
}

fn widen_custom_mask(
    node: &Node,
    fwd_graph: &Graph,
    new_inputs: &[NodeId],
    out: &mut Graph,
) -> Option<NodeId> {
    let Op::Attention {
        num_heads,
        head_dim,
        mask_kind: mahbot_rlx_ir::op::MaskKind::Custom,
        ..
    } = &node.op
    else {
        return None;
    };
    if node.inputs.len() < 4 {
        return None;
    }
    let q_shape = &fwd_graph.node(node.inputs[0]).shape;
    let k_shape = &fwd_graph.node(node.inputs[1]).shape;
    let m_shape = &fwd_graph.node(node.inputs[3]).shape;
    if q_shape.rank() < 3 || k_shape.rank() < 3 {
        return None;
    }
    let m_elems = m_shape.num_elements()?;
    let geom = mahbot_rlx_ir::attention_geom(q_shape, k_shape, *num_heads, *head_dim);
    if geom.batch <= 1 || m_elems != geom.seq_k {
        return None;
    }
    let dt = m_shape.dtype();
    let flat = out.reshape(
        new_inputs[3],
        vec![1, geom.seq_k as i64],
        Shape::new(&[1, geom.seq_k], dt),
    );
    let wide = out.add_node(
        Op::Expand {
            target_shape: vec![geom.batch as i64, geom.seq_k as i64],
        },
        vec![flat],
        Shape::new(&[geom.batch, geom.seq_k], dt),
    );
    let mut ins = new_inputs.to_vec();
    ins[3] = wide;
    Some(out.add_node(node.op.clone(), ins, node.shape.clone()))
}

fn maybe_expand(id: NodeId, src: &Shape, target: &Shape, out: &mut Graph) -> NodeId {
    if shape_eq(src, target) {
        return id;
    }
    if is_scalar(src) {
        return id;
    }
    if is_clean_trailing_broadcast(src, target) {
        return id;
    }

    let target_dims_i64: Vec<i64> = target
        .dims()
        .iter()
        .map(|d| match d {
            Dim::Static(n) => *n as i64,
            Dim::Dynamic(_) => -1,
        })
        .collect();
    out.add_node(
        Op::Expand {
            target_shape: target_dims_i64,
        },
        vec![id],
        target.clone(),
    )
}

fn shape_eq(a: &Shape, b: &Shape) -> bool {
    a.dims() == b.dims() && a.dtype() == b.dtype()
}

fn is_scalar(s: &Shape) -> bool {
    let n: usize = s
        .dims()
        .iter()
        .filter_map(|d| match d {
            Dim::Static(n) => Some(*n),
            _ => None,
        })
        .product();
    n == 1
}

fn is_clean_trailing_broadcast(src: &Shape, target: &Shape) -> bool {
    let s_dims = src.dims();
    let t_dims = target.dims();
    if s_dims.len() > t_dims.len() {
        return false;
    }
    let off = t_dims.len() - s_dims.len();
    for i in 0..s_dims.len() {
        match (s_dims[i], t_dims[off + i]) {
            (Dim::Static(a), Dim::Static(b)) if a == b => {}
            (Dim::Dynamic(a), Dim::Dynamic(b)) if a == b => {}
            _ => return false,
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::op::*;
    use mahbot_rlx_ir::*;

    #[test]
    fn expands_only_where_the_index_does_not_repeat() {
        let f = DType::F32;
        for (name, a_shape, b_shape) in [
            ("eq", vec![4, 8], vec![4, 8]),
            ("trail", vec![4, 8], vec![8]),
        ] {
            let mut g = Graph::new(name);
            let a = g.input("a", Shape::new(&a_shape, f));
            let b = g.input("b", Shape::new(&b_shape, f));
            let c = g.binary(BinaryOp::Add, a, b, Shape::new(&a_shape, f));
            g.set_outputs(vec![c]);
            let n_before = g.len();
            assert_eq!(run(g).len(), n_before, "{name}: no Expand expected");
        }
    }

    #[test]
    fn inserts_expand_for_channel_broadcast() {
        let f = DType::F32;
        let mut g = Graph::new("chan");
        let a = g.input("a", Shape::new(&[1, 2, 3, 3], f));
        let b = g.input("b", Shape::new(&[1, 2, 1, 1], f));
        let c = g.binary(BinaryOp::Add, a, b, Shape::new(&[1, 2, 3, 3], f));
        g.set_outputs(vec![c]);
        let g2 = run(g);
        assert!(
            g2.nodes().iter().any(|n| matches!(n.op, Op::Expand { .. })),
            "Expand should be inserted for [1,2,1,1] → [1,2,3,3]"
        );
    }
}
