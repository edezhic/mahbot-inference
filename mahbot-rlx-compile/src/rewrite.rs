// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Auto-rewriter — decompose unsupported ops into primitives the backend claims.
//!
//! When [`legalize_for_backend`] fails, structural lowers and fused-op unfuse
//! passes run until the graph legalizes or no progress is made.

use std::collections::{HashMap, HashSet};

use mahbot_rlx_fusion::fusion::UnfuseElementwiseRegions;
use mahbot_rlx_fusion::lower_kv_append::LowerKvAppend;
use mahbot_rlx_fusion::lower_pad::LowerPad;
use mahbot_rlx_fusion::lower_reduce_axes::LowerNonLastAxisReduce;
use mahbot_rlx_fusion::lower_softmax::LowerSoftmaxAxis;
use mahbot_rlx_fusion::lower_structural::LowerStructural;
use mahbot_rlx_fusion::pass::Pass;
use mahbot_rlx_fusion::unfuse::unfuse_fused_ops;
use mahbot_rlx_ir::{Graph, LowerContext, NodeId, Op, OpKind, lookup_op};

use crate::legalize::legalize_for_backend;

// Test the capability, not an op list: ops `unfuse_fused_ops` decomposes carry
// `OpCaps::FUSED` (GatedResidual stays fused, so it does not).
fn needs_unfuse(kinds: &HashSet<OpKind>) -> bool {
    kinds.iter().any(|k| k.has(mahbot_rlx_ir::OpCaps::FUSED))
}

/// The decomposition loop below dispatches a lowering whenever the offending op is
/// still present, so a pass that changes nothing ends the loop.
fn apply(graph: &mut Graph, changed: &mut bool, pass: &dyn Pass) {
    let taken = std::mem::replace(graph, Graph::new(""));
    let result = pass.run_detecting_change(taken);
    *graph = result.graph;
    *changed |= result.ir_changed.changed();
}

fn apply_fn(graph: &mut Graph, changed: &mut bool, lower: impl FnOnce(Graph) -> Graph) {
    let taken = std::mem::replace(graph, Graph::new(""));
    let before = taken.fingerprint();
    let out = lower(taken);
    *changed |= out.fingerprint() != before;
    *graph = out;
}

/// Inline every `Op::Custom` whose registered extension provides a `lower`,
/// rewriting it into primitives, plus the fused ops a minimal backend cannot run.
pub fn lower_custom_ops(graph: Graph) -> Graph {
    if !graph
        .nodes()
        .iter()
        .any(|n| matches!(n.op, Op::Custom { .. }))
    {
        return graph;
    }
    let mut out = Graph::new(&graph.name);
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    for node in graph.nodes() {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = match &node.op {
            Op::Custom { name, .. } => {
                let lowered = lookup_op(name).and_then(|ext| {
                    let mut ctx = LowerContext {
                        inputs: &new_inputs,
                        out: &mut out,
                    };
                    ext.lower(node, &mut ctx)
                });
                match lowered {
                    Some(id) => id,
                    None => out.add_node_like(node, new_inputs),
                }
            }
            _ => out.add_node_like(node, new_inputs),
        };
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(graph.outputs.iter().map(|o| id_map[o]).collect());
    out
}

pub fn rewrite_for_backend(mut graph: Graph, supported: &[OpKind]) -> Graph {
    graph = lower_custom_ops(graph);

    graph = LowerSoftmaxAxis.run(graph);

    graph = LowerKvAppend::NON_ALIASABLE.run(graph);

    if supported.is_empty() {
        return graph;
    }

    for _ in 0..16 {
        let bad: HashSet<OpKind> = match legalize_for_backend(&graph, supported) {
            Ok(()) => return graph,
            Err(bad) => bad.into_iter().map(|(_, k)| k).collect(),
        };

        let mut changed = false;

        if bad.contains(&OpKind::Pad) {
            apply(&mut graph, &mut changed, &LowerPad);
        }
        if bad.contains(&OpKind::KvAppend) {
            apply(&mut graph, &mut changed, &LowerKvAppend::ALL);
        }
        if bad.contains(&OpKind::Clamp) {
            apply(&mut graph, &mut changed, &LowerStructural);
        }
        if bad.contains(&OpKind::ElementwiseRegion) {
            apply(&mut graph, &mut changed, &UnfuseElementwiseRegions::FOR_CPU);
        }
        if bad.contains(&OpKind::Reduce)
            || graph.nodes().iter().any(|n| {
                matches!(&n.op, Op::Reduce { axes, .. } if {
                    let rank = graph.shape(n.inputs[0]).rank();
                    axes.len() > 1 || (rank > 0 && axes.as_slice() != [rank - 1])
                })
            })
        {
            apply(&mut graph, &mut changed, &LowerNonLastAxisReduce);
        }
        if needs_unfuse(&bad) {
            apply_fn(&mut graph, &mut changed, unfuse_fused_ops);
        }

        if !changed {
            break;
        }
    }
    graph
}

pub fn legalize_or_rewrite_for_backend(
    graph: Graph,
    supported: &[OpKind],
) -> Result<Graph, Vec<(mahbot_rlx_ir::NodeId, OpKind)>> {
    if supported.is_empty() {
        return Ok(graph);
    }
    let graph = rewrite_for_backend(graph, supported);
    legalize_for_backend(&graph, supported).map(|()| graph)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::*;

    #[test]
    fn lower_custom_op_decomposes_to_primitives_for_restricted_backend() {
        use mahbot_rlx_ir::op::BinaryOp;
        use mahbot_rlx_ir::{LowerContext, Node, NodeId, OpExtension, register_op};
        use std::sync::Arc;

        struct DoubleOp;
        impl OpExtension for DoubleOp {
            fn name(&self) -> &str {
                "test_double_lower"
            }
            fn num_inputs(&self) -> usize {
                1
            }
            fn infer_shape(&self, inputs: &[&Shape], _: &[u8]) -> Shape {
                inputs[0].clone()
            }
            fn lower(&self, _node: &Node, ctx: &mut LowerContext) -> Option<NodeId> {
                let x = ctx.inputs[0];
                let shape = ctx.out.node(x).shape.clone();
                Some(
                    ctx.out
                        .add_node(Op::Binary(BinaryOp::Add), vec![x, x], shape),
                )
            }
        }
        register_op(Arc::new(DoubleOp));

        let f = DType::F32;
        let mut g = Graph::new("cust");
        let x = g.input("x", Shape::new(&[4], f));
        let y = g.custom_op("test_double_lower", vec![], vec![x]);
        g.set_outputs(vec![y]);

        let prims = &[OpKind::Input, OpKind::Binary];
        assert!(legalize_for_backend(&g, prims).is_err());

        let lowered = rewrite_for_backend(g, prims);
        assert!(legalize_for_backend(&lowered, prims).is_ok());
        assert!(
            !lowered
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::Custom { .. }))
        );
        assert!(
            lowered
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::Binary(BinaryOp::Add)))
        );
    }

    #[test]
    fn a_rewrite_makes_a_restricted_backend_legal() {
        let fused_mm = || {
            let f = DType::F32;
            let mut g = Graph::new("fused");
            let x = g.input("x", Shape::new(&[2, 8], f));
            let w = g.param("w", Shape::new(&[8, 4], f));
            let b = g.param("b", Shape::new(&[4], f));
            let out = g.fused_matmul_bias_act(x, w, b, None, Shape::new(&[2, 4], f));
            g.set_outputs(vec![out]);
            g
        };
        let supported = &[
            OpKind::Input,
            OpKind::Param,
            OpKind::MatMul,
            OpKind::Binary,
            OpKind::Expand,
            OpKind::Activation,
        ];
        let gone = |op: &Op| matches!(op, Op::FusedMatMulBiasAct { .. });
        let g = fused_mm();
        assert!(legalize_for_backend(&g, supported).is_err());
        let rewritten = rewrite_for_backend(g, supported);
        assert!(legalize_for_backend(&rewritten, supported).is_ok());
        assert!(!rewritten.nodes().iter().any(|n| gone(&n.op)));
    }
}
