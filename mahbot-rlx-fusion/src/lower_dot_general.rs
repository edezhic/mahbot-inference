// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lower `Op::DotGeneral` to primitive ops (MatMul + Transpose + Reshape).

use crate::rewriter::{MatchRewrite, RewriteCtx};
use mahbot_rlx_ir::*;

pub struct LowerDotGeneral;

impl MatchRewrite for LowerDotGeneral {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::DotGeneral]
    }

    fn name(&self) -> &str {
        "lower_dot_general"
    }

    fn matches(&self, _graph: &Graph, node: &Node) -> bool {
        matches!(
            &node.op,
            Op::DotGeneral {
                lhs_contracting,
                rhs_contracting,
                lhs_batch,
                rhs_batch,
            } if lhs_batch.is_empty()
                && rhs_batch.is_empty()
                && lhs_contracting.as_slice() == [1]
                && rhs_contracting.as_slice() == [0]
        )
    }

    fn rewrite(&self, node: &Node, ctx: &mut RewriteCtx) -> Option<NodeId> {
        let (lhs, rhs) = (ctx.input(0), ctx.input(1));
        Some(ctx.emit(Op::MatMul, vec![lhs, rhs], node.shape.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::{DType, Shape};

    fn dot_general_graph(
        lhs_contracting: Vec<usize>,
        rhs_contracting: Vec<usize>,
        lhs_batch: Vec<usize>,
        rhs_batch: Vec<usize>,
    ) -> Graph {
        let mut g = Graph::new("dg");
        let a = g.input("a", Shape::new(&[2, 4], DType::F32));
        let b = g.input("b", Shape::new(&[4, 3], DType::F32));
        let out = g.add_node(
            Op::DotGeneral {
                lhs_contracting,
                rhs_contracting,
                lhs_batch,
                rhs_batch,
            },
            vec![a, b],
            Shape::new(&[2, 3], DType::F32),
        );
        g.set_outputs(vec![out]);
        g
    }

    #[test]
    fn matches_only_the_plain_matmul_contraction() {
        let pass = LowerDotGeneral;
        let plain = dot_general_graph(vec![1], vec![0], vec![], vec![]);
        assert!(pass.matches(&plain, plain.nodes().iter().last().unwrap()));
        for g in [
            dot_general_graph(vec![0], vec![0], vec![], vec![]),
            dot_general_graph(vec![1], vec![1], vec![], vec![]),
            dot_general_graph(vec![1], vec![0], vec![0], vec![0]),
        ] {
            assert!(!pass.matches(&g, g.nodes().iter().last().unwrap()));
        }
    }
}
