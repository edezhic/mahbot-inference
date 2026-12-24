// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Normalize [`Op::Softmax`] to the innermost axis, the one form backends
//! implement.

use crate::rewriter::{MatchRewrite, RewriteCtx};
use mahbot_rlx_ir::*;

fn swap_with_last_perm(rank: usize, axis: usize) -> Vec<usize> {
    let mut perm: Vec<usize> = (0..rank).collect();
    perm.swap(axis, rank - 1);
    perm
}

pub fn lower_softmax(g: &mut Graph, x: NodeId, axis: i32, out_shape: Shape) -> NodeId {
    let rank = out_shape.rank();
    assert!(rank > 0, "Softmax on a rank-0 tensor");
    let ax = if axis < 0 {
        (rank as i32 + axis) as usize
    } else {
        axis as usize
    };
    assert!(
        ax < rank,
        "Softmax axis {axis} out of range for rank {rank}"
    );

    let last = rank - 1;
    if ax == last {
        // Canonical already. Normalize a negative axis to its positive form so
        // backends do not each have to.
        return g.add_node(Op::Softmax { axis: last as i32 }, vec![x], out_shape);
    }

    let perm = swap_with_last_perm(rank, ax);
    let swapped_shape = shape::transpose_shape(g.shape(x), &perm).expect("softmax transpose");
    let swapped = g.add_node(
        Op::Transpose { perm: perm.clone() },
        vec![x],
        swapped_shape.clone(),
    );
    let reduced = g.add_node(
        Op::Softmax { axis: last as i32 },
        vec![swapped],
        swapped_shape,
    );
    g.add_node(Op::Transpose { perm }, vec![reduced], out_shape)
}

pub struct LowerSoftmaxAxis;

impl MatchRewrite for LowerSoftmaxAxis {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::Softmax]
    }

    fn name(&self) -> &str {
        "lower_softmax_axis"
    }

    fn matches(&self, _graph: &Graph, node: &Node) -> bool {
        match &node.op {
            Op::Softmax { axis } => {
                let rank = node.shape.rank();
                rank > 0 && *axis != (rank - 1) as i32
            }
            _ => false,
        }
    }

    fn rewrite(&self, node: &Node, ctx: &mut RewriteCtx) -> Option<NodeId> {
        let Op::Softmax { axis } = &node.op else {
            return None;
        };
        let x = ctx.input(0);
        Some(lower_softmax(ctx.out, x, *axis, node.shape.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pass::Pass;

    fn graph_with_softmax(dims: &[usize], axis: i32) -> Graph {
        let mut g = Graph::new("sm");
        let x = g.input("x", Shape::new(dims, DType::F32));
        let s = Shape::new(dims, DType::F32);
        let y = g.add_node(Op::Softmax { axis }, vec![x], s);
        g.set_outputs(vec![y]);
        g
    }

    #[test]
    fn a_non_innermost_axis_is_wrapped_in_transposes() {
        let after = LowerSoftmaxAxis.run(graph_with_softmax(&[2, 4, 8, 6], 1));
        let transposes = after
            .nodes()
            .iter()
            .filter(|n| matches!(n.op, Op::Transpose { .. }))
            .count();
        assert_eq!(transposes, 2, "expected a transpose on each side");
        for n in after.nodes() {
            if let Op::Softmax { axis } = &n.op {
                assert_eq!(*axis, 3, "the softmax must end up on the innermost axis");
            }
        }
        let neg = LowerSoftmaxAxis.run(graph_with_softmax(&[2, 4, 8, 6], -1));
        assert_eq!(
            neg.nodes()
                .iter()
                .filter(|n| matches!(n.op, Op::Transpose { .. }))
                .count(),
            0
        );
        let out = after.outputs[0];
        let shape = &after.node(out).shape;
        assert_eq!(
            (0..4)
                .map(|i| shape.dim(i).unwrap_static())
                .collect::<Vec<_>>(),
            vec![2, 4, 8, 6]
        );
    }
}
