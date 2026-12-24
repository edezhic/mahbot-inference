// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Normalize [`Op::ScatterAdd`] to the one form backends implement.

use crate::rewriter::{MatchRewrite, RewriteCtx};
use mahbot_rlx_ir::infer::GraphExt;
use mahbot_rlx_ir::*;

fn move_to_front_perm(rank: usize, axis: usize) -> (Vec<usize>, Vec<usize>) {
    let mut fwd = Vec::with_capacity(rank);
    fwd.push(axis);
    fwd.extend((0..rank).filter(|&i| i != axis));
    let mut inv = vec![0usize; rank];
    for (i, &src) in fwd.iter().enumerate() {
        inv[src] = i;
    }
    (fwd, inv)
}

pub fn lower_scatter_add(
    g: &mut Graph,
    updates: NodeId,
    indices: NodeId,
    axis: usize,
    out_shape: Shape,
) -> NodeId {
    let idx = if g.shape(indices).dtype() == DType::I64 {
        g.cast(indices, DType::F32)
    } else {
        indices
    };

    if axis == 0 {
        return g.add_node(Op::ScatterAdd { axis: 0 }, vec![updates, idx], out_shape);
    }

    let rank = out_shape.rank();
    assert!(
        axis < rank,
        "ScatterAdd axis {axis} out of range for rank {rank}"
    );
    let (fwd, inv) = move_to_front_perm(rank, axis);

    let upd_t = {
        let s = shape::transpose_shape(g.shape(updates), &fwd).expect("updates transpose");
        g.add_node(Op::Transpose { perm: fwd.clone() }, vec![updates], s)
    };
    let out_t_shape = shape::transpose_shape(&out_shape, &fwd).expect("output transpose");
    let scattered = g.add_node(Op::ScatterAdd { axis: 0 }, vec![upd_t, idx], out_t_shape);
    g.add_node(Op::Transpose { perm: inv }, vec![scattered], out_shape)
}

pub struct LowerScatterAddAxis;

impl MatchRewrite for LowerScatterAddAxis {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::ScatterAdd]
    }

    fn name(&self) -> &str {
        "lower_scatter_add_axis"
    }

    fn matches(&self, graph: &Graph, node: &Node) -> bool {
        match &node.op {
            Op::ScatterAdd { axis } => {
                *axis != 0 || graph.node(node.inputs[1]).shape.dtype() == DType::I64
            }
            _ => false,
        }
    }

    fn rewrite(&self, node: &Node, ctx: &mut RewriteCtx) -> Option<NodeId> {
        let Op::ScatterAdd { axis } = &node.op else {
            return None;
        };
        let (updates, indices) = (ctx.input(0), ctx.input(1));
        Some(lower_scatter_add(
            ctx.out,
            updates,
            indices,
            *axis,
            node.shape.clone(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pass::Pass;

    #[test]
    fn non_zero_axis_is_rewritten_to_axis_zero() {
        let mut g = Graph::new("ax1");
        let upd = g.input("u", Shape::new(&[3, 4], DType::F32));
        let idx = g.input("i", Shape::new(&[4], DType::F32));
        let out = g.add_node(
            Op::ScatterAdd { axis: 1 },
            vec![upd, idx],
            Shape::new(&[3, 8], DType::F32),
        );
        g.set_outputs(vec![out]);
        let after = LowerScatterAddAxis.run(g);

        assert!(
            after
                .nodes()
                .iter()
                .all(|n| !matches!(n.op, Op::ScatterAdd { axis } if axis != 0)),
            "no non-zero axis may survive the pass"
        );
        assert_eq!(
            after
                .nodes()
                .iter()
                .filter(|n| matches!(n.op, Op::Transpose { .. }))
                .count(),
            2
        );
        let out_id = *after.outputs.first().unwrap();
        assert_eq!(after.node(out_id).shape.dims().len(), 2);
    }

    #[test]
    fn i64_indices_are_cast() {
        let mut g = Graph::new("i64");
        let upd = g.input("u", Shape::new(&[4, 3], DType::F32));
        let idx = g.input("i", Shape::new(&[4], DType::I64));
        let out = g.add_node(
            Op::ScatterAdd { axis: 0 },
            vec![upd, idx],
            Shape::new(&[8, 3], DType::F32),
        );
        g.set_outputs(vec![out]);
        let after = LowerScatterAddAxis.run(g);

        let sc = after
            .nodes()
            .iter()
            .find(|n| matches!(n.op, Op::ScatterAdd { .. }))
            .expect("scatter survives");
        assert_eq!(
            after.node(sc.inputs[1]).shape.dtype(),
            DType::F32,
            "the index operand reaching a backend must be f32"
        );
    }
}
