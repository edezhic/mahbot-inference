// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lower `Op::Reduce` on non-last axes (and multi-axis reduce) for backends
//! that only implement reduction along the trailing dimension (e.g. wgpu).

use crate::rewriter::{MatchRewrite, RewriteCtx};
use mahbot_rlx_ir::infer::GraphExt;
use mahbot_rlx_ir::op::ReduceOp;
use mahbot_rlx_ir::*;

fn normalize_axes(axes: &[usize], rank: usize) -> Vec<usize> {
    let mut out: Vec<usize> = axes
        .iter()
        .map(|&a| {
            if (a as i32) < 0 {
                (rank as i32 + a as i32) as usize
            } else {
                a
            }
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

fn needs_lower(axes: &[usize], rank: usize) -> bool {
    if axes.is_empty() || rank == 0 {
        return false;
    }
    let axes = normalize_axes(axes, rank);
    axes.len() > 1 || axes[0] != rank - 1
}

fn reduce_one_axis(
    g: &mut Graph,
    input: NodeId,
    op: ReduceOp,
    axis: usize,
    keep_dim: bool,
) -> NodeId {
    let in_shape = g.shape(input);
    let rank = in_shape.rank();
    let expected = shape::reduce_shape(in_shape, &[axis], keep_dim).expect("reduce shape");
    debug_assert!(axis < rank);
    if axis == rank - 1 {
        return g.reduce(input, op, vec![axis], keep_dim, expected);
    }
    let mut perm: Vec<usize> = (0..rank).filter(|i| *i != axis).collect();
    perm.push(axis);
    let t = g.transpose_(input, perm);
    let new_rank = g.shape(t).rank();
    let mid = g.reduce(
        t,
        op,
        vec![new_rank - 1],
        keep_dim,
        shape::reduce_shape(g.shape(t), &[new_rank - 1], keep_dim).expect("reduce shape"),
    );
    if g.shape(mid) == &expected {
        return mid;
    }
    let dims: Vec<i64> = expected
        .dims()
        .iter()
        .map(|d| d.unwrap_static() as i64)
        .collect();
    g.reshape_(mid, dims)
}

fn lower_reduce(
    g: &mut Graph,
    input: NodeId,
    op: ReduceOp,
    axes: &[usize],
    keep_dim: bool,
    out_shape: Shape,
) -> NodeId {
    let rank = g.shape(input).rank();
    let mut axes = normalize_axes(axes, rank);
    if axes.is_empty() {
        return input;
    }
    if !needs_lower(&axes, rank) {
        return g.reduce(input, op, axes, keep_dim, out_shape);
    }
    axes.sort_unstable_by(|a, b| b.cmp(a));
    let mut h = input;
    for (step, &ax) in axes.iter().enumerate() {
        let last = step + 1 == axes.len();
        let kd = last && keep_dim;
        h = reduce_one_axis(g, h, op, ax, kd);
    }
    if g.shape(h) != &out_shape {
        let dims: Vec<i64> = out_shape
            .dims()
            .iter()
            .map(|d| d.unwrap_static() as i64)
            .collect();
        h = g.reshape_(h, dims);
    }
    h
}

pub struct LowerNonLastAxisReduce;

impl MatchRewrite for LowerNonLastAxisReduce {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::Reduce]
    }

    fn name(&self) -> &str {
        "lower_non_last_axis_reduce"
    }

    fn matches(&self, graph: &Graph, node: &Node) -> bool {
        let Op::Reduce { axes, .. } = &node.op else {
            return false;
        };
        let rank = node
            .inputs
            .first()
            .map(|&i| graph.shape(i).rank())
            .unwrap_or(0);
        needs_lower(axes, rank)
    }

    fn rewrite(&self, node: &Node, ctx: &mut RewriteCtx) -> Option<NodeId> {
        let Op::Reduce { op, axes, keep_dim } = &node.op else {
            return None;
        };
        let input = ctx.input(0);
        Some(lower_reduce(
            ctx.out,
            input,
            *op,
            axes,
            *keep_dim,
            node.shape.clone(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::{DType, Shape};

    fn reduce_graph(axes: Vec<usize>, rank: usize) -> Graph {
        let mut g = Graph::new("reduce");
        let x = g.input("x", Shape::new(&vec![2; rank], DType::F32));
        let out = g.add_node(
            Op::Reduce {
                op: ReduceOp::Sum,
                axes,
                keep_dim: false,
            },
            vec![x],
            Shape::new(&[1], DType::F32),
        );
        g.set_outputs(vec![out]);
        g
    }

    #[test]
    fn matches_only_reductions_off_the_last_axis() {
        let pass = LowerNonLastAxisReduce;
        for (axes, rank, expected) in [
            (vec![0], 2, true),
            (vec![0, 1], 2, true),
            (vec![1], 2, false),
            (vec![], 2, false),
            (vec![0], 0, false),
        ] {
            let g = reduce_graph(axes.clone(), rank);
            let node = g
                .nodes()
                .iter()
                .find(|n| matches!(n.op, Op::Reduce { .. }))
                .unwrap();
            assert_eq!(
                pass.matches(&g, node),
                expected,
                "axes={axes:?} rank={rank}"
            );
        }
    }
}
