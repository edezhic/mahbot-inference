// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::rewriter::{MatchRewrite, RewriteCtx};
use mahbot_rlx_ir::infer::GraphExt;
use mahbot_rlx_ir::op::{BinaryOp, CmpOp, ReduceOp};
use mahbot_rlx_ir::*;

fn next_up(x: f32) -> f32 {
    if x.is_nan() || x == f32::INFINITY {
        return x;
    }
    let bits = x.to_bits();
    let next = if x >= 0.0 { bits + 1 } else { bits - 1 };
    f32::from_bits(next)
}

pub fn lower_histogram(g: &mut Graph, x: NodeId, bins: usize, min: f32, max: f32) -> NodeId {
    let dtype = g.shape(x).dtype();
    let rank = g.shape(x).rank();
    let all_axes: Vec<usize> = (0..rank).collect();
    let count_shape = Shape::new(&[1], DType::F32);
    let keepdim_shape = Shape::new(&vec![1usize; rank], DType::F32);
    let x_f32 = g.shape(x).clone().with_dtype(DType::F32);
    let x_bool = g.shape(x).clone().with_dtype(DType::Bool);
    let width = (max - min) / bins as f32;

    let mut counts: Vec<NodeId> = Vec::with_capacity(bins);
    for b in 0..bins {
        let lo = min + b as f32 * width;
        let hi = if b + 1 == bins {
            next_up(max) // include x == max, exclude anything above
        } else {
            min + (b + 1) as f32 * width
        };
        let lo_c = g.full(&[1], lo, dtype);
        let hi_c = g.full(&[1], hi, dtype);
        let ge = g.add_node(Op::Compare(CmpOp::Ge), vec![x, lo_c], x_bool.clone());
        let lt = g.add_node(Op::Compare(CmpOp::Lt), vec![x, hi_c], x_bool.clone());
        let ge_f = g.add_node(Op::Cast { to: DType::F32 }, vec![ge], x_f32.clone());
        let lt_f = g.add_node(Op::Cast { to: DType::F32 }, vec![lt], x_f32.clone());
        let inb = g.add_node(Op::Binary(BinaryOp::Mul), vec![ge_f, lt_f], x_f32.clone());
        let cnt = g.reduce(
            inb,
            ReduceOp::Sum,
            all_axes.clone(),
            true,
            keepdim_shape.clone(),
        );
        let cnt = g.reshape(cnt, vec![1], count_shape.clone());
        counts.push(cnt);
    }
    g.concat_(counts, 0)
}

pub struct LowerHistogram;

impl MatchRewrite for LowerHistogram {
    fn name(&self) -> &str {
        "lower_histogram"
    }

    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::Histogram]
    }

    fn rewrite(&self, node: &Node, ctx: &mut RewriteCtx) -> Option<NodeId> {
        let Op::Histogram { bins, min, max } = &node.op else {
            return None;
        };
        let x = ctx.input(0);
        Some(lower_histogram(ctx.out, x, *bins, *min, *max))
    }
}
