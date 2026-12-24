// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::rewriter::{MatchRewrite, RewriteCtx};
use mahbot_rlx_ir::infer::GraphExt;
use mahbot_rlx_ir::op::BinaryOp;
use mahbot_rlx_ir::*;

pub fn lower_clamp(g: &mut Graph, x: NodeId, min: f32, max: f32) -> NodeId {
    let dtype = g.shape(x).dtype();
    let shape = g.shape(x).clone();
    let lo = g.full(&[1], min, dtype);
    let hi = g.full(&[1], max, dtype);
    let m = g.add_node(Op::Binary(BinaryOp::Max), vec![x, lo], shape.clone());
    g.add_node(Op::Binary(BinaryOp::Min), vec![m, hi], shape)
}

pub struct LowerStructural;

impl MatchRewrite for LowerStructural {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::Clamp]
    }

    fn name(&self) -> &str {
        "lower_structural"
    }

    fn rewrite(&self, node: &Node, ctx: &mut RewriteCtx) -> Option<NodeId> {
        let x = ctx.input(0);
        match &node.op {
            Op::Clamp { min, max } => Some(lower_clamp(ctx.out, x, *min, *max)),
            _ => None,
        }
    }
}
