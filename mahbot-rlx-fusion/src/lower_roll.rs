// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::rewriter::{MatchRewrite, RewriteCtx};
use mahbot_rlx_ir::infer::GraphExt;
use mahbot_rlx_ir::*;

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

impl MatchRewrite for LowerRoll {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::Roll]
    }

    fn name(&self) -> &str {
        "lower_roll"
    }

    fn rewrite(&self, node: &Node, ctx: &mut RewriteCtx) -> Option<NodeId> {
        let Op::Roll { shifts, dims } = &node.op else {
            return None;
        };
        let x = ctx.input(0);
        Some(lower_roll(ctx.out, x, shifts, dims))
    }
}
