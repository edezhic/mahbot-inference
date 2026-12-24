// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::rewriter::{MatchRewrite, RewriteCtx};
use mahbot_rlx_ir::infer::GraphExt;
use mahbot_rlx_ir::*;

pub fn lower_slice(
    g: &mut Graph,
    x: NodeId,
    axis: usize,
    start: usize,
    len: usize,
    step: i64,
) -> NodeId {
    if step == 1 {
        return g.narrow_(x, axis, start, len);
    }
    if step == -1 {
        let lo = start - (len - 1);
        let win = g.narrow_(x, axis, lo, len);
        let shape = g.shape(win).clone();
        return g.add_node(Op::Reverse { axes: vec![axis] }, vec![win], shape);
    }
    let idx: Vec<i64> = (0..len).map(|j| start as i64 + j as i64 * step).collect();
    let data: Vec<u8> = idx.iter().flat_map(|v| v.to_le_bytes()).collect();
    let idx_node = g.add_node(
        Op::Constant { data },
        vec![],
        Shape::new(&[len], DType::I64),
    );
    g.gather_(x, idx_node, axis)
}

pub struct LowerSlice;

impl MatchRewrite for LowerSlice {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::Slice]
    }

    fn name(&self) -> &str {
        "lower_slice"
    }

    fn rewrite(&self, node: &Node, ctx: &mut RewriteCtx) -> Option<NodeId> {
        let Op::Slice {
            axis,
            start,
            len,
            step,
        } = &node.op
        else {
            return None;
        };
        let x = ctx.input(0);
        Some(lower_slice(ctx.out, x, *axis, *start, *len, *step))
    }
}
