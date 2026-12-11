// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lower `Op::Fma` for backends without a native fused multiply-add.

use crate::rewriter::{MatchRewrite, RewriteCtx};
use mahbot_rlx_ir::op::{BinaryOp, CmpOp};
use mahbot_rlx_ir::*;

pub struct LowerFma;

impl MatchRewrite for LowerFma {
    fn name(&self) -> &str {
        "lower_fma"
    }

    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::Fma]
    }

    fn rewrite(&self, node: &Node, ctx: &mut RewriteCtx) -> Option<NodeId> {
        let (a, b, c) = (ctx.input(0), ctx.input(1), ctx.input(2));
        if node.shape.dtype() == DType::F32 && node.shape.dims().iter().all(|d| d.is_static()) {
            return Some(exact_fma_f32(ctx, &node.shape, a, b, c));
        }
        let prod = ctx.emit(Op::Binary(BinaryOp::Mul), vec![a, b], node.shape.clone());
        Some(ctx.emit(Op::Binary(BinaryOp::Add), vec![prod, c], node.shape.clone()))
    }
}

fn exact_fma_f32(ctx: &mut RewriteCtx, shape: &Shape, a: NodeId, b: NodeId, c: NodeId) -> NodeId {
    let dims: Vec<i64> = shape
        .dims()
        .iter()
        .map(|d| d.unwrap_static() as i64)
        .collect();
    let rank = dims.len();
    let bool_shape = Shape::from_dims(shape.dims(), DType::Bool);
    let full = |ctx: &mut RewriteCtx, x: NodeId| -> NodeId {
        if ctx.out.node(x).shape.dims() == shape.dims() {
            x
        } else {
            ctx.emit(
                Op::Expand {
                    target_shape: dims.clone(),
                },
                vec![x],
                shape.clone(),
            )
        }
    };
    let konst = |ctx: &mut RewriteCtx, v: f32| -> NodeId {
        let k = ctx.emit(
            Op::Constant {
                data: v.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&vec![1; rank.max(1)], DType::F32),
        );
        if rank == 0 {
            let s = Shape::new(&[], DType::F32);
            return ctx.emit(Op::Reshape { new_shape: vec![] }, vec![k], s);
        }
        ctx.emit(
            Op::Expand {
                target_shape: dims.clone(),
            },
            vec![k],
            shape.clone(),
        )
    };
    let bin = |ctx: &mut RewriteCtx, op: BinaryOp, x: NodeId, y: NodeId| -> NodeId {
        ctx.emit(Op::Binary(op), vec![x, y], shape.clone())
    };
    let cmp = |ctx: &mut RewriteCtx, op: CmpOp, x: NodeId, y: NodeId| -> NodeId {
        ctx.emit(Op::Compare(op), vec![x, y], bool_shape.clone())
    };
    let sel = |ctx: &mut RewriteCtx, m: NodeId, t: NodeId, f: NodeId| -> NodeId {
        ctx.emit(Op::Where, vec![m, t, f], shape.clone())
    };
    let two_sum = |ctx: &mut RewriteCtx, x: NodeId, y: NodeId| -> (NodeId, NodeId) {
        let s = bin(ctx, BinaryOp::Add, x, y);
        let bb = bin(ctx, BinaryOp::Sub, s, x);
        let sb = bin(ctx, BinaryOp::Sub, s, bb);
        let ea = bin(ctx, BinaryOp::Sub, x, sb);
        let eb = bin(ctx, BinaryOp::Sub, y, bb);
        (s, bin(ctx, BinaryOp::Add, ea, eb))
    };
    let (a, b, c) = (full(ctx, a), full(ctx, b), full(ctx, c));
    let k4097 = konst(ctx, 4097.0);
    let zero = konst(ctx, 0.0);
    let split = |ctx: &mut RewriteCtx, x: NodeId| -> (NodeId, NodeId) {
        let t = bin(ctx, BinaryOp::Mul, k4097, x);
        let d = bin(ctx, BinaryOp::Sub, t, x);
        let hi = bin(ctx, BinaryOp::Sub, t, d);
        (hi, bin(ctx, BinaryOp::Sub, x, hi))
    };
    let p = bin(ctx, BinaryOp::Mul, a, b);
    let (ah, al) = split(ctx, a);
    let (bh, bl) = split(ctx, b);
    let hh = bin(ctx, BinaryOp::Mul, ah, bh);
    let e = bin(ctx, BinaryOp::Sub, hh, p);
    let hl = bin(ctx, BinaryOp::Mul, ah, bl);
    let e = bin(ctx, BinaryOp::Add, e, hl);
    let lh = bin(ctx, BinaryOp::Mul, al, bh);
    let e = bin(ctx, BinaryOp::Add, e, lh);
    let ll = bin(ctx, BinaryOp::Mul, al, bl);
    let e = bin(ctx, BinaryOp::Add, e, ll);
    let (th, tl) = two_sum(ctx, c, p);
    let (v, w) = two_sum(ctx, tl, e);
    let (r, q) = two_sum(ctx, th, v);
    let q2 = bin(ctx, BinaryOp::Add, q, q);
    let up = bin(ctx, BinaryOp::Add, r, q2);
    let step = bin(ctx, BinaryOp::Sub, up, r);
    let one = konst(ctx, 1.0);
    let neg_one = konst(ctx, -1.0);
    let q_pos = cmp(ctx, CmpOp::Gt, q, zero);
    let sgn = sel(ctx, q_pos, one, neg_one);
    let wq = bin(ctx, BinaryOp::Mul, w, sgn);
    let same = cmp(ctx, CmpOp::Gt, wq, zero);
    let rep = cmp(ctx, CmpOp::Eq, step, q2);
    let qnz = cmp(ctx, CmpOp::Ne, q, zero);
    let r_same = sel(ctx, same, up, r);
    let r_rep = sel(ctx, rep, r_same, r);
    let r = sel(ctx, qnz, r_rep, r);
    let pc = bin(ctx, BinaryOp::Add, p, c);
    let r_zero = cmp(ctx, CmpOp::Eq, r, zero);
    let r = sel(ctx, r_zero, pc, r);
    let pp = bin(ctx, BinaryOp::Sub, p, p);
    let finite = cmp(ctx, CmpOp::Eq, pp, zero);
    sel(ctx, finite, r, pc)
}
