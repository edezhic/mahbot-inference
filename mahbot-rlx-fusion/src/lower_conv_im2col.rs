// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::rewriter::{MatchRewrite, RewriteCtx};
use mahbot_rlx_ir::infer::GraphExt;
use mahbot_rlx_ir::*;

fn dims(g: &Graph, x: NodeId) -> Vec<usize> {
    g.shape(x)
        .dims()
        .iter()
        .map(|d| d.unwrap_static())
        .collect()
}

fn i64s(v: &[usize]) -> Vec<i64> {
    v.iter().map(|&d| d as i64).collect()
}

struct Im2colGeometry {
    n: usize,
    ho: usize,
    wo: usize,
    o: usize,
    c: usize,
    cg: usize,
    groups: usize,
    k: usize,
    rows: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    dh: usize,
    dw: usize,
    col_shape: Shape,
}

fn conv_im2col_geometry(
    g: &Graph,
    x: NodeId,
    w: NodeId,
    kernel_size: &[usize],
    stride: &[usize],
    padding: &[usize],
    dilation: &[usize],
    groups: usize,
) -> Option<Im2colGeometry> {
    if kernel_size.len() != 2 || g.shape(x).rank() != 4 || g.shape(w).rank() != 4 {
        return None;
    }
    if g.shape(x)
        .dims()
        .iter()
        .any(|d| !matches!(d, shape::Dim::Static(_)))
    {
        return None;
    }
    let xd = dims(g, x);
    let wd = dims(g, w);
    let (n, c, h, wi) = (xd[0], xd[1], xd[2], xd[3]);
    let (o, cg, kh, kw) = (wd[0], wd[1], wd[2], wd[3]);
    let groups = groups.max(1);
    if cg * groups != c || o % groups != 0 {
        return None;
    }
    let at = |v: &[usize], i: usize, d: usize| v.get(i).copied().unwrap_or(d);
    let (sh, sw) = (at(stride, 0, 1), at(stride, 1, 1));
    let (ph, pw) = (at(padding, 0, 0), at(padding, 1, 0));
    let (dh, dw) = (at(dilation, 0, 1), at(dilation, 1, 1));
    let ho = shape::conv2d_spatial_output(h, kh, sh, ph, dh);
    let wo = shape::conv2d_spatial_output(wi, kw, sw, pw, dw);
    let col_shape =
        shape::im2col_output_shape(g.shape(x), [kh, kw], [sh, sw], [ph, pw], [dh, dw]).ok()?;
    Some(Im2colGeometry {
        n,
        ho,
        wo,
        o,
        c,
        cg,
        groups,
        k: kh * kw,
        rows: n * ho * wo,
        kh,
        kw,
        sh,
        sw,
        ph,
        pw,
        dh,
        dw,
        col_shape,
    })
}

fn lower_conv_im2col_geo(g: &mut Graph, x: NodeId, w: NodeId, geo: Im2colGeometry) -> NodeId {
    let Im2colGeometry {
        n,
        ho,
        wo,
        o,
        c,
        cg,
        groups,
        k,
        rows,
        kh,
        kw,
        sh,
        sw,
        ph,
        pw,
        dh,
        dw,
        col_shape,
    } = geo;
    let col = g.add_node(
        Op::Im2Col {
            kernel_size: vec![kh, kw],
            stride: vec![sh, sw],
            padding: vec![ph, pw],
            dilation: vec![dh, dw],
        },
        vec![x],
        col_shape,
    );

    let y = if groups == 1 {
        let wm = g.reshape_(w, i64s(&[o, c * k]));
        let wt = g.transpose_(wm, vec![1, 0]);
        g.mm(col, wt)
    } else if cg == 1 {
        let m = o / c;
        let c4 = g.reshape_(col, i64s(&[rows, c, 1, k]));
        let w4 = g.reshape_(w, i64s(&[1, c, m, k]));
        let prod = g.mul(c4, w4);
        let summed = g.sum(prod, vec![3], false);
        g.reshape_(summed, i64s(&[rows, o]))
    } else {
        let og = o / groups;
        let c3 = g.reshape_(col, i64s(&[rows, groups, cg * k]));
        let cb = g.transpose_(c3, vec![1, 0, 2]); // [g, rows, Cg·K]
        let w3 = g.reshape_(w, i64s(&[groups, og, cg * k]));
        let wb = g.transpose_(w3, vec![0, 2, 1]); // [g, Cg·K, Og]
        let yb = g.mm(cb, wb); // [g, rows, Og]
        let yt = g.transpose_(yb, vec![1, 0, 2]);
        g.reshape_(yt, i64s(&[rows, o]))
    };
    let y4 = g.reshape_(y, i64s(&[n, ho, wo, o]));
    g.transpose_(y4, vec![0, 3, 1, 2])
}

pub fn lower_conv_im2col(
    g: &mut Graph,
    x: NodeId,
    w: NodeId,
    kernel_size: &[usize],
    stride: &[usize],
    padding: &[usize],
    dilation: &[usize],
    groups: usize,
) -> Option<NodeId> {
    let geo = conv_im2col_geometry(g, x, w, kernel_size, stride, padding, dilation, groups)?;
    Some(lower_conv_im2col_geo(g, x, w, geo))
}

pub struct LowerConvIm2col;

impl MatchRewrite for LowerConvIm2col {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::Conv]
    }

    fn name(&self) -> &str {
        "lower_conv_im2col"
    }

    fn matches(&self, graph: &Graph, node: &Node) -> bool {
        let Op::Conv {
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
        } = &node.op
        else {
            return false;
        };
        node.inputs.len() == 2
            && conv_im2col_geometry(
                graph,
                node.inputs[0],
                node.inputs[1],
                kernel_size,
                stride,
                padding,
                dilation,
                *groups,
            )
            .is_some()
    }

    fn rewrite(&self, node: &Node, ctx: &mut RewriteCtx) -> Option<NodeId> {
        let Op::Conv {
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
        } = &node.op
        else {
            return None;
        };
        let (x, w) = (ctx.input(0), ctx.input(1));
        let geo = conv_im2col_geometry(
            ctx.out,
            x,
            w,
            kernel_size,
            stride,
            padding,
            dilation,
            *groups,
        )?;
        Some(lower_conv_im2col_geo(ctx.out, x, w, geo))
    }
}
