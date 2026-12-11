// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A producer that is also a graph output must not be absorbed: "one consumer"
//! says nothing about outputs, so the check is `has_single_use`.

use mahbot_rlx_fusion::fusion::{
    FuseConvAffineAct, FuseConvBiasAct, FuseMatMulBiasAct, FuseMatMulResidual,
};
use mahbot_rlx_fusion::pass::Pass;
use mahbot_rlx_ir::op::{Activation, BinaryOp};
use mahbot_rlx_ir::{DType, Graph, NodeId, Op, OpKind, Shape};

const F: DType = DType::F32;

fn kinds(g: &Graph) -> Vec<OpKind> {
    g.nodes().iter().map(|n| n.op.kind()).collect()
}

fn mm_bias_act(export: fn(&[NodeId; 2]) -> Option<NodeId>) -> Graph {
    let mut g = Graph::new("mm_bias_act");
    let x = g.input("x", Shape::new(&[2, 3], F));
    let w = g.param("w", Shape::new(&[3, 4], F));
    let b = g.param("b", Shape::new(&[4], F));
    let s = Shape::new(&[2, 4], F);
    let m = g.matmul(x, w, s.clone());
    let a = g.binary(BinaryOp::Add, m, b, s.clone());
    let r = g.add_node(Op::Activation(Activation::Relu), vec![a], s);
    let mut outs = vec![r];
    outs.extend(export(&[m, a]));
    g.set_outputs(outs);
    g
}

fn mm_residual(export_mm: bool) -> Graph {
    let mut g = Graph::new("mm_residual");
    let x = g.input("x", Shape::new(&[2, 3], F));
    let h = g.input("h", Shape::new(&[2, 4], F));
    let w = g.param("w", Shape::new(&[3, 4], F));
    let s = Shape::new(&[2, 4], F);
    let m = g.matmul(x, w, s.clone());
    let y = g.binary(BinaryOp::Add, m, h, s);
    g.set_outputs(if export_mm { vec![y, m] } else { vec![y] });
    g
}

fn conv(g: &mut Graph) -> (NodeId, Shape) {
    let x = g.input("x", Shape::new(&[1, 2, 6, 6], F));
    let w = g.param("w", Shape::new(&[4, 2, 3, 3], F));
    let s = Shape::new(&[1, 4, 6, 6], F);
    let c = g.add_node(
        Op::Conv {
            kernel_size: vec![3, 3],
            stride: vec![1, 1],
            padding: vec![1, 1],
            dilation: vec![1, 1],
            groups: 1,
        },
        vec![x, w],
        s.clone(),
    );
    (c, s)
}

fn per_channel(g: &mut Graph, name: &str, s: &Shape) -> NodeId {
    let p = g.param(name, Shape::new(&[4], F));
    let r = g.add_node(
        Op::Reshape {
            new_shape: vec![1, 4, 1, 1],
        },
        vec![p],
        Shape::new(&[1, 4, 1, 1], F),
    );
    g.add_node(
        Op::Expand {
            target_shape: s.dims().iter().map(|d| d.unwrap_static() as i64).collect(),
        },
        vec![r],
        s.clone(),
    )
}

fn conv_bias_act(export_conv: bool) -> Graph {
    let mut g = Graph::new("conv_bias_act");
    let (c, s) = conv(&mut g);
    let b = per_channel(&mut g, "b", &s);
    let a = g.binary(BinaryOp::Add, c, b, s.clone());
    let r = g.add_node(Op::Activation(Activation::Relu), vec![a], s);
    g.set_outputs(if export_conv { vec![r, c] } else { vec![r] });
    g
}

fn conv_affine_act(export: fn(&[NodeId; 2]) -> Option<NodeId>) -> Graph {
    let mut g = Graph::new("conv_affine_act");
    let (c, s) = conv(&mut g);
    let sc = per_channel(&mut g, "scale", &s);
    let sh = per_channel(&mut g, "shift", &s);
    let m = g.binary(BinaryOp::Mul, c, sc, s.clone());
    let a = g.binary(BinaryOp::Add, m, sh, s.clone());
    let r = g.add_node(Op::Activation(Activation::Relu), vec![a], s);
    let mut outs = vec![r];
    outs.extend(export(&[c, m]));
    g.set_outputs(outs);
    g
}

fn output_kind(g: &Graph, idx: usize) -> OpKind {
    g.node(g.outputs[idx]).op.kind()
}

/// `control` fuses, `exported` exposes the interior value and must keep its op.
fn check(
    label: &str,
    control: Graph,
    exported: Graph,
    pass: &dyn Pass,
    idx: usize,
    kept: OpKind,
    fused: OpKind,
) {
    assert!(
        kinds(&pass.run(control)).contains(&fused),
        "{label}: control should fuse"
    );
    let g = pass.run(exported);
    assert_eq!(output_kind(&g, idx), kept, "{label}: interior was absorbed");
}

#[test]
fn an_exported_interior_value_keeps_its_op() {
    check(
        "matmul+bias+act",
        mm_bias_act(|_| None),
        mm_bias_act(|ids| Some(ids[0])),
        &FuseMatMulBiasAct,
        1,
        OpKind::MatMul,
        OpKind::FusedMatMulBiasAct,
    );
    check(
        "matmul+residual",
        mm_residual(false),
        mm_residual(true),
        &FuseMatMulResidual,
        1,
        OpKind::MatMul,
        OpKind::FusedMatMulResidual,
    );
    check(
        "conv+bias+act",
        conv_bias_act(false),
        conv_bias_act(true),
        &FuseConvBiasAct,
        1,
        OpKind::Conv,
        OpKind::FusedConvBiasAct,
    );
    check(
        "conv+affine+act",
        conv_affine_act(|_| None),
        conv_affine_act(|ids| Some(ids[0])),
        &FuseConvAffineAct,
        1,
        OpKind::Conv,
        OpKind::FusedConvBiasAct,
    );
}
