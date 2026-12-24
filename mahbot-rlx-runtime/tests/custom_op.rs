// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "cpu")]

use std::sync::{Arc, Mutex, OnceLock};

use mahbot_rlx_cpu::op_registry::{CpuKernel, CpuTensorMut, CpuTensorRef, register_cpu_kernel};
use mahbot_rlx_ir::infer::GraphExt as _;
use mahbot_rlx_ir::op::BinaryOp;
use mahbot_rlx_ir::{
    DType, Graph, LowerContext, Node, NodeId, Op, OpExtension, Shape, register_op,
};
use mahbot_rlx_runtime::{Device, Session};

fn f32s_to_bytes(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

struct SquareIr;

impl OpExtension for SquareIr {
    fn name(&self) -> &str {
        "mahbot_test.square"
    }
    fn num_inputs(&self) -> usize {
        1
    }
    fn infer_shape(&self, inputs: &[&Shape], _: &[u8]) -> Shape {
        inputs[0].clone()
    }
}

struct SquareCpu;

impl CpuKernel for SquareCpu {
    fn name(&self) -> &str {
        "mahbot_test.square"
    }
    fn execute(
        &self,
        inputs: &[CpuTensorRef<'_>],
        output: CpuTensorMut<'_>,
        _attrs: &[u8],
    ) -> Result<(), String> {
        let x = inputs[0].expect_f32("square input")?;
        let out = output.expect_f32_mut("square output")?;
        if x.len() != out.len() {
            return Err(format!("len mismatch: {} != {}", x.len(), out.len()));
        }
        for (o, v) in out.iter_mut().zip(x.iter()) {
            *o = v * v;
        }
        Ok(())
    }
}

#[test]
fn custom_op_forward_executes_through_the_cpu_pipeline() {
    static ONCE: OnceLock<Mutex<bool>> = OnceLock::new();
    let mut done = ONCE.get_or_init(|| Mutex::new(false)).lock().unwrap();
    if !*done {
        register_op(Arc::new(SquareIr));
        register_cpu_kernel(Arc::new(SquareCpu));
        *done = true;
    }
    drop(done);

    let mut g = Graph::new("square_fwd");
    let x = g.input("x", Shape::new(&[6], DType::F32));
    let y = g.custom_op("mahbot_test.square", vec![], vec![x]);
    g.set_outputs(vec![y]);
    let mut compiled = Session::new(Device::Cpu).compile(g);
    let x_data: [f32; 6] = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0];
    let outs = compiled.run_typed(&[("x", &f32s_to_bytes(&x_data), DType::F32)]);
    assert_eq!(outs.len(), 1);
    let got = bytes_to_f32s(&outs[0].0);
    let want = [4.0_f32, 1.0, 0.0, 1.0, 4.0, 9.0];
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!((g - w).abs() < 1e-6, "y[{i}] = {g}, want {w}");
    }
}

struct MinMaxF32;

impl OpExtension for MinMaxF32 {
    fn name(&self) -> &str {
        "mahbot_test.minmax"
    }
    fn num_inputs(&self) -> usize {
        1
    }
    fn infer_shape(&self, inputs: &[&Shape], _: &[u8]) -> Shape {
        Shape::new(&[2], inputs[0].dtype())
    }
}

impl CpuKernel for MinMaxF32 {
    fn name(&self) -> &str {
        "mahbot_test.minmax"
    }
    fn execute(
        &self,
        inputs: &[CpuTensorRef<'_>],
        output: CpuTensorMut<'_>,
        _attrs: &[u8],
    ) -> Result<(), String> {
        let x = inputs[0].expect_f32("minmax input")?;
        let out = output.expect_f32_mut("minmax output")?;
        if x.is_empty() {
            return Err("minmax: empty input".into());
        }
        if out.len() != 2 {
            return Err(format!("minmax: output must have len 2, got {}", out.len()));
        }
        let (mut lo, mut hi) = (x[0], x[0]);
        for &v in &x[1..] {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        out[0] = lo;
        out[1] = hi;
        Ok(())
    }
}

#[test]
fn custom_op_packed_output_splits_by_narrow() {
    register_op(Arc::new(MinMaxF32));
    register_cpu_kernel(Arc::new(MinMaxF32));
    let mut g = Graph::new("minmax");
    let x = g.input("x", Shape::new(&[6], DType::F32));
    let mm = g.custom_op_packed(
        "mahbot_test.minmax",
        vec![],
        vec![x],
        Shape::new(&[2], DType::F32),
    );
    let lo = g.narrow_(mm, 0, 0, 1);
    let hi = g.narrow_(mm, 0, 1, 1);
    g.set_outputs(vec![lo, hi]);
    let mut compiled = Session::new(Device::Cpu).compile(g);
    let x_data: [f32; 6] = [3.0, -1.0, 7.0, 2.5, -4.0, 0.0];
    let outs = compiled.run_typed(&[("x", &f32s_to_bytes(&x_data), DType::F32)]);
    assert_eq!(outs.len(), 2, "expected [min, max] as separate outputs");
    assert_eq!(bytes_to_f32s(&outs[0].0), vec![-4.0]);
    assert_eq!(bytes_to_f32s(&outs[1].0), vec![7.0]);
}

#[test]
#[should_panic(expected = "deliberately unimplemented")]
fn custom_op_panics_with_the_kernel_message() {
    struct NoOp;
    impl OpExtension for NoOp {
        fn name(&self) -> &str {
            "mahbot_test.no_kernel"
        }
        fn num_inputs(&self) -> usize {
            1
        }
        fn infer_shape(&self, inputs: &[&Shape], _: &[u8]) -> Shape {
            inputs[0].clone()
        }
    }
    struct NoKernel;
    impl CpuKernel for NoKernel {
        fn name(&self) -> &str {
            "mahbot_test.no_kernel"
        }
        fn execute(
            &self,
            _inputs: &[CpuTensorRef<'_>],
            _output: CpuTensorMut<'_>,
            _attrs: &[u8],
        ) -> Result<(), String> {
            Err("no_kernel: deliberately unimplemented".into())
        }
    }
    register_op(Arc::new(NoOp));
    register_cpu_kernel(Arc::new(NoKernel));
    let mut g = Graph::new("no_kernel");
    let x = g.input("x", Shape::new(&[3], DType::F32));
    let y = g.custom_op("mahbot_test.no_kernel", vec![], vec![x]);
    g.set_outputs(vec![y]);
    let mut compiled = Session::new(Device::Cpu).compile(g);
    let _ = compiled.run_typed(&[("x", &f32s_to_bytes(&[1.0, 2.0, 3.0]), DType::F32)]);
}

struct Triple;

impl OpExtension for Triple {
    fn name(&self) -> &str {
        "test_triple_e2e"
    }
    fn num_inputs(&self) -> usize {
        1
    }
    fn infer_shape(&self, inputs: &[&Shape], _: &[u8]) -> Shape {
        inputs[0].clone()
    }
    fn lower(&self, _node: &Node, ctx: &mut LowerContext) -> Option<NodeId> {
        let x = ctx.inputs[0];
        let shape = ctx.out.node(x).shape.clone();
        let two_x = ctx
            .out
            .add_node(Op::Binary(BinaryOp::Add), vec![x, x], shape.clone());
        Some(
            ctx.out
                .add_node(Op::Binary(BinaryOp::Add), vec![two_x, x], shape),
        )
    }
}

#[test]
fn custom_op_with_lowering_runs_without_a_kernel() {
    register_op(Arc::new(Triple));
    let mut g = Graph::new("triple");
    let x = g.input("x", Shape::new(&[4], DType::F32));
    let y = g.custom_op("test_triple_e2e", vec![], vec![x]);
    g.set_outputs(vec![y]);
    let mut c = Session::new(Device::Cpu).compile(g);
    let x0 = vec![1.0f32, 2.0, 3.0, 4.0];
    let y = &c.run(&[("x", &x0)])[0];
    let expect: Vec<f32> = x0.iter().map(|v| 3.0 * v).collect();
    assert_eq!(y.len(), expect.len(), "y={y:?}");
    for (a, b) in y.iter().zip(expect.iter()) {
        assert!((a - b).abs() < 1e-5, "y={y:?} expect={expect:?}");
    }
}
