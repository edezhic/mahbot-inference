// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! CPU-vs-wgpu parity for numeric `Op::Cast` on the f32-uniform arena.

mod common;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

fn decode_to_f32(bytes: &[u8], dt: DType, n: usize) -> Vec<f32> {
    match dt {
        DType::F32 => bytes[..n * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        DType::I32 => bytes[..n * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c) as f32)
            .collect(),
        DType::U8 | DType::Bool => bytes[..n].iter().map(|&b| b as f32).collect(),
        other => panic!("decode_to_f32: unhandled dtype {other:?}"),
    }
}

fn cpu_cast(input_bytes: Vec<u8>, src_dt: DType, dst_dt: DType, n: usize) -> Vec<f32> {
    use mahbot_rlx_runtime::{Device, Session};
    let mut g = Graph::new("cast_ref");
    let x = g.input("x", Shape::new(&[n], src_dt));
    let y = g.add_node(Op::Cast { to: dst_dt }, vec![x], Shape::new(&[n], dst_dt));
    g.set_outputs(vec![y]);
    let mut c = Session::new(Device::Cpu).compile(g);
    let outs = c.run_typed(&[("x", &input_bytes, src_dt)]);
    decode_to_f32(&outs[0].0, outs[0].1, n)
}

fn wgpu_cast(input_f32: &[f32], src_dt: DType, dst_dt: DType) -> Vec<f32> {
    let n = input_f32.len();
    let mut g = Graph::new("cast_wgpu");
    let x = g.input("x", Shape::new(&[n], src_dt));
    let y = g.add_node(Op::Cast { to: dst_dt }, vec![x], Shape::new(&[n], dst_dt));
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    exe.run(&[("x", input_f32)]).into_iter().next().unwrap()
}

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i32_bytes(xs: &[i32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "len mismatch cpu={a:?} gpu={b:?}");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn cast_f32_to_i32_truncates_toward_zero() {
    if common::no_device() {
        return;
    }
    let xs = [3.7f32, -3.7, 2.0, -2.9, 0.4, -0.4, 100.99, -100.99];
    let cpu = cpu_cast(f32_bytes(&xs), DType::F32, DType::I32, xs.len());
    let gpu = wgpu_cast(&xs, DType::F32, DType::I32);
    assert_eq!(cpu, vec![3.0, -3.0, 2.0, -2.0, 0.0, 0.0, 100.0, -100.0]);
    assert_eq!(gpu, cpu, "f32→i32 wgpu {gpu:?} vs cpu {cpu:?}");
}

#[test]
fn cast_f32_to_u8_saturates() {
    if common::no_device() {
        return;
    }
    let xs = [300.7f32, -5.0, 255.9, 128.5, 0.0, 1.9, 400.0, -0.9];
    let cpu = cpu_cast(f32_bytes(&xs), DType::F32, DType::U8, xs.len());
    let gpu = wgpu_cast(&xs, DType::F32, DType::U8);
    assert_eq!(cpu, vec![255.0, 0.0, 255.0, 128.0, 0.0, 1.0, 255.0, 0.0]);
    assert_eq!(gpu, cpu, "f32→u8 wgpu {gpu:?} vs cpu {cpu:?}");
}

#[test]
fn cast_f32_to_bool_is_nonzero() {
    if common::no_device() {
        return;
    }
    let xs = [0.0f32, 3.5, -2.0, 0.0, 1.0, -0.0, 1e-9];
    let cpu = cpu_cast(f32_bytes(&xs), DType::F32, DType::Bool, xs.len());
    let gpu = wgpu_cast(&xs, DType::F32, DType::Bool);
    assert_eq!(cpu, vec![0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
    assert_eq!(gpu, cpu, "f32→bool wgpu {gpu:?} vs cpu {cpu:?}");
}

#[test]
fn cast_i32_to_f32_is_value_preserving() {
    if common::no_device() {
        return;
    }
    let ints = [1i32, -7, 42, 0, 1000, -32768];
    let cpu = cpu_cast(i32_bytes(&ints), DType::I32, DType::F32, ints.len());
    let as_f32: Vec<f32> = ints.iter().map(|&v| v as f32).collect();
    let gpu = wgpu_cast(&as_f32, DType::I32, DType::F32);
    assert_eq!(cpu, as_f32);
    assert_eq!(gpu, cpu, "i32→f32 wgpu {gpu:?} vs cpu {cpu:?}");
}

#[test]
fn cast_fused_after_mul_matches_cpu() {
    if common::no_device() {
        return;
    }
    use mahbot_rlx_ir::op::BinaryOp;
    let xs = [1.0f32, 2.0, 3.0, -1.5, 0.3, 4.9];
    let build = |g: &mut Graph| {
        let x = g.input("x", Shape::new(&[xs.len()], DType::F32));
        let two = g.add_node(
            Op::Constant {
                data: f32_bytes(&vec![2.5f32; xs.len()]),
            },
            vec![],
            Shape::new(&[xs.len()], DType::F32),
        );
        let prod = g.binary(BinaryOp::Mul, x, two, Shape::new(&[xs.len()], DType::F32));
        let c = g.add_node(
            Op::Cast { to: DType::I32 },
            vec![prod],
            Shape::new(&[xs.len()], DType::I32),
        );
        g.set_outputs(vec![c]);
    };
    let cpu = {
        use mahbot_rlx_runtime::{Device, Session};
        let mut g = Graph::new("fused_ref");
        build(&mut g);
        let mut c = Session::new(Device::Cpu).compile(g);
        let outs = c.run_typed(&[("x", &f32_bytes(&xs), DType::F32)]);
        decode_to_f32(&outs[0].0, outs[0].1, xs.len())
    };
    let gpu = {
        let mut g = Graph::new("fused_wgpu");
        build(&mut g);
        let mut exe = WgpuExecutable::compile(g);
        exe.run(&[("x", &xs)]).into_iter().next().unwrap()
    };
    assert_eq!(cpu, vec![2.0, 5.0, 7.0, -3.0, 0.0, 12.0]);
    assert!(
        max_abs(&cpu, &gpu) == 0.0,
        "fused cast wgpu {gpu:?} vs cpu {cpu:?}"
    );
}

#[test]
fn region_fused_relu_then_cast_i32() {
    if common::no_device() {
        return;
    }
    use mahbot_rlx_ir::op::{Activation, ChainOperand, ChainStep, RegionPrologue};
    let xs = [-2.5f32, 3.7, 5.9, -0.1, 8.8, 0.0];
    let n = xs.len();
    let mut g = Graph::new("region_cast");
    let x = g.input("x", Shape::new(&[n], DType::F32));
    let region = g.add_node(
        Op::ElementwiseRegion {
            chain: vec![
                ChainStep::Activation(Activation::Relu, ChainOperand::Input(0)),
                ChainStep::Cast(DType::I32, ChainOperand::Step(0)),
            ],
            num_inputs: 1,
            scalar_input_mask: 0,
            input_modulus: [0; 16],
            prologue: RegionPrologue::None,
            prologue_input: 0,
        },
        vec![x],
        Shape::new(&[n], DType::I32),
    );
    g.set_outputs(vec![region]);
    let mut exe = WgpuExecutable::compile(g);
    let gpu = exe.run(&[("x", &xs)]).into_iter().next().unwrap();
    assert_eq!(
        gpu,
        vec![0.0, 3.0, 5.0, 0.0, 8.0, 0.0],
        "region cast gpu {gpu:?}"
    );
}

#[test]
fn cast_to_f64_is_rejected() {
    if common::no_device() {
        return;
    }
    let r = std::panic::catch_unwind(|| {
        let mut g = Graph::new("cast_f64");
        let x = g.input("x", Shape::new(&[4usize], DType::F32));
        let y = g.add_node(
            Op::Cast { to: DType::F64 },
            vec![x],
            Shape::new(&[4usize], DType::F64),
        );
        g.set_outputs(vec![y]);
        let _ = WgpuExecutable::compile(g);
    });
    assert!(r.is_err(), "expected wgpu to reject a F32→F64 cast");
}
