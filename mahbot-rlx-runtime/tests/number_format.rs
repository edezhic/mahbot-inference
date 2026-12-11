// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use mahbot_rlx_ir::op::Activation;
use mahbot_rlx_ir::{DType, FloatFormat, FormatScaling, Graph, NumberFormat, Op, Shape};
use mahbot_rlx_runtime::{CompileOptions, Device, Session};

const ROWS: usize = 1000;
const COLS: usize = 70;

fn formats() -> Vec<FloatFormat> {
    [
        "f16", "bf16", "f8e4m3", "bf8", "f6e2m3", "f6e3m2", "f4", "f4e3m0", "f12m7e4", "f5m2e2",
    ]
    .iter()
    .map(|s| FloatFormat::parse(s).unwrap_or_else(|| panic!("{s}")))
    .collect()
}

fn scalings() -> [FormatScaling; 6] {
    [
        FormatScaling::None,
        FormatScaling::PerTensor,
        FormatScaling::Block(32),
        FormatScaling::Block(7),
        FormatScaling::FineBlock(16),
        FormatScaling::FineBlock(7),
    ]
}

fn inputs() -> Vec<f32> {
    let mut v = vec![
        0.0,
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        -f32::MAX,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        2.5,
        3.5,
        -2.5,
        0.75,
        1e-8,
        65520.0,
        448.0,
        449.0,
        6.0,
        7.0,
    ];
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    while v.len() < ROWS * COLS {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mant = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        let exp = ((state >> 20) % 40) as i32 - 20;
        v.push(mant * 2f32.powi(exp));
    }
    v
}

fn round_graph(format: FloatFormat, scaling: FormatScaling) -> Graph {
    let mut g = Graph::new("round_to_format");
    let shape = Shape::new(&[ROWS, COLS], DType::F32);
    let x = g.input("x", shape.clone());
    let y = mahbot_rlx_compile::emulate_format::round_node(&mut g, x, format, scaling);
    g.set_outputs(vec![y]);
    g
}

fn run(device: Device, g: Graph, x: &[f32]) -> Vec<f32> {
    Session::new(device).compile(g).run(&[("x", x)]).remove(0)
}

fn same_bits(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

#[test]
fn cpu_kernel_is_the_reference() {
    let _gpu = common::serialize_gpu();
    let x = inputs();
    for format in formats() {
        for scaling in scalings() {
            let got = run(Device::Cpu, round_graph(format, scaling), &x);
            let mut want = x.clone();
            format.round_slice_scaled(&mut want, scaling, COLS);
            let bad: Vec<_> = (0..x.len())
                .filter(|&i| !same_bits(got[i], want[i]))
                .take(3)
                .map(|i| format!("x={:e} got={:e} want={:e}", x[i], got[i], want[i]))
                .collect();
            assert!(bad.is_empty(), "{format} {scaling:?}: {bad:?}");
        }
    }
}

#[allow(clippy::vec_init_then_push)]
fn other_devices() -> Vec<Device> {
    #[allow(unused_mut)]
    let mut v = Vec::new();
    #[cfg(feature = "gpu")]
    v.push(Device::Gpu);
    v.into_iter()
        .filter(|d| mahbot_rlx_runtime::is_available(*d))
        .collect()
}

#[test]
fn every_backend_matches_cpu_bit_for_bit() {
    let _gpu = common::serialize_gpu();
    let x = inputs();
    let mut bad = Vec::new();
    for device in other_devices() {
        for format in formats() {
            for scaling in scalings() {
                let cpu = run(Device::Cpu, round_graph(format, scaling), &x);
                let got = run(device, round_graph(format, scaling), &x);
                let mismatches = (0..x.len()).filter(|&i| !same_bits(got[i], cpu[i])).count();
                if mismatches > 0 {
                    let i = (0..x.len()).find(|&i| !same_bits(got[i], cpu[i])).unwrap();
                    bad.push(format!(
                        "{device:?} {format} {scaling:?}: {mismatches} differ, e.g. x={:e} got={:e} cpu={:e}",
                        x[i], got[i], cpu[i]
                    ));
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} mismatching runs:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

#[test]
fn compile_option_rewrites_the_graph() {
    let _gpu = common::serialize_gpu();
    let build = || {
        let mut g = Graph::new("mlp");
        let x = g.input("x", Shape::new(&[1, 3], DType::F32));
        let w = g.add_node(
            Op::Param { name: "w".into() },
            vec![],
            Shape::new(&[3, 2], DType::F32),
        );
        let h = g.add_node(Op::MatMul, vec![x, w], Shape::new(&[1, 2], DType::F32));
        let y = g.activation(Activation::Exp, h, Shape::new(&[1, 2], DType::F32));
        g.set_outputs(vec![y]);
        g
    };
    let w = [0.1f32, 0.7, -0.33, 1.9, 0.05, -1.2];
    let x = [1.3f32, -0.6, 2.2];
    let run_with = |opts: CompileOptions| {
        let mut cg = Session::new(Device::Cpu).compile_with(build(), &opts);
        cg.set_param("w", &w);
        cg.run(&[("x", &x)]).remove(0)
    };
    let f32_out = run_with(CompileOptions::baseline());
    assert_eq!(
        run_with(CompileOptions::baseline().number_format(NumberFormat::F32)),
        f32_out
    );

    let f4: NumberFormat = "f4@none".parse().unwrap();
    let NumberFormat::Float { format, .. } = f4 else {
        unreachable!()
    };
    let got = run_with(CompileOptions::baseline().number_format(f4));
    let r = |v: f32| format.round(v);
    let want: Vec<f32> = (0..2)
        .map(|j| {
            let h: f32 = (0..3).map(|k| x[k] * r(w[k * 2 + j])).sum();
            r(h).exp()
        })
        .collect();
    assert_eq!(got, want);
    assert_ne!(got, f32_out);
}
