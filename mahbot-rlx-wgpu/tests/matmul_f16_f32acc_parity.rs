// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use common::{data, route_lock};
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};

const F32: DType = DType::F32;

struct Cell {
    label: &'static str,
    m: usize,
    k: usize,
    n: usize,
}

const CELLS: &[Cell] = &[
    Cell {
        label: "q         512→1024",
        m: 64,
        k: 512,
        n: 1024,
    },
    Cell {
        label: "q_global  512→2048",
        m: 64,
        k: 512,
        n: 2048,
    },
    Cell {
        label: "k         512→512 ",
        m: 64,
        k: 512,
        n: 512,
    },
    Cell {
        label: "v         512→512 ",
        m: 64,
        k: 512,
        n: 512,
    },
    Cell {
        label: "o        1024→512 ",
        m: 64,
        k: 1024,
        n: 512,
    },
    Cell {
        label: "o_global 2048→512 ",
        m: 64,
        k: 2048,
        n: 512,
    },
    Cell {
        label: "gate      512→2048",
        m: 64,
        k: 512,
        n: 2048,
    },
    Cell {
        label: "up        512→2048",
        m: 64,
        k: 512,
        n: 2048,
    },
    Cell {
        label: "down     2048→512 ",
        m: 64,
        k: 2048,
        n: 512,
    },
    Cell {
        label: "inp_gate  512→512 ",
        m: 64,
        k: 512,
        n: 512,
    },
    Cell {
        label: "proj      512→512 ",
        m: 64,
        k: 512,
        n: 512,
    },
    Cell {
        label: "ple       512→12288",
        m: 64,
        k: 512,
        n: 12288,
    },
    Cell {
        label: "m=128     512→64  ",
        m: 128,
        k: 512,
        n: 64,
    },
    Cell {
        label: "k=64      64→64   ",
        m: 128,
        k: 64,
        n: 64,
    },
    Cell {
        label: "k=32      32→192  ",
        m: 64,
        k: 32,
        n: 192,
    },
    Cell {
        label: "k=32      32→128  ",
        m: 64,
        k: 32,
        n: 128,
    },
    Cell {
        label: "k=96      96→128  ",
        m: 64,
        k: 96,
        n: 128,
    },
];

const TAILED: &[Cell] = &[
    Cell {
        label: "m=1       512→512 ",
        m: 1,
        k: 512,
        n: 512,
    },
    Cell {
        label: "m=7       512→512 ",
        m: 7,
        k: 512,
        n: 512,
    },
    Cell {
        label: "m=65      512→64  ",
        m: 65,
        k: 512,
        n: 64,
    },
    Cell {
        label: "n=130     512→130 ",
        m: 64,
        k: 512,
        n: 130,
    },
    Cell {
        label: "m=65,n=65 512→65  ",
        m: 65,
        k: 512,
        n: 65,
    },
    Cell {
        label: "k=100     100→256 ",
        m: 64,
        k: 100,
        n: 256,
    },
];

const ACC_BAR: f32 = 1e-4;

const TOTAL_BAR: f32 = 5e-2;

const COS_BAR: f64 = 0.9995;

fn f16_round(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect()
}

fn gemm_graph(label: &str, m: usize, k: usize, n: usize, w_dtype: DType) -> Graph {
    let mut g = Graph::new(label);
    let x = g.input("x", Shape::new(&[m, k], F32));
    let w = g.param("w", Shape::new(&[k, n], w_dtype));
    let y = g.add_node(Op::MatMul, vec![x, w], Shape::new(&[m, n], F32));
    g.set_outputs(vec![y]);
    g
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += x as f64 * y as f64;
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt()).max(f64::MIN_POSITIVE)
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn cpu_product(label: &str, m: usize, k: usize, n: usize, a: &[f32], w: &[f32]) -> Vec<f32> {
    let mut c = Session::new(Device::Cpu).compile(gemm_graph(label, m, k, n, F32));
    c.set_param("w", w);
    c.run(&[("x", a)]).remove(0)
}

#[test]
fn the_f16_f32acc_gemm_matches_the_cpu_product_at_the_encoder_shapes() {
    if common::no_device() {
        return;
    }
    if !mahbot_rlx_wgpu::coop_probe::f16_f32acc_path_ok() {
        return;
    }
    let _route = route_lock();
    let mut worst_acc = (String::new(), 0.0f32);
    let mut worst_total = (String::new(), 0.0f32);
    let mut worst_cos = (String::new(), f64::INFINITY);
    for cell in CELLS {
        let Cell { label, m, k, n } = *cell;
        let (got, cpu_f16, cpu_a_f32, cpu_true, disps) = run_cell(label, m, k, n);
        let acc = max_abs(&got, &cpu_f16);
        let _a_f16 = max_abs(&cpu_f16, &cpu_a_f32);
        let _w_f16 = max_abs(&cpu_a_f32, &cpu_true);
        let total = max_abs(&got, &cpu_true);
        let cos = cosine(&got, &cpu_true);
        let _peak = cpu_true.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
        assert_eq!(
            disps, 1,
            "{label}: this shape is whole on all three axes, so the multiply must have been \
             served by matmul_coop_f16_f32acc — a fallback would make the bars below pin \
             another kernel"
        );
        if acc > worst_acc.1 || worst_acc.0.is_empty() {
            worst_acc = (format!("m={m} k={k} n={n}"), acc);
        }
        if total > worst_total.1 {
            worst_total = (format!("m={m} k={k} n={n}"), total);
        }
        if cos < worst_cos.1 {
            worst_cos = (format!("m={m} k={k} n={n}"), cos);
        }
    }
    assert!(
        worst_acc.1 <= ACC_BAR,
        "{}: max|Δ| {:.3e} against the CPU product over the same f16 operands exceeds the \
         {ACC_BAR:.1e} accumulation bar",
        worst_acc.0,
        worst_acc.1
    );
    assert!(
        worst_total.1 <= TOTAL_BAR,
        "{}: max|Δ| {:.3e} against the true f32 product exceeds the {TOTAL_BAR:.1e} bar",
        worst_total.0,
        worst_total.1
    );
    assert!(
        worst_cos.1 >= COS_BAR,
        "{}: cosine {:.8} — that is a wrong product, not a rounding difference",
        worst_cos.0,
        worst_cos.1
    );
}

#[test]
fn a_geometry_off_the_tile_grid_falls_back_and_still_computes() {
    if common::no_device() {
        return;
    }
    if !mahbot_rlx_wgpu::coop_probe::f16_f32acc_path_ok() {
        return;
    }
    let _route = route_lock();
    for cell in TAILED {
        let Cell { label, m, k, n } = *cell;
        let (got, _, _, cpu_true, disps) = run_cell(label, m, k, n);
        let _total = max_abs(&got, &cpu_true);
        let cos = cosine(&got, &cpu_true);
        assert_eq!(
            disps, 0,
            "{label}: this geometry is not a whole number of 64×64 tiles and 32-deep K \
             stages, so matmul_coop_f16_f32acc must not have been dispatched — its store \
             cannot be masked"
        );
        assert!(
            cos >= 0.99,
            "{label}: cosine {cos:.8} through the fallback — the refusal must not change the \
             answer"
        );
    }
}

#[allow(clippy::type_complexity)]
fn run_cell(
    label: &str,
    m: usize,
    k: usize,
    n: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, u64) {
    let a = data(m * k, 0.0013, false);
    let w: Vec<f32> = data(k * n, 0.0007, true);
    let a16 = f16_round(&a);
    let w16 = f16_round(&w);
    let cpu =
        |tag: &str, a: &[f32], w: &[f32]| cpu_product(&format!("{label} {tag}"), m, k, n, a, w);
    let cpu_f16 = cpu("cpu f16/f16", &a16, &w16);
    let cpu_a_f32 = cpu("cpu f32/f16", &a, &w16);
    let cpu_true = cpu("cpu f32/f32", &a, &w);
    let mut gpu = Session::new(Device::Gpu).compile(gemm_graph(label, m, k, n, DType::F16));
    gpu.set_param("w", &w);
    let before = mahbot_rlx_wgpu::coop_f16_f32acc_dispatch_count();
    let got = gpu.run(&[("x", &a)]).remove(0);
    let disps = mahbot_rlx_wgpu::coop_f16_f32acc_dispatch_count() - before;
    assert_eq!(got.len(), m * n, "{label}: output extent");
    (got, cpu_f16, cpu_a_f32, cpu_true, disps)
}

#[test]
fn the_encoder_gemm_is_served_by_the_f16_f32acc_kernel() {
    if common::no_device() {
        return;
    }
    if !mahbot_rlx_wgpu::coop_probe::f16_f32acc_path_ok() {
        return;
    }
    let _route = route_lock();
    let (m, k, n) = (64usize, 512usize, 2048usize);
    let a = data(m * k, 0.0013, false);
    let w: Vec<f32> = data(k * n, 0.0007, true);
    let mut gpu =
        Session::new(Device::Gpu).compile(gemm_graph("route witness", m, k, n, DType::F16));
    gpu.set_param("w", &w);
    let before = mahbot_rlx_wgpu::coop_f16_f32acc_dispatch_count();
    let got = gpu.run(&[("x", &a)]).remove(0);
    let after = mahbot_rlx_wgpu::coop_f16_f32acc_dispatch_count();
    assert_eq!(
        after - before,
        1,
        "the multiply was not served by matmul_coop_f16_f32acc (dispatches {before} → {after}); \
         the parity above would then be pinning some other kernel"
    );
    let cpu = cpu_product("route witness cpu", m, k, n, &f16_round(&a), &f16_round(&w));
    assert!(
        max_abs(&got, &cpu) <= ACC_BAR,
        "the witnessed dispatch does not match the CPU product"
    );
}
