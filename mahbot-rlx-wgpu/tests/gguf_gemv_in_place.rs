// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use common::max_abs_diff;
use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::gguf_gpu::pooled_out_buf_bytes;

fn case(m: usize, k: usize, n: usize) -> (Graph, Vec<u8>, Vec<f32>) {
    let w_row: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.011).sin() * 0.5)
        .collect();
    let packed =
        mahbot_rlx_gguf::quantize(&w_row, mahbot_rlx_gguf::GgmlType::Q4K).expect("quantize");
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin()).collect();
    let mut g = Graph::new("wgpu_gguf_in_place");
    let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
    let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ4K,
        },
        vec![x_in, w],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    (g, packed, x)
}

fn case_q8_0(m: usize, k: usize, n: usize) -> (Graph, Vec<u8>, Vec<f32>) {
    let w_row: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.011).sin() * 0.5)
        .collect();
    let packed =
        mahbot_rlx_gguf::quantize(&w_row, mahbot_rlx_gguf::GgmlType::Q8_0).expect("quantize");
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin()).collect();
    let mut g = Graph::new("wgpu_gguf_in_place_q8_0");
    let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
    let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![x_in, w],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    (g, packed, x)
}

fn run(device: Device, g: Graph, packed: &[u8], x: &[f32]) -> Vec<f32> {
    let mut c = Session::new(device).compile(g);
    c.set_param_typed("w", packed, DType::U8);
    c.run(&[("x", x)]).remove(0)
}

#[test]
fn a_one_row_multiply_stores_into_the_arena_and_allocates_no_output_slab() {
    if common::no_gpu_device() {
        return;
    }
    let _in_place =
        mahbot_rlx_ir::env::RuntimeOverrides::install(Some(("RLX_WGPU_GEMV_IN_PLACE", "1")));
    let (kq, nq) = (1024usize, 1024usize);
    let (gq, packedq, xq) = case_q8_0(1, kq, nq);
    let gpuq = run(Device::Gpu, gq.clone(), &packedq, &xq);
    let cpuq = common::f32_row_reference(mahbot_rlx_gguf::GgmlType::Q8_0, &packedq, &xq, kq, nq);
    let max_abs_q = max_abs_diff(&gpuq, &cpuq);
    let scale_q = cpuq.iter().fold(0f32, |m, v| m.max(v.abs()));
    let rel_q = max_abs_q / scale_q;
    assert!(
        rel_q <= 2e-6,
        "one-row Q8_0 k={kq} n={nq}: |Δ| {max_abs_q:.3e} is {rel_q:.3e} of the row's max |y| \
         {scale_q:.3e}, above 2e-6"
    );
    assert_eq!(
        pooled_out_buf_bytes(),
        0,
        "k={kq} n={nq}: the row's window is clear, so the store must go straight \
         into the arena and allocate no slab"
    );
    let (k, n) = (256usize, 656usize);
    let (g, packed, x) = case(1, k, n);
    let _ = run(Device::Gpu, g, &packed, &x);
    assert!(
        pooled_out_buf_bytes() > 0,
        "k={k} n={n}: the out window's align-down base reaches X's row, so the store \
         must be refused and the pooled slab used; a zero here means the alias guard \
         let an overlapping writable window through"
    );
}
