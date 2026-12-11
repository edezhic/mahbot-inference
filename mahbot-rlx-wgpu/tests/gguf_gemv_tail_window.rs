// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use common::max_abs_diff;
use mahbot_rlx_gguf::GgmlType;
use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};

fn case(ggml: GgmlType, k: usize, n: usize) -> (Graph, Vec<u8>, Vec<f32>, QuantScheme) {
    let scheme = mahbot_rlx_gguf::quant_scheme(ggml).expect("a packed-quant dtype");
    let w_row: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.011).sin() * 0.5)
        .collect();
    let packed = mahbot_rlx_gguf::quantize(&w_row, ggml).expect("quantize");
    let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.017).sin()).collect();
    let mut g = Graph::new("wgpu_gguf_gemv_tail");
    let x_in = g.input("x", Shape::new(&[1, k], DType::F32));
    let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul { scheme },
        vec![x_in, w],
        Shape::new(&[1, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    (g, packed, x, scheme)
}

fn run(device: Device, g: Graph, packed: &[u8], x: &[f32]) -> Vec<f32> {
    let mut c = Session::new(device).compile(g);
    c.set_param_typed("w", packed, DType::U8);
    c.run(&[("x", x)]).remove(0)
}

fn tail_column_survives_a_crossing_last_access(
    ggml: GgmlType,
    k: usize,
    n: usize,
    row_bytes: usize,
) {
    let (g, packed, x, scheme) = case(ggml, k, n);
    assert_eq!(packed.len(), row_bytes * n, "{scheme:?}: the row stride");
    assert_eq!(
        packed.len() % 4,
        2,
        "{scheme:?}: the fixture needs the rows to end two bytes off a word boundary, \
         or their last access stays inside them"
    );
    let cpu = run(Device::Cpu, g.clone(), &packed, &x);
    mahbot_rlx_wgpu::gguf_gpu::reset_gemv_one_row_shape();
    let gpu = run(Device::Gpu, g, &packed, &x);
    let shape = mahbot_rlx_wgpu::gguf_gpu::gemv_one_row_shape().unwrap_or_else(|| {
        panic!(
            "{scheme:?}: the one-row device arm must serve this shape, or the tail \
             column is computed by a route whose window this file does not pin"
        )
    });
    assert!(
        (shape.workgroups * shape.cols_per_workgroup) as usize >= n,
        "{scheme:?}: the recorded dispatch covers {} columns, short of the fixture's {n}",
        shape.workgroups * shape.cols_per_workgroup
    );
    assert!(
        gpu.iter().all(|v| v.is_finite()),
        "{scheme:?}: the tail column left a non-finite value: {gpu:?}"
    );
    let diff = max_abs_diff(&gpu, &cpu);
    assert!(
        diff <= 1e-2,
        "{scheme:?}: a weight whose last access reads one word past its rows must \
         still compute its tail column — the window is cut on the 16-byte boundary, \
         not at the row's last byte (max|diff| {diff:e}, gpu {gpu:?}, cpu {cpu:?})"
    );
    assert!(
        (gpu[n - 1] - cpu[n - 1]).abs() <= 1e-2,
        "{scheme:?}: the last column (the row at the window's end) read {} against \
         the CPU's {}",
        gpu[n - 1],
        cpu[n - 1]
    );
}

#[test]
fn a_weight_whose_last_access_crosses_the_row_end_computes_its_tail_column() {
    if common::no_gpu_device() {
        return;
    }
    tail_column_survives_a_crossing_last_access(GgmlType::Q6K, 256, 7, 210);
    tail_column_survives_a_crossing_last_access(GgmlType::Q8_0, 32, 3, 34);
}
