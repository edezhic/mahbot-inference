// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use common::max_abs_diff;
use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::gguf_gpu::{
    GEMV_ILP_MIN_COLS, GEMV_ILP_Q6K_MIN_COLS, GEMV_WIDE_ILP, gemv_one_row_shape,
    gemv_subgroup_width, gemv_wide_cols_per_wg, reset_gemv_one_row_shape,
};
fn case(
    scheme: QuantScheme,
    ggml: mahbot_rlx_gguf::GgmlType,
    k: usize,
    n: usize,
) -> (Graph, Vec<u8>, Vec<f32>) {
    let w_row: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.011).sin() * 0.5)
        .collect();
    let packed = mahbot_rlx_gguf::quantize(&w_row, ggml).expect("quantize");
    let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.017).sin()).collect();
    let mut g = Graph::new("wgpu_gguf_gemv_wide");
    let x_in = g.input("x", Shape::new(&[1, k], DType::F32));
    let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul { scheme },
        vec![x_in, w],
        Shape::new(&[1, n], DType::F32),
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
fn the_subgroup_arm_matches_the_cpu_reference_on_every_scheme_it_carries() {
    if common::no_gpu_device() {
        return;
    }
    let dev = mahbot_rlx_wgpu::wgpu_device()
        .expect("wgpu device: the availability check just asked for one");
    let width = gemv_subgroup_width(&dev.device);
    let schemes = [
        (QuantScheme::GgufQ4K, mahbot_rlx_gguf::GgmlType::Q4K),
        (QuantScheme::GgufQ6K, mahbot_rlx_gguf::GgmlType::Q6K),
        (QuantScheme::GgufQ8_0, mahbot_rlx_gguf::GgmlType::Q8_0),
    ];
    let shapes = [
        (1024usize, 1024usize),
        (2048usize, 2048usize),
        (2048usize, 1024usize),
        (6144usize, 2048usize),
        (6144usize, 1020usize),
        (1024usize, 6144usize),
        (1024usize, 1020usize),
        (1024usize, 4096usize),
        (1024usize, 4100usize),
    ];
    for (knob, want_wide) in [("1", true), ("shared", false)] {
        let label = knob;
        if want_wide && width.is_none() {
            continue;
        }
        let _knob = mahbot_rlx_ir::env::RuntimeOverrides::install([
            ("RLX_WGPU_GEMV_WIDE", knob),
            ("RLX_WGPU_GEMV_ILP", "1"),
        ]);
        for (scheme, ggml) in schemes {
            for (k, n) in shapes {
                let (g, packed, x) = case(scheme, ggml, k, n);
                reset_gemv_one_row_shape();
                let gpu = run(Device::Gpu, g.clone(), &packed, &x);
                let shape = gemv_one_row_shape().expect("the one-row arm must record its shape");
                assert_eq!(
                    matches!(shape.arm, 1 | 2),
                    want_wide,
                    "{scheme:?} m=1 k={k} n={n} [{label}]: the probed subgroup width is \
                     {width:?}, so the record must say whether the wide arm ran: {shape:?}"
                );
                if want_wide {
                    let cols = gemv_wide_cols_per_wg(&dev.device)
                        .expect("the subgroup arm is admitted here");
                    let sg = width.expect("the subgroup arm is admitted here");
                    let narrow_q6k = scheme == QuantScheme::GgufQ6K && k / 32 == 2 * sg as usize;
                    let floor = if narrow_q6k {
                        GEMV_ILP_Q6K_MIN_COLS
                    } else {
                        GEMV_ILP_MIN_COLS
                    };
                    let pair = cols * GEMV_WIDE_ILP;
                    let (want_arm, expected) = if n >= floor && (n as u32).is_multiple_of(pair) {
                        (1u32, pair)
                    } else {
                        (2, cols)
                    };
                    assert_eq!(
                        (shape.arm, shape.cols_per_workgroup),
                        (want_arm, expected),
                        "{scheme:?} k={k} n={n} [{label}]: the record must say which \
                         subgroup entry ran"
                    );
                }
                let cpu = common::f32_row_reference(ggml, &packed, &x, k, n);
                let max_abs = max_abs_diff(&gpu, &cpu);
                assert!(
                    max_abs <= 1e-2,
                    "{scheme:?} m=1 k={k} n={n} [{label}]: the arm is {max_abs} from the \
                     reference"
                );
                assert!(
                    gpu.iter().all(|v| v.is_finite()),
                    "{scheme:?} m=1 k={k} n={n} [{label}]: the arm produced a non-finite value"
                );
            }
        }
    }
}
