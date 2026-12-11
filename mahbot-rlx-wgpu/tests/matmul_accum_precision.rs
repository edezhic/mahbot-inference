// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! How precise is wgpu's f32 matmul at transformer widths, against CPU?

use mahbot_rlx_ir::{DType, Graph, GraphExt, Shape};
use mahbot_rlx_runtime::{Device, Session};

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
        .sum();
    let den: f64 = a
        .iter()
        .map(|x| (*x as f64).powi(2))
        .sum::<f64>()
        .max(1e-30);
    (num / den).sqrt()
}

fn case(m: usize, k: usize, n: usize) -> Option<f64> {
    if mahbot_rlx_ir::env::skip_unless_device(
        "wgpu",
        true,
        mahbot_rlx_runtime::is_available(Device::Gpu),
    ) {
        return None;
    }
    let mut g = Graph::new("mm_prec");
    let a = g.input("a", Shape::new(&[m, k], DType::F32));
    let b = g.input("b", Shape::new(&[k, n], DType::F32));
    let y = g.mm(a, b);
    g.set_outputs(vec![y]);
    let av: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin()).collect();
    let bv: Vec<f32> = (0..k * n).map(|i| ((i as f32) * 0.013).cos()).collect();
    let run = |d: Device| -> Vec<f32> {
        Session::new(d)
            .compile(g.clone())
            .run(&[("a", av.as_slice()), ("b", bv.as_slice())])
            .remove(0)
    };
    Some(rel_l2(&run(Device::Cpu), &run(Device::Gpu)))
}

#[test]
fn matmul_relative_error_at_transformer_widths() {
    for (m, k, n) in [
        (64usize, 64usize, 64usize),
        (128, 768, 768),
        (128, 768, 3072),
    ] {
        let Some(r) = case(m, k, n) else { return };
        assert!(
            r < 1e-5,
            "wgpu matmul rel_l2 {r:.3e} at K={k} — an f32 reduction should be \
             far tighter than this; the accumulation is losing precision"
        );
    }
}
