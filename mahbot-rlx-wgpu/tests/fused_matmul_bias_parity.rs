// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;
use mahbot_rlx_ir::{DType, Graph, GraphExt, Shape};
use mahbot_rlx_runtime::{Device, Session};

fn rel_max(a: &[f32], b: &[f32]) -> f64 {
    let scale = b.iter().fold(0f64, |m, v| m.max(v.abs() as f64)).max(1e-30);
    a.iter()
        .zip(b)
        .fold(0f64, |m, (x, y)| m.max((*x as f64 - *y as f64).abs()))
        / scale
}

fn case(lead: &[usize], k: usize, n: usize, gelu: bool) -> Option<(f64, f64)> {
    case_amp(lead, k, n, gelu, 1.0)
}

fn case_amp(lead: &[usize], k: usize, n: usize, gelu: bool, amp: f32) -> Option<(f64, f64)> {
    if mahbot_rlx_ir::env::skip_unless_device(
        "wgpu",
        true,
        mahbot_rlx_runtime::is_available(Device::Gpu),
    ) {
        return None;
    }
    let m: usize = lead.iter().product();
    let mut g = Graph::new("fused_mm_bias");
    let mut xs = lead.to_vec();
    xs.push(k);
    let x = g.input("x", Shape::new(&xs, DType::F32));
    let w = g.param("w", Shape::new(&[k, n], DType::F32));
    let b = g.param("b", Shape::new(&[n], DType::F32));
    let h = g.mm(x, w);
    let mut y = g.add(h, b);
    if gelu {
        y = g.gelu(y);
    }
    g.set_outputs(vec![y]);
    let xv: Vec<f32> = (0..m * k)
        .map(|i| amp * ((i as f32) * 0.017).sin())
        .collect();
    let s = (6.0 / (k + n) as f32).sqrt();
    let wv: Vec<f32> = (0..k * n).map(|i| s * ((i as f32) * 0.013).cos()).collect();
    let bv: Vec<f32> = (0..n).map(|i| 0.1 * ((i as f32) * 0.7).sin()).collect();
    let run = |d: Device, times: usize| -> Vec<Vec<f32>> {
        let mut c = Session::new(d).compile(g.clone());
        c.set_param("w", &wv);
        c.set_param("b", &bv);
        (0..times)
            .map(|_| c.run(&[("x", xv.as_slice())]).remove(0))
            .collect()
    };
    let cpu = run(Device::Cpu, 1).remove(0);
    let gpu = run(Device::Gpu, 2);
    Some((rel_max(&gpu[0], &cpu), rel_max(&gpu[1], &cpu)))
}

#[test]
fn fused_matmul_bias_matches_cpu_at_trunk_shapes() {
    mahbot_rlx_ir::env::remove("RLX_WGPU_COOP_F16_VK_ENABLE");
    let mut bad = Vec::new();
    for (lead, k, n, gelu) in [
        (vec![64usize], 64usize, 64usize, false),
        (vec![640], 768, 768, false),
        (vec![2, 320], 768, 768, false),
        (vec![2, 320], 768, 3072, true),
        (vec![2, 320], 3072, 768, false),
        (vec![2], 768, 768, false), // adaLN-style: a 2-row conditioning vector
    ] {
        let Some((r1, r2)) = case(&lead, k, n, gelu) else {
            return;
        };
        if !(r1 < 1e-5 && r2 < 1e-5) {
            bad.push(format!(
                "{lead:?} k={k} n={n} gelu={gelu}: {r1:.3e}/{r2:.3e}"
            ));
        }
    }
    assert!(bad.is_empty(), "fused matmul+bias off CPU: {bad:?}");
}

#[test]
fn fused_gelu_epilogue_is_exact_at_large_preactivations() {
    mahbot_rlx_ir::env::remove("RLX_WGPU_COOP_F16_VK_ENABLE");
    if common::no_gpu_device() {
        return;
    }
    for (bsz, s_len, k, reps) in [(2usize, 320usize, 768usize, 4usize), (2, 32, 64, 4)] {
        let (m, n) = (bsz * s_len, k * reps);
        let mut g = Graph::new("fused_gelu_exact");
        let x = g.input("x", Shape::new(&[bsz, s_len, k], DType::F32));
        let w = g.param("w", Shape::new(&[k, n], DType::F32));
        let b = g.param("b", Shape::new(&[n], DType::F32));
        let h = g.mm(x, w);
        let y = g.add(h, b);
        let y = g.gelu(y);
        g.set_outputs(vec![y]);
        let xv: Vec<f32> = (0..m * k)
            .map(|i| -4.0 + 8.0 * (i % 997) as f32 / 996.0)
            .collect();
        let mut wv = vec![0f32; k * n];
        for r in 0..k {
            for rep in 0..reps {
                wv[r * n + rep * k + r] = 1.0;
            }
        }
        let bv = vec![0f32; n];
        let run = |d: Device| -> Vec<f32> {
            let mut c = Session::new(d).compile(g.clone());
            c.set_param("w", &wv);
            c.set_param("b", &bv);
            c.run(&[("x", xv.as_slice())]).remove(0)
        };
        let (cpu, gpu) = (run(Device::Cpu), run(Device::Gpu));
        let r = rel_max(&gpu, &cpu);
        assert!(
            r < 1e-5,
            "fused GELU epilogue is not the exact form: rel_max {r:.3e}"
        );
    }
}
