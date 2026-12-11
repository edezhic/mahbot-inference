// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;
use common::max_abs_diff;
use mahbot_rlx_ir::{DType, Graph, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

fn pin_default_routing() {
    for key in [
        "RLX_WGPU_FORCE_HOST",
        "RLX_WGPU_DISCRETE_HOST",
        "RLX_WGPU_HOST_NORM",
        "RLX_WGPU_GPU_NORM",
        "RLX_WGPU_SHARD_GPU",
        "RLX_WGPU_ALL_PARAMS_WEIGHT",
        "RLX_WGPU_ALLOW_SHARD",
    ] {
        mahbot_rlx_ir::env::set(key, "0");
    }
    mahbot_rlx_ir::env::set("RLX_WGPU_SHARD_CAP_MIB", "1048576");
}

fn device_missing() -> bool {
    mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available())
}

fn ln2d_graph(c: usize, h: usize, w: usize) -> Graph {
    ln2d_graph_dt(c, h, w, DType::F32)
}

fn ln2d_graph_dt(c: usize, h: usize, w: usize, dt: DType) -> Graph {
    let mut g = Graph::new("ln2d_device");
    let x = g.input("x", Shape::new(&[1, c, h, w], DType::F32));
    let gamma = g.param("gamma", Shape::new(&[c], dt));
    let beta = g.param("beta", Shape::new(&[c], dt));
    let y = g.layer_norm2d(x, gamma, beta, 1e-6);
    g.set_outputs(vec![y]);
    g
}

fn dc_offset_input(len: usize) -> Vec<f32> {
    (0..len).map(|i| 1024.0 + ((i % 17) as f32 - 8.0)).collect()
}

fn naive_variance_output(
    xs: &[f32],
    c: usize,
    hw: usize,
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0f32; xs.len()];
    for i in 0..hw {
        let mut sum = 0f32;
        let mut sq = 0f32;
        for ch in 0..c {
            let v = xs[ch * hw + i];
            sum += v;
            sq += v * v;
        }
        let mean = sum / c as f32;
        let var = sq / c as f32 - mean * mean;
        let inv = 1.0 / (var + eps).sqrt();
        for ch in 0..c {
            let v = xs[ch * hw + i];
            out[ch * hw + i] = (v - mean) * inv * gamma[ch] + beta[ch];
        }
    }
    out
}

fn flip_reference(dims: &[usize], axes: &[usize], x: &[f32]) -> Vec<f32> {
    let rank = dims.len();
    let total: usize = dims.iter().product();
    let mut strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * dims[i + 1];
    }
    let rev: Vec<bool> = (0..rank).map(|a| axes.contains(&a)).collect();
    (0..total)
        .map(|o| {
            let mut rem = o;
            let mut src = 0usize;
            for ax in 0..rank {
                let i = rem / strides[ax];
                rem %= strides[ax];
                src += if rev[ax] { dims[ax] - 1 - i } else { i } * strides[ax];
            }
            x[src]
        })
        .collect()
}

#[test]
fn layer_norm2d_matches_cpu_at_1024_channels() {
    pin_default_routing();
    if device_missing() {
        return;
    }
    let c = 1024usize;
    let gamma: Vec<f32> = (0..c).map(|i| 1.0 + (i % 7) as f32 * 0.01).collect();
    let beta: Vec<f32> = (0..c).map(|i| (i % 5) as f32 * 0.02 - 0.04).collect();
    for &(h, w) in &[(1usize, 144usize), (1, 288)] {
        let xs = dc_offset_input(c * h * w);
        let mut gpu = WgpuExecutable::compile(ln2d_graph(c, h, w));
        assert_eq!(
            gpu.step_kind_counts()
                .get("layer_norm2d")
                .copied()
                .unwrap_or(0),
            1,
            "the parity arm must exercise the device step"
        );
        gpu.set_param("gamma", &gamma);
        gpu.set_param("beta", &beta);
        let got = gpu.run(&[("x", &xs)]).remove(0);
        let mut cpu = Session::new(Device::Cpu).compile(ln2d_graph(c, h, w));
        cpu.set_param("gamma", &gamma);
        cpu.set_param("beta", &beta);
        let want = cpu.run(&[("x", &xs)]).remove(0);
        assert_eq!(got.len(), want.len(), "[1,{c},{h},{w}]: length");
        let diff = max_abs_diff(&got, &want);
        assert!(
            diff <= 1e-4,
            "layer_norm2d wgpu [1,{c},{h},{w}] vs cpu: max abs diff {diff:e} > 1e-4"
        );
        let naive = naive_variance_output(&xs, c, h * w, &gamma, &beta, 1e-6);
        let naive_diff = max_abs_diff(&naive, &want);
        assert!(
            naive_diff > 1e-4,
            "the [1,{c},{h},{w}] input must expose an unstable accumulation form; \
             a one-pass variance landed {naive_diff:e} from the reference"
        );
    }
}

#[test]
fn a_rank_or_an_encoding_outside_the_envelope_is_refused() {
    pin_default_routing();
    if device_missing() {
        return;
    }
    let mut g = Graph::new("ln2d_rank5");
    let x = g.input("x", Shape::new(&[1, 8, 1, 4, 2], DType::F32));
    let gamma = g.param("gamma", Shape::new(&[8], DType::F32));
    let beta = g.param("beta", Shape::new(&[8], DType::F32));
    let y = g.layer_norm2d(x, gamma, beta, 1e-6);
    g.set_outputs(vec![y]);
    let msg = compile_refusal(g);
    assert!(
        msg.contains("REFUSED (LayerNorm2d rank)"),
        "a rank-5 normalisation must be refused loudly; got {msg:?}"
    );
    let mut g = Graph::new("ln2d_complex");
    let x = g.input("x", Shape::new(&[1, 8, 1, 4], DType::C128));
    let gamma = g.param("gamma", Shape::new(&[8], DType::C128));
    let beta = g.param("beta", Shape::new(&[8], DType::C128));
    let y = g.layer_norm2d(x, gamma, beta, 1e-6);
    g.set_outputs(vec![y]);
    let msg = compile_refusal(g);
    assert!(
        msg.contains("REFUSED (LayerNorm2d encoding)"),
        "a complex normalisation must be refused rather than read lane-wise; got {msg:?}"
    );
}

fn compile_refusal(graph: Graph) -> String {
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        WgpuExecutable::compile(graph)
    }));
    let Err(payload) = caught else {
        panic!("the graph was accepted; it must be refused loudly");
    };
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default()
}

#[test]
fn device_steps_keep_the_active_extent_path() {
    pin_default_routing();
    if device_missing() {
        return;
    }
    for (axes, whole) in [(vec![2usize], false), (vec![0usize], true)] {
        let dims = [4usize, 3, 2];
        let mut g = Graph::new("reverse_active_extent");
        let x = g.input("x", Shape::new(&dims, DType::F32));
        let y = g.reverse(x, axes.clone());
        g.set_outputs(vec![y]);
        let mut exe = WgpuExecutable::compile(g);
        assert!(
            exe.test_all_steps_safe_for_active_extent(),
            "axes {axes:?}: the device flip must not veto the active-extent path"
        );
        assert_eq!(
            exe.step_kind_counts().get("reverse").copied().unwrap_or(0),
            1,
            "axes {axes:?}: the check must exercise the device step"
        );
        exe.set_active_extent(Some((2, 4)));
        let xs: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let got = exe.run(&[("x", &xs)]).remove(0);
        let want = flip_reference(&dims, &axes, &xs);
        let checked = if whole { 24 } else { 12 };
        assert!(got.len() >= checked, "axes {axes:?}: short output");
        assert_eq!(
            &got[..checked],
            &want[..checked],
            "axes {axes:?}: active extent must keep the flipped axis at full extent"
        );
    }
    let c = 64usize;
    let mut g = Graph::new("ln2d_active_extent");
    let x = g.input("x", Shape::new(&[2, c, 2, 3], DType::F32));
    let gamma = g.param("gamma", Shape::new(&[c], DType::F32));
    let beta = g.param("beta", Shape::new(&[c], DType::F32));
    let y = g.layer_norm2d(x, gamma, beta, 1e-6);
    g.set_outputs(vec![y]);
    let mut exe = WgpuExecutable::compile(g);
    assert!(
        exe.test_all_steps_safe_for_active_extent(),
        "LayerNorm2d must not veto the active-extent path"
    );
    assert_eq!(
        exe.step_kind_counts()
            .get("layer_norm2d")
            .copied()
            .unwrap_or(0),
        1,
        "the check must exercise the device step"
    );
    let gamma_v: Vec<f32> = (0..c).map(|i| 1.0 + (i % 3) as f32 * 0.05).collect();
    let beta_v: Vec<f32> = (0..c).map(|i| (i % 4) as f32 * 0.02).collect();
    exe.set_param("gamma", &gamma_v);
    exe.set_param("beta", &beta_v);
    exe.set_active_extent(Some((1, 2)));
    let xs = dc_offset_input(2 * c * 2 * 3);
    let got = exe.run(&[("x", &xs)]).remove(0);
    let want = {
        let mut cpu = Session::new(Device::Cpu).compile(ln2d_graph_active(c));
        cpu.set_param("gamma", &gamma_v);
        cpu.set_param("beta", &beta_v);
        cpu.run(&[("x", &xs)]).remove(0)
    };
    assert_eq!(got.len(), want.len());
    let diff = max_abs_diff(&got, &want);
    assert!(
        diff <= 1e-4,
        "LayerNorm2d under an active extent: max abs diff {diff:e} > 1e-4"
    );
}

fn ln2d_graph_active(c: usize) -> Graph {
    let mut g = Graph::new("ln2d_device_active");
    let x = g.input("x", Shape::new(&[2, c, 2, 3], DType::F32));
    let gamma = g.param("gamma", Shape::new(&[c], DType::F32));
    let beta = g.param("beta", Shape::new(&[c], DType::F32));
    let y = g.layer_norm2d(x, gamma, beta, 1e-6);
    g.set_outputs(vec![y]);
    g
}
