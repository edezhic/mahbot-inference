// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **A re-bound param must reach a static weight pack.**

use mahbot_rlx_ir::{DType, Graph, GraphExt, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

fn packed_matmul_graph() -> Graph {
    let mut g = Graph::new("packed");
    let x = g.input("x", Shape::new(&[1, 2], DType::F32));
    let w_a = g.param("w_a", Shape::new(&[2, 2], DType::F32));
    let w_b = g.param("w_b", Shape::new(&[2, 2], DType::F32));
    let w = g.concat_(vec![w_a, w_b], 1);
    let y = g.matmul(x, w, Shape::new(&[1, 4], DType::F32));
    g.set_outputs(vec![y]);
    g
}

#[test]
fn rebinding_a_param_updates_a_static_weight_pack() {
    if device_missing() {
        return;
    }
    let mut exe = WgpuExecutable::compile(packed_matmul_graph());
    let ident = [1.0f32, 0.0, 0.0, 1.0];
    exe.set_param("w_a", &ident);
    exe.set_param("w_b", &ident);
    let x = [1.0f32, 2.0];
    let first = exe.run(&[("x", &x)])[0].clone();
    assert_eq!(first, vec![1.0, 2.0, 1.0, 2.0], "run 1 is the baseline");
    exe.set_param("w_a", &[2.0, 0.0, 0.0, 2.0]);
    let second = exe.run(&[("x", &x)])[0].clone();
    assert_eq!(
        second,
        vec![2.0, 4.0, 1.0, 2.0],
        "re-bound `w_a` did not reach the fused pack — the matmul is still \
         reading run 1's concat. Got {second:?}"
    );
}

#[test]
fn rebinding_via_set_param_bytes_also_updates_the_pack() {
    if device_missing() {
        return;
    }
    let mut exe = WgpuExecutable::compile(packed_matmul_graph());
    let ident = [1.0f32, 0.0, 0.0, 1.0];
    exe.set_param("w_a", &ident);
    exe.set_param("w_b", &ident);
    let x = [1.0f32, 2.0];
    let _ = exe.run(&[("x", &x)]);
    let doubled: Vec<u8> = [2.0f32, 0.0, 0.0, 2.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    exe.set_param_bytes("w_a", &doubled);
    let second = exe.run(&[("x", &x)])[0].clone();
    assert_eq!(
        second,
        vec![2.0, 4.0, 1.0, 2.0],
        "re-bound `w_a` (bytes) did not reach the fused pack. Got {second:?}"
    );
}

#[test]
fn the_static_weight_skip_arms_after_the_first_run() {
    if device_missing() {
        return;
    }
    let mut exe = WgpuExecutable::compile(packed_matmul_graph());
    let ident = [1.0f32, 0.0, 0.0, 1.0];
    exe.set_param("w_a", &ident);
    exe.set_param("w_b", &ident);
    let x = [1.0f32, 2.0];
    let (marked, armed) = exe.static_once_report();
    assert!(
        marked > 0,
        "lowering marked no static-weight steps for `concat(param, param)` — \
         the pack is not even a candidate"
    );
    assert!(!armed, "nothing has run yet");
    let _ = exe.run(&[("x", &x)]);
    let (_, armed_after_one) = exe.static_once_report();
    let _ = exe.run(&[("x", &x)]);
    let (_, armed_after_two) = exe.static_once_report();
    assert!(
        armed_after_one || armed_after_two,
        "{marked} steps were marked static-once but the skip never armed across \
         two runs — the fused weight pack is rebuilt on every run, which on a \
         decode graph is roughly half the DRAM traffic"
    );
}

#[test]
fn the_skip_covers_the_weight_packs_at_model_scale() {
    if device_missing() {
        return;
    }
    const H: usize = 1024;
    const KV: usize = 512;
    const FF: usize = 3072;
    let mut g = Graph::new("layer");
    let x = g.input("x", Shape::new(&[1, H], DType::F32));
    let q = g.param("q", Shape::new(&[H, H], DType::F32));
    let k = g.param("k", Shape::new(&[H, KV], DType::F32));
    let v = g.param("v", Shape::new(&[H, KV], DType::F32));
    let gate = g.param("gate", Shape::new(&[H, FF], DType::F32));
    let up = g.param("up", Shape::new(&[H, FF], DType::F32));
    let qkv = g.concat_(vec![q, k, v], 1);
    let a = g.matmul(x, qkv, Shape::new(&[1, H + 2 * KV], DType::F32));
    let gu = g.concat_(vec![gate, up], 1);
    let b = g.matmul(x, gu, Shape::new(&[1, 2 * FF], DType::F32));
    let head = g.narrow_(b, 1, 0, H + 2 * KV);
    let out = g.add(a, head);
    g.set_outputs(vec![out]);
    let mut exe = WgpuExecutable::compile(g);
    for (n, len) in [
        ("q", H * H),
        ("k", H * KV),
        ("v", H * KV),
        ("gate", H * FF),
        ("up", H * FF),
    ] {
        exe.set_param(n, &vec![0.001f32; len]);
    }
    let xs = vec![1.0f32; H];
    let (marked, _) = exe.static_once_report();
    assert!(marked > 0, "neither weight pack was marked static-once");
    let first = exe.run(&[("x", &xs)])[0].clone();
    let (_, armed) = exe.static_once_report();
    assert!(armed, "{marked} steps marked but the skip did not arm");
    let second = exe.run(&[("x", &xs)])[0].clone();
    assert_eq!(
        first, second,
        "output changed once the weight packs started being skipped"
    );
}

fn device_missing() -> bool {
    mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available())
}

#[test]
fn the_skip_scales_with_graph_depth() {
    if device_missing() {
        return;
    }
    const H: usize = 256;
    const FF: usize = 512;
    let build = |layers: usize| {
        let mut g = Graph::new("deep");
        let x = g.input("x", Shape::new(&[1, H], DType::F32));
        let mut cur = x;
        let mut names = Vec::new();
        for l in 0..layers {
            let (a, b) = (format!("a{l}"), format!("b{l}"));
            let pa = g.param(&a, Shape::new(&[H, FF], DType::F32));
            let pb = g.param(&b, Shape::new(&[H, FF], DType::F32));
            names.push((a, H * FF));
            names.push((b, H * FF));
            let pack = g.concat_(vec![pa, pb], 1);
            let m = g.matmul(cur, pack, Shape::new(&[1, 2 * FF], DType::F32));
            let n = g.narrow_(m, 1, 0, H);
            cur = g.add(cur, n);
        }
        g.set_outputs(vec![cur]);
        (g, names)
    };
    let mut counts = Vec::new();
    for layers in [1usize, 2, 8] {
        let (g, names) = build(layers);
        let mut exe = WgpuExecutable::compile(g);
        for (n, len) in &names {
            exe.set_param(n, &vec![0.001f32; *len]);
        }
        let xs = vec![1.0f32; H];
        let first = exe.run(&[("x", &xs)])[0].clone();
        let (marked, _armed) = exe.static_once_report();
        let second = exe.run(&[("x", &xs)])[0].clone();
        assert_eq!(
            first, second,
            "{layers} layers: output changed once packs were skipped"
        );
        counts.push((layers, marked));
    }
    let (_, one) = counts[0];
    assert!(one > 0, "even one layer marked nothing");
    for &(layers, marked) in &counts[1..] {
        assert!(
            marked >= one * layers,
            "{layers} layers marked only {marked} steps but one layer marked {one} — \
             packs are being liveness-reused at depth, so the skip is dead on real \
             models even though shallow guards pass"
        );
    }
}
