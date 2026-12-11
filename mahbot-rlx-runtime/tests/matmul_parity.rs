// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "cpu")]

#[cfg(feature = "gpu")]
use mahbot_rlx_ir::op::Activation;
use mahbot_rlx_ir::op::BinaryOp;
use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};

mod common;

const QK_K: usize = 256;

fn sh(d: &[usize]) -> Shape {
    Shape::new(d, DType::F32)
}

#[cfg(feature = "gpu")]
fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 7919 + seed * 104729) % 1000) as f32) / 1000.0 - 0.5)
        .collect()
}

#[cfg(feature = "gpu")]
fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

#[cfg(feature = "gpu")]
fn compare(g: Graph, feeds: &[(&str, Vec<f32>)]) {
    let f: Vec<(&str, &[f32])> = feeds.iter().map(|(n, d)| (*n, d.as_slice())).collect();
    let want = Session::new(Device::Cpu).compile(g.clone()).run(&f);
    let got = Session::new(Device::Gpu).compile(g).run(&f);
    for (o, (a, b)) in want.iter().zip(&got).enumerate() {
        assert_eq!(a.len(), b.len(), "output {o} length");
        let d = max_abs(a, b);
        assert!(d < 1e-4, "output {o}: max |cpu - wgpu| = {d}");
    }
}

#[cfg(feature = "gpu")]
fn gpu_present() -> bool {
    !common::skip_unless_available(Device::Gpu, "wgpu")
}

#[test]
#[cfg(feature = "gpu")]
fn gemv_rows_batches_and_epilogue_match_cpu() {
    let _gpu = common::serialize_gpu();
    if !gpu_present() {
        return;
    }
    for m in 1..=4usize {
        for (k, n) in [(37usize, 70usize), (256, 33), (1024, 1)] {
            let mut g = Graph::new("gemv");
            let x = g.input("x", sh(&[m, k]));
            let w = g.input("w", sh(&[k, n]));
            let y = g.matmul(x, w, sh(&[m, n]));
            g.set_outputs(vec![y]);
            compare(g, &[("x", data(m * k, 1)), ("w", data(k * n, 2))]);
        }
    }

    let (b, m, k, n) = (3usize, 2usize, 45usize, 40usize);
    let mut g = Graph::new("gemv_batched");
    let x = g.input("x", sh(&[b, m, k]));
    let w = g.input("w", sh(&[b, k, n]));
    let y = g.matmul(x, w, sh(&[b, m, n]));
    g.set_outputs(vec![y]);
    compare(g, &[("x", data(b * m * k, 3)), ("w", data(b * k * n, 4))]);
    let mut g = Graph::new("gemv_broadcast");
    let x = g.input("x", sh(&[b, m, k]));
    let w = g.input("w", sh(&[k, n]));
    let y = g.matmul(x, w, sh(&[b, m, n]));
    g.set_outputs(vec![y]);
    compare(g, &[("x", data(b * m * k, 5)), ("w", data(k * n, 6))]);

    let (m, k, n) = (1usize, 300usize, 129usize);
    let mut g = Graph::new("gemv_bias_act");
    let x = g.input("x", sh(&[m, k]));
    let w = g.param("w", sh(&[k, n]));
    let bias = g.param("b", sh(&[n]));
    let y = g.matmul(x, w, sh(&[m, n]));
    let y = g.binary(BinaryOp::Add, y, bias, sh(&[m, n]));
    let y = g.activation(Activation::Silu, y, sh(&[m, n]));
    g.set_outputs(vec![y]);
    let (wd, bd) = (data(k * n, 7), data(n, 8));
    let xs = data(m * k, 9);
    let mut cpu = Session::new(Device::Cpu).compile(g.clone());
    let mut gpu = Session::new(Device::Gpu).compile(g);
    for c in [&mut cpu, &mut gpu] {
        c.set_param("w", &wd);
        c.set_param("b", &bd);
    }
    let (a, b) = (cpu.run(&[("x", &xs)]), gpu.run(&[("x", &xs)]));
    let d = max_abs(&a[0], &b[0]);
    assert!(d < 1e-4, "max |cpu - wgpu| = {d}");
}

#[test]
#[cfg(feature = "gpu")]
fn gguf_block_gemv_matches_the_dequant_reference() {
    let _gpu = common::serialize_gpu();
    if !gpu_present() {
        return;
    }
    use mahbot_rlx_gguf::GgmlType;
    let schemes: [(QuantScheme, GgmlType, usize, usize, &[usize]); 10] = [
        (QuantScheme::GgufQ4K, GgmlType::Q4K, 256, 144, &[0, 2]),
        (QuantScheme::GgufQ5K, GgmlType::Q5K, 256, 176, &[0, 2]),
        (QuantScheme::GgufQ6K, GgmlType::Q6K, 256, 210, &[208]),
        (QuantScheme::GgufQ8_0, GgmlType::Q8_0, 32, 34, &[0]),
        (QuantScheme::GgufQ4_0, GgmlType::Q4_0, 32, 18, &[0]),
        (QuantScheme::GgufQ4_1, GgmlType::Q4_1, 32, 20, &[0, 2]),
        (QuantScheme::GgufQ5_0, GgmlType::Q5_0, 32, 22, &[0]),
        (QuantScheme::GgufQ5_1, GgmlType::Q5_1, 32, 24, &[0, 2]),
        (QuantScheme::GgufIQ4NL, GgmlType::IQ4NL, 32, 18, &[0]),
        (QuantScheme::GgufIQ4XS, GgmlType::IQ4XS, 256, 136, &[0]),
    ];
    for (scheme, ty, be, bb, scale_at) in schemes {
        for (m, k, n) in [(1usize, 512usize, 37usize), (3, 1024, 70), (11, 512, 37)] {
            let blocks = n * k / be;
            let mut w = vec![0u8; blocks * bb];
            for (i, b) in w.iter_mut().enumerate() {
                *b = ((i * 7919 + 13) % 256) as u8;
            }
            for blk in 0..blocks {
                for &at in scale_at {
                    let h: u16 = 0x211e | (((blk & 1) as u16) << 15);
                    w[blk * bb + at..blk * bb + at + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
            let x = data(m * k, 21);
            let wf = mahbot_rlx_gguf::dequant_typed(ty, &w, n * k, "w").expect("dequant");
            let want: Vec<f32> = (0..m * n)
                .map(|o| {
                    let (r, j) = (o / n, o % n);
                    (0..k)
                        .map(|i| f64::from(x[r * k + i]) * f64::from(wf[j * k + i]))
                        .sum::<f64>() as f32
                })
                .collect();
            let mut g = Graph::new("gguf_gemv");
            let xi = g.input("x", sh(&[m, k]));
            let wi = g.param("w", Shape::new(&[w.len()], DType::U8));
            let y = g.add_node(Op::DequantMatMul { scheme }, vec![xi, wi], sh(&[m, n]));
            g.set_outputs(vec![y]);
            let scale = want.iter().fold(1f32, |a, v| a.max(v.abs()));
            let mut c = Session::new(Device::Gpu).compile(g);
            c.set_param_typed("w", &w, DType::U8);
            let got = c.run(&[("x", &x)]).remove(0);
            let d = max_abs(&want, &got);
            assert!(
                d <= 1e-5 * scale,
                "{scheme:?} m={m} k={k} n={n}: max |ref - wgpu| = {d} (scale {scale})"
            );
        }
    }
}

#[test]
fn dequant_matmul_q8k_uses_the_right_layout_for_n_gt_1() {
    let _gpu = common::serialize_gpu();
    let (k, n, m) = (256usize, 4usize, 2usize);
    let mut packed = Vec::with_capacity(n * 292);
    for j in 0..n {
        packed.extend_from_slice(&1.0f32.to_le_bytes());
        for i in 0..QK_K {
            let q = ((j as i32 * 1000) + (i as i32 - 128)).clamp(-128, 127) as i8;
            packed.push(q as u8);
        }
        for _ in 0..(QK_K / 16) {
            packed.extend_from_slice(&0i16.to_le_bytes());
        }
    }
    let w_ref = mahbot_rlx_gguf::dequant_q8_k(&packed, k * n).unwrap();
    let x: Vec<f32> = (0..(m * k)).map(|i| 0.01 * (i as f32 + 1.0)).collect();
    let mut expected = vec![0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            expected[r * n + c] = (0..k).map(|i| x[r * k + i] * w_ref[c * k + i]).sum();
        }
    }
    let mut g = Graph::new("q8k_layout");
    let x_in = g.input("x", sh(&[m, k]));
    let w_packed = g.param("w_packed", Shape::new(&[packed.len()], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8K,
        },
        vec![x_in, w_packed],
        sh(&[m, n]),
    );
    g.set_outputs(vec![y]);
    let mut compiled = Session::new(Device::Cpu).compile(g);
    compiled.set_param_typed("w_packed", &packed, DType::U8);
    let actual = compiled.run(&[("x", x.as_slice())]).remove(0);
    assert_eq!(actual.len(), expected.len());
    for i in 0..actual.len() {
        let rel = (actual[i] - expected[i]).abs() / expected[i].abs().max(1.0);
        assert!(
            rel < 1e-4,
            "layout regression at {i}: got {} expected {} (rel {rel:.2e})",
            actual[i],
            expected[i]
        );
    }
}

#[test]
#[cfg(feature = "gpu")]
fn gguf_weight_buffer_shared_between_executables() {
    let _gpu = common::serialize_gpu();
    if !gpu_present() {
        return;
    }
    let (k, n) = (512usize, 37usize);
    let blocks = n * k / 256;
    let weights = |seed: usize| {
        let mut w = vec![0u8; blocks * 144];
        for (i, b) in w.iter_mut().enumerate() {
            *b = ((i * 7919 + 13 + seed) % 256) as u8;
        }
        for blk in 0..blocks {
            for at in [0, 2] {
                let h: u16 = 0x211e | (((blk & 1) as u16) << 15);
                w[blk * 144 + at..blk * 144 + at + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        w
    };
    let graph = |m: usize| {
        let mut g = Graph::new("gguf_shared");
        let xi = g.input("x", sh(&[m, k]));
        let wi = g.param("w", Shape::new(&[blocks * 144], DType::U8));
        let bi = g.param("b", sh(&[n]));
        let y = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![xi, wi],
            sh(&[m, n]),
        );
        let z = g.binary(BinaryOp::Add, y, bi, sh(&[m, n]));
        g.set_outputs(vec![z]);
        g
    };
    let (w, w_other) = (weights(0), weights(1));
    let bias = data(n, 5);
    let run_own = |m: usize, w: &[u8], x: &[f32]| {
        let mut c = Session::new(Device::Gpu).compile(graph(m));
        c.set_param_typed("w", w, DType::U8);
        c.set_param("b", &bias);
        c.run(&[("x", x)]).remove(0)
    };
    let (x1, x3) = (data(k, 21), data(3 * k, 22));
    let want1 = run_own(1, &w, &x1);
    let want3 = run_own(3, &w, &x3);

    let mut first = Session::new(Device::Gpu).compile(graph(1));
    first.set_param_typed("w", &w, DType::U8);
    first.set_param("b", &bias);
    let mut second = Session::new(Device::Gpu).compile(graph(3));
    second.set_param("b", &bias);
    assert!(
        second.share_params_from(&first),
        "same layout: should share"
    );
    assert_eq!(second.run(&[("x", &x3)]).remove(0), want3);

    let mut other = Session::new(Device::Gpu).compile(graph(1));
    other.set_param_typed("w", &w_other, DType::U8);
    other.set_param("b", &bias);
    let other_out = other.run(&[("x", &x1)]).remove(0);
    assert_ne!(other_out, want1, "different weights should differ");
    assert_eq!(first.run(&[("x", &x1)]).remove(0), want1);
    assert_eq!(second.run(&[("x", &x3)]).remove(0), want3);

    let mut g = Graph::new("gguf_other_layout");
    let xi = g.input("x", sh(&[1, k]));
    let wi = g.param("w", Shape::new(&[18 * k / 256 * 144], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ4K,
        },
        vec![xi, wi],
        sh(&[1, 18]),
    );
    g.set_outputs(vec![y]);
    let mut odd = Session::new(Device::Gpu).compile(g);
    assert!(
        !odd.share_params_from(&first),
        "different layout: must not share"
    );
}

const M: usize = 96;
const K: usize = 64;
const N: usize = 32;

fn ramp(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((((i * 37 + seed * 13) % 91) as f32) - 45.0) / 91.0)
        .collect()
}

fn fold_graph(extra_reader: bool) -> Graph {
    let mut g = Graph::new("mm_fold");
    let a = g.param("a", Shape::new(&[M, K], DType::F32));
    let grad = g.input("g", Shape::new(&[M, N], DType::F32));
    let at = g.add_node(
        Op::Transpose { perm: vec![1, 0] },
        vec![a],
        Shape::new(&[K, M], DType::F32),
    );
    let y = g.add_node(Op::MatMul, vec![at, grad], Shape::new(&[K, N], DType::F32));
    let mut outs = vec![y];
    if extra_reader {
        outs.push(g.add_node(
            Op::Binary(BinaryOp::Add),
            vec![at, at],
            Shape::new(&[K, M], DType::F32),
        ));
    }
    g.set_outputs(outs);
    g
}

fn fold_run(extra_reader: bool, a: &[f32], grad: &[f32]) -> Vec<f32> {
    let mut c = Session::new(Device::Cpu).compile(fold_graph(extra_reader));
    c.set_param("a", a);
    c.run(&[("g", grad)]).into_iter().next().unwrap()
}

#[test]
fn a_folded_operand_transpose_gives_the_same_answer() {
    let a = ramp(M * K, 1);
    let grad = ramp(M * N, 2);
    let mut want = vec![0f32; K * N];
    for k in 0..K {
        for n in 0..N {
            let mut acc = 0f64;
            for m in 0..M {
                acc += a[m * K + k] as f64 * grad[m * N + n] as f64;
            }
            want[k * N + n] = acc as f32;
        }
    }
    let err = |v: &[f32]| -> f32 {
        v.iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs() / w.abs().max(1e-3))
            .fold(0.0f32, f32::max)
    };
    for extra in [false, true] {
        let got = fold_run(extra, &a, &grad);
        assert!(
            err(&got) < 1e-4,
            "extra_reader={extra} rel err {}",
            err(&got)
        );
    }
}

#[test]
fn a_folded_operand_transpose_reserves_no_arena() {
    let plan =
        |extra| mahbot_rlx_compile::plan_memory_native_in_order(&fold_graph(extra), 64).arena_size;
    let a_bytes = M * K * 4;
    let needed = a_bytes + M * N * 4 + K * N * 4;
    let folded = plan(false);
    assert!(
        folded < needed + a_bytes / 2,
        "folded plan {folded} should be near {needed}"
    );
    assert!(
        plan(true) >= folded + a_bytes,
        "the materialized transpose must be planned its own buffer"
    );
}
