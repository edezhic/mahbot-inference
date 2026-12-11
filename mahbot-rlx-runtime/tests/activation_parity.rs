// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "cpu")]

use mahbot_rlx_ir::infer::GraphExt;
use mahbot_rlx_ir::op::{Activation, BinaryOp};
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};

mod common;

fn devices() -> Vec<Device> {
    #[allow(unused_mut)]
    let mut v = vec![Device::Cpu];
    #[cfg(feature = "gpu")]
    v.push(Device::Gpu);
    v
}

fn bf16(v: f32) -> f32 {
    let b = v.to_bits();
    if (b & 0x7f80_0000) == 0x7f80_0000 {
        return v;
    }
    f32::from_bits((b + (((b >> 16) & 1) + 0x7fff)) & 0xffff_0000)
}

const ACTS: [Activation; 11] = [
    Activation::Floor,
    Activation::Ceil,
    Activation::Sign,
    Activation::Softplus,
    Activation::Elu,
    Activation::Erf,
    Activation::HardSwish,
    Activation::HardSigmoid,
    Activation::Mish,
    Activation::Softsign,
    Activation::LogSigmoid,
];

fn erf_ref(x: f32) -> f32 {
    let s = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_8) * t - 0.284_496_74) * t
            + 0.254_829_6)
            * t)
            * (-x * x).exp();
    s * y
}

fn eval(x: f32, a: Activation) -> f32 {
    match a {
        Activation::Floor => x.floor(),
        Activation::Ceil => x.ceil(),
        Activation::Sign => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        Activation::Softplus => x.max(0.0) + (-(x.abs())).exp().ln_1p(),
        Activation::Elu => {
            if x > 0.0 {
                x
            } else {
                x.exp() - 1.0
            }
        }
        Activation::Erf => erf_ref(x),
        Activation::HardSwish => x * (x + 3.0).clamp(0.0, 6.0) / 6.0,
        Activation::HardSigmoid => (x / 6.0 + 0.5).clamp(0.0, 1.0),
        Activation::Mish => x * (x.max(0.0) + (-(x.abs())).exp().ln_1p()).tanh(),
        Activation::Softsign => x / (1.0 + x.abs()),
        Activation::LogSigmoid => x.min(0.0) - (-(x.abs())).exp().ln_1p(),
        _ => unreachable!(),
    }
}

fn run_act(device: Device, a: Activation, chained: bool, x: &[f32]) -> Vec<f32> {
    let mut g = Graph::new("act");
    let dims = [x.len()];
    let inp = g.input("x", Shape::new(&dims, DType::F32));
    let s = Shape::new(&dims, DType::F32);
    let y = g.add_node(Op::Activation(a), vec![inp], s.clone());
    let out = if chained {
        let two = g.add_node(
            Op::Constant {
                data: 2.0f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], DType::F32),
        );
        g.add_node(Op::Binary(BinaryOp::Mul), vec![y, two], s)
    } else {
        y
    };
    g.set_outputs(vec![out]);
    Session::new(device)
        .compile(g)
        .run(&[("x", x)])
        .pop()
        .unwrap()
}

fn xs() -> Vec<f32> {
    vec![-2.6, -1.0, -0.4, 0.0, 0.4, 1.0, 2.6, 3.9, -3.3, 0.7]
}

#[cfg(feature = "gpu")]
fn one_activation(act: Activation, x: &[f32]) -> Graph {
    let mut g = Graph::new("vmath_act_parity");
    let shape = Shape::new(&[x.len()], DType::F32);
    let i = g.input("x", shape.clone());
    let y = g.activation(act, i, shape);
    g.set_outputs(vec![y]);
    g
}

#[test]
fn activation_batch_cpu_matches_reference() {
    let _gpu = common::serialize_gpu();
    let x = xs();
    for a in ACTS {
        let want: Vec<f32> = x.iter().map(|&v| eval(v, a)).collect();
        let got = run_act(Device::Cpu, a, false, &x);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-5, "{a:?}[{i}]: got {g} want {w}");
        }
        let want2: Vec<f32> = want.iter().map(|v| v * 2.0).collect();
        let got2 = run_act(Device::Cpu, a, true, &x);
        for (i, (g, w)) in got2.iter().zip(&want2).enumerate() {
            assert!(
                (g - w).abs() <= 1e-5,
                "{a:?} chained[{i}]: got {g} want {w}"
            );
        }
    }
}

#[test]
#[cfg(feature = "gpu")]
fn activation_batch_wgpu_matches_cpu() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }
    let x = xs();
    for a in ACTS {
        for chained in [false, true] {
            let tol = match a {
                Activation::Floor | Activation::Ceil | Activation::Sign => 0.0,
                _ => 1e-4,
            };
            let got = run_act(Device::Gpu, a, chained, &x);
            let want = run_act(Device::Cpu, a, chained, &x);
            assert_eq!(got.len(), want.len());
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= tol * (1.0 + w.abs()),
                    "wgpu {a:?} chained={chained} [{i}]: got {g} want {w}"
                );
            }
        }
    }
}

#[test]
#[cfg(feature = "gpu")]
fn vmath_unaries_match_cpu_on_wgpu() {
    let Some(_gpu) = common::serialize_gpu() else {
        return;
    };
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }
    let mut s = 0x1234_5678_u32;
    let mut x: Vec<f32> = (0..1 << 16)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            f32::from_bits((s & 0x007f_ffff) | ((s >> 9) % 200 + 27) << 23)
        })
        .collect();
    x.extend([0.0, f32::INFINITY, 1.0, 4.0, 9.0, 0.25, 1e-30, 3.0e38]);

    let run = |d: Device, act: Activation| {
        Session::new(d)
            .compile(one_activation(act, &x))
            .run(&[("x", &x)])
            .remove(0)
    };
    for act in [Activation::Sqrt, Activation::Rsqrt] {
        let (gpu, cpu) = (run(Device::Gpu, act), run(Device::Cpu, act));
        let bad: Vec<String> = (0..x.len())
            .filter(|&i| gpu[i].to_bits() != cpu[i].to_bits())
            .map(|i| format!("{act:?}({:e}) = cpu {:e} wgpu {:e}", x[i], cpu[i], gpu[i]))
            .collect();
        assert!(
            bad.is_empty(),
            "{} of {} differ, e.g. {:?}",
            bad.len(),
            x.len(),
            &bad[..bad.len().min(6)]
        );
    }

    let recip: [f32; 8] = [-4.0, -2.0, -0.5, -0.25, 0.25, 0.5, 2.0, 4.0];
    let graph = |act: Activation| {
        let mut g = Graph::new("recip");
        let shape = Shape::new(&[8], DType::F32);
        let i = g.input("x", shape.clone());
        let y = g.activation(act, i, shape);
        g.set_outputs(vec![y]);
        g
    };
    let run = |d: Device| {
        Session::new(d)
            .compile(graph(Activation::Recip))
            .run(&[("x", &recip)])[0]
            .clone()
    };
    let (gpu, cpu) = (run(Device::Gpu), run(Device::Cpu));
    for (i, (got, want)) in gpu.iter().zip(cpu).enumerate() {
        assert!(
            (got - want).abs() <= 1e-5,
            "Recip[{i}]: got {got}, want {want}"
        );
    }
}

#[test]
fn consumed_bf16_activation_tracks_f32() {
    let _gpu = common::serialize_gpu();
    let n = 64usize;
    let f = DType::F32;
    let mut g = Graph::new("consume");
    let x = g.input("x", Shape::new(&[n], f));
    let xb = g.cast(x, DType::BF16);
    let act = g.activation(Activation::Relu, xb, Shape::new(&[n], DType::BF16));
    let back = g.cast(act, DType::F32);
    g.set_outputs(vec![back]);

    let xv: Vec<f32> = (0..n).map(|i| 1.0 + (i as f32) * 0.0013717).collect();
    for d in devices() {
        let mut s = Session::new(d).compile(g.clone());
        let got = s.run(&[("x", &xv[..])])[0].clone();
        assert!(got.iter().all(|v| v.is_finite()), "{d:?}: non-finite");
        let err = xv
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(err < 0.01, "{d:?}: bf16 activation diverged by {err}");
    }
}

#[test]
fn matmul_over_bf16_activations_matches_f32() {
    let _gpu = common::serialize_gpu();
    let (m, k, n) = (64usize, 16usize, 24usize);
    let f = DType::F32;
    let mut g = Graph::new("mm");
    let x = g.input("x", Shape::new(&[m, k], f));
    let w = g.param("w", Shape::new(&[k, n], f));
    let xb = g.cast(x, DType::BF16);
    let wb = g.cast(w, DType::BF16);
    let mm = g.matmul(xb, wb, Shape::new(&[m, n], DType::BF16));
    let out = g.cast(mm, DType::F32);
    g.set_outputs(vec![out]);

    let xv: Vec<f32> = (0..m * k).map(|i| 0.01 * ((i % 7) as f32 - 3.0)).collect();
    let wv: Vec<f32> = (0..k * n).map(|i| 0.02 * ((i % 5) as f32 - 2.0)).collect();
    let mut want = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0f32;
            for t in 0..k {
                acc += bf16(xv[i * k + t]) * bf16(wv[t * n + j]);
            }
            want[i * n + j] = acc;
        }
    }
    for d in devices() {
        let mut s = Session::new(d).compile(g.clone());
        s.set_param("w", &wv);
        let got = s.run(&[("x", &xv[..])])[0].clone();
        assert!(
            got.iter().all(|v| v.is_finite()),
            "{d:?}: non-finite matmul"
        );
        let err = want
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(err < 2e-3, "{d:?}: bf16 matmul off by {err}");
    }
}

#[test]
fn cast_round_trip_through_a_bf16_activation_rounds_rather_than_repacks() {
    let f = DType::F32;
    let mut g = Graph::new("t");
    let x = g.input("x", Shape::new(&[4], f));
    let b = g.cast(x, DType::BF16);
    let y = g.cast(b, f);
    g.set_outputs(vec![y]);

    let xv = [1.0f32, 2.0, 3.0, 4.0];
    let mut c = Session::new(Device::Cpu).compile(g);
    let out = c.run(&[("x", &xv[..])]);
    assert_eq!(
        out[0], xv,
        "these values are exactly representable in bf16, so the round trip must be the identity; got {:?}",
        out[0]
    );

    let mut g2 = Graph::new("t2");
    let x2 = g2.input("x", Shape::new(&[1], f));
    let b2 = g2.cast(x2, DType::BF16);
    let z = g2.input("z", Shape::new(&[1], DType::BF16));
    let sum = g2.add(b2, z);
    let y2 = g2.cast(sum, f);
    g2.set_outputs(vec![y2]);
    let mut c2 = Session::new(Device::Cpu).compile(g2);
    let v = [1.234_567_9f32];
    let zero = [0.0f32];
    let got = c2.run(&[("x", &v[..]), ("z", &zero[..])])[0][0];
    let want = half::bf16::from_f32(v[0]).to_f32();
    assert!(
        got.is_finite(),
        "adding through a bf16 activation produced {got}"
    );
    assert!(
        (got - want).abs() <= 1e-3,
        "expected the bf16-rounded value {want} (or close), got {got}"
    );
    assert!(
        (got - v[0]).abs() < 0.01,
        "value was corrupted, not rounded: {got} vs {}",
        v[0]
    );
}

#[test]
fn bf16_param_weights_still_use_the_packed_path() {
    let f = DType::F32;
    let (m, k, n) = (1usize, 4, 4);
    let mut g = Graph::new("t");
    let x = g.input("x", Shape::new(&[m, k], f));
    let w = g.param("w", Shape::new(&[k, n], DType::BF16));
    let y = g.matmul(x, w, Shape::new(&[m, n], f));
    g.set_outputs(vec![y]);

    let xv = [1.0f32, 2.0, 3.0, 4.0];
    let wv: Vec<f32> = (0..k * n).map(|i| 0.25 * (i % 5) as f32).collect();
    let mut c = Session::new(Device::Cpu).compile(g);
    c.set_param("w", &wv);
    let out = c.run(&[("x", &xv[..])]);
    assert!(out[0].iter().all(|v| v.is_finite()), "{:?}", out[0]);
    for j in 0..n {
        let want: f32 = (0..k).map(|p| xv[p] * wv[p * n + j]).sum();
        assert!(
            (out[0][j] - want).abs() <= 1e-2 * want.abs().max(1.0),
            "col {j}: got {}, want {want}",
            out[0][j]
        );
    }
}
