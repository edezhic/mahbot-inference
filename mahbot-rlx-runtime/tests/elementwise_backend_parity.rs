// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Data-driven cross-backend parity for the standalone elementwise kernels —
//! the **runtime counterpart** to the canonical opcode tables in
//! `mahbot_rlx_ir::opcodes`.
//!
//! Instead of one hand-written parity test per op with a `macro_rules!` arm per
//! backend (the old pattern, where "supported but never actually parity-tested
//! on backend X" was structurally easy — that's how the silent NeoX-rotate /
//! attention-mask / Compare-broadcast bugs survived), this fans a single table
//! out automatically:
//!
//! * **Forward parity** — every [`Activation`], [`BinaryOp`] and [`CmpOp`]
//!   variant (`*::ALL`) is run on the CPU oracle and on *every backend that is
//!   both compiled in and reports it can run the graph* (`supports_graph`), and
//!   the outputs are compared. Adding a variant to any of those enums extends
//!   the sweep with zero new code — and if a backend's kernel switch ever
//!   disagrees with the canonical opcode id (an off-by-one, a Round/Recip swap,
//!   a copy-paste from the wrong scheme), the wrong *function* is computed and
//!   the parity error jumps to O(1), failing here.
//! * **Broadcast operand shapes** — the operand shapes `LegalizeBroadcast`
//!   rewrites before lowering, in both the input and the parameter route.
//!   Whether a `[1,C,1]` operand reaches the kernel as a materialised `Expand`
//!   or is read through its `(i/rep)%len` stride depends on the backend (and,
//!   on wgpu, on the peel), so the values must not depend on which happened.
//!
//! Run the fan-out against the wgpu backend with
//! `cargo test -p mahbot-rlx-runtime --features hand-run,cpu,gpu --test
//! elementwise_backend_parity`. With only
//! the default `cpu` feature, the CPU-oracle self-checks still run; the
//! cross-backend loops simply find no extra backends and no-op.

#![cfg(feature = "cpu")]
#![allow(clippy::needless_range_loop)]

use mahbot_rlx_ir::op::{Activation, BinaryOp, CmpOp};
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session, is_available, supports_graph};

mod common;

const N: usize = 64;

/// Backends compiled into this build that are actually present on the box.
/// Each push is `#[cfg]`-gated on its backend feature so we never name a
/// `Device` variant that wasn't built, then filtered by live `is_available`.
#[allow(clippy::vec_init_then_push)]
fn available_backends() -> Vec<Device> {
    let mut v: Vec<Device> = Vec::new();
    #[cfg(feature = "gpu")]
    v.push(Device::Gpu);
    v.retain(|&d| is_available(d));
    v
}

/// Compile `g` on `device`, stage `params` on it, and run `inputs` once.
fn run_with(
    device: Device,
    g: &Graph,
    inputs: &[(&str, &[f32])],
    params: &[(&str, &[f32])],
) -> Vec<f32> {
    // Serialize device use across this binary's test threads. Without it,
    // parallel runs intermittently returned garbage (worst_rel=1.0, ~1 run in 6)
    // while `--test-threads=1` was always clean — the adapter is not safe to
    // init/teardown concurrently, which is what `GpuTestGuard` is for. This
    // file never took it.
    let _guard = common::GpuTestGuard::acquire(device);
    let mut c = Session::new(device).compile(g.clone());
    for &(name, data) in params {
        c.set_param(name, data);
    }
    c.run(inputs).pop().expect("graph produced no output")
}

/// [`run_with`] with nothing staged.
fn run(device: Device, g: &Graph, inputs: &[(&str, &[f32])]) -> Vec<f32> {
    run_with(device, g, inputs, &[])
}

/// The device-side finiteness rule `worst_rel` does not carry: it folds with
/// `f32::max`, so an all-NaN output would compare as a small number.
fn assert_finite(got: &[f32], what: &str) {
    let nan = got.iter().filter(|v| v.is_nan()).count();
    let inf = got.iter().filter(|v| v.is_infinite()).count();
    assert_eq!(
        (nan, inf),
        (0, 0),
        "{what}: non-finite device output (NaN={nan}, +inf/−inf={inf})"
    );
}

/// Worst per-element error, absolute below unit magnitude and relative above —
/// tolerant enough to survive f32 transcendental-intrinsic differences across
/// vendors, tight enough that a wrong opcode (a different function entirely)
/// blows straight past it.
fn worst_rel(cpu: &[f32], got: &[f32]) -> f32 {
    assert_eq!(cpu.len(), got.len(), "length mismatch");
    cpu.iter()
        .zip(got)
        .map(|(c, g)| (c - g).abs() / c.abs().max(1.0))
        .fold(0.0, f32::max)
}

const PARITY_TOL: f32 = 5e-3;

// ── Forward parity ──────────────────────────────────────────────────────────

fn activation_graph(act: Activation) -> Graph {
    let mut g = Graph::new("act");
    let x = g.input("x", Shape::new(&[N], DType::F32));
    let y = g.activation(act, x, Shape::new(&[N], DType::F32));
    g.set_outputs(vec![y]);
    g
}

/// Domain-safe input for a forward activation (positive for log/sqrt/rsqrt,
/// away from 0 for recip, gentle range for tan).
fn activation_input(act: Activation) -> Vec<f32> {
    let base: Vec<f32> = (0..N)
        .map(|i| -2.0 + 4.0 * (i as f32) / (N as f32 - 1.0))
        .collect();
    match act {
        Activation::Log | Activation::Sqrt | Activation::Rsqrt => {
            base.iter().map(|v| v.abs() + 0.5).collect()
        }
        Activation::Recip => base
            .iter()
            .map(|v| if v.abs() < 0.3 { 0.6 } else { *v })
            .collect(),
        Activation::Tan => base.iter().map(|v| v * 0.5).collect(),
        _ => base,
    }
}

#[test]
fn activation_forward_parity() {
    let backends = available_backends();
    eprintln!("activation parity over backends: {backends:?}");
    for &act in &Activation::ALL {
        let g = activation_graph(act);
        let x = activation_input(act);
        let cpu = run(Device::Cpu, &g, &[("x", &x)]);
        assert!(
            cpu.iter().all(|v| v.is_finite()),
            "CPU oracle for {act:?} produced non-finite output"
        );
        for &dev in &backends {
            if !supports_graph(dev, &g) {
                eprintln!("skip {act:?} on {dev:?} (unsupported)");
                continue;
            }
            let got = run(dev, &g, &[("x", &x)]);
            let err = worst_rel(&cpu, &got);
            assert!(
                err < PARITY_TOL,
                "activation {act:?} on {dev:?}: worst_rel={err:.3e} \
                 (opcode/kernel mismatch?)"
            );
        }
    }
}

fn binary_graph(op: BinaryOp) -> Graph {
    let mut g = Graph::new("bin");
    let a = g.input("a", Shape::new(&[N], DType::F32));
    let b = g.input("b", Shape::new(&[N], DType::F32));
    let y = g.binary(op, a, b, Shape::new(&[N], DType::F32));
    g.set_outputs(vec![y]);
    g
}

/// Domain-safe operands for a binary op. Bitwise/shift ops act on
/// integer-valued operands; pow needs a positive base; div/mod need a nonzero
/// divisor.
fn binary_inputs(op: BinaryOp) -> (Vec<f32>, Vec<f32>) {
    let a: Vec<f32> = (0..N)
        .map(|i| (i as f32 * 0.19).sin() * 2.0 + 0.05)
        .collect();
    let b: Vec<f32> = (0..N)
        .map(|i| (i as f32 * 0.11).cos() * 2.0 + 0.05)
        .collect();
    match op {
        BinaryOp::Pow => (
            a.iter().map(|v| v.abs() + 0.2).collect(),
            b.iter().map(|v| v * 0.5).collect(),
        ),
        BinaryOp::Div | BinaryOp::Mod => (
            a,
            b.iter()
                .map(|v| if v.abs() < 0.5 { 0.9 } else { *v })
                .collect(),
        ),
        BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => (
            (0..N).map(|i| (i % 13) as f32).collect(),
            (0..N).map(|i| (i % 7) as f32).collect(),
        ),
        BinaryOp::Shl | BinaryOp::Shr => (
            (0..N).map(|i| (i % 17) as f32).collect(),
            (0..N).map(|i| (i % 4) as f32).collect(),
        ),
        _ => (a, b),
    }
}

/// Regression for the negative-base `pow` drift the mahbot_rlxsl single source fixed:
/// `(-x)^k` for integer `k` must be signed/real on every backend (WGSL/GLSL/MSL
/// `pow()` returns NaN for a negative base, so the emitter now sign-corrects it).
/// Integer exponents keep the result finite, matching Rust `powf` on CPU.
#[test]
fn binary_pow_negative_base_matches_cpu() {
    let backends = available_backends();
    let g = binary_graph(BinaryOp::Pow);
    let a: Vec<f32> = (0..N).map(|i| -1.0 - (i % 5) as f32 * 0.5).collect(); // all negative
    let b: Vec<f32> = (0..N).map(|i| (i % 4) as f32).collect(); // exponents 0,1,2,3
    let cpu = run(Device::Cpu, &g, &[("a", &a), ("b", &b)]);
    assert!(
        cpu.iter().all(|v| v.is_finite()),
        "CPU pow neg-base oracle not finite"
    );
    for &dev in &backends {
        if !supports_graph(dev, &g) {
            continue;
        }
        let got = run(dev, &g, &[("a", &a), ("b", &b)]);
        let err = worst_rel(&cpu, &got);
        assert!(
            err < PARITY_TOL,
            "pow neg-base on {dev:?}: worst_rel={err:.3e} (bare GPU pow NaNs on negative base?)"
        );
    }
}

#[test]
fn binary_forward_parity() {
    let backends = available_backends();
    for &op in &BinaryOp::ALL {
        let g = binary_graph(op);
        let (a, b) = binary_inputs(op);
        let cpu = run(Device::Cpu, &g, &[("a", &a), ("b", &b)]);
        assert!(
            cpu.iter().all(|v| v.is_finite()),
            "CPU oracle for {op:?} produced non-finite output"
        );
        for &dev in &backends {
            if !supports_graph(dev, &g) {
                eprintln!("skip {op:?} on {dev:?} (unsupported)");
                continue;
            }
            let got = run(dev, &g, &[("a", &a), ("b", &b)]);
            let err = worst_rel(&cpu, &got);
            assert!(
                err < PARITY_TOL,
                "binary {op:?} on {dev:?}: worst_rel={err:.3e} (opcode/kernel mismatch?)"
            );
        }
    }
}

fn compare_graph(op: CmpOp) -> Graph {
    let mut g = Graph::new("cmp");
    let a = g.input("a", Shape::new(&[N], DType::F32));
    let b = g.input("b", Shape::new(&[N], DType::F32));
    let mask = g.add_node(Op::Compare(op), vec![a, b], Shape::new(&[N], DType::Bool));
    // Cast bool→f32 so the result reads back as a clean 0/1 vector (matches the
    // `Compare → Cast(F32)` pattern the backends already rely on).
    let y = g.add_node(
        Op::Cast { to: DType::F32 },
        vec![mask],
        Shape::new(&[N], DType::F32),
    );
    g.set_outputs(vec![y]);
    g
}

#[test]
fn compare_forward_parity() {
    let backends = available_backends();
    // Overlapping ranges so every predicate yields a mix of 0/1 (and some exact
    // equalities for Eq/Ne).
    let a: Vec<f32> = (0..N).map(|i| (i % 5) as f32 - 2.0).collect();
    let b: Vec<f32> = (0..N).map(|i| (i % 4) as f32 - 2.0).collect();
    for &op in &CmpOp::ALL {
        let g = compare_graph(op);
        let cpu = run(Device::Cpu, &g, &[("a", &a), ("b", &b)]);
        for &dev in &backends {
            if !supports_graph(dev, &g) {
                eprintln!("skip {op:?} on {dev:?} (unsupported)");
                continue;
            }
            let got = run(dev, &g, &[("a", &a), ("b", &b)]);
            let err = worst_rel(&cpu, &got);
            assert!(
                err < PARITY_TOL,
                "compare {op:?} on {dev:?}: worst_rel={err:.3e} (wrong predicate?)"
            );
        }
    }
}

/// The warm-tier codegen manifest (`mahbot_rlxsl`) defines each activation's
/// scalar math once. This checks that its interpreter matches the trusted CPU
/// activation kernel for every variant — closing the loop with the GPU parity
/// above: manifest == CPU (here) and generated-GPU == CPU (parity), so the
/// generated GPU kernels are validated transitively. Runs GPU-free.
#[test]
fn kernel_dsl_matches_cpu_activation_oracle() {
    for &act in &Activation::ALL {
        let g = activation_graph(act);
        let x = activation_input(act);
        let cpu = run(Device::Cpu, &g, &[("x", &x)]);
        for (i, &xi) in x.iter().enumerate() {
            let dsl = mahbot_rlxsl::eval_activation(act, xi);
            let c = cpu[i];
            let err = (dsl - c).abs() / c.abs().max(1.0);
            assert!(
                err < 5e-3,
                "{act:?} at x={xi}: manifest={dsl} cpu_kernel={c} err={err:e}"
            );
        }
    }
}

// ── Broadcast operand shapes ────────────────────────────────────────────────

// The runtime path legalises `Op::Binary` broadcasts before fusion
// (`mahbot_rlx_compile::LegalizeBroadcast`, run by the wgpu and cpu runtime
// backends). The shapes that pass leaves alone — equal shape, scalar, clean
// trailing slice — are *strictly* fewer than the per-operand contiguous-run
// form `idx = (i/rep)%len` a stride-aware elementwise kernel reads, so the
// canonical per-channel operand (`[1,C,1]` against `[B,C,T]`, channel axis in
// the middle) is materialised as a full-size copy in front of the consumer
// unless the backend peels it at lowering (wgpu does, in
// `mahbot_rlx_wgpu::unfuse::elide_binary_broadcast_expands`). The cpu backend
// keeps the copy (it runs the pass). Both must produce the same values at these
// shapes.
//
// The last case additionally stages the operand as a *param*, which is the
// path the peel newly exposes on the GPU routes (the parameter's own staging
// step sits between `set_param` and the kernel).

/// Mildly-scaled, distinct-per-index values: every channel of a `[1,C,1]`
/// operand differs from its neighbours, so a stride misread cannot alias.
fn broadcast_values(n: usize) -> Vec<f32> {
    (0..n).map(|i| (i * 37 % 97) as f32 / 4.0 - 3.0).collect()
}

/// `[B,C,T] + [1,C,1]` — the per-channel operand as an **input**, which on a
/// backend that runs `LegalizeBroadcast` arrives as a full-size `Expand` copy
/// and on wgpu is peeled back to the kernel's `(i/rep)%len` read.
#[test]
fn binary_mid_axis_input_operand_matches_cpu() {
    let backends = available_backends();
    let a = broadcast_values(2 * 6 * 5);
    let p = broadcast_values(6);
    for &op in &[BinaryOp::Add, BinaryOp::Mul] {
        let mut g = Graph::new("bin_mid_axis");
        let a_id = g.input("a", Shape::new(&[2, 6, 5], DType::F32));
        let p_id = g.input("p", Shape::new(&[1, 6, 1], DType::F32));
        let y = g.binary(op, a_id, p_id, Shape::new(&[2, 6, 5], DType::F32));
        g.set_outputs(vec![y]);
        let cpu = run(Device::Cpu, &g, &[("a", &a), ("p", &p)]);
        assert_finite(&cpu, &format!("CPU oracle for {op:?} (mid-axis operand)"));
        for &dev in &backends {
            if !supports_graph(dev, &g) {
                eprintln!("skip {op:?} mid-axis on {dev:?} (unsupported)");
                continue;
            }
            let got = run(dev, &g, &[("a", &a), ("p", &p)]);
            assert_finite(&got, &format!("mid-axis {op:?} on {dev:?}"));
            let err = worst_rel(&cpu, &got);
            assert!(
                err < PARITY_TOL,
                "mid-axis {op:?} on {dev:?}: worst_rel={err:.3e} \
                 (channel-strided operand misread?)"
            );
        }
    }
}

/// `[2,4,3,4] + [2,1,3,1]` — kept axes 0 and 2 with a broadcast between them,
/// the pattern no single contiguous run describes. `LegalizeBroadcast` must
/// keep its materialised copy on every backend, including wgpu, whose peel
/// only drops expands `simple_broadcast` can describe.
#[test]
fn binary_non_contiguous_broadcast_matches_cpu() {
    let backends = available_backends();
    let g_shape = [2, 4, 3, 4];
    let a = broadcast_values(g_shape.iter().product());
    let p = broadcast_values(2 * 3);
    let mut g = Graph::new("bin_non_contiguous");
    let a_id = g.input("a", Shape::new(&g_shape, DType::F32));
    let p_id = g.input("p", Shape::new(&[2, 1, 3, 1], DType::F32));
    let y = g.binary(BinaryOp::Add, a_id, p_id, Shape::new(&g_shape, DType::F32));
    g.set_outputs(vec![y]);
    let cpu = run(Device::Cpu, &g, &[("a", &a), ("p", &p)]);
    assert_finite(&cpu, "CPU oracle for the non-contiguous broadcast");
    for &dev in &backends {
        if !supports_graph(dev, &g) {
            eprintln!("skip non-contiguous broadcast on {dev:?} (unsupported)");
            continue;
        }
        let got = run(dev, &g, &[("a", &a), ("p", &p)]);
        assert_finite(&got, &format!("non-contiguous broadcast on {dev:?}"));
        let err = worst_rel(&cpu, &got);
        assert!(
            err < PARITY_TOL,
            "non-contiguous broadcast on {dev:?}: worst_rel={err:.3e} \
             (operand aliased across the mid broadcast?)"
        );
    }
}

/// The same `[1,6,1]` operand, staged as a **param** instead of an input, so
/// the parameter staging on the GPU routes is in the path. `set_param` copies
/// the 6 values and the consumer reads them as a stride, exactly as it would
/// the input — the peel must not depend on which route delivered them.
#[test]
fn binary_per_channel_param_operand_matches_cpu() {
    let backends = available_backends();
    let a = broadcast_values(2 * 6 * 5);
    let bias = broadcast_values(6);
    let mut g = Graph::new("bin_per_channel_param");
    let a_id = g.input("a", Shape::new(&[2, 6, 5], DType::F32));
    let b_id = g.param("bias", Shape::new(&[1, 6, 1], DType::F32));
    let y = g.binary(
        BinaryOp::Add,
        a_id,
        b_id,
        Shape::new(&[2, 6, 5], DType::F32),
    );
    g.set_outputs(vec![y]);
    let cpu = run_with(Device::Cpu, &g, &[("a", &a)], &[("bias", &bias)]);
    assert_finite(&cpu, "CPU oracle for the param operand");
    for &dev in &backends {
        if !supports_graph(dev, &g) {
            eprintln!("skip param per-channel broadcast on {dev:?} (unsupported)");
            continue;
        }
        let got = run_with(dev, &g, &[("a", &a)], &[("bias", &bias)]);
        assert_finite(&got, &format!("param per-channel broadcast on {dev:?}"));
        let err = worst_rel(&cpu, &got);
        assert!(
            err < PARITY_TOL,
            "param per-channel broadcast on {dev:?}: worst_rel={err:.3e} \
             (staged param read with the wrong stride?)"
        );
    }
}
