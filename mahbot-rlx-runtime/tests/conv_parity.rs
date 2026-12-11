// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "cpu")]

use mahbot_rlx_fusion::pass::Pass;
use mahbot_rlx_fusion::{LowerConvIm2col, LowerConvTranspose2d};
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};

mod common;

const F: DType = DType::F32;

fn ramp(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + seed * 11) % 23) as f32 - 11.0) / 7.0)
        .collect()
}

#[derive(Clone, Copy)]
struct Cfg {
    n: usize,
    c_in: usize,
    c_out: usize,
    h: usize,
    w: usize,
    k: [usize; 2],
    s: [usize; 2],
    p: [usize; 2],
    d: [usize; 2],
    groups: usize,
}

impl Cfg {
    const fn new(
        n: usize,
        c_in: usize,
        c_out: usize,
        h: usize,
        w: usize,
        k: [usize; 2],
        s: [usize; 2],
        p: [usize; 2],
        d: [usize; 2],
        groups: usize,
    ) -> Self {
        Self {
            n,
            c_in,
            c_out,
            h,
            w,
            k,
            s,
            p,
            d,
            groups,
        }
    }
}

fn conv2d_graph(cfg: &Cfg) -> Graph {
    let mut g = Graph::new("conv2d");
    let x = g.input("x", Shape::new(&[cfg.n, cfg.c_in, cfg.h, cfg.w], F));
    let wt = g.input(
        "w",
        Shape::new(&[cfg.c_out, cfg.c_in / cfg.groups, cfg.k[0], cfg.k[1]], F),
    );
    let y = g.conv2d(x, wt, cfg.k, cfg.s, cfg.p, cfg.d, cfg.groups);
    g.set_outputs(vec![y]);
    g
}

fn conv2d_inputs(cfg: &Cfg) -> (Vec<f32>, Vec<f32>) {
    let x: Vec<f32> = (0..cfg.n * cfg.c_in * cfg.h * cfg.w)
        .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.05)
        .collect();
    let w: Vec<f32> = (0..cfg.c_out * (cfg.c_in / cfg.groups) * cfg.k[0] * cfg.k[1])
        .map(|i| ((i * 5 % 17) as f32 - 8.0) * 0.03)
        .collect();
    (x, w)
}

#[cfg(feature = "gpu")]
fn conv2d_run(cfg: &Cfg, device: Device) -> Vec<f32> {
    let (x, w) = conv2d_inputs(cfg);
    let mut c = Session::new(device).compile(conv2d_graph(cfg));
    c.run(&[("x", x.as_slice()), ("w", w.as_slice())])
        .pop()
        .unwrap()
}

#[cfg(feature = "gpu")]
fn conv2d_cfgs() -> Vec<(&'static str, Cfg)> {
    vec![
        (
            "regular",
            Cfg::new(1, 4, 6, 6, 6, [3, 3], [1, 1], [1, 1], [1, 1], 1),
        ),
        (
            "depthwise-3x3",
            Cfg::new(1, 8, 8, 6, 6, [3, 3], [1, 1], [1, 1], [1, 1], 8),
        ),
        (
            "depthwise-s2",
            Cfg::new(1, 8, 8, 7, 7, [3, 3], [2, 2], [1, 1], [1, 1], 8),
        ),
        (
            "grouped-2",
            Cfg::new(2, 8, 8, 5, 5, [3, 3], [1, 1], [1, 1], [1, 1], 2),
        ),
        (
            "large-regular",
            Cfg::new(1, 64, 64, 64, 64, [3, 3], [1, 1], [1, 1], [1, 1], 1),
        ),
        (
            "large-depthwise",
            Cfg::new(1, 128, 128, 50, 50, [3, 3], [1, 1], [1, 1], [1, 1], 128),
        ),
        (
            "large-1x1",
            Cfg::new(1, 128, 64, 50, 50, [1, 1], [1, 1], [0, 0], [1, 1], 1),
        ),
        (
            "band-3x3-40x40",
            Cfg::new(1, 64, 64, 40, 40, [3, 3], [1, 1], [1, 1], [1, 1], 1),
        ),
        (
            "band-3x3-s2-31x25",
            Cfg::new(1, 64, 64, 31, 25, [3, 3], [2, 2], [1, 1], [1, 1], 1),
        ),
        (
            "hires-3x3",
            Cfg::new(1, 8, 8, 800, 600, [3, 3], [1, 1], [1, 1], [1, 1], 1),
        ),
        (
            "hires-dw",
            Cfg::new(1, 8, 8, 800, 600, [3, 3], [1, 1], [1, 1], [1, 1], 8),
        ),
        (
            "hires-1x1",
            Cfg::new(1, 8, 8, 800, 600, [1, 1], [1, 1], [0, 0], [1, 1], 1),
        ),
        (
            "hires-1ch",
            Cfg::new(1, 1, 8, 800, 600, [1, 1], [1, 1], [0, 0], [1, 1], 1),
        ),
        (
            "dense-1x7-l4000",
            Cfg::new(1, 384, 384, 1, 4000, [1, 7], [1, 1], [0, 3], [1, 1], 1),
        ),
        (
            "dense-1x7-l16000",
            Cfg::new(1, 192, 192, 1, 16000, [1, 7], [1, 1], [0, 3], [1, 1], 1),
        ),
        (
            "dense-1x7-l48000",
            Cfg::new(1, 96, 96, 1, 48000, [1, 7], [1, 1], [0, 3], [1, 1], 1),
        ),
        (
            "dense-1x7-l800",
            Cfg::new(1, 768, 768, 1, 800, [1, 7], [1, 1], [0, 3], [1, 1], 1),
        ),
        (
            "mirror-projection",
            Cfg::new(1, 96, 1, 1, 48000, [1, 7], [1, 1], [0, 3], [1, 1], 1),
        ),
        (
            "mirror-strided-s2",
            Cfg::new(1, 768, 32, 1, 4000, [1, 7], [1, 2], [0, 3], [1, 1], 1),
        ),
        (
            "mirror-dilated-narrow-c32",
            Cfg::new(1, 384, 32, 1, 800, [1, 7], [1, 1], [0, 3], [1, 2], 1),
        ),
        (
            "entry-1x7-l100",
            Cfg::new(1, 1024, 1536, 1, 100, [1, 7], [1, 1], [0, 3], [1, 1], 1),
        ),
        (
            "depthwise-1x7-l50",
            Cfg::new(1, 1024, 1024, 1, 50, [1, 7], [1, 1], [0, 3], [1, 1], 1024),
        ),
        (
            "pointwise-1x1-l48000",
            Cfg::new(1, 96, 96, 1, 48000, [1, 1], [1, 1], [0, 0], [1, 1], 1),
        ),
        (
            "overlap-1x7-slot0",
            Cfg::new(1, 384, 384, 1, 4000, [7, 1], [1, 1], [3, 0], [1, 1], 1),
        ),
    ]
}

#[cfg(feature = "gpu")]
fn assert_close(what: &str, actual: &[f32], reference: &[f32]) {
    assert_eq!(
        actual.len(),
        reference.len(),
        "{what}: length {} vs {}",
        actual.len(),
        reference.len()
    );
    assert!(
        actual.iter().chain(reference).all(|v| v.is_finite()),
        "{what}: non-finite in the parity pair — it must not fold through `f32::max`"
    );
    let max = actual
        .iter()
        .zip(reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(max <= 1e-4, "{what}: max abs diff {max} > 1e-4");
}

#[test]
#[cfg(feature = "gpu")]
fn conv2d_matches_cpu_across_shapes() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }
    for (name, cfg) in conv2d_cfgs() {
        assert_close(
            &format!("wgpu {name}"),
            &conv2d_run(&cfg, Device::Gpu),
            &conv2d_run(&cfg, Device::Cpu),
        );
    }
}

#[derive(Clone, Copy)]
struct TCfg {
    c_in: usize,
    c_out: usize,
    h: usize,
    w: usize,
    k: [usize; 2],
    s: [usize; 2],
    p: [usize; 2],
    d: [usize; 2],
    op: [usize; 2],
    groups: usize,
}

impl TCfg {
    const fn new(
        c_in: usize,
        c_out: usize,
        h: usize,
        w: usize,
        k: [usize; 2],
        s: [usize; 2],
        p: [usize; 2],
        d: [usize; 2],
        op: [usize; 2],
        groups: usize,
    ) -> Self {
        Self {
            c_in,
            c_out,
            h,
            w,
            k,
            s,
            p,
            d,
            op,
            groups,
        }
    }

    const fn sym(
        c_in: usize,
        c_out: usize,
        h: usize,
        w: usize,
        k: usize,
        s: usize,
        p: usize,
    ) -> Self {
        Self::new(c_in, c_out, h, w, [k, k], [s, s], [p, p], [1, 1], [0, 0], 1)
    }
}

fn tconv_graph(cfg: &TCfg) -> Graph {
    let mut g = Graph::new("conv_transpose2d");
    let x = g.input("x", Shape::new(&[1, cfg.c_in, cfg.h, cfg.w], F));
    let wt = g.input(
        "w",
        Shape::new(&[cfg.c_in, cfg.c_out, cfg.k[0], cfg.k[1]], F),
    );
    let y = g.conv_transpose2d(x, wt, cfg.k, cfg.s, cfg.p, cfg.d, cfg.op, cfg.groups);
    g.set_outputs(vec![y]);
    g
}

fn tconv_inputs(cfg: &TCfg) -> (Vec<f32>, Vec<f32>) {
    let x: Vec<f32> = (0..cfg.c_in * cfg.h * cfg.w)
        .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.05)
        .collect();
    let w: Vec<f32> = (0..cfg.c_in * cfg.c_out * cfg.k[0] * cfg.k[1])
        .map(|i| ((i * 5 % 17) as f32 - 8.0) * 0.03)
        .collect();
    (x, w)
}

#[cfg(feature = "gpu")]
fn tconv_run(cfg: &TCfg, device: Device) -> Vec<f32> {
    let (x, w) = tconv_inputs(cfg);
    let mut c = Session::new(device).compile(tconv_graph(cfg));
    c.run(&[("x", x.as_slice()), ("w", w.as_slice())])
        .pop()
        .unwrap()
}

fn tconv_cfgs() -> Vec<(&'static str, TCfg)> {
    vec![
        ("up2-k2", TCfg::sym(8, 4, 6, 6, 2, 2, 0)),
        ("up2-k4-p1", TCfg::sym(6, 5, 5, 7, 4, 2, 1)),
        ("s1-k3-p1", TCfg::sym(4, 3, 5, 5, 3, 1, 1)),
        ("up2-k3s2-p1", TCfg::sym(8, 4, 6, 6, 3, 2, 1)),
        ("up2-k3s2-p1-odd", TCfg::sym(5, 3, 7, 5, 3, 2, 1)),
        ("large-up2-k3s2", TCfg::sym(64, 32, 32, 32, 3, 2, 1)),
        (
            "up.blk.0",
            TCfg::new(1024, 1024, 1, 25, [1, 2], [1, 2], [0, 0], [1, 1], [0, 0], 1),
        ),
        (
            "up.blk.1",
            TCfg::new(1024, 1024, 1, 50, [1, 2], [1, 2], [0, 0], [1, 1], [0, 0], 1),
        ),
        (
            "blk.0",
            TCfg::new(
                1536,
                768,
                1,
                100,
                [1, 16],
                [1, 8],
                [0, 4],
                [1, 1],
                [0, 0],
                1,
            ),
        ),
        (
            "blk.1",
            TCfg::new(768, 384, 1, 800, [1, 10], [1, 5], [0, 3], [1, 1], [0, 1], 1),
        ),
        (
            "blk.2",
            TCfg::new(384, 192, 1, 4000, [1, 8], [1, 4], [0, 2], [1, 1], [0, 0], 1),
        ),
        (
            "blk.3",
            TCfg::new(192, 96, 1, 16000, [1, 6], [1, 3], [0, 2], [1, 1], [0, 1], 1),
        ),
        (
            "decoder-1d-lifted-k16s8",
            TCfg::new(8, 6, 1, 96, [1, 16], [1, 8], [0, 0], [1, 1], [0, 0], 1),
        ),
        (
            "grouped-g2",
            TCfg::new(8, 6, 6, 6, [3, 3], [2, 2], [1, 1], [1, 1], [0, 0], 2),
        ),
        (
            "dilated-d2",
            TCfg::new(5, 3, 5, 7, [3, 3], [2, 2], [2, 2], [2, 2], [0, 0], 1),
        ),
        (
            "output-padding-op1",
            TCfg::new(6, 4, 6, 6, [3, 3], [2, 2], [1, 1], [1, 1], [1, 1], 1),
        ),
        (
            "grouped-dilated-padded-asymmetric",
            TCfg::new(12, 6, 5, 5, [3, 2], [2, 1], [1, 0], [2, 1], [1, 0], 3),
        ),
    ]
}

#[test]
#[cfg(feature = "gpu")]
fn conv_transpose2d_matches_cpu_across_shapes() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }
    for (name, cfg) in tconv_cfgs() {
        assert_close(
            &format!("wgpu {name}"),
            &tconv_run(&cfg, Device::Gpu),
            &tconv_run(&cfg, Device::Cpu),
        );
    }
}

#[cfg(feature = "gpu")]
fn device_route_refusal(name: &str, cfg: &TCfg) -> String {
    mahbot_rlx_ir::env::set("RLX_WGPU_SHARD_GPU", "1");
    let caught =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tconv_run(cfg, Device::Gpu)));
    mahbot_rlx_ir::env::unset("RLX_WGPU_SHARD_GPU");
    let Err(payload) = caught else {
        panic!("{name}: the device route accepted a degenerate grouping");
    };
    let msg = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    assert!(
        msg.contains("mahbot-rlx-wgpu: REFUSED (degenerate Op::ConvTranspose2d grouping)"),
        "{name}: the refusal must name the geometry; got: {msg}"
    );
    msg
}

#[test]
#[cfg(feature = "gpu")]
fn conv_transpose2d_refuses_a_degenerate_grouping() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }
    let zero = TCfg::new(4, 6, 4, 4, [3, 3], [2, 2], [1, 1], [1, 1], [0, 0], 0);
    let msg = device_route_refusal("g0", &zero);
    assert!(
        msg.contains("groups=0") && msg.contains("divide by a zero group size"),
        "g0: the refusal must name this case's geometry; got: {msg}"
    );
    assert!(
        !msg.contains("RLX_WGPU_CONV_HOST=1") && !msg.contains("RLX_WGPU_FORCE_HOST=1"),
        "g0: this refusal must offer no route back to the host; got: {msg}"
    );

    let zeroing = TCfg::new(4, 6, 4, 4, [3, 3], [2, 2], [1, 1], [1, 1], [0, 0], 8);
    let msg = device_route_refusal("g8", &zeroing);
    assert!(
        msg.contains("groups=8 exceeds the 4 input channels")
            && msg.contains("leave its output zero"),
        "g8: the refusal must name this case's zeroing geometry; got: {msg}"
    );
    assert!(
        msg.contains("RLX_WGPU_CONV_HOST=1") && msg.contains("RLX_WGPU_FORCE_HOST=1"),
        "g8: the refusal must name both routes back to the host; got: {msg}"
    );
    mahbot_rlx_ir::env::set("RLX_WGPU_CONV_HOST", "1");
    let got = tconv_run(&zeroing, Device::Gpu);
    mahbot_rlx_ir::env::unset("RLX_WGPU_CONV_HOST");
    let want = tconv_run(&zeroing, Device::Cpu);
    assert_close("g8 host route", &got, &want);
    assert!(
        want.iter().all(|v| *v == 0.0) && got.iter().all(|v| *v == 0.0),
        "g8: this degenerate grouping must stay zeroed on both routes"
    );

    let dropping = TCfg::new(6, 3, 4, 4, [3, 3], [2, 2], [1, 1], [1, 1], [0, 0], 4);
    let msg = device_route_refusal("c6g4", &dropping);
    assert!(
        msg.contains("groups=4 does not divide 6 input channels"),
        "c6g4: the refusal must name this case's geometry; got: {msg}"
    );
    assert!(
        !msg.contains("RLX_WGPU_CONV_HOST=1") && !msg.contains("RLX_WGPU_FORCE_HOST=1"),
        "c6g4: no route computes this geometry, so none may be named; got: {msg}"
    );
}

#[test]
fn output_padding_is_trailing_only() {
    let cfg = TCfg::sym(1, 1, 3, 3, 3, 2, 1);
    let cfg = TCfg { op: [1, 1], ..cfg };
    let (x, w) = (ramp(9, 3), ramp(9, 4));
    let run = |g: Graph| {
        let mut c = Session::new(Device::Cpu).compile(g);
        c.run(&[("x", x.as_slice()), ("w", w.as_slice())]).remove(0)
    };
    let native = run(tconv_graph(&cfg));
    let lowered = run(LowerConvTranspose2d.run(tconv_graph(&cfg)));
    assert_eq!(native.len(), 36);
    for (i, (a, b)) in native.iter().zip(&lowered).enumerate() {
        assert!(
            (a - b).abs() < 1e-5,
            "element {i}: native {a} vs lowered {b}"
        );
    }
}

fn im2col_cfgs() -> Vec<(&'static str, Cfg)> {
    vec![
        (
            "plain 3x3",
            Cfg::new(2, 3, 5, 7, 6, [3, 3], [1, 1], [0, 0], [1, 1], 1),
        ),
        (
            "pad 1 freq only",
            Cfg::new(1, 1, 8, 9, 10, [3, 3], [1, 1], [0, 1], [1, 1], 1),
        ),
        (
            "stride 2x2",
            Cfg::new(2, 8, 6, 9, 11, [3, 3], [2, 2], [0, 0], [1, 1], 1),
        ),
        (
            "stride 1x2",
            Cfg::new(1, 4, 6, 7, 9, [3, 3], [1, 2], [0, 0], [1, 1], 1),
        ),
        (
            "dilation 2",
            Cfg::new(1, 3, 4, 9, 9, [3, 3], [1, 1], [2, 2], [2, 2], 1),
        ),
        (
            "depthwise 7x7 pad 0,3",
            Cfg::new(2, 6, 6, 10, 8, [7, 7], [1, 1], [0, 3], [1, 1], 6),
        ),
        (
            "depthwise 1xk (conv1d)",
            Cfg::new(2, 5, 5, 1, 12, [1, 5], [1, 1], [0, 2], [1, 1], 5),
        ),
        (
            "depthwise multiplier 2",
            Cfg::new(1, 3, 6, 6, 6, [3, 3], [1, 1], [1, 1], [1, 1], 3),
        ),
        (
            "groups 2",
            Cfg::new(2, 4, 6, 6, 7, [3, 3], [1, 1], [1, 1], [1, 1], 2),
        ),
        (
            "pointwise 1x1",
            Cfg::new(2, 6, 4, 5, 5, [1, 1], [1, 1], [0, 0], [1, 1], 1),
        ),
    ]
}

#[test]
fn lower_conv_im2col_matches_the_native_kernel() {
    for (name, cfg) in im2col_cfgs() {
        let (x, w) = conv2d_inputs(&cfg);
        let run = |g: Graph| {
            let mut c = Session::new(Device::Cpu).compile(g);
            c.run(&[("x", x.as_slice()), ("w", w.as_slice())]).remove(0)
        };
        let native = run(conv2d_graph(&cfg));
        let lowered_graph = LowerConvIm2col.run(conv2d_graph(&cfg));
        assert!(
            !lowered_graph
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::Conv { .. })),
            "{name}: Conv left in the graph"
        );
        let lowered = run(lowered_graph);
        assert_eq!(native.len(), lowered.len(), "{name}: length");
        let scale = native.iter().fold(1f32, |m, v| m.max(v.abs()));
        let worst = native
            .iter()
            .zip(&lowered)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            worst <= 1e-4 * scale,
            "{name}: max |Δ| {worst} (scale {scale})"
        );
    }
}

#[test]
fn lower_conv_transpose2d_matches_the_native_kernel() {
    for (name, cfg) in tconv_cfgs() {
        let (x, w) = tconv_inputs(&cfg);
        let run = |g: Graph| {
            let mut c = Session::new(Device::Cpu).compile(g);
            c.run(&[("x", x.as_slice()), ("w", w.as_slice())]).remove(0)
        };
        let native = run(tconv_graph(&cfg));
        let lowered_graph = LowerConvTranspose2d.run(tconv_graph(&cfg));
        assert!(
            !lowered_graph
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::ConvTranspose2d { .. })),
            "{name}: the pass left a ConvTranspose2d behind"
        );
        let lowered = run(lowered_graph);
        assert_eq!(native.len(), lowered.len(), "{name}: output size differs");
        for (i, (a, b)) in native.iter().zip(&lowered).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "{name}: element {i} native {a} vs lowered {b}"
            );
        }
    }
}
