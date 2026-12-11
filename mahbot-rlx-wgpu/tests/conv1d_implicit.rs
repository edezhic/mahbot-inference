// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use mahbot_rlx_ir::{DType, Graph, GraphExt, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

mod common;

struct Case {
    label: &'static str,
    c_in: usize,
    c_out: usize,
    l: usize,
    kw: usize,
    dilation: usize,
    pad: usize,
}

const CASES: &[Case] = &[
    Case {
        label: "96/96 kw=7 d=1",
        c_in: 96,
        c_out: 96,
        l: 1024,
        kw: 7,
        dilation: 1,
        pad: 6,
    },
    Case {
        label: "96/96 kw=7 d=3",
        c_in: 96,
        c_out: 96,
        l: 1024,
        kw: 7,
        dilation: 3,
        pad: 18,
    },
    Case {
        label: "96/96 kw=7 d=9",
        c_in: 96,
        c_out: 96,
        l: 1024,
        kw: 7,
        dilation: 9,
        pad: 54,
    },
    Case {
        label: "32/64 kw=5 d=2",
        c_in: 32,
        c_out: 64,
        l: 1024,
        kw: 5,
        dilation: 2,
        pad: 8,
    },
    Case {
        label: "tails 32/40 kw=3 d=1 l=1031",
        c_in: 32,
        c_out: 40,
        l: 1031,
        kw: 3,
        dilation: 1,
        pad: 2,
    },
    Case {
        label: "tails 20/12 kw=5 d=2",
        c_in: 20,
        c_out: 12,
        l: 1024,
        kw: 5,
        dilation: 2,
        pad: 8,
    },
    Case {
        label: "three tiles 20/96 kw=5 d=2",
        c_in: 20,
        c_out: 96,
        l: 1024,
        kw: 5,
        dilation: 2,
        pad: 8,
    },
    Case {
        label: "three tiles partial 20/80 kw=5 d=2",
        c_in: 20,
        c_out: 80,
        l: 1024,
        kw: 5,
        dilation: 2,
        pad: 8,
    },
    Case {
        label: "two groups 192/192 kw=7 d=9",
        c_in: 192,
        c_out: 192,
        l: 1024,
        kw: 7,
        dilation: 9,
        pad: 54,
    },
    Case {
        label: "two groups partial 192/136 kw=7 d=1",
        c_in: 192,
        c_out: 136,
        l: 1024,
        kw: 7,
        dilation: 1,
        pad: 6,
    },
    Case {
        label: "two groups one tile 192/112 kw=7 d=1",
        c_in: 192,
        c_out: 112,
        l: 1024,
        kw: 7,
        dilation: 1,
        pad: 6,
    },
    Case {
        label: "two groups tails 100/192 kw=5 d=2",
        c_in: 100,
        c_out: 192,
        l: 1024,
        kw: 5,
        dilation: 2,
        pad: 8,
    },
    Case {
        label: "four groups 384/384 kw=7 d=9",
        c_in: 384,
        c_out: 384,
        l: 256,
        kw: 7,
        dilation: 9,
        pad: 54,
    },
    Case {
        label: "four groups partial 384/344 kw=7 d=1",
        c_in: 384,
        c_out: 344,
        l: 256,
        kw: 7,
        dilation: 1,
        pad: 6,
    },
];

fn graph(case: &Case) -> Graph {
    common::unit_conv_graph(
        "conv1d_implicit",
        case.c_in,
        case.c_out,
        case.l,
        case.kw,
        case.pad,
        case.dilation,
    )
}

fn out_len(case: &Case) -> usize {
    case.l + 2 * case.pad - case.dilation * (case.kw - 1)
}

fn route_switches() {
    for key in [
        "RLX_WGPU_FORCE_HOST",
        "RLX_WGPU_DISCRETE_HOST",
        "RLX_WGPU_SHARD_GPU",
        "RLX_WGPU_ALLOW_SHARD",
        "RLX_WGPU_ALL_PARAMS_WEIGHT",
        "RLX_WGPU_NO_TILED_CONV",
    ] {
        mahbot_rlx_ir::env::set(key, "0");
    }
    mahbot_rlx_ir::env::set("RLX_WGPU_SHARD_CAP_MIB", "1048576");
    mahbot_rlx_ir::env::set("RLX_WGPU_CONV_IM2COL", "1");
    mahbot_rlx_ir::env::set("RLX_WGPU_CONV_IMPLICIT", "1");
    mahbot_rlx_ir::env::set("RLX_WGPU_CONV_IMPLICIT_MIN_SPATIAL", "16");
    common::pin_tuning_cache_off("conv1d-implicit");
}

fn skip_without_the_route() -> bool {
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
        return true;
    }
    if !common::implicit_route_live() {
        return true;
    }
    false
}

fn compile_and_run(
    case: &Case,
    xs: &[f32],
    ws: &[f32],
) -> (Vec<&'static str>, Vec<f32>, usize, u64) {
    let mut exe = WgpuExecutable::compile(graph(case));
    exe.set_param("w", ws);
    let steps = exe.test_step_names();
    let declines = exe.test_conv1d_implicit_declines();
    let panel = exe.test_conv_panel_bytes();
    (steps, exe.run(&[("x", xs)]).remove(0), declines, panel)
}

#[test]
fn the_implicit_conv_computes_its_class_and_the_switch_restores_the_old_route() {
    let _routes = common::route_lock();
    route_switches();
    if skip_without_the_route() {
        return;
    }
    for case in CASES {
        let xs = common::fill(case.c_in * case.l, 7, 1, 13, 0.1, -0.6);
        let ws = common::fill(case.c_out * case.c_in * case.kw, 5, 3, 11, 0.1, -0.5);
        let want = common::unit_conv_cpu_reference(graph(case), &xs, &ws);
        let k_total = (case.c_in * case.kw) as u64;
        let spatial = out_len(case) as u64;
        mahbot_rlx_ir::env::set("RLX_WGPU_CONV_IMPLICIT", "1");
        let (steps_on, got_on, declines_on, panel_on) = compile_and_run(case, &xs, &ws);
        mahbot_rlx_ir::env::set("RLX_WGPU_CONV_IMPLICIT", "0");
        let (steps_off, got_off, declines_off, panel_off) = compile_and_run(case, &xs, &ws);
        assert!(
            steps_on.contains(&"conv1d_implicit"),
            "{}: the switch on must reach the implicit route (schedule {steps_on:?})",
            case.label
        );
        assert!(
            !steps_off.contains(&"conv1d_implicit"),
            "{}: the switch off must leave the implicit route (schedule {steps_off:?})",
            case.label
        );
        assert_eq!(
            declines_on, 0,
            "{}: nothing declined with the route on",
            case.label
        );
        assert_eq!(
            declines_off, 1,
            "{}: the switched-off route must say it declined the shape",
            case.label
        );
        assert_eq!(
            panel_on,
            k_total * spatial * 4,
            "{}: the panel the route removed is k_total · spatial · 4",
            case.label
        );
        assert_eq!(
            panel_off, 0,
            "{}: no implicit step, no panel bytes to name",
            case.label
        );
        let max_on = common::max_abs_diff(&got_on, &want);
        let max_off = common::max_abs_diff(&got_off, &want);
        assert!(
            max_on < 1e-2,
            "{}: implicit max|Δ| {max_on:e} > 1e-2",
            case.label
        );
        assert!(
            max_off < 1e-2,
            "{}: switch-off max|Δ| {max_off:e} > 1e-2",
            case.label
        );
    }
}

#[test]
fn a_height_padded_unit_tap_conv_is_not_the_route() {
    let _routes = common::route_lock();
    route_switches();
    if skip_without_the_route() {
        return;
    }
    const C: usize = 32;
    const L: usize = 1024;
    const KW: usize = 5;
    let mut g = Graph::new("conv1d_implicit_height_pad");
    let x = g.input("x", Shape::new(&[1, C, 1, L], DType::F32));
    let w = g.param("w", Shape::new(&[C, C, 1, KW], DType::F32));
    let y = g.conv2d(x, w, [1, KW], [3, 1], [1, 4], [1, 1], 1);
    g.set_outputs(vec![y]);
    let xs = common::fill(C * L, 7, 1, 13, 0.1, -0.6);
    let ws = common::fill(C * C * KW, 5, 3, 11, 0.1, -0.5);
    let want = common::unit_conv_cpu_reference(g.clone(), &xs, &ws);
    assert!(
        want.iter().all(|v| v.abs() < 1e-6),
        "the shape's only tap is outside the input, so its conv is zeros"
    );
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("w", &ws);
    let steps = exe.test_step_names();
    assert!(
        !steps.contains(&"conv1d_implicit"),
        "a height-padded conv must not take the route ({steps:?})"
    );
    assert_eq!(
        exe.test_conv1d_implicit_declines(),
        0,
        "the shape is outside the class, so there is nothing to decline ({steps:?})"
    );
    let got = exe.run(&[("x", &xs)]).remove(0);
    let max = common::max_abs_diff(&got, &want);
    assert!(max < 1e-6, "max|Δ| {max:e} against the zeros it must be");
}

#[test]
fn a_class_shape_with_a_parked_weight_falls_to_the_direct_conv() {
    let _routes = common::route_lock();
    route_switches();
    if skip_without_the_route() {
        return;
    }
    const KW: usize = 7;
    for (c, l, check_against_cpu) in [(32usize, 131_066usize, true), (384, 8_200, false)] {
        let build = || {
            let mut g = Graph::new("conv1d_implicit_parked");
            let x = g.input("x", Shape::new(&[1, c, 1, l], DType::F32));
            let w = g.param("w", Shape::new(&[c, c, 1, KW], DType::F32));
            let y = g.conv2d(x, w, [1, KW], [1, 1], [0, 6], [1, 1], 1);
            g.set_outputs(vec![y]);
            g
        };
        let out_len = l + 12 - (KW - 1);
        let xs = common::fill(c * l, 7, 1, 13, 0.1, -0.6);
        let ws = common::fill(c * c * KW, 5, 3, 11, 0.1, -0.5);
        let want = check_against_cpu.then(|| common::unit_conv_cpu_reference(build(), &xs, &ws));
        mahbot_rlx_ir::env::set("RLX_WGPU_ALL_PARAMS_WEIGHT", "1");
        let mut exe = WgpuExecutable::compile(build());
        exe.set_param("w", &ws);
        let steps = exe.test_step_names();
        let declines = exe.test_conv1d_implicit_declines();
        let panel = exe.test_conv_panel_bytes();
        let got = exe.run(&[("x", &xs)]).remove(0);
        assert!(
            !steps.contains(&"conv1d_implicit"),
            "c = {c}: a parked weight keeps the route away ({steps:?})"
        );
        assert!(
            steps.contains(&"conv2d"),
            "c = {c}: and the direct conv is what runs ({steps:?})"
        );
        assert_eq!(declines, 1, "c = {c}: the refusal is counted ({steps:?})");
        assert_eq!(
            panel, 0,
            "c = {c}: no implicit step, no panel to name ({steps:?})"
        );
        mahbot_rlx_ir::env::set("RLX_WGPU_CONV_IMPLICIT", "0");
        let off_steps = {
            let mut off = WgpuExecutable::compile(build());
            off.set_param("w", &ws);
            off.test_step_names()
        };
        mahbot_rlx_ir::env::set("RLX_WGPU_CONV_IMPLICIT", "1");
        mahbot_rlx_ir::env::set("RLX_WGPU_ALL_PARAMS_WEIGHT", "0");
        assert_eq!(
            off_steps, steps,
            "c = {c}: a parked weight refuses the panel route as well, so the decline takes \
             no panel away from a conv that could have had one"
        );
        assert_eq!(got.len(), c * out_len, "c = {c}: the conv's whole output");
        assert!(got.iter().all(|v| v.is_finite()), "c = {c}: finite output");
        if let Some(want) = want {
            let max = common::max_abs_diff(&got, &want);
            assert!(max < 1e-2, "c = {c}: max|Δ| {max:e} > 1e-2");
        }
    }
}

#[test]
fn a_refused_self_check_lands_on_the_route_the_refusal_names() {
    let _routes = common::route_lock();
    route_switches();
    if skip_without_the_route() {
        return;
    }
    for (c, l, kw, pad, dilation) in [
        (96usize, 1024usize, 7usize, 6usize, 1usize),
        (192, 1024, 7, 54, 9),
    ] {
        let build =
            || common::unit_conv_graph("conv1d_implicit_refused", c, c, l, kw, pad, dilation);
        let xs = common::fill(c * l, 7, 1, 13, 0.1, -0.6);
        let ws = common::fill(c * c * kw, 5, 3, 11, 0.1, -0.5);
        let want = common::unit_conv_cpu_reference(build(), &xs, &ws);
        let refuse = mahbot_rlx_ir::env::scoped("RLX_WGPU_COOP_PROBE_FAIL", "conv1d_implicit");
        let mut exe = WgpuExecutable::compile(build());
        exe.set_param("w", &ws);
        let steps = exe.test_step_names();
        let declines = exe.test_conv1d_implicit_declines();
        let got = exe.run(&[("x", &xs)]).remove(0);
        drop(refuse);
        assert!(
            !steps.contains(&"conv1d_implicit"),
            "c = {c}: a refused kernel must not be dispatched ({steps:?})"
        );
        assert!(
            steps.contains(&"im2col_gpu"),
            "c = {c}: the refusal names the im2col panel route, so that is what runs \
             ({steps:?})"
        );
        assert_eq!(declines, 1, "c = {c}: the refusal is counted ({steps:?})");
        let max = common::max_abs_diff(&got, &want);
        assert!(max < 1e-2, "c = {c}: refused-route max|Δ| {max:e} > 1e-2");
    }
}

#[test]
fn a_conv_between_other_steps() {
    let _routes = common::route_lock();
    route_switches();
    if skip_without_the_route() {
        return;
    }
    const C: usize = 32;
    const L: usize = 1024;
    const K1: usize = 5;
    const K2: usize = 3;
    let build = || {
        let mut g = Graph::new("conv1d_implicit_mid_schedule");
        let x = g.input("x", Shape::new(&[1, C, 1, L], DType::F32));
        let w1 = g.param("w1", Shape::new(&[C, C, 1, K1], DType::F32));
        let w2 = g.param("w2", Shape::new(&[C, C, 1, K2], DType::F32));
        let y1 = g.conv2d(x, w1, [1, K1], [1, 1], [0, 4], [1, 2], 1);
        let y2 = g.relu(y1);
        let y3 = g.conv2d(y2, w2, [1, K2], [1, 1], [0, 2], [1, 1], 1);
        let y4 = g.relu(y3);
        g.set_outputs(vec![y4]);
        g
    };
    let xs = common::fill(C * L, 7, 1, 13, 0.1, -0.6);
    let w1 = common::fill(C * C * K1, 5, 3, 11, 0.1, -0.5);
    let w2 = common::fill(C * C * K2, 5, 3, 11, 0.1, -0.5);
    let want = {
        let mut cpu =
            mahbot_rlx_runtime::Session::new(mahbot_rlx_runtime::Device::Cpu).compile(build());
        cpu.set_param("w1", &w1);
        cpu.set_param("w2", &w2);
        cpu.run(&[("x", &xs)]).remove(0)
    };
    for implicit in [true, false] {
        mahbot_rlx_ir::env::set("RLX_WGPU_CONV_IMPLICIT", if implicit { "1" } else { "0" });
        let mut exe = WgpuExecutable::compile(build());
        exe.set_param("w1", &w1);
        exe.set_param("w2", &w2);
        let steps = exe.test_step_names();
        let at: Vec<usize> = steps
            .iter()
            .enumerate()
            .filter(|(_, s)| **s == "conv1d_implicit")
            .map(|(i, _)| i)
            .collect();
        if implicit {
            assert_eq!(at.len(), 2, "both convs take the route ({steps:?})");
            assert!(
                at[0] + 1 < at[1],
                "another step sits between the two convs ({steps:?})"
            );
            assert!(
                at[1] + 1 < steps.len(),
                "the second conv is not the last step ({steps:?})"
            );
            let out1 = L + 2 * 4 - 2 * (K1 - 1);
            let out2 = out1 + 2 * 2 - (K2 - 1);
            let panel = ((C * K1) as u64 * out1 as u64 + (C * K2) as u64 * out2 as u64) * 4;
            assert_eq!(
                exe.test_conv_panel_bytes(),
                panel,
                "both convs' panels are named as removed ({steps:?})"
            );
        } else {
            assert!(at.is_empty(), "the switch off leaves the route ({steps:?})");
            assert_eq!(exe.test_conv_panel_bytes(), 0);
        }
        let max = common::max_abs_diff(&exe.run(&[("x", &xs)]).remove(0), &want);
        assert!(max < 1e-2, "implicit={implicit}: max|Δ| {max:e} > 1e-2");
    }
}
