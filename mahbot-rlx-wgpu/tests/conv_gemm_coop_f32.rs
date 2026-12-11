// RLX — versatile ML compiler & runtime.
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
    k: usize,
    p: usize,
    route: &'static str,
    coop: Option<bool>,
}

const CASES: [Case; 14] = [
    Case {
        label: "im2col [1,64,1,2048] k=[1,7] p=[0,3] 64→64",
        c_in: 64,
        c_out: 64,
        l: 2048,
        k: 7,
        p: 3,
        route: "im2col_gpu",
        coop: Some(true),
    },
    Case {
        label: "pointwise [1,128,1,8192] k=[1,1] p=[0,0] 128→64",
        c_in: 128,
        c_out: 64,
        l: 8192,
        k: 1,
        p: 0,
        route: "conv1x1_gemm",
        coop: Some(true),
    },
    Case {
        label: "im2col-deep [1,512,1,1024] k=[1,7] p=[0,3] 512→64",
        c_in: 512,
        c_out: 64,
        l: 1024,
        k: 7,
        p: 3,
        route: "im2col_gpu",
        coop: Some(true),
    },
    Case {
        label: "im2col-padded-M [1,64,1,2048] k=[1,7] p=[0,3] 64→80",
        c_in: 64,
        c_out: 80,
        l: 2048,
        k: 7,
        p: 3,
        route: "im2col_gpu",
        coop: Some(true),
    },
    Case {
        label: "im2col-K8 [1,48,1,2048] k=[1,7] p=[0,3] 48→64",
        c_in: 48,
        c_out: 64,
        l: 2048,
        k: 7,
        p: 3,
        route: "im2col_gpu",
        coop: Some(true),
    },
    Case {
        label: "pointwise-K8 [1,40,1,13184] k=[1,1] p=[0,0] 40→64",
        c_in: 40,
        c_out: 64,
        l: 13184,
        k: 1,
        p: 0,
        route: "conv1x1_gemm",
        coop: Some(true),
    },
    Case {
        label: "pointwise-padded-M [1,128,1,8192] k=[1,1] p=[0,0] 128→80",
        c_in: 128,
        c_out: 80,
        l: 8192,
        k: 1,
        p: 0,
        route: "conv1x1_gemm",
        coop: Some(true),
    },
    Case {
        label: "pointwise-n8-only [1,128,1,5000] k=[1,1] p=[0,0] 128→64",
        c_in: 128,
        c_out: 64,
        l: 5000,
        k: 1,
        p: 0,
        route: "conv1x1_gemm",
        coop: Some(true),
    },
    Case {
        label: "pointwise-n8-only-padded-M [1,128,1,5000] k=[1,1] p=[0,0] 128→80",
        c_in: 128,
        c_out: 80,
        l: 5000,
        k: 1,
        p: 0,
        route: "conv1x1_gemm",
        coop: Some(true),
    },
    Case {
        label: "im2col-unaligned [1,64,1,2050] k=[1,7] p=[0,3] 64→64",
        c_in: 64,
        c_out: 64,
        l: 2050,
        k: 7,
        p: 3,
        route: "im2col_gpu",
        coop: Some(false),
    },
    Case {
        label: "pointwise-unaligned [1,128,1,5004] k=[1,1] p=[0,0] 128→64",
        c_in: 128,
        c_out: 64,
        l: 5004,
        k: 1,
        p: 0,
        route: "conv1x1_gemm",
        coop: Some(false),
    },
    Case {
        label: "im2col-unaligned-K [1,60,1,2048] k=[1,7] p=[0,3] 60→64",
        c_in: 60,
        c_out: 64,
        l: 2048,
        k: 7,
        p: 3,
        route: "im2col_gpu",
        coop: Some(false),
    },
    Case {
        label: "pointwise-unaligned-K [1,100,1,8192] k=[1,1] p=[0,0] 100→64",
        c_in: 100,
        c_out: 64,
        l: 8192,
        k: 1,
        p: 0,
        route: "conv1x1_gemm",
        coop: Some(false),
    },
    Case {
        label: "mirrored lift [1,64,1,300] k=[1,7] p=[0,3] 64→32",
        c_in: 64,
        c_out: 32,
        l: 300,
        k: 7,
        p: 3,
        route: "conv2d_tiled",
        coop: None,
    },
];

fn graph(case: &Case) -> Graph {
    common::unit_conv_graph(
        "conv_gemm_coop_f32",
        case.c_in,
        case.c_out,
        case.l,
        case.k,
        case.p,
        1,
    )
}

fn compile_and_run(case: &Case, xs: &[f32], ws: &[f32]) -> (Vec<&'static str>, Vec<f32>, u64, u64) {
    let before = mahbot_rlx_wgpu::coop_f32_dispatch_count();
    let before_direct = mahbot_rlx_wgpu::coop_f32_direct_dispatch_count();
    let mut exe = WgpuExecutable::compile(graph(case));
    exe.set_param("w", ws);
    let steps = exe.test_step_names();
    let got = exe.run(&[("x", xs)]).remove(0);
    let direct = mahbot_rlx_wgpu::coop_f32_direct_dispatch_count() - before_direct;
    (
        steps,
        got,
        mahbot_rlx_wgpu::coop_f32_dispatch_count() - before,
        direct,
    )
}

fn assert_arm_inert(case: &Case, coop_dispatches: u64, got: &[f32], got_base: &[f32], why: &str) {
    assert_eq!(coop_dispatches, 0, "{}: {why}", case.label);
    common::assert_bit_identical(
        got,
        got_base,
        "a conv node the cooperative arm may not switch",
    );
}

fn coop_f32_metal_available() -> bool {
    let Some(dev) = mahbot_rlx_wgpu::device::wgpu_device() else {
        return false;
    };
    dev.backend == wgpu::Backend::Metal
        && mahbot_rlx_wgpu::coop_probe::f32_path_ok(Some(dev.backend))
}

#[test]
fn alignment_decides_which_conv_gemms_take_the_cooperative_kernel() {
    for key in [
        "RLX_WGPU_FORCE_HOST",
        "RLX_WGPU_DISCRETE_HOST",
        "RLX_WGPU_SHARD_GPU",
        "RLX_WGPU_ALLOW_SHARD",
        "RLX_WGPU_ALL_PARAMS_WEIGHT",
        "RLX_WGPU_NO_TILED_CONV",
        "RLX_WGPU_MATMUL_F32_ONLY",
        "RLX_WGPU_FORCE_COOP_F32",
    ] {
        mahbot_rlx_ir::env::set(key, "0");
    }
    mahbot_rlx_ir::env::set("RLX_WGPU_SHARD_CAP_MIB", "1048576");
    mahbot_rlx_ir::env::set("RLX_WGPU_CONV_IM2COL", "1");
    common::pin_tuning_cache_off("conv-gemm-coop-f32");
    if common::no_device() {
        return;
    }
    if !coop_f32_metal_available() {
        return;
    }
    for case in &CASES {
        let xs = common::fill(case.c_in * case.l, 7, 1, 13, 0.1, -0.6);
        let ws = common::fill(case.c_out * case.c_in * case.k, 5, 3, 11, 0.1, -0.5);
        let want = common::unit_conv_cpu_reference(graph(case), &xs, &ws);
        let k_total = case.c_in * case.k;
        mahbot_rlx_ir::env::set("RLX_WGPU_NO_COOP_F32", "0");
        let (steps_coop, got_coop, coop_dispatches, direct_dispatches) =
            compile_and_run(case, &xs, &ws);
        mahbot_rlx_ir::env::set("RLX_WGPU_NO_COOP_F32", "1");
        let (steps_base, got_base, base_dispatches, _) = compile_and_run(case, &xs, &ws);
        for (arm, steps) in [("arm", &steps_coop), ("base", &steps_base)] {
            assert!(
                steps.contains(&case.route),
                "{}: the {arm} must still reach {} (schedule {steps:?})",
                case.label,
                case.route
            );
        }
        assert_eq!(
            base_dispatches, 0,
            "{}: RLX_WGPU_NO_COOP_F32=1 must leave no cooperative dispatch",
            case.label
        );
        let _max_coop = common::assert_close_under(case.label, "cooperative", &got_coop, &want);
        let _max_base = common::assert_close_under(case.label, "wide", &got_base, &want);
        match case.coop {
            Some(true) => {
                assert_eq!(
                    coop_dispatches, 1,
                    "{}: the route's alignment admits this shape's GEMM (k = {}, n = {}, \
                     each % 8 = 0), so its one conv must dispatch the cooperative \
                     kernel once",
                    case.label, k_total, case.l
                );
                let want_direct = mahbot_rlx_wgpu::backend::coop_f32_direct_admitted(
                    0,
                    0xFFFF,
                    case.c_out as u32,
                    k_total as u32,
                    case.l as u32,
                    false,
                );
                assert_eq!(
                    direct_dispatches,
                    u64::from(want_direct),
                    "{}: the direct entry is exactly the route-scoped, whole-tile, \
                     epilogue-free form `coop_f32_direct_admitted` names",
                    case.label
                );
                let d = common::max_abs_diff(&got_coop, &got_base);
                assert!(
                    d < 2e-5,
                    "{}: cooperative vs wide max|Δ| {d:e} past the 2e-5 two conforming \
                     arms can differ by",
                    case.label
                );
            }
            Some(false) => {
                assert_arm_inert(
                    case,
                    coop_dispatches,
                    &got_coop,
                    &got_base,
                    "the alignment refuses this shape's GEMM, so today's kernel is the \
                     one it keeps",
                );
            }
            None => {
                assert_arm_inert(
                    case,
                    coop_dispatches,
                    &got_coop,
                    &got_base,
                    "this conv reaches no GEMM route, so the arm has nothing to switch",
                );
            }
        }
    }
    let case = &CASES[0];
    let xs = common::fill(case.c_in * case.l, 7, 1, 13, 0.1, -0.6);
    let ws = common::fill(case.c_out * case.c_in * case.k, 5, 3, 11, 0.1, -0.5);
    let want = common::unit_conv_cpu_reference(graph(case), &xs, &ws);
    mahbot_rlx_ir::env::set("RLX_WGPU_NO_COOP_F32", "0");
    mahbot_rlx_ir::env::set("RLX_WGPU_MATMUL_F32_ONLY", "1");
    let (steps, got, dispatches, _) = compile_and_run(case, &xs, &ws);
    mahbot_rlx_ir::env::set("RLX_WGPU_MATMUL_F32_ONLY", "0");
    assert!(
        steps.contains(&case.route),
        "{}: the route is unchanged by the pin (schedule {steps:?})",
        case.label
    );
    assert_eq!(
        dispatches, 0,
        "{}: RLX_WGPU_MATMUL_F32_ONLY=1 must keep the cooperative kernel away from \
         a shape its alignment admits",
        case.label
    );
    common::assert_close_under(case.label, "f32-only", &got, &want);
    let case = CASES
        .iter()
        .find(|c| c.label.starts_with("pointwise-n8-only "))
        .expect("the pointwise multiple-of-8-only case");
    let xs = common::fill(case.c_in * case.l, 7, 1, 13, 0.1, -0.6);
    let ws = common::fill(case.c_out * case.c_in * case.k, 5, 3, 11, 0.1, -0.5);
    let want = common::unit_conv_cpu_reference(graph(case), &xs, &ws);
    mahbot_rlx_ir::env::set("RLX_WGPU_FORCE_COOP_F32", "1");
    let (steps, got_forced, forced, _) = compile_and_run(case, &xs, &ws);
    mahbot_rlx_ir::env::set("RLX_WGPU_FORCE_COOP_F32", "0");
    let (_, got_off, off, _) = compile_and_run(case, &xs, &ws);
    assert!(
        steps.contains(&case.route),
        "{}: the route is unchanged by the force lever (schedule {steps:?})",
        case.label
    );
    assert_eq!(
        forced, 1,
        "{}: the route's own alignment admits this shape, so the lever — the same \
         widening it asks for — must leave that admission standing",
        case.label
    );
    assert_eq!(
        off, 1,
        "{}: with the lever off the shape keeps the kernel its own alignment admits, \
         which is why the lever moves nothing on this class",
        case.label
    );
    common::assert_close_under(case.label, "forced", &got_forced, &want);
    common::assert_close_under(case.label, "unforced", &got_off, &want);
    let case = CASES
        .iter()
        .find(|c| c.label.starts_with("im2col-unaligned "))
        .expect("the im2col output-column refusal");
    let xs = common::fill(case.c_in * case.l, 7, 1, 13, 0.1, -0.6);
    let ws = common::fill(case.c_out * case.c_in * case.k, 5, 3, 11, 0.1, -0.5);
    let want = common::unit_conv_cpu_reference(graph(case), &xs, &ws);
    mahbot_rlx_ir::env::set("RLX_WGPU_FORCE_COOP_F32", "1");
    let (steps, got_forced, forced, _) = compile_and_run(case, &xs, &ws);
    mahbot_rlx_ir::env::set("RLX_WGPU_FORCE_COOP_F32", "0");
    assert!(
        steps.contains(&case.route),
        "{}: the route is unchanged by the force lever (schedule {steps:?})",
        case.label
    );
    assert_eq!(
        forced, 0,
        "{}: RLX_WGPU_FORCE_COOP_F32=1 widens to the portable 8 this shape fails \
         (n % 8 = 2), so it keeps today's kernel",
        case.label
    );
    common::assert_close_under(case.label, "forced", &got_forced, &want);
    for l in [25usize, 19, 31] {
        let mut g = Graph::new("front_third_conv");
        let x = g.input("x", Shape::new(&[1, 480, 31, l], DType::F32));
        let w = g.param("w", Shape::new(&[512, 480, 3, 3], DType::F32));
        let y = g.conv2d(x, w, [3, 3], [2, 2], [1, 1], [1, 1], 1);
        g.set_outputs(vec![y]);
        let xs = common::fill(480 * 31 * l, 7, 1, 13, 0.1, -0.6);
        let ws = common::fill(512 * 480 * 9, 5, 3, 11, 0.1, -0.5);
        time_two_arms(g, &xs, &ws, "front third conv", "im2col_gpu");
    }
    let mut g = Graph::new("pointwise_n8_only");
    let x = g.input("x", Shape::new(&[1, 128, 1, 5000], DType::F32));
    let w = g.param("w", Shape::new(&[64, 128, 1, 1], DType::F32));
    let y = g.conv2d(x, w, [1, 1], [1, 1], [0, 0], [1, 1], 1);
    g.set_outputs(vec![y]);
    let xs = common::fill(128 * 5000, 7, 1, 13, 0.1, -0.6);
    let ws = common::fill(64 * 128, 5, 3, 11, 0.1, -0.5);
    time_two_arms(g, &xs, &ws, "pointwise 1×1", "conv1x1_gemm");
    for (n, want) in [(5000u32, 0u64), (5056, 1)] {
        let mut g = Graph::new("plain_matmul_n");
        let x = g.input("x", Shape::new(&[64, 256], DType::F32));
        let w = g.param("w", Shape::new(&[256, n as usize], DType::F32));
        let y = g.mm(x, w);
        g.set_outputs(vec![y]);
        let xs = common::fill(64 * 256, 7, 1, 13, 0.1, -0.6);
        let ws = common::fill(256 * n as usize, 5, 3, 11, 0.1, -0.5);
        let before = mahbot_rlx_wgpu::coop_f32_dispatch_count();
        let mut exe = WgpuExecutable::compile(g);
        exe.set_param("w", &ws);
        let _ = exe.run(&[("x", &xs)]);
        let dispatches = mahbot_rlx_wgpu::coop_f32_dispatch_count() - before;
        assert_eq!(
            dispatches,
            want,
            "a plain multiply with n = {n} (n % 32 = {}) must take the cooperative kernel \
             {want} time(s), as it did before the conv routes' widening",
            n % 32
        );
    }
    mahbot_rlx_ir::env::set("RLX_WGPU_NO_COOP_F32", "0");
}

fn conv_extent(g: &Graph) -> usize {
    g.node(g.outputs[0]).shape.dims()[2..]
        .iter()
        .map(|d| d.unwrap_static())
        .product()
}

fn time_two_arms(g: Graph, xs: &[f32], ws: &[f32], node: &str, route: &str) {
    let extent = conv_extent(&g);
    let label = &format!("{node} at extent {extent}");
    let want = common::unit_conv_cpu_reference(g.clone(), xs, ws);
    mahbot_rlx_ir::env::set("RLX_WGPU_NO_COOP_F32", "1");
    let mut wide = WgpuExecutable::compile(g.clone());
    wide.set_param("w", ws);
    mahbot_rlx_ir::env::set("RLX_WGPU_NO_COOP_F32", "0");
    let mut coop = WgpuExecutable::compile(g);
    coop.set_param("w", ws);
    let steps = coop.test_step_names();
    let arena = coop.test_arena_bytes();
    assert!(
        steps.contains(&route),
        "{label}: must reach {route} (schedule {steps:?})"
    );
    assert_eq!(
        arena,
        wide.test_arena_bytes(),
        "{label}: the plan must be the same on both arms — the cooperative kernel reads \
         both operands out of the f32 arena, so it adds no buffer of its own"
    );
    let before = mahbot_rlx_wgpu::coop_f32_dispatch_count();
    let got_coop = coop.run(&[("x", xs)]).remove(0);
    let dispatches = mahbot_rlx_wgpu::coop_f32_dispatch_count() - before;
    let got_wide = wide.run(&[("x", xs)]).remove(0);
    assert_eq!(
        dispatches,
        1,
        "{label}: a multiple-of-8 extent (extent % 8 = {}) must dispatch the \
         cooperative kernel once",
        extent % 8
    );
    common::assert_close_under(label, "cooperative", &got_coop, &want);
    common::assert_close_under(label, "wide", &got_wide, &want);
    let d = common::max_abs_diff(&got_coop, &got_wide);
    assert!(
        d < 2e-5,
        "{label}: cooperative vs wide max|Δ| {d:e} past the 2e-5 two conforming arms \
         can differ by"
    );
}
