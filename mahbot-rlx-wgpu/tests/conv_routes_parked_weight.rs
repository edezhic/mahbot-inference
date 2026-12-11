// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Op::Conv` when its weight is parked in the separate weight buffer.

use mahbot_rlx_ir::Graph;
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
    parked_fallbacks: usize,
}

const PREVIOUS_ROUTE: &str = "conv2d";

const ACCELERATED_ROUTES: [&str; 3] = ["im2col_gpu", "conv2d_tiled", "conv1x1_gemm"];

const CASES: [Case; 4] = [
    Case {
        label: "im2col-qualifying [1,64,1,2048] k=[1,7] p=[0,3] 64→64",
        c_in: 64,
        c_out: 64,
        l: 2048,
        k: 7,
        p: 3,
        route: "im2col_gpu",
        parked_fallbacks: 1,
    },
    Case {
        label: "mirrored-route [1,64,1,300] k=[1,7] p=[0,3] 64→32",
        c_in: 64,
        c_out: 32,
        l: 300,
        k: 7,
        p: 3,
        route: "conv2d_tiled",
        parked_fallbacks: 0,
    },
    Case {
        label: "pointwise [1,128,1,8192] k=[1,1] p=[0,0] 128→64",
        c_in: 128,
        c_out: 64,
        l: 8192,
        k: 1,
        p: 0,
        route: "conv1x1_gemm",
        parked_fallbacks: 0,
    },
    Case {
        label: "pointwise-below-its-own-bar [1,128,1,3000] k=[1,1] p=[0,0] 128→64",
        c_in: 128,
        c_out: 64,
        l: 3000,
        k: 1,
        p: 0,
        route: "conv2d",
        parked_fallbacks: 0,
    },
];

fn graph(case: &Case) -> Graph {
    common::unit_conv_graph(
        "conv_routes_parked_weight",
        case.c_in,
        case.c_out,
        case.l,
        case.k,
        case.p,
        1,
    )
}

fn compile_and_run(
    case: &Case,
    xs: &[f32],
    ws: &[f32],
) -> (Vec<&'static str>, bool, Vec<f32>, usize) {
    let mut exe = WgpuExecutable::compile(graph(case));
    exe.set_param("w", ws);
    let steps = exe.test_step_names();
    let safe = exe.test_all_steps_safe_for_active_extent();
    let fallbacks = exe.im2col_fallbacks();
    (steps, safe, exe.run(&[("x", xs)]).remove(0), fallbacks)
}

#[test]
fn a_parked_conv_weight_keeps_the_conv_values_right() {
    for key in [
        "RLX_WGPU_FORCE_HOST",
        "RLX_WGPU_DISCRETE_HOST",
        "RLX_WGPU_SHARD_GPU",
        "RLX_WGPU_ALLOW_SHARD",
    ] {
        mahbot_rlx_ir::env::set(key, "0");
    }
    mahbot_rlx_ir::env::set("RLX_WGPU_SHARD_CAP_MIB", "1048576");
    if common::no_device() {
        return;
    }
    mahbot_rlx_ir::env::set("RLX_WGPU_CONV_IM2COL", "1");
    for case in &CASES {
        let xs = common::fill(case.c_in * case.l, 7, 1, 13, 0.1, -0.6);
        let ws = common::fill(case.c_out * case.c_in * case.k, 5, 3, 11, 0.1, -0.5);
        let want = common::unit_conv_cpu_reference(graph(case), &xs, &ws);
        mahbot_rlx_ir::env::unset("RLX_WGPU_ALL_PARAMS_WEIGHT");
        let (steps, safe, got, fallbacks) = compile_and_run(case, &xs, &ws);
        assert!(
            steps.contains(&case.route),
            "{}: shape does not reach {} (routes taken: {steps:?})",
            case.label,
            case.route
        );
        assert_eq!(
            safe,
            matches!(case.route, "conv2d_tiled" | "conv2d"),
            "{}: active-extent availability must follow the {} route (schedule {steps:?})",
            case.label,
            case.route
        );
        assert_eq!(
            fallbacks, 0,
            "{}: a shape that routes must count no im2col fallback",
            case.label
        );
        let _max = common::assert_close_under(case.label, "arena", &got, &want);
        mahbot_rlx_ir::env::set("RLX_WGPU_ALL_PARAMS_WEIGHT", "1");
        let (steps, _, got, fallbacks) = compile_and_run(case, &xs, &ws);
        for route in ACCELERATED_ROUTES {
            assert!(
                !steps.contains(&route),
                "{}: a parked weight must keep the {route} route away, \
                 but the schedule was {steps:?}",
                case.label
            );
        }
        assert!(
            steps.contains(&PREVIOUS_ROUTE),
            "{}: a parked weight must keep the previous direct {PREVIOUS_ROUTE} route, \
             but the schedule was {steps:?}",
            case.label
        );
        assert_eq!(
            fallbacks, case.parked_fallbacks,
            "{}: a parked weight must report the fallback count for this shape \
             (schedule {steps:?})",
            case.label
        );
        let _max = common::assert_close_under(case.label, "parked", &got, &want);
    }
}
