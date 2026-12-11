// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use mahbot_rlx_ir::{DType, Graph, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

mod common;

struct Case {
    label: &'static str,
    c_in: usize,
    c_out: usize,
    h: usize,
    w: usize,
    k: [usize; 2],
    s: [usize; 2],
    p: [usize; 2],
    chunks: usize,
}

const CASES: &[Case] = &[
    Case {
        label: "front conv 480->480 [480,32,192] k3 s2 p1",
        c_in: 480,
        c_out: 480,
        h: 32,
        w: 192,
        k: [3, 3],
        s: [2, 2],
        p: [1, 1],
        chunks: 2,
    },
    Case {
        label: "lift 256->64 [256,1,4096] k7",
        c_in: 256,
        c_out: 64,
        h: 1,
        w: 4096,
        k: [1, 7],
        s: [1, 1],
        p: [0, 3],
        chunks: 2,
    },
];

impl Case {
    fn out_hw(&self) -> (usize, usize) {
        let axis = |size: usize, k: usize, s: usize, p: usize| {
            mahbot_rlx_ir::shape::conv2d_spatial_output(size, k, s, p, 1)
        };
        (
            axis(self.h, self.k[0], self.s[0], self.p[0]),
            axis(self.w, self.k[1], self.s[1], self.p[1]),
        )
    }
    fn whole_panel(&self) -> u64 {
        let (h_out, w_out) = self.out_hw();
        (self.c_in * self.k[0] * self.k[1]) as u64 * (h_out * w_out) as u64 * 4
    }
}

fn graph(case: &Case) -> Graph {
    let mut g = Graph::new("conv_im2col_chunk_parity");
    let x = g.input("x", Shape::new(&[1, case.c_in, case.h, case.w], DType::F32));
    let w = g.param(
        "w",
        Shape::new(&[case.c_out, case.c_in, case.k[0], case.k[1]], DType::F32),
    );
    let y = g.conv2d(x, w, case.k, case.s, case.p, [1, 1], 1);
    g.set_outputs(vec![y]);
    g
}

const BUDGET: u64 = 16 * 1024 * 1024;

fn route_switches() {
    common::neutralise_device_route_env();
    for key in [
        "RLX_WGPU_NO_TILED_CONV",
        "RLX_WGPU_CONV_HOST",
        "RLX_WGPU_MATMUL_F32_ONLY",
        "RLX_WGPU_FORCE_COOP_F32",
        "RLX_WGPU_NO_COOP_F32",
    ] {
        mahbot_rlx_ir::env::set(key, "0");
    }
    mahbot_rlx_ir::env::set("RLX_WGPU_CONV_IM2COL", "1");
    mahbot_rlx_ir::env::set("RLX_WGPU_IM2COL_MIN_SPATIAL", "1");
    mahbot_rlx_ir::env::set("RLX_WGPU_IM2COL_MIN_COUT", "64");
    mahbot_rlx_ir::env::set("RLX_WGPU_IM2COL_MIN_K", "256");
    common::pin_tuning_cache_off("conv-im2col-chunk");
}

fn arm(case: &Case, ws: &[f32], budget: Option<u64>) -> WgpuExecutable {
    match budget {
        Some(bytes) => mahbot_rlx_ir::env::set("RLX_WGPU_IM2COL_PANEL_BYTES", bytes.to_string()),
        None => mahbot_rlx_ir::env::unset("RLX_WGPU_IM2COL_PANEL_BYTES"),
    }
    mahbot_rlx_wgpu::reload_runtime_config();
    let mut exe = WgpuExecutable::compile(graph(case));
    exe.set_param("w", ws);
    exe
}

fn count(steps: &[&'static str], name: &str) -> usize {
    steps.iter().filter(|s| **s == name).count()
}

#[test]
fn a_chunked_panel_moves_no_number_and_no_route() {
    let _routes = common::route_lock();
    route_switches();
    if common::no_device() {
        return;
    }
    let _device = mahbot_rlx_wgpu::device::adapter_name().unwrap_or_else(|| "wgpu".into());
    for case in CASES {
        let ws = common::ramp(1, case.c_out * case.c_in * case.k[0] * case.k[1], 0.11);
        let x = common::ramp(1, case.c_in * case.h * case.w, 0.37);
        let whole_panel = case.whole_panel();
        assert!(
            whole_panel > BUDGET,
            "{}: the fixture's panel is past one chunk, or it proves nothing",
            case.label
        );
        let before = (
            mahbot_rlx_wgpu::coop_f32_dispatch_count(),
            mahbot_rlx_wgpu::coop_f32_direct_dispatch_count(),
        );
        let mut whole = arm(case, &ws, Some(0));
        let whole_steps = whole.test_step_names();
        let whole_scratch = whole.test_scratch_bytes();
        let out_whole = whole.run(&[("x", &x)]).remove(0);
        let whole_coop = (
            mahbot_rlx_wgpu::coop_f32_dispatch_count() - before.0,
            mahbot_rlx_wgpu::coop_f32_direct_dispatch_count() - before.1,
        );
        let before = (
            mahbot_rlx_wgpu::coop_f32_dispatch_count(),
            mahbot_rlx_wgpu::coop_f32_direct_dispatch_count(),
        );
        let mut capped = arm(case, &ws, None);
        let capped_steps = capped.test_step_names();
        let capped_scratch = capped.test_scratch_bytes();
        let out_capped = capped.run(&[("x", &x)]).remove(0);
        let capped_coop = (
            mahbot_rlx_wgpu::coop_f32_dispatch_count() - before.0,
            mahbot_rlx_wgpu::coop_f32_direct_dispatch_count() - before.1,
        );
        assert_eq!(
            count(&whole_steps, "im2col_gpu"),
            1,
            "{}: the uncapped arm gathers the whole panel once ({whole_steps:?})",
            case.label
        );
        assert_eq!(
            (
                count(&capped_steps, "im2col_gpu"),
                count(&capped_steps, "matmul")
            ),
            (case.chunks, case.chunks),
            "{}: one gather and one GEMM per chunk, and no fallback ({capped_steps:?})",
            case.label
        );
        assert_eq!(
            count(&capped_steps, "conv2d") + count(&capped_steps, "conv2d_tiled"),
            0,
            "{}: the cut does not push a conv off the panel route ({capped_steps:?})",
            case.label
        );
        assert_eq!(
            whole_scratch,
            whole_panel.div_ceil(256) * 256,
            "{}: the uncapped tail is the whole panel, 256-byte aligned",
            case.label
        );
        assert!(
            capped_scratch <= BUDGET,
            "{}: the cut's tail fits the budget ({capped_scratch} B)",
            case.label
        );
        assert!(
            capped_scratch < whole_scratch,
            "{}: and it is smaller than the reservation it replaces ({capped_scratch} vs \
             {whole_scratch} B)",
            case.label
        );
        common::assert_bit_identical(
            &out_capped,
            &out_whole,
            &format!("{}: chunked against whole-panel output", case.label),
        );
        assert_eq!(
            capped_coop,
            (
                whole_coop.0 * case.chunks as u64,
                whole_coop.1 * case.chunks as u64
            ),
            "{}: every chunk dispatches the kernel the whole extent takes — {} against {} \
             cooperative dispatches ({:?} vs {:?})",
            case.label,
            capped_coop.0,
            whole_coop.0,
            capped_steps,
            whole_steps
        );
    }
}
