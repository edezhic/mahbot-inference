// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use mahbot_rlx_ir::{DType, Graph, Shape};
use mahbot_rlx_runtime::{Device, Session};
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
}

const CASES: &[Case] = &[
    Case {
        label: "front conv [n,1,128,76] 1->480 k=3 s=2 p=1",
        c_in: 1,
        c_out: 480,
        h: 128,
        w: 76,
        k: [3, 3],
        s: [2, 2],
        p: [1, 1],
    },
    Case {
        label: "channel-heavy [n,480,32,19] 480->480 k=3 s=2 p=1",
        c_in: 480,
        c_out: 480,
        h: 32,
        w: 19,
        k: [3, 3],
        s: [2, 2],
        p: [1, 1],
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
    fn in_per_image(&self) -> usize {
        self.c_in * self.h * self.w
    }
    fn out_per_image(&self) -> usize {
        let (h, w) = self.out_hw();
        self.c_out * h * w
    }
    fn weight_len(&self) -> usize {
        self.c_out * self.c_in * self.k[0] * self.k[1]
    }
}

fn graph(case: &Case, batch: usize) -> Graph {
    let mut g = Graph::new("conv_batched_im2col_parity");
    let x = g.input(
        "x",
        Shape::new(&[batch, case.c_in, case.h, case.w], DType::F32),
    );
    let w = g.param(
        "w",
        Shape::new(&[case.c_out, case.c_in, case.k[0], case.k[1]], DType::F32),
    );
    let y = g.conv2d(x, w, case.k, case.s, case.p, [1, 1], 1);
    g.set_outputs(vec![y]);
    g
}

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
    mahbot_rlx_ir::env::set("RLX_WGPU_IM2COL_MIN_K", "1");
    common::pin_tuning_cache_off("conv-batched-im2col");
    mahbot_rlx_wgpu::reload_runtime_config();
}

fn count(steps: &[&'static str], name: &str) -> usize {
    steps.iter().filter(|s| **s == name).count()
}

fn image_block(v: &[f32], img: usize, per_image: usize) -> &[f32] {
    &v[img * per_image..(img + 1) * per_image]
}

#[test]
fn a_batched_im2col_conv_keeps_the_route_and_each_image_in_its_own_rows() {
    let _routes = common::route_lock();
    route_switches();
    if common::no_device() {
        return;
    }
    let _device = mahbot_rlx_wgpu::device::adapter_name().unwrap_or_else(|| "wgpu".into());
    for case in CASES {
        let ws = common::ramp(1, case.weight_len(), 0.11);
        let a = common::ramp(1, case.in_per_image(), 0.37);
        let b = common::ramp(1, case.in_per_image(), 0.53);
        let b2 = common::ramp(1, case.in_per_image(), 0.71);
        let two: Vec<f32> = a.iter().chain(&b).copied().collect();
        let one = a.clone();
        let mut exe1 = WgpuExecutable::compile(graph(case, 1));
        exe1.set_param("w", &ws);
        let steps1 = exe1.test_step_names();
        let mut exe2 = WgpuExecutable::compile(graph(case, 2));
        exe2.set_param("w", &ws);
        let steps2 = exe2.test_step_names();
        let (_h_out, _w_out) = case.out_hw();
        assert!(
            count(&steps2, "im2col_gpu") >= 1,
            "{}: batch 2 lost the panel route ({steps2:?})",
            case.label
        );
        assert!(
            count(&steps1, "im2col_gpu") >= 1,
            "{}: batch 1 does not take the panel route ({steps1:?})",
            case.label
        );
        if case.c_in == 1 {
            assert_eq!(
                count(&steps2, "im2col_gpu"),
                1,
                "{}: one conv, one panel step",
                case.label
            );
            assert_eq!(
                count(&steps2, "matmul"),
                1,
                "{}: one conv, one panel GEMM",
                case.label
            );
        }
        let gpu2 = exe2.run(&[("x", &two)]).remove(0);
        let mut cpu = Session::new(Device::Cpu).compile(graph(case, 2));
        cpu.set_param("w", &ws);
        let cpu2 = cpu.run(&[("x", &two)]).remove(0);
        assert_eq!(gpu2.len(), 2 * case.out_per_image());
        let _whole = common::assert_close_under(case.label, "gpu batch 2", &gpu2, &cpu2);
        let per_out = case.out_per_image();
        let _d0 = common::max_abs_diff(
            image_block(&gpu2, 0, per_out),
            image_block(&cpu2, 0, per_out),
        );
        let _d1 = common::max_abs_diff(
            image_block(&gpu2, 1, per_out),
            image_block(&cpu2, 1, per_out),
        );
        let two_b2: Vec<f32> = a.iter().chain(&b2).copied().collect();
        let gpu2_b2 = exe2.run(&[("x", &two_b2)]).remove(0);
        common::assert_bit_identical(
            image_block(&gpu2, 0, per_out),
            image_block(&gpu2_b2, 0, per_out),
            &format!("{}: image 0 moved when image 1 changed", case.label),
        );
        let gpu1 = exe1.run(&[("x", &one)]).remove(0);
        let _d_batch = common::assert_close_under(
            case.label,
            "gpu batch 2 image 0 vs batch 1",
            image_block(&gpu2, 0, per_out),
            &gpu1,
        );
    }
}
