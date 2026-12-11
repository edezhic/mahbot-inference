// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
mod common;

use common::{data, max_abs_diff, route_lock};
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};

const BAR: f32 = 1e-6;

fn shape(dims: &[usize]) -> Shape {
    Shape::new(dims, DType::F32)
}

fn gpu(g: &Graph, inputs: &[(&str, &[f32])]) -> Vec<f32> {
    Session::new(Device::Gpu)
        .compile(g.clone())
        .run(inputs)
        .remove(0)
}

fn arm_schedules(g: &Graph, switch: &str, fused: &str) -> (Vec<&'static str>, Vec<&'static str>) {
    let shipped = {
        let _on = mahbot_rlx_ir::env::RuntimeOverrides::install([(switch, "0")]);
        common::legalised_step_names(g)
    };
    let stood_down = {
        let _off = mahbot_rlx_ir::env::RuntimeOverrides::install([(switch, "1")]);
        common::legalised_step_names(g)
    };
    assert!(
        shipped.contains(&fused),
        "the shipped arm compiled no `{fused}` step ({shipped:?})"
    );
    assert!(
        !stood_down.contains(&fused),
        "{switch} left the `{fused}` step in the schedule ({stood_down:?})"
    );
    (shipped, stood_down)
}

fn agree(name: &str, g: &Graph, switch: &str, fused: &str, run: impl Fn() -> Vec<f32>) {
    let (_shipped, _stood_down) = arm_schedules(g, switch, fused);
    let native = {
        let _on = mahbot_rlx_ir::env::RuntimeOverrides::install([(switch, "0")]);
        run()
    };
    let expanded = {
        let _off = mahbot_rlx_ir::env::RuntimeOverrides::install([(switch, "1")]);
        run()
    };
    let d = max_abs_diff(&expanded, &native);
    assert!(
        d < BAR,
        "{name}: the stand-down moved a value (max_abs {d:e} against the fused step)"
    );
}

#[test]
fn the_swiglu_stand_down_computes_the_fused_steps_numbers() {
    if common::no_gpu_device() {
        return;
    }
    let _gate = route_lock();
    for gate_first in [false, true] {
        let mut g = Graph::new("swiglu_standdown");
        let x = g.input("x", shape(&[2, 8]));
        let y = g.add_node(
            Op::FusedSwiGLU {
                cast_to: None,
                gate_first,
            },
            vec![x],
            shape(&[2, 4]),
        );
        g.set_outputs(vec![y]);
        let x = data(16, 0.019, gate_first);
        agree(
            if gate_first {
                "fused_swiglu_gate_first"
            } else {
                "fused_swiglu_up_first"
            },
            &g,
            "RLX_WGPU_NO_FUSED_SWIGLU",
            "fused_swiglu",
            || gpu(&g, &[("x", &x)]),
        );
    }
}

#[test]
fn the_residual_rms_stand_down_computes_the_fused_steps_numbers() {
    if common::no_gpu_device() {
        return;
    }
    let _gate = route_lock();
    let mut g = Graph::new("residual_rms_standdown");
    let x = g.input("x", shape(&[2, 16]));
    let residual = g.input("residual", shape(&[2, 16]));
    let gamma = g.param("gamma", shape(&[16]));
    let beta = g.param("beta", shape(&[16]));
    let y = g.add_node(
        Op::FusedResidualRmsNorm {
            has_bias: false,
            eps: 1e-6,
        },
        vec![x, residual, gamma, beta],
        shape(&[2, 16]),
    );
    g.set_outputs(vec![y]);
    let x = data(32, 0.011, false);
    let residual = data(32, 0.013, true);
    let gamma: Vec<f32> = (0..16).map(|i| 0.5 + i as f32 * 0.05).collect();
    let beta: Vec<f32> = (0..16).map(|i| 0.1 - i as f32 * 0.01).collect();
    agree(
        "fused_residual_rms",
        &g,
        "RLX_WGPU_NO_FUSED_RESIDUAL_RMS",
        "fused_residual_rms_norm",
        || {
            let mut c = Session::new(Device::Gpu).compile(g.clone());
            c.set_param("gamma", &gamma);
            c.set_param("beta", &beta);
            c.run(&[("x", &x), ("residual", &residual)]).remove(0)
        },
    );
}
