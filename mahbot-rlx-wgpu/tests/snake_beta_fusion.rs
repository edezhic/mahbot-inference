// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
mod common;

use common::{max_abs_diff, ramp, route_lock};
use mahbot_rlx_ir::op::{Activation, BinaryOp};
use mahbot_rlx_ir::{DType, Graph, GraphExt, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

const NO_SNAKE_BETA: &str = "RLX_WGPU_NO_SNAKE_BETA";
const SNAKE_BAR: f32 = 1e-6;
const C: usize = 8;
const L: usize = 16;

fn snake_chain(
    g: &mut Graph,
    x: mahbot_rlx_ir::NodeId,
    alpha: mahbot_rlx_ir::NodeId,
    beta: mahbot_rlx_ir::NodeId,
    full: &Shape,
) -> mahbot_rlx_ir::NodeId {
    let arg = g.add_node(Op::Binary(BinaryOp::Mul), vec![alpha, x], full.clone());
    let s = g.add_node(Op::Activation(Activation::Sin), vec![arg], full.clone());
    let s2 = g.add_node(Op::Binary(BinaryOp::Mul), vec![s, s], full.clone());
    let scale = g.add_node(Op::Binary(BinaryOp::Mul), vec![beta, s2], full.clone());
    g.add_node(Op::Binary(BinaryOp::Add), vec![x, scale], full.clone())
}

fn snake_graph(alpha_full_shape: bool, bias: bool) -> Graph {
    let f = DType::F32;
    let full = Shape::new(&[1, C, 1, L], f);
    let per_channel = Shape::new(&[1, C, 1, 1], f);
    let mut g = Graph::new("snake_beta");
    let src = g.input("x", full.clone());
    let alpha = g.param(
        "alpha",
        if alpha_full_shape {
            full.clone()
        } else {
            per_channel.clone()
        },
    );
    let beta = g.param("beta", per_channel.clone());
    let x = if bias {
        let b = g.param("bias", per_channel);
        g.add(src, b)
    } else {
        src
    };
    let out = snake_chain(&mut g, x, alpha, beta, &full);
    g.set_outputs(vec![out]);
    g
}

fn snake_graph_with_a_param_addend() -> Graph {
    let f = DType::F32;
    let full = Shape::new(&[1, C, 1, L], f);
    let per_channel = Shape::new(&[1, C, 1, 1], f);
    let mut g = Graph::new("snake_beta_param_addend");
    let conv = g.param("conv", full.clone());
    let alpha = g.param("alpha", per_channel.clone());
    let beta = g.param("beta", per_channel.clone());
    let b = g.param("bias", per_channel);
    let x = g.add(conv, b);
    let out = snake_chain(&mut g, x, alpha, beta, &full);
    g.set_outputs(vec![out]);
    g
}

fn inputs() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let x = ramp(1, C * L, 0.7).iter().map(|v| v * 2.0).collect();
    let alpha = (0..C).map(|c| (c as f32 - 4.0) * 0.35).collect();
    let beta = (0..C).map(|c| 0.2 + 0.05 * c as f32).collect();
    let bias = (0..C).map(|c| 0.1 * (c as f32) - 0.35).collect();
    (x, alpha, beta, bias)
}

use std::collections::BTreeMap;

fn alpha_values(g: &Graph, per_channel: Vec<f32>) -> Vec<f32> {
    let declared = g
        .param_id("alpha")
        .and_then(|id| g.node(id).shape.num_elements())
        .unwrap_or(per_channel.len());
    if declared == per_channel.len() {
        per_channel
    } else {
        per_channel
            .iter()
            .flat_map(|&a| std::iter::repeat_n(a, declared / per_channel.len()))
            .collect()
    }
}

fn run_gpu_all(g: Graph, switch: Option<bool>) -> (BTreeMap<&'static str, usize>, Vec<Vec<f32>>) {
    if let Some(on) = switch {
        mahbot_rlx_ir::env::set(NO_SNAKE_BETA, if on { "1" } else { "0" });
    }
    let has_bias = g.param_id("bias").is_some();
    let has_conv = g.param_id("conv").is_some();
    let has_x = g.input_id("x").is_some();
    let (x, alpha, beta, bias) = inputs();
    let alpha = alpha_values(&g, alpha);
    let mut exe = WgpuExecutable::compile(g);
    exe.set_param("alpha", &alpha);
    exe.set_param("beta", &beta);
    if has_bias {
        exe.set_param("bias", &bias);
    }
    if has_conv {
        exe.set_param("conv", &x);
    }
    let kinds = exe.step_kind_counts();
    let declared: Vec<(&str, &[f32])> = if has_x {
        vec![("x", x.as_slice())]
    } else {
        Vec::new()
    };
    (kinds, exe.run(&declared))
}

fn run_gpu(g: Graph, switch: Option<bool>) -> (BTreeMap<&'static str, usize>, Vec<f32>) {
    let (kinds, mut out) = run_gpu_all(g, switch);
    (kinds, out.remove(0))
}

fn run_cpu_all(g: Graph) -> Vec<Vec<f32>> {
    let has_bias = g.param_id("bias").is_some();
    let has_conv = g.param_id("conv").is_some();
    let has_x = g.input_id("x").is_some();
    let (x, alpha, beta, bias) = inputs();
    let alpha = alpha_values(&g, alpha);
    let mut s = Session::new(Device::Cpu).compile(g);
    s.set_param("alpha", &alpha);
    s.set_param("beta", &beta);
    if has_bias {
        s.set_param("bias", &bias);
    }
    if has_conv {
        s.set_param("conv", &x);
    }
    let declared: Vec<(&str, &[f32])> = if has_x {
        vec![("x", x.as_slice())]
    } else {
        Vec::new()
    };
    s.run(&declared)
}

fn run_cpu(g: Graph) -> Vec<f32> {
    run_cpu_all(g).remove(0)
}

#[test]
fn the_chain_is_one_snake_beta_step_and_five_under_the_switch() {
    if common::no_device() {
        return;
    }
    let _guard = route_lock();
    let (fused, _) = run_gpu(snake_graph(false, false), Some(false));
    assert_eq!(
        fused.get("snake_beta").copied().unwrap_or(0),
        1,
        "the snake must be one step; schedule = {fused:?}"
    );
    assert_eq!(
        (
            fused.get("binary").copied().unwrap_or(0),
            fused.get("unary").copied().unwrap_or(0)
        ),
        (0, 0),
        "no node of the chain may keep its own dispatch; schedule = {fused:?}"
    );
    let (unfused, _) = run_gpu(snake_graph(false, false), Some(true));
    assert_eq!(
        unfused.get("snake_beta").copied().unwrap_or(0),
        0,
        "`{NO_SNAKE_BETA}=1` must stand the fold down; schedule = {unfused:?}"
    );
    assert_eq!(
        (
            unfused.get("binary").copied().unwrap_or(0),
            unfused.get("unary").copied().unwrap_or(0)
        ),
        (4, 1),
        "the chain is 4 `Mul`/`Add` steps and one `Sin`; schedule = {unfused:?}"
    );
    mahbot_rlx_ir::env::set("RLX_WGPU_FORCE_HOST", "1");
    let (hosted, hosted_out) = run_gpu(snake_graph(false, false), Some(false));
    mahbot_rlx_ir::env::unset("RLX_WGPU_FORCE_HOST");
    assert_eq!(
        hosted.get("snake_beta").copied().unwrap_or(0),
        0,
        "`RLX_WGPU_FORCE_HOST=1` must keep the chain's own (hosted) steps; \
         schedule = {hosted:?}"
    );
    let want = run_cpu(snake_graph(false, false));
    let hosted_diff = max_abs_diff(&hosted_out, &want);
    assert!(
        hosted_diff <= SNAKE_BAR,
        "the hosted chain vs cpu: max abs diff {hosted_diff:e} > {SNAKE_BAR:e}"
    );
    mahbot_rlx_ir::env::unset(NO_SNAKE_BETA);
}

#[test]
fn the_fused_answer_is_the_chain_answer() {
    if common::no_device() {
        return;
    }
    let _guard = route_lock();
    let (_, fused) = run_gpu(snake_graph(false, false), Some(false));
    let (_, unfused) = run_gpu(snake_graph(false, false), Some(true));
    let want = run_cpu(snake_graph(false, false));
    mahbot_rlx_ir::env::unset(NO_SNAKE_BETA);
    assert_eq!(fused.len(), C * L, "one output over the whole tensor");
    let fused_diff = max_abs_diff(&fused, &want);
    let unfused_diff = max_abs_diff(&unfused, &want);
    assert!(
        fused_diff <= SNAKE_BAR,
        "fused snake vs cpu: max abs diff {fused_diff:e} > {SNAKE_BAR:e}"
    );
    assert!(
        unfused_diff <= SNAKE_BAR,
        "five-step snake vs cpu: max abs diff {unfused_diff:e} > {SNAKE_BAR:e}"
    );
    let x_only_diff = max_abs_diff(&fused, &inputs().0);
    assert!(
        x_only_diff > SNAKE_BAR,
        "the fixture must show the snake's own term; `x` alone is \
         {x_only_diff:e} from the answer"
    );
}

#[test]
fn a_parked_addend_declines_the_bias_fold() {
    if common::no_device() {
        return;
    }
    let _guard = route_lock();
    let (arena_kinds, _) = run_gpu(snake_graph_with_a_param_addend(), Some(false));
    assert_eq!(
        arena_kinds.get("binary").copied().unwrap_or(0),
        0,
        "an in-arena addend must fold the bias `Add`; schedule = {arena_kinds:?}"
    );
    mahbot_rlx_ir::env::set("RLX_WGPU_ALL_PARAMS_WEIGHT", "1");
    let (kinds, got) = run_gpu(snake_graph_with_a_param_addend(), Some(false));
    mahbot_rlx_ir::env::unset("RLX_WGPU_ALL_PARAMS_WEIGHT");
    let want = run_cpu(snake_graph_with_a_param_addend());
    assert_eq!(
        kinds.get("snake_beta").copied().unwrap_or(0),
        1,
        "the snake itself still folds; schedule = {kinds:?}"
    );
    assert_eq!(
        kinds.get("binary").copied().unwrap_or(0),
        1,
        "a parked addend keeps the bias `Add`'s own step; schedule = {kinds:?}"
    );
    let diff = max_abs_diff(&got, &want);
    assert!(
        diff <= SNAKE_BAR,
        "parked addend vs cpu: max abs diff {diff:e} > {SNAKE_BAR:e}"
    );
}
