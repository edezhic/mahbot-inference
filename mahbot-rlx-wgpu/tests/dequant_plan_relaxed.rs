// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use mahbot_rlx_compile::memory::{GuardedPlanner, plan_memory_with_dequant_guard};
use mahbot_rlx_ir::op::Activation;
use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_ir::{DType, Graph, GraphExt, NodeId, Op, Shape};
use mahbot_rlx_runtime::{CompiledGraph, Device, Session};

const F: DType = DType::F32;

#[test]
fn no_packed_multiply_route_defers_a_host_read() {
    assert!(
        !mahbot_rlx_wgpu::gguf_gpu::dequant_route_defers_host_read(),
        "a packed multiply route now defers its host read, so the deferred-host pin is live \
         again and the relaxed plan goldens are stale"
    );
}

const LAYERS: usize = 2;
const WINDOW: usize = 8;
const CTX: usize = 32;
const HIDDEN: usize = 256;
const INTER: usize = 512;

const REPS: usize = 15;

fn feed(n: usize, step: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32) * step).sin()).collect()
}

fn w_row(k: usize, n: usize) -> Vec<f32> {
    (0..k * n)
        .map(|i| ((i as f32) * 0.011).sin() * 0.5)
        .collect()
}

fn dmm(
    g: &mut Graph,
    x: NodeId,
    name: &str,
    scheme: QuantScheme,
    ggml: mahbot_rlx_gguf::GgmlType,
    k: usize,
    n: usize,
    weights: &mut Vec<(String, Vec<u8>)>,
) -> NodeId {
    let bytes = n * (k / scheme.gguf_block_size() as usize) * scheme.gguf_block_bytes() as usize;
    let w = g.param(name, Shape::new(&[bytes], DType::U8));
    weights.push((
        name.to_string(),
        mahbot_rlx_gguf::quantize(&w_row(k, n), ggml).expect("quantize"),
    ));
    g.add_node(
        Op::DequantMatMul { scheme },
        vec![x, w],
        Shape::new(&[WINDOW, n], F),
    )
}

struct Built {
    graph: Graph,
    weights: Vec<(String, Vec<u8>)>,
    gammas: Vec<String>,
}

fn decode_graph() -> Built {
    let h = HIDDEN;
    let mut g = Graph::new("wgpu_dequant_plan_relaxed");
    let mut weights = Vec::new();
    let mut gammas = Vec::new();
    let k_cache = g.input("k_cache", Shape::new(&[CTX, h], F));
    let v_cache = g.input("v_cache", Shape::new(&[CTX, h], F));
    let x_in = g.input("x", Shape::new(&[WINDOW, h], F));
    let kw = g.narrow_(k_cache, 0, 0, WINDOW);
    let vw = g.narrow_(v_cache, 0, 0, WINDOW);
    let mut x = x_in;
    for l in 0..LAYERS {
        let g1 = g.param(format!("L{l}.g1"), Shape::new(&[h], F));
        let g2 = g.param(format!("L{l}.g2"), Shape::new(&[h], F));
        gammas.push(format!("L{l}.g1"));
        gammas.push(format!("L{l}.g2"));
        let xn = g.rms_norm(x, g1, g1, 1e-5);
        let q = dmm(
            &mut g,
            xn,
            &format!("L{l}.wq"),
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            h,
            h,
            &mut weights,
        );
        let k = dmm(
            &mut g,
            xn,
            &format!("L{l}.wk"),
            QuantScheme::GgufQ6K,
            mahbot_rlx_gguf::GgmlType::Q6K,
            h,
            h,
            &mut weights,
        );
        let v = dmm(
            &mut g,
            xn,
            &format!("L{l}.wv"),
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            h,
            h,
            &mut weights,
        );
        let qk = g.add(q, k);
        let s = g.add(qk, v);
        let o = dmm(
            &mut g,
            s,
            &format!("L{l}.wo"),
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            h,
            h,
            &mut weights,
        );
        let hres = g.add(x, o);
        let xn2 = g.rms_norm(hres, g2, g2, 1e-5);
        let gate = dmm(
            &mut g,
            xn2,
            &format!("L{l}.wg"),
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            h,
            INTER,
            &mut weights,
        );
        let up = dmm(
            &mut g,
            xn2,
            &format!("L{l}.wu"),
            QuantScheme::GgufQ6K,
            mahbot_rlx_gguf::GgmlType::Q6K,
            h,
            INTER,
            &mut weights,
        );
        let act = g.silu(gate);
        let prod = g.mul(act, up);
        let down = dmm(
            &mut g,
            prod,
            &format!("L{l}.wd"),
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            INTER,
            h,
            &mut weights,
        );
        x = g.add(hres, down);
    }
    let xk = g.add(x, kw);
    let out = g.add(xk, vw);
    g.set_outputs(vec![out]);
    Built {
        graph: g,
        weights,
        gammas,
    }
}

fn nanos(c: &mut CompiledGraph, inputs: &[(&str, &[f32])]) -> u128 {
    let start = mahbot_rlx_runtime::Tick::now();
    let _ = c.run(inputs);
    u128::from(mahbot_rlx_runtime::Tick::now().elapsed_ns(start))
}

fn min_median_max(mut t: Vec<u128>) -> (u128, u128, u128) {
    t.sort_unstable();
    (t[0], t[t.len() / 2], t[t.len() - 1])
}

fn time_pair(
    a: &mut CompiledGraph,
    b: &mut CompiledGraph,
    runs: &[(&str, &[f32])],
) -> (u128, u128, u128, u128, u128, u128) {
    let _ = a.run(runs);
    let _ = b.run(runs);
    let (mut ta, mut tb) = (Vec::with_capacity(REPS), Vec::with_capacity(REPS));
    for i in 0..REPS {
        if i % 2 == 0 {
            ta.push(nanos(a, runs));
            tb.push(nanos(b, runs));
        } else {
            tb.push(nanos(b, runs));
            ta.push(nanos(a, runs));
        }
    }
    let (a_min, a_med, a_max) = min_median_max(ta);
    let (b_min, b_med, b_max) = min_median_max(tb);
    (a_min, a_med, a_max, b_min, b_med, b_max)
}

fn assert_device_routes(r: &mahbot_rlx_wgpu::gguf_gpu::DequantMatmulRoutes, what: &str) {
    assert_eq!(
        r.host, 0,
        "{what}: a packed multiply took the host route: {r:?}"
    );
    assert!(
        r.per_row + r.grouped + r.coop + r.q1_0_gemm + r.scratch > 0,
        "{what}: no packed multiply took a device route: {r:?}"
    );
}

#[test]
fn the_relaxed_plan_runs_both_arena_routes_and_matches_cpu() {
    if common::no_device() {
        return;
    }
    common::refuse_under_run_report();
    mahbot_rlx_ir::env::set("RLX_PIN_OUTPUT_ANCESTORS", "0");
    mahbot_rlx_ir::env::set("RLX_ARENA_PIN_HOST_STRUCTURE", "0");
    mahbot_rlx_ir::env::set("RLX_ARENA_NO_REUSE", "0");
    mahbot_rlx_ir::env::set("RLX_WGPU_ALL_PARAMS_WEIGHT", "0");
    mahbot_rlx_ir::env::set("RLX_WGPU_HAZARD_REPORT", "0");
    let Built {
        graph: g,
        weights,
        gammas,
    } = decode_graph();
    let inputs: Vec<(&str, Vec<f32>)> = vec![
        ("k_cache", feed(CTX * HIDDEN, 1.3)),
        ("v_cache", feed(CTX * HIDDEN, 1.7)),
        ("x", feed(WINDOW * HIDDEN, 1.9)),
    ];
    let gamma_values: Vec<(String, Vec<f32>)> = gammas
        .iter()
        .map(|name| (name.clone(), feed(HIDDEN, 2.1)))
        .collect();
    let relaxed = mahbot_rlx_wgpu::buffer::plan_f32_uniform(&g, 16);
    let _guarded = plan_memory_with_dequant_guard(&g, 16, GuardedPlanner::F32Uniform, true, false);
    let _guarded_act =
        plan_memory_with_dequant_guard(&g, 16, GuardedPlanner::F32UniformNoParams, true, false);
    let relaxed_act =
        plan_memory_with_dequant_guard(&g, 16, GuardedPlanner::F32UniformNoParams, false, true);
    let limits = mahbot_rlx_wgpu::wgpu_device()
        .expect("wgpu device (skip_unless_device said it was available)")
        .device
        .limits();
    assert!(
        relaxed.arena_size < limits.max_buffer_size as usize,
        "the relaxed arena {} must fit one allocation (ceiling {})",
        relaxed.arena_size,
        limits.max_buffer_size
    );
    mahbot_rlx_ir::env::set("RLX_WGPU_HAZARD_REPORT", "1");
    let mut gpu = Session::new(Device::Gpu).compile(g.clone());
    for (name, bytes) in &weights {
        gpu.set_param_typed(name, bytes, DType::U8);
    }
    for (name, v) in &gamma_values {
        gpu.set_param(name, v);
    }
    let runs: Vec<(&str, &[f32])> = inputs.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    mahbot_rlx_wgpu::gguf_gpu::reset_route_counts();
    let _before = mahbot_rlx_wgpu::gguf_gpu::route_counts();
    let relaxed_out = gpu.run(&runs).remove(0);
    let relaxed_routes = mahbot_rlx_wgpu::gguf_gpu::route_counts();
    assert_device_routes(&relaxed_routes, "relaxed run");
    let mut cpu = Session::new(Device::Cpu).compile(g.clone());
    for (name, bytes) in &weights {
        cpu.set_param_typed(name, bytes, DType::U8);
    }
    for (name, v) in &gamma_values {
        cpu.set_param(name, v);
    }
    let cpu_out = cpu.run(&runs).remove(0);
    assert_eq!(relaxed_out.len(), WINDOW * HIDDEN);
    assert_eq!(cpu_out.len(), WINDOW * HIDDEN);
    assert!(
        relaxed_out.iter().all(|v| v.is_finite()),
        "non-finite value in the relaxed-plan output"
    );
    assert!(
        cpu_out.iter().all(|v| v.is_finite()),
        "non-finite value in the CPU reference"
    );
    let max_abs = cpu_out
        .iter()
        .zip(&relaxed_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_abs <= 1e-2,
        "relaxed plan vs cpu: max_abs {max_abs} > 1e-2"
    );
    mahbot_rlx_ir::env::set("RLX_WGPU_ALL_PARAMS_WEIGHT", "1");
    let dev = mahbot_rlx_wgpu::wgpu_device().expect("wgpu device (checked above)");
    let split_arena = mahbot_rlx_wgpu::buffer::Arena::from_plan_split(&dev.device, &g, 16 * 1024);
    let split_plan = split_arena.size - split_arena.scratch_bytes;
    assert_eq!(
        split_plan, relaxed_act.arena_size,
        "the parked route's compact activation plan must be the relaxed one"
    );
    let mut parked = Session::new(Device::Gpu).compile(g.clone());
    for (name, bytes) in &weights {
        parked.set_param_typed(name, bytes, DType::U8);
    }
    for (name, v) in &gamma_values {
        parked.set_param(name, v);
    }
    mahbot_rlx_wgpu::gguf_gpu::reset_route_counts();
    let parked_out = parked.run(&runs).remove(0);
    let parked_routes = mahbot_rlx_wgpu::gguf_gpu::route_counts();
    assert_device_routes(&parked_routes, "parked-weight run");
    assert_eq!(
        parked_out, relaxed_out,
        "the parked-weight arena route must produce bit-identical results"
    );
    mahbot_rlx_ir::env::set("RLX_WGPU_ALL_PARAMS_WEIGHT", "0");
    mahbot_rlx_ir::env::set("RLX_WGPU_HAZARD_REPORT", "0");
    mahbot_rlx_ir::env::set("RLX_ARENA_NO_REUSE", "1");
    let private_plan = mahbot_rlx_wgpu::buffer::plan_f32_uniform(&g, 16).arena_size;
    let mut private = Session::new(Device::Gpu).compile(g.clone());
    for (name, bytes) in &weights {
        private.set_param_typed(name, bytes, DType::U8);
    }
    for (name, v) in &gamma_values {
        private.set_param(name, v);
    }
    mahbot_rlx_wgpu::gguf_gpu::reset_route_counts();
    let private_out = private.run(&runs).remove(0);
    let private_routes = mahbot_rlx_wgpu::gguf_gpu::route_counts();
    mahbot_rlx_ir::env::set("RLX_ARENA_NO_REUSE", "0");
    assert!(
        private_plan > relaxed.arena_size,
        "the no-reuse plan ({private_plan}) must inflate beyond the shipped one ({})",
        relaxed.arena_size
    );
    assert!(
        private_plan < limits.max_buffer_size as usize,
        "the no-reuse plan must still take the same route, or this pair compares routes"
    );
    assert_eq!(
        private_out, relaxed_out,
        "an inflated plan on the same route must produce bit-identical results"
    );
    assert_eq!(
        (
            private_routes.grouped,
            private_routes.per_row,
            private_routes.q1_0_gemm,
            private_routes.scratch,
            private_routes.host,
        ),
        (
            relaxed_routes.grouped,
            relaxed_routes.per_row,
            relaxed_routes.q1_0_gemm,
            relaxed_routes.scratch,
            relaxed_routes.host,
        ),
        "the no-reuse plan took a different route, so its timing is not comparable"
    );
    let (a_min, _a_med, a_max, n_min, _n_med, n_max) = time_pair(&mut gpu, &mut private, &runs);
    let (a_spread, n_spread) = (a_max - a_min, n_max - n_min);
    let _tolerance = a_spread.max(n_spread).max(a_min.min(n_min) / 200);
    let _delta = a_min.abs_diff(n_min);
    let (_a_min, a_med, _a_max, _b_min, b_med, _b_max) = time_pair(&mut gpu, &mut parked, &runs);
    let _ratio = b_med as f64 / a_med as f64;
}

#[test]
fn a_zero_length_parameter_still_builds_a_split_arena() {
    if common::no_device() {
        return;
    }
    let dev = mahbot_rlx_wgpu::wgpu_device().expect("wgpu device (checked above)");
    let mut g = Graph::new("wgpu_zero_length_param");
    let x = g.input("x", Shape::new(&[2, 4], F));
    let empty = g.param("empty", Shape::new(&[0, 4], F));
    let y = g.add_node(
        Op::Activation(Activation::Relu),
        vec![x],
        Shape::new(&[2, 4], F),
    );
    g.set_outputs(vec![y]);
    assert!(
        g.nodes().iter().any(|n| n.id == empty
            && matches!(&n.op, Op::Param { name } if name == "empty")
            && n.shape.num_elements() == Some(0)),
        "the graph must carry the zero-element parameter this test is about"
    );
    let mut plan = mahbot_rlx_wgpu::buffer::compact_plan(&g);
    plan.assignments.insert(
        empty,
        mahbot_rlx_compile::memory::BufferSlot { offset: 0, size: 0 },
    );
    let arena =
        mahbot_rlx_wgpu::buffer::Arena::from_compact_plan_split(&dev.device, plan, &g, 0, true);
    assert!(
        arena.size > 0,
        "a zero-length parameter must not block a split arena"
    );
}
