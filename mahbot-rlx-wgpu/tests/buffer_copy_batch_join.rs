// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_ir::{DType, Graph, GraphExt, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::backend::WgpuExecutable;
use mahbot_rlx_wgpu::gguf_gpu::{reset_route_counts, route_counts};
use mahbot_rlx_wgpu::{device_submit_count, device_wait_count, reset_device_counts};

const CAP: usize = 512;
const W: usize = 64;
const POS: usize = CAP - 2;
const KM: usize = 256;
const NM: usize = 64;

fn feed(n: usize, step: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32) * step).sin()).collect()
}

fn kv_row_graph() -> Graph {
    let mut g = Graph::new("wgpu_buffer_copy_batch_join");
    let x = g.input("x", Shape::new(&[1, 1, W], DType::F32));
    let row = g.reverse(x, vec![2]);
    let ck = g.param("cache_k", Shape::new(&[1, CAP, W], DType::F32));
    let cv = g.param("cache_v", Shape::new(&[1, CAP, W], DType::F32));
    let k = g.add_node(
        Op::KvAppend { axis: 1, pos: POS },
        vec![ck, row],
        Shape::new(&[1, POS + 1, W], DType::F32),
    );
    let v = g.add_node(
        Op::KvAppend { axis: 1, pos: POS },
        vec![cv, row],
        Shape::new(&[1, POS + 1, W], DType::F32),
    );
    let kr = g.reverse(k, vec![2]);
    let vr = g.reverse(v, vec![2]);
    g.set_outputs(vec![kr, vr]);
    g
}

fn kv_row_only_graph() -> Graph {
    let mut g = Graph::new("wgpu_buffer_copy_batch_join_last");
    let x = g.input("x", Shape::new(&[1, 1, W], DType::F32));
    let row = g.reverse(x, vec![2]);
    let ck = g.param("cache_k", Shape::new(&[1, CAP, W], DType::F32));
    let cv = g.param("cache_v", Shape::new(&[1, CAP, W], DType::F32));
    let k = g.add_node(
        Op::KvAppend { axis: 1, pos: POS },
        vec![ck, row],
        Shape::new(&[1, POS + 1, W], DType::F32),
    );
    let v = g.add_node(
        Op::KvAppend { axis: 1, pos: POS },
        vec![cv, row],
        Shape::new(&[1, POS + 1, W], DType::F32),
    );
    g.set_outputs(vec![k, v]);
    g
}

fn kv_row_device_consumer_graph() -> Graph {
    let mut g = Graph::new("wgpu_buffer_copy_batch_join_device_consumer");
    let x = g.input("x", Shape::new(&[1, 1, W], DType::F32));
    let t = g.tanh(x);
    let row = g.reverse(t, vec![2]);
    let ck = g.param("cache_k", Shape::new(&[1, CAP, W], DType::F32));
    let cv = g.param("cache_v", Shape::new(&[1, CAP, W], DType::F32));
    let k = g.add_node(
        Op::KvAppend { axis: 1, pos: POS },
        vec![ck, row],
        Shape::new(&[1, POS + 1, W], DType::F32),
    );
    let v = g.add_node(
        Op::KvAppend { axis: 1, pos: POS },
        vec![cv, row],
        Shape::new(&[1, POS + 1, W], DType::F32),
    );
    let shape = Shape::new(&[1, POS + 1, W], DType::F32);
    let sk = g.softmax(k, 2, shape.clone());
    let sv = g.softmax(v, 2, shape);
    g.set_outputs(vec![sk, sv]);
    g
}

fn kv_row_mixed_graph() -> (Graph, Vec<(&'static str, Vec<u8>)>) {
    let mut g = Graph::new("wgpu_buffer_copy_batch_join_mixed");
    let x = g.input("x", Shape::new(&[1, 1, W], DType::F32));
    let row = g.reverse(x, vec![2]);
    let ck = g.param("cache_k", Shape::new(&[1, CAP, W], DType::F32));
    let cv = g.param("cache_v", Shape::new(&[1, CAP, W], DType::F32));
    let k = g.add_node(
        Op::KvAppend { axis: 1, pos: POS },
        vec![ck, row],
        Shape::new(&[1, POS + 1, W], DType::F32),
    );
    let v = g.add_node(
        Op::KvAppend { axis: 1, pos: POS },
        vec![cv, row],
        Shape::new(&[1, POS + 1, W], DType::F32),
    );
    let kr = g.reverse(k, vec![2]);
    let vr = g.reverse(v, vec![2]);
    let xm = g.input("xm", Shape::new(&[1, KM], DType::F32));
    let bytes = common::packed_gguf_bytes(mahbot_rlx_gguf::GgmlType::Q4K, KM, NM);
    let w = g.param("w", Shape::new(&[bytes.len()], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ4K,
        },
        vec![xm, w],
        Shape::new(&[1, NM], DType::F32),
    );
    g.set_outputs(vec![kr, vr, y]);
    (g, vec![("w", bytes)])
}

fn params() -> Vec<(&'static str, Vec<f32>)> {
    vec![
        ("cache_k", feed(CAP * W, 0.013)),
        ("cache_v", feed(CAP * W, 0.017)),
    ]
}

fn build(
    device: Device,
    g: &Graph,
    packed: &[(&str, Vec<u8>)],
) -> mahbot_rlx_runtime::CompiledGraph {
    let mut c = Session::new(device).compile(g.clone());
    for (name, data) in params() {
        c.set_param(name, &data);
    }
    for (name, bytes) in packed {
        c.set_param_typed(name, bytes, DType::U8);
    }
    c
}

fn assert_packed_close(got: &[f32], want: &[f32], what: &str) {
    const TOL: f32 = 1e-2;
    let max_abs = common::max_abs_diff(got, want);
    assert!(max_abs <= TOL, "{what}: max_abs {max_abs} > {TOL}");
    assert!(
        got.iter().fold(0.0f32, |m, v| m.max(v.abs())) > 0.0,
        "{what}: the output is all zeros"
    );
}

fn assert_close(got: &[Vec<f32>], want: &[Vec<f32>], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: output count");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.len(), w.len(), "{what}: output {i} length");
        let max_abs = common::max_abs_diff(g, w);
        assert!(
            max_abs <= tol,
            "{what}: output {i} max_abs {max_abs:e} > {tol:e}"
        );
        let spread = g.iter().copied().fold(f32::NEG_INFINITY, f32::max)
            - g.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(
            spread > 0.0,
            "{what}: output {i} is uniform — the row the consumer read is missing"
        );
    }
}

fn assert_exact(got: &[Vec<f32>], want: &[Vec<f32>], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: output count");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.len(), w.len(), "{what}: output {i} length");
        if let Some(at) = g.iter().zip(w).position(|(a, b)| a != b) {
            panic!(
                "{what}: output {i} differs at {at}: got {} want {} (of {} elements); \
                 max_abs {}",
                g[at],
                w[at],
                g.len(),
                common::max_abs_diff(g, w)
            );
        }
    }
}

fn guarded() -> Vec<&'static str> {
    common::guarded_switches(&["RLX_WGPU_ONE_OP_PER_PASS"])
}

#[test]
fn a_device_route_row_write_rides_the_enclosing_batch_and_the_host_route_still_submits() {
    if common::no_gpu_device() {
        return;
    }
    for key in guarded() {
        assert!(
            !mahbot_rlx_ir::env::flag(key),
            "{key} changes the submission/wait shape of a forward pass; unset it to run this pin"
        );
    }
    common::pin_tuning_cache_off("buffer-copy-batch-join");
    let step_by_step = mahbot_rlx_ir::env::flag("RLX_WGPU_ONE_OP_PER_PASS");
    let g = kv_row_graph();
    let last = kv_row_only_graph();
    let names = WgpuExecutable::compile(g.clone()).test_step_names();
    let last_names = WgpuExecutable::compile(last.clone()).test_step_names();
    assert_eq!(
        names,
        [
            "reverse",
            "buffer_copy",
            "buffer_copy",
            "reverse",
            "reverse"
        ],
        "graph 1 must be two row writes inside device work"
    );
    assert_eq!(
        last_names,
        ["reverse", "buffer_copy", "buffer_copy"],
        "graph 2 must be the same two row writes as the schedule's last steps"
    );
    let x = feed(W, 0.031);
    let x_warm = feed(W, 0.047);
    let reference = |graph: &Graph| build(Device::Cpu, graph, &[]).run(&[("x", &x)]);
    let cpu = reference(&g);
    let cpu_last = reference(&last);
    assert!(
        cpu.iter()
            .chain(&cpu_last)
            .any(|o| o.iter().any(|v| *v != 0.0)),
        "the reference outputs must be non-zero"
    );
    let mut exe = build(Device::Gpu, &g, &[]);
    let _ = exe.run(&[("x", &x_warm)]);
    reset_device_counts();
    let out = exe.run(&[("x", &x)]);
    let (s1, w1) = (device_submit_count(), device_wait_count());
    assert_eq!(
        (s1, w1),
        if step_by_step { (5, 5) } else { (1, 1) },
        "two device-route row writes inside a run of device work must ride that \
         run's single submission — 4 submissions and 5 waits before the join, 5 \
         and 5 in the step-by-step mode where each device step submits on its \
         own; measured {s1} submission(s) and {w1} wait(s)"
    );
    assert_exact(&out, &cpu, "graph 1, device route");
    let mut exe_last = build(Device::Gpu, &last, &[]);
    let _ = exe_last.run(&[("x", &x_warm)]);
    reset_device_counts();
    let out_last = exe_last.run(&[("x", &x)]);
    let (s2, w2) = (device_submit_count(), device_wait_count());
    assert_eq!(
        (s2, w2),
        if step_by_step { (4, 5) } else { (1, 1) },
        "the copies being the schedule's last steps must change nothing about \
         their route: the carried encoder is the one the readback rides — 4 \
         submissions and 5 waits before the join, 4 and 5 in the step-by-step \
         mode; measured {s2} submission(s) and {w2} wait(s)"
    );
    assert_exact(&out_last, &cpu_last, "graph 2, device route");
    mahbot_rlx_ir::env::set("RLX_WGPU_HOST_BUFFER_COPY", "1");
    let mut exe_host = build(Device::Gpu, &last, &[]);
    let _ = exe_host.run(&[("x", &x_warm)]);
    reset_device_counts();
    let out_host = exe_host.run(&[("x", &x)]);
    let (s3, w3) = (device_submit_count(), device_wait_count());
    mahbot_rlx_ir::env::unset("RLX_WGPU_HOST_BUFFER_COPY");
    assert_eq!(
        (s3, w3),
        (4, 5),
        "the host route's own readback must still show, exactly as before the \
         join: its D2H read's submission and drain, the boundary polls, the batch \
         and the readback — 4 submissions and 5 waits; measured {s3} \
         submission(s) and {w3} wait(s)"
    );
    assert_exact(&out_host, &cpu_last, "graph 2, host route");
    mahbot_rlx_ir::env::set("RLX_WGPU_HOST_BUFFER_COPY", "1");
    let consumer = kv_row_device_consumer_graph();
    let cpu_consumer = build(Device::Cpu, &consumer, &[]).run(&[("x", &x)]);
    let mut exe_consumer = build(Device::Gpu, &consumer, &[]);
    let _ = exe_consumer.run(&[("x", &x_warm)]);
    reset_device_counts();
    let out_consumer = exe_consumer.run(&[("x", &x)]);
    let (_s3b, _w3b) = (device_submit_count(), device_wait_count());
    mahbot_rlx_ir::env::unset("RLX_WGPU_HOST_BUFFER_COPY");
    assert_close(
        &out_consumer,
        &cpu_consumer,
        1e-5,
        "two row writes between device work, host route",
    );
    let (mixed, mixed_packed) = kv_row_mixed_graph();
    let xm = feed(KM, 0.053);
    let mixed_names = WgpuExecutable::compile(mixed.clone()).test_step_names();
    assert_eq!(
        mixed_names,
        [
            "reverse",
            "buffer_copy",
            "buffer_copy",
            "reverse",
            "reverse",
            "dequant_matmul_gguf"
        ],
        "graph 4 must be the two row writes with the packed multiply after them"
    );
    let cpu_mixed = {
        let mut c = build(Device::Cpu, &mixed, &mixed_packed);
        c.run(&[("x", &x), ("xm", &xm)])
    };
    let mut exe_mixed = build(Device::Gpu, &mixed, &mixed_packed);
    let _ = exe_mixed.run(&[("x", &x_warm), ("xm", &xm)]);
    reset_route_counts();
    reset_device_counts();
    let out_mixed = exe_mixed.run(&[("x", &x), ("xm", &xm)]);
    let (s4, w4) = (device_submit_count(), device_wait_count());
    let routes = route_counts();
    assert_eq!(
        (routes.per_row, routes.host),
        (1, 0),
        "the packed multiply must take the one-row device route, not a host leg: \
         {routes:?}"
    );
    assert_eq!(
        (s4, w4),
        if step_by_step { (7, 7) } else { (1, 1) },
        "a joined copy and a joined packed multiply in one run of device work must \
         ride that run's single submission — 7 and 7 in the step-by-step mode, \
         where the join is inert and every step submits on its own; measured {s4} \
         submission(s) and {w4} wait(s)"
    );
    assert_exact(&out_mixed[..2], &cpu_mixed[..2], "graph 4, row writes");
    assert_packed_close(&out_mixed[2], &cpu_mixed[2], "graph 4, packed multiply");
}
