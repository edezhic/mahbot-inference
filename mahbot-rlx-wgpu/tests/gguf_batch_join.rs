// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use common::{Q8_0_BISECT, max_abs_diff};
use mahbot_rlx_ir::op::Activation;
use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_ir::{DType, Dim, Graph, GraphExt, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::backend::WgpuExecutable;
use mahbot_rlx_wgpu::gguf_gpu::{DequantSlab, reset_route_counts, route_counts};
use mahbot_rlx_wgpu::{device_submit_count, device_wait_count, reset_device_counts};

const BUCKET: usize = 4;
const K: usize = 256;
const N: usize = 64;
const HOST_K: usize = 384;

const TOL: f32 = 1e-2;

enum JoinScheme {
    KQuant,
    Q8_0,
}

fn packed(k: usize, n: usize) -> Vec<u8> {
    common::packed_gguf_bytes(mahbot_rlx_gguf::GgmlType::Q4K, k, n)
}

fn packed_q6k(k: usize, n: usize) -> Vec<u8> {
    common::packed_gguf_bytes(mahbot_rlx_gguf::GgmlType::Q6K, k, n)
}

fn packed_q8_0(k: usize, n: usize) -> Vec<u8> {
    common::packed_gguf_bytes(mahbot_rlx_gguf::GgmlType::Q8_0, k, n)
}

fn feed(n: usize, step: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32) * step).sin()).collect()
}

fn at(offset: usize) -> DequantSlab {
    DequantSlab::At(std::num::NonZeroUsize::new(offset).unwrap())
}

fn dynamic_row_packed_multiply(k: usize, n: usize) -> (Graph, Vec<u8>) {
    let packed = packed_q8_0(k, n);
    let mut g = Graph::new("wgpu_gguf_dynamic_row_rebind");
    let x = g.input(
        "x",
        Shape::from_dims(&[Dim::Dynamic(0), Dim::Static(k)], DType::F32),
    );
    let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
    let out_shape = Shape::from_dims(&[Dim::Dynamic(0), Dim::Static(n)], DType::F32);
    let y = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![x, w],
        out_shape.clone(),
    );
    let out = g.activation(Activation::Relu, y, out_shape);
    g.set_outputs(vec![out]);
    (g, packed)
}

#[allow(clippy::type_complexity)]
fn interleaved(
    m: usize,
) -> (
    Graph,
    Vec<(&'static str, Vec<u8>)>,
    Vec<(&'static str, Vec<f32>)>,
    Vec<f32>,
) {
    interleaved_n(JoinScheme::KQuant, m, N)
}

#[allow(clippy::type_complexity)]
fn interleaved_n(
    scheme: JoinScheme,
    m: usize,
    wide: usize,
) -> (
    Graph,
    Vec<(&'static str, Vec<u8>)>,
    Vec<(&'static str, Vec<f32>)>,
    Vec<f32>,
) {
    let (w1, w3, s1, s3) = match scheme {
        JoinScheme::KQuant => (
            packed(K, wide),
            packed_q6k(K, N),
            QuantScheme::GgufQ4K,
            QuantScheme::GgufQ6K,
        ),
        JoinScheme::Q8_0 => (
            packed_q8_0(K, wide),
            packed_q8_0(K, N),
            QuantScheme::GgufQ8_0,
            QuantScheme::GgufQ8_0,
        ),
    };
    let mut g = Graph::new("wgpu_gguf_batch_join");
    let x = g.input("x", Shape::new(&[m, K], DType::F32));
    let packed_params: Vec<(&'static str, Vec<u8>)> = vec![("w1", w1), ("w3", w3)];
    let dense: Vec<(&'static str, Vec<f32>)> =
        vec![("p2", feed(wide * K, 0.017)), ("p4", feed(N * N, 0.019))];
    let w1 = g.param("w1", Shape::new(&[packed_params[0].1.len()], DType::U8));
    let w3 = g.param("w3", Shape::new(&[packed_params[1].1.len()], DType::U8));
    let p2 = g.param("p2", Shape::new(&[wide, K], DType::F32));
    let p4 = g.param("p4", Shape::new(&[N, N], DType::F32));
    let y1 = g.add_node(
        Op::DequantMatMul { scheme: s1 },
        vec![x, w1],
        Shape::new(&[m, wide], DType::F32),
    );
    let h2 = g.mm(y1, p2);
    let y2 = g.add_node(
        Op::DequantMatMul { scheme: s3 },
        vec![h2, w3],
        Shape::new(&[m, N], DType::F32),
    );
    let r = g.reverse(y2, vec![1]);
    let out = g.mm(r, p4);
    g.set_outputs(vec![out]);
    (g, packed_params, dense, feed(m * K, 0.023))
}

fn build(
    device: Device,
    g: &Graph,
    packed: &[(&str, Vec<u8>)],
    dense: &[(&str, Vec<f32>)],
) -> mahbot_rlx_runtime::CompiledGraph {
    let mut c = Session::new(device).compile(g.clone());
    for (name, bytes) in packed {
        c.set_param_typed(name, bytes, DType::U8);
    }
    for (name, data) in dense {
        c.set_param(name, data);
    }
    c
}

fn host_adjacent() -> (
    Graph,
    Vec<(&'static str, Vec<u8>)>,
    Vec<(&'static str, Vec<f32>)>,
) {
    let mut g = Graph::new("wgpu_gguf_batch_join_host");
    let xb = g.input("xb", Shape::new(&[BUCKET, HOST_K], DType::F32));
    let xa = g.input("xa", Shape::new(&[BUCKET, K], DType::F32));
    let xc = g.input("xc", Shape::new(&[BUCKET, HOST_K], DType::F32));
    let wh = g.param("wh", Shape::new(&[packed(HOST_K, N).len()], DType::U8));
    let wj = g.param("wj", Shape::new(&[packed(K, N).len()], DType::U8));
    let wc = g.param("wc", Shape::new(&[packed(HOST_K, N).len()], DType::U8));
    let yh = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ4K,
        },
        vec![xb, wh],
        Shape::new(&[BUCKET, N], DType::F32),
    );
    let yj = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ4K,
        },
        vec![xa, wj],
        Shape::new(&[BUCKET, N], DType::F32),
    );
    let yc = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ4K,
        },
        vec![xc, wc],
        Shape::new(&[BUCKET, N], DType::F32),
    );
    g.set_outputs(vec![yh, yj, yc]);
    (
        g,
        vec![
            ("wh", packed(HOST_K, N)),
            ("wj", packed(K, N)),
            ("wc", packed(HOST_K, N)),
        ],
        vec![
            ("xb", feed(BUCKET * HOST_K, 0.029)),
            ("xa", feed(BUCKET * K, 0.031)),
            ("xc", feed(BUCKET * HOST_K, 0.037)),
        ],
    )
}

fn mirrored_x(
    scheme: JoinScheme,
) -> (
    Graph,
    Vec<(&'static str, Vec<u8>)>,
    Vec<(&'static str, Vec<f32>)>,
) {
    let half = K / 2;
    let m = match scheme {
        JoinScheme::KQuant => 1,
        JoinScheme::Q8_0 => BUCKET,
    };
    let (bytes, quant) = match scheme {
        JoinScheme::KQuant => (packed(K, N), QuantScheme::GgufQ4K),
        JoinScheme::Q8_0 => (packed_q8_0(K, N), QuantScheme::GgufQ8_0),
    };
    let mut g = Graph::new("wgpu_gguf_batch_join_host_mirror");
    let x1 = g.input("x1", Shape::new(&[m, half], DType::F32));
    let x2 = g.input("x2", Shape::new(&[m, half], DType::F32));
    let w = g.param("w", Shape::new(&[bytes.len()], DType::U8));
    let c = g.add_node(
        Op::Concat { axis: 1 },
        vec![x1, x2],
        Shape::new(&[m, K], DType::F32),
    );
    let y = g.add_node(
        Op::DequantMatMul { scheme: quant },
        vec![c, w],
        Shape::new(&[m, N], DType::F32),
    );
    g.set_outputs(vec![y]);
    (
        g,
        vec![("w", bytes)],
        vec![("x1", feed(m * half, 0.023)), ("x2", feed(m * half, 0.041))],
    )
}

fn host_copied_x() -> (
    Graph,
    Vec<(&'static str, Vec<u8>)>,
    Vec<(&'static str, Vec<f32>)>,
) {
    let mut g = Graph::new("wgpu_gguf_batch_join_host_copy");
    let x = g.input("x", Shape::new(&[1, K], DType::F32));
    let bytes = packed(K, N);
    let w = g.param("w", Shape::new(&[bytes.len()], DType::U8));
    let c = g.cast(x, DType::F16);
    let c = g.cast(c, DType::F32);
    let y = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ4K,
        },
        vec![c, w],
        Shape::new(&[1, N], DType::F32),
    );
    g.set_outputs(vec![y]);
    (g, vec![("w", bytes)], vec![("x", feed(K, 0.023))])
}

struct JoinCase {
    scheme: &'static str,
    graph: Graph,
    packed: Vec<(&'static str, Vec<u8>)>,
    dense: Vec<(&'static str, Vec<f32>)>,
    x: Vec<f32>,
    census: &'static str,
    pair: &'static str,
    unjoined_census: &'static str,
    unjoined: &'static str,
}

fn joined_above_one_row(case: JoinCase, bucket_expected: (u64, u64), step_by_step: bool) {
    let JoinCase {
        scheme,
        graph,
        packed,
        dense,
        x,
        census,
        pair,
        unjoined_census,
        unjoined,
    } = case;
    let mut exe = build(Device::Gpu, &graph, &packed, &dense);
    let _ = exe.run(&[("x", &x)]).remove(0); // warm: pool + uniforms
    reset_route_counts();
    reset_device_counts();
    let out = exe.run(&[("x", &x)]).remove(0);
    let submits = device_submit_count();
    let waits = device_wait_count();
    let routes = route_counts();
    assert_eq!(
        (routes.per_row, routes.grouped, routes.scratch, routes.host),
        (0, 2, 0, 0),
        "{census}: {routes:?}"
    );
    assert_eq!(
        (submits, waits),
        bucket_expected,
        "{pair}; measured {submits} submission(s) and {waits} wait(s)"
    );
    let cpu = {
        let mut c = build(Device::Cpu, &graph, &packed, &dense);
        c.run(&[("x", &x)]).remove(0)
    };
    let max_abs = max_abs_diff(&out, &cpu);
    assert!(
        max_abs <= TOL,
        "{scheme}grouped joined run: max_abs {max_abs} > {TOL}"
    );
    if !step_by_step {
        mahbot_rlx_ir::env::set("RLX_WGPU_ONE_OP_PER_PASS", "1");
        reset_route_counts();
        reset_device_counts();
        let unjoined_out = exe.run(&[("x", &x)]).remove(0);
        let u_submits = device_submit_count();
        let u_waits = device_wait_count();
        let u_routes = route_counts();
        mahbot_rlx_ir::env::unset("RLX_WGPU_ONE_OP_PER_PASS");
        assert_eq!(
            (u_submits, u_waits),
            (5, 4),
            "{unjoined}; measured {u_submits} submission(s), {u_waits} wait(s)"
        );
        assert_eq!(
            (
                u_routes.per_row,
                u_routes.grouped,
                u_routes.scratch,
                u_routes.host
            ),
            (0, 2, 0, 0),
            "{unjoined_census}: {u_routes:?}"
        );
        let _identity = max_abs_diff(&out, &unjoined_out);
        common::assert_bit_identical(
            &out,
            &unjoined_out,
            &format!("joined and unjoined {scheme}outputs must be bit-identical"),
        );
    }
}

#[test]
fn a_packed_multiply_shares_the_enclosing_batch_and_the_host_leg_still_reads_back() {
    if common::no_gpu_device() {
        return;
    }
    let _route = common::route_lock();
    for key in common::guarded_switches(&[Q8_0_BISECT, "RLX_WGPU_ONE_OP_PER_PASS"]) {
        assert!(
            !mahbot_rlx_ir::env::flag(key),
            "{key} changes the submission/wait shape of a forward pass; unset it to run this pin"
        );
    }
    common::pin_tuning_cache_off("gguf-batch-join");
    let measured_leg = !mahbot_rlx_wgpu::device::coop_discrete_backend();
    let step_by_step = mahbot_rlx_ir::env::flag("RLX_WGPU_ONE_OP_PER_PASS");
    let (bucket_expected, host_expected) = if step_by_step {
        ((5, 4), (6, 6))
    } else {
        ((1, 1), (6, 8))
    };
    let (bucket, bucket_packed, bucket_dense, bucket_x) = interleaved(BUCKET);
    let bucket_steps = WgpuExecutable::compile(bucket.clone()).step_kind_counts();
    assert_eq!(
        (
            bucket_steps.get("reverse").copied().unwrap_or(0),
            bucket_steps.get("reverse_host").copied().unwrap_or(0),
        ),
        (1, 0),
        "the filler flip must lower to the device step, not the host one: {bucket_steps:?}"
    );
    let mut exe = build(Device::Gpu, &bucket, &bucket_packed, &bucket_dense);
    let _ = exe.run(&[("x", &bucket_x)]).remove(0);
    exe.set_active_extent(Some((1, BUCKET)));
    reset_route_counts();
    reset_device_counts();
    let joined = exe.run(&[("x", &bucket_x)]).remove(0);
    let submits = device_submit_count();
    let waits = device_wait_count();
    let routes = route_counts();
    assert_eq!(
        (routes.per_row, routes.grouped, routes.scratch, routes.host),
        (2, 0, 0, 0),
        "the pin graph's two packed multiplies (Q4_K and Q6_K) must both take the \
         one-row device route and nothing else: {routes:?}"
    );
    assert_eq!(
        (submits, waits),
        bucket_expected,
        "one contiguous run of device work must make one submission and wait only \
         for its own output readback — 5 and 4 with the join inert, since the two \
         packed multiplies and the filler flip then submit on their own; measured \
         {submits} submission(s) and {waits} wait(s)"
    );
    let (one_row, one_packed, one_dense, x_row) = interleaved(1);
    let cpu = {
        let mut c = build(Device::Cpu, &one_row, &one_packed, &one_dense);
        c.run(&[("x", &x_row)]).remove(0)
    };
    let gpu_one = {
        let mut c = build(Device::Gpu, &one_row, &one_packed, &one_dense);
        c.run(&[("x", &x_row)]).remove(0)
    };
    let bucket_row = joined[..N].to_vec();
    for (label, got) in [
        ("bucket-run row 0", &bucket_row),
        ("one-row graph", &gpu_one),
    ] {
        let max_abs = max_abs_diff(got, &cpu);
        assert!(max_abs <= TOL, "{label}: max_abs {max_abs} > {TOL}");
    }
    assert!(
        gpu_one.iter().fold(0.0f32, |m, v| m.max(v.abs())) > 0.0,
        "wgpu output is all zeros"
    );
    let zero = {
        let mut c = build(Device::Gpu, &one_row, &one_packed, &one_dense);
        c.run(&[("x", &vec![0.0f32; K])]).remove(0)
    };
    let zero_max = zero.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let input_dep = max_abs_diff(&gpu_one, &zero);
    assert!(
        zero_max <= TOL,
        "zero input did not produce ~zero: {zero_max}"
    );
    assert!(input_dep > TOL, "output is input-independent");
    let gpu_again = {
        let mut c = build(Device::Gpu, &one_row, &one_packed, &one_dense);
        c.run(&[("x", &x_row)]).remove(0)
    };
    assert!(
        gpu_one == gpu_again,
        "two runs of the same graph disagree by {}",
        max_abs_diff(&gpu_one, &gpu_again)
    );
    let wide = 16384;
    let wide_dev = mahbot_rlx_wgpu::wgpu_device().expect("the device gate above passed");
    let bind_cap = (1024 * 1024u64).min(wide_dev.device.limits().max_storage_buffer_binding_size);
    assert!(
        (wide as u64) * 144 > bind_cap,
        "the widened weight must exceed the capped window: {wide} columns x 144 bytes \
         vs {bind_cap} bytes"
    );
    let (wide_graph, wide_packed, wide_dense, wide_x) = interleaved_n(JoinScheme::KQuant, 1, wide);
    mahbot_rlx_ir::env::set("RLX_WGPU_MAX_BIND_MB", "1");
    let mut wexe = build(Device::Gpu, &wide_graph, &wide_packed, &wide_dense);
    let _ = wexe.run(&[("x", &wide_x)]).remove(0); // warm: pool + uniforms
    reset_route_counts();
    reset_device_counts();
    let wide_out = wexe.run(&[("x", &wide_x)]).remove(0);
    let w_submits = device_submit_count();
    let w_waits = device_wait_count();
    let w_routes = route_counts();
    mahbot_rlx_ir::env::unset("RLX_WGPU_MAX_BIND_MB");
    assert_eq!(
        (
            w_routes.per_row,
            w_routes.grouped,
            w_routes.scratch,
            w_routes.host
        ),
        (2, 0, 0, 0),
        "the widened graph's two packed multiplies must both stay on the one-row \
         device route: {w_routes:?}"
    );
    assert_eq!(
        (w_submits, w_waits),
        bucket_expected,
        "the route's own N-chunking must add dispatches and copies, not submissions \
         or waits — the pair is the one-row pair; measured {w_submits} submission(s) \
         and {w_waits} wait(s)"
    );
    let cpu_wide = {
        let mut c = build(Device::Cpu, &wide_graph, &wide_packed, &wide_dense);
        c.run(&[("x", &wide_x)]).remove(0)
    };
    let wide_max = max_abs_diff(&wide_out, &cpu_wide);
    assert!(
        wide_max <= TOL,
        "N-chunked joined run: max_abs {wide_max} > {TOL}"
    );
    let (grp_graph, grp_packed, grp_dense, grp_x) = interleaved(BUCKET);
    joined_above_one_row(
        JoinCase {
            scheme: "",
            graph: grp_graph,
            packed: grp_packed,
            dense: grp_dense,
            x: grp_x,
            census: "at the compiled row count both packed multiplies (Q4_K and Q6_K) are \
                     above one row, so both take the row-grouped GEMM and both are joined",
            pair: "the joined row-grouped multiplies ride the enclosing batch exactly as the \
                   one-row arm does, so the pair is bracket 1's in the same mode",
            unjoined_census: "the route is the row count's, not the mode's",
            unjoined: "the join removed submits each of the graph's five device steps on its \
                       own and waits four times",
        },
        bucket_expected,
        step_by_step,
    );
    let (q8_graph, q8_packed, q8_dense, q8_x) = interleaved_n(JoinScheme::Q8_0, BUCKET, N);
    let q8_plan = mahbot_rlx_compile::memory::plan_memory_f32_uniform(&q8_graph, 64).arena_size
        + mahbot_rlx_wgpu::gguf_gpu::dequant_gguf_scratch_bytes(&q8_graph);
    let kq_arena = {
        let (kq_graph, ..) = interleaved_n(JoinScheme::KQuant, BUCKET, N);
        let kq_plan = mahbot_rlx_compile::memory::plan_memory_f32_uniform(&kq_graph, 64).arena_size
            + mahbot_rlx_wgpu::gguf_gpu::dequant_gguf_scratch_bytes(&kq_graph);
        let _flat =
            mahbot_rlx_ir::env::RuntimeOverrides::install(Some(("RLX_WGPU_PACKED_IN_ARENA", "1")));
        WgpuExecutable::compile(kq_graph).test_arena_bytes() as i64 - kq_plan as i64
    };
    let q8_arena = WgpuExecutable::compile(q8_graph.clone()).test_arena_bytes();
    assert!(
        mahbot_rlx_wgpu::gguf_gpu::dequant_gguf_scratch_bytes(&q8_graph) > 0,
        "the 8-bit graph must book this scheme's slab in the plan — the admission's \
         slab is a plan fact and the join a run-time arrangement of the encode over \
         it, so neither arrangement may add an arena byte"
    );
    assert_eq!(
        q8_arena as i64 - q8_plan as i64,
        kq_arena,
        "the 8-bit graph's arena beyond its own plan — the slab it books included — \
         must be the same tail slack the K-quant graph reads under that same plan: the \
         admission and the join may add no arena bytes"
    );
    joined_above_one_row(
        JoinCase {
            scheme: "q8-0 ",
            graph: q8_graph,
            packed: q8_packed,
            dense: q8_dense,
            x: q8_x,
            census: "both Q8_0 multiplies are above one row over whole 32-element blocks of \
                     this scheme's own, so both take the row-grouped GEMM — the one route this \
                     scheme had for them before the arm too, which is why the census cannot \
                     tell the arrangements apart",
            pair: "the 8-bit scheme's joined multi-row calls ride the enclosing batch exactly \
                   as the K-quant arms do, so the pair is bracket 1's in the same mode — and \
                   this pair, not the census, is what witnesses the join",
            unjoined_census: "the route is the scheme's and the row count's, not the mode's",
            unjoined: "the join removed submits each of the graph's five device steps on its \
                       own and waits four times, the 8-bit scheme's calls submitting through \
                       the grouped entry point one at a time",
        },
        bucket_expected,
        step_by_step,
    );
    let (rq_graph, rq_packed, rq_dense) = mirrored_x(JoinScheme::Q8_0);
    let rq_inputs: Vec<(&str, &[f32])> = rq_dense.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    let cpu_rq = {
        let mut c = build(Device::Cpu, &rq_graph, &rq_packed, &rq_dense);
        c.run(&rq_inputs).remove(0)
    };
    mahbot_rlx_ir::env::set("RLX_WGPU_CONCAT_HOST", "1");
    mahbot_rlx_ir::env::set("RLX_WGPU_FORCE_HOST", "1");
    let mut rqexe = WgpuExecutable::compile(rq_graph.clone());
    for (name, bytes) in &rq_packed {
        rqexe.set_param_bytes(name, bytes);
    }
    let rq_kinds = rqexe.step_kind_counts();
    assert_eq!(
        (
            rq_kinds.get("concat_host").copied().unwrap_or(0),
            rq_kinds.get("concat").copied().unwrap_or(0),
        ),
        (1, 0),
        "the concat must be the host step whose deferred write the flush carries; \
         schedule = {rq_kinds:?}"
    );
    let _ = rqexe.run(&rq_inputs);
    mahbot_rlx_ir::env::set("RLX_WGPU_Q8_0_GEMM_DISABLE", "1");
    let _ = rqexe.run(&rq_inputs);
    assert_eq!(
        mahbot_rlx_wgpu::gguf_gpu::select_path(
            4,
            K,
            mahbot_rlx_wgpu::gguf_host::gguf_scheme_id(QuantScheme::GgufQ8_0),
            16,
            at(4096)
        ),
        mahbot_rlx_wgpu::gguf_gpu::DequantMatmulPath::GroupedDevice,
        "the 8-bit scheme's bisect lever is outside the ladder by construction, so \
         an admitted call's encode can decline while the ladder still names the \
         grouped arm"
    );
    mahbot_rlx_ir::env::unset("RLX_WGPU_Q8_0_GEMM_DISABLE");
    reset_route_counts();
    reset_device_counts();
    let rq_joined = rqexe.run(&rq_inputs).remove(0);
    let rj_submits = device_submit_count();
    let rj_waits = device_wait_count();
    let rj_routes = route_counts();
    mahbot_rlx_ir::env::set("RLX_WGPU_Q8_0_GEMM_DISABLE", "1");
    reset_route_counts();
    reset_device_counts();
    let rq_declined = rqexe.run(&rq_inputs).remove(0);
    let rd_submits = device_submit_count();
    let rd_waits = device_wait_count();
    let rd_routes = route_counts();
    mahbot_rlx_ir::env::unset("RLX_WGPU_Q8_0_GEMM_DISABLE");
    mahbot_rlx_ir::env::unset("RLX_WGPU_FORCE_HOST");
    mahbot_rlx_ir::env::unset("RLX_WGPU_CONCAT_HOST");
    assert_eq!(
        (rj_routes.grouped, rj_routes.scratch, rj_routes.host),
        (1, 0, 0),
        "with the lever off the admitted call is the joined grouped one, and its \
         census is the only one recorded: {rj_routes:?}"
    );
    assert_eq!(
        (rd_routes.grouped, rd_routes.scratch, rd_routes.host),
        (0, 1, 0),
        "with the lever on the refused call recomputes on its slab — the route this \
         shape took before the grouped arm — and nothing records the grouped one: \
         {rd_routes:?}"
    );
    for (label, got) in [("lever off", &rq_joined), ("lever on", &rq_declined)] {
        let max_abs = max_abs_diff(got, &cpu_rq);
        assert!(max_abs <= TOL, "refusal {label}: max_abs {max_abs} > {TOL}");
    }
    assert!(
        rq_declined.iter().fold(0.0f32, |m, v| m.max(v.abs())) > 0.0,
        "the declined leg's output is all zeros"
    );
    if measured_leg {
        let (d_submits, d_waits) = if step_by_step { (1, 0) } else { (3, 1) };
        assert_eq!(
            rd_submits - rj_submits,
            d_submits,
            "the refused call costs the batch submission it leaves carrying no work \
             for it plus the slab route's own two — three with the join in place, the \
             slab's extra pass alone with it inert; measured {rd_submits} submission(s) \
             lever on against {rj_submits} lever off, a difference of {}",
            rd_submits as i64 - rj_submits as i64
        );
        assert_eq!(
            rd_waits - rj_waits,
            d_waits,
            "the refused call pays one poll more than the joined one — the boundary \
             poll a call that rides no batch costs, which is also what this fixture's \
             unjoined arrangement reads — and nothing with the join inert, the two \
             arms polling alike; measured {rd_waits} wait(s) lever on against \
             {rj_waits} lever off, a difference of {}",
            rd_waits as i64 - rj_waits as i64
        );
    }
    let (host_graph, host_packed, host_dense) = host_adjacent();
    let mut hx = build(Device::Gpu, &host_graph, &host_packed, &host_dense);
    let inputs: Vec<(&str, &[f32])> = host_dense
        .iter()
        .filter(|(n, _)| *n == "xb" || *n == "xa" || *n == "xc")
        .map(|(n, v)| (*n, v.as_slice()))
        .collect();
    let _ = hx.run(&inputs);
    reset_route_counts();
    reset_device_counts();
    let host_out = hx.run(&inputs);
    let h_submits = device_submit_count();
    let h_waits = device_wait_count();
    let h_routes = route_counts();
    assert!(
        h_routes.host >= 1 && h_routes.grouped >= 1,
        "the graph must mix a hosted call with a joined multi-row one, which the \
         grouped GEMM carries: {h_routes:?}"
    );
    assert_eq!(
        (h_submits, h_waits),
        host_expected,
        "the hosted calls still read back on their own, and the joined call \
         contributes no submission of its own — the joined arrangement reads the \
         same submissions as the inert mode and two more waits (the two boundary \
         polls); measured {h_submits} submission(s), {h_waits} wait(s)"
    );
    let cpu_host = {
        let mut c = build(Device::Cpu, &host_graph, &host_packed, &host_dense);
        c.run(&inputs)
    };
    for (i, (got, want)) in host_out.iter().zip(&cpu_host).enumerate() {
        let max_abs = max_abs_diff(got, want);
        assert!(max_abs <= TOL, "output {i}: max_abs {max_abs} > {TOL}");
    }
    let (d_k, d_n) = (K, N);
    let d_bytes = packed(d_k, d_n);
    let mut dg = Graph::new("wgpu_gguf_batch_join_host_one_row");
    let dx = dg.input("x", Shape::new(&[1, d_k], DType::F32));
    let dw = dg.param("w", Shape::new(&[d_bytes.len()], DType::U8));
    let dy = dg.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ4K,
        },
        vec![dx, dw],
        Shape::new(&[1, d_n], DType::F32),
    );
    dg.set_outputs(vec![dy]);
    let dev = mahbot_rlx_wgpu::wgpu_device().expect("the device gate above passed");
    let arena = mahbot_rlx_wgpu::buffer::Arena::from_plan(
        &dev.device,
        &dg,
        &mahbot_rlx_compile::memory::plan_memory_f32_uniform(&dg, 16),
        0,
    );
    let x_bytes: Vec<u8> = feed(d_k, 0.023)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let (x_off, w_off, y_off) = (arena.offset(dx), arena.offset(dw), arena.offset(dy));
    assert!(
        x_off + 4 + x_bytes.len() <= arena.buffer.size() as usize,
        "X's slot needs four spare bytes to shift its window"
    );
    arena.write_bytes_range(&dev.queue, x_off + 4, &x_bytes);
    arena.write_bytes_range(&dev.queue, w_off, &d_bytes);
    reset_route_counts();
    reset_device_counts();
    mahbot_rlx_wgpu::gguf_gpu::run_dequant_matmul_gguf_gemv_rows(
        &arena,
        &dev.device,
        &dev.queue,
        1,
        d_k,
        d_n,
        mahbot_rlx_wgpu::gguf_host::gguf_scheme_id(QuantScheme::GgufQ4K),
        x_off + 4,
        w_off,
        y_off,
        &mut mahbot_rlx_wgpu::backend::PassMarks::none(),
        true,
    );
    let d_submits = device_submit_count();
    let d_waits = device_wait_count();
    let d_routes = route_counts();
    assert_eq!(
        (d_routes.host, d_routes.per_row),
        (1, 0),
        "a misaligned one-row window must still be refused by the device arm: {d_routes:?}"
    );
    assert_eq!(
        (d_submits, d_waits),
        (2, 2),
        "the host route's two ranged D2H reads must each submit and wait: measured \
         {d_submits} submission(s), {d_waits} wait(s)"
    );
    let (mir_graph, mir_packed, mir_dense) = mirrored_x(JoinScheme::KQuant);
    let mir_inputs: Vec<(&str, &[f32])> =
        mir_dense.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    let cpu_mir = {
        let mut c = build(Device::Cpu, &mir_graph, &mir_packed, &mir_dense);
        c.run(&mir_inputs).remove(0)
    };
    mahbot_rlx_ir::env::set("RLX_WGPU_CONCAT_HOST", "1");
    mahbot_rlx_ir::env::set("RLX_WGPU_FORCE_HOST", "1");
    let mut mirex = WgpuExecutable::compile(mir_graph.clone());
    for (name, bytes) in &mir_packed {
        mirex.set_param_bytes(name, bytes);
    }
    let mir_kinds = mirex.step_kind_counts();
    assert_eq!(
        (
            mir_kinds.get("concat_host").copied().unwrap_or(0),
            mir_kinds.get("concat").copied().unwrap_or(0),
        ),
        (1, 0),
        "the concat must be the host step whose deferred write the flush carries; \
         schedule = {mir_kinds:?}"
    );
    let _ = mirex.run(&mir_inputs);
    reset_route_counts();
    reset_device_counts();
    let mir_out = mirex.run(&mir_inputs).remove(0);
    let m_submits = device_submit_count();
    let m_waits = device_wait_count();
    let m_routes = route_counts();
    mahbot_rlx_ir::env::unset("RLX_WGPU_FORCE_HOST");
    mahbot_rlx_ir::env::unset("RLX_WGPU_CONCAT_HOST");
    let mir_abs = max_abs_diff(&mir_out, &cpu_mir);
    assert!(
        mir_abs <= TOL,
        "mirror-flush output: max_abs {mir_abs} > {TOL} — the host step's deferred \
         write did not reach the device before the joined multiply read it"
    );
    assert!(
        mir_out.iter().fold(0.0f32, |m, v| m.max(v.abs())) > 0.0,
        "mirror-flush output is all zeros"
    );
    assert!(
        m_routes.per_row >= 1 && m_routes.host == 0,
        "the packed multiply must still take the join-set device route and never \
         read its operand back on the host: {m_routes:?}"
    );
    if measured_leg {
        assert_eq!(
            (m_submits, m_waits),
            if step_by_step { (4, 5) } else { (3, 4) },
            "the host step's readback, its flush before the joined batch, and that \
             batch's own submission and readback: 3 and 4 with the join in place, 4 \
             and 5 with it inert, the multiply then reaching the mirror through the \
             host step's own entry flush; measured {m_submits} submission(s), {m_waits} \
             wait(s)"
        );
    }
    let (hc_graph, hc_packed, hc_dense) = host_copied_x();
    let hc_inputs: Vec<(&str, &[f32])> = hc_dense.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    let cpu_hc = {
        let mut c = build(Device::Cpu, &hc_graph, &hc_packed, &hc_dense);
        c.run(&hc_inputs).remove(0)
    };
    let mut hcexe = WgpuExecutable::compile(hc_graph.clone());
    for (name, bytes) in &hc_packed {
        hcexe.set_param_bytes(name, bytes);
    }
    let hc_kinds = hcexe.step_kind_counts();
    assert_eq!(
        (
            hc_kinds.get("buffer_copy").copied().unwrap_or(0),
            hc_kinds.get("dequant_matmul_gguf").copied().unwrap_or(0),
        ),
        (2, 1),
        "the two value-preserving casts must lower to two non-zero BufferCopies, \
         the second feeding the packed multiply: schedule = {hc_kinds:?}"
    );
    mahbot_rlx_ir::env::set("RLX_WGPU_HOST_BUFFER_COPY", "1");
    let _ = hcexe.run(&hc_inputs);
    reset_route_counts();
    reset_device_counts();
    let hc_out = hcexe.run(&hc_inputs).remove(0);
    let c_submits = device_submit_count();
    let c_waits = device_wait_count();
    let c_routes = route_counts();
    mahbot_rlx_ir::env::unset("RLX_WGPU_HOST_BUFFER_COPY");
    let hc_abs = max_abs_diff(&hc_out, &cpu_hc);
    assert!(
        hc_abs <= TOL,
        "host-copy output: max_abs {hc_abs} > {TOL} — the host copy's deferred \
         write did not reach the device before the joined multiply read it"
    );
    assert!(
        c_routes.per_row >= 1 && c_routes.host == 0,
        "the packed multiply must still take the join-set device route and never \
         read its operand back on the host: {c_routes:?}"
    );
    if measured_leg {
        assert_eq!(
            (c_submits, c_waits),
            if step_by_step { (3, 4) } else { (2, 2) },
            "the host copy's readback and the joined batch's own submission and readback: \
             2 and 2 with the join in place, 3 and 4 with it inert. The join block's flush of \
             the copy's deferred write rides the batch — the queue write is ordered before that \
             batch's submission — so it costs no poll of its own, where the multiply's pre-step \
             door (the inert arm's route) still drains the device before it reads X; measured \
             {c_submits} submission(s), {c_waits} wait(s)"
        );
    }
}

#[test]
fn a_packed_multiply_survives_rebinding_the_dynamic_row_axis() {
    if common::no_gpu_device() {
        return;
    }
    let _route = common::route_lock();
    common::pin_tuning_cache_off("gguf-batch-join");
    const K: usize = 1024;
    const N: usize = 1024;
    let (graph, w_bytes) = dynamic_row_packed_multiply(K, N);
    let packed = vec![("w", w_bytes)];
    let mut cpu = build(Device::Cpu, &graph, &packed, &[]);
    let mut exe = WgpuExecutable::compile(graph);
    exe.set_param_bytes("w", &packed[0].1);
    let cases: [(usize, Vec<f32>, &str); 3] = [
        (1, feed(K, 0.023), "A"),
        (4, feed(4 * K, 0.017), "B"),
        (1, feed(K, 0.031), "C"),
    ];
    for (i, (m, row, label)) in cases.iter().enumerate() {
        if i == 0 {
            reset_route_counts();
        }
        let got = exe.run(&[("x", row)]).remove(0);
        if i == 0 {
            let routes = route_counts();
            assert_eq!(
                (routes.per_row, routes.host),
                (1, 0),
                "the one-row multiply must take the tiled arm's per-row route: {routes:?}"
            );
        }
        let want = if common::needs_f32_row_reference(*m) {
            common::f32_row_reference_relu(mahbot_rlx_gguf::GgmlType::Q8_0, &packed[0].1, row, K, N)
        } else {
            cpu.run(&[("x", row)]).remove(0)
        };
        let abs = max_abs_diff(&got, &want);
        assert!(
            abs <= TOL,
            "rebind run {label} at {m} row(s): max_abs {abs} > {TOL} — the packed \
             multiply did not read the arena this rebind compiled"
        );
        assert!(
            got.iter().fold(0.0f32, |v, e| v.max(e.abs())) > 0.0,
            "rebind run {label} at {m} row(s) is all zeros — its output slot was \
             never written"
        );
    }
    let (last_m, last_row, _) = &cases[2];
    let before = exe.run(&[("x", last_row)]).remove(0);
    let mut w2 = packed[0].1.clone();
    for b in w2.iter_mut().skip(2).step_by(34) {
        *b = b.wrapping_add(1);
    }
    exe.set_param_bytes("w", &w2);
    let after = exe.run(&[("x", last_row)]).remove(0);
    let want2 =
        common::f32_row_reference_relu(mahbot_rlx_gguf::GgmlType::Q8_0, &w2, last_row, K, N);
    let moved = max_abs_diff(&before, &after);
    let abs = max_abs_diff(&after, &want2);
    assert!(
        moved > 1e-3,
        "a weight written at an unchanged binding left the output bit-identical \
         (moved {moved:.6e}) — the buffered param never reached the arena"
    );
    assert!(
        abs <= TOL,
        "same-binding weight write at m={last_m}: max_abs {abs} > {TOL} — the run \
         used the weight the executable was compiled with, not the one written since"
    );
}
