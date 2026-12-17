// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;
use common::{
    max_abs_diff, packed_bar_at, refuse_under_coop_bisect, refuse_under_q8_0_bisect,
    refuse_under_run_report,
};
use mahbot_rlx_compile::memory::plan_memory_f32_uniform;
use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::backend::PassMarks;
use mahbot_rlx_wgpu::buffer::Arena;
use mahbot_rlx_wgpu::device::WgpuDevice;
use mahbot_rlx_wgpu::gguf_gpu::{
    DequantMatmulPath, DequantMatmulRoutes, DequantSlab, GEMV_WIDE_ILP, GemvOneRowShape,
    coop_tail_dispatches, dequant_gguf_scratch_bytes, gemv_ilp_cols_per_wg, gemv_ilp_serves_chunk,
    gemv_one_row_shape, gemv_subgroup_width, gemv_wide_cols_per_wg, reset_coop_tail_dispatches,
    reset_gemv_one_row_shape, reset_route_counts, route_counts, run_dequant_matmul_gguf_gpu,
    select_path,
};
use mahbot_rlx_wgpu::{device_submit_count, device_wait_count, reset_device_counts, wgpu_device};

fn at(offset: usize) -> DequantSlab {
    DequantSlab::At(std::num::NonZeroUsize::new(offset).unwrap())
}

fn coop_admits(scheme: QuantScheme, m: usize, k: usize, n: usize) -> bool {
    let dev = wgpu_device().expect("a wgpu device: this test skips without one");
    mahbot_rlx_wgpu::gguf_gpu::coop_gemm_admits(
        m,
        k,
        n,
        mahbot_rlx_wgpu::gguf_host::gguf_scheme_id(scheme),
        &dev.device,
    )
}

fn q8_0_byte_direct(m: usize, k: usize) -> bool {
    m > 1 && k.is_multiple_of(QuantScheme::GgufQ8_0.gguf_block_size() as usize)
}

fn q8_0_one_row(m: usize, k: usize) -> bool {
    m == 1 && k.is_multiple_of(QuantScheme::GgufQ8_0.gguf_block_size() as usize)
}

fn one_row_geometry(dev: &WgpuDevice, shape: &GemvOneRowShape) -> usize {
    let cols = shape.cols_per_workgroup;
    if subgroup_arm(shape) {
        assert_eq!(shape.threads_per_workgroup, 128, "{shape:?}");
        let cols_per_wg = gemv_wide_cols_per_wg(&dev.device)
            .expect("the subgroup arm ran, so the probe read a width");
        let want_cols = if shape.arm == 1 {
            cols_per_wg * GEMV_WIDE_ILP
        } else {
            cols_per_wg
        };
        assert_eq!(
            cols, want_cols,
            "the subgroup arm covers the probed width's columns per workgroup, \
             GEMV_WIDE_ILP times that on the pair: {shape:?}"
        );
    } else {
        assert_eq!(
            (cols, shape.threads_per_workgroup),
            (2, 32),
            "the workgroup-memory one-row arm is two columns on 32 threads: {shape:?}"
        );
    }
    cols as usize
}

fn subgroup_arm(shape: &GemvOneRowShape) -> bool {
    matches!(shape.arm, 1 | 2)
}

#[test]
fn the_q8_0_shape_expectation_agrees_with_the_ladder() {
    let scheme = mahbot_rlx_wgpu::gguf_host::gguf_scheme_id(QuantScheme::GgufQ8_0);
    for m in [
        1usize, 2, 4, 8, 13, 17, 64, 72, 96, 128, 192, 276, 512, 1024,
    ] {
        for k in [
            100usize, 128, 256, 288, 384, 512, 896, 1024, 2048, 3072, 4096,
        ] {
            let want = if q8_0_byte_direct(m, k) {
                DequantMatmulPath::GroupedDevice
            } else if q8_0_one_row(m, k) {
                DequantMatmulPath::OneRowDevice
            } else {
                DequantMatmulPath::ScratchArm
            };
            assert_eq!(
                select_path(m, k, scheme, 64, at(4096)),
                want,
                "Q8_0 m={m} k={k}: the grid's expectation and the ladder's own answer \
                 must agree"
            );
        }
    }
}

fn case(
    scheme: QuantScheme,
    ggml: mahbot_rlx_gguf::GgmlType,
    m: usize,
    k: usize,
    n: usize,
) -> (Graph, Vec<u8>, Vec<f32>) {
    case_batched(scheme, ggml, &[], m, k, n)
}

fn case_batched(
    scheme: QuantScheme,
    ggml: mahbot_rlx_gguf::GgmlType,
    batch: &[usize],
    m: usize,
    k: usize,
    n: usize,
) -> (Graph, Vec<u8>, Vec<f32>) {
    let w_row: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.011).sin() * 0.5)
        .collect();
    let packed = mahbot_rlx_gguf::quantize(&w_row, ggml).expect("quantize");
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin()).collect();
    let mut in_shape = batch.to_vec();
    in_shape.extend_from_slice(&[m, k]);
    let mut out_shape = batch.to_vec();
    out_shape.extend_from_slice(&[m, n]);
    let mut g = Graph::new("wgpu_gguf_route");
    let x_in = g.input("x", Shape::new(&in_shape, DType::F32));
    let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul { scheme },
        vec![x_in, w],
        Shape::new(&out_shape, DType::F32),
    );
    g.set_outputs(vec![y]);
    (g, packed, x)
}

fn run(device: Device, g: Graph, packed: &[u8], x: &[f32]) -> Vec<f32> {
    let mut c = Session::new(device).compile(g);
    c.set_param_typed("w", packed, DType::U8);
    c.run(&[("x", x)]).remove(0)
}

fn route_of(
    scheme: QuantScheme,
    ggml: mahbot_rlx_gguf::GgmlType,
    m: usize,
    k: usize,
    n: usize,
) -> (DequantMatmulRoutes, bool) {
    let (g, packed, x) = case(scheme, ggml, m, k, n);
    reset_route_counts();
    let _ = run(Device::Gpu, g, &packed, &x);
    (route_counts(), coop_admits(scheme, m, k, n))
}

fn one_row_slab_leg(
    dev: &mahbot_rlx_wgpu::device::WgpuDevice,
    g: &Graph,
    k: usize,
    n: usize,
    packed: &[u8],
    x: &[f32],
) -> (Vec<f32>, DequantMatmulRoutes, u64, u64) {
    let (x_in, w, y) = (
        g.input_id("x").expect("x input"),
        g.param_id("w").expect("w param"),
        g.outputs[0],
    );
    let plan = plan_memory_f32_uniform(g, 16);
    let arena = Arena::from_plan(&dev.device, g, &plan, dequant_gguf_scratch_bytes(g));
    arena.write_bytes_range(&dev.queue, arena.offset(w), packed);
    arena.write_f32(&dev.queue, x_in, x);
    let (x_off, w_off, y_off) = (arena.offset(x_in), arena.offset(w), arena.offset(y));
    reset_route_counts();
    reset_device_counts();
    run_dequant_matmul_gguf_gpu(
        &arena,
        &dev.device,
        &dev.queue,
        1,
        k,
        n,
        mahbot_rlx_wgpu::gguf_host::gguf_scheme_id(QuantScheme::GgufQ8_0),
        x_off,
        w_off,
        at(arena.scratch_off),
        y_off,
        &mut PassMarks::none(),
        true,
    );
    let routes = route_counts();
    let bytes = arena.read_bytes_range(&dev.device, &dev.queue, y_off, n * 4);
    let (submits, waits) = (device_submit_count(), device_wait_count());
    let y_row: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    (y_row, routes, submits, waits)
}

fn a_slabless_arena_recomputes_on_the_host() {
    let dev = wgpu_device().expect("a wgpu device: this test skips without one");
    let (k, n) = (100usize, 8usize);
    let (g, packed, x) = case(
        QuantScheme::GgufQ8_0,
        mahbot_rlx_gguf::GgmlType::Q8_0,
        4,
        k,
        n,
    );
    let (x_in, w, y) = (
        g.input_id("x").expect("x input"),
        g.param_id("w").expect("w param"),
        g.outputs[0],
    );
    let plan = plan_memory_f32_uniform(&g, 16);
    let arena = Arena::from_plan(&dev.device, &g, &plan, dequant_gguf_scratch_bytes(&g));
    arena.write_bytes_range(&dev.queue, arena.offset(w), &packed);
    arena.write_f32(&dev.queue, x_in, &x);
    let (x_off, w_off, y_off) = (arena.offset(x_in), arena.offset(w), arena.offset(y));
    assert!(arena.scratch_off > 0, "the fixture must book a slab");
    let leg = |slab: DequantSlab| {
        reset_route_counts();
        run_dequant_matmul_gguf_gpu(
            &arena,
            &dev.device,
            &dev.queue,
            4,
            k,
            n,
            mahbot_rlx_wgpu::gguf_host::gguf_scheme_id(QuantScheme::GgufQ8_0),
            x_off,
            w_off,
            slab,
            y_off,
            &mut PassMarks::none(),
            true,
        );
        let routes = route_counts();
        let bytes = arena.read_bytes_range(&dev.device, &dev.queue, y_off, n * 4);
        let out: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        (out, routes)
    };
    let (with_slab, slab_routes) = leg(at(arena.scratch_off));
    let (without_slab, host_routes) = leg(DequantSlab::Wanted);
    assert_eq!(slab_routes.scratch, 1, "the addressable leg takes the slab");
    assert_eq!(
        host_routes.host, 1,
        "the slab-less leg recomputes on the host"
    );
    let drift = max_abs_diff(&with_slab, &without_slab);
    assert!(
        drift <= 1e-5,
        "the host recompute must produce the slab arm's own numbers, drifted {drift:e}"
    );
}

#[test]
fn gguf_matmul_routes_are_reported_and_weight_windows_are_chunked() {
    if common::no_gpu_device() {
        return;
    }
    refuse_under_run_report();
    refuse_under_q8_0_bisect();
    refuse_under_coop_bisect();
    let step_by_step = mahbot_rlx_ir::env::flag("RLX_WGPU_ONE_OP_PER_PASS");
    let (one, _) = route_of(
        QuantScheme::GgufQ4K,
        mahbot_rlx_gguf::GgmlType::Q4K,
        1,
        256,
        64,
    );
    assert_eq!(
        (one.per_row, one.grouped),
        (1, 0),
        "m=1 must stay on the per-row GEMV: {one:?}"
    );
    for m in [2usize, 3, 4, 5, 6, 7, 8, 9, 96, 276] {
        let (c, coop) = route_of(
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            m,
            256,
            64,
        );
        assert_eq!(
            (c.coop, c.grouped, c.per_row),
            if coop { (1, 0, 0) } else { (0, 1, 0) },
            "Q4_K m={m} must be one fused multi-row dispatch: {c:?}"
        );
    }
    for m in [2usize, 4, 96] {
        let (c, coop) = route_of(
            QuantScheme::GgufQ6K,
            mahbot_rlx_gguf::GgmlType::Q6K,
            m,
            256,
            64,
        );
        assert_eq!(
            (c.coop, c.grouped, c.per_row),
            if coop { (1, 0, 0) } else { (0, 1, 0) },
            "Q6_K m={m} must be one fused multi-row dispatch: {c:?}"
        );
    }
    let (q1, _) = route_of(
        QuantScheme::GgufQ1_0,
        mahbot_rlx_gguf::GgmlType::Q1_0,
        4,
        256,
        64,
    );
    assert_eq!(
        (q1.q1_0_gemm, q1.grouped),
        (1, 0),
        "Q1_0 must keep its tiled GEMM: {q1:?}"
    );
    let q5 = route_of(
        QuantScheme::GgufQ5_0,
        mahbot_rlx_gguf::GgmlType::Q5_0,
        4,
        256,
        64,
    )
    .0;
    assert_eq!(q5.host + q5.scratch, 1, "Q5_0 route: {q5:?}");
    for m in [1usize, 96] {
        let scheme = QuantScheme::GgufQ4K;
        let (g, packed, x) = case(scheme, mahbot_rlx_gguf::GgmlType::Q4K, m, 256, 640);
        reset_route_counts();
        let gpu = run(Device::Gpu, g.clone(), &packed, &x);
        let took_coop = route_counts().coop > 0;
        let cpu = run(Device::Cpu, g, &packed, &x);
        let max_abs = max_abs_diff(&gpu, &cpu);
        let tol = packed_bar_at(took_coop, common::magnitude(&cpu));
        assert!(
            max_abs <= tol,
            "{scheme:?} m={m}: max_abs {max_abs} > {tol}"
        );
    }
    let shapes: &[(&'static [usize], usize, usize, usize)] = &[
        (&[], 2, 256, 8),
        (&[], 4, 384, 8),
        (&[], 1, 384, 8),
        (&[], 4, 128, 16),
        (&[], 4, 288, 16),
        (&[], 4, 896, 16),
        (&[], 96, 256, 640),
        (&[], 128, 256, 640),
        (&[], 64, 2048, 512),
        (&[], 192, 1024, 2048),
        (&[], 1, 256, 640),
        (&[1], 1, 2048, 640),
        (&[], 192, 4096, 1024),
        (&[], 1, 1024, 4096),
        (&[], 1, 4096, 1024),
        (&[], 96, 1024, 4096),
        (&[], 1, 1024, 1024),
        (&[], 96, 1024, 1024),
        (&[1], 1, 1024, 4096),
        (&[1], 1, 4096, 1024),
        (&[1], 1, 1024, 1024),
    ];
    for (scheme, ggml) in [
        (QuantScheme::GgufQ4K, mahbot_rlx_gguf::GgmlType::Q4K),
        (QuantScheme::GgufQ5K, mahbot_rlx_gguf::GgmlType::Q5K),
        (QuantScheme::GgufQ6K, mahbot_rlx_gguf::GgmlType::Q6K),
        (QuantScheme::GgufQ8_0, mahbot_rlx_gguf::GgmlType::Q8_0),
    ] {
        for &(batch, m, k, n) in shapes {
            let (g, packed, x) = case_batched(scheme, ggml, batch, m, k, n);
            reset_route_counts();
            let gpu = run(Device::Gpu, g.clone(), &packed, &x);
            let c = route_counts();
            let fused = matches!(scheme, QuantScheme::GgufQ4K | QuantScheme::GgufQ6K);
            let aligned = k.is_multiple_of(scheme.gguf_block_size() as usize);
            let byte_direct = scheme == QuantScheme::GgufQ8_0 && q8_0_byte_direct(m, k);
            let one_row = scheme == QuantScheme::GgufQ8_0 && q8_0_one_row(m, k);
            let one_row_arm = m == 1 && (fused || one_row);
            let fused_tile = if coop_admits(scheme, m, k, n) {
                (1, 0, 0, 0, 0)
            } else {
                (0, 1, 0, 0, 0)
            };
            let want = match (fused, byte_direct, one_row_arm, aligned) {
                (_, true, ..) => fused_tile,
                (_, _, true, _) => (0, 0, 1, 0, 0), // the tiled arm at one row: the K-quants, and Q8_0's own branch
                (false, false, ..) => (0, 0, 0, 1, 0), // Q5_K / Q8_0 off its arms: the slab
                (true, _, false, true) => fused_tile,
                (true, _, false, false) => (0, 0, 0, 0, 1), // host fallback: no slab booked, no row slicing
            };
            assert_eq!(
                (c.coop, c.grouped, c.per_row, c.scratch, c.host),
                want,
                "{scheme:?} m={m} k={k} n={n} batch={batch:?}: {c:?}"
            );
            if want == (0, 0, 0, 0, 1) || byte_direct || one_row {
                let cpu = if common::needs_f32_row_reference(m) {
                    common::f32_row_reference(ggml, &packed, &x, k, n)
                } else {
                    run(Device::Cpu, g, &packed, &x)
                };
                let max_abs = max_abs_diff(&gpu, &cpu);
                let tol = packed_bar_at(c.coop > 0, common::magnitude(&cpu));
                assert!(
                    max_abs <= tol,
                    "{scheme:?} m={m} k={k} n={n}: max_abs {max_abs} > {tol}"
                );
            }
        }
    }
    for &(scheme, ggml, m, k, n) in &[
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            95usize,
            2048usize,
            2048,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            111,
            2048,
            2048,
        ),
        (
            QuantScheme::GgufQ6K,
            mahbot_rlx_gguf::GgmlType::Q6K,
            95,
            6144,
            2048,
        ),
        (
            QuantScheme::GgufQ8_0,
            mahbot_rlx_gguf::GgmlType::Q8_0,
            96,
            1024,
            4096,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            31,
            2048,
            12288,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            47,
            2048,
            12288,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            47,
            2048,
            2048,
        ),
    ] {
        if !coop_admits(scheme, m, k, n) {
            let _dev = wgpu_device().expect("a wgpu device: this test skips without one");
            continue;
        }
        let (g, packed, x) = case(scheme, ggml, m, k, n);
        reset_route_counts();
        let _ = run(Device::Gpu, g, &packed, &x);
        let c = route_counts();
        assert_eq!(
            (c.coop, c.grouped),
            (1, 0),
            "{scheme:?} m={m} k={k} n={n}: the cooperative tile must be the census: {c:?}"
        );
    }
    for &(scheme, ggml, m, k, n) in &[
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            31usize,
            2048usize,
            2048,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            31,
            2048,
            1024,
        ),
        (
            QuantScheme::GgufQ8_0,
            mahbot_rlx_gguf::GgmlType::Q8_0,
            20,
            1024,
            2048,
        ),
    ] {
        let grid = mahbot_rlx_wgpu::kernels::coop_gemm_gguf_grid(m as u32, n as u32);
        assert!(
            !coop_admits(scheme, m, k, n),
            "{scheme:?} m={m} k={k} n={n}: {} workgroups is below the cooperative \
             tile's floor of {}",
            grid.cols * grid.tiles,
            mahbot_rlx_wgpu::gguf_gpu::COOP_MIN_WORKGROUPS
        );
        let (g, packed, x) = case(scheme, ggml, m, k, n);
        reset_route_counts();
        let _ = run(Device::Gpu, g, &packed, &x);
        let c = route_counts();
        assert_eq!(
            (c.coop, c.grouped),
            (0, 1),
            "{scheme:?} m={m} k={k} n={n}: below the grid floor the row-grouped tile \
             must be the census: {c:?}"
        );
    }
    let _tail_on = mahbot_rlx_ir::env::RuntimeOverrides::install(Some((
        "RLX_WGPU_GEMM_COOP_TAIL_DISABLE",
        "0",
    )));
    for &(m, tails) in &[
        (47usize, 1u64),
        (79, 1),
        (111, 1),
        (48, 1),
        (80, 1),
        (65, 1),
        (31, 0),
        (63, 0),
        (95, 0),
    ] {
        let (scheme, ggml) = (QuantScheme::GgufQ4K, mahbot_rlx_gguf::GgmlType::Q4K);
        let (k, n) = (2048usize, 12288usize);
        if !coop_admits(scheme, m, k, n) {
            continue;
        }
        let (g, packed, x) = case(scheme, ggml, m, k, n);
        reset_route_counts();
        reset_coop_tail_dispatches();
        let _ = run(Device::Gpu, g, &packed, &x);
        let c = route_counts();
        let seen = coop_tail_dispatches();
        assert_eq!(
            (c.coop, c.grouped, seen),
            (1, 0, tails),
            "{scheme:?} m={m} k={k} n={n}: {} whole 32-row row groups and {tails} short last \
             one: {c:?}",
            m / 32
        );
    }
    {
        let (scheme, ggml) = (QuantScheme::GgufQ4K, mahbot_rlx_gguf::GgmlType::Q4K);
        let (m, k, n) = (47usize, 2048usize, 12288usize);
        if !coop_admits(scheme, m, k, n) {
        } else {
            let (g, packed, x) = case(scheme, ggml, m, k, n);
            let _no_tail = mahbot_rlx_ir::env::RuntimeOverrides::install(Some((
                "RLX_WGPU_GEMM_COOP_TAIL_DISABLE",
                "1",
            )));
            reset_route_counts();
            reset_coop_tail_dispatches();
            let _ = run(Device::Gpu, g, &packed, &x);
            let c = route_counts();
            let seen = coop_tail_dispatches();
            assert_eq!(
                (c.coop, c.grouped, seen),
                (1, 0, 0),
                "{scheme:?} m={m} k={k} n={n}: the lever restores the full last tile and must \
                 leave the route alone: {c:?}"
            );
        }
    }
    for &(m, admitted) in &[(21usize, false), (22usize, true)] {
        let (scheme, ggml) = (QuantScheme::GgufQ4K, mahbot_rlx_gguf::GgmlType::Q4K);
        let (k, n) = (2048usize, 12288usize);
        assert_eq!(
            coop_admits(scheme, m, k, n),
            admitted,
            "{scheme:?} m={m} k={k} n={n}: {} of the 32-row dispatch's rows are past \
             `m`, and the admission allows at most a third",
            32 - m
        );
        let (g, packed, x) = case(scheme, ggml, m, k, n);
        reset_route_counts();
        let _ = run(Device::Gpu, g, &packed, &x);
        let c = route_counts();
        assert_eq!(
            (c.coop, c.grouped),
            if admitted { (1, 0) } else { (0, 1) },
            "{scheme:?} m={m} k={k} n={n}: the census must follow the rounding term: {c:?}"
        );
    }
    let chunked: &[(QuantScheme, mahbot_rlx_gguf::GgmlType, usize, usize)] = &[
        (QuantScheme::GgufQ4K, mahbot_rlx_gguf::GgmlType::Q4K, 4, 256),
        (QuantScheme::GgufQ6K, mahbot_rlx_gguf::GgmlType::Q6K, 4, 256),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            96,
            256,
        ),
        (
            QuantScheme::GgufQ8_0,
            mahbot_rlx_gguf::GgmlType::Q8_0,
            4,
            256,
        ),
        (
            QuantScheme::GgufQ8_0,
            mahbot_rlx_gguf::GgmlType::Q8_0,
            4,
            288,
        ),
    ];
    for &(scheme, ggml, m, k) in chunked {
        let (g, packed, x) = case(scheme, ggml, m, k, 16384);
        mahbot_rlx_ir::env::set("RLX_WGPU_MAX_BIND_MB", "1");
        let coop = coop_admits(scheme, m, k, 16384);
        reset_route_counts();
        let gpu = run(Device::Gpu, g.clone(), &packed, &x);
        let c = route_counts();
        let cpu = run(Device::Cpu, g, &packed, &x);
        mahbot_rlx_ir::env::unset("RLX_WGPU_MAX_BIND_MB");
        assert_eq!(
            (c.coop, c.grouped, c.per_row),
            if coop { (1, 0, 0) } else { (0, 1, 0) },
            "{scheme:?} m={m} k={k}: a weight window over the binding limit must still \
             be one fused multi-row dispatch, and a chunked one is the row-grouped tile: \
             {c:?}"
        );
        let max_abs = max_abs_diff(&gpu, &cpu);
        let tol = packed_bar_at(c.coop > 0, common::magnitude(&cpu));
        assert!(
            max_abs <= tol,
            "chunked-window {scheme:?} m={m} k={k}: max_abs {max_abs} > {tol}"
        );
    }
    {
        let (scheme, ggml, m, k, n) = (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            4usize,
            4096usize,
            908usize,
        );
        let (g, packed, x) = case(scheme, ggml, m, k, n);
        mahbot_rlx_ir::env::set("RLX_WGPU_MAX_BIND_MB", "1");
        reset_route_counts();
        let gpu = run(Device::Gpu, g.clone(), &packed, &x);
        let c = route_counts();
        let cpu = run(Device::Cpu, g, &packed, &x);
        mahbot_rlx_ir::env::unset("RLX_WGPU_MAX_BIND_MB");
        assert_eq!(
            (c.grouped, c.per_row),
            (1, 0),
            "{scheme:?} m={m} k={k} n={n}: two column chunks are the row-grouped tile: {c:?}"
        );
        let max_abs = max_abs_diff(&gpu, &cpu);
        assert!(
            max_abs <= common::PACKED_BAR,
            "chunk-aligned-window {scheme:?} m={m} k={k} n={n}: max_abs {max_abs} > {}",
            common::PACKED_BAR
        );
    }
    {
        let (k, n, m) = (256usize, 16384usize, 4usize);
        let (g, packed, x) = case(
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            m,
            k,
            n,
        );
        mahbot_rlx_ir::env::set("RLX_WGPU_MAX_BIND_MB", "1");
        reset_route_counts();
        let grouped = run(Device::Gpu, g, &packed, &x);
        let c = route_counts();
        let mut worst = 0.0f32;
        for r in 0..m {
            let (g1, _, _) = case(
                QuantScheme::GgufQ4K,
                mahbot_rlx_gguf::GgmlType::Q4K,
                1,
                k,
                n,
            );
            let row = run(Device::Gpu, g1, &packed, &x[r * k..(r + 1) * k]);
            worst = worst.max(max_abs_diff(&grouped[r * n..(r + 1) * n], &row));
        }
        mahbot_rlx_ir::env::unset("RLX_WGPU_MAX_BIND_MB");
        assert_eq!(
            (c.grouped, c.per_row),
            (1, 0),
            "the reference run must itself be the grouped path: {c:?}"
        );
        assert!(worst <= 1e-2, "grouped vs per-row max_abs {worst} > 1e-2");
    }
    {
        let (k, na, nb, m) = (256usize, 8192usize, 8192usize, 4usize);
        let packed_of = |ggml: mahbot_rlx_gguf::GgmlType, n: usize| {
            let w_row: Vec<f32> = (0..k * n)
                .map(|i| ((i as f32) * 0.011).sin() * 0.5)
                .collect();
            mahbot_rlx_gguf::quantize(&w_row, ggml).expect("quantize")
        };
        let (wa, wb) = (
            packed_of(mahbot_rlx_gguf::GgmlType::Q4K, na),
            packed_of(mahbot_rlx_gguf::GgmlType::Q6K, nb),
        );
        let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin()).collect();
        let mut g = Graph::new("wgpu_gguf_route_two_weights");
        let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
        let pa = g.param("wa", Shape::new(&[wa.len()], DType::U8));
        let pb = g.param("wb", Shape::new(&[wb.len()], DType::U8));
        let ya = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ4K,
            },
            vec![x_in, pa],
            Shape::new(&[m, na], DType::F32),
        );
        let yb = g.add_node(
            Op::DequantMatMul {
                scheme: QuantScheme::GgufQ6K,
            },
            vec![x_in, pb],
            Shape::new(&[m, nb], DType::F32),
        );
        g.set_outputs(vec![ya, yb]);
        mahbot_rlx_ir::env::set("RLX_WGPU_MAX_BIND_MB", "1");
        let mut c = Session::new(Device::Gpu).compile(g);
        c.set_param_typed("wa", &wa, DType::U8);
        c.set_param_typed("wb", &wb, DType::U8);
        let _ = c.run(&[("x", &x)]);
        reset_route_counts();
        let got = c.run(&[("x", &x)]);
        let counts = route_counts();
        mahbot_rlx_ir::env::unset("RLX_WGPU_MAX_BIND_MB");
        assert_eq!(
            (counts.grouped, counts.per_row),
            (2, 0),
            "both packed ops must be grouped: {counts:?}"
        );
        for (i, (scheme, ggml, n)) in [
            (QuantScheme::GgufQ4K, mahbot_rlx_gguf::GgmlType::Q4K, na),
            (QuantScheme::GgufQ6K, mahbot_rlx_gguf::GgmlType::Q6K, nb),
        ]
        .into_iter()
        .enumerate()
        {
            let (g1, packed, x1) = case(scheme, ggml, m, k, n);
            let want = run(Device::Cpu, g1, &packed, &x1);
            let max_abs = max_abs_diff(&got[i], &want);
            assert!(
                max_abs <= 1e-2,
                "two weights: op{i} {scheme:?} max_abs {max_abs} > 1e-2"
            );
        }
    }
    {
        let (k, n) = (256usize, 640usize);
        let (g, packed, x) = case(
            QuantScheme::GgufQ1_0,
            mahbot_rlx_gguf::GgmlType::Q1_0,
            1,
            k,
            n,
        );
        reset_route_counts();
        reset_gemv_one_row_shape();
        let gpu = run(Device::Gpu, g.clone(), &packed, &x);
        let c = route_counts();
        let shape = gemv_one_row_shape().expect("the one-row arm must record its shape");
        let cpu = run(Device::Cpu, g, &packed, &x);
        let max_abs = max_abs_diff(&gpu, &cpu);
        assert_eq!(
            (c.per_row, c.q1_0_gemm),
            (1, 0),
            "Q1_0 m=1 must take the one-row arm, not the tiled GEMM: {c:?}"
        );
        assert_eq!(
            (
                shape.cols_per_workgroup,
                shape.threads_per_workgroup,
                shape.workgroups
            ),
            (64, 64, n.div_ceil(64) as u32),
            "this arm keeps one thread per output column, 64 columns to a \
             workgroup: {shape:?}"
        );
        assert!(max_abs <= 1e-2, "GgufQ1_0 m=1: max_abs {max_abs} > 1e-2");
    }
    for (scheme, ggml) in [
        (QuantScheme::GgufQ4K, mahbot_rlx_gguf::GgmlType::Q4K),
        (QuantScheme::GgufQ6K, mahbot_rlx_gguf::GgmlType::Q6K),
        (QuantScheme::GgufQ8_0, mahbot_rlx_gguf::GgmlType::Q8_0),
    ] {
        for &(k, n, batches) in &[
            (1024usize, 1024usize, &[&[][..], &[1][..]][..]),
            (1024, 6144, &[&[][..], &[1][..]][..]),
            (4096, 1024, &[&[][..]][..]),
            (1024, 1, &[&[][..]][..]),
            (1024, 3, &[&[][..]][..]),
            (2048, 6145, &[&[][..]][..]),
        ] {
            for &batch in batches {
                let (g, packed, x) = case_batched(scheme, ggml, batch, 1, k, n);
                reset_route_counts();
                reset_gemv_one_row_shape();
                let gpu = run(Device::Gpu, g.clone(), &packed, &x);
                let counts = route_counts();
                let shape = gemv_one_row_shape().expect("the one-row arm must record its shape");
                assert_eq!(
                    (counts.per_row, counts.grouped),
                    (1, 0),
                    "{scheme:?} m=1 k={k} n={n} batch={batch:?}: {counts:?}"
                );
                if subgroup_arm(&shape) {
                    assert_eq!(
                        shape.threads_per_workgroup, 128,
                        "{scheme:?} k={k} n={n} batch={batch:?}: the wide arm runs \
                         GEMV_WIDE_THREADS threads per workgroup: {shape:?}"
                    );
                    assert_eq!(
                        shape.workgroups,
                        n.div_ceil(shape.cols_per_workgroup as usize) as u32,
                        "{scheme:?} k={k} n={n} batch={batch:?}: the wide arm's dispatch \
                         is one workgroup per `cols_per_workgroup` columns: {shape:?}"
                    );
                    let dev = wgpu_device().expect("wgpu device: the run above used one");
                    let scheme_id = scheme.gpu_dequant_scheme_id().expect("a GPU scheme");
                    let (want_arm, want_cols) = match gemv_ilp_serves_chunk(
                        gemv_ilp_cols_per_wg(&dev.device, scheme_id),
                        gemv_subgroup_width(&dev.device),
                        scheme_id,
                        k,
                        n,
                    ) {
                        Some(pair) => (1u32, pair),
                        None => (
                            2,
                            gemv_wide_cols_per_wg(&dev.device)
                                .expect("the subgroup arm ran, so the probe read a width"),
                        ),
                    };
                    let want_workgroups = if want_arm == 1 {
                        (n / want_cols as usize) as u32
                    } else {
                        n.div_ceil(want_cols as usize) as u32
                    };
                    assert_eq!(
                        (shape.arm, shape.cols_per_workgroup, shape.workgroups),
                        (want_arm, want_cols, want_workgroups),
                        "{scheme:?} k={k} n={n} batch={batch:?}: the entry the arm's own \
                         rules pick for this shape: {shape:?}"
                    );
                } else {
                    assert_eq!(
                        (
                            shape.cols_per_workgroup,
                            shape.threads_per_workgroup,
                            shape.workgroups
                        ),
                        (2, 32, n.div_ceil(2) as u32),
                        "{scheme:?} k={k} n={n} batch={batch:?}: one row's work is its output \
                         columns times its contraction — a workgroup per two columns, its 32 \
                         lanes splitting each column, `ceil(n / 2)` workgroups and no tile \
                         rows: {shape:?}"
                    );
                }
                let cpu = common::f32_row_reference(ggml, &packed, &x, k, n);
                let max_abs = max_abs_diff(&gpu, &cpu);
                assert!(
                    max_abs <= 1e-2,
                    "{scheme:?} k={k} n={n} batch={batch:?}: max_abs {max_abs} > 1e-2"
                );
            }
        }
    }
    for (scheme, ggml) in [
        (QuantScheme::GgufQ4K, mahbot_rlx_gguf::GgmlType::Q4K),
        (QuantScheme::GgufQ6K, mahbot_rlx_gguf::GgmlType::Q6K),
    ] {
        for (k, n, iters) in [
            (1024usize, 1024usize, 200usize),
            (1024, 6144, 200),
            (1024, 16384, 40),
            (1024, 32768, 40),
            (1024, 65536, 40),
        ] {
            let (g, packed, x) = case(scheme, ggml, 1, k, n);
            let mut c = Session::new(Device::Gpu).compile(g);
            c.set_param_typed("w", &packed, DType::U8);
            let warm = c.run(&[("x", &x)]);
            assert_eq!(warm[0].len(), n, "one row of {n} columns");
            let mut best_us = f64::MAX;
            for _ in 0..3 {
                let start = mahbot_rlx_runtime::Tick::now();
                for _ in 0..iters {
                    let _ = c.run(&[("x", &x)]);
                }
                best_us = best_us.min(mahbot_rlx_runtime::Tick::now().elapsed_us(start));
            }
            let _streamed_mib = (packed.len() * iters) as f64 / (1024.0 * 1024.0);
        }
    }
    {
        const ROUNDS: usize = 5;
        for &(m, k, n) in &[
            (13usize, 1024usize, 1024usize),
            (13, 1024, 4096),
            (13, 4096, 1024),
            (17, 1024, 1024),
            (17, 1024, 3072),
            (17, 3072, 1024),
            (72, 512, 512),
            (72, 512, 1024),
            (72, 1024, 512),
            (13, 128, 1024),
            (13, 288, 1024),
            (13, 896, 1024),
            (13, 32, 1024),
            (1, 1024, 1024),
            (2, 1024, 1024),
            (8, 1024, 1024),
            (96, 1024, 1024),
            (192, 1024, 1024),
            (276, 1024, 1024),
            (512, 1024, 1024),
            (1024, 1024, 1024),
        ] {
            let (g, packed, x) = case(
                QuantScheme::GgufQ8_0,
                mahbot_rlx_gguf::GgmlType::Q8_0,
                m,
                k,
                n,
            );
            let mut c = Session::new(Device::Gpu).compile(g);
            c.set_param_typed("w", &packed, DType::U8);
            let _ = c.run(&[("x", &x)]);
            reset_route_counts();
            reset_device_counts();
            reset_gemv_one_row_shape();
            let direct = c.run(&[("x", &x)]).remove(0);
            let a = route_counts();
            let a_submits = device_submit_count();
            let a_waits = device_wait_count();
            mahbot_rlx_ir::env::set("RLX_WGPU_Q8_0_GEMM_DISABLE", "1");
            reset_route_counts();
            reset_device_counts();
            let slab = c.run(&[("x", &x)]).remove(0);
            let b = route_counts();
            let b_submits = device_submit_count();
            let _b_waits = device_wait_count();
            mahbot_rlx_ir::env::unset("RLX_WGPU_Q8_0_GEMM_DISABLE");
            let direct_arm = m > 1;
            let coop = coop_admits(QuantScheme::GgufQ8_0, m, k, n);
            assert_eq!(
                (
                    a.coop, a.per_row, a.grouped, a.scratch, b.coop, b.per_row, b.grouped,
                    b.scratch
                ),
                if direct_arm {
                    if coop {
                        (1, 0, 0, 0, 0, 0, 0, 1)
                    } else {
                        (0, 0, 1, 0, 0, 0, 0, 1)
                    }
                } else {
                    (0, 1, 0, 0, 0, 1, 0, 0)
                },
                "Q8_0 m={m} k={k} n={n}: the arm must be the default route and the \
                 switch must lower it to the slab above one row, while the single-row \
                 arm has no lever at all: {a:?} / {b:?}"
            );
            let mut a_us = f64::MAX;
            let mut b_us = f64::MAX;
            for _ in 0..ROUNDS {
                let t0 = mahbot_rlx_runtime::Tick::now();
                let _ = c.run(&[("x", &x)]);
                a_us = a_us.min(mahbot_rlx_runtime::Tick::now().elapsed_us(t0));
                mahbot_rlx_ir::env::set("RLX_WGPU_Q8_0_GEMM_DISABLE", "1");
                let t0 = mahbot_rlx_runtime::Tick::now();
                let _ = c.run(&[("x", &x)]);
                b_us = b_us.min(mahbot_rlx_runtime::Tick::now().elapsed_us(t0));
                mahbot_rlx_ir::env::unset("RLX_WGPU_Q8_0_GEMM_DISABLE");
            }
            let _packed_mib = packed.len() as f64 / (1024.0 * 1024.0);
            if direct_arm {
                let floor = if step_by_step { 1 } else { 3 };
                let arrangement = if step_by_step {
                    "step-by-step (`RLX_WGPU_ONE_OP_PER_PASS=1`)"
                } else {
                    "joined"
                };
                assert!(
                    b_submits >= a_submits + floor,
                    "Q8_0 m={m} k={k} n={n}: in the {arrangement} arrangement the \
                     refused call must cost at least {floor} submission(s) more than \
                     the arm's {a_submits}, not {b_submits}"
                );
                if !step_by_step && matches!((m, k), (13, 128) | (13, 288) | (13, 896) | (13, 32)) {
                    assert_eq!(
                        (a_submits, a_waits),
                        (1, 1),
                        "Q8_0 m={m} k={k} n={n}: an admitted call must ride the graph's \
                         single submission and open none of its own, as the row-aligned \
                         ones do: took {a_submits} submission(s) and {a_waits} wait(s)"
                    );
                }
                let vs_slab = max_abs_diff(&direct, &slab);
                let slab_tol = packed_bar_at(a.coop > 0, common::magnitude(&slab));
                assert!(
                    vs_slab <= slab_tol,
                    "byte-direct Q8_0 m={m} k={k} n={n}: {vs_slab} from the slab route, \
                     over {slab_tol}"
                );
                if m <= 72 {
                    let (gc, _, _) = case(
                        QuantScheme::GgufQ8_0,
                        mahbot_rlx_gguf::GgmlType::Q8_0,
                        m,
                        k,
                        n,
                    );
                    let cpu = run(Device::Cpu, gc, &packed, &x);
                    let max_abs = max_abs_diff(&direct, &cpu);
                    let tol = packed_bar_at(a.coop > 0, common::magnitude(&cpu));
                    assert!(
                        max_abs <= tol,
                        "byte-direct Q8_0 m={m} k={k} n={n}: max_abs {max_abs} > {tol}"
                    );
                }
            }
            if !direct_arm {
                let shape = gemv_one_row_shape().expect("a single-row dispatch records its shape");
                let dev = wgpu_device().expect("wgpu device: the run above used one");
                let cols = one_row_geometry(dev, &shape);
                assert_eq!(
                    shape.workgroups as usize,
                    n.div_ceil(cols),
                    "Q8_0 m={m} k={k} n={n}: the single-row arm's own geometry: {shape:?}"
                );
                let _dispatches = mahbot_rlx_wgpu::gguf_gpu::gemv_one_row_dispatches(
                    &dev.device,
                    mahbot_rlx_wgpu::gguf_host::gguf_scheme_id(QuantScheme::GgufQ8_0),
                    k,
                    n,
                )
                .expect("this scheme's one-row arm: the chunking rule answers for it");
                let (gc, _, _) = case(
                    QuantScheme::GgufQ8_0,
                    mahbot_rlx_gguf::GgmlType::Q8_0,
                    m,
                    k,
                    n,
                );
                let (expanding, expanding_routes, _slab_submits, _slab_waits) =
                    one_row_slab_leg(dev, &gc, k, n, &packed, &x);
                let vs_expanding = max_abs_diff(&direct, &expanding);
                assert_eq!(
                    (
                        expanding_routes.per_row,
                        expanding_routes.grouped,
                        expanding_routes.scratch
                    ),
                    (0, 0, 1),
                    "Q8_0 m={m} k={k} n={n}: the driven leg must be the slab this \
                     arm replaced: {expanding_routes:?}"
                );
                if !step_by_step {
                    assert_eq!(
                        (a_submits, a_waits),
                        (1, 1),
                        "Q8_0 m={m} k={k} n={n}: joined, the one-row call must ride the \
                         graph's single submission and open none of its own: took \
                         {a_submits} submission(s) and {a_waits} wait(s)"
                    );
                }
                assert!(
                    vs_expanding <= 1e-2,
                    "the one-row arm against the slab it replaced at Q8_0 m={m} k={k} \
                     n={n}: {vs_expanding}"
                );
            }
        }
    }
    {
        let (k, n) = (256usize, 16384usize);
        let (g, packed, x) = case(
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            1,
            k,
            n,
        );
        mahbot_rlx_ir::env::set("RLX_WGPU_MAX_BIND_MB", "1");
        reset_route_counts();
        reset_gemv_one_row_shape();
        let gpu = run(Device::Gpu, g.clone(), &packed, &x);
        let counts = route_counts();
        let shape = gemv_one_row_shape().expect("the one-row arm must record its shape");
        let cpu = run(Device::Cpu, g, &packed, &x);
        mahbot_rlx_ir::env::unset("RLX_WGPU_MAX_BIND_MB");
        assert_eq!(
            (counts.per_row, counts.grouped),
            (1, 0),
            "a 1 MiB window must still take the one-row arm: {counts:?}"
        );
        let cols = one_row_geometry(
            wgpu_device().expect("wgpu device: the run above used one"),
            &shape,
        );
        assert!(
            shape.workgroups as usize > 0 && (shape.workgroups as usize) < n.div_ceil(cols),
            "the window must have been split into more than one chunk: {shape:?}"
        );
        let max_abs = max_abs_diff(&gpu, &cpu);
        assert!(
            max_abs <= 1e-2,
            "chunked one-row GgufQ4K k={k} n={n}: max_abs {max_abs} > 1e-2"
        );
    }
    {
        let dev = wgpu_device().expect("wgpu device: the run above used one");
        let cols_per_wg =
            gemv_wide_cols_per_wg(&dev.device).expect("the subgroup arm: the arm this cell drives");
        let (k, n) = (256usize, 65_535 * cols_per_wg as usize + 2);
        let (g, packed, x) = case(
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            1,
            k,
            n,
        );
        reset_route_counts();
        reset_gemv_one_row_shape();
        let gpu = run(Device::Gpu, g.clone(), &packed, &x);
        let counts = route_counts();
        let shape = gemv_one_row_shape().expect("the one-row arm must record its shape");
        let cpu = run(Device::Cpu, g, &packed, &x);
        assert_eq!(
            (counts.per_row, counts.grouped),
            (1, 0),
            "an output over the dispatch cap must still take the one-row arm: {counts:?}"
        );
        let scheme = mahbot_rlx_wgpu::gguf_host::gguf_scheme_id(QuantScheme::GgufQ4K);
        let cut = mahbot_rlx_wgpu::gguf_gpu::gemv_one_row_chunk_cols(&dev.device, scheme, k);
        assert!(
            cut <= 65_535 * shape.cols_per_workgroup as usize,
            "a chunk of {cut} columns needs more workgroups than one dispatch \
             dimension has at {} columns a workgroup: {shape:?}",
            shape.cols_per_workgroup
        );
        let last_cols = match n % cut {
            0 => cut,
            rem => rem,
        };
        assert_eq!(
            shape.workgroups as usize,
            last_cols.div_ceil(shape.cols_per_workgroup as usize),
            "a chunk is {cut} columns, so {n} columns leave a {last_cols}-column \
             last one: {shape:?}"
        );
        let max_abs = max_abs_diff(&gpu, &cpu);
        assert!(
            max_abs <= 1e-2,
            "capped one-row GgufQ4K k={k} n={n}: max_abs {max_abs} > 1e-2"
        );
    }
    let pooled = mahbot_rlx_wgpu::gguf_gpu::pooled_out_buf_bytes();
    assert!(
        pooled > 0 && pooled <= 256 * 1024 * 1024,
        "pooled out slab {pooled} bytes must be reported and inside the 256 MiB cap"
    );
    a_slabless_arena_recomputes_on_the_host();
}
