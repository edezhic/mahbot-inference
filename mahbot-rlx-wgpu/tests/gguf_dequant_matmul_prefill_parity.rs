// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Packed GGUF `Op::DequantMatMul` parity — wgpu vs CPU, prefill and decode.

mod common;
use common::{COOP_REL_BAR, coop_bar_at};
use mahbot_rlx_ir::op::{Activation, BinaryOp};
use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{CompiledGraph, Device, Session};

#[derive(Clone)]
struct Cell {
    scheme: QuantScheme,
    ggml: mahbot_rlx_gguf::GgmlType,
    batch: &'static [usize],
    m: usize,
    k: usize,
    n: usize,
    tol: f32,
    label: String,
}

enum Param {
    U8(Vec<u8>),
    F32(Vec<f32>),
}

fn set_params(c: &mut CompiledGraph, params: &[(String, Param)]) {
    for (name, p) in params {
        match p {
            Param::U8(b) => c.set_param_typed(name, b, DType::U8),
            Param::F32(v) => c.set_param(name, v),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Finiteness {
    nan: usize,
    pos_inf: usize,
    neg_inf: usize,
}

impl Finiteness {
    fn count(v: &[f32]) -> Self {
        Self {
            nan: v.iter().filter(|x| x.is_nan()).count(),
            pos_inf: v.iter().filter(|x| **x == f32::INFINITY).count(),
            neg_inf: v.iter().filter(|x| **x == f32::NEG_INFINITY).count(),
        }
    }
    fn is_clean(self) -> bool {
        self.nan + self.pos_inf + self.neg_inf == 0
    }
}

struct Measured {
    max_abs: f32,
    cpu_max: f32,
    gpu_max: f32,
    zero_max: f32,
    input_dep: f32,
    repeat_max_abs: f32,
}

fn max_abs(v: &[f32]) -> f32 {
    v.iter().map(|x| x.abs()).fold(0.0f32, f32::max)
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn measure(
    label: &str,
    g: &Graph,
    params: &[(String, Param)],
    x: &[f32],
    out_elems: usize,
    reference: Option<&[f32]>,
) -> Measured {
    let zero = vec![0.0f32; x.len()];
    let mut cg = Session::new(Device::Gpu).compile(g.clone());
    set_params(&mut cg, params);
    let gpu = cg.run(&[("x", x)]).remove(0);
    let gpu_zero = cg.run(&[("x", zero.as_slice())]).remove(0);
    let mut cc = Session::new(Device::Cpu).compile(g.clone());
    set_params(&mut cc, params);
    let cpu = cc.run(&[("x", x)]).remove(0);
    let mut cg2 = Session::new(Device::Gpu).compile(g.clone());
    set_params(&mut cg2, params);
    let gpu2 = cg2.run(&[("x", x)]).remove(0);
    let mut cc2 = Session::new(Device::Cpu).compile(g.clone());
    set_params(&mut cc2, params);
    let cpu2 = cc2.run(&[("x", x)]).remove(0);
    for (what, v) in [
        ("gpu", &gpu),
        ("gpu_zero", &gpu_zero),
        ("cpu", &cpu),
        ("gpu2", &gpu2),
        ("cpu2", &cpu2),
    ] {
        assert_eq!(v.len(), out_elems, "{label}: {what} output length");
    }
    let reference = reference.unwrap_or(&cpu);
    assert_eq!(
        reference.len(),
        out_elems,
        "{label}: reference output length"
    );
    let gpu_fin = Finiteness::count(&gpu);
    let cpu_fin = Finiteness::count(&cpu);
    let zero_fin = Finiteness::count(&gpu_zero);
    let gpu2_fin = Finiteness::count(&gpu2);
    let cpu2_fin = Finiteness::count(&cpu2);
    let ref_fin = Finiteness::count(reference);
    assert!(
        gpu_fin.is_clean()
            && cpu_fin.is_clean()
            && zero_fin.is_clean()
            && gpu2_fin.is_clean()
            && cpu2_fin.is_clean()
            && ref_fin.is_clean(),
        "{label}: non-finite output — gpu={gpu_fin:?} cpu={cpu_fin:?} zero={zero_fin:?} \
         gpu2={gpu2_fin:?} cpu2={cpu2_fin:?} ref={ref_fin:?}"
    );
    let measured = Measured {
        cpu_max: max_abs(reference),
        gpu_max: max_abs(&gpu),
        zero_max: max_abs(&gpu_zero),
        max_abs: max_diff(reference, &gpu),
        input_dep: max_diff(&gpu, &gpu_zero),
        repeat_max_abs: max_diff(&gpu, &gpu2).max(max_diff(&cpu, &cpu2)),
    };
    assert!(
        measured.cpu_max.is_finite() && measured.cpu_max > 0.0,
        "{label}: reference is zero or non-finite (cpu_max={})",
        measured.cpu_max
    );
    measured
}

fn assert_measured(label: &str, r: &Measured, tol: f32) {
    assert!(r.gpu_max > 0.0, "{label}: wgpu output is all zeros");
    assert!(
        r.zero_max <= tol,
        "{label}: zero input did not produce ~zero output (zero_max={})",
        r.zero_max
    );
    assert!(
        r.max_abs <= tol,
        "{label}: wgpu vs CPU max_abs={} (tol {tol})",
        r.max_abs
    );
    assert!(
        r.input_dep > tol,
        "{label}: output is input-independent (zero-input delta={})",
        r.input_dep
    );
    assert!(
        r.repeat_max_abs <= tol,
        "{label}: in-process re-run disagrees by {}",
        r.repeat_max_abs
    );
}

fn wgpu_has_fused_route(scheme: QuantScheme) -> bool {
    scheme
        .gpu_dequant_scheme_id()
        .is_some_and(mahbot_rlx_wgpu::gguf_gpu::gemv_supports_scheme)
}

const ROUTE_PER_ROW: &str = "per-row GEMV (fused, no scratch)";
const ROUTE_GROUPED: &str = "row-grouped fused GEMM (8 rows/tile, one weight read per tile of \
     quant bytes, no scratch; a split Q4_K chunk reads each block's header twice)";
const ROUTE_SCRATCH: &str = "dequant_scratch + matmul_bt (in-arena f32 scratch k*n*4)";
const ROUTE_HOST: &str = "host dequant (k is not a whole number of GGUF blocks, which \
     the fused GEMV/GEMM reads, so at m > 1 no fused route applies)";
const ROUTE_HOST_NO_SLAB: &str = "host dequant (the graph booked no in-arena f32 scratch slab)";

const ROUTE_COOP: &str = "cooperative-matrix fused GEMM (32 rows/tile, 128 columns, the packed weight \
     decoded into a workgroup f16 stage, f32 accumulator; one weight read per 32-row tile, no scratch)";
fn blocks(scheme: QuantScheme) -> String {
    format!(
        "{}-elem/{}-byte blocks",
        scheme.gguf_block_size(),
        scheme.gguf_block_bytes()
    )
}

fn coop_route(scheme: QuantScheme) -> String {
    format!("{ROUTE_COOP}; {}", blocks(scheme))
}

fn wgpu_route(scheme: QuantScheme, m: usize, k: usize, arena_scratch_reserved: bool) -> String {
    let block_elems = scheme.gguf_block_size() as usize;
    let blocks = blocks(scheme);
    if scheme == QuantScheme::GgufQ8_0 {
        if m == 1 && k.is_multiple_of(block_elems) {
            return format!(
                "{ROUTE_PER_ROW}; {blocks}; one row on this scheme's own 32-element blocks"
            );
        }
        if !arena_scratch_reserved {
            return format!("{ROUTE_HOST_NO_SLAB}; {blocks}; no slab booked");
        }
        if m > 1 && k.is_multiple_of(block_elems) {
            return format!(
                "{ROUTE_GROUPED}; {blocks}; k%{block_elems}==0 (whole 32-element blocks, \
                 tiles of eight included — the gate is the block, not the tile)"
            );
        }
        let why = if m == 1 {
            "one row, but off this scheme's own 32-element blocks"
        } else {
            "k is not a whole number of this scheme's 32-element blocks"
        };
        return format!("{ROUTE_SCRATCH}; {blocks}; {why}");
    }
    if !wgpu_has_fused_route(scheme) {
        return match scheme {
            QuantScheme::GgufQ5K => {
                let partial = if k.is_multiple_of(block_elems) {
                    String::new()
                } else {
                    format!(" (verified by this cell: k={k} is not a whole number of blocks)")
                };
                format!(
                    "{ROUTE_SCRATCH}; {blocks}; no k gate — the scratch kernel has no block-multiple \
                     requirement{partial}; ONE route at every m"
                )
            }
            _ => ROUTE_SCRATCH.to_string(),
        };
    }
    let aligned = k.is_multiple_of(block_elems);
    match scheme {
        QuantScheme::GgufQ4K | QuantScheme::GgufQ6K if m == 1 => {
            format!(
                "{ROUTE_PER_ROW}; {blocks}; one row per call, for a k that is a multiple of four"
            )
        }
        QuantScheme::GgufQ4K | QuantScheme::GgufQ6K if aligned => {
            format!("{ROUTE_GROUPED}; {blocks}; k%256==0")
        }
        QuantScheme::GgufQ4K | QuantScheme::GgufQ6K if arena_scratch_reserved => {
            format!("{ROUTE_SCRATCH}; {blocks}; unaligned k, so no fused GEMM")
        }
        QuantScheme::GgufQ4K | QuantScheme::GgufQ6K => format!("{ROUTE_HOST}; {blocks}"),
        QuantScheme::GgufQ1_0 => {
            format!("tiled Q1_0 GEMM (one dispatch, no scratch); {blocks}; no k gate")
        }
        _ => ROUTE_SCRATCH.to_string(),
    }
}

fn run_case(cell: &Cell) -> Measured {
    let Cell {
        scheme,
        ggml,
        batch,
        m,
        k,
        n,
        tol: bar,
        label,
    } = cell.clone();
    let w_row: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.011).sin() * 0.5)
        .collect();
    let packed = mahbot_rlx_gguf::quantize(&w_row, ggml).expect("quantize");
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin()).collect();
    let mut in_shape = batch.to_vec();
    in_shape.extend_from_slice(&[m, k]);
    let mut out_shape = batch.to_vec();
    out_shape.extend_from_slice(&[m, n]);
    let mut g = Graph::new("wgpu_gguf_dq_prefill");
    let x_in = g.input("x", Shape::new(&in_shape, DType::F32));
    let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul { scheme },
        vec![x_in, w],
        Shape::new(&out_shape, DType::F32),
    );
    g.set_outputs(vec![y]);
    let reference = common::needs_f32_row_reference(m)
        .then(|| common::f32_row_reference(ggml, &packed, &x, k, n));
    let params = vec![("w".to_string(), Param::U8(packed))];
    let measured = measure(
        &label,
        &g,
        &params,
        &x,
        out_shape.iter().product(),
        reference.as_deref(),
    );
    let coop = mahbot_rlx_wgpu::gguf_gpu::coop_gemm_admits(
        m,
        k,
        n,
        mahbot_rlx_wgpu::gguf_host::gguf_scheme_id(scheme),
        &mahbot_rlx_wgpu::wgpu_device()
            .expect("a wgpu device: this test skips without one")
            .device,
    );
    let tol = if coop {
        coop_bar_at(measured.cpu_max)
    } else {
        bar
    };
    assert_measured(&label, &measured, tol);
    measured
}

#[test]
fn wgpu_gguf_dequant_matmul_prefill_matches_cpu() {
    if common::no_gpu_device() {
        return;
    }
    let cases: &[(
        QuantScheme,
        mahbot_rlx_gguf::GgmlType,
        usize,
        usize,
        usize,
        f32,
    )] = &[
        (
            QuantScheme::GgufQ8_0,
            mahbot_rlx_gguf::GgmlType::Q8_0,
            64,
            256,
            64,
            1e-2,
        ),
        (
            QuantScheme::GgufQ8_0,
            mahbot_rlx_gguf::GgmlType::Q8_0,
            21,
            96,
            70,
            1e-2,
        ),
        (
            QuantScheme::GgufQ8_0,
            mahbot_rlx_gguf::GgmlType::Q8_0,
            228,
            3072,
            9216,
            1e-2,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            4,
            256,
            8,
            1e-2,
        ),
        (
            QuantScheme::GgufQ6K,
            mahbot_rlx_gguf::GgmlType::Q6K,
            4,
            256,
            8,
            1e-2,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            21,
            256,
            640,
            1e-2,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            21,
            640,
            2048,
            1e-2,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            31,
            2048,
            2048,
            1e-2,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            47,
            2048,
            2048,
            1e-2,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            95,
            2048,
            2048,
            1e-2,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            111,
            2048,
            2048,
            1e-2,
        ),
        (
            QuantScheme::GgufQ6K,
            mahbot_rlx_gguf::GgmlType::Q6K,
            95,
            6144,
            2048,
            1e-2,
        ),
        (
            QuantScheme::GgufQ8_0,
            mahbot_rlx_gguf::GgmlType::Q8_0,
            96,
            1024,
            4096,
            1e-2,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            16,
            256,
            640,
            1e-2,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            96,
            256,
            640,
            1e-2,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            96,
            512,
            1024,
            1e-2,
        ),
        (
            QuantScheme::GgufQ6K,
            mahbot_rlx_gguf::GgmlType::Q6K,
            96,
            256,
            640,
            1e-2,
        ),
        (
            QuantScheme::GgufQ6K,
            mahbot_rlx_gguf::GgmlType::Q6K,
            16,
            512,
            1024,
            1e-2,
        ),
        (
            QuantScheme::GgufQ6K,
            mahbot_rlx_gguf::GgmlType::Q6K,
            21,
            2048,
            640,
            1e-2,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            5,
            1536,
            12288,
            1e-2,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            5,
            12288,
            1536,
            1e-2,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            5,
            256,
            100,
            1e-2,
        ),
        (
            QuantScheme::GgufQ4K,
            mahbot_rlx_gguf::GgmlType::Q4K,
            104,
            512,
            128,
            1e-2,
        ),
        (
            QuantScheme::GgufQ5_0,
            mahbot_rlx_gguf::GgmlType::Q5_0,
            21,
            640,
            1024,
            1e-2,
        ),
        (
            QuantScheme::GgufQ5_0,
            mahbot_rlx_gguf::GgmlType::Q5_0,
            21,
            640,
            256,
            1e-2,
        ),
        (
            QuantScheme::GgufQ8_0,
            mahbot_rlx_gguf::GgmlType::Q8_0,
            21,
            640,
            256,
            1e-2,
        ),
        (
            QuantScheme::GgufQ8_0,
            mahbot_rlx_gguf::GgmlType::Q8_0,
            13,
            32,
            64,
            1e-2,
        ),
        (
            QuantScheme::GgufQ8_0,
            mahbot_rlx_gguf::GgmlType::Q8_0,
            1,
            384,
            256,
            1e-2,
        ),
        (
            QuantScheme::GgufQ1_0,
            mahbot_rlx_gguf::GgmlType::Q1_0,
            5,
            512,
            256,
            1e-2,
        ),
        (
            QuantScheme::GgufQ1_0,
            mahbot_rlx_gguf::GgmlType::Q1_0,
            33,
            512,
            512,
            1e-2,
        ),
        (
            QuantScheme::GgufQ1_0,
            mahbot_rlx_gguf::GgmlType::Q1_0,
            8,
            5120,
            5120,
            2e-2,
        ),
        (
            QuantScheme::GgufQ1_0,
            mahbot_rlx_gguf::GgmlType::Q1_0,
            33,
            5120,
            5120,
            2e-2,
        ),
    ];
    for &(scheme, ggml, m, k, n, tol) in cases {
        run_case(&Cell {
            scheme,
            ggml,
            batch: &[],
            m,
            k,
            n,
            tol,
            label: format!("prefill {scheme:?} m={m} k={k} n={n}"),
        });
    }
}

fn pack_fv5_block(codes: &[i8], s_lo: f32, s_hi: f32) -> Vec<u8> {
    let mut b = vec![0u8; 104];
    b[0..4].copy_from_slice(&s_lo.to_le_bytes());
    b[4..8].copy_from_slice(&s_hi.to_le_bytes());
    for (j, &c) in codes.iter().enumerate() {
        let (byte, bit) = (j / 8, 1u8 << (j % 8));
        let (p, ng, hi) = match c {
            1 => (true, false, false),
            2 => (true, false, true),
            -1 => (false, true, false),
            -2 => (false, true, true),
            _ => (false, false, false),
        };
        if p {
            b[8 + byte] |= bit;
        }
        if ng {
            b[40 + byte] |= bit;
        }
        if hi {
            b[72 + byte] |= bit;
        }
    }
    b
}

#[test]
fn wgpu_fv5_dequant_matmul_prefill_matches_cpu() {
    if common::no_gpu_device() {
        return;
    }
    let (m, k, n) = (4usize, 256usize, 8usize); // k a multiple of 256 → 1 block/row
    let mut packed = Vec::new();
    for row in 0..n {
        let codes: [i8; 256] = std::array::from_fn(|j| match (j + row) % 5 {
            0 => 0,
            1 => 1,
            2 => 2,
            3 => -1,
            _ => -2,
        });
        packed.extend_from_slice(&pack_fv5_block(&codes, 0.05, 0.2));
    }
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.017).sin()).collect();
    let mut g = Graph::new("wgpu_fv5_dq_prefill");
    let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
    let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufFV5,
        },
        vec![x_in, w],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    let run = |device: Device| -> Vec<f32> {
        let mut c = Session::new(device).compile(g.clone());
        c.set_param_typed("w", &packed, DType::U8);
        c.run(&[("x", x.as_slice())]).remove(0)
    };
    let gpu = run(Device::Gpu);
    let cpu = run(Device::Cpu);
    let gpu_fin = Finiteness::count(&gpu);
    let cpu_fin = Finiteness::count(&cpu);
    assert!(
        gpu_fin.is_clean() && cpu_fin.is_clean(),
        "wgpu FV5 m={m} k={k} n={n}: non-finite output — gpu={gpu_fin:?} cpu={cpu_fin:?}"
    );
    let max_abs = cpu
        .iter()
        .zip(&gpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_abs <= 1e-4, "wgpu FV5 prefill max_abs {max_abs} > 1e-4");
}

#[derive(Default)]
struct MemAcc {
    packed_resident: usize,
    f32_image_total: usize,
    scratch_graph_max: usize,
}

struct MlpBlock {
    graph: Graph,
    params: Vec<(String, Param)>,
    mem: MemAcc,
    x: Vec<f32>,
    out_elems: usize,
}

fn print_memory(_mem: &MemAcc) {
    let _mib = |b: usize| b as f64 / (1024.0 * 1024.0);
    let _pooled = mahbot_rlx_wgpu::gguf_gpu::pooled_out_buf_bytes();
}

type WeightCache = Vec<(String, Vec<u8>)>;

#[derive(Clone, Copy, PartialEq)]
enum Weights {
    Packed,
    F32,
}

#[allow(clippy::too_many_arguments)]
fn add_weight(
    g: &mut Graph,
    params: &mut Vec<(String, Param)>,
    name: &str,
    ggml: mahbot_rlx_gguf::GgmlType,
    n: usize,
    k: usize,
    seed: f32,
    mem: &mut MemAcc,
    cache: &mut WeightCache,
    weights: Weights,
) -> mahbot_rlx_ir::NodeId {
    let packed = match cache.iter().find(|(cached, _)| cached == name) {
        Some((_, bytes)) => bytes.clone(),
        None => {
            let w_row: Vec<f32> = (0..k * n)
                .map(|idx| ((idx as f32 + seed) * 0.011).sin() * 0.3)
                .collect();
            let bytes = mahbot_rlx_gguf::quantize(&w_row, ggml).expect("quantize");
            cache.push((name.to_string(), bytes.clone()));
            bytes
        }
    };
    mem.f32_image_total += k * n * 4;
    if weights == Weights::F32 {
        let rows =
            mahbot_rlx_gguf::dequant_typed(ggml, &packed, n * k, name).expect("dequant weight");
        let mut t = vec![0f32; k * n];
        for r in 0..n {
            for c in 0..k {
                t[c * n + r] = rows[r * k + c];
            }
        }
        let node = g.param(name, Shape::new(&[k, n], DType::F32));
        params.push((name.to_string(), Param::F32(t)));
        return node;
    }
    mem.packed_resident += packed.len();
    let node = g.param(name, Shape::new(&[packed.len()], DType::U8));
    params.push((name.to_string(), Param::U8(packed)));
    node
}

fn project(
    g: &mut Graph,
    x: mahbot_rlx_ir::NodeId,
    w: mahbot_rlx_ir::NodeId,
    out: Shape,
    scheme: QuantScheme,
    weights: Weights,
) -> mahbot_rlx_ir::NodeId {
    match weights {
        Weights::Packed => g.add_node(Op::DequantMatMul { scheme }, vec![x, w], out),
        Weights::F32 => g.add_node(Op::MatMul, vec![x, w], out),
    }
}

fn build_mlp_block(
    batch: &[usize],
    m: usize,
    h: usize,
    i: usize,
    layers: usize,
    cache: &mut WeightCache,
    weights: Weights,
) -> MlpBlock {
    let mut g = Graph::new("wgpu_gguf_mlp_block");
    let f32_shape = |d: usize| {
        let mut s = batch.to_vec();
        s.extend_from_slice(&[m, d]);
        Shape::new(&s, DType::F32)
    };
    let x_in = g.input("x", f32_shape(h));
    let mut params: Vec<(String, Param)> = Vec::new();
    let mut mem = MemAcc::default();
    let mut cur = x_in;
    for l in 0..layers {
        let gamma = g.param(format!("gamma{l}"), Shape::new(&[h], DType::F32));
        let beta = g.param(format!("beta{l}"), Shape::new(&[h], DType::F32));
        params.push((format!("gamma{l}"), Param::F32(vec![1.0; h])));
        params.push((format!("beta{l}"), Param::F32(vec![0.0; h])));
        let hn = g.add_node(
            Op::RmsNorm {
                axis: -1,
                eps: 1e-6,
            },
            vec![cur, gamma, beta],
            f32_shape(h),
        );
        let wg = add_weight(
            &mut g,
            &mut params,
            &format!("wg{l}"),
            mahbot_rlx_gguf::GgmlType::Q5K,
            i,
            h,
            l as f32 * 7.0,
            &mut mem,
            cache,
            weights,
        );
        let gate = project(&mut g, hn, wg, f32_shape(i), QuantScheme::GgufQ5K, weights);
        let wu = add_weight(
            &mut g,
            &mut params,
            &format!("wu{l}"),
            mahbot_rlx_gguf::GgmlType::Q6K,
            i,
            h,
            l as f32 * 7.0 + 1.0,
            &mut mem,
            cache,
            weights,
        );
        let up = project(&mut g, hn, wu, f32_shape(i), QuantScheme::GgufQ6K, weights);
        let act = g.add_node(Op::Activation(Activation::Silu), vec![gate], f32_shape(i));
        let a = g.add_node(Op::Binary(BinaryOp::Mul), vec![act, up], f32_shape(i));
        let wd = add_weight(
            &mut g,
            &mut params,
            &format!("wd{l}"),
            mahbot_rlx_gguf::GgmlType::Q8_0,
            h,
            i,
            l as f32 * 7.0 + 2.0,
            &mut mem,
            cache,
            weights,
        );
        let d = project(&mut g, a, wd, f32_shape(h), QuantScheme::GgufQ8_0, weights);
        let wo = add_weight(
            &mut g,
            &mut params,
            &format!("wo{l}"),
            mahbot_rlx_gguf::GgmlType::Q4K,
            h,
            h,
            l as f32 * 7.0 + 3.0,
            &mut mem,
            cache,
            weights,
        );
        let o = project(&mut g, hn, wo, f32_shape(h), QuantScheme::GgufQ4K, weights);
        let s = g.add_node(Op::Binary(BinaryOp::Add), vec![d, o], f32_shape(h));
        cur = g.add_node(Op::Binary(BinaryOp::Add), vec![cur, s], f32_shape(h));
    }
    g.set_outputs(vec![cur]);
    let x: Vec<f32> = (0..m * h).map(|j| ((j as f32) * 0.017).sin()).collect();
    mem.scratch_graph_max = mahbot_rlx_wgpu::gguf_gpu::dequant_gguf_scratch_bytes(&g);
    MlpBlock {
        graph: g,
        params,
        mem,
        x,
        out_elems: batch.iter().product::<usize>() * m * h,
    }
}

#[test]
fn wgpu_gguf_dequant_prefill_route_grid_and_model_matches_cpu() {
    if common::no_gpu_device() {
        return;
    }
    let schemes: &[(QuantScheme, mahbot_rlx_gguf::GgmlType, &str)] = &[
        (QuantScheme::GgufQ4K, mahbot_rlx_gguf::GgmlType::Q4K, "Q4_K"),
        (QuantScheme::GgufQ5K, mahbot_rlx_gguf::GgmlType::Q5K, "Q5_K"),
        (QuantScheme::GgufQ6K, mahbot_rlx_gguf::GgmlType::Q6K, "Q6_K"),
        (
            QuantScheme::GgufQ8_0,
            mahbot_rlx_gguf::GgmlType::Q8_0,
            "Q8_0",
        ),
    ];
    let shapes: &[(&'static [usize], usize, usize, usize, f32)] = &[
        (&[], 2, 256, 8, 1e-2), // tiny, on the grouped side of the m==1 change point
        (&[], 4, 384, 8, 1e-2),
        (&[], 128, 256, 640, 1e-2),   // grouped side, wide n
        (&[], 64, 2048, 512, 1e-2),   // key width 2048
        (&[], 192, 1024, 2048, 1e-2), // hundreds of rows + low-thousands width
        (&[], 31, 256, 12288, 1e-2),
        (&[], 47, 2048, 12288, 1e-2), // remainder 15: one row recomputed
        (&[], 48, 2048, 12288, 1e-2), // remainder 16: no overlap
        (&[], 65, 2048, 12288, 1e-2), // remainder 1: fifteen rows recomputed
        (&[], 1, 256, 640, 1e-2),     // 2-D decode
        (&[1], 1, 2048, 640, 1e-2),   // 3-D single-token decode: [1,1,k] -> [1,1,n]
    ];
    for &(scheme, ggml, sname) in schemes {
        for &(batch, m, k, n, tol) in shapes {
            run_case(&Cell {
                scheme,
                ggml,
                batch,
                m,
                k,
                n,
                tol,
                label: format!("grid {sname} m={m} k={k} n={n} batch={batch:?}"),
            });
        }
    }
    const H: usize = 1024;
    const I: usize = 4096;
    const LAYERS: usize = 4;
    let mut weight_cache = WeightCache::new();
    let mut mem_printed = false;
    for &(batch, m) in &[
        (&[1usize][..], 1usize),
        (&[][..], 96usize),
        (&[][..], 192usize),
    ] {
        let block = build_mlp_block(batch, m, H, I, LAYERS, &mut weight_cache, Weights::Packed);
        let reference = common::needs_f32_row_reference(m).then(|| {
            let twin = build_mlp_block(batch, m, H, I, LAYERS, &mut weight_cache, Weights::F32);
            let mut cc = Session::new(Device::Cpu).compile(twin.graph);
            set_params(&mut cc, &twin.params);
            cc.run(&[("x", &twin.x)]).remove(0)
        });
        let label = format!("model mlp-block {LAYERS}L batch={batch:?} m={m} H={H} I={I}");
        let scratch_reserved = block.mem.scratch_graph_max > 0;
        let route_of = |scheme: QuantScheme, k: usize, n: usize| -> String {
            if mahbot_rlx_wgpu::gguf_gpu::coop_gemm_admits(
                m,
                k,
                n,
                mahbot_rlx_wgpu::gguf_host::gguf_scheme_id(scheme),
                &mahbot_rlx_wgpu::wgpu_device()
                    .expect("a wgpu device")
                    .device,
            ) {
                return coop_route(scheme);
            }
            wgpu_route(scheme, m, k, scratch_reserved)
        };
        let mut routes = [
            route_of(QuantScheme::GgufQ5K, H, I),
            route_of(QuantScheme::GgufQ6K, H, I),
            route_of(QuantScheme::GgufQ8_0, I, H),
            route_of(QuantScheme::GgufQ4K, H, H),
        ]
        .to_vec();
        routes.sort();
        routes.dedup();
        let measured = measure(
            &label,
            &block.graph,
            &block.params,
            &block.x,
            block.out_elems,
            reference.as_deref(),
        );
        let coop_tile = routes.iter().any(|r| r.starts_with(ROUTE_COOP));
        let tol = if coop_tile {
            coop_bar_at(measured.cpu_max)
        } else {
            5e-2f32
        };
        let rel_bar = if coop_tile { COOP_REL_BAR } else { 1e-4 };
        assert_measured(&label, &measured, tol);
        let rel = measured.max_abs / measured.cpu_max.max(1e-30);
        assert!(
            rel <= rel_bar,
            "{label}: max_abs is {rel:.3e} of the reference magnitude, over {rel_bar:.1e}"
        );
        if !mem_printed {
            print_memory(&block.mem);
            mem_printed = true;
        }
    }
}
