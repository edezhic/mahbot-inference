// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(dead_code)]

use std::sync::{Mutex, MutexGuard};

use mahbot_rlx_runtime::Device;
use mahbot_rlx_wgpu::backend::ATTENTION_DECOMPOSE_MIN_Q;
use mahbot_rlx_wgpu::kernels::AttentionRoutes;

pub fn ramp(m: usize, k: usize, step: f32) -> Vec<f32> {
    (0..m * k).map(|i| ((i as f32) * step).sin()).collect()
}

pub fn data(n: usize, step: f32, cos: bool) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = i as f32 * step;
            if cos { x.cos() } else { x.sin() }
        })
        .collect()
}

pub fn no_device() -> bool {
    mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available())
}

pub fn no_gpu_device() -> bool {
    mahbot_rlx_ir::env::skip_unless_device(
        "wgpu",
        true,
        mahbot_rlx_runtime::is_available(Device::Gpu),
    )
}

pub const ATTENTION_BAR: f32 = 1e-6;

pub const COOP_BAR: f32 = 5e-2;
pub const COOP_REL_BAR: f32 = 5e-3;
pub const PACKED_BAR: f32 = 1e-2;

pub fn magnitude(v: &[f32]) -> f32 {
    v.iter().fold(0.0f32, |a, x| a.max(x.abs()))
}

pub fn coop_bar_at(reference_scale: f32) -> f32 {
    COOP_BAR.max(reference_scale * COOP_REL_BAR)
}

pub fn packed_bar_at(took_coop: bool, reference_scale: f32) -> f32 {
    if took_coop {
        coop_bar_at(reference_scale)
    } else {
        PACKED_BAR
    }
}

pub fn band_device() -> &'static mahbot_rlx_wgpu::device::WgpuDevice {
    mahbot_rlx_wgpu::wgpu_device().expect("a wgpu adapter passed this file's device prologue")
}

pub fn band_stages_f16() -> bool {
    !mahbot_rlx_ir::env::flag("RLX_WGPU_ATTENTION_BAND_F32")
        && mahbot_rlx_wgpu::shader_f16_supported()
}

pub fn band_rows(head_dim: u32) -> usize {
    let dev = band_device();
    mahbot_rlx_wgpu::kernels::attention_band_rows_for(
        head_dim,
        mahbot_rlx_wgpu::kernels::attention_band_threads(&dev.device),
    ) as usize
}

pub fn band_key_block(head_dim: u32) -> usize {
    let dev = band_device();
    mahbot_rlx_wgpu::kernels::attention_band_key_block_within(
        head_dim,
        if band_stages_f16() { 2 } else { 4 },
        dev.device.limits().max_compute_workgroup_storage_size,
        mahbot_rlx_wgpu::kernels::attention_band_threads(&dev.device),
    ) as usize
}

pub fn packed_gguf_bytes(ty: mahbot_rlx_gguf::GgmlType, k: usize, n: usize) -> Vec<u8> {
    let w: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.011).sin() * 0.5)
        .collect();
    mahbot_rlx_gguf::quantize(&w, ty).expect("quantize")
}

pub fn packed_gguf_weight(quant: mahbot_rlx_ir::quant::QuantScheme, k: usize, n: usize) -> Vec<u8> {
    use mahbot_rlx_ir::quant::QuantScheme;
    let (block_elems, block_bytes) = (
        quant.gguf_block_size() as usize,
        quant.gguf_block_bytes() as usize,
    );
    let f16_high: &[usize] = match quant {
        QuantScheme::GgufQ4K => &[1, 3],
        QuantScheme::GgufQ6K => &[209],
        QuantScheme::GgufQ8_0 => &[1],
        other => panic!("{other:?} has no row-grouped arm"),
    };
    let mut s = 7u32;
    (0..(k / block_elems) * block_bytes * n)
        .map(|i| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let b = (s >> 24) as u8;
            if f16_high.contains(&(i % block_bytes)) {
                0x08 | (b & 0x03)
            } else {
                b & 0x3F
            }
        })
        .collect()
}

pub fn f32_row_reference(
    ty: mahbot_rlx_gguf::GgmlType,
    packed: &[u8],
    x: &[f32],
    k: usize,
    n: usize,
) -> Vec<f32> {
    let rows =
        mahbot_rlx_gguf::dequant_typed(ty, packed, k * n, "f32 row reference").expect("dequant");
    (0..n)
        .map(|j| {
            rows[j * k..(j + 1) * k]
                .iter()
                .zip(x)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>() as f32
        })
        .collect()
}

pub fn needs_f32_row_reference(m: usize) -> bool {
    m == 1
}

pub fn f32_row_reference_relu(
    ty: mahbot_rlx_gguf::GgmlType,
    packed: &[u8],
    x: &[f32],
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut want = f32_row_reference(ty, packed, x, k, n);
    for v in &mut want {
        *v = v.max(0.0);
    }
    want
}

pub fn max_abs_diff(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "parity needs equal lengths");
    let (mut nan, mut pos_inf, mut neg_inf) = (0usize, 0usize, 0usize);
    for &v in got.iter().chain(want) {
        if v.is_nan() {
            nan += 1;
        } else if v == f32::INFINITY {
            pos_inf += 1;
        } else if v == f32::NEG_INFINITY {
            neg_inf += 1;
        }
    }
    assert_eq!(
        (nan, pos_inf, neg_inf),
        (0, 0, 0),
        "non-finite in the parity pair: NaN={nan} +inf={pos_inf} -inf={neg_inf}"
    );
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

pub fn assert_bit_identical(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(
        a.len(),
        b.len(),
        "{what}: {}-element output read as {}-element",
        a.len(),
        b.len()
    );
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.to_bits() == y.to_bits(),
            "{what}: element {i} reads {x} against {y}"
        );
    }
}

pub fn fill(n: usize, mul: usize, add: usize, modu: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * mul + add) % modu) as f32 * scale + bias)
        .collect()
}

pub fn unit_conv_graph(
    name: &str,
    c_in: usize,
    c_out: usize,
    l: usize,
    k: usize,
    p: usize,
    dilation: usize,
) -> mahbot_rlx_ir::Graph {
    let mut g = mahbot_rlx_ir::Graph::new(name);
    let x = g.input(
        "x",
        mahbot_rlx_ir::Shape::new(&[1, c_in, 1, l], mahbot_rlx_ir::DType::F32),
    );
    let w = g.param(
        "w",
        mahbot_rlx_ir::Shape::new(&[c_out, c_in, 1, k], mahbot_rlx_ir::DType::F32),
    );
    let y = g.conv2d(x, w, [1, k], [1, 1], [0, p], [1, dilation], 1);
    g.set_outputs(vec![y]);
    g
}

pub fn unit_conv_cpu_reference(g: mahbot_rlx_ir::Graph, xs: &[f32], ws: &[f32]) -> Vec<f32> {
    let mut cpu = mahbot_rlx_runtime::Session::new(mahbot_rlx_runtime::Device::Cpu).compile(g);
    cpu.set_param("w", ws);
    cpu.run(&[("x", xs)]).remove(0)
}

pub fn assert_close_under(label: &str, arm: &str, got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(
        got.len(),
        want.len(),
        "{label}: {arm} length {} vs {}",
        got.len(),
        want.len()
    );
    let max = max_abs_diff(got, want);
    assert!(max < 1e-5, "{label}: {arm} max|Δ| {max:e} > 1e-5");
    max
}

pub const Q8_0_BISECT: &str = "RLX_WGPU_Q8_0_GEMM_DISABLE";

pub fn refuse_under_q8_0_bisect() {
    assert!(
        !mahbot_rlx_ir::env::flag(Q8_0_BISECT),
        "RLX_WGPU_Q8_0_GEMM_DISABLE moves the 8-bit scheme's multiplies off the grouped route; \
         unset it to run this pin"
    );
}

pub const COOP_BISECT: &str = "RLX_WGPU_GEMM_COOP_DISABLE";

pub fn refuse_under_coop_bisect() {
    assert!(
        !mahbot_rlx_ir::env::flag(COOP_BISECT),
        "RLX_WGPU_GEMM_COOP_DISABLE puts every multi-row multiply back on the row-grouped \
         tile; unset it to run this pin"
    );
}

pub fn legalised_step_names(g: &mahbot_rlx_ir::Graph) -> Vec<&'static str> {
    legalised_executable(g).test_step_names()
}

pub fn legalised_executable(g: &mahbot_rlx_ir::Graph) -> mahbot_rlx_wgpu::backend::WgpuExecutable {
    use mahbot_rlx_fusion::Pass as _;
    let legalised = mahbot_rlx_compile::LegalizeBroadcast.run(g.clone());
    mahbot_rlx_wgpu::backend::WgpuExecutable::compile(legalised)
}

pub const RUN_REPORT_SWITCH: &str = "RLX_WGPU_DBG_COUNTERS";

pub fn refuse_under_run_report() {
    assert!(
        !mahbot_rlx_ir::env::flag(RUN_REPORT_SWITCH),
        "RLX_WGPU_DBG_COUNTERS changes the submission/wait shape of a forward pass; \
         unset it to run this pin"
    );
}

fn inherited(entry: &mahbot_rlx_ir::env_registry::EnvVarEntry) -> bool {
    matches!(entry.layer, mahbot_rlx_ir::env_registry::EnvLayer::Device)
        || entry.name == "RLX_REQUIRE_DEVICE"
}

pub fn cleared_switches() -> Vec<&'static str> {
    mahbot_rlx_ir::env_registry::REGISTRY
        .iter()
        .filter(|entry| !inherited(entry))
        .flat_map(|entry| std::iter::once(entry.name).chain(entry.aliases.iter().copied()))
        .collect()
}

const REPORTING: &[&str] = &[
    "RLX_WGPU_ACTIVE_TRACE",
    "RLX_WGPU_ARENA_REPORT",
    "RLX_WGPU_COOP_PROBE_VERBOSE",
    "RLX_WGPU_DEBUG_OP_HIST",
    "RLX_WGPU_DBG_HOST_OP",
    "RLX_WGPU_DBG_TRANSPOSE",
    "RLX_WGPU_FEED_TRACE",
    "RLX_WGPU_HAZARD_REPORT",
    "RLX_WGPU_PRINT_LIMITS",
    "RLX_WGPU_QUIET_SHARD",
    "RLX_WGPU_ROW_TABS",
    "RLX_WGPU_SCHEDULE",
    "RLX_WGPU_SHARD_LOG",
    "RLX_WGPU_SNAPSHOT_WATCH",
    "RLX_WGPU_STRIPE_VERBOSE",
    "RLX_WGPU_TEE_VETO_LOG",
];

const CROSS_CUTTING: &[&str] = &[
    "RLX_ARENA_NO_REUSE",
    "RLX_BENCH_DISPATCH_ONLY",
    "RLX_DEBUG_NANS",
    "RLX_DISPATCH_REPORT",
    "RLX_PIN_OUTPUT_ANCESTORS",
];

const DUMP_PREFIX: &str = "RLX_WGPU_DUMP_"; // env-lint: ignore

pub fn guarded_switches(own: &[&str]) -> Vec<&'static str> {
    let derived = mahbot_rlx_ir::env_registry::REGISTRY
        .iter()
        .filter(|entry| entry.group == "wgpu")
        .flat_map(|entry| std::iter::once(entry.name).chain(entry.aliases.iter().copied()))
        .filter(|name| {
            !own.contains(name) && !REPORTING.contains(name) && !name.starts_with(DUMP_PREFIX)
        });
    derived.chain(CROSS_CUTTING.iter().copied()).collect()
}

pub fn pin_tuning_cache_off(tag: &str) {
    let operator = mahbot_rlx_wgpu::tuning::tuning_cache_path();
    mahbot_rlx_ir::env::set(
        TUNING_CACHE_SWITCH,
        absent_tuning_cache(tag).to_string_lossy(),
    );
    mahbot_rlx_wgpu::tuning::ensure_tuning_cache_loaded();
    assert_eq!(
        mahbot_rlx_wgpu::tuning::tuning_overrides_applied(),
        0,
        "pin_tuning_cache_off({tag:?}): this process already applied dispatch tuning \
         overrides from {}, so the pin cannot protect its readings — move that file \
         aside and re-run",
        operator.map_or_else(|| "<no path>".to_string(), |p| p.display().to_string())
    );
}

pub fn expected_attention_routes(
    rows: usize,
    lk: usize,
    head_dim: usize,
    v_head_dim: usize,
    layers: usize,
    reps: usize,
) -> AttentionRoutes {
    let per_run = if mahbot_rlx_wgpu::kernels::attention_decode_eligible(
        rows as u32,
        lk as u32,
        head_dim as u32,
        v_head_dim as u32,
    ) {
        AttentionRoutes {
            decode: layers as u64,
            decomposed: 0,
            serial: 0,
            band: 0,
        }
    } else if rows >= ATTENTION_DECOMPOSE_MIN_Q as usize {
        AttentionRoutes {
            decode: 0,
            decomposed: layers as u64,
            serial: 0,
            band: 0,
        }
    } else {
        AttentionRoutes {
            decode: 0,
            decomposed: 0,
            serial: layers as u64,
            band: 0,
        }
    };
    AttentionRoutes {
        decode: per_run.decode * reps as u64,
        decomposed: per_run.decomposed * reps as u64,
        serial: per_run.serial * reps as u64,
        band: 0,
    }
}

pub fn neutralise_device_route_env() {
    for key in [
        "RLX_WGPU_FORCE_HOST",
        "RLX_WGPU_DISCRETE_HOST",
        "RLX_WGPU_ALL_PARAMS_WEIGHT",
        "RLX_WGPU_ALLOW_SHARD",
    ] {
        mahbot_rlx_ir::env::set(key, "0");
    }
    mahbot_rlx_ir::env::set("RLX_WGPU_SHARD_GPU", "1");
    mahbot_rlx_ir::env::set("RLX_WGPU_SHARD_CAP_MIB", "1048576");
}

#[derive(Clone, Copy)]
pub struct ConvTranspose2dGeometry {
    pub n: usize,
    pub c_in: usize,
    pub c_out: usize,
    pub h: usize,
    pub w: usize,
    pub k: [usize; 2],
    pub s: [usize; 2],
    pub p: [usize; 2],
    pub d: [usize; 2],
    pub op: [usize; 2],
    pub groups: usize,
}

impl ConvTranspose2dGeometry {
    pub fn out(&self) -> (usize, usize) {
        let axis = |size: usize, k: usize, s: usize, p: usize, d: usize, op: usize| {
            mahbot_rlx_ir::shape::conv_transpose2d_spatial_output(size, k, s, p, d, op)
        };
        (
            axis(
                self.h, self.k[0], self.s[0], self.p[0], self.d[0], self.op[0],
            ),
            axis(
                self.w, self.k[1], self.s[1], self.p[1], self.d[1], self.op[1],
            ),
        )
    }
    pub fn c_out_total(&self) -> usize {
        self.c_out * self.groups
    }
}

pub const fn decoder_form(
    label: &'static str,
    c_in: usize,
    c_out: usize,
    w_in: usize,
    k: usize,
    s: usize,
) -> (&'static str, ConvTranspose2dGeometry) {
    (
        label,
        ConvTranspose2dGeometry {
            n: 1,
            c_in,
            c_out,
            h: 1,
            w: w_in,
            k: [1, k],
            s: [1, s],
            p: [0, (k - s).div_ceil(2)],
            d: [1, 1],
            op: [0, (k - s) % 2],
            groups: 1,
        },
    )
}

pub const DECODER_FORMS: &[(&str, ConvTranspose2dGeometry)] = &[
    decoder_form("up.blk.0", 1024, 1024, 25, 2, 2),
    decoder_form("up.blk.1", 1024, 1024, 50, 2, 2),
    decoder_form("blk.0", 1536, 768, 100, 16, 8),
    decoder_form("blk.1", 768, 384, 800, 10, 5),
    decoder_form("blk.2", 384, 192, 4000, 8, 4),
    decoder_form("blk.3", 192, 96, 16000, 6, 3),
];

pub fn conv_transpose2d_pair_error_bound(
    geo: &ConvTranspose2dGeometry,
    x: &[f32],
    w: &[f32],
) -> (f64, usize, f64) {
    const U: f64 = 1.0 / (1u64 << 24) as f64;
    assert!(
        geo.groups >= 1 && geo.c_in.is_multiple_of(geo.groups),
        "conv_transpose2d_pair_error_bound: c_in={} groups={} is a degenerate grouping, which \
         the device route refuses and this walk does not cover",
        geo.c_in,
        geo.groups
    );
    let (h_out, w_out) = geo.out();
    let c_out_total = geo.c_out_total();
    let c_in_per_g = geo.c_in / geo.groups;
    let mut abs_sum = vec![0f64; geo.n * c_out_total * h_out * w_out];
    let mut terms = vec![0usize; abs_sum.len()];
    for ni in 0..geo.n {
        for ic in 0..geo.c_in {
            let g = ic / c_in_per_g;
            for iy in 0..geo.h {
                for ix in 0..geo.w {
                    let v = x[((ni * geo.c_in + ic) * geo.h + iy) * geo.w + ix] as f64;
                    for ky in 0..geo.k[0] {
                        let oy = iy * geo.s[0] + ky * geo.d[0];
                        if oy < geo.p[0] || oy - geo.p[0] >= h_out {
                            continue;
                        }
                        let oy = oy - geo.p[0];
                        for kx in 0..geo.k[1] {
                            let ox = ix * geo.s[1] + kx * geo.d[1];
                            if ox < geo.p[1] || ox - geo.p[1] >= w_out {
                                continue;
                            }
                            let ox = ox - geo.p[1];
                            for oc_off in 0..geo.c_out {
                                let oc = g * geo.c_out + oc_off;
                                let wt = w
                                    [((ic * geo.c_out + oc_off) * geo.k[0] + ky) * geo.k[1] + kx]
                                    as f64;
                                let at = ((ni * c_out_total + oc) * h_out + oy) * w_out + ox;
                                abs_sum[at] += (v * wt).abs();
                                terms[at] += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    let mut worst = (0f64, 0usize, 0f64);
    for i in 0..abs_sum.len() {
        let nu = terms[i] as f64 * U;
        let bound = 2.0 * nu / (1.0 - nu) * abs_sum[i];
        if bound > worst.0 {
            worst = (bound, terms[i], abs_sum[i]);
        }
    }
    worst
}

pub fn implicit_route_live() -> bool {
    mahbot_rlx_wgpu::coop_probe::conv1d_implicit_path_ok()
}

static ROUTE_TEST_MUTEX: Mutex<()> = Mutex::new(());

pub fn route_lock() -> MutexGuard<'static, ()> {
    ROUTE_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner())
}

pub const CHILD_BUDGET: std::time::Duration = std::time::Duration::from_secs(120);

const TUNING_CACHE_SWITCH: &str = "RLX_GPU_TUNING_CACHE";

fn absent_tuning_cache(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("rlx-wgpu-{tag}-no-tuning-cache.tsv"))
}

pub fn rerun_self(
    filter: &str,
    fixture_var: &str,
    fixture: &str,
    cleared: &[&str],
    env: &[(&str, &str)],
) -> (bool, String) {
    let path = std::env::temp_dir().join(format!(
        "rlx-wgpu-child-{}-{fixture}.stderr",
        std::process::id()
    ));
    let file = std::fs::File::create(&path).expect("child stderr file");
    let mut cmd = std::process::Command::new(std::env::current_exe().expect("current exe"));
    cmd.args(["--exact", filter, "--nocapture"])
        .env(fixture_var, fixture)
        .stdout(std::process::Stdio::null())
        .stderr(file);
    for key in cleared {
        cmd.env_remove(key);
    }
    cmd.env(
        TUNING_CACHE_SWITCH,
        absent_tuning_cache(&format!("child-{}", std::process::id())),
    );
    for (key, value) in env {
        cmd.env(key, value);
    }
    let mut child = cmd.spawn().expect("re-run this test in a child process");
    let deadline = std::time::Instant::now() + CHILD_BUDGET;
    let ok = loop {
        match child.try_wait().expect("wait on the child") {
            Some(status) => break status.success(),
            None if std::time::Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                let stderr = std::fs::read_to_string(&path).unwrap_or_default();
                panic!(
                    "the `{fixture}` child did not finish within {}s — a run that cannot \
                     advance must report, not spin; its stderr so far:\n{stderr}",
                    CHILD_BUDGET.as_secs()
                );
            }
            None => std::thread::sleep(std::time::Duration::from_millis(20)),
        }
    };
    let stderr = std::fs::read_to_string(&path).unwrap_or_default();
    let _ = std::fs::remove_file(&path);
    assert!(
        stderr.contains(&format!("{fixture_var} {fixture}")),
        "the `{fixture}` child never reached its fixture — it ran no test of `{filter}`:\n{stderr}"
    );
    (ok, stderr)
}
