// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Runtime self-check for the cooperative-matrix GEMM kernels.
//!
//! # Why a runtime check rather than a test
//!
//! `coopLoad`/`coopLoadT` differ only by naga's
//! `row_major = function_name.ends_with("T")` in the shared WGSL frontend, but
//! that one bool reaches the backends as different things — Metal's
//! `simdgroup_load(..., transpose_matrix)` versus SPIR-V's
//! `RowMajorKHR`/`ColumnMajorKHR` on `OpCooperativeMatrixLoadKHR`. Get it wrong
//! and the kernel computes `b·a`, or `bᵀa`, instead of `a·b`. Those have the
//! same shape and roughly the same magnitude as the right answer, so they do not
//! crash and they survive a magnitude-relative tolerance; they are simply wrong
//! numbers. Three kernels here shipped that way for a long time.
//!
//! A compile-time choice cannot settle it, because the right choice depends on
//! the adapter's backend and on the driver's cooperative-matrix implementation —
//! neither of which is known when the WGSL is written, and neither of which any
//! single development machine can cover. Mesa lavapipe and MoltenVK expose no
//! cooperative-matrix extension at all, so an Apple or software-Vulkan box
//! cannot even reach the Vulkan variants.
//!
//! So: ask the device. Once per process per kernel — and per setting of the
//! switches that force a verdict, so a flipped lever re-answers — run a tiny GEMM
//! whose answer distinguishes every transposition, and believe the result. A kernel
//! that fails is reported ineligible, and the caller falls back to the route the
//! refusal names (`CoopKernel::fallback`), which is slower and correct.
//!
//! # The probe
//!
//! `A` is a column vector (only `k = 0` populated), `B` is a row vector (only
//! `k = 0` populated), so the true `a·b` is a DENSE rank-1 outer product:
//! `C[i][j] = (i+1)·(j+1)·s`, with every element non-zero. Each wrong answer is
//! structurally distinct, not merely numerically off:
//!
//! | computed | what the output looks like                      |
//! |----------|-------------------------------------------------|
//! | `a·b`    | dense, every element non-zero — correct         |
//! | `b·a`    | one non-zero per fragment, ~98% exact zeros     |
//! | `bᵀa`    | one non-zero column per fragment                |
//!
//! Two dense operands cannot do this job, and neither can an identity: `A·I` and
//! `I·B` both pass under a swapped operand pair because the identity commutes.
//! That is precisely how the original bug survived its own test suite.
//!
//! # What this covers
//!
//! Every shader under `src/kernels/` that enables the extension is classified in
//! the coverage gate (`mod tests`), and the gate holds that table to the
//! directory: a new cooperative shader fails until someone says which verdict
//! covers it, a kernel whose load/store spelling moves breaks the exemption that
//! named it, and every verdict in [`CoopKernel`] needs exactly one shader of its
//! own. That table — not this comment — is the authority for which verdict covers
//! which shader. Reachability is judged by the shapes the product's models
//! produce, so a kernel that only fits a geometry they never emit is recorded as
//! unreachable, with the geometry, rather than probed.
//!
//! `conv1d_implicit` is the one reachable kernel whose second operand is a
//! workgroup-memory tile it assembles itself. Its spelling per operand role is
//! `matmul_coop_f32`'s exactly — an exemption read off the spelling would certify
//! it — but the pointer it loads B through is threadgroup memory, a different
//! address space through the same intrinsic, so its answer is its own and its
//! probe builds the operands through the conv's taps and its own B tile.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::kernels::Kernel;

/// Which cooperative-matrix kernel to check. One entry per shader the product can
/// reach, so each is verified on its own terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoopKernel {
    /// `matmul_coop_f32` — Metal `simdgroup_float8x8`, 32×32 tile.
    F32Metal,
    /// `matmul_coop_f32_portable` — the portable 8×8 tile, reached on a
    /// discrete Vulkan adapter.
    F32Portable,
    /// `matmul_coop16` — all-f16 operands and accumulator, 32×32 tile.
    Coop16,
    /// The `matmul_coop_f16_vulkan*` family, 16×16 tile. `widen` selects the
    /// `coopLoad`-on-B shader, `!widen` the `coopLoadT`-on-B shader.
    F16Vk { widen: bool, f32acc: bool },
    /// `matmul_coop_f16_f32acc` — f16 operands, f32 accumulator, 64×64 tile over
    /// two 32-wide subgroups, 32 8×8 f32 accumulators each, with A staged through
    /// a ping-pong workgroup buffer (B is read straight from the f16 weight
    /// buffer). The Metal convention, and the only one of these whose tile spans
    /// more than one subgroup.
    F16F32Acc,
    /// `matmul_coop_f16_vulkan_f32acc_32` — 32×32 block per subgroup.
    F16Vk32,
    /// `conv1d_implicit` — the direct entry's 32×32 f32 tile with B gathered
    /// through the conv's taps into workgroup memory, three row tiles per
    /// workgroup. The only reachable kernel here whose second operand comes out of
    /// threadgroup memory rather than storage.
    Conv1dImplicit,
}

impl CoopKernel {
    /// This verdict's shader, by its file stem — what a refusal names and what
    /// `RLX_WGPU_COOP_PROBE_FAIL` accepts.
    pub(crate) fn name(self) -> &'static str {
        match self {
            CoopKernel::F32Metal => "matmul_coop_f32",
            CoopKernel::F32Portable => "matmul_coop_f32_portable",
            CoopKernel::Coop16 => "matmul_coop16",
            CoopKernel::F16Vk {
                widen: false,
                f32acc: false,
            } => "matmul_coop_f16_vulkan",
            CoopKernel::F16Vk {
                widen: true,
                f32acc: false,
            } => "matmul_coop_f16_vulkan_widen",
            CoopKernel::F16Vk {
                widen: false,
                f32acc: true,
            } => "matmul_coop_f16_vulkan_f32acc",
            CoopKernel::F16Vk {
                widen: true,
                f32acc: true,
            } => "matmul_coop_f16_vulkan_widen_f32acc",
            CoopKernel::F16F32Acc => "matmul_coop_f16_f32acc",
            CoopKernel::F16Vk32 => "matmul_coop_f16_vulkan_f32acc_32",
            CoopKernel::Conv1dImplicit => "conv1d_implicit",
        }
    }

    /// Every name [`name`](Self::name) returns, for the diagnostic that reports a
    /// token `RLX_WGPU_COOP_PROBE_FAIL` does not know. The coverage gate holds it to
    /// the enum.
    const NAMES: &'static [&'static str] = &[
        "matmul_coop_f32",
        "matmul_coop_f32_portable",
        "matmul_coop16",
        "matmul_coop_f16_vulkan",
        "matmul_coop_f16_vulkan_widen",
        "matmul_coop_f16_vulkan_f32acc",
        "matmul_coop_f16_vulkan_widen_f32acc",
        "matmul_coop_f16_f32acc",
        "matmul_coop_f16_vulkan_f32acc_32",
        "conv1d_implicit",
    ];

    /// The route a refusal leaves the caller on, as the refusal names it.
    ///
    /// The conv's is the im2col panel, which the same predicate books for every conv
    /// the panel route admits — the product's own, all of which sit above the panel's
    /// floors. A class-shaped conv under those floors (`im2col_min_k`,
    /// `im2col_min_cout`) has no panel to book and keeps the direct/tiled route, so
    /// the name carries that second route rather than promising one the code would not
    /// take.
    fn fallback(self) -> &'static str {
        match self {
            CoopKernel::Conv1dImplicit => {
                "the im2col panel convolution, or the direct kernel below the panel's floors"
            }
            _ => "the portable tiled matmul",
        }
    }
}

/// Where the probe has to place `A` and `B` for this shader's bind group.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Operands {
    /// bind 0 = f32 arena (A, B and C), bind 1 = params.
    ArenaF32,
    /// bind 0 = f32 arena (A and C), bind 1 = params, bind 2 = f16 weights (B).
    ArenaF32PlusF16Weights,
    /// bind 0 = f16 arena (A and B), bind 1 = f32 arena (C), bind 2 = params.
    ArenaF16PlusF32Out,
}

struct Plan {
    m: u32,
    k: u32,
    n: u32,
    /// `dispatch_workgroups` x/y, matching the call site in `backend/run.rs`.
    grid: (u32, u32),
    operands: Operands,
    /// Relative tolerance. f16 operands carry real quantization error; the
    /// wrong answers this is screening for are off by ~100%, so a loose bound
    /// still separates them cleanly.
    rel_tol: f32,
}

/// The conv probe's geometry. `c_in = 8, kw = 2, dilation = 32` puts the only
/// non-zero input in channel 0's first tap — gathered row `k` reads
/// `in[k / kw][col + (k % kw) · dilation]`, so only `k = 0` is populated and the
/// true answer is the same dense rank-1 outer product the matmul probes look for.
/// What makes it this kernel's answer rather than a matmul's is how it gets there:
/// the gather writes B into the workgroup tile and the multiply reads it back
/// through a threadgroup pointer. `k_total = 16` is two k steps, so the tile is
/// overwritten and re-read; `c_out = 192` is two whole row groups, so a group
/// origin that is wrong leaves the second group's rows as the arena held them —
/// zeros the dense answer does not have.
const CONV_C_IN: u32 = 8;
const CONV_KW: u32 = 2;
const CONV_DILATION: u32 = 32;
const CONV_W: u32 = 64;
const CONV_OUT_LEN: u32 = 32;
const CONV_C_OUT: u32 = 192;
/// The dispatch's own row group, so the probe's grid cannot drift from it.
const CONV_ROW_ROWS: u32 = crate::backend::CONV_IMPLICIT_ROW_ROWS as u32;

fn plan(which: CoopKernel) -> Plan {
    match which {
        // 32×32 output tile, TILE_K = 8; grid is (n/32, m/32).
        CoopKernel::F32Metal => Plan {
            m: 32,
            k: 8,
            n: 32,
            grid: (1, 1),
            operands: Operands::ArenaF32,
            rel_tol: 1e-4,
        },
        // 8×8 tile; grid is (m/8, n/8) — note the axes are swapped relative to
        // the Metal kernel, exactly as `backend/run.rs` dispatches them.
        CoopKernel::F32Portable => Plan {
            m: 32,
            k: 8,
            n: 32,
            grid: (4, 4),
            operands: Operands::ArenaF32,
            rel_tol: 1e-4,
        },
        CoopKernel::Coop16 => Plan {
            m: 32,
            k: 8,
            n: 32,
            grid: (1, 1),
            operands: Operands::ArenaF32PlusF16Weights,
            rel_tol: 2e-2,
        },
        // 32×32 block; grid is (m/32, n/32). Two blocks each way and two K
        // steps, so block placement and the K loop are both exercised.
        CoopKernel::F16Vk32 => Plan {
            m: 64,
            k: 32,
            n: 64,
            grid: (2, 2),
            operands: Operands::ArenaF16PlusF32Out,
            rel_tol: 2e-2,
        },
        // 16×16 tile; grid is (m/16, n/16).
        CoopKernel::F16Vk { .. } => Plan {
            m: 32,
            k: 16,
            n: 32,
            grid: (2, 2),
            operands: Operands::ArenaF16PlusF32Out,
            rel_tol: 2e-2,
        },
        // One whole 64×64 tile in one workgroup, so both 32-wide subgroups and all
        // 32 of their 8×8 accumulators are exercised; `k = 64` is two 32-deep K
        // stages, so the ping-pong A stage's overwrite and its barrier are
        // exercised too. One 64-thread workgroup, which is also the shader's
        // `@workgroup_size`. Grid is (n/64, m/64).
        CoopKernel::F16F32Acc => Plan {
            m: 64,
            k: 64,
            n: 64,
            grid: (1, 1),
            operands: Operands::ArenaF32PlusF16Weights,
            rel_tol: 2e-2,
        },
        // The conv's `m` is its output channels, `k` its contraction (`c_in · kw`)
        // and `n` its output extent; the grid is the host's own formula —
        // `(out_len.div_ceil(32), c_out.div_ceil(96))` — so `c_out = 192` is two
        // whole row groups.
        //
        // `operands` is read by `probe_source`'s ad-hoc bind group, not by the shipped
        // path (which binds the kernel's own `bgl`): `ArenaF32` is the one arena the
        // conv's input, weight and output all live in.
        CoopKernel::Conv1dImplicit => Plan {
            m: CONV_C_OUT,
            k: CONV_C_IN * CONV_KW,
            n: CONV_OUT_LEN,
            grid: (
                CONV_OUT_LEN.div_ceil(32),
                CONV_C_OUT.div_ceil(CONV_ROW_ROWS),
            ),
            operands: Operands::ArenaF32,
            rel_tol: 1e-4,
        },
    }
}

/// `Params` as every matmul shader in this crate declares it: 16 × `u32`.
fn params_bytes(m: u32, k: u32, n: u32, a_off: u32, b_off: u32, c_off: u32) -> [u8; 64] {
    pack([
        m,
        k,
        n,
        a_off,
        b_off,
        c_off,
        1, // batch
        m * k,
        k * n,
        m * n, // batch strides
        0,
        0,      // has_bias, bias_off
        0xFFFF, // act_id = none
        // The F16Vk kernels read A at `a_off_f16`; the probe binds one buffer
        // from offset 0, so it is `a_off` there. Padding for every other kernel.
        a_off,
        // C's row stride (`c_ld`) — `n` for an unchunked multiply, and the probe is one.
        n,
        0,
    ])
}

/// A shader's 16-word `Params` uniform, little-endian.
fn pack(words: [u32; 16]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (dst, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
    out
}

/// Scale keeps every product inside f16's comfortable range: the largest
/// `C[i][j]` is `m · n · S` — 16 at the matmul probes' sizes, 96 at the conv's.
const S: f32 = 1.0 / 64.0;

/// `A[i][0] = i + 1`, everything else zero.
fn probe_a(m: u32, k: u32) -> Vec<f32> {
    let mut a = vec![0.0; (m * k) as usize];
    for (i, row) in a.chunks_mut(k as usize).enumerate() {
        row[0] = i as f32 + 1.0;
    }
    a
}

/// `B[0][j] = (j + 1) · S`, everything else zero.
fn probe_b(k: u32, n: u32) -> Vec<f32> {
    let mut b = vec![0.0; (k * n) as usize];
    for (j, v) in b[..n as usize].iter_mut().enumerate() {
        *v = (j as f32 + 1.0) * S;
    }
    b
}

fn f16_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 2);
    for &v in data {
        out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
    }
    out
}

/// The switch setting a verdict was taken under. A lever flipped inside one
/// process must re-answer rather than read a verdict taken under the other
/// setting, so the cache is keyed by it as well as by the kernel.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Lever {
    /// `RLX_WGPU_COOP_PROBE_FAIL` refuses this kernel.
    refuse: bool,
    /// `RLX_WGPU_NO_COOP_PROBE` trusts it without a check.
    trust: bool,
}

/// `RLX_WGPU_COOP_PROBE_FAIL` is how a refusal's named fallback is walked rather
/// than asserted: the route switches force a route the backend chose, this one
/// forces the verdict the route is chosen on. `all` refuses every kernel; a shader's
/// name ([`CoopKernel::name`]), or a comma-separated list of them, refuses just
/// those — so one refusal can be demonstrated without moving the routes of the
/// kernels beside it. `RLX_WGPU_NO_COOP_PROBE` is its mirror — skip the check and
/// trust the kernels — and is only useful for measuring the probe's own cost, or to
/// re-observe a known-bad kernel while debugging it.
fn lever_of(which: CoopKernel) -> Lever {
    Lever {
        refuse: refuses(which),
        trust: mahbot_rlx_ir::env::flag("RLX_WGPU_NO_COOP_PROBE"),
    }
}

/// Does `RLX_WGPU_COOP_PROBE_FAIL` refuse `which`?
///
/// The value is `all` or a comma-separated list of shader names, matched without regard
/// to case. A token that names no kernel is reported once, on first read: the lever
/// exists to demonstrate a fallback, and one that silently refuses nothing would
/// demonstrate nothing.
fn refuses(which: CoopKernel) -> bool {
    static REPORTED: OnceLock<()> = OnceLock::new();
    let Some(value) = mahbot_rlx_ir::env::var("RLX_WGPU_COOP_PROBE_FAIL") else {
        return false;
    };
    let mut refuse = false;
    let mut unknown = Vec::new();
    for token in value.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        if token.eq_ignore_ascii_case("all") || token.eq_ignore_ascii_case(which.name()) {
            refuse = true;
        } else if !CoopKernel::NAMES
            .iter()
            .any(|n| n.eq_ignore_ascii_case(token))
        {
            unknown.push(token);
        }
    }
    if !unknown.is_empty() {
        REPORTED.get_or_init(|| {
            eprintln!(
                "mahbot-rlx-wgpu: RLX_WGPU_COOP_PROBE_FAIL names \"{}\", which is no kernel of this \
                 backend — it refuses nothing. Known: all, {}.",
                unknown.join(", "),
                CoopKernel::NAMES.join(", ")
            )
        });
    }
    refuse
}

/// Has `which` been shown to compute `a·b` on this device? Memoized per kernel and
/// per lever setting.
pub fn verified(device: &wgpu::Device, queue: &wgpu::Queue, which: CoopKernel) -> bool {
    static CACHE: OnceLock<Mutex<HashMap<(CoopKernel, Lever), bool>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let lever = lever_of(which);
    if let Some(&hit) = cache.lock().unwrap().get(&(which, lever)) {
        return hit;
    }
    // Not built on this adapter (missing feature or unsupported coop shape):
    // nothing to check, and nothing to trust — even under the opt-outs.
    if kernel_for(device, which).is_none() {
        cache.lock().unwrap().insert((which, lever), false);
        return false;
    }
    let ok = if lever.refuse {
        false
    } else if lever.trust {
        true
    } else {
        // This probe exists to answer *is this kernel usable here*, so any
        // refusal it meets on the way — a pipeline the driver declines at build,
        // submit or poll — is that answer, not a second run-failure mechanism.
        // The panic guard turns the default wgpu handler's fatal report into the
        // "not trustworthy" verdict the caller already falls back from.
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run(device, queue, which).unwrap_or(false)
        }))
        .unwrap_or(false)
    };
    if !ok {
        eprintln!(
            "mahbot-rlx-wgpu: cooperative-matrix kernel {} {} \
             — falling back to {}. See src/coop_probe.rs.",
            which.name(),
            if lever.refuse {
                "is refused by RLX_WGPU_COOP_PROBE_FAIL"
            } else {
                "FAILED its self-check (it does not compute a·b on this device)"
            },
            which.fallback()
        );
    }
    cache.lock().unwrap().insert((which, lever), ok);
    ok
}

fn kernel_for(device: &wgpu::Device, which: CoopKernel) -> Option<&'static Kernel> {
    use crate::kernels as k;
    match which {
        CoopKernel::F32Metal => k::matmul_coop_f32_kernel(device),
        CoopKernel::F32Portable => k::matmul_coop_f32_portable_kernel(device),
        CoopKernel::Coop16 => k::matmul_coop16_kernel(device),
        CoopKernel::F16Vk32 => k::matmul_coop_f16_vulkan_f32acc_32_kernel(device),
        CoopKernel::F16Vk {
            widen: false,
            f32acc: false,
        } => k::matmul_coop_f16_vulkan_kernel(device),
        CoopKernel::F16Vk {
            widen: false,
            f32acc: true,
        } => k::matmul_coop_f16_vulkan_f32acc_kernel(device),
        CoopKernel::F16Vk {
            widen: true,
            f32acc: false,
        } => k::matmul_coop_f16_vulkan_widen_kernel(device),
        CoopKernel::F16Vk {
            widen: true,
            f32acc: true,
        } => k::matmul_coop_f16_vulkan_widen_f32acc_kernel(device),
        CoopKernel::F16F32Acc => k::matmul_coop_f16_f32acc_kernel(device),
        // The verdict-free constructor: `verified` runs the shipped pipeline, so it
        // cannot come through the admission that reads the verdict.
        CoopKernel::Conv1dImplicit => k::conv1d_implicit_kernel(device),
    }
}

/// Can this adapter build `which` at all? A kernel that cannot be built is not
/// a failed self-check — it is simply not a path this device will take.
pub fn buildable(device: &wgpu::Device, which: CoopKernel) -> bool {
    kernel_for(device, which).is_some()
}

/// Run the probe against an arbitrary shader rather than the shipped one, using
/// `which`'s geometry and bind layout. Exists so the test suite can prove the
/// probe REJECTS a known-bad kernel; a check that cannot fail is not a check.
pub fn probe_source(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    which: CoopKernel,
    wgsl: &str,
    entry: &str,
) -> Option<bool> {
    let operands = plan(which).operands;
    let wgsl = crate::kernels::with_numeric_helpers(wgsl);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("mahbot-rlx-wgpu coop probe (ad-hoc)"),
        source: wgpu::ShaderSource::Wgsl(wgsl.as_ref().into()),
    });
    let bgl = probe_bgl(device, operands);
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("mahbot-rlx-wgpu coop probe (ad-hoc)"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("mahbot-rlx-wgpu coop probe (ad-hoc)"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    run_with(device, queue, which, &pipeline, &bgl)
}

/// The bind group layout each `Operands` shape declares, in binding order.
fn probe_bgl(device: &wgpu::Device, operands: Operands) -> wgpu::BindGroupLayout {
    let storage = |read_only: bool| wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let uniform = wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let tys = match operands {
        Operands::ArenaF32 => vec![storage(false), uniform],
        Operands::ArenaF32PlusF16Weights => vec![storage(false), uniform, storage(true)],
        Operands::ArenaF16PlusF32Out => vec![storage(true), storage(false), uniform],
    };
    let entries: Vec<_> = tys
        .into_iter()
        .enumerate()
        .map(|(i, ty)| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mahbot-rlx-wgpu coop probe"),
        entries: &entries,
    })
}

fn run(device: &wgpu::Device, queue: &wgpu::Queue, which: CoopKernel) -> Option<bool> {
    let kernel = kernel_for(device, which)?;
    run_with(device, queue, which, &kernel.pipeline, &kernel.bgl)
}

fn new_buf(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

/// The probe's bind group: one storage-or-uniform entry per buffer, in binding
/// order.
fn bind_probe(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    bufs: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<_> = bufs
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mahbot-rlx-wgpu coop probe"),
        layout: bgl,
        entries: &entries,
    })
}

/// The conv probe's operand offsets in its one arena, `[input | weight | output]`,
/// in words: the input sits at the head, so only the other two are returned.
fn conv_layout(p: &Plan) -> (u32, u32) {
    let w_off = CONV_C_IN * CONV_W;
    (w_off, w_off + p.m * p.k)
}

/// `Params` as `conv1d_implicit.wgsl` declares it: 16 × `u32`, its own words.
fn conv_params_bytes(p: &Plan) -> [u8; 64] {
    let (w_off, out_off) = conv_layout(p);
    pack([
        CONV_C_IN,
        p.m,
        p.k,
        CONV_W,
        p.n,
        CONV_KW,
        CONV_DILATION,
        0, // pad
        0, // in_off: the arena's head
        w_off,
        out_off,
        0,
        0,
        0,
        0,
        0,
    ])
}

/// The implicit conv's operands, as one arena: `[input | weight | output]`.
///
/// `in[0][q] = (q + 1)·S` for the first tap's reach and zeros everywhere else, so
/// the gather's row `k = 0` is the populated one and every other row is the zero
/// the gather writes past `k_total`'s tail. `W[i][0] = i + 1`, so the answer is the
/// dense outer product every probe is checked against.
fn conv_arena(p: &Plan) -> Vec<f32> {
    let (w_off, out_off) = conv_layout(p);
    let k_total = p.k as usize;
    let mut data = vec![0.0f32; (out_off + p.m * p.n) as usize];
    for q in 0..p.n as usize {
        data[q] = (q as f32 + 1.0) * S;
    }
    for i in 0..p.m as usize {
        data[w_off as usize + i * k_total] = i as f32 + 1.0;
    }
    data
}

fn run_with(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    which: CoopKernel,
    pipeline: &wgpu::ComputePipeline,
    bgl: &wgpu::BindGroupLayout,
) -> Option<bool> {
    let p = plan(which);
    if which == CoopKernel::Conv1dImplicit {
        return run_conv(device, queue, which, &p, pipeline, bgl);
    }
    let (m, k, n) = (p.m, p.k, p.n);
    let a = probe_a(m, k);
    let b = probe_b(k, n);

    // Offsets are ours to choose, so keep each operand at the start of whatever
    // buffer its binding reads.
    let (a_off, b_off, c_off) = match p.operands {
        Operands::ArenaF32 => (0, m * k, m * k + k * n),
        Operands::ArenaF32PlusF16Weights => (0, 0, m * k),
        Operands::ArenaF16PlusF32Out => (0, m * k, 0),
    };

    let usage_rw = writable();

    // Build the f32 arena and (when the shader wants one) the f16 side buffer.
    let f32_len = match p.operands {
        Operands::ArenaF32 => (m * k + k * n + m * n) as u64,
        Operands::ArenaF32PlusF16Weights => (m * k + m * n) as u64,
        Operands::ArenaF16PlusF32Out => (m * n) as u64,
    };
    let arena = new_buf(
        device,
        "mahbot-rlx-wgpu coop probe arena",
        f32_len * 4,
        usage_rw,
    );
    match p.operands {
        Operands::ArenaF32 => {
            queue.write_buffer(&arena, 0, bytemuck::cast_slice(&a));
            queue.write_buffer(&arena, b_off as u64 * 4, bytemuck::cast_slice(&b));
        }
        Operands::ArenaF32PlusF16Weights => {
            queue.write_buffer(&arena, 0, bytemuck::cast_slice(&a));
        }
        Operands::ArenaF16PlusF32Out => {}
    }
    let side = match p.operands {
        Operands::ArenaF32PlusF16Weights => {
            let bytes = f16_bytes(&b);
            let buf = new_buf(
                device,
                "mahbot-rlx-wgpu coop probe f16 B",
                bytes.len().max(4) as u64,
                usage_rw,
            );
            queue.write_buffer(&buf, 0, &bytes);
            Some(buf)
        }
        Operands::ArenaF16PlusF32Out => {
            let mut bytes = f16_bytes(&a);
            bytes.extend_from_slice(&f16_bytes(&b));
            let buf = new_buf(
                device,
                "mahbot-rlx-wgpu coop probe f16 AB",
                bytes.len().max(4) as u64,
                usage_rw,
            );
            queue.write_buffer(&buf, 0, &bytes);
            Some(buf)
        }
        Operands::ArenaF32 => None,
    };

    let ubo = params_ubo(device, queue, &params_bytes(m, k, n, a_off, b_off, c_off));

    // Bind in each shader's declared order — see the module doc table.
    let bg = match p.operands {
        Operands::ArenaF32 => bind_probe(device, bgl, &[&arena, &ubo]),
        Operands::ArenaF32PlusF16Weights => {
            bind_probe(device, bgl, &[&arena, &ubo, side.as_ref()?])
        }
        Operands::ArenaF16PlusF32Out => bind_probe(device, bgl, &[side.as_ref()?, &arena, &ubo]),
    };

    dispatch_and_check(device, queue, which, pipeline, &p, &bg, &arena, c_off)
}

/// The implicit conv's probe: [`conv_arena`]'s input, weight and output in one
/// arena, the host's own grid, and the answer checked against the same dense
/// rank-1 product.
fn run_conv(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    which: CoopKernel,
    p: &Plan,
    pipeline: &wgpu::ComputePipeline,
    bgl: &wgpu::BindGroupLayout,
) -> Option<bool> {
    let data = conv_arena(p);
    let arena = new_buf(
        device,
        "mahbot-rlx-wgpu coop probe conv arena",
        data.len() as u64 * 4,
        writable(),
    );
    queue.write_buffer(&arena, 0, bytemuck::cast_slice(&data));
    let ubo = params_ubo(device, queue, &conv_params_bytes(p));
    let bg = bind_probe(device, bgl, &[&arena, &ubo]);
    let (_, out_off) = conv_layout(p);
    dispatch_and_check(device, queue, which, pipeline, p, &bg, &arena, out_off)
}

/// The probe's writable buffers: filled through the queue, read back through a copy.
fn writable() -> wgpu::BufferUsages {
    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC
}

/// The probe's `Params` uniform buffer, filled with one shader's own words.
fn params_ubo(device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8; 64]) -> wgpu::Buffer {
    let ubo = new_buf(
        device,
        "mahbot-rlx-wgpu coop probe params",
        64,
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    );
    queue.write_buffer(&ubo, 0, bytes);
    ubo
}

/// One probe dispatch: bind `bg`, run `p`'s grid in a single pass, then copy
/// `m × n` of the arena out at `c_off` and hold the answer to the dense rank-1
/// outer product `(i + 1)·(j + 1)·S` every probe here is built to produce.
fn dispatch_and_check(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    which: CoopKernel,
    pipeline: &wgpu::ComputePipeline,
    p: &Plan,
    bg: &wgpu::BindGroup,
    arena: &wgpu::Buffer,
    c_off: u32,
) -> Option<bool> {
    let (m, n) = (p.m, p.n);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mahbot-rlx-wgpu coop probe"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("mahbot-rlx-wgpu coop probe"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(p.grid.0, p.grid.1, 1);
    }
    let readback = new_buf(
        device,
        "mahbot-rlx-wgpu coop probe readback",
        (m * n) as u64 * 4,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );
    enc.copy_buffer_to_buffer(arena, c_off as u64 * 4, &readback, 0, (m * n) as u64 * 4);
    crate::backend::note_device_submit();
    queue.submit(Some(enc.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    crate::backend::note_device_wait();
    device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
    rx.recv().ok()?.ok()?;
    let view = slice.get_mapped_range().ok()?;
    let got: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
    drop(view);
    readback.unmap();

    // `a·b` has no zero elements at all. Every transposition leaves most of the
    // output exactly zero, so this alone separates them — but check the values
    // too, so a merely-scrambled result is caught as well.
    let mut zeros = 0usize;
    let mut worst = 0.0f32;
    let mut peak = 0.0f32;
    for i in 0..m as usize {
        for j in 0..n as usize {
            let want = (i as f32 + 1.0) * (j as f32 + 1.0) * S;
            let g = got[i * n as usize + j];
            if g == 0.0 {
                zeros += 1;
            }
            worst = worst.max((g - want).abs());
            peak = peak.max(want.abs());
        }
    }
    let ok = zeros == 0 && worst <= p.rel_tol * peak;
    if mahbot_rlx_ir::env::flag("RLX_WGPU_COOP_PROBE_VERBOSE") {
        eprintln!(
            "mahbot-rlx-wgpu coop probe {}: zeros {zeros}/{}, max|Δ| {worst:.3e} \
             vs tol {:.3e} → {}",
            which.name(),
            m * n,
            p.rel_tol * peak,
            if ok { "PASS" } else { "FAIL" }
        );
    }
    Some(ok)
}

// ── convenience wrappers used by the dispatch cascade ───────────────────────

/// The device+queue this process is using, if any.
fn dq() -> Option<(&'static wgpu::Device, &'static wgpu::Queue)> {
    let d = crate::device::wgpu_device()?;
    Some((&d.device, &d.queue))
}

/// Is the f32 cooperative-matrix path trustworthy on this adapter? Metal and
/// the discrete backends reach different shaders, so each is checked on its own.
pub fn f32_path_ok(backend: Option<wgpu::Backend>) -> bool {
    let Some((device, queue)) = dq() else {
        return false;
    };
    let which = if backend == Some(wgpu::Backend::Metal) {
        CoopKernel::F32Metal
    } else {
        CoopKernel::F32Portable
    };
    verified(device, queue, which)
}

/// Is `matmul_coop16` trustworthy on this adapter?
pub fn coop16_path_ok() -> bool {
    let Some((device, queue)) = dq() else {
        return false;
    };
    verified(device, queue, CoopKernel::Coop16)
}

/// Is `matmul_coop_f16_f32acc` trustworthy on this adapter — both the operand
/// order and the assumption that a `@workgroup_size(64)` workgroup is two
/// contiguous 32-wide subgroups, whose `local_invocation_index` order the shader's
/// fragment halves and its ping-pong A stage are written against? Both are settled
/// by the same probe: a device that partitions the halves differently computes
/// neither `a·b` nor any of the other three transpositions, and every one of those
/// leaves zeros the true rank-1 answer does not have.
pub fn f16_f32acc_path_ok() -> bool {
    let Some((device, queue)) = dq() else {
        return false;
    };
    verified(device, queue, CoopKernel::F16F32Acc)
}

/// Is `conv1d_implicit` trustworthy on this adapter?
///
/// The one reachable cooperative kernel whose second operand is a threadgroup
/// tile it gathers itself, so no matmul verdict speaks for it: the same
/// `coopLoadT` reaches a different address space, and the conv's answer is the
/// only place that form's operand order is checked. Its refusal is also the only
/// one the panel reservation reads (`crate::backend::conv_implicit_live`), so a
/// refused conv books the im2col panel its fallback runs on.
pub fn conv1d_implicit_path_ok() -> bool {
    let Some((device, queue)) = dq() else {
        return false;
    };
    verified(device, queue, CoopKernel::Conv1dImplicit)
}

/// Which `matmul_coop_f16_vulkan*` B-load variant actually computes `a·b` here.
///
/// This replaces a pure size heuristic. The two shaders differ ONLY in whether B
/// is read with `coopLoad` or `coopLoadT` — same pointer, same stride, same body
/// — and the old rule picked between them on `n > 768`. A memory layout is a
/// property of the bytes, not of N, so at most one of them can be right and the
/// threshold was choosing wrong numbers for one half of the N range. Ask the
/// device instead.
///
/// Returns `Some(widen)` for a variant that passes, preferring the historical
/// size-based choice when both do (it was tuned for speed, and speed is a fine
/// tie-break among correct kernels). `None` means neither is correct here and
/// the caller must not use this path at all.
pub fn f16_vk_widen_choice(n: u32, f32acc: bool) -> Option<bool> {
    let (device, queue) = dq()?;
    let preferred = crate::kernels::coop_f16_vk_widen_b_load(n);
    if verified(
        device,
        queue,
        CoopKernel::F16Vk {
            widen: preferred,
            f32acc,
        },
    ) {
        return Some(preferred);
    }
    if verified(
        device,
        queue,
        CoopKernel::F16Vk {
            widen: !preferred,
            f32acc,
        },
    ) {
        return Some(!preferred);
    }
    None
}

/// The 32×32-block f32-accumulator kernel, when it is built here and computes
/// `a·b`. Callers still owe it M and N divisible by 32.
pub fn f16_vk_32_kernel() -> Option<&'static Kernel> {
    let (device, queue) = dq()?;
    let k = crate::kernels::matmul_coop_f16_vulkan_f32acc_32_kernel(device)?;
    verified(device, queue, CoopKernel::F16Vk32).then_some(k)
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── which cooperative shaders the product can reach ────────────────────

    /// How one cooperative shader in `src/kernels/` is covered.
    #[derive(Clone, Copy)]
    enum Covered {
        /// Its own verdict: `verified` runs this shader on the device before any
        /// admission consults it.
        Probed(CoopKernel),
        /// Another kernel's verdict, because this shader spells the same intrinsic
        /// in the same operand role at the same fragment shape — which the gate
        /// below checks rather than taking on the strength of the name.
        Same(CoopKernel),
        /// No admission the product's graphs can reach. `why` is the geometry.
        Unreachable(&'static str),
    }

    /// Every verdict, so the gate can hold each one to a shader of its own. The gate
    /// also holds the list to the table in the other direction — a `Probed` row for a
    /// kernel this list omits fails — so a new variant must appear in both.
    fn all() -> &'static [CoopKernel] {
        const ALL: &[CoopKernel] = &[
            CoopKernel::F32Metal,
            CoopKernel::F32Portable,
            CoopKernel::Coop16,
            CoopKernel::F16Vk {
                widen: false,
                f32acc: false,
            },
            CoopKernel::F16Vk {
                widen: true,
                f32acc: false,
            },
            CoopKernel::F16Vk {
                widen: false,
                f32acc: true,
            },
            CoopKernel::F16Vk {
                widen: true,
                f32acc: true,
            },
            CoopKernel::F16F32Acc,
            CoopKernel::F16Vk32,
            CoopKernel::Conv1dImplicit,
        ];
        ALL
    }

    /// Every shader under `src/kernels/` that enables the extension, and what
    /// covers it. The gate below holds it to the directory in both directions: a
    /// new cooperative shader fails until it is classified, and a stale row fails.
    ///
    /// Reachability is the product's, not the backend's. `matmul_coop_f32_strided`
    /// is the multi-head fold's kernel and the product's attention is one fused
    /// step, so there is no rank-3 multiply for the fold to rewrite;
    /// `matmul_coop_f32_edge` is reached only through
    /// `matmul_coop_f32_kernel_for`, while the dispatch sets
    /// `matmul_coop_f32_active_kernel`'s pipeline, and the cascade never admits a
    /// Metal step whose k/n miss the alignment `kernel_for` keys on either.
    const SHADERS: &[(&str, Covered)] = &[
        ("conv1d_implicit.wgsl", probed(CoopKernel::Conv1dImplicit)),
        ("dequant_gemm_coop_gguf.wgsl", same(CoopKernel::F16F32Acc)),
        ("matmul_coop16.wgsl", probed(CoopKernel::Coop16)),
        ("matmul_coop_f16_f32acc.wgsl", probed(CoopKernel::F16F32Acc)),
        ("matmul_coop_f16_vulkan.wgsl", probed(f16_vk(false, false))),
        (
            "matmul_coop_f16_vulkan_f32acc.wgsl",
            probed(f16_vk(false, true)),
        ),
        (
            "matmul_coop_f16_vulkan_f32acc_32.wgsl",
            probed(CoopKernel::F16Vk32),
        ),
        (
            "matmul_coop_f16_vulkan_widen.wgsl",
            probed(f16_vk(true, false)),
        ),
        (
            "matmul_coop_f16_vulkan_widen_f32acc.wgsl",
            probed(f16_vk(true, true)),
        ),
        ("matmul_coop_f32.wgsl", probed(CoopKernel::F32Metal)),
        ("matmul_coop_f32_direct.wgsl", same(CoopKernel::F32Metal)),
        (
            "matmul_coop_f32_edge.wgsl",
            Covered::Unreachable("built for its layout, never dispatched"),
        ),
        (
            "matmul_coop_f32_portable.wgsl",
            probed(CoopKernel::F32Portable),
        ),
        (
            "matmul_coop_f32_strided.wgsl",
            Covered::Unreachable(
                "the product's attention is one fused step, so no rank-3 multiply",
            ),
        ),
        ("matmul_qkv_coop_f16_vk.wgsl", same(f16_vk(false, false))),
        (
            "matmul_qkv_coop_f16_vk_f32acc.wgsl",
            same(f16_vk(false, true)),
        ),
        (
            "matmul_qkv_coop_f16_vk_widen.wgsl",
            same(f16_vk(true, false)),
        ),
        (
            "matmul_qkv_coop_f16_vk_widen_f32acc.wgsl",
            same(f16_vk(true, true)),
        ),
        ("matmul_qkv_coop_f32.wgsl", same(CoopKernel::F32Metal)),
    ];

    const fn probed(which: CoopKernel) -> Covered {
        Covered::Probed(which)
    }

    const fn same(which: CoopKernel) -> Covered {
        Covered::Same(which)
    }

    const fn f16_vk(widen: bool, f32acc: bool) -> CoopKernel {
        CoopKernel::F16Vk { widen, f32acc }
    }

    fn kernels_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/kernels")
    }

    fn shader(name: &str) -> String {
        std::fs::read_to_string(kernels_dir().join(name)).expect("a shader source")
    }

    /// The cooperative load/store forms a shader uses. A load carries its fragment
    /// shape and element type in the generic list, so a load's form is the
    /// intrinsic, that shape and type, and the operand role — the `T` is the
    /// transposition, the shape and type pick the instruction, and the role is the
    /// operand the answer is checked through. A store takes its fragment as a plain
    /// argument, so a store's form is its bare kind. The memory space is
    /// deliberately not part of any of it: it decides whether an existing probe
    /// reaches the same lowering, which is why the one kernel whose B tile is
    /// assembled in workgroup memory is probed on its own rather than exempted.
    fn coop_forms(src: &str) -> Vec<String> {
        // Comments name intrinsics too, and they are not forms.
        let code: String = src
            .lines()
            .map(|l| l.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n");
        let mut out = Vec::new();
        let mut at = 0;
        while let Some(i) = code[at..].find("coop") {
            let rest = &code[at + i..];
            let kind = ["coopLoadT", "coopLoad", "coopStoreT", "coopStore"]
                .into_iter()
                .find(|k| rest.starts_with(k));
            let Some(kind) = kind else {
                at += i + 4;
                continue;
            };
            at += i + kind.len();
            let Some(generics) = rest[kind.len()..].strip_prefix('<') else {
                // Only a store passes its fragment as a plain argument. A load with no
                // generic list means this scan lost the form, not that the form is
                // bare, so say so rather than compare it equal to another shader's.
                assert!(
                    kind.starts_with("coopStore"),
                    "{kind} in the shader carries no fragment shape and type"
                );
                out.push(kind.to_string());
                continue;
            };
            // The generic list up to its own closing `>`.
            let mut depth = 1;
            let mut end = generics.len();
            for (j, ch) in generics.char_indices() {
                match ch {
                    '<' => depth += 1,
                    '>' => {
                        depth -= 1;
                        if depth == 0 {
                            end = j;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let args = generics[..end].trim().replace(' ', "");
            out.push(format!(
                "{kind} {}",
                args.strip_prefix("coop_mat").unwrap_or(&args)
            ));
        }
        out.sort();
        out.dedup();
        out
    }

    /// Every cooperative shader is classified, every verdict has a shader, and
    /// every exemption holds for the kernel it names.
    #[test]
    fn every_cooperative_shader_is_covered_by_a_verdict_or_unreachable() {
        let mut on_disk: Vec<String> = std::fs::read_dir(kernels_dir())
            .expect("src/kernels")
            .map(|e| e.expect("a directory entry").path())
            .filter(|p| p.extension().is_some_and(|x| x == "wgsl"))
            .filter(|p| {
                std::fs::read_to_string(p)
                    .expect("a shader source")
                    .contains("enable wgpu_cooperative_matrix;")
            })
            .map(|p| {
                p.file_name()
                    .expect("a file name")
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        on_disk.sort();
        let mut listed: Vec<&str> = SHADERS.iter().map(|(file, _)| *file).collect();
        listed.sort();
        assert_eq!(
            on_disk, listed,
            "every cooperative shader needs one row in SHADERS, and no row may be stale"
        );

        for which in all() {
            let probed = SHADERS
                .iter()
                .filter(|(_, c)| matches!(c, Covered::Probed(k) if k == which))
                .count();
            assert_eq!(
                probed, 1,
                "{which:?} needs exactly one Probed row: a verdict nothing runs is not a verdict"
            );
        }

        let mut names: Vec<&str> = all().iter().map(|k| k.name()).collect();
        names.sort_unstable();
        let mut known = CoopKernel::NAMES.to_vec();
        known.sort_unstable();
        assert_eq!(
            names, known,
            "NAMES is what a mistyped RLX_WGPU_COOP_PROBE_FAIL is reported against, so it must \
             hold every name() and nothing else"
        );

        for (file, covered) in SHADERS {
            match covered {
                Covered::Probed(k) => {
                    assert!(
                        all().contains(k),
                        "{file} is probed for {k:?}, which `all()` must list"
                    );
                    assert_eq!(
                        file.strip_suffix(".wgsl"),
                        Some(k.name()),
                        "{file} is {k:?}'s shader, so the two must name each other"
                    );
                }
                Covered::Same(k) => {
                    let referent = SHADERS
                        .iter()
                        .find(|(_, c)| matches!(c, Covered::Probed(x) if x == k))
                        .map(|(f, _)| *f)
                        .expect("an exemption names a probed kernel");
                    assert_eq!(
                        coop_forms(&shader(file)),
                        coop_forms(&shader(referent)),
                        "{file} is exempted on {referent}'s verdict, so the two must spell the \
                         same load and store in the same operand roles"
                    );
                }
                Covered::Unreachable(why) => assert!(
                    !why.is_empty(),
                    "{file} is exempted as unreachable, which needs the geometry that says so"
                ),
            }
        }
    }
}
