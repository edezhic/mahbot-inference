// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! GPU GGUF dequant + wgpu matmul for `Op::DequantMatMul`.

use std::num::NonZeroUsize;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use mahbot_rlx_ir::{Graph, Op};

use crate::backend::PassMarks;
use crate::buffer::Arena;
use crate::gguf_host::scheme_from_id;
use crate::kernels::{
    CopyFromSlabParams, DequantGemmGgufParams, DequantGemmQ10Params, DequantGemvGgufParams,
    DequantGgufParams, Kernel, MatmulParams, copy_from_slab_kernel, copy_from_slab_vec4_kernel,
    dequant_gemm_q1_0_kernel, dequant_gemm_q4k_kernel, dequant_gemm_q6k_kernel,
    dequant_gemm_q8_0_kernel, dequant_gemv_gguf_kernel, dequant_gemv_gguf_tiled_kernel,
    dequant_gemv_gguf_wide_ilp_kernel, dequant_gemv_gguf_wide_kernel, dequant_gguf_kernel,
    gguf_subgroup_probe_kernel, matmul_bt_kernel,
};

pub fn gemv_supports_scheme(scheme_id: u32) -> bool {
    matches!(scheme_id, 0 | 2 | 24)
}

pub fn packed_weights_bind_in_place(graph: &Graph) -> bool {
    use std::collections::HashSet;
    let packed: HashSet<mahbot_rlx_ir::NodeId> = graph
        .nodes()
        .iter()
        .filter(|n| {
            matches!(n.op, Op::Param { .. })
                && matches!(
                    n.shape.dtype(),
                    mahbot_rlx_ir::DType::U8 | mahbot_rlx_ir::DType::I8
                )
        })
        .map(|n| n.id)
        .collect();
    if packed.is_empty() || graph.outputs.iter().any(|o| packed.contains(o)) {
        return false;
    }
    graph.nodes().iter().all(|node| {
        let reads_packed = node.inputs.iter().any(|i| packed.contains(i));
        if !reads_packed {
            return true;
        }
        let Op::DequantMatMul { scheme } = &node.op else {
            return false;
        };
        if !scheme.is_gguf() {
            return false;
        }
        let id = crate::gguf_host::gguf_scheme_id(*scheme);
        gemv_supports_scheme(id)
            && id != 24
            && node.inputs.len() >= 2
            && !packed.contains(&node.inputs[0])
            && node.inputs[2..].iter().all(|i| !packed.contains(i))
    })
}

pub fn gemv_tiled_supports_scheme(scheme_id: u32) -> bool {
    matches!(scheme_id, 0 | 2 | 20)
}

/// `RLX_WGPU_GEMV_WIDE`: admit the subgroup arm (`dequant_gemv_wide`) for a one-row call the tiled
/// arm would take. Read at the point of decision rather than frozen into a snapshot: the one-row
/// encoder asks once per dispatch, and a test that flips the knob between two calls must see it
/// move.
fn gemv_wide_enabled() -> bool {
    match mahbot_rlx_ir::env::var("RLX_WGPU_GEMV_WIDE") {
        Some(v) if v.trim().eq_ignore_ascii_case("shared") => false,
        _ => mahbot_rlx_ir::env::flag_or("RLX_WGPU_GEMV_WIDE", GEMV_WIDE_DEFAULT),
    }
}

/// The adapter's real `(subgroup_size, num_subgroups)`, probed once per process and cached. `AdapterInfo`
/// reports only bucketed sizes (Metal says 4..64), and the host needs the number itself for three decisions: - whether to admit the
/// arm at all — it takes one only where a 128-invocation workgroup divides into whole subgroups,
/// which its per-column reduction requires ([`gemv_subgroup_width`]); - which column floor the pair
/// entry has, since a narrow Q6_K chunk is a row of two 32-element units a lane (`k / 32 == 2 *
/// width`); - how many output columns a workgroup walks, the figure the dispatch grid is sized from
/// and the shader is built with ([`gemv_wide_cols_per_wg`]).
pub fn gemv_subgroup_probe(device: &wgpu::Device) -> Option<(u32, u32)> {
    // Both gates sit inside the cache because this is read several times per dispatch
    // (`gemv_subgroup_width`, `gemv_wide_cols_per_wg`), and the GPU-family one costs an `AdapterInfo`.
    // The family gate comes first: on a Metal device that is not Apple silicon the arm is not taken at
    // all, so the probe that admits it is never dispatched there (see
    // `crate::device::wide_reduction_admitted`).
    *GEMV_SUBGROUP.get_or_init(|| {
        if !crate::device::wide_reduction_admitted(device) {
            return None;
        }
        if !device.features().contains(wgpu::Features::SUBGROUP) {
            return None;
        }
        match run_subgroup_probe(device) {
            Some(probed) => Some(probed),
            None => {
                eprintln!(
                    "mahbot-rlx-wgpu: the subgroup probe on {:?} did not complete — the wide one-row \
                     arm stays off and the shared-memory arm runs",
                    crate::device::adapter_name()
                );
                None
            }
        }
    })
}

/// [`gemv_subgroup_probe`]'s width alone, when the wide arm is admitted at it: one where the arm's
/// 128 threads divide into whole subgroups. The per-column reduction is what needs it — a lane
/// strides a column's units by the nominal `subgroup_size` and `subgroupAdd` combines one subgroup
/// — where the column walk's spread does not (`gemv_wide_cols_per_wg_at`).
pub fn gemv_subgroup_width(device: &wgpu::Device) -> Option<u32> {
    gemv_subgroup_width_for(gemv_subgroup_probe(device))
}

fn gemv_subgroup_width_for(probe: Option<(u32, u32)>) -> Option<u32> {
    let (size, _count) = probe?;
    (size > 0 && GEMV_WIDE_THREADS.is_multiple_of(size)).then_some(size)
}

pub(crate) fn prime_gemv_subgroup_probe(device: &wgpu::Device) {
    if gemv_wide_enabled() {
        let _ = gemv_subgroup_probe(device);
    }
}

pub fn gemv_wide_cols_per_wg(device: &wgpu::Device) -> Option<u32> {
    if !gemv_wide_enabled() {
        return None;
    }
    gemv_wide_cols_per_wg_for(gemv_subgroup_probe(device))
}

fn gemv_wide_cols_per_wg_for(probe: Option<(u32, u32)>) -> Option<u32> {
    gemv_subgroup_width_for(probe).map(gemv_wide_cols_per_wg_at)
}

/// The columns one workgroup of the wide arm walks at subgroup width `sg`: one per whole subgroup
/// the 128 invocations divide into, and never fewer than [`GEMV_WIDE_COLS_PER_WG`]. Above 32 the
/// subgroups are fewer than the columns, so none is left without work — at 64 wide the two carry
/// two columns each — and the floor is what the arm was measured at.
fn gemv_wide_cols_per_wg_at(sg: u32) -> u32 {
    (GEMV_WIDE_THREADS / sg).max(GEMV_WIDE_COLS_PER_WG)
}

static GEMV_SUBGROUP: OnceLock<Option<(u32, u32)>> = OnceLock::new();

fn run_subgroup_probe(device: &wgpu::Device) -> Option<(u32, u32)> {
    let queue = crate::device::device_queue()?;
    let kernel = gguf_subgroup_probe_kernel(device);
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mahbot-rlx-wgpu gguf subgroup probe out"),
        size: 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mahbot-rlx-wgpu gguf subgroup probe readback"),
        size: 8,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mahbot-rlx-wgpu gguf subgroup probe bg"),
        layout: &kernel.bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: out.as_entire_binding(),
        }],
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mahbot-rlx-wgpu gguf subgroup probe"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("mahbot-rlx-wgpu gguf subgroup probe"),
            ..Default::default()
        });
        pass.set_pipeline(&kernel.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &readback, 0, 8);
    crate::backend::note_device_submit();
    queue.submit([enc.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    crate::backend::note_device_wait();
    device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
    let data = readback.slice(..).get_mapped_range().ok()?;
    let word = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().expect("4 bytes"));
    let probed = (word(0), word(4));
    drop(data);
    readback.unmap();
    Some(probed)
}

/// Whether this call's single row is the tiled arm's — its scheme's branch over its own whole
/// blocks. [`select_path`] admits the call on it and [`encode_dequant_matmul_gguf_into`] refuses
/// one that fails it, so no caller can encode a contraction the kernel would floor to whole blocks.
fn one_row_arm_ok(scheme_id: u32, m: usize, k: usize) -> bool {
    m == 1
        && gemv_tiled_supports_scheme(scheme_id)
        && k.is_multiple_of(scheme_from_id(scheme_id).gguf_block_size() as usize)
}

/// Whether a device route this call is admitted to can read its X window. So the window's own
/// offset must line up with a four-element group, and for the tiled arm so must the input row
/// stride (`x_row_bytes`, the row's `k` elements — not `gguf_row_bytes`, the packed weight's
/// stride).
pub fn gemv_one_row_device_ok(scheme_id: u32, x_byte_off: usize, x_row_bytes: usize) -> bool {
    x_byte_off.is_multiple_of(16)
        && (!gemv_tiled_supports_scheme(scheme_id) || x_row_bytes.is_multiple_of(16))
}

/// Which entry point the run path calls for one packed multiply — the ladder's single answer for
/// the call, taken before anything is encoded. A variant names the entry point, NOT the route
/// `route_counts` ends up recording: the fused and scratch arms may still hand the call to
/// [`crate::gguf_host`] when their own arm refuses it, and [`DequantMatmulPath::ScratchArm`]
/// delegates to the fused arm when the scheme is one [`gemv_supports_scheme`] carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DequantMatmulPath {
    OneRowDevice,
    /// The fused multi-row GEMM at `m > 1` — the multi-row half of [`Self::OneRowDevice`]'s route for
    /// the K-quants, and Q8_0's own multi-row arm, both encoded the same way
    /// ([`encode_dequant_matmul_gguf_into`]) instead of letting the call submit on its own. Which of
    /// the two tiles serves it — the cooperative one or the row-grouped one — is [`coop_gemm_admits`]'s
    /// answer, taken by the encoder because it needs the device; this ladder is device-free, so its
    /// answer names the arm and not the tile.
    GroupedDevice,
    /// The fused windowed entry point ([`run_dequant_matmul_gguf_gemv_rows`]): the per-row fallback for
    /// a stranded call, the Q1_0 arm, and a call whose X window the tiled arm refuses — which that
    /// entry point hands to [`crate::gguf_host`] and records as the host route.
    FusedArm,
    /// The dequant-scratch entry point ([`run_dequant_matmul_gguf_gpu`]) with an address to dequantize
    /// into — the answer for the calls the ladder's gates keep out of
    /// [`DequantMatmulPath::GroupedDevice`]: a contraction that is not a whole number of the scheme's
    /// own packing blocks, an X window its `vec4` reads cannot address, a single row of a scheme no
    /// one-row arm carries, or a multi-row call of a scheme neither the grouped GEMM nor the fused
    /// entry point serves (both of the latter two only where the arena has that address; a graph that
    /// asks for a slab without one answers [`DequantMatmulPath::Host`]). That entry point's own arms
    /// decide next — dequant scratch + `matmul_bt`, the row-grouped GEMM, the fused arm's per-row loop,
    /// or [`crate::gguf_host`] when it refuses the call — and its grouped and fused arms apply the very
    /// gates this ladder did, so the shapes above land on the slab.
    ScratchArm,
    Host,
}

impl DequantMatmulPath {
    /// Whether this call is known to compute entirely on the device — true for
    /// [`DequantMatmulPath::OneRowDevice`] and [`DequantMatmulPath::GroupedDevice`], the two answers
    /// whose work a caller can encode into its own submission. An encode can still refuse such a call,
    /// and the other variants reach [`crate::gguf_host`] without an encode to answer for it, so nothing
    /// may be scheduled on the assumption that they are device-only — see
    /// [`DequantMatmulPath::GroupedDevice`] for where a refusal lands.
    pub fn is_provably_device_only(self) -> bool {
        matches!(self, Self::OneRowDevice | Self::GroupedDevice)
    }
}

#[derive(Debug, Clone, Copy)]
pub enum DequantSlab {
    None,
    Wanted,
    /// The address this arena keeps the slab at, which the scratch arm writes a dequantized weight
    /// into. Never zero: the tail starts past the plan's live slots.
    At(NonZeroUsize),
}

/// The ladder's selection for one call, callable from anywhere the caller has the step's shape and
/// what it knows of the dequant slab. The call's own encode is where a shape or a device this
/// selection could not rule out is refused.
pub fn select_path(
    m: usize,
    k: usize,
    scheme_id: u32,
    x_byte_off: usize,
    slab: DequantSlab,
) -> DequantMatmulPath {
    let fused = (gemv_supports_scheme(scheme_id)
        && (m == 1
            || scheme_id == 24
            || k.is_multiple_of(scheme_from_id(scheme_id).gguf_block_size() as usize)))
        || one_row_arm_ok(scheme_id, m, k);
    if !fused {
        if !matches!(slab, DequantSlab::None)
            && m > 1
            && grouped_k_ok(scheme_id, k)
            && x_window_vec4_ok(x_byte_off)
        {
            return DequantMatmulPath::GroupedDevice;
        }
        return if matches!(slab, DequantSlab::At(_)) {
            DequantMatmulPath::ScratchArm
        } else {
            DequantMatmulPath::Host
        };
    }
    if gemv_tiled_supports_scheme(scheme_id) && gemv_one_row_device_ok(scheme_id, x_byte_off, k * 4)
    {
        return match m {
            0 => DequantMatmulPath::FusedArm,
            1 => DequantMatmulPath::OneRowDevice,
            _ => DequantMatmulPath::GroupedDevice,
        };
    }
    DequantMatmulPath::FusedArm
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum DequantMatmulRoute {
    Grouped,
    Coop,
    /// One fused GEMV dispatch per output row (decode `m == 1`, or a fallback).
    PerRow,
    Q1_0Gemm,
    Scratch,
    Host,
}

#[derive(Debug, Clone, Copy)]
pub struct DequantMatmulRoutes {
    pub grouped: u64,
    pub coop: u64,
    pub per_row: u64,
    pub q1_0_gemm: u64,
    pub scratch: u64,
    pub host: u64,
}

static ROUTE_GROUPED: AtomicU64 = AtomicU64::new(0);
static ROUTE_COOP: AtomicU64 = AtomicU64::new(0);
static ROUTE_PER_ROW: AtomicU64 = AtomicU64::new(0);
static ROUTE_Q1_0_GEMM: AtomicU64 = AtomicU64::new(0);
static ROUTE_SCRATCH: AtomicU64 = AtomicU64::new(0);
static ROUTE_HOST: AtomicU64 = AtomicU64::new(0);

impl DequantMatmulRoute {
    const ALL: [Self; 6] = [
        Self::Grouped,
        Self::Coop,
        Self::PerRow,
        Self::Q1_0Gemm,
        Self::Scratch,
        Self::Host,
    ];

    fn counter(self) -> &'static AtomicU64 {
        match self {
            DequantMatmulRoute::Grouped => &ROUTE_GROUPED,
            DequantMatmulRoute::Coop => &ROUTE_COOP,
            DequantMatmulRoute::PerRow => &ROUTE_PER_ROW,
            DequantMatmulRoute::Q1_0Gemm => &ROUTE_Q1_0_GEMM,
            DequantMatmulRoute::Scratch => &ROUTE_SCRATCH,
            DequantMatmulRoute::Host => &ROUTE_HOST,
        }
    }

    fn defers_host_read(self) -> bool {
        match self {
            DequantMatmulRoute::Grouped
            | DequantMatmulRoute::Coop
            | DequantMatmulRoute::PerRow
            | DequantMatmulRoute::Q1_0Gemm
            | DequantMatmulRoute::Scratch => false,
            // The `gguf_host` fallback of `Step::DequantMatmulGguf`, a `step_runs_on_host` step: it drains,
            // reads, computes and writes back inside its own step.
            DequantMatmulRoute::Host => false,
        }
    }
}

/// Whether **any** packed multiply this backend can run reads an operand after its own step, i.e.
/// the hazard pinned by [`mahbot_rlx_compile::memory::MemoryPlanOptions::dequant_host_fallback`].
/// Metal needs the pin, since `flush_deferred_host` defers its dequant flush.
pub fn dequant_route_defers_host_read() -> bool {
    DequantMatmulRoute::ALL.iter().any(|r| r.defers_host_read())
}

pub fn route_counts() -> DequantMatmulRoutes {
    let n = |r: DequantMatmulRoute| r.counter().load(Ordering::Relaxed);
    DequantMatmulRoutes {
        grouped: n(DequantMatmulRoute::Grouped),
        coop: n(DequantMatmulRoute::Coop),
        per_row: n(DequantMatmulRoute::PerRow),
        q1_0_gemm: n(DequantMatmulRoute::Q1_0Gemm),
        scratch: n(DequantMatmulRoute::Scratch),
        host: n(DequantMatmulRoute::Host),
    }
}

pub fn reset_route_counts() {
    for r in DequantMatmulRoute::ALL {
        r.counter().store(0, Ordering::Relaxed);
    }
}

pub(crate) fn note_route(route: DequantMatmulRoute) {
    route.counter().fetch_add(1, Ordering::Relaxed);
}

static COOP_TAIL_DISPATCHES: AtomicU64 = AtomicU64::new(0);

pub fn coop_tail_dispatches() -> u64 {
    COOP_TAIL_DISPATCHES.load(Ordering::Relaxed)
}

pub fn reset_coop_tail_dispatches() {
    COOP_TAIL_DISPATCHES.store(0, Ordering::Relaxed);
}

fn note_coop_tail() {
    COOP_TAIL_DISPATCHES.fetch_add(1, Ordering::Relaxed);
}

/// Threads one workgroup of a one-row packed multiply runs, per arm: the tiled arm splits a
/// column's contraction over `GEMV_TILED_THREADS` lanes, one lane per 32-element unit of the row (a
/// Q4_K sub-block, or half a Q6_K `ql` span read at both of its nibble sets — see the shader
/// header); the legacy arm gives each of its 64 threads one output column. The shader's declared
/// `@workgroup_size` and the shape the route records must both be these numbers: the device-free
/// `tiled_gemv_geometry_matches_the_shader` below derives the tiled arm's `@workgroup_size` (and
/// its `LANES`/`COLS_PER_WG`) from these constants, `tests/gguf_kernel_scheme_coverage.rs` pins the
/// legacy arm's size and the portable floor, and `tests/gguf_matmul_route.rs` pins the recorded
/// shape.
const GEMV_TILED_THREADS: u32 = 32;
const GEMV_LEGACY_THREADS: u32 = 64;

const GEMV_WIDE_THREADS: u32 = 128;

/// Output columns one workgroup of the one-row **subgroup** arm covers at the 32-wide subgroup this
/// arm was measured on: the floor `gemv_wide_cols_per_wg_at` never goes below, and the value the
/// shader source carries before that figure is spliced over it.
const GEMV_WIDE_COLS_PER_WG: u32 = 4;

pub const GEMV_WIDE_ILP: u32 = 2;

/// Columns a **chunk** needs before the ILP entry is worth its longer per-thread walk. The floor
/// was set on the four-column form the entry first shipped with: paired on the model's own forms,
/// rebuilt with the floor at 4096 and at 1024, the predictor's Q4_K `k = 2048, n = 2048` block read
/// 63.4 → 64.7 GB/s, the Q8_0 `n = 1024` head 52.1 → 54.3 and its `n = 2048` 69.5 → 70.9 — the ILP
/// form's one input read shared across its column group, against one each.
pub const GEMV_ILP_MIN_COLS: usize = 1024;

pub const GEMV_ILP_Q6K_MIN_COLS: usize = 2048;

/// Default of `RLX_WGPU_GEMV_WIDE`: the subgroup arm. The knob chooses between the arms a device
/// admits — it cannot force the subgroup arm on a Metal GPU that is not Apple silicon, where
/// [`crate::device::wide_reduction_admitted`] refuses it outright.
const GEMV_WIDE_DEFAULT: bool = true;

const GEMV_TILED_COLS_PER_WG: u32 = 2;

/// Most workgroups one dispatch may have along a dimension — the WebGPU floor
/// (`max_compute_workgroups_per_dimension`), which every backend honours.
const GEMV_MAX_WORKGROUPS: usize = 65535;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemvOneRowShape {
    pub cols_per_workgroup: u32,
    pub threads_per_workgroup: u32,
    pub workgroups: u32,
    /// Which entry of the one-row arm ran, as the id the encoder's arm table assigns it: `0` is never
    /// recorded.
    pub arm: u32,
}

static ONE_ROW_COLS_PER_WG: AtomicU64 = AtomicU64::new(0);
static ONE_ROW_THREADS: AtomicU64 = AtomicU64::new(0);
static ONE_ROW_WORKGROUPS: AtomicU64 = AtomicU64::new(0);
static ONE_ROW_ARM: AtomicU64 = AtomicU64::new(0);

pub fn gemv_one_row_shape() -> Option<GemvOneRowShape> {
    let threads = ONE_ROW_THREADS.load(Ordering::Relaxed);
    if threads == 0 {
        return None;
    }
    Some(GemvOneRowShape {
        cols_per_workgroup: ONE_ROW_COLS_PER_WG.load(Ordering::Relaxed) as u32,
        threads_per_workgroup: threads as u32,
        workgroups: ONE_ROW_WORKGROUPS.load(Ordering::Relaxed) as u32,
        arm: ONE_ROW_ARM.load(Ordering::Relaxed) as u32,
    })
}

pub fn reset_gemv_one_row_shape() {
    ONE_ROW_COLS_PER_WG.store(0, Ordering::Relaxed);
    ONE_ROW_THREADS.store(0, Ordering::Relaxed);
    ONE_ROW_WORKGROUPS.store(0, Ordering::Relaxed);
    ONE_ROW_ARM.store(0, Ordering::Relaxed);
}

fn note_gemv_one_row_shape(
    cols_per_workgroup: u32,
    threads_per_workgroup: u32,
    workgroups: u32,
    arm: u32,
) {
    ONE_ROW_COLS_PER_WG.store(cols_per_workgroup as u64, Ordering::Relaxed);
    ONE_ROW_THREADS.store(threads_per_workgroup as u64, Ordering::Relaxed);
    ONE_ROW_WORKGROUPS.store(workgroups as u64, Ordering::Relaxed);
    ONE_ROW_ARM.store(u64::from(arm), Ordering::Relaxed);
}

/// Scheme ids the WGSL `dequant_gguf` kernel actually has a branch for. Every registered scheme is
/// branched today, so this currently never diverts — it is the seam that keeps the *next*
/// unbranched scheme correct.
pub fn kernel_supports_scheme(scheme_id: u32) -> bool {
    matches!(scheme_id, 0..=31)
}

pub fn dequant_gguf_scratch_bytes(graph: &Graph) -> usize {
    let mut max = 0usize;
    for node in graph.nodes() {
        if let Op::DequantMatMul { scheme } = &node.op
            && scheme.is_gguf()
        {
            let n = node.shape.dim(node.shape.rank() - 1).unwrap_static();
            let total = node.shape.num_elements().unwrap();
            let m = total / n.max(1);
            if gemv_supports_scheme(crate::gguf_host::gguf_scheme_id(*scheme)) {
                continue;
            }
            let x_total = graph.node(node.inputs[0]).shape.num_elements().unwrap();
            let k = x_total / m.max(1);
            max = max.max(k * n * std::mem::size_of::<f32>());
        }
        if let Op::DequantGroupedMatMul { scheme: _ } = &node.op {
            let in_shape = &graph.node(node.inputs[0]).shape;
            let m = in_shape.dim(in_shape.rank() - 2).unwrap_static();
            let k = in_shape.dim(in_shape.rank() - 1).unwrap_static();
            let n = node.shape.dim(node.shape.rank() - 1).unwrap_static();
            max = max.max(k * n * 4 + m * k * 4 + m * n * 4);
        }
    }
    max
}

fn slab_bytes_for(scheme: mahbot_rlx_ir::quant::QuantScheme, k: usize, n: usize) -> usize {
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    (k * n) / block_elems * block_bytes
}

/// The schemes the row-grouped GEMM serves, each with the entry point of `dequant_gemm_gguf.wgsl`
/// that carries it and the getter that builds that entry. [`grouped_gemm_kernel`] is this list read
/// with a device and [`grouped_scheme_supported`] is it read without one, so the ladder that admits
/// a multi-row call of a scheme and the encoder that dispatches it cannot drift into admitting a
/// scheme no kernel would run — a drift that would stride the wrong entry point's format rather
/// than fail.
const GROUPED_SCHEMES: [(u32, &str, fn(&wgpu::Device) -> &'static Kernel); 3] = [
    (0, "dequant_gemm_q4k", dequant_gemm_q4k_kernel),
    (2, "dequant_gemm_q6k", dequant_gemm_q6k_kernel),
    (20, "dequant_gemm_q8_0", dequant_gemm_q8_0_kernel),
];

pub fn grouped_scheme_supported(scheme_id: u32) -> bool {
    GROUPED_SCHEMES.iter().any(|(id, _, _)| *id == scheme_id)
}

pub fn grouped_scheme_entry(scheme_id: u32) -> Option<&'static str> {
    GROUPED_SCHEMES
        .iter()
        .find(|(id, _, _)| *id == scheme_id)
        .map(|(_, entry, _)| *entry)
}

pub fn grouped_k_ok(scheme_id: u32, k: usize) -> bool {
    grouped_scheme_supported(scheme_id)
        && k.is_multiple_of(scheme_from_id(scheme_id).gguf_block_size() as usize)
}

fn grouped_gemm_kernel(scheme_id: u32, device: &wgpu::Device) -> Option<&'static Kernel> {
    GROUPED_SCHEMES
        .iter()
        .find(|(id, _, _)| *id == scheme_id)
        .map(|(_, _, kernel)| kernel(device))
}

/// Which multi-row packed-weight GEMM an encode takes. [`Self::Grouped`] is the portable one and
/// the fallback: f32 scalars, one per output row, 8-row tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum GemmTile {
    Grouped,
    Coop,
}

impl GemmTile {
    fn kernel(self, scheme_id: u32, device: &wgpu::Device) -> Option<&'static Kernel> {
        match self {
            GemmTile::Grouped => grouped_gemm_kernel(scheme_id, device),
            GemmTile::Coop => crate::kernels::dequant_gemm_coop_kernel(scheme_id, device),
        }
    }
}

/// The rows one column chunk's output slab holds for this tile: the call's own `m`, except that the
/// cooperative tile writes whole 32-row tiles and so is given a slab of 32 rows below that, of
/// which only its `m` valid ones are copied out. One home because both sides of the route need it:
/// the encoder sizes the slab and the column budget with it, and [`coop_gemm_admits`] asks the
/// column-chunk question at the same rows.
fn slab_row_count(tile: GemmTile, m: usize) -> usize {
    match tile {
        GemmTile::Grouped => m,
        GemmTile::Coop => m.max(crate::kernels::COOP_GEMM_TILE_M as usize),
    }
}

/// Whether the cooperative-matrix tile serves this call — the encoder's own question, asked of the
/// same terms it applies. `tiled_scheme_ok` (block layout, whole packing blocks in `k` — which
/// makes `k % 16 == 0` a consequence rather than a term — a column to write, Q8_0's lever), then at
/// most a third of the rows the whole tiles cover being rounding — the tile's row floor, 22, comes
/// out of that term rather than being stated beside it (`COOP_GEMM_MAX_PAD_DIVISOR`), and the short
/// last tile takes some of that rounding back without changing the term — plus `ncols % 128 == 0`
/// (whole column tiles, which a cooperative store cannot mask) and the whole call in one column
/// chunk (`grouped_dispatch_cols` at `slab_row_count`, both of that rule's budgets), which is also
/// the grid floor [`COOP_MIN_WORKGROUPS`] is read against.
pub fn coop_gemm_admits(
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    device: &wgpu::Device,
) -> bool {
    coop_gemm_admits_for(
        m,
        k,
        n,
        scheme_id,
        device,
        !mahbot_rlx_ir::env::flag("RLX_WGPU_GEMM_COOP_DISABLE"),
    )
}

fn coop_gemm_admits_for(
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    device: &wgpu::Device,
    allow_coop: bool,
) -> bool {
    let tile_m = crate::kernels::COOP_GEMM_TILE_M as usize;
    let tile_n = crate::kernels::COOP_GEMM_TILE_N as usize;
    let rows = m.div_ceil(tile_m) * tile_m;
    let workgroups = n.div_ceil(tile_n) * (rows / tile_m);
    tiled_scheme_ok(scheme_id, k, n)
        && n.is_multiple_of(tile_n)
        && rows - m <= rows / COOP_GEMM_MAX_PAD_DIVISOR
        && workgroups >= COOP_MIN_WORKGROUPS
        && allow_coop
        && GemmTile::Coop.kernel(scheme_id, device).is_some()
        && crate::coop_probe::f16_f32acc_path_ok()
        && grouped_dispatch_cols(device, scheme_id, slab_row_count(GemmTile::Coop, m), k) >= n
}

/// The most rounding a cooperative call may carry: `ceil(m / 32) * 32 - m` must not exceed a third
/// of the rows the whole tiles cover, which puts the tile's row floor at 22 — the shortest call it
/// takes.
const COOP_GEMM_MAX_PAD_DIVISOR: usize = 3;

/// The fewest workgroups a cooperative-tile dispatch must have, from measurement. The 8 and 16 rows
/// are from the take that retired the floor of 8, so they predate the header cache; the 24 and 32
/// rows are the current take: | workgroups | cell | grouped ÷ coop | |---|---|---| | 8 | `q4k o m31
/// k2048 n1024` | 0.55x | | 16 | `q4k o m31 k2048 n2048` | 0.83x | | 24 | `q4k o m95 k2048 n1024` |
/// 1.15x | | 32 | `q4k o m31 k2048 n4096` | 1.22x | So the floor is 24: every product cell at or
/// above it wins, and the two below it (the body's `o` at the 128-frame rung, 16, and a 1
/// 024-column projection at one row tile, 8) lose by more than a fifth.
pub const COOP_MIN_WORKGROUPS: usize = 24;

/// Whether a row-grouped GEMM call's X window begins on a four-element group, which is what that
/// kernel's `vec4` X reads need. The encoder rounds the window offset down to a
/// [`STORAGE_ALIGN`]-aligned base — 256, a multiple of 16 — so `x0 - x_base` is a multiple of 16
/// exactly when `x0` is; this is that gate's one statement, applied by the encoder to the window it
/// resolved and by [`select_path`] to the byte offset it is handed, so a call the ladder admits
/// cannot then be declined for its X window.
fn x_window_vec4_ok(x_byte_off: usize) -> bool {
    x_byte_off.is_multiple_of(16)
}

fn launch_dequant_gguf(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    w_byte_off: usize,
    scratch_byte_off: usize,
    scheme_id: u32,
    num_blocks: usize,
    marks: &mut PassMarks<'_>,
) {
    let dk = dequant_gguf_kernel(device);
    let lut = crate::iq_grid::wgpu_iq_grid_buffer(device, queue);
    let p = DequantGgufParams {
        w_byte_off: w_byte_off as u32,
        dst_f32_off: (scratch_byte_off / 4) as u32,
        scheme_id,
        num_blocks: num_blocks as u32,
    };
    let u = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mahbot-rlx-wgpu dequant_gguf uniform"),
        size: std::mem::size_of::<DequantGgufParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&u, 0, bytemuck::bytes_of(&p));
    let bg = bind_dequant_gguf(device, dk, &arena.buffer, &u, &lut);

    let block = 256u32.min(num_blocks as u32).max(1);
    let grid = num_blocks.div_ceil(block as usize) as u32;

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mahbot-rlx-wgpu dequant_gguf"),
    });
    {
        let mut pass = marks.begin(&mut enc, "mahbot-rlx-wgpu dequant_gguf pass");
        pass.set_pipeline(&dk.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(grid, 1, 1);
    }
    crate::backend::note_device_submit();
    queue.submit(std::iter::once(enc.finish()));
}

fn bind_dequant_gguf(
    device: &wgpu::Device,
    kernel: &Kernel,
    arena: &wgpu::Buffer,
    uniform: &wgpu::Buffer,
    lut: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mahbot-rlx-wgpu dequant_gguf bg"),
        layout: &kernel.bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: arena.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: lut.as_entire_binding(),
            },
        ],
    })
}

fn dispatch_matmul_bt(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    arena: &wgpu::Buffer,
    m: u32,
    k: u32,
    n: u32,
    x_off_f32: u32,
    w_off_f32: u32,
    out_off_f32: u32,
    marks: &mut PassMarks<'_>,
) {
    let mm = matmul_bt_kernel(device);
    let p = MatmulParams {
        m,
        k,
        n,
        a_off: x_off_f32,
        b_off: w_off_f32,
        c_off: out_off_f32,
        batch: 1,
        a_batch_stride: m * k,
        b_batch_stride: 0,
        c_batch_stride: m * n,
        has_bias: 0,
        bias_off: 0,
        act_id: 0xFFFF,
        _pad0: 0,
        c_ld: n,
        _pad2: 0,
    };
    let u = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mahbot-rlx-wgpu gguf matmul_bt uniform"),
        size: std::mem::size_of::<MatmulParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&u, 0, bytemuck::bytes_of(&p));
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mahbot-rlx-wgpu gguf matmul_bt bg"),
        layout: &mm.bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: arena.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: u.as_entire_binding(),
            },
        ],
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mahbot-rlx-wgpu gguf matmul_bt"),
    });
    {
        let mut pass = marks.begin(&mut enc, "mahbot-rlx-wgpu gguf matmul_bt pass");
        pass.set_pipeline(&mm.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(n.div_ceil(32), m.div_ceil(32), 1);
    }
    crate::backend::note_device_submit();
    queue.submit(std::iter::once(enc.finish()));
}

/// Launch the fused ladder for a scheme that has an arm for this call — the windowed GEMV for a
/// one-row K-quant, the row-grouped GEMM for a multi-row K-quant or Q8_0 — and otherwise
/// `dequant_gguf` into arena scratch, then `C = X @ W^T` via matmul_bt. Every arm above runs on the
/// request alone; only the scratch fallback needs the address, so a call that would reach it
/// recomputes on the host instead of writing a dequantized weight over a live slot. `allow_coop`
/// is the executable's compile-time route choice: false refuses the cooperative-matrix arm.
pub fn run_dequant_matmul_gguf_gpu(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    slab: DequantSlab,
    out_byte_off: usize,
    marks: &mut PassMarks<'_>,
    allow_coop: bool,
) {
    let host = || {
        note_route(DequantMatmulRoute::Host);
        crate::gguf_host::run_dequant_matmul_gguf(
            arena,
            device,
            queue,
            m,
            k,
            n,
            scheme_id,
            x_byte_off,
            w_byte_off,
            out_byte_off,
        );
    };
    if arena.is_sharded() || crate::buffer::is_weight_off(w_byte_off) {
        host();
        return;
    }
    if gemv_supports_scheme(scheme_id) {
        run_dequant_matmul_gguf_gemv_rows(
            arena,
            device,
            queue,
            m,
            k,
            n,
            scheme_id,
            x_byte_off,
            w_byte_off,
            out_byte_off,
            marks,
            allow_coop,
        );
        return;
    }
    // A scheme outside the fused entry point's own set — Q8_0 — has no per-row fallback there either,
    // so its multi-row calls take the row-grouped GEMM of the same ladder the fused entry point uses,
    // and this is the entry point that owns the recompute of one the batch boundary joined and that
    // entry point's encode refused. A call the arm declines (a `k` off the scheme's own blocks, an X
    // window over the binding limit or not four-element addressable, an adapter limit, its bisect
    // lever) falls through to the scratch slab below — this scheme's route for the single rows its
    // tiled arm's own block and window gates keep out, and at every shape its grouped arm refuses.
    if m > 1 && grouped_gemm_kernel(scheme_id, device).is_some() {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mahbot-rlx-wgpu dequant_gguf grouped"),
        });
        if encode_dequant_matmul_gguf_into(
            arena,
            device,
            queue,
            &mut enc,
            m,
            k,
            n,
            scheme_id,
            x_byte_off,
            w_byte_off,
            out_byte_off,
            marks,
            allow_coop,
        ) {
            crate::backend::note_device_submit();
            queue.submit(std::iter::once(enc.finish()));
            return;
        }
    }

    if !kernel_supports_scheme(scheme_id) {
        host();
        return;
    }

    // The slab is this entry point's fallback, not a statement of the route, so the arms above run
    // without one; here it is the address or nothing.
    let DequantSlab::At(scratch_byte_off) = slab else {
        host();
        return;
    };
    let scratch_byte_off = scratch_byte_off.get();
    note_route(DequantMatmulRoute::Scratch);
    let scheme = scheme_from_id(scheme_id);
    let block_elems = scheme.gguf_block_size() as usize;
    let num_blocks = (k * n) / block_elems.max(1);

    launch_dequant_gguf(
        arena,
        device,
        queue,
        w_byte_off,
        scratch_byte_off,
        scheme_id,
        num_blocks,
        marks,
    );

    dispatch_matmul_bt(
        device,
        queue,
        &arena.buffer,
        m as u32,
        k as u32,
        n as u32,
        (x_byte_off / 4) as u32,
        (scratch_byte_off / 4) as u32,
        (out_byte_off / 4) as u32,
        marks,
    );
}

const STORAGE_ALIGN: u64 = 256;

/// Reused GEMM/GEMV output slabs — creating a fresh buffer per matmul was a large fraction of
/// Bonsai-27B prefill time (hundreds of allocs/frame). Safe across dispatches in one encoder
/// because each multiply is followed by the slab → arena move (`encode_out_slab_copy`) before the
/// next write, and dispatches execute in recording order.
struct OutPool(wgpu::Buffer, u64);

static OUT_POOL_BYTES: AtomicU64 = AtomicU64::new(0);

/// Bumped every time the pooled slab is recreated. A cached bind group holds the buffer it was
/// built against alive, so the setup caches read this to drop the entries a growth superseded —
/// otherwise a run that grew the pool would keep every generation of it.
static OUT_POOL_GEN: AtomicU64 = AtomicU64::new(0);

fn pooled_out_gen() -> u64 {
    OUT_POOL_GEN.load(Ordering::Relaxed)
}

/// Device bytes resident in the pooled GEMM/GEMV output slab (0 until the first burst of bundled
/// multiplies). Grows to the largest slab requested; never released, like the rest of the backend's
/// process-global scratch.
pub fn pooled_out_buf_bytes() -> u64 {
    OUT_POOL_BYTES.load(Ordering::Relaxed)
}

fn with_pooled_out_buf<R>(
    device: &wgpu::Device,
    need_bytes: u64,
    f: impl FnOnce(&wgpu::Buffer) -> R,
) -> R {
    use std::sync::Mutex;
    static POOL: Mutex<Option<OutPool>> = Mutex::new(None);
    let need = need_bytes.max(16).div_ceil(16) * 16;
    let mut slot = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let recreate = match slot.as_ref() {
        Some(OutPool(_, cap)) => *cap < need,
        None => true,
    };
    if recreate {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mahbot-rlx-wgpu dequant_gemm/gemv out pool"),
            size: need,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        *slot = Some(OutPool(buf, need));
        OUT_POOL_BYTES.store(need, Ordering::Relaxed);
        OUT_POOL_GEN.fetch_add(1, Ordering::Relaxed);
    }
    let OutPool(buf, _) = slot.as_ref().expect("out pool");
    f(buf)
}

/// Record one `out_buf → arena` move into `pass`. The output slab and the arena are different
/// buffers, so this cannot be the arena-only `copy.wgsl` move, and — because it must ride the pass
/// a packed multiply was joined into — it cannot be a `copy_buffer_to_buffer` blit either: a blit
/// is not a compute dispatch, so recording one ends the pass.
fn encode_out_slab_copy(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pass: &mut wgpu::ComputePass<'_>,
    out_buf: &wgpu::Buffer,
    src_byte_off: u64,
    dst_byte_off: usize,
    elems: u32,
) {
    if elems == 0 {
        return;
    }
    let dst0 = dst_byte_off as u64;
    let dst_base = (dst0 / STORAGE_ALIGN) * STORAGE_ALIGN;
    let (dst_buf, dst_local) = arena.resolve_act(dst_base as usize);
    let dst_need = dst0 + elems as u64 * 4 - dst_base;
    let dst_size =
        (dst_need.div_ceil(16) * 16).min(dst_buf.size().saturating_sub(dst_local as u64));
    // The old blit this replaces failed validation when the destination slot straddled a shard; keep
    // that refusal explicit rather than binding a short window and writing half the output.
    assert!(
        dst_size >= dst_need,
        "mahbot-rlx-wgpu: packed multiply's output copy runs past the end of its buffer \
         (out_byte_off {dst_byte_off}, {elems} f32, window {dst_size} of {dst_need} B)"
    );

    let src_base = (src_byte_off / STORAGE_ALIGN) * STORAGE_ALIGN;
    let src_need = src_byte_off + elems as u64 * 4 - src_base;
    let src_size = src_need.div_ceil(16) * 16;

    let in_off = ((src_byte_off - src_base) / 4) as u32;
    let out_off = ((dst0 - dst_base) / 4) as u32;
    let vec4 = crate::backend::vec4_move_ok(elems, in_off, out_off);
    let p = CopyFromSlabParams {
        n: elems,
        in_off,
        out_off,
        _p0: 0,
    };
    let u = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mahbot-rlx-wgpu copy_from_slab uniform"),
        size: std::mem::size_of::<CopyFromSlabParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&u, 0, bytemuck::bytes_of(&p));
    let ck = if vec4 {
        copy_from_slab_vec4_kernel(device)
    } else {
        copy_from_slab_kernel(device)
    };
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mahbot-rlx-wgpu copy_from_slab bg"),
        layout: &ck.bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: dst_buf,
                    offset: dst_local as u64,
                    size: wgpu::BufferSize::new(dst_size),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: out_buf,
                    offset: src_base,
                    size: wgpu::BufferSize::new(src_size),
                }),
            },
        ],
    });
    let items = if vec4 { elems.div_ceil(4) } else { elems };
    let (gx, gy, gz) = crate::backend::dispatch_dims(items, crate::backend::MOVE_WORKGROUP);
    pass.set_pipeline(&ck.pipeline);
    pass.set_bind_group(0, &bg, &[]);
    if vec4 {
        crate::backend::note_vec4_move();
    }
    pass.dispatch_workgroups(gx, gy, gz);
}

/// Encode the fused GGUF DequantMatMul ladder into `pass`, the caller's already open compute pass.
/// For a multi-row Q8_0 call, whose per-row loop carries its one row alone, those same declines are
/// the *refusal* below instead, its bisect lever `RLX_WGPU_Q8_0_GEMM_DISABLE` included. `allow_coop`
/// is the executable's compile-time route choice: false refuses the cooperative-matrix arm.
#[allow(clippy::too_many_arguments)]
pub fn encode_dequant_matmul_gguf_into_pass(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pass: &mut wgpu::ComputePass<'_>,
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
    cache: Option<&GemvSetupCache>,
    allow_coop: bool,
) -> bool {
    if m == 0 {
        return true;
    }
    if scheme_id == 24
        && m > 1
        && !mahbot_rlx_ir::env::flag("RLX_WGPU_Q1_0_GEMM_DISABLE")
        && encode_dequant_matmul_gguf_gemm_q1_0(
            arena,
            device,
            queue,
            pass,
            m,
            k,
            n,
            x_byte_off,
            w_byte_off,
            out_byte_off,
        )
    {
        note_route(DequantMatmulRoute::Q1_0Gemm);
        return true;
    }
    // The hardware-matrix-unit arm, above the portable one: same route in the ladder's terms, the
    // arithmetic on the cooperative units instead of f32 scalars. Admitted only where the device
    // builds it and `coop_probe` has established its operand convention, so the grouped arm below
    // stays the fallback everywhere else. `allow_coop` is the executable's compile-time route
    // choice (defaulting to `RLX_WGPU_GEMM_COOP_DISABLE` being unset).
    if coop_gemm_admits_for(m, k, n, scheme_id, device, allow_coop)
        && encode_dequant_matmul_gguf_gemm_tiled(
            arena,
            device,
            queue,
            pass,
            m,
            k,
            n,
            scheme_id,
            x_byte_off,
            w_byte_off,
            out_byte_off,
            GemmTile::Coop,
            cache,
        )
    {
        note_route(DequantMatmulRoute::Coop);
        return true;
    }
    // Batched, any scheme this kernel set covers: one row-grouped GEMM per weight tile, instead of the
    // per-row loop below re-streaming the whole packed weight per row. Falling back is driven by what
    // can be *encoded* (X window), never by the weight window merely exceeding the binding limit —
    // that case is N-chunked inside.
    if m > 1
        && encode_dequant_matmul_gguf_gemm_tiled(
            arena,
            device,
            queue,
            pass,
            m,
            k,
            n,
            scheme_id,
            x_byte_off,
            w_byte_off,
            out_byte_off,
            GemmTile::Grouped,
            cache,
        )
    {
        note_route(DequantMatmulRoute::Grouped);
        return true;
    }
    // No arm for this scheme in this ladder above one row: the loop below carries the fused arms'
    // schemes, and one outside them is the caller's fallback (Q8_0's is the scratch slab), not a
    // per-row pass of a kernel that has no branch for it — except the tiled kernel's own single-row
    // case.
    if !gemv_supports_scheme(scheme_id) && !one_row_arm_ok(scheme_id, m, k) {
        return false;
    }
    for row in 0..m {
        encode_dequant_matmul_gguf_gemv_one(
            arena,
            device,
            queue,
            pass,
            k,
            n,
            scheme_id,
            x_byte_off + row * k * 4,
            w_byte_off,
            out_byte_off + row * n * 4,
            cache,
        );
    }
    note_route(DequantMatmulRoute::PerRow);
    true
}

/// Encode the fused GGUF DequantMatMul ladder into `enc`, opening one compute pass. `allow_coop`
/// is the executable's compile-time route choice: false refuses the cooperative-matrix arm.
#[allow(clippy::too_many_arguments)]
pub fn encode_dequant_matmul_gguf_into(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    enc: &mut wgpu::CommandEncoder,
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
    marks: &mut PassMarks<'_>,
    allow_coop: bool,
) -> bool {
    let mut pass = marks.begin(enc, "mahbot-rlx-wgpu dequant_matmul_gguf pass");
    encode_dequant_matmul_gguf_into_pass(
        arena,
        device,
        queue,
        &mut pass,
        m,
        k,
        n,
        scheme_id,
        x_byte_off,
        w_byte_off,
        out_byte_off,
        None,
        allow_coop,
    )
}

/// Fused decode/prefill path: `Y[m,n] = X[m,k] @ W^T` with packed GGUF `W`. * Q4_K / Q6_K / Q8_0 +
/// `m > 1` → row-grouped tiled GEMM — one pass over each packed weight tile per group of 8 rows
/// (unless X spans shards); on a split chunk the Q4_K block headers are read twice, the quant bytes
/// still once. * Q1_0 + `m > 1` → tiled GEMM (Metal `q1_0_mm_f32` parity) — one dispatch, unless
/// `RLX_WGPU_Q1_0_GEMM_DISABLE=1` or X spans shards. * Otherwise → per-row GEMV, encoded into one
/// command buffer and submitted here — except the calls
/// [`DequantMatmulPath::is_provably_device_only`] admits (one row of a tiled scheme, and the
/// row-grouped GEMM above it for a tiled or a Q8_0 one), which the run may encode into the caller's
/// enclosing batch instead of letting this entry point submit them. `allow_coop` is the
/// executable's compile-time route choice: false refuses the cooperative-matrix arm.
#[allow(clippy::too_many_arguments)]
pub fn run_dequant_matmul_gguf_gemv_rows(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
    marks: &mut PassMarks<'_>,
    allow_coop: bool,
) -> bool {
    if !gemv_one_row_device_ok(scheme_id, x_byte_off, k * 4) {
        note_route(DequantMatmulRoute::Host);
        crate::gguf_host::run_dequant_matmul_gguf(
            arena,
            device,
            queue,
            m,
            k,
            n,
            scheme_id,
            x_byte_off,
            w_byte_off,
            out_byte_off,
        );
        return true;
    }
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mahbot-rlx-wgpu dequant_gguf rows"),
    });
    if !encode_dequant_matmul_gguf_into(
        arena,
        device,
        queue,
        &mut enc,
        m,
        k,
        n,
        scheme_id,
        x_byte_off,
        w_byte_off,
        out_byte_off,
        marks,
        allow_coop,
    ) {
        return false;
    }
    crate::backend::note_device_submit();
    queue.submit(std::iter::once(enc.finish()));
    true
}

#[allow(clippy::too_many_arguments)]
fn encode_dequant_matmul_gguf_gemm_q1_0(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pass: &mut wgpu::ComputePass<'_>,
    m: usize,
    k: usize,
    n: usize,
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
) -> bool {
    debug_assert!(k.is_multiple_of(128), "Q1_0 GEMM requires k % 128 == 0");
    let block_elems = 128usize;
    let block_bytes = 18usize;
    let w_total_bytes = (k * n) / block_elems * block_bytes;

    let x0 = x_byte_off as u64;
    let x_bytes = (m * k * 4) as u64;
    let x_base = (x0 / STORAGE_ALIGN) * STORAGE_ALIGN;
    let (x_buf, x_local) = arena.resolve_act(x_base as usize);
    let x_local = x_local as u64;
    let x_need = x0 + x_bytes - x_base;
    let x_size = (x_need.div_ceil(16) * 16).min(x_buf.size().saturating_sub(x_local));
    if x_size < x_need {
        return false; // X spans shards — GEMV-per-row is safe
    }

    let (w_buf, w_raw) = arena.resolve_w(w_byte_off);
    let w_buf_size = w_buf.size();
    let w0 = w_raw as u64;
    let w_base = (w0 / STORAGE_ALIGN) * STORAGE_ALIGN;
    let w_need = w0 + w_total_bytes as u64 - w_base;
    let w_size = (w_need.div_ceil(16) * 16).min(w_buf_size.saturating_sub(w_base));
    if w_size < w_need {
        return false;
    }

    let max_bind = device.limits().max_storage_buffer_binding_size;
    if x_size > max_bind || w_size > max_bind {
        return false;
    }

    let out_elems = m * n;
    let out_bytes = (out_elems * 4) as u64;
    with_pooled_out_buf(device, out_bytes, |out_buf| {
        let p = DequantGemmQ10Params {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            x_f32_off: ((x0 - x_base) / 4) as u32,
            w_byte_off: (w0 - w_base) as u32,
            out_f32_off: 0,
            _p0: 0,
            _p1: 0,
        };
        let dk = dequant_gemm_q1_0_kernel(device);
        let u = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mahbot-rlx-wgpu dequant_gemm_q1_0 uni"),
            size: std::mem::size_of::<DequantGemmQ10Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&u, 0, bytemuck::bytes_of(&p));
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mahbot-rlx-wgpu dequant_gemm_q1_0 bg"),
            layout: &dk.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: x_buf,
                        offset: x_local,
                        size: wgpu::BufferSize::new(x_size),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: u.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: w_buf,
                        offset: w_base,
                        size: wgpu::BufferSize::new(w_size),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        {
            pass.set_pipeline(&dk.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            const TM: u32 = 8;
            pass.dispatch_workgroups((n as u32).div_ceil(64), (m as u32).div_ceil(TM), 1);
        }

        let (dst0, dst0_off) = arena.resolve_act(out_byte_off);
        let row_bytes = (n * 4) as u64;
        let contiguous = (dst0_off as u64) + out_bytes <= dst0.size();
        if contiguous {
            encode_out_slab_copy(
                arena,
                device,
                queue,
                pass,
                out_buf,
                0,
                out_byte_off,
                (m * n) as u32,
            );
        } else {
            for r in 0..m {
                encode_out_slab_copy(
                    arena,
                    device,
                    queue,
                    pass,
                    out_buf,
                    (r as u64) * row_bytes,
                    out_byte_off + r * n * 4,
                    n as u32,
                );
            }
        }
    });
    true
}

/// Binding-size budget for the two windowed paths that chunk around it — the per-row GEMV encoder
/// and the multi-row GEMM: the device's storage-binding limit, lowered to `RLX_WGPU_MAX_BIND_MB`
/// when set — which artificially caps it to exercise the N-chunked window paths on GPUs whose real
/// limit is large (validation/testing). Only a lowering: a value above the device limit must not
/// produce a binding the device rejects outright.
fn gguf_max_bind(device: &wgpu::Device) -> u64 {
    let device_max = device.limits().max_storage_buffer_binding_size;
    mahbot_rlx_ir::env::var("RLX_WGPU_MAX_BIND_MB")
        .and_then(|s| s.parse::<u64>().ok())
        .map(|mb| (mb * 1024 * 1024).min(device_max))
        .unwrap_or(device_max)
}

/// Packed-weight bytes that fit under `max_bind`: leaves room for the window's align-down base
/// slack (under [`STORAGE_ALIGN`]) and its 16-byte round-up.
fn gguf_window_budget(max_bind: u64) -> u64 {
    max_bind.saturating_sub(STORAGE_ALIGN + 16)
}

fn gemv_one_row_cols_per_chunk(row_bytes: u64, max_bind: u64, cols_per_wg: usize) -> usize {
    ((gguf_window_budget(max_bind) / row_bytes.max(1)) as usize)
        .max(1)
        .min(GEMV_MAX_WORKGROUPS * cols_per_wg)
}

pub fn gemv_ilp_cols_per_wg(device: &wgpu::Device, scheme_id: u32) -> Option<u32> {
    gemv_tiled_supports_scheme(scheme_id)
        .then(|| gemv_wide_cols_per_wg(device))
        .flatten()
        .filter(|_| mahbot_rlx_ir::env::flag_or("RLX_WGPU_GEMV_ILP", true))
        .map(|c| c * GEMV_WIDE_ILP)
}

/// Whether the ILP entry serves a chunk of `n_chunk` columns, and at what width: the chunk's floor,
/// a whole number of the entry's workgroups, and neither of those against a narrow Q6_K row (a row
/// whose `k / 32` is two 32-element units a lane), which keeps the one-column entry up to
/// [`GEMV_ILP_Q6K_MIN_COLS`]. `scheme_from_id` must know `scheme_id`, which every one-row call's
/// does.
pub fn gemv_ilp_serves_chunk(
    ilp_cols: Option<u32>,
    sg: Option<u32>,
    scheme_id: u32,
    k: usize,
    n_chunk: usize,
) -> Option<u32> {
    let (ilp, sg) = (ilp_cols?, sg?);
    let narrow_q6k = matches!(
        scheme_from_id(scheme_id),
        mahbot_rlx_ir::quant::QuantScheme::GgufQ6K
    ) && k / 32 == 2 * sg as usize;
    let floor = if narrow_q6k {
        GEMV_ILP_Q6K_MIN_COLS
    } else {
        GEMV_ILP_MIN_COLS
    };
    (n_chunk >= floor && n_chunk.is_multiple_of(ilp as usize)).then_some(ilp)
}

pub fn gemv_one_row_chunk_cols(device: &wgpu::Device, scheme_id: u32, k: usize) -> usize {
    chunk_cols(
        gemv_one_row_cols_per_chunk(
            gguf_row_bytes(scheme_id, k),
            gguf_max_bind(device),
            gemv_one_row_cols_per_wg(device, scheme_id) as usize,
        ),
        gemv_ilp_cols_per_wg(device, scheme_id),
    )
}

/// [`gemv_one_row_chunk_cols`]'s rounding, device-free: the largest whole number of ILP workgroups
/// inside `budget`, or `budget` itself when one does not fit — which is the case the narrow entry
/// then serves.
fn chunk_cols(budget: usize, ilp_cols: Option<u32>) -> usize {
    match ilp_cols {
        Some(ic) if budget >= ic as usize => budget / ic as usize * ic as usize,
        _ => budget,
    }
}

fn gemv_one_row_cols_per_wg(device: &wgpu::Device, scheme_id: u32) -> u32 {
    if !gemv_tiled_supports_scheme(scheme_id) {
        return GEMV_LEGACY_THREADS;
    }
    gemv_wide_cols_per_wg(device).unwrap_or(GEMV_TILED_COLS_PER_WG)
}

/// Packed-weight bytes one output row (one column of the weight) occupies at this shape — the
/// per-row stride the encoders chunk by and the shaders index by (`col * nbk * block_bytes`), taken
/// from the scheme's block geometry rather than restated.
pub fn gguf_row_bytes(scheme_id: u32, k: usize) -> u64 {
    let scheme = scheme_from_id(scheme_id);
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    ((k / block_elems.max(1)) * block_bytes) as u64
}

pub fn gemv_one_row_dispatches(
    device: &wgpu::Device,
    scheme_id: u32,
    k: usize,
    n: usize,
) -> Option<usize> {
    if !gemv_tiled_supports_scheme(scheme_id) && !gemv_supports_scheme(scheme_id) {
        return None;
    }
    Some(n.div_ceil(gemv_one_row_chunk_cols(device, scheme_id, k)))
}

/// Largest output slab the grouped path will ask the pool for. The slab exists only to make one
/// dispatch's output bindable, so the binding limit already bounds it — but the pool is
/// process-global and never released, and `m * ncols * 4` at a few thousand rows against a
/// 200k-wide head is gigabytes of scratch the per-row path it replaces never held (that path writes
/// row by row straight into the arena).
const OUT_SLAB_CAP: u64 = 256 << 20;

const GROUPED_THREADS: u32 = 64;

const GROUPED_ROWS: u32 = 8;

pub const GROUPED_STAGE_ELEMS: usize = 256;

/// Columns one workgroup of the row-grouped GEMM covers with the split geometry on — the shader's
/// `COLS`, half of [`GROUPED_THREADS`] because the two halves are its two k-lane groups (the
/// shader's column and lane indexing assumes that pair, and `grouped_geometry_matches_the_shader`
/// pins it).
const GROUPED_SPLIT_COLS: u32 = 32;

/// Workgroups in the **base** geometry's dispatch at or below which the Q4_K entry point runs the
/// split geometry instead. It is a ceiling on the product of the grid's two dimensions rather than
/// on either alone because a narrow `n` starves a dispatch exactly as a small `m` does (m = 100, n
/// = 64 is 13 workgroups);
const GROUPED_SPLIT_MAX_BASE_WORKGROUPS: u32 = 32;

/// The grid one dispatch of the row-grouped GEMM covers in its **base** geometry — `(x, y)`
/// workgroups over a chunk of `n_chunk` columns and `m` rows. `x` is the column axis and `y` the
/// row-group axis, so a launch walks every column chunk of row group 0 before row group 1 and the
/// `m / 8` groups that share a weight slice never read it from the same cache line.
pub fn grouped_base_geometry(m: usize, n_chunk: usize) -> (u32, u32) {
    (
        n_chunk.div_ceil(GROUPED_THREADS as usize) as u32,
        m.div_ceil(GROUPED_ROWS as usize) as u32,
    )
}

pub fn grouped_chunk_geometry(scheme_id: u32, m: usize, n_chunk: usize) -> (u32, u32, bool) {
    let (bx, by) = grouped_base_geometry(m, n_chunk);
    let split = scheme_id == 0 && bx as u64 * by as u64 <= GROUPED_SPLIT_MAX_BASE_WORKGROUPS as u64;
    if split {
        let x = n_chunk.div_ceil(GROUPED_SPLIT_COLS as usize) as u32;
        (x, by, true)
    } else {
        (bx, by, false)
    }
}

/// Output columns one *dispatch* of the row-grouped GEMM covers from the two budgets that bind it:
/// the bound weight window ([`gguf_window_budget`]) and the whole-bound output slab (`OUT_SLAB_CAP`
/// against the device limit) — `m * ncols * 4`. Three floors, for three different reasons: the
/// trailing `.max(1)` keeps a row wider than the whole budget at one column per chunk, i.e. still
/// progress;
fn grouped_cols_per_chunk(row_bytes: u64, max_bind: u64, m: usize) -> usize {
    let by_bind = gguf_window_budget(max_bind) / row_bytes.max(1);
    let by_out = OUT_SLAB_CAP.min(max_bind).saturating_sub(16) / (m.max(1) as u64 * 4);
    by_bind.min(by_out).max(1) as usize
}

/// The columns one *dispatch* of the row-grouped GEMM covers at this shape, from the device's own
/// binding budget: the weight window and the output slab together (`grouped_cols_per_chunk` above),
/// `m` and the per-row stride in.
pub fn grouped_dispatch_cols(device: &wgpu::Device, scheme_id: u32, m: usize, k: usize) -> usize {
    grouped_cols_per_chunk(gguf_row_bytes(scheme_id, k), gguf_max_bind(device), m)
}

/// The terms both fused tiles require of a call before the encoder encodes either: the scheme's own
/// block layout matching the pair its entry points are written against, a whole number of packing
/// blocks in `k` ([`grouped_k_ok`], the granularity both weight loops read), a column to write, and
/// Q8_0's bisect lever off — which stands down both tiles, since the slab it names is the route
/// that scheme had before them. Whether the scheme has an *entry point* is the caller's own first
/// term ([`GemmTile::kernel`]) rather than one stated here, because each tile has its own set.
fn tiled_scheme_ok(scheme_id: u32, k: usize, n: usize) -> bool {
    // Bisect escape hatch, a lowering only: it puts a Q8_0 call back on the scratch slab, which is
    // this scheme's route before the arms at all and still its route for every shape they decline. The
    // default build takes the arm — obtaining it never needs this switch.
    if scheme_id == 20 && mahbot_rlx_ir::env::flag("RLX_WGPU_Q8_0_GEMM_DISABLE") {
        return false;
    }
    // A whole number of this scheme's own packing blocks: the granularity the weight loop reads, and
    // what the staged tile's barrier pair is written around. Asked through the ladder's own predicate
    // rather than restated, so a call it admits is never declined here for its contraction — and asked
    // first, because it carries the scheme term and is false for an id neither tile has an entry point
    // for, where `scheme_from_id` below would panic.
    if !grouped_k_ok(scheme_id, k) || n == 0 {
        return false;
    }
    // The entries hardcode their scheme's block layout; if one stops matching the pair its entry point
    // is written against, fall back rather than stride the kernel wrongly.
    let scheme = scheme_from_id(scheme_id);
    let block_elems = scheme.gguf_block_size() as usize; // 256 (Q4_K/Q6_K) | 32 (Q8_0)
    let block_bytes = scheme.gguf_block_bytes() as usize; // 144 | 210 | 34
    match scheme_id {
        20 => block_elems == 32 && block_bytes == 34,
        _ => block_elems == 256 && (block_bytes == 144 || block_bytes == 210),
    }
}

/// Fused multi-row GGUF packed-weight GEMM for Q4_K / Q6_K / Q8_0 into `pass` (no submit), in
/// either tile ([`GemmTile`]). [`GemmTile::Grouped`] — the portable one, and the fallback — makes
/// one pass over each packed weight tile per group of `TM = 8` rows, instead of the per-row GEMV's
/// one full pass over the whole weight per row — its Q4_K entry point's split chunk excepted, where
/// the quant bytes still pass once but each block's 16-byte header passes twice (the paragraph
/// below).
#[allow(clippy::too_many_arguments)]
fn encode_dequant_matmul_gguf_gemm_tiled(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pass: &mut wgpu::ComputePass<'_>,
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
    tile: GemmTile,
    cache: Option<&GemvSetupCache>,
) -> bool {
    debug_assert!(
        m > 1,
        "m == 1 goes through encode_dequant_matmul_gguf_gemv_one"
    );
    let Some(dk) = tile.kernel(scheme_id, device) else {
        return false;
    };
    if !tiled_scheme_ok(scheme_id, k, n) {
        return false;
    }
    let row_bytes = gguf_row_bytes(scheme_id, k); // packed weight bytes per column

    // X: all m rows are read through one window, so they must share a shard.
    let x0 = x_byte_off as u64;
    let x_base = (x0 / STORAGE_ALIGN) * STORAGE_ALIGN;
    let (x_buf, x_local) = arena.resolve_act(x_base as usize);
    let x_local = x_local as u64;
    let x_need = x0 + (m * k * 4) as u64 - x_base;
    let x_size = (x_need.div_ceil(16) * 16).min(x_buf.size().saturating_sub(x_local));
    if x_size < x_need {
        return false;
    }

    let max_bind = gguf_max_bind(device);
    if x_size > max_bind {
        return false;
    }
    if !x_window_vec4_ok(x0 as usize) {
        return false;
    }
    let x_vec4_off = ((x0 - x_base) / 16) as u32;

    let slab_rows = slab_row_count(tile, m);
    if (slab_rows as u64) * 4 > max_bind {
        return false; // no column chunk's slab could be bound
    }
    let n_chunk_max = grouped_cols_per_chunk(row_bytes, max_bind, slab_rows).min(n);

    let out_slab = (slab_rows * n_chunk_max * 4) as u64;

    let mut ok = true;
    with_pooled_out_buf(device, out_slab, |out_buf| {
        let out_cap = out_buf.size();
        let mut n0 = 0usize;
        while n0 < n {
            // This chunk's own weight offset — the call's, advanced by the columns already written. It is what
            // the key names, not the call's: a chunk stride that is a whole number of alignments (a Q4_K row
            // is 9 of them at `k % 4096 == 0`) starts every full chunk on the first one's phase, so a
            // call-level offset would let two chunks share one entry.
            let w_chunk = w_byte_off + (n0 as u64 * row_bytes) as usize;
            let (w_buf, w_raw) = arena.resolve_w(w_chunk);
            let w_buf_size = w_buf.size();
            let w0 = w_raw as u64;
            let w_base = (w0 / STORAGE_ALIGN) * STORAGE_ALIGN;
            let n_chunk = (n - n0).min(n_chunk_max).max(1);

            // Q4_K reads the weight as whole words (`read_u32`), so this window's offset has to be a multiple
            // of 4. Q8_0's whole-word reader joins each block's quant words out of the nine words it spans and
            // knows two forms, so a block must start on a word or two bytes into one (`sh` 0 or 16) — every
            // block inside a row is a multiple of the 34-byte stride away from the row's start, so that is
            // this window's offset being even.
            let w_off = w0 - w_base;
            let misaligned = match scheme_id {
                0 => !w_off.is_multiple_of(4),
                20 => !w_off.is_multiple_of(2),
                _ => false,
            };
            if misaligned {
                ok = false;
                return;
            }

            // The window the chunk reads — every packed weight byte it touches. That one quantity is compared
            // against both limits, rather than the 4-byte-rounded binding size below: both limits are
            // multiples of 4 (the binding limit is; so is the weight buffer's end, whose size is rounded up,
            // and so is every packed weight's own byte count, since `write_buffer` rejects an unaligned copy),
            // so the two comparisons agree — and a row size that is not a multiple of 4 (Q6_K rows are 210·B
            // bytes) can never make a window that fits look like one that does not.
            let need = (w0 - w_base) + n_chunk as u64 * row_bytes;
            if need > max_bind.min(w_buf_size.saturating_sub(w_base)) {
                ok = false;
                return;
            }
            let w_size = need.div_ceil(4) * 4;

            let (x_groups, y_groups, split, tail) = match tile {
                GemmTile::Grouped => {
                    let (x, y, split) = grouped_chunk_geometry(scheme_id, m, n_chunk);
                    (x, y, split, false)
                }
                GemmTile::Coop => {
                    let g = crate::kernels::coop_gemm_gguf_grid(m as u32, n_chunk as u32);
                    (
                        g.cols,
                        g.tiles,
                        false,
                        g.tail && !mahbot_rlx_ir::env::flag("RLX_WGPU_GEMM_COOP_TAIL_DISABLE"),
                    )
                }
            };

            let p = DequantGemmGgufParams {
                m: m as u32,
                k: k as u32,
                ncols: n_chunk as u32,
                x_vec4_off,
                w_byte_off: (w0 - w_base) as u32,
                split: split as u32,
                tail_row: if tail { y_groups - 1 } else { u32::MAX },
                _p1: 0,
            };
            let key = gemm_setup_key(
                p,
                tile,
                scheme_id,
                x_byte_off as u64,
                w_chunk as u64,
                x_size,
                w_size,
                out_slab,
                out_cap,
            );
            let pooled = cache.filter(|_| mahbot_rlx_ir::env::flag_or("RLX_WGPU_GEMV_POOL", true));
            if !pooled.is_some_and(|c| c.gemm_dispatch(&key, dk, pass, (x_groups, y_groups))) {
                let u = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("mahbot-rlx-wgpu dequant_gemm_gguf uniform"),
                    size: std::mem::size_of::<DequantGemmGgufParams>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&u, 0, bytemuck::bytes_of(&p));

                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mahbot-rlx-wgpu dequant_gemm_gguf bg"),
                    layout: &dk.bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: x_buf,
                                offset: x_local,
                                size: wgpu::BufferSize::new(x_size),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: u.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: w_buf,
                                offset: w_base,
                                size: wgpu::BufferSize::new(w_size),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: out_buf,
                                offset: 0,
                                size: wgpu::BufferSize::new(out_slab),
                            }),
                        },
                    ],
                });

                pass.set_pipeline(&dk.pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(x_groups, y_groups, 1);
                if let Some(cache) = pooled {
                    cache.gemm_insert(key, u, bg);
                }
            }
            if tail {
                note_coop_tail();
            }

            let (dst0, dst0_off) = arena.resolve_act(out_byte_off);
            if n_chunk == n && dst0_off as u64 + (m * n * 4) as u64 <= dst0.size() {
                encode_out_slab_copy(
                    arena,
                    device,
                    queue,
                    pass,
                    out_buf,
                    0,
                    out_byte_off,
                    (m * n) as u32,
                );
            } else {
                for r in 0..m {
                    encode_out_slab_copy(
                        arena,
                        device,
                        queue,
                        pass,
                        out_buf,
                        (r * n_chunk * 4) as u64,
                        out_byte_off + r * n * 4 + n0 * 4,
                        n_chunk as u32,
                    );
                }
            }
            n0 += n_chunk;
        }
    });
    ok
}

/// Fused decode GEMV: `x`, `weight` and `y` are 256 B-aligned **windows of the buffer each lives
/// in** — `x` and `y` of the arena, `weight` of the arena or of the separate weight buffer when the
/// plan parks it there — all declared read_write for the dispatch: the one-row arm stores the row
/// straight into the output node's own window (`gemv_in_place_out_window`).
#[allow(clippy::too_many_arguments)]
pub fn run_dequant_matmul_gguf_gemv(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
    marks: &mut PassMarks<'_>,
) {
    let handled = run_dequant_matmul_gguf_gemv_rows(
        arena,
        device,
        queue,
        1,
        k,
        n,
        scheme_id,
        x_byte_off,
        w_byte_off,
        out_byte_off,
        marks,
        !mahbot_rlx_ir::env::flag("RLX_WGPU_GEMM_COOP_DISABLE"),
    );
    debug_assert!(
        handled,
        "the caller guarantees a scheme this ladder carries"
    );
}

/// The arena window a one-row multiply can store its whole output row through, when the row
/// resolves to one window: the buffer holding the row's [`STORAGE_ALIGN`]-aligned base, that base's
/// byte offset in it, the window's size, and the row's f32 index within that window.
#[derive(Clone, Copy)]
struct GemvOutWindow<'a> {
    buf: &'a wgpu::Buffer,
    off: u64,
    size: u64,
    f32_base: u32,
}

/// Whether a row's byte offset can be stored through an arena window at all: f32 aligned, so an f32
/// index exists for it.
fn gemv_in_place_out_ok(out_byte_off: usize) -> bool {
    out_byte_off.is_multiple_of(4)
}

/// A byte count as `BufferBinding` covers it: rounded up to 16. Every window the one-row arm binds
/// goes through this one spelling, so the window the kernel writes and the window the alias guard
/// compares cannot disagree — a row whose stride is not a multiple of 16 (Q6_K's 210 bytes) would
/// otherwise reach into a window the comparison called clear.
fn round16(bytes: u64) -> u64 {
    bytes.div_ceil(16) * 16
}

/// A window inside one buffer, as the binding covers it: from `local` to the 16-byte-rounded end,
/// clamped to the buffer. `raw_end` is where the operand itself ends; the step to the bound end is
/// [`round16`]'s, and the alias guard must measure the bound window, not the raw one.
fn bound_window(local: u64, raw_end: u64, buf_size: u64) -> (u64, u64) {
    (local, round16(raw_end).min(buf_size))
}

/// The weight binding's size for one chunk of the one-row multiply's rows, relative to the window's
/// own base: The reach is at most two bytes past that end: every arm's last access includes the
/// last block's last byte, and under the 34-, 210- and 18-byte strides a 4-aligned block start — an
/// even block index — leaves that byte one past a word boundary, so the word that holds it ends two
/// bytes later.
fn gemv_weight_window(w0: u64, chunk_bytes: u64, w_base: u64, w_buf_size: u64) -> u64 {
    let need = round16(w0 + chunk_bytes - w_base);
    let avail = w_buf_size.saturating_sub(w_base);
    assert!(
        need <= avail,
        "mahbot-rlx-wgpu gguf gemv: the weight window's 16-byte round-up needs {need} B from \
         base {w_base}, but the {w_buf_size}-byte weight buffer has {avail} — the \
         one-row multiply reads its packed blocks as 16-byte legs, so that buffer (and \
         each of its shards) must end on a 16-byte multiple"
    );
    need
}

fn windows_overlap(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// The window one output row's slot resolves to inside its buffer: the row's byte offset rounded
/// **down** to [`STORAGE_ALIGN`] (a storage binding's offset must be a multiple of it) and the
/// 16-byte-rounded length that covers the row from there. Shared with [`gemv_in_place_out_window`],
/// and pinned by `a_row_inside_a_storage_block_brings_the_slot_below_it_into_the_window`, because a
/// dropped round-up or a base that did not round down would silently shrink the window the alias
/// check below measures.
fn in_place_out_span(out_byte_off: usize, n: usize) -> (u64, u64) {
    let out0 = out_byte_off as u64;
    let base = (out0 / STORAGE_ALIGN) * STORAGE_ALIGN;
    (base, round16(out0 + n as u64 * 4 - base))
}

fn in_place_window_clear(out: (u64, u64), x: Option<(u64, u64)>, w: Option<(u64, u64)>) -> bool {
    // Every pair: the output against both operands, and the two operands against each other — all
    // three bindings are writable, so each pair must be disjoint.
    [x, w]
        .into_iter()
        .flatten()
        .all(|other| !windows_overlap(out, other))
        && match (x, w) {
            (Some(a), Some(b)) => !windows_overlap(a, b),
            _ => true,
        }
}

/// The window `out_byte_off .. out_byte_off + n * 4` resolves to, or `None` for the pooled slab and
/// its copying dispatch, because the row does not resolve to one buffer/window that holds all `n`
/// outputs: a sharded arena splits the logical arena across physical buffers, a row crossing a
/// shard boundary (or a truncated window) would not hold every output, and a row whose byte offset
/// is not f32-aligned has no f32 index for it. The window's base rounds **down** to
/// [`STORAGE_ALIGN`] (a storage binding's offset must be a multiple of it) while the plan aligns
/// slots to 16 bytes, so a row that starts inside a 256-byte block brings the tail of the slot
/// below it into the binding.
fn gemv_in_place_out_window(
    arena: &Arena,
    out_byte_off: usize,
    n: usize,
    x_byte_off: usize,
    k: usize,
    w_byte_off: usize,
    w_row_bytes: u64,
) -> Option<GemvOutWindow<'_>> {
    if arena.is_sharded()
        || !gemv_in_place_out_ok(out_byte_off)
        || !mahbot_rlx_ir::env::flag_or("RLX_WGPU_GEMV_IN_PLACE", true)
    {
        return None;
    }
    let out0 = out_byte_off as u64;
    let (base, need) = in_place_out_span(out_byte_off, n);
    let (buf, local) = arena.resolve_act(base as usize);
    let local = local as u64;
    if need > buf.size().saturating_sub(local) {
        return None;
    }
    let out_range = (local, local + need);
    // X: the row the multiply reads, from its own align-down base to the end of its last element (both
    // windows of one buffer only when the arena is one), as the binding covers it.
    let x0 = x_byte_off as u64;
    let x_base = (x0 / STORAGE_ALIGN) * STORAGE_ALIGN;
    let (x_buf, x_local) = arena.resolve_act(x_base as usize);
    let x_range = std::ptr::eq(x_buf, buf).then(|| {
        bound_window(
            x_local as u64,
            x_local as u64 + (x0 + (k * 4) as u64 - x_base),
            x_buf.size(),
        )
    });
    // The packed weight: every chunk's rows this call reads, from their own align-down base to the
    // last row's end, as those bindings cover it.
    let (w_buf, w_local) = arena.resolve_w(w_byte_off);
    let w_base = (w_local as u64 / STORAGE_ALIGN) * STORAGE_ALIGN;
    let w_range = std::ptr::eq(w_buf, buf).then(|| {
        bound_window(
            w_base,
            w_local as u64 + n as u64 * w_row_bytes,
            w_buf.size(),
        )
    });
    if !in_place_window_clear(out_range, x_range, w_range) {
        return None;
    }
    Some(GemvOutWindow {
        buf,
        off: local,
        size: need,
        f32_base: ((out0 - base) / 4) as u32,
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_dequant_matmul_gguf_gemv_one_into_out(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pass: &mut wgpu::ComputePass<'_>,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    out: GemvOutWindow<'_>,
    cache: Option<&GemvSetupCache>,
) {
    let x0 = x_byte_off as u64;
    let x_base = (x0 / STORAGE_ALIGN) * STORAGE_ALIGN;
    let (x_buf, x_local) = arena.resolve_act(x_base as usize);
    let x_local = x_local as u64;
    let x_size = round16(x0 + (k * 4) as u64 - x_base).min(x_buf.size().saturating_sub(x_local));

    let (w_buf, w_raw) = arena.resolve_w(w_byte_off);
    let w_buf_size = w_buf.size();
    let w0_all = w_raw as u64;

    let row_bytes = gguf_row_bytes(scheme_id, k);

    let max_bind = gguf_max_bind(device);
    assert!(
        x_size <= max_bind,
        "mahbot-rlx-wgpu gguf gemv: x window {x_size} > max_bind {max_bind}"
    );
    // Three arms, one route: the subgroup arm gives each whole subgroup one output column (as many
    // columns to a workgroup as it has subgroups, and four where it has fewer — the probed width's
    // figure, walked by subgroup stride) and reduces inside it — or `WIDE_ILP` columns a subgroup, one
    // accumulator each; the tiled arm gives each workgroup `GEMV_TILED_COLS_PER_WG` output columns and
    // splits each column's contraction over its threads; the original gives one thread per column, 64
    // columns to a workgroup. Which one ran is recorded — see [`gemv_one_row_shape`] — and
    // `RLX_WGPU_GEMV_WIDE=0|shared` refuses the subgroup arm so the workgroup-memory one is exercised
    // where subgroups are present.
    let tiled = gemv_tiled_supports_scheme(scheme_id);
    let wide_cols = tiled.then(|| gemv_wide_cols_per_wg(device)).flatten();
    let ilp_cols = gemv_ilp_cols_per_wg(device, scheme_id);
    let sg = gemv_subgroup_width(device);
    let cols_per_chunk = gemv_one_row_chunk_cols(device, scheme_id, k);

    let mut n0 = 0usize;
    while n0 < n {
        let n_chunk = (n - n0).min(cols_per_chunk);
        // The floors and the divisibility are the *chunk's* terms: the entry's longer per-thread walk only
        // pays on a chunk wide enough to hide it, and the form stores `GEMV_WIDE_ILP` columns per subgroup
        // with no tail, so a chunk that is not a whole number of its workgroups keeps the
        // one-column-per-subgroup entry.
        let ilp = gemv_ilp_serves_chunk(ilp_cols, sg, scheme_id, k, n_chunk);
        // One table for all of them: the arm's kernel, the geometry it runs and the arm's identity — which
        // keys the setup cache and is what [`gemv_one_row_shape`] records — are chosen together, so a
        // further arm cannot desync the dispatch grid, the entry it dispatches or a bind group reused from
        // the other arm's layout. The pair entry is chosen inside the wide arm because `ilp` is derived
        // from `wide_cols`: it cannot be admitted without the arm whose figure its shader is built with.
        let (dk, cols_wg, threads_wg, workgroups, arm) = match wide_cols {
            Some(cols) => match ilp {
                Some(ic) => (
                    dequant_gemv_gguf_wide_ilp_kernel(device, cols),
                    ic,
                    GEMV_WIDE_THREADS,
                    (n_chunk / ic as usize) as u32,
                    1,
                ),
                // Each of the workgroup's columns reduced by one whole subgroup, the columns walked by subgroup
                // stride; the last workgroup rounds up and its off-the-end column breaks the walk before
                // `subgroupAdd`.
                None => (
                    dequant_gemv_gguf_wide_kernel(device, cols),
                    cols,
                    GEMV_WIDE_THREADS,
                    (n_chunk as u32).div_ceil(cols),
                    2,
                ),
            },
            None if tiled => (
                dequant_gemv_gguf_tiled_kernel(device),
                GEMV_TILED_COLS_PER_WG,
                GEMV_TILED_THREADS,
                (n_chunk as u32).div_ceil(GEMV_TILED_COLS_PER_WG),
                3,
            ),
            None => (
                dequant_gemv_gguf_kernel(device),
                GEMV_LEGACY_THREADS,
                GEMV_LEGACY_THREADS,
                (n_chunk as u32).div_ceil(GEMV_LEGACY_THREADS),
                4,
            ),
        };
        let w0 = w0_all + n0 as u64 * row_bytes;
        let w_base = (w0 / STORAGE_ALIGN) * STORAGE_ALIGN;
        let chunk_bytes = n_chunk as u64 * row_bytes;
        let w_size = gemv_weight_window(w0, chunk_bytes, w_base, w_buf_size);
        debug_assert!(
            w_size <= max_bind,
            "mahbot-rlx-wgpu gguf gemv chunk window {w_size} > max_bind {max_bind}"
        );

        let p = DequantGemvGgufParams {
            k: k as u32,
            n: n_chunk as u32,
            scheme_id,
            x_f32_off: ((x0 - x_base) / 4) as u32,
            w_byte_off: (w0 - w_base) as u32,
            out_f32_off: out.f32_base + n0 as u32,
            _p0: 0,
            _p1: 0,
        };

        let key = gemv_setup_key(
            p,
            arm,
            (x_local, x_size),
            (w_base, w_size),
            (out.off, out.size),
        );
        let pooled = cache.filter(|_| mahbot_rlx_ir::env::flag_or("RLX_WGPU_GEMV_POOL", true));
        if let Some(cache) = pooled {
            if cache.gemv_dispatch(&key, dk, pass, cols_wg, threads_wg, workgroups) {
                n0 += n_chunk;
                continue;
            }
        }
        let u = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mahbot-rlx-wgpu dequant_gemv_gguf uniform"),
            size: std::mem::size_of::<DequantGemvGgufParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&u, 0, bytemuck::bytes_of(&p));
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mahbot-rlx-wgpu dequant_gemv_gguf bg"),
            layout: &dk.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: x_buf,
                        offset: x_local,
                        size: wgpu::BufferSize::new(x_size),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: u.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: w_buf,
                        offset: w_base,
                        size: wgpu::BufferSize::new(w_size),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: out.buf,
                        offset: out.off,
                        size: wgpu::BufferSize::new(out.size),
                    }),
                },
            ],
        });

        {
            pass.set_pipeline(&dk.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            note_gemv_one_row_shape(cols_wg, threads_wg, workgroups, arm);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        if let Some(cache) = pooled {
            cache.gemv_insert(key, u, bg);
        }
        n0 += n_chunk;
    }
}

/// The key of one one-row dispatch: the record, the arm, then X's, the weight's and the output's
/// window. Two calls with one record can still resolve different windows when their align-down
/// bases differ, so the record alone is not a key.
pub type GemvSetupKey = (DequantGemvGgufParams, u32, u64, u64, u64, u64, u64, u64);

fn gemv_setup_key(
    p: DequantGemvGgufParams,
    arm: u32,
    x: (u64, u64),
    w: (u64, u64),
    out: (u64, u64),
) -> GemvSetupKey {
    (p, arm, x.0, x.1, w.0, w.1, out.0, out.1)
}

/// The key of one multi-row dispatch. Only `share_weights_from` swaps a weight buffer at unchanged
/// offsets, and it does so on an executable whose cache is still empty, so the cache never outlives
/// the mapping it was filled against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GemmSetupKey {
    p: DequantGemmGgufParams,
    tile: GemmTile,
    scheme_id: u32,
    x_byte_off: u64,
    w_chunk_off: u64,
    x_size: u64,
    w_size: u64,
    out_slab: u64,
    out_cap: u64,
}

#[allow(clippy::too_many_arguments)]
fn gemm_setup_key(
    p: DequantGemmGgufParams,
    tile: GemmTile,
    scheme_id: u32,
    x_byte_off: u64,
    w_chunk_off: u64,
    x_size: u64,
    w_size: u64,
    out_slab: u64,
    out_cap: u64,
) -> GemmSetupKey {
    GemmSetupKey {
        p,
        tile,
        scheme_id,
        x_byte_off,
        w_chunk_off,
        x_size,
        w_size,
        out_slab,
        out_cap,
    }
}

#[derive(Default)]
pub struct GemvSetupCache {
    slots:
        std::sync::Mutex<std::collections::HashMap<GemvSetupKey, (wgpu::Buffer, wgpu::BindGroup)>>,
    gemm:
        std::sync::Mutex<std::collections::HashMap<GemmSetupKey, (wgpu::Buffer, wgpu::BindGroup)>>,
    pool_gen: std::sync::atomic::AtomicU64,
}

impl GemvSetupCache {
    fn follow_pool(&self) {
        let generation = pooled_out_gen();
        if self
            .pool_gen
            .swap(generation, std::sync::atomic::Ordering::Relaxed)
            != generation
        {
            self.slots.lock().unwrap_or_else(|e| e.into_inner()).clear();
            self.gemm.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    fn gemv_dispatch(
        &self,
        key: &GemvSetupKey,
        kernel: &Kernel,
        pass: &mut wgpu::ComputePass<'_>,
        cols_wg: u32,
        threads_wg: u32,
        workgroups: u32,
    ) -> bool {
        self.follow_pool();
        let slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let Some((_, bg)) = slots.get(key) else {
            return false;
        };
        pass.set_pipeline(&kernel.pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
        note_gemv_one_row_shape(cols_wg, threads_wg, workgroups, key.1);
        true
    }

    fn gemv_insert(&self, key: GemvSetupKey, uniform: wgpu::Buffer, bg: wgpu::BindGroup) {
        self.slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, (uniform, bg));
    }

    fn gemm_dispatch(
        &self,
        key: &GemmSetupKey,
        kernel: &Kernel,
        pass: &mut wgpu::ComputePass<'_>,
        grid: (u32, u32),
    ) -> bool {
        self.follow_pool();
        let gemm = self.gemm.lock().unwrap_or_else(|e| e.into_inner());
        let Some((_, bg)) = gemm.get(key) else {
            return false;
        };
        pass.set_pipeline(&kernel.pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(grid.0, grid.1, 1);
        true
    }

    fn gemm_insert(&self, key: GemmSetupKey, uniform: wgpu::Buffer, bg: wgpu::BindGroup) {
        self.gemm
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, (uniform, bg));
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_dequant_matmul_gguf_gemv_one(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pass: &mut wgpu::ComputePass<'_>,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
    cache: Option<&GemvSetupCache>,
) {
    match gemv_in_place_out_window(
        arena,
        out_byte_off,
        n,
        x_byte_off,
        k,
        w_byte_off,
        gguf_row_bytes(scheme_id, k),
    ) {
        Some(out) => encode_dequant_matmul_gguf_gemv_one_into_out(
            arena, device, queue, pass, k, n, scheme_id, x_byte_off, w_byte_off, out, cache,
        ),
        None => {
            let out_bytes = ((n * 4).max(4) as u64).div_ceil(16) * 16;
            with_pooled_out_buf(device, out_bytes, |out_buf| {
                encode_dequant_matmul_gguf_gemv_one_into_out(
                    arena,
                    device,
                    queue,
                    pass,
                    k,
                    n,
                    scheme_id,
                    x_byte_off,
                    w_byte_off,
                    GemvOutWindow {
                        buf: out_buf,
                        off: 0,
                        size: out_buf.size(),
                        f32_base: 0,
                    },
                    cache,
                );
                encode_out_slab_copy(
                    arena,
                    device,
                    queue,
                    pass,
                    out_buf,
                    0,
                    out_byte_off,
                    n as u32,
                );
            });
        }
    }
}

pub fn run_dequant_grouped_matmul_gguf_gpu(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    idx_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
    marks: &mut PassMarks<'_>,
) {
    if arena.is_sharded() {
        crate::gguf_host::run_dequant_grouped_matmul_gguf(
            arena,
            device,
            queue,
            m,
            k,
            n,
            num_experts,
            scheme_id,
            x_byte_off,
            w_byte_off,
            idx_byte_off,
            out_byte_off,
        );
        return;
    }
    let scheme = scheme_from_id(scheme_id);
    let slab_bytes = slab_bytes_for(scheme, k, n);
    let num_blocks = (k * n) / scheme.gguf_block_size() as usize;

    let x_bytes = arena.read_bytes_range(device, queue, x_byte_off, m * k * 4);
    let x_host: Vec<f32> = x_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let idx_bytes = arena.read_bytes_range(device, queue, idx_byte_off, m * 4);
    let idx_host: Vec<f32> = idx_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let (packed_in, original_pos, offsets) =
        mahbot_rlx_cpu::gguf_matmul::grouped_moe_sort_plan(&x_host, &idx_host, m, k, num_experts);

    let dequant_off = scratch_byte_off;
    let pack_in_off = scratch_byte_off + k * n * 4;
    let pack_out_off = scratch_byte_off + (k * n + m * k) * 4;

    let pack_in_bytes: Vec<u8> = packed_in.iter().flat_map(|v| v.to_le_bytes()).collect();
    arena.write_bytes_range(queue, pack_in_off, &pack_in_bytes);

    for e in 0..num_experts {
        let count = offsets[e + 1] - offsets[e];
        if count == 0 {
            continue;
        }
        let w_off = w_byte_off + e * slab_bytes;
        launch_dequant_gguf(
            arena,
            device,
            queue,
            w_off,
            dequant_off,
            scheme_id,
            num_blocks,
            marks,
        );
        let in_start = offsets[e];
        dispatch_matmul_bt(
            device,
            queue,
            &arena.buffer,
            count as u32,
            k as u32,
            n as u32,
            (pack_in_off / 4 + in_start * k) as u32,
            (dequant_off / 4) as u32,
            (pack_out_off / 4 + in_start * n) as u32,
            marks,
        );
    }

    let pack_out_bytes = arena.read_bytes_range(device, queue, pack_out_off, m * n * 4);
    let packed_out: Vec<f32> = pack_out_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let mut out_host = vec![0f32; m * n];
    mahbot_rlx_cpu::gguf_matmul::grouped_moe_unpermute_out(
        &packed_out,
        &original_pos,
        &mut out_host,
        m,
        n,
    );

    let out_bytes: Vec<u8> = out_host.iter().flat_map(|v| v.to_le_bytes()).collect();
    arena.write_bytes_range(queue, out_byte_off, &out_bytes);
}

#[cfg(test)]
mod tests {
    use super::{
        DequantGemmGgufParams, DequantGemvGgufParams, GEMV_ILP_MIN_COLS, GEMV_TILED_COLS_PER_WG,
        GEMV_TILED_THREADS, GEMV_WIDE_COLS_PER_WG, GEMV_WIDE_ILP, GEMV_WIDE_THREADS, GROUPED_ROWS,
        GROUPED_SPLIT_COLS, GROUPED_STAGE_ELEMS, GROUPED_THREADS, GemmTile, bound_window,
        chunk_cols, gemm_setup_key, gemv_in_place_out_ok, gemv_one_row_cols_per_chunk,
        gemv_setup_key, gemv_weight_window, gemv_wide_cols_per_wg_at, gemv_wide_cols_per_wg_for,
        gemv_wide_enabled, gguf_row_bytes, grouped_chunk_geometry, grouped_cols_per_chunk,
        in_place_out_span, in_place_window_clear, round16, windows_overlap,
    };

    #[test]
    fn the_setup_key_carries_the_arm_and_every_window() {
        let p = DequantGemvGgufParams {
            k: 1024,
            n: 1024,
            scheme_id: 20,
            x_f32_off: 0,
            w_byte_off: 0,
            out_f32_off: 0,
            _p0: 0,
            _p1: 0,
        };
        let (x, w, out) = ((0, 4112), (0, 1_114_112), (0, 4096));
        let base = gemv_setup_key(p, 2, x, w, out);
        for (what, other) in [
            ("the arm", gemv_setup_key(p, 1, x, w, out)),
            ("the record", {
                let mut q = p;
                q.n = 2048;
                gemv_setup_key(q, 2, x, w, out)
            }),
            ("x's base", gemv_setup_key(p, 2, (256, 4112), w, out)),
            ("x's size", gemv_setup_key(p, 2, (0, 4128), w, out)),
            (
                "the weight's base",
                gemv_setup_key(p, 2, x, (256, 1_114_112), out),
            ),
            (
                "the weight's size",
                gemv_setup_key(p, 2, x, (0, 1_114_096), out),
            ),
            ("the output's base", gemv_setup_key(p, 2, x, w, (16, 4096))),
            ("the output's size", gemv_setup_key(p, 2, x, w, (0, 8192))),
        ] {
            assert_ne!(base, other, "{what} must distinguish two dispatches");
        }
    }

    #[test]
    fn the_gemm_setup_key_carries_the_tile_the_scheme_and_every_window() {
        let p = DequantGemmGgufParams {
            m: 4,
            k: 4096,
            ncols: 908,
            x_vec4_off: 0,
            w_byte_off: 0,
            split: 0,
            tail_row: u32::MAX,
            _p1: 0,
        };
        let key = |tile, scheme_id, x, w, xs, ws, slab, cap| {
            gemm_setup_key(p, tile, scheme_id, x, w, xs, ws, slab, cap)
        };
        let (x, w) = (0, 0);
        let (xs, ws, slab, cap) = (65_536, 1_046_016, 14_528, 1 << 20);
        let base = key(GemmTile::Coop, 12, x, w, xs, ws, slab, cap);
        for (what, other) in [
            (
                "the tile",
                key(GemmTile::Grouped, 12, x, w, xs, ws, slab, cap),
            ),
            (
                "the scheme",
                key(GemmTile::Coop, 14, x, w, xs, ws, slab, cap),
            ),
            ("the record", {
                let mut q = p;
                q.ncols = 2048;
                gemm_setup_key(q, GemmTile::Coop, 12, x, w, xs, ws, slab, cap)
            }),
            (
                "x's offset",
                key(GemmTile::Coop, 12, 256, w, xs, ws, slab, cap),
            ),
            (
                "the weight's chunk offset",
                key(GemmTile::Coop, 12, x, 1_046_016, xs, ws, slab, cap),
            ),
            (
                "x's size",
                key(GemmTile::Coop, 12, x, w, xs + 16, ws, slab, cap),
            ),
            (
                "the weight's size",
                key(GemmTile::Coop, 12, x, w, xs, ws - 16, slab, cap),
            ),
            (
                "the slab",
                key(GemmTile::Coop, 12, x, w, xs, ws, slab + 32, cap),
            ),
            (
                "the pool",
                key(GemmTile::Coop, 12, x, w, xs, ws, slab, cap * 2),
            ),
        ] {
            assert_ne!(base, other, "{what} must distinguish two dispatches");
        }
    }

    #[test]
    fn coop_shader_validates_and_pins_the_geometry() {
        let wgsl = crate::kernels::DEQUANT_GEMM_COOP_GGUF_WGSL;
        let module = naga::front::wgsl::parse_str(wgsl).expect("wgsl parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::SHADER_FLOAT16
                | naga::valid::Capabilities::COOPERATIVE_MATRIX,
        )
        .validate(&module)
        .expect("wgsl validate with f16 and cooperative matrices");
        let names: Vec<&str> = module
            .entry_points
            .iter()
            .map(|e| e.name.as_str())
            .collect();
        for want in [
            "dequant_gemm_coop_q4k",
            "dequant_gemm_coop_q6k",
            "dequant_gemm_coop_q8_0",
        ] {
            assert!(
                names.contains(&want),
                "missing entry point {want}: {names:?}"
            );
        }
        assert_eq!(names.len(), 3, "unexpected extra entry points: {names:?}");
        for want in [
            format!("const TM: u32 = {}u;", crate::kernels::COOP_GEMM_TILE_M),
            format!("const TN: u32 = {}u;", crate::kernels::COOP_GEMM_TILE_N),
            format!("const TK: u32 = {}u;", crate::kernels::COOP_GEMM_TILE_K),
            format!(
                "const TM_TAIL: u32 = {}u;",
                crate::kernels::COOP_GEMM_TAIL_M
            ),
        ] {
            assert!(wgsl.contains(&want), "expected `{want}` in the shader");
        }
        // The four subgroups are the workgroup's own quartering, and `SG_COLS` is
        // what makes each one write its own columns of the tile.
        assert_eq!(
            crate::kernels::COOP_GEMM_TILE_N / 4,
            32,
            "the tile is four 32-wide subgroups, so a subgroup owns TN / 4 columns"
        );
        for entry in &module.entry_points {
            assert_eq!(
                entry.workgroup_size,
                [
                    crate::kernels::COOP_GEMM_TILE_M * crate::kernels::COOP_GEMM_TILE_K / 4,
                    1,
                    1
                ],
                "{}: one invocation per four-element A group",
                entry.name
            );
        }
        use crate::kernels::{CoopGrid, coop_gemm_gguf_grid};
        assert_eq!(
            coop_gemm_gguf_grid(95, 12288),
            CoopGrid {
                cols: 96,
                tiles: 3,
                tail: false
            },
            "95 rows are three 32-row tiles, 12 288 columns 96 column tiles"
        );
        for (m, tiles, tail) in [
            (47u32, 2u32, true),
            (48, 2, true),
            (65, 3, true),
            (111, 4, true),
            (63, 2, false),
        ] {
            let g = coop_gemm_gguf_grid(m, 12288);
            assert_eq!(
                (g.cols, g.tiles, g.tail),
                (96, tiles, tail),
                "m={m}: {tiles} row groups, the last {}",
                if tail { "short" } else { "whole" }
            );
            assert_eq!(
                g.tiles,
                m.div_ceil(32),
                "m={m}: the short last tile replaces a row group rather than adding one"
            );
        }
        let _lever = mahbot_rlx_ir::env::RuntimeOverrides::install(Some((
            "RLX_WGPU_GEMM_COOP_TAIL_DISABLE",
            "1",
        )));
        assert!(
            coop_gemm_gguf_grid(47, 12288).tail,
            "the grid must not read the lever"
        );
    }

    /// The row-grouped GEMM's geometry is written twice — `GROUPED_THREADS` /
    /// `GROUPED_ROWS` size the dispatch, `GROUPED_STAGE_ELEMS` the staged tile,
    /// `GROUPED_SPLIT_COLS` the split one — and the shader declares its own
    /// `@workgroup_size` plus its `TG` / `TM` / `BLK_ELEMS` / `COLS` consts, so
    /// read the shader here and tie the two. A lone edit of any one of them would
    /// otherwise describe a kernel that no longer runs: `TG` drives
    /// `col = wid.x * TG + tid` and the staging stride, `TM` the rows a pass over
    /// the weight covers, `BLK_ELEMS` the tile the barriers fall at, `COLS` the
    /// columns a split workgroup covers.
    #[test]
    fn grouped_geometry_matches_the_shader() {
        let wgsl = crate::kernels::DEQUANT_GEMM_GGUF_WGSL;
        let module = naga::front::wgsl::parse_str(wgsl).expect("wgsl parse");
        for entry in &module.entry_points {
            assert_eq!(
                entry.workgroup_size,
                [GROUPED_THREADS, 1, 1],
                "{}: workgroup must be GROUPED_THREADS wide",
                entry.name
            );
        }
        for want in [
            format!("const TG: u32 = {GROUPED_THREADS}u;"),
            format!("const TM: u32 = {GROUPED_ROWS}u;"),
            format!("const BLK_ELEMS: u32 = {GROUPED_STAGE_ELEMS}u;"),
            format!("const COLS: u32 = {GROUPED_SPLIT_COLS}u;"),
        ] {
            assert!(wgsl.contains(&want), "expected `{want}` in the shader");
        }
        // The split entry point's indexing reads exactly two k-lane groups out of
        // a workgroup (`sl = tid / COLS` into two halves whose slices are
        // `sl * 128` and `sl * 64` of a block), so `COLS` being half of `TG` is
        // what makes `sl` the set {0, 1}. Moving either const on its own — and both
        // spellings with it — would let `sl` reach 2 and read a column's slice out
        // of another column's half, silently, which no other assertion here sees.
        assert_eq!(
            GROUPED_SPLIT_COLS * 2,
            GROUPED_THREADS,
            "the split geometry is two k-lane groups of a workgroup, so COLS must be TG / 2"
        );
        let xs_slots = GROUPED_ROWS * (GROUPED_STAGE_ELEMS as u32 / 4);
        assert!(
            GROUPED_SPLIT_COLS * (GROUPED_ROWS + 1) <= xs_slots,
            "the split's fold needs COLS * (TM + 1) = {} of the staged tile's {xs_slots} slots",
            GROUPED_SPLIT_COLS * (GROUPED_ROWS + 1)
        );
        const BASELINE_WORKGROUP_STORAGE: u32 = 16_384;
        const VEC4_BYTES: u32 = 16; // `vec4<f32>`, the shader's `xs` element
        let tile_bytes = xs_slots * VEC4_BYTES;
        assert!(
            tile_bytes < BASELINE_WORKGROUP_STORAGE,
            "the staged tile is {tile_bytes} B, not under the {BASELINE_WORKGROUP_STORAGE} B \
             WebGPU baseline"
        );
    }

    #[test]
    fn grouped_split_reach_at_the_body_shapes() {
        for &(scheme_id, m, n, split) in &[
            (0u32, 13usize, 1024usize, true),
            (0, 13, 1920, false),
            (0, 13, 6144, false),
            (0, 24, 640, true),
            (0, 24, 1024, false),
            (0, 48, 640, false),
            (0, 48, 320, true),
            (0, 48, 384, false),
            (0, 8, 2048, true),
            (0, 8, 2112, false),
            (0, 100, 64, true),
            (0, 100, 128, true),
            (0, 100, 256, false),
            (0, 100, 1024, false),
            (0, 104, 1024, false),
            (0, 104, 128, true),
            (2, 13, 1024, false),
            (20, 13, 1024, false),
        ] {
            let (x, y, split_taken) = grouped_chunk_geometry(scheme_id, m, n);
            assert_eq!(
                split_taken, split,
                "scheme {scheme_id} m={m} n={n} dispatched as {x} x {y} workgroups"
            );
        }
        assert_eq!(grouped_chunk_geometry(0, 13, 1024), (32, 2, true));
        assert_eq!(grouped_chunk_geometry(0, 13, 6144), (96, 2, false));
        assert_eq!(grouped_chunk_geometry(0, 8, 65), (3, 1, true));
        let chunk = grouped_cols_per_chunk(gguf_row_bytes(0, 1024), 1024 * 1024, 13);
        assert_eq!(chunk, 1819, "the 1 MiB cap's chunk width at k = 1024");
        assert_eq!(grouped_chunk_geometry(0, 13, chunk), (29, 2, false));
        assert_eq!(
            grouped_chunk_geometry(0, 13, 6144 - 3 * chunk),
            (22, 2, true)
        );
        assert_eq!(grouped_chunk_geometry(0, 5, 1536), (48, 1, true));
        assert_eq!(grouped_chunk_geometry(0, 5, 100), (4, 1, true));
        assert_eq!(grouped_chunk_geometry(0, 104, 128), (4, 13, true));
        assert_eq!(grouped_chunk_geometry(0, 8, 256), (8, 1, true));
        assert_eq!(grouped_chunk_geometry(0, 8, 512), (16, 1, true));
    }

    #[test]
    fn tiled_gemv_geometry_matches_the_shader() {
        let wgsl = crate::kernels::DEQUANT_GEMV_GGUF_WGSL;
        let module = naga::front::wgsl::parse_str(wgsl).expect("wgsl parse");
        let tiled = module
            .entry_points
            .iter()
            .find(|entry| entry.name == "dequant_gemv_tiled")
            .expect("the tiled one-row entry point");
        assert_eq!(
            tiled.workgroup_size,
            [GEMV_TILED_THREADS, 1, 1],
            "dequant_gemv_tiled: workgroup must be GEMV_TILED_THREADS wide"
        );
        for want in [
            format!("const LANES: u32 = {GEMV_TILED_THREADS}u;"),
            format!("const COLS_PER_WG: u32 = {GEMV_TILED_COLS_PER_WG}u;"),
            "var<workgroup> red: array<f32, LANES * COLS_PER_WG>;".to_string(),
            "var step = LANES / 2u;".to_string(),
            "let j0 = wid.x * COLS_PER_WG;".to_string(),
            "red[LANES + lane] = acc1;".to_string(),
            "outarr[params.out_f32_off + j0 + 1u]".to_string(),
        ] {
            assert!(wgsl.contains(&want), "expected `{want}` in the shader");
        }
    }

    /// The subgroup arm's geometry is written twice the same way: the encoder
    /// sizes its dispatch from the figure [`gemv_wide_cols_per_wg_at`] derives, the
    /// shader is built with that same figure spliced over its `WIDE_COLS`, and the
    /// source declares its own `@workgroup_size` plus the lines that walk a
    /// workgroup's columns by subgroup stride, name the reduction and place the
    /// store. Read both spellings here so the fast, device-free gate sees them.
    ///
    /// It also pins the module split the arm forced: the shared-memory entry
    /// points are created on every device, so the text they are built from must
    /// not contain the arm's subgroup built-ins — a module that names one is
    /// refused without `wgpu::Features::SUBGROUP` (`Capabilities::SUBGROUP` to
    /// naga), and the fallback for such a device *is* those entry points. The same
    /// holds for the f16 decode: the shared source must validate with no
    /// capabilities at all, and the spliced one with exactly the unpack builtin's.
    #[test]
    fn one_row_sources_match_the_shader_geometry_and_capabilities() {
        let shared = crate::kernels::DEQUANT_GEMV_GGUF_WGSL;
        let full = crate::kernels::DEQUANT_GEMV_GGUF_WIDE_WGSL;
        assert!(
            shared.contains("fn dequant_gemv_tiled(") && shared.contains("fn dequant_gemv("),
            "the shared-memory module must keep both entry points"
        );
        assert!(
            !shared.contains("fn dequant_gemv_wide"),
            "the shared-memory module must stop before the subgroup arm: it is built \
             on every device, including ones without Features::SUBGROUP"
        );
        let module = naga::front::wgsl::parse_str(shared).expect("wgsl parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("the shared-memory arms must validate without the SUBGROUP capability");

        let hw = crate::kernels::gemv_gguf_source(false, crate::kernels::F16Decode::Hardware);
        assert_ne!(
            hw.as_ref(),
            shared,
            "the hardware spelling must be the software one with the f16 block spliced"
        );
        let hw_module = naga::front::wgsl::parse_str(&hw).expect("spliced wgsl parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&hw_module)
        .expect("the hardware f16 spelling must validate with the f16 capability alone");

        let module = naga::front::wgsl::parse_str(full).expect("wgsl parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::SUBGROUP,
        )
        .validate(&module)
        .expect("the subgroup arm must validate with the SUBGROUP capability");
        let hw_full = crate::kernels::gemv_gguf_source(true, crate::kernels::F16Decode::Hardware);
        let hw_full_module = naga::front::wgsl::parse_str(&hw_full).expect("spliced wgsl parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::SUBGROUP
                | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&hw_full_module)
        .expect("the wide module must validate with SUBGROUP and the f16 capability");

        let wide = module
            .entry_points
            .iter()
            .find(|entry| entry.name == "dequant_gemv_wide")
            .expect("the subgroup one-row entry point");
        assert_eq!(
            wide.workgroup_size,
            [GEMV_WIDE_THREADS, 1, 1],
            "dequant_gemv_wide: workgroup must be GEMV_WIDE_THREADS wide"
        );
        for want in [
            format!("const WIDE_THREADS: u32 = {GEMV_WIDE_THREADS}u;"),
            format!("const WIDE_COLS: u32 = {GEMV_WIDE_COLS_PER_WG}u;"),
            "let nsub = max((WIDE_THREADS + sg - 1u) / sg, 1u);".to_string(),
            "for (var c = sgid; c < WIDE_COLS; c = c + nsub) {".to_string(),
            "@builtin(subgroup_id) sgid: u32,".to_string(),
            "let j = wid.x * WIDE_COLS + c;".to_string(),
            "for (var u = sid; u < nu; u = u + sg)".to_string(),
            "acc = acc + dq_q4k_cover(j, sid, sg, nbk, xb4, false).x;".to_string(),
            "acc = acc + dq_q6k_unit(j, u, nbk, xb4, false).x;".to_string(),
            "acc = acc + dq_q8_0_unit(j, u, q8blk, xb4, false).x;".to_string(),
            "let total = subgroupAdd(acc);".to_string(),
            "if (sid == 0u) { outarr[params.out_f32_off + j] = total; }".to_string(),
        ] {
            assert!(full.contains(&want), "expected `{want}` in the shader");
        }

        // The walk's bound is spliced at build rather than read in the shader, so the
        // figure the grid is sized from and the figure the walk stops at are one.
        for cols in [4u32, 8, 16, 32, 64, 128] {
            let spliced =
                crate::kernels::gemv_gguf_wide_source(cols, crate::kernels::F16Decode::Software);
            assert!(
                spliced.contains(&format!("const WIDE_COLS: u32 = {cols}u;")),
                "a {cols}-column grid must find its own figure in the walk's bound"
            );
            assert_eq!(
                spliced.contains("const WIDE_COLS: u32 = 4u;"),
                cols == 4,
                "the source must carry the spliced figure and no other"
            );
        }
        // And the spliced text is WGSL a subgroup-carrying device compiles, in
        // either f16 spelling: a substitution that landed inside a token would fail
        // here rather than on the first device whose width is not this machine's.
        let subgroup = naga::valid::Capabilities::SUBGROUP;
        let f16_cap = naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32;
        for (f16, caps) in [
            (crate::kernels::F16Decode::Software, subgroup),
            (crate::kernels::F16Decode::Hardware, subgroup | f16_cap),
        ] {
            let spliced = crate::kernels::gemv_gguf_wide_source(gemv_wide_cols_per_wg_at(16), f16);
            let spliced_module =
                naga::front::wgsl::parse_str(&spliced).expect("spliced wgsl parse");
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps)
                .validate(&spliced_module)
                .expect("the spliced wide module must validate with the SUBGROUP capability");
        }

        let ilp = module
            .entry_points
            .iter()
            .find(|entry| entry.name == "dequant_gemv_wide_ilp")
            .expect("the ILP subgroup entry point");
        assert_eq!(
            ilp.workgroup_size,
            [GEMV_WIDE_THREADS, 1, 1],
            "dequant_gemv_wide_ilp: workgroup must be GEMV_WIDE_THREADS wide"
        );
        for want in [
            format!("const WIDE_ILP: u32 = {GEMV_WIDE_ILP}u;"),
            "let j = wid.x * (WIDE_COLS * WIDE_ILP) + c * WIDE_ILP;".to_string(),
            "if (j + WIDE_ILP > params.n) { break; }".to_string(),
            "acc = acc + dq_q4k_cover(j, sid, sg, nbk, xb4, true);".to_string(),
            "acc = acc + dq_q6k_unit(j, u, nbk, xb4, true);".to_string(),
            "acc = acc + dq_q8_0_unit(j, u, q8blk, xb4, true);".to_string(),
            "outarr[params.out_f32_off + j + 1u] = total.y;".to_string(),
        ] {
            assert!(full.contains(&want), "expected `{want}` in the shader");
        }
        // Q4_K's group-or-sub-block choice is one body both entries call, so a
        // second copy of the gate is the drift this test exists to catch.
        assert_eq!(
            full.matches("if (ng >= 2u * sg) {").count(),
            1,
            "the Q4_K cover's gate belongs in `dq_q4k_cover`, once"
        );
        assert_eq!(
            full.matches("let nsub = max((WIDE_THREADS + sg - 1u) / sg, 1u);")
                .count(),
            2,
            "both subgroup entries step their walk by the rounded-up subgroup count"
        );
        assert!(
            !full.contains("j + 2u") && full.contains("var acc = vec2<f32>(0.0);"),
            "the ILP entry covers WIDE_ILP = {GEMV_WIDE_ILP} columns only"
        );
    }

    #[test]
    fn both_f16_spellings_match_half() {
        const N: u32 = 65_536;
        let probe = format!(
            r#"
@compute @workgroup_size(64)
fn dq_f16_probe(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= {N}u) {{ return; }}
    let pair = dq_read_f16_pair(warr[i]);
    outarr[i] = pair.x;
    outarr[{N}u + i] = pair.y;
    outarr[{n2}u + i] = dq_read_f16(4u * i);
    outarr[{n3}u + i] = dq_read_f16(4u * i + 2u);
}}
"#,
            n2 = 2 * N,
            n3 = 3 * N
        );
        if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, crate::is_available()) {
            return;
        }
        let handle = crate::device::wgpu_device()
            .expect("a device, since `skip_unless_device` did not skip this test");
        let (device, queue) = (&handle.device, &handle.queue);

        let words: Vec<u8> = (0..N)
            .flat_map(|i| (i | ((!i & 0xffff) << 16)).to_le_bytes())
            .collect();
        let out_bytes = 4 * u64::from(N) * 4;
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let warr = buffer(
            "f16 spelling probe w",
            words.len() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        queue.write_buffer(&warr, 0, &words);
        let out = buffer(
            "f16 spelling probe out",
            out_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let readback = buffer(
            "f16 spelling probe readback",
            out_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );

        let run = |spelling| -> Vec<f32> {
            let source = crate::kernels::gemv_gguf_source(false, spelling);
            let module = crate::kernels::kernel_module(
                device,
                "mahbot-rlx-wgpu f16 spelling probe",
                &format!("{source}\n{probe}"),
            );
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("mahbot-rlx-wgpu f16 spelling probe"),
                layout: None,
                module: &module,
                entry_point: Some("dq_f16_probe"),
                compilation_options: Default::default(),
                cache: None,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mahbot-rlx-wgpu f16 spelling probe bg"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: warr.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out.as_entire_binding(),
                    },
                ],
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mahbot-rlx-wgpu f16 spelling probe"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("mahbot-rlx-wgpu f16 spelling probe"),
                    ..Default::default()
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(N / 64, 1, 1);
            }
            enc.copy_buffer_to_buffer(&out, 0, &readback, 0, out_bytes);
            queue.submit([enc.finish()]);
            readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("the f16 spelling probe's fence");
            let data = readback
                .slice(..)
                .get_mapped_range()
                .expect("the f16 spelling probe's readback");
            let values = data
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes")))
                .collect();
            drop(data);
            readback.unmap();
            values
        };

        let software = run(crate::kernels::F16Decode::Software);
        let hardware = crate::device::shader_f16_in_f32_supported()
            .then(|| run(crate::kernels::F16Decode::Hardware));
        let reference = |bits: u32| half::f16::from_bits(bits as u16).to_f32();
        let n = N as usize;
        for i in 0..n {
            let low = i as u32;
            let high = !low & 0xffff;
            for (at, bits) in [(i, low), (n + i, high), (2 * n + i, low), (3 * n + i, high)] {
                let want = reference(bits);
                let soft = software[at];
                if want.is_nan() {
                    assert_eq!(soft, 0.0, "the software decode of NaN 0x{bits:04x} at {at}");
                } else {
                    assert_eq!(
                        soft.to_bits(),
                        want.to_bits(),
                        "software 0x{bits:04x} at {at}"
                    );
                }
                let Some(hard) = hardware.as_ref().map(|h| h[at]) else {
                    continue;
                };
                if want.is_nan() {
                    assert!(
                        hard.is_nan(),
                        "the hardware decode of NaN 0x{bits:04x} at {at}"
                    );
                } else {
                    assert_eq!(
                        hard.to_bits(),
                        want.to_bits(),
                        "hardware 0x{bits:04x} at {at}"
                    );
                    assert_eq!(
                        soft.to_bits(),
                        hard.to_bits(),
                        "the spellings differ at {at}"
                    );
                }
            }
        }
    }

    fn column_writes(n: usize, grid_cols: u32, unit: u32, sg: u32) -> Vec<u32> {
        let nsub = GEMV_WIDE_THREADS.div_ceil(sg).max(1); // the shader's `nsub`
        let walk_cols = grid_cols / unit; // the shader's `WIDE_COLS`
        let grid = (n as u32).div_ceil(grid_cols);
        let mut writes = vec![0u32; n];
        for wid in 0..grid {
            for sgid in 0..nsub {
                let mut c = sgid;
                while c < walk_cols {
                    let j = wid * grid_cols + c * unit;
                    if j as usize + unit as usize > n {
                        break;
                    }
                    for w in &mut writes[j as usize..j as usize + unit as usize] {
                        *w += 1;
                    }
                    c += nsub;
                }
            }
        }
        writes
    }

    #[test]
    fn the_wide_arm_leaves_no_subgroup_idle_and_walks_never_fewer_than_four() {
        for (probe, want) in [
            (1u32, 128u32),
            (2, 64),
            (4, 32),
            (8, 16),
            (16, 8),
            (32, 4),
            (64, 4),
            (128, 4),
        ] {
            assert_eq!(
                gemv_wide_cols_per_wg_at(probe),
                want,
                "a {probe}-wide subgroup must give the workgroup {want} columns"
            );
        }
        assert_eq!(
            gemv_wide_cols_per_wg_for(Some((16, 8))),
            Some(8),
            "an admitted 16-wide probe sizes the grid from its own subgroup count"
        );
        for probe in [3u32, 24, 48, 96] {
            assert_eq!(
                gemv_wide_cols_per_wg_for(Some((probe, 1))),
                None,
                "a {probe}-wide subgroup does not divide the 128-invocation \
                 workgroup, so the arm is refused"
            );
        }
    }

    #[test]
    fn the_wide_arm_writes_every_column_once_whatever_widths_the_probe_and_the_pipeline_got() {
        let covered = |writes: &[u32], n: usize, sg: u32, entry: &str| {
            let missed = writes.iter().filter(|w| **w != 1).count();
            assert!(
                missed == 0,
                "{entry} at a {sg}-wide subgroup does not write every column of a \
                 {n}-column chunk exactly once: {missed} are missed or written twice"
            );
        };
        for probe in [1u32, 2, 4, 8, 16, 32, 64, 128] {
            let cols = gemv_wide_cols_per_wg_at(probe);
            for sg in [1u32, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64, 96, 128] {
                for n in [1usize, 3, 17, 128, 1_024, 6_145] {
                    covered(
                        &column_writes(n, cols, 1, sg),
                        n,
                        sg,
                        "the one-column entry",
                    );
                }
                let span = cols * GEMV_WIDE_ILP;
                for n in [1_024usize, 2_048, 6_144] {
                    covered(
                        &column_writes(n, span, GEMV_WIDE_ILP, sg),
                        n,
                        sg,
                        "the pair entry",
                    );
                }
            }
        }
    }

    #[test]
    fn the_in_place_window_admits_only_a_row_whose_slack_reaches_no_other_window() {
        assert!(gemv_in_place_out_ok(0) && gemv_in_place_out_ok(16 * 3));
        assert!(
            !gemv_in_place_out_ok(2),
            "a row two bytes in has no f32 index"
        );

        let out = (1024u64, 1024 + 256);
        assert!(!windows_overlap(out, (1536, 2048)), "the slot above it");
        assert!(
            !windows_overlap(out, (0, 1024)),
            "the slot below ends where this one begins"
        );
        assert!(
            windows_overlap(out, (1024, 1040)),
            "a row inside this block brings its slot's tail into the binding"
        );
    }

    #[test]
    fn the_chunk_is_a_whole_number_of_ilp_workgroups_when_that_entry_is_admissible() {
        let (row, max_bind) = (1088u64, 128u64 << 20);
        let budget = gemv_one_row_cols_per_chunk(row, max_bind, 4);
        assert!(
            budget >= GEMV_ILP_MIN_COLS,
            "the fixture must reach the ILP entry's floor: {budget}"
        );
        assert_eq!(
            chunk_cols(budget, None),
            budget,
            "no ILP entry, no rounding"
        );
        for ilp in [8u32, 16, 128] {
            let cut = chunk_cols(budget, Some(ilp));
            assert!(
                cut.is_multiple_of(ilp as usize) && cut <= budget,
                "a cut of {cut} columns must be whole {ilp}-column workgroups inside {budget}"
            );
            assert!(
                cut > budget - ilp as usize,
                "the cut must keep the budget's columns: {cut} of {budget}"
            );
        }
        let tiny = gemv_one_row_cols_per_chunk(row, 4096, 4);
        assert!(
            tiny < 8,
            "a 4 KiB budget holds {tiny} rows, not a workgroup"
        );
        assert_eq!(chunk_cols(tiny, Some(8)), tiny);
    }

    #[test]
    fn a_row_inside_a_storage_block_brings_the_slot_below_it_into_the_window() {
        assert_eq!(in_place_out_span(16, 4), (0, 32));
        assert_eq!(
            in_place_out_span(1024, 4),
            (1024, 16),
            "a row on the block's own boundary opens there, at its own length"
        );

        assert!(!in_place_window_clear((0, 32), Some((0, 256)), None));
        assert!(in_place_window_clear((256, 288), Some((0, 68)), None));
        assert!(!in_place_window_clear((0, 32), None, Some((0, 1088))));
        assert!(
            in_place_window_clear((0, 32), Some((32, 68)), Some((512, 1600))),
            "both operands in this buffer, both clear of the row's window"
        );
        assert!(
            in_place_window_clear((0, 32), None, None),
            "an operand in another buffer cannot overlap"
        );

        assert_eq!(round16(7 * 210), 1472);
        assert_eq!(bound_window(0, 7 * 210, 4096), (0, 1472));
        assert_eq!(
            bound_window(0, 7 * 210, 1000),
            (0, 1000),
            "a window is clamped to the bytes its buffer has"
        );
        assert!(!in_place_window_clear(
            (0, 32),
            Some((1024, 2048)),
            Some((1536, 1536 + 1088))
        ));
    }

    #[test]
    fn the_weight_window_ends_on_a_16_byte_boundary() {
        assert_eq!(gemv_weight_window(0, 7 * 210, 0, 1_472), 1_472);
        assert_eq!(gemv_weight_window(2_500, 7 * 210, 2_304, 4_096), 1_680);
        assert_eq!(gemv_weight_window(0, 7 * 210, 0, 4_096), 1_472);
    }

    #[test]
    #[should_panic(expected = "16-byte multiple")]
    fn a_weight_buffer_that_ends_off_16_is_refused() {
        gemv_weight_window(0, 7 * 210, 0, 1_470);
    }

    #[test]
    fn the_wide_knob_refuses_on_zero_and_shared() {
        for (set, want) in [
            (None, true),
            (Some("1"), true),
            (Some("true"), true),
            (Some("yes"), true),
            (Some("0"), false),
            (Some("false"), false),
            (Some("off"), false),
            (Some("no"), false),
            (Some("shared"), false),
        ] {
            let _guard = mahbot_rlx_ir::env::RuntimeOverrides::install(
                set.map(|v| ("RLX_WGPU_GEMV_WIDE", v)),
            );
            assert_eq!(gemv_wide_enabled(), want, "RLX_WGPU_GEMV_WIDE={set:?}");
        }
    }

    #[test]
    fn the_q8_0_tail_tile_fetches_nothing_past_the_call_window() {
        let wgsl = crate::kernels::DEQUANT_GEMM_GGUF_WGSL;
        let module = naga::front::wgsl::parse_str(wgsl).expect("wgsl parse");

        let guard = "if (p0 + c4 < params.k) {";
        let fetch = "xs[i] = xarr[xb + min(row0 + r, last_row) * k4 + ((p0 + c4) >> 2u)];";
        let guard_at = wgsl
            .find(guard)
            .unwrap_or_else(|| panic!("the staged fetch must be bounded: no `{guard}`"));
        let fetch_at = guard_at
            + wgsl[guard_at..]
                .find(fetch)
                .unwrap_or_else(|| panic!("the guarded statement must be the fetch `{fetch}`"));
        assert!(
            !wgsl[guard_at..fetch_at].contains('}'),
            "`{guard}` must wrap the fetch itself, not close over it"
        );
        assert_eq!(
            wgsl.matches(fetch).count(),
            2,
            "both staging routines must fetch the tile through the same address"
        );

        assert_eq!(
            wgsl.matches("< params.k)").count(),
            1,
            "the staged fetch's bound is the one comparison against the contraction's extent"
        );
        assert_eq!(
            wgsl.matches("stage_x(tid, row0, p0, k4, xb, last_row);")
                .count(),
            2,
            "the two K-quant entries must stage through the unbounded routine"
        );
        assert_eq!(
            wgsl.matches("stage_x_bounded(tid, row0, b0, k4, xb, last_row);")
                .count(),
            1,
            "the 8-bit entry must stage through the bounded routine"
        );

        assert!(
            staged_store_is_guarded(&module, "stage_x_bounded"),
            "the bounded routine must store the staged tile under its guard"
        );
        assert!(
            !staged_store_is_guarded(&module, "stage_x"),
            "the unbounded routine must stage through no conditional at all"
        );

        fn staged_store_is_guarded(module: &naga::Module, routine: &str) -> bool {
            let (_, f) = module
                .functions
                .iter()
                .find(|(_, f)| f.name.as_deref() == Some(routine))
                .unwrap_or_else(|| panic!("no `{routine}` in the shader"));
            let (xs, _) = module
                .global_variables
                .iter()
                .find(|(_, v)| v.name.as_deref() == Some("xs"))
                .expect("the staged tile `xs` in the shader");
            fn walk(
                exprs: &naga::Arena<naga::Expression>,
                xs: naga::Handle<naga::GlobalVariable>,
                stmts: &[naga::Statement],
                guarded: bool,
                found: &mut Option<bool>,
            ) {
                for s in stmts {
                    match s {
                        naga::Statement::If { accept, reject, .. } => {
                            walk(exprs, xs, accept, true, found);
                            walk(exprs, xs, reject, true, found);
                        }
                        naga::Statement::Block(b) => walk(exprs, xs, b, guarded, found),
                        naga::Statement::Loop {
                            body, continuing, ..
                        } => {
                            walk(exprs, xs, body, guarded, found);
                            walk(exprs, xs, continuing, guarded, found);
                        }
                        naga::Statement::Store { pointer, .. } => {
                            let naga::Expression::Access { base, .. } = &exprs[*pointer] else {
                                continue;
                            };
                            if matches!(&exprs[*base], naga::Expression::GlobalVariable(h) if *h == xs)
                            {
                                *found = Some(guarded);
                            }
                        }
                        _ => {}
                    }
                }
            }
            let mut found = None;
            walk(&f.expressions, xs, &f.body, false, &mut found);
            found.expect("the routine stores the staged tile")
        }
    }
}
