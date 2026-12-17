// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `WgpuExecutable` — compiles an mahbot-rlx-ir Graph into a sequence of kernel dispatches
//! against a pre-allocated arena buffer.

use std::collections::{HashMap, HashSet};
use std::num::{NonZeroU64, NonZeroUsize};

use mahbot_rlx_ir::dynamic::{bind_graph, infer_bindings_from_f32_inputs, same_binding};
use mahbot_rlx_ir::op::Activation;
use mahbot_rlx_ir::shape::DimBinding;
use mahbot_rlx_ir::{Graph, NodeId, Op};

use crate::buffer::{Arena, ReadbackStaging, TinyReadbackStaging};
use crate::device::wgpu_device;
use crate::kernels::{
    GatherParams, Kernel, gather_split_kernel, matmul_coop_f16_vulkan_active_kernel,
};

/// The largest tail working area any single op in `graph` claims: norm staging (gamma/beta copied
/// next to the activations), `Op::Sample`'s per-row area (it reads its logits and must not
/// overwrite them), an admitted attention plan's own `scratch_bytes()`, and the fixed slot
/// `Compare`/`Where`/`Fma` copy an out-of-window `Op::Param` into.
pub(crate) fn compute_scratch_bytes(graph: &mahbot_rlx_ir::Graph) -> usize {
    let mut max_bytes = 0usize;
    let narrow = crate::buffer::narrow_nodes(graph);
    for node in graph.nodes() {
        if matches!(
            &node.op,
            mahbot_rlx_ir::Op::LayerNorm { .. } | mahbot_rlx_ir::Op::RmsNorm { .. }
        ) {
            let x_shape = &graph.node(node.inputs[0]).shape;
            let h_dim = x_shape.dim(x_shape.rank() - 1);
            if h_dim.is_static() {
                let h = h_dim.unwrap_static();
                // gamma + beta, 256B-aligned for binding offsets.
                let bytes = ((h * 4).div_ceil(256) * 256) * 2;
                if bytes > max_bytes {
                    max_bytes = bytes;
                }
            }
        }
        // The sampling kernel needs a per-row working area and must not write its logits, so its
        // intermediates live in the scratch zone.
        if let mahbot_rlx_ir::Op::Sample { .. } = &node.op {
            if let Some(elems) = graph.node(node.inputs[0]).shape.num_elements()
                && elems != 0
            {
                let bytes = elems * 4;
                if bytes > max_bytes {
                    max_bytes = bytes;
                }
            }
        }
        let attn = match attention_route::plan_attention(graph, node) {
            Ok(plan) if plan.decompose || plan.dense_coop => plan.scratch_bytes(),
            _ => 0,
        };
        if attn > max_bytes {
            max_bytes = attn;
        }
        // `Compare`, `Where` and `Fma` copy an operand that lies outside the output's window into a
        // *fixed* slot at `Arena::scratch_off` (`elementwise_stage_slot` in `compile/lower.rs`), operand
        // `i` at `scratch_off + Σ align(len_j)` over the ones before it. Book the whole aligned operand
        // sum: a staged operand's destination depends on every earlier operand's length, and with a zero
        // tail the slot would sit at arena offset 0 and clobber live data.
        if matches!(&node.op, Op::Compare(_) | Op::Where | Op::Fma)
            && node
                .inputs
                .iter()
                .any(|&i| crate::buffer::is_parameter_storage(graph, i))
        {
            let mut bytes = 0usize;
            for &input in &node.inputs {
                bytes += crate::buffer::actual_slot_bytes(graph.node(input), narrow.width(input))
                    .div_ceil(256)
                    * 256;
            }
            if bytes > max_bytes {
                max_bytes = bytes;
            }
        }
    }
    max_bytes
}

fn gdn_ephemeral_state_bytes(graph: &mahbot_rlx_ir::Graph) -> usize {
    let mut max = 0usize;
    for node in graph.nodes() {
        if let Op::GatedDeltaNet {
            carry_state,
            state_size,
            ..
        } = &node.op
            && !*carry_state
        {
            let q_shape = &graph.node(node.inputs[0]).shape;
            let elems = q_shape.dim(0).unwrap_static()
                * q_shape.dim(2).unwrap_static()
                * state_size
                * state_size;
            max = max.max(elems * std::mem::size_of::<f32>());
        }
    }
    max
}

fn rnn_gru_scratch_bytes(graph: &mahbot_rlx_ir::Graph) -> usize {
    let mut max = 0usize;
    for node in graph.nodes() {
        let (hidden, num_layers, bidirectional) = match &node.op {
            Op::Gru {
                hidden_size,
                num_layers,
                bidirectional,
                ..
            }
            | Op::Rnn {
                hidden_size,
                num_layers,
                bidirectional,
                ..
            }
            | Op::Lstm {
                hidden_size,
                num_layers,
                bidirectional,
                ..
            } => (*hidden_size, *num_layers, *bidirectional),
            _ => continue,
        };
        if num_layers <= 1 {
            continue;
        }
        let x_shape = &graph.node(node.inputs[0]).shape;
        let batch = x_shape.dim(0).unwrap_static();
        let seq = x_shape.dim(1).unwrap_static();
        let dirs = if bidirectional { 2 } else { 1 };
        let layer_elems = batch * seq * dirs * hidden;
        max = max.max(2 * layer_elems * std::mem::size_of::<f32>());
    }
    max
}

/// Hard cap on the col panel in full (bytes) — the admission test's, not the reservation's: the
/// panel the route gathers is cut into chunks ([`ConvColPanel`]) and one chunk is what the arena
/// books, but a conv whose whole panel is past this keeps the direct conv kernel, so the route set
/// does not move with the cut (keeps the arena well under the 4 GiB storage-binding limit).
pub(crate) const CONV_IM2COL_MAX_COL_BYTES: u64 = 1024 * 1024 * 1024;

pub(crate) const POINTWISE_MAX_SPATIAL: u64 = MAX_WORKGROUPS_PER_DIM as u64 * 32;

/// Admission bar for the 1×1 pointwise GEMM, in `c_in × spatial` elements. The im2col spatial and K
/// floors used to be multiplied together for this test; the number that product then stood for
/// (`256 × 2048`) is kept here as a frozen literal of its own, so the spatial floor can move under
/// the non-pointwise shapes without the 1×1 admission moving with it — nothing recomputes this bar
/// from either floor, and the 1×1 route keeps exactly the admission it had.
pub(crate) const POINTWISE_MIN_COL_ELEMS: u64 = 524_288;

/// Whether a 1×1 conv of this shape takes the pointwise GEMM route: its own bar above, deliberately
/// not a product of the im2col floors.
pub(crate) fn pointwise_admitted(k_total: u64, spatial: u64) -> bool {
    k_total.saturating_mul(spatial) >= POINTWISE_MIN_COL_ELEMS
}

fn im2col_min_spatial() -> u64 {
    crate::runtime_config().im2col_min_spatial as u64
}

fn im2col_min_k() -> u64 {
    crate::runtime_config().im2col_min_k as u64
}

fn im2col_min_cout() -> u64 {
    crate::runtime_config().im2col_min_cout as u64
}

pub(crate) fn conv_routes_enabled() -> bool {
    mahbot_rlx_ir::env::flag_or("RLX_WGPU_CONV_IM2COL", true)
}

pub(crate) fn conv_implicit_enabled() -> bool {
    mahbot_rlx_ir::env::flag_or("RLX_WGPU_CONV_IMPLICIT", true)
}

/// The cooperative implicit-GEMM conv route as this process and adapter will take it: the route's
/// switch and [`coop_probe`](crate::coop_probe)'s verdict on the kernel, which is false on an
/// adapter that cannot build it. The lowering's `use_implicit` and the panel reservation's
/// `implicit_live` both read this one predicate, so a refused kernel and the panel its refusal
/// names cannot disagree.
pub(crate) fn conv_implicit_live() -> bool {
    conv_implicit_enabled() && crate::coop_probe::conv1d_implicit_path_ok()
}

/// The shortest output extent the implicit route is admitted at. The gather is one strided read per
/// k step and column block, so the route's cost per output element barely moves with the extent;
/// the floor separates a conv with enough columns for that gather to dominate its own dispatch from
/// one small enough that the dispatch overhead does.
const CONV_IMPLICIT_MIN_SPATIAL: u64 = 4_800;
pub(crate) fn conv_implicit_min_spatial() -> u64 {
    mahbot_rlx_ir::env::parse_or(
        "RLX_WGPU_CONV_IMPLICIT_MIN_SPATIAL",
        CONV_IMPLICIT_MIN_SPATIAL,
    )
}

pub(crate) const CONV_IMPLICIT_ROW_ROWS: u64 = 96;

/// The widest output the class takes. A wider block is out of this class's reach: the stage-0..4
/// block's 768-channel residuals would need eight groups, and at every length the stand runs their
/// output columns sit under the route's extent floor as well — taking them would mean both widening
/// the class and moving the floor.
pub(crate) const CONV_IMPLICIT_MAX_C_OUT: u64 = 384;

/// The widest *input* the class takes. It stays its own constant because the two widths are
/// separate questions — a wider output is one more row group, a wider input a longer gather — and a
/// shape must not enter the class on one bound's business.
pub(crate) const CONV_IMPLICIT_MAX_C_IN: u64 = 384;

pub(crate) const CONV_IMPLICIT_MIN_C_OUT: u64 = 4;

/// The shape class the cooperative implicit-GEMM conv is admitted for, in the terms the `Op::Conv`
/// compile arm's geometry states it: a unit height with every tap on W and no height padding, one
/// group and one batch, at most [`CONV_IMPLICIT_MAX_C_IN`] input channels and between
/// [`CONV_IMPLICIT_MIN_C_OUT`] and [`CONV_IMPLICIT_MAX_C_OUT`] of output, at or above the route's
/// own extent floor, and column blocks inside the per-dimension dispatch cap.
pub(crate) struct ConvImplicitShape {
    pub c_in: u64,
    pub c_out: u64,
    pub kh: u64,
    pub kw: u64,
    pub h: u64,
    pub h_out: u64,
    pub sw: u64,
    pub ph: u64,
    pub groups: u64,
    pub n: u64,
    pub spatial: u64,
}

impl ConvImplicitShape {
    fn admits(&self) -> bool {
        self.kh == 1
            && self.kw > 1
            && self.sw == 1
            && self.h == 1
            && self.h_out == 1
            && self.ph == 0
            && self.groups == 1
            && self.n == 1
            && self.c_in <= CONV_IMPLICIT_MAX_C_IN
            && self.c_out <= CONV_IMPLICIT_MAX_C_OUT
            && self.c_out >= CONV_IMPLICIT_MIN_C_OUT
            && self.spatial >= conv_implicit_min_spatial()
            && self.spatial.div_ceil(32) <= MAX_WORKGROUPS_PER_DIM as u64
    }
}

const CONV_TILED_MIN_SPATIAL: u64 = 256;
fn conv_tiled_min_spatial() -> u64 {
    mahbot_rlx_ir::env::parse_or("RLX_WGPU_TILED_MIN_SPATIAL", CONV_TILED_MIN_SPATIAL)
}

/// The panel budget: the most one *chunk* of an im2col col panel may reserve — the reservation's
/// figure, where [`CONV_IM2COL_MAX_COL_BYTES`] bounds the panel in full (the admission test's). A
/// chunk is never narrower than one [`CONV_IM2COL_CHUNK_COLS`] tile, so a reduction wide enough to
/// leave a tile's columns over this budget still reserves the tile.
pub(crate) const CONV_IM2COL_PANEL_BYTES: u64 = 16 * 1024 * 1024;

fn conv_im2col_panel_bytes() -> u64 {
    crate::runtime_config().im2col_panel_bytes as u64
}

/// One chunk's column granularity: every kernel the conv GEMM routes can pick tiles 32 output
/// columns (the `matmul` tile, the cooperative 32×32 store the direct entry writes unmasked), so a
/// chunk boundary on this multiple never hands a kernel a partial tile it does not already handle —
/// which is what keeps a conv on the kernel it would have had at its whole extent.
pub(crate) const CONV_IM2COL_CHUNK_COLS: u64 = 32;

/// One conv's col-panel geometry, as the shape decision reads it: the reduction extent `c_in·kh·kw`
/// (never cut — it is the accumulation axis), the images of the batch (one panel each: the gather
/// carries the image on its grid's z and the GEMM that follows carries it on the matmul's own batch
/// axis) and the output's spatial extent, the axis the panel is cut over.
pub(crate) struct ConvColPanel {
    pub(crate) k_total: u64,
    pub(crate) images: u64,
    pub(crate) spatial: u64,
}

impl ConvColPanel {
    fn whole_elems(&self) -> u64 {
        self.images
            .saturating_mul(self.k_total)
            .saturating_mul(self.spatial)
    }

    fn whole_bytes(&self) -> u64 {
        self.whole_elems().saturating_mul(4)
    }

    fn per_col_bytes(&self) -> u64 {
        self.images.saturating_mul(self.k_total).saturating_mul(4)
    }

    /// Whether the route may take this conv at all, on any adapter: the panel in full sits under
    /// [`CONV_IM2COL_MAX_COL_BYTES`] and fits the arena's storage-binding window when appended to
    /// `arena_size`. Both terms read the panel in full, never a chunk, and the reservation
    /// ([`conv_im2col_scratch_bytes`]) and the lowering's `use_im2col` read this one predicate, so the
    /// cut itself neither admits nor refuses a conv.
    pub(crate) fn admitted(&self, arena_size: u64, max_binding: u64) -> bool {
        let whole = self.whole_bytes();
        whole <= CONV_IM2COL_MAX_COL_BYTES && arena_size.saturating_add(whole) <= max_binding
    }

    /// The output columns one chunk of this panel covers: as many chunks as the widest chunk that fits
    /// [`CONV_IM2COL_PANEL_BYTES`] needs, each as even as whole [`CONV_IM2COL_CHUNK_COLS`] tiles allow,
    /// and never more than the whole extent — a panel that already fits is one chunk and reserves what
    /// it always did.
    /// Even rather than "the widest, then the remainder": a sliver chunk re-reads the whole
    /// weight with almost nothing to amortise it, and at the small extents a sliver is most of
    /// the cost of the cut (the encoder front's second conv at the ladder's first rung splits
    /// 1024 columns as 512 + 512 here and as 960 + 64 the other way). The count is the same
    /// either way, so the even split is never more chunks — only cheaper ones.
    ///
    /// One whole tile is the floor even where a tile's worth of columns does not fit the
    /// budget: a narrower chunk would hand a kernel that writes a 32×32 tile
    /// (`matmul_coop_f32_direct`, admitted on the whole extent) a window narrower than the
    /// tile it stores, so each dispatch would overwrite its neighbour's columns and the last
    /// would run past the row. Such a conv reserves a tile — still no more than its whole
    /// panel, which holds at least one.
    pub(crate) fn chunk_cols(&self) -> u64 {
        let spatial = self.spatial.max(1);
        let budget = conv_im2col_panel_bytes();
        if budget == 0 {
            return spatial;
        }
        let fits = budget.checked_div(self.per_col_bytes()).unwrap_or(0);
        let widest = ((fits / CONV_IM2COL_CHUNK_COLS) * CONV_IM2COL_CHUNK_COLS)
            .max(CONV_IM2COL_CHUNK_COLS)
            .min(spatial);
        if widest >= spatial {
            return spatial;
        }
        let chunks = spatial.div_ceil(widest);
        let even =
            spatial.div_ceil(chunks).div_ceil(CONV_IM2COL_CHUNK_COLS) * CONV_IM2COL_CHUNK_COLS;
        even.min(widest)
    }

    /// Bytes one chunk reserves — the figure the reservation books and the lowering's
    /// `use_im2col` gate reads, so the two cannot drift.
    pub(crate) fn chunk_bytes(&self) -> u64 {
        self.per_col_bytes().saturating_mul(self.chunk_cols())
    }
}

/// The col-panel geometry of this conv node if it qualifies for the im2col+GEMM path (2D /
/// 1D-as-2D NCHW, `groups==1`, real spatial kernel, spatial ≥ the im2col spatial floor).
/// `None` otherwise, and `None` for a conv the cooperative implicit route takes instead
/// (`implicit_live`, see [`ConvImplicitShape`]). Mirrors the shape math in the `Op::Conv`
/// compile arm so scratch sizing and lowering agree on which convs are routed.
///
/// `implicit_live` is asked only for a shape the class admits, because asking it runs the
/// route's self-check the first time — a graph with no class-shaped conv must not build the
/// kernel. Wherever the route is really decided it is [`conv_implicit_live`], so a conv the
/// route refuses books the panel its refusal names — provided the shape clears this
/// function's own floors (`im2col_min_k`, `im2col_min_cout`), under which there is no panel
/// to book and the conv keeps the direct/tiled route.
fn conv_im2col_panel(
    op: &Op,
    in_shape: &mahbot_rlx_ir::Shape,
    w_shape: &mahbot_rlx_ir::Shape,
    out_shape: &mahbot_rlx_ir::Shape,
    implicit_live: impl Fn() -> bool,
) -> Option<ConvColPanel> {
    let Op::Conv {
        kernel_size,
        stride,
        padding,
        groups,
        ..
    } = op
    else {
        return None;
    };
    if *groups != 1 {
        return None;
    }
    if !(kernel_size.len() == 2
        && in_shape.rank() == 4
        && w_shape.rank() == 4
        && out_shape.rank() == 4)
    {
        return None;
    }
    for d in [
        in_shape.dim(0),
        in_shape.dim(1),
        in_shape.dim(2),
        in_shape.dim(3),
    ] {
        if !d.is_static() {
            return None;
        }
    }
    if !out_shape.dim(2).is_static() || !out_shape.dim(3).is_static() {
        return None;
    }
    if !out_shape.dim(1).is_static() {
        return None;
    }
    let n = in_shape.dim(0).unwrap_static() as u64;
    let c_in = in_shape.dim(1).unwrap_static() as u64;
    let c_out = out_shape.dim(1).unwrap_static() as u64;
    let h_in = in_shape.dim(2).unwrap_static() as u32;
    let w_in = in_shape.dim(3).unwrap_static() as u32;
    let one_d = h_in == 1
        && w_in > 1
        && kernel_size[0] > 1
        && kernel_size.get(1).copied().unwrap_or(1) == 1;
    let (kh, kw, spatial) = if one_d {
        (
            kernel_size[0] as u64,
            1u64,
            out_shape.dim(3).unwrap_static() as u64,
        )
    } else {
        (
            kernel_size[0] as u64,
            kernel_size.get(1).copied().unwrap_or(1) as u64,
            out_shape.dim(2).unwrap_static() as u64 * out_shape.dim(3).unwrap_static() as u64,
        )
    };
    let k_total = c_in * kh * kw;
    if kh * kw < 2 {
        return None;
    }
    if spatial < im2col_min_spatial() || k_total < im2col_min_k() || c_out < im2col_min_cout() {
        return None;
    }
    // The fields the class test reads, mapped exactly as the compile arm's
    // pre-relabel `p2` maps them: a `one_d` lift puts the length on H (so its
    // `h_out` is the output's `dim(3)`), which `kh == 1` rejects before any of the
    // rest is read — the mirror is stated rather than left to that short-circuit.
    let (h, h_out) = if one_d {
        (w_in as u64, out_shape.dim(3).unwrap_static() as u64)
    } else {
        (h_in as u64, out_shape.dim(2).unwrap_static() as u64)
    };
    let implicit_shape = ConvImplicitShape {
        c_in,
        c_out,
        kh,
        kw,
        h,
        h_out,
        // The compile arm's own accessors default a short stride/padding vector
        // rather than indexing it, so a 2-D op missing them cannot panic here.
        sw: stride.get(1).copied().unwrap_or(1) as u64,
        ph: padding.first().copied().unwrap_or(0) as u64,
        groups: *groups as u64,
        n,
        spatial,
    };
    if implicit_shape.admits() && implicit_live() {
        return None;
    }
    Some(ConvColPanel {
        k_total,
        // The compile arm applies the same floor, so both read one panel per image.
        images: n.max(1),
        spatial,
    })
}

/// Extra arena scratch (bytes, 256-aligned) needed to hold the largest conv col panel the
/// im2col+GEMM route will gather. Capped so the whole arena still binds in a single
/// storage-binding window. Returns 0 when no conv qualifies or none fits.
///
/// The figure booked is one *chunk* of the largest panel ([`ConvColPanel::chunk_bytes`]),
/// not the panel in full: a chunk is reused by every chunk of every conv, so the tail is
/// the largest single chunk. Whether a conv is a candidate at all stays what it was —
/// [`ConvColPanel::admitted`] reads the whole panel, and the lowering's `use_im2col` reads
/// the same predicate — so the cut moves no conv's route by itself; the arena-level terms
/// are the ones the smaller arena can turn on (`ConvColPanel::admitted` states which).
///
/// `implicit_live` is [`conv_implicit_live`], asked lazily: a conv that class takes
/// never writes a panel, so it reserves none — and a conv the route's own verdict
/// refuses reserves the panel its refusal names. The two terms the shapes still do
/// not settle — a weight parked in the weight buffer and an arena that with its
/// panel does not bind — are not known here, and a conv refused for one of them
/// keeps the direct/tiled route rather than a panel-less im2col: `use_im2col`
/// carries both terms, and the count is `im2col_fallbacks`.
fn conv_im2col_scratch_bytes(
    graph: &Graph,
    planned_arena_size: usize,
    max_binding: u64,
    implicit_live: impl Fn() -> bool,
) -> usize {
    let mut max_chunk_bytes: u64 = 0;
    for node in graph.nodes() {
        if node.inputs.len() < 2 {
            continue;
        }
        let in_shape = &graph.node(node.inputs[0]).shape;
        let w_shape = &graph.node(node.inputs[1]).shape;
        let Some(panel) =
            conv_im2col_panel(&node.op, in_shape, w_shape, &node.shape, &implicit_live)
        else {
            continue;
        };
        if !panel.admitted(planned_arena_size as u64, max_binding) {
            continue;
        }
        max_chunk_bytes = max_chunk_bytes.max(panel.chunk_bytes());
    }
    (max_chunk_bytes.div_ceil(256) * 256) as usize
}

/// Inner-FMA precision for matmul.
///   F32    — full f32 path (matmul.wgsl / matmul_wide.wgsl).
///   F16    — f16 multiply, f32 acc (matmul_f16_compute.wgsl).
///   Coop16 — cooperative-matrix 8×8 hardware GEMM
///            (matmul_coop16.wgsl, simdgroup_multiply_accumulate on
///             Apple, OpCooperativeMatrixMulAddKHR on Vulkan).
///            Requires M/N/K multiples of 8, b is a Param, and
///            both SHADER_F16 + EXPERIMENTAL_COOPERATIVE_MATRIX.
///            Caller must ensure A is mirrored to arena_f16 first
///            (the lowering inserts a `Step::CastF32ToF16` pre-pass).
pub struct WgpuExecutable {
    graph: Graph,
    arena: Arena,
    /// What this graph and this arena say about the GGUF dequant slab — the three states
    /// of [`crate::gguf_gpu::DequantSlab`], whose own documentation is the rule.
    dequant_slab: crate::gguf_gpu::DequantSlab,
    /// Byte offset of ephemeral GatedDeltaNet state (`carry_state=false`).
    gdn_scratch_off: usize,
    schedule: Vec<Step>,
    /// Which graph node produced each schedule step, parallel to `schedule`.
    ///
    /// A node with no entry here was never written by any step — it was elided,
    /// folded into a consumer, or is a pure view. That is invisible in a
    /// post-hoc arena read, where an unwritten slot and a slot a kernel wrongly
    /// filled with zeros look identical; conflating the two produced three
    /// separate wrong diagnoses of one field divergence.
    step_nodes: Vec<NodeId>,
    /// Guard so the snapshot replay does not re-enter itself.
    in_snapshot: bool,
    /// Stop the schedule after this many steps (snapshot replay only).
    snapshot_stop: Option<usize>,
    input_offsets: HashMap<String, NodeId>,
    param_offsets: HashMap<String, NodeId>,
    /// One uniform buffer + bind group per dispatch step. Pre-allocated
    /// so run() just writes new bytes per step.
    uniforms: Vec<wgpu::Buffer>,
    bind_groups: Vec<wgpu::BindGroup>,
    /// Per-step metadata storage buffers, for the steps that need per-axis
    /// geometry their uniform cannot carry: `Transpose`, `Expand`, `IndexingNd`
    /// and `Reverse`. Indexed by each step's `meta_idx`.
    meta_buffers: Vec<wgpu::Buffer>,

    // ── Lazy dynamic-shape state ─────────────────────────────────
    /// The originally-supplied graph (pre-resolution). Only set when
    /// the input graph contained `Dim::Dynamic` entries — otherwise
    /// `None` and the compiled fields above are authoritative. On each
    /// `run()` we infer a `DimBinding` from the live input data, and
    /// if it differs from `last_binding` we re-resolve + recompile.
    unresolved: Option<Graph>,
    last_binding: Option<DimBinding>,
    /// Buffered params written via `set_param` / `set_param_bytes`
    /// before the first `run()`. Replayed against the freshly compiled
    /// arena once shapes resolve, and kept as the record every later
    /// rebind replays from.
    pending_params: HashMap<String, Vec<f32>>,
    pending_param_bytes: HashMap<String, Vec<u8>>,
    /// A param was written since the pending set was last replayed into the
    /// arena this executable holds. `set_param` only buffers while a graph is
    /// unresolved, so a write at an unchanged binding would never reach the
    /// device without this mark.
    pending_params_dirty: bool,
    /// The parameters a caller has handed over to this executable, by node — what says a
    /// graph's load is over, since nothing else marks its end. See
    /// [`WgpuExecutable::note_param_written`].
    written_params: HashSet<NodeId>,
    /// The byte ranges of each parameter written piece by piece, keyed by the parameter's
    /// storage offset: what lets a piece-wise upload complete when the pieces *cover* the
    /// parameter rather than when the piece holding its last byte happens to land. See
    /// [`WgpuExecutable::set_param_range`].
    range_coverage: HashMap<usize, Vec<(usize, usize)>>,
    /// Active-extent hint (PLAN L1). When set + every Step in the
    /// safe set, both the uniform write and the dispatch workgroup
    /// count are scaled by `actual / upper`. Otherwise full-extent.
    pub(crate) active_extent: Option<(usize, usize)>,
    /// Skip-redundant-uniform-writes guard. Each `run()` would
    /// otherwise re-`queue.write_buffer` ~115 per-step uniforms (one
    /// per dispatched op in BERT) even when their bytes are identical
    /// to the previous call's. At small batches, that fixed write +
    /// staging-copy overhead is the dominant cost. We track the last
    /// active-extent value the uniforms were written for; subsequent
    /// `run()`s with the same `active_extent` (and `recompile`-clean
    /// schedule) skip the entire uniform-write loop. `None` ⇒ never
    /// written; `Some(x)` ⇒ uniforms hold params for active_extent=x.
    uniforms_active_extent: Option<Option<(usize, usize)>>,
    /// Whether this graph may take the cooperative-matrix GEMM route for a multi-row GGUF
    /// multiply; fixed when the graph compiles.
    gemm_coop: bool,
    /// True when the schedule contains CoopF16Vk matmul.
    coop_f16_vk: bool,
    /// CoopF16Vk Param B offsets (f32 arena / 4) → param name for wide routing.
    coop_f16_b_param: HashMap<u32, String>,
    /// Param names flagged by the oscillation probe for wide f32 fallback.
    coop_f16_vk_wide_b: HashSet<String>,
    /// Wide f32 bind groups for CoopF16Vk steps (schedule index → bg).
    coop_f16_vk_wide_bind_groups: HashMap<usize, wgpu::BindGroup>,
    /// A's element offset in the f16 window a CoopF16Vk matmul step binds
    /// (schedule index → offset), written into `MatmulParams::_pad0`. The f32
    /// `a_off` is relative to the f32 arena window and is still what the wide
    /// f32 fallback reads; the two windows do not share an origin.
    coop_f16_vk_a_off: HashMap<usize, u32>,
    /// CoopF16Vk activation operands mirrored on the host each `run()` (f32+f16).
    coop_f16_host_activations: Vec<(NodeId, Activation, String)>,
    /// Last `set_param` f32 payload per name, for the host activation mirror — and for
    /// nothing else: [`Self::host_mirror_reads`] is the whole list of names this map ever
    /// holds, and `clone_for_cache` reads its parameters off the device instead. Empty
    /// wherever the mirror it feeds is empty, which is every adapter without the CoopF16Vk
    /// route (`collect_coop_f16_vk_mirror_activations` builds it only there): a host copy
    /// kept for it on any other adapter is retained for the life of the process and never
    /// read.
    stashed_params: HashMap<String, Vec<f32>>,
    /// Reused output readback staging (avoids per-run buffer alloc).
    readback_staging: std::sync::Mutex<Option<ReadbackStaging>>,
    /// Persistent tiny readback buffer for single scalar outputs.
    tiny_readback: Option<TinyReadbackStaging>,
    /// When set, `run_inner` dispatches + submits all compute but skips the
    /// blocking output readback (results stay in the arena). Read by the
    /// snapshot replay and by `RLX_BENCH_DISPATCH_ONLY`; a normal run leaves it
    /// false.
    dispatch_only: bool,
    /// Persistent KV inputs (host staging uploaded each run).
    gpu_handles: HashMap<String, Vec<f32>>,
    gpu_handle_feeds: HashMap<String, usize>,
    /// Inputs copied aside by `save_inputs`: the copy, and each slot's
    /// (arena offset, byte length, offset in the copy).
    saved_inputs: Option<(wgpu::Buffer, Vec<(usize, u64, u64)>)>,
    /// Arena input slots authoritative — skip host KV mirror each decode step.
    gpu_handle_resident: HashSet<String>,
    /// Resident-KV row feeds: handle name -> where its new row comes from and how its rows are
    /// addressed. See `register_kv_row_feed`.
    kv_row_feeds: HashMap<String, KvRowFeed>,
    /// State blocks fed back after a step: `(handle, graph output)` in registration order, so a
    /// step's copies are submitted in the same order every time. A family of its own, so the
    /// key/value feed's work is exactly what it was.
    state_feeds: Vec<(String, usize)>,
    /// Bounce buffer for device-side row moves — WebGPU refuses same-buffer copies, so a row goes
    /// arena -> here -> arena. `feed_kv_row` and a `BufferCopyRows` step both use it; cached and
    /// grown on demand rather than allocated per move (28 layers x every token otherwise).
    copy_staging: Option<wgpu::Buffer>,
    pending_read_indices: Option<Vec<usize>>,
    /// Runtime-mutable RNG policy for [`Step::RngNormalHost`] / [`Step::RngUniformHost`].
    rng: std::sync::Arc<std::sync::RwLock<mahbot_rlx_ir::RngOptions>>,
    /// Schedule indices that only pack Param/Constant subgraphs (F5 weight
    /// Concat, static Expand, …). Executed on the first `run()`, then skipped
    /// so the NFE loop stays device-resident like ORT I/O binding. Safe because
    /// the memory planner pins those packed tensors through graph end (see
    /// `extend_static_weight_pack_liveness`).
    static_once_steps: HashSet<usize>,
    /// The packed multiply's per-dispatch setup, kept across frames: the same
    /// step rebuilds the same uniform and bind group every frame otherwise
    /// (~5.7 µs an op over ~516 one-row ops a frame, and ~141 multi-row ones a
    /// decode step).
    gemv_setup: crate::gguf_gpu::GemvSetupCache,
    static_once_done: bool,
    /// Steps the per-binding-ceiling rule routed to the host route. Non-zero
    /// means the graph's arena exceeded the device's per-binding limit and at
    /// least one absolute-addressing op was computed on the host instead of
    /// through a re-based window. See `lower::should_host_at_ceiling`.
    ceiling_hosted: usize,
    /// Convs whose shape qualified for im2col but which took the direct/tiled route
    /// for a reason the shapes alone do not settle — counted where that route is
    /// decided, in the `Op::Conv` arm of `crate::backend::compile`, so a term added
    /// there cannot leave the count behind.
    im2col_fallbacks: usize,
    /// Convs whose shape is the cooperative implicit-GEMM route's class
    /// (`ConvImplicitShape`) but which kept the im2col/tiled/direct routing, for
    /// one of the five terms the shape does not settle: the umbrella switch
    /// `RLX_WGPU_CONV_IM2COL`, the route's own `RLX_WGPU_CONV_IMPLICIT=0`, an
    /// adapter without the entry, a weight parked in the weight buffer, an arena
    /// that does not bind whole. Counted where the route is decided, in the
    /// `Op::Conv` arm of `crate::backend::compile`, so no route that was not taken
    /// has to be inferred from a timing.
    conv1d_implicit_declines: usize,
    /// Many-row attention steps this compile sent to the fused kernel for want of
    /// a window over the route's regions — the one term of the route decision the
    /// graph's shapes do not settle (an arena addressed in stripes rather than
    /// whole, or one whose bind window does not reach the plan's regions). Reaching
    /// it takes an arena larger than what the adapter binds at once — 4 GiB on the
    /// adapter this crate is measured on, so nothing in its suite counts one, and a
    /// striped arena hosts a straddling attention step before the decision. Counted
    /// where the step is lowered, so a graph that is declined says so instead of
    /// leaving the route to be inferred from a timing: the schedule report prints
    /// the count, and the arm's attention debug print names which term it was.
    attention_window_declines: usize,
    /// Dense square and causal-window attention steps this compile kept on another
    /// arrangement because the band kernel's admission refused their shapes (a head
    /// width with no whole-row form at either workgroup width, a KV-head count
    /// that does not divide the head count, or a dispatch grid over the
    /// per-dimension cap) where the cooperative form was not booked for them.
    /// Every term is the graph's own, so the count is a count of geometry rather
    /// than of an adapter; the schedule report prints it and the arm's attention
    /// debug print names the conjunct per step, so the fallback is visible
    /// instead of silent.
    attention_band_declines: usize,
    /// Dense square attention steps the cooperative form's admission took but this
    /// compile could not lower onto it: an adapter that does not build
    /// `matmul_coop_f16_f32acc`, a device probe that has not shown it computes
    /// `a·b`, a bind window that does not reach the plan's regions, an output slot
    /// on a dense Q's bytes (which the route's later chunks would read after the
    /// first chunk wrote them), or one of the two switches that decline the form
    /// (`RLX_WGPU_NO_DENSE_COOP`, `RLX_WGPU_MATMUL_F32_ONLY`). Those are device,
    /// memory, aliasing and switch terms rather than shapes, so the count says so;
    /// the schedule report prints it and the arm's attention debug print names the
    /// route.
    attention_dense_coop_declines: usize,
}

/// Where a resident plane's new row comes from, and how the plane's rows are addressed.
struct KvRowFeed {
    output: usize,
    /// Row `p` lands at `p % ring`, the slots the plane's mask can still show; `None` keeps row
    /// index and position the same. Only a single-plane row feed registers a ring: the lane feed's
    /// destinations are lane-major, so a ringed handle must never be fed through it.
    ring: Option<NonZeroUsize>,
}

mod attention_route;
mod compile;
mod copy_route;
mod dispatch;
mod helpers;
mod host_plan;
mod run;
mod run_report;
mod set;
/// Static-string label for each Step variant — used by the Perfetto
/// trace layer (PLAN L3) to mark per-step events without allocating.
mod step;
mod test;

pub(crate) use copy_route::*;
/// The coop-GEMM admission and the absolute f32 pin, public because
/// `mahbot-inference` asks the backend which multiplies this kernel serves
/// instead of restating 64/64/32, and must agree with the pin when it reports a
/// route.
pub use helpers::coop_f16_f32acc_admits;
pub use helpers::f32_matmul_pinned;
pub(crate) use helpers::*;
pub(crate) use host_plan::plan as host_plan;
pub use host_plan::{HostBatch, HostGroup, HostIo, HostPlan, Region};
pub(crate) use run_report::*;
pub(crate) use step::*;

/// The many-row attention route's query-row floor and the decode form's
/// key-range split predicate: public because the crate's integration tests are
/// external and read them to place their shapes on either side.
pub use attention_route::{
    ATTENTION_DECOMPOSE_MIN_Q, DENSE_COOP_CHUNK_ROWS, DENSE_COOP_MIN_Q,
    attention_decode_key_splits, dense_attention_key_limit,
};

/// The run report's marks handle, public only because the `gguf_gpu` entry
/// points that take it are: the crate's integration tests are external and
/// cannot name a crate-private type.
pub use run_report::PassMarks;

/// Process-wide count of packed-BF16 (`matmul_bf16w`) matmul dispatches.
/// Test/telemetry hook proving the packed path was actually taken.
pub(crate) static BF16_PACKED_DISPATCHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Increment the packed-BF16 dispatch counter (called from the run loop).
#[inline]
pub(crate) fn bf16_packed_dispatch_inc() {
    BF16_PACKED_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Total packed-BF16 matmul dispatches since process start.
pub fn bf16_packed_dispatch_count() -> u64 {
    BF16_PACKED_DISPATCHES.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) static COOP_F32_DISPATCHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

#[inline]
pub(crate) fn coop_f32_dispatch_inc() {
    COOP_F32_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub fn coop_f32_dispatch_count() -> u64 {
    COOP_F32_DISPATCHES.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) static COOP_F32_DIRECT_DISPATCHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

#[inline]
pub(crate) fn coop_f32_direct_dispatch_inc() {
    COOP_F32_DIRECT_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub fn coop_f32_direct_dispatch_count() -> u64 {
    COOP_F32_DIRECT_DISPATCHES.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) static COOP_F16_F32ACC_DISPATCHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

#[inline]
pub(crate) fn coop_f16_f32acc_dispatch_inc() {
    COOP_F16_F32ACC_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub fn coop_f16_f32acc_dispatch_count() -> u64 {
    COOP_F16_F32ACC_DISPATCHES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Process-wide count of `queue.submit` calls `src/` makes. A new site in `src/` must be annotated
/// too, or a pin that brackets a forward pass reads a count that silently missed it — that
/// completeness is a handoff statement, not a gate.
pub(crate) static DEVICE_SUBMITS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

pub(crate) static DEVICE_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
pub(crate) fn note_device_submit() {
    DEVICE_SUBMITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_device_wait() {
    DEVICE_WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub fn device_submit_count() -> u64 {
    DEVICE_SUBMITS.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn device_wait_count() -> u64 {
    DEVICE_WAITS.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn reset_device_counts() {
    DEVICE_SUBMITS.store(0, std::sync::atomic::Ordering::Relaxed);
    DEVICE_WAITS.store(0, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) static VEC4_MOVES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
pub(crate) fn note_vec4_move() {
    VEC4_MOVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub fn vec4_move_count() -> u64 {
    VEC4_MOVES.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn reset_vec4_move_count() {
    VEC4_MOVES.store(0, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) static NORM_VEC4: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
pub(crate) fn note_norm_vec4() {
    NORM_VEC4.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub fn norm_vec4_count() -> u64 {
    NORM_VEC4.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn reset_norm_vec4_count() {
    NORM_VEC4.store(0, std::sync::atomic::Ordering::Relaxed);
}

enum LocatedRow<'a> {
    Mirror(&'a [f32]),
    /// A row in the arena: its byte offset and length, and the slot's element width — a half plane's
    /// row is read as f16 and widened on the way out.
    Arena {
        byte_off: usize,
        len: usize,
        width: usize,
    },
}

impl WgpuExecutable {
    fn staging(&self) -> std::sync::MutexGuard<'_, Option<ReadbackStaging>> {
        self.readback_staging
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn read_f32(&self, device: &wgpu::Device, queue: &wgpu::Queue, id: NodeId) -> Vec<f32> {
        let mut staging = self.staging();
        self.arena
            .read_f32_with_staging(device, queue, id, &mut staging)
    }

    pub(crate) fn lazy_compile_for_inputs(&mut self, inputs: &[(&str, &[f32])]) {
        let unresolved = self
            .unresolved
            .as_ref()
            .expect("lazy_compile_for_inputs called without an unresolved graph");
        let binding = infer_bindings_from_f32_inputs(unresolved, inputs)
            .expect("mahbot-rlx-wgpu lazy compile: could not infer DimBinding from inputs");

        // No-op if shapes haven't changed since the last compile — apart from a param written since the
        // last replay, which is buffered rather than written and would otherwise never reach this arena.
        if let Some(prev) = &self.last_binding
            && same_binding(prev, &binding)
        {
            if self.pending_params_dirty {
                self.replay_pending_params();
            }
            return;
        }

        let resolved = bind_graph(unresolved, &binding);
        let original = self.unresolved.take();

        let fresh = Self::compile_static_inner(resolved, self.rng.clone(), self.gemm_coop);

        self.graph = fresh.graph;
        self.arena = fresh.arena;
        self.dequant_slab = fresh.dequant_slab;
        self.gdn_scratch_off = fresh.gdn_scratch_off;
        self.schedule = fresh.schedule;
        self.ceiling_hosted = fresh.ceiling_hosted;
        self.im2col_fallbacks = fresh.im2col_fallbacks;
        self.conv1d_implicit_declines = fresh.conv1d_implicit_declines;
        self.attention_window_declines = fresh.attention_window_declines;
        self.attention_band_declines = fresh.attention_band_declines;
        self.attention_dense_coop_declines = fresh.attention_dense_coop_declines;
        self.input_offsets = fresh.input_offsets;
        // The arena is this compile's, and a resident handle's host mirror was emptied when its rows
        // became resident — so this executable no longer holds those rows, and must not answer as if it
        // did.
        self.gpu_handle_resident.clear();
        self.gpu_handles.retain(|_, rows| !rows.is_empty());
        self.param_offsets = fresh.param_offsets;
        self.uniforms = fresh.uniforms;
        self.bind_groups = fresh.bind_groups;
        self.meta_buffers = fresh.meta_buffers;
        self.last_binding = Some(binding);
        self.uniforms_active_extent = None;
        self.gemm_coop = fresh.gemm_coop;
        self.coop_f16_vk = fresh.coop_f16_vk;
        self.coop_f16_b_param = fresh.coop_f16_b_param;
        self.coop_f16_vk_wide_bind_groups = fresh.coop_f16_vk_wide_bind_groups;
        self.coop_f16_vk_a_off = fresh.coop_f16_vk_a_off;
        self.coop_f16_host_activations = fresh.coop_f16_host_activations;
        let mirrored: HashSet<&str> = self
            .coop_f16_host_activations
            .iter()
            .map(|(_, _, src)| src.as_str())
            .collect();
        self.stashed_params
            .retain(|name, _| mirrored.contains(name.as_str()));
        self.gemv_setup = fresh.gemv_setup;

        self.replay_pending_params();
        self.unresolved = original;
    }

    fn replay_pending_params(&mut self) {
        let original = self.unresolved.take();
        let params = std::mem::take(&mut self.pending_params);
        let bytes = std::mem::take(&mut self.pending_param_bytes);
        for (name, data) in &params {
            self.set_param(name, data);
        }
        for (name, data) in &bytes {
            self.set_param_bytes(name, data);
        }
        self.pending_params = params;
        self.pending_param_bytes = bytes;
        self.pending_params_dirty = false;
        self.unresolved = original;
    }

    pub fn rng(&self) -> mahbot_rlx_ir::RngOptions {
        *self.rng.read().expect("rng lock")
    }

    pub(crate) fn deferred(
        graph: Graph,
        rng: std::sync::Arc<std::sync::RwLock<mahbot_rlx_ir::RngOptions>>,
        gemm_coop: bool,
    ) -> Self {
        let dev = wgpu_device().expect("mahbot-rlx-wgpu: no compatible adapter found");
        let placeholder = dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mahbot-rlx-wgpu deferred placeholder"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let arena = Arena {
            buffer: placeholder,
            extra_shards: Vec::new(),
            shard_size: 0,
            f16_mirror: crate::buffer::F16Mirror::refused(),
            bf16_weight_buffer: None,
            bf16_packed_nodes: std::collections::HashSet::new(),
            half: std::collections::HashSet::new(),
            packed: std::collections::HashSet::new(),
            offsets: HashMap::new(),
            lens: HashMap::new(),
            size: 0,
            scratch_off: 0,
            scratch_bytes: 0,
            weight_buffer: None,
            weight_extra_shards: Vec::new(),
            weight_shard_size: 0,
            weight_offsets: HashMap::new(),
            weight_share: None,
            weight_written: std::sync::Mutex::new(HashSet::new()),
            plan_slots: HashMap::new(),
            in_place: None,
            param_slots: HashMap::new(),
        };
        Self {
            graph: graph.clone(),
            arena,
            dequant_slab: crate::gguf_gpu::DequantSlab::None,
            gdn_scratch_off: 0,
            schedule: Vec::new(),
            step_nodes: Vec::new(),
            in_snapshot: false,
            snapshot_stop: None,
            input_offsets: HashMap::new(),
            param_offsets: HashMap::new(),
            uniforms: Vec::new(),
            bind_groups: Vec::new(),
            meta_buffers: Vec::new(),
            unresolved: Some(graph),
            last_binding: None,
            pending_params: HashMap::new(),
            pending_param_bytes: HashMap::new(),
            pending_params_dirty: false,
            written_params: HashSet::new(),
            range_coverage: HashMap::new(),
            active_extent: None,
            uniforms_active_extent: None,
            gemm_coop,
            coop_f16_vk: false,
            coop_f16_b_param: HashMap::new(),
            coop_f16_vk_wide_b: HashSet::new(),
            coop_f16_vk_wide_bind_groups: HashMap::new(),
            coop_f16_vk_a_off: HashMap::new(),
            coop_f16_host_activations: Vec::new(),
            stashed_params: HashMap::new(),
            readback_staging: std::sync::Mutex::new(None),
            tiny_readback: None,
            dispatch_only: false,
            gpu_handles: HashMap::new(),
            gpu_handle_feeds: HashMap::new(),
            saved_inputs: None,
            gpu_handle_resident: HashSet::new(),
            kv_row_feeds: HashMap::new(),
            state_feeds: Vec::new(),
            copy_staging: None,
            pending_read_indices: None,
            rng,
            static_once_steps: HashSet::new(),
            gemv_setup: crate::gguf_gpu::GemvSetupCache::default(),
            static_once_done: false,
            ceiling_hosted: 0,
            im2col_fallbacks: 0,
            conv1d_implicit_declines: 0,
            attention_window_declines: 0,
            attention_band_declines: 0,
            attention_dense_coop_declines: 0,
        }
    }

    pub(crate) fn all_safe_for_active(&self) -> bool {
        self.schedule.iter().all(|s| s.safe_for_active_extent())
    }

    /// The active extent (PLAN L1) actually in force: the requested one, or none
    /// at all when any step in the schedule cannot honour it (the mode is
    /// all-or-nothing). Both readers — the run loop and the fed-handle copy — must
    /// agree on it: a copy sized from the *requested* extent while the run wrote the
    /// *full* one would leave a stale tail.
    pub(crate) fn active_extent_in_effect(&self) -> Option<(usize, usize)> {
        self.active_extent.filter(|_| self.all_safe_for_active())
    }

    /// Rewrite the draw seeds of this executable's `Sample` steps, in schedule
    /// order — the one per-run knob a sampling graph needs, since `Op::Sample`'s
    /// seed is a uniform word and not a pipeline constant.
    ///
    /// Answers `false` (writing nothing) when the schedule's `Sample` count is
    /// not `seeds.len()` or the device is gone, so a graph whose sampler lowered
    /// to `Argmax` — greedy draws, `temperature <= 0` or `top_k == 1` — is asked
    /// with an empty slice rather than silently keeping a stale seed. The seeds
    /// reach the device here — the two words of each `Sample`'s uniform, not the
    /// whole struct — because `run` skips its whole uniform loop when the active
    /// extent is unchanged, so a seed change would otherwise never arrive.
    pub fn set_sample_seeds(&mut self, seeds: &[u64]) -> bool {
        let count = self
            .schedule
            .iter()
            .filter(|s| matches!(s, Step::Sample { .. }))
            .count();
        if count != seeds.len() {
            return false;
        }
        let Some(dev) = wgpu_device() else {
            return false;
        };
        let mut i = 0;
        let mut gpu_ui = 0usize;
        for step in &mut self.schedule {
            // The run loop's own cursor rule: a step that owns no uniform slot is
            // skipped, and every step that owns one advances the cursor.
            if !step_owns_slot(step) {
                continue;
            }
            if let Step::Sample { params } = step {
                let seed = seeds[i];
                params.seed_lo = seed as u32;
                params.seed_hi = (seed >> 32) as u32;
                // Only the seed's two words: the rest of the uniform — `outer`
                // above all, which the run loop writes scaled to the active
                // extent — holds what the last run left there, and rewriting the
                // whole struct here would restore the full extent it trimmed.
                let at = std::mem::offset_of!(crate::kernels::SampleParams, seed_lo) as u64;
                dev.queue.write_buffer(
                    &self.uniforms[gpu_ui],
                    at,
                    bytemuck::cast_slice(&[params.seed_lo, params.seed_hi]),
                );
                i += 1;
            }
            gpu_ui += 1;
        }
        true
    }

    /// Steps the per-binding-ceiling rule routed to the host route. Non-zero means
    /// the graph's arena exceeded the device's per-binding limit (or a parameter
    /// was parked in the weight buffer) and at least one absolute-addressing op
    /// was computed on the host instead of through a re-based window. Exposed so a
    /// caller (and the regression test) can observe the route rather than infer it
    /// from timing.
    pub fn ceiling_hosted_steps(&self) -> usize {
        self.ceiling_hosted
    }

    /// Convs whose shape qualified for the im2col route but which took the
    /// direct/tiled route for a reason the shapes alone do not settle (see the
    /// `Op::Conv` arm of `crate::backend::compile`, where the count is taken).
    /// Exposed so the fallback is observable — the schedule report prints it, and the
    /// route tests assert both arms of it, zero on a graph that binds and parks nothing
    /// and the qualifying conv's own count where it does — instead of the route that
    /// was *not* taken having to be inferred from a timing.
    pub fn im2col_fallbacks(&self) -> usize {
        self.im2col_fallbacks
    }

    /// Many-row attention steps this compile kept on the fused kernel for want of
    /// a window over the route's regions (see the field of the same name). Every
    /// other term of that decision is the graph's own, so a non-zero count is the
    /// arena and not the geometry; the schedule report prints it, and the lowering's
    /// attention debug print says which term it was, for the step's own addresses.
    pub fn attention_window_declines(&self) -> usize {
        self.attention_window_declines
    }

    /// Dense square and causal-window attention steps this compile kept on another
    /// arrangement because the band kernel's admission refused their shapes and the
    /// cooperative form was not booked for them (see the field of the same name). A
    /// non-zero count is geometry the band route could not hold, never an adapter
    /// term; the schedule report prints it.
    pub fn attention_band_declines(&self) -> usize {
        self.attention_band_declines
    }

    /// Dense square attention steps whose shapes the cooperative form admits but
    /// which this compile kept on another arrangement (see the field of the same
    /// name). Device, arena and switch terms only, never geometry; the schedule
    /// report prints it.
    pub fn attention_dense_coop_declines(&self) -> usize {
        self.attention_dense_coop_declines
    }

    /// Debug helper: run forward, then read every node slot back and
    /// report the first node whose output contains a NaN, plus a
    /// summary of the *previous* finite node's value range so the
    /// caller can see the input that broke. Slow — diagnosis only.
    pub fn debug_first_nan_node(
        &mut self,
        inputs: &[(&str, &[f32])],
    ) -> Option<(usize, String, String)> {
        let _ = self.run(inputs);
        let dev = wgpu_device().expect("mahbot-rlx-wgpu: device gone");
        let mut prev_summary = String::from("(none)");
        for (i, node) in self.graph.nodes().iter().enumerate() {
            if !self.arena.has(node.id) {
                continue;
            }
            let elems = node.shape.num_elements().unwrap_or(0);
            if elems == 0 {
                continue;
            }
            let data = self.read_f32(&dev.device, &dev.queue, node.id);
            let nan_count = data.iter().filter(|v| v.is_nan()).count();
            let inf_count = data.iter().filter(|v| v.is_infinite()).count();
            if nan_count > 0 || inf_count > 0 {
                return Some((i, format!("{:?}", node.op), prev_summary));
            }
            let max = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let min = data.iter().copied().fold(f32::INFINITY, f32::min);
            let abs_max = data.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
            prev_summary = format!(
                "node #{i} {:?} shape={:?}  min={min:.6e} max={max:.6e} |max|={abs_max:.6e}",
                node.op,
                node.shape
                    .dims()
                    .iter()
                    .map(|d| format!("{d:?}"))
                    .collect::<Vec<_>>()
            );
        }
        None
    }

    pub fn output_dtypes(&self) -> Vec<mahbot_rlx_ir::DType> {
        self.graph
            .outputs
            .iter()
            .map(|&id| self.graph.node(id).shape.dtype())
            .collect()
    }

    pub(crate) fn dump_node_stats_if_requested(&self, dev: &crate::device::WgpuDevice) {
        if !mahbot_rlx_ir::env::flag("RLX_WGPU_DUMP_NODES") {
            return;
        }
        let flat_probe = mahbot_rlx_ir::env::parse_or::<usize>("RLX_WGPU_DUMP_FLAT", usize::MAX);
        let limit = mahbot_rlx_ir::env::parse_or("RLX_WGPU_DUMP_NODES_LIMIT", 40usize);
        let from_end = mahbot_rlx_ir::env::flag("RLX_WGPU_DUMP_TAIL");
        eprintln!("[rlx-wgpu-dump] per-node max |x| (limit={limit}, from_end={from_end})");
        let mut candidates: Vec<(usize, &mahbot_rlx_ir::Node)> = self
            .graph
            .nodes()
            .iter()
            .enumerate()
            .filter(|(_, node)| {
                if !self.arena.has(node.id) {
                    return false;
                }
                if let Some(spec) = mahbot_rlx_ir::env::var("RLX_WGPU_DUMP_IDS") {
                    let want: std::collections::HashSet<u32> = spec
                        .split(',')
                        .filter_map(|s| s.trim().parse().ok())
                        .collect();
                    return want.contains(&node.id.0);
                }
                !matches!(
                    node.op,
                    mahbot_rlx_ir::Op::Input { .. }
                        | mahbot_rlx_ir::Op::Param { .. }
                        | mahbot_rlx_ir::Op::Constant { .. }
                        | mahbot_rlx_ir::Op::Cast { .. }
                )
            })
            .collect();
        if from_end {
            candidates.reverse();
        }
        for (shown, (i, node)) in candidates.into_iter().take(limit).enumerate() {
            let _ = shown;
            let data = self.read_f32(&dev.device, &dev.queue, node.id);
            let max = data.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let nz = data.iter().filter(|&&v| v != 0.0).count();
            let flat_s = if flat_probe < data.len() {
                format!(" flat[{flat_probe}]={:.6}", data[flat_probe])
            } else {
                String::new()
            };
            let written = self.step_nodes.contains(&node.id);
            eprintln!(
                "  [{i:>3}] {:?} id={:?} off={} max={max:.6} nonzero={}/{}{flat_s}{}",
                node.op,
                node.id,
                self.arena.offset(node.id),
                nz,
                data.len(),
                if written {
                    ""
                } else {
                    "  [no writer: elided/fused/view]"
                }
            );
            if mahbot_rlx_ir::env::flag("RLX_WGPU_DUMP_INPUTS") {
                for (j, &inp) in node.inputs.iter().enumerate() {
                    if self.arena.has(inp) {
                        let d = self.read_f32(&dev.device, &dev.queue, inp);
                        let mx = d.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                        eprintln!(
                            "       in[{j}] {:?} op={:?} off={} max={mx:.6} n={}",
                            inp,
                            self.graph.node(inp).op,
                            self.arena.offset(inp),
                            d.len()
                        );
                    }
                }
            }
        }
    }

    /// Scan node outputs for non-finite values when requested. Call after any readback staging has
    /// been decoded/unmapped: the scan reads through the same shared staging buffer.
    pub(crate) fn debug_scans_after_run(&self, dev: &crate::device::WgpuDevice) {
        self.dump_node_stats_if_requested(dev);
        let scanner = {
            let s = mahbot_rlx_ir::numeric_check::DebugScanner::from_env("wgpu");
            if s.enabled() {
                Some(s)
            } else if mahbot_rlx_ir::env::flag("RLX_WGPU_NAN_TRACE") {
                Some(mahbot_rlx_ir::numeric_check::DebugScanner::with_mode(
                    mahbot_rlx_ir::numeric_check::DebugMode::Warn,
                    "wgpu",
                ))
            } else {
                None
            }
        };
        if let Some(scanner) = scanner {
            let mut found = false;
            for node in self.graph.nodes() {
                if !self.arena.has(node.id)
                    || matches!(
                        node.op,
                        mahbot_rlx_ir::Op::Input { .. }
                            | mahbot_rlx_ir::Op::Param { .. }
                            | mahbot_rlx_ir::Op::Constant { .. }
                    )
                {
                    continue;
                }
                let out = self.read_f32(&dev.device, &dev.queue, node.id);
                let mut owned: Vec<(mahbot_rlx_ir::NodeId, Vec<f32>)> = Vec::new();
                for &inp in &node.inputs {
                    let ish = self.graph.node(inp).shape.dtype();
                    if self.arena.has(inp)
                        && !matches!(ish, mahbot_rlx_ir::DType::U8 | mahbot_rlx_ir::DType::I8)
                    {
                        owned.push((inp, self.read_f32(&dev.device, &dev.queue, inp)));
                    }
                }
                let inrefs: Vec<(mahbot_rlx_ir::NodeId, &[f32])> =
                    owned.iter().map(|(id, v)| (*id, v.as_slice())).collect();
                if scanner.check(&self.graph, node.id, &out, &inrefs).is_some() {
                    found = true;
                    break; // first bad in topo order is the origin
                }
            }
            if !found {
                eprintln!("rlx nan-check [wgpu]: clean run — no NaN/Inf");
            }
        }
    }

    fn can_bind_gpu_handle(&self, name: &str) -> bool {
        self.input_offsets.contains_key(name)
    }

    pub fn bind_gpu_handle(&mut self, name: &str, data: &[f32]) -> bool {
        if !self.can_bind_gpu_handle(name) {
            return false;
        }
        self.gpu_handle_resident.remove(name);
        self.gpu_handles.insert(name.to_string(), data.to_vec());
        true
    }

    /// Whether this executable holds `name`'s rows as a GPU handle at all: a host copy of them, or —
    /// once they are resident — the mark left where the mirror was emptied because the arena's rows
    /// became the authoritative ones.
    pub fn has_gpu_handle(&self, name: &str) -> bool {
        self.gpu_handles.contains_key(name)
    }

    /// The whole handle on the host, or `None` — never an empty tensor — for a handle whose rows this
    /// executable no longer holds.
    pub fn read_gpu_handle(&self, name: &str) -> Option<Vec<f32>> {
        if let Some(id) = self.resolve_handle_slot(name) {
            let dev = wgpu_device()?;
            return Some(self.read_f32(&dev.device, &dev.queue, id));
        }
        // No slot: the host mirror is the answer, and an empty one is a refusal, not a zero-element
        // tensor.
        self.gpu_handles
            .get(name)
            .filter(|rows| !rows.is_empty())
            .cloned()
    }

    fn resolve_handle_slot(&self, name: &str) -> Option<NodeId> {
        if let Some(id) = self
            .gpu_handle_feeds
            .get(name)
            .and_then(|&out_idx| self.graph.outputs.get(out_idx).copied())
            .filter(|id| self.arena.has(*id))
        {
            return Some(id);
        }
        if self.gpu_handle_resident.contains(name) {
            return self
                .input_offsets
                .get(name)
                .copied()
                .filter(|id| self.arena.has(*id));
        }
        None
    }

    fn locate_handle_row(
        &self,
        name: &str,
        row: usize,
        row_inner: usize,
    ) -> Option<LocatedRow<'_>> {
        let Some(id) = self.resolve_handle_slot(name) else {
            let (start, end) = Self::row_bounds(row, row_inner)?;
            let mirror = self.gpu_handles.get(name)?;
            let declared = mahbot_rlx_ir::span::declared_extent_elems(
                &self.graph,
                *self.input_offsets.get(name)?,
                mirror.len(),
            );
            if end > declared {
                return None;
            }
            return Some(LocatedRow::Mirror(&mirror[start..end]));
        };
        let (byte_off, len) = self.arena_row_range(id, row, row_inner)?;
        Some(LocatedRow::Arena {
            byte_off,
            len,
            width: self.arena.elem_bytes(id),
        })
    }

    fn row_bounds(row: usize, row_inner: usize) -> Option<(usize, usize)> {
        if row_inner == 0 {
            return None;
        }
        let start = row.checked_mul(row_inner)?;
        Some((start, start.checked_add(row_inner)?))
    }

    fn arena_row_range(&self, id: NodeId, row: usize, row_inner: usize) -> Option<(usize, usize)> {
        self.arena_span_range(id, row.checked_mul(row_inner)?, row_inner)
    }

    fn arena_span_range(&self, id: NodeId, start: usize, len: usize) -> Option<(usize, usize)> {
        if len == 0 {
            return None;
        }
        if start.checked_add(len)? > self.extent_elems(id) {
            return None;
        }
        let width = self.arena.elem_bytes(id);
        Some((self.arena.offset(id) + start * width, len * width))
    }

    pub fn read_gpu_handle_row(
        &self,
        name: &str,
        row: usize,
        row_inner: usize,
    ) -> Option<Vec<f32>> {
        self.read_gpu_handle_rows(&[(name, row, row_inner)])
            .pop()
            .flatten()
    }

    pub fn read_gpu_handle_spans(&self, spans: &[(&str, usize, usize)]) -> Vec<Option<Vec<u8>>> {
        let mut answers: Vec<Option<Vec<u8>>> = Vec::with_capacity(spans.len());
        let mut pending: Vec<(usize, usize, usize)> = Vec::new();
        for &(name, elem_start, elems) in spans {
            if let Some(id) = self.resolve_handle_slot(name) {
                if elems == 0 {
                    answers.push((elem_start <= self.extent_elems(id)).then(Vec::new));
                    continue;
                }
                match self.arena_span_range(id, elem_start, elems) {
                    Some((byte_off, byte_len)) => {
                        let slot = answers.len();
                        answers.push(None);
                        pending.push((slot, byte_off, byte_len));
                    }
                    None => answers.push(None),
                }
                continue;
            }
            let bytes = self.input_offsets.get(name).and_then(|&id| {
                let mirror = self.gpu_handles.get(name)?;
                let node = self.graph.node(id);
                let slot_bytes = (self.arena.has(id) && self.arena.elem_bytes(id) == 2)
                    .then(|| self.arena.len_of(id));
                let dtype = mahbot_rlx_ir::span::span_storage_dtype(
                    node.shape.dtype(),
                    node.shape.num_elements().unwrap_or(0),
                    slot_bytes,
                )?;
                let end = elem_start.checked_add(elems)?;
                if end > mahbot_rlx_ir::span::declared_extent_elems(&self.graph, id, mirror.len()) {
                    return None;
                }
                mahbot_rlx_ir::span::narrow_span_bytes(&mirror[elem_start..end], dtype)
            });
            answers.push(bytes);
        }
        if !pending.is_empty() {
            let Some(dev) = wgpu_device() else {
                return answers;
            };
            let ranges: Vec<(usize, usize)> =
                pending.iter().map(|&(_, off, len)| (off, len)).collect();
            let mut staging = self.staging();
            let read = self
                .arena
                .read_bytes_ranges(&dev.device, &dev.queue, &ranges, &mut staging);
            assert_eq!(
                read.len(),
                ranges.len(),
                "mahbot-rlx-wgpu: a span readback answered {} of {} ranges",
                read.len(),
                ranges.len()
            );
            for (&(slot, _, _), bytes) in pending.iter().zip(read) {
                answers[slot] = Some(bytes);
            }
        }
        answers
    }

    pub fn read_gpu_handle_rows(&self, rows: &[(&str, usize, usize)]) -> Vec<Option<Vec<f32>>> {
        let mut answers: Vec<Option<Vec<f32>>> = Vec::with_capacity(rows.len());
        let mut ranges: Vec<(usize, usize, usize)> = Vec::new();
        let mut slots: Vec<usize> = Vec::new();
        for &(name, row, row_inner) in rows {
            match self.locate_handle_row(name, row, row_inner) {
                None => answers.push(None),
                Some(LocatedRow::Mirror(mirror)) => answers.push(Some(mirror.to_vec())),
                Some(LocatedRow::Arena {
                    byte_off,
                    len,
                    width,
                }) => {
                    slots.push(answers.len());
                    answers.push(None);
                    ranges.push((byte_off, len, width));
                }
            }
        }
        if !ranges.is_empty() {
            // A device torn down between calls answers nothing, like a row it refuses, and the caller falls
            // back.
            let Some(dev) = wgpu_device() else {
                return answers;
            };
            let mut staging = self.staging();
            let read = self
                .arena
                .read_f32_ranges(&dev.device, &dev.queue, &ranges, &mut staging);
            // One answer per range, or the slots left `None` below would read as requests the batch refused.
            assert_eq!(
                read.len(),
                ranges.len(),
                "mahbot-rlx-wgpu: a row readback answered {} of {} ranges",
                read.len(),
                ranges.len()
            );
            for (&slot, row) in slots.iter().zip(read) {
                answers[slot] = Some(row);
            }
        }
        answers
    }

    pub fn read_output_row(
        &self,
        out_idx: usize,
        row: usize,
        row_inner: usize,
    ) -> Option<Vec<f32>> {
        let id = *self.graph.outputs.get(out_idx)?;
        let (byte_off, len) = self.arena_row_range(id, row, row_inner)?;
        let dev = wgpu_device()?;
        let mut staging = self.staging();
        self.arena
            .read_f32_ranges(
                &dev.device,
                &dev.queue,
                &[(byte_off, len, self.arena.elem_bytes(id))],
                &mut staging,
            )
            .pop()
    }
    /// Raw bytes of an output slot, for a caller that reads a packed output whose bytes have no f32
    /// reading. Mirrors [`Self::read_output_row`]'s slot: the planner places a view on its root's.
    pub fn read_output_bytes(&self, out_idx: usize) -> Option<(Vec<u8>, mahbot_rlx_ir::DType)> {
        let id = *self.graph.outputs.get(out_idx)?;
        if !self.arena.has(id) {
            return None;
        }
        let off = self.arena.offset(id);
        let len = self.arena.len_of(id);
        let dev = wgpu_device()?;
        Some((
            self.arena
                .read_bytes_range(&dev.device, &dev.queue, off, len),
            self.graph.node(id).shape.dtype(),
        ))
    }

    /// The extent the node behind `id` declares, in the slot's own elements, never more than `held` —
    /// the slot or mirror that carries its rows: an unresolved shape leaves the carrier itself as the
    /// extent.
    fn extent_elems(&self, id: NodeId) -> usize {
        let slot = if self.arena.has(id) {
            self.arena.len_of(id) / self.arena.elem_bytes(id)
        } else {
            0
        };
        mahbot_rlx_ir::span::declared_extent_elems(&self.graph, id, slot)
    }

    pub fn clone_for_cache(&self) -> Self {
        let graph = self
            .unresolved
            .clone()
            .unwrap_or_else(|| self.graph.clone());
        let mut exe = Self::compile_rng_with_gemm_coop(graph, self.rng(), self.gemm_coop);
        for (k, v) in &self.pending_params {
            exe.set_param(k, v);
        }
        for (k, v) in &self.pending_param_bytes {
            exe.set_param_bytes(k, v);
        }
        exe.copy_params_from(self);
        for (k, v) in &self.gpu_handles {
            // An emptied mirror is not a handle: its rows became resident and the arena stayed with the
            // parent, so a clone must not report it as held.
            if v.is_empty() {
                continue;
            }
            exe.bind_gpu_handle(k, v);
        }
        exe.gpu_handle_feeds.clone_from(&self.gpu_handle_feeds);
        exe.set_active_extent(self.active_extent);
        exe.set_rng(self.rng());
        exe
    }

    pub(crate) fn readback_plan(&self) -> Vec<usize> {
        let n = self.graph.outputs.len();
        if self.pending_read_indices.is_none() && self.gpu_handle_feeds.is_empty() {
            return (0..n).collect();
        }
        if let Some(ref want) = self.pending_read_indices {
            let mut v: Vec<_> = want.to_vec();
            v.sort_unstable();
            return v;
        }
        (0..n).collect()
    }

    pub(crate) fn propagate_gpu_handle_feeds_on_gpu(
        &mut self,
        dev: &crate::device::WgpuDevice,
        enc: &mut wgpu::CommandEncoder,
    ) {
        let extent = self.active_extent_in_effect();
        let feeds: Vec<(String, usize)> = self
            .gpu_handle_feeds
            .iter()
            .map(|(n, &i)| (n.clone(), i))
            .collect();
        for (name, out_idx) in feeds {
            if out_idx >= self.graph.outputs.len() {
                continue;
            }
            let out_id = self.graph.outputs[out_idx];
            let Some(&in_id) = self.input_offsets.get(name.as_str()) else {
                continue;
            };
            if in_id != out_id {
                let out_bytes = self.arena.len_of(out_id);
                let copy_bytes = match extent {
                    Some((actual, upper)) if upper > 0 => {
                        let stride = (out_bytes / (upper + 1)).max(4);
                        (actual * stride).min(out_bytes)
                    }
                    _ => out_bytes,
                };
                if mahbot_rlx_ir::env::flag("RLX_WGPU_FEED_TRACE") {
                    eprintln!(
                        "[feed] {name}: out#{} id={:?} -> in id={:?}  out_bytes={out_bytes} copy={copy_bytes} extent={extent:?}                          out_len={} in_len={}",
                        out_idx,
                        out_id,
                        in_id,
                        self.arena.len_of(out_id),
                        self.arena.len_of(in_id)
                    );
                }
                self.dispatch_arena_copy_bytes(dev, enc, out_id, in_id, copy_bytes);
            } else if mahbot_rlx_ir::env::flag("RLX_WGPU_FEED_TRACE") {
                eprintln!("[feed] {name}: in_id == out_id ({in_id:?}) — aliased, no copy");
            }
            self.gpu_handle_resident.insert(name.clone());
            self.gpu_handles.insert(name.clone(), Vec::new());
        }
    }

    pub(crate) fn stage_gpu_handle_inputs(
        &mut self,
        dev: &crate::device::WgpuDevice,
        inputs: &[(&str, &[f32])],
    ) {
        if mahbot_rlx_ir::env::flag("RLX_WGPU_FEED_TRACE") {
            let mut names: Vec<String> = self.gpu_handle_feeds.keys().cloned().collect();
            for k in self.input_offsets.keys() {
                if k.starts_with("__") || k.ends_with("__scale") {
                    names.push(k.clone());
                }
            }
            for name in names {
                if let Some(&id) = self.input_offsets.get(name.as_str())
                    && self.arena.has(id)
                {
                    let v = self.read_f32(&dev.device, &dev.queue, id);
                    eprintln!(
                        "[stage] {name}: in id={id:?} first={:?} resident={} host_len={}",
                        v.first(),
                        self.gpu_handle_resident.contains(&name),
                        self.gpu_handles.get(&name).map(|h| h.len()).unwrap_or(0)
                    );
                }
            }
        }
        for (name, data) in &self.gpu_handles {
            if self.gpu_handle_resident.contains(name) || inputs.iter().any(|(n, _)| n == name) {
                continue;
            }
            if let Some(&id) = self.input_offsets.get(name.as_str())
                && self.arena.has(id)
            {
                self.arena.write_f32(&dev.queue, id, data);
            }
        }
    }

    pub(crate) fn pack_readback_outputs(
        &mut self,
        plan: &[usize],
        partial: Vec<Vec<f32>>,
    ) -> Vec<Vec<f32>> {
        if self.pending_read_indices.is_none() {
            for (pos, &out_i) in plan.iter().enumerate() {
                if let Some(data) = partial.get(pos) {
                    for (name, &feed_i) in &self.gpu_handle_feeds {
                        if feed_i == out_i {
                            self.gpu_handles.insert(name.clone(), data.clone());
                        }
                    }
                }
            }
        }
        if self.pending_read_indices.is_none() && plan.len() == self.graph.outputs.len() {
            return partial;
        }
        let want = self.pending_read_indices.as_deref().unwrap_or(plan);
        let mut by_idx = std::collections::HashMap::new();
        for (pos, &i) in plan.iter().enumerate() {
            if let Some(d) = partial.get(pos) {
                by_idx.insert(i, d.clone());
            }
        }
        want.iter()
            .map(|&i| {
                by_idx
                    .get(&i)
                    .cloned()
                    .expect("readback plan missing output")
            })
            .collect()
    }
}

pub(crate) const MAX_WORKGROUPS_PER_DIM: u32 = 65_535;

fn dispatch_prologue_nchw(w: u32, h: u32, nc: u32) -> (u32, u32, u32) {
    (w.div_ceil(8).max(1), h.div_ceil(8).max(1), nc.max(1))
}

pub(crate) fn dispatch_dims(threads_total: u32, workgroup_size: u32) -> (u32, u32, u32) {
    let groups = threads_total.div_ceil(workgroup_size);
    if groups <= MAX_WORKGROUPS_PER_DIM {
        (groups, 1, 1)
    } else {
        let gx = MAX_WORKGROUPS_PER_DIM;
        let gy = groups.div_ceil(gx);
        (gx, gy, 1)
    }
}

pub(crate) fn workgroup_grid(groups: u32) -> (u32, u32, u32) {
    dispatch_dims(groups, 1)
}

pub(crate) const MOVE_WORKGROUP: u32 = 64;

pub(crate) fn move_workgroups(elems: u32) -> u32 {
    (elems / 4).div_ceil(MOVE_WORKGROUP)
}

/// How a copy step's rows sit: `rows` rows of one dispatch, `src_stride`/`dst_stride` bytes apart.
/// [`RowMove::SINGLE`] is the plain contiguous move — one row, whose strides no kernel reads.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RowMove {
    pub rows: u32,
    pub src_stride: u32,
    pub dst_stride: u32,
}

impl RowMove {
    pub(crate) const SINGLE: Self = Self {
        rows: 1,
        src_stride: 0,
        dst_stride: 0,
    };
}

/// One `vec4<f32>` move per thread is a pure 16 B lane copy, so it is only legal when the
/// contiguous span is whole vectors and both ends are 16 B aligned. The offsets here are f32-word
/// offsets from a bind-window base that is 256 B aligned, so "word offset divisible by 4" is
/// exactly "16 B aligned".
pub(crate) fn vec4_move_ok(span: u32, in_off: u32, out_off: u32) -> bool {
    span.is_multiple_of(4) && in_off.is_multiple_of(4) && out_off.is_multiple_of(4)
}

/// Whether a norm row may run the `*_vec4` module: the row is whole `vec4` groups (`inner % 4 ==
/// 0`) and every offset it touches is 16 B aligned. The gate is the same alignment rule as
/// [`vec4_move_ok`]; a row that fails it keeps the scalar 64-lane module, which computes the
/// identical function.
pub(crate) fn norm_vec4_ok(inner: u32, offs: &[u32]) -> bool {
    inner.is_multiple_of(4) && inner >= 4 && offs.iter().all(|o| o.is_multiple_of(4))
}

pub(crate) fn vec4_flat_grid_ok(elems: u32, max_wg: u32) -> bool {
    move_workgroups(elems) <= max_wg
}

pub(crate) fn encode_arena_copy(
    dev: &crate::device::WgpuDevice,
    arena: &Arena,
    enc: &mut wgpu::CommandEncoder,
    src: u64,
    dst: u64,
    nbytes: u64,
    base: u64,
    size: u64,
    row: RowMove,
    label: &str,
) {
    let (ck, bg, vec4, elems) =
        prepare_arena_copy(dev, arena, src, dst, nbytes, base, size, row, label);
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        ..Default::default()
    });
    encode_arena_copy_into_pass(ck, &bg, vec4, elems, row.rows, &mut pass);
}

pub(crate) fn encode_arena_copy_into_pass(
    ck: &Kernel,
    bg: &wgpu::BindGroup,
    vec4: bool,
    elems: u32,
    rows: u32,
    pass: &mut wgpu::ComputePass<'_>,
) {
    pass.set_pipeline(&ck.pipeline);
    pass.set_bind_group(0, bg, &[]);
    if vec4 {
        note_vec4_move();
    }
    if rows > 1 {
        // The row axis is `gid.y`, so neither the flat grid nor its `ngs.x` fold applies: one row's
        // units take `gid.x` and the rows take `gid.y`.
        let x = if vec4 {
            move_workgroups(elems)
        } else {
            elems.div_ceil(MOVE_WORKGROUP)
        };
        pass.dispatch_workgroups(x.max(1), rows, 1);
    } else if vec4 {
        pass.dispatch_workgroups(move_workgroups(elems), 1, 1);
    } else {
        let (gx, gy, gz) = dispatch_dims(elems, MOVE_WORKGROUP);
        pass.dispatch_workgroups(gx, gy, gz);
    }
}

pub(crate) fn prepare_arena_copy(
    dev: &crate::device::WgpuDevice,
    arena: &Arena,
    src: u64,
    dst: u64,
    nbytes: u64,
    base: u64,
    size: u64,
    row: RowMove,
    label: &str,
) -> (&'static Kernel, wgpu::BindGroup, bool, u32) {
    let elems = (nbytes / 4) as u32;
    let in_off = (src.saturating_sub(base) / 4) as u32;
    let out_off = (dst.saturating_sub(base) / 4) as u32;
    let max_wg = dev.device.limits().max_compute_workgroups_per_dimension;
    // The vec4 kernel shifts each row's f32-word offset right by 2 to reach vector indices, so
    // every row it touches has to land on a whole vector: both strides and both row starts 16 B
    // aligned. One row's grid must also fit one dimension, since the rows themselves take `gid.y`.
    // `RowMove::SINGLE`'s strides are zero, so the stride rule covers the contiguous move too.
    let vec4 = vec4_move_ok(elems, in_off, out_off)
        && vec4_flat_grid_ok(elems, max_wg)
        && row.src_stride.is_multiple_of(16)
        && row.dst_stride.is_multiple_of(16);
    if row.rows > 1 {
        // Both axes of a row move's dispatch are bounded: one row's grid takes `gid.x` (the scalar
        // kernel only — the vec4 gate already required it) and the rows take `gid.y`.
        let row_wg = elems.div_ceil(MOVE_WORKGROUP);
        debug_assert!(
            row.rows <= max_wg && (vec4 || row_wg <= max_wg),
            "a row move of {elems} words takes {} rows on gid.y and {row_wg} workgroups on gid.x, \
             past this adapter's {max_wg} per dimension: the lowering emits a row move only for a \
             row whose grid fits",
            row.rows
        );
    }
    // The uniform carries the strides in f32 words, so a stride that is not a whole word would
    // truncate and copy the wrong rows. `Op::KvAppend`'s rows are whole words at every plane width
    // (1024 B at half, 544 B packed); the host arm asserts the same 4-byte alignment through
    // `copy_within_device_batch`, and this is a release assert for the same reason.
    assert!(
        row.src_stride.is_multiple_of(4) && row.dst_stride.is_multiple_of(4),
        "a row move's strides are whole words in the uniform ({} and {} bytes)",
        row.src_stride,
        row.dst_stride
    );
    let p = crate::kernels::CopyParams {
        n: elems,
        in_off,
        out_off,
        rows: row.rows,
        in_stride: row.src_stride / 4,
        out_stride: row.dst_stride / 4,
        _p0: 0,
        _p1: 0,
    };
    let ck = if vec4 {
        crate::kernels::copy_vec4_kernel(&dev.device)
    } else {
        crate::kernels::copy_kernel(&dev.device)
    };
    let u = dev.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: std::mem::size_of::<crate::kernels::CopyParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    dev.queue.write_buffer(&u, 0, bytemuck::bytes_of(&p));
    let bg = bind_arena_window(&dev.device, ck, arena, base, size, &u);
    (ck, bg, vec4, elems)
}

/// Shape/feature gate for CoopF16Vk (no operand tracing — avoids circular dependency with
/// compile-time f16 mirror planning). **Default OFF.** The 16-bit cooperative-matrix matmul path —
/// Vulkan only, since this engine exposes no cooperative matrices on DX12 at all — silently
/// produces wrong output on BERT-family attention chains on at least NVIDIA GPU (verified
/// empirically against Bio_ClinicalBERT: encoder cosine collapses from ≈1.0 on the wide-F32
/// fallback to ≈0.09 when the coop path runs, regardless of whether the kernel uses F16-acc or
/// F32-acc accumulators). The root cause is upstream — likely in how wgpu's `coopLoadT` /
/// `coopMultiplyAdd` interact with strided arena buffers on non-Apple drivers — and needs a focused
/// reproducer before it can be fixed in `mahbot-rlx-wgpu`.
fn coop_f16_vk_eligible(dev: &wgpu::Device, m: u32, k: u32, n: u32) -> bool {
    if mahbot_rlx_ir::env::flag("RLX_WGPU_NO_COOP_F16_VK")
        || mahbot_rlx_ir::env::flag("RLX_WGPU_COOP_F16_VK_DISABLE")
    {
        return false;
    }
    if !mahbot_rlx_ir::env::flag("RLX_WGPU_COOP_F16_VK_ENABLE") {
        return false;
    }
    m.is_multiple_of(16)
        && k.is_multiple_of(16)
        && n.is_multiple_of(16)
        && dev
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        && dev.features().contains(wgpu::Features::SHADER_F16)
        && crate::device::coop_discrete_backend()
        && crate::device::coop_f16_16x16_supported()
}

fn dispatch_wide_f32_matmul(
    pass: &mut wgpu::ComputePass<'_>,
    mm_w_active: &Kernel,
    mm_k: &Kernel,
    m_s: u32,
    n: u32,
    batch: u32,
) {
    let backend = wgpu_device()
        .map(|d| d.backend)
        .unwrap_or(wgpu::Backend::Noop);
    let is_vulkan_dx12 = matches!(backend, wgpu::Backend::Vulkan | wgpu::Backend::Dx12);
    let prefer_small_for_m = is_vulkan_dx12 && m_s < 64;
    let use_wide = !prefer_small_for_m && m_s >= 32 && n >= 64;
    if use_wide {
        pass.set_pipeline(&mm_w_active.pipeline);
        let (gx, gy) = if is_vulkan_dx12 {
            (n.div_ceil(64), m_s.div_ceil(64))
        } else {
            (n.div_ceil(64), m_s.div_ceil(32))
        };
        pass.dispatch_workgroups(gx, gy, batch);
    } else {
        pass.set_pipeline(&mm_k.pipeline);
        pass.dispatch_workgroups(n.div_ceil(32), m_s.div_ceil(32), batch);
    }
}

/// The bind group for a CoopF16Vk step. The wide-f32 fallback's groups are keyed by SCHEDULE index
/// (that is what compile has when it inserts them), not by `gpu_bi`, which host steps do not
/// advance: looking them up by `gpu_bi` picked another step's group after any host op, and wgpu
/// rejected it.
fn coop_f16_vk_bind_group(
    exe: &WgpuExecutable,
    step_i: usize,
    gpu_bi: usize,
    use_wide: bool,
) -> &wgpu::BindGroup {
    if use_wide {
        exe.coop_f16_vk_wide_bind_groups
            .get(&step_i)
            .unwrap_or(&exe.bind_groups[gpu_bi])
    } else {
        &exe.bind_groups[gpu_bi]
    }
}

fn require_equal_shapes(graph: &Graph, ids: &[NodeId], op_name: &str) {
    let s0 = graph.node(ids[0]).shape.num_elements().unwrap_or(0);
    for &id in &ids[1..] {
        let si = graph.node(id).shape.num_elements().unwrap_or(0);
        if si != s0 {
            panic!(
                "mahbot-rlx-wgpu {op_name}: broadcasting not yet implemented; \
                    inputs must have the same element count (got {s0} vs {si})"
            );
        }
    }
}

pub(crate) fn arena_binds_whole_at_zero(dev: &wgpu::Device, arena: &Arena) -> bool {
    arena.binds_whole_at_base_zero(dev.limits().max_storage_buffer_binding_size)
}

pub(crate) fn parked_operands_reachable(
    dev: &wgpu::Device,
    arena: &Arena,
    act_ids: &[NodeId],
    maybe_parked: &[NodeId],
) -> bool {
    let max_binding = dev.limits().max_storage_buffer_binding_size;
    if arena.is_sharded() || arena_whole_arena_bind(arena, max_binding).is_some() {
        return true;
    }
    let staged: u64 = maybe_parked
        .iter()
        .filter(|&&id| crate::buffer::is_weight_off(arena.offset(id)))
        .map(|&id| (arena.len_of(id) as u64).div_ceil(256) * 256)
        .sum();
    if staged == 0 {
        return true;
    }
    let scratch = arena.scratch_off as u64;
    let mut lo = scratch;
    let mut hi = scratch + staged;
    for &id in act_ids {
        let off = arena.offset(id);
        if crate::buffer::is_weight_off(off) {
            continue;
        }
        lo = lo.min(off as u64);
        hi = hi.max(off as u64 + arena.len_of(id) as u64);
    }
    (hi - (lo / 256) * 256) <= max_binding
}

fn arena_whole_arena_bind(arena: &Arena, max_binding: u64) -> Option<(u64, u64)> {
    if arena.is_sharded() {
        return None;
    }
    let need = arena.size as u64;
    if need > max_binding {
        return None;
    }
    // Bind size must not exceed the allocated buffer (planner may leave a small tail gap).
    let buf_bytes = arena.buffer.size();
    let size = need.min(buf_bytes).max(256);
    Some((0, size))
}

/// Clamp `[base, base+size)` so it never runs past the physical buffer. `aligned_bind_size` already
/// truncates silently — without this, lower.rs keeps computing locals against the *requested* size
/// and the shader sees zeros past the real bind (F5 DiT on a single >4 GiB Metal buffer).
fn arena_clamp_bind_window(arena: &Arena, base: &mut u64, size: &mut u64) {
    let buf = if arena.is_sharded() {
        arena_bind_buf(arena, *base).0.size()
    } else {
        arena.buffer.size()
    };
    let local_base = if arena.is_sharded() {
        arena_bind_buf(arena, *base).1
    } else {
        *base
    };
    let cap = buf.saturating_sub(local_base).max(256);
    if *size > cap {
        // On a SHARDED arena this truncation is the silent-wrong-answer path. Clamping the window here
        // means the op asked for more than the stripe holds, so whatever lay past the boundary is simply
        // not bound — and reads of it come back as **zero**.
        let cuts_live_bytes = base.saturating_add(cap) < arena.size as u64;
        if arena.is_sharded() && cuts_live_bytes {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!(
                    "[mahbot-rlx-wgpu] WARNING: bind window clamped on a sharded arena \
                     (base={base} requested={size} available={cap}). Operands of \
                     this op do not share a stripe; the part outside the bound \
                     window reads as ZERO, silently. Host the op \
                     (`RLX_WGPU_FORCE_HOST=1`) or raise the shard size. \
                     Reported once per process."
                );
            }
        }
        *size = cap;
    }
}

fn arena_bind_buf(arena: &Arena, rebase: u64) -> (&wgpu::Buffer, u64) {
    if arena.is_sharded() {
        let (buf, local) = arena.resolve_act(rebase as usize);
        (buf, local as u64)
    } else {
        (&arena.buffer, rebase)
    }
}

fn bind_arena_window(
    device: &wgpu::Device,
    kernel: &Kernel,
    arena: &Arena,
    mut rebase: u64,
    mut size: u64,
    params: &wgpu::Buffer,
) -> wgpu::BindGroup {
    arena_clamp_bind_window(arena, &mut rebase, &mut size);
    let (buf, local) = arena_bind_buf(arena, rebase);
    bind_two_buf0_window(device, kernel, buf, local, size, params, None)
}

fn bind_two_windows(
    device: &wgpu::Device,
    kernel: &Kernel,
    arena: &Arena,
    (mut b0, mut s0): (u64, u64),
    (mut b1, mut s1): (u64, u64),
    params: &wgpu::Buffer,
) -> wgpu::BindGroup {
    arena_clamp_bind_window(arena, &mut b0, &mut s0);
    arena_clamp_bind_window(arena, &mut b1, &mut s1);
    assert!(
        b0 + s0 <= b1 || b1 + s1 <= b0,
        "mahbot-rlx-wgpu: two-window op with overlapping windows ({b0}+{s0}, {b1}+{s1})"
    );
    let (buf0, l0) = arena_bind_buf(arena, b0);
    let (buf1, l1) = arena_bind_buf(arena, b1);
    fn entry(binding: u32, buf: &wgpu::Buffer, off: u64, size: u64) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: buf,
                offset: off,
                size: aligned_bind_size(size, off, buf.size()),
            }),
        }
    }
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mahbot-rlx-wgpu two-window"),
        layout: &kernel.bgl,
        entries: &[
            entry(0, buf0, l0, s0),
            wgpu::BindGroupEntry {
                binding: 1,
                resource: params.as_entire_binding(),
            },
            entry(2, buf1, l1, s1),
        ],
    })
}

fn arena_span_crosses_shard(arena: &Arena, ids: &[NodeId]) -> bool {
    if !arena.is_sharded() {
        return false;
    }
    let s = arena.shard_size as u64;
    let mut shard: Option<u64> = None;
    for &id in ids {
        let off = arena.offset(id);
        if crate::buffer::is_weight_off(off) {
            continue;
        }
        let o = off as u64;
        let end = o.saturating_add(arena.len_of(id) as u64).saturating_sub(1);
        let s0 = o / s;
        let s1 = end / s;
        if s0 != s1 {
            return true;
        }
        match shard {
            None => shard = Some(s0),
            Some(prev) if prev != s0 => return true,
            _ => {}
        }
    }
    false
}

fn arena_ids_for_shard_window(arena: &Arena, ids: &[NodeId]) -> Vec<NodeId> {
    if !arena_span_crosses_shard(arena, ids) {
        let acts: Vec<NodeId> = ids
            .iter()
            .copied()
            .filter(|&id| !crate::buffer::is_weight_off(arena.offset(id)))
            .collect();
        return acts;
    }
    let s = arena.shard_size as u64;
    let prefer_shard = ids
        .iter()
        .find(|&&id| !crate::buffer::is_weight_off(arena.offset(id)))
        .map(|&id| (arena.offset(id) as u64) / s);
    let Some(want) = prefer_shard else {
        return Vec::new();
    };
    ids.iter()
        .copied()
        .filter(|&id| {
            let off = arena.offset(id);
            !crate::buffer::is_weight_off(off) && (off as u64) / s == want
        })
        .collect()
}

fn arena_window_for_nodes(dev: &wgpu::Device, arena: &Arena, ids: &[NodeId]) -> (u64, u64) {
    if arena.is_sharded() {
        let local_ids = arena_ids_for_shard_window(arena, ids);
        let spec = arena.bind_spec_for_nodes(dev, &local_ids);
        return (spec.rebase, spec.size);
    }
    // wgpu requires storage buffer binding offsets aligned to 256 bytes.
    const ALIGN: u64 = 256;
    let max_binding = dev.limits().max_storage_buffer_binding_size;
    if let Some(w) = arena_whole_arena_bind(arena, max_binding) {
        return w;
    }
    let mut lo: u64 = u64::MAX;
    let mut hi: u64 = 0;
    for &id in ids {
        let off = arena.offset(id);
        if crate::buffer::is_weight_off(off) {
            continue;
        }
        let o = off as u64;
        let len = arena.len_of(id) as u64;
        lo = lo.min(o);
        hi = hi.max(o.saturating_add(len));
    }
    if lo == u64::MAX {
        return (0, max_binding.max(256));
    }
    let span = hi.saturating_sub(lo).max(1);
    if span > max_binding {
        let mut details = String::new();
        for &id in ids.iter().take(6) {
            let off = arena.offset(id);
            let len = arena.len_of(id);
            details.push_str(&format!(" id={id:?}@{off}+{len};"));
        }
        crate::refuse_capacity(format!(
            "mahbot-rlx-wgpu: op needs {} bytes of arena span (>{});{}",
            span, max_binding, details
        ));
    }
    let mut base = (lo / ALIGN) * ALIGN;
    // Bind only the byte span the op needs (not the full 4 GiB cap) so we don't slide the window to
    // the arena tail and drop low-offset tensors.
    let mut size = span.div_ceil(ALIGN) * ALIGN;
    size = size.max(256).min(max_binding);
    if base.saturating_add(size) > arena.size as u64 {
        base = (arena.size as u64).saturating_sub(size);
        base = (base / ALIGN) * ALIGN;
    }
    if base > lo || base.saturating_add(size) < hi {
        base = (lo / ALIGN) * ALIGN;
        size = hi.saturating_sub(base).div_ceil(ALIGN) * ALIGN;
        size = size.max(256).min(max_binding);
        if base.saturating_add(size) > arena.size as u64 {
            base = hi.saturating_sub(size);
            base = (base / ALIGN) * ALIGN;
        }
    }
    arena_clamp_bind_window(arena, &mut base, &mut size);
    (base, size)
}

/// A node's arena offset relative to `base`, in the slot's own element units — two-byte elements on
/// a half plane, four elsewhere. The one offset helper: a kernel that reads halves is handed
/// `byte offset / 2` from the same call that hands a word kernel `byte offset / 4`.
fn arena_local_off_elems(arena: &Arena, id: NodeId, base: u64) -> u32 {
    let off = arena.offset(id);
    // A weight-buffer offset carries `WEIGHT_BUF_TAG` (bit 62) and indexes a *different buffer*. That
    // is how Qwen3-0.6B F32 on a >4 GiB arena produced an all-zero token embedding and emitted token
    // id 0 forever.
    assert!(
        !crate::buffer::is_weight_off(off),
        "mahbot-rlx-wgpu: arena_local_off_elems on weight-buffer node {id:?} (off={off:#x}) - stage it into the act window or bind the weight buffer separately"
    );
    (((off as u64).saturating_sub(base)) / arena.elem_bytes(id) as u64) as u32
}

/// Split-binding embedding gather for >4 GiB arenas (see `Step::GatherSplit`). The table and the
/// idx/output slots can be more than one ≤4 GiB binding window apart, so they're bound as separate
/// read-only windows of the arena; the output goes to a dedicated read-write buffer that is copied
/// back into the arena afterwards (the arena cannot also be bound read-write in the same dispatch —
/// wgpu treats STORAGE_READ_WRITE as exclusive per buffer).
#[allow(clippy::too_many_arguments)]
fn run_gather_split(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    n_out: u32,
    n_idx: u32,
    dim: u32,
    vocab: u32,
    idx_bias: f32,
    table_byte_off: usize,
    idx_byte_off: usize,
    out_byte_off: usize,
) {
    const ALIGN: u64 = 256;
    let max_bind = device.limits().max_storage_buffer_binding_size;

    let t_bytes = (vocab as u64) * (dim as u64) * 4;
    let (t_buf, t_raw) = arena.resolve_w(table_byte_off);
    let t_base = (t_raw as u64 / ALIGN) * ALIGN;
    let t_local = t_base;
    let t_size = ((t_raw as u64 + t_bytes - t_base).div_ceil(16) * 16)
        .min(t_buf.size().saturating_sub(t_local));

    let i_bytes = ((n_idx as u64) * 4).max(4);
    let (i_buf, i_raw) = arena.resolve_w(idx_byte_off);
    let i_base = (i_raw as u64 / ALIGN) * ALIGN;
    let i_local = i_base;
    let i_size = ((i_raw as u64 + i_bytes - i_base).div_ceil(16) * 16)
        .min(i_buf.size().saturating_sub(i_local));

    assert!(
        t_size <= max_bind && i_size <= max_bind,
        "mahbot-rlx-wgpu gather_split: window too large (table={t_size}, idx={i_size}, max={max_bind})"
    );

    let out_bytes = ((n_out as u64) * 4).max(4);
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mahbot-rlx-wgpu gather_split out"),
        size: out_bytes.div_ceil(16) * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let p = GatherParams {
        n_out,
        n_idx,
        dim,
        vocab,
        in_off: ((t_raw as u64 - t_base) / 4) as u32,
        idx_off: ((i_raw as u64 - i_base) / 4) as u32,
        out_off: 0,
        idx_bias,
    };
    let u = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mahbot-rlx-wgpu gather_split uniform"),
        size: std::mem::size_of::<GatherParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&u, 0, bytemuck::bytes_of(&p));

    let gk = gather_split_kernel(device);
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mahbot-rlx-wgpu gather_split bg"),
        layout: &gk.bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: t_buf,
                    offset: t_local,
                    size: wgpu::BufferSize::new(t_size),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: i_buf,
                    offset: i_local,
                    size: wgpu::BufferSize::new(i_size),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: out_buf.as_entire_binding(),
            },
        ],
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mahbot-rlx-wgpu gather_split"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("mahbot-rlx-wgpu gather_split pass"),
            ..Default::default()
        });
        pass.set_pipeline(&gk.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        let (gx, gy, gz) = dispatch_dims(n_out, 64);
        pass.dispatch_workgroups(gx, gy, gz);
    }
    let (dst, dst_off) = arena.resolve_w(out_byte_off);
    enc.copy_buffer_to_buffer(&out_buf, 0, dst, dst_off as u64, out_bytes);
    crate::backend::note_device_submit();
    queue.submit(std::iter::once(enc.finish()));
}

fn arena_tensor_in_window(arena: &Arena, id: NodeId, base: u64, size: u64) -> bool {
    let src_tagged = arena.offset(id);
    // Weight-buffer params are never inside the act bind window; callers stage them (or bind the
    // weight buffer separately for packed GGUF).
    if crate::buffer::is_weight_off(src_tagged) {
        return false;
    }
    let src = src_tagged as u64;
    let len = arena.len_of(id) as u64;
    src >= base && src.saturating_add(len) <= base.saturating_add(size)
}

fn arena_tensors_overlap(arena: &Arena, a: NodeId, b: NodeId) -> bool {
    if a == b {
        return true;
    }
    let r =
        |id: NodeId| mahbot_rlx_ir::arena_range::ByteRange::new(arena.offset(id), arena.len_of(id));
    r(a).overlaps(&r(b))
}

fn arena_matmul_bind_window(
    device: &wgpu::Device,
    arena: &Arena,
    graph: &Graph,
    param_offsets: &HashMap<String, NodeId>,
    out_id: NodeId,
    a_id: NodeId,
    b_id: NodeId,
    b_in_arena: bool,
) -> (u64, u64, bool) {
    let max_binding = device.limits().max_storage_buffer_binding_size;
    if let Some((base, size)) = arena_whole_arena_bind(arena, max_binding) {
        return (base, size, false);
    }
    if !b_in_arena {
        // B is read from the separate f16 shadow buffer (F16 / Coop16 / CoopF16Vk), so the arena binding
        // only carries the activation A and the output C. Anchoring on a >4 GiB param B (e.g. the tied F32
        // lm_head/embedding) would push the window onto the weight and leave C outside it, dropping the
        // output write (logits stayed mostly zero → argmax = STOP).
        let (base, size) = arena_window_for_nodes(device, arena, &[out_id, a_id]);
        return (base, size, false);
    }
    let ids = [out_id, a_id, b_id];
    let all_fits =
        arena_span_bytes(arena, &ids) <= max_binding && !arena_span_crosses_shard(arena, &ids);
    let b_bytes = arena.len_of(b_id) as u64;
    let b_is_param = tensor_is_graph_param(graph, param_offsets, b_id);
    let param_anchor = !arena.is_sharded()
        && b_is_param
        && b_bytes <= max_binding
        && (!all_fits || b_bytes > arena_stage_cap());
    let (mut base, mut size) = if param_anchor {
        arena_window_for_nodes(device, arena, &[b_id])
    } else if all_fits {
        arena_window_for_nodes(device, arena, &ids)
    } else if arena_span_bytes(arena, &[out_id, b_id]) <= max_binding
        && !arena_span_crosses_shard(arena, &[out_id, b_id])
    {
        arena_window_for_nodes(device, arena, &[out_id, b_id])
    } else if arena_span_bytes(arena, &[out_id, a_id]) <= max_binding
        && !arena_span_crosses_shard(arena, &[out_id, a_id])
    {
        arena_window_for_nodes(device, arena, &[out_id, a_id])
    } else {
        arena_window_for_nodes(device, arena, &[out_id])
    };
    let param_anchor = param_anchor
        || (!arena.is_sharded()
            && b_is_param
            && b_bytes <= max_binding
            && !arena_tensor_in_window(arena, b_id, base, size));
    if param_anchor && !arena_tensor_in_window(arena, b_id, base, size) {
        (base, size) = arena_window_for_nodes(device, arena, &[b_id]);
    }
    (base, size, param_anchor)
}

fn arena_expand_bind_window(
    arena: &Arena,
    ids: &[NodeId],
    base: &mut u64,
    size: &mut u64,
    max_binding: u64,
) {
    const ALIGN: u64 = 256;
    let mut lo = *base;
    let mut hi = base.saturating_add(*size);
    for &id in ids {
        let off = arena.offset(id);
        if crate::buffer::is_weight_off(off) {
            continue;
        }
        let o = off as u64;
        let len = arena.len_of(id) as u64;
        lo = lo.min(o);
        hi = hi.max(o.saturating_add(len));
    }
    let span = hi.saturating_sub(lo).max(1);
    if span > max_binding {
        return;
    }
    if arena.is_sharded() {
        let s = arena.shard_size as u64;
        if lo / s != (hi.saturating_sub(1)) / s {
            return; // would cross shard — keep existing window
        }
        let shard_base = (lo / s) * s;
        *base = shard_base;
        *size = s.min(max_binding).max(256);
        return;
    }
    *base = (lo / ALIGN) * ALIGN;
    *size = span.div_ceil(ALIGN) * ALIGN;
    *size = (*size).max(256).min(max_binding);
    if (*base).saturating_add(*size) > arena.size as u64 {
        *base = (arena.size as u64).saturating_sub(*size);
        *base = (*base / ALIGN) * ALIGN;
    }
}

fn arena_off_in_bind_window(
    graph: &Graph,
    param_offsets: &HashMap<String, NodeId>,
    device: &wgpu::Device,
    arena: &Arena,
    schedule: &mut Vec<Step>,
    scratch: &mut u64,
    id: NodeId,
    base: &mut u64,
    size: &mut u64,
) -> u32 {
    let max_binding = device.limits().max_storage_buffer_binding_size;
    if let Some((b, s)) = arena_whole_arena_bind(arena, max_binding) {
        *base = b;
        *size = s;
        // …but only activations live in that window. A param parked in the separate weight buffer has to
        // be staged in even when the whole act arena binds — which is precisely the case this used to
        // miss, because
        // "arena fits one binding" and "params are in another buffer" are
        // independent conditions. `from_plan_split` parks every param once
        // act + params + scratch exceed the bind cap, so a model whose
        // activations alone stay small (Qwen3-0.6B F32) hit the shortcut for
        // every weight it read.
        if !crate::buffer::is_weight_off(arena.offset(id)) {
            return arena_local_off_elems(arena, id, b);
        }
    }
    if arena_tensor_in_window(arena, id, *base, *size) {
        arena_local_off_elems(arena, id, *base)
    } else {
        let len = arena.len_of(id) as u64;
        if tensor_is_graph_param(graph, param_offsets, id) && len > max_binding {
            panic!(
                "mahbot-rlx-wgpu: param node {:?} ({} bytes) exceeds max_storage_buffer_binding_size \
                 ({max_binding}); split weights or use f16 shadow binds",
                id, len
            );
        }
        if len > arena_stage_cap() {
            let op = &graph.node(id).op;
            panic!(
                "mahbot-rlx-wgpu: bind_window would stage {} bytes for {:?} op={op:?} \
                 (off={}, base={}, bind_size={})",
                len,
                id,
                arena.offset(id),
                *base,
                *size,
            );
        }
        arena_off_in_window_or_stage(arena, schedule, scratch, base, size, max_binding, id)
    }
}

/// [`arena_off_in_bind_window`] in the slot's own element units, for the one operand a kernel reads
/// at a width other than f32's. A half or packed slot outside the window is refused rather than
/// staged: the stage would widen it into f32 scratch, which is the copy that width exists to avoid.
fn arena_off_in_bind_window_elems(
    graph: &Graph,
    param_offsets: &HashMap<String, NodeId>,
    device: &wgpu::Device,
    arena: &Arena,
    schedule: &mut Vec<Step>,
    scratch: &mut u64,
    id: NodeId,
    base: &mut u64,
    size: &mut u64,
) -> u32 {
    if !arena.is_half(id) && !arena.is_packed(id) {
        return arena_off_in_bind_window(
            graph,
            param_offsets,
            device,
            arena,
            schedule,
            scratch,
            id,
            base,
            size,
        );
    }
    let max_binding = device.limits().max_storage_buffer_binding_size;
    if let Some((b, s)) = arena_whole_arena_bind(arena, max_binding) {
        *base = b;
        *size = s;
    }
    assert!(
        !crate::buffer::is_weight_off(arena.offset(id))
            && arena_tensor_in_window(arena, id, *base, *size),
        "mahbot-rlx-wgpu: narrow slot {id:?} ({} bytes at {}) lies outside the bind window \
         {base}+{size} — a half or packed slot is never staged",
        arena.len_of(id),
        arena.offset(id),
    );
    arena_local_off_elems(arena, id, *base)
}

fn arena_multi_op_window(
    dev: &wgpu::Device,
    arena: &Arena,
    graph: &Graph,
    param_offsets: &HashMap<String, NodeId>,
    _schedule: &mut Vec<Step>,
    scratch: &mut u64,
    ids: &[NodeId],
) -> (u64, u64, bool) {
    let max_binding = dev.limits().max_storage_buffer_binding_size;
    if let Some((base, size)) = arena_whole_arena_bind(arena, max_binding) {
        *scratch = arena.scratch_off as u64;
        return (base, size, false);
    }
    let param_anchor = if arena.is_sharded() {
        // On striped arenas, never anchor on a far param — that leaves the op output outside the bound
        // shard and `arena_local_off_elems` writes corrupt the wrong stripe.
        None
    } else if arena_span_bytes(arena, ids) > max_binding || arena_span_crosses_shard(arena, ids) {
        ids.iter()
            .find(|&&id| {
                let nbytes = arena.len_of(id) as u64;
                tensor_is_graph_param(graph, param_offsets, id) && nbytes <= max_binding
            })
            .copied()
    } else {
        None
    };
    let mut param_anchored = param_anchor.is_some();
    let (mut base, mut size) =
        if arena_span_bytes(arena, ids) <= max_binding && !arena_span_crosses_shard(arena, ids) {
            arena_window_for_nodes(dev, arena, ids)
        } else if let Some(id) = param_anchor {
            arena_window_for_nodes(dev, arena, &[id])
        } else {
            // Span exceeds one storage bind (unsharded >4 GiB arenas) or crosses shards: anchor on the op
            // output (first non-param) and stage far inputs into that window.
            let outish = ids
                .iter()
                .copied()
                .find(|&id| !tensor_is_graph_param(graph, param_offsets, id))
                .unwrap_or(ids[0]);
            arena_window_for_nodes(dev, arena, &[outish])
        };
    if let Some(id) = param_anchor {
        if !arena_tensor_in_window(arena, id, base, size) {
            (base, size) = arena_window_for_nodes(dev, arena, &[id]);
        }
        param_anchored = true;
    } else if !arena.is_sharded() {
        for &id in ids {
            let nbytes = arena.len_of(id) as u64;
            if tensor_is_graph_param(graph, param_offsets, id)
                && nbytes <= max_binding
                && !arena_tensor_in_window(arena, id, base, size)
            {
                (base, size) = arena_window_for_nodes(dev, arena, &[id]);
                param_anchored = true;
                break;
            }
        }
    }
    *scratch = arena.scratch_off as u64;
    // Staging into scratch must land inside the bound window.
    if param_anchored
        || arena_span_crosses_shard(arena, ids)
        || arena_span_bytes(arena, ids) > max_binding
    {
        arena_ensure_scratch_for_window(arena, scratch, base, size);
    }
    (base, size, param_anchored)
}

fn arena_bind_window_covering_scratch_if_needed(
    arena: &Arena,
    base: u64,
    size: u64,
    scratch: u64,
) -> u64 {
    if scratch <= arena.scratch_off as u64 {
        return base;
    }
    if scratch >= base && scratch.saturating_add(arena_stage_cap()) <= base.saturating_add(size) {
        return base;
    }
    arena_window_covering_scratch(arena, base, size)
}

fn arena_ensure_scratch_in_window(scratch: &mut u64, base: u64, size: u64) {
    let cap = arena_stage_cap().min(size);
    let end = base.saturating_add(size);
    if *scratch < base || scratch.saturating_add(cap) > end {
        *scratch = end.saturating_sub(cap);
        *scratch = (*scratch / 256) * 256;
    }
}

/// Prefer the dedicated stage reserve (never overlaps live tensors) when the arena is striped
/// **or** unsharded-but-oversized with a compile-time scratch tail. Falling back to “scratch at
/// bind-window end” on a single >4 GiB buffer parked staging on top of F5 params at the arena tail
/// and zeroed the whole DiT (`RLX_WGPU_LARGE_BUFFERS=1`).
fn arena_ensure_scratch_for_window(arena: &Arena, scratch: &mut u64, base: u64, size: u64) {
    if arena.is_sharded() {
        let stage = arena.shard_stage_off(base as usize) as u64;
        let stage_end = arena.shard_stage_end(base as usize) as u64;
        if *scratch >= stage && *scratch < stage_end {
            return;
        }
        if stage >= base
            && stage.saturating_add(arena_stage_cap().min(size)) <= base.saturating_add(size)
        {
            *scratch = stage;
            return;
        }
        *scratch = stage;
        return;
    }
    if arena.scratch_bytes > 0 {
        let stage = arena.scratch_off as u64;
        let reserve = arena.scratch_bytes as u64;
        let stage_end = stage.saturating_add(reserve);
        if *scratch >= stage && *scratch < stage_end {
            return;
        }
        if stage >= base && stage < base.saturating_add(size) {
            *scratch = stage;
            return;
        }
        let _ = stage_end;
        *scratch = stage;
        return;
    }
    arena_ensure_scratch_in_window(scratch, base, size);
}

#[allow(dead_code)]
fn arena_off_for_window(
    arena: &Arena,
    schedule: &mut Vec<Step>,
    scratch: &mut u64,
    id: NodeId,
    _window_ids: &[NodeId],
    mut base: u64,
    mut size: u64,
    max_binding: u64,
    _fits_in_one_binding: bool,
) -> u32 {
    let src = arena.offset(id) as u64;
    let len = arena.len_of(id) as u64;
    if src >= base && src.saturating_add(len) <= base.saturating_add(size) {
        arena_local_off_elems(arena, id, base)
    } else {
        arena_off_in_window_or_stage(
            arena,
            schedule,
            scratch,
            &mut base,
            &mut size,
            max_binding,
            id,
        )
    }
}

fn f16_weight_binding<'a>(
    dev: &wgpu::Device,
    f16_buf: &'a wgpu::Buffer,
    b_off: u32,
    k: u32,
    n: u32,
    batch: u32,
    b_batch_stride: u32,
) -> (wgpu::BindingResource<'a>, u32) {
    let (base, size, rebased) =
        f16_weight_bind_range(dev, f16_buf.size(), b_off, k, n, batch, b_batch_stride);
    (
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: f16_buf,
            offset: base,
            size: NonZeroU64::new(size),
        }),
        rebased,
    )
}

fn f16_weight_bind_range(
    dev: &wgpu::Device,
    f16_buf_bytes: u64,
    b_off: u32,
    k: u32,
    n: u32,
    batch: u32,
    b_batch_stride: u32,
) -> (u64, u64, u32) {
    const ALIGN: u64 = 256;
    let max_binding = dev.limits().max_storage_buffer_binding_size;
    let b0 = b_off as u64;
    let span = (k as u64).saturating_mul(n as u64);
    let batch_n = batch.max(1) as u64;
    let stride = if batch_n > 1 {
        b_batch_stride as u64
    } else {
        span
    };
    let hi_elems = b0
        .saturating_add((batch_n - 1).saturating_mul(stride))
        .saturating_add(span);
    let lo_byte = b0.saturating_mul(2);
    let hi_byte = hi_elems.saturating_mul(2).saturating_add(8);
    let need = hi_byte.saturating_sub(lo_byte).max(1);
    if need > max_binding {
        panic!(
            "mahbot-rlx-wgpu: f16 weight region needs {need} bytes (> {max_binding}); \
             matmul k={k} n={n} batch={batch}"
        );
    }
    let mut base = (lo_byte / ALIGN) * ALIGN;
    // The window has to cover `[base, hi_byte)`. Sizing it from `lo_byte` (or from `need`, which is
    // measured from there) under-counts by the alignment slack — `base` is rounded DOWN and can sit up
    // to `ALIGN - 1` bytes below it — so the window ended a few elements short of the region it
    // describes whenever `b_off` was not already 256-aligned.
    let mut size = hi_byte.saturating_sub(base).div_ceil(ALIGN) * ALIGN;
    size = size.max(256).min(max_binding).min(f16_buf_bytes);
    if base.saturating_add(size) < hi_byte {
        base = hi_byte.saturating_sub(size);
        base = (base / ALIGN) * ALIGN;
    }
    if base.saturating_add(size) > f16_buf_bytes {
        base = f16_buf_bytes.saturating_sub(size);
        base = (base / ALIGN) * ALIGN;
    }
    let rebased = b_off.saturating_sub((base / 2) as u32);
    (base, size, rebased)
}

pub(crate) fn coop_f16_vk_window(
    dev: &wgpu::Device,
    f16_buf_bytes: u64,
    ranges: &[(u64, u64)],
) -> (u64, u64, u32) {
    const ALIGN: u64 = 256;
    let lo = ranges.iter().map(|r| r.0).min().unwrap_or(0) * 2;
    let hi = ranges.iter().map(|r| r.0 + r.1).max().unwrap_or(0) * 2;
    let base = (lo / ALIGN) * ALIGN;
    let size = (hi - base).max(1).div_ceil(ALIGN) * ALIGN;
    let size = size.min(f16_buf_bytes - base);
    let max_binding = dev.limits().max_storage_buffer_binding_size;
    assert!(
        size <= max_binding && base + size >= hi.min(f16_buf_bytes),
        "mahbot-rlx-wgpu CoopF16Vk: operands span {} bytes of the f16 shadow (> {max_binding})",
        hi - base
    );
    (base, size, (base / 2) as u32)
}

fn arena_stage_cap() -> u64 {
    crate::buffer::shard_stage_reserve() as u64
}

/// Byte ceiling the staging path applies to an operand of `id` that it has to copy into the bind
/// window — because the operand is parked in the weight buffer or lies outside the window: the
/// shard reserve on a striped arena, the arena's own scratch tail for a parked parameter, the
/// dedicated reserve otherwise. [`arena_off_in_window_or_stage`] refuses above this.
fn arena_stage_ceiling(arena: &Arena, id: NodeId, base: u64) -> u64 {
    let parked = crate::buffer::is_weight_off(arena.offset(id));
    if arena.is_sharded() {
        let s = arena.shard_size as u64;
        let src = arena.offset(id) as u64;
        let len = arena.len_of(id) as u64;
        // An activation inside the window's own stripe is served by opening the whole stripe instead of
        // staging (a parked operand never is — it lives in the weight buffer), and
        // `arena_off_in_window_or_stage` checks the dedicated reserve before it gets that far, so that is
        // all it is bounded by. Without this the asker would refuse a stripe the shared path serves.
        if !parked
            && s > 0
            && src / s == base / s
            && src.saturating_add(len).saturating_sub(1) / s == base / s
        {
            return arena_stage_cap();
        }
        return crate::buffer::shard_stage_reserve() as u64;
    }
    let cap = if parked {
        arena.scratch_bytes as u64
    } else {
        arena_stage_cap()
    };
    cap.min(arena_stage_cap())
}

/// Output spatial positions computed per thread by `conv2d.wgsl` (register tiling for weight
/// reuse). MUST equal `TILE` in that kernel.
const CONV2D_TILE: u32 = 4;

fn arena_off_in_window_or_stage(
    arena: &Arena,
    schedule: &mut Vec<Step>,
    scratch: &mut u64,
    base: &mut u64,
    size: &mut u64,
    max_binding: u64,
    id: NodeId,
) -> u32 {
    let src_tagged = arena.offset(id);
    let len = arena.len_of(id) as u64;
    if crate::buffer::is_weight_off(src_tagged) {
        if len > arena_stage_cap() {
            panic!(
                "mahbot-rlx-wgpu: cannot stage {} bytes for weight node {:?} (cap {})",
                len,
                id,
                arena_stage_cap()
            );
        }
        if arena.is_sharded() {
            let s = arena.shard_size as u64;
            let win_shard = *base / s;
            let stage_cap = crate::buffer::shard_stage_reserve() as u64;
            if len > stage_cap {
                panic!(
                    "mahbot-rlx-wgpu: cannot stage {} bytes for weight node {:?} \
                     (shard reserve {stage_cap})",
                    len, id
                );
            }
            *base = win_shard * s;
            *size = s.min(max_binding).max(256);
            arena_clamp_bind_window(arena, base, size);
            arena_ensure_scratch_for_window(arena, scratch, *base, *size);
            let stage_begin = arena.shard_stage_off(*base as usize) as u64;
            let stage_end = arena.shard_stage_end(*base as usize) as u64;
            let aligned = len.div_ceil(256) * 256;
            assert!(
                aligned <= stage_end - stage_begin,
                "mahbot-rlx-wgpu: cannot stage {len} bytes for weight node {id:?}: the stripe's \
                 stage reserve is {} bytes",
                stage_end - stage_begin
            );
            if scratch.saturating_add(aligned) > stage_end {
                *scratch = stage_begin;
            }
            let dst = *scratch;
            *scratch = scratch.saturating_add(aligned);
            schedule.push(Step::BufferCopy {
                src_byte_off: src_tagged as u64,
                dst_byte_off: dst,
                bytes: len as u32,
            });
            return ((dst.saturating_sub(*base)) / 4) as u32;
        }
        let aligned = len.div_ceil(256) * 256;
        let stage_begin = arena.scratch_off as u64;
        let stage_end = stage_begin.saturating_add(arena.scratch_bytes.max(1) as u64);
        if (arena.scratch_bytes as u64) < len {
            panic!(
                "mahbot-rlx-wgpu: cannot stage {} bytes for weight node {:?} \
                 (scratch reserve {} bytes)",
                len, id, arena.scratch_bytes
            );
        }
        if *scratch < stage_begin || scratch.saturating_add(aligned) > stage_end {
            *scratch = stage_begin;
        }
        let dst = *scratch;
        *scratch = scratch.saturating_add(aligned);
        schedule.push(Step::BufferCopy {
            src_byte_off: src_tagged as u64,
            dst_byte_off: dst,
            bytes: len as u32,
        });
        let lo = (*base).min(dst);
        let hi = (*base)
            .saturating_add(*size)
            .max(dst.saturating_add(aligned));
        let span = hi.saturating_sub(lo).max(1);
        if span <= max_binding {
            const ALIGN: u64 = 256;
            *base = (lo / ALIGN) * ALIGN;
            *size = span.div_ceil(ALIGN) * ALIGN;
            *size = (*size).max(256).min(max_binding);
            if (*base).saturating_add(*size) > arena.size as u64 {
                *base = (arena.size as u64).saturating_sub(*size);
                *base = (*base / ALIGN) * ALIGN;
            }
            arena_clamp_bind_window(arena, base, size);
        } else {
            panic!(
                "mahbot-rlx-wgpu: staged weight {id:?} at {dst} is out of reach of bind window \
                 [{}, {}) (max binding {max_binding}); host the op instead",
                *base,
                *base + *size
            );
        }
        return ((dst.saturating_sub(*base)) / 4) as u32;
    }
    let src = src_tagged as u64;
    if src >= *base && src.saturating_add(len) <= (*base).saturating_add(*size) {
        return arena_local_off_elems(arena, id, *base);
    }
    if len > arena_stage_cap() {
        panic!(
            "mahbot-rlx-wgpu: cannot stage {} bytes for node {:?} (cap {})",
            len,
            id,
            arena_stage_cap()
        );
    }
    if arena.is_sharded() {
        let s = arena.shard_size as u64;
        let win_shard = *base / s;
        let src_shard = src / s;
        let src_end_shard = src.saturating_add(len).saturating_sub(1) / s;
        // Same stripe: open the whole shard instead of copying into the reserve. Requires the WHOLE tensor
        // (not just its start byte) to sit inside `win_shard` — a tensor straddling into the next stripe
        // (e.g. a large per-block param tail-appended near a shard boundary) would otherwise get a local
        // offset whose tail reads past this shard's physical buffer (silently clamped/zeroed by wgpu),
        // corrupting exactly the columns/rows that spilled over — this produced a small-but-correlated
        // wrong result (e.g.
        if src_shard == win_shard && src_end_shard == win_shard {
            *base = win_shard * s;
            *size = s.min(max_binding).max(256);
            arena_clamp_bind_window(arena, base, size);
            return arena_local_off_elems(arena, id, *base);
        }
        let stage_cap = crate::buffer::shard_stage_reserve() as u64;
        if len > stage_cap {
            // Too large to stage: open a whole-stripe window on the tensor's own shard. Callers that need both
            // this tensor and the previous window's contents must have already packed or used a host path.
            panic!(
                "mahbot-rlx-wgpu: cannot stage {} bytes for node {:?} across shards \
                 (shard reserve {stage_cap}; src_shard={src_shard} win_shard={win_shard}). \
                 Shrink max_seq or raise SHARD_STAGE_RESERVE.",
                len, id
            );
        }
        *base = win_shard * s;
        *size = s.min(max_binding).max(256);
        arena_clamp_bind_window(arena, base, size);
        // Keep staging inside this stripe's reserved tail — never expand the bind window across a shard
        // boundary (that used to clobber live slots).
        arena_ensure_scratch_for_window(arena, scratch, *base, *size);
        let stage_cap = crate::buffer::shard_stage_reserve() as u64;
        let stage_begin = arena.shard_stage_off(*base as usize) as u64;
        let stage_end = stage_begin.saturating_add(stage_cap);
        let aligned = len.div_ceil(256) * 256;
        if scratch.saturating_add(aligned) > stage_end {
            *scratch = stage_begin;
        }
        let dst = *scratch;
        *scratch = scratch.saturating_add(aligned);
        schedule.push(Step::BufferCopy {
            src_byte_off: src,
            dst_byte_off: dst,
            bytes: len as u32,
        });
        return ((dst.saturating_sub(*base)) / 4) as u32;
    }
    let aligned = len.div_ceil(256) * 256;
    arena_ensure_scratch_for_window(arena, scratch, *base, *size);
    if arena.scratch_bytes > 0 {
        let stage_begin = arena.scratch_off as u64;
        let stage_end = stage_begin.saturating_add(arena.scratch_bytes as u64);
        if scratch.saturating_add(aligned) > stage_end {
            *scratch = stage_begin;
        }
    } else if scratch.saturating_add(aligned) > (*base).saturating_add(*size) {
        arena_ensure_scratch_in_window(scratch, *base, *size);
    }
    let dst = *scratch;
    *scratch = scratch.saturating_add(aligned);
    schedule.push(Step::BufferCopy {
        src_byte_off: src,
        dst_byte_off: dst,
        bytes: len as u32,
    });
    let lo = (*base).min(dst);
    let hi = (*base)
        .saturating_add(*size)
        .max(dst.saturating_add(aligned));
    let span = hi.saturating_sub(lo).max(1);
    if span <= max_binding {
        const ALIGN: u64 = 256;
        *base = (lo / ALIGN) * ALIGN;
        *size = span.div_ceil(ALIGN) * ALIGN;
        *size = (*size).max(256).min(max_binding);
        if (*base).saturating_add(*size) > arena.size as u64 {
            *base = (arena.size as u64).saturating_sub(*size);
            *base = (*base / ALIGN) * ALIGN;
        }
        arena_clamp_bind_window(arena, base, size);
    }
    if arena_tensor_in_window(arena, id, *base, *size) {
        arena_local_off_elems(arena, id, *base)
    } else {
        ((dst.saturating_sub(*base)) / 4) as u32
    }
}

fn arena_window_covering_scratch(arena: &Arena, base: u64, size: u64) -> u64 {
    let scratch = arena.scratch_off as u64;
    if scratch >= base && scratch.saturating_add(arena_stage_cap()) <= base.saturating_add(size) {
        return base;
    }
    if arena.is_sharded() {
        return base;
    }
    let new_base = (arena.size as u64).saturating_sub(size);
    (new_base / 256) * 256
}

fn arena_span_bytes(arena: &Arena, ids: &[NodeId]) -> u64 {
    let mut lo: u64 = u64::MAX;
    let mut hi: u64 = 0;
    for &id in ids {
        // Zero-byte tensors (a zero-length dimension, e.g. They occupy nothing, so they must not anchor
        // the window: including offset 0 here would stretch it back to the head of the arena.
        if !arena.has(id) || arena.len_of(id) == 0 {
            continue;
        }
        let off = arena.offset(id);
        if crate::buffer::is_weight_off(off) {
            continue;
        }
        let o = off as u64;
        let len = arena.len_of(id) as u64;
        lo = lo.min(o);
        hi = hi.max(o.saturating_add(len));
    }
    if lo == u64::MAX {
        0
    } else {
        hi.saturating_sub(lo)
    }
}

#[allow(dead_code)]
fn bind_two(
    device: &wgpu::Device,
    kernel: &Kernel,
    buf0: &wgpu::Buffer,
    buf1: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let max_binding = device.limits().max_storage_buffer_binding_size;
    if buf0.size() > max_binding {
        panic!(
            "mahbot-rlx-wgpu: bind_two buffer {} bytes exceeds max_storage_buffer_binding_size {}; \
             use bind_two_buf0_window or bind_op_output_window",
            buf0.size(),
            max_binding
        );
    }
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mahbot-rlx-wgpu bg"),
        layout: &kernel.bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf0.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf1.as_entire_binding(),
            },
        ],
    })
}

/// Windowed arena bind around the op's output. This is the net under
/// `lower::should_host_at_ceiling`: an absolute-offset arm that is not classified there (or whose
/// guard was dropped) is refused loudly by `bind_op_window` rather than producing a plausible wrong
/// answer.
fn bind_op_output_window(
    device: &wgpu::Device,
    kernel: &Kernel,
    arena: &Arena,
    out_id: NodeId,
    params: &wgpu::Buffer,
) -> wgpu::BindGroup {
    bind_op_window(device, kernel, arena, &[out_id], params)
}

fn bind_op_window(
    device: &wgpu::Device,
    kernel: &Kernel,
    arena: &Arena,
    ids: &[NodeId],
    params: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let max_binding = device.limits().max_storage_buffer_binding_size;
    let (base, size) = if arena_span_bytes(arena, ids) <= max_binding {
        arena_window_for_nodes(device, arena, ids)
    } else {
        arena_window_for_nodes(device, arena, &[ids[0]])
    };
    // This path derives the window from the op's own nodes and does **not** return its base, so no
    // caller can rebase offsets against it: every caller builds uniforms from absolute
    // `arena.offset(id)`. It asks the *whole* coarse condition, not just `base == 0`: a window can
    // start at zero and still cover only one stripe, or only this op's own span, and an unlisted
    // absolute-offset arm reading a higher offset would then be neither refused nor correct.
    assert!(
        base == 0 && arena.binds_whole_at_base_zero(max_binding),
        "mahbot-rlx-wgpu: REFUSED (arena not bindable whole): the window for {ids:?} starts at {base} \
         (size {size}) of an arena of {} bytes, but this bind path cannot rebase a kernel's \
         ABSOLUTE offsets — only the whole arena bound at base zero is correct. Classify the op \
         that owns {ids:?} in `supported_ops::addresses_arena_by_absolute_offset` so \
         `lower::should_host_at_ceiling` routes it, or bind through the base-returning window \
         helpers.",
        arena.size,
    );
    bind_arena_window(device, kernel, arena, base, size, params)
}

/// Storage-buffer binding size for an arena window. wgpu 30 validates that storage-buffer binding
/// sizes are a multiple of 4; arena windows can end on a non-4 byte (u8-packed GGUF / f16 buffers),
/// so round up — clamped to the buffer's tail so the binding never runs past the buffer end.
pub(crate) fn aligned_bind_size(size: u64, base: u64, buffer_size: u64) -> Option<NonZeroU64> {
    // Round the window up to a multiple of 4, clamped to the buffer's 4-aligned capacity (the arena
    // buffer may itself end on a non-4 byte, so `& !3`).
    let cap = (buffer_size & !3).saturating_sub(base);
    NonZeroU64::new(size.next_multiple_of(4).min(cap))
}

fn bind_two_buf0_window(
    device: &wgpu::Device,
    kernel: &Kernel,
    buf0: &wgpu::Buffer,
    buf0_base: u64,
    buf0_size: u64,
    buf1: &wgpu::Buffer,
    parts: Option<&wgpu::Buffer>,
) -> wgpu::BindGroup {
    let mut entries = vec![
        wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: buf0,
                offset: buf0_base,
                size: aligned_bind_size(buf0_size, buf0_base, buf0.size()),
            }),
        },
        wgpu::BindGroupEntry {
            binding: 1,
            resource: buf1.as_entire_binding(),
        },
    ];
    if let Some(parts) = parts {
        entries.push(wgpu::BindGroupEntry {
            binding: 2,
            resource: parts.as_entire_binding(),
        });
    }
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mahbot-rlx-wgpu bg window"),
        layout: &kernel.bgl,
        entries: &entries,
    })
}

/// [`bind_arena_window`] with the attention kernels' binding 2 bound too: the key-range split's
/// partials, which the single-workgroup form never writes.
fn bind_arena_window_parts(
    device: &wgpu::Device,
    kernel: &Kernel,
    arena: &Arena,
    mut rebase: u64,
    mut size: u64,
    params: &wgpu::Buffer,
    parts: &wgpu::Buffer,
) -> wgpu::BindGroup {
    arena_clamp_bind_window(arena, &mut rebase, &mut size);
    let (buf, local) = arena_bind_buf(arena, rebase);
    bind_two_buf0_window(device, kernel, buf, local, size, params, Some(parts))
}

/// Compute precision selector: derive from IR dtypes of A and B and the device features. Coop16 —
/// if EXPERIMENTAL_COOPERATIVE_MATRIX + SHADER_F16 + F16 IR tag + b traces to a Param + M/K/N are
/// 32/8/32 aligned.
fn derive_matmul_compute_default(
    dev: &wgpu::Device,
    graph: &Graph,
    mirror_acts: &HashSet<NodeId>,
    a_id: NodeId,
    b_id: NodeId,
    m: u32,
    k: u32,
    n: u32,
) -> (MatmulCompute, MatmulEligibility) {
    if mahbot_rlx_ir::env::flag("RLX_WGPU_MATMUL_F32_ONLY") {
        // An explicit pin: F32 is the only admissible path, so it is also the only eligible one — the
        // table must not be able to route around it.
        return (MatmulCompute::F32, MatmulEligibility::only_f32());
    }
    use mahbot_rlx_ir::DType;
    let a_dt = graph.node(a_id).shape.dtype();
    let b_dt = graph.node(b_id).shape.dtype();
    let any_low =
        matches!(a_dt, DType::F16 | DType::BF16) || matches!(b_dt, DType::F16 | DType::BF16);
    let any_bf16 = matches!(a_dt, DType::BF16) || matches!(b_dt, DType::BF16);
    // CoopF32 (`simdgroup_float8x8`) needs K and N aligned to 8 and 32 (one micro-tile per K-iter, one
    // 32-col workgroup per N-tile). The two convolution GEMM routes ([`conv_gemm`]) ask the same
    // kernel with that looser alignment on Metal too, and for their own reason: their `n` is a conv's
    // spatial extent, whose padded columns the kernel drops where it drops the padded rows.
    let coop16_aligned = m.is_multiple_of(32) && k.is_multiple_of(8) && n.is_multiple_of(32);
    let has_coop = dev
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX);
    let b_is_param = traces_to_param(graph, b_id);

    // ── Eligibility, computed ONCE ────────────────────────────────────────── Nearly every condition
    // here is a correctness gate rather than a preference — dtype tags, device features, the alignment
    // each kernel assumes, and two known-bad-kernel guards.

    // Coop16 has an f16 accumulator (Naga 29 can't compile the mixed f32-acc / f16-operand form). Sums
    // of 3072 BERT-FFN activations overflow f16, so we only enter on F16/BF16 IR tags — AutoMixed
    // users have already opted into the precision tradeoff.
    let coop16_ok = any_low
        && !any_bf16
        && has_coop
        && dev.features().contains(wgpu::Features::SHADER_F16)
        && b_is_param
        && coop16_aligned
        && crate::coop_probe::coop16_path_ok();

    // CoopF16F32Acc — `matmul_coop_f16_f32acc`, the 64×64 form with an f32 accumulator. Same IR term
    // as Coop16 (a 16-bit-tagged weight, never a bf16 one, which must stay bit-exact and is read from
    // the f32 arena), and it outranks Coop16 wherever both are eligible because it costs nothing to:
    // the two forms sit within 1–8% of each other per shape on this rig (2.24–2.56 against 2.26–2.61
    // TFLOP/s at the embedding encoder's m = 8192 geometries, one dispatch with no readback), so the
    // f32 accumulator — which keeps the deep-FFN sum that overflows Coop16's f16 accumulator out of
    // range — is a precision gain at the same rate.
    let coop_f16_f32acc_aligned = coop_f16_f32acc_admits(m as u64, n as u64, k as u64);
    let coop_f16_f32acc_ok = any_low
        && !any_bf16
        && b_is_param
        && coop_f16_f32acc_aligned
        && crate::kernels::matmul_coop_f16_f32acc_kernel(dev).is_some()
        && crate::coop_probe::f16_f32acc_path_ok();

    // Resolved once, here: the same `matmul_coop_f16_vulkan_active_kernel` the bind group and the
    // step's own dispatch ask, so a refusal cannot reach one of them and not the others.
    let coop_f16_vk_ok = !any_low
        && coop_f16_vk_eligible(dev, m, k, n)
        && b_is_param
        && !mirror_acts.contains(&a_id)
        && !mirror_acts.contains(&b_id)
        && crate::kernels::matmul_coop_f16_vulkan_active_kernel(dev, n).is_some();

    // CoopF32 for a multiply whose weight is operand B: A BF16 Param rhs keeps the PACKED path
    // (`matmul_bf16w`), which reads 2 B per element instead of 4 and is installed by the caller only
    // when this function answers `F32`; letting default-on CoopF32 outrank it silently disabled the
    // packed path for every aligned bf16 shape — correct numbers, but twice the weight bandwidth.
    let coop_f32_ok =
        b_is_param && coop_f32_admitted(dev, k, n, any_bf16 && b_is_param, CoopF32Alignment::Metal);

    let eligible = MatmulEligibility {
        coop_f16_f32acc: coop_f16_f32acc_ok,
        coop16: coop16_ok,
        coop_f16_vk: coop_f16_vk_ok,
        coop_f32: coop_f32_ok,
        // The plain tiled f32 kernel has no alignment or feature requirement — it is the path everything
        // else falls back to, so it is always legal.
        f32: true,
    };

    // ── The cascade: preference order among the eligible ────────────────────
    let default = if coop_f16_f32acc_ok {
        MatmulCompute::CoopF16F32Acc
    } else if coop16_ok {
        MatmulCompute::Coop16
    } else if coop_f16_vk_ok {
        MatmulCompute::CoopF16Vk
    } else if coop_f32_ok {
        MatmulCompute::CoopF32
    } else {
        MatmulCompute::F32
    };
    (default, eligible)
}

/// Which output-column alignment a caller asks the f32 cooperative kernel for: the Metal form's own
/// 32 columns (the ordinary multiply, whose `n` is a model's hidden width) or the portable 8 (the
/// two convolution GEMM routes, whose `n` is a conv's spatial extent).
#[derive(Clone, Copy)]
enum CoopF32Alignment {
    Metal,
    Portable,
}

/// Whether the f32 cooperative-matrix kernel may serve a multiply with this contraction (`k`) and
/// output-column (`n`) extent on this device. `RLX_WGPU_FORCE_COOP_F32` widens admission to
/// adapters that report no 8×8 f32 cooperative matrices; its geometry term is the alignment the
/// conv routes already ask for, so on them it has nothing left to widen.
fn coop_f32_admitted(
    dev: &wgpu::Device,
    k: u32,
    n: u32,
    bf16_weight_in_b: bool,
    alignment: CoopF32Alignment,
) -> bool {
    if mahbot_rlx_ir::env::flag("RLX_WGPU_MATMUL_F32_ONLY") {
        return false;
    }
    let disabled = mahbot_rlx_ir::env::flag("RLX_WGPU_NO_COOP_F32");
    let forced = mahbot_rlx_ir::env::flag("RLX_WGPU_FORCE_COOP_F32");
    let has_coop = dev
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX);
    let backend = crate::device::wgpu_device().map(|d| d.backend);
    // The Metal 32×32 form's own alignment, and the portable 8×8 form's; `alignment` swaps the first
    // for the second on the convolution GEMM routes.
    let metal_aligned = k.is_multiple_of(8) && n.is_multiple_of(32);
    let portable_aligned = k.is_multiple_of(8) && n.is_multiple_of(8);
    let aligned = match alignment {
        CoopF32Alignment::Metal => metal_aligned,
        CoopF32Alignment::Portable => portable_aligned,
    };
    let metal_coop = !disabled
        && has_coop
        && aligned
        && (forced || (matches!(backend, Some(wgpu::Backend::Metal)) && !bf16_weight_in_b));
    let vulkan_coop = !disabled
        && has_coop
        && portable_aligned
        && crate::device::coop_discrete_backend()
        && crate::device::coop_f32_8x8_supported();
    (metal_coop
        || vulkan_coop
        || (forced && has_coop && (metal_aligned || portable_aligned)))
        // Final gate: the kernel must have been shown to compute `a·b` ON THIS DEVICE.
        && crate::coop_probe::f32_path_ok(backend)
}

pub(crate) fn coop_f32_grid(m: u32, n: u32) -> (u32, u32) {
    if crate::device::wgpu_device().map(|d| d.backend) == Some(wgpu::Backend::Metal) {
        (n.div_ceil(32), m.div_ceil(32))
    } else {
        (m.div_ceil(8), n.div_ceil(8))
    }
}

pub fn coop_f32_direct_admitted(
    has_bias: u32,
    act_id: u32,
    m: u32,
    k: u32,
    n: u32,
    b_is_param: bool,
) -> bool {
    !b_is_param
        && has_bias == 0
        && act_id == 0xFFFF
        && m.is_multiple_of(32)
        && k.is_multiple_of(8)
        && n.is_multiple_of(32)
}

/// Which dense-matmul compute paths are legal for one specific call. A tuning table must not be
/// able to conjure either one here.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MatmulEligibility {
    pub coop_f16_f32acc: bool,
    pub coop16: bool,
    pub coop_f16_vk: bool,
    pub coop_f32: bool,
    pub f32: bool,
}

impl MatmulEligibility {
    fn only_f32() -> Self {
        Self {
            coop_f16_f32acc: false,
            coop16: false,
            coop_f16_vk: false,
            coop_f32: false,
            f32: true,
        }
    }

    fn allows(&self, v: MatmulCompute) -> bool {
        match v {
            MatmulCompute::CoopF16F32Acc => self.coop_f16_f32acc,
            MatmulCompute::Coop16 => self.coop16,
            MatmulCompute::CoopF16Vk => self.coop_f16_vk,
            MatmulCompute::CoopF32 => self.coop_f32,
            MatmulCompute::F32 => self.f32,
            // Never selectable from the table — see the struct doc.
            MatmulCompute::F16
            | MatmulCompute::Bf16Packed
            | MatmulCompute::CoopF16F32AccScratch => false,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn derive_matmul_compute(
    dev: &wgpu::Device,
    graph: &Graph,
    mirror_acts: &HashSet<NodeId>,
    a_id: NodeId,
    b_id: NodeId,
    m: u32,
    k: u32,
    n: u32,
) -> MatmulCompute {
    let (default, eligible) =
        derive_matmul_compute_default(dev, graph, mirror_acts, a_id, b_id, m, k, n);
    apply_matmul_tuning(m, k, n, default, eligible)
}

/// The compute path for the two convolution GEMM routes' multiplies — the im2col panel multiply and
/// the 1×1 pointwise one. Returns the path **and** the kernel to bind it with, because a bind group
/// carries the pipeline's own layout.
fn conv_gemm(
    dev: &wgpu::Device,
    mm_k: &'static Kernel,
    coop_kernel: Option<&'static Kernel>,
    m: u32,
    k: u32,
    n: u32,
) -> (MatmulCompute, &'static Kernel) {
    let coop_f32 = match crate::device::wgpu_device().map(|d| d.backend) {
        Some(wgpu::Backend::Metal) => {
            let (gx, gy) = coop_f32_grid(m, n);
            coop_kernel.is_some()
                && gx <= MAX_WORKGROUPS_PER_DIM
                && gy <= MAX_WORKGROUPS_PER_DIM
                && coop_f32_admitted(dev, k, n, false, CoopF32Alignment::Portable)
        }
        _ => false,
    };
    let eligible = MatmulEligibility {
        coop_f16_f32acc: false,
        coop16: false,
        coop_f16_vk: false,
        coop_f32,
        f32: true,
    };
    let picked = apply_matmul_tuning(
        m,
        k,
        n,
        if coop_f32 {
            MatmulCompute::CoopF32
        } else {
            MatmulCompute::F32
        },
        eligible,
    );
    match (picked, coop_kernel) {
        (MatmulCompute::CoopF32, Some(kernel)) => (picked, kernel),
        _ => (picked, mm_k),
    }
}

fn apply_matmul_tuning(
    m: u32,
    k: u32,
    n: u32,
    default: MatmulCompute,
    eligible: MatmulEligibility,
) -> MatmulCompute {
    let Some(want) = mahbot_rlx_gpu_dispatch::dispatch::resolve_matmul(
        crate::tuning::gpu_arch(),
        m as usize,
        k as usize,
        n as usize,
    )
    .as_wgpu_matmul()
    .map(matmul_compute_from_dispatch) else {
        return default;
    };
    if want == default {
        return default;
    }
    if eligible.allows(want) {
        want
    } else {
        if mahbot_rlx_ir::env::flag("RLX_VERBOSE") {
            eprintln!(
                "mahbot-rlx-wgpu: tuning cache picks {want:?} for m={m} k={k} n={n} \
                 but it is not eligible there — using {default:?}"
            );
        }
        default
    }
}

/// Bridge to the shared table's backend-agnostic variant enum. The consequence is exact and
/// confined to the table: it can name that family (which then means whichever of the two the
/// caller's eligibility admits, `CoopF16F32Acc` first), and `matmul_compute_from_dispatch` never
/// returns `CoopF16F32Acc`, so no cached entry can select it.
#[allow(dead_code)]
pub(crate) fn matmul_compute_to_dispatch(
    v: MatmulCompute,
) -> mahbot_rlx_gpu_dispatch::dispatch::WgpuMatmul {
    use mahbot_rlx_gpu_dispatch::dispatch::WgpuMatmul as D;
    match v {
        MatmulCompute::F32 => D::F32,
        MatmulCompute::F16 => D::F16,
        MatmulCompute::Coop16
        | MatmulCompute::CoopF16F32Acc
        | MatmulCompute::CoopF16F32AccScratch => D::Coop16,
        MatmulCompute::CoopF32 => D::CoopF32,
        MatmulCompute::CoopF16Vk => D::CoopF16Vk,
        MatmulCompute::Bf16Packed => D::Bf16Packed,
    }
}

pub(crate) fn matmul_compute_from_dispatch(
    v: mahbot_rlx_gpu_dispatch::dispatch::WgpuMatmul,
) -> MatmulCompute {
    use mahbot_rlx_gpu_dispatch::dispatch::WgpuMatmul as D;
    match v {
        D::F32 => MatmulCompute::F32,
        D::F16 => MatmulCompute::F16,
        D::Coop16 => MatmulCompute::Coop16,
        D::CoopF32 => MatmulCompute::CoopF32,
        D::CoopF16Vk => MatmulCompute::CoopF16Vk,
        D::Bf16Packed => MatmulCompute::Bf16Packed,
    }
}

/// Detects the BERT-style fused-QKV-then-narrow-then-attention pattern. EMPIRICAL FINDING: the
/// obvious "skip the narrow + read attention directly from QKV with stride 3·H·D" optimization
/// REGRESSED end- to-end perf 7-15× on Apple M4 Pro.
#[allow(dead_code)]
fn detect_qkv_narrow_pattern(
    graph: &Graph,
    q_id: NodeId,
    k_id: NodeId,
    v_id: NodeId,
) -> Option<(NodeId, u32)> {
    let unwrap_narrow = |id: NodeId| -> Option<(NodeId, usize, usize, usize)> {
        let node = graph.node(id);
        match &node.op {
            Op::Narrow { axis, start, len } => Some((node.inputs[0], *axis, *start, *len)),
            _ => None,
        }
    };
    let (q_src, q_axis, q_start, q_len) = unwrap_narrow(q_id)?;
    let (k_src, k_axis, k_start, k_len) = unwrap_narrow(k_id)?;
    let (v_src, v_axis, v_start, v_len) = unwrap_narrow(v_id)?;
    if q_src != k_src || k_src != v_src {
        return None;
    }
    if q_len != k_len || k_len != v_len {
        return None;
    }
    if q_start != 0 || k_start != q_len || v_start != q_len * 2 {
        return None;
    }
    let src_rank = graph.node(q_src).shape.dims().len();
    if q_axis + 1 != src_rank || k_axis + 1 != src_rank || v_axis + 1 != src_rank {
        return None;
    }
    Some((q_src, q_len as u32))
}

/// Detects the (FusedMatMulBiasAct → Narrow×3) split-QKV pattern that shows up at the start of
/// every BERT-style attention block. Different from the reverted "skip narrow + read attention
/// strided" approach because reads from each Q/K/V buffer remain sequential — the prefetcher stays
/// happy.
fn detect_residual_ln_tee_pattern(
    graph: &Graph,
) -> (
    HashMap<NodeId, (NodeId, NodeId, NodeId, NodeId, NodeId)>,
    HashSet<NodeId>,
) {
    use mahbot_rlx_ir::op::BinaryOp;
    let mut consumers: HashMap<NodeId, usize> = HashMap::new();
    let mut consumer_nodes: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for node in graph.nodes() {
        for &input in &node.inputs {
            *consumers.entry(input).or_insert(0) += 1;
            consumer_nodes.entry(input).or_default().push(node.id);
        }
    }
    for &out in &graph.outputs {
        *consumers.entry(out).or_insert(0) += 1;
    }
    let order: HashMap<NodeId, usize> = graph
        .nodes()
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id, i))
        .collect();

    let mut ln_to_tee = HashMap::new();
    let mut skip_adds = HashSet::new();
    for node in graph.nodes() {
        // BOTH norms. RmsNorm is the one that matters for Llama-class models, and it was excluded here
        // purely because the pattern was written for a LayerNorm vision transformer.
        if !matches!(&node.op, Op::LayerNorm { .. } | Op::RmsNorm { .. }) {
            continue;
        }
        if node.inputs.len() < 3 {
            continue;
        } // need [in, gamma, beta]
        let in_id = node.inputs[0];
        let in_node = graph.node(in_id);
        if !matches!(in_node.op, Op::Binary(BinaryOp::Add)) {
            continue;
        }
        // Only fire when Add has >= 2 consumers (otherwise `FuseResidualLN` already collapses it into
        // Op::FusedResidualLN upstream).
        if consumers.get(&in_id).copied().unwrap_or(0) < 2 {
            continue;
        }
        // Add must be plain — both operands shape-equal to LN's input and to each other.
        if in_node.inputs.len() != 2 {
            continue;
        }
        let h_id = in_node.inputs[0];
        let delta_id = in_node.inputs[1];
        if graph.node(h_id).shape.dims() != node.shape.dims() {
            continue;
        }
        if graph.node(delta_id).shape.dims() != node.shape.dims() {
            continue;
        }
        // The tee writes the sum as a side effect of the *norm's* step, and the Add's own step is
        // suppressed. That is only sound if every other reader of the Add runs after the norm — otherwise
        // it reads a slot nothing has written yet.
        let ln_pos = order.get(&node.id).copied().unwrap_or(usize::MAX);
        let early_reader = consumer_nodes.get(&in_id).is_some_and(|cs| {
            cs.iter()
                .any(|c| *c != node.id && order.get(c).copied().unwrap_or(usize::MAX) < ln_pos)
        });
        if early_reader {
            continue;
        }
        let gamma_id = node.inputs[1];
        let beta_id = node.inputs[2];
        ln_to_tee.insert(node.id, (h_id, delta_id, gamma_id, beta_id, in_id));
        skip_adds.insert(in_id);
    }
    (ln_to_tee, skip_adds)
}

pub(super) struct SnakeBetaPlan {
    pub x: NodeId,
    pub alpha: NodeId,
    pub beta: NodeId,
    pub bias: Option<NodeId>,
}

pub(crate) struct FoldGraph<'a> {
    graph: &'a Graph,
    consumers: HashMap<NodeId, Vec<NodeId>>,
    outputs: HashSet<NodeId>,
    order: HashMap<NodeId, usize>,
}

impl<'a> FoldGraph<'a> {
    pub(crate) fn new(graph: &'a Graph) -> Self {
        let mut consumers: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
        for node in graph.nodes() {
            for &input in &node.inputs {
                consumers.entry(input).or_default().push(node.id);
            }
        }
        Self {
            graph,
            consumers,
            outputs: graph.outputs.iter().copied().collect(),
            order: graph
                .nodes()
                .iter()
                .enumerate()
                .map(|(i, n)| (n.id, i))
                .collect(),
        }
    }

    fn sole_reader(&self, id: NodeId) -> Option<NodeId> {
        if self.outputs.contains(&id) {
            return None;
        }
        let cs = self.consumers.get(&id)?;
        let first = *cs.first()?;
        cs.iter().all(|c| *c == first).then_some(first)
    }

    fn readers(&self, id: NodeId) -> &[NodeId] {
        self.consumers.get(&id).map_or(&[], Vec::as_slice)
    }

    fn is_output(&self, id: NodeId) -> bool {
        self.outputs.contains(&id)
    }

    fn per_channel(&self, id: NodeId) -> Option<usize> {
        if !crate::buffer::is_parameter_storage(self.graph, id) {
            return None;
        }
        let n = self.graph.node(id);
        if n.shape.dtype() != mahbot_rlx_ir::DType::F32 {
            return None;
        }
        let d = all_static_dims(&n.shape)?;
        match d.as_slice() {
            [c] | [1, c, 1, 1] if *c > 0 => Some(*c),
            _ => None,
        }
    }

    fn split_by_channel(&self, ids: &[NodeId]) -> Option<(NodeId, usize, NodeId)> {
        ids.iter()
            .enumerate()
            .find_map(|(i, &a)| Some((a, self.per_channel(a)?, ids[1 - i])))
    }
}

/// Detects the DAC snake, `out = x + beta·sin²(alpha·x)`, written as the five nodes the sound
/// operands walk the channel with the time axis on the way out of a `[1, C, 1, L]` output, which is
/// the mid-axis singleton `region_input_modulus` refuses, so the chain stays five dispatches over
/// the same tensor today.
fn detect_snake_beta_pattern(
    fold: &FoldGraph<'_>,
    arena: &Arena,
    on_device: &dyn Fn(NodeId) -> bool,
) -> (HashMap<NodeId, SnakeBetaPlan>, HashSet<NodeId>) {
    use mahbot_rlx_ir::op::{Activation, BinaryOp};

    let graph = fold.graph;

    let mut out_to_snake = HashMap::new();
    let mut skip: HashSet<NodeId> = HashSet::new();
    for node in graph.nodes() {
        if !matches!(node.op, Op::Binary(BinaryOp::Add)) || node.inputs.len() != 2 {
            continue;
        }
        if node.shape.dtype() != mahbot_rlx_ir::DType::F32 {
            continue;
        }
        let Some(out_dims) = all_static_dims(&node.shape) else {
            continue;
        };
        if out_dims.len() != 4 || out_dims[0] != 1 || out_dims[2] != 1 {
            continue;
        }
        let (channels, inner) = (out_dims[1], out_dims[3]);
        if channels == 0 || inner == 0 {
            continue;
        }
        if channels > MAX_WORKGROUPS_PER_DIM as usize
            || inner.div_ceil(crate::kernels::SNAKE_BETA_WG as usize)
                > MAX_WORKGROUPS_PER_DIM as usize
        {
            continue;
        }
        for (xi, si) in [(0usize, 1usize), (1, 0)] {
            let (x, scale) = (node.inputs[xi], node.inputs[si]);
            if graph.node(x).shape != node.shape {
                continue;
            }
            let scale_node = graph.node(scale);
            if !matches!(scale_node.op, Op::Binary(BinaryOp::Mul)) || scale_node.inputs.len() != 2 {
                continue;
            }
            if fold.sole_reader(scale) != Some(node.id) {
                continue;
            }
            let Some((beta, beta_len, s2)) = fold.split_by_channel(&scale_node.inputs) else {
                continue;
            };
            if beta_len != channels || graph.node(s2).shape != node.shape {
                continue;
            }
            let s2_node = graph.node(s2);
            if !matches!(s2_node.op, Op::Binary(BinaryOp::Mul))
                || s2_node.inputs.len() != 2
                || s2_node.inputs[0] != s2_node.inputs[1]
            {
                continue;
            }
            let s = s2_node.inputs[0];
            if fold.sole_reader(s2) != Some(scale) || graph.node(s).shape != node.shape {
                continue;
            }
            if fold.sole_reader(s) != Some(s2) {
                continue;
            }
            let s_node = graph.node(s);
            let Op::Activation(Activation::Sin) = s_node.op else {
                continue;
            };
            if s_node.inputs.len() != 1 {
                continue;
            }
            let arg = s_node.inputs[0];
            if fold.sole_reader(arg) != Some(s) || graph.node(arg).shape != node.shape {
                continue;
            }
            let arg_node = graph.node(arg);
            if !matches!(arg_node.op, Op::Binary(BinaryOp::Mul)) || arg_node.inputs.len() != 2 {
                continue;
            }
            let Some((alpha, alpha_len, arg_x)) = fold.split_by_channel(&arg_node.inputs) else {
                continue;
            };
            if alpha_len != channels || arg_x != x {
                continue;
            }
            if ![arg, s, s2, scale].into_iter().all(on_device) {
                continue;
            }

            let mut x = x;
            let mut bias = None;
            let x_node = graph.node(x);
            let chain = [arg, s, s2, scale];
            if let Op::Binary(BinaryOp::Add) = x_node.op
                && x_node.inputs.len() == 2
                && x_node.shape == node.shape
                && !fold.is_output(x)
                && on_device(x)
                && !out_to_snake.contains_key(&x)
                && let readers = fold.readers(x)
                && !readers.is_empty()
                && readers.iter().all(|c| *c == arg || *c == node.id)
                && let Some((b, b_len, conv)) = fold.split_by_channel(&x_node.inputs)
                && b_len == channels
                && graph.node(conv).shape == node.shape
                && bias_fold_is_sound(fold, arena, &chain, x, conv, node.id)
            {
                x = conv;
                bias = Some(b);
            }

            skip.extend(chain);
            if bias.is_some() {
                skip.insert(x_node.id);
            }
            out_to_snake.insert(
                node.id,
                SnakeBetaPlan {
                    x,
                    alpha,
                    beta,
                    bias,
                },
            );
            break;
        }
    }
    (out_to_snake, skip)
}

struct GatherIndexBias {
    pub idx: NodeId,
    pub bias: f32,
}

/// Detects `out = Gather(table, Add(idx, c))` — a gather whose index carries a constant offset — so
/// the gather reads `idx` with `c` added in-kernel and the `Add` emits no step of its own. Both the
/// Add and the gather must be ones `on_device` answers true for: a straddle or host route emits no
/// step for the gather, so the Add's write would go with nothing to consume it.
fn detect_gather_index_bias(
    fold: &FoldGraph<'_>,
    arena: &Arena,
    on_device: &dyn Fn(NodeId) -> bool,
) -> (HashMap<NodeId, GatherIndexBias>, HashSet<NodeId>) {
    use mahbot_rlx_ir::op::BinaryOp;

    let graph = fold.graph;
    let one_element = |id: NodeId| -> bool {
        all_static_dims(&graph.node(id).shape).is_some_and(|d| d.iter().product::<usize>() == 1)
    };

    let mut plans: HashMap<NodeId, GatherIndexBias> = HashMap::new();
    let mut skip: HashSet<NodeId> = HashSet::new();
    for node in graph.nodes() {
        if !matches!(node.op, Op::Gather { axis: 0 }) || node.inputs.len() != 2 {
            continue;
        }
        let gather_id = node.id;
        if !one_element(node.inputs[1]) {
            continue;
        }
        let add = node.inputs[1];
        let add_node = graph.node(add);
        if !matches!(add_node.op, Op::Binary(BinaryOp::Add))
            || add_node.inputs.len() != 2
            || add_node.shape.dtype() != mahbot_rlx_ir::DType::F32
        {
            continue;
        }
        let constant = add_node
            .inputs
            .iter()
            .enumerate()
            .find_map(|(i, &operand)| {
                let Op::Constant { data } = &graph.node(operand).op else {
                    return None;
                };
                (data.len() == 4).then(|| {
                    (
                        f32::from_le_bytes([data[0], data[1], data[2], data[3]]),
                        add_node.inputs[1 - i],
                    )
                })
            });
        let Some((bias, idx)) = constant else {
            continue;
        };
        if !on_device(add)
            || !on_device(gather_id)
            || fold.sole_reader(add) != Some(gather_id)
            || !bias_fold_is_sound(fold, arena, &[], add, idx, gather_id)
        {
            continue;
        }
        plans.insert(gather_id, GatherIndexBias { idx, bias });
        skip.insert(add);
    }
    (plans, skip)
}

/// Whether a bias fold may read `x` at `out`'s position — the two conditions every bias-fold
/// detector's doc spells out, in the order they are cheap: nothing but the fold's own consumed
/// nodes (or a pinned Param/Input/Constant) may sit between the folded Add and `out`, and the bytes
/// of `x` and `out` must be disjoint, since the one dispatch reads the first while writing the
/// second.
fn bias_fold_is_sound(
    fold: &FoldGraph<'_>,
    arena: &Arena,
    consumed: &[NodeId],
    folded_add: NodeId,
    x: NodeId,
    out: NodeId,
) -> bool {
    let (Some(&add_pos), Some(&out_pos)) = (fold.order.get(&folded_add), fold.order.get(&out))
    else {
        return false;
    };
    if add_pos >= out_pos {
        return false;
    }
    let window_is_quiet = fold.graph.nodes()[add_pos + 1..out_pos].iter().all(|n| {
        consumed.contains(&n.id)
            || matches!(
                n.op,
                Op::Param { .. } | Op::Input { .. } | Op::Constant { .. }
            )
    });
    if !window_is_quiet {
        return false;
    }
    let (Some((cs, ce)), Some((os, oe))) = (
        arena.storage_span(fold.graph, x),
        arena.storage_span(fold.graph, out),
    ) else {
        return false;
    };
    ce <= os || oe <= cs
}

fn detect_split_qkv_pattern(graph: &Graph) -> HashMap<NodeId, (NodeId, NodeId, NodeId)> {
    let mut consumers: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for node in graph.nodes() {
        for &input in &node.inputs {
            consumers.entry(input).or_default().push(node.id);
        }
    }
    for &out_id in &graph.outputs {
        consumers.entry(out_id).or_default().push(NodeId(u32::MAX));
    }

    let mut result = HashMap::new();
    for node in graph.nodes() {
        if !matches!(node.op, Op::FusedMatMulBiasAct { activation: None }) {
            continue;
        }
        let cs = match consumers.get(&node.id) {
            Some(c) if c.len() == 3 => c,
            _ => continue,
        };
        let dims = node.shape.dims();
        if dims.is_empty() {
            continue;
        }
        let last_axis = dims.len() - 1;
        let n = dims[last_axis].unwrap_static();
        if n % 3 != 0 {
            continue;
        }
        let head_width = n / 3;

        // Each consumer must be a Narrow on the last axis, len = head_width.
        let mut narrows: Vec<(usize, NodeId)> = Vec::with_capacity(3);
        let mut all_match = true;
        for &c in cs {
            let cn = graph.node(c);
            match cn.op {
                Op::Narrow { axis, start, len }
                    if axis == last_axis && len == head_width && cn.inputs[0] == node.id =>
                {
                    narrows.push((start, c));
                }
                _ => {
                    all_match = false;
                    break;
                }
            }
        }
        if !all_match {
            continue;
        }
        narrows.sort_by_key(|&(start, _)| start);
        if narrows[0].0 != 0 || narrows[1].0 != head_width || narrows[2].0 != 2 * head_width {
            continue;
        }
        result.insert(node.id, (narrows[0].1, narrows[1].1, narrows[2].1));
    }
    result
}

#[derive(Clone)]
pub(crate) struct NormRopeMember {
    pub norm: NodeId,
    pub rope: NodeId,
    pub input: NodeId,
    pub gamma: NodeId,
    pub beta: NodeId,
    pub heads: u32,
}

pub(crate) struct NormRopeGroup {
    pub members: Vec<NormRopeMember>,
    pub seq: u32,
    pub inner: u32,
    pub cos: NodeId,
    pub sin: NodeId,
    pub cos_row_stride: u32,
    pub eps_bits: u32,
    pub split: Option<NormRopeSplit>,
}

fn spans_disjoint(a: Option<(u64, u64)>, b: Option<(u64, u64)>) -> bool {
    match (a, b) {
        (Some((as_, ae)), Some((bs, be))) => ae <= bs || be <= as_,
        _ => true,
    }
}

pub(crate) struct NormRopeSplit {
    pub src: NodeId,
    pub starts: [u32; 2],
    pub copy: Option<(NodeId, u32, u32)>,
}

fn all_static_dims(shape: &mahbot_rlx_ir::Shape) -> Option<Vec<usize>> {
    shape
        .dims()
        .iter()
        .map(|d| d.is_static().then(|| d.unwrap_static()))
        .collect()
}

/// `RmsNorm → RoPE` as one `Step::NormRope`, keyed by the node the step is emitted at (the last
/// member's rope), plus the nodes whose own steps the fold replaces. The admission is
/// `bias_fold_is_sound`'s rule, for the same reason: the step reads each norm's operand and writes
/// each rope's slot from one dispatch one or more node positions after the operand's last planned
/// reader, so every node strictly between must be consumed by the fold or write nothing at all, and
/// the bytes read must be disjoint from the bytes written.
pub(crate) fn detect_norm_rope_pattern(
    graph: &Graph,
    arena: &Arena,
    on_device: &dyn Fn(NodeId) -> bool,
    splits: &mut HashMap<NodeId, NarrowSplitGroup>,
    split_skip: &mut HashSet<NodeId>,
) -> (HashMap<NodeId, NormRopeGroup>, HashSet<NodeId>) {
    use mahbot_rlx_ir::op::RopeStyle;

    let ctx = NormRopeCtx::new(graph, arena);

    struct Candidate {
        member: NormRopeMember,
        seq: u32,
        inner: u32,
        cos: NodeId,
        sin: NodeId,
        cos_row_stride: u32,
        eps_bits: u32,
        /// The norm's own position — the far end of the window the fold must own.
        norm_pos: usize,
        rope_pos: usize,
        chain: Vec<NodeId>,
    }

    let mut cands: Vec<Candidate> = Vec::new();
    for node in graph.nodes() {
        let Op::Rope {
            head_dim,
            n_rot,
            style,
        } = node.op
        else {
            continue;
        };
        if style != RopeStyle::NeoX || n_rot != head_dim || head_dim == 0 || head_dim % 2 != 0 {
            continue;
        }
        // The rope's operand must be this one norm, through layout-only views.
        let mut cur = node.inputs[0];
        let mut chain: Vec<NodeId> = Vec::new();
        let norm = loop {
            let n = graph.node(cur);
            if matches!(n.op, Op::Reshape { .. })
                && !n.inputs.is_empty()
                && mahbot_rlx_compile::memory::is_pure_view(graph, n)
            {
                chain.push(cur);
                cur = n.inputs[0];
                continue;
            }
            break cur;
        };
        let Op::RmsNorm { axis, eps } = graph.node(norm).op else {
            continue;
        };
        let norm_node = graph.node(norm);
        if norm_node.inputs.len() != 3 {
            continue;
        }
        // Both suppressed steps must be ones the walk would have run on the device; a hosted norm or rope
        // keeps its own step.
        if !on_device(norm) || !on_device(node.id) {
            continue;
        }
        let head = chain.last().copied().unwrap_or(node.id);
        if !ctx.sole_user(norm, head) {
            continue;
        }
        let mut single = true;
        for (i, &v) in chain.iter().enumerate() {
            let want = if i == 0 { node.id } else { chain[i - 1] };
            if !ctx.sole_user(v, want) {
                single = false;
                break;
            }
        }
        if !single {
            continue;
        }
        let (input, gamma, beta) = (
            norm_node.inputs[0],
            norm_node.inputs[1],
            norm_node.inputs[2],
        );
        let (Some(in_dims), Some(x_dims)) = (
            all_static_dims(&graph.node(input).shape),
            all_static_dims(&node.shape),
        ) else {
            continue;
        };
        if in_dims.len() != 2 || x_dims.len() < 2 {
            continue;
        }
        let inner = in_dims[1];
        if inner != head_dim || !inner.is_multiple_of(2) {
            continue;
        }
        if axis != -1 && axis != (in_dims.len() as i32 - 1) {
            continue;
        }
        let seq = x_dims[x_dims.len() - 2];
        let batch: usize = x_dims[..x_dims.len() - 2].iter().product();
        if batch != 1 || seq == 0 || head_dim == 0 || x_dims[x_dims.len() - 1] % head_dim != 0 {
            continue;
        }
        let heads = x_dims[x_dims.len() - 1] / head_dim;
        if in_dims.iter().product::<usize>() / inner != seq * heads {
            continue;
        }
        let (cos, sin) = (node.inputs[1], node.inputs[2]);
        let Some(cos_dims) = all_static_dims(&graph.node(cos).shape) else {
            continue;
        };
        let cos_row_stride = mahbot_rlx_ir::shape::rope_table_stride(&graph.node(cos).shape, n_rot);
        if cos_dims.len() != 2
            || cos_dims[0] != seq
            || cos_row_stride != head_dim / 2
            || !graph
                .node(sin)
                .shape
                .dims()
                .eq(graph.node(cos).shape.dims())
        {
            continue;
        }
        cands.push(Candidate {
            member: NormRopeMember {
                norm,
                rope: node.id,
                input,
                gamma,
                beta,
                heads: heads as u32,
            },
            seq: seq as u32,
            inner: inner as u32,
            cos,
            sin,
            cos_row_stride: cos_row_stride as u32,
            eps_bits: eps.to_bits(),
            norm_pos: ctx.order[&norm],
            rope_pos: ctx.order[&node.id],
            chain,
        });
    }
    cands.sort_by_key(|c| c.rope_pos);

    let disjoint_or_same =
        |a: Option<(u64, u64)>, b: Option<(u64, u64)>| a == b || spans_disjoint(a, b);

    // One dispatch reads every operand while writing every rope's slot: each written span must be
    // disjoint (or exactly aliased) with its own member's reads, strictly disjoint from every other
    // member's, and strictly disjoint from the other written spans.
    let sound = |members: &[&NormRopeMember], c: &Candidate| -> bool {
        let writes: Vec<_> = members
            .iter()
            .map(|m| arena.storage_span(graph, m.rope))
            .collect();
        let reads: Vec<Vec<_>> = members
            .iter()
            .map(|m| {
                [m.input, m.gamma, m.beta]
                    .into_iter()
                    .chain([c.cos, c.sin])
                    .map(|id| arena.storage_span(graph, id))
                    .collect()
            })
            .collect();
        writes.iter().enumerate().all(|(j, &w)| {
            reads.iter().enumerate().all(|(k, rs)| {
                rs.iter().all(|&r| {
                    if k == j {
                        disjoint_or_same(r, w)
                    } else {
                        spans_disjoint(r, w)
                    }
                })
            }) && writes
                .iter()
                .enumerate()
                .all(|(k, &o)| k == j || spans_disjoint(o, w))
        })
    };
    let mut groups: HashMap<NodeId, NormRopeGroup> = HashMap::new();
    let mut skip: HashSet<NodeId> = HashSet::new();
    let index = PieceIndex::of(splits);
    let mut i = 0;
    while i < cands.len() {
        let first = &cands[i];
        let owned = |c: &Candidate| -> HashSet<NodeId> {
            c.chain
                .iter()
                .copied()
                .chain([c.member.norm, c.member.rope])
                .collect()
        };
        let mut members = vec![first.member.clone()];
        let mut own = owned(first);
        let mut last = i;
        if let Some(next) = cands.get(i + 1) {
            let same = next.seq == first.seq
                && next.inner == first.inner
                && next.cos == first.cos
                && next.sin == first.sin
                && next.cos_row_stride == first.cos_row_stride
                && next.eps_bits == first.eps_bits;
            let merged: HashSet<NodeId> = own.iter().copied().chain(owned(next)).collect();
            if same
                && ctx.quiet(first.norm_pos.min(next.norm_pos), next.rope_pos, &merged)
                && sound(&[&first.member, &next.member], first)
            {
                members.push(next.member.clone());
                own = merged;
                last = i + 1;
            }
        }
        if last == i
            && (!ctx.quiet(first.norm_pos, first.rope_pos, &own) || !sound(&[&first.member], first))
        {
            i += 1;
            continue;
        }
        let absorbed = match ctx.absorbed_split(&members, first.seq, first.inner, &index) {
            Some((split, emitter)) => {
                // The group must still be there: an earlier pair may have claimed it, and no step writes a claimed
                // piece.
                let Some(gone) = splits.remove(&emitter) else {
                    i = last + 1;
                    continue;
                };
                split_skip.extend(gone.pieces.iter().copied());
                Some(split)
            }
            None => None,
        };
        let emitter = members.last().expect("a group has a member").rope;
        for m in &members {
            skip.insert(m.norm);
            if m.rope != emitter {
                skip.insert(m.rope);
            }
        }
        groups.insert(
            emitter,
            NormRopeGroup {
                members,
                seq: first.seq,
                inner: first.inner,
                cos: first.cos,
                sin: first.sin,
                cos_row_stride: first.cos_row_stride,
                eps_bits: first.eps_bits,
                split: absorbed,
            },
        );
        i = last + 1;
    }
    (groups, skip)
}

/// The graph-level facts the norm+rope admission reads: node order, uses, graph
/// outputs, and the quiet-window rule that makes reading an operand past its
/// planned last reader sound.
struct NormRopeCtx<'a> {
    graph: &'a Graph,
    arena: &'a Arena,
    order: HashMap<NodeId, usize>,
    consumers: HashMap<NodeId, Vec<NodeId>>,
    outputs: HashSet<NodeId>,
}

/// The `detect_narrow_split_pattern` groups, by piece and by emitter, cloned so a
/// pair can find the split that fed it while the loop consumes groups out of
/// `splits`.
struct PieceIndex {
    owner: HashMap<NodeId, NodeId>,
    group: HashMap<NodeId, NarrowSplitGroup>,
}

impl PieceIndex {
    fn of(splits: &HashMap<NodeId, NarrowSplitGroup>) -> Self {
        Self {
            owner: splits
                .iter()
                .flat_map(|(e, g)| g.pieces.iter().map(move |p| (*p, *e)))
                .collect(),
            group: splits.iter().map(|(e, g)| (*e, g.clone())).collect(),
        }
    }
}

impl<'a> NormRopeCtx<'a> {
    fn new(graph: &'a Graph, arena: &'a Arena) -> Self {
        let order = graph
            .nodes()
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id, i))
            .collect();
        let mut consumers: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
        for node in graph.nodes() {
            for &input in &node.inputs {
                consumers.entry(input).or_default().push(node.id);
            }
        }
        Self {
            graph,
            arena,
            order,
            consumers,
            outputs: graph.outputs.iter().copied().collect(),
        }
    }

    /// The one node reading `id`, if that is the whole of its use and `id` is not
    /// a graph output — an output's slot must be written by a step, and this fold
    /// suppresses the step that would write it.
    fn sole_user(&self, id: NodeId, user: NodeId) -> bool {
        !self.outputs.contains(&id)
            && matches!(self.consumers.get(&id).map(Vec::as_slice), Some([only]) if *only == user)
    }

    /// Everything strictly between two positions must be the fold's own or write
    /// nothing, so no other step can write an operand between its planned death
    /// and the one dispatch that reads it.
    fn quiet(&self, from: usize, to: usize, owned: &HashSet<NodeId>) -> bool {
        self.graph.nodes()[from + 1..to].iter().all(|n| {
            owned.contains(&n.id)
                || mahbot_rlx_compile::memory::is_pure_view(self.graph, n)
                || matches!(
                    n.op,
                    Op::Param { .. } | Op::Input { .. } | Op::Constant { .. }
                )
        })
    }

    /// The split that fed a norm+rope pair, when one dispatch can own both: each
    /// member's operand is one of the split's pieces (through its own line of
    /// pure views), and the piece the pair does not read is copied. The window the
    /// fold must own starts at the split's own emitter — the row's last planned
    /// reader — because the step now reads that row at the pair's position, and
    /// the source must be strictly disjoint from every write.
    ///
    /// `index` is the piece-keyed snapshot of the split groups, so the answer does
    /// not depend on which groups an earlier pair already consumed; the caller
    /// removes the group it absorbed.
    fn absorbed_split(
        &self,
        members: &[NormRopeMember],
        seq: u32,
        inner: u32,
        index: &PieceIndex,
    ) -> Option<(NormRopeSplit, NodeId)> {
        if members.len() != 2 {
            return None;
        }
        let mut pieces: Vec<(NodeId, u32, u32)> = Vec::with_capacity(2);
        for m in members {
            let mut cur = m.input;
            let mut prev = m.norm;
            let piece = loop {
                if !self.sole_user(cur, prev) {
                    return None;
                }
                let n = self.graph.node(cur);
                if mahbot_rlx_compile::memory::is_pure_view(self.graph, n) && !n.inputs.is_empty() {
                    prev = cur;
                    cur = n.inputs[0];
                    continue;
                }
                let Op::Narrow { start, len, .. } = n.op else {
                    return None;
                };
                if (len as u64) != (seq as u64) * (m.heads as u64) * (inner as u64) {
                    return None;
                }
                break (cur, start as u32, len as u32);
            };
            pieces.push(piece);
        }
        let emitter = *index.owner.get(&pieces[0].0)?;
        if emitter != *index.owner.get(&pieces[1].0)? || pieces[0].0 == pieces[1].0 {
            return None;
        }
        let cut = index.group.get(&emitter)?;
        let mut leftover = cut
            .pieces
            .iter()
            .copied()
            .filter(|p| *p != pieces[0].0 && *p != pieces[1].0);
        let copy = match (leftover.next(), leftover.next()) {
            (None, _) => None,
            (Some(p), None) => match self.graph.node(p).op {
                Op::Narrow { start, len, .. } => Some((p, start as u32, len as u32)),
                _ => return None,
            },
            (Some(_), Some(_)) => return None,
        };
        if self.order[&emitter] >= self.order[&members[1].rope] {
            return None;
        }
        let mut owned: HashSet<NodeId> = cut.pieces.iter().copied().collect();
        for m in members {
            owned.extend([m.norm, m.rope]);
        }
        if !self.quiet(self.order[&emitter], self.order[&members[1].rope], &owned) {
            return None;
        }
        let src = self.arena.storage_span(self.graph, cut.src);
        let written: Vec<_> = members
            .iter()
            .map(|m| m.rope)
            .chain(copy.map(|(p, _, _)| p))
            .collect();
        if !written
            .iter()
            .all(|&w| spans_disjoint(src, self.arena.storage_span(self.graph, w)))
        {
            return None;
        }
        Some((
            NormRopeSplit {
                src: cut.src,
                starts: [pieces[0].1, pieces[1].1],
                copy,
            },
            emitter,
        ))
    }
}

/// The pieces one `Step::NarrowSplit` cuts from a single row, and the node it is
/// emitted at (the last piece, so every destination slot is already live and the
/// source is read at its planned last reader).
#[derive(Clone)]
pub(crate) struct NarrowSplitGroup {
    pub pieces: Vec<NodeId>,
    pub src: NodeId,
    pub total: u32,
}

/// A fused projection writes one `[1, q + k + v]` row and its three consumers
/// read it as three tensors; the decomposed form copies each piece with its own
/// `narrow` dispatch. This finds the 2–3 pieces of one row that cover its last
/// axis contiguously and turns them into one dispatch.
///
/// Admission is what makes one flat walk describe the cut: `outer == 1` (a single
/// row — with rows the pieces are strided), pieces contiguous from 0 and covering
/// the axis, the narrows adjacent in node order, every destination span disjoint
/// from the source's (an exact alias is allowed; each thread reads its own element
/// before writing it), and a real dtype — the kernel moves one f32 word per
/// element, so a complex row's packs need the plain `narrow`'s lane handling.
/// `on_device` is the walk's own routing answer, so a piece the plain form would
/// have staged on the host keeps its own step.
pub(crate) fn detect_narrow_split_pattern(
    graph: &Graph,
    arena: &Arena,
    on_device: bool,
) -> (HashMap<NodeId, NarrowSplitGroup>, HashSet<NodeId>) {
    // One compile-global answer for every piece: a walk that stages structure
    // work on the host keeps all of them.
    if !on_device {
        return (HashMap::new(), HashSet::new());
    }
    let order: HashMap<NodeId, usize> = graph
        .nodes()
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id, i))
        .collect();
    let mut consumers: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for node in graph.nodes() {
        for &input in &node.inputs {
            consumers.entry(input).or_default().push(node.id);
        }
    }
    let span = |id: NodeId| arena.storage_span(graph, id);

    let mut groups: HashMap<NodeId, NarrowSplitGroup> = HashMap::new();
    let mut skip: HashSet<NodeId> = HashSet::new();
    for node in graph.nodes() {
        let Some(cs) = consumers.get(&node.id) else {
            continue;
        };
        if cs.len() < 2 || cs.len() > 3 || node.shape.dtype().is_complex() {
            continue;
        }
        let Some(dims) = all_static_dims(&node.shape) else {
            continue;
        };
        if dims.is_empty() {
            continue;
        }
        let axis = dims.len() - 1;
        if dims[..axis].iter().product::<usize>() != 1 {
            continue;
        }
        let mut pieces: Vec<(usize, usize, NodeId)> = Vec::with_capacity(cs.len());
        let mut all = true;
        for &c in cs {
            let cn = graph.node(c);
            match cn.op {
                Op::Narrow {
                    axis: a,
                    start,
                    len,
                } if a == axis => pieces.push((start, len, c)),
                _ => {
                    all = false;
                    break;
                }
            }
        }
        if !all {
            continue;
        }
        pieces.sort_by_key(|p| p.0);
        let mut at = 0usize;
        for (start, len, _) in &pieces {
            if *start != at {
                all = false;
                break;
            }
            at += len;
        }
        if !all || at != dims[axis] {
            continue;
        }
        // Adjacent in node order: nothing else can write a destination between
        // its own slot's birth and the one dispatch that fills it.
        let mut adjacent = true;
        for w in pieces.windows(2) {
            if order[&w[1].2] != order[&w[0].2] + 1 {
                adjacent = false;
            }
        }
        if !adjacent {
            continue;
        }
        let src = span(node.id);
        let dsts: Vec<_> = pieces.iter().map(|(_, _, id)| span(*id)).collect();
        let sound = dsts.iter().enumerate().all(|(i, &d)| {
            (src == d || spans_disjoint(src, d))
                && dsts
                    .iter()
                    .enumerate()
                    .all(|(j, &o)| i == j || spans_disjoint(o, d))
        });
        if !sound {
            continue;
        }
        let emitter = pieces.last().expect("two pieces at least").2;
        for (_, _, id) in &pieces {
            if *id != emitter {
                skip.insert(*id);
            }
        }
        groups.insert(
            emitter,
            NarrowSplitGroup {
                pieces: pieces.iter().map(|(_, _, id)| *id).collect(),
                src: node.id,
                total: dims[axis] as u32,
            },
        );
    }
    (groups, skip)
}

fn node_is_arena_param(param_offsets: &HashMap<String, NodeId>, id: NodeId) -> bool {
    param_offsets.values().any(|&nid| nid == id)
}

fn traces_to_param(graph: &Graph, mut id: NodeId) -> bool {
    loop {
        let node = graph.node(id);
        match &node.op {
            Op::Param { .. } => return true,
            Op::Cast { .. } | Op::Reshape { .. } | Op::Transpose { .. } => {
                if node.inputs.is_empty() {
                    return false;
                }
                id = node.inputs[0];
            }
            _ => return false,
        }
    }
}

pub(crate) use mahbot_rlx_compile::memory::is_static_weight_tensor;

fn tensor_is_graph_param(
    graph: &Graph,
    param_offsets: &HashMap<String, NodeId>,
    id: NodeId,
) -> bool {
    node_is_arena_param(param_offsets, id) || traces_to_param(graph, id)
}

fn traces_to_input(graph: &Graph, mut id: NodeId) -> bool {
    loop {
        let node = graph.node(id);
        match &node.op {
            Op::Input { .. } => return true,
            Op::Cast { .. } | Op::Reshape { .. } => {
                if node.inputs.is_empty() {
                    return false;
                }
                id = node.inputs[0];
            }
            _ => return false,
        }
    }
}

fn schedule_uses_coop_f16_vk(schedule: &[Step]) -> bool {
    schedule.iter().any(|s| {
        matches!(
            s,
            Step::Matmul {
                compute_precision: MatmulCompute::CoopF16Vk,
                ..
            } | Step::MatmulQkv {
                kind: MatmulQkvKind::CoopF16Vk,
                ..
            }
        )
    })
}

fn register_coop_f16_vk_b_param(
    map: &mut HashMap<u32, String>,
    param_offsets: &HashMap<String, NodeId>,
    b_id: NodeId,
    b_off_f32: u32,
    compute: MatmulCompute,
) {
    if compute != MatmulCompute::CoopF16Vk {
        return;
    }
    for (name, &id) in param_offsets {
        if id == b_id {
            map.insert(b_off_f32, name.clone());
            return;
        }
    }
}

fn tensor_host_name(
    input_offsets: &HashMap<String, NodeId>,
    param_offsets: &HashMap<String, NodeId>,
    id: NodeId,
) -> String {
    for (name, &nid) in input_offsets {
        if nid == id {
            return name.clone();
        }
    }
    for (name, &nid) in param_offsets {
        if nid == id {
            return name.clone();
        }
    }
    panic!("mahbot-rlx-wgpu: CoopF16Vk host activation source {id} is not an input or param");
}

fn host_tensor_f32<'a>(
    name: &str,
    inputs: &'a [(&str, &[f32])],
    stashed_params: &'a HashMap<String, Vec<f32>>,
) -> Option<&'a [f32]> {
    inputs
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, d)| *d)
        .or_else(|| stashed_params.get(name).map(|v| v.as_slice()))
}

fn apply_activation_host(act: Activation, data: &[f32]) -> Vec<f32> {
    data.iter()
        .map(|&x| match act {
            Activation::Relu => x.max(0.0),
            Activation::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            Activation::Tanh => x.tanh(),
            Activation::Exp => x.exp(),
            Activation::Log => x.ln(),
            Activation::Sqrt => x.sqrt(),
            Activation::Rsqrt => 1.0 / x.sqrt(),
            Activation::Neg => -x,
            Activation::Abs => x.abs(),
            Activation::Gelu | Activation::GeluApprox => {
                let c = 0.797_884_6_f32;
                let x3 = x * x * x;
                let inner = (c * (x + 0.044_715 * x3)).clamp(-15.0, 15.0);
                0.5 * x * (1.0 + inner.tanh())
            }
            Activation::Silu => {
                let nx = (-x).clamp(-88.0, 88.0);
                x / (1.0 + nx.exp())
            }
            Activation::Round => x.round(),
            Activation::Sin => x.sin(),
            Activation::Cos => x.cos(),
            Activation::Tan => x.tan(),
            Activation::Atan => x.atan(),
            Activation::Recip => 1.0 / x,
            Activation::Floor => x.floor(),
            Activation::Ceil => x.ceil(),
            Activation::Sign => {
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }
            Activation::Softplus => x.max(0.0) + (-(x.abs())).exp().ln_1p(),
            Activation::Elu => {
                if x > 0.0 {
                    x
                } else {
                    x.exp() - 1.0
                }
            }
            Activation::Erf => {
                let s = x.signum();
                let ax = x.abs();
                let t = 1.0 / (1.0 + 0.327_591_1 * ax);
                s * (1.0
                    - (((((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_8) * t - 0.284_496_74)
                        * t
                        + 0.254_829_6)
                        * t)
                        * (-ax * ax).exp())
            }
            Activation::HardSwish => x * (x + 3.0).clamp(0.0, 6.0) / 6.0,
            Activation::HardSigmoid => (x / 6.0 + 0.5).clamp(0.0, 1.0),
            Activation::Mish => x * (x.max(0.0) + (-(x.abs())).exp().ln_1p()).tanh(),
            Activation::Softsign => x / (1.0 + x.abs()),
            Activation::LogSigmoid => x.min(0.0) - (-(x.abs())).exp().ln_1p(),
        })
        .collect()
}

fn collect_coop_f16_vk_mirror_activations(graph: &Graph, dev: &wgpu::Device) -> HashSet<NodeId> {
    let mut acts = HashSet::new();
    for node in graph.nodes() {
        if !matches!(node.op, Op::MatMul) {
            continue;
        }
        let a_id = node.inputs[0];
        let b_id = node.inputs[1];
        let a_shape = graph.node(a_id).shape.dims();
        let b_shape = graph.node(b_id).shape.dims();
        if a_shape.len() != 2 || b_shape.len() != 2 {
            continue;
        }
        let m = a_shape[0].unwrap_static() as u32;
        let k = a_shape[1].unwrap_static() as u32;
        let n = b_shape[1].unwrap_static() as u32;
        if !coop_f16_vk_eligible(dev, m, k, n) || !traces_to_param(graph, b_id) {
            continue;
        }
        if matches!(graph.node(a_id).op, Op::Activation(_)) {
            acts.insert(a_id);
        }
        if matches!(graph.node(b_id).op, Op::Activation(_)) {
            acts.insert(b_id);
        }
    }
    acts
}

fn maybe_push_coop_f16_vk_casts(
    graph: &Graph,
    a_id: NodeId,
    b_id: NodeId,
    mirror_acts: &HashSet<NodeId>,
    device: &wgpu::Device,
    arena: &Arena,
    schedule: &mut Vec<Step>,
    uniforms: &mut Vec<wgpu::Buffer>,
    bind_groups: &mut Vec<wgpu::BindGroup>,
    mm_cast: &Option<&'static Kernel>,
    compute_precision: MatmulCompute,
    m: u32,
    k: u32,
    batch: u32,
    n: u32,
) {
    if compute_precision != MatmulCompute::CoopF16Vk {
        return;
    }
    let batch_n = batch.max(1);
    if !traces_to_input(graph, a_id)
        && !traces_to_param(graph, a_id)
        && !mirror_acts.contains(&a_id)
    {
        let a_elems = m.saturating_mul(k).saturating_mul(batch_n);
        let (base, size) = arena_window_for_nodes(device, arena, &[a_id]);
        push_cast_f32_to_f16_step(
            device,
            arena,
            base,
            size,
            schedule,
            uniforms,
            bind_groups,
            mm_cast,
            None,
            0,
            (arena.offset(a_id) / 4) as u32,
            a_elems,
        );
    }
    if !traces_to_input(graph, b_id)
        && !traces_to_param(graph, b_id)
        && !mirror_acts.contains(&b_id)
    {
        let b_elems = k.saturating_mul(n).saturating_mul(batch_n);
        let (base, size) = arena_window_for_nodes(device, arena, &[b_id]);
        push_cast_f32_to_f16_step(
            device,
            arena,
            base,
            size,
            schedule,
            uniforms,
            bind_groups,
            mm_cast,
            None,
            0,
            (arena.offset(b_id) / 4) as u32,
            b_elems,
        );
    }
}

fn build_matmul_qkv_coop_f16_vk_bind_group(
    device: &wgpu::Device,
    mqk: &Kernel,
    arena: &Arena,
    arena_base: u64,
    arena_size: u64,
    params: &wgpu::Buffer,
    k: u32,
    n: u32,
    b_off: u32,
    a_f16: (u64, u64),
) -> (wgpu::BindGroup, u32, u32) {
    let f16_buf = arena
        .f16_mirror(device)
        .expect("CoopF16Vk QKV requires SHADER_F16 f16 shadow arena");
    let (base, size, base_elem) = coop_f16_vk_window(
        device,
        f16_buf.size(),
        &[a_f16, (b_off as u64, k as u64 * n as u64)],
    );
    let f16_res = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer: f16_buf,
        offset: base,
        size: NonZeroU64::new(size),
    });
    let rebased_b = b_off - base_elem;
    let rebased_a = a_f16.0 as u32 - base_elem;
    (
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mahbot-rlx-wgpu matmul_qkv_coop_f16_vk bg"),
            layout: &mqk.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: f16_res,
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: {
                        let (b, l) = arena_bind_buf(arena, arena_base);
                        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: b,
                            offset: l,
                            size: NonZeroU64::new(arena_size),
                        })
                    },
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params.as_entire_binding(),
                },
            ],
        }),
        rebased_b,
        rebased_a,
    )
}

/// Append a CastF32ToF16 pre-pass: mirrors `arena[off..off+len]` (f32) into an f16 buffer so coop
/// matmul kernels can read operands as f16. `None` is the weight mirror ([`Arena::f16_mirror`]),
/// which is indexed by the same logical element as the arena window, so the offset is the source's
/// own — and which is materialised here, because a pre-pass that feeds a mirror-reading kernel is
/// itself a reader.
#[allow(clippy::too_many_arguments)]
fn push_cast_f32_to_f16_step(
    device: &wgpu::Device,
    arena: &Arena,
    arena_base: u64,
    arena_size: u64,
    schedule: &mut Vec<Step>,
    uniforms: &mut Vec<wgpu::Buffer>,
    bind_groups: &mut Vec<wgpu::BindGroup>,
    mm_cast: &Option<&'static Kernel>,
    dst: Option<(&wgpu::Buffer, u32)>,
    scale_bits: u32,
    src_off: u32,
    len: u32,
) {
    let kernel = match mm_cast {
        Some(k) => *k,
        None => return, // device lacks SHADER_F16; fall through, dispatch will skip
    };
    let (f16_buf, f16_base, f16_size, f16_base_elem) = match dst {
        Some((b, _)) => (b, 0, b.size(), 0),
        None => {
            let Some(b) = arena.f16_mirror(device) else {
                return;
            };
            let (base, size, base_elem) =
                coop_f16_vk_window(device, b.size(), &[(src_off as u64, len as u64)]);
            (b, base, size, base_elem)
        }
    };
    let p = CastF32ToF16Params {
        src_off: match dst {
            None => src_off - (arena_base / 4) as u32,
            Some(_) => src_off,
        },
        len,
        dst_off: dst.map_or(src_off - f16_base_elem, |(_, off)| off),
        scale_bits,
        mode: 0,
        _p0: 0,
        _p1: 0,
        _p2: 0,
    };
    let u = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mahbot-rlx-wgpu cast_f32_to_f16 uniform"),
        size: std::mem::size_of::<CastF32ToF16Params>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let dev = wgpu_device().expect("mahbot-rlx-wgpu: device gone");
    dev.queue.write_buffer(&u, 0, bytemuck::bytes_of(&p));
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mahbot-rlx-wgpu cast_f32_to_f16 bg"),
        layout: &kernel.bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: f16_buf,
                    offset: f16_base,
                    size: NonZeroU64::new(f16_size),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: arena_bind_buf(arena, arena_base).0,
                    offset: arena_bind_buf(arena, arena_base).1,
                    size: NonZeroU64::new(arena_size),
                }),
            },
        ],
    });
    schedule.push(Step::CastF32ToF16 { params: p });
    uniforms.push(u);
    bind_groups.push(bg);
}

#[allow(clippy::too_many_arguments)]
fn build_matmul_bind_group(
    device: &wgpu::Device,
    mm_k: &Kernel,
    _mm_w: &Kernel,
    mm_f16w: &Option<&'static Kernel>,
    mm_bf16w: &'static Kernel,
    mm_f16c: &Option<&'static Kernel>,
    mm_coop: &Option<&'static Kernel>,
    _mm_coop_f32: &Option<&'static Kernel>,
    scratch_b16: Option<&wgpu::Buffer>,
    arena: &Arena,
    arena_base: u64,
    arena_size: u64,
    params: &wgpu::Buffer,
    b_is_param: bool,
    compute_precision: MatmulCompute,
    k: u32,
    n: u32,
    batch: u32,
    b_off: u32,
    b_batch_stride: u32,
    a_f16: (u64, u64),
    a_off_f16: &mut u32,
) -> (wgpu::BindGroup, u32) {
    if b_is_param
        && compute_precision == MatmulCompute::Bf16Packed
        && let Some(bf16_buf) = &arena.bf16_weight_buffer
    {
        return (
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mahbot-rlx-wgpu matmul_bf16w bg"),
                layout: &mm_bf16w.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: arena_bind_buf(arena, arena_base).0,
                            offset: arena_bind_buf(arena, arena_base).1,
                            size: NonZeroU64::new(arena_size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: bf16_buf.as_entire_binding(),
                    },
                ],
            }),
            b_off,
        );
    }
    // The f16 arms below bind the mirror, so they are the reason it exists: each materialises it
    // through `Arena::f16_mirror` *after* its own kernel check, so an arm that cannot be built never
    // allocates one.
    if compute_precision == MatmulCompute::CoopF16Vk
        && let Some(coop_vk) = matmul_coop_f16_vulkan_active_kernel(device, n)
        && let Some(f16_buf) = arena.f16_mirror(device)
    {
        let b_span = (batch.max(1) as u64 - 1) * b_batch_stride as u64 + k as u64 * n as u64;
        let (f16_base, f16_size, base_elem) =
            coop_f16_vk_window(device, f16_buf.size(), &[a_f16, (b_off as u64, b_span)]);
        *a_off_f16 = a_f16.0 as u32 - base_elem;
        let rebased_b = b_off - base_elem;
        let f16_res = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: f16_buf,
            offset: f16_base,
            size: NonZeroU64::new(f16_size),
        });
        return (
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mahbot-rlx-wgpu matmul_coop_f16_vulkan bg"),
                layout: &coop_vk.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: f16_res,
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: arena_bind_buf(arena, arena_base).0,
                            offset: arena_bind_buf(arena, arena_base).1,
                            size: NonZeroU64::new(arena_size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: params.as_entire_binding(),
                    },
                ],
            }),
            rebased_b,
        );
    }
    // CoopF32 reads A and B from the f32 arena, so B need not be a Param. The kernel (aligned vs edge)
    // must match the one `run` dispatches.
    if compute_precision == MatmulCompute::CoopF32
        && let Some(coop_f32) = crate::kernels::matmul_coop_f32_kernel_for(device, k, n)
    {
        return (
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mahbot-rlx-wgpu matmul_coop_f32 bg"),
                layout: &coop_f32.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: arena_bind_buf(arena, arena_base).0,
                            offset: arena_bind_buf(arena, arena_base).1,
                            size: NonZeroU64::new(arena_size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params.as_entire_binding(),
                    },
                ],
            }),
            b_off,
        );
    }
    if compute_precision == MatmulCompute::CoopF16F32AccScratch
        && let (Some(b16), Some(f16acc)) = (
            scratch_b16,
            crate::kernels::matmul_coop_f16_f32acc_kernel(device),
        )
    {
        return (
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mahbot-rlx-wgpu matmul_coop_f16_f32acc scratch bg"),
                layout: &f16acc.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: arena_bind_buf(arena, arena_base).0,
                            offset: arena_bind_buf(arena, arena_base).1,
                            size: NonZeroU64::new(arena_size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: b16.as_entire_binding(),
                    },
                ],
            }),
            b_off,
        );
    }
    if b_is_param
        && compute_precision == MatmulCompute::CoopF16F32Acc
        && let Some(f16acc) = crate::kernels::matmul_coop_f16_f32acc_kernel(device)
        && let Some(f16_buf) = arena.f16_mirror(device)
    {
        let (f16_res, rebased_b) =
            f16_weight_binding(device, f16_buf, b_off, k, n, batch, b_batch_stride);
        return (
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mahbot-rlx-wgpu matmul_coop_f16_f32acc bg"),
                layout: &f16acc.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: arena_bind_buf(arena, arena_base).0,
                            offset: arena_bind_buf(arena, arena_base).1,
                            size: NonZeroU64::new(arena_size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: f16_res,
                    }, // weights
                ],
            }),
            rebased_b,
        );
    }
    if b_is_param
        && compute_precision == MatmulCompute::Coop16
        && let Some(coop) = mm_coop
        && let Some(f16_buf) = arena.f16_mirror(device)
    {
        let (f16_res, rebased_b) =
            f16_weight_binding(device, f16_buf, b_off, k, n, batch, b_batch_stride);
        return (
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mahbot-rlx-wgpu matmul_coop16 bg"),
                layout: &coop.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: arena_bind_buf(arena, arena_base).0,
                            offset: arena_bind_buf(arena, arena_base).1,
                            size: NonZeroU64::new(arena_size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: f16_res,
                    }, // weights
                ],
            }),
            rebased_b,
        );
    }
    if b_is_param
        && compute_precision == MatmulCompute::F16
        && let Some(f16c) = mm_f16c
        && let Some(f16_buf) = arena.f16_mirror(device)
    {
        let (f16_res, rebased_b) =
            f16_weight_binding(device, f16_buf, b_off, k, n, batch, b_batch_stride);
        return (
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mahbot-rlx-wgpu matmul_f16_compute bg"),
                layout: &f16c.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: arena_bind_buf(arena, arena_base).0,
                            offset: arena_bind_buf(arena, arena_base).1,
                            size: NonZeroU64::new(arena_size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: f16_res,
                    },
                ],
            }),
            rebased_b,
        );
    }
    let f16w_opt_in = mahbot_rlx_ir::env::flag("RLX_WGPU_F16_WEIGHTS");
    if b_is_param
        && f16w_opt_in
        && let Some(f16w) = mm_f16w
        && let Some(f16_buf) = arena.f16_mirror(device)
    {
        let (f16_res, rebased_b) =
            f16_weight_binding(device, f16_buf, b_off, k, n, batch, b_batch_stride);
        return (
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mahbot-rlx-wgpu matmul_f16w bg"),
                layout: &f16w.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: arena_bind_buf(arena, arena_base).0,
                            offset: arena_bind_buf(arena, arena_base).1,
                            size: NonZeroU64::new(arena_size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: f16_res,
                    },
                ],
            }),
            rebased_b,
        );
    }
    (
        bind_arena_window(device, mm_k, arena, arena_base, arena_size, params),
        b_off,
    )
}

#[cfg(test)]
mod dispatch_dims_tests {
    use super::*;

    #[test]
    fn the_grid_splits_into_two_dimensions_at_the_dimension_cap() {
        let wg = crate::kernels::FRAMES_WORKGROUP;
        let one_row = MAX_WORKGROUPS_PER_DIM * wg;
        assert_eq!(
            dispatch_dims(one_row, wg),
            (MAX_WORKGROUPS_PER_DIM, 1, 1),
            "exactly one dimension's worth stays one-dimensional"
        );
        let (gx, gy, gz) = dispatch_dims(one_row + 1, wg);
        assert_eq!((gx, gz), (MAX_WORKGROUPS_PER_DIM, 1));
        assert_eq!(
            gy, 2,
            "one workgroup past the first dimension needs a second"
        );
        let covered = gx as u64 * gy as u64 * wg as u64;
        let wanted = (one_row + 1) as u64;
        assert!(
            covered >= wanted && covered - wanted < gx as u64 * wg as u64,
            "the grid must cover the workload in whole workgroup rows and no more: covered \
             {covered}"
        );
        let linearization: String = crate::kernels::FRAMES_WGSL
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            linearization.contains("gid.x + gid.y * nwg.x * WG"),
            "the shader's linearization must be the one this grid assumes"
        );
    }
}

#[cfg(test)]
mod conv_route_decision_tests {
    use super::*;
    use mahbot_rlx_ir::{DType, Shape};

    fn panel_budget_is_a_lever() -> bool {
        let Some(value) = mahbot_rlx_ir::env::var("RLX_WGPU_IM2COL_PANEL_BYTES") else {
            return false;
        };
        eprintln!("skip: RLX_WGPU_IM2COL_PANEL_BYTES={value} is a bisect, not the default");
        true
    }

    #[test]
    fn the_pointwise_bar_is_frozen_against_the_im2col_floors() {
        assert!(!pointwise_admitted(128, 3000));
        assert!(pointwise_admitted(256, 2048), "the bar itself");
        assert!(!pointwise_admitted(256, 2047));
        assert!(pointwise_admitted(768, 800));
    }

    #[test]
    fn the_col_reservation_follows_the_shape_and_the_binding_window() {
        if panel_budget_is_a_lever() {
            return;
        }
        let (band, col_elems) = band_graph();
        let col_elems = col_elems.expect("the band shape clears the effective floors");
        let col_bytes = col_elems * 4;
        let aligned = col_bytes.div_ceil(256) * 256;
        let planned = 1u64 << 20;
        assert_eq!(
            conv_im2col_scratch_bytes(&band, planned as usize, planned + aligned, || false),
            aligned as usize,
            "a window with room for the panel reserves exactly it, 256-byte aligned"
        );
        assert_eq!(
            conv_im2col_scratch_bytes(&band, planned as usize, planned + col_bytes - 1, || false),
            0,
            "a window one byte short of the panel drops it"
        );
        assert_eq!(
            conv_im2col_scratch_bytes(&band, planned as usize, u64::MAX, || false),
            aligned as usize,
            "an unlimited window reserves it whatever the plan costs"
        );
        let w = (im2col_min_spatial() * 2).max(64) as usize;
        let c_in = (im2col_min_k().div_ceil(25) as usize)
            .max((CONV_IM2COL_MAX_COL_BYTES as usize).div_ceil(25 * w * 4));
        let (huge, huge_elems) =
            conv_graph(c_in, im2col_min_cout() as usize, [1, w], [5, 5], [2, 2]);
        assert!(huge_elems.expect("floor-clearing shape") * 4 > CONV_IM2COL_MAX_COL_BYTES);
        assert_eq!(conv_im2col_scratch_bytes(&huge, 0, u64::MAX, || false), 0);
        assert_eq!(compute_scratch_bytes(&band), 0);
    }

    #[test]
    fn the_col_reservation_scales_with_the_batch() {
        if panel_budget_is_a_lever() {
            return;
        }
        let side = (im2col_min_spatial() as f64).sqrt().ceil() as usize;
        let c_in = (im2col_min_k().div_ceil(9) as usize).max(64);
        let c_out = im2col_min_cout() as usize;
        let (one, elems1) = conv_graph_batch(1, c_in, c_out, [side, side], [3, 3], [1, 1]);
        let (two, elems2) = conv_graph_batch(2, c_in, c_out, [side, side], [3, 3], [1, 1]);
        let elems1 = elems1.expect("the band shape clears the effective floors");
        let elems2 = elems2.expect("a batch-2 conv is admitted by the shape decision");
        assert!(elems1 > 0);
        assert_eq!(elems2, 2 * elems1, "one panel per image");
        let bytes1 = conv_im2col_scratch_bytes(&one, 0, u64::MAX, || false);
        let bytes2 = conv_im2col_scratch_bytes(&two, 0, u64::MAX, || false);
        assert!(bytes2 > 0, "a batch-2 conv reserves its panels");
        assert_eq!(
            (bytes1 as u64, bytes2 as u64),
            (elems1 * 4, elems2 * 4),
            "and both fixtures book their panels in full, so neither is cut"
        );
        assert_eq!(
            bytes2,
            2 * bytes1,
            "the reservation doubles with the batch while it is one chunk of one panel per \
             image (the 256-byte alignment is preserved)"
        );
    }

    #[test]
    fn the_panel_reservation_stops_scaling_with_the_rung() {
        if panel_budget_is_a_lever() {
            return;
        }
        const LADDER: [(u64, u64, u64); 6] = [
            (128, 1_024, 8_847_360),
            (256, 2_048, 12_165_120),
            (384, 3_072, 13_271_040),
            (512, 4_096, 14_376_960),
            (640, 5_120, 14_929_920),
            (768, 6_144, 15_482_880),
        ];
        for (frames, columns, reservation) in LADDER {
            let panel = ConvColPanel {
                k_total: 480 * 9,
                images: 1,
                spatial: columns,
            };
            assert!(
                panel.whole_bytes() > reservation,
                "the rung at {frames} frames is past one chunk, or it would prove nothing"
            );
            assert_eq!(
                panel.chunk_bytes(),
                reservation,
                "the front's panel books one chunk at {frames} frames"
            );
            assert!(
                panel.chunk_bytes() <= CONV_IM2COL_PANEL_BYTES,
                "and the chunk fits the budget at {frames} frames"
            );
            assert_eq!(
                panel.chunk_cols() % CONV_IM2COL_CHUNK_COLS,
                0,
                "whole tiles"
            );
        }
        let single = ConvColPanel {
            k_total: 480 * 9,
            images: 1,
            spatial: 32 * 19,
        };
        assert_eq!(single.chunk_cols(), single.spatial, "one chunk, as it was");
        assert_eq!(single.chunk_bytes(), single.whole_bytes());
        let pair = ConvColPanel {
            k_total: 480 * 9,
            images: 2,
            spatial: 32 * 19,
        };
        assert_eq!(pair.chunk_bytes(), 11_059_200, "the pair is cut, not grown");
        let huge = ConvColPanel {
            k_total: CONV_IM2COL_PANEL_BYTES / 4 / CONV_IM2COL_CHUNK_COLS + 1,
            images: 1,
            spatial: 4_096,
        };
        assert_eq!(
            huge.chunk_cols(),
            CONV_IM2COL_CHUNK_COLS,
            "a tile is the floor"
        );
        assert!(
            huge.chunk_bytes() <= huge.whole_bytes(),
            "and a tile is still no more than the whole panel"
        );
    }

    #[test]
    fn a_conv_outside_the_implicit_class_channel_bounds_is_refused() {
        let shape = |c_in, c_out| ConvImplicitShape {
            c_in,
            c_out,
            kh: 1,
            kw: 7,
            h: 1,
            h_out: 1,
            sw: 1,
            ph: 0,
            groups: 1,
            n: 1,
            spatial: conv_implicit_min_spatial(),
        };
        for (c_in, c_out) in [
            (96, 96),
            (CONV_IMPLICIT_MAX_C_IN, CONV_IMPLICIT_MAX_C_OUT),
            (CONV_IMPLICIT_MAX_C_IN, 96),
            (96, CONV_IMPLICIT_MAX_C_OUT),
            (96, 104),
            (CONV_IMPLICIT_MAX_C_IN, CONV_IMPLICIT_MAX_C_OUT - 40),
        ] {
            assert!(
                shape(c_in, c_out).admits(),
                "{c_in}/{c_out} is inside the channel bounds the entry keeps"
            );
        }
        assert!(
            shape(96, 4).admits(),
            "four rows is the narrowest output the entry is admitted for"
        );
        for (c_in, c_out) in [
            (CONV_IMPLICIT_MAX_C_IN + 1, 96),
            (96, CONV_IMPLICIT_MAX_C_OUT + 1),
            (96, 3),
            (96, 1),
        ] {
            assert!(
                !shape(c_in, c_out).admits(),
                "{c_in}/{c_out} is outside the channel bounds the entry keeps"
            );
        }
    }

    #[test]
    fn the_row_group_is_the_entrys_row_tiles() {
        let src = crate::kernels::CONV1D_IMPLICIT_WGSL;
        assert!(src.contains("const ROW_TILES: u32 = 3u;"), "three sets");
        assert!(src.contains("const TILE_M: u32 = 32u;"), "32 rows a set");
        assert!(
            src.contains("const ROW_ROWS: u32 = ROW_TILES * TILE_M;"),
            "a row group is those sets"
        );
        let stores = src
            .lines()
            .filter(|l| l.trim_start().starts_with("copy_out("))
            .count();
        assert_eq!(
            stores, 3,
            "the epilogue stores one row tile per accumulator set"
        );
        assert_eq!(
            3 * 32,
            CONV_IMPLICIT_ROW_ROWS,
            "a row group is that coverage"
        );
    }

    #[test]
    fn the_spatial_floor_admits_exactly_its_own_extent() {
        let floor = im2col_min_spatial() as usize;
        let extent = floor.max(1);
        let c_in = (im2col_min_k().div_ceil(7) as usize).max(64);
        let c_out = im2col_min_cout() as usize;
        let (_, on_the_floor) = conv_graph(c_in, c_out, [1, extent], [1, 7], [0, 3]);
        assert_eq!(
            on_the_floor,
            Some(c_in as u64 * 7 * extent as u64),
            "out {extent} is the floor itself"
        );
        if floor >= 2 {
            let (_, one_short) = conv_graph(c_in, c_out, [1, floor - 1], [1, 7], [0, 3]);
            assert_eq!(one_short, None, "one output shorter is under the floor");
        }
    }

    /// The shipped value of the spatial floor: a raise of the default fails here instead
    /// of silently taking the synthesis front's newly admitted shapes back to the direct
    /// kernel. Whether a given extent is admitted is the boundary test's own question (it
    /// reads the effective floor); this row pins the value, and a run that exports the
    /// documented `RLX_WGPU_IM2COL_MIN_SPATIAL` bisect lever is measuring the lever rather
    /// than the default, so it skips instead of reddening a bisect.
    #[test]
    fn the_shipped_floor_is_one() {
        if let Some(floor) = mahbot_rlx_ir::env::var("RLX_WGPU_IM2COL_MIN_SPATIAL") {
            eprintln!("skip: RLX_WGPU_IM2COL_MIN_SPATIAL={floor} is a bisect, not the default");
            return;
        }
        assert_eq!(im2col_min_spatial(), 1, "the shipped default");
    }

    #[test]
    fn a_one_by_one_conv_reserves_no_col_panel() {
        let mut g = Graph::new("pointwise_col");
        let x = g.input("x", Shape::new(&[1, 768, 1, 800], DType::F32));
        let w = g.param("w", Shape::new(&[768, 768, 1, 1], DType::F32));
        let y = g.conv2d(x, w, [1, 1], [1, 1], [0, 0], [1, 1], 1);
        let node = g.node(y);
        assert_eq!(
            conv_im2col_panel(
                &node.op,
                &g.node(node.inputs[0]).shape,
                &g.node(node.inputs[1]).shape,
                &node.shape,
                || false,
            )
            .map(|panel| panel.whole_elems()),
            None,
            "1×1 taps are not the im2col route's shape"
        );
        assert_eq!(
            conv_im2col_scratch_bytes(&g, 1 << 20, u64::MAX, || false),
            0
        );
    }

    #[test]
    fn a_conv_the_implicit_route_takes_reserves_no_panel() {
        if panel_budget_is_a_lever() {
            return;
        }
        let (g, elems) = conv_graph(96, 96, [1, 140_000], [1, 7], [0, 3]);
        assert_eq!(
            elems.map(|elems| elems * 4),
            Some(376_320_000),
            "the fixture's panel is the whole extent"
        );
        assert_eq!(
            conv_im2col_scratch_bytes(&g, 0, u64::MAX, || false),
            16_429_056,
            "with the implicit route off one chunk of the panel is booked"
        );
        assert_eq!(
            conv_im2col_scratch_bytes(&g, 0, u64::MAX, || true),
            0,
            "and a route that gathers through the taps books none"
        );
    }

    #[test]
    fn the_stage_four_to_six_group_reserves_no_panel() {
        if panel_budget_is_a_lever() {
            return;
        }
        for key in [
            "RLX_WGPU_CONV_IMPLICIT_MIN_SPATIAL",
            "RLX_WGPU_IM2COL_MIN_SPATIAL",
        ] {
            if let Some(value) = mahbot_rlx_ir::env::var(key) {
                eprintln!("skip: {key}={value} is a bisect, not the default");
                return;
            }
        }
        const LENGTHS: [(usize, usize, u64); 3] = [
            (14_400, 57_600, 309_657_600),
            (23_040, 92_160, 495_452_160),
            (23_680, 94_720, 509_214_720),
        ];
        const CHUNKS: [usize; 3] = [16_343_040, 16_515_072, 16_515_072];
        fn group_graph(len_384: usize, len_192: usize) -> Graph {
            let mut g = Graph::new("sound_decoder_group_4_6");
            let mut outs = Vec::new();
            for (c, out_len) in [(384, len_384), (192, len_192)] {
                for dilation in [1usize, 3, 9] {
                    let pad = 6 * dilation;
                    let l = out_len - pad;
                    let i = outs.len();
                    let x = g.input(format!("x{i}"), Shape::new(&[1, c, 1, l], DType::F32));
                    let w = g.param(format!("w{i}"), Shape::new(&[c, c, 1, 7], DType::F32));
                    outs.push(g.conv2d(x, w, [1, 7], [1, 1], [0, pad], [1, dilation], 1));
                }
            }
            g.set_outputs(outs);
            g
        }
        for ((len_384, len_192, panel_off), chunk) in LENGTHS.into_iter().zip(CHUNKS) {
            let g = group_graph(len_384, len_192);
            let whole = g
                .nodes()
                .iter()
                .filter(|node| node.inputs.len() >= 2)
                .filter_map(|node| {
                    conv_im2col_panel(
                        &node.op,
                        &g.node(node.inputs[0]).shape,
                        &g.node(node.inputs[1]).shape,
                        &node.shape,
                        || false,
                    )
                })
                .map(|panel| panel.whole_bytes())
                .max()
                .expect("the group's convs clear the floors");
            assert_eq!(
                whole, panel_off,
                "without the class the 192-channel conv's panel is the largest"
            );
            assert_eq!(
                conv_im2col_scratch_bytes(&g, 0, u64::MAX, || false),
                chunk,
                "and what it books is one chunk of it"
            );
            assert_eq!(
                conv_im2col_scratch_bytes(&g, 0, u64::MAX, || true),
                0,
                "and the class takes every conv of the group"
            );
        }
    }

    #[test]
    fn the_direct_coop_f32_entry_is_admitted_by_its_own_terms() {
        assert!(
            coop_f32_direct_admitted(0, 0xFFFF, 64, 128, 64, false),
            "the bar"
        );
        // A weight in the second operand is the ordinary multiply's cascaded form,
        // which keeps `matmul_coop_f32`'s staging and scalar epilogue.
        assert!(!coop_f32_direct_admitted(0, 0xFFFF, 64, 128, 64, true));
        assert!(!coop_f32_direct_admitted(1, 0xFFFF, 64, 128, 64, false));
        assert!(!coop_f32_direct_admitted(0, 1, 64, 128, 64, false));
        assert!(!coop_f32_direct_admitted(0, 0xFFFF, 63, 128, 64, false));
        assert!(!coop_f32_direct_admitted(0, 0xFFFF, 64, 127, 64, false));
        assert!(!coop_f32_direct_admitted(0, 0xFFFF, 64, 128, 33, false));
    }

    /// A conv graph, and the whole col panel `conv_im2col_panel` gives its
    /// shape (`None` where the shape clears no floor) — the planner's own function,
    /// so these tests and the planner cannot drift apart.
    fn conv_graph(
        c_in: usize,
        c_out: usize,
        hw: [usize; 2],
        k: [usize; 2],
        p: [usize; 2],
    ) -> (Graph, Option<u64>) {
        conv_graph_batch(1, c_in, c_out, hw, k, p)
    }

    /// [`conv_graph`] at `n` images: the same node with the batch on the input's
    /// first axis, which is the axis the panel route now carries.
    fn conv_graph_batch(
        n: usize,
        c_in: usize,
        c_out: usize,
        hw: [usize; 2],
        k: [usize; 2],
        p: [usize; 2],
    ) -> (Graph, Option<u64>) {
        let mut g = Graph::new("conv_col_reservation");
        let x = g.input("x", Shape::new(&[n, c_in, hw[0], hw[1]], DType::F32));
        let w = g.param("w", Shape::new(&[c_out, c_in, k[0], k[1]], DType::F32));
        let y = g.conv2d(x, w, k, [1, 1], p, [1, 1], 1);
        let node = g.node(y);
        let elems = conv_im2col_panel(
            &node.op,
            &g.node(node.inputs[0]).shape,
            &g.node(node.inputs[1]).shape,
            &node.shape,
            || false,
        )
        .map(|panel| panel.whole_elems());
        (g, elems)
    }

    fn band_graph() -> (Graph, Option<u64>) {
        let side = (im2col_min_spatial() as f64).sqrt().ceil() as usize;
        let c_in = (im2col_min_k().div_ceil(9) as usize).max(64);
        conv_graph(
            c_in,
            im2col_min_cout() as usize,
            [side, side],
            [3, 3],
            [1, 1],
        )
    }
}

#[cfg(test)]
mod staged_operand_tests {
    use super::*;
    use mahbot_rlx_ir::{DType, GraphExt, Shape};

    #[test]
    fn a_staged_elementwise_operand_is_booked() {
        const N: usize = 1000;
        let aligned = |elems: usize| (elems * 4).div_ceil(256) * 256;
        let flat = Shape::new(&[N], DType::F32);
        let square = Shape::new(&[10, 100], DType::F32);
        let build = |operand: &str| {
            let mut g = Graph::new("staged_operand");
            let a = g.input("a", square.clone());
            let b = g.input("b", square.clone());
            let p = g.param(
                "p",
                if operand == "view" {
                    flat.clone()
                } else {
                    square.clone()
                },
            );
            let x = match operand {
                "activation" => b,
                "parameter" => p,
                "view" => g.reshape_(p, vec![10, 100]),
                other => panic!("no operand {other:?}"),
            };
            g.add_node(
                Op::Compare(mahbot_rlx_ir::op::CmpOp::Eq),
                vec![a, x],
                Shape::new(&[10, 100], DType::Bool),
            );
            g
        };
        assert_eq!(
            compute_scratch_bytes(&build("activation")),
            0,
            "two activations are inside the window the arena binds whole"
        );
        assert_eq!(
            compute_scratch_bytes(&build("parameter")),
            2 * aligned(N),
            "a parameter operand is staged past its neighbour"
        );
        assert_eq!(
            compute_scratch_bytes(&build("view")),
            2 * aligned(N),
            "a view of a parameter is staged exactly as the parameter is"
        );
        let mut g = Graph::new("staged_where");
        let c = g.input("c", Shape::new(&[N], DType::Bool));
        let a = g.input("a", flat.clone());
        let p = g.param("p", flat.clone());
        g.add_node(Op::Where, vec![c, a, p], Shape::new(&[N], DType::F32));
        assert_eq!(compute_scratch_bytes(&g), 3 * aligned(N));

        let mut g = Graph::new("staged_narrow");
        let a = g.input("a", flat.clone());
        let p = g.param("p", Shape::new(&[2 * N], DType::F32));
        let v = g.narrow_(p, 0, N, N);
        g.add_node(
            Op::Compare(mahbot_rlx_ir::op::CmpOp::Eq),
            vec![a, v],
            Shape::new(&[N], DType::Bool),
        );
        assert_eq!(
            compute_scratch_bytes(&g),
            2 * aligned(N),
            "a narrowed view of a parameter is booked like the parameter itself"
        );
    }
}
