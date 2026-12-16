// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Whether a many-row `Op::Attention` step takes the dense arrangement, from shapes alone.

use mahbot_rlx_ir::op::MaskKind;

use crate::kernels::{ATTENTION_PARTS_DIM_CHUNK, attention_decode_eligible};

use super::MAX_WORKGROUPS_PER_DIM;

pub(crate) fn decode_online() -> bool {
    mahbot_rlx_ir::env::flag("RLX_WGPU_ATTN_DECODE_ONLINE")
}

/// Key-range splits a decode attention step runs as: The floor's value and provenance are stated
/// once, on `attention_decode` in `kernels/attention.wgsl`.
pub fn attention_decode_key_splits(
    seq_q: u32,
    seq_k: u32,
    rows: u32,
    head_dim: u32,
    v_head_dim: u32,
) -> u32 {
    let splits = if attention_decode_eligible(seq_q, seq_k, head_dim, v_head_dim)
        && rows <= ATTENTION_DECODE_SPLIT_MAX_ROWS
        && seq_k >= ATTENTION_DECODE_SPLIT_MIN_KEYS
    {
        ATTENTION_DECODE_SPLITS
    } else {
        1
    };
    assert!(
        splits >= 1,
        "the attention key-range split depth is never zero (got {splits})"
    );
    splits
}

pub const ATTENTION_DECODE_SPLITS: u32 = 2;
pub const ATTENTION_DECODE_SPLIT_MAX_ROWS: u32 = 32;
pub const ATTENTION_DECODE_SPLIT_MIN_KEYS: u32 = 160;

pub fn attention_parts_bytes(rows: u32, splits: u32, v_head_dim: u32) -> u64 {
    let pad = v_head_dim.div_ceil(ATTENTION_PARTS_DIM_CHUNK) * ATTENTION_PARTS_DIM_CHUNK;
    (rows as u64) * (splits as u64) * ((2 + pad) as u64) * 4
}

/// The partials a decode step whose grid has `rows` workgroups must be sized for. A grid above the
/// row cap never splits and binds the layout's minimum.
pub fn attention_parts_bytes_for_grid(rows: u32, v_head_dim: u32) -> u64 {
    if rows <= ATTENTION_DECODE_SPLIT_MAX_ROWS {
        attention_parts_bytes(rows, ATTENTION_DECODE_SPLITS, v_head_dim)
    } else {
        16
    }
}

/// Query rows below which the dense arrangement is not served: one, and only one. A single query
/// row stays on the one-row arrangement — the decode kernel where
/// [`crate::kernels::attention_decode_eligible`] allows it, the serial fused kernel otherwise —
/// which is cheaper, so two is the floor.
pub const ATTENTION_DECOMPOSE_MIN_Q: u32 = 2;

/// Head width the route serves, mirroring the fused kernel's own `MAX_HEAD_DIM`
/// (`kernels/attention.wgsl`). Neither multiply on this route needs the cap — the tiled f32 kernels
/// take any k and n — but a shape the fused kernel refuses must not become covered by the route
/// that replaces it, so the two ceilings move together.
pub(crate) const ATTENTION_DECOMPOSE_MAX_HEAD_DIM: u32 = 512;

/// The route must not need more scratch than this; a score matrix past it belongs on the fused
/// kernel (or on a chunked step) rather than in a per-step allocation this backend does not have.
/// [`crate::backend::compute_scratch_bytes`] books an admitted plan's own
/// [`AttentionPlan::scratch_bytes`] as the tail, so every admitted plan is sized by itself and this
/// cap is what decides admission — the floor under the tail is gone.
/// The many-row dense arrangement's scratch ceiling: 2 GiB, enough for a chunked prompt pass over
/// a long context (a 256-row chunk at a 33k-key context is about 1.1 GiB of regions) while staying
/// inside the graphics device's single-buffer limit. Beyond it the fused kernel is the only route.
pub(crate) const ATTENTION_DECOMPOSE_MAX_SCRATCH_BYTES: u64 = 2 << 30;

/// Query rows the cooperative dense square form walks per pass. Its score matrix is materialised in
/// full for `chunk` rows over every key, and a chunk of 2 048 at 8 192 keys and four `(batch,
/// head)` tiles is 268 MiB — with Kᵀ and the two compactions that is 469 MiB of scratch, and the
/// output region costs nothing more because it reuses Kᵀ's bytes once the f16 cast has read them
/// (`AttentionPlan::coop_out_over_kt`).
pub const DENSE_COOP_CHUNK_ROWS: u32 = 2048;

pub const DENSE_COOP_MIN_Q: u32 = 2048;

/// Rows per workgroup the route's multiplies dispatch their `m = seq_q` rows in: 32 is the
/// narrowest row tile of the kernels the run can pick for them (the plain f32 kernel's, and
/// `WideVariant::Std`'s — the vectorised variants take 64 rows per workgroup, whole tiles plus a
/// 32-row remainder tile), so it is the conservative divisor for that extent's cap. The device
/// refuses such a dispatch rather than computing it wrongly, and closing the corner with a
/// key-length term would enlarge the admission, so it is recorded rather than admitted around.
const MATMUL_TILE_M: u32 = 32;

/// Scratch regions are bumped through 256-byte aligned (`buffer::Arena`'s own window granularity),
/// so each region's element count is rounded up to that alignment before it is summed.
const SCRATCH_ALIGN_FLOATS: u64 = 256 / 4;

pub(crate) struct AttentionGeometry {
    pub seq_q: u32,
    pub seq_k: u32,
    pub head_dim: u32,
    pub v_head_dim: u32,
    pub tiles: u64,
    pub scratch_floats: u64,
}

/// Whether the many-row form — the dense multiply of the scores, the operation's own masked
/// normalisation, and a dense multiply by V — serves this step. Every conjunct is the graph's own —
/// the two dispatch extents the multiplies walk included — so the arm's route gate needs nothing
/// from the adapter (see the module doc), and the floor is [`ATTENTION_DECOMPOSE_MIN_Q`].
pub(crate) fn decompose_attention(g: &AttentionGeometry) -> bool {
    if mahbot_rlx_ir::env::flag("RLX_WGPU_NO_ATTN_DECOMPOSE") {
        return false;
    }
    let min_q = if mahbot_rlx_ir::env::flag("RLX_WGPU_ATTN_DENSE_ONE_ROW") {
        1
    } else {
        ATTENTION_DECOMPOSE_MIN_Q
    };
    g.seq_q >= min_q
        && g.seq_k >= 1
        && g.tiles >= 1
        && g.seq_q.div_ceil(MATMUL_TILE_M) <= MAX_WORKGROUPS_PER_DIM
        && g.tiles <= MAX_WORKGROUPS_PER_DIM as u64
        && g.head_dim <= ATTENTION_DECOMPOSE_MAX_HEAD_DIM
        && g.v_head_dim <= ATTENTION_DECOMPOSE_MAX_HEAD_DIM
        && g.scratch_floats.saturating_mul(4) <= ATTENTION_DECOMPOSE_MAX_SCRATCH_BYTES
}

/// The largest key extent at which the many-row dense arrangement admits a query of `seq_q` rows
/// for LFM3's row-major `[1, S, H*D]` query/output and `[1, S, KV*D]` key/value shapes (where the
/// per-head tiles are not dense for `seq_q >= 2`), or zero when the arrangement is never admitted.
/// The route is admitted for `seq_k <= this`; beyond it the scratch cap sends the step to the
/// fused walk. The admission depends on the query/key geometry alone, never on the GPU.
pub fn dense_attention_key_limit(
    seq_q: u32,
    head_dim: u32,
    v_head_dim: u32,
    batch: u32,
    heads: u32,
) -> u32 {
    let geometry = |seq_k: u32| AttentionGeometry {
        seq_q,
        seq_k,
        head_dim,
        v_head_dim,
        tiles: batch as u64 * heads as u64,
        scratch_floats: scratch_regions(ScratchShape {
            batch,
            heads,
            seq_q,
            seq_k,
            head_dim,
            v_head_dim,
            rows: seq_q,
            q_dense: false,
            v_dense: false,
            out_dense: false,
        })
        .total(),
    };
    if !decompose_attention(&geometry(1)) {
        return 0;
    }
    let (mut lo, mut hi) = (1u32, u32::MAX);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if decompose_attention(&geometry(mid)) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Whether the cooperative dense square form serves this step, and the row chunk it walks its score
/// matrix in. These are [`crate::backend::coop_f16_f32acc_admits`]'s three terms, per multiply. *
/// both widths inside [`ATTENTION_DECOMPOSE_MAX_HEAD_DIM`], the fused kernel's own ceiling, so the
/// route covers nothing the fused path refuses. * `heads % nkv == 0`.
pub(crate) fn dense_coop_admits(
    mask_kind_id: u32,
    seq_q: u32,
    seq_k: u32,
    head_dim: u32,
    v_head_dim: u32,
    batch: u32,
    heads: u32,
    nkv: u32,
) -> Option<u32> {
    let tiles = batch as u64 * heads as u64;
    if mask_kind_id != 0
        || seq_q != seq_k
        || batch != 1
        || seq_q < DENSE_COOP_MIN_Q
        || !seq_q.is_multiple_of(64)
        || !seq_k.is_multiple_of(64)
        || !head_dim.is_multiple_of(32)
        || !v_head_dim.is_multiple_of(64)
        || head_dim > ATTENTION_DECOMPOSE_MAX_HEAD_DIM
        || v_head_dim > ATTENTION_DECOMPOSE_MAX_HEAD_DIM
        || nkv == 0
        || !heads.is_multiple_of(nkv)
        || tiles == 0
        || tiles > MAX_WORKGROUPS_PER_DIM as u64
        || seq_k.div_ceil(64) > MAX_WORKGROUPS_PER_DIM
        || seq_q.div_ceil(64) > MAX_WORKGROUPS_PER_DIM
    {
        return None;
    }
    Some(seq_q.min(DENSE_COOP_CHUNK_ROWS))
}

pub(crate) const BAND_MASK_KIND: u32 = 5;

/// Whether the tiled band kernel (`kernels/attention_band.wgsl`, dispatched on [`BAND_MASK_KIND`]
/// for the two-sided and dense forms and on the step's own kind 3 for the causal window) can serve
/// a `MaskKind::Window` step, a `MaskKind::SlidingWindow` step whose window binds, or a dense step
/// whose extents are square — and the refusal naming the shapes where it cannot. The conjuncts, and
/// why each is a refusal rather than a fallback: - `seq_q == seq_k`: the pass walks one key sequence
/// with no carried KV, so a query extent that differs from the key extent has no band to walk. That
/// is also what keeps a decode step with a cache away from it: one query row against `seq_k` cached
/// keys is `seq_q != seq_k`, so the causal-window step is admitted only at a prompt's own square
/// geometry.
pub(crate) fn band_attention(
    seq_q: u32,
    seq_k: u32,
    head_dim: u32,
    v_head_dim: u32,
    heads: u32,
    nkv: u32,
    tiles: u64,
) -> Result<(), AttentionRefusal> {
    use crate::kernels::{
        ATTENTION_BAND_DIMS_PER_THREAD, ATTENTION_BAND_MAX_HEAD_DIM, ATTENTION_BAND_MIN_HEAD_DIM,
        attention_band_form, attention_band_rows,
    };
    let reason = if seq_q != seq_k {
        "the band pass walks one key sequence, so seq_q must equal seq_k"
    } else if seq_k == 0 {
        "there is no key to attend to"
    } else if head_dim != v_head_dim {
        "the tiled pass holds one chunk width, so v_head_dim must equal head_dim"
    } else if head_dim < ATTENTION_BAND_MIN_HEAD_DIM {
        "head_dim is below the kernel's 64-wide floor: its reduce sums a row's chunk \
         partials two or four at a time, and a one-chunk row would read the next row's"
    } else if !head_dim.is_multiple_of(ATTENTION_BAND_DIMS_PER_THREAD) {
        "head_dim must be a multiple of the kernel's 32-wide thread chunk"
    } else if attention_band_form(head_dim).is_none() {
        // The chunk count is `head_dim / ATTENTION_BAND_DIMS_PER_THREAD` and must divide the workgroup
        // into whole rows at both widths the kernel builds (`ATTENTION_BAND_MIN_THREADS` = 256 and
        // `ATTENTION_BAND_MAX_THREADS` = 512). The sentence names the divisor and the admitted set rather
        // than enumerating every refused width, which would have to move in step with the form on every
        // change.
        "head_dim / 32 chunks must split the kernel's workgroup into whole rows at both \
         of its widths (256 threads at the floor, 512 where the adapter admits the wide \
         form): only 64, 128, 256 and 512 do"
    } else if head_dim > ATTENTION_BAND_MAX_HEAD_DIM {
        "head_dim is above the widest head the tiled pass holds"
    } else if nkv == 0 || heads == 0 || !heads.is_multiple_of(nkv) {
        "the head count must be a whole multiple of the KV-head count"
    } else if seq_q.div_ceil(attention_band_rows(head_dim)) > MAX_WORKGROUPS_PER_DIM
        || tiles > MAX_WORKGROUPS_PER_DIM as u64
    {
        "the dispatch grid is above WebGPU's per-dimension workgroup cap"
    } else {
        return Ok(());
    };
    Err(AttentionRefusal::BandGeometry {
        seq_q,
        seq_k,
        head_dim,
        v_head_dim,
        reason,
    })
}

/// Whether an operand's own per-`(batch, head)` tile is already a dense `[seq, width]` block, and
/// so can be read or written where it lies instead of through a compaction transpose. `head_stride
/// == seq · width` is what makes the tiles contiguous *and* in `(batch, head)` order, which is the
/// order the multiplies' batch axis walks them in.
pub(crate) fn operand_tile_is_dense(
    seq_stride: u32,
    head_stride: u32,
    seq: u32,
    width: u32,
) -> bool {
    seq_stride == width && head_stride == seq * width
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttentionScratchRegions {
    pub kt: u64,
    pub scores: u64,
    pub q: u64,
    pub v: u64,
    /// out′ `[B, H, S_q, D_v]`, only when the output slot is not dense per `(batch, head)` — otherwise
    /// the second multiply writes the slot directly.
    pub out: u64,
}

impl AttentionScratchRegions {
    pub(crate) fn total(self) -> u64 {
        self.kt + self.scores + self.q + self.v + self.out
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ScratchShape {
    pub batch: u32,
    pub heads: u32,
    pub seq_q: u32,
    pub seq_k: u32,
    pub head_dim: u32,
    pub v_head_dim: u32,
    pub rows: u32,
    pub q_dense: bool,
    pub v_dense: bool,
    pub out_dense: bool,
}

pub(crate) fn scratch_regions(shape: ScratchShape) -> AttentionScratchRegions {
    let ScratchShape {
        batch,
        heads,
        seq_q,
        seq_k,
        head_dim,
        v_head_dim,
        rows,
        q_dense,
        v_dense,
        out_dense,
    } = shape;
    let align = |floats: u64| floats.div_ceil(SCRATCH_ALIGN_FLOATS) * SCRATCH_ALIGN_FLOATS;
    let tiles = (batch as u64) * (heads as u64);
    AttentionScratchRegions {
        kt: align(tiles * head_dim as u64 * seq_k as u64),
        scores: align(tiles * rows as u64 * seq_k as u64),
        q: if q_dense {
            0
        } else {
            align(tiles * seq_q as u64 * head_dim as u64)
        },
        v: if v_dense {
            0
        } else {
            v_compaction_floats(batch, heads, seq_k, v_head_dim)
        },
        out: if out_dense {
            0
        } else {
            align(tiles * rows as u64 * v_head_dim as u64)
        },
    }
}

/// The region a compacted V′ takes: one dense `[S_k, D_v]` tile per query head, rounded up to the
/// bump's alignment.
fn v_compaction_floats(batch: u32, heads: u32, seq_k: u32, v_head_dim: u32) -> u64 {
    let floats = (batch as u64) * (heads as u64) * (seq_k as u64) * (v_head_dim as u64);
    floats.div_ceil(SCRATCH_ALIGN_FLOATS) * SCRATCH_ALIGN_FLOATS
}

/// The slack the tail reserve carries on top of the regions: the bump cursor is only 16-byte
/// aligned when the route starts (`Arena::scratch_off`), so the first region can begin up to one
/// alignment past it.
pub(crate) const SCRATCH_ALIGN_SLACK_BYTES: u64 = 256;

/// Everything the many-row route needs to know about one `Op::Attention` node: the
/// batch/head/sequence geometry, the KV-head count, the strides Q/K/V and the output are read and
/// written through, the mask's kind/numbering and strides, which per-`(batch, head)` tiles are
/// already dense, the scratch regions those tiles force, and whether the route serves the step at
/// all.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AttentionPlan {
    pub batch: u32,
    pub heads: u32,
    pub seq_q: u32,
    pub seq_k: u32,
    pub head_dim: u32,
    pub v_head_dim: u32,
    /// KV heads (GQA/MQA). `heads` where a packed QKV parent carries K and V, whose strides are uniform
    /// across the three operands; the pack's own head count where K and V are packed planes.
    pub nkv: u32,
    /// `Some` where K and V are packed planes: their strides above are then bytes, not elements.
    pub pack: Option<mahbot_rlx_ir::op::KvPack>,
    pub packed_parent: Option<(mahbot_rlx_ir::NodeId, u32)>,
    pub q_b: u32,
    pub q_h: u32,
    pub q_s: u32,
    pub k_b: u32,
    pub k_h: u32,
    pub k_s: u32,
    pub v_b: u32,
    pub v_h: u32,
    pub v_s: u32,
    pub o_b: u32,
    pub o_h: u32,
    pub o_s: u32,
    pub mask_kind_id: u32,
    /// The band's width, 0 for every other kind. `w >= seq` is the kernel's "no band" path, and
    /// `u32::MAX` would overflow the mask test's address arithmetic.
    pub window: u32,
    pub m_b: u32,
    pub m_h: u32,
    pub m_q: u32,
    pub m_k: u32,
    pub q_dense: bool,
    pub v_dense: bool,
    pub out_dense: bool,
    pub regions: AttentionScratchRegions,
    pub v_spare: u64,
    /// Whether the route serves the step: the shape half of the decision ([`decompose_attention`]) over
    /// this plan's own geometry and regions, with `nkv` dividing `heads` for the grouped-KV layouts.
    /// Never true for a band step: kind 5 has no other arrangement, and kind 3 is the band kernel's
    /// only where the window binds a square prompt — inside the window it decomposes as before. A
    /// dense step is routed to that kernel only where this arrangement no longer fits.
    pub decompose: bool,
    pub band: bool,
    pub dense_coop: bool,
    pub coop_chunk: u32,
    /// Whether the output region shares Kᵀ's bytes. The cooperative form's Kᵀ is read once, by its own
    /// f16 cast, before the first chunk's multiplies; the output region is written from the first
    /// chunk's value multiply onwards, so the two never overlap in time and the output grid — no larger
    /// than Kᵀ's — reuses them instead of asking for a sixth region.
    pub coop_out_over_kt: bool,
    /// Whether this is a step the band kernel would have served had its admission accepted the shape —
    /// a dense square one the cooperative form was not booked for, or a causal-window one whose window
    /// binds. `band` is false for it, so the step keeps the arrangement below; the lowering counts the
    /// flag for the schedule report, which is what keeps that fallback from being silent.
    pub band_declined: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttentionScratchOffsets {
    pub kt: u64,
    pub scores: u64,
    pub q: u64,
    pub v: u64,
    pub out: u64,
    /// One past the last region: what a bump starting at the aligned cursor reaches, and never past
    /// [`AttentionPlan::scratch_bytes`].
    pub end: u64,
}

impl AttentionPlan {
    /// The tail-scratch bytes the route needs: the aligned regions — plus V′'s booked spare, since the
    /// lowering may have to compact a V it would otherwise read where it lies — and the one alignment
    /// the bump cursor itself can start short of ([`SCRATCH_ALIGN_SLACK_BYTES`]). One place, so the
    /// reserve and the bump cannot drift, and never less than the bump the arm performs.
    pub(crate) fn scratch_bytes(&self) -> usize {
        let total = self.regions.total()
            - if self.coop_out_over_kt {
                self.regions.out
            } else {
                0
            };
        ((total + self.v_spare) * 4 + SCRATCH_ALIGN_SLACK_BYTES) as usize
    }

    /// The region offsets for an arm that has (`v_compacted`) or has not had to compact V — the arm's
    /// own answer, since what decides it is its output slot's overlap with V (see the arm's note), and
    /// the plan books that compaction as [`v_spare`](Self::v_spare). `end` is at most
    /// [`scratch_bytes`](Self::scratch_bytes): the spare is booked for exactly this compaction and the
    /// slack covers the cursor's alignment.
    pub(crate) fn scratch_offsets(&self, v_compacted: bool) -> AttentionScratchOffsets {
        let r = self.regions;
        let kt = 0;
        let scores = kt + r.kt * 4;
        let q = scores + r.scores * 4;
        let v = q + r.q * 4;
        let v_end = v + if v_compacted {
            r.v * 4 + self.v_spare * 4
        } else {
            0
        };
        let out = if self.coop_out_over_kt { kt } else { v_end };
        AttentionScratchOffsets {
            kt,
            scores,
            q,
            v,
            out,
            end: v_end.max(out + r.out * 4),
        }
    }

    /// The arrangement this plan settles the step on, in the lowering's own precedence: the cooperative
    /// dense square form first, the band kernel where that is admitted underneath it, the f32 many-row
    /// arrangement, and the fused walk where none of the three applies. This is the *shape* half — a
    /// cooperative step whose adapter declines the kernel keeps the arrangement recorded under it,
    /// which is [`band`](Self::band) where that is true and the fused walk otherwise (`decompose` is
    /// false for a cooperative plan).
    pub(crate) fn arrangement(&self) -> AttentionArrangement {
        if self.dense_coop {
            AttentionArrangement::DenseCoop
        } else if self.band {
            AttentionArrangement::Band
        } else if self.decompose {
            AttentionArrangement::ManyRow
        } else {
            AttentionArrangement::Fused
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AttentionArrangement {
    DenseCoop,
    Band,
    ManyRow,
    Fused,
}

/// Why a node has no plan, carrying the message the lowering's own panic for that shape prints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AttentionRefusal {
    /// Not an `Op::Attention` node.
    NotAttention,
    /// Fewer than three inputs.
    Arity { inputs: usize },
    /// A zero head count or head width.
    ZeroWidth { num_heads: usize, head_dim: usize },
    /// Q, K, V or the output shape is not fully static.
    NonStatic,
    /// Q, K or V is neither rank-3 nor rank-4.
    Rank { rank: usize },
    /// Rank-3 `[B·H, S, D]` whose leading dim is not a multiple of the head count.
    Rank3Leading {
        leading: usize,
        heads: usize,
        head_dim: usize,
        last: usize,
    },
    /// A mask kind that reads `node.inputs[3]` on a node that has fewer inputs.
    MissingMask { kind: u32, inputs: usize },
    /// A head width above [`ATTENTION_DECOMPOSE_MAX_HEAD_DIM`].
    HeadWidth { head_dim: u32, v_head_dim: u32 },
    /// A rank-4 operand where both readings fit; see [`rank4_layout`].
    AmbiguousRank4 { heads: u32, head_dim: u32 },
    /// A `MaskKind::Window` step the band kernel cannot hold; see [`band_attention`].
    BandGeometry {
        seq_q: u32,
        seq_k: u32,
        head_dim: u32,
        v_head_dim: u32,
        reason: &'static str,
    },
    /// A packed plane whose geometry cannot be laid out by the pack's contract.
    PackGeometry { reason: String },
}

impl std::fmt::Display for AttentionRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAttention => write!(
                f,
                "mahbot-rlx-wgpu Attention: node is not an Attention node"
            ),
            Self::Arity { inputs } => write!(
                f,
                "mahbot-rlx-wgpu Attention: needs Q, K and V (node has {inputs} inputs)"
            ),
            Self::ZeroWidth {
                num_heads,
                head_dim,
            } => write!(
                f,
                "mahbot-rlx-wgpu Attention: zero num_heads or head_dim ({num_heads} heads of {head_dim})"
            ),
            Self::NonStatic => write!(
                f,
                "mahbot-rlx-wgpu Attention: Q, K, V and the output shape must be static"
            ),
            Self::Rank { rank } => write!(
                f,
                "mahbot-rlx-wgpu Attention: only rank-3 / rank-4 Q,K,V inputs supported (got rank {rank})"
            ),
            Self::Rank3Leading {
                leading,
                heads,
                head_dim,
                last,
            } => write!(
                f,
                "mahbot-rlx-wgpu Attention: rank-3 leading dim {leading} not divisible by num_heads \
                 {heads} (and last dim {last} ≠ H·D = {})",
                heads * head_dim
            ),
            Self::MissingMask { kind, inputs } => write!(
                f,
                "mahbot-rlx-wgpu Attention: mask kind {kind} needs a mask input (node has {inputs} inputs)"
            ),
            Self::HeadWidth {
                head_dim,
                v_head_dim,
            } => write!(
                f,
                "mahbot-rlx-wgpu Attention: head_dim {head_dim} / v_head_dim {v_head_dim} is above the \
                 {ATTENTION_DECOMPOSE_MAX_HEAD_DIM} this route serves"
            ),
            Self::AmbiguousRank4 { heads, head_dim } => write!(
                f,
                "mahbot-rlx-wgpu Attention: rank-4 layout is ambiguous — axis 1 and axis 2 are both \
                 {heads}, so `[B, H, S, D]` and `[B, S, H, D]` fit the operand equally and the \
                 key length read off it differs — and nothing on its way into the step declares \
                 which one it is. Read one of them: unroll a packed `[.., {heads}·{head_dim}]` \
                 feature axis into `[B, S, H, D]`, or swap axes 1 and 2 into `[B, H, S, D]`"
            ),
            Self::BandGeometry {
                seq_q,
                seq_k,
                head_dim,
                v_head_dim,
                reason,
            } => write!(
                f,
                "mahbot-rlx-wgpu Attention: MaskKind::Window (two-sided band) needs the tiled band \
                 kernel, and this step is one it cannot hold: {reason} — seq_q {seq_q}, seq_k \
                 {seq_k}, head_dim {head_dim}, v_head_dim {v_head_dim}. There is no dense \
                 fallback: the fused and decomposed arrangements read kind 5 as \"no mask\" \
                 and would answer a dense pass"
            ),
            Self::PackGeometry { reason } => {
                write!(f, "mahbot-rlx-wgpu Attention: packed plane: {reason}")
            }
        }
    }
}

/// A dim the walk or the derivation has to read, or `None` where the graph has not pinned it.
/// Producer dims are read too, so a dynamic one is answered with [`AttentionRefusal::NonStatic`]
/// rather than panicking out of `unwrap_static`.
fn static_dim(d: mahbot_rlx_ir::shape::Dim) -> Option<u32> {
    d.is_static().then(|| d.unwrap_static() as u32)
}

/// The layout of a rank-4 attention operand: what its own extents settle, and — where they leave
/// both readings possible — what the graph declares, resolved by the shared
/// [`mahbot_rlx_ir::rank4_layout`] every backend reads.
fn rank4_layout(
    graph: &mahbot_rlx_ir::Graph,
    q_id: mahbot_rlx_ir::NodeId,
    heads: u32,
    head_dim: u32,
) -> Result<mahbot_rlx_ir::Rank4Layout, AttentionRefusal> {
    match mahbot_rlx_ir::rank4_layout(graph, q_id, heads as usize, head_dim as usize) {
        Ok(layout) => Ok(layout),
        Err(mahbot_rlx_ir::Rank4Undecided::NonStatic) => Err(AttentionRefusal::NonStatic),
        Err(mahbot_rlx_ir::Rank4Undecided::Undeclared) => {
            Err(AttentionRefusal::AmbiguousRank4 { heads, head_dim })
        }
    }
}

/// `(batch, seq_q, seq_k)` and whether the layout is heads-first, for the rank-4 Q and K of one
/// attention step. A dim it reads that the graph has not pinned is the enum's own
/// [`AttentionRefusal::NonStatic`].
pub(crate) fn rank4_geometry(
    graph: &mahbot_rlx_ir::Graph,
    q_id: mahbot_rlx_ir::NodeId,
    k_id: mahbot_rlx_ir::NodeId,
    heads: u32,
    head_dim: u32,
) -> Result<(u32, u32, u32, bool), AttentionRefusal> {
    let dim = |id: mahbot_rlx_ir::NodeId, i: usize| -> Result<u32, AttentionRefusal> {
        static_dim(graph.node(id).shape.dim(i)).ok_or(AttentionRefusal::NonStatic)
    };
    Ok(match rank4_layout(graph, q_id, heads, head_dim)? {
        mahbot_rlx_ir::Rank4Layout::HeadsFirst => {
            (dim(q_id, 0)?, dim(q_id, 2)?, dim(k_id, 2)?, true)
        }
        mahbot_rlx_ir::Rank4Layout::RowsFirst => {
            (dim(q_id, 0)?, dim(q_id, 1)?, dim(k_id, 1)?, false)
        }
    })
}

pub(crate) fn rank3_geometry(
    graph: &mahbot_rlx_ir::Graph,
    q_id: mahbot_rlx_ir::NodeId,
    k_id: mahbot_rlx_ir::NodeId,
    heads: u32,
    head_dim: u32,
) -> Result<(u32, u32, u32), AttentionRefusal> {
    let dim = |id: mahbot_rlx_ir::NodeId, i: usize| -> Result<u32, AttentionRefusal> {
        static_dim(graph.node(id).shape.dim(i)).ok_or(AttentionRefusal::NonStatic)
    };
    let (leading, seq_q, seq_k) = (dim(q_id, 0)?, dim(q_id, 1)?, dim(k_id, 1)?);
    let last = dim(q_id, 2)?;
    if last == heads * head_dim {
        return Ok((leading, seq_q, seq_k));
    }
    if !leading.is_multiple_of(heads) {
        return Err(AttentionRefusal::Rank3Leading {
            leading: leading as usize,
            heads: heads as usize,
            head_dim: head_dim as usize,
            last: last as usize,
        });
    }
    Ok((leading / heads, seq_q, seq_k))
}

/// The route's geometry for one node of a graph, or why the node has none. Every node of any graph
/// gets an answer, because the scratch reserve in [`crate::backend`] walks all of them: a node that
/// is not an `Op::Attention` gets [`AttentionRefusal::NotAttention`], and one whose shapes the arm
/// cannot derive geometry for gets the refusal that names the dim.
pub(crate) fn plan_attention(
    graph: &mahbot_rlx_ir::Graph,
    node: &mahbot_rlx_ir::Node,
) -> Result<AttentionPlan, AttentionRefusal> {
    let mahbot_rlx_ir::Op::Attention {
        num_heads,
        head_dim,
        v_head_dim,
        mask_kind,
        kv_pack,
        ..
    } = &node.op
    else {
        return Err(AttentionRefusal::NotAttention);
    };
    if node.inputs.len() < 3 {
        return Err(AttentionRefusal::Arity {
            inputs: node.inputs.len(),
        });
    }
    if *head_dim == 0 || *num_heads == 0 {
        return Err(AttentionRefusal::ZeroWidth {
            num_heads: *num_heads,
            head_dim: *head_dim,
        });
    }
    let (q_id, k_id, v_id) = (node.inputs[0], node.inputs[1], node.inputs[2]);
    let q_ir = &graph.node(q_id).shape;
    let k_ir = &graph.node(k_id).shape;
    let v_ir = &graph.node(v_id).shape;
    let out_ir = &node.shape;
    if let Some(rank) = [q_ir.rank(), k_ir.rank(), v_ir.rank()]
        .into_iter()
        .find(|rank| !matches!(rank, 3 | 4))
    {
        return Err(AttentionRefusal::Rank { rank });
    }
    // A dim the derivation reads that the graph has not pinned means no route. The arm calls
    // `unwrap_static` on these and panics; this must not, and a route with an unknown sequence or
    // width could not be sized anyway.
    if !(q_ir.is_static() && k_ir.is_static() && v_ir.is_static() && out_ir.is_static()) {
        return Err(AttentionRefusal::NonStatic);
    }
    let h = *num_heads as u32;
    let hd = *head_dim as u32;
    let hd_v = match *v_head_dim {
        Some(v) if v > 0 => v as u32,
        _ => hd,
    };
    // The one width above which neither the fused kernel (whose per-thread Q/O arrays are
    // `MAX_HEAD_DIM` wide) nor the dense route serves the step: the kernel would return without
    // writing the output slot, so the step is refused here instead — naming the shape — rather than
    // lowered to a blank.
    if hd > ATTENTION_DECOMPOSE_MAX_HEAD_DIM || hd_v > ATTENTION_DECOMPOSE_MAX_HEAD_DIM {
        return Err(AttentionRefusal::HeadWidth {
            head_dim: hd,
            v_head_dim: hd_v,
        });
    }
    let dim = |d: mahbot_rlx_ir::shape::Dim| d.unwrap_static() as u32;
    let (batch, seq_q, seq_k, bhsd) = match q_ir.rank() {
        4 => rank4_geometry(graph, q_id, k_id, h, hd)?,
        _ => {
            let (batch, seq_q, seq_k) = rank3_geometry(graph, q_id, k_id, h, hd)?;
            (batch, seq_q, seq_k, false)
        }
    };
    let (mask_kind_id, window) = match mask_kind {
        MaskKind::None => (0u32, 0u32),
        MaskKind::Causal => (1, 0),
        MaskKind::Custom => (2, 0),
        MaskKind::Bias => (4, 0),
        MaskKind::SlidingWindow(w) => (3, *w as u32),
        MaskKind::Window(w) => (5, *w as u32),
    };
    let mask_read = mask_kind_id == 2 || mask_kind_id == 4;
    if mask_read && node.inputs.len() < 4 {
        return Err(AttentionRefusal::MissingMask {
            kind: mask_kind_id,
            inputs: node.inputs.len(),
        });
    }
    if mask_read && !graph.node(node.inputs[3]).shape.is_static() {
        return Err(AttentionRefusal::NonStatic);
    }
    // Mask address strides, from the mask's own shape for the kinds that read one and the canonical
    // [B, H, S_q, S_k] form otherwise (the kernel's mask_partial computation is harmless when the mask
    // is not read).
    let (m_b, m_h, m_q, m_k) = if mask_read {
        mahbot_rlx_ir::mask_strides_for_shape(
            graph.node(node.inputs[3]).shape.dims(),
            h,
            seq_q,
            seq_k,
        )
    } else {
        mahbot_rlx_ir::mask_strides_bhsd(h, seq_q, seq_k)
    };
    let packed_parent = if mahbot_rlx_ir::env::flag("RLX_WGPU_NO_PACKED_BSHD_ATTN") {
        None
    } else {
        mahbot_rlx_ir::detect_packed_bshd_qkv_attention(graph, q_id, k_id, v_id)
            .map(|(parent, head_width, _)| (parent, head_width as u32))
    };
    // GQA/MQA: the KV-head count is layout-independent — K's element count over B·S_k·D. Packed QKV
    // shares Q's head count (uniform strides), so it is MHA; a packed plane states its own, since a
    // row of codes no longer divides into heads by the step's head width.
    let nkv: u32 = match (kv_pack, packed_parent) {
        (Some(pack), _) => pack.kv_heads as u32,
        (None, Some(_)) => h,
        (None, None) => {
            let k_elems = k_ir
                .dims()
                .iter()
                .fold(1u32, |elems, d| elems.saturating_mul(dim(*d)));
            let tiles = batch
                .max(1)
                .saturating_mul(seq_k.max(1))
                .saturating_mul(hd.max(1));
            (k_elems / tiles).max(1)
        }
    };
    let (q_b, q_h, q_s, k_b, k_h, k_s, v_b, v_h, v_s) = match (kv_pack, packed_parent) {
        // A packed plane's strides are bytes: a head is its codes and scales, a row its heads. They
        // are derived here and nowhere else — the lowering reads them off this plan and takes only the
        // read width from the pack — so the geometry they rest on is checked here too, as refusals
        // rather than divides that would panic on a malformed pack.
        (Some(pack), _) => {
            let refuse = |reason: String| Err(AttentionRefusal::PackGeometry { reason });
            if let Some(message) = pack.geometry_error() {
                return refuse(message);
            }
            if bhsd {
                return refuse("a packed step is row-major".to_string());
            }
            if !(h as usize).is_multiple_of(pack.kv_heads) {
                return refuse("the query heads do not group the pack's KV heads".to_string());
            }
            if pack.head_dim as u32 != hd || hd_v != hd {
                return refuse("the pack's head width is not the step's on both sides".to_string());
            }
            let (head_bytes, row_bytes) = (pack.head_bytes() as u32, pack.row_bytes() as u32);
            // `is_static()` above settled every dim, so the planes' element counts exist.
            let rows_per_batch = |shape: &mahbot_rlx_ir::Shape| -> u32 {
                let elems = shape
                    .num_elements()
                    .expect("the static check settled the plane's rows");
                (elems / pack.row_bytes() / batch.max(1) as usize) as u32
            };
            for shape in [k_ir, v_ir] {
                if shape
                    .dims()
                    .last()
                    .is_none_or(|d| !d.is_static() || d.unwrap_static() != pack.row_bytes())
                {
                    return refuse(
                        "a packed plane's last dim is not the pack's row bytes".to_string(),
                    );
                }
            }
            let (qb, qh, qs) = mahbot_rlx_ir::strides_for_shape(q_ir.dims(), h, hd, seq_q, bhsd);
            (
                qb,
                qh,
                qs,
                rows_per_batch(k_ir) * row_bytes,
                head_bytes,
                row_bytes,
                rows_per_batch(v_ir) * row_bytes,
                head_bytes,
                row_bytes,
            )
        }
        (None, Some((_, head_width))) => {
            let (b, head, pack_seq) =
                mahbot_rlx_ir::packed_bshd_qkv_strides(head_width as usize, hd, seq_q);
            (b, head, pack_seq, b, head, pack_seq, b, head, pack_seq)
        }
        (None, None) => {
            let (qb, qh, qs) = mahbot_rlx_ir::strides_for_shape(q_ir.dims(), h, hd, seq_q, bhsd);
            let (kb, kh, ks) = mahbot_rlx_ir::strides_for_shape(k_ir.dims(), nkv, hd, seq_k, bhsd);
            let (vb, vh, vs) =
                mahbot_rlx_ir::strides_for_shape(v_ir.dims(), nkv, hd_v, seq_k, bhsd);
            (qb, qh, qs, kb, kh, ks, vb, vh, vs)
        }
    };
    let (o_b, o_h, o_s) = mahbot_rlx_ir::strides_for_shape(out_ir.dims(), h, hd_v, seq_q, bhsd);
    let q_dense = operand_tile_is_dense(q_s, q_h, seq_q, hd);
    let v_dense = nkv == h && operand_tile_is_dense(v_s, v_h, seq_k, hd_v);
    let out_dense = operand_tile_is_dense(o_s, o_h, seq_q, hd_v);
    let regions = scratch_regions(ScratchShape {
        batch,
        heads: h,
        seq_q,
        seq_k,
        head_dim: hd,
        v_head_dim: hd_v,
        rows: seq_q,
        q_dense,
        v_dense,
        out_dense,
    });
    // V′'s region for the case where the default layout reads V where it lies but the lowering still
    // has to compact it: an output slot the planner placed on V's own bytes cannot be written by the
    // multiply that reads V (see the arm's output-overlap note). Booked either way, so that case never
    // needs more scratch than the reserve holds.
    let v_spare = if v_dense {
        v_compaction_floats(batch, h, seq_k, hd_v)
    } else {
        0
    };
    // Kind 5 is served by the tiled band kernel and by nothing else, so its geometry is settled here:
    // a step the kernel cannot hold is refused with the shapes in the message rather than lowered to
    // the fused or dense arrangement, both of which read kind 5 as "no mask" and answer a dense pass.
    // Below the cap the f32 many-row arrangement is both affordable and the tighter answer — its bar
    // is 1e-5 against this kernel's 5e-3-of-scale f16 tile — so the step keeps the route it had, as it
    // does where the band admission refuses and the cooperative form is not booked for it.
    let full_regions = regions;
    let dense_scratch_fits = full_regions
        .total()
        .saturating_add(v_spare)
        .saturating_mul(4)
        <= ATTENTION_DECOMPOSE_MAX_SCRATCH_BYTES;
    let coop_chunk = if kv_pack.is_some() {
        None
    } else {
        dense_coop_admits(mask_kind_id, seq_q, seq_k, hd, hd_v, batch, h, nkv)
    };
    let coop_regions = coop_chunk.map(|chunk| {
        scratch_regions(ScratchShape {
            batch,
            heads: h,
            seq_q,
            seq_k,
            head_dim: hd,
            v_head_dim: hd_v,
            rows: chunk,
            q_dense,
            v_dense,
            out_dense,
        })
    });
    let dense_coop = coop_regions.is_some_and(|r| {
        r.total().saturating_add(v_spare).saturating_mul(4) <= ATTENTION_DECOMPOSE_MAX_SCRATCH_BYTES
    });
    let (regions, coop_chunk, coop_out_over_kt) = if dense_coop {
        let r = coop_regions.expect("admitted above");
        (r, coop_chunk.unwrap_or(0), !out_dense && r.out <= r.kt)
    } else {
        (regions, 0, false)
    };
    let band_admission = band_attention(seq_q, seq_k, hd, hd_v, h, nkv, batch as u64 * h as u64);
    let band_wanted = mask_kind_id == 0
        && seq_q == seq_k
        && seq_q >= ATTENTION_DECOMPOSE_MIN_Q
        && (!dense_scratch_fits || dense_coop);
    // A causal-window step's band is the window itself: a row keeps `window + 1` keys, so the window
    // binds only where the keys outnumber that, and a prompt inside it keeps the arrangement it had.
    // The floor is `band_wanted`'s — below it the one-row-per-query walk is cheaper — and the square
    // extent is the same conjunct the admission states below, since a decode step over a cache has no
    // band to walk.
    let band_windowed = mask_kind_id == 3
        && seq_q == seq_k
        && seq_q >= ATTENTION_DECOMPOSE_MIN_Q
        && seq_k > window.saturating_add(1);
    let band = if kv_pack.is_some() {
        false
    } else {
        match mask_kind_id {
            // Kind 5 is admitted here or refused: no other arrangement computes it.
            BAND_MASK_KIND => {
                if let Some(refusal) = band_admission.as_ref().err() {
                    return Err(refusal.clone());
                }
                true
            }
            // `MaskKind::None`: a refusal is a fallback rather than an error — the step keeps the arrangement
            // below.
            0 => band_wanted && band_admission.is_ok(),
            // `MaskKind::SlidingWindow`: the same fallback — the step keeps the arrangement below, which
            // reads every key the mask then zeroes rather than failing.
            3 => band_windowed && band_admission.is_ok(),
            _ => false,
        }
    };
    // A step the band kernel would have taken — a dense square whose many-row square is past its cap or
    // whose cooperative form booked chunk-sized regions, or a causal-window step the window bounds —
    // but whose shape the admission refused. The lowering counts it so that fallback is visible instead
    // of silent.
    let band_declined = (band_wanted || band_windowed) && band_admission.is_err() && !dense_coop;
    // The band kernel walks `[q0 - w, q0 + BM)` for a causal-window step and `[q0 - w, q0 + BM + w)`
    // for the two-sided form, masking keys outside `|q - k| <= w`; `w >= seq` is its "no band" path,
    // so a dense step is handed the sequence length itself rather than `u32::MAX`, which would
    // overflow the address arithmetic (`q_abs + w`) in the mask test. A windowed step keeps the width
    // it declares: that width is the bound.
    let window = if band && mask_kind_id == 0 {
        seq_k
    } else {
        window
    };
    // The shape half of the decision, plus the one layout condition it needs: grouped KV reads K and V
    // through one (b, h) tile per query head, so the KV group has to divide the head count exactly —
    // `heads / nkv` is the fused kernel's own kv-head divisor, and the route's Kᵀ and V′ transposes
    // walk that group as an axis. `!dense_coop` is not a preference: where the plan books the
    // cooperative form's regions they are sized at one chunk of query rows
    // ([`DENSE_COOP_CHUNK_ROWS`]), while this arrangement's `scores` region holds the whole square —
    // so taking it as the cooperative form's fallback would write past the booked reserve.
    let decompose = !band
        && !dense_coop
        && kv_pack.is_none()
        && decompose_attention(&AttentionGeometry {
            seq_q,
            seq_k,
            head_dim: hd,
            v_head_dim: hd_v,
            tiles: batch as u64 * h as u64,
            scratch_floats: full_regions.total() + v_spare,
        })
        && h.is_multiple_of(nkv.max(1));
    Ok(AttentionPlan {
        batch,
        heads: h,
        seq_q,
        seq_k,
        head_dim: hd,
        v_head_dim: hd_v,
        nkv,
        pack: *kv_pack,
        packed_parent,
        q_b,
        q_h,
        q_s,
        k_b,
        k_h,
        k_s,
        v_b,
        v_h,
        v_s,
        o_b,
        o_h,
        o_s,
        mask_kind_id,
        window,
        m_b,
        m_h,
        m_q,
        m_k,
        q_dense,
        v_dense,
        out_dense,
        regions,
        v_spare,
        decompose,
        band,
        band_declined,
        dense_coop,
        coop_chunk,
        coop_out_over_kt,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::{DType, Dim, Graph, Op, Shape};

    fn geom(seq_q: u32, seq_k: u32) -> AttentionGeometry {
        let (batch, heads, head_dim, v_head_dim) = (1u32, 8u32, 64u32, 64u32);
        AttentionGeometry {
            seq_q,
            seq_k,
            head_dim,
            v_head_dim,
            tiles: batch as u64 * heads as u64,
            scratch_floats: scratch_regions(ScratchShape {
                batch,
                heads,
                seq_q,
                seq_k,
                head_dim,
                v_head_dim,
                rows: seq_q,
                q_dense: false,
                v_dense: false,
                out_dense: false,
            })
            .total(),
        }
    }

    fn plan_of(
        q: &[usize],
        k: &[usize],
        v: &[usize],
        out: &[usize],
        heads: usize,
        head_dim: usize,
        v_head_dim: Option<usize>,
    ) -> Result<AttentionPlan, AttentionRefusal> {
        let mut g = Graph::new("attention_plan");
        let (q_id, k_id, v_id) = (
            g.input("q", Shape::new(q, DType::F32)),
            g.input("k", Shape::new(k, DType::F32)),
            g.input("v", Shape::new(v, DType::F32)),
        );
        let attn = g.add_node(
            Op::Attention {
                num_heads: heads,
                head_dim,
                v_head_dim,
                mask_kind: MaskKind::None,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q_id, k_id, v_id],
            Shape::new(out, DType::F32),
        );
        plan_attention(&g, g.node(attn))
    }

    #[derive(Clone, Copy)]
    enum Presented {
        Bare,
        Unrolled,
        Packed,
        Swapped,
    }

    fn presented_graph(
        b: usize,
        rows: usize,
        lk: usize,
        nh: usize,
        hd: usize,
        how: Presented,
    ) -> (Graph, mahbot_rlx_ir::NodeId) {
        let f = DType::F32;
        let mut g = Graph::new("attention_presented");
        let dim = nh * hd;
        let unroll = |g: &mut Graph, name: &str, seq: usize| -> mahbot_rlx_ir::NodeId {
            let packed = g.input(name, Shape::new(&[b, seq, dim], f));
            g.add_node(
                Op::Reshape {
                    new_shape: vec![b as i64, seq as i64, nh as i64, hd as i64],
                },
                vec![packed],
                Shape::new(&[b, seq, nh, hd], f),
            )
        };
        let (q, k, v, out) = match how {
            Presented::Bare => (
                g.input("q", Shape::new(&[b, rows, nh, hd], f)),
                g.input("k", Shape::new(&[b, lk, nh, hd], f)),
                g.input("v", Shape::new(&[b, lk, nh, hd], f)),
                Shape::new(&[b, rows, nh, hd], f),
            ),
            Presented::Unrolled => (
                unroll(&mut g, "q", rows),
                unroll(&mut g, "k", lk),
                unroll(&mut g, "v", lk),
                Shape::new(&[b, rows, nh, hd], f),
            ),
            Presented::Swapped => {
                let swap = |g: &mut Graph, name: &str, seq: usize| -> mahbot_rlx_ir::NodeId {
                    let unrolled = unroll(g, name, seq);
                    g.add_node(
                        Op::Transpose {
                            perm: vec![0, 2, 1, 3],
                        },
                        vec![unrolled],
                        Shape::new(&[b, nh, seq, hd], f),
                    )
                };
                (
                    swap(&mut g, "q", rows),
                    swap(&mut g, "k", lk),
                    swap(&mut g, "v", lk),
                    Shape::new(&[b, nh, rows, hd], f),
                )
            }
            Presented::Packed => {
                let parent = g.input("qkv", Shape::new(&[b, rows, 3, nh, hd], f));
                let narrow = |g: &mut Graph, start: usize| -> mahbot_rlx_ir::NodeId {
                    let view = g.add_node(
                        Op::Narrow {
                            axis: 2,
                            start,
                            len: 1,
                        },
                        vec![parent],
                        Shape::new(&[b, rows, 1, nh, hd], f),
                    );
                    g.add_node(
                        Op::Reshape {
                            new_shape: vec![b as i64, rows as i64, nh as i64, hd as i64],
                        },
                        vec![view],
                        Shape::new(&[b, rows, nh, hd], f),
                    )
                };
                (
                    narrow(&mut g, 0),
                    narrow(&mut g, 1),
                    narrow(&mut g, 2),
                    Shape::new(&[b, rows, nh, hd], f),
                )
            }
        };
        let attn = g.add_node(
            Op::Attention {
                num_heads: nh,
                head_dim: hd,
                v_head_dim: None,
                mask_kind: MaskKind::None,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q, k, v],
            out,
        );
        (g, attn)
    }

    fn presented(
        b: usize,
        rows: usize,
        lk: usize,
        nh: usize,
        hd: usize,
        how: Presented,
    ) -> Result<AttentionPlan, AttentionRefusal> {
        let (g, attn) = presented_graph(b, rows, lk, nh, hd, how);
        plan_attention(&g, g.node(attn))
    }

    fn packed_parent_reading_on() {
        mahbot_rlx_ir::env::set("RLX_WGPU_NO_PACKED_BSHD_ATTN", "0");
    }

    #[test]
    fn the_floor_is_the_measured_one() {
        assert!(
            !decompose_attention(&geom(1, 1024)),
            "one query row is the decode kernel's, and cheaper there"
        );
        assert!(decompose_attention(&geom(2, 2)));
        assert!(decompose_attention(&geom(2, 32)));
        assert!(decompose_attention(&geom(2, 512)));
        assert!(decompose_attention(&geom(24, 512)));
        assert!(decompose_attention(&geom(31, 512)));
        assert!(decompose_attention(&geom(32, 512)));
        assert!(decompose_attention(&geom(100, 1024)));
    }

    #[test]
    fn the_head_ceiling_is_the_fused_kernels_own() {
        let mut at = geom(64, 256);
        at.head_dim = ATTENTION_DECOMPOSE_MAX_HEAD_DIM;
        at.v_head_dim = ATTENTION_DECOMPOSE_MAX_HEAD_DIM;
        assert!(decompose_attention(&at));
        let mut over = geom(64, 256);
        over.head_dim = ATTENTION_DECOMPOSE_MAX_HEAD_DIM + 1;
        assert!(!decompose_attention(&over));
        let mut wide_v = geom(64, 256);
        wide_v.v_head_dim = ATTENTION_DECOMPOSE_MAX_HEAD_DIM + 1;
        assert!(!decompose_attention(&wide_v));
    }

    #[test]
    fn a_head_width_past_the_ceiling_is_refused_rather_than_left_blank() {
        const SHADER: &str = include_str!("../kernels/attention.wgsl");
        assert!(
            SHADER.contains(&format!(
                "const MAX_HEAD_DIM: u32 = {ATTENTION_DECOMPOSE_MAX_HEAD_DIM}u;"
            )),
            "the plan's ceiling and the fused kernel's `MAX_HEAD_DIM` are one number: a shape \
             the plan serves must not be one the kernel early-returns from"
        );

        let plan = |hd: usize, v_hd: Option<usize>| {
            let vd = match v_hd {
                Some(v) if v > 0 => v,
                _ => hd,
            };
            plan_of(
                &[1, 4, hd],
                &[1, 8, hd],
                &[1, 8, vd],
                &[1, 4, vd],
                1,
                hd,
                v_hd,
            )
        };

        let at = ATTENTION_DECOMPOSE_MAX_HEAD_DIM as usize;
        assert!(
            plan(at, None).is_ok(),
            "the width equal to the ceiling is served"
        );
        assert_eq!(
            plan(at + 1, None).unwrap_err(),
            AttentionRefusal::HeadWidth {
                head_dim: at as u32 + 1,
                v_head_dim: at as u32 + 1,
            }
        );
        assert_eq!(
            plan(at, Some(at + 1)).unwrap_err(),
            AttentionRefusal::HeadWidth {
                head_dim: at as u32,
                v_head_dim: at as u32 + 1,
            }
        );
        assert!(
            plan(64, Some(0)).is_ok(),
            "a zero width means V is as wide as Q"
        );

        let msg = AttentionRefusal::HeadWidth {
            head_dim: at as u32 + 1,
            v_head_dim: at as u32 + 1,
        }
        .to_string();
        assert!(msg.contains("Attention"), "the operator: {msg}");
        assert!(msg.contains(&(at + 1).to_string()), "the width: {msg}");
    }

    #[test]
    fn the_dispatch_caps_bound_both_extents_the_multiplies_walk() {
        let at_cap = AttentionGeometry {
            tiles: MAX_WORKGROUPS_PER_DIM as u64,
            ..geom(32, 1024)
        };
        assert!(decompose_attention(&at_cap));
        let over = AttentionGeometry {
            tiles: MAX_WORKGROUPS_PER_DIM as u64 + 1,
            ..geom(32, 1024)
        };
        assert!(!decompose_attention(&over));
        let rows = MAX_WORKGROUPS_PER_DIM as u64 * MATMUL_TILE_M as u64;
        let at_rows = AttentionGeometry {
            seq_q: rows as u32,
            scratch_floats: 1,
            ..geom(32, 1024)
        };
        assert!(decompose_attention(&at_rows));
        let over_rows = AttentionGeometry {
            seq_q: rows as u32 + MATMUL_TILE_M,
            ..at_rows
        };
        assert!(!decompose_attention(&over_rows));
        let no_tiles = AttentionGeometry {
            tiles: 0,
            ..geom(32, 1024)
        };
        assert!(!decompose_attention(&no_tiles));
    }

    #[test]
    fn the_dense_key_limit_is_the_scratch_cap_edge() {
        let limit = dense_attention_key_limit(256, 64, 64, 1, 8);
        assert!(limit > 1);
        assert!(decompose_attention(&geom(256, limit)));
        assert!(!decompose_attention(&geom(256, limit + 1)));
        assert_eq!(
            dense_attention_key_limit(1, 64, 64, 1, 8),
            0,
            "a query below the many-row floor never takes the dense route"
        );
    }

    #[test]
    fn an_empty_key_sequence_keeps_the_fused_kernel() {
        let empty = AttentionGeometry {
            seq_k: 0,
            scratch_floats: 0,
            ..geom(2, 1024)
        };
        assert!(!decompose_attention(&empty));
        assert!(decompose_attention(&AttentionGeometry {
            seq_k: 1,
            scratch_floats: 1,
            ..empty
        }));
    }

    #[test]
    fn the_scratch_budget_admits_its_own_figure() {
        let at = AttentionGeometry {
            seq_q: 64,
            seq_k: 128,
            head_dim: 64,
            v_head_dim: 64,
            tiles: 8,
            scratch_floats: ATTENTION_DECOMPOSE_MAX_SCRATCH_BYTES / 4,
        };
        assert!(decompose_attention(&at));
        let over = AttentionGeometry {
            scratch_floats: at.scratch_floats + 1,
            ..at
        };
        assert!(!decompose_attention(&over));
        let huge = geom(16384, 16384);
        assert!(huge.seq_q >= ATTENTION_DECOMPOSE_MIN_Q);
        assert!(huge.head_dim <= ATTENTION_DECOMPOSE_MAX_HEAD_DIM);
        assert!(huge.scratch_floats * 4 > ATTENTION_DECOMPOSE_MAX_SCRATCH_BYTES);
        assert!(!decompose_attention(&huge));
    }

    #[test]
    fn regions_are_aligned_and_dropped_by_dense_operands() {
        let shape = |q_dense, v_dense, out_dense| ScratchShape {
            batch: 2,
            heads: 4,
            seq_q: 64,
            seq_k: 128,
            head_dim: 64,
            v_head_dim: 64,
            rows: 64,
            q_dense,
            v_dense,
            out_dense,
        };
        let all_compacted = scratch_regions(shape(false, false, false));
        let all_dense = scratch_regions(shape(true, true, true));
        assert_eq!(all_compacted.kt, 2 * 4 * 64 * 128);
        assert_eq!(all_compacted.scores, 2 * 4 * 64 * 128);
        assert_eq!(all_compacted.q, 2 * 4 * 64 * 64);
        assert_eq!(all_compacted.v, 2 * 4 * 128 * 64);
        assert_eq!(all_compacted.out, 2 * 4 * 64 * 64);
        assert_eq!(all_dense.total(), all_compacted.kt + all_compacted.scores);
        assert!(all_compacted.total() > all_dense.total());
        assert!(operand_tile_is_dense(64, 64 * 64, 64, 64));
        assert!(!operand_tile_is_dense(64 * 8, 64, 64, 64));
        for (seq_q, seq_k) in [(32u32, 33u32), (64, 1024), (100, 128)] {
            let r = scratch_regions(ScratchShape {
                batch: 1,
                heads: 8,
                seq_q,
                seq_k,
                head_dim: 64,
                v_head_dim: 64,
                rows: seq_q,
                q_dense: false,
                v_dense: true,
                out_dense: false,
            });
            assert_eq!(r.kt % SCRATCH_ALIGN_FLOATS, 0);
            assert_eq!(r.scores % SCRATCH_ALIGN_FLOATS, 0);
            assert_eq!(r.q % SCRATCH_ALIGN_FLOATS, 0);
            assert_eq!(r.out % SCRATCH_ALIGN_FLOATS, 0);
            assert_eq!(r.v, 0, "a dense V needs no region");
            assert!(r.kt >= 8 * 64 * seq_k as u64);
            assert!(r.scores >= 8 * seq_q as u64 * seq_k as u64);
        }
    }

    #[test]
    fn the_plan_derives_the_geometry_the_route_reads() {
        let dense = plan_of(
            &[2, 4, 64, 64],
            &[2, 4, 64, 64],
            &[2, 4, 64, 64],
            &[2, 4, 64, 64],
            4,
            64,
            None,
        )
        .expect("a rank-4 plan");
        assert_eq!(
            (dense.batch, dense.heads, dense.seq_q, dense.seq_k),
            (2, 4, 64, 64)
        );
        assert_eq!((dense.head_dim, dense.v_head_dim, dense.nkv), (64, 64, 4));
        assert_eq!((dense.nkv, dense.mask_kind_id, dense.window), (4, 0, 0));
        assert_eq!(
            (dense.q_b, dense.q_h, dense.q_s),
            (4 * 64 * 64, 64 * 64, 64)
        );
        assert_eq!(
            (dense.o_b, dense.o_h, dense.o_s),
            (4 * 64 * 64, 64 * 64, 64)
        );
        assert_eq!(
            (dense.m_b, dense.m_h, dense.m_q, dense.m_k),
            (4 * 64 * 64, 64 * 64, 64, 1)
        );
        assert!(dense.q_dense && dense.v_dense && dense.out_dense);
        assert_eq!(
            (dense.regions.q, dense.regions.v, dense.regions.out),
            (0, 0, 0)
        );
        assert_eq!(
            dense.regions.total(),
            dense.regions.kt + dense.regions.scores
        );
        assert!(dense.regions.kt > 0 && dense.regions.scores > 0);
        assert_eq!(dense.packed_parent, None);
        assert!(dense.decompose);
        assert_eq!(dense.v_spare, 2 * 4 * 64 * 64);
        assert_eq!(
            dense.scratch_bytes(),
            ((dense.regions.total() + dense.v_spare) * 4 + SCRATCH_ALIGN_SLACK_BYTES) as usize
        );

        let strided = plan_of(
            &[2, 16, 256],
            &[2, 16, 256],
            &[2, 16, 256],
            &[2, 16, 256],
            4,
            64,
            None,
        )
        .expect("a rank-3 plan");
        assert_eq!(
            (strided.batch, strided.heads, strided.seq_q, strided.seq_k),
            (2, 4, 16, 16)
        );
        assert_eq!((strided.q_b, strided.q_h, strided.q_s), (16 * 256, 64, 256));
        assert!(!strided.q_dense && !strided.v_dense && !strided.out_dense);
        assert_eq!(strided.regions.q, 2 * 4 * 16 * 64);
        assert!(strided.decompose, "16 query rows are above the floor");

        // Grouped KV (nkv < heads): Q's and the output's tiles stay dense, V's
        // does not — the route reads one (b, h) V tile per query head.
        let gqa = plan_of(
            &[1, 8, 32, 64],
            &[1, 2, 8, 64],
            &[1, 2, 8, 64],
            &[1, 8, 32, 64],
            8,
            64,
            None,
        )
        .expect("a grouped-KV plan");
        assert_eq!(
            (gqa.batch, gqa.heads, gqa.seq_q, gqa.seq_k, gqa.nkv),
            (1, 8, 32, 8, 2)
        );
        assert!(gqa.q_dense && gqa.out_dense);
        assert!(!gqa.v_dense);
        assert_eq!(gqa.regions.v, 8 * 8 * 64);
        assert_eq!((gqa.k_b, gqa.k_h, gqa.k_s), (2 * 64 * 8, 8 * 64, 64));

        let bshd = plan_of(
            &[1, 32, 8, 64],
            &[1, 32, 8, 64],
            &[1, 32, 8, 64],
            &[1, 32, 8, 64],
            8,
            64,
            None,
        )
        .expect("a rank-4 BSHD plan");
        assert_eq!(
            (bshd.batch, bshd.heads, bshd.seq_q, bshd.seq_k),
            (1, 8, 32, 32)
        );
        assert_eq!((bshd.q_h, bshd.q_s, bshd.o_s), (64, 8 * 64, 8 * 64));
        assert!(!bshd.q_dense && !bshd.v_dense && !bshd.out_dense);
        assert!(bshd.decompose);

        packed_parent_reading_on();
        let mut packed = Graph::new("packed_qkv");
        let parent = packed.input("fmb", Shape::new(&[1, 4, 3, 2, 8], DType::F32));
        let shape_5 = Shape::new(&[1, 4, 1, 2, 8], DType::F32);
        let heads_in: Vec<mahbot_rlx_ir::NodeId> = (0..3)
            .map(|start| {
                let narrow = packed.add_node(
                    Op::Narrow {
                        axis: 2,
                        start,
                        len: 1,
                    },
                    vec![parent],
                    shape_5.clone(),
                );
                packed.add_node(
                    Op::Reshape {
                        new_shape: vec![1, 4, 2, 8],
                    },
                    vec![narrow],
                    Shape::new(&[1, 4, 2, 8], DType::F32),
                )
            })
            .collect();
        let attn = packed.add_node(
            Op::Attention {
                num_heads: 2,
                head_dim: 8,
                v_head_dim: None,
                mask_kind: MaskKind::None,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            heads_in,
            Shape::new(&[1, 4, 2, 8], DType::F32),
        );
        let plan = plan_attention(&packed, packed.node(attn)).expect("a packed-QKV plan");
        assert_eq!(plan.packed_parent, Some((parent, 16)));
        assert_eq!((plan.heads, plan.nkv, plan.seq_q), (2, 2, 4));
        assert_eq!((plan.q_s, plan.k_s, plan.v_s), (48, 48, 48));
        assert!(!plan.q_dense && !plan.v_dense && !plan.out_dense);
        assert!(plan.decompose, "4 query rows are above the floor");

        // Asymmetric SDPA: V's rows and the output are `v_head_dim` wide while
        // the scores still contract over `head_dim`.
        let mla = plan_of(
            &[1, 2, 32, 64],
            &[1, 2, 16, 64],
            &[1, 2, 16, 96],
            &[1, 2, 32, 96],
            2,
            64,
            Some(96),
        )
        .expect("an asymmetric plan");
        assert_eq!((mla.head_dim, mla.v_head_dim), (64, 96));
        assert_eq!((mla.seq_q, mla.seq_k), (32, 16));
        assert_eq!((mla.k_s, mla.v_s, mla.o_s), (64, 96, 96));
        assert_eq!((mla.v_b, mla.v_h, mla.o_h), (2 * 96 * 16, 16 * 96, 32 * 96));
        assert!(mla.decompose);

        let zero_v = plan_of(
            &[1, 2, 32, 64],
            &[1, 2, 16, 64],
            &[1, 2, 16, 64],
            &[1, 2, 32, 64],
            2,
            64,
            Some(0),
        )
        .expect("a zero value-width plan");
        assert_eq!((zero_v.head_dim, zero_v.v_head_dim), (64, 64));
        assert_eq!((zero_v.v_s, zero_v.o_s), (64, 64));
        assert_eq!(zero_v.regions.out, 0);
        assert!(zero_v.decompose);

        let rank = plan_of(
            &[1, 2, 32, 64, 1],
            &[1, 2, 32, 64],
            &[1, 2, 32, 64],
            &[1, 2, 32, 64],
            2,
            64,
            None,
        )
        .unwrap_err();
        assert_eq!(rank, AttentionRefusal::Rank { rank: 5 });
        assert_eq!(
            rank.to_string(),
            "mahbot-rlx-wgpu Attention: only rank-3 / rank-4 Q,K,V inputs supported (got rank 5)"
        );
        let leading = plan_of(
            &[7, 32, 3],
            &[7, 32, 3],
            &[7, 32, 3],
            &[7, 32, 3],
            2,
            64,
            None,
        )
        .unwrap_err();
        assert_eq!(
            leading.to_string(),
            "mahbot-rlx-wgpu Attention: rank-3 leading dim 7 not divisible by num_heads 2 \
             (and last dim 3 ≠ H·D = 128)"
        );
        let mut g = Graph::new("maskless");
        let (q, k, v) = (
            g.input("q", Shape::new(&[1, 2, 32, 64], DType::F32)),
            g.input("k", Shape::new(&[1, 2, 32, 64], DType::F32)),
            g.input("v", Shape::new(&[1, 2, 32, 64], DType::F32)),
        );
        let attn = g.add_node(
            Op::Attention {
                num_heads: 2,
                head_dim: 64,
                v_head_dim: None,
                mask_kind: MaskKind::Custom,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q, k, v],
            Shape::new(&[1, 2, 32, 64], DType::F32),
        );
        assert_eq!(
            plan_attention(&g, g.node(attn)).unwrap_err().to_string(),
            "mahbot-rlx-wgpu Attention: mask kind 2 needs a mask input (node has 3 inputs)"
        );

        let mut plain = Graph::new("plain");
        let x = plain.input("x", Shape::new(&[1, 2, 32, 64], DType::F32));
        assert_eq!(
            plan_attention(&plain, plain.node(x)).unwrap_err(),
            AttentionRefusal::NotAttention
        );
        let under = plan_of(
            &[1, 2, 1, 64],
            &[1, 2, 4, 64],
            &[1, 2, 4, 64],
            &[1, 2, 1, 64],
            2,
            64,
            None,
        )
        .expect("a plan under the floor");
        assert!(!under.decompose);
    }

    /// Grouped KV that does not divide the query heads is a shape the route
    /// declines even above its floor: its Kᵀ and V′ transpose K and V through a
    /// group axis, and `heads / nkv` is the fused kernel's own kv-head divisor.
    /// Both sides of the rule, on the layout the plan derives `nkv` from (K's
    /// element count over B·S_k·D).
    #[test]
    fn the_kv_group_must_divide_the_head_count() {
        let divides = plan_of(
            &[1, 4, 32, 64],
            &[1, 2, 32, 64],
            &[1, 2, 32, 64],
            &[1, 4, 32, 64],
            4,
            64,
            None,
        )
        .expect("a grouped-KV plan");
        assert_eq!((divides.heads, divides.nkv), (4, 2));
        assert!(divides.decompose, "4 heads over 2 KV heads is served");

        let leaves_one_out = plan_of(
            &[1, 3, 32, 64],
            &[1, 2, 32, 64],
            &[1, 2, 32, 64],
            &[1, 3, 32, 64],
            3,
            64,
            None,
        )
        .expect("a plan with an indivisible group");
        assert_eq!((leaves_one_out.heads, leaves_one_out.nkv), (3, 2));
        assert!(
            leaves_one_out.seq_q >= ATTENTION_DECOMPOSE_MIN_Q,
            "the floor must not be what refuses this shape"
        );
        assert!(
            !leaves_one_out.decompose,
            "3 heads over 2 KV heads is not a layout the route's group axis can walk"
        );
    }

    #[test]
    fn an_empty_batch_keeps_the_fused_kernel() {
        let empty = plan_of(
            &[0, 4, 64, 64],
            &[0, 4, 64, 64],
            &[0, 4, 64, 64],
            &[0, 4, 64, 64],
            4,
            64,
            None,
        )
        .expect("an empty-batch plan");
        assert_eq!((empty.batch, empty.seq_q), (0, 64));
        assert!(!empty.decompose, "no tiles means no multiply to dispatch");
        let served = plan_of(
            &[1, 4, 64, 64],
            &[1, 4, 64, 64],
            &[1, 4, 64, 64],
            &[1, 4, 64, 64],
            4,
            64,
            None,
        )
        .expect("a one-batch plan");
        assert!(served.decompose);
    }

    #[test]
    fn a_coincident_extent_is_read_the_way_the_graph_lays_the_operand_out() {
        const NH: usize = 16;
        const HD: usize = 64;
        const ROWS: usize = 16;
        const LK: usize = 40;
        let (nh, hd) = (NH as u32, HD as u32);

        let unrolled =
            presented(1, ROWS, LK, NH, HD, Presented::Unrolled).expect("a declared plan");
        assert_eq!(
            (unrolled.batch, unrolled.seq_q, unrolled.seq_k),
            (1, 16, 40)
        );
        assert_eq!(
            unrolled.nkv, nh,
            "the KV heads are K's own, not the key count"
        );
        assert_eq!(
            (unrolled.q_s, unrolled.q_h, unrolled.o_s),
            (nh * hd, hd, nh * hd),
            "a rows-first operand's sequence stride is the whole head width"
        );
        assert!(!unrolled.q_dense && !unrolled.v_dense && !unrolled.out_dense);
        assert_eq!(unrolled.packed_parent, None);

        packed_parent_reading_on();
        let packed = presented(1, ROWS, ROWS, NH, HD, Presented::Packed).expect("a packed plan");
        assert!(packed.packed_parent.is_some(), "the packed QKV parent");
        assert_eq!(
            (packed.batch, packed.seq_q, packed.seq_k, packed.nkv),
            (1, 16, 16, 16)
        );
        assert_eq!(
            (packed.q_s, packed.k_s, packed.v_s, packed.q_h),
            (3 * nh * hd, 3 * nh * hd, 3 * nh * hd, hd)
        );
        assert_eq!(packed.o_s, nh * hd);
        assert!(!packed.q_dense && !packed.v_dense && !packed.out_dense);

        let swapped = presented(1, ROWS, LK, NH, HD, Presented::Swapped)
            .expect("a declared heads-first operand must be read, not refused");
        assert_eq!((swapped.batch, swapped.seq_q, swapped.seq_k), (1, 16, 40));
        assert_eq!(
            (swapped.q_s, swapped.q_h, swapped.o_s),
            (hd, ROWS as u32 * hd, hd),
            "the head axis is axis 1, so the head width is the sequence stride"
        );
        assert!(swapped.q_dense && swapped.v_dense && swapped.out_dense);
        assert_eq!(swapped.nkv, nh);

        let bare = presented(1, ROWS, LK, NH, HD, Presented::Bare).unwrap_err();
        assert_eq!(
            bare,
            AttentionRefusal::AmbiguousRank4 {
                heads: 16,
                head_dim: 64,
            }
        );
        let msg = bare.to_string();
        assert!(msg.contains("rank-4 layout is ambiguous"), "{msg}");
        assert!(msg.contains("axis 1 and axis 2 are both 16"), "{msg}");
        assert!(msg.contains("swap axes 1 and 2"), "{msg}");
    }

    #[test]
    fn the_coincident_extent_is_not_a_property_of_one_head_count() {
        const HD: usize = 64;
        for nh in [4usize, 8, 16, 32] {
            let lk = nh + 8;
            let plan = presented(1, nh, lk, nh, HD, Presented::Unrolled).expect("a declared plan");
            assert_eq!(
                (plan.seq_q, plan.seq_k, plan.nkv),
                (nh as u32, lk as u32, nh as u32),
                "heads={nh}: the reading is the reshape's, so the key count is K's axis 1"
            );
            assert_eq!((plan.q_s, plan.q_h), (nh as u32 * HD as u32, HD as u32));
            assert!(presented(1, nh, lk, nh, HD, Presented::Bare).is_err());
        }
    }

    #[test]
    fn the_extents_still_settle_the_layout_where_they_can() {
        const NH: usize = 16;
        const HD: usize = 64;
        const LK: usize = 40;
        for rows in [13usize, 32] {
            let bare = presented(1, rows, LK, NH, HD, Presented::Bare).expect("a plan");
            let unrolled = presented(1, rows, LK, NH, HD, Presented::Unrolled).expect("a plan");
            assert_eq!(
                (bare.batch, bare.seq_q, bare.seq_k, bare.nkv),
                (unrolled.batch, unrolled.seq_q, unrolled.seq_k, unrolled.nkv),
                "rows={rows} != heads={NH}: the extents settle the layout, so the graph's own \
                 declaration cannot move a plan"
            );
            assert_eq!(
                (
                    bare.q_b,
                    bare.q_h,
                    bare.q_s,
                    bare.o_s,
                    bare.regions,
                    bare.decompose
                ),
                (
                    unrolled.q_b,
                    unrolled.q_h,
                    unrolled.q_s,
                    unrolled.o_s,
                    unrolled.regions,
                    unrolled.decompose
                ),
                "rows={rows}: one plan, and not just the same extents"
            );
            assert_eq!(bare.seq_k, LK as u32);
            assert_eq!(
                (bare.q_s, bare.q_h, bare.o_s),
                (NH as u32 * HD as u32, HD as u32, NH as u32 * HD as u32)
            );
            let swapped =
                presented(1, rows, LK, NH, HD, Presented::Swapped).expect("a heads-first plan");
            assert_eq!((swapped.seq_q, swapped.seq_k), (rows as u32, LK as u32));
            assert_eq!(
                (swapped.q_s, swapped.q_h),
                (HD as u32, rows as u32 * HD as u32)
            );
        }
    }

    #[test]
    fn a_dynamic_dim_on_the_way_into_a_rank4_operand_is_refused_by_name() {
        let f = DType::F32;
        let mut g = Graph::new("attention_dynamic_producer");
        let packed = g.input(
            "qp",
            Shape::from_dims(&[Dim::Dynamic(0), Dim::Static(16), Dim::Static(1024)], f),
        );
        let q = g.add_node(
            Op::Reshape {
                new_shape: vec![1, 16, 16, 64],
            },
            vec![packed],
            Shape::new(&[1, 16, 16, 64], f),
        );
        let k = g.input("k", Shape::new(&[1, 40, 16, 64], f));
        let v = g.input("v", Shape::new(&[1, 40, 16, 64], f));
        let node = g.add_node(
            Op::Attention {
                num_heads: 16,
                head_dim: 64,
                v_head_dim: None,
                mask_kind: MaskKind::None,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q, k, v],
            Shape::new(&[1, 16, 16, 64], f),
        );
        assert_eq!(
            plan_attention(&g, g.node(node)).unwrap_err(),
            AttentionRefusal::NonStatic
        );

        let mut g = Graph::new("attention_dynamic_q");
        let q = g.input(
            "q",
            Shape::from_dims(
                &[
                    Dim::Static(1),
                    Dim::Dynamic(0),
                    Dim::Static(16),
                    Dim::Static(64),
                ],
                f,
            ),
        );
        let k = g.input("k", Shape::new(&[1, 40, 16, 64], f));
        assert_eq!(
            rank4_geometry(&g, q, k, 16, 64).unwrap_err(),
            AttentionRefusal::NonStatic,
            "the arm reads the derivation directly, so the dim it cannot read is a refusal and \
             not a panic"
        );
    }

    #[test]
    fn both_rank_branches_read_the_same_layout_derivation() {
        let (g, attn) = presented_graph(1, 16, 40, 16, 64, Presented::Unrolled);
        let inputs = g.node(attn).inputs.clone();
        assert_eq!(
            rank4_geometry(&g, inputs[0], inputs[1], 16, 64),
            Ok((1, 16, 40, false)),
            "the arm's rank-4 branch reads the reshape: the key length is the key count off K's \
             axis 1, 40, and not K's head axis' 16"
        );
        let (bare, attn) = presented_graph(1, 16, 40, 16, 64, Presented::Bare);
        let inputs = bare.node(attn).inputs.clone();
        assert_eq!(
            rank4_geometry(&bare, inputs[0], inputs[1], 16, 64),
            Err(AttentionRefusal::AmbiguousRank4 {
                heads: 16,
                head_dim: 64
            }),
            "and the residue the graph leaves open is refused by the arm too"
        );

        let f = DType::F32;
        let mut packed = Graph::new("attention_rank3_packed");
        let q = packed.input("q", Shape::new(&[1, 16, 16 * 64], f));
        let k = packed.input("k", Shape::new(&[1, 40, 16 * 64], f));
        assert_eq!(
            rank3_geometry(&packed, q, k, 16, 64),
            Ok((1, 16, 40)),
            "a batch read off the head axis is the batch divided away: 1, not 1/16"
        );
        let mut bhsd = Graph::new("attention_rank3_bhsd");
        let q = bhsd.input("q", Shape::new(&[16, 16, 64], f));
        let k = bhsd.input("k", Shape::new(&[16, 40, 64], f));
        assert_eq!(
            rank3_geometry(&bhsd, q, k, 16, 64),
            Ok((1, 16, 40)),
            "the `[B·H, S, D]` spelling is the leading dim over the head count"
        );
    }

    #[test]
    fn a_rankless_packed_source_is_refused_rather_than_indexed() {
        let f = DType::F32;
        let mut g = Graph::new("attention_rankless_source");
        let scalar = g.input("q", Shape::new(&[], f));
        let q = g.add_node(
            Op::Reshape {
                new_shape: vec![1, 16, 16, 64],
            },
            vec![scalar],
            Shape::new(&[1, 16, 16, 64], f),
        );
        let k = g.input("k", Shape::new(&[1, 40, 16, 64], f));
        let v = g.input("v", Shape::new(&[1, 40, 16, 64], f));
        let node = g.add_node(
            Op::Attention {
                num_heads: 16,
                head_dim: 64,
                v_head_dim: None,
                mask_kind: MaskKind::None,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q, k, v],
            Shape::new(&[1, 16, 16, 64], f),
        );
        assert_eq!(
            plan_attention(&g, g.node(node)).unwrap_err(),
            AttentionRefusal::AmbiguousRank4 {
                heads: 16,
                head_dim: 64
            }
        );
    }

    #[test]
    fn the_key_split_needs_a_small_grid_and_a_long_key_range() {
        assert_eq!(attention_decode_key_splits(1, 330, 16, 128, 128), 2);
        assert_eq!(attention_decode_key_splits(1, 17, 16, 128, 128), 1);
        assert_eq!(attention_decode_key_splits(1, 4096, 64, 128, 128), 1);
        assert_eq!(attention_decode_key_splits(2, 330, 16, 128, 128), 1);
        assert_eq!(attention_decode_key_splits(1, 330, 16, 192, 128), 1);
        assert_eq!(attention_parts_bytes(16, 2, 128), 16 * 2 * 130 * 4);
        assert_eq!(attention_parts_bytes(16, 1, 40), 16 * (2 + 64) * 4);
        assert_eq!(
            attention_decode_key_splits(1, ATTENTION_DECODE_SPLIT_MIN_KEYS - 1, 16, 128, 128),
            1
        );
        assert_eq!(
            attention_decode_key_splits(1, ATTENTION_DECODE_SPLIT_MIN_KEYS, 16, 128, 128),
            2
        );
        assert_eq!(ATTENTION_DECODE_SPLIT_MIN_KEYS, 160);
    }

    fn plan_kind(
        rows: usize,
        lk: usize,
        heads: usize,
        kv: usize,
        hd: usize,
        v_hd: Option<usize>,
        kind: MaskKind,
    ) -> Result<AttentionPlan, AttentionRefusal> {
        let f = DType::F32;
        let mut g = Graph::new("attention_band_plan");
        let q = g.input("q", Shape::new(&[1, rows, heads, hd], f));
        let k = g.input("k", Shape::new(&[1, lk, kv, hd], f));
        let v = g.input("v", Shape::new(&[1, lk, kv, v_hd.unwrap_or(hd)], f));
        let node = g.add_node(
            Op::Attention {
                num_heads: heads,
                head_dim: hd,
                v_head_dim: v_hd,
                mask_kind: kind,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q, k, v],
            Shape::new(&[1, rows, heads, v_hd.unwrap_or(hd)], f),
        );
        plan_attention(&g, g.node(node))
    }

    #[test]
    fn the_window_binds_only_once_the_prompt_outgrows_it() {
        // A row keeps the window's keys plus the one being appended, so a prompt of `window + 1` rows
        // is the widest one the window hides nothing from.
        const ROWS: usize = 192;
        for (w, band) in [
            (ROWS - 1, false),
            (ROWS, false),
            (ROWS - 2, true),
            // A window the file leaves open reaches every key and must not overflow the comparison.
            (u32::MAX as usize, false),
        ] {
            let plan = plan_kind(ROWS, ROWS, 8, 8, 64, None, MaskKind::SlidingWindow(w))
                .unwrap_or_else(|r| panic!("{r}"));
            assert_eq!(plan.band, band, "a {w}-key window over {ROWS} keys");
            assert_eq!(
                plan.decompose, !band,
                "the other arrangement serves the rest"
            );
        }
    }

    #[test]
    fn a_windowed_step_is_the_band_kernels_at_the_models_geometries() {
        for (rows, heads, kv, hd) in [
            (8192usize, 4usize, 2usize, 256usize),
            (8192, 4, 1, 512),
            (256, 4, 2, 256),
            (300, 2, 2, 64),
        ] {
            let plan = plan_kind(rows, rows, heads, kv, hd, None, MaskKind::Window(512))
                .unwrap_or_else(|r| panic!("{r}"));
            assert!(plan.band, "rows={rows} hd={hd} must take the band kernel");
            assert!(
                !plan.decompose,
                "rows={rows} hd={hd}: the dense arrangement must not also claim it"
            );
            assert_eq!(plan.mask_kind_id, 5, "the kernel reads kind 5");
            assert_eq!(plan.window, 512, "and the band width with it");
        }
        for w in [8192usize, u32::MAX as usize] {
            let plan = plan_kind(8192, 8192, 4, 1, 512, None, MaskKind::Window(w))
                .unwrap_or_else(|r| panic!("{r}"));
            assert!(plan.band, "w={w} >= seq is the no-band cell");
        }
    }

    fn plan_dense(
        rows: usize,
        heads: usize,
        kv: usize,
        hd: usize,
    ) -> Result<AttentionPlan, AttentionRefusal> {
        let f = DType::F32;
        let mut g = Graph::new("attention_dense_plan");
        let q = g.input("q", Shape::new(&[1, rows, heads, hd], f));
        let k = g.input("k", Shape::new(&[1, rows, kv, hd], f));
        let v = g.input("v", Shape::new(&[1, rows, kv, hd], f));
        let node = g.add_node(
            Op::Attention {
                num_heads: heads,
                head_dim: hd,
                v_head_dim: None,
                mask_kind: MaskKind::None,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q, k, v],
            Shape::new(&[1, rows, heads, hd], f),
        );
        plan_attention(&g, g.node(node))
    }

    #[test]
    fn a_dense_square_step_at_the_encoder_width_takes_the_cooperative_form() {
        let plan = plan_dense(8192, 4, 1, 512).unwrap_or_else(|r| panic!("{r}"));
        assert!(
            plan.dense_coop,
            "the global layers' shape must take the cooperative dense square form"
        );
        assert!(
            plan.band,
            "the band kernel with the band switched off stays the fallback: it is what \
             the step keeps where the adapter cannot build or verify the cooperative \
             form, and it is admitted here for exactly that reason"
        );
        assert!(
            !plan.decompose,
            "and not the f32 many-row arrangement it replaces"
        );
        assert_eq!(plan.mask_kind_id, 0, "the op is still MaskKind::None");
        assert_eq!(
            plan.coop_chunk,
            DENSE_COOP_CHUNK_ROWS.min(plan.seq_q),
            "the score matrix is walked one chunk at a time"
        );
        assert!(
            plan.scratch_bytes() as u64 <= ATTENTION_DECOMPOSE_MAX_SCRATCH_BYTES,
            "an admitted plan fits the reserve it asks for"
        );
        // A square *window* step at the same shape is the band kernel's: kind 5
        // is the one mask the cooperative form does not read, and the sliding
        // layers are that step.
        let mut g = Graph::new("attention_dense_plan_kind5");
        let f = DType::F32;
        let q = g.input("q", Shape::new(&[1, 8192, 4, 512], f));
        let k = g.input("k", Shape::new(&[1, 8192, 1, 512], f));
        let v = g.input("v", Shape::new(&[1, 8192, 1, 512], f));
        let node = g.add_node(
            Op::Attention {
                num_heads: 4,
                head_dim: 512,
                v_head_dim: None,
                mask_kind: MaskKind::Window(512),
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q, k, v],
            Shape::new(&[1, 8192, 4, 512], f),
        );
        let plan = plan_attention(&g, g.node(node)).unwrap_or_else(|r| panic!("{r}"));
        assert!(
            plan.band && !plan.dense_coop,
            "kind 5 keeps the band kernel"
        );
    }

    #[test]
    fn the_cooperative_form_reuses_kt_for_its_output_region() {
        let plan = plan_dense(8192, 4, 1, 512).unwrap_or_else(|r| panic!("{r}"));
        assert!(plan.dense_coop && plan.coop_out_over_kt);
        assert!(
            plan.regions.out <= plan.regions.kt,
            "the output grid only fits over Kᵀ because it is no larger"
        );
        // The booked extent is one chunk of query rows — what the lowering writes
        // per chunk before the next overwrites it — and not the whole sequence: at
        // the encoder's shape a full-sequence booking is four times this.
        assert_eq!(
            plan.regions.out,
            4 * DENSE_COOP_CHUNK_ROWS as u64 * 512,
            "the output region is booked a chunk of rows, not the whole sequence"
        );
        let offsets = plan.scratch_offsets(true);
        assert_eq!(offsets.out, offsets.kt, "the output region starts at Kᵀ's");
        assert!(
            offsets.end as usize <= plan.scratch_bytes(),
            "the bump ends inside the reserve: {} > {}",
            offsets.end,
            plan.scratch_bytes()
        );
        assert!(
            plan.scratch_bytes() as u64 <= ATTENTION_DECOMPOSE_MAX_SCRATCH_BYTES,
            "and the reserve is what the cap admitted"
        );
        let below = plan_dense(1024, 4, 1, 512).unwrap_or_else(|r| panic!("{r}"));
        assert!(!below.dense_coop && !below.coop_out_over_kt);
    }

    #[test]
    fn the_cooperative_dense_square_form_admits_only_whole_wide_tiles() {
        assert_eq!(
            dense_coop_admits(0, 8192, 8192, 512, 512, 1, 4, 1),
            Some(2048)
        );
        assert_eq!(dense_coop_admits(0, 1024, 1024, 512, 512, 1, 4, 1), None);
        assert_eq!(dense_coop_admits(0, 1536, 1536, 64, 64, 1, 64, 64), None);
        assert_eq!(dense_coop_admits(0, 8192, 8192, 500, 512, 1, 4, 1), None);
        assert_eq!(dense_coop_admits(0, 8192, 8192, 512, 500, 1, 4, 1), None);
        assert_eq!(dense_coop_admits(0, 8190, 8190, 512, 512, 1, 4, 1), None);
        assert_eq!(dense_coop_admits(0, 8192, 4096, 512, 512, 1, 4, 1), None);
        assert_eq!(
            dense_coop_admits(BAND_MASK_KIND, 8192, 8192, 512, 512, 1, 4, 1),
            None
        );
        assert_eq!(dense_coop_admits(0, 8192, 8192, 1024, 1024, 1, 4, 1), None);
        assert_eq!(dense_coop_admits(0, 8192, 8192, 512, 512, 2, 4, 1), None);
        assert_eq!(dense_coop_admits(0, 8192, 8192, 512, 512, 1, 4, 3), None);
        assert_eq!(dense_coop_admits(0, 8192, 8192, 512, 512, 1, 4, 0), None);
        assert_eq!(
            dense_coop_admits(0, 2048, 2048, 512, 512, 1, 4, 1),
            Some(2048)
        );
        assert_eq!(
            dense_coop_admits(0, 4096, 4096, 512, 512, 1, 4, 1),
            Some(2048)
        );
    }

    #[test]
    fn a_dense_square_step_below_the_scratch_cap_keeps_the_dense_route() {
        for (rows, heads, kv, hd) in [
            (16usize, 12usize, 12usize, 64usize),
            (186, 12, 12, 64),
            (1024, 4, 4, 256),
        ] {
            let plan = plan_dense(rows, heads, kv, hd).unwrap_or_else(|r| panic!("{r}"));
            assert!(
                !plan.band,
                "rows={rows} hd={hd}: the band kernel must not take a dense step whose \
                 many-row scratch fits"
            );
            assert!(
                plan.decompose,
                "rows={rows} hd={hd}: and the dense arrangement must still serve it"
            );
            assert!(!plan.band_declined, "no refusal to report");
        }
    }

    #[test]
    fn a_dense_square_step_the_band_kernel_refuses_keeps_its_route() {
        let plan = plan_dense(16384, 4, 4, 96).unwrap_or_else(|r| panic!("{r}"));
        assert!(!plan.band, "96-wide heads have no band form");
        assert!(!plan.dense_coop, "nor have they a whole tile width");
        assert!(
            !plan.decompose,
            "and at this length the dense arrangement is past its scratch cap"
        );
        assert!(
            plan.band_declined,
            "the refusal is reported rather than silent"
        );
        let cooperative = plan_dense(8192, 4, 4, 192).unwrap_or_else(|r| panic!("{r}"));
        assert!(
            cooperative.dense_coop,
            "192 is a whole tile width for both cooperative kernels"
        );
        assert!(
            !cooperative.band,
            "and six chunks do not divide either band workgroup width"
        );
        assert!(
            !cooperative.band_declined,
            "a band refusal on a step the cooperative form booked is not a decline"
        );
        let mut g = Graph::new("attention_dense_rect");
        let f = DType::F32;
        let q = g.input("q", Shape::new(&[1, 64, 2, 128], f));
        let k = g.input("k", Shape::new(&[1, 256, 2, 128], f));
        let v = g.input("v", Shape::new(&[1, 256, 2, 128], f));
        let node = g.add_node(
            Op::Attention {
                num_heads: 2,
                head_dim: 128,
                v_head_dim: None,
                mask_kind: MaskKind::None,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: None,
            },
            vec![q, k, v],
            Shape::new(&[1, 64, 2, 128], f),
        );
        let rect = plan_attention(&g, g.node(node)).unwrap_or_else(|r| panic!("{r}"));
        assert!(
            !rect.band && rect.decompose,
            "a rectangular dense step keeps the dense route"
        );
    }

    #[test]
    fn a_band_step_the_kernel_cannot_hold_is_refused_by_name() {
        let cases: Vec<((usize, usize, usize, usize, Option<usize>, usize), &str)> = vec![
            ((1024, 512, 4, 256, None, 512), "seq_q must equal seq_k"),
            (
                (512, 512, 4, 256, Some(64), 512),
                "v_head_dim must equal head_dim",
            ),
            (
                (512, 512, 4, 80, None, 512),
                "multiple of the kernel's 32-wide",
            ),
            (
                (512, 512, 4, 192, None, 512),
                "must split the kernel's workgroup into whole rows",
            ),
            ((512, 512, 4, 32, None, 512), "64-wide floor"),
        ];
        for ((rows, lk, heads, hd, v_hd, kv), want) in cases {
            let err = plan_kind(rows, lk, heads, kv, hd, v_hd, MaskKind::Window(512))
                .err()
                .unwrap_or_else(|| panic!("rows={rows} lk={lk} hd={hd} must be refused"));
            let msg = err.to_string();
            assert!(
                msg.contains("MaskKind::Window"),
                "the refusal names the mask kind: {msg}"
            );
            assert!(msg.contains(want), "rows={rows} lk={lk} hd={hd}: {msg}");
            assert!(msg.contains(&hd.to_string()), "the head width: {msg}");
            assert!(msg.contains(&rows.to_string()), "the row count: {msg}");
            if hd == 192 {
                assert!(
                    msg.contains("head_dim / 32 chunks"),
                    "the chunk count: {msg}"
                );
                assert!(msg.contains("256 threads"), "the floor width: {msg}");
                assert!(
                    msg.contains("512 where the adapter admits the wide form"),
                    "the wide width, named as such rather than by the shapes: {msg}"
                );
                assert!(
                    msg.contains("only 64, 128, 256 and 512 do"),
                    "the widths that split into whole rows: {msg}"
                );
                assert!(
                    !msg.contains("are refused") && !msg.contains("480"),
                    "no enumeration of the refused widths: {msg}"
                );
            }
        }
        let err = band_attention(512, 512, 32, 32, 4, 4, 4)
            .expect_err("a one-chunk head has no reduce to walk");
        assert!(
            err.to_string().contains("64-wide floor"),
            "the one-chunk width: {err}"
        );
        let err = plan_kind(512, 512, 6, 4, 256, None, MaskKind::Window(512))
            .expect_err("6 heads over 4 KV heads is not a GQA group");
        assert!(
            err.to_string().contains("KV-head count"),
            "the group: {err}"
        );
        let empty =
            plan_kind(0, 0, 4, 1, 256, None, MaskKind::Window(512)).expect_err("no keys to walk");
        assert!(
            empty.to_string().contains("no key to attend to"),
            "the empty sequence: {empty}"
        );
    }

    #[test]
    fn the_band_body_expands_to_literals() {
        use crate::kernels::{ATTENTION_BAND_WGSL, bind_band_stage, expand_band_loops};
        let nested = concat!(
            "// @unroll kk\n",
            "{\n",
            "  // @unroll j\n",
            "  a[%j%u] = b[%kk%u * 2u + %j%u];\n",
            "  // @end\n",
            "}\n",
            "// @end\n",
        );
        let out = expand_band_loops(nested, 2, 3);
        assert!(!out.contains('%'), "a marker survived: {out}");
        assert_eq!(out.matches("a[").count(), 6, "2 keys × 3 slots: {out}");
        assert!(
            out.contains("a[2u] = b[1u * 2u + 2u];"),
            "substitution: {out}"
        );
        for stage in ["vec4<f16>", "vec4<f32>"] {
            let bound = bind_band_stage(ATTENTION_BAND_WGSL, stage);
            assert!(
                bound.contains(&format!("array<{stage}, BK * C * SLOTS>")),
                "the tile is declared at the staging width"
            );
            assert!(
                bound.contains(&format!("stage[i] = {stage}(v4);")),
                "and stored at it"
            );
            assert!(!bound.contains("%STAGE%"), "a tile marker survived");
            let out = expand_band_loops(&bound, 8, 8);
            assert!(
                !out.contains("%j%") && !out.contains("%kk%"),
                "a marker survived"
            );
            assert!(out.contains("lid % C"));
            assert!(out.contains("stage[7u * hd4 + 7u * C + c]"));
            assert!(!out.contains("kk * hd4"));
        }
    }

    #[test]
    fn the_band_tile_constants_are_the_shaders_own() {
        use crate::kernels::{
            ATTENTION_BAND_MIN_THREADS, ATTENTION_BAND_WGSL, attention_band_form,
            attention_band_key_block_within, attention_band_rows,
        };
        assert!(
            !ATTENTION_BAND_WGSL.contains("const DPER"),
            "`DPER` is the host's declaration, not the body's: two sources would let the \
             dispatch's grid and the module's workgroup disagree"
        );
        assert!(
            ATTENTION_BAND_WGSL.contains("const SLOTS: u32 = DPER / 4u;"),
            "the body derives its slot count from the host's `DPER`"
        );
        for hd in [64u32, 128, 256, 512] {
            let form = attention_band_form(hd).unwrap_or_else(|| panic!("hd={hd} has no form"));
            let chunks = form.chunks;
            assert!(chunks >= 2, "hd={hd} would build a one-chunk row");
            assert_eq!(attention_band_rows(hd), form.rows);
            assert_eq!(attention_band_rows(hd) * chunks, ATTENTION_BAND_MIN_THREADS);
            for budget in [16u32 * 1024, 32 * 1024] {
                for (stage_bytes, tag) in [(2u32, "f16"), (4, "f32")] {
                    let bk = attention_band_key_block_within(
                        hd,
                        stage_bytes,
                        budget,
                        ATTENTION_BAND_MIN_THREADS,
                    );
                    let stage = (bk * hd * stage_bytes) as usize;
                    let parts = (attention_band_rows(hd) * chunks * bk * 4) as usize;
                    let scores = (attention_band_rows(hd) * bk * 4) as usize;
                    assert!(
                        stage + parts + scores <= budget as usize,
                        "hd={hd} bk={bk} {tag} at {budget} B needs {} B",
                        stage + parts + scores
                    );
                }
            }
        }
        for hd in [32u32, 48, 96, 192, 320, 448] {
            assert!(
                attention_band_form(hd).is_none(),
                "hd={hd} must have no form"
            );
        }
    }

    #[test]
    fn a_malformed_pack_is_refused_rather_than_divided() {
        let pack = |block, head_dim, kv_heads| mahbot_rlx_ir::op::KvPack {
            block,
            head_dim,
            kv_heads,
        };
        let plan = |p: mahbot_rlx_ir::op::KvPack, row: usize| {
            let mut g = Graph::new("packed");
            let q = g.input("q", Shape::new(&[1, 4, 128], DType::F32));
            let k = g.input("k", Shape::new(&[1, 4, row], DType::U8));
            let v = g.input("v", Shape::new(&[1, 4, row], DType::U8));
            let m = g.input("m", Shape::new(&[4], DType::F32));
            let attn =
                g.attention_packed(q, k, v, m, 2, 64, p, Shape::new(&[1, 4, 128], DType::F32));
            plan_attention(&g, g.node(attn))
        };
        let refused = |p, row| {
            plan(p, row)
                .err()
                .map(|r| r.to_string())
                .unwrap_or_default()
        };
        assert!(refused(pack(0, 64, 2), 136).contains("0-element"));
        assert!(refused(pack(32, 64, 0), 136).contains("non-zero"));
        assert!(refused(pack(32, 64, 3), 136).contains("group the pack"));
        assert!(refused(pack(32, 64, 2), 128).contains("row bytes"));
        let mut g = Graph::new("packed_heads_first");
        let q = g.input("q", Shape::new(&[1, 2, 4, 64], DType::F32));
        let k = g.input("k", Shape::new(&[1, 2, 4, 136], DType::U8));
        let v = g.input("v", Shape::new(&[1, 2, 4, 136], DType::U8));
        let m = g.input("m", Shape::new(&[4], DType::F32));
        let attn = g.attention_packed(
            q,
            k,
            v,
            m,
            2,
            64,
            pack(32, 64, 2),
            Shape::new(&[1, 2, 4, 64], DType::F32),
        );
        let err = plan_attention(&g, g.node(attn)).unwrap_err().to_string();
        assert!(err.contains("row-major"), "{err}");
        assert!(
            plan(pack(32, 64, 2), 136).is_ok(),
            "a well-formed packed step plans"
        );
    }

    #[test]
    fn a_packed_bias_step_routes_fused_with_the_masks_query_stride() {
        let pack = mahbot_rlx_ir::op::KvPack {
            block: 32,
            head_dim: 64,
            kv_heads: 2,
        };
        let mut g = Graph::new("packed_bias");
        let q = g.input("q", Shape::new(&[1, 4, 128], DType::F32));
        let k = g.input("k", Shape::new(&[1, 4, 136], DType::U8));
        let v = g.input("v", Shape::new(&[1, 4, 136], DType::U8));
        let m = g.input("m", Shape::new(&[1, 1, 4, 4], DType::F32));
        let attn = g.add_node(
            Op::Attention {
                num_heads: 2,
                head_dim: 64,
                v_head_dim: None,
                mask_kind: MaskKind::Bias,
                score_scale: None,
                attn_logit_softcap: None,
                kv_pack: Some(pack),
            },
            vec![q, k, v, m],
            Shape::new(&[1, 4, 128], DType::F32),
        );
        let plan = plan_attention(&g, g.node(attn)).expect("a packed bias plan");
        assert!(!plan.decompose && !plan.band && !plan.dense_coop);
        assert_eq!((plan.m_b, plan.m_h, plan.m_q, plan.m_k), (0, 0, 4, 1));
    }
}
