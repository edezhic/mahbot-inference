// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Buffer arena for the wgpu backend: one big storage buffer, sub-allocated per node.

use crate::gguf_gpu::dequant_route_defers_host_read;
use mahbot_rlx_compile::memory::MemoryPlan;
use mahbot_rlx_ir::{Graph, NodeId, Op, Shape};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Process-wide reuse of weight buffers across prefill/decode compiles. One entry per **declared
/// sharing scope** ([`set_param_sharing_scope`]), so two models' graphs keep their own allocation
/// instead of thrashing one buffer; scope 0 — no scope declared — keeps a per-layout entry, because
/// such a compile may share the bytes it re-uploads but never skip one, so only an identical layout
/// is safe.
struct SharedWeightBuffers {
    /// Process-unique stamp for this allocation. An arena skips a weight write only while the live
    /// entry for its scope still carries the generation it adopted, so an evicted and re-created entry
    /// can never make a compile skip bytes that are not where it thinks they are.
    generation: u64,
    shards: Vec<wgpu::Buffer>,
    used: Vec<usize>,
    shard_size: usize,
    /// The one offset a parameter of this (name, byte length) is bound to in this scope. A placement is
    /// made once and never moved.
    placements: HashMap<(String, usize), usize>,
    logical_bytes: usize,
    /// Byte offset in the weight buffer → the scope whose compile wrote it. An offset the scope never
    /// wrote is not skippable, which is why the first compile for a scope uploads everything.
    slots: HashMap<usize, u64>,
}

impl SharedWeightBuffers {
    fn new(generation: u64) -> Self {
        Self {
            generation,
            shards: Vec::new(),
            used: Vec::new(),
            shard_size: 0,
            placements: HashMap::new(),
            logical_bytes: 0,
            slots: HashMap::new(),
        }
    }

    fn resident_bytes(&self) -> usize {
        self.shards.iter().map(|b| b.size() as usize).sum()
    }
}

/// How many shared weight allocations are kept, and how many bytes they may hold together: each
/// entry can be a whole body, so counting entries alone would let a handful of them pin several GiB
/// for the life of the process. A further allocation evicts the **oldest** entries —
/// [`SharedWeightBuffers::generation`] order, never the one being allocated for, whose buffers the
/// compile in flight is about to use.
const MAX_SHARED_WEIGHT_SCOPES: usize = 8;
const MAX_SHARED_WEIGHT_BYTES: usize = 3 << 30;

/// Alignment every parked parameter starts at in a physical shard: a storage binding's offset, and
/// therefore the one this planner hands out.
const WEIGHT_WALIGN: usize = 256;

fn weight_align(bytes: usize) -> usize {
    bytes.div_ceil(WEIGHT_WALIGN) * WEIGHT_WALIGN
}

/// One shared allocation per **declared scope**; when no scope is declared the key's second half is
/// the layout fingerprint, because such a compile may share the bytes it re-uploads but never skip
/// one, so only an identical layout is safe to share.
type SharedWeightMap = HashMap<
    (
        u64, /*scope*/
        u64, /*layout fingerprint (unscoped)*/
    ),
    SharedWeightBuffers,
>;

fn shared_weights() -> &'static Mutex<SharedWeightMap> {
    static SHARED_WEIGHTS: OnceLock<Mutex<SharedWeightMap>> = OnceLock::new();
    SHARED_WEIGHTS.get_or_init(|| Mutex::new(HashMap::new()))
}

thread_local! {
    static WEIGHT_SCOPE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

static WEIGHT_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Weight-buffer bytes, and the number of weight writes, this process skipped because a compile for
/// the same scope had already placed them.
static SHARED_WEIGHT_SKIPPED_BYTES: AtomicU64 = AtomicU64::new(0);
static SHARED_WEIGHT_SKIPPED_WRITES: AtomicU64 = AtomicU64::new(0);

pub fn shared_weight_bytes() -> usize {
    shared_weights()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .map(SharedWeightBuffers::resident_bytes)
        .sum()
}

/// The most a load may write into device buffers before a submission is forced. What a load leaves
/// is one piece plus whatever was in flight when the last flush fired, which is the residue the
/// load's settle retires.
pub const UPLOAD_PIECE_BYTES: usize = 16 << 20;

static UPLOAD_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

/// How many runs are on the stack, over every thread. The bound is about loading: a run's own
/// submissions flush what it writes, and one injected between its steps would split a call that has
/// the submission shape it has — so a write made while any run is in progress is neither counted
/// nor flushed.
static RUN_DEPTH: AtomicUsize = AtomicUsize::new(0);

#[must_use = "the guard must live for the body of the run"]
pub(crate) struct RunGuard;

impl RunGuard {
    pub(crate) fn enter() -> Self {
        if RUN_DEPTH.fetch_add(1, Ordering::Relaxed) == 0 {
            UPLOAD_IN_FLIGHT.store(0, Ordering::Relaxed);
        }
        Self
    }
}

impl Drop for RunGuard {
    fn drop(&mut self) {
        RUN_DEPTH.fetch_sub(1, Ordering::Relaxed);
    }
}

fn write_upload(queue: &wgpu::Queue, dst: &wgpu::Buffer, offset: u64, data: &[u8]) {
    for (i, piece) in data.chunks(UPLOAD_PIECE_BYTES).enumerate() {
        if RUN_DEPTH.load(Ordering::Relaxed) == 0 {
            let pending = UPLOAD_IN_FLIGHT.fetch_add(piece.len(), Ordering::Relaxed);
            if pending + piece.len() > UPLOAD_PIECE_BYTES {
                UPLOAD_IN_FLIGHT.store(piece.len(), Ordering::Relaxed);
                crate::backend::note_device_submit();
                queue.submit(std::iter::empty::<wgpu::CommandBuffer>());
            }
        }
        queue.write_buffer(dst, offset + (i * UPLOAD_PIECE_BYTES) as u64, piece);
    }
}

/// Retire the staging a graph's upload leaves on the device. `Queue::submit` maintains
/// non-blockingly, so a submission does not retire its own staging, and the last piece a load
/// writes is never submitted at all.
pub(crate) fn settle_uploads(dev: &crate::device::WgpuDevice) {
    if RUN_DEPTH.load(Ordering::Relaxed) != 0 {
        return;
    }
    UPLOAD_IN_FLIGHT.store(0, Ordering::Relaxed);
    crate::backend::note_device_submit();
    crate::backend::note_device_wait();
    dev.queue.submit(std::iter::empty::<wgpu::CommandBuffer>());
    let _ = dev.device.poll(wgpu::PollType::wait_indefinitely());
}

/// Derive a scope id from a label: FNV-1a, with the low bit set so a label never hashes to 0 (which
/// means "no scope declared"), so one label names one model.
fn scope_from_label(label: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in label.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h | 1
}

pub fn set_param_sharing_scope(label: &str) {
    let scope = if label.is_empty() {
        0
    } else {
        scope_from_label(label)
    };
    WEIGHT_SCOPE.with(|cell| cell.set(scope));
}

/// Drop every shared weight allocation, so a compile after this one uploads the weights it needs
/// and no compile skips a write. A caller that measures what a first compile costs — a cold start —
/// empties this first: an entry left by an earlier compile of the same model would otherwise price
/// the upload at nothing.
pub fn clear_shared_weights() {
    shared_weights()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

pub fn param_sharing_declared() -> bool {
    weight_scope() != 0 && share_weights_enabled()
}

fn weight_scope() -> u64 {
    WEIGHT_SCOPE.with(std::cell::Cell::get)
}

/// Weight-buffer bytes and weight writes this process skipped because a compile for the same
/// [`set_param_sharing_scope`] had already placed them.
pub fn shared_weight_skip_stats() -> (u64, u64) {
    (
        SHARED_WEIGHT_SKIPPED_BYTES.load(Ordering::Relaxed),
        SHARED_WEIGHT_SKIPPED_WRITES.load(Ordering::Relaxed),
    )
}

fn weight_layout_fingerprint(
    weight_cursor: usize,
    named_slots: &[(String, usize, usize)], // (name, nbytes, offset)
) -> u64 {
    let mut fp = weight_cursor as u64;
    for (name, nbytes, off) in named_slots {
        fp = fp.wrapping_mul(0x100000001b3).wrapping_add(*nbytes as u64);
        fp = fp.wrapping_mul(0x100000001b3).wrapping_add(*off as u64);
        for b in name.as_bytes() {
            fp = fp.wrapping_mul(0x100000001b3).wrapping_add(u64::from(*b));
        }
    }
    fp
}

struct WeightAllocation {
    shards: Vec<wgpu::Buffer>,
    shard_size: usize,
    share: Option<((u64, u64), u64)>,
    offsets: HashMap<NodeId, usize>,
}

struct WeightPlacementPlan {
    offsets: Vec<usize>,
    new_shards: Vec<usize>,
    used: Vec<usize>,
    placements: HashMap<(String, usize), usize>,
    shard_size: usize,
}

fn plan_weight_placements(
    entry: &SharedWeightBuffers,
    params: &[(String, usize)],
    shard_cap: usize,
) -> Option<WeightPlacementPlan> {
    debug_assert_eq!(entry.shards.len(), entry.used.len());
    debug_assert!(entry.shards.len() <= 1 || entry.shard_size > 0);
    let mut shard_size = entry.shard_size;
    let mut caps: Vec<usize> = entry.shards.iter().map(|b| b.size() as usize).collect();
    let mut used = entry.used.clone();
    let mut offsets = Vec::with_capacity(params.len());
    let mut new_shards: Vec<usize> = Vec::new();
    let mut placements: HashMap<(String, usize), usize> = HashMap::new();
    let mut remaining = 0usize;
    {
        let mut counted: HashSet<(&str, usize)> = HashSet::new();
        for (name, nbytes) in params {
            if entry.placements.contains_key(&(name.clone(), *nbytes)) {
                continue;
            }
            if counted.insert((name.as_str(), *nbytes)) {
                remaining += weight_align(*nbytes);
            }
        }
    }
    for (name, nbytes) in params {
        let key = (name.clone(), *nbytes);
        if let Some(&off) = entry.placements.get(&key).or_else(|| placements.get(&key)) {
            offsets.push(off);
            continue;
        }
        let mut placed = None;
        for i in 0..caps.len() {
            let start = weight_align(used[i]);
            if shard_size > 0 && start.saturating_add(*nbytes) > shard_size {
                continue;
            }
            if start.saturating_add(*nbytes) <= caps[i] {
                used[i] = start + nbytes;
                placed = Some(i * shard_size + start);
                break;
            }
        }
        let off = match placed {
            Some(off) => off,
            None => {
                let idx = caps.len();
                let size = if idx == 0 {
                    if remaining > shard_cap {
                        return None;
                    }
                    remaining
                } else {
                    if shard_size == 0 {
                        shard_size = weight_align(used[0].max(shard_cap));
                    }
                    if *nbytes > shard_size {
                        return None;
                    }
                    weight_align(remaining.min(shard_size).max(*nbytes))
                };
                if idx + 1 > MAX_SHARDS {
                    return None;
                }
                caps.push(size);
                used.push(*nbytes);
                new_shards.push(size);
                idx * shard_size
            }
        };
        offsets.push(off);
        placements.insert(key, off);
        remaining = remaining.saturating_sub(weight_align(*nbytes));
    }
    Some(WeightPlacementPlan {
        offsets,
        new_shards,
        used,
        placements,
        shard_size,
    })
}

fn evict_to_fit(guard: &mut SharedWeightMap, keep: usize) {
    let mut held: usize = guard
        .values()
        .map(SharedWeightBuffers::resident_bytes)
        .sum();
    if held.saturating_add(keep) <= MAX_SHARED_WEIGHT_BYTES
        && guard.len() < MAX_SHARED_WEIGHT_SCOPES
    {
        return;
    }
    let mut oldest: Vec<((u64, u64), u64, usize)> = guard
        .iter()
        .map(|(k, entry)| (*k, entry.generation, entry.resident_bytes()))
        .collect();
    oldest.sort_by_key(|(_, generation, _)| *generation);
    for (victim, _, bytes) in oldest {
        if held.saturating_add(keep) <= MAX_SHARED_WEIGHT_BYTES
            && guard.len() < MAX_SHARED_WEIGHT_SCOPES
        {
            break;
        }
        guard.remove(&victim);
        held -= bytes;
    }
}

fn bind_shared_weights(
    device: &wgpu::Device,
    scope: u64,
    params: &[(NodeId, usize, usize, String)], // (id, ne, nbytes, name)
    shard_cap: usize,
) -> Option<WeightAllocation> {
    if params.iter().any(|(_, _, _, name)| name.is_empty()) {
        return None;
    }
    let key = (scope, 0u64);
    let mut guard = shared_weights().lock().unwrap_or_else(|e| e.into_inner());
    let existed = guard.contains_key(&key);
    let mut entry = guard.remove(&key).unwrap_or_else(|| {
        SharedWeightBuffers::new(WEIGHT_GENERATION.fetch_add(1, Ordering::Relaxed))
    });
    let shaped: Vec<(String, usize)> = params
        .iter()
        .map(|(_, _, nbytes, name)| (name.clone(), *nbytes))
        .collect();
    let Some(plan) = plan_weight_placements(&entry, &shaped, shard_cap) else {
        if existed {
            guard.insert(key, entry);
        }
        return None;
    };
    // A layout that never compiles again must not hold its weight allocation for the life of the
    // process: past either bound, the oldest entries go first — never the one being allocated for,
    // whose buffers are used just below.
    let grow: usize = plan.new_shards.iter().sum();
    let keep = entry.resident_bytes().saturating_add(grow);
    evict_to_fit(&mut guard, keep);
    let held: usize = guard
        .values()
        .map(SharedWeightBuffers::resident_bytes)
        .sum();
    if held.saturating_add(keep) > MAX_SHARED_WEIGHT_BYTES
        || guard.len() >= MAX_SHARED_WEIGHT_SCOPES
    {
        if existed {
            guard.insert(key, entry);
        }
        return None;
    }
    for size in &plan.new_shards {
        entry
            .shards
            .push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mahbot-rlx-wgpu weight buffer (packed quant)"),
                size: *size as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
    }
    entry.used = plan.used;
    entry.shard_size = plan.shard_size;
    entry.placements.extend(plan.placements);
    let allocation = WeightAllocation {
        shards: entry.shards.clone(),
        shard_size: entry.shard_size,
        share: Some((key, entry.generation)),
        offsets: params
            .iter()
            .zip(plan.offsets)
            .map(|((id, _, _, _), off)| (*id, off))
            .collect(),
    };
    guard.insert(key, entry);
    Some(allocation)
}

/// Give a compile its own weight buffer, exactly as it was allocated before scoped sharing: each
/// candidate takes the next aligned offset while it fits `shard_cap`, and one that does not spills
/// into the activation arena.
fn place_private_weights(
    new_plan: &mut MemoryPlan,
    tail: &mut usize,
    params: &[(NodeId, usize, usize, String)], // (id, ne, nbytes, name)
    weight_offsets: &mut HashMap<NodeId, usize>,
    shard_cap: usize,
) -> usize {
    let mut cursor = 0usize;
    for (id, ne, nbytes, _) in params {
        cursor = weight_align(cursor);
        if cursor.saturating_add(*nbytes) > shard_cap {
            *tail = tail.div_ceil(16) * 16;
            new_plan.assignments.insert(
                *id,
                mahbot_rlx_compile::memory::BufferSlot {
                    offset: *tail,
                    size: *ne * 4,
                },
            );
            *tail += *ne * 4;
            continue;
        }
        weight_offsets.insert(*id, cursor);
        cursor += *nbytes;
    }
    cursor
}

/// Physical shards for a compile that has no shared entry: exactly the geometry
/// [`Arena::from_plan_split`] has always allocated — one whole-addressed shard while the layout
/// fits `shard_cap`, a shard per cap-sized stripe otherwise.
fn create_private_weight_shards(
    device: &wgpu::Device,
    weight_bytes: usize,
    shard_cap: usize,
) -> Vec<wgpu::Buffer> {
    let n_shards = bound_stripes("the parked weight buffer", weight_bytes, shard_cap);
    let mut shards = Vec::with_capacity(n_shards);
    for i in 0..n_shards {
        let begin = i * shard_cap;
        // Ends on a 16-byte multiple: the one-row multiply reads its packed blocks as
        // 16-byte legs, so its weight window is cut on one and a buffer ending
        // mid-group would refuse the cut (`gguf_gpu::gemv_weight_window`).
        let this = (weight_bytes - begin)
            .min(shard_cap)
            .max(16)
            .next_multiple_of(16);
        shards.push(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mahbot-rlx-wgpu weight buffer (packed quant)"),
            size: this as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }));
    }
    shards
}

fn share_weights_enabled() -> bool {
    match mahbot_rlx_ir::env::var("RLX_WGPU_SHARE_WEIGHTS") {
        Some(v) => {
            let t = v.trim();
            !(t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off"))
        }
        None => true,
    }
}

/// Byte end (exclusive) of an f16 shadow write for a slot starting at `f32_byte_offset` with
/// `f32_byte_len` bytes of f32 payload. wgpu requires `queue.write_buffer` sizes to be 4-byte
/// aligned; odd f16 element counts are zero-padded by two bytes in `write_f32`.
fn f16_shadow_write_end(f32_byte_offset: usize, f32_byte_len: usize) -> usize {
    let f16_off = f32_byte_offset / 2;
    let f16_bytes = (f32_byte_len / 4) * 2;
    let padded = (f16_bytes + 3) & !3;
    f16_off + padded
}

/// Bytes of slack the f16 mirror carries past the last planned upload, so a weight window — which
/// starts at a 256-byte-aligned offset and reads a few bytes past the data — still fits a mirror
/// whose last weight ends on the buffer's last byte. Two alignment steps cover both ends of
/// `f16_weight_bind_range`'s rounding.
const F16_MIRROR_WINDOW_SLACK: usize = 2 * 256;

fn f16_shadow_arena_size(plan: &MemoryPlan) -> usize {
    plan.assignments
        .values()
        .map(|a| f16_shadow_write_end(a.offset, a.size))
        .max()
        .unwrap_or(0)
        .max(1)
}

/// Whether this device and geometry admit an f16 mirror at all. This is the guard that refuses one,
/// and a reader cannot widen it, so allocating lazily never becomes a way around the refusal.
fn mirror_admitted(
    features: wgpu::Features,
    max_buf: usize,
    sharded: bool,
    disabled: bool,
) -> bool {
    features.contains(wgpu::Features::SHADER_F16)
        && !disabled
        && max_buf > (2usize << 30)
        && (!sharded
            || mahbot_rlx_ir::env::flag("RLX_WGPU_F16_WEIGHTS")
            || !crate::device::coop_discrete_backend())
}

/// Whether a node at `off` with `len` bytes has its whole f16 image inside a `mirror_bytes`-byte
/// mirror. A weight-buffer offset lives in another byte space, which the mirror is not laid out
/// against, so it never fits.
fn f16_range_fits(off: usize, len: usize, mirror_bytes: usize) -> bool {
    !is_weight_off(off) && (off / 2).saturating_add(len / 2) <= mirror_bytes
}

/// Bytes reserved at the end of every shard for cross-stripe staging copies. Tensors are never
/// placed here; ops that bind a shard can stage outliers into this zone without clobbering live
/// activations.
pub const SHARD_STAGE_RESERVE: usize = 768 * 1024 * 1024;

/// Upper bound on how many stripes one arena may be split into. The lever that makes the striping
/// path testable, `RLX_WGPU_SHARD_CAP_MIB`, can instead ask for thousands: a 4 GiB arena at a 1 MiB
/// cap is 4096 buffers.
pub const MAX_SHARDS: usize = 64;

pub const SMALL_STAGE_RESERVE: usize = 64 * 1024 * 1024;

/// The widest operand the elementwise staging arms will copy — `Compare`, `Where` and `Fma` refuse
/// one past it in `compile/lower.rs` — and therefore the tail a split arena books when it parks a
/// non-packed parameter in the weight buffer. An op that binds the activation arena reaches a
/// parameter in the weight buffer only through a copy into the arena's tail — or into a stripe's
/// reserve, once the arena is striped — so a parameter past this width is kept in the activation
/// arena while the two still fit one bind window, and this floor is booked only by a graph that
/// parks something narrower.
pub(crate) const STAGED_OPERAND_MAX: usize = 64 * 1024 * 1024;

pub fn shard_stage_reserve() -> usize {
    if let Some(raw) = mahbot_rlx_ir::env::var("RLX_WGPU_SHARD_STAGE_MIB") {
        if let Ok(mib) = raw.parse::<usize>() {
            return (mib.max(1) * 1024 * 1024).min(SHARD_STAGE_RESERVE);
        }
    }
    SHARD_STAGE_RESERVE
}

pub(crate) fn shard_cap_for(max_buffer_size: u64) -> u64 {
    max_buffer_size / 256 * 256
}

/// Device shard capacity, honouring `RLX_WGPU_SHARD_CAP_MIB`. The real cap is the adapter's
/// `max_buffer_size` (4 GiB on discrete Vulkan, smaller on Apple).
pub fn effective_shard_cap(device: &wgpu::Device) -> usize {
    let device_cap = shard_cap_for(device.limits().max_buffer_size) as usize;
    if let Some(raw) = mahbot_rlx_ir::env::var("RLX_WGPU_SHARD_CAP_MIB")
        && let Ok(mib) = raw.parse::<usize>()
    {
        let forced = (mib.max(1) * 1024 * 1024 / 256) * 256;
        return forced.min(device_cap).max(256);
    }
    device_cap
}

/// Whether the informational sharding diagnostics should print. `RLX_WGPU_QUIET_SHARD` suppresses
/// only these logs — never the warning that an opt-in striping decision produced a knowingly wrong
/// configuration ([`Arena::refuse_or_warn_about_sharding`]), which is emitted every time, and never
/// [`bound_stripes`], which is a refusal.
fn shard_log() -> bool {
    !mahbot_rlx_ir::env::flag("RLX_WGPU_QUIET_SHARD")
        && (mahbot_rlx_ir::env::flag("RLX_WGPU_DEBUG")
            || mahbot_rlx_ir::env::flag("RLX_WGPU_SHARD_LOG"))
}

fn shard_count(size: usize, cap: usize) -> usize {
    size.div_ceil(cap.max(1))
}

/// Bound the stripe count of a `size`-byte region about to be split at `cap`, and return that
/// count. Past [`MAX_SHARDS`] it refuses loudly instead, naming the region, the count, the cap and
/// the lever that reached it: the geometry that took a host down here does not make the graph fit,
/// it multiplies buffers, bind windows, staging copies and kernel compilations until the machine
/// cannot keep up.
fn bound_stripes(what: &str, size: usize, cap: usize) -> usize {
    let shards = shard_count(size, cap);
    if shards <= MAX_SHARDS {
        return shards;
    }
    let size_mib = size as f64 / (1024.0 * 1024.0);
    let cap_mib = cap as f64 / (1024.0 * 1024.0);
    crate::refuse_capacity(format!(
        "mahbot-rlx-wgpu: REFUSED (pathological stripe geometry): {what} is {size_mib:.1} MiB and would \
         be striped into {shards} buffers of {cap_mib:.2} MiB — over the {MAX_SHARDS}-stripe \
         bound.\n\
         \x20 A cap this small does not make the graph fit; it multiplies buffers, bind windows, \
         staging copies and kernel compilations until the machine cannot keep up.\n\
         \x20 The cap is RLX_WGPU_SHARD_CAP_MIB where that lever set one, and the adapter's own \
         max_buffer_size otherwise: raise or unset the lever if it is the cap, or keep the largest \
         intermediate under it."
    ));
}

/// The allocated-buffer geometry of a logical arena at these caps, with the stripe bound
/// ([`MAX_SHARDS`]) already applied. A virtual bind-stripe geometry is one buffer however many
/// bind-sized windows its size spans, so counting the bind dimension there would refuse a working
/// arena on an adapter whose `max_buffer_size` exceeds 64× its storage-bind limit.
#[derive(Debug, PartialEq, Eq)]
enum ArenaStripes {
    One { shard_size: usize },
    Physical { shards: usize },
}

fn arena_stripes(what: &str, size: usize, shard_cap: usize, bind_shard_cap: usize) -> ArenaStripes {
    if size > shard_cap {
        ArenaStripes::Physical {
            shards: bound_stripes(what, size, shard_cap),
        }
    } else if size > bind_shard_cap {
        ArenaStripes::One {
            shard_size: bind_shard_cap,
        }
    } else {
        ArenaStripes::One { shard_size: 0 }
    }
}

/// Bytes one parameter occupies in the parked weight buffer: packed U8/I8 keep their own byte per
/// element, every other encoding is widened to one f32 lane there. One function, because
/// `from_plan_split` places the parameters and the stageability rule asks about the slot they got.
pub(crate) fn weight_param_bytes(dt: mahbot_rlx_ir::DType, ne: usize) -> usize {
    if matches!(dt, mahbot_rlx_ir::DType::U8 | mahbot_rlx_ir::DType::I8) {
        ne * dt.size_bytes()
    } else {
        ne * 4
    }
}

/// Bytes one slot occupies at `width` bytes an element, rounded up to a word — one for a packed
/// plane, two for a half slot, four for every f32-uniform one. [`NarrowSlots::width`] is where the
/// caller's families turn into that width, and it already folds `crate::unfuse::is_half` in.
fn act_slot_bytes(node: &mahbot_rlx_ir::Node, width: usize) -> usize {
    let ne = node.shape.num_elements().unwrap_or(0).max(1);
    (ne * width).div_ceil(4) * 4
}

/// The bytes a node's slot actually holds — [`act_slot_bytes`], except that a complex tensor keeps
/// every lane (`C64` two words, `C128` four) instead of one, and an empty tensor holds nothing (the
/// planner still gives it a word; this record must not). What `compile` writes as the slot's length
/// and what a scratch claim for a copy of that slot must book, from one expression.
pub(crate) fn actual_slot_bytes(node: &mahbot_rlx_ir::Node, width: usize) -> usize {
    let Some(ne) = node.shape.num_elements() else {
        return 0;
    };
    if ne == 0 {
        0
    } else if node.shape.dtype().is_complex() {
        ne * node.shape.dtype().size_bytes()
    } else {
        act_slot_bytes(node, width)
    }
}

/// The nodes whose slots keep a width narrower than the arena's f32 lane, split by that width: one
/// byte an element in [`NarrowSlots::packed`], two in [`NarrowSlots::half`]. The planner's
/// native-width families are one set, so it is walked once here and divided by dtype — a family says
/// a node keeps its own width, not which width that is: an f32 row fed to a plane is in it too, and
/// stays four bytes, so it lands in neither set.
pub(crate) struct NarrowSlots {
    /// Two bytes an element: a resident plane, the row it appends and every view of either, plus
    /// whatever `unfuse` packed half.
    pub half: HashSet<NodeId>,
    /// One byte an element: the packed plane a `KvPack` row is appended to, every view of it, and
    /// the row itself.
    pub packed: HashSet<NodeId>,
}

impl NarrowSlots {
    /// The element width a node's slot keeps — one byte for a packed plane, two for a half one, four
    /// for every f32-uniform one. A node in both is read as a packed plane: a byte is the narrower
    /// claim, and the sets do not overlap today.
    pub(crate) fn width(&self, id: NodeId) -> usize {
        if self.packed.contains(&id) {
            1
        } else if self.half.contains(&id) {
            2
        } else {
            4
        }
    }
}

pub(crate) fn narrow_nodes(graph: &Graph) -> NarrowSlots {
    let mut slots = NarrowSlots {
        half: HashSet::new(),
        packed: HashSet::new(),
    };
    for id in mahbot_rlx_compile::memory::native_width_nodes(
        graph,
        mahbot_rlx_compile::memory::ArenaWidthPolicy::F32Uniform,
    ) {
        let dt = graph.node(id).shape.dtype();
        if dt == mahbot_rlx_ir::DType::U8 {
            slots.packed.insert(id);
        } else if dt == mahbot_rlx_ir::DType::F16 {
            slots.half.insert(id);
        }
    }
    slots.half.extend(
        graph
            .nodes()
            .iter()
            .filter(|node| crate::unfuse::is_half(node))
            .map(|node| node.id),
    );
    slots
}

fn plan_node_slots(plan: &MemoryPlan) -> HashMap<NodeId, usize> {
    plan.assignments
        .iter()
        .map(|(id, a)| (*id, a.size))
        .collect()
}

/// The node whose bytes `node`'s arena offset falls in — the planner's own view chain
/// (`mahbot_rlx_compile::memory`'s `resolve_view_root`), so the record and the plan cannot disagree
/// about which storage a view lives in. [`mahbot_rlx_compile::memory::is_pure_view`] is that chain
/// without `KvAppend`, which it excludes because the backend must still *write* the appended row.
fn storage_root<'a>(graph: &'a Graph, node: &'a mahbot_rlx_ir::Node) -> &'a mahbot_rlx_ir::Node {
    let mut root = node;
    while mahbot_rlx_compile::memory::is_pure_view(graph, root)
        || matches!(root.op, mahbot_rlx_ir::Op::KvAppend { .. })
    {
        root = graph.node(root.inputs[0]);
    }
    root
}

pub(crate) fn is_parameter_storage(graph: &Graph, id: NodeId) -> bool {
    matches!(
        storage_root(graph, graph.node(id)).op,
        mahbot_rlx_ir::Op::Param { .. }
    )
}

/// The first operand that is a parameter's storage — by the graph — for which `record` has nothing
/// to say, or `None` when it answers for every one of them. The plan-time check asks this of the
/// arena's record, and refuses what it finds: an arena that was never recorded answers `None` for
/// *every* offset, and there an operand would read as an activation and be measured against
/// nothing.
pub(crate) fn first_unrecorded_parameter(
    graph: &Graph,
    record: &HashMap<usize, ParamStorage>,
    operands: &[(NodeId, usize)],
) -> Option<(NodeId, usize)> {
    operands
        .iter()
        .copied()
        .find(|&(id, off)| !record.contains_key(&off) && is_parameter_storage(graph, id))
}

/// What a *parameter's* storage holds from a byte offset on: the bytes a staged read of an operand
/// there has to fit, and the encoding that parameter was declared with, where the record can
/// attribute one to that offset. A caller must know the operand *is* a parameter's storage — the
/// graph at plan time ([`first_unstageable_parameter_operand`]), the carried flag at run time
/// ([`first_unstageable_operand`]) — before asking the record about it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ParamStorage {
    pub bytes: usize,
    /// The declared `DType` of the parameter whose storage the entry bounds, or `None` where the offset
    /// is claimed by two parameters' storages at once. The record is keyed by offset alone, so it
    /// cannot say which of them a read there belongs to, and an entry that cannot attribute an encoding
    /// names none rather than the co-located parameter's.
    pub dtype: Option<mahbot_rlx_ir::DType>,
}

fn param_storage_bounds(
    graph: &Graph,
    offsets: &HashMap<NodeId, usize>,
    weight_offsets: &HashMap<NodeId, usize>,
    plan_slots: &HashMap<NodeId, usize>,
) -> Vec<(usize, ParamStorage)> {
    let storage = |id: NodeId| -> Option<usize> {
        weight_offsets
            .get(&id)
            .map(|w| tag_weight_off(*w))
            .or_else(|| offsets.get(&id).copied())
    };
    let mut bounds: HashMap<usize, ParamStorage> = HashMap::new();
    let mut owners: HashMap<usize, NodeId> = HashMap::new();
    for node in graph.nodes() {
        let root = storage_root(graph, node);
        if !matches!(root.op, mahbot_rlx_ir::Op::Param { .. }) {
            continue;
        }
        let (Some(off), Some(root_off)) = (storage(node.id), storage(root.id)) else {
            continue;
        };
        // What the parameter's storage holds from `off` on: a parked one is sized by the weight buffer's
        // own rule ([`weight_param_bytes`], the function that placed it), one in the activation arena by
        // the plan's slot. No slot on record asks with 0, the safe default: nothing fits a zero-byte slot,
        // so such an operand is refused rather than assumed wide.
        let slot = if is_weight_off(root_off) {
            let ne = root.shape.num_elements().unwrap_or(0).max(1);
            weight_param_bytes(root.shape.dtype(), ne)
        } else {
            plan_slots.get(&root.id).copied().unwrap_or(0)
        };
        let bound = ParamStorage {
            bytes: slot.saturating_sub(off.saturating_sub(root_off)),
            dtype: Some(root.shape.dtype()),
        };
        match bounds.get_mut(&off) {
            Some(b) => {
                if owners.get(&off).is_some_and(|&id| id != root.id) {
                    b.dtype = None;
                }
                if bound.bytes < b.bytes {
                    b.bytes = bound.bytes;
                    if b.dtype.is_some() {
                        b.dtype = bound.dtype;
                    }
                }
            }
            None => {
                owners.insert(off, root.id);
                bounds.insert(off, bound);
            }
        }
    }
    bounds.into_iter().collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unstageable {
    /// `set_param_typed` has no arm for the encoding, so the arena never receives the parameter and
    /// every lane the route reads is unwritten.
    NoUploadArm,
    StoredRaw,
    DeclaredWiderThanALane,
    SlotTooNarrow,
    NoRecord,
}

impl Unstageable {
    /// The clause the refusal prints for it.
    fn sentence(self) -> &'static str {
        match self {
            Self::NoUploadArm => {
                "the typed upload has no arm for this encoding, so the arena never receives it"
            }
            Self::StoredRaw => {
                "the upload stores it raw, at the encoding's own bytes per element, while the \
                 staging reads four bytes per element"
            }
            Self::DeclaredWiderThanALane => {
                "the upload stores one f32 lane per element, while the staging reads the declared \
                 wider element"
            }
            Self::SlotTooNarrow => {
                "the slot it was given is narrower than the four bytes per element the staging \
                 reads"
            }
            Self::NoRecord => {
                "the arena holds no record of where this parameter's storage starts, so its read \
                 cannot be bounded"
            }
        }
    }
}

/// Why the generic host route cannot stage a parameter operand of `dt` with `ne` elements whose
/// storage the arena's record says holds `slot_bytes` from its offset on, or `None` when it can. An
/// operand with no elements is no read at all and is never refused.
pub(crate) fn unstageable_reason(
    dt: mahbot_rlx_ir::DType,
    ne: usize,
    slot_bytes: usize,
) -> Option<Unstageable> {
    use mahbot_rlx_ir::DType::*;
    let read = 4 * (dt.size_bytes().saturating_mul(ne)).div_ceil(4).max(ne);
    if read == 0 {
        return None;
    }
    match dt {
        F32 | I32 | U32 | F16 | Bool => {}
        F64 | I64 => return Some(Unstageable::DeclaredWiderThanALane),
        U8 | I8 | BF16 => return Some(Unstageable::StoredRaw),
        I16 | C64 | C128 => return Some(Unstageable::NoUploadArm),
    }
    (slot_bytes < read).then_some(Unstageable::SlotTooNarrow)
}

/// [`unstageable_reason`]'s dtype half alone, for a caller that has no plan yet — the lowering's
/// peel runs before the planner, so it has no slot to judge. `None` when no dtype arm refuses the
/// storage, i.e. when the widest possible slot would make it readable.
pub(crate) fn unstageable_by_dtype(dt: mahbot_rlx_ir::DType) -> Option<Unstageable> {
    // `usize::MAX` because the width arm is not the question here: a dtype-only verdict never depends
    // on the slot.
    unstageable_reason(dt, 1, usize::MAX)
}

fn unstageable_at(
    record: &HashMap<usize, ParamStorage>,
    off: usize,
    dt: mahbot_rlx_ir::DType,
    ne: usize,
) -> Option<Unstageable> {
    let slot = record.get(&off)?.bytes;
    unstageable_reason(dt, ne, slot)
}

/// The first operand the plan-time route check must judge: the first that is a parameter's storage
/// — or a view of one, by the graph — whose staged read the record cannot bound, or `None` when
/// every such operand fits. The graph is what lets this walk ask the record without a carried
/// verdict: the record is keyed by byte offset alone, so an operand that is neither a parameter nor
/// a view of one — an activation a later plan put on a released slot, say — would otherwise be
/// judged against a bound that is not about it.
pub(crate) fn first_unstageable_parameter_operand(
    graph: &Graph,
    record: &HashMap<usize, ParamStorage>,
    operands: impl IntoIterator<Item = (NodeId, usize, mahbot_rlx_ir::DType, usize)>,
) -> Option<(NodeId, usize, mahbot_rlx_ir::DType, Unstageable)> {
    operands
        .into_iter()
        .filter(|&(id, _, _, _)| is_parameter_storage(graph, id))
        .find_map(|(id, off, dt, ne)| Some((id, off, dt, unstageable_at(record, off, dt, ne)?)))
}

pub(crate) fn first_unstageable_operand<I>(
    record: &HashMap<usize, ParamStorage>,
    param_operands: &[bool],
    operands: I,
) -> Option<(usize, mahbot_rlx_ir::DType, Unstageable)>
where
    I: IntoIterator<Item = (usize, mahbot_rlx_ir::DType, usize)>,
    I::IntoIter: ExactSizeIterator,
{
    let operands = operands.into_iter();
    assert_eq!(
        operands.len(),
        param_operands.len(),
        "one param_operands flag per judged operand"
    );
    operands
        .enumerate()
        .filter(|&(k, _)| param_operands[k])
        .find_map(|(_, (off, dt, ne))| Some((off, dt, unstageable_at(record, off, dt, ne)?)))
}

/// Where an operand's storage lives, for a refusal message.
pub(crate) fn operand_location(off: usize) -> &'static str {
    if is_weight_off(off) {
        "parked in the weight buffer"
    } else {
        "in the activation arena"
    }
}

/// The one refusal for a parameter operand the host route must not stage — [`unstageable_reason`],
/// from the plan-time check and the runtime backstop alike.
pub(crate) fn refuse_unstageable_operand(
    op: mahbot_rlx_ir::OpKind,
    operand: &str,
    dtype: Option<mahbot_rlx_ir::DType>,
    reason: Unstageable,
) -> ! {
    let Some(dtype) = dtype else {
        panic!(
            "mahbot-rlx-wgpu: REFUSED (operand not stageable as f32): {op:?} reads {operand} — {}. Two \
             parameters' storages share this offset, so which encoding bounds the read is not \
             attributable; move the graph to a backend that can address them apart.",
            reason.sentence(),
        );
    };
    let width = dtype.size_bytes();
    panic!(
        "mahbot-rlx-wgpu: REFUSED (operand not stageable as f32): {op:?} reads {operand} ({dtype:?}, \
         {width} {} per element) — {}. Avoid this encoding for the parameter, or move the graph \
         to a backend that can address it.",
        if width == 1 { "byte" } else { "bytes" },
        reason.sentence(),
    );
}

fn snap_plan_to_shards_ex(plan: &mut MemoryPlan, shard_cap: usize, stage_reserve: usize) {
    let usable = shard_cap.saturating_sub(stage_reserve).max(256);
    let mut slot_size: HashMap<usize, usize> = HashMap::new();
    let mut max_end = 0usize;
    for a in plan.assignments.values() {
        let sz = a.size.max(1);
        slot_size
            .entry(a.offset)
            .and_modify(|s| *s = (*s).max(sz))
            .or_insert(sz);
        max_end = max_end.max(a.offset.saturating_add(sz));
    }
    let tail_extra = plan.arena_size.saturating_sub(max_end);

    // Place slots in the order they are first *used*, not in the order the planner happened to lay
    // them out. Ordering by original offset made that likely: a 3.5 MiB graph input assigned a high
    // offset was pushed into stripe 1 while the 864 MiB tensor consuming it sat in stripe 0, purely
    // because of where the planner had put them.
    let mut first_use: HashMap<usize, usize> = HashMap::new();
    for (step, id) in plan.schedule.iter().enumerate() {
        if let Some(a) = plan.assignments.get(id) {
            first_use.entry(a.offset).or_insert(step);
        }
    }
    let unscheduled = plan.schedule.len();
    let mut ordered: Vec<(usize, usize)> = slot_size.into_iter().collect();
    ordered.sort_by_key(|(off, _)| (*first_use.get(off).unwrap_or(&unscheduled), *off));

    let mut remap: HashMap<usize, usize> = HashMap::with_capacity(ordered.len());
    let mut cursor = 0usize;
    for (old_off, size) in ordered {
        if size > shard_cap {
            crate::refuse_capacity(format!(
                "mahbot-rlx-wgpu: tensor slot at byte {old_off} is {size} bytes \
                 ({:.2} GiB) — exceeds a whole buffer ({:.2} GiB shard cap). A \
                 single tensor cannot exceed one buffer; chunk the oversized op \
                 over its output dimension at the graph level.",
                size as f64 / (1u64 << 30) as f64,
                shard_cap as f64 / (1u64 << 30) as f64,
            ));
        }
        cursor = cursor.div_ceil(16) * 16;
        let local = cursor % shard_cap;
        // A slot that fits a whole buffer but not the reserve-trimmed `usable` zone (e.g. this model's ~2
        // GiB stacked 256-expert MoE codes, which is read only via host-delegate COPY, never bound as a
        // >usable storage buffer) gets its OWN dedicated shard: start on a fresh shard boundary so it can
        // use the full buffer, and push the next slot to the following shard.
        if size > usable {
            if local != 0 {
                cursor = cursor.div_ceil(shard_cap) * shard_cap;
            }
            remap.insert(old_off, cursor);
            cursor += size;
            cursor = cursor.div_ceil(shard_cap) * shard_cap;
            continue;
        }
        if local + size > usable {
            cursor = cursor.div_ceil(shard_cap) * shard_cap;
        }
        remap.insert(old_off, cursor);
        cursor += size;
    }

    for a in plan.assignments.values_mut() {
        a.offset = *remap
            .get(&a.offset)
            .expect("mahbot-rlx-wgpu: missing slot remap");
    }

    // Preserve scratch / padding past the last assigned slot. Do **not** open a brand-new empty shard
    // just to host tail bytes — that turned a ~3 GiB KittenTTS wave arena into 2×4 GiB buffers (8 GiB)
    // and is an easy GPU OOM on 8–16 GiB cards.
    cursor = cursor.div_ceil(16) * 16;
    if tail_extra > 0 {
        let local = cursor % shard_cap;
        if local.saturating_add(tail_extra) > shard_cap {
            cursor = cursor.div_ceil(shard_cap) * shard_cap;
        }
        cursor = cursor.saturating_add(tail_extra);
    }
    let local = cursor % shard_cap;
    if local > 0 && local <= usable {
        cursor = cursor.div_ceil(shard_cap) * shard_cap;
    }
    // The round-up belongs here, on the value the buffer is allocated at, not only on the plan handed
    // in: every re-pack below rewrites `arena_size`, and a tail left off a 16-byte multiple ends the
    // last shard mid-group, where the one-row packed multiply's 16-byte weight window refuses to be
    // cut (`gguf_gpu::gemv_weight_window`).
    plan.arena_size = cursor.max(1).next_multiple_of(16);
}

fn snap_plan_to_shards(plan: &mut MemoryPlan, shard_cap: usize) {
    snap_plan_to_shards_ex(plan, shard_cap, shard_stage_reserve());
}

/// The arena's byte width of one element of a slot that is not a half plane: one f32 lane for every
/// real/int/bool dtype, the dtype's own width only for complex. `DType::size_bytes` is therefore the
/// wrong stride for everything but complex — the arena is f32-uniform by default and widens a
/// sub-four-byte dtype on upload, while a plane the graph declares half keeps a 2-byte slot and its
/// width comes from the arena's own record ([`Arena::elem_bytes`]), not from this.
pub(crate) fn arena_elem_bytes(dt: mahbot_rlx_ir::DType) -> usize {
    if dt.is_complex() { dt.size_bytes() } else { 4 }
}

pub(crate) fn kv_row_bytes(arena: &Arena, id: NodeId, shape: &Shape, axis: usize) -> usize {
    let elems: usize = (axis + 1..shape.rank())
        .map(|i| shape.dim(i).unwrap_static())
        .product::<usize>()
        .max(1);
    let bytes = elems * arena.elem_bytes(id);
    assert!(
        bytes.is_multiple_of(4),
        "mahbot-rlx-wgpu: one row of {shape:?} is {bytes} bytes, not a multiple of four — a \
         device copy cannot move it"
    );
    bytes
}

pub(crate) fn kv_row_dst(base: usize, pos: usize, row_bytes: usize) -> usize {
    base + pos * row_bytes
}

pub(crate) fn kv_row_outer(shape: &Shape, axis: usize) -> usize {
    shape.dims()[..axis]
        .iter()
        .map(|d| d.unwrap_static())
        .product::<usize>()
        .max(1)
}

pub(crate) struct F16Mirror {
    /// The planned byte size, `None` when this arena refuses a mirror at all.
    planned: Option<usize>,
    buffer: OnceLock<wgpu::Buffer>,
}

impl F16Mirror {
    fn admitted(size: usize) -> Self {
        Self {
            planned: Some(size),
            buffer: OnceLock::new(),
        }
    }

    /// No mirror: this arena's device, geometry or switches refuse one.
    pub(crate) fn refused() -> Self {
        Self {
            planned: None,
            buffer: OnceLock::new(),
        }
    }

    /// The mirror, materialised now. Every caller of this is a reader; writers go through
    /// [`Self::allocated`], so an upload alone never creates the buffer.
    fn get(&self, device: &wgpu::Device) -> Option<&wgpu::Buffer> {
        let size = self.planned?;
        Some(self.buffer.get_or_init(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mahbot-rlx-wgpu arena f16"),
                size: size as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        }))
    }

    fn allocated(&self) -> Option<&wgpu::Buffer> {
        self.buffer.get()
    }
}

/// One contiguous *logical* arena + per-node byte offsets. Lives for the entire executable graph's
/// lifetime.
pub struct Arena {
    pub buffer: wgpu::Buffer,
    pub extra_shards: Vec<wgpu::Buffer>,
    pub shard_size: usize,
    pub(crate) f16_mirror: F16Mirror,
    /// Optional PACKED-BF16 weight side-buffer (raw bf16 bits, 2 per u32 word). Holds `Op::MatMul`
    /// weight params whose IR dtype is BF16 that would otherwise widen to f32 in `buffer`.
    pub bf16_weight_buffer: Option<wgpu::Buffer>,
    pub bf16_packed_nodes: HashSet<NodeId>,
    /// The nodes whose slot holds two bytes per element — a resident plane and its views. Every
    /// offset this arena hands a uniform is in these units for such a node.
    pub(crate) half: HashSet<NodeId>,
    /// The nodes whose slot holds one byte per element — a packed plane, the row appended to it and
    /// every view of either. Disjoint from `half` by dtype.
    pub(crate) packed: HashSet<NodeId>,
    pub offsets: HashMap<NodeId, usize>,
    pub lens: HashMap<NodeId, usize>,
    pub size: usize,
    pub scratch_off: usize,
    pub scratch_bytes: usize,
    pub weight_buffer: Option<wgpu::Buffer>,
    pub weight_extra_shards: Vec<wgpu::Buffer>,
    pub weight_shard_size: usize,
    pub weight_offsets: HashMap<NodeId, usize>,
    pub weight_share: Option<((u64, u64), u64)>,
    /// Weight-buffer offsets this arena has written itself. A param re-set on the same executable must
    /// land, so an offset in here is never skipped: the scope only speaks for bytes *another* compile
    /// for the same model wrote.
    pub(crate) weight_written: Mutex<HashSet<usize>>,
    pub(crate) plan_slots: HashMap<NodeId, usize>,
    pub(crate) in_place: Option<HashMap<NodeId, NodeId>>,
    pub(crate) param_slots: HashMap<usize, ParamStorage>,
}

pub struct ArenaBindSpec<'a> {
    pub buffer: &'a wgpu::Buffer,
    /// Bind offset into `buffer` (256-byte aligned).
    pub local_base: u64,
    pub size: u64,
    pub rebase: u64,
}

/// Where offsets into [`Arena::weight_buffer`] start, as opposed to the main arena buffer: a
/// weight-buffer offset is `WEIGHT_BUF_TAG + raw`, and every arena offset is below it. On a 32-bit
/// target, where `usize` has 32 bits, it is 3 GiB ([`tag32`]): the arena gets the lower 3 GiB (it
/// used to be split at bit 31, which cut browser arenas to 2 GiB when WebGPU binds 4 GiB, and
/// halved minibatches native training fits) and the weight buffer the top 1 GiB.
#[cfg(target_pointer_width = "64")]
pub const WEIGHT_BUF_TAG: usize = 1usize << 62;
#[cfg(not(target_pointer_width = "64"))]
pub const WEIGHT_BUF_TAG: usize = tag32::BASE as usize;

pub mod tag32 {
    pub const BASE: u32 = 0xC000_0000;
    #[inline]
    pub fn is_weight(off: u32) -> bool {
        off >= BASE
    }
    #[inline]
    pub fn raw(off: u32) -> u32 {
        if off >= BASE { off - BASE } else { off }
    }
    #[inline]
    pub fn tag(w: u32) -> u32 {
        assert!(
            w < u32::MAX - BASE,
            "mahbot-rlx-wgpu: weight-buffer offset {w} past the 1 GiB a 32-bit target addresses"
        );
        BASE + w
    }
}

#[inline]
pub fn is_weight_off(off: usize) -> bool {
    #[cfg(target_pointer_width = "64")]
    return off & WEIGHT_BUF_TAG != 0;
    #[cfg(not(target_pointer_width = "64"))]
    tag32::is_weight(off as u32)
}

#[inline]
pub fn raw_weight_off(off: usize) -> usize {
    #[cfg(target_pointer_width = "64")]
    return off & !WEIGHT_BUF_TAG;
    #[cfg(not(target_pointer_width = "64"))]
    (tag32::raw(off as u32) as usize)
}

#[inline]
pub fn tag_weight_off(w: usize) -> usize {
    #[cfg(target_pointer_width = "64")]
    return w | WEIGHT_BUF_TAG;
    #[cfg(not(target_pointer_width = "64"))]
    (tag32::tag(w as u32) as usize)
}

/// Whether this device runs Expand/Concat/Transpose/Narrow on the *host*. Host structural steps are
/// deferred — their arena write lands at a later flush — so the planner has to keep those slots
/// reserved.
pub fn hosts_structural_ops() -> bool {
    if mahbot_rlx_ir::env::flag("RLX_WGPU_SHARD_GPU") {
        return false;
    }
    mahbot_rlx_ir::env::flag("RLX_WGPU_FORCE_HOST") || crate::device::discrete_hosts_ops()
}

fn note_structural_hosting() {
    mahbot_rlx_compile::memory::set_pin_host_structure(hosts_structural_ops());
}

pub fn plan_f32_uniform(graph: &Graph, align: usize) -> MemoryPlan {
    note_structural_hosting();
    plan_guarded(
        graph,
        align,
        mahbot_rlx_compile::memory::GuardedPlanner::F32Uniform,
    )
}

pub fn plan_native(graph: &Graph, align: usize) -> MemoryPlan {
    note_structural_hosting();
    plan_guarded(
        graph,
        align,
        mahbot_rlx_compile::memory::GuardedPlanner::Native,
    )
}

pub fn plan_hybrid(graph: &Graph, align: usize) -> MemoryPlan {
    note_structural_hosting();
    plan_guarded(
        graph,
        align,
        mahbot_rlx_compile::memory::GuardedPlanner::Hybrid,
    )
}

fn plan_guarded(
    graph: &Graph,
    align: usize,
    planner: mahbot_rlx_compile::memory::GuardedPlanner,
) -> MemoryPlan {
    plan_guarded_with(graph, align, planner, dequant_route_defers_host_read())
}

fn plan_guarded_with(
    graph: &Graph,
    align: usize,
    planner: mahbot_rlx_compile::memory::GuardedPlanner,
    deferred: bool,
) -> MemoryPlan {
    mahbot_rlx_compile::memory::plan_memory_with_dequant_guard(
        graph,
        align,
        planner,
        deferred,
        !in_place_off(),
    )
}

fn in_place_off() -> bool {
    mahbot_rlx_ir::env::flag("RLX_WGPU_NO_INPLACE")
}

/// The activations-only plan a split arena is laid out under: every `Op::Param` left unassigned for
/// [`Arena::from_compact_plan_split`] to place, with the elementwise in-place rule (or the plain
/// layout under `in_place_off`). A half-packed graph is planned at its own widths, with the
/// conservative deferred-host dequant guard: the guarded planner's `Hybrid` allocates the params
/// this split arena must place itself.
pub fn compact_plan(graph: &Graph) -> MemoryPlan {
    note_structural_hosting();
    if crate::unfuse::half_packed() {
        plan_guarded_with(
            graph,
            16,
            mahbot_rlx_compile::memory::GuardedPlanner::HybridNoParams,
            true,
        )
    } else {
        plan_guarded(
            graph,
            16,
            mahbot_rlx_compile::memory::GuardedPlanner::F32UniformNoParams,
        )
    }
}

/// Say why a graph kept its own copy of the weights, once per scope: a daemon that recompiles for
/// every prompt length does not repeat it, and a second model's refusal is not lost. The processor
/// pool's twin is copied rather than shared — the two backends sit in crates with no common home for
/// it — and keys its refusals by scope and kind, since it reports two of them.
fn refused_once(scope: u64, note: impl FnOnce() -> String) {
    static SAID: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
    let mut said = SAID
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if said.contains(&scope) {
        return;
    }
    said.push(scope);
    eprintln!("[mahbot-rlx-wgpu] {}", note());
}

impl Arena {
    /// A flat arena over `plan`, with `scratch_bytes` of tail past its slots. The graph comes in with
    /// the plan because a slot's width is the graph's to declare: [`Self::finish_plan`] records one
    /// byte per element for a packed plane, two for a half one and four for everything else, and an
    /// arena built without that record would record four over a narrower slot.
    pub fn from_plan(
        device: &wgpu::Device,
        graph: &Graph,
        plan: &MemoryPlan,
        scratch_bytes: usize,
    ) -> Self {
        let mut arena = if scratch_bytes == 0 {
            Self::allocate(device, plan)
        } else {
            // Round up to 16 for storage-binding alignment.
            let scratch_aligned = scratch_bytes.div_ceil(16) * 16;
            let mut grown = plan.clone();
            grown.arena_size = plan.arena_size + scratch_aligned;
            let mut arena = Self::allocate(device, &grown);
            arena.scratch_bytes = scratch_aligned;
            arena.scratch_off = arena.size.saturating_sub(scratch_aligned);
            assert!(
                cfg!(target_pointer_width = "64") || arena.size <= WEIGHT_BUF_TAG,
                "mahbot-rlx-wgpu: the scratch zone ends at {:.2} GiB; a 32-bit target addresses \
                 the arena below 3 GiB only (the top 1 GiB of offsets is the weight buffer's)",
                arena.size as f64 / (1u64 << 30) as f64,
            );
            arena
        };
        let narrow = narrow_nodes(graph);
        arena.half = narrow.half;
        arena.packed = narrow.packed;
        arena
    }

    fn refuse_or_warn_about_sharding(logical: usize, shards: usize, cap: usize) {
        if !mahbot_rlx_ir::env::flag("RLX_WGPU_ALLOW_SHARD") {
            crate::refuse_capacity(format!(
                "mahbot-rlx-wgpu: REFUSED (striped activation arena): the arena needs {:.2} GiB and \
                 would be striped across {shards} buffers of {:.2} GiB.\n\
                 \x20 Striped arenas produce WRONG RESULTS on this backend, silently — on \
                 SynthStrip at 192^3 every output voxel was wrong (97.8% of scale) while the \
                 run reported success.\n\
                 \x20 Keep the largest intermediate small enough to avoid striping, use \
                 another backend, or set RLX_WGPU_ALLOW_SHARD=1 to get the old \
                 warn-and-continue behaviour (unsupported — it warns on every use).",
                logical as f64 / (1u64 << 30) as f64,
                cap as f64 / (1u64 << 30) as f64,
            ));
        }
        eprintln!(
            "mahbot-rlx-wgpu warning: the activation arena needs {:.2} GiB and is being striped \
             across {shards} buffers of {:.2} GiB.\n\
             \x20 Sharded arenas have produced WRONG RESULTS on this backend, silently: a \
             3-D convolution stack whose output tensor was 864 MiB came back at correlation \
             0.17 against a reference runtime, while the same graph at 666 MiB — which fits \
             without striping — was exact. Reserve size made no difference.\n\
             \x20 This opt-in (RLX_WGPU_ALLOW_SHARD) is NOT a supported route and cannot be \
             silenced; this warning is emitted on every striping decision.\n\
             \x20 Check any result from this graph against `cpu`, or keep the largest \
             intermediate small enough to avoid striping.",
            logical as f64 / (1u64 << 30) as f64,
            cap as f64 / (1u64 << 30) as f64,
        );
    }

    /// Allocate `plan`'s bytes: one buffer when the plan fits `max_buffer_size`, otherwise the
    /// logical range striped across multiple ≤4 GiB shards ([`Self::extra_shards`]). [`Self::from_plan`]
    /// is the caller, and it is where a slot's width is recorded — this half only allocates.
    fn allocate(device: &wgpu::Device, plan: &MemoryPlan) -> Self {
        // A 32-bit target addresses the arena with the top 1 GiB reserved for weight-tagged
        // offsets, so every byte of every tensor — not just its start — must lie below it.
        if cfg!(not(target_pointer_width = "64")) {
            let top = plan
                .assignments
                .values()
                .map(|s| s.offset + s.size)
                .max()
                .unwrap_or(0);
            assert!(
                top <= WEIGHT_BUF_TAG,
                "mahbot-rlx-wgpu: this {:.2} GiB activation arena places tensors up to {:.2} GiB; \
                 a 32-bit target addresses the arena below 3 GiB only (the top 1 GiB of \
                 offsets is the weight buffer's). Use a smaller batch \
                 (a batch fit stays under it) or the CPU.",
                plan.arena_size as f64 / (1u64 << 30) as f64,
                top as f64 / (1u64 << 30) as f64,
            );
        }
        let max_buf = device.limits().max_buffer_size as usize;
        let max_binding = device.limits().max_storage_buffer_binding_size as usize;
        // 256-byte alignment for storage-buffer bind offsets.
        let shard_cap = effective_shard_cap(device);
        let bind_shard_cap = (max_binding.min(max_buf) / 256) * 256;
        if shard_cap < 256 {
            crate::refuse_capacity("mahbot-rlx-wgpu: max_buffer_size too small".into());
        }
        assert!(
            bind_shard_cap >= 256,
            "mahbot-rlx-wgpu: max_storage_binding too small"
        );

        let mut plan = plan.clone();
        let size_hint = plan.arena_size.max(1);
        if size_hint > shard_cap {
            // Prefer shrinking the per-stripe stage reserve so a compact plan that only slightly exceeds
            // max_buf (act + modest scratch) still lands in one allocation. Full 768 MiB reserves turn ~2 GiB
            // into 2×2 GiB shards and OOM VirtIO/DX12 (~4 GiB total budget).
            let compact = plan.clone();
            let default_reserve = shard_stage_reserve();
            let mut reserve = default_reserve.min(shard_cap / 2);
            let mut best_fit: Option<MemoryPlan> = None;
            let mut best_over: Option<MemoryPlan> = None;
            loop {
                let mut trial = compact.clone();
                snap_plan_to_shards_ex(&mut trial, shard_cap, reserve);
                if trial.arena_size <= shard_cap {
                    if reserve < default_reserve && shard_log() {
                        eprintln!(
                            "[mahbot-rlx-wgpu] physical snap with {:.0} MiB stage reserve \
                             (default {:.0} MiB) → {:.3} GiB arena (fits max_buf)",
                            reserve as f64 / (1024.0 * 1024.0),
                            default_reserve as f64 / (1024.0 * 1024.0),
                            trial.arena_size as f64 / (1u64 << 30) as f64,
                        );
                    }
                    best_fit = Some(trial);
                    break;
                }
                best_over = Some(trial);
                if reserve <= 1024 * 1024 {
                    break;
                }
                reserve = (reserve / 2).max(1024 * 1024);
            }
            if let Some(trial) = best_fit {
                plan = trial;
            } else if let Some(trial) = best_over {
                if trial.arena_size < compact.arena_size.saturating_mul(2) {
                    plan = trial;
                } else {
                    plan = compact;
                    snap_plan_to_shards_ex(&mut plan, shard_cap, 1024 * 1024);
                }
            }
        } else if size_hint > bind_shard_cap {
            let compact = plan.clone();
            let default_reserve = shard_stage_reserve();
            let mut reserve = default_reserve.min(bind_shard_cap / 2);
            loop {
                let mut trial = compact.clone();
                snap_plan_to_shards_ex(&mut trial, bind_shard_cap, reserve);
                if trial.arena_size <= shard_cap || reserve <= 1024 * 1024 {
                    if trial.arena_size <= shard_cap {
                        if reserve < default_reserve && shard_log() {
                            eprintln!(
                                "[mahbot-rlx-wgpu] bind-stripe snap with {:.0} MiB stage reserve \
                                 (default {:.0} MiB) → {:.3} GiB arena (fits max_buf)",
                                reserve as f64 / (1024.0 * 1024.0),
                                default_reserve as f64 / (1024.0 * 1024.0),
                                trial.arena_size as f64 / (1u64 << 30) as f64,
                            );
                        }
                        plan = trial;
                    } else if shard_log() {
                        eprintln!(
                            "[mahbot-rlx-wgpu] bind-stripe snap still {:.3} GiB (> shard_cap) at \
                             {:.0} MiB reserve; keeping compact {:.3} GiB layout",
                            trial.arena_size as f64 / (1u64 << 30) as f64,
                            reserve as f64 / (1024.0 * 1024.0),
                            size_hint as f64 / (1u64 << 30) as f64,
                        );
                        plan = compact;
                    } else {
                        plan = compact;
                    }
                    break;
                }
                reserve = (reserve / 2).max(1024 * 1024);
            }
        }
        let mut size = plan.arena_size.max(1); // wgpu hates zero-sized allocs
        // The one-row packed multiply reads its blocks as 16-byte legs and cuts its weight window on one
        // (`gguf_gpu::gemv_weight_window`), and the arena binds packed weights too whenever a param
        // outgrows one weight shard (`from_plan_split`'s spill). The round-up therefore happens **before**
        // the shard decision below, so that decision sizes the buffer it will allocate: applied after, a
        // plan landing within 15 bytes under the cap would flip to the striped geometry and be refused
        // where one buffer had done.
        size = size.next_multiple_of(16);
        // Bind-stripe snap can still leave size > max_buf when size_hint was already over the cap; re-pack
        // onto physical shard boundaries. Guard: never prefer an inflated multi-shard layout when the
        // compact plan fit in one buffer (handled above).
        if size > shard_cap {
            snap_plan_to_shards(&mut plan, shard_cap);
            size = plan.arena_size.max(1);
        }
        assert!(
            size.is_multiple_of(16),
            "mahbot-rlx-wgpu arena: {size} bytes is not a 16-byte multiple — the one-row packed \
             multiply cuts its weight window on a 16-byte boundary and a buffer ending \
             mid-group refuses the cut"
        );

        let layout = arena_stripes("the activation arena", size, shard_cap, bind_shard_cap);
        let (buffer, extra_shards, shard_size) = match layout {
            ArenaStripes::One { shard_size } => {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("mahbot-rlx-wgpu arena"),
                    size: size as u64,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                if shard_size > 0 && shard_log() {
                    let n = shard_count(size, shard_size);
                    eprintln!(
                        "[mahbot-rlx-wgpu] virtual-sharded arena: physical={:.3} GiB → {n} × {:.3} GiB bind stripes",
                        size as f64 / (1u64 << 30) as f64,
                        shard_size as f64 / (1u64 << 30) as f64,
                    );
                }
                (buffer, Vec::new(), shard_size)
            }
            ArenaStripes::Physical { shards: n_shards } => {
                for (id, a) in &plan.assignments {
                    if a.size > shard_cap {
                        crate::refuse_capacity(format!(
                            "mahbot-rlx-wgpu: node {id:?} slot {} bytes exceeds shard cap {} \
                         (max_buffer_size); shrink max_seq or split the graph",
                            a.size, shard_cap
                        ));
                    }
                    let end = a.offset.saturating_add(a.size.max(1));
                    if a.offset / shard_cap != (end - 1) / shard_cap {
                        panic!(
                            "mahbot-rlx-wgpu: node {id:?} @{}+{} spans a {}-byte shard boundary after snap",
                            a.offset, a.size, shard_cap
                        );
                    }
                }
                Self::refuse_or_warn_about_sharding(size, n_shards, shard_cap);
                if shard_log() {
                    eprintln!(
                        "[mahbot-rlx-wgpu] sharded arena: logical={:.3} GiB → {n_shards} × {:.3} GiB shards",
                        size as f64 / (1u64 << 30) as f64,
                        shard_cap as f64 / (1u64 << 30) as f64,
                    );
                }
                let mut shards = Vec::with_capacity(n_shards);
                for i in 0..n_shards {
                    let begin = i * shard_cap;
                    let this = (size - begin).min(shard_cap).max(256);
                    shards.push(device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("mahbot-rlx-wgpu arena shard"),
                        size: this as u64,
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_SRC
                            | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }));
                }
                let buffer = shards.remove(0);
                (buffer, shards, shard_cap)
            }
        };

        // The f16 mirror: half the byte size since each f32 slot maps to an f16 slot at the same logical
        // element index, capped at one binding window. Planned here and allocated by the first reader
        // ([`F16Mirror`]) — a graph whose selected arms never read it pays nothing for it.
        let admits_f16 = mirror_admitted(
            device.features(),
            max_buf,
            shard_size != 0,
            mahbot_rlx_ir::env::flag("RLX_WGPU_NO_F16_SHADOW"),
        );
        let f16_mirror = if admits_f16 {
            // Never larger than the f16 image of the plan itself. The mirror is addressed by logical offset /
            // 2, so a plan-sized buffer holds every range a binding can legitimately ask for, and
            // `f16_weight_bind_range` clamps whatever a caller asks for to the buffer it actually got.
            let f16_size =
                (f16_shadow_arena_size(&plan) + F16_MIRROR_WINDOW_SLACK).min(max_binding);
            F16Mirror::admitted(f16_size.max(256))
        } else {
            F16Mirror::refused()
        };
        let mut offsets = HashMap::with_capacity(plan.assignments.len());
        let mut lens = HashMap::with_capacity(plan.assignments.len());
        for (id, a) in &plan.assignments {
            offsets.insert(*id, a.offset);
            lens.insert(*id, a.size);
        }
        let plan_slots = plan_node_slots(&plan);
        Self {
            buffer,
            extra_shards,
            shard_size,
            f16_mirror,
            bf16_weight_buffer: None,
            bf16_packed_nodes: HashSet::new(),
            half: HashSet::new(),
            packed: HashSet::new(),
            offsets,
            lens,
            size,
            scratch_off: 0,
            scratch_bytes: 0,
            weight_buffer: None,
            weight_extra_shards: Vec::new(),
            weight_shard_size: 0,
            weight_offsets: HashMap::new(),
            weight_share: None,
            weight_written: Mutex::new(HashSet::new()),
            plan_slots,
            in_place: Some(plan.in_place.clone()),
            param_slots: HashMap::new(),
        }
    }

    pub fn from_plan_split(device: &wgpu::Device, graph: &Graph, scratch_bytes: usize) -> Self {
        Self::from_compact_plan_split(device, graph, compact_plan(graph), scratch_bytes, true)
    }

    /// Build an arena that keeps large params in a SEPARATE `weight_buffer` so the activation arena
    /// stays under wgpu's `max_buffer_size` / bind caps. Qwen3 tied lm_head) do too — otherwise
    /// NVIDIA's ~2 GiB storage bind virtual-shards the act arena and matmul panics.
    pub fn from_compact_plan_split(
        device: &wgpu::Device,
        graph: &Graph,
        mut plan: MemoryPlan,
        scratch_bytes: usize,
        global_share: bool,
    ) -> Self {
        use mahbot_rlx_ir::Op;
        // Every parameter is placed below; one the plan already holds would be placed twice. The call
        // sites hold only because `packed_in_place` implies `flag_split`, so the invariant is checked
        // rather than assumed.
        assert!(
            graph
                .nodes()
                .iter()
                .all(|node| !matches!(&node.op, Op::Param { .. })
                    || plan
                        .assignments
                        .get(&node.id)
                        .is_none_or(|slot| slot.size == 0)),
            "mahbot-rlx-wgpu: `from_compact_plan_split` places every parameter itself; its plan \
             must leave them unassigned (`compact_plan`)"
        );
        let a = 16usize;
        let narrow = narrow_nodes(graph);
        let mut weight_offsets: HashMap<NodeId, usize> = HashMap::new();
        let mut weight_cursor = 0usize;
        let mut tail = plan.arena_size;
        // If activations + all params would exceed the storage bind limit, park every param in the weight
        // buffer so the act arena stays in one bind window. Otherwise NVIDIA virtual-shards (~2 GiB
        // stripes), which disables matmul param-anchor and panics on large F32 lm_heads.
        let max_bind = device.limits().max_storage_buffer_binding_size as usize;
        let bind_cap = (max_bind / 256) * 256;
        let max_buf = device.limits().max_buffer_size as usize;
        let weight_shard_cap = effective_shard_cap(device);
        let mut scratch_aligned = scratch_bytes.div_ceil(16) * 16;
        let mut parked_staging = 0usize;
        let mut param_bytes_est = 0usize;
        for node in graph.nodes() {
            if matches!(&node.op, Op::Param { .. }) {
                let ne = node.shape.num_elements().unwrap_or(0).max(1);
                let dt = node.shape.dtype();
                param_bytes_est = param_bytes_est.saturating_add(weight_param_bytes(dt, ne));
            }
        }
        let fused_params: HashSet<NodeId> = if param_sharing_declared() {
            graph
                .nodes()
                .iter()
                .filter(|node| matches!(&node.op, Op::DequantMatMul { .. }))
                .filter_map(|node| node.inputs.get(1).copied())
                .collect()
        } else {
            HashSet::new()
        };
        let park_for_sharing = !fused_params.is_empty() && param_bytes_est <= weight_shard_cap;
        let park_all_params = mahbot_rlx_ir::env::flag("RLX_WGPU_ALL_PARAMS_WEIGHT")
            || park_for_sharing
            || ((plan.arena_size + param_bytes_est + scratch_aligned) > bind_cap
                && param_bytes_est <= weight_shard_cap)
            || (param_bytes_est <= weight_shard_cap && max_buf <= (2usize << 30));
        let mut park_candidates: Vec<(NodeId, usize, usize, mahbot_rlx_ir::DType, bool, String)> =
            Vec::new();
        for node in graph.nodes() {
            if plan.assignments.contains_key(&node.id) {
                continue;
            }
            if mahbot_rlx_compile::memory::is_pure_view(graph, node)
                || matches!(
                    &node.op,
                    Op::KvAppend { .. } | Op::DynamicUpdateSlice { .. }
                )
            {
                continue;
            }
            let ne = node.shape.num_elements().unwrap_or(0).max(1);
            let dt = node.shape.dtype();
            let is_param = matches!(&node.op, Op::Param { .. });
            let nbytes = weight_param_bytes(dt, ne);
            let name = match &node.op {
                Op::Param { name } => name.clone(),
                _ => String::new(),
            };
            park_candidates.push((node.id, ne, nbytes, dt, is_param, name));
        }
        park_candidates.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.5.cmp(&b.5))
                .then_with(|| a.0.0.cmp(&b.0.0))
        });

        const LARGE_F32_PARAM: usize = 512 * 1024 * 1024;
        let fill_weight_shard = max_buf <= (2usize << 30);
        let mut named_weight_slots: Vec<(String, usize, usize)> = Vec::new();
        let mut weight_candidates: Vec<(NodeId, usize, usize, String)> = Vec::new();
        let scope = weight_scope();
        let shared_scope = param_sharing_declared();
        for (id, ne, nbytes, dt, is_param, name) in park_candidates {
            let packed_quant = matches!(dt, mahbot_rlx_ir::DType::U8 | mahbot_rlx_ir::DType::I8);
            // A parameter past [`STAGED_OPERAND_MAX`] is a dead end in the weight buffer (its doc has the
            // rule), so keep it in the activation arena while the two still fit one bind window — Qwen3-0.6B's
            // 622 MiB tied lm_head beside 1.2 GiB of activations. Judged against the floor rather than the
            // claim this call was handed, so the decision does not flip on what the graph's own ops claim —
            // but not against the post-loop stripe reserve, which can leave a parameter kept here beside a
            // tail hundreds of MiB larger than the one it was judged by.
            let unstageable = !packed_quant && nbytes > STAGED_OPERAND_MAX;
            let act_after = tail.div_ceil(a) * a + nbytes + scratch_aligned.max(STAGED_OPERAND_MAX);
            let keep_in_act = unstageable && act_after <= bind_cap;
            let to_weight = is_param
                && !keep_in_act
                && (packed_quant
                    || nbytes > LARGE_F32_PARAM
                    || (park_all_params && (!park_for_sharing || fused_params.contains(&id)))
                    || fill_weight_shard);
            if to_weight {
                if nbytes > weight_shard_cap {
                    // Fall through to act arena — caller must stage per op.
                    tail = tail.div_ceil(a) * a;
                    plan.assignments.insert(
                        id,
                        mahbot_rlx_compile::memory::BufferSlot {
                            offset: tail,
                            size: ne * 4,
                        },
                    );
                    tail += ne * 4;
                    continue;
                }
                if shared_scope {
                    if !packed_quant {
                        parked_staging = parked_staging.max(nbytes);
                    }
                    weight_candidates.push((id, ne, nbytes, name));
                    continue;
                }
                weight_cursor = weight_align(weight_cursor);
                if weight_cursor.saturating_add(nbytes) > weight_shard_cap {
                    tail = tail.div_ceil(a) * a;
                    plan.assignments.insert(
                        id,
                        mahbot_rlx_compile::memory::BufferSlot {
                            offset: tail,
                            size: ne * 4,
                        },
                    );
                    tail += ne * 4;
                    continue;
                }
                if !packed_quant {
                    parked_staging = parked_staging.max(nbytes);
                }
                named_weight_slots.push((name, nbytes, weight_cursor));
                weight_offsets.insert(id, weight_cursor);
                weight_cursor += nbytes;
            } else {
                tail = tail.div_ceil(a) * a;
                plan.assignments.insert(
                    id,
                    mahbot_rlx_compile::memory::BufferSlot {
                        offset: tail,
                        size: ne * 4,
                    },
                );
                tail += ne * 4;
            }
        }
        // A declared scope binds these parameters to the offsets its entry already holds, appending only
        // the names it has not placed yet — the same tensor name and length is never allocated twice in
        // one scope.
        let mut weight_allocation: Option<WeightAllocation> = None;
        if !weight_candidates.is_empty() {
            let shared = shared_scope
                .then(|| bind_shared_weights(device, scope, &weight_candidates, weight_shard_cap))
                .flatten();
            match shared {
                Some(allocation) => {
                    weight_offsets.extend(allocation.offsets.iter().map(|(id, off)| (*id, *off)));
                    weight_cursor = weight_candidates
                        .iter()
                        .map(|(_, _, nbytes, _)| *nbytes)
                        .sum();
                    weight_allocation = Some(allocation);
                }
                None => {
                    if shared_scope {
                        let bytes: usize = weight_candidates
                            .iter()
                            .map(|(_, _, nbytes, _)| *nbytes)
                            .sum();
                        refused_once(scope, || {
                            format!(
                                "the shared weight pool could not take this graph's {:.1} MiB of \
                                 weights, so the graph keeps its own copy — a second graph of the \
                                 same model holds a second copy too; the pool holds at most {:.0} \
                                 MiB per process and a layout its shards cannot hold stays out as \
                                 well",
                                bytes as f64 / (1 << 20) as f64,
                                MAX_SHARED_WEIGHT_BYTES as f64 / (1 << 20) as f64,
                            )
                        });
                    }
                    weight_cursor = place_private_weights(
                        &mut plan,
                        &mut tail,
                        &weight_candidates,
                        &mut weight_offsets,
                        weight_shard_cap,
                    );
                }
            }
        }
        let aliases = mahbot_rlx_compile::memory::collect_view_aliases(graph);
        let mut pending: Vec<NodeId> = aliases.keys().copied().collect();
        pending.sort_by_key(|id| id.0);
        let mut guard = pending.len() + 2;
        while !pending.is_empty() && guard > 0 {
            guard -= 1;
            let mut next = Vec::new();
            for id in pending {
                if plan.assignments.contains_key(&id) || weight_offsets.contains_key(&id) {
                    continue;
                }
                let Some(&(root, off)) = aliases.get(&id) else {
                    continue;
                };
                if let Some(&w_off) = weight_offsets.get(&root) {
                    weight_offsets.insert(id, w_off + off);
                    continue;
                }
                let Some(root_slot) = plan.assignments.get(&root).cloned() else {
                    next.push(id);
                    continue;
                };
                plan.assignments.insert(
                    id,
                    mahbot_rlx_compile::memory::BufferSlot {
                        offset: root_slot.offset + off,
                        size: act_slot_bytes(graph.node(id), narrow.width(id)),
                    },
                );
            }
            pending = next;
        }
        for node in graph.nodes() {
            if plan.assignments.contains_key(&node.id) || weight_offsets.contains_key(&node.id) {
                continue;
            }
            let bytes = act_slot_bytes(node, narrow.width(node.id));
            tail = tail.div_ceil(a) * a;
            plan.assignments.insert(
                node.id,
                mahbot_rlx_compile::memory::BufferSlot {
                    offset: tail,
                    size: bytes,
                },
            );
            tail += bytes;
        }
        plan.arena_size = tail;
        // The tail this arena needs, sized from the arena it just built: at least the floor a staged
        // operand is refused past ([`STAGED_OPERAND_MAX`]), and the widest parked parameter for one that
        // had to be parked past it. The floor is booked even when every parked parameter is far narrower,
        // because a tail is one bump cursor rather than a slot per operand: an op that stages two operands
        // needs their sum.
        if parked_staging > 0 {
            scratch_aligned = scratch_aligned.max(STAGED_OPERAND_MAX.max(parked_staging));
        }
        if (tail as u64).saturating_add(scratch_aligned as u64) > bind_cap as u64 {
            let full = shard_stage_reserve();
            let reserve = if max_buf <= (2usize << 30)
                && mahbot_rlx_ir::env::var("RLX_WGPU_SHARD_STAGE_MIB").is_none()
            {
                full.min(SMALL_STAGE_RESERVE)
            } else {
                full
            };
            scratch_aligned = scratch_aligned.max(reserve);
        }
        if mahbot_rlx_ir::env::flag("RLX_WGPU_DEBUG") {
            eprintln!(
                "[mahbot-rlx-wgpu split] weight_params={} weight_buf={:.3}GiB act_arena={:.3}GiB all_params={}",
                weight_offsets.len(),
                weight_cursor as f64 / (1u64 << 30) as f64,
                plan.arena_size as f64 / (1u64 << 30) as f64,
                mahbot_rlx_ir::env::flag("RLX_WGPU_ALL_PARAMS_WEIGHT"),
            );
        }
        let mut arena = Self::from_plan(device, graph, &plan, scratch_aligned);
        if let Some(allocation) = weight_allocation {
            arena.weight_buffer = allocation.shards.first().cloned();
            arena.weight_extra_shards = allocation.shards[1..].to_vec();
            arena.weight_shard_size = allocation.shard_size;
            arena.weight_share = allocation.share;
            arena.weight_offsets = weight_offsets;
        } else if weight_cursor > 0 {
            let n_shards =
                bound_stripes("the parked weight buffer", weight_cursor, weight_shard_cap);
            if shard_log() && n_shards > 1 {
                eprintln!(
                    "[mahbot-rlx-wgpu] sharded weight buffer: logical={:.3} GiB → {n_shards} × {:.3} GiB",
                    weight_cursor as f64 / (1u64 << 30) as f64,
                    weight_shard_cap as f64 / (1u64 << 30) as f64,
                );
            }
            named_weight_slots.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
            let fp = weight_layout_fingerprint(weight_cursor, &named_weight_slots);
            let shard_size = if n_shards > 1 { weight_shard_cap } else { 0 };
            // Only an *unscoped* compile shares bytes here: it may re-upload what it binds but can never skip
            // a write, so only an identical layout is safe to share. A scoped compile that reached this point
            // had its entry refuse to grow and keeps its allocation to itself.
            let global_share = global_share && share_weights_enabled();
            let key = (0u64, fp);
            let reused = if scope == 0 && global_share {
                let guard = shared_weights().lock().unwrap_or_else(|e| e.into_inner());
                match guard.get(&key) {
                    Some(shared)
                        if shared.logical_bytes == weight_cursor
                            && shared.shard_size == shard_size
                            && shared.shards.len() == n_shards =>
                    {
                        if shard_log() {
                            eprintln!(
                                "[mahbot-rlx-wgpu] reusing shared weight buffer ({:.3} GiB)",
                                weight_cursor as f64 / (1u64 << 30) as f64,
                            );
                        }
                        Some(shared.shards.clone())
                    }
                    _ => None,
                }
            } else {
                None
            };
            let shards = match reused {
                Some(shards) => shards,
                None => {
                    let shards =
                        create_private_weight_shards(device, weight_cursor, weight_shard_cap);
                    if scope == 0 && global_share {
                        let mut guard = shared_weights().lock().unwrap_or_else(|e| e.into_inner());
                        // A layout that never compiles again must not hold its weight allocation for the life of the
                        // process: past the entry cap or the byte cap, the oldest entries go first.
                        let keep: usize = shards.iter().map(|b| b.size() as usize).sum();
                        evict_to_fit(&mut guard, keep);
                        let generation = WEIGHT_GENERATION.fetch_add(1, Ordering::Relaxed);
                        guard.insert(
                            key,
                            SharedWeightBuffers {
                                generation,
                                shards: shards.clone(),
                                used: vec![0; shards.len()],
                                shard_size,
                                placements: HashMap::new(),
                                logical_bytes: weight_cursor,
                                slots: HashMap::new(),
                            },
                        );
                    }
                    shards
                }
            };
            arena.weight_buffer = shards.first().cloned();
            arena.weight_extra_shards = shards[1..].to_vec();
            arena.weight_shard_size = shard_size;
            arena.weight_offsets = weight_offsets;
        }
        arena.record_param_storage(graph);
        arena
    }

    pub fn has(&self, id: NodeId) -> bool {
        self.offsets.contains_key(&id) || self.weight_offsets.contains_key(&id)
    }

    #[inline]
    pub fn is_sharded(&self) -> bool {
        self.shard_size > 0
    }

    pub fn shard_size_bytes(&self) -> usize {
        self.shard_size.max(1)
    }

    pub fn logical_size(&self) -> usize {
        self.size
    }

    /// Can a kernel that addresses this arena by ABSOLUTE offset be dispatched? The arena is one
    /// logical address space presented to a shader as a single `arena` binding. A kernel that carries
    /// absolute offsets in its uniforms is correct only when the shared bind helpers bind the whole
    /// arena at base 0, and only while every word offset it must carry fits the `u32` its uniform
    /// declares.
    pub fn binds_whole_at_base_zero(&self, max_storage_binding: u64) -> bool {
        !self.is_sharded()
            && (self.size as u64) <= max_storage_binding
            && (self.size / 4) <= u32::MAX as usize
    }

    pub fn shard_of(&self, off: usize) -> Option<usize> {
        (self.is_sharded() && !is_weight_off(off)).then(|| off / self.shard_size)
    }

    pub fn straddles_shards(&self, ids: &[(usize, usize)]) -> Option<Vec<(usize, usize)>> {
        if !self.is_sharded() {
            return None;
        }
        let mut seen: Option<usize> = None;
        for &(off, _len) in ids {
            let Some(shard) = self.shard_of(off) else {
                continue;
            };
            match seen {
                None => seen = Some(shard),
                Some(first) if first != shard => {
                    return Some(ids.to_vec());
                }
                Some(_) => {}
            }
        }
        None
    }

    /// End of the stage reserve that [`Self::shard_stage_off`] starts: the reserve, clamped to the
    /// stripe. A reserve wider than the stripe (the default reserve against a test-lowered
    /// `RLX_WGPU_SHARD_CAP_MIB`, or a large `RLX_WGPU_SHARD_STAGE_MIB`) otherwise "contains" addresses
    /// in later stripes, and a staged copy placed there is outside the bound stripe.
    pub fn shard_stage_end(&self, logical_off: usize) -> usize {
        if !self.is_sharded() {
            return self.scratch_off + self.scratch_bytes;
        }
        let s = self.shard_size;
        let shard_end = ((logical_off / s) * s + s).min(self.size);
        (self.shard_stage_off(logical_off) + shard_stage_reserve()).min(shard_end)
    }

    pub fn shard_stage_off(&self, logical_off: usize) -> usize {
        if !self.is_sharded() {
            return self.scratch_off;
        }
        let s = self.shard_size;
        let shard_idx = logical_off / s;
        let shard_begin = shard_idx * s;
        let shard_end = (shard_begin + s).min(self.size);
        shard_end
            .saturating_sub(shard_stage_reserve())
            .max(shard_begin)
    }
    pub fn copy_within_device_batch(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        staging: &wgpu::Buffer,
        moves: &[(usize, usize, usize)],
    ) {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mahbot-rlx-wgpu row move"),
        });
        let mut any = false;
        for &(src_off, dst_off, bytes) in moves {
            if bytes == 0 {
                continue;
            }
            any = true;
            assert!(
                src_off.is_multiple_of(4) && dst_off.is_multiple_of(4) && bytes.is_multiple_of(4),
                "mahbot-rlx-wgpu: copy_within_device_batch needs 4-byte alignment \
                 (src={src_off} dst={dst_off} bytes={bytes})"
            );
            let mut done = 0usize;
            while done < bytes {
                let (src_buf, src_local) = self.resolve_act(src_off + done);
                let (dst_buf, dst_local) = self.resolve_act(dst_off + done);
                let remaining = bytes - done;
                let chunk = if self.is_sharded() && self.shard_size > 0 {
                    let src_room = self.shard_size - (src_local % self.shard_size.max(1));
                    let dst_room = self.shard_size - (dst_local % self.shard_size.max(1));
                    remaining.min(src_room).min(dst_room)
                } else {
                    remaining
                };
                enc.copy_buffer_to_buffer(src_buf, src_local as u64, staging, 0, chunk as u64);
                enc.copy_buffer_to_buffer(staging, 0, dst_buf, dst_local as u64, chunk as u64);
                done += chunk;
            }
        }
        if !any {
            return;
        }
        crate::backend::note_device_submit();
        queue.submit(std::iter::once(enc.finish()));
    }

    pub fn copy_weight_to_act(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src_tagged: usize,
        dst_off: usize,
        bytes: usize,
    ) {
        if bytes == 0 {
            return;
        }
        assert!(is_weight_off(src_tagged) && !is_weight_off(dst_off));
        assert!(
            raw_weight_off(src_tagged).is_multiple_of(4)
                && dst_off.is_multiple_of(4)
                && bytes.is_multiple_of(4),
            "mahbot-rlx-wgpu: copy_weight_to_act needs 4-byte alignment"
        );
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mahbot-rlx-wgpu weight→arena copy"),
        });
        self.encode_weight_to_act(&mut enc, src_tagged, dst_off, bytes);
        queue.submit(std::iter::once(enc.finish()));
    }

    pub fn encode_weight_to_act(
        &self,
        enc: &mut wgpu::CommandEncoder,
        src_tagged: usize,
        dst_off: usize,
        bytes: usize,
    ) {
        let mut done = 0usize;
        while done < bytes {
            let (src_buf, src_local) = self.resolve_w(src_tagged + done);
            let (dst_buf, dst_local) = self.resolve_act(dst_off + done);
            let mut chunk = bytes - done;
            if self.weight_shard_size > 0 {
                chunk = chunk.min(self.weight_shard_size - src_local % self.weight_shard_size);
            }
            if self.is_sharded() && self.shard_size > 0 {
                chunk = chunk.min(self.shard_size - dst_local % self.shard_size);
            }
            enc.copy_buffer_to_buffer(
                src_buf,
                src_local as u64,
                dst_buf,
                dst_local as u64,
                chunk as u64,
            );
            done += chunk;
        }
    }

    pub fn resolve_act(&self, global_off: usize) -> (&wgpu::Buffer, usize) {
        assert!(
            !is_weight_off(global_off),
            "mahbot-rlx-wgpu: resolve_act called with weight-tagged offset {global_off:#x}"
        );
        assert!(
            global_off < self.size || self.size == 0,
            "mahbot-rlx-wgpu: resolve_act off={global_off} past arena size={}",
            self.size
        );
        if !self.is_sharded() {
            return (&self.buffer, global_off);
        }
        if self.extra_shards.is_empty() {
            return (&self.buffer, global_off);
        }
        let idx = global_off / self.shard_size;
        let local = global_off % self.shard_size;
        if idx == 0 {
            (&self.buffer, local)
        } else {
            (
                self.extra_shards.get(idx - 1).unwrap_or_else(|| {
                    panic!(
                        "mahbot-rlx-wgpu: shard {idx} out of range (off={global_off} size={} \
                             shard_size={} n_extra={})",
                        self.size,
                        self.shard_size,
                        self.extra_shards.len()
                    )
                }),
                local,
            )
        }
    }

    pub fn bind_spec_for_nodes(&self, device: &wgpu::Device, ids: &[NodeId]) -> ArenaBindSpec<'_> {
        const ALIGN: u64 = 256;
        let max_binding = device.limits().max_storage_buffer_binding_size;

        let mut lo: u64 = u64::MAX;
        let mut hi: u64 = 0;
        for &id in ids {
            let off = self.offset(id);
            if is_weight_off(off) {
                continue;
            }
            let len = self.len_of(id) as u64;
            let o = off as u64;
            lo = lo.min(o);
            hi = hi.max(o.saturating_add(len));
        }
        if lo == u64::MAX {
            let size = (self.buffer.size()).min(max_binding).max(256);
            return ArenaBindSpec {
                buffer: &self.buffer,
                local_base: 0,
                size,
                rebase: 0,
            };
        }

        if !self.is_sharded() {
            if (self.size as u64) <= max_binding {
                let size = (self.size as u64).min(self.buffer.size()).max(256);
                return ArenaBindSpec {
                    buffer: &self.buffer,
                    local_base: 0,
                    size,
                    rebase: 0,
                };
            }
            let span = hi.saturating_sub(lo).max(1);
            if span > max_binding {
                crate::refuse_capacity(format!(
                    "mahbot-rlx-wgpu: op needs {span} bytes of arena span (>{max_binding})"
                ));
            }
            let mut base = (lo / ALIGN) * ALIGN;
            let mut size = span.div_ceil(ALIGN) * ALIGN;
            size = size.max(256).min(max_binding);
            if base.saturating_add(size) > self.size as u64 {
                base = (self.size as u64).saturating_sub(size);
                base = (base / ALIGN) * ALIGN;
            }
            return ArenaBindSpec {
                buffer: &self.buffer,
                local_base: base,
                size,
                rebase: base,
            };
        }

        // Sharded: entire window must live in one stripe.
        let s = self.shard_size as u64;
        let shard_lo = lo / s;
        let shard_hi = (hi.saturating_sub(1)) / s;
        if shard_lo != shard_hi {
            let mut details = String::new();
            for &id in ids.iter().take(12) {
                let off = self.offset(id);
                if is_weight_off(off) {
                    continue;
                }
                details.push_str(&format!(" {:?}@{}+{};", id, off, self.len_of(id)));
            }
            panic!(
                "mahbot-rlx-wgpu: op span [{lo},{hi}) crosses shard boundary at {} \
                 (shard_size={s}). nodes:{details}",
                (shard_lo + 1) * s
            );
        }
        let shard_base = shard_lo * s;
        let span = hi.saturating_sub(lo).max(1);
        if span > max_binding {
            crate::refuse_capacity(format!(
                "mahbot-rlx-wgpu: op needs {span} bytes within a shard (>{max_binding})"
            ));
        }
        if self.extra_shards.is_empty() {
            let phys = (self.size as u64)
                .saturating_sub(shard_base)
                .min(s)
                .min(max_binding)
                .max(256);
            return ArenaBindSpec {
                buffer: &self.buffer,
                local_base: shard_base,
                size: phys,
                rebase: shard_base,
            };
        }
        let (buf, _) = self.resolve_act(lo as usize);
        let shard_bytes = buf.size().min(s).min(max_binding).max(256);
        ArenaBindSpec {
            buffer: buf,
            local_base: 0,
            size: shard_bytes,
            rebase: shard_base,
        }
    }

    pub fn offset(&self, id: NodeId) -> usize {
        if let Some(&w) = self.weight_offsets.get(&id) {
            tag_weight_off(w)
        } else {
            *self.offsets.get(&id).unwrap_or_else(|| {
                panic!("mahbot-rlx-wgpu arena: no offset for node {id:?} (not in arena or weight buffer)")
            })
        }
    }
    pub fn resolve_w(&self, tagged: usize) -> (&wgpu::Buffer, usize) {
        if is_weight_off(tagged) {
            let raw = raw_weight_off(tagged);
            let Some(first) = self.weight_buffer.as_ref() else {
                panic!("weight-tagged off without weight_buffer");
            };
            if self.weight_shard_size == 0 {
                return (first, raw);
            }
            let s = self.weight_shard_size;
            let idx = raw / s;
            let local = raw % s;
            if idx == 0 {
                (first, local)
            } else {
                (
                    self.weight_extra_shards.get(idx - 1).unwrap_or_else(|| {
                        panic!(
                            "mahbot-rlx-wgpu: weight off {raw} → shard {idx} missing \
                                 ({} extra shards, shard_size={s})",
                            self.weight_extra_shards.len()
                        )
                    }),
                    local,
                )
            }
        } else {
            self.resolve_act(tagged)
        }
    }
    pub fn len_of(&self, id: NodeId) -> usize {
        self.lens[&id]
    }

    /// `[start, end)` of the bytes `id`'s storage occupies in its buffer: the union of the node's own
    /// slot and the [`storage_root`] it is a view of, which is the extent a reader of `id` at run time
    /// can touch. `None` where either is unplaced (an elided view, which the plan leaves out of
    /// `offsets`) or parked in the weight buffer: those offsets are tagged, a different byte space, so
    /// a caller comparing them with an activation range would get a vacuous answer and must refuse
    /// rather than accept it.
    pub(crate) fn storage_span(&self, graph: &Graph, id: NodeId) -> Option<(u64, u64)> {
        let root = storage_root(graph, graph.node(id));
        let slot = |id: NodeId| -> Option<(u64, u64)> {
            if self.weight_offsets.contains_key(&id) {
                return None;
            }
            let off = *self.offsets.get(&id)? as u64;
            Some((off, off.saturating_add(*self.lens.get(&id)? as u64)))
        };
        let (own, root) = (slot(id)?, slot(root.id)?);
        Some((own.0.min(root.0), own.1.max(root.1)))
    }

    /// The arena's byte width of one element of `id`'s slot: one for a packed plane, two for a half
    /// one, four for every f32-uniform slot. This is the one width fact the run path and the lowering
    /// read — a complex tensor's lanes are counted where its dtype is at hand ([`Self::finish_plan`]),
    /// and it is never half or packed.
    #[must_use]
    pub(crate) fn elem_bytes(&self, id: NodeId) -> usize {
        if self.is_packed(id) {
            1
        } else if self.is_half(id) {
            2
        } else {
            4
        }
    }

    #[must_use]
    pub(crate) fn is_half(&self, id: NodeId) -> bool {
        self.half.contains(&id)
    }

    #[must_use]
    pub(crate) fn is_packed(&self, id: NodeId) -> bool {
        self.packed.contains(&id)
    }

    /// Finish the arena's plan: record every node's actual byte length, then place each KV append's row
    /// on the cache row it is copied to. One entry because the order between the two is a contract, not
    /// a preference: the placement judges a row's length from [`Self::lens`], and both must run on a
    /// plan that is final and before any step bakes a byte offset from [`Self::offsets`] — a placement
    /// after that writes at pre-move offsets.
    pub(crate) fn finish_plan(&mut self, graph: &Graph, max_binding: u64) -> usize {
        for node in graph.nodes() {
            // The width is the arena's own record, which is what makes a packed or half plane's slot
            // its own size; a complex tensor keeps every lane, which that record does not carry.
            let width = if node.shape.dtype().is_complex() {
                arena_elem_bytes(node.shape.dtype())
            } else {
                self.elem_bytes(node.id)
            };
            let actual = node.shape.num_elements().unwrap_or(0) * width;
            self.set_actual_len(node.id, actual);
        }
        let in_place = self
            .in_place
            .take()
            .expect("finish_plan runs once, on an arena laid out from a plan");
        self.place_kv_rows_in_place(graph, max_binding, &in_place)
    }

    /// [`Self::finish_plan`]'s placement half — called only from there. That is only safe because
    /// nothing ordered between the two reads the cache (the refusal below), because `pos` names a row
    /// no reader has read yet — the append is the cache's first reader of it — and because the bytes
    /// written are the copy's own, at the copy's own destination.
    fn place_kv_rows_in_place(
        &mut self,
        graph: &Graph,
        max_binding: u64,
        in_place: &HashMap<NodeId, NodeId>,
    ) -> usize {
        if !self.binds_whole_at_base_zero(max_binding) {
            return 0;
        }
        let aliases = mahbot_rlx_compile::memory::collect_view_aliases(graph);
        let aliased: HashSet<NodeId> = in_place
            .iter()
            .flat_map(|(&member, &root)| [member, root])
            .collect();
        // Every append's destination interval — its storage root, start and span — and every node that
        // reads a cache root: both over the whole graph, before any other term, because an append that
        // keeps its copy writes the same bytes and a reader sees them wherever it stands, so neither is a
        // property of the move alone.
        let mut dests: HashMap<NodeId, (NodeId, usize, usize)> = HashMap::new();
        let mut readers: HashMap<NodeId, Vec<u32>> = HashMap::new();
        for node in graph.nodes() {
            for input in &node.inputs {
                let root = storage_root(graph, graph.node(*input)).id;
                readers.entry(root).or_default().push(node.id.0);
            }
            let Op::KvAppend { axis, pos } = node.op else {
                continue;
            };
            let Some(&base) = self.offsets.get(&node.id) else {
                continue;
            };
            let row_bytes = kv_row_bytes(
                self,
                node.inputs[0],
                &graph.node(node.inputs[0]).shape,
                axis,
            );
            let dst = kv_row_dst(base, pos, row_bytes);
            let root = storage_root(graph, graph.node(node.inputs[0])).id;
            // An append over more than one outer row writes `outer` strided rows, not one, so its interval is
            // that whole span: a second writer of any of them is caught, and the move below is refused for it.
            let shape = &graph.node(node.inputs[0]).shape;
            let outer = kv_row_outer(shape, axis);
            let span = if outer > 1 {
                let stride = shape.dim(axis).unwrap_static() * row_bytes;
                (outer - 1) * stride + row_bytes
            } else {
                row_bytes
            };
            dests.insert(node.id, (root, dst, span));
        }
        let mut wanted: HashMap<NodeId, Option<usize>> = HashMap::new();
        for node in graph.nodes() {
            let Op::KvAppend { axis, .. } = node.op else {
                continue;
            };
            let cache = graph.node(node.inputs[0]);
            // A multi-outer append writes one strided row per outer index, and a producer cannot be moved onto
            // several destinations: it keeps its copies.
            if kv_row_outer(&cache.shape, axis) > 1 {
                continue;
            }
            let cache_root = storage_root(graph, cache);
            let row = storage_root(graph, graph.node(node.inputs[1]));
            // The cache's storage must have no *later* writer. An input, parameter or constant is uploaded
            // once and never rewritten; a computed cache is admitted only when its own step precedes the
            // producer's — node order is step order, because the lowering walks `graph.nodes()` and pushes a
            // node's steps where it stands — so its bytes are already there when the producer writes the row.
            let cache_writer = !matches!(
                cache_root.op,
                Op::Input { .. } | Op::Param { .. } | Op::Constant { .. }
            );
            if cache_writer && cache_root.id.0 > row.id.0 {
                continue;
            }
            if matches!(
                row.op,
                Op::Input { .. } | Op::Param { .. } | Op::Constant { .. }
            ) || cache.id == row.id
                || aliased.contains(&row.id)
            {
                continue;
            }
            // The destination and span the pre-pass computed for this append, so the two passes cannot
            // disagree about either. A miss is a refusal, not a panic.
            let Some(&(_, dst, span)) = dests.get(&node.id) else {
                continue;
            };
            if !self.offsets.contains_key(&row.id) {
                continue;
            }
            let unique = dests
                .values()
                .filter(|(root, lo, rb)| {
                    *root == cache_root.id && *lo < dst + span && dst < lo + rb
                })
                .count()
                == 1;
            let unread = !readers
                .get(&cache_root.id)
                .is_some_and(|ids| ids.iter().any(|id| *id > row.id.0 && *id < node.id.0));
            let Some((cache_lo, cache_hi)) = self.storage_span(graph, node.inputs[0]) else {
                continue;
            };
            if !unique
                || !unread
                || self.lens.get(&row.id).copied() != Some(span)
                || (dst as u64) < cache_lo
                || dst as u64 + span as u64 > cache_hi
            {
                continue;
            }
            match wanted.get_mut(&row.id) {
                Some(slot) => *slot = None,
                None => {
                    wanted.insert(row.id, Some(dst));
                }
            }
        }
        let mut moved = 0;
        for (root, target) in wanted {
            let Some(new_off) = target else { continue };
            for (id, (alias_root, off)) in &aliases {
                if *alias_root == root {
                    self.offsets.insert(*id, new_off + off);
                }
            }
            self.offsets.insert(root, new_off);
            moved += 1;
        }
        moved
    }

    /// The f16 mirror, materialised now. `None` means the arena refused one ([`F16Mirror`] states why
    /// it may); an admitted arena answers `Some` however often it is asked, so a caller asking is a
    /// reader.
    pub(crate) fn f16_mirror(&self, device: &wgpu::Device) -> Option<&wgpu::Buffer> {
        self.f16_mirror.get(device)
    }

    /// Whether this node's f16 mirror range fits inside the mirror this arena plans — read from the
    /// plan, never from whether a reader has materialised the buffer, because `compile::lower` chooses
    /// between the f16 arm and the f32 one on this answer, before any allocation exists to ask.
    pub fn param_fits_f16_mirror(&self, id: NodeId) -> bool {
        let Some(mirror_bytes) = self.f16_mirror.planned else {
            return false;
        };
        f16_range_fits(self.offset(id), self.len_of(id), mirror_bytes)
    }

    /// Override the actual data length (in bytes) for a node — what the node writes, rather than the
    /// alignment-padded slot the plan reserved.
    pub(crate) fn set_actual_len(&mut self, id: NodeId, bytes: usize) {
        self.lens.insert(id, bytes);
    }

    /// Write f32 data into the node's slot, narrowing it when the slot holds halves. An upload never
    /// materialises the mirror: writing it is not reading it. A packed slot is refused: it holds one
    /// code a byte, so an f32 lane written there would land on four elements.
    pub fn write_f32(&self, queue: &wgpu::Queue, id: NodeId, data: &[f32]) {
        let off = self.offset(id);
        // PACKED-BF16 params live ONLY in `bf16_weight_buffer`; do not widen them into the f32 arena slot.
        // Safety net for any f32-path upload (e.g. deferred-graph pending replay) of a packed param.
        if self.bf16_packed_nodes.contains(&id) && !is_weight_off(off) {
            self.write_bf16_packed_at(queue, off, data);
            return;
        }
        assert!(
            !self.is_packed(id),
            "mahbot-rlx-wgpu: node {id:?} is a packed plane — {} f32 values cannot be written into \
             a slot of one byte an element",
            data.len()
        );
        if self.elem_bytes(id) == 2 {
            self.write_bytes_range(queue, off, &f32_to_half_bytes(off, data));
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(data);
        self.write_bytes_range(queue, off, bytes);
        if !is_weight_off(off) {
            self.write_f16_shadow_at(queue, off, data);
        }
    }

    #[inline]
    pub fn is_bf16_packed(&self, id: NodeId) -> bool {
        self.bf16_packed_nodes.contains(&id)
    }

    pub fn bf16_weight_buffer_bytes(&self) -> Option<u64> {
        self.bf16_weight_buffer.as_ref().map(|b| b.size())
    }

    /// Record, per byte offset, what a *parameter's* storage holds from there on: the bytes
    /// [`Self::param_storage_at`] answers with — what the host route's staged read of an operand there
    /// has to fit — and the encoding it names for that operand. `from_plan_split` and
    /// `compile_static_inner` both call it on the arena they just built.
    pub(crate) fn record_param_storage(&mut self, graph: &Graph) {
        self.param_slots.extend(param_storage_bounds(
            graph,
            &self.offsets,
            &self.weight_offsets,
            &self.plan_slots,
        ));
    }

    /// What a *parameter's* storage holds from `off` on — its bytes, and the encoding that parameter
    /// was declared with — or `None` when the record names no parameter's storage starting there.
    /// `None` is not "this is an activation": the record is keyed by byte offset alone, so it answers
    /// about a parameter's storage only where the caller already knows the operand is one
    /// ([`first_unstageable_parameter_operand`] holds the graph that says so;
    pub(crate) fn param_storage_at(&self, off: usize) -> Option<ParamStorage> {
        self.param_slots.get(&off).copied()
    }

    pub fn register_bf16_packed(&mut self, device: &wgpu::Device, id: NodeId) {
        if self.bf16_weight_buffer.is_none() {
            let bytes = self.size.max(256);
            self.bf16_weight_buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mahbot-rlx-wgpu arena bf16 packed weights"),
                size: bytes as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        self.bf16_packed_nodes.insert(id);
    }

    pub fn bf16_packed_eligible(&self, device: &wgpu::Device, id: NodeId) -> bool {
        if self.is_sharded() {
            return false;
        }
        let Some(&off) = self.offsets.get(&id) else {
            return false;
        };
        if is_weight_off(off) {
            return false;
        }
        let max_binding = device.limits().max_storage_buffer_binding_size as usize;
        // Whole packed buffer is bound at offset 0 (global bf16 indexing), so it must fit one binding.
        self.size.max(256) <= max_binding
    }

    pub fn write_bf16_packed(&self, queue: &wgpu::Queue, id: NodeId, data: &[u8]) {
        let off = self.offset(id);
        if is_weight_off(off) {
            return;
        }
        self.write_bf16_packed_bytes_at(queue, off, data);
    }

    fn write_bf16_packed_at(&self, queue: &wgpu::Queue, off: usize, data: &[f32]) {
        let mut bytes: Vec<u8> = Vec::with_capacity(data.len() * 2);
        for &v in data {
            bytes.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
        self.write_bf16_packed_bytes_at(queue, off, &bytes);
    }

    /// Write a raw bf16 byte stream into the packed side-buffer at the param's arena byte offset `off`.
    /// A per-compile buffer, never the shared weight buffer, so the weight sharing check does not apply
    /// here: these bytes are re-uploaded on every compile.
    fn write_bf16_packed_bytes_at(&self, queue: &wgpu::Queue, off: usize, data: &[u8]) {
        let Some(buf) = &self.bf16_weight_buffer else {
            return;
        };
        let packed_off = off;
        let mut owned;
        let bytes: &[u8] = if data.len().is_multiple_of(4) {
            data
        } else {
            owned = data.to_vec();
            owned.resize(data.len().div_ceil(4) * 4, 0);
            &owned
        };
        if packed_off.saturating_add(bytes.len()) > buf.size() as usize {
            return;
        }
        write_upload(queue, buf, packed_off as u64, bytes);
    }

    /// Downcast host f32 data into the f16 mirror at `off` — only when a reader has already
    /// materialised it, because an upload is not a read. Skipping an unmaterialised mirror is correct
    /// only because every reader asks during compile, before any `write_f32` upload: a mirror
    /// materialised later would hold every *later* write and none of the earlier ones.
    fn write_f16_shadow_at(&self, queue: &wgpu::Queue, off: usize, data: &[f32]) {
        if let Some(f16_buf) = self.f16_mirror.allocated() {
            let f16_off = off / 2;
            let mut f16_data: Vec<half::f16> =
                data.iter().map(|&v| half::f16::from_f32(v)).collect();
            if !f16_data.len().is_multiple_of(2) {
                f16_data.push(half::f16::from_f32(0.0));
            }
            let f16_byte_len = f16_data.len() * 2;
            if f16_off.saturating_add(f16_byte_len) > f16_buf.size() as usize {
                return;
            }
            let f16_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(f16_data.as_ptr() as *const u8, f16_byte_len) };
            write_upload(queue, f16_buf, f16_off as u64, f16_bytes);
        }
    }

    pub fn read_f32(&self, device: &wgpu::Device, queue: &wgpu::Queue, id: NodeId) -> Vec<f32> {
        self.read_f32_with_staging(device, queue, id, &mut None)
    }

    pub fn read_f32_with_staging(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: NodeId,
        staging: &mut Option<ReadbackStaging>,
    ) -> Vec<f32> {
        read_f32_pooled(self, device, queue, id, staging)
    }

    pub fn read_bytes_range(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        byte_off: usize,
        len: usize,
    ) -> Vec<u8> {
        if len == 0 {
            return Vec::new();
        }
        // Weight buffer is contiguous per-shard — never use act-stripe splits.
        if is_weight_off(byte_off) {
            let raw = raw_weight_off(byte_off);
            let ws = self.weight_shard_size;
            if ws == 0 || (raw / ws) == ((raw + len - 1) / ws) {
                let (src, local) = self.resolve_w(byte_off);
                let staging = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("mahbot-rlx-wgpu readback bytes"),
                    size: len as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("mahbot-rlx-wgpu readback bytes enc"),
                });
                enc.copy_buffer_to_buffer(src, local as u64, &staging, 0, len as u64);
                crate::backend::note_device_submit();
                queue.submit(std::iter::once(enc.finish()));

                let slice = staging.slice(..);
                let (sender, receiver) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = sender.send(r);
                });
                crate::backend::note_device_wait();
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                receiver.recv().unwrap().unwrap();

                let view = slice.get_mapped_range().expect("buffer slice mapped");
                let out = view.to_vec();
                drop(view);
                staging.unmap();
                return out;
            }
            let mut out = vec![0u8; len];
            let mut done = 0usize;
            while done < len {
                let g = raw + done;
                let room = ws - (g % ws);
                let n = (len - done).min(room);
                let piece = self.read_bytes_range(device, queue, byte_off + done, n);
                out[done..done + n].copy_from_slice(&piece);
                done += n;
            }
            return out;
        }
        if !self.is_sharded()
            || (byte_off / self.shard_size) == ((byte_off + len - 1) / self.shard_size)
        {
            let (src, local) = self.resolve_w(byte_off);
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mahbot-rlx-wgpu readback bytes"),
                size: len as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mahbot-rlx-wgpu readback bytes enc"),
            });
            enc.copy_buffer_to_buffer(src, local as u64, &staging, 0, len as u64);
            crate::backend::note_device_submit();
            queue.submit(std::iter::once(enc.finish()));

            let slice = staging.slice(..);
            let (sender, receiver) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = sender.send(r);
            });
            crate::backend::note_device_wait();
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            receiver.recv().unwrap().unwrap();

            let view = slice.get_mapped_range().expect("buffer slice mapped");
            let out = view.to_vec();
            drop(view);
            staging.unmap();
            return out;
        }
        let mut out = vec![0u8; len];
        let mut done = 0usize;
        while done < len {
            let g = byte_off + done;
            let room = self.shard_size - (g % self.shard_size);
            let n = (len - done).min(room);
            let piece = self.read_bytes_range(device, queue, g, n);
            out[done..done + n].copy_from_slice(&piece);
            done += n;
        }
        out
    }

    pub(crate) fn weight_write_resident(&self, byte_off: usize) -> bool {
        let Some((key, generation)) = self.weight_share else {
            return false;
        };
        let scope = key.0;
        debug_assert!(
            is_weight_off(byte_off),
            "the sharing check is asked only about weight-buffer writes"
        );
        let raw = raw_weight_off(byte_off);
        if self
            .weight_written
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&raw)
        {
            return false;
        }
        let guard = shared_weights().lock().unwrap_or_else(|e| e.into_inner());
        guard.get(&key).is_some_and(|shared| {
            shared.generation == generation && shared.slots.get(&raw) == Some(&scope)
        })
    }

    fn skip_weight_write(&self, byte_off: usize, len: usize) -> bool {
        let resident = self.weight_write_resident(byte_off);
        if resident {
            SHARED_WEIGHT_SKIPPED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
            SHARED_WEIGHT_SKIPPED_WRITES.fetch_add(1, Ordering::Relaxed);
        }
        resident
    }

    fn record_weight_write(&self, byte_off: usize) {
        let Some((key, generation)) = self.weight_share else {
            return;
        };
        let scope = key.0;
        let raw = raw_weight_off(byte_off);
        self.weight_written
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(raw);
        let mut guard = shared_weights().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(shared) = guard.get_mut(&key)
            && shared.generation == generation
        {
            shared.slots.insert(raw, scope);
        }
    }

    /// Write raw bytes into the arena at `byte_off`. Chunks large payloads (Metal `queue.write_buffer`
    /// can truncate above ~64 MiB) and splits at shard boundaries so a single call never writes past
    /// the end of a physical stripe.
    pub fn write_bytes_range(&self, queue: &wgpu::Queue, byte_off: usize, data: &[u8]) {
        self.write_bytes_recording(queue, byte_off, data, Some(byte_off));
    }

    /// [`Self::write_bytes_range`], with the scope's claim made for `record` — the offset the shared
    /// pool keys the parameter by — instead of the write's own start. What a caller writing one piece
    /// of a parameter it does not hold whole passes, with `Some(base)` only on the piece that completes
    /// it: "resident" means the parameter is whole, so a compile that fails between two pieces must
    /// leave the next one writing them all, not multiplying over the ones that never landed.
    pub(crate) fn write_bytes_recording(
        &self,
        queue: &wgpu::Queue,
        byte_off: usize,
        data: &[u8],
        record: Option<usize>,
    ) {
        if data.is_empty() {
            return;
        }
        const CHUNK: usize = 64 * 1024 * 1024;
        // Weight-buffer uploads must not use act-shard boundary math — the WEIGHT_BUF_TAG base would make
        // `% shard_size` nonsense and truncate.
        let weight = is_weight_off(byte_off);
        if weight && self.skip_weight_write(byte_off, data.len()) {
            return;
        }
        let mut off = 0usize;
        while off < data.len() {
            let mut n = (data.len() - off).min(CHUNK);
            if weight && self.weight_shard_size > 0 {
                let g = raw_weight_off(byte_off) + off;
                let room = self.weight_shard_size - (g % self.weight_shard_size);
                n = n.min(room);
            } else if !weight && self.is_sharded() {
                let g = byte_off + off;
                let room = self.shard_size - (g % self.shard_size);
                n = n.min(room);
            }
            // Non-final `write_buffer` sizes must be multiples of 4.
            if off + n < data.len() {
                n &= !3;
            }
            if n == 0 {
                n = (data.len() - off).min(4);
                if weight && self.weight_shard_size > 0 {
                    let g = raw_weight_off(byte_off) + off;
                    n = n.min(self.weight_shard_size - (g % self.weight_shard_size));
                } else if !weight && self.is_sharded() {
                    let g = byte_off + off;
                    n = n.min(self.shard_size - (g % self.shard_size));
                }
            }
            if n == 0 {
                break;
            }
            let (buf, local) = self.resolve_w(byte_off + off);
            let piece = &data[off..off + n];
            if n.is_multiple_of(4) {
                write_upload(queue, buf, local as u64, piece);
            } else {
                // `write_buffer` sizes must be multiples of 4 (a packed Q6_K tensor of one block is 210 bytes).
                // Slots start 4-aligned, so the bytes up to the next multiple are this slot's own padding:
                // zero-fill them.
                let mut tail = piece.to_vec();
                tail.resize(n.next_multiple_of(4), 0);
                write_upload(queue, buf, local as u64, &tail);
            }
            off += n;
        }
        if let Some(at) = record.filter(|&at| is_weight_off(at)) {
            self.record_weight_write(at);
        }
    }
}

pub struct ReadbackStaging {
    buffer: wgpu::Buffer,
    capacity: usize,
}

pub struct TinyReadbackStaging {
    buffer: wgpu::Buffer,
}

impl TinyReadbackStaging {
    const CAPACITY: u64 = 256;

    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mahbot-rlx-wgpu tiny readback"),
                size: Self::CAPACITY,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
        }
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }
}

pub fn use_tiny_readback(layout: &ReadbackLayout, num_outputs: usize) -> bool {
    // The tiny path decodes its whole staging as f32 words, so a half slot never takes it.
    num_outputs == 1 && layout.total_bytes <= 16 && layout.widths.first() == Some(&4)
}

pub fn decode_tiny_mapped_f32(staging: &wgpu::Buffer, len: usize) -> Vec<f32> {
    let len = len.max(4);
    let slice = staging.slice(..len as u64);
    let view = slice.get_mapped_range().expect("buffer slice mapped");
    let out = bytemuck::cast_slice::<u8, f32>(&view[..len]).to_vec();
    drop(view);
    staging.unmap();
    out
}

pub fn read_tiny_f32_after_submit(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    len: usize,
) -> Vec<f32> {
    let len = len.max(4);
    let slice = staging.slice(..len as u64);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = sender.send(r);
    });
    crate::backend::note_device_wait();
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    receiver.recv().unwrap().unwrap();
    decode_tiny_mapped_f32(staging, len)
}

impl ReadbackStaging {
    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    fn ensure(&mut self, device: &wgpu::Device, min_bytes: usize) {
        let need = min_bytes.max(256);
        if self.capacity >= need {
            return;
        }
        let cap = need.next_power_of_two().max(256);
        self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mahbot-rlx-wgpu readback staging"),
            size: cap as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.capacity = cap;
    }

    pub fn prepare(device: &wgpu::Device, staging: &mut Option<Self>, min_bytes: usize) {
        match staging {
            Some(s) => s.ensure(device, min_bytes),
            None => {
                let cap = min_bytes.max(256).next_power_of_two();
                *staging = Some(Self {
                    buffer: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("mahbot-rlx-wgpu readback staging"),
                        size: cap as u64,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    }),
                    capacity: cap,
                });
            }
        }
    }
}

fn align4(n: usize) -> usize {
    (n + 3) & !3
}

/// A region `copy_buffer_to_buffer` can move: `COPY_BUFFER_ALIGNMENT` is four bytes and a half
/// region is two bytes an element, so its start and its length must both be whole words. The write
/// side ([`f32_to_half_bytes`]) refuses the same two by the same rule.
fn half_region_is_whole_words(off: usize, len: usize, width: usize) {
    assert!(
        width != 2 || (off.is_multiple_of(4) && len.is_multiple_of(4)),
        "mahbot-rlx-wgpu: a half region of {len} bytes at arena byte {off} is not a 4-byte \
         multiple — `copy_buffer_to_buffer` moves whole words, so a half region is read two \
         elements at a time"
    );
}

#[derive(Debug, Clone)]
pub struct ReadbackLayout {
    pub regions: Vec<(usize, usize)>,
    /// Each region's element width in the arena: four for an f32 word, two for a half plane, whose
    /// bytes widen on the way out so every readback answers f32. A packed plane's one byte an element
    /// is neither, and [`decode_regions`] refuses it rather than read codes as words.
    pub widths: Vec<usize>,
    pub total_bytes: usize,
}

impl ReadbackLayout {
    pub fn for_nodes(arena: &Arena, ids: &[NodeId]) -> Self {
        if ids.is_empty() {
            return Self {
                regions: Vec::new(),
                widths: Vec::new(),
                total_bytes: 0,
            };
        }
        if ids.len() == 1 {
            let len = arena.len_of(ids[0]);
            let width = arena.elem_bytes(ids[0]);
            half_region_is_whole_words(arena.offset(ids[0]), len, width);
            return Self {
                regions: vec![(0, len)],
                widths: vec![width],
                total_bytes: len,
            };
        }
        let mut regions = Vec::with_capacity(ids.len());
        let mut widths = Vec::with_capacity(ids.len());
        let mut total = 0usize;
        for &id in ids {
            let len = arena.len_of(id);
            let width = arena.elem_bytes(id);
            half_region_is_whole_words(arena.offset(id), len, width);
            let start = total;
            total = align4(start + len);
            regions.push((start, len));
            widths.push(width);
        }
        Self {
            regions,
            widths,
            total_bytes: total,
        }
    }
}

pub fn encode_readback_copies(
    enc: &mut wgpu::CommandEncoder,
    arena: &Arena,
    staging: &wgpu::Buffer,
    ids: &[NodeId],
    layout: &ReadbackLayout,
) {
    for (&id, &(dst_off, len)) in ids.iter().zip(layout.regions.iter()) {
        let (src, local) = arena.resolve_w(arena.offset(id));
        enc.copy_buffer_to_buffer(src, local as u64, staging, dst_off as u64, len as u64);
    }
}

pub fn wait_readback_map(
    device: &wgpu::Device,
    submission: wgpu::SubmissionIndex,
    _map_rx: &std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    _total_bytes: usize,
) {
    crate::backend::note_device_wait();
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: None,
    });
}

pub fn schedule_readback_map(
    encoder: &mut wgpu::CommandEncoder,
    staging: &wgpu::Buffer,
    layout: &ReadbackLayout,
) -> std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>> {
    let total = layout.total_bytes;
    let (sender, receiver) = std::sync::mpsc::channel();
    encoder.map_buffer_on_submit(staging, wgpu::MapMode::Read, 0..total as u64, move |r| {
        let _ = sender.send(r);
    });
    receiver
}

fn map_staging<T>(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    total: usize,
    decode: impl FnOnce(&[u8]) -> T,
) -> T {
    let slice = staging.slice(..total as u64);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = sender.send(r);
    });
    crate::backend::note_device_wait();
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    receiver.recv().unwrap().unwrap();
    let view = slice.get_mapped_range().expect("buffer slice mapped");
    let out = decode(&view[..]);
    drop(view);
    staging.unmap();
    out
}

pub fn decode_mapped_readback_f32(
    staging: &wgpu::Buffer,
    layout: &ReadbackLayout,
) -> Vec<Vec<f32>> {
    if layout.regions.is_empty() {
        return Vec::new();
    }
    let total = layout.total_bytes;
    let slice = staging.slice(..total as u64);
    let view = slice.get_mapped_range().expect("buffer slice mapped");
    let outs = decode_regions(&view[..], layout);
    drop(view);
    staging.unmap();
    outs
}

/// One answer per region, decoded at that region's own width: an f32 word region reads as it lies,
/// a half region widens. A packed region — one byte an element — is refused here rather than read
/// as a word: its codes and `f16` scales have no f32 answer, and no caller may be handed one.
fn decode_regions(bytes: &[u8], layout: &ReadbackLayout) -> Vec<Vec<f32>> {
    layout
        .regions
        .iter()
        .zip(&layout.widths)
        .map(|(&(start, len), &width)| {
            let chunk = &bytes[start..start + len];
            assert!(
                width == 2 || width == 4,
                "mahbot-rlx-wgpu: a readback region of {len} bytes at width {width} has no f32 \
                 answer — a packed plane is read at one byte an element"
            );
            if width == 2 {
                half_bytes_to_f32(chunk)
            } else {
                bytemuck::cast_slice::<u8, f32>(chunk).to_vec()
            }
        })
        .collect()
}

/// What a half slot receives for `values` written at arena byte `off`: the one narrowing every write
/// into one goes through, and the one place the 4-byte multiple `Queue::write_buffer` requires is
/// refused by name. A half slot's offset is a whole word by construction and its length is two bytes
/// an element, so an odd count or an odd start is the write's own — wgpu's validation panic would
/// name neither.
pub(crate) fn f32_to_half_bytes(off: usize, values: &[f32]) -> Vec<u8> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    assert!(
        off.is_multiple_of(4) && bytes.len().is_multiple_of(4),
        "mahbot-rlx-wgpu: {} half elements at arena byte {off} are {} bytes, not a 4-byte \
         multiple from a 4-byte start — `Queue::write_buffer` moves whole words, so a half slot \
         is written two elements at a time",
        values.len(),
        bytes.len(),
    );
    bytes
}

fn half_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
        .collect()
}

pub fn read_f32_pooled(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    id: NodeId,
    staging: &mut Option<ReadbackStaging>,
) -> Vec<f32> {
    let off = arena.offset(id);
    let len = arena.len_of(id);
    // A packed plane is one code a byte: no f32 answer exists for it, and reading its bytes as words
    // would invent one.
    assert!(
        !arena.is_packed(id),
        "mahbot-rlx-wgpu: node {id:?} is a packed plane — {len} bytes of codes and f16 scales have \
         no f32 readback"
    );
    if arena.elem_bytes(id) == 2 {
        // A half slot is read as bytes and widened: the copy moves a 4-byte multiple, which a half
        // slot's length need not be, and the answer is one f32 per element either way.
        let bytes = arena
            .read_bytes_ranges(device, queue, &[(off, len)], staging)
            .pop()
            .expect("one range asked");
        return half_bytes_to_f32(&bytes[..len]);
    }
    let n_elems = len / 4;
    if n_elems == 0 {
        return Vec::new();
    }
    let layout = ReadbackLayout {
        regions: vec![(0, len)],
        widths: vec![4],
        total_bytes: len,
    };
    let (src, local) = arena.resolve_w(off);
    arena.read_layout(
        device,
        queue,
        &layout,
        staging,
        |enc, staging_buf| {
            enc.copy_buffer_to_buffer(src, local as u64, staging_buf, 0, len as u64);
        },
        |bytes, _| bytemuck::cast_slice::<u8, f32>(bytes).to_vec(),
    )
}

pub fn read_f32_many_pooled(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ids: &[NodeId],
    staging: &mut Option<ReadbackStaging>,
) -> Vec<Vec<f32>> {
    if ids.is_empty() {
        return Vec::new();
    }
    // The mapped batch layout answers f32 words; a half slot's bytes in it would be read as two
    // words per element, so one half request answers every id one at a time. A packed plane has no
    // f32 answer at all and refuses here.
    assert!(
        ids.iter().all(|&id| !arena.is_packed(id)),
        "mahbot-rlx-wgpu: a packed plane has no f32 readback ({ids:?})"
    );
    if ids.iter().any(|&id| arena.elem_bytes(id) == 2) {
        return ids
            .iter()
            .map(|&id| read_f32_pooled(arena, device, queue, id, staging))
            .collect();
    }
    let layout = ReadbackLayout::for_nodes(arena, ids);
    arena.read_layout(
        device,
        queue,
        &layout,
        staging,
        |enc, staging_buf| encode_readback_copies(enc, arena, staging_buf, ids, &layout),
        decode_regions,
    )
}

impl Arena {
    /// Copy a laid-out batch into `staging`, submit, map and decode it. The staging buffer is
    /// reused across calls when one is supplied.
    fn read_layout<T>(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &ReadbackLayout,
        staging: &mut Option<ReadbackStaging>,
        encode: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer),
        decode: impl FnOnce(&[u8], &ReadbackLayout) -> T,
    ) -> T {
        ReadbackStaging::prepare(device, staging, layout.total_bytes);
        let staging_buf = staging.as_ref().expect("staging").buffer().clone();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mahbot-rlx-wgpu range readback enc"),
        });
        encode(&mut enc, &staging_buf);
        crate::backend::note_device_submit();
        queue.submit(std::iter::once(enc.finish()));
        map_staging(device, &staging_buf, layout.total_bytes, |bytes| {
            decode(bytes, layout)
        })
    }

    /// Each range is `(byte offset, byte length, element width)` — four for an f32 word, two for a
    /// half plane, whose bytes widen on the way out.
    pub fn read_f32_ranges(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ranges: &[(usize, usize, usize)],
        staging: &mut Option<ReadbackStaging>,
    ) -> Vec<Vec<f32>> {
        if ranges.is_empty() {
            return Vec::new();
        }
        // Regions laid out end to end, each padded to a 4-byte boundary: a `copy_buffer_to_buffer` offset
        // must be COPY_BUFFER_ALIGNMENT-aligned.
        let mut layout = ReadbackLayout {
            regions: Vec::with_capacity(ranges.len()),
            widths: Vec::with_capacity(ranges.len()),
            total_bytes: 0,
        };
        for &(off, len, width) in ranges {
            half_region_is_whole_words(off, len, width);
            let start = layout.total_bytes;
            layout.total_bytes = align4(start + len);
            layout.regions.push((start, len));
            layout.widths.push(width);
        }
        self.read_layout(
            device,
            queue,
            &layout,
            staging,
            |enc, staging| {
                for (&(off, len, _), &(dst, _)) in ranges.iter().zip(layout.regions.iter()) {
                    self.encode_range_copies(enc, staging, off, dst, len);
                }
            },
            decode_regions,
        )
    }

    /// Read arbitrary byte ranges from the arena in one submission, as raw bytes. A range need
    /// not be word-aligned: the aligned superset is copied and trimmed, because buffer copies move
    /// whole words.
    pub fn read_bytes_ranges(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ranges: &[(usize, usize)],
        staging: &mut Option<ReadbackStaging>,
    ) -> Vec<Vec<u8>> {
        if ranges.is_empty() {
            return Vec::new();
        }
        let mut layout = ReadbackLayout {
            regions: Vec::with_capacity(ranges.len()),
            widths: Vec::with_capacity(ranges.len()),
            total_bytes: 0,
        };
        let mut reads = Vec::with_capacity(ranges.len());
        for &(off, len) in ranges {
            let aligned_start = off & !3;
            let lead = off - aligned_start;
            let copy_len = align4(off + len) - aligned_start;
            let dst = layout.total_bytes;
            layout.total_bytes = align4(dst + copy_len);
            layout.regions.push((dst, copy_len));
            layout.widths.push(4);
            reads.push((aligned_start, copy_len, lead, len));
        }
        self.read_layout(
            device,
            queue,
            &layout,
            staging,
            |enc, staging| {
                for (&(aligned_start, copy_len, _, _), &(dst, _)) in
                    reads.iter().zip(layout.regions.iter())
                {
                    self.encode_range_copies(enc, staging, aligned_start, dst, copy_len);
                }
            },
            |bytes, layout| {
                layout
                    .regions
                    .iter()
                    .zip(&reads)
                    .map(|(&(start, _), &(_, _, lead, len))| {
                        bytes[start + lead..start + lead + len].to_vec()
                    })
                    .collect()
            },
        )
    }

    fn encode_range_copies(
        &self,
        enc: &mut wgpu::CommandEncoder,
        staging: &wgpu::Buffer,
        off: usize,
        dst: usize,
        len: usize,
    ) {
        let weight = is_weight_off(off);
        let stripe = if weight {
            self.weight_shard_size
        } else {
            self.shard_size
        };
        let whole = stripe == 0 || (!weight && self.extra_shards.is_empty());
        let mut done = 0usize;
        while done < len {
            let g = off + done;
            let n = if whole {
                len - done
            } else {
                let at = if weight { raw_weight_off(g) } else { g };
                (len - done).min(stripe - (at % stripe))
            };
            let (src, local) = self.resolve_w(g);
            enc.copy_buffer_to_buffer(src, local as u64, staging, (dst + done) as u64, n as u64);
            done += n;
        }
    }
}

pub fn planned_arena_bytes(graph: Graph) -> usize {
    let (g, plan) = planned(graph);
    plan.arena_size + crate::backend::compute_scratch_bytes(&g).div_ceil(16) * 16
}

/// The largest single tensor's slot [`planned_arena_bytes`] would give it: an arena past one
/// binding is striped, and each tensor must fit a stripe.
pub fn planned_largest_tensor_bytes(graph: Graph) -> usize {
    let (g, plan) = planned(graph);
    g.nodes()
        .iter()
        .filter(|n| !matches!(n.op, mahbot_rlx_ir::Op::Param { .. }))
        .filter_map(|n| plan.assignments.get(&n.id).map(|a| a.size))
        .max()
        .unwrap_or(0)
}

fn planned(graph: Graph) -> (Graph, MemoryPlan) {
    let g = crate::unfuse::unfuse(graph);
    let g = crate::unfuse::collapse_reshapes(g);
    let g = crate::unfuse::fold_expand_into_binary(g);
    let g = crate::unfuse::maybe_pack_half(g);
    let plan = if crate::unfuse::half_packed() {
        plan_hybrid(&g, 16)
    } else {
        plan_f32_uniform(&g, 16)
    };
    crate::unfuse::set_half_packed(false);
    (g, plan)
}

pub fn arena_binding_limit() -> Option<u64> {
    let l = crate::device::wgpu_device()?.device.limits();
    Some(
        l.max_storage_buffer_binding_size
            .min(l.max_buffer_size)
            .min(WEIGHT_BUF_TAG as u64),
    )
}

#[cfg(test)]
mod shard_pack_tests {
    use super::*;
    use mahbot_rlx_ir::NodeId;

    #[test]
    fn snap_plan_keeps_slots_out_of_stage_reserve() {
        let shard_cap = 4096usize;
        let usable = shard_cap.saturating_sub(SHARD_STAGE_RESERVE).max(256);
        assert_eq!(usable, 256);

        let mut plan = MemoryPlan {
            arena_size: 10_000,
            assignments: HashMap::from([
                (
                    NodeId(0),
                    mahbot_rlx_compile::memory::BufferSlot {
                        offset: 0,
                        size: 200,
                    },
                ),
                (
                    NodeId(1),
                    mahbot_rlx_compile::memory::BufferSlot {
                        offset: 200,
                        size: 200,
                    },
                ),
                (
                    NodeId(2),
                    mahbot_rlx_compile::memory::BufferSlot {
                        offset: 5000,
                        size: 100,
                    },
                ),
            ]),
            schedule: Vec::new(),
            in_place: Default::default(),
        };
        snap_plan_to_shards(&mut plan, shard_cap);
        for a in plan.assignments.values() {
            let local = a.offset % shard_cap;
            assert!(
                local + a.size.max(1) <= usable,
                "slot @{}+{} invades reserve (usable={usable})",
                a.offset,
                a.size
            );
        }
        assert!(plan.arena_size >= usable);
    }

    #[test]
    fn a_snapped_arena_always_ends_on_a_sixteen_byte_multiple() {
        let shard_cap = 4096usize;
        let mut plan = MemoryPlan {
            arena_size: 333, // 100-byte slot + 233 bytes of tail
            assignments: HashMap::from([(
                NodeId(0),
                mahbot_rlx_compile::memory::BufferSlot {
                    offset: 0,
                    size: 100,
                },
            )]),
            schedule: Vec::new(),
            in_place: Default::default(),
        };
        snap_plan_to_shards(&mut plan, shard_cap);
        assert_eq!(
            plan.arena_size % 16,
            0,
            "a snapped arena ended at {} bytes, off the 16-byte boundary the \
             one-row multiply's weight window is cut on",
            plan.arena_size
        );
        assert!(plan.arena_size >= 333, "the tail was truncated");
    }

    #[test]
    fn snap_plan_does_not_open_empty_shard_for_scratch() {
        let shard_cap = 4 * 1024 * 1024 * 1024usize; // 4 GiB
        let usable = shard_cap.saturating_sub(SHARD_STAGE_RESERVE).max(256);
        let data = usable - 64 * 1024 * 1024; // leave headroom in data zone
        let scratch = 32 * 1024 * 1024usize;
        let mut plan = MemoryPlan {
            arena_size: data + scratch,
            assignments: HashMap::from([(
                NodeId(0),
                mahbot_rlx_compile::memory::BufferSlot {
                    offset: 0,
                    size: data,
                },
            )]),
            schedule: Vec::new(),
            in_place: Default::default(),
        };
        snap_plan_to_shards(&mut plan, shard_cap);
        assert!(
            plan.arena_size <= shard_cap,
            "scratch opened an extra shard: arena={} > shard_cap={shard_cap} (OOM risk)",
            plan.arena_size
        );
        let a = plan.assignments.get(&NodeId(0)).unwrap();
        assert!(a.offset + a.size <= usable);
    }
}

#[cfg(test)]
mod tag32_tests {
    use super::tag32::{BASE, is_weight, raw, tag};

    #[test]
    fn arena_gets_three_gib_and_weights_round_trip() {
        for off in [0u32, 4, 0x7fff_fffc, 0x8000_0000, 0xa000_0000, BASE - 4] {
            assert!(!is_weight(off), "{off:#x} is an arena offset");
            assert_eq!(raw(off), off);
        }
        for w in [0u32, 16, 0x1000_0000, 0x3fff_fff0] {
            let t = tag(w);
            assert!(is_weight(t));
            assert_eq!(raw(t), w);
            assert_eq!(raw(t + 8), w + 8);
        }
        assert_eq!(BASE, 0xC000_0000);
    }

    #[test]
    #[should_panic(expected = "past the 1 GiB")]
    fn weight_offsets_past_one_gib_are_refused() {
        tag(0x4000_0000);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_compile::memory::{BufferSlot, MemoryPlan};
    use mahbot_rlx_ir::NodeId;
    use std::collections::HashMap;

    #[test]
    fn f16_shadow_arena_accounts_for_copy_alignment_padding() {
        assert_eq!(f16_shadow_arena_size(&plan_of(&[(NodeId(0), 32, 12)])), 24);
    }

    #[test]
    fn the_f16_mirror_is_planned_before_it_is_allocated() {
        let Some(dev) = test_device() else { return };
        let arena = Arena::from_plan(
            &dev.device,
            &Graph::new("f16_mirror"),
            &plan_of(&[(NodeId(0), 0, 4096)]),
            0,
        );
        if arena.f16_mirror.planned.is_none() {
            eprintln!("skip: this adapter or switch refuses an f16 mirror");
            return;
        }
        assert!(
            arena.f16_mirror.allocated().is_none(),
            "construction must not allocate a mirror nothing has read"
        );
        assert!(
            arena.param_fits_f16_mirror(NodeId(0)),
            "a 4 KiB slot at offset 0 fits the mirror planned for it"
        );
        let first = arena
            .f16_mirror(&dev.device)
            .expect("an admitted arena gives its first reader a mirror");
        let second = arena
            .f16_mirror(&dev.device)
            .expect("and every later reader the same one");
        assert!(
            std::ptr::eq(first, second),
            "the second reader allocated a second mirror"
        );
        assert!(
            arena.param_fits_f16_mirror(NodeId(0)),
            "the route decision's answer moved when the mirror was materialised"
        );
    }

    #[test]
    fn a_range_fits_the_mirror_only_up_to_its_planned_size() {
        let mib = 1024 * 1024;
        assert!(f16_range_fits(0, 4096, 4096));
        assert!(f16_range_fits(4096, 4096, 4096));
        assert!(!f16_range_fits(4096, 8192, 4096));
        assert!(!f16_range_fits(mib, 4 * mib, mib));
        assert!(!f16_range_fits(WEIGHT_BUF_TAG, 4096, mib));
    }

    #[test]
    fn the_mirror_is_admitted_only_on_its_own_terms() {
        let gib = 1usize << 30;
        let f16 = wgpu::Features::SHADER_F16;
        assert!(!mirror_admitted(
            wgpu::Features::empty(),
            8 * gib,
            false,
            false
        ));
        assert!(!mirror_admitted(f16, 2 * gib, false, false));
        assert!(!mirror_admitted(f16, 8 * gib, false, true));
        assert!(mirror_admitted(f16, 8 * gib, false, false));
    }

    fn test_device() -> Option<&'static crate::device::WgpuDevice> {
        if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, crate::is_available()) {
            return None;
        }
        Some(crate::device::wgpu_device().expect("mahbot-rlx-wgpu: device gone"))
    }

    fn plan_of(slots: &[(NodeId, usize, usize)]) -> MemoryPlan {
        let mut assignments = HashMap::new();
        let mut arena_size = 0;
        for &(id, offset, size) in slots {
            assignments.insert(id, BufferSlot { offset, size });
            arena_size = arena_size.max(raw_weight_off(offset).saturating_add(size));
        }
        MemoryPlan {
            arena_size,
            assignments,
            schedule: vec![],
            in_place: Default::default(),
        }
    }
}

#[cfg(test)]
mod stripe_bound_tests {
    use super::*;

    const MIB: usize = 1024 * 1024;
    const GIB: usize = 1024 * MIB;

    fn refusal_of(size: usize, cap: usize) -> String {
        let caught = std::panic::catch_unwind(|| bound_stripes("the activation arena", size, cap));
        let payload = caught.expect_err("this geometry must be refused");
        payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .or_else(|| {
                payload
                    .downcast_ref::<mahbot_rlx_compile::CapacityRefusal>()
                    .map(|refusal| refusal.reason.clone())
            })
            .unwrap_or_default()
    }

    const CASES: &[(usize, usize, usize)] = &[
        (4 * GIB, MIB, 4096),
        (4 * GIB, 4 * MIB, 1024),
        (76 * MIB, MIB, 76),
        (76 * MIB, 4 * MIB, 19),
        (256 * MIB, 4 * MIB, 64),
        (MIB, 4 * MIB, 1),
    ];

    #[test]
    fn a_cap_that_explodes_the_geometry_is_refused_and_a_sane_one_is_not() {
        for &(size, cap, expected) in CASES {
            if expected > MAX_SHARDS {
                let msg = refusal_of(size, cap);
                for needle in [
                    "mahbot-rlx-wgpu: REFUSED (pathological stripe geometry)",
                    "the activation arena",
                    &format!("{expected} buffers"),
                ] {
                    assert!(
                        msg.contains(needle),
                        "refusal must mention {needle:?}: {msg}"
                    );
                }
            } else {
                assert_eq!(
                    bound_stripes("the activation arena", size, cap),
                    expected,
                    "{size} bytes at a {cap}-byte cap must stay usable"
                );
            }
        }
    }

    #[test]
    fn a_single_buffer_geometry_is_never_refused_over_the_bind_dimension() {
        let (size, shard_cap, bind_cap) = (6 * GIB, 8 * GIB, 64 * MIB);
        assert!(
            shard_count(size, bind_cap) > MAX_SHARDS,
            "this check only means anything while the wrong dimension would exceed the bound"
        );
        assert_eq!(
            arena_stripes("the activation arena", size, shard_cap, bind_cap),
            ArenaStripes::One {
                shard_size: bind_cap
            },
            "a single-buffer geometry must never be refused, however many bind windows it spans"
        );
    }

    /// The plane, the row it appends and every view of either keep two bytes per element; the f32
    /// projection the row is cast from does not, because a cast that changes width is not a view.
    #[test]
    fn a_plane_and_its_appended_row_keep_native_width_and_their_source_does_not() {
        use mahbot_rlx_ir::{DType, Op};
        let mut g = Graph::new("decode step");
        let proj = g.input("proj", Shape::new(&[1, 1, 8], DType::F32));
        let flat = g.add_node(
            Op::Reshape {
                new_shape: vec![1, 1, 8],
            },
            vec![proj],
            Shape::new(&[1, 1, 8], DType::F32),
        );
        let cast = g.add_node(
            Op::Cast { to: DType::F16 },
            vec![flat],
            Shape::new(&[1, 1, 8], DType::F16),
        );
        let plane = g.input("k0", Shape::new(&[1, 4, 8], DType::F16));
        let append = g.add_node(
            Op::KvAppend { axis: 1, pos: 4 },
            vec![plane, cast],
            Shape::new(&[1, 4, 8], DType::F16),
        );
        let row = g.add_node(
            Op::Reshape {
                new_shape: vec![1, 8],
            },
            vec![cast],
            Shape::new(&[1, 8], DType::F16),
        );
        g.set_outputs(vec![append, row]);

        let half = narrow_nodes(&g).half;
        for (what, id) in [
            ("the plane", plane),
            ("the cast", cast),
            ("the append", append),
            ("the row the feed copies", row),
        ] {
            assert!(half.contains(&id), "{what} holds two bytes per element");
        }
        for (what, id) in [
            ("the projection", proj),
            ("the f32 reshape under the cast", flat),
        ] {
            assert!(!half.contains(&id), "{what} is an f32 slot");
        }
    }

    /// The packed plane, the row it appends and the packed row `KvPack` writes keep one byte per
    /// element, and the f32 row that pack reads stays four — so neither set claims the other's nodes
    /// and the row a reader finds is 544 bytes rather than the 1024 a half plane would take.
    #[test]
    fn a_packed_plane_and_its_rows_keep_one_byte_an_element_and_the_source_row_does_not() {
        use mahbot_rlx_ir::op::KvPack;
        use mahbot_rlx_ir::{DType, Op};
        let pack = KvPack {
            block: 32,
            head_dim: 128,
            kv_heads: 4,
        };
        let mut g = Graph::new("packed decode step");
        let row = g.input("row", Shape::new(&[1, 1, 512], DType::F32));
        let codes = g.add_node(
            Op::KvPack { pack },
            vec![row],
            Shape::new(&[1, 1, pack.row_bytes()], DType::U8),
        );
        let plane = g.input("kv", Shape::new(&[1, 8, pack.row_bytes()], DType::U8));
        let append = g.add_node(
            Op::KvAppend { axis: 1, pos: 8 },
            vec![plane, codes],
            Shape::new(&[1, 8, pack.row_bytes()], DType::U8),
        );
        let view = g.add_node(
            Op::Narrow {
                axis: 1,
                start: 0,
                len: 4,
            },
            vec![append],
            Shape::new(&[1, 4, pack.row_bytes()], DType::U8),
        );
        g.set_outputs(vec![append, view]);

        let packed = narrow_nodes(&g).packed;
        for (what, id) in [
            ("the plane", plane),
            ("the packed row", codes),
            ("the append", append),
            ("the view of the append", view),
        ] {
            assert!(packed.contains(&id), "{what} holds one byte an element");
        }
        assert!(!packed.contains(&row), "the f32 row is an f32 slot");
        let half = narrow_nodes(&g).half;
        assert!(
            !half.contains(&plane) && !half.contains(&codes),
            "a `U8` plane is the packed family's, not the half family's"
        );
        assert_eq!(
            act_slot_bytes(g.node(codes), 1),
            pack.row_bytes(),
            "a packed row's slot is its bytes"
        );
    }
}

#[cfg(test)]
mod operand_stageability_tests {
    use super::*;
    use mahbot_rlx_ir::{DType, GraphExt};

    const NE: usize = 256;

    fn stored(bytes: usize, dtype: DType) -> ParamStorage {
        ParamStorage {
            bytes,
            dtype: Some(dtype),
        }
    }

    fn record(pairs: &[(usize, usize)]) -> HashMap<usize, ParamStorage> {
        pairs
            .iter()
            .map(|&(off, bytes)| (off, stored(bytes, DType::F32)))
            .collect()
    }

    const CASES: &[(DType, bool, Option<Unstageable>)] = &[
        (DType::F32, false, None),
        (DType::I32, false, None),
        (DType::U32, false, None),
        (DType::F16, true, None),
        (DType::F16, false, Some(Unstageable::SlotTooNarrow)),
        (DType::Bool, true, None),
        (DType::Bool, false, Some(Unstageable::SlotTooNarrow)),
        (DType::U8, true, Some(Unstageable::StoredRaw)),
        (DType::U8, false, Some(Unstageable::StoredRaw)),
        (DType::I8, false, Some(Unstageable::StoredRaw)),
        (DType::BF16, true, Some(Unstageable::StoredRaw)),
        (DType::BF16, false, Some(Unstageable::StoredRaw)),
        (DType::F64, true, Some(Unstageable::DeclaredWiderThanALane)),
        (DType::F64, false, Some(Unstageable::DeclaredWiderThanALane)),
        (DType::I64, true, Some(Unstageable::DeclaredWiderThanALane)),
        (DType::I16, true, Some(Unstageable::NoUploadArm)),
        (DType::C64, true, Some(Unstageable::NoUploadArm)),
        (DType::C128, false, Some(Unstageable::NoUploadArm)),
    ];

    #[test]
    fn stageability_is_one_f32_lane_per_element() {
        for &(dt, wide_slot, want) in CASES {
            let slot = if wide_slot {
                NE * 4
            } else {
                dt.size_bytes() * NE
            };
            assert_eq!(
                unstageable_reason(dt, NE, slot),
                want,
                "{dt:?} in a {slot} B slot"
            );
        }
    }

    #[test]
    fn no_elements_is_no_read() {
        for dt in [DType::F64, DType::U8, DType::F16, DType::C128, DType::I16] {
            assert_eq!(unstageable_reason(dt, 0, 0), None, "{dt:?}");
        }
    }

    #[test]
    fn a_shrinking_view_does_not_lower_the_parameters_bound() {
        let mut g = Graph::new("param-view-bounds");
        let p = g.param("p", mahbot_rlx_ir::Shape::new(&[8], DType::F16));
        let same = g.narrow_(p, 0, 0, 2); // aliased at the parameter's own offset
        let inside = g.narrow_(p, 0, 2, 1); // ... and two elements further in
        let row = g.input("row", mahbot_rlx_ir::Shape::new(&[1], DType::F32));
        let kv = g.add_node(
            mahbot_rlx_ir::Op::KvAppend { axis: 0, pos: 1 },
            vec![p, row],
            mahbot_rlx_ir::Shape::new(&[2], DType::F32),
        );
        let after = g.narrow_(kv, 0, 1, 1); // reads the appended element, at p + 4 B
        g.set_outputs(vec![same, inside, after]);
        let nothing: HashMap<NodeId, usize> = HashMap::new();
        let offsets = HashMap::from([
            (p, 256usize),
            (same, 256),
            (inside, 264),
            (kv, 256),
            (after, 260),
        ]);
        let slots = HashMap::from([(p, 32usize), (same, 8), (inside, 4), (kv, 8), (after, 4)]);
        let mut bounds = param_storage_bounds(&g, &offsets, &nothing, &slots);
        bounds.sort_by_key(|&(off, _)| off);
        assert_eq!(
            bounds,
            [
                (256, stored(32, DType::F16)),
                (260, stored(28, DType::F16)),
                (264, stored(24, DType::F16)),
            ],
            "the parameter's own slot bounds its storage from each view's offset on, and every \
             entry records the root's declaration (F16) rather than the F32 a stand-in would \
             give"
        );
    }

    #[test]
    fn an_offset_two_parameters_reach_names_no_encoding() {
        let mut g = Graph::new("two-params-one-offset");
        let a = g.param("a", mahbot_rlx_ir::Shape::new(&[8], DType::F64));
        let view = g.narrow_(a, 0, 4, 2);
        let b = g.param("b", mahbot_rlx_ir::Shape::new(&[8], DType::F32));
        g.set_outputs(vec![view, b]);
        let nothing: HashMap<NodeId, usize> = HashMap::new();
        let offsets = HashMap::from([(a, 0usize), (view, 32), (b, 32)]);
        let slots = HashMap::from([(a, 32usize), (b, 32)]);
        let mut bounds = param_storage_bounds(&g, &offsets, &nothing, &slots);
        bounds.sort_by_key(|&(off, _)| off);
        assert_eq!(
            bounds,
            [
                (0, stored(32, DType::F64)),
                (
                    32,
                    ParamStorage {
                        bytes: 0,
                        dtype: None
                    }
                ),
            ],
            "the shared offset keeps the tighter bound and names no encoding, since which \
             parameter a read there belongs to is not in the key"
        );
    }

    #[test]
    fn an_unrecorded_parameter_is_not_an_activation() {
        let mut g = Graph::new("unrecorded-param");
        let p = g.param("p", mahbot_rlx_ir::Shape::new(&[8], DType::F32));
        let view = g.narrow_(p, 0, 2, 4);
        let x = g.input("x", mahbot_rlx_ir::Shape::new(&[8], DType::F32));
        g.set_outputs(vec![view, x]);
        let operands = [(p, 256usize), (view, 264), (x, 512)];

        let nothing = HashMap::new();
        assert_eq!(
            first_unrecorded_parameter(&g, &nothing, &operands),
            Some((p, 256))
        );
        let recorded = record(&[(256, 32), (264, 24)]);
        assert_eq!(first_unrecorded_parameter(&g, &recorded, &operands), None);
        let partial = record(&[(256, 32)]);
        assert_eq!(
            first_unrecorded_parameter(&g, &partial, &operands),
            Some((view, 264))
        );
    }

    #[test]
    fn an_activation_at_a_parameters_offset_is_not_judged_against_it() {
        let mut g = Graph::new("activation-on-a-released-slot");
        let p = g.param("p", mahbot_rlx_ir::Shape::new(&[8], DType::F16));
        let x = g.input("x", mahbot_rlx_ir::Shape::new(&[16], DType::F32));
        g.set_outputs(vec![p, x]);
        let record = record(&[(256, 16)]);
        let operands = [(x, 256usize, DType::F32, 16), (p, 256, DType::F16, 8)];
        assert_eq!(
            first_unstageable_parameter_operand(&g, &record, operands),
            Some((p, 256, DType::F16, Unstageable::SlotTooNarrow)),
            "the activation must not be judged, and the parameter's own read must still be"
        );
    }

    #[test]
    fn the_runtime_walk_judges_only_the_flags_the_step_carried() {
        let record = record(&[(256, 16)]);
        let operands = [(256usize, DType::F32, 16), (256, DType::F16, 8)];
        assert_eq!(
            first_unstageable_operand(&record, &[false, true], operands),
            Some((256, DType::F16, Unstageable::SlotTooNarrow)),
            "an unflagged activation must be skipped, and the flagged parameter still judged"
        );
        assert_eq!(
            first_unstageable_operand(&record, &[true, false], operands),
            Some((256, DType::F32, Unstageable::SlotTooNarrow)),
            "a flagged operand must be judged even when an unflagged one shares its offset"
        );
        let short =
            std::panic::catch_unwind(|| first_unstageable_operand(&record, &[true], operands))
                .expect_err("a flag per operand is what makes the run-time walk whole");
        let msg = short.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(
            msg.contains("one param_operands flag per judged operand"),
            "got {msg}"
        );
    }

    #[test]
    fn flat_plan_widens_a_two_byte_parameter_and_refuses_a_one_byte_one() {
        let mut g = Graph::new("flat-plan-slots");
        let p = g.param("p", mahbot_rlx_ir::Shape::new(&[NE], DType::F16));
        let b = g.param("b", mahbot_rlx_ir::Shape::new(&[NE], DType::Bool));
        let x = g.input("x", mahbot_rlx_ir::Shape::new(&[NE], DType::F16));
        g.set_outputs(vec![p, b, x]);
        let slots = plan_node_slots(&mahbot_rlx_compile::memory::plan_memory_f32_uniform(&g, 16));
        assert_eq!(
            (slots[&p], slots[&x]),
            (NE * 4, NE * 4),
            "the flat plan widens an F16 parameter to the width its upload writes, and \
             widens activations"
        );
        assert_eq!(
            unstageable_reason(DType::F16, NE, slots[&p]),
            None,
            "an F16 parameter in a four-byte slot is exactly what the staging reads"
        );
        assert_eq!(
            (slots[&b], unstageable_reason(DType::Bool, NE, slots[&b])),
            (NE, Some(Unstageable::SlotTooNarrow)),
            "a one-byte parameter keeps its native slot, and what the rule refuses"
        );
    }
}
