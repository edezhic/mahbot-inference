// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Buffer arena for the wgpu backend: pre-plan one big storage buffer at
//! compile time, sub-allocate
//! per-node offsets at known positions, treat I/O as `write_buffer` /
//! `read_buffer` against those offsets.
//!
//! wgpu's storage buffers are fine for both reads and writes from
//! compute shaders; there's no shared-memory requirement at the API
//! level (unlike Metal where `StorageModeShared` matters). On Apple
//! Silicon wgpu's Metal backend gives us unified memory automatically.

use crate::gguf_gpu::dequant_route_defers_host_read;
use mahbot_rlx_compile::memory::MemoryPlan;
use mahbot_rlx_ir::{Graph, NodeId, Op, Shape};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Process-wide reuse of weight buffers across prefill/decode compiles.
/// Prefill + decode each used to allocate a full ~2 GiB weight copy and OOM
/// VirtIO/DX12 (~8 GiB hostmem). Same **named** weight layout → share the GPU
/// allocation.
///
/// One entry per **declared sharing scope** ([`set_param_sharing_scope`]), so two
/// models' graphs keep their own allocation instead of thrashing one buffer; scope 0
/// — no scope declared — keeps a per-layout entry, because such a compile may share
/// the bytes it re-uploads but never skip one, so only an identical layout is safe.
///
/// Inside a scoped entry a parameter is identified by its **(name, byte length)**,
/// not by a cursor derived from the layout's parameter order. The offset a name is
/// first placed at is the offset every later compile binds it to, so a graph that
/// spells one projection differently — fused `gate_up` against separate
/// `ffn_gate`/`ffn_up` — no longer shifts every parameter after it and allocates the
/// body's bytes a second time. A name the entry does not hold yet is appended, in a
/// new shard when the current shards cannot fit it; nothing is ever moved, because a
/// live executable binds these buffers and offsets.
///
/// Within one entry a parameter is still re-uploaded on compile *unless* the entry's
/// [`slots`](Self::slots) name that same scope for the exact offset, which is the
/// re-upload a second compile of the same model skips.
///
/// Disable with `RLX_WGPU_SHARE_WEIGHTS=0`, which turns off the sharing and the skip
/// together. An unscoped entry's fingerprint includes sorted `(param_name, nbytes,
/// offset)` so unrelated packages with coincidentally similar byte cursors do not
/// share buffers.
struct SharedWeightBuffers {
    /// Process-unique stamp for this allocation. An arena skips a weight write only
    /// while the live entry for its scope still carries the generation it adopted, so
    /// an evicted and re-created entry can never make a compile skip bytes that are
    /// not where it thinks they are.
    generation: u64,
    /// Physical shards, shard 0 first. Append-only: a compile that needs room the
    /// current shards do not have gets a new shard instead of a moved byte, so an
    /// executable already binding them keeps its offsets.
    shards: Vec<wgpu::Buffer>,
    /// Bytes handed out of each shard, parallel to [`Self::shards`].
    used: Vec<usize>,
    /// Stripe width: `offset / shard_size` selects the shard and
    /// `offset % shard_size` is the local offset. 0 means one buffer addressed
    /// whole; a later append that needs a second shard fixes the width above every
    /// offset already placed (they all end below [`Self::used`]`[0]`), so those keep
    /// resolving to shard 0 at the same local offset.
    shard_size: usize,
    /// The one offset a parameter of this (name, byte length) is bound to in this
    /// scope. A placement is made once and never moved.
    placements: HashMap<(String, usize), usize>,
    /// Logical byte size of the layout that created an **unscoped** entry, which is
    /// what tells a later unscoped compile that its layout is the same one.
    logical_bytes: usize,
    /// Byte offset in the weight buffer → the scope whose compile wrote it. An offset
    /// the scope never wrote is not skippable, which is why the first compile for a
    /// scope uploads everything.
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

    /// Physical bytes this entry holds, which is what the byte bound counts: a
    /// shard's spare room still occupies the device.
    fn resident_bytes(&self) -> usize {
        self.shards.iter().map(|b| b.size() as usize).sum()
    }
}

/// How many shared weight allocations are kept, and how many bytes they may hold
/// together: each entry can be a whole body, so counting entries alone would let a
/// handful of them pin several GiB for the life of the process. A further allocation
/// evicts the **oldest** entries — [`SharedWeightBuffers::generation`] order, never the
/// one being allocated for, whose buffers the compile in flight is about to use.
///
/// Three GiB is not raised for the MahBot models. With both of them resident at once
/// the pool sits at nine tenths of it, but the product never has both in one process:
/// a stand row takes one model, and the checks that use both drop one and release its
/// pool before opening the other.
const MAX_SHARED_WEIGHT_SCOPES: usize = 8;
const MAX_SHARED_WEIGHT_BYTES: usize = 3 << 30;

/// Alignment every parked parameter starts at in a physical shard: a storage binding's
/// offset, and therefore the one this planner hands out.
const WEIGHT_WALIGN: usize = 256;

fn weight_align(bytes: usize) -> usize {
    bytes.div_ceil(WEIGHT_WALIGN) * WEIGHT_WALIGN
}

/// One shared allocation per **declared scope**; when no scope is declared the key's
/// second half is the layout fingerprint, because such a compile may share the bytes
/// it re-uploads but never skip one, so only an identical layout is safe to share.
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
    /// Caller-declared model identity for the compiles made on this thread. 0 = none
    /// declared, and then no write is ever skipped. Thread-local rather than
    /// process-wide: a compile declares its scope and lowers in one call, so a
    /// concurrent compile on another thread declares its own instead of crossing this
    /// one's — two compiles of two models cannot then attribute each other's bytes.
    static WEIGHT_SCOPE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Hands out [`SharedWeightBuffers::generation`].
static WEIGHT_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Weight-buffer bytes, and the number of weight writes, this process skipped
/// because a compile for the same scope had already placed them.
static SHARED_WEIGHT_SKIPPED_BYTES: AtomicU64 = AtomicU64::new(0);
static SHARED_WEIGHT_SKIPPED_WRITES: AtomicU64 = AtomicU64::new(0);

/// The bytes the shared weight entries hold on the device right now — one model's
/// parameter bytes per scope, plus whatever a layout appended that the scope had not
/// placed yet. What a cell reports as its weight residency, rather than inferring it
/// from the model files' own size.
pub fn shared_weight_bytes() -> usize {
    shared_weights()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .map(SharedWeightBuffers::resident_bytes)
        .sum()
}

/// The most a load may write into device buffers before a submission is forced.
///
/// Staging outlives its own submission — `settle_uploads` is where that is spelled out — so
/// a graph whose whole weight set is written before anything is submitted holds that set
/// twice: the device peak of a cold call is then the model's size, not what it computes
/// with. Every write is cut into pieces this size and a piece that would go past the bound
/// submits what is pending, so the driver's intermediate stays at roughly two pieces
/// whatever the parameters are sized. What a load leaves is one piece plus whatever was in
/// flight when the last flush fired, which is the residue the load's settle retires.
///
/// The size is the peak's own lever, and 16 MiB is where the two costs meet: with the load
/// settled, the wake background row's resting and peak graphics columns read 465.1 / 495.4
/// in 16 MiB pieces against 690.9 / 709.5 in 128 MiB ones, with 32 MiB between them
/// (482.1 / 523.2) and 8 MiB buying 8 MiB of peak and nothing of resting (465.3 / 487.8).
/// The resting column stops falling at 16 MiB because what a load then leaves behind is
/// smaller than the platform's own delay in charging freed pages away, so a reading taken
/// straight after the load sits one such delay above the footprint rather than a whole
/// piece above it. Nothing on the cold column pays for it — the row's start-up reads
/// 219–224 ms before and 222–224 ms after, and its encoder's 353 MiB upload 175–185 ms in
/// 16 MiB pieces against 140–207 ms in 128 MiB ones.
pub const UPLOAD_PIECE_BYTES: usize = 16 << 20;

/// Bytes written into device buffers since the last submission, over every arena and
/// every compile: one product call opens several graphs, and their uploads reach the
/// device as one intermediate, so a per-arena budget would let them add up again.
static UPLOAD_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

/// How many runs are on the stack, over every thread. The bound is about loading: a
/// run's own submissions flush what it writes, and one injected between its steps would
/// split a call that has the submission shape it has — so a write made while any run is
/// in progress is neither counted nor flushed.
static RUN_DEPTH: AtomicUsize = AtomicUsize::new(0);

/// Marks the body of a run for [`UPLOAD_PIECE_BYTES`]'s accounting.
#[must_use = "the guard must live for the body of the run"]
pub(crate) struct RunGuard;

impl RunGuard {
    pub(crate) fn enter() -> Self {
        if RUN_DEPTH.fetch_add(1, Ordering::Relaxed) == 0 {
            // The run's first submission flushes whatever a load left in flight.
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

/// `queue.write_buffer`, keeping the upload in flight under [`UPLOAD_PIECE_BYTES`]: a
/// piece that would go past the bound submits what is pending first, so the driver holds
/// about one piece rather than the whole weight set. The arena's own path cuts at 64 MiB
/// (`write_bytes_recording`'s shard math), so a whole-image write is cut here as well. A
/// write made while a run is on the stack is left to that run's own submissions.
///
/// One call per parameter, not one per run of parameters. `queue.write_buffer` copies the
/// bytes into a fresh staging buffer at a fixed cost of about 5.4 µs plus a byte-rate that
/// peaks near 5 GB/s (measured over 64 MiB each: 4 KiB / 256 KiB / 1 MiB / 16 MiB pieces
/// take 6.3 / 60.4 / 217.6 / 3265 µs). The fixed term is under 6 µs, so a piece costs its
/// own bytes, and coalescing several parameters into one buffer is not the lever it looks
/// like: on the sound half's writes in a warm `synthesis.typical` call (876 `write_buffer`
/// calls over its four graphs) a staging buffer filled to [`UPLOAD_PIECE_BYTES`] before
/// writing measured a 46.3 ms settle against 6.2–12.7 ms for one write per parameter. A
/// bigger piece is not what cost that — the table above has one as the faster per byte — but
/// coalescing pays a full host copy of every byte into the staging buffer before the driver
/// copies it again, and the arm added exactly that. What a call can save here is the number
/// of *waits*, not the shape of the writes — and [`settle_uploads`] records why that number
/// does not come down either.
fn write_upload(queue: &wgpu::Queue, dst: &wgpu::Buffer, offset: u64, data: &[u8]) {
    for (i, piece) in data.chunks(UPLOAD_PIECE_BYTES).enumerate() {
        if RUN_DEPTH.load(Ordering::Relaxed) == 0 {
            let pending = UPLOAD_IN_FLIGHT.fetch_add(piece.len(), Ordering::Relaxed);
            if pending + piece.len() > UPLOAD_PIECE_BYTES {
                // This piece is the one that crosses the bound: submit what is pending,
                // and count only the bytes the piece itself leaves in flight.
                UPLOAD_IN_FLIGHT.store(piece.len(), Ordering::Relaxed);
                crate::backend::note_device_submit();
                queue.submit(std::iter::empty::<wgpu::CommandBuffer>());
            }
        }
        queue.write_buffer(dst, offset + (i * UPLOAD_PIECE_BYTES) as u64, piece);
    }
}

/// Retire the staging a graph's upload leaves on the device.
///
/// `queue.write_buffer` stages every write in a buffer of exactly the written size and
/// frees it only when a *later* submission is triaged; `Queue::submit` maintains
/// non-blockingly, so a submission does not retire its own staging, and the last piece a
/// load writes is never submitted at all. A process that loads a model and then idles
/// therefore holds that piece — a driver-side intermediate of the upload, charged to the
/// process's graphics footprint — until something runs, which on an idle daemon is
/// forever. This submits what is pending and waits for it, which is what retires it, so a
/// load ends at the footprint it will have after its first inference instead of above it.
///
/// The wait is the whole point and cannot be traded for a poll: staging is freed by the
/// triage a *completed* submission reaches, so a submission that is still running keeps
/// its own. What the process then holds is the footprint its first inference would have
/// left it at; the rest of the way to what the platform eventually charges is its own
/// delay in releasing freed pages, which is why [`UPLOAD_PIECE_BYTES`] is small enough for
/// the residue to be under one of those delays.
///
/// Measured on the wake background row at that piece size (resting / peak graphics MiB):
/// with this settle 465.2 / 495.9, without it 487.0 / 495.5 and 486.9 / 497.1 on two
/// takes — so it is worth 21.8 MiB of resting and costs nothing on peak, an empty
/// submission. At 128 MiB pieces it makes no difference to the reading (690.9 either way),
/// because the residue is then far above that reclaim delay. What the bound leaves behind,
/// and the sweep that chose it, are [`UPLOAD_PIECE_BYTES`]'s.
///
/// Called when a graph's last declared parameter lands, from
/// [`WgpuExecutable::note_param_written`](crate::backend::WgpuExecutable) — the end of a
/// load for the graphs a load compiles, the first inference for a deferred one, whose
/// parameters were buffered until its shapes resolved, and a mid-call rung that writes all
/// of its parameters (one submission and one wait, at a compile). Three cases end a graph's
/// upload without it: a write made while any run is on the stack, which is left to that
/// run's own submissions (`RUN_DEPTH` is process-wide, and this is the rule [`write_upload`]
/// follows too); a graph whose parameters a caller skipped as already resident, so the set
/// never completes; and a graph that declares none, which only uploads compile-time
/// constants. Each leaves at most one piece, the bound [`UPLOAD_PIECE_BYTES`] already keeps,
/// which the next submission retires.
///
/// **Once per graph, not once per call.** Deferring it to the end of a call that builds
/// several graphs — the sound half's four, at the warm `synthesis.typical` row — was built
/// and measured: 8–10 ms off the row against **80 MiB more peak**, on both the system and
/// the graphics column, and quartering the in-flight bound did not move it. What the wait
/// retires is not only the staging: a graph's buffers go back to the driver only once the
/// queue has drained, so without the wait the next graph's arena is placed beside the
/// previous one's. Memory is not a currency for buying speed, so the deferral was not kept.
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

/// Derive a scope id from a label: FNV-1a, with the low bit set so a label never
/// hashes to 0 (which means "no scope declared"), so one label names one model.
fn scope_from_label(label: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in label.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h | 1
}

/// Declare which compiles belong to one model, so a later compile of a graph with
/// the same weight layout skips re-uploading weights an earlier one already placed
/// in the shared weight buffer.
///
/// This is a *soundness* obligation, not a hint: parameter content arrives later
/// through `set_param`, so nothing in a graph establishes that two compiles' `w` are
/// the same tensor. Pass a stable label per model (a weights path works well); an
/// empty label clears the scope and makes every compile upload again. Compiles under
/// different labels each get their own weight allocation. The declaration is the
/// calling thread's, and a compile lowers on the thread that declared it.
///
/// Needs `RLX_WGPU_SHARE_WEIGHTS` left on (the default). With it at `0` there is no
/// shared buffer to skip a write into, and nothing here has any effect.
pub fn set_param_sharing_scope(label: &str) {
    let scope = if label.is_empty() {
        0
    } else {
        scope_from_label(label)
    };
    WEIGHT_SCOPE.with(|cell| cell.set(scope));
}

/// Drop every shared weight allocation, so a compile after this one uploads the
/// weights it needs and no compile skips a write. A caller that measures what a first
/// compile costs — a cold start — empties this first: an entry left by an earlier
/// compile of the same model would otherwise price the upload at nothing.
pub fn clear_shared_weights() {
    shared_weights()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

/// Whether the caller declared a sharing scope, so several compiles of one model are
/// expected to share its weights: the signal that makes the plan park them in the
/// shared weight buffer ([`Arena::from_plan_split`]).
pub fn param_sharing_declared() -> bool {
    weight_scope() != 0 && share_weights_enabled()
}

/// The current sharing scope (0 = none declared).
fn weight_scope() -> u64 {
    WEIGHT_SCOPE.with(std::cell::Cell::get)
}

/// Weight-buffer bytes and weight writes this process skipped because a compile for
/// the same [`set_param_sharing_scope`] had already placed them. Monotonic, so a
/// test takes a delta around the second compile.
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

/// The weight allocation one compile ends up bound to, plus the per-node offsets its
/// steps carry.
struct WeightAllocation {
    shards: Vec<wgpu::Buffer>,
    shard_size: usize,
    /// `Some` only for a declared scope whose entry took this compile's parameters.
    share: Option<((u64, u64), u64)>,
    offsets: HashMap<NodeId, usize>,
}

/// Where a scoped compile's parameters go in its entry, planned without changing it.
struct WeightPlacementPlan {
    /// One offset per candidate, in candidate order.
    offsets: Vec<usize>,
    /// Sizes of the shards to append, in order.
    new_shards: Vec<usize>,
    /// Per-shard byte high-water after this plan, parallel to the entry's shards
    /// followed by the appended ones.
    used: Vec<usize>,
    /// The `(name, byte length) → offset` pairs this compile places for the first time.
    placements: HashMap<(String, usize), usize>,
    shard_size: usize,
}

/// Plan one compile's placements inside `entry`: a name the entry already holds keeps
/// the entry's offset — the same offset every other compile binds it to — and a name it
/// does not hold is appended to a shard with room or to a new shard. `None` when the
/// entry cannot take the compile within [`MAX_SHARDS`], or when a compile that starts
/// the entry would not fit its whole layout in one weight buffer (the caller then keeps
/// the old spill-into-the-act-arena behaviour).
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
    // Bytes of this compile's names the entry does not hold yet: what every shard this
    // plan appends has to make room for, so one append usually takes the whole batch.
    // Distinct names only — a graph that names one tensor twice shares one placement.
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
                    // The entry's first shard keeps the geometry a compile without
                    // sharing has always had: one whole-addressed buffer. A layout
                    // larger than one buffer keeps spilling into the act arena.
                    if remaining > shard_cap {
                        return None;
                    }
                    remaining
                } else {
                    if shard_size == 0 {
                        // Fix the stripe width above every offset already placed:
                        // they all end below `used[0]`, so they keep resolving to
                        // shard 0 at the same local offset.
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

/// Evict the oldest entries of the shared weight pool until `keep` more bytes and one
/// more entry fit inside both bounds. Both callers hold the entry they are allocating for
/// out of the map while they call this, so no map key needs protecting: the buffers in use
/// are not in it.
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

/// Bind `params` to the shared entry for `scope`, appending shards for names the entry
/// does not hold yet. `None` — with the entry left exactly as it was — when this
/// compile gets its own allocation instead: an empty name cannot identify a tensor
/// across compiles, the entry cannot take the bytes within
/// [`MAX_SHARED_WEIGHT_BYTES`], its shard count would pass [`MAX_SHARDS`], or its first
/// allocation would not fit one weight buffer.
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
    // A layout that never compiles again must not hold its weight allocation for the
    // life of the process: past either bound, the oldest entries go first — never the one
    // being allocated for, whose buffers are used just below.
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

/// Give a compile its own weight buffer, exactly as it was allocated before scoped
/// sharing: each candidate takes the next aligned offset while it fits `shard_cap`, and
/// one that does not spills into the activation arena. Answers the weight-buffer bytes
/// the compile's own layout uses.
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
/// [`Arena::from_plan_split`] has always allocated — one whole-addressed shard while
/// the layout fits `shard_cap`, a shard per cap-sized stripe otherwise. The caller
/// derives the shard size from the same [`bound_stripes`] count itself.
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
    // Default on (OOM mitigation). Set RLX_WGPU_SHARE_WEIGHTS=0 to force
    // fresh allocations per compile. Prefer env registry flag when set to
    // truthy; treat explicit "0"/"false"/"off" as disable.
    match mahbot_rlx_ir::env::var("RLX_WGPU_SHARE_WEIGHTS") {
        Some(v) => {
            let t = v.trim();
            !(t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off"))
        }
        None => true,
    }
}

/// Byte end (exclusive) of an f16 shadow write for a slot starting at
/// `f32_byte_offset` with `f32_byte_len` bytes of f32 payload.
/// wgpu requires `queue.write_buffer` sizes to be 4-byte aligned; odd
/// f16 element counts are zero-padded by two bytes in `write_f32`.
fn f16_shadow_write_end(f32_byte_offset: usize, f32_byte_len: usize) -> usize {
    let f16_off = f32_byte_offset / 2;
    let f16_bytes = (f32_byte_len / 4) * 2;
    let padded = (f16_bytes + 3) & !3;
    f16_off + padded
}

/// Bytes of slack the f16 mirror carries past the last planned upload, so a
/// weight window — which starts at a 256-byte-aligned offset and reads a few bytes
/// past the data — still fits a mirror whose last weight ends on the buffer's last
/// byte. Two alignment steps cover both ends of `f16_weight_bind_range`'s
/// rounding. Sized in [`Arena::from_plan`], allocated in `F16Mirror::get`.
const F16_MIRROR_WINDOW_SLACK: usize = 2 * 256;

/// Size the f16 side buffer so every planned slot's padded upload fits.
fn f16_shadow_arena_size(plan: &MemoryPlan) -> usize {
    plan.assignments
        .values()
        .map(|a| f16_shadow_write_end(a.offset, a.size))
        .max()
        .unwrap_or(0)
        .max(1)
}

/// Whether this device and geometry admit an f16 mirror at all. This is the guard
/// that refuses one, and a reader cannot widen it, so allocating lazily never
/// becomes a way around the refusal. `disabled` is `RLX_WGPU_NO_F16_SHADOW`.
fn mirror_admitted(
    features: wgpu::Features,
    max_buf: usize,
    sharded: bool,
    disabled: bool,
) -> bool {
    features.contains(wgpu::Features::SHADER_F16)
        && !disabled
        // VirtIO / DX12 often expose only ~2 GiB buffers *and* a small total GPU
        // budget — a full-size f16 mirror OOMs next to weights.
        && max_buf > (2usize << 30)
        // Discrete Vulkan/DX12 Kitten paths host Int8 dequant and do not need a
        // 2 GiB f16 mirror — that alone OOMs 12 GiB cards next to a sharded act
        // arena. Skip unless `RLX_WGPU_F16_WEIGHTS=1`.
        && (!sharded
            || mahbot_rlx_ir::env::flag("RLX_WGPU_F16_WEIGHTS")
            || !crate::device::coop_discrete_backend())
}

/// Whether a node at `off` with `len` bytes has its whole f16 image inside a
/// `mirror_bytes`-byte mirror. A weight-buffer offset lives in another byte space,
/// which the mirror is not laid out against, so it never fits.
fn f16_range_fits(off: usize, len: usize, mirror_bytes: usize) -> bool {
    !is_weight_off(off) && (off / 2).saturating_add(len / 2) <= mirror_bytes
}

/// Bytes reserved at the end of every shard for cross-stripe staging copies.
/// Tensors are never placed here; ops that bind a shard can stage outliers into
/// this zone without clobbering live activations.
///
/// Must fit the largest tensor still staged through the arena.
/// Qwen3-0.6B tied lm_head/embedding is ~594 MiB F32; keep headroom above that
/// so NVIDIA's ~2 GiB storage-bind path can stage weight-buffer params into the
/// act window. Override with `RLX_WGPU_SHARD_STAGE_MIB` (KittenTTS defaults to
/// 64 on discrete wgpu so long-wave plans do not snap into multi-×4 GiB OOM).
pub const SHARD_STAGE_RESERVE: usize = 768 * 1024 * 1024;

/// Upper bound on how many stripes one arena may be split into.
///
/// Striping exists to get past `max_buffer_size`, so an adapter on its real
/// limits produces a handful of stripes — `size / max_buffer_size`. The lever
/// that makes the striping path testable, `RLX_WGPU_SHARD_CAP_MIB`, can instead
/// ask for thousands: a 4 GiB arena at a 1 MiB cap is 4096 buffers. That geometry
/// does not make the graph run — it multiplies bind windows, staging copies and
/// shader compilations until the host cannot keep up. Measured on one host: the
/// watchdog hung five times in a day while this backend's suite was run under a
/// few-MiB cap plus the sharding levers, every crash report showing that suite's
/// test binary alive with several Metal shader compilers.
///
/// So the count is bounded at the decision point, before the buffers it bounds
/// are created — the activation arena's own, and the parked weight buffer's (the
/// latter after the activation arena exists, but before any weight buffer does).
/// Tens of stripes stay usable (a 4 MiB cap on a 76 MiB arena is 19); a cap that
/// would explode the geometry is refused loudly and cheaply instead.
pub const MAX_SHARDS: usize = 64;

/// The stage reserve a small budget gets: the bound `from_compact_plan_split` caps the
/// reserve at on ≤ 2 GiB-buffer adapters (VirtIO, DX12 WARP), where a full 768 MiB on top
/// of a nearly-full arena does not fit.
pub const SMALL_STAGE_RESERVE: usize = 64 * 1024 * 1024;

/// The widest operand the elementwise staging arms will copy — `Compare`, `Where` and
/// `Fma` refuse one past it in `compile/lower.rs` — and therefore the tail a split arena
/// books when it parks a non-packed parameter in the weight buffer.
///
/// An op that binds the activation arena reaches a parameter in the weight buffer only
/// through a copy into the arena's tail — or into a stripe's reserve, once the arena is
/// striped — so a parameter past this width is kept in the activation arena while the two
/// still fit one bind window, and this floor is booked only by a graph that parks
/// something narrower.
///
/// Packed `U8`/`I8` parameters are exempt: the arms that read one bind the weight buffer
/// directly instead of copying (the fused GEMV, the packed gather, `DequantMatMul`), and
/// the generic host route refuses a raw-stored encoding outright ([`unstageable_reason`]).
/// So a graph that parks only packed parameters books no floor, and an op that stages a
/// packed parameter into the tail instead is not covered by one — such an op has to be
/// added to that refusal.
pub(crate) const STAGED_OPERAND_MAX: usize = 64 * 1024 * 1024;

/// Effective stage reserve (see [`SHARD_STAGE_RESERVE`]).
pub fn shard_stage_reserve() -> usize {
    if let Some(raw) = mahbot_rlx_ir::env::var("RLX_WGPU_SHARD_STAGE_MIB") {
        if let Ok(mib) = raw.parse::<usize>() {
            return (mib.max(1) * 1024 * 1024).min(SHARD_STAGE_RESERVE);
        }
    }
    SHARD_STAGE_RESERVE
}

/// The cap a region is striped at on an adapter whose `max_buffer_size` is this: the
/// adapter's own limit rounded down to the 256-byte multiple every shard offset is placed
/// at. Pure, so the bound [`MAX_SHARDS`] is checked against is decidable without a device —
/// [`effective_shard_cap`] is the lesser of this and `RLX_WGPU_SHARD_CAP_MIB`.
pub(crate) fn shard_cap_for(max_buffer_size: u64) -> u64 {
    max_buffer_size / 256 * 256
}

/// Device shard capacity, honouring `RLX_WGPU_SHARD_CAP_MIB`.
///
/// The real cap is the adapter's `max_buffer_size` (4 GiB on discrete Vulkan,
/// smaller on Apple). Testing the striping path therefore meant building a plan
/// larger than that — `sharded_arena.rs` asked for `shard_cap * 2`, which on a
/// 4 GiB-limit adapter snapped to three 4 GiB buffers and died with
/// `wgpu error: Out of Memory`. The test passed on Apple only because its
/// smaller `max_buffer_size` happened to fit in unified memory.
///
/// A path that can only be exercised by allocating 12 GiB is a path that does
/// not get exercised — and this one carries a standing warning that sharded
/// arenas have produced *silently wrong results*. Allowing the cap to be lowered
/// makes striping testable on any device at kilobyte scale.
///
/// Clamped to the device limit: this can only make shards SMALLER, so it can
/// never be used to exceed what the adapter actually supports.
///
/// How far it may be lowered is bounded by [`MAX_SHARDS`]: a cap that would split
/// an arena into more stripes than that is refused at plan time — before the
/// buffers it bounds are created — rather than realized.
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

/// Whether the informational sharding diagnostics should print.
///
/// `RLX_WGPU_QUIET_SHARD` suppresses only these logs — never the warning that an
/// opt-in striping decision produced a knowingly wrong configuration
/// ([`Arena::refuse_or_warn_about_sharding`]), which is emitted every time, and
/// never [`bound_stripes`], which is a refusal.
///
/// Its own description — the registry summary in `mahbot_rlx_ir`'s
/// `env_registry_data.inc.rs` —
/// still reads as though it could silence that warning. The two are meant to read
/// the same, so the correction lives here rather than there.
fn shard_log() -> bool {
    !mahbot_rlx_ir::env::flag("RLX_WGPU_QUIET_SHARD")
        && (mahbot_rlx_ir::env::flag("RLX_WGPU_DEBUG")
            || mahbot_rlx_ir::env::flag("RLX_WGPU_SHARD_LOG"))
}

/// Buffers a `size`-byte region is split into at `cap` — the arithmetic every
/// allocation branch, and the parked weight buffer, shares.
///
/// Pure by design, so the bound ([`MAX_SHARDS`], applied by the callers where the
/// buffers it bounds do not exist yet) is decidable without a device and the
/// geometry table is testable where no GPU is involved.
fn shard_count(size: usize, cap: usize) -> usize {
    size.div_ceil(cap.max(1))
}

/// Bound the stripe count of a `size`-byte region about to be split at `cap`, and
/// return that count. Past [`MAX_SHARDS`] it refuses loudly instead, naming the
/// region, the count, the cap and the lever that reached it: the geometry that took
/// a host down here does not make the graph fit, it multiplies buffers, bind
/// windows, staging copies and kernel compilations until the machine cannot keep up.
///
/// Both callers apply it at their decision point, before creating the buffers it
/// bounds — the activation arena's own, and the parked weight buffer's. It is never
/// applied to a virtual bind-stripe geometry, which allocates one buffer.
///
/// Deliberately not gated on `RLX_WGPU_ALLOW_SHARD`: that opt-in downgrades the
/// *wrongness* warning to continue-and-warn, and it must not also downgrade a
/// bound into "compile until the machine gives up".
fn bound_stripes(what: &str, size: usize, cap: usize) -> usize {
    let shards = shard_count(size, cap);
    if shards <= MAX_SHARDS {
        return shards;
    }
    let size_mib = size as f64 / (1024.0 * 1024.0);
    let cap_mib = cap as f64 / (1024.0 * 1024.0);
    panic!(
        "mahbot-rlx-wgpu: REFUSED (pathological stripe geometry): {what} is {size_mib:.1} MiB and would \
         be striped into {shards} buffers of {cap_mib:.2} MiB — over the {MAX_SHARDS}-stripe \
         bound.\n\
         \x20 A cap this small does not make the graph fit; it multiplies buffers, bind windows, \
         staging copies and kernel compilations until the machine cannot keep up.\n\
         \x20 The cap is RLX_WGPU_SHARD_CAP_MIB where that lever set one, and the adapter's own \
         max_buffer_size otherwise: raise or unset the lever if it is the cap, or keep the largest \
         intermediate under it."
    );
}

/// The allocated-buffer geometry of a logical arena at these caps, with the
/// stripe bound ([`MAX_SHARDS`]) already applied.
///
/// Pure — no device — so the decision is testable where no GPU is involved, and
/// it is the *one* place the activation arena's bound is asked. Asking it of
/// [`ArenaStripes::Physical`] only is the point: that is the only geometry that
/// allocates more than one buffer. A virtual bind-stripe geometry is one buffer
/// however many bind-sized windows its size spans, so counting the bind
/// dimension there would refuse a working arena on an adapter whose
/// `max_buffer_size` exceeds 64× its storage-bind limit.
#[derive(Debug, PartialEq, Eq)]
enum ArenaStripes {
    /// One buffer, addressed whole (`shard_size == 0`) or in bind-sized windows.
    One { shard_size: usize },
    /// `shards` buffers of `shard_cap` bytes each.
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

/// Bytes one parameter occupies in the parked weight buffer: packed U8/I8 keep
/// their own byte per element, every other encoding is widened to one f32 lane
/// there. One function, because `from_plan_split` places the parameters and the
/// stageability rule asks about the slot they got.
pub(crate) fn weight_param_bytes(dt: mahbot_rlx_ir::DType, ne: usize) -> usize {
    if matches!(dt, mahbot_rlx_ir::DType::U8 | mahbot_rlx_ir::DType::I8) {
        ne * dt.size_bytes()
    } else {
        ne * 4
    }
}

/// An activation's slot in the f32-uniform arena: four bytes an element, or
/// two for a half-packed one (`unfuse::pack_half_activations`), in words.
fn act_slot_bytes(node: &mahbot_rlx_ir::Node) -> usize {
    let ne = node.shape.num_elements().unwrap_or(0).max(1);
    if crate::unfuse::is_half(node) {
        (ne * 2).div_ceil(4) * 4
    } else {
        ne * 4
    }
}

/// The bytes a node's slot actually holds — [`act_slot_bytes`], except that a complex
/// tensor keeps every lane (`C64` two words, `C128` four) instead of one, and an empty
/// tensor holds nothing (the planner still gives it a word; this record must not). What
/// `compile` writes as the slot's length and what a scratch claim for a copy of that
/// slot must book, from one expression.
pub(crate) fn actual_slot_bytes(node: &mahbot_rlx_ir::Node) -> usize {
    let Some(ne) = node.shape.num_elements() else {
        return 0;
    };
    if ne == 0 {
        0
    } else if node.shape.dtype().is_complex() {
        ne * node.shape.dtype().size_bytes()
    } else {
        act_slot_bytes(node)
    }
}

/// The slot the plan assigned each node — the bytes a staged read of that node's
/// operand has to fit.
///
/// Its own function because [`Arena::lens`] cannot answer it: `lens` starts as these
/// numbers and is then overwritten with each node's *actual* byte length
/// (`Arena::set_actual_len`) once the arena exists — `elems * arena_elem_bytes(dtype)`.
fn plan_node_slots(plan: &MemoryPlan) -> HashMap<NodeId, usize> {
    plan.assignments
        .iter()
        .map(|(id, a)| (*id, a.size))
        .collect()
}

/// The node whose bytes `node`'s arena offset falls in — the planner's own view chain
/// (`mahbot_rlx_compile::memory`'s `resolve_view_root`), so the record and the plan cannot
/// disagree about which storage a view lives in.
///
/// [`mahbot_rlx_compile::memory::is_pure_view`] is that chain without `KvAppend`, which it
/// excludes because the backend must still *write* the appended row. The append still
/// aliases `cache` (input 0) at offset 0, so a view above one reads the cache's bytes and
/// has to be bounded by them.
fn storage_root<'a>(graph: &'a Graph, node: &'a mahbot_rlx_ir::Node) -> &'a mahbot_rlx_ir::Node {
    let mut root = node;
    while mahbot_rlx_compile::memory::is_pure_view(graph, root)
        || matches!(root.op, mahbot_rlx_ir::Op::KvAppend { .. })
    {
        root = graph.node(root.inputs[0]);
    }
    root
}

/// Whether `id`'s bytes are a parameter's: an `Op::Param`, or a node living in one's
/// storage ([`storage_root`]). Asked where the arena's own answer is not enough — see
/// [`first_unrecorded_parameter`].
pub(crate) fn is_parameter_storage(graph: &Graph, id: NodeId) -> bool {
    matches!(
        storage_root(graph, graph.node(id)).op,
        mahbot_rlx_ir::Op::Param { .. }
    )
}

/// The first operand that is a parameter's storage — by the graph — for which `record`
/// has nothing to say, or `None` when it answers for every one of them.
///
/// The plan-time check asks this of the arena's record, and refuses what it finds: an
/// arena that was never recorded answers `None` for *every* offset, and there an operand
/// would read as an activation and be measured against nothing. Refusing is the safe
/// default for a decision the arena cannot answer, and it is the one this function makes
/// where the shared walk ([`first_unstageable_parameter_operand`]) cannot: that walk reads
/// an offset the record does not name as a fit, and this refuses it.
///
/// Pure — the graph the check already holds and the arena's map — so it is pinned without
/// a device: `an_unrecorded_parameter_is_not_an_activation`.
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

/// What a *parameter's* storage holds from a byte offset on: the bytes a staged read of
/// an operand there has to fit, and the encoding that parameter was declared with, where
/// the record can attribute one to that offset.
///
/// The key is the byte offset alone, so the entry cannot say whether a read there is the
/// parameter's: an offset a parameter's storage starts at is also where a released slot a
/// later plan put to other use can begin. A caller must know the operand *is* a
/// parameter's storage — the graph at plan time
/// ([`first_unstageable_parameter_operand`]), the carried flag at run time
/// ([`first_unstageable_operand`]) — before asking the record about it.
///
/// The encoding is here because the structural host steps carry element counts rather
/// than shapes (`scan_host::assert_read_fits`), so the refusal they raise cannot read the
/// operand's declared encoding off the operand itself — it names the parameter's real one
/// from this record, which is the same declaration the bytes were sized from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ParamStorage {
    /// Bytes available at the offset, to the end of the parameter's storage. Where two
    /// parameters' storages reach one offset, this is the tighter of the two — the safe
    /// direction for a read whose owner the key cannot say.
    pub bytes: usize,
    /// The declared `DType` of the parameter whose storage the entry bounds, or `None`
    /// where the offset is claimed by two parameters' storages at once. The record is
    /// keyed by offset alone, so it cannot say which of them a read there belongs to, and
    /// an entry that cannot attribute an encoding names none rather than the co-located
    /// parameter's.
    pub dtype: Option<mahbot_rlx_ir::DType>,
}

/// `(byte offset, what a parameter's storage holds there)` for every offset where such
/// storage starts, by the rule [`Arena::record_param_storage`] documents.
///
/// Pure — a graph and the three maps the arena holds — so the rule can be pinned without
/// a device: `a_shrinking_view_does_not_lower_the_parameters_bound` and
/// `an_offset_two_parameters_reach_names_no_encoding`.
fn param_storage_bounds(
    graph: &Graph,
    offsets: &HashMap<NodeId, usize>,
    weight_offsets: &HashMap<NodeId, usize>,
    plan_slots: &HashMap<NodeId, usize>,
) -> Vec<(usize, ParamStorage)> {
    // Where a node's bytes are: the activation arena, or — tagged — the weight buffer,
    // which is the same choice `Arena::offset` makes.
    let storage = |id: NodeId| -> Option<usize> {
        weight_offsets
            .get(&id)
            .map(|w| tag_weight_off(*w))
            .or_else(|| offsets.get(&id).copied())
    };
    let mut bounds: HashMap<usize, ParamStorage> = HashMap::new();
    // The parameter that first claimed each offset: a second, different one at the same
    // key — a view placed past its own root's slot lands on another parameter's start —
    // means the entry can no longer say whose storage a read at that offset reads.
    let mut owners: HashMap<usize, NodeId> = HashMap::new();
    for node in graph.nodes() {
        let root = storage_root(graph, node);
        if !matches!(root.op, mahbot_rlx_ir::Op::Param { .. }) {
            continue;
        }
        // A node the plan did not place (an elided transpose, say) has no storage.
        let (Some(off), Some(root_off)) = (storage(node.id), storage(root.id)) else {
            continue;
        };
        // What the parameter's storage holds from `off` on: a parked one is sized by the
        // weight buffer's own rule ([`weight_param_bytes`], the function that placed it),
        // one in the activation arena by the plan's slot. No slot on record asks with 0,
        // the safe default: nothing fits a zero-byte slot, so such an operand is refused
        // rather than assumed wide.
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
                    // Only while the key still has one claimant: once two parameters have
                    // reached it, the silence about the encoding is final.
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

/// Why the generic host route cannot stage a parameter operand — one variant per way the
/// bytes it reads and the bytes the parameter was given can disagree, plus the one way
/// the question cannot be answered at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unstageable {
    /// `set_param_typed` has no arm for the encoding, so the arena never receives
    /// the parameter and every lane the route reads is unwritten.
    NoUploadArm,
    /// The upload's raw arm keeps the operand's own bytes — one or two per element —
    /// while the route reads four.
    StoredRaw,
    /// The upload widens the operand to one f32 lane per element, while the route
    /// sizes its read from a declared element wider than that lane.
    DeclaredWiderThanALane,
    /// The slot the plan gave the operand is narrower than the four bytes per
    /// element the route reads.
    SlotTooNarrow,
    /// The arena holds no record of where this parameter's storage starts, so there is
    /// nothing to measure the read against — it was built without
    /// [`Arena::record_param_storage`].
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

/// Why the generic host route cannot stage a parameter operand of `dt` with `ne`
/// elements whose storage the arena's record says holds `slot_bytes` from its offset on,
/// or `None` when it can.
///
/// That route transfers `max(ceil(size_bytes / 4), ne)` f32 lanes per operand
/// (`mahbot_rlx_gpu_host::run_host_op_packed_cached` sizes the read from the declared
/// shape), so a parameter is stageable exactly where the bytes it reads really are
/// one f32 lane per element — in what the typed upload stored, and in the storage it was
/// given. An operand with no elements is no read at all and is never refused.
///
/// `slot_bytes` is what the storage itself was given, and it is the number the two-byte
/// encodings turn on: the flat plan sizes a non-F32 `Param` at its native width
/// (`mahbot_rlx_compile`'s `node_slot_bytes`), while `from_plan_split` — the plan the
/// geometries this rule is about use — gives every parameter it places in the
/// activation arena four bytes per element (the ones it parks are sized by the weight
/// buffer's own rule, [`weight_param_bytes`], and the encodings where those two
/// disagree — packed `U8`/`I8` — are decided by the dtype arms below, before the slot is
/// read). It is not `Arena::lens`, which `compile_static_inner` overwrites with the
/// node's actual byte length: the callers ask the arena's record instead
/// (`Arena::param_storage_at` — see [`plan_node_slots`] for the numbers it holds).
///
/// Which encodings the upload stores as one lane is `set_param_typed` in
/// `mahbot-rlx-runtime/src/backend/wgpu_backend.rs`: this crate sits below it
/// and cannot call it, so a change there has to be mirrored here.
/// `tests/ceiling_stageable.rs` runs a parked parameter through that arm end to end.
pub(crate) fn unstageable_reason(
    dt: mahbot_rlx_ir::DType,
    ne: usize,
    slot_bytes: usize,
) -> Option<Unstageable> {
    use mahbot_rlx_ir::DType::*;
    // The transfer, in bytes, as `mahbot_rlx_gpu_host` sizes it. Zero elements is a
    // zero-byte read, which nothing can be read past.
    let read = 4 * (dt.size_bytes().saturating_mul(ne)).div_ceil(4).max(ne);
    if read == 0 {
        return None;
    }
    // Exhaustive on purpose: a new encoding has to be decided here rather than fall
    // through to a verdict nobody checked.
    match dt {
        // One f32 lane per element, and a declared element no wider than that lane.
        F32 | I32 | U32 | F16 | Bool => {}
        F64 | I64 => return Some(Unstageable::DeclaredWiderThanALane),
        U8 | I8 | BF16 => return Some(Unstageable::StoredRaw),
        I16 | C64 | C128 => return Some(Unstageable::NoUploadArm),
    }
    (slot_bytes < read).then_some(Unstageable::SlotTooNarrow)
}

/// [`unstageable_reason`]'s dtype half alone, for a caller that has no plan yet —
/// the lowering's peel runs before the planner, so it has no slot to judge. `None`
/// when no dtype arm refuses the storage, i.e. when the widest possible slot would
/// make it readable.
///
/// Deliberately [`unstageable_reason`]'s verdict and not
/// `param_lane_readable`'s: the two are opposite on exactly `F64`/`I64`, which the
/// latter widens to one f32 lane per element and accepts. A caller with no record
/// to judge wants the answer that keeps the copy, so this is the conservative one
/// of the pair — not a mismatch to be reconciled in either direction.
///
/// A parameter whose declared dtype stores fewer than the four bytes per element a
/// device step reads (`StoredRaw`: `U8`/`I8`/`BF16`) can never be read as lanes
/// whatever its slot, and neither can one with no typed upload arm at all
/// (`NoUploadArm`).
pub(crate) fn unstageable_by_dtype(dt: mahbot_rlx_ir::DType) -> Option<Unstageable> {
    // `usize::MAX` because the width arm is not the question here: a dtype-only verdict
    // never depends on the slot.
    unstageable_reason(dt, 1, usize::MAX)
}

/// `unstageable_reason`'s question about one operand whose storage the record bounds at
/// `off`, or `None` when the record names no parameter's storage there.
fn unstageable_at(
    record: &HashMap<usize, ParamStorage>,
    off: usize,
    dt: mahbot_rlx_ir::DType,
    ne: usize,
) -> Option<Unstageable> {
    let slot = record.get(&off)?.bytes;
    unstageable_reason(dt, ne, slot)
}

/// The first operand the plan-time route check must judge: the first that is a
/// parameter's storage — or a view of one, by the graph — whose staged read the
/// record cannot bound, or `None` when every such operand fits. `operands` yields
/// `(node id, byte offset, dtype, elements)`.
///
/// The graph is what lets this walk ask the record without a carried verdict: the
/// record is keyed by byte offset alone, so an operand that is neither a parameter nor
/// a view of one — an activation a later plan put on a released slot, say — would
/// otherwise be judged against a bound that is not about it. Skipping one hides no
/// overrun: these plans size every non-parameter node at one f32 lane per element, so
/// an activation's staged read always fits.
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

/// The same walk at the route's own staging point, where the graph is not at hand:
/// `param_operands[k]` is whether the graph called operand `k` a parameter's storage,
/// recorded when the step was emitted (`lower::host_op_step` and the structural host
/// arms). An operand the graph did not is not judged, so the two walks reach the same
/// verdict. `operands` yields `(byte offset, dtype, elements)` — one entry per flag, a
/// count that is asserted rather than quietly truncated.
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

/// The one refusal for a parameter operand the host route must not stage —
/// [`unstageable_reason`], from the plan-time check and the runtime backstop alike.
/// `operand` names it as that caller can, and `dtype` is its declared encoding where the
/// caller knows one. `None` says the arena's record cannot attribute an encoding to that
/// offset (two parameters' storages reach it), and the message then leaves the encoding
/// out rather than stating the co-located parameter's.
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

/// Re-place unique buffer slots so no slot crosses a shard boundary.
/// Preserves shared offsets (true reuse); may insert padding gaps and grow
/// `arena_size`. Tail bytes past the last slot (scratch) are preserved.
///
/// Each stripe keeps `stage_reserve` free at its end for staging.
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

    // Place slots in the order they are first *used*, not in the order the
    // planner happened to lay them out.
    //
    // This is what keeps an op's operands in one stripe. A kernel binds a
    // single stripe, so when a convolution's input and output land either side
    // of a boundary the input reads as zero — silently, with a result that
    // looks real. Ordering by original offset made that likely: a 3.5 MiB graph
    // input assigned a high offset was pushed into stripe 1 while the 864 MiB
    // tensor consuming it sat in stripe 0, purely because of where the planner
    // had put them.
    //
    // First-use order groups tensors that are alive together, which is exactly
    // the set an op touches at once. It is a heuristic, not a guarantee — a
    // single op whose operands exceed one stripe cannot be satisfied by any
    // ordering — so the compile-time check in `lower.rs` still runs and still
    // refuses rather than computing something plausible.
    let mut first_use: HashMap<usize, usize> = HashMap::new();
    for (step, id) in plan.schedule.iter().enumerate() {
        if let Some(a) = plan.assignments.get(id) {
            first_use.entry(a.offset).or_insert(step);
        }
    }
    let unscheduled = plan.schedule.len();
    let mut ordered: Vec<(usize, usize)> = slot_size.into_iter().collect();
    // Ties and anything absent from the schedule fall back to offset order, so
    // the placement stays deterministic.
    ordered.sort_by_key(|(off, _)| (*first_use.get(off).unwrap_or(&unscheduled), *off));

    let mut remap: HashMap<usize, usize> = HashMap::with_capacity(ordered.len());
    let mut cursor = 0usize;
    for (old_off, size) in ordered {
        if size > shard_cap {
            panic!(
                "mahbot-rlx-wgpu: tensor slot at byte {old_off} is {size} bytes \
                 ({:.2} GiB) — exceeds a whole buffer ({:.2} GiB shard cap). A \
                 single tensor cannot exceed one buffer; chunk the oversized op \
                 over its output dimension at the graph level.",
                size as f64 / (1u64 << 30) as f64,
                shard_cap as f64 / (1u64 << 30) as f64,
            );
        }
        cursor = cursor.div_ceil(16) * 16;
        let local = cursor % shard_cap;
        // A slot that fits a whole buffer but not the reserve-trimmed `usable`
        // zone (e.g. this model's ~2 GiB stacked 256-expert MoE codes, which is
        // read only via host-delegate COPY, never bound as a >usable storage
        // buffer) gets its OWN dedicated shard: start on a fresh shard boundary so
        // it can use the full buffer, and push the next slot to the following
        // shard. The stage reserve only matters for shards that hold staged ops.
        if size > usable {
            if local != 0 {
                cursor = cursor.div_ceil(shard_cap) * shard_cap;
            }
            remap.insert(old_off, cursor);
            cursor += size;
            cursor = cursor.div_ceil(shard_cap) * shard_cap;
            continue;
        }
        // Jump to next stripe when the slot would enter the stage reserve or
        // cross a hard shard boundary.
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

    // Preserve scratch / padding past the last assigned slot.
    //
    // Scratch MAY live in the per-stripe stage reserve (that zone exists for
    // staging copies). Do **not** open a brand-new empty shard just to host
    // tail bytes — that turned a ~3 GiB KittenTTS wave arena into 2×4 GiB
    // buffers (8 GiB) and is an easy GPU OOM on 8–16 GiB cards.
    cursor = cursor.div_ceil(16) * 16;
    if tail_extra > 0 {
        let local = cursor % shard_cap;
        // Jump only when even usable+reserve (the full stripe) can't hold it.
        if local.saturating_add(tail_extra) > shard_cap {
            cursor = cursor.div_ceil(shard_cap) * shard_cap;
        }
        cursor = cursor.saturating_add(tail_extra);
    }
    // Pad to the end of the *current* stripe when we still sit in the data
    // zone, so that stripe keeps its stage reserve. If we're already in the
    // reserve (or exactly on a boundary), keep the exact byte size — the
    // last physical buffer is allocated as `(size - begin).min(shard_cap)`.
    let local = cursor % shard_cap;
    if local > 0 && local <= usable {
        cursor = cursor.div_ceil(shard_cap) * shard_cap;
    }
    // The round-up belongs here, on the value the buffer is allocated at, not
    // only on the plan handed in: every re-pack below rewrites `arena_size`, and
    // a tail left off a 16-byte multiple ends the last shard mid-group, where the
    // one-row packed multiply's 16-byte weight window refuses to be cut
    // (`gguf_gpu::gemv_weight_window`).
    plan.arena_size = cursor.max(1).next_multiple_of(16);
}

fn snap_plan_to_shards(plan: &mut MemoryPlan, shard_cap: usize) {
    snap_plan_to_shards_ex(plan, shard_cap, shard_stage_reserve());
}

#[cfg(test)]
mod shard_pack_tests {
    use super::*;
    use mahbot_rlx_ir::NodeId;

    #[test]
    fn snap_plan_keeps_slots_out_of_stage_reserve() {
        // Cap smaller than SHARD_STAGE_RESERVE → usable collapses to 256 bytes.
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
        // Last stripe may be partial when scratch sits in the stage reserve.
        assert!(plan.arena_size >= usable);
    }

    /// The one-row multiply cuts its weight window on a 16-byte boundary
    /// (`gguf_gpu::gemv_weight_window`), so the buffer it binds must end on one.
    /// The tail case is the one a slot-only round-up misses: a tail that stays in
    /// the stage reserve keeps the exact cursor, which a scratch/tail length can
    /// leave off 16.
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
        // Mimic KittenTTS wave: ~3 GiB of tensors + modest scratch under a
        // ~4 GiB shard. Old packing opened a second full 4 GiB stripe for the
        // tail → 8 GiB GPU alloc (OOM risk). Scratch must stay in-stripe.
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

/// The arena's byte width of one element of `dt`: one f32 lane for every
/// real/int/bool dtype, the dtype's own width only for complex.
///
/// The arena is f32-**uniform**: every real/int/bool tensor occupies one f32 lane
/// per element whatever its dtype says, and only complex genuinely spans several
/// (C64 = 2 lanes, C128 = 4). `DType::size_bytes` is therefore the wrong stride for
/// everything but complex — it would stride an F16 cache by 2 bytes through a
/// buffer laid out 4 bytes per element and leave half the row stale. This is the one
/// rule behind [`kv_row_bytes`], a node's actual byte length, and every copy that
/// moves whole f32 words.
pub(crate) fn arena_elem_bytes(dt: mahbot_rlx_ir::DType) -> usize {
    if dt.is_complex() { dt.size_bytes() } else { 4 }
}

/// One KV cache row's byte length along `axis`: the trailing extents times
/// [`arena_elem_bytes`] of the cache's dtype. The append's lowering and its
/// in-place placement both read this, so they cannot disagree about a row's width.
pub(crate) fn kv_row_bytes(shape: &Shape, axis: usize) -> usize {
    let elems: usize = (axis + 1..shape.rank())
        .map(|i| shape.dim(i).unwrap_static())
        .product::<usize>()
        .max(1);
    elems * arena_elem_bytes(shape.dtype())
}

/// The byte offset an append writes its row to, from the append node's own plan
/// offset — the one spelling the lowering's copy and the placement's move share.
pub(crate) fn kv_row_dst(base: usize, pos: usize, row_bytes: usize) -> usize {
    base + pos * row_bytes
}

/// The rows an append writes, one per index of the dims before `axis`: 1 for a one-cache
/// decode, the lane count for a decode of independent lanes. [`kv_row_bytes`]'s companion.
pub(crate) fn kv_row_outer(shape: &Shape, axis: usize) -> usize {
    shape.dims()[..axis]
        .iter()
        .map(|d| d.unwrap_static())
        .product::<usize>()
        .max(1)
}

/// The f16 mirror of the arena — the f16 shadow a matmul weight is read from: a
/// second buffer holding an f16 image of the values uploaded into the f32 arena,
/// at half the byte offset (`f16_off = f32_off / 2`), so a multiply with an
/// f16-typed weight reads it at half the bandwidth.
///
/// **Planned at construction, allocated by the first reader**, and this type is
/// what keeps that honest: a graph whose selected steps never read the mirror
/// never allocates one, which is most of them. The readers are `MatmulCompute::F16`
/// — the one arm `compile::lower` *selects* on `param_fits_f16_mirror` — and the
/// cooperative families `Coop16` / `CoopF16F32Acc` / `CoopF16Vk`, plus `F16W`
/// under `RLX_WGPU_F16_WEIGHTS`, which merely *require* it when they build their
/// bind group, together with the f16 pre-pass that feeds them. Each takes the
/// buffer from [`Arena::f16_mirror`] at that moment and nothing else ever asks.
///
/// *Admission* and *size* are frozen at construction; the contents are not.
///
/// * Admission is [`Arena::from_plan`]'s — `SHADER_F16`, no
///   `RLX_WGPU_NO_F16_SHADOW`, a `max_buffer_size` above 2 GiB, and not a sharded
///   arena on a discrete adapter. A reader never widens it, so lazily allocating
///   cannot become a way around a refusal: [`Self::get`] answers `None` exactly as
///   the absent buffer used to.
/// * Size is planned because `param_fits_f16_mirror` answers a route decision
///   from it, and that decision is taken during lowering — before any reader
///   asks, so before there is an allocation to read a size from.
/// * Contents are the uploads made *after* the first reader asked. Every reader
///   asks during compile, before any `write_f32` upload, so a mirror that exists
///   holds every value written through [`Arena::write_f32`].
pub(crate) struct F16Mirror {
    /// The planned byte size, `None` when this arena refuses a mirror at all.
    planned: Option<usize>,
    /// The buffer itself, created by the first reader.
    buffer: OnceLock<wgpu::Buffer>,
}

impl F16Mirror {
    /// A mirror of `size` bytes, to be allocated by the first reader.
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

    /// The mirror, materialised now. Every caller of this is a reader; writers go
    /// through [`Self::allocated`], so an upload alone never creates the buffer.
    /// The device is the caller's: this backend has one process-global device, so
    /// the first caller's is every caller's.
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

    /// The mirror only if a reader has already materialised it.
    fn allocated(&self) -> Option<&wgpu::Buffer> {
        self.buffer.get()
    }
}

/// One contiguous *logical* arena + per-node byte offsets. Lives for the
/// entire executable graph's lifetime.
///
/// When the planned size exceeds wgpu `max_buffer_size` (~4 GiB), the
/// logical range is striped across [`Self::extra_shards`] physical buffers
/// of [`Self::shard_size`] bytes each (`buffer` is shard 0). Bind helpers
/// map a window onto one shard and report a byte `rebase` so uniform
/// offsets stay relative to the bound range.
pub struct Arena {
    /// Shard 0 (or the only buffer when unsharded).
    pub buffer: wgpu::Buffer,
    /// Shards 1..N-1 when the logical arena exceeds `max_buffer_size`.
    pub extra_shards: Vec<wgpu::Buffer>,
    /// Bytes per shard (0 = unsharded single buffer of [`Self::size`]).
    pub shard_size: usize,
    /// The f16 mirror of the values uploaded through [`Arena::write_f32`], at half
    /// the byte offset. Planned here, allocated by the first reader — see
    /// [`F16Mirror`] for what keeps one alive.
    pub(crate) f16_mirror: F16Mirror,
    /// Optional PACKED-BF16 weight side-buffer (raw bf16 bits, 2 per u32
    /// word). Holds `Op::MatMul` weight params whose IR dtype is BF16 that
    /// would otherwise widen to f32 in `buffer`. A param's packed bytes sit at
    /// its own ARENA BYTE OFFSET (the planner gives a BF16 param a native
    /// 2 B/elem slot, so those ranges never overlap), and `matmul_bf16w` reads
    /// B at `b_off = arena_byte_off / 2` bf16 elements. (It used to sit at
    /// `arena_byte_off / 2`, the "bf16 element i ↔ f32 element i" layout of an
    /// f32-wide slot — with 2 B slots the second BF16 weight landed inside the
    /// first one's packed range, so any graph with two of them was wrong.) Written by
    /// [`Arena::write_bf16_packed`] (and mirrored from [`Arena::write_f32`]);
    /// the shader unpacks `bitcast<f32>(bits << 16)`. Allocated on first
    /// [`Arena::register_bf16_packed`]. Halves B read bandwidth AND avoids the
    /// host bf16→f32 widen + ne*4 arena upload for these params.
    pub bf16_weight_buffer: Option<wgpu::Buffer>,
    /// Node ids stored PACKED in `bf16_weight_buffer` (not widened into
    /// `buffer`). Lets the runtime wrapper decide, at `set_param_typed(BF16)`
    /// time, whether to pack (2 B/elem) or widen to f32.
    pub bf16_packed_nodes: HashSet<NodeId>,
    /// Per-node byte offset into the logical arena (or weight buffer).
    pub offsets: HashMap<NodeId, usize>,
    /// Per-node byte length.
    pub lens: HashMap<NodeId, usize>,
    /// Total logical arena size in bytes.
    pub size: usize,
    /// Byte offset of the tail scratch zone (also `size - scratch_bytes`).
    /// Set when callers request scratch via `from_plan_with_scratch`.
    /// Reuseable across ops since scratch is temporary — only one
    /// op writes to it at a time within a schedule.
    pub scratch_off: usize,
    /// Size in bytes of the tail scratch zone (0 when not used).
    pub scratch_bytes: usize,
    /// Separate buffer(s) holding parked params (packed quant and/or large
    /// F32). When the logical weight range exceeds `max_buffer_size`, it is
    /// striped across [`Self::weight_extra_shards`] like the act arena.
    /// Only fused GGUF GEMV binds these directly; other ops stage into the
    /// act window.
    pub weight_buffer: Option<wgpu::Buffer>,
    /// Weight shards 1..N-1 when the logical weight range exceeds one buffer.
    pub weight_extra_shards: Vec<wgpu::Buffer>,
    /// Bytes per weight shard (0 = single unsharded `weight_buffer`).
    pub weight_shard_size: usize,
    /// Per-node byte offset into the logical weight buffer (quant / parked).
    pub weight_offsets: HashMap<NodeId, usize>,
    /// The shared entry this arena adopted — `((scope, 0), generation)` — when a scope
    /// was declared, sharing was on, and the allocation came from that entry. It is
    /// what lets a write skip bytes the scope's earlier compile already placed there,
    /// so `None` means this arena owns what it writes.
    pub weight_share: Option<((u64, u64), u64)>,
    /// Weight-buffer offsets this arena has written itself. A param re-set on the
    /// same executable must land, so an offset in here is never skipped: the scope
    /// only speaks for bytes *another* compile for the same model wrote.
    pub(crate) weight_written: Mutex<HashSet<usize>>,
    /// Per-node, the slot the plan assigned ([`plan_node_slots`]) — the bytes a
    /// staged read of that node's operand has to fit. Distinct from [`Self::lens`],
    /// which `compile_static_inner` overwrites with the node's *actual* byte length
    /// (`elems * 4`) as soon as the arena exists.
    ///
    /// Recorded at construction rather than recomputed by
    /// [`Self::record_param_storage`]'s caller: these are the slots of the plan the
    /// arena was laid out under — after `from_plan`'s physical snap, which re-places and
    /// re-sizes slots — which the caller's plan is not once a snap has happened.
    pub(crate) plan_slots: HashMap<NodeId, usize>,
    /// The elementwise in-place map of the plan this arena was laid out under —
    /// member → the storage root whose block it shares — taken from that plan after
    /// any shard snap, so it always describes the offsets above. [`Self::finish_plan`]
    /// consumes it, which is why it is an `Option`: that call runs once per arena, and
    /// a second one would place the KV rows with no alias map at all.
    pub(crate) in_place: Option<HashMap<NodeId, NodeId>>,
    /// Per byte offset, what a *parameter's* storage holds from that offset on, in
    /// either region — the activation arena's plan slots, the parked weight buffer's own
    /// sizing. What [`Self::param_storage_at`] answers, filled by
    /// [`Self::record_param_storage`].
    pub(crate) param_slots: HashMap<usize, ParamStorage>,
}

/// How to bind a storage window onto an [`Arena`] (possibly sharded).
pub struct ArenaBindSpec<'a> {
    pub buffer: &'a wgpu::Buffer,
    /// Bind offset into `buffer` (256-byte aligned).
    pub local_base: u64,
    pub size: u64,
    /// Subtract from logical byte offsets before dividing by 4 for uniforms.
    pub rebase: u64,
}

/// Where offsets into [`Arena::weight_buffer`] start, as opposed to the main
/// arena buffer: a weight-buffer offset is `WEIGHT_BUF_TAG + raw`, and every
/// arena offset is below it. On 64-bit that is bit 62 (arena offsets are far
/// below it). On a 32-bit target, where `usize` has 32 bits, it is 3 GiB
/// ([`tag32`]): the arena gets the lower 3 GiB (it used to be split at bit 31,
/// which cut browser arenas to 2 GiB when WebGPU binds 4 GiB, and halved
/// minibatches native training fits) and the weight buffer the top 1 GiB.
#[cfg(target_pointer_width = "64")]
pub const WEIGHT_BUF_TAG: usize = 1usize << 62;
#[cfg(not(target_pointer_width = "64"))]
pub const WEIGHT_BUF_TAG: usize = tag32::BASE as usize;

/// The 32-bit offset split, on `u32` so the 64-bit host tests it too.
pub mod tag32 {
    /// First weight-buffer offset: arena offsets lie in `[0, BASE)`, weight
    /// offsets in `[BASE, 2^32)`.
    pub const BASE: u32 = 0xC000_0000;
    #[inline]
    pub fn is_weight(off: u32) -> bool {
        off >= BASE
    }
    /// The weight-buffer byte offset of a tagged offset; an untagged one is
    /// returned as is (callers ask of either kind).
    #[inline]
    pub fn raw(off: u32) -> u32 {
        if off >= BASE { off - BASE } else { off }
    }
    /// Tag weight-buffer offset `w` (below `2^32 - BASE`).
    #[inline]
    pub fn tag(w: u32) -> u32 {
        assert!(
            w < u32::MAX - BASE,
            "mahbot-rlx-wgpu: weight-buffer offset {w} past the 1 GiB a 32-bit target addresses"
        );
        BASE + w
    }
}

#[cfg(test)]
mod tag32_tests {
    use super::tag32::{BASE, is_weight, raw, tag};

    /// The 32-bit split: every arena offset below 3 GiB reads as an arena
    /// offset (bit 31 used to claim 2..3 GiB), every tagged one round-trips,
    /// and an arena offset passes through `raw` unchanged.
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
            // a byte inside a weight tensor stays a weight offset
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
/// Tag weight-buffer offset `w` (see [`WEIGHT_BUF_TAG`]).
#[inline]
pub fn tag_weight_off(w: usize) -> usize {
    #[cfg(target_pointer_width = "64")]
    return w | WEIGHT_BUF_TAG;
    #[cfg(not(target_pointer_width = "64"))]
    (tag32::tag(w as u32) as usize)
}

/// Whether this device runs Expand/Concat/Transpose/Narrow on the *host*.
///
/// Mirrors `lower::wgpu_prefer_structure_host`'s device-level conditions. Host
/// structural steps are deferred — their arena write lands at a later flush —
/// so the planner has to keep those slots reserved. Without it a subsequent GPU
/// op takes the slot and the deferred write corrupts whatever now owns it,
/// nondeterministically, and only on backends that host: Metal keeps these on
/// the GPU, which is why it presented as a family of Vulkan-only DSP/eig/pad
/// bugs rather than one allocator issue.
pub fn hosts_structural_ops() -> bool {
    if mahbot_rlx_ir::env::flag("RLX_WGPU_SHARD_GPU") {
        return false;
    }
    mahbot_rlx_ir::env::flag("RLX_WGPU_FORCE_HOST") || crate::device::discrete_hosts_ops()
}

/// Tell the planner about it before every plan — the device is resolved lazily,
/// so this cannot be done once at startup.
fn note_structural_hosting() {
    mahbot_rlx_compile::memory::set_pin_host_structure(hosts_structural_ops());
}

/// Plan memory using f32-sized slots regardless of declared IR dtype, with
/// liveness-aware slot reuse — `plan_memory_f32_uniform`'s decisions, plus the
/// deferred-host dequant guard derived here (`dequant_route_defers_host_read`)
/// and this backend's elementwise in-place rule.
pub fn plan_f32_uniform(graph: &Graph, align: usize) -> MemoryPlan {
    note_structural_hosting();
    plan_guarded(
        graph,
        align,
        mahbot_rlx_compile::memory::GuardedPlanner::F32Uniform,
    )
}

/// Native-width sibling of [`plan_f32_uniform`] — every slot at its true dtype
/// byte width (bf16/f16 = 2 B). For a uniformly low-precision graph whose kernels
/// all run native dtypes; do NOT use when bool/int activations widen to f32.
pub fn plan_native(graph: &Graph, align: usize) -> MemoryPlan {
    note_structural_hosting();
    plan_guarded(
        graph,
        align,
        mahbot_rlx_compile::memory::GuardedPlanner::Native,
    )
}

/// Hybrid sibling of [`plan_f32_uniform`] — packs `Param` weights + F16/BF16
/// activations at native width, keeps everything else f32-uniform. Lets a
/// mixed-precision wgpu graph (e.g. a packed bf16 LM head + bf16 hidden states)
/// halve those slots while bool/int activations stay f32-safe.
pub fn plan_hybrid(graph: &Graph, align: usize) -> MemoryPlan {
    note_structural_hosting();
    plan_guarded(
        graph,
        align,
        mahbot_rlx_compile::memory::GuardedPlanner::Hybrid,
    )
}

/// One guarded plan with this backend's elementwise in-place rule, or the plain
/// one when [`in_place_off`] asks for the old layout (the A/B arm).
fn plan_guarded(
    graph: &Graph,
    align: usize,
    planner: mahbot_rlx_compile::memory::GuardedPlanner,
) -> MemoryPlan {
    plan_guarded_with(graph, align, planner, dequant_route_defers_host_read())
}

/// [`plan_guarded`] with the deferred-host dequant guard supplied rather than
/// derived — the split arena's hybrid plan wants the conservative one.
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

/// True when `RLX_WGPU_NO_INPLACE` asks for the old layout (the A/B arm). The
/// one place the knob is read.
fn in_place_off() -> bool {
    mahbot_rlx_ir::env::flag("RLX_WGPU_NO_INPLACE")
}

/// The activations-only plan a split arena is laid out under: every `Op::Param`
/// left unassigned for [`Arena::from_compact_plan_split`] to place, with the
/// elementwise in-place rule (or the plain layout under `in_place_off`). A
/// half-packed graph is planned at its own widths, with the conservative
/// deferred-host dequant guard: the guarded planner's `Hybrid` allocates the
/// params this split arena must place itself.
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

impl Arena {
    /// Build an arena from a memory plan with an extra tail scratch zone
    /// of `scratch_bytes` reserved past the plan's arena_size. Useful for
    /// ops that need throwaway temp storage that doesn't fit in a
    /// workgroup-shared variable.
    pub fn from_plan_with_scratch(
        device: &wgpu::Device,
        plan: &MemoryPlan,
        scratch_bytes: usize,
    ) -> Self {
        if scratch_bytes == 0 {
            return Self::from_plan(device, plan);
        }
        // Round up to 16 for storage-binding alignment. Fold scratch into the
        // planned size so sharding (when needed) covers the tail too.
        let scratch_aligned = scratch_bytes.div_ceil(16) * 16;
        let mut grown = plan.clone();
        grown.arena_size = plan.arena_size + scratch_aligned;
        let mut arena = Self::from_plan(device, &grown);
        arena.scratch_bytes = scratch_aligned;
        // After possible shard-boundary repack, scratch is the last zone.
        arena.scratch_off = arena.size.saturating_sub(scratch_aligned);
        assert!(
            cfg!(target_pointer_width = "64") || arena.size <= WEIGHT_BUF_TAG,
            "mahbot-rlx-wgpu: the scratch zone ends at {:.2} GiB; a 32-bit target addresses \
             the arena below 3 GiB only (the top 1 GiB of offsets is the weight buffer's)",
            arena.size as f64 / (1u64 << 30) as f64,
        );
        arena
    }

    /// Build an arena from a memory plan. Allocates one big buffer when the
    /// plan fits `max_buffer_size`; otherwise stripes the logical range across
    /// multiple ≤4 GiB shards ([`Self::extra_shards`]).
    ///
    /// When the plan fits in one allocation but exceeds
    /// `max_storage_buffer_binding_size` (`RLX_WGPU_LARGE_BUFFERS`), snap into
    /// virtual bind-sized stripes (`shard_size > 0`, `extra_shards` empty) so
    /// staging uses per-stripe reserves instead of clobbering live params.
    /// Refuse to build a striped activation arena.
    ///
    /// This used to be a warning, and the warning said — correctly — that a
    /// striped arena produces wrong results silently. Continuing anyway means
    /// the caller gets numbers, not an error, and only finds out if they
    /// happen to check against another backend.
    ///
    /// Measured again on SynthStrip: exact at 64^3 and 128^3, and at 192^3 —
    /// the size `StripNet` pads a real head to — every one of 7,077,888 output
    /// voxels was wrong, 97.8% of full scale, while the run reported success.
    /// The straddle guard hosts the 108 ops whose operands cross a stripe and
    /// the host staging stitches per-shard reads correctly, so the mitigation
    /// is real but plainly incomplete.
    ///
    /// Since then the *addressing-honesty* class is covered: an op whose
    /// lowering hands the arena to its kernel by absolute offset is hosted below
    /// the per-binding ceiling (`supported_ops::addresses_arena_by_absolute_offset`
    /// + `should_host_at_ceiling`), so it computes correctly instead of reading a
    /// re-based window. Physical striping itself remains an unsupported opt-in
    /// that still produces wrong results elsewhere — the mitigation is partial,
    /// not a licence to stripe.
    ///
    /// `RLX_WGPU_ALLOW_SHARD=1` restores the old warn-and-continue for anyone
    /// whose graph happens to survive it. It cannot reach an unbounded stripe
    /// count either: [`MAX_SHARDS`] is checked before this is called, so the
    /// geometry is already bounded when the opt-in is consulted.
    fn refuse_or_warn_about_sharding(logical: usize, shards: usize, cap: usize) {
        if !mahbot_rlx_ir::env::flag("RLX_WGPU_ALLOW_SHARD") {
            panic!(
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
            );
        }
        // Every use, not once per process: this opt-in is not a supported route,
        // and the resulting numbers are wrong. A diagnostic that a caller can see
        // once and then forget — or silence entirely — is not a diagnostic.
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

    pub fn from_plan(device: &wgpu::Device, plan: &MemoryPlan) -> Self {
        // On 32-bit targets an offset at or past `WEIGHT_BUF_TAG` (3 GiB)
        // reads as a weight-buffer offset (in the browser that surfaced as
        // "weight-tagged off without weight_buffer"), so every byte of every
        // tensor, not just its start, must lie below it.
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
        assert!(
            shard_cap >= 256,
            "mahbot-rlx-wgpu: max_buffer_size too small"
        );
        assert!(
            bind_shard_cap >= 256,
            "mahbot-rlx-wgpu: max_storage_binding too small"
        );

        let mut plan = plan.clone();
        let size_hint = plan.arena_size.max(1);
        // The question throughout the sizing logic below is "does this fit in ONE
        // shard?", so it is asked against `shard_cap` rather than the raw device
        // limit. The two are identical unless `RLX_WGPU_SHARD_CAP_MIB` lowers the
        // cap — which is what makes the striping path testable without allocating
        // multiple gigabytes. `max_buf` is kept for the binding-limit maths.
        if size_hint > shard_cap {
            // Prefer shrinking the per-stripe stage reserve so a compact plan
            // that only slightly exceeds max_buf (act + modest scratch) still
            // lands in one allocation. Full 768 MiB reserves turn ~2 GiB into
            // 2×2 GiB shards and OOM VirtIO/DX12 (~4 GiB total budget).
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
            // One physical buffer, bind-sized virtual stripes. Full stage
            // reserve packing can inflate a compact plan that still fits
            // `max_buf` into multi-GiB waste (KittenTTS: 3.7 GiB → 6–8 GiB →
            // GPU OOM). Shrink the per-stripe reserve until the packed plan
            // fits in one allocation.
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
        // The one-row packed multiply reads its blocks as 16-byte legs and cuts its
        // weight window on one (`gguf_gpu::gemv_weight_window`), and the arena binds
        // packed weights too whenever a param outgrows one weight shard
        // (`from_plan_split`'s spill). The round-up therefore happens **before** the
        // shard decision below, so that decision sizes the buffer it will allocate:
        // applied after, a plan landing within 15 bytes under the cap would flip to
        // the striped geometry and be refused where one buffer had done.
        size = size.next_multiple_of(16);
        // Bind-stripe snap can still leave size > max_buf when size_hint was
        // already over the cap; re-pack onto physical shard boundaries.
        // Guard: never prefer an inflated multi-shard layout when the compact
        // plan fit in one buffer (handled above).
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

        // Which geometry this size allocates, decided by one pure function so the
        // stripe bound can only ever be asked of a *physical* geometry (see
        // `arena_stripes`).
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
                // Reject tensors that cannot fit in one shard.
                for (id, a) in &plan.assignments {
                    if a.size > shard_cap {
                        panic!(
                            "mahbot-rlx-wgpu: node {id:?} slot {} bytes exceeds shard cap {} \
                         (max_buffer_size); shrink max_seq or split the graph",
                            a.size, shard_cap
                        );
                    }
                    let end = a.offset.saturating_add(a.size.max(1));
                    if a.offset / shard_cap != (end - 1) / shard_cap {
                        panic!(
                            "mahbot-rlx-wgpu: node {id:?} @{}+{} spans a {}-byte shard boundary after snap",
                            a.offset, a.size, shard_cap
                        );
                    }
                }
                // Loud by default. Striping is where this backend has been measured
                // to return wrong numbers without saying so, and a diagnostic behind
                // a flag nobody sets is no diagnostic at all.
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

        // The f16 mirror: half the byte size since each f32 slot maps to an f16
        // slot at the same logical element index, capped at one binding window.
        // Planned here and allocated by the first reader ([`F16Mirror`]) — a graph
        // whose selected arms never read it pays nothing for it.
        let admits_f16 = mirror_admitted(
            device.features(),
            max_buf,
            shard_size != 0,
            mahbot_rlx_ir::env::flag("RLX_WGPU_NO_F16_SHADOW"),
        );
        let f16_mirror = if admits_f16 {
            // Never larger than the f16 image of the plan itself. The mirror is
            // addressed by logical offset / 2, so a plan-sized buffer holds every
            // range a binding can legitimately ask for, and `f16_weight_bind_range`
            // clamps whatever a caller asks for to the buffer it actually got.
            //
            // A fixed single-window mirror at the device's binding limit (about
            // 4 GiB on Metal) allocated that much on *every* compile, so a run
            // that striped the graph — any small `RLX_WGPU_SHARD_CAP_MIB` turns
            // every graph into stripes — wired multiple GiB per compile, starved
            // the machine of memory and took the OS down with a watchdog panic.
            //
            // Plus one binding window's worth of slack. A weight buffer's window
            // (`f16_weight_bind_range`) starts at a 256-byte-aligned offset and
            // reads a little past the data's end, so a mirror ending exactly on
            // the last weight's last byte cannot hold a window for it: the window
            // is clamped to the buffer, and the last elements of the weight land
            // outside the binding — where a load returns zero rather than
            // faulting. That is a wrong answer (measured: ~1e-3 relative on a
            // 64-wide f16 weight), not a refusal.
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

    /// Build a split arena for `graph`, planning its activations compactly here: the
    /// graph-only convenience for a caller that has no plan. A caller that already
    /// planned passes that plan to [`Self::from_compact_plan_split`] and pays no plan.
    pub fn from_plan_split(device: &wgpu::Device, graph: &Graph, scratch_bytes: usize) -> Self {
        Self::from_compact_plan_split(device, compact_plan(graph), graph, scratch_bytes, true)
    }

    /// Build an arena that keeps large params in a SEPARATE `weight_buffer`
    /// so the activation arena stays under wgpu's `max_buffer_size` / bind
    /// caps. Packed U8/I8 quant always goes there; F32/F16 params larger than
    /// 512 MiB (e.g. Qwen3 tied lm_head) do too — otherwise NVIDIA's ~2 GiB
    /// storage bind virtual-shards the act arena and matmul panics. Smaller
    /// F32 params stay in the act buffer. `offset()` returns a WEIGHT_BUF_TAG-
    /// tagged offset for weight-buffer params; fused GGUF GEMV binds them
    /// directly, other ops stage into the act window.
    ///
    /// `plan` is the activation layout and is taken by value, because the parameters
    /// are placed into it here: it must be activations only, with no `Op::Param`
    /// assigned ([`compact_plan`]). A full plan is not a substitute — the planner
    /// aliases the persistent packed weights onto low offsets and leaves an activation
    /// at the high offset, so relocating from one does not shrink the arena.
    /// `global_share` lets the weight buffer be reused by any later
    /// executable whose weight layout fingerprint matches (`RLX_WGPU_SHARE_WEIGHTS`);
    /// without it the buffer is this arena's own, and only an explicit
    /// `WgpuExecutable::share_weights_from` hands it on — a layout match alone cannot
    /// tell two checkpoints of the same shape apart.
    pub fn from_compact_plan_split(
        device: &wgpu::Device,
        mut plan: MemoryPlan,
        graph: &Graph,
        scratch_bytes: usize,
        global_share: bool,
    ) -> Self {
        use mahbot_rlx_ir::Op;
        // Every parameter is placed below; one the plan already holds would be placed
        // twice. The call sites hold only because `packed_in_place` implies `flag_split`,
        // so the invariant is checked rather than assumed. A zero-length slot is not a
        // placement — it is the caller's fixup for a tensor the planner skipped, and the
        // placement loop skips it in turn.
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
        let mut weight_offsets: HashMap<NodeId, usize> = HashMap::new();
        let mut weight_cursor = 0usize;
        let mut tail = plan.arena_size;
        // If activations + all params would exceed the storage bind limit,
        // park every param in the weight buffer so the act arena stays in one
        // bind window. Otherwise NVIDIA virtual-shards (~2 GiB stripes), which
        // disables matmul param-anchor and panics on large F32 lm_heads.
        let max_bind = device.limits().max_storage_buffer_binding_size as usize;
        let bind_cap = (max_bind / 256) * 256;
        // NOTE two distinct quantities. `max_buf` is the adapter's TRUE limit and
        // drives the "is this the NVIDIA ~2 GiB storage-bind path" heuristics
        // below; `weight_shard_cap` is the (possibly test-lowered) shard size.
        // Conflating them would let `RLX_WGPU_SHARD_CAP_MIB` flip a hardware
        // heuristic, which is not what that knob is for.
        let max_buf = device.limits().max_buffer_size as usize;
        let weight_shard_cap = effective_shard_cap(device);
        let mut scratch_aligned = scratch_bytes.div_ceil(16) * 16;
        // The widest non-packed parameter this arena parks in the weight buffer. A
        // generic op reaches one only by staging a copy into the tail
        // (`arena_off_in_window_or_stage`), so the tail below has to hold it.
        let mut parked_staging = 0usize;
        let mut param_bytes_est = 0usize;
        for node in graph.nodes() {
            if matches!(&node.op, Op::Param { .. }) {
                let ne = node.shape.num_elements().unwrap_or(0).max(1);
                let dt = node.shape.dtype();
                param_bytes_est = param_bytes_est.saturating_add(weight_param_bytes(dt, ne));
            }
        }
        // A declared sharing scope says several compiles of one model share these
        // weights, and only a parked parameter lives in the shared buffer a later compile
        // can skip. Only a fused multiply binds that buffer directly, though: any other
        // op reaches a parked parameter by staging it into the act window, which costs
        // more than the upload it saved (measured: a parked conv encoder's first run is
        // 5.8× the unparked one). So a scope parks the params a fused multiply consumes
        // and leaves the rest in the act arena.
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
                // Multi-shard weight buffers (~2 GiB × N) OOM on VirtIO/WARP
                // and other adapters whose *total* GPU budget is ≈ one
                // `max_buffer_size`. Only park-all when everything fits in one
                // weight buffer.
                && param_bytes_est <= weight_shard_cap)
            // Same small-budget adapters: even when compact act + params fit
            // one bind window, parking only the >512 MiB F32 tensors leaves
            // the rest in the act arena → multi-×2 GiB act shards + weight
            // OOM. If all params fit in one weight buffer, park them all.
            || (param_bytes_est <= weight_shard_cap && max_buf <= (2usize << 30));
        // Prefer parking the largest params first so lm_head / embeddings land
        // in the weight buffer when only a subset fits. Tie-break by param
        // name (not NodeId) so prefill/decode graphs pack identically and can
        // share one GPU weight buffer.
        let mut park_candidates: Vec<(NodeId, usize, usize, mahbot_rlx_ir::DType, bool, String)> =
            Vec::new();
        for node in graph.nodes() {
            if plan.assignments.contains_key(&node.id) {
                continue;
            }
            // `is_pure_view` excludes the two ops that alias a parent's storage but
            // still write into it, so it is not the right filter here: a `KvAppend`
            // would fall through to the "give it a fresh slot" arm below and hold a
            // whole copy of the cache it only ever writes one row into. Their slot is
            // the alias pass's (`collect_view_aliases` resolves them through
            // `pure_view_offset` like any other view), and `place_kv_rows_in_place`
            // needs the append to sit *inside* its cache's storage to elide the row
            // copy — a fresh slot silently keeps that copy on every layer.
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
        // On adapters whose max_buffer_size is ≈2 GiB (VirtIO/DX12 WARP),
        // packing only >512 MiB params into the weight buffer leaves the rest
        // in the act arena → multi-shard act + weight OOMs. Fill the single
        // weight shard with any param while room remains (largest first).
        let fill_weight_shard = max_buf <= (2usize << 30);
        let mut named_weight_slots: Vec<(String, usize, usize)> = Vec::new();
        // Parameters this compile parks in the weight buffer. A declared scope places
        // them by name afterwards, against the one entry its scope owns; every other
        // compile takes the offsets below.
        let mut weight_candidates: Vec<(NodeId, usize, usize, String)> = Vec::new();
        let scope = weight_scope();
        let shared_scope = param_sharing_declared();
        for (id, ne, nbytes, dt, is_param, name) in park_candidates {
            let packed_quant = matches!(dt, mahbot_rlx_ir::DType::U8 | mahbot_rlx_ir::DType::I8);
            // A parameter past [`STAGED_OPERAND_MAX`] is a dead end in the weight buffer
            // (its doc has the rule), so keep it in the activation arena while the two
            // still fit one bind window — Qwen3-0.6B's 622 MiB tied lm_head beside 1.2 GiB
            // of activations. Judged against the floor rather than the claim this call was
            // handed, so the decision does not flip on what the graph's own ops claim —
            // but not against the post-loop stripe reserve, which can leave a parameter
            // kept here beside a tail hundreds of MiB larger than the one it was judged by.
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
                // Single-shard budget: spill to act once the weight buffer is full.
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
        // A declared scope binds these parameters to the offsets its entry already
        // holds, appending only the names it has not placed yet — the same tensor name
        // and length is never allocated twice in one scope. Anything else (no entry
        // room, an unnamed parameter, a failed first allocation) gives this compile its
        // own allocation, exactly as it would have without sharing. This has to happen
        // before the view aliases below, which resolve a view of a parked parameter
        // through `weight_offsets`.
        let mut weight_allocation: Option<WeightAllocation> = None;
        if !weight_candidates.is_empty() {
            let shared = shared_scope
                .then(|| bind_shared_weights(device, scope, &weight_candidates, weight_shard_cap))
                .flatten();
            match shared {
                Some(allocation) => {
                    weight_offsets.extend(allocation.offsets.iter().map(|(id, off)| (*id, *off)));
                    // Diagnostics only: this compile's own parked bytes.
                    weight_cursor = weight_candidates
                        .iter()
                        .map(|(_, _, nbytes, _)| *nbytes)
                        .sum();
                    weight_allocation = Some(allocation);
                }
                None => {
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
        // Alias pure views onto roots now that params live in `assignments`
        // (or `weight_offsets` for packed quant). Iterate to a fixed point so
        // view-of-view chains resolve after the intermediate view is placed.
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
                        size: act_slot_bytes(graph.node(id)),
                    },
                );
            }
            pending = next;
        }
        // Any remaining unassigned node (shouldn't happen) gets a fresh slot.
        for node in graph.nodes() {
            if plan.assignments.contains_key(&node.id) || weight_offsets.contains_key(&node.id) {
                continue;
            }
            let bytes = act_slot_bytes(node);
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
        // The tail this arena needs, sized from the arena it just built: at least the
        // floor a staged operand is refused past ([`STAGED_OPERAND_MAX`]), and the widest
        // parked parameter for one that had to be parked past it.
        //
        // The floor is booked even when every parked parameter is far narrower, because a
        // tail is one bump cursor rather than a slot per operand: an op that stages two
        // operands needs their sum. Only the `Compare`/`Where`/`Fma` arm books a sum
        // (`compute_scratch_bytes`); `LayerNorm2d`'s parked gamma and beta share the
        // cursor, and a tail narrower than the two wraps the second copy over the first —
        // wrong numbers, not a panic.
        //
        // On a striped arena staging lands in the stripe's reserve, not here, so this zone
        // is dead bytes there. It is booked anyway: the striping decision is made from the
        // arena this tail is part of.
        if parked_staging > 0 {
            scratch_aligned = scratch_aligned.max(STAGED_OPERAND_MAX.max(parked_staging));
        }
        if (tail as u64).saturating_add(scratch_aligned as u64) > bind_cap as u64 {
            // On ~2 GiB max_buffer adapters (VirtIO/DX12), a full 768 MiB stage on
            // top of a nearly-full act arena + weight buffer OOMs — keep a modest
            // tail; `RLX_WGPU_SHARD_STAGE_MIB` still overrides.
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
        let mut arena = Self::from_plan_with_scratch(device, &plan, scratch_aligned);
        if let Some(allocation) = weight_allocation {
            arena.weight_buffer = allocation.shards.first().cloned();
            arena.weight_extra_shards = allocation.shards[1..].to_vec();
            arena.weight_shard_size = allocation.shard_size;
            arena.weight_share = allocation.share;
            arena.weight_offsets = weight_offsets;
        } else if weight_cursor > 0 {
            // Same bound as the activation arena, through the same helper (see
            // MAX_SHARDS): the weight buffer stripes on the same lever, and a
            // shrunken cap turns a model's weights into the same unbounded geometry.
            // The activation arena's buffers exist by now; this one's do not.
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
            // Only an *unscoped* compile shares bytes here: it may re-upload what it
            // binds but can never skip a write, so only an identical layout is safe to
            // share. A scoped compile that reached this point had its entry refuse to
            // grow and keeps its allocation to itself.
            //
            // `global_share` is the caller's own opt-out (`from_compact_plan_split`): a
            // compile whose weight buffer an executable adopts explicitly
            // (`share_weights_from`) must not also publish it here, where a later
            // compile of the same layout would bind it unseen.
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
                        // A layout that never compiles again must not hold its weight
                        // allocation for the life of the process: past the entry cap or
                        // the byte cap, the oldest entries go first.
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
        // This planner has the graph, so it records the parameter-storage bounds
        // itself; `compile_static_inner` does it for the unsplit arena, which does not.
        arena.record_param_storage(graph);
        arena
    }

    pub fn has(&self, id: NodeId) -> bool {
        self.offsets.contains_key(&id) || self.weight_offsets.contains_key(&id)
    }

    /// True when the logical arena is striped across multiple GPU buffers.
    #[inline]
    pub fn is_sharded(&self) -> bool {
        self.shard_size > 0
    }

    /// Bytes per stripe, for diagnostics.
    pub fn shard_size_bytes(&self) -> usize {
        self.shard_size.max(1)
    }

    /// The whole logical arena size, for diagnostics.
    pub fn logical_size(&self) -> usize {
        self.size
    }

    /// Can a kernel that addresses this arena by ABSOLUTE offset be dispatched?
    ///
    /// The arena is one logical address space presented to a shader as a single
    /// `arena` binding. A kernel that carries absolute offsets in its uniforms is
    /// correct only when the shared bind helpers bind the whole arena at base 0,
    /// and only while every word offset it must carry fits the `u32` its uniform
    /// declares. Through a re-based window an absolute offset reads and writes the
    /// wrong slots, and an offset past `u32::MAX` words would be truncated — both
    /// silently, because WGSL makes an out-of-range access a dynamic error whose
    /// permitted outcomes (return 0 or another in-bounds value, drop the store,
    /// discard the dispatch) never include telling the caller. This is the one
    /// coarse condition the routing rule asks; it deliberately does not look at
    /// any single op's window base.
    pub fn binds_whole_at_base_zero(&self, max_storage_binding: u64) -> bool {
        !self.is_sharded()
            && (self.size as u64) <= max_storage_binding
            && (self.size / 4) <= u32::MAX as usize
    }

    /// Which stripe a logical activation offset falls in.
    ///
    /// `None` when the arena is not striped, in which case everything is in
    /// the same place and there is nothing to compare.
    pub fn shard_of(&self, off: usize) -> Option<usize> {
        (self.is_sharded() && !is_weight_off(off)).then(|| off / self.shard_size)
    }

    /// Check that every operand of an op, and its output, live in one stripe.
    ///
    /// # Why this has to be checked, and checked here
    ///
    /// A kernel binds **one** stripe. Slot placement guarantees that no single
    /// tensor straddles a boundary, which is not the same as guaranteeing that
    /// an op's *operands* share a stripe — nothing in the planner knows which
    /// tensors are used together. When they do not, the operand outside the
    /// bound stripe reads as **zero**: no error, no warning, and a result that
    /// is entirely plausible. A convolution in that state returns its bias for
    /// every voxel, which looks like a real feature map.
    ///
    /// Only the matmul path checked for this, so every other operator failed
    /// silently. This is the check for all of them, run once at compile time —
    /// before any wrong number exists — rather than per dispatch.
    ///
    /// Returns the offending offsets if the op cannot be encoded.
    ///
    /// Wired from `lower.rs::op_straddles_shards`, which runs it per op
    /// (operands + output) at compile time. When it fires, that op is routed to
    /// the host path — which reads whole tensors and is stripe-agnostic — rather
    /// than refused, so `RLX_WGPU_SHARD_GPU` stays a throughput preference and
    /// never means "return zeros". Regression: `shard_straddle_guard`, which
    /// reproduces the all-zeros result (786432/786432 outputs 0.0 instead of
    /// 18.0) with the check removed.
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

    /// End of the stage reserve that [`Self::shard_stage_off`] starts: the
    /// reserve, clamped to the stripe. A reserve wider than the stripe (the
    /// default reserve against a test-lowered `RLX_WGPU_SHARD_CAP_MIB`, or a
    /// large `RLX_WGPU_SHARD_STAGE_MIB`) otherwise "contains" addresses in later
    /// stripes, and a staged copy placed there is outside the bound stripe.
    pub fn shard_stage_end(&self, logical_off: usize) -> usize {
        if !self.is_sharded() {
            return self.scratch_off + self.scratch_bytes;
        }
        let s = self.shard_size;
        let shard_end = ((logical_off / s) * s + s).min(self.size);
        (self.shard_stage_off(logical_off) + shard_stage_reserve()).min(shard_end)
    }

    /// Logical byte offset of the staging reserve for the shard that contains
    /// `logical_off` (end of that stripe minus [`shard_stage_reserve`]).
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
    /// Device-to-device copy inside the arena for several ranges in one
    /// submission. A plane cache folds one row per layer into its own handle,
    /// and those used to be one encode/submit per layer; they share the staging
    /// bounce and the command buffer here. The ranges are copied in order, so
    /// the staged bytes of one are consumed before the next overwrites them.
    ///
    /// **WebGPU forbids `copy_buffer_to_buffer` where source and destination are
    /// the same buffer** ("Source and destination cannot be the same buffer"),
    /// and the arena is one buffer — so the copy bounces through a caller-owned
    /// `staging` buffer. Two copies instead of one, on a KV row of a few KiB,
    /// once per layer per token.
    ///
    /// The arena may also be SHARDED, so a range can straddle a shard boundary
    /// and is split at it. `copy_buffer_to_buffer` requires 4-byte-aligned
    /// offsets and sizes, which arena slots satisfy (the arena is f32-uniform)
    /// — asserted rather than assumed, because a silent misalignment here
    /// corrupts a cache instead of failing.
    pub fn copy_within_device_batch(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        staging: &wgpu::Buffer,
        moves: &[(usize, usize, usize)],
    ) {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mahbot-rlx-wgpu kv row feed"),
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
            // Walk the range in pieces that lie within one shard on BOTH sides.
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
                // arena -> staging -> arena. A direct arena->arena copy is a
                // validation error even when the ranges do not overlap.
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

    /// GPU copy of `bytes` from a weight-tagged offset into the activation
    /// arena. The weight buffer is a different `wgpu::Buffer` from the arena,
    /// so a direct `copy_buffer_to_buffer` is legal — no staging bounce and,
    /// unlike the host round trip it replaces, no `poll(wait)` per copy.
    /// Split wherever either side crosses a shard. Queue-ordered against the
    /// passes submitted before and after it.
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

    /// [`Self::copy_weight_to_act`] into `enc`, between compute passes: the
    /// queue orders it with the dispatches around it, so the host does not
    /// wait (in the browser, where it cannot).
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
        // Virtual striping: one physical buffer, logical `shard_size` windows.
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

    /// Bind spec for a set of activation nodes (same shard required when sharded).
    pub fn bind_spec_for_nodes(&self, device: &wgpu::Device, ids: &[NodeId]) -> ArenaBindSpec<'_> {
        const ALIGN: u64 = 256;
        let max_binding = device.limits().max_storage_buffer_binding_size;

        // Resolve span in *logical* addresses (skip weight-tagged nodes).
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
            // No activation nodes — bind shard 0 / whole small buffer.
            let size = (self.buffer.size()).min(max_binding).max(256);
            return ArenaBindSpec {
                buffer: &self.buffer,
                local_base: 0,
                size,
                rebase: 0,
            };
        }

        if !self.is_sharded() {
            // Prefer whole-arena bind when it fits (absolute offsets, rebase=0).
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
                panic!("mahbot-rlx-wgpu: op needs {span} bytes of arena span (>{max_binding})");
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
            panic!("mahbot-rlx-wgpu: op needs {span} bytes within a shard (>{max_binding})");
        }
        // Always bind the whole stripe so the per-shard stage reserve at the
        // tail stays addressable for cross-shard staging.
        if self.extra_shards.is_empty() {
            // Virtual stripes share one buffer — bind at the stripe's absolute base.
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
    /// Resolve a (possibly weight-tagged) byte offset to (buffer, raw offset).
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

    /// `[start, end)` of the bytes `id`'s storage occupies in its buffer: the
    /// union of the node's own slot and the [`storage_root`] it is a view of,
    /// which is the extent a reader of `id` at run time can touch.
    ///
    /// A pure view shares its root's storage, and the plan sizes it as if it
    /// were an activation of its own, so its `offset`/`len_of` alone bound the
    /// view rather than the bytes underneath it. `None` where either is unplaced
    /// (an elided view, which the plan leaves out of `offsets`) or parked in the
    /// weight buffer: those offsets are tagged, a different byte space, so a
    /// caller comparing them with an activation range would get a vacuous answer
    /// and must refuse rather than accept it.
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

    /// Finish the arena's plan: record every node's actual byte length, then place
    /// each KV append's row on the cache row it is copied to. Returns how many
    /// appends the placement erased.
    ///
    /// One entry because the order between the two is a contract, not a preference:
    /// the placement judges a row's length from [`Self::lens`], and both must run on
    /// a plan that is final and before any step bakes a byte offset from
    /// [`Self::offsets`] — a placement after that writes at pre-move offsets.
    /// `compile_static_inner` calls it once, where the arena is built.
    pub(crate) fn finish_plan(&mut self, graph: &Graph, max_binding: u64) -> usize {
        for node in graph.nodes() {
            let actual =
                node.shape.num_elements().unwrap_or(0) * arena_elem_bytes(node.shape.dtype());
            self.set_actual_len(node.id, actual);
        }
        // The map this arena was laid out under, not the caller's plan's: a
        // size-triggered split builds the arena from a fresh compact plan.
        let in_place = self
            .in_place
            .take()
            .expect("finish_plan runs once, on an arena laid out from a plan");
        self.place_kv_rows_in_place(graph, max_binding, &in_place)
    }

    /// [`Self::finish_plan`]'s placement half — called only from there.
    ///
    /// [`Op::KvAppend`] copies one row — [`kv_row_bytes`] of the operands it is
    /// lowered with — from its row operand to [`kv_row_dst`] of the append node's
    /// own plan offset. When that row is the whole slot of a producer, moving the
    /// producer's slot there makes the copy a no-op: the producer writes where the
    /// attention reads, and the append emits no step at all. Every reader of the
    /// row resolves through the same [`Self::offsets`] map, so nothing else changes.
    ///
    /// The move writes the row in the producer's own dispatch, before the append
    /// would have copied it. That is only safe because nothing ordered between the
    /// two reads the cache (the refusal below), because `pos` names a row no reader
    /// has read yet — the append is the cache's first reader of it — and because the
    /// bytes written are the copy's own, at the copy's own destination.
    ///
    /// Refused — the copy kept — wherever the move is not provably the lowering's
    /// own write: a striped arena or one that does not bind whole
    /// ([`Self::binds_whole_at_base_zero`], whose bind window the move could leave
    /// covering a different range), a cache whose own write is ordered after the
    /// producer's (an input/parameter/constant is uploaded once, but a computed
    /// cache's step writes the whole span and would overwrite the row the copy
    /// would have re-written at the append), a producer that is an
    /// input/parameter/constant (its bytes are uploaded, not written by a step in
    /// this byte space), a row whose actual length is not exactly one row of the
    /// cache operand (a shorter one leaves bytes the copy would have moved, a longer
    /// one reaches the next row), a destination outside the cache's storage, two
    /// appends naming one producer, a node at either end of an in-place alias
    /// ([`MemoryPlan::in_place`]: moving it would break the plan's claim that the
    /// member shares its root's block), a node ordered between the producer and the
    /// append that reads the cache's storage root or a view of it (the move puts the
    /// row there in the producer's dispatch, so such a reader would see the row the
    /// copy would have written later), and any other append whose destination
    /// interval overlaps this one's — one row cannot hold both writers, so a pair
    /// keeps both copies whichever of the two another term would also refuse. That
    /// last test is taken in the cache's own byte space, so it covers duplicate
    /// positions, appends disagreeing on `axis` and appends on differently shaped
    /// views of one storage root by one rule instead of three.
    ///
    /// Both order tests rest on `graph.nodes()` being topologically ordered — an
    /// invariant `Graph` keeps as it is built, and the one `mahbot_rlx_ir::verify` reports
    /// as "graph is not a DAG" — with the lowering emitting a node's steps where it
    /// stands in that walk, so a lower id writes and reads earlier.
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
        // A node in an in-place chain shares its root's block; moving either end
        // of that alias here would break the plan's claim, so the copy stays.
        let aliased: HashSet<NodeId> = in_place
            .iter()
            .flat_map(|(&member, &root)| [member, root])
            .collect();
        // Every append's destination interval — its storage root, start and span — and every
        // node that reads a cache root: both over the whole graph, before any other term,
        // because an append that keeps its copy writes the same bytes and a reader sees them
        // wherever it stands, so neither is a property of the move alone.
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
            // An append the plan elided has no destination and writes nothing.
            let Some(&base) = self.offsets.get(&node.id) else {
                continue;
            };
            let row_bytes = kv_row_bytes(&graph.node(node.inputs[0]).shape, axis);
            let dst = kv_row_dst(base, pos, row_bytes);
            let root = storage_root(graph, graph.node(node.inputs[0])).id;
            // An append over more than one outer row writes `outer` strided rows, not
            // one, so its interval is that whole span: a second writer of any of them
            // is caught, and the move below is refused for it.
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
        // root → where its slot would move; `None` once two appends name it.
        let mut wanted: HashMap<NodeId, Option<usize>> = HashMap::new();
        for node in graph.nodes() {
            let Op::KvAppend { axis, .. } = node.op else {
                continue;
            };
            let cache = graph.node(node.inputs[0]);
            // A multi-outer append writes one strided row per outer index, and a
            // producer cannot be moved onto several destinations: it keeps its copies.
            if kv_row_outer(&cache.shape, axis) > 1 {
                continue;
            }
            let cache_root = storage_root(graph, cache);
            let row = storage_root(graph, graph.node(node.inputs[1]));
            // The cache's storage must have no *later* writer. An input,
            // parameter or constant is uploaded once and never rewritten; a
            // computed cache is admitted only when its own step precedes the
            // producer's — node order is step order, because the lowering walks
            // `graph.nodes()` and pushes a node's steps where it stands — so its
            // bytes are already there when the producer writes the row. Deliberately
            // wider than "an input or parameter only": the predictor's plane caches
            // are `Concat`-seeded, and the strict rule was measured on the synthesis
            // cell by rebuilding with it and alternating the two binaries — the
            // predictor frame 36.87 → 37.37/37.53 ms, +0.9–1.2 % of the loop. A step
            // between the cache's write and the producer would overwrite the row in
            // the producer's slot, which the copy, emitted at the append, would have
            // survived — hence the order term. Nothing else writes a cache's span:
            // every node above it is a pure view, and an append writes one row (the
            // interval refusal below). A step the backend hosts instead is
            // deferred past *both* forms alike, so it is not this term's business.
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
            // The destination and span the pre-pass computed for this append, so the two passes
            // cannot disagree about either. Every lookup here can miss: an elided view has no
            // slot, a parked operand lives in the weight buffer's tagged byte space. A miss is a
            // refusal, not a panic. The span is the row's own width here, because a multi-outer
            // append left at the loop above.
            let Some(&(_, dst, span)) = dests.get(&node.id) else {
                continue;
            };
            if !self.offsets.contains_key(&row.id) {
                continue;
            }
            // One destination, or the copy stays. Any other append whose interval
            // inside the same cache root overlaps this one is a second writer of the
            // same bytes, so neither may be elided — whatever view, axis or position
            // produced the interval. This append's own entry is the one counted.
            let unique = dests
                .values()
                .filter(|(root, lo, rb)| {
                    *root == cache_root.id && *lo < dst + span && dst < lo + rb
                })
                .count()
                == 1;
            // Nothing between the producer's step and the append's may read the
            // cache: it would see the row early.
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

    /// The f16 mirror, materialised now. `None` means the arena refused one
    /// ([`F16Mirror`] states why it may); an admitted arena answers `Some` however
    /// often it is asked, so a caller asking is a reader. Never call this on a path
    /// that would not read the mirror — the call *is* the reader.
    pub(crate) fn f16_mirror(&self, device: &wgpu::Device) -> Option<&wgpu::Buffer> {
        self.f16_mirror.get(device)
    }

    /// Whether this node's f16 mirror range fits inside the mirror this arena
    /// plans — read from the plan, never from whether a reader has materialised
    /// the buffer, because `compile::lower` chooses between the f16 arm and the
    /// f32 one on this answer, before any allocation exists to ask.
    pub fn param_fits_f16_mirror(&self, id: NodeId) -> bool {
        let Some(mirror_bytes) = self.f16_mirror.planned else {
            return false;
        };
        f16_range_fits(self.offset(id), self.len_of(id), mirror_bytes)
    }

    /// Override the actual data length (in bytes) for a node — what the node
    /// writes, rather than the alignment-padded slot the plan reserved.
    pub(crate) fn set_actual_len(&mut self, id: NodeId, bytes: usize) {
        self.lens.insert(id, bytes);
    }

    /// Write f32 data into the node's slot. The queue performs an
    /// async transfer; subsequent kernel dispatches on the same queue
    /// see the new bytes. When the f16 mirror has been materialised, the same data
    /// is downcast into it at offset `f32_offset / 2`, so matmul kernels with f16
    /// weight bindings read it at half the bandwidth. An upload never materialises
    /// the mirror: writing it is not reading it.
    pub fn write_f32(&self, queue: &wgpu::Queue, id: NodeId, data: &[f32]) {
        let off = self.offset(id);
        // PACKED-BF16 params live ONLY in `bf16_weight_buffer`; do not widen
        // them into the f32 arena slot. Downcast f32→bf16 (lossless for a
        // bf16-origin value) and write packed. Safety net for any f32-path
        // upload (e.g. deferred-graph pending replay) of a packed param.
        if self.bf16_packed_nodes.contains(&id) && !is_weight_off(off) {
            self.write_bf16_packed_at(queue, off, data);
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(data);
        // Route through chunked/shard-safe writer — large uploads (params,
        // ConcatHost, cross-shard staging) used to truncate on Metal.
        self.write_bytes_range(queue, off, bytes);
        if !is_weight_off(off) {
            self.write_f16_shadow_at(queue, off, data);
        }
    }

    /// True iff `id` is stored in the packed-bf16 weight side-buffer.
    #[inline]
    pub fn is_bf16_packed(&self, id: NodeId) -> bool {
        self.bf16_packed_nodes.contains(&id)
    }

    /// Total bytes of the packed-bf16 weight side-buffer (`None` if unused).
    pub fn bf16_weight_buffer_bytes(&self) -> Option<u64> {
        self.bf16_weight_buffer.as_ref().map(|b| b.size())
    }

    /// Record, per byte offset, what a *parameter's* storage holds from there on: the bytes
    /// [`Self::param_storage_at`] answers with — what the host route's staged read of an
    /// operand there has to fit — and the encoding it names for that operand.
    ///
    /// A view is recorded too, bounded by the storage it actually reads: the planner
    /// aliases a view onto its root, so what is available at the view's offset is the
    /// root's storage from there on — not the view's *own* slot, which says only how much
    /// that node needs and would bound the whole parameter wherever a shrinking view
    /// shares its offset. The flat plan sizes a view's own slot as if it were an
    /// activation while the parameter underneath it keeps its native width, so the
    /// root's remainder is the only number that tells the truth here.
    ///
    /// Where two parameters' storages reach one offset — a view the plan placed past its
    /// own root's slot lands on the next parameter's start — the entry keeps the tighter
    /// bound, the safe direction, and carries no encoding: the key is the offset alone, so
    /// it cannot say which of the two a read there belongs to.
    ///
    /// Both regions are recorded — the activation arena's plan slots, and the parked
    /// weight buffer's own sizing ([`weight_param_bytes`], the function that placed
    /// them) — so a parked operand and an in-arena one are measured the same way.
    ///
    /// Callers: `from_plan_split` (it has the graph, which the plan does not carry) and
    /// `compile_static_inner`, for the arena `from_plan_with_scratch` builds — that
    /// constructor never sees a graph. Either way an arena is recorded once, and every
    /// arena the compile path builds carries the record.
    pub(crate) fn record_param_storage(&mut self, graph: &Graph) {
        self.param_slots.extend(param_storage_bounds(
            graph,
            &self.offsets,
            &self.weight_offsets,
            &self.plan_slots,
        ));
    }

    /// What a *parameter's* storage holds from `off` on — its bytes, and the encoding that
    /// parameter was declared with — or `None` when the record names no parameter's storage
    /// starting there.
    ///
    /// `None` is not "this is an activation": the record is keyed by byte offset alone, so
    /// it answers about a parameter's storage only where the caller already knows the
    /// operand is one ([`first_unstageable_parameter_operand`] holds the graph that says so;
    /// [`first_unstageable_operand`] the flag a step carried). An activation the planner put
    /// on a released slot starts where a parameter's storage did, and this answers for that
    /// offset all the same.
    ///
    /// The encoding is `None` as well where two parameters' storages reach the offset and the
    /// record cannot say which of them a read there reads ([`ParamStorage::dtype`]).
    ///
    /// `None` is also what an arena that was never recorded answers. The recording is an
    /// obligation of whoever builds the arena ([`Self::record_param_storage`]), and both
    /// constructions the compile path uses honour it. The plan-time check does not lean on
    /// that silence for an operand it knows is a parameter's — a `Param` operand with no
    /// record is refused rather than read (`lower::assert_host_route_stageable`).
    pub(crate) fn param_storage_at(&self, off: usize) -> Option<ParamStorage> {
        self.param_slots.get(&off).copied()
    }

    /// Register `id` (a BF16 `Op::MatMul` weight Param) to live PACKED in the
    /// bf16 side-buffer, allocating that buffer on first use. Sized at half
    /// the arena byte budget — one bf16 element per f32 slot at the same
    /// logical index, mirroring the f16 shadow. Only valid for un-tagged,
    /// unsharded arena params (callers gate on [`Self::bf16_packed_eligible`]).
    pub fn register_bf16_packed(&mut self, device: &wgpu::Device, id: NodeId) {
        if self.bf16_weight_buffer.is_none() {
            // Spans the arena: packed bytes sit at the param's arena byte offset.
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

    /// Whether `id` can be stored packed: unsharded main-arena param whose
    /// packed byte range fits one storage-binding window.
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
        // Whole packed buffer is bound at offset 0 (global bf16 indexing), so
        // it must fit one binding.
        self.size.max(256) <= max_binding
    }

    /// Write raw bf16 weight bytes for `id` into the packed side-buffer.
    /// `data` is the native little-endian bf16 byte stream (`ne*2` bytes).
    pub fn write_bf16_packed(&self, queue: &wgpu::Queue, id: NodeId, data: &[u8]) {
        let off = self.offset(id);
        if is_weight_off(off) {
            return;
        }
        self.write_bf16_packed_bytes_at(queue, off, data);
    }

    /// Downcast host f32 → bf16 and write into the packed side-buffer at the
    /// param's arena byte offset `off`.
    fn write_bf16_packed_at(&self, queue: &wgpu::Queue, off: usize, data: &[f32]) {
        let mut bytes: Vec<u8> = Vec::with_capacity(data.len() * 2);
        for &v in data {
            bytes.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
        self.write_bf16_packed_bytes_at(queue, off, &bytes);
    }

    /// Write a raw bf16 byte stream into the packed side-buffer at the param's
    /// arena byte offset `off`. Pads to a u32-word boundary so the shader's
    /// `array<u32>` view is well-formed.
    ///
    /// A per-compile buffer, never the shared weight buffer, so the weight
    /// sharing check does not apply here: these bytes are re-uploaded on every
    /// compile.
    fn write_bf16_packed_bytes_at(&self, queue: &wgpu::Queue, off: usize, data: &[u8]) {
        let Some(buf) = &self.bf16_weight_buffer else {
            return;
        };
        let packed_off = off;
        // Round the write up to a multiple of 4 bytes (one u32 word) so a
        // trailing odd bf16 element still lands in a fully-written word.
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

    /// Downcast host f32 data into the f16 mirror at `off` — only when a reader
    /// has already materialised it, because an upload is not a read.
    ///
    /// Skipping an unmaterialised mirror is correct only because every reader asks
    /// during compile, before any `write_f32` upload: a mirror materialised later
    /// would hold every *later* write and none of the earlier ones.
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

    /// Read a node's bytes back to host f32. Uses a fresh staging buffer;
    /// hot paths should call [`read_f32_pooled`] with a reused [`ReadbackStaging`].
    pub fn read_f32(&self, device: &wgpu::Device, queue: &wgpu::Queue, id: NodeId) -> Vec<f32> {
        read_f32_pooled(self, device, queue, id, &mut None)
    }

    /// Read a byte range from the arena (used for packed GGUF weights).
    ///
    /// Handles sharded arenas (range may span stripes) and large transfers.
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
            // Cross weight-shard: stitch.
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
        // Cross-stripe: stitch per-shard copies.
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

    /// Whether the weight bytes at `byte_off` are already in the shared weight buffer,
    /// written by a compile of the same scope — the predicate
    /// [`Self::skip_weight_write`] decides on, asked without counting a skip so a caller
    /// that only holds a copy to hand it over can ask before it materialises one.
    ///
    /// Yes only when all of these hold: this arena adopted the shared entry for a
    /// declared scope, the live entry for that scope is still the one it adopted
    /// (generation unchanged — a re-created entry means these bytes are not where this
    /// arena thinks), the entry's slots name this same scope for exactly this offset,
    /// and this arena has not written that offset itself. The last clause is the subtle
    /// one: a slot says that *another* compile for the same model wrote these bytes, so
    /// this one may drop the write — it does not say this arena may, and a second write
    /// to the same offset by the arena that placed them has to land.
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

    /// Whether a write that lands in the shared weight buffer can be skipped, and the
    /// count of what was skipped when it is ([`Self::weight_write_resident`]).
    fn skip_weight_write(&self, byte_off: usize, len: usize) -> bool {
        let resident = self.weight_write_resident(byte_off);
        if resident {
            SHARED_WEIGHT_SKIPPED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
            SHARED_WEIGHT_SKIPPED_WRITES.fetch_add(1, Ordering::Relaxed);
        }
        resident
    }

    /// Record that this arena wrote the weight bytes at `byte_off`: first for itself,
    /// so a later write to the same offset still lands, then for the scope's entry, so
    /// the next compile for this model can skip them.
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

    /// Write raw bytes into the arena at `byte_off`.
    ///
    /// Chunks large payloads (Metal `queue.write_buffer` can truncate above
    /// ~64 MiB) and splits at shard boundaries so a single call never writes
    /// past the end of a physical stripe.
    ///
    /// The one place a write into the shared weight buffer is *decided*: every weight
    /// upload — `write_f32`'s weight-tagged branch, `set_param_bytes`, a parameter's raw
    /// bytes — arrives here or at `write_bytes_recording`, so the sharing check below
    /// covers all of them. A path that called `queue.write_buffer` on
    /// [`Self::weight_buffer`] directly would re-upload silently and defeat the sharing
    /// with no sign of it.
    pub fn write_bytes_range(&self, queue: &wgpu::Queue, byte_off: usize, data: &[u8]) {
        self.write_bytes_recording(queue, byte_off, data, Some(byte_off));
    }

    /// [`Self::write_bytes_range`], with the scope's claim made for `record` — the offset
    /// the shared pool keys the parameter by — instead of the write's own start. `None`
    /// writes the bytes and claims nothing.
    ///
    /// What a caller writing one piece of a parameter it does not hold whole passes, with
    /// `Some(base)` only on the piece that completes it: "resident" means the parameter is
    /// whole, so a compile that fails between two pieces must leave the next one writing
    /// them all, not multiplying over the ones that never landed. A `record` outside the
    /// weight buffer claims nothing: only a parked parameter has a slot in the pool.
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
        // Weight-buffer uploads must not use act-shard boundary math — the
        // WEIGHT_BUF_TAG base would make `% shard_size` nonsense and truncate.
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
                // `write_buffer` sizes must be multiples of 4 (a packed Q6_K
                // tensor of one block is 210 bytes). Slots start 4-aligned,
                // so the bytes up to the next multiple are this slot's own
                // padding: zero-fill them.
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

/// Reusable MAP_READ staging buffer for output readback.
pub struct ReadbackStaging {
    buffer: wgpu::Buffer,
    capacity: usize,
}

/// Fixed 256 B MAP_READ staging for scalar (≤16 B) readback — avoids
/// `map_buffer_on_submit` + full-layout decode on MoltenVK hot paths.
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

/// True when fused readback can use the tiny scalar fast path.
pub fn use_tiny_readback(layout: &ReadbackLayout, num_outputs: usize) -> bool {
    num_outputs == 1 && layout.total_bytes <= 16
}

/// After submit: decode one f32 vector from an already-mapped tiny staging buffer.
pub fn decode_tiny_mapped_f32(staging: &wgpu::Buffer, len: usize) -> Vec<f32> {
    let len = len.max(4);
    let slice = staging.slice(..len as u64);
    let view = slice.get_mapped_range().expect("buffer slice mapped");
    let out = bytemuck::cast_slice::<u8, f32>(&view[..len]).to_vec();
    drop(view);
    staging.unmap();
    out
}

/// After submit: map only `len` bytes and decode one f32 vector.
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

    /// Grow-or-create staging for at least `min_bytes`.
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

/// Layout for batched output readback into a staging buffer.
#[derive(Debug, Clone)]
pub struct ReadbackLayout {
    pub regions: Vec<(usize, usize)>,
    pub total_bytes: usize,
}

impl ReadbackLayout {
    pub fn for_nodes(arena: &Arena, ids: &[NodeId]) -> Self {
        if ids.is_empty() {
            return Self {
                regions: Vec::new(),
                total_bytes: 0,
            };
        }
        if ids.len() == 1 {
            let len = arena.len_of(ids[0]);
            return Self {
                regions: vec![(0, len)],
                total_bytes: len,
            };
        }
        let mut regions = Vec::with_capacity(ids.len());
        let mut total = 0usize;
        for &id in ids {
            let len = arena.len_of(id);
            let start = total;
            total = align4(start + len);
            regions.push((start, len));
        }
        Self {
            regions,
            total_bytes: total,
        }
    }
}

/// Append arena→staging copies to an encoder (no submit).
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

/// Map staging after submit and decode f32 outputs (one poll).
pub fn map_readback_f32(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    layout: &ReadbackLayout,
) -> Vec<Vec<f32>> {
    map_readback_f32_after_submit(device, staging, layout)
}

/// Block until the submission that produced the readback has finished and its
/// buffer-map callback has fired, then return.
///
/// A single submission-index `Wait` replaces the old 64–256 `poll(Poll)`
/// busy-spin followed by a full `Wait`. Each `Poll` maintain pass costs tens of
/// microseconds on Metal, so the spin alone added ~3 ms of pure CPU overhead per
/// run — the dominant cost for small graphs (an MNIST CNN forward dropped from
/// ~3.4 ms to sub-millisecond). wgpu invokes the buffer-map callback as part of
/// the poll, so the mapped range is ready when this returns.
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

/// Schedule `map_async` on the encoder so mapping starts with submit (wgpu 29+).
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

fn map_readback_f32_after_submit(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    layout: &ReadbackLayout,
) -> Vec<Vec<f32>> {
    if layout.regions.is_empty() {
        return Vec::new();
    }
    let total = layout.total_bytes;
    let slice = staging.slice(..total as u64);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = sender.send(r);
    });
    crate::backend::note_device_wait();
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    receiver.recv().unwrap().unwrap();

    let view = slice.get_mapped_range().expect("buffer slice mapped");
    let bytes = &view[..];
    let mut outs = Vec::with_capacity(layout.regions.len());
    for &(start, len) in &layout.regions {
        let chunk = &bytes[start..start + len];
        outs.push(bytemuck::cast_slice::<u8, f32>(chunk).to_vec());
    }
    drop(view);
    staging.unmap();
    outs
}

/// Decode f32 outputs after submit + map callback (used with [`schedule_readback_map`]).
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
    let bytes = &view[..];
    let mut outs = Vec::with_capacity(layout.regions.len());
    for &(start, len) in &layout.regions {
        let chunk = &bytes[start..start + len];
        outs.push(bytemuck::cast_slice::<u8, f32>(chunk).to_vec());
    }
    drop(view);
    staging.unmap();
    outs
}

/// Read one node via a reused staging buffer (one submit + one poll).
pub fn read_f32_pooled(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    id: NodeId,
    staging: &mut Option<ReadbackStaging>,
) -> Vec<f32> {
    let off = arena.offset(id);
    let len = arena.len_of(id);
    let n_elems = len / 4;
    if n_elems == 0 {
        return Vec::new();
    }
    ReadbackStaging::prepare(device, staging, len);
    let staging = staging.as_ref().expect("staging");
    let (src, local) = arena.resolve_w(off);

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mahbot-rlx-wgpu readback enc"),
    });
    enc.copy_buffer_to_buffer(src, local as u64, &staging.buffer, 0, len as u64);
    crate::backend::note_device_submit();
    queue.submit(std::iter::once(enc.finish()));

    let slice = staging.buffer.slice(..len as u64);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = sender.send(r);
    });
    crate::backend::note_device_wait();
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    receiver.recv().unwrap().unwrap();

    let view = slice.get_mapped_range().expect("buffer slice mapped");
    let out: Vec<f32> = bytemuck::cast_slice::<u8, f32>(&view).to_vec();
    drop(view);
    staging.buffer.unmap();
    out
}

/// Read several nodes with one submit + one poll (contiguous staging layout).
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
    let layout = ReadbackLayout::for_nodes(arena, ids);
    ReadbackStaging::prepare(device, staging, layout.total_bytes);
    let staging_buf = staging.as_ref().expect("staging").buffer().clone();

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mahbot-rlx-wgpu readback batch enc"),
    });
    encode_readback_copies(&mut enc, arena, &staging_buf, ids, &layout);
    crate::backend::note_device_submit();
    queue.submit(std::iter::once(enc.finish()));
    map_readback_f32(device, &staging_buf, &layout)
}

impl Arena {
    /// Read several byte ranges of the arena with **one** submission and **one**
    /// map: the batched form of [`Self::read_bytes_range`], whose per-range
    /// staging buffer, submit and poll this folds into one of each, so the round
    /// trip is the call's and not the range's. A range that crosses a physical
    /// stripe is still stitched.
    ///
    /// Answers in the order asked, one `Vec<f32>` per `(byte offset, bytes)`,
    /// each range a non-empty multiple of 4 — the copy and the decode both want
    /// that. Offsets are passed through to [`Arena::resolve_w`], so a
    /// weight-tagged one reads the weight buffer.
    pub fn read_f32_ranges(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ranges: &[(usize, usize)],
    ) -> Vec<Vec<f32>> {
        if ranges.is_empty() {
            return Vec::new();
        }
        // Regions laid out end to end, each padded to a 4-byte boundary: a
        // `copy_buffer_to_buffer` offset must be COPY_BUFFER_ALIGNMENT-aligned.
        let mut layout = ReadbackLayout {
            regions: Vec::with_capacity(ranges.len()),
            total_bytes: 0,
        };
        for &(_, len) in ranges {
            let start = layout.total_bytes;
            layout.total_bytes = align4(start + len);
            layout.regions.push((start, len));
        }
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mahbot-rlx-wgpu range readback"),
            size: layout.total_bytes as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mahbot-rlx-wgpu range readback enc"),
        });
        for (&(off, len), &(dst, _)) in ranges.iter().zip(layout.regions.iter()) {
            self.encode_range_copies(&mut enc, &staging, off, dst, len);
        }
        crate::backend::note_device_submit();
        queue.submit(std::iter::once(enc.finish()));
        map_readback_f32(device, &staging, &layout)
    }

    /// Append the copies `len` bytes at the arena byte offset `off` need into
    /// `staging` at `dst`. Each *physical* stripe is a buffer of its own, so a
    /// range that crosses one is more than one copy; a geometry addressed whole
    /// — one buffer, however many bind-sized windows it spans — is one copy
    /// whatever the range.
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

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_compile::memory::{BufferSlot, MemoryPlan};
    use mahbot_rlx_ir::NodeId;
    use std::collections::HashMap;

    #[test]
    fn f16_shadow_arena_accounts_for_copy_alignment_padding() {
        // Three f32 elements → six f16 bytes, padded to eight for wgpu
        // COPY_BUFFER_ALIGNMENT. The old `arena_size / 2` sizing was two
        // bytes short at this slot boundary.
        assert_eq!(f16_shadow_arena_size(&plan_of(&[(NodeId(0), 32, 12)])), 24);
    }

    /// The mirror is a plan first and an allocation second: a compiled path that
    /// never reads it pays nothing, and the answer a route decision takes from it
    /// (`param_fits_f16_mirror`) is the plan's — so materialising the buffer cannot
    /// move a graph from one arm to another.
    #[test]
    fn the_f16_mirror_is_planned_before_it_is_allocated() {
        let Some(dev) = test_device() else { return };
        let arena = Arena::from_plan(&dev.device, &plan_of(&[(NodeId(0), 0, 4096)]));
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

    /// A node's range fits only while its whole f16 image is inside the mirror, and
    /// a weight-buffer offset never does: that byte space is not what the mirror is
    /// laid out against.
    #[test]
    fn a_range_fits_the_mirror_only_up_to_its_planned_size() {
        let mib = 1024 * 1024;
        assert!(f16_range_fits(0, 4096, 4096));
        // 2 KiB of offset plus 2 KiB of data still lands inside 4 KiB.
        assert!(f16_range_fits(4096, 4096, 4096));
        // The same node one slot later does not.
        assert!(!f16_range_fits(4096, 8192, 4096));
        assert!(!f16_range_fits(mib, 4 * mib, mib));
        // A weight-buffer param lives in the other buffer and never fits.
        assert!(!f16_range_fits(WEIGHT_BUF_TAG, 4096, mib));
    }

    /// The admission terms are the refusal no caller may widen: no `SHADER_F16`,
    /// a `max_buffer_size` at or under 2 GiB, or `RLX_WGPU_NO_F16_SHADOW` set, and
    /// the arena plans no mirror at all.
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

    /// One `(node, offset, size)` per slot, in a plan of exactly their span. A
    /// weight-buffer offset is measured untagged, since it names a byte in the
    /// other buffer.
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

/// The stripe bound ([`MAX_SHARDS`]). Pure arithmetic — no device, no shader, no
/// allocation — which is the point: the geometry that took this host down has to
/// be refusable, and inspectable, without running it.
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
            .unwrap_or_default()
    }

    /// `(arena bytes, shard cap, stripes)`. The first rows are the killing lever — a
    /// few-MiB cap over a real workload's arena, which is what the bound exists to
    /// stop; the last ones are the deliberate small caps this backend's tests pin and
    /// which must keep working.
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
                // Catchable and self-describing: a caller can tell this apart from a
                // process death, and the message names the case and the geometry.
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
        // An adapter whose `max_buffer_size` exceeds 64× its storage-bind limit:
        // here an 8 GiB shard cap against a 64 MiB bind limit. A 6 GiB arena is
        // ONE allocated buffer, but spans 96 bind-sized windows. Counting the bind
        // dimension would exceed `MAX_SHARDS` and refuse a geometry that allocates
        // a single buffer — the wrong dimension — so the bound must be asked of
        // the physical geometry only.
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
}

/// The verdict of [`unstageable_reason`] for every encoding a parameter can have, in
/// both slots one can be given: a native one (what the flat plan gives a non-F32
/// `Param`) and a widened one — the four bytes per element the split plan gives a
/// parameter in the arena, and the weight buffer gives every parameter that is not
/// packed.
///
/// Pure — no device — and fed by hand, so it pins the verdict table and nothing else:
/// it does not go through the recording (`plan_node_slots` answers the flat plan's own
/// slots directly), so what a *real* arena records is pinned where the rule runs —
/// `tests/host_route_operand_fit.rs` (an in-arena `F16` parameter refused, its view
/// refused, an `F32` control computed) and `tests/ceiling_stageable.rs` (a parked `F16`
/// parameter staged and computed, a parked packed `U8` refused).
#[cfg(test)]
mod operand_stageability_tests {
    use super::*;
    use mahbot_rlx_ir::{DType, GraphExt};

    const NE: usize = 256;

    /// One record entry: `bytes` available there, declared with `dtype`.
    fn stored(bytes: usize, dtype: DType) -> ParamStorage {
        ParamStorage {
            bytes,
            dtype: Some(dtype),
        }
    }

    /// An arena's parameter-storage record over `(offset, bytes)` pairs, declared `F32` —
    /// the encoding is irrelevant to what these tests ask of it.
    fn record(pairs: &[(usize, usize)]) -> HashMap<usize, ParamStorage> {
        pairs
            .iter()
            .map(|&(off, bytes)| (off, stored(bytes, DType::F32)))
            .collect()
    }

    /// `(dtype, does its slot hold four bytes per element, verdict)`.
    const CASES: &[(DType, bool, Option<Unstageable>)] = &[
        // A four-byte element's native slot is already one f32 lane wide, so these
        // three get one row: both slots come out the same size for them.
        (DType::F32, false, None),
        (DType::I32, false, None),
        (DType::U32, false, None),
        // Widened to one lane on upload: stageable exactly where the slot holds one.
        (DType::F16, true, None),
        (DType::F16, false, Some(Unstageable::SlotTooNarrow)),
        (DType::Bool, true, None),
        (DType::Bool, false, Some(Unstageable::SlotTooNarrow)),
        // The upload's raw arms: four bytes read per stored byte / pair.
        (DType::U8, true, Some(Unstageable::StoredRaw)),
        (DType::U8, false, Some(Unstageable::StoredRaw)),
        (DType::I8, false, Some(Unstageable::StoredRaw)),
        (DType::BF16, true, Some(Unstageable::StoredRaw)),
        (DType::BF16, false, Some(Unstageable::StoredRaw)),
        // Widened to one lane on upload, read as the declared two.
        (DType::F64, true, Some(Unstageable::DeclaredWiderThanALane)),
        (DType::F64, false, Some(Unstageable::DeclaredWiderThanALane)),
        (DType::I64, true, Some(Unstageable::DeclaredWiderThanALane)),
        // No upload arm: nothing to stage, in any slot.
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

    /// A zero-element operand is no read at all — whatever its encoding, and whatever
    /// slot it got. Refusing one would be refusing a case the route computes, which is
    /// why the read is what decides: the zero-byte read returns before the encoding is
    /// consulted, so no dtype and no slot can refuse it.
    #[test]
    fn no_elements_is_no_read() {
        for dt in [DType::F64, DType::U8, DType::F16, DType::C128, DType::I16] {
            assert_eq!(unstageable_reason(dt, 0, 0), None, "{dt:?}");
        }
    }

    /// A shrinking view shares its root's offset, and the bound recorded there is what
    /// the *storage* holds from that offset on — the root's slot — not the view's own
    /// slot. Capping by the view's own slot would refuse a whole-parameter read that
    /// shares the offset, which the route computes correctly.
    ///
    /// The `KvAppend` row is the other half of the same question: the append writes a row
    /// but its output still aliases `cache` (input 0), so a view above one reads the
    /// cache's bytes and has to be bounded by them. `is_pure_view` alone stops the walk
    /// at the append, and the row fails if it does.
    #[test]
    fn a_shrinking_view_does_not_lower_the_parameters_bound() {
        let mut g = Graph::new("param-view-bounds");
        // `F16`, so the encoding an entry records is one a stand-in would not carry.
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

    /// Two parameters' storages can reach one offset — a view the plan placed past its own
    /// root's slot lands on the next parameter's start. The key is the offset alone, so
    /// the entry keeps the tighter of the two bounds and stops naming an encoding, rather
    /// than stating the encoding of whichever parameter it happened to keep.
    #[test]
    fn an_offset_two_parameters_reach_names_no_encoding() {
        let mut g = Graph::new("two-params-one-offset");
        // The split plan gives an in-arena parameter `ne * 4` bytes, so this `F64`
        // parameter's view at element 4 is planned 32 bytes in — exactly where `b` starts.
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

    /// The safe default at the plan-time check: a parameter operand the arena's record
    /// cannot answer for is refused, not read as an activation. `None` where it answers —
    /// and for an operand that is an activation's own bytes, whatever the record says.
    #[test]
    fn an_unrecorded_parameter_is_not_an_activation() {
        let mut g = Graph::new("unrecorded-param");
        let p = g.param("p", mahbot_rlx_ir::Shape::new(&[8], DType::F32));
        let view = g.narrow_(p, 0, 2, 4);
        let x = g.input("x", mahbot_rlx_ir::Shape::new(&[8], DType::F32));
        g.set_outputs(vec![view, x]);
        let operands = [(p, 256usize), (view, 264), (x, 512)];

        // An arena that was never recorded: both parameter operands are unanswerable, the
        // activation is not a parameter's storage at all.
        let nothing = HashMap::new();
        assert_eq!(
            first_unrecorded_parameter(&g, &nothing, &operands),
            Some((p, 256))
        );
        // A complete record answers for the parameter and for the view over it.
        let recorded = record(&[(256, 32), (264, 24)]);
        assert_eq!(first_unrecorded_parameter(&g, &recorded, &operands), None);
        // A record that stops at the parameter: the view is a parameter's storage too,
        // and one the record misses is refused rather than assumed to be an activation.
        let partial = record(&[(256, 32)]);
        assert_eq!(
            first_unrecorded_parameter(&g, &partial, &operands),
            Some((view, 264))
        );
    }

    /// An operand that is not a parameter's storage is not judged against one. The record
    /// is keyed by offset alone, so a plan that puts a released slot to another use places
    /// an activation's bytes where a parameter's storage starts; asking there would refuse
    /// a read the route computes correctly. The parameter's own operand, same offset, is
    /// still judged — and still refused while its slot is narrower than the read.
    #[test]
    fn an_activation_at_a_parameters_offset_is_not_judged_against_it() {
        let mut g = Graph::new("activation-on-a-released-slot");
        let p = g.param("p", mahbot_rlx_ir::Shape::new(&[8], DType::F16));
        let x = g.input("x", mahbot_rlx_ir::Shape::new(&[16], DType::F32));
        g.set_outputs(vec![p, x]);
        // The parameter's storage starts here, and holds its native two bytes per element.
        let record = record(&[(256, 16)]);
        // Both operands sit at that offset: the parameter, and the activation the planner
        // put on the slot it released. The activation is first, so without the identity
        // filter its read (64 B > 16 B) is what the walk would return.
        let operands = [(x, 256usize, DType::F32, 16), (p, 256, DType::F16, 8)];
        assert_eq!(
            first_unstageable_parameter_operand(&g, &record, operands),
            Some((p, 256, DType::F16, Unstageable::SlotTooNarrow)),
            "the activation must not be judged, and the parameter's own read must still be"
        );
    }

    /// The run-time half of the same rule. That net has only the flags the step carried,
    /// so it must judge exactly the operands they name — the same record and the same
    /// offsets as above, so the two walks are shown to reach the same verdict.
    #[test]
    fn the_runtime_walk_judges_only_the_flags_the_step_carried() {
        let record = record(&[(256, 16)]);
        // The activation first, the parameter second, both at the recorded offset.
        let operands = [(256usize, DType::F32, 16), (256, DType::F16, 8)];
        assert_eq!(
            first_unstageable_operand(&record, &[false, true], operands),
            Some((256, DType::F16, Unstageable::SlotTooNarrow)),
            "an unflagged activation must be skipped, and the flagged parameter still judged"
        );
        // Flag the activation instead: it is judged by its own read, and nothing else.
        assert_eq!(
            first_unstageable_operand(&record, &[true, false], operands),
            Some((256, DType::F32, Unstageable::SlotTooNarrow)),
            "a flagged operand must be judged even when an unflagged one shares its offset"
        );
        // A flag list that does not match the operands is a caller defect, not a silent
        // narrowing of the net: the tail of the operand list would go unjudged.
        let short =
            std::panic::catch_unwind(|| first_unstageable_operand(&record, &[true], operands))
                .expect_err("a flag per operand is what makes the run-time walk whole");
        let msg = short.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(
            msg.contains("one param_operands flag per judged operand"),
            "got {msg}"
        );
    }

    /// The slot the flat plan gives an `F16` `Param` is four bytes per element — the
    /// width the typed upload writes and the width a one-byte `Param` is NOT given —
    /// the fact the in-arena verdict rests on (`node_slot_bytes` in `mahbot-rlx-compile`).
    /// Read through [`plan_node_slots`], the function the arena records its slots
    /// from, so this fails if that rule changes; what a *real* arena makes of the
    /// recording is pinned where the rule asks it, in `tests/host_route_operand_fit.rs`.
    ///
    /// `F16` was the refused encoding here until the flat plan started reserving the
    /// four bytes per element `set_param_typed` widens an `F16` parameter to (and
    /// `from_plan_split` already gave it). Without that, the upload overran the slot
    /// by half its length and the f16 mirror — sized from the same slot — could not
    /// hold the copy a mirror-reading matmul kernel needs. `Bool` is the one-byte
    /// encoding still refused, so the refusal rule keeps a live example.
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

/// The arena `graph` plans to on this backend — the passes `compile` runs
/// before planning, then its planner — without a device, plus the tail the
/// graph's own ops claim (`crate::backend::compute_scratch_bytes`). The staging
/// reserve is device-dependent and is not part of this device-free answer.
///
/// Compared with [`arena_binding_limit`], it says whether a compile would keep
/// the arena in one storage binding. Past that the arena is striped and any
/// op whose operands span two stripes runs on the host, much slower.
pub fn planned_arena_bytes(graph: Graph) -> usize {
    let (g, plan) = planned(graph);
    plan.arena_size + crate::backend::compute_scratch_bytes(&g).div_ceil(16) * 16
}

/// The largest single tensor's slot [`planned_arena_bytes`] would give it: an
/// arena past one binding is striped, and each tensor must fit a stripe.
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

/// The largest arena this device holds in one storage binding: its
/// `maxStorageBufferBindingSize` (and `maxBufferSize`), and on a 32-bit target
/// below the 3 GiB of [`WEIGHT_BUF_TAG`]. `None` before the device is up.
pub fn arena_binding_limit() -> Option<u64> {
    let l = crate::device::wgpu_device()?.device.limits();
    Some(
        l.max_storage_buffer_binding_size
            .min(l.max_buffer_size)
            .min(WEIGHT_BUF_TAG as u64),
    )
}
