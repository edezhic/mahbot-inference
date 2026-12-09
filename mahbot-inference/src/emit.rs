// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Weight plumbing and op helpers shared by the role graphs.
//!
//! Every graph in this crate is assembled on `mahbot-rlx-flow`: `ModelFlow` carries the
//! topology, a [`LayerStage`](mahbot_rlx_flow::LayerStage) per graph emits the blocks
//! through `FlowCtx`'s emission surface and `HirMut`'s op set, and the loader
//! above supplies the weights. Five weight paths:
//!
//! * **body and sound** rank-2 tensors (`Store::Packed`) — the file's own
//!   packed bytes through [`WeightSource::take_packed`], so
//!   `FlowCtx::linear` emits a fused `DequantMatMul`;
//! * **host** tensors (`Store::HostDequant`) — unpacked to f32 on the host and
//!   multiplied as a plain `MatMul`;
//! * **half-precision** tensors (`Store::F16Widened`) — declared F32 like every other
//!   parameter, but the host keeps the file's own width: the build records where the
//!   file's bytes are and the compile widens them a piece at a time as it writes the
//!   device (`crate::host_width`), so no f32 image is made;
//! * **f16** linears (`Store::F16Linear`) — a `MatMul` whose weight is an f16
//!   `Param`, for the tagger's rank-2 `F16` matrices (`crate::ced`), which the
//!   loader widens to f32, transposes and narrows back ([`Model::linear_f16`]):
//!   the declaration is the f16 multiply's, and the build carries the narrowed f16
//!   image until the session widens it into the parameter's arena. The packed route
//!   is every other file's.
//! * **packed row tables** ([`row_table`]) — a table the graph reads a few rows
//!   at a time keeps the file's own Q8_0 bytes and the rows are gathered and
//!   dequantised on device; any other scheme is widened to f32 and gathered.
//!
//! A `name#step` key is a stacked tensor read one step at a time (the code
//! predictor's fifteen LM heads), and takes the same paths on its slice.
//!
//! The large weights do not travel in the build: the packed path declares the parameter at
//! the file's own tensor length and records where the bytes are — the model file, a fused
//! projection of the file's own tensors — and `graphs::Runner::compile` binds that at
//! session time. A transcription compiles one graph set per rung of its closed ladder — six
//! at most for a call, never one per chunk length — and every set binds the same weights,
//! which is what keeps a second shape's build from copying the body out of the file again: a
//! parameter the device already holds is neither written nor read for. Nothing packed keeps a
//! copy on the host, not even a zeroed one: a fused projection is written into its parameter
//! one part at a time, and a packed one is read from the file only when the device does not
//! hold it yet. A stacked tensor's step is the exception — it is a slice of a file tensor
//! rather than a tensor of its own, so the build carries that slice. The host paths carry
//! their bytes too: what `Store::HostDequant` dequantised is kept in `Kept` and handed over
//! as the build's own param, because a second layout reads it instead of the file, and an f16
//! linear's bytes ride in the build too, as the loader narrowed them rather than as the file
//! stores them ([`Model::linear_f16`]). A half-precision tensor on a convolution's or a
//! matmul weight's path carries neither: the build keeps its name, file and layout
//! (`HostWidth`) and the compile reads the file's own bytes, so the f32 image is never made.
//!
//! The helpers below also carry the other decisions: 1-D convolutions go
//! through 2-D with `[k, 1]` (never `[k, k]`, which silently takes the 2-D
//! branch), dilated and strided kernels use the op's own fields, ConvTranspose
//! uses the backend's transposed-convolution op, Snake uses the file's own
//! `exp(alpha)`/`exp(-beta)` tensors directly, and the codebook is read by
//! index rather than searched.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use mahbot_rlx_flow::{FlowCtx, GgufPackedLinear, PackedBlob, WeightSource};
use mahbot_rlx_gguf::bytes_for_public;
use mahbot_rlx_ir::hir::{HirGraphExt, HirMut};
use mahbot_rlx_ir::op::{Activation, MaskKind, PadMode, ReduceOp};
use mahbot_rlx_ir::{DType, Dim, HirNodeId, HirOp, Op, Shape};

use crate::host_width::Layout;
use crate::loader::{self, Model, Store};

// The build record, one per thread: what the graph being built was served from, and what
// each of its placeholders stands for. `graphs::Runner::compile` reads it, and
// `clear_origins` empties it when a build starts and again when its compile has bound every
// parameter. A build that fails before its compile leaves it standing until the next build
// on this thread, or `clear_weight_caches` on this thread — the one window in which a model
// file outlives its last user.
thread_local! {
    /// Which model file served each tensor name of the graph being built, so its
    /// compile can declare the scope its weights belong to ([`scope_of`]) and bind a
    /// placeholder from the file it stands in for. Per thread, like the scope it feeds:
    /// two builds running at once cannot overwrite each other's names and hand one
    /// model's weights another model's scope. [`take_origins`] empties it.
    static ORIGINS: std::cell::RefCell<Option<std::collections::HashMap<String, Arc<str>>>> =
        const { std::cell::RefCell::new(None) };
    /// The names whose bytes the build handed over as a placeholder: their real bytes
    /// are bound at compile time from [`CACHED`], [`BOUND`], [`FUSED`] or the build's own
    /// bytes. A placeholder whose source cannot be found is a compile error naming the
    /// tensor (`graphs::Runner::compile`), never a model run on zeros.
    static PLACEHOLDERS: std::cell::RefCell<Option<HashSet<String>>> =
        const { std::cell::RefCell::new(None) };
    /// The fused projections the build being made hands over as placeholders: which
    /// file's tensors their rows join, in the order the parameter's rows are laid out.
    /// The concatenation itself never exists on the host ([`Fused`]).
    static FUSED: std::cell::RefCell<Option<std::collections::HashMap<String, Fused>>> =
        const { std::cell::RefCell::new(None) };
    /// The model file each packed placeholder's bytes are read from, by tensor name — the
    /// build's own record, like [`FUSED`], so the compile holds what it needs and two
    /// builds of one file cannot take each other's entry away.
    static BOUND: std::cell::RefCell<Option<std::collections::HashMap<String, Arc<Model>>>> =
        const { std::cell::RefCell::new(None) };
    /// The parameters the build hands over at the file's width, by tensor name: the file's
    /// tensor, the width it is stored at and the order the graph's declaration wants them in.
    /// The compile reads the file and widens the bytes as it writes the device
    /// (`crate::host_width::pieces`), so the f32 image is never made.
    static HOST_WIDTH: std::cell::RefCell<Option<HashMap<String, HostWidth>>> =
        const { std::cell::RefCell::new(None) };
}

/// A parameter whose values the compile widens out of the model file as it writes them: the
/// file's tensor, the width it is stored at, and the order the graph's declaration wants.
///
/// The `Param` is declared F32 — the declaration is what picks the kernel, and it is the same
/// one the f32 image took — and this stands in for the image the build used to carry. Nothing
/// is read here: the compile reads the tensor through the upload's window, only when the device
/// does not already hold it.
pub(crate) struct HostWidth {
    pub model: Arc<Model>,
    pub key: String,
    pub file: mahbot_rlx_gguf::GgmlType,
    pub layout: Layout,
}

/// A fused projection a build handed over as a placeholder: the file's tensors whose rows
/// its parameter holds, in the order the parameter's rows are laid out. The compile writes
/// each part at its own offset in the parameter ([`crate::graphs::Runner::compile`]), so the
/// joined blob is never materialised — the one copy is the device's.
#[derive(Clone)]
pub struct Fused {
    pub model: Arc<Model>,
    pub parts: Vec<String>,
}

/// Record that `key` was handed over as a placeholder.
fn note_placeholder(key: &str) {
    let name = bare_name(key);
    PLACEHOLDERS.with(|cell| {
        cell.borrow_mut()
            .get_or_insert_with(HashSet::new)
            .insert(name.to_string());
    });
}

/// Record what the placeholder of `key` joins, for the compile that binds it.
fn note_fused(key: &str, fused: Fused) {
    let name = bare_name(key);
    FUSED.with(|cell| {
        cell.borrow_mut()
            .get_or_insert_with(Default::default)
            .insert(name.to_string(), fused);
    });
}

/// The fused projection `key`'s placeholder joins: the compile binds the bytes of each part
/// and drops the record with the build it describes. Read, not taken, so a second ask for one
/// parameter inside a compile answers the same as the first.
pub fn fused_of(key: &str) -> Option<Fused> {
    FUSED.with(|cell| cell.borrow().as_ref()?.get(bare_name(key)).cloned())
}

/// Record that `key`'s packed placeholder is bound from `model`'s file.
fn note_bound(key: &str, model: &Arc<Model>) {
    BOUND.with(|cell| {
        cell.borrow_mut()
            .get_or_insert_with(Default::default)
            .insert(bare_name(key).to_string(), Arc::clone(model));
    });
}

/// The file a packed parameter's bytes come from, and the tensor to read: what the
/// build's placeholder stands in for, and the read a resident parameter makes unnecessary.
pub fn bound_weight(name: &str) -> Option<(Arc<Model>, String)> {
    let key = name.strip_suffix("\0q")?;
    let model = BOUND.with(|cell| cell.borrow().as_ref()?.get(bare_name(name)).cloned())?;
    // Only a tensor the file holds is read from it: a name it does not know must not be
    // guessed at.
    model.has(key).then(|| (model, key.to_string()))
}

/// Whether `key`'s bytes were a placeholder the compile has to resolve.
pub fn is_placeholder(key: &str) -> bool {
    PLACEHOLDERS.with(|cell| {
        cell.borrow()
            .as_ref()
            .is_some_and(|names| names.contains(bare_name(key)))
    })
}

/// Record that the build handed `key`'s values over at the file's width.
fn note_host_width(key: &str, width: HostWidth) {
    let name = bare_name(key);
    HOST_WIDTH.with(|cell| {
        cell.borrow_mut()
            .get_or_insert_with(HashMap::new)
            .insert(name.to_string(), width);
    });
}

/// The parameters the build being made handed over at the file's width, taken: the compile
/// widens each out of its file as it writes the device. Taken rather than read, because the
/// upload it describes happens once.
pub(crate) fn take_host_width() -> HashMap<String, HostWidth> {
    HOST_WIDTH
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_default()
}

/// The parameters the build being made handed over at the file's width, sorted by name: each
/// one's file and the tensor in it. Read, not taken — the compile takes them.
/// `tests/host_width.rs` and `tests/cold_read.rs` read it: which arm a build took, and the
/// file bytes its compile reads.
pub fn host_width_reads() -> Vec<(String, Arc<Model>, String)> {
    let mut reads: Vec<(String, Arc<Model>, String)> = HOST_WIDTH.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|widths| {
                widths
                    .iter()
                    .map(|(name, width)| {
                        (name.clone(), Arc::clone(&width.model), width.key.clone())
                    })
                    .collect()
            })
            .unwrap_or_default()
    });
    reads.sort_by(|a, b| a.0.cmp(&b.0));
    reads
}

/// The names the build being made handed over as placeholders, sorted: what a compile resolves
/// and what a failed compile clears. `tests/transcribe_build.rs` reads it: its refusal witness
/// needs the name the refusal should carry without parsing the message.
pub fn placeholders() -> Vec<String> {
    let mut names: Vec<String> = PLACEHOLDERS.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|names| names.iter().cloned().collect())
            .unwrap_or_default()
    });
    names.sort();
    names
}

/// The scope label a model's weights are shared under: its own file path.
fn origin_label(model: &Model) -> Arc<str> {
    Arc::from(model.path.display().to_string())
}

/// A parameter name without the markers a flow puts on it: the `#step` of a stacked
/// tensor and the NUL-suffixed dtype tag the typed map carries
/// (`blk.0.attn_q.weight\0q`).
fn bare_name(key: &str) -> &str {
    let key = split_step(key).map_or(key, |(name, _)| name);
    key.split('\0').next().unwrap_or(key)
}

/// Record that `key` was served from `model`. Overwrites, so the entry always names the
/// last model that served the name inside the build being made.
fn note_origin(key: &str, model: &Model) {
    note_origin_label(key, &origin_label(model));
}

/// [`note_origin`] without a model to name, so the bookkeeping can be exercised on its
/// own: the label is all the scope declaration reads.
fn note_origin_label(key: &str, label: &Arc<str>) {
    let name = bare_name(key);
    ORIGINS.with(|cell| {
        cell.borrow_mut()
            .get_or_insert_with(Default::default)
            .insert(name.to_string(), Arc::clone(label));
    });
}

/// The scope label every one of `names` was served from, or `None` when they disagree
/// or one is unknown. It peeks at the record rather than taking it: what served which name
/// describes the one graph build that just finished, and the compile that follows reads it
/// twice (for the scope, then for each parameter's bytes) before clearing it. A name no
/// path noted therefore answers `None` rather than an earlier build's model, which is what
/// keeps `scope_of` from attributing a graph to weights it was not built from. A compile
/// declares a sharing scope only from here, so a graph whose weights come from two files —
/// or from no [`LoaderWeights`] at all — uploads everything rather than risk skipping
/// another model's bytes.
pub fn scope_of<'a>(names: impl Iterator<Item = &'a str>) -> Option<Arc<str>> {
    let origins = peek_origins()?;
    let mut scope: Option<&Arc<str>> = None;
    for name in names {
        let this = origins.get(bare_name(name))?;
        match scope {
            Some(known) if known.as_ref() != this.as_ref() => return None,
            Some(_) => {}
            None => scope = Some(this),
        }
    }
    scope.cloned()
}

/// The origin record without emptying it: a compile reads it twice (for the scope, then
/// for each parameter's bytes) and clears it once both are done.
fn peek_origins() -> Option<HashMap<String, Arc<str>>> {
    ORIGINS.with(|cell| cell.borrow().clone())
}

/// Which model file served each tensor of the build that just finished. The compile that
/// follows takes this once and then calls [`clear_origins`]: it is how a packed parameter
/// finds the file its placeholder stands in for.
pub fn take_origins() -> HashMap<String, Arc<str>> {
    ORIGINS
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_default()
}

/// Forget every weight this process has read and dequantised, and every model it read
/// one from, so the next build reads the files again: what a caller that wants a cold
/// process asks for, and the only way to release the host copies a warm one keeps.
///
/// The placeholder record is *not* cleared here: it describes graphs that are already
/// built, and this call is exactly what makes their weights unresolvable. A build whose
/// bytes were released must still refuse to compile onto its zeros, so the record
/// survives until the compile that reads it.
pub fn clear_weight_caches() {
    cached().lock().unwrap_or_else(|e| e.into_inner()).clear();
    FUSED.with(|cell| *cell.borrow_mut() = None);
    BOUND.with(|cell| *cell.borrow_mut() = None);
    HOST_WIDTH.with(|cell| *cell.borrow_mut() = None);
    SEEN.get_or_init(|| std::sync::Mutex::new(HashSet::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    ORIGINS.with(|cell| *cell.borrow_mut() = None);
}

/// Forget the build's origin record, its fused projections, the files its packed
/// placeholders are bound from, the parameters it handed over at the file's width, its
/// placeholder record and the width it resolved for the host: all of them describe the one
/// build that just finished. Called when a build starts (so nothing an earlier, failed build
/// left can change it) and again when its compile has bound every parameter.
pub fn clear_origins() {
    ORIGINS.with(|cell| *cell.borrow_mut() = None);
    FUSED.with(|cell| *cell.borrow_mut() = None);
    BOUND.with(|cell| *cell.borrow_mut() = None);
    HOST_WIDTH.with(|cell| *cell.borrow_mut() = None);
    PLACEHOLDERS.with(|cell| *cell.borrow_mut() = None);
    crate::host_width::forget();
}

/// The weight source of one file: serves both weight paths.
pub struct LoaderWeights {
    pub model: Arc<Model>,
    /// The fused projections this build serves, by parameter name: the plan of the
    /// concatenation, and the tensors it joins. `take_packed` hands the flow a
    /// placeholder of the joined length and the compile fills it from the parts.
    fused: HashMap<String, FusePlan>,
}

impl LoaderWeights {
    pub fn new(model: Arc<Model>) -> Self {
        // A build starts here: the records name one build, and one that failed before its
        // compile must leave nothing that changes how a later build behaves.
        clear_origins();
        Self::of(model)
    }

    /// A weight source for one file of a [`PairWeights`] build, whose records are already
    /// the build's: only [`LoaderWeights::new`] starts a build, and a pair's second file
    /// must not wipe the first file's record.
    fn of(model: Arc<Model>) -> Self {
        Self {
            model,
            fused: HashMap::new(),
        }
    }

    /// Join packed `[out, in]` Q8 blobs along their rows — as one `DequantMatMul` over the
    /// joined parameter, whose rows the caller splits back out. False when any key is not
    /// packed or the schemes/in-dims differ — the caller then keeps the separate
    /// projections rather than changing arithmetic.
    ///
    /// Nothing is read here and no concatenation is made: the build carries a placeholder
    /// of the joined length and the compile binds the file's own tensors into it, one part
    /// at a time ([`Fused`]), so the joined blob never exists on the host. A plan, not
    /// bytes, so a refusal leaves nothing built.
    pub fn fuse_packed(&mut self, name: &str, keys: &[&str]) -> Result<bool> {
        let Some(plan) = self.fuse_plan(keys)? else {
            return Ok(false);
        };
        self.fused.insert(name.to_string(), plan);
        Ok(true)
    }

    /// What [`LoaderWeights::fuse_packed`] would produce, from the plans alone: the scheme,
    /// the in-dim, the concatenated out-dim, the joined length and the parts. `None` when
    /// the keys do not fuse.
    fn fuse_plan(&self, keys: &[&str]) -> Result<Option<FusePlan>> {
        let (mut scheme, mut in_dim, mut out_dim, mut total) = (None, None, 0usize, 0usize);
        for &key in keys {
            // A stacked tensor's step is a slice of a file tensor, not one: no graph in
            // this crate fuses one, and joining slices would need a read of part of a
            // tensor. The caller keeps its separate multiplies instead.
            if split_step(key).is_some() {
                return Ok(None);
            }
            let p = self.model.plan(key)?;
            if p.store != Store::Packed {
                return Ok(None);
            }
            let Some(n) = bytes_for_public(p.file, p.ggml_shape[0] * p.ggml_shape[1]) else {
                return Ok(None);
            };
            let Some(q) = loader::quant_of(p.file) else {
                return Ok(None);
            };
            let (i, o) = p.in_out();
            match (scheme, in_dim) {
                (Some(known), Some(known_in)) if known != q || known_in != i => return Ok(None),
                (Some(_), Some(_)) => {}
                _ => {
                    scheme = Some(q);
                    in_dim = Some(i);
                }
            }
            total += n;
            out_dim += o;
        }
        Ok(match (scheme, in_dim) {
            (Some(scheme), Some(in_dim)) => Some(FusePlan {
                scheme,
                in_dim,
                out_dim,
                total,
                parts: keys.iter().map(|key| (*key).to_string()).collect(),
            }),
            _ => None,
        })
    }
}

/// What [`LoaderWeights::fuse_packed`] would produce, from the plans alone.
struct FusePlan {
    scheme: mahbot_rlx_ir::quant::QuantScheme,
    in_dim: usize,
    out_dim: usize,
    total: usize,
    /// The file's tensors whose rows the joined parameter holds, in order.
    parts: Vec<String>,
}

static CACHED: std::sync::OnceLock<std::sync::Mutex<HashMap<(String, String), Kept>>> =
    std::sync::OnceLock::new();

/// Host f32 the process dequantised once, and the shape it is bound at: a second layout of
/// the same model reads it here instead of the file ([`serve_f32`]). The model file is part
/// of the key, so two models whose graphs use the same tensor names never read each other's
/// weights.
struct Kept {
    values: Arc<Vec<f32>>,
    dims: Vec<usize>,
}

/// Host weights below this are served the ordinary way: a norm's or a bias's bytes are not
/// worth an entry, and the cache then holds the linears that cost the read.
const CACHED_F32_MIN_BYTES: usize = 1 << 20;

/// The weights one shape has already asked for, by model file and tensor. A weight is kept
/// only when a *second* shape asks for it: a single pass — one listener, one synthesis,
/// which build each shape once — then pays no memory for a cache it would never read, while
/// a transcription's ladder asks for the same body once per rung and re-reads what is kept
/// here.
static SEEN: std::sync::OnceLock<std::sync::Mutex<HashSet<(String, String)>>> =
    std::sync::OnceLock::new();

/// `true` when this call is the second (or later) ask for the weight, and keeping it is
/// therefore worth the memory. What is kept lives on the host until [`clear_weight_caches`],
/// so a process that builds two shapes of one model — the wake bench's single-window and
/// grouped encoders, a transcription's rung ladder — carries one extra copy per kept weight
/// in every later footprint reading. Only the host f32 path is kept: a packed tensor, a fused
/// projection and a half-precision one are read from the model file at compile time and hold
/// nothing.
fn worth_keeping(model: &Model, key: &str) -> bool {
    let entry = (model.path.display().to_string(), key.to_string());
    match SEEN
        .get_or_init(|| std::sync::Mutex::new(HashSet::new()))
        .lock()
    {
        Ok(mut guard) => !guard.insert(entry),
        Err(_) => false,
    }
}

fn cached() -> &'static std::sync::Mutex<HashMap<(String, String), Kept>> {
    CACHED.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

/// Host f32 the process dequantised once, if it is this model's.
pub fn host_weight(origins: &HashMap<String, Arc<str>>, name: &str) -> Option<Arc<Vec<f32>>> {
    let label = origins.get(bare_name(name))?;
    let guard = cached().lock().ok()?;
    let kept = guard.get(&(label.to_string(), name.to_string()))?;
    Some(Arc::clone(&kept.values))
}

/// Record the file `key`'s packed placeholder is bound from, and hand back that placeholder:
/// the parameter is declared at the file's own tensor length, and the compile reads the file
/// into it ([`bound_weight`]) — or reads nothing, when the device already holds the bytes.
///
/// The declaration carries no bytes because nothing reads them: the length is the parameter's
/// shape, the residency test's operand and the shared weight pool's placement key, so
/// `graphs::Runner::compile` checks it against the file. A buffer behind it would be filled on
/// every build and never read.
fn serve_packed(key: &str, model: &Arc<Model>, len: usize) -> PackedBlob {
    note_bound(key, model);
    note_placeholder(key);
    PackedBlob::declared(len)
}

/// The shape the process has already read `key` at, if it has: the compile binds the
/// kept copy ([`host_weight`]), so a rebuild carries the shape and no values.
fn cached_dims(model: &Model, key: &str) -> Option<Vec<usize>> {
    let key = (model.path.display().to_string(), key.to_string());
    let guard = cached().lock().ok()?;
    Some(guard.get(&key)?.dims.clone())
}

/// Keep `values` for the rest of the process and hand back the placeholder the build
/// carries in their place — empty, because the compile binds the kept copy
/// ([`host_weight`]) and a zeroed buffer of the weight's size would be allocated and
/// never read; a weight too small to be worth an entry is handed over as it is, and
/// then the compile binds the build's own values.
fn serve_f32(
    model: &Model,
    key: &str,
    values: Vec<f32>,
    dims: Vec<usize>,
) -> (Vec<f32>, Vec<usize>) {
    if values.len() * 4 < CACHED_F32_MIN_BYTES || !worth_keeping(model, key) {
        return (values, dims);
    }
    let shared = Arc::new(values);
    if let Ok(mut guard) = cached().lock() {
        let entry = (model.path.display().to_string(), key.to_string());
        guard.insert(
            entry,
            Kept {
                values: Arc::clone(&shared),
                dims: dims.clone(),
            },
        );
    }
    note_placeholder(key);
    (Vec::new(), dims)
}

/// Split a `name#step` key: a stacked tensor (`[k, n, steps]`, the code
/// predictor's LM heads) read one step at a time. `None` for a plain name — and
/// a name is only ever taken this way by a stage that means it.
fn split_step(key: &str) -> Option<(&str, usize)> {
    let (name, step) = key.rsplit_once('#')?;
    if step.is_empty() || !step.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((name, step.parse().ok()?))
}

impl WeightSource for LoaderWeights {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        note_origin(key, &self.model);
        // The file's own width first, before the kept-copy test: a rank-2 tensor the file
        // stores at half width keeps no f32 image — the compile widens the file's bytes into
        // the parameter as it writes them ([`crate::host_width`]) — and an f32 image an
        // earlier build kept (the other arm of `MAHBOT_HOST_F16`) must not put it back on the
        // f32 route.
        if let Some((dims, widened)) = self.at_file_width(key, transpose)? {
            note_host_width(key, widened);
            return Ok((Vec::new(), dims));
        }
        // A weight this process has already read once is served from memory: every layout
        // of the model binds the same bytes, and the ladder's rungs are several layouts of
        // one body. The layout is part of the entry, so a transposed read is its own.
        let cached_key = if transpose {
            format!("{key}\0t")
        } else {
            key.to_string()
        };
        if let Some(dims) = cached_dims(&self.model, &cached_key) {
            // The compile binds the kept values, not this placeholder
            // (`graphs::Runner::compile`), so it is empty rather than a zeroed copy
            // of the weight the build would allocate and the compile never read.
            note_placeholder(&cached_key);
            return Ok((Vec::new(), dims));
        }
        let (vals, dims) = self.take_read(key, transpose)?;
        Ok(serve_f32(&self.model, &cached_key, vals, dims))
    }

    fn has(&self, key: &str) -> bool {
        match split_step(key) {
            Some((name, _)) => self.model.has(name),
            None => self.model.has(key),
        }
    }

    fn take_packed(&mut self, key: &str) -> Result<Option<GgufPackedLinear>> {
        note_origin(key, &self.model);
        if let Some(plan) = self.fused.get(key) {
            // A declaration of the joined length: the compile writes the file's own
            // tensors into it, one part at its own offset, so the concatenation itself
            // never exists on the host ([`Fused`]).
            note_fused(
                key,
                Fused {
                    model: Arc::clone(&self.model),
                    parts: plan.parts.clone(),
                },
            );
            note_placeholder(key);
            return Ok(Some(GgufPackedLinear {
                w_q: PackedBlob::declared(plan.total),
                scheme: plan.scheme,
                in_dim: plan.in_dim,
                out_dim: plan.out_dim,
                bias: Vec::new(),
            }));
        }
        if let Some((name, step)) = split_step(key) {
            return self.take_step_packed(name, step);
        }
        let p = self.model.plan(key)?.clone();
        match p.store {
            // The file's own bytes, as the body hands them over.
            Store::Packed => {
                let scheme = loader::quant_of(p.file)
                    .ok_or_else(|| anyhow!("`{key}` is planned packed but has no scheme"))?;
                let (in_dim, out_dim) = p.in_out();
                let w_q = serve_packed(key, &self.model, self.model.raw_len(key)?);
                Ok(Some(GgufPackedLinear {
                    w_q,
                    scheme,
                    in_dim,
                    out_dim,
                    bias: Vec::new(),
                }))
            }
            // Host-dequant, f16 and F32 tensors deliberately do not take this path.
            Store::HostDequant | Store::F32File | Store::F16Widened | Store::F16Linear => Ok(None),
        }
    }
}

impl LoaderWeights {
    /// The declaration a rank-2 tensor the file stores at half width takes when the host
    /// keeps the file's width (`crate::host_width`): the dims its parameter is declared at,
    /// and the record the compile widens out of the file. `None` leaves the weight on the f32
    /// route it took before.
    ///
    /// Only `MatMul`'s layout is served: a transposed read has no caller in this crate, and a
    /// step is a slice of a file tensor rather than one.
    fn at_file_width(&self, key: &str, transpose: bool) -> Result<Option<(Vec<usize>, HostWidth)>> {
        if transpose || split_step(key).is_some() {
            return Ok(None);
        }
        let p = self.model.plan(key)?;
        if p.ggml_shape.len() != 2 {
            return Ok(None);
        }
        let (k, n) = p.in_out();
        Ok(file_width(&self.model, key, p, Layout::MatMul { k, n })?
            .map(|widened| (vec![k, n], widened)))
    }

    /// The weight as the file hands it over: the f32 layout and values for `key`, read
    /// once per process and served from memory after that ([`serve_f32`]).
    fn take_read(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        if let Some((name, step)) = split_step(key) {
            if transpose {
                bail!("`{key}`: transpose is only defined for a whole 2-D weight");
            }
            return self.take_step(name, step);
        }
        let p = self.model.plan(key)?.clone();
        if p.ggml_shape.len() == 2 {
            // A 2-D weight is handed over in the matmul layout `[k, n]` with `n`
            // fastest — the one place the file's element order is rearranged.
            let (vals, k, n) = self.model.linear_f32(key)?;
            if transpose {
                return Ok((crate::loader::transpose(&vals, k, n), vec![n, k]));
            }
            return Ok((vals, vec![k, n]));
        }
        // Everything else keeps the file's element order (reversing the dims is
        // what makes that the RLX row-major order).
        let (vals, dims) = self.model.f32_file_order(key)?;
        if transpose {
            bail!("`{key}`: transpose is only defined for 2-D weights");
        }
        Ok((vals, dims))
    }

    /// One step of a stacked tensor as f32 in the matmul layout `[k, n]`
    /// (`n` fastest) — the fallback when the stack is not packed.
    ///
    /// It reads the whole stack for the one step, because serving these slices properly would
    /// keep the fifteen of them as f32 for the life of the process — about 126 MB where the
    /// packed route keeps 33.4 — and this arm is not the product path: every model this crate
    /// opens stores the head quantised.
    fn take_step(&mut self, name: &str, step: usize) -> Result<(Vec<f32>, Vec<usize>)> {
        let p = self.model.plan(name)?.clone();
        let (k, n) = (p.ggml_shape[0], p.ggml_shape[1]);
        let (vals, _) = self.model.f32_file_order(name)?;
        let w = linear_slice(&vals, step, k, n);
        Ok((w, vec![k, n]))
    }

    /// The same step, kept packed: the step slice lies contiguously in the
    /// file's order (`[out, in]`, `in` fastest, then the fifteen steps), so the
    /// file's own bytes are handed over without re-quantising or widening.
    ///
    /// Read from a window of the slice's own bytes ([`Model::with_mapped_range`]), not from the
    /// tensor: the fifteen levels each keep 2,228,224 bytes of a 33,423,360-byte stack, and a
    /// read of the whole stack per level is 501,350,400 bytes off the model file to keep
    /// 33,423,360 — the frame build's largest single cost, and linear in the level count.
    /// Measured with both routes in one harness, paired and alternating over three rounds with
    /// warm pages (`tests/predictor_draft.rs`): the fifteen reads fall from **64.1–64.6 ms to
    /// 2.5–2.6 ms** and the frame's build from about 65 ms to **3.3 ms**, one pass over the
    /// stack plus the emission. The resident set is what it was: the same fifteen slices, which
    /// are the stack.
    fn take_step_packed(&mut self, name: &str, step: usize) -> Result<Option<GgufPackedLinear>> {
        let p = self.model.plan(name)?.clone();
        if p.class != loader::Class::Stacked {
            bail!("`{name}#{step}`: `{name}` is not a stacked tensor");
        }
        let Some(scheme) = loader::quant_of(p.file) else {
            return Ok(None);
        };
        let (k, n) = (p.ggml_shape[0], p.ggml_shape[1]);
        let Some(per_step) = bytes_for_public(p.file, k * n) else {
            return Ok(None);
        };
        let at = step
            .checked_mul(per_step)
            .ok_or_else(|| anyhow!("`{name}#{step}`: step {step} at {per_step} bytes overflows"))?;
        // The window refuses a range past the tensor's end, so this read cannot come back short.
        let bytes = self
            .model
            .with_mapped_range(name, at, per_step, <[u8]>::to_vec)?;
        Ok(Some(GgufPackedLinear {
            w_q: bytes.into(),
            scheme,
            in_dim: k,
            out_dim: n,
            bias: Vec::new(),
        }))
    }
}

/// The weight source of a **pair**: one `WeightSource` over the body file and
/// its `mmproj`, so a graph that spans both files (mel → logits, say) has one
/// place its weights come from. Which file a key belongs to is decided by the
/// file it is found in — the two files' tensor names do not overlap, which the
/// loader's pair check is what makes sure of.
///
/// The two weight paths behave exactly as in [`LoaderWeights`]: body and sound
/// packed tensors go through `take_packed` (bytes, `DequantMatMul`), and host-dequant
/// tensors through `take` (host f32, plain `MatMul`). A half-precision tensor goes
/// through `take` too, but the host keeps the file's width and the compile widens it as
/// it writes the device (`crate::host_width`).
pub struct PairWeights {
    pub body: Arc<Model>,
    pub sound: Arc<Model>,
}

impl PairWeights {
    pub fn new(body: Arc<Model>, sound: Arc<Model>) -> Self {
        // A pair's build starts here too: one failed before its compile must leave nothing
        // that changes how a later build on this thread behaves.
        clear_origins();
        Self { body, sound }
    }

    fn file_of(&self, key: &str) -> Result<Arc<Model>> {
        // A `name#step` key belongs to whichever file owns `name`.
        let name = split_step(key).map(|(n, _)| n).unwrap_or(key);
        if self.body.has(name) {
            Ok(self.body.clone())
        } else if self.sound.has(name) {
            Ok(self.sound.clone())
        } else {
            bail!(
                "`{key}` is in neither file of the pair (`{}` / `{}`)",
                self.body.path.display(),
                self.sound.path.display()
            )
        }
    }

    /// The same call on whichever file owns the key.
    fn on_owner<T>(
        &mut self,
        key: &str,
        f: impl FnOnce(&mut LoaderWeights) -> Result<T>,
    ) -> Result<T> {
        let mut one = LoaderWeights::of(self.file_of(key)?);
        f(&mut one)
    }
}

impl WeightSource for PairWeights {
    fn take(&mut self, key: &str, transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        self.on_owner(key, |w| w.take(key, transpose))
    }

    fn has(&self, key: &str) -> bool {
        let name = split_step(key).map(|(n, _)| n).unwrap_or(key);
        self.body.has(name) || self.sound.has(name)
    }

    fn take_packed(&mut self, key: &str) -> Result<Option<GgufPackedLinear>> {
        self.on_owner(key, |w| w.take_packed(key))
    }
}

// ── emission helpers ───────────────────────────────────────────────

/// A `HirMut` view of the flow context's module. Cheap (`&mut HirModule`), so
/// each helper just asks for one instead of threading a borrow around.
pub fn h<'a>(ctx: &'a mut FlowCtx<'_>) -> HirMut<'a> {
    HirMut::new(ctx.hir())
}

/// A constant F32 tensor — the zeros of the upsample insertion and of every
/// norm's beta.
pub fn constant(ctx: &mut FlowCtx<'_>, dims: &[usize], value: f32) -> HirNodeId {
    let n: usize = dims.iter().product();
    let mut data = Vec::with_capacity(n * 4);
    for _ in 0..n {
        data.extend_from_slice(&value.to_le_bytes());
    }
    ctx.hir()
        .mir(Op::Constant { data }, vec![], Shape::new(dims, DType::F32))
}

pub fn zeros(ctx: &mut FlowCtx<'_>, dims: &[usize]) -> HirNodeId {
    constant(ctx, dims, 0.0)
}

/// A tensor of the file, F32, declared at `dims` (its own element order). One
/// leaf a name: a tensor already in the graph is handed back, file untouched
/// (see `declared_param`).
///
/// A tensor the file stores at half width is declared the same F32 leaf and its values are
/// widened as the compile writes them, so no f32 image is made (`crate::host_width`).
pub fn f32_param(
    ctx: &mut FlowCtx<'_>,
    model: &Arc<Model>,
    name: &str,
    dims: &[usize],
) -> Result<HirNodeId> {
    note_origin(name, model);
    let shape = Shape::new(dims, DType::F32);
    if let Some(id) = declared_param(ctx, name, &shape) {
        return Ok(id);
    }
    let want: usize = dims.iter().product();
    if let Some(widened) = file_width(model, name, model.plan(name)?, Layout::FileOrder)? {
        // A placeholder like any other: the build carries no values, and the compile binds the
        // file's bytes (`HostWidth`) — or refuses the parameter if that record never reaches it.
        note_host_width(name, widened);
        return Ok(synth_param(ctx, name, Vec::new(), dims));
    }
    let (vals, file_dims) = model.f32_file_order(name)?;
    if vals.len() != want {
        bail!(
            "`{name}`: {want} values wanted for {dims:?}, file has {} ({file_dims:?})",
            vals.len()
        );
    }
    Ok(synth_param(ctx, name, vals, dims))
}

/// The record a half-precision tensor keeps when the host keeps the file's width, in
/// `layout`: `None` for a tensor the file stores as f32 and for the arm that puts the f32
/// image back ([`crate::host_width`]).
///
/// The declaration is F32 either way, so the file's tensor must hold the graph's element count
/// at two bytes each: `graphs::Runner::compile` checks the read against the declaration and
/// refuses a short one rather than uploading a parameter that is read as zeros.
fn file_width(
    model: &Arc<Model>,
    name: &str,
    plan: &loader::Plan,
    layout: Layout,
) -> Result<Option<HostWidth>> {
    if plan.store != Store::F16Widened || !crate::host_width::keep()? {
        return Ok(None);
    }
    Ok(Some(HostWidth {
        model: Arc::clone(model),
        key: name.to_string(),
        file: plan.file,
        layout,
    }))
}

/// A prefix of a tensor's values (the first `count` of its own order): how
/// `position_embd` contributes only the positions a window needs. One leaf a
/// name, as [`f32_param`].
pub fn prefix_param(
    ctx: &mut FlowCtx<'_>,
    model: &Model,
    name: &str,
    dims: &[usize],
    count: usize,
) -> Result<HirNodeId> {
    note_origin(name, model);
    if let Some(id) = declared_param(ctx, name, &Shape::new(dims, DType::F32)) {
        return Ok(id);
    }
    let (vals, _) = model.f32_file_order(name)?;
    if count > vals.len() {
        bail!(
            "`{name}`: prefix {count} beyond the tensor's {} values",
            vals.len()
        );
    }
    if dims.iter().product::<usize>() != count {
        bail!("`{name}`: prefix {count} does not fill {dims:?}");
    }
    Ok(synth_param(ctx, name, vals[..count].to_vec(), dims))
}

/// A convolution kernel as the graph declares it: a rank-4 tensor as it is, a
/// rank-3 one (a 1-D convolution) with the unit axis inserted before the kernel,
/// so the kernel stays `[1, k]` and never `[k, k]`.
pub fn conv_param(ctx: &mut FlowCtx<'_>, model: &Arc<Model>, name: &str) -> Result<HirNodeId> {
    note_origin(name, model);
    let p = model.plan(name)?.clone();
    let dims = match p.dims.len() {
        4 => p.dims.clone(),
        3 => {
            let mut d = p.dims.clone();
            let k = d.pop().expect("kernel");
            d.push(1);
            d.push(k);
            d
        }
        other => bail!("`{name}`: conv weight of rank {other}"),
    };
    f32_param(ctx, model, name, &dims)
}

/// A 1-D convolution with a stride and a dilation on the ordinary `Op::Conv`
/// path. The HIR helper fixes dilation to `[1, 1]`; the op has carried a real
/// dilation field all along, so a dilated kernel does not have to be spread with
/// zeros (which costs both weights and multiplications).
#[allow(clippy::too_many_arguments)]
pub fn conv2d_dilated(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    weight: HirNodeId,
    kernel_size: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
    out_shape: Shape,
) -> HirNodeId {
    h(ctx).inner().mir(
        Op::Conv {
            kernel_size: kernel_size.to_vec(),
            stride: stride.to_vec(),
            padding: padding.to_vec(),
            dilation: dilation.to_vec(),
            groups,
        },
        vec![x, weight],
        out_shape,
    )
}

/// A ConvTranspose kernel as the op wants it: `[C_in, C_out, 1, k]` in the
/// file's own order. The backend's transposed convolution scatters the kernel
/// forward, so it is **not** flipped.
pub fn conv_transpose_param(
    ctx: &mut FlowCtx<'_>,
    model: &Model,
    name: &str,
) -> Result<(HirNodeId, usize, usize, usize)> {
    note_origin(name, model);
    let p = model.plan(name)?.clone();
    if p.dims.len() != 3 {
        bail!(
            "`{name}`: expected a rank-3 ConvTranspose kernel, got {:?}",
            p.dims
        );
    }
    let (cin, cout, k) = (p.dims[0], p.dims[1], p.dims[2]);
    let (vals, _) = model.f32_file_order(name)?;
    let node = synth_param(ctx, name, vals, &[cin, cout, 1, k]);
    Ok((node, cin, cout, k))
}

/// A linear projection: `FlowCtx::linear` picks the packed path for body
/// weights and the f32 `MatMul` for sound ones — one call site, two paths.
pub fn linear(
    ctx: &mut FlowCtx<'_>,
    x: &mahbot_rlx_flow::FlowValue,
    key: &str,
) -> Result<mahbot_rlx_flow::FlowValue> {
    ctx.linear(x, key, false)
}

/// The linear for a weight whose plan the loader declared as f16
/// ([`Store::F16Linear`]): one `MatMul` on an f16 `Param` instead of a fused
/// `DequantMatMul` over the file's packed bytes — the same topology, the same
/// projection.
///
/// It remains a separate entry rather than an argument to [`linear`] because
/// `linear` cannot see the model's plan store; for every other store it *is*
/// `linear`, called directly below.
///
/// The weight node is declared here and its bytes are attached at session time
/// ([`Model::linear_f16`]'s bytes go to `set_param_typed`, exactly as a packed
/// blob is): the graph carries a `Param`, not data. Nothing else about the
/// multiply changes — `Op::MatMul`'s output is the input's dtype (f32), so the
/// projection lands back in the f32 row the rest of the block reads, and the
/// accumulator is f32 inside the kernel.
///
/// A multiply that does not admit the cooperative f16 kernel's tile is refused
/// by name rather than quietly served by `matmul_f16_compute`, which is slower
/// than the packed route this call would have taken.
pub fn linear_encoder(
    ctx: &mut FlowCtx<'_>,
    model: &Model,
    x: &mahbot_rlx_flow::FlowValue,
    key: &str,
) -> Result<mahbot_rlx_flow::FlowValue> {
    let p = model.plan(key)?;
    if p.store != Store::F16Linear {
        return linear(ctx, x, key);
    }
    note_origin(key, model);
    let rank = x.shape.rank();
    let m = x.shape.dims()[rank - 2].unwrap_static();
    let (k, n) = p.in_out();
    if !loader::f16_multiply_admits(m, k, n) {
        bail!(
            "`{key}`: the f16 route was taken for another row count, but this multiply is \
             {m}×{k}×{n}, which does not admit the cooperative f16 kernel's tile \
             (m % 64, k % 32, n % 64); take the packed route for this graph"
        );
    }
    let shape = Shape::new(&[k, n], DType::F16);
    let w = ctx.hir().param(key, shape.clone());
    Ok(ctx.matmul(x, &mahbot_rlx_flow::FlowValue::new(w, shape)))
}

/// One fused multiply, split along its output rows into `dims` — q/k/v, q/k or gate/up.
/// The split is a `narrow` per part; the weight pass is one node.
pub fn linear_fused<const N: usize>(
    ctx: &mut FlowCtx<'_>,
    x: &mahbot_rlx_flow::FlowValue,
    key: &str,
    dims: [usize; N],
) -> Result<[HirNodeId; N]> {
    let fused = linear(ctx, x, key)?;
    let axis = ctx.node_shape(fused.hir_id())?.rank() - 1;
    let mut parts = [fused.hir_id(); N];
    let mut start = 0;
    for (part, len) in parts.iter_mut().zip(dims) {
        *part = narrow(ctx, fused.hir_id(), axis, start, len);
        start += len;
    }
    Ok(parts)
}

/// A block's q/k/v out of the one wide parameter a file's fuse joins at
/// `{p}.qkv.fused`: one packed multiply over the three widths, split back into q, k and v.
/// A caller whose file fuses only q and k takes [`linear_fused`] over `{p}.qk.fused` with
/// `v` on its own, and one whose file fuses neither emits the three [`linear`] calls.
pub fn qkv_fused(
    ctx: &mut FlowCtx<'_>,
    x: &mahbot_rlx_flow::FlowValue,
    p: &str,
    widths: [usize; 3],
) -> Result<[HirNodeId; 3]> {
    linear_fused(ctx, x, &format!("{p}.qkv.fused"), widths)
}

/// One block's three attention projections as three multiplies, each key through
/// [`linear_encoder`] on its own: the arm [`crate::graphs::block`] and the code
/// predictor's blocks keep for a file whose q/k/v cannot share one parameter (all three
/// packed, one scheme, one in-dim, as [`LoaderWeights::fuse_packed`] answers), and what
/// the wave transformer always does.
pub fn qkv(
    ctx: &mut FlowCtx<'_>,
    model: &Model,
    x: HirNodeId,
    m: usize,
    d: usize,
    keys: [&str; 3],
) -> Result<[HirNodeId; 3]> {
    let value = mahbot_rlx_flow::FlowValue::new(x, Shape::new(&[m, d], DType::F32));
    let mut out = [x; 3];
    for (i, key) in keys.iter().enumerate() {
        out[i] = linear_encoder(ctx, model, &value, key)?.hir_id();
    }
    Ok(out)
}

/// A bias tensor as an NCHW broadcastable `[1, C, 1, 1]`.
pub fn conv_bias(
    ctx: &mut FlowCtx<'_>,
    model: &Arc<Model>,
    name: &str,
    c: usize,
) -> Result<HirNodeId> {
    f32_param(ctx, model, name, &[1, c, 1, 1])
}

/// `[1, C, 1, L]` → `[L, C]`.
pub fn to_lc(ctx: &mut FlowCtx<'_>, x: HirNodeId, c: usize, l: usize) -> HirNodeId {
    let t = h(ctx).reshape_(x, vec![c as i64, l as i64]);
    h(ctx).transpose_(t, vec![1, 0])
}

/// SnakeBeta as the file stores it: `x + beta · sin²(alpha · x)`. The GGUF's
/// `alpha` tensor already holds `exp(alpha)` and `beta` holds `exp(-beta)`, which
/// is the reference's inverse magnitude; applying `exp` here again would invert
/// it and is the difference that made the codec waveform wrong.
pub fn snake_beta(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    alpha: HirNodeId,
    beta: HirNodeId,
    c: usize,
    l: usize,
) -> HirNodeId {
    let full = Shape::new(&[1, c, 1, l], DType::F32);
    let mut g = h(ctx);
    let a = g.reshape_(alpha, vec![1, c as i64, 1, 1]);
    let b = g.reshape_(beta, vec![1, c as i64, 1, 1]);
    let arg = g.mul(a, x);
    let s = g.activation(Activation::Sin, arg, full);
    let s2 = g.mul(s, s);
    let scale = g.mul(b, s2);
    g.add(x, scale)
}

/// `y = softmax(q·kᵀ/√d)·v` by the core's own attention op, at the op's own
/// `1/√head_dim` scale.
pub fn attention(
    ctx: &mut FlowCtx<'_>,
    q: HirNodeId,
    k: HirNodeId,
    v: HirNodeId,
    heads: usize,
    head_dim: usize,
    kind: MaskKind,
    out: &[usize],
) -> HirNodeId {
    h(ctx).attention_kind(q, k, v, heads, head_dim, kind, Shape::new(out, DType::F32))
}

/// `x + y` with the shape of `x` (broadcast where the caller means it to).
pub fn add(ctx: &mut FlowCtx<'_>, x: HirNodeId, y: HirNodeId) -> HirNodeId {
    h(ctx).add(x, y)
}

pub fn mul(ctx: &mut FlowCtx<'_>, x: HirNodeId, y: HirNodeId) -> HirNodeId {
    h(ctx).mul(x, y)
}

pub fn sub(ctx: &mut FlowCtx<'_>, x: HirNodeId, y: HirNodeId) -> HirNodeId {
    h(ctx).sub(x, y)
}

pub fn gelu(ctx: &mut FlowCtx<'_>, x: HirNodeId, dims: &[usize]) -> HirNodeId {
    h(ctx).activation(Activation::Gelu, x, Shape::new(dims, DType::F32))
}

pub fn silu(ctx: &mut FlowCtx<'_>, x: HirNodeId, dims: &[usize]) -> HirNodeId {
    h(ctx).activation(Activation::Silu, x, Shape::new(dims, DType::F32))
}

pub fn ln(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    gamma: HirNodeId,
    beta: HirNodeId,
    eps: f32,
) -> HirNodeId {
    h(ctx).ln(x, gamma, beta, eps)
}

pub fn rms_norm(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    gamma: HirNodeId,
    eps: f32,
    dims: &[usize],
) -> HirNodeId {
    let beta = zeros(ctx, &[dims[dims.len() - 1]]);
    h(ctx).rms_norm(x, gamma, beta, eps)
}

pub fn reshape(ctx: &mut FlowCtx<'_>, x: HirNodeId, dims: &[i64]) -> HirNodeId {
    h(ctx).reshape_(x, dims.to_vec())
}

pub fn narrow(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    axis: usize,
    start: usize,
    len: usize,
) -> HirNodeId {
    h(ctx).narrow_(x, axis, start, len)
}

/// Gather rows of a table by index (`axis = 0`).
pub fn gather(ctx: &mut FlowCtx<'_>, table: HirNodeId, indices: HirNodeId) -> HirNodeId {
    h(ctx).gather_(table, indices, 0)
}

/// A table the graph reads by row: the file's packed bytes read on device, or the
/// f32 image [`loader::row_route`] widens it to.
pub enum Table {
    /// A `U8` param of the file's own bytes, gathered and dequantised on device.
    Packed {
        node: HirNodeId,
        geometry: loader::PackedRows,
    },
    /// One f32 param of the whole table, gathered by index.
    Widened(HirNodeId),
}

/// The parameter a packed row table is declared as: one `U8` lane per byte of the
/// file's own packed bytes. [`row_table`] declares exactly this, so its route and
/// length are pinned by a test that needs no model; that the frame graph declares
/// *this* parameter is `tests/loop_shape.rs`'s model-gated case.
pub fn packed_table_param(geometry: &loader::PackedRows) -> Shape {
    Shape::new(&[geometry.bytes], DType::U8)
}

/// The table `name`, served the way [`loader::row_route`] decides. The packed arm
/// declares a `Param` of the file's own bytes, bound at compile time like any packed
/// weight; the widened arm is one f32 param of `[rows, cols]`. The packed route has
/// no host fallback — see [`gather_rows`].
pub fn row_table(ctx: &mut FlowCtx<'_>, model: &Arc<Model>, name: &str) -> Result<Table> {
    let p = model.plan(name)?;
    match loader::row_route(p) {
        loader::Rows::Packed(geometry) => {
            // The `\0q` key is what makes this a packed parameter: the compile
            // binds its bytes from the file ([`bound_weight`]) and skips the read
            // when the device already holds them.
            let key = format!("{name}\0q");
            let shape = packed_table_param(&geometry);
            note_origin(name, model);
            if let Some(node) = declared_param(ctx, &key, &shape) {
                return Ok(Table::Packed { node, geometry });
            }
            let blob = serve_packed(&key, model, geometry.bytes);
            let node = ctx.synth_typed_param(&key, blob.into_bytes(), shape);
            Ok(Table::Packed { node, geometry })
        }
        loader::Rows::Widened { rows, cols } => {
            Ok(Table::Widened(f32_param(ctx, model, name, &[rows, cols])?))
        }
    }
}

/// `bias` rows into `table`, gathered: the one call each stage makes, on either
/// route. `bias` is the level's first row (`level * vocab`).
///
/// The packed route is an `Op::Custom`, so the memory planner's host-indexing pin —
/// which matches op *variants* — cannot see it, and a frame graph that loses its last
/// `Gather` plans with tighter slot reuse: one `narrow_split` copy per block-level
/// instead of the absorbed fold (`tests/loop_shape.rs` pins the count). It also has no
/// host fallback — it addresses the arena absolutely, so a binding window smaller than
/// the arena refuses the compile.
pub fn gather_rows(
    ctx: &mut FlowCtx<'_>,
    table: &Table,
    indices: HirNodeId,
    bias: usize,
) -> HirNodeId {
    match table {
        Table::Packed { node, geometry } => {
            // The op's wire format: `[cols, rows, bias]`, u32 each. The scheme is not
            // in it — the route serves Q8_0 and nothing else, which the kernel's own
            // block geometry is written for.
            let mut attrs = Vec::with_capacity(12);
            for v in [geometry.cols as u32, geometry.rows as u32, bias as u32] {
                attrs.extend_from_slice(&v.to_le_bytes());
            }
            // The output is the indices' own shape with the table's width appended:
            // one row out per index in.
            let mut dims = ctx.hir().node(indices).shape.dims().to_vec();
            dims.push(Dim::Static(geometry.cols));
            let out = Shape::from_dims(&dims, DType::F32);
            ctx.hir().mir(
                Op::Custom {
                    name: "mahbot.gather_packed".to_string(),
                    num_inputs: 2,
                    attrs,
                },
                vec![*node, indices],
                out,
            )
        }
        Table::Widened(node) => {
            // The bias folds into a constant only when it is not zero: level 0's
            // gather is the common case and pays nothing for it.
            let idx = if bias == 0 {
                indices
            } else {
                let at = constant(ctx, &[1], bias as f32);
                add(ctx, indices, at)
            };
            gather(ctx, *node, idx)
        }
    }
}

/// An elementwise activation the sound stages need beyond the body's set
/// (`ReLU`/`tanh`/`sigmoid`/`sqrt` in the speaker encoder; `Log` in the mel
/// front's log10).
pub fn act(ctx: &mut FlowCtx<'_>, kind: Activation, x: HirNodeId, dims: &[usize]) -> HirNodeId {
    h(ctx).activation(kind, x, Shape::new(dims, DType::F32))
}

/// `max` over `axes`, with the axes kept as singletons (`out` says the shape) —
/// the mel front's clamp threshold is the maximum over the whole utterance, and
/// that is the one reduction `HirMut` only offers as `sum`/`mean`.
pub fn reduce_max(ctx: &mut FlowCtx<'_>, x: HirNodeId, axes: &[usize], out: &[usize]) -> HirNodeId {
    h(ctx).add_node(
        Op::Reduce {
            op: ReduceOp::Max,
            axes: axes.to_vec(),
            keep_dim: true,
        },
        vec![x],
        Shape::new(out, DType::F32),
    )
}

/// Broadcast to a target shape (NumPy rules — the size-1 axes expand).
pub fn expand(ctx: &mut FlowCtx<'_>, x: HirNodeId, target: &[usize]) -> HirNodeId {
    h(ctx).expand_(x, target.iter().map(|d| *d as i64).collect())
}

/// Pad one axis (`Constant(0)` for the causal left context, `Reflect` for the
/// speaker encoder's `same` convolutions — the reference pads reflect).
pub fn pad_axis(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    rank: usize,
    axis: usize,
    before: usize,
    after: usize,
    mode: PadMode,
) -> HirNodeId {
    if before == 0 && after == 0 {
        return x;
    }
    let mut pads = vec![[0usize, 0]; rank];
    pads[axis] = [before, after];
    h(ctx).pad_(x, pads, mode)
}

/// One 2-D slice of a stacked `[k, n, steps]` file tensor, rearranged into the
/// layout `MatMul` wants (`[k, n]` row-major, `n` fastest) — the same move
/// [`Model::linear_f32`](crate::loader::Model::linear_f32) makes for a whole
/// weight, one step at a time (the code predictor's per-step LM heads), through the
/// same blocked transpose so a wide head does not pay a strided store per element.
pub fn linear_slice(values: &[f32], step: usize, k: usize, n: usize) -> Vec<f32> {
    let base = step * k * n;
    crate::loader::transpose(&values[base..base + k * n], n, k)
}

/// A `Param` node for values the stage computed itself, under its own name —
/// **one leaf a name**: a second call under the same name and shape returns the
/// leaf already in the graph, so the one node every reader shares is the one a
/// binding feeds (see `declared_param`).
pub fn synth_param(
    ctx: &mut FlowCtx<'_>,
    name: &str,
    values: Vec<f32>,
    dims: &[usize],
) -> HirNodeId {
    let shape = Shape::new(dims, DType::F32);
    if let Some(id) = declared_param(ctx, name, &shape) {
        return id;
    }
    ctx.synth_param(name, values, shape)
}

/// The `Param` leaf already declared under this name and shape, if any.
///
/// A leaf is bound **by name** and a binding reaches **one** node (the pinned
/// fork's `verify` calls `mahbot_rlx_ir::verify_unique_leaf_names`, so a duplicate is a
/// graph error), so a second node under a name never gets its bytes and reads
/// zeros. The flow keeps one node a name for the weights it loads
/// (`FlowCtx::load_param`), but `synth_param` declares a fresh leaf on every
/// call — and the predictor's steps are unrolled, so the same f32 parameters are
/// asked for once per step and frame. Asking the module for the leaf already
/// under the name is that same rule for the leaves this crate declares. The **last**
/// declaration is the one a binding would win, so that is the one reused; a name
/// that reappears with another shape is left alone — those are genuinely
/// different leaves (the per-frame RoPE tables, the per-step slices, which differ
/// by name already).
fn declared_param(ctx: &mut FlowCtx<'_>, name: &str, shape: &Shape) -> Option<HirNodeId> {
    ctx.hir().nodes().iter().rev().find_map(|n| match &n.op {
        HirOp::Param { name: p } if p == name && &n.shape == shape => Some(n.id),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    /// The fixture file a test writes, removed however the test ends: an assertion that fails
    /// would otherwise leave a checkpoint in the shared temp directory.
    struct Fixture(std::path::PathBuf);

    impl Fixture {
        fn new() -> Self {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            Self(std::env::temp_dir().join(format!(
                "mahbot-step-slice-{}-{nanos}.gguf",
                std::process::id()
            )))
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// The code predictor's stacked head is read one step at a time, and each step's bytes have
    /// to be that step's own: a slice taken from the wrong offset serves another level's
    /// weights with no error anywhere. The fixture is a Q8_0 stack whose every step is a
    /// distinct block pattern, so the expected bytes are the payload the fixture wrote rather
    /// than a figure the product's own output produced — a wrong offset, a slice of the wrong
    /// length, or a read of the neighbouring level all fail here.
    #[test]
    fn a_stacked_tensors_step_is_read_from_its_own_bytes() {
        use crate::loader::Model;
        use mahbot_rlx_flow::WeightSource;

        // The file's order is `[k, n, steps]` with `k` fastest: 64 × 8 elements a step is 16
        // whole Q8_0 blocks, 544 bytes, and three steps are 1,632.
        const K: usize = 64;
        const N: usize = 8;
        const STEPS: usize = 3;
        const NAME: &str = "a.gen.code.head.weight";
        let per_step = mahbot_rlx_gguf::bytes_for_public(mahbot_rlx_gguf::GgmlType::Q8_0, K * N)
            .expect("64×8 elements are whole Q8_0 blocks");
        // A step's bytes: one block per 32 elements, each block a scale of its own and quants
        // that move with the block and the step, so no two steps — and no two blocks — can be
        // confused for one another.
        let step_bytes = |step: usize| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(per_step);
            for block in 0..(K * N / 32) {
                let scale = half::f16::from_f32((step * 100 + block) as f32);
                bytes.extend_from_slice(&scale.to_le_bytes());
                bytes.extend((0..32).map(|i| (step * 32 + block + i) as u8));
            }
            bytes
        };
        let stacked: Vec<u8> = (0..STEPS).flat_map(step_bytes).collect();
        let mut writer = mahbot_rlx_gguf::GgufWriter::new();
        writer.set_arch("clip");
        writer
            .add_tensor_bytes(
                NAME,
                vec![K, N, STEPS],
                mahbot_rlx_gguf::GgmlType::Q8_0,
                stacked,
            )
            .expect("the stack is a valid Q8_0 payload");
        let path = Fixture::new();
        writer
            .write_to_path(&path.0)
            .expect("the fixture is written");
        let model = Arc::new(Model::open(&path.0).expect("the fixture opens"));
        let mut weights = super::LoaderWeights::new(model.clone());

        for step in 0..STEPS {
            let blob = weights
                .take_packed(&format!("{NAME}#{step}"))
                .expect("a step of a packed stack is served")
                .expect("the stack is packed");
            assert_eq!(
                blob.w_q.carried_bytes(),
                Some(step_bytes(step).as_slice()),
                "step {step}'s bytes are its own, out of a stack whose steps all differ"
            );
        }
        // The range read on its own, at the last step's offset: the stack's own last bytes, not a
        // second copy of the first.
        assert_eq!(
            model
                .with_mapped_range(NAME, per_step * (STEPS - 1), per_step, <[u8]>::to_vec)
                .expect("the last step's range is inside the tensor"),
            step_bytes(STEPS - 1),
            "a window of the last step's bytes is that step's bytes"
        );
        // A step past the stack and a range past the tensor are both refusals, not a short
        // slice or another tensor's bytes carried as a weight.
        let error = weights
            .take_packed(&format!("{NAME}#{STEPS}"))
            .expect_err("a step past the stack is refused")
            .to_string();
        assert!(
            error.contains(NAME) && error.contains("past its end"),
            "the refusal names the tensor and the range: {error}"
        );
        assert!(
            model
                .with_mapped_range(NAME, per_step * STEPS, 1, |_| ())
                .is_err(),
            "a range past the tensor is refused"
        );
    }

    /// The scope a compile declares is the model the finished build took its weights from,
    /// and the record is emptied by the compile that reads it: a name a later build did not
    /// note answers nothing rather than an earlier build's model, so a graph is never
    /// attributed to weights, or bound to bytes, it was not built from.
    #[test]
    fn a_build_declares_its_own_model_and_only_once() {
        let one: Arc<str> = Arc::from("/models/one.gguf");
        let two: Arc<str> = Arc::from("/models/two.gguf");
        super::note_origin_label("blk.0.attn_q.weight", &one);
        super::note_origin_label("blk.0.attn_k.weight#3", &one);
        assert_eq!(
            super::scope_of(["blk.0.attn_q.weight", "blk.0.attn_k.weight#3"].into_iter())
                .as_deref(),
            Some("/models/one.gguf"),
            "one model's names, with the `#step` a stacked tensor carries"
        );
        // The scope is one of the two questions a compile asks the record; the other is
        // where each parameter's bytes are, so the record survives the first.
        let origins = super::take_origins();
        assert_eq!(
            origins.get("blk.0.attn_q.weight").map(AsRef::as_ref),
            Some("/models/one.gguf"),
            "the compile still reads the record the scope came from"
        );
        assert_eq!(
            super::scope_of(std::iter::empty()),
            None,
            "the compile emptied the record, so nothing is left to answer with"
        );
        // Two models in one build: nothing is declared, and the compile uploads.
        super::note_origin_label("a", &one);
        super::note_origin_label("b", &two);
        assert_eq!(super::scope_of(["a", "b"].into_iter()), None);
        // A name the build never noted is not answered from what is left.
        super::note_origin_label("a", &one);
        assert_eq!(super::scope_of(["a", "noted-by-nobody"].into_iter()), None);
        super::clear_origins();
        assert!(
            super::take_origins().is_empty(),
            "a compile leaves nothing behind"
        );
    }
}
