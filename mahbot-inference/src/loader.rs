// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Our own GGUF loader — the thing this crate exists for.
//!
//! It loads a body and its `mmproj` under three rules:
//!
//! * **metadata merged with a model config** — the `{arch}.*` keys become a
//!   typed `Config` (layers, width, heads, eps, RoPE, vocabulary, head variant)
//!   and the `clip.*` keys a `ClipConfig` instead of a bag of strings;
//! * **F16 declared F32, widened at the upload** — an F16 tensor is declared F32 on sight,
//!   and the host keeps the file's own width: the build records where the bytes are and the
//!   compile widens them as it writes the device (`crate::host_width`);
//! * **packed weights kept raw** — quantized tensors stay the file's own bytes
//!   and carry their own dequant, so the backend reserves scratch for them.
//!
//! Integrity is the bench's own SHA-256 pins; the loader reads files read-only
//! and checks the GGUF header/offset layout the parser hands it.
//!
//! Nothing here writes to the model files: they are opened read-only and
//! mmapped. The directory they live in is one fixed path per operating system
//! ([`crate::paths`]), not an input.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use mahbot_rlx_gguf::{GgmlType, GgufFile, MetaValue, bytes_for_public};
use mahbot_rlx_ir::quant::QuantScheme;

/// The one directory holding the five model files ([`crate::paths::ROOT`]), or the
/// error naming it. The directory is provisioned by hand; a missing one is an
/// error, never a created directory and never a substitute.
pub fn models_dir() -> Result<PathBuf> {
    crate::paths::require_dir(crate::paths::root(), "model")
}

thread_local! {
    /// The model files opened on this thread since the last [`take_opened`] — plus the ones an
    /// open on another thread read and its caller folded in ([`crate::overlap`]): a measurement
    /// is checked against what a row actually read, not against the whole root. One entry per
    /// file, so a host that never takes it holds five paths rather than one per open.
    static OPENED: std::cell::RefCell<Vec<PathBuf>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The model files opened on this thread since the last call. A caller that establishes a
/// state over the models root before its work uses this afterwards to check exactly the
/// files that work opened.
pub(crate) fn take_opened() -> Vec<PathBuf> {
    OPENED.with(|opened| std::mem::take(&mut *opened.borrow_mut()))
}

/// Record a model file this thread opened. A file opened twice is one entry: the record is
/// what a page-cache reading is taken over, and one reading per file is all it can be.
pub(crate) fn opened(path: &Path) {
    OPENED.with(|opened| {
        let mut opened = opened.borrow_mut();
        if !opened.iter().any(|known| known == path) {
            opened.push(path.to_path_buf());
        }
    });
}

/// What a tensor is, as far as loading rules are concerned.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Class {
    /// 2-D matmul weight: the only class `layout: "bt_nk"` is correct for.
    Linear2D,
    /// Embedding table (`token_embd`) — rows are read by index, or the same
    /// bytes serve as a tied head.
    Embedding,
    /// `position_embd` — a table of positions, not a matmul weight.
    PositionTable,
    /// VQ codebook — decoded by index, not by nearest-neighbour search.
    Codebook,
    /// A per-level stack (`a.gen.code.head.weight` / `…embd.weight`, last axis
    /// 15): one slice per depth level, never a matmul weight as a whole. Each
    /// slice is read on its own — the head as a packed linear, the embedding
    /// table by row.
    Stacked,
    /// 2-D/3-D convolution kernel (`[C_out, C_in, k…]`).
    Conv,
    /// 1-D ConvTranspose kernel (`[C_in, C_out, k]`) — the DAC upsamplers.
    ConvTranspose1D,
    /// 1-D norm weight/bias, biases, Snake `alpha`/`beta`, layer scales.
    Vector,
    /// Anything the rules above do not name.
    Other,
}

/// How a tensor is held before it reaches a graph.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Store {
    /// The file already stores F32: bytes go through as they are.
    F32File,
    /// F16 in the file: declared F32, widened out of the file's own bytes as the compile
    /// writes the device, so no f32 image is made on the host.
    F16Widened,
    /// Quantized, kept as the file's own packed bytes; the graph multiplies
    /// through `Op::DequantMatMul` and the backend reserves scratch for it. A
    /// table read by row rather than multiplied takes [`row_route`] instead,
    /// which decides from the file's type and geometry and not from this tag.
    Packed,
    /// Quantized, unpacked to F32 on the host and multiplied as a plain
    /// `MatMul` — the path the sound stage's non-linear tensors take. A table
    /// read by row is served by [`row_route`] whatever this tag says.
    HostDequant,
    /// F16 in the file, widened to f32, transposed into `MatMul`'s layout and
    /// narrowed back to f16 on the host ([`Model::linear_f16`]), and multiplied
    /// as a plain `MatMul` whose weight is an f16 `Param` — the tagger's route
    /// for its rank-2 F16 matrices. The packed path stays the default and the
    /// fallback.
    F16Linear,
}

/// One tensor, planned.
#[derive(Clone, Debug)]
pub struct Plan {
    pub name: String,
    /// Dimensions as the file gives them (innermost axis first).
    pub ggml_shape: Vec<usize>,
    /// The same tensor in RLX row-major order (innermost axis last).
    pub dims: Vec<usize>,
    pub file: GgmlType,
    pub class: Class,
    pub store: Store,
}

impl Plan {
    /// `(in, out)` of a linear weight — `ne0`, `ne1` of the file.
    pub fn in_out(&self) -> (usize, usize) {
        (self.ggml_shape[0], self.ggml_shape[1])
    }

    /// One tensor planned under [`Model::open`]'s store rule: the file's own
    /// packed bytes for a quantised weight, the host's f32 for the sound file's
    /// non-linear tensors, and no re-quantisation anywhere.
    fn of(name: String, ggml_shape: Vec<usize>, file: GgmlType, sound: bool) -> Result<Plan> {
        let rank = ggml_shape.len();
        let class = classify(&name, rank);
        let dims = ggml_shape.iter().rev().copied().collect();
        let store = match quant_of(file) {
            Some(_) if sound && rank != 2 => Store::HostDequant,
            Some(_) => Store::Packed,
            None => match file {
                GgmlType::F32 => Store::F32File,
                // F16 is never declared as F16: it is declared F32 and widened at the
                // upload. The file's f16 tensors are convolved or multiplied, never read
                // by row, so [`row_route`] does not serve them — their shapes are the
                // reason, not a missing route.
                GgmlType::F16 | GgmlType::BF16 => Store::F16Widened,
                other => bail!("tensor {name} has unhandled type {}", other.name()),
            },
        };
        Ok(Plan {
            name,
            ggml_shape,
            dims,
            file,
            class,
            store,
        })
    }
}

/// A table the graph reads a few rows at a time, and how it is served.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    /// The file's own packed bytes, gathered and dequantised on the device.
    Packed(PackedRows),
    /// The f32 image to widen to, `[rows, cols]`. [`row_route`] widens only at an
    /// arm that states why the packed route cannot serve the table.
    Widened { rows: usize, cols: usize },
}

/// The geometry of a packed table read by row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedRows {
    pub rows: usize,
    pub cols: usize,
    /// The packed length, `rows` whole rows of Q8_0 blocks.
    pub bytes: usize,
}

/// How a table the graph reads by row is served.
///
/// Q8_0 only, because that is the one scheme whose device dequantisation is
/// **exact** — an f16 scale times an i8 fits an f32 significand — so the route
/// leaves the audio unchanged rather than merely close. Every other table is
/// widened to f32 deliberately, for the reason its arm states.
pub fn row_route(plan: &Plan) -> Rows {
    // The widened image is the table's own shape: a rank-1 tensor is one row, and
    // a rank-0 one — which no GGUF carries — a single element.
    let (rows, cols) = match plan.dims.split_last() {
        Some((cols, lead)) => (lead.iter().product(), *cols),
        None => (1, 1),
    };
    if plan.file != GgmlType::Q8_0 {
        // A K-quant's device dequant is not exact, so it would move the audio.
        return Rows::Widened { rows, cols };
    }
    let block = QuantScheme::GgufQ8_0;
    let (block_elems, block_bytes) = (
        block.gguf_block_size() as usize,
        block.gguf_block_bytes() as usize,
    );
    if !cols.is_multiple_of(block_elems) {
        // A row that is not whole blocks has no packed stride of its own.
        return Rows::Widened { rows, cols };
    }
    let bytes = rows * (cols / block_elems * block_bytes);
    Rows::Packed(PackedRows { rows, cols, bytes })
}

/// Quantized types that travel as packed bytes.
pub fn quant_of(dt: GgmlType) -> Option<QuantScheme> {
    Some(match dt {
        GgmlType::Q4K => QuantScheme::GgufQ4K,
        GgmlType::Q5K => QuantScheme::GgufQ5K,
        GgmlType::Q6K => QuantScheme::GgufQ6K,
        GgmlType::Q8_0 => QuantScheme::GgufQ8_0,
        GgmlType::Q4_0 => QuantScheme::GgufQ4_0,
        GgmlType::Q5_0 => QuantScheme::GgufQ5_0,
        GgmlType::Q8K => QuantScheme::GgufQ8K,
        _ => return None,
    })
}

/// Whether the cooperative f16 kernel's tile admits a `[m, k] · [k, n]`
/// multiply, asked of the backend that owns the admission
/// ([`mahbot_rlx_wgpu::coop_f16_f32acc_admits`]) rather than restated here.
///
/// The extents are the graph's `(m, k, n)` while the backend predicate takes
/// `(m, n, k)`; both are named here so a caller cannot forward them in the wrong
/// order.
///
/// The gate is not cosmetic. An f16 weight whose multiply does not admit this
/// tile is not served more slowly by the same kernel — it falls to
/// `matmul_f16_compute`, which is slower than the packed Q8_0 route it would
/// replace. A caller that declares an f16 weight for its multiply therefore asks
/// this first and refuses the graph rather than pricing an f16 residency it
/// cannot use.
#[must_use]
pub fn f16_multiply_admits(m: usize, k: usize, n: usize) -> bool {
    mahbot_rlx_wgpu::coop_f16_f32acc_admits(m as u64, n as u64, k as u64)
}

/// Which head a body file carries.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Head {
    /// Own `output.weight` with its own vocabulary.
    Separate { name: &'static str, vocab: usize },
    /// No head of its own: the `token_embd` table is used again.
    Tied { table: &'static str, vocab: usize },
}

/// Merged model configuration — the `{arch}.*` metadata as typed fields.
#[derive(Clone, Debug)]
pub struct Config {
    pub layers: usize,
    pub d: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub vocab: usize,
    pub head: Head,
}

/// Audio-encoder configuration of an `mmproj` (`clip.audio.*`).
#[derive(Clone, Debug)]
pub struct ClipConfig {
    pub dim: usize,
    pub ffn: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub mel_bins: usize,
    pub eps: f32,
    /// Width the sound stage is projected into (`clip.audio.projection_dim`) —
    /// the body's `d` for recognition.
    pub projection_dim: usize,
    /// TTS also carries the generative part (`clip.gen.audio.*`).
    /// `clip.gen.audio.projection_dim` — the talker's width, which is the body's
    /// `d` for a sound file that belongs to a body (checked in [`Pair::open`]).
    pub gen_projection_dim: Option<usize>,
    pub gen_layers: Option<usize>,
    pub gen_heads: Option<usize>,
    pub gen_kv_heads: Option<usize>,
    pub gen_ffn: Option<usize>,
    pub gen_eps: Option<f32>,
}

/// The CED audio tagger's configuration — the `ced.*` metadata as typed fields.
///
/// It is a type of its own rather than a [`Config`]: the file's own front end (a
/// log-mel whose filterbank and window it carries as tensors, and whose
/// amplitude-to-dB clamp is three numbers) has no field in a body config, and
/// the ViT over its patches has neither a KV-head count nor a vocabulary.
///
/// Every field is read from the file by [`Model::open_ced`], and the arrays are
/// checked against the tensors there: a file whose metadata and tensors
/// disagree is refused by name rather than read as if the metadata were a
/// comment. The front end's two tensors are given out by
/// [`Model::ced_front_end`], not recomputed here — the converter baked them.
#[derive(Clone, Debug)]
pub struct CedConfig {
    pub embed_dim: usize,
    pub depth: usize,
    pub heads: usize,
    pub mlp_ratio: f32,
    pub output_dim: usize,
    pub qkv_bias: bool,
    pub patch_size: usize,
    pub patch_stride: usize,
    /// `ced.target_length` — the mel frames one window holds.
    pub target_length: usize,
    pub pooling: String,
    pub ln_eps_encoder: f32,
    pub ln_eps_head: f32,
    pub bn_eps: f32,
    /// `ced.sample_rate` — the rate the signal must arrive at. Recorded rather
    /// than used: the file's filterbank already fixes the bins.
    pub sample_rate: usize,
    pub n_mels: usize,
    pub n_fft: usize,
    pub win_size: usize,
    pub hop_size: usize,
    pub n_freqs: usize,
    /// `ced.f_min`/`ced.f_max` — the band the file's own filterbank was built
    /// over. Recorded rather than used: the filters arrive as a tensor, so
    /// recomputing them from these two numbers would be a second front end.
    pub f_min: f32,
    pub f_max: f32,
    pub center: bool,
    /// `ced.a2db_multiplier` — 10 for a power spectrogram.
    pub a2db_multiplier: f32,
    pub a2db_amin: f32,
    pub a2db_top_db: f32,
    pub a2db_ref: f32,
    /// The AudioSet ontology, one name per output column.
    pub labels: Vec<String>,
}

/// The token grid the tagger's graph reshapes to, stated once: the shape check
/// against the file's tensors and the graph that computes them read these, so a
/// file the check blesses cannot be one the graph mis-reshapes.
impl CedConfig {
    /// Mel columns one window's patches span.
    pub fn time_tokens(&self) -> usize {
        (self.target_length - self.patch_size) / self.patch_stride + 1
    }

    /// Mel rows one window's patches span — `4` on this file.
    pub fn freq_tokens(&self) -> usize {
        (self.n_mels - self.patch_size) / self.patch_stride + 1
    }

    /// The tokens one window makes — `252` on this file.
    pub fn token_count(&self) -> usize {
        self.time_tokens() * self.freq_tokens()
    }

    /// The columns one token holds: one patch, `patch_size²`.
    pub fn patch_width(&self) -> usize {
        self.patch_size * self.patch_size
    }

    /// The MLP's hidden width, as the file's own ratio computes it.
    pub fn ffn(&self) -> usize {
        (self.embed_dim as f32 * self.mlp_ratio) as usize
    }
}

/// Which of the two roles a file belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    Recognition,
    Synthesis,
}

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Role::Recognition => "recognition",
            Role::Synthesis => "synthesis",
        }
    }
}

/// The three vocabulary arrays a body file carries. Materialised as
/// `MetaValue`s they cost 21 MiB of the process's physical footprint — the column
/// the stand reports — behind one 1.7B body, on every path that opens it: a
/// 32-byte enum per element, in a table rounded up from 151,936 entries to
/// 262,144 slots. Nothing outside a tokenizer reads them — the ear path builds no
/// tokenizer at all, recognition reads only id→text, synthesis only text→id — so
/// the open leaves them in the file and [`crate::tokenizer::Encoder`] /
/// [`crate::tokenizer::Decoder`] read them out of the mapping, which the process
/// is not charged for.
const VOCABULARY: &[&str] = &[
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.token_type",
];

/// A loaded file: mmapped bytes + everything the loader decided about it.
pub struct Model {
    pub path: PathBuf,
    pub file: GgufFile,
    /// The role a pair names this file for — `None` for [`Model::open_ced`]'s
    /// tagger, which no pair holds and which therefore has no role to claim.
    pub role: Option<Role>,
    /// `true` for the `mmproj` (sound) files. What that means for the weights is
    /// the rule below: rank-2 weights keep the file's own quantised bytes, the
    /// non-linear sound tensors go to the host as f32.
    pub sound: bool,
    pub config: Option<Config>,
    pub clip: Option<ClipConfig>,
    /// The audio tagger's own config — set only by [`Model::open_ced`].
    pub ced: Option<CedConfig>,
    pub plans: Vec<Plan>,
    by_name: HashMap<String, usize>,
    /// The read-only descriptor [`Model::with_mapped`]'s per-tensor windows are mapped
    /// from, and the file's length; taken on the first upload.
    source: OnceLock<(File, u64)>,
}

fn meta_u32(file: &GgufFile, key: &str) -> Option<u32> {
    file.metadata.get(key).and_then(MetaValue::as_u32)
}

/// The `MetaValue` variant's name, for a refusal that has to say what a key
/// actually held rather than what it should have held.
fn meta_type(value: &MetaValue) -> &'static str {
    match value {
        MetaValue::U8(_) => "u8",
        MetaValue::I8(_) => "i8",
        MetaValue::U16(_) => "u16",
        MetaValue::I16(_) => "i16",
        MetaValue::U32(_) => "u32",
        MetaValue::I32(_) => "i32",
        MetaValue::U64(_) => "u64",
        MetaValue::I64(_) => "i64",
        MetaValue::F32(_) => "f32",
        MetaValue::F64(_) => "f64",
        MetaValue::Bool(_) => "bool",
        MetaValue::String(_) => "string",
        MetaValue::Array(_) => "array",
    }
}

fn meta_f32(file: &GgufFile, key: &str) -> Option<f32> {
    match file.metadata.get(key) {
        Some(MetaValue::F32(v)) => Some(*v),
        Some(MetaValue::F64(v)) => Some(*v as f32),
        _ => None,
    }
}

fn meta_str<'a>(file: &'a GgufFile, key: &str) -> Option<&'a str> {
    file.metadata.get(key).and_then(MetaValue::as_str)
}

/// Classify a tensor by name and rank — the rule table of this loader.
///
/// The rank decides most of it (only a 2-D tensor can be a matmul weight), and
/// names only separate the cases the format does not: the embedding/position
/// tables, the codebooks, the stacked per-level heads, and the DAC's transposed
/// convolutions (a 1-D ConvTranspose is stored `[C_in, C_out, k]` — the opposite
/// channel order to a plain conv, and it must not be treated as one).
pub fn classify(name: &str, rank: usize) -> Class {
    if name.ends_with(".bias") || name.ends_with(".alpha") || name.ends_with(".beta") {
        return Class::Vector;
    }
    if name.ends_with("token_embd.weight") || name.ends_with("out_embd.weight") {
        return Class::Embedding;
    }
    if name.ends_with("position_embd.weight") {
        return Class::PositionTable;
    }
    if name.contains("codebook") {
        return Class::Codebook;
    }
    if name == "a.gen.code.head.weight" || name == "a.gen.code.embd.weight" {
        return Class::Stacked;
    }
    if rank == 3
        && name.ends_with(".conv.weight")
        && (name.starts_with("a.gen.wav.up.blk") || name.starts_with("a.gen.wav.dac.blk"))
    {
        return Class::ConvTranspose1D;
    }
    match rank {
        2 => Class::Linear2D,
        1 => Class::Vector,
        3 | 4 => Class::Conv,
        _ => Class::Other,
    }
}

/// `src` in `[rows, cols]` order (`cols` fastest) as `[cols, rows]` (`rows`
/// fastest), blocked so a tile's read and write both stay in cache: the naive
/// double loop is one strided store per element, and on the 7.5 M-element
/// `a.conv_out.weight` that store alone was about 40 ms of the build that reads
/// it — the blocked loop's is about 5 ms. Only a build that reads the weight
/// reaches this, and the process keeps the dequantised copy from the weight's second
/// ask on (`emit::worth_keeping`), so a recognition call pays one read.
pub(crate) fn transpose(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0f32; rows * cols];
    const BLOCK: usize = 32;
    for c0 in (0..cols).step_by(BLOCK) {
        let c1 = (c0 + BLOCK).min(cols);
        for r0 in (0..rows).step_by(BLOCK) {
            let r1 = (r0 + BLOCK).min(rows);
            // The destination run is contiguous, so the store vectorises; the
            // source run strides one column and stays inside the same 4 KiB tile.
            for c in c0..c1 {
                let drow = c * rows;
                for r in r0..r1 {
                    dst[drow + r] = src[r * cols + c];
                }
            }
        }
    }
    dst
}

impl Model {
    /// The code predictor's entry: `(talker width, predictor width)`. The 1.7B
    /// sound file carries `a.gen.code.proj_in.weight`, which takes the talker's
    /// row (2048) down into the code block's width (1024); the 0.6B file has no
    /// such weight at all — its talker is already the code block's width — so
    /// both readings fall back on the code block's own width.
    pub fn code_proj_widths(&self) -> Result<(usize, usize)> {
        if let Ok(p) = self.plan("a.gen.code.proj_in.weight") {
            return Ok(p.in_out());
        }
        let d = self.plan("a.gen.code.blk.0.ln1.weight")?.ggml_shape[0];
        Ok((d, d))
    }

    /// `true` when this sound file's talker has to be projected into the code
    /// predictor's width, i.e. when it carries `a.gen.code.proj_in.weight`.
    pub fn has_code_proj_in(&self) -> bool {
        self.plan("a.gen.code.proj_in.weight").is_ok()
    }

    /// Open a file read-only (mmap) and plan every tensor in it.
    ///
    /// The vocabulary tables are left in the mapping rather than parsed into
    /// metadata — no path of this crate materialises one, and the tokenizer
    /// reads them back through [`GgufFile::skipped`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = GgufFile::from_path_mmap_skipping(&path, VOCABULARY)
            .with_context(|| format!("open gguf {}", path.display()))?;
        opened(&path);

        let arch = meta_str(&file, "general.architecture")
            .unwrap_or("")
            .to_string();
        let sound = arch == "clip";
        let role = if sound {
            let generative = meta_u32(&file, "clip.gen.audio.block_count").is_some();
            if generative {
                Role::Synthesis
            } else {
                Role::Recognition
            }
        } else {
            match arch.as_str() {
                "qwen3vl" => Role::Recognition,
                "qwen3tts" => Role::Synthesis,
                other => bail!("unknown architecture `{other}` in {}", path.display()),
            }
        };

        let config = if sound {
            None
        } else {
            Some(merge_config(&file, &arch)?)
        };
        let clip = if sound { Some(merge_clip(&file)) } else { None };

        // ── the inventory: one plan per tensor, rules applied up front ──
        // Rank-2 quantised weights keep the file's own bytes, packed, for every
        // role. The sound file's non-linear tensors go to the host as f32; no
        // file is re-quantised here.
        let mut plans: Vec<Plan> = Vec::with_capacity(file.tensors.len());
        for t in file.tensors.values() {
            plans.push(Plan::of(t.name.clone(), t.shape.clone(), t.dtype, sound)?);
        }
        plans.sort_by(|a, b| a.name.cmp(&b.name));
        let by_name = plans
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name.clone(), i))
            .collect();

        Ok(Self {
            path,
            file,
            role: Some(role),
            sound,
            config,
            clip,
            ced: None,
            plans,
            by_name,
            source: OnceLock::new(),
        })
    }

    /// Open a **CED** audio tagger (a `ced` architecture file) read-only and plan
    /// every tensor in it under this file's own store rule.
    ///
    /// It is a separate constructor rather than a third [`Role`]: a tagger is
    /// not a body and not an `mmproj`, it is never paired with another file, and
    /// the one rule that differs — the store — must not reach the four files
    /// [`Model::open`] serves. Its [`Model::role`] is therefore `None`.
    ///
    /// The store rule here is the tagger's own: a **rank-2 F16** tensor is kept
    /// as f16 (`Store::F16Linear`), everything F32 stays as the file's bytes, and
    /// any other F16 is declared F32 and widened as its bytes go to the device
    /// ([`Store::F16Widened`]). The file's rank-2 matrices are `F16` and its other
    /// tensors are `F32`, which is why the rule exists at all: the f16 tag picks the
    /// f16 multiply kernels, where [`Model::open`]'s rule would declare those matrices
    /// F32 and multiply them as f32 — a kernel choice, not a host-image one, since
    /// neither route keeps an f32 image. The bytes reach the device as they are: the
    /// graphics arena widens them to one f32 lane per element, the processor keeps them
    /// packed and dequantises them on the fly, and which kernel multiplies them is the
    /// backend's per-shape and per-device choice — [`crate::ced`] records the arm this
    /// tagger's geometry lands on.
    pub fn open_ced(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = GgufFile::from_path_mmap_skipping(&path, VOCABULARY)
            .with_context(|| format!("open gguf {}", path.display()))?;
        opened(&path);
        let arch = meta_str(&file, "general.architecture").unwrap_or("");
        if arch != "ced" {
            bail!(
                "{} is not an audio tagger: general.architecture is `{arch}`, not `ced`",
                path.display()
            );
        }
        let ced = merge_ced(&file, arch)?;
        let mut plans: Vec<Plan> = Vec::with_capacity(file.tensors.len());
        for t in file.tensors.values() {
            let rank = t.shape.len();
            let class = classify(&t.name, rank);
            let dims: Vec<usize> = t.shape.iter().rev().copied().collect();
            let store = match quant_of(t.dtype) {
                Some(_) => Store::Packed,
                None => match t.dtype {
                    GgmlType::F16 if class == Class::Linear2D => Store::F16Linear,
                    GgmlType::F32 => Store::F32File,
                    GgmlType::F16 | GgmlType::BF16 => Store::F16Widened,
                    other => bail!("tensor {} has unhandled type {}", t.name, other.name()),
                },
            };
            plans.push(Plan {
                name: t.name.clone(),
                ggml_shape: t.shape.clone(),
                dims,
                file: t.dtype,
                class,
                store,
            });
        }
        plans.sort_by(|a, b| a.name.cmp(&b.name));
        check_ced_tensors(&file, &ced)?;
        let by_name = plans
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name.clone(), i))
            .collect();
        Ok(Self {
            path,
            file,
            role: None,
            sound: false,
            config: None,
            clip: None,
            ced: Some(ced),
            plans,
            by_name,
            source: OnceLock::new(),
        })
    }

    /// The tagger's front end as the file bakes it: `(filterbank, window)`.
    ///
    /// The filterbank is mel-major — `n_mels` rows of `n_freqs` — and the window
    /// is the periodic Hann of `win_size` points. Neither is computed here: a
    /// front end that recomputed them would be a second definition of the
    /// model's own, free to drift from the one the weights were trained against.
    pub fn ced_front_end(&self) -> Result<(Vec<f32>, Vec<f32>)> {
        let filterbank = self.f32_file_order("ced.mel_filterbank")?.0;
        let window = self.f32_file_order("ced.mel_window")?.0;
        Ok((filterbank, window))
    }

    pub fn plan(&self, name: &str) -> Result<&Plan> {
        self.by_name
            .get(name)
            .map(|&i| &self.plans[i])
            .ok_or_else(|| {
                anyhow!(
                    "tensor `{name}` is not planned (not in {})",
                    self.path.display()
                )
            })
    }

    pub fn has(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    /// The file's sampler, as the file states it: `(top_k, top_p, temperature)`.
    pub fn sampling(&self) -> (usize, f32, f32) {
        let top_k = meta_u32(&self.file, "general.sampling.top_k").unwrap_or(50) as usize;
        let top_p = meta_f32(&self.file, "general.sampling.top_p").unwrap_or(1.0);
        let temp = meta_f32(&self.file, "general.sampling.temp").unwrap_or(0.9);
        (top_k, top_p, temp)
    }

    pub fn config(&self) -> &Config {
        self.config.as_ref().expect("body file has a config")
    }

    /// The rows the file's own context holds (`{arch}.context_length`) — the one bound a
    /// render cannot outrun. Read here on demand, not at load: synthesis is its only
    /// reader, so the listening path never depends on a value it does not use.
    pub fn context_length(&self) -> Result<usize> {
        let arch = meta_str(&self.file, "general.architecture").unwrap_or_default();
        let key = format!("{arch}.context_length");
        let value = self.file.metadata.get(&key).ok_or_else(|| {
            anyhow!("metadata key `{key}` is missing, so a render has no bound to run to")
        })?;
        value
            .as_u32()
            .map(|v| v as usize)
            .ok_or_else(|| anyhow!("metadata key `{key}` is {}, not a u32", meta_type(value)))
    }

    pub fn clip(&self) -> &ClipConfig {
        self.clip.as_ref().expect("mmproj file has a clip config")
    }

    // ── bytes ───────────────────────────────────────────────────────

    /// The tensor's size in bytes, without reading it.
    pub fn raw_len(&self, name: &str) -> Result<usize> {
        let t = self.tensor(name)?;
        self.tensor_bytes_of(name, t)
    }

    /// The tensor's own bytes with `pread`, so the checkpoint's pages never enter the
    /// process's resident set behind the copy the device holds
    /// ([`GgufFile::read_tensor_bytes_into`]); a file with an owned backing — no source
    /// path to read from — hands its bytes over directly.
    ///
    /// For the bytes a packed upload feeds to the device, `Model::with_mapped_ready` is the
    /// route — its request issued once per group of windows, [`crate::readahead::read_extents`]
    /// — and this one pays a copy into a fresh buffer first.
    ///
    /// A tensor at or above `PARALLEL_READ_MIN` is split across several readers instead, where
    /// the platform has a second `pread` and the machine a second core to give it
    /// (`read_parallel`).
    pub fn raw(&self, name: &str) -> Result<Vec<u8>> {
        let t = self.tensor(name)?;
        let (start, n) = self.extent_of(name, t)?;
        if n >= PARALLEL_READ_MIN
            && let Some(bytes) = self.raw_parallel(name, start, n)?
        {
            return Ok(bytes);
        }
        let mut bytes = Vec::new();
        if !self.file.read_tensor_bytes_into(t, &mut bytes)? {
            bytes = self.file.tensor_bytes(t)?.to_vec();
        }
        Ok(bytes)
    }

    /// [`Self::raw`]'s multi-reader route for a tensor big enough to pay for it: `None` for an
    /// owned backing, which holds its bytes already.
    #[cfg(unix)]
    fn raw_parallel(&self, name: &str, start: u64, len: usize) -> Result<Option<Vec<u8>>> {
        // The reader's own handle — the one the single-`pread` route reads through — so a
        // checkpoint removed or replaced under a loaded model behaves the same above and below
        // the threshold: a cached descriptor keeps reading the inode it opened.
        let Some(file) = self.file.src_handle()? else {
            return Ok(None);
        };
        // A live `fstat`, not `window_source`'s cached length: the cached one is the file as it
        // was at the first upload, and this check is what names a checkpoint that shrank
        // underneath a loaded model instead of letting a reader fail on a short read. One
        // `fstat` per tensor of 8 MiB and up — eight of them in a synthesis call, ~12 µs
        // against the 41 ms build.
        let file_len = file
            .metadata()
            .with_context(|| format!("sizing {}", self.path.display()))?
            .len();
        let stop = start
            .checked_add(len as u64)
            .ok_or_else(|| anyhow!("`{name}`: file offset overflow"))?;
        if stop > file_len {
            return Err(truncated(name, start, stop, file_len));
        }
        read_parallel(file, name, start, len).map(Some)
    }

    /// `None` on a platform with no second `pread` to give it.
    #[cfg(not(unix))]
    fn raw_parallel(&self, _name: &str, _start: u64, _len: usize) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }

    /// One tensor's bytes, handed to `write` from a window of the file mapped for the length of
    /// that write, with the kernel asked for this window on its way in — the route a caller
    /// reading one tensor at a time takes. The whole tensor: [`Self::with_mapped_range`] is the
    /// same window over a sub-range of it.
    ///
    /// The window is released when `write` returns, so the resident cost is the tensor being
    /// written rather than the checkpoint behind the copy the device takes. Borrowing the
    /// reader's own whole-file mapping instead would keep the whole checkpoint resident
    /// ([`GgufFile::release_mapped_pages`]); the window's own price, 198 map/release pairs
    /// over a body, is inside the row's noise.
    ///
    /// It replaces a `pread` into a scratch the size of the largest tensor (243.4 MiB on the
    /// ASR body, 170.3 on the TTS one), so the write reads the page cache in place instead of a
    /// second copy of it and no host copy of a checkpoint is ever held. Measured here against
    /// this commit without the route — one discarded warm-up round per binary, then 15
    /// alternating paired takes: the body's 1050 MiB decode upload falls from **208.6 ms to
    /// 175.4 ms** (5.28 → 6.28 GB/s) and the recognition cold row by **42.9 ms** (1527.9 →
    /// 1484.9), every round negative against a 36.2 ms round spread; the 353 MiB encoder
    /// upload is unchanged (55.7 → 56.5 ms), the warm rows are unchanged (1068.8 → 1068.4 ms)
    /// and the row's total peak footprint falls by 252.5 MiB (2755.4 → 2502.9). The TTS
    /// prefill — the other removed scratch's graph — is these windows beside 0.47 MiB of f32
    /// parameters, and before `request_readahead` below those windows were faulted one page at a
    /// time: its doc carries what that cost and what the request takes it to.
    pub fn with_mapped<R>(&self, name: &str, write: impl FnOnce(&[u8]) -> R) -> Result<R> {
        self.window(name, 0, None, true, write)
    }

    /// The bytes `[at, at + len)` of one tensor, handed to `write` from a window of the file
    /// mapped for the length of that write — the source a stacked tensor's step slice is read
    /// from.
    ///
    /// The window covers the range and nothing else. One over the whole tensor would fault every
    /// page of it to copy a slice out, and borrowing the reader's own whole-file mapping instead
    /// would keep those pages in this process for the rest of its life
    /// ([`GgufFile::release_mapped_pages`]); this one leaves nothing behind but clean file-backed
    /// pages the footprint does not count. What the narrow window is worth is measured where the
    /// range is chosen (`emit::take_step_packed`, whose doc carries the figures).
    ///
    /// The range is checked against the tensor's own declared length and the file's, because a
    /// range past either would be served zeros or another tensor's bytes and neither is a
    /// weight: a read that cannot deliver the length asked for is a refusal, not a short slice.
    pub fn with_mapped_range<R>(
        &self,
        name: &str,
        at: usize,
        len: usize,
        write: impl FnOnce(&[u8]) -> R,
    ) -> Result<R> {
        self.window(name, at, Some(len), true, write)
    }

    /// [`Self::with_mapped`]'s copy without the window's own request: the route a caller that
    /// has already asked the kernel for a covering span takes ([`Self::prefetch`], and
    /// [`crate::readahead::read_extents`], which issues one group of them ahead of the copies).
    /// A caller that has asked for nothing gets the page-fault path, which is why this is not
    /// public.
    pub(crate) fn with_mapped_ready<R>(
        &self,
        name: &str,
        write: impl FnOnce(&[u8]) -> R,
    ) -> Result<R> {
        self.window(name, 0, None, false, write)
    }

    /// The tensor `name` names in this model's file — the one lookup every length and offset
    /// below is derived from.
    fn tensor(&self, name: &str) -> Result<&mahbot_rlx_gguf::GgufTensor> {
        self.file
            .get(name)
            .ok_or_else(|| anyhow!("tensor `{name}` is not in {}", self.path.display()))
    }

    /// The bytes `t` occupies, or the refusal a count that is not whole blocks answers.
    fn tensor_bytes_of(&self, name: &str, t: &mahbot_rlx_gguf::GgufTensor) -> Result<usize> {
        let n = t.n_elements();
        bytes_for_public(t.dtype, n)
            .ok_or_else(|| anyhow!("`{name}`: {n} elements are not whole blocks"))
    }

    /// Where `t`'s bytes start in the file and how many there are.
    fn extent_of(&self, name: &str, t: &mahbot_rlx_gguf::GgufTensor) -> Result<(u64, usize)> {
        let start = self
            .file
            .data_offset()
            .checked_add(t.offset)
            .ok_or_else(|| anyhow!("`{name}`: file offset overflow"))?;
        Ok((start, self.tensor_bytes_of(name, t)?))
    }

    /// Where a tensor's bytes start in the file and how many there are: what a caller that
    /// orders several reads by position needs before it maps any of them. The offset is the
    /// file's own, the one [`Self::with_mapped_range`] maps a window at.
    pub fn file_extent(&self, name: &str) -> Result<(u64, u64)> {
        let t = self.tensor(name)?;
        let (start, n) = self.extent_of(name, t)?;
        Ok((start, n as u64))
    }

    /// Ask the kernel to start filling the page cache for `[start, start + len)` of this
    /// model's file, asynchronously and without copying anything into this process — the
    /// request `request_readahead` makes, for a caller that groups several windows under one
    /// span.
    ///
    /// A model with an owned backing (no source path) has no file to ask and holds its bytes
    /// already, so that is a no-op: there is nothing to fault and nothing to read ahead of.
    /// Only a platform whose advice covers a group reaches this at all
    /// ([`crate::readahead::read_extents`] is the caller, and it asks per window elsewhere).
    pub(crate) fn prefetch(&self, start: u64, len: u64) -> Result<()> {
        if self.file.src_path().is_none() {
            return Ok(());
        }
        let (file, _) = self.window_source()?;
        request_readahead(file, start, len);
        Ok(())
    }

    /// One tensor's `[at, at + len)` handed to `write` from a window of the file mapped for
    /// the length of that write — [`Self::with_mapped_range`]'s body, with `request` deciding
    /// whether this window asks the kernel for itself or a caller has already asked for a span
    /// that covers it. A `len` of `None` is the whole tensor.
    fn window<R>(
        &self,
        name: &str,
        at: usize,
        len: Option<usize>,
        request: bool,
        write: impl FnOnce(&[u8]) -> R,
    ) -> Result<R> {
        let t = self.tensor(name)?;
        let (tensor_start, nbytes) = self.extent_of(name, t)?;
        let len = len.unwrap_or(nbytes);
        let end = at
            .checked_add(len)
            .filter(|end| *end <= nbytes)
            .ok_or_else(|| {
                anyhow!(
                    "`{name}` is {nbytes} bytes, so the range [{at}, {}) is past its end",
                    at.saturating_add(len)
                )
            })?;
        // An owned backing ([`GgufFile::from_bytes`]) already holds the bytes in the
        // process; only the mmap path has pages to keep out of it.
        if len == 0 || self.file.src_path().is_none() {
            // `tensor_bytes` checks the tensor's own range against the data segment and the
            // range above lies inside it, so this slice is always whole.
            let bytes = self.file.tensor_bytes(t)?;
            return Ok(write(&bytes[at..end]));
        }
        let (file, file_len) = self.window_source()?;
        let start = tensor_start
            .checked_add(at as u64)
            .ok_or_else(|| anyhow!("`{name}`: file offset overflow"))?;
        let stop = start
            .checked_add(len as u64)
            .ok_or_else(|| anyhow!("`{name}`: file offset overflow"))?;
        // A window past the end of the file would map zero-filled pages instead of the
        // tensor, which the reader refuses for the same reason: the graph is not run on zeros.
        if stop > file_len {
            return Err(truncated(name, start, stop, file_len));
        }
        // SAFETY: a read-only window of a file opened read-only and never written; the
        // tensor's bytes lie inside it and the map is dropped before this returns. Another
        // process truncating the file is UB — the caveat the reader's whole-file mapping
        // carries too.
        let window = unsafe { memmap2::MmapOptions::new().offset(start).len(len).map(file) }
            .with_context(|| format!("mapping `{name}` out of {}", self.path.display()))?;
        if request {
            request_readahead(file, start, len as u64);
        }
        Ok(write(&window[..]))
    }

    /// The descriptor the per-tensor windows are mapped from and the file's length, taken
    /// on the first upload: one read-only handle serves every tensor, as the reader's own
    /// `pread` handle does.
    fn window_source(&self) -> Result<(&File, u64)> {
        if let Some((file, len)) = self.source.get() {
            return Ok((file, *len));
        }
        let file =
            File::open(&self.path).with_context(|| format!("opening {}", self.path.display()))?;
        let len = file
            .metadata()
            .with_context(|| format!("sizing {}", self.path.display()))?
            .len();
        let (file, len) = self.source.get_or_init(|| (file, len));
        Ok((file, *len))
    }

    /// The tensor as F32 values in the file's own flat order (which is also the
    /// RLX row-major order of `plan.dims` — GGUF stores the innermost axis
    /// first, so reversing the dims keeps the element order).
    pub fn f32_file_order(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let p = self.plan(name)?;
        let bytes = self.raw(name)?;
        let vals =
            mahbot_rlx_gguf::dequant_typed(p.file, &bytes, p.ggml_shape.iter().product(), name)?;
        if vals.len() != p.dims.iter().product::<usize>() {
            bail!(
                "`{name}`: dequantized {} values, plan expects {}",
                vals.len(),
                p.dims.iter().product::<usize>()
            );
        }
        Ok((vals, p.dims.clone()))
    }

    /// Selected rows of a stacked table, dequantised a row at a time: `picks`
    /// are `(level, row)` pairs, `width` is the row's element count. The file's
    /// bytes are read once and only the picked rows leave it — a caller that
    /// needs one row of each level does not pay for the whole f32 table.
    pub fn table_rows_f32(
        &self,
        name: &str,
        picks: &[(usize, usize)],
        width: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let p = self.plan(name)?;
        // Borrow the tensor's slice of the mapping and touch only the rows asked
        // for. `raw` copies the whole tensor with `pread` on every call, which for
        // `token_embd` is hundreds of megabytes per lookup.
        let t = self
            .file
            .get(name)
            .ok_or_else(|| anyhow!("tensor `{name}` is not in {}", self.path.display()))?;
        let bytes = self.file.tensor_bytes(t)?;
        let row_bytes = bytes_for_public(p.file, width)
            .ok_or_else(|| anyhow!("`{name}`: no byte size for {width} elements"))?;
        let stride = p.ggml_shape[1];
        picks
            .iter()
            .map(|&(level, row)| {
                if row >= stride {
                    bail!("`{name}`: row {row} past the level's {stride} rows");
                }
                let start = (level * stride + row) * row_bytes;
                let end = start + row_bytes;
                if end > bytes.len() {
                    bail!("`{name}`: row {level}/{row} past {} bytes", bytes.len());
                }
                mahbot_rlx_gguf::dequant_typed(p.file, &bytes[start..end], width, name)
            })
            .collect()
    }

    /// A 2-D linear weight in the layout `Op::MatMul` wants: `[k, n]` row-major
    /// with `n` fastest. The file holds it as `[k, n]` with `k` fastest, so this
    /// is the one place a materialized weight is transposed.
    pub fn linear_f32(&self, name: &str) -> Result<(Vec<f32>, usize, usize)> {
        let p = self.plan(name)?;
        if p.ggml_shape.len() != 2 {
            bail!("`{name}` is not 2-D (rank {})", p.ggml_shape.len());
        }
        let (k, n) = p.in_out();
        let (vals, _) = self.f32_file_order(name)?;
        Ok((transpose(&vals, n, k), k, n))
    }

    /// The same weight as **f16** bytes, in the same layout — what
    /// [`Store::F16Linear`] hands the session through
    /// `set_param_typed(name, bytes, DType::F16)`.
    ///
    /// The widening is [`linear_f32`](Self::linear_f32)'s, the one the loaders
    /// already share (`mahbot_rlx_gguf`'s per-scheme decode), so each matrix is widened to
    /// f32, transposed and narrowed back — and that round is exact, every value it
    /// narrows having come out of an f16 to begin with. What the route changes is
    /// the size of the image the build carries: the tagger's 49 matrices are
    /// 40.9 MiB as f16 against 81.8 MiB as f32. That is an image size, not a process
    /// peak — the f32 images are made one matrix at a time and dropped, while the f16
    /// images accumulate until the session has bound them, and they are released then.
    pub fn linear_f16(&self, name: &str) -> Result<(Vec<u8>, usize, usize)> {
        let (vals, k, n) = self.linear_f32(name)?;
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for v in &vals {
            bytes.extend_from_slice(&half::f16::from_f32(*v).to_bits().to_le_bytes());
        }
        Ok((bytes, k, n))
    }
}

/// The refusal a tensor read that runs past the end of its file gets: mapping or reading it
/// would hand the graph zeros, and the graph is not run on zeros. Both callers pass the file
/// range they were about to read — the whole tensor, or a window's sub-range of it — so the
/// message names the range it is actually reporting.
fn truncated(name: &str, start: u64, stop: u64, file_len: u64) -> anyhow::Error {
    anyhow!(
        "`{name}`: the read of [{start}, {stop}) runs past the end of a {file_len}-byte file \
         — the checkpoint is truncated"
    )
}

/// Whether one request covers a group of windows on this platform: `F_RDADVISE` reads the whole
/// span asked for, while the Linux arm is clamped by the kernel to its own readahead window
/// (~1.2 MiB) and Windows has no call at all — so those two ask per window, exactly as they did
/// before grouping existed, and [`crate::readahead::read_extents`] keeps the walk they had.
pub(crate) fn covers_a_group() -> bool {
    cfg!(target_os = "macos")
}

/// The smallest tensor [`Model::raw`] hands to `read_parallel`, where the platform has more
/// than one `pread` to give it.
///
/// `READ_CHUNK_MIN` already keeps a small tensor on one reader, so this is not about a
/// thread start: it keeps the many small tensors — read in well under a millisecond each —
/// off the second route entirely, saving its `fstat` and its length check. The sound half's
/// decoder weights are 8–72 MiB, so the threshold sits below every one of them.
///
/// Deliberately not gated to unix, unlike the two below: `raw` reads it on every platform, and
/// gating it is exactly what broke the non-unix test build once.
const PARALLEL_READ_MIN: usize = 8 << 20;

/// The bytes one reader takes. A chunk smaller than this pays more for its thread than the
/// split saves, so the reader count is `len / READ_CHUNK_MIN` clamped to the machine's cores
/// and to [`READERS_MAX`].
#[cfg(unix)]
const READ_CHUNK_MIN: usize = 4 << 20;

/// The most readers one tensor takes, however many cores the machine has. Eight is the
/// largest count measured: the 72 MiB decoder weight reads in 10.1 ms on one `pread` and in
/// 5.9 / 3.8 / 3.2 ms over 2 / 4 / 8 readers (best of 5, on a host at one-minute load
/// 3.6–4.8), and the pair a front graph reads over 11 was no faster than over 8 (5.2 against
/// 4.9 ms, median of 5) — so a machine with more cores gains nothing by spending them here,
/// and the threads are left to the build.
#[cfg(unix)]
const READERS_MAX: usize = 8;

/// The bytes of `[start, start + len)` of `name` read by several `pread`s at once. The caller
/// has already checked that span against the file's length ([`Model::raw_parallel`]).
///
/// One `pread` copies at a single core's rate; [`READERS_MAX`] carries the reader-count curve.
/// What the split is worth is the sound half's build, which is mostly the front group's large
/// decoder weights read twice in a synthesis call (once per front graph, through
/// [`Model::f32_file_order`]): the four sound graphs' builds fall from 61.4 ms to 41.2 on the
/// warm `synthesis.typical` row, five paired takes out of five. Recognition holds almost
/// nothing this big — the tagger's largest tensor is 1.1 MiB, and the ASR projector file holds
/// one at 15 MiB — and ten paired takes put `recognition.short` at −1.5 ms cold and +1.1 ms
/// warm: near neutral, and reported as such. What the build saving is worth end to end is
/// small: the same row shortens by at most about 15 ms, inside its own take-to-take spread.
///
/// **Load and a cold cache.** The split is right for a warm read of a resident file and wrong
/// either side of it. On a cold page cache the front graph's build reads 61.6–62.3 ms against
/// 52.8–56.9 ms single-reader (5/5 paired): the read is bounded by the disk, not the copy, and
/// the readers only add contention. On a loaded host the warm build moves to 45–65 ms and the
/// paired delta stops reproducing: paired takes taken while a build of this workspace ran on
/// the same host put the after arm 43.9 ms worse on the row, with two takes ended by the guard
/// (`EXIT_STOPPED`). The stand runs alone by design and records its load average with every
/// take, so both are written costs of the idle-warm condition the row prices, not inversions
/// of it.
///
/// The destination is one buffer either way. Each reader fills its own disjoint slice, so
/// the bytes and their order are the single-`pread` ones and the reader's peak is unchanged
/// — this buys time with threads, not with memory.
#[cfg(unix)]
fn read_parallel(file: &File, name: &str, start: u64, len: usize) -> Result<Vec<u8>> {
    use std::os::unix::fs::FileExt;
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let count = readers_for(len, cores);
    let mut bytes = vec![0u8; len];
    // One chunk is one `pread`: the pool and the scope below would only add their setup.
    if count == 1 {
        file.read_exact_at(&mut bytes[..], start)
            .with_context(|| format!("pread tensor {name} at {start}"))?;
        return Ok(bytes);
    }
    let chunk = len.div_ceil(count);
    let pieces = len.div_ceil(chunk);
    let drain = |work: &std::sync::Mutex<Vec<(u64, &mut [u8])>>| -> Result<()> {
        while let Some((at, head)) = next_piece(work) {
            file.read_exact_at(head, at)
                .with_context(|| format!("pread tensor {name} at {at}"))?;
        }
        Ok(())
    };
    {
        // Each reader takes one chunk off this pool and the calling thread drains what is
        // left, so a host that refuses a thread loses the parallelism rather than the read
        // (`ced`'s mel workers drain on the caller for the same reason).
        let work = std::sync::Mutex::new(
            bytes
                .chunks_mut(chunk)
                .enumerate()
                .map(|(i, head)| (start + (i * chunk) as u64, head))
                .collect::<Vec<_>>(),
        );
        std::thread::scope(|scope| -> Result<()> {
            let mut readers = Vec::with_capacity(pieces);
            while readers.len() + 1 < pieces {
                match std::thread::Builder::new()
                    .name("weight-read".to_string())
                    .spawn_scoped(scope, || drain(&work))
                {
                    Ok(reader) => readers.push(reader),
                    Err(_) => break,
                }
            }
            let own = drain(&work);
            for reader in readers {
                reader
                    .join()
                    .map_err(|_| anyhow!("a reader of `{name}` panicked"))??;
            }
            own
        })?;
    }
    Ok(bytes)
}

/// How many readers `len` bytes take: one per [`READ_CHUNK_MIN`], clamped to `cores` and to
/// [`READERS_MAX`], and never fewer than one — a tensor below `READ_CHUNK_MIN` is one `pread`,
/// whatever the machine has. `cores` is the machine's own at the call site; it is a parameter
/// so the arithmetic can be held to a given host from a test.
#[cfg(unix)]
fn readers_for(len: usize, cores: usize) -> usize {
    (len / READ_CHUNK_MIN).clamp(1, cores.clamp(1, READERS_MAX))
}

/// The next chunk to read, taken off the pool of chunks still unread.
///
/// The pool's guard cannot escape here: the piece comes back on its own, so the caller's
/// `pread` runs with the lock released. A guard held across the read serialises every reader
/// behind the first, which is the whole thing the split exists to avoid — and it looks like
/// working code, so the shape of this function is what keeps it out.
#[cfg(unix)]
fn next_piece<'a>(
    work: &std::sync::Mutex<Vec<(u64, &'a mut [u8])>>,
) -> Option<(u64, &'a mut [u8])> {
    work.lock().unwrap_or_else(|e| e.into_inner()).pop()
}

/// Ask the kernel to start filling the page cache for `[start, start + len)` of `file`,
/// asynchronously and without copying anything into this process.
///
/// A window of a cold file is faulted one 16 KiB page at a time with no readahead, so the
/// upload's TTS prefill windows — the 197 packed tensors the graph binds, 811.5 MiB — read in
/// 952–1,002 ms cold (0.85–0.89 GB/s) and in 224–232 ms with the request issued before each one
/// (3.66–3.78 GB/s). The same tensors' upload through `graphs::Compiled` falls from 1,048 ms
/// with the request taken out (0.81 GB/s) to 242–267 ms, and to 139–156 ms once the file is
/// resident; the upload now makes that request once per group of extents instead
/// ([`crate::readahead`], whose doc owns the grouped figures), so the per-window figures above
/// are what the grouping is measured against. It adds no resident memory: the pages it asks for
/// are clean file-backed pages, which the footprint accounting excludes, and no byte of them
/// enters this process through it.
///
/// The figures are this platform's, taken on an M3 Pro at one-minute load 2.2–8 with residency
/// asserted at zero over the exact extents immediately before each arm — the request is worth
/// nothing on a resident file, and the arms mean nothing without the invalidation
/// (`tests/cold_read.rs` carries the method). Every one of them moves with the load, which the
/// harness prints beside each take. A warm compile asks for nothing at all — a parameter the
/// device already holds never becomes a read, because the plan phase asks `param_resident`
/// before it builds the list — so the request's cost is the cold read's alone.
///
/// Best-effort by construction: a refusal, an interrupted call or an extent the request
/// cannot express leaves the read exactly as it was.
#[cfg(target_os = "macos")]
fn request_readahead(file: &File, start: u64, len: u64) {
    use std::os::fd::AsRawFd;

    // `ra_offset` is an `off_t` and `ra_count` an `int`, so an extent the request cannot
    // express is not requested at all (the largest tensor in this tree is 243.4 MiB).
    let (Ok(ra_offset), Ok(ra_count)) = (libc::off_t::try_from(start), libc::c_int::try_from(len))
    else {
        return;
    };
    let advice = libc::radvisory {
        ra_offset,
        ra_count,
    };
    // SAFETY: an advisory request against a live descriptor this model opened read-only; the
    // kernel reads the struct and touches nothing of this process's memory.
    unsafe {
        libc::fcntl(
            file.as_raw_fd(),
            libc::F_RDADVISE,
            &advice as *const libc::radvisory,
        )
    };
}

/// The Linux arm: `POSIX_FADV_WILLNEED` is the same kind of request — a read into the page
/// cache, started before the pages are asked for and never copied to user space — though the
/// kernel reads only as much of it as its own readahead window allows.
#[cfg(target_os = "linux")]
fn request_readahead(file: &File, start: u64, len: u64) {
    use std::os::fd::AsRawFd;

    let (Ok(offset), Ok(len)) = (libc::off_t::try_from(start), libc::off_t::try_from(len)) else {
        return;
    };
    // SAFETY: an advisory request against a live read-only descriptor; it answers its own
    // error rather than failing the read.
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), offset, len, libc::POSIX_FADV_WILLNEED);
    }
}

/// No request on the remaining platforms: Windows' `PrefetchVirtualMemory` takes mapped
/// addresses and would fault the pages into this process's own resident set, which is the one
/// thing this request must not do.
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn request_readahead(_file: &File, _start: u64, _len: u64) {}

/// Merge the `{arch}.*` metadata into a typed config.
fn merge_config(file: &GgufFile, arch: &str) -> Result<Config> {
    let need = |suffix: &str| -> Result<String> {
        let key = format!("{arch}.{suffix}");
        if !file.metadata.contains_key(&key) {
            bail!("metadata key `{key}` is missing");
        }
        Ok(key)
    };
    let layers = meta_u32(file, &need("block_count")?).unwrap_or(0) as usize;
    let d = meta_u32(file, &need("embedding_length")?).unwrap_or(0) as usize;
    let ffn = meta_u32(file, &need("feed_forward_length")?).unwrap_or(0) as usize;
    let heads = meta_u32(file, &need("attention.head_count")?).unwrap_or(0) as usize;
    let kv_heads = meta_u32(file, &need("attention.head_count_kv")?).unwrap_or(0) as usize;
    let eps = meta_f32(file, &need("attention.layer_norm_rms_epsilon")?).unwrap_or(1e-6);
    let rope_base = meta_f32(file, &need("rope.freq_base")?).unwrap_or(10_000.0);
    // Head dimension: the explicit key when present, else derived from heads.
    let head_dim = meta_u32(file, &format!("{arch}.attention.key_length"))
        .map(|v| v as usize)
        .unwrap_or_else(|| d / heads.max(1));
    file.metadata
        .contains_key(&format!("{arch}.attention.key_length"));

    // ── the head: three configurations, decided by what the file carries ──
    let head = if file.get("output.weight").is_some() {
        // The head is stored like every other linear: `ne0` is the input width
        // (the model's `d`), `ne1` the vocabulary.
        let vocab = file
            .get("output.weight")
            .map(|t| t.shape[1])
            .ok_or_else(|| anyhow!("output.weight without a shape"))?;
        Head::Separate {
            name: "output.weight",
            vocab,
        }
    } else {
        let table = file
            .get("token_embd.weight")
            .ok_or_else(|| anyhow!("no output.weight and no token_embd.weight — no head at all"))?;
        // The table is `[d, vocab]` in the file; the vocabulary is its last axis.
        Head::Tied {
            table: "token_embd.weight",
            vocab: table.shape[1],
        }
    };
    let vocab = match head {
        Head::Separate { vocab, .. } | Head::Tied { vocab, .. } => vocab,
    };

    // Vocabulary cross-check: the file must also say so, when it says anything.
    let vocab_key = format!("{arch}.vocab_size");
    if let Some(v) = meta_u32(file, &vocab_key) {
        if v as usize != vocab {
            bail!("`{arch}.vocab_size` = {v} but the head has {vocab} rows");
        }
    }

    Ok(Config {
        layers,
        d,
        ffn,
        heads,
        kv_heads,
        head_dim,
        eps,
        rope_base,
        vocab,
        head,
    })
}

/// Merge the `ced.*` metadata of an audio tagger into a [`CedConfig`].
///
/// Every key is compulsory: the front end's arithmetic is the file's own — its
/// clamp, its window, its `amin` — so a default here would be a second, silently
/// different front end. Each refusal names the key it read.
fn merge_ced(file: &GgufFile, arch: &str) -> Result<CedConfig> {
    let u = |suffix: &str| -> Result<usize> {
        let key = format!("{arch}.{suffix}");
        match file.metadata.get(&key) {
            Some(v) => v
                .as_u32()
                .map(|x| x as usize)
                .ok_or_else(|| anyhow!("metadata key `{key}` is {}, not a u32", meta_type(v))),
            None => Err(anyhow!("metadata key `{key}` is missing")),
        }
    };
    let f = |suffix: &str| -> Result<f32> {
        let key = format!("{arch}.{suffix}");
        match file.metadata.get(&key) {
            Some(MetaValue::F32(v)) => Ok(*v),
            Some(MetaValue::F64(v)) => Ok(*v as f32),
            Some(v) => Err(anyhow!(
                "metadata key `{key}` is {}, not a float",
                meta_type(v)
            )),
            None => Err(anyhow!("metadata key `{key}` is missing")),
        }
    };
    let b = |suffix: &str| -> Result<bool> {
        let key = format!("{arch}.{suffix}");
        match file.metadata.get(&key) {
            Some(MetaValue::Bool(v)) => Ok(*v),
            Some(v) => Err(anyhow!(
                "metadata key `{key}` is {}, not a bool",
                meta_type(v)
            )),
            None => Err(anyhow!("metadata key `{key}` is missing")),
        }
    };
    let s = |suffix: &str| -> Result<String> {
        let key = format!("{arch}.{suffix}");
        match file.metadata.get(&key) {
            Some(MetaValue::String(v)) => Ok(v.clone()),
            Some(v) => Err(anyhow!(
                "metadata key `{key}` is {}, not a string",
                meta_type(v)
            )),
            None => Err(anyhow!("metadata key `{key}` is missing")),
        }
    };
    let labels = {
        let key = format!("{arch}.labels");
        match file.metadata.get(&key) {
            Some(MetaValue::Array(items)) => items
                .iter()
                .map(|v| match v {
                    MetaValue::String(s) => Ok(s.clone()),
                    other => Err(anyhow!(
                        "metadata key `{key}` holds a {}, not a string",
                        meta_type(other)
                    )),
                })
                .collect::<Result<Vec<String>>>()?,
            Some(v) => bail!("metadata key `{key}` is {}, not an array", meta_type(v)),
            None => bail!("metadata key `{key}` is missing"),
        }
    };
    let config = CedConfig {
        embed_dim: u("embed_dim")?,
        depth: u("depth")?,
        heads: u("num_heads")?,
        mlp_ratio: f("mlp_ratio")?,
        output_dim: u("outputdim")?,
        qkv_bias: b("qkv_bias")?,
        patch_size: u("patch_size")?,
        patch_stride: u("patch_stride")?,
        target_length: u("target_length")?,
        pooling: s("pooling")?,
        ln_eps_encoder: f("ln_eps_encoder")?,
        ln_eps_head: f("ln_eps_head")?,
        bn_eps: f("bn_eps")?,
        sample_rate: u("sample_rate")?,
        n_mels: u("n_mels")?,
        n_fft: u("n_fft")?,
        win_size: u("win_size")?,
        hop_size: u("hop_size")?,
        n_freqs: u("n_freqs")?,
        f_min: f("f_min")?,
        f_max: f("f_max")?,
        center: b("center")?,
        a2db_multiplier: f("a2db_multiplier")?,
        a2db_amin: f("a2db_amin")?,
        a2db_top_db: f("a2db_top_db")?,
        a2db_ref: f("a2db_ref")?,
        labels,
    };

    // ── the arithmetic the metadata itself has to settle ──
    // These are relations between keys, not between keys and tensors, so they
    // are refused here, before any tensor is looked at: a caller that asks about
    // one of them gets the key it asked about.
    if config.heads == 0 || !config.embed_dim.is_multiple_of(config.heads) {
        bail!(
            "metadata key `{arch}.embed_dim` is {}, which is not a whole number of \
             head widths (`{arch}.num_heads` is {})",
            config.embed_dim,
            config.heads
        );
    }
    if config.patch_stride == 0 {
        bail!("metadata key `{arch}.patch_stride` is 0");
    }
    if config.patch_size != config.patch_stride {
        bail!(
            "metadata key `{arch}.patch_size` is {} but `{arch}.patch_stride` is {}: the \
             patch matrix is the convolution only when the kernel does not overlap itself",
            config.patch_size,
            config.patch_stride
        );
    }
    if config.target_length < config.patch_size {
        bail!(
            "metadata key `{arch}.target_length` is {}, shorter than one {} frame patch",
            config.target_length,
            config.patch_size
        );
    }
    if config.n_mels < config.patch_size {
        bail!(
            "metadata key `{arch}.n_mels` is {}, shorter than one {} band patch",
            config.n_mels,
            config.patch_size
        );
    }
    if config.win_size != config.n_fft {
        bail!(
            "metadata key `{arch}.win_size` is {} but `{arch}.n_fft` is {}: a short window \
             would have to be centred in the transform, and this front end does not",
            config.win_size,
            config.n_fft
        );
    }
    if config.n_freqs != config.n_fft / 2 + 1 {
        bail!(
            "metadata key `{arch}.n_freqs` is {}, not the {} bins a {}-point real transform has",
            config.n_freqs,
            config.n_fft / 2 + 1,
            config.n_fft
        );
    }
    if !config.center {
        bail!("metadata key `{arch}.center` is false: this front end reflect-pads half a window");
    }
    if config.a2db_ref != 1.0 {
        bail!(
            "metadata key `{arch}.a2db_ref` is {}: this front end's dB scale is relative to 1.0",
            config.a2db_ref
        );
    }
    if config.a2db_top_db <= 0.0 {
        bail!(
            "metadata key `{arch}.a2db_top_db` is {}: the clamp is `max - top_db`, which only \
             lowers the floor when it is positive",
            config.a2db_top_db
        );
    }
    if config.pooling != "mean" {
        bail!(
            "metadata key `{arch}.pooling` is `{}`: this graph pools its tokens by mean",
            config.pooling
        );
    }
    if config.labels.len() != config.output_dim {
        bail!(
            "metadata key `{arch}.labels` has {} entries but `{arch}.outputdim` is {}",
            config.labels.len(),
            config.output_dim
        );
    }
    Ok(config)
}

/// Check a [`CedConfig`] against the file's own tensors — every shape the graph
/// reshapes, narrows or multiplies is named, so a file whose metadata and
/// tensors disagree is refused here rather than computed with into nonsense.
fn check_ced_tensors(file: &GgufFile, c: &CedConfig) -> Result<()> {
    let want = |name: &str, expect: &[usize]| -> Result<()> {
        let got = file
            .get(name)
            .map(|t| t.shape.clone())
            .ok_or_else(|| anyhow!("tensor `{name}` is missing"))?;
        if got.as_slice() != expect {
            bail!("`{name}` is {got:?}, the config says {expect:?}");
        }
        Ok(())
    };
    let d = c.embed_dim;
    let ffn = c.ffn();
    let (ow, oh) = (c.time_tokens(), c.freq_tokens());

    want("ced.mel_filterbank", &[c.n_freqs, c.n_mels])?;
    want("ced.mel_window", &[c.win_size])?;
    // The two position tables are declared with a trailing unit axis and their
    // position axis first, so the axes that carry the numbers are ne[0], ne[2]
    // for the time table and ne[1], ne[2] for the frequency one.
    want("encoder.time_pos_embed", &[ow, 1, d, 1])?;
    want("encoder.freq_pos_embed", &[1, oh, d, 1])?;
    for t in ["weight", "bias", "running_mean", "running_var"] {
        want(&format!("encoder.init_bn.{t}"), &[c.n_mels])?;
    }
    want(
        "encoder.patch_embed.proj.weight",
        &[c.patch_size, c.patch_size, 1, d],
    )?;
    want("encoder.patch_embed.proj.bias", &[d])?;
    for il in 0..c.depth {
        let p = format!("encoder.blocks.{il}");
        for t in ["norm1", "norm2"] {
            want(&format!("{p}.{t}.weight"), &[d])?;
            want(&format!("{p}.{t}.bias"), &[d])?;
        }
        want(&format!("{p}.attn.qkv.weight"), &[d, 3 * d])?;
        if c.qkv_bias {
            want(&format!("{p}.attn.qkv.bias"), &[3 * d])?;
        }
        want(&format!("{p}.attn.proj.weight"), &[d, d])?;
        want(&format!("{p}.attn.proj.bias"), &[d])?;
        want(&format!("{p}.mlp.fc1.weight"), &[d, ffn])?;
        want(&format!("{p}.mlp.fc1.bias"), &[ffn])?;
        want(&format!("{p}.mlp.fc2.weight"), &[ffn, d])?;
        want(&format!("{p}.mlp.fc2.bias"), &[d])?;
    }
    want("encoder.norm.weight", &[d])?;
    want("encoder.norm.bias", &[d])?;
    want("outputlayer.0.weight", &[d])?;
    want("outputlayer.0.bias", &[d])?;
    want("outputlayer.1.weight", &[d, c.output_dim])?;
    want("outputlayer.1.bias", &[c.output_dim])?;
    Ok(())
}

/// Merge the `clip.*` metadata of an `mmproj` into a typed config.
fn merge_clip(file: &GgufFile) -> ClipConfig {
    let take = |key: &str| -> Option<u32> { meta_u32(file, key) };
    let dim = take("clip.audio.embedding_length").unwrap_or(0) as usize;
    let heads = take("clip.audio.attention.head_count").unwrap_or(0) as usize;
    let gen_projection_dim = take("clip.gen.audio.projection_dim").map(|v| v as usize);
    let gen_layers = take("clip.gen.audio.block_count").map(|v| v as usize);
    let gen_heads = take("clip.gen.audio.attention.head_count").map(|v| v as usize);
    let gen_kv_heads = take("clip.gen.audio.attention.head_count_kv").map(|v| v as usize);
    let gen_ffn = take("clip.gen.audio.feed_forward_length").map(|v| v as usize);
    let gen_eps = if file
        .metadata
        .contains_key("clip.gen.audio.attention.layer_norm_epsilon")
    {
        meta_f32(file, "clip.gen.audio.attention.layer_norm_epsilon")
    } else {
        None
    };
    file.metadata.contains_key("clip.audio.projector_type");
    file.metadata.contains_key("clip.gen.audio.projector_type");
    ClipConfig {
        dim,
        ffn: take("clip.audio.feed_forward_length").unwrap_or(0) as usize,
        layers: take("clip.audio.block_count").unwrap_or(0) as usize,
        heads,
        head_dim: dim.checked_div(heads).unwrap_or(0),
        mel_bins: take("clip.audio.num_mel_bins").unwrap_or(0) as usize,
        eps: meta_f32(file, "clip.audio.attention.layer_norm_epsilon").unwrap_or(1e-5),
        projection_dim: take("clip.audio.projection_dim").unwrap_or(0) as usize,
        gen_projection_dim,
        gen_layers,
        gen_heads,
        gen_kv_heads,
        gen_ffn,
        gen_eps,
    }
}

// ── the pair: a body and the `mmproj` that goes with it ────────────

/// A body file and its sound file as one unit — the notion the ready-made
/// importer does not have. Weights of both files are served
/// through one [`WeightSource`](mahbot_rlx_flow::WeightSource), and nothing is glued
/// before the pair has been checked against its own metadata.
///
/// What a pair is checked for:
///
/// * **the roles agree** — a `qwen3tts` body with the recognition `mmproj` is
///   two files that load fine and mean nothing together;
/// * **the projector's width is the body's width** — `clip.audio.projection_dim`
///   (recognition) and `clip.gen.audio.projection_dim` (the synthesis talker's
///   generative half) against `{arch}.embedding_length` of the body; this is the
///   one dimension that must match across the two files, and it is what makes
///   "mel → logits" a chain rather than two graphs in a row;
/// * **the talker's width is the body's width** — the synthesis sound file's
///   `a.gen.code.proj_in.weight` input axis against the body's `d`;
/// * **the code vocabulary is the talker's head** — the synthesis body's
///   `output.weight` rows (3072) against `a.gen.code.out_embd.weight` rows;
/// * **the head configuration** — a body paired with a sound file has to carry
///   its own `output.weight`; a tied-table body has no `mmproj` at all, and a
///   pair for it is refused.
pub struct Pair {
    pub body: Arc<Model>,
    pub sound: Arc<Model>,
}

/// Which body goes with which `mmproj`: one row per role the crate runs.
///
/// The pairing is a table rather than a rule off the names: the two halves of a
/// pair do not share a name (the 1.7B body is `Q8_0`, its sound file `Q8_0`),
/// and the half that says who it is — the `mmproj`'s `clip.*` metadata — cannot
/// be read without opening it. Both halves are checked against each other before
/// they are used: see [`Pair::open`].
pub const PAIRS: &[(Role, &str, &str)] = &[
    (
        Role::Recognition,
        "Qwen3-ASR-1.7B-Q4_K_M.gguf",
        "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf",
    ),
    (
        Role::Synthesis,
        "Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf",
        "mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf",
    ),
];

/// The two file names of a role.
pub fn pair_files(role: Role) -> Option<(&'static str, &'static str)> {
    PAIRS
        .iter()
        .find(|(r, _, _)| *r == role)
        .map(|(_, body, sound)| (*body, *sound))
}

impl Pair {
    /// The pair of a role from [`PAIRS`], under [`models_dir`]. A role whose files
    /// are not there is an error naming them, so a caller that has to tell an absent
    /// pair from a broken one checks the files before asking.
    pub fn of_role(role: Role) -> Result<Self> {
        let Some((body, sound)) = pair_files(role) else {
            bail!("no `{}` pair — pairs: {}", role.name(), PAIRS.len());
        };
        let dir = models_dir()?;
        let (body, sound) = (dir.join(body), dir.join(sound));
        if !(body.is_file() && sound.is_file()) {
            bail!(
                "no `{}` pair — `{}` and `{}` are not under the models directory",
                role.name(),
                body.display(),
                sound.display()
            );
        }
        Self::open(body, sound)
    }

    /// Open both files and check that they belong together. The body file must
    /// come first; the `mmproj` is recognised by its own `clip` architecture, not
    /// by the argument's position.
    pub fn open(body_path: impl AsRef<Path>, sound_path: impl AsRef<Path>) -> Result<Self> {
        // Wrapped in `Arc` up front: every graph of a pair clones the two
        // handles, and the second `Model` is what the 18 GiB machine pays for.
        let first = Arc::new(Model::open(body_path)?);
        let second = Arc::new(Model::open(sound_path)?);
        let (body, sound) = if first.sound && !second.sound {
            (second, first)
        } else if first.sound && second.sound {
            bail!("both files are `mmproj` — a pair is a body and its sound file");
        } else if !first.sound && !second.sound {
            bail!("neither file is an `mmproj` — a pair is a body and its sound file");
        } else {
            (first, second)
        };

        // Every check either agrees or names the disagreement; a failed one
        // refuses the pair, so a usable pair is one whose list passed whole.
        let check = |expected: String, got: String| -> bool { expected == got };
        let fail = |what: &str, expected: &str, got: &str| -> Result<Self> {
            bail!(
                "pair `{}` + `{}`: {what} — expected {expected}, got {got}",
                body.path.display(),
                sound.path.display()
            )
        };

        // 1. The roles must agree.
        let role_name = |m: &Model| {
            m.role
                .map_or_else(|| "no role".to_string(), |r| r.name().to_string())
        };
        let want_role = role_name(&body);
        let got_role = role_name(&sound);
        if !check(want_role.clone(), got_role.clone()) {
            return fail("roles agree", &want_role, &got_role);
        }

        // 2. The body carries its own head: the tied-table body has no sound file.
        let head_kind = match body.config().head {
            Head::Separate { vocab, .. } => format!("separate `output.weight`, {vocab} wide"),
            Head::Tied { table, vocab } => format!("tied `{table}`, {vocab} wide"),
        };
        let head_ok = matches!(body.config().head, Head::Separate { .. });
        if !check(
            "separate".into(),
            if head_ok {
                "separate".into()
            } else {
                head_kind.clone()
            },
        ) {
            return fail("body head", "a separate `output.weight`", &head_kind);
        }

        // 3. The projector's width is the body's width.
        let d = body.config().d.to_string();
        let proj = sound.clip().projection_dim.to_string();
        if !check(d.clone(), proj.clone()) {
            return fail("audio projector width == body d", &d, &proj);
        }

        // 4. When the sound file also carries the generative half: its projector
        //    width and the talker width are both the body's `d`.
        if let Some(gen_proj) = sound.clip().gen_projection_dim {
            let gen_proj = gen_proj.to_string();
            if !check(d.clone(), gen_proj.clone()) {
                return fail("generative projector width == body d", &d, &gen_proj);
            }
            // The talker's hidden state goes into the code predictor: through the
            // file's own projection where it carries one (`proj_in`, the 1.7B
            // file) and straight into the blocks where it does not (the 0.6B
            // file) — either way the width it arrives at is the body's.
            let talker = sound.code_proj_widths()?.0.to_string();
            if !check(d.clone(), talker.clone()) {
                return fail("code predictor input width == body d", &d, &talker);
            }
            // The talker's head *is* the predictor's first table: the same
            // vocabulary, seen from both files.
            let vocab = match body.config().head {
                Head::Separate { vocab, .. } | Head::Tied { vocab, .. } => vocab,
            }
            .to_string();
            let table = sound.plan("a.gen.code.out_embd.weight")?.ggml_shape[1].to_string();
            if !check(vocab.clone(), table.clone()) {
                return fail("talker head vocab == code out_embd rows", &vocab, &table);
            }
        }

        Ok(Self { body, sound })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tensor's plan, built by the same rule [`Model::open`] plans the sound
    /// file with — so the fixture cannot drift from it.
    fn sound_plan(name: &str, ggml_shape: &[usize]) -> Plan {
        Plan::of(name.to_string(), ggml_shape.to_vec(), GgmlType::Q8_0, true)
            .expect("a Q8_0 tensor plans")
    }

    /// The three Q8_0 tables the sound graph reads by row are served as the
    /// file's packed bytes, and the parameter each route declares is one `U8` lane
    /// per byte — the dtype and the length, never an f32 image four times the
    /// size. This is the regression: widening them again is 272 MiB of f32 where
    /// 72 MiB of bytes do the same job.
    #[test]
    fn the_code_tables_are_served_as_their_packed_bytes_not_an_f32_image() {
        use mahbot_rlx_ir::DType;

        let cases: [(&str, &[usize], PackedRows); 3] = [
            (
                "a.gen.code.embd.weight",
                &[2048, 2048, 15],
                PackedRows {
                    rows: 30_720,
                    cols: 2_048,
                    bytes: 66_846_720,
                },
            ),
            (
                "a.gen.wav.quant.rest.codebook.weight",
                &[256, 2048, 15],
                PackedRows {
                    rows: 30_720,
                    cols: 256,
                    bytes: 8_355_840,
                },
            ),
            (
                "a.gen.wav.quant.first.codebook.weight",
                &[256, 2048],
                PackedRows {
                    rows: 2_048,
                    cols: 256,
                    bytes: 557_056,
                },
            ),
        ];
        for (name, ggml_shape, want) in cases {
            let plan = sound_plan(name, ggml_shape);
            assert_eq!(row_route(&plan), Rows::Packed(want), "{name}");
            let param = crate::emit::packed_table_param(&want);
            assert_eq!(
                (param.dtype(), param.num_elements()),
                (DType::U8, Some(want.bytes)),
                "{name}: the parameter is the file's packed bytes"
            );
        }
    }

    /// A table the packed route cannot serve is widened to its own `[rows, cols]`
    /// image, never read at a stride that is not its own: another scheme, and a row
    /// that is not whole Q8_0 blocks.
    #[test]
    fn a_table_the_route_cannot_serve_is_widened() {
        let q4 = Plan::of(
            "a.gen.code.embd.weight".to_string(),
            vec![2048, 2048, 15],
            GgmlType::Q4K,
            true,
        )
        .expect("a Q4_K tensor plans");
        assert_eq!(
            row_route(&q4),
            Rows::Widened {
                rows: 30_720,
                cols: 2_048
            },
            "a K-quant is not exact on device"
        );
        let ragged = sound_plan("a.gen.code.embd.weight", &[100, 2]);
        assert_eq!(
            row_route(&ragged),
            Rows::Widened { rows: 2, cols: 100 },
            "a row of 100 elements is not whole Q8_0 blocks"
        );
    }

    /// The split's reader count, held to hosts of a given size: one reader per
    /// [`READ_CHUNK_MIN`] and no more, clamped to the machine's cores and to [`READERS_MAX`],
    /// and never zero — `clamp` panics with its bounds crossed, and a tensor below one chunk is
    /// a single `pread`. A zero core count is a case only a test can ask for.
    #[cfg(unix)]
    #[test]
    fn the_split_is_one_reader_per_chunk() {
        assert_eq!(readers_for(READ_CHUNK_MIN - 1, 10), 1, "below one chunk");
        assert_eq!(readers_for(READ_CHUNK_MIN, 10), 1, "exactly one chunk");
        assert_eq!(readers_for(12 << 20, 10), 3, "three chunks, three readers");
        assert_eq!(readers_for(12 << 20, 2), 2, "cores are the ceiling");
        assert_eq!(
            readers_for(72 << 20, 32),
            READERS_MAX,
            "and so is READERS_MAX"
        );
        assert_eq!(
            readers_for(72 << 20, 0),
            1,
            "a zero core count is one reader"
        );
    }

    /// The blocked transpose is the index math the two call sites depend on, and they
    /// pass their arguments in opposite orders (`Model::linear_f32` from the file's
    /// `[out, in]` to the matmul's `[in, out]`, `emit`'s `take_read` the other way), so
    /// a swapped argument reads as a correct-looking square. Three rows by two columns
    /// is not square; 33×2 and 2×33 each cross one tile boundary, so the block walk's
    /// clamp on each axis is exercised.
    #[test]
    fn the_transpose_moves_the_fastest_axis() {
        // `[rows = 3, cols = 2]`: three rows of two, `cols` fastest.
        let src = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(transpose(&src, 3, 2), vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
        // And back: `[rows = 2, cols = 3]`, so the transpose is an involution.
        assert_eq!(transpose(&transpose(&src, 3, 2), 2, 3), src.to_vec());
        // A row-tile boundary: 33 rows is a full 32-row tile plus one.
        let tall: Vec<f32> = (0..66).map(|i| i as f32).collect();
        let got = transpose(&tall, 33, 2);
        assert!((0..33).all(|r| got[r] == tall[2 * r] && got[33 + r] == tall[2 * r + 1]));
        // A column-tile boundary: 33 columns is a full 32-column tile plus one.
        let wide: Vec<f32> = (0..66).map(|i| i as f32).collect();
        let got = transpose(&wide, 2, 33);
        assert!((0..33).all(|c| got[2 * c] == wide[c] && got[2 * c + 1] == wide[33 + c]));
    }

    /// A model over `path` with no plans: enough for the byte routes, which ask the file
    /// rather than the plan.
    fn probe_model(path: &Path) -> Model {
        Model {
            path: path.to_path_buf(),
            file: GgufFile::from_path_mmap(path).expect("the probe file opens"),
            role: None,
            sound: false,
            config: None,
            clip: None,
            ced: None,
            plans: Vec::new(),
            by_name: HashMap::new(),
            source: OnceLock::new(),
        }
    }

    /// The window route hands over exactly the bytes the `pread` route does — including a
    /// tensor at a non-zero offset, which is what the file-offset arithmetic joins, and one big
    /// enough to be split across readers — and all three refusals fire: a window past the end of
    /// the file, a tensor past it on the multi-reader route, and an offset the parser stored
    /// without checking that would wrap the join.
    #[test]
    fn a_mapped_window_serves_the_tensors_own_bytes() {
        use mahbot_rlx_gguf::GgufWriter;

        let dir = std::env::temp_dir().join(format!(
            "mahbot-loader-mapped-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("a clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("a probe directory");
        let path = dir.join("probe.gguf");

        let first: Vec<u8> = (0..512u32).flat_map(u32::to_le_bytes).collect();
        let second: Vec<u8> = (0..384u32)
            .map(|i| i * 7 + 1)
            .flat_map(u32::to_le_bytes)
            .collect();
        // Twelve MiB and four bytes: past `PARALLEL_READ_MIN`, so `raw` takes its multi-reader
        // route, and `len / READ_CHUNK_MIN` is 3. Where the host yields three readers that is a
        // ragged split — 4,194,306 / 4,194,306 / 4,194,304 — which is the short last chunk
        // `pieces` and `div_ceil` exist for; where it yields two the chunks are equal and this
        // checks the route's bytes only.
        let wide: Vec<u8> = (0..(12 << 20) as u32 / 4 + 1)
            .map(|i| i.wrapping_mul(2_654_435_761))
            .flat_map(u32::to_le_bytes)
            .collect();

        let mut w = GgufWriter::new();
        w.set_arch("probe");
        w.add_tensor_bytes("first.weight", vec![512], GgmlType::F32, first.clone())
            .expect("a dense tensor");
        w.add_tensor_bytes("second.weight", vec![384], GgmlType::F32, second.clone())
            .expect("a dense tensor");
        w.add_tensor_bytes(
            "wide.weight",
            vec![wide.len() / 4],
            GgmlType::F32,
            wide.clone(),
        )
        .expect("a dense tensor");
        w.write_to_path(&path).expect("the probe file writes");

        let model = probe_model(&path);
        for (name, want) in [
            ("first.weight", &first),
            ("second.weight", &second),
            ("wide.weight", &wide),
        ] {
            assert_eq!(&model.raw(name).expect("the read route"), want, "{name}");
            let window = model
                .with_mapped(name, <[u8]>::to_vec)
                .expect("the window route");
            assert_eq!(&window, want, "{name}");
        }

        // The cut is placed inside `second.weight` from the tensor's own extent rather than
        // from the file's length: a writer's trailing pad after the last tensor would move a
        // length-relative cut past the tensor it means to shorten, and the refusal below would
        // then fail with a message about a read that succeeded.
        let (second_start, second_n) = model.file_extent("second.weight").expect("an extent");
        // The map above must go before the file is cut: a live mapping of a truncated file
        // is the UB the SAFETY note on the window names.
        drop(model);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("the probe file reopens")
            .set_len(second_start + second_n - 8)
            .expect("the probe file truncates");
        let err = probe_model(&path)
            .with_mapped("second.weight", |_| ())
            .expect_err("a window past the end of the file");
        assert!(format!("{err:#}").contains("truncated"), "{err:#}");

        // The multi-reader route names the truncation too, rather than letting a joined
        // reader fail with an anonymous short read.
        #[cfg(unix)]
        {
            let err = probe_model(&path)
                .raw("wide.weight")
                .expect_err("a tensor past the end of the file");
            assert!(format!("{err:#}").contains("truncated"), "{err:#}");
        }

        // A header offset the parser stores without checking wraps the join, so the
        // arithmetic must refuse it rather than map a window at a bogus position.
        let mut header: Vec<u8> = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&1u64.to_le_bytes());
        header.extend_from_slice(&0u64.to_le_bytes());
        header.extend_from_slice(&11u64.to_le_bytes());
        header.extend_from_slice(b"huge.weight");
        header.extend_from_slice(&1u32.to_le_bytes());
        header.extend_from_slice(&512u64.to_le_bytes());
        header.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
        header.extend_from_slice(&u64::MAX.to_le_bytes());
        header.resize(header.len().div_ceil(32) * 32 + 32, 0);
        let corrupt = dir.join("corrupt.gguf");
        std::fs::write(&corrupt, &header).expect("the corrupt probe file writes");
        let err = probe_model(&corrupt)
            .with_mapped("huge.weight", |_| ())
            .expect_err("an offset past the end of the file");
        assert!(format!("{err:#}").contains("overflow"), "{err:#}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
