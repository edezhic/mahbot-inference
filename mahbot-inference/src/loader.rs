// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Opening the model pair: mmap, metadata into `Config`, tensor classification, and the cross-checks that refuse a mismatched tree.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use mahbot_rlx_gguf::{GgmlType, GgufFile, MetaValue, bytes_for_public};
use mahbot_rlx_ir::quant::QuantScheme;

pub fn models_dir() -> Result<PathBuf> {
    crate::paths::require_dir(crate::paths::root(), "model")
}

thread_local! {
    static OPENED: std::cell::RefCell<Vec<PathBuf>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn take_opened() -> Vec<PathBuf> {
    OPENED.with(|opened| std::mem::take(&mut *opened.borrow_mut()))
}

pub(crate) fn opened(path: &Path) {
    OPENED.with(|opened| {
        let mut opened = opened.borrow_mut();
        if !opened.iter().any(|known| known == path) {
            opened.push(path.to_path_buf());
        }
    });
}

/// What a tensor is, by name and rank — a semantic label, not a storage decision: storage is the
/// plan builder's, which may consult the class (the tagger reads `F16Linear` off it). So a class
/// that names a role (the generation family's gate and post-norms) is still an ordinary weight,
/// and a route that filters on `Class` must name every class it means to take rather than rely on
/// `Linear2D` covering them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Class {
    Linear2D,
    Embedding,
    PositionTable,
    Codebook,
    Stacked,
    Conv,
    ConvTranspose1D,
    ShortConvKernel,
    AttentionGate,
    PostAttentionNorm,
    PostFfnNorm,
    Vector,
    Other,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Store {
    F32File,
    F16Widened,
    Packed,
    HostDequant,
    F16Linear,
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub name: String,
    pub ggml_shape: Vec<usize>,
    pub dims: Vec<usize>,
    pub file: GgmlType,
    pub class: Class,
    pub store: Store,
}

impl Plan {
    pub fn in_out(&self) -> (usize, usize) {
        (self.ggml_shape[0], self.ggml_shape[1])
    }

    fn of(name: String, ggml_shape: Vec<usize>, file: GgmlType, sound: bool) -> Result<Plan> {
        let rank = ggml_shape.len();
        let class = classify(&name, rank);
        let dims = ggml_shape.iter().rev().copied().collect();
        let store = match quant_of(file) {
            Some(_) if sound && rank != 2 => Store::HostDequant,
            Some(_) => Store::Packed,
            None => match file {
                GgmlType::F32 => Store::F32File,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    Packed(PackedRows),
    Widened { rows: usize, cols: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedRows {
    pub rows: usize,
    pub cols: usize,
    pub bytes: usize,
}

pub fn row_route(plan: &Plan) -> Rows {
    let (rows, cols) = match plan.dims.split_last() {
        Some((cols, lead)) => (lead.iter().product(), *cols),
        None => (1, 1),
    };
    if plan.file != GgmlType::Q8_0 {
        return Rows::Widened { rows, cols };
    }
    let block = QuantScheme::GgufQ8_0;
    let (block_elems, block_bytes) = (
        block.gguf_block_size() as usize,
        block.gguf_block_bytes() as usize,
    );
    if !cols.is_multiple_of(block_elems) {
        return Rows::Widened { rows, cols };
    }
    let bytes = rows * (cols / block_elems * block_bytes);
    Rows::Packed(PackedRows { rows, cols, bytes })
}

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

#[must_use]
pub fn f16_multiply_admits(m: usize, k: usize, n: usize) -> bool {
    mahbot_rlx_wgpu::coop_f16_f32acc_admits(m as u64, n as u64, k as u64)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Head {
    Separate { name: &'static str, vocab: usize },
    Tied { table: &'static str, vocab: usize },
}

impl Head {
    pub fn vocab(self) -> usize {
        match self {
            Head::Separate { vocab, .. } | Head::Tied { vocab, .. } => vocab,
        }
    }
}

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

#[derive(Clone, Debug)]
pub struct ClipConfig {
    pub dim: usize,
    pub ffn: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub mel_bins: usize,
    pub eps: f32,
    pub projection_dim: usize,
    pub gen_projection_dim: Option<usize>,
    pub gen_layers: Option<usize>,
    pub gen_heads: Option<usize>,
    pub gen_kv_heads: Option<usize>,
    pub gen_ffn: Option<usize>,
    pub gen_eps: Option<f32>,
}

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
    pub target_length: usize,
    pub pooling: String,
    pub ln_eps_encoder: f32,
    pub ln_eps_head: f32,
    pub bn_eps: f32,
    pub sample_rate: usize,
    pub n_mels: usize,
    pub n_fft: usize,
    pub win_size: usize,
    pub hop_size: usize,
    pub n_freqs: usize,
    pub f_min: f32,
    pub f_max: f32,
    pub center: bool,
    pub a2db_multiplier: f32,
    pub a2db_amin: f32,
    pub a2db_top_db: f32,
    pub a2db_ref: f32,
    pub labels: Vec<String>,
}

impl CedConfig {
    pub fn time_tokens(&self) -> usize {
        (self.target_length - self.patch_size) / self.patch_stride + 1
    }

    pub fn freq_tokens(&self) -> usize {
        (self.n_mels - self.patch_size) / self.patch_stride + 1
    }

    pub fn token_count(&self) -> usize {
        self.time_tokens() * self.freq_tokens()
    }

    pub fn patch_width(&self) -> usize {
        self.patch_size * self.patch_size
    }

    pub fn ffn(&self) -> usize {
        (self.embed_dim as f32 * self.mlp_ratio) as usize
    }
}

/// One layer of the generation family (`lfm3`): the per-layer arrays say which, and a layer is
/// one or the other — a zero key/value head count marks the short convolution.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lfm3Layer {
    Attention { kv_heads: usize, windowed: bool },
    ShortConv,
}

/// The generation family's declarations: one file, no projector, a head tied to its embedding
/// table, and a per-layer array in place of one head count for the whole stack. The layer count
/// is `kinds.len()`: the arrays are the declaration, not a number beside them.
#[derive(Clone, Debug)]
pub struct Lfm3Config {
    /// `lfm3.context_length`: the longest sequence the file declares it is served over. The
    /// generation path bounds every call by this declaration.
    pub context_length: usize,
    pub d: usize,
    pub ffn: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    /// Full attention's rotary base; the layers `windowed` marks rotate at `rope_base_swa`.
    pub rope_base: f32,
    pub rope_base_swa: f32,
    pub rope_dim: usize,
    /// The width `sliding_window_pattern` marks layers with.
    pub window: usize,
    /// `shortconv.l_cache`: the short convolution's kernel width.
    pub conv_width: usize,
    pub head: Head,
    pub kinds: Vec<Lfm3Layer>,
    /// `rope_freqs.weight`: the divisors the rotation's angles are divided by, one per half-head
    /// dimension. Empty when the file carries no table, which is every dimension rotating.
    pub rope_freqs: Vec<f32>,
    /// `general.sampling.*`, each `None` for a key the file does not state.
    pub sampling: Sampling,
}

/// The sampling a file declares for itself: the sample mode reads these rather than constants, and
/// greedy reads none of them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sampling {
    pub temp: Option<f32>,
    pub top_k: Option<usize>,
    pub penalty_repeat: Option<f32>,
}

impl Sampling {
    /// The three values the sample mode takes from the file, refused by name when one is absent.
    pub fn resolved(self) -> Result<(f32, usize, f32)> {
        let missing = |key: &str| {
            anyhow!(
                "the file declares no `general.sampling.{key}`, which the sample mode takes from it"
            )
        };
        Ok((
            self.temp.ok_or_else(|| missing("temp"))?,
            self.top_k.ok_or_else(|| missing("top_k"))?,
            self.penalty_repeat
                .ok_or_else(|| missing("penalty_repeat"))?,
        ))
    }
}

impl Lfm3Config {
    /// One rotation class: the full-attention layers divide their angles by the file's own
    /// divisors at `rope_base`, the windowed ones rotate every dimension at `rope_base_swa`. The
    /// prompt pass and the decode step both take it from here, so they cannot disagree.
    pub fn rotation(&self, windowed: bool) -> (f64, Vec<f64>) {
        match windowed {
            true => (f64::from(self.rope_base_swa), Vec::new()),
            false => (
                f64::from(self.rope_base),
                self.rope_freqs.iter().map(|f| f64::from(*f)).collect(),
            ),
        }
    }
}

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

const VOCABULARY: &[&str] = &[
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.token_type",
];

/// The one GGUF open, with the three vocabulary tables left in the file and read through
/// [`mahbot_rlx_gguf::Skipped`] slices rather than materialised.
pub(crate) fn open_file(path: impl AsRef<Path>) -> Result<GgufFile> {
    let path = path.as_ref();
    let file = GgufFile::from_path_mmap_skipping(path, VOCABULARY)
        .with_context(|| format!("open gguf {}", path.display()))?;
    opened(path);
    Ok(file)
}

pub struct Model {
    pub path: PathBuf,
    pub file: GgufFile,
    pub role: Option<Role>,
    pub sound: bool,
    pub config: Option<Config>,
    pub clip: Option<ClipConfig>,
    pub ced: Option<CedConfig>,
    pub lfm3: Option<Lfm3Config>,
    pub plans: Vec<Plan>,
    by_name: HashMap<String, usize>,
    source: OnceLock<(File, u64)>,
}

fn meta_u32(file: &GgufFile, key: &str) -> Option<u32> {
    file.metadata.get(key).and_then(MetaValue::as_u32)
}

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

// ── Declarations a file states about itself ──
//
// The `meta_*` readers above answer `None` for a key that is absent or of another type, which
// is what an optional setting wants. A declaration a graph is sized from wants the opposite:
// a missing key, or one of the wrong type, is a refusal that names the key.

fn need_u32(file: &GgufFile, key: &str) -> Result<usize> {
    let value = file
        .metadata
        .get(key)
        .ok_or_else(|| anyhow!("metadata key `{key}` is missing"))?;
    value
        .as_u32()
        .map(|v| v as usize)
        .ok_or_else(|| anyhow!("metadata key `{key}` is {}, not a u32", meta_type(value)))
}

fn need_f32(file: &GgufFile, key: &str) -> Result<f32> {
    match file.metadata.get(key) {
        Some(MetaValue::F32(v)) => Ok(*v),
        Some(MetaValue::F64(v)) => Ok(*v as f32),
        Some(other) => bail!("metadata key `{key}` is {}, not a float", meta_type(other)),
        None => bail!("metadata key `{key}` is missing"),
    }
}

fn need_bool(file: &GgufFile, key: &str) -> Result<bool> {
    let value = file
        .metadata
        .get(key)
        .ok_or_else(|| anyhow!("metadata key `{key}` is missing"))?;
    value
        .as_bool()
        .ok_or_else(|| anyhow!("metadata key `{key}` is {}, not a bool", meta_type(value)))
}

fn need_str<'a>(file: &'a GgufFile, key: &str) -> Result<&'a str> {
    let value = file
        .metadata
        .get(key)
        .ok_or_else(|| anyhow!("metadata key `{key}` is missing"))?;
    value
        .as_str()
        .ok_or_else(|| anyhow!("metadata key `{key}` is {}, not a string", meta_type(value)))
}

/// An array a file declares: the generation family's per-layer keys, the tagger's labels. A
/// scalar where an array belongs is a refusal, not one value repeated for every entry.
fn need_array<'a>(file: &'a GgufFile, key: &str) -> Result<&'a [MetaValue]> {
    let value = file
        .metadata
        .get(key)
        .ok_or_else(|| anyhow!("metadata key `{key}` is missing"))?;
    value
        .as_array()
        .ok_or_else(|| anyhow!("metadata key `{key}` is {}, not an array", meta_type(value)))
}

/// Every entry of a per-layer array, typed: an entry of the wrong type is a refusal even on a
/// layer whose kind would not read it.
fn typed_entries<T>(
    file: &GgufFile,
    key: &str,
    what: &str,
    read: impl Fn(&MetaValue) -> Option<T>,
) -> Result<Vec<T>> {
    need_array(file, key)?
        .iter()
        .enumerate()
        .map(|(layer, value)| {
            read(value).ok_or_else(|| {
                anyhow!(
                    "metadata key `{key}` entry {layer} is {}, not {what}",
                    meta_type(value)
                )
            })
        })
        .collect()
}

fn want_shape(file: &GgufFile, name: &str, expect: &[usize]) -> Result<()> {
    let got = file
        .get(name)
        .map(|t| t.shape.clone())
        .ok_or_else(|| anyhow!("tensor `{name}` is missing"))?;
    if got.as_slice() != expect {
        bail!("`{name}` is {got:?}, the declarations say {expect:?}");
    }
    Ok(())
}

/// The output head: a separate `output.weight` when the file has one, else the tied
/// `token_embd.weight` table. A vocabulary table is `[width, rows]` in GGML order.
fn head_of(file: &GgufFile) -> Result<Head> {
    let name = if file.get("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let table = file
        .get(name)
        .ok_or_else(|| anyhow!("no output.weight and no token_embd.weight — no head at all"))?;
    let vocab = table.shape.get(1).copied().ok_or_else(|| {
        anyhow!("`{name}` has no second dimension, so it is not a vocabulary table")
    })?;
    Ok(if name == "output.weight" {
        Head::Separate { name, vocab }
    } else {
        Head::Tied { table: name, vocab }
    })
}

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
    // The generation family's own tensors. The short convolution's kernel is 2-D but is not a
    // matmul weight, so it cannot fall through to `Linear2D`; the gate and the two post-norms
    // are named here so the block that reads them need not re-parse a name.
    if name.starts_with("blk.") {
        if name.ends_with(".shortconv.conv.weight") {
            return Class::ShortConvKernel;
        }
        if name.ends_with(".attn_gate.weight") {
            return Class::AttentionGate;
        }
        if name.ends_with(".post_attention_norm.weight") {
            return Class::PostAttentionNorm;
        }
        if name.ends_with(".post_ffw_norm.weight") {
            return Class::PostFfnNorm;
        }
    }
    match rank {
        2 => Class::Linear2D,
        1 => Class::Vector,
        3 | 4 => Class::Conv,
        _ => Class::Other,
    }
}

pub(crate) fn transpose(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0f32; rows * cols];
    const BLOCK: usize = 32;
    for c0 in (0..cols).step_by(BLOCK) {
        let c1 = (c0 + BLOCK).min(cols);
        for r0 in (0..rows).step_by(BLOCK) {
            let r1 = (r0 + BLOCK).min(rows);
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
    pub fn code_proj_widths(&self) -> Result<(usize, usize)> {
        if let Ok(p) = self.plan("a.gen.code.proj_in.weight") {
            return Ok(p.in_out());
        }
        let d = self.plan("a.gen.code.blk.0.ln1.weight")?.ggml_shape[0];
        Ok((d, d))
    }

    pub fn has_code_proj_in(&self) -> bool {
        self.plan("a.gen.code.proj_in.weight").is_ok()
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = open_file(&path)?;

        let arch = meta_str(&file, "general.architecture")
            .unwrap_or("")
            .to_string();
        let sound = arch == "clip";
        // One file with no projector is one model, so it carries no role: a role names half of a
        // pair, and `Pair` is the only thing that asks for one.
        let generation = arch == "lfm3";
        let role = if sound {
            let generative = meta_u32(&file, "clip.gen.audio.block_count").is_some();
            Some(if generative {
                Role::Synthesis
            } else {
                Role::Recognition
            })
        } else {
            match arch.as_str() {
                "qwen3vl" => Some(Role::Recognition),
                "qwen3tts" => Some(Role::Synthesis),
                "lfm3" => None,
                other => bail!("unknown architecture `{other}` in {}", path.display()),
            }
        };

        let config = if sound || generation {
            None
        } else {
            Some(merge_config(&file, &arch)?)
        };
        let clip = if sound { Some(merge_clip(&file)) } else { None };
        let lfm3 = if generation {
            let declarations = merge_lfm3(&file)?;
            check_lfm3_tensors(&file, &declarations)?;
            Some(declarations)
        } else {
            None
        };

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
            role,
            sound,
            config,
            clip,
            ced: None,
            lfm3,
            plans,
            by_name,
            source: OnceLock::new(),
        })
    }

    /// The generation family: one file at the model root, no projector.
    pub fn open_lfm3() -> Result<Self> {
        let path = models_dir()?.join(LFM3_MODEL);
        let model = Self::open(&path)?;
        if model.lfm3.is_none() {
            let arch = meta_str(&model.file, "general.architecture").unwrap_or("");
            bail!(
                "{} is not the generation family: general.architecture is `{arch}`, not `lfm3`",
                path.display()
            );
        }
        Ok(model)
    }

    pub fn open_ced(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = open_file(&path)?;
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
            lfm3: None,
            plans,
            by_name,
            source: OnceLock::new(),
        })
    }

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

    pub fn sampling(&self) -> (usize, f32, f32) {
        let top_k = meta_u32(&self.file, "general.sampling.top_k").unwrap_or(50) as usize;
        let top_p = meta_f32(&self.file, "general.sampling.top_p").unwrap_or(1.0);
        let temp = meta_f32(&self.file, "general.sampling.temp").unwrap_or(0.9);
        (top_k, top_p, temp)
    }

    pub fn config(&self) -> &Config {
        self.config.as_ref().expect("body file has a config")
    }

    pub fn context_length(&self) -> Result<usize> {
        let arch = meta_str(&self.file, "general.architecture").unwrap_or_default();
        need_u32(&self.file, &format!("{arch}.context_length"))
            .with_context(|| "a render has no bound to run to")
    }

    pub fn clip(&self) -> &ClipConfig {
        self.clip.as_ref().expect("mmproj file has a clip config")
    }

    pub fn lfm3(&self) -> &Lfm3Config {
        self.lfm3
            .as_ref()
            .expect("the generation family's file has an lfm3 config")
    }

    pub fn raw_len(&self, name: &str) -> Result<usize> {
        let t = self.tensor(name)?;
        self.tensor_bytes_of(name, t)
    }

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

    #[cfg(unix)]
    fn raw_parallel(&self, name: &str, start: u64, len: usize) -> Result<Option<Vec<u8>>> {
        let Some(file) = self.file.src_handle()? else {
            return Ok(None);
        };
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

    #[cfg(not(unix))]
    fn raw_parallel(&self, _name: &str, _start: u64, _len: usize) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }

    pub fn with_mapped<R>(&self, name: &str, write: impl FnOnce(&[u8]) -> R) -> Result<R> {
        self.window(name, 0, None, true, write)
    }

    pub fn with_mapped_range<R>(
        &self,
        name: &str,
        at: usize,
        len: usize,
        write: impl FnOnce(&[u8]) -> R,
    ) -> Result<R> {
        self.window(name, at, Some(len), true, write)
    }

    pub(crate) fn with_mapped_ready<R>(
        &self,
        name: &str,
        write: impl FnOnce(&[u8]) -> R,
    ) -> Result<R> {
        self.window(name, 0, None, false, write)
    }

    fn tensor(&self, name: &str) -> Result<&mahbot_rlx_gguf::GgufTensor> {
        self.file
            .get(name)
            .ok_or_else(|| anyhow!("tensor `{name}` is not in {}", self.path.display()))
    }

    fn tensor_bytes_of(&self, name: &str, t: &mahbot_rlx_gguf::GgufTensor) -> Result<usize> {
        let n = t.n_elements();
        bytes_for_public(t.dtype, n)
            .ok_or_else(|| anyhow!("`{name}`: {n} elements are not whole blocks"))
    }

    fn extent_of(&self, name: &str, t: &mahbot_rlx_gguf::GgufTensor) -> Result<(u64, usize)> {
        let start = self
            .file
            .data_offset()
            .checked_add(t.offset)
            .ok_or_else(|| anyhow!("`{name}`: file offset overflow"))?;
        Ok((start, self.tensor_bytes_of(name, t)?))
    }

    pub fn file_extent(&self, name: &str) -> Result<(u64, u64)> {
        let t = self.tensor(name)?;
        let (start, n) = self.extent_of(name, t)?;
        Ok((start, n as u64))
    }

    pub(crate) fn prefetch(&self, start: u64, len: u64) -> Result<()> {
        if self.file.src_path().is_none() {
            return Ok(());
        }
        let (file, _) = self.window_source()?;
        request_readahead(file, start, len);
        Ok(())
    }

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
        if len == 0 || self.file.src_path().is_none() {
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
        if stop > file_len {
            return Err(truncated(name, start, stop, file_len));
        }
        let window = unsafe { memmap2::MmapOptions::new().offset(start).len(len).map(file) }
            .with_context(|| format!("mapping `{name}` out of {}", self.path.display()))?;
        if request {
            request_readahead(file, start, len as u64);
        }
        Ok(write(&window[..]))
    }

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

    pub fn table_rows_f32(
        &self,
        name: &str,
        picks: &[(usize, usize)],
        width: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let p = self.plan(name)?;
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

    pub fn linear_f32(&self, name: &str) -> Result<(Vec<f32>, usize, usize)> {
        let p = self.plan(name)?;
        if p.ggml_shape.len() != 2 {
            bail!("`{name}` is not 2-D (rank {})", p.ggml_shape.len());
        }
        let (k, n) = p.in_out();
        let (vals, _) = self.f32_file_order(name)?;
        Ok((transpose(&vals, n, k), k, n))
    }

    pub fn linear_f16(&self, name: &str) -> Result<(Vec<u8>, usize, usize)> {
        let (vals, k, n) = self.linear_f32(name)?;
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for v in &vals {
            bytes.extend_from_slice(&half::f16::from_f32(*v).to_bits().to_le_bytes());
        }
        Ok((bytes, k, n))
    }
}

fn truncated(name: &str, start: u64, stop: u64, file_len: u64) -> anyhow::Error {
    anyhow!(
        "`{name}`: the read of [{start}, {stop}) runs past the end of a {file_len}-byte file \
         — the checkpoint is truncated"
    )
}

pub(crate) fn covers_a_group() -> bool {
    cfg!(target_os = "macos")
}

const PARALLEL_READ_MIN: usize = 8 << 20;

#[cfg(unix)]
const READ_CHUNK_MIN: usize = 4 << 20;

#[cfg(unix)]
const READERS_MAX: usize = 8;

#[cfg(unix)]
fn read_parallel(file: &File, name: &str, start: u64, len: usize) -> Result<Vec<u8>> {
    use std::os::unix::fs::FileExt;
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let count = readers_for(len, cores);
    let mut bytes = vec![0u8; len];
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

#[cfg(unix)]
fn readers_for(len: usize, cores: usize) -> usize {
    (len / READ_CHUNK_MIN).clamp(1, cores.clamp(1, READERS_MAX))
}

#[cfg(unix)]
fn next_piece<'a>(
    work: &std::sync::Mutex<Vec<(u64, &'a mut [u8])>>,
) -> Option<(u64, &'a mut [u8])> {
    work.lock().unwrap_or_else(|e| e.into_inner()).pop()
}

#[cfg(target_os = "macos")]
fn request_readahead(file: &File, start: u64, len: u64) {
    use std::os::fd::AsRawFd;

    let (Ok(ra_offset), Ok(ra_count)) = (libc::off_t::try_from(start), libc::c_int::try_from(len))
    else {
        return;
    };
    let advice = libc::radvisory {
        ra_offset,
        ra_count,
    };
    unsafe {
        libc::fcntl(
            file.as_raw_fd(),
            libc::F_RDADVISE,
            &advice as *const libc::radvisory,
        )
    };
}

#[cfg(target_os = "linux")]
fn request_readahead(file: &File, start: u64, len: u64) {
    use std::os::fd::AsRawFd;

    let (Ok(offset), Ok(len)) = (libc::off_t::try_from(start), libc::off_t::try_from(len)) else {
        return;
    };
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), offset, len, libc::POSIX_FADV_WILLNEED);
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn request_readahead(_file: &File, _start: u64, _len: u64) {}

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
    let head_dim = meta_u32(file, &format!("{arch}.attention.key_length"))
        .map(|v| v as usize)
        .unwrap_or_else(|| d / heads.max(1));

    let head = head_of(file)?;
    let vocab = head.vocab();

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

fn merge_ced(file: &GgufFile, arch: &str) -> Result<CedConfig> {
    let u = |suffix: &str| need_u32(file, &format!("{arch}.{suffix}"));
    let f = |suffix: &str| need_f32(file, &format!("{arch}.{suffix}"));
    let b = |suffix: &str| need_bool(file, &format!("{arch}.{suffix}"));
    let s = |suffix: &str| need_str(file, &format!("{arch}.{suffix}")).map(str::to_string);
    let labels = {
        let key = format!("{arch}.labels");
        need_array(file, &key)?
            .iter()
            .map(|v| match v {
                MetaValue::String(s) => Ok(s.clone()),
                other => Err(anyhow!(
                    "metadata key `{key}` holds a {}, not a string",
                    meta_type(other)
                )),
            })
            .collect::<Result<Vec<String>>>()?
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

fn check_ced_tensors(file: &GgufFile, c: &CedConfig) -> Result<()> {
    let d = c.embed_dim;
    let ffn = c.ffn();
    let (ow, oh) = (c.time_tokens(), c.freq_tokens());

    want_shape(file, "ced.mel_filterbank", &[c.n_freqs, c.n_mels])?;
    want_shape(file, "ced.mel_window", &[c.win_size])?;
    want_shape(file, "encoder.time_pos_embed", &[ow, 1, d, 1])?;
    want_shape(file, "encoder.freq_pos_embed", &[1, oh, d, 1])?;
    for t in ["weight", "bias", "running_mean", "running_var"] {
        want_shape(file, &format!("encoder.init_bn.{t}"), &[c.n_mels])?;
    }
    want_shape(
        file,
        "encoder.patch_embed.proj.weight",
        &[c.patch_size, c.patch_size, 1, d],
    )?;
    want_shape(file, "encoder.patch_embed.proj.bias", &[d])?;
    for il in 0..c.depth {
        let p = format!("encoder.blocks.{il}");
        for t in ["norm1", "norm2"] {
            want_shape(file, &format!("{p}.{t}.weight"), &[d])?;
            want_shape(file, &format!("{p}.{t}.bias"), &[d])?;
        }
        want_shape(file, &format!("{p}.attn.qkv.weight"), &[d, 3 * d])?;
        if c.qkv_bias {
            want_shape(file, &format!("{p}.attn.qkv.bias"), &[3 * d])?;
        }
        want_shape(file, &format!("{p}.attn.proj.weight"), &[d, d])?;
        want_shape(file, &format!("{p}.attn.proj.bias"), &[d])?;
        want_shape(file, &format!("{p}.mlp.fc1.weight"), &[d, ffn])?;
        want_shape(file, &format!("{p}.mlp.fc1.bias"), &[ffn])?;
        want_shape(file, &format!("{p}.mlp.fc2.weight"), &[ffn, d])?;
        want_shape(file, &format!("{p}.mlp.fc2.bias"), &[d])?;
    }
    want_shape(file, "encoder.norm.weight", &[d])?;
    want_shape(file, "encoder.norm.bias", &[d])?;
    want_shape(file, "outputlayer.0.weight", &[d])?;
    want_shape(file, "outputlayer.0.bias", &[d])?;
    want_shape(file, "outputlayer.1.weight", &[d, c.output_dim])?;
    want_shape(file, "outputlayer.1.bias", &[c.output_dim])?;
    Ok(())
}

/// The generation family's declarations, all of them required: this file states its shape layer
/// by layer, and a scalar where an array belongs is refused rather than applied to every block.
fn merge_lfm3(file: &GgufFile) -> Result<Lfm3Config> {
    let layers = need_u32(file, "lfm3.block_count")?;
    let head_counts = typed_entries(
        file,
        "lfm3.attention.head_count_kv",
        "a head count",
        MetaValue::as_u32,
    )?;
    let windowed = typed_entries(
        file,
        "lfm3.attention.sliding_window_pattern",
        "a bool",
        MetaValue::as_bool,
    )?;
    for (key, entries) in [
        ("lfm3.attention.head_count_kv", head_counts.len()),
        ("lfm3.attention.sliding_window_pattern", windowed.len()),
    ] {
        if entries != layers {
            bail!("metadata key `{key}` has {entries} entries but `lfm3.block_count` is {layers}");
        }
    }
    let kinds = head_counts
        .into_iter()
        .zip(windowed)
        // A zero is the family's mark for a short convolution, not a head count to divide by.
        .map(|(heads, windowed)| match heads {
            0 => Lfm3Layer::ShortConv,
            kv_heads => Lfm3Layer::Attention {
                kv_heads: kv_heads as usize,
                windowed,
            },
        })
        .collect();
    let context_length = need_u32(file, "lfm3.context_length").map_err(|error| {
        anyhow!("the generation path bounds its calls by `lfm3.context_length`, which the file does not declare: {error}")
    })?;
    if context_length == 0 {
        bail!(
            "the generation file declares `lfm3.context_length` as 0 tokens: there is no context \
             to serve a call over"
        );
    }
    Ok(Lfm3Config {
        context_length,
        d: need_u32(file, "lfm3.embedding_length")?,
        ffn: need_u32(file, "lfm3.feed_forward_length")?,
        heads: need_u32(file, "lfm3.attention.head_count")?,
        head_dim: need_u32(file, "lfm3.attention.key_length")?,
        eps: need_f32(file, "lfm3.attention.layer_norm_rms_epsilon")?,
        rope_base: need_f32(file, "lfm3.rope.freq_base")?,
        rope_base_swa: need_f32(file, "lfm3.rope.freq_base_swa")?,
        rope_dim: need_u32(file, "lfm3.rope.dimension_count")?,
        window: need_u32(file, "lfm3.attention.sliding_window")?,
        conv_width: need_u32(file, "lfm3.shortconv.l_cache")?,
        head: head_of(file)?,
        kinds,
        rope_freqs: rope_freqs(file)?,
        sampling: Sampling {
            temp: meta_f32(file, "general.sampling.temp"),
            top_k: meta_u32(file, "general.sampling.top_k").map(|v| v as usize),
            penalty_repeat: meta_f32(file, "general.sampling.penalty_repeat"),
        },
    })
}

/// `rope_freqs.weight`, when the file carries one: the rotation divides each angle by its entry, so a
/// divisor of 1e30 is a dimension the rotation leaves alone.
fn rope_freqs(file: &GgufFile) -> Result<Vec<f32>> {
    if file.get("rope_freqs.weight").is_none() {
        return Ok(Vec::new());
    }
    let (values, dims) = file.dequant_f32("rope_freqs.weight")?;
    if dims.len() != 1 {
        bail!(
            "`rope_freqs.weight` is rank {}, not the one row of divisors",
            dims.len()
        );
    }
    Ok(values)
}

/// Every declaration `merge_lfm3` read, held against the tensors the file actually carries.
fn check_lfm3_tensors(file: &GgufFile, c: &Lfm3Config) -> Result<()> {
    let layers = c.kinds.len();
    // Before the per-layer walk: a tensor on a layer the declarations do not cover is the
    // mismatch, not the absence of one on the layer it was moved away from.
    for name in file.tensors.keys() {
        let Some(rest) = name.strip_prefix("blk.") else {
            continue;
        };
        let layer = rest
            .split('.')
            .next()
            .and_then(|index| index.parse::<usize>().ok())
            .ok_or_else(|| anyhow!("tensor `{name}` carries no layer index"))?;
        if layer >= layers {
            bail!("tensor `{name}` is layer {layer} but `lfm3.block_count` is {layers}");
        }
    }

    let Head::Tied { table, vocab } = c.head else {
        bail!(
            "this family's head is tied to `token_embd.weight`, and the file carries a separate \
             `output.weight`"
        );
    };
    let d = c.d;
    want_shape(file, table, &[d, vocab])?;
    want_shape(file, "output_norm.weight", &[d])?;
    // The rotation's width: the table has one divisor per half of it, and a rotation wider than a
    // head would reach into the next head's lanes.
    if !c.rope_dim.is_multiple_of(2) || c.rope_dim > c.head_dim {
        bail!(
            "`lfm3.rope.dimension_count` is {}, which is not an even width within the {} of a head",
            c.rope_dim,
            c.head_dim
        );
    }
    if !c.rope_freqs.is_empty() && c.rope_freqs.len() != c.rope_dim / 2 {
        bail!(
            "`rope_freqs.weight` has {} divisors but `lfm3.rope.dimension_count` is {} — the table \
             carries one per half",
            c.rope_freqs.len(),
            c.rope_dim
        );
    }
    // The token table is a skipped array, so it is counted where it sits rather than
    // materialised. A table wider than the head would address rows the head does not have.
    let tokens = file
        .skipped("tokenizer.ggml.tokens")
        .map(|t| t.count())
        .ok_or_else(|| anyhow!("`tokenizer.ggml.tokens` is not a table in this file"))?;
    if tokens > vocab {
        bail!("the token table is {tokens} wide but the tied head `{table}` has {vocab} rows");
    }

    for (layer, kind) in c.kinds.iter().enumerate() {
        let p = format!("blk.{layer}");
        for norm in [
            "attn_norm",
            "ffn_norm",
            "post_attention_norm",
            "post_ffw_norm",
        ] {
            want_shape(file, &format!("{p}.{norm}.weight"), &[d])?;
        }
        want_shape(file, &format!("{p}.ffn_gate.weight"), &[d, c.ffn])?;
        want_shape(file, &format!("{p}.ffn_up.weight"), &[d, c.ffn])?;
        want_shape(file, &format!("{p}.ffn_down.weight"), &[c.ffn, d])?;
        match *kind {
            Lfm3Layer::Attention { kv_heads, .. } => {
                let kv = kv_heads * c.head_dim;
                for (t, width) in [
                    ("attn_q", d),
                    ("attn_k", kv),
                    ("attn_v", kv),
                    ("attn_output", d),
                ] {
                    want_shape(file, &format!("{p}.{t}.weight"), &[d, width])?;
                }
                want_shape(file, &format!("{p}.attn_q_norm.weight"), &[c.head_dim])?;
                want_shape(file, &format!("{p}.attn_k_norm.weight"), &[c.head_dim])?;
                want_shape(file, &format!("{p}.attn_gate.weight"), &[d, c.heads])?;
            }
            Lfm3Layer::ShortConv => {
                // The kernel first: it is what makes the layer a convolution, so a layer
                // declared one that carries none is named by it.
                want_shape(
                    file,
                    &format!("{p}.shortconv.conv.weight"),
                    &[c.conv_width, d],
                )?;
                want_shape(file, &format!("{p}.shortconv.in_proj.weight"), &[d, 3 * d])?;
                want_shape(file, &format!("{p}.shortconv.out_proj.weight"), &[d, d])?;
            }
        }
    }
    Ok(())
}

fn merge_clip(file: &GgufFile) -> ClipConfig {
    let take = |key: &str| -> Option<u32> { meta_u32(file, key) };
    let dim = take("clip.audio.embedding_length").unwrap_or(0) as usize;
    let heads = take("clip.audio.attention.head_count").unwrap_or(0) as usize;
    let gen_projection_dim = take("clip.gen.audio.projection_dim").map(|v| v as usize);
    let gen_layers = take("clip.gen.audio.block_count").map(|v| v as usize);
    let gen_heads = take("clip.gen.audio.attention.head_count").map(|v| v as usize);
    let gen_kv_heads = take("clip.gen.audio.attention.head_count_kv").map(|v| v as usize);
    let gen_ffn = take("clip.gen.audio.feed_forward_length").map(|v| v as usize);
    let gen_eps = meta_f32(file, "clip.gen.audio.attention.layer_norm_epsilon");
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

pub struct Pair {
    pub body: Arc<Model>,
    pub sound: Arc<Model>,
}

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

pub fn pair_files(role: Role) -> Option<(&'static str, &'static str)> {
    PAIRS
        .iter()
        .find(|(r, _, _)| *r == role)
        .map(|(_, body, sound)| (*body, *sound))
}

/// The generation family's one file: no projector, so it is not a pair.
pub const LFM3_MODEL: &str = "LFM3-1.7B-Q8_0.gguf";

impl Pair {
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

    pub fn open(body_path: impl AsRef<Path>, sound_path: impl AsRef<Path>) -> Result<Self> {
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

        let check = |expected: String, got: String| -> bool { expected == got };
        let fail = |what: &str, expected: &str, got: &str| -> Result<Self> {
            bail!(
                "pair `{}` + `{}`: {what} — expected {expected}, got {got}",
                body.path.display(),
                sound.path.display()
            )
        };

        let role_name = |m: &Model| {
            m.role
                .map_or_else(|| "no role".to_string(), |r| r.name().to_string())
        };
        let want_role = role_name(&body);
        let got_role = role_name(&sound);
        if !check(want_role.clone(), got_role.clone()) {
            return fail("roles agree", &want_role, &got_role);
        }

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

        let d = body.config().d.to_string();
        let proj = sound.clip().projection_dim.to_string();
        if !check(d.clone(), proj.clone()) {
            return fail("audio projector width == body d", &d, &proj);
        }

        if let Some(gen_proj) = sound.clip().gen_projection_dim {
            let gen_proj = gen_proj.to_string();
            if !check(d.clone(), gen_proj.clone()) {
                return fail("generative projector width == body d", &d, &gen_proj);
            }
            let talker = sound.code_proj_widths()?.0.to_string();
            if !check(d.clone(), talker.clone()) {
                return fail("code predictor input width == body d", &d, &talker);
            }
            let vocab = body.config().head.vocab().to_string();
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

    fn sound_plan(name: &str, ggml_shape: &[usize]) -> Plan {
        Plan::of(name.to_string(), ggml_shape.to_vec(), GgmlType::Q8_0, true)
            .expect("a Q8_0 tensor plans")
    }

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

    fn probe_model(path: &Path) -> Model {
        Model {
            path: path.to_path_buf(),
            file: GgufFile::from_path_mmap(path).expect("the probe file opens"),
            role: None,
            sound: false,
            config: None,
            clip: None,
            ced: None,
            lfm3: None,
            plans: Vec::new(),
            by_name: HashMap::new(),
            source: OnceLock::new(),
        }
    }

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

        let (second_start, second_n) = model.file_extent("second.weight").expect("an extent");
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

        #[cfg(unix)]
        {
            let err = probe_model(&path)
                .raw("wide.weight")
                .expect_err("a tensor past the end of the file");
            assert!(format!("{err:#}").contains("truncated"), "{err:#}");
        }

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
