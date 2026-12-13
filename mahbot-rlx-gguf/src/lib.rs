// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! GGUF (GGML Universal Format) v1/v2/v3 parser, dequantizer, quantization encoder
//! and file writer.
//!
//! A dtype outside the decoded set parses fine but errors on `dequant_f32`, so
//! callers know which key is unreadable; extending is a one-arm match.
//!
//! Endianness: little-endian assumed. The spec reserves a big-endian flag we don't
//! parse.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};

pub mod fv5_dequant;
pub mod g8_dequant;
pub mod i2s_dequant;
pub mod i8s_dequant;
#[cfg(test)]
mod invariants;
mod iq1_encode;
mod iq2_encode;
mod iq3_encode;
pub mod iq_dequant;
mod iq_encode_common;
pub mod iq_grids;
pub mod iq_quantize;
pub mod mx_dequant;
pub mod mx_quantize;
pub mod ptq1_dequant;
pub mod q1_dequant;
pub mod q2_dequant;
pub mod q4k_fast;
pub mod quantize;
mod scheme;
pub mod tq_dequant;
pub mod tq_quantize;
pub mod writer;
pub use quantize::quantize;
pub use scheme::quant_scheme;
pub use writer::{GgufWriter, TensorPayload};

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian
pub const DEFAULT_ALIGNMENT: u64 = 32;

// ── GGML tensor dtype codes ──
//
// Subset of upstream `ggml_type`. Codes are stable; adding new ones is append-only.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
// Variant names mirror upstream `ggml_type` spelling verbatim (`I2_S`, `I8_S`);
// keep them as-is.
#[allow(non_camel_case_types)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    I2_S = 36,
    I8_S = 37,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    // Fermion: FV5 = transformer linears, FV5B = int8 embed/lm_head.
    FV5 = 43,
    FV5B = 44,
    // Pestle: exact ternary, one bf16 scale per group of 8; `token_embd` /
    // `output` only.
    G8_0 = 143,
    // `PQ2_0` is the group-128 `Q2_0` codec at its own type id, so it decodes
    // through `q2_dequant` unchanged.
    PQ2_0 = 142,
    // On disk `PTQ1_0` is type **143 — the same id Pestle uses for `G8_0`** — so
    // this discriminant is synthetic and [`GgmlType::to_u32`] maps it back. Which
    // of the two a `143` means is decided per file by [`TypeDialect`]; never
    // widen this to a bare `143 =>` arm.
    PTQ1_0 = 1143,
}

/// Single source of truth for `GgmlType` ↔ canonical upstream name: defines
/// `name`, `from_name` and their `Display` / `FromStr` impls, so the print and
/// parse directions cannot drift apart.
///
/// `name`'s `match` is exhaustive, so a new variant fails to compile until it is
/// listed here.
macro_rules! define_ggml_type_names {
    ($(($variant:ident, $name:literal)),+ $(,)?) => {
        impl GgmlType {
            pub const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $name,)+
                }
            }

            /// Case-insensitive; `None` if unknown.
            pub fn from_name(s: &str) -> Option<Self> {
                let upper = s.to_ascii_uppercase();
                match upper.as_str() {
                    $($name => Some(Self::$variant),)+
                    _ => None,
                }
            }

        }

        impl std::fmt::Display for GgmlType {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.name())
            }
        }

        impl std::str::FromStr for GgmlType {
            type Err = String;
            fn from_str(s: &str) -> Result<Self, Self::Err> {
                Self::from_name(s).ok_or_else(|| {
                    format!("unknown GGUF dtype {s:?} — expected e.g. Q4_K, IQ2_XXS, TQ2_0")
                })
            }
        }
    };
}

define_ggml_type_names! {
    (F32, "F32"),
    (F16, "F16"),
    (Q4_0, "Q4_0"),
    (Q4_1, "Q4_1"),
    (Q5_0, "Q5_0"),
    (Q5_1, "Q5_1"),
    (Q8_0, "Q8_0"),
    (Q8_1, "Q8_1"),
    (Q2K, "Q2_K"),
    (Q3K, "Q3_K"),
    (Q4K, "Q4_K"),
    (Q5K, "Q5_K"),
    (Q6K, "Q6_K"),
    (Q8K, "Q8_K"),
    (IQ2XXS, "IQ2_XXS"),
    (IQ2XS, "IQ2_XS"),
    (IQ3XXS, "IQ3_XXS"),
    (IQ1S, "IQ1_S"),
    (IQ4NL, "IQ4_NL"),
    (IQ3S, "IQ3_S"),
    (IQ2S, "IQ2_S"),
    (IQ4XS, "IQ4_XS"),
    (I8, "I8"),
    (I16, "I16"),
    (I32, "I32"),
    (I64, "I64"),
    (F64, "F64"),
    (IQ1M, "IQ1_M"),
    (BF16, "BF16"),
    (TQ1_0, "TQ1_0"),
    (TQ2_0, "TQ2_0"),
    (I2_S, "I2_S"),
    (I8_S, "I8_S"),
    (MXFP4, "MXFP4"),
    (NVFP4, "NVFP4"),
    (Q1_0, "Q1_0"),
    (Q2_0, "Q2_0"),
    (FV5, "FV5"),
    (FV5B, "FV5B"),
    (G8_0, "G8_0"),
    (PQ2_0, "PQ2_0"),
    (PTQ1_0, "PTQ1_0"),
}

/// Which fork's private type-id assignments a GGUF file uses: two forks both
/// claimed **143**, Doses AI's `mortar.cpp` for [`GgmlType::G8_0`] and PrismML's
/// llama.cpp for [`GgmlType::PTQ1_0`], so the id alone cannot say which.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TypeDialect {
    /// Upstream ids plus Doses AI Pestle (`143` = `G8_0`).
    #[default]
    Default,
    /// PrismML llama.cpp (`142` = `PQ2_0`, `143` = `PTQ1_0`).
    Prism,
}

impl TypeDialect {
    /// PrismML records a rotated weight basis as `prism.hadamard.*` and its loader
    /// refuses files lacking the key; Pestle files never carry it.
    pub fn from_metadata<S: std::hash::BuildHasher>(
        metadata: &HashMap<String, MetaValue, S>,
    ) -> Self {
        if metadata.keys().any(|k| k.starts_with("prism.")) {
            Self::Prism
        } else {
            Self::Default
        }
    }
}

impl GgmlType {
    /// Not always `self as u32`: [`GgmlType::PTQ1_0`] carries a synthetic
    /// discriminant because its real id collides with [`GgmlType::G8_0`].
    pub fn to_u32(self) -> u32 {
        match self {
            Self::PTQ1_0 => 143,
            other => other as u32,
        }
    }

    pub fn from_u32_dialect(v: u32, dialect: TypeDialect) -> Result<Self> {
        if dialect == TypeDialect::Prism {
            match v {
                142 => return Ok(Self::PQ2_0),
                143 => return Ok(Self::PTQ1_0),
                _ => {}
            }
        }
        Self::from_u32(v)
    }

    pub fn from_u32(v: u32) -> Result<Self> {
        Ok(match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::IQ2XXS,
            17 => Self::IQ2XS,
            18 => Self::IQ3XXS,
            19 => Self::IQ1S,
            20 => Self::IQ4NL,
            21 => Self::IQ3S,
            22 => Self::IQ2S,
            23 => Self::IQ4XS,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::IQ1M,
            30 => Self::BF16,
            34 => Self::TQ1_0,
            35 => Self::TQ2_0,
            36 => Self::I2_S,
            37 => Self::I8_S,
            39 => Self::MXFP4,
            40 => Self::NVFP4,
            41 => Self::Q1_0,
            42 => Self::Q2_0,
            43 => Self::FV5,
            44 => Self::FV5B,
            143 => Self::G8_0,
            other => bail!("unknown ggml type {other}"),
        })
    }
}

// ── Metadata value ──

#[derive(Debug, Clone)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<MetaValue>),
}

impl MetaValue {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U32(v) => Some(*v),
            Self::I32(v) if *v >= 0 => Some(*v as u32),
            Self::U64(v) if *v <= u32::MAX as u64 => Some(*v as u32),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U32(v) => Some(*v as u64),
            Self::U64(v) => Some(*v),
            Self::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }
    /// First element of an Array as `u32`, and a scalar as itself: GGUF writers
    /// encode some fields per-layer and others as one scalar.
    pub fn as_first_u32(&self) -> Option<u32> {
        match self {
            Self::Array(items) => items.first().and_then(MetaValue::as_u32),
            other => other.as_u32(),
        }
    }
    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }
}

// ── Parsed file ──

#[derive(Debug, Clone)]
pub struct GgufTensor {
    pub name: String,
    pub shape: Vec<usize>, // GGML order (innermost first); kept verbatim.
    pub dtype: GgmlType,
    /// Relative to the data segment (`data_start`), not to the start of the file.
    pub offset: u64,
}

impl GgufTensor {
    pub fn n_elements(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Tensor-data segment backing: an owned `Vec` (default) or an `mmap` of the file,
/// so the packed bytes never become resident RSS. Both deref to the
/// offset-relative data bytes.
enum GgufData {
    Owned(Vec<u8>),
    /// `map` covers the whole file; `start` is the data segment's byte offset, so
    /// the deref yields the same offset-relative slice as `Owned`.
    Mmap {
        map: memmap2::Mmap,
        start: usize,
    },
}

impl std::ops::Deref for GgufData {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            GgufData::Owned(v) => v.as_slice(),
            GgufData::Mmap { map, start } => &map[*start..],
        }
    }
}

/// A metadata array a deferring open ([`GgufFile::from_path_mmap_skipping`])
/// left in the file: where its payload sits and how it is laid out.
struct SkippedSpan {
    ty: u32,
    count: u64,
    offset: u64,
    len: u64,
}

#[derive(Clone, Copy)]
pub struct Skipped<'a> {
    key: &'a str,
    bytes: &'a [u8],
    ty: u32,
    count: u64,
    version: u32,
}

impl<'a> Skipped<'a> {
    pub fn count(self) -> usize {
        self.count as usize
    }

    /// The most text a `String` array's payload can hold: its bytes less one
    /// length prefix per element. Only meaningful for a string table.
    pub fn text_len(self) -> usize {
        self.bytes
            .len()
            .saturating_sub(len_width(self.version) * self.count as usize)
    }

    /// The slices borrow the mapping. An array of another element type is refused
    /// up front as [`MetaValue::as_str`] refuses it on a materialised array — so
    /// a zero-element array of the wrong type is an error, not an empty walk.
    pub fn strings(self) -> Result<impl Iterator<Item = Result<&'a str>> + 'a> {
        if self.ty != TYPE_STRING {
            bail!("`{}`: element type {} is not a string", self.key, self.ty);
        }
        let version = self.version;
        Ok(self.walk(move |bytes, at| string_at(bytes, at, version)))
    }

    /// Read as [`MetaValue::as_u32`] reads one: a negative or an oversized element
    /// is refused rather than truncated, and so is another element type.
    pub fn u32s(self) -> Result<impl Iterator<Item = Result<u32>> + 'a> {
        let ty = self.ty;
        let (width, read) = int_reader(ty)
            .ok_or_else(|| anyhow!("`{}`: element type {ty} is not a u32", self.key))?;
        Ok(self.walk(move |bytes, at| int_at(bytes, at, width, read)))
    }

    fn walk<T>(
        self,
        mut element: impl FnMut(&'a [u8], &mut usize) -> Result<T> + 'a,
    ) -> impl Iterator<Item = Result<T>> + 'a {
        let (bytes, key, mut at, mut left) = (self.bytes, self.key, 0usize, self.count);
        std::iter::from_fn(move || {
            if left == 0 {
                return None;
            }
            left -= 1;
            Some(element(bytes, &mut at).with_context(|| format!("`{key}`")))
        })
    }
}

pub struct GgufFile {
    pub version: u32,
    pub alignment: u64,
    pub metadata: HashMap<String, MetaValue>,
    pub tensors: HashMap<String, GgufTensor>,
    skipped: HashMap<String, SkippedSpan>,
    /// Tensor-data segment (`data_start` to EOF), owned or mmap-backed.
    data: GgufData,
    /// Byte offset of the data segment within the file (for the mmap path).
    data_offset: u64,
    /// Kept so tensors can be re-read with `pread` instead of borrowed from the
    /// mapping. See [`Self::read_tensor_bytes_into`].
    src_path: Option<std::path::PathBuf>,
    /// One shared read-only descriptor: `pread` needs no per-call seek state.
    src_file: std::sync::OnceLock<File>,
}

impl GgufFile {
    /// Hint to the kernel that the mapped tensor data is no longer needed; call it
    /// only once the bytes have been uploaded.
    ///
    /// **Linux only in practice**: on macOS `MADV_DONTNEED`, `MADV_FREE` and
    /// `msync(MS_INVALIDATE)` are all no-ops for file mappings, and only `munmap`
    /// frees the pages — do not read this call as making macOS RSS go down.
    /// No-op for the owned-buffer backing and on platforms without `madvise`.
    pub fn release_mapped_pages(&self) {
        #[cfg(unix)]
        if let GgufData::Mmap { map, .. } = &self.data {
            if map.is_empty() {
                return;
            }
            unsafe {
                libc::madvise(
                    map.as_ptr() as *mut libc::c_void,
                    map.len(),
                    libc::MADV_DONTNEED,
                );
            }
        }
    }

    /// A [`GgufTensor::offset`] is relative to this, so `data_offset() + t.offset`
    /// is the absolute file position a reader can `pread` from.
    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }

    pub fn src_path(&self) -> Option<&Path> {
        self.src_path.as_deref()
    }

    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        Self::from_reader(&mut f)
    }

    /// An empty file (no metadata, no tensors): a placeholder for runtimes that
    /// carry their weights out-of-band.
    pub fn empty() -> Self {
        Self {
            src_path: None,
            src_file: std::sync::OnceLock::new(),
            version: 3,
            alignment: 32,
            metadata: HashMap::new(),
            skipped: HashMap::new(),
            tensors: HashMap::new(),
            data: GgufData::Owned(Vec::new()),
            data_offset: 0,
        }
    }

    /// Merge a multi-part GGUF split (`split.count` > 1) into one in-memory file.
    pub fn from_split_paths(paths: &[impl AsRef<Path>]) -> Result<Self> {
        if paths.is_empty() {
            bail!("from_split_paths: empty path list");
        }
        if paths.len() == 1 {
            return Self::from_path(paths[0].as_ref());
        }
        let mut parts: Vec<Self> = paths
            .iter()
            .map(|p| Self::from_path(p.as_ref()))
            .collect::<Result<_>>()?;
        let mut merged = parts.remove(0);
        // Splits merge into one owned buffer (the mmap path is single-file).
        let mut merged_bytes: Vec<u8> = merged.data.to_vec();
        for part in parts {
            let base = merged_bytes.len() as u64;
            for (name, mut t) in part.tensors {
                t.offset = t.offset.saturating_add(base);
                if merged.tensors.insert(name, t).is_some() {
                    bail!("from_split_paths: duplicate tensor name in split merge");
                }
            }
            merged_bytes.extend_from_slice(&part.data);
        }
        merged.data = GgufData::Owned(merged_bytes);
        merged
            .metadata
            .insert("split.count".into(), MetaValue::U32(1));
        merged.metadata.remove("split.no");
        Ok(merged)
    }

    pub fn from_reader<R: Read + Seek>(r: &mut R) -> Result<Self> {
        Self::from_reader_inner(r, true, &[])
    }

    /// Parse only the header and skip the tensor-data slurp: the returned file has
    /// an empty `data` segment, so `dequant_f32` / `tensor_bytes` error while
    /// metadata and tensor shapes/dtypes are fully populated.
    pub fn header_from_path<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        Self::header_from_reader(&mut f)
    }

    /// Header-only parse from any [`Read`] + [`Seek`]. Does not read tensor data.
    pub fn header_from_reader<R: Read + Seek>(r: &mut R) -> Result<Self> {
        Self::from_reader_inner(r, false, &[])
    }

    /// Parse a whole GGUF already in memory, keeping `bytes` as the data segment:
    /// the header is cut off the front of the same allocation rather than copied.
    pub fn from_bytes(mut bytes: Vec<u8>) -> Result<Self> {
        let mut file = Self::header_from_bytes(&bytes)?;
        let start = usize::try_from(file.data_offset)
            .map_err(|_| anyhow!("GGUF data offset past usize"))?;
        if start > bytes.len() {
            bail!(
                "GGUF data offset {start} past the end ({} bytes)",
                bytes.len()
            );
        }
        bytes.drain(..start);
        file.data = GgufData::Owned(bytes);
        Ok(file)
    }

    /// Header-only parse from an in-memory GGUF **prefix**; an error if `bytes`
    /// ends mid-header — grow the Range window and retry.
    pub fn header_from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut cur = std::io::Cursor::new(bytes);
        Self::header_from_reader(&mut cur)
    }

    fn from_reader_inner<R: Read + Seek>(
        inner: &mut R,
        read_data: bool,
        skip: &[&str],
    ) -> Result<Self> {
        // The header is read one scalar at a time, so an unbuffered `File` would pay
        // a syscall per scalar.
        let r = &mut BufReader::new(inner);

        let magic = read_u32(r)?;
        if magic != GGUF_MAGIC {
            bail!("not a GGUF file (magic {magic:#x})");
        }
        let version = read_u32(r)?;
        if !(1..=3).contains(&version) {
            bail!("unsupported GGUF version {version}");
        }

        // v1 used u32 counts; v2/v3 use u64, same field order.
        let (tensor_count, kv_count) = (read_len(r, version)?, read_len(r, version)?);

        // Through `mahbot_rlx_ir::env` so `RLX_GGUF_TRACE` answers via the same
        // override shim as every other `RLX_*` read.
        let trace = mahbot_rlx_ir::env::var("RLX_GGUF_TRACE").is_some();
        // `kv_count` is untrusted: cap the pre-allocation hint so a 20-byte hostile
        // file cannot trigger a multi-GB up-front alloc. The read loop is
        // self-bounding — it EOFs on a truncated file long before the cap.
        let mut metadata = HashMap::with_capacity((kv_count as usize).min(1 << 16));
        // Values the caller asked to leave in the file, with where each one sits.
        let mut skipped: HashMap<String, SkippedSpan> = HashMap::new();
        for i in 0..kv_count {
            let pos_before = r.stream_position()?;
            let key = read_string(r, version)?;
            let pos_after_key = r.stream_position()?;
            let ty = read_u32(r)?;
            if ty == TYPE_ARRAY && skip.contains(&key.as_str()) {
                let span = skip_array(r, version).with_context(|| format!("`{key}`"))?;
                if trace {
                    eprintln!(
                        "[mahbot-rlx-gguf trace] kv[{i}] pos={pos_before} key={:?} key_end={pos_after_key} val_end={} val=Skipped({} elements)",
                        key,
                        r.stream_position()?,
                        span.count,
                    );
                }
                skipped.insert(key, span);
                continue;
            }
            let value = read_value_of(r, ty, version)?;
            let pos_after_val = r.stream_position()?;
            if trace {
                eprintln!(
                    "[mahbot-rlx-gguf trace] kv[{i}] pos={pos_before} key={:?} key_end={pos_after_key} val_end={pos_after_val} val={}",
                    key,
                    value_tag(&value),
                );
            }
            let prev = metadata.insert(key.clone(), value);
            if trace && prev.is_some() {
                eprintln!(
                    "[mahbot-rlx-gguf trace]   ^ COLLISION: overwrote previous value for `{key}`"
                );
            }
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(MetaValue::as_u64)
            .unwrap_or(DEFAULT_ALIGNMENT);

        // Must be decided before the tensor loop: 142/143 resolve per dialect.
        let dialect = TypeDialect::from_metadata(&metadata);

        // Same untrusted-count hardening as above.
        let mut tensors = HashMap::with_capacity((tensor_count as usize).min(1 << 16));
        for _ in 0..tensor_count {
            let name = read_string(r, version)?;
            let n_dims = read_u32(r)?;
            // Untrusted count → clamp the alloc hint; real tensors have a tiny rank.
            let mut shape = Vec::with_capacity((n_dims as usize).min(1 << 16));
            for _ in 0..n_dims {
                shape.push(read_len(r, version)? as usize);
            }
            let dtype_raw = read_u32(r)?;
            let dtype = GgmlType::from_u32_dialect(dtype_raw, dialect)
                .with_context(|| format!("tensor {name}: dtype"))?;
            let offset = read_u64(r)?;
            tensors.insert(
                name.clone(),
                GgufTensor {
                    name,
                    shape,
                    dtype,
                    offset,
                },
            );
        }

        // The data segment starts at the next `alignment` boundary; its offset is
        // computed unconditionally so the mmap path can reuse a header-only parse.
        let pos = r.stream_position()?;
        let pad = (alignment - (pos % alignment)) % alignment;
        let data_offset = pos + pad;
        let mut data = Vec::new();
        if read_data {
            r.seek(SeekFrom::Current(pad as i64))?;
            r.read_to_end(&mut data)?;
        } else {
            // Hand a header-only caller its reader back at the header end: the buffer
            // above has read ahead, and dropping it would leave the caller past that.
            r.seek(SeekFrom::Start(pos))?;
        }

        Ok(Self {
            src_path: None,
            src_file: std::sync::OnceLock::new(),
            version,
            alignment,
            metadata,
            skipped,
            tensors,
            data: GgufData::Owned(data),
            data_offset,
        })
    }

    /// Parse the header and `mmap` the file's data segment instead of slurping it
    /// into RSS; `tensor_bytes` / `dequant_f32` work unchanged.
    pub fn from_path_mmap<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::from_path_mmap_skipping(path, &[])
    }

    /// [`Self::from_path_mmap`], leaving the metadata arrays named in `skip`
    /// **in the file** instead of materialising them: the parse still walks every
    /// element's bytes, so a length the file cannot back is refused exactly as a
    /// materialised array refuses it, but nothing is allocated — the bytes are read
    /// back through [`Self::skipped`] from the mapping.
    ///
    /// A vocabulary is the case this exists for: a body file's token, merge and
    /// token-type tables are tens of megabytes that every open would otherwise pay.
    pub fn from_path_mmap_skipping<P: AsRef<Path>>(path: P, skip: &[&str]) -> Result<Self> {
        let path = path.as_ref();
        let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut gf = {
            let mut r = &f;
            Self::from_reader_inner(&mut r, false, skip)?
        };
        // SAFETY: read-only mmap of a file we hold open; callers get immutable
        // `&[u8]` slices. Concurrent external truncation is UB, as with every
        // mmap-based loader.
        let map =
            unsafe { memmap2::Mmap::map(&f).with_context(|| format!("mmap {}", path.display()))? };
        if (gf.data_offset as usize) > map.len() {
            bail!(
                "GGUF data offset {} past mapped length {}",
                gf.data_offset,
                map.len()
            );
        }
        gf.data = GgufData::Mmap {
            map,
            start: gf.data_offset as usize,
        };
        gf.src_path = Some(path.to_path_buf());
        Ok(gf)
    }

    /// A metadata array a [`Self::from_path_mmap_skipping`] open left in the file.
    /// `None` for a key that was materialised or absent, and for any other backing.
    pub fn skipped(&self, key: &str) -> Option<Skipped<'_>> {
        let (key, span) = self.skipped.get_key_value(key)?;
        let GgufData::Mmap { map, .. } = &self.data else {
            return None;
        };
        let start = usize::try_from(span.offset).ok()?;
        let end = start.checked_add(usize::try_from(span.len).ok()?)?;
        Some(Skipped {
            key,
            bytes: map.get(start..end)?,
            ty: span.ty,
            count: span.count,
            version: self.version,
        })
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(|s| s.as_str())
    }

    pub fn get(&self, name: &str) -> Option<&GgufTensor> {
        self.tensors.get(name)
    }

    /// Shape is verbatim from the file (GGML's innermost-first order); reordering is
    /// the caller's job since conventions vary by model family.
    pub fn dequant_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("tensor not found: {name}"))?;
        let n = t.n_elements();
        let bytes = self.tensor_bytes(t)?;
        let data = dequant_typed(t.dtype, bytes, n, name)?;
        Ok((data, t.shape.clone()))
    }

    /// Slice the raw tensor bytes out of the data segment.
    ///
    /// Reads one tensor into `buf` with `pread`, bypassing the mmap: borrowing from
    /// the mapping makes every page resident, and on macOS that memory cannot be
    /// handed back. Returns `false` when the file was not opened via
    /// [`Self::from_path_mmap`] (the owned backing already holds the bytes).
    pub fn read_tensor_bytes_into(&self, t: &GgufTensor, buf: &mut Vec<u8>) -> Result<bool> {
        let Some(f) = self.src_handle()? else {
            return Ok(false);
        };
        let n = t.n_elements();
        let nbytes = bytes_for(t.dtype, n)
            .ok_or_else(|| anyhow!("element count {n} not aligned to block for {:?}", t.dtype))?;
        let off = self
            .data_offset
            .checked_add(t.offset)
            .ok_or_else(|| anyhow!("tensor {} file offset overflow", t.name))?;
        // No `buf.clear()`: `Vec::resize` only initializes the elements it *adds*, so
        // clearing first would memset the whole checkpoint; resizing from the previous
        // length zeroes only the growth delta.
        buf.resize(nbytes, 0);
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            f.read_exact_at(buf, off)
                .with_context(|| format!("pread tensor {} at {off}", t.name))?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut fh = f.try_clone()?;
            fh.seek(SeekFrom::Start(off))?;
            fh.read_exact(buf)?;
        }
        Ok(true)
    }

    /// The read-only handle [`Self::read_tensor_bytes_into`] reads through, or `None`
    /// for an owned backing. A cached descriptor keeps reading the inode it opened,
    /// so a checkpoint replaced under a loaded model behaves the same on both routes.
    pub fn src_handle(&self) -> Result<Option<&File>> {
        let Some(path) = self.src_path.as_ref() else {
            return Ok(None);
        };
        if let Some(f) = self.src_file.get() {
            return Ok(Some(f));
        }
        let f = File::open(path).with_context(|| format!("reopening {}", path.display()))?;
        // Racing initializers are fine: both handles are read-only on the same path.
        let _ = self.src_file.set(f);
        Ok(Some(self.src_file.get().expect("src_file just set")))
    }

    /// Drop every tensor `keep` rejects and compact the data segment to the rest,
    /// owned afterwards whatever backed it before, with offsets aligned to
    /// [`Self::alignment`]. Metadata is untouched.
    pub fn retain(&mut self, mut keep: impl FnMut(&str) -> bool) -> Result<()> {
        self.retain_map(|name| keep(name).then(|| name.to_string()))
    }

    /// [`Self::retain`] that can also rename what it keeps: `map` returns the new
    /// name, or `None` to drop it. Two tensors mapped to one name is an error.
    pub fn retain_map(&mut self, mut map: impl FnMut(&str) -> Option<String>) -> Result<()> {
        let align = (self.alignment as usize).max(1);
        // Every tensor kept: a rename, done in place, so the data is not held twice.
        let renamed: Vec<Option<String>> = self.tensors.values().map(|t| map(&t.name)).collect();
        if renamed.iter().all(Option::is_some) {
            let n = self.tensors.len();
            let tensors = std::mem::take(&mut self.tensors);
            self.tensors = tensors
                .into_values()
                .zip(renamed)
                .map(|(mut t, name)| {
                    t.name = name.expect("checked above");
                    (t.name.clone(), t)
                })
                .collect();
            if self.tensors.len() != n {
                bail!("retain_map: two tensors were given the same name");
            }
            return Ok(());
        }
        // Same iteration order as `renamed`.
        let mut kept: Vec<GgufTensor> = self
            .tensors
            .values()
            .zip(renamed)
            .filter_map(|(t, name)| {
                name.map(|name| {
                    let mut t = t.clone();
                    t.name = name;
                    t
                })
            })
            .collect();
        kept.sort_by_key(|t| t.offset);
        let mut data = Vec::new();
        for t in &mut kept {
            let bytes = self.tensor_bytes(t)?;
            data.resize(data.len().div_ceil(align) * align, 0);
            let off = data.len();
            data.extend_from_slice(bytes);
            t.offset = off as u64;
        }
        let n = kept.len();
        self.tensors = kept.into_iter().map(|t| (t.name.clone(), t)).collect();
        if self.tensors.len() != n {
            bail!("retain_map: two tensors were given the same name");
        }
        self.data = GgufData::Owned(data);
        self.src_path = None;
        Ok(())
    }

    /// Absolute byte ranges of the file holding the tensors `keep` accepts, in file
    /// order, neighbours less than `merge_gap` bytes apart merged into one. With
    /// [`Self::header_from_bytes`] and [`Self::with_tensor_chunks`] a process can
    /// fetch only the tensors it runs (HTTP `Range`).
    pub fn tensor_ranges(
        &self,
        mut keep: impl FnMut(&str) -> bool,
        merge_gap: u64,
    ) -> Result<Vec<std::ops::Range<u64>>> {
        let mut spans: Vec<std::ops::Range<u64>> = Vec::new();
        for t in self.tensors.values().filter(|t| keep(&t.name)) {
            let len = bytes_for(t.dtype, t.n_elements())
                .ok_or_else(|| anyhow!("tensor {}: size not block-aligned", t.name))?;
            let start = self.data_offset + t.offset;
            spans.push(start..start + len as u64);
        }
        spans.sort_by_key(|r| r.start);
        let mut merged: Vec<std::ops::Range<u64>> = Vec::with_capacity(spans.len());
        for r in spans {
            match merged.last_mut() {
                Some(last) if r.start <= last.end.saturating_add(merge_gap) => {
                    last.end = last.end.max(r.end);
                }
                _ => merged.push(r),
            }
        }
        Ok(merged)
    }

    /// Give a header-only file ([`Self::header_from_bytes`]) the data of the tensors
    /// `keep` accepts, out of `chunks` of `(absolute file offset, bytes)` covering
    /// every such tensor. Every other tensor is dropped and the data compacted, as
    /// [`Self::retain`] does.
    pub fn with_tensor_chunks(
        mut self,
        mut keep: impl FnMut(&str) -> bool,
        chunks: &[(u64, Vec<u8>)],
    ) -> Result<Self> {
        let align = (self.alignment as usize).max(1);
        let mut kept: Vec<GgufTensor> = self
            .tensors
            .values()
            .filter(|t| keep(&t.name))
            .cloned()
            .collect();
        kept.sort_by_key(|t| t.offset);
        let mut data = Vec::new();
        for t in &mut kept {
            let len = bytes_for(t.dtype, t.n_elements())
                .ok_or_else(|| anyhow!("tensor {}: size not block-aligned", t.name))?;
            let start = self.data_offset + t.offset;
            let (base, bytes) = chunks
                .iter()
                .find(|(off, b)| *off <= start && start + len as u64 <= off + b.len() as u64)
                .ok_or_else(|| anyhow!("tensor {}: no chunk covers its bytes", t.name))?;
            let from = (start - base) as usize;
            data.resize(data.len().div_ceil(align) * align, 0);
            t.offset = data.len() as u64;
            data.extend_from_slice(&bytes[from..from + len]);
        }
        self.tensors = kept.into_iter().map(|t| (t.name.clone(), t)).collect();
        self.data = GgufData::Owned(data);
        self.src_path = None;
        Ok(self)
    }

    /// Start assembling, piece by piece, a file holding only the tensors `keep`
    /// accepts. The compact data segment is allocated once and each downloaded
    /// piece is copied in as it arrives ([`PartialGguf::feed`]), so the peak is the
    /// kept tensors plus one piece. `self` is a header-only file
    /// ([`Self::header_from_bytes`]).
    pub fn begin_partial(mut self, mut keep: impl FnMut(&str) -> bool) -> Result<PartialGguf> {
        let align = (self.alignment as usize).max(1);
        let mut kept: Vec<GgufTensor> = self
            .tensors
            .values()
            .filter(|t| keep(&t.name))
            .cloned()
            .collect();
        kept.sort_by_key(|t| t.offset);
        let mut plan = Vec::with_capacity(kept.len());
        let mut size = 0usize;
        for t in &mut kept {
            let len = bytes_for(t.dtype, t.n_elements())
                .ok_or_else(|| anyhow!("tensor {}: size not block-aligned", t.name))?;
            size = size.div_ceil(align) * align;
            plan.push((self.data_offset + t.offset, len, size));
            t.offset = size as u64;
            size += len;
        }
        self.tensors = kept.into_iter().map(|t| (t.name.clone(), t)).collect();
        self.data = GgufData::Owned(Vec::new());
        self.src_path = None;
        let filled = vec![0usize; plan.len()];
        Ok(PartialGguf {
            file: self,
            data: vec![0u8; size],
            plan,
            filled,
        })
    }

    pub fn tensor_bytes(&self, t: &GgufTensor) -> Result<&[u8]> {
        let n = t.n_elements();
        let nbytes = bytes_for(t.dtype, n)
            .ok_or_else(|| anyhow!("element count {n} not aligned to block for {:?}", t.dtype))?;
        let start = t.offset as usize;
        let end = start
            .checked_add(nbytes)
            .ok_or_else(|| anyhow!("tensor {} byte range overflow", t.name))?;
        if end > self.data.len() {
            bail!(
                "tensor {} extends past data segment ({end} > {})",
                t.name,
                self.data.len()
            );
        }
        Ok(&self.data[start..end])
    }
}

// ── byte-count helpers ──

pub const QK8_0: usize = 32;
pub const QK4_0: usize = 32;
const QK4_1: usize = 32;
const QK5_0: usize = 32;
const QK5_1: usize = 32;
/// Super-block size shared by every K-quant format (llama.cpp's `ggml-quants.h`);
/// `Q{4,5,6,8}_K` element counts must be divisible by it.
pub const QK_K: usize = 256;
/// The packed scales+mins region of `block_q4_K` / `block_q5_K`: 8 sub-blocks ×
/// 12 bits (6 bits scale + 6 bits min) = 96 bits.
pub const K_SCALE_SIZE: usize = 12;

/// Split out of [`GgufFile::dequant_f32`] so a caller can decode a SLICE — one
/// embedding row out of a packed table — without materializing the whole tensor.
/// `label` only appears in error messages.
pub fn dequant_typed(dtype: GgmlType, bytes: &[u8], n: usize, label: &str) -> Result<Vec<f32>> {
    let name = label;
    let data = match dtype {
        GgmlType::F32 => dequant_f32_raw(bytes, n)?,
        GgmlType::F16 => dequant_f16(bytes, n)?,
        GgmlType::BF16 => dequant_bf16(bytes, n)?,
        GgmlType::Q8_0 => dequant_q8_0(bytes, n)?,
        GgmlType::Q4_0 => dequant_q4_0(bytes, n)?,
        GgmlType::Q4_1 => dequant_q4_1(bytes, n)?,
        GgmlType::Q5_0 => dequant_q5_0(bytes, n)?,
        GgmlType::Q5_1 => dequant_q5_1(bytes, n)?,
        GgmlType::Q4K => dequant_q4_k(bytes, n)?,
        GgmlType::Q5K => dequant_q5_k(bytes, n)?,
        GgmlType::Q6K => dequant_q6_k(bytes, n)?,
        GgmlType::Q8K => dequant_q8_k(bytes, n)?,
        GgmlType::Q2K => dequant_q2_k(bytes, n)?,
        GgmlType::Q3K => dequant_q3_k(bytes, n)?,
        GgmlType::TQ1_0 => tq_dequant::dequant_tq1_0(bytes, n)?,
        GgmlType::TQ2_0 => tq_dequant::dequant_tq2_0(bytes, n)?,
        GgmlType::I2_S => i2s_dequant::dequant_i2_s(bytes, n)?,
        GgmlType::I8_S => i8s_dequant::dequant_i8_s(bytes, n)?,
        GgmlType::MXFP4 => mx_dequant::dequant_mxfp4(bytes, n)?,
        GgmlType::NVFP4 => mx_dequant::dequant_nvfp4(bytes, n)?,
        GgmlType::IQ4NL => iq_dequant::dequant_iq4_nl(bytes, n)?,
        GgmlType::IQ4XS => iq_dequant::dequant_iq4_xs(bytes, n)?,
        GgmlType::IQ2XXS => iq_dequant::dequant_iq2_xxs(bytes, n)?,
        GgmlType::IQ2XS => iq_dequant::dequant_iq2_xs(bytes, n)?,
        GgmlType::IQ2S => iq_dequant::dequant_iq2_s(bytes, n)?,
        GgmlType::IQ3XXS => iq_dequant::dequant_iq3_xxs(bytes, n)?,
        GgmlType::IQ3S => iq_dequant::dequant_iq3_s(bytes, n)?,
        GgmlType::IQ1S => iq_dequant::dequant_iq1_s(bytes, n)?,
        GgmlType::IQ1M => iq_dequant::dequant_iq1_m(bytes, n)?,
        GgmlType::Q1_0 => q1_dequant::dequant_q1_0(bytes, n)?,
        GgmlType::Q2_0 => q2_dequant::dequant_q2_0(bytes, n)?,
        GgmlType::FV5 => fv5_dequant::dequant_fv5(bytes, n)?,
        GgmlType::FV5B => fv5_dequant::dequant_fv5b(bytes, n)?,
        GgmlType::G8_0 => g8_dequant::dequant_g8_0(bytes, n)?,
        GgmlType::PQ2_0 => q2_dequant::dequant_q2_0(bytes, n)?,
        GgmlType::PTQ1_0 => ptq1_dequant::dequant_ptq1_0(bytes, n)?,
        GgmlType::I8 => {
            if bytes.len() != n {
                bail!("I8 tensor {name}: expected {n} bytes, got {}", bytes.len());
            }
            bytes.iter().map(|&b| b as i8 as f32).collect()
        }
        GgmlType::I16 => {
            if bytes.len() != n * 2 {
                bail!("I16 tensor {name}: bad byte length {}", bytes.len());
            }
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32)
                .collect()
        }
        GgmlType::I32 => {
            if bytes.len() != n * 4 {
                bail!("I32 tensor {name}: bad byte length {}", bytes.len());
            }
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)
                .collect()
        }
        other => bail!("dequant for {other:?} not implemented yet (tensor {name})"),
    };
    Ok(data)
}

pub fn bytes_for_public(dtype: GgmlType, n: usize) -> Option<usize> {
    bytes_for(dtype, n)
}

fn bytes_for(dtype: GgmlType, n: usize) -> Option<usize> {
    let blk = |qk: usize, blk_bytes: usize| -> Option<usize> {
        if !n.is_multiple_of(qk) {
            return None;
        }
        Some((n / qk) * blk_bytes)
    };
    match dtype {
        GgmlType::F32 => Some(n * 4),
        GgmlType::F16 | GgmlType::BF16 => Some(n * 2),
        GgmlType::Q8_0 => blk(QK8_0, 2 + QK8_0), // f16 d + 32×i8
        GgmlType::Q4_0 => blk(QK4_0, 2 + QK4_0 / 2), // f16 d + 16×u8
        GgmlType::Q4_1 => blk(QK4_1, 2 + 2 + QK4_1 / 2), // f16 d + f16 m + 16×u8
        GgmlType::Q5_0 => blk(QK5_0, 2 + 4 + QK5_0 / 2), // f16 d + u32 qh + 16×u8
        GgmlType::Q5_1 => blk(QK5_1, 2 + 2 + 4 + QK5_1 / 2), // f16 d + f16 m + u32 qh + 16×u8
        GgmlType::Q4K => blk(QK_K, 2 + 2 + K_SCALE_SIZE + QK_K / 2), // d + dmin + 12 scales + 128 quant
        GgmlType::Q5K => blk(QK_K, 2 + 2 + K_SCALE_SIZE + QK_K / 8 + QK_K / 2), // + 32 high bits
        GgmlType::Q6K => blk(QK_K, QK_K / 2 + QK_K / 4 + QK_K / 16 + 2), // ql + qh + scales(i8) + d
        GgmlType::Q8K => blk(QK_K, 4 + QK_K + (QK_K / 16) * 2), // f32 d + 256 i8 + 16 i16 bsums
        GgmlType::Q2K => blk(QK_K, 2 + 2 + QK_K / 16 + QK_K / 4), // d + dmin + 16 scales + 64 qs
        GgmlType::Q3K => blk(QK_K, 2 + K_SCALE_SIZE + QK_K / 8 + QK_K / 4), // d + 12 scales + 32 hmask + 64 qs
        GgmlType::TQ1_0 => tq_dequant::tq1_0_bytes(n),
        GgmlType::TQ2_0 => tq_dequant::tq2_0_bytes(n),
        GgmlType::I2_S => i2s_dequant::i2_s_bytes(n),
        GgmlType::I8_S => i8s_dequant::i8_s_bytes(n),
        GgmlType::MXFP4 => mx_dequant::mxfp4_bytes(n),
        GgmlType::NVFP4 => mx_dequant::nvfp4_bytes(n),
        GgmlType::IQ4NL => iq_dequant::iq4_nl_bytes(n),
        GgmlType::IQ4XS => iq_dequant::iq4_xs_bytes(n),
        GgmlType::IQ2XXS => iq_dequant::iq2_xxs_bytes(n),
        GgmlType::IQ2XS => iq_dequant::iq2_xs_bytes(n),
        GgmlType::IQ2S => iq_dequant::iq2_s_bytes(n),
        GgmlType::IQ3XXS => iq_dequant::iq3_xxs_bytes(n),
        GgmlType::IQ3S => iq_dequant::iq3_s_bytes(n),
        GgmlType::IQ1S => iq_dequant::iq1_s_bytes(n),
        GgmlType::IQ1M => iq_dequant::iq1_m_bytes(n),
        GgmlType::Q1_0 => q1_dequant::q1_0_bytes(n),
        GgmlType::Q2_0 => q2_dequant::q2_0_bytes(n),
        GgmlType::FV5 => fv5_dequant::fv5_bytes(n),
        GgmlType::FV5B => fv5_dequant::fv5b_bytes(n),
        GgmlType::G8_0 => g8_dequant::g8_0_bytes(n),
        GgmlType::PQ2_0 => q2_dequant::q2_0_bytes(n),
        GgmlType::PTQ1_0 => ptq1_dequant::ptq1_0_bytes(n),
        GgmlType::I8 => Some(n),
        GgmlType::I16 => Some(n * 2),
        GgmlType::I32 => Some(n * 4),
        GgmlType::I64 => Some(n * 8),
        GgmlType::F64 => Some(n * 8),
        // Not yet supported: `dequant_f32` rejects these too, and `tensor_bytes`
        // returns None to stay consistent.
        _ => None,
    }
}

// ── reader helpers ──

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_i8<R: Read>(r: &mut R) -> Result<i8> {
    Ok(read_u8(r)? as i8)
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_i16<R: Read>(r: &mut R) -> Result<i16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(i16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32<R: Read>(r: &mut R) -> Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_i64<R: Read>(r: &mut R) -> Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f64<R: Read>(r: &mut R) -> Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn read_bool<R: Read>(r: &mut R) -> Result<bool> {
    Ok(read_u8(r)? != 0)
}

/// Bytes one GGUF length or count occupies: 4 in v1, 8 from v2 on.
fn len_width(version: u32) -> usize {
    if version == 1 { 4 } else { 8 }
}

/// A GGUF length or count, read in the width its version gives it.
fn read_len<R: Read>(r: &mut R, version: u32) -> Result<u64> {
    if len_width(version) == 4 {
        Ok(u64::from(read_u32(r)?))
    } else {
        read_u64(r)
    }
}

fn read_string<R: Read>(r: &mut R, version: u32) -> Result<String> {
    let len = read_len(r, version)?;
    // `len` is untrusted — do NOT pre-allocate it (a hostile file can claim a
    // u64::MAX length). Read via `take`, growing as real bytes arrive.
    let mut buf = Vec::new();
    let got = r.by_ref().take(len).read_to_end(&mut buf)?;
    if got as u64 != len {
        return Err(anyhow!("string truncated: got {got} of {len} bytes"));
    }
    String::from_utf8(buf).map_err(|e| anyhow!("non-UTF8 string: {e}"))
}

fn value_tag(v: &MetaValue) -> &'static str {
    match v {
        MetaValue::U8(_) => "U8",
        MetaValue::I8(_) => "I8",
        MetaValue::U16(_) => "U16",
        MetaValue::I16(_) => "I16",
        MetaValue::U32(_) => "U32",
        MetaValue::I32(_) => "I32",
        MetaValue::F32(_) => "F32",
        MetaValue::Bool(_) => "Bool",
        MetaValue::String(_) => "String",
        MetaValue::Array(_) => "Array",
        MetaValue::U64(_) => "U64",
        MetaValue::I64(_) => "I64",
        MetaValue::F64(_) => "F64",
    }
}

/// GGUF metadata value types: a string, and the array that carries a table of them.
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;

/// Walk an array's payload without materialising it, returning the span it
/// occupies. Every element's bytes are still read, so a length the file cannot
/// back is refused here exactly as [`read_value_of`] refuses it, and nothing is
/// allocated on the declared count.
fn skip_array<R: Read + Seek>(r: &mut R, version: u32) -> Result<SkippedSpan> {
    let ty = read_u32(r)?;
    let count = read_len(r, version)?;
    let offset = r.stream_position()?;
    if ty == TYPE_STRING {
        // A string is located only by its own length prefix, so the payload is
        // measured by walking the prefixes.
        for _ in 0..count {
            let n = read_len(r, version)?;
            drain(r, n)?;
        }
    } else {
        // The reader a materialising open uses, so an unknown or nested element type
        // is refused by the one table that defines the widths.
        for _ in 0..count {
            read_scalar(r, ty, version)
                .with_context(|| format!("a {count}-element array of type {ty}"))?;
        }
    }
    let len = r.stream_position()? - offset;
    Ok(SkippedSpan {
        ty,
        count,
        offset,
        len,
    })
}

/// Discard exactly `len` bytes, refusing a stream that ends first.
fn drain<R: Read>(r: &mut R, len: u64) -> Result<()> {
    let got = std::io::copy(&mut r.by_ref().take(len), &mut std::io::sink())?;
    if got != len {
        bail!("array truncated: got {got} of {len} bytes");
    }
    Ok(())
}

/// Width and reader for one integer element of `ty`, widened to a signed 128-bit so
/// a negative value is refused rather than wrapped.
fn int_reader(ty: u32) -> Option<(usize, fn(&[u8]) -> i128)> {
    Some(match ty {
        4 => (4, |b| {
            i128::from(u32::from_le_bytes(b.try_into().expect("4 bytes")))
        }),
        5 => (4, |b| {
            i128::from(i32::from_le_bytes(b.try_into().expect("4 bytes")))
        }),
        10 => (8, |b| {
            i128::from(u64::from_le_bytes(b.try_into().expect("8 bytes")))
        }),
        _ => return None,
    })
}

/// One string out of a skipped `String` array's payload.
fn string_at<'a>(bytes: &'a [u8], at: &mut usize, version: u32) -> Result<&'a str> {
    // `read_len` over the slice advances by exactly the prefix it consumed.
    let mut rest = &bytes[*at..];
    let len = read_len(&mut rest, version)
        .map_err(|_| anyhow!("the array ends before its next length"))?;
    let start = bytes.len() - rest.len();
    let end = usize::try_from(len)
        .ok()
        .and_then(|len| start.checked_add(len))
        .filter(|end| *end <= bytes.len())
        .ok_or_else(|| anyhow!("a {len}-byte string runs past the array"))?;
    // The cursor moves past the element either way: a reader that carries on
    // after a refusal must not decode the next one from inside this one.
    let s = std::str::from_utf8(&bytes[start..end]).map_err(|e| anyhow!("non-UTF8 string: {e}"));
    *at = end;
    s
}

/// Read as [`MetaValue::as_u32`]: a negative or oversized element is refused.
fn int_at(bytes: &[u8], at: &mut usize, width: usize, read: fn(&[u8]) -> i128) -> Result<u32> {
    let raw = bytes
        .get(*at..*at + width)
        .ok_or_else(|| anyhow!("the array ends before its next element"))?;
    *at += width;
    let wide = read(raw);
    u32::try_from(wide).map_err(|_| anyhow!("element {wide} is not a u32"))
}

fn read_value_of<R: Read + Seek>(r: &mut R, ty: u32, version: u32) -> Result<MetaValue> {
    Ok(match ty {
        0 => MetaValue::U8(read_u8(r)?),
        1 => MetaValue::I8(read_i8(r)?),
        2 => MetaValue::U16(read_u16(r)?),
        3 => MetaValue::I16(read_i16(r)?),
        4 => MetaValue::U32(read_u32(r)?),
        5 => MetaValue::I32(read_i32(r)?),
        6 => MetaValue::F32(read_f32(r)?),
        7 => MetaValue::Bool(read_bool(r)?),
        TYPE_STRING => MetaValue::String(read_string(r, version)?),
        TYPE_ARRAY => {
            let inner_ty = read_u32(r)?;
            let len = read_len(r, version)?;
            // Untrusted length → clamp the alloc hint; the push loop self-bounds.
            let mut out = Vec::with_capacity((len as usize).min(1 << 16));
            for _ in 0..len {
                out.push(read_scalar(r, inner_ty, version)?);
            }
            MetaValue::Array(out)
        }
        10 => MetaValue::U64(read_u64(r)?),
        11 => MetaValue::I64(read_i64(r)?),
        12 => MetaValue::F64(read_f64(r)?),
        other => bail!("unknown metadata value type {other}"),
    })
}

fn read_scalar<R: Read + Seek>(r: &mut R, ty: u32, version: u32) -> Result<MetaValue> {
    // Arrays don't nest (per spec). Primitive reads are repeated here because
    // `read_value_of` expects a leading type tag.
    Ok(match ty {
        0 => MetaValue::U8(read_u8(r)?),
        1 => MetaValue::I8(read_i8(r)?),
        2 => MetaValue::U16(read_u16(r)?),
        3 => MetaValue::I16(read_i16(r)?),
        4 => MetaValue::U32(read_u32(r)?),
        5 => MetaValue::I32(read_i32(r)?),
        6 => MetaValue::F32(read_f32(r)?),
        7 => MetaValue::Bool(read_bool(r)?),
        TYPE_STRING => MetaValue::String(read_string(r, version)?),
        TYPE_ARRAY => bail!("nested arrays not allowed in GGUF metadata"),
        10 => MetaValue::U64(read_u64(r)?),
        11 => MetaValue::I64(read_i64(r)?),
        12 => MetaValue::F64(read_f64(r)?),
        other => bail!("unknown array element type {other}"),
    })
}

// ── dequant kernels ──
//
// Mirror llama.cpp's `dequantize_row_*` in `ggml-quants.c`. Naive on purpose —
// runs once at load, not hot.

fn dequant_f32_raw(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if bytes.len() != n * 4 {
        bail!("F32: {} bytes for {n} elements", bytes.len());
    }
    let f: &[f32] = bytemuck::cast_slice(bytes);
    Ok(f.to_vec())
}

fn dequant_f16(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if bytes.len() != n * 2 {
        bail!("F16: {} bytes for {n} elements", bytes.len());
    }
    let h: &[half::f16] = bytemuck::cast_slice(bytes);
    Ok(h.iter().map(|x| x.to_f32()).collect())
}

pub fn dequant_bf16(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if bytes.len() != n * 2 {
        bail!("BF16: {} bytes for {n} elements", bytes.len());
    }
    let h: &[half::bf16] = bytemuck::cast_slice(bytes);
    Ok(h.iter().map(|x| x.to_f32()).collect())
}

pub(crate) fn read_f16_le(b: &[u8]) -> f32 {
    half::f16::from_le_bytes([b[0], b[1]]).to_f32()
}

pub fn dequant_q8_0_block(block: &[u8], out: &mut [f32]) {
    assert!(block.len() >= 2 + QK8_0 && out.len() >= QK8_0);
    let d = read_f16_le(&block[..2]);
    let qs = &block[2..2 + QK8_0];
    for (o, &q) in out.iter_mut().zip(qs.iter()).take(QK8_0) {
        *o = d * (q as i8) as f32;
    }
}

pub fn dequant_q4_0_block(block: &[u8], out: &mut [f32]) {
    assert!(block.len() >= 2 + QK4_0 / 2 && out.len() >= QK4_0);
    let d = read_f16_le(&block[..2]);
    let qs = &block[2..2 + QK4_0 / 2];
    // Layout: low nibbles → first half of block, high nibbles → second half.
    for j in 0..QK4_0 / 2 {
        let v0 = (qs[j] & 0x0F) as i32 - 8;
        out[j] = d * v0 as f32;
    }
    for j in 0..QK4_0 / 2 {
        let v1 = (qs[j] >> 4) as i32 - 8;
        out[QK4_0 / 2 + j] = d * v1 as f32;
    }
}

pub fn dequant_q8_0(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK8_0) {
        bail!("Q8_0: n={n} not divisible by {QK8_0}");
    }
    let nb = n / QK8_0;
    let blk = 2 + QK8_0;
    if bytes.len() != nb * blk {
        bail!("Q8_0: bad byte count");
    }
    let mut out = vec![0f32; n];
    for i in 0..nb {
        let off = i * blk;
        dequant_q8_0_block(&bytes[off..off + blk], &mut out[i * QK8_0..(i + 1) * QK8_0]);
    }
    Ok(out)
}

pub fn dequant_q4_0(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK4_0) {
        bail!("Q4_0: n={n} not divisible by {QK4_0}");
    }
    let nb = n / QK4_0;
    let blk = 2 + QK4_0 / 2;
    if bytes.len() != nb * blk {
        bail!("Q4_0: bad byte count");
    }
    let mut out = vec![0f32; n];
    for i in 0..nb {
        let off = i * blk;
        dequant_q4_0_block(&bytes[off..off + blk], &mut out[i * QK4_0..(i + 1) * QK4_0]);
    }
    Ok(out)
}

pub fn dequant_q4_1_block(block: &[u8], out: &mut [f32]) {
    assert!(block.len() >= 4 + QK4_1 / 2 && out.len() >= QK4_1);
    let d = read_f16_le(&block[..2]);
    let m = read_f16_le(&block[2..4]);
    let qs = &block[4..4 + QK4_1 / 2];
    for j in 0..QK4_1 / 2 {
        let v0 = (qs[j] & 0x0F) as f32;
        out[j] = d * v0 + m;
    }
    for j in 0..QK4_1 / 2 {
        let v1 = (qs[j] >> 4) as f32;
        out[QK4_1 / 2 + j] = d * v1 + m;
    }
}

pub fn dequant_q4_1(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK4_1) {
        bail!("Q4_1: n={n} not divisible by {QK4_1}");
    }
    let nb = n / QK4_1;
    let blk = 2 + 2 + QK4_1 / 2;
    if bytes.len() != nb * blk {
        bail!("Q4_1: bad byte count");
    }
    let mut out = vec![0f32; n];
    for i in 0..nb {
        let off = i * blk;
        dequant_q4_1_block(&bytes[off..off + blk], &mut out[i * QK4_1..(i + 1) * QK4_1]);
    }
    Ok(out)
}

pub fn dequant_q5_0(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK5_0) {
        bail!("Q5_0: n={n} not divisible by {QK5_0}");
    }
    let nb = n / QK5_0;
    let blk = 2 + 4 + QK5_0 / 2;
    if bytes.len() != nb * blk {
        bail!("Q5_0: bad byte count");
    }
    let mut out = vec![0f32; n];
    for i in 0..nb {
        let off = i * blk;
        dequant_q5_0_block(&bytes[off..off + blk], &mut out[i * QK5_0..(i + 1) * QK5_0]);
    }
    Ok(out)
}

pub fn dequant_q5_0_block(block: &[u8], out: &mut [f32]) {
    assert!(block.len() >= 22 && out.len() >= QK5_0);
    let d = read_f16_le(&block[0..2]);
    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    let qs = &block[6..22];
    for j in 0..QK5_0 / 2 {
        let xh0 = (((qh >> j) & 0x01) as u8) << 4;
        let v0 = ((qs[j] & 0x0F) | xh0) as i32 - 16;
        out[j] = d * v0 as f32;
    }
    for j in 0..QK5_0 / 2 {
        let xh1 = (((qh >> (j + 16)) & 0x01) as u8) << 4;
        let v1 = ((qs[j] >> 4) | xh1) as i32 - 16;
        out[j + QK5_0 / 2] = d * v1 as f32;
    }
}

pub fn dequant_q5_1(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK5_1) {
        bail!("Q5_1: n={n} not divisible by {QK5_1}");
    }
    let nb = n / QK5_1;
    let blk = 2 + 2 + 4 + QK5_1 / 2;
    if bytes.len() != nb * blk {
        bail!("Q5_1: bad byte count");
    }
    let mut out = vec![0f32; n];
    for i in 0..nb {
        let off = i * blk;
        dequant_q5_1_block(&bytes[off..off + blk], &mut out[i * QK5_1..(i + 1) * QK5_1]);
    }
    Ok(out)
}

pub fn dequant_q5_1_block(block: &[u8], out: &mut [f32]) {
    assert!(block.len() >= 24 && out.len() >= QK5_1);
    let d = read_f16_le(&block[0..2]);
    let m = read_f16_le(&block[2..4]);
    let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let qs = &block[8..24];
    for j in 0..QK5_1 / 2 {
        let xh0 = (((qh >> j) & 0x01) as u8) << 4;
        let v0 = ((qs[j] & 0x0F) | xh0) as f32;
        out[j] = d * v0 + m;
    }
    for j in 0..QK5_1 / 2 {
        let xh1 = (((qh >> (j + 16)) & 0x01) as u8) << 4;
        let v1 = ((qs[j] >> 4) | xh1) as f32;
        out[j + QK5_1 / 2] = d * v1 + m;
    }
}

// ── K-quants ──
//
// Every K-quant shares a 256-element super-block of 8 sub-blocks. Q4_K / Q5_K pack
// a 6-bit scale and 6-bit min per sub-block into the shared 12-byte `scales`
// region; Q6_K stores 16 signed 8-bit scales directly. `scale_min_k4` mirrors
// llama.cpp's bit interleaving:
//
//   j < 4:  scale = q[j]   & 0x3F                  min = q[j+4]  & 0x3F
//   j >= 4: scale = (q[j+4]   & 0x0F) | ((q[j-4] >> 6) << 4)
//           min   = (q[j+4]   >> 4)   | ((q[j  ] >> 6) << 4)
#[inline]
pub fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// `block_q4_K`: d + dmin + scales + qs.
pub const Q4K_BLOCK_BYTES: usize = 2 + 2 + K_SCALE_SIZE + QK_K / 2;
/// `block_q8_K`: f32 d + 256 i8 + 16 i16 bsums.
pub const Q8K_BLOCK_BYTES: usize = 4 + QK_K + (QK_K / 16) * 2;

pub fn dequant_q4_k_block(block: &[u8], out: &mut [f32; QK_K]) {
    let d = read_f16_le(&block[0..2]);
    let dmin = read_f16_le(&block[2..4]);
    let scales = &block[4..4 + K_SCALE_SIZE];
    let qs = &block[4 + K_SCALE_SIZE..];
    let mut is = 0usize;
    let mut out_i = 0usize;
    for j in (0..8).step_by(2) {
        let (sc0, m0) = scale_min_k4(j, scales);
        let (sc1, m1) = scale_min_k4(j + 1, scales);
        let d0 = d * sc0 as f32;
        let m0f = dmin * m0 as f32;
        let d1 = d * sc1 as f32;
        let m1f = dmin * m1 as f32;
        for l in 0..32 {
            let q = qs[is + l];
            out[out_i] = d0 * (q & 0x0F) as f32 - m0f;
            out_i += 1;
        }
        for l in 0..32 {
            let q = qs[is + l];
            out[out_i] = d1 * (q >> 4) as f32 - m1f;
            out_i += 1;
        }
        is += 32;
    }
}

/// Equivalent to dequantizing the block then `sum_i w_i * x_i`, without the
/// 256-element temp buffer.
#[inline]
pub fn q4_k_dot_f32(block: &[u8], x: &[f32]) -> f32 {
    debug_assert!(block.len() >= Q4K_BLOCK_BYTES);
    debug_assert!(x.len() >= QK_K);
    let d = read_f16_le(&block[0..2]);
    let dmin = read_f16_le(&block[2..4]);
    let scales = &block[4..4 + K_SCALE_SIZE];
    let qs = &block[4 + K_SCALE_SIZE..];
    let mut is = 0usize;
    let mut xi = 0usize;
    let mut sum = 0.0f32;
    for j in (0..8).step_by(2) {
        let (sc0, m0) = scale_min_k4(j, scales);
        let (sc1, m1) = scale_min_k4(j + 1, scales);
        let d0 = d * sc0 as f32;
        let m0f = dmin * m0 as f32;
        let d1 = d * sc1 as f32;
        let m1f = dmin * m1 as f32;
        let mut sum_qx = 0.0f32;
        let mut sum_x = 0.0f32;
        for l in 0..32 {
            let xv = x[xi + l];
            sum_x += xv;
            sum_qx += (qs[is + l] & 0x0F) as f32 * xv;
        }
        sum += d0 * sum_qx - m0f * sum_x;
        xi += 32;
        sum_qx = 0.0;
        sum_x = 0.0;
        for l in 0..32 {
            let xv = x[xi + l];
            sum_x += xv;
            sum_qx += (qs[is + l] >> 4) as f32 * xv;
        }
        sum += d1 * sum_qx - m1f * sum_x;
        xi += 32;
        is += 32;
    }
    sum
}

/// `out` must hold `(x.len() / QK_K) * Q8K_BLOCK_BYTES` bytes. Used once per GEMV
/// so every weight row can int8-dot against the same packed activations.
pub fn quantize_q8_k_row(x: &[f32], out: &mut [u8]) {
    assert!(
        x.len().is_multiple_of(QK_K),
        "q8_k row len {} not multiple of {QK_K}",
        x.len()
    );
    let nb = x.len() / QK_K;
    assert_eq!(out.len(), nb * Q8K_BLOCK_BYTES);
    for b in 0..nb {
        crate::quantize::quantize_q8_k_block(
            &x[b * QK_K..(b + 1) * QK_K],
            &mut out[b * Q8K_BLOCK_BYTES..(b + 1) * Q8K_BLOCK_BYTES],
        );
    }
}

/// Matches llama.cpp `ggml_vec_dot_q4_K_q8_K` (generic). Prefer this over
/// [`q4_k_dot_f32`] for GEMVs: activations are quantized once, then every output
/// row reuses the packed Q8_K strip.
#[inline]
pub fn q4_k_dot_q8_k(q4: &[u8], q8: &[u8]) -> f32 {
    debug_assert!(q4.len() >= Q4K_BLOCK_BYTES);
    debug_assert!(q8.len() >= Q8K_BLOCK_BYTES);
    let d = read_f16_le(&q4[0..2]);
    let dmin = read_f16_le(&q4[2..4]);
    let scales = &q4[4..4 + K_SCALE_SIZE];
    let qs = &q4[4 + K_SCALE_SIZE..];
    let yd = f32::from_le_bytes(q8[0..4].try_into().unwrap());
    let q8s = &q8[4..4 + QK_K];
    let bsums = &q8[4 + QK_K..4 + QK_K + (QK_K / 16) * 2];

    // Min correction: sum_j bsums[j] * mins[j/2] (llama.cpp layout).
    let mut sumi_min = 0i32;
    for j in 0..16 {
        let (_, m) = scale_min_k4(j / 2, scales);
        let bs = i16::from_le_bytes([bsums[j * 2], bsums[j * 2 + 1]]) as i32;
        sumi_min += m as i32 * bs;
    }

    // Product: 8×32-element groups, low then high nibbles, matching dequant order.
    let mut sumi = 0i32;
    let mut is = 0usize;
    let mut yi = 0usize;
    for j in (0..8).step_by(2) {
        let (sc0, _) = scale_min_k4(j, scales);
        let (sc1, _) = scale_min_k4(j + 1, scales);
        let mut partial0 = 0i32;
        for l in 0..32 {
            let q4v = (qs[is + l] & 0x0F) as i32;
            let q8v = q8s[yi + l] as i8 as i32;
            partial0 += q4v * q8v;
        }
        sumi += sc0 as i32 * partial0;
        yi += 32;
        let mut partial1 = 0i32;
        for l in 0..32 {
            let q4v = (qs[is + l] >> 4) as i32;
            let q8v = q8s[yi + l] as i8 as i32;
            partial1 += q4v * q8v;
        }
        sumi += sc1 as i32 * partial1;
        yi += 32;
        is += 32;
    }

    d * yd * sumi as f32 - dmin * yd * sumi_min as f32
}

pub fn dequant_q5_k_block(block: &[u8], out: &mut [f32; QK_K]) {
    let d = read_f16_le(&block[0..2]);
    let dmin = read_f16_le(&block[2..4]);
    let scales = &block[4..4 + K_SCALE_SIZE];
    let qh = &block[4 + K_SCALE_SIZE..4 + K_SCALE_SIZE + QK_K / 8];
    let qs = &block[4 + K_SCALE_SIZE + QK_K / 8..];
    let mut is = 0usize;
    let mut out_i = 0usize;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;
    for j in (0..8).step_by(2) {
        let (sc0, m0) = scale_min_k4(j, scales);
        let (sc1, m1) = scale_min_k4(j + 1, scales);
        let d0 = d * sc0 as f32;
        let m0f = dmin * m0 as f32;
        let d1 = d * sc1 as f32;
        let m1f = dmin * m1 as f32;
        for l in 0..32 {
            let lo = qs[is + l] & 0x0F;
            let hi = if qh[l] & u1 != 0 { 16 } else { 0 };
            out[out_i] = d0 * (lo + hi) as f32 - m0f;
            out_i += 1;
        }
        for l in 0..32 {
            let lo = qs[is + l] >> 4;
            let hi = if qh[l] & u2 != 0 { 16 } else { 0 };
            out[out_i] = d1 * (lo + hi) as f32 - m1f;
            out_i += 1;
        }
        is += 32;
        u1 <<= 2;
        u2 <<= 2;
    }
}

pub fn dequant_q6_k_block(block: &[u8], out: &mut [f32; QK_K]) {
    let ql_len = QK_K / 2;
    let qh_len = QK_K / 4;
    let sc_len = QK_K / 16;
    let ql = &block[0..ql_len];
    let qh = &block[ql_len..ql_len + qh_len];
    let sc = &block[ql_len + qh_len..ql_len + qh_len + sc_len];
    let d = read_f16_le(&block[ql_len + qh_len + sc_len..]);
    for h in 0..2 {
        let dst_base = h * 128;
        let ql_off = h * 64;
        let qh_off_h = h * 32;
        let sc_off = h * 8;
        for l in 0..32 {
            let is = l / 16;
            let qh_b = qh[qh_off_h + l];
            let q1 = ((ql[ql_off + l] & 0x0F) | ((qh_b & 3) << 4)) as i32 - 32;
            let q2 = ((ql[ql_off + l + 32] & 0x0F) | (((qh_b >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[ql_off + l] >> 4) | (((qh_b >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[ql_off + l + 32] >> 4) | (((qh_b >> 6) & 3) << 4)) as i32 - 32;
            out[dst_base + l] = d * sc[sc_off + is] as i8 as f32 * q1 as f32;
            out[dst_base + l + 32] = d * sc[sc_off + is + 2] as i8 as f32 * q2 as f32;
            out[dst_base + l + 64] = d * sc[sc_off + is + 4] as i8 as f32 * q3 as f32;
            out[dst_base + l + 96] = d * sc[sc_off + is + 6] as i8 as f32 * q4 as f32;
        }
    }
}

pub fn dequant_q8_k_block(block: &[u8], out: &mut [f32; QK_K]) {
    let d = f32::from_le_bytes(block[0..4].try_into().unwrap());
    let qs = &block[4..4 + QK_K];
    for i in 0..QK_K {
        out[i] = d * qs[i] as i8 as f32;
    }
}

/// Layout per `ggml-common.h`: `scales[16]`, `qs[64]`, `d` (f16), `dmin` (f16).
pub fn dequant_q2_k_block(block: &[u8], out: &mut [f32; QK_K]) {
    let scales_off = 0;
    let qs_off = QK_K / 16; // 16
    let d_off = qs_off + QK_K / 4; // 80
    let d = read_f16_le(&block[d_off..d_off + 2]);
    let min = read_f16_le(&block[d_off + 2..d_off + 4]);
    let scales = &block[scales_off..scales_off + QK_K / 16];
    let mut q = &block[qs_off..qs_off + QK_K / 4];
    let mut is = 0usize;
    let mut out_i = 0usize;
    for _ in 0..(QK_K / 128) {
        let mut shift = 0u32;
        for _ in 0..4 {
            let sc = scales[is];
            is += 1;
            let dl = d * (sc & 0xF) as f32;
            let ml = min * (sc >> 4) as f32;
            for l in 0..16 {
                out[out_i] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                out_i += 1;
            }
            let sc = scales[is];
            is += 1;
            let dl = d * (sc & 0xF) as f32;
            let ml = min * (sc >> 4) as f32;
            for l in 0..16 {
                out[out_i] = dl * ((q[l + 16] >> shift) & 3) as f32 - ml;
                out_i += 1;
            }
            shift += 2;
        }
        q = &q[32..];
    }
}

/// Layout per `ggml-common.h`: `hmask[32]`, `qs[64]`, `scales[12]`, `d` (f16).
pub fn dequant_q3_k_block(block: &[u8], out: &mut [f32; QK_K]) {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let hm_off = 0;
    let qs_off = QK_K / 8; // 32
    let scales_off = qs_off + QK_K / 4; // 96
    let d_off = scales_off + K_SCALE_SIZE; // 108
    let d_all = read_f16_le(&block[d_off..d_off + 2]);
    let hm = &block[hm_off..hm_off + QK_K / 8];
    let mut q = &block[qs_off..qs_off + QK_K / 4];
    let mut aux = [0u32; 4];
    aux[0] = u32::from_le_bytes(block[scales_off..scales_off + 4].try_into().unwrap());
    aux[1] = u32::from_le_bytes(block[scales_off + 4..scales_off + 8].try_into().unwrap());
    aux[2] = u32::from_le_bytes(block[scales_off + 8..scales_off + 12].try_into().unwrap());
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let scales: &[i8; 16] = unsafe { &*(aux.as_ptr() as *const [i8; 16]) };
    let mut is = 0usize;
    let mut m: u8 = 1;
    let mut out_i = 0usize;
    for _ in 0..(QK_K / 128) {
        let mut shift = 0u32;
        for _ in 0..4 {
            let dl = d_all * (scales[is] - 32) as f32;
            is += 1;
            for l in 0..16 {
                let h = if hm[l] & m != 0 { 0 } else { 4 };
                out[out_i] = dl * (((q[l] >> shift) & 3) as i8 - h) as f32;
                out_i += 1;
            }
            let dl = d_all * (scales[is] - 32) as f32;
            is += 1;
            for l in 0..16 {
                let h = if hm[l + 16] & m != 0 { 0 } else { 4 };
                out[out_i] = dl * (((q[l + 16] >> shift) & 3) as i8 - h) as f32;
                out_i += 1;
            }
            shift += 2;
            m <<= 1;
        }
        q = &q[32..];
    }
}

pub fn dequant_q2_k(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK_K) {
        bail!("Q2_K: n={n} not divisible by {QK_K}");
    }
    let nb = n / QK_K;
    let blk = 2 + 2 + QK_K / 16 + QK_K / 4;
    if bytes.len() != nb * blk {
        bail!("Q2_K: bad byte count");
    }
    let mut out = vec![0f32; n];
    for i in 0..nb {
        let off = i * blk;
        dequant_q2_k_block(
            &bytes[off..off + blk],
            (&mut out[i * QK_K..(i + 1) * QK_K]).try_into().unwrap(),
        );
    }
    Ok(out)
}

pub fn dequant_q3_k(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK_K) {
        bail!("Q3_K: n={n} not divisible by {QK_K}");
    }
    let nb = n / QK_K;
    let blk = 2 + K_SCALE_SIZE + QK_K / 8 + QK_K / 4;
    if bytes.len() != nb * blk {
        bail!("Q3_K: bad byte count");
    }
    let mut out = vec![0f32; n];
    for i in 0..nb {
        let off = i * blk;
        dequant_q3_k_block(
            &bytes[off..off + blk],
            (&mut out[i * QK_K..(i + 1) * QK_K]).try_into().unwrap(),
        );
    }
    Ok(out)
}

/// Q4_K block, 144 bytes / 256 elements: f16 d + f16 dmin + 12-byte packed
/// scales/mins + 128 nibbles.
pub fn dequant_q4_k(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK_K) {
        bail!("Q4_K: n={n} not divisible by {QK_K}");
    }
    let nb = n / QK_K;
    let blk = 2 + 2 + K_SCALE_SIZE + QK_K / 2;
    if bytes.len() != nb * blk {
        bail!("Q4_K: bad byte count");
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..nb {
        let off = i * blk;
        let d = read_f16_le(&bytes[off..off + 2]);
        let dmin = read_f16_le(&bytes[off + 2..off + 4]);
        let scales = &bytes[off + 4..off + 4 + K_SCALE_SIZE];
        let qs = &bytes[off + 4 + K_SCALE_SIZE..off + blk];
        // 8 sub-blocks × 32 elements: each pair reads 32 nibbles (16 bytes), low
        // nibbles → sub-block j, high nibbles → j+1.
        let mut is = 0usize;
        for j in (0..8).step_by(2) {
            let (sc0, m0) = scale_min_k4(j, scales);
            let (sc1, m1) = scale_min_k4(j + 1, scales);
            let d0 = d * sc0 as f32;
            let m0 = dmin * m0 as f32;
            let d1 = d * sc1 as f32;
            let m1 = dmin * m1 as f32;
            for l in 0..32 {
                let q = qs[is + l];
                out.push(d0 * (q & 0x0F) as f32 - m0);
            }
            for l in 0..32 {
                let q = qs[is + l];
                out.push(d1 * (q >> 4) as f32 - m1);
            }
            is += 32;
        }
    }
    Ok(out)
}

/// Q5_K block, 176 bytes / 256 elements: f16 d + f16 dmin + 12-byte packed
/// scales/mins + 32-byte high bits + 128 nibbles. Each element's 5th bit lives in
/// `qh`, indexed by position within the super-block.
pub fn dequant_q5_k(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK_K) {
        bail!("Q5_K: n={n} not divisible by {QK_K}");
    }
    let nb = n / QK_K;
    let blk = 2 + 2 + K_SCALE_SIZE + QK_K / 8 + QK_K / 2;
    if bytes.len() != nb * blk {
        bail!("Q5_K: bad byte count");
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..nb {
        let off = i * blk;
        let d = read_f16_le(&bytes[off..off + 2]);
        let dmin = read_f16_le(&bytes[off + 2..off + 4]);
        let scales = &bytes[off + 4..off + 4 + K_SCALE_SIZE];
        let qh_off = off + 4 + K_SCALE_SIZE;
        let qh = &bytes[qh_off..qh_off + QK_K / 8];
        let qs_off = qh_off + QK_K / 8;
        let qs = &bytes[qs_off..qs_off + QK_K / 2];
        let mut is = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        for j in (0..8).step_by(2) {
            let (sc0, m0) = scale_min_k4(j, scales);
            let (sc1, m1) = scale_min_k4(j + 1, scales);
            let d0 = d * sc0 as f32;
            let m0 = dmin * m0 as f32;
            let d1 = d * sc1 as f32;
            let m1 = dmin * m1 as f32;
            for l in 0..32 {
                let lo = qs[is + l] & 0x0F;
                let hi = if qh[l] & u1 != 0 { 16 } else { 0 };
                out.push(d0 * (lo + hi) as f32 - m0);
            }
            for l in 0..32 {
                let lo = qs[is + l] >> 4;
                let hi = if qh[l] & u2 != 0 { 16 } else { 0 };
                out.push(d1 * (lo + hi) as f32 - m1);
            }
            is += 32;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    Ok(out)
}

/// Q6_K block, 210 bytes / 256 elements: 128 low-nibble bytes + 64 high-2-bit
/// bytes + 16 i8 scales + f16 d (per-sub-block scales are signed).
pub fn dequant_q6_k(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK_K) {
        bail!("Q6_K: n={n} not divisible by {QK_K}");
    }
    let nb = n / QK_K;
    let ql_len = QK_K / 2; // 128
    let qh_len = QK_K / 4; // 64
    let sc_len = QK_K / 16; // 16
    let blk = ql_len + qh_len + sc_len + 2;
    if bytes.len() != nb * blk {
        bail!("Q6_K: bad byte count");
    }
    let mut out = vec![0f32; n];
    for i in 0..nb {
        let off = i * blk;
        let ql = &bytes[off..off + ql_len];
        let qh = &bytes[off + ql_len..off + ql_len + qh_len];
        let sc = &bytes[off + ql_len + qh_len..off + ql_len + qh_len + sc_len];
        let d = read_f16_le(&bytes[off + ql_len + qh_len + sc_len..off + blk]);
        let dst = &mut out[i * QK_K..(i + 1) * QK_K];
        // Two halves of 128 elements: per half, `l` in 0..32 decodes four
        // interleaved 6-bit values (offsets 0, 32, 64, 96).
        for h in 0..2 {
            let dst_base = h * 128;
            let ql_off = h * 64;
            let qh_off_h = h * 32;
            let sc_off = h * 8;
            for l in 0..32 {
                let is = l / 16;
                let qh_b = qh[qh_off_h + l];
                let q1 = (((ql[ql_off + l] & 0x0F) | ((qh_b & 3) << 4)) as i32 - 32) as f32;
                let q2 =
                    (((ql[ql_off + l + 32] & 0x0F) | (((qh_b >> 2) & 3) << 4)) as i32 - 32) as f32;
                let q3 = (((ql[ql_off + l] >> 4) | (((qh_b >> 4) & 3) << 4)) as i32 - 32) as f32;
                let q4 =
                    (((ql[ql_off + l + 32] >> 4) | (((qh_b >> 6) & 3) << 4)) as i32 - 32) as f32;
                dst[dst_base + l] = d * sc[sc_off + is] as i8 as f32 * q1;
                dst[dst_base + l + 32] = d * sc[sc_off + is + 2] as i8 as f32 * q2;
                dst[dst_base + l + 64] = d * sc[sc_off + is + 4] as i8 as f32 * q3;
                dst[dst_base + l + 96] = d * sc[sc_off + is + 6] as i8 as f32 * q4;
            }
        }
    }
    Ok(out)
}

/// Q8_K block: 276 bytes / 256 elements. Mostly an intermediate
/// format used inside llama.cpp's matmul kernels, but some dumps do
/// store it directly. We only need to materialize the i8 quants ×
/// the f32 super-block scale; `bsums` (per-16-block partial sums) is
/// metadata we can safely ignore for plain dequant.
pub fn dequant_q8_k(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK_K) {
        bail!("Q8_K: n={n} not divisible by {QK_K}");
    }
    let nb = n / QK_K;
    let blk = 4 + QK_K + (QK_K / 16) * 2;
    if bytes.len() != nb * blk {
        bail!("Q8_K: bad byte count");
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..nb {
        let off = i * blk;
        let d = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        let qs = &bytes[off + 4..off + 4 + QK_K];
        for &q in qs {
            out.push(d * (q as i8) as f32);
        }
    }
    Ok(out)
}

// ── partial assembly ──

/// A GGUF being assembled from downloaded pieces ([`GgufFile::begin_partial`]).
pub struct PartialGguf {
    file: GgufFile,
    data: Vec<u8>,
    /// `(absolute source offset, length, destination offset)` per kept tensor, in
    /// source order.
    plan: Vec<(u64, usize, usize)>,
    filled: Vec<usize>,
}

impl PartialGguf {
    /// Copy whatever kept-tensor bytes `bytes` (the file from absolute offset
    /// `start`) holds into place. Pieces may arrive in any order and split a tensor
    /// anywhere; overlapping pieces are fine as long as each byte is fed once.
    pub fn feed(&mut self, start: u64, bytes: &[u8]) {
        let end = start + bytes.len() as u64;
        // Tensors are in source order: skip those wholly before `start`.
        let first = self
            .plan
            .partition_point(|&(src, len, _)| src + len as u64 <= start);
        for (i, &(src, len, dst)) in self.plan.iter().enumerate().skip(first) {
            if src >= end {
                break;
            }
            let lo = src.max(start);
            let hi = (src + len as u64).min(end);
            let n = (hi - lo) as usize;
            let from = (lo - start) as usize;
            let to = dst + (lo - src) as usize;
            self.data[to..to + n].copy_from_slice(&bytes[from..from + n]);
            self.filled[i] += n;
        }
    }

    pub fn missing(&self) -> usize {
        self.plan
            .iter()
            .zip(&self.filled)
            .map(|(&(_, len, _), &f)| len.saturating_sub(f))
            .sum()
    }

    /// An error if any kept tensor is incomplete.
    pub fn finish(mut self) -> Result<GgufFile> {
        if let Some(i) = self
            .plan
            .iter()
            .zip(&self.filled)
            .position(|(&(_, len, _), &f)| f < len)
        {
            let (src, len, _) = self.plan[i];
            bail!(
                "partial GGUF: tensor at file offset {src} has {} of {len} bytes",
                self.filled[i]
            );
        }
        self.file.data = GgufData::Owned(std::mem::take(&mut self.data));
        Ok(self.file)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// A header claiming a `u64::MAX` key length must error cleanly, not allocate
    /// exabytes.
    #[test]
    fn hostile_string_length_errors_not_ooms() {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&u64::MAX.to_le_bytes());
        // …and no key bytes follow.
        let r = GgufFile::header_from_bytes(&buf);
        assert!(
            r.is_err(),
            "hostile huge string length should error, not OOM"
        );
    }

    #[test]
    fn roundtrip_f32_v3() {
        let data = [1.0f32, -2.0, 3.5, 0.0];
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        let name = "w";
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        while !buf.len().is_multiple_of(DEFAULT_ALIGNMENT as usize) {
            buf.push(0);
        }
        for v in &data {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let mut c = Cursor::new(buf);
        let f = GgufFile::from_reader(&mut c).unwrap();
        assert_eq!(f.version, 3);
        assert_eq!(f.tensors.len(), 1);
        let (out, shape) = f.dequant_f32("w").unwrap();
        assert_eq!(shape, vec![4]);
        assert_eq!(out, data);
    }

    #[test]
    fn rejects_wrong_magic() {
        let buf = vec![0u8; 16];
        let mut c = Cursor::new(buf);
        assert!(GgufFile::from_reader(&mut c).is_err());
    }

    struct Counting<R> {
        inner: R,
        reads: usize,
    }

    impl<R: Read> Read for Counting<R> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.reads += 1;
            self.inner.read(buf)
        }
    }

    impl<R: Seek> Seek for Counting<R> {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    const TENSOR_DATA: [u8; 32] = *b"mahbot-gguf-header-parse-test!!!";

    /// A header wider than one buffer refill: a 4096-entry tokenizer table plus a
    /// tensor.
    fn wide_header() -> Vec<u8> {
        let mut w = GgufWriter::new();
        w.set_arch("llama");
        w.set_meta(
            "tokenizer.ggml.tokens",
            MetaValue::Array(
                (0..4096)
                    .map(|i| MetaValue::String(format!("token-{i}")))
                    .collect(),
            ),
        );
        w.add_tensor_bytes("w", vec![8], GgmlType::F32, TENSOR_DATA.to_vec())
            .unwrap();
        let mut out = Cursor::new(Vec::new());
        w.write(&mut out).unwrap();
        out.into_inner()
    }

    /// A parse that regresses to one read per scalar makes thousands of reads.
    #[test]
    fn header_parse_reads_in_bulk() {
        let mut counting = Counting {
            inner: Cursor::new(wide_header()),
            reads: 0,
        };
        let f = GgufFile::header_from_reader(&mut counting).unwrap();
        match f.metadata.get("tokenizer.ggml.tokens") {
            Some(MetaValue::Array(items)) => assert_eq!(items.len(), 4096),
            other => panic!("tokenizer table did not survive the parse: {other:?}"),
        }
        assert!(
            counting.reads < 100,
            "the header parse made {} reads: it is reading one scalar at a time",
            counting.reads
        );
    }

    /// A header-only parse hands the reader back at the header end, not at the
    /// buffer's read-ahead point.
    #[test]
    fn header_only_parse_leaves_the_reader_at_the_header_end() {
        let mut r = Cursor::new(wide_header());
        let f = GgufFile::header_from_reader(&mut r).unwrap();
        let mut rest = Vec::new();
        r.read_to_end(&mut rest).unwrap();
        assert!(
            rest.ends_with(&TENSOR_DATA),
            "the tensor data does not follow the reader: the read-ahead was not given back"
        );
        let pad = rest.len() - TENSOR_DATA.len();
        assert!(
            rest[..pad].iter().all(|b| *b == 0),
            "the {pad} bytes between the reader and the tensor data are not alignment padding"
        );
        assert!(
            pad < f.alignment as usize,
            "{pad} bytes before the tensor data, more than the {}-byte alignment: the reader is \
             not at the header end",
            f.alignment
        );
    }

    #[test]
    fn dequant_q8_0_block() {
        let mut bytes = Vec::new();
        let d = half::f16::from_f32(0.5);
        bytes.extend_from_slice(&d.to_le_bytes());
        let qs: [i8; QK8_0] = std::array::from_fn(|i| (i as i8) - 16);
        for q in qs {
            bytes.push(q as u8);
        }

        let out = dequant_q8_0(&bytes, QK8_0).unwrap();
        assert_eq!(out.len(), QK8_0);
        for i in 0..QK8_0 {
            assert!((out[i] - 0.5 * (qs[i] as f32)).abs() < 1e-6);
        }
    }

    #[test]
    fn dequant_q4_0_block() {
        let mut bytes = Vec::new();
        let d = half::f16::from_f32(1.0);
        bytes.extend_from_slice(&d.to_le_bytes());
        let qs: [u8; 16] = std::array::from_fn(|i| (i as u8 & 0x0F) | ((i as u8 & 0x0F) << 4));
        bytes.extend_from_slice(&qs);

        let out = dequant_q4_0(&bytes, QK4_0).unwrap();
        assert_eq!(out.len(), QK4_0);
        for i in 0..16 {
            assert_eq!(out[i], (i as f32) - 8.0);
        }
        for i in 0..16 {
            assert_eq!(out[16 + i], (i as f32) - 8.0);
        }
    }

    #[test]
    fn dequant_q4_k_block_constant_value() {
        // sc=1, min=0 for the j<4 sub-blocks: every nibble 7 decodes to 1 * 7 - 0.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        bytes.extend_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        let mut scales = [0u8; K_SCALE_SIZE];
        for s in &mut scales[0..4] {
            *s = 0x01;
        }
        bytes.extend_from_slice(&scales);
        bytes.extend(std::iter::repeat_n(0x77u8, QK_K / 2));
        let out = dequant_q4_k(&bytes, QK_K).unwrap();
        assert_eq!(out.len(), QK_K);
        for v in &out[0..128] {
            assert!((v - 7.0).abs() < 1e-5, "Q4K decode mismatch: {v}");
        }
    }

    #[test]
    fn q4_k_dot_matches_dequant_dot() {
        let w: Vec<f32> = (0..QK_K).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let packed = crate::quantize(&w, GgmlType::Q4K).unwrap();
        assert_eq!(packed.len(), Q4K_BLOCK_BYTES);
        let x: Vec<f32> = (0..QK_K).map(|i| 0.01 * (i as f32) - 0.5).collect();
        let mut deq = [0f32; QK_K];
        dequant_q4_k_block(&packed, &mut deq);
        let expected: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let got = q4_k_dot_f32(&packed, &x);
        assert!(
            (got - expected).abs() < 1e-4,
            "dot={got} expected={expected}"
        );
    }

    #[test]
    fn q4_k_dot_q8_k_matches_dequantized_activation() {
        let w: Vec<f32> = (0..QK_K).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let q4 = crate::quantize(&w, GgmlType::Q4K).unwrap();
        let x: Vec<f32> = (0..QK_K).map(|i| 0.01 * (i as f32) - 0.5).collect();
        let mut q8 = vec![0u8; Q8K_BLOCK_BYTES];
        quantize_q8_k_row(&x, &mut q8);
        let x_hat = dequant_q8_k(&q8, QK_K).unwrap();
        let expected = q4_k_dot_f32(&q4, &x_hat);
        let got = q4_k_dot_q8_k(&q4, &q8);
        assert!(
            (got - expected).abs() < 1e-3,
            "int8 dot={got} expected={expected}"
        );
    }

    #[test]
    fn dequant_q6_k_block_matches_full_with_signed_scale() {
        const BLK: usize = QK_K / 2 + QK_K / 4 + QK_K / 16 + 2;
        let mut block = [0u8; BLK];
        let sc_off = QK_K / 2 + QK_K / 4;
        block[sc_off] = 0xFF;
        block[0] = 0x21;
        block[QK_K / 2] = 0x08;
        block[BLK - 2..].copy_from_slice(&half::f16::ONE.to_le_bytes());

        let mut out_block = [0f32; QK_K];
        dequant_q6_k_block(&block, &mut out_block);
        let full = dequant_q6_k(&block, QK_K).unwrap();
        assert!((out_block[0] - full[0]).abs() < 1e-4);
        assert!(
            (out_block[0] - 31.0).abs() < 1e-4,
            "unexpected value {}",
            out_block[0]
        );
    }

    #[test]
    fn dequant_q6_k_block_constant_value() {
        // Every scale 1, every 6-bit quant 32 (0 after the -32 bias), d = 1: zeros.
        let ql_len = QK_K / 2;
        let qh_len = QK_K / 4;
        let sc_len = QK_K / 16;
        let mut bytes = Vec::with_capacity(ql_len + qh_len + sc_len + 2);
        bytes.resize(ql_len, 0u8);
        // Each pair of high bits is 2, four pairs per byte: 0b10_10_10_10.
        bytes.resize(ql_len + qh_len, 0xAAu8);
        bytes.extend(std::iter::repeat_n(1u8, sc_len));
        bytes.extend_from_slice(&half::f16::from_f32(1.0).to_le_bytes());

        let out = dequant_q6_k(&bytes, QK_K).unwrap();
        assert_eq!(out.len(), QK_K);
        for v in &out {
            assert!(v.abs() < 1e-5, "Q6K decode mismatch: {v}");
        }
    }

    #[test]
    fn dequant_q2_k_block_constant_value() {
        let mut bytes = Vec::new();
        bytes.extend(std::iter::repeat_n(0x01u8, QK_K / 16));
        bytes.extend(std::iter::repeat_n(0xFFu8, QK_K / 4));
        bytes.extend_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        bytes.extend_from_slice(&half::f16::from_f32(0.0).to_le_bytes());
        let out = dequant_q2_k(&bytes, QK_K).unwrap();
        assert_eq!(out.len(), QK_K);
        for v in &out {
            assert!((v - 3.0).abs() < 1e-4, "Q2K decode mismatch: {v}");
        }
    }

    #[test]
    fn dequant_q3_k_check() {
        let blk = 2 + K_SCALE_SIZE + QK_K / 8 + QK_K / 4;
        let bytes = vec![0u8; blk];
        let out = dequant_q3_k(&bytes, QK_K).unwrap();
        assert_eq!(out.len(), QK_K);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn dequant_q8_k_block() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0.25f32.to_le_bytes());
        let qs: [i8; QK_K] = std::array::from_fn(|i| (i as i32 - 128) as i8);
        for q in qs {
            bytes.push(q as u8);
        }
        // bsums: unused by the decoder, but the byte-count check wants them.
        for _ in 0..(QK_K / 16) {
            bytes.extend_from_slice(&0i16.to_le_bytes());
        }
        let out = dequant_q8_k(&bytes, QK_K).unwrap();
        for i in 0..QK_K {
            assert!((out[i] - 0.25 * (qs[i] as f32)).abs() < 1e-6);
        }
    }

    #[test]
    fn metadata_roundtrip() {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        let key = "general.architecture";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key.as_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        let val = "llama";
        buf.extend_from_slice(&(val.len() as u64).to_le_bytes());
        buf.extend_from_slice(val.as_bytes());
        while !buf.len().is_multiple_of(DEFAULT_ALIGNMENT as usize) {
            buf.push(0);
        }

        let mut c = Cursor::new(buf);
        let f = GgufFile::from_reader(&mut c).unwrap();
        assert_eq!(
            f.metadata.get(key).and_then(MetaValue::as_str),
            Some("llama")
        );
    }
}
