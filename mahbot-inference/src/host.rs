// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host-side pieces the live paths still need: RoPE tables at global positions, the
//! sampler, a RIFF/WAVE reader for whatever rate a device recorded, and the one
//! conversion that brings it to the rate a model reads.

use std::sync::Mutex;

use anyhow::Result;

/// The same, for rows that keep **global** positions `from..from + rows` —
/// what a window of a cached sequence needs: RoPE is applied at the position a
/// row has in the whole sequence, not at its offset inside the window. This is
/// f64 on purpose: the body's cached walk can reach thousands of positions, and
/// the graph's f32 synthetic tables (for a whole wave window) would drift.
///
/// A request that starts at position zero is a **prefix** table — a prompt's, or a
/// wave window's first run — and is served from the memo, which is why a recognition call
/// builds each of its prompt lengths once instead of once per piece: a 98-row table takes
/// ~0.1 ms to build and 1.6 µs from the memo, so the 318 s row's 69 pieces — a few lengths
/// between 31 and 95 rows, or 98 when a declared language adds its three ids — pay about a
/// tenth of a millisecond a length, about half a millisecond for the row, where a per-piece
/// build would pay ~7 ms. A request from a non-zero position is one or two rows of a decode
/// step and is built here: caching those would be a table per position, not one per shape.
pub fn rope_tables_at(from: usize, rows: usize, hd: usize, base: f64) -> (Vec<f64>, Vec<f64>) {
    if hd / 2 == 0 || rows == 0 {
        return (Vec::new(), Vec::new());
    }
    if from == 0 && rows <= ROPE_MEMO_ROWS {
        return memo_prefix(rows, hd, base);
    }
    angles(from, rows, hd, base)
}

/// The most rows the memo keeps for one `(base, head width)` pair. Every caller's
/// prefix is a prompt or a wave window — 98 rows is the longest prompt a recognition piece
/// builds, its 95 plus the three ids a declared language adds — so this is a bound on a
/// shape nothing in the tree reaches, not a working limit: past it a table is simply built
/// and dropped.
const ROPE_MEMO_ROWS: usize = 512;

/// One key's prefix tables, `cos`/`sin` over positions `0..cos.len() / half`.
struct Prefix {
    base: f64,
    hd: usize,
    cos: Vec<f64>,
    sin: Vec<f64>,
}

/// The prefix tables this process has built, one entry per `(base, head width)`.
///
/// The key is the base and the head width as well as the row count, and it has to be:
/// the builder serves the recognition body and the talker (both `1e6` at a 128-wide
/// head, which is why they share an entry), the code predictor (`1e6`) and the wave
/// head (`1e4`), so a memo keyed on the rung or the row count alone would hand one of
/// them another's table and nothing would refuse it. The tables are f64 and are
/// retained for the process's lifetime — 98 KiB for the longest recognition prompt at
/// a 128-wide head — so [`crate::release_process_memory`] drops them
/// ([`clear_rope_memo`]) and the recognition call's ceiling counts them
/// ([`rope_memo_bytes`]).
static ROPE_MEMO: Mutex<Vec<Prefix>> = Mutex::new(Vec::new());

/// Positions `from..from + rows` of `base`'s table, `hd` values per row — the one
/// loop body, which the memo's own growth runs over the rows it is missing.
fn angles(from: usize, rows: usize, hd: usize, base: f64) -> (Vec<f64>, Vec<f64>) {
    let half = hd / 2;
    let mut cos = vec![0f64; rows * half];
    let mut sin = vec![0f64; rows * half];
    for r in 0..rows {
        let p = from + r;
        for i in 0..half {
            let theta = p as f64 / base.powf(2.0 * i as f64 / hd as f64);
            cos[r * half + i] = theta.cos();
            sin[r * half + i] = theta.sin();
        }
    }
    (cos, sin)
}

/// The first `rows` rows of `(hd, base)`'s prefix, grown in place when a longer one
/// is asked for and copied out at the caller's length.
fn memo_prefix(rows: usize, hd: usize, base: f64) -> (Vec<f64>, Vec<f64>) {
    let half = hd / 2;
    let mut memo = ROPE_MEMO.lock().unwrap_or_else(|e| e.into_inner());
    let at = memo
        .iter()
        .position(|p| p.hd == hd && p.base.to_bits() == base.to_bits());
    let at = at.unwrap_or_else(|| {
        memo.push(Prefix {
            base,
            hd,
            cos: Vec::new(),
            sin: Vec::new(),
        });
        memo.len() - 1
    });
    let cached = &mut memo[at];
    let have = cached.cos.len() / half;
    if have < rows {
        let (cos, sin) = angles(have, rows - have, hd, base);
        cached.cos.extend_from_slice(&cos);
        cached.sin.extend_from_slice(&sin);
    }
    (
        cached.cos[..rows * half].to_vec(),
        cached.sin[..rows * half].to_vec(),
    )
}

/// The bytes the rotary memo retains: an input the recognition call's memory ceiling
/// has to count, because they are resident for the process's lifetime and are not one
/// of the buffers a call holds.
pub fn rope_memo_bytes() -> u64 {
    let memo = ROPE_MEMO.lock().unwrap_or_else(|e| e.into_inner());
    memo.iter()
        .map(|p| (p.cos.capacity() + p.sin.capacity()) as u64 * 8)
        .sum()
}

/// Drop every memoised prefix — [`crate::release_process_memory`]'s host arm. The
/// next call rebuilds what it needs, so this is a cost, not a state change.
pub fn clear_rope_memo() {
    ROPE_MEMO.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

fn threefry2x32_20(c: (u32, u32), k: (u32, u32)) -> (u32, u32) {
    const KS_PARITY: u32 = 0x1BD1_1BDA;
    let ks = [k.0, k.1, k.0 ^ k.1 ^ KS_PARITY];
    let (mut x0, mut x1) = (c.0.wrapping_add(ks[0]), c.1.wrapping_add(ks[1]));
    let mix = |x0: &mut u32, x1: &mut u32, r: u32| {
        *x0 = x0.wrapping_add(*x1);
        *x1 = x1.rotate_left(r) ^ *x0;
    };
    for (i, group) in [
        [13u32, 15, 26, 6],
        [17, 29, 16, 24],
        [13, 15, 26, 6],
        [17, 29, 16, 24],
        [13, 15, 26, 6],
    ]
    .iter()
    .enumerate()
    {
        for r in group {
            mix(&mut x0, &mut x1, *r);
        }
        // Injection `i + 1`: the key words walk the schedule, and the round's own
        // number is added to the second word — exactly the shader's injections.
        x0 = x0.wrapping_add(ks[(i + 1) % 3]);
        x1 = x1.wrapping_add(ks[(i + 2) % 3]).wrapping_add(i as u32 + 1);
    }
    (x0, x1)
}

/// The engine's draw, on the host: temperature → softmax → top-k/top-p selection
/// → Gumbel-max over Threefry-2×32-20 — the arithmetic `Op::Sample` runs in its
/// shader, so the same logits and seed give the same id without a device trip.
pub fn draw(logits: &[f32], top_k: usize, top_p: f32, temperature: f32, seed: u64) -> usize {
    let inv_temp = 1.0 / temperature.max(1e-6);
    let mut p: Vec<f32> = logits.iter().map(|v| *v * inv_temp).collect();
    let m = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for v in p.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in p.iter_mut() {
        *v *= inv;
    }
    if top_k > 0 || (top_p < 1.0 && top_p > 0.0) {
        let k_limit = if top_k > 0 {
            top_k.min(p.len())
        } else {
            p.len()
        };
        // The repeated maximum the sampler used to scan for is a stable
        // descending order (`p` desc, then index asc): selecting the first
        // `k_limit` with a partial sort and sorting only those gives the same
        // prefix, and the top-p stop below cuts that prefix at the same place.
        let order = |a: &usize, b: &usize| {
            p[*b]
                .partial_cmp(&p[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(b))
        };
        let mut ranked: Vec<usize> = (0..p.len()).collect();
        if k_limit < ranked.len() {
            ranked.select_nth_unstable_by(k_limit, order);
            ranked.truncate(k_limit);
        }
        ranked.sort_unstable_by(order);
        let mut cum = 0f32;
        for &i in &ranked {
            let v = p[i];
            p[i] = -v - 1e-30;
            cum += v;
            if top_p < 1.0 && cum >= top_p {
                break;
            }
        }
        let mut new_sum = 0f32;
        for v in p.iter_mut() {
            if *v < 0.0 {
                *v = -*v - 1e-30;
                new_sum += *v;
            } else {
                *v = 0.0;
            }
        }
        let inv = 1.0 / new_sum.max(1e-12);
        for v in p.iter_mut() {
            *v *= inv;
        }
    }
    let raw = (seed as u32, (seed >> 32) as u32);
    let key = threefry2x32_20((0, 0), raw);
    let (mut best, mut picked) = (f32::NEG_INFINITY, 0usize);
    for (i, pr) in p.iter().enumerate() {
        if *pr <= 0.0 {
            continue;
        }
        let (r0, _) = threefry2x32_20((0, i as u32), key);
        let u = (r0 >> 8) as f32 / 16_777_216.0;
        let g = -(-u.max(1e-30).ln()).ln();
        let score = pr.ln() + g;
        if score > best {
            best = score;
            picked = i;
        }
    }
    picked
}

/// Write mono PCM16 WAV: `samples` at `rate` Hz.
pub fn write_wav16(path: &str, samples: &[f32], rate: u32) -> Result<()> {
    let mut bytes = Vec::with_capacity(44 + samples.len() * 2);
    let data_len = (samples.len() * 2) as u32;
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for &v in samples {
        let s = (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

/// A WAV's layout, read by one walk of its chunk list: what the reader decodes and what
/// the header counts, so the two cannot disagree about a file.
struct WavLayout {
    /// 1 = integer PCM, 3 = IEEE float — an extensible header's subformat resolved
    /// into one of the two.
    format: u16,
    channels: u16,
    rate: u32,
    /// The width one sample occupies in the container (16, 24 or 32 bits), which is
    /// the stride even when fewer of its bits carry audio.
    bits: u16,
    /// Where the `data` chunk's samples start, and how many bytes of them the file
    /// actually holds — the last `data` chunk, with its declared length clamped to the
    /// bytes present, so a streamed or over-declared length is read for what it has
    /// rather than refused for what it claims.
    from: u64,
    bytes: u64,
}

impl WavLayout {
    fn width(&self) -> u64 {
        u64::from(self.bits / 8)
    }

    fn frames(&self) -> u64 {
        self.bytes / (self.width() * u64::from(self.channels))
    }
}

/// The chunks a layout walk reads through: [`wav_mono`] hands it the whole file, and
/// [`wav_header`] a handle that seeks past the audio instead. Both see one parse.
trait Chunks {
    /// The bytes the source holds, in total.
    fn len(&self) -> u64;
    /// Read up to `into.len()` bytes from `at`, returning how many were read.
    fn read(&mut self, at: u64, into: &mut [u8]) -> usize;
}

impl Chunks for &[u8] {
    fn len(&self) -> u64 {
        (*self).len() as u64
    }

    fn read(&mut self, at: u64, into: &mut [u8]) -> usize {
        let from = at as usize;
        let n = into.len().min(self.len().saturating_sub(from));
        into[..n].copy_from_slice(&self[from..from + n]);
        n
    }
}

impl Chunks for std::fs::File {
    fn len(&self) -> u64 {
        self.metadata().map_or(0, |meta| meta.len())
    }

    fn read(&mut self, at: u64, into: &mut [u8]) -> usize {
        use std::io::{Seek as _, SeekFrom};
        if self.seek(SeekFrom::Start(at)).is_err() {
            return 0;
        }
        std::io::Read::read(self, into).unwrap_or(0)
    }
}

/// The highest rate a recorder writes; a header declaring more is refused rather than
/// converted, since a falling conversion's filter grows with the rate it starts from and
/// a damaged or hostile header must not buy a large tap table.
const MAX_RATE: u32 = 768_000;

/// The layout of `source`, walked once: the crate's defaults for a `fmt ` chunk the file
/// does not carry, the requirement that format and bit width agree, the rate a device
/// records, and the last `data` chunk.
fn wav_layout(source: &mut impl Chunks, path: &str) -> Result<WavLayout> {
    let total = source.len();
    let mut head = [0u8; 12];
    if total < 12
        || source.read(0, &mut head) != 12
        || &head[0..4] != b"RIFF"
        || &head[8..12] != b"WAVE"
    {
        return Err(anyhow::anyhow!("`{path}` is not a RIFF/WAVE file"));
    }
    let (mut format, mut channels, mut rate, mut bits) = (1u16, 1u16, 16_000u32, 16u16);
    let mut data: Option<(u64, u64)> = None;
    let mut at = 12u64;
    while at + 8 <= total {
        let mut chunk = [0u8; 8];
        if source.read(at, &mut chunk) != 8 {
            break;
        }
        let len = u64::from(u32::from_le_bytes(chunk[4..8].try_into().unwrap()));
        let from = at + 8;
        match &chunk[0..4] {
            b"fmt " if len >= 16 => {
                let mut fmt = [0u8; 40];
                if source.read(from, &mut fmt[..16]) == 16 {
                    format = u16::from_le_bytes(fmt[0..2].try_into().unwrap());
                    channels = u16::from_le_bytes(fmt[2..4].try_into().unwrap());
                    rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
                    bits = u16::from_le_bytes(fmt[14..16].try_into().unwrap());
                    if format == 0xFFFE
                        && len >= 40
                        && source.read(from + 16, &mut fmt[16..40]) == 24
                    {
                        // An extensible header names its format in a subformat GUID
                        // rather than in the tag: the tag is `0xFFFE` and the format is
                        // the GUID's first four bytes, with the standard tail behind it.
                        let tag = u32::from_le_bytes(fmt[24..28].try_into().unwrap());
                        let tail = &fmt[28..40];
                        if !matches!(tag, 1 | 3)
                            || tail
                                != [
                                    0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
                                    0x9B, 0x71,
                                ]
                        {
                            return Err(anyhow::anyhow!(
                                "`{path}` is extensible with a subformat that is not PCM or IEEE \
                                 float (subformat={tag})"
                            ));
                        }
                        format = tag as u16;
                    }
                }
            }
            b"data" => data = Some((from, len.min(total.saturating_sub(from)))),
            _ => {}
        }
        at = from.saturating_add(len + (len & 1));
    }
    let (from, bytes) = data.ok_or_else(|| anyhow::anyhow!("`{path}` has no data chunk"))?;
    if channels == 0 || !matches!((format, bits), (1, 16 | 24 | 32) | (3, 32)) {
        return Err(anyhow::anyhow!(
            "`{path}` is not 16-, 24- or 32-bit PCM or 32-bit float (format={format}, bits={bits}, \
             channels={channels})"
        ));
    }
    if rate == 0 {
        return Err(anyhow::anyhow!("`{path}` declares a zero sample rate"));
    }
    if rate > MAX_RATE {
        return Err(anyhow::anyhow!(
            "`{path}` declares {rate} Hz, above the {MAX_RATE} Hz a device records"
        ));
    }
    Ok(WavLayout {
        format,
        channels,
        rate,
        bits,
        from,
        bytes,
    })
}

/// The recording at `path` as one mono signal at `rate`, starting at output sample
/// `offset`, at most `max_samples` of them.
///
/// Every channel is used, as their equal-weight mean, so a stereo memo keeps both
/// sides instead of the left one. The forms a device writes are read: integer PCM of
/// 16, 24 or 32 bits and 32-bit float, under a plain or an extensible
/// (`WAVE_FORMAT_EXTENSIBLE`) header.
///
/// A recording already at `rate` is read frame for frame — which is what every
/// installed recording is, and why nothing measured on them moved. Any other rate is
/// converted once over the whole file by [`resample`] and the result is sliced, so a
/// window read here and a whole-file read agree sample for sample; a window of a
/// wideband file therefore converts the whole file, which no windowed read pays — the
/// recordings read in windows are 16 kHz — and which keeps the two reads equal.
pub fn wav_mono(path: &str, rate: u32, offset: usize, max_samples: usize) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    let layout = wav_layout(&mut &bytes[..], path)?;
    if rate == 0 {
        return Err(anyhow::anyhow!("`{path}` declares a zero sample rate"));
    }
    let data = bytes
        .get(layout.from as usize..(layout.from + layout.bytes) as usize)
        .unwrap_or(&[]);
    let (width, channels) = (layout.width() as usize, layout.channels as usize);
    let frames = layout.frames() as usize;
    let decode: fn(&[u8], usize) -> f32 = match (layout.format, layout.bits) {
        (3, _) => |d, at| f32::from_le_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]]),
        (_, 16) => |d, at| i16::from_le_bytes([d[at], d[at + 1]]) as f32 / 32768.0,
        (_, 24) => |d, at| {
            let v = i32::from_le_bytes([d[at], d[at + 1], d[at + 2], 0]) << 8 >> 8;
            v as f32 / 8_388_608.0
        },
        _ => |d, at| {
            i32::from_le_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]]) as f32 / 2_147_483_648.0
        },
    };
    let frame = |i: usize| -> f32 {
        let base = i * channels * width;
        let sum: f32 = (0..channels).map(|c| decode(data, base + c * width)).sum();
        sum / channels as f32
    };
    if frames == 0 {
        return Ok(Vec::new());
    }
    if layout.rate == rate {
        let count = max_samples.min(frames.saturating_sub(offset));
        return Ok((0..count).map(|o| frame(offset + o)).collect());
    }
    let whole: Vec<f32> = (0..frames).map(frame).collect();
    let mut converted = resample(&whole, layout.rate, rate);
    let start = offset.min(converted.len());
    converted.drain(..start);
    converted.truncate(max_samples);
    Ok(converted)
}

pub fn wav_mono_16k(path: &str, offset: usize, max_samples: usize) -> Result<Vec<f32>> {
    wav_mono(path, 16_000, offset, max_samples)
}

/// A WAV's declared sample rate and its sample frames, read from its `fmt ` and
/// `data` chunk headers — seeking past the chunks in between rather than reading the
/// audio — so a caller can refuse an input too large to hold before it holds it. The
/// walk is `wav_layout`, the same one the reader decodes with, so the count is the one
/// the read will produce for a recording already at the target rate, and the source's
/// own frames otherwise: the last `data` chunk, its declared length clamped to the bytes
/// the file holds.
pub fn wav_header(path: &str) -> Result<(u32, u64)> {
    let mut file = std::fs::File::open(path)?;
    let layout = wav_layout(&mut file, path)?;
    Ok((layout.rate, layout.frames()))
}

/// The passband edge of a conversion, as a fraction of the output's Nyquist: 7.5 kHz
/// for a 16 kHz output, with the stopband from 8 kHz.
const PASSBAND: f64 = 15.0 / 16.0;

/// The stopband attenuation the conversion is designed to.
const ATTENUATION_DB: f64 = 100.0;

/// The most phase rows the table keeps. A rate pair's fractional offsets repeat every
/// `to / gcd(from, to)` outputs, so the table is exact for every rate a device writes
/// (48 kHz one row, 24 kHz two, 44.1 kHz 160); a rate whose reduced denominator is
/// longer rounds each output's offset to the nearest of this many rows, an error of at
/// most 1/2048 of a sample.
const MAX_PHASE_ROWS: usize = 1024;

/// The modified Bessel function of the first kind, order zero, by its series — the
/// Kaiser window's shape.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let q = x * x / 4.0;
    for k in 1..64 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-18 {
            break;
        }
    }
    sum
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
    }
}

/// One decimating stage of a conversion.
struct Stage {
    from: u32,
    to: u32,
    /// The taps either side of an output's centre.
    half: usize,
    /// The fractional offsets the table holds, one row each.
    rows: usize,
    /// `rows` rows of `2 * half + 1` taps; row `r` is the kernel at offset `r / rows`,
    /// normalised to unit gain at DC.
    taps: Vec<f32>,
    /// How many samples the conversion produces, so the first sample's timebase is kept.
    out_len: usize,
}

/// The one decimating stage `n` samples at `from` are converted through: a low-pass
/// whose transition sits between [`PASSBAND`] and the output's Nyquist, its length the
/// Kaiser design's for [`ATTENUATION_DB`] over that transition — 617 taps for
/// 48 -> 16 kHz, 309 for 24 -> 16 kHz.
fn stage(n: usize, from: u32, to: u32) -> Stage {
    let pass = f64::from(to) / 2.0 * PASSBAND;
    let stop = f64::from(to) / 2.0;
    let width = 2.0 * std::f64::consts::PI * (stop - pass) / f64::from(from);
    let half = ((((ATTENUATION_DB - 8.0) / (2.285 * width)) / 2.0).ceil() as usize).max(1);
    let rows = (to / gcd(from, to)).min(MAX_PHASE_ROWS as u32) as usize;
    Stage {
        from,
        to,
        half,
        rows,
        taps: phase_taps(half, (pass + stop) / 2.0 / f64::from(from), rows),
        out_len: (n * to as usize).div_ceil(from as usize),
    }
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// `rows` rows of `2 * half + 1` Kaiser-windowed sinc taps for a low-pass at `cutoff`
/// (cycles per input sample), each row normalised so DC passes at exactly one.
fn phase_taps(half: usize, cutoff: f64, rows: usize) -> Vec<f32> {
    let n = 2 * half + 1;
    let beta = 0.1102 * (ATTENUATION_DB - 8.7);
    let norm = bessel_i0(beta);
    let mut out = vec![0f32; rows * n];
    for row in 0..rows {
        let frac = row as f64 / rows as f64;
        let mut sum = 0f64;
        for j in 0..n {
            let x = j as f64 - half as f64 - frac;
            let t = x / half as f64;
            let window = if t.abs() >= 1.0 {
                0.0
            } else {
                bessel_i0(beta * (1.0 - t * t).sqrt()) / norm
            };
            let tap = 2.0 * cutoff * sinc(2.0 * cutoff * x) * window;
            out[row * n + j] = tap as f32;
            sum += tap;
        }
        for j in 0..n {
            out[row * n + j] = (f64::from(out[row * n + j]) / sum) as f32;
        }
    }
    out
}

/// The conversion: output `o` sits at input position `o * from / to`, and its taps are
/// centred there — the kernel is evaluated at the output's own offset, so the
/// conversion has no group delay and a recording keeps every mark it had. Positions
/// outside the input read the nearest edge sample, which is what keeps DC and level
/// intact at the ends instead of fading them in.
fn stage_out(input: &[f32], stage: &Stage) -> Vec<f32> {
    let n = 2 * stage.half + 1;
    let step = f64::from(stage.from) / f64::from(stage.to);
    let len = input.len() as isize;
    let mut out = Vec::with_capacity(stage.out_len);
    for o in 0..stage.out_len {
        let position = o as f64 * step;
        let centre = position.floor();
        let row = ((position - centre) * stage.rows as f64).round() as usize % stage.rows;
        let taps = &stage.taps[row * n..row * n + n];
        let first = centre as isize - stage.half as isize;
        // The interior reads a contiguous window, so only the ends — where the window
        // would leave the input — pay a clamp per tap.
        out.push(if first >= 0 && first + n as isize <= len {
            let window = &input[first as usize..first as usize + n];
            taps.iter().zip(window).map(|(tap, v)| tap * v).sum()
        } else {
            let mut sum = 0f32;
            for (j, tap) in taps.iter().enumerate() {
                let i = (first + j as isize).clamp(0, len - 1) as usize;
                sum += tap * input[i];
            }
            sum
        });
    }
    out
}

/// `samples` at `from` brought to `to`.
///
/// A rate that falls is a band-limited conversion: a low-pass flat to 7.5 kHz with
/// its stopband from 8 kHz — `PASSBAND` of the output's Nyquist — applied before any
/// sample is dropped, so nothing above the output's Nyquist folds back into the
/// speech. The kernel is a Kaiser-windowed sinc evaluated at each output's own
/// position (`stage_out`), so the conversion has no group delay. A rate that rises
/// keeps the linear interpolation this crate has always used: it drops nothing, so
/// nothing can fold.
///
/// Measured on the installed wideband recording (`asr-samples/goldsworthy-48k-en.wav`,
/// 2,891,646 bytes, sha256 55ac7bfd…, 30.12 s of 48 kHz English speech whose band
/// above 8 kHz is live and about 22 dB below the midband), taking its first five
/// seconds: the energy a conversion leaves in the output from input content above
/// 8 kHz, against a properly filtered conversion of the same recording, was −17.0 dB
/// keeping every third sample and is −131.3 dB here — the floor of the f32 arithmetic;
/// with a synthetic high band added at −20 dB, the level speech carries, −15.2 dB
/// becomes −131.2 dB. The passband is within 0.0001 dB to 7.4 kHz, a tone at 8.2 kHz
/// comes out at −106.3 dB and one at 22 kHz at −141.2 dB — every stopband tone at
/// least 100 dB down at 24, 22.05, 32 and 44.1 kHz too — a burst's energy centroid does
/// not move, and ten seconds of 48 kHz converts in 60 ms on one M3 Pro. The stand's
/// rows pay none of it — every recording they read is 16 kHz, where nothing is filtered
/// at all — but the wake bench does: its 1956 clips are rendered at 24 kHz and every one
/// of them is converted here.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || from == 0 || to == 0 || samples.is_empty() {
        return samples.to_vec();
    }
    if from < to {
        // A conversion that drops nothing cannot fold: upsampling keeps the linear
        // interpolation this crate has always used, and the speaker encoder's lift of a
        // 16 kHz recording to 24 kHz stays bit for bit what it was.
        let step = from as f64 / to as f64;
        let out_len = (samples.len() as f64 / step).ceil() as usize;
        let mut out = Vec::with_capacity(out_len);
        for o in 0..out_len {
            let src = o as f64 * step;
            let i = src.floor() as usize;
            if i >= samples.len() {
                break;
            }
            let frac = (src - i as f64) as f32;
            let s = if i + 1 < samples.len() {
                samples[i] * (1.0 - frac) + samples[i + 1] * frac
            } else {
                samples[i]
            };
            out.push(s);
        }
        return out;
    }
    let stage = stage(samples.len(), from, to);
    stage_out(samples, &stage)
}

fn mel_filters_slaney(bins: usize, n_freq: usize, sample_rate: f64, f_max: f64) -> Vec<f32> {
    // librosa.filters.mel(htk=False, norm="slaney"), the reference's filter bank.
    let mel = |f: f64| {
        if f < 1000.0 {
            3.0 * f / 200.0
        } else {
            15.0 + 27.0 * (f / 1000.0).ln() / 6.4f64.ln()
        }
    };
    let hz = |m: f64| {
        if m < 15.0 {
            200.0 * m / 3.0
        } else {
            1000.0 * (6.4f64.ln() * (m - 15.0) / 27.0).exp()
        }
    };
    let (m_lo, m_hi) = (mel(0.0), mel(f_max));
    let points: Vec<f64> = (0..bins + 2)
        .map(|i| hz(m_lo + (m_hi - m_lo) * i as f64 / (bins + 1) as f64))
        .collect();
    let mut fb = vec![0f32; n_freq * bins];
    for m in 0..bins {
        let (lo, mid, hi) = (points[m], points[m + 1], points[m + 2]);
        let area = if hi > lo { 2.0 / (hi - lo) } else { 0.0 };
        for f in 0..n_freq {
            let freq = f as f64 * sample_rate / ((n_freq - 1) * 2) as f64;
            let v = if freq >= lo && freq <= mid {
                (freq - lo) / (mid - lo)
            } else if freq > mid && freq <= hi {
                (hi - freq) / (hi - mid)
            } else {
                0.0
            };
            fb[f * bins + m] = (v * area) as f32;
        }
    }
    fb
}

/// 24 kHz log-mel for the speaker encoder: the reference's `mel_spectrogram`
/// (n_fft 1024, hop 256, 128 bins, 0–12 kHz, reflect padding, Slaney filters,
/// amplitude `sqrt(re²+im²+1e-9)` before the filter bank, natural log). This is a
/// separate front from [`crate::graphs::MelStage`]: that one is HTK/power for the
/// recognition encoder.
pub fn mel_24k(samples: &[f32]) -> (Vec<f32>, usize) {
    const N: usize = 1024;
    const HOP: usize = 256;
    const BINS: usize = 128;
    let pad = 384usize;
    let mut padded = vec![0f32; samples.len() + 2 * pad];
    for i in 0..padded.len() {
        let src = i as isize - pad as isize;
        let j = if src < 0 {
            (-src) as usize
        } else if src as usize >= samples.len() {
            2 * samples.len() - 2 - src as usize
        } else {
            src as usize
        };
        padded[i] = samples[j.min(samples.len() - 1)];
    }
    let frames = (padded.len().saturating_sub(N)) / HOP + 1;
    let window: Vec<f32> = (0..N)
        .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N as f64).cos()) as f32)
        .collect();
    let n_freq = N / 2 + 1;
    let fb = mel_filters_slaney(BINS, n_freq, 24_000.0, 12_000.0);
    let mut out = vec![0f32; BINS * frames];
    for t in 0..frames {
        let mut re = vec![0f32; n_freq];
        let mut im = vec![0f32; n_freq];
        for k in 0..n_freq {
            let mut sr = 0f32;
            let mut si = 0f32;
            for i in 0..N {
                let a = 2.0 * std::f64::consts::PI * k as f64 * i as f64 / N as f64;
                let x = padded[t * HOP + i] * window[i];
                sr += x * a.cos() as f32;
                si -= x * a.sin() as f32;
            }
            re[k] = sr;
            im[k] = si;
        }
        for m in 0..BINS {
            let mut sum = 0f32;
            for k in 0..n_freq {
                sum += (re[k] * re[k] + im[k] * im[k] + 1e-9).sqrt() * fb[k * BINS + m];
            }
            out[m * frames + t] = sum.max(1e-5).ln();
        }
    }
    (out, frames)
}

#[cfg(test)]
mod tests {
    use super::{resample, wav_header, write_wav16};

    /// A temp path no other test in this module can be holding: the pid alone does not
    /// make one, since the module already has a pid-only name.
    fn temp_wav(tag: &str) -> String {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos());
        std::env::temp_dir()
            .join(format!("mahbot-{tag}-{}-{nanos}.wav", std::process::id()))
            .display()
            .to_string()
    }

    /// A WAV written by hand, in the forms `write_wav16` does not produce: `format` 1
    /// (PCM) with `bits` 16/24/32 or 3 (float) with 32, `channels` interleaved, and
    /// `extensible` for a `WAVE_FORMAT_EXTENSIBLE` header carrying the same samples.
    fn write_wav(
        path: &str,
        rate: u32,
        channels: u16,
        bits: u16,
        format: u16,
        extensible: bool,
        samples: &[f32],
    ) {
        let width = usize::from(bits / 8);
        let data_len = (samples.len() * width) as u32;
        let fmt_len: u32 = if extensible { 40 } else { 16 };
        let mut bytes = Vec::with_capacity(12 + 8 + fmt_len as usize + 8 + data_len as usize);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(4 + 8 + fmt_len + 8 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&fmt_len.to_le_bytes());
        bytes.extend_from_slice(&(if extensible { 0xFFFE } else { format }).to_le_bytes());
        bytes.extend_from_slice(&channels.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        let block_align = channels * bits / 8;
        bytes.extend_from_slice(&(rate * u32::from(block_align)).to_le_bytes());
        bytes.extend_from_slice(&block_align.to_le_bytes());
        bytes.extend_from_slice(&bits.to_le_bytes());
        if extensible {
            bytes.extend_from_slice(&22u16.to_le_bytes());
            bytes.extend_from_slice(&bits.to_le_bytes());
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes.extend_from_slice(&u32::from(format).to_le_bytes());
            bytes.extend_from_slice(&[
                0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
            ]);
        }
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        for &v in samples {
            match (format, bits) {
                (3, 32) => bytes.extend_from_slice(&v.to_le_bytes()),
                (_, 16) => {
                    let s = (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
                    bytes.extend_from_slice(&s.to_le_bytes());
                }
                (_, 24) => {
                    let s = (v * 8_388_608.0).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
                    bytes.extend_from_slice(&s.to_le_bytes()[..3]);
                }
                _ => {
                    let s = (f64::from(v) * 2_147_483_648.0).round() as i64;
                    let s = s.clamp(-2_147_483_648, 2_147_483_647) as i32;
                    bytes.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
        std::fs::write(path, bytes).expect("a hand-written wav");
    }

    /// The header a caller refuses from reads the same length the reader will
    /// produce, without the audio — and refuses only what the reader would refuse.
    #[test]
    fn a_wav_header_reports_what_the_reader_will_see() {
        let path = std::env::temp_dir().join(format!("mahbot-header-{}.wav", std::process::id()));
        let name = path.display().to_string();
        let samples: Vec<f32> = (0..8_000).map(|i| (i % 17) as f32 / 17.0).collect();
        write_wav16(&name, &samples, 16_000).expect("a temporary wav");
        let header = wav_header(&name);
        // The reader's own answer for the same file, so the two cannot drift.
        let read = super::wav_mono_16k(&name, 0, usize::MAX).expect("a readable wav");
        assert_eq!(header.unwrap(), (16_000, read.len() as u64));

        // `write_wav16`'s layout: `fmt ` at 12 (8 header + 16 body), `data` at 36.
        let pristine = std::fs::read(&path).expect("the wav just written");
        let fmt_at = 12usize;
        let data_at = fmt_at + 8 + 16;
        let rate_at = fmt_at + 8 + 4;

        // `fmt ` after `data`: the reader walks the whole chunk list and takes the last
        // `data` chunk, so the header must too rather than refusing at the first one.
        let mut reordered = pristine.clone();
        let fmt: Vec<u8> = reordered.drain(fmt_at..data_at).collect();
        reordered.extend_from_slice(&fmt);
        std::fs::write(&path, &reordered).expect("the reordered wav");
        assert_eq!(
            wav_header(&name).unwrap(),
            (16_000, 8_000),
            "a data chunk before the format is measured, not refused"
        );

        // The three refusals the reader makes, made here too.
        std::fs::write(&path, b"not a wav at all").expect("a stub");
        assert!(wav_header(&name).is_err(), "not RIFF/WAVE");
        let mut no_data = pristine.clone();
        no_data[data_at..data_at + 4].copy_from_slice(b"junk");
        std::fs::write(&path, &no_data).expect("a wav with no data chunk");
        assert!(wav_header(&name).is_err(), "no data chunk");
        let mut zero_rate = pristine.clone();
        zero_rate[rate_at..rate_at + 4].copy_from_slice(&0u32.to_le_bytes());
        std::fs::write(&path, &zero_rate).expect("a wav with no rate");
        assert!(wav_header(&name).is_err(), "a zero sample rate");
        let mut absurd_rate = pristine.clone();
        absurd_rate[rate_at..rate_at + 4].copy_from_slice(&4_000_000_000u32.to_le_bytes());
        std::fs::write(&path, &absurd_rate).expect("a wav with an absurd rate");
        assert!(
            wav_header(&name).is_err() && super::wav_mono_16k(&name, 0, usize::MAX).is_err(),
            "a rate above the one a device records is refused, not converted"
        );

        // A `data` chunk that declares more than the file holds — a streamed or corrupt
        // length — is read for what it has in both: the audio is not silently dropped
        // because the header claimed frames the reader will not produce.
        let data_len_at = data_at + 4;
        for declared in [0xFFFF_FFFFu32, 8_000 * 2 * 4] {
            let mut over = pristine.clone();
            over[data_len_at..data_len_at + 4].copy_from_slice(&declared.to_le_bytes());
            std::fs::write(&path, &over).expect("an over-declared wav");
            let read = super::wav_mono_16k(&name, 0, usize::MAX).expect("a readable wav");
            assert_eq!(
                wav_header(&name).unwrap(),
                (16_000, read.len() as u64),
                "a declared length of {declared} bytes is clamped to the file, in the header and \
                 in the read alike"
            );
            assert_eq!(read.len(), 8_000, "and every sample the file holds is read");
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn the_same_rate_returns_the_input_unchanged() {
        let samples = [0.25f32, -0.5, 1.0, 0.0];
        assert_eq!(resample(&samples, 16_000, 16_000), samples);
    }

    /// A conversion keeps the count and the timebase: `ceil(n · to / from)` outputs,
    /// unity gain at DC with no fade at the ends, and a burst's energy centroid where
    /// the recording had it — no group delay.
    #[test]
    fn a_conversion_keeps_the_sample_count_and_the_timebase() {
        for (from, n, want) in [
            (48_000u32, 48_000usize, 16_000usize),
            (48_000, 48_001, 16_001),
            (24_000, 24_000, 16_000),
            (44_100, 44_100, 16_000),
        ] {
            let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
            assert_eq!(
                resample(&x, from, 16_000).len(),
                want,
                "{n} samples at {from}"
            );
        }

        let dc = vec![0.25f32; 4_800];
        let out = resample(&dc, 48_000, 16_000);
        for (i, v) in out.iter().enumerate().skip(200).take(out.len() - 400) {
            assert!((v - 0.25).abs() < 1e-6, "DC at {i} is {v}");
        }

        let rate = 48_000u32;
        let burst: Vec<f32> = (0..rate as usize)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                if (0.4..0.6).contains(&t) {
                    (0.5 * (2.0 * std::f64::consts::PI * 1_000.0 * t).sin()) as f32
                } else {
                    0.0
                }
            })
            .collect();
        let centroid = |x: &[f32], rate: u32| -> f64 {
            let (mut energy, mut moment) = (0f64, 0f64);
            for (i, v) in x.iter().enumerate() {
                let e = f64::from(*v) * f64::from(*v);
                energy += e;
                moment += e * i as f64 / f64::from(rate);
            }
            moment / energy
        };
        let out = resample(&burst, rate, 16_000);
        let (before, after) = (centroid(&burst, rate), centroid(&out, 16_000));
        assert!(
            (before - after).abs() < 0.000_05,
            "the burst's centroid moved {before} -> {after}"
        );
    }

    /// The passband is flat to 7.4 kHz and everything from 8 kHz is at least 95 dB down
    /// (measured: −106 dB at the 8.2 kHz transition sample), at every rate a device
    /// records at — the reading the doc comment on `resample` quotes. 24 kHz is the rate
    /// every wake clip is rendered at and then converted from, so its own stopband edge
    /// is checked here.
    #[test]
    fn the_passband_is_flat_and_the_stopband_is_rejected() {
        let amplitude = 0.5f64;
        let rms = |x: &[f32]| -> f64 {
            let interior = &x[400..x.len() - 400];
            (interior
                .iter()
                .map(|v| f64::from(*v) * f64::from(*v))
                .sum::<f64>()
                / interior.len() as f64)
                .sqrt()
        };
        let reference = amplitude / 2f64.sqrt();
        for rate in [48_000u32, 44_100, 32_000, 24_000, 22_050] {
            let tone = |hz: f64| -> Vec<f32> {
                (0..rate as usize / 2)
                    .map(|i| {
                        let t = i as f64 / f64::from(rate);
                        (amplitude * (2.0 * std::f64::consts::PI * hz * t).sin()) as f32
                    })
                    .collect()
            };
            for hz in [100.0, 1_000.0, 2_000.0, 4_000.0, 6_000.0, 7_000.0, 7_400.0] {
                let db = 20.0 * (rms(&resample(&tone(hz), rate, 16_000)) / reference).log10();
                assert!(db.abs() < 0.01, "{rate} Hz: {hz} Hz comes out at {db} dB");
            }
            for hz in [
                8_200.0, 9_000.0, 10_000.0, 12_000.0, 16_000.0, 20_000.0, 22_000.0,
            ] {
                if hz * 2.0 >= f64::from(rate) {
                    continue;
                }
                let db = 20.0 * (rms(&resample(&tone(hz), rate, 16_000)) / reference).log10();
                assert!(db < -95.0, "{rate} Hz: {hz} Hz comes out only {db} dB down");
            }
        }
    }

    /// A high band does not fold into a converted tone — [`fold`] on a signal no file is
    /// needed for, so the gate runs on a tree with no models installed.
    #[test]
    fn a_high_band_does_not_fold_into_a_converted_tone() {
        let sine = |hz: f64, t: f64| (2.0 * std::f64::consts::PI * hz * t).sin();
        let x: Vec<f32> = (0..48_000)
            .map(|i| {
                let t = i as f64 / 48_000.0;
                (0.5 * sine(1_000.0, t)
                    + 0.01 * (sine(9_500.0, t) + sine(12_000.0, t) + sine(20_000.0, t)))
                    as f32
            })
            .collect();
        let (before, after) = fold(&x);
        assert!(before > -40.0, "the old reader folds only {before} dB down");
        assert!(after < -120.0, "the conversion folds only {after} dB down");
    }

    /// The forms a device writes are read — integer PCM of 16, 24 and 32 bits and 32-bit
    /// float, under a plain or an extensible header, at the stride the container width
    /// implies — and every channel of a multi-channel memo is kept, as their equal-weight
    /// mean.
    #[test]
    fn the_forms_a_device_writes_are_read() {
        let values: Vec<f32> = (0..1_000).map(|i| i as f32 / 1_000.0 - 0.5).collect();
        let quantised = |v: f32, bits: u16| -> f32 {
            match bits {
                16 => (v * 32768.0).round() as i16 as f32 / 32768.0,
                24 => (v * 8_388_608.0).round() as i32 as f32 / 8_388_608.0,
                _ => ((f64::from(v) * 2_147_483_648.0).round() as i64) as f32 / 2_147_483_648.0,
            }
        };
        for (bits, format) in [(16u16, 1u16), (24, 1), (32, 1), (32, 3)] {
            for extensible in [false, true] {
                let what = format!("{bits}-bit format {format}, extensible={extensible}");
                let name = temp_wav("mono");
                write_wav(&name, 48_000, 1, bits, format, extensible, &values);
                let read = super::wav_mono(&name, 48_000, 0, usize::MAX).expect("a readable wav");
                assert_eq!(
                    wav_header(&name).unwrap(),
                    (48_000, values.len() as u64),
                    "{what}: the stride is the container's width"
                );
                std::fs::remove_file(&name).ok();
                assert_eq!(read.len(), values.len(), "{what}");
                if format == 3 {
                    assert_eq!(read, values, "{what} is exact");
                    continue;
                }
                for (i, (a, b)) in read.iter().zip(&values).enumerate() {
                    let want = quantised(*b, bits);
                    assert!(
                        (a - want).abs() < 1e-6,
                        "{what}: sample {i} is {a}, not {want}"
                    );
                }
            }
        }

        // Both sides of a memo, equally weighted: the old reader took channel 0 and
        // answered 0.5 where the mean is 0.125.
        let memo: Vec<f32> = [0.5, -0.25].repeat(1_000);
        for (bits, format) in [(16u16, 1u16), (24, 1), (32, 1), (32, 3)] {
            for extensible in [false, true] {
                let what = format!("{bits}-bit stereo, format {format}, extensible={extensible}");
                let name = temp_wav("memo");
                write_wav(&name, 16_000, 2, bits, format, extensible, &memo);
                let read = super::wav_mono_16k(&name, 0, usize::MAX).expect("a readable wav");
                std::fs::remove_file(&name).ok();
                assert_eq!(read.len(), 1_000, "{what}");
                for (i, v) in read.iter().enumerate() {
                    assert!((v - 0.125).abs() <= 1e-6, "{what}: frame {i} is {v}");
                }
            }
        }
    }

    /// A file at another rate is converted once over the whole file and sliced, so a
    /// window read is a slice of a whole-file read, and the read is the conversion of the
    /// file's own samples — the branch that makes a wideband file readable at all.
    #[test]
    fn a_wideband_file_is_converted_once_and_sliced() {
        let rate = 24_000u32;
        let file: Vec<f32> = (0..24_000)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                (0.5 * (std::f64::consts::TAU * 440.0 * t).sin()) as f32
            })
            .collect();
        let name = temp_wav("wideband");
        write_wav(&name, rate, 1, 16, 1, false, &file);
        let whole = super::wav_mono_16k(&name, 0, usize::MAX).expect("a readable wav");
        let stored: Vec<f32> = file
            .iter()
            .map(|v| (v * 32768.0).round() as i16 as f32 / 32768.0)
            .collect();
        assert_eq!(
            whole.len(),
            16_000,
            "a 24 kHz second is two thirds of one at 16 kHz"
        );
        for (i, (a, b)) in whole
            .iter()
            .zip(&resample(&stored, rate, 16_000))
            .enumerate()
        {
            assert_eq!(
                a, b,
                "sample {i} is not the conversion of the file's own samples"
            );
        }
        for (offset, count) in [(0usize, 1_000usize), (1_000, 1_000), (15_000, 1_000)] {
            let window = super::wav_mono_16k(&name, offset, count).expect("a readable wav");
            assert_eq!(
                window,
                whole[offset..offset + count],
                "the window at {offset}"
            );
        }
        std::fs::remove_file(&name).ok();
    }

    /// A recording already at the target rate is not filtered at all: the read is the
    /// file's own frames through the arithmetic the reader has always used.
    #[test]
    fn a_sixteen_kilohertz_recording_reads_as_it_always_has() {
        let path = crate::paths::asr_samples().join("ru-a1.wav");
        if !path.is_file() {
            eprintln!("skipped: {} is not installed", path.display());
            return;
        }
        let name = path.display().to_string();
        let read = super::wav_mono_16k(&name, 0, usize::MAX).expect("an installed recording");
        let bytes = std::fs::read(&path).expect("the recording just resolved");
        let mut at = 12usize;
        let (from, len) = loop {
            let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
            if &bytes[at..at + 4] == b"data" {
                break (at + 8, len.min(bytes.len() - at - 8));
            }
            at += 8 + len + (len & 1);
        };
        let old: Vec<f32> = bytes[from..from + len]
            .chunks_exact(2)
            .map(|s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0)
            .collect();
        assert_eq!(read.len(), old.len(), "every frame, and no more");
        for (i, (a, b)) in read.iter().zip(&old).enumerate() {
            assert_eq!(a, b, "sample {i} moved");
        }
        assert!(read.len() > 100_000, "a truncated read would pass");
    }

    /// A single-stage 120 dB Kaiser low-pass with `pass`/`stop` in hertz at 48 kHz, the
    /// reference the conversion is judged against. Deliberately not the conversion's own
    /// design — one stage instead of two, 120 dB instead of 80, and edges a few hundred
    /// hertz away — so the ratio is not the implementation measuring itself.
    fn brick(input: &[f32], pass: f64, stop: f64) -> Vec<f32> {
        let rate = 48_000.0f64;
        let width = 2.0 * std::f64::consts::PI * (stop - pass) / rate;
        let half = (((120.0 - 8.0) / (2.285 * width)) / 2.0).ceil() as usize;
        let n = 2 * half + 1;
        let cutoff = (pass + stop) / 2.0 / rate;
        let beta = 0.1102 * (120.0 - 8.7);
        let norm = super::bessel_i0(beta);
        let raw: Vec<f64> = (0..n)
            .map(|j| {
                let x = j as f64 - half as f64;
                let t = x / half as f64;
                let window = if t.abs() >= 1.0 {
                    0.0
                } else {
                    super::bessel_i0(beta * (1.0 - t * t).sqrt()) / norm
                };
                2.0 * cutoff * super::sinc(2.0 * cutoff * x) * window
            })
            .collect();
        let sum: f64 = raw.iter().sum();
        let taps: Vec<f64> = raw.iter().map(|t| t / sum).collect();
        let len = input.len() as isize;
        (0..input.len())
            .map(|i| {
                let sum: f64 = (0..n)
                    .map(|j| {
                        let k =
                            (i as isize + j as isize - half as isize).clamp(0, len - 1) as usize;
                        taps[j] * f64::from(input[k])
                    })
                    .sum();
                sum as f32
            })
            .collect()
    }

    /// The ticket's one fold reading: what a conversion leaves in the output from the
    /// signal's own band above 8 kHz, as energy against a properly filtered conversion of
    /// the same signal. The signal is 48 kHz. `allowed` is that conversion's energy after the same decimation —
    /// what a conversion may leave — so keeping every third sample states the old reader
    /// and [`resample`] states the conversion, on one definition. Both ends are trimmed by
    /// 20 ms: a brick-wall reference has a start-up transient of its own, and reading it
    /// would measure the reference rather than the fold.
    fn fold(signal: &[f32]) -> (f64, f64) {
        let energy = |v: &[f32]| -> f64 { v.iter().map(|s| f64::from(*s) * f64::from(*s)).sum() };
        let decimate = |v: &[f32]| -> Vec<f32> { v.iter().copied().step_by(3).collect() };
        let interior = |v: &[f32]| -> Vec<f32> { v[320..v.len() - 320].to_vec() };
        let allowed = energy(&interior(&decimate(&brick(signal, 7_400.0, 7_900.0))));
        let high: Vec<f32> = signal
            .iter()
            .zip(&brick(signal, 8_200.0, 8_700.0))
            .map(|(a, b)| a - b)
            .collect();
        (
            10.0 * (energy(&interior(&decimate(&high))) / allowed).log10(),
            10.0 * (energy(&interior(&resample(&high, 48_000, 16_000))) / allowed).log10(),
        )
    }

    /// The evidence: the installed wideband recording's own band above 8 kHz, as the
    /// energy a conversion leaves in the output against a properly filtered conversion —
    /// keeping every third sample folds it in, the conversion does not. Its first five
    /// seconds, the span the doc comment on `resample` quotes: a brick-wall reference
    /// costs 751 taps a sample, and the property is the same over any span of speech.
    /// Hand-run, since it needs the provisioned recording and a few seconds of arithmetic
    /// the fixture-free `a_high_band_does_not_fold_into_a_converted_tone` already gates.
    #[test]
    #[ignore = "reads the provisioned 48 kHz recording; run with --ignored"]
    fn the_installed_wideband_recording_folds_its_high_band_no_more() {
        use sha2::{Digest as _, Sha256};

        let path = crate::paths::asr_samples().join("goldsworthy-48k-en.wav");
        if !path.is_file() {
            eprintln!("skipped: {} is not installed", path.display());
            return;
        }
        let name = path.display().to_string();
        let bytes = std::fs::read(&path).expect("the recording just resolved");
        let digest = format!("{:x}", Sha256::digest(&bytes));
        assert_eq!(
            (bytes.len(), digest.as_str()),
            (
                2_891_646,
                "55ac7bfdd237a40a56387bede0f5a7902b40e1c8c01adf4a94e77bd36499ca16"
            ),
            "`{name}` is not the pinned recording"
        );
        let mut x = super::wav_mono(&name, 48_000, 0, 240_000).expect("an installed recording");
        let rms = |v: &[f32]| -> f64 {
            (v.iter().map(|s| f64::from(*s) * f64::from(*s)).sum::<f64>() / v.len() as f64).sqrt()
        };

        let (before, after) = fold(&x);
        println!(
            "as installed: {before:.1} dB keeping every third sample, {after:.1} dB converted"
        );
        check(before, after, "as installed");

        // A high band at the level speech carries: 64 tones over 10–22 kHz at a fixed
        // seed's phases, scaled to a tenth of the midband's RMS.
        let mut seed = 0xDEAD_BEEFu32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            f64::from(seed) / 4_294_967_296.0
        };
        let tones: Vec<(f64, f64)> = (0..64)
            .map(|k| {
                let hz = 10_000.0 * (22_000.0f64 / 10_000.0).powf(k as f64 / 63.0);
                (hz, next() * std::f64::consts::TAU)
            })
            .collect();
        let raw: Vec<f32> = (0..x.len())
            .map(|i| {
                let t = i as f64 / 48_000.0;
                tones
                    .iter()
                    .map(|(hz, phase)| (std::f64::consts::TAU * hz * t + phase).sin())
                    .sum::<f64>() as f32
            })
            .collect();
        let midband = rms(&brick(&x, 7_400.0, 7_900.0));
        let scale = 0.1 * midband / rms(&raw);
        for (v, band) in x.iter_mut().zip(&raw) {
            *v += (scale * f64::from(*band)) as f32;
        }
        let (before, after) = fold(&x);
        println!(
            "with a synthetic high band: {before:.1} dB keeping every third sample, {after:.1} dB converted"
        );
        check(before, after, "with a synthetic high band");
    }

    /// The two readings must show a live high band folded in by the old reader and
    /// nothing folded in by the conversion.
    fn check(before: f64, after: f64, what: &str) {
        assert!(
            before > -25.0,
            "{what}: the high band is not live ({before} dB)"
        );
        assert!(
            after < -120.0,
            "{what}: the conversion folds its high band in ({after} dB)"
        );
    }

    /// The rotary memo's key is the base and the head width as well as the rows: the
    /// builder is shared by the recognition body, the talker and the wave head, so a
    /// prefix served from another key's entry is a wrong table that nothing refuses.
    /// The rows are not the key, which is why a shorter request is the entry's own first
    /// rows and a longer one grows it.
    #[test]
    fn the_rotary_memo_is_keyed_by_base_and_head_width() {
        let fresh = |from: usize, rows: usize, hd: usize, base: f64| {
            super::clear_rope_memo();
            super::rope_tables_at(from, rows, hd, base)
        };
        let (long, other_base, other_hd, tail) = (
            fresh(0, 7, 8, 1e6),
            fresh(0, 7, 8, 1e4),
            fresh(0, 7, 4, 1e6),
            fresh(5, 2, 8, 1e6),
        );
        // A short prefix first, so every request below finds an entry to grow or read.
        super::clear_rope_memo();
        assert_eq!(super::rope_tables_at(0, 3, 8, 1e6).0.len(), 3 * 4);
        assert_eq!(
            super::rope_tables_at(0, 7, 8, 1e6),
            long,
            "the grown prefix"
        );
        assert_eq!(
            super::rope_tables_at(0, 7, 8, 1e4),
            other_base,
            "the base is part of the key"
        );
        assert_eq!(
            super::rope_tables_at(0, 7, 4, 1e6),
            other_hd,
            "the head width is part of the key"
        );
        assert_eq!(
            super::rope_tables_at(5, 2, 8, 1e6),
            tail,
            "a non-zero start is not a prefix and is not memoised"
        );
        let (cos, sin) = super::rope_tables_at(0, 2, 8, 1e6);
        assert_eq!(
            (cos, sin),
            (long.0[..2 * 4].to_vec(), long.1[..2 * 4].to_vec()),
            "a shorter request is the entry's own first rows"
        );
        super::clear_rope_memo();
    }
}
