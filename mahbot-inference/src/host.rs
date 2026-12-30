// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! WAV reading and writing, resampling, the mel filterbanks, the threefry PRNG, logit selection
//! and the RoPE memo.

use std::path::Path;
use std::sync::Mutex;

use anyhow::{Result, bail};

/// The rotation's tables for `rows` positions from `from`, one row of `hd / 2` angles each: the
/// angle is `p / (base^(2i/hd) * freqs[i])`, which is the reading under which a divisor of 1e30
/// leaves a dimension unrotated. An empty `freqs` is every dimension rotating.
pub fn rope_tables_at(
    from: usize,
    rows: usize,
    hd: usize,
    base: f64,
    freqs: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    if hd / 2 == 0 || rows == 0 {
        return (Vec::new(), Vec::new());
    }
    if from == 0 && rows <= ROPE_MEMO_ROWS && freqs.is_empty() {
        return memo_prefix(rows, hd, base);
    }
    angles(from, rows, hd, base, freqs)
}

/// The most rows the memo keeps for one `(base, head width)` pair. Longer prefix requests — a
/// whole-recording transcript, or `generate` parts raised past it by `MAHBOT_PROMPT_PART` —
/// bypass the memo and compute their angles directly.
const ROPE_MEMO_ROWS: usize = 512;

struct Prefix {
    base: f64,
    hd: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

/// Prefix tables only (`from == 0`), keyed on `(base, head width)`: one entry per pair holds the
/// longest prefix asked of it so far and a request takes its leading `rows` rows. A memo keyed
/// on the rung or the row count alone would hand one path another's table, silently.
static ROPE_MEMO: Mutex<Vec<Prefix>> = Mutex::new(Vec::new());

fn angles(from: usize, rows: usize, hd: usize, base: f64, freqs: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let half = hd / 2;
    let mut cos = vec![0f32; rows * half];
    let mut sin = vec![0f32; rows * half];
    for r in 0..rows {
        let p = from + r;
        for i in 0..half {
            let divisor = freqs.get(i).map_or(1.0, |f| f64::from(*f));
            let theta = p as f64 / (base.powf(2.0 * i as f64 / hd as f64) * divisor);
            cos[r * half + i] = theta.cos() as f32;
            sin[r * half + i] = theta.sin() as f32;
        }
    }
    (cos, sin)
}

fn memo_prefix(rows: usize, hd: usize, base: f64) -> (Vec<f32>, Vec<f32>) {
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
        let (cos, sin) = angles(have, rows - have, hd, base, &[]);
        cached.cos.extend_from_slice(&cos);
        cached.sin.extend_from_slice(&sin);
    }
    (
        cached.cos[..rows * half].to_vec(),
        cached.sin[..rows * half].to_vec(),
    )
}

pub fn rope_memo_bytes() -> u64 {
    let memo = ROPE_MEMO.lock().unwrap_or_else(|e| e.into_inner());
    memo.iter()
        .map(|p| (p.cos.capacity() + p.sin.capacity()) as u64 * 4)
        .sum()
}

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
        x0 = x0.wrapping_add(ks[(i + 1) % 3]);
        x1 = x1.wrapping_add(ks[(i + 2) % 3]).wrapping_add(i as u32 + 1);
    }
    (x0, x1)
}

/// The index of the largest value — the first of any tie, with a NaN at index 0 winning because
/// no comparison with NaN is true, the same rule as the graph argmax on CPU and wgpu — and the gap
/// between it and the next largest (how much room the choice had), both taken in one pass.
pub fn argmax_margin(values: &[f32]) -> (usize, f32) {
    let (mut best, mut next, mut at) = (f32::NEG_INFINITY, f32::NEG_INFINITY, 0usize);
    for (i, &value) in values.iter().enumerate() {
        if i == 0 || value > best {
            (best, next, at) = (value, best, i);
        } else if value > next {
            next = value;
        }
    }
    (at, best - next)
}

/// The index of the largest value, the first of any tie.
pub fn argmax(values: &[f32]) -> usize {
    argmax_margin(values).0
}

/// Draws a token from the logits, with the gap between the largest logit and the next largest —
/// taken in the pass that builds the distribution, so it costs no extra walk. A greedy draw
/// (`mahbot_rlx_ir::sample_is_greedy`) returns the argmax without building a distribution.
pub fn draw_margin(
    logits: &[f32],
    top_k: usize,
    top_p: f32,
    temperature: f32,
    seed: u64,
) -> (usize, f32) {
    if mahbot_rlx_ir::sample_is_greedy(top_k, temperature) {
        return argmax_margin(logits);
    }
    let inv_temp = 1.0 / temperature.max(1e-6);
    let (mut best, mut next) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    let mut p: Vec<f32> = Vec::with_capacity(logits.len());
    for &value in logits {
        if value > best {
            (best, next) = (value, best);
        } else if value > next {
            next = value;
        }
        p.push(value * inv_temp);
    }
    let margin = best - next;
    let m = best * inv_temp;
    let mut sum = 0f32;
    for v in p.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in p.iter_mut() {
        *v *= inv;
    }
    if top_k > 0 || top_p < 1.0 {
        let k_limit = if top_k > 0 {
            top_k.min(p.len())
        } else {
            p.len()
        };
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
        let renorm = 1.0 / new_sum.max(1e-12);
        for v in p.iter_mut() {
            *v *= renorm;
        }
    }
    let raw = (seed as u32, (seed >> 32) as u32);
    let key = threefry2x32_20((0, 0), raw);
    let (mut best_score, mut picked) = (f32::NEG_INFINITY, 0usize);
    for (i, pr) in p.iter().enumerate() {
        if *pr <= 0.0 {
            continue;
        }
        let (r0, _) = threefry2x32_20((0, i as u32), key);
        let u = (r0 >> 8) as f32 / 16_777_216.0;
        let g = -(-u.max(1e-30).ln()).ln();
        let score = pr.ln() + g;
        if score > best_score {
            best_score = score;
            picked = i;
        }
    }
    (picked, margin)
}

/// Draws a token from the logits.
pub fn draw(logits: &[f32], top_k: usize, top_p: f32, temperature: f32, seed: u64) -> usize {
    draw_margin(logits, top_k, top_p, temperature, seed).0
}

pub fn write_wav16(path: impl AsRef<Path>, samples: &[f32], rate: u32) -> Result<()> {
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

struct WavLayout {
    format: u16,
    channels: u16,
    rate: u32,
    bits: u16,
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

trait Chunks {
    fn len(&self) -> u64;
    fn read(&mut self, at: u64, into: &mut [u8]) -> usize;
}

impl Chunks for &[u8] {
    fn len(&self) -> u64 {
        (*self).len() as u64
    }

    fn read(&mut self, at: u64, into: &mut [u8]) -> usize {
        let from = at as usize;
        if from >= self.len() {
            return 0;
        }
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

const MAX_RATE: u32 = 768_000;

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

pub fn wav_mono(path: &str, rate: u32, offset: usize, max_samples: usize) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    let layout = wav_layout(&mut &bytes[..], path)?;
    if rate == 0 {
        return Err(anyhow::anyhow!("`{path}` requested a zero sample rate"));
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

pub fn wav_header(path: &str) -> Result<(u32, u64)> {
    let mut file = std::fs::File::open(path)?;
    let layout = wav_layout(&mut file, path)?;
    Ok((layout.rate, layout.frames()))
}

const PASSBAND: f64 = 15.0 / 16.0;

const ATTENUATION_DB: f64 = 100.0;

const MAX_PHASE_ROWS: usize = 1024;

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

struct Stage {
    from: u32,
    to: u32,
    half: usize,
    rows: usize,
    taps: Vec<f32>,
    out_len: usize,
}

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

pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || from == 0 || to == 0 || samples.is_empty() {
        return samples.to_vec();
    }
    if from < to {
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

/// Slaney mel filterbank; `bins` comes from model metadata, so this pinned formulation is kept as-is.
pub fn mel_filters(bins: usize, n_freq: usize, sample_rate: f64, f_max: f64) -> Vec<f32> {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1_000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    let mel = |f: f64| {
        if f >= min_log_hz {
            min_log_mel + (f / min_log_hz).ln() / logstep
        } else {
            f / f_sp
        }
    };
    let hz = |m: f64| {
        if m >= min_log_mel {
            min_log_hz * (logstep * (m - min_log_mel)).exp()
        } else {
            f_sp * m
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

pub(crate) struct Fft {
    pub(crate) half: usize,
    rev: Vec<u32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    split_cos: Vec<f32>,
    split_sin: Vec<f32>,
}

impl Fft {
    pub(crate) fn new(n: usize) -> Result<Self> {
        if n < 4 || !n.is_power_of_two() {
            bail!("a radix-2 real FFT needs a power of two of at least four points and `n` is {n}");
        }
        let half = n / 2;
        let bits = half.trailing_zeros();
        let rev = (0..half)
            .map(|i| (i as u32).reverse_bits() >> (32 - bits))
            .collect();
        let mut cos = vec![0f32; half / 2];
        let mut sin = vec![0f32; half / 2];
        for k in 0..half / 2 {
            let a = -2.0 * std::f64::consts::PI * k as f64 / half as f64;
            cos[k] = a.cos() as f32;
            sin[k] = a.sin() as f32;
        }
        let mut split_cos = vec![0f32; half + 1];
        let mut split_sin = vec![0f32; half + 1];
        for k in 0..=half {
            let a = -2.0 * std::f64::consts::PI * k as f64 / n as f64;
            split_cos[k] = a.cos() as f32;
            split_sin[k] = a.sin() as f32;
        }
        Ok(Self {
            half,
            rev,
            cos,
            sin,
            split_cos,
            split_sin,
        })
    }

    pub(crate) fn power_into(
        &self,
        frame: &[f32],
        out: &mut [f32],
        re: &mut [f32],
        im: &mut [f32],
    ) {
        let half = self.half;
        for (i, &j) in self.rev.iter().enumerate() {
            let j = j as usize;
            re[j] = frame.get(2 * i).copied().unwrap_or(0.0);
            im[j] = frame.get(2 * i + 1).copied().unwrap_or(0.0);
        }
        let mut len = 2;
        while len <= half {
            let (h, step) = (len / 2, half / len);
            for start in (0..half).step_by(len) {
                for k in 0..h {
                    let (wr, wi) = (self.cos[k * step], self.sin[k * step]);
                    let (ar, ai) = (re[start + k], im[start + k]);
                    let (br, bi) = (re[start + k + h], im[start + k + h]);
                    let tr = br * wr - bi * wi;
                    let ti = br * wi + bi * wr;
                    re[start + k] = ar + tr;
                    im[start + k] = ai + ti;
                    re[start + k + h] = ar - tr;
                    im[start + k + h] = ai - ti;
                }
            }
            len *= 2;
        }
        for (k, slot) in out.iter_mut().enumerate() {
            let i = k % half;
            let j = (half - i) % half;
            let (zr, zi) = (re[i], im[i]);
            let (cr, ci) = (re[j], -im[j]);
            let (dr, di) = (zr - cr, zi - ci);
            let (er, ei) = ((zr + cr) * 0.5, (zi + ci) * 0.5);
            let (or_, oi) = (di * 0.5, -dr * 0.5);
            let (wr, wi) = (self.split_cos[k], self.split_sin[k]);
            let xr = er + wr * or_ - wi * oi;
            let xi = ei + wr * oi + wi * or_;
            *slot = xr * xr + xi * xi;
        }
    }
}

/// A Hann window of `n` points: `0.5 - 0.5 * cos(2π i / n)`.
pub fn hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()) as f32)
        .collect()
}

/// Reflects a padded position into `0..len`. `position` must lie in the reflected range
/// `-(len - 1) ..= 2 * (len - 1)`, which callers guarantee with `len > pad`.
pub(crate) fn reflect_index(position: isize, len: usize) -> usize {
    debug_assert!(len > 0);
    debug_assert!(position >= -(len as isize - 1) && position <= 2 * len as isize - 2);
    if position < 0 {
        (-position) as usize
    } else if position as usize >= len {
        2 * len - 2 - position as usize
    } else {
        position as usize
    }
}

pub fn mel_24k(samples: &[f32]) -> Result<(Vec<f32>, usize)> {
    const N: usize = 1024;
    const HOP: usize = 256;
    const BINS: usize = 128;
    const PAD: usize = 384;
    if samples.len() <= PAD {
        bail!(
            "the 24 kHz mel front end reflect-pads {PAD} samples each side, so it needs more \
             than {PAD} samples — got {}",
            samples.len()
        );
    }
    let mut padded = vec![0f32; samples.len() + 2 * PAD];
    for (i, slot) in padded.iter_mut().enumerate() {
        *slot = samples[reflect_index(i as isize - PAD as isize, samples.len())];
    }
    let frames = (padded.len().saturating_sub(N)) / HOP + 1;
    let window = hann_window(N);
    let n_freq = N / 2 + 1;
    let fb = mel_filters(BINS, n_freq, 24_000.0, 12_000.0);
    let mut out = vec![0f32; BINS * frames];
    let fft = Fft::new(N)?;
    let mut frame = vec![0f32; N];
    let mut power = vec![0f32; n_freq];
    let mut re = vec![0f32; fft.half];
    let mut im = vec![0f32; fft.half];
    for t in 0..frames {
        for (i, slot) in frame.iter_mut().enumerate() {
            *slot = padded[t * HOP + i] * window[i];
        }
        fft.power_into(&frame, &mut power, &mut re, &mut im);
        for m in 0..BINS {
            let mut sum = 0f32;
            for k in 0..n_freq {
                sum += (power[k] + 1e-9).sqrt() * fb[k * BINS + m];
            }
            out[m * frames + t] = sum.max(1e-5).ln();
        }
    }
    Ok((out, frames))
}

#[cfg(test)]
mod tests {
    use super::resample;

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

    #[test]
    fn the_rotary_memo_is_keyed_by_base_and_head_width() {
        let fresh = |from: usize, rows: usize, hd: usize, base: f64| {
            super::clear_rope_memo();
            super::rope_tables_at(from, rows, hd, base, &[])
        };
        let (long, other_base, other_hd, tail) = (
            fresh(0, 7, 8, 1e6),
            fresh(0, 7, 8, 1e4),
            fresh(0, 7, 4, 1e6),
            fresh(5, 2, 8, 1e6),
        );
        super::clear_rope_memo();
        assert_eq!(super::rope_tables_at(0, 3, 8, 1e6, &[]).0.len(), 3 * 4);
        assert_eq!(
            super::rope_tables_at(0, 7, 8, 1e6, &[]),
            long,
            "the grown prefix"
        );
        assert_eq!(
            super::rope_tables_at(0, 7, 8, 1e4, &[]),
            other_base,
            "the base is part of the key"
        );
        assert_eq!(
            super::rope_tables_at(0, 7, 4, 1e6, &[]),
            other_hd,
            "the head width is part of the key"
        );
        assert_eq!(
            super::rope_tables_at(5, 2, 8, 1e6, &[]),
            tail,
            "a non-zero start is not a prefix and is not memoised"
        );
        let (cos, sin) = super::rope_tables_at(0, 2, 8, 1e6, &[]);
        assert_eq!(
            (cos, sin),
            (long.0[..2 * 4].to_vec(), long.1[..2 * 4].to_vec()),
            "a shorter request is the entry's own first rows"
        );
        super::clear_rope_memo();
    }

    fn naive_power(frame: &[f32], n_freqs: usize) -> Vec<f64> {
        let n = frame.len();
        (0..n_freqs)
            .map(|k| {
                let (mut re, mut im) = (0f64, 0f64);
                for (i, &x) in frame.iter().enumerate() {
                    let a = -2.0 * std::f64::consts::PI * (k * i) as f64 / n as f64;
                    re += x as f64 * a.cos();
                    im += x as f64 * a.sin();
                }
                re * re + im * im
            })
            .collect()
    }

    fn probe_signal(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let t = i as f32;
                let mut state = (i as u32)
                    .wrapping_mul(1_664_525)
                    .wrapping_add(1_013_904_223);
                state ^= state >> 13;
                0.5 * (2.0 * std::f32::consts::PI * 440.0 * t / 16_000.0).sin()
                    + 0.3 * (2.0 * std::f32::consts::PI * 3_100.0 * t / 16_000.0).cos()
                    + 0.2 * (t / n as f32)
                    + 0.05 * (state >> 24) as f32 / 255.0
            })
            .collect()
    }

    #[test]
    fn the_radix_two_fft_matches_a_naive_dft() {
        let n = 512;
        let signal = probe_signal(n);
        let fft = super::Fft::new(n).expect("512 is a power of two");
        let mut got = vec![0f32; n / 2 + 1];
        let (mut re, mut im) = (vec![0f32; fft.half], vec![0f32; fft.half]);
        fft.power_into(&signal, &mut got, &mut re, &mut im);
        let want = naive_power(&signal, n / 2 + 1);
        let mut worst = 0f64;
        let mut worst_bin = 0usize;
        for (k, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let scale = (g as f64).abs().max(w.abs()).max(1.0);
            let rel = ((g as f64 - w).abs() / scale).max(1e-12);
            if rel > worst {
                worst = rel;
                worst_bin = k;
            }
        }
        println!("fft: worst relative error {worst:.3e} at bin {worst_bin}");
        assert!(
            worst < 1e-3,
            "the FFT's bin {worst_bin} is off by {worst:.3e} relative to the DFT"
        );
        let peak = got
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |best, (k, &v)| {
                if v > best.1 { (k, v) } else { best }
            })
            .0;
        assert_eq!(peak, 14, "the 440 Hz tone's peak bin");
    }

    #[test]
    fn the_twenty_four_kilohertz_mel_matches_a_direct_dft() {
        const N: usize = 1024;
        const HOP: usize = 256;
        const BINS: usize = 128;
        const PAD: usize = 384;
        let samples = probe_signal(1_000);
        let (got, frames) = super::mel_24k(&samples).expect("a signal past the pad");
        let mut padded = vec![0f32; samples.len() + 2 * PAD];
        for i in 0..padded.len() {
            let src = i as isize - PAD as isize;
            let j = if src < 0 {
                (-src) as usize
            } else if src as usize >= samples.len() {
                2 * samples.len() - 2 - src as usize
            } else {
                src as usize
            };
            padded[i] = samples[j.min(samples.len() - 1)];
        }
        let window: Vec<f32> = (0..N)
            .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N as f64).cos()) as f32)
            .collect();
        let n_freq = N / 2 + 1;
        let fb = super::mel_filters(BINS, n_freq, 24_000.0, 12_000.0);
        let mut want = vec![0f32; BINS * frames];
        for t in 0..frames {
            let frame: Vec<f32> = (0..N).map(|i| padded[t * HOP + i] * window[i]).collect();
            let power = naive_power(&frame, n_freq);
            for m in 0..BINS {
                let mut sum = 0f64;
                for k in 0..n_freq {
                    sum += (power[k] + 1e-9).sqrt() * fb[k * BINS + m] as f64;
                }
                want[m * frames + t] = sum.max(1e-5).ln() as f32;
            }
        }
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        println!("mel_24k: worst absolute difference {worst:.3e}");
        assert!(
            worst < 1e-2,
            "mel_24k differs from the direct DFT by {worst:.3e}"
        );
    }

    #[test]
    fn the_twenty_four_kilohertz_mel_refuses_input_no_longer_than_its_pad() {
        assert!(super::mel_24k(&[]).is_err(), "an empty recording");
        assert!(
            super::mel_24k(&vec![0.0; 384]).is_err(),
            "a recording at the pad"
        );
        assert_eq!(
            super::mel_24k(&vec![0.0; 385])
                .expect("one sample past the pad")
                .1,
            1
        );
    }

    #[test]
    fn a_frequency_divisor_leaves_a_dimension_unrotated() {
        let ones = vec![1.0f32; 4];
        assert_eq!(
            super::rope_tables_at(0, 3, 8, 1e6, &ones),
            super::rope_tables_at(0, 3, 8, 1e6, &[]),
            "a table of ones is the unfactored rotation"
        );
        let (cos, sin) = super::rope_tables_at(0, 3, 8, 1e6, &[1.0f32, 1.0, 1e30, 1e30]);
        assert_eq!((cos[2], sin[2], cos[3], sin[3]), (1.0, 0.0, 1.0, 0.0));
        assert!(
            sin[4] != 0.0 && sin[5] != 0.0,
            "the lanes whose divisor is one still rotate"
        );
    }

    #[test]
    fn top_p_at_or_below_zero_keeps_the_single_most_probable_token() {
        // A flat row with one modest peak: a full draw would land on it only ~2.5% of the time.
        let mut logits = vec![0.0f32; 64];
        logits[41] = 0.5;
        for top_p in [0.0f32, -1.0] {
            for seed in 0..8u64 {
                assert_eq!(
                    super::draw(&logits, 0, top_p, 1.0, seed),
                    41,
                    "top_p={top_p} seed={seed}"
                );
            }
        }
    }

    #[test]
    fn a_greedy_draw_picks_the_first_argmax() {
        let ties = [1.0f32, 5.0, 5.0, 2.0];
        assert_eq!(super::draw_margin(&ties, 0, 1.0, 0.0, 42).0, 1);
        assert_eq!(super::draw(&ties, 1, 1.0, 1.0, 42), 1);
        assert_eq!(super::argmax(&[f32::NEG_INFINITY, 5.0, 5.0]), 1);
        let nan_first = [f32::NAN, 5.0, 2.0];
        assert_eq!(
            super::draw(&nan_first, 0, 1.0, 0.0, 42),
            0,
            "the graph argmax keeps a NaN at index 0"
        );
    }
}
