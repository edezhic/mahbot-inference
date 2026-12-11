// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Counter-based and ONNX Runtime–compatible RNG for in-graph random ops.

use aes::Aes128;
use aes::cipher::{Array, BlockCipherEncrypt, KeyInit};

/// Which RNG implementation to use for `Op::RngNormal` / `Op::RngUniform`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
pub enum RngBackend {
    /// Philox4×32-10 sequential stream (RLX native default).
    #[default]
    Philox,
    /// ONNX Runtime CPU `Random*Like` (`minstd_rand0` + `std::normal_distribution`).
    Ort,
    /// Apple BNNS AES-CTR-128 (`BNNSRandomGeneratorMethodAES_CTR`) + uniform mapping.
    Bnns,
    /// Fill with zero (deterministic parity vs stochastic reference runs).
    Zero,
}

/// Compile-time / execute-time RNG policy for graphs containing random ops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
pub struct RngOptions {
    /// Global seed mixed into per-node keys (maps to ORT session seed).
    pub seed: u64,
    pub backend: RngBackend,
}

impl Default for RngOptions {
    fn default() -> Self {
        Self {
            seed: 42,
            backend: RngBackend::Philox,
        }
    }
}

impl RngOptions {
    pub const fn new(seed: u64, backend: RngBackend) -> Self {
        Self { seed, backend }
    }

    pub fn philox(seed: u64) -> Self {
        Self {
            seed,
            backend: RngBackend::Philox,
        }
    }

    pub fn ort(seed: u64) -> Self {
        Self {
            seed,
            backend: RngBackend::Ort,
        }
    }

    pub fn bnns(seed: u64) -> Self {
        Self {
            seed,
            backend: RngBackend::Bnns,
        }
    }

    pub fn zero() -> Self {
        Self {
            seed: 0,
            backend: RngBackend::Zero,
        }
    }
}

/// Mix a global compile seed with a per-node key (ONNX node name hash).
pub fn combine_seed(global: u64, key: u64) -> u64 {
    global.wrapping_add(key.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// ORT CPU engine seed: explicit ONNX `seed` attr cast to u32, else global+key.
pub fn ort_engine_seed(global: u64, key: u64, op_seed: Option<f32>) -> u32 {
    if let Some(s) = op_seed {
        s as u32
    } else {
        global.wrapping_add(key) as u32
    }
}

/// Fill `out` with `mean + scale * N(0,1)` samples.
pub fn fill_normal_like(
    out: &mut [f32],
    mean: f32,
    scale: f32,
    opts: RngOptions,
    key: u64,
    op_seed: Option<f32>,
) {
    match opts.backend {
        RngBackend::Zero => out.fill(0.0),
        RngBackend::Philox => {
            let mut rng = Philox4x32::new(combine_seed(opts.seed, key));
            for v in out.iter_mut() {
                *v = mean + scale * rng.normal();
            }
        }
        RngBackend::Ort => {
            let mut eng = MinstdRand0::new(ort_engine_seed(opts.seed, key, op_seed));
            let mut dist = StdNormalDist::new(mean, scale);
            for v in out.iter_mut() {
                *v = dist.sample(&mut eng);
            }
        }
        RngBackend::Bnns => {
            let _ = op_seed;
            let mut rng = BnnsAesCtr128::new(combine_seed(opts.seed, key));
            rng.fill_normal(out, mean, scale);
        }
    }
}

/// Fill `out` with uniform samples in `[low, high)`.
pub fn fill_uniform_like(
    out: &mut [f32],
    low: f32,
    high: f32,
    opts: RngOptions,
    key: u64,
    op_seed: Option<f32>,
) {
    match opts.backend {
        RngBackend::Zero => out.fill(0.0),
        RngBackend::Philox => {
            let mut rng = Philox4x32::new(combine_seed(opts.seed, key));
            for v in out.iter_mut() {
                *v = rng.uniform(low, high);
            }
        }
        RngBackend::Ort => {
            let mut eng = MinstdRand0::new(ort_engine_seed(opts.seed, key, op_seed));
            for v in out.iter_mut() {
                *v = low + (high - low) * eng.unit_f32();
            }
        }
        RngBackend::Bnns => {
            let _ = op_seed;
            let mut rng = BnnsAesCtr128::new(combine_seed(opts.seed, key));
            rng.fill_uniform(out, low, high);
        }
    }
}

/// Philox4×32 counter-based RNG. Produces 4 u32s per round of the
/// core hash — we expose an iterator that yields one f32 per call.
#[derive(Debug, Clone, Copy)]
pub struct Philox4x32 {
    seed: [u32; 2],
    counter: [u32; 4],
    /// Cached output buffer + cursor into it.
    buffer: [u32; 4],
    cursor: u8,
}

impl Philox4x32 {
    pub const fn new(seed: u64) -> Self {
        let lo = (seed & 0xFFFF_FFFF) as u32;
        let hi = (seed >> 32) as u32;
        Self {
            seed: [lo, hi],
            counter: [0, 0, 0, 0],
            buffer: [0; 4],
            cursor: 4, // empty — next next_u32 fills the buffer
        }
    }

    fn round(state: &mut [u32; 4], key: [u32; 2]) {
        const M0: u64 = 0xD256_1A75;
        const M1: u64 = 0xCD9E_8D57;
        let p0 = (state[0] as u64) * M0;
        let p1 = (state[2] as u64) * M1;
        let hi0 = (p0 >> 32) as u32;
        let lo0 = p0 as u32;
        let hi1 = (p1 >> 32) as u32;
        let lo1 = p1 as u32;
        state[0] = hi1 ^ state[1] ^ key[0];
        state[1] = lo1;
        state[2] = hi0 ^ state[3] ^ key[1];
        state[3] = lo0;
    }

    fn fill_buffer(&mut self) {
        let mut state = self.counter;
        let mut key = self.seed;
        for _ in 0..10 {
            Self::round(&mut state, key);
            // Bump the key on every round (Philox key schedule).
            key[0] = key[0].wrapping_add(0x9E37_79B9);
            key[1] = key[1].wrapping_add(0xBB67_AE85);
        }
        self.buffer = state;
        self.cursor = 0;

        // Increment the 128-bit counter.
        let (c0, of0) = self.counter[0].overflowing_add(1);
        self.counter[0] = c0;
        if of0 {
            let (c1, of1) = self.counter[1].overflowing_add(1);
            self.counter[1] = c1;
            if of1 {
                let (c2, of2) = self.counter[2].overflowing_add(1);
                self.counter[2] = c2;
                if of2 {
                    self.counter[3] = self.counter[3].wrapping_add(1);
                }
            }
        }
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.cursor >= 4 {
            self.fill_buffer();
        }
        let v = self.buffer[self.cursor as usize];
        self.cursor += 1;
        v
    }

    /// Uniform `[0, 1)` f32 — the top 24 bits of a u32 give exactly
    /// f32 mantissa precision.
    pub fn next_f32(&mut self) -> f32 {
        let bits = self.next_u32() >> 8;
        bits as f32 / (1u32 << 24) as f32
    }

    /// Uniform `[lo, hi)` f32.
    pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.next_f32() * (hi - lo)
    }

    /// Standard-normal `f32` via Box-Muller. Returns one sample;
    pub fn normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(f32::MIN_POSITIVE);
        let u2 = self.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        r * theta.cos()
    }

    /// Fill `out` with uniform `[0, 1)` samples. Convenience for
    /// weight init.
    pub fn fill_uniform(&mut self, out: &mut [f32]) {
        for v in out {
            *v = self.next_f32();
        }
    }

    /// Fill `out` with N(0, 1) samples.
    pub fn fill_normal(&mut self, out: &mut [f32]) {
        for v in out {
            *v = self.normal();
        }
    }

    pub fn gumbel01(&mut self) -> f32 {
        gumbel01_from_uniform(self.next_f32())
    }

    pub fn gumbel_max_argmax(&mut self, logits: &[f32], scale: f32) -> usize {
        gumbel_max_argmax_with(logits, scale, || self.gumbel01())
    }
}

pub struct BnnsAesCtr128 {
    cipher: Aes128,
    counter: u128,
    block: [u8; 16],
    cursor: u8,
    /// Unused Box–Muller sin sample within the current [`Self::fill_normal`].
    normal_spare: Option<f32>,
}

impl BnnsAesCtr128 {
    /// Construct the stream produced by
    /// `BNNSCreateRandomGeneratorWithSeed(BNNSRandomGeneratorMethodAES_CTR, seed, ...)`.
    pub fn new(seed: u64) -> Self {
        let seed = seed.to_le_bytes();
        let mut key = [0u8; 16];
        key[..8].copy_from_slice(&seed);
        key[8..].copy_from_slice(&seed);
        Self {
            cipher: Aes128::new(&Array::from(key)),
            counter: 0,
            block: [0; 16],
            cursor: 16,
            normal_spare: None,
        }
    }

    pub fn from_entropy() -> Self {
        Self::new(bnns_entropy_seed())
    }

    pub fn try_from_fresh_generator_state(state: &[u8]) -> Option<Self> {
        let seed = bnns_seed_from_generator_state(state)?;
        if !bnns_generator_state_is_fresh(state) {
            return None;
        }
        Some(Self::new(seed))
    }

    fn fill_block(&mut self) {
        let mut block = Array::from(self.counter.to_be_bytes());
        self.cipher.encrypt_block(&mut block);
        self.block.copy_from_slice(&block);
        self.counter = self.counter.wrapping_add(1);
        self.cursor = 0;
    }

    /// Next AES stream word, using BNNS's little-endian grouping.
    pub fn next_u32(&mut self) -> u32 {
        if self.cursor >= 16 {
            self.fill_block();
        }
        let start = self.cursor as usize;
        self.cursor += 4;
        u32::from_le_bytes(
            self.block[start..start + 4]
                .try_into()
                .expect("four-byte AES word"),
        )
    }

    pub fn next_f32(&mut self) -> f32 {
        bnns_uniform_f32_from_u32(self.next_u32())
    }

    /// Uniform `[lo, hi]` sample following BNNS float arithmetic.
    pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        self.next_f32().mul_add(hi - lo, lo)
    }

    /// Fill with the AES-CTR stream used by `BNNSRandomFillUniformFloat`.
    pub fn fill_uniform(&mut self, out: &mut [f32], lo: f32, hi: f32) {
        for value in out {
            *value = self.uniform(lo, hi);
        }
    }

    /// One Espresso-compatible Gumbel value from BNNS's private byte mapping.
    pub fn gumbel01(&mut self) -> f32 {
        gumbel01_from_uniform(self.next_f32())
    }

    /// BNNS activation Gumbel: `−log(−log(α·U+β)+β)`.
    pub fn gumbel(&mut self, alpha: f32, beta: f32) -> f32 {
        bnns_gumbel_from_uniform(self.next_f32(), alpha, beta)
    }

    /// Fill `out` with Gumbel(0,1) samples from the BNNS AES-CTR stream.
    pub fn fill_gumbel01(&mut self, out: &mut [f32]) {
        for value in out {
            *value = self.gumbel01();
        }
    }

    /// Fill with BNNS-style Gumbel(`α`, `β`) noise.
    pub fn fill_gumbel(&mut self, out: &mut [f32], alpha: f32, beta: f32) {
        for value in out {
            *value = self.gumbel(alpha, beta);
        }
    }

    pub fn normal(&mut self) -> f32 {
        if let Some(spare) = self.normal_spare.take() {
            return spare;
        }
        let u1 = self.next_f32().clamp(f32::MIN_POSITIVE, 1.0 - f32::EPSILON);
        let u2 = self.next_f32().clamp(0.0, 1.0 - f32::EPSILON);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        self.normal_spare = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Fill `out` with `mean + stddev * N(0,1)` like `BNNSRandomFillNormalFloat`.
    pub fn fill_normal(&mut self, out: &mut [f32], mean: f32, stddev: f32) {
        self.normal_spare = None;
        for value in out {
            *value = self.normal().mul_add(stddev, mean);
        }
        self.normal_spare = None;
    }

    /// Uniform integer in `[lo, hi)` via Lemire multiply-high on AES words.
    pub fn uniform_int(&mut self, lo: i64, hi: i64) -> i64 {
        bnns_uniform_int_from_u32(self.next_u32(), lo, hi)
    }

    /// Fill `out` with integers in `[lo, hi)`.
    pub fn fill_uniform_int(&mut self, out: &mut [i64], lo: i64, hi: i64) {
        for value in out {
            *value = self.uniform_int(lo, hi);
        }
    }

    pub fn fill_categorical(
        &mut self,
        out: &mut [f32],
        probabilities: &[f32],
        log_probabilities: bool,
    ) {
        let probs = bnns_normalize_probs(probabilities, log_probabilities);
        for value in out {
            *value = bnns_categorical_from_uniform(self.next_f32(), &probs) as f32;
        }
    }

    /// Espresso `gumbel_max` using BNNS uniforms + ε-clamped ICDF.
    pub fn gumbel_max_argmax(&mut self, logits: &[f32], scale: f32) -> usize {
        gumbel_max_argmax_with(logits, scale, || self.gumbel01())
    }

    /// BNNS `GumbelMax` activation: `argmax_j(logit_j + Gumbel(α,β))`.
    pub fn bnns_gumbel_max_argmax(&mut self, logits: &[f32], alpha: f32, beta: f32) -> usize {
        gumbel_max_argmax_with(logits, 1.0, || self.gumbel(alpha, beta))
    }
}

#[cfg(target_os = "macos")]
pub struct NativeBnnsGumbelMax {
    _guard: std::sync::MutexGuard<'static, ()>,
}

#[cfg(target_os = "macos")]
static NATIVE_BNNS_GUMBEL_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(target_os = "macos")]
impl NativeBnnsGumbelMax {
    /// Initialize the native BNNS stream and retain exclusive RLX access.
    pub fn new(seed: u64) -> Option<Self> {
        #[link(name = "Accelerate", kind = "framework")]
        unsafe extern "C" {
            fn BNNSInitGumbel(seed: u64);
        }

        let guard = NATIVE_BNNS_GUMBEL_LOCK.lock().ok()?;
        // SAFETY: the private function takes one scalar and updates the
        // process-global Gumbel state synchronously.
        unsafe { BNNSInitGumbel(seed) };
        Some(Self { _guard: guard })
    }

    /// Sample one class through `BNNSDirectApplyActivationBatch`.
    pub fn argmax(&mut self, logits: &[f32], alpha: f32, beta: f32) -> Option<usize> {
        native_bnns_gumbel_max_argmax_impl(logits, alpha, beta)
    }
}

#[cfg(not(target_os = "macos"))]
pub struct NativeBnnsGumbelMax;

#[cfg(not(target_os = "macos"))]
impl NativeBnnsGumbelMax {
    pub fn new(_seed: u64) -> Option<Self> {
        None
    }

    pub fn argmax(&mut self, _logits: &[f32], _alpha: f32, _beta: f32) -> Option<usize> {
        None
    }
}

#[cfg(target_os = "macos")]
fn native_bnns_gumbel_max_argmax_impl(logits: &[f32], alpha: f32, beta: f32) -> Option<usize> {
    #[repr(C, align(64))]
    #[derive(Clone, Copy)]
    struct AlignedF32Block([f32; 16]);

    #[repr(C)]
    struct BnnsNdArrayDescriptor {
        flags: u32,
        layout: u32,
        size: [usize; 8],
        stride: [usize; 8],
        data: *mut core::ffi::c_void,
        data_type: u32,
        table_data: *mut core::ffi::c_void,
        table_data_type: u32,
        data_scale: f32,
        data_bias: f32,
    }

    #[repr(C)]
    struct BnnsActivation {
        function: u32,
        alpha: f32,
        beta: f32,
        iscale: i32,
        ioffset: i32,
        ishift: i32,
        iscale_per_channel: *const i32,
        ioffset_per_channel: *const i32,
        ishift_per_channel: *const i32,
    }

    #[repr(C)]
    struct BnnsLayerParametersActivation {
        i_desc: BnnsNdArrayDescriptor,
        o_desc: BnnsNdArrayDescriptor,
        activation: BnnsActivation,
        axis_flags: u32,
    }

    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn BNNSDirectApplyActivationBatch(
            layer_params: *const BnnsLayerParametersActivation,
            filter_params: *const core::ffi::c_void,
            batch_size: usize,
            in_stride: usize,
            out_stride: usize,
        ) -> i32;
    }

    const BNNS_LAYOUT_VECTOR: u32 = 0x1_0000;
    const BNNS_FLOAT32: u32 = 0x1_0000 | 32;
    const BNNS_ACTIVATION_GUMBEL_MAX: u32 = 14;

    fn desc(data: *mut f32, n: usize) -> BnnsNdArrayDescriptor {
        BnnsNdArrayDescriptor {
            flags: 0,
            layout: BNNS_LAYOUT_VECTOR,
            size: [n, 0, 0, 0, 0, 0, 0, 0],
            stride: [0; 8],
            data: data.cast(),
            data_type: BNNS_FLOAT32,
            table_data: core::ptr::null_mut(),
            table_data_type: 0,
            data_scale: 1.0,
            data_bias: 0.0,
        }
    }

    if logits.is_empty() {
        return None;
    }
    // BNNS partitions this activation according to pointer alignment.
    // Espresso's activation buffers are 64-byte aligned.
    let mut input = vec![AlignedF32Block([0.0; 16]); logits.len().div_ceil(16)];
    for (i, &value) in logits.iter().enumerate() {
        input[i / 16].0[i % 16] = value;
    }
    let mut output = AlignedF32Block([0.0; 16]);
    let params = BnnsLayerParametersActivation {
        i_desc: desc(input.as_mut_ptr().cast(), logits.len()),
        o_desc: desc(output.0.as_mut_ptr(), 1),
        activation: BnnsActivation {
            function: BNNS_ACTIVATION_GUMBEL_MAX,
            alpha,
            beta,
            iscale: 0,
            ioffset: 0,
            ishift: 0,
            iscale_per_channel: core::ptr::null(),
            ioffset_per_channel: core::ptr::null(),
            ishift_per_channel: core::ptr::null(),
        },
        axis_flags: 0,
    };
    // SAFETY: descriptors point to live contiguous f32 buffers for this
    // synchronous call and mirror the SDK C layout.
    let rc =
        unsafe { BNNSDirectApplyActivationBatch(&params, core::ptr::null(), 1, logits.len(), 1) };
    let output = output.0[0];
    if rc != 0 || !output.is_finite() || output < 0.0 {
        return None;
    }
    let index = output as usize;
    (index < logits.len() && output == index as f32).then_some(index)
}

/// Byte length of `BNNSRandomGeneratorGetState` for AES-CTR generators.
pub const BNNS_AES_CTR_STATE_SIZE: usize = 40;

pub fn bnns_seed_from_generator_state(state: &[u8]) -> Option<u64> {
    if state.len() < 8 {
        return None;
    }
    Some(u64::from_le_bytes(state[..8].try_into().ok()?))
}

/// `true` when `state` still describes a freshly constructed generator
/// (no uniforms drawn yet).
pub fn bnns_generator_state_is_fresh(state: &[u8]) -> bool {
    state.len() >= BNNS_AES_CTR_STATE_SIZE
        && state[16..BNNS_AES_CTR_STATE_SIZE].iter().all(|&b| b == 0)
}

pub fn bnns_entropy_seed() -> u64 {
    let mut bytes = [0u8; 8];
    fill_os_entropy(&mut bytes);
    u64::from_le_bytes(bytes)
}

#[cfg(unix)]
fn fill_os_entropy(out: &mut [u8]) {
    // getentropy(2) is available on macOS 10.12+ / modern Linux.
    #[link(name = "c")]
    unsafe extern "C" {
        fn getentropy(buf: *mut core::ffi::c_void, buflen: usize) -> i32;
    }
    let rc = unsafe { getentropy(out.as_mut_ptr().cast(), out.len()) };
    if rc == 0 {
        return;
    }
    // Extremely unlikely; fall back to a mixed time stamp rather than panic.
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x0C0F_FEE0_0D15_EA5E);
    out.copy_from_slice(&t.to_le_bytes()[..out.len().min(8)]);
}

#[cfg(not(unix))]
fn fill_os_entropy(out: &mut [u8]) {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x0C0F_FEE0_0D15_EA5E);
    let b = t.to_le_bytes();
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = b[i % 8];
    }
}

pub fn bnns_uniform_f32_from_u32(word: u32) -> f32 {
    (word as f32) * (1.0 / 4_294_967_296.0)
}

/// Convert four consecutive AES bytes to BNNS's uniform float.
pub fn bnns_uniform_f32_from_bytes(bytes: [u8; 4]) -> f32 {
    bnns_uniform_f32_from_u32(u32::from_le_bytes(bytes))
}

/// Convert four consecutive AES bytes through BNNS's uniform mapping and the
/// Espresso Gumbel inverse CDF.
pub fn bnns_gumbel01_from_bytes(bytes: [u8; 4]) -> f32 {
    gumbel01_from_uniform(bnns_uniform_f32_from_bytes(bytes))
}

/// Map an AES word into `[lo, hi)` via Lemire multiply-high.
pub fn bnns_uniform_int_from_u32(word: u32, lo: i64, hi: i64) -> i64 {
    if lo >= hi {
        return lo;
    }
    let span = (hi - lo) as u64;
    let offset = ((word as u64).wrapping_mul(span)) >> 32;
    lo.wrapping_add(offset as i64)
}

pub fn bnns_gumbel_from_uniform(u: f32, alpha: f32, beta: f32) -> f32 {
    let u = if beta == 0.0 {
        u.clamp(GUMBEL_UNIFORM_EPS, 1.0 - GUMBEL_UNIFORM_EPS)
    } else {
        u
    };
    let inner = alpha.mul_add(u, beta).max(f32::MIN_POSITIVE);
    -((-inner.ln()) + beta).ln()
}

/// Inverse-CDF categorical index from one BNNS uniform in `[0, 1)`.
pub fn bnns_categorical_from_uniform(u: f32, probabilities: &[f32]) -> usize {
    if probabilities.is_empty() {
        return 0;
    }
    let mut cum = 0.0f32;
    for (i, &p) in probabilities.iter().enumerate() {
        cum += p;
        if u < cum {
            return i;
        }
    }
    probabilities.len() - 1
}

fn bnns_normalize_probs(probabilities: &[f32], log_probabilities: bool) -> Vec<f32> {
    if probabilities.is_empty() {
        return Vec::new();
    }
    if log_probabilities {
        let max = probabilities
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut exps: Vec<f32> = probabilities.iter().map(|&p| (p - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        if sum > 0.0 {
            for p in &mut exps {
                *p /= sum;
            }
        }
        exps
    } else {
        let sum: f32 = probabilities.iter().sum();
        if sum > 0.0 {
            probabilities.iter().map(|&p| p / sum).collect()
        } else {
            probabilities.to_vec()
        }
    }
}

/// Clamp used by WaveRNN / Espresso `gumbel_max` before the Gumbel ICDF.
pub const GUMBEL_UNIFORM_EPS: f32 = 1e-6;

/// `Gumbel(0,1)` from a uniform sample in `[0, 1)`.
pub fn gumbel01_from_uniform(u: f32) -> f32 {
    let u = u.clamp(GUMBEL_UNIFORM_EPS, 1.0 - GUMBEL_UNIFORM_EPS);
    -(-u.ln()).ln()
}

/// `argmax_i(logit_i + scale * g_i)` for caller-supplied Gumbel draws.
pub fn gumbel_max_argmax_with<F>(logits: &[f32], scale: f32, mut gumbel: F) -> usize
where
    F: FnMut() -> f32,
{
    if logits.is_empty() {
        return 0;
    }
    let scale = scale.max(1e-8);
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &logit) in logits.iter().enumerate() {
        let v = logit + scale * gumbel();
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

/// Plain argmax (Espresso `gumbel_max` with `eps = 0` / greedy).
pub fn argmax_f32(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// C++11 `std::default_random_engine` on libstdc++/libc++ (`minstd_rand0`).
#[derive(Debug, Clone, Copy)]
struct MinstdRand0 {
    state: u32,
}

impl MinstdRand0 {
    const A: u32 = 48_271;
    const M: u32 = 2_147_483_647;

    fn new(seed: u32) -> Self {
        Self {
            state: seed % Self::M,
        }
    }

    fn next_u32(&mut self) -> u32 {
        self.state = ((self.state as u64 * Self::A as u64) % Self::M as u64) as u32;
        self.state
    }

    /// Uniform in `[0, 1)` matching ORT's `RealType(g()) / (g.max() - g.min())`.
    fn unit_f32(&mut self) -> f32 {
        self.next_u32() as f32 / (Self::M - 1) as f32
    }
}

/// C++ `std::normal_distribution<float>` (polar method, caches spare sample).
#[derive(Debug, Clone, Copy)]
struct StdNormalDist {
    mean: f32,
    scale: f32,
    spare: f32,
    has_spare: bool,
}

impl StdNormalDist {
    fn new(mean: f32, scale: f32) -> Self {
        Self {
            mean,
            scale,
            spare: 0.0,
            has_spare: false,
        }
    }

    fn sample(&mut self, eng: &mut MinstdRand0) -> f32 {
        if self.has_spare {
            self.has_spare = false;
            return self.spare;
        }
        loop {
            let u1 = 2.0 * eng.unit_f32() - 1.0;
            let u2 = 2.0 * eng.unit_f32() - 1.0;
            let s = u1 * u1 + u2 * u2;
            if s >= 1.0 || s == 0.0 {
                continue;
            }
            let factor = (-2.0 * s.ln() / s).sqrt();
            self.spare = u2 * factor * self.scale + self.mean;
            self.has_spare = true;
            return u1 * factor * self.scale + self.mean;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn philox_replays_a_seed_and_distinct_seeds_diverge() {
        let (mut a, mut b) = (Philox4x32::new(0x1234_5678), Philox4x32::new(0x1234_5678));
        for _ in 0..256 {
            assert_eq!(a.next_u32(), b.next_u32());
        }
        let (mut a, mut b) = (Philox4x32::new(1), Philox4x32::new(2));
        let diffs = (0..16).filter(|_| a.next_u32() != b.next_u32()).count();
        assert!(diffs >= 14, "distinct seeds agreed on {} of 16", 16 - diffs);
    }

    #[test]
    fn every_backend_replays_its_seed_and_backends_differ() {
        for opts in [
            RngOptions::philox(99),
            RngOptions::ort(7),
            RngOptions::bnns(99),
        ] {
            let mut a = vec![0f32; 64];
            let mut b = vec![0f32; 64];
            fill_uniform_like(&mut a, -1.0, 2.0, opts, 7, None);
            fill_uniform_like(&mut b, -1.0, 2.0, opts, 7, None);
            assert_eq!(a, b);
            fill_normal_like(&mut a, 0.5, 2.0, opts, 7, None);
            fill_normal_like(&mut b, 0.5, 2.0, opts, 7, None);
            assert_eq!(a, b);
        }
        let mut zero = vec![1.0; 8];
        fill_normal_like(&mut zero, 0.0, 1.0, RngOptions::zero(), 0xABC, None);
        assert!(zero.iter().all(|&v| v == 0.0));
        let mut p = vec![0f32; 16];
        let mut o = vec![0f32; 16];
        fill_normal_like(&mut p, 0.0, 1.0, RngOptions::philox(42), 1, None);
        fill_normal_like(&mut o, 0.0, 1.0, RngOptions::ort(42), 1, None);
        assert_ne!(p, o);
    }

    #[test]
    fn gumbel_icdf_argmax_and_replay() {
        let expected = -((-0.5f32.ln()).ln());
        assert!((gumbel01_from_uniform(0.5) - expected).abs() < 1e-6);
        let logits = [1.0f32, 9.0, 2.0];
        assert_eq!(argmax_f32(&logits), 1);
        assert_eq!(Philox4x32::new(1).gumbel_max_argmax(&logits, 1e-8), 1);
        let logits = [1.0f32, 5.0, 2.0, 3.0];
        assert_eq!(
            Philox4x32::new(7).gumbel_max_argmax(&logits, 0.01),
            Philox4x32::new(7).gumbel_max_argmax(&logits, 0.01)
        );
    }

    #[test]
    fn bnns_replays_the_captured_apple_vectors_for_seed_42() {
        let unit = [
            0x3f4f_16c1,
            0x3f17_8337,
            0x3ef1_8cae,
            0x3f71_4573,
            0x3f73_349f,
            0x3f24_dd54,
            0x3cdb_6bcf,
            0x3d7c_eb6a,
        ];
        let ranged = [
            0x4002_dc71,
            0x3f75_9013,
            0x3eb7_bf66,
            0x402d_96d0,
            0x4030_01c7,
            0x3f9c_2952,
            0xbfee_db94,
            0xbfd8_7b37,
        ];
        let mut unit_out = [0.0; 8];
        let mut ranged_out = [0.0; 8];
        BnnsAesCtr128::new(42).fill_uniform(&mut unit_out, 0.0, 1.0);
        BnnsAesCtr128::new(42).fill_uniform(&mut ranged_out, -2.0, 3.0);
        assert_eq!(unit_out.map(f32::to_bits), unit);
        assert_eq!(ranged_out.map(f32::to_bits), ranged);
    }

    #[test]
    fn bnns_batch_fill_matches_the_scalar_stream_across_block_edges() {
        for &seed in &[0u64, 1, 42, 0x1234_5678_9abc_def0] {
            for &n in &[1usize, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 257, 1024] {
                for &(lo, hi) in &[(0.0, 1.0), (-2.0, 3.0), (0.5, 0.5), (-1e3, 1e3)] {
                    let mut scalar = BnnsAesCtr128::new(seed);
                    let mut batch = BnnsAesCtr128::new(seed);
                    let mut from_scalar = vec![0.0; n];
                    let mut from_batch = vec![0.0; n];
                    for v in &mut from_scalar {
                        *v = scalar.uniform(lo, hi);
                    }
                    batch.fill_uniform(&mut from_batch, lo, hi);
                    assert_eq!(
                        from_batch, from_scalar,
                        "seed={seed} n={n} range=[{lo},{hi}]"
                    );
                }
            }
        }
    }

    #[test]
    fn bnns_categorical_is_the_inverse_cdf_of_its_uniforms() {
        let probs = [0.1f32, 0.2, 0.3, 0.4];
        let n = 256;
        let mut uniforms = vec![0.0; n];
        let mut cats = vec![0.0; n];
        BnnsAesCtr128::new(42).fill_uniform(&mut uniforms, 0.0, 1.0);
        BnnsAesCtr128::new(42).fill_categorical(&mut cats, &probs, false);
        for (i, (&u, &c)) in uniforms.iter().zip(cats.iter()).enumerate() {
            assert_eq!(
                c as usize,
                bnns_categorical_from_uniform(u, &probs),
                "categorical mismatch at {i}"
            );
        }
        let mut log_cats = vec![0.0; n];
        let log_probs: Vec<f32> = probs.iter().map(|p| p.ln()).collect();
        BnnsAesCtr128::new(42).fill_categorical(&mut log_cats, &log_probs, true);
        assert_eq!(cats, log_cats);
    }

    #[test]
    fn entropy_seeds_differ_and_a_fresh_state_replays_its_seed() {
        let mut a = [0.0; 32];
        let mut b = [0.0; 32];
        BnnsAesCtr128::from_entropy().fill_uniform(&mut a, 0.0, 1.0);
        BnnsAesCtr128::from_entropy().fill_uniform(&mut b, 0.0, 1.0);
        assert_ne!(a, b);
        let seed: u64 = 0x0123_4567_89ab_cdef;
        let mut state = [0u8; BNNS_AES_CTR_STATE_SIZE];
        let le = seed.to_le_bytes();
        state[..8].copy_from_slice(&le);
        state[8..16].copy_from_slice(&le);
        assert!(bnns_generator_state_is_fresh(&state));
        assert_eq!(bnns_seed_from_generator_state(&state), Some(seed));
        let mut from_state = [0.0; 8];
        let mut from_seed = [0.0; 8];
        BnnsAesCtr128::try_from_fresh_generator_state(&state)
            .unwrap()
            .fill_uniform(&mut from_state, 0.0, 1.0);
        BnnsAesCtr128::new(seed).fill_uniform(&mut from_seed, 0.0, 1.0);
        assert_eq!(from_state, from_seed);
        state[32] = 4;
        assert!(!bnns_generator_state_is_fresh(&state));
        assert!(BnnsAesCtr128::try_from_fresh_generator_state(&state).is_none());
    }
}
