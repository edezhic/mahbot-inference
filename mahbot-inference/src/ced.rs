// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The CED tagger: AudioSet labels over the pinned music pool.

use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow, bail};
use mahbot_rlx_flow::{FlowCtx, FlowValue, LayerStage, ModelFlow, StageArtifacts};
use mahbot_rlx_ir::hir::HirGraphExt;
use mahbot_rlx_ir::op::{Activation, MaskKind};
use mahbot_rlx_ir::{DType, HirNodeId, Shape};

use crate::emit::{self, LoaderWeights};
use crate::graphs;
use crate::loader::{CedConfig, Model, Store};

pub const CED_MODEL: &str = "ced-small-f16.gguf";

pub const CED_MODEL_SOURCE: (&str, &str, &str) = (
    "mudler/ced-gguf",
    "b5e9a4aad6438763c8da16079d77563fbed35c65",
    "c391ed8697a1b08d7c1a463e4940a5c3a2f670e0544ab0d8ee23b544583602a8",
);

pub struct Mel {
    pub values: Vec<f32>,
    pub frames: usize,
    pub n_mels: usize,
    pub floor: f32,
}

pub struct Tag {
    pub start: usize,
    pub end: usize,
    pub index: usize,
    pub score: f32,
}

fn mel_threads(samples: usize) -> usize {
    if samples < MEL_THREAD_MIN_SAMPLES {
        return 1;
    }
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(MEL_THREADS_MAX)
}

const MEL_THREAD_MIN_SAMPLES: usize = 16_000;

const MEL_THREADS_MAX: usize = 12;

const MEL_CHUNKS_PER_WORKER: usize = 4;

const MEL_STACK_BYTES: usize = 128 * 1024;

struct Job<'a> {
    from: usize,
    to: usize,
    rows: Vec<&'a mut [f32]>,
}

struct Fft {
    half: usize,
    rev: Vec<u32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    split_cos: Vec<f32>,
    split_sin: Vec<f32>,
}

impl Fft {
    fn new(n: usize) -> Result<Self> {
        if n < 4 || !n.is_power_of_two() {
            bail!(
                "the tagger's front end is a radix-2 FFT of at least four points and `n_fft` is {n}"
            );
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

    fn power_into(&self, frame: &[f32], out: &mut [f32], re: &mut [f32], im: &mut [f32]) {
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

struct FrontEnd {
    bands: Vec<(usize, Vec<f32>)>,
    window: Vec<f32>,
    n_mels: usize,
    n_freqs: usize,
    n_fft: usize,
    hop: usize,
    multiplier: f32,
    amin: f32,
    top_db: f32,
    fft: Fft,
}

impl FrontEnd {
    fn new(config: &CedConfig, filterbank: Vec<f32>, window: Vec<f32>) -> Result<Self> {
        let want = config.n_mels * config.n_freqs;
        if filterbank.len() != want {
            bail!(
                "`ced.mel_filterbank` has {} values, `{} × {}` mel bins want {want}",
                filterbank.len(),
                config.n_mels,
                config.n_freqs
            );
        }
        if window.len() != config.win_size {
            bail!(
                "`ced.mel_window` has {} values, `ced.win_size` is {}",
                window.len(),
                config.win_size
            );
        }
        if config.hop_size == 0 {
            bail!("`ced.hop_size` is 0");
        }
        if config.n_freqs != config.n_fft / 2 + 1 {
            bail!(
                "`ced.n_freqs` is {}, not the {} bins a {}-point real transform has",
                config.n_freqs,
                config.n_fft / 2 + 1,
                config.n_fft
            );
        }
        let bands = (0..config.n_mels)
            .map(|m| {
                let row = &filterbank[m * config.n_freqs..(m + 1) * config.n_freqs];
                let first = row.iter().position(|v| *v != 0.0).unwrap_or(row.len());
                let last = row.iter().rposition(|v| *v != 0.0).map_or(first, |i| i + 1);
                (first, row[first..last].to_vec())
            })
            .collect();
        Ok(Self {
            bands,
            window,
            n_mels: config.n_mels,
            n_freqs: config.n_freqs,
            n_fft: config.n_fft,
            hop: config.hop_size,
            multiplier: config.a2db_multiplier,
            amin: config.a2db_amin,
            top_db: config.a2db_top_db,
            fft: Fft::new(config.n_fft)?,
        })
    }

    fn log_mel(&self, samples: &[f32]) -> Result<Mel> {
        let pad = self.n_fft / 2;
        if samples.len() <= pad {
            bail!(
                "the front end reflect-pads {pad} samples each side, so it needs more than \
                 {pad} samples — got {}",
                samples.len()
            );
        }
        let frames = 1 + samples.len() / self.hop;
        let mut values = vec![0f32; self.n_mels * frames];
        self.transform(samples, frames, &mut values);
        let mut max_db = f32::NEG_INFINITY;
        for v in values.iter_mut() {
            let db = self.multiplier * v.max(self.amin).log10();
            *v = db;
            max_db = max_db.max(db);
        }
        let floor = max_db - self.top_db;
        for v in values.iter_mut() {
            *v = v.max(floor);
        }
        Ok(Mel {
            values,
            frames,
            n_mels: self.n_mels,
            floor,
        })
    }

    fn transform(&self, samples: &[f32], frames: usize, values: &mut [f32]) {
        let workers = mel_threads(samples.len());
        let chunks = (workers * MEL_CHUNKS_PER_WORKER).min(frames);
        if workers < 2 || chunks < 2 {
            let mut rows: Vec<&mut [f32]> = values.chunks_mut(frames).collect();
            self.frames_into(samples, 0, frames, &mut rows);
            return;
        }
        let per = frames.div_ceil(chunks);
        let mut jobs: Vec<Job<'_>> = (0..chunks)
            .map(|k| (k * per, ((k + 1) * per).min(frames)))
            .filter(|(from, to)| from < to)
            .map(|(from, to)| Job {
                from,
                to,
                rows: Vec::with_capacity(self.n_mels),
            })
            .collect();
        for row in values.chunks_mut(frames) {
            let mut rest = row;
            for job in &mut jobs {
                let (head, tail) = rest.split_at_mut(job.to - job.from);
                job.rows.push(head);
                rest = tail;
            }
        }
        debug_assert_eq!(
            jobs.iter().map(|job| job.to - job.from).sum::<usize>(),
            frames,
            "the mel's chunks tile the frame range: a hole would be a run of zeros, not a panic"
        );
        let work = Mutex::new(jobs);
        std::thread::scope(|scope| {
            let mut spawned = 0;
            while spawned + 1 < workers {
                match std::thread::Builder::new()
                    .stack_size(MEL_STACK_BYTES)
                    .spawn_scoped(scope, || self.drain(samples, &work))
                {
                    Ok(_) => spawned += 1,
                    Err(_) => break,
                }
            }
            self.drain(samples, &work);
        });
    }

    fn drain(&self, samples: &[f32], work: &Mutex<Vec<Job<'_>>>) {
        loop {
            let Some(mut job) = work.lock().unwrap_or_else(|e| e.into_inner()).pop() else {
                return;
            };
            self.frames_into(samples, job.from, job.to, &mut job.rows);
        }
    }

    fn frames_into(&self, samples: &[f32], from: usize, to: usize, rows: &mut [&mut [f32]]) {
        let pad = self.n_fft / 2;
        let mut power = vec![0f32; self.n_freqs];
        let mut frame = vec![0f32; self.n_fft];
        let mut re = vec![0f32; self.fft.half];
        let mut im = vec![0f32; self.fft.half];
        let at = |index: usize| -> f32 {
            let i = index as isize - pad as isize;
            if i < 0 {
                samples[(-i) as usize]
            } else if (i as usize) < samples.len() {
                samples[i as usize]
            } else {
                samples[2 * samples.len() - 2 - i as usize]
            }
        };
        for t in from..to {
            for (j, slot) in frame.iter_mut().enumerate() {
                *slot = at(t * self.hop + j) * self.window[j];
            }
            self.fft.power_into(&frame, &mut power, &mut re, &mut im);
            for (m, (first, weights)) in self.bands.iter().enumerate() {
                let mut acc = 0f32;
                for (w, p) in weights.iter().zip(&power[*first..]) {
                    acc += w * p;
                }
                rows[m][t - from] = acc;
            }
        }
    }
}

fn batch_norm_fold(model: &Model, c: &CedConfig) -> Result<(Vec<f32>, Vec<f32>)> {
    let read = |name: &str| -> Result<Vec<f32>> { Ok(model.f32_file_order(name)?.0) };
    let weight = read("encoder.init_bn.weight")?;
    let bias = read("encoder.init_bn.bias")?;
    let mean = read("encoder.init_bn.running_mean")?;
    let var = read("encoder.init_bn.running_var")?;
    for (name, v) in [
        ("encoder.init_bn.weight", &weight),
        ("encoder.init_bn.bias", &bias),
        ("encoder.init_bn.running_mean", &mean),
        ("encoder.init_bn.running_var", &var),
    ] {
        if v.len() != c.n_mels {
            bail!(
                "`{name}` has {} values, `ced.n_mels` is {}",
                v.len(),
                c.n_mels
            );
        }
    }
    let mut scale = vec![0f32; c.n_mels];
    let mut shift = vec![0f32; c.n_mels];
    for m in 0..c.n_mels {
        let s = weight[m] / (var[m] + c.bn_eps).sqrt();
        scale[m] = s;
        shift[m] = bias[m] - mean[m] * s;
    }
    Ok((scale, shift))
}

fn patch_weight(model: &Model, c: &CedConfig) -> Result<Vec<f32>> {
    let name = "encoder.patch_embed.proj.weight";
    let (conv, dims) = model.f32_file_order(name)?;
    let patch = c.patch_width();
    let want = [c.embed_dim, 1, c.patch_size, c.patch_size];
    if dims != want {
        bail!("`{name}` is {dims:?}, the config says {want:?}");
    }
    if conv.len() != c.embed_dim * patch {
        bail!(
            "`{name}` has {} values, `{} × {patch}` patches want {}",
            conv.len(),
            c.embed_dim,
            c.embed_dim * patch
        );
    }
    let mut wp = vec![0f32; patch * c.embed_dim];
    for oc in 0..c.embed_dim {
        for j in 0..patch {
            wp[j * c.embed_dim + oc] = conv[oc * patch + j];
        }
    }
    Ok(wp)
}

fn position_table(model: &Model, c: &CedConfig) -> Result<Vec<f32>> {
    let (ow, oh, d) = (c.time_tokens(), c.freq_tokens(), c.embed_dim);
    let (time, time_dims) = model.f32_file_order("encoder.time_pos_embed")?;
    let (freq, freq_dims) = model.f32_file_order("encoder.freq_pos_embed")?;
    if time.len() != ow * d {
        bail!(
            "`encoder.time_pos_embed` has {} values, {ow} positions of {d} want {} ({time_dims:?})",
            time.len(),
            ow * d
        );
    }
    if freq.len() != oh * d {
        bail!(
            "`encoder.freq_pos_embed` has {} values, {oh} positions of {d} want {} ({freq_dims:?})",
            freq.len(),
            oh * d
        );
    }
    let mut pos = vec![0f32; ow * oh * d];
    for f in 0..oh {
        for t in 0..ow {
            let row = (f * ow + t) * d;
            for ch in 0..d {
                pos[row + ch] = time[t * d + ch] + freq[f * d + ch];
            }
        }
    }
    Ok(pos)
}

fn ced_linear(
    ctx: &mut FlowCtx<'_>,
    model: &Model,
    value: &FlowValue,
    key: &str,
    bias: Option<HirNodeId>,
    activation: Option<Activation>,
) -> Result<HirNodeId> {
    let p = model.plan(key)?;
    let (k, n) = p.in_out();
    let rows = value.shape.dims()[0].unwrap_static();
    if let Some(b) = bias {
        check_bias_width(key, &ctx.node_shape(b)?, n)?;
    }
    if p.store != Store::F16Linear {
        let y = emit::linear(ctx, value, key)?.hir_id();
        let y = match bias {
            Some(b) => emit::add(ctx, y, b),
            None => y,
        };
        return Ok(match activation {
            None => y,
            Some(a) => emit::act(ctx, a, y, &[rows, n]),
        });
    }
    let w = ctx.hir().param(key, Shape::new(&[k, n], DType::F16));
    Ok(ctx.hir().linear(
        value.hir_id(),
        w,
        bias,
        activation,
        Shape::new(&[rows, n], DType::F32),
    ))
}

fn check_bias_width(key: &str, bias: &Shape, n: usize) -> Result<()> {
    let width = bias.dims().last().map_or(0, |d| d.unwrap_static());
    if width != n {
        bail!("`{key}`: bias is {width} wide, the weight has {n} columns");
    }
    Ok(())
}

fn head_major(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    tokens: usize,
    heads: usize,
    hd: usize,
) -> HirNodeId {
    let r = emit::reshape(ctx, x, &[1, tokens as i64, heads as i64, hd as i64]);
    emit::h(ctx).transpose_(r, vec![0, 2, 1, 3])
}

struct TaggerStage {
    model: Arc<Model>,
    config: CedConfig,
    patch: Vec<f32>,
    pos: Vec<f32>,
}

impl LayerStage for TaggerStage {
    fn name(&self) -> &str {
        "ced_tagger"
    }

    fn emit_layer(
        &self,
        ctx: &mut FlowCtx<'_>,
        input: FlowValue,
    ) -> Result<(FlowValue, StageArtifacts)> {
        let model = &self.model;
        let c = &self.config;
        let d = c.embed_dim;
        let tokens = c.token_count();
        let (heads, hd) = (c.heads, d / c.heads);
        let rows = Shape::new(&[tokens, d], DType::F32);

        let wp = emit::synth_param(
            ctx,
            "ced.patch_weight",
            self.patch.clone(),
            &[c.patch_width(), d],
        );
        let bias = emit::f32_param(ctx, model, "encoder.patch_embed.proj.bias", &[d])?;
        let mut x = ctx
            .hir()
            .linear(input.hir_id(), wp, Some(bias), None, rows.clone());
        let pos = emit::synth_param(ctx, "ced.pos", self.pos.clone(), &[tokens, d]);
        x = emit::add(ctx, x, pos);

        for il in 0..c.depth {
            let p = format!("encoder.blocks.{il}");
            let gamma = emit::f32_param(ctx, model, &format!("{p}.norm1.weight"), &[d])?;
            let beta = emit::f32_param(ctx, model, &format!("{p}.norm1.bias"), &[d])?;
            let n = emit::ln(ctx, x, gamma, beta, c.ln_eps_encoder);
            let v = FlowValue::new(n, rows.clone());
            let qkv_bias = c
                .qkv_bias
                .then(|| emit::f32_param(ctx, model, &format!("{p}.attn.qkv.bias"), &[3 * d]))
                .transpose()?;
            let qkv = ced_linear(
                ctx,
                model,
                &v,
                &format!("{p}.attn.qkv.weight"),
                qkv_bias,
                None,
            )?;
            let q = emit::narrow(ctx, qkv, 1, 0, d);
            let q = head_major(ctx, q, tokens, heads, hd);
            let k = emit::narrow(ctx, qkv, 1, d, d);
            let k = head_major(ctx, k, tokens, heads, hd);
            let v = emit::narrow(ctx, qkv, 1, 2 * d, d);
            let v = head_major(ctx, v, tokens, heads, hd);
            let a = emit::attention(
                ctx,
                q,
                k,
                v,
                heads,
                hd,
                MaskKind::None,
                &[1, heads, tokens, hd],
            );
            let a = emit::h(ctx).transpose_(a, vec![0, 2, 1, 3]);
            let a = emit::reshape(ctx, a, &[tokens as i64, d as i64]);
            let v = FlowValue::new(a, rows.clone());
            let base = emit::f32_param(ctx, model, &format!("{p}.attn.proj.bias"), &[d])?;
            let o = ced_linear(
                ctx,
                model,
                &v,
                &format!("{p}.attn.proj.weight"),
                Some(base),
                None,
            )?;
            x = emit::add(ctx, x, o);

            let ffn = c.ffn();
            let gamma = emit::f32_param(ctx, model, &format!("{p}.norm2.weight"), &[d])?;
            let beta = emit::f32_param(ctx, model, &format!("{p}.norm2.bias"), &[d])?;
            let n = emit::ln(ctx, x, gamma, beta, c.ln_eps_encoder);
            let v = FlowValue::new(n, rows.clone());
            let b = emit::f32_param(ctx, model, &format!("{p}.mlp.fc1.bias"), &[ffn])?;
            let h_lin = ced_linear(
                ctx,
                model,
                &v,
                &format!("{p}.mlp.fc1.weight"),
                Some(b),
                Some(Activation::Gelu),
            )?;
            let v = FlowValue::new(h_lin, Shape::new(&[tokens, ffn], DType::F32));
            let b = emit::f32_param(ctx, model, &format!("{p}.mlp.fc2.bias"), &[d])?;
            let h_lin = ced_linear(
                ctx,
                model,
                &v,
                &format!("{p}.mlp.fc2.weight"),
                Some(b),
                None,
            )?;
            x = emit::add(ctx, x, h_lin);
        }

        let gamma = emit::f32_param(ctx, model, "encoder.norm.weight", &[d])?;
        let beta = emit::f32_param(ctx, model, "encoder.norm.bias", &[d])?;
        let x = emit::ln(ctx, x, gamma, beta, c.ln_eps_encoder);
        let pooled = emit::h(ctx).mean(x, vec![0], true);
        let gamma = emit::f32_param(ctx, model, "outputlayer.0.weight", &[d])?;
        let beta = emit::f32_param(ctx, model, "outputlayer.0.bias", &[d])?;
        let pooled = emit::ln(ctx, pooled, gamma, beta, c.ln_eps_head);
        let v = FlowValue::new(pooled, Shape::new(&[1, d], DType::F32));
        let b = emit::f32_param(ctx, model, "outputlayer.1.bias", &[c.output_dim])?;
        let y = ced_linear(
            ctx,
            model,
            &v,
            "outputlayer.1.weight",
            Some(b),
            Some(Activation::Sigmoid),
        )?;
        let out = Shape::new(&[1, c.output_dim], DType::F32);
        Ok((
            FlowValue::new(y, out.clone()),
            StageArtifacts::hidden_only(out),
        ))
    }
}

pub struct Tagger {
    config: CedConfig,
    labels: Vec<String>,
    front: FrontEnd,
    bn_scale: Vec<f32>,
    bn_shift: Vec<f32>,
    compiled: graphs::Compiled,
}

impl Tagger {
    pub fn open(path: &Path) -> Result<Self> {
        let model = Arc::new(Model::open_ced(path)?);
        let config = model
            .ced
            .clone()
            .ok_or_else(|| anyhow!("{} opened without a `ced` config", path.display()))?;
        let (filterbank, window) = model.ced_front_end()?;
        let front = FrontEnd::new(&config, filterbank, window)
            .with_context(|| format!("{}: the front end", path.display()))?;
        let (bn_scale, bn_shift) = batch_norm_fold(&model, &config)?;
        let patch = patch_weight(&model, &config)?;
        let pos = position_table(&model, &config)?;
        let labels = config.labels.clone();

        let stage = TaggerStage {
            model: model.clone(),
            config: config.clone(),
            patch,
            pos,
        };
        let flow = ModelFlow::new("ced_tagger")
            .with_profile(graphs::profile())
            .input(
                "patches",
                Shape::new(&[config.token_count(), config.patch_width()], DType::F32),
            )
            .layer_stage(stage)
            .output("labels");
        let mut weights = LoaderWeights::new(model.clone());
        let mut built = flow.build(&mut weights)?;
        for plan in model.plans.iter().filter(|p| p.store == Store::F16Linear) {
            let (bytes, ..) = model.linear_f16(&plan.name)?;
            built
                .typed_params
                .push((plan.name.clone(), bytes, DType::F16));
        }
        let compiled = graphs::compile_encoder(built)?;
        drop(model);
        Ok(Self {
            config,
            labels,
            front,
            bn_scale,
            bn_shift,
            compiled,
        })
    }

    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    pub fn window_frames(&self) -> usize {
        self.config.target_length
    }

    pub fn hop_frames(&self) -> usize {
        self.config.target_length / 2
    }

    pub fn samples_per_frame(&self) -> usize {
        self.front.hop
    }

    pub fn mel_bytes(&self, frames: usize) -> u64 {
        self.config.n_mels as u64 * frames as u64 * 4
    }

    pub fn log_mel(&self, samples_16k: &[f32]) -> Result<Mel> {
        self.front.log_mel(samples_16k)
    }

    pub fn mel_thread_bytes(&self, samples_16k: usize) -> u64 {
        let scratch = (self.front.n_fft + self.front.n_freqs + 2 * self.front.fft.half) as u64 * 4;
        let workers = mel_threads(samples_16k) as u64;
        let jobs = workers
            * MEL_CHUNKS_PER_WORKER as u64
            * self.front.n_mels as u64
            * std::mem::size_of::<&mut [f32]>() as u64;
        workers * (MEL_STACK_BYTES as u64 + scratch) + jobs
    }

    pub fn probabilities(&mut self, mel: &Mel, start: usize) -> Result<Vec<f32>> {
        let patches = self.patches(mel, start)?;
        let outs = self.compiled.runner.run_slices(&[("patches", &patches)]);
        let out = outs
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("the tagger graph returned no output"))?;
        if out.len() != self.config.output_dim {
            bail!(
                "the tagger graph returned {} values, `ced.outputdim` is {}",
                out.len(),
                self.config.output_dim
            );
        }
        Ok(out)
    }

    pub fn tags(&mut self, mel: &Mel) -> Result<Vec<Tag>> {
        let (window, hop) = (self.window_frames(), self.hop_frames());
        if hop == 0 {
            bail!("`ced.target_length` is {window}: half a window is no hop at all");
        }
        let mut starts: Vec<usize> = (0..)
            .map(|i| i * hop)
            .take_while(|s| s + window <= mel.frames)
            .collect();
        let tail = mel.frames.saturating_sub(window);
        if starts.last().copied() != Some(tail) {
            starts.push(tail);
        }
        let mut tags = Vec::with_capacity(starts.len());
        for start in starts {
            let probabilities = self.probabilities(mel, start)?;
            let (index, score) = top1(&probabilities);
            tags.push(Tag {
                start,
                end: start + window,
                index,
                score,
            });
        }
        Ok(tags)
    }

    pub fn label_of(
        &self,
        tags: &[Tag],
        start_frame: usize,
        end_frame: usize,
    ) -> Option<(usize, f32)> {
        collapse(tags, self.config.output_dim, start_frame, end_frame)
    }

    fn patches(&self, mel: &Mel, start: usize) -> Result<Vec<f32>> {
        patch_matrix(mel, start, &self.config, &self.bn_scale, &self.bn_shift)
    }
}

fn patch_matrix(
    mel: &Mel,
    start: usize,
    c: &CedConfig,
    bn_scale: &[f32],
    bn_shift: &[f32],
) -> Result<Vec<f32>> {
    if mel.n_mels != c.n_mels || mel.values.len() != mel.n_mels * mel.frames {
        bail!(
            "mel is {} bins × {} frames, the model's front is {} bins",
            mel.n_mels,
            mel.frames,
            c.n_mels
        );
    }
    let (ps, ts) = (c.patch_size, c.patch_stride);
    let (ow, oh) = (c.time_tokens(), c.freq_tokens());
    let mut patches = vec![0f32; ow * oh * c.patch_width()];
    for f in 0..oh {
        for t in 0..ow {
            let row = (f * ow + t) * c.patch_width();
            for kh in 0..ps {
                let m = f * ts + kh;
                let (scale, shift) = (bn_scale[m], bn_shift[m]);
                for kw in 0..ps {
                    let u = start + t * ts + kw;
                    let v = if u < mel.frames {
                        mel.values[m * mel.frames + u]
                    } else {
                        mel.floor
                    };
                    patches[row + kw + ps * kh] = v * scale + shift;
                }
            }
        }
    }
    Ok(patches)
}

fn collapse(
    tags: &[Tag],
    labels: usize,
    start_frame: usize,
    end_frame: usize,
) -> Option<(usize, f32)> {
    let mut weight = vec![0usize; labels];
    let mut first = vec![usize::MAX; labels];
    for (i, tag) in tags.iter().enumerate() {
        let overlap = tag
            .end
            .min(end_frame)
            .saturating_sub(tag.start.max(start_frame));
        if overlap == 0 || tag.index >= weight.len() {
            continue;
        }
        weight[tag.index] += overlap;
        if first[tag.index] == usize::MAX {
            first[tag.index] = i;
        }
    }
    let mut best: Option<(usize, usize, usize)> = None;
    for (index, &w) in weight.iter().enumerate() {
        if w == 0 {
            continue;
        }
        let at = first[index];
        let better = match best {
            None => true,
            Some((bw, bf, _)) => w > bw || (w == bw && at < bf),
        };
        if better {
            best = Some((w, at, index));
        }
    }
    let (_, at, index) = best?;
    Some((index, tags[at].score))
}

fn top1(values: &[f32]) -> (usize, f32) {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (i, &v) in values.iter().enumerate() {
        if v > best.1 {
            best = (i, v);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_gguf::{GgufWriter, MetaValue};

    fn config(n_mels: usize, n_freqs: usize, n_fft: usize, hop: usize) -> CedConfig {
        CedConfig {
            embed_dim: 384,
            depth: 12,
            heads: 6,
            mlp_ratio: 4.0,
            output_dim: 527,
            qkv_bias: true,
            patch_size: 16,
            patch_stride: 16,
            target_length: 1012,
            pooling: "mean".into(),
            ln_eps_encoder: 1e-6,
            ln_eps_head: 1e-5,
            bn_eps: 1e-5,
            sample_rate: 16_000,
            n_mels,
            n_fft,
            win_size: n_fft,
            hop_size: hop,
            n_freqs,
            f_min: 0.0,
            f_max: 8000.0,
            center: true,
            a2db_multiplier: 10.0,
            a2db_amin: 1e-10,
            a2db_top_db: 120.0,
            a2db_ref: 1.0,
            labels: Vec::new(),
        }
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
        let fft = Fft::new(n).expect("512 is a power of two");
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

    fn band_front_end() -> (CedConfig, FrontEnd) {
        let config = config(8, 257, 512, 160);
        let mut filterbank = vec![0f32; 8 * 257];
        for m in 0..8 {
            for f in 8 * m..8 * m + 8 {
                filterbank[m * 257 + f] = 1.0;
            }
        }
        let window = vec![1f32; 512];
        let front = FrontEnd::new(&config, filterbank, window).expect("the band filter bank");
        (config, front)
    }

    #[test]
    fn a_440_hz_tone_peaks_in_the_mel_row_that_holds_440_hz() {
        let (_, front) = band_front_end();
        let samples: Vec<f32> = (0..16_000)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();
        let mel = front.log_mel(&samples).expect("a one-second tone");
        assert_eq!(mel.frames, 1 + samples.len() / front.hop);
        assert_eq!(mel.values.len(), mel.n_mels * mel.frames);
        let frames = mel.frames;
        let row = |m: usize| -> f32 {
            let mid = frames / 2;
            mel.values[m * frames + mid]
        };
        let peak = (0..mel.n_mels)
            .fold((0usize, f32::NEG_INFINITY), |best, m| {
                let v = row(m);
                if v > best.1 { (m, v) } else { best }
            })
            .0;
        println!(
            "tone: peak band {peak} at {:.1} dB, band 2 {:.1} dB",
            row(peak),
            row(2)
        );
        assert_eq!(peak, 1, "440 Hz belongs to band 1, not band {peak}");
        assert!(
            row(1) > row(2) + 20.0,
            "the tone's own band {:.1} dB is not well clear of the next ({:.1} dB)",
            row(1),
            row(2)
        );
    }

    #[test]
    fn a_bias_that_is_not_the_weight_width_is_refused() {
        let bias = |dims: &[usize]| Shape::new(dims, DType::F32);
        assert!(check_bias_width("w", &bias(&[16]), 16).is_ok());
        let err = check_bias_width("w", &bias(&[8]), 16)
            .expect_err("half a bias")
            .to_string();
        assert!(err.contains("bias is 8 wide, the weight has 16"), "{err}");
        assert!(check_bias_width("w", &bias(&[]), 16).is_err());
    }

    fn tag(start: usize, end: usize, index: usize, score: f32) -> Tag {
        Tag {
            start,
            end,
            index,
            score,
        }
    }

    #[test]
    fn the_range_s_label_is_the_window_that_covers_most_of_it() {
        let tags = vec![
            tag(0, 100, 4, 0.9),
            tag(100, 200, 7, 0.6),
            tag(200, 300, 7, 0.55),
        ];
        assert_eq!(collapse(&tags, 527, 0, 300), Some((7, 0.6)));
        assert_eq!(collapse(&tags, 527, 10, 90), Some((4, 0.9)));
        assert_eq!(collapse(&tags, 527, 300, 400), None);
        assert_eq!(collapse(&tags, 527, 50, 150), Some((4, 0.9)));
        assert_eq!(collapse(&[], 527, 0, 100), None);
    }

    fn ced_gguf(overrides: &[(&str, MetaValue)], drop: Option<&str>) -> GgufWriter {
        let mut w = GgufWriter::new();
        let mut meta: Vec<(&str, MetaValue)> = vec![
            ("general.architecture", MetaValue::String("ced".into())),
            ("ced.embed_dim", MetaValue::U32(384)),
            ("ced.depth", MetaValue::U32(12)),
            ("ced.num_heads", MetaValue::U32(6)),
            ("ced.mlp_ratio", MetaValue::F32(4.0)),
            ("ced.outputdim", MetaValue::U32(3)),
            ("ced.qkv_bias", MetaValue::Bool(true)),
            ("ced.patch_size", MetaValue::U32(16)),
            ("ced.patch_stride", MetaValue::U32(16)),
            ("ced.target_length", MetaValue::U32(1012)),
            ("ced.pooling", MetaValue::String("mean".into())),
            ("ced.ln_eps_encoder", MetaValue::F32(1e-6)),
            ("ced.ln_eps_head", MetaValue::F32(1e-5)),
            ("ced.bn_eps", MetaValue::F32(1e-5)),
            ("ced.sample_rate", MetaValue::U32(16_000)),
            ("ced.n_mels", MetaValue::U32(64)),
            ("ced.n_fft", MetaValue::U32(512)),
            ("ced.win_size", MetaValue::U32(512)),
            ("ced.hop_size", MetaValue::U32(160)),
            ("ced.n_freqs", MetaValue::U32(257)),
            ("ced.f_min", MetaValue::F32(0.0)),
            ("ced.f_max", MetaValue::F32(8000.0)),
            ("ced.center", MetaValue::Bool(true)),
            ("ced.a2db_multiplier", MetaValue::F32(10.0)),
            ("ced.a2db_amin", MetaValue::F32(1e-10)),
            ("ced.a2db_top_db", MetaValue::F32(120.0)),
            ("ced.a2db_ref", MetaValue::F32(1.0)),
            (
                "ced.labels",
                MetaValue::Array(
                    ["Speech", "Music", "Singing"]
                        .map(|s| MetaValue::String(s.into()))
                        .to_vec(),
                ),
            ),
        ];
        meta.retain(|(k, _)| Some(*k) != drop);
        for (key, value) in meta {
            w.set_meta(key, value);
        }
        for (key, value) in overrides {
            w.set_meta(*key, value.clone());
        }
        w
    }

    fn refusal(w: &GgufWriter) -> String {
        let path = std::env::temp_dir().join(format!(
            "mahbot-ced-{}-{:p}.gguf",
            std::process::id(),
            w as *const _
        ));
        w.write_to_path(&path).expect("the synthetic file writes");
        let out = Model::open_ced(&path).err().map(|e| format!("{e:#}"));
        let _ = std::fs::remove_file(&path);
        out.unwrap_or_else(|| panic!("{} was accepted", path.display()))
    }

    #[test]
    fn a_missing_metadata_key_is_refused_by_name() {
        let err = refusal(&ced_gguf(&[], Some("ced.n_mels")));
        println!("refusal: {err}");
        assert!(err.contains("ced.n_mels"), "{err}");
        assert!(err.contains("missing"), "{err}");
    }

    #[test]
    fn a_file_that_is_not_an_audio_tagger_is_refused_by_architecture() {
        let err = refusal(&ced_gguf(
            &[("general.architecture", MetaValue::String("clip".into()))],
            None,
        ));
        println!("refusal: {err}");
        assert!(err.contains("general.architecture"), "{err}");
        assert!(err.contains("ced"), "{err}");
    }
}
