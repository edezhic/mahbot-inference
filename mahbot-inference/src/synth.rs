// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Synthesis: tokenizer, talker, code predictor and the DAC sound half, to f32 PCM at 24 kHz.

use std::sync::Arc;

use anyhow::{Result, anyhow, bail};

use crate::graphs::{Compiled, DAC_MARGIN, DAC_WINDOW, FRONT_WINDOW, windows};
use crate::loader::{Config, Head, Pair};
use crate::report::Stopwatch;
use crate::tokenizer::Encoder;
use crate::{graphs, host};

pub const SAMPLE_RATE: u32 = 24_000;

const REPEAT_BLOCK: usize = 16;
const REPEAT_SPAN: usize = 32;
const BACKSTOP_PER_ROW: usize = 32;
const BACKSTOP_MIN_FRAMES: usize = 512;

pub const TTS_TEXT_ROWS: usize = 151_936;
pub const TTS_EOS_ID: usize = 151_673;
pub const TTS_PAD_ID: usize = 151_671;
pub const TTS_BOS_ID: usize = 151_672;
pub const TTS_ROLE_IDS: [usize; 3] = [151_644, 77_091, 198];
const TTS_PROMPT_ROWS: usize = TTS_ROLE_IDS.len() + 6;
pub const TTS_CODEC_PAD: usize = 2_148;
pub const TTS_CODEC_BOS: usize = 2_149;
pub const TTS_CODEC_EOS: usize = 2_150;
pub const TTS_CODEC_NOTTHINK: usize = 2_155;
pub const TTS_CODEC_THINK_BOS: usize = 2_156;
pub const TTS_CODEC_THINK_EOS: usize = 2_157;
pub const TTS_REPEAT_PENALTY: f32 = 1.05;

pub(crate) fn suppress_service(logits: &mut [f32], vocab: usize) {
    let first = vocab.saturating_sub(1024);
    for id in first..vocab.min(logits.len()) {
        if id != TTS_CODEC_EOS {
            logits[id] = f32::NEG_INFINITY;
        }
    }
}

pub(crate) fn apply_repetition(logits: &mut [f32], seen: &[usize], penalty: f32) {
    for &id in seen {
        if let Some(v) = logits.get_mut(id) {
            *v = if *v > 0.0 { *v / penalty } else { *v * penalty };
        }
    }
}

fn self_repeating(level0: &[usize]) -> Option<usize> {
    if level0.len() < REPEAT_SPAN {
        return None;
    }
    let tail = &level0[level0.len() - REPEAT_SPAN..];
    (1..=REPEAT_BLOCK).find(|&period| (period..REPEAT_SPAN).all(|i| tail[i] == tail[i - period]))
}

fn frame_bound(rows: usize, limit: usize) -> usize {
    (rows * BACKSTOP_PER_ROW)
        .max(BACKSTOP_MIN_FRAMES)
        .min(limit)
}

fn fits_context(rows: usize, context: usize) -> bool {
    TTS_PROMPT_ROWS + rows < context
}

pub(crate) struct TalkerPrompt {
    pub x: Vec<f32>,
    pub rows: usize,
    pub trailing: Vec<Vec<f32>>,
    pub pad: Vec<f32>,
}

pub(crate) fn talker_prompt(
    body: &crate::loader::Model,
    d: usize,
    speaker_embed: &[f32],
    text_ids: &[usize],
) -> Result<TalkerPrompt> {
    let first_text_id = *text_ids
        .first()
        .ok_or_else(|| anyhow!("the tokenizer gave no text tokens"))?;
    let mut wanted: Vec<usize> = Vec::new();
    wanted.extend_from_slice(&TTS_ROLE_IDS);
    wanted.extend_from_slice(text_ids);
    wanted.push(first_text_id);
    wanted.extend_from_slice(&[TTS_EOS_ID, TTS_PAD_ID, TTS_BOS_ID]);
    for &id in &[
        TTS_CODEC_NOTTHINK,
        TTS_CODEC_THINK_BOS,
        TTS_CODEC_THINK_EOS,
        TTS_CODEC_PAD,
        TTS_CODEC_BOS,
    ] {
        wanted.push(TTS_TEXT_ROWS + id);
    }
    wanted.sort_unstable();
    wanted.dedup();
    let picks: Vec<(usize, usize)> = wanted.iter().map(|&id| (0, id)).collect();
    let table_rows = body.table_rows_f32("token_embd.weight", &picks, d)?;
    let row = |id: usize| -> Result<Vec<f32>> {
        let at = wanted
            .iter()
            .position(|&v| v == id)
            .ok_or_else(|| anyhow!("prompt row {id} was not read from `token_embd.weight`"))?;
        Ok(table_rows[at].clone())
    };
    let add = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(x, y)| x + y).collect() };
    let codec = |id: usize| row(TTS_TEXT_ROWS + id);

    let mut codec_input: Vec<Vec<f32>> = Vec::with_capacity(6);
    for id in [TTS_CODEC_NOTTHINK, TTS_CODEC_THINK_BOS, TTS_CODEC_THINK_EOS] {
        codec_input.push(codec(id)?);
    }
    codec_input.push(speaker_embed.to_vec());
    codec_input.push(codec(TTS_CODEC_PAD)?);
    codec_input.push(codec(TTS_CODEC_BOS)?);
    let pad = row(TTS_PAD_ID)?;
    let bos = row(TTS_BOS_ID)?;
    let mut prompt: Vec<Vec<f32>> = TTS_ROLE_IDS
        .iter()
        .map(|&id| row(id))
        .collect::<Result<_>>()?;
    for i in 0..codec_input.len() - 1 {
        let base = if i + 2 == codec_input.len() {
            &bos
        } else {
            &pad
        };
        prompt.push(add(base, &codec_input[i]));
    }
    prompt.push(add(
        &row(first_text_id)?,
        &codec_input[codec_input.len() - 1],
    ));
    let mut trailing: Vec<Vec<f32>> = Vec::with_capacity(text_ids.len());
    for &id in &text_ids[1..] {
        trailing.push(row(id)?);
    }
    trailing.push(row(TTS_EOS_ID)?);
    let rows = prompt.len();
    if rows != TTS_PROMPT_ROWS {
        bail!(
            "the talker's prompt came to {rows} rows where its shape is {TTS_PROMPT_ROWS}: this \
             pair cannot render text"
        );
    }
    let mut x = Vec::with_capacity(rows * d);
    for r in &prompt {
        x.extend_from_slice(r);
    }
    Ok(TalkerPrompt {
        x,
        rows,
        trailing,
        pad,
    })
}

pub(crate) fn codec_slice(
    wave: &[f32],
    frames: usize,
    p0: usize,
    p1: usize,
    per: usize,
) -> Vec<f32> {
    let positions = frames * per;
    let c = wave.len() / positions;
    let mut out = Vec::with_capacity(c * (p1 - p0) * per);
    for ch in 0..c {
        let base = ch * positions;
        out.extend_from_slice(&wave[base + p0 * per..base + p1 * per]);
    }
    out
}

pub(crate) fn stitch_window(
    stitched: &mut [f32],
    chunk: &[f32],
    frames: usize,
    part: (usize, usize, usize, usize),
    channels: usize,
    per_out: usize,
) {
    let (p0, _, a, b) = part;
    let span = (part.1 - p0) * per_out;
    for ch in 0..channels {
        let src = ch * span + (a - p0) * per_out;
        let dst = ch * (frames * per_out) + a * per_out;
        stitched[dst..dst + (b - a) * per_out]
            .copy_from_slice(&chunk[src..src + (b - a) * per_out]);
    }
}

#[derive(Debug)]
pub struct Unspoken(String);

impl Unspoken {
    fn raised(reason: String) -> anyhow::Error {
        anyhow::Error::new(Self(reason))
    }
}

impl std::fmt::Display for Unspoken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unspoken {}

pub struct Synthesis {
    pair: Arc<Pair>,
    encoder: Encoder,
    cfg: Config,
    body_vocab: usize,
    hkv: usize,
    top_k: usize,
    top_p: f32,
    temperature: f32,
    steps: usize,
    d_talker: usize,
    speaker_embed: Vec<f32>,
    frame: Compiled,
    prefill: Option<(usize, Compiled)>,
    body: Option<(usize, Compiled)>,
    context: usize,
    build_ms: f64,
}

impl Synthesis {
    pub fn new(pair: Arc<Pair>) -> Result<Self> {
        Self::with_embedding(pair, crate::speaker::SPEAKER_EMBED.to_vec())
    }

    pub fn with_embedding(pair: Arc<Pair>, speaker_embed: Vec<f32>) -> Result<Self> {
        let cfg = pair.body.config().clone();
        if speaker_embed.len() != cfg.d {
            bail!(
                "pair `{}` + `{}`: the speaker vector is {} wide — expected the \
                 talker's {}-wide prompt row (`token_embd.weight`'s pad row)",
                pair.body.path.display(),
                pair.sound.path.display(),
                speaker_embed.len(),
                cfg.d
            );
        }

        let context = pair.body.context_length()?;
        let body_vocab = match cfg.head {
            Head::Separate { vocab, .. } | Head::Tied { vocab, .. } => vocab,
        };
        let hkv = cfg.kv_heads * cfg.head_dim;
        let (top_k, top_p, temperature) = pair.body.sampling();
        let steps = graphs::code_predictor_steps(&pair.sound)?;
        let capacity_pred = steps + 1;
        let (d_talker, _) = pair.sound.code_proj_widths()?;

        let sampler = graphs::SampleSpec {
            top_k,
            top_p,
            temperature,
            seed: 0,
        };
        let (encoder, frame) = crate::overlap::opens(
            "vocabulary",
            || Encoder::from_file(&pair.body.file),
            || {
                crate::report::compiled("tts-frame", || {
                    graphs::tts_code_predictor_frame(pair.sound.clone(), capacity_pred, sampler)
                })
            },
        )?;

        Ok(Self {
            pair,
            encoder,
            cfg,
            body_vocab,
            hkv,
            top_k,
            top_p,
            temperature,
            steps,
            d_talker,
            speaker_embed,
            frame,
            prefill: None,
            body: None,
            context,
            build_ms: 0.0,
        })
    }

    pub fn synthesize(&mut self, text: &str, seed: u64) -> Result<Vec<f32>> {
        self.build_ms = 0.0;
        let text_ids = self.encoder.encode(text);
        if text_ids.is_empty() {
            return Err(Unspoken::raised(format!(
                "the tokenizer gave no text tokens for `{text}`"
            )));
        }
        let frames = self.generate(&text_ids, seed)?;
        self.render_sound(&frames)
    }

    #[must_use]
    pub fn build_ms(&self) -> f64 {
        self.build_ms
    }

    fn generate(&mut self, text_ids: &[usize], seed: u64) -> Result<Vec<Vec<usize>>> {
        let d = self.cfg.d;
        if !fits_context(text_ids.len(), self.context) {
            return Err(Unspoken::raised(format!(
                "the text is {} tokens and the talker's {}-row context leaves {} rows beside \
                 the prompt, one of them for the frame that answers end-of-speech: this text \
                 cannot be spoken whole",
                text_ids.len(),
                self.context,
                self.context.saturating_sub(TTS_PROMPT_ROWS)
            )));
        }
        let prompt = talker_prompt(&self.pair.body, d, &self.speaker_embed, text_ids)?;
        let TalkerPrompt {
            x: prompt_x,
            rows: prompt_rows,
            trailing,
            pad,
            ..
        } = prompt;
        if self
            .prefill
            .as_ref()
            .is_none_or(|(rows, _)| *rows != prompt_rows)
        {
            self.prefill = None;
            let t = Stopwatch::start();
            let compiled = crate::report::compiled("tts-prefill", || {
                graphs::body_new_rows_head_chain(self.pair.body.clone(), prompt_rows, 1, 0, true)
            })?;
            self.build_ms += t.ms();
            self.prefill = Some((prompt_rows, compiled));
        }
        let prefill = &mut self.prefill.as_mut().expect("prompt graph").1;
        let (cos, sin) = host::rope_tables_at(
            0,
            prompt_rows,
            self.cfg.head_dim,
            self.cfg.rope_base as f64,
            &[],
        );
        let cos: Vec<f32> = cos.iter().map(|v| *v as f32).collect();
        let sin: Vec<f32> = sin.iter().map(|v| *v as f32).collect();
        let p = prefill.run_slices(&[("x", &prompt_x), ("cos", &cos), ("sin", &sin)]);
        if p.len() < 4 {
            return Err(anyhow!(
                "the talker prefill returned {} outputs, expected hidden, k, v and logits",
                p.len()
            ));
        }
        let hidden = p[0]
            .get((prompt_rows - 1) * d..prompt_rows * d)
            .ok_or_else(|| anyhow!("the talker prefill returned no last prompt row"))?
            .to_vec();
        let mut logits = p[3]
            .get(..self.body_vocab)
            .ok_or_else(|| anyhow!("the talker prefill returned {} logits", p[3].len()))?
            .to_vec();

        let (mut capacity, mut body) = self.take_body(prompt_rows + graphs::CACHE_BUCKET)?;
        let layers = self.cfg.layers;
        let kv_span = layers * prompt_rows * self.hkv;
        let k_rows = p
            .get(1)
            .filter(|v| v.len() >= kv_span)
            .ok_or_else(|| anyhow!("the talker prefill returned no prompt keys"))?;
        let v_rows = p
            .get(2)
            .filter(|v| v.len() >= kv_span)
            .ok_or_else(|| anyhow!("the talker prefill returned no prompt values"))?;
        let mut mask = body.runner.resident_cache_planes(
            layers,
            capacity,
            prompt_rows,
            self.hkv,
            k_rows,
            v_rows,
        )?;
        drop(p);

        let mut code_seen: Vec<usize> = Vec::new();
        let mut draw_index = 0u64;
        suppress_service(&mut logits, self.body_vocab);
        apply_repetition(&mut logits, &code_seen, TTS_REPEAT_PENALTY);
        let mut code0 = host::draw(
            &logits,
            self.top_k,
            self.top_p,
            self.temperature,
            seed + draw_index,
        );
        draw_index += 1;
        let mut hidden = hidden;
        let mut all_codes: Vec<Vec<usize>> = Vec::new();
        let mut written = prompt_rows;
        let limit = self.context.saturating_sub(prompt_rows);
        let bound = frame_bound(trailing.len(), limit);
        let mut looped: Option<usize> = None;
        for f in 0..bound {
            if f >= 2 && code0 == TTS_CODEC_EOS {
                break;
            }
            code_seen.push(code0);
            if let Some(period) = self_repeating(&code_seen) {
                looped = Some(period);
                break;
            }
            if written == capacity {
                let (cap, grown, grown_mask) = self.grow_body(capacity, body)?;
                body = grown;
                capacity = cap;
                mask = grown_mask;
            }
            let mut frame_codes = vec![code0];
            let code0_embed = self
                .pair
                .body
                .table_rows_f32("token_embd.weight", &[(0, TTS_TEXT_ROWS + code0)], d)?
                .into_iter()
                .next()
                .ok_or_else(|| anyhow!("no `token_embd` row for codec id {code0}"))?;

            let seeds = graphs::predictor_draw_seeds(
                seed,
                draw_index,
                self.steps,
                self.top_k,
                self.temperature,
            );
            if !self.frame.runner.set_sample_seeds(&seeds) {
                return Err(anyhow!("the code predictor frame refused its draw seeds"));
            }
            let out = self.frame.runner.run_read(
                &[
                    ("hidden".into(), hidden.clone()),
                    ("code0_embed".into(), code0_embed.clone()),
                ],
                &[0],
            );
            let codes = out
                .first()
                .filter(|v| v.len() >= self.steps)
                .ok_or_else(|| {
                    anyhow!("the code predictor frame returned no codes at frame {f}")
                })?;
            for k in 0..self.steps {
                frame_codes.push(codes[k] as usize);
            }
            draw_index += self.steps as u64;

            let mut sum = code0_embed;
            let picks: Vec<(usize, usize)> = (1..=self.steps)
                .map(|level| {
                    frame_codes
                        .get(level)
                        .map(|&id| (level - 1, id))
                        .ok_or_else(|| anyhow!("level {level} has no code"))
                })
                .collect::<Result<_>>()?;
            let embeds =
                self.pair
                    .sound
                    .table_rows_f32("a.gen.code.embd.weight", &picks, self.d_talker)?;
            for e in &embeds {
                for (o, v) in sum.iter_mut().zip(e) {
                    *o += *v;
                }
            }
            if f + 1 < bound {
                let mut x = trailing.get(f).cloned().unwrap_or_else(|| pad.clone());
                for (v, s) in x.iter_mut().zip(&sum) {
                    *v += *s;
                }
                let (cos, sin) = host::rope_tables_at(
                    written,
                    1,
                    self.cfg.head_dim,
                    self.cfg.rope_base as f64,
                    &[],
                );
                let cos: Vec<f32> = cos.iter().map(|v| *v as f32).collect();
                let sin: Vec<f32> = sin.iter().map(|v| *v as f32).collect();
                let body_o = body
                    .runner
                    .run_resident_planes(
                        &[
                            ("x".into(), x),
                            ("cos".into(), cos),
                            ("sin".into(), sin),
                            ("mask".into(), mask.clone()),
                        ],
                        written,
                        self.hkv,
                        &graphs::plane_step_reads(layers),
                    )
                    .ok_or_else(|| anyhow!("the talker refused the resident feed at frame {f}"))?;
                mask[written] = 1.0;
                written += 1;
                hidden = body_o
                    .first()
                    .cloned()
                    .ok_or_else(|| anyhow!("the talker returned no hidden row at frame {f}"))?;
                let mut logits = body_o
                    .get(1)
                    .and_then(|v| v.get(..self.body_vocab))
                    .ok_or_else(|| anyhow!("the talker returned no logits at frame {f}"))?
                    .to_vec();
                suppress_service(&mut logits, self.body_vocab);
                apply_repetition(&mut logits, &code_seen, TTS_REPEAT_PENALTY);
                code0 = host::draw(
                    &logits,
                    self.top_k,
                    self.top_p,
                    self.temperature,
                    seed + draw_index,
                );
                draw_index += 1;
            }
            all_codes.push(frame_codes);
        }
        let frames = all_codes.len();
        self.body = Some((capacity, body));
        if let Some(period) = looped {
            return Err(Unspoken::raised(format!(
                "the talker is repeating itself — its last {REPEAT_SPAN} level-0 codes are one \
                 {period}-code block over and over — after {frames} frames: the text was not \
                 spoken whole"
            )));
        }
        if frames == bound {
            if bound < limit {
                return Err(Unspoken::raised(format!(
                    "the render ran to {frames} frames — its whole backstop of {BACKSTOP_PER_ROW} \
                     frames for each of the {} rows the text takes, floored at \
                     {BACKSTOP_MIN_FRAMES} — without answering end-of-speech, so it is treated \
                     as a runaway: the text was not spoken whole",
                    trailing.len()
                )));
            }
            return Err(Unspoken::raised(format!(
                "the talker filled the {limit} rows its context leaves behind the prompt without \
                 answering end-of-speech: the text was not spoken whole"
            )));
        }
        if frames < trailing.len() {
            return Err(Unspoken::raised(format!(
                "the talker answered end-of-speech after {frames} of the {} rows the text takes: \
                 the text was not spoken whole",
                trailing.len()
            )));
        }
        Ok(all_codes)
    }

    fn take_body(&mut self, start: usize) -> Result<(usize, Compiled)> {
        if let Some((capacity, graph)) = self.body.take() {
            if capacity >= start && capacity <= start + graphs::CACHE_BUCKET {
                return Ok((capacity, graph));
            }
            drop(graph);
        }
        Ok((start, self.compile_body(start)?))
    }

    fn compile_body(&mut self, capacity: usize) -> Result<Compiled> {
        let t = Stopwatch::start();
        let compiled = crate::report::compiled("tts-body", || {
            graphs::body_capacity_chain_planes(self.pair.body.clone(), capacity)
        })?;
        self.build_ms += t.ms();
        Ok(compiled)
    }

    fn grow_body(
        &mut self,
        capacity: usize,
        graph: Compiled,
    ) -> Result<(usize, Compiled, Vec<f32>)> {
        let grown = capacity + graphs::CACHE_BUCKET;
        let rows = graph
            .runner
            .read_plane_rows(self.cfg.layers, capacity, self.hkv)?;
        drop(graph);
        let mut compiled = self.compile_body(grown)?;
        compiled
            .runner
            .write_plane_rows(self.cfg.layers, self.hkv, &rows)?;
        Ok((grown, compiled, graphs::resident_mask(capacity, grown)))
    }

    fn render_sound(&mut self, all_codes: &[Vec<usize>]) -> Result<Vec<f32>> {
        let frames = all_codes.len();
        if frames == 0 {
            return Err(anyhow!("the talker produced no codec frames"));
        }
        let sound = self.pair.sound.clone();
        let levels = sound
            .plan("a.gen.wav.quant.rest.codebook.weight")?
            .ggml_shape[2];
        let mut flat: Vec<f32> = Vec::with_capacity((levels + 1) * frames);
        for level in 0..=levels {
            for f in 0..frames {
                let id = *all_codes
                    .get(f)
                    .and_then(|row| row.get(level))
                    .ok_or_else(|| anyhow!("frame {f} has no code at level {level}"))?;
                flat.push(id as f32);
            }
        }

        let parts = windows(frames, DAC_WINDOW, DAC_MARGIN);
        let groups = graphs::codec_groups();
        let (front_group, dac_groups) = groups
            .split_first()
            .ok_or_else(|| anyhow!("the sound half has no front group"))?;
        let (_wave_d_in, wave_d_tfm) = sound.plan("a.gen.wav.tfm.in_proj.weight")?.in_out();
        let wave_layers = sound
            .plans
            .iter()
            .filter(|p| p.name.starts_with("a.gen.wav.tfm.blk.") && p.name.ends_with(".ln1.weight"))
            .count();
        let wave_heads = 16usize;
        let wave_hd = sound.plan("a.gen.wav.tfm.blk.0.attn_q.weight")?.ggml_shape[1] / wave_heads;
        let wave_hkv = wave_heads * wave_hd;
        let wave_k = sound.plan("a.gen.wav.pre_conv.weight")?.ggml_shape[0];

        let prefix = graphs::FRONT_CARRY;

        let (front_ch, front_per) = graphs::dac_stage_io(front_group.end, 1);
        let mut wave = vec![0f32; front_ch * frames * front_per];
        let mut kv_k = vec![0f32; wave_layers * prefix * wave_hkv];
        let mut kv_v = vec![0f32; wave_layers * prefix * wave_hkv];
        let mut left = vec![0f32; wave_d_tfm * (wave_k - 1)];
        let mut front = graphs::FrontGraphs::build(&sound, frames, front_group.clone())?;
        for (a, b) in windows(frames, FRONT_WINDOW, 0)
            .into_iter()
            .map(|(_, _, a, b)| (a, b))
        {
            let core = b - a;
            let (graph, run_len) = front.pick(a)?;
            let mut chunk = vec![0f32; (levels + 1) * run_len];
            for level in 0..=levels {
                for f in a..b {
                    chunk[level * run_len + (f - a)] = flat[level * frames + f];
                }
            }
            let (cos, sin) = host::rope_tables_at(a, run_len, wave_hd, 1e4, &[]);
            let cos: Vec<f32> = cos.iter().map(|v| *v as f32).collect();
            let sin: Vec<f32> = sin.iter().map(|v| *v as f32).collect();
            let mut inputs: Vec<(&str, &[f32])> = vec![
                ("codes", &chunk),
                ("cos", &cos),
                ("sin", &sin),
                ("left", &left),
            ];
            if a > 0 && prefix > 0 {
                inputs.push(("kpre", &kv_k));
                inputs.push(("vpre", &kv_v));
            }
            let run = graph.run_slices(&inputs);
            if run.len() < 4 {
                return Err(anyhow!(
                    "the wave transformer returned {} outputs, expected waveform + left + k/v",
                    run.len()
                ));
            }
            let chunk = &run[0];
            if chunk.len() != front_ch * run_len * front_per {
                return Err(anyhow!(
                    "the wave transformer ran a {run_len}-frame window and returned {} samples, \
                     expected {} for {front_ch} channels × {run_len} frames × {front_per}",
                    chunk.len(),
                    front_ch * run_len * front_per
                ));
            }
            for ch in 0..front_ch {
                let src = ch * run_len * front_per;
                let dst = ch * frames * front_per + a * front_per;
                wave[dst..dst + core * front_per]
                    .copy_from_slice(&chunk[src..src + core * front_per]);
            }
            let knew = &run[2];
            let vnew = &run[3];
            let rows = knew.len() / (wave_layers * wave_hkv);
            if prefix > 0 && rows > prefix {
                for l in 0..wave_layers {
                    let src = (l * rows + (rows - prefix)) * wave_hkv;
                    let dst = l * prefix * wave_hkv;
                    kv_k[dst..dst + prefix * wave_hkv]
                        .copy_from_slice(&knew[src..src + prefix * wave_hkv]);
                    kv_v[dst..dst + prefix * wave_hkv]
                        .copy_from_slice(&vnew[src..src + prefix * wave_hkv]);
                }
            }
            left = run[1].clone();
        }
        self.build_ms += front.built_ms();
        drop(front);

        let mut lengths: Vec<usize> = parts.iter().map(|&(p0, p1, _, _)| p1 - p0).collect();
        lengths.sort_unstable();
        lengths.dedup();

        for group in dac_groups {
            let (ch_in, per_in) = graphs::dac_stage_io(group.start, 1);
            let expected = ch_in * frames * per_in;
            if wave.len() != expected {
                return Err(anyhow!(
                    "the sound stage {}..{} input is {} values, its stage reads {expected}",
                    group.start,
                    group.end,
                    wave.len()
                ));
            }
            let (ch_out, per_out) = if group.end == graphs::DAC_STAGES {
                (1, graphs::samples_per_frame())
            } else {
                graphs::dac_stage_io(group.end, 1)
            };
            let mut stitched = vec![0f32; ch_out * frames * per_out];
            for &len in &lengths {
                let t = Stopwatch::start();
                let mut graph = graphs::sound_graph(&sound, len, group.clone(), 0)?;
                self.build_ms += t.ms();
                for &(p0, p1, a, b) in &parts {
                    if p1 - p0 != len {
                        continue;
                    }
                    let chunk = codec_slice(&wave, frames, p0, p1, per_in);
                    let run = graph.run_slices(&[("codec_in", &chunk)]);
                    let chunk = run
                        .into_iter()
                        .next()
                        .ok_or_else(|| anyhow!("the sound stage returned no output"))?;
                    stitch_window(
                        &mut stitched,
                        &chunk,
                        frames,
                        (p0, p1, a, b),
                        ch_out,
                        per_out,
                    );
                }
            }
            wave = stitched;
        }

        let expected = frames * graphs::samples_per_frame();
        if wave.len() != expected {
            return Err(anyhow!(
                "the sound half left {} values, a {frames}-frame waveform is {expected}",
                wave.len()
            ));
        }
        Ok(wave)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_is_told_from_a_fault_through_its_context() {
        let refusal = Unspoken::raised("the text was not spoken whole".into())
            .context("synthesis failed for `hello`");
        assert!(refusal.downcast_ref::<Unspoken>().is_some());
        let fault =
            anyhow!("the talker returned no hidden row").context("synthesis failed for `hello`");
        assert!(fault.downcast_ref::<Unspoken>().is_none());
    }

    #[test]
    fn the_backstop_leaves_a_text_ten_times_its_rows() {
        assert_eq!(frame_bound(1, 32_000), BACKSTOP_MIN_FRAMES);
        assert_eq!(frame_bound(100, 32_000), 100 * BACKSTOP_PER_ROW);
        assert_eq!(frame_bound(100, 1_000), 1_000);
    }

    #[test]
    fn a_text_needs_its_rows_and_one_to_answer_end_of_speech() {
        let room = TTS_PROMPT_ROWS + 10;
        assert!(fits_context(9, room));
        assert!(!fits_context(10, room));
    }

    #[test]
    fn the_guard_reads_the_tail_only() {
        let mut codes: Vec<usize> = (0..40).map(|i| i * 3 + 1).collect();
        codes.extend([7; REPEAT_SPAN]);
        assert_eq!(self_repeating(&codes), Some(1));
    }
}
