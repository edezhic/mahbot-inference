// RLX — versatile ML compiler & runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use anyhow::Result;

use crate::listen::{self, Embedder, SCORE_STRIDE_SAMPLES};

use crate::wake::{self, AdaptiveThreshold, DetectionGeometry, Enrollment};

use crate::guard::Deadline;

pub(crate) use crate::vad::{FRAME_LENGTH, HOP_LENGTH, is_speech, vad_gate};
pub(crate) const SEGMENT_TIMEOUT_HOPS: usize = 19;
pub(crate) const COOLDOWN_SAMPLES: u64 = 3 * listen::SAMPLE_RATE as u64;
const AUDIO_BUFFER_MAX: usize = listen::WINDOW_SAMPLES + 8 * SCORE_STRIDE_SAMPLES;

#[derive(Default)]
pub(crate) struct Turn {
    pub applied: usize,
    pub vetoed: usize,
    pub best_rolling_sum: f32,
    pub bar: f32,
    pub best_cosine: f32,
    pub best_negative_cosine: f32,
}

struct ClipState {
    detector: earshot::Detector,
    audio_buffer: Vec<f32>,
    vad_cursor: usize,
    speech_window: Vec<f32>,
    score_window: Vec<f32>,
    adaptive: AdaptiveThreshold,
    segment_silence_hops: usize,
    segment_score_steps: usize,
    last_score_sample_count: usize,
    cooldown_left: u64,
    vad_speech_hops: u64,
    fires: Vec<u64>,
    pending: Vec<Vec<f32>>,
    pending_at: Vec<u64>,
    turn: Turn,
}

impl ClipState {
    fn warmed(thresholds: &wake::Thresholds, static_threshold: f32) -> Self {
        Self {
            detector: earshot::Detector::default(),
            audio_buffer: Vec::new(),
            vad_cursor: 0,
            speech_window: Vec::new(),
            score_window: Vec::new(),
            adaptive: AdaptiveThreshold::warmed(thresholds, static_threshold),
            segment_silence_hops: 0,
            segment_score_steps: 0,
            last_score_sample_count: 0,
            cooldown_left: 0,
            vad_speech_hops: 0,
            fires: Vec::new(),
            pending: Vec::new(),
            pending_at: Vec::new(),
            turn: Turn::default(),
        }
    }
}

pub(crate) struct DetectionStream {
    enrollment: Enrollment,
    geometry: DetectionGeometry,
    clip: ClipState,
    group: usize,
    samples_fed: u64,
    hops: u64,
    windows: usize,
    passes: usize,
    scores: u64,
}

impl DetectionStream {
    pub(crate) fn warm(enrollment: Enrollment) -> Self {
        Self::with_group(enrollment, 1)
    }

    pub(crate) fn paired(enrollment: Enrollment) -> Self {
        Self::with_group(enrollment, listen::PAIR)
    }

    pub(crate) fn grouped(enrollment: Enrollment) -> Self {
        Self::with_group(enrollment, listen::GROUP)
    }

    fn with_group(enrollment: Enrollment, group: usize) -> Self {
        let geometry = enrollment.geometry();
        Self {
            clip: ClipState::warmed(&enrollment.thresholds, geometry.static_threshold),
            enrollment,
            geometry,
            group: group.max(1),
            samples_fed: 0,
            hops: 0,
            windows: 0,
            passes: 0,
            scores: crate::reference::SCORE_DIGEST_SEED,
        }
    }

    pub(crate) fn begin_clip(&mut self) {
        self.clip = ClipState::warmed(&self.enrollment.thresholds, self.geometry.static_threshold);
    }

    pub(crate) fn samples_fed(&self) -> u64 {
        self.samples_fed
    }

    pub(crate) fn take_vad_hops(&mut self) -> u64 {
        core::mem::take(&mut self.clip.vad_speech_hops)
    }

    pub(crate) fn hops(&self) -> u64 {
        self.hops
    }

    pub(crate) fn windows(&self) -> usize {
        self.windows
    }

    pub(crate) fn passes(&self) -> usize {
        self.passes
    }

    pub(crate) fn scores(&self) -> u64 {
        self.scores
    }

    pub(crate) fn take_fires(&mut self) -> usize {
        let fires = self.clip.fires.len();
        self.clip.fires.clear();
        fires
    }

    pub(crate) fn take_turn(&mut self) -> Turn {
        std::mem::take(&mut self.clip.turn)
    }

    pub(crate) fn segment_open(&self) -> bool {
        self.clip.segment_silence_hops < SEGMENT_TIMEOUT_HOPS
    }

    pub(crate) fn feed<E: Embedder>(
        &mut self,
        samples: &[f32],
        embed: &mut E,
        deadline: &Deadline,
        phase: &'static str,
    ) -> Result<()> {
        for chunk in samples.chunks(FRAME_LENGTH) {
            deadline.check(phase)?;
            self.samples_fed += chunk.len() as u64;
            if self.clip.cooldown_left > 0 {
                self.clip.cooldown_left =
                    self.clip.cooldown_left.saturating_sub(chunk.len() as u64);
                self.push(chunk);
                continue;
            }
            self.push(chunk);
            let speech_seen = self.run_hops();
            if self.clip.segment_silence_hops >= SEGMENT_TIMEOUT_HOPS
                && !self.clip.pending.is_empty()
            {
                self.resolve(embed)?;
            }
            self.close_segment_if_silent();
            self.score(speech_seen)?;
            if self.clip.pending.len() >= self.group {
                self.resolve(embed)?;
            }
        }
        Ok(())
    }

    pub(crate) fn flush<E: Embedder>(
        &mut self,
        embed: &mut E,
        deadline: &Deadline,
        phase: &'static str,
    ) -> Result<()> {
        deadline.check(phase)?;
        self.resolve(embed)
    }

    fn push(&mut self, chunk: &[f32]) {
        let excess = push_capped(&mut self.clip.audio_buffer, chunk, AUDIO_BUFFER_MAX);
        self.clip.vad_cursor = self.clip.vad_cursor.saturating_sub(excess);
    }

    fn run_hops(&mut self) -> bool {
        let mut speech_seen = false;
        let mut hop_count = self.clip.segment_silence_hops;
        while self.clip.vad_cursor + FRAME_LENGTH <= self.clip.audio_buffer.len() {
            let frame =
                &self.clip.audio_buffer[self.clip.vad_cursor..self.clip.vad_cursor + FRAME_LENGTH];
            let hop = &frame[..HOP_LENGTH];
            if is_speech(&mut self.clip.detector, hop) {
                speech_seen = true;
                hop_count = 0;
                self.clip.vad_speech_hops += 1;
                push_capped(&mut self.clip.speech_window, hop, listen::WINDOW_SAMPLES);
            } else {
                hop_count += 1;
            }
            self.clip.vad_cursor += HOP_LENGTH;
            self.clip.last_score_sample_count += HOP_LENGTH;
            self.hops += 1;
        }
        self.clip.segment_silence_hops = hop_count;
        speech_seen
    }

    fn close_segment_if_silent(&mut self) {
        if self.clip.segment_silence_hops < SEGMENT_TIMEOUT_HOPS {
            return;
        }
        self.clip.score_window.clear();
        self.clip.adaptive.reset();
        self.clip.segment_silence_hops = 0;
        self.clip.segment_score_steps = 0;
        self.clip.audio_buffer.clear();
        self.clip.speech_window.clear();
        self.clip.vad_cursor = 0;
        self.clip.last_score_sample_count = 0;
    }

    fn score(&mut self, speech_seen: bool) -> Result<()> {
        if self.clip.last_score_sample_count < SCORE_STRIDE_SAMPLES {
            return Ok(());
        }
        if !speech_seen && self.clip.score_window.is_empty() {
            return Ok(());
        }
        self.clip.last_score_sample_count = 0;

        let speech = &self.clip.speech_window;
        let start = speech.len().saturating_sub(listen::WINDOW_SAMPLES);
        if start == speech.len() {
            return Ok(());
        }
        let window = speech[start..].to_vec();
        self.clip.pending.push(window);
        self.clip.pending_at.push(self.samples_fed);
        Ok(())
    }

    fn resolve<E: Embedder>(&mut self, embed: &mut E) -> Result<()> {
        if self.clip.pending.is_empty() {
            return Ok(());
        }
        let windows = std::mem::take(&mut self.clip.pending);
        let at = std::mem::take(&mut self.clip.pending_at);
        let embeddings = embed.embed_group(&windows)?;
        self.windows += windows.len();
        self.passes += 1;
        self.apply(&embeddings, &at);
        Ok(())
    }

    fn apply(&mut self, embeddings: &[Vec<f32>], at: &[u64]) -> Option<u64> {
        let thresholds = self.enrollment.thresholds;
        for (embedding, &fired_at) in embeddings.iter().zip(at) {
            let scored = self.enrollment.score(embedding);
            let total = scored.soft;
            self.clip.turn.applied += 1;
            if scored.vetoed {
                self.clip.turn.vetoed += 1;
            }
            self.scores = crate::reference::score_digest(self.scores, total);
            let adaptive_value = if total < self.geometry.reset {
                self.clip
                    .adaptive
                    .feed(total, &thresholds, self.geometry.static_threshold)
            } else {
                self.clip
                    .adaptive
                    .peek(&thresholds, self.geometry.static_threshold)
            };
            let threshold = adaptive_value.unwrap_or(self.geometry.static_threshold);
            let (fired, rolling_sum) =
                wake::process_score(total, &mut self.clip.score_window, self.geometry, threshold);
            if self.clip.turn.applied == 1 || rolling_sum > self.clip.turn.best_rolling_sum {
                self.clip.turn.best_rolling_sum = rolling_sum;
                self.clip.turn.bar = threshold;
                self.clip.turn.best_cosine = scored.positive_cosine;
                self.clip.turn.best_negative_cosine = scored.negative_cosine;
            }

            self.clip.segment_score_steps += 1;
            if !fired || self.clip.segment_score_steps > wake::WAKE_WORD_MAX_SEGMENT_STEPS {
                continue;
            }

            let since = self.samples_fed.saturating_sub(fired_at);
            self.clip.cooldown_left = COOLDOWN_SAMPLES.saturating_sub(since);
            self.clip.fires.push(fired_at);
            self.soft_reset();
            return Some(fired_at);
        }
        None
    }

    fn soft_reset(&mut self) {
        self.clip.audio_buffer.clear();
        self.clip.vad_cursor = 0;
        self.clip.speech_window.clear();
        self.clip.score_window.clear();
        self.clip.segment_silence_hops = 0;
        self.clip.segment_score_steps = 0;
        self.clip.last_score_sample_count = 0;
    }
}

fn push_capped(buf: &mut Vec<f32>, samples: &[f32], cap: usize) -> usize {
    buf.extend_from_slice(samples);
    let excess = buf.len().saturating_sub(cap);
    buf.drain(..excess);
    excess
}
