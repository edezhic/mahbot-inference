// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The voice-activity detector both the wake path and the transcription path
//! decide on: one `earshot` predictor at 256-sample hops, and the threshold that
//! turns its score into a decision.
//!
//! The detector carries its own state across hops, so onsets and offsets are
//! judged on one continuous stream — a caller that reset it per window would
//! answer differently at every cut.

/// Samples per VAD frame (the frame length a live microphone delivers).
pub const FRAME_LENGTH: usize = 512;

/// Samples per VAD hop — exactly one `earshot` frame.
pub const HOP_LENGTH: usize = 256;

/// VAD decision threshold: at or above is speech.
pub const VAD_THRESHOLD: f32 = 0.5;

/// One hop's VAD decision, at `gain`: the hop is copied into `frame` (a partial one zero-padded),
/// scaled and clamped to [-1, 1] in one pass — synthesized audio can leave the range and `earshot`
/// asserts on it — and the detector's answer is speech at or above [`VAD_THRESHOLD`], the
/// threshold's one home.
fn speech_at(
    detector: &mut earshot::Detector,
    frame: &mut [f32; HOP_LENGTH],
    samples: &[f32],
    gain: f32,
) -> bool {
    frame.fill(0.0);
    for (slot, &sample) in frame.iter_mut().zip(samples) {
        *slot = (sample * gain).clamp(-1.0, 1.0);
    }
    detector.predict_f32(frame) >= VAD_THRESHOLD
}

/// One VAD decision over `samples`, chunked at 256 with a partial tail zero-padded.
pub fn is_speech(detector: &mut earshot::Detector, samples: &[f32]) -> bool {
    let mut frame = [0.0f32; HOP_LENGTH];
    // `|`, not `||`: the detector carries state across hops, so every hop must reach it. A
    // short-circuit here would skip the hops after the first speech one and change the answer.
    samples.chunks(HOP_LENGTH).fold(false, |speech, hop| {
        speech | speech_at(detector, &mut frame, hop, 1.0)
    })
}

/// The VAD-positive hops of `pcm`, concatenated — the "gated speech" the
/// calibration path encodes. The detector carries across hops, so onsets and
/// offsets are judged on the continuous stream.
pub fn vad_gate(pcm: &[f32], detector: &mut earshot::Detector) -> Vec<f32> {
    let mut speech = Vec::new();
    for hop in pcm.chunks(HOP_LENGTH) {
        if is_speech(detector, hop) {
            speech.extend_from_slice(hop);
        }
    }
    speech
}

/// The per-hop speech mask of a whole input, one entry per complete hop. The
/// samples past the last whole hop are not decided and belong to the caller's
/// last region. This is the detector's own answer, with no hangover and no
/// merging: [`crate::transcribe`] owns those.
///
/// `gain` is applied to every sample before the detector sees it — the detector's own level,
/// set by the caller and independent of the level the recogniser reads at. It is applied to
/// the detector's copy alone, so a level above the PCM range costs the recogniser nothing.
pub fn speech_mask(pcm: &[f32], detector: &mut earshot::Detector, gain: f32) -> Vec<bool> {
    let mut frame = [0f32; HOP_LENGTH];
    pcm.chunks_exact(HOP_LENGTH)
        .map(|hop| speech_at(detector, &mut frame, hop, gain))
        .collect()
}
