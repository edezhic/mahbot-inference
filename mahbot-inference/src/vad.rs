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

/// One hop's VAD decision at `gain` and `threshold`: the hop is copied into `frame` (a partial one
/// zero-padded) and scaled and clamped to [-1, 1] in one pass — synthesized audio can leave the
/// range and `earshot`'s own range check is a debug assertion — then the detector's score is
/// compared at or above `threshold`, [`VAD_THRESHOLD`] being the product's.
fn speech_at(
    detector: &mut earshot::Detector,
    frame: &mut [f32; HOP_LENGTH],
    samples: &[f32],
    gain: f32,
    threshold: f32,
) -> bool {
    frame.fill(0.0);
    for (slot, &sample) in frame.iter_mut().zip(samples) {
        *slot = (sample * gain).clamp(-1.0, 1.0);
    }
    detector.predict_f32(frame) >= threshold
}

/// One VAD decision over `samples`, chunked at 256 with a partial tail zero-padded.
pub fn is_speech(detector: &mut earshot::Detector, samples: &[f32]) -> bool {
    let mut frame = [0.0f32; HOP_LENGTH];
    // `|`, not `||`: the detector carries state across hops, so every hop must reach it. A
    // short-circuit here would skip the hops after the first speech one and change the answer.
    samples.chunks(HOP_LENGTH).fold(false, |speech, hop| {
        speech | speech_at(detector, &mut frame, hop, 1.0, VAD_THRESHOLD)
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
    speech_mask_at(pcm, detector, gain, VAD_THRESHOLD)
}

/// [`speech_mask`] at an explicit threshold: the detector's operating point as a parameter,
/// for the accuracy measurement that prices it. Nothing in the product asks for a threshold
/// other than [`VAD_THRESHOLD`].
pub(crate) fn speech_mask_at(
    pcm: &[f32],
    detector: &mut earshot::Detector,
    gain: f32,
    threshold: f32,
) -> Vec<bool> {
    let mut frame = [0f32; HOP_LENGTH];
    pcm.chunks_exact(HOP_LENGTH)
        .map(|hop| speech_at(detector, &mut frame, hop, gain, threshold))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The threshold is the caller's: a score can never be below zero or above one, so the two
    /// extremes settle the parameter without depending on the detector's opinion of the audio.
    #[test]
    fn the_threshold_is_the_one_the_caller_asks_for() {
        let pcm = [0.0f32; HOP_LENGTH * 4];
        assert!(
            speech_mask_at(&pcm, &mut earshot::Detector::default(), 1.0, 0.0)
                .iter()
                .all(|&speech| speech),
            "every score is at or above zero"
        );
        assert!(
            speech_mask_at(&pcm, &mut earshot::Detector::default(), 1.0, 2.0)
                .iter()
                .all(|&speech| !speech),
            "no score is at or above two"
        );
    }
}
