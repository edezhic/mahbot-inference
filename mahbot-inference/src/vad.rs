// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

pub const FRAME_LENGTH: usize = 512;

// 256: exactly one `earshot` frame.
pub const HOP_LENGTH: usize = 256;

pub const VAD_THRESHOLD: f32 = 0.5;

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

pub fn is_speech(detector: &mut earshot::Detector, samples: &[f32]) -> bool {
    let mut frame = [0.0f32; HOP_LENGTH];
    // `|`, not `||`: the detector carries state across hops, so a short-circuit would skip the
    // hops after the first speech one and change the answer.
    samples.chunks(HOP_LENGTH).fold(false, |speech, hop| {
        speech | speech_at(detector, &mut frame, hop, 1.0, VAD_THRESHOLD)
    })
}

pub fn vad_gate(pcm: &[f32], detector: &mut earshot::Detector) -> Vec<f32> {
    let mut speech = Vec::new();
    for hop in pcm.chunks(HOP_LENGTH) {
        if is_speech(detector, hop) {
            speech.extend_from_slice(hop);
        }
    }
    speech
}

pub fn speech_mask(pcm: &[f32], detector: &mut earshot::Detector, gain: f32) -> Vec<bool> {
    speech_mask_at(pcm, detector, gain, VAD_THRESHOLD)
}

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
