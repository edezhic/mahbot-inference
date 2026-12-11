// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The CED tagger on the pinned music pool: the front end's shapes, and the split — every vocal
//! clip's five best labels name a voice, no instrumental clip is tagged as speech, and at least
//! one of them is tagged as music or an instrument.

use std::path::PathBuf;

use mahbot_inference::ced::{CED_MODEL, Tagger};
use mahbot_inference::host;
use mahbot_inference::loader;
use mahbot_inference::music;

use crate::support;

/// The installed model directory, or the reason this gate cannot run. A file that exists and
/// does not open is a mis-provisioned run, and fails.
fn models_dir() -> Option<PathBuf> {
    let dir = match loader::models_dir() {
        Ok(dir) => dir,
        Err(error) => {
            println!("skip: {error:#}");
            return None;
        }
    };
    let path = dir.join(CED_MODEL);
    if !path.is_file() {
        println!("skip: {} is not installed", path.display());
        return None;
    }
    Some(dir)
}

/// Every label of the file, the top `n` of one window by probability.
fn top(probabilities: &[f32], labels: &[String], n: usize) -> Vec<(usize, f32)> {
    let mut ranked: Vec<(usize, f32)> = probabilities.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).expect("probabilities compare"));
    ranked.truncate(n);
    for (index, _) in &ranked {
        assert!(*index < labels.len(), "a probability past the label list");
    }
    ranked
}

/// The words the AudioSet ontology uses for the instrumental half of the corpus.
fn is_music_like(label: &str) -> bool {
    let label = label.to_lowercase();
    [
        "music",
        "instrument",
        "piano",
        "orchestra",
        "guitar",
        "electronic",
        "synthesizer",
        "keyboard",
        "drum",
        "percussion",
        "ambient",
        "violin",
        "string",
        "brass",
        "wind",
    ]
    .iter()
    .any(|word| label.contains(word))
}

/// The a cappella clip's own kind of label.
fn is_voice(label: &str) -> bool {
    let label = label.to_lowercase();
    ["sing", "choir", "vocal", "voice", "chant", "hum"]
        .iter()
        .any(|word| label.contains(word))
}

/// An instrument rather than a kind of music: the answer the a cappella clip must not get.
fn is_instrument(label: &str) -> bool {
    let label = label.to_lowercase();
    [
        "instrument",
        "piano",
        "guitar",
        "drum",
        "violin",
        "cello",
        "trumpet",
        "trombone",
        "saxophone",
        "flute",
        "organ",
        "synthesizer",
        "bass",
        "percussion",
        "string",
        "brass",
        "mallet",
    ]
    .iter()
    .any(|word| label.contains(word))
}

#[test]
fn the_eight_music_clips_are_labelled_by_their_split_with_models() {
    let Some(models) = models_dir() else {
        return;
    };
    let Some(pool) = support::pool() else {
        return;
    };
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
        return;
    }
    mahbot_inference::device::pin_gpu();
    let mut tagger = Tagger::open(&models.join(CED_MODEL)).expect("the pinned tagger opens");
    let window = tagger.window_frames();

    // The pool's own table, in its own order, so a renamed clip cannot leave the pins and these
    // assertions describing different files.
    let mut seen: Vec<(&str, bool, String, Vec<String>)> = Vec::with_capacity(pool.len());
    for (clip, path) in music::CLIPS.iter().zip(&pool) {
        let name = clip.path;
        let instrumental = clip.path.starts_with("instrumental/");
        let samples = host::wav_mono_16k(&path.to_string_lossy(), 0, usize::MAX)
            .unwrap_or_else(|e| panic!("{}: {e:#}", path.display()));
        let mel = tagger
            .log_mel(&samples)
            .unwrap_or_else(|e| panic!("{}: {e:#}", path.display()));

        // The hop the region labels are read at is the file's `ced.hop_size`.
        let hop = tagger.samples_per_frame();
        assert_eq!(
            mel.frames,
            1 + samples.len() / hop,
            "{name}: frames = 1 + samples/hop"
        );
        assert_eq!(
            mel.values.len(),
            mel.n_mels * mel.frames,
            "{name}: n_mels · frames"
        );
        assert!(
            mel.values.iter().all(|v| v.is_finite()),
            "{name}: the log-mel has a non-finite value"
        );

        assert!(
            mel.frames >= window,
            "{name}: {} frames is shorter than one {window}-frame window",
            mel.frames
        );
        let start = (mel.frames - window) / 2;
        let probabilities = tagger
            .probabilities(&mel, start)
            .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        assert_eq!(
            probabilities.len(),
            tagger.labels().len(),
            "{name}: one column a label"
        );
        assert_eq!(probabilities.len(), 527, "{name}: the pinned head's width");
        assert!(
            probabilities
                .iter()
                .all(|p| p.is_finite() && (0.0..=1.0).contains(p)),
            "{name}: a probability is outside [0, 1] or not finite"
        );

        let ranked = top(&probabilities, tagger.labels(), 5);
        let label = tagger.labels()[ranked[0].0].clone();
        seen.push((
            name,
            instrumental,
            label,
            ranked
                .iter()
                .map(|(i, _)| tagger.labels()[*i].clone())
                .collect(),
        ));
    }

    // The a cappella clip's own top-1 is `Lullaby`, with `A capella` and `Vocal music` in the five
    // behind it: the bar is that a voice is heard and no instrument leads, not one column.
    let (name, _, label, top5) = seen
        .iter()
        .find(|(name, _, _, _)| *name == "vocal/01-acappella-solfege.wav")
        .expect("the solfège clip is one of the pins");
    assert!(
        !is_instrument(label),
        "{name}: `{label}` is an instrument — an a cappella recording tagged as one \
         is the front end or the patch order being wrong"
    );
    assert!(
        top5.iter().any(|l| is_voice(l)),
        "{name}: none of {top5:?} names a voice"
    );
    for (name, instrumental, _, top5) in &seen {
        assert!(
            *instrumental || top5.iter().any(|l| is_voice(l)),
            "{name}: none of the five labels {top5:?} names a voice"
        );
    }

    let instrumental: Vec<&(&str, bool, String, Vec<String>)> = seen
        .iter()
        .filter(|(_, instrumental, _, _)| *instrumental)
        .collect();
    assert!(
        instrumental
            .iter()
            .any(|(_, _, label, _)| is_music_like(label)),
        "no instrumental clip was tagged as music or an instrument: {instrumental:?}"
    );
    for (name, _, label, _) in instrumental {
        assert!(
            !label.to_lowercase().contains("speech"),
            "{name}: `{label}` is speech, and this clip holds none"
        );
    }
}
