// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! MahBot inference: the fork's own model paths and their measurement.
//!
//! [`transcribe`] is the product's one transcription surface: any length of
//! audio in, the regions it holds — times, transcripts and sound labels — out.
//! [`synth`] turns text into speech, [`listen`] turns speech into the encoder's
//! window embedding and a transcript, and [`wake`] holds the enrolment,
//! calibration and rolling decision. [`ced`] is the sound tagger the
//! transcription's labels come from and [`vad`] the voice-activity detector both
//! it and the wake path decide on. [`stand`] is the measurement stand
//! (`mahbot-inference` binary), [`corpus`] the transcription corpus run
//! (`transcription-corpus` binary), [`accuracy`] the transcription accuracy run
//! (`transcription-accuracy` binary) and [`bench`](mod@bench) the wake-word bench, whose corpus
//! the `wake-word-build` binary renders. Every input lives at one fixed path per
//! operating system ([`paths`]); nothing is configured, and the one directory the
//! crate creates is `wake-corpus/` below that root.

pub mod accuracy;
pub mod bench;
pub mod ced;
mod cold;
pub mod corpus;
pub mod device;
pub mod emit;
mod enrolment;
pub mod graphs;
pub mod guard;
pub mod host;
mod host_width;
pub mod lanes;
pub mod listen;
pub mod loader;
pub mod measurements;
pub mod music;
mod overlap;
mod packed;
pub mod paths;
pub mod readahead;
pub mod reference;
pub mod report;
mod run;
mod source;
pub mod speaker;
pub mod stand;
pub mod synth;
pub mod tokenizer;
pub mod transcribe;
pub mod vad;
pub mod wake;

/// Give back every process-wide copy of the models this crate keeps: the decode graph a
/// resident pair holds, the decode's lane graph and its key/value planes, the process's mel
/// graphs, the host copies of the weights, the rotary memo the prompts are built from and the
/// device's shared weight pool — the graphics backend's and the processor's alike. A long-lived
/// caller that has finished a pass drops them here; the next call recompiles and re-reads, so it
/// is a cost, not a state change.
/// Nothing that survives a completed call grows without a bound — the host caches are keyed
/// by tensor, the pool by scope and the rotary memo's tables capped by rows — so this is how
/// a process gets *down* from that bound, not what makes it bounded. A rung's own graphs are
/// not part of this: they belong to the call that built them and are already gone when it
/// returns.
///
/// What this does not do is hand the freed pages back to the operating system: measured on
/// macOS 26.5/arm64, neither dropping a 378 MiB `Vec` nor `malloc_zone_pressure_relief`
/// returns one, so what keeps the footprint down is not keeping a copy, not releasing one
/// later.
pub fn release_process_memory() {
    listen::clear_graph_caches();
    emit::clear_weight_caches();
    host::clear_rope_memo();
    mahbot_rlx_wgpu::buffer::clear_shared_weights();
    mahbot_rlx_cpu::shared_params::clear();
}

// The runtime's graphics tests exist only because this crate asks it for `gpu`, and features
// unify across a workspace build: drop the request and they stop existing. A package-scoped
// build of the runtime alone carries the processor path only, so the requirement is asserted
// here, where it is made.
const _: () = assert!(
    mahbot_rlx_runtime::HAS_GPU_BACKEND,
    "`mahbot-rlx-runtime` was built without `gpu`: this crate stopped asking for the graphics \
     device, so the runtime's graphics tests no longer exist"
);
