// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The product's readings, regions and refusals end to end on the chosen device. Run with
//! `--test-threads=1`; the processor-forced subjects live in `processor_checks`.

mod support;

#[path = "hand_run/gpu/body_qk.rs"]
mod body_qk;
#[path = "hand_run/gpu/ced_tagger.rs"]
mod ced_tagger;
#[path = "hand_run/gpu/lane_decode.rs"]
mod lane_decode;
#[path = "hand_run/gpu/lane_pass_census.rs"]
mod lane_pass_census;
#[path = "hand_run/gpu/plane_rebuild.rs"]
mod plane_rebuild;
#[path = "hand_run/gpu/product_checks.rs"]
mod product_checks;
#[path = "hand_run/gpu/sound_decoder_scratch.rs"]
mod sound_decoder_scratch;
#[path = "hand_run/gpu/speak_readback.rs"]
mod speak_readback;
#[path = "hand_run/gpu/transcribe_build.rs"]
mod transcribe_build;
