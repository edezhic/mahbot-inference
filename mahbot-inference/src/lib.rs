// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod accuracy;
pub mod bench;
pub mod ced;
mod cold;
pub mod corpus;
pub mod device;
pub mod emit;
mod enrolment;
pub mod flow;
pub mod generate;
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
mod prefix;
pub mod readahead;
pub mod reference;
pub mod report;
mod run;
mod source;

#[cfg(feature = "hand-run")]
#[doc(hidden)]
pub use run::screening_arm_names;
pub mod speaker;
pub mod stand;
pub mod synth;
pub mod tokenizer;
pub mod transcribe;
pub mod vad;
pub mod wake;

/// Release the graphics-side caches when an automatic fallback leaves the graphics device: the
/// shared weight pool and other components' compiled graphics graphs. Generation's own graphs are
/// discarded by its atomic build.
pub(crate) fn release_graphics_memory() {
    listen::clear_graph_caches();
    mahbot_rlx_wgpu::buffer::clear_shared_weights();
}
/// Every process-global cache this crate holds is cleared here, and the graphics-only caches also
/// when automatic fallback leaves the graphics device.
pub fn release_process_memory() {
    release_graphics_memory();
    emit::clear_weight_caches();
    host::clear_rope_memo();
    mahbot_rlx_cpu::shared_params::clear();
    mahbot_rlx_cpu::thunk::clear_score_scratch();
}

const _: () = assert!(
    mahbot_rlx_runtime::HAS_GPU_BACKEND,
    "`mahbot-rlx-runtime` was built without `gpu`: this crate stopped asking for the graphics \
     device, so the runtime's graphics tests no longer exist"
);
