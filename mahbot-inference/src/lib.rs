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

// Every process-global cache this crate holds is cleared here and nowhere else.
pub fn release_process_memory() {
    listen::clear_graph_caches();
    emit::clear_weight_caches();
    host::clear_rope_memo();
    mahbot_rlx_wgpu::buffer::clear_shared_weights();
    mahbot_rlx_cpu::shared_params::clear();
}

const _: () = assert!(
    mahbot_rlx_runtime::HAS_GPU_BACKEND,
    "`mahbot-rlx-runtime` was built without `gpu`: this crate stopped asking for the graphics \
     device, so the runtime's graphics tests no longer exist"
);
