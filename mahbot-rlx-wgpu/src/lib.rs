// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! RLX wgpu backend — cross-platform GPU execution via the `wgpu` Rust crate.

pub mod backend;

pub use backend::bf16_packed_dispatch_count;
pub use backend::coop_f16_f32acc_admits;
pub use backend::coop_f16_f32acc_dispatch_count;
pub use backend::coop_f32_direct_dispatch_count;
pub use backend::coop_f32_dispatch_count;
pub use backend::f32_matmul_pinned;
pub use backend::{HostBatch, HostGroup, HostIo, HostPlan, Region};
pub use backend::{
    device_submit_count, device_wait_count, norm_vec4_count, reset_device_counts,
    reset_norm_vec4_count, reset_vec4_move_count, vec4_move_count,
};
pub mod step_profile;
pub mod supported_ops;
pub mod tuning;
pub use supported_ops::SUPPORTED_OPS;
pub mod bandwidth;
pub mod buffer;
pub mod builtin_gpu_kernels;
pub mod calibrate;
pub mod compile_report;
pub mod config;
pub use config::{
    WgpuRuntimeConfig, install_runtime_config, reload_runtime_config, runtime_config,
};
pub mod conv_bwd_host;
pub mod conv_host;
pub mod conv_transpose2d_host;
pub mod conv_transpose3d_host;
pub mod coop_f16_vk;
pub mod coop_probe;
pub mod custom_host;
pub mod device;
pub use device::{fast_math, set_fast_math};
pub mod fft_host;
pub mod gdn_host;
pub mod gguf_gpu;
pub mod gguf_host;
pub mod host_stage;
pub mod im2col_host;
pub mod int8_host;
pub mod iq_grid;
pub mod kernels;
pub mod log_mel_host;
pub mod lstm_host;
pub mod rng_host;
pub mod scan_host;
pub mod unfuse;
pub mod vision_host;
pub mod welch_peaks_host;
pub mod wgpu_gpu_custom;

pub fn is_available() -> bool {
    device::wgpu_device().is_some()
}

/// Refuse a graph the device's buffer limits cannot admit; the typed payload crosses the compile
/// boundary as a capacity refusal rather than a message to parse.
pub(crate) fn refuse_capacity(reason: String) -> ! {
    std::panic::panic_any(mahbot_rlx_compile::CapacityRefusal::new(reason))
}

pub use backend::dense_attention_key_limit;
pub use buffer::{arena_binding_limit, planned_arena_bytes, planned_largest_tensor_bytes};
pub use device::{half_storage_supported, shader_f16_supported, wgpu_device};
