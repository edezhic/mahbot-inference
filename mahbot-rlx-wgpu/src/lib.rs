// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! RLX wgpu backend — cross-platform GPU execution via the `wgpu`
//! Rust crate (Metal on macOS, Vulkan on Linux and on Windows, where DX12 is
//! enabled too and wgpu's own adapter ordering picks between them).
//!
//! The shape is the usual one: device singleton, buffer arena, per-op compute
//! pipelines, command-buffer-per-forward-pass, with WGSL kernels and the wgpu
//! Rust API. Pure Rust deps — no FFI / submodules to manage.
//!
//! Layout:
//! - `device`   — wgpu instance/adapter/device singleton (sync wrapper)
//! - `buffer`   — typed GPU buffer + arena
//! - `kernels`  — WGSL source strings + per-kernel pipeline cache
//! - `backend`  — Backend trait impl + per-op dispatch

pub mod backend;

pub use backend::bf16_packed_dispatch_count;
pub use backend::coop_f16_f32acc_admits;
pub use backend::coop_f16_f32acc_dispatch_count;
pub use backend::coop_f32_direct_dispatch_count;
pub use backend::coop_f32_dispatch_count;
pub use backend::f32_matmul_pinned;
/// Host-step planning: what a compiled schedule asks the CPU to do, and which
/// of those asks are independent enough to share a sync point.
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

/// True if a wgpu adapter is reachable on this system. Always
/// available at the crate level; the runtime registry only registers
/// the backend when this returns `true` so tests on weird CI machines
/// without a GPU don't trip up.
pub fn is_available() -> bool {
    device::wgpu_device().is_some()
}

pub use buffer::{arena_binding_limit, planned_arena_bytes, planned_largest_tensor_bytes};
pub use device::{shader_f16_supported, wgpu_device};
