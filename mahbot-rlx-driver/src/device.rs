// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Device selection — which backend to use.

/// Target device for graph execution.
///
/// Each variant maps to a backend crate gated by a Cargo feature.
/// Use `Device::is_available()` to check if the feature is enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Device {
    /// CPU with SIMD (NEON/AVX) + optional BLAS.
    Cpu,
    /// Portable GPU via wgpu (Metal/Vulkan/DX12).
    Gpu,
}

impl Device {
    /// Human-readable name (no engine-layer info).
    /// `is_available` / `available` live in mahbot-rlx-runtime since they
    /// consult the engine's backend registry — keeping them out of
    /// the driver layer preserves the one-way dep direction.
    pub fn name(self) -> &'static str {
        match self {
            Device::Cpu => "CPU",
            Device::Gpu => "GPU (wgpu)",
        }
    }

    /// Canonical lowercase token that round-trips through `FromStr`.
    /// Use this when forwarding a device across a CLI / `--device`
    /// boundary; [`name`](Self::name) is human-facing and does not always
    /// round-trip (e.g. `"GPU (wgpu)"`).
    pub fn as_arg(self) -> &'static str {
        match self {
            Device::Cpu => "cpu",
            Device::Gpu => "gpu",
        }
    }

    /// All variant labels — convenience for callers that want to
    /// enumerate without listing every variant manually. Pair
    /// with `mahbot_rlx_runtime::available_devices()` to filter.
    pub fn all() -> &'static [Device] {
        &[Device::Cpu, Device::Gpu]
    }
}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name())
    }
}

/// Error returned by `Device::from_str` when the input doesn't match
/// any known device alias.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceFromStrError(pub String);

impl std::fmt::Display for DeviceFromStrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "unknown device '{}' (try: cpu, gpu)", self.0)
    }
}

impl std::error::Error for DeviceFromStrError {}

impl std::str::FromStr for Device {
    type Err = DeviceFromStrError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let key = s.trim().to_ascii_lowercase();
        Ok(match key.as_str() {
            "cpu" => Device::Cpu,
            "gpu" | "wgpu" => Device::Gpu,
            _ => return Err(DeviceFromStrError(s.to_string())),
        })
    }
}
