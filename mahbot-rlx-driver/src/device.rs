// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Device selection — which backend to use.

/// Target device for graph execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Device {
    Cpu,
    Gpu,
}

impl Device {
    /// Human-readable name (no engine-layer info).
    pub fn name(self) -> &'static str {
        match self {
            Device::Cpu => "CPU",
            Device::Gpu => "GPU (wgpu)",
        }
    }

    /// Canonical lowercase token that round-trips through `FromStr`; unlike
    /// [`name`](Self::name), safe to forward across a CLI boundary.
    pub fn as_arg(self) -> &'static str {
        match self {
            Device::Cpu => "cpu",
            Device::Gpu => "gpu",
        }
    }

    /// All variants; pair with `mahbot_rlx_runtime::available_devices()` to filter.
    pub fn all() -> &'static [Device] {
        &[Device::Cpu, Device::Gpu]
    }
}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name())
    }
}

/// Error returned by `Device::from_str` for an unknown device alias.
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

#[cfg(test)]
mod tests {
    use super::Device;

    #[test]
    fn from_str_aliases() {
        assert_eq!("GPU".parse::<Device>().unwrap(), Device::Gpu);
        assert_eq!("wgpu".parse::<Device>().unwrap(), Device::Gpu);
        assert_eq!(" cpu ".parse::<Device>().unwrap(), Device::Cpu);
    }
}
