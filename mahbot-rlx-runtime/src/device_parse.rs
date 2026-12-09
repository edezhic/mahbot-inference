// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! String identifiers for [`mahbot_rlx_driver::Device`] — config files, CLI, env vars.

use mahbot_rlx_driver::Device;

/// Failed to parse a device name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseDeviceError {
    pub input: String,
    pub message: String,
}

impl std::fmt::Display for ParseDeviceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for ParseDeviceError {}

/// Lower-case Cargo feature names and common aliases → [`Device`].
pub fn parse_device(s: &str) -> Result<Device, ParseDeviceError> {
    let key = s.trim().to_ascii_lowercase();
    match key.as_str() {
        "cpu" => Ok(Device::Cpu),
        "gpu" | "wgpu" => Ok(Device::Gpu),
        "" => Err(ParseDeviceError {
            input: s.to_string(),
            message: "empty device name".into(),
        }),
        other => Err(ParseDeviceError {
            input: s.to_string(),
            message: format!("unknown device '{other}' (try: cpu, gpu)"),
        }),
    }
}

/// Stable lower-case label for `device` (matches Cargo feature names).
pub fn device_label(device: Device) -> &'static str {
    match device {
        Device::Cpu => "cpu",
        Device::Gpu => "gpu",
    }
}

/// Parse comma/semicolon/whitespace-separated device lists (`RLX_DEVICES=cpu,gpu`).
pub fn parse_device_list(s: &str) -> Result<Vec<Device>, ParseDeviceError> {
    let mut out = Vec::new();
    for part in s.split([',', ';', ' ']) {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let dev = parse_device(part)?;
        if !out.contains(&dev) {
            out.push(dev);
        }
    }
    if out.is_empty() {
        return Err(ParseDeviceError {
            input: s.to_string(),
            message: "device list is empty".into(),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_aliases() {
        assert_eq!(parse_device("GPU").unwrap(), Device::Gpu);
        assert_eq!(parse_device("wgpu").unwrap(), Device::Gpu);
        assert_eq!(
            parse_device_list("cpu, gpu;cpu").unwrap(),
            vec![Device::Cpu, Device::Gpu]
        );
    }
}
