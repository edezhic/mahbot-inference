// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use mahbot_rlx_runtime::Device;

mod common;

const BACKENDS: &[(&str, Device)] = &[("cpu", Device::Cpu), ("wgpu", Device::Gpu)];

#[test]
fn every_compiled_in_backend_can_be_instantiated() {
    let mut present: Vec<&str> = Vec::new();
    let mut absent: Vec<&str> = Vec::new();

    for (name, dev) in BACKENDS {
        if !mahbot_rlx_runtime::feature_compiled(*dev) {
            absent.push(name);
            continue;
        }
        if common::skip_unless_available(*dev, name) {
            continue;
        }
        present.push(name);
    }

    assert!(
        present.contains(&"cpu") || !mahbot_rlx_runtime::feature_compiled(Device::Cpu),
        "the cpu backend is compiled in but could not be instantiated"
    );
}
