// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Under `mahbot_rlx_ir::reproducible` automatic device selection takes the CPU,
//! whatever GPUs the host has; off, it is the fastest available device.
//! (Own test binary: the switch is process-wide.)

use mahbot_rlx_runtime::Device;

#[test]
fn reproducible_runs_pick_the_cpu() {
    mahbot_rlx_ir::reproducible::set_reproducible(true);
    assert_eq!(mahbot_rlx_runtime::fastest_device(), Device::Cpu);
    mahbot_rlx_ir::reproducible::set_reproducible(false);
    let free = mahbot_rlx_runtime::fastest_device();
    assert_eq!(
        free,
        mahbot_rlx_runtime::device_ext::fastest_among(&mahbot_rlx_runtime::available_devices()),
        "{free:?}"
    );
    assert!(
        mahbot_rlx_runtime::available_devices().contains(&free),
        "{free:?}"
    );
}
