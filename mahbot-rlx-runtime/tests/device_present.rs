// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **Every backend this build contains must be instantiable, or say why not.**
//!
//! This is the suite-level floor: a backend compiled into the build that cannot
//! be instantiated fails here, whatever the individual tests do. The per-file
//! routing is enforced by `require_device_coverage.rs` — every device-gated file
//! takes its skip through `common::skip_unless_available` (or
//! `mahbot_rlx_ir::env::skip_unless_device`), so a missing device under
//! `RLX_REQUIRE_DEVICE` is a failure rather than a printed `ok`, and that file's
//! un-migrated count is pinned at 0.
//!
//! The two are complementary, not redundant: the floor catches a dead card, the
//! coverage gate catches the skip that would have hidden it.
//!
//! A missing device fails here — a laptop or CI without hardware included;
//! `RLX_REQUIRE_DEVICE=0` is the opt-out. A backend the build does not contain
//! is absent, not broken, and is not asserted on.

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
        // Fails when the compiled-in device is missing, unless
        // `RLX_REQUIRE_DEVICE=0` opts out.
        if common::skip_unless_available(*dev, name) {
            continue;
        }
        present.push(name);
    }

    eprintln!(
        "compiled in and usable: {}\nnot built into this binary: {}",
        if present.is_empty() {
            "(none)".to_string()
        } else {
            present.join(", ")
        },
        if absent.is_empty() {
            "(none)".to_string()
        } else {
            absent.join(", ")
        }
    );

    // CPU is unconditional — if even that is missing, the build is broken in a
    // way no parity test would explain clearly.
    assert!(
        present.contains(&"cpu") || !mahbot_rlx_runtime::feature_compiled(Device::Cpu),
        "the cpu backend is compiled in but could not be instantiated"
    );
}
