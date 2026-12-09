// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **A run of this suite that never touched the GPU must not report `ok`.**
//!
//! Every other test in this crate skips when the device is missing, which is
//! correct — a parity test has nothing to say without hardware. But a skipped
//! test prints `ok`, so the summary line for a suite that executed nothing on
//! the device is indistinguishable from one that passed on it. This repo has
//! watched a card fall off the PCIe bus and take a whole green suite with it.
//!
//! The per-file routing is enforced by `require_device_coverage.rs` in
//! `mahbot-rlx-runtime`'s tests: every device-gated file in this crate takes its
//! skip through `mahbot_rlx_ir::env::skip_unless_device`, so a missing device
//! under `RLX_REQUIRE_DEVICE` is a failure rather than a printed `ok`, and that
//! file's un-migrated count is pinned at 0.
//!
//! That gate is per file; this test is the floor at suite granularity — the
//! **binary** fails if the device this crate exists to drive is not there, a
//! developer laptop or CI without hardware included, and `RLX_REQUIRE_DEVICE=0`
//! is the opt-out.
//!
//! The two are complementary, not redundant: the floor catches a dead card, the
//! coverage gate catches the skip that would have hidden it.

#[test]
fn the_device_this_crate_targets_is_actually_present() {
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
        return;
    }
    eprintln!("wgpu: device present — the suite's skips are genuine skips");
}
