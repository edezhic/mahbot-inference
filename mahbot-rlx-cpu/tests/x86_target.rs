// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The x86-64 attention routes (`#[cfg(rlx_cpu_x86)]` in `thunk/exec_dispatch.rs`) are not compiled
//! on an arm64 host, so nothing in the host's gate would notice a change that breaks them. This
//! type-checks the crate for the x86-64 target of this OS instead, and steps aside when that target
//! cannot be built here, so a toolchain or registry problem is not a gate failure.

use std::path::Path;
use std::process::Command;

/// The x86-64 target this host can check for: the same OS, the other architecture.
fn x86_target() -> &'static str {
    if cfg!(target_os = "macos") {
        "x86_64-apple-darwin"
    } else if cfg!(target_os = "windows") {
        "x86_64-pc-windows-msvc"
    } else {
        "x86_64-unknown-linux-gnu"
    }
}

/// Whether this toolchain carries the target's standard library, asked of rustc itself so the answer
/// does not depend on which crate cargo happens to report first.
fn target_std_installed(target: &str) -> bool {
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let Ok(out) = Command::new(rustc)
        .args(["--print", "target-libdir", "--target", target])
        .output()
    else {
        return false;
    };
    out.status.success() && Path::new(String::from_utf8_lossy(&out.stdout).trim()).is_dir()
}

#[test]
fn the_x86_64_target_still_compiles() {
    // An x86-64 host compiles these routes in the routine build already.
    if cfg!(target_arch = "x86_64") {
        return;
    }
    let target = x86_target();
    if !target_std_installed(target) {
        eprintln!("skipping: {target}'s standard library is not installed");
        return;
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the workspace root");
    let out = Command::new(env!("CARGO"))
        .current_dir(root)
        .args(["check", "--quiet", "--lib", "-p", "mahbot-rlx-cpu"])
        .args(["--target", target])
        // The host's `target/` is held by the test run that started this one, and a directory of its
        // own keeps this check warm between runs.
        .env("CARGO_TARGET_DIR", root.join("target/x86-check"))
        .output()
        .expect("cargo answers");
    if out.status.success() {
        return;
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    // A dependency that will not build for this target is not what the check is for: only a compile
    // error in this workspace fails it. (A missing standard library was ruled out above.)
    if !stderr.contains("could not compile `mahbot-rlx-") {
        eprintln!("skipping: mahbot-rlx-cpu cannot be built for {target} here:\n{stderr}");
        return;
    }
    panic!("mahbot-rlx-cpu does not compile for {target}:\n{stderr}");
}
