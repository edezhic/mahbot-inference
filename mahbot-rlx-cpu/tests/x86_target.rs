// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The x86-64 routes (`#[cfg(rlx_cpu_x86)]` in `thunk/exec_dispatch.rs`, and the `x86_64` arms of
//! `gguf_q8_0`'s single-row dot) are not compiled on an arm64 host, so nothing in the host's gate would
//! notice a change that breaks — or merely warns in — them. This lints and then runs the crate's own unit
//! tests for the x86-64 target of this OS.
//!
//! It steps aside only for the shapes that mean this host cannot build or execute the target at all — no
//! translation layer, no cross-linker, a dependency outside the workspace — and fails on everything else,
//! including a link that ran and failed. A silent pass would leave the x86-only code unverified while
//! claiming it was checked.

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

/// The workspace's own package names, asked of cargo: a member need not be named after its directory —
/// `libm-shim` is packaged as `libm` — so membership cannot be read off a name prefix.
fn workspace_members(root: &Path) -> Vec<String> {
    let out = Command::new(env!("CARGO"))
        .current_dir(root)
        .args(["tree", "--workspace", "--depth", "0", "--prefix", "none"])
        .output()
        .expect("cargo answers");
    assert!(
        out.status.success(),
        "cargo tree: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    // One line per member, `name vX.Y.Z (path)`, with `[kind-dependencies]` headings between them.
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('['))
        .filter_map(|line| line.split(' ').next().map(str::to_owned))
        .collect()
}

/// One cargo invocation for the other architecture. The arms this covers live behind `cfg(test)` as much
/// as behind the target, so they have to be run: a check alone never says an instruction the host lacks
/// still computes the right number.
fn for_target(root: &Path, target: &str, members: &[String], args: &[&str], trailing: &[&str]) {
    let out = Command::new(env!("CARGO"))
        .current_dir(root)
        .args(args)
        // Before the `--`, or cargo builds the dependencies for the host and only rustc sees the target.
        .args(["--target", target])
        .arg("--")
        .args(trailing)
        // The host's `target/` is held by the test run that started this one, and a directory of its
        // own keeps this check warm between runs.
        .env("CARGO_TARGET_DIR", root.join("target/x86-check"))
        .output()
        .expect("cargo answers");
    if out.status.success() {
        return;
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    match verdict(&stderr, members) {
        Verdict::Fail => panic!(
            "the workspace does not hold for {target}:\n{stderr}\n{}",
            String::from_utf8_lossy(&out.stdout)
        ),
        Verdict::Skip => {
            eprintln!("skipping: {target} cannot be built or run here:\n{stderr}");
        }
    }
}

/// What a failed cargo run means for this check.
#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    /// The target cannot be built or executed on this host, which is what this check steps aside for.
    Skip,
    /// Anything else — a compile error, a failing test, a gate that cannot spell its own command line, or
    /// a failure shape nobody has seen yet. The default is to fail: a silent pass is the one outcome that
    /// would leave x86-only code unverified while claiming it was checked.
    Fail,
}

fn verdict(stderr: &str, members: &[String]) -> Verdict {
    // A binary this host cannot execute — no translation layer, no binfmt — is reported as a failed run,
    // so it is recognised before anything else.
    if stderr.contains("could not execute process") {
        return Verdict::Skip;
    }
    // The linker program itself is not installed. A link that *runs* and fails is not this: it is
    // reported, because nothing else on this host links the x86 code and a silent pass is the hole this
    // check was opened to close.
    if stderr.contains("linker `") && stderr.contains("not found") {
        return Verdict::Skip;
    }
    // A dependency outside this workspace failing to build for the target is the host's toolchain, not
    // this workspace's code — the one compile failure that is not this check's to report. A member is
    // this check's to report whatever it is called, which is why membership is asked rather than guessed.
    let failed: Vec<&str> = stderr
        .match_indices("could not compile `")
        .filter_map(|(at, tag)| stderr[at + tag.len()..].split('`').next())
        .collect();
    if !failed.is_empty() && !failed.iter().any(|name| members.iter().any(|m| m == name)) {
        return Verdict::Skip;
    }
    Verdict::Fail
}

#[test]
fn the_x86_64_routes_compile_and_answer() {
    // An x86-64 host compiles and runs these in the routine build already.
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
    let members = workspace_members(root);
    // Lint first, and the tests with it: the host's gate lints only its own architecture, so an
    // x86-only warning — in the lib or in the `cfg(test)` arms — is otherwise never seen.
    for_target(
        root,
        target,
        &members,
        &[
            "clippy",
            "--quiet",
            "--lib",
            "--tests",
            "-p",
            "mahbot-rlx-cpu",
        ],
        &["-D", "warnings"],
    );
    for_target(
        root,
        target,
        &members,
        &["test", "--quiet", "--lib", "-p", "mahbot-rlx-cpu"],
        &[],
    );
}

/// The shapes cargo reports, so the step-aside rule is not re-derived by hand — in particular a target
/// that builds but cannot be executed, which must not fail the gate.
#[test]
fn a_failed_cross_target_run_is_told_apart_from_a_broken_one() {
    let members = vec!["mahbot-rlx-cpu".to_owned(), "libm".to_owned()];
    let verdict = |stderr: &str| verdict(stderr, &members);
    assert_eq!(
        verdict(
            "error: could not execute process `/x/test` (never executed)\nerror: test failed, to rerun pass `--lib`"
        ),
        Verdict::Skip
    );
    assert_eq!(
        verdict("error[E0308]: mismatched types\nerror: could not compile `mahbot-rlx-cpu` (lib)"),
        Verdict::Fail
    );
    assert_eq!(
        verdict("error: test failed, to rerun pass `--lib`"),
        Verdict::Fail
    );
    assert_eq!(
        verdict("error: could not compile `wgpu` (lib)"),
        Verdict::Skip
    );
    // A member whose package name does not carry the workspace's prefix is still this workspace's code.
    assert_eq!(
        verdict("error[E0308]: mismatched types\nerror: could not compile `libm` (lib)"),
        Verdict::Fail
    );
    assert_eq!(verdict("error: linker `cc` not found"), Verdict::Skip);
    // A link that ran and failed is a defect, not a host limitation.
    assert_eq!(
        verdict(
            "error: linking with `cc` failed: exit status: 1\nerror: could not compile `mahbot-rlx-cpu` (lib)"
        ),
        Verdict::Fail
    );
    assert_eq!(
        verdict("error: unexpected argument '-D' found"),
        Verdict::Fail
    );
    // A shape nobody has seen before must not pass: the default is to report it.
    assert_eq!(
        verdict("error: internal compiler error: unexpected panic"),
        Verdict::Fail
    );
    assert_eq!(verdict("error: some future cargo failure"), Verdict::Fail);
}

/// The membership the rule above is keyed on comes from cargo, and the case it exists for is a member
/// whose directory name is not its package name.
#[test]
fn the_member_list_is_the_workspace_cargo_reports() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the workspace root");
    let members = workspace_members(root);
    assert!(members.iter().any(|m| m == "mahbot-rlx-cpu"));
    assert!(members.iter().any(|m| m == "libm"), "{members:?}");
}
