// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::{Path, PathBuf};

const PINNED_UNMIGRATED: usize = 0;

fn test_dirs(root: &Path) -> Vec<PathBuf> {
    let own = root.join("tests");
    let mut dirs = vec![own.clone()];
    let Some(workspace) = root.parent() else {
        return dirs;
    };
    if let Ok(entries) = std::fs::read_dir(workspace) {
        let mut found: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path().join("tests"))
            .filter(|p| p.is_dir() && *p != own)
            .collect();
        found.sort();
        dirs.extend(found);
    }
    dirs
}

fn availability_skips(src: &str) -> Vec<usize> {
    src.lines()
        .enumerate()
        .filter(|(_, line)| is_availability_skip(line))
        .map(|(i, _)| i + 1)
        .collect()
}

fn is_availability_skip(line: &str) -> bool {
    let t = line.trim_start();
    if !(t.starts_with("if ") || t.starts_with("} else if ") || t.starts_with("&& ")) {
        return false;
    }
    ["is_available(", "is_supported("].iter().any(|probe| {
        let mut from = 0usize;
        while let Some(hit) = line[from..].find(probe) {
            let at = from + hit;
            let head =
                line[..at].trim_end_matches(|c: char| c.is_alphanumeric() || c == '_' || c == ':');
            if head.trim_end().ends_with('!') {
                return true;
            }
            from = at + probe.len();
        }
        false
    })
}

fn shadows_the_helper(src: &str) -> bool {
    src.contains("fn skip_unless_available") || src.contains("fn skip_unless_device")
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            rust_files(&p, out);
        } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(p);
        }
    }
}

fn scan(dir: &Path) -> Vec<String> {
    let mut files = Vec::new();
    rust_files(dir, &mut files);
    files.sort();
    let mut out = Vec::new();
    for p in files {
        if matches!(
            p.file_name().and_then(|s| s.to_str()),
            Some("require_device_coverage.rs") | Some("mod.rs")
        ) {
            continue;
        }
        let Ok(src) = std::fs::read_to_string(&p) else {
            continue;
        };
        let name = p
            .strip_prefix(dir)
            .unwrap_or(&p)
            .to_string_lossy()
            .into_owned();
        let crate_dir = dir
            .parent()
            .and_then(|d| d.file_name())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        for line in availability_skips(&src) {
            out.push(format!("{crate_dir}/tests/{name}:{line}"));
        }
        if shadows_the_helper(&src) {
            out.push(format!("{crate_dir}/tests/{name} (local skip helper)"));
        }
    }
    out
}

#[test]
fn every_device_gated_test_routes_through_the_helper() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dirs = test_dirs(&root);
    let mut unmigrated: Vec<String> = dirs.iter().flat_map(|d| scan(d)).collect();
    unmigrated.sort();
    eprintln!(
        "scanned {} test directory/ies; {} raw device-availability skip(s)",
        dirs.len(),
        unmigrated.len()
    );

    assert_eq!(
        unmigrated.len(),
        PINNED_UNMIGRATED,
        "these skip(s) gate on device availability with a raw \
         `if !is_available(..) {{ return }}`, which reports `ok` on a rig with no \
         device:\n  {}\n\nRoute the skip through `common::skip_unless(dev)` (label \
         derived), `common::skip_unless_available(dev, label)`, or — in a backend \
         crate, which cannot depend on mahbot-rlx-runtime — \
         `mahbot_rlx_ir::env::skip_unless_device(label, compiled, available)`.\n\nIf the \
         call is NOT a skip (a negative assertion that a device is absent, or a \
         search FOR an unavailable device), it should not be in an `if` condition \
         reachable by `availability_skips` — check that function before \
         changing this number.",
        unmigrated.join("\n  ")
    );
}

#[test]
fn gpu_tests_serialize_device_access() {
    const PINNED_UNGUARDED: usize = 0;

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut unguarded: Vec<String> = Vec::new();

    let Ok(entries) = std::fs::read_dir(root.join("tests")) else {
        panic!("tests/ unreadable");
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.extension().and_then(|s| s.to_str()) != Some("rs") {
            continue;
        }
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name == "require_device_coverage.rs" {
            continue;
        }
        let Ok(src) = std::fs::read_to_string(&p) else {
            continue;
        };
        if !src.contains("Session::new") {
            continue;
        }
        let gpu = src.contains("Device::Gpu");
        if !gpu {
            continue;
        }
        if src.contains("GpuTestGuard") || src.contains("serialize_gpu") {
            continue;
        }
        unguarded.push(name.to_string());
    }
    unguarded.sort();

    assert_eq!(
        unguarded.len(),
        PINNED_UNGUARDED,
        "these test file(s) build a `Session` on a GPU device without taking \
         `common::GpuTestGuard`, so they race every other GPU test in their \
         binary:\n  {}\n\nAdd `let _gpu = common::serialize_gpu();` as the first \
         statement of each `#[test]`. The guard is re-entrant, so a helper that \
         also acquires costs nothing.",
        unguarded.join("\n  ")
    );
}
