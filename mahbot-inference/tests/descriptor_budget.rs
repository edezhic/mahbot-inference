// RLX — versatile ML compiler and runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The processor's shared-weight pool costs one descriptor per file it pools from, not one per weight
//! it holds from that file. The child takes the platform's default soft limit (256), loads the tagger,
//! recognition and synthesis and answers on both: measured 544 descriptors and "Too many open files"
//! before, 65 with 4 of them the pool's after.
//!
//! `cargo test --release -p mahbot-inference --features hand-run --test descriptor_budget -- --ignored
//! --nocapture` runs it.

#![cfg(any(target_os = "macos", target_os = "linux"))]

use std::sync::Arc;

use mahbot_inference::loader::{self, Pair, Role};
use mahbot_inference::synth::Synthesis;
use mahbot_inference::transcribe::Transcriber;
use mahbot_inference::{host, stand};

mod support;

/// Set in the child process.
const CHILD: &str = "MAHBOT_DESCRIPTOR_BUDGET_CHILD";
/// The soft limit a service manager starts a daemon with on this platform.
const DEFAULT_LIMIT: u64 = 256;
/// How long the child may run: two families' graphs, a three-second read and a synthesis.
const CHILD_BUDGET: std::time::Duration = std::time::Duration::from_secs(600);
/// The pinned recording's first seconds, enough for the plan to produce an answer.
const SECONDS: usize = 3;

#[test]
#[ignore = "needs the installed model tree and the pinned corpus; run by hand"]
fn a_daemon_at_the_default_limit_loads_both_families() {
    if std::env::var_os(CHILD).is_some() {
        return daemon();
    }
    let mut child =
        std::process::Command::new(std::env::current_exe().expect("this test's own binary"))
            .args([
                "--exact",
                "a_daemon_at_the_default_limit_loads_both_families",
                "--ignored",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("MAHBOT_DEVICE", "cpu")
            .spawn()
            .expect("re-run this test in a child process");
    let deadline = std::time::Instant::now() + CHILD_BUDGET;
    let status = loop {
        if let Some(status) = child.try_wait().expect("wait on the child") {
            break status;
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("the descriptor-budget child did not finish in time");
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    assert!(
        status.success(),
        "a daemon at {DEFAULT_LIMIT} descriptors failed"
    );
}

fn daemon() {
    let Some(audio) = recording() else {
        return;
    };
    let ceiling = support::ceiling_mib();
    let limit = lower_limit();
    let at_start = open_descriptors();
    let mut transcriber = Transcriber::open_product(ceiling)
        .expect("the recognition family at the platform's default limit");
    let mut engine = Synthesis::new(Arc::new(
        Pair::of_role(Role::Synthesis).expect("the synthesis pair"),
    ))
    .expect("the synthesis family at the platform's default limit");
    // Both families answer, not merely load.
    let heard = transcriber
        .transcribe(&audio, 16_000)
        .expect("the recognition request at the platform's default limit");
    heard.check().expect("the answer tiles the input");
    let recognition = mahbot_rlx_cpu::shared_params::descriptors();
    let wave = engine
        .synthesize(stand::SHORT_TEXT, stand::SYNTH_SEED)
        .expect("the synthesis request at the platform's default limit");
    assert!(!wave.is_empty(), "the synthesis answered with no samples");
    assert_eq!(
        wave.len() % 1920,
        0,
        "{} samples is not a whole number of frames",
        wave.len()
    );
    let held = mahbot_rlx_cpu::shared_params::descriptors();
    let open = open_descriptors();
    println!(
        "descriptors: {at_start} at start, {open} with both families pooled over {held} files, \
         limit {limit}; answered {} regions and {} samples",
        heard.regions.len(),
        wave.len()
    );
    // The pool needs one thing from the host, a writable directory for its files: a host that cannot
    // give it one gets the unpooled degradation, which is correct behaviour and not a failure.
    if !pool_file_writable() {
        println!(
            "skip: {} is not writable, so the product runs unpooled",
            std::env::temp_dir().display()
        );
        return;
    }
    assert!(
        recognition > 0,
        "no weight is pooled although {} is writable",
        std::env::temp_dir().display()
    );
    assert!(
        held > recognition,
        "the pool holds {recognition} files after recognition and {held} after synthesis: \
         synthesis's weights were not pooled"
    );
    assert!(
        open < limit as usize,
        "the process holds {open} of {limit} descriptors: a descriptor per weight is what the limit \
         cannot carry"
    );
}

/// The pinned recording's first seconds, or `None` with the reason on the machine that lacks it.
fn recording() -> Option<Vec<f32>> {
    if let Err(error) = loader::models_dir() {
        println!("skip: {error:#}");
        return None;
    }
    let recording = support::recording(stand::RECOGNITION_RECORDING)?;
    match host::wav_mono_16k(&recording.display().to_string(), 0, SECONDS * 16_000) {
        Ok(audio) => Some(audio),
        Err(error) => {
            println!("skip: {}: {error:#}", recording.display());
            None
        }
    }
}

/// Whether the pool can create its backing file where it would.
fn pool_file_writable() -> bool {
    let probe =
        std::env::temp_dir().join(format!("mahbot-descriptor-probe-{}", std::process::id()));
    let written = std::fs::write(&probe, b"").is_ok();
    let _ = std::fs::remove_file(&probe);
    written
}

/// The number of descriptors this process holds, the one reading its own directory takes excluded.
fn open_descriptors() -> usize {
    std::fs::read_dir("/dev/fd")
        .expect("this platform's open descriptors")
        .count()
        - 1
}

/// Take the soft limit down to the platform's default, never up, and answer with what it is now.
fn lower_limit() -> u64 {
    let mut current = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `getrlimit`/`setrlimit` only read and write the value passed in.
    unsafe {
        assert_eq!(libc::getrlimit(libc::RLIMIT_NOFILE, &mut current), 0);
        let lowered = libc::rlimit {
            rlim_cur: current.rlim_cur.min(DEFAULT_LIMIT),
            rlim_max: current.rlim_max,
        };
        assert_eq!(libc::setrlimit(libc::RLIMIT_NOFILE, &lowered), 0);
        lowered.rlim_cur
    }
}
