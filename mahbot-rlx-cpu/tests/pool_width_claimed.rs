// RLX — versatile ML compiler and runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A width requested after the pool exists cannot be applied — and `mahbot-rlx-cpu` reports it instead
//! of pretending it did; a width installed while the pool is still unclaimed takes effect.

#[test]
fn a_later_width_request_cannot_be_applied() {
    let pre_existing = rayon::current_num_threads();
    mahbot_rlx_ir::env::set("RLX_WORKERS", (pre_existing + 1).to_string());
    assert_eq!(mahbot_rlx_cpu::pool::num_threads(), pre_existing);

    mahbot_rlx_ir::env::set("RLX_WORKERS", (pre_existing + 2).to_string());
    mahbot_rlx_cpu::pool::ensure_pool();
    assert_eq!(mahbot_rlx_cpu::pool::num_threads(), pre_existing);

    let mut cfg = mahbot_rlx_cpu::config::RuntimeConfig::auto_detect();
    cfg.pool_workers = pre_existing + 3;
    cfg.install();
    assert_eq!(mahbot_rlx_cpu::pool::num_threads(), pre_existing);

    mahbot_rlx_ir::env::set("RLX_WORKERS", "-5");
    assert_eq!(mahbot_rlx_cpu::pool::num_threads(), pre_existing);
}

#[test]
fn install_takes_effect_before_the_pool_exists() {
    const MARKER: &str = "POOL_INSTALL_CHILD";
    if std::env::var(MARKER).is_ok() {
        let want = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(4);
        let request = want.saturating_sub(1).max(1);
        mahbot_rlx_ir::env::set("RLX_WORKERS", request.to_string());
        let mut cfg = mahbot_rlx_cpu::config::RuntimeConfig::auto_detect();
        cfg.pool_workers = want;
        cfg.install();
        assert_eq!(mahbot_rlx_cpu::pool::num_threads(), want);
        assert_eq!(rayon::current_num_threads(), want);
        return;
    }

    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "install_takes_effect_before_the_pool_exists",
            "--nocapture",
        ])
        .env(MARKER, "1")
        .output()
        .expect("re-run this test in a child process");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "child failed:\n{stderr}");
    assert!(
        !stderr.contains("[rlx] cpu pool:"),
        "an install that takes effect reported a refusal:\n{stderr}"
    );
}
