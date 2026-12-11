// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Where one wgpu compile's own wall clock went — `RLX_WGPU_COMPILE_REPORT`.

use std::cell::RefCell;
use std::time::Instant;

pub fn enabled() -> bool {
    mahbot_rlx_ir::env::flag("RLX_WGPU_COMPILE_REPORT")
}

#[derive(Default)]
struct Report {
    total_ms: f64,
    phases: Vec<(&'static str, f64)>,
    restarts: usize,
}

impl Report {
    fn print(&self) {
        let mut line = format!("[wgpu-compile] total={:.2}ms", self.total_ms);
        if self.restarts > 0 {
            line.push_str(&format!(" restarts={}", self.restarts));
        }
        for (name, ms) in &self.phases {
            line.push_str(&format!(" {name}={ms:.2}"));
        }
        let covered: f64 = self.phases.iter().map(|(_, ms)| ms).sum();
        line.push_str(&format!(" other={:.2}", (self.total_ms - covered).max(0.0)));
        eprintln!("{line}");
    }
}

thread_local! {
    static LEDGER: RefCell<Report> = RefCell::new(Report::default());
}

pub(crate) struct Phase {
    name: &'static str,
    start: Option<Instant>,
}

impl Phase {
    pub(crate) fn start(name: &'static str) -> Self {
        Self {
            name,
            start: enabled().then(Instant::now),
        }
    }
}

impl Drop for Phase {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            let ms = start.elapsed().as_secs_f64() * 1e3;
            LEDGER.with(|l| l.borrow_mut().phases.push((self.name, ms)));
        }
    }
}

/// One compile's bracket: opens the ledger and closes it on drop, printing however the compile ends
/// — including the `panic` path, which is the point of a guard here.
pub(crate) struct Bracket(Option<Instant>);

impl Bracket {
    pub(crate) fn open() -> Self {
        if enabled() {
            LEDGER.with(|l| *l.borrow_mut() = Report::default());
            Self(Some(Instant::now()))
        } else {
            Self(None)
        }
    }
}

impl Drop for Bracket {
    fn drop(&mut self) {
        if let Some(start) = self.0 {
            let total_ms = start.elapsed().as_secs_f64() * 1e3;
            LEDGER.with(|l| {
                let mut report = std::mem::take(&mut *l.borrow_mut());
                report.total_ms = total_ms;
                report.print();
            });
        }
    }
}

pub(crate) fn restart() {
    if enabled() {
        LEDGER.with(|l| {
            let mut ledger = l.borrow_mut();
            ledger.restarts += 1;
            ledger.phases.clear();
        });
    }
}
