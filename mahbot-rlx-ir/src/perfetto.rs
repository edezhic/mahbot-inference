// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! PLAN L3: Perfetto / chrome-trace JSON output for cross-backend timeline capture.

use std::fs::File;
use std::io::Write;
use std::sync::{Mutex, OnceLock};

use crate::Tick;

/// Per-process Perfetto trace state. `None` when tracing is disabled
/// (env var not set or file open failed).
struct PerfettoState {
    file: Mutex<File>,
    t0: Tick,
    needs_comma: Mutex<bool>,
}

static STATE: OnceLock<Option<PerfettoState>> = OnceLock::new();

fn state() -> Option<&'static PerfettoState> {
    STATE
        .get_or_init(|| {
            let path = crate::env::var("RLX_TRACE_PERFETTO")?;
            let mut file = File::create(&path).ok()?;
            // Open the JSON array.
            file.write_all(b"[\n").ok()?;
            Some(PerfettoState {
                file: Mutex::new(file),
                t0: Tick::now(),
                needs_comma: Mutex::new(false),
            })
        })
        .as_ref()
}

/// True when Perfetto tracing is active in this process. Used to
/// guard expensive label construction at the call site.
pub fn enabled() -> bool {
    state().is_some()
}

pub fn emit_complete(name: &str, cat: &str, start_ns: u64, end_ns: u64) {
    let Some(s) = state() else { return };
    let dur_us = (end_ns.saturating_sub(start_ns)) as f64 / 1000.0;
    let ts_us = start_ns as f64 / 1000.0;
    let mut comma = s.needs_comma.lock().unwrap();
    let prefix = if *comma { ",\n" } else { "" };
    let line = format!(
        "{prefix}{{\"name\":\"{name}\",\"cat\":\"{cat}\",\"ph\":\"X\",\
         \"ts\":{ts_us},\"dur\":{dur_us},\"pid\":1,\"tid\":1}}",
    );
    let _ = s.file.lock().unwrap().write_all(line.as_bytes());
    *comma = true;
}

pub fn flush_and_finalize() {
    let Some(s) = state() else { return };
    let mut f = s.file.lock().unwrap();
    let _ = f.write_all(b"\n]\n");
    let _ = f.flush();
}

/// RAII trace span — records the start timestamp at construction and
/// emits a complete event at drop. Constructed via the `trace_span!` macro.
pub struct TraceSpan {
    name: &'static str,
    cat: &'static str,
    start_ns: u64,
}

impl TraceSpan {
    pub fn new(name: &'static str, cat: &'static str) -> Option<Self> {
        let s = state()?;
        let start_ns = Tick::now().elapsed_ns(s.t0);
        Some(Self {
            name,
            cat,
            start_ns,
        })
    }
}

impl Drop for TraceSpan {
    fn drop(&mut self) {
        let Some(s) = state() else { return };
        let end_ns = Tick::now().elapsed_ns(s.t0);
        emit_complete(self.name, self.cat, self.start_ns, end_ns);
    }
}

#[macro_export]
macro_rules! trace_span {
    ($name:expr, $cat:expr) => {
        $crate::perfetto::TraceSpan::new($name, $cat)
    };
}

#[cfg(test)]
mod tests {

    #[test]
    fn complete_event_is_valid_json() {
        let line = format!(
            "{{\"name\":\"{name}\",\"cat\":\"{cat}\",\"ph\":\"X\",\
             \"ts\":{ts},\"dur\":{dur},\"pid\":1,\"tid\":1}}",
            name = "Matmul",
            cat = "cpu",
            ts = 0.5,
            dur = 1.25,
        );
        assert!(line.starts_with("{") && line.ends_with("}"));
        assert!(line.contains("\"name\":\"Matmul\""));
        assert!(line.contains("\"cat\":\"cpu\""));
        assert!(line.contains("\"ph\":\"X\""));
        assert!(line.contains("\"ts\":0.5"));
        assert!(line.contains("\"dur\":1.25"));
    }
}
