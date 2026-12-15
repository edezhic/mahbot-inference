// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! One stand row: measure cold and warm under the guards and print the `key=value` line.

use std::io::Read;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use anyhow::{Context as _, Result, bail};
use serde_json::{Map, Value};

use crate::guard::{Bounds, Deadline, EXIT_STOPPED, MemoryCeiling, RunLock, Watch, lock_path};
use crate::report::{Basis, Memory};

static ROW: Mutex<Option<std::process::Child>> = Mutex::new(None);

fn row_slot() -> MutexGuard<'static, Option<std::process::Child>> {
    ROW.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn stop_row() {
    if let Some(row) = row_slot().as_mut() {
        let _ = row.kill();
    }
}

pub(crate) struct Heavy {
    deadline: Deadline,
    bounds: Bounds,
    ceiling: MemoryCeiling,
    _watch: Watch,
    _lock: Option<RunLock>,
}

impl Heavy {
    pub(crate) fn parent(label: &'static str, bounds: Bounds) -> Self {
        let lock = match lock_path(&|name: &str| std::env::var_os(name))
            .and_then(|path| RunLock::acquire(&path))
        {
            Ok(lock) => lock,
            Err(error) => {
                eprintln!("{label}: {error:#}");
                std::process::exit(1);
            }
        };
        Self::bounded(label, bounds, Some(lock))
    }

    pub(crate) fn child(label: &'static str) -> Self {
        Self::bounded(label, bounds(label), None)
    }

    pub(crate) fn bounds(&self) -> Bounds {
        self.bounds
    }

    fn bounded(label: &'static str, bounds: Bounds, lock: Option<RunLock>) -> Self {
        let deadline = Deadline::new(bounds.timeout_secs);
        let ceiling = MemoryCeiling::with_swap_growth(bounds.max_rss_mib, bounds.swap_growth_mib);
        if let Some(note) = ceiling.unarmed() {
            eprintln!("{label}: {note}");
        }
        let watch = match Watch::install(
            label,
            deadline.clone(),
            ceiling,
            lock.is_some(),
            move || label,
            move |abort| {
                stop_row();
                eprintln!("{label}: {abort} — stopping");
                std::process::exit(EXIT_STOPPED);
            },
        ) {
            Ok(watch) => watch,
            Err(error) => {
                eprintln!("{label}: cannot start the guard thread: {error:#}");
                std::process::exit(1);
            }
        };
        Self {
            deadline,
            bounds,
            ceiling,
            _watch: watch,
            _lock: lock,
        }
    }

    pub(crate) fn deadline(&self) -> Deadline {
        self.deadline.clone()
    }
}

pub(crate) fn child(
    label: &'static str,
    named: &[(usize, &'static str)],
    marker: &'static str,
    measure: impl Fn(usize, Bounds, &Deadline) -> Result<Reading>,
) {
    let [(index, name)] = named else {
        eprintln!(
            "{label}: {marker} takes one row index and {} are named — run the rows one at a \
             time, or name them without the marker",
            named.len()
        );
        std::process::exit(2);
    };
    let heavy = Heavy::child(label);
    let deadline = heavy.deadline();
    settle_device(label);
    crate::report::sample_gpu();
    let measured = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        measure(*index, heavy.bounds(), &deadline)
    }))
    .unwrap_or_else(|payload| Err(crate::device::stopped(payload.as_ref())));
    match measured {
        Ok(mut reading) => {
            reading.note_swap(heavy.ceiling.spent());
            println!("{}", reading.line())
        }
        Err(error) => {
            println!("row {name} failed={error:#}");
            eprintln!("{label}: {error:#}");
            std::process::exit(1);
        }
    }
}

pub(crate) fn row_process(
    exe: &Path,
    index: usize,
    marker: &'static str,
    deadline: &Deadline,
    label: &'static str,
) -> String {
    use std::process::{Command, Stdio};

    let (stdout, stderr) = {
        let mut slot = row_slot();
        let mut child = match Command::new(exe)
            .arg(index.to_string())
            .env(marker, "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(child) => child,
            Err(error) => {
                eprintln!("{label}: cannot start the row's process: {error}");
                std::process::exit(1);
            }
        };
        let stdout = drain(child.stdout.take().expect("piped stdout"));
        let stderr = drain(child.stderr.take().expect("piped stderr"));
        *slot = Some(child);
        (stdout, stderr)
    };
    let status = loop {
        let mut slot = row_slot();
        match slot.as_mut().expect("the published row").try_wait() {
            Ok(Some(status)) => {
                *slot = None;
                break status;
            }
            Ok(None) => {}
            Err(error) => {
                drop(slot);
                end_row();
                eprintln!("{label}: cannot wait for a row: {error}");
                std::process::exit(1);
            }
        }
        drop(slot);
        deadline.beat();
        std::thread::sleep(std::time::Duration::from_millis(200));
    };
    let out = stdout.join().unwrap_or_default();
    let err = stderr.join().unwrap_or_default();
    print!("{out}");
    eprint!("{err}");
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1).max(1));
    }
    out
}

fn end_row() {
    let mut slot = row_slot();
    if let Some(mut row) = slot.take() {
        let _ = row.kill();
        let _ = row.wait();
    }
}

fn drain(mut pipe: impl Read + Send + 'static) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let mut text = String::new();
        let _ = pipe.read_to_string(&mut text);
        text
    })
}

pub(crate) struct Reading {
    pub(crate) row: String,
    pub(crate) cold_ms: f64,
    pub(crate) warm_ms: f64,
    pub(crate) memory: Memory,
    pub(crate) device: String,
    pub(crate) arrival: String,
    pub(crate) detail: Map<String, Value>,
    pub(crate) pool: Option<usize>,
}

impl Reading {
    pub(crate) fn new(
        row: &'static str,
        cold_ms: f64,
        warm_ms: f64,
        memory: Memory,
        detail: Map<String, Value>,
    ) -> Self {
        let device = crate::device::of();
        Self {
            row: row.to_string(),
            cold_ms,
            warm_ms,
            memory,
            device: crate::device::name(device).to_string(),
            arrival: crate::device::arrival()
                .map_or("", crate::device::Arrival::token)
                .to_string(),
            detail,
            pool: (device == mahbot_rlx_runtime::Device::Cpu)
                .then(mahbot_rlx_runtime::cpu_pool_width),
        }
    }

    pub(crate) fn note_swap(&mut self, spent: Option<(u64, crate::guard::SwapFigure)>) {
        let Some((bytes, figure)) = spent else {
            return;
        };
        self.detail.insert(
            "swap_growth_mib".to_string(),
            Value::from(bytes.div_ceil(1024 * 1024)),
        );
        self.detail
            .insert("swap_figure".to_string(), Value::from(figure.token()));
    }

    pub(crate) fn line(&self) -> String {
        serde_json::json!({
            "row": self.row,
            "cold_ms": self.cold_ms,
            "warm_ms": self.warm_ms,
            "resting_bytes": self.memory.now,
            "peak_bytes": self.memory.peak,
            "resting_gpu_bytes": self.memory.gpu_now,
            "peak_gpu_bytes": self.memory.gpu_peak,
            "memory": self.memory.basis.field(),
            "device": self.device,
            "arrival": self.arrival,
            "pool": self.pool,
            "detail": self.detail,
        })
        .to_string()
    }

    pub(crate) fn parse(stdout: &str) -> Result<Self> {
        let line = stdout
            .lines()
            .find(|line| line.trim_start().starts_with('{'))
            .with_context(|| "the row's process printed no reading")?;
        let value: Value = serde_json::from_str(line.trim())
            .with_context(|| format!("`{line}` is not a reading"))?;
        let object = value
            .as_object()
            .with_context(|| "a reading is a JSON object")?;
        let string = |key: &str| -> Result<&str> {
            object
                .get(key)
                .and_then(Value::as_str)
                .with_context(|| format!("the reading has no `{key}`"))
        };
        let number = |key: &str| -> Result<f64> {
            object
                .get(key)
                .and_then(Value::as_f64)
                .with_context(|| format!("the reading has no `{key}`"))
        };
        let bytes = |key: &str| -> Result<Option<u64>> {
            match object.get(key) {
                Some(Value::Null) => Ok(None),
                Some(value) => value
                    .as_u64()
                    .map(Some)
                    .with_context(|| format!("the reading's `{key}` is not a byte count")),
                None => bail!("the reading has no `{key}`"),
            }
        };
        let detail = object
            .get("detail")
            .and_then(Value::as_object)
            .with_context(|| "the reading has no `detail`")?
            .clone();
        let token = string("memory")?;
        let Some(basis) = Basis::from_field(token) else {
            bail!("the reading's `memory` is `{token}`, not a basis this build knows");
        };
        Ok(Self {
            row: string("row")?.to_string(),
            cold_ms: number("cold_ms")?,
            warm_ms: number("warm_ms")?,
            arrival: string("arrival")?.to_string(),
            memory: Memory {
                now: bytes("resting_bytes")?,
                peak: bytes("peak_bytes")?,
                gpu_now: bytes("resting_gpu_bytes")?,
                gpu_peak: bytes("peak_gpu_bytes")?,
                basis,
            },
            device: string("device")?.to_string(),
            detail,
            pool: object
                .get("pool")
                .and_then(Value::as_u64)
                .map(|n| n as usize),
        })
    }

    pub(crate) fn diagnostics(&self) -> String {
        self.detail
            .iter()
            .map(|(key, value)| match value {
                Value::String(text) => format!("{key}={text}"),
                _ => format!("{key}={value}"),
            })
            .collect::<Vec<_>>()
            .join(",")
    }
}

pub(crate) fn walk(
    label: &'static str,
    rows: &[usize],
    marker: &'static str,
    deadline: Deadline,
    bounds: Bounds,
    name: impl Fn(usize) -> &'static str,
) -> Vec<Reading> {
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(error) => {
            eprintln!("{label}: cannot find this binary: {error}");
            std::process::exit(1);
        }
    };
    let count = rows.len();
    eprintln!(
        "{label}: {count} {} · stall {}s · ceiling {} MiB",
        if count == 1 { "row" } else { "rows" },
        deadline.secs(),
        bounds.max_rss_mib,
    );
    let mut readings = Vec::with_capacity(rows.len());
    for &index in rows {
        let stdout = row_process(&exe, index, marker, &deadline, label);
        let reading = match Reading::parse(&stdout) {
            Ok(reading) => reading,
            Err(error) => {
                eprintln!("{label}: {error:#}");
                std::process::exit(1);
            }
        };
        if reading.row != name(index) {
            eprintln!(
                "{label}: row {index} answered as `{}`, not `{}`",
                reading.row,
                name(index)
            );
            std::process::exit(1);
        }
        readings.push(reading);
    }
    readings
}

pub(crate) struct Mode {
    pub(crate) label: &'static str,
    pub(crate) record: crate::measurements::Record,
    pub(crate) processor_record: Option<crate::measurements::Record>,
    pub(crate) marker: &'static str,
    pub(crate) total: usize,
    pub(crate) name: fn(usize) -> &'static str,
    pub(crate) measure: fn(usize, Bounds, &Deadline) -> Result<Reading>,
    pub(crate) print: fn(&[Reading]),
    pub(crate) compose: fn(&[Reading]) -> Result<(String, String)>,
}

pub(crate) fn record_run(mode: Mode) {
    let Mode {
        label,
        record,
        processor_record,
        marker,
        total,
        name,
        measure,
        print,
        compose,
    } = mode;
    let row_child = std::env::var_os(marker).is_some();
    if !row_child {
        let named = match asked_or_exit(label) {
            crate::device::Asked::Cpu => processor_record,
            crate::device::Asked::Gpu | crate::device::Asked::Auto => Some(record),
        };
        for target in [Some(record), processor_record].into_iter().flatten() {
            let Err(error) = target.prepare() else {
                continue;
            };
            if Some(target) == named {
                eprintln!("{label}: {error:#}");
                std::process::exit(1);
            }
            eprintln!(
                "{label}: `{}` cannot be prepared ({error:#}) — a take that falls back to it \
                 writes nothing",
                target.file()
            );
        }
    }
    let named = match indices(total, label) {
        Ok(named) => named,
        Err(error) => {
            eprintln!("{label}: {error:#}");
            std::process::exit(2);
        }
    };
    let rows = ordered(named, total);

    if row_child {
        let named: Vec<(usize, &'static str)> =
            rows.iter().map(|&index| (index, name(index))).collect();
        child(label, &named, marker, measure);
        return;
    }

    let bounds = bounds(label);
    let screened = screening(label, bounds);
    eprintln!(
        "{label}: models {} · corpus {} · music {} · wake-corpus {}",
        crate::paths::root().display(),
        crate::paths::corpus().display(),
        crate::paths::music().display(),
        crate::paths::wake_corpus().display(),
    );
    let heavy = Heavy::parent(label, bounds);
    settle_device(label);
    let forced_unrecorded =
        crate::device::asked() == Ok(crate::device::Asked::Cpu) && processor_record.is_none();
    if forced_unrecorded {
        refuse_record(label, &[NO_PROCESSOR_RECORD]);
    }
    if !screened.is_empty() {
        refuse_record(label, &screened);
    }
    let readings = walk(label, &rows, marker, heavy.deadline(), bounds, name);
    print(&readings);
    // A record must mean the half-width cache: a row that fell back to the 32-bit one (the device
    // cannot hold a half plane) says so in its own reading, and the take is not a record.
    let fell_back = readings
        .iter()
        .any(|reading| reading.detail.get(CACHE).and_then(Value::as_str) == Some(WIDE));
    if fell_back {
        // A take already refused for another reason needs the fact, not a second header.
        if screened.is_empty() && !forced_unrecorded {
            refuse_record(label, &[WIDE_CACHE]);
        } else {
            refuse_reason(label, WIDE_CACHE);
        }
    }
    let complete = readings.len() == total;
    if !complete {
        subset_note(label, readings.len(), total);
    }
    let unscreened = screened.is_empty() && !forced_unrecorded && !fell_back;
    let target = if complete && unscreened {
        record_for(label, &readings, record, processor_record)
    } else {
        None
    };
    if let Some((target, on, arrival)) = target {
        let written = compose(&readings).and_then(|(body, inputs)| {
            crate::measurements::write(target, on, arrival, &body, &inputs)
        });
        if let Err(error) = written {
            eprintln!("{label}: cannot write the record: {error:#}");
            std::process::exit(1);
        }
    }
}

pub(crate) const NO_PROCESSOR_RECORD: &str =
    "this mode has no record for the cpu device — a processor take writes nothing";

/// The reading's field naming the generation cache a take used, and the two values it can hold: the
/// shipped half-width cache and the 32-bit fallback.
pub(crate) const CACHE: &str = "cache";
pub(crate) const HALF: &str = "half";
pub(crate) const WIDE: &str = "wide";
pub(crate) const WIDE_CACHE: &str =
    "the generation cache fell back to 32 bits — a record means the half-width path";

fn record_for(
    label: &'static str,
    readings: &[Reading],
    record: crate::measurements::Record,
    processor_record: Option<crate::measurements::Record>,
) -> Option<(
    crate::measurements::Record,
    mahbot_rlx_runtime::Device,
    Option<crate::device::Arrival>,
)> {
    let Taken {
        device: token,
        arrival,
    } = taken(label, readings)?;
    let Some(on) = crate::device::from_label(token) else {
        refuse_record(
            label,
            &[&format!(
                "the readings name a device this mode has no record for: `{token}`"
            )],
        );
        return None;
    };
    let record = match on {
        mahbot_rlx_runtime::Device::Cpu => processor_record,
        _ => Some(record),
    };
    if record.is_none() {
        refuse_record(label, &[NO_PROCESSOR_RECORD]);
    }
    record.map(|record| (record, on, arrival))
}

struct Taken<'a> {
    device: &'a str,
    arrival: Option<crate::device::Arrival>,
}

fn taken<'a>(label: &str, readings: &'a [Reading]) -> Option<Taken<'a>> {
    let first = readings.first()?;
    let device = first.device.as_str();
    if !readings.iter().all(|reading| reading.device == device) {
        let mut devices: Vec<&str> = readings
            .iter()
            .map(|reading| reading.device.as_str())
            .collect();
        devices.sort_unstable();
        devices.dedup();
        refuse_record(
            label,
            &[&format!(
                "the readings ran on {} devices ({}) — a mixed take writes no record",
                devices.len(),
                devices.join(", ")
            )],
        );
        return None;
    }
    let token = first.arrival.as_str();
    if !readings.iter().all(|reading| reading.arrival == token) {
        refuse_record(
            label,
            &[
                "the readings disagree about how the run reached its device — a mixed take writes \
              no record",
            ],
        );
        return None;
    }
    let arrival = if token.is_empty() {
        None
    } else {
        let Some(arrival) = crate::device::Arrival::from_token(token) else {
            refuse_record(
                label,
                &[&format!(
                    "the readings name an arrival this build does not know: `{token}`"
                )],
            );
            return None;
        };
        Some(arrival)
    };
    Some(Taken { device, arrival })
}

pub(crate) fn settle_device(label: &'static str) {
    if let Err(message) = crate::device::resolve(&format!("{label}: ")) {
        eprintln!("{label}: {message}");
        std::process::exit(1);
    }
}

pub(crate) fn subset_note(label: &str, named: usize, total: usize) {
    eprintln!("{label}: {named} of {total} rows named — a subset run writes no record");
}

pub(crate) fn detail(pairs: impl IntoIterator<Item = (&'static str, Value)>) -> Map<String, Value> {
    pairs
        .into_iter()
        .map(|(key, value)| (key.to_string(), value))
        .collect()
}

fn ordered(named: Vec<usize>, total: usize) -> Vec<usize> {
    if named.is_empty() {
        return (0..total).collect();
    }
    let mut named = named;
    named.sort_unstable();
    named
}

pub(crate) fn indices(rows: usize, what: &str) -> Result<Vec<usize>> {
    let mut named: Vec<usize> = Vec::new();
    for arg in std::env::args_os().skip(1) {
        let arg = arg.to_string_lossy();
        let Ok(index) = arg.parse::<usize>() else {
            bail!("`{arg}` is not a row index — the {what} takes row indices and no flags");
        };
        if index >= rows {
            bail!("row {index} — there are {rows} rows");
        }
        if named.contains(&index) {
            bail!("row {index} is named twice");
        }
        named.push(index);
    }
    Ok(named)
}

pub(crate) fn bound_reasons(timeout: u64, max_rss: u64, swap_growth: u64) -> Vec<&'static str> {
    use crate::guard::{DEFAULT_MAX_RSS_MIB, DEFAULT_TIMEOUT_SECS, MAX_SWAP_GROWTH_MIB};

    let mut reasons = Vec::new();
    if timeout > DEFAULT_TIMEOUT_SECS {
        reasons.push("the stall bound is larger than the default");
    }
    if max_rss > DEFAULT_MAX_RSS_MIB {
        reasons.push("the resident bound is larger than the default");
    }
    if swap_growth > MAX_SWAP_GROWTH_MIB {
        reasons.push("the swap-growth bound is larger than the default");
    }
    reasons
}

fn screening_reasons(
    bounds: Bounds,
    tail_arm: bool,
    host_arm: bool,
    lanes_arm: bool,
    language_arm: bool,
    width_arm: bool,
) -> Vec<&'static str> {
    let mut reasons = bound_reasons(
        bounds.timeout_secs,
        bounds.max_rss_mib,
        bounds.swap_growth_mib,
    );
    if tail_arm {
        reasons.push("MAHBOT_TAIL_GROUP selects the encoder-tail A/B arm");
    }
    if host_arm {
        reasons.push("MAHBOT_HOST_F16 selects the host-width A/B arm");
    }
    if lanes_arm {
        reasons.push("MAHBOT_LANES selects the decode-lane A/B arm");
    }
    if language_arm {
        reasons.push("MAHBOT_LANGUAGE selects the recording-language A/B arm");
    }
    if width_arm {
        reasons.push("MAHBOT_KV_WIDTH selects the generation-cache width arm");
    }
    reasons
}

pub(crate) fn screening(label: &str, bounds: Bounds) -> Vec<&'static str> {
    let mut reasons = screening_reasons(
        bounds,
        tail_arm(label),
        host_arm(label),
        lanes_arm(label),
        language_arm(label),
        width_arm(label),
    );
    // The engines' own switches are A/B arms too: a take under one is no more a record witness than
    // one under a `MAHBOT_*` arm.
    for (name, reason) in [
        (
            "RLX_GGUF_MR",
            "RLX_GGUF_MR selects the processor multi-row A/B arm",
        ),
        (
            "RLX_WGPU_SHARE_WEIGHTS",
            "RLX_WGPU_SHARE_WEIGHTS selects the graphics weight-sharing A/B arm",
        ),
        (
            "RLX_CPU_SHARED_WEIGHTS",
            "RLX_CPU_SHARED_WEIGHTS selects the processor weight-sharing A/B arm",
        ),
        (
            "RLX_WGPU_NO_F16_STORAGE",
            "RLX_WGPU_NO_F16_STORAGE forces the generation cache's wide fallback",
        ),
    ] {
        if mahbot_rlx_ir::env::var(name).is_some() {
            reasons.push(reason);
        }
    }
    reasons
}

pub(crate) fn resolved_or_exit<T>(label: &str, resolved: Result<T>) -> T {
    match resolved {
        Ok(value) => value,
        Err(error) => {
            eprintln!("{label}: {error:#}");
            std::process::exit(1);
        }
    }
}

pub(crate) fn bounds(label: &str) -> Bounds {
    resolved_or_exit(label, Bounds::from_env())
}

pub(crate) fn asked_or_exit(label: &str) -> crate::device::Asked {
    match crate::device::asked() {
        Ok(asked) => asked,
        Err(message) => {
            eprintln!("{label}: {message}");
            std::process::exit(1);
        }
    }
}

fn tail_arm(label: &str) -> bool {
    resolved_or_exit(label, crate::listen::tail_group()).1
}

fn host_arm(label: &str) -> bool {
    resolved_or_exit(label, crate::host_width::resolved()).1
}

fn lanes_arm(label: &str) -> bool {
    resolved_or_exit(label, crate::lanes::resolved()).1
}

fn language_arm(label: &str) -> bool {
    resolved_or_exit(label, crate::transcribe::resolved()).1
}

fn width_arm(label: &str) -> bool {
    resolved_or_exit(label, crate::device::kv_width_resolved()).1
}

pub(crate) fn refuse_record(label: &str, reasons: &[&str]) {
    for reason in reasons {
        refuse_reason(label, reason);
    }
    eprintln!("{label}: a screened run writes no record");
}

/// One refusal reason, for a take that has already said it writes no record.
fn refuse_reason(label: &str, reason: &str) {
    eprintln!("{label}: screened: {reason}");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reading(device: &str, arrival: &str) -> Reading {
        Reading {
            row: "recognition.short".to_string(),
            cold_ms: 1.0,
            warm_ms: 1.0,
            arrival: arrival.to_string(),
            memory: crate::report::Memory::take(),
            device: device.to_string(),
            detail: detail([("regions", Value::from(1))]),
            pool: (device == "cpu").then_some(5),
        }
    }

    #[test]
    fn a_non_zero_swap_growth_never_prints_zero() {
        let mut held = reading("gpu", "");
        for (bytes, mib) in [
            (1u64, 1u64),
            (1 << 20, 1),
            ((1 << 20) + 1, 2),
            (3 << 30, 3 * 1024),
        ] {
            held.note_swap(Some((bytes, crate::guard::SwapFigure::Process)));
            assert_eq!(
                held.detail.get("swap_growth_mib"),
                Some(&Value::from(mib)),
                "{bytes} bytes of growth"
            );
        }
        assert_eq!(
            held.detail.get("swap_figure"),
            Some(&Value::from("process"))
        );
        let mut unread = reading("cpu", "absent");
        unread.note_swap(None);
        assert!(unread.detail.get("swap_growth_mib").is_none());
        assert!(unread.detail.get("swap_figure").is_none());
    }

    #[test]
    fn a_route_switch_screens_the_run() {
        let shipped = crate::guard::Bounds {
            timeout_secs: crate::guard::DEFAULT_TIMEOUT_SECS,
            max_rss_mib: crate::guard::DEFAULT_MAX_RSS_MIB,
            swap_growth_mib: crate::guard::MAX_SWAP_GROWTH_MIB,
        };
        assert!(screening_reasons(shipped, false, false, false, false, false).is_empty());
        assert_eq!(
            screening_reasons(shipped, true, false, false, false, false),
            vec!["MAHBOT_TAIL_GROUP selects the encoder-tail A/B arm"]
        );
        assert_eq!(
            screening_reasons(shipped, false, true, false, false, false),
            vec!["MAHBOT_HOST_F16 selects the host-width A/B arm"]
        );
        assert_eq!(
            screening_reasons(shipped, false, false, true, false, false),
            vec!["MAHBOT_LANES selects the decode-lane A/B arm"]
        );
        assert_eq!(
            screening_reasons(shipped, false, false, false, true, false),
            vec!["MAHBOT_LANGUAGE selects the recording-language A/B arm"]
        );
        assert_eq!(
            screening_reasons(shipped, false, false, false, false, true),
            vec!["MAHBOT_KV_WIDTH selects the generation-cache width arm"]
        );
    }

    #[test]
    fn readings_that_disagree_are_not_one_take() {
        assert_eq!(
            taken("stand", &[reading("gpu", ""), reading("gpu", "")]).map(|taken| taken.device),
            Some("gpu")
        );
        assert_eq!(
            taken(
                "stand",
                &[reading("cpu", "absent"), reading("cpu", "absent")]
            )
            .map(|taken| taken.device),
            Some("cpu")
        );
        assert!(
            taken("stand", &[reading("gpu", ""), reading("cpu", "absent")]).is_none(),
            "readings that ran on two devices are not one take"
        );
        assert!(
            taken("stand", &[reading("gpu", "forced-gpu"), reading("gpu", "")]).is_none(),
            "readings that state two arrivals are not one take"
        );
    }
}
