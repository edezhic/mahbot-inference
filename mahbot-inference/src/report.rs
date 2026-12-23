// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Timing, memory and the `[compile …]` line.

use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

pub struct Stopwatch(Instant);

impl Stopwatch {
    pub fn start() -> Self {
        Self(Instant::now())
    }
    pub fn ms(&self) -> f64 {
        self.0.elapsed().as_secs_f64() * 1e3
    }
}

pub(crate) fn compiled(
    kind: &str,
    build: impl FnOnce() -> anyhow::Result<mahbot_rlx_flow::BuiltModel>,
) -> anyhow::Result<crate::graphs::Compiled> {
    compiled_with(kind, build, crate::graphs::Compiled::new)
}

pub(crate) fn compiled_with_options(
    kind: &str,
    options: &mahbot_rlx_runtime::CompileOptions,
    build: impl FnOnce() -> anyhow::Result<mahbot_rlx_flow::BuiltModel>,
) -> anyhow::Result<crate::graphs::Compiled> {
    compiled_with(kind, build, |built| {
        crate::graphs::Compiled::new_with_options(built, options)
    })
}

fn compiled_with(
    kind: &str,
    build: impl FnOnce() -> anyhow::Result<mahbot_rlx_flow::BuiltModel>,
    compile: impl FnOnce(mahbot_rlx_flow::BuiltModel) -> anyhow::Result<crate::graphs::Compiled>,
) -> anyhow::Result<crate::graphs::Compiled> {
    let t = Stopwatch::start();
    let built = build()?;
    let build_ms = t.ms();
    let t = Stopwatch::start();
    let compiled = compile(built)?;
    if mahbot_rlx_wgpu::compile_report::enabled() {
        let compile_ms = t.ms();
        let upload = compiled.upload();
        eprintln!(
            "[compile {kind}] build={build_ms:.2}ms compile={compile_ms:.2}ms \
             upload={:.2}ms {:.1}MiB {:.2}GB/s skipped={:.1}MiB",
            upload.ms,
            upload.bytes as f64 / (1 << 20) as f64,
            upload.gb_per_s(),
            upload.skipped as f64 / (1 << 20) as f64,
        );
    }
    Ok(compiled)
}

pub fn peak_rss() -> Option<u64> {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc_rusage>::zeroed();
        let rc = unsafe { getrusage(0, usage.as_mut_ptr()) };
        if rc == 0 {
            let usage = unsafe { usage.assume_init() };
            let raw = usage.ru_maxrss as u64;
            return Some(if cfg!(target_os = "macos") {
                raw
            } else {
                raw * 1024
            });
        }
    }
    None
}

#[cfg(unix)]
#[repr(C)]
struct libc_rusage {
    ru_utime: [i64; 2],
    ru_stime: [i64; 2],
    ru_maxrss: i64,
    ru_ixrss: i64,
    ru_idrss: i64,
    ru_isrss: i64,
    ru_minflt: i64,
    ru_majflt: i64,
    ru_nswap: i64,
    ru_inblock: i64,
    ru_oublock: i64,
    ru_msgsnd: i64,
    ru_msgrcv: i64,
    ru_nsignals: i64,
    ru_nvcsw: i64,
    ru_nivcsw: i64,
}

#[cfg(unix)]
unsafe extern "C" {
    fn getrusage(who: i32, usage: *mut libc_rusage) -> i32;
}

pub(crate) fn stdout_of(program: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(program)
        .args(args)
        .output()
        .ok()?;
    String::from_utf8(out.stdout).ok()
}

pub fn resident_rss() -> Option<u64> {
    let pid = std::process::id().to_string();
    stdout_of("ps", &["-o", "rss=", "-p", &pid])?
        .trim()
        .parse::<u64>()
        .ok()
        .map(|kb| kb * 1024)
}

#[derive(Clone, Copy)]
struct Vm {
    footprint: u64,
    peak: Option<u64>,
    gpu: Option<u64>,
    swapins: Option<u64>,
}

#[cfg(target_os = "macos")]
pub fn footprint() -> Option<(u64, u64)> {
    vm().and_then(|vm| vm.peak.map(|peak| (vm.footprint, peak)))
}

#[cfg(not(target_os = "macos"))]
pub fn footprint() -> Option<(u64, u64)> {
    None
}

#[cfg(target_os = "macos")]
#[must_use]
pub fn swap_in_bytes() -> Option<u64> {
    vm()?.swapins
}

#[cfg(not(target_os = "macos"))]
#[must_use]
pub fn swap_in_bytes() -> Option<u64> {
    None
}

#[cfg(target_os = "macos")]
fn vm() -> Option<Vm> {
    let mut info = TaskVmInfo::default();
    let mut count = (std::mem::size_of::<TaskVmInfo>() / std::mem::size_of::<i32>()) as u32;
    let rc = unsafe {
        task_info(
            mach_task_self_,
            TASK_VM_INFO,
            (&raw mut info).cast(),
            &mut count,
        )
    };
    if rc != 0 || count < VM_INFO_PHYS_FOOTPRINT_COUNT {
        return None;
    }
    let (peak, gpu) = if count >= VM_INFO_TAGS_COUNT {
        (
            u64::try_from(info.ledger_phys_footprint_peak).ok(),
            u64::try_from(
                info.ledger_tag_graphics_footprint + info.ledger_tag_graphics_footprint_compressed,
            )
            .ok(),
        )
    } else {
        (None, None)
    };
    Some(Vm {
        footprint: info.phys_footprint,
        peak,
        gpu,
        swapins: swap_in_ledger(&info, count),
    })
}

#[cfg(target_os = "macos")]
fn swap_in_ledger(info: &TaskVmInfo, count: u32) -> Option<u64> {
    (count >= VM_INFO_SWAPINS_COUNT).then(|| info.ledger_swapins.max(0) as u64)
}

#[cfg(not(target_os = "macos"))]
fn vm() -> Option<Vm> {
    None
}

#[cfg(target_os = "macos")]
#[repr(C, packed(4))]
#[derive(Clone, Copy, Default)]
struct TaskVmInfo {
    virtual_size: u64,
    region_count: i32,
    page_size: i32,
    resident_size: u64,
    resident_size_peak: u64,
    device: u64,
    device_peak: u64,
    internal: u64,
    internal_peak: u64,
    external: u64,
    external_peak: u64,
    reusable: u64,
    reusable_peak: u64,
    purgeable_volatile_pmap: u64,
    purgeable_volatile_resident: u64,
    purgeable_volatile_virtual: u64,
    compressed: u64,
    compressed_peak: u64,
    compressed_lifetime: u64,
    phys_footprint: u64,
    min_address: u64,
    max_address: u64,
    ledger_phys_footprint_peak: i64,
    ledger_purgeable_nonvolatile: i64,
    ledger_purgeable_novolatile_compressed: i64,
    ledger_purgeable_volatile: i64,
    ledger_purgeable_volatile_compressed: i64,
    ledger_tag_network_nonvolatile: i64,
    ledger_tag_network_nonvolatile_compressed: i64,
    ledger_tag_network_volatile: i64,
    ledger_tag_network_volatile_compressed: i64,
    ledger_tag_media_footprint: i64,
    ledger_tag_media_footprint_compressed: i64,
    ledger_tag_media_nofootprint: i64,
    ledger_tag_media_nofootprint_compressed: i64,
    ledger_tag_graphics_footprint: i64,
    ledger_tag_graphics_footprint_compressed: i64,
    ledger_tag_graphics_nofootprint: i64,
    ledger_tag_graphics_nofootprint_compressed: i64,
    ledger_tag_neural_footprint: i64,
    ledger_tag_neural_footprint_compressed: i64,
    ledger_tag_neural_nofootprint: i64,
    ledger_tag_neural_nofootprint_compressed: i64,
    limit_bytes_remaining: u64,
    decompressions: i32,
    ledger_swapins: i64,
    tail: [u8; 16],
}

#[cfg(target_os = "macos")]
const TASK_VM_INFO: u32 = 22;
#[cfg(target_os = "macos")]
const VM_INFO_PHYS_FOOTPRINT_COUNT: u32 = 38;
#[cfg(target_os = "macos")]
const VM_INFO_TAGS_COUNT: u32 = 84;
#[cfg(target_os = "macos")]
const VM_INFO_SWAPINS_COUNT: u32 = 89;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    static mach_task_self_: u32;
    fn task_info(target_task: u32, flavor: u32, info: *mut i32, count: *mut u32) -> i32;
}

const GPU_SAMPLE_PERIOD: Duration = Duration::from_millis(1);

static GPU_SAMPLER: OnceLock<Sampler> = OnceLock::new();

pub(crate) fn sample_gpu() {
    if cfg!(target_os = "macos") && crate::device::of() == mahbot_rlx_runtime::Device::Gpu {
        GPU_SAMPLER.get_or_init(Sampler::start);
    }
}

#[derive(Default)]
struct State {
    stop: bool,
    peak: Option<u64>,
}

struct Sampler {
    state: Arc<Mutex<State>>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Sampler {
    fn start() -> Self {
        let state = Arc::new(Mutex::new(State::default()));
        let thread = {
            let state = Arc::clone(&state);
            std::thread::Builder::new()
                .name("gpu-peak".into())
                .spawn(move || {
                    loop {
                        let mut state = lock(&state);
                        if state.stop {
                            break;
                        }
                        if let Some(gpu) = vm().and_then(|vm| vm.gpu) {
                            state.peak = Some(state.peak.map_or(gpu, |peak| peak.max(gpu)));
                        }
                        drop(state);
                        std::thread::sleep(GPU_SAMPLE_PERIOD);
                    }
                })
                .ok()
        };
        Self {
            state,
            thread: Mutex::new(thread),
        }
    }

    fn finish(&self) -> Option<u64> {
        lock(&self.state).stop = true;
        if let Some(thread) = lock(&self.thread).take() {
            let _ = thread.join();
        }
        lock(&self.state).peak
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn gpu_peak() -> Option<u64> {
    GPU_SAMPLER.get().and_then(Sampler::finish)
}

#[derive(Clone, Copy, Debug)]
pub struct Memory {
    pub now: Option<u64>,
    pub peak: Option<u64>,
    pub gpu_now: Option<u64>,
    pub gpu_peak: Option<u64>,
    pub(crate) basis: Basis,
}

impl Memory {
    #[must_use]
    pub fn take() -> Self {
        match vm() {
            Some(vm) => Self {
                now: Some(vm.footprint),
                peak: None,
                gpu_now: vm.gpu,
                gpu_peak: None,
                basis: Basis::Footprint,
            },
            None => Self {
                now: resident_rss(),
                peak: None,
                gpu_now: None,
                gpu_peak: None,
                basis: Basis::Resident,
            },
        }
    }

    /// What the process holds whatever backs it: the pages it is charged for, plus the pool's one
    /// copy of the pooled weights. A file-backed page is charged to nobody and a page mapped into two
    /// executables' arenas is counted twice by the kernel's resident figure, so neither the footprint
    /// nor the resident count can show that both graphs hold one copy of the same weights. The whole
    /// pool is added: the caller must be a process that serves the row's model alone, as a stand
    /// child is. Without a footprint to start from this is the resident count, which counts the
    /// shared mapping once per arena and so cannot show the saving either.
    #[must_use]
    pub(crate) fn take_held() -> Self {
        let Some(vm) = vm() else {
            return Self::take();
        };
        Self {
            now: Some(vm.footprint + mahbot_rlx_cpu::shared_params::pooled_bytes() as u64),
            peak: None,
            gpu_now: None,
            gpu_peak: None,
            basis: Basis::Held,
        }
    }

    #[must_use]
    pub fn finish(self) -> Self {
        if self.basis == Basis::Held {
            // The pool is read again here as the footprint is: the resting figure is taken at
            // `take_held` and the peak at `finish`, and a row's warm arm compiles nothing.
            let peak = vm()
                .and_then(|vm| vm.peak)
                .map(|peak| peak + mahbot_rlx_cpu::shared_params::pooled_bytes() as u64);
            return Self {
                peak,
                gpu_peak: None,
                ..self
            };
        }
        if self.basis != Basis::Footprint {
            return Self {
                peak: peak_rss(),
                gpu_peak: None,
                ..self
            };
        }
        let on_cpu = crate::device::of() == mahbot_rlx_runtime::Device::Cpu;
        let sampled = gpu_peak();
        let vm = vm();
        let peak = vm.and_then(|vm| vm.peak);
        if on_cpu {
            return Self {
                peak,
                gpu_now: None,
                gpu_peak: None,
                ..self
            };
        }
        Self {
            peak,
            gpu_peak: sampled.max(vm.and_then(|vm| vm.gpu)),
            ..self
        }
    }

    #[must_use]
    pub fn system_now_text(&self) -> String {
        shown(
            self.now
                .map(|total| total - pair_gpu(self.gpu_now, self.now).unwrap_or(0)),
        )
    }

    #[must_use]
    pub fn system_peak_text(&self) -> String {
        shown(
            self.peak
                .map(|total| total - pair_gpu(self.gpu_peak, self.peak).unwrap_or(0)),
        )
    }

    #[must_use]
    pub fn gpu_now_text(&self) -> String {
        measured(pair_gpu(self.gpu_now, self.now))
    }

    #[must_use]
    pub fn gpu_peak_text(&self) -> String {
        measured(pair_gpu(self.gpu_peak, self.peak))
    }
}

fn pair_gpu(gpu: Option<u64>, total: Option<u64>) -> Option<u64> {
    gpu.map(|gpu| total.map_or(gpu, |total| gpu.min(total)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Basis {
    Footprint,
    Resident,
    /// The footprint plus the one shared copy of the pooled weights ([`Memory::take_held`]).
    Held,
    Mixed,
}

impl Basis {
    #[must_use]
    pub(crate) fn of(rows: impl IntoIterator<Item = Self>) -> Self {
        let mut rows = rows.into_iter();
        let Some(first) = rows.next() else {
            return Self::Footprint;
        };
        if rows.all(|row| row == first) {
            first
        } else {
            Self::Mixed
        }
    }

    #[must_use]
    pub(crate) fn field(self) -> &'static str {
        match self {
            Self::Footprint => "footprint",
            Self::Resident => "resident",
            Self::Held => "held",
            Self::Mixed => "mixed",
        }
    }

    /// A row is measured on one basis, so no row parses as `Mixed`: it only summarises a record's
    /// rows.
    #[must_use]
    pub(crate) fn from_field(field: &str) -> Option<Self> {
        [Self::Footprint, Self::Resident, Self::Held]
            .into_iter()
            .find(|basis| basis.field() == field)
    }
}

pub fn shown(bytes: Option<u64>) -> String {
    bytes.map_or_else(|| "-".to_string(), human)
}

pub fn human(bytes: u64) -> String {
    let mib = bytes as f64 / (1024.0 * 1024.0);
    if mib >= 1024.0 {
        format!("{:.2}GiB", bytes as f64 / (1u64 << 30) as f64)
    } else if mib >= 1.0 {
        format!("{mib:.1}MiB")
    } else if bytes >= 1024 {
        format!("{:.0}KiB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes}B")
    }
}

pub const NOT_MEASURED: &str = "not measured";

fn measured(bytes: Option<u64>) -> String {
    bytes.map_or_else(|| NOT_MEASURED.to_string(), human)
}

pub fn fmt_ms(ms: f64) -> String {
    if ms >= 1000.0 {
        format!("{:.2}s", ms / 1000.0)
    } else if ms >= 1.0 {
        format!("{ms:.1}ms")
    } else {
        format!("{:.0}µs", ms * 1000.0)
    }
}

pub fn sci(v: f32) -> String {
    format!("{v:.3e}")
}

pub fn pseudo_rand(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
        })
        .collect()
}

pub fn max_abs(values: &[f32]) -> f32 {
    values
        .iter()
        .filter(|v| v.is_finite())
        .fold(0f32, |m, v| m.max(v.abs()))
}

pub fn non_finite(values: &[f32]) -> usize {
    values.iter().filter(|v| !v.is_finite()).count()
}

pub fn digest(values: &[f32]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for v in values {
        for b in v.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_memory_reading_comes_from_the_platform() {
        match vm() {
            Some(vm) => {
                assert!(
                    vm.footprint > 1024 * 1024,
                    "a live process holds bytes: {}",
                    vm.footprint
                );
                if let Some(peak) = vm.peak {
                    assert!(
                        peak >= vm.footprint,
                        "the maximum cannot trail the current reading"
                    );
                }
            }
            None => {
                assert!(footprint().is_none());
            }
        }
    }

    #[test]
    fn the_pair_sums_and_a_zero_is_a_reading() {
        let measured = Memory {
            now: Some(2 << 30),
            peak: Some(3 << 30),
            gpu_now: Some(512 << 20),
            gpu_peak: Some(1 << 30),
            basis: Basis::Footprint,
        };
        assert_eq!(measured.system_now_text(), "1.50GiB");
        assert_eq!(measured.gpu_now_text(), "512.0MiB");
        assert_eq!(measured.system_peak_text(), "2.00GiB");
        assert_eq!(measured.gpu_peak_text(), "1.00GiB");

        let zero = Memory {
            gpu_now: Some(0),
            gpu_peak: Some(0),
            ..measured
        };
        assert_eq!(zero.gpu_now_text(), "0B");
        assert_eq!(zero.system_now_text(), "2.00GiB");

        let absent = Memory {
            gpu_now: None,
            gpu_peak: None,
            ..measured
        };
        assert_eq!(absent.gpu_now_text(), NOT_MEASURED);
        assert_ne!(zero.gpu_now_text(), absent.gpu_now_text());
        assert_eq!(absent.system_now_text(), "2.00GiB");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_swap_in_figure_is_the_bytes_the_ledger_counts() {
        let carried = |bytes: i64| TaskVmInfo {
            ledger_swapins: bytes,
            ..TaskVmInfo::default()
        };
        assert_eq!(
            swap_in_ledger(&carried(3 * 16_384), VM_INFO_SWAPINS_COUNT),
            Some(49_152)
        );
        let past_four_gib = (4 << 30) + 4096;
        assert_eq!(
            swap_in_ledger(&carried(past_four_gib), VM_INFO_SWAPINS_COUNT),
            Some(past_four_gib as u64)
        );
        assert_eq!(
            swap_in_ledger(&carried(0), VM_INFO_SWAPINS_COUNT),
            Some(0),
            "a process that has not swapped reads zero, which is a reading"
        );
        assert_eq!(
            swap_in_ledger(&carried(4096), VM_INFO_SWAPINS_COUNT - 1),
            None
        );
    }
}
