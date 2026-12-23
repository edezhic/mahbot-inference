// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::any::Any;
use std::cell::Cell;
use std::ffi::OsString;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use anyhow::{Result, anyhow, bail};
use mahbot_rlx_ir::Graph;
use mahbot_rlx_ir::cpu_features::Level;
use mahbot_rlx_runtime::{CompileOptions, CompiledGraph, Device, Session};

const VAR: &str = "MAHBOT_DEVICE";

pub(crate) const FORCED_GPU: &str = "MAHBOT_DEVICE=gpu";
pub(crate) const FORCED_CPU: &str = "MAHBOT_DEVICE=cpu";
pub(crate) const ABSENT: &str = "no usable graphics device";
pub(crate) const REFUSED: &str = "the graphics layer refused a graph";
const WAY_OUT: &str = " — set MAHBOT_DEVICE=cpu to run this machine on the processor";
pub(crate) const DEQUANT_CACHE: &str = "RLX_DEQUANT_CACHE";

const LARGEST_BUFFER_BYTES: u64 = 1_100_961_792;

fn way_out(pinned: bool) -> &'static str {
    if pinned { "" } else { WAY_OUT }
}

// The device is settled before the generation path builds its graphs (by `resolve` or the call's
// admission) or at the first compile elsewhere. Under automatic choice a graphics compile failure
// that is not capacity-driven may switch to the processor once, announced, when the caller rebuilds
// as generation does; any other later failure is a product error naming `MAHBOT_DEVICE`, not a
// reason to switch devices mid-run.
static ASKED: OnceLock<Asked> = OnceLock::new();
static CHOSEN: OnceLock<Device> = OnceLock::new();
/// A switch to the processor made after the automatic choice settled, by a graphics graph refusal
/// or a call that only fits the processor; it wins over `CHOSEN` so the fallback is announced
/// rather than a silent error.
static SWITCHED: OnceLock<Device> = OnceLock::new();
static SWITCHING: Mutex<()> = Mutex::new(());
static CACHE: Mutex<Option<(Device, Cache)>> = Mutex::new(None);
static CACHE_ARM_ANNOUNCED: Mutex<Option<Cache>> = Mutex::new(None);
static PREFIX: OnceLock<String> = OnceLock::new();
static DECIDING: Mutex<()> = Mutex::new(());
static PINNED: AtomicBool = AtomicBool::new(false);
static ARRIVAL: OnceLock<Arrival> = OnceLock::new();
static CACHE_OFF: OnceLock<bool> = OnceLock::new();

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Asked {
    Auto,
    Gpu,
    Cpu,
}

impl Asked {
    fn parse(raw: &str) -> std::result::Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "gpu" => Ok(Self::Gpu),
            "cpu" => Ok(Self::Cpu),
            _ => Err(format!(
                "{VAR}={} is not understood: name `gpu`, `cpu` or `auto`",
                raw.trim()
            )),
        }
    }
}

pub(crate) fn asked() -> std::result::Result<Asked, String> {
    if let Some(asked) = ASKED.get() {
        return Ok(*asked);
    }
    let asked = match std::env::var_os(VAR) {
        None => Asked::Auto,
        Some(raw) => match raw.to_str() {
            None => return Err(format!("{VAR} is not valid UTF-8")),
            Some(raw) => Asked::parse(raw)?,
        },
    };
    apply_vector_level()?;
    let _ = ASKED.set(asked);
    Ok(asked)
}

fn chosen() -> Option<Device> {
    SWITCHED.get().copied().or_else(|| CHOSEN.get().copied())
}

thread_local! {
    /// Panics raised on this thread while probing or compiling are suppressed by the one hook this
    /// module installs; every other thread's panics still reach the previous hook.
    static QUIET_PANIC: Cell<bool> = const { Cell::new(false) };
    /// Whether the caller commits to rebuilding every graph it owns if a graphics compile failure
    /// switches the automatic choice to the processor (generation's atomic build).
    static FALLBACK_ALLOWED: Cell<bool> = const { Cell::new(false) };
}

struct FlagRestore<'a>(&'a Cell<bool>, bool);

impl Drop for FlagRestore<'_> {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}

/// Run `f` with automatic GPU→CPU fallback enabled for graph compiles on this thread. Callers use
/// this only when they discard and rebuild their whole graph set if the device switches.
pub(crate) fn with_fallback_allowed<T>(f: impl FnOnce() -> T) -> T {
    FALLBACK_ALLOWED.with(|allowed| {
        let _guard = FlagRestore(allowed, allowed.replace(true));
        f()
    })
}

fn fallback_allowed() -> bool {
    FALLBACK_ALLOWED.with(Cell::get)
}

/// `catch_unwind` with this thread's panic message suppressed by a hook installed once and chained
/// to whatever hook was already in place. A concurrent panic on another thread keeps its message.
pub(crate) fn catch_quiet<T>(f: impl FnOnce() -> T) -> std::result::Result<T, Box<dyn Any + Send>> {
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !QUIET_PANIC.with(Cell::get) {
                previous(info);
            }
        }));
    });
    QUIET_PANIC.with(|quiet| {
        let _guard = FlagRestore(quiet, quiet.replace(true));
        catch_unwind(AssertUnwindSafe(f))
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Arrival {
    Forced(Device),
    Absent,
    Refused,
    /// The automatic choice settled on the processor because the call's planned figures fit
    /// there and not the graphics device's limits.
    Fit,
}

impl Arrival {
    pub(crate) fn text(self) -> &'static str {
        match self {
            Self::Forced(Device::Cpu) => FORCED_CPU,
            Self::Forced(_) => FORCED_GPU,
            Self::Absent => ABSENT,
            Self::Refused => REFUSED,
            Self::Fit => "the call fits the processor, not the graphics device's limits",
        }
    }

    pub(crate) fn token(self) -> &'static str {
        match self {
            Self::Forced(Device::Cpu) => "forced-cpu",
            Self::Forced(_) => "forced-gpu",
            Self::Absent => "absent",
            Self::Refused => "refused",
            Self::Fit => "fit-cpu",
        }
    }

    pub(crate) fn from_token(token: &str) -> Option<Self> {
        match token {
            "forced-cpu" => Some(Self::Forced(Device::Cpu)),
            "forced-gpu" => Some(Self::Forced(Device::Gpu)),
            "absent" => Some(Self::Absent),
            "refused" => Some(Self::Refused),
            "fit-cpu" => Some(Self::Fit),
            _ => None,
        }
    }
}

pub(crate) fn arrival() -> Option<Arrival> {
    ARRIVAL.get().copied()
}

/// `MAHBOT_VECTOR_LEVEL` caps the processor's vector instructions for this take: `baseline` is the
/// old SSE4/AVX1 baseline (no AVX2 or FMA), `full` uses what the processor reports.
const VECTOR_LEVEL: &str = "MAHBOT_VECTOR_LEVEL";

pub(crate) fn vector_level_resolved() -> Result<Option<Level>> {
    vector_level_of(std::env::var_os(VECTOR_LEVEL))
}

pub(crate) fn vector_level_of(value: Option<OsString>) -> Result<Option<Level>> {
    mahbot_rlx_ir::cpu_features::level_of_knob(VECTOR_LEVEL, value).map_err(|error| anyhow!(error))
}

/// Apply `MAHBOT_VECTOR_LEVEL` to the engine's knob and refuse a malformed engine-level value here
/// rather than letting the process run uncapped. Runs lazily on the first `asked()` call; the shipped
/// call order reaches device selection before any kernel asks the processor what it may use.
fn apply_vector_level() -> std::result::Result<(), String> {
    let mahbot = vector_level_resolved().map_err(|error| format!("{error:#}"))?;
    mahbot_rlx_ir::cpu_features::requested_level().map_err(|error| format!("rlx: {error}"))?;
    if let Some(level) = mahbot {
        mahbot_rlx_ir::env::set("RLX_CPU_VECTOR_LEVEL", level.as_str());
    }
    Ok(())
}

pub(crate) fn resolve(prefix: &str) -> std::result::Result<Asked, String> {
    let _ = PREFIX.set(prefix.to_string());
    mahbot_rlx_wgpu::device::require_buffer_bytes(LARGEST_BUFFER_BYTES);
    let asked = asked()?;
    match asked {
        Asked::Cpu => settle(
            Device::Cpu,
            Some(FORCED_CPU),
            Some(Arrival::Forced(Device::Cpu)),
        ),
        Asked::Gpu => settle(
            Device::Gpu,
            Some(FORCED_GPU),
            Some(Arrival::Forced(Device::Gpu)),
        ),
        Asked::Auto => {}
    }
    Ok(asked)
}

pub(crate) fn of() -> Device {
    chosen().unwrap_or(Device::Gpu)
}

pub(crate) fn label() -> &'static str {
    name(of())
}

pub(crate) fn from_label(label: &str) -> Option<Device> {
    match label {
        "cpu" => Some(Device::Cpu),
        "gpu" => Some(Device::Gpu),
        _ => None,
    }
}

pub(crate) fn name(device: Device) -> &'static str {
    device.as_arg()
}

/// The generation cache's representation: the exact 32-bit cache, half width, or eight bits an
/// element. One choice a plane is told, and one both sides of a cache share.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Cache {
    Wide,
    Half,
    Packed,
}

impl Cache {
    pub fn text(self) -> &'static str {
        match self {
            Self::Wide => "wide",
            Self::Half => "half",
            Self::Packed => "packed",
        }
    }
}

/// `MAHBOT_KV_WIDTH` names the representation a take uses: `wide` is the exact 32-bit cache and the
/// reference the other two are compared against, `narrow` is half width, `packed` is eight bits an
/// element. Naming it at all selects an arm, so the take writes no record.
const KV_WIDTH: &str = "MAHBOT_KV_WIDTH";

/// A strict boolean environment variable: `1/true/yes/on` or `0/false/no/off`, absent meaning on,
/// and whether the variable was given at all.
pub(crate) fn boolean_of(var: &str, value: Option<OsString>) -> Result<(bool, bool)> {
    let Some(value) = value else {
        return Ok((true, false));
    };
    let enabled = match value.to_string_lossy().trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        other => bail!("{var} `{other}` is not a boolean (0/1, off/on)"),
    };
    Ok((enabled, true))
}

/// The representation the variable selected, and whether it named one at all.
pub(crate) fn kv_width_resolved() -> Result<(Cache, bool)> {
    kv_width_of(std::env::var_os(KV_WIDTH))
}

pub(crate) fn kv_width_of(value: Option<OsString>) -> Result<(Cache, bool)> {
    let Some(value) = value else {
        return Ok((Cache::Packed, false));
    };
    let cache = match value.to_string_lossy().trim().to_ascii_lowercase().as_str() {
        "narrow" => Cache::Half,
        "packed" => Cache::Packed,
        "wide" => Cache::Wide,
        other => bail!(
            "{KV_WIDTH} `{other}` is not `narrow` (half width), `packed` (eight bits an element) or \
             `wide` (the reference 32-bit cache)"
        ),
    };
    Ok((cache, true))
}

/// The representation the generation cache is held at on the current device. The entry is keyed by
/// the device, so an automatic fallback to the processor re-decides it for the processor rather than
/// keeping the graphics device's choice.
#[doc(hidden)]
pub fn cache() -> Result<Cache> {
    let device = of();
    let mut held = CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((held_device, cache)) = *held
        && held_device == device
    {
        return Ok(cache);
    }
    let cache = decide_cache()?;
    *held = Some((device, cache));
    Ok(cache)
}

/// Whether `device` can hold the generation cache at eight bits an element (a packed row's scales
/// are halves, so the plane needs half storage). `asked == Asked::Cpu` is reachable before
/// settlement, when `of()` still defaults to the graphics device but the processor was asked for.
fn cache_capable(device: Device, asked: Asked) -> bool {
    asked == Asked::Cpu
        || device == Device::Cpu
        || !mahbot_rlx_wgpu::is_available()
        || mahbot_rlx_wgpu::half_storage_supported()
}

/// The cache representation a candidate device would hold the planes in, from the same capability
/// test `decide_cache` uses, without settling the device or announcing a choice.
pub(crate) fn cache_for(device: Device, asked: Asked) -> Result<Cache> {
    let (named, given) = kv_width_resolved()?;
    Ok(cache_choice(named, given, cache_capable(device, asked)))
}

fn cache_choice(named: Cache, given: bool, capable: bool) -> Cache {
    if !capable {
        Cache::Wide
    } else if given {
        named
    } else {
        Cache::Packed
    }
}

pub(crate) fn chosen_device() -> Option<Device> {
    chosen()
}

pub(crate) fn pinned() -> bool {
    PINNED.load(Ordering::Relaxed)
}

/// Settle the automatic choice on the processor because the call fits there and not the graphics
/// device's limits, announced with that reason. Once the automatic choice settled on the graphics
/// device, a later call that only fits the processor falls back to it, as a compile failure does.
/// Callers admit the call on the processor only when the device is not pinned; a pin leaves the
/// settled choice as it stands.
pub(crate) fn settle_cpu_for_fit(reason: &str) {
    let _switching = SWITCHING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if PINNED.load(Ordering::Relaxed) || SWITCHED.get().copied() == Some(Device::Cpu) {
        return;
    }
    match CHOSEN.get().copied() {
        Some(Device::Cpu) => {}
        None => settle(Device::Cpu, Some(reason), Some(Arrival::Fit)),
        Some(Device::Gpu) => switch_cpu_locked(reason, Arrival::Fit),
    }
}

/// Switch an already-settled graphics choice to the processor under the `SWITCHING` lock: record
/// the switch and its arrival, turn the dequant cache off, release graphics memory and announce it.
fn switch_cpu_locked(reason: &str, arrival: Arrival) {
    let _ = SWITCHED.set(Device::Cpu);
    let _ = ARRIVAL.set(arrival);
    disable_dequant_cache();
    crate::release_graphics_memory();
    eprintln!("{}device cpu — {reason}", prefix());
}

/// Settle the automatic choice on the processor because no usable graphics device was found.
pub(crate) fn settle_cpu_absent() {
    settle(Device::Cpu, Some(ABSENT), Some(Arrival::Absent));
}

/// Settle the automatic choice on the graphics device because the call fits it.
pub(crate) fn settle_gpu_auto() {
    settle(Device::Gpu, None, None);
}

/// The graph and the device are settled by the time the generation graphs are built — the prompt
/// pass compiles first — so the representation is decided here: eight bits where the device can
/// unpack a half, because the plane's scales are halves and the codes are read beside them, and the
/// 32-bit cache otherwise. A named arm the device cannot unpack falls back the same way. Both
/// fallbacks are announced, the named arm's with the variable and the reason, the automatic one
/// with the device and the reason, because a take that fell back is not a take of the shipped path.
fn decide_cache() -> Result<Cache> {
    let (named, given) = kv_width_resolved()?;
    let capable = cache_capable(of(), asked().map_err(|message| anyhow!("{message}"))?);
    let chosen = cache_choice(named, given, capable);
    if given {
        let mut announced = CACHE_ARM_ANNOUNCED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *announced != Some(chosen) {
            if chosen == named {
                eprintln!(
                    "{}the generation cache is held at {}: {KV_WIDTH} selects the arm",
                    prefix(),
                    named.text()
                );
            } else {
                eprintln!(
                    "{}the generation cache is held at wide: {KV_WIDTH} names {} and this device \
                     cannot unpack a half",
                    prefix(),
                    named.text()
                );
            }
            *announced = Some(chosen);
        }
        return Ok(chosen);
    }
    if chosen == Cache::Packed {
        return Ok(chosen);
    }
    // The switch and the adapter are two different reasons for the same wide cache; naming the
    // wrong one would send a reader looking for a capability the device has.
    let reason = if mahbot_rlx_ir::env::flag("RLX_WGPU_NO_F16_STORAGE") {
        "RLX_WGPU_NO_F16_STORAGE forces the wide cache"
    } else {
        "16-bit storage is not available"
    };
    eprintln!(
        "{}device {} — {reason}, so the generation cache stays 32-bit",
        prefix(),
        name(of())
    );
    Ok(Cache::Wide)
}

pub(crate) fn compile(graph: &Graph) -> Result<CompiledGraph> {
    compile_inner(graph, None)
}

/// Compile one graph with explicit options: a graph can choose its own graphics GEMM route at
/// compile time without changing any other flow's graphs.
pub(crate) fn compile_with_options(
    graph: &Graph,
    options: &CompileOptions,
) -> Result<CompiledGraph> {
    compile_inner(graph, Some(options))
}

fn compile_inner(graph: &Graph, options: Option<&CompileOptions>) -> Result<CompiledGraph> {
    mahbot_rlx_wgpu::device::require_buffer_bytes(LARGEST_BUFFER_BYTES);
    let asked = asked().map_err(|message| anyhow!("{message}"))?;
    match asked {
        Asked::Cpu => {
            settle(
                Device::Cpu,
                Some(FORCED_CPU),
                Some(Arrival::Forced(Device::Cpu)),
            );
            attempt_with(Device::Cpu, graph, options).map_err(|r| r.error(Device::Cpu))
        }
        Asked::Gpu => {
            let compiled =
                attempt_with(Device::Gpu, graph, options).map_err(|r| r.error(Device::Gpu))?;
            settle(
                Device::Gpu,
                Some(FORCED_GPU),
                Some(Arrival::Forced(Device::Gpu)),
            );
            Ok(compiled)
        }
        Asked::Auto => match chosen() {
            Some(Device::Gpu) => match attempt_with(Device::Gpu, graph, options) {
                Ok(compiled) => Ok(compiled),
                Err(refusal) if !matches!(refusal, Refusal::Capacity(_)) && fallback_allowed() => {
                    let reason = refusal.reason(&graph.name);
                    if !fallback_cpu(&reason, refusal.arrival()) {
                        return Err(refusal.error(Device::Gpu));
                    }
                    match attempt_with(Device::Cpu, graph, options) {
                        Ok(compiled) => Ok(compiled),
                        Err(cpu) => Err(no_device(refusal, cpu, &graph.name)),
                    }
                }
                Err(refusal) => Err(refusal.error(Device::Gpu)),
            },
            Some(Device::Cpu) => {
                attempt_with(Device::Cpu, graph, options).map_err(|r| r.error(Device::Cpu))
            }
            None => decide(graph, options),
        },
    }
}

/// The automatic path's announced fallback: the planned graphics device could not compile a graph
/// for a reason other than capacity, so the processor is settled and named. A caller arriving while
/// or after the switch joins it and builds on the processor; a pinned device never switches.
fn fallback_cpu(reason: &str, arrival: Arrival) -> bool {
    let _switching = SWITCHING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if PINNED.load(Ordering::Relaxed) {
        return false;
    }
    if SWITCHED.get().copied() == Some(Device::Cpu) {
        return true;
    }
    if CHOSEN.get().copied() != Some(Device::Gpu) {
        return false;
    }
    switch_cpu_locked(reason, arrival);
    true
}

fn decide(graph: &Graph, options: Option<&CompileOptions>) -> Result<CompiledGraph> {
    let _deciding = DECIDING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(device) = chosen() {
        return attempt_with(device, graph, options).map_err(|r| r.error(device));
    }
    match attempt_with(Device::Gpu, graph, options) {
        Ok(compiled) => {
            settle(Device::Gpu, None, None);
            Ok(compiled)
        }
        Err(refusal) => {
            settle(
                Device::Cpu,
                Some(&refusal.reason(&graph.name)),
                Some(refusal.arrival()),
            );
            match attempt_with(Device::Cpu, graph, options) {
                Ok(compiled) => Ok(compiled),
                Err(cpu) => Err(no_device(refusal, cpu, &graph.name)),
            }
        }
    }
}

fn no_device(graphics: Refusal, cpu: Refusal, graph: &str) -> anyhow::Error {
    let message = format!(
        "no device can run this graph: the graphics side said `{}`, and the processor said `{}`",
        graphics.reason(graph),
        cpu.error(Device::Cpu)
    );
    if matches!(
        (&graphics, &cpu),
        (Refusal::Capacity(_), Refusal::Capacity(_))
    ) {
        return anyhow::Error::new(mahbot_rlx_runtime::CapacityRefusal::new(message));
    }
    anyhow!(message)
}

#[doc(hidden)]
pub fn pin_gpu() {
    match asked() {
        Ok(Asked::Auto) => {}
        Ok(_) => panic!("{VAR} names the device; unset it to run this pin"),
        Err(message) => panic!("{message}"),
    }
    PINNED.store(true, Ordering::Relaxed);
    let _ = CHOSEN.set(Device::Gpu);
    assert_eq!(
        chosen(),
        Some(Device::Gpu),
        "the device was settled before this pin, so this instrument did not pin its subject"
    );
}

/// The device a reading names when a refusal can arrive before the first compile: the settled
/// device, or the processor when no graphics backend is available to be chosen in its place.
pub(crate) fn reading_device() -> Option<Device> {
    chosen().or_else(|| (!mahbot_rlx_runtime::is_available(Device::Gpu)).then_some(Device::Cpu))
}

#[doc(hidden)]
#[must_use]
pub fn settled() -> &'static str {
    chosen().map_or("undecided", name)
}

pub(crate) fn on_gpu() -> bool {
    of() == Device::Gpu
}

fn settle(device: Device, reason: Option<&str>, arrival: Option<Arrival>) {
    if CHOSEN.set(device).is_err() {
        return;
    }
    if let Some(arrival) = arrival {
        let _ = ARRIVAL.set(arrival);
    }
    if device == Device::Cpu {
        disable_dequant_cache();
    }
    match reason {
        Some(reason) => eprintln!("{}device {} — {reason}", prefix(), name(device)),
        None => eprintln!("{}device {}", prefix(), name(device)),
    }
}

/// Turns the processor's dequantised-weight cache off unless `RLX_DEQUANT_CACHE` or
/// `RLX_DEQUANT_CACHE_MAX_BYTES` names a choice: the f32 image of a 1.7 B model is ~6.8 GB, over
/// the 6144 MiB ceiling, and the cached route also changes the arithmetic (cold and warm answers
/// drift apart). Called when the processor is settled and when a run switches to it mid-run after a
/// graphics compile attempt or run.
fn disable_dequant_cache() {
    let off = !dequant_cache_named();
    if off {
        mahbot_rlx_ir::env::set(DEQUANT_CACHE, "0");
    }
    let _ = CACHE_OFF.set(off);
}

pub(crate) fn dequant_cache_switched_off() -> bool {
    CACHE_OFF
        .get()
        .copied()
        .unwrap_or_else(|| !dequant_cache_named())
}

fn dequant_cache_named() -> bool {
    CACHE_KNOBS
        .iter()
        .any(|name| mahbot_rlx_ir::env::var(name).is_some())
}

const CACHE_KNOBS: [&str; 2] = [DEQUANT_CACHE, "RLX_DEQUANT_CACHE_MAX_BYTES"];

fn prefix() -> &'static str {
    PREFIX
        .get()
        .map(String::as_str)
        .unwrap_or("mahbot-inference: ")
}

enum Refusal {
    Absent,
    Refused(String),
    Capacity(String),
}

impl Refusal {
    fn arrival(&self) -> Arrival {
        match self {
            Self::Absent => Arrival::Absent,
            Self::Refused(_) | Self::Capacity(_) => Arrival::Refused,
        }
    }

    fn reason(&self, graph: &str) -> String {
        match self {
            Self::Absent => ABSENT.to_string(),
            Self::Refused(message) | Self::Capacity(message) => {
                format!("the graphics layer refused `{graph}`: {message}")
            }
        }
    }

    fn error(&self, device: Device) -> anyhow::Error {
        let name = name(device);
        let suffix = if device == Device::Cpu {
            ""
        } else {
            way_out(PINNED.load(Ordering::Relaxed))
        };
        match self {
            Self::Absent => anyhow!("no usable {name} backend on this host{suffix}"),
            Self::Refused(message) | Self::Capacity(message) => {
                let message =
                    format!("the {name} backend could not compile this graph: {message}{suffix}");
                if matches!(self, Self::Capacity(_)) {
                    anyhow::Error::new(mahbot_rlx_runtime::CapacityRefusal::new(message))
                } else {
                    anyhow::Error::msg(message)
                }
            }
        }
    }
}

fn attempt_with(
    device: Device,
    graph: &Graph,
    options: Option<&CompileOptions>,
) -> std::result::Result<CompiledGraph, Refusal> {
    // A typed capacity refusal is not a `String`/`&str` payload, so the default hook would print
    // it as `Box<dyn Any>` beside the clean refusal that reaches the caller.
    let compiled = catch_quiet(|| {
        if !mahbot_rlx_runtime::is_available(device) {
            return Err(Refusal::Absent);
        }
        let session = Session::new(device);
        Ok(match options {
            Some(options) => session.compile_with(graph.clone(), options),
            None => session.compile(graph.clone()),
        })
    });
    match compiled {
        Ok(compiled) => compiled,
        Err(payload) => match payload
            .as_ref()
            .downcast_ref::<mahbot_rlx_runtime::CapacityRefusal>()
        {
            Some(refusal) => Err(Refusal::Capacity(refusal.reason.clone())),
            None => Err(Refusal::Refused(panic_message(payload.as_ref()))),
        },
    }
}

pub(crate) fn stopped(payload: &(dyn Any + Send)) -> anyhow::Error {
    let message = panic_message(payload);
    match chosen() {
        Some(Device::Cpu) => anyhow!(
            "the run stopped on the cpu device ({}): {message}",
            arrival().map_or(ABSENT, Arrival::text)
        ),
        Some(device) => {
            anyhow!(
                "the run stopped on the {} device: {message}{}",
                name(device),
                way_out(PINNED.load(Ordering::Relaxed))
            )
        }
        None => anyhow!(
            "the run stopped before it chose a device: {message}{}",
            way_out(PINNED.load(Ordering::Relaxed))
        ),
    }
}

pub(crate) fn panic_message(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| {
            payload
                .downcast_ref::<&str>()
                .map(|text| (*text).to_string())
        })
        .unwrap_or_else(|| "no message".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_names_three_choices_and_refuses_everything_else() {
        assert_eq!(Asked::parse(""), Ok(Asked::Auto));
        assert_eq!(Asked::parse(" auto "), Ok(Asked::Auto));
        assert_eq!(Asked::parse("GPU"), Ok(Asked::Gpu));
        assert_eq!(Asked::parse("cpu"), Ok(Asked::Cpu));
        let refused = Asked::parse("quantum").unwrap_err();
        assert!(refused.contains("MAHBOT_DEVICE=quantum"), "{refused}");
    }

    #[test]
    fn a_vector_level_names_baseline_or_full_and_refuses_everything_else() {
        assert_eq!(vector_level_of(None).unwrap(), None);
        assert_eq!(
            vector_level_of(Some(OsString::from(" baseline "))).unwrap(),
            Some(Level::Baseline)
        );
        assert_eq!(
            vector_level_of(Some(OsString::from("FULL"))).unwrap(),
            Some(Level::Full)
        );
        let refused = vector_level_of(Some(OsString::from("avx2")))
            .unwrap_err()
            .to_string();
        assert!(
            refused.contains("MAHBOT_VECTOR_LEVEL `avx2` is not `baseline` or `full`"),
            "{refused}"
        );
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let raw = OsString::from_vec(vec![b'b', 0xff]);
            assert!(vector_level_of(Some(raw)).is_err());
        }
    }

    #[test]
    fn automatic_fallback_switches_once_and_a_second_caller_joins() {
        // Device settlement is process-global; run the probe in a fresh child test binary so other
        // unit tests in this process keep their unsettled device.
        const CHILD: &str = "MAHBOT_AUTOMATIC_FALLBACK_TEST";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(
                std::env::current_exe().expect("this test's own binary"),
            )
            .args([
                "--exact",
                "device::tests::automatic_fallback_switches_once_and_a_second_caller_joins",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env_remove(VAR)
            .env_remove("MAHBOT_KV_WIDTH")
            .status()
            .expect("spawn the fallback test child");
            assert!(status.success());
            return;
        }
        let _ = ASKED.set(Asked::Auto);
        settle_gpu_auto();
        assert_eq!(chosen(), Some(Device::Gpu));
        assert!(fallback_cpu(ABSENT, Arrival::Absent));
        assert_eq!(chosen(), Some(Device::Cpu));
        assert_eq!(arrival(), Some(Arrival::Absent));
        assert_eq!(cache().expect("the processor cache"), Cache::Packed);
        assert!(fallback_cpu("a later failure", Arrival::Refused));
        assert_eq!(chosen(), Some(Device::Cpu));
        assert_eq!(arrival(), Some(Arrival::Absent));
    }

    #[test]
    fn a_refusal_states_what_it_refused_and_names_the_way_out() {
        assert_eq!(Refusal::Absent.reason("lfm3_step_8"), ABSENT);
        assert_eq!(Refusal::Absent.arrival(), Arrival::Absent);
        let absent = Refusal::Absent.error(Device::Cpu).to_string();
        assert!(!absent.contains(VAR), "{absent}");

        let refused = Refusal::Refused("boom".into());
        assert_eq!(
            refused.reason("lfm3_step_8"),
            "the graphics layer refused `lfm3_step_8`: boom"
        );
        assert_eq!(
            refused.error(Device::Cpu).to_string(),
            "the cpu backend could not compile this graph: boom"
        );
        let capacity = Refusal::Capacity("the arena grew past the limit".into());
        let typed = capacity.error(Device::Cpu);
        assert!(
            typed
                .downcast_ref::<mahbot_rlx_runtime::CapacityRefusal>()
                .is_some(),
            "a capacity refusal stays typed across the device boundary: {typed}"
        );
        assert_eq!(way_out(false), WAY_OUT);
        assert_eq!(way_out(true), "");
    }

    #[test]
    fn a_machine_that_can_run_neither_device_names_both() {
        let mut graph = Graph::new("no-kernel");
        let x = graph.input(
            "x",
            mahbot_rlx_ir::Shape::new(&[2, 4], mahbot_rlx_ir::DType::F32),
        );
        let y = graph.add_node(
            mahbot_rlx_ir::Op::Custom {
                name: "mahbot.no-such-kernel".to_string(),
                num_inputs: 1,
                attrs: Vec::new(),
            },
            vec![x],
            mahbot_rlx_ir::Shape::new(&[2, 4], mahbot_rlx_ir::DType::F32),
        );
        graph.set_outputs(vec![y]);
        let refused = |device| match attempt_with(device, &graph, None) {
            Ok(_) => panic!("the {device:?} side compiled an op no registry knows"),
            Err(refusal) => refusal,
        };
        let message =
            no_device(refused(Device::Gpu), refused(Device::Cpu), "no-kernel").to_string();
        assert!(
            message.starts_with("no device can run this graph"),
            "{message}"
        );
        assert!(message.contains("the graphics side said"), "{message}");
        assert!(message.contains("and the processor said"), "{message}");
    }
}
