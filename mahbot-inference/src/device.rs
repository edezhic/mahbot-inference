// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::any::Any;
use std::ffi::OsString;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use anyhow::{Result, anyhow, bail};
use mahbot_rlx_ir::Graph;
use mahbot_rlx_runtime::{CompiledGraph, Device, Session};

const VAR: &str = "MAHBOT_DEVICE";

pub(crate) const FORCED_GPU: &str = "MAHBOT_DEVICE=gpu";
pub(crate) const FORCED_CPU: &str = "MAHBOT_DEVICE=cpu";
pub(crate) const ABSENT: &str = "no usable graphics device";
pub(crate) const REFUSED: &str = "the graphics layer refused the first graph";
const WAY_OUT: &str = " — set MAHBOT_DEVICE=cpu to run this machine on the processor";
pub(crate) const DEQUANT_CACHE: &str = "RLX_DEQUANT_CACHE";

const LARGEST_BUFFER_BYTES: u64 = 1_100_961_792;

fn way_out(pinned: bool) -> &'static str {
    if pinned { "" } else { WAY_OUT }
}

// The device is decided once per process, at the first compile: a failure after that is a product
// error naming `MAHBOT_DEVICE`, not a reason to switch devices mid-run.
static ASKED: OnceLock<Asked> = OnceLock::new();
static CHOSEN: OnceLock<Device> = OnceLock::new();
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
    let _ = ASKED.set(asked);
    Ok(asked)
}

fn chosen() -> Option<Device> {
    CHOSEN.get().copied()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Arrival {
    Forced(Device),
    Absent,
    Refused,
}

impl Arrival {
    pub(crate) fn text(self) -> &'static str {
        match self {
            Self::Forced(Device::Cpu) => FORCED_CPU,
            Self::Forced(_) => FORCED_GPU,
            Self::Absent => ABSENT,
            Self::Refused => REFUSED,
        }
    }

    pub(crate) fn token(self) -> &'static str {
        match self {
            Self::Forced(Device::Cpu) => "forced-cpu",
            Self::Forced(_) => "forced-gpu",
            Self::Absent => "absent",
            Self::Refused => "refused",
        }
    }

    pub(crate) fn from_token(token: &str) -> Option<Self> {
        match token {
            "forced-cpu" => Some(Self::Forced(Device::Cpu)),
            "forced-gpu" => Some(Self::Forced(Device::Gpu)),
            "absent" => Some(Self::Absent),
            "refused" => Some(Self::Refused),
            _ => None,
        }
    }
}

pub(crate) fn arrival() -> Option<Arrival> {
    ARRIVAL.get().copied()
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
    if device == Device::Cpu { "cpu" } else { "gpu" }
}

/// The generation cache's representation: the exact 32-bit cache, half width, or eight bits an
/// element. One choice a plane is told, and one both sides of a cache share.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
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

/// The representation the generation cache is held at. A representation that could not be settled
/// is that error, not a silent fallback.
#[doc(hidden)]
pub fn cache() -> Result<Cache> {
    static CACHE: OnceLock<Cache> = OnceLock::new();
    if let Some(&cache) = CACHE.get() {
        return Ok(cache);
    }
    let cache = decide_cache()?;
    let _ = CACHE.set(cache);
    Ok(cache)
}

/// The graph and the device are settled by the time the generation graphs are built — the prompt
/// pass compiles first — so the representation is decided here: eight bits where the device can
/// unpack a half, because the plane's scales are halves and the codes are read beside them, and the
/// 32-bit cache otherwise. A named arm the device cannot unpack falls back the same way. Both
/// fallbacks are announced with the device and the reason, because a take that fell back is not a
/// take of the shipped path.
fn decide_cache() -> Result<Cache> {
    let (named, given) = kv_width_resolved()?;
    let capable = asked().map_err(|message| anyhow!("{message}"))? == Asked::Cpu
        || of() == Device::Cpu
        || !mahbot_rlx_wgpu::is_available()
        || mahbot_rlx_wgpu::half_storage_supported();
    if given {
        if capable || named == Cache::Wide {
            eprintln!(
                "{}the generation cache is held at {}: {KV_WIDTH} selects the arm",
                prefix(),
                named.text()
            );
            return Ok(named);
        }
        eprintln!(
            "{}the generation cache is held at wide: {KV_WIDTH} names {} and this device cannot \
             unpack a half",
            prefix(),
            named.text()
        );
        return Ok(Cache::Wide);
    }
    if capable {
        return Ok(Cache::Packed);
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
    mahbot_rlx_wgpu::device::require_buffer_bytes(LARGEST_BUFFER_BYTES);
    let asked = asked().map_err(|message| anyhow!("{message}"))?;
    match asked {
        Asked::Cpu => {
            settle(
                Device::Cpu,
                Some(FORCED_CPU),
                Some(Arrival::Forced(Device::Cpu)),
            );
            attempt(Device::Cpu, graph).map_err(|r| r.error(Device::Cpu))
        }
        Asked::Gpu => {
            let compiled = attempt(Device::Gpu, graph).map_err(|r| r.error(Device::Gpu))?;
            settle(
                Device::Gpu,
                Some(FORCED_GPU),
                Some(Arrival::Forced(Device::Gpu)),
            );
            Ok(compiled)
        }
        Asked::Auto => match chosen() {
            Some(device) => attempt(device, graph).map_err(|r| r.error(device)),
            None => decide(graph),
        },
    }
}

fn decide(graph: &Graph) -> Result<CompiledGraph> {
    let _deciding = DECIDING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(device) = chosen() {
        return attempt(device, graph).map_err(|r| r.error(device));
    }
    match attempt(Device::Gpu, graph) {
        Ok(compiled) => {
            settle(Device::Gpu, None, None);
            Ok(compiled)
        }
        Err(refusal) => {
            settle(
                Device::Cpu,
                Some(&refusal.reason()),
                Some(refusal.arrival()),
            );
            match attempt(Device::Cpu, graph) {
                Ok(compiled) => Ok(compiled),
                Err(cpu) => Err(no_device(refusal, cpu)),
            }
        }
    }
}

fn no_device(graphics: Refusal, cpu: Refusal) -> anyhow::Error {
    let message = format!(
        "no device can run this graph: the graphics side said `{}`, and the processor said `{}`",
        graphics.reason(),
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
    if chosen().is_some() {
        label()
    } else {
        "undecided"
    }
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

/// Switches the processor's dequantised-weight cache off before the first graph runs: the f32
/// image of a 1.7 B model is ~6.8 GB, over the 6144 MiB ceiling, and the cached route also
/// changes the arithmetic (cold and warm answers drift apart).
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

    fn reason(&self) -> String {
        match self {
            Self::Absent => ABSENT.to_string(),
            Self::Refused(message) | Self::Capacity(message) => {
                format!("{REFUSED}: {message}")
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
            Self::Refused(message) => {
                anyhow!("the {name} backend could not compile this graph: {message}{suffix}")
            }
            Self::Capacity(message) => {
                anyhow::Error::new(mahbot_rlx_runtime::CapacityRefusal::new(format!(
                    "the {name} backend could not compile this graph: {message}{suffix}"
                )))
            }
        }
    }
}

fn attempt(device: Device, graph: &Graph) -> std::result::Result<CompiledGraph, Refusal> {
    // A typed capacity refusal is not a `String`/`&str` payload, so the default hook would print
    // it as `Box<dyn Any>` beside the clean refusal that reaches the caller.
    let quiet = cfg!(panic = "unwind");
    let prev = quiet.then(std::panic::take_hook);
    if quiet {
        std::panic::set_hook(Box::new(|_| {}));
    }
    let compiled = catch_unwind(AssertUnwindSafe(|| {
        if !mahbot_rlx_runtime::is_available(device) {
            return Err(Refusal::Absent);
        }
        Ok(Session::new(device).compile(graph.clone()))
    }));
    if let Some(prev) = prev {
        std::panic::set_hook(prev);
    }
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

fn panic_message(payload: &(dyn Any + Send)) -> String {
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
    fn a_refusal_states_what_it_refused_and_names_the_way_out() {
        assert_eq!(Refusal::Absent.reason(), ABSENT);
        let absent = Refusal::Absent.error(Device::Cpu).to_string();
        assert!(!absent.contains(VAR), "{absent}");

        let refused = Refusal::Refused("boom".into());
        assert_eq!(
            refused.reason(),
            "the graphics layer refused the first graph: boom"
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
        let refused = |device| match attempt(device, &graph) {
            Ok(_) => panic!("the {device:?} side compiled an op no registry knows"),
            Err(refusal) => refusal,
        };
        let message = no_device(refused(Device::Gpu), refused(Device::Cpu)).to_string();
        assert!(
            message.starts_with("no device can run this graph"),
            "{message}"
        );
        assert!(message.contains("the graphics side said"), "{message}");
        assert!(message.contains("and the processor said"), "{message}");
    }
}
