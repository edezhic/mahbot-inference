// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! wgpu device discovery + capabilities.

use std::sync::OnceLock;

/// Detected wgpu adapter + device. We hold them together because every command submission needs
/// both the device (for encoding) and the queue (for committing).
pub struct WgpuDevice {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub name: String,
    pub backend: wgpu::Backend,
    pub driver: Option<String>,
    pub driver_info: Option<String>,
}

fn required_features_for(adapter: &wgpu::Adapter) -> wgpu::Features {
    let adapter_feats = adapter.features();
    let mut required_features = wgpu::Features::empty();
    if adapter_feats.contains(wgpu::Features::SHADER_F16) {
        required_features |= wgpu::Features::SHADER_F16;
    }
    if adapter_feats.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX) {
        required_features |= wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
    }
    if adapter_feats.contains(wgpu::Features::SUBGROUP) {
        required_features |= wgpu::Features::SUBGROUP;
    }
    // The run report's device-time view asks for pass timestamps, so the device has to carry the
    // capability even on runs that never print one — a capability is not a behaviour, and asking for
    // one the adapter does not advertise is fatal here.
    if adapter_feats.contains(wgpu::Features::TIMESTAMP_QUERY) {
        required_features |= wgpu::Features::TIMESTAMP_QUERY;
    }
    required_features
}

fn make_instance(backends: wgpu::Backends) -> wgpu::Instance {
    // Release defaults set `VALIDATION_INDIRECT_CALL`, which clamps `max_buffer_size` to `u32::MAX`
    // (~4 GiB). Opt into native Metal-sized buffers with `RLX_WGPU_LARGE_BUFFERS=1` (or
    // `WGPU_VALIDATION_INDIRECT_CALL=0`).
    let mut flags = wgpu::InstanceFlags::default().with_env();
    if mahbot_rlx_ir::env::flag("RLX_WGPU_LARGE_BUFFERS") {
        flags.remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
    }
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        flags,
        backend_options: wgpu::BackendOptions::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        display: None,
    })
}

const ADAPTER_OPTIONS: wgpu::RequestAdapterOptions = wgpu::RequestAdapterOptions {
    power_preference: wgpu::PowerPreference::HighPerformance,
    compatible_surface: None,
    force_fallback_adapter: false,
    apply_limit_buckets: false,
};

static REQUIRED_BUFFER_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn require_buffer_bytes(bytes: u64) {
    REQUIRED_BUFFER_BYTES.store(bytes, std::sync::atomic::Ordering::Release);
}

fn feature_count(features: wgpu::Features) -> u32 {
    features.bits().0.into_iter().map(u64::count_ones).sum()
}

struct Candidate {
    info: wgpu::AdapterInfo,
    features: u32,
    max_buffer_size: u64,
}

impl Candidate {
    fn of(adapter: &wgpu::Adapter) -> Self {
        Self {
            info: adapter.get_info(),
            features: feature_count(adapter.features()),
            max_buffer_size: adapter.limits().max_buffer_size,
        }
    }

    fn holds(&self, required: u64) -> bool {
        self.max_buffer_size >= required
    }

    /// Whether this candidate can hold `required` bytes at all: in one buffer, or striped across at
    /// most [`crate::buffer::MAX_SHARDS`] of them. Holding `required` in one buffer therefore means
    /// that buffer needs no stripe — not that the whole plan fits, since the activation arena is
    /// planned separately and may still be refused at the first compile, where the refusal steps down
    /// to the processor through `mahbot-inference`'s device choice.
    fn can_hold_striped(&self, required: u64) -> bool {
        crate::buffer::shard_cap_for(self.max_buffer_size)
            .saturating_mul(crate::buffer::MAX_SHARDS as u64)
            >= required
    }
}

/// The pick among `candidates`, or `None` to keep `today` — the adapter [`ADAPTER_OPTIONS`] asks
/// for. Three terms, in this order. **Room** first: a candidate that cannot hold the run's largest
/// buffer even striped is out of the running, and one that holds it in a single buffer beats one
/// that would have to stripe it — the shipped route, and the point of the rule, because
/// `HighPerformance` on a dual-GPU Mac of the Intel era names the older discrete part.
/// **Capability** next: among what is left, the most advertised device features wins, which is how
/// the integrated GPU of such a machine beats the discrete one that lacks the newer Metal feature
/// set. **Tie**: equal keeps `today`, so a machine whose GPUs this rule cannot tell apart keeps the
/// adapter it has always used.
fn better_candidate(required: u64, today: &Candidate, candidates: &[Candidate]) -> Option<usize> {
    let score = |candidate: &Candidate| (candidate.holds(required), candidate.features);
    let mut best = today
        .can_hold_striped(required)
        .then(|| (score(today), None));
    for (index, candidate) in candidates.iter().enumerate() {
        if !candidate.can_hold_striped(required) {
            continue;
        }
        let candidate_score = score(candidate);
        if best.is_none_or(|(best_score, _)| candidate_score > best_score) {
            best = Some((candidate_score, Some(index)));
        }
    }
    best.and_then(|(_, index)| index)
}

fn usable(info: &wgpu::AdapterInfo) -> bool {
    info.device_type != wgpu::DeviceType::Cpu || mahbot_rlx_ir::env::flag("RLX_WGPU_ALLOW_SOFTWARE")
}

/// [`usable`], saying why not: the refusal is the only trace a software adapter leaves.
fn usable_or_say(info: &wgpu::AdapterInfo) -> bool {
    if usable(info) {
        return true;
    }
    eprintln!(
        "[mahbot-rlx-wgpu] skipping software adapter {:?} ({:?}); set RLX_WGPU_ALLOW_SOFTWARE=1 to use it",
        info.name, info.backend
    );
    false
}

/// The limits this crate asks a device for: the adapter's own, with the two windowing clamps its
/// ops need.
fn device_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let mut limits = adapter.limits();
    // When large buffers are enabled, keep storage *bindings* ≤ ~4 GiB so ops window into the single
    // physical buffer (whole-buffer binds of >4 GiB returned all-zero F5 DiT outputs on wgpu-Metal).
    if mahbot_rlx_ir::env::flag("RLX_WGPU_LARGE_BUFFERS") {
        const BIND_CAP: u64 = (4u64 << 30) - 256;
        if limits.max_buffer_size > BIND_CAP {
            limits.max_storage_buffer_binding_size =
                limits.max_storage_buffer_binding_size.min(BIND_CAP);
            limits.max_uniform_buffer_binding_size =
                limits.max_uniform_buffer_binding_size.min(BIND_CAP);
        }
    }
    if let Some(mb) =
        mahbot_rlx_ir::env::var("RLX_WGPU_MAX_BIND_MB").and_then(|v| v.parse::<u64>().ok())
    {
        let cap = (mb << 20) / 256 * 256;
        limits.max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size.min(cap);
    }
    if mahbot_rlx_ir::env::flag("RLX_WGPU_PRINT_LIMITS") {
        eprintln!(
            "[mahbot-rlx-wgpu] adapter limits: max_buffer_size={:.3}GiB max_storage_binding={:.3}GiB",
            limits.max_buffer_size as f64 / ((1u64 << 30) as f64),
            limits.max_storage_buffer_binding_size as f64 / ((1u64 << 30) as f64),
        );
    }
    limits
}

fn open_device(adapter: &wgpu::Adapter) -> Option<(wgpu::Device, wgpu::Queue)> {
    let limits = device_limits(adapter);
    let required_features = required_features_for(adapter);
    match pollster::block_on(adapter.request_device(&device_descriptor(required_features, limits)))
    {
        Ok((device, queue)) => {
            if mahbot_rlx_ir::env::flag("RLX_WGPU_PRINT_LIMITS") {
                let dl = device.limits();
                eprintln!(
                    "[mahbot-rlx-wgpu] device limits: max_buffer_size={:.3}GiB \
                     max_storage_binding={:.3}GiB",
                    dl.max_buffer_size as f64 / ((1u64 << 30) as f64),
                    dl.max_storage_buffer_binding_size as f64 / ((1u64 << 30) as f64),
                );
            }
            Some((device, queue))
        }
        Err(e) => {
            eprintln!(
                "mahbot-rlx-wgpu request_device failed on {}: {e}",
                adapter.get_info().name
            );
            None
        }
    }
}

fn choice_line(
    today: &Candidate,
    chosen: Option<&Candidate>,
    candidates: &[Candidate],
    required: u64,
) -> String {
    let (name, backend, features) = match chosen {
        Some(candidate) => (
            &candidate.info.name,
            candidate.info.backend,
            candidate.features,
        ),
        None => (&today.info.name, today.info.backend, today.features),
    };
    let seen = candidates.len() + 1;
    let kept = candidates.iter().filter(|c| c.holds(required)).count()
        + usize::from(today.holds(required));
    let capacity = if required > 0 {
        format!(
            ", {kept} of {seen} can hold the {} MiB the run needs in one buffer",
            required.div_ceil(1 << 20)
        )
    } else {
        format!(", {seen} candidates")
    };
    // The reason names the term that decided the pick. Features otherwise: two adapters on the same
    // side of that line were compared on features, and the line says so.
    let reason = match chosen {
        None => ", the power preference's own",
        Some(_) if !today.can_hold_striped(required) => {
            ", the power preference's own cannot hold the run's buffer even striped"
        }
        Some(c) if c.holds(required) && !today.holds(required) => {
            ", the power preference's own cannot hold the run's buffer in one buffer"
        }
        Some(_) => ", more features than the power preference's",
    };
    format!("[mahbot-rlx-wgpu] adapter {name} ({backend:?}): {features} features{capacity}{reason}")
}

fn better_adapter(instance: &wgpu::Instance, today: &wgpu::Adapter) -> Option<wgpu::Adapter> {
    let required = REQUIRED_BUFFER_BYTES.load(std::sync::atomic::Ordering::Acquire);
    let today_view = Candidate::of(today);
    let api = wgpu::Backends::from(today_view.info.backend);
    let mut candidates = Vec::new();
    let mut adapters = Vec::new();
    for adapter in pollster::block_on(instance.enumerate_adapters(api)) {
        let view = Candidate::of(&adapter);
        if view.info == today_view.info || !usable(&view.info) {
            continue;
        }
        candidates.push(view);
        adapters.push(adapter);
    }
    if candidates.is_empty() {
        return None;
    }
    let chosen = better_candidate(required, &today_view, &candidates);
    eprintln!(
        "{}",
        choice_line(
            &today_view,
            chosen.map(|index| &candidates[index]),
            &candidates,
            required
        )
    );
    chosen.map(|index| adapters.swap_remove(index))
}

/// Whether the wide (subgroup) reduction may be taken on `device`. On Metal it is taken on Apple
/// silicon and nowhere else, because on the Intel and AMD Macs it produces wrong numbers rather
/// than failing: llama.cpp's Metal backend disables its simdgroup reduction on all Intel Macs and
/// forces a narrower one on the AMD parts of this era for exactly that reason.
pub(crate) fn wide_reduction_admitted(device: &wgpu::Device) -> bool {
    let info = device.adapter_info();
    let admitted = wide_reduction_admitted_on(info.backend, cfg!(target_arch = "aarch64"));
    if !admitted {
        eprintln!(
            "[mahbot-rlx-wgpu] adapter {} ({:?}): this binary does not take the wide one-row \
             reduction on Metal — the portable reduction serves it",
            info.name, info.backend
        );
    }
    admitted
}

fn wide_reduction_admitted_on(backend: wgpu::Backend, apple_silicon: bool) -> bool {
    backend != wgpu::Backend::Metal || apple_silicon
}

fn device_descriptor(
    required_features: wgpu::Features,
    limits: wgpu::Limits,
) -> wgpu::DeviceDescriptor<'static> {
    wgpu::DeviceDescriptor {
        label: Some("mahbot-rlx-wgpu device"),
        required_features,
        required_limits: limits,
        memory_hints: wgpu::MemoryHints::Performance,
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        trace: wgpu::Trace::Off,
    }
}

impl WgpuDevice {
    fn new_with_backends(backends: wgpu::Backends) -> Option<Self> {
        let instance = make_instance(backends);
        let today = pollster::block_on(instance.request_adapter(&ADAPTER_OPTIONS)).ok()?;
        let (mut adapter, chose_another) = match better_adapter(&instance, &today) {
            Some(picked) => (picked, true),
            None => (today.clone(), false),
        };
        if !usable_or_say(&adapter.get_info()) {
            return None;
        }
        let (device, queue) = match open_device(&adapter) {
            Some(opened) => opened,
            // The adapter this rule picked could not produce a device. The power preference's own is asked
            // once more, so choosing between two GPUs can never cost a machine the one that worked before the
            // rule existed.
            None if chose_another && usable(&today.get_info()) => {
                eprintln!(
                    "[mahbot-rlx-wgpu] the adapter this rule picked could not produce a device; \
                     asking the power preference's own"
                );
                adapter = today;
                open_device(&adapter)?
            }
            None => return None,
        };
        let info = adapter.get_info();

        Some(Self {
            instance,
            adapter,
            device,
            queue,
            name: info.name,
            backend: info.backend,
            driver: Some(info.driver).filter(|d| !d.is_empty()),
            driver_info: Some(info.driver_info).filter(|d| !d.is_empty()),
        })
    }

    fn new_default() -> Option<Self> {
        if let Some(backends) = wgpu::Backends::from_env() {
            return Self::new_with_backends(backends);
        }
        first_usable(
            default_backends(),
            fallback_backends(),
            Self::new_with_backends,
        )
    }
}

/// Ask `first`, then — only where a fallback is given — the fallback, and return the first attempt
/// that yields something.
fn first_usable<T>(
    first: wgpu::Backends,
    fallback: Option<wgpu::Backends>,
    mut attempt: impl FnMut(wgpu::Backends) -> Option<T>,
) -> Option<T> {
    if let Some(found) = attempt(first) {
        return Some(found);
    }
    let second = fallback?;
    eprintln!("[mahbot-rlx-wgpu] no usable {first:?} device; asking {second:?}");
    attempt(second)
}

fn default_backends() -> wgpu::Backends {
    #[cfg(target_os = "windows")]
    {
        wgpu::Backends::DX12
    }
    #[cfg(target_os = "linux")]
    {
        wgpu::Backends::VULKAN
    }
    #[cfg(target_vendor = "apple")]
    {
        wgpu::Backends::METAL | wgpu::Backends::VULKAN
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_vendor = "apple")))]
    {
        wgpu::Backends::all()
    }
}

fn fallback_backends() -> Option<wgpu::Backends> {
    cfg!(target_os = "windows").then_some(wgpu::Backends::VULKAN)
}

// SAFETY: wgpu's Device + Queue are documented thread-safe.
unsafe impl Send for WgpuDevice {}
unsafe impl Sync for WgpuDevice {}

fn default_device() -> Option<&'static WgpuDevice> {
    static DEVICE: OnceLock<Option<WgpuDevice>> = OnceLock::new();
    DEVICE.get_or_init(WgpuDevice::new_default).as_ref()
}

/// Get or initialize the global wgpu device singleton.
pub fn wgpu_device() -> Option<&'static WgpuDevice> {
    default_device()
}

pub fn adapter_name() -> Option<String> {
    wgpu_device().map(|d| d.name.clone())
}

pub fn adapter_label() -> Option<String> {
    wgpu_device().map(|d| format!("{} ({:?})", d.name, d.backend))
}

pub(crate) fn device_queue() -> Option<&'static wgpu::Queue> {
    wgpu_device().map(|d| &d.queue)
}

/// Whether the shader compiler admits 16-bit floats inside 32-bit arithmetic — naga's
/// `SHADER_FLOAT16_IN_FLOAT32`, the capability `unpack2x16float` needs. Not the same bit as
/// `Features::SHADER_F16`, which gates the `f16` *type*: wgpu maps the unpack builtin's capability
/// from the adapter's `DownlevelFlags::SHADER_F16_IN_F32` (`wgpu-naga-bridge`'s
/// `features_to_naga_capabilities`), and `Device` exposes no downlevel flags, so this reads the
/// singleton's adapter — the same one-device-per-process argument [`device_queue`] makes.
pub(crate) fn shader_f16_in_f32_supported() -> bool {
    wgpu_device().is_some_and(|d| {
        d.adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::SHADER_F16_IN_F32)
    })
}

static FAST_MATH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_fast_math(on: bool) {
    FAST_MATH.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn fast_math() -> bool {
    FAST_MATH.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn discrete_hosts_ops() -> bool {
    coop_discrete_backend() && mahbot_rlx_ir::env::flag("RLX_WGPU_DISCRETE_HOST")
}

/// True on Vulkan or DX12 — the discrete-adapter predicate behind this backend's host-fallback
/// routing and a term in its cooperative-matrix eligibility checks.
pub fn coop_discrete_backend() -> bool {
    wgpu_device()
        .map(|d| matches!(d.backend, wgpu::Backend::Vulkan | wgpu::Backend::Dx12))
        .unwrap_or(false)
}

/// Whether a resident plane can be held as packed f16 in the arena: the shader compiler must admit
/// 16-bit floats inside 32-bit arithmetic (`unpack2x16float`/`pack2x16float`), and the switch that
/// forces the wide fallback must be unset.
pub fn half_storage_supported() -> bool {
    !mahbot_rlx_ir::env::flag("RLX_WGPU_NO_F16_STORAGE") && shader_f16_in_f32_supported()
}

pub fn shader_f16_supported() -> bool {
    wgpu_device()
        .map(|d| d.device.features().contains(wgpu::Features::SHADER_F16))
        .unwrap_or(false)
}

pub fn coop_f32_8x8_supported() -> bool {
    let dev = match wgpu_device() {
        Some(d) => d,
        None => return false,
    };
    dev.adapter.cooperative_matrix_properties().iter().any(|p| {
        p.m_size == 8
            && p.n_size == 8
            && p.k_size == 8
            && p.ab_type == wgpu::CooperativeScalarType::F32
            && p.cr_type == wgpu::CooperativeScalarType::F32
    })
}

/// True when the adapter reports 8×8×8 f16 cooperative-matrix support with an f16 accumulator — the
/// one shape `matmul_coop16` uses. Apple reports it (`simdgroup_half8x8`); an RTX 3080 Ti reports
/// only 16×16×16, 16×8×16 and 16×8×8, and there `matmul_coop16` failed its self-check under every
/// load/store convention, because the shape itself is unsupported.
pub fn coop_f16_8x8_supported() -> bool {
    let dev = match wgpu_device() {
        Some(d) => d,
        None => return false,
    };
    dev.adapter.cooperative_matrix_properties().iter().any(|p| {
        p.m_size == 8
            && p.n_size == 8
            && p.k_size == 8
            && p.ab_type == wgpu::CooperativeScalarType::F16
            && p.cr_type == wgpu::CooperativeScalarType::F16
    })
}

pub fn coop_f16_16x16_supported() -> bool {
    let dev = match wgpu_device() {
        Some(d) => d,
        None => return false,
    };
    dev.adapter.cooperative_matrix_properties().iter().any(|p| {
        p.m_size == 16
            && p.n_size == 16
            && p.k_size == 16
            && p.ab_type == wgpu::CooperativeScalarType::F16
            && (p.cr_type == wgpu::CooperativeScalarType::F16
                || p.cr_type == wgpu::CooperativeScalarType::F32)
    })
}

pub fn coop_f16_16x16_f32_acc_supported() -> bool {
    let dev = match wgpu_device() {
        Some(d) => d,
        None => return false,
    };
    dev.adapter.cooperative_matrix_properties().iter().any(|p| {
        p.m_size == 16
            && p.n_size == 16
            && p.k_size == 16
            && p.ab_type == wgpu::CooperativeScalarType::F16
            && p.cr_type == wgpu::CooperativeScalarType::F32
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_working_first_attempt_ends_the_request() {
        let mut asked = Vec::new();
        let found = first_usable(wgpu::Backends::DX12, Some(wgpu::Backends::VULKAN), |b| {
            asked.push(b);
            Some(b)
        });
        assert_eq!(found, Some(wgpu::Backends::DX12));
        assert_eq!(asked, [wgpu::Backends::DX12]);
    }

    #[test]
    fn a_failed_first_attempt_reaches_the_fallback() {
        let mut asked = Vec::new();
        let found = first_usable(wgpu::Backends::DX12, Some(wgpu::Backends::VULKAN), |b| {
            asked.push(b);
            (b == wgpu::Backends::VULKAN).then_some(b)
        });
        assert_eq!(found, Some(wgpu::Backends::VULKAN));
        assert_eq!(asked, [wgpu::Backends::DX12, wgpu::Backends::VULKAN]);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn windows_asks_dx12_then_vulkan() {
        let mut asked = Vec::new();
        let found = first_usable(default_backends(), fallback_backends(), |b| {
            asked.push(b);
            (b == wgpu::Backends::VULKAN).then_some(b)
        });
        assert_eq!(found, Some(wgpu::Backends::VULKAN));
        assert_eq!(asked, [wgpu::Backends::DX12, wgpu::Backends::VULKAN]);
    }

    #[test]
    fn the_wide_reduction_is_apple_silicon_only_on_metal() {
        assert!(!wide_reduction_admitted_on(wgpu::Backend::Metal, false));
        assert!(wide_reduction_admitted_on(wgpu::Backend::Metal, true));
        for backend in [
            wgpu::Backend::Vulkan,
            wgpu::Backend::Dx12,
            wgpu::Backend::Gl,
        ] {
            assert!(
                wide_reduction_admitted_on(backend, false),
                "{backend:?} keeps the arm whatever the process architecture is"
            );
        }
    }

    fn candidate(name: &str, device_type: wgpu::DeviceType, features: u32, mib: u64) -> Candidate {
        Candidate {
            info: wgpu::AdapterInfo {
                name: name.to_string(),
                vendor: 0,
                device: 0,
                device_type,
                device_pci_bus_id: String::new(),
                driver: String::new(),
                driver_info: String::new(),
                backend: wgpu::Backend::Metal,
                subgroup_min_size: 4,
                subgroup_max_size: 64,
                transient_saves_memory: None,
                limit_bucket: None,
            },
            features,
            max_buffer_size: mib << 20,
        }
    }

    #[test]
    fn the_adapter_with_more_features_wins_when_both_hold_the_buffer() {
        let today = candidate(
            "AMD Radeon Pro 5500M",
            wgpu::DeviceType::DiscreteGpu,
            20,
            2048,
        );
        let integrated = candidate("Intel UHD 630", wgpu::DeviceType::IntegratedGpu, 24, 1536);
        let others = std::slice::from_ref(&integrated);
        assert_eq!(better_candidate(1_050 << 20, &today, others), Some(0));
        assert_eq!(better_candidate(0, &today, others), Some(0));
        assert_eq!(
            choice_line(&today, Some(&integrated), others, 1_050 << 20),
            "[mahbot-rlx-wgpu] adapter Intel UHD 630 (Metal): 24 features, 2 of 2 can hold the \
             1050 MiB the run needs in one buffer, more features than the power preference's"
        );
    }

    #[test]
    fn an_adapter_that_would_stripe_the_buffer_loses_to_one_that_holds_it() {
        let today = candidate(
            "AMD Radeon Pro 5500M",
            wgpu::DeviceType::DiscreteGpu,
            20,
            1024,
        );
        let integrated = candidate("Intel UHD 630", wgpu::DeviceType::IntegratedGpu, 16, 1536);
        let others = std::slice::from_ref(&integrated);
        assert_eq!(better_candidate(1_050 << 20, &today, others), Some(0));
        assert_eq!(
            choice_line(&today, Some(&integrated), others, 1_050 << 20),
            "[mahbot-rlx-wgpu] adapter Intel UHD 630 (Metal): 16 features, 1 of 2 can hold the \
             1050 MiB the run needs in one buffer, the power preference's own cannot hold \
             the run's buffer in one buffer"
        );
    }

    /// An adapter that cannot hold the buffer even striped is out of the running, and
    /// then the power preference's own is kept — or, if it is the one without room, the
    /// candidate that has it is taken.
    #[test]
    fn a_candidate_without_room_even_striped_is_out_of_the_running() {
        let today = candidate(
            "AMD Radeon Pro 5500M",
            wgpu::DeviceType::DiscreteGpu,
            20,
            2048,
        );
        let integrated = candidate("Intel UHD 630", wgpu::DeviceType::IntegratedGpu, 24, 8);
        assert!(!integrated.can_hold_striped(1_050 << 20));
        assert_eq!(better_candidate(1_050 << 20, &today, &[integrated]), None);
        let small = candidate("AMD Radeon Pro 5500M", wgpu::DeviceType::DiscreteGpu, 20, 8);
        let room = candidate("Intel UHD 630", wgpu::DeviceType::IntegratedGpu, 16, 1536);
        assert_eq!(better_candidate(1_050 << 20, &small, &[room]), Some(0));
        let other_small = candidate("Intel UHD 630", wgpu::DeviceType::IntegratedGpu, 24, 8);
        assert_eq!(better_candidate(1_050 << 20, &small, &[other_small]), None);
    }

    #[test]
    fn two_adapters_that_both_stripe_are_compared_on_features() {
        let today = candidate(
            "AMD Radeon Pro 5500M",
            wgpu::DeviceType::DiscreteGpu,
            20,
            1024,
        );
        let integrated = candidate("Intel UHD 630", wgpu::DeviceType::IntegratedGpu, 24, 1024);
        assert_eq!(
            better_candidate(1_050 << 20, &today, &[integrated]),
            Some(0)
        );
    }

    #[test]
    fn a_tie_keeps_the_power_preferences_own() {
        let today = candidate("Apple M3 Pro", wgpu::DeviceType::IntegratedGpu, 24, 4096);
        let same = candidate("Apple M3 Pro", wgpu::DeviceType::IntegratedGpu, 24, 4096);
        let fewer = candidate("Intel UHD 630", wgpu::DeviceType::IntegratedGpu, 20, 4096);
        assert_eq!(better_candidate(0, &today, &[same]), None);
        assert_eq!(better_candidate(0, &today, &[fewer]), None);
    }

    #[test]
    fn the_choice_line_names_the_adapter_and_the_reason() {
        let today = candidate(
            "AMD Radeon Pro 5500M",
            wgpu::DeviceType::DiscreteGpu,
            20,
            2048,
        );
        let integrated = candidate("Intel UHD 630", wgpu::DeviceType::IntegratedGpu, 24, 1536);
        let others = std::slice::from_ref(&integrated);
        assert_eq!(
            choice_line(&today, None, others, 2_000 << 20),
            "[mahbot-rlx-wgpu] adapter AMD Radeon Pro 5500M (Metal): 20 features, 1 of 2 can hold \
             the 2000 MiB the run needs in one buffer, the power preference's own"
        );
        assert_eq!(
            choice_line(&today, None, others, 0),
            "[mahbot-rlx-wgpu] adapter AMD Radeon Pro 5500M (Metal): 20 features, 2 candidates, \
             the power preference's own"
        );
        let striped_today = candidate(
            "AMD Radeon Pro 5500M",
            wgpu::DeviceType::DiscreteGpu,
            20,
            1024,
        );
        let striped_other = candidate("Intel UHD 630", wgpu::DeviceType::IntegratedGpu, 24, 1024);
        let striped = std::slice::from_ref(&striped_other);
        assert_eq!(
            choice_line(&striped_today, Some(&striped_other), striped, 1_050 << 20),
            "[mahbot-rlx-wgpu] adapter Intel UHD 630 (Metal): 24 features, 0 of 2 can hold the 1050 \
             MiB the run needs in one buffer, more features than the power preference's"
        );
        let cannot = candidate("AMD Radeon Pro 5500M", wgpu::DeviceType::DiscreteGpu, 20, 8);
        let striped_only = candidate("Intel UHD 630", wgpu::DeviceType::IntegratedGpu, 16, 1024);
        assert_eq!(
            choice_line(
                &cannot,
                Some(&striped_only),
                std::slice::from_ref(&striped_only),
                1_050 << 20
            ),
            "[mahbot-rlx-wgpu] adapter Intel UHD 630 (Metal): 16 features, 0 of 2 can hold the 1050 \
             MiB the run needs in one buffer, the power preference's own cannot hold the run's \
             buffer even striped"
        );
    }
}
