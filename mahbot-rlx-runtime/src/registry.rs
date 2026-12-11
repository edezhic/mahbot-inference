// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Backend registry — a single registration point for all backends.

use crate::backend::Backend;
use mahbot_rlx_driver::Device;
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

/// Factory closure that constructs a fresh backend instance.
pub type BackendFactory = fn() -> Box<dyn Backend>;

struct Registry {
    factories: RwLock<HashMap<Device, BackendFactory>>,
}

fn registry() -> &'static Registry {
    static REGISTRY: OnceLock<Registry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let r = Registry {
            factories: RwLock::new(HashMap::new()),
        };
        register_builtin(&r);
        r
    })
}

#[allow(unused_mut, unused_variables)]
fn register_builtin(r: &Registry) {
    let mut map = r.factories.write().expect("registry poisoned");

    #[cfg(feature = "cpu")]
    map.insert(Device::Cpu, || {
        Box::new(crate::backend::cpu_backend::CpuBackend) as Box<dyn Backend>
    });

    #[cfg(feature = "gpu")]
    map.insert(Device::Gpu, || {
        Box::new(crate::backend::wgpu_backend::WgpuBackend) as Box<dyn Backend>
    });
}

pub fn register_backend(device: Device, factory: BackendFactory) {
    let r = registry();
    let mut map = r.factories.write().expect("registry poisoned");
    map.insert(device, factory);
}

pub fn backend_for(device: Device) -> Option<Box<dyn Backend>> {
    let r = registry();
    let map = r.factories.read().expect("registry poisoned");
    map.get(&device).map(|f| f())
}

/// All currently registered devices (deterministic snapshot).
pub fn registered_devices() -> Vec<Device> {
    let r = registry();
    let map = r.factories.read().expect("registry poisoned");
    let mut out: Vec<Device> = map.keys().copied().collect();
    out.sort_by_key(|d| format!("{d:?}"));
    out
}
