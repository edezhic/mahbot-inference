// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The ambient region-kernel judgement: which activation codes the region kernel that
//! will run a compile's regions actually implements.

use std::cell::Cell;

use mahbot_rlx_ir::op::{Activation, ChainStep};
use mahbot_rlx_ir::region_encode::{activation_sub, activation_subs_cover_chain};

thread_local! {
    static ACTIVE_REGION_KERNEL_SUBS: Cell<Option<&'static [u32]>> = const { Cell::new(None) };
}

pub fn active_region_kernel_activation_subs() -> Option<&'static [u32]> {
    ACTIVE_REGION_KERNEL_SUBS.with(|c| c.get())
}

pub fn with_region_kernel_activation_subs<T>(
    subs: Option<&'static [u32]>,
    f: impl FnOnce() -> T,
) -> T {
    ACTIVE_REGION_KERNEL_SUBS.with(|c| {
        let prev = c.get();
        c.set(subs);
        let out = f();
        c.set(prev);
        out
    })
}

pub fn region_kernel_honours_activation(a: Activation) -> bool {
    match active_region_kernel_activation_subs() {
        None => true,
        Some(subs) => subs.contains(&activation_sub(a)),
    }
}

pub fn region_kernel_honours_chain(chain: &[ChainStep]) -> bool {
    match active_region_kernel_activation_subs() {
        None => true,
        Some(subs) => activation_subs_cover_chain(subs, chain),
    }
}
