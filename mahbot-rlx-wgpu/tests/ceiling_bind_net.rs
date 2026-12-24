// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The net under the per-binding-ceiling rule, pinned in its own process.

mod common;
use mahbot_rlx_ir::{DType, Graph, GraphExt, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

const F: DType = DType::F32;
const SHARD_MIB: usize = 4;
const STAGE_MIB: usize = 1;

#[test]
fn a_window_that_cannot_bind_whole_at_base_zero_is_refused_loudly() {
    if common::no_device() {
        return;
    }
    unsafe {
        std::env::set_var("RLX_WGPU_SHARD_CAP_MIB", SHARD_MIB.to_string());
        std::env::set_var("RLX_WGPU_SHARD_STAGE_MIB", STAGE_MIB.to_string());
        std::env::set_var("RLX_WGPU_ALLOW_SHARD", "1");
    }
    const COLS: usize = 256;
    const ROWS: usize = 3 * 1024 * 1024 / 4 / COLS;
    let mut g = Graph::new("bind-net");
    let a = g.input("a", Shape::new(&[ROWS, COLS], F));
    let b = g.input("b", Shape::new(&[ROWS, COLS], F));
    let out = g.add(a, b);
    g.set_outputs(vec![out]);
    let exe = WgpuExecutable::compile(g);
    let wgpu = mahbot_rlx_wgpu::device::wgpu_device().expect("wgpu device");
    let device = &wgpu.device;
    let id = [a, b, out]
        .into_iter()
        .find(|&id| exe.test_window_for_nodes(device, &[id]).0 == 0)
        .expect("no base-zero window in this geometry — the check cannot isolate the bind clause");
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        exe.test_windowed_bind_for_nodes(
            device,
            mahbot_rlx_wgpu::kernels::reverse_kernel(device),
            &[id],
        )
    }));
    let payload = caught.expect_err(
        "the windowed bind must be refused when the arena cannot be bound whole at base zero — \
         if this failed, the pinned cap did not stripe the arena",
    );
    let msg = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    assert!(
        msg.contains("mahbot-rlx-wgpu: REFUSED (arena not bindable whole)"),
        "refusal must carry the stable marker: {msg}"
    );
    assert!(
        msg.contains("addresses_arena_by_absolute_offset") && msg.contains("NodeId("),
        "refusal must name the case and the node: {msg}"
    );
}
