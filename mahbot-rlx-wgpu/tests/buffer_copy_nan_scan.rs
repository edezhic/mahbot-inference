// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::{device_submit_count, device_wait_count, reset_device_counts};

mod common;

const CAP: usize = 64;
const W: usize = 64;
const POS: usize = CAP - 2;

fn guarded() -> Vec<&'static str> {
    common::guarded_switches(&[])
}

fn kv_row_graph() -> Graph {
    let mut g = Graph::new("nan_scan_kv_row");
    let ck = g.param("cache_k", Shape::new(&[1, CAP, W], DType::F32));
    let row = g.input("row", Shape::new(&[1, 1, W], DType::F32));
    let k = g.add_node(
        Op::KvAppend { axis: 1, pos: POS },
        vec![ck, row],
        Shape::new(&[1, POS + 1, W], DType::F32),
    );
    g.set_outputs(vec![k]);
    g
}

#[test]
fn a_copy_ending_graph_is_still_scanned() {
    if common::no_gpu_device() {
        return;
    }
    for key in guarded() {
        assert!(
            !mahbot_rlx_ir::env::flag(key),
            "{key} changes this graph's residency, routing or submission shape; unset \
             it to run this pin"
        );
    }
    common::pin_tuning_cache_off("buffer-copy-nan-scan");
    let g = kv_row_graph();
    assert_eq!(
        mahbot_rlx_wgpu::backend::WgpuExecutable::compile(g.clone()).test_step_names(),
        ["buffer_copy"],
        "the row write must be the schedule's last step"
    );
    let mut exe = Session::new(Device::Gpu).compile(g);
    exe.set_param("cache_k", &vec![0.013f32; CAP * W]);
    let row = vec![0.5f32; W];
    reset_device_counts();
    let off = exe.run(&[("row", &row)]);
    let (s_off, w_off) = (device_submit_count(), device_wait_count());
    mahbot_rlx_ir::env::set("RLX_DEBUG_NANS", "1");
    reset_device_counts();
    let on = exe.run(&[("row", &row)]);
    let (s_on, w_on) = (device_submit_count(), device_wait_count());
    mahbot_rlx_ir::env::unset("RLX_DEBUG_NANS");
    assert_eq!(
        (s_on - s_off, w_on - w_off),
        (3, 3),
        "the per-node scan must read every node back on a copy-ending graph; measured \
         {s_off}/{w_off} submissions/waits without it and {s_on}/{w_on} with it"
    );
    assert_eq!(on, off, "the scan must not change the results");
    mahbot_rlx_ir::env::set("RLX_DEBUG_NANS", "abort");
    let nan_row = vec![f32::NAN; W];
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = exe.run(&[("row", &nan_row)]);
    }));
    mahbot_rlx_ir::env::unset("RLX_DEBUG_NANS");
    assert!(
        caught.is_err(),
        "the fail-fast scan must abort on the NaN the joined copy wrote"
    );
}
