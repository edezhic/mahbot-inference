// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sharded activation arenas (> wgpu max_buffer_size / ~4 GiB).

mod common;

use mahbot_rlx_compile::memory::{BufferSlot, MemoryPlan};
use mahbot_rlx_ir::NodeId;
use mahbot_rlx_ir::op::BinaryOp;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::buffer::{Arena, effective_shard_cap};
use std::collections::HashMap;

const TEST_SHARD_MIB: usize = 4;
const TEST_STAGE_MIB: usize = 1;

fn force_small_shards() {
    mahbot_rlx_ir::env::set("RLX_WGPU_SHARD_CAP_MIB", TEST_SHARD_MIB.to_string());
    mahbot_rlx_ir::env::set("RLX_WGPU_SHARD_STAGE_MIB", TEST_STAGE_MIB.to_string());
    mahbot_rlx_ir::env::set("RLX_WGPU_QUIET_SHARD", "1");
    mahbot_rlx_ir::env::set("RLX_WGPU_ALLOW_SHARD", "1");
}

fn fake_plan(arena_size: usize, slots: &[(u32, usize, usize)]) -> MemoryPlan {
    let mut assignments = HashMap::new();
    for &(id, offset, size) in slots {
        assignments.insert(NodeId(id), BufferSlot { offset, size });
    }
    MemoryPlan {
        arena_size,
        assignments,
        schedule: Vec::new(),
        in_place: Default::default(),
    }
}

#[test]
fn sharded_from_plan_stripes_and_reserves_stage() {
    if common::no_device() {
        return;
    }
    force_small_shards();
    let wgpu = mahbot_rlx_wgpu::device::wgpu_device().expect("wgpu device");
    let device = &wgpu.device;
    let shard_cap = effective_shard_cap(device);
    let usable = shard_cap
        .saturating_sub(mahbot_rlx_wgpu::buffer::shard_stage_reserve())
        .max(256);
    let slot = usable - 4096;
    let plan = fake_plan(
        shard_cap * 2,
        &[
            (0, 0, slot),
            (1, shard_cap, slot),
            (2, shard_cap + slot, 4096),
        ],
    );
    let arena = Arena::from_plan(device, &Graph::new("synthetic"), &plan, 0);
    assert!(
        arena.is_sharded(),
        "expected sharded arena (logical {} > shard cap {})",
        arena.size,
        shard_cap
    );
    assert!(!arena.extra_shards.is_empty());
    assert_eq!(arena.shard_size, shard_cap);
    for (&id, &off) in &arena.offsets {
        let len = arena.len_of(id);
        let local = off % shard_cap;
        assert!(
            local + len <= usable,
            "node {id:?} @ {off}+{len} invades stage reserve (usable={usable})"
        );
    }
    let id = NodeId(2);
    let payload = vec![1.0f32, 2.0, 3.0, 4.0];
    arena.write_f32(&wgpu.queue, id, &payload);
    let got = arena.read_f32(device, &wgpu.queue, id);
    assert_eq!(&got[..4], &payload[..]);
}

#[test]
fn bind_spec_stays_inside_one_shard() {
    if common::no_device() {
        return;
    }
    force_small_shards();
    let wgpu = mahbot_rlx_wgpu::device::wgpu_device().expect("wgpu device");
    let device = &wgpu.device;
    let shard_cap = effective_shard_cap(device);
    let usable = shard_cap
        .saturating_sub(mahbot_rlx_wgpu::buffer::shard_stage_reserve())
        .max(256);
    let slot = usable - 4096;
    let plan = fake_plan(shard_cap * 2, &[(0, 0, slot), (1, shard_cap, 4096)]);
    let arena = Arena::from_plan(device, &Graph::new("synthetic"), &plan, 0);
    assert!(arena.is_sharded());
    let spec = arena.bind_spec_for_nodes(device, &[NodeId(0)]);
    assert_eq!(spec.local_base, 0);
    assert_eq!(spec.rebase, 0);
    let off1 = arena.offset(NodeId(1));
    let spec2 = arena.bind_spec_for_nodes(device, &[NodeId(1)]);
    assert_eq!(spec2.rebase, (off1 / shard_cap * shard_cap) as u64);
    assert_eq!(spec2.local_base, 0);
}

#[test]
fn binds_whole_at_base_zero_covers_striping_limit_and_u32_words() {
    if common::no_device() {
        return;
    }
    force_small_shards();
    let wgpu = mahbot_rlx_wgpu::device::wgpu_device().expect("wgpu device");
    let device = &wgpu.device;
    let shard_cap = effective_shard_cap(device);
    let striped = Arena::from_plan(
        device,
        &Graph::new("synthetic"),
        &fake_plan(shard_cap * 2, &[(0, 0, shard_cap - 4096)]),
        0,
    );
    assert!(striped.is_sharded());
    assert!(!striped.binds_whole_at_base_zero(u64::MAX));
    let plan = fake_plan(4096, &[(0, 0, 4096)]);
    let mut arena = Arena::from_plan(device, &Graph::new("synthetic"), &plan, 0);
    assert!(!arena.is_sharded());
    assert!(arena.binds_whole_at_base_zero(4096));
    assert!(!arena.binds_whole_at_base_zero(2048));
    if let Some(beyond_u32_words) = (u32::MAX as usize)
        .checked_add(1)
        .and_then(|words| words.checked_mul(4))
    {
        arena.size = beyond_u32_words;
        assert!(!arena.binds_whole_at_base_zero(u64::MAX));
    }
}

#[test]
fn sharded_host_route_reads_a_peeled_per_channel_operand() {
    if common::no_device() {
        return;
    }
    force_small_shards();
    const C: usize = 256;
    const T: usize = 2048; // C*T f32 = 2 MiB per tensor
    const F: DType = DType::F32;
    let xs: Vec<f32> = (0..C * T)
        .map(|i| ((i * 41 % 173) as f32) / 8.0 - 4.0)
        .collect();
    let bias: Vec<f32> = (0..C).map(|i| i as f32 * 0.125 - 0.5).collect();
    let act = Shape::new(&[1, C, T], F);
    let mut g = Graph::new("sharded_peeled_param");
    let x = g.input("x", act.clone());
    let b = g.param("b", Shape::new(&[1, C, 1], F));
    let y0 = g.add_node(Op::Binary(BinaryOp::Add), vec![x, b], act.clone());
    let y1 = g.add_node(Op::Binary(BinaryOp::Mul), vec![x, b], act);
    g.set_outputs(vec![y0, y1]);
    let names = common::legalised_step_names(&g);
    assert!(
        names.iter().all(|n| *n == "host_op"),
        "expected every step on the sharded host route, got {names:?} — a device step here \
         means the arena did not stripe or the route changed"
    );
    assert_eq!(
        names.len(),
        2,
        "one step per elementwise leg and no copy for the per-channel operand: {names:?}"
    );
    let mut gpu = Session::new(Device::Gpu).compile(g.clone());
    gpu.set_param("b", &bias);
    let got = gpu.run(&[("x", &xs)]).remove(0);
    let mut cpu = Session::new(Device::Cpu).compile(g);
    cpu.set_param("b", &bias);
    let want = cpu.run(&[("x", &xs)]).remove(0);
    let max_d = common::max_abs_diff(&got, &want);
    assert_eq!(
        max_d, 0.0,
        "sharded host route: wgpu differs from the CPU reference by {max_d:.3e} — a peeled \
         per-channel operand read out of the wrong stripe is wrong by O(1)"
    );
}
