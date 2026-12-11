// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use mahbot_rlx_ir::{DType, Graph, GraphExt, Shape};
use mahbot_rlx_runtime::{CompiledGraph, Device, Session};
use mahbot_rlx_wgpu::{device_submit_count, device_wait_count, reset_device_counts};

const F: DType = DType::F32;
const LAYERS: usize = 28;
const W: usize = 8;
const CAP: usize = 8;
const CAP_LONG: usize = CAP * 8;

fn caches(cap: usize) -> Graph {
    let mut g = Graph::new("kv_row_readback_step");
    let mut outs = Vec::new();
    for layer in 0..LAYERS {
        for kv in ["k", "v"] {
            let c = g.input(format!("{kv}{layer}"), Shape::new(&[cap, W], F));
            outs.push(g.add(c, c));
        }
    }
    g.set_outputs(outs);
    g
}

fn step_handles() -> Vec<String> {
    (0..LAYERS)
        .flat_map(|l| [format!("k{l}"), format!("v{l}")])
        .collect()
}

fn base_of(i: usize) -> f32 {
    100.0 * (i + 1) as f32
}

fn rows(rows: usize, base: f32) -> Vec<f32> {
    (0..rows * W).map(|i| base + i as f32).collect()
}

fn resident_step(cap: usize) -> (CompiledGraph, Vec<String>) {
    let names = step_handles();
    let mut exe = Session::new(Device::Gpu).compile(caches(cap));
    for (i, name) in names.iter().enumerate() {
        assert!(
            exe.bind_gpu_handle(name, &rows(cap, base_of(i))),
            "{name}: binding a graph input was refused"
        );
    }
    let _ = exe.run(&[]);
    for name in &names {
        assert!(
            exe.prepare_resident_gpu_handle(name),
            "{name}: marking a bound input resident was refused"
        );
    }
    (exe, names)
}

fn step_requests(names: &[String]) -> Vec<(&str, usize, usize)> {
    names.iter().map(|n| (n.as_str(), 0, W)).collect()
}

fn skip() -> bool {
    mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available())
}

#[test]
fn a_steps_rows_leave_in_one_submission_at_either_cache_capacity() {
    let _route = common::route_lock();
    if skip() {
        return;
    }
    for cap in [CAP, CAP_LONG] {
        let (exe, names) = resident_step(cap);
        let requests = step_requests(&names);
        reset_device_counts();
        let answers = exe.read_gpu_handle_rows(&requests);
        let (submits, waits) = (device_submit_count(), device_wait_count());
        assert_eq!(
            (submits, waits),
            (1, 1),
            "reading a step's {} rows at capacity {cap} cost {submits} submission(s) and \
             {waits} wait(s): the whole step must leave in one round trip, or the step \
             pays a round trip per row however small the rows are",
            requests.len()
        );
        for (i, answer) in answers.iter().enumerate() {
            let want: Vec<f32> = (0..W).map(|j| base_of(i) + j as f32).collect();
            assert_eq!(
                answer.as_deref(),
                Some(want.as_slice()),
                "handle {} answered {answer:?}, not row 0 of the cache resident there",
                names[i]
            );
        }
        reset_device_counts();
        for &(name, row, row_inner) in &requests {
            assert!(
                exe.read_gpu_handle_row(name, row, row_inner).is_some(),
                "{name}: a row of a resident cache answered nothing"
            );
        }
        let (one_row_submits, one_row_waits) = (device_submit_count(), device_wait_count());
        assert_eq!(
            (one_row_submits, one_row_waits),
            (requests.len() as u64, requests.len() as u64),
            "a row asked for on its own is a round trip of its own — the batch is the \
             only shape that carries a step"
        );
    }
}

#[test]
fn an_output_row_costs_one_submission_and_one_wait() {
    let _route = common::route_lock();
    if skip() {
        return;
    }
    let mut g = Graph::new("output_row_cost");
    let a = g.input("a", Shape::new(&[CAP, W], F));
    let out = g.add(a, a);
    g.set_outputs(vec![out]);
    let mut exe = Session::new(Device::Gpu).compile(g);
    let outs = exe.run(&[("a", &rows(CAP, 10.0))]);
    let want = &outs[0][0..W];
    reset_device_counts();
    let got = exe
        .read_output_row(0, 0, W)
        .expect("row 0 of the output answered nothing");
    let (submits, waits) = (device_submit_count(), device_wait_count());
    assert_eq!(
        (submits, waits),
        (1, 1),
        "reading one output row cost {submits} submission(s) and {waits} wait(s): the row \
         must leave in one round trip, or a resident decode pays the cache's capacity per step"
    );
    assert_eq!(
        got, want,
        "the row read back is not the row the run answered"
    );
}

#[test]
fn a_batch_answered_from_the_host_mirror_asks_nothing_of_the_device() {
    let _route = common::route_lock();
    if skip() {
        return;
    }
    let names = step_handles();
    let mut exe = Session::new(Device::Gpu).compile(caches(CAP));
    for (i, name) in names.iter().enumerate() {
        assert!(
            exe.bind_gpu_handle(name, &rows(CAP, base_of(i))),
            "{name}: binding a graph input was refused"
        );
    }
    let requests = step_requests(&names);
    reset_device_counts();
    let answers = exe.read_gpu_handle_rows(&requests);
    let (submits, waits) = (device_submit_count(), device_wait_count());
    assert_eq!(
        (submits, waits),
        (0, 0),
        "a batch whose rows are all in the host mirror cost {submits} submission(s) and \
         {waits} wait(s): a row the device does not hold needs no round trip to read"
    );
    for (i, answer) in answers.iter().enumerate() {
        let want: Vec<f32> = (0..W).map(|j| base_of(i) + j as f32).collect();
        assert_eq!(
            answer.as_deref(),
            Some(want.as_slice()),
            "handle {} answered {answer:?}, not the row the host mirror holds for it",
            names[i]
        );
    }
}
