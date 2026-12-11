// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use common::{cleared_switches, packed_gguf_weight, rerun_self, route_lock};
use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_ir::{DType, Graph, GraphExt, Op, Shape};
use mahbot_rlx_runtime::{Device, Session};
use mahbot_rlx_wgpu::backend::WgpuExecutable;
use mahbot_rlx_wgpu::{device_submit_count, device_wait_count, reset_device_counts};

const OP: &str = "mahbot.gather_packed";

const MARKER: &str = "GATHER_PACKED_PARKED";

const COLS: usize = 64;
const ROWS: usize = 5;

const BIAS: u32 = 1;

const INDICES: [f32; 6] = [-1.0, 0.0, 1.0, 3.0, 7.0, 2.0];

fn selected_rows(indices: &[f32], bias: u32) -> Vec<usize> {
    indices
        .iter()
        .map(|&i| (i + bias as f32).max(0.0) as usize)
        .map(|i| i.min(ROWS - 1))
        .collect()
}

fn packed_table() -> Vec<u8> {
    packed_gguf_weight(QuantScheme::GgufQ8_0, COLS, ROWS)
}

fn attrs(cols: usize, rows: usize, bias: u32) -> Vec<u8> {
    [cols as u32, rows as u32, bias]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

fn gather_packed(
    g: &mut Graph,
    n_idx: usize,
    bias: u32,
    table: mahbot_rlx_ir::NodeId,
    idx: mahbot_rlx_ir::NodeId,
) -> mahbot_rlx_ir::NodeId {
    g.add_node(
        Op::Custom {
            name: OP.to_string(),
            num_inputs: 2,
            attrs: attrs(COLS, ROWS, bias),
        },
        vec![table, idx],
        Shape::new(&[n_idx, COLS], DType::F32),
    )
}

fn graph(table_bytes: usize) -> Graph {
    let mut g = Graph::new("gather_packed");
    let table = g.param("table", Shape::new(&[table_bytes], DType::U8));
    let idx = g.input("idx", Shape::new(&[INDICES.len()], DType::F32));
    let out = gather_packed(&mut g, INDICES.len(), BIAS, table, idx);
    g.set_outputs(vec![out]);
    g
}

fn reference(packed: &[u8]) -> Vec<f32> {
    let dequant =
        mahbot_rlx_gguf::dequant_q8_0(packed, ROWS * COLS).expect("Q8_0 fixture dequantizes");
    let mut want = Vec::with_capacity(INDICES.len() * COLS);
    for row in selected_rows(&INDICES, BIAS) {
        want.extend_from_slice(&dequant[row * COLS..(row + 1) * COLS]);
    }
    want
}

fn assert_is_the_reference(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "output element count");
    let rows = selected_rows(&INDICES, BIAS);
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "element {i} (row {}) is not mahbot-rlx-gguf's Q8_0 dequant: {a:e} vs {b:e}",
            rows[i / COLS]
        );
    }
}

#[test]
fn every_output_element_is_the_dequantized_row_the_index_selects() {
    if common::no_device() {
        return;
    }
    eprintln!("{MARKER} 1");
    let _guard = route_lock();
    let packed = packed_table();
    let mut s = Session::new(Device::Gpu).compile(graph(packed.len()));
    s.set_param_typed("table", &packed, DType::U8);
    let names = s.schedule_step_names().expect("wgpu reports its schedule");
    assert_eq!(
        names.iter().filter(|n| **n == "gather_packed").count(),
        1,
        "the op must lower to the device route, not fall back: {names:?}"
    );
    let got = s.run(&[("idx", &INDICES)]).pop().unwrap_or_default();
    assert_is_the_reference(&got, &reference(&packed));
}

#[test]
fn a_parked_table_reads_the_same_rows() {
    if common::no_device() {
        return;
    }
    if std::env::var_os(MARKER).is_none() {
        let (ok, log) = rerun_self(
            "a_parked_table_reads_the_same_rows",
            MARKER,
            "1",
            &cleared_switches(),
            &[("RLX_WGPU_ALL_PARAMS_WEIGHT", "1"), ("RLX_WGPU_DEBUG", "1")],
        );
        assert!(ok, "the parked-table case failed: {log}");
        assert!(
            log.contains("weight_params=1") && log.contains("all_params=true"),
            "the child compiled without parking the table, so it re-ran the arena arm:\n{log}"
        );
        return;
    }
    eprintln!("{MARKER} 1");
    let _guard = route_lock();
    let packed = packed_table();
    let mut s = Session::new(Device::Gpu).compile(graph(packed.len()));
    s.set_param_typed("table", &packed, DType::U8);
    let names = s.schedule_step_names().expect("wgpu reports its schedule");
    assert_eq!(
        names.iter().filter(|n| **n == "gather_packed").count(),
        1,
        "the parked table takes the same device step: {names:?}"
    );
    let got = s.run(&[("idx", &INDICES)]).pop().unwrap_or_default();
    assert_is_the_reference(&got, &reference(&packed));
}

#[test]
fn four_gathers_are_one_device_batch_with_one_wait_and_no_host_step() {
    if common::no_device() {
        return;
    }
    let _guard = route_lock();
    let packed = packed_table();
    let mut g = Graph::new("gather_packed_x4");
    let table = g.param("table", Shape::new(&[packed.len()], DType::U8));
    let idx = g.input("idx", Shape::new(&[INDICES.len()], DType::F32));
    let parts: Vec<_> = (0..4)
        .map(|k| gather_packed(&mut g, INDICES.len(), k, table, idx))
        .collect();
    let left = g.add(parts[0], parts[1]);
    let right = g.add(parts[2], parts[3]);
    let sum = g.add(left, right);
    g.set_outputs(vec![sum]);
    let mut s = Session::new(Device::Gpu).compile(g);
    s.set_param_typed("table", &packed, DType::U8);
    let names = s.schedule_step_names().expect("wgpu reports its schedule");
    assert_eq!(
        names.iter().filter(|n| **n == "gather_packed").count(),
        4,
        "every gather is its own device step: {names:?}"
    );
    assert!(
        !names.iter().any(|n| n.contains("host")),
        "no gather may leave the device: {names:?}"
    );
    reset_device_counts();
    let out = s.run(&[("idx", &INDICES)]).pop().unwrap_or_default();
    let (submits, waits) = (device_submit_count(), device_wait_count());
    assert_eq!(
        waits, 1,
        "the whole run is one device batch and one wait (submits={submits}, names={names:?})"
    );
    assert!(!out.is_empty(), "the summed gathers produced no output");
}

fn refusal<T>(compile: impl FnOnce() -> T) -> String {
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(compile));
    let Err(payload) = caught else {
        panic!("the compile accepted a table it should have refused");
    };
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default()
}

#[test]
fn a_table_whose_declared_bytes_disagree_with_its_geometry_is_refused_by_name() {
    if common::no_device() {
        return;
    }
    let _guard = route_lock();
    let packed = packed_table();
    let msg = refusal(|| WgpuExecutable::compile(graph(packed.len() - 4)));
    assert!(
        msg.contains(OP),
        "the refusal must name the route a caller has to change; got: {msg}"
    );
    assert!(
        msg.contains("340") && msg.contains("336"),
        "the refusal must quote the geometry and the declared bytes; got: {msg}"
    );
}

#[test]
fn a_table_that_is_not_u8_is_refused_by_name() {
    if common::no_device() {
        return;
    }
    let _guard = route_lock();
    let mut g = Graph::new("gather_packed_f32_table");
    let table = g.param("table", Shape::new(&[ROWS * COLS], DType::F32));
    let idx = g.input("idx", Shape::new(&[1], DType::F32));
    let out = g.add_node(
        Op::Custom {
            name: OP.to_string(),
            num_inputs: 2,
            attrs: attrs(COLS, ROWS, 0),
        },
        vec![table, idx],
        Shape::new(&[1, COLS], DType::F32),
    );
    g.set_outputs(vec![out]);
    let msg = refusal(|| WgpuExecutable::compile(g));
    assert!(
        msg.contains(OP) && msg.contains("U8"),
        "a non-U8 table must be refused by name; got: {msg}"
    );
}

#[test]
fn a_row_that_is_not_whole_q8_0_blocks_is_refused_by_name() {
    if common::no_device() {
        return;
    }
    let _guard = route_lock();
    const RAGGED: usize = 100;
    let mut g = Graph::new("gather_packed_ragged");
    let table = g.param("table", Shape::new(&[3 * 34], DType::U8));
    let idx = g.input("idx", Shape::new(&[1], DType::F32));
    let out = g.add_node(
        Op::Custom {
            name: OP.to_string(),
            num_inputs: 2,
            attrs: attrs(RAGGED, 1, 0),
        },
        vec![table, idx],
        Shape::new(&[1, RAGGED], DType::F32),
    );
    g.set_outputs(vec![out]);
    let msg = refusal(|| WgpuExecutable::compile(g));
    assert!(
        msg.contains(OP) && msg.contains("whole number of Q8_0 blocks"),
        "a ragged row must be refused by name; got: {msg}"
    );
}

#[test]
fn a_node_that_declares_a_smaller_output_than_it_gathers_is_refused_by_name() {
    if common::no_device() {
        return;
    }
    let _guard = route_lock();
    let packed = packed_table();
    let mut g = Graph::new("gather_packed_short_output");
    let table = g.param("table", Shape::new(&[packed.len()], DType::U8));
    let idx = g.input("idx", Shape::new(&[INDICES.len()], DType::F32));
    let out = g.add_node(
        Op::Custom {
            name: OP.to_string(),
            num_inputs: 2,
            attrs: attrs(COLS, ROWS, BIAS),
        },
        vec![table, idx],
        Shape::new(&[INDICES.len() - 1, COLS], DType::F32),
    );
    g.set_outputs(vec![out]);
    let msg = refusal(|| WgpuExecutable::compile(g));
    assert!(
        msg.contains(OP) && msg.contains("output shape"),
        "a short output must be refused by name; got: {msg}"
    );
}
