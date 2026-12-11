// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use mahbot_rlx_ir::{DType, Graph, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;
use mahbot_rlx_wgpu::buffer::{set_param_sharing_scope, shared_weight_skip_stats};
use std::sync::{Mutex, MutexGuard};

mod common;

const ROWS: usize = 4;
const COLS: usize = 64;

const PARAM_BYTES: u64 = (ROWS * COLS * 4) as u64;

static EXCLUSIVE: Mutex<()> = Mutex::new(());

fn exclusive() -> MutexGuard<'static, ()> {
    EXCLUSIVE.lock().unwrap_or_else(|e| e.into_inner())
}

const AMBIENT: [(&str, &str); 8] = [
    ("RLX_WGPU_FORCE_HOST", "0"),
    ("RLX_WGPU_DISCRETE_HOST", "0"),
    ("RLX_WGPU_HOST_NORM", "0"),
    ("RLX_WGPU_GPU_NORM", "0"),
    ("RLX_WGPU_SHARD_GPU", "0"),
    ("RLX_WGPU_ALLOW_SHARD", "0"),
    ("RLX_WGPU_SHARD_CAP_MIB", "1048576"),
    ("RLX_WGPU_ALL_PARAMS_WEIGHT", "1"),
];

fn park_every_param() {
    for (key, value) in AMBIENT {
        mahbot_rlx_ir::env::set(key, value);
    }
}

fn release() {
    set_param_sharing_scope("");
    mahbot_rlx_ir::env::unset("RLX_WGPU_SHARE_WEIGHTS");
    for (key, _) in AMBIENT {
        mahbot_rlx_ir::env::unset(key);
    }
}

fn two_param_graph() -> Graph {
    let mut g = Graph::new("weight-scope");
    let shape = Shape::new(&[ROWS, COLS], DType::F32);
    let a = g.param("a", shape.clone());
    let ca = g.cumsum(a, -1, false, shape.clone());
    let b = g.param("b", shape.clone());
    let cb = g.cumsum(b, -1, false, shape);
    g.set_outputs(vec![ca, cb]);
    g
}

fn param_data(base: f32) -> Vec<f32> {
    param_data_rows(base, ROWS)
}

fn param_data_rows(base: f32, rows: usize) -> Vec<f32> {
    (0..rows * COLS)
        .map(|i| base + (i % 16) as f32 * 0.25)
        .collect()
}

fn running_sum(data: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; data.len()];
    for r in 0..data.len() / COLS {
        let mut acc = 0.0f32;
        for c in 0..COLS {
            acc += data[r * COLS + c];
            out[r * COLS + c] = acc;
        }
    }
    out
}

fn compile_upload_and_run() -> (u64, u64, Vec<Vec<f32>>) {
    let mut exe = WgpuExecutable::compile(two_param_graph());
    assert!(
        exe.ceiling_hosted_steps() >= 2,
        "both parked parameters must reach the host route ({} hosted) — without that \
         this case is not about the weight buffer",
        exe.ceiling_hosted_steps()
    );
    let before = shared_weight_skip_stats();
    exe.set_param("a", &param_data(0.0));
    exe.set_param("b", &param_data(1.0));
    let after = shared_weight_skip_stats();
    (after.0 - before.0, after.1 - before.1, exe.run(&[]))
}

fn want_outputs() -> Vec<Vec<f32>> {
    vec![running_sum(&param_data(0.0)), running_sum(&param_data(1.0))]
}

#[test]
fn a_second_compile_of_the_same_model_skips_every_weight_write() {
    if common::no_device() {
        return;
    }
    let _exclusive = exclusive();
    park_every_param();
    set_param_sharing_scope("weight-scope/same-model");
    let (skipped, writes, first) = compile_upload_and_run();
    assert_eq!(
        (skipped, writes),
        (0, 0),
        "the first compile for a scope has nothing in the shared buffer to skip"
    );
    assert_eq!(first, want_outputs(), "the first executable must compute");
    let (skipped, writes, second) = compile_upload_and_run();
    assert_eq!(
        skipped,
        2 * PARAM_BYTES,
        "the second compile must skip exactly the two parameters' bytes"
    );
    assert_eq!(writes, 2, "one skipped write per parameter");
    assert_eq!(
        second,
        want_outputs(),
        "the second executable must read the bytes the first compile placed — a skip \
         that left them unwritten would compute something else"
    );
    release();
}

#[test]
fn a_different_scope_label_uploads_the_weights_again() {
    if common::no_device() {
        return;
    }
    let _exclusive = exclusive();
    park_every_param();
    set_param_sharing_scope("weight-scope/model-one");
    let (skipped, _, _) = compile_upload_and_run();
    assert_eq!(skipped, 0, "the first model's compile has nothing to skip");
    set_param_sharing_scope("weight-scope/model-two");
    let (skipped, writes, out) = compile_upload_and_run();
    assert_eq!(
        (skipped, writes),
        (0, 0),
        "a different label is a different model: its parameters must be uploaded"
    );
    assert_eq!(out, want_outputs(), "and computed from its own upload");
    release();
}

#[test]
fn the_sharing_switch_off_skips_nothing_even_with_a_scope() {
    if common::no_device() {
        return;
    }
    let _exclusive = exclusive();
    park_every_param();
    mahbot_rlx_ir::env::set("RLX_WGPU_SHARE_WEIGHTS", "0");
    set_param_sharing_scope("weight-scope/no-sharing");
    let (skipped, _, _) = compile_upload_and_run();
    assert_eq!(skipped, 0, "sharing off: the first compile uploads");
    let (skipped, writes, out) = compile_upload_and_run();
    assert_eq!(
        (skipped, writes),
        (0, 0),
        "`RLX_WGPU_SHARE_WEIGHTS=0` turns sharing and the skip off together, so a \
         scope cannot make a write skippable"
    );
    assert_eq!(
        out,
        want_outputs(),
        "and each compile uploads its own bytes"
    );
    release();
}

#[test]
fn a_parameter_written_in_pieces_computes_what_one_write_does() {
    if common::no_device() {
        return;
    }
    let _exclusive = exclusive();
    park_every_param();
    set_param_sharing_scope("weight-scope/pieces");
    let mut exe = WgpuExecutable::compile(two_param_graph());
    assert!(
        exe.ceiling_hosted_steps() >= 2,
        "both parked parameters must reach the host route ({} hosted)",
        exe.ceiling_hosted_steps()
    );
    let a = param_data(0.0);
    let b = param_data(1.0);
    exe.set_param("a", &a);
    let (first, second) = b.split_at(b.len() / 2);
    assert!(exe.set_param_range("b", 0, bytemuck::cast_slice(first)));
    assert!(
        !WgpuExecutable::compile(two_param_graph()).param_resident("b", b.len() * 4),
        "a parameter only half written is not resident"
    );
    assert!(exe.set_param_range("b", first.len() * 4, bytemuck::cast_slice(second)));
    assert!(
        WgpuExecutable::compile(two_param_graph()).param_resident("b", b.len() * 4),
        "the piece that completes the parameter is the one that claims it"
    );
    assert!(
        !exe.set_param_range("b", b.len() * 4, &[0u8; 4]),
        "a piece past the parameter's end is refused, not written out of bounds"
    );
    assert_eq!(
        exe.run(&[]),
        want_outputs(),
        "a parameter written in pieces must compute what one write of it computes"
    );
    release();
}
