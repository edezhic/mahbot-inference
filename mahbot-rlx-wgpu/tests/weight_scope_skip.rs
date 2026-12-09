// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A second compile for the same declared model skips re-uploading the weights the
//! first one placed in the shared weight buffer — and a caller can ask before it
//! materialises a copy (`WgpuExecutable::param_resident`), or write a parameter it never
//! holds whole one piece at a time (`WgpuExecutable::set_param_range`).
//!
//! `RLX_WGPU_ALL_PARAMS_WEIGHT` parks every parameter in the weight buffer — the one
//! buffer the sharing is about — and the scope `set_param_sharing_scope` installs is a
//! process-global, so the cases here take turns behind one lock rather than running in
//! parallel. The skip-counting cases ask the same two questions around a second compile:
//! what `shared_weight_skip_stats` moved, and whether the second executable still computes
//! the first one's answer. The second question is the one that matters — a skip that
//! skipped bytes no compile wrote would read as a win on the counter alone.
//!
//! Most graphs here are a set of `Cumsum`s over parked `F32` parameters, which is a
//! geometry whose route proves the parking: a parked operand sends `Op::Cumsum` to the
//! generic host route, so `ceiling_hosted_steps() >= params` says every parameter really
//! is where this test thinks it is — without it, "nothing was skipped" would also be
//! true of parameters that never reached the weight buffer at all. The packed case is a
//! `DequantMatMul` over a `U8` parameter instead, the geometry a fused projection has:
//! one byte per element in the weight buffer where the plan's f32 slot counts four. There
//! the residency answer is itself the proof of parking, since a parameter in the
//! activation arena can never answer yes.

use mahbot_rlx_ir::op::Op;
use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_ir::{DType, Graph, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;
use mahbot_rlx_wgpu::buffer::{set_param_sharing_scope, shared_weight_skip_stats};
use std::sync::{Mutex, MutexGuard};

mod common;

const ROWS: usize = 4;
const COLS: usize = 64;

/// Bytes one parked parameter occupies in the weight buffer (four per element), and
/// so the figure the skip counter must move by when a compile skips it.
const PARAM_BYTES: u64 = (ROWS * COLS * 4) as u64;

/// The scope label, the sharing switch and the counters are all process-global, so
/// every case waits for this.
static EXCLUSIVE: Mutex<()> = Mutex::new(());

fn exclusive() -> MutexGuard<'static, ()> {
    EXCLUSIVE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Parking is what puts a parameter in the shared weight buffer; the ambient switches
/// that could route `Cumsum` to a device step are neutralised so that parking alone
/// decides, exactly as the other parked-parameter cases do. Every key here is unset
/// again by [`release`], so a later case in this binary starts from the environment it
/// would have had.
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

/// Leave no scope behind for the next case, and let the process environment and the
/// sharing switch say what they said before.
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

/// One parameter of `rows` rows, so a case can use a length the other layout does not
/// (`2 * ROWS` for a fused projection, `3 * ROWS` for a longer name).
fn param_data_rows(base: f32, rows: usize) -> Vec<f32> {
    (0..rows * COLS)
        .map(|i| base + (i % 16) as f32 * 0.25)
        .collect()
}

/// What `exe.run(&[])` must answer: the running sum of `data` along the last axis.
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

/// A graph of one hosted `Cumsum` per `(name, rows)` parameter. The route proves the
/// parking: a parked operand sends `Op::Cumsum` to the generic host route, so
/// `ceiling_hosted_steps() >= params.len()` says every parameter really is where this
/// test thinks it is — without it, "nothing was re-uploaded" would also be true of
/// parameters that never reached the weight buffer at all.
fn cumsum_graph(params: &[(&str, usize)]) -> Graph {
    let mut g = Graph::new("weight-scope-layout");
    let mut outputs = Vec::with_capacity(params.len());
    for (name, rows) in params {
        let shape = Shape::new(&[*rows, COLS], DType::F32);
        let param = g.param(*name, shape.clone());
        outputs.push(g.cumsum(param, -1, false, shape));
    }
    g.set_outputs(outputs);
    g
}

/// Compile `graph`, upload `data`, then run. Answers the skipped-byte/write figures
/// those uploads moved — measured around the uploads only — and the executable with its
/// outputs.
fn compile_graph_upload_and_run(
    graph: Graph,
    data: &[(&str, Vec<f32>)],
) -> (u64, u64, WgpuExecutable, Vec<Vec<f32>>) {
    let mut exe = WgpuExecutable::compile(graph);
    assert!(
        exe.ceiling_hosted_steps() >= data.len(),
        "every parked parameter must reach the host route ({} hosted, {} parameters) — \
         without that this case is not about the weight buffer",
        exe.ceiling_hosted_steps(),
        data.len()
    );
    let before = shared_weight_skip_stats();
    for (name, values) in data {
        exe.set_param(name, values);
    }
    let after = shared_weight_skip_stats();
    let out = exe.run(&[]);
    (after.0 - before.0, after.1 - before.1, exe, out)
}

/// One compile of the graph, both weights uploaded, then a run. Answers the
/// skipped-byte/write figures those uploads moved — measured around the uploads only,
/// so the compile itself cannot be credited with them — and the two outputs.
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

/// The two answers a correct compile must give, on this test's data.
fn want_outputs() -> Vec<Vec<f32>> {
    vec![running_sum(&param_data(0.0)), running_sum(&param_data(1.0))]
}

#[test]
fn a_second_compile_of_the_same_model_skips_every_weight_write() {
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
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
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
        return;
    }
    let _exclusive = exclusive();
    park_every_param();
    set_param_sharing_scope("weight-scope/model-one");
    let (skipped, _, _) = compile_upload_and_run();
    assert_eq!(skipped, 0, "the first model's compile has nothing to skip");

    // Another model: same layout, same parameter names, different weights. Nothing
    // declares them the same, so its compile must upload.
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
fn with_no_scope_declared_no_weight_write_is_skipped() {
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
        return;
    }
    let _exclusive = exclusive();
    park_every_param();
    set_param_sharing_scope("");

    let (skipped, _, _) = compile_upload_and_run();
    assert_eq!(skipped, 0, "no scope: the first compile uploads");
    let (skipped, writes, out) = compile_upload_and_run();
    assert_eq!(
        (skipped, writes),
        (0, 0),
        "without a declared scope nothing says the two compiles are one model, so \
         nothing may be skipped even though the buffer is shared"
    );
    assert_eq!(out, want_outputs(), "and every compile must still compute");

    release();
}

#[test]
fn the_sharing_switch_off_skips_nothing_even_with_a_scope() {
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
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

/// Clearing the shared weight buffer is what makes a cold measurement cold: the next
/// compile of the same model uploads its weights again instead of skipping every write
/// a compile from an earlier call left behind.
#[test]
fn clearing_the_shared_buffer_makes_the_next_compile_upload_again() {
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
        return;
    }
    let _exclusive = exclusive();
    park_every_param();
    set_param_sharing_scope("weight-scope/cold-start");
    let _ = compile_upload_and_run();
    let (skipped, _, _) = compile_upload_and_run();
    assert_eq!(
        skipped,
        2 * PARAM_BYTES,
        "the buffer holds the model's weights"
    );

    mahbot_rlx_wgpu::buffer::clear_shared_weights();
    let (skipped, writes, out) = compile_upload_and_run();
    assert_eq!(
        (skipped, writes),
        (0, 0),
        "an emptied buffer has nothing to skip, so the compile pays the upload"
    );
    assert_eq!(out, want_outputs(), "and the executable still computes");

    release();
}

/// A layout that spells one projection as a fused tensor and the next as two unfused
/// ones — the shape a prefill/decode pair of one body has — must keep every name the
/// two layouts *share* at the offset the first compile gave it. The fused tensor is a
/// different name, so its bytes stay resident and unreferenced; what must not happen is
/// the rest of the body being allocated and uploaded a second time.
#[test]
fn a_fused_projection_spelling_does_not_re_upload_the_shared_parameters() {
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
        return;
    }
    let _exclusive = exclusive();
    park_every_param();
    set_param_sharing_scope("weight-scope/fused-spelling");

    let a = param_data(0.0);
    let b = param_data(1.0);
    let fused = param_data_rows(2.0, 2 * ROWS);
    let (skipped, _, mut first, first_out) = compile_graph_upload_and_run(
        cumsum_graph(&[("a", ROWS), ("b", ROWS), ("blk.0.gate_up.fused", 2 * ROWS)]),
        &[
            ("a", a.clone()),
            ("b", b.clone()),
            ("blk.0.gate_up.fused", fused.clone()),
        ],
    );
    assert_eq!(
        skipped, 0,
        "the first compile for a scope has nothing to skip"
    );
    assert_eq!(
        first_out,
        vec![running_sum(&a), running_sum(&b), running_sum(&fused)],
        "the first executable must compute from its own upload"
    );

    let gate = param_data_rows(3.0, ROWS);
    let up = param_data_rows(4.0, ROWS);
    let (skipped, writes, _second, second_out) = compile_graph_upload_and_run(
        cumsum_graph(&[
            ("a", ROWS),
            ("b", ROWS),
            ("blk.0.ffn_gate.weight", ROWS),
            ("blk.0.ffn_up.weight", ROWS),
        ]),
        &[
            ("a", a.clone()),
            ("b", b.clone()),
            ("blk.0.ffn_gate.weight", gate.clone()),
            ("blk.0.ffn_up.weight", up.clone()),
        ],
    );
    assert_eq!(
        (skipped, writes),
        (2 * PARAM_BYTES, 2),
        "the two names both layouts hold must ride the first compile's bytes; only the \
         two names the fused spelling replaces are new, and they are one upload each"
    );
    assert_eq!(
        second_out,
        vec![
            running_sum(&a),
            running_sum(&b),
            running_sum(&gate),
            running_sum(&up),
        ],
        "the second executable must read the bytes the first compile placed for the \
         shared names, and its own bytes for the appended ones"
    );

    // The first executable is still live. The second compile appended a shard and wrote
    // only offsets the first one never binds, so re-running it must answer what it
    // answered before — a scheme that moved bytes, or reused an offset for a different
    // tensor, would show here.
    assert_eq!(
        first.run(&[]),
        first_out,
        "the first executable's bytes must not have been moved or overwritten"
    );

    release();
}

/// A name the entry does not hold yet — longer than any parameter of the first layout —
/// is appended at an offset of its own and computes; and the same name with a different
/// length is a *different* placement, not a silent alias of the shorter or longer one.
#[test]
fn a_new_or_longer_parameter_is_appended_and_still_computes() {
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
        return;
    }
    let _exclusive = exclusive();
    park_every_param();
    set_param_sharing_scope("weight-scope/growing-layout");

    let a = param_data(0.0);
    let b = param_data(1.0);
    let (skipped, _, _first, _) = compile_graph_upload_and_run(
        cumsum_graph(&[("a", ROWS), ("b", ROWS)]),
        &[("a", a.clone()), ("b", b.clone())],
    );
    assert_eq!(skipped, 0, "the first compile has nothing to skip");

    let long = param_data_rows(2.0, 3 * ROWS);
    let (skipped, writes, mut longer, longer_out) = compile_graph_upload_and_run(
        cumsum_graph(&[("a", ROWS), ("b", ROWS), ("c.long", 3 * ROWS)]),
        &[("a", a.clone()), ("b", b.clone()), ("c.long", long.clone())],
    );
    assert_eq!(
        (skipped, writes),
        (2 * PARAM_BYTES, 2),
        "the shared names ride the first compile's bytes; the longer name is new"
    );
    assert_eq!(
        longer_out,
        vec![running_sum(&a), running_sum(&b), running_sum(&long)],
        "the longer layout must compute from the shared bytes and its own"
    );

    // Same name, shorter length: (name, byte length) is the identity, so this is a new
    // placement — keying on the name alone would bind it to the 3-row bytes and both
    // the skip count and the answer would be wrong.
    let short = param_data_rows(3.0, ROWS);
    let (skipped, writes, _, short_out) = compile_graph_upload_and_run(
        cumsum_graph(&[("a", ROWS), ("b", ROWS), ("c.long", ROWS)]),
        &[
            ("a", a.clone()),
            ("b", b.clone()),
            ("c.long", short.clone()),
        ],
    );
    assert_eq!(
        (skipped, writes),
        (2 * PARAM_BYTES, 2),
        "a shorter tensor of the same name is not the longer one: only `a` and `b` are \
         shared bytes"
    );
    assert_eq!(
        short_out,
        vec![running_sum(&a), running_sum(&b), running_sum(&short)],
        "and it must compute from its own upload, not from the longer bytes"
    );

    // The longer layout's executable is still live and must keep its answer.
    assert_eq!(
        longer.run(&[]),
        longer_out,
        "appending a different length must not move the bytes the longer executable binds"
    );

    release();
}

/// A caller that holds a parameter's bytes only to hand them over asks
/// `param_resident` first and drops them instead: the answer must be exactly the one
/// `set_param` would act on — no before this scope has uploaded, yes after — and a
/// name or a length the weight buffer does not hold answers no.
#[test]
fn a_parameter_already_in_the_shared_buffer_answers_resident() {
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
        return;
    }
    let _exclusive = exclusive();
    park_every_param();
    set_param_sharing_scope("weight-scope/resident-ask");

    let mut exe = WgpuExecutable::compile(two_param_graph());
    assert!(
        exe.ceiling_hosted_steps() >= 2,
        "both parked parameters must reach the host route ({} hosted)",
        exe.ceiling_hosted_steps()
    );
    assert!(
        !exe.param_resident("a", PARAM_BYTES as usize),
        "nothing has been uploaded for this scope yet"
    );
    exe.set_param("a", &param_data(0.0));
    exe.set_param("b", &param_data(1.0));

    // A second compile of the same model binds the bytes the first one placed, so its
    // caller may skip materialising them — which is the whole point of the question.
    let second = WgpuExecutable::compile(two_param_graph());
    assert!(
        second.param_resident("a", PARAM_BYTES as usize)
            && second.param_resident("b", PARAM_BYTES as usize),
        "both parameters are in the buffer this scope owns"
    );
    assert!(
        !second.param_resident("not-a-parameter", PARAM_BYTES as usize),
        "a name no graph of this executable takes is not resident"
    );
    assert!(
        !second.param_resident("a", PARAM_BYTES as usize + 4),
        "a length the buffer does not hold is not resident"
    );

    // Another model's compile must not be told its weights are already there.
    set_param_sharing_scope("weight-scope/resident-ask-other");
    let other = WgpuExecutable::compile(two_param_graph());
    assert!(
        !other.param_resident("a", PARAM_BYTES as usize),
        "a different scope has uploaded nothing"
    );

    release();
}

/// A parameter written in pieces computes what one write of the whole thing does — the
/// route a caller takes when it never holds the whole parameter, one part of the model
/// file at a time. The pieces are `set_param_range`'s own offsets, in bytes.
#[test]
fn a_parameter_written_in_pieces_computes_what_one_write_does() {
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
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
    // The first parameter whole, the second in two halves: a piece that landed at the
    // wrong offset, or a second piece that overwrote the first, moves the running sum.
    exe.set_param("a", &a);
    let (first, second) = b.split_at(b.len() / 2);
    assert!(exe.set_param_range("b", 0, bytemuck::cast_slice(first)));
    // Half a parameter is not a parameter: a compile that stopped between two pieces must
    // leave the next one writing every piece, not skipping the rows that never landed.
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

/// The pieces of a parameter may arrive in any order — a walk that reads a fused projection in
/// file order writes whichever part sits at the parameter's end first on some files. Completion
/// is the pieces' *coverage* of the parameter, so the piece carrying its last byte claims
/// nothing until the rest has landed: the alternative leaves a compile that failed between
/// pieces having claimed a parameter that is only partly there, and the next compile of the
/// scope skips it.
#[test]
fn a_parameter_is_claimed_by_coverage_not_by_its_last_byte() {
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
        return;
    }
    let _exclusive = exclusive();
    park_every_param();
    set_param_sharing_scope("weight-scope/pieces-out-of-order");

    let mut exe = WgpuExecutable::compile(two_param_graph());
    exe.set_param("a", &param_data(0.0));
    let b = param_data(1.0);
    let (first, second) = b.split_at(b.len() / 2);
    let probe = WgpuExecutable::compile(two_param_graph());
    // The tail first: the piece that holds the parameter's last byte.
    assert!(exe.set_param_range("b", first.len() * 4, bytemuck::cast_slice(second)));
    assert!(
        !probe.param_resident("b", b.len() * 4),
        "the piece carrying the last byte does not claim a parameter whose first half is missing"
    );
    assert!(exe.set_param_range("b", 0, bytemuck::cast_slice(first)));
    assert!(
        probe.param_resident("b", b.len() * 4),
        "the pieces now cover the parameter, so it is claimed"
    );
    assert_eq!(
        exe.run(&[]),
        want_outputs(),
        "the pieces compute what one write of the whole parameter does, in either order"
    );

    release();
}

/// Q8_0 packs 32 elements into 34 bytes, so a `[N, K]` weight of this geometry occupies
/// `W_BYTES` bytes in the weight buffer: one per element of the `U8` parameter, where the
/// plan's f32 slot counts four.
const K: usize = 256;
const N: usize = 2;
const W_BYTES: usize = (K / 32) * 34 * N;

/// One `DequantMatMul` over a packed `U8` parameter — the geometry a fused projection has,
/// and the one a length taken from the plan's f32 slot measures wrong.
fn packed_weight_graph() -> Graph {
    let mut g = Graph::new("weight-scope-packed");
    let x = g.param("x", Shape::new(&[1, K], DType::F32));
    let w = g.param("w", Shape::new(&[W_BYTES], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ8_0,
        },
        vec![x, w],
        Shape::new(&[1, N], DType::F32),
    );
    g.set_outputs(vec![y]);
    g
}

fn activation_row() -> Vec<f32> {
    (0..K).map(|i| (i as f32 * 0.017).sin()).collect()
}

#[test]
fn a_packed_parameter_is_measured_in_its_own_storage_bytes() {
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
        return;
    }
    let _exclusive = exclusive();
    park_every_param();
    set_param_sharing_scope("weight-scope/packed");

    let bytes = common::packed_gguf_bytes(mahbot_rlx_gguf::GgmlType::Q8_0, K, N);
    assert_eq!(bytes.len(), W_BYTES, "the fixture is the parameter's size");
    let mut exe = WgpuExecutable::compile(packed_weight_graph());
    exe.set_param("x", &activation_row());
    assert!(
        !exe.param_resident("w", W_BYTES),
        "nothing has written the parameter yet"
    );
    let (first, second) = bytes.split_at(W_BYTES / 2);
    assert!(exe.set_param_range("w", 0, first));
    assert!(
        !WgpuExecutable::compile(packed_weight_graph()).param_resident("w", W_BYTES),
        "half a packed parameter is not resident"
    );
    assert!(exe.set_param_range("w", first.len(), second));
    // The parameter's storage is one byte per element. Measured against the plan's f32 slot
    // instead, this never answers yes, and every compile of the body then re-reads and
    // re-uploads the whole joined parameter.
    assert!(
        WgpuExecutable::compile(packed_weight_graph()).param_resident("w", W_BYTES),
        "the completing piece claims a packed parameter at its storage length"
    );
    assert!(
        !WgpuExecutable::compile(packed_weight_graph()).param_resident("w", W_BYTES * 4),
        "a length the parameter does not have is not resident"
    );
    assert!(
        !exe.set_param_range("w", W_BYTES, &[0u8; 4]),
        "a piece past the parameter's end is refused, not written into the weight beside it"
    );
    let pieces = exe.run(&[]);

    // The same bytes in one write, under a scope of its own so neither compile skips: a
    // piece that landed at the wrong offset moves the multiply's answer.
    set_param_sharing_scope("weight-scope/packed-whole");
    let mut whole = WgpuExecutable::compile(packed_weight_graph());
    whole.set_param("x", &activation_row());
    whole.set_param_bytes("w", &bytes);
    assert_eq!(
        pieces,
        whole.run(&[]),
        "a packed parameter written in pieces must compute what one write of it computes"
    );

    release();
}
