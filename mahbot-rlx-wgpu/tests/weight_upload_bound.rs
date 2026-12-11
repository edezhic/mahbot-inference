// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
mod common;

use common::refuse_under_run_report;
use mahbot_rlx_ir::op::BinaryOp;
use mahbot_rlx_ir::{DType, Graph, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;
use mahbot_rlx_wgpu::buffer::UPLOAD_PIECE_BYTES;

const ELEMENTS: usize = UPLOAD_PIECE_BYTES * 5 / 4 / size_of::<f32>();

fn two_wide_weights() -> Graph {
    let mut g = Graph::new("upload-bound-two");
    let x = g.input("x", Shape::new(&[ELEMENTS], DType::F32));
    let w1 = g.param("w1", Shape::new(&[ELEMENTS], DType::F32));
    let w2 = g.param("w2", Shape::new(&[ELEMENTS], DType::F32));
    let y = g.binary(BinaryOp::Mul, x, w1, Shape::new(&[ELEMENTS], DType::F32));
    let y = g.binary(BinaryOp::Mul, y, w2, Shape::new(&[ELEMENTS], DType::F32));
    g.set_outputs(vec![y]);
    g
}

#[test]
fn a_load_submits_before_its_upload_outgrows_one_piece() {
    if common::no_device() {
        return;
    }
    refuse_under_run_report();
    let mut exe = WgpuExecutable::compile(two_wide_weights());
    let bytes = ELEMENTS * size_of::<f32>();
    let pieces = bytes.div_ceil(UPLOAD_PIECE_BYTES) as u64;
    let submits = mahbot_rlx_wgpu::device_submit_count();
    let waits = mahbot_rlx_wgpu::device_wait_count();
    exe.set_param("w1", &vec![0.5f32; ELEMENTS]);
    assert_eq!(
        mahbot_rlx_wgpu::device_submit_count() - submits,
        pieces - 1,
        "writing {bytes} bytes in {} MiB pieces made more than the one flush the bound \
         fires inside the write",
        UPLOAD_PIECE_BYTES >> 20,
    );
    assert_eq!(
        mahbot_rlx_wgpu::device_wait_count() - waits,
        0,
        "one parameter of two arrived, and the load settled already",
    );
    exe.set_param("w2", &vec![0.5f32; ELEMENTS]);
    assert_eq!(
        mahbot_rlx_wgpu::device_submit_count() - submits,
        2 * pieces,
        "the two parameters made more than one flush per piece but the last, plus the \
         settle the last one triggers",
    );
    assert_eq!(
        mahbot_rlx_wgpu::device_wait_count() - waits,
        1,
        "the second parameter completes the set, and the settle waits exactly once",
    );
    let before = mahbot_rlx_wgpu::device_submit_count();
    exe.set_param("w1", &vec![0.25f32; ELEMENTS]);
    assert_eq!(
        mahbot_rlx_wgpu::device_submit_count() - before,
        pieces - 1,
        "a weight swap re-writes the pieces without settling again",
    );
    let before = mahbot_rlx_wgpu::device_submit_count();
    exe.run(&[("x", &vec![1.0f32; ELEMENTS])]);
    let submits = mahbot_rlx_wgpu::device_submit_count() - before;
    assert_eq!(
        submits, 1,
        "a two-step run made {submits} submissions, not the one both steps share"
    );
}
