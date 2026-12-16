// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Multi-row `KvPack` and packed U8 `Concat` move the same bytes through every route.

mod common;

use mahbot_rlx_ir::op::KvPack;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;

const BLOCK: usize = 32;
const HEAD_DIM: usize = 64;
const KV_HEADS: usize = 4;
const ROW_ELEMS: usize = KV_HEADS * HEAD_DIM;
const ROW_BYTES: usize = KV_HEADS * (HEAD_DIM + HEAD_DIM / BLOCK * 2);

fn pack() -> KvPack {
    KvPack {
        block: BLOCK,
        head_dim: HEAD_DIM,
        kv_heads: KV_HEADS,
    }
}

fn ramp(n: usize, base: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i + base) as f32 * 0.017).sin() * 1.5)
        .collect()
}

fn packed_concat_graph(outer: usize, rows_a: usize, rows_b: usize) -> Graph {
    let mut g = Graph::new("packed_u8_concat");
    let a = g.input("a", Shape::new(&[outer, rows_a, ROW_ELEMS], DType::F32));
    let b = g.input("b", Shape::new(&[outer, rows_b, ROW_ELEMS], DType::F32));
    let pa = g.add_node(
        Op::KvPack { pack: pack() },
        vec![a],
        Shape::new(&[outer, rows_a, ROW_BYTES], DType::U8),
    );
    let pb = g.add_node(
        Op::KvPack { pack: pack() },
        vec![b],
        Shape::new(&[outer, rows_b, ROW_BYTES], DType::U8),
    );
    let cat = g.add_node(
        Op::Concat { axis: 1 },
        vec![pa, pb],
        Shape::new(&[outer, rows_a + rows_b, ROW_BYTES], DType::U8),
    );
    g.set_outputs(vec![pa, pb, cat]);
    g
}

#[test]
fn packed_concat_and_multi_row_pack_agree_with_single_row_packs() {
    if common::no_device() {
        return;
    }
    let mut g = Graph::new("packed_u8_concat_one_row");
    let a = g.input("a", Shape::new(&[1, 2, ROW_ELEMS], DType::F32));
    let b = g.input("b", Shape::new(&[1, 3, ROW_ELEMS], DType::F32));
    let row0 = g.add_node(
        Op::Narrow {
            axis: 1,
            start: 0,
            len: 1,
        },
        vec![a],
        Shape::new(&[1, 1, ROW_ELEMS], DType::F32),
    );
    let row1 = g.add_node(
        Op::Narrow {
            axis: 1,
            start: 1,
            len: 1,
        },
        vec![a],
        Shape::new(&[1, 1, ROW_ELEMS], DType::F32),
    );
    let p0 = g.add_node(
        Op::KvPack { pack: pack() },
        vec![row0],
        Shape::new(&[1, 1, ROW_BYTES], DType::U8),
    );
    let p1 = g.add_node(
        Op::KvPack { pack: pack() },
        vec![row1],
        Shape::new(&[1, 1, ROW_BYTES], DType::U8),
    );
    let pa = g.add_node(
        Op::KvPack { pack: pack() },
        vec![a],
        Shape::new(&[1, 2, ROW_BYTES], DType::U8),
    );
    let pb = g.add_node(
        Op::KvPack { pack: pack() },
        vec![b],
        Shape::new(&[1, 3, ROW_BYTES], DType::U8),
    );
    let cat = g.add_node(
        Op::Concat { axis: 1 },
        vec![pa, pb],
        Shape::new(&[1, 5, ROW_BYTES], DType::U8),
    );
    g.set_outputs(vec![p0, p1, pa, pb, cat]);
    let mut exe = WgpuExecutable::compile(g);
    let a_data = ramp(2 * ROW_ELEMS, 0);
    let b_data = ramp(3 * ROW_ELEMS, 1000);
    let _ = exe.run_read_outputs(&[("a", &a_data), ("b", &b_data)], Some(&[]));
    let read = |i: usize| {
        let (bytes, dtype) = exe.read_output_bytes(i).expect("output bytes");
        assert_eq!(dtype, DType::U8);
        bytes
    };
    let (p0b, p1b, pab, pbb, catb) = (read(0), read(1), read(2), read(3), read(4));
    assert_eq!(
        pab,
        [p0b, p1b].concat(),
        "multi-row pack splits into its rows"
    );
    assert_eq!(catb, [pab, pbb].concat(), "packed concat joins the rows");
    assert!(
        exe.read_output_bytes(5).is_none(),
        "a missing output has no raw bytes"
    );
}

#[test]
fn packed_concat_copies_each_outer_batch_at_word_granularity() {
    if common::no_device() {
        return;
    }
    let mut exe = WgpuExecutable::compile(packed_concat_graph(2, 2, 1));
    let a_data = ramp(2 * 2 * ROW_ELEMS, 0);
    let b_data = ramp(2 * ROW_ELEMS, 1000);
    let _ = exe.run_read_outputs(&[("a", &a_data), ("b", &b_data)], Some(&[]));
    let read = |i: usize| exe.read_output_bytes(i).expect("output bytes").0;
    let (pab, pbb, catb) = (read(0), read(1), read(2));
    let mut want = Vec::new();
    for o in 0..2 {
        want.extend_from_slice(&pab[o * 2 * ROW_BYTES..(o + 1) * 2 * ROW_BYTES]);
        want.extend_from_slice(&pbb[o * ROW_BYTES..(o + 1) * ROW_BYTES]);
    }
    assert_eq!(catb, want, "each outer batch keeps its own packed rows");
}

#[test]
fn packed_concat_host_fallback_moves_raw_bytes() {
    if common::no_device() {
        return;
    }
    let _host = mahbot_rlx_ir::env::scoped("RLX_WGPU_CONCAT_HOST", "1");
    let mut exe = WgpuExecutable::compile(packed_concat_graph(1, 2, 1));
    let a_data = ramp(2 * ROW_ELEMS, 0);
    let b_data = ramp(ROW_ELEMS, 1000);
    let _ = exe.run_read_outputs(&[("a", &a_data), ("b", &b_data)], Some(&[]));
    let read = |i: usize| exe.read_output_bytes(i).expect("output bytes").0;
    let (pab, pbb, catb) = (read(0), read(1), read(2));
    assert_eq!(catb, [pab, pbb].concat());
}
