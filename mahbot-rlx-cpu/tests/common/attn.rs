// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Attention fixtures for the head-major route tests: the product's shapes, the two operand layouts,
//! and a compiled-graph runner.

use mahbot_rlx_cpu::arena::Arena;
use mahbot_rlx_cpu::thunk::{ThunkSchedule, compile_thunks, execute_thunks};
use mahbot_rlx_ir::op::MaskKind;
use mahbot_rlx_ir::{DType, Graph, Op, Shape};

#[derive(Clone, Copy)]
pub struct Case {
    pub name: &'static str,
    pub batch: usize,
    pub seq: usize,
    pub kv_seq: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub mask: MaskKind,
    pub softcap: Option<f32>,
}

#[rustfmt::skip]
pub const CASES: &[Case] = &[
    Case { name: "tagger 252",      batch: 1, seq: 252, kv_seq: 252, heads:  6, kv_heads:  6, head_dim:  64, mask: MaskKind::None,   softcap: None },
    Case { name: "encoder 64",      batch: 1, seq:  64, kv_seq:  64, heads: 16, kv_heads: 16, head_dim:  64, mask: MaskKind::None,   softcap: None },
    Case { name: "encoder 4x16",    batch: 4, seq:  16, kv_seq:  16, heads: 16, kv_heads: 16, head_dim:  64, mask: MaskKind::None,   softcap: None },
    Case { name: "encoder 16",      batch: 1, seq:  16, kv_seq:  16, heads: 16, kv_heads: 16, head_dim:  64, mask: MaskKind::None,   softcap: None },
    Case { name: "wake 2x10",       batch: 2, seq:  10, kv_seq:  10, heads: 16, kv_heads: 16, head_dim:  64, mask: MaskKind::None,   softcap: None },
    Case { name: "tail 16x8",       batch:16, seq:   8, kv_seq:   8, heads: 16, kv_heads: 16, head_dim:  64, mask: MaskKind::None,   softcap: None },
    Case { name: "prefill 31",      batch: 1, seq:  31, kv_seq:  31, heads: 16, kv_heads:  8, head_dim: 128, mask: MaskKind::Causal, softcap: None },
    Case { name: "prefill 47",      batch: 1, seq:  47, kv_seq:  47, heads: 16, kv_heads:  8, head_dim: 128, mask: MaskKind::Causal, softcap: None },
    Case { name: "prefill 63",      batch: 1, seq:  63, kv_seq:  63, heads: 16, kv_heads:  8, head_dim: 128, mask: MaskKind::Causal, softcap: None },
    Case { name: "prefill 79",      batch: 1, seq:  79, kv_seq:  79, heads: 16, kv_heads:  8, head_dim: 128, mask: MaskKind::Causal, softcap: None },
    Case { name: "prefill 95",      batch: 1, seq:  95, kv_seq:  95, heads: 16, kv_heads:  8, head_dim: 128, mask: MaskKind::Causal, softcap: None },
    Case { name: "prefill 111",     batch: 1, seq: 111, kv_seq: 111, heads: 16, kv_heads:  8, head_dim: 128, mask: MaskKind::Causal, softcap: None },
    Case { name: "prefill 96 keyed", batch: 1, seq: 96, kv_seq:  96, heads: 16, kv_heads:  8, head_dim: 128, mask: MaskKind::Custom, softcap: None },
    Case { name: "decode 512",      batch: 1, seq:   1, kv_seq: 512, heads: 16, kv_heads:  8, head_dim: 128, mask: MaskKind::Causal, softcap: None },
    Case { name: "decode 32 keyed", batch: 1, seq:   1, kv_seq:  32, heads: 16, kv_heads:  8, head_dim: 128, mask: MaskKind::Custom, softcap: None },
    Case { name: "capped 47",       batch: 1, seq:  47, kv_seq:  47, heads: 16, kv_heads:  8, head_dim: 128, mask: MaskKind::Causal, softcap: Some(0.5) },
    Case { name: "prefill 47 b4 gqa", batch: 4, seq: 47, kv_seq: 47, heads: 16, kv_heads:  8, head_dim: 128, mask: MaskKind::Causal, softcap: None },
    Case { name: "sliding 47",      batch: 1, seq:  47, kv_seq:  47, heads: 16, kv_heads:  8, head_dim: 128, mask: MaskKind::SlidingWindow(8), softcap: None },
    Case { name: "window 47",       batch: 1, seq:  47, kv_seq:  47, heads: 16, kv_heads:  8, head_dim: 128, mask: MaskKind::Window(4), softcap: None },
    Case { name: "bias 2x47",      batch: 2, seq:  47, kv_seq:  47, heads: 16, kv_heads:  8, head_dim: 128, mask: MaskKind::Bias, softcap: None },
];

pub fn graph(c: &Case, head_major: bool) -> Graph {
    let f = DType::F32;
    let (b, s, ks, h, kv, d) = (c.batch, c.seq, c.kv_seq, c.heads, c.kv_heads, c.head_dim);
    let mut g = Graph::new("attn");
    let (q_shape, k_shape, out_shape) = if head_major {
        (
            Shape::new(&[b, h, s, d], f),
            Shape::new(&[b, kv, ks, d], f),
            Shape::new(&[b, h, s, d], f),
        )
    } else {
        (
            Shape::new(&[b, s, h * d], f),
            Shape::new(&[b, ks, kv * d], f),
            Shape::new(&[b, s, h * d], f),
        )
    };
    let q = g.input("q", q_shape);
    let k = g.input("k", k_shape.clone());
    let v = g.input("v", k_shape);
    assert!(
        c.softcap.is_none() || !matches!(c.mask, MaskKind::Custom | MaskKind::Bias),
        "{}: this builder takes no softcap, so a capped row would measure nothing",
        c.name
    );
    let out = match c.mask {
        MaskKind::Custom => {
            let mask = g.input("mask", Shape::new(&[b, ks], f));
            g.attention(q, k, v, mask, h, d, out_shape)
        }
        MaskKind::Bias => {
            let bias = g.input("mask", Shape::new(&[b, h, s, ks], f));
            g.attention_bias(q, k, v, bias, h, d, out_shape)
        }
        kind => g.attention_kind_opts(q, k, v, h, d, kind, out_shape, None, c.softcap),
    };
    g.set_outputs(vec![out]);
    g
}

pub fn val(seed: usize, i: usize) -> f32 {
    let z = (seed as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    ((z >> 40) & 0xffff) as f32 / 65535.0 - 0.5
}

/// Softmax-weighted `V` for query row `qi` of head `hi` over the causal keys `0..=qi`, in f64: the
/// keys above the row are the ones its mask hides, and a hidden key's weight is exactly zero.
pub fn causal_row(
    qd: &[f32],
    kd: &[f32],
    vd: &[f32],
    hs: usize,
    dh: usize,
    qi: usize,
    hi: usize,
) -> Vec<f64> {
    let scale = 1.0 / (dh as f64).sqrt();
    let qrow = &qd[qi * hs + hi * dh..][..dh];
    let sc: Vec<f64> = (0..=qi)
        .map(|ki| {
            let krow = &kd[ki * hs + hi * dh..][..dh];
            qrow.iter()
                .zip(krow)
                .map(|(&a, &c)| a as f64 * c as f64)
                .sum::<f64>()
                * scale
        })
        .collect();
    let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = sc.iter().map(|&x| (x - mx).exp()).collect();
    let z: f64 = w.iter().sum();
    (0..dh)
        .map(|d| {
            (0..=qi)
                .map(|ki| w[ki] * vd[ki * hs + hi * dh + d] as f64)
                .sum::<f64>()
                / z
        })
        .collect()
}

pub fn keyed(name: &str, n: usize) -> Vec<f32> {
    match name {
        "q" => (0..n).map(|i| val(1, i)).collect(),
        "k" => (0..n).map(|i| val(2, i)).collect(),
        "v" => (0..n).map(|i| val(3, i)).collect(),
        _ => (0..n).map(|i| if i % 4 == 3 { 0.0 } else { 1.0 }).collect(),
    }
}

pub fn dense(name: &str, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| if name == "mask" { 1.0 } else { val(1, i) })
        .collect()
}

pub fn serial(on: bool) {
    mahbot_rlx_ir::env::set("RLX_CPU_ATTN_HEAD_MAJOR_SERIAL", if on { "1" } else { "0" });
}

pub fn scalar_body(on: bool) {
    mahbot_rlx_ir::env::set("RLX_CPU_ATTN_HEAD_MAJOR_SCALAR", if on { "1" } else { "0" });
}

pub struct Run {
    arena: Arena,
    sched: ThunkSchedule,
}

impl Run {
    pub fn new(g: &Graph, fill: impl Fn(&str, usize) -> Vec<f32>) -> Self {
        let plan = mahbot_rlx_compile::memory::plan_memory(g);
        let mut arena = Arena::from_plan(plan);
        let sched = compile_thunks(g, &arena);
        for node in g.nodes() {
            let Op::Input { name } = &node.op else {
                continue;
            };
            let n = node.shape.num_elements().expect("a static input shape");
            let data = fill(name, n);
            let off = arena.byte_offset(node.id);
            unsafe {
                let p = arena.raw_buf_mut().as_mut_ptr().add(off) as *mut f32;
                std::ptr::copy_nonoverlapping(data.as_ptr(), p, n);
            }
        }
        Self { arena, sched }
    }

    pub fn call(&mut self) {
        execute_thunks(&self.sched, self.arena.raw_buf_mut());
    }

    pub fn output(&self, g: &Graph) -> Vec<f32> {
        let out = g.outputs[0];
        let n = g
            .node(out)
            .shape
            .num_elements()
            .expect("a static output shape");
        unsafe {
            let p = self
                .arena
                .raw_buf()
                .as_ptr()
                .add(self.arena.byte_offset(out)) as *const f32;
            std::slice::from_raw_parts(p, n).to_vec()
        }
    }
}
