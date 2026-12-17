// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use mahbot_rlx_compile::memory::plan_memory_f32_uniform;
use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_ir::{DType, Graph, NodeId, Op, Shape};
use mahbot_rlx_wgpu::backend::PassMarks;
use mahbot_rlx_wgpu::buffer::{Arena, is_weight_off, raw_weight_off};
use mahbot_rlx_wgpu::gguf_gpu::run_dequant_matmul_gguf_gemv_rows;
use mahbot_rlx_wgpu::gguf_host::gguf_scheme_id;
use mahbot_rlx_wgpu::wgpu_device;
use std::sync::Mutex;

mod common;

static COUNTERS: Mutex<()> = Mutex::new(());

fn packed(k: usize, n: usize) -> Vec<u8> {
    let mut s = 11u32;
    (0..(k / 256) * 144 * n)
        .map(|i| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let b = (s >> 24) as u8;
            match i % 144 {
                1 | 3 => 0x08 | (b & 0x03),
                _ => b & 0x3F,
            }
        })
        .collect()
}

fn assert_signal(v: &[f32], what: &str) {
    assert!(v.iter().any(|x| x.abs() > 1e-3), "{what} is all-zero");
}

fn one_weight_graph(
    k: usize,
    n: usize,
    m: usize,
    w_bytes: usize,
    scheme: QuantScheme,
) -> (Graph, NodeId, NodeId, NodeId) {
    let mut g = Graph::new("wgpu_gguf_parked_weight");
    let x = g.input("x", Shape::new(&[m, k], DType::F32));
    let w = g.param("w", Shape::new(&[w_bytes], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul { scheme },
        vec![x, w],
        Shape::new(&[m, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    (g, x, w, y)
}

fn parked_arena(dev: &mahbot_rlx_wgpu::device::WgpuDevice, g: &Graph, w: NodeId) -> Arena {
    let arena = Arena::from_plan_split(&dev.device, g, 0);
    assert!(
        arena.weight_buffer.is_some() && is_weight_off(arena.offset(w)),
        "a packed quant param must be parked in the weight buffer"
    );
    arena
}

#[test]
fn grouped_gemm_reads_a_parked_weight_from_the_weight_buffer() {
    let Some(dev) = wgpu_device() else {
        return;
    };
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let (k, m) = (256usize, 4usize);
    let (na, nb) = (12288usize, 8192usize);
    let (wa, wb) = (packed(k, na), packed(k, nb));
    let x = common::ramp(m, k, 1e-3);
    let mut g = Graph::new("wgpu_gguf_parked_weight");
    let x_in = g.input("x", Shape::new(&[m, k], DType::F32));
    let pa = g.param("wa", Shape::new(&[wa.len()], DType::U8));
    let pb = g.param("wb", Shape::new(&[wb.len()], DType::U8));
    let ya = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ4K,
        },
        vec![x_in, pa],
        Shape::new(&[m, na], DType::F32),
    );
    let yb = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ4K,
        },
        vec![x_in, pb],
        Shape::new(&[m, nb], DType::F32),
    );
    g.set_outputs(vec![ya, yb]);
    let plan = plan_memory_f32_uniform(&g, 16);
    let plain = Arena::from_plan(&dev.device, &g, &plan, 0);
    let parked = parked_arena(dev, &g, pa);
    let (oa, ob) = (parked.offset(pa), parked.offset(pb));
    assert_eq!(
        raw_weight_off(oa).min(raw_weight_off(ob)),
        0,
        "largest-first placement puts one weight at the buffer base"
    );
    assert!(
        raw_weight_off(oa).max(raw_weight_off(ob)) > 0,
        "the other weight must sit at a non-zero base (got {oa:#x} / {ob:#x})"
    );
    for (arena, _label) in [(&plain, "plain"), (&parked, "parked")] {
        arena.write_bytes_range(&dev.queue, arena.offset(pa), &wa);
        arena.write_bytes_range(&dev.queue, arena.offset(pb), &wb);
        arena.write_f32(&dev.queue, x_in, &x);
    }
    mahbot_rlx_ir::env::set("RLX_WGPU_MAX_BIND_MB", "1");
    for (n, y) in [(na, ya), (nb, yb)] {
        run_dequant_matmul_gguf_gemv_rows(
            &parked,
            &dev.device,
            &dev.queue,
            m,
            k,
            n,
            gguf_scheme_id(QuantScheme::GgufQ4K),
            parked.offset(x_in),
            parked.offset(if n == na { pa } else { pb }),
            parked.offset(y),
            &mut PassMarks::none(),
            true,
        );
        run_dequant_matmul_gguf_gemv_rows(
            &plain,
            &dev.device,
            &dev.queue,
            m,
            k,
            n,
            gguf_scheme_id(QuantScheme::GgufQ4K),
            plain.offset(x_in),
            plain.offset(if n == na { pa } else { pb }),
            plain.offset(y),
            &mut PassMarks::none(),
            true,
        );
        let (got, want) = (
            parked.read_f32(&dev.device, &dev.queue, y),
            plain.read_f32(&dev.device, &dev.queue, y),
        );
        let max_abs = common::max_abs_diff(&got, &want);
        assert_signal(&want, "reference");
        assert!(
            max_abs <= 1e-6,
            "parked weight n={n}: max_abs {max_abs} against the same bytes in the act arena"
        );
    }
    mahbot_rlx_ir::env::unset("RLX_WGPU_MAX_BIND_MB");
}

#[test]
fn a_misaligned_x_window_is_not_read_as_vec4() {
    let Some(dev) = wgpu_device() else {
        return;
    };
    let _counters = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let (k, n) = (256usize, 1024usize);
    let x: Vec<f32> = (0..k)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    for (scheme, w) in [
        (QuantScheme::GgufQ4K, packed(k, n)),
        (
            QuantScheme::GgufQ8_0,
            common::packed_gguf_weight(QuantScheme::GgufQ8_0, k, n),
        ),
    ] {
        let (g, x_in, w_id, y) = one_weight_graph(k, n, 1, w.len(), scheme);
        let arena = Arena::from_plan(&dev.device, &g, &plan_memory_f32_uniform(&g, 16), 0);
        arena.write_bytes_range(&dev.queue, arena.offset(w_id), &w);
        let (x_off, w_off, y_off) = (arena.offset(x_in), arena.offset(w_id), arena.offset(y));
        let mis = x_off + 4;
        assert!(
            mis + x_bytes.len() <= arena.buffer.size() as usize,
            "X's slot needs four spare bytes to shift its window"
        );
        arena.write_bytes_range(&dev.queue, mis, &x_bytes);
        run_dequant_matmul_gguf_gemv_rows(
            &arena,
            &dev.device,
            &dev.queue,
            1,
            k,
            n,
            gguf_scheme_id(scheme),
            mis,
            w_off,
            y_off,
            &mut PassMarks::none(),
            true,
        );
        let via_host = arena.read_f32(&dev.device, &dev.queue, y);
        arena.write_bytes_range(&dev.queue, x_off, &x_bytes);
        run_dequant_matmul_gguf_gemv_rows(
            &arena,
            &dev.device,
            &dev.queue,
            1,
            k,
            n,
            gguf_scheme_id(scheme),
            x_off,
            w_off,
            y_off,
            &mut PassMarks::none(),
            true,
        );
        let on_device = arena.read_f32(&dev.device, &dev.queue, y);
        assert_signal(&on_device, "the aligned reference");
        let max_abs = common::max_abs_diff(&via_host, &on_device);
        let _scale = common::magnitude(&on_device);
        assert!(
            max_abs <= 1e-3,
            "a misaligned X window must not be read as vec4 ({scheme:?}): max_abs {max_abs}"
        );
    }
}
