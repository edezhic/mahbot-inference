// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Natalya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fixtures shared by the CPU backend's kernel tests.
#![allow(dead_code)] // every binary that includes this module uses a subset of it
use mahbot_rlx_gguf::GgmlType;

pub mod attn;

pub fn max_rel_err(got: &[f32], want: &[f32]) -> f32 {
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0, f32::max)
}

fn median(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut v: Vec<f64> = values.into_iter().collect();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

pub fn packed(ggml: GgmlType, k: usize, n: usize, seed: usize) -> Vec<u8> {
    let w: Vec<f32> = (0..k * n)
        .map(|i| {
            let s = ((i + seed * 7) as f32 * 0.017).sin();
            if i % 137 == 0 { 9.0 * s } else { s }
        })
        .collect();
    mahbot_rlx_gguf::quantize(&w, ggml).expect("pack test weight")
}

pub fn activation(k: usize) -> Vec<f32> {
    (0..k)
        .map(|i| {
            let s = (i as f32 * 0.031).cos();
            if i % 61 == 0 { 12.0 * s } else { s }
        })
        .collect()
}
