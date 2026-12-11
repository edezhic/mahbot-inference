// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use mahbot_inference::graphs;
use mahbot_inference::loader::{Pair, Role};
use std::sync::Arc;

use crate::support;

/// Two rows, so the causal attention is not degenerate.
const ROWS: usize = 2;

/// Relative to the row's largest element: another summation order, never another operation.
const VALUE_BAR: f32 = 1e-5;

/// One arm: the first block with the attention input joined or separate; `None` when the
/// file cannot emit that form.
fn arm(pair: &Arc<Pair>, fuse: graphs::AttentionFuse) -> Option<Vec<Vec<f32>>> {
    let cfg = pair.body.config().clone();
    let built = support::body_graph(pair, fuse, 1, ROWS, false)?;
    let mut runner = graphs::Runner::compile(built).expect("compile the layer");
    let input: Vec<f32> = (0..ROWS * cfg.d)
        .map(|i| ((i as f32) * 0.0007).sin())
        .collect();
    let mut cos = vec![1.0f32; ROWS * cfg.head_dim / 2];
    let mut sin = vec![0.0f32; ROWS * cfg.head_dim / 2];
    cos[cfg.head_dim / 2..].fill(0.5);
    sin[cfg.head_dim / 2..].fill(0.866_025_4);
    Some(runner.run(&[
        ("x".to_string(), input),
        ("cos".to_string(), cos),
        ("sin".to_string(), sin),
    ]))
}

#[test]
#[ignore = "needs the installed model directory and a wgpu adapter"]
fn the_body_layer_reads_the_same_values_with_q_and_k_joined_or_separate() {
    let Some(pair) = support::pair_of(Role::Recognition) else {
        return;
    };
    let (Some(fused), Some(separate)) = (
        arm(&pair, graphs::AttentionFuse::Qk),
        arm(&pair, graphs::AttentionFuse::Separate),
    ) else {
        eprintln!("skipped: the recognition file cannot emit both attention forms");
        return;
    };
    assert_eq!(
        fused.len(),
        separate.len(),
        "both arms publish the stage's outputs: the hidden rows and the cache rows"
    );
    for (index, (a, b)) in fused.iter().zip(&separate).enumerate() {
        assert_eq!(
            a.len(),
            b.len(),
            "output {index}: the two arms' widths differ"
        );
        assert!(
            a.iter().chain(b).any(|v| *v != 0.0),
            "output {index} is zero in both arms: the comparison would be vacuous"
        );
        let largest = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let scale = b.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(
            largest <= VALUE_BAR * scale,
            "output {index}: joining q and k moved the layer's values (largest difference \
             {largest:e} against a largest element of {scale:e})"
        );
    }
}
