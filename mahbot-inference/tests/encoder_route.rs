// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The encoder's per-block fused and split routes agree, and the packed multiply count is the one the block takes.

use mahbot_inference::graphs;
use mahbot_inference::listen::{GROUP, MEL_FRAMES, PAIR};
use mahbot_inference::loader::{Pair, Role};

mod support;

use support::{PER_BLOCK_FUSED, PER_BLOCK_SPLIT, packed_multiplies};

/// The steps of one kind in a compiled schedule, counted.
fn steps(names: &[&'static str], kind: &str) -> usize {
    names.iter().filter(|name| **name == kind).count()
}

#[test]
fn every_encoder_block_takes_one_wide_projection() {
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
        return;
    }
    mahbot_inference::device::pin_gpu();
    let pair = match Pair::of_role(Role::Recognition) {
        Ok(pair) => pair,
        Err(error) => {
            eprintln!("skipped: {error:#} — the encoder's route was not checked");
            return;
        }
    };
    let blocks = pair.sound.clip().layers;
    // Each graph is built and compiled in turn, never two builds before one compile:
    // the build's weight records (`emit`) live for the one compile that follows, and a
    // second build in between replaces them — the encoder's host f32 weights would then
    // have no resolvable bytes and the compile refuses rather than run on zeros.
    let cases: [(
        &str,
        fn(&Pair) -> anyhow::Result<mahbot_inference::flow::BuiltModel>,
    ); 2] = [
        ("the wake window's whole encoder", |pair| {
            graphs::asr_encoder(pair.sound.clone(), MEL_FRAMES, 1)
        }),
        ("the batching tail, sixteen windows in one pass", |pair| {
            graphs::asr_encoder_tail(pair.sound.clone(), MEL_FRAMES, GROUP)
        }),
    ];
    for (label, build) in cases {
        let built = build(&pair).expect("the encoder builds");
        let compiled = graphs::Compiled::new(built).expect("the encoder compiles");
        let names = compiled
            .schedule_step_names()
            .expect("the wgpu backend exposes its schedule");
        let multiplies = packed_multiplies(&names);
        assert_eq!(
            multiplies,
            blocks * PER_BLOCK_FUSED,
            "{label}: {blocks} blocks of {PER_BLOCK_FUSED} packed multiplies is {}; {} means the \
             blocks fell back to three separate projections, or the file's q/k/v can no longer \
             share one blob",
            blocks * PER_BLOCK_FUSED,
            blocks * PER_BLOCK_SPLIT,
        );
    }
}

/// The conv front's route at one window and at the pair's two: the panel gather and the
/// multiply that consumes it, counted on the product's whole encoder.
#[test]
fn the_conv_front_keeps_its_panel_route_at_the_pairs_batch() {
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
        return;
    }
    if support::skip_on_bisect("RLX_WGPU_IM2COL_PANEL_BYTES") {
        return;
    }
    mahbot_inference::device::pin_gpu();
    let pair = match Pair::of_role(Role::Recognition) {
        Ok(pair) => pair,
        Err(error) => {
            eprintln!("skipped: {error:#} — the conv front's route was not checked");
            return;
        }
    };
    let encoder_steps = |batch| {
        let built =
            graphs::asr_encoder(pair.sound.clone(), MEL_FRAMES, batch).expect("the encoder builds");
        let compiled = graphs::Compiled::new(built).expect("the encoder compiles");
        let names = compiled
            .schedule_step_names()
            .expect("the wgpu backend exposes its schedule");
        (
            steps(&names, "im2col_gpu"),
            steps(&names, "matmul"),
            steps(&names, "conv2d"),
        )
    };
    let one = encoder_steps(1);
    let two = encoder_steps(PAIR);
    assert_eq!(
        (one.0, one.2),
        (2, 1),
        "batch 1: convs 2 and 3 gather their panels and conv 1 is under the K floor and reads \
         the direct kernel: {one:?}",
    );
    assert_eq!(
        (two.0, two.2),
        (3, 1),
        "batch {PAIR}: conv 2's panel is 2·4320·608·4 = 21 012 480 B, over the 16 MiB budget, \
         so it gathers in two chunks of 320 + 288 columns and conv 3 stays one chunk — three \
         gathers and still one direct conv: {two:?}",
    );
    assert_eq!(
        two.1 - one.1,
        1,
        "the pair's extra gather is consumed by exactly one more multiply and nothing else in \
         the encoder moved: {one:?} against {two:?}",
    );
}
