// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The generation call against the published file: the graphics answer is the pinned witness, and
//! the processor's answer is reported where it first differs rather than failed.

use mahbot_inference::generate::{Generator, Mode};
use mahbot_inference::stand::{GENERATION_PROMPT, GENERATION_STEPS};
use mahbot_inference::{device, reference};

/// The device and the route counters it feeds are process-global, so the two calls here must not run
/// at once whatever `--test-threads` says: a call would count another's projections.
static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn one_call_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[test]
fn the_generation_call_answers_the_pinned_tokens() {
    let _device = one_call_at_a_time();
    let mut generator = Generator::open().expect("the generation family's file opens");
    mahbot_rlx_wgpu::gguf_gpu::reset_route_counts();
    let answer = generator
        .generate_steps(GENERATION_PROMPT, GENERATION_STEPS)
        .expect("a generation");
    assert_eq!(
        answer.tokens.len(),
        GENERATION_STEPS,
        "the row asks for a fixed number of decode steps and the end marker does not shorten it"
    );
    assert!(!answer.text.is_empty(), "the tokens decode to text");
    let moved = reference::first_divergence(&answer.tokens, reference::STAND_GENERATION_TOKENS);
    // The pin is the half-width cache's answer; the processor's arithmetic and the 32-bit reference
    // arm both legitimately differ from it, so a moved token there is reported, not failed.
    if device::settled() == "cpu" || device::wide_cache().expect("a cache width") {
        if let Some(at) = moved {
            eprintln!(
                "the {}'s answer differs at token {at}: {} against the pinned {}",
                device::settled(),
                answer.tokens[at],
                reference::STAND_GENERATION_TOKENS[at]
            );
        }
    } else {
        assert!(
            moved.is_none(),
            "the answer moved at token {moved:?}: {:?} against {:?}",
            answer.tokens,
            reference::STAND_GENERATION_TOKENS
        );
        assert_eq!(
            reference::sha256_hex(answer.text.as_bytes()),
            reference::STAND_GENERATION_TEXT_SHA256,
            "the text the pinned tokens decode to"
        );
        // The route of every 8-bit projection, at the size it is taken at: the prompt pass's 153
        // multi-row projections on the device's grouped GEMM (whichever tile serves it), the one-row
        // ones on the per-row GEMV (the head once, then 154 a step for 128 steps), and none on the
        // host or the scratch arm — the reservation the prompt arena used to book admitted the
        // grouped route and nothing may have traded it away.
        let routes = mahbot_rlx_wgpu::gguf_gpu::route_counts();
        assert_eq!(
            (routes.grouped + routes.coop, routes.per_row),
            (153u64, 1 + 154 * GENERATION_STEPS as u64),
            "the projections' routes moved: {routes:?}"
        );
        assert_eq!(
            (routes.host, routes.scratch, routes.q1_0_gemm),
            (0, 0, 0),
            "no packed multiply fell off the device: {routes:?}"
        );
    }
    let first = generator
        .generate(GENERATION_PROMPT, 8, Mode::Sample { seed: 7 })
        .expect("a sampled generation");
    let second = generator
        .generate(GENERATION_PROMPT, 8, Mode::Sample { seed: 7 })
        .expect("a sampled generation");
    assert_eq!(first.tokens, second.tokens, "the seed is the take");
    assert_eq!(
        first.tokens.len(),
        8,
        "a sample stops at its bound or its marker"
    );
}

/// The long call: a prompt past the window, a fixed short generation, and the pinned answer. This is
/// the only call that reaches a windowed layer's ring — the decode steps read a plane of the window's
/// slots, so their sums arrive in the plane's order rather than the prompt's — and the row above is
/// the below-window check that its arrangement did not move either.
#[test]
fn the_long_call_answers_the_pinned_tokens() {
    let _device = one_call_at_a_time();
    let prompt = reference::LONG_CALL_PARAGRAPH.repeat(reference::LONG_CALL_REPEATS);
    let mut generator = Generator::open().expect("the generation family's file opens");
    // The bound is what this call exists to exercise, so the answer below must be the bounded
    // walk's: on the graphics path each of the five windowed layers takes the band kernel's
    // causal-window form, and a call that fell back would answer the same tokens without it.
    mahbot_rlx_wgpu::kernels::reset_attention_route_counts();
    let answer = generator
        .generate_steps(&prompt, reference::LONG_CALL_STEPS)
        .expect("a long generation");
    if device::settled() != "cpu" {
        let routes = mahbot_rlx_wgpu::kernels::attention_route_counts();
        assert_eq!(
            routes.band, 5,
            "the long call's five windowed layers take the bounded band form: {routes:?}"
        );
    }
    assert_eq!(
        answer.tokens.len(),
        reference::LONG_CALL_STEPS,
        "the call asks for a fixed number of decode steps and the end marker does not shorten it"
    );
    let moved = reference::first_divergence(&answer.tokens, reference::LONG_CALL_TOKENS);
    // The pin is the half-width cache's answer; the processor and the 32-bit reference arm are
    // reported where they differ, not failed.
    if device::settled() == "cpu" || device::wide_cache().expect("a cache width") {
        if let Some(at) = moved {
            eprintln!(
                "the {}'s long-call answer differs at token {at}: {} against the pinned {}",
                device::settled(),
                answer.tokens[at],
                reference::LONG_CALL_TOKENS[at]
            );
        }
    } else {
        assert!(
            moved.is_none(),
            "the long call's answer moved at token {moved:?}: {:?} against {:?}",
            answer.tokens,
            reference::LONG_CALL_TOKENS
        );
        assert_eq!(
            reference::sha256_hex(answer.text.as_bytes()),
            reference::LONG_CALL_TEXT_SHA256,
            "the text the long call's pinned tokens decode to"
        );
    }
    // The same call twice is the same answer: the window's bound is a read, not a sample.
    let again = generator
        .generate_steps(&prompt, reference::LONG_CALL_STEPS)
        .expect("a second long generation");
    assert_eq!(
        again.tokens, answer.tokens,
        "the long call answers the same tokens every time"
    );
}
