// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The generation call against the published file: the shipped cache's answer is the pinned witness,
//! and every other arm — the processor, the half-width cache, the exact 32-bit reference — is
//! reported where it first differs rather than failed. The quality figures this model has in the
//! tree are printed here too: how far the shipped answer moved from the half-width pin, the text it
//! decodes to, and the smallest gap between its largest logit and the next.

use mahbot_inference::generate::{Generator, Mode};
use mahbot_inference::stand::{GENERATION_PROMPT, GENERATION_STEPS};
use mahbot_inference::{device, reference};

mod support;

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
    assert_eq!(answer.phases.steps, GENERATION_STEPS);
    assert!(
        answer.phases.prompt_ms > 0.0 && answer.phases.decode_ms > 0.0,
        "the prompt pass and the decoded steps each took time: {:?}",
        answer.phases
    );
    let footprint = answer.footprint;
    assert_eq!(
        footprint.prompt_rows + GENERATION_STEPS,
        footprint.capacity,
        "the capacity covers the prompt and its decode steps: {footprint:?}"
    );
    assert!(
        footprint.weights > 0
            && footprint.state > 0
            && footprint.prompt_graph > 0
            && footprint.step_graph > 0
            && footprint.prompt_host > 0,
        "every memory figure is stated: {footprint:?}"
    );
    // The lever builds a prompt near its target without editing the row's fixed prompt.
    let longer = generator
        .text_for_prompt_rows(GENERATION_PROMPT, 131)
        .expect("a longer prompt");
    let rows = generator.prompt_rows(&longer);
    assert!(
        rows <= 131 && rows + 4 >= 131,
        "the longer arrangement asks for 131 tokens and comes to {rows}"
    );
    let context = generator.context();
    assert!(
        context > 4096,
        "the bound follows the file's declared context ({context}), not the old constant"
    );
    let longer = generator
        .text_for_prompt_rows(GENERATION_PROMPT, 4097)
        .expect("a prompt past the old 4096 constant is served by the declared context");
    let longer_rows = generator.prompt_rows(&longer);
    assert!(
        longer_rows <= 4097 && longer_rows + 4 >= 4097,
        "the longer arrangement comes to {longer_rows} rows"
    );
    assert!(
        generator
            .text_for_prompt_rows(GENERATION_PROMPT, context)
            .is_err(),
        "a prompt at the declared context is refused, naming the declaration"
    );
    assert!(
        generator
            .text_for_prompt_rows(GENERATION_PROMPT, usize::MAX)
            .is_err(),
        "an absurd target is refused rather than overflowing the bound"
    );
    let cache = device::cache().expect("a cache representation");
    let shipped = device::settled() != "cpu"
        && cache == device::Cache::Packed
        && std::env::var_os("MAHBOT_PROMPT_PART").is_none();
    quality(&answer, cache);
    let moved = reference::first_divergence(&answer.tokens, reference::STAND_GENERATION_TOKENS);
    // The pin is the shipped packed cache's answer; the processor's arithmetic, the half-width cache
    // and the 32-bit reference all legitimately differ from it, so a moved token there is reported,
    // not failed.
    if !shipped {
        if let Some(at) = moved {
            eprintln!(
                "the {}'s answer on the {} cache differs at token {at}: {} against the pinned {}",
                device::settled(),
                cache.text(),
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
    let repeat = generator
        .generate_steps(GENERATION_PROMPT, GENERATION_STEPS)
        .expect("a repeated generation");
    assert_eq!(
        repeat.tokens, answer.tokens,
        "the short call answers the same tokens every time"
    );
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

/// The quality figures, printed for whichever arm this take is: where the answer first moved from the
/// half-width cache's, the digest of the text it decodes to, and the smallest gap between the largest
/// logit and the next over the steps the pin covers. A worse number is still the number.
fn quality(answer: &mahbot_inference::generate::Answer, cache: device::Cache) {
    let against = reference::first_divergence(&answer.tokens, reference::HALF_GENERATION_TOKENS);
    let steps = answer
        .tokens
        .len()
        .min(reference::HALF_GENERATION_TOKENS.len());
    let margin = answer.margins[..steps]
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);
    let at = answer.margins[..steps]
        .iter()
        .position(|m| *m == margin)
        .unwrap_or_default();
    eprintln!(
        "{} on the {} cache: first divergence from the half-width pin {}, text sha256 {}, smallest \
         top-1/top-2 margin {margin:.6} at step {at} of {steps}",
        device::settled(),
        cache.text(),
        against.map_or("none".to_string(), |at| format!("at token {at}")),
        reference::sha256_hex(answer.text.as_bytes()),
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
    // The bound is what this call exists to exercise: the prompt is split into batched chunks, the
    // windowed layers take their dense multi-row form inside a chunk, and the decode steps take the
    // single-row form against the resident planes.
    mahbot_rlx_wgpu::kernels::reset_attention_route_counts();
    let answer = generator
        .generate_steps(&prompt, reference::LONG_CALL_STEPS)
        .expect("a long generation");
    if device::settled() != "cpu" {
        let routes = mahbot_rlx_wgpu::kernels::attention_route_counts();
        let part = answer.footprint.part_rows;
        let remainder = answer.footprint.prompt_rows % part;
        let multi_row_chunks =
            (answer.footprint.prompt_rows / part) as u64 + u64::from(remainder > 1);
        assert_eq!(
            routes.decomposed,
            11 * multi_row_chunks,
            "every prompt chunk of more than one row takes the dense multi-row form in its eleven \
             attention layers: {routes:?}"
        );
        let decode_chunks = u64::from(remainder == 1);
        assert_eq!(
            routes.decode,
            (reference::LONG_CALL_STEPS as u64 + decode_chunks) * 11,
            "its eight decode steps and any one-row remainder chunk take the decode form: \
             {routes:?}"
        );
    }
    assert_eq!(
        answer.tokens.len(),
        reference::LONG_CALL_STEPS,
        "the call asks for a fixed number of decode steps and the end marker does not shorten it"
    );
    assert_eq!(
        answer.footprint.prompt_rows + reference::LONG_CALL_STEPS,
        answer.footprint.capacity,
        "the long call's capacity covers its prompt and steps: {:?}",
        answer.footprint
    );
    assert!(
        answer.footprint.prompt_rows > 256,
        "the long prompt is past the family's window: {:?}",
        answer.footprint
    );
    assert!(
        answer.footprint.state > 0
            && answer.footprint.prompt_host > 0
            && answer.phases.per_token_ms() > 0.0,
        "the long call states its cache, host prompt work and per-token time: {:?} / {:?}",
        answer.footprint,
        answer.phases
    );
    let cache = device::cache().expect("a cache representation");
    let shipped = device::settled() != "cpu"
        && cache == device::Cache::Packed
        && std::env::var_os("MAHBOT_PROMPT_PART").is_none();
    let moved = reference::first_divergence(&answer.tokens, reference::LONG_CALL_TOKENS);
    // The pin is the shipped packed cache's answer; every other arm is reported where it differs.
    if !shipped {
        if let Some(at) = moved {
            eprintln!(
                "the {}'s long-call answer on the {} cache differs at token {at}: {} against the \
                 pinned {}",
                device::settled(),
                cache.text(),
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
    // The fixed split and a single whole-prompt chunk agree: the remainder chunk carries every
    // earlier row and state into its own graph rather than reading zeroed resident planes.
    if std::env::var_os("MAHBOT_PROMPT_PART").is_none() {
        let whole = support::with_switch("MAHBOT_PROMPT_PART", "1024", || {
            generator
                .generate_steps(&prompt, reference::LONG_CALL_STEPS)
                .expect("a single-chunk long generation")
        });
        assert_eq!(
            whole.tokens, answer.tokens,
            "the fixed 256-row split and a single-chunk prompt split agree"
        );
    }
}
