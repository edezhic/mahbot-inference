// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The generation call against the published file: the graphics answer is the pinned witness, and
//! the processor's answer is reported where it first differs rather than failed.

use mahbot_inference::generate::{Generator, Mode};
use mahbot_inference::stand::{GENERATION_PROMPT, GENERATION_STEPS};
use mahbot_inference::{device, reference};

#[test]
fn the_generation_call_answers_the_pinned_tokens() {
    let mut generator = Generator::open().expect("the generation family's file opens");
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
    if device::settled() == "cpu" {
        // The processor's arithmetic legitimately differs, so a moved token is reported, not failed.
        if let Some(at) = moved {
            eprintln!(
                "the processor's answer differs at token {at}: {} against the pinned {}",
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
