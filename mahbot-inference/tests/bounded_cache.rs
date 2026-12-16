// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The bounded whole-context cache measured against the full cache at the same prompt length and
//! backend: bytes per context row, the first token divergence, the answer digest, a long-range
//! recall probe and decode time per token.
//!
//! The take is console-only and writes no record. Run it on one backend at a time (the device is
//! process-global), with the stand's A/B arms unset:
//! ```text
//! MAHBOT_DEVICE=gpu cargo test -p mahbot-inference --features hand-run --test bounded_cache -- \
//!   --include-ignored --test-threads=1 --nocapture
//! MAHBOT_DEVICE=cpu cargo test -p mahbot-inference --features hand-run --test bounded_cache -- \
//!   --include-ignored --test-threads=1 --nocapture
//! ```
//! The bounded arm forces `MAHBOT_KV_BOUND` below the prompt length; the unbounded arm runs the
//! same prompt with the full-cache figures and the default ceiling. `MAHBOT_BOUNDED_LENGTHS` and
//! `MAHBOT_BOUNDED_KEEP` shorten or retarget the take for a smoke run.

use std::sync::Arc;

use mahbot_inference::generate::{Answer, Footprint, Generator, RetentionRule};
use mahbot_inference::loader::Model;
use mahbot_inference::{device, graphs, guard, reference};

mod support;

/// One prompt length's take: the full cache and the cache bounded to `KEEP`.
const LENGTHS: [usize; 2] = [16_384, 32_768];
/// The whole-context rows the bounded arm forces; well below both prompt lengths.
const KEEP: usize = 4_096;
/// Generated tokens per take: enough for a retrieval answer and a divergence to show.
const STEPS: usize = 160;
/// The fact the answer has to retrieve, placed well back in the long prompt.
const FACT: &str = "The vault access code is 5931.";
const NEEDLE: &str = "5931";
const QUESTION: &str =
    "Question: What is the vault access code? Reply with only the four-digit code.";
const FILLER: &str = "The archive records describe how narrow windows of attention let a decoder \
     read only the keys its mask still shows while whole-context layers keep the earlier keys. ";

fn lengths() -> Vec<usize> {
    match std::env::var("MAHBOT_BOUNDED_LENGTHS") {
        Ok(raw) => raw
            .split(',')
            .map(|part| part.trim().parse::<usize>().expect("a prompt length"))
            .collect(),
        Err(_) => LENGTHS.to_vec(),
    }
}

fn keep() -> usize {
    match std::env::var("MAHBOT_BOUNDED_KEEP") {
        Ok(raw) => raw.trim().parse::<usize>().expect("a kept-row count"),
        Err(_) => KEEP,
    }
}

/// The unbounded arm is only a baseline on the shipped screening defaults: a custom arm or a
/// changed ceiling screens the take, and a smaller adapter's binding limit would silently make
/// the "full" arm bounded instead.
fn assert_unbounded_screening() {
    for arm in mahbot_inference::screening_arm_names() {
        assert!(
            std::env::var_os(arm).is_none(),
            "unset the screening arm {arm} before the bounded-cache take"
        );
    }
    assert_eq!(
        guard::max_rss_mib().expect("the ceiling parses"),
        guard::DEFAULT_MAX_RSS_MIB,
        "unset MAHBOT_MAX_RSS_MIB to run the unbounded arm at the default ceiling"
    );
    assert_eq!(
        guard::timeout_secs().expect("the stall bound parses"),
        guard::DEFAULT_TIMEOUT_SECS,
        "unset MAHBOT_TIMEOUT_SECS to run the take at the default stall bound"
    );
    assert_eq!(
        guard::max_swap_growth_mib().expect("the swap bound parses"),
        guard::MAX_SWAP_GROWTH_MIB,
        "unset MAHBOT_STAND_MAX_SWAP_MIB to run the take at the default swap bound"
    );
}

/// A prompt whose arrangement reaches as close to `target` tokens as whole words allow, with the
/// fact a quarter of the way in and the question at the end — far enough from both the head and
/// the tail that a full cache still holds it while sink+recent drops it.
fn probe_text(builder: &Generator, target: usize) -> String {
    let words: Vec<&str> = FILLER.split_whitespace().collect();
    let text = |count: usize| {
        let before = count / 4;
        let mut out = String::new();
        for i in 0..before {
            if i > 0 {
                out.push(' ');
            }
            out.push_str(words[i % words.len()]);
        }
        out.push(' ');
        out.push_str(FACT);
        for i in before..count {
            out.push(' ');
            out.push_str(words[i % words.len()]);
        }
        out.push(' ');
        out.push_str(QUESTION);
        out
    };
    let floor = builder.prompt_rows(&text(0));
    assert!(
        target >= floor,
        "a {target}-row prompt is below the {floor}-row floor"
    );
    let (mut lo, mut hi) = (0usize, 1usize);
    while builder.prompt_rows(&text(hi)) <= target {
        lo = hi;
        hi *= 2;
    }
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if builder.prompt_rows(&text(mid)) <= target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    text(lo)
}

struct Take {
    tokens: Vec<usize>,
    text: String,
    phases: mahbot_inference::generate::Phases,
    footprint: Footprint,
}

fn take(prompt: &str, keep_rows: Option<usize>) -> Take {
    let run = || {
        let mut generator = Generator::open().expect("the generation family's file opens");
        let answer: Answer = generator
            .generate_steps(prompt, STEPS)
            .expect("a generation");
        let taken = Take {
            tokens: answer.tokens,
            text: answer.text,
            phases: answer.phases,
            footprint: answer.footprint,
        };
        drop(generator);
        mahbot_inference::release_process_memory();
        taken
    };
    match keep_rows {
        Some(rows) => support::with_switch("MAHBOT_KV_BOUND", &rows.to_string(), run),
        None => {
            assert!(
                std::env::var_os("MAHBOT_KV_BOUND").is_none(),
                "unset MAHBOT_KV_BOUND for the unbounded baseline"
            );
            let taken = run();
            assert_eq!(
                taken.footprint.rule(),
                RetentionRule::Full,
                "the unbounded arm did not run the full-cache rule"
            );
            assert_eq!(
                taken.footprint.dropped_rows, 0,
                "the unbounded arm dropped {}",
                taken.footprint.dropped_rows
            );
            assert_eq!(
                taken.footprint.bound_rows, taken.footprint.capacity,
                "the unbounded arm was bounded to {} of {} rows",
                taken.footprint.bound_rows, taken.footprint.capacity
            );
            taken
        }
    }
}

fn recall(take: &Take) -> bool {
    take.text.contains(NEEDLE)
}

#[test]
#[ignore = "measurement: the bounded cache against the full cache at long prompts"]
fn the_bounded_cache_trades_keys_measurably() {
    assert_unbounded_screening();
    let lengths = lengths();
    let keep_rows = keep();
    let builder = Generator::open().expect("the generation family's file opens");
    let prompts: Vec<(usize, usize, String)> = lengths
        .iter()
        .map(|&rows| {
            let prompt = probe_text(&builder, rows);
            (rows, builder.prompt_rows(&prompt), prompt)
        })
        .collect();
    let control_text = format!("{FACT} {QUESTION}");
    let control_rows = builder.prompt_rows(&control_text);
    drop(builder);
    let control = take(&control_text, None);
    let model = Arc::new(Model::open_lfm3().expect("the generation family's file opens"));
    let plan = graphs::Lfm3Plan::of(model.lfm3()).expect("the plan");
    let cache = device::cache().expect("a cache representation");
    let form = graphs::PlaneForm::of(cache, plan.hkv, model.lfm3().head_dim);
    let row_bytes = plan
        .layers
        .iter()
        .filter(|sides| matches!(sides, graphs::Lfm3Sides::Attention { window: None, .. }))
        .count() as u64
        * 2
        * (form.row_elems * form.dtype.size_bytes()) as u64;
    let whole_context_bytes = |bound: usize| row_bytes * (bound + 1) as u64;
    println!(
        "bounded cache take: backend={} cache={} keep={keep_rows} steps={STEPS} row_bytes={row_bytes}",
        device::settled(),
        cache.text()
    );
    println!(
        "recall control: rows={control_rows} recall={} text_sha256={} text={:?}",
        recall(&control),
        reference::sha256_hex(control.text.as_bytes()),
        control.text,
    );
    assert!(
        recall(&control),
        "the short control did not retrieve `{NEEDLE}`; the probe cannot state quality"
    );
    for (target, prompt_rows, prompt) in prompts {
        let full = take(&prompt, None);
        let bounded = take(&prompt, Some(keep_rows));
        if prompt_rows > keep_rows {
            assert_eq!(
                bounded.footprint.bound_rows, keep_rows,
                "the bounded arm kept {} rows instead of the forced {keep_rows}",
                bounded.footprint.bound_rows
            );
            assert_eq!(
                bounded.footprint.rule(),
                RetentionRule::SinkRecent,
                "the bounded arm did not apply the sink+recent rule"
            );
            assert!(
                bounded.footprint.dropped_rows > 0 && bounded.footprint.bounded(),
                "the bounded arm dropped no keys at {prompt_rows} prompt rows with keep={keep_rows}"
            );
        }
        let divergence = reference::first_divergence(&bounded.tokens, &full.tokens);
        let arithmetic =
            divergence.is_some() && bounded.footprint.bound_rows != full.footprint.bound_rows;
        println!(
            "— length {target}: prompt_rows={prompt_rows} context={} —",
            bounded.footprint.capacity
        );
        println!(
            "  full: rule={} bound={} kept={} dropped={} state={} whole_context_bytes={} \
             per_token_ms={:.3} prompt_ms={:.1} sha256={} recall={}",
            full.footprint.rule().name(),
            full.footprint.bound_rows,
            full.footprint.kept_rows,
            full.footprint.dropped_rows,
            full.footprint.state,
            whole_context_bytes(full.footprint.bound_rows),
            full.phases.per_token_ms(),
            full.phases.prompt_ms,
            reference::sha256_hex(full.text.as_bytes()),
            recall(&full),
        );
        println!(
            "  bounded: rule={} bound={} kept={} dropped={} state={} \
             whole_context_bytes={} bytes_per_context_row={:.1} per_token_ms={:.3} prompt_ms={:.1} \
             sha256={} recall={}",
            bounded.footprint.rule().name(),
            bounded.footprint.bound_rows,
            bounded.footprint.kept_rows,
            bounded.footprint.dropped_rows,
            bounded.footprint.state,
            whole_context_bytes(bounded.footprint.bound_rows),
            whole_context_bytes(bounded.footprint.bound_rows) as f64
                / bounded.footprint.capacity as f64,
            bounded.phases.per_token_ms(),
            bounded.phases.prompt_ms,
            reference::sha256_hex(bounded.text.as_bytes()),
            recall(&bounded),
        );
        println!(
            "  first_divergence={} arithmetic_possible={} bounded_tokens={} full_tokens={}",
            divergence.map_or("none".to_string(), |at| {
                format!(
                    "token {at} (bounded={}, full={})",
                    bounded
                        .tokens
                        .get(at)
                        .copied()
                        .map_or("none".to_string(), |t| t.to_string()),
                    full.tokens
                        .get(at)
                        .copied()
                        .map_or("none".to_string(), |t| t.to_string()),
                )
            }),
            if arithmetic { "yes" } else { "no" },
            bounded.tokens.len(),
            full.tokens.len(),
        );
    }
}
