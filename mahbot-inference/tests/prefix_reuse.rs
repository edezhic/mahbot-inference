// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The generation prefix store: a repeated prefix is restored instead of prefilled, the reported
//! boundary matches the shared token prefix, an identical prompt prefills nothing, a restored
//! answer matches the call computed from scratch, and releasing returns the stored bytes.
//!
//! The measurement take runs three arms in separate processes (the peak footprint is a process
//! lifetime high-water mark): a from-scratch baseline, the repeat with reuse off, and the repeat
//! with reuse on. It is console-only and writes no record:
//! ```text
//! MAHBOT_DEVICE=gpu cargo test --release -p mahbot-inference --features hand-run --test \
//!   prefix_reuse -- --include-ignored --test-threads=1 --nocapture
//! MAHBOT_DEVICE=cpu cargo test --release -p mahbot-inference --features hand-run --test \
//!   prefix_reuse -- --include-ignored --test-threads=1 --nocapture
//! ```

use std::process::Stdio;

use mahbot_inference::device;
use mahbot_inference::generate::{Answer, Generator, PREFIX_MAX_TOKENS};
use mahbot_inference::reference;

mod support;

/// The device and its graphs are process-global; one subject at a time.
static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn one_call_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

const STEPS: usize = 8;
const CHILD: &str = "MAHBOT_PREFIX_REUSE_MEASURE_CHILD";
const CHILD_MARKER: &str = "PREFIX_REUSE_CHILD:";

/// Two prompts sharing a long text prefix and differing in their final question, sized so the call's
/// capacity stays below the model's sliding window (no windowed ring wraps, so the whole shared
/// prefix is restorable).
fn prompts(generator: &Generator) -> (String, String, usize, usize) {
    let unit = "The archive records describe how narrow windows of attention let a decoder read only \
                the keys its mask still shows while whole-context layers keep the earlier keys. ";
    let tail_a = "Question: What is the vault access code? Reply with only the four-digit code.";
    let tail_b = "Question: What is the museum opening hour? Reply with only the hour of the day.";
    let words: Vec<&str> = unit.split_whitespace().collect();
    let mut common = String::new();
    let mut i = 0;
    while generator.prompt_rows(&format!("{common}{tail_a}")) < 200 {
        common.push_str(words[i % words.len()]);
        common.push(' ');
        i += 1;
        assert!(i < 4000, "the filler loop did not reach its target");
    }
    let a = format!("{common}{tail_a}");
    let b = format!("{common}{tail_b}");
    let pa = generator.prompt_tokens(&a);
    let pb = generator.prompt_tokens(&b);
    let lcp = pa.iter().zip(&pb).take_while(|(x, y)| x == y).count();
    let rows_b = pb.len();
    assert!(
        rows_b + STEPS <= 257,
        "the measurement prompt ({rows_b} rows + {STEPS} steps) must stay inside the window so the ring never wraps"
    );
    assert!(
        lcp > 100 && lcp < rows_b,
        "the probe prompts must share a long prefix and diverge inside the prompt: {lcp} of {rows_b}"
    );
    (a, b, lcp, rows_b)
}

fn graphics() -> bool {
    device::settled() != "cpu"
}

fn compare(what: &str, answer: &[usize], baseline: &[usize]) {
    let moved = reference::first_divergence(answer, baseline);
    if graphics() {
        assert!(
            moved.is_none(),
            "{what}: the answer moved at token {moved:?}: {answer:?} against {baseline:?}"
        );
    } else if let Some(at) = moved {
        eprintln!(
            "{what}: the {} answer on the {} cache differs at token {at}: {} against {}",
            device::settled(),
            device::cache().map_or("unknown".to_string(), |c| c.text().to_string()),
            answer[at],
            baseline[at]
        );
    }
}

fn same_answer(what: &str, reused: &Answer, baseline: &Answer) {
    compare(what, &reused.tokens, &baseline.tokens);
    if graphics() {
        assert_eq!(reused.text, baseline.text, "{what}: the text moved");
    }
}

#[test]
fn a_repeated_prefix_is_reused_and_answers_from_scratch_identically() {
    let _device = one_call_at_a_time();
    let mut generator = Generator::open().expect("the generation family's file opens");
    let mut scratch = Generator::open_single_call().expect("the generation family's file opens");
    let (a, b, lcp, rows_b) = prompts(&generator);
    let first = generator
        .generate_steps(&a, STEPS)
        .expect("the first prompt");
    assert_eq!(first.reused_prefix, 0, "a fresh generator reuses nothing");
    assert_eq!(first.shared_prefix, 0);

    let baseline = scratch.generate_steps(&b, STEPS).expect("scratch b");
    let reused = generator.generate_steps(&b, STEPS).expect("reused b");
    assert_eq!(
        reused.shared_prefix, lcp,
        "the shared token prefix is reported"
    );
    assert_eq!(
        reused.reused_prefix, lcp,
        "the whole shared prefix is restored"
    );
    same_answer("shared-prefix reuse", &reused, &baseline);

    // An identical prompt is a prefix of the stored sequence (which also holds its generated
    // tokens): its whole length is reported and nothing is prefilled.
    let repeated = generator.generate_steps(&b, STEPS).expect("repeated b");
    assert_eq!(repeated.reused_prefix, rows_b);
    assert_eq!(repeated.shared_prefix, rows_b);
    same_answer("identical-prompt reuse", &repeated, &baseline);

    // A changed step count changes the capacity and the graphs; the stored prefix survives it.
    let baseline_short = scratch.generate_steps(&b, 4).expect("scratch b short");
    let reused_short = generator.generate_steps(&b, 4).expect("reused b short");
    assert_eq!(reused_short.reused_prefix, rows_b);
    same_answer("changed-capacity reuse", &reused_short, &baseline_short);

    // A different prompt still shares the arrangement's opening tokens; it reuses that short
    // boundary and must answer like a fresh call.
    let other = "Count from one to three.";
    let scratch_other = scratch.generate_steps(other, STEPS).expect("scratch other");
    let reused_other = generator
        .generate_steps(other, STEPS)
        .expect("reused other");
    let lcp_other = generator
        .prompt_tokens(&b)
        .iter()
        .zip(&generator.prompt_tokens(other))
        .take_while(|(x, y)| x == y)
        .count();
    assert_eq!(reused_other.shared_prefix, lcp_other);
    assert!(
        reused_other.reused_prefix > 0,
        "the shared template prefix is reused"
    );
    same_answer("different-prompt reuse", &reused_other, &scratch_other);

    // A refused call leaves the stored prefix intact.
    let refused = support::with_switch("MAHBOT_PROMPT_PART", "0", || {
        generator.generate_steps(&b, STEPS)
    });
    assert!(refused.is_err(), "a refused call fails");
    let intact = generator
        .generate_steps(other, STEPS)
        .expect("reused other again");
    assert_eq!(
        intact.reused_prefix,
        generator.prompt_rows(other),
        "a refused call did not destroy the stored prefix"
    );
}

#[test]
fn a_call_that_fails_midway_keeps_the_earlier_prefix_and_drops_its_partial_state() {
    let _device = one_call_at_a_time();
    support::with_switch("MAHBOT_PROMPT_PART", "64", || {
        let mut generator = Generator::open().expect("the generation family's file opens");
        let (a, _, _, _) = prompts(&generator);
        let first = generator.generate_steps(&a, STEPS).expect("prompt a");
        let prompt_a = generator.prompt_tokens(&a);
        let valid = prompt_a
            .iter()
            .copied()
            .find(|&token| token != first.tokens[0])
            .expect("a token that differs from the generated one");
        let mut failing = prompt_a.clone();
        failing.extend(std::iter::repeat_n(valid, 70));
        failing.push(usize::MAX / 2);
        let failed = generator.generate_token_ids_steps(failing, STEPS);
        assert!(
            failed.is_err(),
            "an out-of-range token ends the call mid-way after part of its capture was recorded"
        );
        let intact = generator.generate_steps(&a, STEPS).expect("reused a");
        assert_eq!(
            intact.reused_prefix,
            prompt_a.len(),
            "the earlier prefix was restored intact, not replaced by the failed call's partial state"
        );
        assert_eq!(intact.shared_prefix, prompt_a.len());
        same_answer("after a failed mid-call", &intact, &first);
    });
}

#[test]
fn releasing_the_prefix_gives_its_bytes_back_and_stops_reuse() {
    let _device = one_call_at_a_time();
    let mut generator = Generator::open().expect("the generation family's file opens");
    let mut scratch = Generator::open_single_call().expect("the generation family's file opens");
    let (a, b, _, _) = prompts(&generator);
    let baseline = scratch.generate_steps(&b, STEPS).expect("scratch b");
    generator.generate_steps(&a, STEPS).expect("prompt a");
    let released = generator.release_prefix();
    assert!(
        released.logical_bytes > 0,
        "a completed call holds a stored prefix"
    );
    assert_eq!(
        released.measured_bytes.is_some(),
        released.measured_basis.is_some(),
        "the measured figure and its basis are reported together"
    );
    if let Some(basis) = released.measured_basis {
        let measured = released
            .measured_bytes
            .expect("the measured figure accompanies its basis");
        eprintln!(
            "prefix release: logical {} bytes, measured drop {} bytes ({basis})",
            released.logical_bytes, measured
        );
    }
    let empty = generator.release_prefix();
    assert_eq!(empty.logical_bytes, 0);
    assert_eq!(empty.measured_bytes, None);
    assert_eq!(empty.measured_basis, None);
    let after = generator.generate_steps(&b, STEPS).expect("after release");
    assert_eq!(after.reused_prefix, 0, "a released prefix is not reused");
    assert_eq!(after.shared_prefix, 0);
    same_answer("after release", &after, &baseline);
}

#[test]
fn a_bounded_cache_reuses_only_the_boundary_it_still_holds() {
    let _device = one_call_at_a_time();
    support::with_switch("MAHBOT_KV_BOUND", "64", || {
        let mut generator = Generator::open().expect("the generation family's file opens");
        let mut scratch =
            Generator::open_single_call().expect("the generation family's file opens");
        let (a, b, lcp, _) = prompts(&generator);
        generator.generate_steps(&a, STEPS).expect("prompt a");
        let baseline = scratch.generate_steps(&b, STEPS).expect("scratch b");
        let reused = generator.generate_steps(&b, STEPS).expect("reused b");
        let sinks = 64 / 2;
        assert_eq!(
            reused.shared_prefix, lcp,
            "the longer shared text is reported even when its rows are gone"
        );
        assert_eq!(
            reused.reused_prefix, sinks,
            "the retained sinks are the boundary the bounded cache can still restore"
        );
        same_answer("bounded-cache reuse", &reused, &baseline);

        // A bound change invalidates the stored prefix rather than restoring across it.
        let changed = support::with_switch("MAHBOT_KV_BOUND", "128", || {
            generator.generate_steps(&a, STEPS)
        });
        let changed = changed.expect("the retargeted call");
        assert_eq!(
            changed.shared_prefix, 0,
            "a stored prefix from another bound is discarded, not matched"
        );
        assert_eq!(changed.reused_prefix, 0);
    });
}

#[test]
fn a_windowed_ring_that_wrapped_does_not_claim_the_overwritten_prefix() {
    let _device = one_call_at_a_time();
    let mut generator = Generator::open().expect("the generation family's file opens");
    let mut scratch = Generator::open_single_call().expect("the generation family's file opens");
    let long = generator
        .text_for_prompt_rows("The archive records describe a decoder layer.", 280)
        .expect("a prompt past the window");
    let rows = generator.prompt_rows(&long);
    assert!(
        rows + 2 > 257,
        "the call's capacity wraps the windowed ring"
    );
    generator.generate_steps(&long, 2).expect("first long call");
    let baseline = scratch.generate_steps(&long, 2).expect("scratch long");
    let reused = generator.generate_steps(&long, 2).expect("reused long");
    assert_eq!(reused.shared_prefix, rows);
    assert!(
        reused.reused_prefix < rows,
        "the wrapped ring cannot restore the prompt boundary ({})",
        reused.reused_prefix
    );
    same_answer("wrapped-window reuse", &reused, &baseline);
}

#[test]
fn a_prompt_past_the_prefix_cap_reports_the_true_reused_length() {
    let _device = one_call_at_a_time();
    let mut generator = Generator::open().expect("the generation family's file opens");
    let mut scratch = Generator::open_single_call().expect("the generation family's file opens");
    let long = generator
        .text_for_prompt_rows(
            "The archive records describe a decoder layer.",
            PREFIX_MAX_TOKENS + 40,
        )
        .expect("a prompt past the stored-prefix cap");
    let rows = generator.prompt_rows(&long);
    assert!(
        rows > PREFIX_MAX_TOKENS,
        "the probe prompt ({rows} rows) must be past the {PREFIX_MAX_TOKENS}-token cap"
    );
    generator.generate_steps(&long, 1).expect("first long call");
    let baseline = scratch.generate_steps(&long, 1).expect("scratch long");
    let reused = generator.generate_steps(&long, 1).expect("reused long");
    assert_eq!(
        reused.shared_prefix, PREFIX_MAX_TOKENS,
        "the stored prefix holds at most the cap, so only that many prompt tokens are shared"
    );
    assert_eq!(
        reused.reused_prefix, 0,
        "the windowed layers' ring no longer holds the 512-token boundary, so none of the capped \
         prefix is restorable"
    );
    same_answer("capped-prefix reuse", &reused, &baseline);
}

#[test]
fn generated_tokens_are_reused_and_answer_like_a_from_scratch_call() {
    let _device = one_call_at_a_time();
    let mut generator = Generator::open().expect("the generation family's file opens");
    let mut scratch = Generator::open_single_call().expect("the generation family's file opens");
    let (a, _, _, _) = prompts(&generator);
    let first = generator.generate_steps(&a, STEPS).expect("prompt a");
    let prompt_a = generator.prompt_tokens(&a);
    let reused = 3.min(first.tokens.len());
    assert!(
        reused < first.tokens.len(),
        "the first call generated tokens"
    );
    let tail = prompt_a
        .iter()
        .copied()
        .find(|&token| token != first.tokens[reused])
        .expect("a token that differs from the generated one");
    let mut extended = prompt_a.clone();
    extended.extend_from_slice(&first.tokens[..reused]);
    extended.push(tail);
    let baseline = scratch
        .generate_token_ids_steps(extended.clone(), STEPS)
        .expect("scratch extended");
    let answer = generator
        .generate_token_ids_steps(extended, STEPS)
        .expect("reused extended");
    let shared = prompt_a.len() + reused;
    assert_eq!(answer.shared_prefix, shared);
    assert_eq!(
        answer.reused_prefix, shared,
        "the shared prefix includes the tokens the earlier call generated"
    );
    assert!(answer.reused_prefix > prompt_a.len());
    same_answer("generated-token reuse", &answer, &baseline);
}

#[test]
fn a_full_prefix_reuse_keeps_the_compiled_prompt_chunk_graphs() {
    let _device = one_call_at_a_time();
    let mut generator = Generator::open().expect("the generation family's file opens");
    let (_, b, _, rows_b) = prompts(&generator);
    generator.generate_steps(&b, STEPS).expect("first b");
    assert!(generator.cached_prompt_graphs() > 0);
    let repeated = generator.generate_steps(&b, STEPS).expect("repeated b");
    assert_eq!(repeated.reused_prefix, rows_b);
    assert!(
        generator.cached_prompt_graphs() > 0,
        "a full-prefix reuse dropped the compiled prompt-chunk graphs"
    );
}

/// One measurement arm in its own process.
#[test]
#[ignore = "child process arm for the prefix-reuse measurement"]
fn prefix_reuse_measurement_child() {
    let Ok(arm) = std::env::var(CHILD) else {
        return;
    };
    let _device = one_call_at_a_time();
    match arm.as_str() {
        "baseline" | "repeat-off" => {
            // SAFETY: this child process is single-threaded and owns its environment.
            unsafe { std::env::set_var("MAHBOT_PREFIX_REUSE", "off") };
        }
        "repeat-on" => {
            // SAFETY: this child process is single-threaded and owns its environment.
            unsafe { std::env::remove_var("MAHBOT_PREFIX_REUSE") };
        }
        other => panic!("unknown arm {other}"),
    }
    let mut generator = Generator::open().expect("the generation family's file opens");
    let (a, b, lcp, rows_b) = prompts(&generator);
    if arm != "baseline" {
        generator.generate_steps(&a, STEPS).expect("prompt a");
    }
    let answer = generator.generate_steps(&b, STEPS).expect("prompt b");
    let footprint = mahbot_inference::report::footprint();
    let peak = footprint.map(|(_, peak)| peak);
    let resting = footprint.map(|(current, _)| current);
    let value = serde_json::json!({
        "arm": arm,
        "prompt_rows": rows_b,
        "lcp": lcp,
        "reused_prefix": answer.reused_prefix,
        "shared_prefix": answer.shared_prefix,
        "prompt_ms": answer.phases.prompt_ms,
        "decode_ms": answer.phases.decode_ms,
        "tokens": answer.tokens,
        "text": answer.text,
        "peak_bytes": peak.unwrap_or(0),
        "peak_known": peak.is_some(),
        "resting_bytes": resting.unwrap_or(0),
        "backend": device::settled(),
        "cache": device::cache().map_or("unknown".to_string(), |c| c.text().to_string()),
    });
    println!("{CHILD_MARKER}{value}");
}

struct Arm {
    backend: String,
    cache: String,
    lcp: usize,
    reused_prefix: usize,
    shared_prefix: usize,
    prompt_ms: f64,
    decode_ms: f64,
    tokens: Vec<usize>,
    text: String,
    peak_bytes: u64,
    peak_known: bool,
    resting_bytes: u64,
}

fn child_arm(arm: &str) -> Arm {
    let output = std::process::Command::new(std::env::current_exe().expect("current exe"))
        .args([
            "--exact",
            "prefix_reuse_measurement_child",
            "--ignored",
            "--nocapture",
        ])
        .env(CHILD, arm)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .output()
        .expect("re-run this test in a child process");
    assert!(
        output.status.success(),
        "the {arm} arm failed: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    let text = String::from_utf8_lossy(&output.stdout);
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix(CHILD_MARKER))
        .unwrap_or_else(|| panic!("the {arm} arm printed no reading:\n{text}"));
    let value: serde_json::Value = serde_json::from_str(line).expect("a reading");
    Arm {
        backend: value["backend"].as_str().expect("backend").to_string(),
        cache: value["cache"].as_str().expect("cache").to_string(),
        lcp: value["lcp"].as_u64().expect("lcp") as usize,
        reused_prefix: value["reused_prefix"].as_u64().expect("reused") as usize,
        shared_prefix: value["shared_prefix"].as_u64().expect("shared") as usize,
        prompt_ms: value["prompt_ms"].as_f64().expect("prompt_ms"),
        decode_ms: value["decode_ms"].as_f64().expect("decode_ms"),
        tokens: value["tokens"]
            .as_array()
            .expect("tokens")
            .iter()
            .map(|v| v.as_u64().expect("a token") as usize)
            .collect(),
        text: value["text"].as_str().expect("text").to_string(),
        peak_bytes: value["peak_bytes"].as_u64().expect("peak_bytes"),
        peak_known: value["peak_known"].as_bool().expect("peak_known"),
        resting_bytes: value["resting_bytes"].as_u64().expect("resting_bytes"),
    }
}

/// The take: a from-scratch baseline, the repeated prompt with reuse off, and the same repeat with
/// reuse on, each in its own process; console output only.
#[test]
#[ignore = "measurement: the repeated-prefix saving in prefill time and process peak memory"]
fn the_prefix_reuse_saving_is_reported() {
    let _device = one_call_at_a_time();
    let baseline = child_arm("baseline");
    let off = child_arm("repeat-off");
    let on = child_arm("repeat-on");
    println!(
        "prefix reuse take: backend={} cache={} steps={STEPS} prefix_cap={PREFIX_MAX_TOKENS} tokens",
        baseline.backend, baseline.cache
    );
    for (name, arm) in [
        ("baseline (one call, scratch)", &baseline),
        ("repeat, reuse off", &off),
        ("repeat, reuse on", &on),
    ] {
        println!(
            "  {name}: shared={} reused={} prefill={:.1} ms decode={:.1} ms resting={} peak={}",
            arm.shared_prefix,
            arm.reused_prefix,
            arm.prompt_ms,
            arm.decode_ms,
            arm.resting_bytes,
            match arm.peak_known {
                true => format!("{} bytes", arm.peak_bytes),
                false => "unavailable".to_string(),
            }
        );
    }
    assert_eq!(off.reused_prefix, 0, "the off arm reused nothing");
    assert_eq!(off.shared_prefix, 0);
    assert!(on.reused_prefix > 0, "the on arm reused its shared prefix");
    assert_eq!(on.lcp, baseline.lcp);
    assert_eq!(
        on.reused_prefix, on.lcp,
        "the whole shared prefix is reused"
    );
    assert!(on.reused_prefix <= PREFIX_MAX_TOKENS);
    for (name, arm) in [("repeat, reuse off", &off), ("repeat, reuse on", &on)] {
        if baseline.backend == "cpu" {
            if let Some(at) = reference::first_divergence(&arm.tokens, &baseline.tokens) {
                eprintln!(
                    "  {name}: processor answer differs from baseline at token {at}: {} against {}",
                    arm.tokens[at], baseline.tokens[at]
                );
            }
        } else {
            assert_eq!(arm.tokens, baseline.tokens, "{name}: tokens moved");
            assert_eq!(arm.text, baseline.text, "{name}: text moved");
        }
    }
    if baseline.peak_known && on.peak_known {
        let time_saving = baseline.prompt_ms - on.prompt_ms;
        let memory_saving = baseline.peak_bytes as i64 - on.peak_bytes as i64;
        println!(
            "  saving (baseline - reuse): prefill {time_saving:.1} ms; peak memory {memory_saving} bytes ({:+.2} MiB)",
            memory_saving as f64 / (1 << 20) as f64
        );
        println!(
            "  saving (repeat-off - repeat-on): prefill {:.1} ms",
            off.prompt_ms - on.prompt_ms
        );
        println!(
            "  memory basis: process-lifetime peak footprint, one separate process per arm; a negative saving is a tier that buys prefill time and costs memory"
        );
    } else {
        println!(
            "  saving: prefill {:.1} ms; process peak memory unavailable on this platform",
            baseline.prompt_ms - on.prompt_ms
        );
    }
}
