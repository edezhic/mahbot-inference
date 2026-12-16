// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The processor's multi-row packed multiply, twice over: what the arm costs on the product's own
//! weights, and what the pinned 318 s recording reads with it and without it.
//!
//! The first check is the kernel's gate. On the recognition pair's widest packed Q4_K and Q6_K
//! linear, one call at `m` rows is timed against one call at a single row, per weight byte, and a
//! six-row multiply must cost at most 4.6 one-row passes on aarch64 — 0.767 of a pass per row —
//! or 5.5 on x86_64's SSE4.1 route — 0.92 of a pass per row. A scalar fallback costs at least six
//! passes, so the x86 bar still separates it. The counters
//! `routing::multi_row_batches` keeps are read before every timed call, so a take cannot price an
//! inert arm: at `m >= 2` exactly one call carrying `m` rows must be recorded, at `m == 1` none.
//! Both widths run with `RLX_DEQUANT_CACHE=0`, the processor's run form, so what is timed is the
//! route the product takes rather than the dequantised-slab BLAS one it never does.
//!
//! The second check is the change's end-to-end witness: the pinned 318 s recording through
//! [`Transcriber`] on the processor, alternating rounds with `MAHBOT_LANES=0` and `MAHBOT_LANES=1`,
//! region for region and word for word, with the medians and the spread stated — a single take's
//! ratio is worth nothing. Its counterpart on the graphics device is
//! `hand_run/gpu/lane_decode.rs`'s `the_long_recording_reads_the_same_with_and_without_lanes`.
//!
//! Needs the installed model tree (`/Users/Shared/MahBot/models`), the tagger and the pinned
//! corpus, and a release build: the six-row figure is a timing, and a debug build measures
//! rustc's arithmetic. Run by hand, the target's own round:
//!
//! ```text
//! cargo test --release -p mahbot-inference --features hand-run --test processor_checks \
//!     -- --include-ignored --test-threads=1 --nocapture
//! ```
//!
//! Both tests are `#[ignore]`d and out of the routine round: the first opens two model files, the
//! second takes the process's one subject (`support::force_processor`) for three rounds of the
//! 318 s recording on each arm, which is minutes. Neither writes a record file.

use std::path::Path;

use mahbot_inference::ced::{CED_MODEL, Tagger};
use mahbot_inference::lanes;
use mahbot_inference::loader::Role;
use mahbot_inference::measurements;
use mahbot_inference::reference;
use mahbot_inference::stand;
use mahbot_inference::transcribe::{Transcriber, Transcription};
use mahbot_rlx_cpu::gguf_matmul;
use mahbot_rlx_cpu::routing;
use mahbot_rlx_gguf::GgmlType;
use mahbot_rlx_ir::quant::QuantScheme;

use crate::support;

/// A six-row multiply is accepted at this many one-row passes: 0.92 of a pass per row on the x86
/// SSE4.1 route, still below the six passes a scalar fallback costs.
#[cfg(target_arch = "x86_64")]
const SIX_ROW_PASS_BAR: f64 = 5.5;

/// A six-row multiply is accepted at this many one-row passes: 0.767 of a pass per row on NEON.
#[cfg(not(target_arch = "x86_64"))]
const SIX_ROW_PASS_BAR: f64 = 4.6;

/// The rows each scheme is timed at: the one-row route's take, then the batch widths the arm
/// takes.
const ROWS: [usize; 5] = [1, 2, 4, 6, 8];

/// Timed calls per width, after one discarded warm-up call.
const TAKES: usize = 5;

/// Rounds per arm of the recording. One take's ratio is worth nothing, so the medians and the
/// spread are what the second check states.
const ROUNDS: usize = 3;

/// The arms of the recording check, one-row first, and the `MAHBOT_LANES` value each is read
/// under.
const ARMS: [(&str, &str); 2] = [("one-row", "0"), ("multi-row", "1")];

/// One `m`-row call of the packed multiply, timed, with the arm's own counter held to what the
/// take claims it did: at `m >= 2` exactly one call carrying `m` rows, at one row none at all.
fn timed_call(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
) -> f64 {
    let before = routing::multi_row_batches();
    let start = std::time::Instant::now();
    gguf_matmul::gguf_matmul_bt_dispatch_at(x, w_bytes, out, m, k, n, scheme, 0);
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let (calls, rows) = routing::multi_row_batches();
    let moved = (calls - before.0, rows - before.1);
    let want = if m >= 2 { (1, m as u64) } else { (0, 0) };
    assert_eq!(
        moved, want,
        "at m={m} the multi-row counters moved by {moved:?}, not {want:?}: this take would price \
         an inert arm"
    );
    std::hint::black_box(out[m * n - 1]);
    ms
}

/// The kernel's gate: the arm prices itself on the product's own weights.
#[test]
#[ignore = "needs the installed model tree and the pinned corpus; run by hand"]
fn the_multi_row_arm_prices_itself_on_the_product_weights() {
    let _alone = support::force_processor("the processor's multi-row prices");
    let Some(models) = support::models() else {
        return;
    };
    eprintln!("multi-row arm: load {}", measurements::load());
    // The processor's run form, for both widths: with the dequantised-weight cache on, the
    // "cached" route writes an f32 image of the weight and hands it to the vendor BLAS, which is
    // neither what the product does here nor what this arm is priced against.
    support::with_env("RLX_DEQUANT_CACHE", "0", || {
        let mut priced = 0usize;
        for (ggml, scheme) in [
            (GgmlType::Q4K, QuantScheme::GgufQ4K),
            (GgmlType::Q6K, QuantScheme::GgufQ6K),
        ] {
            let Some(w) = support::widest(&models, ggml) else {
                println!("skip: the pair carries no packed {ggml:?} linear");
                continue;
            };
            let (k, n) = (w.k, w.n);
            let widest_rows = ROWS[ROWS.len() - 1];
            let x = support::activation(widest_rows, k);
            let mut out = vec![0f32; widest_rows * n];
            let (weight_bytes, times, paired) = w
                .model
                .with_mapped(w.name, |bytes| {
                    let mut times: Vec<(usize, f64)> = Vec::with_capacity(ROWS.len());
                    for m in ROWS {
                        let refusal = routing::multi_row_refusal(m, k, n, scheme);
                        let admitted = refusal.is_none();
                        if let Some(why) = refusal {
                            eprintln!("multi-row refusal at m={m} ({k}x{n}, {scheme:?}): {why}");
                        }
                        // One row is the one-row route's by design; every wider take must be
                        // admitted, or the figure would price the one-row route against itself.
                        assert!(
                            admitted || m == 1,
                            "the multi-row arm refuses a take of m={m} rows at {k}x{n} in \
                             {scheme:?}"
                        );
                        // The first call of a width pays for the pool waking and the scratch's
                        // first allocation, so it is taken and thrown away.
                        timed_call(&x[..m * k], bytes, &mut out[..m * n], m, k, n, scheme);
                        let mut samples = Vec::with_capacity(TAKES);
                        for _ in 0..TAKES {
                            samples.push(timed_call(
                                &x[..m * k],
                                bytes,
                                &mut out[..m * n],
                                m,
                                k,
                                n,
                                scheme,
                            ));
                        }
                        times.push((m, support::median(&samples)));
                    }
                    // The gate's own figure is paired: each round times one row and six rows back
                    // to back, so a spike in the machine's load lands on both and cancels in the
                    // ratio. This box's one-minute load moves by a third across a take, which is
                    // more than the margin between the two routes.
                    let mut paired = Vec::with_capacity(TAKES);
                    for _ in 0..TAKES {
                        let one = timed_call(&x[..k], bytes, &mut out[..n], 1, k, n, scheme);
                        let six =
                            timed_call(&x[..6 * k], bytes, &mut out[..6 * n], 6, k, n, scheme);
                        paired.push(six / one);
                    }
                    (bytes.len(), times, support::median(&paired))
                })
                .unwrap_or_else(|error| panic!("{}: {error:#}", w.name));
            let one_row = times[0].1;
            for (m, ms) in &times {
                let passes = ms / one_row;
                let per_row = passes / *m as f64;
                eprintln!(
                    "{scheme:?} {k}x{n} m={m}: {ms:.3} ms over {weight_bytes} weight bytes, \
                     {:.4} ns/weight-byte, pass ratio t({m})/t(1) = {passes:.3}, \
                     t({m})/({m}·t(1)) = {per_row:.3}",
                    ms * 1e6 / weight_bytes as f64,
                );
            }
            eprintln!(
                "{scheme:?} {k}x{n}: six rows cost {paired:.3} one-row passes paired, \
                 {:.3} of a pass per row, against the {SIX_ROW_PASS_BAR} bar",
                paired / 6.0,
            );
            assert!(
                paired <= SIX_ROW_PASS_BAR,
                "a six-row {scheme:?} multiply of {k}x{n} costs {paired:.3} one-row passes \
                 ({:.3} of a pass per row), above the {SIX_ROW_PASS_BAR} it is accepted at",
                paired / 6.0,
            );
            priced += 1;
        }
        assert!(
            priced > 0,
            "the pair carries no packed linear of either scheme, so nothing was priced"
        );
    });
}

/// One call of the recording on one arm: what it cost, what it read, and the occupancy the route
/// recorded while it ran.
struct Take {
    arm: &'static str,
    wall_ms: f64,
    out: Transcription,
    batches: u64,
    passes: u64,
    tokens: u64,
}

/// The reading a transcription carries: its read regions' texts, joined.
fn reading(out: &Transcription) -> String {
    out.regions
        .iter()
        .filter_map(|region| region.text.as_deref())
        .collect::<Vec<_>>()
        .join(" ")
}

/// The recording read on one arm, with the `phases:` line on: the product prints the decode ms
/// and the lanes verdict there, and this file does not parse it — the occupancy the counters
/// state is what is reported here.
fn take(transcriber: &mut Transcriber, recording: &Path, arm: &'static str, switch: &str) -> Take {
    let (batches, passes, tokens) = (lanes::batches(), lanes::passes(), lanes::tokens());
    let (out, wall_ms) = support::with_switch("MAHBOT_PHASE_SPLIT", "1", || {
        support::with_switch("MAHBOT_LANES", switch, || {
            let start = std::time::Instant::now();
            let out = transcriber
                .transcribe_file(recording)
                .unwrap_or_else(|error| panic!("the {arm} arm's reading: {error:#}"));
            (out, start.elapsed().as_secs_f64() * 1e3)
        })
    });
    Take {
        arm,
        wall_ms,
        out,
        batches: lanes::batches() - batches,
        passes: lanes::passes() - passes,
        tokens: lanes::tokens() - tokens,
    }
}

/// **The pinned 318 s recording reads the same on the processor with the multi-row arm and
/// without it.** Region for region, word for word within the bound this transcript's length
/// allows, with the medians and the spread stated: the arm must also have formed a batch, or both
/// arms are the one-row route and compare equal for the wrong reason.
#[test]
#[ignore = "needs the installed model tree and the pinned corpus; run by hand"]
fn the_long_recording_reads_the_same_on_the_processor_with_and_without_the_multi_row_arm() {
    let _alone = support::force_processor("the processor's long-recording lanes");
    support::assert_tail_group_shipped();
    let Some((dir, body, sound)) = support::pair_paths(Role::Recognition, &[CED_MODEL]) else {
        return;
    };
    let Some(recording) = support::recording(stand::RECOGNITION_RECORDING) else {
        return;
    };
    let pair = support::open_pair(&dir, body, sound);
    let tagger = Tagger::open(&dir.join(CED_MODEL))
        .unwrap_or_else(|error| panic!("{}: {error:#}", dir.join(CED_MODEL).display()));
    let mut transcriber = Transcriber::open(pair, tagger, support::ceiling_mib())
        .expect("the transcriber opens on the processor");

    // Alternating rounds, the arm order swapped each round so a drift in the machine's state
    // lands on both arms rather than on whichever always ran second. Every switch goes through
    // `with_switch`, which restores it: nothing here is screened by the stand's arms.
    let mut takes: [Vec<Take>; 2] = [Vec::new(), Vec::new()];
    for round in 0..ROUNDS {
        let order: [usize; 2] = if round % 2 == 0 { [0, 1] } else { [1, 0] };
        for which in order {
            let (arm, switch) = ARMS[which];
            let take = take(&mut transcriber, &recording, arm, switch);
            eprintln!(
                "round {round} {arm}: wall {:.0} ms, {} regions ({} read), passes +{} tokens \
                 +{} = {:.2} tokens/pass, batches +{}",
                take.wall_ms,
                take.out.regions.len(),
                take.out.regions.iter().filter(|region| region.read).count(),
                take.passes,
                take.tokens,
                take.tokens as f64 / take.passes.max(1) as f64,
                take.batches,
            );
            takes[which].push(take);
        }
    }

    let spread = |arm: &[Take]| {
        let low = arm
            .iter()
            .map(|take| take.wall_ms)
            .fold(f64::INFINITY, f64::min);
        let high = arm
            .iter()
            .map(|take| take.wall_ms)
            .fold(f64::NEG_INFINITY, f64::max);
        format!("{low:.0}..{high:.0} ms")
    };
    let one_ms: Vec<f64> = takes[0].iter().map(|take| take.wall_ms).collect();
    let multi_ms: Vec<f64> = takes[1].iter().map(|take| take.wall_ms).collect();
    let one_median = support::median(&one_ms);
    let multi_median = support::median(&multi_ms);
    eprintln!(
        "{}: median {one_median:.0} ms, spread {}, {} rounds",
        ARMS[0].0,
        spread(&takes[0]),
        one_ms.len()
    );
    eprintln!(
        "{}: median {multi_median:.0} ms, spread {}, {} rounds",
        ARMS[1].0,
        spread(&takes[1]),
        multi_ms.len()
    );
    // Reported, not asserted: what the arm is worth on this transcript is a figure, and the load
    // it was taken under is part of it.
    eprintln!(
        "ratio of medians {}/{one} = {:.3}; load {}",
        ARMS[1].0,
        multi_median / one_median,
        measurements::load(),
        one = ARMS[0].0,
    );

    // 1. Nothing lost or refused.
    for take in takes.iter().flatten() {
        take.out.check().unwrap_or_else(|error| {
            panic!(
                "the {} arm's regions do not tile the input: {error:#}",
                take.arm
            )
        });
    }
    let (one, multi) = (&takes[0][0].out, &takes[1][0].out);
    assert_eq!(
        one.regions.len(),
        multi.regions.len(),
        "the arms found a different number of regions: {} on the {} arm, {} on the {}",
        one.regions.len(),
        ARMS[0].0,
        multi.regions.len(),
        ARMS[1].0,
    );
    for (a, b) in one.regions.iter().zip(&multi.regions) {
        assert_eq!(
            (a.start, a.end),
            (b.start, b.end),
            "a region boundary moved between the arms at {:.3} s",
            one.seconds(a.start)
        );
    }
    // Exactly one of a reading (`text` and `read`) or a label (`label`, not read), region by
    // region, on both arms.
    for region in one.regions.iter().chain(&multi.regions) {
        let says = region.text.is_some() && region.read;
        let labelled = region.label.is_some() && !region.read;
        assert!(
            says ^ labelled,
            "the region at {:.3} s carries {} and {} — not exactly one of a reading or a label",
            one.seconds(region.start),
            if region.text.is_some() {
                "text"
            } else {
                "no text"
            },
            if region.label.is_some() {
                "a label"
            } else {
                "no label"
            },
        );
    }
    let read_mask = |out: &Transcription| -> Vec<bool> {
        out.regions.iter().map(|region| region.read).collect()
    };
    assert_eq!(
        read_mask(one),
        read_mask(multi),
        "a reading was densified into a label or the reverse: the arms do not read the same \
         regions"
    );

    // 2. The transcript digest, beside the stand's pinned witness for this row. A digest that
    // moves is REPORTED, not asserted: the witness is a witness, not a gate. The pin is the graphics
    // device's — `stand::compared` skips the comparison on the processor, where a different
    // multiply answers differently — so what this print holds to account is the two arms against
    // each other, and the pin beside them for scale.
    eprintln!(
        "transcript digest: {} {}, {} {}, pinned {}",
        ARMS[0].0,
        one.digest(),
        ARMS[1].0,
        multi.digest(),
        reference::STAND_RECOGNITION_LONG_SHA256,
    );

    // 3. The moved-word bound, restated rather than inherited: the pinned 50-word witness allows
    // `reference::LISTEN_MOVED_WORDS` = 2, one word in twenty-five, and this reading is minutes
    // long, so the same fraction is taken over its own length.
    let one_words = reference::words(&reading(one));
    let multi_words = reference::words(&reading(multi));
    let allowed = one_words.len().max(multi_words.len()).div_ceil(25);
    let moved = one_words
        .iter()
        .zip(&multi_words)
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(
        one_words.len(),
        multi_words.len(),
        "the arms read a different number of words ({} on the {}, {} on the {}), so a \
         position-by-position count means nothing; {moved} words moved over the common prefix",
        one_words.len(),
        ARMS[0].0,
        multi_words.len(),
        ARMS[1].0,
    );
    assert!(
        moved <= allowed,
        "{moved} words of {} moved between the arms, above the {allowed} this transcript's \
         length allows (one word in twenty-five, the pinned witness's bound restated)",
        one_words.len(),
    );

    // Last, because the readings above are owed whatever the arm did — and it is the guard that
    // gives them their meaning: without a batch, both arms ran the one-row route and compare
    // equal for the wrong reason.
    let batches: Vec<u64> = takes
        .iter()
        .map(|arm| arm.iter().map(|take| take.batches).sum())
        .collect();
    assert_eq!(
        batches[0], 0,
        "the {} arm formed {} batch(es)",
        ARMS[0].0, batches[0]
    );
    assert!(
        batches[1] > 0,
        "the {} arm formed no batch in {ROUNDS} calls of the recording, so both arms ran the \
         one-row route: the product's own `phases:` line above names the refusal",
        ARMS[1].0,
    );
}
