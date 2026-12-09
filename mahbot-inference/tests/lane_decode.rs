// RLX — versatile ML compiler & runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The decode's **lanes**: several recognition pieces stepping together over one weight read.
//!
//! Two checks, and they answer different questions. [`a_lane_reads_what_its_own_one_row_step_reads`]
//! is the graph's: six lanes at their own cache rows, their own prompt lengths, their own rotary
//! positions, their own step counts and their own key padding, each held to the logits the shipped
//! one-row decode body answers from that lane's own seed and tokens — which is the whole route (the
//! in-graph append, the ragged row feed, the per-lane mask, the batched attention). It runs with
//! the models installed and skips with the reason printed when they are not.
//!
//! [`the_long_recording_reads_the_same_with_and_without_lanes`] is the product's: the pinned
//! 318 s recording read through the product call three times in one process — lanes on, lanes
//! on again, then lanes off — region for region. The second lane call is what shows the graph
//! and its planes are the pair's: it reuses them, so every lane's slot, cursor and padding row
//! has to have been reset by the call before it. It is `#[ignore]`d because it is a minute of
//! device work and a check run by hand, not a routine gate.
//!
//! Needs the installed model directory and the pinned corpus. Both are `#[ignore]`d — they
//! compile and run whole bodies, so they are hand-run, as every model-touching check in this
//! crate is. One of them switches `MAHBOT_LANES` under `support::solo`, so the binary is run with
//! `--test-threads=1`:
//! `cargo test --release -p mahbot-inference --features hand-run --test lane_decode
//! -- --include-ignored --nocapture --test-threads=1`.

use std::sync::Arc;

use mahbot_inference::ced::{CED_MODEL, Tagger};
use mahbot_inference::graphs;
use mahbot_inference::host;
use mahbot_inference::lanes;
use mahbot_inference::listen;
use mahbot_inference::loader::{Pair, Role};
use mahbot_inference::stand;
use mahbot_inference::transcribe::{Transcriber, Transcription};

mod support;

/// A pair on the graphics device, or a printed `skip:` when the installed tree has no models.
fn pair() -> Option<Arc<Pair>> {
    mahbot_inference::device::pin_gpu();
    match Pair::of_role(Role::Recognition) {
        Ok(p) => Some(Arc::new(p)),
        Err(e) => {
            eprintln!("skip: {e}");
            None
        }
    }
}

/// `layers` planes of `rows · hkv` values, distinct per layer and per `bias`, so a plane — or a
/// lane — written into its neighbour's slot cannot pass.
fn seeded(layers: usize, rows: usize, bias: f32) -> Vec<f32> {
    (0..layers)
        .flat_map(|l| {
            support::ramped_row(rows)
                .into_iter()
                .map(move |v| v + l as f32 + bias)
        })
        .collect()
}

fn argmax(v: &[f32]) -> usize {
    let mut best = (f32::NEG_INFINITY, 0usize);
    for (i, x) in v.iter().enumerate() {
        if *x > best.0 {
            best = (*x, i);
        }
    }
    best.1
}

/// **Each lane answers what its own one-row step answers.** Six lanes are seeded with six
/// different caches, started at six different prompt lengths and stepped with six different token
/// streams for six different numbers of steps; every lane's logits are compared with the shipped
/// one-row decode body's, from that lane's own seed and tokens.
///
/// The arrangement is deliberately staggered rather than uniform: a kernel that read lane 0's
/// mask row, lane 0's rotary position or lane 0's cache for every lane would answer identically
/// to a correct one if all six lanes agreed on all three. Here no two lanes agree on any of them,
/// so a cache row fed into the wrong lane, a mask that leaks a neighbour's history, a rotary
/// table read at the wrong position and an append that lands in the wrong plane each move it.
#[test]
#[ignore = "needs the installed model directory; run by hand in release"]
fn a_lane_reads_what_its_own_one_row_step_reads() {
    let _solo = support::solo("lane decode");
    let Some(pair) = pair() else { return };
    let cfg = pair.body.config().clone();
    let hkv = cfg.kv_heads * cfg.head_dim;
    let (d, hd) = (cfg.d, cfg.head_dim);
    const CAPACITY: usize = 20;
    let width = lanes::LANES;
    // Lane `j` starts at its own prompt length and reads its own number of steps, so no two lanes
    // share a cache cursor, a mask prefix or a rotary position at any step.
    let prompts: Vec<usize> = (0..width).map(|lane| 3 + lane).collect();
    let steps: Vec<usize> = (0..width).map(|lane| 2 + lane % 3).collect();
    // One distinct token per lane per step: two lanes reading the same id could swap a row and
    // still agree.
    let ids: Vec<Vec<usize>> = (0..width)
        .map(|lane| {
            (0..steps[lane])
                .map(|step| 100 + lane * 13 + step * 7)
                .collect()
        })
        .collect();
    let seeds: Vec<(Vec<f32>, Vec<f32>)> = (0..width)
        .map(|lane| {
            let bias = lane as f32 * 1_000.0;
            let span = prompts[lane] * hkv;
            (
                seeded(cfg.layers, span, bias),
                seeded(cfg.layers, span, bias + 0.5),
            )
        })
        .collect();
    let embedding = |id: usize| -> Vec<f32> {
        pair.body
            .table_rows_f32("token_embd.weight", &[(0, id)], d)
            .expect("the token's embedding")
            .remove(0)
    };
    let rope = |at: usize| -> (Vec<f32>, Vec<f32>) {
        let (cos, sin) = host::rope_tables_at(at, 1, hd, cfg.rope_base as f64);
        (
            cos.iter().map(|v| *v as f32).collect(),
            sin.iter().map(|v| *v as f32).collect(),
        )
    };

    // The reference: the shipped one-row decode body, re-seeded and stepped for each lane.
    let built = graphs::body_capacity_chain_planes(pair.body.clone(), CAPACITY)
        .expect("build the one-row decode body");
    let mut one_row = graphs::Compiled::new(built).expect("compile the one-row decode body");
    let mut reference: Vec<Vec<Vec<f32>>> = Vec::with_capacity(width);
    for (lane, (k, v)) in seeds.iter().enumerate() {
        let mut mask = one_row
            .runner
            .resident_cache_planes(cfg.layers, CAPACITY, prompts[lane], hkv, k, v)
            .expect("the one-row seed lands");
        let mut logits = Vec::with_capacity(steps[lane]);
        for (written, &id) in (prompts[lane]..).zip(&ids[lane]) {
            let (cos, sin) = rope(written);
            let inputs = vec![
                ("x".to_string(), embedding(id)),
                ("cos".to_string(), cos),
                ("sin".to_string(), sin),
                ("mask".to_string(), mask.clone()),
            ];
            let o = one_row
                .runner
                .run_resident_planes(
                    &inputs,
                    written,
                    hkv,
                    &[graphs::plane_step_logits(cfg.layers)],
                )
                .expect("the one-row step");
            logits.push(o[0].clone());
            mask[written] = 1.0;
        }
        reference.push(logits);
    }

    // The lanes: one graph, six caches, six positions.
    let built = graphs::body_lanes_chain_planes(pair.body.clone(), CAPACITY, width)
        .expect("build the lane decode body");
    let mut lanes = graphs::Compiled::new(built).expect("compile the lane decode body");
    lanes
        .runner
        .register_plane_feeds(cfg.layers)
        .expect("the lane planes take their rows");
    for (lane, (k, v)) in seeds.iter().enumerate() {
        lanes
            .runner
            .seed_lane_planes(cfg.layers, CAPACITY, lane, prompts[lane], hkv, k, v)
            .expect("the lane seed lands");
    }
    let mut mask = vec![0f32; width * (CAPACITY + 1)];
    for lane in 0..width {
        let at = lane * (CAPACITY + 1);
        mask[at..at + prompts[lane]].fill(1.0);
        mask[at + CAPACITY] = 1.0;
    }
    let mut written: Vec<usize> = prompts.clone();
    let mut observed: Vec<Vec<Vec<f32>>> = vec![Vec::new(); width];
    let passes = steps.iter().copied().max().expect("six lanes");
    for step in 0..passes {
        let mut x = vec![0f32; width * d];
        for lane in 0..width {
            // A lane past its own step count feeds a token nothing reads: its rows stop being
            // compared, and its neighbours do not see it.
            let row = embedding(ids[lane].get(step).copied().unwrap_or(0));
            x[lane * d..(lane + 1) * d].copy_from_slice(&row);
        }
        let mut cos = vec![0f32; width * (hd / 2)];
        let mut sin = vec![0f32; width * (hd / 2)];
        for lane in 0..width {
            let (c, s) = rope(written[lane]);
            cos[lane * (hd / 2)..(lane + 1) * (hd / 2)].copy_from_slice(&c);
            sin[lane * (hd / 2)..(lane + 1) * (hd / 2)].copy_from_slice(&s);
        }
        let inputs = vec![
            ("x".to_string(), x),
            ("cos".to_string(), cos),
            ("sin".to_string(), sin),
            ("mask".to_string(), mask.clone()),
        ];
        let o = lanes
            .runner
            .run_resident_lanes(
                &inputs,
                &written,
                CAPACITY + 1,
                hkv,
                &[graphs::plane_step_logits(cfg.layers)],
            )
            .expect("the lane step and its ragged row feed");
        for lane in 0..width {
            if step < steps[lane] {
                observed[lane].push(o[0][lane * cfg.vocab..(lane + 1) * cfg.vocab].to_vec());
            }
            written[lane] += 1;
            mask[lane * (CAPACITY + 1) + written[lane] - 1] = 1.0;
        }
    }

    let mut worst = 0f64;
    for lane in 0..width {
        for step in 0..steps[lane] {
            let (want, got) = (&reference[lane][step], &observed[lane][step]);
            assert_eq!(
                argmax(want),
                argmax(got),
                "lane {lane} step {step} chose a different token"
            );
            let scale = want
                .iter()
                .fold(0f64, |m, v| m.max(f64::from(v.abs())))
                .max(1e-12);
            for (a, b) in want.iter().zip(got) {
                worst = worst.max(f64::from((a - b).abs()) / scale);
            }
        }
    }
    eprintln!(
        "lane parity: {width} lanes at prompts {prompts:?} and {steps:?} steps, worst relative \
         logit difference {worst:.2e}"
    );
    // The grouped multiply's tile is not the one-row GEMV's, so the logits are held to a bar
    // rather than to bits; the token each lane chose is held exactly.
    assert!(
        worst <= 1e-2,
        "the lanes' logits differ from their own one-row steps by {worst:.2e} of scale"
    );
}

/// **The long recording reads as it does today.** The pinned 318 s recording through the
/// product call with the lanes and without them, region for region: same bounds, same read
/// flags, same transcripts and labels. This is the row whose price the lanes pay, so it is the
/// row a parity slip would show on — and the lane arm must have formed a batch, or both arms
/// would be the one-row route and compare equal for the wrong reason.
#[test]
#[ignore = "needs the models, the tagger and the pinned corpus; run by hand"]
fn the_long_recording_reads_the_same_with_and_without_lanes() {
    let _solo = support::solo("lane decode");
    support::assert_tail_group_shipped();
    let Some((dir, body, sound)) = support::graphics_pair_paths(Role::Recognition, &[CED_MODEL])
    else {
        return;
    };
    let pair = support::open_pair(&dir, body, sound);
    let tagger = Tagger::open(&dir.join(CED_MODEL))
        .unwrap_or_else(|error| panic!("{}: {error:#}", dir.join(CED_MODEL).display()));
    let mut transcriber = Transcriber::open(pair.clone(), tagger, support::ceiling_mib())
        .expect("the transcriber opens");
    let Some(recording) = support::recording(stand::RECOGNITION_RECORDING) else {
        return;
    };
    // The row's own price, decided before either arm runs: this is the row the batch is for. The
    // plan reads pieces over ~301 s of the recording's 318. The check asserts the gate's verdict
    // and not the figure — retuning a lane constant should move the printed price, not fail here.
    let cfg = pair.body.config();
    let price = lanes::price(cfg, listen::RUNG_CAPACITY, 301.0);
    assert!(
        price.pays(),
        "the long row no longer pays the price: {} MiB/ms",
        price.per_ms()
    );
    eprintln!(
        "lanes: {:.1} MiB of added footprint for {:.0} ms of decode, {:.3} MiB/ms",
        price.added_mib,
        price.saved_ms,
        price.per_ms()
    );

    let before = lanes::batches();
    let with = support::with_switch("MAHBOT_LANES", "1", || {
        transcriber.transcribe_file(&recording)
    })
    .expect("the lane arm reads the recording");
    let batched = lanes::batches();
    assert!(
        batched > before,
        "the lanes arm ran no batch, so this comparison says nothing about the route"
    );
    // A second lane call in the same process: the graph is the pair's, so this one reuses it —
    // and every lane's slot, cursor and padding row has to have been reset by the first.
    let again = support::with_switch("MAHBOT_LANES", "1", || {
        transcriber.transcribe_file(&recording)
    })
    .expect("a second lane call reads the recording");
    assert!(
        lanes::batches() > batched,
        "the second lane call in one process ran no batch"
    );
    let batched = lanes::batches();
    let without = support::with_switch("MAHBOT_LANES", "0", || {
        transcriber.transcribe_file(&recording)
    })
    .expect("the one-at-a-time arm reads the recording");
    assert_eq!(
        lanes::batches(),
        batched,
        "the arm with MAHBOT_LANES=0 formed a batch"
    );
    assert_same_regions(&again, &with, "the second lane call and the first");
    assert_same_regions(&with, &without, "the lane arm and the one-at-a-time arm");
    let read = with.regions.iter().filter(|r| r.read).count();
    eprintln!(
        "the pinned recording reads as itself through both arms: {} regions, {read} read",
        with.regions.len()
    );
}

/// Two readings of the recording agree region for region: same bounds, same read flags, same
/// transcripts and labels.
fn assert_same_regions(a: &Transcription, b: &Transcription, arms: &str) {
    assert_eq!(
        a.regions.len(),
        b.regions.len(),
        "{arms} found a different number of regions"
    );
    for (a, b) in a.regions.iter().zip(&b.regions) {
        assert_eq!(
            (a.start, a.end, a.read, &a.text, &a.label),
            (b.start, b.end, b.read, &b.text, &b.label),
            "a region moved between {arms}"
        );
    }
}
