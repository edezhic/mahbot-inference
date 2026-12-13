// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! What a lane pass is made of, and what each part costs.
//!
//! The batched decode exists to read the model's weights once for six tokens. This harness states
//! every step kind the pass is made of, and what the plane appends cost against the multiplies they
//! sit beside — so the append collapse has a figure, and a shape that fails when it reverts.
//!
//! Method: the ASR body at capacity 20 with six live lanes, one warm pass then eight timed passes,
//! no `RLX_*` switch set (`assert_lane_take_unswitched` holds that); five takes. The pre-collapse
//! arm is the same tree compiled with the hidden bisect switch `RLX_WGPU_PER_ROW_KV_APPEND=1` (a
//! second graph in the same run), not a temporary edit, so the baseline can be re-taken; five
//! takes. Machine: Apple M3 Pro, Metal, 18 GPU cores, release, load 4.7 · 3.9 · 3.8 (1m · 5m ·
//! 15m).
//!
//! | part | ms/pass |
//! |---|---|
//! | the pass, 394 steps | 33.4 · 36.0 · 35.7 · 34.3 · 34.3 |
//! | the pass before the collapse, 674 steps | 34.7 · 37.5 · 36.7 · 35.6 · 35.6 |
//! | the ragged row feed after it | 0.1 · −0.1 · 0.5 · 0.1 · 0.2 (inside the noise) |
//! | six rows, no planes at all (`body_new_rows_head_chain`) | 32.2 · 35.1 · 33.3 · 33.1 · 33.5 |
//! | one token on the one-row route | 11.2 · 15.1 · 12.7 · 12.6 · 12.3 |
//!
//! The row-move pass against the same pass with one copy per row is 1.04 · 1.04 · 1.03 · 1.04 ·
//! 1.04 in one sitting, but the ratio is not stable across sittings either: a cold first take read
//! 1.10 (36.0 against 32.7 ms) and a take under load 5.4 read 0.97 (38.5 against 37.3 ms). The
//! effect is a few percent, and only a same-sitting pair separates it from the noise.
//!
//! The 197 steps that are neither a multiply nor a copy: attention 28, narrow 56, norm_rope 28
//! (112 lane-specific, out of the append collapse's scope), fused_residual_ln_tee 55,
//! fused_swiglu 28, fused_residual_rms_norm 1, layer_norm 1 (85 shared with the one-row route).
//!
//! Occupancy, from the product's own route over the pinned 318 s recording (`lane_decode`): 2532
//! tokens in 430 passes, **5.89 tokens per pass** — a pass does advance the six lanes the price
//! was taken at, so the per-pass cost is not spread over a short occupancy.
//!
//! What that says, and what it cost to learn: the plane appends were **not** the pass. As 336
//! per-lane copy steps they cost about 1 ms of a 34 ms pass (a dispatch is ~3 µs here, not the
//! ~90 µs the step count suggested), so collapsing them to 56 row moves buys 1.04× on decode. The multiplies are the pass: the one-row pass is 12.3 ms,
//! ~2 ms of it the steps that are not multiplies, so its 141 multiplies cost ~10 ms over the
//! checkpoint's 1.19 GiB of weights (≈125 GB/s); the six-lane pass pays ~30 ms for the same 141
//! over the same bytes (≈43 GB/s), and the whole plane machinery — appends, masked attention, the
//! narrows that split the fused projection — is the remaining ~4 ms. So the pass's remaining cost
//! is the row-grouped multiply's occupancy, not the appends: at the one-row route's rate the same 141
//! multiplies would cost ~10 ms and the pass would be ~14 ms, 2.4× faster than it is.
//!
//! Blast radius: only a recording above the price gate forms a batch — the stand's long row and
//! about nine of the corpus's 33 — so no other row in either record can move.
//!
//! The record takes the append collapse re-shot are load-bound, so their cells are comparable only
//! where the load line says so: the stand ran at 3.22 · 4.97 · 6.31 and the corpus at 2.50 · 3.30 ·
//! 4.80, and the same 318 s recording reads 0.066 s per audio-second in both. The corpus's shorter
//! rows, which never batch, still move by up to a tenth between takes. Both cite tree-sha256
//! `0cb348aa16a78f4c`; what changed in the tree since is off the measured path — a debug
//! assertion's message, which release builds drop.
//!
//! The records' memory columns are the same kind of take-to-take noise, on rows no batch reaches
//! (`speech-us-gov-0250` reads 342 MiB resting in each of the last two takes and 187 two takes
//! before them). The memory witness is the same-tree A/B take: resting 229.0 MiB on the row-move
//! arm against 237.3 on the per-row arm, peak 229.2 against 241.1.

use std::sync::Arc;

use mahbot_inference::graphs;
use mahbot_inference::host;
use mahbot_inference::lanes;
use mahbot_inference::loader::{Pair, Role};

use crate::support;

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

fn print(label: &str, compiled: &graphs::Compiled) {
    let names = compiled.schedule_step_names().expect("a compiled schedule");
    eprintln!(
        "census {label}: {} steps, {}",
        names.len(),
        support::step_census(&names)
    );
}

fn count(compiled: &graphs::Compiled, kind: &str) -> usize {
    compiled
        .schedule_step_names()
        .expect("a compiled schedule")
        .iter()
        .filter(|name| **name == kind)
        .count()
}

/// Milliseconds per call of `body`, after one warm call.
fn timed(passes: usize, mut body: impl FnMut()) -> f64 {
    body();
    let t = std::time::Instant::now();
    for _ in 0..passes {
        body();
    }
    t.elapsed().as_secs_f64() * 1e3 / passes as f64
}

#[test]
#[ignore = "needs the installed model directory; run by hand in release"]
fn a_lane_pass_census_names_every_step_it_pays_for() {
    let _solo = support::solo("lane pass census");
    support::assert_lane_take_unswitched();
    let Some(pair) = pair() else { return };
    let cfg = pair.body.config().clone();
    let hkv = cfg.kv_heads * cfg.head_dim;
    let (d, hd) = (cfg.d, cfg.head_dim);
    const CAPACITY: usize = 20;
    let width = lanes::LANES;

    let built = graphs::body_lanes_chain_planes(pair.body.clone(), CAPACITY, width)
        .expect("build the lane decode body");
    let mut graph = graphs::Compiled::new(built).expect("compile the lane decode body");
    print("lanes", &graph);
    let mut per_row = {
        let _baseline = mahbot_rlx_ir::env::scoped("RLX_WGPU_PER_ROW_KV_APPEND", "1");
        graphs::Compiled::new(
            graphs::body_lanes_chain_planes(pair.body.clone(), CAPACITY, width)
                .expect("build the lane decode body"),
        )
        .expect("compile the lane decode body with per-row appends")
    };
    print("lanes, per-row appends", &per_row);
    let mut one = graphs::Compiled::new(
        graphs::body_capacity_chain_planes(pair.body.clone(), CAPACITY)
            .expect("build the one-row decode body"),
    )
    .expect("compile the one-row decode body");
    print("one-row", &one);
    let mut rows6 = graphs::Compiled::new(
        graphs::body_new_rows_head_chain(pair.body.clone(), width, 1, 0, true)
            .expect("build the six-row prompt body"),
    )
    .expect("compile the six-row prompt body");
    print("six-row", &rows6);

    // **The shape the append collapse establishes.** One row move per append (two per layer: K and
    // V) and not one per-lane copy anywhere — a reversion to the per-outer lowering fails here
    // instead of only getting slower. The baseline arm is the mirror: no row move at all, one copy
    // step per outer row. The single-row route and the prompt pass must stay free of both kinds:
    // the planner places their row on the cache's own scratch row, so their append costs nothing,
    // and a row move there would be the regression this route is not allowed to pay.
    assert_eq!(
        (
            count(&graph, "buffer_copy_rows"),
            count(&graph, "buffer_copy")
        ),
        (2 * cfg.layers, 0),
        "a lane pass no longer appends one row move per plane"
    );
    assert_eq!(
        (
            count(&per_row, "buffer_copy_rows"),
            count(&per_row, "buffer_copy")
        ),
        (0, 2 * cfg.layers * width),
        "the baseline arm no longer lowers the plane appends one copy step per row"
    );
    for (label, body) in [("the one-row route", &one), ("the prompt pass", &rows6)] {
        assert_eq!(
            (count(body, "buffer_copy_rows"), count(body, "buffer_copy")),
            (0, 0),
            "{label} pays a row copy its append did not cost before"
        );
    }

    graph
        .runner
        .register_plane_feeds(cfg.layers)
        .expect("the lane planes take their rows");
    let seed =
        |rows: usize| -> Vec<f32> { (0..cfg.layers * rows * hkv).map(|i| i as f32).collect() };
    let prompt = 4;
    for lane in 0..width {
        graph
            .runner
            .seed_lane_planes(
                cfg.layers,
                CAPACITY,
                lane,
                prompt,
                hkv,
                &seed(prompt),
                &seed(prompt),
            )
            .expect("the lane seed lands");
    }
    let mut mask = vec![0f32; width * (CAPACITY + 1)];
    let mut written = vec![0usize; width];
    for lane in 0..width {
        let at = lane * (CAPACITY + 1);
        mask[at..at + prompt].fill(1.0);
        mask[at + CAPACITY] = 1.0;
        written[lane] = prompt;
    }
    let emb = pair
        .body
        .table_rows_f32("token_embd.weight", &[(0, 100)], d)
        .expect("the token's embedding")
        .remove(0);
    let mut x = vec![0f32; width * d];
    for lane in 0..width {
        x[lane * d..(lane + 1) * d].copy_from_slice(&emb);
    }
    let mut cos = vec![0f32; width * (hd / 2)];
    let mut sin = vec![0f32; width * (hd / 2)];
    for lane in 0..width {
        let (c, s) = host::rope_tables_at(written[lane], 1, hd, cfg.rope_base as f64, &[]);
        for i in 0..hd / 2 {
            cos[lane * (hd / 2) + i] = c[i] as f32;
            sin[lane * (hd / 2) + i] = s[i] as f32;
        }
    }
    let advance = |written: &mut Vec<usize>, mask: &mut Vec<f32>| {
        for lane in 0..width {
            written[lane] += 1;
            mask[lane * (CAPACITY + 1) + written[lane] - 1] = 1.0;
        }
    };
    let passes = 8;
    let read = &[graphs::plane_step_logits(cfg.layers)];

    let mut w = written.clone();
    let mut m = mask.clone();
    let pass = timed(passes, || {
        let inputs = vec![
            ("x".to_string(), x.clone()),
            ("cos".to_string(), cos.clone()),
            ("sin".to_string(), sin.clone()),
            ("mask".to_string(), m.clone()),
        ];
        let _ = graph.runner.run_read(&inputs, read);
        advance(&mut w, &mut m);
    });

    let mut w = written.clone();
    let mut m = mask.clone();
    let pass_and_feed = timed(passes, || {
        let inputs = vec![
            ("x".to_string(), x.clone()),
            ("cos".to_string(), cos.clone()),
            ("sin".to_string(), sin.clone()),
            ("mask".to_string(), m.clone()),
        ];
        graph
            .runner
            .run_resident_lanes(&inputs, &w, CAPACITY + 1, hkv, read)
            .expect("the lane step and its ragged row feed");
        advance(&mut w, &mut m);
    });

    per_row
        .runner
        .register_plane_feeds(cfg.layers)
        .expect("the lane planes take their rows");
    for lane in 0..width {
        per_row
            .runner
            .seed_lane_planes(
                cfg.layers,
                CAPACITY,
                lane,
                prompt,
                hkv,
                &seed(prompt),
                &seed(prompt),
            )
            .expect("the lane seed lands");
    }
    let mut w = written.clone();
    let mut m = mask.clone();
    let pass_per_row = timed(passes, || {
        let inputs = vec![
            ("x".to_string(), x.clone()),
            ("cos".to_string(), cos.clone()),
            ("sin".to_string(), sin.clone()),
            ("mask".to_string(), m.clone()),
        ];
        let _ = per_row.runner.run_read(&inputs, read);
        advance(&mut w, &mut m);
    });
    eprintln!("census pass, per-row appends: {pass_per_row:.1} ms");

    let x6 = x.clone();
    let plane_free = timed(passes, || {
        let _ = rows6.run(&[("x".to_string(), x6.clone())]);
    });
    let single = timed(passes, || {
        let _ = one.run(&[("x".to_string(), emb.clone())]);
    });

    eprintln!(
        "cost: pass {pass:.2} ms, feed {:.2} ms, plane-free six-row {plane_free:.2} ms, one-row \
         {single:.2} ms/token, {:.2} ms/token batched",
        pass_and_feed - pass,
        pass / width as f64,
    );
    mahbot_rlx_wgpu::step_profile::print_summary();
}
