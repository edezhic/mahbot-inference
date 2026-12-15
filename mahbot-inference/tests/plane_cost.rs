// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! What the generation family's resident cache costs a context row, measured from a step graph at
//! the capacity the engine admits rather than from the stand's short row (which reaches ~150 plane
//! rows and cannot show it).
//!
//! Three capacities, one below the window's ring, one past it and one at the bound the engine
//! admits, separate the two plane classes: the six whole-context layers' cost grows with the
//! capacity, the five windowed layers' ring stops at the window. `arena_bytes` is the backend's
//! resident figure — the arena, which on the processor is a resident handle's only copy.

use std::sync::Arc;

use mahbot_inference::graphs::{self, Compiled, Lfm3Plan, Lfm3Sides, ring_slots};
use mahbot_inference::loader::{self, Model};

/// Below the window's ring, past it, and at the context bound the engine admits.
const CAPACITIES: [usize; 3] = [128, 512, 4096];

#[test]
#[ignore = "measurement: the generation cache's cost per row, from a step graph at the bound"]
fn the_generation_cache_costs_its_rows() {
    if loader::models_dir().is_err() {
        eprintln!("skipped: the model directory is not installed");
        return;
    }
    let model = Arc::new(Model::open_lfm3().expect("the generation family's file opens"));
    let plan = Lfm3Plan::of(model.lfm3()).expect("the plan");
    let mut arena = [0u64; CAPACITIES.len()];
    for (i, &capacity) in CAPACITIES.iter().enumerate() {
        let built = graphs::lfm3_step(Arc::clone(&model), capacity).expect("a step graph");
        let compiled = Compiled::new(built).expect("the step graph compiles");
        arena[i] = compiled
            .arena_bytes()
            .expect("the backend states its arena");
        println!(
            "{}: capacity {capacity}, arena {:.2} MiB",
            mahbot_inference::device::settled(),
            arena[i] as f64 / (1024.0 * 1024.0)
        );
    }
    // The whole-context layers' rows are the slope past the window; the windowed layers' rings are
    // the remainder of the first step, spread over the slots they gain between 128 and 512.
    let (mut full_layers, mut windowed, mut window) = (0usize, 0usize, None);
    for sides in &plan.layers {
        if let Lfm3Sides::Attention { window: class, .. } = *sides {
            match class {
                Some(w) => {
                    windowed += 1;
                    window = Some(w);
                }
                None => full_layers += 1,
            }
        }
    }
    let window = window.expect("the family has a windowed attention layer");
    let ring_rows = |capacity: usize| ring_slots(capacity, Some(window));
    let (c0, c1, c2) = (CAPACITIES[0], CAPACITIES[1], CAPACITIES[2]);
    // The step graph's two per-row slopes. Each carries the f32 mask of its attention class
    // (four bytes a row), which is not the cache; the plane's own row is the rest.
    let mask = std::mem::size_of::<f32>() as f64;
    // What a plane's element costs on this take: the width is the plane's, so a re-widened plane
    // doubles here rather than hiding in a total.
    let elem = if mahbot_inference::device::wide_cache().expect("a cache width") {
        4.0
    } else {
        2.0
    };
    let full = (arena[2] - arena[1]) as f64 / (c2 - c1) as f64;
    let ringed = ((arena[1] - arena[0]) as f64 - full * (c1 - c0) as f64)
        / (ring_rows(c1) as f64 - ring_rows(c0) as f64);
    println!(
        "{}: cache {:.0} B/row whole-context ({full:.0} in the step graph, {mask:.0} the mask), \
         {:.0} B/row windowed ring ({ringed:.0} with its mask), {full_layers} whole-context \
         layers, {windowed} windowed, hkv {}",
        mahbot_inference::device::settled(),
        full - mask,
        ringed - mask,
        plan.hkv
    );
    // A mask's slot rounds up to the arena's alignment, which can move a slope by a byte over the
    // span; a plane re-widened to 32 bits would double it.
    assert_eq!(
        (full - mask).round(),
        2.0 * plan.hkv as f64 * elem * full_layers as f64,
        "a whole-context plane's row is not {elem} B an element"
    );
    assert_eq!(
        (ringed - mask).round(),
        2.0 * plan.hkv as f64 * elem * windowed as f64,
        "a windowed plane's row is not {elem} B an element"
    );
    println!(
        "{}: at capacity {c2} the planes cost {:.2} MiB",
        mahbot_inference::device::settled(),
        ((full - mask) * (c2 + 1) as f64 + (ringed - mask) * (ring_rows(c2) + 1) as f64)
            / (1024.0 * 1024.0)
    );
}
