// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use mahbot_inference::graphs::{self, CACHE_BUCKET};
use mahbot_inference::loader::{Pair, Role};

use crate::support;

/// The pair, or a printed `skip:` when the installed tree has no models.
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

/// Distinct per layer, so a plane written into its neighbour's slot cannot pass.
fn seeded(layers: usize, rows: usize) -> Vec<f32> {
    (0..layers)
        .flat_map(|l| {
            support::ramped_row(rows)
                .into_iter()
                .map(move |v| v + l as f32)
        })
        .collect()
}

#[test]
#[ignore = "needs the installed model directory"]
fn a_rebuilt_cache_carries_the_live_rows_and_nothing_above_them() {
    let Some(pair) = pair() else { return };
    let cfg = pair.body.config().clone();
    let hkv = cfg.kv_heads * cfg.head_dim;
    const CAPACITY: usize = 8;
    const LIVE: usize = 5;
    let grown = CAPACITY + CACHE_BUCKET;
    let k = seeded(cfg.layers, LIVE * hkv);
    let v = seeded(cfg.layers, LIVE * hkv);

    let build = |capacity: usize| -> graphs::Compiled {
        let built = graphs::body_capacity_chain_planes(pair.body.clone(), capacity)
            .expect("build the plane-cache decode body");
        graphs::Compiled::new(built).expect("compile the plane-cache body")
    };
    let mut from = build(CAPACITY);
    let mask = from
        .runner
        .resident_cache_planes(cfg.layers, CAPACITY, LIVE, hkv, &k, &v)
        .expect("the seed rows land in the graph's own slots");
    assert_eq!(
        mask,
        graphs::resident_mask(LIVE, CAPACITY),
        "the seed answers the mask of the rows it wrote"
    );
    let rows = from
        .runner
        .read_plane_rows(cfg.layers, LIVE, hkv)
        .expect("the rebuild reads every layer's live rows");
    let mut to = build(grown);
    to.runner
        .write_plane_rows(cfg.layers, hkv, &rows)
        .expect("the rebuild writes every layer's live rows");

    // One read past the live rows answers both halves: what the rebuild carried, and that the
    // first row above them is the device's zero rather than a copy of a row the old graph
    // never had.
    let read = |graph: &graphs::Compiled| {
        graph
            .runner
            .read_plane_rows(cfg.layers, LIVE + 1, hkv)
            .expect("every layer's planes are readable")
    };
    let seeded_planes = read(&from);
    let rebuilt_planes = read(&to);
    for (l, (seeded, rebuilt)) in seeded_planes
        .chunks_exact(2)
        .zip(rebuilt_planes.chunks_exact(2))
        .enumerate()
    {
        for (name, src, rows) in [("k", &k, &seeded[0]), ("v", &v, &seeded[1])] {
            assert_eq!(
                &rows[..LIVE * hkv],
                &src[l * LIVE * hkv..(l + 1) * LIVE * hkv],
                "{name}{l} holds the rows the seed wrote"
            );
        }
        for (name, src, rows) in [("k", &k, &rebuilt[0]), ("v", &v, &rebuilt[1])] {
            assert_eq!(
                &rows[..LIVE * hkv],
                &src[l * LIVE * hkv..(l + 1) * LIVE * hkv],
                "{name}{l} kept its live rows through the rebuild"
            );
            assert!(
                rows[LIVE * hkv..].iter().all(|v| *v == 0.0),
                "{name}{l} is not zero above the live rows: {:?}",
                &rows[LIVE * hkv..]
            );
        }
    }
}
