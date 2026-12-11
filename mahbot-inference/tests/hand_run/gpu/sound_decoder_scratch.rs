// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The sound half's stage-4..6 group: the group reserves no panel on the cooperative implicit-GEMM
//! conv route and keeps it below the route's extent floor, the row's peak arena is the last
//! group's, and the six convolutions beat the panel route they replace. One subject at a time:
//! the route switch is process-global and a second subject's graphs would cross the memory ceiling.

use mahbot_inference::graphs::{self, DAC_MARGIN, DAC_WINDOW};
use mahbot_inference::loader::Role;

use crate::support;

/// The route's own switch: the class is admitted when it is unset or 1.
const ROUTE: &str = "RLX_WGPU_CONV_IMPLICIT";

/// Rounds the two arms are timed over.
const ROUNDS: usize = 9;

/// The stand's own synthesis length: `synthesis.typical` is a 90-frame part.
const TYPICAL_FRAMES: usize = 90;

/// The group this file is about: `codec_groups()[1]`, DAC stages 4..6 — `dac.blk.1`'s
/// three 384-channel dilated residuals and `dac.blk.2`'s three 192-channel ones.
const GROUP: usize = 1;

/// The extent floor that reproduces the previous tree's routing: above the 384-channel shapes'
/// extents and below the 192-channel ones'.
const PRE_CHANGE_FLOOR: &str = "30000";

/// Each of the two extent floors and the panel budget is a bisect lever, under which the group's
/// routing or its reservation is not the shipped one.
fn skip_without_the_route() -> bool {
    for key in [
        "RLX_WGPU_CONV_IMPLICIT_MIN_SPATIAL",
        "RLX_WGPU_IM2COL_MIN_SPATIAL",
        "RLX_WGPU_IM2COL_PANEL_BYTES",
    ] {
        if support::skip_on_bisect(key) {
            return true;
        }
    }
    if support::implicit_route_is_live() {
        return false;
    }
    eprintln!("skip: the implicit conv route needs the adapter's cooperative-matrix entry");
    true
}

/// The reservation: zero at the stand's 90-frame part and at the codec's 144- and 148-frame
/// windows, the panel the same graph books with the class off, and the panel the 384-channel
/// convs keep below the extent floor.
#[test]
#[ignore = "needs the models; asserts the group's reservation and its step census"]
fn the_group_reserves_no_panel() {
    let _solo = support::solo("the_group_reserves_no_panel");
    let Some(pair) = support::pair_of(Role::Synthesis) else {
        return;
    };
    if skip_without_the_route() {
        return;
    }
    // `(frames, the panel the group books without the class)`: the part's own window, the
    // codec's window, and the span every later window of a longer part runs.
    const PANELS: [(usize, u64); 3] = [
        (TYPICAL_FRAMES, 16_343_040),
        (DAC_WINDOW, 16_515_072),
        (DAC_WINDOW + DAC_MARGIN, 16_515_072),
    ];
    for (frames, booked) in PANELS {
        // The route pinned on, and the arena dropped before the class-off arm builds the group
        // again: holding both at once would book it twice.
        {
            let graph =
                support::with_env(ROUTE, "1", || support::codec_group(&pair, frames, GROUP));
            let census = support::schedule_census(&graph);
            let scratch = graph
                .arena_scratch_bytes()
                .expect("the wgpu backend reports the arena's scratch");
            assert_eq!(
                scratch, 0,
                "frames={frames}: the group reserves no panel ({census})"
            );
            // Six dilated residuals: one that fell to the direct kernel shows up here as five.
            assert!(
                census.split('+').any(|e| e == "conv1d_implicit:6"),
                "frames={frames}: six × conv1d_implicit in the group ({census})"
            );
            assert!(
                !census.split('+').any(|e| e.starts_with("im2col_gpu")),
                "frames={frames}: no im2col panel in the group ({census})"
            );
        }
        // The same graph with the class off books the panel the class removes.
        let class_off =
            support::with_env(ROUTE, "0", || support::codec_group(&pair, frames, GROUP));
        let census = support::schedule_census(&class_off);
        let scratch = class_off
            .arena_scratch_bytes()
            .expect("the wgpu backend reports the arena's scratch");
        assert_eq!(
            scratch, booked,
            "frames={frames}: the panel the class removes ({census})"
        );
    }

    // Below the floor the class does not reach: the 384-channel convs keep their panel, the
    // 192-channel ones stay on the route.
    let frames =
        mahbot_inference::reference::STAND_SYNTH_SHORT_SAMPLES / graphs::samples_per_frame();
    let graph = support::with_env(ROUTE, "1", || support::codec_group(&pair, frames, GROUP));
    let census = support::schedule_census(&graph);
    let scratch = graph
        .arena_scratch_bytes()
        .expect("the wgpu backend reports the arena's scratch");
    assert_eq!(
        scratch, 13_418_496,
        "frames={frames}: below the extent floor the 384-channel convs keep their panel \
         ({census})"
    );
    assert!(
        census.split('+').any(|e| e == "conv1d_implicit:3"),
        "frames={frames}: and the 192-channel ones stay on the route ({census})"
    );
    assert!(
        census.split('+').any(|e| e.starts_with("im2col_gpu")),
        "frames={frames}: on the panel ({census})"
    );
}

/// The largest of the three codec groups' built arenas, pinned exactly and attributed to the
/// group that sets it, beside the peak the same call holds under the previous tree's routing.
#[test]
#[ignore = "needs the models; asserts which codec group sets the row's peak and its size"]
fn the_row_peaks_on_the_last_group() {
    let _solo = support::solo("the_row_peaks_on_the_last_group");
    let Some(pair) = support::pair_of(Role::Synthesis) else {
        return;
    };
    if skip_without_the_route() {
        return;
    }
    let groups = graphs::codec_groups();
    /// `(frames, the row's peak, the peak under the previous tree's routing)`.
    const PEAKS: [(usize, u64, u64); 3] = [
        (TYPICAL_FRAMES, 311_001_520, 372_534_144),
        (DAC_WINDOW, 496_796_080, 576_908_160),
        (DAC_WINDOW + DAC_MARGIN, 510_558_640, 592_046_976),
    ];
    for (frames, peak_pinned, booked_pinned) in PEAKS {
        let mut arenas = Vec::new();
        for i in 0..groups.len() {
            // Group 0 is the front, built for the first window only; the others run the part.
            let len = if i == 0 {
                frames.min(graphs::FRONT_WINDOW)
            } else {
                frames
            };
            let graph = support::with_env(ROUTE, "1", || support::codec_group(&pair, len, i));
            let arena = graph
                .arena_bytes()
                .expect("the wgpu backend reports the arena's size");
            arenas.push((i, arena));
        }
        let (peak_group, peak) = arenas
            .iter()
            .copied()
            .max_by_key(|&(_, arena)| arena)
            .expect("the sound half has groups");
        assert_eq!(
            peak_group,
            groups.len() - 1,
            "frames={frames}: the last group sets the row's peak, not group {peak_group}"
        );

        // The previous tree's routing is reproduced with the extent floor, and its reservation
        // with the panel budget uncapped: the floor alone would leave the panel chunked, a state
        // no tree ran.
        let previous_tree = support::with_panel_budget(Some("0"), || {
            support::with_env(ROUTE, "1", || {
                support::with_env(
                    "RLX_WGPU_CONV_IMPLICIT_MIN_SPATIAL",
                    PRE_CHANGE_FLOOR,
                    || support::codec_group(&pair, frames, GROUP),
                )
            })
        });
        let mut booked = arenas.clone();
        booked[GROUP].1 = previous_tree
            .arena_bytes()
            .expect("the wgpu backend reports the arena's size");
        let (booked_group, booked_peak) = booked
            .iter()
            .copied()
            .max_by_key(|&(_, arena)| arena)
            .expect("the sound half has groups");
        assert_eq!(
            booked_group, GROUP,
            "frames={frames}: the changed group's own arena is what sets the booked peak"
        );
        assert_eq!(peak, peak_pinned, "frames={frames}: the row's peak");
        assert_eq!(
            booked_peak, booked_pinned,
            "frames={frames}: and the peak under the previous tree's routing"
        );
    }
}

/// The group's six convolutions against the chunked panel route they replace, paired over
/// [`ROUNDS`] rounds: the width has bought its residence with the call's time or it has not.
#[test]
#[ignore = "hand-run: asserts the group's six convolutions beat the panel route"]
fn the_group_is_faster_than_the_panel_route() {
    let _solo = support::solo("the_group_is_faster_than_the_panel_route");
    let Some(pair) = support::pair_of(Role::Synthesis) else {
        return;
    };
    if skip_without_the_route() {
        return;
    }
    let frames = TYPICAL_FRAMES;
    let mut on = support::with_env(ROUTE, "1", || support::codec_group(&pair, frames, GROUP));
    let mut off = support::with_env(ROUTE, "0", || support::codec_group(&pair, frames, GROUP));
    let on_in = support::filled_inputs(&on.runner.graph, 0.1);
    let off_in = support::filled_inputs(&off.runner.graph, 0.1);
    let (on_ms, off_ms, deltas) =
        support::paired_rounds(ROUNDS, &mut on, &on_in, &mut off, &off_in);
    let delta = support::median(&deltas);
    assert!(
        delta < 0.0,
        "the admitted convolutions are {delta:.3} ms slower than the panel route's \
         (route {:.3} ms, panel {:.3} ms)",
        support::median(&on_ms),
        support::median(&off_ms),
    );
}
