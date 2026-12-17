// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use mahbot_rlx_ir::shape::Dim;
use mahbot_rlx_ir::{DType, Graph, GraphExt, Op, Shape};
use mahbot_rlx_wgpu::backend::WgpuExecutable;
use std::num::NonZeroUsize;

const F: DType = DType::F32;
const W: usize = 8;
const ROWS_A: usize = 4;
const ROWS_B: usize = 2;
/// The whole-cache append's outer indices (decode lanes) and its cache's row capacity.
const LANES: usize = 3;
const CAP: usize = 4;

fn two_caches() -> Graph {
    let mut g = Graph::new("kv_row_residency");
    let a = g.input("cache_a", Shape::new(&[ROWS_A, W], F));
    let b = g.input("cache_b", Shape::new(&[ROWS_B, W], F));
    let x = g.input("extra", Shape::new(&[ROWS_A, W], F));
    let out_a = g.add(a, x);
    let out_b = g.add(b, b);
    g.set_outputs(vec![out_a, out_b]);
    g
}

fn cache_is_the_output() -> Graph {
    let mut g = Graph::new("kv_row_identity");
    let c = g.input("cache", Shape::new(&[ROWS_A, W], F));
    g.set_outputs(vec![c]);
    g
}

fn rows(rows: usize, base: f32) -> Vec<f32> {
    (0..rows * W).map(|i| base + i as f32).collect()
}

fn row_of(v: &[f32], row: usize) -> &[f32] {
    &v[row * W..(row + 1) * W]
}

fn resident_caches() -> WgpuExecutable {
    let mut exe = WgpuExecutable::compile(two_caches());
    assert!(
        exe.bind_gpu_handle("cache_a", &rows(ROWS_A, 100.0)),
        "binding a graph input was refused"
    );
    assert!(
        exe.bind_gpu_handle("cache_b", &rows(ROWS_B, 200.0)),
        "binding a graph input was refused"
    );
    assert!(
        exe.register_kv_row_feed("cache_a", 0, None),
        "cache_a → output 0"
    );
    assert!(
        exe.register_kv_row_feed("cache_b", 1, None),
        "cache_b → output 1"
    );
    let _ = exe.run(&[]);
    exe
}

fn skip() -> bool {
    mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available())
}

#[test]
fn a_registration_answers_for_exactly_the_names_binding_accepts() {
    if skip() {
        return;
    }
    let mut exe = WgpuExecutable::compile(two_caches());
    assert!(
        !exe.register_kv_row_feed("not_an_input", 0, None),
        "a name that is not a graph input registered as a working row feed — a \
         consumer would feed it forever and never learn nothing moved"
    );
    assert!(
        !exe.set_gpu_handle_feed("not_an_input", 0),
        "a name that is not a graph input registered as a working prefix feed"
    );
    for (name, cap) in [("cache_a", ROWS_A), ("cache_b", ROWS_B)] {
        assert!(
            exe.bind_gpu_handle(name, &rows(cap, 0.0)),
            "{name}: bind_gpu_handle refused a graph input"
        );
        assert!(
            exe.register_kv_row_feed(name, 0, None),
            "{name}: register_kv_row_feed refused a name binding accepts"
        );
        assert!(
            exe.set_gpu_handle_feed(name, 0),
            "{name}: set_gpu_handle_feed refused a name binding accepts"
        );
    }
}

#[test]
fn a_feed_into_a_cache_this_executable_does_not_hold_reports_failure() {
    if skip() {
        return;
    }
    let mut exe = WgpuExecutable::compile(two_caches());
    assert!(
        exe.register_kv_row_feed("cache_a", 0, None),
        "cache_a → output 0"
    );
    assert!(
        !exe.feed_kv_row(0, 0, W),
        "a feed into a cache this executable never bound reported success"
    );
}

#[test]
fn a_row_outside_the_extent_the_cache_declares_is_refused_and_nothing_moves() {
    if skip() {
        return;
    }
    let mut exe = resident_caches();
    let extra = rows(ROWS_A, 900.0);
    let _ = exe.run(&[("extra", &extra)]);
    assert!(exe.feed_kv_row(0, ROWS_B - 1, W), "a row both caches have");
    let before_a = exe.read_gpu_handle("cache_a").expect("cache_a readable");
    let before_b = exe.read_gpu_handle("cache_b").expect("cache_b readable");
    let folded: Vec<f32> = row_of(&before_a, 0)
        .iter()
        .zip(&extra)
        .map(|(a, x)| a + x)
        .collect();
    assert_eq!(
        row_of(&before_a, ROWS_B - 1),
        folded.as_slice(),
        "the feed did not fold the output row into the cache"
    );
    assert!(
        !exe.feed_kv_row(0, ROWS_B, W),
        "a feed asked for a row past the extent cache_b declares reported success"
    );
    assert!(
        !exe.feed_kv_row(0, usize::MAX, W),
        "a feed at usize::MAX reported success — the extent bound wrapped"
    );
    assert!(
        !exe.feed_kv_row(usize::MAX, 0, W),
        "a feed from usize::MAX reported success — the source bound wrapped"
    );
    assert_eq!(
        exe.read_gpu_handle("cache_a").expect("cache_a readable"),
        before_a,
        "a failed feed left cache_a written into — the call reports failure for \
         the whole set, so no name may have moved"
    );
    assert_eq!(
        exe.read_gpu_handle("cache_b").expect("cache_b readable"),
        before_b,
        "a failed feed changed cache_b"
    );
}

#[test]
fn a_feed_whose_row_already_sits_in_the_resident_cache_still_succeeds() {
    if skip() {
        return;
    }
    let mut exe = WgpuExecutable::compile(cache_is_the_output());
    let seed = rows(ROWS_A, 1.0);
    assert!(exe.bind_gpu_handle("cache", &seed));
    assert!(exe.register_kv_row_feed("cache", 0, None));
    assert_eq!(
        exe.run(&[])[0],
        seed,
        "the graph did not hand its cache input back"
    );
    assert!(
        exe.feed_kv_row(1, 1, W),
        "a row write where the row already sits reported failure"
    );
    assert_eq!(
        exe.read_gpu_handle("cache").expect("cache readable"),
        seed,
        "the no-op row write moved bytes"
    );
    assert!(exe.feed_kv_row(0, 1, W), "row 0 → row 1");
    assert_eq!(
        row_of(&exe.read_gpu_handle("cache").expect("cache readable"), 1),
        row_of(&seed, 0),
        "the aliased row write did not relocate the row"
    );
}

#[test]
fn a_ringed_row_feed_wraps_the_position_and_an_unringed_one_lands_where_it_is_told() {
    if skip() {
        return;
    }
    let seed = rows(ROWS_A, 1.0);
    let mut exe = WgpuExecutable::compile(cache_is_the_output());
    assert!(exe.bind_gpu_handle("cache", &seed));
    assert!(
        exe.register_kv_row_feed("cache", 0, NonZeroUsize::new(ROWS_A)),
        "a plane whose mask can show all four of its slots"
    );
    let _ = exe.run(&[]);
    assert!(exe.feed_kv_row(0, 6, W), "position 6 of a four-slot ring");
    assert_eq!(
        row_of(
            &exe.read_gpu_handle("cache").expect("cache readable"),
            6 % ROWS_A
        ),
        row_of(&seed, 0),
        "position 6 did not land at slot 2"
    );

    assert!(
        exe.register_kv_row_feed("cache", 0, None),
        "the same plane addressed by row index"
    );
    assert!(exe.feed_kv_row(1, 2, W), "row 1 → row 2");
    assert_eq!(
        row_of(&exe.read_gpu_handle("cache").expect("cache readable"), 2),
        row_of(&seed, 1),
        "an unringed feed did not land at the row it was told"
    );
    assert!(
        !exe.feed_kv_row(0, 6, W),
        "an unringed feed wrote a row past the four slots the plane declares"
    );
}

#[test]
fn a_row_readback_answers_what_the_whole_handle_readback_answers() {
    if skip() {
        return;
    }
    let mut exe = resident_caches();
    let extra = rows(ROWS_A, 900.0);
    let _ = exe.run(&[("extra", &extra)]);
    assert!(
        exe.feed_kv_row(0, 1, W),
        "fold the output row into both caches"
    );
    let whole = exe.read_gpu_handle("cache_a").expect("cache_a readable");
    assert_ne!(
        row_of(&whole, 0),
        row_of(&whole, 1),
        "the two rows are identical, so the assertions below cannot tell a row \
         read from a read of the wrong one"
    );
    for row in 0..ROWS_A {
        let got = exe
            .read_gpu_handle_row("cache_a", row, W)
            .unwrap_or_else(|| panic!("row {row} of a resident cache answered nothing"));
        assert_eq!(
            got.len(),
            W,
            "the readback returned the handle ({} values), not the {W}-wide row",
            got.len()
        );
        assert_eq!(
            got,
            row_of(&whole, row),
            "row {row} disagrees with the whole-handle readback of the same cache"
        );
    }
    assert!(
        exe.read_gpu_handle_row("cache_a", ROWS_A, W).is_none(),
        "a row past the cache's extent answered bytes"
    );
    assert!(
        exe.read_gpu_handle_row("cache_a", 0, 0).is_none(),
        "a zero-length row answered bytes"
    );
    assert!(
        exe.read_gpu_handle_row("cache_a", usize::MAX, W).is_none(),
        "a row readback at usize::MAX answered bytes — the extent bound wrapped"
    );
    assert!(
        exe.bind_gpu_handle("cache_a", &rows(ROWS_A + 2, 400.0)),
        "binding a graph input was refused"
    );
    assert!(
        exe.read_gpu_handle_row("cache_a", ROWS_A, W).is_none(),
        "a row past the declared extent answered from an over-long host mirror"
    );
    assert!(
        exe.read_gpu_handle_row("cache_a", ROWS_A - 1, W).is_some(),
        "the last row the cache declares is inside its extent"
    );
}

#[test]
fn an_output_row_answers_the_run_and_refuses_rows_it_does_not_have() {
    if skip() {
        return;
    }
    let mut exe = WgpuExecutable::compile(two_caches());
    let (a, b, extra) = (
        rows(ROWS_A, 100.0),
        rows(ROWS_B, 200.0),
        rows(ROWS_A, 900.0),
    );
    let outs = exe.run(&[("cache_a", &a), ("cache_b", &b), ("extra", &extra)]);
    let (whole_a, whole_b) = (&outs[0], &outs[1]);
    for row in 0..ROWS_A {
        assert_eq!(
            exe.read_output_row(0, row, W).as_deref(),
            Some(row_of(whole_a, row)),
            "output 0 row {row} disagrees with the output the run answered"
        );
    }
    assert_eq!(
        exe.read_output_row(1, ROWS_B - 1, W).as_deref(),
        Some(row_of(whole_b, ROWS_B - 1)),
        "output 1's last row disagrees with the output the run answered"
    );
    for (out_idx, row, row_inner, why) in [
        (2, 0, W, "an output this graph does not have"),
        (0, ROWS_A, W, "a row past output 0's extent"),
        (0, 0, 0, "a zero-length row"),
        (0, usize::MAX, W, "a row index that would wrap"),
    ] {
        assert!(
            exe.read_output_row(out_idx, row, row_inner).is_none(),
            "{why}: asked for output {out_idx} row {row} of {row_inner}, and answered bytes"
        );
    }
    let mut g = Graph::new("empty_output_row");
    let x = g.input("x", Shape::new(&[1, 1, 4], F));
    let sum = g.add(x, x);
    let empty = g.add_node(
        mahbot_rlx_ir::Op::Expand {
            target_shape: vec![0, 1, 4],
        },
        vec![x],
        Shape::new(&[0, 1, 4], F),
    );
    g.set_outputs(vec![sum, empty]);
    let mut exe = WgpuExecutable::compile(g);
    let outs = exe.run(&[("x", &[1.0, 2.0, 3.0, 4.0])]);
    assert!(
        outs[1].is_empty(),
        "the zero-element output must read back empty"
    );
    assert_eq!(
        exe.read_output_row(0, 0, 4).as_deref(),
        Some(&[2.0, 4.0, 6.0, 8.0][..]),
        "the output beside an empty one still reads its row"
    );
    assert!(
        exe.read_output_row(1, 0, 4).is_none(),
        "a slot that declares no rows answered an empty vector instead of refusing"
    );
}

#[test]
fn a_batch_readback_answers_a_steps_requests_in_one_call() {
    if skip() {
        return;
    }
    let mut exe = resident_caches();
    let extra = rows(ROWS_A, 900.0);
    let _ = exe.run(&[("extra", &extra)]);
    assert!(
        exe.feed_kv_row(0, 1, W),
        "fold the output row into both caches"
    );
    let whole_a = exe.read_gpu_handle("cache_a").expect("cache_a readable");
    let whole_b = exe.read_gpu_handle("cache_b").expect("cache_b readable");
    let requests = [
        ("cache_a", 0, W),
        ("cache_b", 0, W),
        ("cache_b", ROWS_B, W),
        ("cache_a", 2, W),
        ("not_here", 0, W),
        ("cache_a", 0, 0),
        ("cache_b", ROWS_B - 1, W),
        ("cache_a", ROWS_A - 1, W),
    ];
    let want = [
        Some(row_of(&whole_a, 0)),
        Some(row_of(&whole_b, 0)),
        None,
        Some(row_of(&whole_a, 2)),
        None,
        None,
        Some(row_of(&whole_b, ROWS_B - 1)),
        Some(row_of(&whole_a, ROWS_A - 1)),
    ];
    let answers = exe.read_gpu_handle_rows(&requests);
    assert_eq!(
        answers.len(),
        requests.len(),
        "the batch answered {} of {} requests",
        answers.len(),
        requests.len()
    );
    for (i, (got, want)) in answers.iter().zip(want).enumerate() {
        assert_eq!(
            got.as_deref(),
            want,
            "request {i} {:?} answered {got:?}, not {want:?}",
            requests[i]
        );
    }
    assert_eq!(
        exe.read_gpu_handle_rows(&requests),
        answers,
        "the same requests answered differently on the second call"
    );
    for (name, whole) in [("cache_a", &whole_a), ("cache_b", &whole_b)] {
        assert_eq!(
            exe.read_gpu_handle(name).as_deref(),
            Some(whole.as_slice()),
            "{name} reads back differently after a batch that refused a request for it"
        );
    }
    let mirror = rows(ROWS_A, 400.0);
    assert!(
        exe.bind_gpu_handle("cache_a", &mirror),
        "binding a graph input was refused"
    );
    assert_eq!(
        exe.read_gpu_handle_rows(&[("cache_a", 1, W), ("cache_a", 0, W)])[0].as_deref(),
        Some(row_of(&mirror, 1)),
        "a row of a handle this executable holds only on the host answered nothing"
    );
    let mixed = exe.read_gpu_handle_rows(&[("cache_a", 0, W), ("cache_b", 0, W)]);
    assert_eq!(
        (mixed[0].as_deref(), mixed[1].as_deref()),
        (Some(row_of(&mirror, 0)), Some(row_of(&whole_b, 0))),
        "a batch mixing a host-held row with an arena-held one answered the wrong rows"
    );
}

#[test]
fn a_row_readback_of_a_cache_this_executable_does_not_hold_answers_nothing() {
    if skip() {
        return;
    }
    let mut exe = resident_caches();
    assert!(
        exe.feed_kv_row(0, 1, W),
        "fold the output row into both caches"
    );
    let whole = exe.read_gpu_handle("cache_a").expect("cache_a readable");
    assert_eq!(
        exe.read_gpu_handle_row("cache_a", 0, W).as_deref(),
        Some(row_of(&whole, 0))
    );
    let mut clone = exe.clone_for_cache();
    assert!(
        !clone.has_gpu_handle("cache_a"),
        "a clone reported a handle whose rows its storage does not hold"
    );
    assert!(
        clone.register_kv_row_feed("cache_a", 0, None),
        "a resolved clone cannot register a name it can bind"
    );
    assert!(
        !clone.feed_kv_row(0, 1, W),
        "a clone fed a cache whose rows its storage does not hold"
    );
    assert!(
        clone.read_gpu_handle_row("cache_a", 0, W).is_none(),
        "a clone answered a row of a cache it does not hold"
    );
    let extra = rows(ROWS_A, 900.0);
    assert!(clone.bind_gpu_handle("cache_a", &rows(ROWS_A, 7.0)));
    assert!(clone.register_kv_row_feed("cache_a", 0, None));
    let _ = clone.run(&[("extra", &extra)]);
    assert!(
        clone.feed_kv_row(0, 1, W),
        "a re-seeded clone still refuses its own cache's row"
    );
    let re = clone.read_gpu_handle("cache_a").expect("cache_a readable");
    let folded: Vec<f32> = row_of(&re, 0)
        .iter()
        .zip(&extra)
        .map(|(a, x)| a + x)
        .collect();
    assert_eq!(
        row_of(&re, ROWS_B - 1),
        folded.as_slice(),
        "the re-seeded clone did not fold the output row in"
    );
}

#[test]
fn a_clone_keeps_the_prefix_feed_its_parent_was_registered_with() {
    if skip() {
        return;
    }
    let dyn_shape = Shape::from_dims(&[Dim::Dynamic(0), Dim::Static(W)], F);
    let mut g = Graph::new("kv_prefix_feed_clone");
    let cache = g.input("cache", dyn_shape);
    let out = g.add(cache, cache);
    g.set_outputs(vec![out]);
    let mut exe = WgpuExecutable::compile(g);
    let seed = rows(ROWS_A, 5.0);
    let _ = exe.run(&[("cache", &seed)]);
    assert!(
        exe.set_gpu_handle_feed("cache", 0),
        "register a prefix feed"
    );
    let mut clone = exe.clone_for_cache();
    let _ = clone.run(&[("cache", &seed)]);
    assert!(
        clone.has_gpu_handle("cache"),
        "the clone ran without folding its parent's prefix feed in — the \
         registration was dropped with the storage it was made in"
    );
}

#[test]
fn a_recompile_drops_the_resident_marks_the_arena_went_with() {
    if skip() {
        return;
    }
    let dyn_shape = Shape::from_dims(&[Dim::Dynamic(0), Dim::Static(W)], F);
    let mut g = Graph::new("kv_row_recompile");
    let cache = g.input("cache", dyn_shape);
    let out = g.add(cache, cache);
    g.set_outputs(vec![out]);
    let mut exe = WgpuExecutable::compile(g);
    let seed = rows(ROWS_A, 5.0);
    let _ = exe.run(&[("cache", &seed[..ROWS_B * W])]);
    assert!(exe.bind_gpu_handle("cache", &seed[..ROWS_B * W]), "bind");
    assert!(
        exe.register_kv_row_feed("cache", 0, None),
        "cache → output 0"
    );
    let _ = exe.run(&[("cache", &seed[..ROWS_B * W])]);
    assert!(exe.feed_kv_row(0, 1, W), "fold the output row in");
    let doubled: Vec<f32> = row_of(&seed, 0).iter().map(|v| v * 2.0).collect();
    assert_eq!(
        exe.read_gpu_handle_row("cache", 1, W).as_deref(),
        Some(doubled.as_slice()),
        "the resident cache does not hold the fed row"
    );
    let _ = exe.run(&[("cache", &seed)]);
    assert!(
        !exe.feed_kv_row(0, 1, W),
        "a feed reported success against a rebuilt, zeroed cache"
    );
    assert!(
        exe.read_gpu_handle_row("cache", 0, W).is_none(),
        "a row readback answered from the storage that was rebuilt"
    );
    assert!(
        exe.read_gpu_handle("cache").is_none(),
        "a whole-handle readback answered an empty tensor from the rebuilt storage"
    );
    assert!(
        !exe.has_gpu_handle("cache"),
        "a handle whose rows went with the rebuilt arena still reported as held"
    );
}

#[test]
fn a_resident_write_lands_in_the_rows_the_slot_holds_and_nowhere_else() {
    if skip() {
        return;
    }
    let mut exe = resident_caches();
    let before = exe.read_gpu_handle_rows(&[("cache_b", 0, W), ("cache_b", ROWS_B - 1, W)]);
    assert!(
        !exe.write_gpu_handle_rows("not_here", 0, W, &rows(1, 0.0)),
        "a write to a name this executable does not hold reported success"
    );
    assert!(
        !exe.write_gpu_handle_rows("cache_b", ROWS_B, W, &rows(1, 0.0)),
        "a write to a row past the slot's extent reported success"
    );
    assert!(
        !exe.write_gpu_handle_rows("cache_b", ROWS_B - 1, W, &rows(2, 0.0)),
        "a write whose span runs past the slot's extent reported success"
    );
    assert_eq!(
        exe.read_gpu_handle_rows(&[("cache_b", 0, W), ("cache_b", ROWS_B - 1, W)]),
        before,
        "a refused write moved the rows it could not reach"
    );
    let written = rows(1, 700.0);
    assert!(
        exe.write_gpu_handle_rows("cache_b", ROWS_B - 1, W, &written),
        "a write to the slot's last row was refused"
    );
    assert_eq!(
        exe.read_gpu_handle_rows(&[("cache_b", ROWS_B - 1, W)])[0].as_deref(),
        Some(written.as_slice()),
        "the row a resident write landed in did not read back as written"
    );
}

/// The whole-cache append: `LANES` outer indices of one cache, each with a single row landing at
/// `pos = CAP` — the batched decode's per-pass append.
fn whole_cache_append() -> WgpuExecutable {
    let mut g = Graph::new("kv_append_whole_cache");
    let cache_shape = Shape::new(&[LANES, CAP + 1, W], F);
    let cache = g.input("cache", cache_shape.clone());
    let row = g.input("row", Shape::new(&[LANES, 1, W], F));
    let out = g.add_node(
        Op::KvAppend { axis: 1, pos: CAP },
        vec![cache, row],
        cache_shape,
    );
    g.set_outputs(vec![out]);
    WgpuExecutable::compile(g)
}

/// The cache an append over `host` must leave behind: every outer index's own row at `pos = CAP`.
fn appended(host: &[f32], row_in: &[f32]) -> Vec<f32> {
    let mut want = host.to_vec();
    for lane in 0..LANES {
        let dst = (lane * (CAP + 1) + CAP) * W;
        want[dst..dst + W].copy_from_slice(&row_in[lane * W..(lane + 1) * W]);
    }
    want
}

fn whole_cache_append_inputs() -> (Vec<f32>, Vec<f32>) {
    let host: Vec<f32> = (0..LANES * (CAP + 1) * W).map(|i| i as f32).collect();
    let row_in: Vec<f32> = (0..LANES * W).map(|i| 900.0 + i as f32).collect();
    (host, row_in)
}

#[test]
fn a_whole_cache_append_writes_every_outer_rows_own_row() {
    if skip() {
        return;
    }
    let mut exe = whole_cache_append();
    assert_eq!(
        exe.test_step_names(),
        vec!["buffer_copy_rows"],
        "a whole-cache append is one row-move step, not one copy step per outer index"
    );
    let wgpu = mahbot_rlx_wgpu::device::wgpu_device().expect("wgpu device");
    assert_eq!(
        exe.test_copy_routes(&wgpu.device),
        vec!["device"],
        "the append took the host route on an arena that binds both operands: the device arm is \
         the one this test measures"
    );
    let (host, row_in) = whole_cache_append_inputs();
    let got = exe.run(&[("cache", &host), ("row", &row_in)]);
    assert_eq!(got.len(), 1, "the graph has one output");
    assert_eq!(
        got[0],
        appended(&host, &row_in),
        "the append did not write one row per outer index"
    );
}

/// The forced host route stands in for the sharded arena's arm, which this host cannot reach: the
/// row move batches its device copies there instead of dispatching one row kernel.
#[test]
fn a_whole_cache_append_on_the_host_route_writes_every_outer_rows_own_row() {
    if skip() {
        return;
    }
    let force_host = mahbot_rlx_ir::env::scoped("RLX_WGPU_HOST_BUFFER_COPY", "1");
    let mut exe = whole_cache_append();
    let wgpu = mahbot_rlx_wgpu::device::wgpu_device().expect("wgpu device");
    assert_eq!(
        exe.test_copy_routes(&wgpu.device),
        vec!["host"],
        "the scoped switch did not reach the route: this run would measure the device arm"
    );
    let (host, row_in) = whole_cache_append_inputs();
    let got = exe.run(&[("cache", &host), ("row", &row_in)]);
    drop(force_host);
    assert_eq!(got.len(), 1, "the graph has one output");
    assert_eq!(
        got[0],
        appended(&host, &row_in),
        "the host row move read back and wrote only some of the rows — it is one device-side \
         batch, never a round trip"
    );
}

/// The row move's scalar arm: a 24-byte row (`W_ODD = 6` floats) is not a whole number of `vec4`
/// groups, so the aligned geometry `W = 8` uses never reaches this branch of `copy.wgsl`.
#[test]
fn a_whole_cache_append_of_rows_that_are_not_whole_vectors_writes_every_outer_rows_own_row() {
    const W_ODD: usize = 6;
    if skip() {
        return;
    }
    let mut g = Graph::new("kv_append_whole_cache_odd_rows");
    let cache_shape = Shape::new(&[LANES, CAP + 1, W_ODD], F);
    let cache = g.input("cache", cache_shape.clone());
    let row = g.input("row", Shape::new(&[LANES, 1, W_ODD], F));
    let out = g.add_node(
        Op::KvAppend { axis: 1, pos: CAP },
        vec![cache, row],
        cache_shape,
    );
    g.set_outputs(vec![out]);
    let mut exe = WgpuExecutable::compile(g);
    assert_eq!(
        exe.test_step_names(),
        vec!["buffer_copy_rows"],
        "a whole-cache append is one row-move step, not one copy step per outer index"
    );
    let host: Vec<f32> = (0..LANES * (CAP + 1) * W_ODD).map(|i| i as f32).collect();
    let row_in: Vec<f32> = (0..LANES * W_ODD).map(|i| 900.0 + i as f32).collect();
    let mut want = host.clone();
    for lane in 0..LANES {
        let dst = (lane * (CAP + 1) + CAP) * W_ODD;
        want[dst..dst + W_ODD].copy_from_slice(&row_in[lane * W_ODD..(lane + 1) * W_ODD]);
    }
    let got = exe.run(&[("cache", &host), ("row", &row_in)]);
    assert_eq!(got.len(), 1, "the graph has one output");
    assert_eq!(
        got[0], want,
        "the scalar row move wrote only some of the rows: a row of {W_ODD} floats is 24 B, so the \
         kernel takes `gid.y` per row and strides both operands by whole rows"
    );
}

#[test]
fn mirror_handle_spans_answer_storage_bytes_and_accept_an_in_range_empty_span() {
    if skip() {
        return;
    }
    let mut exe = WgpuExecutable::compile(two_caches());
    let values = rows(ROWS_A, 100.0);
    assert!(exe.bind_gpu_handle("cache_a", &values));
    let len = ROWS_A * W;
    let answers = exe.read_gpu_handle_spans(&[
        ("cache_a", 0, len),
        ("cache_a", 0, 0),
        ("cache_a", len, 0),
        ("cache_a", len + 1, 0),
        ("cache_a", 0, len + 1),
        ("missing", 0, 0),
    ]);
    let want: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(answers[0].as_deref(), Some(want.as_slice()));
    assert_eq!(answers[1], Some(Vec::new()));
    assert_eq!(answers[2], Some(Vec::new()));
    assert_eq!(answers[3], None);
    assert_eq!(answers[4], None);
    assert_eq!(answers[5], None);
}
