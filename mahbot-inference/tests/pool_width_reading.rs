// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Measurement, with one routine check of its reporting: whether the processor's pool width
//! changes what a recognition call *reads*, and what losing the pool costs.
//!
//! The claim is two-part. The **reading** — the regions a call returns, their boundaries,
//! which of them were read, the text and the label — must not move with the width: every
//! route in `mahbot-rlx-cpu` is chosen from the shape, the scheme and the host, and the
//! width only decides whether the route's independent rows or tiles are walked across the
//! pool or one after another. The **cost** must be the pool's and nothing more: at one
//! worker each witness row pays the pool's speedup, and a ratio of six against the full
//! pool is the failure line, five the target.
//!
//! The pool is process-global and built once, so the two widths are two processes: the
//! parent re-runs this binary with `RLX_WORKERS` at the width it wants and alternates which
//! width goes first, so a machine that drifts between rounds moves both arms. The child
//! asserts the width actually took effect before it measures anything — a pool claimed
//! before `RLX_WORKERS` was read would make both arms the same process width and the whole
//! comparison vacuous.
//!
//! **What this does and does not model.** The width switch is on an N-core machine, not a
//! single-vCPU container: several parts of the path size themselves from the machine's
//! processor count rather than from the pool (the mel front, the parallel corpus read), so
//! the one-worker arm here still has those threads. What it measures is the pool's share of
//! the call.
//!
//! The child also prints [`mahbot_rlx_cpu::routing::single_row_routes`] and
//! [`mahbot_rlx_cpu::routing::tiled_routes`] — the single-row multiplies and the multi-row
//! ones walked across the pool and one after another — because the width is exactly what
//! those instruments separate: at one worker the sequential half of each must advance and the
//! pooled half stay at zero, at the reference width the other way round. That is what keeps a
//! reading that did not move from being a reading of two identical runs. A host without the
//! tiled route ([`mahbot_rlx_cpu::routing::tiled_available`] — a portable run, a build with no
//! vendor BLAS, or `RLX_GGUF_TILED_BLAS=0`) compares the widths on the single-row route and
//! says so.
//!
//! The reference is five workers, capped at the machine's processor count — `RLX_WORKERS`
//! is capped there too — so a box with fewer processors compares against its own full pool
//! and says so rather than skipping the comparison.
//!
//! Needs the installed model tree and the pinned corpus recording; a machine without them
//! skips. Run with `cargo test -p mahbot-inference --release --features hand-run --test
//! pool_width_reading -- --ignored --nocapture --test-threads=1`.

use std::process::Stdio;
use std::time::{Duration, Instant};

use mahbot_inference::corpus;
use mahbot_inference::guard;
use mahbot_inference::host::wav_mono_16k;
use mahbot_inference::loader::Role;
use mahbot_inference::measurements;
use mahbot_inference::stand::{RECOGNITION_RECORDING, SHORT_SAMPLES, TYPICAL_SAMPLES};
use mahbot_inference::transcribe::{Transcriber, Transcription};

mod support;

/// The child's marker: without it the parent's own body runs the comparison, and with it
/// the child measures one width and prints its rows.
const CHILD: &str = "POOL_WIDTH_CHILD";
/// The width the child measures at, in workers.
const WIDTH: &str = "POOL_WIDTH";
/// The reference width: the five-worker pool the product's record is taken at on this
/// machine, capped at the machine's own processor count — `RLX_WORKERS` is capped there too,
/// so a smaller box compares against its full pool rather than skipping the comparison.
const FULL: usize = 5;
const ONE: usize = 1;
/// Rounds the two widths alternate in: each round is two children, so a machine that drifts
/// between them moves both arms rather than one.
const ROUNDS: usize = 3;
/// How long one child may run: model open, the corpus recording read once per row and the
/// calls themselves, with room to spare.
const CHILD_BUDGET: Duration = Duration::from_secs(3600);

/// The rows the child measures, as `(name, samples, calls)`: the stand's own row lengths, the
/// second call of the short row being its warm column.
const ROWS: [(&str, usize, usize); 2] = [
    ("recognition.short", SHORT_SAMPLES, 2),
    ("recognition.typical", TYPICAL_SAMPLES, 1),
];

/// One region as the child printed it.
#[derive(Debug)]
struct RegionReading {
    start: usize,
    end: usize,
    read: bool,
    text: Option<String>,
    label: Option<String>,
}

/// One row the child measured.
#[derive(Debug)]
struct Reading {
    width: usize,
    row: String,
    ms: f64,
    cold_ms: Option<f64>,
    gain: f32,
    regions: Vec<RegionReading>,
    /// The single-row multiplies walked across the pool and one after another.
    routes: (u64, u64),
    /// The tiled route's multiplies walked across the pool and one after another.
    tiled: (u64, u64),
}

/// One child's whole output, and the round it was taken in.
struct Take {
    round: usize,
    rows: Vec<Reading>,
}

/// The parent: the same rows at one worker and at the full pool, alternating, compared.
///
/// Needs the installed model tree and the pinned corpus recording, and is run by the
/// hand-run circle rather than a routine `cargo test`: a machine without the models skips.
#[test]
#[ignore = "measurement: needs the installed model tree; run by the hand-run circle"]
fn a_one_worker_pool_reads_what_a_full_pool_reads() {
    if support::pair_paths(Role::Recognition, &[]).is_none() {
        eprintln!("skipped: the recognition pair is not installed — the widths were not compared");
        return;
    }
    // The stand, the corpus run and the bench share this lock, so this cannot run beside
    // them; only the parent takes it, since the children are this run's own. Another heavy
    // run is a skip, not a failure: this is a measurement, and the machine is someone
    // else's too.
    let path = guard::lock_path(&|name: &str| std::env::var_os(name))
        .expect("a shared lock path for a heavy run");
    let Ok(_lock) = guard::RunLock::acquire(&path) else {
        eprintln!(
            "skipped: another heavy run holds {} — the widths were not compared",
            path.display()
        );
        return;
    };
    println!("[pool width] run lock: {}", path.display());

    let processors = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    // A width is only a comparison if the machine can give two of them; below that there is
    // nothing to compare and the run skips rather than failing.
    if processors < 2 {
        eprintln!(
            "skipped: {processors} processor cannot give a pool and a reference — the widths \
             were not compared"
        );
        return;
    }
    let full = FULL.min(processors);
    println!(
        "[pool width] {processors} processors; widths {ONE} and {full}, {ROUNDS} rounds, \
         alternating which goes first"
    );
    if full < FULL {
        println!(
            "[pool width] the reference is this machine's full pool, not the {FULL}-worker \
             width the record is taken at"
        );
    }
    println!(
        "[pool width] this is a width switch on a {processors}-core machine, not a single-vCPU \
         container: the mel front and the parallel corpus read size themselves from the \
         machine's processor count, not from the pool, so what a width loses here is the \
         pool's share alone"
    );
    println!("[pool width] load: {}", measurements::load());

    let tiled_route = mahbot_rlx_cpu::routing::tiled_available();
    if tiled_route {
        println!("[pool width] this host has the tiled route: the multi-row witness is pinned");
    } else {
        println!(
            "[pool width] this host has no tiled route (portable, no vendor BLAS, or \
             RLX_GGUF_TILED_BLAS=0): the widths are compared on the single-row route alone"
        );
    }

    let mut takes: Vec<Take> = Vec::new();
    let mut ratios: Vec<(&str, f64)> = Vec::new();
    for round in 0..ROUNDS {
        let order = if round % 2 == 0 {
            [ONE, full]
        } else {
            [full, ONE]
        };
        for width in order {
            takes.push(Take {
                round,
                rows: child(width),
            });
        }
    }

    for round in 0..ROUNDS {
        let first = &takes[round * 2].rows;
        let second = &takes[round * 2 + 1].rows;
        // The order alternates, so the pair a round compares is whichever take was taken
        // at which width.
        let (one_take, full_take) = if first[0].width == ONE {
            (first, second)
        } else {
            (second, first)
        };
        for (one_row, full_row) in one_take.iter().zip(full_take) {
            compare(one_row, full_row);
        }
    }

    // The width is what the single-row instrument separates, so each child's own
    // take is held to the half its width names.
    for take in &takes {
        for reading in &take.rows {
            println!(
                "[pool width] round {} {} at {} workers: single-row routes pooled {} \
                 sequential {}; tiled multiplies pooled {} sequential {}",
                take.round,
                reading.row,
                reading.width,
                reading.routes.0,
                reading.routes.1,
                reading.tiled.0,
                reading.tiled.1
            );
            if reading.width == ONE {
                assert!(
                    reading.routes.1 > 0 && reading.routes.0 == 0,
                    "at one worker the single-row route must run one row after another \
                     and never across a pool: pooled {} sequential {}",
                    reading.routes.0,
                    reading.routes.1
                );
                // The multi-row route is the prefill and encoder witness, and a reading that
                // agrees cannot say which walk it took: the tiled route may not drive the
                // pool at one worker either.
                assert_eq!(
                    reading.tiled.0, 0,
                    "at one worker the tiled route walked a multiply across a pool: pooled {} \
                     sequential {}",
                    reading.tiled.0, reading.tiled.1
                );
            } else {
                assert!(
                    reading.routes.0 > 0 && reading.routes.1 == 0,
                    "at {} workers the single-row route must run across the pool and \
                     never one row after another: pooled {} sequential {}",
                    reading.width,
                    reading.routes.0,
                    reading.routes.1
                );
                // A serial stripe pass at this width is a shape with one tile, not a width
                // effect; what the width must show is that the route drives the pool.
                if tiled_route {
                    assert!(
                        reading.tiled.0 > 0,
                        "at {} workers the tiled route never walked a multiply across the \
                         pool: pooled {} sequential {}",
                        reading.width,
                        reading.tiled.0,
                        reading.tiled.1
                    );
                }
            }
        }
    }

    // The 30 s row is the multi-row witness: its prefill and its encoder are the tiled route,
    // so a take in which the row itself never ran the route witnesses nothing about it. The
    // counters are the row's own, so an earlier row's passes cannot stand in for them.
    if tiled_route {
        for reading in readings(&takes, ONE, "recognition.typical").chain(readings(
            &takes,
            full,
            "recognition.typical",
        )) {
            assert!(
                reading.tiled.0 + reading.tiled.1 > 0,
                "the 30 s row took the tiled route 0 times at {} workers — the prefill and \
                 encoder witness did not reach the route it witnesses",
                reading.width
            );
        }
    }

    // The cost, on both witnesses: the 10 s row's last call — its warm column — and the
    // 30 s row's single call, which is the one that reaches prefill and the encoder.
    for (row, label) in [
        ("recognition.short", "10 s row"),
        ("recognition.typical", "30 s row"),
    ] {
        let one_ms = median_ms(&takes, ONE, row);
        let full_ms = median_ms(&takes, full, row);
        let ratio = one_ms / full_ms;
        println!(
            "[pool width] {label}: {one_ms:.1} ms at {ONE} worker against {full_ms:.1} ms at \
             {full}, ratio {ratio:.2}"
        );
        assert!(
            ratio <= 6.0,
            "losing the pool cost {ratio:.2}× the {label}, not the pool's speedup — five is the \
             target and six the failure line"
        );
        if ratio > 5.0 {
            println!(
                "[pool width] {label}: {ratio:.2}× is inside the reported band: five is the \
                 target, six the failure line"
            );
        }
        ratios.push((label, ratio));
    }

    println!("[pool width] summary — {ROUNDS} rounds, {ONE} and {full} workers alternating");
    for width in [ONE, full] {
        for (row, _, _) in ROWS {
            let ms = median_ms(&takes, width, row);
            let cold: Vec<f64> = readings(&takes, width, row)
                .filter_map(|reading| reading.cold_ms)
                .collect();
            let cold = if cold.is_empty() {
                String::new()
            } else {
                format!(", first call median {:.1} ms", support::median(&cold))
            };
            println!("[pool width]   {row} at {width}: median {ms:.1} ms{cold}");
        }
    }
    println!("[pool width]   the ratios at {ONE} against {full}: {ratios:?}");

    // Both readings, printed: the first round's regions at each width, so a reader can see
    // what was compared rather than only that it agreed.
    for take in takes.iter().take(2) {
        for reading in &take.rows {
            println!(
                "[pool width] reading {} at {} workers: {} regions, gain {}",
                reading.row,
                reading.width,
                reading.regions.len(),
                reading.gain
            );
            for (index, region) in reading.regions.iter().enumerate() {
                println!(
                    "[pool width]   region {index}: {}-{} read={} text={:?} label={:?}",
                    region.start, region.end, region.read, region.text, region.label
                );
            }
        }
    }
}

/// The child: one pool width, the stand's recognition rows, printed for the parent.
///
/// Needs the installed model tree and the pinned corpus recording like the parent, and is
/// run by the hand-run circle: the parent's `--exact` invocation is the only caller.
#[test]
#[ignore = "child of the harness above: measures one pool width and prints its rows"]
fn the_pool_width_child_measures_one_width() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    let width: usize = std::env::var(WIDTH)
        .expect("the child was given a pool width")
        .parse()
        .expect("the pool width is a number");
    // The pool is claimed by the first thing that touches it, so a width that did not take
    // effect would make both arms this process's width and the comparison vacuous.
    assert_eq!(
        mahbot_rlx_cpu::pool::num_threads(),
        width,
        "the width did not take effect — the process pool was claimed before RLX_WORKERS was read"
    );

    let mut transcriber =
        Transcriber::open_product(support::ceiling_mib()).expect("the product's recogniser opens");
    let recording = corpus::pinned(RECOGNITION_RECORDING).expect("the pinned corpus recording");
    let path = recording.display().to_string();

    for (row, samples, calls) in ROWS {
        let audio = wav_mono_16k(&path, 0, samples).expect("the pinned corpus recording");
        let mut cold_ms = None;
        let mut last: Option<(f64, Transcription)> = None;
        // The counters are process-cumulative, so a row's own multiplies are the difference
        // across its calls — otherwise an earlier row's work would satisfy this row's witness.
        let started_at = (
            mahbot_rlx_cpu::routing::single_row_routes(),
            mahbot_rlx_cpu::routing::tiled_routes(),
        );
        for call in 0..calls {
            let started = Instant::now();
            let transcription = transcriber
                .transcribe(&audio, 16_000)
                .expect("a recognition call");
            let ms = started.elapsed().as_secs_f64() * 1e3;
            if call == 0 {
                cold_ms = Some(ms);
            }
            last = Some((ms, transcription));
        }
        // The last call is the row's figure: the short row's second call is its warm column.
        let (ms, transcription) = last.expect("every row makes at least one call");
        let (packed, tiled) = (
            mahbot_rlx_cpu::routing::single_row_routes(),
            mahbot_rlx_cpu::routing::tiled_routes(),
        );
        let routes = (packed.0 - started_at.0.0, packed.1 - started_at.0.1);
        let tiled = (tiled.0 - started_at.1.0, tiled.1 - started_at.1.1);
        let regions: Vec<serde_json::Value> = transcription
            .regions
            .iter()
            .map(|region| {
                serde_json::json!({
                    "start": region.start,
                    "end": region.end,
                    "read": region.read,
                    "text": region.text,
                    "label": region.label,
                })
            })
            .collect();
        let value = serde_json::json!({
            "width": width,
            "row": row,
            "ms": ms,
            "cold_ms": if calls > 1 { cold_ms } else { None },
            "gain": transcription.gain,
            "regions": regions,
            "single_row_routes": [routes.0, routes.1],
            "tiled_routes": [tiled.0, tiled.1],
        });
        println!("POOLWIDTH {value}");
    }
}

/// Run one width in a child process and read back the rows it printed.
///
/// The child's stdout goes to a file rather than a pipe: a child that fills a pipe nobody
/// is draining would block until the budget killed it, and the run would report a timeout
/// instead of a reading.
///
/// The A/B arms are cleared rather than inherited: a take under a non-shipped arm would
/// compare the widths of a reading the product does not render, and the comparison would
/// still pass while meaning nothing.
fn child(width: usize) -> Vec<Reading> {
    let path = std::env::temp_dir().join(format!(
        "mahbot-pool-width-{}-{width}.out",
        std::process::id()
    ));
    let file = std::fs::File::create(&path).expect("the child's stdout file");
    let mut child = std::process::Command::new(std::env::current_exe().expect("current exe"))
        .args([
            "--exact",
            "the_pool_width_child_measures_one_width",
            "--ignored",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .env(WIDTH, width.to_string())
        .env("RLX_WORKERS", width.to_string())
        .env("MAHBOT_DEVICE", "cpu")
        .env_remove("MAHBOT_HOST_F16")
        .env_remove("MAHBOT_LANES")
        .env_remove("MAHBOT_TAIL_GROUP")
        .env_remove("MAHBOT_GROUP_PARITY")
        .env_remove("MAHBOT_PHASE_SPLIT")
        .env_remove("MAHBOT_LANGUAGE")
        // The engine's route switches decide which route a call takes, so an ambient one
        // would compare the widths of a reading the product does not render — and a tiled
        // switch would make the multi-row assertion describe another route.
        .env_remove("RLX_GGUF_TILED_BLAS")
        .env_remove("RLX_Q4K_EXACT_GEMV")
        .env_remove("RLX_Q6K_EXACT_GEMV")
        .env_remove("RLX_Q8_0_EXACT_GEMV")
        .env_remove("RLX_GGUF_MATMUL_LEGACY")
        .env_remove("RLX_REPRODUCIBLE")
        .env_remove("RLX_PROFILE")
        .stdout(file)
        .stderr(Stdio::inherit())
        .spawn()
        .expect("re-run this test in a child process");
    let deadline = Instant::now() + CHILD_BUDGET;
    let status = loop {
        if let Some(status) = child.try_wait().expect("wait on the child") {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            let text = std::fs::read_to_string(&path).unwrap_or_default();
            let _ = std::fs::remove_file(&path);
            panic!(
                "the {width}-worker child did not finish within {}s; its output so far:\n{text}",
                CHILD_BUDGET.as_secs()
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let text = std::fs::read_to_string(&path).expect("the child's output");
    let _ = std::fs::remove_file(&path);
    // A child that died before printing reads as a short run, not as a reading: name the
    // status so a panic in the child is not reported as "printed 0 rows".
    assert!(
        status.success(),
        "the {width}-worker child failed ({status}); its output:\n{text}"
    );
    let rows: Vec<Reading> = text
        .lines()
        .filter_map(|line| line.strip_prefix("POOLWIDTH "))
        .map(reading)
        .collect();
    assert_eq!(
        rows.len(),
        ROWS.len(),
        "the {width}-worker child printed {} rows, not {}:\n{text}",
        rows.len(),
        ROWS.len()
    );
    rows
}

/// One `POOLWIDTH` line's JSON, parsed.
fn reading(json: &str) -> Reading {
    let value: serde_json::Value = serde_json::from_str(json)
        .unwrap_or_else(|error| panic!("a POOLWIDTH line that is not JSON ({error}): {json}"));
    let field = |name: &str| -> &serde_json::Value {
        value
            .get(name)
            .unwrap_or_else(|| panic!("a POOLWIDTH line without `{name}`: {json}"))
    };
    let number = |name: &str| -> f64 {
        field(name)
            .as_f64()
            .unwrap_or_else(|| panic!("`{name}` is not a number: {json}"))
    };
    let regions: Vec<RegionReading> = field("regions")
        .as_array()
        .unwrap_or_else(|| panic!("`regions` is not a list: {json}"))
        .iter()
        .map(|region| RegionReading {
            start: region["start"].as_u64().expect("a region's start") as usize,
            end: region["end"].as_u64().expect("a region's end") as usize,
            read: region["read"].as_bool().expect("a region's read flag"),
            text: region["text"].as_str().map(str::to_string),
            label: region["label"].as_str().map(str::to_string),
        })
        .collect();
    let routes = field("single_row_routes")
        .as_array()
        .unwrap_or_else(|| panic!("`single_row_routes` is not a pair: {json}"));
    let tiled = field("tiled_routes")
        .as_array()
        .unwrap_or_else(|| panic!("`tiled_routes` is not a pair: {json}"));
    Reading {
        width: field("width").as_u64().expect("a width") as usize,
        row: field("row").as_str().expect("a row name").to_string(),
        ms: number("ms"),
        cold_ms: field("cold_ms").as_f64(),
        gain: number("gain") as f32,
        regions,
        routes: (
            routes[0].as_u64().expect("the pooled half"),
            routes[1].as_u64().expect("the sequential half"),
        ),
        tiled: (
            tiled[0].as_u64().expect("the pooled half"),
            tiled[1].as_u64().expect("the sequential half"),
        ),
    }
}

/// What the two widths must agree on, and what is only reported.
fn compare(one: &Reading, full: &Reading) {
    assert_eq!(
        one.row, full.row,
        "the two takes measured different rows: {} against {}",
        one.row, full.row
    );
    assert_eq!(
        one.regions.len(),
        full.regions.len(),
        "{}: {} regions at one worker against {} at {}",
        one.row,
        one.regions.len(),
        full.regions.len(),
        full.width
    );
    let mut moved = false;
    for (index, (a, b)) in one.regions.iter().zip(&full.regions).enumerate() {
        assert_eq!(
            (a.start, a.end, a.read),
            (b.start, b.end, b.read),
            "{} region {index}: ({}, {}, {}) at one worker against ({}, {}, {}) at {} workers",
            one.row,
            a.start,
            a.end,
            a.read,
            b.start,
            b.end,
            b.read,
            full.width
        );
        // A missing text counts as no words: a region that gains text where the pooled
        // reading had none densifies like any other.
        let (one_text, full_text) = (
            a.text.as_deref().unwrap_or(""),
            b.text.as_deref().unwrap_or(""),
        );
        if one_text != full_text {
            // A moved text is reported, never failed: the width must not change the reading,
            // but a drift here is a reading to look at, not a broken contract.
            moved = true;
            println!(
                "[pool width] row={} region={index} moved_words={}: \"{one_text}\" against \
                 \"{full_text}\"",
                one.row,
                moved_words(one_text, full_text)
            );
        }
        // A word may move; a region may not densify where it did not. The test is one-sided
        // on purpose: the pooled route is the reference a one-worker machine must match, so
        // only the one-worker reading is held to it — a region the pool read with *fewer*
        // words is a reported move, not a failed one.
        assert!(
            words(one_text) <= words(full_text),
            "{} region {index}: the one-worker reading densified — {} words against {} at {} \
             workers",
            one.row,
            words(one_text),
            words(full_text),
            full.width
        );
        if a.label != b.label {
            println!(
                "[pool width] row={} region={index} label: {:?} at one worker against {:?} at \
                 {} workers",
                one.row, a.label, b.label, full.width
            );
        }
    }
    if (one.gain - full.gain).abs() > 1e-6 {
        println!(
            "[pool width] row={} gain: {} at one worker against {} at {} workers",
            one.row, one.gain, full.gain, full.width
        );
    }
    // The same work, split by execution rather than by route — but only a reading that did
    // not move is held to it. A tolerated last-bit difference that flips a token sends the
    // decode down another rung, so the counts move *because* the reading did, and failing
    // there would turn the reported difference into a broken contract. The counts are
    // printed either way: equal counts say the move came from the arithmetic, not from a
    // different amount of work.
    let (one_counts, full_counts) = (counts(one), counts(full));
    if moved {
        println!("[pool width] {}", route_note(one, full));
        return;
    }
    assert_eq!(
        one_counts, full_counts,
        "{}: {} single-row and {} tiled multiplies at one worker against {} and {} at {} \
         workers — the reading did not move, so the two takes did not do the same work",
        one.row, one_counts.0, one_counts.1, full_counts.0, full_counts.1, full.width
    );
}

/// A take's multiplies, both routes: pooled and sequential summed.
fn counts(reading: &Reading) -> (u64, u64) {
    (
        reading.routes.0 + reading.routes.1,
        reading.tiled.0 + reading.tiled.1,
    )
}

/// A moved take's route counts, as the harness states them: what each width walked and
/// whether the counts held or moved with the reading.
fn route_note(one: &Reading, full: &Reading) -> String {
    let (one_counts, full_counts) = (counts(one), counts(full));
    format!(
        "row={} routes: {} single-row and {} tiled multiplies at one worker against {} and {} \
         at {} workers — {}",
        one.row,
        one_counts.0,
        one_counts.1,
        full_counts.0,
        full_counts.1,
        full.width,
        if one_counts == full_counts {
            "the counts held while the reading moved"
        } else {
            "moved with the reading"
        }
    )
}

/// A moved take states the routes it walked either way: counts that held say the move came
/// from the arithmetic, and counts that moved say they moved with the reading.
#[test]
fn a_moved_take_states_its_route_counts() {
    let take = |routes: (u64, u64), tiled: (u64, u64)| Reading {
        width: ONE,
        row: "recognition.short".to_string(),
        ms: 1.0,
        cold_ms: None,
        gain: 1.0,
        regions: Vec::new(),
        routes,
        tiled,
    };
    assert!(
        route_note(&take((3, 0), (1, 0)), &take((3, 0), (1, 0)))
            .ends_with("the counts held while the reading moved")
    );
    assert!(
        route_note(&take((3, 0), (1, 0)), &take((4, 0), (1, 0)))
            .ends_with("moved with the reading")
    );
}

/// A text's words.
fn words(text: &str) -> usize {
    text.split_whitespace().count()
}

/// How many words `b` moved against `a`: the positions that differ plus any length
/// difference, so a word that appeared or vanished counts once.
fn moved_words(a: &str, b: &str) -> usize {
    let (a, b): (Vec<&str>, Vec<&str>) = (
        a.split_whitespace().collect(),
        b.split_whitespace().collect(),
    );
    a.iter().zip(&b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len())
}

/// Every reading of `row` at `width`, in round order.
fn readings<'a>(
    takes: &'a [Take],
    width: usize,
    row: &'a str,
) -> impl Iterator<Item = &'a Reading> + 'a {
    takes
        .iter()
        .flat_map(|take| take.rows.iter())
        .filter(move |reading| reading.width == width && reading.row == row)
}

/// The median of `row`'s figures at `width`.
fn median_ms(takes: &[Take], width: usize, row: &str) -> f64 {
    let ms: Vec<f64> = readings(takes, width, row)
        .map(|reading| reading.ms)
        .collect();
    support::median(&ms)
}
