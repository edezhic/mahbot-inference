// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! What the measurement tests share: the pinned listen witness and the
//! conditioning its answer was taken with, and the helpers the harnesses that
//! price packed multiplies use.

#![allow(dead_code)] // each binary takes the subset it uses

use std::sync::Arc;

use mahbot_inference::emit::LoaderWeights;
use mahbot_inference::graphs;
use mahbot_inference::loader::{self, Pair, Role};
use mahbot_inference::tokenizer::Decoder;
use mahbot_inference::transcribe::Transcriber;
use mahbot_rlx_flow::{BuiltModel, ModelFlow};
use mahbot_rlx_ir::quant::QuantScheme;
use mahbot_rlx_ir::{DType, Graph, Op, Shape, Tick};
use mahbot_rlx_runtime::{Device, Session};

/// The body's first `layers` blocks, built the way the product builds it, with the attention
/// form given. The helper sets the stage fields `graphs::body_new_rows_head_chain` sets, so a
/// test can pin an arm the installed file does not take, and plans the joins through
/// `graphs::fuse_projection` and `graphs::fuse_gate_up` — the product's own naming.
///
/// The feed-forward's join is planned and reported, so the stage fuses gate+up exactly when the
/// file admits it. `None` when the file's schemes cannot join the attention form asked for — the
/// caller decides whether that is a skip or a failure, since the form is the caller's choice and
/// the file's to admit. It panics on a name the file does not carry: absence of a model is a
/// skip, a model that is present but wrong is a failure.
pub fn body_graph(
    pair: &Arc<Pair>,
    fuse: graphs::AttentionFuse,
    layers: usize,
    rows: usize,
    head: bool,
) -> Option<BuiltModel> {
    let mut weights = LoaderWeights::new(pair.body.clone());
    let fused_gate_up =
        graphs::fuse_gate_up(&mut weights, layers, "").expect("plan the feed-forward join");
    if let Some((parts, joined)) = fuse.plan() {
        let planned = graphs::fuse_projection(&mut weights, layers, "", parts, joined)
            .expect("plan the attention join");
        if !planned {
            return None;
        }
    }
    Some(
        ModelFlow::new(format!("body_{fuse:?}_r{rows}"))
            .with_profile(graphs::profile())
            .input("x", Shape::new(&[rows, pair.body.config().d], DType::F32))
            .layer_stage(graphs::BodyStateStage {
                model: pair.body.clone(),
                m: rows,
                prefix: 0,
                layers: 0..layers,
                masked: false,
                row_first: false,
                head,
                plane_cache: false,
                lane_cache: false,
                packed_feed: false,
                fuse,
                fused_gate_up,
            })
            .output("hidden")
            .build(&mut weights)
            .expect("build the body"),
    )
}

/// The least of `samples`: the quietest round of one call.
pub fn least(samples: &[f64]) -> f64 {
    samples.iter().copied().fold(f64::INFINITY, f64::min)
}

/// The greatest of `samples`: the loudest round, `least`'s mirror, seeded so an
/// all-negative arm reports its own bound rather than zero.
pub fn greatest(samples: &[f64]) -> f64 {
    samples.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

/// The median of `samples`; every caller passes an odd count, so it is the middle
/// sample after sorting.
pub fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("timings compare"));
    sorted[sorted.len() / 2]
}

/// The process's CPU time so far — user plus system, every thread — in seconds.
///
/// A paired take on a loaded machine reads this rather than the wall clock: the work is
/// the same whether or not it waits for a core, so a share of the call that a switch moves
/// stays visible while the wall clock swings by multiples.
///
/// Panics where the platform cannot be asked: a take that priced a call without this would
/// be pricing the wall clock instead.
pub fn cpu_seconds() -> f64 {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
        assert_eq!(
            unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) },
            0,
            "the process's own rusage"
        );
        let usage = unsafe { usage.assume_init() };
        let seconds = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
        seconds(usage.ru_utime) + seconds(usage.ru_stime)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    panic!("the CPU clock is read through getrusage, which this platform has no reader for")
}

/// One packed weight's bytes, generated rather than quantized: a deterministic
/// ramp with the f16 scale fields pinned to a finite exponent, the shape
/// `mahbot-rlx-wgpu/tests/common/mod.rs::packed_gguf_weight` uses. Only the timing is
/// read, so the values need only be finite.
pub fn packed_ramp(scheme: QuantScheme, len: usize) -> Vec<u8> {
    let block_bytes = scheme.gguf_block_bytes() as usize;
    // Byte offsets within a block whose high half is an f16 exponent: Q4_K's `d`
    // and `dmin` at its head, Q6_K's `d` at its tail, Q8_0's `d` at its head.
    let f16_high: &[usize] = match scheme {
        QuantScheme::GgufQ4K => &[1, 3],
        QuantScheme::GgufQ6K => &[209],
        QuantScheme::GgufQ8_0 => &[1],
        other => panic!("{other:?} has no packed ramp"),
    };
    let mut state = 7u32;
    (0..len)
        .map(|i| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let byte = (state >> 24) as u8;
            if f16_high.contains(&(i % block_bytes)) {
                0x08 | (byte & 0x03)
            } else {
                byte & 0x3F
            }
        })
        .collect()
}

/// Every input the graph declares, at its declared shape, its `i`-th element from
/// `value` — the timing does not read the inputs, but a denormal or a NaN would
/// change what the arithmetic costs.
fn inputs_with(graph: &Graph, value: impl Fn(usize) -> f32) -> Vec<(String, Vec<f32>)> {
    graph
        .nodes()
        .iter()
        .filter_map(|node| match &node.op {
            Op::Input { name } => Some((
                name.clone(),
                (0..node.shape.num_elements().expect("a static input shape"))
                    .map(&value)
                    .collect(),
            )),
            _ => None,
        })
        .collect()
}

/// [`inputs_with`] at one value.
pub fn filled_inputs(graph: &Graph, fill: f32) -> Vec<(String, Vec<f32>)> {
    inputs_with(graph, |_| fill)
}

/// [`filled_inputs`] at zero, ready for one run of the whole frame.
pub fn zero_inputs(graph: &Graph) -> Vec<(String, Vec<f32>)> {
    filled_inputs(graph, 0.0)
}

/// Refuse to pin a submission/wait shape under the run-report switch: it carries
/// a timestamp write on its own passes and adds a fence to a dispatch-only run, so
/// the counts beside it are the instrument's, not the run's.
pub fn assert_run_report_off() {
    assert!(
        !mahbot_rlx_ir::env::flag("RLX_WGPU_DBG_COUNTERS"),
        "RLX_WGPU_DBG_COUNTERS changes the submission/wait shape of a forward pass; \
         unset it to run this pin"
    );
}

/// Refuse to pin a reading under the encoder-tail A/B arm: `MAHBOT_TAIL_GROUP` picks which
/// arrangement a rung's chunks are read through, so a pin taken with it set compares a
/// reading against the shipped arm's witness.
pub fn assert_tail_group_shipped() {
    assert!(
        std::env::var_os("MAHBOT_TAIL_GROUP").is_none(),
        "MAHBOT_TAIL_GROUP selects the encoder-tail A/B arm; unset it to run this pin"
    );
}

/// A subject's exclusive hold on the process. The route and floor switches are
/// process-global, so two subjects building together would each compile under the
/// other's setting and still print plausible figures. Held for the subject's body, so a
/// sequential run of both is fine.
pub fn solo(subject: &str) -> std::sync::MutexGuard<'static, ()> {
    static RUNNING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    match RUNNING.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::WouldBlock) => panic!(
            "{subject}: another subject of this file is running in this process, and the \
             switch it sets is process-global — name one subject"
        ),
        // A subject that panicked has already failed the run; the lock is held by nobody,
        // so the next one may proceed.
        Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
    }
}

/// The processor, forced with the product's own switch, alone in this binary.
///
/// # Safety
/// The caller is the only subject running — [`solo`] refuses a second one rather than
/// serialising it, and the invocation names one test thread — and the product has not read
/// the switch yet, because its first compile comes after this call.
pub fn force_processor(subject: &str) -> std::sync::MutexGuard<'static, ()> {
    let alone = solo(subject);
    // SAFETY: see above; no other subject is in the process to read the environment.
    unsafe { std::env::set_var("MAHBOT_DEVICE", "cpu") };
    alone
}

/// The subject's device, asserted rather than assumed: a switch that were ignored, or a pin
/// that had already latched, would let a check measure the graphics device and pass under a
/// processor heading. Asked after the first compile, because that is where the product
/// settles its device.
pub fn assert_settled_on_the_processor() {
    assert_eq!(
        mahbot_inference::device::settled(),
        "cpu",
        "the check's first graph settled on another device"
    );
}

/// Run `body` with the environment `key` at `value`, then put the key back to what it held
/// (unset if it held nothing): a graph the body builds keeps the route it was built with,
/// and the key is process-global, so the restore is a guard rather than a trailing line.
/// A caller whose key is read from a cached snapshot reloads it inside `body`.
pub fn with_env<T>(key: &str, value: &str, body: impl FnOnce() -> T) -> T {
    struct Restore(String, Option<String>);
    impl Drop for Restore {
        fn drop(&mut self) {
            match &self.1 {
                Some(previous) => mahbot_rlx_ir::env::set(&self.0, previous.clone()),
                None => mahbot_rlx_ir::env::unset(&self.0),
            }
        }
    }
    let previous = mahbot_rlx_ir::env::var(key);
    mahbot_rlx_ir::env::set(key, value);
    let _restore = Restore(key.to_string(), previous);
    body()
}

/// [`with_env`] for a key the product reads with `std::env` — its own `MAHBOT_*` switches —
/// which `mahbot_rlx_ir::env` does not reach.
///
/// # Safety
/// The caller is the only subject running — [`solo`], or a lock of its own that holds the
/// process for the body's length: `std::env::set_var` is unsafe while another thread may read
/// the environment.
pub fn with_switch<T>(key: &str, value: &str, body: impl FnOnce() -> T) -> T {
    struct Restore(String, Option<std::ffi::OsString>);
    impl Drop for Restore {
        fn drop(&mut self) {
            // SAFETY: as for the set below — the key is put back on this thread, and the
            // caller holds the process for the body's length.
            match self.1.take() {
                Some(previous) => unsafe { std::env::set_var(&self.0, previous) },
                None => unsafe { std::env::remove_var(&self.0) },
            }
        }
    }
    let _restore = Restore(key.to_string(), std::env::var_os(key));
    // SAFETY: the caller holds the process for the body's length.
    unsafe { std::env::set_var(key, value) };
    body()
}

/// Run `body` with the im2col panel budget (`RLX_WGPU_IM2COL_PANEL_BYTES`) at `value` — `None`
/// for the shipped figure — then put the key back and reload the snapshot it is read from.
/// The budget is read from a cached snapshot, so the reload is part of the lever on both sides
/// of the body: a panic inside it must not leave the process building under a budget nobody
/// asked for.
pub fn with_panel_budget<T>(value: Option<&str>, body: impl FnOnce() -> T) -> T {
    const KEY: &str = "RLX_WGPU_IM2COL_PANEL_BYTES";
    struct Restore(Option<String>);
    impl Drop for Restore {
        fn drop(&mut self) {
            match &self.0 {
                Some(previous) => mahbot_rlx_ir::env::set(KEY, previous.clone()),
                None => mahbot_rlx_ir::env::unset(KEY),
            }
            mahbot_rlx_wgpu::reload_runtime_config();
        }
    }
    let _restore = Restore(mahbot_rlx_ir::env::var(KEY));
    match value {
        Some(value) => mahbot_rlx_ir::env::set(KEY, value),
        None => mahbot_rlx_ir::env::unset(KEY),
    }
    mahbot_rlx_wgpu::reload_runtime_config();
    body()
}

/// Whether `key` is exported, naming it as a bisect: a census or a reservation taken under a
/// lever is the lever's, not the shipped routing's.
pub fn skip_on_bisect(key: &str) -> bool {
    match mahbot_rlx_ir::env::var(key) {
        Some(value) => {
            eprintln!("skip: {key}={value} is a bisect, not the default");
            true
        }
        None => false,
    }
}

/// Two arms timed alternately over `rounds` rounds, the arm that runs first swapping each
/// round so a within-round drift lands on both. `key` is set to `arms[arm]` for the length
/// of that arm's measurement and each arm's samples come back in round order — a
/// same-session pair rather than two runs compared across a rebuild.
pub fn paired_env<T>(
    rounds: usize,
    key: &str,
    arms: [&str; 2],
    mut measure: impl FnMut() -> T,
) -> [Vec<T>; 2] {
    let mut samples: [Vec<T>; 2] = [Vec::with_capacity(rounds), Vec::with_capacity(rounds)];
    for round in 0..rounds {
        let order = if round % 2 == 0 { [0, 1] } else { [1, 0] };
        for arm in order {
            samples[arm].push(with_env(key, arms[arm], &mut measure));
        }
    }
    samples
}

/// One role's pair files through the model directory, or the reason a check cannot run — a file
/// that is not on this machine is a skip. `also` names the further files the check needs beside
/// the pair. This is the processor's reader: it neither asks for an adapter nor pins one, so a
/// machine with no adapter is exactly a machine it must still run on.
pub fn pair_paths(
    role: Role,
    also: &[&str],
) -> Option<(std::path::PathBuf, &'static str, &'static str)> {
    let dir = match loader::models_dir() {
        Ok(dir) => dir,
        Err(error) => {
            eprintln!("skip: {error:#}");
            return None;
        }
    };
    let (body, sound) = loader::pair_files(role).expect("every role is pinned");
    for name in [body, sound].into_iter().chain(also.iter().copied()) {
        let path = dir.join(name);
        if !path.is_file() {
            eprintln!("skip: {} is not on this machine", path.display());
            return None;
        }
    }
    Some((dir, body, sound))
}

/// [`pair_paths`] for a check whose subject is the graphics device: it asks for an adapter and
/// pins the run to it, so an instrument never measures whatever device the run chose.
pub fn graphics_pair_paths(
    role: Role,
    also: &[&str],
) -> Option<(std::path::PathBuf, &'static str, &'static str)> {
    if mahbot_rlx_ir::env::skip_unless_device("wgpu", true, mahbot_rlx_wgpu::is_available()) {
        return None;
    }
    mahbot_inference::device::pin_gpu();
    pair_paths(role, also)
}

/// The pair a role reads: files that are not on this machine skip, and a present pair
/// that will not open fails — a subject that skipped on a broken model would let the
/// harness's evidence vanish while the run read `ok`.
pub fn pair_of(role: Role) -> Option<Arc<Pair>> {
    let (dir, body, sound) = graphics_pair_paths(role, &[])?;
    Some(open_pair(&dir, body, sound))
}

/// Whether the cooperative implicit-GEMM conv route can run on this adapter at all: the
/// route's own self-check verdict, which is false on an adapter with no cooperative-matrix
/// entry and on one whose probe refuses. The route's own switch is a separate term, and each
/// caller pins it on around the graph it builds. [`pair_of`] has created the device, so this
/// can be asked before the first graph is built.
pub fn implicit_route_is_live() -> bool {
    mahbot_rlx_wgpu::coop_probe::conv1d_implicit_path_ok()
}

/// One codec group's graph at `frames` — `graphs::sound_graph` at the group's own stage
/// range, which is the graph a call builds for that group.
pub fn codec_group(pair: &Arc<Pair>, frames: usize, group: usize) -> graphs::Compiled {
    graphs::sound_graph(
        &pair.sound,
        frames,
        graphs::codec_groups()[group].clone(),
        0,
    )
    .expect("the codec group's graph")
}

/// The switches that stand a speech-frame subject down, each with its shipped
/// value: a compile-time stand-down is `0` (off), a run-time one its on value. Each
/// frame compile — the predictor arm's and the body's — states all of them, and the
/// harness installs the same list around each arm's runs, so neither an ambient
/// value nor a run-time switch can make an arm silently differ from the one it is
/// labelled as.
pub const FRAME_SWITCHES: [(&str, &str); 10] = [
    ("RLX_WGPU_CONCAT_HOST", "0"),
    ("RLX_WGPU_GEMV_IN_PLACE", "1"),
    ("RLX_WGPU_GEMV_POOL", "1"),
    ("RLX_WGPU_ATTN_DENSE_ONE_ROW", "0"),
    ("RLX_WGPU_NO_ATTN_MASK_SKIP", "0"),
    ("RLX_WGPU_NO_FUSED_RESIDUAL_RMS", "0"),
    ("RLX_WGPU_NO_FUSED_SWIGLU", "0"),
    ("RLX_WGPU_NO_GATHER_INDEX_BIAS", "0"),
    ("RLX_WGPU_NO_LN_TEE", "0"),
    ("RLX_WGPU_NO_NORM_ROPE", "0"),
];

/// The predictor frame compiled with every [`FRAME_SWITCHES`] entry at its shipped
/// value, then `set` over it — the arm is named exactly by the pairs it passes.
/// The returned pairs are what [`arm_once`] installs around the arm's runs.
pub fn frame_arm(
    pair: &Pair,
    capacity: usize,
    sampler: graphs::SampleSpec,
    set: &[(&'static str, &'static str)],
) -> (graphs::Compiled, Vec<(&'static str, &'static str)>) {
    let mut values = FRAME_SWITCHES.to_vec();
    for (name, value) in set {
        let slot = values
            .iter_mut()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("{name} is not a frame switch"));
        slot.1 = value;
    }
    let _switch = mahbot_rlx_ir::env::RuntimeOverrides::install(values.clone());
    let g = graphs::tts_code_predictor_frame(pair.sound.clone(), capacity, sampler)
        .expect("build the frame graph");
    (graphs::Compiled::new(g).expect("compile the frame"), values)
}

/// One run of a compiled frame, in milliseconds, with the arm's own switch values
/// installed — a run-time switch is read at the dispatch, not at the compile.
pub fn arm_once(
    compiled: &mut graphs::Compiled,
    switches: &[(&str, &str)],
    inputs: &[(String, Vec<f32>)],
) -> f64 {
    let _switch = mahbot_rlx_ir::env::RuntimeOverrides::install(switches.iter().copied());
    frame_once(compiled, inputs)
}

/// Every output of one run of an arm, switches installed — the value half of a
/// stand-down's evidence.
pub fn arm_outputs(
    compiled: &mut graphs::Compiled,
    switches: &[(&str, &str)],
    inputs: &[(String, Vec<f32>)],
) -> Vec<Vec<f32>> {
    let _switch = mahbot_rlx_ir::env::RuntimeOverrides::install(switches.iter().copied());
    compiled.runner.run(inputs)
}

/// The harnesses' deterministic non-zero ramp, one row: a value check on all-zero
/// inputs would compare two draws off a degenerate distribution, and a denormal or
/// a NaN would change what the arithmetic costs.
pub fn ramped_row(len: usize) -> Vec<f32> {
    (0..len).map(ramped_at).collect()
}

fn ramped_at(i: usize) -> f32 {
    ((i as f32) * 0.0007 - 0.31).sin()
}

/// [`filled_inputs`] at [`ramped_row`]'s ramp.
pub fn ramped_inputs(graph: &Graph) -> Vec<(String, Vec<f32>)> {
    inputs_with(graph, ramped_at)
}

/// One run of a compiled frame, in milliseconds.
pub fn frame_once(compiled: &mut graphs::Compiled, inputs: &[(String, Vec<f32>)]) -> f64 {
    let start = Tick::now();
    compiled.runner.run(inputs);
    Tick::now().elapsed_ns(start) as f64 / 1e6
}

/// Two arms timed alternately over `rounds` rounds, one warm-up pass per arm discarded:
/// the arm that runs first swaps each round, so a within-round drift lands on both arms
/// rather than on the delta. Returns the per-round figures in the order the two arms are
/// given, and `first − second` per round — the paired difference the callers read.
pub fn paired_rounds_with<A, B>(
    rounds: usize,
    mut first: A,
    mut second: B,
) -> (Vec<f64>, Vec<f64>, Vec<f64>)
where
    A: FnMut() -> f64,
    B: FnMut() -> f64,
{
    first();
    second();
    let (mut a_ms, mut b_ms, mut deltas) = (Vec::new(), Vec::new(), Vec::new());
    for round in 0..rounds {
        let (a, b) = if round % 2 == 0 {
            (first(), second())
        } else {
            let b = second();
            (first(), b)
        };
        a_ms.push(a);
        b_ms.push(b);
        deltas.push(a - b);
    }
    (a_ms, b_ms, deltas)
}

/// [`paired_rounds_with`] over two compiled graphs, one [`frame_once`] a pass.
pub fn paired_rounds(
    rounds: usize,
    first: &mut graphs::Compiled,
    first_in: &[(String, Vec<f32>)],
    second: &mut graphs::Compiled,
    second_in: &[(String, Vec<f32>)],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    paired_rounds_with(
        rounds,
        || frame_once(first, first_in),
        || frame_once(second, second_in),
    )
}

/// A schedule's `Step::Kind:count+…` census, one entry per step kind the schedule
/// names, so an arm's printed census says what it changed.
pub fn step_census(names: &[&'static str]) -> String {
    let mut kinds: std::collections::BTreeMap<&'static str, usize> = Default::default();
    for n in names {
        *kinds.entry(*n).or_default() += 1;
    }
    kinds
        .iter()
        .map(|(k, v)| format!("{k}:{v}"))
        .collect::<Vec<_>>()
        .join("+")
}

/// One compiled graph's [`step_census`]: the route it took, in one line.
pub fn schedule_census(compiled: &graphs::Compiled) -> String {
    step_census(&compiled.schedule_step_names().expect("a compiled schedule"))
}

/// Two runs' outputs against each other: how many elements differ, and the largest
/// absolute difference. Zero differing elements is bit-identity.
pub fn output_difference(a: &[Vec<f32>], b: &[Vec<f32>]) -> (usize, f32) {
    assert_eq!(a.len(), b.len(), "both arms produce the same outputs");
    let mut differing = 0;
    let mut worst = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.len(), y.len(), "both arms' outputs have one width");
        for (u, v) in x.iter().zip(y) {
            if u.to_bits() != v.to_bits() {
                differing += 1;
                worst = worst.max((u - v).abs());
            }
        }
    }
    (differing, worst)
}

/// The packed multiplies one audio-encoder block dispatches: four when its three attention
/// input projections ride one fused blob (the projection, `attn_out`, `ffn_up`, `ffn_down`),
/// six when they ride three separate ones.
pub const PER_BLOCK_FUSED: usize = 4;
pub const PER_BLOCK_SPLIT: usize = 6;

/// The packed multiplies a schedule names — which of the two routes a block took, read off
/// the only place the difference is visible.
pub fn packed_multiplies(names: &[&'static str]) -> usize {
    names
        .iter()
        .filter(|name| **name == "dequant_matmul_gguf")
        .count()
}

/// Packed bytes one harness call streams, so a call is long enough to leave its own
/// submission behind.
pub const TARGET_BYTES: u64 = 96 * 1024 * 1024;

// ── the recognition walk's own helpers ──────────────────────────────

/// The synthesis text condition the measurement harnesses reproduce a served
/// request with: long enough that a render of it is a long render.
pub const TTS_TEXT: &str = "Call me Ishmael. Some years ago, never mind how long precisely, having little or no money in my purse, and nothing particular to interest me on shore, I thought I would sail about a little and see the watery part of the world. It is a way I have of driving off the spleen and regulating the circulation. Whenever I find myself growing grim about the mouth; whenever it is a damp, drizzly November in my soul; whenever I find myself involuntarily pausing before coffin warehouses, and bringing up the rear of every funeral I meet; and especially whenever my hypos get such an upper hand of me, that it requires a strong moral principle to prevent me from deliberately stepping into the street, and methodically knocking people's hats off, then I account it high time to get to sea as soon as I can. This is my substitute for pistol and ball. With a philosophical flourish Cato throws himself upon his sword; I quietly take to the ship. There is nothing surprising in this. If they but knew it, almost all men in their degree, some time or other, cherish very nearly the same feelings towards the ocean with me.";

/// The length every synthesis harness prices its cell at: 330 codec frames, 26.4 s of
/// audio, the length the figures they are compared against were taken at. A render is
/// as long as its text now, so the cell is a fixed reference, not a bound.
pub const CELL_FRAMES: usize = 330;

/// The resident-set bound a harness opens the product under: the default the stand and
/// the corpus run use, read through the guard's one parser.
pub fn ceiling_mib() -> u64 {
    mahbot_inference::guard::max_rss_mib().expect("the resident-set bound")
}

/// One recognition row on the processor: the stand's pinned recording cut to `seconds` of
/// it (`None` for all of it), with the product open, and the guards every round of a take
/// holds — the regions tile the input, the answer carries words, and no round reads text
/// the first one did not. The caller holds [`force_processor`]'s guard: the device is
/// process-global and has to be settled before this opens the product.
pub struct Row {
    audio: Vec<f32>,
    transcriber: Transcriber,
    first: Option<String>,
}

impl Row {
    /// `None` when the model tree or the corpus is absent. A tree that is present and does
    /// not open is a failure, as everywhere else in these takes.
    pub fn open(seconds: Option<usize>) -> Option<Self> {
        assert_tail_group_shipped();
        let recording = recording(mahbot_inference::stand::RECOGNITION_RECORDING)?;
        let samples = seconds.map_or(usize::MAX, |s| {
            s * mahbot_inference::listen::SAMPLE_RATE as usize
        });
        let audio =
            mahbot_inference::host::wav_mono_16k(&recording.display().to_string(), 0, samples)
                .unwrap_or_else(|error| panic!("{}: {error:#}", recording.display()));
        let transcriber = Transcriber::open_product(ceiling_mib())
            .expect("the transcriber opens on the processor");
        Some(Self {
            audio,
            transcriber,
            first: None,
        })
    }

    /// One whole call, guarded. A switch that moved the answer fails here rather than being
    /// averaged into a time: the take prices a route, not a reading.
    pub fn call(&mut self) {
        let out = self
            .transcriber
            .transcribe(&self.audio, mahbot_inference::listen::SAMPLE_RATE)
            .unwrap_or_else(|error| panic!("the row's reading: {error:#}"));
        out.check()
            .unwrap_or_else(|error| panic!("the regions do not tile the input: {error:#}"));
        let read: String = out
            .regions
            .iter()
            .filter_map(|region| region.text.as_deref())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            !mahbot_inference::reference::words(&read).is_empty(),
            "the row read nothing at all of {}",
            mahbot_inference::stand::RECOGNITION_RECORDING
        );
        match &self.first {
            Some(first) => assert_eq!(
                &read, first,
                "the row read different text on a later round, so the switch under test is \
                 not the reference's"
            ),
            None => self.first = Some(read),
        }
    }
}

/// One recognition reading, for a harness that prices a decode change.
pub struct Answer {
    pub generated: Vec<usize>,
    pub next: usize,
    pub frames: usize,
    pub prompt_rows: usize,
    pub capacity: usize,
    pub text: String,
    pub digest: u64,
    pub decode_ms: f64,
    pub build_ms: f64,
}

/// One recognition reading over `path`: 16 kHz mono, its loud non-speech opening dropped. The
/// one-shot path conditions the level itself. The caller opened the pair and resolved the path,
/// so a failure here is a broken model or device, not an absent input: it panics, because a
/// check that cannot run must not report a pass.
pub fn listen_answer(pair: &std::sync::Arc<Pair>, path: &std::path::Path) -> Answer {
    let decoder = Decoder::from_model(&pair.body)
        .unwrap_or_else(|error| panic!("the recognition decoder: {error:#}"));
    let mut audio = mahbot_inference::host::wav_mono_16k(
        &path.display().to_string(),
        0,
        mahbot_inference::listen::PASS_SAMPLES,
    )
    .unwrap_or_else(|error| panic!("reading {}: {error:#}", path.display()));
    prepare_speech(&mut audio);
    let walk = mahbot_inference::listen::recognise(pair, &decoder, audio.into())
        .unwrap_or_else(|error| panic!("recognising {}: {error:#}", path.display()));
    Answer {
        generated: walk.generated,
        next: walk.next,
        frames: walk.frames,
        prompt_rows: walk.prompt_rows,
        capacity: walk.capacity,
        text: walk.text,
        digest: mahbot_inference::report::digest(&walk.values),
        decode_ms: if walk.decode_times.is_empty() {
            0.0
        } else {
            median(&walk.decode_times)
        },
        build_ms: walk.build_ms,
    }
}

/// The pinned clip's reading against its witness: the one comparison, so the check
/// and the figures it prints cannot disagree.
pub fn witness_listen(answer: &Answer) -> bool {
    mahbot_inference::reference::check_listen(
        answer.frames,
        answer.prompt_rows,
        answer.generated.len(),
        answer.digest,
        &answer.text,
    )
}

/// Drop a loud, non-speech opening before the one-shot path reads the recording. The path
/// itself brings the input to the product's peak, so the trim is all this adds; the product's
/// segmented path never reuses it, because a trim would move every boundary in the file.
pub fn prepare_speech(audio: &mut Vec<f32>) {
    const WIN: usize = 800;
    const HEAD: usize = 2 * 16_000;
    let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
    if audio.len() > HEAD + WIN {
        let head_rms = rms(&audio[..HEAD]);
        let mut body: Vec<f32> = audio[HEAD..].chunks_exact(WIN).map(rms).collect();
        body.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let body_rms = body[body.len() / 2];
        if head_rms > 0.01 && head_rms > 4.0 * body_rms {
            audio.drain(..HEAD);
        }
    }
}

/// A ceiling on a call's copies, so a small shape does not compile a graph of
/// thousands of steps.
const MAX_STEPS: usize = 256;

/// The contraction or output width of one tensor.
pub fn last_dim(shape: &Shape) -> usize {
    shape
        .dims()
        .last()
        .expect("a multiply has a rank")
        .unwrap_static()
}

/// `steps` copies of one packed multiply over `rows` rows: the compiled call and its
/// input, ready to be timed.
pub struct Call {
    compiled: mahbot_rlx_runtime::CompiledGraph,
    input: Vec<f32>,
}

/// One call of `steps` copies of the same packed multiply over `rows` rows. Its
/// outputs are checked once against `steps`, `rows` and `n` when it is built, so a
/// timing never rests on a call that wrote nothing.
pub fn call_of(
    scheme: QuantScheme,
    k: usize,
    n: usize,
    rows: usize,
    bytes: &[u8],
    steps: usize,
) -> Call {
    let len = bytes.len();
    let mut g = Graph::new(format!("harness_{scheme}_{k}x{n}_{rows}x{steps}"));
    let x = g.input("x", Shape::new(&[rows, k], DType::F32));
    let mut outs = Vec::with_capacity(steps);
    for step in 0..steps {
        let w = g.param(format!("w{step}"), Shape::new(&[len], DType::U8));
        outs.push(g.add_node(
            Op::DequantMatMul { scheme },
            vec![x, w],
            Shape::new(&[rows, n], DType::F32),
        ));
    }
    g.set_outputs(outs);
    let mut compiled = Session::new(Device::Gpu).compile(g);
    for step in 0..steps {
        compiled.set_param_typed(&format!("w{step}"), bytes, DType::U8);
    }
    let input: Vec<f32> = (0..rows * k).map(|i| ((i as f32) * 0.001).sin()).collect();
    let mut call = Call { compiled, input };
    let out = call.run();
    assert_eq!(out.len(), steps, "one output per priced multiply");
    assert!(
        out.iter()
            .all(|row| row.len() == rows * n && row.iter().all(|v| v.is_finite())),
        "harness {scheme} k={k} n={n} rows={rows}: every output row is finite"
    );
    call
}

/// `steps` that stream about [`TARGET_BYTES`].
pub fn steps_for(packed: u64, target: u64) -> usize {
    ((target / packed.max(1)) as usize).clamp(1, MAX_STEPS)
}

/// The music pool, verified pin by pin, or `None` with the reason printed when the
/// pool is not installed. A pool that is present and does not match its pins is a
/// broken installation, not material that is absent: it fails naming the file and
/// the path, because a silent skip here would darken a ground-truth gate.
pub fn pool() -> Option<Vec<std::path::PathBuf>> {
    if let Err(error) = mahbot_inference::music::dir() {
        println!("skip: {error:#}");
        return None;
    }
    Some(mahbot_inference::music::verify().unwrap_or_else(|error| panic!("{error:#}")))
}

/// One pinned corpus recording, verified against its pin before it is read, or
/// `None` with the reason printed when the corpus is not installed. A corpus that is
/// installed but does not hold the pinned bytes fails: the same rule as [`pool`].
pub fn recording(name: &str) -> Option<std::path::PathBuf> {
    if let Err(error) = mahbot_inference::corpus::dir() {
        println!("skip: {error:#}");
        return None;
    }
    Some(mahbot_inference::corpus::pinned(name).unwrap_or_else(|error| panic!("{error:#}")))
}

/// One role's pair, opened. A pair that is on this machine and does not open is a failure, not
/// a skip.
pub fn open_pair(dir: &std::path::Path, body: &str, sound: &str) -> Arc<Pair> {
    Arc::new(
        Pair::open(dir.join(body), dir.join(sound))
            .unwrap_or_else(|error| panic!("{}: {error:#}", dir.display())),
    )
}

/// One audio through the product's own transcription call, as the words the recogniser heard:
/// the regions' texts joined, which is what the rules read. `rate` is the audio's own sample
/// rate — a synthesis render is 24 kHz and the pinned recordings are 16 kHz, and passing one as
/// the other reads the wrong thing.
pub fn heard(transcriber: &mut Transcriber, name: &str, audio: &[f32], rate: u32) -> String {
    let out = transcriber
        .transcribe(audio, rate)
        .unwrap_or_else(|error| panic!("the read-back of {name}: {error:#}"));
    println!(
        "hearing {name}: samples={} seconds={:.2} regions={} read={}",
        audio.len(),
        audio.len() as f64 / f64::from(rate),
        out.regions.len(),
        out.regions.iter().filter(|region| region.read).count(),
    );
    out.regions
        .iter()
        .filter_map(|region| region.text.as_deref())
        .collect::<Vec<_>>()
        .join(" ")
}

impl Call {
    pub fn run(&mut self) -> Vec<Vec<f32>> {
        self.compiled.run(&[("x", self.input.as_slice())])
    }
    pub fn ms(&mut self) -> f64 {
        let start = Tick::now();
        let _ = self.run();
        Tick::now().elapsed_ns(start) as f64 / 1e6
    }
}
