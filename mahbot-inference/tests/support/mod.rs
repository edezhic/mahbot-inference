// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(dead_code)] // each binary takes the subset it uses

use std::sync::Arc;

use mahbot_inference::emit::LoaderWeights;
use mahbot_inference::graphs;
use mahbot_inference::loader::{self, Pair, Role};
use mahbot_inference::tokenizer::Decoder;
use mahbot_inference::transcribe::Transcriber;
use mahbot_rlx_flow::{BuiltModel, ModelFlow};
use mahbot_rlx_ir::{DType, Graph, Op, Shape, Tick};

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
                group: 1,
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

pub fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("timings compare"));
    sorted[sorted.len() / 2]
}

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

pub fn filled_inputs(graph: &Graph, fill: f32) -> Vec<(String, Vec<f32>)> {
    inputs_with(graph, |_| fill)
}

pub fn assert_run_report_off() {
    assert!(
        !mahbot_rlx_ir::env::flag("RLX_WGPU_DBG_COUNTERS"),
        "RLX_WGPU_DBG_COUNTERS changes the submission/wait shape of a forward pass; \
         unset it to run this pin"
    );
}

pub fn assert_lane_take_unswitched() {
    let named: Vec<String> = std::env::vars_os()
        .filter(|(key, _)| key.to_string_lossy().starts_with("RLX_"))
        .map(|(key, value)| format!("{}={}", key.to_string_lossy(), value.to_string_lossy()))
        .collect();
    assert!(
        named.is_empty(),
        "the process environment names RLX switches ({named:?}); a lane take must be unswitched"
    );
    for key in [
        "RLX_WGPU_HOST_BUFFER_COPY",
        "RLX_WGPU_ONE_OP_PER_PASS",
        "RLX_WGPU_DBG_COUNTERS",
        "RLX_BENCH_DISPATCH_ONLY",
    ] {
        assert!(
            !mahbot_rlx_ir::env::flag(key),
            "{key} is overridden in code; a lane take must be unswitched"
        );
    }
}

pub fn assert_tail_group_shipped() {
    assert!(
        std::env::var_os("MAHBOT_TAIL_GROUP").is_none(),
        "MAHBOT_TAIL_GROUP selects the encoder-tail A/B arm; unset it to run this pin"
    );
}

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

/// # Safety
/// The caller is the only subject running (`solo` refuses a second one rather than serialising
/// it) and the product has not read the switch yet, because its first compile comes after this.
pub fn force_processor(subject: &str) -> std::sync::MutexGuard<'static, ()> {
    let alone = solo(subject);
    // SAFETY: `solo` holds the process, so no other thread is reading the environment.
    unsafe { std::env::set_var("MAHBOT_DEVICE", "cpu") };
    alone
}

pub fn assert_settled_on_the_processor() {
    assert_eq!(
        mahbot_inference::device::settled(),
        "cpu",
        "the check's first graph settled on another device"
    );
}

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

/// # Safety
/// The caller holds the process for the body's length: `std::env::set_var` is unsafe while
/// another thread may read the environment.
pub fn with_switch<T>(key: &str, value: &str, body: impl FnOnce() -> T) -> T {
    struct Restore(String, Option<std::ffi::OsString>);
    impl Drop for Restore {
        fn drop(&mut self) {
            // SAFETY: the caller holds the process for the body's length.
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

pub fn skip_on_bisect(key: &str) -> bool {
    match mahbot_rlx_ir::env::var(key) {
        Some(value) => {
            eprintln!("skip: {key}={value} is a bisect, not the default");
            true
        }
        None => false,
    }
}

/// The encoder blocks' two routes: fused and split.
pub const PER_BLOCK_FUSED: usize = 4;
pub const PER_BLOCK_SPLIT: usize = 6;

/// The packed multiplies a schedule names — the only visible trace of which route a block took.
pub fn packed_multiplies(names: &[&'static str]) -> usize {
    names
        .iter()
        .filter(|name| **name == "dequant_matmul_gguf")
        .count()
}

/// The sound decoder's cell: 330 frames.
pub const CELL_FRAMES: usize = 330;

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

pub fn pair_of(role: Role) -> Option<Arc<Pair>> {
    let (dir, body, sound) = graphics_pair_paths(role, &[])?;
    Some(open_pair(&dir, body, sound))
}

pub fn implicit_route_is_live() -> bool {
    mahbot_rlx_wgpu::coop_probe::conv1d_implicit_path_ok()
}

pub fn codec_group(pair: &Arc<Pair>, frames: usize, group: usize) -> graphs::Compiled {
    graphs::sound_graph(
        &pair.sound,
        frames,
        graphs::codec_groups()[group].clone(),
        0,
    )
    .expect("the codec group's graph")
}

pub fn ramped_row(len: usize) -> Vec<f32> {
    (0..len).map(ramped_at).collect()
}

fn ramped_at(i: usize) -> f32 {
    ((i as f32) * 0.0007 - 0.31).sin()
}

pub fn frame_once(compiled: &mut graphs::Compiled, inputs: &[(String, Vec<f32>)]) -> f64 {
    let start = Tick::now();
    compiled.runner.run(inputs);
    Tick::now().elapsed_ns(start) as f64 / 1e6
}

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

pub fn schedule_census(compiled: &graphs::Compiled) -> String {
    step_census(&compiled.schedule_step_names().expect("a compiled schedule"))
}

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

pub const TTS_TEXT: &str = "Call me Ishmael. Some years ago, never mind how long precisely, having little or no money in my purse, and nothing particular to interest me on shore, I thought I would sail about a little and see the watery part of the world. It is a way I have of driving off the spleen and regulating the circulation. Whenever I find myself growing grim about the mouth; whenever it is a damp, drizzly November in my soul; whenever I find myself involuntarily pausing before coffin warehouses, and bringing up the rear of every funeral I meet; and especially whenever my hypos get such an upper hand of me, that it requires a strong moral principle to prevent me from deliberately stepping into the street, and methodically knocking people's hats off, then I account it high time to get to sea as soon as I can. This is my substitute for pistol and ball. With a philosophical flourish Cato throws himself upon his sword; I quietly take to the ship. There is nothing surprising in this. If they but knew it, almost all men in their degree, some time or other, cherish very nearly the same feelings towards the ocean with me.";

pub fn ceiling_mib() -> u64 {
    mahbot_inference::guard::max_rss_mib().expect("the resident-set bound")
}

pub struct Row {
    audio: Vec<f32>,
    transcriber: Transcriber,
    first: Option<String>,
}

impl Row {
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

pub fn witness_listen(answer: &Answer) -> bool {
    mahbot_inference::reference::check_listen(
        answer.frames,
        answer.prompt_rows,
        answer.generated.len(),
        answer.digest,
        &answer.text,
    )
}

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

pub fn pool() -> Option<Vec<std::path::PathBuf>> {
    if let Err(error) = mahbot_inference::music::dir() {
        println!("skip: {error:#}");
        return None;
    }
    Some(mahbot_inference::music::verify().unwrap_or_else(|error| panic!("{error:#}")))
}

pub fn recording(name: &str) -> Option<std::path::PathBuf> {
    if let Err(error) = mahbot_inference::corpus::dir() {
        println!("skip: {error:#}");
        return None;
    }
    Some(mahbot_inference::corpus::pinned(name).unwrap_or_else(|error| panic!("{error:#}")))
}

pub fn open_pair(dir: &std::path::Path, body: &str, sound: &str) -> Arc<Pair> {
    Arc::new(
        Pair::open(dir.join(body), dir.join(sound))
            .unwrap_or_else(|error| panic!("{}: {error:#}", dir.display())),
    )
}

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
