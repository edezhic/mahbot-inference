// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! One call: text in, text out, under the context bound the file declares.
//!
//! The prompt is one fixed arrangement — the file's beginning marker, one user turn holding the
//! text, and the assistant prefix with the thinking opener — written here, with each marker's id
//! looked up in the file's vocabulary by the exact bytes.
//!
//! The prefill pass is split deterministically into fixed-size parts: each part is one batched
//! graph call that reads the resident key/value planes and convolution state, appends its own keys
//! and values, and leaves the next part's state behind; the last part's final row goes through the
//! head graph for the first logits. Each decode step then runs one row against the same resident
//! planes, on the state the runtime feeds back into itself. A call whose full-cache figures pass
//! the configured memory ceiling or the graphics device's single-buffer limit is served with the
//! whole-context cache bounded to the rows that fit — the sink-plus-recent rule keeps the first
//! sinks and the most recent ring, dropping the rest — and a call that cannot fit even the
//! minimum rows is refused before any graph is compiled, naming the limit and what to change.
//!
//! A `Generator` keeps one stored prefix across calls (the policy is in `prefix.rs`), so a
//! later prompt beginning with those tokens prefills only the differing tail. The stand's
//! one-call measurement generator leaves reuse off; `MAHBOT_PREFIX_REUSE` is the A/B arm.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::sync::Arc;

use anyhow::{Context as _, Result, anyhow, bail};
use mahbot_rlx_ir::DType;

use crate::device::{self, Cache};
use crate::graphs::{self, Compiled, Lfm3Plan, Lfm3Sides, PlaneForm};
use crate::host;
use crate::loader::{Lfm3Config, Model};
use crate::prefix::decode_f32;
use crate::report::{self, Stopwatch};
use crate::synth;
use crate::tokenizer::{Decoder, Encoder};

pub use crate::prefix::PREFIX_MAX_TOKENS;

/// The fixed prompt-part size in tokens: machine-independent, so the same prompt takes the same
/// split on every machine. The machine decides only how long a prompt is served at all.
pub const PART_ROWS: usize = 256;

/// `MAHBOT_PROMPT_PART` overrides the fixed part size. Naming it selects an A/B arm for how the
/// prompt is split, so the take writes no record.
const PROMPT_PART: &str = "MAHBOT_PROMPT_PART";

/// `MAHBOT_KV_BOUND` selects the whole-context cache's bound: `auto` (the budget's largest
/// fitting count, also the default when unset), `off` (full context only), or a positive row
/// count capping what the cache keeps. Naming it at all selects an A/B arm — it binds the
/// lever explicitly, even as `auto` — so the take writes no record.
const KV_BOUND: &str = "MAHBOT_KV_BOUND";

/// What the bound lever asked of the admission rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum BoundRequest {
    /// Keep as many whole-context rows as the call's budget allows, the full context when it fits.
    #[default]
    Budget,
    /// Keep the full context only; a call that does not fit is refused as before.
    Off,
    /// Cap the rows kept at this count (clamped to the call's capacity and budget).
    Force(usize),
}

/// One call's warm-phase split: the pass over the prompt — its parts' inputs prepared, the pass
/// run and the resident planes seeded — then the decoded steps with their own per-step host work.
/// Times are milliseconds; the per-token figure comes from the decoded steps alone.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Phases {
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub steps: usize,
}

impl Phases {
    #[must_use]
    pub fn per_token_ms(&self) -> f64 {
        match self.steps {
            0 => 0.0,
            steps => self.decode_ms / steps as f64,
        }
    }
}

/// The rule a whole-context cache applied over its call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RetentionRule {
    /// The cache held every key of the call's context.
    #[default]
    Full,
    /// The cache kept the first sinks and the most recent ring, dropping older keys.
    SinkRecent,
}

impl RetentionRule {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::SinkRecent => "sink+recent",
        }
    }
}

impl std::fmt::Display for RetentionRule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The generation path's own memory figures for one call, in bytes. They are engine figures and do
/// not add up to the stand row's footprint: the resident planes live inside the graphs' arenas,
/// and on the processor a graph's arena also holds its weight slots, which `graph_work` removes so
/// that weights, caches and state, other graph allocations and host prompt work partition the
/// engine figure. A difference to the measured process footprint is runtime and driver overhead
/// and the model file's mapped pages. Each is named so a take at one prompt length can be read
/// beside another.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Footprint {
    /// Tokens in the prompt arrangement, markers included.
    pub prompt_rows: usize,
    /// Parts the prompt was split into (or its prefilled tail, after a reused prefix).
    pub chunks: usize,
    /// The fixed part size the split used, in tokens.
    pub part_rows: usize,
    /// The context capacity the call reaches: prompt rows plus decoded steps.
    pub capacity: usize,
    /// Rows the whole-context cache is sized to keep: `capacity` for a full cache, the bound the
    /// call fits when its context is longer than its budget allows, or the cap forced by
    /// `MAHBOT_KV_BOUND` when that names one below `capacity`.
    pub bound_rows: usize,
    /// Whole-context key rows the call held at its end.
    pub kept_rows: usize,
    /// Keys the call dropped from the whole-context cache by its end.
    pub dropped_rows: usize,
    /// Model weight bytes bound to the graphs, once (the graphs share one scope). Synthetic
    /// parameters are not weights and are excluded.
    pub weights: u64,
    /// Resident key/value planes and short-convolution state blocks held at this capacity across
    /// the live graphs, in each graph's plane form: the prompt chunk graphs' working copies and
    /// the step graph's resident copy.
    pub state: u64,
    /// All prompt chunk graphs' arena bytes as the backend reports them (they include their
    /// working copy of the planes).
    pub prompt_graph: u64,
    /// The step graph's arena bytes as the backend reports them (they include the resident planes).
    pub step_graph: u64,
    /// The generation head graph's arena bytes.
    pub head_graph: u64,
    /// Graph allocations away from the weight slots and state copies above: the prompt, step and
    /// head arenas less the state they hold and, where the backend keeps weights inside its arena
    /// (the processor, or a graphics run without the shared weight pool), less the weight slots.
    /// On the graphics path the weights sit in the shared pool outside these arenas.
    pub graph_work: u64,
    /// The processor's reusable attention score scratch at one chunk execution: the largest
    /// `[heads, rows, keys]` f32 block a prompt chunk books, or the step's `[heads, 1, keys]` row.
    /// It sits beside the arena and is zero on the graphics path, which books attention scratch
    /// inside the arena.
    pub attention_scratch: u64,
    /// Host-side prompt work at one chunk: the embeddings, rotation tables, masks, side outputs and
    /// hidden rows read back from the chunk, the bounded zero-seed blocks, and the scratch one
    /// plane pair's write takes.
    pub prompt_host: u64,
}

impl Footprint {
    /// The rule the whole-context cache's geometry applies.
    #[must_use]
    pub fn rule(&self) -> RetentionRule {
        if self.bound_rows < self.capacity {
            RetentionRule::SinkRecent
        } else {
            RetentionRule::Full
        }
    }

    /// Whether the call dropped whole-context keys because its cache was bounded.
    #[must_use]
    pub fn bounded(&self) -> bool {
        self.dropped_rows > 0
    }

    /// One line naming the rule and the rows the whole-context cache kept and dropped.
    #[must_use]
    pub fn cache_line(&self) -> String {
        let context = self.kept_rows + self.dropped_rows;
        let rule = self.rule();
        if !self.bounded() {
            if rule == RetentionRule::Full {
                return format!(
                    "cache full: rule {} — {} rows kept, 0 keys dropped ({} context rows)",
                    rule, self.kept_rows, context
                );
            }
            return format!(
                "cache within bound: rule {} (bound {} rows) — {} rows kept, 0 keys dropped ({} \
                 context rows)",
                rule, self.bound_rows, self.kept_rows, context
            );
        }
        let retention = graphs::Retention::of(self.bound_rows);
        format!(
            "cache bounded: rule {} ({} sinks + {} recent) — {} rows kept, {} keys dropped by the \
             call's end (bound {} rows, {} context rows)",
            rule,
            retention.sinks,
            retention.recent,
            self.kept_rows,
            self.dropped_rows,
            self.bound_rows,
            context,
        )
    }
}

/// Conservative allowance for process, allocator and driver overhead outside the engine's planned
/// figures. It makes the pre-build ceiling check err towards refusing rather than admitting a call
/// whose measured peak would cross the configured ceiling: observed 32k remainders reach ~0.49 GiB
/// on the graphics path (a 3.87 GiB peak against a 3.38 GiB footprint) and ~0.13 GiB on the
/// processor, so 768 MiB covers the observed range with headroom for variation between drivers and
/// allocators.
const RUNTIME_RESERVE_BYTES: u64 = 768 * 1024 * 1024;

/// `MAHBOT_PROMPT_TOKENS` asks for a prompt length in tokens. Naming any length selects an A/B arm
/// — a different prompt answers different tokens — so the take writes no record.
///
/// The 32,768-token capacity take on the generation row, on either backend:
///
/// ```text
/// MAHBOT_DEVICE=gpu MAHBOT_PROMPT_TOKENS=32768 cargo run --release -p mahbot-inference -- 7
/// MAHBOT_DEVICE=cpu MAHBOT_PROMPT_TOKENS=32768 cargo run --release -p mahbot-inference -- 7
/// ```
///
/// with every other A/B arm unset. Both commands write no record: the take measures capacity, not a
/// stand row, and the per-token figure it prints is beside the prompt-pass figure.
const PROMPT_TOKENS: &str = "MAHBOT_PROMPT_TOKENS";

/// Neutral prose the prompt-length lever pads with; its wording is irrelevant to the measurement.
pub(crate) const FILLER_PARAGRAPH: &str = "A decoder layer of this family either attends or convolves. \
     The layers that attend are of two kinds: one kind reads the whole context, the other reads a \
     window of its last keys and nothing older. A call writes its prompt once and then appends one \
     key a step, so the cache grows with the call while the window stays where the file put it. A \
     layer that walks every key in that cache pays for keys its own window hides, and the longer \
     the call runs the larger the share of the walk those keys take. The bound is the window the \
     file declares, one entry per layer beside the width, and it includes the key being appended. ";

/// The prompt length the variable asked for, if it named one.
pub(crate) fn prompt_tokens_resolved() -> Result<Option<usize>> {
    prompt_tokens_of(std::env::var_os(PROMPT_TOKENS))
}

pub(crate) fn prompt_tokens_of(value: Option<OsString>) -> Result<Option<usize>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let raw = value.to_string_lossy();
    let tokens = raw.trim().parse::<usize>().map_err(|_| {
        anyhow!(
            "{PROMPT_TOKENS} `{}` is not a token count: name a positive whole number",
            raw.trim()
        )
    })?;
    if tokens == 0 {
        bail!(
            "{PROMPT_TOKENS} is 0: a prompt arrangement needs at least the markers it is made of"
        );
    }
    Ok(Some(tokens))
}

/// The part size the variable asked for, or the fixed default.
pub(crate) fn prompt_part_resolved() -> Result<usize> {
    prompt_part_of(std::env::var_os(PROMPT_PART))
}

pub(crate) fn prompt_part_of(value: Option<OsString>) -> Result<usize> {
    let Some(value) = value else {
        return Ok(PART_ROWS);
    };
    let raw = value.to_string_lossy();
    let part = raw.trim().parse::<usize>().map_err(|_| {
        anyhow!(
            "{PROMPT_PART} `{}` is not a token count: name a positive whole number",
            raw.trim()
        )
    })?;
    if part == 0 {
        bail!("{PROMPT_PART} is 0: a prompt part needs at least one row");
    }
    Ok(part)
}

/// The bound lever's request, defaulting to the call's own budget when unset.
pub(crate) fn kv_bound_resolved() -> Result<BoundRequest> {
    kv_bound_of(std::env::var_os(KV_BOUND))
}

pub(crate) fn kv_bound_of(value: Option<OsString>) -> Result<BoundRequest> {
    let Some(value) = value else {
        return Ok(BoundRequest::Budget);
    };
    let raw = value.to_string_lossy();
    let text = raw.trim();
    match text.to_ascii_lowercase().as_str() {
        "off" => Ok(BoundRequest::Off),
        "auto" => Ok(BoundRequest::Budget),
        _ => {
            let rows = text.parse::<usize>().map_err(|_| {
                anyhow!(
                    "{KV_BOUND} `{text}` is not a bound: name `off`, `auto`, or a positive whole \
                     number of rows"
                )
            })?;
            if rows < graphs::MIN_BOUND_ROWS {
                let noun = if rows == 1 { "row" } else { "rows" };
                bail!(
                    "{KV_BOUND} `{text}` names {rows} {noun}: the whole-context cache needs at least \
                     {} rows",
                    graphs::MIN_BOUND_ROWS
                );
            }
            Ok(BoundRequest::Force(rows))
        }
    }
}

/// The deterministic split of `rows` prompt rows into parts of at most `part` rows. A zero part
/// size is refused rather than looping without making progress.
pub fn split_prompt(rows: usize, part: usize) -> Result<Vec<usize>> {
    if part == 0 {
        bail!("a prompt part needs at least one row");
    }
    let mut out = Vec::new();
    let mut left = rows;
    while left > 0 {
        let take = left.min(part);
        out.push(take);
        left -= take;
    }
    Ok(out)
}

/// The prompt chunk graph's plane form: a half cache's chunk graph shows its keys in f32 and
/// writes the half step planes from the host, keeping concat and attention on the wide form.
fn prompt_form(cache: Cache) -> Cache {
    match cache {
        Cache::Half => Cache::Wide,
        other => other,
    }
}

fn refused(reason: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(mahbot_rlx_runtime::CapacityRefusal::new(reason))
}

/// The one wording for a prompt that reaches or passes the declared context.
pub(crate) fn context_limit_text(rows: usize, context: usize) -> String {
    format!(
        "the prompt is {rows} tokens, at or past the {context}-token context the file declares \
         (`lfm3.context_length`), which covers the prompt and the generation together — shorten \
         the prompt or use a file with a longer declared context"
    )
}

/// The one wording for a prompt plus a requested budget that does not fit the declared context.
pub(crate) fn context_budget_text(rows: usize, steps: usize, context: usize) -> String {
    let room = context.saturating_sub(rows);
    format!(
        "a {rows}-token prompt leaves {room} token(s) of the {context}-token context the file \
         declares (`lfm3.context_length`) for the requested {steps} decode steps — shorten the \
         prompt, ask for fewer steps, or use a file with a longer declared context"
    )
}

/// Whether an error says the requested prompt length cannot be served — the device's own admission
/// of the graphs at that length — rather than a failed build or run. A prompt-length take reports
/// that as a refusal and still fails on anything else.
pub(crate) fn length_refused(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<mahbot_rlx_runtime::CapacityRefusal>()
        .is_some()
}

/// How a call picks its next token.
#[derive(Clone, Copy, Debug)]
pub enum Mode {
    /// The mode whose tokens are comparable from take to take, and the only one the stand row uses.
    Greedy,
    /// Sampling with the file's own temperature, top-k and repetition penalty.
    Sample { seed: u64 },
}

/// What a call produced: the tokens, the text they decode to, whether the length bound stopped it
/// rather than the end marker, and how much room each choice had — the gap between the largest logit
/// and the next, which is the only quality figure this model has in the tree.
pub struct Answer {
    pub tokens: Vec<usize>,
    pub text: String,
    pub at_bound: bool,
    /// Whether the requested generation budget was larger than the declared context left after
    /// the prompt, and was reduced to fit it.
    pub reduced_to_fit: bool,
    /// The gap that chose each token: `margins[i]` belongs to `tokens[i]`.
    pub margins: Vec<f32>,
    /// Where this call's time went, prompt pass and decoded steps apart.
    pub phases: Phases,
    /// This call's engine-side memory figures at its prompt length.
    pub footprint: Footprint,
    /// Leading prompt tokens reused from an earlier call's stored prefix instead of being
    /// prefilled; zero when nothing was reused. This is also the token position where the call
    /// diverged from the stored prefix it resumed from, and never exceeds [`PREFIX_MAX_TOKENS`].
    pub reused_prefix: usize,
    /// Leading prompt tokens shared with the stored prefix, whether or not its retained layout
    /// could restore them. It exceeds `reused_prefix` when part of the shared text was no longer
    /// restorable (the window, the bound, or the [`PREFIX_MAX_TOKENS`] cap) and was computed again.
    pub shared_prefix: usize,
}

/// What [`Generator::release_prefix`] gave back: the stored prefix's logical cache bytes and, when
/// the platform reports one, the measured drop in the process's memory. Freeing a buffer need not
/// return its pages to the OS, so the two can differ.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Released {
    pub logical_bytes: u64,
    pub measured_bytes: Option<u64>,
    /// The basis `measured_bytes` was read from, e.g. `footprint` or `resident`.
    pub measured_basis: Option<&'static str>,
}

/// What a call needs before anything is opened: text that carries a token, and a bound that asks for
/// one.
pub fn check_request(text: &str, max_new: usize) -> Result<()> {
    if text.trim().is_empty() {
        bail!("the text is empty: a call needs at least one token to answer");
    }
    check_steps(max_new)
}

fn check_steps(steps: usize) -> Result<()> {
    if steps == 0 {
        bail!("the length bound is 0 tokens: a call asks for at least one");
    }
    Ok(())
}

/// The arrangement's own marker text, looked up in the file's vocabulary by these exact bytes: the
/// start and the end of a turn, and the thinking opener the assistant prefix ends with. The file's
/// own bytes are the authority, and a refusal names them in hex.
const TURN: &str = "<|im_start|>";
const END: &str = "<|im_end|>";
const THINK: &str = "<think>";

/// How one call picks each token, settled once before the loop.
#[derive(Clone, Copy)]
enum Pick {
    Greedy,
    Sample {
        temp: f32,
        top_k: usize,
        penalty: f32,
        seed: u64,
    },
}

impl Pick {
    /// The next token: the largest logit, or one draw from the file's own sampler — the repetition
    /// penalty over everything the call has seen, then its temperature and top-k, then a uniform.
    /// The token this step picks, and the top-1/top-2 gap of the logits it picked from — taken in
    /// the same pass, so reporting the margin costs no second walk over the vocabulary.
    fn next(self, logits: &[f32], history: &[usize], step: usize) -> (usize, f32) {
        match self {
            Pick::Greedy => host::argmax_margin(logits),
            Pick::Sample {
                temp,
                top_k,
                penalty,
                seed,
            } => {
                let mut adjusted = logits.to_vec();
                synth::apply_repetition(&mut adjusted, history, penalty);
                host::draw_margin(&adjusted, top_k, 1.0, temp, seed.wrapping_add(step as u64))
            }
        }
    }
}

/// One graph's contribution to a call's memory figures: the arena the backend reports or plans, its
/// model weight bytes and the activation portion of the arena. Both planned and compiled paths weigh
/// only file-backed weights, so a generated parameter stays with graph work on either side.
#[derive(Clone, Copy, Debug, Default)]
struct GraphFigure {
    arena: u64,
    activation: u64,
    weights: u64,
}

impl GraphFigure {
    fn planned(arena: u64, weights: u64) -> Self {
        Self {
            arena,
            activation: arena.saturating_sub(weights),
            weights,
        }
    }

    fn compiled(graph: &Compiled, weights_in_arena: bool) -> Self {
        let arena = graph.arena_bytes().unwrap_or(0);
        let weights = graph.weights_bytes();
        Self {
            arena,
            activation: if weights_in_arena {
                arena.saturating_sub(weights)
            } else {
                arena
            },
            weights,
        }
    }
}

/// The one memory decomposition both the admission forecast and the reported footprint use: model
/// weights held once (or once per graph when sharing is off), context-dependent caches and state,
/// graph allocations outside those, the processor's attention scratch, and the host-side prompt
/// work. The graphics device's single-buffer check reads `max_graph_arena` from the same figures.
#[derive(Clone, Copy, Debug, Default)]
struct Figures {
    weights: u64,
    state: u64,
    prompt_graph: u64,
    step_graph: u64,
    head_graph: u64,
    graph_work: u64,
    attention_scratch: u64,
    prompt_host: u64,
    max_graph_arena: u64,
}

impl Figures {
    fn total(&self, reserve: u64) -> u128 {
        u128::from(self.weights)
            + u128::from(self.state)
            + u128::from(self.graph_work)
            + u128::from(self.attention_scratch)
            + u128::from(self.prompt_host)
            + u128::from(reserve)
    }

    /// The estimate's breakdown, including the conservative runtime reserve.
    fn detail(&self, reserve: u64) -> String {
        format!(
            "{} weights, {} caches and state, {} other graph allocations, {} attention score \
             scratch, {} host prompt work, {} runtime reserve for allocator, driver and process \
             overhead",
            report::human(self.weights),
            report::human(self.state),
            report::human(self.graph_work),
            report::human(self.attention_scratch),
            report::human(self.prompt_host),
            report::human(reserve),
        )
    }
}

/// Whether this backend shares model weights across graphs, and whether a compiled graph's arena
/// still reserves slots for them (the processor does; the graphics shared pool does not).
fn weight_policy(device: mahbot_rlx_runtime::Device) -> (bool, bool) {
    match device {
        mahbot_rlx_runtime::Device::Cpu => {
            let shared = mahbot_rlx_ir::env::flag_or("RLX_CPU_SHARED_WEIGHTS", true);
            (shared, true)
        }
        mahbot_rlx_runtime::Device::Gpu => {
            let shared = mahbot_rlx_ir::env::flag_or("RLX_WGPU_SHARE_WEIGHTS", true);
            (shared, !shared)
        }
    }
}

/// What one candidate device says about a call before its graphs are built.
enum Candidate {
    Fits(Selection),
    Refused(String),
}

/// One admission's settled choices: the device, its cache forms and the whole-context rows kept.
#[derive(Clone, Copy, Debug)]
struct Selection {
    device: mahbot_rlx_runtime::Device,
    prompt_cache: Cache,
    step_cache: Cache,
    bound: usize,
}

/// The call shape admission and forecasting depend on, apart from the whole-context row bound.
#[derive(Clone)]
struct CallShape<'a> {
    rows: usize,
    capacity: usize,
    part: usize,
    chunks: Vec<usize>,
    plan: &'a Lfm3Plan,
    capture: bool,
}

impl CallShape<'_> {
    fn prefilled(&self) -> usize {
        self.rows.saturating_sub(self.chunks.iter().sum::<usize>())
    }
}

/// The shape a forecast depends on, apart from the whole-context row bound.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ForecastKey {
    rows: usize,
    capacity: usize,
    part: usize,
    prefilled: usize,
    capture: bool,
    held_prefix: u64,
    retained_prompt: Vec<usize>,
    prompt_cache: Cache,
    step_cache: Cache,
    device: mahbot_rlx_runtime::Device,
}

fn prompt_side(
    outs: &[Option<(Vec<u8>, DType)>],
    sides_base: usize,
    at: usize,
) -> Result<(Vec<u8>, DType)> {
    let slot = at
        .checked_sub(1)
        .ok_or_else(|| anyhow!("the chunk output {at} has no requested slot"))?;
    outs.get(sides_base + slot)
        .and_then(Option::as_ref)
        .cloned()
        .ok_or_else(|| anyhow!("the prompt chunk answered no output {at}"))
}

/// One call's prompt and decode graphs, layout and capture: the state every phase of the call
/// shares.
struct CallContext<'a> {
    cfg: &'a Lfm3Config,
    plan: &'a Lfm3Plan,
    chunk_plan: &'a Lfm3Plan,
    capacity: usize,
    bound: usize,
    part: usize,
    device: mahbot_rlx_runtime::Device,
    step_cache: Cache,
    prompt_plane: PlaneForm,
    step_plane: PlaneForm,
    chunk_graphs: BTreeMap<usize, Compiled>,
    step: Compiled,
    head: Compiled,
    capture: Option<crate::prefix::PrefixCapture>,
}

impl CallContext<'_> {
    /// Write one prompt chunk's attention and short-convolution side outputs into every prompt chunk
    /// graph and the step graph, recording a half cache's raw key/value rows in the capture.
    fn write_prompt_sides(
        &mut self,
        pos: usize,
        chunk_rows: usize,
        sides_base: usize,
        outs: &[Option<(Vec<u8>, DType)>],
    ) -> Result<()> {
        for sides in &self.chunk_plan.layers {
            match *sides {
                Lfm3Sides::Attention {
                    k,
                    v,
                    plane,
                    window,
                    ..
                } => {
                    let (kb, kd) = prompt_side(outs, sides_base, k)?;
                    let (vb, vd) = prompt_side(outs, sides_base, v)?;
                    // Every prompt chunk graph receives the chunk's rows and state, not only the
                    // graph that just ran: a smaller remainder chunk has its own graph, and it must
                    // already hold every earlier row when its turn comes. The same write also primes
                    // the step graph's resident copy.
                    if self.prompt_plane.pack.is_some() {
                        if kd != DType::U8 || vd != DType::U8 {
                            bail!(
                                "the prompt chunk's keys and values are {kd:?} and {vd:?}, not the \
                                 packed bytes its planes hold"
                            );
                        }
                        let chunk = PlaneChunk {
                            plane,
                            start: pos,
                            rows: chunk_rows,
                            capacity: self.capacity,
                            bound: self.bound,
                            window,
                            row_len: self.prompt_plane.row_elems,
                            k: &kb,
                            v: &vb,
                        };
                        for graph in self.chunk_graphs.values_mut() {
                            write_plane_bytes_chunk(&mut graph.runner, &chunk)?;
                        }
                        write_plane_bytes_chunk(&mut self.step.runner, &chunk)?;
                    } else {
                        let kf = decode_f32(&kb, kd)?;
                        let vf = decode_f32(&vb, vd)?;
                        let chunk = PlaneChunk {
                            plane,
                            start: pos,
                            rows: chunk_rows,
                            capacity: self.capacity,
                            bound: self.bound,
                            window,
                            row_len: self.plan.hkv,
                            k: &kf,
                            v: &vf,
                        };
                        for graph in self.chunk_graphs.values_mut() {
                            write_plane_rows_chunk(&mut graph.runner, self.prompt_plane, &chunk)?;
                        }
                        write_plane_rows_chunk(&mut self.step.runner, self.step_plane, &chunk)?;
                        if let Some(capture) = self.capture.as_mut() {
                            capture.record_kv(plane, pos, chunk_rows, &kf, &vf)?;
                        }
                    }
                }
                Lfm3Sides::ShortConv { state, block } => {
                    let (sb, sd) = prompt_side(outs, sides_base, state)?;
                    let values = decode_f32(&sb, sd)?;
                    for graph in self.chunk_graphs.values_mut() {
                        graph
                            .runner
                            .write_lfm3_state_values(self.chunk_plan, block, &values)?;
                    }
                    self.step
                        .runner
                        .write_lfm3_state_values(self.plan, block, &values)?;
                }
            }
        }
        Ok(())
    }

    /// Restore the stored prefix's rows and convolution state at boundary `k` into every prompt
    /// chunk graph and the step graph.
    fn restore_prefix(&mut self, stored: &crate::prefix::StoredPrefix, k: usize) -> Result<()> {
        let chunk_forms = self.chunk_graphs.len();
        let mut runners: Vec<&mut graphs::Runner> = self
            .chunk_graphs
            .values_mut()
            .map(|graph| &mut graph.runner)
            .collect();
        runners.push(&mut self.step.runner);
        let mut forms = vec![self.prompt_plane; chunk_forms];
        forms.push(self.step_plane);
        crate::prefix::restore(
            stored,
            k,
            self.plan,
            self.cfg,
            self.capacity,
            self.bound,
            &mut runners,
            &forms,
        )
    }

    /// Prepare this call's prefix capture and restore the stored prefix's state at `reuse_k` into
    /// every prompt chunk graph and the step graph.
    fn prepare_prefix(
        &mut self,
        old_prefix: Option<&crate::prefix::StoredPrefix>,
        reuse: bool,
        reuse_k: usize,
        capture_limit: usize,
    ) -> Result<()> {
        let capture = if reuse {
            Some(crate::prefix::PrefixCapture::new(
                self.plan.blocks,
                self.plan.planes,
                self.cfg.d,
                capture_limit,
                self.step_plane.dtype == DType::F16,
            ))
        } else {
            None
        };
        self.capture = capture;
        if let Some(capture) = self.capture.as_mut()
            && reuse_k > 0
        {
            let stored = old_prefix.ok_or_else(|| anyhow!("the stored prefix is missing"))?;
            capture.seed_from(stored, reuse_k)?;
        }
        for graph in self.chunk_graphs.values_mut() {
            graph.runner.zero_lfm3_states(self.chunk_plan)?;
            graph.runner.zero_lfm3_planes(
                self.chunk_plan,
                self.capacity,
                self.bound,
                self.prompt_plane,
            )?;
        }
        self.step
            .runner
            .zero_lfm3_planes(self.plan, self.capacity, self.bound, self.step_plane)?;
        if reuse_k > 0 {
            let stored = old_prefix.ok_or_else(|| anyhow!("the stored prefix is missing"))?;
            self.restore_prefix(stored, reuse_k)?;
        }
        Ok(())
    }

    /// Prefill the prompt chunks, returning the last chunk's logits when there was one.
    fn prefill_chunks(
        &mut self,
        generator: &Generator,
        prompt: &[usize],
        chunks: &[usize],
        reuse_k: usize,
    ) -> Result<Option<Vec<f32>>> {
        let sides_len = self.chunk_plan.side_outputs.len();
        let blocks = self.plan.blocks;
        let mut prompt_logits = None;
        let mut pos = reuse_k;
        for (index, &chunk_rows) in chunks.iter().enumerate() {
            let ids = &prompt[pos..pos + chunk_rows];
            let embedded = generator.embed(ids)?;
            let (cos_full, sin_full) = generator.rotation_rows(pos, chunk_rows, false);
            let (cos_swa, sin_swa) = generator.rotation_rows(pos, chunk_rows, true);
            let inputs = vec![
                ("x".to_string(), embedded),
                ("cos_full".to_string(), cos_full),
                ("sin_full".to_string(), sin_full),
                ("cos_swa".to_string(), cos_swa),
                ("sin_swa".to_string(), sin_swa),
                (
                    "mask_global".to_string(),
                    graphs::lfm3_chunk_mask(pos, chunk_rows, self.capacity, self.bound, None),
                ),
                (
                    "mask_window".to_string(),
                    graphs::lfm3_chunk_mask(
                        pos,
                        chunk_rows,
                        self.capacity,
                        self.bound,
                        Some(self.cfg.window),
                    ),
                ),
            ];
            let mut read_indices: Vec<usize> = Vec::new();
            let prompt_reads = crate::prefix::prompt_read_plan(
                self.capture.as_ref(),
                pos,
                sides_len,
                blocks,
                &mut read_indices,
            );
            let sides_base = prompt_reads.as_ref().map_or(0, |reads| reads.sides_base);
            let outs = self
                .chunk_graphs
                .get_mut(&chunk_rows)
                .expect("a graph was built for every chunk size")
                .runner
                .run_read_bytes(&inputs, &read_indices);
            self.write_prompt_sides(pos, chunk_rows, sides_base, &outs)?;
            if let (Some(reads), Some(capture)) = (prompt_reads, self.capture.as_mut()) {
                capture.record_prompt_outputs(&reads, pos, chunk_rows, blocks, &outs)?;
            }
            if index + 1 == chunks.len() {
                let (lb, ld) = prompt_side(&outs, sides_base, sides_len + 1)?;
                let last = decode_f32(&lb, ld)?;
                if last.len() != self.cfg.d {
                    bail!(
                        "the prompt's last row is {} values, not {}",
                        last.len(),
                        self.cfg.d
                    );
                }
                let out = self.head.run(&[("x".to_string(), last)]);
                prompt_logits = Some(
                    out.into_iter()
                        .next()
                        .ok_or_else(|| anyhow!("the head answered no logits"))?,
                );
            }
            pos += chunk_rows;
        }
        Ok(prompt_logits)
    }

    /// Run one decode step against the resident planes and record its capture rows.
    fn decode_step(
        &mut self,
        generator: &Generator,
        written: usize,
        next: usize,
    ) -> Result<Vec<f32>> {
        let (cos_full, sin_full) = generator.rotation(written, false);
        let (cos_swa, sin_swa) = generator.rotation(written, true);
        let inputs = vec![
            ("x".to_string(), generator.embed(&[next])?),
            ("cos_full".to_string(), cos_full),
            ("sin_full".to_string(), sin_full),
            ("cos_swa".to_string(), cos_swa),
            ("sin_swa".to_string(), sin_swa),
            (
                "mask_global".to_string(),
                graphs::lfm3_step_mask(written, self.capacity, self.bound, None),
            ),
            (
                "mask_window".to_string(),
                graphs::lfm3_step_mask(written, self.capacity, self.bound, Some(self.cfg.window)),
            ),
        ];
        let whole_dst = graphs::Retention::of(self.bound).slot(written);
        let step_reads = self.capture.as_ref().and_then(|capture| {
            capture.step_reads(
                written,
                self.plan.step_capture_mixes(),
                self.plan.step_capture_raws(),
                self.step_plane,
            )
        });
        let reads = step_reads
            .as_ref()
            .map_or_else(|| vec![1], |reads| reads.reads.clone());
        let out = self
            .step
            .runner
            .run_resident_planes_retained(
                &inputs,
                written,
                whole_dst,
                self.step_plane.row_elems,
                &reads,
            )
            .ok_or_else(|| anyhow!("the resident planes refused step {written}"))?;
        if self.plan.blocks > 0 && !self.step.runner.feed_state() {
            bail!("the state blocks refused the move at step {written}");
        }
        match self.capture.as_mut() {
            Some(capture) => {
                capture.finish_step(written, step_reads, self.plan.blocks, self.plan.planes, out)
            }
            None => out
                .into_iter()
                .next()
                .ok_or_else(|| anyhow!("the decode step answered no logits")),
        }
    }

    /// Capture the completed call's prefix state under the call's key.
    fn capture_prefix(
        &mut self,
        written: usize,
        history: &[usize],
    ) -> Result<crate::prefix::StoredPrefix> {
        let capture = self
            .capture
            .take()
            .ok_or_else(|| anyhow!("the prefix capture is missing"))?;
        let tokens_len = written.min(crate::prefix::PREFIX_MAX_TOKENS);
        let tokens_kept = history[..tokens_len].to_vec();
        let planes = crate::prefix::capture_planes(
            &self.step.runner,
            self.plan,
            self.capacity,
            self.bound,
            self.step_plane,
            written,
            tokens_len,
        )?;
        let key = crate::prefix::PrefixKey {
            device: self.device,
            cache: self.step_cache,
            retention: crate::prefix::RetentionKey::of(self.capacity, self.bound),
            part: self.part,
        };
        Ok(capture.into_stored(key, tokens_kept, planes))
    }
}

pub struct Generator {
    model: Arc<Model>,
    cfg: Lfm3Config,
    encoder: Encoder,
    decoder: Decoder,
    begin: usize,
    turn: usize,
    think: usize,
    end: usize,
    prompt: BTreeMap<(usize, usize, usize, bool), Compiled>,
    step: Option<(usize, usize, bool, Compiled)>,
    head: Option<Compiled>,
    /// The device and cache representation the cached graphs were built for; a change clears them
    /// rather than mixing graphs from two devices or cache forms.
    graph_key: Option<(mahbot_rlx_runtime::Device, Cache, Cache)>,
    last_forecast: Option<(ForecastKey, usize, Figures)>,
    /// Whether this generator consults and keeps a stored prefix; the library default is on, the
    /// stand's one-call measurement generator leaves it off.
    reuse_allowed: bool,
    /// The one stored prefix (the most recent successful call's sequence).
    prefix: Option<crate::prefix::StoredPrefix>,
}

impl Generator {
    pub fn open() -> Result<Self> {
        let model = Arc::new(Model::open_lfm3()?);
        let cfg = model.lfm3().clone();
        let encoder = Encoder::from_file(&model.file)
            .with_context(|| format!("building the encoder for `{}`", model.path.display()))?;
        let decoder = Decoder::from_file(&model.file)
            .with_context(|| format!("building the decoder for `{}`", model.path.display()))?;
        let begin = crate::tokenizer::specials(&model.file)?.bos.ok_or_else(|| {
            anyhow!(
                "the file declares no `tokenizer.ggml.bos_token_id`, which this arrangement begins with"
            )
        })?;
        // The markers are the arrangement's own text; the file supplies the ids.
        let marker = |what: &str, text: &str| -> Result<usize> {
            encoder.id(text).ok_or_else(|| {
                anyhow!(
                    "the file's vocabulary does not carry the {what} marker `{text}` ({}), which \
                     this arrangement needs",
                    crate::measurements::hex(text.as_bytes())
                )
            })
        };
        let (turn, end, think) = (
            marker("turn", TURN)?,
            marker("end of turn", END)?,
            marker("thinking opener", THINK)?,
        );
        Ok(Self {
            model,
            cfg,
            encoder,
            decoder,
            begin,
            turn,
            think,
            end,
            prompt: BTreeMap::new(),
            step: None,
            head: None,
            graph_key: None,
            last_forecast: None,
            reuse_allowed: true,
            prefix: None,
        })
    }

    /// A one-call measurement generator (the CLI and the stand): it neither consults nor keeps a
    /// stored prefix, so each call pays no prefix capture and the stand's cold and warm calls
    /// measure the same one-call work. Naming `MAHBOT_PREFIX_REUSE` explicitly still overrides
    /// this (`on`).
    pub fn open_single_call() -> Result<Self> {
        let mut generator = Self::open()?;
        generator.reuse_allowed = false;
        Ok(generator)
    }

    /// Give the stored prefix back. Returns the logical cache bytes released and, when a memory
    /// basis is available and a prefix was held, the measured drop in the process's memory with its
    /// basis; a release with nothing held reports no measured figure.
    pub fn release_prefix(&mut self) -> Released {
        let Some(held) = self.prefix.take() else {
            return Released::default();
        };
        let sample = || {
            report::footprint()
                .map(|(current, _)| ("footprint", current))
                .or_else(|| report::resident_rss().map(|bytes| ("resident", bytes)))
        };
        let before = sample();
        let logical_bytes = held.bytes();
        drop(held);
        let after = sample();
        let (measured_bytes, measured_basis) = match (before, after) {
            (Some((basis, before)), Some((_, after))) => {
                (Some(before.saturating_sub(after)), Some(basis))
            }
            _ => (None, None),
        };
        Released {
            logical_bytes,
            measured_bytes,
            measured_basis,
        }
    }

    /// The context bound the file declares: the longest sequence, prompt and generation together,
    /// that this call can reach.
    pub fn context(&self) -> usize {
        self.cfg.context_length
    }

    /// The arrangement, in ids: the beginning marker, one user turn, the assistant prefix with the
    /// thinking opener. One turn, no substitution, no streaming.
    fn prompt(&self, text: &str) -> Vec<usize> {
        let mut ids = vec![self.begin, self.turn];
        ids.extend(self.encoder.encode("user\n"));
        ids.extend(self.encoder.encode(text));
        ids.push(self.end);
        ids.extend(self.encoder.encode("\n"));
        ids.push(self.turn);
        ids.extend(self.encoder.encode("assistant\n"));
        ids.push(self.think);
        ids
    }

    /// The tokens the arrangement gives `text`, markers included.
    pub fn prompt_rows(&self, text: &str) -> usize {
        self.prompt(text).len()
    }

    /// The token ids the arrangement gives `text`, markers included.
    #[cfg(feature = "hand-run")]
    #[doc(hidden)]
    pub fn prompt_tokens(&self, text: &str) -> Vec<usize> {
        self.prompt(text)
    }

    /// Text whose arrangement comes as close as whole words allow to `rows` prompt tokens, starting
    /// from `base` and padding with neutral filler words. A target below the arrangement `base`
    /// already makes, or past the context bound, is refused.
    pub fn text_for_prompt_rows(&self, base: &str, rows: usize) -> Result<String> {
        let context = self.context();
        if rows >= context {
            bail!("{}", context_limit_text(rows, context));
        }
        let floor = self.prompt_rows(base);
        if rows < floor {
            bail!(
                "a {rows}-token prompt is below the {floor}-token arrangement `{base}` makes, \
                 markers included"
            );
        }
        let words: Vec<&str> = FILLER_PARAGRAPH.split_whitespace().collect();
        let text = |count: usize| {
            let mut out = base.to_string();
            for word in 0..count {
                out.push(' ');
                out.push_str(words[word % words.len()]);
            }
            out
        };
        // Adding a word never takes a token away, so the closest arrangement under the target is a
        // binary search over how many filler words are there.
        let (mut lo, mut hi) = (0usize, 1usize);
        while self.prompt_rows(&text(hi)) <= rows {
            lo = hi;
            hi *= 2;
        }
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if self.prompt_rows(&text(mid)) <= rows {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(text(lo))
    }

    /// One call: `max_new` tokens at most, stopping at the end marker, with the context bound
    /// covering the prompt and the generation together.
    pub fn generate(&mut self, text: &str, max_new: usize, mode: Mode) -> Result<Answer> {
        self.run(text, max_new, mode, true)
    }

    /// A fixed number of decode steps, the end marker not shortening it: the stand row measures a
    /// fixed amount of work, not the model's willingness to stop.
    pub fn generate_steps(&mut self, text: &str, steps: usize) -> Result<Answer> {
        self.run(text, steps, Mode::Greedy, false)
    }

    /// Test entry: decode from a raw token sequence, so generated tokens can appear in a later
    /// prompt and be reused.
    #[cfg(feature = "hand-run")]
    #[doc(hidden)]
    pub fn generate_token_ids_steps(&mut self, prompt: Vec<usize>, steps: usize) -> Result<Answer> {
        if prompt.is_empty() {
            bail!("a raw token prompt needs at least one token");
        }
        check_steps(steps)?;
        self.run_prompt(prompt, steps, Mode::Greedy, false)
    }

    /// Test entry: how many prompt-chunk graphs the generator currently holds.
    #[cfg(feature = "hand-run")]
    #[doc(hidden)]
    pub fn cached_prompt_graphs(&self) -> usize {
        self.prompt.len()
    }

    fn run(&mut self, text: &str, steps: usize, mode: Mode, stop_at_end: bool) -> Result<Answer> {
        check_request(text, steps)?;
        let prompt = self.prompt(text);
        self.run_prompt(prompt, steps, mode, stop_at_end)
    }

    /// The longest restorable boundary in the stored prefix for `prompt`.
    fn reuse_boundary(
        &self,
        shared: usize,
        part: usize,
        capacity: usize,
        plan: &Lfm3Plan,
    ) -> usize {
        let Some(stored) = self.prefix.as_ref() else {
            return 0;
        };
        if stored.key.part != part {
            return 0;
        }
        crate::prefix::choose_reuse(stored, shared, capacity, plan)
    }

    /// Leading prompt tokens shared with the stored prefix.
    fn shared_prefix(&self, prompt: &[usize]) -> usize {
        self.prefix.as_ref().map_or(0, |stored| {
            crate::prefix::common_prefix(&stored.tokens, prompt)
        })
    }

    fn run_prompt(
        &mut self,
        prompt: Vec<usize>,
        steps: usize,
        mode: Mode,
        stop_at_end: bool,
    ) -> Result<Answer> {
        let pick = match mode {
            Mode::Greedy => Pick::Greedy,
            Mode::Sample { seed } => {
                let (temp, top_k, penalty) = self.cfg.sampling.resolved()?;
                Pick::Sample {
                    temp,
                    top_k,
                    penalty,
                    seed,
                }
            }
        };
        let rows = prompt.len();
        let context = self.context();
        if rows >= context {
            return Err(refused(context_limit_text(rows, context)));
        }
        let budget = steps.min(context - rows);
        let reduced_to_fit = steps > context - rows;
        let capacity = rows + budget;
        let part = prompt_part_resolved()?;
        let plan = Lfm3Plan::of(&self.cfg)?;
        let chunk_plan = Lfm3Plan::of_chunk(&self.cfg)?;
        let request = kv_bound_resolved()?;
        let reuse = crate::prefix::reuse_enabled(self.reuse_allowed)?;
        let capture_limit = capacity.min(crate::prefix::PREFIX_MAX_TOKENS);

        // The boundary the stored prefix can offer before admission settles the call's key and
        // bound: token match and layout restorability under the stored retention rule.
        let mut shared_prefix = if reuse {
            self.shared_prefix(&prompt)
        } else {
            0
        };
        let mut reuse_k = if reuse {
            self.reuse_boundary(shared_prefix, part, capacity, &plan)
        } else {
            0
        };
        let mut shape = CallShape {
            rows,
            capacity,
            part,
            chunks: split_prompt(rows - reuse_k, part)?,
            plan: &plan,
            capture: reuse,
        };

        let (selection, shared_prefix) = loop {
            let mut selection = self.select_device(&shape, request)?;
            device::with_fallback_allowed(|| {
                self.build(
                    &shape.chunks,
                    capacity,
                    selection.bound,
                    selection.device,
                    selection.prompt_cache,
                    selection.step_cache,
                    reuse,
                )
            })?;
            // The graphs compiled inside `build`, so the device and its cache representation are
            // settled now. A non-capacity graphics compile failure may have switched the device
            // under automatic choice; discard every graph, admit the call again on the settled
            // device, and rebuild the whole set there.
            let mut settled = device::chosen_device().unwrap_or(selection.device);
            if settled != selection.device {
                self.clear_graphs();
                let asked = device::asked().map_err(|message| anyhow!(message))?;
                selection = match self.resolve_on(&shape, settled, asked, request)? {
                    Candidate::Fits(selection) => selection,
                    Candidate::Refused(reason) => return Err(refused(reason)),
                };
                device::with_fallback_allowed(|| {
                    self.build(
                        &shape.chunks,
                        capacity,
                        selection.bound,
                        selection.device,
                        selection.prompt_cache,
                        selection.step_cache,
                        reuse,
                    )
                })?;
                settled = device::chosen_device().unwrap_or(selection.device);
            }
            let Selection {
                device,
                prompt_cache,
                step_cache,
                bound,
            } = selection;
            let cache = device::cache()?;
            if settled != device || cache != step_cache {
                self.clear_graphs();
                bail!("{}", settled_mismatch(device, step_cache, settled, cache));
            }
            let key = crate::prefix::PrefixKey {
                device: settled,
                cache,
                retention: crate::prefix::RetentionKey::of(capacity, bound),
                part,
            };
            if self.prefix.as_ref().is_some_and(|stored| stored.key != key) {
                self.prefix = None;
                shared_prefix = 0;
                if reuse_k > 0 {
                    reuse_k = 0;
                    shape.chunks = split_prompt(rows, part)?;
                    continue;
                }
            }
            break (
                Selection {
                    device,
                    prompt_cache,
                    step_cache,
                    bound,
                },
                shared_prefix,
            );
        };
        let Selection {
            device,
            prompt_cache,
            step_cache,
            bound,
        } = selection;
        let prompt_plane = PlaneForm::of(prompt_cache, plan.hkv, self.cfg.head_dim);
        let step_plane = PlaneForm::of(step_cache, plan.hkv, self.cfg.head_dim);
        let mut chunk_graphs: BTreeMap<usize, Compiled> = BTreeMap::new();
        for size in shape.chunks.iter().copied().collect::<BTreeSet<_>>() {
            let graph = self
                .prompt
                .remove(&(size, capacity, bound, reuse))
                .ok_or_else(|| anyhow!("the prompt chunk graph for {size} rows is missing"))?;
            chunk_graphs.insert(size, graph);
        }
        let step = self
            .step
            .take()
            .ok_or_else(|| anyhow!("the step graph is missing after the build"))?
            .3;
        let head = self
            .head
            .take()
            .ok_or_else(|| anyhow!("the head graph is missing after the build"))?;
        let figures = {
            let settled = device::chosen_device().unwrap_or_else(device::of);
            let (_, weights_in_arena) = weight_policy(settled);
            let retained = self.retained_prompt(&shape, bound, settled, prompt_cache, step_cache);
            let prompt_figures: Vec<GraphFigure> = chunk_graphs
                .values()
                .map(|graph| GraphFigure::compiled(graph, weights_in_arena))
                .chain(
                    retained
                        .iter()
                        .map(|&(_, graph)| GraphFigure::compiled(graph, weights_in_arena)),
                )
                .collect();
            self.call_figures(
                &shape,
                bound,
                prompt_cache,
                step_cache,
                settled,
                &prompt_figures,
                GraphFigure::compiled(&step, weights_in_arena),
                GraphFigure::compiled(&head, weights_in_arena),
            )
        };
        let old_prefix = self.prefix.take();
        let mut call = CallContext {
            cfg: &self.cfg,
            plan: &plan,
            chunk_plan: &chunk_plan,
            capacity,
            bound,
            part,
            device,
            step_cache,
            prompt_plane,
            step_plane,
            chunk_graphs,
            step,
            head,
            capture: None,
        };
        // A call that fails puts its graphs and its earlier stored prefix back: the next call must
        // not pay for them again, and never sees half-written prefix state.
        let outcome: Result<(Answer, Option<crate::prefix::StoredPrefix>)> = (|| {
            let prompt_clock = Stopwatch::start();
            call.prepare_prefix(old_prefix.as_ref(), reuse, reuse_k, capture_limit)?;
            let prompt_logits = call.prefill_chunks(&*self, &prompt, &shape.chunks, reuse_k)?;
            let prompt_logits = match prompt_logits {
                Some(logits) => logits,
                None => {
                    let stored = old_prefix
                        .as_ref()
                        .ok_or_else(|| anyhow!("the stored prefix is missing"))?;
                    let hidden = stored.hidden_at(rows - 1, self.cfg.d).ok_or_else(|| {
                        anyhow!(
                            "the stored prefix has no hidden row at position {}",
                            rows - 1
                        )
                    })?;
                    call.head
                        .run(&[("x".to_string(), hidden)])
                        .into_iter()
                        .next()
                        .ok_or_else(|| anyhow!("the head answered no logits"))?
                }
            };
            // The repetition penalty reads everything the call has seen, the prompt included.
            let mut history = prompt;
            let (mut next, mut margin) = pick.next(&prompt_logits, &history, 0);
            let mut margins: Vec<f32> = Vec::with_capacity(budget);
            call.step
                .runner
                .register_lfm3_feeds(call.plan, call.capacity)?;
            let prompt_ms = prompt_clock.ms();

            let decode_clock = Stopwatch::start();
            let mut generated: Vec<usize> = Vec::with_capacity(budget);
            let mut written = rows;
            let mut at_bound = true;
            while generated.len() < budget {
                // The end marker stops the call before it is accepted as a token, the first one
                // included: a marker is the answer's end, not part of it.
                if stop_at_end && next == self.end {
                    at_bound = false;
                    break;
                }
                let logits = call.decode_step(&*self, written, next)?;
                generated.push(next);
                margins.push(margin);
                history.push(next);
                written += 1;
                (next, margin) = pick.next(&logits, &history, generated.len());
            }
            let decode_ms = decode_clock.ms();
            let phases = Phases {
                prompt_ms,
                decode_ms,
                steps: generated.len(),
            };
            let text = self.decoder.decode(&generated);
            let kept_rows = written.min(bound);
            let footprint = Footprint {
                prompt_rows: rows,
                chunks: shape.chunks.len(),
                part_rows: part,
                capacity,
                bound_rows: bound,
                kept_rows,
                dropped_rows: written - kept_rows,
                weights: figures.weights,
                state: figures.state,
                prompt_graph: figures.prompt_graph,
                step_graph: figures.step_graph,
                head_graph: figures.head_graph,
                graph_work: figures.graph_work,
                attention_scratch: figures.attention_scratch,
                prompt_host: figures.prompt_host,
            };
            let stored = if call.capture.is_some() {
                Some(call.capture_prefix(written, &history)?)
            } else {
                None
            };
            Ok((
                Answer {
                    tokens: generated,
                    text,
                    at_bound,
                    reduced_to_fit,
                    margins,
                    phases,
                    footprint,
                    reused_prefix: reuse_k,
                    shared_prefix,
                },
                stored,
            ))
        })();
        let CallContext {
            chunk_graphs,
            step,
            head,
            ..
        } = call;
        for (size, graph) in chunk_graphs {
            self.prompt.insert((size, capacity, bound, reuse), graph);
        }
        self.step = Some((capacity, bound, reuse, step));
        self.head = Some(head);
        let (prefix, outcome) = match outcome {
            Ok((value, stored)) => (stored.or(old_prefix), Ok(value)),
            Err(error) => (old_prefix, Err(error)),
        };
        self.prefix = prefix;
        outcome
    }

    /// One rotation class at one position.
    fn rotation(&self, pos: usize, windowed: bool) -> (Vec<f32>, Vec<f32>) {
        self.rotation_rows(pos, 1, windowed)
    }

    fn rotation_rows(&self, pos: usize, rows: usize, windowed: bool) -> (Vec<f32>, Vec<f32>) {
        let (base, divisors) = self.cfg.rotation(windowed);
        let (cos, sin) = host::rope_tables_at(pos, rows, self.cfg.rope_dim, base, &divisors);
        let narrow = |table: Vec<f64>| table.into_iter().map(|v| v as f32).collect();
        (narrow(cos), narrow(sin))
    }

    fn embed(&self, ids: &[usize]) -> Result<Vec<f32>> {
        let picks: Vec<(usize, usize)> = ids.iter().map(|&id| (0, id)).collect();
        let rows = self
            .model
            .table_rows_f32("token_embd.weight", &picks, self.cfg.d)?;
        Ok(rows.concat())
    }

    fn clear_graphs(&mut self) {
        self.prompt.clear();
        self.step = None;
        self.head = None;
        self.graph_key = None;
    }

    fn compile_missing(
        &self,
        chunks: &[usize],
        capacity: usize,
        bound: usize,
        prompt_cache: Cache,
        step_cache: Cache,
        capture: bool,
    ) -> Result<(
        BTreeMap<(usize, usize, usize, bool), Compiled>,
        Option<Compiled>,
        Option<Compiled>,
    )> {
        let wanted: BTreeSet<usize> = chunks.iter().copied().collect();
        let mut prompt = BTreeMap::new();
        // Prompt chunks take the row-grouped packed GEMM route so a row's arithmetic does not
        // depend on the chunk's row count; a restored prefix then matches a from-scratch call of
        // any prompt sharing it. The route is a compile choice of these graphs, not a process
        // toggle, so no other flow's graphs are affected.
        let prompt_options = mahbot_rlx_runtime::CompileOptions::new().wgpu_gemm_coop(false);
        for rows in wanted {
            if !self.prompt.contains_key(&(rows, capacity, bound, capture)) {
                let compiled = crate::report::compiled_with_options(
                    &graphs::lfm3_prompt_name(rows, capacity, bound),
                    &prompt_options,
                    || {
                        graphs::lfm3_prompt_chunk(
                            Arc::clone(&self.model),
                            rows,
                            capacity,
                            bound,
                            prompt_cache,
                            capture,
                        )
                    },
                )?;
                prompt.insert((rows, capacity, bound, capture), compiled);
            }
        }
        let step = if matches!(&self.step, Some((held_capacity, held_bound, held_capture, _)) if *held_capacity == capacity && *held_bound == bound && *held_capture == capture)
        {
            None
        } else {
            Some(crate::report::compiled(
                &graphs::lfm3_step_name(capacity, bound),
                || {
                    graphs::lfm3_step_capture(
                        Arc::clone(&self.model),
                        capacity,
                        bound,
                        step_cache,
                        capture,
                    )
                },
            )?)
        };
        let head = if self.head.is_some() {
            None
        } else {
            Some(crate::report::compiled("lfm3-head", || {
                graphs::lfm3_head(Arc::clone(&self.model))
            })?)
        };
        Ok((prompt, step, head))
    }

    /// Build all graphs this call needs without leaving a partial set behind. If a compile switches
    /// the device under automatic choice, the caller discards every graph and rebuilds the whole
    /// set on the settled device.
    fn build(
        &mut self,
        chunks: &[usize],
        capacity: usize,
        bound: usize,
        device: mahbot_rlx_runtime::Device,
        prompt_cache: Cache,
        step_cache: Cache,
        capture: bool,
    ) -> Result<()> {
        let key = (device, prompt_cache, step_cache);
        if self.graph_key != Some(key) {
            self.clear_graphs();
        }
        let wanted: BTreeSet<usize> = chunks.iter().copied().collect();
        // Drop graphs the new call cannot reuse before compiling, so a reused generator never
        // holds both the old capacity set and the new one.
        let keep_all = wanted.is_empty();
        self.prompt
            .retain(|&(rows, held_capacity, held_bound, held_capture), _| {
                held_capacity == capacity
                    && held_bound == bound
                    && held_capture == capture
                    && (keep_all || wanted.contains(&rows))
            });
        if self
            .step
            .as_ref()
            .is_some_and(|(held_capacity, held_bound, held_capture, _)| {
                *held_capacity != capacity || *held_bound != bound || *held_capture != capture
            })
        {
            self.step = None;
        }
        match self.compile_missing(chunks, capacity, bound, prompt_cache, step_cache, capture) {
            Ok((prompt, step, head)) => {
                self.prompt.extend(prompt);
                if let Some(step) = step {
                    self.step = Some((capacity, bound, capture, step));
                }
                if let Some(head) = head {
                    self.head = Some(head);
                }
                self.graph_key = Some(key);
                Self::note_route();
                Ok(())
            }
            Err(error) => {
                if device::chosen_device().is_some_and(|settled| settled != device) {
                    self.clear_graphs();
                }
                Err(error)
            }
        }
    }

    /// The planned figures for this call on `device` at `bound` whole-context rows, reused when
    /// the same call shape is asked again. The graphs built here are only planned, never compiled
    /// or run.
    fn forecast_for(
        &mut self,
        shape: &CallShape<'_>,
        prompt_cache: Cache,
        step_cache: Cache,
        device: mahbot_rlx_runtime::Device,
        bound: usize,
    ) -> Result<Figures> {
        let retained = self.retained_prompt(shape, bound, device, prompt_cache, step_cache);
        let mut retained_rows: Vec<usize> = retained.iter().map(|&(rows, _)| rows).collect();
        retained_rows.sort_unstable();
        let key = ForecastKey {
            rows: shape.rows,
            capacity: shape.capacity,
            part: shape.part,
            prefilled: shape.prefilled(),
            capture: shape.capture,
            held_prefix: self.prefix.as_ref().map_or(0, |prefix| prefix.bytes()),
            retained_prompt: retained_rows,
            prompt_cache,
            step_cache,
            device,
        };
        if let Some((held, held_bound, forecast)) = &self.last_forecast
            && held == &key
            && *held_bound == bound
        {
            return Ok(*forecast);
        }
        let computed = device::catch_quiet(|| {
            self.compute_forecast(shape, bound, prompt_cache, step_cache, device, &retained)
        });
        // The throwaway planned graphs leave their build record in this thread's emit thread-locals;
        // clear it so only a real compile owns the record.
        crate::emit::clear_origins();
        let forecast = match computed {
            Ok(result) => result?,
            Err(payload) => {
                let message = payload
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
                    .unwrap_or_else(|| "no message".to_string());
                return Err(anyhow!(
                    "the call's planned figures could not be computed at a {}-row prompt: \
                     {message} — this is a planning fault, not a capacity refusal",
                    shape.rows
                ));
            }
        };
        self.last_forecast = Some((key, bound, forecast));
        Ok(forecast)
    }

    /// The one memory decomposition a call uses: the reported footprint and the admission forecast
    /// both feed their graph arenas, weight bytes and largest tensors here, so state, chunk copies,
    /// attention scratch, host prompt work and graph work cannot drift between them.
    #[allow(clippy::too_many_arguments)]
    fn call_figures(
        &self,
        shape: &CallShape<'_>,
        bound: usize,
        prompt_cache: Cache,
        step_cache: Cache,
        device: mahbot_rlx_runtime::Device,
        prompt_graphs: &[GraphFigure],
        step_graph: GraphFigure,
        head_graph: GraphFigure,
    ) -> Figures {
        let prompt_plane = PlaneForm::of(prompt_cache, shape.plan.hkv, self.cfg.head_dim);
        let step_plane = PlaneForm::of(step_cache, shape.plan.hkv, self.cfg.head_dim);
        let prompt_graph: u64 = prompt_graphs.iter().map(|g| g.arena).sum();
        let activation: u64 = prompt_graphs
            .iter()
            .map(|g| g.activation)
            .chain([step_graph.activation, head_graph.activation])
            .sum();
        let weight_slots: u64 = prompt_graphs
            .iter()
            .map(|g| g.weights)
            .chain([step_graph.weights, head_graph.weights])
            .sum();
        let max_weights = prompt_graphs
            .iter()
            .map(|g| g.weights)
            .chain([step_graph.weights, head_graph.weights])
            .max()
            .unwrap_or(0);
        let (shared, _) = weight_policy(device);
        let weights = if shared { max_weights } else { weight_slots };
        let state = shape
            .plan
            .state_bytes(shape.capacity, bound, prompt_plane)
            .saturating_mul(prompt_graphs.len() as u64)
            .saturating_add(shape.plan.state_bytes(shape.capacity, bound, step_plane));
        let max_chunk = shape.chunks.iter().copied().max().unwrap_or(0);
        let attention_scratch = match device {
            mahbot_rlx_runtime::Device::Cpu => shape
                .plan
                .cpu_attention_scratch(&self.cfg, max_chunk, shape.capacity, bound, true)
                .max(
                    shape
                        .plan
                        .cpu_attention_scratch(&self.cfg, 1, shape.capacity, bound, false),
                ),
            mahbot_rlx_runtime::Device::Gpu => 0,
        };
        let max_graph_arena = prompt_graphs
            .iter()
            .map(|g| g.activation)
            .chain([step_graph.activation, head_graph.activation])
            .max()
            .unwrap_or(0);
        let held = self.prefix.as_ref().map_or(0, |prefix| prefix.bytes());
        let prefix_host = held
            + if shape.capture {
                crate::prefix::capture_host_bytes(
                    shape.plan,
                    &self.cfg,
                    shape.capacity,
                    step_plane,
                    self.cfg.head.vocab(),
                )
            } else {
                0
            };
        Figures {
            weights,
            state,
            prompt_graph,
            step_graph: step_graph.arena,
            head_graph: head_graph.arena,
            graph_work: activation.saturating_sub(state),
            attention_scratch,
            prompt_host: shape.plan.host_prompt_bytes(
                &self.cfg,
                max_chunk,
                shape.capacity,
                bound,
                prompt_plane,
                shape.capture,
            ) + prefix_host,
            max_graph_arena,
        }
    }

    /// Compiled prompt-chunk graphs a call keeps resident without using them: a full-prefix reuse
    /// (no chunks) leaves the generator's same-shape prompt graphs in place.
    fn retained_prompt(
        &self,
        shape: &CallShape<'_>,
        bound: usize,
        device: mahbot_rlx_runtime::Device,
        prompt_cache: Cache,
        step_cache: Cache,
    ) -> Vec<(usize, &Compiled)> {
        if !shape.chunks.is_empty() || self.graph_key != Some((device, prompt_cache, step_cache)) {
            return Vec::new();
        }
        self.prompt
            .iter()
            .filter(|&(&(_, capacity, held_bound, capture), _)| {
                capacity == shape.capacity && held_bound == bound && capture == shape.capture
            })
            .map(|(&(rows, ..), graph)| (rows, graph))
            .collect()
    }

    fn compute_forecast(
        &self,
        shape: &CallShape<'_>,
        bound: usize,
        prompt_cache: Cache,
        step_cache: Cache,
        device: mahbot_rlx_runtime::Device,
        retained: &[(usize, &Compiled)],
    ) -> Result<Figures> {
        let unique: BTreeSet<usize> = shape.chunks.iter().copied().collect();
        let mut prompt_graphs = Vec::with_capacity(unique.len());
        for size in &unique {
            let built = graphs::lfm3_prompt_chunk(
                Arc::clone(&self.model),
                *size,
                shape.capacity,
                bound,
                prompt_cache,
                shape.capture,
            )?;
            let graph = built.into_graph()?;
            let weights = graphs::built_weights_bytes(&graph);
            let arena = mahbot_rlx_runtime::planned_graph_bytes(graph, device);
            prompt_graphs.push(GraphFigure::planned(arena, weights));
        }
        let (_, weights_in_arena) = weight_policy(device);
        prompt_graphs.extend(
            retained
                .iter()
                .map(|&(_, graph)| GraphFigure::compiled(graph, weights_in_arena)),
        );
        let built = graphs::lfm3_step_capture(
            Arc::clone(&self.model),
            shape.capacity,
            bound,
            step_cache,
            shape.capture,
        )?;
        let graph = built.into_graph()?;
        let weights = graphs::built_weights_bytes(&graph);
        let arena = mahbot_rlx_runtime::planned_graph_bytes(graph, device);
        let step_graph = GraphFigure::planned(arena, weights);
        let built = graphs::lfm3_head(Arc::clone(&self.model))?;
        let graph = built.into_graph()?;
        let weights = graphs::built_weights_bytes(&graph);
        let arena = mahbot_rlx_runtime::planned_graph_bytes(graph, device);
        let head_graph = GraphFigure::planned(arena, weights);
        Ok(self.call_figures(
            shape,
            bound,
            prompt_cache,
            step_cache,
            device,
            &prompt_graphs,
            step_graph,
            head_graph,
        ))
    }

    /// Whether a call's planned figures fit the configured memory ceiling and the graphics
    /// device's single-buffer limit.
    fn fits(&self, device: mahbot_rlx_runtime::Device, forecast: &Figures) -> Result<bool> {
        if device == mahbot_rlx_runtime::Device::Gpu
            && let Some(limit) = mahbot_rlx_runtime::device_binding_limit(device)
            && forecast.max_graph_arena > limit
        {
            return Ok(false);
        }
        let ceiling = u128::from(crate::guard::max_rss_mib()?) * 1024 * 1024;
        Ok(forecast.total(RUNTIME_RESERVE_BYTES) <= ceiling)
    }

    /// The call is refused when its own planned figures pass the configured memory ceiling or the
    /// graphics device's single-buffer limit; the refusal names the limit hit and what to change.
    fn limit_refusal(
        &mut self,
        shape: &CallShape<'_>,
        device: mahbot_rlx_runtime::Device,
        asked: device::Asked,
        forecast: &Figures,
        bound: usize,
    ) -> Result<Option<String>> {
        let bound = bound.min(shape.capacity);
        let bounded = (bound < shape.capacity).then_some(bound);
        let bounded_note = bounded
            .map(|b| format!(" even with the whole-context cache bounded to {b} rows"))
            .unwrap_or_default();
        let mut reasons: Vec<String> = Vec::new();
        if device == mahbot_rlx_runtime::Device::Gpu
            && let Some(limit) = mahbot_rlx_runtime::device_binding_limit(device)
        {
            let need = forecast.max_graph_arena;
            if need > limit {
                reasons.push(format!(
                    "the call's largest graph needs {} of device buffer at a {}-row \
                     prompt{bounded_note}, past the graphics device's {} single-buffer limit — \
                     shorten the prompt, ask for fewer generation steps, lower {PROMPT_PART} \
                     (currently {}), or run on the processor with MAHBOT_DEVICE=cpu",
                    report::human(need),
                    shape.rows,
                    report::human(limit),
                    shape.part,
                ));
            }
        }
        let ceiling_mib = crate::guard::max_rss_mib()?;
        let ceiling = u128::from(ceiling_mib) * 1024 * 1024;
        let reserve = RUNTIME_RESERVE_BYTES;
        let total = forecast.total(reserve);
        if total > ceiling {
            let budget = shape.capacity.saturating_sub(shape.rows);
            let budget_only = if budget > 0 {
                let step_cache = device::cache_for(device, asked)?;
                let prompt_cache = prompt_form(step_cache);
                let base_shape = CallShape {
                    rows: shape.rows,
                    capacity: shape.rows,
                    ..shape.clone()
                };
                let base = self.forecast_for(
                    &base_shape,
                    prompt_cache,
                    step_cache,
                    device,
                    bound.min(shape.rows),
                )?;
                base.total(reserve) <= ceiling
            } else {
                false
            };
            let detail = forecast.detail(reserve);
            reasons.push(ceiling_refusal(
                total,
                shape.rows,
                &detail,
                ceiling_mib,
                budget,
                budget_only,
                bounded,
            ));
        }
        Ok((!reasons.is_empty()).then(|| reasons.join("; ")))
    }

    fn evaluate_at(
        &mut self,
        shape: &CallShape<'_>,
        device: mahbot_rlx_runtime::Device,
        asked: device::Asked,
        bound: usize,
    ) -> Result<(Cache, Cache, Figures)> {
        let step_cache = device::cache_for(device, asked)?;
        let prompt_cache = prompt_form(step_cache);
        let forecast = self.forecast_for(shape, prompt_cache, step_cache, device, bound)?;
        Ok((prompt_cache, step_cache, forecast))
    }

    /// The call on `device` when its full context fits there.
    fn fit_full(
        &mut self,
        shape: &CallShape<'_>,
        device: mahbot_rlx_runtime::Device,
        asked: device::Asked,
    ) -> Result<Option<Selection>> {
        let (prompt_cache, step_cache, figures) =
            self.evaluate_at(shape, device, asked, shape.capacity)?;
        if !self.fits(device, &figures)? {
            return Ok(None);
        }
        Ok(Some(Selection {
            device,
            prompt_cache,
            step_cache,
            bound: shape.capacity,
        }))
    }

    /// The bounds to search for a fitting bounded cache, as ascending inclusive ranges inside
    /// which every prompt chunk's attention route is fixed. Within one range planned bytes are
    /// assumed to grow with the bound as the planner packs the same live ranges over larger
    /// planes; the dense arrangement's scratch cap can drop them at a range edge, so each such
    /// transition splits the range. A packing shift that broke the assumption could only choose a
    /// smaller fitting bound, never an over-budget one, because every returned bound was
    /// forecasted and checked by `fits`.
    fn bound_ranges(
        &self,
        shape: &CallShape<'_>,
        device: mahbot_rlx_runtime::Device,
        floor: usize,
        hi: usize,
    ) -> Vec<(usize, usize)> {
        let mut cuts = Vec::new();
        if device == mahbot_rlx_runtime::Device::Gpu {
            for size in shape.chunks.iter().copied().collect::<BTreeSet<_>>() {
                let limit = mahbot_rlx_wgpu::dense_attention_key_limit(
                    u32::try_from(size).unwrap_or(u32::MAX),
                    u32::try_from(self.cfg.head_dim).unwrap_or(u32::MAX),
                    u32::try_from(self.cfg.head_dim).unwrap_or(u32::MAX),
                    1,
                    u32::try_from(self.cfg.heads).unwrap_or(u32::MAX),
                ) as usize;
                // A whole-context prompt chunk attends `bound + 1` resident rows plus its own rows.
                if let Some(last_dense) = limit.checked_sub(size + 1)
                    && last_dense >= floor
                    && last_dense < hi
                {
                    cuts.push(last_dense);
                }
            }
        }
        cuts.sort_unstable();
        cuts.dedup();
        let mut ranges = Vec::with_capacity(cuts.len() + 1);
        let mut start = floor;
        for cut in cuts {
            ranges.push((start, cut));
            start = cut + 1;
        }
        ranges.push((start, hi));
        ranges
    }

    /// The most whole-context rows that fit on `device` at `cap`, never fewer than the graph's
    /// floor: `None` when even the floor does not fit. Planned bytes need not be monotone across
    /// route and scratch transitions, so the search splits the range at every route transition and
    /// bisects within each fixed-route range, where bytes are monotone.
    fn fit_bounded(
        &mut self,
        shape: &CallShape<'_>,
        device: mahbot_rlx_runtime::Device,
        asked: device::Asked,
        cap: usize,
    ) -> Result<Option<Selection>> {
        let step_cache = device::cache_for(device, asked)?;
        let prompt_cache = prompt_form(step_cache);
        let hi = cap.min(shape.capacity);
        let floor = graphs::MIN_BOUND_ROWS.min(shape.capacity);
        if hi < floor {
            return Ok(None);
        }
        let selection = |bound| Selection {
            device,
            prompt_cache,
            step_cache,
            bound,
        };
        for (lo, high) in self
            .bound_ranges(shape, device, floor, hi)
            .into_iter()
            .rev()
        {
            let high_figures = self.forecast_for(shape, prompt_cache, step_cache, device, high)?;
            if self.fits(device, &high_figures)? {
                return Ok(Some(selection(high)));
            }
            if lo == high {
                continue;
            }
            let low_figures = self.forecast_for(shape, prompt_cache, step_cache, device, lo)?;
            if !self.fits(device, &low_figures)? {
                continue;
            }
            let (mut fits, mut unfit) = (lo, high);
            while fits + 1 < unfit {
                let mid = fits + (unfit - fits) / 2;
                let figures = self.forecast_for(shape, prompt_cache, step_cache, device, mid)?;
                if self.fits(device, &figures)? {
                    fits = mid;
                } else {
                    unfit = mid;
                }
            }
            return Ok(Some(selection(fits)));
        }
        Ok(None)
    }

    /// The refusal wording for `device` at `bound`.
    fn refusal_at(
        &mut self,
        shape: &CallShape<'_>,
        device: mahbot_rlx_runtime::Device,
        asked: device::Asked,
        bound: usize,
    ) -> Result<String> {
        let bound = bound.min(shape.capacity);
        let (_, _, figures) = self.evaluate_at(shape, device, asked, bound)?;
        if let Some(reason) = self.limit_refusal(shape, device, asked, &figures, bound)? {
            return Ok(reason);
        }
        Ok(format!(
            "the call does not fit its configured limits even keeping {bound} whole-context rows"
        ))
    }

    /// The call on `device` when its full context fits there, or that device's refusal.
    fn full_candidate(
        &mut self,
        shape: &CallShape<'_>,
        device: mahbot_rlx_runtime::Device,
        asked: device::Asked,
    ) -> Result<Candidate> {
        match self.fit_full(shape, device, asked)? {
            Some(selection) => Ok(Candidate::Fits(selection)),
            None => Ok(Candidate::Refused(self.refusal_at(
                shape,
                device,
                asked,
                shape.capacity,
            )?)),
        }
    }

    /// The call on `device` with its whole-context cache bounded to at most `cap` rows, or that
    /// device's refusal at the graph's floor.
    fn bounded_candidate(
        &mut self,
        shape: &CallShape<'_>,
        device: mahbot_rlx_runtime::Device,
        asked: device::Asked,
        cap: usize,
    ) -> Result<Candidate> {
        match self.fit_bounded(shape, device, asked, cap)? {
            Some(selection) => Ok(Candidate::Fits(selection)),
            None => {
                let floor = graphs::MIN_BOUND_ROWS.min(cap).max(1);
                Ok(Candidate::Refused(
                    self.refusal_at(shape, device, asked, floor)?,
                ))
            }
        }
    }

    /// Settle the automatic choice on the device that admitted the call and announce it.
    fn settle_choice(
        &mut self,
        device: mahbot_rlx_runtime::Device,
        gpu_available: bool,
        cpu_reason: &str,
    ) {
        match device {
            mahbot_rlx_runtime::Device::Gpu => device::settle_gpu_auto(),
            mahbot_rlx_runtime::Device::Cpu if gpu_available => self.settle_cpu_fit(cpu_reason),
            mahbot_rlx_runtime::Device::Cpu => device::settle_cpu_absent(),
        }
    }

    fn select_device(&mut self, shape: &CallShape<'_>, request: BoundRequest) -> Result<Selection> {
        let asked = device::asked().map_err(|message| anyhow!(message))?;
        let forced = match (asked, device::chosen_device()) {
            (device::Asked::Cpu, _) => Some(mahbot_rlx_runtime::Device::Cpu),
            (device::Asked::Gpu, _) => Some(mahbot_rlx_runtime::Device::Gpu),
            (device::Asked::Auto, Some(mahbot_rlx_runtime::Device::Cpu)) => {
                Some(mahbot_rlx_runtime::Device::Cpu)
            }
            (device::Asked::Auto, Some(mahbot_rlx_runtime::Device::Gpu)) if device::pinned() => {
                Some(mahbot_rlx_runtime::Device::Gpu)
            }
            _ => None,
        };
        if let Some(device) = forced {
            return match self.resolve_on(shape, device, asked, request)? {
                Candidate::Fits(selection) => Ok(selection),
                Candidate::Refused(reason) => Err(refused(reason)),
            };
        }
        let gpu_available = mahbot_rlx_wgpu::is_available();
        let devices = device_order(gpu_available);
        if let Some(cap) = match request {
            BoundRequest::Force(cap) if cap < shape.capacity => Some(cap),
            _ => None,
        } {
            let mut refusals = Vec::new();
            if let Some(selection) = self.try_devices(
                shape,
                asked,
                devices,
                gpu_available,
                FitAttempt::Bounded { cap, forced: true },
                &mut refusals,
            )? {
                return Ok(selection);
            }
            return Err(refused(no_device_refusal(&refusals, true)));
        }
        // A device is chosen on the full-cache figures: GPU if the context fits there, CPU if it
        // fits there. Bounding is the fallback only when neither holds the full cache.
        let mut full_refusals = Vec::new();
        if let Some(selection) = self.try_devices(
            shape,
            asked,
            devices,
            gpu_available,
            FitAttempt::Full,
            &mut full_refusals,
        )? {
            return Ok(selection);
        }
        if matches!(request, BoundRequest::Off) {
            return Err(refused(no_device_refusal(&full_refusals, false)));
        }
        let cap = shape.capacity.saturating_sub(1);
        let mut bounded_refusals = Vec::new();
        if let Some(selection) = self.try_devices(
            shape,
            asked,
            devices,
            gpu_available,
            FitAttempt::Bounded { cap, forced: false },
            &mut bounded_refusals,
        )? {
            return Ok(selection);
        }
        Err(refused(no_device_refusal(&bounded_refusals, true)))
    }

    /// Try one admission attempt on each device in order, settling the first that fits.
    fn try_devices(
        &mut self,
        shape: &CallShape<'_>,
        asked: device::Asked,
        devices: &[mahbot_rlx_runtime::Device],
        gpu_available: bool,
        attempt: FitAttempt,
        refusals: &mut Vec<(mahbot_rlx_runtime::Device, String)>,
    ) -> Result<Option<Selection>> {
        for &device in devices {
            let candidate = match attempt {
                FitAttempt::Full => self.full_candidate(shape, device, asked)?,
                FitAttempt::Bounded { cap, .. } => {
                    self.bounded_candidate(shape, device, asked, cap)?
                }
            };
            match candidate {
                Candidate::Fits(selection) => {
                    let reason = if device == mahbot_rlx_runtime::Device::Cpu && gpu_available {
                        match attempt {
                            FitAttempt::Full => {
                                let gpu = refusal_on(refusals, mahbot_rlx_runtime::Device::Gpu)
                                    .unwrap_or("the graphics device cannot hold it");
                                format!(
                                    "the call fits the processor; the graphics device cannot hold \
                                     it — {gpu}"
                                )
                            }
                            FitAttempt::Bounded { forced: true, .. } => {
                                "the call fits the processor at the forced cache bound".to_string()
                            }
                            FitAttempt::Bounded { .. } => {
                                let gpu = refusal_on(refusals, mahbot_rlx_runtime::Device::Gpu)
                                    .unwrap_or("the graphics device cannot hold it");
                                format!(
                                    "the call fits the processor bounded; the graphics device \
                                     cannot hold it — {gpu}"
                                )
                            }
                        }
                    } else {
                        String::new()
                    };
                    self.settle_choice(device, gpu_available, &reason);
                    return Ok(Some(selection));
                }
                Candidate::Refused(reason) => refusals.push((device, reason)),
            }
        }
        Ok(None)
    }

    /// Resolve a call on one device under the bound lever: full only when `off`, a bounded count
    /// when forced below the context, otherwise the full context when it fits and the largest
    /// fitting bound when it does not; a refusal is worded for this device.
    fn resolve_on(
        &mut self,
        shape: &CallShape<'_>,
        device: mahbot_rlx_runtime::Device,
        asked: device::Asked,
        request: BoundRequest,
    ) -> Result<Candidate> {
        match request {
            BoundRequest::Off => self.full_candidate(shape, device, asked),
            BoundRequest::Force(cap) if cap < shape.capacity => {
                self.bounded_candidate(shape, device, asked, cap)
            }
            _ => match self.full_candidate(shape, device, asked)? {
                Candidate::Fits(selection) => Ok(Candidate::Fits(selection)),
                Candidate::Refused(_) => {
                    self.bounded_candidate(shape, device, asked, shape.capacity.saturating_sub(1))
                }
            },
        }
    }

    /// Settle the processor for a call the graphics device cannot hold whole, clearing this
    /// generator's graphics graphs before the old graphics pools are released.
    fn settle_cpu_fit(&mut self, reason: &str) {
        if device::chosen_device() == Some(mahbot_rlx_runtime::Device::Gpu) {
            self.clear_graphs();
        }
        device::settle_cpu_for_fit(reason);
    }

    /// The processor's own note: without an 8-bit integer route every packed weight is unpacked to
    /// f32 for the multiply, which is a slow route rather than a broken one — and it is the normal
    /// state of a host that has no such route, so it is said once per process whenever that holds.
    fn note_route() {
        static NOTED: std::sync::Once = std::sync::Once::new();
        if device::of() != mahbot_rlx_runtime::Device::Cpu {
            return;
        }
        NOTED.call_once(|| {
            if !mahbot_rlx_cpu::routing::Q8_0_SINGLE_ROW_COMPILED {
                eprintln!(
                    "mahbot-inference: the processor has no 8-bit integer route on this host, so \
                     every packed weight is unpacked to f32 for the multiply — a slow route, not a \
                     broken one"
                );
            }
        });
    }
}

/// One admission attempt: the full context, or a bounded cache.
#[derive(Clone, Copy)]
enum FitAttempt {
    Full,
    Bounded { cap: usize, forced: bool },
}

/// The devices automatic choice may try, in preference order.
fn device_order(gpu_available: bool) -> &'static [mahbot_rlx_runtime::Device] {
    const GPU: [mahbot_rlx_runtime::Device; 2] = [
        mahbot_rlx_runtime::Device::Gpu,
        mahbot_rlx_runtime::Device::Cpu,
    ];
    const CPU: [mahbot_rlx_runtime::Device; 1] = [mahbot_rlx_runtime::Device::Cpu];
    if gpu_available { &GPU } else { &CPU }
}

fn refusal_on(
    refusals: &[(mahbot_rlx_runtime::Device, String)],
    device: mahbot_rlx_runtime::Device,
) -> Option<&str> {
    refusals
        .iter()
        .find_map(|(held, reason)| (*held == device).then_some(reason.as_str()))
}

/// The refusal wording for a call no available device admitted: both devices are named when both
/// were tried, and one device's own reason stands when only it was.
fn no_device_refusal(refusals: &[(mahbot_rlx_runtime::Device, String)], bounded: bool) -> String {
    if let [(_, only)] = refusals {
        return only.clone();
    }
    let lead = if bounded {
        "no device can serve this call, even bounded"
    } else {
        "no device can serve this call"
    };
    let named: Vec<String> = refusals
        .iter()
        .map(|(device, reason)| match device {
            mahbot_rlx_runtime::Device::Gpu => {
                format!("the graphics device refused it — {reason}")
            }
            mahbot_rlx_runtime::Device::Cpu => format!("the processor refused it — {reason}"),
        })
        .collect();
    format!("{lead}: {}", named.join("; "))
}

/// One wording for a call whose compiled device or cache differs from the one it was planned on.
fn settled_mismatch(
    planned_device: mahbot_rlx_runtime::Device,
    planned_cache: Cache,
    actual_device: mahbot_rlx_runtime::Device,
    actual_cache: Cache,
) -> anyhow::Error {
    anyhow!(
        "the generation call was planned for the {} cache on {} and compiled with the {} cache on \
         {}",
        planned_cache.text(),
        device::name(planned_device),
        actual_cache.text(),
        device::name(actual_device),
    )
}

/// One wording for the configured memory ceiling. A refusal caused by the generation budget alone
/// says so, because asking for fewer steps is then the lever that helps.
fn ceiling_refusal(
    need: u128,
    rows: usize,
    detail: &str,
    ceiling_mib: u64,
    budget: usize,
    budget_only: bool,
    bounded: Option<usize>,
) -> String {
    let lever = if budget_only {
        format!(
            "the {budget}-token generation budget alone pushes it over — ask for fewer generation \
             steps, shorten the prompt, or raise MAHBOT_MAX_RSS_MIB"
        )
    } else {
        "shorten the prompt, ask for fewer generation steps, or raise MAHBOT_MAX_RSS_MIB"
            .to_string()
    };
    let bounded = bounded
        .map(|b| format!(", even with the whole-context cache bounded to {b} rows"))
        .unwrap_or_default();
    format!(
        "the call needs {} at a {rows}-row prompt ({detail}){bounded}, over the {ceiling_mib} MiB \
         memory ceiling (MAHBOT_MAX_RSS_MIB={ceiling_mib}) — {lever}",
        report::human(need.min(u128::from(u64::MAX)) as u64),
    )
}

/// The f32 values of a chunk output, from the dtype the backend answered.
/// The contiguous `(chunk row offset, slot, rows)` runs a prompt chunk of `rows` rows at `start`
/// leaves in a resident plane: a windowed plane keeps the last rows its ring holds; a
/// whole-context plane keeps the rows the sink-plus-recent rule still holds after the chunk, with
/// the last position mapping to a slot winning.
fn chunk_runs(
    start: usize,
    rows: usize,
    capacity: usize,
    bound: usize,
    window: Option<usize>,
) -> Vec<(usize, usize, usize)> {
    if rows == 0 {
        return Vec::new();
    }
    match window {
        Some(w) => {
            let slots = graphs::ring_slots(capacity, Some(w));
            let keep = rows.min(slots);
            let first = rows - keep;
            let mut slot = (start + first) % slots;
            let mut runs = Vec::new();
            let mut done = 0;
            while done < keep {
                let take = (keep - done).min(slots - slot);
                runs.push((first + done, slot, take));
                done += take;
                slot = 0;
            }
            runs
        }
        None => {
            let retention = graphs::Retention::of(bound.min(capacity));
            let end = start.saturating_add(rows);
            let mut runs = Vec::new();
            if start < retention.sinks {
                let sink_end = end.min(retention.sinks);
                if sink_end > start {
                    runs.push((0, start, sink_end - start));
                }
            }
            let recent_start = start.max(retention.sinks);
            if retention.recent > 0 && end > recent_start {
                let available = end - recent_start;
                let keep = available.min(retention.recent);
                let first = end - keep;
                let mut slot = retention.slot(first);
                let mut done = 0;
                while done < keep {
                    let take = (keep - done).min(retention.bound - slot);
                    runs.push((first - start + done, slot, take));
                    done += take;
                    slot = retention.sinks;
                }
            }
            runs
        }
    }
}

/// One prompt chunk's side rows and the disposition rule's runs over them.
struct PlaneChunk<'a, T> {
    plane: usize,
    start: usize,
    rows: usize,
    capacity: usize,
    bound: usize,
    window: Option<usize>,
    row_len: usize,
    k: &'a [T],
    v: &'a [T],
}

fn write_plane_chunk<T>(
    chunk: &PlaneChunk<'_, T>,
    mut write: impl FnMut(usize, &[T], &[T]) -> Result<()>,
) -> Result<()> {
    for (offset, slot, take) in chunk_runs(
        chunk.start,
        chunk.rows,
        chunk.capacity,
        chunk.bound,
        chunk.window,
    ) {
        let from = offset * chunk.row_len;
        let to = from + take * chunk.row_len;
        if to > chunk.k.len() || to > chunk.v.len() {
            bail!(
                "a prompt chunk's {} rows are shorter than its {} rows",
                chunk.plane,
                chunk.rows
            );
        }
        write(slot, &chunk.k[from..to], &chunk.v[from..to])?;
    }
    Ok(())
}

fn write_plane_bytes_chunk(runner: &mut graphs::Runner, chunk: &PlaneChunk<'_, u8>) -> Result<()> {
    let (plane, row_bytes) = (chunk.plane, chunk.row_len);
    write_plane_chunk(chunk, |slot, k, v| {
        runner.write_lfm3_plane_bytes(plane, slot, row_bytes, k, v)
    })
}

fn write_plane_rows_chunk(
    runner: &mut graphs::Runner,
    form: PlaneForm,
    chunk: &PlaneChunk<'_, f32>,
) -> Result<()> {
    let plane = chunk.plane;
    write_plane_chunk(chunk, |slot, k, v| {
        runner.write_lfm3_plane_pair(form, plane, slot, k, v)
    })
}

#[cfg(test)]
mod tests {
    use super::{
        BoundRequest, Footprint, PART_ROWS, RetentionRule, chunk_runs, kv_bound_of, length_refused,
        prompt_part_of, prompt_tokens_of, split_prompt,
    };

    #[test]
    fn a_prompt_chunk_writes_the_rows_its_rule_still_holds() {
        assert_eq!(chunk_runs(0, 2, 8, 8, None), vec![(0, 0, 2)]);
        assert_eq!(chunk_runs(2, 5, 8, 8, None), vec![(0, 2, 2), (2, 4, 3)]);
        assert_eq!(chunk_runs(3, 2, 8, 8, Some(2)), vec![(0, 0, 2)]);
        assert_eq!(chunk_runs(5, 4, 8, 8, Some(2)), vec![(1, 0, 3)]);
        assert_eq!(
            chunk_runs(8, 4, 32, 10, None),
            vec![(0, 8, 2), (2, 5, 2)],
            "past the bound, only the latest positions per recent ring slot survive"
        );
        assert_eq!(
            chunk_runs(0, 12, 32, 10, None),
            vec![(0, 0, 5), (7, 7, 3), (10, 5, 2)],
            "a chunk longer than the cache keeps its sinks and the last recent rows"
        );
    }

    #[test]
    fn an_unreached_bound_is_not_announced_as_a_full_cache_with_a_bounded_rule() {
        let footprint = Footprint {
            capacity: 100,
            bound_rows: 50,
            kept_rows: 10,
            dropped_rows: 0,
            ..Footprint::default()
        };
        assert_eq!(footprint.rule(), RetentionRule::SinkRecent);
        assert!(!footprint.bounded());
        let line = footprint.cache_line();
        assert!(line.contains("bound 50 rows"), "{line}");
        assert!(!line.contains("cache full"), "{line}");
    }

    #[test]
    fn the_bound_lever_parses_off_auto_and_a_row_count() {
        assert_eq!(
            kv_bound_of(None).expect("the default"),
            BoundRequest::Budget
        );
        assert_eq!(
            kv_bound_of(Some("off".into())).expect("off"),
            BoundRequest::Off
        );
        assert_eq!(
            kv_bound_of(Some("auto".into())).expect("auto"),
            BoundRequest::Budget
        );
        assert_eq!(
            kv_bound_of(Some("4096".into())).expect("a row count"),
            BoundRequest::Force(4096)
        );
        assert!(kv_bound_of(Some("0".into())).is_err());
        assert!(kv_bound_of(Some("1".into())).is_err());
        assert!(kv_bound_of(Some("full".into())).is_err());
        assert!(kv_bound_of(Some("budget".into())).is_err());
        assert!(kv_bound_of(Some("many".into())).is_err());
    }

    #[test]
    fn the_prompt_part_lever_defaults_to_the_fixed_split_and_refuses_bad_values() {
        assert_eq!(prompt_part_of(None).expect("the fixed part"), PART_ROWS);
        assert_eq!(prompt_part_of(Some("128".into())).expect("a part"), 128);
        assert!(prompt_part_of(Some("0".into())).is_err());
        assert!(prompt_part_of(Some("many".into())).is_err());
        assert_eq!(split_prompt(551, 256).expect("a split"), vec![256, 256, 39]);
        assert_eq!(split_prompt(512, 256).expect("a split"), vec![256, 256]);
        assert_eq!(split_prompt(18, 256).expect("a split"), vec![18]);
        assert_eq!(split_prompt(0, 256).expect("a split"), Vec::<usize>::new());
        assert_eq!(split_prompt(1, 1).expect("a split"), vec![1]);
        assert!(split_prompt(1, 0).is_err());
    }

    #[test]
    fn the_prompt_length_lever_takes_a_positive_count() {
        assert_eq!(prompt_tokens_of(None).expect("no lever"), None);
        assert_eq!(
            prompt_tokens_of(Some("1000".into())).expect("a count"),
            Some(1000)
        );
        assert!(prompt_tokens_of(Some("0".into())).is_err());
        assert!(prompt_tokens_of(Some("many".into())).is_err());
    }

    #[test]
    fn only_a_typed_capacity_refusal_is_a_length_refusal() {
        let capacity = anyhow::Error::new(mahbot_rlx_runtime::CapacityRefusal::new(
            "the graph is too large",
        ));
        assert!(length_refused(&capacity));
        assert!(!length_refused(&anyhow::anyhow!("the build failed")));
    }
}
