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
//! planes, on the state the runtime feeds back into itself. A call whose planned figures pass the
//! configured memory ceiling or the graphics device's single-buffer limit is refused before any
//! graph is compiled, naming the limit and what to change.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::sync::Arc;

use anyhow::{Context as _, Result, anyhow, bail};
use mahbot_rlx_ir::DType;

use crate::device::{self, Cache};
use crate::graphs::{self, Compiled, Lfm3Plan, Lfm3Sides, PlaneForm};
use crate::host;
use crate::loader::{Lfm3Config, Model};
use crate::report::{self, Stopwatch};
use crate::synth;
use crate::tokenizer::{Decoder, Encoder};

/// The fixed prompt-part size in tokens: machine-independent, so the same prompt takes the same
/// split on every machine. The machine decides only how long a prompt is served at all.
pub const PART_ROWS: usize = 256;

/// `MAHBOT_PROMPT_PART` overrides the fixed part size. Naming it selects an A/B arm for how the
/// prompt is split, so the take writes no record.
const PROMPT_PART: &str = "MAHBOT_PROMPT_PART";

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
    /// Parts the prompt was split into.
    pub chunks: usize,
    /// The fixed part size the split used, in tokens.
    pub part_rows: usize,
    /// The context capacity the call reaches: prompt rows plus decoded steps.
    pub capacity: usize,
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
}

/// What a call needs before anything is opened: text that carries a token, and a bound that asks for
/// one.
pub fn check_request(text: &str, max_new: usize) -> Result<()> {
    if text.trim().is_empty() {
        bail!("the text is empty: a call needs at least one token to answer");
    }
    if max_new == 0 {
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
    Fits(Cache, Cache),
    Refused(String),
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
    prompt: BTreeMap<(usize, usize), Compiled>,
    step: Option<(usize, Compiled)>,
    head: Option<Compiled>,
    /// The device and cache representation the cached graphs were built for; a change clears them
    /// rather than mixing graphs from two devices or cache forms.
    graph_key: Option<(mahbot_rlx_runtime::Device, Cache, Cache)>,
    last_forecast: Option<(
        (
            usize,
            usize,
            usize,
            Cache,
            Cache,
            mahbot_rlx_runtime::Device,
        ),
        Figures,
    )>,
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
        })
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

    fn run(&mut self, text: &str, steps: usize, mode: Mode, stop_at_end: bool) -> Result<Answer> {
        check_request(text, steps)?;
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
        let prompt = self.prompt(text);
        let rows = prompt.len();
        let context = self.context();
        if rows >= context {
            return Err(refused(context_limit_text(rows, context)));
        }
        let budget = steps.min(context - rows);
        let reduced_to_fit = steps > context - rows;
        let capacity = rows + budget;
        let part = prompt_part_resolved()?;
        let chunks = split_prompt(rows, part)?;
        let plan = Lfm3Plan::of(&self.cfg)?;
        let chunk_plan = Lfm3Plan::of_chunk(&self.cfg)?;
        let (mut device, planned_prompt_cache, planned_step_cache) =
            self.select_device(rows, capacity, &chunks, part, &plan)?;
        let mut prompt_cache = planned_prompt_cache;
        let mut step_cache = planned_step_cache;
        device::with_fallback_allowed(|| {
            self.build(&chunks, capacity, device, prompt_cache, step_cache)
        })?;
        // The graphs compiled inside `build`, so the device and its cache representation are
        // settled now. A non-capacity graphics compile failure may have switched the device under
        // automatic choice; discard every graph, admit the call again on the settled device, and
        // rebuild the whole set there.
        let mut settled = device::chosen_device().unwrap_or(device);
        if settled != device {
            // Only an automatic choice can switch devices mid-build, so the settled processor's
            // cache and figures are re-derived and admitted before its graph set is compiled.
            self.clear_graphs();
            let asked = device::asked().map_err(|message| anyhow!(message))?;
            device = settled;
            let (planned_prompt, planned_step) =
                match self.candidate(device, asked, rows, capacity, part, &chunks, &plan)? {
                    Candidate::Fits(prompt, step) => (prompt, step),
                    Candidate::Refused(reason) => return Err(refused(reason)),
                };
            prompt_cache = planned_prompt;
            step_cache = planned_step;
            self.build(&chunks, capacity, device, prompt_cache, step_cache)?;
            settled = device::chosen_device().unwrap_or(device);
        }
        let cache = device::cache()?;
        if settled != device || cache != step_cache {
            self.clear_graphs();
            bail!("{}", settled_mismatch(device, step_cache, settled, cache));
        }
        let prompt_plane = PlaneForm::of(prompt_cache, plan.hkv, self.cfg.head_dim);
        let step_plane = PlaneForm::of(cache, plan.hkv, self.cfg.head_dim);
        let mut chunk_graphs: BTreeMap<usize, Compiled> = BTreeMap::new();
        for size in chunks.iter().copied().collect::<BTreeSet<_>>() {
            let graph = self
                .prompt
                .remove(&(size, capacity))
                .ok_or_else(|| anyhow!("the prompt chunk graph for {size} rows is missing"))?;
            chunk_graphs.insert(size, graph);
        }
        let mut step = self
            .step
            .take()
            .ok_or_else(|| anyhow!("the step graph is missing after the build"))?
            .1;
        let mut head = self
            .head
            .take()
            .ok_or_else(|| anyhow!("the head graph is missing after the build"))?;
        let figures = {
            let settled = device::chosen_device().unwrap_or_else(device::of);
            let (_, weights_in_arena) = weight_policy(settled);
            let prompt_figures: Vec<GraphFigure> = chunk_graphs
                .values()
                .map(|graph| GraphFigure::compiled(graph, weights_in_arena))
                .collect();
            self.call_figures(
                &chunks,
                capacity,
                prompt_cache,
                cache,
                settled,
                &plan,
                &prompt_figures,
                GraphFigure::compiled(&step, weights_in_arena),
                GraphFigure::compiled(&head, weights_in_arena),
            )
        };
        let footprint = Footprint {
            prompt_rows: rows,
            chunks: chunks.len(),
            part_rows: part,
            capacity,
            weights: figures.weights,
            state: figures.state,
            prompt_graph: figures.prompt_graph,
            step_graph: figures.step_graph,
            head_graph: figures.head_graph,
            graph_work: figures.graph_work,
            attention_scratch: figures.attention_scratch,
            prompt_host: figures.prompt_host,
        };
        // A call that fails puts its graphs back: the next call must not pay for them again.
        let answer = (|| -> Result<Answer> {
            let prompt_clock = Stopwatch::start();
            for graph in chunk_graphs.values_mut() {
                graph.runner.zero_lfm3_states(&chunk_plan)?;
                graph
                    .runner
                    .zero_lfm3_planes(&chunk_plan, capacity, prompt_plane)?;
            }
            step.runner.zero_lfm3_planes(&plan, capacity, step_plane)?;
            let sides_len = chunk_plan.side_outputs.len();
            let read_indices: Vec<usize> = (1..=sides_len + 1).collect();
            let mut prompt_logits: Option<Vec<f32>> = None;
            let mut pos = 0usize;
            for (index, &chunk_rows) in chunks.iter().enumerate() {
                let ids = &prompt[pos..pos + chunk_rows];
                let embedded = self.embed(ids)?;
                let (cos_full, sin_full) = self.rotation_rows(pos, chunk_rows, false);
                let (cos_swa, sin_swa) = self.rotation_rows(pos, chunk_rows, true);
                let inputs = vec![
                    ("x".to_string(), embedded),
                    ("cos_full".to_string(), cos_full),
                    ("sin_full".to_string(), sin_full),
                    ("cos_swa".to_string(), cos_swa),
                    ("sin_swa".to_string(), sin_swa),
                    (
                        "mask_global".to_string(),
                        graphs::lfm3_chunk_mask(pos, chunk_rows, capacity, None),
                    ),
                    (
                        "mask_window".to_string(),
                        graphs::lfm3_chunk_mask(pos, chunk_rows, capacity, Some(self.cfg.window)),
                    ),
                ];
                let outs = chunk_graphs
                    .get_mut(&chunk_rows)
                    .expect("a graph was built for every chunk size")
                    .runner
                    .run_read_bytes(&inputs, &read_indices);
                let side = |at: usize| -> Result<(Vec<u8>, DType)> {
                    let slot = at
                        .checked_sub(1)
                        .ok_or_else(|| anyhow!("the chunk output {at} has no requested slot"))?;
                    outs.get(slot)
                        .and_then(Option::as_ref)
                        .cloned()
                        .ok_or_else(|| anyhow!("the prompt chunk answered no output {at}"))
                };
                for sides in &chunk_plan.layers {
                    match *sides {
                        Lfm3Sides::Attention {
                            k,
                            v,
                            plane,
                            window,
                            ..
                        } => {
                            let (kb, kd) = side(k)?;
                            let (vb, vd) = side(v)?;
                            // Every prompt chunk graph receives the chunk's rows and state, not only
                            // the graph that just ran: a smaller remainder chunk has its own graph,
                            // and it must already hold every earlier row when its turn comes. The
                            // same write also primes the step graph's resident copy.
                            if prompt_plane.pack.is_some() {
                                if kd != DType::U8 || vd != DType::U8 {
                                    bail!(
                                        "the prompt chunk's keys and values are {kd:?} and {vd:?}, \
                                         not the packed bytes its planes hold"
                                    );
                                }
                                for graph in chunk_graphs.values_mut() {
                                    write_plane_bytes_chunk(
                                        &mut graph.runner,
                                        plane,
                                        pos,
                                        chunk_rows,
                                        capacity,
                                        window,
                                        prompt_plane.row_elems,
                                        &kb,
                                        &vb,
                                    )?;
                                }
                                write_plane_bytes_chunk(
                                    &mut step.runner,
                                    plane,
                                    pos,
                                    chunk_rows,
                                    capacity,
                                    window,
                                    prompt_plane.row_elems,
                                    &kb,
                                    &vb,
                                )?;
                            } else {
                                let kf = decode_f32(&kb, kd)?;
                                let vf = decode_f32(&vb, vd)?;
                                for graph in chunk_graphs.values_mut() {
                                    write_plane_rows_chunk(
                                        &mut graph.runner,
                                        prompt_plane,
                                        plane,
                                        pos,
                                        chunk_rows,
                                        capacity,
                                        window,
                                        plan.hkv,
                                        &kf,
                                        &vf,
                                    )?;
                                }
                                write_plane_rows_chunk(
                                    &mut step.runner,
                                    step_plane,
                                    plane,
                                    pos,
                                    chunk_rows,
                                    capacity,
                                    window,
                                    plan.hkv,
                                    &kf,
                                    &vf,
                                )?;
                            }
                        }
                        Lfm3Sides::ShortConv { state, block } => {
                            let (sb, sd) = side(state)?;
                            let values = decode_f32(&sb, sd)?;
                            for graph in chunk_graphs.values_mut() {
                                graph.runner.write_lfm3_state_values(
                                    &chunk_plan,
                                    block,
                                    &values,
                                )?;
                            }
                            step.runner.write_lfm3_state_values(&plan, block, &values)?;
                        }
                    }
                }
                if index + 1 == chunks.len() {
                    let (lb, ld) = side(sides_len + 1)?;
                    let last = decode_f32(&lb, ld)?;
                    if last.len() != self.cfg.d {
                        bail!(
                            "the prompt's last row is {} values, not {}",
                            last.len(),
                            self.cfg.d
                        );
                    }
                    let out = head.run(&[("x".to_string(), last)]);
                    prompt_logits = Some(
                        out.into_iter()
                            .next()
                            .ok_or_else(|| anyhow!("the head answered no logits"))?,
                    );
                }
                pos += chunk_rows;
            }
            let prompt_logits =
                prompt_logits.ok_or_else(|| anyhow!("the prompt chunks answered no last row"))?;
            // The repetition penalty reads everything the call has seen, the prompt included.
            let mut history = prompt;
            let (mut next, mut margin) = pick.next(&prompt_logits, &history, 0);
            let mut margins: Vec<f32> = Vec::with_capacity(budget);
            step.runner.register_lfm3_feeds(&plan, capacity)?;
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
                let (cos_full, sin_full) = self.rotation(written, false);
                let (cos_swa, sin_swa) = self.rotation(written, true);
                let inputs = vec![
                    ("x".to_string(), self.embed(&[next])?),
                    ("cos_full".to_string(), cos_full),
                    ("sin_full".to_string(), sin_full),
                    ("cos_swa".to_string(), cos_swa),
                    ("sin_swa".to_string(), sin_swa),
                    (
                        "mask_global".to_string(),
                        graphs::lfm3_step_mask(written, capacity, None),
                    ),
                    (
                        "mask_window".to_string(),
                        graphs::lfm3_step_mask(written, capacity, Some(self.cfg.window)),
                    ),
                ];
                let out = step
                    .runner
                    .run_resident_planes(&inputs, written, step_plane.row_elems, &[1])
                    .ok_or_else(|| anyhow!("the resident planes refused step {written}"))?;
                if plan.blocks > 0 && !step.runner.feed_state() {
                    bail!("the state blocks refused the move at step {written}");
                }
                generated.push(next);
                margins.push(margin);
                history.push(next);
                written += 1;
                let logits = out.into_iter().next().expect("one output was read");
                (next, margin) = pick.next(&logits, &history, generated.len());
            }
            let decode_ms = decode_clock.ms();
            let phases = Phases {
                prompt_ms,
                decode_ms,
                steps: generated.len(),
            };
            let text = self.decoder.decode(&generated);
            Ok(Answer {
                tokens: generated,
                text,
                at_bound,
                reduced_to_fit,
                margins,
                phases,
                footprint,
            })
        })();
        for (rows, graph) in chunk_graphs {
            self.prompt.insert((rows, capacity), graph);
        }
        self.step = Some((capacity, step));
        self.head = Some(head);
        answer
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
        prompt_cache: Cache,
        step_cache: Cache,
    ) -> Result<(
        BTreeMap<(usize, usize), Compiled>,
        Option<Compiled>,
        Option<Compiled>,
    )> {
        let wanted: BTreeSet<usize> = chunks.iter().copied().collect();
        let mut prompt = BTreeMap::new();
        for rows in wanted {
            if !self.prompt.contains_key(&(rows, capacity)) {
                let compiled =
                    crate::report::compiled(&format!("lfm3-prompt-{rows}-{capacity}"), || {
                        graphs::lfm3_prompt_chunk(
                            Arc::clone(&self.model),
                            rows,
                            capacity,
                            prompt_cache,
                        )
                    })?;
                prompt.insert((rows, capacity), compiled);
            }
        }
        let step = if matches!(&self.step, Some((held, _)) if *held == capacity) {
            None
        } else {
            Some(crate::report::compiled(
                &format!("lfm3-step-{capacity}"),
                || graphs::lfm3_step_with(Arc::clone(&self.model), capacity, step_cache),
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
        device: mahbot_rlx_runtime::Device,
        prompt_cache: Cache,
        step_cache: Cache,
    ) -> Result<()> {
        let key = (device, prompt_cache, step_cache);
        if self.graph_key != Some(key) {
            self.clear_graphs();
        }
        let wanted: BTreeSet<usize> = chunks.iter().copied().collect();
        // Drop graphs the new call cannot reuse before compiling, so a reused generator never
        // holds both the old capacity set and the new one.
        self.prompt
            .retain(|&(rows, held), _| held == capacity && wanted.contains(&rows));
        if self
            .step
            .as_ref()
            .is_some_and(|(held, _)| *held != capacity)
        {
            self.step = None;
        }
        match self.compile_missing(chunks, capacity, prompt_cache, step_cache) {
            Ok((prompt, step, head)) => {
                self.prompt.extend(prompt);
                if let Some(step) = step {
                    self.step = Some((capacity, step));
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

    /// The planned figures for this call on `device`, reused when the same call shape is asked
    /// again. The graphs built here are only planned, never compiled or run.
    fn forecast_for(
        &mut self,
        rows: usize,
        capacity: usize,
        part: usize,
        chunks: &[usize],
        prompt_cache: Cache,
        step_cache: Cache,
        device: mahbot_rlx_runtime::Device,
        plan: &Lfm3Plan,
    ) -> Result<Figures> {
        let key = (rows, capacity, part, prompt_cache, step_cache, device);
        if let Some((held, forecast)) = &self.last_forecast
            && *held == key
        {
            return Ok(*forecast);
        }
        let computed = device::catch_quiet(|| {
            self.compute_forecast(capacity, chunks, prompt_cache, step_cache, device, plan)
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
                    "the call's planned figures could not be computed at a {rows}-row prompt: \
                     {message} — this is a planning fault, not a capacity refusal"
                ));
            }
        };
        self.last_forecast = Some((key, forecast));
        Ok(forecast)
    }

    /// The one memory decomposition a call uses: the reported footprint and the admission forecast
    /// both feed their graph arenas, weight bytes and largest tensors here, so state, chunk copies,
    /// attention scratch, host prompt work and graph work cannot drift between them.
    #[allow(clippy::too_many_arguments)]
    fn call_figures(
        &self,
        chunks: &[usize],
        capacity: usize,
        prompt_cache: Cache,
        step_cache: Cache,
        device: mahbot_rlx_runtime::Device,
        plan: &Lfm3Plan,
        prompt_graphs: &[GraphFigure],
        step_graph: GraphFigure,
        head_graph: GraphFigure,
    ) -> Figures {
        let prompt_plane = PlaneForm::of(prompt_cache, plan.hkv, self.cfg.head_dim);
        let step_plane = PlaneForm::of(step_cache, plan.hkv, self.cfg.head_dim);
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
        let state = plan
            .state_bytes(capacity, prompt_plane)
            .saturating_mul(prompt_graphs.len() as u64)
            .saturating_add(plan.state_bytes(capacity, step_plane));
        let max_chunk = chunks.iter().copied().max().unwrap_or(0);
        let attention_scratch = match device {
            mahbot_rlx_runtime::Device::Cpu => plan
                .cpu_attention_scratch(&self.cfg, max_chunk, capacity, true)
                .max(plan.cpu_attention_scratch(&self.cfg, 1, capacity, false)),
            mahbot_rlx_runtime::Device::Gpu => 0,
        };
        let max_graph_arena = prompt_graphs
            .iter()
            .map(|g| g.activation)
            .chain([step_graph.activation, head_graph.activation])
            .max()
            .unwrap_or(0);
        Figures {
            weights,
            state,
            prompt_graph,
            step_graph: step_graph.arena,
            head_graph: head_graph.arena,
            graph_work: activation.saturating_sub(state),
            attention_scratch,
            prompt_host: plan.host_prompt_bytes(&self.cfg, max_chunk, capacity, prompt_plane),
            max_graph_arena,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_forecast(
        &self,
        capacity: usize,
        chunks: &[usize],
        prompt_cache: Cache,
        step_cache: Cache,
        device: mahbot_rlx_runtime::Device,
        plan: &Lfm3Plan,
    ) -> Result<Figures> {
        let unique: BTreeSet<usize> = chunks.iter().copied().collect();
        let mut prompt_graphs = Vec::with_capacity(unique.len());
        for size in &unique {
            let built =
                graphs::lfm3_prompt_chunk(Arc::clone(&self.model), *size, capacity, prompt_cache)?;
            let graph = built.into_graph()?;
            let weights = graphs::built_weights_bytes(&graph);
            let arena = mahbot_rlx_runtime::planned_graph_bytes(graph, device);
            prompt_graphs.push(GraphFigure::planned(arena, weights));
        }
        let built = graphs::lfm3_step_with(Arc::clone(&self.model), capacity, step_cache)?;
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
            chunks,
            capacity,
            prompt_cache,
            step_cache,
            device,
            plan,
            &prompt_graphs,
            step_graph,
            head_graph,
        ))
    }

    /// The call is refused when its own planned figures pass the configured memory ceiling or the
    /// graphics device's single-buffer limit; the refusal names the limit hit and what to change.
    #[allow(clippy::too_many_arguments)]
    fn limit_refusal(
        &mut self,
        device: mahbot_rlx_runtime::Device,
        asked: device::Asked,
        forecast: &Figures,
        rows: usize,
        capacity: usize,
        part: usize,
        chunks: &[usize],
        plan: &Lfm3Plan,
    ) -> Result<Option<String>> {
        let mut reasons: Vec<String> = Vec::new();
        if device == mahbot_rlx_runtime::Device::Gpu
            && let Some(limit) = mahbot_rlx_runtime::device_binding_limit(device)
        {
            let need = forecast.max_graph_arena;
            if need > limit {
                reasons.push(format!(
                    "the call's largest graph needs {} of device buffer at a {rows}-row prompt, past \
                     the graphics device's {} single-buffer limit — shorten the prompt, ask for \
                     fewer generation steps, lower {PROMPT_PART} (currently {part}), or run on the \
                     processor with MAHBOT_DEVICE=cpu",
                    report::human(need),
                    report::human(limit),
                ));
            }
        }
        let ceiling_mib = crate::guard::max_rss_mib()?;
        let ceiling = u128::from(ceiling_mib) * 1024 * 1024;
        let reserve = RUNTIME_RESERVE_BYTES;
        let total = forecast.total(reserve);
        if total > ceiling {
            let budget = capacity.saturating_sub(rows);
            let budget_only = if budget > 0 {
                let step_cache = device::cache_for(device, asked)?;
                let prompt_cache = prompt_form(step_cache);
                let base = self.forecast_for(
                    rows,
                    rows,
                    part,
                    chunks,
                    prompt_cache,
                    step_cache,
                    device,
                    plan,
                )?;
                base.total(reserve) <= ceiling
            } else {
                false
            };
            let detail = forecast.detail(reserve);
            reasons.push(ceiling_refusal(
                total,
                rows,
                &detail,
                ceiling_mib,
                budget,
                budget_only,
            ));
        }
        Ok((!reasons.is_empty()).then(|| reasons.join("; ")))
    }

    fn evaluate_device(
        &mut self,
        device: mahbot_rlx_runtime::Device,
        asked: device::Asked,
        rows: usize,
        capacity: usize,
        part: usize,
        chunks: &[usize],
        plan: &Lfm3Plan,
    ) -> Result<(Cache, Cache, Figures)> {
        let step_cache = device::cache_for(device, asked)?;
        let prompt_cache = prompt_form(step_cache);
        let forecast = self.forecast_for(
            rows,
            capacity,
            part,
            chunks,
            prompt_cache,
            step_cache,
            device,
            plan,
        )?;
        Ok((prompt_cache, step_cache, forecast))
    }

    fn select_device(
        &mut self,
        rows: usize,
        capacity: usize,
        chunks: &[usize],
        part: usize,
        plan: &Lfm3Plan,
    ) -> Result<(mahbot_rlx_runtime::Device, Cache, Cache)> {
        let asked = device::asked().map_err(|message| anyhow!(message))?;
        match (asked, device::chosen_device()) {
            (device::Asked::Cpu, _) => match self.candidate(
                mahbot_rlx_runtime::Device::Cpu,
                asked,
                rows,
                capacity,
                part,
                chunks,
                plan,
            )? {
                Candidate::Fits(pc, sc) => Ok((mahbot_rlx_runtime::Device::Cpu, pc, sc)),
                Candidate::Refused(reason) => Err(refused(reason)),
            },
            (device::Asked::Gpu, _) => match self.candidate(
                mahbot_rlx_runtime::Device::Gpu,
                asked,
                rows,
                capacity,
                part,
                chunks,
                plan,
            )? {
                Candidate::Fits(pc, sc) => Ok((mahbot_rlx_runtime::Device::Gpu, pc, sc)),
                Candidate::Refused(reason) => Err(refused(reason)),
            },
            (device::Asked::Auto, Some(device)) => {
                match self.candidate(device, asked, rows, capacity, part, chunks, plan)? {
                    Candidate::Fits(pc, sc) => Ok((device, pc, sc)),
                    Candidate::Refused(reason) => Err(refused(reason)),
                }
            }
            (device::Asked::Auto, None) => {
                if mahbot_rlx_wgpu::is_available() {
                    match self.candidate(
                        mahbot_rlx_runtime::Device::Gpu,
                        asked,
                        rows,
                        capacity,
                        part,
                        chunks,
                        plan,
                    )? {
                        Candidate::Fits(pc, sc) => {
                            device::settle_gpu_auto();
                            Ok((mahbot_rlx_runtime::Device::Gpu, pc, sc))
                        }
                        Candidate::Refused(gpu_refusal) => {
                            match self.candidate(
                                mahbot_rlx_runtime::Device::Cpu,
                                asked,
                                rows,
                                capacity,
                                part,
                                chunks,
                                plan,
                            )? {
                                Candidate::Fits(pc, sc) => {
                                    let reason = format!(
                                        "the call fits the processor; the graphics device cannot \
                                         hold it — {gpu_refusal}"
                                    );
                                    device::settle_cpu_for_fit(&reason);
                                    Ok((mahbot_rlx_runtime::Device::Cpu, pc, sc))
                                }
                                Candidate::Refused(cpu_refusal) => Err(refused(format!(
                                    "no device can serve this call: the graphics device refused \
                                     it — {gpu_refusal}; the processor refused it — {cpu_refusal}"
                                ))),
                            }
                        }
                    }
                } else {
                    match self.candidate(
                        mahbot_rlx_runtime::Device::Cpu,
                        asked,
                        rows,
                        capacity,
                        part,
                        chunks,
                        plan,
                    )? {
                        Candidate::Fits(pc, sc) => {
                            device::settle_cpu_absent();
                            Ok((mahbot_rlx_runtime::Device::Cpu, pc, sc))
                        }
                        Candidate::Refused(reason) => Err(refused(reason)),
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn candidate(
        &mut self,
        device: mahbot_rlx_runtime::Device,
        asked: device::Asked,
        rows: usize,
        capacity: usize,
        part: usize,
        chunks: &[usize],
        plan: &Lfm3Plan,
    ) -> Result<Candidate> {
        let (pc, sc, figures) =
            self.evaluate_device(device, asked, rows, capacity, part, chunks, plan)?;
        Ok(
            match self.limit_refusal(device, asked, &figures, rows, capacity, part, chunks, plan)? {
                Some(reason) => Candidate::Refused(reason),
                None => Candidate::Fits(pc, sc),
            },
        )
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
    format!(
        "the call needs {} at a {rows}-row prompt ({detail}), over the {ceiling_mib} MiB memory \
         ceiling (MAHBOT_MAX_RSS_MIB={ceiling_mib}) — {lever}",
        report::human(need.min(u128::from(u64::MAX)) as u64),
    )
}

/// The f32 values of a chunk output, from the dtype the backend answered.
fn decode_f32(bytes: &[u8], dtype: DType) -> Result<Vec<f32>> {
    match dtype {
        DType::F32 => {
            if !bytes.len().is_multiple_of(4) {
                bail!("a f32 output of {} bytes is not whole values", bytes.len());
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        other => bail!("the prompt chunk answered {other:?}, not f32 values"),
    }
}

/// The slot range one chunk occupies in a plane at `start`, for a ring when `window` is set: only
/// the last `slots` rows of a chunk can remain in a ring.
fn ring_parts(
    start: usize,
    rows: usize,
    capacity: usize,
    window: Option<usize>,
) -> (usize, usize, usize, usize) {
    match window {
        None => (0, rows, start, capacity),
        Some(w) => {
            let slots = graphs::ring_slots(capacity, Some(w));
            let keep = rows.min(slots);
            let first = rows - keep;
            (first, keep, (start + first) % slots, slots)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_plane_bytes_chunk(
    runner: &mut graphs::Runner,
    plane: usize,
    start: usize,
    rows: usize,
    capacity: usize,
    window: Option<usize>,
    row_bytes: usize,
    k: &[u8],
    v: &[u8],
) -> Result<()> {
    let (first, keep, mut slot, slots) = ring_parts(start, rows, capacity, window);
    let mut done = 0usize;
    while done < keep {
        let take = (keep - done).min(slots - slot);
        let from = (first + done) * row_bytes;
        let to = from + take * row_bytes;
        if to > k.len() || to > v.len() {
            bail!("a prompt chunk's packed {plane} rows are shorter than its {rows} rows");
        }
        runner.write_lfm3_plane_bytes(plane, slot, row_bytes, &k[from..to], &v[from..to])?;
        done += take;
        slot = 0;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_plane_rows_chunk(
    runner: &mut graphs::Runner,
    form: PlaneForm,
    plane: usize,
    start: usize,
    rows: usize,
    capacity: usize,
    window: Option<usize>,
    row_elems: usize,
    k: &[f32],
    v: &[f32],
) -> Result<()> {
    let (first, keep, mut slot, slots) = ring_parts(start, rows, capacity, window);
    let mut done = 0usize;
    while done < keep {
        let take = (keep - done).min(slots - slot);
        let from = (first + done) * row_elems;
        let to = from + take * row_elems;
        if to > k.len() || to > v.len() {
            bail!("a prompt chunk's {plane} rows are shorter than its {rows} rows");
        }
        runner.write_lfm3_plane_pair(form, plane, slot, &k[from..to], &v[from..to])?;
        done += take;
        slot = 0;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        PART_ROWS, length_refused, prompt_part_of, prompt_tokens_of, ring_parts, split_prompt,
    };

    #[test]
    fn a_ring_chunk_writes_the_last_rows_its_slots_hold() {
        assert_eq!(ring_parts(0, 2, 8, None), (0, 2, 0, 8));
        assert_eq!(ring_parts(3, 2, 8, Some(2)), (0, 2, 0, 3));
        assert_eq!(ring_parts(5, 4, 8, Some(2)), (1, 3, 0, 3));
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
