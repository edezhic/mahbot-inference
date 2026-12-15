// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! One call: text in, text out, under the context bound the cache holds.
//!
//! The prompt is one fixed arrangement — the file's beginning marker, one user turn holding the
//! text, and the assistant prefix with the thinking opener — written here, with each marker's id
//! looked up in the file's vocabulary by the exact bytes.
//!
//! The prefill pass carries the whole prompt and leaves every layer's keys, values and convolution
//! state behind; each decode step then runs one row against those, on the resident planes the
//! runtime feeds back into itself.

use std::ffi::OsString;
use std::sync::Arc;

use anyhow::{Context as _, Result, anyhow, bail};

use crate::device;
use crate::graphs::{self, Compiled, Lfm3Plan, Lfm3Sides, PlaneForm};
use crate::host;
use crate::loader::{Lfm3Config, Model};
use crate::report::Stopwatch;
use crate::synth;
use crate::tokenizer::{Decoder, Encoder};

/// The prompt and the generation together: what the cache holds, and the whole of this version.
pub const CONTEXT: usize = 4096;

/// One call's warm-phase split: the pass over the prompt — its inputs prepared and the resident
/// planes seeded — then the decoded steps with their own per-step host work. Times are milliseconds;
/// the per-token figure comes from the decoded steps alone.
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
/// not add up to the stand row's footprint: the resident planes live inside the step graph's arena,
/// and on the processor a graph's arena also holds its weight slots. Each is named so a take at one
/// prompt length can be read beside another.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Footprint {
    /// Tokens in the prompt arrangement, markers included.
    pub prompt_rows: usize,
    /// The context capacity the call reaches: prompt rows plus decoded steps.
    pub capacity: usize,
    /// Model weight bytes bound to the graphs, once (both graphs share one scope). Synthetic
    /// parameters the build generated — a prompt's RoPE tables — are not weights and are excluded.
    pub weights: u64,
    /// The resident key/value planes and short-convolution state blocks at this capacity, in the
    /// plane form's own representation.
    pub state: u64,
    /// The prompt graph's arena bytes as the backend reports them.
    pub prompt_graph: u64,
    /// The step graph's arena bytes as the backend reports them.
    pub step_graph: u64,
    /// Host-side prompt work at this length: the prompt's embeddings, the keys and values read back
    /// from the prompt pass, and the seeding vectors copied from them — two copies of the keys and
    /// values are live together.
    pub prompt_host: u64,
}

/// `MAHBOT_PROMPT_TOKENS` asks for a prompt length in tokens. Naming any length selects an A/B arm
/// — a different prompt answers different tokens — so the take writes no record.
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

pub struct Generator {
    model: Arc<Model>,
    cfg: Lfm3Config,
    encoder: Encoder,
    decoder: Decoder,
    begin: usize,
    turn: usize,
    think: usize,
    end: usize,
    prefill: Option<(usize, Compiled)>,
    step: Option<(usize, Compiled)>,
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
            prefill: None,
            step: None,
        })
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
        if rows >= CONTEXT {
            bail!(
                "the prompt is {rows} tokens, past the {CONTEXT}-token context that covers the \
                 prompt and the generation together"
            );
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
        if prompt.len() + 1 > CONTEXT {
            bail!(
                "the prompt is {} tokens, past the {CONTEXT}-token context that covers the prompt \
                 and the generation together",
                prompt.len()
            );
        }
        let rows = prompt.len();
        let budget = steps.min(CONTEXT - rows);
        let capacity = rows + budget;
        let plan = Lfm3Plan::of(&self.cfg)?;
        self.build(rows, capacity)?;
        let (_, mut prefill) = self.prefill.take().expect("just built");
        let (_, mut step) = self.step.take().expect("just built");
        // The prompt pass compiled inside `build`, so the device is settled and the form read here
        // is the one the step graph was built with.
        let form = PlaneForm::of(device::cache()?, plan.hkv, self.cfg.head_dim);
        let footprint = Footprint {
            prompt_rows: rows,
            capacity,
            // Both graphs are built over the same model under one sharing scope, so they declare
            // the same model weights; the larger keeps the figure from under-reporting if a graph
            // variant ever carries more.
            weights: prefill.weights_bytes().max(step.weights_bytes()),
            state: plan.state_bytes(capacity, form),
            prompt_graph: prefill.arena_bytes().unwrap_or(0),
            step_graph: step.arena_bytes().unwrap_or(0),
            prompt_host: plan.host_prompt_bytes(self.cfg.d, rows),
        };
        // A call that fails puts its graphs back: the next call must not pay for them again.
        let answer = (|| -> Result<Answer> {
            // The prompt pass is its inputs, the pass itself, the first token's pick and the seeding
            // of the resident planes the first step reads.
            let prompt_clock = Stopwatch::start();
            let embedded = self.embed(&prompt)?;
            let outs = prefill.run(&[("x".to_string(), embedded)]);
            let prompt_logits = outs
                .get(plan.logits)
                .ok_or_else(|| anyhow!("the prompt pass answered no logits"))?;
            // The repetition penalty reads everything the call has seen, the prompt included.
            let mut history = prompt;
            let (mut next, mut margin) = pick.next(prompt_logits, &history, 0);
            let mut margins: Vec<f32> = Vec::with_capacity(budget);
            let span = plan.planes * rows * plan.hkv;
            let (mut k_rows, mut v_rows) = (Vec::with_capacity(span), Vec::with_capacity(span));
            for sides in &plan.layers {
                if let Lfm3Sides::Attention { k, v, .. } = *sides {
                    k_rows.extend_from_slice(&outs[k]);
                    v_rows.extend_from_slice(&outs[v]);
                }
            }
            step.runner
                .seed_lfm3_planes(&plan, capacity, rows, form, &k_rows, &v_rows)?;
            step.runner.write_lfm3_states(&plan, &outs)?;
            step.runner.register_lfm3_feeds(&plan, capacity)?;
            drop(outs);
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
                    .run_resident_planes(&inputs, written, form.row_elems, &[1])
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
                margins,
                phases,
                footprint,
            })
        })();
        self.prefill = Some((rows, prefill));
        self.step = Some((capacity, step));
        answer
    }

    /// One rotation class at one position.
    fn rotation(&self, pos: usize, windowed: bool) -> (Vec<f32>, Vec<f32>) {
        let (base, divisors) = self.cfg.rotation(windowed);
        let (cos, sin) = host::rope_tables_at(pos, 1, self.cfg.rope_dim, base, &divisors);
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

    fn build(&mut self, rows: usize, capacity: usize) -> Result<()> {
        if !matches!(&self.prefill, Some((held, _)) if *held == rows) {
            let compiled = crate::report::compiled(&format!("lfm3-prompt-{rows}"), || {
                graphs::lfm3_prompt(Arc::clone(&self.model), rows)
            })?;
            self.prefill = Some((rows, compiled));
        }
        if !matches!(&self.step, Some((held, _)) if *held == capacity) {
            let compiled = crate::report::compiled(&format!("lfm3-step-{capacity}"), || {
                graphs::lfm3_step(Arc::clone(&self.model), capacity)
            })?;
            self.step = Some((capacity, compiled));
        }
        Self::note_route();
        Ok(())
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

#[cfg(test)]
mod tests {
    use super::{length_refused, prompt_tokens_of};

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
