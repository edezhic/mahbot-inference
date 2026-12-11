// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Candidate tokens one pass may carry — the depth the drafter is asked for and
/// the most rows a pass runs.
const DEPTH: usize = 8;
/// The longest suffix the search considers: a cost cap on the search, not on the
/// context.
const MAX_MATCH: usize = 64;

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct Tally {
    proposed: u64,
    matched: u64,
}

/// The weight-free drafter: at a position, the continuation of the latest earlier
/// occurrence of the longest suffix of the context that is at least `min_match`
/// ids long, up to [`DEPTH`] ids.
struct Drafter {
    ids: Vec<usize>,
    /// How many ids the prompt's text contributes before the first generated one.
    prefix: usize,
    min_match: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Proposal {
    start: usize,
    len: usize,
}

const NOTHING: Proposal = Proposal { start: 0, len: 0 };

impl Drafter {
    /// The proposal at `ctx` ids of context, never reading past `ctx`: the longest
    /// suffix first, then the latest occurrence.
    fn at(&self, ctx: usize) -> Proposal {
        let max_n = ctx.saturating_sub(1).min(MAX_MATCH);
        for n in (self.min_match..=max_n).rev() {
            let suffix = &self.ids[ctx - n..ctx];
            for e in (n..ctx).rev() {
                if self.ids[e - n..e] == *suffix {
                    return Proposal {
                        start: e,
                        len: (ctx - e).min(DEPTH),
                    };
                }
            }
        }
        NOTHING
    }

    fn proposed(&self, p: Proposal) -> &[usize] {
        &self.ids[p.start..p.start + p.len]
    }
}

/// One clip's draft behaviour and the walk it implies: the per-depth acceptance, the
/// draft length and accepted prefix each round took, the rows its pass ran, and the
/// tokens the clip emitted.
struct Curve {
    depths: [Tally; DEPTH],
    lengths: Vec<usize>,
    accepts: Vec<usize>,
    passes: Vec<usize>,
    emitted: usize,
}

impl Curve {
    fn rounds(&self) -> usize {
        self.passes.len()
    }

    fn coverage(&self) -> f64 {
        let proposed = self.lengths.iter().filter(|&&l| l > 0).count();
        proposed as f64 / self.lengths.len() as f64
    }

    fn tokens_per_round(&self) -> f64 {
        self.emitted as f64 / self.rounds() as f64
    }

    /// The weight-stream reads a round's pass takes, per token the clip emits: the
    /// row groups the grouped multiply dispatches for that row count, read from the
    /// backend rather than restated here.
    fn stream_reads_per_token(&self) -> f64 {
        let reads: usize = self
            .passes
            .iter()
            .map(|&rows| mahbot_rlx_wgpu::gguf_gpu::grouped_base_geometry(rows, 64).1 as usize)
            .sum();
        reads as f64 / self.emitted as f64
    }

    /// The step a round composes its yield from: `P(the i-th token is right | the
    /// first i were)`.
    fn conditional(&self) -> [f64; DEPTH] {
        let mut q = [0.0; DEPTH];
        for (i, slot) in q.iter_mut().enumerate() {
            let reached = self
                .lengths
                .iter()
                .zip(&self.accepts)
                .filter(|&(&l, &a)| l > i && a >= i)
                .count();
            if reached > 0 {
                *slot = self.accepts.iter().filter(|&&a| a > i).count() as f64 / reached as f64;
            }
        }
        q
    }

    /// Tokens a round emits at full depth from chain-conditional rates `q`:
    /// `1 + q₁ + q₁q₂ + …`.
    fn yield_at_full_depth(q: &[f64]) -> f64 {
        let (mut chain, mut tokens) = (1.0, 1.0);
        for r in q.iter().take(DEPTH) {
            chain *= r;
            tokens += chain;
        }
        tokens
    }
}

/// The acceptance-measuring walk over one clip's own greedy choices: `choices[k]` is
/// the model's greedy choice after the first `k` generated ids, so the prefill
/// produces `choices[0]` and the walk starts at `1`. Every round drafts at `k`,
/// accepts the longest prefix that equals the model's own choices, and emits that
/// prefix plus the model's own next token.
fn measure(drafter: &Drafter, choices: &[usize]) -> Curve {
    let mut curve = Curve {
        depths: [Tally::default(); DEPTH],
        lengths: Vec::new(),
        accepts: Vec::new(),
        passes: Vec::new(),
        emitted: choices.len() - 1,
    };
    let mut k = 1usize;
    while k < choices.len() {
        let p = drafter.at(drafter.prefix + k);
        let len = p.len.min(choices.len() - k - 1);
        for i in 0..len {
            curve.depths[i].proposed += 1;
            if drafter.proposed(p)[i] == choices[k + i] {
                curve.depths[i].matched += 1;
            }
        }
        let mut accept = 0;
        while accept < len && drafter.proposed(p)[accept] == choices[k + accept] {
            accept += 1;
        }
        curve.lengths.push(len);
        curve.accepts.push(accept);
        curve.passes.push(1 + len);
        k += accept + 1;
    }
    curve
}

/// The geometric yield a constant acceptance `alpha` gives with `drafts`
/// candidates: `1 + alpha + … + alpha^drafts`.
fn yield_at(alpha: f64, drafts: usize) -> f64 {
    (0..=drafts).map(|i| alpha.powi(i as i32)).sum()
}

/// The constant acceptance whose yield is `target` with `drafts` candidates. `None`
/// when no acceptance reaches it.
fn acceptance_for(target: f64, drafts: usize) -> Option<f64> {
    if target <= 1.0 {
        return Some(0.0);
    }
    if yield_at(1.0, drafts) < target {
        return None;
    }
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if yield_at(mid, drafts) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

#[test]
fn the_round_rule_is_the_hand_computed_one() {
    // A prompt of two ids, then six generated; the model's choices run
    // [5, 6, 5, 6, 5, 6] and stop on 7.
    let text = vec![9usize, 9];
    let generated = vec![5usize, 6, 5, 6, 5, 6];
    let mut choices = generated.clone();
    choices.push(7);
    let mut ids = text.clone();
    ids.extend_from_slice(&generated);
    let drafter = Drafter {
        ids: ids.clone(),
        prefix: text.len(),
        min_match: 1,
    };
    assert_eq!(drafter.at(1), NOTHING);
    assert_eq!(drafter.at(2), Proposal { start: 1, len: 1 });
    assert_eq!(drafter.at(5), Proposal { start: 3, len: 2 });
    assert_eq!(drafter.at(8), Proposal { start: 6, len: 2 });
    let strict = Drafter {
        ids,
        prefix: text.len(),
        min_match: 3,
    };
    assert_eq!(strict.at(5), NOTHING);
    assert_eq!(strict.at(8), Proposal { start: 6, len: 2 });

    let curve = measure(&drafter, &choices);
    assert_eq!(curve.rounds(), 4);
    assert_eq!(curve.emitted, 6);
    assert_eq!(curve.lengths, vec![0, 0, 2, 0]);
    assert_eq!(curve.accepts, vec![0, 0, 2, 0]);
    assert_eq!(curve.passes, vec![1, 1, 3, 1]);
    assert_eq!(curve.coverage(), 1.0 / 4.0);
    assert_eq!(
        curve.depths[0],
        Tally {
            proposed: 1,
            matched: 1
        }
    );
    assert_eq!(
        curve.depths[1],
        Tally {
            proposed: 1,
            matched: 1
        }
    );
    assert_eq!(curve.depths[2].proposed, 0);
    assert_eq!(
        curve.conditional(),
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(Curve::yield_at_full_depth(&curve.conditional()), 3.0);
    assert_eq!(curve.tokens_per_round(), 6.0 / 4.0);
    assert!((yield_at(0.0, 8) - 1.0).abs() < 1e-12);
    assert!((yield_at(1.0, 8) - 9.0).abs() < 1e-12);
    assert!((yield_at(0.5, 8) - 1.996_093_75).abs() < 1e-9);
    assert!((yield_at(0.5, 7) - 1.992_187_5).abs() < 1e-9);
    let be = acceptance_for(1.75, 8).expect("break-even is reachable");
    assert!((be - 0.4289).abs() < 0.001, "break-even {be}");
    let seven = acceptance_for(1.75, 7).expect("break-even at seven is reachable");
    assert!(
        (seven - 0.4292).abs() < 0.001,
        "break-even at seven {seven}"
    );
    let wide = acceptance_for(1.8, 8).expect("a 1.8x pass is reachable");
    assert!((wide - 0.4448).abs() < 0.001, "break-even at 1.8 {wide}");
    let win = acceptance_for(1.3 * 1.75, 8).expect("the win target is reachable");
    assert!((win - 0.5629).abs() < 0.001, "win acceptance {win}");
    assert_eq!(acceptance_for(10.0, 8), None);
}

/// The byte figure's own rule: a round pays one weight-stream read, a round past
/// [`DEPTH`] rows pays two.
#[test]
fn a_full_depth_round_reads_the_weight_stream_twice() {
    let curve = Curve {
        depths: [Tally::default(); DEPTH],
        lengths: vec![0, 1, DEPTH],
        accepts: vec![0, 1, DEPTH],
        passes: vec![1, 2, DEPTH + 1],
        emitted: 3,
    };
    // One read for the one-row and two-row rounds, two for the one past eight rows.
    assert_eq!(curve.stream_reads_per_token(), 4.0 / 3.0);
    let deep = Curve {
        lengths: vec![DEPTH],
        accepts: vec![DEPTH],
        passes: vec![DEPTH + 1],
        emitted: 1,
        ..curve
    };
    assert_eq!(deep.stream_reads_per_token(), 2.0);
}
