// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The wake-word detector: an enrolled prototype, per-window cosine, and a rolling threshold with cooldown.

pub const MAX_SOFT_FLOOR: f32 = 0.75;

pub const DEFAULT_SOFT_FLOOR: f32 = 0.55;

pub const NEG_TAIL_Z: f32 = 2.33;

pub const POS_MATCH_COSINE_ANCHOR: f32 = 0.838;

pub const MATCH_THRESHOLD_FACTOR: f32 = 0.55;

pub const RESET_FIRE_RATIO: f32 = 0.95;

pub const MIN_STATIC_BAR: f32 = 1.05;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Thresholds {
    pub floor_min: f32,
    pub floor_max: f32,
    pub tail_z: f32,
    pub fire_factor_cap: f32,
    pub anchor: f32,
    pub reset_ratio: f32,
    pub adaptive_k: f32,
    pub adaptive_ceiling: f32,
}

impl Thresholds {
    pub const DEFAULT: Self = Self {
        floor_min: DEFAULT_SOFT_FLOOR,
        floor_max: MAX_SOFT_FLOOR,
        tail_z: NEG_TAIL_Z,
        fire_factor_cap: MATCH_THRESHOLD_FACTOR,
        anchor: POS_MATCH_COSINE_ANCHOR,
        reset_ratio: RESET_FIRE_RATIO,
        adaptive_k: ADAPTIVE_K_DEFAULT,
        adaptive_ceiling: ADAPTIVE_CEILING,
    };

    const fn fire_factor_at(&self, floor: f32) -> f32 {
        let anchored = (self.anchor - floor) / (1.0 - floor);
        if anchored < self.fire_factor_cap {
            anchored
        } else {
            self.fire_factor_cap
        }
    }

    const fn lowest_static_bar(&self) -> f32 {
        self.fire_factor_at(self.floor_max) * ROLLING_WINDOW_N as f32
    }

    const fn check(&self) -> Result<(), &'static str> {
        let all = [
            self.floor_min,
            self.floor_max,
            self.tail_z,
            self.fire_factor_cap,
            self.anchor,
            self.reset_ratio,
            self.adaptive_k,
            self.adaptive_ceiling,
        ];
        let mut i = 0;
        while i < all.len() {
            if !all[i].is_finite() {
                return Err("a number in the set is not finite");
            }
            i += 1;
        }
        if self.floor_min >= self.floor_max {
            return Err("floor_min must be below floor_max");
        }
        if self.floor_min <= -1.0 || self.floor_max >= 1.0 {
            return Err("the floor clamp must lie inside (−1, 1)");
        }
        if self.anchor <= self.floor_max || self.anchor > 1.0 {
            return Err("anchor must lie in (floor_max, 1]");
        }
        if self.fire_factor_cap <= 0.0 || self.fire_factor_cap > 1.0 {
            return Err("fire_factor_cap must lie in (0, 1]");
        }
        if self.reset_ratio <= 0.0 || self.reset_ratio > 1.0 {
            return Err("reset_ratio must lie in (0, 1]");
        }
        if self.adaptive_k < 0.0 || self.adaptive_ceiling <= 0.0 {
            return Err("the adaptive arm needs k ≥ 0 and a positive ceiling");
        }
        if self.adaptive_ceiling < ROLLING_WINDOW_N as f32 * self.fire_factor_cap {
            return Err("adaptive_ceiling is below the highest static bar the cap can derive");
        }
        if self.lowest_static_bar() < MIN_STATIC_BAR {
            return Err(
                "the lowest static bar is below MIN_STATIC_BAR — a single stride could fire",
            );
        }
        Ok(())
    }
}

const _: () = match (Thresholds::DEFAULT).check() {
    Ok(()) => (),
    Err(why) => panic!("{}", why),
};

pub const ENROLLMENT_CONSISTENCY_MIN_SIMILARITY: f32 = 0.70;
pub const ENROLLMENT_CONSISTENCY_MIN_FRACTION: f32 = 0.7;

pub const MIN_ENROLLMENT_UTTERANCES: usize = 5;

pub const ROLLING_WINDOW_N: usize = 3;

pub const ADAPTIVE_WINDOW_N: usize = 15;
pub const ADAPTIVE_K_DEFAULT: f32 = 2.5;
pub const ADAPTIVE_CEILING: f32 = 2.60;
pub const ADAPTIVE_BOOTSTRAP_FRAMES: usize = 5;

pub const WAKE_WORD_MAX_SEGMENT_STEPS: usize = 6;

pub fn l2_normalize_in_place(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[must_use]
pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let mut out = v.to_vec();
    l2_normalize_in_place(&mut out);
    out
}

#[must_use]
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let d = (na.sqrt() * nb.sqrt()).max(1e-12);
    dot / d
}

pub fn normalized_centroid(embeddings: &[Vec<f32>]) -> Result<Vec<f32>, usize> {
    let Some(dim) = embeddings.first().map(Vec::len) else {
        return Err(0);
    };
    let mut centroid = vec![0.0f32; dim];
    for emb in embeddings {
        if emb.len() != dim {
            return Err(emb.len());
        }
        for (c, e) in centroid.iter_mut().zip(emb) {
            *c += e;
        }
    }
    let inv = 1.0 / embeddings.len() as f32;
    for c in &mut centroid {
        *c *= inv;
    }
    l2_normalize_in_place(&mut centroid);
    Ok(centroid)
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Calibration {
    pub neg_mean: f32,
    pub neg_std: f32,
    pub neg_p99: f32,
    pub n_negatives: usize,
}

impl Calibration {
    #[must_use]
    pub fn soft_floor(&self, thresholds: &Thresholds) -> f32 {
        if self.n_negatives == 0 || !self.neg_mean.is_finite() || !self.neg_std.is_finite() {
            return thresholds.floor_min;
        }
        let parametric = self.neg_mean + thresholds.tail_z * self.neg_std;
        if !parametric.is_finite() {
            return thresholds.floor_min;
        }
        parametric.clamp(thresholds.floor_min, thresholds.floor_max)
    }

    #[must_use]
    pub fn fire_soft(&self, thresholds: &Thresholds) -> f32 {
        thresholds.fire_factor_at(self.soft_floor(thresholds))
    }

    #[must_use]
    pub fn reset_soft(&self, thresholds: &Thresholds) -> f32 {
        thresholds.reset_ratio * self.fire_soft(thresholds)
    }

    #[must_use]
    pub fn soft_score(&self, cosine: f32, thresholds: &Thresholds) -> f32 {
        let floor = self.soft_floor(thresholds);
        ((cosine - floor) / (1.0 - floor)).clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone)]
pub struct Enrollment {
    pub phrase: String,
    pub prototype: Vec<f32>,
    pub utterance_count: usize,
    pub calibration: Calibration,
    pub negative_prototypes: Vec<Vec<f32>>,
    pub thresholds: Thresholds,
}

pub const MAX_NEGATIVE_PROTOTYPES: usize = 8;

impl Enrollment {
    #[must_use]
    pub fn build(
        phrase: String,
        utterance_embeddings: &[Vec<f32>],
        calibration: Calibration,
        negative_embeddings: &[Vec<f32>],
    ) -> Option<Self> {
        if utterance_embeddings.len() < MIN_ENROLLMENT_UTTERANCES {
            return None;
        }
        let prototype = normalized_centroid(utterance_embeddings).ok()?;
        Some(Self {
            phrase,
            prototype,
            utterance_count: utterance_embeddings.len(),
            calibration,
            negative_prototypes: distill_negative_prototypes(negative_embeddings),
            thresholds: Thresholds::DEFAULT,
        })
    }

    #[must_use]
    pub fn positive_cosine(&self, embedding: &[f32]) -> f32 {
        cosine(embedding, &self.prototype)
    }

    #[must_use]
    pub fn max_negative_cosine(&self, embedding: &[f32]) -> f32 {
        self.negative_prototypes
            .iter()
            .map(|a| cosine(embedding, a))
            .fold(0.0_f32, f32::max)
    }

    #[must_use]
    pub fn score(&self, embedding: &[f32]) -> WindowScore {
        let positive_cosine = self.positive_cosine(embedding);
        let negative_cosine = self.max_negative_cosine(embedding);
        let vetoed = !self.negative_prototypes.is_empty() && negative_cosine > positive_cosine;
        let soft = if vetoed {
            0.0
        } else {
            self.calibration
                .soft_score(positive_cosine, &self.thresholds)
        };
        WindowScore {
            positive_cosine,
            negative_cosine,
            vetoed,
            soft,
        }
    }

    #[must_use]
    pub fn geometry(&self) -> DetectionGeometry {
        DetectionGeometry::for_calibration(&self.calibration, &self.thresholds)
    }
}

pub struct WindowScore {
    pub positive_cosine: f32,
    pub negative_cosine: f32,
    pub vetoed: bool,
    pub soft: f32,
}

#[must_use]
pub fn distill_negative_prototypes(negatives: &[Vec<f32>]) -> Vec<Vec<f32>> {
    if negatives.is_empty() {
        return Vec::new();
    }
    let k = negatives.len().min(MAX_NEGATIVE_PROTOTYPES);
    let mut chosen: Vec<usize> = Vec::with_capacity(k);
    chosen.push(0);
    while chosen.len() < k {
        let mut best_idx = None;
        let mut best_sim = f32::MAX;
        for (i, n) in negatives.iter().enumerate() {
            if chosen.contains(&i) {
                continue;
            }
            let min_sim = chosen
                .iter()
                .map(|&c| cosine(n, &negatives[c]))
                .fold(f32::MAX, f32::min);
            if min_sim < best_sim {
                best_sim = min_sim;
                best_idx = Some(i);
            }
        }
        match best_idx {
            Some(i) => chosen.push(i),
            None => break,
        }
    }
    chosen
        .into_iter()
        .map(|i| l2_normalize(&negatives[i]))
        .collect()
}

#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn calibrate_negatives(prototype: &[f32], negatives: &[Vec<f32>]) -> Calibration {
    if negatives.is_empty() {
        return Calibration::default();
    }
    let mut cosines: Vec<f32> = negatives.iter().map(|n| cosine(n, prototype)).collect();
    cosines.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = cosines.len();
    let mean = cosines.iter().sum::<f32>() / n as f32;
    let var = cosines.iter().map(|c| (c - mean) * (c - mean)).sum::<f32>() / n as f32;
    let std = var.sqrt();
    let p99 = if n >= 4 {
        let idx = ((n - 1) as f32 * 0.99).round() as usize;
        cosines[idx.min(n - 1)]
    } else {
        (mean + 2.0 * std).min(cosines[n - 1])
    };
    Calibration {
        neg_mean: mean,
        neg_std: std,
        neg_p99: p99,
        n_negatives: n,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetectionGeometry {
    pub static_threshold: f32,
    pub reset: f32,
}

impl DetectionGeometry {
    #[must_use]
    pub fn for_calibration(calibration: &Calibration, thresholds: &Thresholds) -> Self {
        Self {
            static_threshold: (ROLLING_WINDOW_N as f32) * calibration.fire_soft(thresholds),
            reset: calibration.reset_soft(thresholds),
        }
    }
}

pub fn process_score(
    total_score: f32,
    score_window: &mut Vec<f32>,
    geometry: DetectionGeometry,
    threshold: f32,
) -> (bool, f32) {
    if total_score < geometry.reset {
        score_window.clear();
        return (false, 0.0);
    }
    score_window.push(total_score);
    while score_window.len() > ROLLING_WINDOW_N {
        score_window.remove(0);
    }
    let rolling_sum: f32 = score_window.iter().sum();
    (rolling_sum >= threshold, rolling_sum)
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct AdaptiveThreshold {
    scores: Vec<f32>,
    sum: f32,
    sum_sq: f32,
    bootstrap_count: usize,
}

impl AdaptiveThreshold {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn warmed(thresholds: &Thresholds, harbor: f32) -> Self {
        let mut state = Self::new();
        for _ in 0..ADAPTIVE_BOOTSTRAP_FRAMES {
            state.feed(0.033, thresholds, harbor);
        }
        state
    }

    pub fn feed(&mut self, score: f32, thresholds: &Thresholds, harbor: f32) -> Option<f32> {
        if self.scores.len() >= ADAPTIVE_WINDOW_N {
            let oldest = self.scores.remove(0);
            self.sum -= oldest;
            self.sum_sq -= oldest * oldest;
        }
        self.scores.push(score);
        self.sum += score;
        self.sum_sq += score * score;
        if self.bootstrap_count < ADAPTIVE_BOOTSTRAP_FRAMES {
            self.bootstrap_count += 1;
            return None;
        }
        Some(self.compute_threshold(thresholds, harbor))
    }

    #[must_use]
    pub fn peek(&self, thresholds: &Thresholds, harbor: f32) -> Option<f32> {
        if self.bootstrap_count < ADAPTIVE_BOOTSTRAP_FRAMES || self.scores.is_empty() {
            return None;
        }
        Some(self.compute_threshold(thresholds, harbor))
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    fn compute_threshold(&self, thresholds: &Thresholds, harbor: f32) -> f32 {
        let n = self.scores.len() as f32;
        let mean = self.sum / n;
        let variance = (self.sum_sq / n) - (mean * mean);
        let std = variance.max(0.0).sqrt();
        let adaptive = (mean + thresholds.adaptive_k * std) * ROLLING_WINDOW_N as f32;
        adaptive.clamp(harbor, thresholds.adaptive_ceiling)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_with_cosine(reference: &[f32], c: f32, seed: u64) -> Vec<f32> {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let mut r: Vec<f32> = (0..reference.len())
            .map(|_| rng.random::<f32>() * 2.0 - 1.0)
            .collect();
        let proj: f32 = reference.iter().zip(&r).map(|(a, b)| a * b).sum();
        for (ri, &ri_ref) in r.iter_mut().zip(reference) {
            *ri -= proj * ri_ref;
        }
        let ortho = l2_normalize(&r);
        let s = (1.0 - c * c).max(0.0).sqrt();
        let mut v: Vec<f32> = reference
            .iter()
            .zip(&ortho)
            .map(|(&a, &b)| c * a + s * b)
            .collect();
        l2_normalize_in_place(&mut v);
        v
    }

    fn t() -> Thresholds {
        Thresholds::DEFAULT
    }

    #[test]
    fn calibration_floor_maps_negatives_to_zero() {
        let proto = l2_normalize(&(0..1024).map(|i| i as f32).collect::<Vec<_>>());
        let negatives: Vec<Vec<f32>> = (0..20)
            .map(|i| unit_with_cosine(&proto, 0.20 + i as f32 * 0.0125, 1000 + i as u64))
            .collect();
        let calibration = calibrate_negatives(&proto, &negatives);
        assert_eq!(calibration.n_negatives, 20);
        assert!((calibration.soft_floor(&t()) - DEFAULT_SOFT_FLOOR).abs() < 1e-6);
        for (i, neg) in negatives.iter().enumerate() {
            let c = cosine(neg, &proto);
            assert!(c < DEFAULT_SOFT_FLOOR, "negative {i} at cosine {c}");
            assert_eq!(calibration.soft_score(c, &t()), 0.0);
        }
        let geometry = DetectionGeometry::for_calibration(&calibration, &t());
        assert!(geometry.static_threshold >= MIN_STATIC_BAR);
        assert!(geometry.reset < geometry.static_threshold);
    }

    #[test]
    fn anti_prototype_veto_rejects_a_closer_negative() {
        let mut a = vec![0.0f32; 8];
        a[0] = 1.0;
        let mut b = vec![0.0f32; 8];
        b[1] = 1.0;
        let probe = b.clone();
        let enrollment = Enrollment {
            phrase: "hey".into(),
            prototype: a,
            utterance_count: 5,
            calibration: Calibration {
                neg_mean: 0.2,
                neg_std: 0.05,
                neg_p99: 0.4,
                n_negatives: 9,
            },
            negative_prototypes: vec![b],
            thresholds: Thresholds::DEFAULT,
        };
        assert_eq!(enrollment.score(&probe).soft, 0.0);
        assert!(enrollment.score(&enrollment.prototype).soft > 0.9);
    }
}
