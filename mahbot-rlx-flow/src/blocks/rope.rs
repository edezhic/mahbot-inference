// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use anyhow::Result;
use mahbot_rlx_ir::{DType, Shape};

use crate::context::{FlowCtx, f64_format};
#[derive(Debug, Clone)]
pub struct RopeTablesStage {
    pub cos_key: String,
    pub sin_key: String,
    pub max_positions: usize,
    pub half_dim: usize,
    pub cos_data: Vec<f32>,
    pub sin_data: Vec<f32>,
    /// The tables in f64, from [`Self::with_f64`] when this process computes in f64; emitted through [`FlowCtx::synth_param_f64`] so they stay exact once the graph is promoted.
    pub f64_data: Option<(Vec<f64>, Vec<f64>)>,
}

impl RopeTablesStage {
    pub fn param(
        max_positions: usize,
        half_dim: usize,
        cos_data: Vec<f32>,
        sin_data: Vec<f32>,
    ) -> Self {
        Self {
            cos_key: "rope.cos".into(),
            sin_key: "rope.sin".into(),
            max_positions,
            half_dim,
            cos_data,
            sin_data,
            f64_data: None,
        }
    }

    /// `[max_positions, inv_freq.len()]` tables, `cos(pos · inv_freq[i])`, carrying their f64 residual (see [`Self::with_f64`]).
    pub fn from_inv_freq(max_positions: usize, inv_freq: &[f64]) -> Self {
        let (cos, sin): (Vec<f64>, Vec<f64>) = (0..max_positions)
            .flat_map(|p| inv_freq.iter().map(move |&f| (p as f64 * f).sin_cos()))
            .map(|(s, c)| (c, s))
            .unzip();
        Self::param(max_positions, inv_freq.len(), Vec::new(), Vec::new()).with_f64(&cos, &sin)
    }

    /// Tables from f64 values: f32 as usual and, when this process computes in f64, the f64 values too (see [`Self::f64_data`]).
    pub fn with_f64(mut self, cos: &[f64], sin: &[f64]) -> Self {
        self.cos_data = cos.iter().map(|&x| x as f32).collect();
        self.sin_data = sin.iter().map(|&x| x as f32).collect();
        self.f64_data = f64_format().then(|| (cos.to_vec(), sin.to_vec()));
        self
    }

    pub fn emit(&self, ctx: &mut FlowCtx<'_>) -> Result<()> {
        let f = DType::F32;
        let cos_shape = Shape::new(&[self.max_positions, self.half_dim], f);
        let sin_shape = Shape::new(&[self.max_positions, self.half_dim], f);
        let (cos_id, sin_id) = match &self.f64_data {
            Some((cos, sin)) => (
                ctx.synth_param_f64(&self.cos_key, cos, cos_shape),
                ctx.synth_param_f64(&self.sin_key, sin, sin_shape),
            ),
            None => (
                ctx.synth_param(&self.cos_key, self.cos_data.clone(), cos_shape),
                ctx.synth_param(&self.sin_key, self.sin_data.clone(), sin_shape),
            ),
        };
        ctx.state.rope_cos = Some(cos_id);
        ctx.state.rope_sin = Some(sin_id);
        Ok(())
    }
}
