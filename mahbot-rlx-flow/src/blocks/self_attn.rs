// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use anyhow::Result;
use mahbot_rlx_ir::HirGraphExt;
use mahbot_rlx_ir::hir::HirMut;
use mahbot_rlx_ir::op::MaskKind;
use mahbot_rlx_ir::shape;

use super::BlockStage;
use crate::context::FlowCtx;
use crate::value::FlowValue;

#[derive(Debug, Clone)]
pub struct SelfAttnPrefillSpec {
    pub q_key: String,
    pub k_key: String,
    pub v_key: String,
    pub num_heads: usize,
    pub head_dim: usize,
    pub num_kv_heads: usize,
    /// Number of leading per-head dimensions that get rotary-rotated.
    pub n_rot: usize,
    pub mask: MaskKind,
    pub score_scale: Option<f32>,
    pub attn_logit_softcap: Option<f32>,
    /// RoPE pairing flavor.
    pub rope_style: mahbot_rlx_ir::op::RopeStyle,
}

impl SelfAttnPrefillSpec {
    pub fn hf_layer(
        prefix: impl Into<String>,
        num_heads: usize,
        head_dim: usize,
        num_kv_heads: usize,
    ) -> Self {
        let p = prefix.into();
        Self {
            q_key: format!("{p}.self_attn.q_proj.weight"),
            k_key: format!("{p}.self_attn.k_proj.weight"),
            v_key: format!("{p}.self_attn.v_proj.weight"),
            num_heads,
            head_dim,
            num_kv_heads,
            n_rot: head_dim,
            mask: MaskKind::Causal,
            score_scale: None,
            attn_logit_softcap: None,
            rope_style: mahbot_rlx_ir::op::RopeStyle::NeoX,
        }
    }

    /// Builder-style override for the RoPE pairing flavor (GGUF Llama → GptJ).
    pub fn with_rope_style(mut self, style: mahbot_rlx_ir::op::RopeStyle) -> Self {
        self.rope_style = style;
        self
    }

    /// Builder-style override for partial RoPE.
    pub fn with_n_rot(mut self, n_rot: usize) -> Self {
        self.n_rot = n_rot;
        self
    }
}

#[derive(Debug, Clone)]
pub struct SelfAttnPrefillStage {
    pub spec: SelfAttnPrefillSpec,
}

impl SelfAttnPrefillStage {
    pub fn new(spec: SelfAttnPrefillSpec) -> Self {
        Self { spec }
    }
}

impl BlockStage for SelfAttnPrefillStage {
    fn emit(&self, ctx: &mut FlowCtx<'_>, input: FlowValue) -> Result<Option<FlowValue>> {
        let spec = &self.spec;
        let cos = ctx
            .state
            .rope_cos
            .ok_or_else(|| anyhow::anyhow!("self-attn requires RopeTables"))?;
        let sin = ctx
            .state
            .rope_sin
            .ok_or_else(|| anyhow::anyhow!("self-attn requires RopeTables"))?;

        let q_w = ctx.load_matrix(&spec.q_key, true)?;
        let k_w = ctx.load_matrix(&spec.k_key, true)?;
        let v_w = ctx.load_matrix(&spec.v_key, true)?;

        let mut gb = HirMut::new(ctx.hir());
        let q = gb.mm(input.id, q_w);
        let k = gb.mm(input.id, k_w);
        let v = gb.mm(input.id, v_w);
        let q_rope = gb.rope_n_styled(q, cos, sin, spec.head_dim, spec.n_rot, spec.rope_style);
        let k_rope = gb.rope_n_styled(k, cos, sin, spec.head_dim, spec.n_rot, spec.rope_style);

        let group = spec.num_heads / spec.num_kv_heads;
        let k_rep = repeat_kv(&mut gb, k_rope, spec.num_kv_heads, spec.head_dim, group);
        let v_rep = repeat_kv(&mut gb, v, spec.num_kv_heads, spec.head_dim, group);

        let attn_shape = shape::attention_shape(gb.shape(q_rope));
        let attn = gb.attention_kind_opts(
            q_rope,
            k_rep,
            v_rep,
            spec.num_heads,
            spec.head_dim,
            spec.mask,
            attn_shape,
            spec.score_scale,
            spec.attn_logit_softcap,
        );
        Ok(Some(ctx.wrap(attn, input.shape.clone())))
    }
}

fn repeat_kv(
    g: &mut HirMut,
    x: mahbot_rlx_ir::HirNodeId,
    num_kv_heads: usize,
    head_dim: usize,
    group: usize,
) -> mahbot_rlx_ir::HirNodeId {
    if group == 1 {
        return x;
    }
    // GQA KV-head replication as a single broadcast, NOT narrow+concat.
    let sh = g.shape(x);
    let rank = sh.rank();
    let last_ax = rank - 1;
    let lead: Vec<i64> = (0..rank - 1)
        .map(|i| sh.dim(i))
        .collect::<Vec<_>>()
        .iter()
        .map(|d| {
            // Fall back to the old path if a leading dim is dynamic (can't build a concrete reshape target); decode/prefill shapes are static.
            if d.is_static() {
                d.unwrap_static() as i64
            } else {
                -1
            }
        })
        .collect();
    if lead.iter().any(|&d| d < 0) {
        let mut pieces = Vec::with_capacity(num_kv_heads * group);
        for h in 0..num_kv_heads {
            let slice = g.narrow_(x, last_ax, h * head_dim, head_dim);
            for _ in 0..group {
                pieces.push(slice);
            }
        }
        return g.concat_(pieces, last_ax);
    }
    let (nkv, dh, grp) = (num_kv_heads as i64, head_dim as i64, group as i64);
    let split: Vec<i64> = lead.iter().copied().chain([nkv, 1, dh]).collect();
    let expanded: Vec<i64> = lead.iter().copied().chain([nkv, grp, dh]).collect();
    let merged: Vec<i64> = lead.iter().copied().chain([nkv * grp * dh]).collect();
    let r = g.reshape_(x, split);
    let e = g.expand_(r, expanded);
    g.reshape_(e, merged)
}
