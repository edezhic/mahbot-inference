// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Multi-head Latent Attention (MLA) — the DeepSeek-V2/V3 attention block.

use anyhow::Result;
use mahbot_rlx_ir::HirGraphExt;
use mahbot_rlx_ir::hir::HirMut;
use mahbot_rlx_ir::op::{MaskKind, PadMode, RopeStyle};
use mahbot_rlx_ir::shape;

use super::BlockStage;
use super::kv_cache::append_kv_row;
use super::self_attn::{repeat_kv, resolve_rope_handles};
use crate::context::FlowCtx;
use crate::value::FlowValue;

/// Load a batch of weights into `let` bindings, cutting the projection-key boilerplate.
macro_rules! load_params {
    ($ctx:expr, $prefix:expr; $( $name:ident = $suffix:literal @ $transpose:literal );+ $(;)? ) => {
        $( let $name = $ctx.load_param(&format!("{}.{}", $prefix, $suffix), $transpose)?; )+
    };
}

/// Resolved query-projection weight handles: the DeepSeek-V2/V3 LoRA pair or the LoRA-less V2-Lite single projection.
enum QProj {
    Lora {
        q_a_w: mahbot_rlx_ir::HirNodeId,
        q_a_ln: mahbot_rlx_ir::HirNodeId,
        q_b_w: mahbot_rlx_ir::HirNodeId,
        zb_q: mahbot_rlx_ir::HirNodeId,
    },
    Direct(mahbot_rlx_ir::HirNodeId),
}

#[derive(Debug, Clone)]
pub struct MlaAttnPrefillSpec {
    /// Weight-key prefix; suffixes follow the HF submodule names.
    pub prefix: String,
    pub num_heads: usize,
    /// Query down-projection rank (`q_lora_rank`).
    pub q_lora_rank: Option<usize>,
    /// KV down-projection rank (`kv_lora_rank`) — the size of the cached latent.
    pub kv_lora_rank: usize,
    /// Per-head non-rotated score dim.
    pub qk_nope_head_dim: usize,
    /// Per-head decoupled-RoPE score dim (the only slice RoPE touches).
    pub qk_rope_head_dim: usize,
    /// Per-head value dim.
    pub v_head_dim: usize,
    /// Epsilon shared by both latent RMSNorms (`q_a_layernorm` / `kv_a_layernorm`).
    pub eps: f32,
    /// Attention mask — `Causal` for standard decoder MLA.
    pub mask: MaskKind,
    /// Softmax scale; `None` ⇒ `1/√(qk_nope_head_dim + qk_rope_head_dim)`.
    pub score_scale: Option<f32>,
    /// RoPE pairing flavor.
    pub rope_style: RopeStyle,
    /// Optional named RoPE table (see `super::self_attn::resolve_rope_handles`).
    pub rope_table: Option<String>,
}

impl MlaAttnPrefillSpec {
    /// Standard DeepSeek-V2/V3 layer with the canonical `{prefix}.self_attn.*` key layout.
    #[allow(clippy::too_many_arguments)]
    pub fn deepseek_layer(
        prefix: impl Into<String>,
        num_heads: usize,
        q_lora_rank: usize,
        kv_lora_rank: usize,
        qk_nope_head_dim: usize,
        qk_rope_head_dim: usize,
        v_head_dim: usize,
        eps: f32,
    ) -> Self {
        Self {
            prefix: prefix.into(),
            num_heads,
            q_lora_rank: Some(q_lora_rank),
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            eps,
            mask: MaskKind::Causal,
            score_scale: None,
            rope_style: RopeStyle::NeoX,
            rope_table: None,
        }
    }

    /// DeepSeek-V2-Lite layer: no query LoRA.
    #[allow(clippy::too_many_arguments)]
    pub fn deepseek_lite_layer(
        prefix: impl Into<String>,
        num_heads: usize,
        kv_lora_rank: usize,
        qk_nope_head_dim: usize,
        qk_rope_head_dim: usize,
        v_head_dim: usize,
        eps: f32,
    ) -> Self {
        Self {
            prefix: prefix.into(),
            num_heads,
            q_lora_rank: None,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            eps,
            mask: MaskKind::Causal,
            score_scale: None,
            rope_style: RopeStyle::NeoX,
            rope_table: None,
        }
    }

    /// Per-head score dim (`qk_nope_head_dim + qk_rope_head_dim`) — the padded head-dim the underlying [`mahbot_rlx_ir::op::Op::Attention`] sees.
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// Builder-style override for the RoPE pairing flavor.
    pub fn with_rope_style(mut self, style: RopeStyle) -> Self {
        self.rope_style = style;
        self
    }

    /// Builder-style override for the softmax scale (YaRN `mscale`).
    pub fn with_score_scale(mut self, scale: f32) -> Self {
        self.score_scale = Some(scale);
        self
    }

    /// Switch this layer to a named RoPE table.
    pub fn with_rope_table(mut self, name: impl Into<String>) -> Self {
        self.rope_table = Some(name.into());
        self
    }
}

#[derive(Debug, Clone)]
pub struct MlaAttnPrefillStage {
    pub spec: MlaAttnPrefillSpec,
}

impl MlaAttnPrefillStage {
    pub fn new(spec: MlaAttnPrefillSpec) -> Self {
        Self { spec }
    }
}

impl BlockStage for MlaAttnPrefillStage {
    fn emit(&self, ctx: &mut FlowCtx<'_>, input: FlowValue) -> Result<Option<FlowValue>> {
        let spec = &self.spec;
        let nh = spec.num_heads;
        let nope = spec.qk_nope_head_dim;
        let rope = spec.qk_rope_head_dim;
        let qk = nope + rope; // per-head score dim
        let vh = spec.v_head_dim;
        let kv_lora = spec.kv_lora_rank;

        // MLA's per-head reshapes need the batch/seq split explicit; the block is prefill, so both are static.
        let b = input.shape.dim(0).unwrap_static();
        let s = input.shape.dim(1).unwrap_static();
        let (bi, si) = (b as i64, s as i64);

        let (cos, sin) = resolve_rope_handles(ctx, spec.rope_table.as_deref())?;

        let lp = &spec.prefix;
        load_params!(ctx, lp;
            kv_a_w  = "self_attn.kv_a_proj_with_mqa.weight" @ true;
            kv_a_ln = "self_attn.kv_a_layernorm.weight"     @ false;
            kv_b_w  = "self_attn.kv_b_proj.weight"          @ true;
        );
        // Query weights: the V2/V3 LoRA pair (down → RMSNorm → up) or the LoRA-less V2-Lite `q_proj`.
        let q_proj = match spec.q_lora_rank {
            Some(r) => QProj::Lora {
                q_a_w: ctx.load_matrix(&format!("{lp}.self_attn.q_a_proj.weight"), true)?,
                q_a_ln: ctx.load_matrix(&format!("{lp}.self_attn.q_a_layernorm.weight"), false)?,
                q_b_w: ctx.load_param(&format!("{lp}.self_attn.q_b_proj.weight"), true)?,
                zb_q: zero_beta_for(ctx, r),
            },
            None => QProj::Direct(ctx.load_matrix(&format!("{lp}.self_attn.q_proj.weight"), true)?),
        };
        let zb_kv = zero_beta_for(ctx, kv_lora);

        let mut gb = HirMut::new(ctx.hir());

        // ── Query: LoRA down→norm→up, or a direct projection (V2-Lite) ──
        let q = match q_proj {
            QProj::Lora {
                q_a_w,
                q_a_ln,
                q_b_w,
                zb_q,
            } => {
                let c_q = gb.mm(input.id, q_a_w);
                let c_q = gb.rms_norm(c_q, q_a_ln, zb_q, spec.eps);
                gb.mm(c_q, q_b_w)
            }
            QProj::Direct(q_w) => gb.mm(input.id, q_w),
        }; // [B, S, nh·qk]
        let q4 = gb.reshape_(q, vec![bi, si, nh as i64, qk as i64]);
        let q_nope = gb.narrow_(q4, 3, 0, nope); // [B, S, nh, nope]
        let q_rope = gb.narrow_(q4, 3, nope, rope); // [B, S, nh, rope]
        // RoPE runs on the flattened [B, S, nh·rope] layout (its seq-indexing contract), then folds back to per-head rank-4.
        let q_rope = gb.reshape_(q_rope, vec![bi, si, (nh * rope) as i64]);
        let q_rope = gb.rope_n_styled(q_rope, cos, sin, rope, rope, spec.rope_style);
        let q_rope = gb.reshape_(q_rope, vec![bi, si, nh as i64, rope as i64]);
        let q_full = gb.concat_(vec![q_nope, q_rope], 3); // [B, S, nh, qk]
        let q_full = gb.reshape_(q_full, vec![bi, si, (nh * qk) as i64]);

        // ── KV: joint down-projection (compressed latent ++ shared RoPE key) ──
        let kv_a = gb.mm(input.id, kv_a_w); // [B, S, kv_lora + rope]
        let c_kv = gb.narrow_(kv_a, 2, 0, kv_lora); // [B, S, kv_lora]
        let k_rope = gb.narrow_(kv_a, 2, kv_lora, rope); // [B, S, rope] — shared
        let c_kv = gb.rms_norm(c_kv, kv_a_ln, zb_kv, spec.eps);
        let kv_b = gb.mm(c_kv, kv_b_w); // [B, S, nh·(nope + vh)]
        let kv_b4 = gb.reshape_(kv_b, vec![bi, si, nh as i64, (nope + vh) as i64]);
        let k_nope = gb.narrow_(kv_b4, 3, 0, nope); // [B, S, nh, nope]
        let v = gb.narrow_(kv_b4, 3, nope, vh); // [B, S, nh, vh]

        // Shared RoPE key: rotate once, then broadcast across all query heads.
        let k_rope = gb.rope_n_styled(k_rope, cos, sin, rope, rope, spec.rope_style);
        let k_rope = repeat_kv(&mut gb, k_rope, 1, rope, nh); // [B, S, nh·rope]
        let k_rope = gb.reshape_(k_rope, vec![bi, si, nh as i64, rope as i64]);
        let k_full = gb.concat_(vec![k_nope, k_rope], 3); // [B, S, nh, qk]
        let k_full = gb.reshape_(k_full, vec![bi, si, (nh * qk) as i64]);

        // V rides the symmetric Op::Attention by zero-padding its head-dim vh→qk; the extra columns yield zero outputs we narrow back off after attention.
        let v_pad = gb.pad_(
            v,
            vec![[0, 0], [0, 0], [0, 0], [0, qk - vh]],
            PadMode::Constant(0.0),
        ); // [B, S, nh, qk]
        let v_pad = gb.reshape_(v_pad, vec![bi, si, (nh * qk) as i64]);

        // ── Scaled dot-product attention over the padded (qk-wide) heads ──
        let attn_shape = shape::attention_shape(gb.shape(q_full));
        let attn_raw = gb.attention_kind_opts(
            q_full,
            k_full,
            v_pad,
            nh,
            qk,
            spec.mask,
            attn_shape,
            spec.score_scale,
            None,
        ); // [B, S, nh·qk]
        let attn = gb.reshape_(attn_raw, vec![bi, si, nh as i64, qk as i64]);
        let attn = gb.narrow_(attn, 3, 0, vh); // drop padded value columns
        let out = gb.reshape_(attn, vec![bi, si, (nh * vh) as i64]);

        let out_shape = mahbot_rlx_ir::Shape::new(&[b, s, nh * vh], mahbot_rlx_ir::DType::F32);
        Ok(Some(ctx.wrap(out, out_shape)))
    }
}

/// Single-token MLA decode over a latent KV cache (see the module docs).
#[derive(Debug, Clone)]
pub struct MlaAttnDecodeStage {
    pub spec: MlaAttnPrefillSpec,
    pub layer_idx: usize,
    pub kv_out: std::sync::Arc<std::sync::Mutex<Vec<mahbot_rlx_ir::HirNodeId>>>,
}

impl MlaAttnDecodeStage {
    pub fn new(
        spec: MlaAttnPrefillSpec,
        layer_idx: usize,
        kv_out: std::sync::Arc<std::sync::Mutex<Vec<mahbot_rlx_ir::HirNodeId>>>,
    ) -> Self {
        Self {
            spec,
            layer_idx,
            kv_out,
        }
    }

    /// Floats cached per token per layer: `kv_lora_rank + qk_rope_head_dim`.
    pub fn latent_dim(&self) -> usize {
        self.spec.kv_lora_rank + self.spec.qk_rope_head_dim
    }
}

impl BlockStage for MlaAttnDecodeStage {
    fn emit(&self, ctx: &mut FlowCtx<'_>, input: FlowValue) -> Result<Option<FlowValue>> {
        let spec = &self.spec;
        let nh = spec.num_heads;
        let nope = spec.qk_nope_head_dim;
        let rope = spec.qk_rope_head_dim;
        let vh = spec.v_head_dim;
        let kv_lora = spec.kv_lora_rank;
        let lat = kv_lora + rope;

        let b = input.shape.dim(0).unwrap_static();
        let s = input.shape.dim(1).unwrap_static();
        anyhow::ensure!(
            s == 1,
            "MlaAttnDecodeStage: one token per step, got seq {s}"
        );
        let bi = b as i64;
        let (nhi, nopei, vhi) = (nh as i64, nope as i64, vh as i64);

        let decode = ctx
            .state
            .decode
            .clone()
            .ok_or_else(|| anyhow::anyhow!("MlaAttnDecodeStage requires BindDecodeInputs"))?;
        let past = decode.past_k.get(self.layer_idx).copied();
        let (cos, sin) = (decode.cos, decode.sin);

        let lp = &spec.prefix;
        load_params!(ctx, lp;
            kv_a_w  = "self_attn.kv_a_proj_with_mqa.weight" @ true;
            kv_a_ln = "self_attn.kv_a_layernorm.weight"     @ false;
            kv_b_w  = "self_attn.kv_b_proj.weight"          @ true;
        );
        let q_proj = match spec.q_lora_rank {
            Some(r) => QProj::Lora {
                q_a_w: ctx.load_matrix(&format!("{lp}.self_attn.q_a_proj.weight"), true)?,
                q_a_ln: ctx.load_matrix(&format!("{lp}.self_attn.q_a_layernorm.weight"), false)?,
                q_b_w: ctx.load_param(&format!("{lp}.self_attn.q_b_proj.weight"), true)?,
                zb_q: zero_beta_for(ctx, r),
            },
            None => QProj::Direct(ctx.load_matrix(&format!("{lp}.self_attn.q_proj.weight"), true)?),
        };
        let zb_kv = zero_beta_for(ctx, kv_lora);

        let mut gb = HirMut::new(ctx.hir());

        // ── Query, split into the absorbed (nope) and rotated (rope) parts ──
        let q = match q_proj {
            QProj::Lora {
                q_a_w,
                q_a_ln,
                q_b_w,
                zb_q,
            } => {
                let c_q = gb.mm(input.id, q_a_w);
                let c_q = gb.rms_norm(c_q, q_a_ln, zb_q, spec.eps);
                gb.mm(c_q, q_b_w)
            }
            QProj::Direct(q_w) => gb.mm(input.id, q_w),
        }; // [B, 1, nh·qk]
        let q3 = gb.reshape_(q, vec![bi, nhi, (nope + rope) as i64]); // [B, nh, qk]
        let q_nope = gb.narrow_(q3, 2, 0, nope);
        let q_rope = gb.narrow_(q3, 2, nope, rope);
        let q_rope = gb.reshape_(q_rope, vec![bi, 1, (nh * rope) as i64]);
        let q_rope = gb.rope_n_styled(q_rope, cos, sin, rope, rope, spec.rope_style);
        let q_rope = gb.reshape_(q_rope, vec![bi, nhi, rope as i64]);

        // `kv_b_proj` (loaded `[kv_lora, nh·(nope+vh)]`) split per head into W_UK `[nh, nope, kv_lora]` (pre-transposed for the query side) and W_UV `[nh, kv_lora, vh]`.
        let w3 = gb.reshape_(kv_b_w, vec![kv_lora as i64, nhi, nopei + vhi]);
        let w_uk = gb.narrow_(w3, 2, 0, nope);
        let w_uk = gb.transpose_(w_uk, vec![1, 2, 0]); // [nh, nope, kv_lora]
        let w_uv = gb.narrow_(w3, 2, nope, vh);
        let w_uv = gb.transpose_(w_uv, vec![1, 0, 2]); // [nh, kv_lora, vh]

        // Absorb W_UK: q_lat[h] = q_nope[h] · W_UK[h]ᵀ, batched over heads.
        let q_nope_h = gb.transpose_(q_nope, vec![1, 0, 2]); // [nh, B, nope]
        let q_lat = gb.mm(q_nope_h, w_uk); // [nh, B, kv_lora]
        let q_lat = gb.transpose_(q_lat, vec![1, 0, 2]); // [B, nh, kv_lora]
        let q_full = gb.concat_(vec![q_lat, q_rope], 2); // [B, nh, lat]
        let q_full = gb.reshape_(q_full, vec![bi, 1, (nh * lat) as i64]);

        // ── This token's latent row, appended to the cache ──
        let kv_a = gb.mm(input.id, kv_a_w); // [B, 1, kv_lora + rope]
        let c_kv = gb.narrow_(kv_a, 2, 0, kv_lora);
        let c_kv = gb.rms_norm(c_kv, kv_a_ln, zb_kv, spec.eps);
        let k_r = gb.narrow_(kv_a, 2, kv_lora, rope);
        let k_r = gb.rope_n_styled(k_r, cos, sin, rope, rope, spec.rope_style);
        let row = gb.concat_(vec![c_kv, k_r], 2); // [B, 1, lat]
        let cache = match past {
            Some(p) => append_kv_row(&mut gb, p, row, 1, decode.past_len),
            None => row,
        };
        self.kv_out.lock().expect("kv out").push(cache);

        // ── MQA over the latent: K = cache, V = c_KV zero-padded to `lat` ──
        let v_lat = gb.narrow_(cache, 2, 0, kv_lora);
        let v_lat = gb.pad_(
            v_lat,
            vec![[0, 0], [0, 0], [0, rope]],
            PadMode::Constant(0.0),
        );
        let k_rep = repeat_kv(&mut gb, cache, 1, lat, nh);
        let v_rep = repeat_kv(&mut gb, v_lat, 1, lat, nh);
        // Scores keep the materialized form's scale (qk, not the latent width).
        let scale = spec
            .score_scale
            .unwrap_or(1.0 / ((nope + rope) as f32).sqrt());
        let attn_shape = shape::attention_shape(gb.shape(q_full));
        let o = gb.attention_kind_opts(
            q_full,
            k_rep,
            v_rep,
            nh,
            lat,
            MaskKind::None,
            attn_shape,
            Some(scale),
            None,
        ); // [B, 1, nh·lat]

        // ── Un-absorb W_UV: out[h] = o_lat[h] · W_UV[h] ──
        let o = gb.reshape_(o, vec![bi, nhi, lat as i64]);
        let o_lat = gb.narrow_(o, 2, 0, kv_lora);
        let o_h = gb.transpose_(o_lat, vec![1, 0, 2]); // [nh, B, kv_lora]
        let out = gb.mm(o_h, w_uv); // [nh, B, vh]
        let out = gb.transpose_(out, vec![1, 0, 2]); // [B, nh, vh]
        let out = gb.reshape_(out, vec![bi, 1, (nh * vh) as i64]);

        let out_shape = mahbot_rlx_ir::Shape::new(&[b, 1, nh * vh], mahbot_rlx_ir::DType::F32);
        Ok(Some(ctx.wrap(out, out_shape)))
    }
}

/// A cached rank-1 zero vector of length `len`, for an RMSNorm beta slot.
fn zero_beta_for(ctx: &mut FlowCtx<'_>, len: usize) -> mahbot_rlx_ir::HirNodeId {
    let key = format!("__mla_zero_beta.{len}");
    if let Some(&id) = ctx.state.named.get(&key) {
        return id;
    }
    let id = ctx.synth_zeros(&key, len);
    ctx.state.named.insert(key, id);
    id
}
