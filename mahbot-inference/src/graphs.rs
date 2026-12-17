// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Graph assembly: one `ModelFlow` and one `LayerStage` per product graph, with shapes taken from the files.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, anyhow, bail};
use mahbot_rlx_flow::{BuiltModel, FlowCtx, FlowValue, LayerStage, ModelFlow, StageArtifacts};
use mahbot_rlx_ir::hir::HirGraphExt;
use mahbot_rlx_ir::op::{Activation, KvPack, MaskKind, PadMode};
use mahbot_rlx_ir::{DType, HirNodeId, Op, Shape};

use crate::device::Cache;
use crate::emit::{self, LoaderWeights, PairWeights};
use crate::loader::{Head, Lfm3Config, Lfm3Layer, Model, Pair};
use crate::readahead;
use crate::report::Stopwatch;

#[derive(Clone, Copy)]
pub struct BlkSpec {
    pub d: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rms: bool,
    pub gated: bool,
    pub qk_norm: bool,
    pub rope: bool,
    pub bias: bool,
    pub causal: bool,
    pub ls: bool,
    pub norm1: &'static str,
    pub norm2: &'static str,
    pub o_name: &'static str,
}

pub fn block(
    ctx: &mut FlowCtx<'_>,
    model: &Arc<Model>,
    p: &str,
    b: &BlkSpec,
    x: HirNodeId,
    m: usize,
    seq: usize,
    qkv_fused: bool,
    rope: Option<(HirNodeId, HirNodeId)>,
) -> Result<HirNodeId> {
    let h = if b.rms {
        let gamma = emit::f32_param(ctx, model, &format!("{p}.{}.weight", b.norm1), &[b.d])?;
        emit::rms_norm(ctx, x, gamma, b.eps, &[m, b.d])
    } else {
        let gamma = emit::f32_param(ctx, model, &format!("{p}.{}.weight", b.norm1), &[b.d])?;
        let beta = emit::f32_param(ctx, model, &format!("{p}.{}.bias", b.norm1), &[b.d])?;
        emit::ln(ctx, x, gamma, beta, b.eps)
    };

    let q3 = vec![(m / seq) as i64, seq as i64, (b.heads * b.head_dim) as i64];
    let kv3 = vec![
        (m / seq) as i64,
        seq as i64,
        (b.kv_heads * b.head_dim) as i64,
    ];

    let [q_mm, k_mm, v_mm] = if qkv_fused {
        emit::qkv_fused(
            ctx,
            &FlowValue::new(h, Shape::new(&[m, b.d], DType::F32)),
            p,
            [
                b.heads * b.head_dim,
                b.kv_heads * b.head_dim,
                b.kv_heads * b.head_dim,
            ],
        )?
    } else {
        emit::qkv(
            ctx,
            model,
            h,
            m,
            b.d,
            [
                &format!("{p}.attn_q.weight"),
                &format!("{p}.attn_k.weight"),
                &format!("{p}.attn_v.weight"),
            ],
        )?
    };

    let (q, k, v) = if b.bias {
        let bq = emit::f32_param(
            ctx,
            model,
            &format!("{p}.attn_q.bias"),
            &[1, b.heads * b.head_dim],
        )?;
        let q = emit::add(ctx, q_mm, bq);
        let bk = emit::f32_param(
            ctx,
            model,
            &format!("{p}.attn_k.bias"),
            &[1, b.kv_heads * b.head_dim],
        )?;
        let k = emit::add(ctx, k_mm, bk);
        let bv = emit::f32_param(
            ctx,
            model,
            &format!("{p}.attn_v.bias"),
            &[1, b.kv_heads * b.head_dim],
        )?;
        let v = emit::add(ctx, v_mm, bv);
        (q, k, v)
    } else {
        (q_mm, k_mm, v_mm)
    };

    let (q, k) = if b.qk_norm {
        let r = emit::reshape(ctx, q, &[(m * b.heads) as i64, b.head_dim as i64]);
        let gamma = emit::f32_param(
            ctx,
            model,
            &format!("{p}.attn_q_norm.weight"),
            &[b.head_dim],
        )?;
        let r = emit::rms_norm(ctx, r, gamma, b.eps, &[m * b.heads, b.head_dim]);
        let q = emit::reshape(ctx, r, &q3);
        let r = emit::reshape(ctx, k, &[(m * b.kv_heads) as i64, b.head_dim as i64]);
        let gamma = emit::f32_param(
            ctx,
            model,
            &format!("{p}.attn_k_norm.weight"),
            &[b.head_dim],
        )?;
        let r = emit::rms_norm(ctx, r, gamma, b.eps, &[m * b.kv_heads, b.head_dim]);
        let k = emit::reshape(ctx, r, &kv3);
        (q, k)
    } else {
        (emit::reshape(ctx, q, &q3), emit::reshape(ctx, k, &kv3))
    };
    let v = emit::reshape(ctx, v, &kv3);
    let (q, k) = if b.rope {
        let (c, s) = rope.ok_or_else(|| anyhow!("{p}: RoPE tables were not prepared"))?;
        (
            emit::h(ctx).rope(q, c, s, b.head_dim),
            emit::h(ctx).rope(k, c, s, b.head_dim),
        )
    } else {
        (q, k)
    };

    let q4 = emit::reshape(
        ctx,
        q,
        &[
            (m / seq) as i64,
            seq as i64,
            b.heads as i64,
            b.head_dim as i64,
        ],
    );
    let k4 = emit::reshape(
        ctx,
        k,
        &[
            (m / seq) as i64,
            seq as i64,
            b.kv_heads as i64,
            b.head_dim as i64,
        ],
    );
    let v4 = emit::reshape(
        ctx,
        v,
        &[
            (m / seq) as i64,
            seq as i64,
            b.kv_heads as i64,
            b.head_dim as i64,
        ],
    );
    let (q4, k4, v4) = if seq == 1 {
        let head_major_dims = |heads: usize| {
            [
                (m / seq) as i64,
                heads as i64,
                seq as i64,
                b.head_dim as i64,
            ]
        };
        (
            emit::reshape(ctx, q4, &head_major_dims(b.heads)),
            emit::reshape(ctx, k4, &head_major_dims(b.kv_heads)),
            emit::reshape(ctx, v4, &head_major_dims(b.kv_heads)),
        )
    } else {
        (
            emit::h(ctx).transpose_(q4, vec![0, 2, 1, 3]),
            emit::h(ctx).transpose_(k4, vec![0, 2, 1, 3]),
            emit::h(ctx).transpose_(v4, vec![0, 2, 1, 3]),
        )
    };
    let kind = if b.causal {
        MaskKind::Causal
    } else {
        MaskKind::None
    };
    let a = emit::attention(
        ctx,
        q4,
        k4,
        v4,
        b.heads,
        b.head_dim,
        kind,
        &[m / seq, b.heads, seq, b.head_dim],
    );
    let a = if seq == 1 {
        emit::reshape(ctx, a, &[m as i64, (b.heads * b.head_dim) as i64])
    } else {
        let a = emit::h(ctx).transpose_(a, vec![0, 2, 1, 3]);
        emit::reshape(ctx, a, &[m as i64, (b.heads * b.head_dim) as i64])
    };

    let w = emit::linear(
        ctx,
        &FlowValue::new(a, Shape::new(&[m, b.heads * b.head_dim], DType::F32)),
        &format!("{p}.{}", b.o_name),
    )?;
    let mut o = w.hir_id();
    if b.bias {
        let bb = emit::f32_param(ctx, model, &format!("{p}.attn_out.bias"), &[1, b.d])?;
        o = emit::add(ctx, o, bb);
    }
    if b.ls {
        let ls = emit::f32_param(ctx, model, &format!("{p}.ls1.weight"), &[1, b.d])?;
        o = emit::mul(ctx, o, ls);
    }
    let x = emit::add(ctx, x, o);

    let h = if b.rms {
        let gamma = emit::f32_param(ctx, model, &format!("{p}.{}.weight", b.norm2), &[b.d])?;
        emit::rms_norm(ctx, x, gamma, b.eps, &[m, b.d])
    } else {
        let gamma = emit::f32_param(ctx, model, &format!("{p}.{}.weight", b.norm2), &[b.d])?;
        let beta = emit::f32_param(ctx, model, &format!("{p}.{}.bias", b.norm2), &[b.d])?;
        emit::ln(ctx, x, gamma, beta, b.eps)
    };

    let f = if b.gated {
        let w = emit::linear(
            ctx,
            &FlowValue::new(h, Shape::new(&[m, b.d], DType::F32)),
            &format!("{p}.ffn_gate.weight"),
        )?;
        let gate = w.hir_id();
        let w = emit::linear(
            ctx,
            &FlowValue::new(h, Shape::new(&[m, b.d], DType::F32)),
            &format!("{p}.ffn_up.weight"),
        )?;
        let up = w.hir_id();
        let act = emit::silu(ctx, gate, &[m, b.ffn]);
        let act = emit::mul(ctx, act, up);
        let w = emit::linear(
            ctx,
            &FlowValue::new(act, Shape::new(&[m, b.ffn], DType::F32)),
            &format!("{p}.ffn_down.weight"),
        )?;
        w.hir_id()
    } else {
        let w = emit::linear(
            ctx,
            &FlowValue::new(h, Shape::new(&[m, b.d], DType::F32)),
            &format!("{p}.ffn_up.weight"),
        )?;
        let up = w.hir_id();
        let bb = emit::f32_param(ctx, model, &format!("{p}.ffn_up.bias"), &[1, b.ffn])?;
        let up = emit::add(ctx, up, bb);
        let act = emit::gelu(ctx, up, &[m, b.ffn]);
        let w = emit::linear(
            ctx,
            &FlowValue::new(act, Shape::new(&[m, b.ffn], DType::F32)),
            &format!("{p}.ffn_down.weight"),
        )?;
        let down = w.hir_id();
        let bb = emit::f32_param(ctx, model, &format!("{p}.ffn_down.bias"), &[1, b.d])?;
        emit::add(ctx, down, bb)
    };
    let f = if b.ls {
        let ls = emit::f32_param(ctx, model, &format!("{p}.ls2.weight"), &[1, b.d])?;
        emit::mul(ctx, f, ls)
    } else {
        f
    };
    let out = emit::add(ctx, x, f);
    Ok(out)
}

pub struct EncoderConvs {
    pub model: Arc<Model>,
    pub frames: usize,
    pub batch: usize,
}

impl LayerStage for EncoderConvs {
    fn name(&self) -> &str {
        "asr_audio_convs"
    }

    fn emit_layer(
        &self,
        ctx: &mut FlowCtx<'_>,
        input: FlowValue,
    ) -> Result<(FlowValue, StageArtifacts)> {
        let model = &self.model;
        let c = model.clip();
        let batch = self.batch.max(1);
        let mut x = input.hir_id();

        let mut cur_len = self.frames;
        let mut hh = c.mel_bins;
        for i in 1..=3usize {
            let name = format!("a.conv2d.{i}.weight");
            let p = model.plan(&name)?;
            let cout = p.dims[0];
            let w = emit::conv_param(ctx, model, &name)?;
            let b = emit::conv_bias(ctx, model, &format!("a.conv2d.{i}.bias"), cout)?;
            let conv_h = (hh + 2 - 3) / 2 + 1;
            cur_len = (cur_len + 2 - 3) / 2 + 1;
            let y = emit::h(ctx).conv2d(
                x,
                w,
                [3, 3],
                [2, 2],
                [1, 1],
                1,
                Shape::new(&[batch, cout, conv_h, cur_len], DType::F32),
            );
            let y = emit::add(ctx, y, b);
            let y = emit::gelu(ctx, y, &[batch, cout, conv_h, cur_len]);
            hh = conv_h;
            x = emit::reshape(
                ctx,
                y,
                &[batch as i64, cout as i64, hh as i64, cur_len as i64],
            );
        }
        let tokens = cur_len;
        let flat = flat_width(c.mel_bins);
        let t = emit::h(ctx).transpose_(x, vec![0, 3, 1, 2]);
        let t = emit::reshape(ctx, t, &[(batch * tokens) as i64, flat as i64]);
        let sh = Shape::new(&[batch * tokens, flat], DType::F32);
        Ok((
            FlowValue::new(t, sh.clone()),
            StageArtifacts::hidden_only(sh),
        ))
    }
}

pub struct EncoderTail {
    pub model: Arc<Model>,
    pub frames: usize,
    pub batch: usize,
    pub qkv_fused: bool,
}

impl EncoderTail {
    fn spec(&self) -> BlkSpec {
        let c = self.model.clip();
        BlkSpec {
            d: c.dim,
            ffn: c.ffn,
            heads: c.heads,
            kv_heads: c.heads,
            head_dim: c.head_dim,
            eps: c.eps,
            rms: false,
            gated: false,
            qk_norm: false,
            rope: false,
            bias: true,
            causal: false,
            ls: false,
            norm1: "ln1",
            norm2: "ln2",
            o_name: "attn_out.weight",
        }
    }
}

impl LayerStage for EncoderTail {
    fn name(&self) -> &str {
        "asr_audio_encoder"
    }

    fn emit_layer(
        &self,
        ctx: &mut FlowCtx<'_>,
        input: FlowValue,
    ) -> Result<(FlowValue, StageArtifacts)> {
        let model = &self.model;
        let c = model.clip();
        let batch = self.batch.max(1);
        let tokens = asr_tokens(self.frames);
        let m = batch * tokens;
        let flat = flat_width(c.mel_bins);

        let proj = emit::linear(
            ctx,
            &FlowValue::new(input.hir_id(), Shape::new(&[m, flat], DType::F32)),
            "a.conv_out.weight",
        )?;
        let h = proj.hir_id();
        let pos = emit::prefix_param(
            ctx,
            model,
            "a.position_embd.weight",
            &[tokens, c.dim],
            tokens * c.dim,
        )?;
        let mut x = if batch == 1 {
            emit::add(ctx, h, pos)
        } else {
            let h = emit::reshape(ctx, h, &[batch as i64, tokens as i64, c.dim as i64]);
            let h = emit::add(ctx, h, pos);
            emit::reshape(ctx, h, &[m as i64, c.dim as i64])
        };

        let spec = self.spec();
        for i in 0..c.layers {
            x = block(
                ctx,
                model,
                &format!("a.blk.{i}"),
                &spec,
                x,
                m,
                tokens,
                self.qkv_fused,
                None,
            )?;
        }
        let gamma = emit::f32_param(ctx, model, "a.post_ln.weight", &[c.dim])?;
        let beta = emit::f32_param(ctx, model, "a.post_ln.bias", &[c.dim])?;
        let out = emit::ln(ctx, x, gamma, beta, c.eps);
        let sh = Shape::new(&[m, c.dim], DType::F32);
        Ok((
            FlowValue::new(out, sh.clone()),
            StageArtifacts::hidden_only(sh),
        ))
    }
}

pub fn asr_encoder(model: Arc<Model>, frames: usize, batch: usize) -> Result<BuiltModel> {
    let c = model.clip().clone();
    let batch = batch.max(1);
    let mut weights = LoaderWeights::new(model.clone());
    let qkv_fused = fuse_projection(&mut weights, c.layers, "a.", &QKV_PARTS, "qkv")?;
    let flow = ModelFlow::new(format!("asr_enc_{frames}x{batch}"))
        .with_profile(profile())
        .input(
            "mel",
            Shape::new(&[batch, 1, c.mel_bins, frames], DType::F32),
        )
        .layer_stage(EncoderConvs {
            model: model.clone(),
            frames,
            batch,
        })
        .layer_stage(EncoderTail {
            model,
            frames,
            batch,
            qkv_fused,
        })
        .output("tokens");
    flow.build(&mut weights).map_err(Into::into)
}

pub fn asr_encoder_front(model: Arc<Model>, frames: usize) -> Result<BuiltModel> {
    let c = model.clip().clone();
    let mut weights = LoaderWeights::new(model.clone());
    let flow = ModelFlow::new(format!("asr_conv_{frames}"))
        .with_profile(profile())
        .input("mel", Shape::new(&[1, 1, c.mel_bins, frames], DType::F32))
        .layer_stage(EncoderConvs {
            model,
            frames,
            batch: 1,
        })
        .output("flat");
    flow.build(&mut weights).map_err(Into::into)
}

pub fn asr_encoder_tail(model: Arc<Model>, frames: usize, batch: usize) -> Result<BuiltModel> {
    let c = model.clip().clone();
    let flat = flat_width(c.mel_bins);
    let mut weights = LoaderWeights::new(model.clone());
    let qkv_fused = fuse_projection(&mut weights, c.layers, "a.", &QKV_PARTS, "qkv")?;
    let flow = ModelFlow::new(format!("asr_tail_{frames}x{batch}"))
        .with_profile(profile())
        .input(
            "flat",
            Shape::new(&[batch.max(1) * asr_tokens(frames), flat], DType::F32),
        )
        .layer_stage(EncoderTail {
            model,
            frames,
            batch,
            qkv_fused,
        })
        .output("tokens");
    flow.build(&mut weights).map_err(Into::into)
}

pub struct ProjectorStage {
    pub model: Arc<Model>,
    pub tokens: usize,
}

impl LayerStage for ProjectorStage {
    fn name(&self) -> &str {
        "asr_projector"
    }

    fn emit_layer(
        &self,
        ctx: &mut FlowCtx<'_>,
        input: FlowValue,
    ) -> Result<(FlowValue, StageArtifacts)> {
        let model = &self.model;
        let dim = model.clip().dim;
        let out_dim = model.clip().projection_dim;
        let m = self.tokens;

        let h = emit::linear(
            ctx,
            &FlowValue::new(input.hir_id(), Shape::new(&[m, dim], DType::F32)),
            "mm.a.mlp.1.weight",
        )?;
        let b = emit::f32_param(ctx, model, "mm.a.mlp.1.bias", &[1, dim])?;
        let h = emit::add(ctx, h.hir_id(), b);
        let h = emit::gelu(ctx, h, &[m, dim]);
        let out = emit::linear(
            ctx,
            &FlowValue::new(h, Shape::new(&[m, dim], DType::F32)),
            "mm.a.mlp.2.weight",
        )?;
        let b = emit::f32_param(ctx, model, "mm.a.mlp.2.bias", &[1, out_dim])?;
        let out = emit::add(ctx, out.hir_id(), b);
        let sh = Shape::new(&[m, out_dim], DType::F32);
        Ok((
            FlowValue::new(out, sh.clone()),
            StageArtifacts::hidden_only(sh),
        ))
    }
}

pub fn profile() -> mahbot_rlx_flow::CompileProfile {
    let mut p = mahbot_rlx_flow::CompileProfile::encoder();
    p.fusion.policy = mahbot_rlx_flow::FusionPolicyKind::Direct;
    p
}

pub fn compile_encoder(built: BuiltModel) -> Result<Compiled> {
    static FUSION_SCOPE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _scope = FUSION_SCOPE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let _fusions =
        mahbot_rlx_ir::env::RuntimeOverrides::install([("RLX_NO_WEIGHT_CONCAT_FUSION", "1")]);
    Compiled::new(built)
}

pub struct BodyStateStage {
    pub model: Arc<Model>,
    pub m: usize,
    /// Pieces sharing this pass: the `m` rows are `group` pieces of `m / group` rows each, each with
    /// its own attention and its own last-row logits, and every weight multiply sees all `m` rows at
    /// once — one dequantised image of the weight for the whole group. One is a single piece, and
    /// that path is the graph it always was.
    pub group: usize,
    pub prefix: usize,
    pub layers: std::ops::Range<usize>,
    pub masked: bool,
    pub row_first: bool,
    pub head: bool,
    pub plane_cache: bool,
    pub lane_cache: bool,
    pub packed_feed: bool,
    pub fuse: AttentionFuse,
    pub fused_gate_up: bool,
}

#[derive(Clone, Copy, Debug)]
pub enum AttentionFuse {
    Separate,
    Qk,
    Qkv,
}

impl AttentionFuse {
    pub fn plan(self) -> Option<(&'static [&'static str], &'static str)> {
        match self {
            Self::Separate => None,
            Self::Qk => Some((&QK_PARTS, "qk")),
            Self::Qkv => Some((&QKV_PARTS, "qkv")),
        }
    }
}

impl LayerStage for BodyStateStage {
    fn name(&self) -> &str {
        "body_state"
    }

    fn emit_layer(
        &self,
        ctx: &mut FlowCtx<'_>,
        input: FlowValue,
    ) -> Result<(FlowValue, StageArtifacts)> {
        let model = &self.model;
        let cfg = model.config().clone();
        let (m, pre) = (self.m, self.prefix);
        let pieces = self.group;
        assert!(
            pieces > 0 && m % pieces == 0,
            "{m} rows do not divide into {pieces} pieces"
        );
        assert!(
            pieces == 1 || !(self.masked || self.plane_cache || self.row_first || self.packed_feed),
            "a group of pieces is a prompt pass, not a masked, cached or row-first one"
        );
        let seq = m / pieces;
        assert!(
            !self.plane_cache || (self.masked && self.row_first),
            "a plane cache needs a mask and the row-first layout \
             (plane_cache = true, masked = {}, row_first = {})",
            self.masked,
            self.row_first
        );
        assert!(
            !self.lane_cache || (self.plane_cache && self.masked),
            "a lane cache is a masked plane cache (plane_cache = {}, masked = {})",
            self.plane_cache,
            self.masked
        );
        let (d, nh, nkv, hd) = (cfg.d, cfg.heads, cfg.kv_heads, cfg.head_dim);
        let hkv = nkv * hd;
        let layers = self.layers.len();
        let eps = cfg.eps;
        let out_rows = m;

        let (cos, sin) = (
            emit::h(ctx).input("cos", Shape::new(&[seq, hd / 2], DType::F32)),
            emit::h(ctx).input("sin", Shape::new(&[seq, hd / 2], DType::F32)),
        );
        let mask = self.masked.then(|| {
            let dims: [usize; 2] = if self.lane_cache {
                [m, pre + 1]
            } else {
                [1, pre + m]
            };
            emit::h(ctx).input("mask", Shape::new(&dims, DType::F32))
        });
        let plane_in: Option<Vec<(HirNodeId, HirNodeId)>> = self.plane_cache.then(|| {
            let shape = if self.lane_cache {
                Shape::new(&[m, pre + 1, hkv], DType::F32)
            } else {
                Shape::new(&[plane_rows(pre, m), hkv], DType::F32)
            };
            (0..layers)
                .map(|gi| {
                    (
                        emit::h(ctx).input(format!("k{gi}"), shape.clone()),
                        emit::h(ctx).input(format!("v{gi}"), shape.clone()),
                    )
                })
                .collect()
        });
        let kv_in = if plane_in.is_some() {
            None
        } else if pre > 0 {
            let shape = if self.packed_feed && m > 1 && pre % m == 0 {
                Shape::new(&[pre / m, m * layers * hkv], DType::F32)
            } else if self.row_first {
                Shape::new(&[pre, layers, hkv], DType::F32)
            } else {
                Shape::new(&[layers, pre, hkv], DType::F32)
            };
            Some((
                emit::h(ctx).input("kpre", shape.clone()),
                emit::h(ctx).input("vpre", shape),
            ))
        } else {
            None
        };
        let kv_in = kv_in.map(|(kp, vp)| {
            if self.packed_feed && m > 1 && pre % m == 0 {
                (
                    emit::reshape(ctx, kp, &[pre as i64, layers as i64, hkv as i64]),
                    emit::reshape(ctx, vp, &[pre as i64, layers as i64, hkv as i64]),
                )
            } else {
                (kp, vp)
            }
        });
        let kv_in = kv_in.map(|(kp, vp)| {
            if self.row_first {
                (
                    emit::h(ctx).transpose_(kp, vec![1, 0, 2]),
                    emit::h(ctx).transpose_(vp, vec![1, 0, 2]),
                )
            } else {
                (kp, vp)
            }
        });

        let mut x = input.hir_id();
        let mut k_next: Vec<HirNodeId> = Vec::with_capacity(layers);
        let mut v_next: Vec<HirNodeId> = Vec::with_capacity(layers);
        for (gi, i) in self.layers.clone().enumerate() {
            let p = format!("blk.{i}");
            let gamma = emit::f32_param(ctx, model, &format!("{p}.attn_norm.weight"), &[d])?;
            let h = emit::rms_norm(ctx, x, gamma, eps, &[m, d]);
            let lc = |x: HirNodeId| FlowValue::new(x, Shape::new(&[m, d], DType::F32));
            let (q, k, v) = match self.fuse {
                AttentionFuse::Qkv => {
                    let [q, k, v] = emit::qkv_fused(ctx, &lc(h), &p, [nh * hd, hkv, hkv])?;
                    (
                        FlowValue::new(q, Shape::new(&[m, nh * hd], DType::F32)),
                        FlowValue::new(k, Shape::new(&[m, hkv], DType::F32)),
                        FlowValue::new(v, Shape::new(&[m, hkv], DType::F32)),
                    )
                }
                AttentionFuse::Qk => {
                    let [q, k] =
                        emit::linear_fused(ctx, &lc(h), &format!("{p}.qk.fused"), [nh * hd, hkv])?;
                    (
                        FlowValue::new(q, Shape::new(&[m, nh * hd], DType::F32)),
                        FlowValue::new(k, Shape::new(&[m, hkv], DType::F32)),
                        emit::linear(ctx, &lc(h), &format!("{p}.attn_v.weight"))?,
                    )
                }
                AttentionFuse::Separate => (
                    emit::linear(ctx, &lc(h), &format!("{p}.attn_q.weight"))?,
                    emit::linear(ctx, &lc(h), &format!("{p}.attn_k.weight"))?,
                    emit::linear(ctx, &lc(h), &format!("{p}.attn_v.weight"))?,
                ),
            };

            let q3 = vec![pieces as i64, seq as i64, (nh * hd) as i64];
            let kv3 = vec![pieces as i64, seq as i64, hkv as i64];
            let r = emit::reshape(ctx, q.hir_id(), &[(m * nh) as i64, hd as i64]);
            let g = emit::f32_param(ctx, model, &format!("{p}.attn_q_norm.weight"), &[hd])?;
            let r = emit::rms_norm(ctx, r, g, eps, &[m * nh, hd]);
            let q = emit::reshape(ctx, r, &q3);
            let q = emit::h(ctx).rope(q, cos, sin, hd);
            let r = emit::reshape(ctx, k.hir_id(), &[(m * nkv) as i64, hd as i64]);
            let g = emit::f32_param(ctx, model, &format!("{p}.attn_k_norm.weight"), &[hd])?;
            let r = emit::rms_norm(ctx, r, g, eps, &[m * nkv, hd]);
            let k = emit::reshape(ctx, r, &kv3);
            let k = emit::h(ctx).rope(k, cos, sin, hd);
            let v = emit::reshape(ctx, v.hir_id(), &kv3);

            let (q4, k4, v4) = if self.lane_cache {
                (
                    emit::reshape(ctx, q, &[m as i64, 1, nh as i64, hd as i64]),
                    emit::reshape(ctx, k, &[m as i64, 1, nkv as i64, hd as i64]),
                    emit::reshape(ctx, v, &[m as i64, 1, nkv as i64, hd as i64]),
                )
            } else if plane_in.is_some() {
                (
                    emit::reshape(ctx, q, &[1, m as i64, nh as i64, hd as i64]),
                    emit::reshape(ctx, k, &[1, m as i64, nkv as i64, hd as i64]),
                    emit::reshape(ctx, v, &[1, m as i64, nkv as i64, hd as i64]),
                )
            } else {
                (
                    head_major(ctx, q, pieces, seq, nh, hd),
                    head_major(ctx, k, pieces, seq, nkv, hd),
                    head_major(ctx, v, pieces, seq, nkv, hd),
                )
            };
            let rows = plane_in.as_ref().map(|_| {
                (
                    emit::reshape(ctx, k4, &[m as i64, hkv as i64]),
                    emit::reshape(ctx, v4, &[m as i64, hkv as i64]),
                )
            });
            let (k_all, v_all) = if let (Some(planes), Some((k_row, v_row))) = (&plane_in, rows) {
                let (kp, vp) = planes[gi];
                if self.lane_cache {
                    let k = emit::reshape(ctx, k_row, &[m as i64, 1, hkv as i64]);
                    let v = emit::reshape(ctx, v_row, &[m as i64, 1, hkv as i64]);
                    let k_app = emit::h(ctx).kv_append(kp, k, 1, pre);
                    let v_app = emit::h(ctx).kv_append(vp, v, 1, pre);
                    (
                        emit::reshape(
                            ctx,
                            k_app,
                            &[m as i64, (pre + 1) as i64, nkv as i64, hd as i64],
                        ),
                        emit::reshape(
                            ctx,
                            v_app,
                            &[m as i64, (pre + 1) as i64, nkv as i64, hd as i64],
                        ),
                    )
                } else if m == 1 {
                    let k_app = emit::h(ctx).kv_append(kp, k_row, 0, pre);
                    let v_app = emit::h(ctx).kv_append(vp, v_row, 0, pre);
                    (
                        emit::reshape(ctx, k_app, &[1, (pre + m) as i64, nkv as i64, hd as i64]),
                        emit::reshape(ctx, v_app, &[1, (pre + m) as i64, nkv as i64, hd as i64]),
                    )
                } else {
                    let kp = emit::reshape(ctx, kp, &[1, pre as i64, nkv as i64, hd as i64]);
                    let vp = emit::reshape(ctx, vp, &[1, pre as i64, nkv as i64, hd as i64]);
                    (
                        emit::h(ctx).concat_(vec![kp, k4], 1),
                        emit::h(ctx).concat_(vec![vp, v4], 1),
                    )
                }
            } else {
                match kv_in {
                    Some((kp, vp)) => {
                        let kpq = kv_prefix(ctx, kp, gi, pre, nkv, hd);
                        let vpq = kv_prefix(ctx, vp, gi, pre, nkv, hd);
                        (
                            emit::h(ctx).concat_(vec![kpq, k4], 2),
                            emit::h(ctx).concat_(vec![vpq, v4], 2),
                        )
                    }
                    None => (k4, v4),
                }
            };
            let sh = if self.lane_cache {
                Shape::new(&[m, 1, nh, hd], DType::F32)
            } else if plane_in.is_some() {
                Shape::new(&[1, m, nh, hd], DType::F32)
            } else {
                Shape::new(&[pieces, nh, seq, hd], DType::F32)
            };
            let a = if let Some(mk) = mask {
                emit::h(ctx).attention(q4, k_all, v_all, mk, nh, hd, sh)
            } else {
                emit::h(ctx).attention_kind(q4, k_all, v_all, nh, hd, MaskKind::Causal, sh)
            };
            let a = if plane_in.is_some() {
                emit::reshape(ctx, a, &[m as i64, (nh * hd) as i64])
            } else {
                let a = emit::h(ctx).transpose_(a, vec![0, 2, 1, 3]);
                emit::reshape(ctx, a, &[m as i64, (nh * hd) as i64])
            };
            let o = emit::linear(
                ctx,
                &FlowValue::new(a, Shape::new(&[m, nh * hd], DType::F32)),
                &format!("{p}.attn_output.weight"),
            )?;
            x = emit::add(ctx, x, o.hir_id());

            let gamma = emit::f32_param(ctx, model, &format!("{p}.ffn_norm.weight"), &[d])?;
            let h = emit::rms_norm(ctx, x, gamma, eps, &[m, d]);
            let (gate, up) = if self.fused_gate_up {
                let [g, u] = emit::linear_fused(
                    ctx,
                    &lc(h),
                    &format!("{p}.gate_up.fused"),
                    [cfg.ffn, cfg.ffn],
                )?;
                (
                    FlowValue::new(g, Shape::new(&[m, cfg.ffn], DType::F32)),
                    FlowValue::new(u, Shape::new(&[m, cfg.ffn], DType::F32)),
                )
            } else {
                (
                    emit::linear(ctx, &lc(h), &format!("{p}.ffn_gate.weight"))?,
                    emit::linear(ctx, &lc(h), &format!("{p}.ffn_up.weight"))?,
                )
            };
            let act = emit::silu(ctx, gate.hir_id(), &[m, cfg.ffn]);
            let act = emit::mul(ctx, act, up.hir_id());
            let down = emit::linear(
                ctx,
                &FlowValue::new(act, Shape::new(&[m, cfg.ffn], DType::F32)),
                &format!("{p}.ffn_down.weight"),
            )?;
            x = emit::add(ctx, x, down.hir_id());

            if let Some((k_row, v_row)) = rows {
                k_next.push(k_row);
                v_next.push(v_row);
            } else if pieces > 1 {
                k_next.push(kv_pieces(ctx, k4, pieces, seq, nkv, hd));
                v_next.push(kv_pieces(ctx, v4, pieces, seq, nkv, hd));
            } else {
                k_next.push(kv_tail(ctx, k4, 0, out_rows, nkv, hd));
                v_next.push(kv_tail(ctx, v4, 0, out_rows, nkv, hd));
            }
        }
        if plane_in.is_some() {
            for (gi, id) in k_next.iter().enumerate() {
                ctx.publish_side_output(
                    format!("knew{gi}"),
                    &FlowValue::new(*id, Shape::new(&[m, hkv], DType::F32)),
                );
            }
            for (gi, id) in v_next.iter().enumerate() {
                ctx.publish_side_output(
                    format!("vnew{gi}"),
                    &FlowValue::new(*id, Shape::new(&[m, hkv], DType::F32)),
                );
            }
        } else if pieces > 1 {
            // A piece's keys are one contiguous block of rows: `[pieces, layers, seq, hkv]`.
            let k = emit::h(ctx).concat_(k_next, 1);
            let v = emit::h(ctx).concat_(v_next, 1);
            let dims = [pieces as i64, layers as i64, seq as i64, hkv as i64];
            let shape = Shape::new(&[pieces, layers, seq, hkv], DType::F32);
            let k = emit::reshape(ctx, k, &dims);
            let v = emit::reshape(ctx, v, &dims);
            ctx.publish_side_output("kpre", &FlowValue::new(k, shape.clone()));
            ctx.publish_side_output("vpre", &FlowValue::new(v, shape));
        } else {
            let packed = self.packed_feed && out_rows > 1;
            let kv_shape = if packed {
                Shape::new(&[1, out_rows * layers * hkv], DType::F32)
            } else if self.row_first && out_rows > 1 {
                Shape::new(&[out_rows, layers, hkv], DType::F32)
            } else {
                Shape::new(&[layers, out_rows, hkv], DType::F32)
            };
            let k_out = emit::h(ctx).concat_(k_next, 0);
            let v_out = emit::h(ctx).concat_(v_next, 0);
            let (k_out, v_out) = if self.row_first && out_rows > 1 {
                let k = emit::h(ctx).transpose_(k_out, vec![2, 0, 1, 3]);
                let v = emit::h(ctx).transpose_(v_out, vec![2, 0, 1, 3]);
                (
                    emit::reshape(ctx, k, &[out_rows as i64, layers as i64, hkv as i64]),
                    emit::reshape(ctx, v, &[out_rows as i64, layers as i64, hkv as i64]),
                )
            } else {
                (k_out, v_out)
            };
            let (k_out, v_out) = if packed {
                (
                    emit::reshape(ctx, k_out, &[1, (out_rows * layers * hkv) as i64]),
                    emit::reshape(ctx, v_out, &[1, (out_rows * layers * hkv) as i64]),
                )
            } else {
                (k_out, v_out)
            };
            ctx.publish_side_output("kpre", &FlowValue::new(k_out, kv_shape.clone()));
            ctx.publish_side_output("vpre", &FlowValue::new(v_out, kv_shape));
        }

        let x = if self.layers.end == cfg.layers {
            let gamma = emit::f32_param(ctx, model, "output_norm.weight", &[d])?;
            emit::rms_norm(ctx, x, gamma, eps, &[m, d])
        } else {
            x
        };
        let sh = Shape::new(&[m, d], DType::F32);
        if self.head {
            let (name, vocab) = match cfg.head {
                Head::Separate { name, vocab } => (name, vocab),
                Head::Tied { table, vocab } => (table, vocab),
            };
            let (out, out_rows) = if pieces > 1 {
                // One row of logits per piece, each through a multiply of its own: the head is the
                // one place a greedy choice could flip, so no two pieces share a multiply here.
                let mut rows: Vec<HirNodeId> = Vec::with_capacity(pieces);
                for piece in 0..pieces {
                    let row = emit::narrow(ctx, x, 0, piece * seq + seq - 1, 1);
                    let one = emit::linear(
                        ctx,
                        &FlowValue::new(row, Shape::new(&[1, d], DType::F32)),
                        name,
                    )?;
                    rows.push(one.hir_id());
                }
                (emit::h(ctx).concat_(rows, 0), pieces)
            } else {
                let last_only = m > 1 && !self.plane_cache;
                let (xh, hs) = if last_only {
                    (
                        emit::narrow(ctx, x, 0, m - 1, 1),
                        Shape::new(&[1, d], DType::F32),
                    )
                } else {
                    (x, Shape::new(&[m, d], DType::F32))
                };
                let out = emit::linear(ctx, &FlowValue::new(xh, hs), name)?;
                (out.hir_id(), if last_only { 1 } else { m })
            };
            ctx.publish_side_output(
                "logits",
                &FlowValue::new(out, Shape::new(&[out_rows, vocab], DType::F32)),
            );
        }
        Ok((
            FlowValue::new(x, sh.clone()),
            StageArtifacts::hidden_only(sh),
        ))
    }
}

const QKV_PARTS: [&str; 3] = ["attn_q", "attn_k", "attn_v"];

const QK_PARTS: [&str; 2] = ["attn_q", "attn_k"];

const GATE_UP_PARTS: [&str; 2] = ["ffn_gate", "ffn_up"];

pub fn fuse_projection(
    weights: &mut LoaderWeights,
    layers: usize,
    prefix: &str,
    parts: &[&str],
    joined: &str,
) -> Result<bool> {
    for i in 0..layers {
        let keys: Vec<String> = parts
            .iter()
            .map(|p| format!("{prefix}blk.{i}.{p}.weight"))
            .collect();
        let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        if !weights.fuse_packed(&format!("{prefix}blk.{i}.{joined}.fused"), &refs)? {
            return Ok(false);
        }
    }
    Ok(true)
}

pub fn fuse_gate_up(weights: &mut LoaderWeights, layers: usize, prefix: &str) -> Result<bool> {
    fuse_projection(weights, layers, prefix, &GATE_UP_PARTS, "gate_up")
}

fn fuse_layer_projections(
    weights: &mut LoaderWeights,
    layers: usize,
) -> Result<(AttentionFuse, bool)> {
    let mut fuse = AttentionFuse::Separate;
    for form in [AttentionFuse::Qkv, AttentionFuse::Qk] {
        if let Some((parts, joined)) = form.plan()
            && fuse_projection(weights, layers, "", parts, joined)?
        {
            fuse = form;
            break;
        }
    }
    let gate_up = fuse_gate_up(weights, layers, "")?;
    Ok((fuse, gate_up))
}

/// A prompt's rows through the body with the head on the last row of each piece: the recognition
/// prompt pass (`pieces` in one pass) and synthesis's talker prompt (`pieces` 1) both come from
/// here, and the graph carries `pieces` blocks of `rows` rows each.
pub fn body_new_rows_head_chain(
    model: Arc<Model>,
    rows: usize,
    pieces: usize,
    prefix: usize,
    head: bool,
) -> Result<BuiltModel> {
    let cfg = model.config().clone();
    let m = rows * pieces;
    let mut weights = LoaderWeights::new(model.clone());
    let (fuse, fused_gate_up) = fuse_layer_projections(&mut weights, cfg.layers)?;
    let flow = ModelFlow::new(format!("body_rows_{rows}x{pieces}_p{prefix}_h{head}"))
        .with_profile(profile())
        .input("x", Shape::new(&[m, cfg.d], DType::F32))
        .layer_stage(BodyStateStage {
            model,
            m,
            group: pieces,
            prefix,
            layers: 0..cfg.layers,
            masked: false,
            row_first: false,
            head,
            plane_cache: false,
            lane_cache: false,
            packed_feed: false,
            fuse,
            fused_gate_up,
        })
        .output("hidden");
    flow.build(&mut weights).map_err(Into::into)
}

pub fn projector_chain(pair: Arc<Pair>, tokens: usize) -> Result<BuiltModel> {
    let dim = pair.sound.clip().dim;
    let mut weights = PairWeights::new(pair.body.clone(), pair.sound.clone());
    let flow = ModelFlow::new(format!("projector_{tokens}"))
        .with_profile(profile())
        .input("features", Shape::new(&[tokens, dim], DType::F32))
        .layer_stage(ProjectorStage {
            model: pair.sound.clone(),
            tokens,
        })
        .output("x");
    flow.build(&mut weights).map_err(Into::into)
}

pub fn body_capacity_chain_planes(model: Arc<Model>, capacity: usize) -> Result<BuiltModel> {
    body_planes_graph(model, capacity, 1, false)
}

pub fn body_capacity_chain_planes_rows(
    model: Arc<Model>,
    capacity: usize,
    rows: usize,
) -> Result<BuiltModel> {
    body_planes_graph(model, capacity, rows, false)
}

pub fn body_lanes_chain_planes(
    model: Arc<Model>,
    capacity: usize,
    lanes: usize,
) -> Result<BuiltModel> {
    body_planes_graph(model, capacity, lanes, true)
}

fn body_planes_graph(
    model: Arc<Model>,
    capacity: usize,
    rows: usize,
    lane_cache: bool,
) -> Result<BuiltModel> {
    let cfg = model.config().clone();
    let mut weights = LoaderWeights::new(model.clone());
    let (fuse, fused_gate_up) = fuse_layer_projections(&mut weights, cfg.layers)?;
    let flow = ModelFlow::new(format!("body_capacity_planes_{capacity}_{rows}"))
        .with_profile(profile())
        .input("x", Shape::new(&[rows, cfg.d], DType::F32))
        .layer_stage(BodyStateStage {
            model,
            m: rows,
            group: 1,
            prefix: capacity,
            layers: 0..cfg.layers,
            masked: true,
            row_first: true,
            head: true,
            plane_cache: true,
            lane_cache,
            packed_feed: false,
            fuse,
            fused_gate_up,
        })
        .output("hidden");
    flow.build(&mut weights).map_err(Into::into)
}

/// The graph and compile-report name of a prompt-chunk build: the full-cache form omits the
/// bound, a bounded cache names it.
pub(crate) fn lfm3_prompt_name(rows: usize, capacity: usize, bound: usize) -> String {
    if bound == capacity {
        format!("lfm3_chunk_{rows}_{capacity}")
    } else {
        format!("lfm3_chunk_{rows}_{capacity}_k{bound}")
    }
}

/// The graph and compile-report name of a step build.
pub(crate) fn lfm3_step_name(capacity: usize, bound: usize) -> String {
    if bound == capacity {
        format!("lfm3_step_{capacity}")
    } else {
        format!("lfm3_step_{capacity}_k{bound}")
    }
}

/// One part of the generation family's prompt pass: `rows` rows at some position, every layer's
/// keys and values for those rows, and the convolution layers' state blocks after them, published
/// beside the resident key/value planes and convolution states the caller feeds in. The position
/// enters through the rotation tables and the masks, so one compiled graph serves every part of
/// the same length. Whole-context planes keep at most `bound` rows of the call's `capacity`-row
/// context.
pub fn lfm3_prompt_chunk(
    model: Arc<Model>,
    rows: usize,
    capacity: usize,
    bound: usize,
    cache: Cache,
    capture: bool,
) -> Result<BuiltModel> {
    let mut weights = LoaderWeights::new(model.clone());
    let flow = ModelFlow::new(lfm3_prompt_name(rows, capacity, bound))
        .with_profile(profile())
        .input("x", Shape::new(&[rows, model.lfm3().d], DType::F32))
        .layer_stage(Lfm3Stage {
            plan: Lfm3Plan::of_chunk(model.lfm3())?,
            model,
            rows,
            pass: Lfm3Pass::Chunk,
            capacity,
            bound,
            cache,
            capture,
        })
        .output("hidden");
    flow.build(&mut weights).map_err(Into::into)
}

/// The generation head on its own: the final row's output norm and the tied vocabulary table.
pub fn lfm3_head(model: Arc<Model>) -> Result<BuiltModel> {
    let mut weights = LoaderWeights::new(model.clone());
    let flow = ModelFlow::new("lfm3_head")
        .with_profile(profile())
        .input("x", Shape::new(&[1, model.lfm3().d], DType::F32))
        .layer_stage(Lfm3HeadStage { model })
        .output("logits");
    flow.build(&mut weights).map_err(Into::into)
}

/// One decode step: a single row against the resident key/value planes and state blocks, publishing
/// the row and block each plane and block takes next, holding the full `capacity`-row context.
pub fn lfm3_step(model: Arc<Model>, capacity: usize) -> Result<BuiltModel> {
    lfm3_step_with(model, capacity, capacity, crate::device::cache()?)
}

/// One decode step keeping at most `bound` whole-context rows of the call's `capacity`-row context.
pub fn lfm3_step_with(
    model: Arc<Model>,
    capacity: usize,
    bound: usize,
    cache: Cache,
) -> Result<BuiltModel> {
    lfm3_step_capture(model, capacity, bound, cache, false)
}

/// One decode step, optionally publishing the per-token mixing rows and half-cache raw key/value
/// rows a stored prefix captures.
pub(crate) fn lfm3_step_capture(
    model: Arc<Model>,
    capacity: usize,
    bound: usize,
    cache: Cache,
    capture: bool,
) -> Result<BuiltModel> {
    let mut weights = LoaderWeights::new(model.clone());
    let flow = ModelFlow::new(lfm3_step_name(capacity, bound))
        .with_profile(profile())
        .input("x", Shape::new(&[1, model.lfm3().d], DType::F32))
        .layer_stage(Lfm3Stage {
            plan: Lfm3Plan::of(model.lfm3())?,
            model,
            rows: 1,
            pass: Lfm3Pass::Step,
            capacity,
            bound,
            cache,
            capture,
        })
        .output("hidden");
    flow.build(&mut weights).map_err(Into::into)
}

pub const CACHE_BUCKET: usize = 128;

pub fn plane_feed_moves(layers: usize) -> usize {
    2 * layers
}

pub fn plane_step_reads(layers: usize) -> [usize; 2] {
    [0, plane_step_logits(layers)]
}

pub fn plane_step_logits(layers: usize) -> usize {
    1 + plane_feed_moves(layers)
}

pub fn plane_step_outputs(layers: usize) -> usize {
    plane_feed_moves(layers) + 2
}

pub fn plane_rows(capacity: usize, rows: usize) -> usize {
    capacity + usize::from(rows == 1)
}

/// The slots a resident plane keeps: a whole-context plane keeps at most `bound` rows of the
/// call's context, while a windowed plane keeps the ring of `min(capacity, window + 1)` slots a
/// query can still show and the slot the step overwrites.
pub(crate) fn resident_slots(capacity: usize, bound: usize, window: Option<usize>) -> usize {
    match window {
        None => bound.min(capacity),
        Some(w) => capacity.min(w + 1),
    }
}

/// The rows a resident plane holds: its slots and the append's scratch row after them, which every
/// step mask marks visible.
pub(crate) fn resident_rows(capacity: usize, bound: usize, window: Option<usize>) -> usize {
    resident_slots(capacity, bound, window) + 1
}

/// The slots a resident plane keeps for a mask that reaches `window` keys back (`None`: the whole
/// context): the `window` keys one query can still show plus the slot the step overwrites, which
/// holds the key that has just left the window, and never more than the call has. The step's own key
/// waits in the scratch row after them. A position's row is its slot, so a plane this short wraps and
/// a step's key overwrites the one that just left.
pub fn ring_slots(capacity: usize, window: Option<usize>) -> usize {
    resident_slots(capacity, capacity, window)
}

/// The least rows a bounded whole-context cache can hold and still run: one sink and one recent
/// row. A call that cannot fit even this many rows is refused.
pub const MIN_BOUND_ROWS: usize = 2;

/// Rows of the whole-context cache kept at the head of the sequence — the attention sinks — before
/// the recent ring takes the rest.
pub(crate) const SINK_ROWS: usize = 64;

/// How a bounded whole-context cache lays its `bound` slots out: the first `sinks` positions stay,
/// the rest ring over the remaining `recent` slots. Every slot is compactly occupied once the
/// sequence reaches `bound`, so a bounded plane is scanned at its own short length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Retention {
    pub(crate) bound: usize,
    pub(crate) sinks: usize,
    pub(crate) recent: usize,
}

impl Retention {
    pub(crate) fn of(bound: usize) -> Self {
        let sinks = if bound >= 2 {
            SINK_ROWS.min(bound / 2).max(1)
        } else {
            0
        };
        Self {
            bound,
            sinks,
            recent: bound - sinks,
        }
    }

    /// A plain ring of `slots` rows, with no pinned sinks.
    pub(crate) fn ring(slots: usize) -> Self {
        Self {
            bound: slots,
            sinks: 0,
            recent: slots,
        }
    }

    /// The slot `position` occupies: the first `sinks` positions are pinned, the rest ring over the
    /// recent slots. While `position < bound` this is the position itself.
    pub(crate) fn slot(&self, position: usize) -> usize {
        if position < self.sinks || self.recent == 0 {
            position
        } else {
            self.sinks + (position - self.sinks) % self.recent
        }
    }

    /// The positions below the boundary `k` whose rows this layout still holds: every position
    /// while `k` fits the bound, otherwise the sinks and the most recent ring rows.
    pub(crate) fn positions(&self, k: usize) -> Vec<usize> {
        if k <= self.bound {
            return (0..k).collect();
        }
        let mut positions: Vec<usize> = (0..self.sinks).collect();
        positions.extend(k.saturating_sub(self.recent)..k);
        positions.sort_unstable();
        positions.dedup();
        positions
    }

    /// The position each of the bound slots holds after `written` positions, or `None` for an
    /// untouched slot. This is the inverse of [`Retention::slot`].
    pub(crate) fn slot_positions(&self, written: usize) -> Vec<Option<usize>> {
        (0..self.bound)
            .map(|slot| {
                if slot < self.sinks {
                    (slot < written).then_some(slot)
                } else if self.recent > 0 && slot < written {
                    Some(slot + ((written - 1 - slot) / self.recent) * self.recent)
                } else {
                    None
                }
            })
            .collect()
    }
}

/// The positions below the boundary `k` whose attention rows the call's retained layout still
/// holds.
pub(crate) fn retained_positions(
    k: usize,
    capacity: usize,
    bound: usize,
    window: Option<usize>,
) -> Vec<usize> {
    match window {
        Some(w) => (k.saturating_sub(w)..k).collect(),
        None => Retention::of(bound.min(capacity)).positions(k),
    }
}

/// The slot one position occupies in the call's plane layout.
pub(crate) fn retained_slot(
    position: usize,
    capacity: usize,
    bound: usize,
    window: Option<usize>,
) -> usize {
    match window {
        Some(_) => position % ring_slots(capacity, window),
        None => Retention::of(bound.min(capacity)).slot(position),
    }
}

/// The position each resident slot holds after `written` positions, or `None` for an untouched
/// slot: the inverse of the plane layout for both whole-context retention and the windowed ring.
pub(crate) fn resident_slot_positions(
    written: usize,
    capacity: usize,
    bound: usize,
    window: Option<usize>,
) -> Vec<Option<usize>> {
    let slots = resident_slots(capacity, bound, window);
    match window {
        None => Retention::of(slots).slot_positions(written),
        Some(_) => Retention::ring(slots).slot_positions(written),
    }
}

pub fn resident_mask(written: usize, capacity: usize) -> Vec<f32> {
    let mut mask = vec![0f32; capacity + 1];
    mask[..written].fill(1.0);
    mask[capacity] = 1.0;
    mask
}

pub(crate) fn plane_name(kind: &str, l: usize) -> String {
    format!("{kind}{l}")
}

fn plane_names(l: usize) -> [String; 2] {
    [plane_name("k", l), plane_name("v", l)]
}

/// Which pass a [`Lfm3Stage`] emits: one chunk of the prompt split, whose rows read and extend the
/// resident key/value planes and convolution states the caller feeds in, or one decode step, whose
/// single row lands on the same planes and blocks and publishes the next rows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lfm3Pass {
    Chunk,
    Step,
}

/// The generation family's stack. Every layer is a norm, a mixer (attention or short convolution), a
/// post-mixer norm on the branch and a residual, then the same shape again around a gated
/// feed-forward; a decode step ends with the head (the embedding table, preceded by its own norm),
/// while a prompt chunk publishes its last hidden row for the separate head graph.
///
/// In key visits — the denominator here, not seconds — a whole-context layer walks every key of a
/// row: `q` per row over a prompt pass of `q` rows, `k_s` at a decode step. A windowed layer walks
/// only the keys its mask keeps, and the mask is what states them. On the prompt pass the processor
/// walks blocks of `mahbot-rlx-cpu`'s `SCORE_BLOCK_ROWS` rows (`B` below), and the block starting at
/// row `b0` reads `[max(0, b0 - window), b1)`: each of its `rows` rows pays for that whole span, so
/// the block costs `rows·(rows + min(b0, window))` — a row costs the span itself, not a share of it.
/// At a decode step the processor reads from the mask's first visible key to the plane's end: a
/// windowed layer's span is `slots + 1` rows — its whole plane — or `slots` on the one step whose
/// overwritten slot is slot 0, with `slots = min(capacity, window + 1)`; a whole-context layer's
/// span is `k_s`. The graphics decode step walks the whole plane, short as it now is, and stands the
/// masked key dot down. The family is 24 layers: 11 attention (5 windowed at indices 4, 8, 12, 16
/// and 20, 6 whole-context) and 13 short convolutions that never touch the cache. So the windowed
/// layers' share of the attention key visits falls from
/// `5/11 ≈ 45.45%`, where every layer walks every key, to
/// `5·Σ_b rows_b·(rows_b + min(b0, window)) / (5·Σ_b … + 6·q²)` over one prompt pass — and at a
/// decode step `5·(slots + 1)/(5·(slots + 1) + 6·k_s)` — with `window = 256` and `B = 32`. A prompt
/// chunk's windowed layers read only their ring and the chunk's own keys, while the whole-context
/// layers read the bound's keys.
///
/// A plane holds only the rows its mask can still show, plus the append's scratch row: a
/// whole-context layer's `bound + 1`, a windowed layer's `min(capacity, window + 1) + 1` — one
/// ring of slots, so the key a step appends overwrites the key that just left the window and no
/// copy or shift ever moves a row. When the call's context does not fit, `bound` is smaller than
/// `capacity`: the sink-plus-recent rule pins the first `sinks` keys and rings the recent keys over
/// the remaining slots, compactly, so the plane is still scanned only at its own short length. A
/// plane is told its representation ([`PlaneForm`]): at eight bits
/// an element a context row costs `6 · 2 · 4 · (128 + 8) = 6,528` bytes, all of it in the six
/// whole-context layers plus the five windowed layers' rings of `min(capacity, window + 1) + 1`
/// rows; half width costs 12,288 and the exact 32-bit cache 24,576, and a device that cannot unpack
/// a half falls back to the last of those. Skipping a key the mask hides is exact — its weight is
/// zero — but a wrapped plane hands the visible addends to the sum in the plane's order rather than
/// the position's, so the rounding can move and a pinned answer with it; a call whose capacity is at
/// most `window + 1` never wraps. A bounded whole-context cache (`bound < capacity`) is the one
/// place keys are dropped by design: that is the measured trade, not a rounding difference.
pub struct Lfm3Stage {
    pub model: Arc<Model>,
    /// The one derivation of where each layer publishes and which plane or block it owns.
    pub plan: Lfm3Plan,
    /// Prompt-chunk rows, or 1 for a decode step.
    pub rows: usize,
    pub pass: Lfm3Pass,
    /// The positions the call can reach — its prompt and its generation together. A plane holds
    /// every row of them its mask can still show, and the append's scratch row on top of those.
    pub capacity: usize,
    /// The rows the whole-context layers keep: `capacity` for a full cache, or the bound the call
    /// fits when the context is larger than the call can hold. Windowed layers keep their ring.
    pub bound: usize,
    /// How the resident planes hold their elements: the step graph's planes use this; a prompt
    /// chunk graph is built with the same form (or wide for a half cache, whose chunk shows its
    /// keys in f32 and writes the half planes from the host).
    pub cache: Cache,
    /// Publish each short-convolution layer's per-token mixing rows as side outputs (`mix{block}`),
    /// after the plan's own sides and the chunk's `last` row: the prefix store rebuilds the
    /// convolution state at any token boundary from them. A prompt chunk and a decode step both
    /// publish them; a captured half-cache step also publishes its raw f32 key and value rows.
    pub capture: bool,
}

/// Elements sharing one packed scale. The block divides the head width, so a block never straddles a
/// head and a head's scales sit a fixed `head_dim` bytes after its first code.
pub const PACK_BLOCK: usize = 32;

/// How a resident plane holds its elements: the arena's 32-bit slot, half width, or eight bits an
/// element with one half scale a block. One choice a plane is told, and both sides of a cache share
/// it — the key and the value each carry their own scales, not their own representation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PlaneForm {
    pub dtype: DType,
    /// The plane's row width in the arena's own element unit: one element, or one byte.
    pub row_elems: usize,
    /// `Some` when the row is packed, and the block and head geometry it is packed in.
    pub pack: Option<KvPack>,
}

impl PlaneForm {
    pub fn of(cache: Cache, hkv: usize, head_dim: usize) -> Self {
        match cache {
            Cache::Wide => Self {
                dtype: DType::F32,
                row_elems: hkv,
                pack: None,
            },
            Cache::Half => Self {
                dtype: DType::F16,
                row_elems: hkv,
                pack: None,
            },
            Cache::Packed => {
                let pack = KvPack {
                    block: PACK_BLOCK,
                    head_dim,
                    kv_heads: hkv / head_dim,
                };
                Self {
                    dtype: DType::U8,
                    row_elems: pack.row_bytes(),
                    pack: Some(pack),
                }
            }
        }
    }
}

/// A plane that holds the arena's own f32 rows: `row_elems` elements wide, nothing packed.
fn wide_plane(row_elems: usize) -> PlaneForm {
    PlaneForm {
        dtype: DType::F32,
        row_elems,
        pack: None,
    }
}

/// Pack a run of f32 rows the way the plane holds them, each row through the one statement of the
/// pack, so the bytes are the ones a step's own kernel writes for the same row.
fn packed_rows(rows: &[f32], pack: KvPack) -> Result<Vec<u8>> {
    let per_row = pack.kv_heads * pack.head_dim;
    if !rows.len().is_multiple_of(per_row) {
        bail!(
            "a packed run of {} values is not whole {per_row}-element rows",
            rows.len()
        );
    }
    let mut out = vec![0u8; rows.len() / per_row * pack.row_bytes()];
    for (row, dst) in rows
        .chunks_exact(per_row)
        .zip(out.chunks_exact_mut(pack.row_bytes()))
    {
        mahbot_rlx_cpu::kv_pack::pack_row(pack, row, dst);
    }
    Ok(out)
}

/// The mask one decode step reads: every key its window still shows, and the append's scratch row
/// for the key being written. A position's row is its slot in the layer's ring, so a wrapped plane's
/// keys are the slots this marks — the plane's order, not the position's. The slot the step will be
/// copied onto still holds the key that just left the window, so it is masked out rather than read;
/// so is every slot the prompt did not fill. Without a window the ring is the whole plane and the
/// mask is [`resident_mask`] over the rows it is bounded to: the sink-plus-recent rule fills slots
/// `0..min(pos, bound)` compactly.
pub fn lfm3_step_mask(
    pos: usize,
    capacity: usize,
    bound: usize,
    window: Option<usize>,
) -> Vec<f32> {
    let Some(window) = window else {
        let slots = bound.min(capacity);
        return resident_mask(pos.min(slots), slots);
    };
    let slots = ring_slots(capacity, Some(window));
    let mut mask = vec![0f32; slots + 1];
    for p in pos.saturating_sub(window)..pos {
        mask[p % slots] = 1.0;
    }
    mask[slots] = 1.0;
    mask
}

/// The additive bias value a chunk's mask puts on every key a query cannot read. Finite so a
/// score over a zero plane stays finite, far enough down that the softmax weight is exactly zero.
pub const CHUNK_MASK_DROP: f32 = -1.0e30;

/// The bias mask a prompt chunk at `pos` reads over one attention class: `rows` query rows against
/// the resident plane's rows (the append's scratch row masked out) followed by the chunk's own
/// `rows` key rows. The shape is `[1, 1, rows, resident_rows(capacity, bound, window) + rows]`.
/// A query at row `qi` also reads the earlier rows of its own chunk (itself included), so for a
/// whole-context layer it can read up to `bound + qi + 1` keys even when `bound >= rows`; the
/// planes themselves stay bounded and the chunk's keys land in those slots when written back.
pub fn lfm3_chunk_mask(
    pos: usize,
    rows: usize,
    capacity: usize,
    bound: usize,
    window: Option<usize>,
) -> Vec<f32> {
    let plane_rows = resident_rows(capacity, bound, window);
    let slots = resident_slots(capacity, bound, window);
    let keys = plane_rows + rows;
    let mut mask = vec![CHUNK_MASK_DROP; rows * keys];
    for qi in 0..rows {
        let q = pos + qi;
        let row = &mut mask[qi * keys..(qi + 1) * keys];
        match window {
            None => {
                let held = pos.min(bound.min(capacity));
                row[..held].fill(0.0);
                let live = qi + 1;
                row[plane_rows..plane_rows + live].fill(0.0);
            }
            Some(w) => {
                for p in q.saturating_sub(w)..pos {
                    let slot = p % slots;
                    row[slot] = 0.0;
                }
                let first = qi.saturating_sub(w);
                row[plane_rows + first..plane_rows + qi + 1].fill(0.0);
            }
        }
    }
    mask
}

/// The whole layout of a pass's outputs: output 0 is the hidden rows, output 1 the logits, then the
/// side outputs this plan names in order, each layer's own among them.
pub struct Lfm3Plan {
    pub logits: usize,
    pub layers: Vec<Lfm3Sides>,
    /// The side outputs the pass publishes after the logits, in output order.
    pub side_outputs: Vec<String>,
    pub planes: usize,
    pub blocks: usize,
    /// The width one attention layer's keys occupy.
    pub hkv: usize,
    /// The elements one convolution layer's state block holds.
    pub state_elems: usize,
}

/// One layer's place in a pass's outputs and the plane or block the resident cache holds for it,
/// with the layer's own parameters: the emitter reads this and never the file's kinds again.
pub enum Lfm3Sides {
    Attention {
        kv_heads: usize,
        /// The keys the layer's mask reaches back, `None` for a whole-context layer.
        window: Option<usize>,
        k: usize,
        v: usize,
        plane: usize,
    },
    ShortConv {
        state: usize,
        block: usize,
    },
}

/// Rows of a resident plane zeroed per host write: bounds the zero-seed buffer independently of
/// the context capacity, so a long call does not allocate a capacity-sized zero image.
pub(crate) const ZERO_SEED_ROWS: usize = 1024;

/// The file-backed model-weight bytes of the graph just built on this thread.
pub(crate) fn built_weights_bytes(graph: &mahbot_rlx_ir::Graph) -> u64 {
    emit::built_weights_bytes(graph)
}

impl Lfm3Plan {
    /// The resident cache's bytes at a context capacity: each attention layer's key and value
    /// plane in the plane form's own representation — a windowed layer's ring stops at the
    /// window, a whole-context layer holds at most `bound` rows — and each short convolution's
    /// state block.
    pub fn state_bytes(&self, capacity: usize, bound: usize, form: PlaneForm) -> u64 {
        let row = (form.row_elems * form.dtype.size_bytes()) as u64;
        self.layers
            .iter()
            .map(|sides| match *sides {
                Lfm3Sides::Attention { window, .. } => {
                    2 * resident_rows(capacity, bound, window) as u64 * row
                }
                Lfm3Sides::ShortConv { .. } => self.state_elems as u64 * 4,
            })
            .sum()
    }

    /// Host-side bytes one prompt chunk needs at `capacity` and `bound`: its embedding rows, the
    /// four rotation tables, one bias mask per attention class, the side outputs and hidden rows
    /// read back from the chunk, the convolution state rows, the bounded zero-seed blocks used to
    /// clear resident planes and states, and the scratch one plane pair's write takes. Bounded by
    /// the chunk and [`ZERO_SEED_ROWS`], not by the prompt or capacity.
    pub fn host_prompt_bytes(
        &self,
        cfg: &Lfm3Config,
        rows: usize,
        capacity: usize,
        bound: usize,
        form: PlaneForm,
        capture: bool,
    ) -> u64 {
        let d = cfg.d;
        let half = cfg.rope_dim / 2;
        let embed = (rows * d * 4) as u64;
        let tables = (4 * rows * half * 4) as u64;
        let full_mask = if self
            .layers
            .iter()
            .any(|l| matches!(l, Lfm3Sides::Attention { window: None, .. }))
        {
            (rows * (resident_rows(capacity, bound, None) + rows) * 4) as u64
        } else {
            0
        };
        let window_mask = if self.layers.iter().any(|l| {
            matches!(
                l,
                Lfm3Sides::Attention {
                    window: Some(_),
                    ..
                }
            )
        }) {
            (rows * (resident_rows(capacity, bound, Some(cfg.window)) + rows) * 4) as u64
        } else {
            0
        };
        let row_bytes = form.row_elems * form.dtype.size_bytes();
        let readback = ((rows * d * 4) + 2 * self.planes * rows * row_bytes) as u64;
        let state = (self.blocks * self.state_elems * 4) as u64;
        let zero_seed = (ZERO_SEED_ROWS.min(resident_rows(capacity, bound, None)) * row_bytes
            + self.state_elems * 4) as u64;
        let scratch = (2 * rows * row_bytes) as u64;
        let captured = if capture {
            ((self.blocks + 1) * rows * d * 4) as u64
        } else {
            0
        };
        embed + tables + full_mask + window_mask + readback + state + zero_seed + scratch + captured
    }

    /// The processor's per-execution attention score scratch for a graph over `rows` query rows at
    /// `capacity` and `bound`: the largest block any layer books (one `[heads, rows, keys]` f32
    /// block for a prompt chunk's additive mask, one `[heads, 1, keys]` row for a decode step). The
    /// backend allocates this beside the arena and reuses it across layers; a graphics graph books
    /// its attention scratch inside the arena instead.
    pub fn cpu_attention_scratch(
        &self,
        cfg: &Lfm3Config,
        rows: usize,
        capacity: usize,
        bound: usize,
        chunk: bool,
    ) -> u64 {
        self.layers
            .iter()
            .filter_map(|sides| match *sides {
                Lfm3Sides::Attention { window, .. } => {
                    let plane = resident_rows(capacity, bound, window);
                    let keys = if chunk { plane + rows } else { plane };
                    Some((cfg.heads * rows * keys * 4) as u64)
                }
                Lfm3Sides::ShortConv { .. } => None,
            })
            .max()
            .unwrap_or(0)
    }

    /// The one derivation of the layout, refused when the file's attention layers disagree on the
    /// width of a key row: the resident planes hold one width, so a file that declares two is not
    /// something this cache can serve.
    pub fn of(cfg: &Lfm3Config) -> Result<Self> {
        Self::with_sides_base(cfg, 2)
    }

    /// A prompt chunk publishes no logits — the last chunk's row goes through the head graph — so
    /// its layer sides begin after the primary hidden output alone.
    pub fn of_chunk(cfg: &Lfm3Config) -> Result<Self> {
        Self::with_sides_base(cfg, 1)
    }

    /// The output indices of a captured step's per-block mixing rows, published after the step's
    /// layer sides.
    pub fn step_capture_mixes(&self) -> std::ops::Range<usize> {
        let base = 2 + self.side_outputs.len();
        base..base + self.blocks
    }

    /// The output indices of a captured step's raw half-cache key and value rows, published after
    /// the mixing rows.
    pub fn step_capture_raws(&self) -> std::ops::Range<usize> {
        let base = 2 + self.side_outputs.len() + self.blocks;
        base..base + 2 * self.planes
    }

    fn with_sides_base(cfg: &Lfm3Config, sides_base: usize) -> Result<Self> {
        let mut layers = Vec::with_capacity(cfg.kinds.len());
        let mut side_outputs = Vec::new();
        // The sides begin after the primary output and, where the pass publishes them, its logits.
        let (mut at, mut planes, mut blocks) = (sides_base, 0, 0);
        let mut hkv: Option<usize> = None;
        for (i, kind) in cfg.kinds.iter().enumerate() {
            match *kind {
                Lfm3Layer::Attention { kv_heads, windowed } => {
                    let width = kv_heads * cfg.head_dim;
                    match hkv {
                        Some(held) if held != width => bail!(
                            "layer {i} declares a {width}-element key row where an earlier \
                             attention layer declared {held}: the resident planes hold one width"
                        ),
                        _ => hkv = Some(width),
                    }
                    layers.push(Lfm3Sides::Attention {
                        kv_heads,
                        window: windowed.then_some(cfg.window),
                        k: at,
                        v: at + 1,
                        plane: planes,
                    });
                    side_outputs.push(format!("knew{i}"));
                    side_outputs.push(format!("vnew{i}"));
                    (at, planes) = (at + 2, planes + 1);
                }
                Lfm3Layer::ShortConv => {
                    layers.push(Lfm3Sides::ShortConv {
                        state: at,
                        block: blocks,
                    });
                    side_outputs.push(format!("snext{i}"));
                    (at, blocks) = (at + 1, blocks + 1);
                }
            }
        }
        Ok(Self {
            logits: 1,
            layers,
            side_outputs,
            planes,
            blocks,
            hkv: hkv.unwrap_or(0),
            state_elems: cfg.conv_width.saturating_sub(1) * cfg.d,
        })
    }
}

/// The short convolution of width `w` over `rows` rows of `full`, whose first `w - 1` rows are the
/// state it kept: `y[t][c] = sum_k w[c][k] * full[t + k][c]`, the causal convolution with the
/// padding the state supplies.
fn short_conv(
    ctx: &mut FlowCtx<'_>,
    full: HirNodeId,
    weight: HirNodeId,
    width: usize,
    rows: usize,
    d: usize,
) -> Result<HirNodeId> {
    let mut y: Option<HirNodeId> = None;
    for k in 0..width {
        let row = emit::narrow(ctx, full, 0, k, rows);
        // The kernel's file layout is `[channel][tap]`, so one tap is a column of the weight.
        let slice = emit::narrow(ctx, weight, 1, k, 1);
        let slice = emit::reshape(ctx, slice, &[1, d as i64]);
        let tap = emit::expand(ctx, slice, &[rows, d]);
        let term = emit::mul(ctx, row, tap);
        y = Some(match y {
            Some(acc) => emit::add(ctx, acc, term),
            None => term,
        });
    }
    y.ok_or_else(|| anyhow!("the short convolution's width {width} leaves no tap to sum"))
}

impl LayerStage for Lfm3Stage {
    fn name(&self) -> &str {
        "lfm3"
    }

    fn emit_layer(
        &self,
        ctx: &mut FlowCtx<'_>,
        input: FlowValue,
    ) -> Result<(FlowValue, StageArtifacts)> {
        let model = &self.model;
        let cfg = model.lfm3();
        let (d, nh, hd) = (cfg.d, cfg.heads, cfg.head_dim);
        let (rows, step) = (self.rows, self.pass == Lfm3Pass::Step);
        let chunk = self.pass == Lfm3Pass::Chunk;
        // A plane is told its width: the step's and the prompt chunk's resident planes are the
        // tensors here that may hold less than the arena's 32-bit slot.
        let form = PlaneForm::of(self.cache, self.plan.hkv, hd);
        let eps = cfg.eps;
        let half = cfg.rope_dim / 2;
        let (w, ffn) = (cfg.conv_width, cfg.ffn);
        let hidden = Shape::new(&[rows, d], DType::F32);
        let row = |x: HirNodeId| FlowValue::new(x, hidden.clone());

        // Both passes move with the position, so the tables are inputs: one row for a decode
        // step, one per row of a prompt chunk. Which divisors a class divides by is the config's
        // to say, in one place.
        let table = |ctx: &mut FlowCtx<'_>, windowed: bool| -> (HirNodeId, HirNodeId) {
            let class = if windowed { "swa" } else { "full" };
            let shape = Shape::new(&[rows, half], DType::F32);
            (
                emit::h(ctx).input(format!("cos_{class}"), shape.clone()),
                emit::h(ctx).input(format!("sin_{class}"), shape),
            )
        };
        let (cos_full, sin_full) = table(ctx, false);
        let (cos_swa, sin_swa) = table(ctx, true);
        // One mask per class, shared by the layers of the class. A decode step's masks are one
        // key-mask row over the plane's slots; a prompt chunk's are per-query bias rows over the
        // resident plane's rows plus the chunk's own rows (the append's scratch row included and
        // masked out).
        let masks = match self.pass {
            Lfm3Pass::Step => {
                let shape = |window| {
                    Shape::new(
                        &[1, resident_rows(self.capacity, self.bound, window)],
                        DType::F32,
                    )
                };
                Some((
                    emit::h(ctx).input("mask_global", shape(None)),
                    emit::h(ctx).input("mask_window", shape(Some(cfg.window))),
                ))
            }
            Lfm3Pass::Chunk => {
                let shape = |window| {
                    Shape::new(
                        &[
                            1,
                            1,
                            rows,
                            resident_rows(self.capacity, self.bound, window) + rows,
                        ],
                        DType::F32,
                    )
                };
                Some((
                    emit::h(ctx).input("mask_global", shape(None)),
                    emit::h(ctx).input("mask_window", shape(Some(cfg.window))),
                ))
            }
        };

        let mut x = input.hir_id();
        // One value per side output, in the plan's order; the plan names them when they are
        // published, so the emitter and the feeds cannot disagree about which is which.
        let mut sides: Vec<(HirNodeId, Shape)> = Vec::new();
        let mut mixes: Vec<(usize, HirNodeId)> = Vec::new();
        // A captured half-cache step publishes its pre-narrowing key and value rows, so a later
        // prefix restored into a wide prompt graph keeps f32 precision instead of the f16 copy.
        let mut raws: Vec<(usize, HirNodeId, HirNodeId)> = Vec::new();
        for (i, place) in self.plan.layers.iter().enumerate() {
            let p = format!("blk.{i}");
            let gamma = emit::f32_param(ctx, model, &format!("{p}.attn_norm.weight"), &[d])?;
            let h = emit::rms_norm(ctx, x, gamma, eps, &[rows, d]);
            let y = match *place {
                Lfm3Sides::Attention {
                    kv_heads,
                    window,
                    plane,
                    ..
                } => {
                    let hkv = kv_heads * hd;
                    let (cos, sin) = if window.is_some() {
                        (cos_swa, sin_swa)
                    } else {
                        (cos_full, sin_full)
                    };
                    let q = emit::linear(ctx, &row(h), &format!("{p}.attn_q.weight"))?;
                    let k = emit::linear(ctx, &row(h), &format!("{p}.attn_k.weight"))?;
                    let v = emit::linear(ctx, &row(h), &format!("{p}.attn_v.weight"))?;
                    let gate = emit::linear(ctx, &row(h), &format!("{p}.attn_gate.weight"))?;
                    // A per-head norm before the rotation, on queries and keys alike.
                    let norm = |ctx: &mut FlowCtx<'_>, x: &FlowValue, key: String, heads: usize| {
                        let gamma = emit::f32_param(ctx, model, &key, &[hd])?;
                        let r = emit::reshape(ctx, x.hir_id(), &[(rows * heads) as i64, hd as i64]);
                        Ok::<HirNodeId, anyhow::Error>(emit::rms_norm(
                            ctx,
                            r,
                            gamma,
                            eps,
                            &[rows * heads, hd],
                        ))
                    };
                    let q = norm(ctx, &q, format!("{p}.attn_q_norm.weight"), nh)?;
                    let k = norm(ctx, &k, format!("{p}.attn_k_norm.weight"), kv_heads)?;
                    // The rotation and the attention both read the flat `[1, rows, heads * head_dim]`
                    // spelling. A head-separated rank-four operand is ambiguous when the row count
                    // equals the head count, and the processor resolves that ambiguity heads-first:
                    // it would rotate and attend along the wrong axis, silently.
                    let rotated = |ctx: &mut FlowCtx<'_>, x: HirNodeId, heads: usize| {
                        let flat = emit::reshape(ctx, x, &[1, rows as i64, (heads * hd) as i64]);
                        emit::h(ctx).rope_n(flat, cos, sin, hd, cfg.rope_dim)
                    };
                    let q = rotated(ctx, q, nh);
                    let k = rotated(ctx, k, kv_heads);
                    let v = emit::reshape(ctx, v.hir_id(), &[1, rows as i64, hkv as i64]);
                    let (k_all, v_all, published) = if step {
                        if self.capture && form.dtype == DType::F16 {
                            raws.push((plane, k, v));
                        }
                        let ring = resident_slots(self.capacity, self.bound, window);
                        let held = Shape::new(
                            &[
                                1,
                                resident_rows(self.capacity, self.bound, window),
                                form.row_elems,
                            ],
                            form.dtype,
                        );
                        let held = |ctx: &mut FlowCtx<'_>, class: &str| {
                            emit::h(ctx).input(format!("{class}{plane}"), held.clone())
                        };
                        let (kp, vp) = (held(ctx, "k"), held(ctx, "v"));
                        // The appended row is converted once, as it is written: a narrower plane's
                        // append is a raw copy of the row's own bytes, so the row is narrowed or
                        // packed first.
                        let row = |ctx: &mut FlowCtx<'_>, x: HirNodeId| {
                            let row = emit::reshape(ctx, x, &[1, 1, hkv as i64]);
                            match form.pack {
                                Some(pack) => emit::h(ctx).kv_pack(
                                    row,
                                    pack,
                                    Shape::new(&[1, 1, form.row_elems], form.dtype),
                                ),
                                None if form.dtype == DType::F16 => {
                                    emit::h(ctx).cast(row, DType::F16)
                                }
                                None => row,
                            }
                        };
                        let k_row = row(ctx, k);
                        let v_row = row(ctx, v);
                        // The append lands on the scratch row after the ring; the step's feed then
                        // copies it to the slot its position addresses — the one slot this step's
                        // mask leaves out, which the next step marks. The feed's source is the row
                        // that was appended, so it moves at the plane's own width.
                        (
                            emit::h(ctx).kv_append(kp, k_row, 1, ring),
                            emit::h(ctx).kv_append(vp, v_row, 1, ring),
                            (k_row, v_row),
                        )
                    } else {
                        // A prompt chunk reads the resident plane — the append's scratch row
                        // included, which the mask hides — and appends the chunk's own rows after
                        // it. A packed plane is unpacked for the attention (each element the code
                        // times its block's scale), so the dense multi-row route can read it; the
                        // packed chunk rows stay published for the resident planes' next write.
                        let plane_rows = resident_rows(self.capacity, self.bound, window);
                        let held = Shape::new(&[1, plane_rows, form.row_elems], form.dtype);
                        let held = |ctx: &mut FlowCtx<'_>, class: &str| {
                            emit::h(ctx).input(format!("{class}{plane}"), held.clone())
                        };
                        let (kp, vp) = (held(ctx, "k"), held(ctx, "v"));
                        let convert = |ctx: &mut FlowCtx<'_>, x: HirNodeId| {
                            let flat = emit::reshape(ctx, x, &[1, rows as i64, hkv as i64]);
                            match form.pack {
                                Some(pack) => emit::h(ctx).kv_pack(
                                    flat,
                                    pack,
                                    Shape::new(&[1, rows, form.row_elems], DType::U8),
                                ),
                                None if form.dtype == DType::F16 => {
                                    emit::h(ctx).cast(flat, DType::F16)
                                }
                                None => flat,
                            }
                        };
                        let k_chunk = convert(ctx, k);
                        let v_chunk = convert(ctx, v);
                        let k_all = emit::h(ctx).concat_(vec![kp, k_chunk], 1);
                        let v_all = emit::h(ctx).concat_(vec![vp, v_chunk], 1);
                        match form.pack {
                            Some(pack) => {
                                let unpacked = Shape::new(&[1, plane_rows + rows, hkv], DType::F32);
                                (
                                    emit::h(ctx).kv_unpack(k_all, pack, unpacked.clone()),
                                    emit::h(ctx).kv_unpack(v_all, pack, unpacked),
                                    (k_chunk, v_chunk),
                                )
                            }
                            None => (k_all, v_all, (k, v)),
                        }
                    };
                    let shape = Shape::new(&[1, rows, nh * hd], DType::F32);
                    let a = match masks {
                        Some((global, windowed_mask)) => {
                            let mask = if window.is_some() {
                                windowed_mask
                            } else {
                                global
                            };
                            match form.pack {
                                Some(pack) if step => emit::h(ctx)
                                    .attention_packed(q, k_all, v_all, mask, nh, hd, pack, shape),
                                Some(_) => emit::h(ctx)
                                    .attention_bias(q, k_all, v_all, mask, nh, hd, shape),
                                None if step => {
                                    emit::h(ctx).attention(q, k_all, v_all, mask, nh, hd, shape)
                                }
                                None => emit::h(ctx)
                                    .attention_bias(q, k_all, v_all, mask, nh, hd, shape),
                            }
                        }
                        None => emit::h(ctx).attention_kind(
                            q,
                            k_all,
                            v_all,
                            nh,
                            hd,
                            window.map_or(MaskKind::Causal, MaskKind::SlidingWindow),
                            shape,
                        ),
                    };
                    // The gate is one value per query head, so it scales the head's answer and can
                    // never be folded into the output projection.
                    let g = emit::act(ctx, Activation::Sigmoid, gate.hir_id(), &[rows, nh]);
                    let g = emit::reshape(ctx, g, &[rows as i64, nh as i64, 1]);
                    let a = emit::reshape(ctx, a, &[rows as i64, nh as i64, hd as i64]);
                    let a = emit::mul(ctx, a, g);
                    let a = emit::reshape(ctx, a, &[rows as i64, (nh * hd) as i64]);
                    let row_shape = Shape::new(&[rows, form.row_elems], form.dtype);
                    let flat = [rows as i64, form.row_elems as i64];
                    sides.push((emit::reshape(ctx, published.0, &flat), row_shape.clone()));
                    sides.push((emit::reshape(ctx, published.1, &flat), row_shape));
                    emit::linear(
                        ctx,
                        &FlowValue::new(a, Shape::new(&[rows, nh * hd], DType::F32)),
                        &format!("{p}.attn_output.weight"),
                    )?
                    .hir_id()
                }
                Lfm3Sides::ShortConv { block, .. } => {
                    let proj =
                        emit::linear(ctx, &row(h), &format!("{p}.shortconv.in_proj.weight"))?;
                    let gate = emit::narrow(ctx, proj.hir_id(), 1, 0, d);
                    let scale = emit::narrow(ctx, proj.hir_id(), 1, d, d);
                    let value = emit::narrow(ctx, proj.hir_id(), 1, 2 * d, d);
                    let mixed = emit::mul(ctx, gate, value);
                    if self.capture {
                        mixes.push((block, mixed));
                    }
                    let kept = {
                        let held = emit::h(ctx)
                            .input(format!("s{block}"), Shape::new(&[w - 1, d], DType::F32));
                        emit::h(ctx).concat_(vec![held, mixed], 0)
                    };
                    let kernel = emit::f32_param(
                        ctx,
                        model,
                        &format!("{p}.shortconv.conv.weight"),
                        &[d, w],
                    )?;
                    let y = short_conv(ctx, kept, kernel, w, rows, d)?;
                    let y = emit::mul(ctx, y, scale);
                    sides.push((
                        emit::narrow(ctx, kept, 0, rows, w - 1),
                        Shape::new(&[w - 1, d], DType::F32),
                    ));
                    emit::linear(ctx, &row(y), &format!("{p}.shortconv.out_proj.weight"))?.hir_id()
                }
            };
            // The post-mixer norm is applied to the branch, before it joins the residual.
            let gamma =
                emit::f32_param(ctx, model, &format!("{p}.post_attention_norm.weight"), &[d])?;
            let y = emit::rms_norm(ctx, y, gamma, eps, &[rows, d]);
            x = emit::add(ctx, x, y);

            let gamma = emit::f32_param(ctx, model, &format!("{p}.ffn_norm.weight"), &[d])?;
            let h = emit::rms_norm(ctx, x, gamma, eps, &[rows, d]);
            let up = emit::linear(ctx, &row(h), &format!("{p}.ffn_up.weight"))?;
            let gate = emit::linear(ctx, &row(h), &format!("{p}.ffn_gate.weight"))?;
            let act = emit::silu(ctx, gate.hir_id(), &[rows, ffn]);
            let act = emit::mul(ctx, act, up.hir_id());
            let down = emit::linear(
                ctx,
                &FlowValue::new(act, Shape::new(&[rows, ffn], DType::F32)),
                &format!("{p}.ffn_down.weight"),
            )?;
            let gamma = emit::f32_param(ctx, model, &format!("{p}.post_ffw_norm.weight"), &[d])?;
            let down = emit::rms_norm(ctx, down.hir_id(), gamma, eps, &[rows, d]);
            x = emit::add(ctx, x, down);
        }
        // The decode step's head is the embedding table, and only the last row's logits are read.
        // A prompt chunk publishes the last row itself and leaves the head to its own graph, so an
        // intermediate chunk does not walk the vocabulary table.
        if step {
            let last = emit::narrow(ctx, x, 0, rows - 1, 1);
            let logits = lfm3_logits(ctx, model, last)?;
            ctx.publish_side_output(
                "logits",
                &FlowValue::new(logits, Shape::new(&[1, cfg.head.vocab()], DType::F32)),
            );
        }
        if self.plan.side_outputs.len() != sides.len() {
            bail!(
                "the plan names {} side outputs where the emitter produced {}",
                self.plan.side_outputs.len(),
                sides.len()
            );
        }
        for (name, (id, shape)) in self.plan.side_outputs.iter().zip(sides) {
            ctx.publish_side_output(name.clone(), &FlowValue::new(id, shape));
        }
        if chunk {
            let last = emit::narrow(ctx, x, 0, rows - 1, 1);
            let last = emit::reshape(ctx, last, &[1, d as i64]);
            ctx.publish_side_output(
                "last",
                &FlowValue::new(last, Shape::new(&[1, d], DType::F32)),
            );
        }
        if self.capture {
            mixes.sort_unstable_by_key(|&(block, _)| block);
            for (block, mixed) in mixes {
                ctx.publish_side_output(
                    format!("mix{block}"),
                    &FlowValue::new(mixed, Shape::new(&[rows, d], DType::F32)),
                );
            }
        }
        if !raws.is_empty() {
            raws.sort_unstable_by_key(|&(plane, _, _)| plane);
            let hkv = self.plan.hkv;
            let shape = Shape::new(&[1, hkv], DType::F32);
            for (plane, k, v) in raws {
                let k = emit::reshape(ctx, k, &[1, hkv as i64]);
                let v = emit::reshape(ctx, v, &[1, hkv as i64]);
                ctx.publish_side_output(format!("kraw{plane}"), &FlowValue::new(k, shape.clone()));
                ctx.publish_side_output(format!("vraw{plane}"), &FlowValue::new(v, shape.clone()));
            }
        }
        Ok((
            FlowValue::new(x, hidden.clone()),
            StageArtifacts::hidden_only(hidden),
        ))
    }
}

/// The generation head on one row: the output norm and the tied vocabulary table.
fn lfm3_logits(ctx: &mut FlowCtx<'_>, model: &Arc<Model>, row: HirNodeId) -> Result<HirNodeId> {
    let cfg = model.lfm3();
    let gamma = emit::f32_param(ctx, model, "output_norm.weight", &[cfg.d])?;
    let last = emit::rms_norm(ctx, row, gamma, cfg.eps, &[1, cfg.d]);
    let table = match cfg.head {
        Head::Tied { table, .. } | Head::Separate { name: table, .. } => table,
    };
    Ok(emit::linear(
        ctx,
        &FlowValue::new(last, Shape::new(&[1, cfg.d], DType::F32)),
        table,
    )?
    .hir_id())
}

/// The generation head: the output norm and the tied vocabulary table on one row.
pub struct Lfm3HeadStage {
    pub model: Arc<Model>,
}

impl LayerStage for Lfm3HeadStage {
    fn name(&self) -> &str {
        "lfm3_head"
    }

    fn emit_layer(
        &self,
        ctx: &mut FlowCtx<'_>,
        input: FlowValue,
    ) -> Result<(FlowValue, StageArtifacts)> {
        let cfg = self.model.lfm3();
        let logits = lfm3_logits(ctx, &self.model, input.hir_id())?;
        let logits_shape = Shape::new(&[1, cfg.head.vocab()], DType::F32);
        Ok((
            FlowValue::new(logits, logits_shape.clone()),
            StageArtifacts::hidden_only(logits_shape),
        ))
    }
}

pub struct SpeakerStage {
    pub model: Arc<Model>,
    pub frames: usize,
    pub out: usize,
}

fn speaker_conv(
    ctx: &mut FlowCtx<'_>,
    model: &Arc<Model>,
    name: &str,
    x: HirNodeId,
    c_out: usize,
    k: usize,
    dilation: usize,
    t: usize,
) -> Result<HirNodeId> {
    let pad = dilation * (k - 1) / 2;
    let x = emit::pad_axis(ctx, x, 4, 3, pad, pad, PadMode::Reflect);
    let w = emit::conv_param(ctx, model, &format!("{name}.weight"))?;
    let y = emit::conv2d_dilated(
        ctx,
        x,
        w,
        [1, k],
        [1, 1],
        [0, 0],
        [1, dilation],
        1,
        Shape::new(&[1, c_out, 1, t], DType::F32),
    );
    let b = emit::conv_bias(ctx, model, &format!("{name}.bias"), c_out)?;
    Ok(emit::add(ctx, y, b))
}

impl LayerStage for SpeakerStage {
    fn name(&self) -> &str {
        "speaker_encoder"
    }

    fn emit_layer(
        &self,
        ctx: &mut FlowCtx<'_>,
        input: FlowValue,
    ) -> Result<(FlowValue, StageArtifacts)> {
        let model = &self.model;
        let t = self.frames;
        let relu = |ctx: &mut FlowCtx<'_>, x, c| emit::act(ctx, Activation::Relu, x, &[1, c, 1, t]);

        let mut x = speaker_conv(ctx, model, "a.conv1d.0", input.hir_id(), 512, 5, 1, t)?;
        x = relu(ctx, x, 512);
        let mut block_out = Vec::new();
        for (bi, dilation) in [2usize, 3, 4].into_iter().enumerate() {
            let p = format!("a.blk.{}", bi + 1);
            let res = x;
            let mut h = speaker_conv(ctx, model, &format!("{p}.conv_pw1"), x, 512, 1, 1, t)?;
            h = relu(ctx, h, 512);
            let mut parts = Vec::new();
            let chunk = 64usize;
            for i in 0..8 {
                let part = emit::narrow(ctx, h, 1, i * chunk, chunk);
                if i == 0 {
                    parts.push(part);
                } else {
                    let part = if i == 1 {
                        part
                    } else {
                        emit::add(ctx, part, parts[i - 1])
                    };
                    let part = speaker_conv(
                        ctx,
                        model,
                        &format!("{p}.res2.{}", i - 1),
                        part,
                        chunk,
                        3,
                        dilation,
                        t,
                    )?;
                    parts.push(relu(ctx, part, chunk));
                }
            }
            let h = emit::h(ctx).concat_(parts, 1);
            let mut h = speaker_conv(ctx, model, &format!("{p}.conv_pw2"), h, 512, 1, 1, t)?;
            h = relu(ctx, h, 512);
            let mean = emit::h(ctx).mean(h, vec![2, 3], true);
            let se = speaker_conv(ctx, model, &format!("{p}.se_conv1"), mean, 128, 1, 1, 1)?;
            let se = emit::act(ctx, Activation::Relu, se, &[1, 128, 1, 1]);
            let se = speaker_conv(ctx, model, &format!("{p}.se_conv2"), se, 512, 1, 1, 1)?;
            let se = emit::act(ctx, Activation::Sigmoid, se, &[1, 512, 1, 1]);
            let se = emit::expand(ctx, se, &[1, 512, 1, t]);
            let h = emit::mul(ctx, h, se);
            x = emit::add(ctx, res, h);
            block_out.push(x);
        }
        let x = emit::h(ctx).concat_(block_out, 1);
        let x = speaker_conv(ctx, model, "a.conv_out", x, 1536, 1, 1, t)?;
        let x = relu(ctx, x, 1536);

        let mean = emit::h(ctx).mean(x, vec![2, 3], true);
        let sq = emit::mul(ctx, x, x);
        let ex2 = emit::h(ctx).mean(sq, vec![2, 3], true);
        let mm = emit::mul(ctx, mean, mean);
        let var = emit::sub(ctx, ex2, mm);
        let eps = emit::constant(ctx, &[1, 1536, 1, 1], 1e-8);
        let var = emit::add(ctx, var, eps);
        let std = emit::h(ctx).sqrt(var);
        let mean_b = emit::expand(ctx, mean, &[1, 1536, 1, t]);
        let std_b = emit::expand(ctx, std, &[1, 1536, 1, t]);
        let cat = emit::h(ctx).concat_(vec![x, mean_b, std_b], 1);
        let attn = speaker_conv(ctx, model, "a.asp_tdnn", cat, 128, 1, 1, t)?;
        let attn = relu(ctx, attn, 128);
        let attn = emit::act(ctx, Activation::Tanh, attn, &[1, 128, 1, t]);
        let attn = speaker_conv(ctx, model, "a.asp_attn", attn, 1536, 1, 1, t)?;
        let attn = emit::h(ctx).add_node(
            Op::Softmax { axis: 3 },
            vec![attn],
            Shape::new(&[1, 1536, 1, t], DType::F32),
        );
        let weighted = emit::mul(ctx, x, attn);
        let wmean = emit::h(ctx).sum(weighted, vec![3], true);
        let mean_b = emit::expand(ctx, wmean, &[1, 1536, 1, t]);
        let diff = emit::sub(ctx, x, mean_b);
        let diff2 = emit::mul(ctx, diff, diff);
        let weighted = emit::mul(ctx, diff2, attn);
        let wvar = emit::h(ctx).sum(weighted, vec![3], true);
        let wstd = emit::h(ctx).sqrt(wvar);
        let stats = emit::h(ctx).concat_(vec![wmean, wstd], 1);
        let out = self.out;
        let spk = speaker_conv(ctx, model, "mm.a.fc", stats, out, 1, 1, 1)?;
        let spk = emit::reshape(ctx, spk, &[1, out as i64]);
        let sh = Shape::new(&[1, out], DType::F32);
        Ok((
            FlowValue::new(spk, sh.clone()),
            StageArtifacts::hidden_only(sh),
        ))
    }
}

pub fn speaker_encoder(model: Arc<Model>, frames: usize, out: usize) -> Result<BuiltModel> {
    let mut weights = LoaderWeights::new(model.clone());
    let flow = ModelFlow::new(format!("speaker_{frames}"))
        .with_profile(profile())
        .input("mel", Shape::new(&[1, 128, 1, frames], DType::F32))
        .layer_stage(SpeakerStage { model, frames, out })
        .output("spk");
    flow.build(&mut weights).map_err(Into::into)
}

pub struct DacStage {
    pub model: Arc<Model>,
    pub frames: usize,
    pub stages: std::ops::Range<usize>,
}

pub const DAC_STAGES: usize = 8;

pub const DAC_UPSAMPLE: [(usize, usize, usize); 4] =
    [(16, 8, 768), (10, 5, 384), (8, 4, 192), (6, 3, 96)];

pub const DAC_UPSAMPLE_STAGE: usize = 3;

pub fn dac_stage_io(stage: usize, frames: usize) -> (usize, usize) {
    let l = match stage {
        0 => frames,
        1 => frames * 2,
        2 | 3 => frames * 4,
        4 => frames * 32,
        5 => frames * 160,
        6 => frames * 640,
        _ => frames * 1920,
    };
    let ch = match stage {
        0..=2 => 1024,
        3 => 1536,
        4 => 768,
        5 => 384,
        6 => 192,
        _ => 96,
    };
    (ch, l)
}

impl DacStage {
    fn conv_conv1d(
        &self,
        ctx: &mut FlowCtx<'_>,
        x: HirNodeId,
        name: &str,
        cout: usize,
        l: usize,
        k: usize,
        pad: usize,
        groups: usize,
        dilation: usize,
    ) -> Result<HirNodeId> {
        let w = emit::conv_param(ctx, &self.model, name)?;
        let nchw = emit::conv2d_dilated(
            ctx,
            x,
            w,
            [1, k],
            [1, 1],
            [0, pad],
            [1, dilation],
            groups,
            Shape::new(&[1, cout, 1, l], DType::F32),
        );
        Ok(nchw)
    }

    #[allow(clippy::too_many_arguments)]
    fn transpose_conv1d(
        &self,
        ctx: &mut FlowCtx<'_>,
        x: HirNodeId,
        name: &str,
        (_cin, cout): (usize, usize),
        l: usize,
        _k: usize,
        s: usize,
    ) -> Result<(HirNodeId, usize)> {
        let h_out = l * s;
        let (w, _, _, k) = emit::conv_transpose_param(ctx, &self.model, name)?;
        let full = (l - 1) * s + k;
        let y = emit::h(ctx).conv_transpose2d(
            x,
            w,
            [1, k],
            [1, s],
            [0, 0],
            [1, 1],
            [0, 0],
            1,
            Shape::new(&[1, cout, 1, full], DType::F32),
        );
        Ok((emit::narrow(ctx, y, 3, 0, h_out), h_out))
    }
}

impl LayerStage for DacStage {
    fn name(&self) -> &str {
        "tts_codec_dac"
    }

    fn emit_layer(
        &self,
        ctx: &mut FlowCtx<'_>,
        input: FlowValue,
    ) -> Result<(FlowValue, StageArtifacts)> {
        let model = &self.model;
        let (mut ch, mut l) = dac_stage_io(self.stages.start, self.frames);
        let mut cur = input.hir_id();

        for i in 0..2 {
            if !self.stages.contains(&i) {
                continue;
            }
            let p = format!("a.gen.wav.up.blk.{i}");
            let (cur_new, l_new) = self.transpose_conv1d(
                ctx,
                cur,
                &format!("{p}.conv.weight"),
                (1024, 1024),
                l,
                2,
                2,
            )?;
            cur = cur_new;
            l = l_new;
            let b = emit::conv_bias(ctx, model, &format!("{p}.conv.bias"), 1024)?;
            cur = emit::add(ctx, cur, b);

            let dw = emit::conv_param(ctx, model, &format!("{p}.dwconv.weight"))?;
            let dwb = emit::conv_bias(ctx, model, &format!("{p}.dwconv.bias"), 1024)?;
            let cur_pad = emit::pad_axis(
                ctx,
                cur,
                4,
                3,
                6,
                0,
                mahbot_rlx_ir::op::PadMode::Constant(0.0),
            );
            let d = emit::h(ctx).conv2d(
                cur_pad,
                dw,
                [1, 7],
                [1, 1],
                [0, 0],
                1024,
                Shape::new(&[1, 1024, 1, l], DType::F32),
            );
            let d = emit::add(ctx, d, dwb);
            let nw = emit::f32_param(ctx, model, &format!("{p}.norm.weight"), &[1024])?;
            let nb = emit::f32_param(ctx, model, &format!("{p}.norm.bias"), &[1024])?;
            let d = emit::h(ctx).layer_norm2d(d, nw, nb, 1e-6);
            let lc = emit::to_lc(ctx, d, 1024, l);
            let w = emit::linear(
                ctx,
                &FlowValue::new(lc, Shape::new(&[l, 1024], DType::F32)),
                &format!("{p}.pw1.weight"),
            )?;
            let h1 = w.hir_id();
            let b1 = emit::f32_param(ctx, model, &format!("{p}.pw1.bias"), &[1, 4096])?;
            let h1 = emit::add(ctx, h1, b1);
            let h1 = emit::gelu(ctx, h1, &[l, 4096]);
            let w = emit::linear(
                ctx,
                &FlowValue::new(h1, Shape::new(&[l, 4096], DType::F32)),
                &format!("{p}.pw2.weight"),
            )?;
            let h2 = w.hir_id();
            let b2 = emit::f32_param(ctx, model, &format!("{p}.pw2.bias"), &[1, 1024])?;
            let h2 = emit::add(ctx, h2, b2);
            let gam = emit::f32_param(ctx, model, &format!("{p}.gamma"), &[1, 1024, 1, 1])?;
            let h2 = emit::h(ctx).transpose_(h2, vec![1, 0]);
            let h2 = emit::reshape(ctx, h2, &[1, 1024, 1, l as i64]);
            let h2 = emit::mul(ctx, h2, gam);
            cur = emit::add(ctx, cur, h2);
        }

        if self.stages.contains(&2) {
            let e =
                self.conv_conv1d(ctx, cur, "a.gen.wav.dac.entry.weight", 1536, l, 7, 6, 1, 1)?;
            let eb = emit::conv_bias(ctx, model, "a.gen.wav.dac.entry.bias", 1536)?;
            cur = emit::add(ctx, e, eb);
            ch = 1536;
        }

        for (i, &(k, s, c_out)) in DAC_UPSAMPLE.iter().enumerate() {
            if !self.stages.contains(&(DAC_UPSAMPLE_STAGE + i)) {
                continue;
            }
            let p = format!("a.gen.wav.dac.blk.{i}");
            let a = emit::f32_param(ctx, model, &format!("{p}.snake.alpha"), &[1, ch, 1, 1])?;
            let b = emit::f32_param(ctx, model, &format!("{p}.snake.beta"), &[1, ch, 1, 1])?;
            cur = emit::snake_beta(ctx, cur, a, b, ch, l);
            let (y, l_new) =
                self.transpose_conv1d(ctx, cur, &format!("{p}.conv.weight"), (ch, c_out), l, k, s)?;
            cur = y;
            l = l_new;
            let bias = emit::conv_bias(ctx, model, &format!("{p}.conv.bias"), c_out)?;
            cur = emit::add(ctx, cur, bias);

            for (r, dilation) in [1usize, 3, 9].into_iter().enumerate() {
                let rp = format!("{p}.res.{r}");
                let a1 =
                    emit::f32_param(ctx, model, &format!("{rp}.act1.alpha"), &[1, c_out, 1, 1])?;
                let b1 =
                    emit::f32_param(ctx, model, &format!("{rp}.act1.beta"), &[1, c_out, 1, 1])?;
                let a2 =
                    emit::f32_param(ctx, model, &format!("{rp}.act2.alpha"), &[1, c_out, 1, 1])?;
                let b2 =
                    emit::f32_param(ctx, model, &format!("{rp}.act2.beta"), &[1, c_out, 1, 1])?;
                let h1 = emit::snake_beta(ctx, cur, a1, b1, c_out, l);
                let c1 = self.conv_conv1d(
                    ctx,
                    h1,
                    &format!("{rp}.conv1.weight"),
                    c_out,
                    l,
                    7,
                    6 * dilation,
                    1,
                    dilation,
                )?;
                let bb = emit::conv_bias(ctx, model, &format!("{rp}.conv1.bias"), c_out)?;
                let h1 = emit::add(ctx, c1, bb);
                let h2 = emit::snake_beta(ctx, h1, a2, b2, c_out, l);
                let c2 =
                    self.conv_conv1d(ctx, h2, &format!("{rp}.conv2.weight"), c_out, l, 1, 0, 1, 1)?;
                let bb = emit::conv_bias(ctx, model, &format!("{rp}.conv2.bias"), c_out)?;
                let h2 = emit::add(ctx, c2, bb);
                cur = emit::add(ctx, cur, h2);
            }
            ch = c_out;
        }

        if !self.stages.contains(&7) {
            let sh = Shape::new(&[1, ch, 1, l], DType::F32);
            return Ok((
                FlowValue::new(cur, sh.clone()),
                StageArtifacts::hidden_only(sh),
            ));
        }

        let a = emit::f32_param(ctx, model, "a.gen.wav.dac.post_snake.alpha", &[1, ch, 1, 1])?;
        let b = emit::f32_param(ctx, model, "a.gen.wav.dac.post_snake.beta", &[1, ch, 1, 1])?;
        cur = emit::snake_beta(ctx, cur, a, b, ch, l);
        let out = self.conv_conv1d(ctx, cur, "a.gen.wav.dac.post_conv.weight", 1, l, 7, 6, 1, 1)?;
        let pb = emit::f32_param(ctx, model, "a.gen.wav.dac.post_conv.bias", &[1, 1, 1, 1])?;
        let out = emit::add(ctx, out, pb);
        let out = emit::h(ctx).add_node(
            mahbot_rlx_ir::Op::Clamp {
                min: -1.0,
                max: 1.0,
            },
            vec![out],
            Shape::new(&[1, 1, 1, l], DType::F32),
        );
        let sh = Shape::new(&[1, 1, 1, l], DType::F32);
        Ok((
            FlowValue::new(out, sh.clone()),
            StageArtifacts::hidden_only(sh),
        ))
    }
}

fn code_proj_in_node(
    ctx: &mut FlowCtx<'_>,
    model: &Arc<Model>,
    seq: HirNodeId,
    rows: usize,
    d_talker: usize,
    d_pred: usize,
) -> Result<HirNodeId> {
    if !model.has_code_proj_in() {
        return Ok(seq);
    }
    let proj = emit::linear(
        ctx,
        &FlowValue::new(seq, Shape::new(&[rows, d_talker], DType::F32)),
        "a.gen.code.proj_in.weight",
    )?;
    let b = emit::f32_param(ctx, model, "a.gen.code.proj_in.bias", &[1, d_pred])?;
    Ok(emit::add(ctx, proj.hir_id(), b))
}

pub fn code_predictor_steps(model: &Model) -> Result<usize> {
    Ok(model.plan("a.gen.code.head.weight")?.ggml_shape[2])
}

pub fn predictor_draw_seeds(
    seed: u64,
    draw_index: u64,
    steps: usize,
    top_k: usize,
    temperature: f32,
) -> Vec<u64> {
    if top_k == 1 || temperature <= 0.0 {
        return Vec::new();
    }
    (0..steps as u64).map(|k| seed + draw_index + k).collect()
}

pub fn code_predictor_cache(model: &Model) -> Result<(usize, usize, usize)> {
    let c = model.clip();
    let head_dim = model
        .plan("a.gen.code.blk.0.attn_q_norm.weight")?
        .ggml_shape[0];
    Ok((
        c.gen_layers.unwrap_or(0),
        c.gen_kv_heads.unwrap_or(0) * head_dim,
        head_dim,
    ))
}

struct PredictorBlocks {
    m: usize,
    d_pred: usize,
    nh: usize,
    nkv: usize,
    ffn: usize,
    eps: f32,
    blocks: usize,
    head_dim: usize,
    hkv: usize,
    capacity: usize,
}

#[allow(clippy::too_many_arguments)]
fn emit_predictor_blocks(
    ctx: &mut FlowCtx<'_>,
    model: &Arc<Model>,
    g: &PredictorBlocks,
    x: HirNodeId,
    cos: HirNodeId,
    sin: HirNodeId,
    mask: HirNodeId,
    k_planes: &mut [Option<HirNodeId>],
    v_planes: &mut [Option<HirNodeId>],
    pos: usize,
    fused: bool,
    fused_gate_up: bool,
) -> Result<HirNodeId> {
    let PredictorBlocks {
        m,
        d_pred,
        nh,
        nkv,
        ffn,
        eps,
        blocks,
        head_dim,
        hkv,
        capacity,
    } = *g;
    let mut x = x;
    for i in 0..blocks {
        let p = format!("a.gen.code.blk.{i}");
        let lc = |x: HirNodeId| FlowValue::new(x, Shape::new(&[m, d_pred], DType::F32));
        let gamma = emit::f32_param(ctx, model, &format!("{p}.ln1.weight"), &[d_pred])?;
        let h = emit::rms_norm(ctx, x, gamma, eps, &[m, d_pred]);
        let [q, k, v] = if fused {
            emit::qkv_fused(ctx, &lc(h), &p, [nh * head_dim, hkv, hkv])?
        } else {
            emit::qkv(
                ctx,
                model,
                h,
                m,
                d_pred,
                [
                    &format!("{p}.attn_q.weight"),
                    &format!("{p}.attn_k.weight"),
                    &format!("{p}.attn_v.weight"),
                ],
            )?
        };
        let q3 = vec![1, m as i64, (nh * head_dim) as i64];
        let kv3 = vec![1, m as i64, hkv as i64];
        let r = emit::reshape(ctx, q, &[(m * nh) as i64, head_dim as i64]);
        let gq = emit::f32_param(ctx, model, &format!("{p}.attn_q_norm.weight"), &[head_dim])?;
        let r = emit::rms_norm(ctx, r, gq, eps, &[m * nh, head_dim]);
        let q = emit::reshape(ctx, r, &q3);
        let r = emit::reshape(ctx, k, &[(m * nkv) as i64, head_dim as i64]);
        let gk = emit::f32_param(ctx, model, &format!("{p}.attn_k_norm.weight"), &[head_dim])?;
        let r = emit::rms_norm(ctx, r, gk, eps, &[m * nkv, head_dim]);
        let k = emit::reshape(ctx, r, &kv3);
        let q = emit::h(ctx).rope(q, cos, sin, head_dim);
        let k = emit::h(ctx).rope(k, cos, sin, head_dim);
        let q4 = emit::reshape(ctx, q, &[1, m as i64, nh as i64, head_dim as i64]);
        let k4 = emit::reshape(ctx, k, &[1, m as i64, nkv as i64, head_dim as i64]);
        let v4 = emit::reshape(ctx, v, &[1, m as i64, nkv as i64, head_dim as i64]);
        assert!(
            nh != 1,
            "rows-first attention keys the layout off Q's axis 1: one head would read \
             K/V with its sequence taken from dim 2"
        );
        let k_row = emit::reshape(ctx, k4, &[m as i64, hkv as i64]);
        let v_row = emit::reshape(ctx, v4, &[m as i64, hkv as i64]);
        let k_src = match k_planes[i] {
            Some(plane) => emit::h(ctx).kv_append(plane, k_row, 0, pos),
            None => {
                assert_eq!(pos, 0, "a block's cache plane is seeded at level 0");
                let zeros = emit::constant(ctx, &[capacity - m, hkv], 0.0);
                let plane = emit::h(ctx).concat_(vec![k_row, zeros], 0);
                k_planes[i] = Some(plane);
                k_row
            }
        };
        let v_src = match v_planes[i] {
            Some(plane) => emit::h(ctx).kv_append(plane, v_row, 0, pos),
            None => {
                assert_eq!(pos, 0, "a block's cache plane is seeded at level 0");
                let zeros = emit::constant(ctx, &[capacity - m, hkv], 0.0);
                let plane = emit::h(ctx).concat_(vec![v_row, zeros], 0);
                v_planes[i] = Some(plane);
                v_row
            }
        };
        let k_all = emit::reshape(
            ctx,
            k_src,
            &[1, (pos + m) as i64, nkv as i64, head_dim as i64],
        );
        let v_all = emit::reshape(
            ctx,
            v_src,
            &[1, (pos + m) as i64, nkv as i64, head_dim as i64],
        );
        let sh = Shape::new(&[1, m, nh, head_dim], DType::F32);
        let a = emit::h(ctx).attention(q4, k_all, v_all, mask, nh, head_dim, sh);
        let a = emit::reshape(ctx, a, &[m as i64, (nh * head_dim) as i64]);
        let o = emit::linear(
            ctx,
            &FlowValue::new(a, Shape::new(&[m, nh * head_dim], DType::F32)),
            &format!("{p}.attn_out.weight"),
        )?;
        x = emit::add(ctx, x, o.hir_id());

        let gamma = emit::f32_param(ctx, model, &format!("{p}.ln2.weight"), &[d_pred])?;
        let h = emit::rms_norm(ctx, x, gamma, eps, &[m, d_pred]);
        let (gate, up) = if fused_gate_up {
            let [g, u] =
                emit::linear_fused(ctx, &lc(h), &format!("{p}.gate_up.fused"), [ffn, ffn])?;
            (
                FlowValue::new(g, Shape::new(&[m, ffn], DType::F32)),
                FlowValue::new(u, Shape::new(&[m, ffn], DType::F32)),
            )
        } else {
            (
                emit::linear(ctx, &lc(h), &format!("{p}.ffn_gate.weight"))?,
                emit::linear(ctx, &lc(h), &format!("{p}.ffn_up.weight"))?,
            )
        };
        let act = emit::silu(ctx, gate.hir_id(), &[m, ffn]);
        let act = emit::mul(ctx, act, up.hir_id());
        let down = emit::linear(
            ctx,
            &FlowValue::new(act, Shape::new(&[m, ffn], DType::F32)),
            &format!("{p}.ffn_down.weight"),
        )?;
        x = emit::add(ctx, x, down.hir_id());
    }
    Ok(x)
}

pub const PREDICTOR_HEAD_WEIGHT: &str = "a.gen.code.head.weight";

fn f32_values(ctx: &mut FlowCtx<'_>, dims: &[usize], values: &[f32]) -> HirNodeId {
    assert_eq!(values.len(), dims.iter().product::<usize>());
    let mut data = Vec::with_capacity(values.len() * 4);
    for v in values {
        data.extend_from_slice(&v.to_le_bytes());
    }
    ctx.hir()
        .mir(Op::Constant { data }, vec![], Shape::new(dims, DType::F32))
}

pub struct CodePredictorFrameStage {
    pub model: Arc<Model>,
    pub capacity: usize,
    pub steps: usize,
    pub fused: bool,
    pub fused_gate_up: bool,
    pub sampler: SampleSpec,
}

impl LayerStage for CodePredictorFrameStage {
    fn name(&self) -> &str {
        "tts_code_predictor_frame"
    }

    fn emit_layer(
        &self,
        ctx: &mut FlowCtx<'_>,
        input: FlowValue,
    ) -> Result<(FlowValue, StageArtifacts)> {
        let model = &self.model;
        let c = model.clip();
        let (d_talker, d_pred) = model.code_proj_widths()?;
        let head_dim = model
            .plan("a.gen.code.blk.0.attn_q_norm.weight")?
            .ggml_shape[0];
        let head_out = model.plan(PREDICTOR_HEAD_WEIGHT)?.ggml_shape[1];
        let (nh, nkv, ffn) = (
            c.gen_heads.unwrap_or(0),
            c.gen_kv_heads.unwrap_or(0),
            c.gen_ffn.unwrap_or(0),
        );
        let eps = c.gen_eps.unwrap_or(1e-6);
        let blocks = c.gen_layers.unwrap_or(0);
        let (m, hkv) = (1usize, nkv * head_dim);
        let geom = PredictorBlocks {
            m,
            d_pred,
            nh,
            nkv,
            ffn,
            eps,
            blocks,
            head_dim,
            hkv,
            capacity: self.capacity,
        };

        let hidden = emit::reshape(ctx, input.hir_id(), &[1, d_talker as i64]);
        let code0 = emit::h(ctx).input("code0_embed", Shape::new(&[1, d_talker], DType::F32));
        let p = model.plan("a.gen.code.embd.weight")?.clone();
        let (d_embd, vocab, slots) = (p.ggml_shape[0], p.ggml_shape[1], p.ggml_shape[2]);
        assert_eq!(
            d_embd, d_talker,
            "the code table's width must be the predictor's input width"
        );
        assert!(
            slots >= self.steps.saturating_sub(1),
            "the code table has {slots} levels, the walk needs {}",
            self.steps.saturating_sub(1)
        );
        assert_eq!(
            head_out, vocab,
            "the LM head projects {head_out} rows, the code table has {vocab} rows per \
             level; a wider head would gather another level's row"
        );
        let table = emit::row_table(ctx, model, "a.gen.code.embd.weight")?;

        let mut k_planes: Vec<Option<HirNodeId>> = vec![None; blocks];
        let mut v_planes: Vec<Option<HirNodeId>> = vec![None; blocks];
        let mut ids: Vec<HirNodeId> = Vec::with_capacity(self.steps);
        let mut logits1: Option<HirNodeId> = None;
        for s in 0..=self.steps {
            let row = if s == 0 {
                hidden
            } else if s == 1 {
                code0
            } else {
                emit::gather_rows(ctx, &table, ids[s - 2], (s - 2) * vocab)
            };
            let (cos, sin) = crate::host::rope_tables_at(s, 1, head_dim, 1e6, &[]);
            let cos: Vec<f32> = cos.iter().map(|v| *v as f32).collect();
            let sin: Vec<f32> = sin.iter().map(|v| *v as f32).collect();
            let cos = f32_values(ctx, &[1, head_dim / 2], &cos);
            let sin = f32_values(ctx, &[1, head_dim / 2], &sin);
            let mask = f32_values(ctx, &[1, s + 1], &vec![1.0; s + 1]);
            let x = code_proj_in_node(ctx, model, row, m, d_talker, d_pred)?;
            let x = emit_predictor_blocks(
                ctx,
                model,
                &geom,
                x,
                cos,
                sin,
                mask,
                &mut k_planes,
                &mut v_planes,
                s,
                self.fused,
                self.fused_gate_up,
            )?;
            if s >= 1 {
                let gamma =
                    emit::f32_param(ctx, model, "a.gen.code.output_norm.weight", &[d_pred])?;
                let x = emit::rms_norm(ctx, x, gamma, eps, &[m, d_pred]);
                let key = format!("{PREDICTOR_HEAD_WEIGHT}#{}", s - 1);
                let logits = emit::linear(
                    ctx,
                    &FlowValue::new(x, Shape::new(&[1, d_pred], DType::F32)),
                    &key,
                )?;
                if s == 1 {
                    logits1 = Some(logits.hir_id());
                }
                let id = emit::h(ctx).add_node(
                    Op::Sample {
                        top_k: self.sampler.top_k,
                        top_p: self.sampler.top_p,
                        temperature: self.sampler.temperature,
                        seed: self.sampler.seed + (s - 1) as u64,
                    },
                    vec![logits.hir_id()],
                    Shape::new(&[1], DType::F32),
                );
                ids.push(id);
            }
        }
        let codes = emit::h(ctx).concat_(ids, 0);
        if let Some(logits1) = logits1 {
            ctx.publish_side_output(
                "logits1",
                &FlowValue::new(logits1, Shape::new(&[1, head_out], DType::F32)),
            );
        }
        let sh = Shape::new(&[self.steps], DType::F32);
        Ok((
            FlowValue::new(codes, sh.clone()),
            StageArtifacts::hidden_only(sh),
        ))
    }
}

pub fn tts_code_predictor_frame(
    model: Arc<Model>,
    capacity: usize,
    sampler: SampleSpec,
) -> Result<BuiltModel> {
    let (d_talker, _) = model.code_proj_widths()?;
    let steps = code_predictor_steps(&model)?;
    assert_eq!(
        capacity,
        steps + 1,
        "the frame walk's cache is the file's `steps + 1` positions"
    );
    let mut weights = LoaderWeights::new(model.clone());
    let blocks = model.clip().gen_layers.unwrap_or(0);
    let fused = fuse_projection(&mut weights, blocks, "a.gen.code.", &QKV_PARTS, "qkv")?;
    let fused_gate_up = fuse_gate_up(&mut weights, blocks, "a.gen.code.")?;
    let flow = ModelFlow::new("tts_code_frame")
        .with_profile(profile())
        .input("hidden", Shape::new(&[d_talker], DType::F32))
        .layer_stage(CodePredictorFrameStage {
            model,
            capacity,
            steps,
            fused,
            fused_gate_up,
            sampler,
        })
        .output("codes");
    flow.build(&mut weights).map_err(Into::into)
}

pub struct WaveTfmStage {
    pub model: Arc<Model>,
    pub frames: usize,
    pub heads: usize,
    pub prefix: usize,
}

impl LayerStage for WaveTfmStage {
    fn name(&self) -> &str {
        "tts_wave_transformer"
    }

    fn emit_layer(
        &self,
        ctx: &mut FlowCtx<'_>,
        input: FlowValue,
    ) -> Result<(FlowValue, StageArtifacts)> {
        let model = &self.model;
        let l = self.frames;
        let pre = self.prefix;
        let (d_in, d_tfm) = model.plan("a.gen.wav.tfm.in_proj.weight")?.in_out();
        let ffn = model
            .plan("a.gen.wav.tfm.blk.0.ffn_gate.weight")?
            .ggml_shape[1];
        let head_dim = model.plan("a.gen.wav.tfm.blk.0.attn_q.weight")?.ggml_shape[1] / self.heads;
        let hkv = self.heads * head_dim;
        let layers = model
            .plans
            .iter()
            .filter(|p| p.name.starts_with("a.gen.wav.tfm.blk.") && p.name.ends_with(".ln1.weight"))
            .count();
        let eps = 1e-5f32;

        let ct = emit::h(ctx).transpose_(input.hir_id(), vec![1, 0]);
        let x = emit::reshape(ctx, ct, &[1, d_tfm as i64, 1, l as i64]);
        let k = model.plan("a.gen.wav.pre_conv.weight")?.ggml_shape[0];
        let left = emit::h(ctx).input("left", Shape::new(&[1, d_tfm, 1, k - 1], DType::F32));
        let x = emit::h(ctx).concat_(vec![left, x], 3);
        let w = emit::conv_param(ctx, model, "a.gen.wav.pre_conv.weight")?;
        let y = emit::h(ctx).conv2d(
            x,
            w,
            [1, k],
            [1, 1],
            [0, 0],
            1,
            Shape::new(&[1, d_in, 1, l], DType::F32),
        );
        let b = emit::conv_bias(ctx, model, "a.gen.wav.pre_conv.bias", d_in)?;
        let y = emit::add(ctx, y, b);
        let t = emit::to_lc(ctx, y, d_in, l);

        let left_tail = emit::narrow(ctx, x, 3, l, k - 1);
        ctx.publish_side_output(
            "left",
            &FlowValue::new(left_tail, Shape::new(&[1, d_tfm, 1, k - 1], DType::F32)),
        );

        let proj = emit::linear(
            ctx,
            &FlowValue::new(t, Shape::new(&[l, d_in], DType::F32)),
            "a.gen.wav.tfm.in_proj.weight",
        )?;
        let b = emit::f32_param(ctx, model, "a.gen.wav.tfm.in_proj.bias", &[1, d_tfm])?;
        let mut cur = emit::add(ctx, proj.hir_id(), b);

        let half = head_dim / 2;
        let cos = emit::h(ctx).input("cos", Shape::new(&[l, half], DType::F32));
        let sin = emit::h(ctx).input("sin", Shape::new(&[l, half], DType::F32));
        let kv_in = if pre > 0 {
            Some((
                emit::h(ctx).input("kpre", Shape::new(&[layers, pre, hkv], DType::F32)),
                emit::h(ctx).input("vpre", Shape::new(&[layers, pre, hkv], DType::F32)),
            ))
        } else {
            None
        };
        let mut k_all: Vec<HirNodeId> = Vec::with_capacity(layers);
        let mut v_all: Vec<HirNodeId> = Vec::with_capacity(layers);
        for i in 0..layers {
            let p = format!("a.gen.wav.tfm.blk.{i}");
            let (o, k, v) = wave_block(
                ctx, model, &p, d_tfm, ffn, self.heads, head_dim, eps, cur, l, i, pre, kv_in, cos,
                sin,
            )?;
            cur = o;
            k_all.push(k);
            v_all.push(v);
        }
        let knew = emit::h(ctx).concat_(k_all, 0);
        let vnew = emit::h(ctx).concat_(v_all, 0);
        let kv_shape = Shape::new(&[layers, l, hkv], DType::F32);
        ctx.publish_side_output("knew", &FlowValue::new(knew, kv_shape.clone()));
        ctx.publish_side_output("vnew", &FlowValue::new(vnew, kv_shape));

        let gamma = emit::f32_param(ctx, model, "a.gen.wav.tfm.output_norm.weight", &[d_tfm])?;
        let cur = emit::rms_norm(ctx, cur, gamma, eps, &[l, d_tfm]);
        let out = emit::linear(
            ctx,
            &FlowValue::new(cur, Shape::new(&[l, d_tfm], DType::F32)),
            "a.gen.wav.tfm.out_proj.weight",
        )?;
        let b = emit::f32_param(ctx, model, "a.gen.wav.tfm.out_proj.bias", &[1, d_in])?;
        let out = emit::add(ctx, out.hir_id(), b);
        let sh = Shape::new(&[l, d_in], DType::F32);
        Ok((
            FlowValue::new(out, sh.clone()),
            StageArtifacts::hidden_only(sh),
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn wave_block(
    ctx: &mut FlowCtx<'_>,
    model: &Arc<Model>,
    p: &str,
    d: usize,
    ffn: usize,
    heads: usize,
    head_dim: usize,
    eps: f32,
    x: HirNodeId,
    m: usize,
    layer: usize,
    prefix: usize,
    kv_in: Option<(HirNodeId, HirNodeId)>,
    cos: HirNodeId,
    sin: HirNodeId,
) -> Result<(HirNodeId, HirNodeId, HirNodeId)> {
    let hkv = heads * head_dim;
    let gamma = emit::f32_param(ctx, model, &format!("{p}.ln1.weight"), &[d])?;
    let h = emit::rms_norm(ctx, x, gamma, eps, &[m, d]);
    let [q, k, v] = emit::qkv(
        ctx,
        model,
        h,
        m,
        d,
        [
            &format!("{p}.attn_q.weight"),
            &format!("{p}.attn_k.weight"),
            &format!("{p}.attn_v.weight"),
        ],
    )?;
    let q = emit::reshape(ctx, q, &[1, m as i64, (heads * head_dim) as i64]);
    let k = emit::reshape(ctx, k, &[1, m as i64, hkv as i64]);
    let v = emit::reshape(ctx, v, &[1, m as i64, hkv as i64]);
    let q = emit::h(ctx).rope(q, cos, sin, head_dim);
    let k = emit::h(ctx).rope(k, cos, sin, head_dim);
    let q4 = head_major(ctx, q, 1, m, heads, head_dim);
    let k4 = head_major(ctx, k, 1, m, heads, head_dim);
    let v4 = head_major(ctx, v, 1, m, heads, head_dim);
    let (k_all, v_all) = match kv_in {
        Some((kp, vp)) => {
            let kpq = kv_prefix(ctx, kp, layer, prefix, heads, head_dim);
            let vpq = kv_prefix(ctx, vp, layer, prefix, heads, head_dim);
            (
                emit::h(ctx).concat_(vec![kpq, k4], 2),
                emit::h(ctx).concat_(vec![vpq, v4], 2),
            )
        }
        None => (k4, v4),
    };
    let sh = Shape::new(&[1, heads, m, head_dim], DType::F32);
    let a = emit::h(ctx).attention_kind(q4, k_all, v_all, heads, head_dim, MaskKind::Causal, sh);
    let a = emit::h(ctx).transpose_(a, vec![0, 2, 1, 3]);
    let a = emit::reshape(ctx, a, &[m as i64, (heads * head_dim) as i64]);
    let o = emit::linear(
        ctx,
        &FlowValue::new(a, Shape::new(&[m, heads * head_dim], DType::F32)),
        &format!("{p}.attn_out.weight"),
    )?;
    let ls = emit::f32_param(ctx, model, &format!("{p}.ls1.weight"), &[1, d])?;
    let o = emit::mul(ctx, o.hir_id(), ls);
    let x = emit::add(ctx, x, o);

    let gamma = emit::f32_param(ctx, model, &format!("{p}.ln2.weight"), &[d])?;
    let h = emit::rms_norm(ctx, x, gamma, eps, &[m, d]);
    let gate = emit::linear(
        ctx,
        &FlowValue::new(h, Shape::new(&[m, d], DType::F32)),
        &format!("{p}.ffn_gate.weight"),
    )?;
    let up = emit::linear(
        ctx,
        &FlowValue::new(h, Shape::new(&[m, d], DType::F32)),
        &format!("{p}.ffn_up.weight"),
    )?;
    let act = emit::silu(ctx, gate.hir_id(), &[m, ffn]);
    let act = emit::mul(ctx, act, up.hir_id());
    let down = emit::linear(
        ctx,
        &FlowValue::new(act, Shape::new(&[m, ffn], DType::F32)),
        &format!("{p}.ffn_down.weight"),
    )?;
    let ls = emit::f32_param(ctx, model, &format!("{p}.ls2.weight"), &[1, d])?;
    let down = emit::mul(ctx, down.hir_id(), ls);
    let out = emit::add(ctx, x, down);

    let kt = emit::h(ctx).transpose_(k4, vec![0, 2, 1, 3]);
    let vt = emit::h(ctx).transpose_(v4, vec![0, 2, 1, 3]);
    let kt = emit::reshape(ctx, kt, &[m as i64, hkv as i64]);
    let vt = emit::reshape(ctx, vt, &[m as i64, hkv as i64]);
    Ok((out, kt, vt))
}

/// `[pieces, rows, heads * hd]` → `[pieces, heads, rows, hd]`, the layout the attention op reads: one
/// piece is `[1, heads, rows, hd]`, several are a batch of them, so a piece's keys are only ever its
/// own.
fn head_major(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    pieces: usize,
    rows: usize,
    heads: usize,
    hd: usize,
) -> HirNodeId {
    if pieces == 1 && rows == 1 {
        return emit::reshape(ctx, x, &[1, heads as i64, rows as i64, hd as i64]);
    }
    let r = emit::reshape(
        ctx,
        x,
        &[pieces as i64, rows as i64, heads as i64, hd as i64],
    );
    emit::h(ctx).transpose_(r, vec![0, 2, 1, 3])
}

fn kv_prefix(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    layer: usize,
    prefix: usize,
    heads: usize,
    hd: usize,
) -> HirNodeId {
    let s = emit::narrow(ctx, x, 0, layer, 1);
    let s = emit::reshape(ctx, s, &[1, prefix as i64, heads as i64, hd as i64]);
    emit::h(ctx).transpose_(s, vec![0, 2, 1, 3])
}

fn kv_tail(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    start: usize,
    len: usize,
    heads: usize,
    hd: usize,
) -> HirNodeId {
    let s = emit::narrow(ctx, x, 2, start, len);
    let s = emit::h(ctx).transpose_(s, vec![0, 2, 1, 3]);
    emit::reshape(ctx, s, &[1, 1, len as i64, (heads * hd) as i64])
}

/// A group's keys or values, `[pieces, heads, rows, hd]` → `[pieces, rows, heads * hd]`, so each
/// piece's rows come out as one contiguous block of the publish.
fn kv_pieces(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    pieces: usize,
    rows: usize,
    heads: usize,
    hd: usize,
) -> HirNodeId {
    let s = emit::h(ctx).transpose_(x, vec![0, 2, 1, 3]);
    emit::reshape(ctx, s, &[pieces as i64, rows as i64, (heads * hd) as i64])
}

pub struct QuantDecodeStage {
    pub model: Arc<Model>,
    pub frames: usize,
}

impl LayerStage for QuantDecodeStage {
    fn name(&self) -> &str {
        "tts_quant_decode"
    }

    fn emit_layer(
        &self,
        ctx: &mut FlowCtx<'_>,
        input: FlowValue,
    ) -> Result<(FlowValue, StageArtifacts)> {
        let model = &self.model;
        let frames = self.frames;
        let p = model.plan("a.gen.wav.quant.first.codebook.weight")?;
        let (vocab, d) = (p.dims[0], p.dims[1]);
        let out_dim = model
            .plan("a.gen.wav.quant.first.out_proj.weight")?
            .in_out()
            .1;

        let first = emit::row_table(ctx, model, "a.gen.wav.quant.first.codebook.weight")?;
        let ids = emit::narrow(ctx, input.hir_id(), 0, 0, frames);
        let sem = emit::gather_rows(ctx, &first, ids, 0);
        let sem = emit::linear(
            ctx,
            &FlowValue::new(sem, Shape::new(&[frames, d], DType::F32)),
            "a.gen.wav.quant.first.out_proj.weight",
        )?;

        let levels = model
            .plan("a.gen.wav.quant.rest.codebook.weight")?
            .ggml_shape[2];
        let rest = emit::row_table(ctx, model, "a.gen.wav.quant.rest.codebook.weight")?;
        let mut acc: Option<HirNodeId> = None;
        for level in 0..levels {
            let ids = emit::narrow(ctx, input.hir_id(), 0, (level + 1) * frames, frames);
            let e = emit::gather_rows(ctx, &rest, ids, level * vocab);
            acc = Some(match acc {
                None => e,
                Some(a) => emit::add(ctx, a, e),
            });
        }
        let acc = acc.ok_or_else(|| anyhow!("the acoustic codebook has no levels"))?;
        let ac = emit::linear(
            ctx,
            &FlowValue::new(acc, Shape::new(&[frames, d], DType::F32)),
            "a.gen.wav.quant.rest.out_proj.weight",
        )?;
        let hidden = emit::add(ctx, sem.hir_id(), ac.hir_id());
        let sh = Shape::new(&[frames, out_dim], DType::F32);
        Ok((
            FlowValue::new(hidden, sh.clone()),
            StageArtifacts::hidden_only(sh),
        ))
    }
}

static SUBMITS: AtomicU64 = AtomicU64::new(0);
static WAITS: AtomicU64 = AtomicU64::new(0);

pub fn device_counts() -> (u64, u64) {
    (
        SUBMITS.load(Ordering::Relaxed),
        WAITS.load(Ordering::Relaxed),
    )
}

fn bump(submits: u64, waits: u64) {
    SUBMITS.fetch_add(submits, Ordering::Relaxed);
    WAITS.fetch_add(waits, Ordering::Relaxed);
}

struct DeclaredScope;

impl Drop for DeclaredScope {
    fn drop(&mut self) {
        mahbot_rlx_runtime::set_param_sharing_scope("");
        emit::clear_origins();
    }
}

enum Write {
    Whole {
        name: String,
        dt: DType,
    },
    Part {
        name: String,
        at: usize,
    },
    Widen {
        name: String,
        file: mahbot_rlx_gguf::GgmlType,
        layout: crate::host_width::Layout,
    },
}

fn declared_len(declared: &std::collections::HashMap<&str, usize>, name: &str) -> Result<usize> {
    match declared.get(name).copied() {
        Some(0) => Err(zero_length(name)),
        Some(len) => Ok(len),
        None => Err(anyhow!(
            "the packed parameter `{name}` is not a U8 parameter of the graph, so the file's \
             bytes have no declared length to be written against"
        )),
    }
}

fn already_held(
    session: &mut mahbot_rlx_runtime::CompiledGraph,
    skipped: &mut u64,
    name: &str,
    len: usize,
) -> bool {
    if !session.param_resident(name, len) {
        return false;
    }
    session.mark_param_bound(name);
    *skipped += len as u64;
    true
}

fn zero_length(name: &str) -> anyhow::Error {
    anyhow!(
        "the packed parameter `{name}` is declared at zero bytes in the graph: its length was \
         lost before it reached the graph, and the file's bytes have no storage to be written \
         against"
    )
}

fn check_declared(name: &str, declared: usize, file: usize, path: &std::path::Path) -> Result<()> {
    if file != declared {
        bail!(
            "the parameter `{name}` is declared {declared} bytes and the file's tensor is \
             {file} in {}: the declaration must be the file's own tensor length",
            path.display()
        );
    }
    Ok(())
}

fn unresolved(name: &str) -> anyhow::Error {
    anyhow!(
        "the weight `{name}` was handed over as a placeholder and its bytes cannot \
         be resolved in this process: no build record names them (`emit`'s weight \
         caches were released after the graph was built, or the build and the compile \
         are not the same build) — the graph is not run on zeros"
    )
}

fn unresolved_packed(name: &str, len: usize) -> anyhow::Error {
    anyhow!(
        "the packed parameter `{name}` is declared {len} bytes and the build carried none: \
         the build that declared it is not the build this compile is for (a later build on \
         this thread replaced its records, or the graph was built on another thread) — the \
         graph is not run on whatever the arena held"
    )
}

fn bind_route<'a>(
    values: &'a [f32],
    kept: Option<&'a Arc<Vec<f32>>>,
    placeholder: bool,
    holds_bytes: bool,
) -> Option<&'a [f32]> {
    if let Some(shared) = kept {
        return Some(shared);
    }
    if placeholder || (values.is_empty() && holds_bytes) {
        return None;
    }
    Some(values)
}

pub struct Runner {
    session: mahbot_rlx_runtime::CompiledGraph,
    pub graph: mahbot_rlx_ir::Graph,
    upload: Upload,
    weights_bytes: u64,
}

#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct Upload {
    pub ms: f64,
    pub bytes: u64,
    pub skipped: u64,
}

impl Upload {
    #[must_use]
    pub fn gb_per_s(self) -> f64 {
        if self.ms <= 0.0 {
            return 0.0;
        }
        self.bytes as f64 / (self.ms * 1e6)
    }
}

impl Runner {
    pub fn compile(built: BuiltModel) -> Result<Self> {
        Self::compile_with(built, None)
    }

    /// Compile with explicit compile options, so a graph can choose its own graphics route at
    /// compile time.
    pub fn compile_with_options(
        built: BuiltModel,
        options: &mahbot_rlx_runtime::CompileOptions,
    ) -> Result<Self> {
        Self::compile_with(built, Some(options))
    }

    fn compile_with(
        mut built: BuiltModel,
        options: Option<&mahbot_rlx_runtime::CompileOptions>,
    ) -> Result<Self> {
        let _scope = DeclaredScope;
        let host_width = emit::take_host_width();
        let scope = emit::scope_of(
            built
                .params
                .keys()
                .map(String::as_str)
                .chain(built.typed_params.iter().map(|(name, _, _)| name.as_str())),
            built.share_past_generated,
        );
        mahbot_rlx_runtime::set_param_sharing_scope(scope.as_deref().unwrap_or(""));
        let hir = built
            .module
            .into_hir()
            .ok_or_else(|| anyhow!("flow built a non-HIR module"))?;
        let graph = mahbot_rlx_ir::hir_to_graph(hir)?;
        crate::packed::register();
        let mut session = match options {
            Some(options) => crate::device::compile_with_options(&graph, options)?,
            None => crate::device::compile(&graph)?,
        };
        let origins = emit::take_origins();
        let mut weights_bytes = 0u64;
        let mut holds_bytes: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut declared: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        let mut host_width_elems: std::collections::HashMap<&str, usize> =
            std::collections::HashMap::with_capacity(host_width.len());
        for node in graph.nodes() {
            let Op::Param { name } = &node.op else {
                continue;
            };
            // The model weights the graph declares, in the bytes the engine holds them at:
            // synthetic parameters the build generated (a prompt's RoPE tables) are not weights.
            if emit::is_model_weight(&origins, name) {
                weights_bytes += node.shape.size_bytes().unwrap_or(0) as u64;
            }
            let Some(elements) = node.shape.num_elements() else {
                continue;
            };
            if elements > 0 {
                holds_bytes.insert(name.as_str());
            }
            match node.shape.dtype() {
                DType::U8 => {
                    declared.insert(name.as_str(), elements);
                }
                DType::F32 if host_width.contains_key(name.as_str()) => {
                    host_width_elems.insert(name.as_str(), elements);
                }
                _ => {}
            }
        }
        let mut uploaded = 0u64;
        let mut skipped = 0u64;
        let upload_start = Stopwatch::start();
        while let Some(name) = built.params.keys().next().cloned() {
            let values = built.params.remove(&name).expect("key just read");
            if host_width.contains_key(&name) {
                continue;
            }
            let kept = emit::host_weight(&origins, &name);
            match bind_route(
                &values,
                kept.as_ref(),
                emit::is_placeholder(&name),
                holds_bytes.contains(name.as_str()),
            ) {
                Some(values) => {
                    session.set_param(&name, values);
                    uploaded += (values.len() * 4) as u64;
                }
                None => return Err(unresolved(&name)),
            }
        }
        let mut reads: Vec<readahead::Extent<Write>> = Vec::new();
        for (name, bytes, dt) in built.typed_params {
            if let Some(fused) = emit::fused_of(&name) {
                let len = declared_len(&declared, &name)?;
                if already_held(&mut session, &mut skipped, &name, len) {
                    continue;
                }
                let mut at = 0usize;
                for part in &fused.parts {
                    let (start, part_len) = fused.model.file_extent(part)?;
                    reads.push(readahead::Extent {
                        model: Arc::clone(&fused.model),
                        key: part.clone(),
                        start,
                        len: part_len,
                        tag: Write::Part {
                            name: name.clone(),
                            at,
                        },
                    });
                    at += part_len as usize;
                }
                if at != len {
                    bail!("the fused projection `{name}` joins {at} bytes, its parameter is {len}");
                }
            } else if let Some((model, key)) = emit::bound_weight(&name) {
                let len = declared_len(&declared, &name)?;
                check_declared(&name, len, model.raw_len(&key)?, &model.path)?;
                if already_held(&mut session, &mut skipped, &name, len) {
                    continue;
                }
                let (start, file_len) = model.file_extent(&key)?;
                reads.push(readahead::Extent {
                    model,
                    key,
                    start,
                    len: file_len,
                    tag: Write::Whole { name, dt },
                });
            } else if emit::is_placeholder(&name) {
                return Err(unresolved(&name));
            } else {
                if let Some(&len) = declared.get(name.as_str()) {
                    if len == 0 {
                        return Err(zero_length(&name));
                    }
                    if bytes.is_empty() {
                        return Err(unresolved_packed(&name, len));
                    }
                }
                session.set_param_typed(&name, &bytes, dt);
                uploaded += bytes.len() as u64;
            }
        }
        let mut records: Vec<(&String, &emit::HostWidth)> = host_width.iter().collect();
        records.sort_by_key(|(name, _)| name.as_str());
        for (name, record) in records {
            let Some(&elems) = host_width_elems.get(name.as_str()) else {
                bail!(
                    "the weight `{name}` was handed over at the file's width and the graph does \
                     not declare it F32: a widened parameter keeps the declaration the f32 \
                     image took"
                );
            };
            if elems == 0 {
                bail!(
                    "the weight `{name}` is declared at zero values and the host keeps the \
                     file's width for it: there is no storage to widen the file's bytes into"
                );
            }
            let (start, len) = record.model.file_extent(&record.key)?;
            check_declared(name, elems * 2, len as usize, &record.model.path)?;
            if already_held(&mut session, &mut skipped, name, elems * 4) {
                continue;
            }
            reads.push(readahead::Extent {
                model: Arc::clone(&record.model),
                key: record.key.clone(),
                start,
                len,
                tag: Write::Widen {
                    name: name.clone(),
                    file: record.file,
                    layout: record.layout,
                },
            });
        }
        let mut piece_names: Vec<&str> = reads
            .iter()
            .filter_map(|read| match &read.tag {
                Write::Part { name, .. } | Write::Widen { name, .. } => Some(name.as_str()),
                Write::Whole { .. } => None,
            })
            .collect();
        piece_names.sort_unstable();
        piece_names.dedup();
        readahead::read_extents(&reads, |read, bytes| {
            let written = match &read.tag {
                Write::Whole { name, dt } => {
                    session.set_param_typed(name, bytes, *dt);
                    bytes.len()
                }
                Write::Part { name, at } => {
                    if !session.set_param_range(name, *at, bytes) {
                        bail!(
                            "the fused projection `{name}` cannot be written in pieces: \
                             the {} backend refused the range write at byte {at} (no partial \
                             parameter write on this backend, or no such parameter in the \
                             compiled schedule) — and the joined bytes are not materialised on \
                             the host to hand over whole",
                            crate::device::label()
                        );
                    }
                    bytes.len()
                }
                Write::Widen { name, file, layout } => {
                    crate::host_width::pieces(*file, bytes, *layout, |at, values| {
                        if !session.set_param_range(name, at * 4, bytemuck::cast_slice(values)) {
                            bail!(
                                "the weight `{name}` cannot be written at the file's width: the \
                                 {} backend refused the piece at value {at} (no partial \
                                 parameter write on this backend, or the parameter is not f32 \
                                 storage in the compiled schedule) — and the widened tensor is \
                                 not materialised on the host to hand over whole",
                                crate::device::label()
                            );
                        }
                        Ok(())
                    })?;
                    bytes.len() * 2
                }
            };
            uploaded += written as u64;
            Ok(())
        })?;
        for name in &piece_names {
            session.mark_param_written(name);
        }
        let upload = Upload {
            ms: upload_start.ms(),
            bytes: uploaded,
            skipped,
        };
        Ok(Self {
            session,
            graph,
            upload,
            weights_bytes,
        })
    }

    pub fn set_sample_seeds(&mut self, seeds: &[u64]) -> bool {
        self.session.set_sample_seeds(seeds)
    }

    pub fn schedule_step_names(&self) -> Option<Vec<&'static str>> {
        self.session.schedule_step_names()
    }

    pub fn arena_scratch_bytes(&self) -> Option<u64> {
        self.session.scratch_bytes()
    }

    pub fn arena_bytes(&self) -> Option<u64> {
        self.session.arena_bytes()
    }

    /// The model weight bytes this graph's parameters declare, in resident form.
    pub fn weights_bytes(&self) -> u64 {
        self.weights_bytes
    }

    pub fn run(&mut self, inputs: &[(String, Vec<f32>)]) -> Vec<Vec<f32>> {
        let ins: Vec<(&str, &[f32])> = inputs
            .iter()
            .map(|(n, v)| (n.as_str(), v.as_slice()))
            .collect();
        bump(1, 1);
        self.session.run(&ins)
    }

    pub fn run_read(&mut self, inputs: &[(String, Vec<f32>)], read: &[usize]) -> Vec<Vec<f32>> {
        let ins: Vec<(&str, &[f32])> = inputs
            .iter()
            .map(|(n, v)| (n.as_str(), v.as_slice()))
            .collect();
        bump(1, 1);
        self.session.run_read_outputs(&ins, Some(read))
    }

    pub fn run_read_bytes(
        &mut self,
        inputs: &[(String, Vec<f32>)],
        read: &[usize],
    ) -> Vec<Option<(Vec<u8>, DType)>> {
        let ins: Vec<(&str, &[f32])> = inputs
            .iter()
            .map(|(n, v)| (n.as_str(), v.as_slice()))
            .collect();
        bump(1, 1);
        self.session.run_read_output_bytes(&ins, read)
    }

    pub fn run_slices(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        bump(1, 1);
        self.session.run(inputs)
    }

    pub fn bind_resident_input(&mut self, name: &str) -> bool {
        self.session.bind_gpu_handle(name, &[])
    }

    /// Point each attention layer's resident plane and each convolution layer's state block at the
    /// side output the step publishes for it, and state how each plane's rows are addressed: a
    /// windowed layer's are a ring of `min(capacity, window + 1)` slots, so the row a step writes
    /// lands at the slot its position addresses rather than at the row that position happens to be —
    /// and a call shorter than the window has one slot per position and never wraps.
    pub fn register_lfm3_feeds(&mut self, plan: &Lfm3Plan, capacity: usize) -> Result<()> {
        for sides in &plan.layers {
            match *sides {
                Lfm3Sides::Attention {
                    k,
                    v,
                    plane,
                    window,
                    ..
                } => {
                    let ring = window.and(NonZeroUsize::new(ring_slots(capacity, window)));
                    for (class, at) in [("k", k), ("v", v)] {
                        if !self
                            .session
                            .register_kv_row_feed(&plane_name(class, plane), at, ring)
                        {
                            bail!("the resident {class}{plane} plane refused its row feed");
                        }
                    }
                }
                Lfm3Sides::ShortConv { state, block } => {
                    if !self
                        .session
                        .register_state_feed(&format!("s{block}"), state)
                    {
                        bail!("the state block s{block} refused its feed");
                    }
                }
            }
        }
        Ok(())
    }

    /// Zero every attention plane's rows: every prompt starts from finite zeros, so a slot a
    /// previous call's reused arena left behind cannot enter a masked score. The seed buffer is at
    /// most [`ZERO_SEED_ROWS`] rows per write, so its size does not grow with the capacity.
    pub fn zero_lfm3_planes(
        &mut self,
        plan: &Lfm3Plan,
        capacity: usize,
        bound: usize,
        form: PlaneForm,
    ) -> Result<()> {
        let rows_max = resident_rows(capacity, bound, None);
        let block = rows_max.min(ZERO_SEED_ROWS);
        let row_elems = form.row_elems;
        if let Some(pack) = form.pack {
            let bytes = vec![0u8; block * pack.row_bytes()];
            for sides in &plan.layers {
                if let Lfm3Sides::Attention { plane, window, .. } = *sides {
                    let rows = resident_rows(capacity, bound, window);
                    let mut done = 0usize;
                    while done < rows {
                        let take = (rows - done).min(block);
                        let held = &bytes[..take * pack.row_bytes()];
                        for kind in ["k", "v"] {
                            let name = plane_name(kind, plane);
                            if !self.session.write_gpu_handle_bytes(
                                &name,
                                done,
                                pack.row_bytes(),
                                held,
                            ) {
                                bail!("the resident {name} plane refused its zero seed");
                            }
                        }
                        done += take;
                    }
                }
            }
        } else {
            let values = vec![0f32; block * row_elems];
            for sides in &plan.layers {
                if let Lfm3Sides::Attention { plane, window, .. } = *sides {
                    let rows = resident_rows(capacity, bound, window);
                    let mut done = 0usize;
                    while done < rows {
                        let take = (rows - done).min(block);
                        let held = &values[..take * row_elems];
                        for kind in ["k", "v"] {
                            let name = plane_name(kind, plane);
                            if !self
                                .session
                                .write_gpu_handle_rows(&name, done, row_elems, held)
                            {
                                bail!("the resident {name} plane refused its zero seed");
                            }
                        }
                        done += take;
                    }
                }
            }
        }
        Ok(())
    }

    /// Reset every convolution state block to zeros before a prompt's first chunk reads it.
    pub fn zero_lfm3_states(&mut self, plan: &Lfm3Plan) -> Result<()> {
        let zeros = vec![0f32; plan.state_elems];
        for sides in &plan.layers {
            if let Lfm3Sides::ShortConv { block, .. } = *sides {
                let name = format!("s{block}");
                if !self.bind_resident_input(&name) {
                    bail!("the state block {name} has no resident handle");
                }
                if !self.write_resident_rows(&name, 0, plan.state_elems, &zeros) {
                    bail!("the state block {name} refused its zero seed");
                }
            }
        }
        Ok(())
    }

    /// Write one convolution state block's rows.
    pub fn write_lfm3_state_values(
        &mut self,
        plan: &Lfm3Plan,
        block: usize,
        values: &[f32],
    ) -> Result<()> {
        let name = format!("s{block}");
        if values.len() != plan.state_elems {
            bail!(
                "the state block {name} publishes {} elements where the plan holds {}",
                values.len(),
                plan.state_elems
            );
        }
        if !self.bind_resident_input(&name) {
            bail!("the state block {name} has no resident handle");
        }
        if !self.write_resident_rows(&name, 0, plan.state_elems, values) {
            bail!("the state block {name} refused its values");
        }
        Ok(())
    }

    /// Write f32 rows of one attention plane pair at `slot` in `form`.
    pub fn write_lfm3_plane_pair(
        &mut self,
        form: PlaneForm,
        plane: usize,
        slot: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<()> {
        self.write_plane_pair(form, plane, slot, k, v)
    }

    /// Write rows already in the packed plane's byte form at `slot`.
    pub fn write_lfm3_plane_bytes(
        &mut self,
        plane: usize,
        slot: usize,
        row_bytes: usize,
        k: &[u8],
        v: &[u8],
    ) -> Result<()> {
        for (kind, bytes) in [("k", k), ("v", v)] {
            let name = plane_name(kind, plane);
            if !self
                .session
                .write_gpu_handle_bytes(&name, slot, row_bytes, bytes)
            {
                bail!("the resident {name} plane refused its rows at slot {slot}");
            }
        }
        Ok(())
    }

    /// Move each registered state block from the step's output into its resident handle.
    pub fn feed_state(&mut self) -> bool {
        self.session.feed_state()
    }

    pub fn write_resident_rows(
        &mut self,
        name: &str,
        row: usize,
        row_elems: usize,
        rows: &[f32],
    ) -> bool {
        self.session
            .write_gpu_handle_rows(name, row, row_elems, rows)
    }

    /// Read resident handle elements in their own storage dtype, as raw little-endian bytes,
    /// batched into one round-trip where the backend supports it.
    pub fn read_resident_spans(&self, spans: &[(&str, usize, usize)]) -> Vec<Option<Vec<u8>>> {
        self.session.read_gpu_handle_spans(spans)
    }

    pub fn resident_cache_planes(
        &mut self,
        layers: usize,
        capacity: usize,
        prompt_rows: usize,
        hkv: usize,
        k_rows: &[f32],
        v_rows: &[f32],
    ) -> Result<Vec<f32>> {
        self.seed_cache_planes(layers, prompt_rows, hkv, k_rows, v_rows)?;
        self.register_plane_feeds(layers)?;
        Ok(resident_mask(prompt_rows, capacity))
    }

    /// Refuse a seed whose rows are not one `[layers, prompt_rows, hkv]` block per plane, in the
    /// order the layers own them.
    fn check_seed(
        layers: usize,
        prompt_rows: usize,
        hkv: usize,
        k_rows: &[f32],
        v_rows: &[f32],
    ) -> Result<()> {
        let span = prompt_rows * hkv;
        if span == 0 || k_rows.len() != v_rows.len() || k_rows.len() < layers * span {
            bail!(
                "the resident cache seed is not `[{layers}, {prompt_rows}, {hkv}]` rows \
                 ({} and {} values)",
                k_rows.len(),
                v_rows.len()
            );
        }
        Ok(())
    }

    /// Seed the planes with a prompt pass's keys and values. Which plane a layer owns is its own
    /// layout's business, so the feeds are the caller's to register.
    pub fn seed_cache_planes(
        &mut self,
        layers: usize,
        prompt_rows: usize,
        hkv: usize,
        k_rows: &[f32],
        v_rows: &[f32],
    ) -> Result<()> {
        self.seed_planes(wide_plane(hkv), 0, layers, prompt_rows, hkv, k_rows, v_rows)
    }

    /// Write a whole seed into each layer's pair of planes at `slot`, in whatever form the planes
    /// hold their rows.
    fn seed_planes(
        &mut self,
        form: PlaneForm,
        slot: usize,
        layers: usize,
        prompt_rows: usize,
        hkv: usize,
        k_rows: &[f32],
        v_rows: &[f32],
    ) -> Result<()> {
        Self::check_seed(layers, prompt_rows, hkv, k_rows, v_rows)?;
        let span = prompt_rows * hkv;
        for l in 0..layers {
            let src = l * span;
            self.write_plane_pair(
                form,
                l,
                slot,
                &k_rows[src..src + span],
                &v_rows[src..src + span],
            )?;
        }
        Ok(())
    }

    pub fn read_plane_rows(&self, layers: usize, rows: usize, hkv: usize) -> Result<Vec<Vec<f32>>> {
        self.read_plane_span(0..layers, 0, rows * hkv, rows, hkv)
    }

    pub fn read_lane_rows(
        &self,
        layers: std::ops::Range<usize>,
        lane: usize,
        capacity: usize,
        rows: usize,
        hkv: usize,
    ) -> Result<Vec<Vec<f32>>> {
        self.read_plane_span(layers, lane, (capacity + 1) * hkv, rows, hkv)
    }

    fn read_plane_span(
        &self,
        layers: std::ops::Range<usize>,
        row: usize,
        stride: usize,
        rows: usize,
        hkv: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if rows == 0 {
            bail!("a plane read of no rows has nothing to answer");
        }
        let names: Vec<String> = layers.flat_map(plane_names).collect();
        let requests: Vec<(&str, usize, usize)> = names
            .iter()
            .map(|name| (name.as_str(), row, stride))
            .collect();
        names
            .iter()
            .zip(self.session.read_gpu_handle_rows(&requests))
            .map(|(name, answer)| {
                let mut held = answer.ok_or_else(|| {
                    anyhow!(
                        "the resident {name} plane has no rows {row}..{} to answer with",
                        row + rows
                    )
                })?;
                held.truncate(rows * hkv);
                Ok(held)
            })
            .collect()
    }

    pub fn write_plane_rows_range(
        &mut self,
        layers: std::ops::Range<usize>,
        hkv: usize,
        rows: &[Vec<f32>],
    ) -> Result<()> {
        if rows.len() != 2 * layers.len() {
            bail!(
                "the resident planes take {} rows, not {}",
                2 * layers.len(),
                rows.len()
            );
        }
        for (l, pair) in layers.zip(rows.chunks_exact(2)) {
            self.write_plane_pair(wide_plane(hkv), l, 0, &pair[0], &pair[1])?;
        }
        Ok(())
    }

    pub fn write_plane_rows(&mut self, layers: usize, hkv: usize, rows: &[Vec<f32>]) -> Result<()> {
        self.write_plane_rows_range(0..layers, hkv, rows)?;
        self.register_plane_feeds(layers)
    }

    /// Write a plane's key and value rows at `slot`, in whatever form the plane holds them: a packed
    /// plane takes the bytes a step's own kernel would write, the others the arena's own rows.
    fn write_plane_pair(
        &mut self,
        form: PlaneForm,
        plane: usize,
        slot: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<()> {
        for (kind, rows) in [("k", k), ("v", v)] {
            let name = plane_name(kind, plane);
            let written = match form.pack {
                Some(pack) => self.session.write_gpu_handle_bytes(
                    &name,
                    slot,
                    form.row_elems,
                    &packed_rows(rows, pack)?,
                ),
                None => self
                    .session
                    .write_gpu_handle_rows(&name, slot, form.row_elems, rows),
            };
            if !written {
                bail!("the resident {name} plane refused its rows");
            }
        }
        Ok(())
    }

    pub fn register_plane_feeds(&mut self, layers: usize) -> Result<()> {
        let base = 1; // the graph's main output
        for l in 0..layers {
            for (kind, output) in [("k", base + l), ("v", base + layers + l)] {
                let name = plane_name(kind, l);
                if !self.session.register_kv_row_feed(&name, output, None) {
                    return Err(anyhow!("the resident {name} plane refused its row feed"));
                }
            }
        }
        Ok(())
    }

    pub fn run_resident_planes(
        &mut self,
        inputs: &[(String, Vec<f32>)],
        row: usize,
        row_elems: usize,
        read: &[usize],
    ) -> Option<Vec<Vec<f32>>> {
        self.run_resident_planes_retained(inputs, row, row, row_elems, read)
    }

    /// One row against the resident planes: a windowed plane keeps the row at `position`'s ring
    /// slot, while a whole-context plane keeps it at `whole_dst` — the slot the retention rule
    /// names for `position`, which is `position` itself while the cache is not yet full.
    pub fn run_resident_planes_retained(
        &mut self,
        inputs: &[(String, Vec<f32>)],
        position: usize,
        whole_dst: usize,
        row_elems: usize,
        read: &[usize],
    ) -> Option<Vec<Vec<f32>>> {
        let out = self.run_read(inputs, read);
        bump(1, 1);
        if !self
            .session
            .feed_kv_row_split(0, position, whole_dst, row_elems)
        {
            return None;
        }
        Some(out)
    }

    pub fn seed_lane_planes(
        &mut self,
        layers: usize,
        capacity: usize,
        lane: usize,
        prompt_rows: usize,
        hkv: usize,
        k_rows: &[f32],
        v_rows: &[f32],
    ) -> Result<()> {
        if prompt_rows > capacity + 1 {
            bail!(
                "a lane's seed of {prompt_rows} rows does not fit the {capacity}-row plane \
                 it is written to"
            );
        }
        self.seed_planes(
            wide_plane(hkv),
            lane * (capacity + 1),
            layers,
            prompt_rows,
            hkv,
            k_rows,
            v_rows,
        )
    }

    /// One lane pass, then the ragged row feed that lands each lane's new row at its own cursor:
    /// the append writes the plane's scratch row, so the same rows move twice per pass.
    pub fn run_resident_lanes(
        &mut self,
        inputs: &[(String, Vec<f32>)],
        dst_rows: &[usize],
        seq_cap: usize,
        row_elems: usize,
        read: &[usize],
    ) -> Option<Vec<Vec<f32>>> {
        let out = self.run_read(inputs, read);
        bump(1, 1);
        if !self
            .session
            .feed_kv_batch_major_ragged(0, 1, dst_rows, seq_cap, row_elems)
        {
            return None;
        }
        Some(out)
    }
}

pub struct Compiled {
    pub runner: Runner,
}

impl Compiled {
    pub fn new(built: BuiltModel) -> Result<Self> {
        let runner = Runner::compile(built)?;
        Ok(Self { runner })
    }

    pub fn new_with_options(
        built: BuiltModel,
        options: &mahbot_rlx_runtime::CompileOptions,
    ) -> Result<Self> {
        let runner = Runner::compile_with_options(built, options)?;
        Ok(Self { runner })
    }

    pub fn run(&mut self, inputs: &[(String, Vec<f32>)]) -> Vec<Vec<f32>> {
        self.runner.run(inputs)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn upload(&self) -> Upload {
        self.runner.upload
    }

    pub fn run_slices(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        self.runner.run_slices(inputs)
    }

    pub fn schedule_step_names(&self) -> Option<Vec<&'static str>> {
        self.runner.schedule_step_names()
    }

    pub fn arena_scratch_bytes(&self) -> Option<u64> {
        self.runner.arena_scratch_bytes()
    }

    pub fn arena_bytes(&self) -> Option<u64> {
        self.runner.arena_bytes()
    }

    pub fn weights_bytes(&self) -> u64 {
        self.runner.weights_bytes()
    }
}

pub fn asr_tokens(frames: usize) -> usize {
    let mut w = frames;
    for _ in 0..3 {
        w = (w + 2 - 3) / 2 + 1;
    }
    w
}

pub fn asr_position_rows(sound: &Model) -> Result<usize> {
    Ok(sound.plan("a.position_embd.weight")?.dims[0])
}

pub fn flat_width(mel_bins: usize) -> usize {
    480 * (mel_bins / 8)
}

pub struct LcToNchwStage {
    pub c: usize,
    pub l: usize,
}

impl LayerStage for LcToNchwStage {
    fn name(&self) -> &str {
        "lc_to_nchw"
    }

    fn emit_layer(
        &self,
        ctx: &mut FlowCtx<'_>,
        input: FlowValue,
    ) -> Result<(FlowValue, StageArtifacts)> {
        let (c, l) = (self.c, self.l);
        let t = emit::h(ctx).transpose_(input.hir_id(), vec![1, 0]);
        let x = emit::reshape(ctx, t, &[1, c as i64, 1, l as i64]);
        let sh = Shape::new(&[1, c, 1, l], DType::F32);
        Ok((
            FlowValue::new(x, sh.clone()),
            StageArtifacts::hidden_only(sh),
        ))
    }
}

pub const DAC_WINDOW: usize = 144;
pub const FRONT_WINDOW: usize = 72;
pub const FRONT_CARRY: usize = FRONT_WINDOW - 1;
pub const DAC_MARGIN: usize = 4;

pub fn window_span(rows: usize, a: usize, b: usize, left: usize, right: usize) -> (usize, usize) {
    (a.saturating_sub(left), (b + right).min(rows))
}

pub fn windows(rows: usize, window: usize, margin: usize) -> Vec<(usize, usize, usize, usize)> {
    debug_assert!(margin < window);
    let mut v = Vec::new();
    let mut a = 0;
    if rows > 0 {
        let b = window.min(rows);
        let (p0, p1) = window_span(rows, a, b, margin, 0);
        v.push((p0, p1, a, b));
        a = b;
    }
    while a < rows {
        let b = (a + window).min(rows);
        let (p0, p1) = window_span(rows, a, b, margin, 0);
        v.push((p0, p1, a, b));
        a = b;
    }
    v
}

pub fn codec_groups() -> Vec<std::ops::Range<usize>> {
    vec![0..4, 4..6, 6..DAC_STAGES]
}

pub fn samples_per_frame() -> usize {
    dac_stage_io(DAC_STAGES, 1).1
}

fn sound_graph_name(stages: &std::ops::Range<usize>, frames: usize, prefix: usize) -> String {
    format!(
        "tts_sound_{}_{}_{frames}_p{prefix}",
        stages.start, stages.end
    )
}

pub fn synthesis_sound_group(
    model: Arc<Model>,
    frames: usize,
    stages: std::ops::Range<usize>,
    prefix: usize,
) -> Result<BuiltModel> {
    let levels = model
        .plan("a.gen.wav.quant.rest.codebook.weight")?
        .ggml_shape[2];
    let d_out = model.plan("a.gen.wav.tfm.in_proj.weight")?.in_out().0;
    let (ch, l) = dac_stage_io(stages.start, frames);
    let mut weights = LoaderWeights::new(model.clone());
    let flow = ModelFlow::new(sound_graph_name(&stages, frames, prefix)).with_profile(profile());
    let flow = if stages.start == 0 {
        flow.input("codes", Shape::new(&[(levels + 1) * frames], DType::F32))
            .layer_stage(QuantDecodeStage {
                model: model.clone(),
                frames,
            })
            .layer_stage(WaveTfmStage {
                model: model.clone(),
                frames,
                heads: 16,
                prefix,
            })
            .layer_stage(LcToNchwStage {
                c: d_out,
                l: frames,
            })
    } else {
        flow.input("codec_in", Shape::new(&[1, ch, 1, l], DType::F32))
    };
    flow.layer_stage(DacStage {
        model,
        frames,
        stages,
    })
    .output("waveform")
    .build(&mut weights)
    .map_err(Into::into)
}

pub fn sound_graph(
    model: &Arc<Model>,
    frames: usize,
    stages: std::ops::Range<usize>,
    prefix: usize,
) -> Result<Compiled> {
    crate::report::compiled(&sound_graph_name(&stages, frames, prefix), || {
        synthesis_sound_group(model.clone(), frames, stages.clone(), prefix)
    })
}

pub struct FrontGraphs {
    model: Arc<Model>,
    stages: std::ops::Range<usize>,
    first: Option<Compiled>,
    first_len: usize,
    next_len: Option<usize>,
    carried: Option<Compiled>,
    built_ms: f64,
}

fn front_lengths(frames: usize) -> (usize, Option<usize>) {
    (
        frames.min(FRONT_WINDOW),
        (frames > FRONT_WINDOW).then_some(FRONT_WINDOW),
    )
}

impl FrontGraphs {
    pub fn build(
        model: &Arc<Model>,
        frames: usize,
        stages: std::ops::Range<usize>,
    ) -> Result<Self> {
        let (first_len, next_len) = front_lengths(frames);
        let t = Stopwatch::start();
        let first = sound_graph(model, first_len, stages.clone(), 0)?;
        Ok(Self {
            model: Arc::clone(model),
            first: Some(first),
            first_len,
            next_len,
            carried: None,
            stages,
            built_ms: t.ms(),
        })
    }

    pub fn pick(&mut self, a: usize) -> Result<(&mut Compiled, usize)> {
        if a == 0 {
            let Some(first) = self.first.as_mut() else {
                bail!("window 0 runs the first window's graph, which has been released");
            };
            return Ok((first, self.first_len));
        }
        if self.carried.is_none() {
            if let Some(len) = self.next_len {
                self.first = None;
                let t = Stopwatch::start();
                self.carried = Some(sound_graph(
                    &self.model,
                    len,
                    self.stages.clone(),
                    FRONT_CARRY,
                )?);
                self.built_ms += t.ms();
            }
        }
        let carried = self.carried.as_mut().ok_or_else(|| {
            anyhow!("window {a} runs past the first, which a part of one chunk or less does not")
        })?;
        Ok((carried, FRONT_WINDOW))
    }

    #[must_use]
    pub fn built_ms(&self) -> f64 {
        self.built_ms
    }
}

pub struct SampleStage {
    pub rows: usize,
    pub sampler: SampleSpec,
}

impl LayerStage for SampleStage {
    fn name(&self) -> &str {
        "sample"
    }

    fn emit_layer(
        &self,
        ctx: &mut FlowCtx<'_>,
        input: FlowValue,
    ) -> Result<(FlowValue, StageArtifacts)> {
        let rows = self.rows;
        let ids = emit::h(ctx).add_node(
            Op::Sample {
                top_k: self.sampler.top_k,
                top_p: self.sampler.top_p,
                temperature: self.sampler.temperature,
                seed: self.sampler.seed,
            },
            vec![input.hir_id()],
            Shape::new(&[rows], DType::F32),
        );
        let sh = Shape::new(&[rows], DType::F32);
        Ok((
            FlowValue::new(ids, sh.clone()),
            StageArtifacts::hidden_only(sh),
        ))
    }
}

pub fn sample_graph(vocab: usize, rows: usize, sampler: SampleSpec) -> Result<BuiltModel> {
    let mut weights = NoWeights;
    let flow = ModelFlow::new(format!("sample_{vocab}_{rows}"))
        .with_profile(profile())
        .input("logits", Shape::new(&[rows, vocab], DType::F32))
        .layer_stage(SampleStage { rows, sampler })
        .output("ids");
    flow.build(&mut weights).map_err(Into::into)
}

pub fn sample_graph_one(vocab: usize, sampler: SampleSpec) -> Result<BuiltModel> {
    sample_graph(vocab, 1, sampler)
}

#[derive(Clone, Copy, Debug)]
pub struct SampleSpec {
    pub top_k: usize,
    pub top_p: f32,
    pub temperature: f32,
    pub seed: u64,
}

pub const MEL_SAMPLE_RATE: f64 = 16000.0;
pub const MEL_WINDOW: usize = 400;
pub const MEL_HOP: usize = 160;

pub fn hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()) as f32)
        .collect()
}

pub fn dft_matrices(n: usize) -> (Vec<f32>, Vec<f32>) {
    let n_freq = n / 2 + 1;
    let mut cos = vec![0f32; n * n_freq];
    let mut sin = vec![0f32; n * n_freq];
    for k in 0..n_freq {
        for i in 0..n {
            let a = 2.0 * std::f64::consts::PI * k as f64 * i as f64 / n as f64;
            cos[i * n_freq + k] = a.cos() as f32;
            sin[i * n_freq + k] = a.sin() as f32;
        }
    }
    (cos, sin)
}

pub fn mel_filters(bins: usize, n_freq: usize, sample_rate: f64, f_max: f64) -> Vec<f32> {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1_000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    let mel = |f: f64| {
        if f >= min_log_hz {
            min_log_mel + (f / min_log_hz).ln() / logstep
        } else {
            f / f_sp
        }
    };
    let hz = |m: f64| {
        if m >= min_log_mel {
            min_log_hz * (logstep * (m - min_log_mel)).exp()
        } else {
            f_sp * m
        }
    };
    let (m_lo, m_hi) = (mel(0.0), mel(f_max));
    let points: Vec<f64> = (0..bins + 2)
        .map(|i| hz(m_lo + (m_hi - m_lo) * i as f64 / (bins + 1) as f64))
        .collect();
    let mut fb = vec![0f32; n_freq * bins];
    for m in 0..bins {
        let (lo, mid, hi) = (points[m], points[m + 1], points[m + 2]);
        let area = if hi > lo { 2.0 / (hi - lo) } else { 0.0 };
        for f in 0..n_freq {
            let freq = f as f64 * sample_rate / ((n_freq - 1) * 2) as f64;
            let v = if freq >= lo && freq <= mid {
                (freq - lo) / (mid - lo)
            } else if freq > mid && freq <= hi {
                (hi - freq) / (hi - mid)
            } else {
                0.0
            };
            fb[f * bins + m] = (v * area) as f32;
        }
    }
    fb
}

pub struct MelStage {
    pub frames: usize,
    pub bins: usize,
    pub window: usize,
    pub hop: usize,
    pub batch: usize,
}

impl LayerStage for MelStage {
    fn name(&self) -> &str {
        "mel_frontend"
    }

    fn emit_layer(
        &self,
        ctx: &mut FlowCtx<'_>,
        input: FlowValue,
    ) -> Result<(FlowValue, StageArtifacts)> {
        let (t, bins, n, hop) = (self.frames, self.bins, self.window, self.hop);
        let batch = self.batch.max(1);
        let samples = hop * t;
        let raw = t + 1;
        let n_freq = n / 2 + 1;

        let rows = emit::reshape(ctx, input.hir_id(), &[batch as i64, samples as i64]);
        let padded = emit::pad_axis(ctx, rows, 2, 1, n / 2, n / 2, PadMode::Reflect);
        let span = samples + n;
        let wide = emit::reshape(ctx, padded, &[(batch * span) as i64]);
        let mut indices = Vec::with_capacity(batch * raw * n * 8);
        for b in 0..batch {
            for i in 0..raw {
                for j in 0..n {
                    indices.extend_from_slice(&(((b * span + i * hop + j) as i64).to_le_bytes()));
                }
            }
        }
        let ids = ctx.hir().mir(
            Op::Constant { data: indices },
            vec![],
            Shape::new(&[batch * raw * n], DType::I64),
        );
        let flat = emit::gather(ctx, wide, ids);
        let frames = emit::reshape(ctx, flat, &[(batch * raw) as i64, n as i64]);

        let w = ctx.synth_param(
            "mel.window",
            hann_window(n),
            Shape::new(&[1, n], DType::F32),
        );
        let w = emit::expand(ctx, w, &[batch * raw, n]);
        let xw = emit::mul(ctx, frames, w);

        let (cos, sin) = dft_matrices(n);
        let cos = ctx.synth_param("mel.dft.cos", cos, Shape::new(&[n, n_freq], DType::F32));
        let sin = ctx.synth_param("mel.dft.sin", sin, Shape::new(&[n, n_freq], DType::F32));
        let re = emit::h(ctx).mm(xw, cos);
        let im = emit::h(ctx).mm(xw, sin);
        let re2 = emit::mul(ctx, re, re);
        let im2 = emit::mul(ctx, im, im);
        let power = emit::add(ctx, re2, im2);

        let fb = ctx.synth_param(
            "mel.filters",
            mel_filters(bins, n_freq, MEL_SAMPLE_RATE, MEL_SAMPLE_RATE / 2.0),
            Shape::new(&[n_freq, bins], DType::F32),
        );
        let mel = emit::h(ctx).mm(power, fb);
        let floor = emit::constant(ctx, &[batch * raw, bins], 1e-10);
        let short = emit::sub(ctx, floor, mel);
        let short = emit::act(ctx, Activation::Relu, short, &[batch * raw, bins]);
        let mel = emit::add(ctx, mel, short);
        let ln10 = emit::constant(
            ctx,
            &[batch * raw, bins],
            1.0 / std::f64::consts::LN_10 as f32,
        );
        let log = emit::act(ctx, Activation::Log, mel, &[batch * raw, bins]);
        let log = emit::mul(ctx, log, ln10);

        let log = emit::reshape(ctx, log, &[batch as i64, raw as i64, bins as i64]);
        let mx = emit::reduce_max(ctx, log, &[1, 2], &[batch, 1, 1]);
        let minus8 = emit::constant(ctx, &[batch, 1, 1], -8.0);
        let thresh = emit::add(ctx, mx, minus8);
        let thresh = emit::expand(ctx, thresh, &[batch, raw, bins]);
        let low = emit::sub(ctx, log, thresh);
        let low = emit::act(ctx, Activation::Relu, low, &[batch, raw, bins]);
        let clamped = emit::add(ctx, thresh, low);
        let four = emit::constant(ctx, &[batch, raw, bins], 4.0);
        let shifted = emit::add(ctx, clamped, four);
        let quarter = emit::constant(ctx, &[batch, raw, bins], 0.25);
        let out = emit::mul(ctx, shifted, quarter);

        let out = emit::narrow(ctx, out, 1, 0, t);
        let t1 = emit::h(ctx).transpose_(out, vec![0, 2, 1]);
        let y = emit::reshape(ctx, t1, &[batch as i64, 1, bins as i64, t as i64]);
        let sh = Shape::new(&[batch, 1, bins, t], DType::F32);
        Ok((
            FlowValue::new(y, sh.clone()),
            StageArtifacts::hidden_only(sh),
        ))
    }
}

pub fn mel_frontend(frames: usize, bins: usize, batch: usize) -> Result<BuiltModel> {
    let (window, hop) = (MEL_WINDOW, MEL_HOP);
    let batch = batch.max(1);
    let samples = hop * frames;
    let mut weights = NoWeights;
    let flow = ModelFlow::new(format!("mel_{frames}x{batch}"))
        .with_profile(profile())
        .input("audio", Shape::new(&[batch * samples], DType::F32))
        .layer_stage(MelStage {
            frames,
            bins,
            window,
            hop,
            batch,
        })
        .output("mel");
    flow.build(&mut weights).map_err(Into::into)
}

pub struct NoWeights;

impl mahbot_rlx_flow::WeightSource for NoWeights {
    fn take(&mut self, key: &str, _transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        bail!("the mel front end has no weights, but `{key}` was asked for")
    }

    fn has(&self, _key: &str) -> bool {
        false
    }
}

pub fn stream_bytes(graph: &mahbot_rlx_ir::Graph) -> u64 {
    let mut live: std::collections::HashSet<mahbot_rlx_ir::NodeId> =
        graph.outputs.iter().copied().collect();
    let mut stack: Vec<mahbot_rlx_ir::NodeId> = graph.outputs.clone();
    while let Some(id) = stack.pop() {
        for &input in &graph.node(id).inputs {
            if live.insert(input) {
                stack.push(input);
            }
        }
    }
    let mut total = 0u64;
    for node in graph.nodes() {
        let reads_weights = matches!(
            node.op,
            mahbot_rlx_ir::Op::DequantMatMul { .. }
                | mahbot_rlx_ir::Op::MatMul
                | mahbot_rlx_ir::Op::Conv { .. }
                | mahbot_rlx_ir::Op::ConvTranspose2d { .. }
        );
        if !reads_weights || !live.contains(&node.id) {
            continue;
        }
        let Some(weight) = node.inputs.get(1) else {
            continue;
        };
        let weight = graph.node(*weight);
        if !matches!(weight.op, mahbot_rlx_ir::Op::Param { .. }) {
            continue;
        }
        total += weight.shape.size_bytes().unwrap_or(0) as u64;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::{
        CHUNK_MASK_DROP, FRONT_WINDOW, Head, Lfm3Config, Lfm3Layer, Lfm3Plan, MIN_BOUND_ROWS,
        Retention, front_lengths, lfm3_chunk_mask, lfm3_step_mask, resident_rows, resident_slots,
        ring_slots, windows,
    };

    fn lfm3_config(kinds: Vec<Lfm3Layer>) -> Lfm3Config {
        Lfm3Config {
            context_length: 4096,
            d: 8,
            ffn: 16,
            heads: 2,
            head_dim: 4,
            eps: 1e-5,
            rope_base: 1e6,
            rope_base_swa: 1e4,
            rope_dim: 4,
            window: 4,
            conv_width: 3,
            head: Head::Tied {
                table: "token_embd.weight",
                vocab: 32,
            },
            kinds,
            rope_freqs: Vec::new(),
            sampling: crate::loader::Sampling::default(),
        }
    }

    #[test]
    fn a_decode_mask_reads_the_keys_the_window_shows_and_the_scratch_row_only() {
        let causal = lfm3_step_mask(3, 8, 8, None);
        assert_eq!(
            causal,
            vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            "every key before the position, the append's scratch row, and nothing else"
        );
        assert_eq!(
            lfm3_step_mask(6, 8, 4, None),
            vec![1.0, 1.0, 1.0, 1.0, 1.0],
            "a full bounded plane marks every kept slot and the scratch row"
        );
        assert_eq!(
            lfm3_step_mask(2, 8, 4, None),
            vec![1.0, 1.0, 0.0, 0.0, 1.0],
            "before the bound fills, only the keys written so far are visible"
        );
        // A window of two over a context of eight is a ring of three slots: positions 5 and 6 the
        // step reads, slot 1 the key at position 4 that just left the window, and slot 3 the append.
        assert_eq!(
            lfm3_step_mask(7, 8, 8, Some(2)),
            vec![1.0, 0.0, 1.0, 1.0],
            "a wrapped plane marks the slots its window still shows, not the rows its positions were"
        );
        assert_eq!(
            lfm3_step_mask(1, 8, 8, Some(256)),
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            "a window wider than the context never wraps, so the slots are the positions"
        );
        assert_eq!(
            lfm3_step_mask(300, 4096, 4096, Some(2)),
            lfm3_step_mask(3, 4096, 4096, Some(2)),
            "the same window one ring later reads the same slots"
        );
    }

    #[test]
    fn a_plane_holds_the_slots_its_mask_can_show_and_never_more() {
        assert_eq!(
            ring_slots(4096, None),
            4096,
            "a whole-context layer holds it all"
        );
        assert_eq!(
            ring_slots(4096, Some(256)),
            257,
            "a windowed layer holds its window"
        );
        assert_eq!(
            ring_slots(140, Some(256)),
            140,
            "and never more than the call has"
        );
        assert_eq!(
            (
                resident_rows(4096, 4096, Some(256)),
                resident_rows(140, 140, Some(256))
            ),
            (258, 141),
            "the append's scratch row follows the ring"
        );
        assert_eq!(
            (
                resident_slots(4096, 300, None),
                resident_rows(4096, 300, None)
            ),
            (300, 301),
            "a bounded whole-context plane holds its bound and the scratch row"
        );
        assert_eq!(
            resident_rows(4096, 2, Some(256)),
            258,
            "a bound below the window does not shrink the windowed ring"
        );
    }

    #[test]
    fn the_sink_recent_rule_keeps_the_head_and_a_compact_recent_ring() {
        let r = Retention::of(10);
        assert_eq!(
            r,
            Retention {
                bound: 10,
                sinks: 5,
                recent: 5
            },
            "half the bound up to the sink cap is pinned at the head"
        );
        assert_eq!(
            (0..10).map(|p| r.slot(p)).collect::<Vec<_>>(),
            (0..10).collect::<Vec<_>>(),
            "before the bound fills a position occupies its own slot"
        );
        assert_eq!(
            (10..20).map(|p| r.slot(p)).collect::<Vec<_>>(),
            vec![5, 6, 7, 8, 9, 5, 6, 7, 8, 9],
            "past the bound the recent ring rewrites only its own slots, the sinks pinned"
        );
        assert_eq!(
            (Retention::of(4096)).sinks,
            64,
            "a long call pins at most the sink cap"
        );
        assert_eq!(
            Retention::of(MIN_BOUND_ROWS),
            Retention {
                bound: 2,
                sinks: 1,
                recent: 1
            },
            "the floor still has one sink and one recent slot"
        );
    }

    #[test]
    fn a_prompt_chunk_reads_the_plane_and_its_own_rows_only() {
        // A whole-context layer at capacity 8: 8 slots plus the append's scratch row (index 8),
        // then the chunk's two rows at 9 and 10. Query 0 sees only chunk row 0; query 1 sees both.
        let mask = lfm3_chunk_mask(0, 2, 8, 8, None);
        assert_eq!(mask.len(), 2 * (resident_rows(8, 8, None) + 2));
        let keys = resident_rows(8, 8, None) + 2;
        let mut want = vec![CHUNK_MASK_DROP; keys];
        want[9] = 0.0;
        assert_eq!(&mask[..keys], want.as_slice());
        assert_eq!(&mask[keys * 2 - 2..keys * 2], &[0.0, 0.0]);
        // Past the start, the plane's earlier slots are visible and its scratch slot stays hidden.
        let mask = lfm3_chunk_mask(3, 1, 8, 8, None);
        let keys = resident_rows(8, 8, None) + 1;
        let mut want = vec![CHUNK_MASK_DROP; keys];
        want[..3].fill(0.0);
        want[keys - 1] = 0.0;
        assert_eq!(&mask[..keys], want.as_slice());
        // A bounded whole-context plane: the held slots are 0..min(pos, bound) compactly and the
        // chunk's own rows follow them.
        let mask = lfm3_chunk_mask(3, 1, 8, 4, None);
        let keys = resident_rows(8, 4, None) + 1;
        let mut want = vec![CHUNK_MASK_DROP; keys];
        want[..3].fill(0.0);
        want[keys - 1] = 0.0;
        assert_eq!(&mask[..keys], want.as_slice());
        // A windowed layer past a wrap: slots 0,1,2; query at 3 sees slots 1 and 2 and its own
        // chunk row; query at 4 sees slots 2 and 0 (the ring wrapped) and both chunk rows.
        let mask = lfm3_chunk_mask(3, 2, 8, 8, Some(2));
        let keys = resident_rows(8, 8, Some(2)) + 2;
        assert_eq!(
            &mask[..keys],
            &[
                CHUNK_MASK_DROP,
                0.0,
                0.0,
                CHUNK_MASK_DROP,
                0.0,
                CHUNK_MASK_DROP
            ]
        );
        assert_eq!(
            &mask[keys..2 * keys],
            &[
                CHUNK_MASK_DROP,
                CHUNK_MASK_DROP,
                0.0,
                CHUNK_MASK_DROP,
                0.0,
                0.0
            ]
        );
    }

    #[test]
    fn the_plan_states_every_layer_and_refuses_mixed_key_widths() {
        let plan = Lfm3Plan::of(&lfm3_config(vec![
            Lfm3Layer::ShortConv,
            Lfm3Layer::Attention {
                kv_heads: 2,
                windowed: false,
            },
            Lfm3Layer::Attention {
                kv_heads: 2,
                windowed: true,
            },
        ]))
        .expect("attention layers of one key width");
        assert_eq!(
            plan.side_outputs
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["snext0", "knew1", "vnew1", "knew2", "vnew2"],
            "the sides follow the logits in layer order"
        );
        assert_eq!(
            (plan.planes, plan.blocks, plan.hkv, plan.state_elems),
            (2, 1, 8, 16),
            "the planes, the blocks, the key row's width and the state block's size"
        );
        assert_eq!(
            plan.logits + 1 + plan.side_outputs.len(),
            7,
            "every side the plan names is one output of the pass"
        );
        assert!(
            Lfm3Plan::of(&lfm3_config(vec![
                Lfm3Layer::Attention {
                    kv_heads: 1,
                    windowed: false,
                },
                Lfm3Layer::Attention {
                    kv_heads: 2,
                    windowed: true,
                },
            ]))
            .is_err(),
            "two key widths cannot share one resident plane"
        );
    }

    #[test]
    fn the_row_tables_are_declared_by_the_packed_route_and_never_as_f32_images() {
        let src: String = include_str!("graphs.rs")
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        for name in [
            "a.gen.code.embd.weight",
            "a.gen.wav.quant.rest.codebook.weight",
            "a.gen.wav.quant.first.codebook.weight",
        ] {
            assert!(
                src.contains(&format!("emit::row_table(ctx,model,\"{name}\")")),
                "`{name}` is not declared by `emit::row_table`"
            );
            assert!(
                !src.contains(&format!("f32_param(ctx,model,\"{name}\"")),
                "`{name}` is declared as an f32 image — it is a packed row table"
            );
        }
    }

    #[test]
    fn the_codec_windows_tile_the_part_and_clip_at_its_edges() {
        for (rows, window, margin) in [
            (0usize, 144usize, 4usize),
            (1, 144, 4),
            (144, 144, 4),
            (145, 144, 4),
            (330, 144, 4),
            (200, 72, 4),
            (7, 3, 0),
        ] {
            let v = windows(rows, window, margin);
            for w in v.windows(2) {
                assert_eq!(
                    w[0].3, w[1].2,
                    "rows={rows}: a core starts where the last ended"
                );
            }
            for &(p0, p1, a, b) in &v {
                assert!(
                    p0 <= a && a < b && b <= p1 && p1 <= rows,
                    "rows={rows}: core {a}..{b} is not inside its span {p0}..{p1}"
                );
                assert!(
                    p0 + margin >= a && p1 - p0 <= window + margin,
                    "rows={rows}: span {p0}..{p1} reaches past its core's left margin"
                );
            }
            let covered: Vec<(usize, usize)> = v.iter().map(|w| (w.2, w.3)).collect();
            assert!(
                covered.is_empty() || (covered[0].0 == 0 && covered[covered.len() - 1].1 == rows),
                "rows={rows}: the cores cover the part"
            );
        }
        assert_eq!(
            windows(330, 144, 4),
            vec![(0, 144, 0, 144), (140, 288, 144, 288), (284, 330, 288, 330)]
        );
    }

    #[test]
    fn a_part_runs_two_front_graphs_at_most() {
        assert_eq!(front_lengths(40), (40, None));
        assert_eq!(front_lengths(FRONT_WINDOW), (72, None));
        assert_eq!(front_lengths(FRONT_WINDOW + 1), (72, Some(72)));
        assert_eq!(front_lengths(330), (72, Some(72)));
    }

    #[test]
    fn an_empty_parameter_with_elements_is_unresolved_rather_than_run_on_zeros() {
        use super::bind_route;

        let kept = std::sync::Arc::new(vec![1.0f32]);
        assert!(matches!(
            bind_route(&[], Some(&kept), false, true),
            Some(values) if values == [1.0]
        ));
        assert!(bind_route(&[1.0], None, true, true).is_none());
        assert!(bind_route(&[], None, false, true).is_none());
        assert!(matches!(
            bind_route(&[], None, false, false),
            Some(values) if values.is_empty()
        ));
        assert!(matches!(
            bind_route(&[1.0], None, false, true),
            Some(values) if values == [1.0]
        ));
        let message = format!("{:#}", super::unresolved("a.conv_out.weight"));
        assert!(
            message.contains("a.conv_out.weight") && message.contains("not run on zeros"),
            "{message}"
        );
    }

    #[test]
    fn a_packed_parameter_with_no_declared_length_is_refused_by_name() {
        use super::declared_len;

        let declared = std::collections::HashMap::from([("w\0q", 144usize), ("z\0q", 0)]);
        assert_eq!(declared_len(&declared, "w\0q").unwrap(), 144);
        let zero = format!("{:#}", declared_len(&declared, "z\0q").unwrap_err());
        assert!(
            zero.contains("`z\0q`") && zero.contains("zero bytes"),
            "{zero}"
        );
        let absent = format!("{:#}", declared_len(&declared, "v\0q").unwrap_err());
        assert!(
            absent.contains("`v\0q`") && absent.contains("not a U8 parameter"),
            "{absent}"
        );
    }
}
