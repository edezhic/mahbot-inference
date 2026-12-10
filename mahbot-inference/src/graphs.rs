// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The role graphs, assembled on `mahbot-rlx-flow`.
//!
//! Each graph is one `ModelFlow` plus one `LayerStage`; the stage emits the
//! blocks through the loader's helpers (`emit.rs`) and the flow carries the
//! result to a `Graph` a session can compile. Every decision that shapes the
//! graphs is visible here: the sound stage is a separate graph from the body and runs
//! host-unpacked weights, ConvTranspose uses the backend's transposed
//! convolution, and the codec reads its codebook by index.
//!
//! Shapes are taken from the files themselves (`Config` / `ClipConfig` merged
//! from the metadata), not written down as constants: that is the point of doing
//! the loading ourselves.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, anyhow, bail};
use mahbot_rlx_flow::{BuiltModel, FlowCtx, FlowValue, LayerStage, ModelFlow, StageArtifacts};
use mahbot_rlx_ir::hir::HirGraphExt;
use mahbot_rlx_ir::op::{Activation, MaskKind, PadMode};
use mahbot_rlx_ir::{DType, HirNodeId, Op, Shape};

use crate::emit::{self, LoaderWeights, PairWeights};
use crate::loader::{Head, Model, Pair};
use crate::readahead;
use crate::report::Stopwatch;

// ── generic block: Qwen3 body and CLIP encoder are the same skeleton ──

#[derive(Clone, Copy)]
pub struct BlkSpec {
    pub d: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    /// RMSNorm (Qwen3 / wave transformer) vs LayerNorm with bias (CLIP).
    pub rms: bool,
    /// gate+up+SiLU vs up/GELU/down.
    pub gated: bool,
    pub qk_norm: bool,
    pub rope: bool,
    pub bias: bool,
    pub causal: bool,
    /// LayerScale on both residual branches.
    pub ls: bool,
    pub norm1: &'static str,
    pub norm2: &'static str,
    pub o_name: &'static str,
}

/// Emit one block over `m` rows of `seq` sequence positions each, so `m / seq`
/// independent sequences share the weights in one pass. `seq == m` is the one
/// sequence every other graph here uses, and the graph it emits is unchanged.
///
/// `qkv_fused` takes the block's three attention input projections from the one wide
/// parameter the graph's fuse joins (`{p}.qkv.fused`) instead of three passes over the
/// three tensors: the same bytes, read in one pass and split back into q/k/v along the
/// output rows.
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

    // The three projections: one fused packed pass over the wide parameter the fuse joins
    // when the file's q/k/v share one, three separate passes when they cannot. The biases
    // ride outside the multiply, as the caller adds them below.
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
    // Head-major in, head-major out: the core picks the layout by "does axis 1
    // hold `num_heads`?" (`mahbot-rlx-ir/src/attention_layout.rs::attention_geom`), so a
    // rows-first `[1, S, H, D]` is misread as head-major whenever `S == H`.
    // Head-major is unambiguous at any `S`, so every block here hands it over;
    // at `seq == 1` moving the length-1 axis keeps every element in place, so
    // the declaration alone is that layout and no step is needed.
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
    // The declared output shape is the operands' own head-major layout.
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

// ── the ASR audio encoder (recognition's sound stage) ──────────────

/// Recognition's `mmproj`, split at the point where a group pass wants it: the
/// three stride-2 `3×3` convs and the flatten ([`EncoderConvs`]), then everything
/// after them ([`EncoderTail`]) — linear, norm and attention, which one pass can
/// carry for a whole group. [`asr_encoder`] chains the two into the one graph every
/// single-chunk path runs — the one-shot reading, the wake window and a ladder rung below
/// the grouping threshold; [`asr_encoder_front`] and [`asr_encoder_tail`] expose the
/// pieces a grouped pass drives, the front one window per call and the tail over the
/// whole group.
///
/// `batch` independent windows ride the convs' own batch axis, one image per panel,
/// so these three `3×3` convs keep the im2col route they take on their own
/// (`the_conv_front_keeps_its_panel_route_at_the_pairs_batch` pins it). The routes
/// still gated on a unit batch — the 1×1 pointwise GEMM, the 1-D tiled lift, the
/// cooperative implicit GEMM — are ones this front never takes at any batch.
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

        // Three stride-2 3×3 convs: 128 mel bins → 16, frames → tokens. Both
        // axes halve every time, so the token count is frames/8 once the mel
        // axis has bottomed out at 128/8 = 16.
        let mut cur_len = self.frames;
        // Declared height of the current tensor: it halves from `mel_bins`.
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
        // Per token: (channel, mel) with the channel major — 480·16 = 7680.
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

/// The rest of the sound stage over `batch * tokens` rows of the front's width:
/// the `conv_out` linear, the position table, the CLIP blocks and `post_ln` —
/// one weight read for the whole group.
pub struct EncoderTail {
    pub model: Arc<Model>,
    pub frames: usize,
    /// Independent windows in the pass; each carries its own `tokens` rows.
    pub batch: usize,
    /// The blocks' three attention input projections share one wide packed parameter, so
    /// every block reads q/k/v as one pass; false means each block reads them as three
    /// separate passes. The shipped `mmproj` fuses, so its encoder never takes that form.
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

        // `conv_out` is a linear layer, not a convolution: [flat → dim], no
        // bias. The checkpoint carries it as `a.conv_out.weight`.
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
        // The position table is one sequence wide, so a group is added one
        // sequence at a time; with one sequence it is the plain add.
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

/// The recognition sound graph for a mel window of `frames` frames: the convs
/// and the tail chained into one graph, `batch` windows at a time.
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

/// The conv front on its own, one window per call: `mel` → `[tokens, flat]`. A group
/// pass leaves it at a unit batch on purpose — its im2col panel is cut to a fixed budget over
/// the output's spatial axis, and a batch shares that budget, so a group's images would narrow
/// every chunk by the group's factor — and shares the whole group's weight reads in
/// [`asr_encoder_tail`] instead.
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

/// The tail over `batch * tokens` rows of the front's width: `flat` →
/// `[batch * tokens, dim]`, one weight read for the whole group.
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

// ── the ASR projector: sound → body ────────────────────────────────

/// The projector that carries the recognition sound stage's tokens into the
/// body's width: two linear layers with an erf-GELU between them, straight from
/// `mm.a.mlp.1/2` of the `mmproj` (the reference builds it as
/// `build_ffn(..., FFN_GELU_ERF)`). It is a graph of its own, on the sound
/// file's host-unpacked weights, like the encoder it follows.
pub struct ProjectorStage {
    pub model: Arc<Model>,
    /// Rows in (the encoder's `dim`) — one mel window's tokens times the batch the
    /// front end carries — and the body's width out.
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
        // `Activation::Gelu` is the erf form on the processor path too, which is
        // what the reference asks for (`FFN_GELU_ERF`), not the tanh fit.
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

/// The compile profile every graph in this crate uses.
///
/// `Direct` lowering. A `fusion.skip` field is not a switch the engine reads;
/// fusion is controlled by `skip_fusion`, so
/// fusions do happen and no conclusion may rest on a "fusion off" profile.
pub fn profile() -> mahbot_rlx_flow::CompileProfile {
    let mut p = mahbot_rlx_flow::CompileProfile::encoder();
    p.fusion.policy = mahbot_rlx_flow::FusionPolicyKind::Direct;
    p
}

/// Compile an encoder-style graph — the tagger's ViT — for the device this run chose,
/// with the weight-concat fusions off for the one compile that reads the switch,
/// restoring the process's previous overrides on return.
///
/// `FuseSharedInputMatMul` builds q/k/v — and gate/up — as ONE `Concat` over
/// the three weights. That takes the multiply's B out of the `Param` role, and
/// every cooperative f16 family is admitted only for a weight-side `Param`;
/// worse, the F16 `Concat` node makes the runtime's `prepare_f32_exec_graph` see
/// a low-precision *arithmetic* node and promote the whole graph to f32, which
/// takes every multiply the graph has left off the kernel too.
///
/// The switch is process-global, so it is installed here, around this compile,
/// and restored on return. Installing it while the graph is built would leak it
/// into every later compile in the process, and two compiles of one graph would
/// then differ in fusion as well as precision. An install and its restore are
/// atomic per key, but a compile reads its switches over its whole duration and
/// needs them stable throughout, which per-key atomicity does not give — and a
/// second compile installing the same key would defeat this one's restore. So a
/// compile that installs a switch holds `FUSION_SCOPE` for its whole duration.
pub fn compile_encoder(built: BuiltModel) -> Result<Compiled> {
    static FUSION_SCOPE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    // The lock is declared before the override, so the override is restored before
    // the lock is released.
    let _scope = FUSION_SCOPE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let _fusions =
        mahbot_rlx_ir::env::RuntimeOverrides::install([("RLX_NO_WEIGHT_CONCAT_FUSION", "1")]);
    Compiled::new(built)
}

// ── the body with the attention state carried between windows ──────

/// The 28 blocks of a body **with the keys and values of everything already
/// seen carried in** — the KV cache as the graph sees it: one cell per layer,
/// head and element width, its size chosen by the caller.
///
/// The state is one tensor pair per layer, `[layers, pre, kv_heads·head_dim]`,
/// read as `kpre`/`vpre`. What is published back is only the window's own rows,
/// which the caller appends to its own cache — the band is never rebuilt just to
/// be handed on.
/// Attention is **causal over `[cache ; window]`** — not a sliding window: the
/// cache holds the past, the queries are the new rows, and a query must reach
/// every earlier position. (The state is RoPE'd before it is stored, exactly as
/// in [`BodyStateStage`], so the positions the caller puts in `cos`/`sin` are
/// the ones the query and key rows keep in the whole sequence.) The plane cache's
/// `m > 1` arm is the exception: its mask is causal against the cache and not
/// among its own rows (see [`BodyStateStage::plane_cache`]).
///
/// `prefix == 0` is the first window: nothing to read, ordinary causal attention
/// over the window alone, and the state published is the window's own rows.
///
/// [`BodyStateStage::layers`] is which of the file's blocks this graph carries:
/// the whole body (the default) or a range of the file's blocks.
pub struct BodyStateStage {
    pub model: Arc<Model>,
    /// Rows in this window.
    pub m: usize,
    /// Rows already in the cache.
    pub prefix: usize,
    /// The blocks this graph holds, `0..cfg.layers` for a whole body. The cache
    /// pair is `[layers.len(), pre, …]` — the **group's** slice, in the group's
    /// own order — so a block's row in it is its position in this range
    /// (`i - layers.start`), never the file's block number, which is what the
    /// weights are named by.
    pub layers: std::ops::Range<usize>,
    /// A **fixed-capacity** cache: the stage takes a `mask` input
    /// `[1, prefix + m]` (`1` = a row that is written) instead of a causal mask,
    /// so one graph serves the whole part and each step only rewrites the cache.
    /// False for the growing cache, where the shape itself says what is written.
    pub masked: bool,
    /// The cache's axes: `[capacity, layers, hkv]` when true (a step's row for
    /// all layers is contiguous), `[layers, capacity, hkv]` when false.
    pub row_first: bool,
    /// The file's own head on the same row, published as the `logits` side
    /// output: the body and its head are one graph and one fence per frame.
    pub head: bool,
    /// Per-layer carried caches, in the attention's row layout: `[prefix + 1, hkv]`
    /// for a decode step, whose spare row at `prefix` an in-graph `KvAppend`
    /// writes, and `[prefix, hkv]` for a step of more rows, whose candidates join
    /// the operand instead. Either way the new rows are also fed device-side after
    /// the step. Requires `masked` and `row_first`; one row per step is the decode.
    ///
    /// `m > 1` rows are a **cost arm**, not a verification pass: the mask is one
    /// key mask broadcast over every query row (see [`plane_rows`]), so the rows
    /// are not causal among themselves and their logits are not the model's
    /// greedy choices. [`BodyStateStage::lane_cache`] is the arrangement in which
    /// they are independent.
    pub plane_cache: bool,
    /// The plane cache holds one **independent** cache per row — a decode lane — rather
    /// than one cache the rows share. Each lane's planes are `[m, prefix + 1, hkv]`, the
    /// step's row lands in every lane's own spare row at `prefix`, and the mask is
    /// `[m, prefix + 1]`: one key-padding row per lane, so a lane attends to its own
    /// written prefix and nothing of its neighbours'. Requires `plane_cache`.
    ///
    /// The rows are then genuinely independent decodes, which is what
    /// [`body_lanes_chain_planes`] builds and what the shared-cache arm above is not.
    pub lane_cache: bool,
    /// Pack a block's cache input as `[capacity / rows, rows · layers · hkv]`
    /// and publish this block's new rows as one row of the same width. The
    /// memory is still the row-first `[capacity, layers, hkv]`; only the
    /// declared row is wider, so one `feed_kv_row` carries every row of a block
    /// instead of one submission per row.
    pub packed_feed: bool,
    /// How the block's attention input is emitted; [`AttentionFuse`] says why one form serves
    /// the whole graph and which one a file takes.
    pub fuse: AttentionFuse,
    /// gate+up share the one wide parameter `*.gate_up.fused`. Independent of
    /// [`BodyStateStage::fuse`]: a file can share the feed-forward's pair and not the
    /// attention's.
    pub fused_gate_up: bool,
}

/// How a block's three attention input projections are emitted. One form serves the whole
/// graph, because a fuse is all-or-nothing over the layers ([`fuse_projection`]).
///
/// `Qk` is what both shipped bodies take. `Qkv` needs `attn_v` to share q and k's scheme on
/// every layer, which the pinned files do not, and `Separate` fires only if q and k stop
/// sharing theirs: neither is reachable for a shipped file, and both are kept for a file that
/// makes them reachable. The `Separate` arm is built by `body_qk` and `loop_shape` — the
/// emission, not the decision that picks it — and `Qkv` has no test at all, because building
/// it needs a file that admits the three-way join.
#[derive(Clone, Copy, Debug)]
pub enum AttentionFuse {
    /// Three multiplies, each on its own parameter: what a file whose projections share no
    /// scheme takes.
    Separate,
    /// One multiply over `*.qk.fused` with `v` on its own — the pinned body, whose `v` is
    /// Q6_K on half the layers while q and k are Q4_K on every one.
    Qk,
    /// One multiply over `*.qkv.fused`.
    Qkv,
}

impl AttentionFuse {
    /// The parts this form joins and the joined parameter's name, or `None` for the form that
    /// joins nothing: the one home for the form-to-name mapping, which the product's planning
    /// and the tests that build one arm by hand both read.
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
        // The plane cache reads a `[prefix + m]`-key operand built without a pass
        // over the cache, so it needs a mask and the row-first layout the spare
        // rows assume.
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
        // The group this graph carries, not the whole file: a split body's block
        // index (`blk.{i}`) stays the file's own, so the same weights are read.
        let layers = self.layers.len();
        let eps = cfg.eps;
        // Rows each layer hands on: this window's own, appended by the caller.
        let out_rows = m;

        let (cos, sin) = (
            emit::h(ctx).input("cos", Shape::new(&[m, hd / 2], DType::F32)),
            emit::h(ctx).input("sin", Shape::new(&[m, hd / 2], DType::F32)),
        );
        // A lane cache reads one key-padding row per lane — that lane's own written
        // prefix — so the mask is `[lanes, prefix + 1]` rather than one row broadcast
        // over every query row.
        let mask = self.masked.then(|| {
            let dims: [usize; 2] = if self.lane_cache {
                [m, pre + 1]
            } else {
                [1, pre + m]
            };
            emit::h(ctx).input("mask", Shape::new(&dims, DType::F32))
        });
        // The plane cache's per-layer inputs, already in the attention's row
        // layout: `[prefix + 1, hkv]` for a decode step, whose spare row the
        // in-graph append writes, and `[prefix, hkv]` for a step of more rows,
        // whose candidates join the operand instead (see [`plane_rows`]). Created
        // here so the loop below reads them by layer index.
        let plane_in: Option<Vec<(HirNodeId, HirNodeId)>> = self.plane_cache.then(|| {
            // A lane cache always keeps the spare row every lane's step is appended to, and one
            // cache per lane ahead of it; the shared-cache arm keeps the spare row only for a
            // one-row step (see [`plane_rows`]).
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
            // The fixed-capacity body keeps its cache **row-first**:
            // `[capacity, layers, hkv]`, so the new row of all layers of a step is
            // contiguous and the caller folds it in with one device-side feed. The
            // growing cache keeps the old layer-first layout. A packed feed
            // declares the same bytes as `[capacity / rows, rows · layers · hkv]`,
            // so one feed covers a whole block; the reshape below restores the
            // attention layout.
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
        // One transpose per submission, not one per block: the rest of the stage
        // reads a layer's `[pre, hkv]` slice exactly as it did layer-first.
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
        // `gi` is this block's row in the group's own cache slice — the layer
        // index `i` is the file's, which the weights are named by, but the
        // `kpre`/`vpre` input holds `layers.len()` rows, so indexing it by `i`
        // would read past the slice for every group but the first.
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

            // Per-head qk-norm, then RoPE at the window's own positions. Each
            // projection's norm and rotation are emitted back to back, with nothing
            // between them but the layout reshape: the backend folds the pair into one
            // dispatch only when the window between them holds nothing else
            // (`detect_norm_rope_pattern`), and emitting both norms before both
            // rotations costs a dispatch per projection.
            let q3 = vec![1, m as i64, (nh * hd) as i64];
            let kv3 = vec![1, m as i64, hkv as i64];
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
                // One query row per lane over that lane's own cache: the batch axis is
                // the lane, and the projections reshape straight into the attention's
                // layout because the cache already carries it.
                (
                    emit::reshape(ctx, q, &[m as i64, 1, nh as i64, hd as i64]),
                    emit::reshape(ctx, k, &[m as i64, 1, nkv as i64, hd as i64]),
                    emit::reshape(ctx, v, &[m as i64, 1, nkv as i64, hd as i64]),
                )
            } else if plane_in.is_some() {
                // The attention reads `[1, rows, heads, dim]` and the cache is
                // already in that layout, so there is nothing to permute: the
                // projections reshape into it directly.
                (
                    emit::reshape(ctx, q, &[1, m as i64, nh as i64, hd as i64]),
                    emit::reshape(ctx, k, &[1, m as i64, nkv as i64, hd as i64]),
                    emit::reshape(ctx, v, &[1, m as i64, nkv as i64, hd as i64]),
                )
            } else {
                (
                    head_major(ctx, q, m, nh, hd),
                    head_major(ctx, k, m, nkv, hd),
                    head_major(ctx, v, m, nkv, hd),
                )
            };
            // One reshape per plane serves both the in-graph append and the
            // new-row side output this layer publishes: the same node, so a
            // layer's row is not reshaped twice.
            let rows = plane_in.as_ref().map(|_| {
                (
                    emit::reshape(ctx, k4, &[m as i64, hkv as i64]),
                    emit::reshape(ctx, v4, &[m as i64, hkv as i64]),
                )
            });
            let (k_all, v_all) = if let (Some(planes), Some((k_row, v_row))) = (&plane_in, rows) {
                let (kp, vp) = planes[gi];
                if self.lane_cache {
                    // Every lane's own row lands in that lane's own spare row, in place:
                    // the operand is then each lane's `[cache; row]` — the concat a
                    // separate cache per lane would build — with no pass over the cache.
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
                    // The step's own row lands in the spare row, in-graph: the
                    // operand is then `[cache rows; the new row]`, the operand a
                    // concat would build, with no pass over the cache.
                    let k_app = emit::h(ctx).kv_append(kp, k_row, 0, pre);
                    let v_app = emit::h(ctx).kv_append(vp, v_row, 0, pre);
                    (
                        emit::reshape(ctx, k_app, &[1, (pre + m) as i64, nkv as i64, hd as i64]),
                        emit::reshape(ctx, v_app, &[1, (pre + m) as i64, nkv as i64, hd as i64]),
                    )
                } else {
                    // A step's `m` rows join the resident rows in the operand: an
                    // append answers the cache's whole `[..pos+1]` prefix — one
                    // operand shared by every query row — so rows written
                    // in-graph would be no more causal than rows joined by
                    // concat. They reach the cache through the same device-side
                    // feed a one-row step uses, and the operand is `[cache; rows]`.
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
            // Causal over `[cache ; window]`: query `i` of the window reaches the
            // whole cache and the window up to itself. A fixed-capacity cache says
            // the same thing with a mask: the rows past the written ones are 0. The
            // mask is one key row per query row for a lane cache — each lane attends
            // to its own written prefix — and one key row shared by every query row
            // otherwise, where only a one-row step is causal among its own rows (see
            // [`BodyStateStage::plane_cache`]).
            let sh = if self.lane_cache {
                Shape::new(&[m, 1, nh, hd], DType::F32)
            } else if plane_in.is_some() {
                Shape::new(&[1, m, nh, hd], DType::F32)
            } else {
                Shape::new(&[1, nh, m, hd], DType::F32)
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

            // What the next window reads: this window's own rows, which the
            // caller appends to its cache. A plane cache publishes each layer's
            // row on its own, already in the cache's row layout.
            if let Some((k_row, v_row)) = rows {
                k_next.push(k_row);
                v_next.push(v_row);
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
            // A multi-row row-first cache hands each row's whole layer width to one
            // feed; a single-row step is already contiguous either way. `kv_tail` is
            // `[1, 1, rows, hkv]`, so the transpose is `[rows, layers, 1, hkv]`.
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

        // `output_norm` closes the *body*, so only the group that ends at the
        // file's last block applies it: a split body's earlier groups hand on the
        // raw residual stream, which is what the next group's first block reads.
        let x = if self.layers.end == cfg.layers {
            let gamma = emit::f32_param(ctx, model, "output_norm.weight", &[d])?;
            emit::rms_norm(ctx, x, gamma, eps, &[m, d])
        } else {
            x
        };
        let sh = Shape::new(&[m, d], DType::F32);
        // The body's own head, when asked for: the vocabulary projection on this
        // row, published beside the cache rows.
        if self.head {
            let (name, vocab) = match cfg.head {
                Head::Separate { name, vocab } => (name, vocab),
                Head::Tied { table, vocab } => (table, vocab),
            };
            // A plane-cache step with `m > 1` rows publishes every row's logits:
            // it is the cost arm [`body_capacity_chain_planes_rows`] builds, whose
            // rows are not causal among themselves. A prefill reads only the last
            // row's next-token logits, and running the head on every prompt row
            // makes a `[prompt, vocab]` transient larger than the decoder's own
            // cache.
            let last_only = m > 1 && !self.plane_cache;
            let (xh, hs, out_rows) = if last_only {
                (
                    emit::narrow(ctx, x, 0, m - 1, 1),
                    Shape::new(&[1, d], DType::F32),
                    1,
                )
            } else {
                (x, Shape::new(&[m, d], DType::F32), m)
            };
            let out = emit::linear(ctx, &FlowValue::new(xh, hs), name)?;
            ctx.publish_side_output(
                "logits",
                &FlowValue::new(out.hir_id(), Shape::new(&[out_rows, vocab], DType::F32)),
            );
        }
        Ok((
            FlowValue::new(x, sh.clone()),
            StageArtifacts::hidden_only(sh),
        ))
    }
}

/// The three attention input projections' names inside a block.
const QKV_PARTS: [&str; 3] = ["attn_q", "attn_k", "attn_v"];

/// The query and key projections alone: the parts of [`AttentionFuse::Qk`]'s join.
const QK_PARTS: [&str; 2] = ["attn_q", "attn_k"];

/// The gated feed-forward's two projections, which share one scheme on every file.
const GATE_UP_PARTS: [&str; 2] = ["ffn_gate", "ffn_up"];

/// Fuse one projection (q/k/v, q/k or gate/up) for the whole graph or not at all. A fuse
/// is a plan recorded per layer, not bytes, so a refusal part-way leaves plans no graph
/// asks for and nothing built — the caller then builds the separate projections.
///
/// `prefix` is the blocks' own name prefix (`""` for the body, `a.gen.code.` for the
/// code predictor, `a.` for the audio encoder), so both layouts of one file ask the
/// weight pool for the same joined parameter names. `pub` for the tests that build one
/// arm of the body by hand, so the naming lives here and nowhere else.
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

/// Plan the gated feed-forward's pair for the whole graph ([`fuse_projection`]): whether the
/// file admitted it. The pair's two names live here and nowhere else.
pub fn fuse_gate_up(weights: &mut LoaderWeights, layers: usize, prefix: &str) -> Result<bool> {
    fuse_projection(weights, layers, prefix, &GATE_UP_PARTS, "gate_up")
}

/// Fuse the body's projections ([`fuse_projection`]) and return the [`AttentionFuse`] form the
/// attention input is emitted in, plus whether the feed-forward's gate+up pair joined.
///
/// q/k is tried only when q/k/v refused, so a layer's weights are never on the device under
/// two spellings and both layouts of one body ask the weight pool for the same parameter
/// names. On the pinned body the value weight does not share q and k's scheme
/// ([`AttentionFuse::Qk`] has the scheme), so the three-way join refuses and the two-way one
/// takes: the attention input is two packed multiplies per layer instead of three, in the
/// prompt and the decode alike.
///
/// The long recognition row reads **−291 ms of 27.71 s** warm (−412 ms of 28.36 s cold): the
/// median of seven alternating paired takes in one session at load average 3.9–5.1, the
/// separate emission forced by a temporary switch, the per-take spread (−1611…+206 ms) wider
/// than the median. What corroborates it reproducibly is `decode_token_rate`'s per-token probe
/// (both forms in one round) and the schedule it buys, pinned there in `FRAME_STEPS`; the value
/// comparison is `body_qk`'s.
///
/// It is not free in the prompt. The join trades 28 packed multiplies for 56 copies of its
/// two pieces — views at one row, copies above it — and the norm+rope fold steps go 28 → 55:
/// −28 + 56 + 27 = the 55 extra steps (757 → 812). Those steps' own state is the +819,200 B
/// (0.045 %) the recognition rows read on the process's resting graphics ledger, where no
/// arena, weight-pool byte or compute pipeline differs between the forms.
fn fuse_layer_projections(
    weights: &mut LoaderWeights,
    layers: usize,
) -> Result<(AttentionFuse, bool)> {
    // Widest join first: a refused q/k/v leaves q/k to be tried, and a refused q/k leaves the
    // three separate projections.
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

/// The body on a **growing** cache with the file's own head: `m` prompt rows,
/// `prefix` rows already carried, logits and the new cache rows out. This is the
/// recognition/synthesis prompt prefill.
pub fn body_new_rows_head_chain(
    model: Arc<Model>,
    m: usize,
    prefix: usize,
    head: bool,
) -> Result<BuiltModel> {
    let cfg = model.config().clone();
    let mut weights = LoaderWeights::new(model.clone());
    // The same fused projections the decode graph fuses, name for name: the two layouts of
    // one body then ask the weight pool for the same parameters, so the device holds the
    // body once for a prefill and a decode of it
    // ([`mahbot_rlx_wgpu::buffer::set_param_sharing_scope`]).
    let (fuse, fused_gate_up) = fuse_layer_projections(&mut weights, cfg.layers)?;
    let flow = ModelFlow::new(format!("body_rows_{m}_p{prefix}_h{head}"))
        .with_profile(profile())
        .input("x", Shape::new(&[m, cfg.d], DType::F32))
        .layer_stage(BodyStateStage {
            model,
            m,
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

/// The recognition projector alone: `[tokens, clip.dim]` features → the body's
/// width. The prompt mixes these with the text token embeddings.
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

/// The whole body with a plane cache: one input per layer, already in the
/// attention's row layout and sized by [`plane_rows`], the step's own row
/// appended in-graph. The synthesis body's and recognition decode's
/// fixed-capacity loops are the callers.
pub fn body_capacity_chain_planes(model: Arc<Model>, capacity: usize) -> Result<BuiltModel> {
    body_planes_graph(model, capacity, 1, false)
}

/// [`body_capacity_chain_planes`] with `rows` query rows in one pass: the decode's
/// own step, its own resident plane cache and its own shapes, reading each weight
/// tile once for up to eight rows — the arm that prices several candidates per
/// weight read. Every row's logits are published (`[rows, vocab]`).
///
/// **A cost arm, not a verification pass.** A cache hole or a future key is
/// excluded by the mask, but the mask is one key mask broadcast over every query
/// row (`MaskKind::Custom` is key padding), so the rows are not causal among
/// themselves: a candidate also reads the candidates after it, and its logits are
/// not the greedy choice a verification route would accept against. Expressing
/// that needs a per-query mask (`MaskKind::Bias`), which this fork's decode does
/// not change; and the rows reach the cache through the one-row device-side feed
/// rather than an in-graph append, because an append answers the cache's whole
/// `[..pos+1]` prefix — one operand, shared by every query row anyway (see
/// [`plane_rows`]).
pub fn body_capacity_chain_planes_rows(
    model: Arc<Model>,
    capacity: usize,
    rows: usize,
) -> Result<BuiltModel> {
    body_planes_graph(model, capacity, rows, false)
}

/// [`body_capacity_chain_planes`] with `lanes` **independent** caches in one pass: each
/// row is one recognition piece's decode, with its own `[lanes, capacity + 1, hkv]` plane
/// per layer, its own key-padding row and its own written prefix, so one weight read
/// serves every lane while no lane's answer depends on another's history.
///
/// This is the route the recognition row's lanes take. The pieces it carries are independent
/// readings, so — unlike [`body_capacity_chain_planes_rows`], whose rows share one cache and are
/// not causal among themselves — every lane's logits are the greedy choice that lane's own
/// one-row step would have made.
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

/// The rows a resident K/V plane cache holds above what is live, and how many it
/// grows by when the live rows reach it. A step's attention reads the whole
/// `[capacity + 1]` plane, so a capacity fixed at the longest request a caller might
/// make would read thousands of masked rows per step and park their planes for the
/// whole run. One bucket holds a whole short request — the recognition walk's 65
/// tokens, the talker's ten seconds of audio — so the common case pays one compile;
/// the bucket exists to bound the operand, not to avoid a second graph.
pub const CACHE_BUCKET: usize = 128;

/// How many resident moves one plane-cache step collects: one K row and one V
/// row per layer. `resident_cache_planes` registers exactly this many, and
/// `run_resident_planes` folds all of them with one device-side copy — the
/// feed is one submission whatever the layer count.
pub fn plane_feed_moves(layers: usize) -> usize {
    2 * layers
}

/// The plane cache's output order is `hidden`, one K row and one V row per
/// layer, then the logits. A talker step reads the hidden row (its next frame's
/// input) and the logits; a recognition decode reads only the logits, because its
/// next input is the sampled token's embedding rather than this row — it passes
/// [`plane_step_logits`] alone. The `2 · layers` cache rows are fed device-side
/// rather than returned to the host, so one host return carries the step's answer.
pub fn plane_step_reads(layers: usize) -> [usize; 2] {
    [0, plane_step_logits(layers)]
}
/// Where the logits sit in a plane-cache step's outputs — the one read a step that
/// does not continue from its own hidden row needs.
pub fn plane_step_logits(layers: usize) -> usize {
    1 + plane_feed_moves(layers)
}

/// The full output count of a plane-cache body: the hidden row, the `2 · layers`
/// cache rows the feed consumes, and the logits.
pub fn plane_step_outputs(layers: usize) -> usize {
    plane_feed_moves(layers) + 2
}

/// The rows one plane input declares for a step of `rows` rows: the resident cache
/// plus the one spare row a decode's in-graph `KvAppend` writes. A step of more
/// than one row carries its candidates in the attention operand instead
/// (`[cache; candidates]`) and needs no spare row: an append answers the cache's
/// whole `[..pos+1]` prefix, i.e. one operand shared by every query row, so rows
/// written in-graph would be no more causal than rows joined by concat. Its mask
/// stays one key mask over the whole operand — a hole and a future *key* are
/// expressible; that query `i` sees only keys up to `i` is not.
pub fn plane_rows(capacity: usize, rows: usize) -> usize {
    capacity + usize::from(rows == 1)
}

/// The attention mask of a `capacity`-row resident cache with `written` rows behind
/// it: history first, then the spare row a one-row step appends its own row to, at
/// `capacity`.
pub fn resident_mask(written: usize, capacity: usize) -> Vec<f32> {
    let mut mask = vec![0f32; capacity + 1];
    mask[..written].fill(1.0);
    mask[capacity] = 1.0;
    mask
}

/// The resident plane handle for `kind` (`"k"` or `"v"`) of layer `l` — the name the
/// decode body's inputs carry and the row feeds register.
fn plane_name(kind: &str, l: usize) -> String {
    format!("{kind}{l}")
}

/// Both of layer `l`'s plane handles, K then V — the order
/// [`Runner::read_plane_rows`] answers in.
fn plane_names(l: usize) -> [String; 2] {
    [plane_name("k", l), plane_name("v", l)]
}

// ── the TTS speaker encoder (ECAPA-TDNN, the `mmproj` voice half) ──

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
            // Squeeze-excitation: mean over time, 512→128→512, sigmoid gate.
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

        // Attentive statistics pooling.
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

// ── the TTS codec (synthesis's sound stage): zeros + ordinary conv ──

/// The waveform stack of the synthesis `mmproj`: two stride-2 transposed convs
/// with ConvNeXt blocks (12.5 → 50 Hz), `entry` (1024 → 1536), four DAC blocks
/// at strides 8/5/4/3 (50 Hz → 24 kHz, 1536 → 96 channels), `post_snake` and
/// `post_conv`.
///
/// The transposed convs are the "insert zeros + ordinary conv" form.
///
/// [`DacStage::stages`] is which of the eight stages this graph carries: the
/// whole stack (the default) or one group of consecutive stages, so the same
/// stage builds a **split** codec — the arena is a graph's, and this is the
/// graph whose plan is over the binding at its real window.
pub struct DacStage {
    pub model: Arc<Model>,
    pub frames: usize,
    /// Stages of [`DAC_STAGES`] this graph runs, in order.
    pub stages: std::ops::Range<usize>,
}

/// The codec's eight stages: `up.blk.0`, `up.blk.1`, `dac.entry`,
/// `dac.blk.0…3`, `post` (snake + conv).
pub const DAC_STAGES: usize = 8;

/// The four DAC upsamplers, `(kernel, stride, out channels)`, at stages
/// [`DAC_UPSAMPLE_STAGE`]`..`[`DAC_UPSAMPLE_STAGE`]` + DAC_UPSAMPLE.len()`. Their
/// strides are [`dac_stage_io`]'s length ratios and together with the two leading
/// 2× they make [`samples_per_frame`]; `tests/sound_transpose_form.rs` holds the
/// table to that geometry.
pub const DAC_UPSAMPLE: [(usize, usize, usize); 4] =
    [(16, 8, 768), (10, 5, 384), (8, 4, 192), (6, 3, 96)];

/// The stage [`DAC_UPSAMPLE`]'s first upsampler runs at — the two `up.blk` stages
/// and the entry convolution before it.
pub const DAC_UPSAMPLE_STAGE: usize = 3;

/// `(channels, length)` stage `stage` reads when the codec is given `frames`
/// frames — the shape a group starting at that stage declares as its input, and
/// the shape a group ending at that stage hands on. Stage [`DAC_STAGES`] is the
/// waveform itself: one channel at [`samples_per_frame`] samples per frame.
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
        // The kernel keeps the file's own width; the op's native dilation field
        // walks it at the reference's spacing instead of a zero-spread kernel.
        let w = emit::conv_param(ctx, &self.model, name)?;
        // The decoder is causal: the reference prepends `k-1` left samples and
        // never pads on the right. The old symmetric `pad` changed every sample
        // after the first kernel, not just the edge. It is the conv's own padding
        // rather than a materialised zero pad in front of it: every route that reads
        // this conv reads the padding out of its own gather, so the copy is a whole
        // activation pass per conv and nothing more.
        //
        // The declared extent is a deliberate truncation: the right pad of that
        // symmetric field is never emitted, and every route takes the extent from
        // this node's shape and reads `padding` as a left origin.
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

    /// A 1-D transposed conv either way. Returns the new length.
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
        // The reference trims only the right `k - s` samples; the op's own
        // transposed output is that full span, and the first `l · s` samples are
        // the causal answer.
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
        // A group of stages starts where its first stage does: the running length
        // and channel count are the ones that stage reads, not the codec's input.
        let (mut ch, mut l) = dac_stage_io(self.stages.start, self.frames);
        let mut cur = input.hir_id();

        // Two transposed convs with stride 2 doubling the rate, each followed by
        // a ConvNeXt block (depthwise k=7 → LayerNorm2d → pw1 → GELU → pw2 →
        // gamma).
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
            // `[l, 1024]` → `[1, 1024, 1, l]`: the **transpose is the whole
            // point**, because the two projections above work in the `[L, C]`
            // layout `to_lc` produced and a bare `Reshape` would read the flat
            // buffer as channel-major, mixing channels with positions. This is
            // the same conversion `LcToNchwStage` makes on the codec's input
            // (a missing transpose here is a real defect: the graph's
            // own numbers leave the f64 reference by the block's whole peak).
            let h2 = emit::h(ctx).transpose_(h2, vec![1, 0]);
            let h2 = emit::reshape(ctx, h2, &[1, 1024, 1, l as i64]);
            let h2 = emit::mul(ctx, h2, gam);
            cur = emit::add(ctx, cur, h2);
        }

        // entry: 1024 → 1536, kernel 7.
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

        // The group ends before `post`: it hands its `[1, ch, 1, l]` tensor on.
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

// ── the code predictor: the talker's 15 acoustic codes ─────────────

/// The talker's row, and the code embeddings with it, into the predictor's width:
/// through the file's own `proj_in` where the file carries one, and unchanged
/// where it does not (see [`Model::code_proj_widths`]).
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

/// The predictor's own step count — the file's LM-head stack depth.
pub fn code_predictor_steps(model: &Model) -> Result<usize> {
    Ok(model.plan("a.gen.code.head.weight")?.ggml_shape[2])
}

/// The draw seeds one predictor frame's `steps` samplers read: level `s` uses
/// `seed + draw_index + s`, the seed the reference walk hands `host::draw`. Empty
/// when the sampler lowered to `Argmax` — a greedy walk reads no seed. One helper
/// for the crate's synthesis path, which must reproduce the pinned waveform
/// bit-exactly.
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

/// What a step's cache is made of: `(blocks, kv_heads·head_dim, head_dim)`.
/// The step's own RoPE tables are the host's, at the row's position.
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

/// The code predictor's block stack for one row on a carried cache — the
/// arithmetic the one-submission frame walk spells once per level. `x` is the
/// row after `proj_in`; each block's key/value cache is its own preallocated
/// `[capacity, hkv]` plane, and the level's row is appended to it in-graph.
struct PredictorBlocks {
    m: usize,
    d_pred: usize,
    nh: usize,
    nkv: usize,
    ffn: usize,
    eps: f32,
    blocks: usize,
    head_dim: usize,
    /// One layer's key/value width, `nkv · head_dim`.
    hkv: usize,
    /// Rows in one block's key/value plane: one per level of the walk.
    capacity: usize,
}

/// One row through the predictor's block stack, appending it to each block's
/// key/value plane. The plane is the attention's row layout already
/// (`[rows, heads · head_dim]`), so no narrow, concat or transpose moves the
/// cache: a level writes one row per block through `Op::KvAppend` (the same
/// in-place append the body's plane cache uses) and reads the `[..pos + 1]`
/// prefix the append returns. The mask selects every one of those rows, so the
/// valid keys are the same past rows plus this level's own row, in the same
/// order, and the levels' rows never have to be re-collected.
///
/// Level 0 seeds each plane: `[its own row; zeros]` is one `Concat` per block,
/// and it is what makes the walk's first level live. Reading a plane later
/// through the append that wrote it is a buffer mutation, not a dataflow edge —
/// on its own, level 0's block stack would be unreachable from every output
/// (its hidden row is only the input to the next level's cache) and dead-code
/// elimination would drop the arithmetic that produced rows 0. Seeding the
/// plane with that row keeps it an ordinary value every later append reads.
/// Neither the cache nor the projections are permuted.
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
        // Rows-first is a declaration for one row, not a move. `attention_geom`
        // keys the layout off Q's axis 1, so the hazard is a single head: K/V
        // then read `[1, pos + 1, nkv, D]` with the sequence taken from dim 2.
        assert!(
            nh != 1,
            "rows-first attention keys the layout off Q's axis 1: one head would read \
             K/V with its sequence taken from dim 2"
        );
        // The level's own row lands in the block's plane at `pos`, and the
        // append's `[..pos + 1]` prefix is the attention operand: the past rows
        // are the rows earlier levels wrote, then this level's own row. One row
        // write per block per level replaces the narrow + concat the cache used
        // to be rebuilt with. Level 0 has no plane yet and seeds it instead.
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

/// The stacked tensor the frame walk's per-level `#s-1` head slots slice — the
/// file's `[in, out, steps]` LM-head stack, one level per slot.
pub const PREDICTOR_HEAD_WEIGHT: &str = "a.gen.code.head.weight";

/// A constant F32 tensor from its values — the frame walk's per-level RoPE
/// tables and masks. [`emit::constant`] is the same node for one repeated
/// scalar; this one carries arbitrary values.
fn f32_values(ctx: &mut FlowCtx<'_>, dims: &[usize], values: &[f32]) -> HirNodeId {
    assert_eq!(values.len(), dims.iter().product::<usize>());
    let mut data = Vec::with_capacity(values.len() * 4);
    for v in values {
        data.extend_from_slice(&v.to_le_bytes());
    }
    ctx.hir()
        .mir(Op::Constant { data }, vec![], Shape::new(dims, DType::F32))
}

/// One code-predictor frame as **one graph**: level 0's head-less body, then every
/// projecting level with its own head, emitted into one schedule; each level's
/// code is drawn with `Op::Sample` on the device, and the next level's row is
/// gathered out of
/// the code table in the same graph. The cache never leaves the device: each
/// block keeps its own `[capacity, hkv]` plane, level 0 seeds it with its row
/// and every later level appends one row in place (`Op::KvAppend`), so a level's
/// attention reads the same rows the reference walk binds without rebuilding
/// the cache.
///
/// The walk is sequential by construction — level `s + 1` embeds the code level
/// `s` drew — so the single submit/wait is the only boundary a frame pays. A
/// draw's seed is a uniform word, not a pipeline constant: the caller rewrites
/// the `Sample` steps' seeds for each frame ([`Runner::set_sample_seeds`]), which
/// is why one compiled graph serves every frame and every request. The draw
/// reproduces [`crate::host::draw`] bit for bit; `sample_graph_one` pins that
/// arithmetic against it.
///
/// The engine's phase classifier marks `Sample` as epilogue, but this backend
/// schedules by graph node order and the runtime pipeline preserves it, so a
/// draw with a consumer after it follows that consumer's level; no phase edit is
/// needed for the mid-graph draw.
pub struct CodePredictorFrameStage {
    pub model: Arc<Model>,
    /// Rows the reference walk's cache holds — `steps + 1`.
    pub capacity: usize,
    /// Projecting levels: `steps` codes follow level 0's `code0`.
    pub steps: usize,
    /// q/k/v share the one wide parameter `*.qkv.fused`.
    pub fused: bool,
    /// gate+up share `*.gate_up.fused` — a separate flag, because a body whose `attn_v` is
    /// another scheme still fuses its ffn.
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
        // The code table is one `[steps, vocab, d_talker]` stack; flattening the
        // first two axes makes a level's row a plain leading-axis gather, which
        // is the one embedding lookup this backend serves without a transpose.
        // It is read from its packed Q8_0 bytes, dequantised as the row is
        // gathered, so no f32 image of the stack is built.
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
        // A level's row is `(slot, id)` into the flattened table, so an id past
        // the level's `vocab` rows lands on the next level's row: the head that
        // draws the id must be exactly as wide as one level.
        assert_eq!(
            head_out, vocab,
            "the LM head projects {head_out} rows, the code table has {vocab} rows per \
             level; a wider head would gather another level's row"
        );
        let table = emit::row_table(ctx, model, "a.gen.code.embd.weight")?;

        // Each block's key/value plane: level 0 seeds `[its row; zeros]` and
        // every later level appends one row into it, so the cache is never
        // copied or concatenated as the levels advance. The plane is carried
        // between levels as an ordinary value (see `emit_predictor_blocks`).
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
                // `s == 1` drew `ids[0]`, so level `s` embeds level `s - 1`'s
                // code from slot `s - 2`.
                emit::gather_rows(ctx, &table, ids[s - 2], (s - 2) * vocab)
            };
            let (cos, sin) = crate::host::rope_tables_at(s, 1, head_dim, 1e6);
            let cos: Vec<f32> = cos.iter().map(|v| *v as f32).collect();
            let sin: Vec<f32> = sin.iter().map(|v| *v as f32).collect();
            let cos = f32_values(ctx, &[1, head_dim / 2], &cos);
            let sin = f32_values(ctx, &[1, head_dim / 2], &sin);
            // The plane already holds every row up to this level's own, so the
            // mask admits all of them; the operand's length is `s + 1`.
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
                // The head projects the *normalised* hidden row the body returns.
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
        // Level 1's logits ride out as a side output: a caller that wants the row
        // reads it from the same head the draw consumed.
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

/// Build the one-graph frame walk: `[d_talker]` hidden row and `code0` row in,
/// `steps` drawn codes out. One [`Runner::set_sample_seeds`] + one run is a whole
/// frame, whatever the level count.
///
/// **Exclusion: the frame is one row, not `m`.** A frame graph carrying `m` frames
/// in flight would read the stack once instead of once a frame, and it is not kept:
/// the frames are not independent — frame `f`'s codes feed frame `f + 1`, so a
/// chunk of `m` frames is walked to a fixed point in `m` passes.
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

// ── the wave transformer: the codebook hidden → the codec's width ──

/// The waveform part's transformer (`a.gen.wav.tfm.*`): a causal `pre_conv`
/// from the RVQ hidden up to 1024, down through `in_proj` to 512, eight blocks
/// with causal attention (window 72, RoPE 1e4, LayerScale on both branches) and
/// back up through `out_proj`.
///
/// The reference keeps the previous batch's 71 key/value frames, the last
/// `pre_conv` frames and a position counter between calls. This graph carries
/// the same state:
///   * `left` — the last `k − 1` frames before `pre_conv`;
///   * `kpre`/`vpre` — `[layers, prefix, heads·head_dim]` already RoPE'd;
///   * `cos`/`sin` — RoPE at the window's **global** position.
/// It publishes this window's `knew`/`vnew` (the caller keeps the last 71 rows)
/// and the `left` context for the next window. Without that state the first
/// window of a part is correct and every later one starts from zeros — exactly
/// the split between the 72-row window and the part it is one of.
pub struct WaveTfmStage {
    pub model: Arc<Model>,
    /// Frames in the window (the reference's 72).
    pub frames: usize,
    /// Attention heads — hardwired in the reference (`n_head = 16`), not in the
    /// file, so it is a parameter of the graph rather than a loaded shape.
    pub heads: usize,
    /// Rows carried from the previous window. `0` is the first window.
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

        // The reference prepends the persisted left context (`k − 1` frames).
        // The hidden comes in with time on the **rows**, while a convolution
        // reads its channels on axis 1 and time on the last axis, so this is a
        // transpose, not a reshape.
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

        // `left` for the next window is the tail of this window's input.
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

        // Global position, not the window's own offset.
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

/// One wave-transformer block with carried K/V. The block is the generic one
/// (RMSNorm, QKV without bias, RoPE, gated FFN, LayerScale), but the keys and
/// values of the carried prefix are concatenated before attention and this
/// window's own K/V are handed back in `[l, heads·head_dim]`.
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
    let q4 = head_major(ctx, q, m, heads, head_dim);
    let k4 = head_major(ctx, k, m, heads, head_dim);
    let v4 = head_major(ctx, v, m, heads, head_dim);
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

    // `[1, heads, m, head_dim]` → `[m, heads·head_dim]` for the carried state.
    let kt = emit::h(ctx).transpose_(k4, vec![0, 2, 1, 3]);
    let vt = emit::h(ctx).transpose_(v4, vec![0, 2, 1, 3]);
    let kt = emit::reshape(ctx, kt, &[m as i64, hkv as i64]);
    let vt = emit::reshape(ctx, vt, &[m as i64, hkv as i64]);
    Ok((out, kt, vt))
}

// ── the wave transformer with the state of the previous window ─────

/// `[rows, heads·head_dim]` → `[1, heads, rows, head_dim]` (head-major).
fn head_major(
    ctx: &mut FlowCtx<'_>,
    x: HirNodeId,
    rows: usize,
    heads: usize,
    hd: usize,
) -> HirNodeId {
    if rows == 1 {
        // A one-row block: the transposed axis is length 1, so the declaration
        // is the layout and no step is needed.
        return emit::reshape(ctx, x, &[1, heads as i64, rows as i64, hd as i64]);
    }
    let r = emit::reshape(ctx, x, &[1, rows as i64, heads as i64, hd as i64]);
    emit::h(ctx).transpose_(r, vec![0, 2, 1, 3])
}

/// One layer's slice of the carried K/V: `[layers, prefix, heads·head_dim]` →
/// `[1, heads, prefix, head_dim]`.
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

/// The last `len` frames of `[1, heads, seq, head_dim]`, back in the layout the
/// next window reads: `[1, 1, len, heads·head_dim]`.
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

// ── the codebook: the RVQ codes → the codec's hidden ───────────────

/// The decode half of the RVQ (`a.gen.wav.quant.*`): the semantic codebook's
/// row is projected on its own, the fifteen acoustic codebooks' rows are summed
/// and projected together, and the two projections add up.
///
/// Rows are read **by index** — a codebook is a lookup, not a nearest-neighbour
/// search — which is what keeps `ArgMin` out of the decoding path. The tables are
/// read from their packed Q8_0 bytes, dequantised as the rows are gathered, so no
/// f32 image of either is built.
pub struct QuantDecodeStage {
    pub model: Arc<Model>,
    /// Frames; the codes arrive level-major (`16 × frames` numbers), exactly
    /// the layout the reference's per-level views take.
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

// ── running a built flow ───────────────────────────────────────────

/// Submissions and blocking waits issued by this process's walks. Each
/// `Runner::run`/`run_read`/`run_slices` is one submit and one wait. The counters
/// live here, around the whole walk; `waits` mirrors `submits` because the backend
/// calls are synchronous. Both count *calls*, not queue submissions: a chunked run
/// (`RLX_WGPU_ENCODE_CHUNK`) submits several command buffers inside one `run`, and
/// the queue-level figure is the backend's own `mahbot_rlx_wgpu::device_submit_count`.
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

/// Restores the compile's thread-local state when it ends, however it ends: the
/// weight-sharing scope the next compile must not inherit, and the build records of the
/// build that just finished (its origins, placeholders, fused plans, bound files, the
/// parameters it kept at the file's width and the width it resolved for the host). A compile
/// that failed with a `?` would otherwise leave them behind and change how the next build
/// behaves.
struct DeclaredScope;

impl Drop for DeclaredScope {
    fn drop(&mut self) {
        mahbot_rlx_runtime::set_param_sharing_scope("");
        emit::clear_origins();
    }
}

/// What the device does with one extent's bytes: a packed parameter written whole, one part of
/// a fused projection written at its own offset in the joined parameter, or the pieces of a
/// parameter the host keeps at the file's width.
///
/// The joined bytes never exist on the host — the one joined copy is the device's — so a
/// fused parameter is bound part by part out of the file's windows, and the parts are claimed
/// for the weight-sharing scope only once every one of them has landed, whatever order the
/// walk visits them in: a read that fails part-way leaves the next compile writing every piece
/// instead of skipping the ones that never landed. A backend that answers the range write with
/// `false` cannot bind a fused parameter this way, and the refusal is named at the call site
/// rather than worked around, because the alternative is assembling the joined bytes on the
/// host: the peak this binding exists to remove.
enum Write {
    Whole {
        name: String,
        dt: DType,
    },
    Part {
        name: String,
        at: usize,
    },
    /// The file's own half-precision bytes, widened a piece at a time as they are written
    /// (`crate::host_width::pieces`): the f32 image this replaces is never made.
    Widen {
        name: String,
        file: mahbot_rlx_gguf::GgmlType,
        layout: crate::host_width::Layout,
    },
}

/// The byte length a packed parameter is declared at, from the graph's own shape.
///
/// A zero is a declaration that lost its length, and a name the graph does not declare as U8
/// is a graph this compile cannot bind bytes into; both are named errors rather than a write
/// against a length nothing declared.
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

/// Skip a file-backed parameter the device already holds, answering whether it did: a second
/// layout of one body asks for the same name, and answering it in the plan phase is what makes a
/// warm compile neither read nor request anything at all. No `set_param*` call records a skipped
/// name, so it is marked bound here — otherwise the unbound diagnostic reports a parameter that
/// is bound and correct.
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

/// A packed parameter the graph declares at zero bytes: the shape says it exists and holds
/// nothing, so a write of the file's bytes would land at offset zero with no bound, and a zero
/// length also disables the per-rung re-upload skip.
fn zero_length(name: &str) -> anyhow::Error {
    anyhow!(
        "the packed parameter `{name}` is declared at zero bytes in the graph: its length was \
         lost before it reached the graph, and the file's bytes have no storage to be written \
         against"
    )
}

/// The declaration must be the file's own tensor length. A shorter one writes the file's
/// bytes past the parameter's storage, and a longer one leaves the tail at whatever the arena
/// held — and a packed tensor's placement is keyed by name and byte count, so a mismatch there
/// also adds a second placement to the shared weight pool. Neither shows in an output, so the
/// equality is checked rather than assumed.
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

/// The one message for the parameter [`bind_route`] answers `None` for: a record released
/// by `emit::clear_weight_caches` and a build whose record never reached this compile
/// (built on another thread, or two builds interleaved) leave the same thing behind, and
/// this compile cannot tell them apart.
fn unresolved(name: &str) -> anyhow::Error {
    anyhow!(
        "the weight `{name}` was handed over as a placeholder and its bytes cannot \
         be resolved in this process: no build record names them (`emit`'s weight \
         caches were released after the graph was built, or the build and the compile \
         are not the same build) — the graph is not run on zeros"
    )
}

/// The same failure for a packed parameter: the graph declares it at `len` bytes and the
/// build carried none, so the record naming where its bytes are never reached this compile —
/// a later build on this thread replaced it ([`emit::clear_origins`] runs at every build's
/// start), or the graph was built on another thread. Writing nothing would leave the
/// parameter at whatever the arena held while `set_param_typed` recorded it as bound.
fn unresolved_packed(name: &str, len: usize) -> anyhow::Error {
    anyhow!(
        "the packed parameter `{name}` is declared {len} bytes and the build carried none: \
         the build that declared it is not the build this compile is for (a later build on \
         this thread replaced its records, or the graph was built on another thread) — the \
         graph is not run on whatever the arena held"
    )
}

/// The bytes one parameter binds, or `None` when it is a placeholder this compile cannot
/// resolve: no values with elements in the graph is a placeholder, either recorded by
/// `emit` or never reaching this compile.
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

/// Compile a built flow and run it.
///
/// The flow's own outputs are taken apart by hand: `BuiltModel` keeps the f32
/// param map and the packed U8 blobs as public fields, but its `into_graph`
/// consumes the whole value and drops them, so the module is lowered here
/// directly (`hir_to_graph`) to keep both.
/// A graph compiled **once** and restarted frame after frame: the same plan, the
/// same buffers, new inputs each time. A graph per frame would be a cost of the
/// harness, not of the model — the synthesis path keeps its session and feeds the
/// cache.
pub struct Runner {
    session: mahbot_rlx_runtime::CompiledGraph,
    /// The compiled graph itself — this crate's source for the arena.
    pub graph: mahbot_rlx_ir::Graph,
    upload: Upload,
}

/// What a compile's parameter upload cost: its wall clock, the bytes it handed to the
/// device, and the bytes the device already held. The compile bracket in [`crate::report`]
/// lumps the upload into itself, so this is the only figure that separates the copy from the
/// lowering — and the only one that reads the copy's rate, which is what a change of the
/// bytes' source moves. `skipped` is the per-rung re-upload skip: a second layout of one body
/// asks for parameters an earlier compile placed, and the bytes it wants are already there,
/// so they are neither read nor written.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct Upload {
    pub ms: f64,
    pub bytes: u64,
    pub skipped: u64,
}

impl Upload {
    /// The copy's rate in GB/s, or 0 for an upload that wrote nothing.
    #[must_use]
    pub fn gb_per_s(self) -> f64 {
        if self.ms <= 0.0 {
            return 0.0;
        }
        self.bytes as f64 / (self.ms * 1e6)
    }
}

impl Runner {
    pub fn compile(mut built: BuiltModel) -> Result<Self> {
        // The build's records live for this compile and nothing else: the guard restores
        // both however the compile leaves — including a `?` out of the lowering or the
        // upload loop, which would otherwise leave the scope installed and the origin
        // record standing for the next, unrelated build.
        let _scope = DeclaredScope;
        // The parameters the build handed over at the file's width, by name: each is widened
        // out of its own file as this compile writes the device, so the f32 image the build
        // used to carry is never made (`crate::host_width`). Taken here because the graph walk
        // below sizes its element map from them.
        let host_width = emit::take_host_width();
        // Declare which model these weights belong to, so the backend can skip
        // re-uploading a graph shape's weights when a previous compile of the same
        // file already placed them: a recognition pass runs the ladder's rungs, and
        // each rung's layouts would otherwise pay the body upload again (~0.15 s). The
        // label is the weight file the graph's tensors were served from; a graph whose
        // tensors come from two files — or from none — declares nothing and uploads.
        let scope = emit::scope_of(
            built
                .params
                .keys()
                .map(String::as_str)
                .chain(built.typed_params.iter().map(|(name, _, _)| name.as_str())),
        );
        mahbot_rlx_runtime::set_param_sharing_scope(scope.as_deref().unwrap_or(""));
        let hir = built
            .module
            .into_hir()
            .ok_or_else(|| anyhow!("flow built a non-HIR module"))?;
        let graph = mahbot_rlx_ir::hir_to_graph(hir)?;
        // This crate's own custom op has to have its processor kernel registered before
        // the compile that lowers it, and the backend refuses a name with no kernel.
        crate::packed::register();
        // The whole compile: the fusion pipeline above the backend plus the backend
        // compile, whose own phases `RLX_WGPU_COMPILE_REPORT` prints separately. The
        // device is the run's (`crate::device`): an unforced run decides at this first
        // compile, and a graphics path that does not come up continues on the
        // processor before a single parameter is read.
        let mut session = crate::device::compile(&graph)?;
        // Upload and release one tensor at a time: the flow hands over the whole
        // weight map at once, but holding all of it while the device receives its
        // own copy would put two checkpoints in the process. So the entry leaves
        // the map before its clone goes to the device, not after the map has been
        // walked whole.
        // Where each parameter's bytes really are, for the ones the build did not carry
        // (`emit`): a weight the process already read is bound from memory; a packed
        // tensor from the model file, or — for a fused projection — part by part out of
        // it; and a parameter the device already holds is not read for at all.
        let origins = emit::take_origins();
        // The graph's own declaration of each parameter, walked once for the whole upload
        // rather than once per parameter: `holds_bytes` is the graph's half of
        // [`bind_route`]'s placeholder rule, and `declared` is the byte length a packed
        // parameter is declared at — a U8 shape's element count is its byte count, and the
        // build carries none to read it from ([`emit::serve_packed`]), so the length the
        // residency test compares and the pool places the tensor at is the graph's own. A
        // zero-length declaration is recorded too, so the guard can refuse it.
        let mut holds_bytes: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut declared: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        // The element count of each parameter the build handed over at the file's width: what
        // it is declared at, and therefore the length its read is checked against (`elements *
        // 2` file bytes) and its write covers (`elements * 4`). Only those names are collected
        // — every other F32 parameter carries its values.
        let mut host_width_elems: std::collections::HashMap<&str, usize> =
            std::collections::HashMap::with_capacity(host_width.len());
        for node in graph.nodes() {
            let Op::Param { name } = &node.op else {
                continue;
            };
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
            // A parameter the host keeps at the file's width is declared at the graph's f32
            // shape and carries no values: the widen loop below is where its bytes are.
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
        // The packed tensors: the ones the build carried are written here, and the ones that
        // come out of the model file become a list of reads that `read_extents` walks in
        // file order, one group of requests ahead of the copies it feeds. Each read still maps
        // its own window and releases it when the write returns (`Model::with_mapped_ready`), so
        // the resident cost stays the tensor being written rather than the group behind it.
        //
        // A parameter a previous layout already placed is skipped here, in the plan phase, so a
        // warm compile neither reads nor requests anything at all ([`already_held`]).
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
                // A parameter whose bytes the build carried: a stacked tensor's step slice, an
                // f16 linear. A U8 one is a declaration, and a lost length or a lost record is
                // a refusal rather than a write nothing checks.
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
        // The parameters the host keeps at the file's width: each is read from its own file
        // through the upload's window and widened a piece at a time as it is written
        // (`crate::host_width::pieces`), so the f32 image the build used to carry is never
        // made — the only staging is one piece and its column. Walked by name, because the
        // map's own order is arbitrary and the upload's plan is file order.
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
            // Checked before the residency test, so a warm compile still refuses a file that
            // is not the parameter's own tensor — the order the packed route above takes.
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
        // A fused projection lands in pieces, so it is resident once the last part has been
        // written rather than after each one — and it is the one route the backend cannot mark
        // itself, since it sees the parts and not the whole. A widened parameter is the same
        // shape of write for the same reason: the backend sees its pieces. One name per
        // parameter, not one per piece: the whole-value routes mark inside `set_param`, which
        // every caller goes through, and marking a four-part projection four times would
        // re-prepare the session for nothing.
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
            // What the device receives, which for a widened parameter is the f32 pieces rather
            // than the file's own two-byte values.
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
                    // The pieces are the file's own values widened; a backend that cannot take
                    // them that way is a named error rather than a fallback to widening the
                    // whole tensor, which is the peak this route exists to remove.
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
                    // The parameter receives the file's values at f32: two bytes each on the
                    // way in, so the window's length doubled is what the device holds.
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
        })
    }

    /// Point the frame graph's `Sample` steps at this frame's draw seeds, in
    /// level order — one seed per projecting level. The seeds are uniform words
    /// the backend rewrites before the next run ([`mahbot_rlx_runtime::CompiledGraph`]
    /// forwards this to the backend), so a compiled frame serves every frame and
    /// every request; `false` means the graph does not have exactly that many
    /// `Sample` steps and nothing was written.
    pub fn set_sample_seeds(&mut self, seeds: &[u64]) -> bool {
        self.session.set_sample_seeds(seeds)
    }

    /// The step kinds of the schedule this graph compiled to, in emission order.
    pub fn schedule_step_names(&self) -> Option<Vec<&'static str>> {
        self.session.schedule_step_names()
    }

    /// The tail scratch this graph's arena reserves past its activation plan — what a
    /// conv route's im2col panel books, and the half of the arena `plan_f32_uniform`
    /// does not show. The arena report's `plan … + scratch …` line is the same figure.
    /// `None` where the backend does not report one.
    pub fn arena_scratch_bytes(&self) -> Option<u64> {
        self.session.scratch_bytes()
    }

    /// The bytes this graph's arena was built at — the activation plan, the parameters it
    /// holds and the tail scratch. The largest arena a call's graphs are built at is the
    /// call's peak; the shared weight pool and the f16 arena mirror sit outside it.
    pub fn arena_bytes(&self) -> Option<u64> {
        self.session.arena_bytes()
    }

    /// One pass with new inputs — the same compiled buffers, refilled.
    pub fn run(&mut self, inputs: &[(String, Vec<f32>)]) -> Vec<Vec<f32>> {
        let ins: Vec<(&str, &[f32])> = inputs
            .iter()
            .map(|(n, v)| (n.as_str(), v.as_slice()))
            .collect();
        bump(1, 1);
        self.session.run(&ins)
    }

    /// One pass that reads back only the outputs named in `read`; the others are
    /// still written (a registered row feed reads them on device).
    pub fn run_read(&mut self, inputs: &[(String, Vec<f32>)], read: &[usize]) -> Vec<Vec<f32>> {
        let ins: Vec<(&str, &[f32])> = inputs
            .iter()
            .map(|(n, v)| (n.as_str(), v.as_slice()))
            .collect();
        bump(1, 1);
        self.session.run_read_outputs(&ins, Some(read))
    }

    /// One pass whose inputs are already borrowed.
    pub fn run_slices(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        bump(1, 1);
        self.session.run(inputs)
    }

    /// Declare this graph's input `name` a device-resident handle: its rows are written by
    /// [`Self::write_resident_rows`] and the passes that follow supply no input of that
    /// name. `false` where the compiled graph has no such input, or the backend cannot make
    /// one resident: the arrangement is unavailable, not pending.
    pub fn bind_resident_input(&mut self, name: &str) -> bool {
        self.session.bind_gpu_handle(name, &[])
    }

    /// Write `rows` into the resident input `name` at row `row`, `row_elems` floats wide.
    /// A grouped pass gathers its pieces' rows into the graph's own arena slot one piece
    /// at a time, so the whole group's rows never exist on the host together.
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

    /// Seed a decode graph's per-layer K/V planes from a prefill's `[layers,
    /// prompt_rows, hkv]` rows and hook each plane to this graph's own new-row output.
    /// The rows go from the prefill's output straight into the arena slots the graph
    /// reads — no host plane is allocated — and the answer is the attention mask of the
    /// rows written.
    ///
    /// The seed is `layers · prompt_rows · hkv` f32, layer-major, the prefill's output
    /// layout, and only those first values of `k_rows`/`v_rows` are read: a prefill that
    /// comes back longer than the layers it serves is not an error, its excess is
    /// ignored. A seed shorter than that is, and the two halves have to be the same
    /// length.
    ///
    /// The rows above the prompt are whatever the slots already held — zero in a fresh
    /// arena, a previous clip's rows when a cached graph is re-seeded — so the mask, not
    /// the zeros, is what keeps them out of the answer.
    pub fn resident_cache_planes(
        &mut self,
        layers: usize,
        capacity: usize,
        prompt_rows: usize,
        hkv: usize,
        k_rows: &[f32],
        v_rows: &[f32],
    ) -> Result<Vec<f32>> {
        self.seed_planes(
            layers,
            0,
            prompt_rows * hkv,
            prompt_rows,
            hkv,
            k_rows,
            v_rows,
        )?;
        self.register_plane_feeds(layers)?;
        Ok(resident_mask(prompt_rows, capacity))
    }

    /// [`Self::resident_cache_planes`]'s write, without the feed hook: a prefill's
    /// `[layers, prompt_rows, hkv]` rows go into the planes at `row`, each plane row `stride`
    /// values wide. `row = 0, stride = prompt_rows · hkv` is the one-cache plane; a lane's
    /// slab of a `[lanes, capacity + 1, hkv]` plane is `row = lane, stride = (capacity + 1) ·
    /// hkv`, so a lane's rows are the one contiguous span that starts at its own row.
    fn seed_planes(
        &mut self,
        layers: usize,
        row: usize,
        stride: usize,
        prompt_rows: usize,
        hkv: usize,
        k_rows: &[f32],
        v_rows: &[f32],
    ) -> Result<()> {
        let span = prompt_rows * hkv;
        let seed = layers * span;
        if span == 0 || k_rows.len() != v_rows.len() || k_rows.len() < seed {
            bail!(
                "the resident cache seed is not `[{layers}, {prompt_rows}, {hkv}]` rows \
                 ({} and {} values)",
                k_rows.len(),
                v_rows.len()
            );
        }
        for l in 0..layers {
            let src = l * span;
            self.write_layer_planes(
                l,
                row,
                stride,
                &k_rows[src..src + span],
                &v_rows[src..src + span],
            )?;
        }
        Ok(())
    }

    /// The live rows of the first `layers` `k{l}`/`v{l}` planes, `k0,v0,k1,v1,…`, each plane's
    /// `rows` rows of `hkv` values from the plane's row 0. One batched readback whatever the
    /// layer count: one device round trip.
    ///
    /// With [`Self::write_plane_rows`] this is the pair a capacity rebuild moves the cache with
    /// (read out of the old graph, write into the one that replaces it). No product input
    /// reaches a rebuild — the answers the product produces stay inside the compiled capacity —
    /// so that pair is exercised by `tests/plane_rebuild.rs` and the draft-acceptance parity
    /// arms, not by a stand row.
    pub fn read_plane_rows(&self, layers: usize, rows: usize, hkv: usize) -> Result<Vec<Vec<f32>>> {
        self.read_plane_span(0..layers, 0, rows * hkv, rows, hkv)
    }

    /// [`Self::read_plane_rows`] of one lane's slab of a `[lanes, capacity + 1, hkv]` plane:
    /// lane `lane`'s `rows` rows, each plane row `(capacity + 1) · hkv` values wide. With
    /// [`Self::write_plane_rows_range`] this is the pair a lane hand-off moves one lane's
    /// prefix with, which is reached at every batch's tail.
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

    /// The readback both forms are: `rows` rows of `hkv` values at `row` of each plane, each
    /// plane row `stride` values wide.
    ///
    /// The one-cache form states the live span as `stride` and asks its row 0, so the answer is
    /// the cache itself; a lane states the plane's own row width and asks its own row, and the
    /// answer — that lane's whole slab — is truncated to the `rows` it holds.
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
                // A plane's row is its whole slab; only the live rows of it are the cache.
                held.truncate(rows * hkv);
                Ok(held)
            })
            .collect()
    }

    /// Write [`Self::read_plane_rows`]'s rows for `layers`, in its order and count, into this
    /// graph's planes. The rows above the ones handed in are left as they were — zero in a fresh
    /// arena, the previous cache's rows in one that has already been written.
    pub fn write_plane_rows_range(
        &mut self,
        layers: std::ops::Range<usize>,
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
            // The rows are the plane's first ones, so each write is one span from row 0 and the
            // data's own length is that span.
            self.write_layer_planes(l, 0, pair[0].len(), &pair[0], &pair[1])?;
        }
        Ok(())
    }

    /// [`Self::write_plane_rows_range`] over every layer, with the planes hooked to their own
    /// new-row outputs: the pair a capacity rebuild writes with.
    pub fn write_plane_rows(&mut self, layers: usize, rows: &[Vec<f32>]) -> Result<()> {
        self.write_plane_rows_range(0..layers, rows)?;
        self.register_plane_feeds(layers)
    }

    /// Write one layer's `k{l}` and `v{l}` rows into their plane slots: `k`/`v` at row `row`,
    /// each row `stride` values wide.
    fn write_layer_planes(
        &mut self,
        l: usize,
        row: usize,
        stride: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<()> {
        for (kind, rows) in [("k", k), ("v", v)] {
            let name = plane_name(kind, l);
            if !self.session.write_gpu_handle_rows(&name, row, stride, rows) {
                return Err(anyhow!("the resident {name} plane refused its rows"));
            }
        }
        Ok(())
    }

    /// Hook each layer's `k{l}`/`v{l}` plane to this graph's own new-row output. The
    /// stage publishes the step's K rows then its V rows after its main output, so
    /// the feeds are that output order. The seed writers call it once their rows are in;
    /// a caller that writes rows itself ([`Self::write_plane_rows_range`], the lane
    /// hand-off) calls it after its last write.
    pub fn register_plane_feeds(&mut self, layers: usize) -> Result<()> {
        let base = 1; // the graph's main output
        for l in 0..layers {
            for (kind, output) in [("k", base + l), ("v", base + layers + l)] {
                let name = plane_name(kind, l);
                if !self.session.register_kv_row_feed(&name, output) {
                    return Err(anyhow!("the resident {name} plane refused its row feed"));
                }
            }
        }
        Ok(())
    }

    /// One plane-cache step: run, read only `read`, and fold each layer's new
    /// row into its handle. `row_elems` is one layer's row width (`hkv`). The run
    /// and its feed are the step's two submissions, as [`Self::run_read`] counts
    /// them.
    pub fn run_resident_planes(
        &mut self,
        inputs: &[(String, Vec<f32>)],
        row: usize,
        row_elems: usize,
        read: &[usize],
    ) -> Option<Vec<Vec<f32>>> {
        self.run_resident_planes_rows(inputs, row, 1, row_elems, read)
    }

    /// [`Self::run_resident_planes`] with a step of `rows` rows: row `j` of every
    /// layer's new-row output lands at `row + j` of its handle, one device-side
    /// feed per row (the runtime's feed carries one row per call), so the step is
    /// `1 + rows` submissions — the run's own count comes from [`Self::run_read`].
    ///
    /// `None` means a feed was refused, and the feeds before it have already
    /// landed: the planes are then part-written, so the caller must discard the
    /// cache (every caller here treats it as fatal, never as a retry).
    pub fn run_resident_planes_rows(
        &mut self,
        inputs: &[(String, Vec<f32>)],
        row: usize,
        rows: usize,
        row_elems: usize,
        read: &[usize],
    ) -> Option<Vec<Vec<f32>>> {
        let out = self.run_read(inputs, read);
        bump(rows as u64, rows as u64);
        for j in 0..rows {
            if !self.session.feed_kv_row(j, row + j, row_elems) {
                return None;
            }
        }
        Some(out)
    }

    /// Seed lane `lane` of a lane graph from a prefill's `[layers, prompt_rows, hkv]` rows —
    /// [`Self::resident_cache_planes`] one lane at a time, so the call holds one lane's seed
    /// rather than every lane's.
    ///
    /// The plane is `[lanes, capacity + 1, hkv]`, so a seed longer than `capacity + 1` rows
    /// would run into the neighbouring lane's slab: it is refused here rather than written.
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
            layers,
            lane,
            (capacity + 1) * hkv,
            prompt_rows,
            hkv,
            k_rows,
            v_rows,
        )
    }

    /// One step of a lane graph: run, read only `read`, and fold each lane's new row into its
    /// own plane at its own row (`dst_rows`, one per lane, `row_elems` = `hkv`). One device
    /// submission for every lane's every layer — where [`Self::run_resident_planes_rows`] needs
    /// one feed per row.
    pub fn run_resident_lanes(
        &mut self,
        inputs: &[(String, Vec<f32>)],
        dst_rows: &[usize],
        seq_cap: usize,
        row_elems: usize,
        read: &[usize],
    ) -> Option<Vec<Vec<f32>>> {
        let out = self.run_read(inputs, read);
        // One ragged feed is one submission and one wait whatever its lane count.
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

/// One graph built and compiled: what a build step leaves behind.
///
/// The graph is then fed again and again (a frame, a window, a submission) and never
/// rebuilt inside the run.
///
/// A compiled graph lives in this process only: the engine persists optimized LIR
/// (`mahbot_rlx_runtime::AotCache`) but not the backend's executable, so a second process
/// still pays `backend.compile_lir` — there is nothing here to reuse across runs.
pub struct Compiled {
    pub runner: Runner,
}

impl Compiled {
    /// The build step for one graph: emit was the caller's, this lower it, compiles
    /// it and uploads its params — the price paid once, before any pass. The device is
    /// the run's (`crate::device`), so a compile cannot be asked for another.
    pub fn new(built: BuiltModel) -> Result<Self> {
        let runner = Runner::compile(built)?;
        Ok(Self { runner })
    }

    /// The run step: one pass on the compiled graph.
    pub fn run(&mut self, inputs: &[(String, Vec<f32>)]) -> Vec<Vec<f32>> {
        self.runner.run(inputs)
    }

    /// What this graph's parameter upload cost — the copy's share of the compile
    /// bracket, and its rate.
    #[doc(hidden)]
    #[must_use]
    pub fn upload(&self) -> Upload {
        self.runner.upload
    }

    /// One pass with borrowed inputs: the caller owns the state buffers and must
    /// not have them copied just to be read.
    pub fn run_slices(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        self.runner.run_slices(inputs)
    }

    /// [`Runner::schedule_step_names`] on this graph.
    pub fn schedule_step_names(&self) -> Option<Vec<&'static str>> {
        self.runner.schedule_step_names()
    }

    /// [`Runner::arena_scratch_bytes`] on this graph.
    pub fn arena_scratch_bytes(&self) -> Option<u64> {
        self.runner.arena_scratch_bytes()
    }

    /// [`Runner::arena_bytes`] on this graph.
    pub fn arena_bytes(&self) -> Option<u64> {
        self.runner.arena_bytes()
    }
}

// ── the roles glued into one pass each ─────────────────────────────

/// How many tokens the recognition sound front produces from `frames` mel
/// frames (three stride-2, 3×3 convolutions).
pub fn asr_tokens(frames: usize) -> usize {
    let mut w = frames;
    for _ in 0..3 {
        w = (w + 2 - 3) / 2 + 1;
    }
    w
}

/// The rows of the recognition encoder's learned position table: one per encoder token, so a
/// single pass reads at most eight mel frames a row — [`asr_tokens`]' inverse. Read from the file
/// rather than written down, because it is a weight's own shape.
pub fn asr_position_rows(sound: &Model) -> Result<usize> {
    Ok(sound.plan("a.position_embd.weight")?.dims[0])
}

/// The conv front's width per token: 480 channels over the mel bins the three
/// stride-2 convolutions halve. Written once — the front's reshape, the tail's
/// `conv_out` and the group pass all read it, and a mismatch between them would
/// mis-shape the tail's input silently.
pub fn flat_width(mel_bins: usize) -> usize {
    480 * (mel_bins / 8)
}

/// `[L, C]` → `[1, C, 1, L]`: the layout a convolution reads, so the wave
/// transformer's output can feed the codec in the same graph.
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

/// The codec's windows over a part: the DAC stages are convolutional (their
/// LayerNorm is per position) and causal, so a window with its left margin gives
/// exactly the whole part's samples over its core, and the planned arena — which
/// is a graph's — shrinks with the window instead of being the part's.
///
/// The window is 144 frames — two of the front's chunks ([`FRONT_WINDOW`]): every
/// window runs its graph over every frame in it, so a longer window is fewer
/// graph runs over the same frames, each convolution at twice the columns and for
/// twice the frames. Doubling again is the same curve's next step and is not
/// taken, because the arena grows with the window.
pub const DAC_WINDOW: usize = 144;
/// The wave transformer's own window: the front is cut at this many frames so
/// its output does not depend on the part's total length.
pub const FRONT_WINDOW: usize = 72;
/// Frames of K/V state a full chunk carries into the next one: the chunk it runs
/// less the single frame it re-reads. The caller allocates its carry with it.
pub const FRONT_CARRY: usize = FRONT_WINDOW - 1;
/// Frames of left context a window's span carries before its core, clipped at the
/// part's own left edge: the four DAC blocks' kernels and strides reach this far
/// into a window, so a core sample never reads a window edge the part does not
/// have. There is no right margin — the decoder is causal, so frames past the core
/// would produce only outputs the stitch discards.
pub const DAC_MARGIN: usize = 4;

/// One window's span: the core `[a, b)` extended `left` frames before it and
/// `right` after, clipped at the part's own edges. [`windows`] uses it with a zero
/// right margin; a caller that prices a right margin reads both arms through it,
/// from the one cut.
pub fn window_span(rows: usize, a: usize, b: usize, left: usize, right: usize) -> (usize, usize) {
    (a.saturating_sub(left), (b + right).min(rows))
}

/// Codec windows over the part's frames: `(p0, p1, a, b)` — the span the DAC
/// graphs read and the core `[a, b)` the stitch keeps. A window's span carries
/// `margin` frames of left context and none on the right: the decoder is causal
/// (every convolution pads its left edge and a transposed conv narrows to the
/// samples it owns), so frames past the core produce outputs `stitch_window`
/// discards. The first window is not padded past the part's own left edge.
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

/// How the sound half is cut into graphs.
/// The arena is a graph's, so the cut follows the planned sizes at the window the
/// sound half actually runs ([`DAC_WINDOW`], 144 frames — twice what this cut
/// was first drawn at): the front and the codec's first four stages,
/// stages 4–5, stages 6–7 — three graphs instead of nine. A group whose plan
/// outgrew the backend's per-binding limit would show up as host routing or arena
/// striping.
pub fn codec_groups() -> Vec<std::ops::Range<usize>> {
    vec![0..4, 4..6, 6..DAC_STAGES]
}

/// Waveform samples per code frame: two stride-2 transposed convs, then the four
/// DAC stages' strides 8/5/4/3, multiply to `2·2·8·5·4·3 = 1920`.
pub fn samples_per_frame() -> usize {
    dac_stage_io(DAC_STAGES, 1).1
}

/// The name one sound graph carries: its stage group, its frame count and the K/V prefix
/// it runs at. The flow's name and the compile report's `kind` are this one string, so a
/// line names the graph it timed — a second spelling would split one identity in two.
fn sound_graph_name(stages: &std::ops::Range<usize>, frames: usize, prefix: usize) -> String {
    format!(
        "tts_sound_{}_{}_{frames}_p{prefix}",
        stages.start, stages.end
    )
}

/// One graph of the sound half: the front (codes → the RVQ codebook decode → the
/// wave transformer → the codec's `[1, C, 1, frames]` input) when the group starts
/// at the codec's input, then the group's own stages.
///
/// Public because the cold-read harness needs this build without the compile that follows it,
/// to price what a cold synthesis reads off the sound file — [`sound_graph`] is this build plus
/// that compile.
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

/// One compiled sound-half graph: `frames` frames of `stages`, at the K/V `prefix`
/// the front carries. The caller owns it, so it is given back as soon as the windows
/// that run it are done: one length's before the next length's is built, and a
/// group's before the next group is.
///
/// The sound half's only compile entry point, and it reports (`crate::report::compiled`)
/// under the flow's own name (`sound_graph_name`): `build=` and `compile=` are printed
/// apart because only their sum reconciles with the per-call build figure
/// [`crate::synth::Synthesis`] already exposes, and `build=` alone would read as a much
/// smaller number than the call paid. The report sits in the build rather than at either
/// caller: a stage group's graph is built inside the group × the part's window lengths and
/// the front's carried chunk is picked per window, so a line printed by a caller would be
/// a line per window instead of one per build — and a second call at the same length, which
/// rebuilds every one of these graphs, has to print again rather than go quiet.
///
/// `upload=` is not the bytes the file declares for the tensors bound here: an F16 tensor is
/// widened to f32 as its bytes go to the device and the codec's non-rank-2 quantised weights
/// are dequantised on the host, so a line reads more than its tensors occupy in the file — the
/// front group's ~247 MiB against 196, the middle group's ~30 against 22, the tail's ~1.3
/// against 0.9 — before the skip below takes the front's packed rank-2 tensors back out of it.
///
/// `skipped=` is the reading this line exists to make visible, and it says the sound half
/// skips almost nothing. A sound graph does declare a weight-sharing scope — every parameter
/// it binds is served from the sound file — so the front group's packed rank-2 tensors are
/// parked in the shared weight pool and skipped on a rebuild (~56.6 MiB of its ~247). Nothing
/// else can: the two codec stage groups carry no packed rank-2 tensor at all. Their weights
/// are the codec's convolutions — quantised in the file and dequantised to f32 on the host,
/// or f16 in the file and widened as they are written — and every one of them is an f32
/// parameter. On the graphics device such a parameter lives in its own build's freshly zeroed
/// arena rather than in the shared pool, and the residency test is keyed to the pool, so
/// `skipped=` reads zero for both stage groups on every call there and only the front group's
/// figure can move. The dequantised ones never consult residency on either device; the widened
/// ones do, and the processor holds an f32 parameter across builds, so a processor take skips
/// them.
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

/// A part's wave-transformer graphs: the first window at the part's own length and
/// the full chunk every later window runs, built when the window that needs it asks.
/// The front's loop owns them, so the first window's graph is gone before the
/// carried chunk's is built and the front never holds two arenas.
pub struct FrontGraphs {
    model: Arc<Model>,
    stages: std::ops::Range<usize>,
    /// The part's first window, at its own length; dropped once the carried chunk
    /// replaces it.
    first: Option<Compiled>,
    first_len: usize,
    /// The length the carried chunk runs, `None` for a part of one chunk or less.
    next_len: Option<usize>,
    carried: Option<Compiled>,
    /// What the graphs built here cost to compile and upload, the caller adding it
    /// to its own build figure: only a build is timed, never the window that asks
    /// for one already held.
    built_ms: f64,
}

/// The window lengths a part of `frames` runs a graph for: its first window, and
/// the full chunk every later window runs (a part that does not end on a chunk
/// boundary pads its last window with code 0, whose outputs the stitch discards).
/// Two graphs at most, because a graph per tail length costs more to build than
/// the padded width costs to run (`tests/sound_decoder_cost.rs`).
fn front_lengths(frames: usize) -> (usize, Option<usize>) {
    (
        frames.min(FRONT_WINDOW),
        (frames > FRONT_WINDOW).then_some(FRONT_WINDOW),
    )
}

impl FrontGraphs {
    /// Build the first window's graph. The carried chunk's graph is built by the
    /// first window past the first, once the first window's graph has gone.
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

    /// The graph the window at `a` runs and the length it runs over: the first
    /// window its own length, every later one the full chunk — zero-padded when it
    /// is the part's last, and the two always agree so a window's input is the
    /// width its graph declares. A window the part does not have is refused by
    /// name, not run on a graph that has gone.
    pub fn pick(&mut self, a: usize) -> Result<(&mut Compiled, usize)> {
        if a == 0 {
            let Some(first) = self.first.as_mut() else {
                bail!("window 0 runs the first window's graph, which has been released");
            };
            return Ok((first, self.first_len));
        }
        if self.carried.is_none() {
            // A part of one chunk or less has no window past the first, and
            // `front_lengths` names the carried length for exactly the parts that do.
            // The first window's graph goes before the carried chunk's is built, so
            // the two arenas never coexist.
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

    /// Milliseconds the graphs built here took, the figure [`crate::synth::Synthesis`]
    /// adds to what its call paid — a window that runs a graph already held adds
    /// nothing.
    #[must_use]
    pub fn built_ms(&self) -> f64 {
        self.built_ms
    }
}

/// The sampler as a graph of **one node**: logits in, drawn ids out
/// (`Op::Sample`). Nothing computes after it, which is what the engine's own
/// phase schedule asks for — a `Sample` is assigned the **epilogue** phase
/// (`mahbot-rlx-ir/src/phase.rs`), so in a graph that has compute after the draw the
/// node index and the execution order disagree and the slot it reads can be
/// reused. A draw at the head's output, in its own graph, has
/// no such disagreement.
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

/// Build the sampler graph: `[rows, vocab]` logits in, `[rows]` drawn ids out.
pub fn sample_graph(vocab: usize, rows: usize, sampler: SampleSpec) -> Result<BuiltModel> {
    let mut weights = NoWeights;
    let flow = ModelFlow::new(format!("sample_{vocab}_{rows}"))
        .with_profile(profile())
        .input("logits", Shape::new(&[rows, vocab], DType::F32))
        .layer_stage(SampleStage { rows, sampler })
        .output("ids");
    flow.build(&mut weights).map_err(Into::into)
}

/// The sampler for **one** row at a time (`[1, vocab]` in, one id out) — the
/// shape a step-by-step walk needs.
pub fn sample_graph_one(vocab: usize, sampler: SampleSpec) -> Result<BuiltModel> {
    sample_graph(vocab, 1, sampler)
}

/// How the pipeline draws: the engine's fused `Op::Sample` at the head's output
/// (top-k, top-p, temperature, seed — one node, no host round trip).
#[derive(Clone, Copy, Debug)]
pub struct SampleSpec {
    pub top_k: usize,
    pub top_p: f32,
    pub temperature: f32,
    pub seed: u64,
}

// ── the mel front end (ours, not the file's) ───────────────────────

/// The sample rate the front is defined at. It is not in the files either: the
/// models are trained at 16 kHz and the filters are not stored at all.
pub const MEL_SAMPLE_RATE: f64 = 16000.0;
/// The front's window and hop: a 400-point window (25 ms) and a hop of 160
/// (10 ms) — the only two numbers of the front that are a choice rather than a
/// consequence of the files.
pub const MEL_WINDOW: usize = 400;
pub const MEL_HOP: usize = 160;

/// A periodic Hann window of `n` points, as an `[1, n]` row of the frame matrix.
pub fn hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()) as f32)
        .collect()
}

/// The real DFT as two `[n, n/2 + 1]` matrices — cosine and sine of
/// `2π·k·i/n`. A 400-point transform is 201 non-negative frequency bins; the
/// frame is multiplied by the window and then by these, which is the whole
/// transform in full (no FFT, and nothing to fuse).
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

/// Triangular mel filters for the **recognition** front, `[n_freq, bins]`: the
/// Slaney mel scale and Slaney area normalisation the recognition front uses
/// (`norm="slaney"`, `mel_scale="slaney"`), not HTK. The speaker
/// encoder's 24 kHz front is separate (`host::mel_24k`).
pub fn mel_filters(bins: usize, n_freq: usize, sample_rate: f64, f_max: f64) -> Vec<f32> {
    // Slaney: linear below 1 kHz (`200/3` Hz per mel), logarithmic above it.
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

/// The recognition mel front end: raw samples in, the log-mel spectrogram the
/// recognition sound encoder reads, in its own `[batch, 1, bins, frames]` layout.
/// It uses HTK filters and the **power** spectrum (`re² + im²`, no `sqrt`); the
/// speaker encoder's front is `host::mel_24k` (Slaney filters, amplitude).
///
/// Nothing here is stored in any file: the window, the DFT matrices and
/// the filters are computed, the frames are cut at `hop` with `window` points and
/// reflect padding of `window/2` on both sides (so frame `i` is centred on sample
/// `i·hop`), and the log-mel is `log10` of the filter outputs, clamped at
/// `max − 8` over the whole utterance and scaled `(x + 4) / 4` — the convention
/// the reference uses: the clamp and the scale are taken over the whole
/// utterance, not per frame.
///
/// `batch` independent utterances ride the same graph: each one is padded,
/// gathered and clamped on its own — the clamp is taken over that utterance's every
/// frame and bin, as it is when the graph computes one — so a window's mel is what
/// it would be alone.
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

        // The frames: `window` points every `hop`, with the signal reflected half
        // a window on each side so every frame is centred. One gather with a
        // precomputed index row replaces a `Narrow` per frame plus a `Concat`
        // (3 001 nodes at the 30 s recognition shape). Each utterance of the batch
        // is padded inside its own row and gathered by its own base offset.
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

        // The window (a row, broadcast over the frames).
        let w = ctx.synth_param(
            "mel.window",
            hann_window(n),
            Shape::new(&[1, n], DType::F32),
        );
        let w = emit::expand(ctx, w, &[batch * raw, n]);
        let xw = emit::mul(ctx, frames, w);

        // The DFT: |X|² = re² + im².
        let (cos, sin) = dft_matrices(n);
        let cos = ctx.synth_param("mel.dft.cos", cos, Shape::new(&[n, n_freq], DType::F32));
        let sin = ctx.synth_param("mel.dft.sin", sin, Shape::new(&[n, n_freq], DType::F32));
        let re = emit::h(ctx).mm(xw, cos);
        let im = emit::h(ctx).mm(xw, sin);
        let re2 = emit::mul(ctx, re, re);
        let im2 = emit::mul(ctx, im, im);
        let power = emit::add(ctx, re2, im2);

        // The filter bank, then the log.
        let fb = ctx.synth_param(
            "mel.filters",
            mel_filters(bins, n_freq, MEL_SAMPLE_RATE, MEL_SAMPLE_RATE / 2.0),
            Shape::new(&[n_freq, bins], DType::F32),
        );
        let mel = emit::h(ctx).mm(power, fb);
        // `max(mel, 1e-10)`: a zero energy would be `log10(0)`.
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

        // The clamp over the whole of each utterance — every frame and every bin of
        // it, and no other window's — then `(x + 4) / 4`.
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

        // `[batch, raw, bins]` → drop each utterance's last frame →
        // `[batch, 1, bins, t]`.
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

/// The mel front end as a graph: `batch` utterances of `hop · frames` samples
/// each (the front computes one frame past the window and drops it), the
/// `[batch, 1, bins, frames]` log-mel the sound encoder takes out.
pub fn mel_frontend(frames: usize, bins: usize, batch: usize) -> Result<BuiltModel> {
    let (window, hop) = (MEL_WINDOW, MEL_HOP);
    let batch = batch.max(1);
    let samples = hop * frames;
    // The front has no weights at all — every constant in it is computed — so the
    // weight source is the loader of no file. It still has to answer `has`.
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

/// A weight source for a graph that has no weights (the mel front end, and the
/// one-op graphs).
pub struct NoWeights;

impl mahbot_rlx_flow::WeightSource for NoWeights {
    fn take(&mut self, key: &str, _transpose: bool) -> Result<(Vec<f32>, Vec<usize>)> {
        bail!("the mel front end has no weights, but `{key}` was asked for")
    }

    fn has(&self, _key: &str) -> bool {
        false
    }
}

/// The weight bytes one run of `graph` streams: every dense and packed matrix and
/// every convolution its nodes read, counted **once per read**. It counts a
/// block the predictor reads at each of its levels once per level — the block is
/// streamed that many times, and a rate over the graph's *resident* bytes would
/// overstate what the memory system delivered. Only an operand that **is** a
/// parameter counts: an activation the shape happens to put in that position is the
/// phase's own traffic, not its weight stream. Norms' and attention's small vectors,
/// gathered table rows (a row read is not the table) and the input side are outside
/// this figure.
///
/// Only a node that can reach an output counts, for the same reason: the multiply a
/// dead branch carries costs no bytes once the runtime's cleanup drops it, and the
/// predictor's level-0 stack is exactly that — its last block's output feeds nothing
/// (level 1 embeds the drawn code), so counting it would price a read the schedule
/// never issues.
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
    use super::{DAC_WINDOW, FRONT_CARRY, FRONT_WINDOW, front_lengths, sound_graph_name, windows};

    /// A sound graph's identity is its stage group, its frame count and its K/V prefix —
    /// the flow's name and the compile report's `kind`, one string for one graph. Each part
    /// moves the name, so a line cannot be read back to the wrong build.
    #[test]
    fn a_sound_graph_is_named_by_its_group_and_geometry() {
        assert_eq!(
            sound_graph_name(&(4..6), DAC_WINDOW, 0),
            "tts_sound_4_6_144_p0"
        );
        let front = sound_graph_name(&(0..4), FRONT_WINDOW, 0);
        assert_ne!(front, sound_graph_name(&(4..6), FRONT_WINDOW, 0));
        assert_ne!(front, sound_graph_name(&(0..4), 23, 0));
        assert_ne!(front, sound_graph_name(&(0..4), FRONT_WINDOW, FRONT_CARRY));
    }

    /// The three sound tables the graphs read by row are declared by
    /// `emit::row_table`, never as an f32 image — the revert a plain run can see,
    /// since the graphs that read them need the sound file (see [`emit::gather_rows`]
    /// for what a model-free check cannot reach).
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
            // The revert this guards: widening the table again. It adds an
            // `f32_param` call, which this sees whatever the row-table call looks
            // like.
            assert!(
                !src.contains(&format!("f32_param(ctx,model,\"{name}\"")),
                "`{name}` is declared as an f32 image — it is a packed row table"
            );
        }
    }

    /// The codec's windows tile the part: every frame falls in exactly one core, a
    /// core sits inside its span, no span leaves the part or reaches more than one
    /// left margin before its core — and a span carries no right margin, because
    /// the groups are causal and a sample past the core is one `stitch_window`
    /// discards.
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
        // The part's own shape: three windows, two of them a full one and the tail
        // its true 42 frames.
        assert_eq!(
            windows(330, 144, 4),
            vec![(0, 144, 0, 144), (140, 288, 144, 288), (284, 330, 288, 330)]
        );
    }

    /// Two graphs at most: a part of one chunk or less has its first window only,
    /// and every longer part adds the one chunk every later window runs.
    #[test]
    fn a_part_runs_two_front_graphs_at_most() {
        assert_eq!(front_lengths(40), (40, None));
        assert_eq!(front_lengths(FRONT_WINDOW), (72, None));
        assert_eq!(front_lengths(FRONT_WINDOW + 1), (72, Some(72)));
        assert_eq!(front_lengths(330), (72, Some(72)));
    }

    /// A parameter the build handed over empty is this crate's own `unresolved` error when
    /// the graph gives it elements, and the build's values only when it really holds
    /// nothing — the route that keeps a released weight from running the graph on zeros.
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

    /// A packed parameter the graph declares no length for — at zero bytes, or not as a U8
    /// parameter at all — is refused by name: a build that dropped the placeholder's buffer
    /// without carrying its length leaves exactly the first, and a write against a length
    /// nothing declared is unbounded.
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

    /// A declared parameter whose build record never reached the compile is refused with its
    /// own message, not the placeholder one — the cause is a build that is not this compile's,
    /// and writing nothing would leave it at whatever the arena held.
    #[test]
    fn a_declaration_with_no_build_record_is_refused_with_its_own_message() {
        let message = format!("{:#}", super::unresolved_packed("w\0q", 144));
        assert!(
            message.contains("`w\0q`")
                && message.contains("144")
                && message.contains("not the build this compile is for")
                && !message.contains("placeholder"),
            "{message}"
        );
    }
}
