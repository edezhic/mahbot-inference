// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// Banded SDPA at prefill sizes, in three forms. Two-sided: `MaskKind::Window(w)` at
// `seq_q == seq_k`. Causal-window: `MaskKind::SlidingWindow(w)` at `seq_q == seq_k`
// where the cache is wider than the window, so the window binds and a row keeps the
// `w + 1` keys behind it instead of the two-sided `2w + 1`. Dense: a `MaskKind::None`
// step whose extents are square and whose many-row score matrix is past that
// arrangement's scratch cap. One pass over the keys inside each query block's band —
// the whole sequence when `w >= seq`, which is the dense form. All three are one
// dispatch: the plan writes `window = seq_k` for the dense step and lowers it to the
// same kernel (`params.mask_kind == 5`, `backend::attention_route::BAND_MASK_KIND`),
// while the causal-window step keeps the kind it declares (`params.mask_kind == 3`),
// which is what the in-band test below branches on.
//
// `plan_attention` routes `MaskKind::Window(_)` here instead and refuses, naming
// the shapes, any geometry this entry cannot hold. A dense step is taken here
// only where its many-row arrangement no longer fits its 512 MiB scratch cap
// *and* the cooperative dense square form (`backend::attention_route`'s
// `dense_coop`) does not take it: the stand's four global layers at 8 192 rows
// are that form's now, and this kernel is what they keep where the adapter
// cannot build or verify it. Below the cap the f32 dense arrangement is
// affordable and its answer is the tighter one, so a dense step keeps it. A
// `MaskKind::SlidingWindow` step comes here only where its window binds, `seq_k >
// w + 1` — a row keeps the window's keys plus the one being appended, so a prompt
// one longer than the window still hides nothing; a prompt the window already
// covers keeps the arrangement it had, and an admission refusal falls back to
// that arrangement rather than being an error.
//
// The algorithm is FlashAttention-2's block form, not the fused entry's
// one-thread-per-query-row walk: a workgroup owns `BM` query rows of one
// `(batch, head)`, stages the key and value blocks it needs in workgroup memory
// (the K tile is reused for V once the block's scores are read) and keeps the
// running output, max and sum in **registers** as
//   m_new = max(m, max_k s_k);  alpha = exp(m - m_new)
//   l     = alpha·l + Σ_k exp(s_k - m_new)
//   O[d]  = alpha·O[d] + Σ_k exp(s_k - m_new)·V[k][d]
// per key *block* rather than per key, so one rescale of O covers `BK` keys
// instead of one key. `BM·C` threads cover the row block: thread `c` of a row
// owns `DPER` of the row's dims, which is `DPER` f32 of Q and the same of O in
// registers — `BM·head_dim / THREADS`, the same figure (32) at every head width.
//
// The band is the point. For query block `[q0, q0+BM)` the walked key range is
// `[max(0, q0 - w), min(seq, q0 + BM + w))`: a key block wholly outside it is
// never touched, and the in-band condition `|q - k| <= w` is applied per row
// inside the edge blocks. At the fork's encoder geometry (8 192 rows, w = 512,
// `BM = 64`) an interior query block walks 1 088 keys of 8 192, 1 052 on average
// over the clipped ends — 7.8× less work than a dense pass. `w >= seq` degenerates
// to "no band": the range is the whole sequence and the mask never fires, which is
// the global layers' shape and must equal `MaskKind::None` exactly.
//
// The causal-window form has no forward edge — causality is the edge — so its range
// is `[max(0, q0 - w), min(seq, q0 + BM))` and its test is `ki <= q && q - ki <= w`.
// That is `w + 1` keys a row against the two-sided form's `2w + 1`, and the block
// never stages a key ahead of its own last row. The window is what makes the prompt
// pass cheap: without it the same step is the decomposed arrangement's dense square.
//
// Staging is f16 with f32 accumulation — 16-bit operands, 32-bit accumulation,
// which is what the reference engine does. The same body is built with a
// `vec4<f32>` tile by `kernels::bind_band_stage` on an adapter that does not
// advertise `Features::SHADER_F16`, and behind `RLX_WGPU_ATTENTION_BAND_F32` on
// one that does: one source, one substituted token, so the two can never drift.
// A windowed prompt pass is built f32 whatever the adapter advertises: it replaces
// an f32 arrangement, so the bound has to move the walk and not the operands.
//
// Tile parameters, and why:
//   * `THREADS = 512` and `DPER = 32`: a workgroup's rows are `THREADS / C`, so
//     the thread count is the lever on `BM` that does not touch a thread's
//     registers. A thread's Q and O are 32 f32 each whatever the head width.
//   * `C = head_dim / DPER` threads a row and `BM = THREADS / C` rows a
//     workgroup — 256 rows at head width 64, 128 at 128, 64 at 256, 32 at 512.
//     `C` is never 1: the reduce sums a row's chunks in pairs at `C = 2` and in
//     fours above, and a one-chunk row would read the next row's partials. A width
//     that would build one is refused by the plan (`ATTENTION_BAND_MIN_HEAD_DIM`).
//   * `BK` staged keys: the largest power of two in `{32, 16, 8, 4, 2}` whose K
//     tile (`BK·head_dim` f16) plus the score partials (`THREADS·BK` f32) and the
//     block's scores (`BM·BK` f32) fits the adapter's
//     `maxComputeWorkgroupStorageSize` less a sixteenth — 8 keys at every width on
//     this rig's 32 768 B, 4 on WebGPU's *guaranteed* 16 384 B. That degradation
//     is of the walk and not of the answer: a smaller block only means more
//     barriers. The partials alone are `THREADS·BK·4` bytes, which is what keeps
//     the block from being larger.
//
// A row past the walked extent — the last block of a sequence that is not a
// multiple of `BM` — runs none of the arithmetic: its threads skip the score
// dot, the chunk reduce and the P·V accumulation and only reach the barriers, so
// no compute is spent on rows that carry no input.
// Its Q load and its address math stay in bounds through `q_abs`, which is
// clamped to the last live row.
//
// Fully-masked rows do not arise under this mask kind (a window always contains
// the query itself), but the behaviour is defined: a row with `l == 0` — an empty
// key sequence, which `plan_attention` refuses before it gets here — writes
// zeros rather than a 0/0 NaN. A masked key scores `-3.4e38` (the sentinel the
// fused entry's `mask_score` uses) and contributes `exp(-3.4e38 - m) = 0`; a block
// wholly outside a row's band therefore leaves (m, l, O) untouched, and its
// `exp(-3.4e38 + 3.4e38)` prefix is scaled to zero by the first in-band block's
// `alpha`.
//
// `attn_logit_softcap` is applied over the scaled score and before the mask, the
// order `attention.wgsl`'s `mask_score` uses (0 disables it, which is this
// model's value).
//
// Layout: Q/K/V/out are read and written through the per-axis strides in
// transpose in front. GQA maps the query head to its KV head the way the fused
// entry does (`h / (heads / kv_heads)`).
//
// The module-scope constants below are prepended by
// `kernels::attention_band_kernel`, which formats them from the head width the
// step declares — the file is not a standalone module. So is `enable f16;`: a
// global directive has to lead the module, ahead of the constants. `%STAGE%` is
// the one token the two staging widths differ in (`kernels::bind_band_stage`).

// The dims a thread owns are `SLOTS` four-wide slots, interleaved across the
// row's chunk threads: thread `c` of a row owns the dims of slots `j·C + c`. Two
// consequences, both load-bearing: the lanes of a row read consecutive slots of
// the staged tile (a `vec4` each, so a group of them covers whole banks), and a
// thread's four dims are four *consecutive* arena words, which is what the Q read
// and the output write coalesce across.
//
// Every loop over `j` and over the key block's `kk` below is a `// @unroll`
// block rather than a WGSL loop: the host repeats those statements with the
// index as a literal (`kernels::expand_band_loops`). A dynamically indexed
// local array is *not* a register array in the module wgpu builds — naga emits
// every loop with a termination guard that the backend cannot see through, so
// `q4[j]`, `o4[j]`, `score[kk]` and the rest land in thread-local memory and
// every use becomes a load and a store. The same mechanism is available to
// every backend behind wgpu, so this is not a property of one GPU family.
const SLOTS: u32 = DPER / 4u;

// The score a fully-masked key carries: `mask_score`'s own sentinel in
// `attention.wgsl`, so the two entries' masked rows read alike.
const NEG: f32 = -3.4e38;

// `kernels::AttentionParams`, verbatim — the uniform layout the host writes.
// The two move together; the fields this entry reads are the geometry, the
// strides, the scale and the cap (`mask_off` / `splits` / the mask strides are
// the other entries').
struct Params {
    batch: u32,
    heads: u32,
    seq_q: u32,
    seq_k: u32,
    head_dim: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,

    out_off: u32,
    mask_off: u32,
    mask_kind: u32,
    scale_bits: u32,
    window: u32,
    seq_q_stride: u32,
    seq_k_stride: u32,
    mask_batch_stride: u32,
    mask_head_stride: u32,
    kv_heads: u32,
    v_head_dim: u32,
    logit_softcap_bits: u32,

    q_batch_stride: u32, q_head_stride: u32, q_seq_stride: u32,
    splits: u32,
    k_batch_stride: u32, k_head_stride: u32, k_seq_stride: u32, _pad_k: u32,
    v_batch_stride: u32, v_head_stride: u32, v_seq_stride: u32, _pad_v: u32,
    o_batch_stride: u32, o_head_stride: u32, o_seq_stride: u32, _pad_o: u32,
};

@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<uniform>              params: Params;
// The decode entries' key-range partials. This entry never splits, but the
// module keeps the three-binding layout every attention entry shares, so one
// bind group serves whichever entry the run picks.
@group(0) @binding(2) var<storage, read_write> attention_parts: array<f32>;

// The staged key block, four dims a slot, then the value block in the same
// buffer: the block's scores are in `s_sh` by the time V is needed, so the tile
// is written once per phase and no second buffer is allocated.
var<workgroup> stage: array<%STAGE%, BK * C * SLOTS>;
// Per-chunk score partials, `[(row·C + chunk)·BK + key]`: what a chunk thread
// could not sum alone (the dot product spans the whole row) waits here for one
// barrier.
var<workgroup> part_s: array<f32, BM * C * BK>;
// The block's scores, once per (row, key): one thread a key sums the chunks,
// applies the cap and the mask, and every chunk thread of the row reads them
// back — `C` reads a row instead of the `C·BK` a redundant sum would take.
var<workgroup> s_sh: array<f32, BM * BK>;

@compute @workgroup_size(THREADS)
fn attention_band(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    // Backstops, not refusals: `plan_attention` refuses a zero sequence, a zero
    // head count and a width this module was not built for, so a step that
    // reaches here has none of them.
    if (params.seq_q == 0u || params.heads == 0u) { return; }

    let c = lid % C;
    let r = lid / C;
    let hd4 = C * SLOTS;   // the staged tile's slot count a key row occupies
    let seq = params.seq_q;
    let q0 = wid.x * BM;
    let bh = wid.y;
    let b = bh / params.heads;
    let h = bh % params.heads;
    let w = params.window;
    // The causal-window form keeps only the keys behind a row; the two-sided form keeps both sides.
    let causal = params.mask_kind == 3u;
    let scale = bitcast<f32>(params.scale_bits);
    let cap = bitcast<f32>(params.logit_softcap_bits);

    // A row past the walked extent keeps its threads in the workgroup (the
    // barriers below are its whole cost) but reads and writes no output; its
    // addresses are clamped so the register load stays in bounds.
    let live = q0 + r < seq;
    let q_abs = min(q0 + r, seq - 1u);

    // GQA/MQA: the query head's KV head, the fused entry's own mapping.
    let kv_denom = max(params.kv_heads, 1u);
    let kv_h = h / max(params.heads / kv_denom, 1u);
    let k_base = params.k_off + b * params.k_batch_stride + kv_h * params.k_head_stride;
    let v_base = params.v_off + b * params.v_batch_stride + kv_h * params.v_head_stride;
    let q_base = params.q_off
        + b * params.q_batch_stride
        + h * params.q_head_stride
        + q_abs * params.q_seq_stride
        + c * 4u;
    let o_base = params.out_off
        + b * params.o_batch_stride
        + h * params.o_head_stride
        + q_abs * params.o_seq_stride
        + c * 4u;

    // Q, O and the block's scores live in registers for the whole walk. The four
    // lanes of a slot are one `vec4`, so the score's dot product is four
    // independent accumulation chains rather than one serialized one.
    var q4: array<vec4<f32>, SLOTS>;
    // @unroll j
    { let o = q_base + %j%u * 4u * C; q4[%j%u] = vec4<f32>(arena[o], arena[o + 1u], arena[o + 2u], arena[o + 3u]); }
    // @end
    var o4: array<vec4<f32>, SLOTS>;
    // @unroll j
    o4[%j%u] = vec4<f32>(0.0);
    // @end
    var m_run: f32 = NEG;
    var l_run: f32 = 0.0;

    // The keys this block's rows can reach: `[q0 - w, q0 + BM)` for the causal-window form, whose
    // forward edge is causality itself, and `[q0 - w, q0 + BM + w)` for the two-sided form. Clipped
    // to the sequence, and a key block outside it is never read.
    let k_start = select(q0 - w, 0u, w > q0);
    let k_end = select(
        select(min(seq, q0 + BM + w), seq, w >= seq),
        min(seq, q0 + BM),
        causal,
    );

    var k0 = k_start;
    loop {
        if (k0 >= k_end) { break; }
        let kn = min(BK, k_end - k0);

        // ── Stage the K block ────────────────────────────────────────────────
        for (var i: u32 = lid; i < BK * hd4; i = i + THREADS) {
            let kk = i / hd4;
            let d0 = (i % hd4) * 4u;
            var v4 = vec4<f32>(0.0);
            if (kk < kn) {
                let o = k_base + (k0 + kk) * params.k_seq_stride + d0;
                v4 = vec4<f32>(arena[o], arena[o + 1u], arena[o + 2u], arena[o + 3u]);
            }
            stage[i] = %STAGE%(v4);
        }
        workgroupBarrier();

        // ── This chunk's share of every score in the block ───────────────────
        // One statement a key, repeated by the host: `part_s` and the tile are
        // addressed with the key as a literal.
        //
        // A thread whose row is past the sequence runs none of this: the last
        // block of a sequence that is not a multiple of `BM` carries rows with
        // no input, and they must not pay for a dot product whose result is
        // discarded. Every thread still reaches the barriers below, and the
        // tile's staging above is the block's work rather than a row's.
        if (live) {
            // @unroll kk
            {
                var acc = vec4<f32>(0.0);
                // @unroll j
                acc = acc + q4[%j%u] * vec4<f32>(stage[%kk%u * hd4 + %j%u * C + c]);
                // @end
                part_s[(r * C + c) * BK + %kk%u] = acc.x + acc.y + acc.z + acc.w;
            }
            // @end
        }
        workgroupBarrier();

        // ── Stage the V block over K, and sum one key a chunk ────────────────
        //
        // Both run between the same pair of barriers: the K tile is dead once the
        // partials are in `part_s`, and the reduce touches only `part_s` and
        // `s_sh`, so one barrier serves V's readers and the scores' together.
        for (var i: u32 = lid; i < BK * hd4; i = i + THREADS) {
            let kk = i / hd4;
            let d0 = (i % hd4) * 4u;
            var v4 = vec4<f32>(0.0);
            if (kk < kn) {
                let o = v_base + (k0 + kk) * params.v_seq_stride + d0;
                v4 = vec4<f32>(arena[o], arena[o + 1u], arena[o + 2u], arena[o + 3u]);
            }
            stage[i] = %STAGE%(v4);
        }
        if (live) {
            for (var kk: u32 = c; kk < BK; kk = kk + C) {
                // Four accumulators over the row's chunks, two at the two-chunk
                // width: one accumulator made the sum a dependent chain of `C`
                // shared-memory latencies, and
                // `C` is `2, 4, 8` or `16` — `C == 1` is not a form the kernel is
                // built with (`attention_band_form`), and the pair would read the
                // next row's partials there. Both arms are compile-time.
                var s0: f32 = 0.0;
                var s1: f32 = 0.0;
                var s2: f32 = 0.0;
                var s3: f32 = 0.0;
                if (C >= 4u) {
                    for (var cc: u32 = 0u; cc < C; cc = cc + 4u) {
                        s0 = s0 + part_s[(r * C + cc) * BK + kk];
                        s1 = s1 + part_s[(r * C + cc + 1u) * BK + kk];
                        s2 = s2 + part_s[(r * C + cc + 2u) * BK + kk];
                        s3 = s3 + part_s[(r * C + cc + 3u) * BK + kk];
                    }
                } else {
                    for (var cc: u32 = 0u; cc < C; cc = cc + 2u) {
                        s0 = s0 + part_s[(r * C + cc) * BK + kk];
                        s1 = s1 + part_s[(r * C + cc + 1u) * BK + kk];
                    }
                }
                var s: f32 = (s0 + s1) + (s2 + s3);
                s = s * scale;
                // The op's order: the cap is over the scaled score, the mask after
                // it — `mask_score`'s order in `attention.wgsl`.
                if (cap > 0.0) { s = cap * tanh(s / cap); }
                let ki = k0 + kk;
                if (kk >= kn) {
                    s = NEG;
                } else if (causal) {
                    // `mask_score`'s kind-3 order: causality first, so `q_abs - ki` never
                    // underflows, then the window behind the row.
                    if (ki > q_abs) {
                        s = NEG;
                    } else if (q_abs - ki > w) {
                        s = NEG;
                    }
                } else if (w < seq && (ki + w < q_abs || q_abs + w < ki)) {
                    s = NEG;
                }
                s_sh[r * BK + kk] = s;
            }
        }
        workgroupBarrier();

        // ── Rebase the running triple, then accumulate P·V ───────────────────
        //
        // Guarded like the score above: a dead row has no `s_sh` entry of its
        // own, so it reads none and accumulates none.
        if (live) {
            var score: array<f32, BK>;
            var bmax: f32 = NEG;
            // @unroll kk
            { score[%kk%u] = s_sh[r * BK + %kk%u]; bmax = max(bmax, score[%kk%u]); }
            // @end
            let m_new = max(m_run, bmax);
            // `m_run == m_new == NEG` leaves `alpha = exp(0) = 1` and an untouched
            // O; a later in-band block is what rebases it.
            let alpha = exp(m_run - m_new);
            l_run = l_run * alpha;
            // @unroll j
            o4[%j%u] = o4[%j%u] * alpha;
            // @end
            m_run = m_new;
            // @unroll kk
            {
                var p: f32 = 0.0;
                if (score[%kk%u] > NEG) { p = exp(score[%kk%u] - m_run); }
                l_run = l_run + p;
                // @unroll j
                o4[%j%u] = o4[%j%u] + p * vec4<f32>(stage[%kk%u * hd4 + %j%u * C + c]);
                // @end
            }
            // @end
        }
        // The next block's K staging overwrites this tile.
        workgroupBarrier();
        k0 = k0 + BK;
    }

    if (live) {
        // Defined for `l == 0` (an empty sequence): zeros, not the 0/0 NaN.
        let inv = select(0.0, 1.0 / l_run, l_run > 0.0);
        // @unroll j
        { let o = o_base + %j%u * 4u * C; arena[o] = o4[%j%u].x * inv; arena[o + 1u] = o4[%j%u].y * inv; arena[o + 2u] = o4[%j%u].z * inv; arena[o + 3u] = o4[%j%u].w * inv; }
        // @end
    }
}
