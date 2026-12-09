// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
// RLX — fused GGUF packed GEMV (decode m=1) for `Op::DequantMatMul`.
//
// Computes one row of `y = x @ W^T` where `W` is a GGUF-packed weight `[n, k]`
// (row-major blocks) and `x` is `[1, k]`. Both entries dequantize on the fly
// (NO f32 scratch) and mirror `dequant_gguf.wgsl`'s math; only the sink differs
// (accumulate vs store). They differ in how one row's work is arranged:
//
//   * `dequant_gemv_tiled` (Q4_K, Q6_K, Q8_0): one WORKGROUP per `COLS_PER_WG`
//     output columns, and that workgroup's `LANES` threads split each column's
//     contraction instead of one thread walking the whole row. A lane owns one
//     32-element *unit* of the row and reads X as `vec4` (8 vector loads per unit,
//     4 elements each), which is why this arm's X window has to line up with a
//     four-element group, i.e. `x_f32_off` be a multiple of 4; that one X read is
//     then reused for both of the workgroup's columns. A row holds eight of these
//     units per 256-element block, the same count the shape this arm replaced
//     walked (one 32-element sub-block per lane), so the lane occupancy is
//     unchanged at every contraction length.
//
//     What a unit *is* differs per scheme, because their nibble-to-element maps
//     do:
//       - Q8_0: one whole block — its 32 i8 quants and the f16 `d` at their head
//         — so a row holds `k / 32` units rather than the K-quants' eight per
//         256-element block, and this branch counts them itself. Its 34-byte
//         stride puts one of the block's two fields two bytes off a word boundary
//         in every block, so both are fetched from whole words (`read_w` keeps one
//         byte; `read_w16` carries which field and the word count).
//       - Q6_K: the 16-byte half of a quarter's 32-byte `ql` span, read at BOTH
//         of that span's nibble sets — byte `t` of the span holds element `t` of
//         quarter `q` in one nibble and of quarter `q ^ 2` in the other, so the
//         unit's 32 elements are 16 from each and the lane requests each of that
//         half's bytes exactly once — where the earlier shape had two lanes read
//         the same span's two nibble sets separately. That is where this arm's
//         halved packed-weight requests come from.
//       - Q4_K: one 32-element sub-block, i.e. one nibble set of its block's
//         32-byte `qs` group. A Q4_K group's byte `t` holds element `t` and
//         element `32 + t`, so a unit built from half of one at both nibbles
//         would take half of one sub-block and half of its sibling, whose 6-bit
//         mins then cancel against partial sums belonging to different scales:
//         that cover overshoots the one-row parity bar the k=256 cell of
//         `tests/gguf_batch_join.rs` asserts (1e-2). The sub-block cover is kept
//         for this scheme. Its header is one 16-byte read per unit (`read_w16`)
//         instead of the six or seven one-byte loads it replaced: the block is
//         144 bytes, so that read sits 4-aligned and requests the whole header —
//         once per unit, eight times per block, header bytes requested up and
//         loads down.
//
//     Each scheme's block header is read from that scheme's own layout: Q4_K's
//     16-byte header (two f16s then 12 scale/min bytes) as four words parsed with
//     shifts, Q6_K's (an f16 `d` and 16 i8 scales) and Q8_0's (an f16 `d` and its
//     quants) as words whose bytes are picked, with `d`'s value assembled from its
//     two bytes.
//
//     Every 16-byte leg is assembled from whole `array<u32>` words by `read_w16`,
//     whose doc carries the block strides and the word count. The 16-byte leg is
//     the granularity that binding was measured at on this rig; the `token_ms`
//     below is this change's.
//
//     The device work a one-row multiply issues is the row's own
//     `columns x contraction`: at the model widths (1024…6144 columns) the
//     one-thread-per-column shape left only 16…96 workgroups, far below what
//     those widths can occupy.
//
//     What the decode costs now, on the token figure of
//     `mahbot-inference/tests/decode_token_rate.rs` — the whole 28-layer step
//     at its shipped shape mix. Both legs are that harness's binary, which reads no
//     model file, alternating from one directory in one session: `bda1d348` before (a
//     `git worktree add <dir> bda1d348` reproduces it), this tree after — eight rounds,
//     the order reversed every other round, one warm-up per binary discarded. The
//     levels are the medians of the eight rounds per leg — **14.81 ms before, 13.35 ms
//     after** — and the paired statistic is the median of the per-round differences,
//     **−1.46 ms**, or **−9.8 %** as the median of the per-round ratios. The per-form
//     stream rates, paired the same way over six rounds (levels are the medians of the
//     runs' minima, the percentage the median of the per-round ratios): Q6_K's
//     recognition head 118.8 → 133.9 GB/s (+12.6 %), the talker body's Q4_K gate+up
//     98.6 → 108.6 (+9.8 %), every form faster (+0.9 % on the widened Q8_0 to +21.5 %
//     on the predictor's narrow down), and the narrow attention k/v pair 61.6 → 63.2
//     (+4.9 %) inside that form's own 23 % spread, so not a difference. The head is the
//     widest dispatch the token issues (18 992 workgroups against the narrow
//     multiplies' 128), so its level is a per-run best on the one form where dispatch
//     width is not the limit — not a sustained rate, and not a level the narrow forms
//     could reach by the same means.
//
//     Memory: the synthesis-typical row's peak moved 736.8 → 748.0 MiB system and
//     1.99 → 2.06 GiB GPU, its resting pair did not (733.2 → 732.8 MiB, 1.50 GiB
//     either side), and both peaks are inside the record's take-to-take spread — its
//     eleven takes in the pair format read 736.8–836.2 MiB and 1.92–2.30 GiB, total
//     2 722–3 181 MiB against this take's 2 857. Peak columns are sampled maxima that
//     do not discriminate per take, so this is the
//     sampler's movement, not an allocation the shader could add.
//
//     Two mechanisms are in play and this take does not separate them: the f16 scale
//     decode, whose software form runs an `exp2` on the subnormal arm a Q6_K block's
//     `d` almost always takes, and the vectorized spans, whose unpack-and-fma form is
//     what the Q4_K and Q6_K inner loops now cost.
//
//     What still holds the narrow shapes in the old band is the dispatch width, not
//     the decode. An intra-subgroup K-split is not the lever: it makes the
//     already-narrow shapes
//     narrower in the column direction while adding reduction work, and batching
//     several of the token's narrow multiplies into one dispatch is what would move
//     them. Preparing the packed weights for these models' fixed shape mix attacks the
//     other half — a 2-byte-offset leg's word loads become one, and a block's
//     header leaves the per-lane path, at the same byte count, for Q6_K and Q8_0 only
//     (Q4_K's 144-byte stride is already 16-aligned) — and would move only the forms
//     already in the band. It is deferred; its preparation is one pass over the models'
//     1.05 GiB of packed weights, memcpy-bound so of the order of 0.3 s, which lands on
//     the cold row unless cached to a derived file outside the read-only model root.
//
//     The wake path never reaches this arm: it scores the encoder and the tagger at
//     more than one row on the grouped and cooperative routes, so the wake bench is
//     not a gate on this kernel.
//   * `dequant_gemv` (Q1_0): one thread per output column, as before. The 1-bit
//     scheme's blocks are 128 elements with an 8-element sign byte, a different
//     element/byte mapping than either K-quant, so it keeps this shape.
//   * `dequant_gemv_wide` (Q4_K, Q6_K, Q8_0): the same 32-element unit and the
//     same per-scheme decode as `dequant_gemv_tiled` — except a Q4_K row that
//     gives a lane two or more `qs` groups, which hand it one whole group a step
//     (`dq_q4k_group`) — each output column reduced by one whole **subgroup**
//     (128 invocations per workgroup; `WIDE_COLS` columns a workgroup, the figure
//     `gguf_gpu::gemv_wide_cols_per_wg_at` derives) and the lane
//     partials combined by `subgroupAdd`. Below the marker at the end of this
//     file, because a module that mentions a subgroup built-in anywhere is
//     refused by wgpu on a device without `Features::SUBGROUP` — and the two
//     entry points above must still be creatable there.
//
// Lane partials of `dequant_gemv_tiled` are combined by a fixed-order tree per
// column in `red`: deterministic, and no floating-point atomics (absent on some
// adapters).
//
// # The subgroup arm, and why its width is probed
//
// The wide arm reduces each output column inside one subgroup, so the shader has
// to know how wide a subgroup is in order to say how far a lane strides through
// the row — it reads that from its own pipeline's `@builtin(subgroup_size)`, not
// from the host. `AdapterInfo` only buckets the number (`subgroup_min_size`/
// `max_size`; Metal reports 4..64), so the host measures it once per process with
// a probe workgroup (`GGUF_SUBGROUP_PROBE_WGSL` in `kernels/mod.rs`, cached by
// `gguf_gpu::gemv_subgroup_probe`) to admit the arm; a width that does not divide
// 128, a device without `Features::SUBGROUP`, `RLX_WGPU_GEMV_WIDE=0`/`shared`, or a
// Metal GPU that is not Apple silicon — where this reduction is wrong rather than
// slow, and `device::wide_reduction_admitted` refuses it — keeps the shared-memory
// arm above; the fallback is `dequant_gemv_tiled` itself,
// not a third entry point: both arms call the same `dq_*_unit` decode, so what
// differs between them is the reduction alone.
//
// The width also says how many columns a workgroup covers: `WIDE_COLS` below, the
// host's figure spliced in at build, which the walk hands to the subgroups by id.
// Why the figure follows the width, and why it is spliced rather than read from
// `@builtin(subgroup_size)` here, is `gguf_gpu::gemv_wide_cols_per_wg_at`'s doc.
//
// On this machine (Apple M3 Pro, wgpu over Metal, 2026-10-21) the probe reads
// subgroup_size=32 with four subgroups in a 128-invocation workgroup, so a wide
// workgroup covers four output columns with 32 lanes each — half the workgroups
// and twice the lanes per column the tiled arm issues, and one X read per column
// instead of one per two. Measured on this rig in one session, five tiled runs
// against four wide runs interleaved, min GB/s
// (median of the runs' own minima; the per-form spread within a run is 1-30 %, so
// a ±5 % cell is not a difference):
//
// | form (scheme, k, n)                     | tiled | wide  |
// |-----------------------------------------|-------|-------|
// | 8-bit predictor down (Q8_0 1024×1024)   | 40.8  | 45.3  |
// | 8-bit predictor head (Q8_0 1024×2048)   | 57.6  | 61.1  |
// | 8-bit predictor gate+up (Q8_0 1024×6144)| 81.6  | 83.3  |
// | 8-bit predictor block (Q8_0 2048×2048)  | 74.7  | 78.3  |
// | 4-bit predictor block (Q4_K 2048×2048)  | 56.0  | 57.1  |
// | 4-bit FFN gate (Q4_K 2048×6144)         | 71.1  | 70.0  |
// | 6-bit FFN down (Q6_K 6144×2048)         | 71.4  | 73.5  |
// | 6-bit recognition head (Q6_K 2048×151936)| 82.7 | 86.0  |
// | 4-bit predictor, n=8192                 | 74.9  | 72.0  |
// | 4-bit FFN gate, n=49152                 | 83.7  | 80.3  |
// | 8-bit predictor, n=49152                | 96.3  | 100.3 |
//
// So: ahead on every Q8_0 cell the code predictor issues (+2…+11 %, the narrowest
// one most), ahead on the Q6_K cells, level on the Q4_K predictor block and the
// Q4_K FFN gate, and behind at the two Q4_K widths no level of the model issues
// (−4…−5 %). The cells this model runs are the Q8_0 and Q4_K narrow ones, and a
// later paired cell A/B put the whole generation loop 2.3 % faster on this arm
// (20 020.8 against 20 502.1 ms, predictor 38.98 against 40.39 ms a level), so it
// is the default and `RLX_WGPU_GEMV_WIDE=shared` restores the tiled arm. What the
// table does not establish: device time (the figure is wall time around one
// submission and one readback), the cause of the Q4_K wide-n losses, or any
// adapter but the one measured — the width is probed per device precisely because
// this one's 32 is not the next one's.
//
// Binding scheme: each arena window is bound **once** — X at binding 0, the
// weight at binding 2, the output at binding 3. Windowing is what keeps each
// binding under `max_storage_buffer_binding_size` (4 GiB) on multi-GiB models,
// where the whole-arena `as_entire_binding` path does not fit. All three windows
// are declared read_write, including the two the entry points only read: the
// one-row arm can bind them out of one buffer, whose windows are disjoint, and
// the planner keeps the input live until the store. The previous layout bound X
// and the weight twice (a scalar and a `vec4` view of each), so two writable
// bindings shared a range; that only worked on a driver that does not enforce
// WebGPU's rule against it, and a conforming one rejects the bind group.
//
// Block element order is identity (`out_i` == k-offset within the block), so
// `x[k_base + out_i]`.

struct Params {
    k: u32,            // contraction dim (a whole number of the scheme's blocks)
    n: u32,            // output columns (weight rows)
    scheme_id: u32,    // 0 = Q4_K, 2 = Q6_K, 20 = Q8_0, 24 = Q1_0
    x_f32_off: u32,    // f32 index of x[0] within the x binding
    w_byte_off: u32,   // byte offset of weight[0,0] within the weight binding
    out_f32_off: u32,  // f32 index of y[0] within the output window
    // Padding to the 32 bytes a WGSL uniform struct of eight words occupies (its
    // alignment is 16), so the record written and the record read agree.
    _p0: u32,
    _p1: u32,
};

// Every arena window is read_write even where the entry point only reads it:
// the one-row arm can bind X, output and weight out of one buffer, whose windows
// are disjoint (see the file header's binding note). Each window is bound once.
//
// The X window, four elements at a time: the tiled arm reads X for a whole
// 32-element unit with 8 vector loads instead of 32 scalar ones — one
// contiguous span for Q4_K and Q8_0, two 16-element halves 64 elements apart
// for Q6_K (that span's other nibble set, two quarters along) — so `x_f32_off`
// has to be a multiple of 4. The legacy Q1_0 arm reaches the same view
// component-wise (`xarr4[i >> 2u][i & 3u]`), so the gate covers it too. The Rust
// side admits a call only when the window is 16-byte aligned
// (`gemv_one_row_device_ok`) and sends the rest to the host rather than reading
// X shifted.
@group(0) @binding(0) var<storage, read_write>  xarr4: array<vec4<f32>>;
@group(0) @binding(1) var<uniform>              params: Params;
// The packed weight window, one 4-byte word at a time. Each scheme's decode reads
// a block as a few contiguous 16-byte legs — Q4_K's header and its `qs` half,
// Q6_K's `ql`/`qh` halves and its scale row, Q8_0's `d`-plus-quants — through
// `read_w16`, which assembles a leg from whole words (its doc carries the block
// strides and the word count). The header above carries the mechanism behind word
// granularity and points at its measurement.
@group(0) @binding(2) var<storage, read_write>  warr: array<u32>;
@group(0) @binding(3) var<storage, read_write>  outarr: array<f32>;


// The weight window's byte offset, set once at the top of every entry from
// `params.w_byte_off`. The read helpers below index `warr` through it.
var<private> g_w_off: u32;

// The 16 packed-weight bytes at `rel` as four words: the leg's four words when
// `g_w_off + rel` is 4-aligned, and the five words it straddles when it is only
// 2-aligned, assembled by shifts.
//
// Which legs land at two follows from the block strides and a 4-aligned window base
// (the shipped row strides are all multiples of 16, so `g_w_off` is too). A Q8_0 block
// is 34 bytes — a two-byte `d`, then its 32 quants — so block `b` starts at 34b:
// 4-aligned for an even `b`, whose `d` is then word-aligned and whose quants (at +2
// and +18) are two bytes off, and two bytes off for an odd `b`, whose `d` is then
// 2-aligned and whose quants are word-aligned. So a Q8_0 quant leg is five words on an
// even block and four on an odd one, and `d`'s two bytes are inside one word either
// way. A Q6_K block is 210 bytes, so every odd block's legs land at two: four words on
// an even block and five on an odd one. Q4_K's 144 bytes are a multiple of four, so its
// legs never do.
//
// `g_w_off + rel` must be **even**: an odd leg would take the 2-aligned branch below
// and shift every word by 16 bits. Every call site holds it — the block strides are
// even (144, 210, 34) and so is every offset added to them — and so is `g_w_off`,
// which is a row offset minus the storage-aligned base below it. That parity is part
// of the contract, not something the picker repairs.
fn read_w16(rel: u32) -> vec4<u32> {
    let abs = g_w_off + rel;
    let w = abs >> 2u;
    let a = warr[w];
    let b = warr[w + 1u];
    let c = warr[w + 2u];
    let d = warr[w + 3u];
    if ((abs & 3u) == 0u) { return vec4<u32>(a, b, c, d); }
    let e = warr[w + 4u];
    return vec4<u32>((a >> 16u) | (b << 16u), (b >> 16u) | (c << 16u),
                     (c >> 16u) | (d << 16u), (d >> 16u) | (e << 16u));
}

fn read_w(rel: u32) -> u32 {
    let abs = g_w_off + rel;
    return (warr[abs >> 2u] >> ((abs & 3u) * 8u)) & 0xffu;
}

// Byte `i` (0…15) of one `read_w16` leg, sign-extended: Q6_K's block carries its
// 16 i8 scales as exactly that one leg. Q4_K's 12 scale/min bytes never pass
// through here — `dq_q4k_sc_min` parses them out of the header words with shifts.
fn wbyte_i8(v: vec4<u32>, i: u32) -> i32 {
    let b = (v[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
    return select(i32(b), i32(b) - 256, b >= 128u);
}

// A block's f16 scale, and the (scale, min) pair at the head of a Q4_K header.
// The decode below has a second spelling, `DEQUANT_GEMV_GGUF_F16_WGSL` in
// `kernels/mod.rs`: `unpack2x16float`, one instruction per pair, spliced over the
// markers below on an adapter whose shader compiler admits it — the flag, and why it
// is not `Features::SHADER_F16`, are `device::shader_f16_in_f32_supported`'s. The
// software form stays the one every device compiles, this multiply being the decode
// path of every product model.
//
// The hardware form is not bit-equivalent: WGSL lets a target flush an intermediate
// of a Data Unpacking built-in to zero, and the f16 value being unpacked is that
// intermediate, so a flushing target would decode a subnormal `d` as zero — for
// Q6_K, a whole block at zero rather than a rounding — and `unpack2x16float` returns
// a NaN payload as NaN where `dq_f16_bits` maps it to zero (a weight scale is never
// one). Metal does not flush here, and the evidence stops at that adapter: the
// one-row parity cell's drift (`gguf_gemv_wide_arm`, max abs 1.5e-5…7.6e-5 against
// its 1e-2 bar) and the stand's and corpus's `equal=true` digests are both Metal
// readings.
// <<< dq_f16
// One binary16 bit pattern as f32, in software: exact for every finite value,
// subnormals included, and free of any device capability. The normal arm is one
// `ldexp`; the subnormal arm — the one a Q6_K block's `d` takes almost always, its
// scale sitting below f16's smallest normal — is an `exp2`.
fn dq_f16_bits(bits: u32) -> f32 {
    let sign = (bits >> 15u) & 1u;
    let exp = (bits >> 10u) & 0x1Fu;
    let mant = bits & 0x3FFu;
    var v: f32;
    if (exp == 0u) { v = f32(mant) / 1024.0 * exp2(-14.0); }
    else if (exp == 31u) { v = bitcast<f32>(select(0u, 0x7f800000u, mant == 0u)); }
    else { v = (1.0 + f32(mant) / 1024.0) * ldexp(1.0, i32(exp) - 15); }
    return select(v, -v, sign != 0u);
}

fn dq_read_f16_pair(word: u32) -> vec2<f32> {
    return vec2<f32>(dq_f16_bits(word & 0xffffu), dq_f16_bits(word >> 16u));
}

fn dq_read_f16(rel: u32) -> f32 {
    return dq_f16_bits(read_w(rel) | (read_w(rel + 1u) << 8u));
}
// >>> dq_f16

// The (scale, min) pair of one Q4_K sub-block, out of the block header's one 16-byte
// leg. After the two f16s (word `h0`, the block's `d` and
// `dmin`), the 16-byte header's 12 packed scale/min bytes are words `h1`, `h2`,
// `h3`: byte `i` of `h1` is scale `i` in its low six bits plus the top two bits
// of scale `i + 4`, byte `i` of `h2` says the same for min `i`, and byte `i` of
// `h3` is scale `i + 4`'s low nibble with min `i + 4`'s in its high one. So the
// three bytes a sub-block `j >= 4` needs are `h3`'s byte `j - 4` and the `h1`/
// `h2` bytes `j - 4`, which is where the shifts below come from. The leg replaces
// the six or seven one-byte loads this arm made before. The grouped route's
// `q4k_scale_min` (`dequant_gemm_gguf.wgsl`) decodes
// the same bytes and has to stay in step with this.
fn dq_q4k_sc_min(h1: u32, h2: u32, h3: u32, j: u32) -> vec2<u32> {
    if (j < 4u) {
        return vec2<u32>((h1 >> (8u * j)) & 63u, (h2 >> (8u * j)) & 63u);
    }
    let j4 = j - 4u;
    let lo = h3 >> (8u * j4);
    let sc_hi = (h1 >> (8u * j4)) >> 6u;
    let mn_hi = (h2 >> (8u * j4)) >> 6u;
    return vec2<u32>((lo & 0x0Fu) | ((sc_hi & 3u) << 4u),
                     ((lo >> 4u) & 0x0Fu) | ((mn_hi & 3u) << 4u));
}

// The four weights one Q4_K `qs` word carries for a unit's element set, `i`-th
// first, dotted against that set's four X elements: the word and the set's one
// vector load are consumed together. The nibbles come out of `unpack4x8unorm`
// (one mask plus one unpack for four fields) as `nibble / 255`, so the caller
// folds that divisor into the sub-block's scale once (`du`) and the min into one
// vector (`nm`), and the whole span is one `fma` and one `dot` — the same trick,
// and the same numerics, as the grouped Q4_K entry's `q4k_nibbles`
// (`dequant_gemm_gguf.wgsl`). A per-element `d * f32(nibble) - m` costs four
// shifts, four masks, four conversions and eight float ops for the same four
// values.
fn dq_q4k_span(word: u32, sh: u32, xv: vec4<f32>, du: vec4<f32>, nm: vec4<f32>) -> f32 {
    return dot(xv, fma(unpack4x8unorm((word >> sh) & 0x0F0F0F0Fu), du, nm));
}

// `unpack4x8unorm`'s divisor, folded back into a sub-block's `d` once.
const DQ_UNORM: f32 = 255.0;

// The same for one Q6_K element set: `ql`/`qh` word pair, four low bits from
// `ql`, two high bits from `qh`, biased by 32, times that set's scale. The four
// elements' fields sit in the same byte of both words, so each word is masked
// once and the two halves merged into one word before the four are unpacked —
// `unpack4x8unorm` then gives them as `byte / 255` and one `fma` puts the 255 and
// the 32 bias back, so the four weights cost one unpack, one `fma` and one `dot`
// instead of four shifts, four conversions and four subtracts. The `d` and the
// set's scale are one multiply after the dot, as before.
fn dq_q6k_span(qlw: u32, qhw: u32, sh: u32, qbits: u32, xv: vec4<f32>, scl: f32) -> f32 {
    let q = ((qlw >> sh) & 0x0F0F0F0Fu) | (((qhw >> qbits) & 0x03030303u) << 4u);
    let w = fma(unpack4x8unorm(q), vec4<f32>(DQ_UNORM), vec4<f32>(-32.0));
    return dot(xv, w) * scl;
}

// The same for one Q8_0 element set: the four signed quants of the `qs` word at
// `w`, scaled by the block's `d` and multiplied against that set's four X
// elements. The word is biased by 0x80 and read through `unpack4x8unorm` — exact,
// where a signed unpack clamps the lowest quant (-128) at -1.0 — and the unorm
// divisor and the bias fold back out in one `fma`, the trick the grouped Q8_0
// entry's `q8_0_quants` uses (`dequant_gemm_gguf.wgsl`).
fn dq_q8_0_span(word: u32, xv: vec4<f32>, d: f32) -> f32 {
    let q = fma(unpack4x8unorm(word ^ 0x80808080u), vec4<f32>(d * DQ_UNORM),
                vec4<f32>(-128.0 * d));
    return dot(xv, q);
}

// Packed bytes one block of each scheme occupies — what each branch offsets its
// second column's block by: a 256-element block for the K-quants, Q8_0's own
// 32-element one.
const Q4_K_BLK_BYTES: u32 = 144u;
const Q6_K_BLK_BYTES: u32 = 210u;
const Q8_0_BLK_BYTES: u32 = 34u;

// One 32-element unit of one or two output columns' packed rows, decoded and
// dotted against that unit's X elements: `u` is the unit's index within the row
// (each arm strides it by its own width), `nbk` the row's 256-element block
// count, `xb4` X's offset in `vec4` groups, and
// `second` whether the caller's workgroup also serves column `j0 + 1` — the tiled
// arm's two columns and the subgroup arm's ILP entry both do, and their two
// columns' independent weight words are requested together rather than behind a
// per-unit branch; the subgroup arm's one-column entry does not. `x` is the first
// column's share, `y` the second's (zero when `second` is false). Both one-row
// arms call it, and Q4_K's cover below reads the same header through the same
// `dq_q4k_sc_min`, so a scheme's block addressing is one body.
fn dq_q4k_unit(j0: u32, u: u32, nbk: u32, xb4: u32, second: bool) -> vec2<f32> {
    // Sub-block `sb = u % 8` of block `u / 8`: its 32 elements are one nibble set
    // of byte `l` of the block's 32-byte `qs` group `sb / 2` — the low nibble for
    // even `sb`, the high one for odd — one 16-byte read each. The block's header
    // (`d`/`dmin` as two f16s, then 12 scale/min bytes) is its first 16 bytes, so
    // it is one read too; a 144-byte block stride keeps both 4-aligned.
    let off0 = (j0 * nbk + u / 8u) * Q4_K_BLK_BYTES;
    let sb = u % 8u;
    let h = read_w16(off0);
    let dm0 = dq_read_f16_pair(h.x);
    let sm0 = dq_q4k_sc_min(h.y, h.z, h.w, sb);
    let qs0 = off0 + 16u + 32u * (sb / 2u);
    let q0a = read_w16(qs0);
    let q0b = read_w16(qs0 + 16u);
    let e4 = u * 8u;
    let sh = select(0u, 4u, (sb % 2u) == 1u);
    // The sub-block's two constants in the forms the span consumes: `d` with
    // `unpack4x8unorm`'s divisor folded in, and the min negated.
    let du0 = vec4<f32>(dm0.x * f32(sm0.x) * DQ_UNORM);
    let nm0 = vec4<f32>(-dm0.y * f32(sm0.y));
    var du1 = vec4<f32>(0.0);
    var nm1 = vec4<f32>(0.0);
    var q1a = vec4<u32>(0u);
    var q1b = vec4<u32>(0u);
    if (second) {
        let off1 = off0 + nbk * Q4_K_BLK_BYTES;
        let g = read_w16(off1);
        let dm1 = dq_read_f16_pair(g.x);
        let sm1 = dq_q4k_sc_min(g.y, g.z, g.w, sb);
        du1 = vec4<f32>(dm1.x * f32(sm1.x) * DQ_UNORM);
        nm1 = vec4<f32>(-dm1.y * f32(sm1.y));
        let qs1 = off1 + 16u + 32u * (sb / 2u);
        q1a = read_w16(qs1);
        q1b = read_w16(qs1 + 16u);
    }
    var acc0 = 0.0;
    var acc1 = 0.0;
    // The two columns' words are independent legs, so the pair is issued together
    // rather than behind a per-iteration `if`: the branch's own predication would
    // sit between the two requests. The two legs of one `qs` group are walked in
    // order, so the accumulation is the word-at-a-time one.
    if (second) {
        for (var w: u32 = 0u; w < 4u; w = w + 1u) {
            let xv = xarr4[xb4 + e4 + w];
            acc0 = acc0 + dq_q4k_span(q0a[w], sh, xv, du0, nm0);
            acc1 = acc1 + dq_q4k_span(q1a[w], sh, xv, du1, nm1);
        }
        for (var w: u32 = 0u; w < 4u; w = w + 1u) {
            let xv = xarr4[xb4 + e4 + 4u + w];
            acc0 = acc0 + dq_q4k_span(q0b[w], sh, xv, du0, nm0);
            acc1 = acc1 + dq_q4k_span(q1b[w], sh, xv, du1, nm1);
        }
    } else {
        for (var w: u32 = 0u; w < 4u; w = w + 1u) {
            let xv = xarr4[xb4 + e4 + w];
            acc0 = acc0 + dq_q4k_span(q0a[w], sh, xv, du0, nm0);
        }
        for (var w: u32 = 0u; w < 4u; w = w + 1u) {
            let xv = xarr4[xb4 + e4 + 4u + w];
            acc0 = acc0 + dq_q4k_span(q0b[w], sh, xv, du0, nm0);
        }
    }
    return vec2<f32>(acc0, acc1);
}

// One whole Q4_K `qs` group — 64 elements, i.e. two adjacent sub-blocks — of one or
// two output columns' packed rows. `g` indexes the row's groups (`nbk * 4` of them),
// so the group's block is `g / 4` and its place among that block's four groups
// `gi = g % 4`. Byte `t` of a group holds element `t` of sub-block `2 * gi` in its
// low nibble and element `32 + t` of sub-block `2 * gi + 1` in its high one, each
// with its own scale/min pair out of the block's single header — so this form reads
// that header leg and the group's two `qs` legs once for both sub-blocks, where two
// `dq_q4k_unit` calls read the header twice and both legs twice. The even
// sub-block's 32 elements are X `vec4` groups `[16 g, 16 g + 8)` and the odd one's
// the eight after them, the same split that unit pair `2 g` and `2 g + 1` walks.
// One accumulator pair per column, summed at the end into `dq_q4k_unit`'s contract:
// `x` column `j0`, `y` column `j0 + 1`, zero when `second` is false.
fn dq_q4k_group(j0: u32, g: u32, nbk: u32, xb4: u32, second: bool) -> vec2<f32> {
    let off0 = (j0 * nbk + g / 4u) * Q4_K_BLK_BYTES;
    let gi = g % 4u;
    let h = read_w16(off0);
    let dm0 = dq_read_f16_pair(h.x);
    let sm0 = dq_q4k_sc_min(h.y, h.z, h.w, 2u * gi);
    let sm1 = dq_q4k_sc_min(h.y, h.z, h.w, 2u * gi + 1u);
    let qs0 = off0 + 16u + 32u * gi;
    let q0a = read_w16(qs0);
    let q0b = read_w16(qs0 + 16u);
    let e4 = 16u * g;
    // Both sub-blocks' constants, in the forms the span consumes (see
    // `dq_q4k_unit`).
    let du0 = vec4<f32>(dm0.x * f32(sm0.x) * DQ_UNORM);
    let nm0 = vec4<f32>(-dm0.y * f32(sm0.y));
    let du0o = vec4<f32>(dm0.x * f32(sm1.x) * DQ_UNORM);
    let nm0o = vec4<f32>(-dm0.y * f32(sm1.y));
    var du1 = vec4<f32>(0.0);
    var nm1 = vec4<f32>(0.0);
    var du1o = vec4<f32>(0.0);
    var nm1o = vec4<f32>(0.0);
    var q1a = vec4<u32>(0u);
    var q1b = vec4<u32>(0u);
    if (second) {
        let off1 = off0 + nbk * Q4_K_BLK_BYTES;
        let h1 = read_w16(off1);
        let dm1 = dq_read_f16_pair(h1.x);
        let sm10 = dq_q4k_sc_min(h1.y, h1.z, h1.w, 2u * gi);
        let sm11 = dq_q4k_sc_min(h1.y, h1.z, h1.w, 2u * gi + 1u);
        du1 = vec4<f32>(dm1.x * f32(sm10.x) * DQ_UNORM);
        nm1 = vec4<f32>(-dm1.y * f32(sm10.y));
        du1o = vec4<f32>(dm1.x * f32(sm11.x) * DQ_UNORM);
        nm1o = vec4<f32>(-dm1.y * f32(sm11.y));
        let qs1 = off1 + 16u + 32u * gi;
        q1a = read_w16(qs1);
        q1b = read_w16(qs1 + 16u);
    }
    var acc0 = 0.0;   // column `j0`, sub-block `2 * gi`
    var acc0o = 0.0;  // column `j0`, sub-block `2 * gi + 1`
    var acc1 = 0.0;
    var acc1o = 0.0;
    // The two sub-blocks' X groups are eight apart, so one weight word's nibble pair
    // is dotted against two different vector loads; both columns share them, and the
    // pair of columns' words are independent legs issued together as in
    // `dq_q4k_unit`.
    if (second) {
        for (var w: u32 = 0u; w < 4u; w = w + 1u) {
            let xe = xarr4[xb4 + e4 + w];
            let xo = xarr4[xb4 + e4 + 8u + w];
            acc0 = acc0 + dq_q4k_span(q0a[w], 0u, xe, du0, nm0);
            acc0o = acc0o + dq_q4k_span(q0a[w], 4u, xo, du0o, nm0o);
            acc1 = acc1 + dq_q4k_span(q1a[w], 0u, xe, du1, nm1);
            acc1o = acc1o + dq_q4k_span(q1a[w], 4u, xo, du1o, nm1o);
        }
        for (var w: u32 = 0u; w < 4u; w = w + 1u) {
            let xe = xarr4[xb4 + e4 + 4u + w];
            let xo = xarr4[xb4 + e4 + 12u + w];
            acc0 = acc0 + dq_q4k_span(q0b[w], 0u, xe, du0, nm0);
            acc0o = acc0o + dq_q4k_span(q0b[w], 4u, xo, du0o, nm0o);
            acc1 = acc1 + dq_q4k_span(q1b[w], 0u, xe, du1, nm1);
            acc1o = acc1o + dq_q4k_span(q1b[w], 4u, xo, du1o, nm1o);
        }
    } else {
        for (var w: u32 = 0u; w < 4u; w = w + 1u) {
            let xe = xarr4[xb4 + e4 + w];
            let xo = xarr4[xb4 + e4 + 8u + w];
            acc0 = acc0 + dq_q4k_span(q0a[w], 0u, xe, du0, nm0);
            acc0o = acc0o + dq_q4k_span(q0a[w], 4u, xo, du0o, nm0o);
        }
        for (var w: u32 = 0u; w < 4u; w = w + 1u) {
            let xe = xarr4[xb4 + e4 + 4u + w];
            let xo = xarr4[xb4 + e4 + 12u + w];
            acc0 = acc0 + dq_q4k_span(q0b[w], 0u, xe, du0, nm0);
            acc0o = acc0o + dq_q4k_span(q0b[w], 4u, xo, du0o, nm0o);
        }
    }
    return vec2<f32>(acc0 + acc0o, acc1 + acc1o);
}

// One column's whole Q4_K row, walked a whole `qs` group a step where the row
// gives a lane two or more of them — `dq_q4k_group` then reads the block's header
// leg and the group's two `qs` legs once for 64 elements, where two sub-block
// steps read them twice — and a sub-block a step below that, where a group a lane
// would already read the same bytes and splitting it over two steps keeps twice as
// much of the row in flight. The row's group count is uniform across the subgroup,
// so the choice is one body for both entries of the arm.
fn dq_q4k_cover(j0: u32, sid: u32, sg: u32, nbk: u32, xb4: u32, second: bool) -> vec2<f32> {
    let ng = nbk * 4u;
    var acc = vec2<f32>(0.0);
    if (ng >= 2u * sg) {
        for (var g = sid; g < ng; g = g + sg) {
            acc = acc + dq_q4k_group(j0, g, nbk, xb4, second);
        }
    } else {
        for (var u = sid; u < nbk * 8u; u = u + sg) {
            acc = acc + dq_q4k_unit(j0, u, nbk, xb4, second);
        }
    }
    return acc;
}

// The same for Q6_K: unit `u` is the 16-byte half `rh` of a quarter's `ql` span,
// within half `h`. Bytes `[16 rh, 16 rh + 16)` of it carry element `16 rh + j` of
// quarter `q` in one nibble and of quarter `q ^ 2` in the other, and both sets'
// two-bit fields live in the same four `qh` words; `rh` also picks which of a
// quarter's two scales covers those 16 elements. The unit's 32 elements are 16
// from each set, and each of that half's bytes is requested once. Both columns
// share the unit's X reads, so the second column costs its weights and nothing of
// the activation.
fn dq_q6k_unit(j0: u32, u: u32, nbk: u32, xb4: u32, second: bool) -> vec2<f32> {
    let b = u / 8u;
    let ub = u % 8u;              // unit within the block
    let h = ub / 4u;              // its 128-element half
    let q = ub % 4u;              // its quarter of that half
    let rh = q / 2u;              // its 16-byte half of that quarter
    let q2 = q ^ 2u;
    let off0 = (j0 * nbk + b) * Q6_K_BLK_BYTES;
    let qlb0 = off0 + h * 64u + (q % 2u) * 32u + 16u * rh;
    let qhb0 = off0 + 128u + h * 32u + 16u * rh;
    // The block's 16 i8 scales are one 16-byte leg, and the f16 `d` after it the
    // two bytes after that leg. The scales leg never leaves the block — it spans
    // 192–207, and a 2-aligned block's fetch stops at 209, the block's last byte — but
    // `d` is two bytes, each taken out of a whole word (`read_w` fetches four and
    // keeps one), so on a 4-aligned block the higher byte's word spans 208–211: two
    // bytes past the block, still inside the row except at its last block, which is
    // the reach the Rust side's 16-byte weight window covers (`gemv_weight_window`).
    let sc0 = read_w16(off0 + 192u);
    let d0 = dq_read_f16(off0 + 208u);
    let slo0 = d0 * f32(wbyte_i8(sc0, h * 8u + 2u * q + rh));
    let shi0 = d0 * f32(wbyte_i8(sc0, h * 8u + 2u * q2 + rh));
    let shlo = select(0u, 4u, q >= 2u);
    let shhi = select(0u, 4u, q2 >= 2u);
    let e4 = b * 64u + h * 32u + 4u * rh;
    let xlo4 = e4 + 8u * q;
    let xhi4 = e4 + 8u * q2;
    let ql0 = read_w16(qlb0);
    let qh0 = read_w16(qhb0);
    var slo1 = 0.0;
    var shi1 = 0.0;
    var ql1 = vec4<u32>(0u);
    var qh1 = vec4<u32>(0u);
    if (second) {
        let off1 = off0 + nbk * Q6_K_BLK_BYTES;
        let sc1 = read_w16(off1 + 192u);
        let d1 = dq_read_f16(off1 + 208u);
        ql1 = read_w16(off1 + h * 64u + (q % 2u) * 32u + 16u * rh);
        qh1 = read_w16(off1 + 128u + h * 32u + 16u * rh);
        slo1 = d1 * f32(wbyte_i8(sc1, h * 8u + 2u * q + rh));
        shi1 = d1 * f32(wbyte_i8(sc1, h * 8u + 2u * q2 + rh));
    }
    var acc0 = 0.0;
    var acc1 = 0.0;
    for (var w: u32 = 0u; w < 4u; w = w + 1u) {
        let xlo = xarr4[xb4 + xlo4 + w];
        let xhi = xarr4[xb4 + xhi4 + w];
        acc0 = acc0 + dq_q6k_span(ql0[w], qh0[w], shlo, 2u * q, xlo, slo0)
                    + dq_q6k_span(ql0[w], qh0[w], shhi, 2u * q2, xhi, shi0);
        if (second) {
            acc1 = acc1 + dq_q6k_span(ql1[w], qh1[w], shlo, 2u * q, xlo, slo1)
                        + dq_q6k_span(ql1[w], qh1[w], shhi, 2u * q2, xhi, shi1);
        }
    }
    return vec2<f32>(acc0, acc1);
}

// The same for Q8_0, whose unit IS its block: the f16 `d` at the block's head and
// its 32 i8 quants, so the row holds `q8blk = k / 32` units and the caller counts
// them itself rather than through the K-quants' `nbk * 8`. Its 34-byte stride is not
// a multiple of four, so a quant leg straddles a word boundary on every other block
// (`read_w16` derives which, and the word count), and reaches at most two bytes past
// the block's own 34 — the reach `gemv_weight_window`'s cut covers.
fn dq_q8_0_unit(j0: u32, u: u32, q8blk: u32, xb4: u32, second: bool) -> vec2<f32> {
    let off0 = (j0 * q8blk + u) * Q8_0_BLK_BYTES;
    let d0 = dq_read_f16(off0);
    // The 32 quants are the two 16-byte legs after `d`, wherever the 34-byte stride
    // puts them.
    let q0a = read_w16(off0 + 2u);
    let q0b = read_w16(off0 + 18u);
    let e4 = u * 8u;
    var d1 = 0.0;
    var q1a = vec4<u32>(0u);
    var q1b = vec4<u32>(0u);
    if (second) {
        let off1 = off0 + q8blk * Q8_0_BLK_BYTES;
        d1 = dq_read_f16(off1);
        q1a = read_w16(off1 + 2u);
        q1b = read_w16(off1 + 18u);
    }
    var acc0 = 0.0;
    var acc1 = 0.0;
    for (var w: u32 = 0u; w < 4u; w = w + 1u) {
        let xv = xarr4[xb4 + e4 + w];
        acc0 = acc0 + dq_q8_0_span(q0a[w], xv, d0);
        if (second) {
            acc1 = acc1 + dq_q8_0_span(q1a[w], xv, d1);
        }
    }
    for (var w: u32 = 0u; w < 4u; w = w + 1u) {
        let xv = xarr4[xb4 + e4 + 4u + w];
        acc0 = acc0 + dq_q8_0_span(q0b[w], xv, d0);
        if (second) {
            acc1 = acc1 + dq_q8_0_span(q1b[w], xv, d1);
        }
    }
    return vec2<f32>(acc0, acc1);
}

// Threads one workgroup of `dequant_gemv_tiled` runs: its `@workgroup_size`, and
// the stride between one output column's reduction slots in `red` and the next
// column's. The Rust side's `GEMV_TILED_THREADS`. A lane advances through its
// column's units by `LANES`, so this is also the serial depth one lane walks: a
// row holds `nu = k / 32` units, so `LANES` threads take `nu / LANES` units each,
// and that depth is the concurrency the arm's shape decides.
const LANES: u32 = 32u;
// Output columns one workgroup of that entry covers — the Rust side's
// `GEMV_TILED_COLS_PER_WG`, which sizes the dispatch and the shape it records,
// and the count of slot sets in `red`.
const COLS_PER_WG: u32 = 2u;
// Such a workgroup's reduction storage: one f32 per lane per output column it
// covers, `LANES * COLS_PER_WG * 4` = 256 B — inside the 16 KiB workgroup-storage
// floor every WebGPU backend honours, at or under 256 invocations per workgroup,
// no optional device feature (no floating-point atomics, no subgroup operation,
// no assumption about subgroup width): portable shading rather than an
// adapter-specific shape. All three of these numbers are tied to the Rust
// constants by `gguf_gpu::tests::tiled_gemv_geometry_matches_the_shader`.
var<workgroup> red: array<f32, LANES * COLS_PER_WG>;

@compute @workgroup_size(64)
fn dequant_gemv(@builtin(global_invocation_id) gid: vec3<u32>) {
    g_w_off = params.w_byte_off;
    let j = gid.x;
    if (j >= params.n) { return; }
    let xb = params.x_f32_off;
    var acc = 0.0;

    // The scheme test stays an explicit branch (rather than being folded into
    // this being the Q1_0-only entry) so `gguf_kernel_scheme_coverage.rs` can
    // tie it to the schemes routed here: a scheme reaching this entry without a
    // branch reads back as zeros, which is visible, where a folded body would
    // decode it as something else.
    if (params.scheme_id == 24u) {
        // Q1_0 (prism-ml Bonsai-27B): 18 bytes / 128 elems. f16 scale `d` + 16
        // sign bytes, LSB-first, bit1 -> +d, bit0 -> -d. Reads packed weight
        // directly (no f32 scratch). k is a multiple of 128.
        let nbk = params.k / 128u;
        for (var b: u32 = 0u; b < nbk; b = b + 1u) {
            let off = (j * nbk + b) * 18u;
            let d = dq_read_f16(off);
            let nd = -d;
            let ko = b * 128u;
            for (var byte: u32 = 0u; byte < 16u; byte = byte + 1u) {
                let bits = read_w(off + 2u + byte);
                for (var bit: u32 = 0u; bit < 8u; bit = bit + 1u) {
                    let w = select(nd, d, ((bits >> bit) & 1u) != 0u);
                    let i = ko + byte * 8u + bit;
                    acc = acc + xarr4[(xb + i) >> 2u][(xb + i) & 3u] * w;
                }
            }
        }
    }

    outarr[params.out_f32_off + j] = acc;
}

// One workgroup per `COLS_PER_WG` output columns; its `LANES` threads split each
// column's contraction. A lane owns one 32-element **unit** of the row and reads X
// as eight `vec4<f32>` loads; both of the workgroup's columns are then given their
// weights' worth of work out of that one X read, so the X side is shared rather
// than re-requested per column. The row holds eight units per 256-element block
// under either shape, so the lane occupancy is unchanged at every contraction
// length. What a unit is differs per scheme — see the file header; Q6_K's is the
// one that also halves the packed-weight requests.
@compute @workgroup_size(LANES)
fn dequant_gemv_tiled(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    g_w_off = params.w_byte_off;
    let j0 = wid.x * COLS_PER_WG;
    if (j0 >= params.n) { return; }
    let second = (j0 + 1u) < params.n;
    // The two K-quants' blocks hold 256 elements — eight of this arm's 32-element
    // units — so only their packed size differs. Q8_0's own block IS that unit,
    // so its branch counts the row's blocks itself.
    let nbk = params.k / 256u;        // blocks per weight row
    // Units per weight row: eight per block, over the row's own block count, so the
    // bound stays inside the row's packed bytes — a `k` that is not a whole number
    // of blocks drops its tail, as `nbk` already floors it, instead of reading
    // block `nbk`, the next column's bytes.
    let nu = nbk * 8u;
    let lane = lid.x;
    let xb4 = params.x_f32_off / 4u;  // X as vec4 groups (see `xarr4`)
    // Every scheme reads its packed blocks in 16-byte legs (`read_w16`): Q4_K's
    // 144-byte stride keeps them 4-aligned, and Q6_K's 210 and Q8_0's 34 put a leg
    // two bytes off a word boundary on every other block (`read_w16`'s doc derives it).
    var acc0 = 0.0;
    var acc1 = 0.0;

    if (params.scheme_id == 0u) {
        // Q4_K (144 bytes / 256 elems): one 32-element sub-block per unit, the
        // shared decode in `dq_q4k_unit`.
        for (var u = lane; u < nu; u = u + LANES) {
            let a = dq_q4k_unit(j0, u, nbk, xb4, second);
            acc0 = acc0 + a.x;
            acc1 = acc1 + a.y;
        }
    } else if (params.scheme_id == 2u) {
        // Q6_K (210 bytes / 256 elems): the 16-byte half of a quarter's `ql` span,
        // read at both of that span's nibble sets, both columns off one X read.
        for (var u = lane; u < nu; u = u + LANES) {
            let a = dq_q6k_unit(j0, u, nbk, xb4, second);
            acc0 = acc0 + a.x;
            acc1 = acc1 + a.y;
        }
    } else if (params.scheme_id == 20u) {
        // Q8_0 (34 bytes / 32 elems): unit `u` IS block `u`, so this branch counts
        // the row's own blocks rather than the K-quants' `nu` (which holds the
        // tail of a `k` that is not a whole number of 256-element blocks). The
        // Rust side admits this scheme's single row only over whole blocks, so
        // that tail is never served here.
        let q8blk = params.k / 32u;
        for (var u = lane; u < q8blk; u = u + LANES) {
            let a = dq_q8_0_unit(j0, u, q8blk, xb4, second);
            acc0 = acc0 + a.x;
            acc1 = acc1 + a.y;
        }
    }
    // Fixed-order tree over the lane partials, one tree per column: the same
    // order on every lane and every run, so the sum is deterministic and needs
    // no f32 atomics. Column `c`'s slots are `c * LANES ..`, so the second tree's
    // every step moves by one `LANES`-wide block. Written as a halving loop from
    // `LANES / 2`: at `LANES == 32` it takes exactly the five steps this arm
    // hand-wrote (16, 8, 4, 2, 1), so widening the workgroup does not change the
    // order the width that was taken measures.
    red[lane] = acc0;
    red[LANES + lane] = acc1;
    var step = LANES / 2u;
    loop {
        if (step == 0u) { break; }
        workgroupBarrier();
        if (lane < step) {
            red[lane] = red[lane] + red[lane + step];
            red[LANES + lane] = red[LANES + lane] + red[LANES + lane + step];
        }
        step = step / 2u;
    }
    workgroupBarrier();
    if (lane == 0u) {
        outarr[params.out_f32_off + j0] = red[0u];
        // The width edge: an odd (or one-column) chunk has no second column to
        // store, and its `acc1` is zero because its body never ran.
        if (second) { outarr[params.out_f32_off + j0 + 1u] = red[LANES]; }
    }
}

// >>> dequant_gemv_wide: subgroup-reduction arm (module split here)

// Everything below this line is the subgroup arm, and `DEQUANT_GEMV_GGUF_WGSL`
// in `kernels/mod.rs` stops at this line: the two entry points above are created
// on every device, and wgpu refuses a shader module that names a subgroup
// built-in on a device without `Features::SUBGROUP`. The wide module is this
// whole file, built only after `gguf_gpu::gemv_subgroup_probe` has returned a
// width on a device that carries the feature.
//
// # What this arm is
//
// Each output column is reduced by one whole subgroup. `@workgroup_size` is 128
// (the Rust side's `GEMV_WIDE_THREADS`) and a workgroup covers `WIDE_COLS`
// columns, the host's figure for the device spliced over it at build, handing them
// to its subgroups by id and taking the ones its id does not reach in further
// steps. Every lane of a column's subgroup walks that column's 32-element units by
// `sg` instead of by `LANES`. The per-scheme decode is the tiled arm's:
// `dq_q6k_unit` / `dq_q8_0_unit` above, called with this arm's lane stride, so
// the accumulated products are the same numbers in the same per-lane order; only
// the final combination differs (a `subgroupAdd` tree instead of `red`'s fixed
// five-step tree). Q4_K walks `dq_q4k_cover` — a whole `qs` group, its header and
// both `qs` legs read once — where the row gives a lane two or more groups, and
// `dq_q4k_unit`'s sub-block cover where it does not, so its per-lane accumulation
// order is whichever cover ran. `tests/gguf_gemv_wide_arm.rs` is the cell that
// bounds that difference against the CPU reference.
//
// # What it is not
//
// There is no shared-memory fallback *entry point* here: the fallback is
// `dequant_gemv_tiled` above, reached by the same route when the probe declines
// or the knob says `0`/`shared`, and the two arms share the decode, so this is
// one reduction against another and not a second kernel body.
//
// Threads one workgroup of `dequant_gemv_wide` runs — this entry's
// `@workgroup_size` and the Rust side's `GEMV_WIDE_THREADS`.
// `gguf_gpu::tests::one_row_sources_match_the_shader_geometry_and_capabilities`
// ties the two spellings together.
const WIDE_THREADS: u32 = 128u;

// Output columns one workgroup of either entry covers — the bound of the walk
// that hands them out, and the number the host sizes the dispatch grid from.
// The literal below is a placeholder: the host splices its own figure over this
// block at build (`kernels::dequant_gemv_gguf_wide_wgsl`), so the walk and the
// grid are one number. Why the shader does not compute the figure from its own
// `@builtin(subgroup_size)`, and what the figure is, is
// `gguf_gpu::gemv_wide_cols_per_wg_at`'s doc.
// <<< wide_cols
const WIDE_COLS: u32 = 4u;
// >>> wide_cols

// One whole subgroup reduces each output column. A lane's index within its
// column's subgroup is `subgroup_invocation_id`, and a column is the workgroup's
// base plus one the walk below gives it — both guaranteed builtins with a
// defined relation to the subgroup, where `local_invocation_id / sg` is only what
// they happen to equal.
@compute @workgroup_size(WIDE_THREADS)
fn dequant_gemv_wide(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(subgroup_size) sg: u32,
    @builtin(subgroup_id) sgid: u32,
    @builtin(subgroup_invocation_id) sid: u32,
) {
    g_w_off = params.w_byte_off;
    // The workgroup's columns, by subgroup stride: its subgroup count, rounded up
    // so that a width which does not divide `WIDE_THREADS` still gives each
    // `subgroup_id` its own columns instead of aliasing a lower id's. `max(1u)` is
    // the loop's termination — a stride of zero would never advance — and the
    // bound is the host's figure above.
    let nsub = max((WIDE_THREADS + sg - 1u) / sg, 1u);
    let nbk = params.k / 256u;        // K-quant blocks per weight row
    let nu = nbk * 8u;                // 32-element units per K-quant row
    let xb4 = params.x_f32_off / 4u;  // X as vec4 groups (see `xarr4`)
    for (var c = sgid; c < WIDE_COLS; c = c + nsub) {
        let j = wid.x * WIDE_COLS + c;
        // A whole subgroup shares `j`, so the tail column leaves the walk with
        // every lane of its subgroup inactive — no lane reaches `subgroupAdd`
        // alone.
        if (j >= params.n) { break; }
        var acc = 0.0;

        // Q4_K's 144-byte stride keeps its legs 4-aligned; Q6_K (210 B) and Q8_0
        // (34 B) straddle words, which `read_w16` assembles, as in the tiled arm.
        if (params.scheme_id == 0u) {
            acc = acc + dq_q4k_cover(j, sid, sg, nbk, xb4, false).x;
        } else if (params.scheme_id == 2u) {
            for (var u = sid; u < nu; u = u + sg) {
                acc = acc + dq_q6k_unit(j, u, nbk, xb4, false).x;
            }
        } else if (params.scheme_id == 20u) {
            let q8blk = params.k / 32u;
            for (var u = sid; u < q8blk; u = u + sg) {
                acc = acc + dq_q8_0_unit(j, u, q8blk, xb4, false).x;
            }
        }

        // The reduction: a subgroup tree, stored by the subgroup's first
        // invocation. No `workgroupBarrier` and no workgroup storage — the lanes
        // of a column are its own subgroup, so the tree never leaves it. The
        // order is the hardware's, not the tiled arm's fixed five steps;
        // `tests/gguf_gemv_wide_arm.rs` bounds that difference against the CPU
        // reference instead of asserting identity.
        let total = subgroupAdd(acc);
        if (sid == 0u) { outarr[params.out_f32_off + j] = total; }
    }
}

// Columns per subgroup in `dequant_gemv_wide_ilp` — the host's `GEMV_WIDE_ILP`
// sizes its grid from the same number, and
// `gguf_gpu::tests::one_row_sources_match_the_shader_geometry_and_capabilities`
// ties the spellings.
const WIDE_ILP: u32 = 2u;

// The one-column-per-subgroup entry above leaves each lane one or two loads of
// a row in flight (`k = 1024` at Q8_0 is one 34-byte block per lane), so its
// rate is memory latency, not bandwidth: 39 GB/s against a 130 GB/s probe.
// Here one subgroup takes `WIDE_ILP` contiguous columns with an independent
// accumulator per column, the pair sharing its X read through the decode's
// `second` argument — two columns' weight legs outstanding at once, and
// `WIDE_COLS * WIDE_ILP` columns a workgroup. Why the width is two and what it
// measured is `gguf_gpu::GEMV_WIDE_ILP`'s and the route record's.
//
// The host dispatches this entry only for a chunk whose column count is a whole
// number of `WIDE_COLS * WIDE_ILP`; every other chunk keeps the entry above. The
// walk is that entry's — `WIDE_COLS` groups of `WIDE_ILP` columns, handed to the
// subgroups by id — and the guard inside the walk only bounds the chunk's own end.
@compute @workgroup_size(WIDE_THREADS)
fn dequant_gemv_wide_ilp(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(subgroup_size) sg: u32,
    @builtin(subgroup_id) sgid: u32,
    @builtin(subgroup_invocation_id) sid: u32,
) {
    g_w_off = params.w_byte_off;
    let nsub = max((WIDE_THREADS + sg - 1u) / sg, 1u);  // the entry above's stride
    let nbk = params.k / 256u;
    let nu = nbk * 8u;
    let xb4 = params.x_f32_off / 4u;
    for (var c = sgid; c < WIDE_COLS; c = c + nsub) {
        let j = wid.x * (WIDE_COLS * WIDE_ILP) + c * WIDE_ILP;
        // A whole subgroup shares `j` and stores all `WIDE_ILP` columns, so a
        // group that starts past the chunk leaves the walk with every lane
        // inactive — no lane reaches `subgroupAdd` alone.
        if (j + WIDE_ILP > params.n) { break; }
        var acc = vec2<f32>(0.0);

        if (params.scheme_id == 0u) {
            acc = acc + dq_q4k_cover(j, sid, sg, nbk, xb4, true);
        } else if (params.scheme_id == 2u) {
            for (var u = sid; u < nu; u = u + sg) {
                acc = acc + dq_q6k_unit(j, u, nbk, xb4, true);
            }
        } else if (params.scheme_id == 20u) {
            let q8blk = params.k / 32u;
            for (var u = sid; u < q8blk; u = u + sg) {
                acc = acc + dq_q8_0_unit(j, u, q8blk, xb4, true);
            }
        }

        let total = subgroupAdd(acc);
        if (sid == 0u) {
            outarr[params.out_f32_off + j] = total.x;
            outarr[params.out_f32_off + j + 1u] = total.y;
        }
    }
}
