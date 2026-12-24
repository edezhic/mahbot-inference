// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// PLAN L2 — interpreted N-ary element-wise chain kernel.
//
// One thread per output element. Each thread walks the chain encoding
// (compile-time fixed-size array, runtime length via num_steps) and
// computes intermediate values into a private scratch register array.
// The final step's result is written to dst.
//
// Encoding (4 u32s per step):
//   chain[k*4 + 0] = op_kind  (0=Activation, 1=Cast, 2=Binary)
//   chain[k*4 + 1] = op_sub   (discriminant of the inner op variant)
//   chain[k*4 + 2] = lhs_enc  (bit 31 = src kind: 0=Input, 1=Step;
//                              bits 0..30 = index)
//   chain[k*4 + 3] = rhs_enc  (same; ignored for unary ops)
//
// Per-input data is read from `arena[input_offs[idx] + i]`.
// Output is written at `arena[dst_off + i]`.

const MAX_STEPS: u32 = 32u;
const MAX_INPUTS: u32 = 16u;

struct Params {
    len: u32,
    num_inputs: u32,
    num_steps: u32,
    dst_off: u32,
    input_offs: array<u32, MAX_INPUTS>,
    chain: array<u32, 128>,   // MAX_STEPS * 4
    scalar_input_mask: u32,
    input_modulus: array<u32, MAX_INPUTS>,
};

fn region_resolve_row(gid: u32, kind: u32, idx: u32) -> u32 {
    if (kind != 0u) { return 0u; }
    if ((params.scalar_input_mask & (1u << idx)) != 0u) { return 0u; }
    if (params.input_modulus[idx] != 0u) { return gid % params.input_modulus[idx]; }
    return gid;
}

@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
// Storage buffer (read-only) instead of uniform: WGSL uniform-storage
// requires 16-byte stride for array elements, which doesn't fit our
// `array<u32, N>` packed layout. Storage allows any stride.
@group(0) @binding(1) var<storage, read>        params: Params;

fn resolve_operand(
    enc: u32,
    i: u32,
    scratch: ptr<function, array<f32, 32>>,
) -> f32 {
    let kind = enc >> 31u;
    let idx  = enc & 0x7FFFFFFFu;
    if (kind == 0u) {
        let off = params.input_offs[idx];
        let row = region_resolve_row(i, kind, idx);
        return arena[off + row];
    } else {
        return (*scratch)[idx];
    }
}

// `sub` is `mahbot_rlx_ir::activation_sub(act)`. The step runs the shared rlxsl
// manifest math (`rlx_activation_apply`, generated under
// `OpcodeScheme::Region` and prepended by build.rs). The hand-written switch
// that stood here covered 17 of the 18 region-fusable activations: `Round`
// (12) and `Recip` (17) fell through to `return x`, and `Sqrt`/`Rsqrt` were the
// uncorrected WGSL forms.
fn apply_activation(sub: u32, x: f32) -> f32 {
    return rlx_activation_apply(sub, x);
}

// `sub` is the `BinaryOp` opcode (`mahbot_rlx_ir::binary_sub`), so the step runs the
// standalone kernel's math: `rlx_binary_apply` is @generated from the rlxsl
// manifest and prepended by build.rs. A hand-written copy here had drifted —
// approximate `/`, and bare `pow`, which WGSL leaves undefined for a negative
// base.
fn apply_binary(sub: u32, a: f32, b: f32) -> f32 {
    return rlx_binary_apply(sub, a, b);
}

// Fused `ChainStep::Cast` on the f32-uniform arena. `sub` is the target-class
// code injected by wgpu's `cast_region_sub`: 0=identity (float target), 1=Bool,
// 2..=7 = int targets. Int casts truncate toward zero and SATURATE to the
// destination range (matches mahbot-rlx-cpu `x as iN`); NaN → 0.
fn apply_cast(sub: u32, x: f32) -> f32 {
    if (sub == 0u) { return x; }                             // → float: identity
    if (sub == 1u) { return select(0.0f, 1.0f, x != 0.0f); } // → Bool
    var lo: f32 = 0.0f;
    var hi: f32 = 0.0f;
    if (sub == 2u) { lo = -128.0f; hi = 127.0f; }                       // I8
    else if (sub == 3u) { lo = -32768.0f; hi = 32767.0f; }             // I16
    else if (sub == 4u) { lo = -2147483648.0f; hi = 2147483647.0f; }   // I32
    else if (sub == 5u) { lo = -9223372036854775808.0f; hi = 9223372036854775807.0f; } // I64
    else if (sub == 6u) { lo = 0.0f; hi = 255.0f; }                    // U8
    else if (sub == 7u) { lo = 0.0f; hi = 4294967295.0f; }             // U32
    else { return x; }
    let t = clamp(trunc(x), lo, hi);
    return select(t, 0.0f, x != x); // NaN → 0
}

fn run_region(i: u32) {
    var scratch: array<f32, 32>;
    var last_idx: u32 = 0u;
    for (var k: u32 = 0u; k < params.num_steps; k = k + 1u) {
        let base = k * 4u;
        let op_kind = params.chain[base + 0u];
        let op_sub  = params.chain[base + 1u];
        let lhs_enc = params.chain[base + 2u];
        let rhs_enc = params.chain[base + 3u];

        let lhs = resolve_operand(lhs_enc, i, &scratch);
        var result: f32;
        if (op_kind == 0u) {
            result = apply_activation(op_sub, lhs);
        } else if (op_kind == 1u) {
            // Cast. op_sub carries the target-class code (cast_region_sub).
            result = apply_cast(op_sub, lhs);
        } else {
            let rhs = resolve_operand(rhs_enc, i, &scratch);
            result = apply_binary(op_sub, lhs, rhs);
        }
        scratch[k] = result;
        last_idx = k;
    }
    arena[params.dst_off + i] = scratch[last_idx];
}

@compute @workgroup_size(64)
fn elementwise_region(@builtin(global_invocation_id) gid: vec3<u32>,
                      @builtin(num_workgroups) ngs: vec3<u32>) {
    let i = gid.x + gid.y * ngs.x * 64u;
    if (i >= params.len) { return; }
    run_region(i);
}

// FKL batch horizontal fusion: one dispatch, workgroup Z = slice index.
struct BatchParams {
    slice_len: u32,
    num_batch: u32,
    num_steps: u32,
    base_dst_off: u32,
    slice_elems: u32,
    batch_input_offs: array<u32, 64>,
    chain: array<u32, 128>,
    scalar_input_mask: u32,
    input_modulus: array<u32, MAX_INPUTS>,
}

@group(0) @binding(1) var<storage, read> batch_params: BatchParams;

fn region_resolve_row_batch(gid: u32, kind: u32, idx: u32) -> u32 {
    if (kind != 0u) { return 0u; }
    if ((batch_params.scalar_input_mask & (1u << idx)) != 0u) { return 0u; }
    if (batch_params.input_modulus[idx] != 0u) { return gid % batch_params.input_modulus[idx]; }
    return gid;
}

fn resolve_operand_batch(
    enc: u32,
    i: u32,
    batch_idx: u32,
    scratch: ptr<function, array<f32, 32>>,
) -> f32 {
    let kind = enc >> 31u;
    let idx  = enc & 0x7FFFFFFFu;
    if (kind == 0u) {
        let off = batch_params.batch_input_offs[batch_idx];
        let row = region_resolve_row_batch(i, kind, idx);
        return arena[off + row];
    } else {
        return (*scratch)[idx];
    }
}

fn run_batch_region(i: u32, batch_idx: u32) {
    var scratch: array<f32, 32>;
    var last_idx: u32 = 0u;
    let dst = batch_params.base_dst_off + batch_idx * batch_params.slice_elems;
    for (var k: u32 = 0u; k < batch_params.num_steps; k = k + 1u) {
        let base = k * 4u;
        let op_kind = batch_params.chain[base + 0u];
        let op_sub  = batch_params.chain[base + 1u];
        let lhs_enc = batch_params.chain[base + 2u];
        let rhs_enc = batch_params.chain[base + 3u];

        let lhs = resolve_operand_batch(lhs_enc, i, batch_idx, &scratch);
        var result: f32;
        if (op_kind == 0u) {
            result = apply_activation(op_sub, lhs);
        } else if (op_kind == 1u) {
            result = apply_cast(op_sub, lhs);
        } else {
            let rhs = resolve_operand_batch(rhs_enc, i, batch_idx, &scratch);
            result = apply_binary(op_sub, lhs, rhs);
        }
        scratch[k] = result;
        last_idx = k;
    }
    arena[dst + i] = scratch[last_idx];
}

@compute @workgroup_size(64, 1, 1)
fn batch_elementwise_region(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.z >= batch_params.num_batch) { return; }
    if (gid.x >= batch_params.slice_len) { return; }
    run_batch_region(gid.x, gid.z);
}
