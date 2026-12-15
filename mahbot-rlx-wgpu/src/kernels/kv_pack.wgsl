// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// The in-arena pack: one f32 row of `kv_heads * HEAD_DIM` elements becomes the packed row a resident
// plane holds — one signed 8-bit code an element, one `f16` scale a block, head-major — so the append
// copies bytes and attention reads the codes where they lie. `%HEAD_DIM%` and `%BLOCK%` are
// substituted by `kernels::kv_pack_kernel`, which caches the module by the pair: the block a byte
// belongs to has to be a constant divide, and a uniform field would leave it a runtime one.

const HEAD_DIM: u32 = %HEAD_DIM%u;
const BLOCK: u32 = %BLOCK%u;
// Blocks a head holds, and so the stride between two heads' first block.
const PER_HEAD: u32 = HEAD_DIM / BLOCK;

struct Params {
    src_off: u32, // first element of the f32 row, in the source slot's own units
    dst_off: u32, // first byte of the packed row, in the destination slot's
    total: u32,   // blocks in the row: kv_heads * PER_HEAD
    _p0: u32,
};

@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<uniform>             params: Params;

fn amax_at(base: u32, head: u32, block: u32) -> f32 {
    var amax = 0.0;
    let first = base + head * HEAD_DIM + block * BLOCK;
    for (var j = 0u; j < BLOCK; j = j + 1u) {
        amax = max(amax, abs(arena[first + j]));
    }
    return amax;
}

// The block's scale, rounded through `f16` before any code is taken from it: the reader multiplies a
// code by the half it finds, so the value quantised has to be the one that half states.
fn scale_at(base: u32, head: u32, block: u32) -> f32 {
    return unpack2x16float(pack2x16float(vec2<f32>(amax_at(base, head, block) / 127.0, 0.0))).x;
}

// One element's code as the low byte of a word: `round` is ties-to-even, the rounding the processor
// side takes as `round_ties_even`, and `amax == 0` leaves `inv` zero so every code of that block is 0.
fn code_at(base: u32, at: u32, inv: f32) -> u32 {
    let c = i32(round(arena[base + at] * inv));
    return bitcast<u32>(clamp(c, -127, 127)) & 0xffu;
}

@compute @workgroup_size(64)
fn kv_pack(@builtin(global_invocation_id) gid: vec3<u32>,
           @builtin(num_workgroups) ngs: vec3<u32>) {
    let t = gid.x + gid.y * ngs.x * 64u;
    if (t >= params.total) { return; }
    let head = t / PER_HEAD;
    let block = t % PER_HEAD;
    let head_base = params.dst_off + head * (HEAD_DIM + PER_HEAD * 2u);
    let scale = scale_at(params.src_off, head, block);
    let inv = select(0.0, 1.0 / scale, scale != 0.0);
    // The block's BLOCK codes as whole words, four bytes each: every word written here has this one
    // invocation as its owner, so the pass needs no read-modify-write and cannot race.
    let codes_at = head_base + block * BLOCK;
    for (var w = 0u; w < BLOCK / 4u; w = w + 1u) {
        let at = head * HEAD_DIM + block * BLOCK + w * 4u;
        let word = code_at(params.src_off, at, inv)
            | (code_at(params.src_off, at + 1u, inv) << 8u)
            | (code_at(params.src_off, at + 2u, inv) << 16u)
            | (code_at(params.src_off, at + 3u, inv) << 24u);
        arena[(codes_at >> 2u) + w] = bitcast<f32>(word);
    }
    // Two consecutive blocks of a head share the word their two-byte scales live in, so the even
    // block writes that word for both; the guard's even block count leaves it a neighbour.
    if (block % 2u == 0u) {
        let next = scale_at(params.src_off, head, block + 1u);
        let sb = head_base + HEAD_DIM + block * 2u;
        arena[sb >> 2u] = bitcast<f32>(pack2x16float(vec2<f32>(scale, next)));
    }
}
