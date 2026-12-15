// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// The in-arena half cast: an f32 slot and a half slot of the *same* arena, so the row a plane appends
// narrows where it lies instead of through a side buffer. `pack2x16float` / `unpack2x16float` are
// what the adapter's `half_storage_supported()` gates; the product builds no narrow graph without it
// (`mahbot-inference/src/device.rs` falls back), so this module is never built there.

// The uniform is `backend::step::CastF32ToF16Params` in full: the five members the shared step
// writes for `cast_f32_to_f16.wgsl` (which reads only its first four) plus the three `_p*` words that
// pad it to the 32 bytes the step uploads.
struct Params {
    src_off: u32,    // source element offset, in the source slot's own units
    len: u32,        // element count
    dst_off: u32,    // destination element offset, in the destination slot's own units
    scale_bits: u32, // unused: the in-arena modes are unscaled
    mode: u32,       // 1 = narrow (f32 → half), 2 = widen (half → f32)
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<storage, read_write> arena: array<u32>;
@group(0) @binding(1) var<uniform>             params: Params;

@compute @workgroup_size(64)
fn cast_arena_half(@builtin(global_invocation_id) gid: vec3<u32>,
                   @builtin(num_workgroups) ngs: vec3<u32>) {
    let i = gid.x + gid.y * ngs.x * 64u;
    if (params.mode == 1u) {
        // One destination word per thread — the two halves it holds come from two source words, so no
        // two threads write one word.
        if (i >= params.len / 2u) { return; }
        let s = params.src_off + i * 2u;
        let lo = bitcast<f32>(arena[s]);
        let hi = bitcast<f32>(arena[s + 1u]);
        arena[params.dst_off / 2u + i] = pack2x16float(vec2<f32>(lo, hi));
    } else {
        if (i >= params.len) { return; }
        let h = params.src_off + i;
        arena[params.dst_off + i] = bitcast<u32>(unpack2x16float(arena[h >> 1u])[h & 1u]);
    }
}
