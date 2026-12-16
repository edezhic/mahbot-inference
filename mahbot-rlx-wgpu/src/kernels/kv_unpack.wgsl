// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// The in-arena unpack: resident packed rows of `kv_heads * HEAD_DIM` elements (one signed 8-bit code
// an element, one `f16` scale a block, head-major) become f32 rows. `%HEAD_DIM%` and `%BLOCK%` are
// substituted by `kernels::kv_unpack_kernel`, for the same reason the pack substitutes them: a byte's
// block has to be a constant divide.

const HEAD_DIM: u32 = %HEAD_DIM%u;
const BLOCK: u32 = %BLOCK%u;
const PER_HEAD: u32 = HEAD_DIM / BLOCK;

struct Params {
    src_off: u32,   // first byte of the packed rows in the bound arena
    dst_off: u32,   // first f32 element of the unpacked rows in the bound arena
    total: u32,     // f32 elements to write
    row_bytes: u32, // packed bytes per row
    row_elems: u32, // f32 elements per row
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<uniform>             params: Params;

@compute @workgroup_size(64)
fn kv_unpack(@builtin(global_invocation_id) gid: vec3<u32>,
             @builtin(num_workgroups) ngs: vec3<u32>) {
    let t = gid.x + gid.y * ngs.x * 64u;
    if (t >= params.total) { return; }
    let row = t / params.row_elems;
    let elem = t % params.row_elems;
    let head = elem / HEAD_DIM;
    let d = elem % HEAD_DIM;
    let head_bytes = HEAD_DIM + PER_HEAD * 2u;
    let head_base = params.src_off + row * params.row_bytes + head * head_bytes;
    let byte = head_base + d;
    let raw = (bitcast<u32>(arena[byte >> 2u]) >> ((byte & 3u) * 8u)) & 0xffu;
    let signed = f32(bitcast<i32>(raw << 24u) >> 24u);
    let sb = head_base + HEAD_DIM + (d / BLOCK) * 2u;
    let scale = unpack2x16float(bitcast<u32>(arena[sb >> 2u]) >> ((sb & 3u) * 8u)).x;
    arena[params.dst_off + t] = signed * scale;
}
