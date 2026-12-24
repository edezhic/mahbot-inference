// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(unsafe_op_in_unsafe_fn)]
use crate::thunk::*;

/// Per-output-row element offset into a modulation tensor (`scale`/`shift`/ `gate`) that broadcasts
/// against `x` (NumPy right-alignment).
pub(crate) fn broadcast_row_offsets(x_dims: &[usize], mod_dims_in: &[usize], h: usize) -> Vec<u32> {
    let rank = x_dims.len();
    // Right-align (NumPy broadcast): left-pad the modulation dims with 1s.
    let pad = rank
        .checked_sub(mod_dims_in.len())
        .expect("modulation tensor has higher rank than x");
    let mut mod_dims = vec![1usize; rank];
    mod_dims[pad..].copy_from_slice(mod_dims_in);

    let k = rank.saturating_sub(1); // leading (row) axes; last axis is `h`
    let rows: usize = x_dims[..k].iter().product();
    // Contiguous element strides of the modulation buffer's leading axes.
    let mut mod_strides = vec![0usize; k];
    let mut acc = h;
    for j in (0..k).rev() {
        mod_strides[j] = acc;
        acc *= mod_dims[j];
    }
    let mut offs = Vec::with_capacity(rows);
    let mut idx = vec![0usize; k];
    for _ in 0..rows {
        let mut off = 0usize;
        for j in 0..k {
            if mod_dims[j] != 1 {
                off += idx[j] * mod_strides[j];
            }
        }
        offs.push(off as u32);
        // Row-major increment of the leading multi-index (last axis fastest).
        for j in (0..k).rev() {
            idx[j] += 1;
            if idx[j] < x_dims[j] {
                break;
            }
            idx[j] = 0;
        }
    }
    offs
}

pub(crate) fn compile_gated_residual(node: &mahbot_rlx_ir::Node, cx: &CompileCtx<'_>) -> Thunk {
    let CompileCtx { graph, arena, .. } = *cx;
    debug_assert!(matches!(node.op, Op::GatedResidual));
    let h = node.shape.dim(node.shape.rank() - 1).unwrap_static();
    let total = node.shape.num_elements().unwrap();
    let x_dims = graph.node(node.inputs[0]).shape.static_dims();
    let gate_dims = graph.node(node.inputs[2]).shape.static_dims();
    let gate_len = gate_dims.iter().product::<usize>();
    let gate_off = broadcast_row_offsets(&x_dims, &gate_dims, h);
    Thunk::GatedResidual {
        x: node_offset(arena, node.inputs[0]),
        y: node_offset(arena, node.inputs[1]),
        gate: node_offset(arena, node.inputs[2]),
        dst: node_offset(arena, node.id),
        rows: (total / h) as u32,
        h: h as u32,
        gate_len: gate_len as u32,
        gate_off,
    }
}

pub(crate) fn compile_fused_residual_l_n(node: &mahbot_rlx_ir::Node, cx: &CompileCtx<'_>) -> Thunk {
    let CompileCtx { arena, .. } = *cx;
    let Op::FusedResidualLN { has_bias, eps } = &node.op else {
        unreachable!()
    };
    {
        let h = node.shape.dim(node.shape.rank() - 1).unwrap_static();
        let total = node.shape.num_elements().unwrap();
        let rows = total / h;
        let (g_idx, b_idx) = if *has_bias { (3, 4) } else { (2, 3) };
        Thunk::FusedResidualLN {
            x: node_offset(arena, node.inputs[0]),
            res: node_offset(arena, node.inputs[1]),
            bias: if *has_bias {
                node_offset(arena, node.inputs[2])
            } else {
                0
            },
            g: node_offset(arena, node.inputs[g_idx]),
            b: node_offset(arena, node.inputs[b_idx]),
            out: node_offset(arena, node.id),
            rows: rows as u32,
            h: h as u32,
            eps: *eps,
            has_bias: *has_bias,
        }
    }
}

pub(crate) fn compile_fused_residual_rms_norm(
    node: &mahbot_rlx_ir::Node,
    cx: &CompileCtx<'_>,
) -> Thunk {
    let CompileCtx { arena, .. } = *cx;
    let Op::FusedResidualRmsNorm { has_bias, eps } = &node.op else {
        unreachable!()
    };
    {
        let h = node.shape.dim(node.shape.rank() - 1).unwrap_static();
        let total = node.shape.num_elements().unwrap();
        let rows = total / h;
        let (g_idx, b_idx) = if *has_bias { (3, 4) } else { (2, 3) };
        Thunk::FusedResidualRmsNorm {
            x: node_offset(arena, node.inputs[0]),
            res: node_offset(arena, node.inputs[1]),
            bias: if *has_bias {
                node_offset(arena, node.inputs[2])
            } else {
                0
            },
            g: node_offset(arena, node.inputs[g_idx]),
            b: node_offset(arena, node.inputs[b_idx]),
            out: node_offset(arena, node.id),
            rows: rows as u32,
            h: h as u32,
            eps: *eps,
            has_bias: *has_bias,
        }
    }
}

pub(crate) fn compile_rms_norm(node: &mahbot_rlx_ir::Node, cx: &CompileCtx<'_>) -> Thunk {
    let CompileCtx { arena, .. } = *cx;
    let Op::RmsNorm { eps, .. } = &node.op else {
        unreachable!()
    };
    {
        let h = node.shape.dim(node.shape.rank() - 1).unwrap_static();
        let total = node.shape.num_elements().unwrap();
        Thunk::RmsNorm {
            src: node_offset(arena, node.inputs[0]),
            g: node_offset(arena, node.inputs[1]),
            b: node_offset(arena, node.inputs[2]),
            dst: node_offset(arena, node.id),
            rows: (total / h) as u32,
            h: h as u32,
            eps: *eps,
        }
    }
}

pub(crate) fn compile_layer_norm(node: &mahbot_rlx_ir::Node, cx: &CompileCtx<'_>) -> Thunk {
    let CompileCtx { arena, .. } = *cx;
    let Op::LayerNorm { eps, .. } = &node.op else {
        unreachable!()
    };
    {
        let h = node.shape.dim(node.shape.rank() - 1).unwrap_static();
        let total = node.shape.num_elements().unwrap();
        Thunk::LayerNorm {
            src: node_offset(arena, node.inputs[0]),
            g: node_offset(arena, node.inputs[1]),
            b: node_offset(arena, node.inputs[2]),
            dst: node_offset(arena, node.id),
            rows: (total / h) as u32,
            h: h as u32,
            eps: *eps,
        }
    }
}

pub(crate) fn compile_layer_norm2d(node: &mahbot_rlx_ir::Node, cx: &CompileCtx<'_>) -> Thunk {
    let CompileCtx { graph, arena, .. } = *cx;
    let Op::LayerNorm2d { eps } = &node.op else {
        unreachable!()
    };
    {
        let in_shape = &graph.node(node.inputs[0]).shape;
        let (n, c, h, w) = conv_nchw_dims(in_shape);
        Thunk::LayerNorm2d {
            src: node_offset(arena, node.inputs[0]),
            g: node_offset(arena, node.inputs[1]),
            b: node_offset(arena, node.inputs[2]),
            dst: node_offset(arena, node.id),
            n,
            c,
            h,
            w,
            eps: *eps,
        }
    }
}

#[inline(always)]
pub(crate) fn exec_layer_norm(t: &Thunk, base: *mut u8) {
    let Thunk::LayerNorm {
        src,
        g,
        b,
        dst,
        rows,
        h,
        eps,
    } = t
    else {
        unreachable!()
    };
    {
        let (rows, h) = (*rows as usize, *h as usize);
        unsafe {
            let input = sl(*src, base, rows * h);
            let gamma = sl(*g, base, h);
            let beta = sl(*b, base, h);
            let output = sl_mut(*dst, base, rows * h);
            // Parallelize across rows (same pattern as FusedResidualLN)
            if rows >= 4 && rows * h >= 30_000 {
                let i_ptr = input.as_ptr() as usize;
                let o_ptr = output.as_mut_ptr() as usize;
                let g_ptr = gamma.as_ptr() as usize;
                let b_ptr = beta.as_ptr() as usize;
                let e = *eps;
                crate::pool::par_for(rows, 4, &|off, cnt| {
                    let inp =
                        std::slice::from_raw_parts((i_ptr as *const f32).add(off * h), cnt * h);
                    let out =
                        std::slice::from_raw_parts_mut((o_ptr as *mut f32).add(off * h), cnt * h);
                    let g = std::slice::from_raw_parts(g_ptr as *const f32, h);
                    let b = std::slice::from_raw_parts(b_ptr as *const f32, h);
                    for row in 0..cnt {
                        crate::kernels::layer_norm_row(
                            &inp[row * h..(row + 1) * h],
                            g,
                            b,
                            &mut out[row * h..(row + 1) * h],
                            h,
                            e,
                        );
                    }
                });
            } else {
                for row in 0..rows {
                    crate::kernels::layer_norm_row(
                        &input[row * h..(row + 1) * h],
                        gamma,
                        beta,
                        &mut output[row * h..(row + 1) * h],
                        h,
                        *eps,
                    );
                }
            }
        }
    }
}

#[inline(always)]
pub(crate) fn exec_layer_norm2d(t: &Thunk, base: *mut u8) {
    let Thunk::LayerNorm2d {
        src,
        g,
        b,
        dst,
        n,
        c,
        h,
        w,
        eps,
    } = t
    else {
        unreachable!()
    };
    {
        let (n, c, h, w) = (*n as usize, *c as usize, *h as usize, *w as usize);
        let plane = c * h * w;
        unsafe {
            let input = sl(*src, base, n * plane);
            let gamma = sl(*g, base, c);
            let beta = sl(*b, base, c);
            let output = sl_mut(*dst, base, n * plane);
            crate::kernels::layer_norm2d_nchw(input, gamma, beta, output, n, c, h, w, *eps);
        }
    }
}

#[inline(always)]
pub(crate) fn exec_rms_norm(t: &Thunk, base: *mut u8) {
    let Thunk::RmsNorm {
        src,
        g,
        b,
        dst,
        rows,
        h,
        eps,
    } = t
    else {
        unreachable!()
    };
    {
        let (rows, h) = (*rows as usize, *h as usize);
        unsafe {
            let input = sl(*src, base, rows * h);
            let gamma = sl(*g, base, h);
            let beta = sl(*b, base, h);
            let output = sl_mut(*dst, base, rows * h);
            crate::kernels::rms_norm_rows(input, gamma, beta, output, rows, h, *eps);
        }
    }
}

/// DiT gated residual `out = x + gate·y` (row-parallel, broadcast gate).
#[inline(always)]
pub(crate) fn exec_gated_residual(t: &Thunk, base: *mut u8) {
    let Thunk::GatedResidual {
        x,
        y,
        gate,
        dst,
        rows,
        h,
        gate_len,
        gate_off,
    } = t
    else {
        unreachable!()
    };
    {
        let (nrows, h) = (*rows as usize, *h as usize);
        let glen = *gate_len as usize;
        unsafe {
            let xs = sl(*x, base, nrows * h);
            let ys = sl(*y, base, nrows * h);
            let gs = sl(*gate, base, glen);
            let output = sl_mut(*dst, base, nrows * h);
            let row = |xr: &[f32], yr: &[f32], gr: &[f32], out: &mut [f32]| {
                for i in 0..h {
                    out[i] = xr[i] + gr[i] * yr[i];
                }
            };
            if nrows >= 4 && nrows * h >= 30_000 {
                let x_ptr = xs.as_ptr() as usize;
                let y_ptr = ys.as_ptr() as usize;
                let g_ptr = gs.as_ptr() as usize;
                let o_ptr = output.as_mut_ptr() as usize;
                let go_ptr = gate_off.as_ptr() as usize;
                crate::pool::par_for(nrows, 4, &|off, cnt| {
                    let xr =
                        std::slice::from_raw_parts((x_ptr as *const f32).add(off * h), cnt * h);
                    let yr =
                        std::slice::from_raw_parts((y_ptr as *const f32).add(off * h), cnt * h);
                    let out =
                        std::slice::from_raw_parts_mut((o_ptr as *mut f32).add(off * h), cnt * h);
                    let g_all = std::slice::from_raw_parts(g_ptr as *const f32, glen);
                    let go = std::slice::from_raw_parts(go_ptr as *const u32, nrows);
                    for r in 0..cnt {
                        let gi = go[off + r] as usize;
                        row(
                            &xr[r * h..(r + 1) * h],
                            &yr[r * h..(r + 1) * h],
                            &g_all[gi..gi + h],
                            &mut out[r * h..(r + 1) * h],
                        );
                    }
                });
            } else {
                for r in 0..nrows {
                    let gi = gate_off[r] as usize;
                    row(
                        &xs[r * h..(r + 1) * h],
                        &ys[r * h..(r + 1) * h],
                        &gs[gi..gi + h],
                        &mut output[r * h..(r + 1) * h],
                    );
                }
            }
        }
    }
}

/// Host fallback for NCHW LayerNorm2d (SAM / candle semantics).
pub unsafe fn execute_layer_norm2d_nchw_f32(
    src: usize,
    g: usize,
    b: usize,
    dst: usize,
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    eps: f32,
    base: *mut u8,
) {
    let plane = c * h * w;
    unsafe {
        let input = sl(src, base, n * plane);
        let gamma = sl(g, base, c);
        let beta = sl(b, base, c);
        let output = sl_mut(dst, base, n * plane);
        crate::kernels::layer_norm2d_nchw(input, gamma, beta, output, n, c, h, w, eps);
    }
}
