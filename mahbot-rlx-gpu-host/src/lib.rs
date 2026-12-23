// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host-fallback kernels for the wgpu backend: ops without a native GPU kernel run
//! as `D2H → CPU → H2D`, and the only per-backend variation is the memcpy,
//! captured by [`DeviceArena`].
//!
//! Offsets are forwarded exactly as the callers passed them: some ops address the
//! arena in **bytes** (byte-pointer CPU kernels), others in **f32 elements**
//! (typed CPU kernels).

#![allow(clippy::too_many_arguments)]

mod conv_bwd;
mod custom;
mod gguf;
mod mlx;
mod rng;
mod scan;
mod vision;

pub use conv_bwd::run_conv2d_backward_input;
pub use custom::{dtype_bytes_to_f32, f32_slots_to_dtype, has_host_kernel, run_custom_host_bytes};
pub use gguf::{
    gguf_scheme_id, run_dequant_grouped_matmul_gguf, run_dequant_matmul_gguf, scheme_from_id,
    upload_param_bytes,
};
pub use mlx::{mlx_dequant_gpu_disabled, run_dequant_grouped_matmul_mlx, run_dequant_matmul_mlx};
pub use rng::{run_rng_normal, run_rng_uniform};
pub use scan::{
    HostTensorCache, run_host_op_packed_cached, run_host_op_span, run_indexing, run_scan_span,
};
pub use vision::{
    run_conv_transpose2d_nchw, run_conv_transpose3d_ncdhw, run_group_norm_nchw, run_gru,
    run_layer_norm2d_nchw, run_resize_nearest_2x, run_rnn,
};

pub mod indexing_plan;

/// Staging interface a GPU backend implements over its device arena. Offsets are
/// **byte** offsets; `dtoh`/`htod` lengths are in bytes and must be 4-byte aligned.
pub trait DeviceArena {
    fn arena_bytes(&self) -> usize;
    fn sync(&mut self);
    fn dtoh(&mut self, byte_off: usize, dst: &mut [u8]);
    fn htod(&mut self, byte_off: usize, src: &[u8]);
}

/// Mirror the entire arena to a host byte buffer, run `f` against it (using the
/// arena's original byte offsets), then copy the whole buffer back.
#[inline]
pub(crate) fn with_whole_arena<A: DeviceArena>(a: &mut A, f: impl FnOnce(&mut [u8])) {
    let n = a.arena_bytes();
    a.sync();
    let mut host = vec![0u8; n];
    a.dtoh(0, &mut host);
    f(&mut host);
    a.htod(0, &host);
}

/// Read packed bytes that may start mid-f32-word: D2H the covering words, then
/// slice out the exact byte range.
#[inline]
pub(crate) fn dtoh_packed_bytes<A: DeviceArena>(a: &mut A, byte_off: usize, len: usize) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }
    let start_f32 = byte_off / 4;
    let end_f32 = (byte_off + len).div_ceil(4);
    let mut words = vec![0u8; (end_f32 - start_f32) * 4];
    a.dtoh(start_f32 * 4, &mut words);
    words[byte_off % 4..byte_off % 4 + len].to_vec()
}

// ── Whole-arena mirror ops ──────────────────────────────────────────────────

pub fn run_gated_delta_net<A: DeviceArena>(
    a: &mut A,
    q_byte_off: usize,
    k_byte_off: usize,
    v_byte_off: usize,
    g_byte_off: usize,
    beta_byte_off: usize,
    state_byte_off: usize,
    dst_byte_off: usize,
    batch: usize,
    seq: usize,
    heads: usize,
    state_size: usize,
    use_carry: bool,
    gate_per_channel: bool,
) {
    assert!(
        state_size <= mahbot_rlx_cpu::gdn::GDN_MAX_STATE,
        "GatedDeltaNet: state_size {state_size} > {}",
        mahbot_rlx_cpu::gdn::GDN_MAX_STATE
    );
    with_whole_arena(a, |host| unsafe {
        mahbot_rlx_cpu::thunk::execute_gated_delta_net_f32(
            q_byte_off,
            k_byte_off,
            v_byte_off,
            g_byte_off,
            beta_byte_off,
            state_byte_off,
            dst_byte_off,
            batch,
            seq,
            heads,
            state_size,
            gate_per_channel,
            use_carry,
            host.as_mut_ptr(),
        );
    });
}

pub fn run_lstm<A: DeviceArena>(
    a: &mut A,
    x_byte_off: usize,
    w_ih_byte_off: usize,
    w_hh_byte_off: usize,
    bias_byte_off: usize,
    h0_byte_off: usize,
    c0_byte_off: usize,
    dst_byte_off: usize,
    batch: usize,
    seq: usize,
    input_size: usize,
    hidden: usize,
    num_layers: usize,
    bidirectional: bool,
    carry: bool,
) {
    with_whole_arena(a, |host| unsafe {
        mahbot_rlx_cpu::thunk::execute_lstm_f32(
            x_byte_off,
            w_ih_byte_off,
            w_hh_byte_off,
            bias_byte_off,
            h0_byte_off,
            c0_byte_off,
            dst_byte_off,
            batch,
            seq,
            input_size,
            hidden,
            num_layers,
            bidirectional,
            carry,
            host.as_mut_ptr(),
        );
    });
}

// ── Sub-range / span ops (copy only the touched region) ─────────────────────

/// Stages only the span covering the `x` and `col` tensors.
pub fn run_im2col<A: DeviceArena>(
    a: &mut A,
    x_byte_off: usize,
    col_byte_off: usize,
    n: u32,
    c_in: u32,
    h: u32,
    w: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    dh: u32,
    dw_dil: u32,
) {
    let per_batch = (c_in as usize) * (h as usize) * (w as usize);
    let n_eff = if n == 0 { 0 } else { n as usize };
    let m = n_eff * h_out as usize * w_out as usize;
    let k = (c_in as usize) * (kh as usize) * (kw as usize);
    let x_len = if n == 0 {
        per_batch.max(1)
    } else {
        n_eff * per_batch
    };
    let col_len = if n == 0 { k.max(1) } else { m * k };
    let span_start = x_byte_off.min(col_byte_off);
    let span_end = (x_byte_off + x_len * 4).max(col_byte_off + col_len * 4);
    let span_len = span_end.saturating_sub(span_start);

    a.sync();
    let mut host = vec![0u8; span_len];
    a.dtoh(span_start, &mut host);
    unsafe {
        mahbot_rlx_cpu::im2col::execute_im2col_rows_layout(
            x_byte_off - span_start,
            col_byte_off - span_start,
            n,
            c_in,
            h,
            w,
            h_out,
            w_out,
            kh,
            kw,
            sh,
            sw,
            ph,
            pw,
            dh,
            dw_dil,
            host.as_mut_ptr(),
        );
    }
    a.htod(span_start, &host);
}

/// `pre_sync` gates the device sync — some call sites already synced.
pub fn run_welch_peaks<A: DeviceArena>(
    a: &mut A,
    spec_byte_off: usize,
    dst_byte_off: usize,
    welch_batch: usize,
    n_fft: usize,
    n_segments: usize,
    k: usize,
    pre_sync: bool,
) {
    let spec_len = welch_batch * n_segments * n_fft * 2;
    let dst_len = welch_batch * k * 2;
    let span_off = spec_byte_off.min(dst_byte_off);
    let span_end = (spec_byte_off + spec_len * 4).max(dst_byte_off + dst_len * 4);
    let span_len = span_end - span_off;
    assert_eq!(
        span_off % 4,
        0,
        "welch_peaks_host: span_off must be f32-aligned"
    );
    assert_eq!(
        span_len % 4,
        0,
        "welch_peaks_host: span_len must be f32-aligned"
    );

    if pre_sync {
        a.sync();
    }

    let mut host = vec![0u8; span_len];
    a.dtoh(span_off, &mut host);

    unsafe {
        mahbot_rlx_cpu::thunk::execute_welch_peaks_f32(
            spec_byte_off - span_off,
            dst_byte_off - span_off,
            welch_batch,
            n_fft,
            n_segments,
            k,
            host.as_mut_ptr(),
        );
    }

    a.htod(span_off, &host);
}

pub fn run_log_mel<A: DeviceArena>(
    a: &mut A,
    spec_byte_off: usize,
    filt_byte_off: usize,
    dst_byte_off: usize,
    outer: usize,
    n_fft: usize,
    n_bins: usize,
    n_mels: usize,
    pre_sync: bool,
) {
    let spec_len = outer * n_fft * 2;
    let filt_len = n_mels * n_bins;
    let dst_len = outer * n_mels;
    let span_off = spec_byte_off.min(filt_byte_off).min(dst_byte_off);
    let span_end = (spec_byte_off + spec_len * 4)
        .max(filt_byte_off + filt_len * 4)
        .max(dst_byte_off + dst_len * 4);
    let span_len = span_end - span_off;
    assert_eq!(
        span_off % 4,
        0,
        "log_mel_host: span_off must be f32-aligned"
    );
    assert_eq!(
        span_len % 4,
        0,
        "log_mel_host: span_len must be f32-aligned"
    );

    if pre_sync {
        a.sync();
    }

    let mut host = vec![0u8; span_len];
    a.dtoh(span_off, &mut host);

    unsafe {
        mahbot_rlx_cpu::thunk::execute_log_mel_f32(
            spec_byte_off - span_off,
            filt_byte_off - span_off,
            dst_byte_off - span_off,
            outer,
            n_fft,
            n_bins,
            n_mels,
            host.as_mut_ptr(),
        );
    }

    a.htod(span_off, &host);
}

pub fn run_fft1d<A: DeviceArena>(
    a: &mut A,
    src_byte_off: usize,
    dst_byte_off: usize,
    outer: usize,
    n_complex: usize,
    inverse: bool,
    norm_tag: u32,
    dtype: mahbot_rlx_ir::DType,
) {
    let meta = mahbot_rlx_ir::fft::FftMeta {
        outer,
        n_complex,
        axis_extent: match dtype {
            mahbot_rlx_ir::DType::C64 => n_complex,
            mahbot_rlx_ir::DType::F32 | mahbot_rlx_ir::DType::F64 => n_complex * 2,
            other => panic!("fft_host: unsupported dtype {other:?}"),
        },
    };
    let row_bytes = meta.row_bytes(dtype);
    let (span_off, span_len) =
        mahbot_rlx_ir::fft::fft_arena_byte_span(src_byte_off, dst_byte_off, row_bytes, outer);
    assert_eq!(span_off % 4, 0, "fft_host: span_off must be f32-aligned");
    assert_eq!(span_len % 4, 0, "fft_host: span_len must be f32-aligned");

    a.sync();

    let mut host = vec![0u8; span_len];
    a.dtoh(span_off, &mut host);

    unsafe {
        mahbot_rlx_cpu::thunk::execute_fft1d(
            src_byte_off - span_off,
            dst_byte_off - span_off,
            outer,
            n_complex,
            inverse,
            norm_tag,
            dtype,
            host.as_mut_ptr(),
        );
    }

    a.htod(span_off, &host);
}

/// `Op::FftQ` for an arena that holds f32 *values* rather than raw i32 bytes: reads
/// the staged span as f32, rounds to i32, transforms, writes back as f32.
///
/// Exact while every value stays inside f32's exact-integer range; past that it
/// **panics** rather than rounding, because a fixed-point transform that quietly
/// drops low bits is worse than one that stops. With `FftQScale::PerStage` the
/// result never exceeds the input; unscaled, `|x| < 2^24 / n` is always safe.
pub fn run_fft1d_q_valued<A: DeviceArena>(
    a: &mut A,
    src_byte_off: usize,
    dst_byte_off: usize,
    outer: usize,
    n_complex: usize,
    inverse: bool,
    norm_tag: u32,
    scale_tag: u32,
) {
    let row_bytes = n_complex * 2 * 4;
    let (span_off, span_len) =
        mahbot_rlx_ir::fft::fft_arena_byte_span(src_byte_off, dst_byte_off, row_bytes, outer);
    assert_eq!(span_off % 4, 0, "fft_host: span_off must be 4-aligned");
    assert_eq!(span_len % 4, 0, "fft_host: span_len must be 4-aligned");

    a.sync();
    let mut host = vec![0u8; span_len];
    a.dtoh(span_off, &mut host);

    let src_elem = (src_byte_off - span_off) / 4;
    let dst_elem = (dst_byte_off - span_off) / 4;

    mahbot_rlx_cpu::thunk::fft1d_q32_f32_valued(
        &mut host,
        src_elem,
        dst_elem,
        outer,
        n_complex,
        inverse,
        mahbot_rlx_ir::fft::FftNorm::from_tag(norm_tag),
        mahbot_rlx_ir::fft::FftQScale::from_tag(scale_tag),
    )
    .unwrap_or_else(|e| panic!("{e}"));

    a.htod(span_off, &host);
}

/// Sync, copy `[span_start, span_end)` device→host (rounded out to f32 boundaries
/// so byte-oriented spans stay 4-aligned), run `body` against the host base
/// (offsets must be span-relative), copy host→device. `span_start` is f32-aligned.
#[inline]
fn stage_span<A: DeviceArena>(
    a: &mut A,
    span_start: usize,
    span_end: usize,
    body: impl FnOnce(*mut u8),
) {
    if span_end <= span_start {
        return;
    }
    a.sync();
    let span_start_f32 = span_start / 4;
    let span_end_f32 = span_end.div_ceil(4);
    let mut host = vec![0u8; (span_end_f32 - span_start_f32) * 4];
    a.dtoh(span_start_f32 * 4, &mut host);
    body(host.as_mut_ptr());
    a.htod(span_start_f32 * 4, &host);
}

pub fn run_reverse<A: DeviceArena>(
    a: &mut A,
    src: usize,
    dst: usize,
    dims: &[u32],
    rev_mask: &[bool],
    elem_bytes: usize,
) {
    let total: usize = dims.iter().map(|&d| d as usize).product::<usize>().max(1);
    let bytes = total * elem_bytes;
    let span_start = src.min(dst);
    let span_end = (src + bytes).max(dst + bytes);
    stage_span(a, span_start, span_end, |base| unsafe {
        mahbot_rlx_cpu::thunk::execute_reverse(
            src - span_start,
            dst - span_start,
            dims,
            rev_mask,
            elem_bytes,
            base,
        );
    });
}

/// `Op::ArgMax`/`Op::ArgMin`, f32-encoded indices, over the middle `reduced` axis.
pub fn run_argreduce<A: DeviceArena>(
    a: &mut A,
    src: usize,
    dst: usize,
    outer: usize,
    reduced: usize,
    inner: usize,
    is_max: bool,
) {
    let in_bytes = outer * reduced * inner * 4;
    let out_bytes = outer * inner * 4;
    let span_start = src.min(dst);
    let span_end = (src + in_bytes).max(dst + out_bytes);
    stage_span(a, span_start, span_end, |base| unsafe {
        mahbot_rlx_cpu::thunk::execute_argreduce_f32(
            src - span_start,
            dst - span_start,
            outer,
            reduced,
            inner,
            is_max,
            base,
        );
    });
}

pub fn run_axial_rope2d<A: DeviceArena>(
    a: &mut A,
    src: usize,
    dst: usize,
    batch: usize,
    seq: usize,
    hidden: usize,
    end_x: usize,
    end_y: usize,
    head_dim: usize,
    num_heads: usize,
    theta: f32,
    repeat_factor: usize,
) {
    let bytes = batch * seq * hidden * 4;
    let span_start = src.min(dst);
    let span_end = (src + bytes).max(dst + bytes);
    stage_span(a, span_start, span_end, |base| unsafe {
        mahbot_rlx_cpu::thunk::execute_axial_rope2d_f32(
            src - span_start,
            dst - span_start,
            batch,
            seq,
            hidden,
            end_x,
            end_y,
            head_dim,
            num_heads,
            theta,
            repeat_factor,
            base,
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::fft::{FftNorm, FftQScale, fft1d_q32_block};

    struct VecArena {
        data: Vec<u8>,
    }
    impl DeviceArena for VecArena {
        fn arena_bytes(&self) -> usize {
            self.data.len()
        }
        fn sync(&mut self) {}
        fn dtoh(&mut self, byte_off: usize, dst: &mut [u8]) {
            dst.copy_from_slice(&self.data[byte_off..byte_off + dst.len()]);
        }
        fn htod(&mut self, byte_off: usize, src: &[u8]) {
            self.data[byte_off..byte_off + src.len()].copy_from_slice(src);
        }
    }

    fn arena_with(xf: &[f32], n: usize) -> VecArena {
        let mut data = bytemuck::cast_slice(xf).to_vec();
        data.extend(std::iter::repeat_n(0u8, 2 * n * 4));
        VecArena { data }
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        bytemuck::cast_slice(v).to_vec()
    }

    #[test]
    fn fft_q_valued_round_trips_through_f32_slots() {
        let n = 128usize;
        let dst_off = 2 * n * 4;
        let xi: Vec<i32> = (0..2 * n)
            .map(|t| {
                if t < n {
                    ((t as f64 * 0.31).sin() * 12000.0) as i32
                } else {
                    0
                }
            })
            .collect();
        let xf: Vec<f32> = xi.iter().map(|&v| v as f32).collect();
        for scale in [FftQScale::None, FftQScale::EveryOther, FftQScale::PerStage] {
            let mut arena = arena_with(&xf, n);
            let (norm, sc) = (FftNorm::Backward.tag(), scale.tag());
            run_fft1d_q_valued(&mut arena, 0, dst_off, 1, n, false, norm, sc);
            let got: Vec<f32> =
                bytemuck::cast_slice(&arena.data[dst_off..dst_off + 2 * n * 4]).to_vec();

            let mut want = xi.clone();
            fft1d_q32_block(&mut want, 1, n, false, FftNorm::Backward, scale).unwrap();
            let want_f: Vec<f32> = want.iter().map(|&v| v as f32).collect();
            assert_eq!(got, want_f, "scale={scale:?}: staging is not exact");
        }
    }

    /// Past f32's exact-integer range the conversion must stop loudly, not round.
    #[test]
    #[should_panic(expected = "exact-integer range")]
    fn fft_q_valued_refuses_to_silently_round() {
        let n = 64usize;
        let xf: Vec<f32> = (0..2 * n)
            .map(|i| if i < n { 524_288.0 } else { 0.0 })
            .collect();
        let mut arena = arena_with(&xf, n);
        let (norm, sc) = (FftNorm::Backward.tag(), FftQScale::None.tag());
        run_fft1d_q_valued(&mut arena, 0, 2 * n * 4, 1, n, false, norm, sc);
    }

    #[test]
    fn im2col_staged_writes_the_expected_matrix() {
        let (x_off, col_off) = (0usize, 9 * 4usize);
        let mut arena = VecArena {
            data: vec![0u8; col_off + 16 * 4],
        };
        arena.data[..col_off]
            .copy_from_slice(&f32_bytes(&(1..=9).map(|i| i as f32).collect::<Vec<_>>()));
        run_im2col(
            &mut arena, x_off, col_off, 1, 1, 3, 3, 2, 2, 2, 2, 1, 1, 0, 0, 1, 1,
        );
        let col: Vec<f32> = bytemuck::cast_slice(&arena.data[col_off..]).to_vec();
        let want = [
            1.0, 2.0, 4.0, 5.0, 2.0, 3.0, 5.0, 6.0, 4.0, 5.0, 7.0, 8.0, 5.0, 6.0, 8.0, 9.0,
        ];
        assert_eq!(col, want);
    }

    #[test]
    fn gguf_packed_upload_rmw_and_aligned() {
        let mut arena = VecArena {
            data: vec![0u8; 16],
        };
        upload_param_bytes(&mut arena, 0, &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(&arena.data[..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
        // Unaligned RMW splice of 3 bytes at offset 1.
        upload_param_bytes(&mut arena, 1, &[0xAA, 0xBB, 0xCC]);
        assert_eq!(arena.data[0], 1);
        assert_eq!(&arena.data[1..4], &[0xAA, 0xBB, 0xCC]);
        assert_eq!(&arena.data[4..8], &[5, 6, 7, 8]);
    }
}
