// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host ↔ device typed-conversion helpers for arena slots.

use mahbot_rlx_ir::DType;

/// Helper: cast f32 input to bytes of `dtype` and write to `dst_ptr`.
///
/// `max_elems` counts `dtype` ELEMENTS, so every arm must write
/// `dtype.size_bytes()` per element; the F32 fall-through is only sound for
/// 4-byte slots and would overrun a narrower slot.
pub unsafe fn write_typed_from_f32(dst_ptr: *mut u8, dtype: DType, src: &[f32], max_elems: usize) {
    let n = src.len().min(max_elems);
    match dtype {
        DType::F64 => unsafe {
            // F64 slots are 8 B/elem; this f32 entry path carries f32 precision.
            let dst = dst_ptr as *mut f64;
            for i in 0..n {
                *dst.add(i) = src[i] as f64;
            }
        },
        DType::F16 => unsafe {
            let dst = dst_ptr as *mut half::f16;
            for i in 0..n {
                *dst.add(i) = half::f16::from_f32(src[i]);
            }
        },
        DType::BF16 => unsafe {
            let dst = dst_ptr as *mut half::bf16;
            for i in 0..n {
                *dst.add(i) = half::bf16::from_f32(src[i]);
            }
        },
        DType::C64 => unsafe {
            // Interleaved [re, im, ...]; `max_elems` is complex count.
            let dst = dst_ptr as *mut f32;
            let n = src.len().min(max_elems.saturating_mul(2));
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst, n);
        },
        DType::C128 => unsafe {
            // Interleaved [re, im, ...] f64 pairs; `max_elems` is complex count.
            let dst = dst_ptr as *mut f64;
            let n = src.len().min(max_elems.saturating_mul(2));
            for i in 0..n {
                *dst.add(i) = src[i] as f64;
            }
        },
        // 1-byte slots. `as` casts on floats saturate (NaN → 0), never UB.
        DType::U8 => unsafe {
            for i in 0..n {
                *dst_ptr.add(i) = src[i] as u8;
            }
        },
        DType::Bool => unsafe {
            for i in 0..n {
                *dst_ptr.add(i) = u8::from(src[i] != 0.0);
            }
        },
        DType::I8 => unsafe {
            let dst = dst_ptr as *mut i8;
            for i in 0..n {
                *dst.add(i) = src[i] as i8;
            }
        },
        // 2-byte slot.
        DType::I16 => unsafe {
            let dst = dst_ptr as *mut i16;
            for i in 0..n {
                *dst.add(i) = src[i] as i16;
            }
        },
        DType::I32 => unsafe {
            let dst = dst_ptr as *mut i32;
            for (i, v) in src[..n].iter().enumerate() {
                dst.add(i).write_unaligned(*v as i32);
            }
        },
        DType::U32 => unsafe {
            let dst = dst_ptr as *mut u32;
            for (i, v) in src[..n].iter().enumerate() {
                dst.add(i).write_unaligned(*v as u32);
            }
        },
        DType::I64 => unsafe {
            let dst = dst_ptr as *mut i64;
            for (i, v) in src[..n].iter().enumerate() {
                dst.add(i).write_unaligned(*v as i64);
            }
        },
        // F32: 4 B/elem, so the width matches.
        _ => unsafe {
            let dst = dst_ptr as *mut f32;
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst, n);
        },
    }
}

/// Helper: read `n_elems` of `dtype` from `src_ptr`, returning `Vec<f32>`.
pub unsafe fn read_typed_to_f32(src_ptr: *const u8, dtype: DType, n_elems: usize) -> Vec<f32> {
    match dtype {
        DType::F64 => {
            // F64 slots are 8 B/elem; narrow to f32.
            let mut out = Vec::with_capacity(n_elems);
            unsafe {
                let src = src_ptr as *const f64;
                for i in 0..n_elems {
                    out.push(*src.add(i) as f32);
                }
            }
            out
        }
        DType::F16 => {
            let mut out = Vec::with_capacity(n_elems);
            unsafe {
                let src = src_ptr as *const half::f16;
                for i in 0..n_elems {
                    out.push((*src.add(i)).to_f32());
                }
            }
            out
        }
        DType::BF16 => {
            let mut out = Vec::with_capacity(n_elems);
            unsafe {
                let src = src_ptr as *const half::bf16;
                for i in 0..n_elems {
                    out.push((*src.add(i)).to_f32());
                }
            }
            out
        }
        DType::C64 => unsafe {
            // Interleaved [re, im, ...]; `n_elems` is complex count.
            let src = src_ptr as *const f32;
            std::slice::from_raw_parts(src, n_elems.saturating_mul(2)).to_vec()
        },
        DType::C128 => unsafe {
            // Interleaved [re, im, ...] f64 pairs; `n_elems` is complex count.
            let src = src_ptr as *const f64;
            let lanes = n_elems.saturating_mul(2);
            let mut out = Vec::with_capacity(lanes);
            for i in 0..lanes {
                out.push(*src.add(i) as f32);
            }
            out
        },
        DType::I32 => {
            let mut out = Vec::with_capacity(n_elems);
            unsafe {
                let src = src_ptr as *const i32;
                for i in 0..n_elems {
                    out.push(src.add(i).read_unaligned() as f32);
                }
            }
            out
        }
        DType::U32 => {
            let mut out = Vec::with_capacity(n_elems);
            unsafe {
                let src = src_ptr as *const u32;
                for i in 0..n_elems {
                    out.push(src.add(i).read_unaligned() as f32);
                }
            }
            out
        }
        DType::I64 => {
            let mut out = Vec::with_capacity(n_elems);
            unsafe {
                let src = src_ptr as *const i64;
                for i in 0..n_elems {
                    out.push(src.add(i).read_unaligned() as f32);
                }
            }
            out
        }
        // Trap: narrow slots deliberately keep the f32 read. Under
        // `ArenaWidthPolicy::Native` an integer/bool activation is written as
        // f32 ("widen at compute"), so this read runs past a natively-sized
        // slot — the write path above has no such slack.
        _ => unsafe {
            let src = src_ptr as *const f32;
            std::slice::from_raw_parts(src, n_elems).to_vec()
        },
    }
}
