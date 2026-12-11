// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Widening half-precision weights as they are written to the device; `MAHBOT_HOST_F16=0` keeps the f32 image.

use std::cell::Cell;
use std::ffi::OsString;

use anyhow::{Result, bail};
use half::slice::HalfFloatSliceExt;
use mahbot_rlx_gguf::GgmlType;

thread_local! {
    static KEEP: Cell<Option<bool>> = const { Cell::new(None) };
}

#[derive(Clone, Copy)]
pub(crate) enum Layout {
    FileOrder,
    MatMul { k: usize, n: usize },
}

const PIECE_ELEMS: usize = 512 << 10;

pub(crate) fn resolved() -> Result<(bool, bool)> {
    resolved_of(std::env::var_os("MAHBOT_HOST_F16"))
}

pub(crate) fn resolved_of(value: Option<OsString>) -> Result<(bool, bool)> {
    let Some(value) = value else {
        return Ok((true, false));
    };
    let enabled = match value.to_string_lossy().trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        other => bail!("MAHBOT_HOST_F16 `{other}` is not a boolean (0/1, off/on)"),
    };
    Ok((enabled, true))
}

pub(crate) fn keep() -> Result<bool> {
    if let Some(keep) = KEEP.with(Cell::get) {
        return Ok(keep);
    }
    let (keep, _) = resolved()?;
    KEEP.with(|cell| cell.set(Some(keep)));
    Ok(keep)
}

pub(crate) fn forget() {
    KEEP.with(|cell| cell.set(None));
}

pub(crate) fn pieces(
    dtype: GgmlType,
    src: &[u8],
    layout: Layout,
    write: impl FnMut(usize, &[f32]) -> Result<()>,
) -> Result<()> {
    with_piece(PIECE_ELEMS, dtype, src, layout, write)
}

fn with_piece(
    piece_elems: usize,
    dtype: GgmlType,
    src: &[u8],
    layout: Layout,
    mut write: impl FnMut(usize, &[f32]) -> Result<()>,
) -> Result<()> {
    if !src.len().is_multiple_of(2) {
        bail!("{} bytes are not whole half-precision values", src.len());
    }
    let elems = src.len() / 2;
    let piece = match layout {
        Layout::FileOrder => piece_elems.min(elems),
        Layout::MatMul { k, n } => {
            if k == 0 || n == 0 || k * n != elems {
                bail!("a {k}×{n} matmul layout for {elems} values");
            }
            if n > piece_elems {
                bail!("a {k}×{n} matmul layout wider than one {piece_elems}-value piece");
            }
            (piece_elems / n).min(k) * n
        }
    };
    let mut stage = vec![0f32; piece];
    let mut column: Vec<f32> = Vec::new();
    let mut at = 0;
    while at < elems {
        let take = piece.min(elems - at);
        let dst = &mut stage[..take];
        match layout {
            Layout::FileOrder => widen(dtype, &src[2 * at..2 * (at + take)], dst)?,
            Layout::MatMul { k, n } => {
                let piece_rows = take / n;
                let row = at / n;
                column.resize(piece_rows, 0.0);
                for j in 0..n {
                    let start = 2 * (j * k + row);
                    widen(dtype, &src[start..start + 2 * piece_rows], &mut column)?;
                    for (i, &v) in column.iter().enumerate() {
                        dst[i * n + j] = v;
                    }
                }
            }
        }
        write(at, dst)?;
        at += take;
    }
    Ok(())
}

fn widen(dtype: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    if !(src.as_ptr() as usize).is_multiple_of(2) {
        bail!(
            "the tensor's {} half-precision values start at an odd address",
            dst.len()
        );
    }
    match dtype {
        GgmlType::F16 => bytemuck::cast_slice::<u8, half::f16>(src).convert_to_f32_slice(dst),
        GgmlType::BF16 => bytemuck::cast_slice::<u8, half::bf16>(src).convert_to_f32_slice(dst),
        other => bail!("`{}` is not a half-precision type", other.name()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn halves(n: usize) -> Vec<u8> {
        (0..n)
            .flat_map(|i| half::f16::from_f32(i as f32 / 8.0).to_le_bytes())
            .collect()
    }

    #[test]
    fn an_odd_length_and_a_bad_layout_are_refused() {
        let bytes = halves(6);
        let write = |_: usize, _: &[f32]| Ok(());
        assert!(
            with_piece(4, GgmlType::F16, &bytes[..11], Layout::FileOrder, write).is_err(),
            "11 bytes are not whole half-precision values"
        );
        let matmul = Layout::MatMul { k: 4, n: 2 };
        assert!(
            with_piece(4, GgmlType::F16, &bytes, matmul, write).is_err(),
            "8 values declared as 6"
        );
        let wide = Layout::MatMul { k: 1, n: 6 };
        assert!(
            with_piece(4, GgmlType::F16, &bytes, wide, write).is_err(),
            "a row wider than the piece"
        );
        assert!(
            with_piece(4, GgmlType::F32, &bytes, Layout::FileOrder, write).is_err(),
            "f32 is not a half-precision type"
        );
    }
}
