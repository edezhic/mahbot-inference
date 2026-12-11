// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::{Arc, OnceLock};

use mahbot_rlx_cpu::op_registry::{CpuKernel, CpuTensorMut, CpuTensorRef};

// The contract is the graphics backend's exactly (`mahbot-rlx-wgpu`'s lower arm and
// `kernels/gather_packed.wgsl`): 12 attribute bytes `[cols, rows, bias]` little-endian u32, input 0
// is Q8_0 rows of `rows * (cols / 32) * 34` bytes, input 1 is integer indices in f32, and row `i`
// is `clamp(max(indices[i] + bias, 0), 0, rows - 1)` dequantised straight into `out[i * cols..]`.
const NAME: &str = "mahbot.gather_packed";

pub(crate) fn register() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        mahbot_rlx_cpu::op_registry::register_cpu_kernel(Arc::new(GatherPacked));
    });
}

struct GatherPacked;

impl CpuKernel for GatherPacked {
    fn name(&self) -> &str {
        NAME
    }

    fn execute(
        &self,
        inputs: &[CpuTensorRef<'_>],
        output: CpuTensorMut<'_>,
        attrs: &[u8],
    ) -> Result<(), String> {
        if attrs.len() != 12 {
            return Err(format!(
                "{NAME}: the op takes exactly 12 attribute bytes [cols, rows, bias], got {}",
                attrs.len()
            ));
        }
        let word = |i: usize| {
            let b = &attrs[i * 4..i * 4 + 4];
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        };
        let (cols, rows, bias) = (word(0), word(1), word(2));
        let scheme = mahbot_rlx_ir::QuantScheme::GgufQ8_0;
        let block_elems = scheme.gguf_block_size() as usize;
        let block_bytes = scheme.gguf_block_bytes() as usize;
        if cols == 0 || rows == 0 {
            return Err(format!(
                "{NAME}: the table declares rows={rows}, cols={cols}; a zero row leaves an \
                 index nothing to clamp to, and a zero width writes no element"
            ));
        }
        if !(cols as usize).is_multiple_of(block_elems) {
            return Err(format!(
                "{NAME}: a row of {cols} elements is not a whole number of Q8_0 blocks \
                 ({block_elems}), so the row has no packed stride"
            ));
        }
        let blocks_per_row = cols as usize / block_elems;
        let row_bytes = blocks_per_row * block_bytes;
        let table = inputs
            .first()
            .ok_or_else(|| format!("{NAME}: no table input"))?
            .expect_u8("gather_packed table")?;
        let want_table = rows as usize * row_bytes;
        if table.len() != want_table {
            return Err(format!(
                "{NAME}: the table holds {} bytes, but the attrs' geometry (rows={rows}, \
                 cols={cols}, row_bytes={row_bytes}) is {want_table} bytes — the packed row \
                 stride does not match the tensor",
                table.len()
            ));
        }
        let indices = inputs
            .get(1)
            .ok_or_else(|| format!("{NAME}: no indices input"))?
            .expect_f32("gather_packed indices")?;
        let out = output.expect_f32_mut("gather_packed output")?;
        let want_out = indices.len() * cols as usize;
        if out.len() != want_out {
            return Err(format!(
                "{NAME}: the output holds {} elements, but {} indices of {cols} columns are \
                 {want_out}",
                out.len(),
                indices.len()
            ));
        }
        let last = (rows.max(1) - 1) as usize;
        for (i, &idx_f) in indices.iter().enumerate() {
            let idx = ((idx_f + bias as f32).max(0.0) as usize).min(last);
            let src = idx * row_bytes;
            let dst = i * cols as usize;
            for blk in 0..blocks_per_row {
                mahbot_rlx_gguf::dequant_q8_0_block(
                    &table[src + blk * block_bytes..][..block_bytes],
                    &mut out[dst + blk * block_elems..][..block_elems],
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahbot_rlx_ir::{DType, Shape};

    const ROWS: usize = 3;
    const COLS: usize = 64;

    const BIAS: u32 = 1;

    fn attrs(cols: usize, rows: usize, bias: u32) -> Vec<u8> {
        [cols as u32, rows as u32, bias]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect()
    }

    fn table() -> Vec<u8> {
        let block_elems = mahbot_rlx_ir::QuantScheme::GgufQ8_0.gguf_block_size() as usize;
        let mut bytes = Vec::new();
        for row in 0..ROWS {
            for block in 0..COLS / block_elems {
                let d = half::f16::from_f32(0.5 * (row + 1) as f32);
                bytes.extend_from_slice(&d.to_le_bytes());
                for j in 0..block_elems {
                    let q = ((row * 37 + block * 11 + j) % 121) as i32 - 60;
                    bytes.push(q as i8 as u8);
                }
            }
        }
        assert_eq!(bytes.len(), ROWS * (COLS / block_elems) * 34);
        bytes
    }

    fn run(
        table: &[u8],
        indices: &[f32],
        out_len: usize,
        attrs: &[u8],
    ) -> Result<Vec<f32>, String> {
        let table_shape = Shape::new(&[table.len()], DType::U8);
        let index_shape = Shape::new(&[indices.len()], DType::F32);
        let out_shape = Shape::new(&[out_len], DType::F32);
        let mut out = vec![f32::NAN; out_len];
        GatherPacked.execute(
            &[
                CpuTensorRef::U8 {
                    data: table,
                    shape: &table_shape,
                },
                CpuTensorRef::F32 {
                    data: indices,
                    shape: &index_shape,
                },
            ],
            CpuTensorMut::F32 {
                data: &mut out,
                shape: &out_shape,
            },
            attrs,
        )?;
        Ok(out)
    }

    #[test]
    fn a_gathered_row_is_the_dequantized_row_the_index_selects() {
        let table = table();
        let indices: [f32; 6] = [-1.0, 0.0, 1.0, 5.0, 1.0, -9.0];
        let selected = [0usize, 1, 2, 2, 2, 0];
        let got = run(
            &table,
            &indices,
            indices.len() * COLS,
            &attrs(COLS, ROWS, BIAS),
        )
        .expect("a well-formed gather");

        let dequant =
            mahbot_rlx_gguf::dequant_q8_0(&table, ROWS * COLS).expect("the fixture dequantizes");
        for (i, &row) in selected.iter().enumerate() {
            let want = &dequant[row * COLS..(row + 1) * COLS];
            assert_eq!(
                &got[i * COLS..(i + 1) * COLS],
                want,
                "index {} (row {row}) is not the row it selects",
                indices[i]
            );
        }
    }

    #[test]
    fn a_table_that_does_not_match_its_attributes_is_refused() {
        let table = table();
        let indices = [0.0f32];
        let err = |table: &[u8], attrs: &[u8]| {
            run(table, &indices, COLS, attrs).expect_err("a table the kernel cannot read")
        };

        let short = err(&table, &attrs(COLS, ROWS, BIAS)[..11]);
        assert!(
            short.contains("exactly 12 attribute bytes"),
            "a short attribute block: {short}"
        );

        let empty = err(&table, &attrs(COLS, 0, BIAS));
        assert!(
            empty.contains("a zero row leaves an index nothing to clamp to"),
            "a zero-row table: {empty}"
        );

        let ragged = err(&table, &attrs(COLS + 1, ROWS, BIAS));
        assert!(
            ragged.contains("is not a whole number of Q8_0 blocks"),
            "a row that is not whole blocks: {ragged}"
        );

        let short_table = err(&table[..table.len() - 1], &attrs(COLS, ROWS, BIAS));
        assert!(
            short_table.contains("the packed row stride does not match the tensor"),
            "a table one byte short: {short_table}"
        );
    }
}
