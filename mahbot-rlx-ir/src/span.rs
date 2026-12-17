// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The resident-handle span reader's shared contract: extent, storage dtype and byte encoding.

use crate::{DType, Graph, NodeId};

/// The extent a node declares, in elements, never more than `held` — the slot or mirror carrying
/// its rows; an unresolved shape leaves the carrier itself as the extent.
pub fn declared_extent_elems(graph: &Graph, id: NodeId, held: usize) -> usize {
    graph
        .node(id)
        .shape
        .num_elements()
        .unwrap_or(held)
        .min(held)
}

/// The dtype a node's arena slot actually stores: a half node keeps its native two-byte payload
/// only when the slot is exactly that wide; a wider slot was widened to f32. `slot_bytes == 0`
/// means no arena slot, so the declared dtype stands.
pub fn slot_storage_dtype(declared: DType, elems: usize, slot_bytes: usize) -> DType {
    if !matches!(declared, DType::F16 | DType::BF16) || elems == 0 || slot_bytes == 0 {
        return declared;
    }
    if slot_bytes == elems.saturating_mul(2) {
        declared
    } else {
        DType::F32
    }
}

/// The storage dtype a handle's host mirror serialises in: U8/F16/F32, with a half node widened to
/// F32 unless its arena slot really holds two bytes an element. `None` for a dtype the span-reader
/// contract does not name.
pub fn span_storage_dtype(
    declared: DType,
    elems: usize,
    slot_bytes: Option<usize>,
) -> Option<DType> {
    let dtype = match declared {
        DType::F16 | DType::BF16 => {
            // A half slot is rounded up to a whole word, so compare against the padded half width
            // rather than the raw element count; a widened F32 slot is wider than that.
            let half_slot = elems.saturating_mul(2).saturating_add(3) & !3;
            if elems == 0 || slot_bytes.is_some_and(|bytes| bytes <= half_slot) {
                declared
            } else {
                DType::F32
            }
        }
        other => other,
    };
    matches!(dtype, DType::U8 | DType::F16 | DType::F32).then_some(dtype)
}

/// Serialise a handle's f32 mirror in the handle's own storage dtype, as raw little-endian bytes.
pub fn narrow_span_bytes(values: &[f32], dtype: DType) -> Option<Vec<u8>> {
    Some(match dtype {
        DType::F32 => {
            let mut bytes = Vec::with_capacity(values.len() * 4);
            for &v in values {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            bytes
        }
        DType::F16 => {
            let mut bytes = Vec::with_capacity(values.len() * 2);
            for &v in values {
                bytes.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
            }
            bytes
        }
        DType::U8 => values.iter().map(|&v| v as u8).collect(),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::{declared_extent_elems, narrow_span_bytes, slot_storage_dtype, span_storage_dtype};
    use crate::{DType, Graph, Shape};

    #[test]
    fn slot_storage_dtype_tells_a_native_half_slot_from_a_widened_one() {
        assert_eq!(slot_storage_dtype(DType::F16, 1, 2), DType::F16);
        assert_eq!(slot_storage_dtype(DType::F16, 1, 4), DType::F32);
        assert_eq!(slot_storage_dtype(DType::F16, 2, 4), DType::F16);
        assert_eq!(slot_storage_dtype(DType::F16, 2, 8), DType::F32);
        assert_eq!(slot_storage_dtype(DType::F16, 1, 0), DType::F16);
        assert_eq!(slot_storage_dtype(DType::F32, 1, 4), DType::F32);
    }

    #[test]
    fn span_storage_dtype_widens_a_half_node_without_a_half_slot() {
        assert_eq!(span_storage_dtype(DType::F16, 4, None), Some(DType::F32));
        assert_eq!(
            span_storage_dtype(DType::F16, 4, Some(16)),
            Some(DType::F32)
        );
        assert_eq!(span_storage_dtype(DType::F16, 4, Some(8)), Some(DType::F16));
        assert_eq!(span_storage_dtype(DType::F16, 1, Some(4)), Some(DType::F16));
        assert_eq!(span_storage_dtype(DType::U8, 4, None), Some(DType::U8));
        assert_eq!(span_storage_dtype(DType::F32, 4, None), Some(DType::F32));
        assert_eq!(span_storage_dtype(DType::I32, 4, None), None);
    }

    #[test]
    fn declared_extent_never_exceeds_the_carrier_it_holds() {
        let mut g = Graph::new("span_extent");
        let x = g.input("x", Shape::new(&[2, 3], DType::F32));
        assert_eq!(declared_extent_elems(&g, x, 10), 6);
        assert_eq!(declared_extent_elems(&g, x, 4), 4);
    }

    #[test]
    fn narrow_span_bytes_writes_the_contract_dtypes() {
        assert_eq!(
            narrow_span_bytes(&[1.0, 2.0], DType::F32),
            Some(vec![0, 0, 128, 63, 0, 0, 0, 64])
        );
        assert_eq!(
            narrow_span_bytes(&[1.0, 255.0], DType::U8),
            Some(vec![1, 255])
        );
        assert_eq!(
            narrow_span_bytes(&[1.0], DType::F16).map(|b| b.len()),
            Some(2)
        );
        assert_eq!(narrow_span_bytes(&[1.0], DType::I32), None);
    }
}
