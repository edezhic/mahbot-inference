// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A byte range in the activation arena, and the one definition of overlap.

/// A half-open byte range `[off, off + len)` in the activation arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct ByteRange {
    /// Offset from the start of the arena.
    pub off: usize,
    /// Length in bytes. A zero-length range overlaps nothing.
    pub len: usize,
}

impl ByteRange {
    /// Construct from an offset and a length in bytes.
    pub fn new(off: usize, len: usize) -> Self {
        Self { off, len }
    }

    /// Construct from an offset and a count of `f32` elements.
    pub fn f32_elems(off: usize, elems: usize) -> Self {
        Self {
            off,
            len: elems * 4,
        }
    }

    /// Half-open end offset, saturating.
    pub fn end(&self) -> usize {
        self.off.saturating_add(self.len)
    }

    pub fn overlaps(&self, other: &ByteRange) -> bool {
        self.len != 0 && other.len != 0 && self.off < other.end() && other.off < self.end()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_open_means_abutting_is_not_overlapping() {
        assert!(!ByteRange::new(0, 64).overlaps(&ByteRange::new(64, 64)));
        assert!(ByteRange::new(63, 2).overlaps(&ByteRange::new(64, 2)));
    }

    #[test]
    fn zero_length_overlaps_nothing() {
        assert!(!ByteRange::new(0, 0).overlaps(&ByteRange::new(0, 64)));
        assert!(!ByteRange::new(0, 64).overlaps(&ByteRange::new(0, 0)));
        assert!(!ByteRange::new(0, 0).overlaps(&ByteRange::new(0, 0)));
    }

    #[test]
    fn end_saturates_instead_of_wrapping() {
        assert_eq!(ByteRange::new(usize::MAX, 8).end(), usize::MAX);
    }
}
