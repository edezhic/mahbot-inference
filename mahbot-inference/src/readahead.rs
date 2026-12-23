// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;
use std::sync::Arc;

use anyhow::Result;

use crate::loader::{Model, grouped_readahead};

// 64 MiB: about sixteen tensor extents of these models, and below the 192 MiB at which the system's
// advisory request blocks for its own duration instead of returning.
pub const GROUP_BYTES: u64 = 64 << 20;

const SLACK_BYTES: u64 = 16 << 10;

pub struct Extent<T> {
    pub model: Arc<Model>,
    pub key: String,
    pub start: u64,
    pub len: u64,
    pub tag: T,
}

pub struct Group {
    pub start: u64,
    pub len: u64,
    pub extents: Vec<usize>,
}

pub fn groups(spans: &[(usize, u64, u64)]) -> Vec<Group> {
    let mut order: Vec<usize> = (0..spans.len()).collect();
    order.sort_by_key(|&i| (spans[i].0, spans[i].1));
    let mut out: Vec<Group> = Vec::new();
    let mut file: Option<usize> = None;
    for i in order {
        let (f, start, len) = spans[i];
        let end = start.saturating_add(len);
        if file == Some(f) {
            let group = out.last_mut().expect("a group for this file");
            let group_end = group.start.saturating_add(group.len);
            let gap = start.saturating_sub(group_end);
            let span = end.max(group_end).saturating_sub(group.start);
            if gap <= SLACK_BYTES && span <= GROUP_BYTES {
                group.len = span;
                group.extents.push(i);
                continue;
            }
        }
        file = Some(f);
        out.push(Group {
            start,
            len,
            extents: vec![i],
        });
    }
    out
}

pub fn read_extents<T>(
    extents: &[Extent<T>],
    mut copy: impl FnMut(&Extent<T>, &[u8]) -> Result<()>,
) -> Result<()> {
    if !grouped_readahead() {
        for extent in extents.iter().rev() {
            extent
                .model
                .with_mapped(&extent.key, |bytes| copy(extent, bytes))??;
        }
        return Ok(());
    }
    let mut files: Vec<&Path> = Vec::new();
    let mut spans: Vec<(usize, u64, u64)> = Vec::with_capacity(extents.len());
    for extent in extents {
        let path = extent.model.path.as_path();
        let file = match files.iter().position(|seen| *seen == path) {
            Some(file) => file,
            None => {
                files.push(path);
                files.len() - 1
            }
        };
        spans.push((file, extent.start, extent.len));
    }
    let plan = groups(&spans);
    if let Some(first) = plan.first() {
        let model = &extents[first.extents[0]].model;
        model.prefetch(first.start, first.len)?;
    }
    for (i, group) in plan.iter().enumerate() {
        if let Some(next) = plan.get(i + 1) {
            let model = &extents[next.extents[0]].model;
            model.prefetch(next.start, next.len)?;
        }
        for &index in &group.extents {
            let extent = &extents[index];
            extent
                .model
                .with_mapped_ready(&extent.key, |bytes| copy(extent, bytes))??;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spans(list: &[(u64, u64)]) -> Vec<(usize, u64, u64)> {
        list.iter().map(|&(start, len)| (0, start, len)).collect()
    }

    fn assert_whole(groups: &[Group], count: usize) {
        let mut seen: Vec<usize> = groups.iter().flat_map(|g| g.extents.clone()).collect();
        assert_eq!(seen.len(), count, "every extent appears once");
        seen.sort_unstable();
        assert_eq!(
            seen,
            (0..count).collect::<Vec<_>>(),
            "each index exactly once"
        );
        for group in groups {
            if group.extents.len() == 1 {
                continue;
            }
            assert!(
                group.len <= GROUP_BYTES,
                "a group's span stays within GROUP_BYTES: {} bytes",
                group.len
            );
        }
    }

    #[test]
    fn a_group_never_spans_a_hole_the_upload_does_not_read() {
        let hole = 16 << 20;
        let list = spans(&[(0, 4 << 20), ((4 << 20) + hole, 4 << 20)]);
        let out = groups(&list);
        assert_eq!(out.len(), 2, "a multi-megabyte gap is two groups");
        assert_eq!(out[0].extents, vec![0]);
        assert_eq!(out[1].extents, vec![1]);
        assert!(
            out[0].start + out[0].len <= (4 << 20),
            "no group reaches the hole"
        );
        assert!(out[1].start >= (4 << 20) + hole, "nor starts inside it");
        assert_whole(&out, list.len());
    }

    #[test]
    fn a_group_never_spans_two_files() {
        let list = vec![(0, 0, 4 << 20), (1, 0, 4 << 20), (0, 4 << 20, 4 << 20)];
        let out = groups(&list);
        assert_eq!(out.len(), 2, "a group stays inside one file");
        for group in &out {
            let files: Vec<usize> = group.extents.iter().map(|&i| list[i].0).collect();
            assert!(
                files.windows(2).all(|pair| pair[0] == pair[1]),
                "one group, one file: {files:?}"
            );
        }
        assert_eq!(out[0].extents, vec![0, 2], "file 0's extents merge");
        assert_eq!(out[1].extents, vec![1], "file 1's is its own");
    }
}
