// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! What a compiled schedule asks the **host** to do, and where those asks can be batched.

use super::step::{Step, step_is_tail_host, step_name, step_runs_on_host};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub off: u64,
    pub bytes: u64,
}

impl Region {
    fn overlaps(self, other: Self) -> bool {
        self.off < other.off.saturating_add(other.bytes)
            && other.off < self.off.saturating_add(self.bytes)
    }
}

#[derive(Clone, Debug)]
pub enum HostIo {
    Known {
        reads: Vec<Region>,
        writes: Vec<Region>,
    },
    /// Regions unknown — must be treated as aliasing everything.
    Unknown,
}

const F32: u64 = 4;

pub(crate) fn host_io(step: &Step) -> HostIo {
    match step {
        Step::Conv2dHost {
            n,
            c_in,
            c_out,
            h,
            w,
            h_out,
            w_out,
            kh,
            kw,
            groups,
            in_byte_off,
            w_byte_off,
            out_byte_off,
            ..
        } => {
            let g = (*groups).max(1) as u64;
            let input = u64::from(*n) * u64::from(*c_in) * u64::from(*h) * u64::from(*w) * F32;
            let weights =
                u64::from(*c_out) * (u64::from(*c_in) / g) * u64::from(*kh) * u64::from(*kw) * F32;
            let output =
                u64::from(*n) * u64::from(*c_out) * u64::from(*h_out) * u64::from(*w_out) * F32;
            HostIo::Known {
                reads: vec![
                    Region {
                        off: *in_byte_off,
                        bytes: input,
                    },
                    Region {
                        off: *w_byte_off,
                        bytes: weights,
                    },
                ],
                writes: vec![Region {
                    off: *out_byte_off,
                    bytes: output,
                }],
            }
        }
        Step::BufferCopy {
            src_byte_off,
            dst_byte_off,
            bytes,
        } => HostIo::Known {
            reads: vec![Region {
                off: *src_byte_off,
                bytes: u64::from(*bytes),
            }],
            writes: vec![Region {
                off: *dst_byte_off,
                bytes: u64::from(*bytes),
            }],
        },
        Step::BufferCopyRows {
            src_byte_off,
            dst_byte_off,
            bytes,
            rows,
            src_stride,
            dst_stride,
        } => {
            // The row move runs on the host only to batch its device copies — it never reads back —
            // and its regions are stated here so the two copy kinds cannot drift: without them the
            // step would report unknown I/O and get a spurious solo batch in the host summary.
            let span = |stride: u32| {
                u64::from(rows.saturating_sub(1)) * u64::from(stride) + u64::from(*bytes)
            };
            HostIo::Known {
                reads: vec![Region {
                    off: *src_byte_off,
                    bytes: span(*src_stride),
                }],
                writes: vec![Region {
                    off: *dst_byte_off,
                    bytes: span(*dst_stride),
                }],
            }
        }
        _ => HostIo::Unknown,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostBatch {
    pub steps: Vec<usize>,
    pub parallel: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostGroup {
    pub batches: Vec<HostBatch>,
}

impl HostGroup {
    fn steps(&self) -> usize {
        self.batches.iter().map(|b| b.steps.len()).sum()
    }
}

#[derive(Clone, Debug, Default)]
pub struct HostPlan {
    pub total_steps: usize,
    pub host_steps: usize,
    pub tail_host_steps: usize,
    pub groups: Vec<HostGroup>,
    pub kinds: BTreeMap<&'static str, usize>,
}

impl HostPlan {
    pub fn sync_points(&self) -> usize {
        self.groups.len()
    }

    pub fn parallel_steps(&self) -> usize {
        self.groups
            .iter()
            .flat_map(|g| &g.batches)
            .filter(|b| b.parallel)
            .map(|b| b.steps.len())
            .sum()
    }

    pub fn serial_sync_points(&self) -> usize {
        self.groups.iter().map(HostGroup::steps).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.host_steps == 0 && self.tail_host_steps == 0
    }

    pub fn summary(&self) -> String {
        if self.is_empty() {
            return "no host-executed steps".into();
        }
        let kinds = self
            .kinds
            .iter()
            .map(|(k, n)| {
                if *n > 1 {
                    format!("{k}×{n}")
                } else {
                    (*k).to_string()
                }
            })
            .collect::<Vec<_>>()
            .join(", ");
        let mut s = format!(
            "{} of {} steps run on the host in {} sync point{} ({kinds})",
            self.host_steps + self.tail_host_steps,
            self.total_steps,
            self.sync_points(),
            if self.sync_points() == 1 { "" } else { "s" },
        );
        if self.parallel_steps() > 1 {
            s.push_str(&format!(
                "; {} are independent ({} sync points if run one at a time)",
                self.parallel_steps(),
                self.serial_sync_points()
            ));
        }
        if self.tail_host_steps > 0 {
            s.push_str(&format!("; {} run after the graph", self.tail_host_steps));
        }
        s
    }
}

pub(crate) fn host_step_kind(step: &Step) -> &'static str {
    step_name(step)
}

pub fn plan(schedule: &[Step]) -> HostPlan {
    let mut out = HostPlan {
        total_steps: schedule.len(),
        ..Default::default()
    };

    let mut i = 0;
    while i < schedule.len() {
        let step = &schedule[i];
        if step_is_tail_host(step) {
            out.tail_host_steps += 1;
            *out.kinds.entry(host_step_kind(step)).or_default() += 1;
            i += 1;
            continue;
        }
        if !step_runs_on_host(step) {
            i += 1;
            continue;
        }

        let start = i;
        while i < schedule.len()
            && step_runs_on_host(&schedule[i])
            && !step_is_tail_host(&schedule[i])
        {
            *out.kinds.entry(host_step_kind(&schedule[i])).or_default() += 1;
            out.host_steps += 1;
            i += 1;
        }

        let mut batches: Vec<HostBatch> = Vec::new();
        let mut cur: Vec<usize> = Vec::new();
        let mut cur_reads: Vec<Region> = Vec::new();
        let mut cur_writes: Vec<Region> = Vec::new();
        let flush = |batches: &mut Vec<HostBatch>, cur: &mut Vec<usize>| {
            if !cur.is_empty() {
                batches.push(HostBatch {
                    parallel: cur.len() > 1,
                    steps: std::mem::take(cur),
                });
            }
        };

        for idx in start..i {
            match host_io(&schedule[idx]) {
                HostIo::Unknown => {
                    flush(&mut batches, &mut cur);
                    cur_reads.clear();
                    cur_writes.clear();
                    batches.push(HostBatch {
                        steps: vec![idx],
                        parallel: false,
                    });
                }
                HostIo::Known { reads, writes } => {
                    let conflicts = writes.iter().any(|w| {
                        cur_reads
                            .iter()
                            .chain(cur_writes.iter())
                            .any(|r| r.overlaps(*w))
                    }) || reads
                        .iter()
                        .any(|r| cur_writes.iter().any(|w| w.overlaps(*r)));
                    if conflicts {
                        flush(&mut batches, &mut cur);
                        cur_reads.clear();
                        cur_writes.clear();
                    }
                    cur.push(idx);
                    cur_reads.extend(reads);
                    cur_writes.extend(writes);
                }
            }
        }
        flush(&mut batches, &mut cur);
        if !batches.is_empty() {
            out.groups.push(HostGroup { batches });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::MatmulCompute;

    fn conv(in_off: u64, w_off: u64, out_off: u64) -> Step {
        Step::Conv2dHost {
            n: 1,
            c_in: 1,
            c_out: 1,
            h: 4,
            w: 4,
            h_out: 2,
            w_out: 2,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 0,
            pw: 0,
            dh: 1,
            dw: 1,
            groups: 1,
            in_byte_off: in_off,
            w_byte_off: w_off,
            out_byte_off: out_off,
        }
    }

    fn gpu_step() -> Step {
        Step::Matmul {
            m: 1,
            k: 1,
            n: 1,
            n_geometry: 0,
            a_off_f32: 0,
            b_off_f32: 0,
            c_off_f32: 0,
            batch: 1,
            a_batch_stride: 0,
            b_batch_stride: 0,
            c_batch_stride: 0,
            has_bias: 0,
            bias_off_f32: 0,
            act_id: 0xFFFF,
            b_is_param: false,
            compute_precision: MatmulCompute::F32,
            from_conv1x1: false,
        }
    }

    #[test]
    fn a_pure_gpu_schedule_has_no_host_plan() {
        let p = plan(&[gpu_step(), gpu_step()]);
        assert!(p.is_empty());
        assert_eq!(p.sync_points(), 0);
        assert_eq!(p.summary(), "no host-executed steps");
    }

    #[test]
    fn disjoint_convs_share_one_batch() {
        let a = conv(0, 1024, 2048);
        let b = conv(4096, 5120, 6144);
        let p = plan(&[a, b]);

        assert_eq!(p.host_steps, 2);
        assert_eq!(p.sync_points(), 1, "one GPU interlude, not two");
        assert_eq!(p.groups[0].batches.len(), 1);
        assert!(p.groups[0].batches[0].parallel);
        assert_eq!(p.parallel_steps(), 2);
        assert_eq!(p.serial_sync_points(), 2, "what it would cost unbatched");
        assert!(
            p.summary().contains("conv2d_host×2"),
            "summary should name the step kind: {}",
            p.summary()
        );
    }

    #[test]
    fn a_conv_consuming_the_previous_output_stays_ordered() {
        let first = conv(0, 1024, 2048);
        let second = conv(2048, 3072, 4096);
        let p = plan(&[first, second]);

        assert_eq!(p.sync_points(), 1);
        assert_eq!(
            p.groups[0].batches.len(),
            2,
            "write→read must not be batched"
        );
        assert!(p.groups[0].batches.iter().all(|b| !b.parallel));
        assert_eq!(p.parallel_steps(), 0);
    }

    #[test]
    fn partially_overlapping_regions_conflict() {
        let first = conv(0, 1024, 2048);
        let second = conv(2056, 3072, 4096);
        let p = plan(&[first, second]);
        assert_eq!(p.groups[0].batches.len(), 2, "overlap at 2056..2064 missed");
    }

    #[test]
    fn gpu_work_between_host_steps_splits_the_groups() {
        let p = plan(&[conv(0, 1024, 2048), gpu_step(), conv(4096, 5120, 6144)]);
        assert_eq!(p.host_steps, 2);
        assert_eq!(p.sync_points(), 2, "a GPU step between them is a boundary");
        assert!(p.groups.iter().all(|g| g.batches.len() == 1));
        assert_eq!(
            p.parallel_steps(),
            0,
            "different sync points cannot be parallel"
        );
    }
}
