// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Where a run's own wall clock went — `RLX_WGPU_DBG_COUNTERS`.

use crate::device::WgpuDevice;

use super::step::{Step, step_name};

const PREFIX: &str = "[wgpu-run-report]";

const MAX_PASSES: u32 = 2048;

/// The intervals a run may have, with the reason printed when one never happened. `compile` is the
/// in-call compile a deferred (dynamic-shape) graph performs, which a graph compiled outside the
/// bracket never has — and says so.
const REQUIRED: &[(Phase, &str)] = &[
    (Phase::Stage, "no_staging_edge"),
    (Phase::Compile, "no_deferred_compile_in_this_path"),
    (Phase::Encode, "no_device_work_in_this_schedule"),
    (Phase::Wait, "no_fence_edge_in_this_path"),
    (Phase::Readback, "no_readback_in_this_path"),
    (Phase::Host, "no_host_step_in_this_schedule"),
];

/// Per-step work or per-step output the run path itself reads a switch for. The report names each
/// because it inflates the very intervals the run is being asked about, and a figure read without
/// it is read against the wrong baseline.
const EXTRA_WORK: &[(&str, &str, fn(&str) -> bool)] = &[
    (
        "RLX_WGPU_DBG_COUNTERS",
        "prepass_census_and_per_step_print",
        mahbot_rlx_ir::env::flag,
    ),
    (
        "RLX_WGPU_ONE_OP_PER_PASS",
        "one_op_per_pass",
        mahbot_rlx_ir::env::flag,
    ),
    (
        "RLX_BENCH_DISPATCH_ONLY",
        "dispatch_only",
        mahbot_rlx_ir::env::flag,
    ),
    ("RLX_DBG_STEP", "per_step_print", is_set),
    (
        "RLX_WGPU_DBG_HOST_OP",
        "per_host_op_print",
        mahbot_rlx_ir::env::flag,
    ),
    (
        "RLX_WGPU_DBG_INT8_HOST",
        "int8_host_trace",
        mahbot_rlx_ir::env::flag,
    ),
    (
        "RLX_TRACE_PERFETTO",
        "perfetto_per_step_span",
        mahbot_rlx_ir::env::flag,
    ),
    (
        "RLX_DEBUG_NANS",
        "per_node_nan_scan",
        mahbot_rlx_ir::env::flag,
    ),
    (
        "RLX_WGPU_NAN_TRACE",
        "per_node_nan_scan",
        mahbot_rlx_ir::env::flag,
    ),
    (
        "RLX_WGPU_DUMP_NODES",
        "per_node_dump",
        mahbot_rlx_ir::env::flag,
    ),
    (
        "RLX_WGPU_ACTIVE_TRACE",
        "active_extent_trace",
        mahbot_rlx_ir::env::flag,
    ),
];

fn is_set(key: &str) -> bool {
    mahbot_rlx_ir::env::var(key).is_some()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Phase {
    Stage,
    Compile,
    Encode,
    Wait,
    Readback,
    Host,
    Probe,
}

impl Phase {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Phase::Stage => "stage",
            Phase::Compile => "compile",
            Phase::Encode => "encode",
            Phase::Wait => "wait",
            Phase::Readback => "readback",
            Phase::Host => "host",
            Phase::Probe => "probe",
        }
    }
}

struct Interval {
    phase: Phase,
    ns: u64,
    kinds: Vec<(&'static str, usize)>,
}

struct PassRecord {
    /// The device-view slot, or `None` for a pass past [`MAX_PASSES`] — counted and reported unusable,
    /// never dropped from the report.
    slot: Option<u32>,
    interval_index: Option<u32>,
    /// The schedule steps this pass's cursor range covered, by kind — the basis [`Interval::kinds`]
    /// uses, so the two lines count the same way. Empty for a pass opened outside the run's dispatch
    /// loop — an unjoined packed multiply's — where the instrument never sees a cursor.
    kinds: Vec<(&'static str, usize)>,
}

struct PassTimer {
    qs: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    period_ps: u64,
    ticks: Vec<u64>,
}

impl PassTimer {
    fn new(dev: &WgpuDevice) -> Option<Self> {
        if !dev
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            return None;
        }
        let period = dev.queue.get_timestamp_period();
        if period.is_nan() || period <= 0.0 {
            return None;
        }
        let bytes = 2 * u64::from(MAX_PASSES) * u64::from(wgpu::QUERY_SIZE);
        let qs = dev.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("mahbot-rlx-wgpu run-report timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: 2 * MAX_PASSES,
        });
        let resolve = dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mahbot-rlx-wgpu run-report timestamps resolve"),
            size: bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mahbot-rlx-wgpu run-report timestamps read"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Some(Self {
            qs,
            resolve,
            read,
            period_ps: (period * 1000.0).round() as u64,
            ticks: Vec::new(),
        })
    }
}

fn unmarked_pass<'e>(enc: &'e mut wgpu::CommandEncoder, label: &str) -> wgpu::ComputePass<'e> {
    enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    })
}

/// The marks handle: what the run's device work outside its own dispatch loop — the packed-weight
/// multiplies — opens its passes through, so each of them carries the same timestamp pair a batched
/// pass carries and the device view can say whether it was device-busy or the run was waiting.
/// `pub` because those entry points are: the crate's integration tests are external and can only
/// name a public handle.
pub struct PassMarks<'a> {
    report: Option<&'a mut RunReport>,
}

impl<'a> PassMarks<'a> {
    pub fn none() -> Self {
        Self { report: None }
    }

    pub(crate) fn begin<'e>(
        &mut self,
        enc: &'e mut wgpu::CommandEncoder,
        label: &str,
    ) -> wgpu::ComputePass<'e> {
        match self.report.as_deref_mut() {
            Some(report) => report.open_pass(enc, label),
            None => unmarked_pass(enc, label),
        }
    }
}

pub(crate) struct RunReport {
    enabled: bool,
    dev: Option<&'static WgpuDevice>,
    t0: Option<mahbot_rlx_ir::Tick>,
    last_ns: u64,
    open_phase: Phase,
    open_cursor: usize,
    cursor_seen: usize,
    schedule_len: usize,
    intervals: Vec<Interval>,
    pending: Vec<(&'static str, usize)>,
    tail: Vec<(&'static str, usize)>,
    passes: Vec<PassRecord>,
    passes_since_close: u32,
    timer: Option<PassTimer>,
}

impl RunReport {
    pub(crate) fn start(in_snapshot: bool) -> Self {
        let wanted = mahbot_rlx_ir::env::flag("RLX_WGPU_DBG_COUNTERS")
            && !in_snapshot
            && !mahbot_rlx_ir::env::flag("RLX_WGPU_SNAPSHOT");
        let mut report = Self {
            enabled: false,
            dev: None,
            t0: None,
            last_ns: 0,
            // Inert while disabled, which never prints; an enabled report re-opens this as `probe` before the
            // bracket's first boundary call, because the first thing it does is build its own query set.
            open_phase: Phase::Stage,
            open_cursor: 0,
            cursor_seen: 0,
            schedule_len: 0,
            intervals: Vec::new(),
            pending: Vec::new(),
            tail: Vec::new(),
            passes: Vec::new(),
            passes_since_close: 0,
            timer: None,
        };
        if !wanted {
            return report;
        }
        report.t0 = Some(mahbot_rlx_ir::Tick::now());
        report.open_phase = Phase::Probe;
        let Some(dev) = crate::device::wgpu_device() else {
            return report;
        };
        report.dev = Some(dev);
        report.timer = PassTimer::new(dev);
        report.enabled = true;
        report
    }

    pub(crate) fn open(&mut self, phase: Phase, cursor: usize, sched: &[Step]) {
        if !self.enabled {
            return;
        }
        // Only the drop-time probe closes over an empty slice, and it must not erase the length of the
        // schedule the run actually replayed.
        if !sched.is_empty() {
            self.schedule_len = sched.len();
        }
        self.cursor_seen = self.cursor_seen.max(cursor);
        if self.open_phase == phase {
            return;
        }
        self.boundary(cursor, sched);
        self.open_phase = phase;
    }

    pub(crate) fn note_step(&mut self, step: &Step) {
        if !self.enabled || super::step::step_is_tail_host(step) {
            return;
        }
        merge(&mut self.pending, [(step_name(step), 1)]);
    }

    pub(crate) fn note_pass_steps(&mut self, start: usize, end: usize, sched: &[Step]) {
        if !self.enabled || end <= start {
            return;
        }
        let Some(pass) = self.passes.last_mut() else {
            return;
        };
        let mut tail = Vec::new();
        fold_range(start..end, sched, &mut pass.kinds, &mut tail);
        pass.kinds
            .sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    }

    /// The schedule's end, read where the run loop reaches it — with the schedule still in hand, which
    /// is what makes a return edge countable. A run that returns from the loop or from inside its last
    /// batch (dispatch-only, a deferred tail) never reaches a mark of its own, and without this it
    /// would close its last interval over an empty range — losing the steps it covered, and reporting a
    /// `reached=` short of the schedule.
    pub(crate) fn end_of_schedule(&mut self, cursor: usize, sched: &[Step]) {
        if !self.enabled {
            return;
        }
        let end = cursor.min(sched.len());
        fold_range(
            self.open_cursor.min(end)..end,
            sched,
            &mut self.pending,
            &mut self.tail,
        );
        self.open_cursor = end;
        self.cursor_seen = self.cursor_seen.max(cursor);
    }

    /// Begin the run's own dispatch compute pass, sampling its device time when the adapter advertises
    /// the capability. One record per call, slotted or not: the device line's `passes` is every pass
    /// this instrument recorded, so a run past [`MAX_PASSES`] reports its overflow instead of looking
    /// like a short one.
    pub(crate) fn begin_pass<'e>(
        &mut self,
        enc: &'e mut wgpu::CommandEncoder,
    ) -> wgpu::ComputePass<'e> {
        self.open_pass(enc, "mahbot-rlx-wgpu compute pass")
    }

    /// The one pass-opening entry: the run's own batch passes come through it
    /// ([`RunReport::begin_pass`]) and so does every unjoined packed-weight multiply's
    /// ([`PassMarks::begin`]); a joined one dispatches into the batch's pass, already recorded here.
    /// `label` is the caller's, so carrying the mark never renames the pass that carries it, and
    /// whether a pass is marked at all is read from this report rather than off the switch — which was
    /// read once, in [`RunReport::start`].
    fn open_pass<'e>(
        &mut self,
        enc: &'e mut wgpu::CommandEncoder,
        label: &str,
    ) -> wgpu::ComputePass<'e> {
        if !self.enabled {
            return unmarked_pass(enc, label);
        }
        let slot = if self.timer.is_some() && (self.passes.len() as u32) < MAX_PASSES {
            Some(self.passes.len() as u32)
        } else {
            None
        };
        self.passes.push(PassRecord {
            slot,
            interval_index: None,
            kinds: Vec::new(),
        });
        self.passes_since_close += 1;
        let timestamp_writes = match (slot, self.timer.as_ref()) {
            (Some(p), Some(timer)) => Some(wgpu::ComputePassTimestampWrites {
                query_set: &timer.qs,
                beginning_of_pass_write_index: Some(2 * p),
                end_of_pass_write_index: Some(2 * p + 1),
            }),
            _ => None,
        };
        enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes,
        })
    }

    /// The marks handle for this run's device work outside its dispatch loop: the unjoined
    /// packed-weight multiplies, which open their passes through it. (A joined multiply dispatches into
    /// the run's own pass, which [`RunReport::begin_pass`] already marked.) Whether a pass is marked is
    /// settled in `RunReport::open_pass`, so the marks are never a second read of the switch — a
    /// disabled report's handle marks nothing, and only [`PassMarks::none`] leaves a caller with no
    /// report at all.
    pub(crate) fn marks(&mut self) -> PassMarks<'_> {
        PassMarks { report: Some(self) }
    }

    fn boundary(&mut self, cursor: usize, sched: &[Step]) {
        let now = self.now_ns();
        let ns = now.saturating_sub(self.last_ns);
        if ns == 0 {
            return;
        }
        let mut kinds = std::mem::take(&mut self.pending);
        fold_range(self.open_cursor..cursor, sched, &mut kinds, &mut self.tail);
        if self.open_phase == Phase::Host {
            merge(&mut kinds, std::mem::take(&mut self.tail));
        }
        kinds.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        let interval_index = self.intervals.len() as u32;
        let attach = self.passes.len() - self.passes_since_close as usize;
        for pass in &mut self.passes[attach..] {
            pass.interval_index = Some(interval_index);
        }
        self.passes_since_close = 0;
        self.intervals.push(Interval {
            phase: self.open_phase,
            ns,
            kinds,
        });
        self.last_ns = now;
        self.open_cursor = cursor;
    }

    fn now_ns(&self) -> u64 {
        self.t0
            .map_or(0, |t0| mahbot_rlx_ir::Tick::now().elapsed_ns(t0))
    }

    fn probe(&mut self) {
        let Some(dev) = self.dev else {
            return;
        };
        let used = 2 * self.passes.iter().filter(|p| p.slot.is_some()).count() as u32;
        let Some(timer) = self.timer.as_mut() else {
            return;
        };
        if used == 0 {
            return;
        }
        let bytes = u64::from(used) * u64::from(wgpu::QUERY_SIZE);
        crate::backend::note_device_wait();
        let _ = dev.device.poll(wgpu::PollType::wait_indefinitely());
        let mut enc = dev
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mahbot-rlx-wgpu run-report resolve"),
            });
        enc.resolve_query_set(&timer.qs, 0..used, &timer.resolve, 0);
        enc.copy_buffer_to_buffer(&timer.resolve, 0, &timer.read, 0, bytes);
        crate::backend::note_device_submit();
        dev.queue.submit(std::iter::once(enc.finish()));
        let slice = timer.read.slice(..bytes);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        crate::backend::note_device_wait();
        let _ = dev.device.poll(wgpu::PollType::wait_indefinitely());
        if !matches!(receiver.recv(), Ok(Ok(()))) {
            return;
        }
        if let Ok(view) = slice.get_mapped_range() {
            timer.ticks = bytemuck::cast_slice::<u8, u64>(&view[..bytes as usize]).to_vec();
        }
        timer.read.unmap();
    }

    /// The device view's figure for one pass, in ns — or `None` when no figure can be obtained from it,
    /// which is printed as `unavailable` and never as a zero.
    fn pass_ns(&self, pass: &PassRecord) -> Option<u64> {
        let slot = pass.slot? as usize;
        let timer = self.timer.as_ref()?;
        let pair = timer.ticks.get(2 * slot..2 * slot + 2)?;
        sample_ns(pair[0], pair[1], timer.period_ps, self.last_ns)
    }

    fn pass_phase(&self, pass: &PassRecord) -> Phase {
        pass.interval_index
            .and_then(|index| self.intervals.get(index as usize))
            .map_or(Phase::Encode, |interval| interval.phase)
    }

    fn render(&self) -> String {
        let mut lines = Vec::new();
        let partition_ns: u64 = self.intervals.iter().map(|interval| interval.ns).sum();
        lines.push(format!(
            "{PREFIX} run total_ms={} partition_ms={} convergence={} intervals={} schedule={} reached={}",
            ms(self.last_ns),
            ms(partition_ns),
            if partition_ns == self.last_ns {
                "ok"
            } else {
                "mismatch"
            },
            self.intervals.len(),
            self.schedule_len,
            self.cursor_seen,
        ));
        for interval in &self.intervals {
            lines.push(format!(
                "{PREFIX} interval label={} host_ms={} steps={} kinds={}",
                interval.phase.name(),
                ms(interval.ns),
                interval.kinds.iter().map(|(_, count)| count).sum::<usize>(),
                kinds_line(&interval.kinds),
            ));
        }
        for &(phase, reason) in REQUIRED {
            if !self.intervals.iter().any(|iv| iv.phase == phase) {
                lines.push(format!(
                    "{PREFIX} omitted label={} reason={reason}",
                    phase.name()
                ));
            }
        }
        if let Some(dev) = self.dev {
            let figures: Vec<Option<u64>> =
                self.passes.iter().map(|pass| self.pass_ns(pass)).collect();
            let measured = figures.iter().filter(|figure| figure.is_some()).count();
            let measured_ns: u64 = figures.iter().flatten().sum();
            // Why the view has no figure, three ways: a device with no clock this instrument can read, a run
            // that encoded no pass at all, or passes that were encoded and yet yielded no usable sample. All
            // are `unavailable` — never a zero — and each says which it is.
            let view = if measured > 0 {
                "view=lower_bound".to_string()
            } else if self.timer.is_none() {
                "view=unavailable reason=no_timestamp_query_support".to_string()
            } else if self.passes.is_empty() {
                "view=unavailable reason=no_dispatch_pass_encoded".to_string()
            } else {
                "view=unavailable reason=no_usable_sample".to_string()
            };
            lines.push(format!(
                "{PREFIX} device adapter=\"{}\" backend={} {view} \
                 scope=dispatch_passes+packed_multiplies \
                 per=stretch passes={} measured={measured} unusable={} device_ms={}",
                dev.name,
                format!("{:?}", dev.backend).to_lowercase(),
                figures.len(),
                figures.len() - measured,
                if measured > 0 {
                    ms(measured_ns)
                } else {
                    "unavailable".to_string()
                },
            ));
            // Unusable passes are restated one line per interval that carried them, in partition order:
            // `index` is that interval line's 1-based ordinal — the lines are printed in order, so it matches
            // a repeated label — and `host_ms` is that interval's own span, a figure already in the partition,
            // never a new quantity, never summed into the partition and never a device figure.
            let mut per_interval: Vec<(Option<u32>, usize)> = Vec::new();
            for (pass, figure) in self.passes.iter().zip(&figures) {
                if figure.is_some() {
                    continue;
                }
                match per_interval
                    .iter_mut()
                    .find(|(index, _)| *index == pass.interval_index)
                {
                    Some((_, count)) => *count += 1,
                    None => per_interval.push((pass.interval_index, 1)),
                }
            }
            per_interval.sort_unstable();
            for (index, passes) in per_interval {
                let interval = index.and_then(|index| self.intervals.get(index as usize));
                lines.push(format!(
                    "{PREFIX} device_unusable passes={passes} interval={} index={} host_ms={}",
                    interval.map_or(Phase::Encode, |iv| iv.phase).name(),
                    index.map_or_else(|| "none".to_string(), |index| (index + 1).to_string()),
                    interval.map_or_else(|| "unavailable".to_string(), |iv| ms(iv.ns)),
                ));
            }
            for (index, (pass, figure)) in self.passes.iter().zip(&figures).enumerate() {
                lines.push(format!(
                    "{PREFIX} device_pass index={index} interval={} ms={} kinds={}",
                    self.pass_phase(pass).name(),
                    figure.map_or_else(|| "unavailable".to_string(), ms),
                    kinds_line(&pass.kinds),
                ));
            }
        }
        for &(key, effect, set) in EXTRA_WORK {
            if set(key) {
                lines.push(format!("{PREFIX} extra_work switch={key} effect={effect}"));
            }
        }
        lines.join("\n")
    }
}

impl Drop for RunReport {
    fn drop(&mut self) {
        if !self.enabled || std::thread::panicking() {
            return;
        }
        if self.timer.is_some() {
            self.open(Phase::Probe, self.cursor_seen, &[]);
            self.probe();
        }
        merge(&mut self.pending, std::mem::take(&mut self.tail));
        self.boundary(self.cursor_seen, &[]);
        eprintln!("{}", self.render());
    }
}

fn fold_range(
    range: std::ops::Range<usize>,
    sched: &[Step],
    kinds: &mut Vec<(&'static str, usize)>,
    tail: &mut Vec<(&'static str, usize)>,
) {
    let Some(range) = sched.get(range) else {
        return;
    };
    for step in range {
        if super::step::step_is_tail_host(step) {
            merge(tail, [(step_name(step), 1)]);
        } else {
            merge(kinds, [(step_name(step), 1)]);
        }
    }
}

fn merge(
    kinds: &mut Vec<(&'static str, usize)>,
    other: impl IntoIterator<Item = (&'static str, usize)>,
) {
    for (name, count) in other {
        match kinds.iter_mut().find(|(kind, _)| *kind == name) {
            Some((_, total)) => *total += count,
            None => kinds.push((name, count)),
        }
    }
}

/// The device figure one pair of samples yields, or `None` when it carries none: a query that was
/// never written, samples that do not advance (or run backwards), a delta that truncates to no
/// nanoseconds at all, or one larger than the run's own bracket.
fn sample_ns(begin: u64, end: u64, period_ps: u64, bracket_ns: u64) -> Option<u64> {
    // Both zero: the query was never written.
    if begin == 0 && end == 0 {
        return None;
    }
    if end <= begin {
        return None;
    }
    // u128 because a quantised clock's samples are only as trustworthy as the adapter that produced
    // them; the conversion saturates rather than wrapping, and truncating the thousandths only lowers
    // the figure.
    let delta_ns =
        u64::try_from((end - begin) as u128 * period_ps as u128 / 1000).unwrap_or(u64::MAX);
    if delta_ns == 0 || delta_ns > bracket_ns {
        return None;
    }
    Some(delta_ns)
}

fn ms(ns: u64) -> String {
    format!("{:.6}", ns as f64 / 1_000_000.0)
}

fn kinds_line(kinds: &[(&'static str, usize)]) -> String {
    kinds
        .iter()
        .map(|(name, count)| format!("{name}:{count}"))
        .collect::<Vec<_>>()
        .join(",")
}

#[cfg(test)]
mod tests {
    use super::sample_ns;

    #[test]
    fn a_lost_sample_is_never_a_figure() {
        assert_eq!(sample_ns(0, 0, 1_000, 1_000_000), None);
        assert_eq!(sample_ns(7, 7, 1_000, 1_000_000), None);
        assert_eq!(sample_ns(9, 4, 1_000, 1_000_000), None);
        assert_eq!(sample_ns(1_000, 1_002, 42, 1_000_000), None);
        assert_eq!(sample_ns(1_000, 4_000, 1_000, 2_000), None);
    }

    #[test]
    fn a_clean_pair_yields_its_nanoseconds() {
        assert_eq!(sample_ns(1_000, 4_000, 1_000, 1_000_000), Some(3_000));
    }
}
