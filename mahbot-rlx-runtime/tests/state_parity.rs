// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Both backends are the point, so this refuses to run without an adapter: a one-legged run would
//! prove half of what the check exists to prove.

use mahbot_rlx_ir::op::MaskKind;
use mahbot_rlx_ir::{DType, Graph, GraphExt, NodeId, Op, Shape};
use mahbot_rlx_runtime::compiled::CompiledGraph;
use mahbot_rlx_runtime::{Device, Session};

mod common;

const F: DType = DType::F32;
const D: usize = 8;
const HEADS: usize = 2;
const HEAD_DIM: usize = 4;
const KV_HEADS: usize = 1;
const HKV: usize = KV_HEADS * HEAD_DIM;
const CAPACITY: usize = 6;
const WINDOW: usize = 6;
const LANES: usize = 3;
const PROMPT: usize = 3;
const STEPS: usize = 4;

fn devices() -> Vec<(&'static str, Device)> {
    assert!(
        mahbot_rlx_runtime::is_available(Device::Gpu),
        "this check needs a wgpu adapter beside the processor"
    );
    vec![("cpu", Device::Cpu), ("wgpu", Device::Gpu)]
}

fn sh(d: &[usize]) -> Shape {
    Shape::new(d, F)
}

fn reshape(g: &mut Graph, x: NodeId, dims: &[usize]) -> NodeId {
    g.reshape(x, dims.iter().map(|&d| d as i64).collect(), sh(dims))
}

/// One attention layer: `x` is `[lanes, seq, D]`, and the layer publishes the key and value
/// rows the decode planes take from here.
fn attention_layer(
    g: &mut Graph,
    x: NodeId,
    gi: usize,
    mask: Option<NodeId>,
    capacity: usize,
    lanes: usize,
    seq: usize,
) -> (NodeId, Vec<NodeId>) {
    let rows = lanes * seq;
    let xf = reshape(g, x, &[rows, D]);
    let wq = g.param(format!("wq{gi}"), sh(&[D, HEADS * HEAD_DIM]));
    let wk = g.param(format!("wk{gi}"), sh(&[D, HKV]));
    let wv = g.param(format!("wv{gi}"), sh(&[D, HKV]));
    let wo = g.param(format!("wo{gi}"), sh(&[HEADS * HEAD_DIM, D]));
    let q = g.mm(xf, wq);
    let k = g.mm(xf, wk);
    let v = g.mm(xf, wv);
    let plane = sh(&[lanes, capacity + 1, HKV]);
    let (keys, values, sides) = if mask.is_some() {
        let k_new = reshape(g, k, &[lanes, 1, HKV]);
        let v_new = reshape(g, v, &[lanes, 1, HKV]);
        let mut grown = Vec::new();
        for (name, row) in [("k", k_new), ("v", v_new)] {
            let held = g.input(format!("{name}{gi}"), plane.clone());
            let at = g.add_node(
                Op::KvAppend {
                    axis: 1,
                    pos: capacity,
                },
                vec![held, row],
                plane.clone(),
            );
            grown.push(reshape(g, at, &[lanes, capacity + 1, KV_HEADS, HEAD_DIM]));
        }
        (grown[0], grown[1], vec![k_new, v_new])
    } else {
        let (kpre, vpre) = (
            reshape(g, k, &[lanes, seq, HKV]),
            reshape(g, v, &[lanes, seq, HKV]),
        );
        let kv4 = [lanes, seq, KV_HEADS, HEAD_DIM];
        let (k4, v4) = (reshape(g, k, &kv4), reshape(g, v, &kv4));
        (k4, v4, vec![kpre, vpre])
    };
    let q4 = reshape(g, q, &[lanes, seq, HEADS, HEAD_DIM]);
    let out_shape = sh(&[lanes, seq, HEADS, HEAD_DIM]);
    let out = match mask {
        Some(m) => g.attention(q4, keys, values, m, HEADS, HEAD_DIM, out_shape),
        None => g.attention_kind(
            q4,
            keys,
            values,
            HEADS,
            HEAD_DIM,
            MaskKind::Causal,
            out_shape,
        ),
    };
    let flat = reshape(g, out, &[rows, HEADS * HEAD_DIM]);
    let y = g.mm(flat, wo);
    let y3 = reshape(g, y, &[lanes, seq, D]);
    (g.add(x, y3), sides)
}

/// One window layer: `x` is `[lanes, seq, D]`, and the layer publishes the block the next
/// step keeps.
fn window_layer(g: &mut Graph, x: NodeId, gi: usize, lanes: usize, seq: usize) -> (NodeId, NodeId) {
    let s = g.input(format!("s{gi}"), sh(&[lanes, WINDOW, D]));
    let full = g.concat(vec![s, x], 1, sh(&[lanes, WINDOW + seq, D]));
    let wt = g.param(format!("wt{gi}"), sh(&[(WINDOW + 1) * D, D]));
    let mut wins = Vec::new();
    for t in 0..seq {
        let win = g.narrow_(full, 1, t, WINDOW + 1);
        let row = reshape(g, win, &[lanes, (WINDOW + 1) * D]);
        let y = g.mm(row, wt);
        wins.push(reshape(g, y, &[lanes, 1, D]));
    }
    let y = g.concat_(wins, 1);
    (g.add(x, y), g.narrow_(full, 1, seq, WINDOW))
}

/// Layers 0 and 2 attend over a resident key/value plane (decode) or over their own rows
/// (prompt); layers 1 and 3 fold a `WINDOW`-row state block into the answer.
fn chain_with(lanes: usize, seq: usize, planes: bool, capacity: usize, window: bool) -> Graph {
    let mut g = Graph::new("mixed_chain");
    let mut x = g.input("x", sh(&[lanes, seq, D]));
    let mask = planes.then(|| g.input("mask", sh(&[lanes, seq, capacity + 1])));
    let mut sides = Vec::new();
    for gi in 0..4 {
        if gi % 2 == 1 {
            if window {
                let (y, next) = window_layer(&mut g, x, gi, lanes, seq);
                x = y;
                sides.push(next);
            }
            continue;
        }
        let (y, blocks) = attention_layer(&mut g, x, gi, mask, capacity, lanes, seq);
        x = y;
        sides.extend(blocks);
    }
    let mut outputs = vec![x];
    outputs.extend(sides);
    g.set_outputs(outputs);
    g
}

/// Output 0 is the chain's answer; the side outputs follow in layer order, an attention
/// layer publishing its key row then its value row, a window layer its state block.
fn side(name: &str, window: bool) -> usize {
    let layer: usize = name[name.len() - 1..]
        .parse()
        .expect("a side output names its layer");
    let at: usize = (0..layer)
        .map(|g| match (g % 2, window) {
            (0, _) => 2,
            (_, true) => 1,
            (_, false) => 0,
        })
        .sum();
    at + 1 + usize::from(name.starts_with('v'))
}

fn wave(i: usize) -> f32 {
    ((i as f32) * 0.0137).sin() * 0.5
}

/// A weight's values follow from its name, so the graph and the host hold one set.
fn weight(name: &str) -> Vec<f32> {
    let len = match &name[..2] {
        "wq" => D * HEADS * HEAD_DIM,
        "wk" | "wv" => D * HKV,
        "wo" => HEADS * HEAD_DIM * D,
        "wt" => (WINDOW + 1) * D * D,
        _ => panic!("no such weight: {name}"),
    };
    let seed = name.bytes().map(usize::from).sum::<usize>() * 37;
    (0..len).map(|i| wave(seed + i)).collect()
}

/// Token `j` of lane `b`; distinct per lane so a lane swap shows up.
fn token(b: usize, j: usize) -> Vec<f32> {
    let at = (100 + 7 * b + j) as f32 * 0.1;
    (0..D).map(|d| (at + 0.03 * d as f32).sin()).collect()
}

/// Every lane's token for step `j` of a decode.
fn tokens(j: usize) -> Vec<Vec<f32>> {
    (0..LANES).map(|b| token(b, PROMPT + j)).collect()
}

fn mm(x: &[f32], rows: usize, w: &[f32], k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * n];
    for r in 0..rows {
        for c in 0..n {
            out[r * n + c] = (0..k).map(|i| x[r * k + i] * w[i * n + c]).sum();
        }
    }
    out
}

fn add_into(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

/// `q` is `[HEADS, HEAD_DIM]`, `k`/`v` are `[rows, KV_HEADS, HEAD_DIM]`, `mask` is `[rows]`.
fn attend(q: &[f32], k: &[f32], v: &[f32], rows: usize, mask: &[f32]) -> Vec<f32> {
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let group = HEADS / KV_HEADS;
    let mut out = vec![0.0f32; HEADS * HEAD_DIM];
    for h in 0..HEADS {
        let kv = h / group;
        let mut sc: Vec<f32> = (0..rows)
            .map(|j| {
                let dot: f32 = (0..HEAD_DIM)
                    .map(|d| q[h * HEAD_DIM + d] * k[(j * KV_HEADS + kv) * HEAD_DIM + d])
                    .sum();
                dot * scale + if mask[j] > 0.5 { 0.0 } else { -1e9 }
            })
            .collect();
        let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut den = 0.0f32;
        for s in sc.iter_mut() {
            *s = (*s - mx).exp();
            den += *s;
        }
        for d in 0..HEAD_DIM {
            let acc: f32 = (0..rows)
                .map(|j| sc[j] * v[(j * KV_HEADS + kv) * HEAD_DIM + d])
                .sum();
            out[h * HEAD_DIM + d] = if den > 0.0 { acc / den } else { 0.0 };
        }
    }
    out
}

/// The chain in plain f32: one plane per lane per attention layer, one block per lane per
/// window layer, and the cursor saying which plane row the next key lands on.
struct Host {
    capacity: usize,
    window: bool,
    k: Vec<Vec<Vec<f32>>>,
    v: Vec<Vec<Vec<f32>>>,
    s: Vec<Vec<Vec<f32>>>,
    written: Vec<usize>,
}

impl Host {
    fn new(lanes: usize, capacity: usize, window: bool) -> Self {
        let planes = vec![vec![vec![0.0; (capacity + 1) * HKV]; lanes]; 2];
        Self {
            capacity,
            window,
            k: planes.clone(),
            v: planes,
            s: vec![vec![vec![0.0; WINDOW * D]; lanes]; 2],
            written: vec![0; lanes],
        }
    }

    /// `written` rows are visible, and so is the scratch row the step appends to.
    fn mask_row(&self, lane: usize) -> Vec<f32> {
        let mut m = vec![0.0f32; self.capacity + 1];
        m[..self.written[lane]].fill(1.0);
        m[self.capacity] = 1.0;
        m
    }

    /// The chain for `lane` over `rows` tokens: the answer first, then the blocks the graph
    /// publishes, in output order. Nothing is committed — the caller does what the feeds do.
    fn advance(&self, lane: usize, x: &[f32], rows: usize, planes: bool) -> Vec<Vec<f32>> {
        let mut x = x.to_vec();
        let mut sides = Vec::new();
        for gi in 0..4 {
            if gi % 2 == 1 {
                if !self.window {
                    continue;
                }
                let mut full = self.s[gi / 2][lane].clone();
                full.extend_from_slice(&x);
                let wt = weight(&format!("wt{gi}"));
                let mut y = vec![0.0f32; rows * D];
                for t in 0..rows {
                    let win = &full[t * D..(t + WINDOW + 1) * D];
                    y[t * D..(t + 1) * D].copy_from_slice(&mm(win, 1, &wt, (WINDOW + 1) * D, D));
                }
                add_into(&mut x, &y);
                sides.push(full[rows * D..(rows + WINDOW) * D].to_vec());
                continue;
            }
            let q = mm(&x, rows, &weight(&format!("wq{gi}")), D, HEADS * HEAD_DIM);
            let k_new = mm(&x, rows, &weight(&format!("wk{gi}")), D, HKV);
            let v_new = mm(&x, rows, &weight(&format!("wv{gi}")), D, HKV);
            let (keys, values) = if planes {
                let mut pk = self.k[gi / 2][lane].clone();
                pk[self.capacity * HKV..].copy_from_slice(&k_new);
                let mut pv = self.v[gi / 2][lane].clone();
                pv[self.capacity * HKV..].copy_from_slice(&v_new);
                (pk, pv)
            } else {
                (k_new.clone(), v_new.clone())
            };
            let keys_len = if planes { self.capacity + 1 } else { rows };
            let mut o = Vec::with_capacity(rows * HEADS * HEAD_DIM);
            for i in 0..rows {
                let m: Vec<f32> = if planes {
                    self.mask_row(lane)
                } else {
                    (0..rows).map(|j| f32::from(j <= i)).collect()
                };
                let row = &q[i * HEADS * HEAD_DIM..(i + 1) * HEADS * HEAD_DIM];
                o.extend(attend(row, &keys, &values, keys_len, &m));
            }
            let y = mm(&o, rows, &weight(&format!("wo{gi}")), HEADS * HEAD_DIM, D);
            add_into(&mut x, &y);
            sides.push(k_new);
            sides.push(v_new);
        }
        let mut all = vec![x];
        all.extend(sides);
        all
    }

    /// Take the blocks a run published into the resident state, as the runtime's feeds do: a
    /// prompt's `kpre`/`vpre` rows land at row 0, a step's single row at the cursor.
    fn take(&mut self, lane: usize, blocks: &[Vec<f32>], rows: usize) {
        let at = if rows == 1 { self.written[lane] } else { 0 };
        let span = rows * HKV;
        for gi in [0usize, 2] {
            let k = blocks[side(&format!("knew{gi}"), self.window)].clone();
            let v = blocks[side(&format!("vnew{gi}"), self.window)].clone();
            self.k[gi / 2][lane][at * HKV..at * HKV + span].copy_from_slice(&k);
            self.v[gi / 2][lane][at * HKV..at * HKV + span].copy_from_slice(&v);
        }
        if self.window {
            for gi in [1usize, 3] {
                self.s[gi / 2][lane]
                    .copy_from_slice(&blocks[side(&format!("snext{gi}"), self.window)]);
            }
        }
        self.written[lane] = at + rows;
    }

    /// Widen every plane to a bigger rung, keeping the rows already written.
    fn grow(&mut self, capacity: usize) {
        self.capacity = capacity;
        for plane in self.k.iter_mut().chain(self.v.iter_mut()) {
            for lane in plane {
                lane.resize((capacity + 1) * HKV, 0.0);
            }
        }
    }

    /// Move one lane's state across, as the handoff's row writes do.
    fn hand(&mut self, to: usize, from: &Host, from_lane: usize) {
        for gi in 0..2 {
            self.k[gi][to].copy_from_slice(&from.k[gi][from_lane]);
            self.v[gi][to].copy_from_slice(&from.v[gi][from_lane]);
            self.s[gi][to].copy_from_slice(&from.s[gi][from_lane]);
        }
        self.written[to] = from.written[from_lane];
    }
}

fn compiled(g: Graph, dev: Device) -> CompiledGraph {
    let params: Vec<String> = g
        .nodes()
        .iter()
        .filter_map(|n| match &n.op {
            Op::Param { name } => Some(name.clone()),
            _ => None,
        })
        .collect();
    let mut c = Session::new(dev).compile(g);
    for name in params {
        c.set_param(&name, &weight(&name));
    }
    c.finalize_params();
    c
}

/// Bind `name` as a resident handle unless it already is one, and write `data` at `row`.
fn put(c: &mut CompiledGraph, name: &str, row: usize, stride: usize, data: &[f32]) {
    if !c.has_gpu_handle(name) {
        assert!(c.bind_gpu_handle(name, &[]), "no resident input `{name}`");
    }
    let wrote = c.write_gpu_handle_rows(name, row, stride, data);
    assert!(wrote, "`{name}` refused {} values at row {row}", data.len());
}

/// Point every resident handle at the output its next block comes from.
fn register(c: &mut CompiledGraph, window: bool) {
    for gi in [0usize, 2] {
        assert!(c.register_kv_row_feed(
            &format!("k{gi}"),
            side(&format!("knew{gi}"), window),
            None
        ));
        assert!(c.register_kv_row_feed(
            &format!("v{gi}"),
            side(&format!("vnew{gi}"), window),
            None
        ));
    }
    if !window {
        return;
    }
    for gi in [1usize, 3] {
        let at = side(&format!("snext{gi}"), window);
        assert!(c.register_state_feed(&format!("s{gi}"), at));
    }
}

/// The shape the chain gives an input, read off the graph rather than a backend.
fn input_shape(g: &Graph, name: &str) -> Shape {
    g.nodes()
        .iter()
        .find_map(|node| match &node.op {
            Op::Input { name: n } if n == name => Some(node.shape.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("no input `{name}`"))
}

/// The token a lane's logits pick.
fn argmax(v: &[f32]) -> usize {
    (0..v.len())
        .max_by(|&a, &b| v[a].total_cmp(&v[b]))
        .expect("a lane answers something")
}

/// The repo's mixed-check tolerance: relative to the largest element of `want`.
fn close(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: widths differ");
    let largest = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let scale = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(
        largest <= 1e-5 * scale,
        "{label}: {largest:e} against {scale:e}"
    );
}

/// Prompt `lane_ids[b]`'s tokens as lane `b`, then seed a decode graph and a host from it.
fn warm(dev: Device, lane_ids: &[usize], capacity: usize) -> (CompiledGraph, Host) {
    let lanes = lane_ids.len();
    let mut prompt = compiled(chain_with(lanes, PROMPT, false, CAPACITY, true), dev);
    for gi in [1usize, 3] {
        put(
            &mut prompt,
            &format!("s{gi}"),
            0,
            D,
            &vec![0.0; lanes * WINDOW * D],
        );
    }
    let mut x = Vec::new();
    for &b in lane_ids {
        for j in 0..PROMPT {
            x.extend(token(b, j));
        }
    }
    let outs = prompt.run(&[("x", &x)]);
    let mut host = Host::new(lanes, capacity, true);
    for b in 0..lanes {
        let blocks = host.advance(b, &x[b * PROMPT * D..(b + 1) * PROMPT * D], PROMPT, false);
        let want = &outs[0][b * PROMPT * D..(b + 1) * PROMPT * D];
        close(&format!("prompt lane {b} answer"), &blocks[0], want);
        host.take(b, &blocks, PROMPT);
    }
    let mut decode = compiled(chain_with(lanes, 1, true, capacity, true), dev);
    for gi in [0usize, 2] {
        for (plane, tag) in [("k", "kpre"), ("v", "vpre")] {
            let block = &outs[side(&format!("{tag}{gi}"), true)];
            for b in 0..lanes {
                let rows = &block[b * PROMPT * HKV..(b + 1) * PROMPT * HKV];
                let stride = (capacity + 1) * HKV;
                put(&mut decode, &format!("{plane}{gi}"), b, stride, rows);
            }
        }
    }
    for gi in [1usize, 3] {
        let block = &outs[side(&format!("snext{gi}"), true)];
        put(&mut decode, &format!("s{gi}"), 0, D, block);
    }
    register(&mut decode, true);
    (decode, host)
}

/// One decode step per lane: run, feed both families, and mirror the host.
fn step(c: &mut CompiledGraph, host: &mut Host, tokens: &[Vec<f32>], label: &str) -> Vec<f32> {
    let lanes = tokens.len();
    let x: Vec<f32> = tokens.concat();
    let mask: Vec<f32> = (0..lanes).flat_map(|b| host.mask_row(b)).collect();
    let written = host.written.clone();
    let blocks: Vec<Vec<Vec<f32>>> = (0..lanes)
        .map(|b| host.advance(b, &x[b * D..(b + 1) * D], 1, true))
        .collect();
    let got = c
        .run_read_outputs(&[("x", &x), ("mask", &mask)], Some(&[0]))
        .remove(0);
    let want: Vec<f32> = blocks.iter().flat_map(|b| b[0].clone()).collect();
    close(&format!("{label}: answer"), &got, &want);
    let fed = c.feed_kv_batch_major_ragged(0, 1, &written, host.capacity + 1, HKV);
    assert!(fed, "{label}: the key/value feed refused");
    assert_eq!(c.feed_state(), host.window, "{label}: the state feed");
    for b in 0..lanes {
        host.take(b, &blocks[b], 1);
    }
    got
}

#[test]
fn a_mixed_chain_answers_what_the_host_answers() {
    let _gpu = common::serialize_gpu();
    for (name, dev) in devices() {
        decode_run(dev, name);
    }
}

/// The whole prompt-then-decode run, every step checked against the host.
fn decode_run(dev: Device, label: &str) {
    // Registration refuses a block that is not the handle's shape and an output the graph does not
    // have; a feed refuses a handle nothing has written yet.
    let mut bare = compiled(chain_with(LANES, 1, true, CAPACITY, true), dev);
    assert!(
        !bare.register_state_feed("s1", side("knew0", true)),
        "{label}: a block that is not the handle's shape took a feed"
    );
    assert!(
        !bare.register_state_feed("s1", side("snext1", true) + 1024),
        "{label}: an output the graph does not have took a feed"
    );
    assert!(bare.register_state_feed("s1", side("snext1", true)));
    assert!(
        !bare.feed_state(),
        "{label}: a state feed landed on a handle nothing had written"
    );
    let (mut decode, mut host) = warm(dev, &[0, 1, 2], CAPACITY);
    // The same state and the same input answer the same, twice, on the same route.
    let x: Vec<f32> = tokens(0).concat();
    let mask: Vec<f32> = (0..LANES).flat_map(|b| host.mask_row(b)).collect();
    let twice: Vec<Vec<f32>> = (0..2)
        .map(|_| {
            decode
                .run_read_outputs(&[("x", &x), ("mask", &mask)], Some(&[0]))
                .remove(0)
        })
        .collect();
    // The route a step takes is fixed at compile; what a per-call route change would show is a
    // different answer, so the same state and input are asked twice and must agree bit for bit.
    assert_eq!(
        twice[0], twice[1],
        "{label}: the same step answered differently"
    );
    for j in 0..STEPS {
        let tokens = tokens(j);
        step(
            &mut decode,
            &mut host,
            &tokens,
            &format!("{label}: step {j}"),
        );
    }
    for gi in [1usize, 3] {
        let got = decode
            .read_gpu_handle(&format!("s{gi}"))
            .expect("the state handle");
        assert_eq!(
            got.len(),
            LANES * WINDOW * D,
            "{label}: s{gi} holds the wrong number of values"
        );
        close(&format!("{label}: s{gi}"), &got, &host.s[gi / 2].concat());
    }
}

#[test]
fn a_batched_step_answers_what_one_lane_at_a_time_answers() {
    let _gpu = common::serialize_gpu();
    for (name, dev) in devices() {
        let (mut batched, mut host) = warm(dev, &[0, 1, 2], CAPACITY);
        let mut alone: Vec<(CompiledGraph, Host)> =
            (0..LANES).map(|b| warm(dev, &[b], CAPACITY)).collect();
        for j in 0..STEPS {
            let tokens = tokens(j);
            let all = step(
                &mut batched,
                &mut host,
                &tokens,
                &format!("{name}: batched {j}"),
            );
            for b in 0..LANES {
                let (piece, host) = &mut alone[b];
                let one = step(
                    piece,
                    host,
                    &[token(b, PROMPT + j)],
                    &format!("{name}: lane {b} alone {j}"),
                );
                let logits = &all[b * D..(b + 1) * D];
                close(
                    &format!("{name}: step {j} lane {b} batched against alone"),
                    logits,
                    &one,
                );
                assert_eq!(
                    argmax(logits),
                    argmax(&one),
                    "{name}: step {j} lane {b} picked a different token"
                );
            }
        }
    }
}

#[test]
fn the_state_survives_a_rung_growth() {
    let _gpu = common::serialize_gpu();
    for (name, dev) in devices() {
        let (mut decode, mut host) = warm(dev, &[0, 1, 2], CAPACITY);
        let mut grown = false;
        for j in 0..STEPS + 2 {
            if !grown && host.written.iter().all(|&w| w == CAPACITY) {
                let big = CAPACITY + 2;
                let mut next = compiled(chain_with(LANES, 1, true, big, true), dev);
                for gi in [0usize, 2] {
                    for plane in ["k", "v"] {
                        for b in 0..LANES {
                            let block = decode
                                .read_gpu_handle_row(
                                    &format!("{plane}{gi}"),
                                    b,
                                    (CAPACITY + 1) * HKV,
                                )
                                .expect("the old plane's lane");
                            put(
                                &mut next,
                                &format!("{plane}{gi}"),
                                b,
                                (big + 1) * HKV,
                                &block,
                            );
                        }
                    }
                }
                for gi in [1usize, 3] {
                    let block = decode
                        .read_gpu_handle(&format!("s{gi}"))
                        .expect("the old state");
                    put(&mut next, &format!("s{gi}"), 0, D, &block);
                }
                register(&mut next, true);
                host.grow(big);
                decode = next;
                grown = true;
            }
            let tokens = tokens(j);
            step(
                &mut decode,
                &mut host,
                &tokens,
                &format!("{name}: step {j}"),
            );
        }
        assert!(grown, "{name}: the cursor never reached the rung");
    }
}

#[test]
fn a_piece_hands_its_state_to_a_lane() {
    let _gpu = common::serialize_gpu();
    for (name, dev) in devices() {
        let big = CAPACITY + 2;
        let (mut piece, mut piece_host) = warm(dev, &[1], big);
        for j in 0..STEPS {
            step(
                &mut piece,
                &mut piece_host,
                &[token(1, PROMPT + j)],
                &format!("{name}: piece {j}"),
            );
        }
        let mut batched = compiled(chain_with(LANES, 1, true, big, true), dev);
        for gi in [1usize, 3] {
            put(
                &mut batched,
                &format!("s{gi}"),
                0,
                D,
                &vec![0.0; LANES * WINDOW * D],
            );
        }
        for gi in [0usize, 2] {
            for plane in ["k", "v"] {
                let block = piece
                    .read_gpu_handle(&format!("{plane}{gi}"))
                    .expect("the piece's plane");
                put(
                    &mut batched,
                    &format!("{plane}{gi}"),
                    1,
                    (big + 1) * HKV,
                    &block,
                );
            }
        }
        for gi in [1usize, 3] {
            let block = piece
                .read_gpu_handle(&format!("s{gi}"))
                .expect("the piece's state");
            put(&mut batched, &format!("s{gi}"), 1, WINDOW * D, &block);
        }
        register(&mut batched, true);
        let mut host = Host::new(LANES, big, true);
        host.hand(1, &piece_host, 0);
        for j in 0..2 {
            let empty = vec![0.0f32; D];
            let tokens = [empty.clone(), token(1, PROMPT + STEPS + j), empty];
            step(
                &mut batched,
                &mut host,
                &tokens,
                &format!("{name}: handed {j}"),
            );
        }
        for gi in [1usize, 3] {
            let all = batched
                .read_gpu_handle(&format!("s{gi}"))
                .expect("the batched state");
            assert_eq!(all.len(), LANES * WINDOW * D);
            assert!(
                all[..WINDOW * D].iter().all(|v| *v == 0.0)
                    && all[2 * WINDOW * D..].iter().all(|v| *v == 0.0),
                "{name}: handing lane 1 its state touched another lane"
            );
        }
    }
}

#[test]
fn a_chain_without_state_keeps_its_memory_and_its_planes() {
    let _gpu = common::serialize_gpu();
    // The state family adds exactly its own block and re-lays nothing: every plane keeps the
    // shape the state-free chain gave it.
    let state_free = chain_with(LANES, 1, true, CAPACITY, false);
    let mixed = chain_with(LANES, 1, true, CAPACITY, true);
    for gi in [0usize, 2] {
        for plane in ["k", "v"] {
            let name = format!("{plane}{gi}");
            assert_eq!(
                input_shape(&mixed, &name),
                input_shape(&state_free, &name),
                "{name} was re-laid for the state"
            );
        }
    }
    let blocks: Vec<Shape> = mixed
        .nodes()
        .iter()
        .filter_map(|n| match &n.op {
            Op::Input { name } if name.starts_with('s') => Some(n.shape.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(blocks, vec![sh(&[LANES, WINDOW, D]); 2]);

    for (name, dev) in devices() {
        let mut c = compiled(chain_with(LANES, 1, true, CAPACITY, false), dev);
        for gi in [0usize, 2] {
            for plane in ["k", "v"] {
                put(
                    &mut c,
                    &format!("{plane}{gi}"),
                    0,
                    (CAPACITY + 1) * HKV,
                    &vec![0.0; LANES * (CAPACITY + 1) * HKV],
                );
            }
        }
        register(&mut c, false);
        let before = c.arena_bytes();
        assert!(
            !c.register_state_feed("s1", side("snext1", true)),
            "{name}: a chain with no window layer took a state feed"
        );
        assert!(
            !c.feed_state(),
            "{name}: a step with nothing registered moved state"
        );
        assert!(
            !c.has_gpu_handle("s1"),
            "{name}: a refused feed bound a state handle"
        );
        assert_eq!(
            c.arena_bytes(),
            before,
            "{name}: a refused feed grew the arena"
        );

        // The state's slot is its own block and nothing more: two compiles of one chain that differ
        // only by the block's declared size differ by exactly that many bytes.
        assert_eq!(
            state_slot_bytes(dev, WINDOW) - state_slot_bytes(dev, 0),
            (LANES * WINDOW * D * std::mem::size_of::<f32>()) as u64,
            "{name}: the state block did not cost its own bytes of arena"
        );

        let mut host = Host::new(LANES, CAPACITY, false);
        for j in 0..STEPS {
            let tokens = tokens(j);
            step(
                &mut c,
                &mut host,
                &tokens,
                &format!("{name}: attention only {j}"),
            );
        }
    }
}

/// The state at a real model's shape — thirteen layers of six rows at 2048 values — moves whole on
/// both backends, layer by layer, and each layer's block is only its own.
#[test]
fn a_production_width_state_moves_whole() {
    let _gpu = common::serialize_gpu();
    const W: usize = 2048;
    const LAYERS: usize = 13;
    let mut g = Graph::new("wide_state");
    let mut x = g.input("x", sh(&[LANES, 1, W]));
    let mut sides = Vec::new();
    for l in 0..LAYERS {
        let s = g.input(format!("s{l}"), sh(&[LANES, WINDOW, W]));
        let full = g.concat(vec![s, x], 1, sh(&[LANES, WINDOW + 1, W]));
        sides.push(g.narrow_(full, 1, 1, WINDOW));
        let row = g.narrow_(full, 1, WINDOW, 1);
        x = g.add(x, row);
    }
    let mut outputs = vec![x];
    outputs.extend(sides);
    g.set_outputs(outputs);

    let block: Vec<f32> = (0..LANES * WINDOW * W).map(wave).collect();
    let mut want = Vec::new();
    let x0: Vec<f32> = (0..LANES * W).map(|i| wave(100_000 + i)).collect();
    let mut xv = x0.clone();
    for _ in 0..LAYERS {
        let mut next = Vec::with_capacity(block.len());
        for b in 0..LANES {
            let lane = &block[b * WINDOW * W..(b + 1) * WINDOW * W];
            next.extend_from_slice(&lane[W..]);
            next.extend_from_slice(&xv[b * W..(b + 1) * W]);
        }
        want.push(next);
        xv = xv.iter().map(|v| v * 2.0).collect();
    }

    for (name, dev) in devices() {
        let mut c = Session::new(dev).compile(g.clone());
        for l in 0..LAYERS {
            let held = format!("s{l}");
            put(&mut c, &held, 0, W, &block);
            assert!(
                c.register_state_feed(&held, 1 + l),
                "{name}: {held} took no feed"
            );
        }
        c.run(&[("x", &x0)]);
        assert!(c.feed_state(), "{name}: the state feed refused");
        for (l, expected) in want.iter().enumerate() {
            let got = c.read_gpu_handle(&format!("s{l}")).expect("the state");
            assert_eq!(got.len(), block.len(), "{name}: s{l} holds the wrong size");
            if got != *expected {
                let at = got.iter().zip(expected).position(|(a, b)| a != b).unwrap();
                panic!(
                    "{name}: s{l} differs at {at}: {} vs {}",
                    got[at], expected[at]
                );
            }
        }
    }
}

/// The arena of one chain, compiled with the state block declared `pad` rows wider than it reads.
/// Two of these differ only by the block's declared size.
fn state_slot_bytes(dev: Device, pad: usize) -> u64 {
    let mut g = Graph::new("slot");
    let mut x = g.input("x", sh(&[LANES, 1, D]));
    let s = g.input("s", sh(&[LANES, WINDOW + pad, D]));
    let held = g.narrow_(s, 1, 0, WINDOW);
    let full = g.concat(vec![held, x], 1, sh(&[LANES, WINDOW + 1, D]));
    let next = g.narrow_(full, 1, 1, WINDOW);
    let row = g.narrow_(full, 1, WINDOW, 1);
    x = g.add(x, row);
    g.set_outputs(vec![x, next]);
    Session::new(dev)
        .compile(g)
        .arena_bytes()
        .expect("the arena figure")
}
