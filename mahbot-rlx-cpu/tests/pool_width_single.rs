// RLX — versatile ML compiler and runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A one-worker pool runs RLX's parallel entry points inline — the path a
//! process with no usable pool (Rayon could not build one) also takes.
//!
//! The pool is process-wide and created once, so the width must be requested before
//! anything else creates it: every test here asks for 1 before touching the pool.
//!
//! Model-free and device-free, so this target runs in the routine suite — the width-1
//! execution is not left to the hand-run circle.

#[test]
fn a_single_worker_runs_the_parallel_entry_points_inline() {
    mahbot_rlx_ir::env::set("RLX_WORKERS", "1");
    assert_eq!(mahbot_rlx_cpu::pool::num_threads(), 1);
    assert!(!mahbot_rlx_cpu::pool::should_parallelize(1 << 20));

    // `par_for`'s single-chunk path is covered by `pool.rs`'s unit tests; this
    // is `par_range`'s own `num_threads() <= 1` guard.
    let seen = std::sync::atomic::AtomicUsize::new(0);
    mahbot_rlx_cpu::pool::par_range(4, |_| {
        seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    });
    assert_eq!(seen.load(std::sync::atomic::Ordering::Relaxed), 4);
}

/// The two half-weight GEMMs dispatch straight from the thunk hot path, and at
/// width 1 they run their rows inline — the arm no other test reaches, since
/// the library's own GEMM tests run at whatever width the machine has. Both
/// shapes are covered (`m == 1` is the split-K shape a single worker folds into
/// one row) and checked against the f32 GEMM over the same widened weights.
#[test]
fn a_single_worker_runs_the_half_gemms_inline() {
    use mahbot_rlx_cpu::blas::{sgemm, sgemm_bf16_rhs, sgemm_f16_rhs};
    fn worst(want: &[f32], got: &[f32]) -> f32 {
        want.iter()
            .zip(got)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }
    mahbot_rlx_ir::env::set("RLX_WORKERS", "1");
    assert_eq!(mahbot_rlx_cpu::pool::num_threads(), 1);
    // `m == 1` is the split-K shape, which a single worker must fold into one
    // row; `m > 1` is the row-per-chunk shape.
    for &(m, k, n) in &[(1usize, 128usize, 64usize), (3, 96, 40)] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1)
            .collect();
        let w: Vec<f32> = (0..k * n)
            .map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.1)
            .collect();
        let bf16: Vec<u16> = w.iter().map(|&x| (x.to_bits() >> 16) as u16).collect();
        let f16: Vec<u16> = w
            .iter()
            .map(|&x| half::f16::from_f32(x).to_bits())
            .collect();
        let mut want = vec![0f32; m * n];
        let mut got = vec![0f32; m * n];

        let widened: Vec<f32> = bf16
            .iter()
            .map(|&b| f32::from_bits((b as u32) << 16))
            .collect();
        sgemm(&a, &widened, &mut want, m, k, n);
        sgemm_bf16_rhs(&a, &bf16, &mut got, m, k, n);
        assert!(
            worst(&want, &got) < 1e-4,
            "bf16 gemm {m}x{k}x{n} at width 1: {:?} vs {:?}",
            got,
            want
        );

        let widened: Vec<f32> = f16
            .iter()
            .map(|&b| half::f16::from_bits(b).to_f32())
            .collect();
        sgemm(&a, &widened, &mut want, m, k, n);
        sgemm_f16_rhs(&a, &f16, &mut got, m, k, n);
        assert!(
            worst(&want, &got) < 1e-4,
            "f16 gemm {m}x{k}x{n} at width 1: {:?} vs {:?}",
            got,
            want
        );
    }
}

/// **The dispatch at one worker**, which is the part no other test reaches: the two
/// quantised routes' arithmetic is pinned elsewhere at both executions
/// (`gguf_matmul::tests::the_packed_single_row_route_is_width_independent` and
/// `gguf_tiled::tests::every_stripe_count_lands_the_same_columns`, the latter over
/// `stripes` 1 and 3), but both of those call the kernels directly. What a one-worker
/// process actually asks for is decided one level up, in `gguf_matmul_bt`: this holds that
/// a single row takes the packed arm and walks it one row after another, and that a
/// multi-row shape is still admitted to the tiled route with one stripe.
///
/// A host whose tiled route refuses the shape — a portable run or no vendor BLAS — says so
/// and checks the single-row half alone.
#[test]
fn a_single_worker_takes_the_packed_and_the_tiled_route_one_after_another() {
    use mahbot_rlx_cpu::gguf_matmul::gguf_matmul_bt;
    use mahbot_rlx_ir::quant::QuantScheme;

    // The shipped arm's route switches: an ambient one would change which route the call
    // takes, and the counters below would then describe another route.
    let _q4k = mahbot_rlx_ir::env::scoped("RLX_Q4K_EXACT_GEMV", "0");
    let _q8_0 = mahbot_rlx_ir::env::scoped("RLX_Q8_0_EXACT_GEMV", "0");
    let _reproducible = mahbot_rlx_ir::env::scoped("RLX_REPRODUCIBLE", "0");
    let _tiled = mahbot_rlx_ir::env::scoped("RLX_GGUF_TILED_BLAS", "1");
    mahbot_rlx_ir::env::set("RLX_WORKERS", "1");
    assert_eq!(mahbot_rlx_cpu::pool::num_threads(), 1);
    // Seven tiles at the narrowest width the models ship, so the tiled call runs the tile
    // loop rather than a single tile.
    const K: usize = 1024;
    const N: usize = 3200;
    let x: Vec<f32> = (0..K).map(|i| (i as f32 * 0.007).cos()).collect();

    for (ggml, scheme) in [
        (mahbot_rlx_gguf::GgmlType::Q4K, QuantScheme::GgufQ4K),
        (mahbot_rlx_gguf::GgmlType::Q8_0, QuantScheme::GgufQ8_0),
    ] {
        let w: Vec<f32> = (0..K * N).map(|i| (i as f32 * 0.013).sin()).collect();
        let packed = mahbot_rlx_gguf::quantize(&w, ggml).expect("pack the weight");

        let (pooled, sequential) = mahbot_rlx_cpu::routing::single_row_routes();
        let mut single = vec![0f32; N];
        gguf_matmul_bt(&x, &packed, &mut single, 1, K, N, scheme);
        let (pooled_after, sequential_after) = mahbot_rlx_cpu::routing::single_row_routes();
        assert_eq!(
            pooled_after, pooled,
            "{ggml:?}: one worker walked a single-row multiply across the pool"
        );
        // The eight-bit arm is compiled on aarch64 only; elsewhere the same call reaches
        // the generic row GEMV, which is width-independent too but is not this counter.
        if scheme == QuantScheme::GgufQ4K || mahbot_rlx_cpu::routing::SINGLE_ROW_ROUTE_COMPILED {
            assert!(
                sequential_after > sequential,
                "{ggml:?}: one worker did not walk the single-row multiply one row \
                 after another"
            );
        }

        let Some(why) = mahbot_rlx_cpu::routing::tiled_refusal(2, K, N, scheme) else {
            // A zero second activation row must multiply to zero, which is the tiled
            // route's scatter landing every column it owns.
            let mut two_x = vec![0f32; 2 * K];
            two_x[..K].copy_from_slice(&x);
            let mut two = vec![0f32; 2 * N];
            let before = mahbot_rlx_cpu::routing::tiled_routes();
            gguf_matmul_bt(&two_x, &packed, &mut two, 2, K, N, scheme);
            let after = mahbot_rlx_cpu::routing::tiled_routes();
            assert_eq!(
                after.0, before.0,
                "{ggml:?}: one worker walked a tiled stripe across the pool"
            );
            assert!(
                after.1 > before.1,
                "{ggml:?}: one worker did not walk the tiled stripes one after another"
            );
            assert!(
                two[N..].iter().all(|&v| v == 0.0),
                "{ggml:?}: a zero activation row did not multiply to zero"
            );
            assert!(
                two[..N].iter().any(|v| *v != 0.0),
                "{ggml:?}: the tiled route landed no column"
            );
            continue;
        };
        eprintln!("{ggml:?}: the tiled route refuses this shape ({why})");
    }
}
