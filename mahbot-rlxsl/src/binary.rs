// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **Binary elementwise op manifest** — one definition per [`BinaryOp`].
//! Sibling of the unary-activation manifest in the crate root.
//!
//! * **Pow.** The CPU oracle is Rust `f32::powf`, which returns a signed result
//!   for a negative base with an integer exponent (`(-2)³ = -8`) and `NaN` only
//!   for a negative base with a genuinely fractional exponent. WGSL `pow` is
//!   `exp(b·log(a))`, which is `NaN` for *any* negative base — so bare `pow(a,b)`
//!   was wrong (e.g. `x³` on signed x in VITS/GELU). This manifest emits the
//!   sign-corrected form.
//! * **Bitwise / shift width.** The CPU oracle casts through `i64`; WGSL has no
//!   64-bit integer, so the emitter narrows to `i32` — the one unavoidable
//!   narrowing, and it only bites values that don't fit in `i32`.
//!
//! [`eval_binary`] is the interpreter oracle (checked against the CPU backend in
//! `mahbot-rlx-runtime`), and [`emit_binary`] renders the same op set as WGSL.

use mahbot_rlx_ir::op::BinaryOp;

/// Evaluate `op(a, b)` with the semantics the CPU backend defines (Rust
/// `powf`/`%`/`atan2`, `i64` bitwise) — the oracle the emitted kernels target.
pub fn eval_binary(op: BinaryOp, a: f32, b: f32) -> f32 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Max => a.max(b),
        BinaryOp::Min => a.min(b),
        BinaryOp::Pow => a.powf(b),
        BinaryOp::Mod => a % b, // Rust `%` == C `fmod` (sign of dividend)
        BinaryOp::BitAnd => ((a as i64) & (b as i64)) as f32,
        BinaryOp::BitOr => ((a as i64) | (b as i64)) as f32,
        BinaryOp::BitXor => ((a as i64) ^ (b as i64)) as f32,
        BinaryOp::Shl => ((a as i64) << (b as i64)) as f32,
        BinaryOp::Shr => ((a as i64) >> (b as i64)) as f32,
        BinaryOp::Atan2 => a.atan2(b),
    }
}

// ── Per-language spellings ───────────────────────────────────────────────────

/// WGSL's only signed integer, for bitwise/shift reinterpret (32-bit: the
/// language has no 64-bit integer).
fn int_cast(e: &str) -> String {
    format!("i32({e})")
}

/// Cast an integer expression back to `f32`.
fn float_cast(e: &str) -> String {
    format!("f32({e})")
}

/// The shift-amount operand. WGSL requires an unsigned RHS for `<<`/`>>`.
fn shift_amt(e: &str) -> String {
    format!("u32({e})")
}

/// Exact `fmod` for WGSL, which has none. `a - b * trunc(a / b)` is wrong
/// once the quotient outgrows 24 bits — `-42166.227 % 0.000107623026` came out
/// `3.0e-3` against the oracle's `-9.6e-5`, sign and all. This is C's
/// shift-subtract: take off the largest `|b|·2^k` not above the remainder
/// until it is below `|b|`. `t` is `|b|`'s mantissa under the remainder's
/// exponent field, halved if that overshoots — no `frexp`/`ldexp`. Each
/// `t ≤ x < 2t`, so every subtraction is
/// exact (Sterbenz), and the loop runs at most once per binade (≤ 277).
/// NaN, infinite and zero operands are found from the bits: under MoltenVK a
/// float test like `!(y > 0.0)` let `2 % NaN` through as `2`. An infinite
/// divisor needs no case: the loop never runs and `a` comes back. The NaN is
/// built from a runtime value: a constant NaN is a shader-creation error in
/// Chrome (Tint), though naga accepts it.
const WGSL_FMOD: &str = "\
fn rlx_fmod(a: f32, b: f32) -> f32 {
    let y = abs(b);
    var x = abs(a);
    let ua = bitcast<u32>(x);
    let ub = bitcast<u32>(y);
    if (ua >= 0x7f800000u || ub > 0x7f800000u || ub == 0u) { return bitcast<f32>((ua & 0u) | 0x7fc00000u); }
    for (var i = 0u; i < 280u && x >= y; i++) {
        var t = bitcast<f32>((bitcast<u32>(y) & 0x007fffffu) | (bitcast<u32>(x) & 0x7f800000u));
        if (t > x) { t = t * 0.5; }
        x = x - t;
    }
    return select(x, -x, (bitcast<u32>(a) & 0x80000000u) != 0u);
}
";

/// `pow(a, b)` matching Rust `f32::powf`. WGSL `pow` is `NaN` for a negative
/// base, so emit the sign-corrected form (`(stmts, "_pw")`).
fn pow_expr() -> (Vec<String>, String) {
    (
        vec![
            "var _pw: f32;".to_string(),
            "let _rb = round(b);".to_string(),
            "if (a >= 0.0 || abs(b - _rb) >= 1e-4) { _pw = pow(a, b); }".to_string(),
            "else { let _pm = pow(abs(a), _rb); _pw = select(_pm, -_pm, (i32(_rb) & 1) != 0); }"
                .to_string(),
        ],
        "_pw".to_string(),
    )
}

/// The scalar math for `op` as `(statements, expr)` — the building block for
/// the `rlx_binary_apply` switch. `statements` are `let` temporaries (only Pow
/// needs them); `expr` is the value.
pub fn emit_binary(op: BinaryOp) -> (Vec<String>, String) {
    let simple = |e: String| (Vec::new(), e);
    let bit = |sym: &str| float_cast(&format!("{} {sym} {}", int_cast("a"), int_cast("b")));
    match op {
        BinaryOp::Add => simple("a + b".to_string()),
        BinaryOp::Sub => simple("a - b".to_string()),
        BinaryOp::Mul => simple("a * b".to_string()),
        BinaryOp::Div => simple("rlx_div_rn(a, b)".to_string()),
        BinaryOp::Max => simple("max(a, b)".to_string()),
        BinaryOp::Min => simple("min(a, b)".to_string()),
        BinaryOp::Pow => pow_expr(),
        BinaryOp::Mod => simple("rlx_fmod(a, b)".to_string()),
        BinaryOp::BitAnd => simple(bit("&")),
        BinaryOp::BitOr => simple(bit("|")),
        BinaryOp::BitXor => simple(bit("^")),
        BinaryOp::Shl => simple(float_cast(&format!(
            "{} << {}",
            int_cast("a"),
            shift_amt("b")
        ))),
        BinaryOp::Shr => simple(float_cast(&format!(
            "{} >> {}",
            int_cast("a"),
            shift_amt("b")
        ))),
        BinaryOp::Atan2 => simple("atan2(a, b)".to_string()),
    }
}

// ── Emitters ─────────────────────────────────────────────────────────────────

/// Shared body of the `*_binary_module` emitters: a WGSL `switch (op)` over
/// every [`BinaryOp`] in opcode order, each `case` returning the op's value.
fn binary_switch(signature: &str, default_close: &str) -> String {
    let mut s = String::from(
        "// @generated by rlxsl::binary — do not edit by hand.\n\
         // Binary-op math is defined once in rlxsl::binary::emit_binary.\n",
    );
    s.push_str(signature);
    for op in BinaryOp::ALL {
        let id = op.opcode();
        let (stmts, expr) = emit_binary(op);
        let pre = if stmts.is_empty() {
            String::new()
        } else {
            format!("{} ", stmts.join(" "))
        };
        s.push_str(&format!(
            "        case {id}u: {{ {pre}return {expr}; }} // {op:?}\n"
        ));
    }
    s.push_str(default_close);
    s
}

/// WGSL `rlx_binary_apply(op, a, b)` — single source for wgpu's `binary` kernel.
pub fn wgsl_binary_module() -> String {
    let switch = binary_switch(
        "fn rlx_binary_apply(op: u32, a: f32, b: f32) -> f32 {\n    switch op {\n",
        "        default: { return 0.0; }\n    }\n}\n",
    );
    format!("{switch}{WGSL_FMOD}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent Rust reference (the CPU-backend semantics), restated so the
    /// interpreter is checked against something other than itself.
    fn reference(op: BinaryOp, a: f32, b: f32) -> f32 {
        match op {
            BinaryOp::Add => a + b,
            BinaryOp::Sub => a - b,
            BinaryOp::Mul => a * b,
            BinaryOp::Div => a / b,
            BinaryOp::Max => a.max(b),
            BinaryOp::Min => a.min(b),
            BinaryOp::Pow => a.powf(b),
            BinaryOp::Mod => a % b,
            BinaryOp::BitAnd => ((a as i64) & (b as i64)) as f32,
            BinaryOp::BitOr => ((a as i64) | (b as i64)) as f32,
            BinaryOp::BitXor => ((a as i64) ^ (b as i64)) as f32,
            BinaryOp::Shl => ((a as i64) << (b as i64)) as f32,
            BinaryOp::Shr => ((a as i64) >> (b as i64)) as f32,
            BinaryOp::Atan2 => a.atan2(b),
        }
    }

    #[test]
    fn eval_matches_reference_including_negative_base_pow() {
        // Operand ranges chosen per op so the *oracle itself* is well-defined:
        // shifts need a non-negative, < 63 amount (Rust panics otherwise, as
        // would the CPU backend); the arithmetic ops span sign and fraction.
        let arith = [-3.0f32, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0, 4.0];
        let ints = [-8.0f32, -3.0, -1.0, 0.0, 1.0, 3.0, 7.0, 255.0];
        let shifts = [0.0f32, 1.0, 2.0, 3.0, 5.0, 8.0];
        for &op in &BinaryOp::ALL {
            let (avs, bvs): (&[f32], &[f32]) = match op {
                BinaryOp::Shl | BinaryOp::Shr => (&ints, &shifts),
                BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => (&ints, &ints),
                _ => (&arith, &arith),
            };
            for &a in avs {
                for &b in bvs {
                    let got = eval_binary(op, a, b);
                    let want = reference(op, a, b);
                    if got.is_nan() {
                        assert!(want.is_nan(), "{op:?}({a},{b}): eval NaN but ref {want}");
                    } else {
                        let err = (got - want).abs() / want.abs().max(1.0);
                        assert!(err < 1e-6, "{op:?}({a},{b}): eval={got} ref={want}");
                    }
                }
            }
        }
        // The headline drift: negative base, integer exponent stays signed/real.
        assert_eq!(eval_binary(BinaryOp::Pow, -2.0, 2.0), 4.0);
        assert_eq!(eval_binary(BinaryOp::Pow, -2.0, 3.0), -8.0);
        assert!(eval_binary(BinaryOp::Pow, -2.0, 2.5).is_nan());
    }

    #[test]
    fn every_language_emits_all_ops() {
        let m = wgsl_binary_module();
        assert_eq!(
            m.matches("case ").count(),
            BinaryOp::ALL.len(),
            "case count"
        );
        assert!(m.contains("rlx_binary_apply") && m.contains("default"));
        // Sign-corrected pow: bare `pow` NaNs on a negative base.
        assert!(m.contains("select(_pm, -_pm"));
        // 32-bit bitwise: WGSL has no 64-bit integer.
        assert!(m.contains("i32(a)"));
    }
}
