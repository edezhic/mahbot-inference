// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **Warm-tier kernel DSL** — one scalar-expression manifest, WGSL emitters.
//!
//! The standalone **unary-activation** kernels historically re-expressed the
//! *same* scalar math by hand in each shader language and again in Rust — several
//! copies of `gelu`'s Abramowitz-&-Stegun `erf`, of the softplus stability
//! trick, of every activation. This crate makes that math a single source: each
//! activation is one [`Sx`] expression tree, and the WGSL emitters render it
//! into shader source.
//!
//! Scope is the full standalone elementwise surface — the unary activations
//! (forward), the binary elementwise ops ([`binary`]), the compare ops
//! ([`compare`]) — plus the double-word precision prelude ([`dw`]). The wgpu
//! backend's standalone `unary`/`binary`/`compare` kernels are generated from
//! here; only the fused-region kernels stay hand-written.
//!
//! Scope is deliberately the **warm tier** — the *un-fused* standalone kernels,
//! which are the fallback path (the hot path is the fused region, hand-written
//! per backend and never routed through here). So generating them costs no
//! peak performance, per the per-backend-peak-perf north star.
//!
//! Two things keep this honest:
//! * The [`eval`] interpreter walks the same [`Sx`] tree, so the manifest's math
//!   can be checked numerically against the trusted CPU backend for every
//!   [`Activation`] (see `mahbot-rlx-runtime`'s `kernel_dsl_activation_oracle` test) —
//!   an *independent* oracle, because the CPU kernel stays hand-written.
//! * The case order follows [`Activation::opcode_relu_first`] — the canonical
//!   opcode from `mahbot_rlx_ir::opcodes` — so codegen and dispatch cannot disagree.

pub mod binary;
pub mod compare;
pub mod dw;
pub mod exact;

use mahbot_rlx_ir::op::Activation;

/// A scalar `f32 → f32` expression over the single input variable `x`.
///
/// Kept intentionally small: the warm-tier activations need only arithmetic, a
/// dozen intrinsics, `clamp`, and a comparison-`select`. `Let`/`Var` give
/// named temporaries so emitted code reads like the hand-written original
/// (e.g. `gelu`'s shared polynomial term `t`).
#[derive(Debug, Clone)]
pub enum Sx {
    /// The input variable `x`.
    X,
    /// A floating-point literal.
    Lit(f32),
    /// `let <name> = <value>;` then evaluate `body` with `<name>` in scope.
    Let(&'static str, Box<Sx>, Box<Sx>),
    /// Reference a name bound by an enclosing [`Sx::Let`].
    Var(&'static str),
    Neg(Box<Sx>),
    Add(Box<Sx>, Box<Sx>),
    Sub(Box<Sx>, Box<Sx>),
    Mul(Box<Sx>, Box<Sx>),
    Div(Box<Sx>, Box<Sx>),
    Max(Box<Sx>, Box<Sx>),
    Min(Box<Sx>, Box<Sx>),
    /// `clamp(e, lo, hi)`.
    Clamp(Box<Sx>, f32, f32),
    /// A unary intrinsic call (`exp`, `tanh`, …).
    Call(Intr, Box<Sx>),
    /// `cond ? on_true : on_false`, where `cond` is `a <cmp> b`.
    Select {
        on_false: Box<Sx>,
        on_true: Box<Sx>,
        a: Box<Sx>,
        cmp: Cmp,
        b: Box<Sx>,
    },
}

/// Unary intrinsics with a canonical name per target language.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Intr {
    Exp,
    Log,
    Sqrt,
    /// `1/sqrt(x)`.
    Rsqrt,
    Tanh,
    Sin,
    Cos,
    Tan,
    Atan,
    Abs,
    Floor,
    Ceil,
    /// Round half-to-even (matches ONNX `Round` and the CPU kernel).
    Round,
    /// `sign(x)` with `sign(0) == 0`.
    Sign,
    /// Gauss error function. A **semantic** intrinsic: WGSL has no `erf`
    /// builtin, so it lowers to the Abramowitz & Stegun 7.1.26 polynomial. This
    /// is the point of the DSL — one definition, the most precise primitive the
    /// target has.
    Erf,
}

/// Comparison used by [`Sx::Select`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cmp {
    Gt,
    Ge,
    Lt,
    Le,
}

// ── Builders (keep the manifest below readable) ─────────────────────────────

fn x() -> Sx {
    Sx::X
}
fn lit(v: f32) -> Sx {
    Sx::Lit(v)
}
fn var(n: &'static str) -> Sx {
    Sx::Var(n)
}
fn let_(n: &'static str, v: Sx, body: Sx) -> Sx {
    Sx::Let(n, Box::new(v), Box::new(body))
}
fn neg(a: Sx) -> Sx {
    Sx::Neg(Box::new(a))
}
fn add(a: Sx, b: Sx) -> Sx {
    Sx::Add(Box::new(a), Box::new(b))
}
fn sub(a: Sx, b: Sx) -> Sx {
    Sx::Sub(Box::new(a), Box::new(b))
}
fn mul(a: Sx, b: Sx) -> Sx {
    Sx::Mul(Box::new(a), Box::new(b))
}
fn div(a: Sx, b: Sx) -> Sx {
    Sx::Div(Box::new(a), Box::new(b))
}
fn maxf(a: Sx, b: Sx) -> Sx {
    Sx::Max(Box::new(a), Box::new(b))
}
fn minf(a: Sx, b: Sx) -> Sx {
    Sx::Min(Box::new(a), Box::new(b))
}
fn clamp(a: Sx, lo: f32, hi: f32) -> Sx {
    Sx::Clamp(Box::new(a), lo, hi)
}
fn call(i: Intr, a: Sx) -> Sx {
    Sx::Call(i, Box::new(a))
}
fn exp(a: Sx) -> Sx {
    call(Intr::Exp, a)
}
fn log(a: Sx) -> Sx {
    call(Intr::Log, a)
}
fn tanh(a: Sx) -> Sx {
    call(Intr::Tanh, a)
}
fn absf(a: Sx) -> Sx {
    call(Intr::Abs, a)
}
fn erf(a: Sx) -> Sx {
    call(Intr::Erf, a)
}

/// `select(on_false, on_true, a cmp b)`.
fn sel(on_true: Sx, a: Sx, cmp: Cmp, b: Sx, on_false: Sx) -> Sx {
    Sx::Select {
        on_false: Box::new(on_false),
        on_true: Box::new(on_true),
        a: Box::new(a),
        cmp,
        b: Box::new(b),
    }
}

/// `sigmoid(x) = 1 / (1 + exp(-x))` (no stability clamp — matches the standalone
/// sigmoid kernel).
fn sigmoid() -> Sx {
    div(lit(1.0), add(lit(1.0), exp(neg(x()))))
}

/// `softplus(x) = max(x,0) + log(1 + exp(-|x|))` — the numerically-stable form
/// used across the hand-written kernels.
fn softplus() -> Sx {
    add(maxf(x(), lit(0.0)), log(add(lit(1.0), exp(neg(absf(x()))))))
}

// ── The manifest: one expression per activation ─────────────────────────────

/// The scalar math for `act`, defined **once**. Faithful to the current
/// hand-written kernels (same stability clamps, same A&S `erf` polynomial) so
/// generated code is a drop-in replacement, not an approximation.
pub fn activation_expr(act: Activation) -> Sx {
    match act {
        Activation::Relu => maxf(x(), lit(0.0)),
        Activation::Sigmoid => sigmoid(),
        // clamp: tanh NaNs on large |x| on some GPUs.
        Activation::Tanh => tanh(clamp(x(), -15.0, 15.0)),
        Activation::Exp => exp(x()),
        Activation::Log => log(x()),
        Activation::Sqrt => call(Intr::Sqrt, x()),
        Activation::Rsqrt => call(Intr::Rsqrt, x()),
        Activation::Neg => neg(x()),
        Activation::Abs => absf(x()),
        // gelu = 0.5·x·(1 + erf(x·√½)). Composed from the `Intr::Erf` primitive
        // rather than re-inlining the polynomial: this reuses the *single* erf
        // definition, consistent with `Activation::Erf`.
        Activation::Gelu => mul(
            mul(lit(0.5), x()),
            add(
                lit(1.0),
                erf(mul(x(), lit(std::f32::consts::FRAC_1_SQRT_2))),
            ),
        ),
        // silu(x) = x * sigmoid(x); clamp -x to avoid exp overflow.
        Activation::Silu => let_(
            "nx",
            clamp(neg(x()), -88.0, 88.0),
            div(x(), add(lit(1.0), exp(var("nx")))),
        ),
        // gelu_approx: 0.5*x*(1 + tanh(√(2/π)·(x + 0.044715 x³)))
        Activation::GeluApprox => let_(
            "x3",
            mul(mul(x(), x()), x()),
            let_(
                "inner",
                clamp(
                    mul(lit(SQRT_2_OVER_PI), add(x(), mul(lit(0.044715), var("x3")))),
                    -15.0,
                    15.0,
                ),
                mul(mul(lit(0.5), x()), add(lit(1.0), tanh(var("inner")))),
            ),
        ),
        Activation::Round => call(Intr::Round, x()),
        Activation::Sin => call(Intr::Sin, x()),
        Activation::Cos => call(Intr::Cos, x()),
        Activation::Tan => call(Intr::Tan, x()),
        Activation::Atan => call(Intr::Atan, x()),
        Activation::Recip => div(lit(1.0), x()),
        Activation::Floor => call(Intr::Floor, x()),
        Activation::Ceil => call(Intr::Ceil, x()),
        Activation::Sign => call(Intr::Sign, x()),
        Activation::Softplus => softplus(),
        // elu (alpha=1): x>0 ? x : exp(x)-1
        Activation::Elu => sel(x(), x(), Cmp::Gt, lit(0.0), sub(exp(x()), lit(1.0))),
        // erf — semantic intrinsic: the A&S 7.1.26 polynomial on WGSL (see the
        // `Intr::Erf` emitter).
        Activation::Erf => erf(x()),
        // hardswish: x * clamp(x+3, 0, 6) / 6
        Activation::HardSwish => div(mul(x(), clamp(add(x(), lit(3.0)), 0.0, 6.0)), lit(6.0)),
        // hardsigmoid: clamp(x/6 + 0.5, 0, 1)
        Activation::HardSigmoid => clamp(add(div(x(), lit(6.0)), lit(0.5)), 0.0, 1.0),
        // mish: x * tanh(softplus(x))
        Activation::Mish => let_("sp", softplus(), mul(x(), tanh(var("sp")))),
        // softsign: x / (1 + |x|)
        Activation::Softsign => div(x(), add(lit(1.0), absf(x()))),
        // logsigmoid: min(x,0) - log(1 + exp(-|x|))
        Activation::LogSigmoid => sub(minf(x(), lit(0.0)), log(add(lit(1.0), exp(neg(absf(x())))))),
    }
}

// ── Interpreter (the independent numeric oracle) ────────────────────────────

/// Evaluate `sx` at input `xv`. Mirrors the semantics the emitters target
/// (WGSL `sign(0)==0`, round-half-to-even), so `eval(activation_expr(a), x)`
/// can be checked against the CPU backend's kernel.
pub fn eval(sx: &Sx, xv: f32) -> f32 {
    fn go(sx: &Sx, xv: f32, env: &mut Vec<(&'static str, f32)>) -> f32 {
        match sx {
            Sx::X => xv,
            Sx::Lit(v) => *v,
            Sx::Var(n) => env
                .iter()
                .rev()
                .find(|(k, _)| k == n)
                .map(|(_, v)| *v)
                .unwrap_or_else(|| panic!("unbound var {n}")),
            Sx::Let(n, v, body) => {
                let vv = go(v, xv, env);
                env.push((n, vv));
                let r = go(body, xv, env);
                env.pop();
                r
            }
            Sx::Neg(a) => -go(a, xv, env),
            Sx::Add(a, b) => go(a, xv, env) + go(b, xv, env),
            Sx::Sub(a, b) => go(a, xv, env) - go(b, xv, env),
            Sx::Mul(a, b) => go(a, xv, env) * go(b, xv, env),
            Sx::Div(a, b) => go(a, xv, env) / go(b, xv, env),
            Sx::Max(a, b) => go(a, xv, env).max(go(b, xv, env)),
            Sx::Min(a, b) => go(a, xv, env).min(go(b, xv, env)),
            Sx::Clamp(a, lo, hi) => go(a, xv, env).clamp(*lo, *hi),
            Sx::Call(i, a) => {
                let v = go(a, xv, env);
                match i {
                    Intr::Exp => v.exp(),
                    Intr::Log => v.ln(),
                    Intr::Sqrt => v.sqrt(),
                    Intr::Rsqrt => 1.0 / v.sqrt(),
                    Intr::Tanh => v.tanh(),
                    Intr::Sin => v.sin(),
                    Intr::Cos => v.cos(),
                    Intr::Tan => v.tan(),
                    Intr::Atan => v.atan(),
                    Intr::Abs => v.abs(),
                    Intr::Floor => v.floor(),
                    Intr::Ceil => v.ceil(),
                    Intr::Round => v.round_ties_even(),
                    Intr::Sign => {
                        if v > 0.0 {
                            1.0
                        } else if v < 0.0 {
                            -1.0
                        } else {
                            0.0
                        }
                    }
                    // A&S 7.1.26 — matches the emitted WGSL and the CPU/GPU
                    // kernels within tolerance.
                    Intr::Erf => {
                        let s = if v >= 0.0 { 1.0 } else { -1.0 };
                        let ax = v.abs();
                        let t = 1.0 / (1.0 + 0.3275911 * ax);
                        let p = ((((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_8) * t
                            - 0.284_496_72)
                            * t
                            + 0.254_829_6)
                            * t;
                        s * (1.0 - p * (-ax * ax).exp())
                    }
                }
            }
            Sx::Select {
                on_false,
                on_true,
                a,
                cmp,
                b,
            } => {
                let av = go(a, xv, env);
                let bv = go(b, xv, env);
                let c = match cmp {
                    Cmp::Gt => av > bv,
                    Cmp::Ge => av >= bv,
                    Cmp::Lt => av < bv,
                    Cmp::Le => av <= bv,
                };
                if c {
                    go(on_true, xv, env)
                } else {
                    go(on_false, xv, env)
                }
            }
        }
    }
    go(sx, xv, &mut Vec::new())
}

/// Convenience: `eval(activation_expr(act), x)`.
pub fn eval_activation(act: Activation, xv: f32) -> f32 {
    eval(&activation_expr(act), xv)
}

/// `√(2/π)`, the constant inside the tanh of the GELU approximation
/// `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715x³)))`.
///
/// Deliberately NOT [`std::f32::consts::FRAC_2_SQRT_PI`], which is the
/// different constant `2/√π ≈ 1.128`. Using that one here makes
/// `gelu_approx(-2)` return `-0.0097` instead of `-0.0454`.
/// Matches `GC` in mahbot-rlx-cpu's `elementwise.rs`, the reference implementation.
const SQRT_2_OVER_PI: f32 = 0.797_884_6;

// ── Emitters ────────────────────────────────────────────────────────────────

fn fmt_lit(v: f32) -> String {
    if !v.is_finite() {
        return fmt_nonfinite(v);
    }
    // Shortest round-trippable decimal, always with a fractional part.
    let mut s = format!("{v:?}");
    if !s.contains('.') && !s.contains('e') {
        s.push_str(".0");
    }
    s
}

/// Emit a `±inf` literal. None of the target languages has a portable `inf`
/// token, so reinterpret the IEEE-754 f32 infinity bit pattern
/// (`0x7f800000` / `0xff800000`). A `NaN` literal in the manifest is a bug — the
/// backends have no portable spelling for it — so reject it at codegen time.
fn fmt_nonfinite(v: f32) -> String {
    assert!(
        !v.is_nan(),
        "rlxsl: NaN literals are not supported in the activation manifest"
    );
    let bits: u32 = if v > 0.0 { 0x7f80_0000 } else { 0xff80_0000 };
    format!("bitcast<f32>({bits:#010x}u)")
}

/// The WGSL spelling of an intrinsic. The rounding-sensitive ones route through
/// the helpers `exact` prepends (see [`render`]'s division note).
fn intr_name(i: Intr) -> &'static str {
    match i {
        Intr::Exp => "rlx_exp",
        Intr::Log => "rlx_log",
        Intr::Sqrt => "rlx_sqrt_rn",
        Intr::Rsqrt => "rlx_rsqrt_rn",
        Intr::Tanh => "rlx_tanh",
        Intr::Sin => "sin",
        Intr::Cos => "cos",
        Intr::Tan => "tan",
        Intr::Atan => "atan",
        Intr::Abs => "abs",
        Intr::Floor => "floor",
        Intr::Ceil => "ceil",
        // ties-to-even
        Intr::Round => "round",
        Intr::Sign => "sign",
        Intr::Erf => "erf", // never reached: `render` expands it
    }
}

/// Render `sx` to a WGSL expression. `Let` nodes append `let name = …;`
/// statements to `stmts`; the returned `String` is the trailing expression.
fn render(sx: &Sx, stmts: &mut Vec<String>) -> String {
    let go = |a: &Sx, stmts: &mut Vec<String>| render(a, stmts);
    match sx {
        Sx::X => "x".to_string(),
        Sx::Lit(v) => fmt_lit(*v),
        Sx::Var(n) => (*n).to_string(),
        Sx::Let(n, v, body) => {
            let ve = go(v, stmts);
            stmts.push(format!("let {n} = {ve};"));
            go(body, stmts)
        }
        Sx::Neg(a) => format!("(-{})", go(a, stmts)),
        Sx::Add(a, b) => format!("({} + {})", go(a, stmts), go(b, stmts)),
        Sx::Sub(a, b) => format!("({} - {})", go(a, stmts), go(b, stmts)),
        Sx::Mul(a, b) => format!("({} * {})", go(a, stmts), go(b, stmts)),
        // WGSL `/` is not correctly rounded (2.5 ULP; Metal fast math is a
        // reciprocal multiply), so `Recip`, `Sigmoid`, `Silu`, ... route through
        // the exact helper every WGSL shader prepends (`exact`).
        Sx::Div(a, b) => format!("rlx_div_rn({}, {})", go(a, stmts), go(b, stmts)),
        Sx::Max(a, b) => format!("max({}, {})", go(a, stmts), go(b, stmts)),
        Sx::Min(a, b) => format!("min({}, {})", go(a, stmts), go(b, stmts)),
        Sx::Clamp(a, lo, hi) => {
            let ae = go(a, stmts);
            format!("clamp({ae}, {}, {})", fmt_lit(*lo), fmt_lit(*hi))
        }
        Sx::Call(Intr::Erf, a) => {
            // WGSL has NO erf builtin → substitute the A&S 7.1.26 polynomial
            // expansion (the math still lives once, here). The polynomial is
            // spelled with explicit `fma`: shader compilers contract a plain
            // `a * b + c` chain differently (Chrome's WebGPU and native wgpu on
            // the same Metal GPU disagreed by up to 37 ULP in gelu), and an
            // explicit `fma` is fused everywhere.
            let ae = go(a, stmts);
            let l = fmt_lit;
            stmts.push(format!("let _ea = {ae};"));
            stmts.push("let _ex = abs(_ea);".to_string());
            stmts.push(format!(
                "let _et = rlx_div_rn({}, fma({}, _ex, {}));",
                l(1.0),
                l(0.3275911),
                l(1.0)
            ));
            stmts.push(format!(
                "let _ep = fma(fma(fma(fma({}, _et, {}), _et, {}), _et, {}), _et, {}) * _et;",
                l(1.061_405_4),
                l(-1.453_152_1),
                l(1.421_413_8),
                l(-0.284_496_72),
                l(0.254_829_6)
            ));
            format!("(sign(_ea) * fma(-_ep, rlx_exp(-(_ex * _ex)), {}))", l(1.0))
        }
        Sx::Call(i, a) => format!("{}({})", intr_name(*i), go(a, stmts)),
        Sx::Select {
            on_false,
            on_true,
            a,
            cmp,
            b,
        } => {
            let ae = go(a, stmts);
            let be = go(b, stmts);
            let op = match cmp {
                Cmp::Gt => ">",
                Cmp::Ge => ">=",
                Cmp::Lt => "<",
                Cmp::Le => "<=",
            };
            let cond = format!("({ae} {op} {be})");
            let t = go(on_true, stmts);
            let f = go(on_false, stmts);
            format!("select({f}, {t}, {cond})")
        }
    }
}

/// Render `act`'s expression to `(statements, final_expr)` in WGSL — the
/// building block for both the `switch`-style modules and per-activation
/// kernels. `statements` are the `let` temporaries; `final_expr` is the value,
/// referencing `x` and those temporaries.
pub fn emit_activation(act: Activation) -> (Vec<String>, String) {
    let mut stmts = Vec::new();
    let expr = render(&activation_expr(act), &mut stmts);
    (stmts, expr)
}

/// The body of one activation `case` (the `let` statements plus the final
/// value), *without* the surrounding `case N: { … }`. The value is bound to the
/// caller-provided `assign` target, e.g. `"return"` or `"y ="`.
pub fn emit_case_body(act: Activation, assign: &str) -> String {
    let (stmts, expr) = emit_activation(act);
    let mut out = String::new();
    for s in &stmts {
        out.push_str(s);
        out.push(' ');
    }
    out.push_str(assign);
    out.push(' ');
    out.push_str(&expr);
    out.push(';');
    out
}

/// Which canonical activation-opcode scheme the kernel switch uses.
/// `ReluFirst` = the standalone unary-activation kernel; `Region` = the `sub`
/// code a fused elementwise-region chain step carries
/// (`mahbot_rlx_ir::region_encode::activation_sub`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpcodeScheme {
    ReluFirst,
    Region,
}

/// Activations sorted by their opcode under `scheme` (`(opcode, activation)`).
fn cases(scheme: OpcodeScheme) -> Vec<(u32, Activation)> {
    let mut v: Vec<(u32, Activation)> = Activation::ALL
        .iter()
        .map(|&a| {
            let id = match scheme {
                OpcodeScheme::ReluFirst => a.opcode_relu_first(),
                OpcodeScheme::Region => mahbot_rlx_ir::region_encode::activation_sub(a),
            };
            (id, a)
        })
        .collect();
    v.sort_by_key(|(id, _)| *id);
    v
}

/// Shared body of the activation-module emitters: a WGSL `switch (op)` over the
/// activations in `scheme` order, each case binding `_y`, `default` returns `x`.
fn switch_module(
    scheme: OpcodeScheme,
    signature: &str,
    let_kw: &str,
    default_and_close: &str,
) -> String {
    let mut s = String::from(
        "// @generated by rlxsl — do not edit by hand.\n\
         // Activation math is defined once in rlxsl::activation_expr.\n",
    );
    s.push_str(signature);
    for (id, act) in cases(scheme) {
        s.push_str(&format!(
            "        case {id}u: {{ {} return _y; }} // {act:?}\n",
            emit_case_body(act, let_kw),
        ));
    }
    s.push_str(default_and_close);
    s
}

/// A complete WGSL `rlx_activation_apply(op, x)` function — the single source of
/// the activation dispatch `unary_main.wgsl` is compiled against.
pub fn wgsl_activation_module(scheme: OpcodeScheme) -> String {
    switch_module(
        scheme,
        "fn rlx_activation_apply(op: u32, x: f32) -> f32 {\n    switch op {\n",
        "let _y =",
        "        default: { return x; }\n    }\n}\n",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent reference math (std-lib), restated here so the manifest AST is
    // checked against something other than itself.
    fn erf(x: f32) -> f32 {
        let s = if x >= 0.0 { 1.0 } else { -1.0 };
        let ax = x.abs();
        let t = 1.0 / (1.0 + 0.3275911 * ax);
        let p = ((((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_8) * t - 0.284_496_72) * t
            + 0.254_829_6)
            * t;
        s * (1.0 - p * (-ax * ax).exp())
    }

    fn reference(act: Activation, x: f32) -> f32 {
        match act {
            Activation::Relu => x.max(0.0),
            Activation::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            Activation::Tanh => x.clamp(-15.0, 15.0).tanh(),
            Activation::Exp => x.exp(),
            Activation::Log => x.ln(),
            Activation::Sqrt => x.sqrt(),
            Activation::Rsqrt => 1.0 / x.sqrt(),
            Activation::Neg => -x,
            Activation::Abs => x.abs(),
            Activation::Gelu => 0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2)),
            Activation::Silu => x / (1.0 + (-x).exp()),
            Activation::GeluApprox => {
                let inner = (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).clamp(-15.0, 15.0);
                0.5 * x * (1.0 + inner.tanh())
            }
            Activation::Round => x.round_ties_even(),
            Activation::Sin => x.sin(),
            Activation::Cos => x.cos(),
            Activation::Tan => x.tan(),
            Activation::Atan => x.atan(),
            Activation::Recip => 1.0 / x,
            Activation::Floor => x.floor(),
            Activation::Ceil => x.ceil(),
            Activation::Sign => {
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }
            Activation::Softplus => x.max(0.0) + (1.0 + (-x.abs()).exp()).ln(),
            Activation::Elu => {
                if x > 0.0 {
                    x
                } else {
                    x.exp() - 1.0
                }
            }
            Activation::Erf => erf(x),
            Activation::HardSwish => x * (x + 3.0).clamp(0.0, 6.0) / 6.0,
            Activation::HardSigmoid => (x / 6.0 + 0.5).clamp(0.0, 1.0),
            Activation::Mish => x * (x.max(0.0) + (1.0 + (-x.abs()).exp()).ln()).tanh(),
            Activation::Softsign => x / (1.0 + x.abs()),
            Activation::LogSigmoid => x.min(0.0) - (1.0 + (-x.abs()).exp()).ln(),
        }
    }

    #[test]
    fn eval_matches_reference_math() {
        // Domain-safe inputs (positive for log/sqrt/rsqrt, nonzero for recip).
        for &act in &Activation::ALL {
            for k in 0..40 {
                let base = -2.0 + 4.0 * (k as f32) / 39.0;
                let x = match act {
                    Activation::Log | Activation::Sqrt | Activation::Rsqrt => base.abs() + 0.3,
                    Activation::Recip => {
                        if base.abs() < 0.3 {
                            0.5
                        } else {
                            base
                        }
                    }
                    _ => base,
                };
                let got = eval_activation(act, x);
                let want = reference(act, x);
                let err = (got - want).abs() / want.abs().max(1.0);
                assert!(
                    err < 1e-6,
                    "{act:?} at x={x}: eval={got} reference={want} err={err:e}"
                );
            }
        }
    }

    #[test]
    fn as_forward_is_near_f32_exact() {
        // Pin the manifest's numerical accuracy: the A&S 7.1.26 forward must
        // stay within a few f32 ULPs of libm truth (measured ~5e-7). This is
        // the real precision guard — the 5e-3 parity tolerance elsewhere exists
        // only to absorb cross-vendor GPU intrinsic differences, and would NOT
        // catch a coarser polynomial here.
        let true_erf = |x: f64| mahbot_rlx_libm::erf(x);
        let true_gelu = |x: f64| 0.5 * x * (1.0 + true_erf(x / std::f64::consts::SQRT_2));
        let (mut e_erf, mut e_gelu) = (0.0f64, 0.0f64);
        let mut x = -6.0f64;
        while x <= 6.0 {
            let xf = x as f32;
            e_erf = e_erf.max((eval_activation(Activation::Erf, xf) as f64 - true_erf(x)).abs());
            e_gelu =
                e_gelu.max((eval_activation(Activation::Gelu, xf) as f64 - true_gelu(x)).abs());
            x += 0.002;
        }
        assert!(e_erf < 2e-6, "erf abs error {e_erf:e} exceeds 2e-6");
        assert!(
            e_gelu < 2e-6,
            "gelu forward abs error {e_gelu:e} exceeds 2e-6"
        );
    }

    #[test]
    fn emitters_cover_all_activations_and_look_right() {
        for &act in &Activation::ALL {
            let body = emit_case_body(act, "let _y =");
            assert!(!body.is_empty());
            assert!(body.contains("_y ="));
        }
        let r = OpcodeScheme::ReluFirst;
        assert!(wgsl_activation_module(r).contains("rlx_rsqrt_rn(x)"));
        // Every case + a default must be present.
        assert_eq!(wgsl_activation_module(r).matches("case ").count(), 29);
    }

    /// Every generated WGSL module must actually parse + validate in naga — the
    /// real compile check for the wgpu path (previously only the `dw` prelude was
    /// validated). Exercises forward under both opcode schemes.
    #[test]
    fn wgsl_modules_validate_in_naga() {
        let validate = |module: &str, call: &str| {
            // The modules call the numeric helpers; a shader prepends one set
            // once — exact by default, fast under mahbot-rlx-wgpu's `set_fast_math`.
            for helpers in [
                exact::wgsl_numeric_helpers(),
                exact::wgsl_fast_numeric_helpers(),
            ] {
                let src = format!(
                    "{helpers}{module}\n\
                 @group(0) @binding(0) var<storage, read_write> o: array<f32>;\n\
                 @compute @workgroup_size(1)\n\
                 fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
                 {call}\n}}\n"
                );
                let m = naga::front::wgsl::parse_str(&src)
                    .unwrap_or_else(|e| panic!("generated WGSL failed to parse: {e:?}\n{src}"));
                naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                )
                .validate(&m)
                .unwrap_or_else(|e| panic!("generated WGSL failed validation: {e:?}"));
            }
        };
        for scheme in [OpcodeScheme::ReluFirst, OpcodeScheme::Region] {
            validate(
                &wgsl_activation_module(scheme),
                "o[gid.x] = rlx_activation_apply(gid.x, o[gid.x]);",
            );
        }
        validate(
            &binary::wgsl_binary_module(),
            "o[gid.x] = rlx_binary_apply(gid.x, o[gid.x], o[gid.x]);",
        );
        validate(
            &compare::wgsl_compare_module(),
            "o[gid.x] = rlx_compare_apply(gid.x, o[gid.x], o[gid.x]);",
        );
    }

    /// A non-finite literal (e.g. a clamp bound of ±∞) must render as a valid
    /// WGSL token, never the bare `inf`/`NaN` that would fail to compile.
    #[test]
    fn non_finite_literals_emit_valid_tokens() {
        let clamp_inf = Sx::Clamp(Box::new(Sx::X), f32::NEG_INFINITY, f32::INFINITY);
        let mut stmts = Vec::new();
        let expr = render(&clamp_inf, &mut stmts);
        // Both bounds must take the bit-pattern path, never a bare `inf` decimal
        // literal (the `0x…u` masks prove fmt_lit didn't fall through; a truly
        // invalid token would also fail naga below).
        assert!(
            expr.contains("0x7f800000u") && expr.contains("0xff800000u"),
            "did not emit ±inf via bit pattern: {expr}"
        );
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> o: array<f32>;\n\
             @compute @workgroup_size(1)\n\
             fn main(@builtin(global_invocation_id) g: vec3<u32>) {{\n\
             let x = o[g.x]; o[g.x] = {expr};\n}}\n"
        );
        let m = naga::front::wgsl::parse_str(&src).expect("inf-literal WGSL parses");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .expect("inf-literal WGSL validates");
    }

    #[test]
    #[should_panic(expected = "NaN literals")]
    fn nan_literal_is_rejected() {
        let mut stmts = Vec::new();
        let _ = render(&Sx::Lit(f32::NAN), &mut stmts);
    }
}
