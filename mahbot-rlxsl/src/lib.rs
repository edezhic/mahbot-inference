// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **Warm-tier kernel DSL** — one scalar-expression manifest, WGSL emitters.
//!
//! Each activation is one [`Sx`] expression tree and the emitters render it to
//! shader source, so the math exists once instead of in every shader language.
//! Scope is the standalone (un-fused) elementwise surface — activations,
//! [`binary`], [`compare`] — plus the double-word prelude ([`dw`]).
//!
//! The [`eval`] interpreter walks the same tree, so the manifest is checkable
//! numerically against the hand-written CPU kernel, and the case order follows
//! [`Activation::opcode_relu_first`] so codegen and dispatch cannot disagree.

pub mod binary;
pub mod compare;
pub mod dw;
pub mod exact;

use mahbot_rlx_ir::op::Activation;

/// A scalar `f32 → f32` expression over the single input variable `x`. `Let`/`Var`
/// give named temporaries so emitted code reads like the hand-written original.
#[derive(Debug, Clone)]
pub enum Sx {
    X,
    Lit(f32),
    /// `let <name> = <value>;` then evaluate `body` with `<name>` in scope.
    Let(&'static str, Box<Sx>, Box<Sx>),
    /// A name bound by an enclosing [`Sx::Let`].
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

/// Unary intrinsics, one canonical name per target language.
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
    /// Round half-to-even, matching ONNX `Round` and the CPU kernel.
    Round,
    /// `sign(x)`, with `sign(0) == 0`.
    Sign,
    /// Gauss error function — a **semantic** intrinsic: WGSL has no `erf` builtin,
    /// so it lowers to the Abramowitz & Stegun 7.1.26 polynomial.
    Erf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cmp {
    Gt,
    Ge,
    Lt,
    Le,
}

// ── Builders ────────────────────────────────────────────────────────────────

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

fn sel(on_true: Sx, a: Sx, cmp: Cmp, b: Sx, on_false: Sx) -> Sx {
    Sx::Select {
        on_false: Box::new(on_false),
        on_true: Box::new(on_true),
        a: Box::new(a),
        cmp,
        b: Box::new(b),
    }
}

/// `1 / (1 + exp(-x))`, with no stability clamp, matching the standalone kernel.
fn sigmoid() -> Sx {
    div(lit(1.0), add(lit(1.0), exp(neg(x()))))
}

/// `max(x,0) + log(1 + exp(-|x|))` — the stable form the hand-written kernels use.
fn softplus() -> Sx {
    add(maxf(x(), lit(0.0)), log(add(lit(1.0), exp(neg(absf(x()))))))
}

// ── The manifest: one expression per activation ─────────────────────────────

/// The scalar math for `act`, defined **once** — same stability clamps and the same
/// A&S `erf` polynomial as the hand-written kernels, so generated code is a
/// drop-in replacement.
pub fn activation_expr(act: Activation) -> Sx {
    match act {
        Activation::Relu => maxf(x(), lit(0.0)),
        Activation::Sigmoid => sigmoid(),
        Activation::Tanh => tanh(clamp(x(), -15.0, 15.0)),
        Activation::Exp => exp(x()),
        Activation::Log => log(x()),
        Activation::Sqrt => call(Intr::Sqrt, x()),
        Activation::Rsqrt => call(Intr::Rsqrt, x()),
        Activation::Neg => neg(x()),
        Activation::Abs => absf(x()),
        // gelu = 0.5·x·(1 + erf(x·√½)), from `Intr::Erf` so the polynomial is not
        // re-inlined.
        Activation::Gelu => mul(
            mul(lit(0.5), x()),
            add(
                lit(1.0),
                erf(mul(x(), lit(std::f32::consts::FRAC_1_SQRT_2))),
            ),
        ),
        Activation::Silu => let_(
            "nx",
            clamp(neg(x()), -88.0, 88.0),
            div(x(), add(lit(1.0), exp(var("nx")))),
        ),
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
        Activation::Elu => sel(x(), x(), Cmp::Gt, lit(0.0), sub(exp(x()), lit(1.0))),
        Activation::Erf => erf(x()),
        Activation::HardSwish => div(mul(x(), clamp(add(x(), lit(3.0)), 0.0, 6.0)), lit(6.0)),
        Activation::HardSigmoid => clamp(add(div(x(), lit(6.0)), lit(0.5)), 0.0, 1.0),
        Activation::Mish => let_("sp", softplus(), mul(x(), tanh(var("sp")))),
        Activation::Softsign => div(x(), add(lit(1.0), absf(x()))),
        Activation::LogSigmoid => sub(minf(x(), lit(0.0)), log(add(lit(1.0), exp(neg(absf(x())))))),
    }
}

// ── Interpreter (the independent numeric oracle) ────────────────────────────

/// Evaluate `sx` at `xv`, with the semantics the emitters target (WGSL
/// `sign(0)==0`, round-half-to-even).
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

pub fn eval_activation(act: Activation, xv: f32) -> f32 {
    eval(&activation_expr(act), xv)
}

/// `√(2/π)`, the constant inside the tanh of the GELU approximation. Deliberately
/// NOT [`std::f32::consts::FRAC_2_SQRT_PI`], which is `2/√π ≈ 1.128` and would make
/// `gelu_approx(-2)` return `-0.0097` instead of `-0.0454`.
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

/// Emit a `±inf` literal as the IEEE-754 bit pattern (`0x7f800000` / `0xff800000`):
/// no target language has a portable `inf` token. A `NaN` literal is a bug and is
/// rejected at codegen time.
fn fmt_nonfinite(v: f32) -> String {
    assert!(
        !v.is_nan(),
        "rlxsl: NaN literals are not supported in the activation manifest"
    );
    let bits: u32 = if v > 0.0 { 0x7f80_0000 } else { 0xff80_0000 };
    format!("bitcast<f32>({bits:#010x}u)")
}

/// The WGSL spelling of an intrinsic; the rounding-sensitive ones route through the
/// helpers `exact` prepends.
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
        Intr::Round => "round",
        Intr::Sign => "sign",
        Intr::Erf => "erf", // never reached: `render` expands it
    }
}

/// Render `sx` to a WGSL expression. `Let` nodes append `let name = …;` to `stmts`;
/// the returned `String` is the trailing expression.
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
        // WGSL `/` is not correctly rounded (2.5 ULP; Metal fast math is a reciprocal
        // multiply), so these route through the exact helper every shader prepends.
        Sx::Div(a, b) => format!("rlx_div_rn({}, {})", go(a, stmts), go(b, stmts)),
        Sx::Max(a, b) => format!("max({}, {})", go(a, stmts), go(b, stmts)),
        Sx::Min(a, b) => format!("min({}, {})", go(a, stmts), go(b, stmts)),
        Sx::Clamp(a, lo, hi) => {
            let ae = go(a, stmts);
            format!("clamp({ae}, {}, {})", fmt_lit(*lo), fmt_lit(*hi))
        }
        Sx::Call(Intr::Erf, a) => {
            // WGSL has NO erf builtin → the A&S 7.1.26 polynomial, spelled with
            // explicit `fma`: compilers contract a plain `a * b + c` differently
            // (Chrome's WebGPU and native wgpu disagreed by up to 37 ULP in gelu).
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

/// Render `act`'s expression to `(statements, final_expr)` — the building block for
/// both the `switch`-style modules and per-activation kernels.
pub fn emit_activation(act: Activation) -> (Vec<String>, String) {
    let mut stmts = Vec::new();
    let expr = render(&activation_expr(act), &mut stmts);
    (stmts, expr)
}

/// The body of one activation `case` — the `let` statements plus the final value,
/// *without* the surrounding `case N: { … }`, bound to `assign`.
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

/// Which canonical opcode scheme the switch uses: `ReluFirst` for the standalone
/// unary kernel, `Region` for the `sub` code a fused region chain step carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpcodeScheme {
    ReluFirst,
    Region,
}

/// Activations sorted by opcode under `scheme`.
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

/// Shared body of the activation-module emitters: a WGSL `switch (op)` in `scheme`
/// order, each case binding `_y`, `default` returning `x`.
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

/// A complete WGSL `rlx_activation_apply(op, x)` function — the activation dispatch
/// `unary_main.wgsl` is compiled against.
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

    // Independent reference math, restated so the manifest AST is checked against
    // something other than itself.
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
        for &act in &Activation::ALL {
            for k in 0..40 {
                let base = -2.0 + 4.0 * (k as f32) / 39.0;
                let x = match act {
                    Activation::Log | Activation::Sqrt | Activation::Rsqrt => base.abs() + 0.3,
                    Activation::Recip if base.abs() < 0.3 => 0.5,
                    _ => base,
                };
                let (got, want) = (eval_activation(act, x), reference(act, x));
                let err = (got - want).abs() / want.abs().max(1.0);
                assert!(err < 1e-6, "{act:?} at x={x}: {got} vs {want} ({err:e})");
            }
        }
    }

    #[test]
    fn as_forward_is_near_f32_exact() {
        // The A&S 7.1.26 forward must stay within a few f32 ULPs of libm truth
        // (~5e-7). This is the real precision guard: the 5e-3 cross-vendor parity
        // tolerance would not catch a coarser polynomial.
        let true_erf = mahbot_rlx_libm::erf;
        let true_gelu = |x: f64| 0.5 * x * (1.0 + true_erf(x / std::f64::consts::SQRT_2));
        let (mut e_erf, mut e_gelu) = (0.0f64, 0.0f64);
        for i in 0..6000 {
            let x = -6.0 + (i as f64) * 0.002;
            let xf = x as f32;
            let (erf_x, gelu_x) = (
                eval_activation(Activation::Erf, xf),
                eval_activation(Activation::Gelu, xf),
            );
            e_erf = e_erf.max((erf_x as f64 - true_erf(x)).abs());
            e_gelu = e_gelu.max((gelu_x as f64 - true_gelu(x)).abs());
        }
        assert!(e_erf < 2e-6, "erf abs error {e_erf:e}");
        assert!(e_gelu < 2e-6, "gelu forward abs error {e_gelu:e}");
    }

    #[test]
    fn wgsl_modules_validate_in_naga() {
        let validate = |module: &str, call: &str| {
            // The modules call the numeric helpers; a shader prepends one set once —
            // exact by default, fast under mahbot-rlx-wgpu's `set_fast_math`.
            let (exact_h, fast_h) = (
                exact::wgsl_numeric_helpers(),
                exact::wgsl_fast_numeric_helpers(),
            );
            for helpers in [exact_h, fast_h] {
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

    #[test]
    fn non_finite_literals_emit_valid_tokens() {
        let clamp_inf = Sx::Clamp(Box::new(Sx::X), f32::NEG_INFINITY, f32::INFINITY);
        let mut stmts = Vec::new();
        let expr = render(&clamp_inf, &mut stmts);
        let ok = expr.contains("0x7f800000u") && expr.contains("0xff800000u");
        assert!(ok, "did not emit ±inf via bit pattern: {expr}");
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> o: array<f32>;\n\
             @compute @workgroup_size(1)\n\
             fn main(@builtin(global_invocation_id) g: vec3<u32>) {{\n\
             let x = o[g.x]; o[g.x] = {expr};\n}}\n"
        );
        naga::front::wgsl::parse_str(&src).expect("inf-literal WGSL parses");
    }

    #[test]
    #[should_panic(expected = "NaN literals")]
    fn nan_literal_is_rejected() {
        let mut stmts = Vec::new();
        let _ = render(&Sx::Lit(f32::NAN), &mut stmts);
    }
}
