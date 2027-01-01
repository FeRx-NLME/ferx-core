//! `PkNum` — the small numeric interface a closed-form PK solution needs, so a
//! single generic implementation serves both the scalar prediction (`T = f64`)
//! and its exact sensitivities (`T = Dual2<N>`, or the plan-recording type
//! `parser::kernel_jit::Tr`). The same source is monomorphised for each numeric type.

use super::dual2::Dual2;
use crate::math::PortableMath;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Size above which a dual's arithmetic is called out of line rather than inlined at every
/// use. A wide dual's operation is a loop over tens to hundreds of lanes, far more work
/// than a call, while inlining it into every closed form, event walk and ODE step was most
/// of the binary (#486); narrow duals — small models' hot path — stay inlined. Decided
/// per type at compile time from `size_of::<Self>()`, so nested duals are covered too.
/// The narrow duals' operations are `#[inline]` hints, not `#[inline(always)]`: forcing them
/// into every kernel made LLVM's optimisation of the recorders most of the crate's compile
/// time (610 s vs 298 s for the lib, and 84 vs 37 MB of text, measured on #2093).
pub const OUTLINE_BYTES: usize = 256;

/// Direction count from which a dual is outlined whatever its size: every `N ≥ 8` bucket
/// serves a rare wide fit, and inlining its lane loops cost 4–7 MB of binary per
/// instantiation where the outlined copy costs ~0.5 MB (measured on the release binary,
/// #2093 review). Below it, [`OUTLINE_BYTES`] decides.
pub const OUTLINE_DIRECTIONS: usize = 8;

/// Whether a dual with `n` directions and `size` bytes runs its arithmetic out of line.
pub const fn outlined(n: usize, size: usize) -> bool {
    n >= OUTLINE_DIRECTIONS || size > OUTLINE_BYTES
}

/// The largest `|x|` over `xs`, or `NaN` when any is `NaN` — the fold behind every
/// [`PkNum::jet_max_abs`] override, so a `NaN` jet fails the comparison it feeds rather than
/// being discarded by `f64::max`.
pub fn nan_max_abs(xs: impl IntoIterator<Item = f64>) -> f64 {
    xs.into_iter().fold(
        0.0_f64,
        |m, x| {
            if x.is_nan() || m.is_nan() {
                f64::NAN
            } else {
                m.max(x.abs())
            }
        },
    )
}

/// An `f64` analysis the generic code runs on values ([`PkNum::host`]): a decision, or a
/// quantity it uses without differentiating through it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum HostFn {
    /// The spectral form of a linear ODE segment's generator
    /// (`ode::linear::spectral_analysis`).
    Spectral,
    /// A partial-pivoted LU factorization of the values (`sens::linsolve::lu_factor_host`).
    LuFactor,
    /// `[a.rem_euclid(b), a.div_euclid(b)]` of the model language's `mod`: the value and the
    /// quotient its jet `a′ − q·b′` is built with.
    RemEuclid,
    /// The shape `k` of the Weibull with mean 1 and variance `ω` (#1716): the root the
    /// density kernel then refines by Newton steps over its own type.
    WeibullShape,
    /// The shape `α` of the Fréchet with mean 1 and variance `ω` (#1716), as [`Self::WeibullShape`].
    FrechetShape,
    /// The shape `m` of the scaled chi (Nakagami) with mean 1 and variance `ω` (#1716), as
    /// [`Self::WeibullShape`].
    NakagamiShape,
    /// The quantile of a random-effect density (`eta_density::quantile`), refined as
    /// [`Self::WeibullShape`].
    DensityQuantile,
    /// The derivatives of one order of a normal orthant probability's log (`stats::orthant`).
    LnOrthant,
}

impl HostFn {
    /// Every analysis, by index (a native call passes the index).
    pub(crate) const ALL: [HostFn; 8] = [
        HostFn::Spectral,
        HostFn::LuFactor,
        HostFn::RemEuclid,
        HostFn::WeibullShape,
        HostFn::FrechetShape,
        HostFn::NakagamiShape,
        HostFn::DensityQuantile,
        HostFn::LnOrthant,
    ];
    /// Exhaustive on purpose: a new analysis does not compile until it has an index (and
    /// [`Self::compute`] an arm), so it cannot be added half-wired.
    pub(crate) fn index(self) -> u16 {
        match self {
            HostFn::Spectral => 0,
            HostFn::LuFactor => 1,
            HostFn::RemEuclid => 2,
            HostFn::WeibullShape => 3,
            HostFn::FrechetShape => 4,
            HostFn::NakagamiShape => 5,
            HostFn::DensityQuantile => 6,
            HostFn::LnOrthant => 7,
        }
    }
    pub(crate) fn from_index(i: u16) -> HostFn {
        Self::ALL[i as usize]
    }
    /// Drop from a call what enters the value of nothing, which a recording need not run: the
    /// derivatives of `stats::orthant`.
    pub(crate) fn value_only(self, args: &mut [f64]) {
        if self == HostFn::LnOrthant {
            crate::stats::orthant::value_only(args);
        }
    }
    /// Run the analysis on `args`' values into `out` — or reuse the result of the same
    /// analysis on the same bits: one point's generator is analysed by its `f64` prediction and
    /// by every derivative layout of its gradient, and the analyses are pure.
    pub(crate) fn run(self, args: &[f64], out: &mut Vec<f64>) {
        use std::cell::RefCell;
        thread_local! {
            /// The last few analyses: `(f, argument bits, result)`, most recent last.
            static MEMO: RefCell<Vec<(HostFn, Vec<u64>, Vec<f64>)>> =
                const { RefCell::new(Vec::new()) };
        }
        const KEEP: usize = 8;
        // A hit copies the stored result straight into `out`; a miss reuses the evicted entry's
        // buffers. Neither allocates once the memo is full.
        let hit = MEMO.with(|m| {
            let m = m.borrow();
            m.iter()
                .rev()
                .find(|(g, bits, _)| {
                    *g == self
                        && bits.len() == args.len()
                        && bits.iter().zip(args).all(|(b, a)| *b == a.to_bits())
                })
                .map(|(_, _, res)| {
                    out.clear();
                    out.extend_from_slice(res);
                })
                .is_some()
        });
        if hit {
            return;
        }
        self.compute(args, out);
        MEMO.with(|m| {
            let mut m = m.borrow_mut();
            let (mut bits, mut res) = if m.len() == KEEP {
                let (_, b, r) = m.remove(0);
                (b, r)
            } else {
                (Vec::new(), Vec::new())
            };
            bits.clear();
            bits.extend(args.iter().map(|a| a.to_bits()));
            res.clear();
            res.extend_from_slice(out);
            m.push((self, bits, res));
        });
    }

    fn compute(self, args: &[f64], out: &mut Vec<f64>) {
        match self {
            HostFn::Spectral => crate::ode::linear::spectral_analysis(args, out),
            HostFn::LuFactor => crate::sens::linsolve::lu_factor_host(args, out),
            HostFn::RemEuclid => {
                out.clear();
                out.push(args[0].rem_euclid(args[1]));
                out.push(args[0].div_euclid(args[1]));
            }
            HostFn::WeibullShape | HostFn::FrechetShape | HostFn::NakagamiShape => {
                out.clear();
                out.push(crate::stats::eta_density::implied_shape_root(self, args[0]));
            }
            HostFn::DensityQuantile => {
                out.clear();
                out.push(crate::stats::eta_density::quantile::quantile_root(args));
            }
            HostFn::LnOrthant => {
                out.clear();
                out.extend(crate::stats::orthant::ln_orthant_tensor(args));
            }
        }
    }
}

/// A function of several numbers whose gradient has a closed formula ([`PkNum::by_gradient`]).
pub trait ByGradient {
    /// The function on plain numbers.
    fn value(&self, x: &[f64]) -> f64;
    /// Its gradient at `x`, where it has the value `value`.
    fn gradient<T: PkNum>(&self, x: &[T], value: T) -> Vec<T>;
}

/// A scalar function given by its own jet: value and first four derivatives at a point
/// (`JetFn::jet`). A recording type (#2786) records `f(x)` as one primitive whose `k`-th
/// derivative is the jet's entry `k`; every other type lifts the jet ([`PkNum::jet_unary`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum JetFn {
    /// `−log Φ(x)` (the probit record term).
    NegLogNormCdf,
    /// `ln(1 + eˣ)` (the logit record term, the softplus activation).
    Softplus,
    /// `Φ(x)`, the standard normal CDF (the model language's `pnorm`).
    Pnorm,
    /// `tanh(x)` (an activation).
    Tanh,
    /// `1/(1 + e⁻ˣ)` (the sigmoid activation).
    Logistic,
    /// `log Φ(x)` (the M3 censored row's likelihood).
    LogNormCdf,
    /// The inverse Mills ratio `φ(x)/Φ(x)` (the M3 censored row's curvature).
    InvMills,
    /// `eˣ − 1` (an interval-censored record's probability).
    ExpM1,
    /// `(eˣ − 1)/x`, through its removable point (`ode::linear::exprel_k`).
    Exprel,
    /// `ln Γ(x)` (`[lnΓ, ψ, ψ′, ψ″, ψ‴]`).
    LnGamma,
    /// `ln(1 + x)` (a random-effect density's log-terms, #1716).
    Ln1p,
    /// `atan x` (the Cauchy CDF, #1716).
    Atan,
    /// `ln(1 + x)/x`, through its removable point (`ln(1 + λu)/λ = u·lnrel(λu)`, #1716).
    Lnrel,
    /// `ln K₁(x)`, the modified Bessel function of the second kind (the NIG density, #1716).
    LnBesselK1,
    /// `Φ⁻¹(p)`, the standard normal quantile (a Gaussian copula's scores, #1716).
    NormInvCdf,
}

impl JetFn {
    /// `[f, f′, f″, f‴, f⁗]` at `x`.
    pub(crate) fn jet(self, x: f64) -> [f64; 5] {
        match self {
            #[cfg(feature = "survival")]
            JetFn::NegLogNormCdf => crate::categorical::neg_log_normal_cdf_jet(x),
            // Only the binary endpoint's probit link builds it.
            #[cfg(not(feature = "survival"))]
            JetFn::NegLogNormCdf => [f64::NAN; 5],
            JetFn::Softplus => crate::stats::special::softplus_jet(x),
            JetFn::Pnorm => crate::stats::special::pnorm_jet(x),
            JetFn::Tanh => crate::stats::special::tanh_jet(x),
            JetFn::Logistic => crate::stats::special::logistic_jet(x),
            JetFn::LogNormCdf => crate::stats::special::log_normal_cdf_jet(x),
            JetFn::InvMills => crate::stats::special::inv_mills_jet(x),
            JetFn::ExpM1 => {
                let e = x.pexp();
                [x.pexp_m1(), e, e, e, e]
            }
            JetFn::Exprel => std::array::from_fn(|m| crate::ode::linear::exprel_k(x, m)),
            JetFn::LnGamma => {
                use crate::stats::special as sp;
                [
                    sp::ln_gamma(x),
                    sp::digamma(x),
                    sp::trigamma(x),
                    sp::tetragamma(x),
                    sp::pentagamma(x),
                ]
            }
            JetFn::Ln1p => crate::stats::special::ln1p_jet(x),
            JetFn::Atan => crate::stats::special::atan_jet(x),
            JetFn::Lnrel => crate::stats::special::lnrel_jet(x),
            JetFn::LnBesselK1 => crate::stats::special::ln_bessel_k1_jet(x),
            JetFn::NormInvCdf => crate::stats::special::norm_inv_cdf_jet(x),
        }
    }
    /// Exhaustive on purpose: a new function does not compile until it has an index and a
    /// [`Self::jet`] arm, which is its derivative rule — there is no jet-free `JetFn`.
    pub(crate) const fn index(self) -> u8 {
        match self {
            JetFn::NegLogNormCdf => 0,
            JetFn::Softplus => 1,
            JetFn::Pnorm => 2,
            JetFn::Tanh => 3,
            JetFn::Logistic => 4,
            JetFn::LogNormCdf => 5,
            JetFn::InvMills => 6,
            JetFn::ExpM1 => 7,
            JetFn::Exprel => 8,
            JetFn::LnGamma => 9,
            JetFn::Ln1p => 10,
            JetFn::Atan => 11,
            JetFn::Lnrel => 12,
            JetFn::LnBesselK1 => 13,
            JetFn::NormInvCdf => 14,
        }
    }
    /// Every function, in index order (see the test pinning it to [`Self::index`]).
    pub(crate) const ALL: [JetFn; 15] = [
        JetFn::NegLogNormCdf,
        JetFn::Softplus,
        JetFn::Pnorm,
        JetFn::Tanh,
        JetFn::Logistic,
        JetFn::LogNormCdf,
        JetFn::InvMills,
        JetFn::ExpM1,
        JetFn::Exprel,
        JetFn::LnGamma,
        JetFn::Ln1p,
        JetFn::Atan,
        JetFn::Lnrel,
        JetFn::LnBesselK1,
        JetFn::NormInvCdf,
    ];
    /// The function of [`Self::index`] `i`.
    pub(crate) const fn from_index(i: u8) -> JetFn {
        Self::ALL[i as usize]
    }
}

/// A comparison of two values, for [`PkNum::br_cmp`]: IEEE's ordered comparisons, and `Ne`,
/// which holds when either side is `NaN` (Rust's `!=`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BranchCmp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl BranchCmp {
    /// `a cc b`, as Rust's operators decide it.
    #[inline(always)]
    pub fn holds(self, a: f64, b: f64) -> bool {
        match self {
            BranchCmp::Lt => a < b,
            BranchCmp::Le => a <= b,
            BranchCmp::Gt => a > b,
            BranchCmp::Ge => a >= b,
            BranchCmp::Eq => a == b,
            BranchCmp::Ne => a != b,
        }
    }
}

// ── Divided differences of the exponential, for the 1–3 compartment closed forms ─────────────
//
// Every closed form is a sum of per-mode terms in `e^{−λt}`; where two rates meet (`KA` at a
// disposition rate, a rate at 0) a term's quotient becomes 0/0. Each helper below is ONE smooth
// function through that point, built on `exprel` — so it has no confluence branch, no
// cancellation next to it, and exact derivatives of every order the number type carries.

/// `(1 − e^{−x})/x`, with its limit `1` at `x = 0`: `exprel(−x)`, carried through the derivative
/// orders the type observes (as `ode::linear` decides them).
pub fn one_minus_exp_rel<T: PkNum>(x: T) -> T {
    let orders = if x.is_constant() {
        0
    } else if T::JET_ORDER == 0 {
        4
    } else {
        T::JET_ORDER
    };
    (-x).exprel(orders)
}

/// `base + Σ αₜ·xₜ·yₜ`, left to right: one entry of a weighted Gram sum such as the FOCEI
/// `H̃ = Ω⁻¹ + Σ_j α_j g_j g_jᵀ`.
#[inline]
pub fn wsum3<T: PkNum>(base: f64, terms: impl Iterator<Item = (T, T, T)>) -> T {
    let mut s = T::from_f64(base);
    for (a, x, y) in terms {
        s = s + a * x * y;
    }
    s
}

/// `ln Σₜ e^{xₜ}` (`terms` non-empty), shifted by the terms' largest — recorded, with no
/// derivative: the sum is invariant to it.
pub fn log_sum_exp<T: PkNum>(terms: &[T]) -> T {
    let mx = terms[1..]
        .iter()
        .fold(terms[0], |m, &x| T::select_if(BranchCmp::Gt, x, m, x, m))
        .value_only();
    let one = T::from_f64(1.0);
    mx + wsum3(0.0, terms.iter().map(|&x| (one, (x - mx).exp(), one))).ln()
}

/// The Bateman function `(e^{−a·t} − e^{−b·t})/(b − a)`, and `t·e^{−a·t}` at `a = b`:
/// `t·e^{−lo·t}·(1 − e^{−(hi−lo)·t})/((hi−lo)·t)` over the ordered rates. Symmetric in `a, b`;
/// the order is a selection a recording re-makes on every evaluation (not a branch), and keeps
/// both factors in range (`e^{−lo·t}` the larger exponential).
pub fn bateman<T: PkNum>(a: T, b: T, t: T) -> T {
    let lo = T::select_if(BranchCmp::Lt, a, b, a, b);
    let hi = T::select_if(BranchCmp::Lt, a, b, b, a);
    t * (-(lo * t)).exp() * one_minus_exp_rel((hi - lo) * t)
}

/// `1/(1 − e^{−x·ii})`: the steady-state accumulation of a mode decaying at `x` dosed every
/// `ii`, with no cancellation at small `x·ii`. `0` off the domain `x > 0` (a non-physical rate);
/// a `NaN` rate gives `NaN`.
pub fn ss_factor<T: PkNum>(x: T, ii: f64) -> T {
    if x.br_cmp_c(BranchCmp::Le, 0.0) {
        return T::from_f64(0.0);
    }
    let xi = x * T::from_f64(ii);
    T::from_f64(1.0) / (xi * one_minus_exp_rel(xi))
}

/// The steady-state Bateman function `Σₙ B(a, b, t + n·ii)`, `= (e^{−a·t}·s(a) −
/// e^{−b·t}·s(b))/(b − a)` with `s` = [`ss_factor`], written `s(b)·(B(a,b,t) +
/// e^{−a·t}·s(a)·B(a,b,ii))`: positive terms, one smooth function through `a = b`.
pub fn bateman_ss<T: PkNum>(a: T, b: T, t: T, ii: f64) -> T {
    let tail = (-(a * t)).exp() * ss_factor(a, ii) * bateman(a, b, T::from_f64(ii));
    ss_factor(b, ii) * (bateman(a, b, t) + tail)
}

#[allow(private_bounds)]
pub trait PkNum:
    Copy
    // Every implementor is a plain numeric value type (`f64`, `Dual2`, the recorders' types)
    // that borrows nothing, so `'static` costs nothing and lets a `PkNum` be boxed behind a
    // trait object — how `crate::ode::solver::make_stepper` hands the shared integration
    // drivers whichever stepper the method selects.
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + RecHooks
{
    /// Whether this type carries a second-order (Hessian) jet. `false` for `f64` and the
    /// first-order types, `true` for `Dual2`. Lets a caller
    /// skip building a Hessian it would discard (e.g. `tvcov_init_state` on the inner walk).
    const SECOND_ORDER: bool;
    /// Whether every derivative this type carries is of total order ≤ 2 in its inputs, so a
    /// function of a few intermediates may be replaced by its second-order Taylor polynomial
    /// in them without changing any jet (the adjoint's PK-space closed form,
    /// `sens::ode_adjoint`). `false` unless an implementor opts in; a type whose taped or
    /// nested parts differentiate a second-order jet again must not.
    const TAYLOR2_EXACT: bool = false;
    /// The highest total derivative order this type can observe of a function it is
    /// evaluated through — its own jet's order, plus one for each tape that differentiates
    /// it again. A function of a few intermediates may be replaced by its Taylor polynomial
    /// of this order in them without changing anything the type carries (the adjoint's
    /// PK-space lift, `sens::ode_adjoint`). `0` for a plain number.
    const JET_ORDER: usize = 0;
    /// Whether this value carries no derivative at all (no jet, no tape), so a function of
    /// it may be evaluated on `f64` and lifted with [`Self::from_f64`]. Conservative:
    /// `false` unless an implementor can tell cheaply.
    #[inline]
    fn is_constant(self) -> bool {
        false
    }
    /// Whether `self` and `other` are the same number bit for bit (value and every jet entry),
    /// for a type that carries no tape; `None` for one that can, whose results a caller must
    /// recompute rather than reuse (a reused result drops the tape records the recomputation
    /// writes). Keys the exact linear path's reuse of a Padé approximant: a deterministic
    /// function of equal bits gives equal bits.
    #[inline]
    fn same_bits_untaped(&self, _other: &Self) -> Option<bool> {
        None
    }
    /// Lift a constant into the numeric type (zero derivatives for duals).
    fn from_f64(x: f64) -> Self;
    /// Seed dual dimension `dim` as an independent variable at value `x`. `f64`
    /// carries no derivatives, so it ignores `dim` and behaves like `from_f64`.
    fn var(x: f64, dim: usize) -> Self;
    /// The value, **only** when it is a plain number: `Some` for every non-recording type and
    /// for a recording type's constants, `None` for a value the recording type (#2786) holds
    /// as depending on an input. A recording must never read such a value, and this is the one
    /// place the trait says so: there is no `val()` on `PkNum`. Code that cannot decide
    /// without it decides through the branch API instead (`br_cmp`, `br_cmp_c`, `br_abs_lt`,
    /// `br_is_nan`, `select_if`), or reads it with `NonRecRead::plain` inside an
    /// `!T::RECORDS_BRANCHES` arm.
    fn nonrec_val(self) -> Option<f64>;
    /// `exp`.
    fn exp(self) -> Self;
    /// `ln`.
    fn ln(self) -> Self;
    /// `sqrt`.
    fn sqrt(self) -> Self;
    /// `self^e` (binary power; the bytecode `Op::Pow`).
    fn pow(self, e: Self) -> Self;
    /// `|self|`.
    fn abs(self) -> Self;
    /// `inv_logit(self) = 1/(1+e^{−x})` (logistic sigmoid).
    fn inv_logit(self) -> Self;
    /// `logit(self) = ln(x/(1−x))`.
    fn logit(self) -> Self;
    /// `cos` (3-cpt trigonometric cubic root solve).
    fn cos(self) -> Self;
    /// `sin` (the model language's, #2720): its jet lifted from the value, which a
    /// recording type (#2786) records as one primitive instead.
    fn sin(self) -> Self;
    /// `acos` (3-cpt trigonometric cubic root solve).
    fn acos(self) -> Self;
    /// Lower-clamp the value to `lo` (branch on `.val()`), used by the bytecode
    /// VM to reproduce the `Op::Ln`/`Op::Sqrt` domain guards (`v.max(lo)`) before
    /// the transcendental call. For duals the clamped region is flat (zero jet).
    fn guard_floor(self, lo: f64) -> Self;
    /// `ln Γ(self)` (log-gamma). The transit absorption forcing's `ln Γ(n + 1)`
    /// constant rides this on the analytic ODE sensitivity path, so for the dual
    /// types it must carry 1st/2nd-order derivatives (digamma/trigamma) (#430).
    fn ln_gamma(self) -> Self;
    /// `f` on the values of `args`: outputs that are constants of the computation (no
    /// derivative flows through them). A recording type (#2786) records a call that runs `f`
    /// again on every evaluation.
    fn host(f: HostFn, args: &[Self]) -> Vec<Self>;
    /// `Dᵏ ln Pr(x)[along…]` of a normal orthant probability (`stats::orthant`), `k` the number
    /// of directions.
    fn ln_orthant(
        structure: crate::stats::orthant::Structure, m: usize, x: &[Self], along: &[Vec<Self>],
    ) -> Self {
        crate::stats::orthant::taylor(structure, m, x, along)
    }
    /// `ln Φ(x)`, its derivative `h = φ/Φ` and `a = x + h`, which below zero is far smaller than
    /// either. As `h′ = −h·a` and `a′ = 1 − h·a`, a dual number has all from its base's, with one
    /// evaluation of `Φ` whatever the order.
    fn ln_cdf(self) -> [Self; 3] {
        let h = self.jet_k(JetFn::LogNormCdf, 1);
        [self.jet_k(JetFn::LogNormCdf, 0), h, self + h]
    }
    /// `f(x)` of a function given by its value on plain numbers and the formula of its gradient
    /// ([`ByGradient`]): a dual number takes the value and the gradient on its base, so the value
    /// is computed once whatever the order. `NaN` on every other type.
    fn by_gradient<F: ByGradient>(_f: &F, _x: &[Self]) -> Self {
        Self::from_f64(f64::NAN)
    }
    /// `f(self)` for a function given by its jet ([`JetFn`]): the jet lifted, on every type
    /// but a recording one (#2786), which records one primitive.
    fn jet_unary(self, f: JetFn) -> Self;
    /// `f⁽ᵏ⁾(self)`, the `k`-th derivative of a jet function, as a function of `self`: the
    /// jet shifted by `k` and lifted (`NaN` past the fourth derivative), on every type but a
    /// recording one, which records one primitive. What a nested dual over a recording type
    /// builds [`Self::jet_unary`]'s chain rule from.
    fn jet_k(self, f: JetFn, k: u8) -> Self;
    /// The value as a constant: no derivative.
    fn value_only(self) -> Self;
    /// `m = ⌊self / step⌋` (`step > 0`) as an `f64`, **with the two comparisons that make it
    /// the floor** (`self ≥ m·step`, `self < (m+1)·step`) decided through the branch API: a
    /// recording type (#2786) guards them, so the integer follows the value on every
    /// evaluation. The one way to turn a recorded value into a whole-number count.
    fn br_floor_div(self, step: f64) -> f64;
    /// `exprel(z) = (e^z − 1)/z` at `self`, through the derivative orders the type carries
    /// (`orders`, as `ode::linear` decides them): the spectral propagation's `φ(λ, Δ)/Δ`. A
    /// recording type (#2786) records it as one primitive.
    fn exprel(self, orders: usize) -> Self;
    /// The regularized incomplete gamma `P(self, x)`, or `Q = 1 − P` when `upper`
    /// (`stats::special::regularized_gamma_p` / `_q`). A recording type (#2786) records it
    /// as one primitive rather than its value-dependent iteration.
    #[inline]
    fn gamma_pq(self, x: Self, upper: bool) -> Self {
        crate::stats::special::gamma_pq_g(self, x, upper)
    }
    /// The transit flip-flop series `S(self, y) = ₁F₁(1; self + 1; −y)`, for `self > 0` and
    /// any finite `y`: the factor that carries the transit closed form past the absorption
    /// rate (#3258). A recording type (#2786) records it as one primitive rather than its
    /// value-dependent summation.
    #[inline]
    fn transit_series(self, y: Self) -> Self {
        crate::stats::special::transit_series_g(self, y)
    }
    /// Whether every **derivative** component is finite — the gradient, and the Hessian
    /// block when the type carries one. Says nothing about `val`, which a
    /// caller checks separately.
    ///
    /// Exists because value-finiteness and jet-finiteness genuinely come apart (#1204). A
    /// dual's jets carry higher powers of the same quantities its value carries linearly:
    /// `recip` scales the gradient by `1/x²` and the Hessian by `1/x³`, and integrating
    /// `u' = p·u` gives `∂u/∂p = t·u` and `∂²u/∂p² = t²·u`. So a state can sit at a finite
    /// `7.2e303` with a gradient of `1.4e306` and a Hessian that has already overflowed to
    /// `inf`/`NaN` — a solve that reports success, returns finite predictions, and hands
    /// FOCEI a non-finite gradient.
    ///
    /// `f64` carries no jets and so is vacuously `true`; the guard that consumes this is
    /// therefore inert on the prediction path and only ever fires on a dual instantiation
    /// (see `crate::ode::solver`'s escalation guard for why that asymmetry is deliberate).
    fn jets_finite(self) -> bool;
    /// `self cc other` on the values, for a branch the code takes on them. The recording
    /// type (#2786) turns it into a guard its compiled plan re-evaluates, so a branch that
    /// would go the other way records another variant instead of being baked in.
    fn br_cmp(self, cc: BranchCmp, other: Self) -> bool;
    /// [`Self::br_cmp`] against a literal.
    fn br_cmp_c(self, cc: BranchCmp, c: f64) -> bool;
    /// `base + self cc c` on the values, for a branch (see [`Self::br_cmp`]): a time shifted
    /// by a parameter, such as a dose's lagged arrival `t_dose + lag` against a time.
    fn br_shift_cmp(self, base: f64, cc: BranchCmp, c: f64) -> bool;
    /// Whether this type records its branches (a recording type, #2786), so code that
    /// decides on an `f64` it derived from a parameter must decide through the branch API
    /// instead. `false` for every number type: their decisions stay as they are.
    const RECORDS_BRANCHES: bool = false;
    /// `|self| < tol` on the value, for a branch (see [`Self::br_cmp`]).
    fn br_abs_lt(self, tol: f64) -> bool;
    /// `|self − other| < tol` on the values, for a branch (see [`Self::br_cmp`]).
    fn br_absdiff_lt(self, other: Self, tol: f64) -> bool;
    /// `if x cc y { a } else { b }` on the values, as a selection rather than a branch: a
    /// recording type (#2786) records it, so the choice is made again on every evaluation —
    /// for a condition that changes inside the code it records (a time window inside an ODE
    /// step), where a branch's guard would fail.
    fn select_if(cc: BranchCmp, x: Self, y: Self, a: Self, b: Self) -> Self;
    /// Whether the value is `NaN`, for a branch (see [`Self::br_cmp`]).
    fn br_is_nan(self) -> bool;
    /// The largest absolute **derivative** component — gradient, and the Hessian block when
    /// the type carries one; `0.0` for `f64`. Like [`jets_finite`](Self::jets_finite) it
    /// ignores `val`.
    ///
    /// For a check that has to hold in every component, not just the value: the exact linear
    /// propagator (#852) reads `A` off differences of the RHS, and a cancellation can wipe a
    /// derivative component while the value survives intact, so its self-check compares the
    /// jets of `f(x)` and `A·x + b` too, against a scale built from these magnitudes.
    ///
    /// Provided, returning `0.0`, so adding it did not break an implementor outside this
    /// crate. That default is only correct for a jet-free type; every dual in this crate
    /// overrides it. An external type cannot reach the exact propagator (only a parser-certified
    /// spec does, and that runs on this crate's types), so the default cannot weaken its check.
    fn jet_max_abs(self) -> f64 {
        0.0
    }
    /// `φ(self)` for a scalar function known through its value and first two derivatives
    /// at `self.val()` (`v = φ(x)`, `d1 = φ′(x)`, `d2 = φ″(x)`): the special functions the
    /// likelihood needs (e.g. `log Φ` for M3 rows) and a residual variance as a function of
    /// the prediction. Exact to second order on every dual and tape type.
    ///
    /// Provided, as the second-order Taylor polynomial in `δ = self − self.val()` (value `0`,
    /// `self`'s jet), so an implementor outside this crate keeps compiling (#2093 review): it is
    /// exact for every type tracking at most second derivatives, which every external `PkNum`
    /// predating this member is. Every type in this crate overrides it.
    fn lift2(self, v: f64, d1: f64, d2: f64) -> Self;
    /// [`Self::lift2`] with the third derivative `d3 = φ‴` too, for types that carry a
    /// nested dual over a differentiable base (`sens::jet::DualT`): their
    /// `φ″` factor needs its own derivative. The default drops `d3`, which is exact for
    /// every type tracking fewer orders.
    #[inline]
    fn lift3(self, v: f64, d1: f64, d2: f64, _d3: f64) -> Self {
        self.lift2(v, d1, d2)
    }
    /// [`Self::lift3`] with the fourth derivative `d4 = φ⁗` too, for the covariance step's
    /// nested jet (`sens::jet::DualT` over `DualT` over the recording type), which carries
    /// four orders: a Laplace exact-anchor R-matrix differentiates `∂²f/∂η²` twice more.
    /// The default drops `d4`, which is exact for every type tracking fewer orders.
    #[inline]
    fn lift4(self, v: f64, d1: f64, d2: f64, d3: f64, _d4: f64) -> Self {
        self.lift3(v, d1, d2, d3)
    }
}

/// The hooks only the recording type (`kernel_jit::Tr`, #2786) overrides, with the no-op or
/// plain-value default every other number type keeps. A supertrait of [`PkNum`] kept
/// crate-private, so the public trait is arithmetic, branches and selections only.
pub trait RecHooks: Sized {
    /// Whether the generic ODE driver may be instantiated over this type. It reads values
    /// (`plain`) and a recording reaches it only through [`Self::ode_segment`], which records
    /// the segment as a call; a type that records but has no such rule (a nested dual over a
    /// recording) must not be integrated. The driver's entry point asserts this in a `const`
    /// block, so instantiating it over such a type is a compile error, not a run-time failure.
    const ODE_DRIVER_OK: bool = true;
    /// One adaptive ODE segment, for a recording type (#2786) that records it as a call the
    /// solver's driver runs at run time; `None` — the generic integration — for every number
    /// type. `auto` is the driver's auto-switch state.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn ode_segment(
        _rhs: &dyn Fn(&[Self], &[Self], Self, &mut [Self]), _u0: &[Self], _t_span: (f64, f64),
        _params: &[Self], _saveat: &[f64], _interp_at: &[f64],
        _opts: &crate::ode::OdeSolverOptions, _auto: &mut dyn std::any::Any,
    ) -> Option<(Vec<crate::ode::SolPointG<Self>>, Vec<crate::ode::SolPointG<Self>>)> {
        None
    }
    /// `⌊self⌋` as a constant (no derivative): a recording type (#2786) records it, so it
    /// follows the value on every evaluation.
    fn floor_c(self) -> Self
    where
        Self: PkNum;
    /// `⌈self⌉` as a constant (see [`Self::floor_c`]).
    fn ceil_c(self) -> Self
    where
        Self: PkNum;
    /// `self` rounded half away from zero, as a constant (see [`Self::floor_c`]).
    fn round_c(self) -> Self
    where
        Self: PkNum;
    /// The next ODE segment's span is `[t0, t1]`, times that may depend on the inputs (a
    /// lagged arrival, a zero-order window's end), value-only. A recording type (#2786) keeps
    /// them so the segment it records takes its span as run-time inputs ([`Self::take_span`])
    /// instead of the values it saw; every other type ignores it.
    #[inline]
    fn span_hint(_t0: Self, _t1: Self) {}
    /// The point being recorded is one the value path declines (its repel sentinel: a rate or
    /// state that overflowed, a probability that underflowed), so a recording that fails here is
    /// a repelled point, not a failed plan. Nothing but a recording type has anything to note.
    #[cfg(feature = "markov")]
    #[inline]
    fn note_declined() {}
    /// This engine declines the point being recorded because of the point's own values (the
    /// absorption walk's flip-flop check sends it to the ODE twin, #3234), so a recording
    /// that fails here is the point's failure, not the subject's. Nothing but a recording
    /// type has anything to note.
    #[inline]
    fn note_point_decline(_why: &str) {}
    /// The span [`Self::span_hint`] left, taken (`None` once taken, and on every type but a
    /// recording one).
    #[inline]
    fn take_span() -> Option<(Self, Self)> {
        None
    }
    /// A segment time's value, for the solver's `f64` span: the value on every type; on a
    /// recording type the value it saw, allowed only for a time [`Self::span_hint`] named (the
    /// segment it is recording takes the time itself).
    fn span_value(self) -> f64
    where
        Self: PkNum;
    /// The value of a dependent value a recording refused to read: `fail`s the recording (it
    /// falls back to finite differences) and returns what was seen; never reached by a type
    /// that does not record.
    fn value_read_refused(self) -> f64
    where
        Self: PkNum;
    /// The value, for a decision the code takes on it — a discrete outcome of a
    /// `host` analysis. A recording type checks it comes out the same on every
    /// evaluation.
    fn br_value(self) -> f64
    where
        Self: PkNum;
    /// A number equal only for values that are one function of the inputs (for plain values, one
    /// number); `None` where the type cannot tell.
    fn ident(self) -> Option<u64> {
        None
    }
    /// The step matrices of a closed form's modes (`kernel_jit::modes`). A value and a recording
    /// type run one kernel; every other one takes the textbook formulas.
    fn step_matrices(
        spec: crate::parser::model_parser::rhs_regcode::kernel_jit::modes::ModeSpec,
        inputs: &[Self],
    ) -> Vec<Self>
    where
        Self: PkNum,
    {
        spec.reference(inputs)
    }
    /// The states of `x' = A·x + b` after each gap `h[k] ≥ 0`, `n` per gap: from the start state
    /// `x0[from[k]]` or, where that is `None`, from the state after the gap before. `a` is
    /// `n×n` row-major, `x0` holds `n` per start. `None` where no exponential exists (a value
    /// that is not finite). A value and a recording type run one kernel
    /// (`kernel_jit::linear`); the dual types the tests compare it with take the textbook
    /// formulas.
    fn linear_flow(
        _a: &[Self], _b: &[Self], _x0: &[Self], _from: &[Option<u16>], _h: &[Self],
    ) -> Option<Vec<Self>>
    where
        Self: PkNum,
    {
        #[cfg(any(test, feature = "test-support"))]
        return crate::ode::linear_reference::flow(_a, _b, _x0, _from, _h);
        #[cfg(not(any(test, feature = "test-support")))]
        None
    }
    /// A steady state recorded as one fixed-point call (#2786, `kernel_jit::record_fixed`):
    /// `maps` the cycle maps the search runs (each recorded once, from `u0`), `solve` the
    /// search itself on the values, `held` the coordinates every map leaves where they are
    /// (the search holds them, so they take no derivative). `None` for every type that is not
    /// a recording type — the caller solves — and `Some(None)` when the recording cannot take
    /// the call (it fails).
    #[allow(clippy::type_complexity)]
    fn ss_fixed_point(
        _n: usize, _held: &[usize], _u0: &[f64], _maps: &[&dyn Fn(&[Self]) -> Option<Vec<Self>>],
        _solve: Box<crate::parser::model_parser::rhs_regcode::kernel_jit::SolveFn>,
    ) -> Option<Option<Vec<Self>>> {
        None
    }
    /// A magnitude to scale a computation by whose result does not depend on it — a probe
    /// step, a column scaling: the value's size, and the jets' where the type carries them. A
    /// recording type (#2786) keeps the one it saw; any scale gives the same exact result.
    fn magnitude_hint(self) -> f64
    where
        Self: PkNum;
    /// A representative value to evaluate an `f64` computation at, whose result is **checked
    /// not to depend on it** (a parameter slot the tape shows constant in θ and η, evaluated
    /// with every other slot; a log-sum-exp shift that is exact at any value). Not a decision:
    /// nothing branches on it. A recording type (#2786) hands over the value it saw, with no
    /// guard, which is sound only for that use, so each call site names why (`value-read-ok`
    /// marker, enforced by the `recorded-value-read` rule).
    fn probe_value(self) -> f64
    where
        Self: PkNum;
    /// `|value|` as a scale, `NaN` kept: a magnitude a check compares against that does not
    /// decide anything. A recording type (#2786) keeps the one it saw, with no guard.
    fn abs_hint(self) -> f64
    where
        Self: PkNum;
    /// Of two spellings of one quantity, `skip` and `take` — `take` the one with refinement
    /// step `k` applied, a step that makes derivative order `k` exact (`linsolve`'s solve, a
    /// spectral chord): `take` for every type but a recording type (#2786), whose compiled
    /// variant takes it only when its derivative order (a reverse pass counting one more)
    /// reaches `k`, so no variant runs a step it does not need.
    #[inline]
    fn order_gate(_k: u8, _skip: Self, take: Self) -> Self {
        take
    }
    /// A segment of the exact linear path is integrated instead: a recording type (#2786)
    /// counts it into its plan, which reports it on every run; every other type's caller
    /// counts it itself.
    #[inline]
    fn note_linear_decline() {}
    /// Whether `self` and `other` are the same recorded value (a recording type, #2786): an
    /// `if`'s arm that left a variable as it was. `false` on every other type.
    #[inline]
    fn same_node(&self, _other: &Self) -> bool {
        false
    }
    /// `A = ∂f/∂u` (row-major, `n = b.len()`) and `b = f(0)` of a right-hand side affine in the
    /// state, read off the recording by a recording type (#2786); `false` — the caller probes
    /// the RHS itself — for every number type.
    #[inline]
    fn affine_parts(
        _rhs: &dyn Fn(&[Self], &[Self], Self, &mut [Self]), _params: &[Self], _t: f64,
        _a: &mut [Self], _b: &mut [Self],
    ) -> bool {
        false
    }
    /// `f(u, t)`, `J = ∂f/∂u` (row-major) and `f_t = ∂f/∂t` of a right-hand side, exactly, read
    /// off the recording by a recording type (#2786); `false` (nothing written) for every
    /// number type, whose caller has the program's own evaluator or differences.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn rhs_jacobian(
        _rhs: &dyn Fn(&[Self], &[Self], Self, &mut [Self]), _u: &[Self], _params: &[Self],
        _t: Self, _f: &mut [Self], _jac: &mut [Self], _ft: &mut [Self],
    ) -> bool {
        false
    }
    /// An event boundary of the computation being evaluated: a recording type (#2786)
    /// cuts its recording here into chunks it compiles once and shares across subjects.
    /// Nothing for a number.
    #[inline(always)]
    fn chunk_mark() {}
}

/// A number type that reads its value without recording anything: `f64`, the forward duals,
/// `Taylor`, and a nested dual over one. **Not** the recording type `kernel_jit::Tr` (#2786):
/// a recording must never read a value, so [`PkNum`] — what every `*_g<T: PkNum>` kernel is
/// written over — has no value accessor at all, and a kernel that needs one cannot compile
/// until it decides through the branch API (`br_cmp`, `br_cmp_c`, `br_abs_lt`, `br_is_nan`,
/// `select_if`), or is itself bounded `T: NonRecording` (so it can never be recorded).
pub trait NonRecording: PkNum {
    /// The underlying value.
    fn val(self) -> f64;
}

/// `plain()`: the value of a number in code that runs only for non-recording types (inside
/// `if !T::RECORDS_BRANCHES`, or after `if T::RECORDS_BRANCHES { return .. }`). On a dependent
/// recorded value it fails the recording ([`RecHooks::value_read_refused`]) — which the arm
/// condition rules out — instead of handing the value over.
pub trait NonRecRead: PkNum {
    #[inline]
    fn plain(self) -> f64 {
        match self.nonrec_val() {
            Some(v) => v,
            None => self.value_read_refused(),
        }
    }
}
impl<T: PkNum> NonRecRead for T {}

/// The value-reading methods of [`PkNum`], for a type that is [`NonRecording`]: the branch
/// API and the lifts on the plain value. Expanded inside `impl PkNum for X`.
macro_rules! plain_pknum_methods {
    () => {
        fn host(f: $crate::sens::num::HostFn, args: &[Self]) -> Vec<Self> {
            let vals: Vec<f64> =
                args.iter().map(|x| $crate::sens::num::NonRecording::val(*x)).collect();
            let mut out = Vec::new();
            f.run(&vals, &mut out);
            out.into_iter().map(Self::from_f64).collect()
        }
        #[inline]
        fn jet_unary(self, f: $crate::sens::num::JetFn) -> Self {
            let [v, d1, d2, d3, d4] = f.jet($crate::sens::num::NonRecording::val(self));
            self.lift4(v, d1, d2, d3, d4)
        }
        #[inline]
        fn jet_k(self, f: $crate::sens::num::JetFn, k: u8) -> Self {
            let j = f.jet($crate::sens::num::NonRecording::val(self));
            let at = |i: usize| j.get(k as usize + i).copied().unwrap_or(f64::NAN);
            self.lift4(at(0), at(1), at(2), at(3), at(4))
        }
        #[inline]
        fn value_only(self) -> Self {
            Self::from_f64($crate::sens::num::NonRecording::val(self))
        }
        #[inline]
        fn br_cmp(self, cc: $crate::sens::num::BranchCmp, other: Self) -> bool {
            cc.holds(
                $crate::sens::num::NonRecording::val(self),
                $crate::sens::num::NonRecording::val(other),
            )
        }
        #[inline]
        fn br_cmp_c(self, cc: $crate::sens::num::BranchCmp, c: f64) -> bool {
            cc.holds($crate::sens::num::NonRecording::val(self), c)
        }
        #[inline]
        fn br_shift_cmp(self, base: f64, cc: $crate::sens::num::BranchCmp, c: f64) -> bool {
            cc.holds(base + $crate::sens::num::NonRecording::val(self), c)
        }
        #[inline]
        fn br_abs_lt(self, tol: f64) -> bool {
            $crate::sens::num::NonRecording::val(self).abs() < tol
        }
        #[inline]
        fn br_absdiff_lt(self, other: Self, tol: f64) -> bool {
            ($crate::sens::num::NonRecording::val(self)
                - $crate::sens::num::NonRecording::val(other))
            .abs()
                < tol
        }
        #[inline]
        fn select_if(cc: $crate::sens::num::BranchCmp, x: Self, y: Self, a: Self, b: Self) -> Self {
            if cc.holds(
                $crate::sens::num::NonRecording::val(x),
                $crate::sens::num::NonRecording::val(y),
            ) {
                a
            } else {
                b
            }
        }
        #[inline]
        fn br_is_nan(self) -> bool {
            $crate::sens::num::NonRecording::val(self).is_nan()
        }
        #[inline]
        fn br_floor_div(self, step: f64) -> f64 {
            ($crate::sens::num::NonRecording::val(self) / step).floor()
        }
        #[inline]
        fn nonrec_val(self) -> Option<f64> {
            Some($crate::sens::num::NonRecording::val(self))
        }
    };
}
pub(crate) use plain_pknum_methods;

/// [`plain_pknum_methods`]'s `sin` and `exprel`, for a type that has no hand-written ones.
macro_rules! plain_sin_exprel {
    () => {
        #[inline]
        fn sin(self) -> Self {
            let v = $crate::sens::num::NonRecording::val(self);
            let (s, c) = v.psin_cos();
            self.lift4(s, c, -s, -c, s)
        }
        #[inline]
        fn exprel(self, orders: usize) -> Self {
            let [g0, g1, g2, g3, g4] = $crate::ode::linear::exprel_derivs(
                $crate::sens::num::NonRecording::val(self),
                orders,
            );
            self.lift4(g0, g1, g2, g3, g4)
        }
    };
}
pub(crate) use plain_sin_exprel;

/// [`plain_pknum_methods`]'s `lift2`, for a type that has no hand-written one.
#[cfg(test)]
macro_rules! plain_lift2 {
    () => {
        fn lift2(self, v: f64, d1: f64, d2: f64) -> Self {
            let dx = self - Self::from_f64($crate::sens::num::NonRecording::val(self));
            Self::from_f64(v) + dx * Self::from_f64(d1) + dx * dx * Self::from_f64(0.5 * d2)
        }
    };
}

/// The value-reading [`RecHooks`] methods, for a [`NonRecording`] type.
macro_rules! plain_rechooks_methods {
    () => {
        #[inline]
        fn floor_c(self) -> Self {
            <Self as $crate::sens::num::PkNum>::from_f64(
                $crate::sens::num::NonRecording::val(self).floor(),
            )
        }
        #[inline]
        fn ceil_c(self) -> Self {
            <Self as $crate::sens::num::PkNum>::from_f64(
                $crate::sens::num::NonRecording::val(self).ceil(),
            )
        }
        #[inline]
        fn round_c(self) -> Self {
            <Self as $crate::sens::num::PkNum>::from_f64(
                $crate::sens::num::NonRecording::val(self).round(),
            )
        }
        #[inline]
        fn span_value(self) -> f64 {
            $crate::sens::num::NonRecording::val(self)
        }
        #[inline]
        fn br_value(self) -> f64 {
            $crate::sens::num::NonRecording::val(self)
        }
        #[inline]
        fn value_read_refused(self) -> f64 {
            $crate::sens::num::NonRecording::val(self)
        }
        #[inline]
        fn abs_hint(self) -> f64 {
            $crate::sens::num::NonRecording::val(self).abs()
        }
        #[inline]
        fn probe_value(self) -> f64 {
            $crate::sens::num::NonRecording::val(self)
        }
        #[inline]
        fn magnitude_hint(self) -> f64 {
            $crate::sens::num::NonRecording::val(self)
                .abs()
                .max($crate::sens::num::PkNum::jet_max_abs(self))
        }
    };
}
pub(crate) use plain_rechooks_methods;

impl RecHooks for f64 {
    plain_rechooks_methods!();
    fn ident(self) -> Option<u64> {
        Some(self.to_bits())
    }
    fn step_matrices(
        spec: crate::parser::model_parser::rhs_regcode::kernel_jit::modes::ModeSpec, inputs: &[f64],
    ) -> Vec<f64> {
        let mut out = vec![0.0; spec.n_out()];
        spec.run_packed(vm::Layout::F64, inputs, false, &mut out);
        out
    }
    fn linear_flow(
        a: &[f64], b: &[f64], x0: &[f64], from: &[Option<u16>], h: &[f64],
    ) -> Option<Vec<f64>> {
        crate::parser::model_parser::rhs_regcode::kernel_jit::linear::flow_f64(a, b, x0, from, h)
    }
}
impl NonRecording for f64 {
    #[inline]
    fn val(self) -> f64 {
        self
    }
}

impl PkNum for f64 {
    const SECOND_ORDER: bool = false;
    fn ln_cdf(self) -> [f64; 3] {
        let [l, h, slope, ..] = JetFn::LogNormCdf.jet(self);
        [l, h, if self < 0.0 { -slope / h } else { self + h }]
    }
    fn by_gradient<F: ByGradient>(f: &F, x: &[f64]) -> f64 {
        f.value(x)
    }
    /// Order 0 alone, one accumulator: the bits of `exprel_derivs`'s entry 0 whatever the
    /// orders asked (`exprel_k_is_exprel_derivs_order_for_order`), and a value has no jet.
    #[inline]
    fn exprel(self, _orders: usize) -> Self {
        crate::ode::linear::exprel_k(self, 0)
    }
    #[inline]
    fn same_bits_untaped(&self, other: &Self) -> Option<bool> {
        Some(self.to_bits() == other.to_bits())
    }
    #[inline]
    fn is_constant(self) -> bool {
        true
    }
    #[inline]
    fn from_f64(x: f64) -> Self {
        x
    }
    #[inline]
    fn var(x: f64, _dim: usize) -> Self {
        x
    }
    plain_pknum_methods!();
    #[inline]
    fn exp(self) -> Self {
        crate::math::exp(self)
    }
    #[inline]
    fn ln(self) -> Self {
        crate::math::ln(self)
    }
    #[inline]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    #[inline]
    fn pow(self, e: Self) -> Self {
        crate::math::powf(self, e)
    }
    #[inline]
    fn abs(self) -> Self {
        f64::abs(self)
    }
    #[inline]
    fn inv_logit(self) -> Self {
        1.0 / (1.0 + crate::math::exp(-self))
    }
    #[inline]
    fn logit(self) -> Self {
        crate::math::ln(self / (1.0 - self))
    }
    #[inline]
    fn cos(self) -> Self {
        crate::math::cos(self)
    }
    #[inline]
    fn sin(self) -> Self {
        crate::math::sin(self)
    }
    #[inline]
    fn acos(self) -> Self {
        crate::math::acos(self)
    }
    #[inline]
    fn guard_floor(self, lo: f64) -> Self {
        self.max(lo)
    }
    #[inline]
    fn ln_gamma(self) -> Self {
        crate::stats::special::ln_gamma(self)
    }
    #[inline]
    fn lift2(self, v: f64, _d1: f64, _d2: f64) -> Self {
        v
    }
    #[inline]
    fn jets_finite(self) -> bool {
        // No derivative components to be non-finite. Const-folds away in the guard, so the
        // `f64` prediction path pays nothing for a check only the dual paths can fail.
        true
    }
}

/// Generate the `PkNum` impl for a dual type whose every method is a one-line
/// delegation to the inherent method of the same name (`Dual2` is the one user). The
/// scalar `f64` impl stays hand-written (its bodies are inline formulas, not delegation).
macro_rules! impl_pknum_delegate {
    ($ty:ident<$(const $c:ident: usize),+>, second_order = $so:expr) => {
        impl<$(const $c: usize),+> RecHooks for $ty<$($c),+> {
            plain_rechooks_methods!();
        }
        impl<$(const $c: usize),+> NonRecording for $ty<$($c),+> {
            #[inline]
            fn val(self) -> f64 {
                self.value
            }
        }
        impl<$(const $c: usize),+> PkNum for $ty<$($c),+> {
            const SECOND_ORDER: bool = $so;
            const JET_ORDER: usize = if $so { 2 } else { 1 };
            #[inline]
            fn same_bits_untaped(&self, other: &Self) -> Option<bool> {
                Some($ty::same_bits(self, other))
            }
            /// Every jet entry `+0.0`: the constant of its value, bit for bit (no tape to
            /// carry). A `NaN` or `−0.0` entry reads non-constant, the conservative side.
            #[inline]
            fn is_constant(self) -> bool {
                $ty::same_bits(&self, &$ty::constant(self.value))
            }
            #[inline]
            fn from_f64(x: f64) -> Self {
                $ty::constant(x)
            }
            #[inline]
            fn var(x: f64, dim: usize) -> Self {
                $ty::var(x, dim)
            }
            plain_pknum_methods!();
            plain_sin_exprel!();
            #[inline]
            fn exp(self) -> Self {
                $ty::exp(self)
            }
            #[inline]
            fn ln(self) -> Self {
                $ty::ln(self)
            }
            #[inline]
            fn sqrt(self) -> Self {
                $ty::sqrt(self)
            }
            #[inline]
            fn pow(self, e: Self) -> Self {
                $ty::powd(self, e)
            }
            #[inline]
            fn abs(self) -> Self {
                $ty::abs(self)
            }
            #[inline]
            fn inv_logit(self) -> Self {
                $ty::inv_logit(self)
            }
            #[inline]
            fn logit(self) -> Self {
                $ty::logit(self)
            }
            #[inline]
            fn cos(self) -> Self {
                $ty::cos(self)
            }
            #[inline]
            fn acos(self) -> Self {
                $ty::acos(self)
            }
            #[inline]
            fn guard_floor(self, lo: f64) -> Self {
                // `!(value >= lo)` (not `value < lo`) so a `NaN` value floors too,
                // matching `f64::max(lo)` on the scalar path (`NaN.max(lo) == lo`) —
                // otherwise a transient `NaN` would give a finite f64 prediction but a
                // `NaN` dual gradient (the clamped region is flat, so the floored jet
                // is zero) (#430).
                if !(self.value >= lo) {
                    $ty::constant(lo)
                } else {
                    self
                }
            }
            #[inline]
            fn ln_gamma(self) -> Self {
                $ty::ln_gamma(self)
            }
            #[inline]
            fn jets_finite(self) -> bool {
                $ty::jets_finite(self)
            }
            #[inline]
            fn jet_max_abs(self) -> f64 {
                $ty::jet_max_abs(self)
            }
            #[inline]
            fn lift2(self, v: f64, d1: f64, d2: f64) -> Self {
                $ty::lift2(self, v, d1, d2)
            }
        }
    };
}

impl_pknum_delegate!(Dual2<const N: usize>, second_order = true);

/// Arithmetic for the generic bytecode VM (`eval_bytecode_g`), which keeps its operands
/// on a `Vec<T>` stack: update the left operand in place, take the right by reference, or
/// as a bare `f64` when it is a constant, covariate or `TIME`. Every implementation is
/// bit-identical to the by-value operator it stands for (signed zeros and
/// `inf · 0 = NaN` included).
///
/// In a crate-private module, so it is not public API and does not constrain
/// `PkNum`: the VM and the generic code that drives it bound on [`vm::VmNum`]
/// (`PkNum + VmArith`) instead.
pub mod vm {
    use super::Dual2;

    /// A number type's lanes as the RHS's native code sees them (`parser::rhs_ir`): `f64`
    /// (`n = m = 0`), or a dual of `n` tangents and an `m`-entry second-order payload,
    /// laid out `[value, g_0 … g_{n−1}, h_0 … h_{m−1}]`.
    ///
    /// `th` is the contracted mode (`m = 1`, `h = ½·Σ_k ∂²/∂t_k²`: the second derivatives summed
    /// with the weights `Σ_k t_k·t_kᵀ` the tangents' directions make, halved so that a product takes
    /// each `a_k·b_k` once); otherwise a
    /// non-empty payload is the packed lower triangle (`m = n(n+1)/2`). `wide` is
    /// [`super::outlined`]: such a dual applies a constant operand of `×`/`÷` as a full
    /// product with the constant dual, a different operation order.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Layout {
        pub n: u16,
        pub m: u16,
        pub th: bool,
        pub wide: bool,
        /// Forward-mode tangent directions (#2786): each slot holds the base layout's lanes,
        /// then per base lane its `tan` tangents, direction by direction
        /// (`rhs_ir::tangent_packed`). `0` for every number type.
        pub tan: u8,
    }

    impl Layout {
        pub const F64: Layout = Layout { n: 0, m: 0, th: false, wide: false, tan: 0 };
        pub const fn lanes(&self) -> usize {
            self.base_lanes() * (1 + self.tan as usize)
        }
        /// The lanes of one block: the value, the tangents, the payload.
        pub const fn base_lanes(&self) -> usize {
            1 + self.n as usize + self.m as usize
        }
        /// The layout without its tangent blocks.
        pub const fn base(&self) -> Layout {
            Layout { tan: 0, ..*self }
        }
        /// The highest derivative order the lanes carry: 2 with a second-order payload, 1
        /// with first-order tangents alone, 0 for `f64`; tangent blocks one more.
        pub const fn order(&self) -> usize {
            (if self.m > 0 {
                2
            } else if self.n > 0 {
                1
            } else {
                0
            }) + (self.tan > 0) as usize
        }
    }

    pub trait VmArith: Sized {
        /// This type's lanes for the RHS's native code, when it has them: `f64`, and the
        /// duals whose every part is an `f64` and whose arithmetic is the lane arithmetic
        /// `parser::rhs_ir` transcribes.
        const LANES: Option<Layout> = None;
        /// Whether a value sits in memory as exactly its lanes (`#[repr(C)]`, value first),
        /// so a slice of them passes to native code as it is. Otherwise the lanes are
        /// copied out and back ([`Self::put_lanes`], [`Self::from_lanes`]).
        const CONTIGUOUS: bool = false;
        /// Whether this value may run through native code: it is not on a tape.
        #[inline]
        fn native_ok(&self) -> bool {
            true
        }
        /// Write this value's [`Self::LANES`] into `out` (a non-contiguous type).
        fn put_lanes(&self, _out: &mut [f64]) {
            unreachable!("only a non-contiguous type with LANES copies its lanes")
        }
        /// A value, off any tape, from its lanes (a non-contiguous type).
        fn from_lanes(_lanes: &[f64]) -> Self {
            unreachable!("only a non-contiguous type with LANES copies its lanes")
        }
        /// `self = self + rhs`.
        fn add_in(&mut self, rhs: &Self);
        /// `self = self - rhs`.
        fn sub_in(&mut self, rhs: &Self);
        /// `self = rhs - self` (the bytecode `RSub`).
        fn rsub_in(&mut self, rhs: &Self);
        /// `self = self * rhs`.
        fn mul_in(&mut self, rhs: &Self);
        /// `self = self / rhs` (no zero guard — the caller owns it).
        fn div_in(&mut self, rhs: &Self);
        /// `self = self + from_f64(c)`.
        fn add_scalar_in(&mut self, c: f64);
        /// `self = self - from_f64(c)`.
        fn sub_scalar_in(&mut self, c: f64);
        /// `self = from_f64(c) - self`.
        fn rsub_scalar_in(&mut self, c: f64);
        /// `self = self * from_f64(c)`.
        fn mul_scalar_in(&mut self, c: f64);
        /// `self = self / from_f64(c)` (no zero guard — the caller owns it).
        fn div_scalar_in(&mut self, c: f64);
        /// Whether `self` and `other` are the same number bit for bit — the value
        /// and, for a dual, every jet entry. Keys the ODE RHS's lifted-subexpression
        /// cache (`RhsHoist` in the parser): a lifted value is a pure function of the
        /// inputs it reads, so bit-identical inputs give a bit-identical value.
        fn same_bits(&self, other: &Self) -> bool;
        /// The bytecode VM's `Op::Sqrt`: the type's `sqrt` of a positive argument, else the
        /// constant `±0` (a zero keeps its sign) or `+0` (negative, `NaN`), with zero jets
        /// (#2892, #2844). A recording type records one total node instead: its branches
        /// would be guards (#3002).
        fn sqrt_vm(self) -> Self
        where
            Self: super::PkNum,
        {
            use super::BranchCmp::{Ge, Gt};
            if self.br_cmp_c(Gt, 0.0) {
                self.sqrt()
            } else if self.br_cmp_c(Ge, 0.0) {
                self.value_only()
            } else {
                Self::from_f64(0.0)
            }
        }
        /// The bytecode VM's `Op::Ln`: `ln` of the argument floored at `1e-30` (a `NaN`
        /// floors), flat below the floor. A recording type records one total node instead:
        /// the floor's branch would be a guard, and a loop body recorded on one side of it
        /// would decline its segment once a step crossed it (#3193; `ln(KTR·TAD)` at a dose).
        fn ln_vm(self) -> Self
        where
            Self: super::PkNum,
        {
            self.guard_floor(1e-30).ln()
        }
    }

    /// [`super::PkNum`] plus the VM's in-place arithmetic: the bound for code that runs
    /// the bytecode VM over a generic numeric type. Kept off `PkNum` itself so `PkNum`
    /// stays implementable outside the crate; every in-crate `PkNum` type has it.
    pub trait VmNum: super::PkNum + VmArith + 'static {}
    impl<T: super::PkNum + VmArith + 'static> VmNum for T {}

    /// `VmArith` as the by-value operators, for types small enough that moving them
    /// costs nothing worth saving.
    macro_rules! impl_vm_by_value {
        ($ty:ty, $lift:expr, $same:expr $(, $c:ident)* $(; $($extra:item)*)?) => {
            impl<$(const $c: usize),*> VmArith for $ty {
                $($($extra)*)?
                #[inline]
                fn add_in(&mut self, rhs: &Self) {
                    *self = *self + *rhs;
                }
                #[inline]
                fn sub_in(&mut self, rhs: &Self) {
                    *self = *self - *rhs;
                }
                #[inline]
                fn rsub_in(&mut self, rhs: &Self) {
                    *self = *rhs - *self;
                }
                #[inline]
                fn mul_in(&mut self, rhs: &Self) {
                    *self = *self * *rhs;
                }
                #[inline]
                fn div_in(&mut self, rhs: &Self) {
                    *self = *self / *rhs;
                }
                #[inline]
                fn add_scalar_in(&mut self, c: f64) {
                    *self = *self + $lift(c);
                }
                #[inline]
                fn sub_scalar_in(&mut self, c: f64) {
                    *self = *self - $lift(c);
                }
                #[inline]
                fn rsub_scalar_in(&mut self, c: f64) {
                    *self = $lift(c) - *self;
                }
                #[inline]
                fn mul_scalar_in(&mut self, c: f64) {
                    *self = *self * $lift(c);
                }
                #[inline]
                fn div_scalar_in(&mut self, c: f64) {
                    *self = *self / $lift(c);
                }
                #[inline]
                fn same_bits(&self, other: &Self) -> bool {
                    $same(self, other)
                }
            }
        };
    }

    impl_vm_by_value!(f64, |c: f64| c, |a: &f64, b: &f64| a.to_bits()
        == b.to_bits();
        const LANES: Option<Layout> = Some(Layout::F64);
        const CONTIGUOUS: bool = true;
    );
    impl_vm_by_value!(Dual2<N>, Dual2::<N>::constant, Dual2::<N>::same_bits, N);
    /// By-value `VmArith` for a type whose operators and `from_f64` are its own.
    macro_rules! vm_ops_body {
        ($same:expr) => {
            #[inline]
            fn add_in(&mut self, rhs: &Self) {
                *self = *self + *rhs;
            }
            #[inline]
            fn sub_in(&mut self, rhs: &Self) {
                *self = *self - *rhs;
            }
            #[inline]
            fn rsub_in(&mut self, rhs: &Self) {
                *self = *rhs - *self;
            }
            #[inline]
            fn mul_in(&mut self, rhs: &Self) {
                *self = *self * *rhs;
            }
            #[inline]
            fn div_in(&mut self, rhs: &Self) {
                *self = *self / *rhs;
            }
            #[inline]
            fn add_scalar_in(&mut self, c: f64) {
                *self = *self + <Self as super::PkNum>::from_f64(c);
            }
            #[inline]
            fn sub_scalar_in(&mut self, c: f64) {
                *self = *self - <Self as super::PkNum>::from_f64(c);
            }
            #[inline]
            fn rsub_scalar_in(&mut self, c: f64) {
                *self = <Self as super::PkNum>::from_f64(c) - *self;
            }
            #[inline]
            fn mul_scalar_in(&mut self, c: f64) {
                *self = *self * <Self as super::PkNum>::from_f64(c);
            }
            #[inline]
            fn div_scalar_in(&mut self, c: f64) {
                *self = *self / <Self as super::PkNum>::from_f64(c);
            }
            #[inline]
            fn same_bits(&self, other: &Self) -> bool {
                ($same)(self, other)
            }
        };
    }

    impl<const N: usize, B: VmNum> VmArith for crate::sens::jet::DualT<N, B> {
        vm_ops_body!(|a: &Self, b: &Self| a.v.same_bits(&b.v)
            && a.g.iter().zip(&b.g).all(|(x, y)| x.same_bits(y)));
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::sens::dual2::Dual2;

    /// Exercise every `PkNum` method on a value once, so the per-impl delegators
    /// (and the underlying `Dual2`/`Dual2` ops they call) are covered. `0.7` is a
    /// safe argument for all: positive (exp/ln/sqrt/pow), in `(0,1)` (logit/
    /// inv_logit) and in `[-1,1]` (acos).
    fn exercise<T: PkNum>(x: T) {
        let _ = T::from_f64(1.0).plain();
        let _ = x.plain();
        let _ = x.exp().plain();
        let _ = x.ln().plain();
        let _ = x.sqrt().plain();
        let _ = x.pow(T::from_f64(2.0)).plain();
        let _ = x.abs().plain();
        let _ = (-x.abs()).abs().plain(); // negative branch of abs
        let _ = x.cos().plain();
        let _ = x.acos().plain();
        let _ = x.inv_logit().plain();
        let _ = x.logit().plain();
        let _ = x.guard_floor(1e-6).plain();
        let _ = x.guard_floor(10.0).plain(); // floor-active branch
        let _ = x.ln_gamma().plain(); // 0.7 > 0, in the ln_gamma domain
    }

    #[test]
    fn pknum_all_methods_covered_for_each_impl() {
        exercise::<f64>(0.7);
        exercise::<Dual2<1>>(Dual2::var(0.7, 0));
    }

    /// `sqrt` at a zero argument — `0.0`, `-0.0`, a rounded-negative `-1e-18`, each raw and
    /// through the bytecode VM's `guard_floor(0.0)` — is flat on **every** `PkNum` type: a
    /// constant with a finite, zero jet (#2892). A `0.5 / 0 = inf` in the chain would be `inf`
    /// with a live tangent and `NaN` with a floored one, so which derivative engine served a
    /// subject would depend on whether `sqrt`'s argument touched zero. Each input is seeded
    /// *live* (a unit tangent), so the old rule shows up as a non-finite or non-constant
    /// result; the `0.25` control straddles the gate, so an implementation that is flat
    /// everywhere fails too. The compiled plan's recorder (`Tr`) is pinned the same way, at
    /// the plan level, by `kernel_jit::sqrt_at_zero_is_flat_in_a_compiled_plan`.
    #[test]
    fn sqrt_at_zero_is_flat_on_every_pknum_type() {
        use crate::sens::taylor::Taylor;

        fn check<T: PkNum>(name: &str, mk: impl Fn(f64) -> T) {
            for x in [0.0, -0.0, -1e-18] {
                for floored in [false, true] {
                    let a = if floored { mk(x).guard_floor(0.0) } else { mk(x) };
                    let y = a.sqrt();
                    assert!(
                        y.jets_finite() && y.is_constant(),
                        "{name}: sqrt({x:e}, floored = {floored}) is not flat \
                         (val = {}, jets_finite = {}, constant = {})",
                        y.plain(),
                        y.jets_finite(),
                        y.is_constant()
                    );
                    if floored || x == 0.0 {
                        assert_eq!(y.plain(), 0.0, "{name}: sqrt({x:e}) value");
                    }
                }
            }
            let y = mk(0.25).sqrt();
            assert_eq!(y.plain(), 0.5, "{name}: sqrt(0.25) value");
            assert!(
                y.jets_finite() && !y.is_constant(),
                "{name}: sqrt(0.25) must carry a live derivative"
            );
        }

        check("Dual2", |x| Dual2::<1>::var(x, 0));
        check("Taylor", |x| Taylor::<1, 2, 3>::seed(x, 0));
        type D1 = crate::sens::jet::DualT<1, f64>;
        check("DualT", |x| D1 { v: x, g: [1.0] });
        let one = D1::constant(1.0);
        check("DualT over DualT", |x| crate::sens::jet::DualT {
            v: D1 { v: x, g: [1.0] },
            g: [one],
        });
    }

    /// `guard_floor(NaN)` must floor (return `lo`) on the duals exactly as it does on
    /// `f64` (`NaN.max(lo) == lo`) — a sub-floor / `NaN` value lands in the flat
    /// clamped region, so the dual's value is `lo` and its jet is zero. Without this,
    /// a transient `NaN` would give a finite f64 prediction but a `NaN` dual gradient
    /// (#430 review #2).
    #[test]
    fn guard_floor_floors_nan_consistently_across_impls() {
        let lo = 1e-6;
        assert_eq!(f64::NAN.guard_floor(lo), lo);
        assert_eq!(Dual2::<1>::var(f64::NAN, 0).guard_floor(lo).value, lo);
        // The floored dual carries a zero jet (flat clamped region).
        let g = Dual2::<1>::var(f64::NAN, 0).guard_floor(lo);
        assert_eq!(g.grad[0], 0.0);
        // A value already above the floor is untouched.
        assert_eq!(Dual2::<1>::var(5.0, 0).guard_floor(lo).value, 5.0);
    }

    /// The `ln_gamma` `Dual2` rule: its analytic 1st (digamma) and 2nd (trigamma)
    /// derivatives must match central finite differences of `special::ln_gamma`,
    /// since the transit forcing's `ln Γ(n + 1)` constant rides this on the analytic
    /// ODE sensitivity path (#430 slice 2). This is exactly the `Dual2`-rule
    /// regression an FD-only check would miss (cf. the `guard_floor` NaN bug, #2).
    #[test]
    fn ln_gamma_dual2_matches_central_fd() {
        use crate::stats::special::ln_gamma;
        for &x in &[0.6, 1.0, 2.5, 4.0, 7.3] {
            let d = Dual2::<1>::var(x, 0).ln_gamma();
            approx::assert_relative_eq!(d.value, ln_gamma(x), max_relative = 1e-12);
            // 1st derivative (digamma) vs central FD of ln_gamma.
            let h1 = 1e-5;
            let fd1 = (ln_gamma(x + h1) - ln_gamma(x - h1)) / (2.0 * h1);
            approx::assert_relative_eq!(d.grad[0], fd1, max_relative = 1e-6, epsilon = 1e-9);
            // 2nd derivative (trigamma) vs central second difference of ln_gamma.
            let h2 = 1e-4;
            let fd2 = (ln_gamma(x + h2) - 2.0 * ln_gamma(x) + ln_gamma(x - h2)) / (h2 * h2);
            approx::assert_relative_eq!(d.hess[0][0], fd2, max_relative = 1e-4, epsilon = 1e-6);
        }
    }

    /// The dual `ln_gamma` chain rule has two second-order terms — `ψ′·x′⊗x′`
    /// **and** `ψ·x″`. `ln_gamma_dual2_matches_central_fd` seeds a bare `var`
    /// (x″ = 0), so it exercises only the first. Feed a dual with a NONZERO input
    /// Hessian via `x ↦ ln Γ(eˣ)` (the inner `exp` carries x′ and x″) so the
    /// `ψ·x″` term is exercised too — the path real transit fits hit when an
    /// absorption param is composite (e.g. `MTT = TVMTT·exp(ETA_MTT)`). Negative
    /// `x` (eˣ < 0.5) additionally drives the **reflection** branch of the dual
    /// rule (#458 review #1/#2). Without `ψ·x″`, the main-branch points fail; with
    /// a wrong reflection rule, the negative points fail.
    #[test]
    fn ln_gamma_dual2_chain_rule_nonzero_input_hessian_and_reflection() {
        use crate::stats::special::ln_gamma;
        let f = |x: f64| ln_gamma(x.exp());
        // x = −1.5, −1.0 → eˣ = 0.22, 0.37 < 0.5 (reflection); the rest main branch.
        for &x in &[-1.5_f64, -1.0, 0.1, 0.5, 1.2, 2.0] {
            let u = Dual2::<1>::var(x, 0).exp().ln_gamma();
            approx::assert_relative_eq!(u.value, f(x), max_relative = 1e-12);
            let h = 1e-5;
            let fd1 = (f(x + h) - f(x - h)) / (2.0 * h);
            approx::assert_relative_eq!(u.grad[0], fd1, max_relative = 1e-6, epsilon = 1e-9);
            let h2 = 1e-4;
            let fd2 = (f(x + h2) - 2.0 * f(x) + f(x - h2)) / (h2 * h2);
            approx::assert_relative_eq!(u.hess[0][0], fd2, max_relative = 1e-4, epsilon = 1e-6);
        }
    }

    /// `f64` has no jets, so the check is vacuously true — which is exactly what keeps the
    /// #1204 guard inert on the prediction path.
    #[test]
    fn f64_has_no_jets_to_be_non_finite() {
        assert!(PkNum::jets_finite(1.0_f64));
        assert!(PkNum::jets_finite(0.0_f64));
        assert!(PkNum::jets_finite(f64::MAX));
        // Even a non-finite *value*: this predicate is about derivatives only, and the
        // caller checks `val()` separately.
        assert!(PkNum::jets_finite(f64::NAN));
        assert!(PkNum::jets_finite(f64::INFINITY));
    }

    /// `PkNum::lift2`'s provided default (the second-order Taylor polynomial) for an
    /// implementor outside this crate, which supplies only the required members: on a
    /// second-order dual it reproduces the crate's own exact `lift2` (value, gradient and
    /// Hessian), so adding the member broke no external implementor (#2093 review).
    #[test]
    fn lift2_default_is_exact_for_an_external_second_order_type() {
        #[derive(Clone, Copy, Debug)]
        struct Ext(Dual2<1>);
        macro_rules! op {
            ($tr:ident, $f:ident) => {
                impl std::ops::$tr for Ext {
                    type Output = Ext;
                    fn $f(self, o: Ext) -> Ext {
                        Ext(std::ops::$tr::$f(self.0, o.0))
                    }
                }
            };
        }
        op!(Add, add);
        op!(Sub, sub);
        op!(Mul, mul);
        op!(Div, div);
        impl std::ops::Neg for Ext {
            type Output = Ext;
            fn neg(self) -> Ext {
                Ext(-self.0)
            }
        }
        macro_rules! un {
            ($($f:ident),*) => { $(fn $f(self) -> Self { Ext(PkNum::$f(self.0)) })* };
        }
        impl RecHooks for Ext {
            plain_rechooks_methods!();
        }
        impl NonRecording for Ext {
            fn val(self) -> f64 {
                NonRecording::val(self.0)
            }
        }
        impl PkNum for Ext {
            const SECOND_ORDER: bool = true;
            fn from_f64(x: f64) -> Self {
                Ext(<Dual2<1> as PkNum>::from_f64(x))
            }
            fn var(x: f64, dim: usize) -> Self {
                Ext(<Dual2<1> as PkNum>::var(x, dim))
            }
            plain_pknum_methods!();
            plain_sin_exprel!();
            plain_lift2!();
            un!(exp, ln, sqrt, abs, inv_logit, logit, cos, acos, ln_gamma);
            fn pow(self, e: Self) -> Self {
                Ext(PkNum::pow(self.0, e.0))
            }
            fn guard_floor(self, lo: f64) -> Self {
                Ext(PkNum::guard_floor(self.0, lo))
            }
            fn jets_finite(self) -> bool {
                PkNum::jets_finite(self.0)
            }
        }
        let x = <Dual2<1> as PkNum>::var(0.7, 0) * <Dual2<1> as PkNum>::var(0.7, 0);
        let (v, d1, d2) = (0.3, -1.7, 2.9);
        let want = PkNum::lift2(x, v, d1, d2);
        let got = PkNum::lift2(Ext(x), v, d1, d2).0;
        assert!((got.value - want.value).abs() < 1e-15, "{got:?} vs {want:?}");
        assert!((got.grad[0] - want.grad[0]).abs() < 1e-14, "{got:?} vs {want:?}");
        assert!((got.hess[0][0] - want.hess[0][0]).abs() < 1e-13, "{got:?} vs {want:?}");
        assert!(want.hess[0][0].abs() > 1.0, "a curved jet, so the d2 term is live");
    }
}
