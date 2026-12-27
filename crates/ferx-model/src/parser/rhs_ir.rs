//! The register program over one number type's lanes, as scalar straight-line code.
//!
//! A [`super::RhsRegProgram`] runs over `f64` or a dual whose value and derivative parts
//! are all `f64`s ("lanes"). Every arithmetic operation of such a dual is itself a short
//! sequence of `f64` operations — the forward dual's `mul_body` is `g = a.g·b.v + a.v·b.g` per
//! tangent, and so on — so the whole program, over a given [`Layout`], is a straight-line
//! program over `f64`s: loads of the inputs' lanes, IEEE arithmetic, selects for the
//! guards, `sqrt` (correctly rounded, as Rust's), calls for `exp`/`ln`/`powf`/`round`, and
//! stores of the derivatives' lanes.
//!
//! That one form serves two consumers:
//!
//! - **the native code** (`super::jit`) lowers it to Cranelift, one instruction each;
//! - **the reverse pass** (`reverse`) is its mechanical adjoint: the forward
//!   instructions, then their local derivatives in reverse order, accumulating into the
//!   inputs' adjoints. Because the form is scalar, one transform differentiates every
//!   layout — `f64`, first-order duals, second-order payloads — with no per-type rules.
//!
//! **The forward instructions are each dual type's own arithmetic, in its own order** (see
//! `Lanes`): the operand association, `0 − g` for a reversed subtraction, `ib = 1/b`
//! computed once, the out-of-line duals' full product for a constant operand. Lowered
//! without contraction or folding, the native code is bit for bit the register code.
//!
//! **An inline `if` is computed on both arms and selected.** The register code branches
//! ([`Flat::Branch`]); here both arms are straight-line code and each value the arms write is
//! a [`Inst::Select`] on the condition, so every lane is the taken arm's, bit for bit. The
//! dead arm may compute a `NaN` or an infinity (a `powf` of a negative base, an `exp`
//! overflow) that the select discards — but a reverse pass that merely sent it a zero adjoint
//! would still multiply that zero by its values (`0·∞ = NaN`) into the inputs' adjoints. So
//! every instruction an arm emits carries the condition under which it is live
//! (`Func::live`), and the reverse pass selects each of its local derivatives against that
//! condition: a dead arm contributes an exact zero, whatever it computed.
use super::{Arith, Flat, Unary};
use crate::math::PortableMath;

/// An instruction's index in its [`Func`].
pub(super) type V = u32;

/// A call the native code makes into Rust, so the value is the interpreter's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Shim1 {
    Exp,
    Ln,
    Round,
    /// IEEE square root (exact): lowered to the native instruction, not a call.
    Sqrt,
    Cos,
    Sin,
    Acos,
    /// `stats::special`'s `ln_gamma` and its derivatives.
    LnGamma,
    Digamma,
    Trigamma,
    Tetragamma,
    Pentagamma,
    /// `−sin` (`sin`'s second derivative).
    NegSin,
    /// The `k`-th derivative of `exprel(z) = (e^z − 1)/z`, `NaN` past the fourth.
    ExpRel(u8),
    /// The `k`-th derivative of a function given by its jet, `NaN` past the fourth.
    Jet(crate::sens::num::JetFn, u8),
    /// `NaN`: a derivative order no layout reaches, so a misuse shows as non-finite.
    Nan,
}

impl Shim1 {
    /// The polygamma `ψ⁽ᵏ⁻¹⁾` as the derivative of order `k` of `ln Γ` (`k ≥ 1`); `NaN` past
    /// tetragamma (no layout differentiates further).
    pub(super) fn polygamma(k: u8) -> Shim1 {
        match k {
            0 => Shim1::LnGamma,
            1 => Shim1::Digamma,
            2 => Shim1::Trigamma,
            3 => Shim1::Tetragamma,
            4 => Shim1::Pentagamma,
            _ => Shim1::Nan,
        }
    }
    /// The function a native call (or the interpreter) makes for this shim.
    pub(super) fn f(self) -> NativeUnary {
        extern "C" fn exp(x: f64) -> f64 {
            x.pexp()
        }
        extern "C" fn ln(x: f64) -> f64 {
            x.pln()
        }
        extern "C" fn round(x: f64) -> f64 {
            x.round()
        }
        extern "C" fn sqrt(x: f64) -> f64 {
            x.sqrt()
        }
        extern "C" fn cos(x: f64) -> f64 {
            x.pcos()
        }
        extern "C" fn sin(x: f64) -> f64 {
            x.psin()
        }
        extern "C" fn acos(x: f64) -> f64 {
            x.pacos()
        }
        extern "C" fn ln_gamma(x: f64) -> f64 {
            crate::stats::special::ln_gamma(x)
        }
        extern "C" fn digamma(x: f64) -> f64 {
            crate::stats::special::digamma(x)
        }
        extern "C" fn trigamma(x: f64) -> f64 {
            crate::stats::special::trigamma(x)
        }
        extern "C" fn tetragamma(x: f64) -> f64 {
            crate::stats::special::tetragamma(x)
        }
        extern "C" fn pentagamma(x: f64) -> f64 {
            crate::stats::special::pentagamma(x)
        }
        extern "C" fn exprel<const K: u8>(x: f64) -> f64 {
            if K as usize > 4 {
                f64::NAN
            } else {
                crate::ode::linear::exprel_k(x, K as usize)
            }
        }
        extern "C" fn neg_sin(x: f64) -> f64 {
            -x.psin()
        }
        extern "C" fn nan(_: f64) -> f64 {
            f64::NAN
        }
        match self {
            Shim1::Exp => exp,
            Shim1::Ln => ln,
            Shim1::Round => round,
            Shim1::Sqrt => sqrt,
            Shim1::Cos => cos,
            Shim1::Sin => sin,
            Shim1::Acos => acos,
            Shim1::LnGamma => ln_gamma,
            Shim1::Digamma => digamma,
            Shim1::Trigamma => trigamma,
            Shim1::Tetragamma => tetragamma,
            Shim1::Pentagamma => pentagamma,
            Shim1::NegSin => neg_sin,
            Shim1::ExpRel(0) => exprel::<0>,
            Shim1::ExpRel(1) => exprel::<1>,
            Shim1::ExpRel(2) => exprel::<2>,
            Shim1::ExpRel(3) => exprel::<3>,
            Shim1::ExpRel(4) => exprel::<4>,
            Shim1::ExpRel(_) | Shim1::Nan => nan,
            Shim1::Jet(f, k) => jet_shim(f, k),
        }
    }
}

/// A native unary function.
pub(super) type NativeUnary = extern "C" fn(f64) -> f64;

/// [`Shim1::Jet`]'s function: entry `k` of `f`'s jet (`NaN` past the fourth).
fn jet_shim(f: crate::sens::num::JetFn, k: u8) -> NativeUnary {
    use crate::sens::num::JetFn;
    extern "C" fn j<const F: u8, const K: u8>(x: f64) -> f64 {
        if K as usize > 4 {
            f64::NAN
        } else {
            JetFn::from_index(F).jet(x)[K as usize]
        }
    }
    macro_rules! entries {
        ($f:expr, $k:expr, $($i:literal),*) => {
            match ($f, $k) {
                $(
                    ($i, 0) => j::<$i, 0> as NativeUnary,
                    ($i, 1) => j::<$i, 1>,
                    ($i, 2) => j::<$i, 2>,
                    ($i, 3) => j::<$i, 3>,
                    ($i, 4) => j::<$i, 4>,
                )*
                (_, k) if k > 4 => j::<0, 5>,
                // A `JetFn` added without its row here would otherwise run as `NaN` in every
                // compiled plan (#1716 review): `jet_shim_covers_every_jet_fn` pins the list.
                (i, _) => unreachable!("JetFn index {i} has no native shim"),
            }
        };
    }
    entries!(f.index(), k, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)
}

#[cfg(test)]
#[test]
fn jet_shim_covers_every_jet_fn() {
    for f in crate::sens::num::JetFn::ALL {
        for k in 0..=4u8 {
            let (x, want) = (0.37, f.jet(0.37)[k as usize]);
            let got = jet_shim(f, k)(x);
            assert!(
                got == want || (got.is_nan() && want.is_nan()),
                "{f:?} order {k}: {got} vs {want}"
            );
        }
    }
}

/// The host calls' runtime: the queued arguments and the last call's outputs, per thread. The
/// interpreters and the native code go through the same three functions.
pub(super) mod host {
    use std::cell::RefCell;
    thread_local! {
        static ST: RefCell<(Vec<f64>, Vec<f64>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    }
    pub(in crate::parser) fn arg(v: f64) {
        ST.with(|s| s.borrow_mut().0.push(v));
    }
    pub(in crate::parser) fn call(f: crate::sens::num::HostFn) {
        ST.with(|s| {
            let (args, out) = &mut *s.borrow_mut();
            f.run(args, out);
            args.clear();
        });
    }
    pub(in crate::parser) fn out(k: u32) -> f64 {
        ST.with(|s| s.borrow().1.get(k as usize).copied().unwrap_or(f64::NAN))
    }
    pub(in crate::parser) extern "C" fn arg_native(v: f64) -> f64 {
        arg(v);
        0.0
    }
    pub(in crate::parser) extern "C" fn call_native(f: f64) -> f64 {
        call(crate::sens::num::HostFn::from_index(f as u16));
        0.0
    }
    pub(in crate::parser) extern "C" fn out_native(k: f64) -> f64 {
        out(k as u32)
    }
}

/// The native function of an [`Inst::Gamma`].
pub(super) fn gamma_shim(
    kind: crate::stats::special::Bivariate, i: u8, j: u8,
) -> extern "C" fn(f64, f64) -> f64 {
    extern "C" fn sh<const K: u8, const I: u8, const J: u8>(a: f64, x: f64) -> f64 {
        crate::stats::special::Bivariate::from_index(K).partial(a, x, I, J)
    }
    macro_rules! table {
        ($($i:literal $j:literal),*) => {
            match (kind.index(), i, j) {
                $(
                    (0, $i, $j) => sh::<0, $i, $j>,
                    (1, $i, $j) => sh::<1, $i, $j>,
                    (2, $i, $j) => sh::<2, $i, $j>,
                )*
                // Past fourth order: `NaN` (`Bivariate::partial`).
                _ => sh::<0, 5, 0>,
            }
        };
    }
    // Through fourth order, the Laplace / AGQ covariance step's forward over reverse (#3619).
    table!(0 0, 1 0, 0 1, 2 0, 1 1, 0 2, 3 0, 2 1, 1 2, 0 3, 4 0, 3 1, 2 2, 1 3, 0 4)
}

#[cfg(test)]
mod gamma_shim_tests {
    use crate::stats::special::Bivariate;

    /// Every native partial is the one it names, through fourth order (#3619): the table sent
    /// each order-4 partial, of any kind, to `P`'s `∂⁴/∂a⁴`, so the Laplace R-matrix of a transit
    /// or IG model read a wrong partial once that one was finite. Past fourth order, `NaN`.
    #[test]
    fn gamma_shim_serves_the_partial_it_names() {
        let (a, x) = (2.5, 1.7);
        for kind in [Bivariate::GammaP, Bivariate::GammaQ, Bivariate::TransitSeries] {
            for o in 0..=4u8 {
                for i in 0..=o {
                    let (got, want) =
                        (super::gamma_shim(kind, i, o - i)(a, x), kind.partial(a, x, i, o - i));
                    assert!(want.is_finite(), "{kind:?} ({i}, {})", o - i);
                    assert_eq!(got.to_bits(), want.to_bits(), "{kind:?} ({i}, {})", o - i);
                }
            }
            assert!(super::gamma_shim(kind, 0, 5)(a, x).is_nan(), "{kind:?}: order 5");
        }
    }
}

/// A comparison, producing a condition for [`Inst::Select`]: Rust's (and IEEE's) ordered
/// comparisons, and `!=`, which holds when either side is `NaN`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Cc {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl Cc {
    /// The same comparison for the branch API ([`PkNum::br_cmp`](crate::sens::num::PkNum)).
    #[inline(always)]
    pub(super) fn branch(self) -> crate::sens::num::BranchCmp {
        use crate::sens::num::BranchCmp;
        match self {
            Cc::Lt => BranchCmp::Lt,
            Cc::Le => BranchCmp::Le,
            Cc::Gt => BranchCmp::Gt,
            Cc::Ge => BranchCmp::Ge,
            Cc::Eq => BranchCmp::Eq,
            Cc::Ne => BranchCmp::Ne,
        }
    }
    /// `a cc b`, as the interpreter's `Cmp*` ops decide it.
    #[inline(always)]
    pub(super) fn holds(self, a: f64, b: f64) -> bool {
        match self {
            Cc::Lt => a < b,
            Cc::Le => a <= b,
            Cc::Gt => a > b,
            Cc::Ge => a >= b,
            Cc::Eq => a == b,
            Cc::Ne => a != b,
        }
    }
}

/// One scalar instruction. `f64`-valued unless it is a condition ([`Inst::Cmp`],
/// [`Inst::And`], [`Inst::Or`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Inst {
    /// `arg[off]`.
    Load {
        arg: u8,
        off: u32,
    },
    /// A literal, by its bits.
    Const(u64),
    Add(V, V),
    Sub(V, V),
    Mul(V, V),
    Div(V, V),
    Neg(V),
    Abs(V),
    Floor(V),
    Ceil(V),
    Call1(Shim1, V),
    /// `powf(a, e)`.
    Powf(V, V),
    /// `∂^(i+j) P(a, x) / ∂aⁱ ∂xʲ` (the function `kind`): the incomplete gamma primitive and
    /// its local derivatives (`stats::special::gamma_pq_partial`).
    Gamma {
        kind: crate::stats::special::Bivariate,
        i: u8,
        j: u8,
        a: V,
        x: V,
    },
    Cmp(Cc, V, V),
    And(V, V),
    Or(V, V),
    /// `cond ? a : b`.
    Select(V, V, V),
    /// Its operand's value, with no derivative: the identity forward, no adjoint in
    /// `reverse` (`PkNum::value_only`). Not the operand itself: a reverse pass through
    /// `d − value_only(d)` would otherwise cancel `d`'s own derivative.
    StopGrad(V),
    /// A host call (`host`): queue an argument, run, read output `k`.
    HostArg(V),
    Host(crate::sens::num::HostFn),
    HostOut(u32),
    /// `arg[off] = v`.
    Store {
        arg: u8,
        off: u32,
        v: V,
    },
}

/// A straight-line function of `n_args` pointer arguments.
#[derive(Clone, Debug, Default)]
pub struct Func {
    pub(super) insts: Vec<Inst>,
    pub(super) n_args: u8,
    /// Per instruction: the condition under which its value is used — the arm of an `if` it
    /// was emitted in (the conjunction, for nested ones), or `None` outside every arm, as past
    /// its end: a function without `if`s has none. What [`reverse`] masks a dead arm's
    /// derivatives with.
    pub(super) live: Vec<Option<V>>,
    /// The condition the next instruction is emitted under.
    cur: Option<V>,
}

impl Func {
    pub fn new(n_args: u8) -> Self {
        Func { insts: Vec::new(), n_args, live: Vec::new(), cur: None }
    }
    fn push(&mut self, i: Inst) -> V {
        if self.cur.is_some() {
            self.live.resize(self.insts.len(), None);
            self.live.push(self.cur);
        }
        self.insts.push(i);
        (self.insts.len() - 1) as V
    }
    fn k(&mut self, c: f64) -> V {
        self.push(Inst::Const(c.to_bits()))
    }
    /// `∂(xʸ)/∂x = y·x^(y−1)`; at a zero base, `1` for `y = 1` (`x¹` is `x`) and `0` for every
    /// other exponent: the forward duals' convention at `x = 0` (`DualT::pow`, `Dual2::powd`,
    /// `Taylor::pow`, the lane `pow` above), which [`tangent`] and [`reverse`] must share. Taken
    /// literally, `0.56·0^(−0.44)` is `inf`, and `inf` times a zero tangent is `NaN`: a
    /// Rosenbrock `J` with a `NaN` entry leaves `W` singular at every step size, so a Hill term
    /// below 1 on a concentration that starts at zero never took a stiff step (#3158). The power
    /// runs on `1` at the zero base, so the discarded arm stays finite, and there `y·1^(y−1)`
    /// is already the `1` that `y = 1` keeps.
    ///
    /// The flat `0` assumes the base has no sensitivity where it is exactly 0, as a state before
    /// its first input does. A base that reaches exactly 0 while depending on a parameter gets a
    /// finite, quietly wrong slope here, where the literal slope declined it to finite
    /// differences (#3170 review).
    fn powf_base_slope(&mut self, x: V, y: V) -> V {
        let (z, one) = (self.k(0.0), self.k(1.0));
        let at0 = self.push(Inst::Cmp(Cc::Eq, x, z));
        let xs = self.push(Inst::Select(at0, one, x));
        let ym1 = self.push(Inst::Sub(y, one));
        let p = self.push(Inst::Powf(xs, ym1));
        let d = self.push(Inst::Mul(y, p));
        let not_linear = self.push(Inst::Cmp(Cc::Ne, y, one));
        let flat = self.push(Inst::And(at0, not_linear));
        self.push(Inst::Select(flat, z, d))
    }

    /// This function as a kernel keeps it to run and lower: its instructions at their length,
    /// without `live`, which only the transforms read ([`reverse`], [`tangent`],
    /// [`dedup_calls`]). A fit keeps thousands of kernels' IR live (#3010), and `live` is a
    /// third of it.
    pub(super) fn into_kernel(mut self) -> Self {
        self.live = Vec::new();
        self.insts.shrink_to_fit();
        self
    }
}

/// `x` seven bits a byte, the lowest first: a small number is one.
pub(super) fn put_varint(to: &mut Vec<u8>, mut x: u32) {
    while x >= 0x80 {
        to.push(x as u8 | 0x80);
        x >>= 7;
    }
    to.push(x as u8);
}

/// The [`put_varint`] at `from[*at..]`, `at` moved past it.
#[inline]
pub(super) fn take_varint(from: &[u8], at: &mut usize) -> u32 {
    let (mut x, mut s) = (0, 0);
    loop {
        let y = from[*at];
        *at += 1;
        x |= u32::from(y & 0x7f) << s;
        if y < 0x80 {
            return x;
        }
        s += 7;
    }
}

/// `x − from` as a number that is small where the two are near, either way ([`undiff`] back).
pub(super) fn diff(x: u32, from: u32) -> u32 {
    let y = x.wrapping_sub(from) as i32;
    (y << 1 ^ y >> 31) as u32
}

#[inline]
pub(super) fn undiff(d: u32, from: u32) -> u32 {
    from.wrapping_add(d >> 1 ^ (d & 1).wrapping_neg())
}

/// A kernel's function while nothing runs it: per instruction which of the function's distinct
/// ones it is, operands and offset aside, then those as differences. A few bytes for sixteen.
pub(super) struct Packed {
    n_args: u8,
    n: usize,
    kinds: Vec<Inst>,
    bytes: Vec<u8>,
}

impl Packed {
    /// `f`, of a kernel ([`Func::into_kernel`]).
    pub(super) fn new(f: &Func) -> Self {
        let mut seen: std::collections::HashMap<Inst, u32, super::kernel_jit::FxBuild> =
            Default::default();
        let mut p =
            Packed { n_args: f.n_args, n: f.insts.len(), kinds: Vec::new(), bytes: Vec::new() };
        let mut last = 0;
        for (i, &inst) in f.insts.iter().enumerate() {
            let (ops, k) = operands(&inst);
            let mut kind = remap(inst, |_| 0);
            let off = match &mut kind {
                Inst::Load { off, .. } | Inst::Store { off, .. } => Some(std::mem::take(off)),
                _ => None,
            };
            let id = *seen.entry(kind).or_insert_with(|| {
                p.kinds.push(kind);
                p.kinds.len() as u32 - 1
            });
            put_varint(&mut p.bytes, id);
            for &x in &ops[..k] {
                put_varint(&mut p.bytes, i as u32 - x);
            }
            if let Some(off) = off {
                put_varint(&mut p.bytes, diff(off, last));
                last = off;
            }
        }
        p.kinds.shrink_to_fit();
        p.bytes.shrink_to_fit();
        p
    }
    pub(super) fn unpack(&self) -> Func {
        let mut f = Func::new(self.n_args);
        f.insts.reserve_exact(self.n);
        let (at, mut last) = (std::cell::Cell::new(0), 0);
        let take = || {
            let mut p = at.get();
            let x = take_varint(&self.bytes, &mut p);
            at.set(p);
            x
        };
        for i in 0..self.n as u32 {
            let kind = self.kinds[take() as usize];
            let mut inst = remap(kind, |_| i - take());
            if let Inst::Load { off, .. } | Inst::Store { off, .. } = &mut inst {
                last = undiff(take(), last);
                *off = last;
            }
            f.insts.push(inst);
        }
        f
    }
    #[cfg(test)]
    pub(super) fn bytes(&self) -> usize {
        self.bytes.len() + self.kinds.len() * std::mem::size_of::<Inst>()
    }
}

pub use crate::sens::num::vm::Layout;

/// The packed payload's entries of row `k`: `(l, t)` with `h_t = ∂²/∂η_k∂η_l`. The contracted
/// payload (`Layout::th`) is one entry of all rows, which a product adds to ([`Lower::cross`]).
pub(super) fn pairs(layout: &Layout, k: usize) -> Vec<(usize, usize)> {
    if layout.m == 0 || layout.th {
        Vec::new()
    } else {
        (0..=k).map(|l| (l, k * (k + 1) / 2 + l)).collect()
    }
}

/// The widest dual the native code serves (lanes); a wider one keeps the register code.
pub(super) const MAX_LANES: usize = 256;

/// The direction counts a native function can be built for.
const MAX_N: usize = 48;

/// Every layout a native function can be built for has a fixed slot, so a call finds its
/// function with one index instead of a lookup: `f64`, then the first-order duals, the
/// packed second-order ones and the contracted ones, each by direction count and by
/// whether its constant operands run as full products (`wide`); the tangent layouts of `f64`
/// (`Layout::tan`, the exact Jacobian) by direction count.
pub(super) const N_SLOTS: usize = 2 * (1 + 4 * MAX_N);

pub(super) const fn slot(l: Layout) -> Option<usize> {
    let n = l.n as usize;
    let base = if n == 0 {
        let tan = l.tan as usize;
        if l.m != 0 || tan > MAX_N {
            return None;
        }
        // `f64` and its forward tangents (`tangent_packed`), after the dual slots.
        if tan == 0 {
            0
        } else {
            3 * MAX_N + tan
        }
    } else {
        if l.tan != 0 {
            return None;
        }
        if n > MAX_N || l.lanes() > MAX_LANES {
            return None;
        }
        let m = l.m as usize;
        if m == 0 && !l.th {
            n
        } else if !l.th && m == n * (n + 1) / 2 {
            MAX_N + n
        } else if l.th && m == 1 {
            2 * MAX_N + n
        } else {
            return None;
        }
    };
    Some(2 * base + l.wide as usize)
}

/// One value's lanes.
type Lanes = Vec<V>;

/// An `if` [`Lower`] is inside: its condition, and each arm's results so far.
struct Arm {
    /// The condition's value is `0`: the else arm is taken.
    is_else: V,
    /// The conditions the else arm and the code around the `if` are live under.
    else_live: Option<V>,
    outer: Option<V>,
    /// Where the `if` ends, known once the then arm's [`Flat::Jump`] is reached.
    end: Option<usize>,
    then_vals: Vec<(u32, Lanes)>,
    else_vals: Vec<(u32, Lanes)>,
}

/// Emits [`Flat`] instructions over a [`Layout`]'s lanes into a [`Func`].
pub(super) struct Lower<'a> {
    pub(super) f: &'a mut Func,
    pub(super) layout: Layout,
    regs: Vec<Lanes>,
    arms: Vec<Arm>,
    /// What each result's tangents are of its operands', where a pair pass reads it
    /// ([`pairs_reverse`]).
    rels: Option<Vec<Relation>>,
}

impl<'a> Lower<'a> {
    pub fn new(f: &'a mut Func, layout: Layout, n_regs: usize) -> Self {
        Lower { f, layout, regs: vec![Vec::new(); n_regs], arms: Vec::new(), rels: None }
    }
    fn note(&mut self, out: &[V], rel: impl FnOnce() -> Rel) {
        if let Some(r) = self.rels.as_mut().filter(|_| out.len() > 1) {
            r.push(Relation { out: out.to_vec(), rel: rel(), live: self.f.cur });
        }
    }
    fn note_sum(&mut self, out: &[V], terms: &[(&[V], Slope)]) {
        self.note(out, || Rel::Sum(terms.iter().map(|&(x, s)| (x.to_vec(), s)).collect()));
    }
    /// Close every `if` that ends at instruction `at`: each value its arms write becomes the
    /// select of the else arm's lanes on `is_else` over the then arm's. A caller that walks
    /// the program calls it at every instruction index, whether or not it emits that
    /// instruction, and once at the end.
    pub(super) fn reach(&mut self, at: usize) {
        while self.arms.last().is_some_and(|a| a.end == Some(at)) {
            let arm = self.arms.pop().expect("checked");
            self.f.cur = arm.outer;
            for (d, t) in &arm.then_vals {
                let e = &arm
                    .else_vals
                    .iter()
                    .find(|(x, _)| x == d)
                    .expect("both arms write an `if`'s value")
                    .1;
                let l = self.select(arm.is_else, e, t);
                self.set(*d, l);
            }
        }
    }
    /// The conjunction of the current condition with `c`.
    fn within(&mut self, c: V) -> Option<V> {
        Some(match self.f.cur {
            None => c,
            Some(o) => self.f.push(Inst::And(o, c)),
        })
    }
    /// An `if`'s control instruction: open it, switch to its else arm, or record an arm's
    /// result.
    fn control(&mut self, f: &Flat) {
        match *f {
            Flat::Branch { c, .. } => {
                let c0 = self.regs[c as usize][0];
                let z = self.k(0.0);
                let is_else = self.ins(Inst::Cmp(Cc::Eq, c0, z));
                let is_then = self.ins(Inst::Cmp(Cc::Ne, c0, z));
                let outer = self.f.cur;
                let then_live = self.within(is_then);
                let else_live = self.within(is_else);
                self.arms.push(Arm {
                    is_else,
                    else_live,
                    outer,
                    end: None,
                    then_vals: Vec::new(),
                    else_vals: Vec::new(),
                });
                self.f.cur = then_live;
            }
            Flat::Jump { to } => {
                let arm = self.arms.last_mut().expect("a `Jump` closes a then arm");
                arm.end = Some(to as usize);
                self.f.cur = arm.else_live;
            }
            Flat::Move { d, a } => {
                let l = self.regs[a as usize].clone();
                let arm = self.arms.last_mut().expect("a `Move` ends an arm");
                if arm.end.is_none() {
                    arm.then_vals.push((d, l));
                } else {
                    arm.else_vals.push((d, l));
                }
            }
            _ => unreachable!("not a control instruction"),
        }
    }
    fn lanes(&self) -> usize {
        self.layout.lanes()
    }
    fn n(&self) -> usize {
        self.layout.n as usize
    }
    fn k(&mut self, c: f64) -> V {
        self.f.k(c)
    }
    fn ins(&mut self, i: Inst) -> V {
        self.f.push(i)
    }
    fn constant(&mut self, v: V) -> Lanes {
        let mut l = vec![v];
        for _ in 1..self.lanes() {
            let z = self.k(0.0);
            l.push(z);
        }
        l
    }
    pub(super) fn load(&mut self, arg: u8, index: usize) -> Lanes {
        let lanes = self.lanes();
        let l: Lanes = (0..lanes)
            .map(|j| self.ins(Inst::Load { arg, off: (index * lanes + j) as u32 }))
            .collect();
        self.note(&l, || Rel::Input(index));
        l
    }
    pub(super) fn store(&mut self, arg: u8, index: usize, l: &[V]) {
        let lanes = self.lanes();
        for (j, &v) in l.iter().enumerate() {
            self.ins(Inst::Store { arg, off: (index * lanes + j) as u32, v });
        }
    }
    pub(super) fn reg(&self, r: u32) -> Lanes {
        self.regs[r as usize].clone()
    }
    pub(super) fn set(&mut self, d: u32, l: Lanes) {
        self.regs[d as usize] = l;
    }
    fn select(&mut self, c: V, a: &[V], b: &[V]) -> Lanes {
        let o: Lanes = a.iter().zip(b).map(|(&x, &y)| self.ins(Inst::Select(c, x, y))).collect();
        self.note_sum(&o, &[(a, Slope::Where(c, true)), (b, Slope::Where(c, false))]);
        o
    }
    /// Lane by lane — every type's `+`.
    fn add(&mut self, a: &[V], b: &[V]) -> Lanes {
        let o: Lanes = a.iter().zip(b).map(|(&x, &y)| self.ins(Inst::Add(x, y))).collect();
        self.note_sum(&o, &[(a, Slope::One(false)), (b, Slope::One(false))]);
        o
    }
    /// Lane by lane — every type's `−`.
    fn sub(&mut self, a: &[V], b: &[V]) -> Lanes {
        let o: Lanes = a.iter().zip(b).map(|(&x, &y)| self.ins(Inst::Sub(x, y))).collect();
        self.note_sum(&o, &[(a, Slope::One(false)), (b, Slope::One(true))]);
        o
    }

    // ── The primitives, as `f64` and the forward dual's untaped bodies compute them (`+` and `−`
    // are lane by lane). ──

    /// `Σ_k a.g_k·b.g_k`: what the contracted payload of a product takes from its factors'
    /// tangents. Two sums side by side, which the lane packer runs as one.
    fn cross(&mut self, a: &[V], b: &[V]) -> V {
        let mut acc: Vec<V> = Vec::with_capacity(2);
        for k in 0..self.n() {
            let p = self.ins(Inst::Mul(a[1 + k], b[1 + k]));
            match acc.get(k % 2) {
                Some(&s) => acc[k % 2] = self.ins(Inst::Add(s, p)),
                None => acc.push(p),
            }
        }
        acc.into_iter().reduce(|x, y| self.ins(Inst::Add(x, y))).expect("a direction")
    }

    /// `mul_body`: `g_k = a.g_k·b.v + a.v·b.g_k`,
    /// `h_t = a.h_t·b.v + a.v·b.h_t + a.g_k·b.g_l + a.g_l·b.g_k`, left to right.
    fn mul(&mut self, a: &[V], b: &[V]) -> Lanes {
        let n = self.n();
        let mut out = vec![0; self.lanes()];
        out[0] = self.ins(Inst::Mul(a[0], b[0]));
        for k in 0..n {
            let x = self.ins(Inst::Mul(a[1 + k], b[0]));
            let y = self.ins(Inst::Mul(a[0], b[1 + k]));
            out[1 + k] = self.ins(Inst::Add(x, y));
            for (l, t) in pairs(&self.layout, k) {
                let h = 1 + n + t;
                let p = self.ins(Inst::Mul(a[h], b[0]));
                let q = self.ins(Inst::Mul(a[0], b[h]));
                let s = self.ins(Inst::Add(p, q));
                let r = self.ins(Inst::Mul(a[1 + k], b[1 + l]));
                let s = self.ins(Inst::Add(s, r));
                let r = self.ins(Inst::Mul(a[1 + l], b[1 + k]));
                out[h] = self.ins(Inst::Add(s, r));
            }
        }
        if self.layout.th {
            let p = self.ins(Inst::Mul(a[1 + n], b[0]));
            let q = self.ins(Inst::Mul(a[0], b[1 + n]));
            let s = self.ins(Inst::Add(p, q));
            let c = self.cross(a, b);
            out[1 + n] = self.ins(Inst::Add(s, c));
        }
        self.note(&out, || Rel::Mul(a.to_vec(), b.to_vec()));
        out
    }
    /// `div_body`: `q = a/b`, `ib = 1/b`, `g_k = (a.g_k − q·b.g_k)·ib`,
    /// `h_t = (a.h_t − g_k·b.g_l − g_l·b.g_k − q·b.h_t)·ib`.
    fn div(&mut self, a: &[V], b: &[V]) -> Lanes {
        let n = self.n();
        let mut out = vec![0; self.lanes()];
        let q = self.ins(Inst::Div(a[0], b[0]));
        out[0] = q;
        if self.lanes() == 1 {
            return out;
        }
        let one = self.k(1.0);
        let ib = self.ins(Inst::Div(one, b[0]));
        for k in 0..n {
            let t = self.ins(Inst::Mul(q, b[1 + k]));
            let d = self.ins(Inst::Sub(a[1 + k], t));
            out[1 + k] = self.ins(Inst::Mul(d, ib));
        }
        for k in 0..n {
            for (l, t) in pairs(&self.layout, k) {
                let h = 1 + n + t;
                let x = self.ins(Inst::Mul(out[1 + k], b[1 + l]));
                let s = self.ins(Inst::Sub(a[h], x));
                let x = self.ins(Inst::Mul(out[1 + l], b[1 + k]));
                let s = self.ins(Inst::Sub(s, x));
                let x = self.ins(Inst::Mul(q, b[h]));
                let s = self.ins(Inst::Sub(s, x));
                out[h] = self.ins(Inst::Mul(s, ib));
            }
        }
        if self.layout.th {
            let c = self.cross(&out, b);
            let s = self.ins(Inst::Sub(a[1 + n], c));
            let x = self.ins(Inst::Mul(q, b[1 + n]));
            let s = self.ins(Inst::Sub(s, x));
            out[1 + n] = self.ins(Inst::Mul(s, ib));
        }
        self.note(&out, || Rel::Div(a.to_vec(), b.to_vec(), ib));
        out
    }
    /// `x / y`, or the constant zero when `|y| < 1e-30` (`apply_binary_in`'s guard).
    ///
    /// The quotient the guard discards divides by `1` instead of the tiny `y`: the same
    /// values wherever it is kept, and finite where it is not, so the reverse pass's zero
    /// adjoint through the discarded arm stays zero (`0·∞` would be `NaN`).
    fn guarded_div(&mut self, a: &[V], b: &[V]) -> Lanes {
        let ay = self.ins(Inst::Abs(b[0]));
        let tiny = self.k(1e-30);
        let small = self.ins(Inst::Cmp(Cc::Lt, ay, tiny));
        let one = self.k(1.0);
        let mut bs = b.to_vec();
        bs[0] = self.ins(Inst::Select(small, one, b[0]));
        let q = self.div(a, &bs);
        let z = self.k(0.0);
        let zero = self.constant(z);
        self.select(small, &zero, &q)
    }
    /// A constant right operand: `f64`'s operator, or the dual's `add_c`/`sub_c`/
    /// `rsub_c`/`mul_c`/`div_c`.
    fn scalar(&mut self, op: Arith, a: &[V], c: f64) -> Lanes {
        let cv = self.k(c);
        let mut out = a.to_vec();
        match op {
            Arith::Add => out[0] = self.ins(Inst::Add(a[0], cv)),
            Arith::Sub => out[0] = self.ins(Inst::Sub(a[0], cv)),
            Arith::RSub => {
                // `constant(c) − self`: `0 − g`, which is `+0` where `−g` would be `−0`.
                out[0] = self.ins(Inst::Sub(cv, a[0]));
                for x in out.iter_mut().skip(1) {
                    let z = self.f.k(0.0);
                    *x = self.f.push(Inst::Sub(z, *x));
                }
                self.note_sum(&out, &[(a, Slope::One(true))]);
            }
            Arith::Mul if self.layout.wide => {
                let c = self.constant(cv);
                return self.mul(a, &c);
            }
            Arith::Mul => {
                for x in out.iter_mut() {
                    *x = self.f.push(Inst::Mul(*x, cv));
                }
                self.note_sum(&out, &[(a, Slope::Of(cv, false))]);
            }
            Arith::Div if self.layout.wide => {
                let c = self.constant(cv);
                return self.div(a, &c);
            }
            Arith::Div => {
                out[0] = self.ins(Inst::Div(a[0], cv));
                if self.lanes() > 1 {
                    let one = self.k(1.0);
                    let ib = self.ins(Inst::Div(one, cv));
                    for x in out.iter_mut().skip(1) {
                        *x = self.f.push(Inst::Mul(*x, ib));
                    }
                    self.note_sum(&out, &[(a, Slope::Of(ib, false))]);
                }
            }
        }
        out
    }
    /// `unary_body`: `φ(v) = hv`, `g_k = h1·g_k`, `h_t = h1·h_t + h2·g_k·g_l`.
    fn unary(&mut self, a: &[V], hv: V, h1: V, h2: Option<V>) -> Lanes {
        let n = self.n();
        let mut out = vec![0; self.lanes()];
        out[0] = hv;
        for k in 0..n {
            out[1 + k] = self.ins(Inst::Mul(h1, a[1 + k]));
            for (l, t) in pairs(&self.layout, k) {
                let h = 1 + n + t;
                let h2 = h2.expect("a payload has its second derivative");
                let x = self.ins(Inst::Mul(h1, a[h]));
                let y = self.ins(Inst::Mul(h2, a[1 + k]));
                let y = self.ins(Inst::Mul(y, a[1 + l]));
                out[h] = self.ins(Inst::Add(x, y));
            }
        }
        if self.layout.th {
            let h2 = h2.expect("a payload has its second derivative");
            let x = self.ins(Inst::Mul(h1, a[1 + n]));
            let c = self.cross(a, a);
            let half = self.k(0.5);
            let c = self.ins(Inst::Mul(half, c));
            let y = self.ins(Inst::Mul(h2, c));
            out[1 + n] = self.ins(Inst::Add(x, y));
        }
        self.note(&out, || Rel::Of(a.to_vec(), h1, h2));
        out
    }
    fn exp(&mut self, a: &[V]) -> Lanes {
        let e = self.ins(Inst::Call1(Shim1::Exp, a[0]));
        self.unary(a, e, e, Some(e))
    }
    /// the forward dual's `ln`, unguarded: `h1 = 1/x`, `h2 = −1/(x·x)`.
    fn ln(&mut self, a: &[V]) -> Lanes {
        let l = self.ins(Inst::Call1(Shim1::Ln, a[0]));
        if self.lanes() == 1 {
            return vec![l];
        }
        let one = self.k(1.0);
        let h1 = self.ins(Inst::Div(one, a[0]));
        let h2 = (self.layout.m > 0).then(|| {
            let m1 = self.k(-1.0);
            let xx = self.ins(Inst::Mul(a[0], a[0]));
            self.ins(Inst::Div(m1, xx))
        });
        self.unary(a, l, h1, h2)
    }
    /// the forward dual's `sqrt`, unguarded: `h1 = 0.5/s`, `h2 = −0.25/(s·s·s)`.
    fn sqrt(&mut self, a: &[V]) -> Lanes {
        let s = self.ins(Inst::Call1(Shim1::Sqrt, a[0]));
        if self.lanes() == 1 {
            return vec![s];
        }
        let half = self.k(0.5);
        let h1 = self.ins(Inst::Div(half, s));
        let h2 = (self.layout.m > 0).then(|| {
            let q = self.k(-0.25);
            let ss = self.ins(Inst::Mul(s, s));
            let sss = self.ins(Inst::Mul(ss, s));
            self.ins(Inst::Div(q, sss))
        });
        self.unary(a, s, h1, h2)
    }
    /// the forward dual's `inv_logit`: `u = 1/(1+e^{−x})`, `h1 = u(1−u)`, `h2 = h1(1−2u)`.
    fn inv_logit(&mut self, a: &[V]) -> Lanes {
        let one = self.k(1.0);
        let nx = self.ins(Inst::Neg(a[0]));
        let e = self.ins(Inst::Call1(Shim1::Exp, nx));
        let den = self.ins(Inst::Add(one, e));
        let u = self.ins(Inst::Div(one, den));
        if self.lanes() == 1 {
            return vec![u];
        }
        let omu = self.ins(Inst::Sub(one, u));
        let d1 = self.ins(Inst::Mul(u, omu));
        let h2 = (self.layout.m > 0).then(|| {
            let two = self.k(2.0);
            let tu = self.ins(Inst::Mul(two, u));
            let t = self.ins(Inst::Sub(one, tu));
            self.ins(Inst::Mul(d1, t))
        });
        self.unary(a, u, d1, h2)
    }
    /// the forward dual's `logit`: `ln(x/(1−x))`, `h1 = 1/(x(1−x))`, `h2 = −(1−2x)·h1·h1`.
    fn logit(&mut self, a: &[V]) -> Lanes {
        let one = self.k(1.0);
        let x = a[0];
        let omx = self.ins(Inst::Sub(one, x));
        let q = self.ins(Inst::Div(x, omx));
        let v = self.ins(Inst::Call1(Shim1::Ln, q));
        if self.lanes() == 1 {
            return vec![v];
        }
        let xo = self.ins(Inst::Mul(x, omx));
        let d1 = self.ins(Inst::Div(one, xo));
        let h2 = (self.layout.m > 0).then(|| {
            let two = self.k(2.0);
            let tx = self.ins(Inst::Mul(two, x));
            let t = self.ins(Inst::Sub(one, tx));
            let nt = self.ins(Inst::Neg(t));
            let p = self.ins(Inst::Mul(nt, d1));
            self.ins(Inst::Mul(p, d1))
        });
        self.unary(a, v, d1, h2)
    }
    /// the forward dual's `cos`: `h1 = −sin x`, `h2 = −cos x`.
    fn cos(&mut self, a: &[V]) -> Lanes {
        let c = self.ins(Inst::Call1(Shim1::Cos, a[0]));
        if self.lanes() == 1 {
            return vec![c];
        }
        let s = self.ins(Inst::Call1(Shim1::Sin, a[0]));
        let h1 = self.ins(Inst::Neg(s));
        let h2 = (self.layout.m > 0).then(|| self.ins(Inst::Neg(c)));
        self.unary(a, c, h1, h2)
    }
    /// the forward dual's `acos`: `s = 1 − x·x`, `h1 = −1/√s`, `h2 = −x/(s·√s)`.
    fn acos(&mut self, a: &[V]) -> Lanes {
        let v = self.ins(Inst::Call1(Shim1::Acos, a[0]));
        if self.lanes() == 1 {
            return vec![v];
        }
        let one = self.k(1.0);
        let xx = self.ins(Inst::Mul(a[0], a[0]));
        let s = self.ins(Inst::Sub(one, xx));
        let rs = self.ins(Inst::Call1(Shim1::Sqrt, s));
        let m1 = self.k(-1.0);
        let h1 = self.ins(Inst::Div(m1, rs));
        let h2 = (self.layout.m > 0).then(|| {
            let nx = self.ins(Inst::Neg(a[0]));
            let srs = self.ins(Inst::Mul(s, rs));
            self.ins(Inst::Div(nx, srs))
        });
        self.unary(a, v, h1, h2)
    }
    /// the forward dual's `ln_gamma`: `h1 = ψ(x)`, `h2 = ψ'(x)`.
    fn ln_gamma(&mut self, a: &[V]) -> Lanes {
        let v = self.ins(Inst::Call1(Shim1::LnGamma, a[0]));
        if self.lanes() == 1 {
            return vec![v];
        }
        let h1 = self.ins(Inst::Call1(Shim1::Digamma, a[0]));
        let h2 = (self.layout.m > 0).then(|| self.ins(Inst::Call1(Shim1::Trigamma, a[0])));
        self.unary(a, v, h1, h2)
    }
    /// A primitive `f(a, x)` from its partials `(i, j) ↦ ∂^(i+j)f`, second order first (the
    /// shim keeps the last point's partials to the highest order asked):
    /// `g_k = f_a·a_k + f_x·x_k`, `h_t = f_a·a_h + f_x·x_h + f_aa·a_k·a_l
    /// + f_ax·(a_k·x_l + a_l·x_k) + f_xx·x_k·x_l`.
    fn binary_prim(&mut self, a: &[V], x: &[V], part: impl Fn(u8, u8) -> Inst) -> Lanes {
        let n = self.n();
        let mut out = vec![0; self.lanes()];
        let second =
            (self.layout.m > 0).then(|| [part(2, 0), part(1, 1), part(0, 2)].map(|p| self.ins(p)));
        out[0] = self.ins(part(0, 0));
        if self.lanes() == 1 {
            return out;
        }
        let fa = self.ins(part(1, 0));
        let fx = self.ins(part(0, 1));
        for k in 0..n {
            let s = self.ins(Inst::Mul(fa, a[1 + k]));
            let t = self.ins(Inst::Mul(fx, x[1 + k]));
            out[1 + k] = self.ins(Inst::Add(s, t));
            for (l, t) in pairs(&self.layout, k) {
                let h = 1 + n + t;
                let [faa, fax, fxx] = second.expect("a payload has its second derivatives");
                let mut acc = self.ins(Inst::Mul(fa, a[h]));
                let y = self.ins(Inst::Mul(fx, x[h]));
                acc = self.ins(Inst::Add(acc, y));
                let y = self.ins(Inst::Mul(a[1 + k], a[1 + l]));
                let y = self.ins(Inst::Mul(faa, y));
                acc = self.ins(Inst::Add(acc, y));
                let y = self.ins(Inst::Mul(a[1 + k], x[1 + l]));
                let z = self.ins(Inst::Mul(a[1 + l], x[1 + k]));
                let y = self.ins(Inst::Add(y, z));
                let y = self.ins(Inst::Mul(fax, y));
                acc = self.ins(Inst::Add(acc, y));
                let y = self.ins(Inst::Mul(x[1 + k], x[1 + l]));
                let y = self.ins(Inst::Mul(fxx, y));
                out[h] = self.ins(Inst::Add(acc, y));
            }
        }
        if self.layout.th {
            let [faa, fax, fxx] = second.expect("a payload has its second derivatives");
            let p = self.ins(Inst::Mul(fa, a[1 + n]));
            let q = self.ins(Inst::Mul(fx, x[1 + n]));
            let mut acc = self.ins(Inst::Add(p, q));
            let half = self.k(0.5);
            for (f, u, w, square) in [(faa, a, a, true), (fax, a, x, false), (fxx, x, x, true)] {
                let c = self.cross(u, w);
                let c = if square { self.ins(Inst::Mul(half, c)) } else { c };
                let y = self.ins(Inst::Mul(f, c));
                acc = self.ins(Inst::Add(acc, y));
            }
            out[1 + n] = acc;
        }
        self.note(&out, || {
            Rel::OfTwo(
                a.to_vec(),
                x.to_vec(),
                (0..4).map(|i| [0, 1, 2, 3].map(|j| part(i, j))).collect(),
            )
        });
        out
    }
    fn gamma_pq(
        &mut self, a: &[V], x: &[V], kind: crate::stats::special::Bivariate, i: u8, j: u8,
    ) -> Lanes {
        let (av, xv) = (a[0], x[0]);
        self.binary_prim(a, x, |di, dj| Inst::Gamma { kind, i: i + di, j: j + dj, a: av, x: xv })
    }
    /// A unary primitive whose `k`-th derivative is `Call1(shim(k), x)`.
    fn unary_chain(&mut self, a: &[V], shim: impl Fn(u8) -> Shim1) -> Lanes {
        let v = self.ins(Inst::Call1(shim(0), a[0]));
        if self.lanes() == 1 {
            return vec![v];
        }
        let h1 = self.ins(Inst::Call1(shim(1), a[0]));
        let h2 = (self.layout.m > 0).then(|| self.ins(Inst::Call1(shim(2), a[0])));
        self.unary(a, v, h1, h2)
    }
    fn neg(&mut self, a: &[V]) -> Lanes {
        let o: Lanes = a.iter().map(|&x| self.ins(Inst::Neg(x))).collect();
        self.note_sum(&o, &[(a, Slope::One(true))]);
        o
    }
    /// the forward dual's `pow`: a constant exponent (no tangent) is `powf` lifted with
    /// `h1 = n·powf(a, n − 1)` and `h2 = n·(n − 1)·powf(a, n − 2)` (the constant `powf(a,
    /// n)` at `a = 0`, except `n = 1`, which stays the lifted `a`: `x¹` is `x`, #3158);
    /// otherwise `exp(e · ln a)`, except at `a = 0`, where it is that same constant-exponent
    /// arm (#3194).
    ///
    /// Every arm is computed and the selects keep one, so an arm a select discards runs on
    /// a safe operand (`1`) instead: the kept arm's values are unchanged, and the discarded
    /// ones stay finite, so the reverse pass's zero adjoint through them stays zero.
    fn pow(&mut self, a: &[V], e: &[V]) -> Lanes {
        if self.lanes() == 1 {
            return vec![self.ins(Inst::Powf(a[0], e[0]))];
        }
        let (av, n) = (a[0], e[0]);
        let z = self.k(0.0);
        let one = self.k(1.0);
        let a_zero = self.ins(Inst::Cmp(Cc::Eq, av, z));
        // `zero_tan`: every tangent `== 0.0` (so `−0.0` counts as zero); the payload is not
        // consulted. Without tangents every exponent is constant.
        let mut all_zero: Option<V> = None;
        for k in 0..self.n() {
            let z = self.k(0.0);
            let is = self.ins(Inst::Cmp(Cc::Eq, e[1 + k], z));
            all_zero = Some(match all_zero {
                None => is,
                Some(acc) => self.ins(Inst::And(acc, is)),
            });
        }
        let pv = self.ins(Inst::Powf(av, n));
        // The lifted arm, kept for `a ≠ 0`.
        let al = self.ins(Inst::Select(a_zero, one, av));
        let nm1 = self.ins(Inst::Sub(n, one));
        let pm1 = self.ins(Inst::Powf(al, nm1));
        let h1 = self.ins(Inst::Mul(n, pm1));
        let h2 = (self.layout.m > 0).then(|| {
            let one = self.k(1.0);
            let nm1 = self.ins(Inst::Sub(n, one));
            let nn = self.ins(Inst::Mul(n, nm1));
            let two = self.k(2.0);
            let nm2 = self.ins(Inst::Sub(n, two));
            let pm2 = self.ins(Inst::Powf(al, nm2));
            self.ins(Inst::Mul(nn, pm2))
        });
        let mut a_l = a.to_vec();
        a_l[0] = al;
        let lifted = self.unary(&a_l, pv, h1, h2);
        let flat = self.constant(pv);
        let not_linear = self.ins(Inst::Cmp(Cc::Ne, n, one));
        let flat_at = self.ins(Inst::And(a_zero, not_linear));
        let const_exp = self.select(flat_at, &flat, &lifted);
        let Some(cond) = all_zero else {
            return const_exp;
        };
        // The general arm, kept when the exponent carries a tangent and `a ≠ 0`. At `a = 0`
        // it would read `ln 0 = −∞` (a `0/0` tangent, #3194); there the constant-exponent
        // arm's flat `0ᵉ` is kept, the same convention, and `ln` runs on the safe `1`.
        let keep = self.ins(Inst::Or(cond, a_zero));
        let ones = self.constant(one);
        let a_g = self.select(keep, &ones, a);
        let l = self.ln(&a_g);
        let el = self.mul(e, &l);
        let general = self.exp(&el);
        self.select(keep, &const_exp, &general)
    }

    /// Emit register instruction `at` (after [`Self::reach`]ing it); `args` are the argument
    /// indices of `u`, `params`, `seeds` and `du`.
    pub(super) fn flat(&mut self, at: usize, f: &Flat, args: [u8; 4]) {
        self.reach(at);
        match f {
            Flat::Branch { .. } | Flat::Jump { .. } | Flat::Move { .. } => self.control(f),
            _ => emit(self, f, args),
        }
    }
    fn abs(&mut self, a: &[V]) -> Lanes {
        // `f64::abs` on one lane; the forward dual's `abs`'s `v ≥ 0` select on a dual.
        if self.lanes() == 1 {
            return vec![self.ins(Inst::Abs(a[0]))];
        }
        let z = self.k(0.0);
        let nonneg = self.ins(Inst::Cmp(Cc::Ge, a[0], z));
        let n = self.neg(a);
        self.select(nonneg, a, &n)
    }
}

/// Emit one register instruction; `args` are the argument indices of `u`,
/// `params`, `seeds` and `du`.
pub(super) fn emit(al: &mut Lower<'_>, f: &Flat, args: [u8; 4]) {
    let [u, params, seeds, du] = args;
    match *f {
        Flat::LoadState { d, i } => {
            let l = al.load(u, i as usize);
            al.set(d, l);
        }
        Flat::LoadParam { d, slot } => {
            let l = al.load(params, slot as usize);
            al.set(d, l);
        }
        Flat::LoadSeed { d, k } => {
            let l = al.load(seeds, k as usize);
            al.set(d, l);
        }
        Flat::LoadK { d, c } => {
            let v = al.k(c);
            let l = al.constant(v);
            al.set(d, l);
        }
        Flat::Add { d, a, b } => {
            let l = al.add(&al.reg(a), &al.reg(b));
            al.set(d, l);
        }
        Flat::Sub { d, a, b } => {
            let l = al.sub(&al.reg(a), &al.reg(b));
            al.set(d, l);
        }
        // `rsub_in`: `self = rhs − self`.
        Flat::RSub { d, a, b } => {
            let l = al.sub(&al.reg(b), &al.reg(a));
            al.set(d, l);
        }
        Flat::Mul { d, a, b } => {
            let l = al.mul(&al.reg(a), &al.reg(b));
            al.set(d, l);
        }
        Flat::Div { d, a, b } => {
            let l = al.guarded_div(&al.reg(a), &al.reg(b));
            al.set(d, l);
        }
        Flat::DivRaw { d, a, b } => {
            let l = al.div(&al.reg(a), &al.reg(b));
            al.set(d, l);
        }
        Flat::AddK { d, a, c }
        | Flat::SubK { d, a, c }
        | Flat::RSubK { d, a, c }
        | Flat::MulK { d, a, c }
        | Flat::DivK { d, a, c } => {
            let op = match *f {
                Flat::AddK { .. } => Arith::Add,
                Flat::SubK { .. } => Arith::Sub,
                Flat::RSubK { .. } => Arith::RSub,
                Flat::MulK { .. } => Arith::Mul,
                _ => Arith::Div,
            };
            // `apply_scalar_in`'s guard, decided here on the literal: a division by
            // `|c| < 1e-30` is the constant zero.
            let l = if op == Arith::Div && c.abs() < 1e-30 {
                let z = al.k(0.0);
                al.constant(z)
            } else {
                al.scalar(op, &al.reg(a), c)
            };
            al.set(d, l);
        }
        Flat::Pow { d, a, e } => {
            let l = al.pow(&al.reg(a), &al.reg(e));
            al.set(d, l);
        }
        Flat::GammaPq { d, a, x, kind, i, j } => {
            let l = al.gamma_pq(&al.reg(a), &al.reg(x), kind, i, j);
            al.set(d, l);
        }
        Flat::Unary { d, op, a } => {
            let x = al.reg(a);
            let l = match op {
                Unary::Exp => al.exp(&x),
                Unary::Sqrt => {
                    // `PkNum::sqrt`'s flat arm (#2892): at a non-positive argument the constant
                    // `√x` (a zero keeps its sign, a negative stays `NaN`) with zero jets. The
                    // dead `sqrt` runs on `1`, so neither arm computes an `inf` or a `NaN` a
                    // reverse pass could multiply into an adjoint.
                    let z = al.k(0.0);
                    let one = al.k(1.0);
                    let pos = al.ins(Inst::Cmp(Cc::Gt, x[0], z));
                    let ones = al.constant(one);
                    let g = al.select(pos, &x, &ones);
                    let root = al.sqrt(&g);
                    // The constant's value `√x` with no dependence on `x` for a reverse pass:
                    // `±0 · 0` keeps a zero's sign, and a negative argument is `NaN`.
                    let nonneg = al.ins(Inst::Cmp(Cc::Ge, x[0], z));
                    let zero = al.ins(Inst::Select(nonneg, x[0], z));
                    let v0 = al.ins(Inst::Mul(zero, z));
                    let nan = al.k(f64::NAN);
                    let v1 = al.ins(Inst::Select(nonneg, v0, nan));
                    let flat = al.constant(v1);
                    al.select(pos, &root, &flat)
                }
                Unary::InvLogit => al.inv_logit(&x),
                Unary::Logit => al.logit(&x),
                Unary::Cos => al.cos(&x),
                Unary::Acos => al.acos(&x),
                Unary::LnRaw => al.ln(&x),
                Unary::StopGrad => {
                    let v = al.ins(Inst::StopGrad(x[0]));
                    al.constant(v)
                }
                Unary::Sin => {
                    al.unary_chain(&x, &|k| [Shim1::Sin, Shim1::Cos, Shim1::NegSin][k as usize % 3])
                }
                Unary::Digamma => al.unary_chain(&x, &|k| Shim1::polygamma(1 + k)),
                Unary::Trigamma => al.unary_chain(&x, &|k| Shim1::polygamma(2 + k)),
                Unary::Tetragamma => al.unary_chain(&x, &|k| Shim1::polygamma(3 + k)),
                Unary::ExpRel(k) => al.unary_chain(&x, &|j| Shim1::ExpRel(k + j)),
                Unary::Jet(f, k) => al.unary_chain(&x, &|j| Shim1::Jet(f, k + j)),
                Unary::LnGamma => al.ln_gamma(&x),
                Unary::Ln => {
                    // `guard_floor(1e-30)`: `f64::max` (a NaN floors) on one lane,
                    // the forward dual's `!(v ≥ lo)` → `constant(lo)` on a dual — the same test.
                    let lo = al.k(1e-30);
                    let keep = al.ins(Inst::Cmp(Cc::Ge, x[0], lo));
                    let floor = al.constant(lo);
                    let g = al.select(keep, &x, &floor);
                    al.ln(&g)
                }
                Unary::SqrtRhs => {
                    // `apply_unary`'s `Sqrt`: the type's `sqrt` of a positive argument, else
                    // the constant `±0` (a `−0.0` or `+0` argument) or `+0` (negative, `NaN`).
                    // The dead `sqrt` runs on `1`, so neither arm computes an `inf` or a
                    // `NaN` a reverse pass could multiply into an adjoint; the constant's
                    // value is `select(v ≥ 0, v, 0) · 0`, which keeps a zero's sign and has a
                    // zero derivative.
                    let z = al.k(0.0);
                    let one = al.k(1.0);
                    let pos = al.ins(Inst::Cmp(Cc::Gt, x[0], z));
                    let ones = al.constant(one);
                    let g = al.select(pos, &x, &ones);
                    let root = al.sqrt(&g);
                    let nonneg = al.ins(Inst::Cmp(Cc::Ge, x[0], z));
                    let zero = al.ins(Inst::Select(nonneg, x[0], z));
                    let v0 = al.ins(Inst::Mul(zero, z));
                    let flat = al.constant(v0);
                    al.select(pos, &root, &flat)
                }
                Unary::Abs => al.abs(&x),
                Unary::Floor => {
                    let v = al.ins(Inst::Floor(x[0]));
                    al.constant(v)
                }
                Unary::Ceil => {
                    let v = al.ins(Inst::Ceil(x[0]));
                    al.constant(v)
                }
                Unary::Round => {
                    let v = al.ins(Inst::Call1(Shim1::Round, x[0]));
                    al.constant(v)
                }
            };
            al.set(d, l);
        }
        Flat::Deriv { state, a } => {
            let x = al.reg(a);
            al.store(du, state as usize, &x);
        }
        // A condition is the dual constant `0` or `1`, as the interpreter pushes it.
        Flat::Cmp { d, cc, a, b } => {
            let (x, y) = (al.reg(a)[0], al.reg(b)[0]);
            let c = al.ins(Inst::Cmp(cc, x, y));
            let l = bool01(al, c);
            al.set(d, l);
        }
        Flat::And { d, a, b } | Flat::Or { d, a, b } => {
            let z = al.k(0.0);
            let (x, y) = (al.reg(a)[0], al.reg(b)[0]);
            let x = al.ins(Inst::Cmp(Cc::Ne, x, z));
            let y = al.ins(Inst::Cmp(Cc::Ne, y, z));
            let c = al.ins(match *f {
                Flat::And { .. } => Inst::And(x, y),
                _ => Inst::Or(x, y),
            });
            let l = bool01(al, c);
            al.set(d, l);
        }
        Flat::Not { d, a } => {
            let z = al.k(0.0);
            let x = al.reg(a)[0];
            let c = al.ins(Inst::Cmp(Cc::Eq, x, z));
            let l = bool01(al, c);
            al.set(d, l);
        }
        // Ordered equality is false exactly for a `NaN`.
        Flat::Present { d, a } => {
            let x = al.reg(a)[0];
            let c = al.ins(Inst::Cmp(Cc::Eq, x, x));
            let l = bool01(al, c);
            al.set(d, l);
        }
        Flat::HostArg { a } => {
            let x = al.reg(a)[0];
            al.ins(Inst::HostArg(x));
        }
        Flat::Host { f } => {
            al.ins(Inst::Host(f));
        }
        Flat::HostOut { d, k } => {
            let v = al.ins(Inst::HostOut(k));
            let l = al.constant(v);
            al.set(d, l);
        }
        Flat::LoopArg { .. } | Flat::Loop { .. } | Flat::LoopOut { .. } => {
            unreachable!("a loop call is the plan's, never a chunk's")
        }
        Flat::Gate { .. } => unreachable!("resolved per variant before lowering"),
        Flat::Select { d, c, a, b } => {
            let z = al.k(0.0);
            let cv = al.reg(c)[0];
            let cond = al.ins(Inst::Cmp(Cc::Ne, cv, z));
            let l = al.select(cond, &al.reg(a), &al.reg(b));
            al.set(d, l);
        }
        Flat::Branch { .. } | Flat::Jump { .. } | Flat::Move { .. } => {
            unreachable!("`Lower::flat` handles an `if`'s control instructions")
        }
    }
}

/// `T::from_f64(if c { 1 } else { 0 })`.
fn bool01(al: &mut Lower<'_>, c: V) -> Lanes {
    let one = al.k(1.0);
    let z = al.k(0.0);
    let v = al.ins(Inst::Select(c, one, z));
    al.constant(v)
}

/// The whole program over `layout`: `fn(u, params, seeds, du)`.
pub(super) fn forward(code: &[Flat], n_regs: usize, layout: Layout) -> Func {
    let mut f = Func::new(4);
    let mut l = Lower::new(&mut f, layout, n_regs);
    for (at, i) in code.iter().enumerate() {
        l.flat(at, i, [0, 1, 2, 3]);
    }
    l.reach(code.len());
    f
}

/// `f` with each repeated host call `Call1(s, x)` replaced by its first occurrence: a shim is a
/// pure function, so the repeat is the same bits, and the derivative passes emit one each time
/// they reach a primitive's next order (`exprel`'s `h₁` from the value's chain, again from its
/// tangent). Only on a function with no `if` arms (every `live` is `None`, as [`tangent`] and
/// [`reverse`] leave a folded chunk), so the first occurrence dominates the repeat; the
/// returned `prefix` counts what stays of the first `prefix` instructions.
///
/// Instructions nothing reads go too: a reverse writes the adjoint of every operand, a literal's
/// and a stopped value's as well, and a forward would keep the values those read ([`taped`]).
pub(super) fn dedup_calls(mut f: Func, prefix: usize) -> (Func, usize) {
    if f.live.iter().any(Option::is_some) {
        return (f, prefix);
    }
    f.live = Vec::new();
    let mut used = vec![false; f.insts.len()];
    for (i, inst) in f.insts.iter().enumerate().rev() {
        // No kernel stores a literal's adjoint (argument 6).
        used[i] |= matches!(inst, Inst::HostArg(_) | Inst::Host(_))
            || matches!(inst, Inst::Store { arg, .. } if *arg != 6);
        if used[i] {
            let (ops, k) = operands(inst);
            ops[..k].iter().for_each(|&x| used[x as usize] = true);
        }
    }
    let mut map: Vec<V> = Vec::with_capacity(f.insts.len());
    let mut seen: std::collections::HashMap<(Shim1, V), V, super::kernel_jit::FxBuild> =
        Default::default();
    let (mut n, mut kept_prefix) = (0, 0);
    for i in 0..f.insts.len() {
        if !used[i] {
            map.push(V::MAX);
            continue;
        }
        let inst = remap(f.insts[i], |x| map[x as usize]);
        if let Inst::Call1(s, x) = inst {
            let v = *seen.entry((s, x)).or_insert(n as V);
            if v != n as V {
                map.push(v);
                continue;
            }
        }
        map.push(n as V);
        f.insts[n] = inst;
        n += 1;
        if i < prefix {
            kept_prefix += 1;
        }
    }
    f.insts.truncate(n);
    (f, kept_prefix)
}

/// `ln x` of a power's base for the exponent's derivative, and whether it applies (`x > 0`).
/// The log runs on `1` where it does not, so the arm a select discards stays finite: a zero
/// adjoint through `ln 0` is `0·(−∞) = NaN`, which declined the second-order pass at any exponent
/// (#3173).
///
/// That pass is the reverse *of* [`tangent`], so only `tangent`'s arm needs it. [`reverse`]'s
/// arm uses it to mirror `tangent`: the forward over a reverse (`tangent_reverse_rows`) takes
/// the selected arm's tangent, and its bits are the same with the raw `ln` (probed at x = 0,
/// y = 0.5 and 1.6, #3170 review r2).
fn pow_ln_base(b: &mut Func, x: V) -> (V, V) {
    let (z, one) = (b.k(0.0), b.k(1.0));
    let pos = b.push(Inst::Cmp(Cc::Gt, x, z));
    let safe = b.push(Inst::Select(pos, x, one));
    (b.push(Inst::Call1(Shim1::Ln, safe)), pos)
}

/// The reverse pass of a forward [`Func`] of `n` arguments: a function of `2n` arguments
/// whose argument `n + a` is the adjoint buffer of argument `a`, laid out like it.
///
/// It runs the forward instructions, seeds each stored value's adjoint from its output's
/// adjoint buffer (the last store to a location is the one that counts), applies every
/// instruction's local derivative in reverse order, and adds each loaded location's
/// adjoint into its input's adjoint buffer. Conditions carry no derivative; a select
/// passes the adjoint to the operand it chose; an instruction emitted in an `if` arm
/// contributes its local derivatives only where that arm is live ([`Func::live`]).
pub(super) fn reverse(fwd: &Func) -> Func {
    reverse_maps(fwd).0
}

/// An adjoint: its value, and whether it is that value's negative.
type Signed = (V, bool);

/// [`reverse`], with where each forward instruction and its adjoint are in it.
fn reverse_maps(fwd: &Func) -> (Func, Vec<V>, Vec<Option<Signed>>) {
    let n = fwd.n_args;
    let mut b = Func::new(2 * n);
    // The forward instructions, unchanged (a store has no value and is dropped).
    let mut map = vec![V::MAX; fwd.insts.len()];
    let mut last_store = std::collections::HashMap::new();
    for (i, inst) in fwd.insts.iter().enumerate() {
        let r = |x: V| map[x as usize];
        let m = match *inst {
            Inst::Store { arg, off, v } => {
                last_store.insert((arg, off), v);
                continue;
            }
            Inst::Load { .. } | Inst::Const(_) => *inst,
            Inst::Add(x, y) => Inst::Add(r(x), r(y)),
            Inst::Sub(x, y) => Inst::Sub(r(x), r(y)),
            Inst::Mul(x, y) => Inst::Mul(r(x), r(y)),
            Inst::Div(x, y) => Inst::Div(r(x), r(y)),
            Inst::Neg(x) => Inst::Neg(r(x)),
            Inst::Abs(x) => Inst::Abs(r(x)),
            Inst::Floor(x) => Inst::Floor(r(x)),
            Inst::Ceil(x) => Inst::Ceil(r(x)),
            Inst::Call1(s, x) => Inst::Call1(s, r(x)),
            Inst::Powf(x, y) => Inst::Powf(r(x), r(y)),
            Inst::Gamma { kind, i, j, a, x } => Inst::Gamma { kind, i, j, a: r(a), x: r(x) },
            Inst::Cmp(c, x, y) => Inst::Cmp(c, r(x), r(y)),
            Inst::And(x, y) => Inst::And(r(x), r(y)),
            Inst::Or(x, y) => Inst::Or(r(x), r(y)),
            Inst::Select(c, x, y) => Inst::Select(r(c), r(x), r(y)),
            Inst::HostArg(x) => Inst::HostArg(r(x)),
            Inst::StopGrad(x) => Inst::StopGrad(r(x)),
            Inst::Host(_) | Inst::HostOut(_) => *inst,
        };
        map[i] = b.push(m);
    }
    // Adjoints, indexed by forward instruction: a value and whether the adjoint is its negative.
    // The rules below are linear in the adjoint, so its sign passes through them, and rounding is
    // the same for both signs: `x + (−y)` is `x − y`, `(−x)/y` is `−(x/y)`.
    let mut adj: Vec<Option<(V, bool)>> = vec![None; fwd.insts.len()];
    // The condition the instruction being differentiated is live under, in `b`, and the sign of
    // its adjoint.
    let mut live: (Option<V>, bool) = (None, false);
    fn add(b: &mut Func, sum: Option<(V, bool)>, (d, neg): (V, bool)) -> (V, bool) {
        match sum {
            None => (d, neg),
            Some((s, n)) if n == neg => (b.push(Inst::Add(s, d)), n),
            Some((s, false)) => (b.push(Inst::Sub(s, d)), false),
            Some((s, true)) => (b.push(Inst::Sub(d, s)), false),
        }
    }
    fn acc(
        b: &mut Func, adj: &mut [Option<(V, bool)>], (live, neg): (Option<V>, bool), x: V, d: V,
        negate: bool,
    ) {
        // A dead arm's derivative is an exact zero, whatever its values were.
        let d = match live {
            Some(c) => {
                let z = b.k(0.0);
                b.push(Inst::Select(c, d, z))
            }
            None => d,
        };
        let slot = &mut adj[x as usize];
        *slot = Some(add(b, *slot, (d, negate != neg)));
    }
    let mut stores: Vec<_> = last_store.into_iter().collect();
    stores.sort_unstable_by_key(|&((a, o), _)| (a, o));
    for ((arg, off), v) in stores {
        let seed = b.push(Inst::Load { arg: n + arg, off });
        acc(&mut b, &mut adj, live, v, seed, false);
    }
    let mut loads: Vec<((u8, u32), (V, bool))> = Vec::new();
    for i in (0..fwd.insts.len()).rev() {
        let Some((g, neg)) = adj[i] else { continue };
        let fw = |x: V| map[x as usize];
        live = (fwd.live.get(i).copied().flatten().map(fw), neg);
        match fwd.insts[i] {
            // A load is never emitted in an arm (the prologue loads every input).
            Inst::Load { arg, off } => loads.push(((arg, off), (g, neg))),
            Inst::Const(_) | Inst::Store { .. } | Inst::Cmp(..) | Inst::And(..) | Inst::Or(..) => {}
            // A host call's outputs are constants of the computation, as is a stopped value.
            Inst::HostArg(_) | Inst::Host(_) | Inst::HostOut(_) | Inst::StopGrad(_) => {}
            Inst::Floor(_) | Inst::Ceil(_) | Inst::Call1(Shim1::Round, _) => {}
            Inst::Add(x, y) => {
                acc(&mut b, &mut adj, live, x, g, false);
                acc(&mut b, &mut adj, live, y, g, false);
            }
            Inst::Sub(x, y) => {
                acc(&mut b, &mut adj, live, x, g, false);
                acc(&mut b, &mut adj, live, y, g, true);
            }
            Inst::Mul(x, y) => {
                let dx = b.push(Inst::Mul(g, fw(y)));
                acc(&mut b, &mut adj, live, x, dx, false);
                let dy = b.push(Inst::Mul(g, fw(x)));
                acc(&mut b, &mut adj, live, y, dy, false);
            }
            Inst::Div(x, y) => {
                // `q = x/y`: `dx = g/y`, `dy = −(g/y)·q`.
                let t = b.push(Inst::Div(g, fw(y)));
                acc(&mut b, &mut adj, live, x, t, false);
                let dy = b.push(Inst::Mul(t, map[i]));
                acc(&mut b, &mut adj, live, y, dy, true);
            }
            Inst::Neg(x) => acc(&mut b, &mut adj, live, x, g, true),
            Inst::Abs(x) => {
                // `|x|′` as the duals take it: `+1` for `x ≥ 0`.
                let z = b.k(0.0);
                let nonneg = b.push(Inst::Cmp(Cc::Ge, fw(x), z));
                let ng = b.push(Inst::Neg(g));
                let d = b.push(Inst::Select(nonneg, g, ng));
                acc(&mut b, &mut adj, live, x, d, false);
            }
            Inst::Call1(Shim1::Exp, x) => {
                let d = b.push(Inst::Mul(g, map[i]));
                acc(&mut b, &mut adj, live, x, d, false);
            }
            Inst::Call1(Shim1::Ln, x) => {
                let d = b.push(Inst::Div(g, fw(x)));
                acc(&mut b, &mut adj, live, x, d, false);
            }
            Inst::Call1(Shim1::Sqrt, x) => {
                let half = b.k(0.5);
                let gh = b.push(Inst::Mul(g, half));
                let d = b.push(Inst::Div(gh, map[i]));
                acc(&mut b, &mut adj, live, x, d, false);
            }
            Inst::Call1(Shim1::Cos, x) => {
                let s = b.push(Inst::Call1(Shim1::Sin, fw(x)));
                let d = b.push(Inst::Mul(g, s));
                acc(&mut b, &mut adj, live, x, d, true);
            }
            Inst::Call1(Shim1::Sin, x) => {
                let c = b.push(Inst::Call1(Shim1::Cos, fw(x)));
                let d = b.push(Inst::Mul(g, c));
                acc(&mut b, &mut adj, live, x, d, false);
            }
            Inst::Call1(Shim1::LnGamma, x) => {
                let p = b.push(Inst::Call1(Shim1::Digamma, fw(x)));
                let d = b.push(Inst::Mul(g, p));
                acc(&mut b, &mut adj, live, x, d, false);
            }
            Inst::Call1(Shim1::Digamma, x) => {
                let p = b.push(Inst::Call1(Shim1::Trigamma, fw(x)));
                let d = b.push(Inst::Mul(g, p));
                acc(&mut b, &mut adj, live, x, d, false);
            }
            Inst::Call1(s @ (Shim1::Trigamma | Shim1::Tetragamma), x) => {
                let next = if s == Shim1::Trigamma { Shim1::Tetragamma } else { Shim1::Pentagamma };
                let p = b.push(Inst::Call1(next, fw(x)));
                let d = b.push(Inst::Mul(g, p));
                acc(&mut b, &mut adj, live, x, d, false);
            }
            Inst::Call1(Shim1::NegSin, x) => {
                let c = b.push(Inst::Call1(Shim1::Cos, fw(x)));
                let d = b.push(Inst::Mul(g, c));
                acc(&mut b, &mut adj, live, x, d, true);
            }
            Inst::Call1(Shim1::Jet(f, k), x) => {
                let p = b.push(Inst::Call1(Shim1::Jet(f, k.saturating_add(1)), fw(x)));
                let d = b.push(Inst::Mul(g, p));
                acc(&mut b, &mut adj, live, x, d, false);
            }
            Inst::Call1(Shim1::ExpRel(k), x) => {
                let p = b.push(Inst::Call1(Shim1::ExpRel(k.saturating_add(1)), fw(x)));
                let d = b.push(Inst::Mul(g, p));
                acc(&mut b, &mut adj, live, x, d, false);
            }
            // Nothing differentiates pentagamma again; a NaN adjoint makes a misuse loud (a
            // non-finite gradient the checks reject) rather than silently wrong.
            Inst::Call1(Shim1::Pentagamma | Shim1::Nan, x) => {
                let nan = b.k(f64::NAN);
                let d = b.push(Inst::Mul(g, nan));
                acc(&mut b, &mut adj, live, x, d, false);
            }
            Inst::Call1(Shim1::Acos, x) => {
                let one = b.k(1.0);
                let xx = b.push(Inst::Mul(fw(x), fw(x)));
                let s = b.push(Inst::Sub(one, xx));
                let rs = b.push(Inst::Call1(Shim1::Sqrt, s));
                let d = b.push(Inst::Div(g, rs));
                acc(&mut b, &mut adj, live, x, d, true);
            }
            Inst::Powf(x, y) => {
                // `r = xʸ`: `dx = g·y·x^(y−1)` (`0` at `x = 0`, `powf_base_slope`); `dy =
                // g·r·ln x` for `x > 0`, and `0` where the logarithm does not exist (`0^y` is
                // flat in `y` for `y > 0`).
                let yp = b.powf_base_slope(fw(x), fw(y));
                let dx = b.push(Inst::Mul(g, yp));
                acc(&mut b, &mut adj, live, x, dx, false);
                let (lx, pos) = pow_ln_base(&mut b, fw(x));
                let rl = b.push(Inst::Mul(map[i], lx));
                let dy = b.push(Inst::Mul(g, rl));
                let z = b.k(0.0);
                let dy = b.push(Inst::Select(pos, dy, z));
                acc(&mut b, &mut adj, live, y, dy, false);
            }
            Inst::Gamma { kind, i, j, a: x, x: y } => {
                let p = |i, j| Inst::Gamma { kind, i, j, a: fw(x), x: fw(y) };
                let pa = b.push(p(i + 1, j));
                let dx = b.push(Inst::Mul(g, pa));
                acc(&mut b, &mut adj, live, x, dx, false);
                let px = b.push(p(i, j + 1));
                let dy = b.push(Inst::Mul(g, px));
                acc(&mut b, &mut adj, live, y, dy, false);
            }
            Inst::Select(c, x, y) => {
                let z = b.k(0.0);
                let dx = b.push(Inst::Select(fw(c), g, z));
                acc(&mut b, &mut adj, live, x, dx, false);
                let dy = b.push(Inst::Select(fw(c), z, g));
                acc(&mut b, &mut adj, live, y, dy, false);
            }
        }
    }
    // One read-modify-write per input location, however many loads read it.
    let mut by_loc: std::collections::BTreeMap<(u8, u32), (V, bool)> = Default::default();
    for (loc, g) in loads {
        let sum = add(&mut b, by_loc.get(&loc).copied(), g);
        by_loc.insert(loc, sum);
    }
    for ((arg, off), g) in by_loc {
        let old = b.push(Inst::Load { arg: n + arg, off });
        let (s, _) = add(&mut b, Some((old, false)), g);
        b.push(Inst::Store { arg: n + arg, off, v: s });
    }
    (b, map, adj)
}

/// Forward-mode tangents of a [`Func`] of `n` arguments in `k` directions: a function of
/// `2n` arguments whose argument `n + a` holds the tangents of argument `a`, direction `j`
/// of location `off` at `off·k + j`. Every load reads its tangents, every store writes its
/// value's. Over [`reverse`] this is forward-over-reverse: Hessian-vector products of the
/// function the reverse differentiates, one derivative order above the plan's own, with no
/// layout of that order (#2786).
///
/// Tangents are kept sparse: a value no input reaches has none, and emits nothing. A dead
/// arm needs no mask here — its value is only read through the [`Inst::Select`] that chose
/// it, and the select picks the taken arm's tangent.
///
/// `zero`: the tangent loads known to be zeros (argument and offset, as above). They emit nothing
/// either, by the rules a fold of the result applies (`0·x = 0`, `x + 0 = x`).
///
/// Also returns how many of its instructions come from `f`'s first `prefix`: the tangent of a
/// prefix that reads none of `f`'s later arguments reads none of their tangents either, so a
/// reverse's forward recomputation stays a prefix of its forward over reverse (#2980) — run
/// once and shared by every seed (`prefix` 0: none).
pub(super) fn tangent(
    f: &Func, k: usize, prefix: usize, zero: impl Fn(u8, u32) -> bool,
) -> (Func, usize) {
    // Per direction; `None` for a zero, and for the whole when every direction is.
    type Tan = Option<Vec<Option<V>>>;
    let some = |t: Vec<Option<V>>| t.iter().any(Option::is_some).then_some(t);
    // `Σ ± scale·tangent`, sparse: `None` when every term is.
    fn lin(b: &mut Func, k: usize, terms: &[(&Tan, Option<V>, bool)]) -> Tan {
        let live: Vec<_> = terms.iter().filter(|t| t.0.is_some()).collect();
        if live.is_empty() {
            return None;
        }
        let t: Vec<_> = (0..k)
            .map(|j| {
                let mut acc: Option<V> = None;
                for &&(tv, scale, neg) in &live {
                    let Some(mut d) = tv.as_ref().expect("filtered")[j] else { continue };
                    if let Some(s) = scale {
                        d = b.push(Inst::Mul(d, s));
                    }
                    acc = Some(match (acc, neg) {
                        (None, false) => d,
                        (None, true) => b.push(Inst::Neg(d)),
                        (Some(a), false) => b.push(Inst::Add(a, d)),
                        (Some(a), true) => b.push(Inst::Sub(a, d)),
                    });
                }
                acc
            })
            .collect();
        t.iter().any(Option::is_some).then_some(t)
    }
    let n = f.n_args;
    let mut b = Func::new(2 * n);
    let mut map = vec![V::MAX; f.insts.len()];
    let mut tan: Vec<Tan> = vec![None; f.insts.len()];
    let mut emitted = 0;
    for (i, inst) in f.insts.iter().enumerate() {
        b.cur = f.live.get(i).copied().flatten().map(|c| map[c as usize]);
        let fw = |x: V| map[x as usize];
        // The value: the instruction, remapped (a store is emitted after its tangents).
        let m = match *inst {
            Inst::Store { .. } => None,
            Inst::Load { .. } | Inst::Const(_) | Inst::Host(_) | Inst::HostOut(_) => Some(*inst),
            Inst::Add(x, y) => Some(Inst::Add(fw(x), fw(y))),
            Inst::Sub(x, y) => Some(Inst::Sub(fw(x), fw(y))),
            Inst::Mul(x, y) => Some(Inst::Mul(fw(x), fw(y))),
            Inst::Div(x, y) => Some(Inst::Div(fw(x), fw(y))),
            Inst::Neg(x) => Some(Inst::Neg(fw(x))),
            Inst::Abs(x) => Some(Inst::Abs(fw(x))),
            Inst::Floor(x) => Some(Inst::Floor(fw(x))),
            Inst::Ceil(x) => Some(Inst::Ceil(fw(x))),
            Inst::Call1(s, x) => Some(Inst::Call1(s, fw(x))),
            Inst::Powf(x, y) => Some(Inst::Powf(fw(x), fw(y))),
            Inst::Gamma { kind, i, j, a, x } => {
                Some(Inst::Gamma { kind, i, j, a: fw(a), x: fw(x) })
            }
            Inst::Cmp(c, x, y) => Some(Inst::Cmp(c, fw(x), fw(y))),
            Inst::And(x, y) => Some(Inst::And(fw(x), fw(y))),
            Inst::Or(x, y) => Some(Inst::Or(fw(x), fw(y))),
            Inst::Select(c, x, y) => Some(Inst::Select(fw(c), fw(x), fw(y))),
            Inst::HostArg(x) => Some(Inst::HostArg(fw(x))),
            Inst::StopGrad(x) => Some(Inst::StopGrad(fw(x))),
        };
        if let Some(m) = m {
            map[i] = b.push(m);
        }
        let fw = |x: V| map[x as usize];
        let t = |x: V| &tan[x as usize];
        // `x ↦ s(x)·dx` for a unary `f` with `f′ = ±s`.
        let unary = |b: &mut Func, x: V, s: Shim1, neg: bool| -> Tan {
            t(x).as_ref()?;
            let p = b.push(Inst::Call1(s, fw(x)));
            lin(b, k, &[(t(x), Some(p), neg)])
        };
        let new: Tan = match *inst {
            Inst::Load { arg, off } => some(
                (0..k as u32)
                    .map(|j| (n + arg, off * k as u32 + j))
                    .map(|(arg, off)| (!zero(arg, off)).then(|| b.push(Inst::Load { arg, off })))
                    .collect(),
            ),
            Inst::Store { arg, off, v } => {
                let z = b.k(0.0);
                for j in 0..k {
                    let d = t(v).as_ref().and_then(|tv| tv[j]).unwrap_or(z);
                    b.push(Inst::Store { arg: n + arg, off: off * k as u32 + j as u32, v: d });
                }
                b.push(Inst::Store { arg, off, v: fw(v) });
                None
            }
            Inst::Const(_) | Inst::Cmp(..) | Inst::And(..) | Inst::Or(..) => None,
            Inst::HostArg(_) | Inst::Host(_) | Inst::HostOut(_) | Inst::StopGrad(_) => None,
            Inst::Floor(_) | Inst::Ceil(_) | Inst::Call1(Shim1::Round, _) => None,
            Inst::Add(x, y) => lin(&mut b, k, &[(t(x), None, false), (t(y), None, false)]),
            Inst::Sub(x, y) => lin(&mut b, k, &[(t(x), None, false), (t(y), None, true)]),
            Inst::Neg(x) => lin(&mut b, k, &[(t(x), None, true)]),
            Inst::Mul(x, y) => {
                lin(&mut b, k, &[(t(x), Some(fw(y)), false), (t(y), Some(fw(x)), false)])
            }
            Inst::Div(x, y) if t(x).is_some() || t(y).is_some() => {
                // `q = x/y`: `dq = (dx − q·dy)/y`.
                let one = b.k(1.0);
                let r = b.push(Inst::Div(one, fw(y)));
                let q = b.push(Inst::Mul(map[i], r));
                lin(&mut b, k, &[(t(x), Some(r), false), (t(y), Some(q), true)])
            }
            Inst::Abs(x) if t(x).is_some() => {
                // `|x|′` as the reverse takes it: `+1` for `x ≥ 0`.
                let z = b.k(0.0);
                let nonneg = b.push(Inst::Cmp(Cc::Ge, fw(x), z));
                let (one, m1) = (b.k(1.0), b.k(-1.0));
                let sg = b.push(Inst::Select(nonneg, one, m1));
                lin(&mut b, k, &[(t(x), Some(sg), false)])
            }
            Inst::Call1(Shim1::Exp, x) => lin(&mut b, k, &[(t(x), Some(map[i]), false)]),
            Inst::Call1(Shim1::Ln, x) if t(x).is_some() => {
                let one = b.k(1.0);
                let r = b.push(Inst::Div(one, fw(x)));
                lin(&mut b, k, &[(t(x), Some(r), false)])
            }
            Inst::Call1(Shim1::Sqrt, x) if t(x).is_some() => {
                let half = b.k(0.5);
                let r = b.push(Inst::Div(half, map[i]));
                lin(&mut b, k, &[(t(x), Some(r), false)])
            }
            Inst::Call1(Shim1::Acos, x) if t(x).is_some() => {
                let one = b.k(1.0);
                let xx = b.push(Inst::Mul(fw(x), fw(x)));
                let s = b.push(Inst::Sub(one, xx));
                let rs = b.push(Inst::Call1(Shim1::Sqrt, s));
                let r = b.push(Inst::Div(one, rs));
                lin(&mut b, k, &[(t(x), Some(r), true)])
            }
            Inst::Div(..) | Inst::Abs(_) => None,
            Inst::Call1(Shim1::Ln | Shim1::Sqrt | Shim1::Acos, _) => None,
            Inst::Call1(Shim1::Cos, x) => unary(&mut b, x, Shim1::Sin, true),
            Inst::Call1(Shim1::Sin, x) => unary(&mut b, x, Shim1::Cos, false),
            Inst::Call1(Shim1::NegSin, x) => unary(&mut b, x, Shim1::Cos, true),
            Inst::Call1(Shim1::LnGamma, x) => unary(&mut b, x, Shim1::Digamma, false),
            Inst::Call1(Shim1::Digamma, x) => unary(&mut b, x, Shim1::Trigamma, false),
            Inst::Call1(Shim1::Trigamma, x) => unary(&mut b, x, Shim1::Tetragamma, false),
            Inst::Call1(Shim1::Tetragamma, x) => unary(&mut b, x, Shim1::Pentagamma, false),
            Inst::Call1(Shim1::Pentagamma | Shim1::Nan, x) => unary(&mut b, x, Shim1::Nan, false),
            Inst::Call1(Shim1::ExpRel(e), x) => {
                unary(&mut b, x, Shim1::ExpRel(e.saturating_add(1)), false)
            }
            Inst::Call1(Shim1::Jet(g, e), x) => {
                unary(&mut b, x, Shim1::Jet(g, e.saturating_add(1)), false)
            }
            Inst::Powf(x, y) if t(x).is_some() || t(y).is_some() => {
                // As the reverse: `y·x^(y−1)` (`0` at `x = 0`) and, for `x > 0`, `r·ln x`.
                let dx = b.powf_base_slope(fw(x), fw(y));
                let (lx, pos) = pow_ln_base(&mut b, fw(x));
                let rl = b.push(Inst::Mul(map[i], lx));
                let z = b.k(0.0);
                let dy = b.push(Inst::Select(pos, rl, z));
                lin(&mut b, k, &[(t(x), Some(dx), false), (t(y), Some(dy), false)])
            }
            Inst::Gamma { kind, i: gi, j: gj, a: x, x: y } if t(x).is_some() || t(y).is_some() => {
                let p = |i, j| Inst::Gamma { kind, i, j, a: fw(x), x: fw(y) };
                let pa = b.push(p(gi + 1, gj));
                let px = b.push(p(gi, gj + 1));
                lin(&mut b, k, &[(t(x), Some(pa), false), (t(y), Some(px), false)])
            }
            Inst::Powf(..) | Inst::Gamma { .. } => None,
            Inst::Select(c, x, y) if t(x).is_some() || t(y).is_some() => {
                let z = b.k(0.0);
                some(
                    (0..k)
                        .map(|j| {
                            let of = |x: V| t(x).as_ref().and_then(|v| v[j]);
                            let (a, e) = (of(x), of(y));
                            a.or(e)?;
                            Some(b.push(Inst::Select(fw(c), a.unwrap_or(z), e.unwrap_or(z))))
                        })
                        .collect(),
                )
            }
            Inst::Select(..) => None,
        };
        tan[i] = new;
        if i + 1 == prefix {
            emitted = b.insts.len();
        }
    }
    b.cur = None;
    (b, emitted)
}

/// What a number's tangents take of an operand's: `±1`, `±v` times, or where a condition is as given.
#[derive(Clone, Copy)]
enum Slope {
    One(bool),
    Of(V, bool),
    Where(V, bool),
}

/// How [`Lower`] made a number of its operands, their lanes with it: what every order of its
/// derivatives follows from.
enum Rel {
    /// Input `i` of the program.
    Input(usize),
    Sum(Vec<(Lanes, Slope)>),
    Mul(Lanes, Lanes),
    /// `a/b`, and `1/b`.
    Div(Lanes, Lanes, V),
    /// `φ(a)`: `φ′`, and `φ″` where the layout has it.
    Of(Lanes, V, Option<V>),
    /// `f(a, x)`: its partials, `[i][j]` the `i`-th in `a` and `j`-th in `x`.
    OfTwo(Lanes, Lanes, Vec<[Inst; 4]>),
}

struct Relation {
    out: Lanes,
    rel: Rel,
    /// As [`Func::live`].
    live: Option<V>,
}

/// The slopes of an instruction, value `r`, in its operands.
fn slopes(b: &mut Func, inst: Inst, r: V) -> Vec<(V, Slope)> {
    use Slope::{Of, One, Where};
    let call = |b: &mut Func, s: Shim1, x: V, neg: bool| {
        let d = b.push(Inst::Call1(s, x));
        vec![(x, Of(d, neg))]
    };
    match inst {
        Inst::Add(x, y) => vec![(x, One(false)), (y, One(false))],
        Inst::Sub(x, y) => vec![(x, One(false)), (y, One(true))],
        Inst::Neg(x) => vec![(x, One(true))],
        Inst::Mul(x, y) => vec![(x, Of(y, false)), (y, Of(x, false))],
        Inst::Div(x, y) => {
            let one = b.k(1.0);
            let ib = b.push(Inst::Div(one, y));
            let q = b.push(Inst::Mul(r, ib));
            vec![(x, Of(ib, false)), (y, Of(q, true))]
        }
        Inst::Select(c, x, y) => vec![(x, Where(c, true)), (y, Where(c, false))],
        Inst::Call1(Shim1::Exp, x) => vec![(x, Of(r, false))],
        Inst::Call1(Shim1::Ln, x) => {
            let one = b.k(1.0);
            let d = b.push(Inst::Div(one, x));
            vec![(x, Of(d, false))]
        }
        Inst::Call1(Shim1::Sqrt, x) => {
            let half = b.k(0.5);
            let d = b.push(Inst::Div(half, r));
            vec![(x, Of(d, false))]
        }
        Inst::Call1(Shim1::Cos, x) => call(b, Shim1::Sin, x, true),
        Inst::Call1(Shim1::Sin, x) => call(b, Shim1::Cos, x, false),
        Inst::Call1(Shim1::NegSin, x) => call(b, Shim1::Cos, x, true),
        Inst::Call1(Shim1::LnGamma, x) => call(b, Shim1::Digamma, x, false),
        Inst::Call1(Shim1::Digamma, x) => call(b, Shim1::Trigamma, x, false),
        Inst::Call1(Shim1::Trigamma, x) => call(b, Shim1::Tetragamma, x, false),
        Inst::Call1(Shim1::Tetragamma, x) => call(b, Shim1::Pentagamma, x, false),
        Inst::Call1(Shim1::ExpRel(k), x) => call(b, Shim1::ExpRel(k.saturating_add(1)), x, false),
        Inst::Call1(Shim1::Jet(g, k), x) => call(b, Shim1::Jet(g, k.saturating_add(1)), x, false),
        Inst::Call1(Shim1::Round, _) => vec![],
        Inst::Call1(_, x) => call(b, Shim1::Nan, x, false),
        // An exponent [`Lower::pow`] differentiates in is a product of logarithms by then.
        Inst::Powf(x, y) => {
            let d = b.powf_base_slope(x, y);
            vec![(x, Of(d, false))]
        }
        _ => vec![],
    }
}

/// The derivative of `root`, a function of `x` made after it, in `x`.
fn derivative(b: &mut Func, root: V, x: V) -> Option<V> {
    let mut d: std::collections::BTreeMap<V, V> = Default::default();
    d.insert(x, b.k(1.0));
    for i in x + 1..=root {
        let inst = b.insts[i as usize];
        let (ops, k) = operands(&inst);
        if !ops[..k].iter().any(|o| d.contains_key(o)) {
            continue;
        }
        let mut sum = None;
        for (o, s) in slopes(b, inst, i) {
            if let Some(&t) = d.get(&o) {
                let t = along(b, (t, false), s);
                add_to(b, &mut sum, t);
            }
        }
        if let Some((v, neg)) = sum {
            d.insert(i, if neg { b.push(Inst::Neg(v)) } else { v });
        }
    }
    d.get(&root).copied()
}

fn add_to(b: &mut Func, to: &mut Option<Signed>, (d, neg): Signed) {
    *to = Some(match *to {
        None => (d, neg),
        Some((s, n)) if n == neg => (b.push(Inst::Add(s, d)), n),
        Some((s, false)) => (b.push(Inst::Sub(s, d)), false),
        Some((s, true)) => (b.push(Inst::Sub(d, s)), false),
    });
}

fn along(b: &mut Func, (x, n): Signed, s: Slope) -> Signed {
    match s {
        Slope::One(m) => (x, n != m),
        Slope::Of(y, m) => (b.push(Inst::Mul(x, y)), n != m),
        Slope::Where(c, yes) => {
            let z = b.k(0.0);
            let (p, q) = if yes { (x, z) } else { (z, x) };
            (b.push(Inst::Select(c, p, q)), n)
        }
    }
}

/// A number whose tangents a pair reads: a value (lane 0) or one of its first-order lanes, of the
/// `.0`-th distinct set of lanes. Numbers that differ by a constant are one.
type Node = (usize, usize);

/// The pairs of a pair pass: `Σ c·(u_a·v_b + u_b·v_a)` over nodes `u`, `v`.
#[derive(Default)]
struct Pairs {
    c: std::collections::BTreeMap<(Node, Node), Signed>,
}

impl Pairs {
    fn add(&mut self, b: &mut Func, u: Node, v: Node, c: Signed) {
        let key = (u.max(v), u.min(v));
        let mut to = self.c.remove(&key);
        add_to(b, &mut to, c);
        self.c.insert(key, to.expect("added"));
    }
    /// The pairs of `u`, taken out: each its other node and number.
    fn of(&mut self, u: Node) -> Vec<(Node, Signed)> {
        let has = |k: &(Node, Node)| k.0 == u || k.1 == u;
        let keys: Vec<_> = self.c.keys().copied().filter(has).collect();
        keys.into_iter()
            .map(|k| (if k.0 == u { k.1 } else { k.0 }, self.c.remove(&k).expect("a key")))
            .collect()
    }
}

/// The reverse of the program `code` with the sums `Σ_j ȳ_j·∂²y_j/∂a∂b` over its results `y`, along
/// every pair of the forward layout's directions. At a first-order `layout` the results are the
/// values; at a second-order one the values and their first-order lanes, so the sums are the
/// second derivative of a functional that reads first derivatives too.
///
/// The discrete solve is a program of sums, products and functions of one or two numbers. Its
/// second derivative along `a` and `b`, contracted with the adjoints, is a sum over the products
/// and functions alone: `z = u·v` adds `z̄·(u_a·v_b + u_b·v_a)`; its lane `z_l = u_l·v + u·v_l`, a
/// number like any other, `z̄_l·(u_la·v_b + u_lb·v_a + u_a·v_lb + u_b·v_la)`; `z = u/v` is
/// `z·v = u`. The adjoints are the values' and the lanes', no tangent of an adjoint is formed,
/// and of the tangents only those a pair names.
///
/// A pair is moved to where it is cheap: `z_a` is a combination of its operands' tangents, so a
/// pair of `z` is one of each operand, and every pair that depends on one input which varies ends
/// there. (`own`: an input that does not, the call's own.) A number two such inputs meet in stays.
///
/// The sums go into the lower triangle, row by row, in the results' adjoints from entry `out` on.
/// `skip`: the inputs whose adjoints are not asked for. `known`: the loads that are constants.
pub(super) fn pairs_reverse(
    code: &[Flat], n_regs: usize, layout: Layout, known: &dyn Fn(u8, u32) -> Option<f64>,
    own: impl Fn(usize) -> bool, skip: impl Fn(usize) -> bool, out: usize,
) -> Func {
    let n = layout.n as usize;
    let first = Layout { m: 0, ..layout };
    let lower = |layout: Layout| {
        let mut f = Func::new(4);
        let mut l = Lower::new(&mut f, layout, n_regs);
        l.rels = Some(Vec::new());
        for (at, i) in code.iter().enumerate() {
            l.flat(at, i, [0, 1, 2, 3]);
        }
        l.reach(code.len());
        let rels = l.rels.take().expect("set");
        (f, rels)
    };
    // The numbers with every tangent a pair can read, then the reverse of the first-order
    // program over them (at a first-order layout of its values alone).
    let (p, rels) = lower(layout);
    let (mut f1, rels1) = if layout == first { (p.clone(), Vec::new()) } else { lower(first) };
    let (w, w1) = (layout.lanes() as u32, 1 + n as u32);
    if layout == first {
        for i in &mut f1.insts {
            if matches!(*i, Inst::Store { off, .. } if off % w1 != 0) {
                *i = Inst::Const(0);
            }
        }
    }
    let (g, _, adj) = reverse_maps(&f1);
    let mut b = Func::new(8);
    b.insts.extend(p.insts.iter().map(|&i| match i {
        Inst::Store { .. } => Inst::Const(0),
        i => i,
    }));
    let mut gm: Vec<V> = Vec::with_capacity(g.insts.len());
    for &i in &g.insts {
        gm.push(b.push(match remap(i, |x| gm[x as usize]) {
            Inst::Load { arg: arg @ (0 | 2), off } => {
                Inst::Load { arg, off: off / w1 * w + off % w1 }
            }
            Inst::Store { arg: 4, off, v } if skip((off / w1) as usize) => {
                Inst::Store { arg: 6, off, v }
            }
            i => i,
        }));
    }
    // Which values are no constant zero.
    let mut live = vec![true; p.insts.len()];
    for (i, inst) in p.insts.iter().enumerate() {
        let l = |x: V| live[x as usize];
        live[i] = match *inst {
            Inst::Const(c) => f64::from_bits(c) != 0.0,
            Inst::Load { arg, off } => known(arg, off) != Some(0.0),
            Inst::Mul(x, y) => l(x) && l(y),
            Inst::Div(x, _) | Inst::Neg(x) => l(x),
            Inst::Add(x, y) | Inst::Sub(x, y) | Inst::Select(_, x, y) => l(x) || l(y),
            _ => true,
        };
    }
    let mut ids: std::collections::HashMap<Lanes, usize, super::kernel_jit::FxBuild> =
        Default::default();
    let mut nodes: Vec<Lanes> = Vec::new();
    let mut id = |x: &[V]| {
        *ids.entry(x[1..=n].to_vec()).or_insert_with(|| {
            nodes.push(x.to_vec());
            nodes.len() - 1
        })
    };
    // Each relation's result and operands as nodes, and the one varying node a number's tangents
    // are a multiple of (besides the call's own).
    let mut on: Vec<Option<usize>> = Vec::new();
    let mut made: Vec<(usize, Vec<usize>)> = Vec::with_capacity(rels.len());
    for r in &rels {
        let ops: Vec<usize> = match &r.rel {
            Rel::Input(_) => vec![],
            Rel::Sum(t) => t.iter().map(|(x, _)| id(x)).collect(),
            Rel::Mul(x, y) | Rel::Div(x, y, _) | Rel::OfTwo(x, y, _) => vec![id(x), id(y)],
            Rel::Of(x, ..) => vec![id(x)],
        };
        let z = id(&r.out);
        // A number no relation makes is what it is: a node, unless it has no tangents.
        let top = ops.iter().chain([&z]).max().map_or(0, |m| m + 1);
        for k in on.len()..top {
            on.push(Some(k));
        }
        made.push((z, ops));
    }
    let tangents = |k: usize| nodes[k][1..].iter().any(|&v| live[v as usize]);
    (0..nodes.len()).filter(|&k| !tangents(k)).for_each(|k| on[k] = None);
    for (r, (z, ops)) in rels.iter().zip(&made) {
        if !tangents(*z) {
            continue;
        }
        let mut of = ops.iter().filter_map(|&o| on[o]);
        let one = of.next();
        on[*z] = match r.rel {
            Rel::Input(i) => (!own(i)).then_some(*z),
            _ if of.any(|o| Some(o) != one) => Some(*z),
            _ => one,
        };
    }
    // The pairs, from the last relation to the first.
    let mut pairs = Pairs::default();
    let bar = |i: usize, l: usize| -> Option<Signed> {
        let out = if rels1.is_empty() { &rels[i].out } else { &rels1[i].out };
        adj[out[l] as usize].map(|(a, neg)| (gm[a as usize], neg))
    };
    debug_assert!(rels1.is_empty() || rels1.len() == rels.len());
    let second = layout != first;
    for (i, r) in rels.iter().enumerate().rev() {
        let (z, ops) = &made[i];
        if !tangents(*z) || matches!(r.rel, Rel::Input(_)) {
            continue;
        }
        let bars: Vec<Option<Signed>> = (0..=n).map(|l| bar(i, l)).collect();
        let mut seeds: Vec<(Node, Node, Signed)> = Vec::new();
        // `Σ_l z̄_l·x_l`.
        let dot = |b: &mut Func, bars: &[Option<Signed>], x: &[V]| {
            let mut sum = None;
            for (l, w) in bars.iter().enumerate().skip(1) {
                if let Some(w) = w.filter(|_| live[x[l] as usize]) {
                    let d = along(b, w, Slope::Of(x[l], false));
                    add_to(b, &mut sum, d);
                }
            }
            sum
        };
        let b = &mut b;
        // The second derivatives of a function, each a pair of operands: `z̄·c + Σ_l z̄_l·c_l`.
        let mut squares =
            |b: &mut Func, (x, y): (usize, usize), same: bool, c: V, up: Option<Signed>| {
                let mut v = bars[0].map(|w| along(b, w, Slope::Of(c, false)));
                if let Some(up) = up {
                    add_to(b, &mut v, up);
                }
                if let Some(mut v) = v {
                    if same {
                        let half = b.k(0.5);
                        v = along(b, v, Slope::Of(half, false));
                    }
                    seeds.push(((x, 0), (y, 0), v));
                }
                for l in 1..=n {
                    if let Some(w) = bars[l] {
                        let w = along(b, w, Slope::Of(c, false));
                        seeds.push(((x, l), (y, 0), w));
                        if !same {
                            seeds.push(((x, 0), (y, l), w));
                        }
                    }
                }
            };
        // `φ″` of a relation, for its pairs and its slopes.
        let mut h2 = None;
        match &r.rel {
            Rel::Input(_) | Rel::Sum(_) => {}
            Rel::Mul(..) => {
                for l in 0..=n {
                    if let Some(w) = bars[l] {
                        seeds.push(((ops[0], l), (ops[1], 0), w));
                        if l > 0 {
                            seeds.push(((ops[0], 0), (ops[1], l), w));
                        }
                    }
                }
            }
            Rel::Div(_, y, ib) => {
                let ib = Slope::Of(*ib, true);
                let mut down = vec![None; n + 1];
                for l in 1..=n {
                    down[l] = bars[l].map(|w| along(b, w, ib));
                }
                let mut v = bars[0];
                if let Some(d) = dot(b, &down, y) {
                    add_to(b, &mut v, d);
                }
                down[0] = v.map(|v| along(b, v, ib));
                for (l, w) in down.into_iter().enumerate() {
                    if let Some(w) = w {
                        seeds.push(((*z, l), (ops[1], 0), w));
                        if l > 0 {
                            seeds.push(((*z, 0), (ops[1], l), w));
                        }
                    }
                }
            }
            Rel::Of(x, h1, given) => {
                h2 = given.or_else(|| derivative(b, *h1, x[0]));
                if let Some(h2) = h2 {
                    let up = dot(b, &bars, x);
                    let up = match (up, derivative(b, h2, x[0]).filter(|_| second)) {
                        (Some(d), Some(h3)) => Some(along(b, d, Slope::Of(h3, false))),
                        _ => None,
                    };
                    squares(b, (ops[0], ops[0]), true, h2, up);
                }
            }
            Rel::OfTwo(x, y, part) => {
                let (dx, dy) = (dot(b, &bars, x), dot(b, &bars, y));
                for (p, q, at) in [(0, 0, (2, 0)), (0, 1, (1, 1)), (1, 1, (0, 2))] {
                    let c = b.push(part[at.0][at.1]);
                    let mut up = None;
                    for (d, i, j) in [(dx, at.0 + 1, at.1), (dy, at.0, at.1 + 1)] {
                        if let Some(d) = d {
                            let h3 = b.push(part[i][j]);
                            let t = along(b, d, Slope::Of(h3, false));
                            add_to(b, &mut up, t);
                        }
                    }
                    squares(b, (ops[p], ops[q]), p == q, c, up);
                }
            }
        }
        // A dead arm's derivatives are zeros, whatever its values were.
        let masked = |b: &mut Func, (v, neg): Signed| match r.live {
            Some(live) => {
                let zero = b.k(0.0);
                (b.push(Inst::Select(live, v, zero)), neg)
            }
            None => (v, neg),
        };
        let has = |(k, l): Node| match l {
            0 => tangents(k),
            l => (0..n).any(|a| live[nodes[k][packed(n, l - 1, a)] as usize]),
        };
        for (u, v, c) in seeds {
            if has(u) && has(v) {
                let c = masked(b, c);
                pairs.add(b, u, v, c);
            }
        }
        if on[*z] == Some(*z) {
            continue;
        }
        // Its own pairs, on its operands: the lanes' first, whose tangents read the value's.
        for l in (0..=if second { n } else { 0 }).rev() {
            let moved = pairs.of((*z, l));
            if moved.is_empty() {
                continue;
            }
            let of = |v: V| Slope::Of(v, false);
            let mut to: Vec<(Node, Slope)> = Vec::new();
            match &r.rel {
                Rel::Input(_) => {}
                Rel::Sum(t) => to.extend(ops.iter().zip(t).map(|(&o, &(_, s))| ((o, l), s))),
                Rel::Mul(x, y) => {
                    to.extend([((ops[0], l), of(y[0])), ((ops[1], l), of(x[0]))]);
                    if l > 0 {
                        to.extend([((ops[1], 0), of(x[l])), ((ops[0], 0), of(y[l]))]);
                    }
                }
                Rel::Div(_, y, ib) => {
                    let q = b.push(Inst::Mul(r.out[0], *ib));
                    to.extend([((ops[0], l), of(*ib)), ((ops[1], l), Slope::Of(q, true))]);
                    if l > 0 {
                        for (o, v) in [(ops[1], r.out[l]), (*z, y[l])] {
                            let v = b.push(Inst::Mul(v, *ib));
                            to.push(((o, 0), Slope::Of(v, true)));
                        }
                    }
                }
                Rel::Of(x, h1, _) => {
                    to.push(((ops[0], l), of(*h1)));
                    if let Some(h2) = h2.filter(|_| l > 0) {
                        to.push(((ops[0], 0), of(b.push(Inst::Mul(h2, x[l])))));
                    }
                }
                Rel::OfTwo(x, y, part) => {
                    let mut p = |i: usize, j: usize| b.push(part[i][j]);
                    let (fx, fy) = (p(1, 0), p(0, 1));
                    let second = [[p(2, 0), p(1, 1)], [p(1, 1), p(0, 2)]];
                    to.extend([((ops[0], l), of(fx)), ((ops[1], l), of(fy))]);
                    for (o, [c, d]) in ops.iter().zip(second).filter(|_| l > 0) {
                        let s = b.push(Inst::Mul(c, x[l]));
                        let t = b.push(Inst::Mul(d, y[l]));
                        to.push(((*o, 0), of(b.push(Inst::Add(s, t)))));
                    }
                }
            }
            to.retain(|&(o, _)| has(o));
            for (j, c) in moved {
                for (at, &(x, s)) in to.iter().enumerate() {
                    let cx = along(b, c, s);
                    if j != (*z, l) {
                        let cx = masked(b, cx);
                        pairs.add(b, x, j, cx);
                        continue;
                    }
                    // A square is one of the sum: each term's, and twice each two terms'.
                    for (at2, &(y, t)) in to.iter().enumerate().skip(at) {
                        let mut cxy = along(b, cx, t);
                        if at2 > at {
                            cxy.0 = b.push(Inst::Add(cxy.0, cxy.0));
                        }
                        let cxy = masked(b, cxy);
                        pairs.add(b, x, y, cxy);
                    }
                }
            }
        }
    }
    let lane = |(k, l): Node, a: usize| {
        let v = nodes[k][if l == 0 { 1 + a } else { packed(n, l - 1, a) }];
        live[v as usize].then_some(v)
    };
    // The sums around the nodes most pairs share: `h_ab += u_a·g_b + u_b·g_a`, `g = Σ_v c·v`.
    let mut tri: Vec<Option<Signed>> = vec![None; n * (n + 1) / 2];
    while !pairs.c.is_empty() {
        let mut deg: std::collections::BTreeMap<Node, usize> = Default::default();
        for &(u, v) in pairs.c.keys() {
            *deg.entry(u).or_default() += 1;
            *deg.entry(v).or_default() += 1;
        }
        let (&u, _) = deg.iter().max_by_key(|&(&u, &d)| (d, u)).expect("a pair");
        let around = pairs.of(u);
        let square = around.iter().all(|&(v, _)| v == u);
        let mut sums: Vec<Option<Signed>> = vec![None; n];
        for (v, c) in around {
            for (a, s) in sums.iter_mut().enumerate() {
                if let Some(t) = lane(v, a) {
                    let d = along(&mut b, c, Slope::Of(t, false));
                    add_to(&mut b, s, d);
                }
            }
        }
        for a in 0..n {
            for c in 0..=a {
                let mut h = None;
                for (x, y) in [(a, c), (c, a)].into_iter().take(if square { 1 } else { 2 }) {
                    if let (Some(t), Some(s)) = (lane(u, x), sums[y]) {
                        let d = along(&mut b, s, Slope::Of(t, false));
                        add_to(&mut b, &mut h, d);
                    }
                }
                if let Some(mut h) = h {
                    if square {
                        h.0 = b.push(Inst::Add(h.0, h.0));
                    }
                    add_to(&mut b, &mut tri[a * (a + 1) / 2 + c], h);
                }
            }
        }
    }
    for (t, h) in tri.into_iter().enumerate().filter_map(|(t, h)| Some((t, h?))) {
        let off = out as u32 * w1 + t as u32;
        let mut s = Some((b.push(Inst::Load { arg: 7, off }), false));
        add_to(&mut b, &mut s, h);
        b.push(Inst::Store { arg: 7, off, v: s.expect("set").0 });
    }
    b
}

/// Where a second-order layout over `n` directions has `∂²/∂η_k∂η_l`.
fn packed(n: usize, k: usize, l: usize) -> usize {
    let (k, l) = (k.max(l), k.min(l));
    1 + n + k * (k + 1) / 2 + l
}

/// An instruction's value operands, as a list (tests).
#[cfg(test)]
pub(super) fn value_operands(inst: &Inst) -> Vec<V> {
    let (o, k) = operands(inst);
    o[..k].to_vec()
}

/// An instruction's value operands.
pub(super) fn operands(inst: &Inst) -> ([V; 3], usize) {
    match *inst {
        Inst::Load { .. } | Inst::Const(_) | Inst::Host(_) | Inst::HostOut(_) => ([0; 3], 0),
        Inst::Neg(x)
        | Inst::Abs(x)
        | Inst::Floor(x)
        | Inst::Ceil(x)
        | Inst::Call1(_, x)
        | Inst::StopGrad(x)
        | Inst::HostArg(x) => ([x, 0, 0], 1),
        Inst::Store { v, .. } => ([v, 0, 0], 1),
        Inst::Add(x, y)
        | Inst::Sub(x, y)
        | Inst::Mul(x, y)
        | Inst::Div(x, y)
        | Inst::Powf(x, y)
        | Inst::Cmp(_, x, y)
        | Inst::And(x, y)
        | Inst::Or(x, y) => ([x, y, 0], 2),
        Inst::Gamma { a, x, .. } => ([a, x, 0], 2),
        Inst::Select(c, x, y) => ([c, x, y], 3),
    }
}

/// `inst` with each value operand mapped by `m`.
fn remap(inst: Inst, m: impl Fn(V) -> V) -> Inst {
    match inst {
        Inst::Load { .. } | Inst::Const(_) | Inst::Host(_) | Inst::HostOut(_) => inst,
        Inst::Add(x, y) => Inst::Add(m(x), m(y)),
        Inst::Sub(x, y) => Inst::Sub(m(x), m(y)),
        Inst::Mul(x, y) => Inst::Mul(m(x), m(y)),
        Inst::Div(x, y) => Inst::Div(m(x), m(y)),
        Inst::Neg(x) => Inst::Neg(m(x)),
        Inst::Abs(x) => Inst::Abs(m(x)),
        Inst::Floor(x) => Inst::Floor(m(x)),
        Inst::Ceil(x) => Inst::Ceil(m(x)),
        Inst::Call1(s, x) => Inst::Call1(s, m(x)),
        Inst::Powf(x, y) => Inst::Powf(m(x), m(y)),
        Inst::Gamma { kind, i, j, a, x } => Inst::Gamma { kind, i, j, a: m(a), x: m(x) },
        Inst::Cmp(c, x, y) => Inst::Cmp(c, m(x), m(y)),
        Inst::And(x, y) => Inst::And(m(x), m(y)),
        Inst::Or(x, y) => Inst::Or(m(x), m(y)),
        Inst::Select(c, x, y) => Inst::Select(m(c), m(x), m(y)),
        Inst::StopGrad(x) => Inst::StopGrad(m(x)),
        Inst::HostArg(x) => Inst::HostArg(m(x)),
        Inst::Store { arg, off, v } => Inst::Store { arg, off, v: m(v) },
    }
}

/// `g` with every instruction that reads no per-seed argument (`per_seed` of a load or store) first, in
/// order, then the rest: the prefix a multi-seed call runs once, and the suffix it runs per
/// seed. Exact: a shared instruction never reads a per-seed one, so every value keeps its
/// operands before it; a host call's arguments, call and outputs are tied by order rather than
/// by operand, so a call any of whose arguments is per seed moves whole. The result carries no
/// dead-arm conditions: they mask a reverse transform's derivatives, and these functions are
/// only run, never transformed again.
fn split_per_seed(g: Func, per_seed: impl Fn(Inst) -> bool) -> (Func, usize) {
    let mut dep = vec![false; g.insts.len()];
    let mut call_dep = false;
    let mut after_host = false;
    for (i, inst) in g.insts.iter().enumerate() {
        let (ops, k) = operands(inst);
        let reads = ops[..k].iter().any(|&x| dep[x as usize]);
        dep[i] = match *inst {
            Inst::Load { .. } => per_seed(*inst),
            Inst::Store { .. } => reads || per_seed(*inst),
            Inst::HostArg(_) => {
                if after_host {
                    call_dep = false;
                    after_host = false;
                }
                call_dep |= reads;
                reads
            }
            Inst::Host(_) => {
                after_host = true;
                call_dep
            }
            Inst::HostOut(_) => call_dep,
            _ => reads,
        };
    }
    // A host call's arguments follow its dependence too: a call that moves takes them along.
    let mut group = false;
    for i in (0..g.insts.len()).rev() {
        match g.insts[i] {
            Inst::Host(_) => group = dep[i],
            Inst::HostArg(_) if group => dep[i] = true,
            _ => {}
        }
    }
    let mut out = Func::new(g.n_args);
    out.insts.reserve_exact(g.insts.len());
    let mut map = vec![V::MAX; g.insts.len()];
    for pass in [false, true] {
        for (i, &inst) in g.insts.iter().enumerate() {
            if dep[i] == pass {
                map[i] = out.insts.len() as V;
                out.insts.push(remap(inst, |x| map[x as usize]));
            }
        }
    }
    let prefix = dep.iter().filter(|d| !**d).count();
    (out, prefix)
}

/// Two reverses of one chunk as one function: `a` on the call's adjoint buffer, `b` on a second
/// one, reached through the second half of a doubled slot table (`up`: the table's first half,
/// in lanes; [`super::kernel_jit`]). An instruction of either that repeats an earlier one is that
/// one, so the forward both recompute is there once. `pa` and `pb` count their leading forward
/// instructions; the returned count is the joined forward's.
pub(super) fn join_reverses(a: &Func, pa: usize, b: &Func, pb: usize, up: u32) -> (Func, usize) {
    let mut out = Func::new(a.n_args);
    let mut seen = std::collections::HashMap::<Inst, V, super::kernel_jit::FxBuild>::default();
    let mut maps = [vec![V::MAX; a.insts.len()], vec![V::MAX; b.insts.len()]];
    let mut prefix = 0;
    for (f, range) in [(0, 0..pa), (1, 0..pb), (0, pa..a.insts.len()), (1, pb..b.insts.len())] {
        if f == 0 && range.start == pa && pa > 0 {
            prefix = out.insts.len();
        }
        for i in range {
            let inst = remap([a, b][f].insts[i], |x| maps[f][x as usize]);
            let inst = match inst {
                Inst::Load { arg, off } if arg >= 4 && f == 1 => Inst::Load { arg, off: off + up },
                Inst::Store { arg, off, v } if f == 1 => Inst::Store { arg, off: off + up, v },
                // Commutative to the bit.
                Inst::Add(x, y) => Inst::Add(x.min(y), x.max(y)),
                Inst::Mul(x, y) => Inst::Mul(x.min(y), x.max(y)),
                i => i,
            };
            // A store writes, an adjoint's load reads what one may have written, and a host
            // call has a state; every other instruction is a function of its operands.
            let pure = !matches!(
                inst,
                Inst::Store { .. }
                    | Inst::Load { arg: 4.., .. }
                    | Inst::HostArg(_)
                    | Inst::Host(_)
                    | Inst::HostOut(_)
            );
            let v = match seen.get(&inst).filter(|_| pure) {
                Some(&v) => v,
                None => {
                    let v = out.push(inst);
                    if pure {
                        seen.insert(inst, v);
                    }
                    v
                }
            };
            maps[f][i] = v;
        }
    }
    (out, prefix)
}

/// Whether a multi-seed kernel's load or store is of a seed's own buffer.
fn of_seed(i: Inst) -> bool {
    matches!(i, Inst::Load { arg, .. } | Inst::Store { arg, .. }
        if matches!(arg, 4 | 7) || arg & !1 == TAPE_SEED)
}

/// The arguments a taped forward ([`taped`]) keeps its values in. [`TAPE`] is a buffer of its own:
/// the forward's `adj` and the reverse's `base`. A rows kernel has neither to spare, so it keeps
/// what its seeds share just below `base` and each seed's own just below that seed's block
/// (negative offsets, the kernel's lengths known when it is built). The odd code after each is
/// the same place, holding at an even offset two values the reverse's vector operations read
/// together.
pub(super) const TAPE: u8 = 8;
const TAPE_SHARED: u8 = 10;
const TAPE_SEED: u8 = 12;

/// Whether a tape argument's buffer is the adjoint one; `None` for any other argument.
pub(super) fn tape_in_adj(arg: u8, store: bool) -> Option<bool> {
    match arg & !1 {
        TAPE => Some(store),
        TAPE_SHARED => Some(false),
        TAPE_SEED => Some(true),
        _ => None,
    }
}

/// Whether a tape argument holds pairs.
pub(super) fn tape_pair(arg: u8) -> bool {
    arg > TAPE && arg % 2 == 1
}

/// A reverse that reads a tape: its instructions that read no adjoint first (`prefix` of them),
/// over slots of `lanes` lanes.
pub(super) struct Reader {
    g: Func,
    prefix: usize,
    lanes: u32,
}

impl Reader {
    /// `rows`: a rows reverse ([`tangent_reverse_rows`]), whose adjoints are the offsets from
    /// there on of the arguments its values are in.
    pub(super) fn new(g: Func, lanes: usize, rows: Option<usize>) -> Self {
        let g = super::kernel_jit::settled(g, 0).0;
        let (g, prefix) = split_per_seed(g, |i| match i {
            Inst::Load { arg, off } => match rows {
                Some(from) => matches!(arg, 0 | 4) && off as usize >= from,
                None => arg >= 4,
            },
            _ => true,
        });
        Reader { g, prefix, lanes: lanes as u32 }
    }
}

/// A forward and its reverses that share one evaluation ([`taped`]), each with the count of its
/// leading instructions a call's seeds share.
pub(super) struct Taped {
    pub fwd: (Func, usize),
    /// Per reader; `None` where it reads what the forward does not keep.
    pub rev: Vec<Option<(Func, usize)>>,
    /// The doubles one call keeps: its own, and per seed of a rows call.
    pub len: [usize; 2],
}

/// The reverses `readers` of `f` cut where their forward ends: `f` (over `lanes` lanes a
/// slot) with every forward value the adjoints read stored to the tape, and the adjoints alone,
/// those values loaded back: a step's reverse is `X̄ᵢ = f_x(Xᵢ)ᵀ k̄ᵢ` at the forward's own stage
/// values, so nothing of the forward is evaluated a second time. A constant, a literal and a
/// condition are made again instead of kept.
///
/// The tape holds what any of the first `keep` `readers` reads, so one forward serves them all:
/// the narrower sweeps of a wide layout, whose lanes are the leading ones of its slots, as well.
/// `rows`: `f` is a rows forward ([`tangent_rows`]) and its one reader a rows reverse.
pub(super) fn taped(f: Func, lanes: usize, readers: Vec<Reader>, keep: usize, rows: bool) -> Taped {
    let f = super::kernel_jit::settled(f, 0).0;
    let lanes = lanes as u32;
    // The keeping readers' forwards, then `f`, then a further reader's: a value more than one
    // holds is there once. A host call is its arguments' values, and is made again where an
    // output of it is first read after another call.
    let mut fwd = Func::new(f.n_args);
    let mut seen =
        std::collections::HashMap::<(Inst, usize), V, super::kernel_jit::FxBuild>::default();
    let mut calls: Vec<(Vec<V>, Inst)> = Vec::new();
    let mut last = usize::MAX;
    let mut stores = Vec::new();
    let mut number = |insts: &[Inst], lo: u32, fwd: &mut Func| {
        let mut map = vec![V::MAX; insts.len()];
        let (mut args, mut call) = (Vec::new(), 0);
        for (i, &inst) in insts.iter().enumerate() {
            let inst = match remap(inst, |x| map[x as usize]) {
                store @ Inst::Store { .. } => {
                    stores.push(store);
                    continue;
                }
                Inst::HostArg(x) => {
                    args.push(x);
                    continue;
                }
                host @ Inst::Host(_) => {
                    let c = (std::mem::take(&mut args), host);
                    call = calls.iter().position(|x| *x == c).unwrap_or(calls.len());
                    if call == calls.len() {
                        calls.push(c);
                    }
                    continue;
                }
                Inst::Load { arg, off } if lo != lanes => {
                    Inst::Load { arg, off: off / lo * lanes + off % lo }
                }
                // A literal has no tangent.
                Inst::Load { arg: 6, .. } => Inst::Const(0),
                // Commutative to the bit.
                Inst::Add(x, y) => Inst::Add(x.min(y), x.max(y)),
                Inst::Mul(x, y) => Inst::Mul(x.min(y), x.max(y)),
                i => i,
            };
            let of = if matches!(inst, Inst::HostOut(_)) { call } else { 0 };
            map[i] = *seen.entry((inst, of)).or_insert_with(|| {
                if matches!(inst, Inst::HostOut(_)) && last != call {
                    let (args, host) = &calls[call];
                    args.iter().for_each(|&x| {
                        fwd.push(Inst::HostArg(x));
                    });
                    fwd.push(*host);
                    last = call;
                }
                fwd.push(inst)
            });
        }
        map
    };
    let mut maps: Vec<Vec<V>> = Vec::new();
    for (j, r) in readers.iter().enumerate() {
        if j == keep {
            number(&f.insts, lanes, &mut fwd);
        }
        maps.push(number(&r.g.insts[..r.prefix], r.lanes, &mut fwd));
    }
    if readers.len() == keep {
        number(&f.insts, lanes, &mut fwd);
    }
    drop((seen, f));
    let n = fwd.insts.len();
    // Which values are conditions, and which are a seed's own.
    let (mut cond, mut own) = (vec![false; n], vec![false; n]);
    let (mut arg_own, mut call_own) = (false, false);
    for (i, inst) in fwd.insts.iter().enumerate() {
        cond[i] = match *inst {
            Inst::Cmp(..) | Inst::And(..) | Inst::Or(..) => true,
            Inst::Select(_, a, _) | Inst::StopGrad(a) => cond[a as usize],
            _ => false,
        };
        let (ops, k) = operands(inst);
        own[i] = matches!(*inst, Inst::Load { arg: 4, .. })
            || ops[..k].iter().any(|&o| own[o as usize])
            || (call_own && matches!(*inst, Inst::HostOut(_)));
        match *inst {
            Inst::HostArg(_) => arg_own |= own[i],
            Inst::Host(_) => call_own = std::mem::take(&mut arg_own),
            _ => {}
        }
    }
    let again =
        |i: usize| cond[i] || matches!(fwd.insts[i], Inst::Const(_) | Inst::Load { arg: 2, .. });
    // The forward values a reverse's adjoints read, through the ones made again.
    let reads = |r: &Reader, map: &[V]| {
        let mut need = vec![false; n];
        for inst in &r.g.insts[r.prefix..] {
            let (ops, k) = operands(inst);
            for &o in ops[..k].iter().filter(|&&o| (o as usize) < r.prefix) {
                need[map[o as usize] as usize] = true;
            }
        }
        for i in (0..n).rev().filter(|&i| again(i)) {
            if need[i] {
                let (ops, k) = operands(&fwd.insts[i]);
                ops[..k].iter().for_each(|&o| need[o as usize] = true);
            }
        }
        need
    };
    let mut kept = vec![false; n];
    for (r, map) in readers[..keep].iter().zip(&maps) {
        reads(r, map).iter().zip(&mut kept).for_each(|(&x, k)| *k |= x);
    }
    let code = |i: usize| match (rows, own[i]) {
        (false, _) => TAPE,
        (true, false) => TAPE_SHARED,
        (true, true) => TAPE_SEED,
    };
    let mut at: Vec<Option<(u8, u32)>> = vec![None; n];
    let mut len = [0u32; 2];
    let of = |i: usize| usize::from(rows && own[i]);
    // The pairs the first reader's vector operations take.
    let pairs = super::kernel_jit::simd::pairs(&readers[0].g, readers[0].lanes as usize, true, 0);
    for &[a, b] in pairs.iter().flat_map(|(_, members)| members) {
        if a.max(b) as usize >= readers[0].prefix {
            continue;
        }
        let (a, b) = (maps[0][a as usize] as usize, maps[0][b as usize] as usize);
        let free = |i: usize| kept[i] && !again(i) && at[i].is_none();
        if a != b && of(a) == of(b) && free(a) && free(b) {
            let l = &mut len[of(a)];
            at[a] = Some((code(a) + 1, *l));
            at[b] = Some((code(b) + 1, *l + 1));
            *l += 2;
        }
    }
    for i in (0..n).filter(|&i| kept[i] && !again(i)) {
        at[i].get_or_insert_with(|| {
            len[of(i)] += 1;
            (code(i), len[of(i)] - 1)
        });
    }
    if rows {
        // Below their buffers, a pair still at an even offset.
        len = len.map(|l| l.next_multiple_of(2));
        for (i, a) in at.iter_mut().enumerate() {
            if let Some((_, off)) = a {
                *off = off.wrapping_sub(len[of(i)]);
            }
        }
    }
    let reverse = |r: &Reader, of: &[V]| {
        let need = reads(r, of);
        let mut rev = Func::new(r.g.n_args);
        let mut back = vec![V::MAX; n];
        for i in (0..n).filter(|&i| need[i]) {
            back[i] = rev.push(match fwd.insts[i] {
                Inst::Load { arg: 2, off } => Inst::Load { arg: 2, off: off / lanes * r.lanes },
                inst if again(i) => remap(inst, |x| back[x as usize]),
                _ => {
                    let (arg, off) = at[i]?;
                    Inst::Load { arg, off }
                }
            });
        }
        let shared = rev.insts.len();
        let mut map: Vec<V> =
            of.iter().map(|&v| back.get(v as usize).copied().unwrap_or(V::MAX)).collect();
        for &inst in &r.g.insts[r.prefix..] {
            map.push(rev.push(remap(inst, |x| map[x as usize])));
        }
        Some(if rows { split_per_seed(rev, of_seed) } else { (rev, shared) })
    };
    let rev = readers.into_iter().zip(&maps).map(|(r, of)| reverse(&r, of)).collect();
    for (i, a) in at.iter().enumerate() {
        if let Some((arg, off)) = *a {
            stores.push(Inst::Store { arg, off, v: i as V });
        }
    }
    for s in stores {
        fwd.push(s);
    }
    let fwd = if rows { split_per_seed(fwd, of_seed) } else { (fwd, 0) };
    Taped { fwd, rev, len: len.map(|l| l as usize) }
}

/// The forward `f` differentiated along one direction, laid out for a multi-seed call
/// (#2980): the tangent of argument `a` is argument `n + a` at the same offsets ([`tangent`]
/// at `k = 1`), which the reverse kernels' calling convention binds to a per-seed buffer; and
/// every instruction that reads no tangent comes first ([`split_per_seed`]). Those — the
/// primal, its stores included — run once per call; the rest once per seed, each seed's
/// tangents in its own buffer.
pub(super) fn tangent_rows(f: &Func) -> Option<(Func, usize)> {
    let (g, _) = tangent(f, 1, 0, |_, _| false);
    let n = f.n_args;
    // The literals' tangents (argument `n + 2`) are zeros, so reading them reads no tangent.
    Some(split_per_seed(
        g,
        |i| matches!(i, Inst::Load { arg, .. } | Inst::Store { arg, .. } if arg >= n && arg != n + 2),
    ))
}

/// The reverse `rev` of the forward `f` differentiated along one direction, for a multi-seed call
/// whose adjoint seed every seed shares (#2980): `tangent(rev, 1)`, its arguments
/// placed on a doubled slot table — the call's entries, then the same entries a plan's slot
/// count on — so the shared buffer is `[values | adjoints]` and each seed's
/// `[values' tangents | adjoints' tangents]`, through the arguments a kernel already binds
/// (inputs `0`, outputs `3`, a seed's inputs `4` and outputs `7`). `n_in` is the chunk's input
/// entries, `l` the lanes. The values and adjoints (the forward recomputation and the reverse
/// seeded with the shared `ū`) run once per call; every tangent once per seed. Returns the
/// function, its prefix, and the entry count `k` the table's second half starts at: a caller
/// builds the doubled table from the first `k` entries ([`super::kernel_jit`]).
pub(super) fn tangent_reverse_rows(
    f: &Func, rev: Func, n_in: usize, l: usize,
) -> Option<(Func, usize, usize)> {
    let n = f.n_args;
    if n != 4 {
        return None;
    }
    let n_out = f
        .insts
        .iter()
        .filter_map(|i| match *i {
            Inst::Store { arg: 3, off, .. } => Some(off as usize / l + 1),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let (mut g, _) = tangent(&rev, 1, 0, |_, _| false);
    g.n_args = n;
    g.live = Vec::new();
    // Entry `e`'s copy in the table's second half.
    let k = (n_in + n_out) as u32;
    let up = |off: u32| off + k * l as u32;
    for inst in &mut g.insts {
        *inst = match *inst {
            // Values: the primal (inputs 0, outputs 3, literals 2) unchanged.
            Inst::Load { arg: 0 | 2, .. } => continue,
            // Adjoints: the shared buffer's second half.
            Inst::Load { arg: 4, off } => Inst::Load { arg: 0, off: up(off) },
            Inst::Load { arg: 7, off } => Inst::Load { arg: 0, off: up(off) + (n_in * l) as u32 },
            Inst::Store { arg: 4, off, v } => {
                Inst::Store { arg: 3, off: off + (n_out * l) as u32, v }
            }
            // The values' tangents: each seed's first half.
            Inst::Load { arg: 8, off } => Inst::Load { arg: 4, off },
            Inst::Store { arg: 11, off, v } => Inst::Store { arg: 7, off, v },
            // The adjoints' tangents: each seed's second half.
            Inst::Load { arg: 12, off } => Inst::Load { arg: 4, off: up(off) },
            Inst::Load { arg: 15, off } => Inst::Load { arg: 4, off: up(off) + (n_in * l) as u32 },
            Inst::Store { arg: 12, off, v } => {
                Inst::Store { arg: 7, off: off + (n_out * l) as u32, v }
            }
            // Literals' adjoints and every literal tangent: zeros, never stored (a dropped store
            // keeps its index, as a constant: nothing reads a store's).
            Inst::Load { arg: 6 | 10 | 14, .. } | Inst::Store { arg: 6 | 10 | 14, .. } => {
                Inst::Const(0f64.to_bits())
            }
            Inst::Load { .. } | Inst::Store { .. } => return None,
            _ => continue,
        };
    }
    let (g, prefix) = split_per_seed(g, of_seed);
    Some((g, prefix, n_in + n_out))
}

/// [`tangent`] in `k` directions with the tangents packed into the value arguments: a
/// function of the same arguments over slots of `l·(1 + k)` lanes, location `i·l + lane` of
/// the base function at `i·l(1+k) + lane` and its tangent along `j` at
/// `i·l(1+k) + l + lane·k + j` (`Layout::tan`). Argument 2 (the literals, indexed by slot
/// alone) has no tangents: their loads are zeros.
pub(super) fn tangent_packed(f: &Func, k: usize, l: usize, seed_tangents: bool) -> Func {
    tangent_packed_prefix(f, k, l, seed_tangents, 0, |_, _| false).0
}

/// [`tangent_packed`] with [`tangent`]'s count of the instructions `f`'s first `prefix` became
/// (packing moves locations, never instructions) and its `zero`, of packed locations.
pub(super) fn tangent_packed_prefix(
    f: &Func, k: usize, l: usize, seed_tangents: bool, prefix: usize,
    zero: impl Fn(u8, u32) -> bool,
) -> (Func, usize) {
    let n = f.n_args;
    let wl = (l * (1 + k)) as u32;
    let (l32, k32) = (l as u32, k as u32);
    let place = |arg: u8, off: u32| -> (u8, u32) {
        if arg < n {
            let (i, lane) = (off / l32, off % l32);
            (arg, i * wl + lane)
        } else {
            let (loc, j) = (off / k32, off % k32);
            let (i, lane) = (loc / l32, loc % l32);
            (arg - n, i * wl + l32 + lane * k32 + j)
        }
    };
    let (mut out, emitted) = tangent(f, k, prefix, |arg, off| {
        let (arg, off) = place(arg, off);
        zero(arg, off)
    });
    out.n_args = n;
    for inst in &mut out.insts {
        match inst {
            Inst::Load { arg, .. } if *arg == n + 2 && !seed_tangents => {
                *inst = Inst::Const(0f64.to_bits());
            }
            Inst::Load { arg, off } | Inst::Store { arg, off, .. } => {
                (*arg, *off) = place(*arg, *off);
            }
            _ => {}
        }
    }
    (out, emitted)
}

/// Run a [`Func`] in Rust: the reference semantics the native lowering must reproduce, and
/// the tests' oracle for [`reverse`].
#[cfg(test)]
pub(super) fn interpret(f: &Func, args: &mut [&mut [f64]]) {
    assert_eq!(args.len(), f.n_args as usize);
    let mut x = vec![0.0f64; f.insts.len()];
    let mut c = vec![false; f.insts.len()];
    for (i, inst) in f.insts.iter().enumerate() {
        let r = |v: V| x[v as usize];
        x[i] = match *inst {
            Inst::Load { arg, off } => args[arg as usize][off as usize],
            Inst::Const(bits) => f64::from_bits(bits),
            Inst::Add(a, b) => r(a) + r(b),
            Inst::Sub(a, b) => r(a) - r(b),
            Inst::Mul(a, b) => r(a) * r(b),
            Inst::Div(a, b) => r(a) / r(b),
            Inst::Neg(a) => -r(a),
            Inst::Abs(a) => r(a).abs(),
            Inst::Floor(a) => r(a).floor(),
            Inst::Ceil(a) => r(a).ceil(),
            Inst::Call1(Shim1::Exp, a) => r(a).exp(),
            Inst::Call1(Shim1::Ln, a) => r(a).ln(),
            Inst::Call1(Shim1::Round, a) => r(a).round(),
            Inst::Call1(Shim1::Sqrt, a) => r(a).sqrt(),
            Inst::Call1(Shim1::Cos, a) => r(a).cos(),
            Inst::Call1(Shim1::Sin, a) => r(a).sin(),
            Inst::Call1(Shim1::Acos, a) => r(a).acos(),
            Inst::Call1(Shim1::LnGamma, a) => crate::stats::special::ln_gamma(r(a)),
            Inst::Call1(Shim1::Digamma, a) => crate::stats::special::digamma(r(a)),
            Inst::Call1(Shim1::Trigamma, a) => crate::stats::special::trigamma(r(a)),
            Inst::Call1(Shim1::Tetragamma, a) => crate::stats::special::tetragamma(r(a)),
            Inst::Call1(Shim1::Pentagamma, a) => crate::stats::special::pentagamma(r(a)),
            Inst::Call1(
                s @ (Shim1::NegSin | Shim1::ExpRel(_) | Shim1::Jet(..) | Shim1::Nan),
                a,
            ) => (s.f())(r(a)),
            Inst::Powf(a, b) => r(a).powf(r(b)),
            Inst::Gamma { kind, i, j, a, x } => kind.partial(r(a), r(x), i, j),
            Inst::Cmp(cc, a, b) => {
                c[i] = cc.holds(r(a), r(b));
                0.0
            }
            Inst::And(a, b) => {
                c[i] = c[a as usize] && c[b as usize];
                0.0
            }
            Inst::Or(a, b) => {
                c[i] = c[a as usize] || c[b as usize];
                0.0
            }
            Inst::Select(k, a, b) => {
                if c[k as usize] {
                    r(a)
                } else {
                    r(b)
                }
            }
            Inst::Store { arg, off, v } => {
                args[arg as usize][off as usize] = r(v);
                0.0
            }
            Inst::HostArg(a) => {
                host::arg(r(a));
                0.0
            }
            Inst::Host(f) => {
                host::call(f);
                0.0
            }
            Inst::HostOut(k) => host::out(k),
            Inst::StopGrad(a) => r(a),
        };
    }
}

/// Forward-mode tangents of a [`Func`] in Rust: `dargs[a][off]` is the tangent of input
/// `args[a][off]`, and each store writes its value's tangent into `dargs`. The reverse
/// pass's oracle — an independent derivation of the same scalar code (no finite
/// differences): every instruction's derivative rule applied forwards.
#[cfg(test)]
pub(super) fn interpret_tangent(f: &Func, args: &[&[f64]], dargs: &mut [Vec<f64>]) {
    let mut x = vec![0.0f64; f.insts.len()];
    let mut dx = vec![0.0f64; f.insts.len()];
    let mut c = vec![false; f.insts.len()];
    for (i, inst) in f.insts.iter().enumerate() {
        let r = |v: V| x[v as usize];
        let d = |v: V| dx[v as usize];
        let (val, tan) = match *inst {
            Inst::Load { arg, off } => {
                (args[arg as usize][off as usize], dargs[arg as usize][off as usize])
            }
            Inst::Const(bits) => (f64::from_bits(bits), 0.0),
            Inst::Add(a, b) => (r(a) + r(b), d(a) + d(b)),
            Inst::Sub(a, b) => (r(a) - r(b), d(a) - d(b)),
            Inst::Mul(a, b) => (r(a) * r(b), d(a) * r(b) + r(a) * d(b)),
            Inst::Div(a, b) => {
                let q = r(a) / r(b);
                (q, (d(a) - q * d(b)) / r(b))
            }
            Inst::Neg(a) => (-r(a), -d(a)),
            Inst::Abs(a) => (r(a).abs(), if r(a) >= 0.0 { d(a) } else { -d(a) }),
            Inst::Floor(a) => (r(a).floor(), 0.0),
            Inst::Ceil(a) => (r(a).ceil(), 0.0),
            Inst::Call1(Shim1::Exp, a) => {
                let e = r(a).exp();
                (e, e * d(a))
            }
            Inst::Call1(Shim1::Ln, a) => (r(a).ln(), d(a) / r(a)),
            Inst::Call1(Shim1::Round, a) => (r(a).round(), 0.0),
            Inst::Call1(Shim1::Sqrt, a) => {
                let s = r(a).sqrt();
                (s, 0.5 * d(a) / s)
            }
            Inst::Call1(Shim1::Cos, a) => (r(a).cos(), -r(a).sin() * d(a)),
            Inst::Call1(Shim1::Sin, a) => (r(a).sin(), r(a).cos() * d(a)),
            Inst::Call1(Shim1::Acos, a) => (r(a).acos(), -d(a) / (1.0 - r(a) * r(a)).sqrt()),
            Inst::Call1(Shim1::LnGamma, a) => {
                (crate::stats::special::ln_gamma(r(a)), crate::stats::special::digamma(r(a)) * d(a))
            }
            Inst::Call1(Shim1::Digamma, a) => {
                (crate::stats::special::digamma(r(a)), crate::stats::special::trigamma(r(a)) * d(a))
            }
            Inst::Call1(Shim1::Trigamma, a) => (
                crate::stats::special::trigamma(r(a)),
                crate::stats::special::tetragamma(r(a)) * d(a),
            ),
            Inst::Call1(Shim1::Tetragamma, a) => (
                crate::stats::special::tetragamma(r(a)),
                crate::stats::special::pentagamma(r(a)) * d(a),
            ),
            Inst::Call1(Shim1::Pentagamma, a) => {
                (crate::stats::special::pentagamma(r(a)), f64::NAN)
            }
            Inst::Call1(Shim1::NegSin, a) => (-r(a).sin(), -r(a).cos() * d(a)),
            Inst::Call1(s @ Shim1::ExpRel(k), a) => {
                ((s.f())(r(a)), (Shim1::ExpRel(k.saturating_add(1)).f())(r(a)) * d(a))
            }
            Inst::Call1(s @ Shim1::Jet(f, k), a) => {
                ((s.f())(r(a)), (Shim1::Jet(f, k.saturating_add(1)).f())(r(a)) * d(a))
            }
            Inst::Call1(Shim1::Nan, _) => (f64::NAN, f64::NAN),
            Inst::Gamma { kind, i, j, a, x } => {
                let f = |i, j| kind.partial(r(a), r(x), i, j);
                (f(i, j), f(i + 1, j) * d(a) + f(i, j + 1) * d(x))
            }
            Inst::Powf(a, b) => {
                let p = r(a).powf(r(b));
                let da = r(b) * r(a).powf(r(b) - 1.0) * d(a);
                let db = if r(a) > 0.0 { p * r(a).ln() * d(b) } else { 0.0 };
                (p, da + db)
            }
            Inst::Cmp(cc, a, b) => {
                c[i] = cc.holds(r(a), r(b));
                (0.0, 0.0)
            }
            Inst::And(a, b) => {
                c[i] = c[a as usize] && c[b as usize];
                (0.0, 0.0)
            }
            Inst::Or(a, b) => {
                c[i] = c[a as usize] || c[b as usize];
                (0.0, 0.0)
            }
            Inst::Select(k, a, b) => {
                if c[k as usize] {
                    (r(a), d(a))
                } else {
                    (r(b), d(b))
                }
            }
            Inst::Store { arg, off, v } => {
                dargs[arg as usize][off as usize] = d(v);
                (0.0, 0.0)
            }
            Inst::HostArg(a) => {
                host::arg(r(a));
                (0.0, 0.0)
            }
            Inst::Host(f) => {
                host::call(f);
                (0.0, 0.0)
            }
            Inst::HostOut(k) => (host::out(k), 0.0),
            Inst::StopGrad(a) => (r(a), 0.0),
        };
        x[i] = val;
        dx[i] = tan;
    }
}
