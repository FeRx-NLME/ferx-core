//! The step matrices of a closed form's modes as one call of a compiled plan, and the walk over
//! its doses that is made of them.
//!
//! In the modes `y_m' = −λ_m·y_m + g + R`, with `g' = −k·g` the flux out of the depot and `R` the
//! infusions' rate. Over a gap `t` that is linear in `(g, R, y)`:
//!
//! ```text
//! g ← e(k)·g     y_m ← e(λ_m)·y_m + B(λ_m, k)·g + B(λ_m, 0)·R
//! e(r) = exp(−r·t)     B(a, b) = ∫₀ᵗ exp(−a·s − b·(t−s)) ds
//! ```
//!
//! (each mode's own multiple of `g` and `R` where its coordinate is scaled), and at an instant
//! where the parameters change the coordinates do, by a small matrix.
//!
//! The entries depend on rates and times alone, never on a state, so all of a walk's are formed
//! at once, a gap that several steps have in common (regular doses, one sampling scheme after
//! each) once: the call ([`ModeSpec`]). What is left is a few products per step, which the walk
//! ([`ModeWalk`]) does in its own number type: a recording compiles them.
//!
//! **An entry.** `B(a, b)` is symmetric; with `lo ≤ hi` its two rates, `δ = hi − lo` and `z = δ·t`
//! it is `(e(lo) − e(hi))/δ` from `z = ln 2` on, where that loses no more than a factor
//! `1/(1 − e^{−z}) ≤ 2`. Below, its second derivative to `hi` has a series, and what the closed
//! forms divide by `δ` is solved for the lower derivative, a sum of positive terms:
//!
//! ```text
//! B_hi = −(t²·e(hi) + δ·B_hi,hi)/2     B = t·e(hi) − δ·B_hi
//! ```
//!
//! So a gap costs one exponential per rate. The other derivatives follow from these:
//!
//! ```text
//! B_lo = −(t·B + B_hi)     B_t = e(hi) − lo·B
//! ```
//!
//! and, these differentiated once more, `B_hi,lo = −(t·B_hi + B_hi,hi)`, `B_hi,t = −t·e(hi) −
//! lo·B_hi`. A gap's part in a derivative is thus a few plain numbers that multiply the lanes of
//! the rates; and a reverse reads `B` and `B_hi` alone.

use super::linear::FWD;
use super::linear::{bil, entries_order, full, sides, table, Closed, Sides, Table};
use super::*;
use crate::math::exp_each;
use crate::sens::num::BranchCmp;
use std::array::from_fn;

/// How a state comes from an earlier one, before its amounts are added.
enum From<T> {
    Empty,
    /// `(state, gap)`: after one of [`ModeSpec::gaps`].
    Flow(u32, u32),
    /// `(state, terms)`: `Σ factor·component` over the state's components, per term
    /// `(to, component, factor)`, `None` a 1; a component no term goes to is empty.
    Change(u32, Vec<(u8, u8, Option<T>)>),
}

/// A state: where it comes from, then `(component, amount, whether it replaces the component's)`.
struct Step<T> {
    from: From<T>,
    adds: Vec<(u8, T, bool)>,
}

/// One step matrix: the time, whether that can carry derivatives, and the rates' set.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Gap {
    t: u32,
    moves: bool,
    set: u32,
    /// Whether an infusion runs in it: only then it has the entries `B(λ_m, 0)`.
    infused: bool,
    /// Its entries' place in the call's results.
    at: u32,
}

/// The call: per gap, `e(rate)` of its set (`k`, then every `λ`), then `B(λ_m, k)` per mode with a
/// depot, then `B(λ_m, 0)` per mode where an infusion runs.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct ModeSpec {
    n_in: usize,
    n_out: usize,
    modes: usize,
    depot: bool,
    /// The sets of rate constants' inputs: `k` where there is a depot, then every `λ`.
    rates: Vec<Vec<u32>>,
    gaps: Vec<Gap>,
    /// The number of `B`s.
    pairs: usize,
}

/// A walk being put together over any number type.
pub struct ModeWalk<T> {
    /// Over the numbers of `values`.
    spec: ModeSpec,
    values: Vec<T>,
    seen: HashMap<u64, u32, FxBuild>,
    /// The components are `[fluxes] [infusion rates] y…`; per mode, which flux and which rate
    /// drive it (empty: none does). The first flux is the depot's own.
    flux_of: Vec<u8>,
    rate_of: Vec<u8>,
    n_flux: u8,
    first_mode: u8,
    steps: Vec<Step<T>>,
    /// Per step, the infusion rates that are not 0, a bit each.
    running: Vec<u8>,
    /// The functionals `Σ weight·component`, and `(step, functional)` per reading.
    functionals: Vec<Vec<(u8, T)>>,
    outs: Vec<(u32, u32)>,
    /// Whether the last step is read, or continued more than once ([`Self::branch`]): it is then
    /// what it is, and no change is made in its place.
    used: bool,
}

impl<T: PkNum> ModeWalk<T> {
    /// Over modes driven by the fluxes `flux_of` and the infusion rates `rate_of`, one number
    /// per mode counting from 0 (`None`: no depot, no infusion). A depot has its flux without a
    /// mode too.
    pub fn new(modes: usize, flux_of: Option<&[u8]>, rate_of: Option<&[u8]>) -> Self {
        let count = |of: Option<&[u8]>| of.map_or(0, |of| of.iter().max().map_or(1, |k| k + 1));
        let n_flux = count(flux_of);
        let depot = flux_of.is_some();
        ModeWalk {
            spec: ModeSpec { modes, depot, ..ModeSpec::default() },
            values: Vec::new(),
            seen: HashMap::default(),
            flux_of: flux_of.unwrap_or_default().to_vec(),
            rate_of: rate_of.unwrap_or_default().iter().map(|r| n_flux + r).collect(),
            n_flux,
            first_mode: n_flux + count(rate_of),
            steps: Vec::new(),
            running: Vec::new(),
            functionals: Vec::new(),
            outs: Vec::new(),
            used: false,
        }
    }
    /// A number for `x`: one per value a type can tell apart ([`RecHooks::ident`]).
    pub fn number(&mut self, x: T) -> u32 {
        let new = self.values.len() as u32;
        let at = x.ident().map_or(new, |k| *self.seen.entry(k).or_insert(new));
        if at == new {
            self.values.push(x);
        }
        at
    }
    /// A set of rate constants: the depot's `k` and the modes' `lam`.
    pub fn rates(&mut self, k: Option<T>, lam: &[T]) -> u32 {
        let set = k.iter().chain(lam).map(|&r| self.number(r)).collect();
        self.spec.rates.push(set);
        self.spec.rates.len() as u32 - 1
    }
    /// The components: flux `i`, infusion rate `i`, mode `m`.
    pub fn flux(i: usize) -> u8 {
        i as u8
    }
    pub fn rate(&self, i: usize) -> u8 {
        self.n_flux + i as u8
    }
    pub fn mode(&self, m: usize) -> u8 {
        self.first_mode + m as u8
    }
    /// The bit of component `c` in [`Self::running`].
    fn bit(&self, c: u8) -> u8 {
        if (self.n_flux..self.first_mode).contains(&c) {
            1 << (c - self.n_flux)
        } else {
            0
        }
    }
    fn runs(&self, mut on: u8, adds: &[(u8, T, bool)]) -> u8 {
        for (c, x, set) in adds {
            let bit = self.bit(*c);
            on = if is_none(x, *set) { on & !bit } else { on | bit };
        }
        on
    }
    fn push(&mut self, from: From<T>, adds: Vec<(u8, T, bool)>) -> u32 {
        let on = match &from {
            From::Empty => 0,
            From::Flow(b, _) => self.running[*b as usize],
            From::Change(b, terms) => {
                let on = self.running[*b as usize];
                let to = terms.iter().filter(|x| self.bit(x.1) & on != 0).map(|x| self.bit(x.0));
                to.fold(0, |a, b| a | b)
            }
        };
        self.running.push(self.runs(on, &adds));
        self.steps.push(Step { from, adds });
        self.used = false;
        self.steps.len() as u32 - 1
    }
    /// The state `from` is continued from more than once.
    pub fn branch(&mut self, from: u32) {
        self.used |= from as usize + 1 == self.steps.len();
    }
    /// The state `from` changed by `adds`, in its place where it is the last one and nothing has
    /// been taken off it: `from` is not to be used again, unless by a [`Self::branch`].
    pub fn add(&mut self, from: u32, adds: Vec<(u8, T, bool)>) -> u32 {
        if adds.is_empty() {
            return from;
        }
        if from as usize + 1 == self.steps.len() && !self.used {
            self.running[from as usize] = self.runs(self.running[from as usize], &adds);
            self.steps[from as usize].adds.extend(adds);
            return from;
        }
        let same = (0..self.mode(self.spec.modes)).map(|c| (c, c, None)).collect();
        self.change(from, same, adds)
    }
    /// The empty system changed by `adds`: `(component, amount, whether it replaces the
    /// component's)`.
    pub fn start(&mut self, adds: Vec<(u8, T, bool)>) -> u32 {
        self.push(From::Empty, adds)
    }
    /// The state `t` after `from` under the rates `set`, then changed by `adds`.
    pub fn flow(&mut self, from: u32, t: T, set: u32, adds: Vec<(u8, T, bool)>) -> u32 {
        let infused = self.running[from as usize] != 0;
        let g = Gap { moves: !t.is_constant(), t: self.number(t), set, infused: false, at: 0 };
        let known = self.spec.gaps.iter().rposition(|&x| Gap { infused: false, ..x } == g);
        let gap = known.unwrap_or_else(|| {
            self.spec.gaps.push(g);
            self.spec.gaps.len() - 1
        });
        self.spec.gaps[gap].infused |= infused;
        self.push(From::Flow(from, gap as u32), adds)
    }
    /// The state `from` in other coordinates: per term `(to, component, factor)`, `None` a 1.
    pub fn change(
        &mut self, from: u32, terms: Vec<(u8, u8, Option<T>)>, adds: Vec<(u8, T, bool)>,
    ) -> u32 {
        self.push(From::Change(from, terms), adds)
    }
    /// The functional `Σ weight·component`.
    pub fn functional(&mut self, w: Vec<(u8, T)>) -> u32 {
        self.functionals.push(w);
        self.functionals.len() as u32 - 1
    }
    /// Read `functional` off the state `step`; its place in [`Self::finish`]'s result.
    pub fn read(&mut self, step: u32, functional: u32) -> usize {
        self.used = true;
        self.outs.push((step, functional));
        self.outs.len() - 1
    }

    /// The call and its inputs: the rates and the times among `values`.
    fn call(&self) -> (ModeSpec, Vec<T>) {
        let (mut spec, mut inputs) = (self.spec.clone(), Vec::new());
        let mut place = vec![None; self.values.len()];
        spec.lay_out();
        let times = spec.gaps.iter_mut().map(|g| &mut g.t);
        for i in spec.rates.iter_mut().flatten().chain(times) {
            *i = *place[*i as usize].get_or_insert_with(|| {
                inputs.push(self.values[*i as usize]);
                inputs.len() as u32 - 1
            });
        }
        spec.n_in = inputs.len();
        (spec, inputs)
    }

    /// The readings.
    pub fn finish(self) -> Vec<T> {
        self.finish_with(&mut |_, x| x)
    }

    /// The readings, number `i` passed through `done(i, ·)`. In a recording a step, its readings
    /// and what `done` makes of them are one chunk, which every step of the same kind shares, of
    /// this subject or another.
    pub fn finish_with(self, done: &mut dyn FnMut(usize, T) -> T) -> Vec<T> {
        if self.outs.is_empty() {
            return Vec::new();
        }
        let z = self.spec.sizes();
        let (spec, inputs) = self.call();
        let gaps = spec.gaps.clone();
        let entries = if spec.n_out == 0 { Vec::new() } else { T::step_matrices(spec, &inputs) };
        let (nf, y, n) =
            (self.n_flux as usize, self.first_mode as usize, self.mode(z.modes) as usize);
        let plus = |a: Option<T>, b: Option<T>| match (a, b) {
            (Some(a), Some(b)) => Some(a + b),
            (a, b) => a.or(b),
        };
        // Per step its components, `None` an empty one.
        let mut states: Vec<Option<T>> = vec![None; self.steps.len() * n];
        let mut by_step: Vec<usize> = (0..self.outs.len()).collect();
        by_step.sort_by_key(|&i| self.outs[i].0);
        let mut due = by_step.into_iter().peekable();
        let mut read = vec![T::from_f64(0.0); self.outs.len()];
        for (s, st) in self.steps.iter().enumerate() {
            T::chunk_mark();
            let (past, now) = states.split_at_mut(s * n);
            let now = &mut now[..n];
            match &st.from {
                From::Empty => {}
                &From::Flow(b, g) => {
                    let from = &past[b as usize * n..][..n];
                    let e = &entries[gaps[g as usize].at as usize..];
                    let times = |c: usize, k: usize| from[c].map(|x| x * e[k]);
                    (0..nf).for_each(|c| now[c] = times(c, 0));
                    now[nf..y].copy_from_slice(&from[nf..y]);
                    for m in 0..z.modes {
                        let mut v = times(y + m, z.d + m);
                        if let Some(&f) = self.flux_of.get(m) {
                            v = plus(v, times(f as usize, z.nr + m));
                        }
                        if let Some(&r) = self.rate_of.get(m) {
                            v = plus(v, times(r as usize, z.nr + z.fed + m));
                        }
                        now[y + m] = v;
                    }
                }
                From::Change(b, terms) => {
                    for &(to, c, x) in terms {
                        let v = past[*b as usize * n + c as usize];
                        let v = v.map(|v| x.map_or(v, |x| x * v));
                        now[to as usize] = plus(now[to as usize], v);
                    }
                }
            }
            for &(c, x, set) in &st.adds {
                let c = &mut now[c as usize];
                *c = if is_none(&x, set) { None } else { plus(c.filter(|_| !set), Some(x)) };
            }
            while let Some(i) = due.next_if(|&i| self.outs[i].0 as usize == s) {
                let each = self.functionals[self.outs[i].1 as usize].iter();
                let sum = each.map(|&(c, w)| now[c as usize].map(|v| w * v)).fold(None, plus);
                read[i] = done(i, sum.unwrap_or(T::from_f64(0.0)));
            }
        }
        read
    }
}

/// Whether an amount that replaces a component's leaves it empty: a rate once nothing runs.
fn is_none<T: PkNum>(x: &T, set: bool) -> bool {
    set && x.is_constant() && x.br_cmp_c(BranchCmp::Eq, 0.0)
}

/// `φ''(z) = Σ_j (−z)ʲ/(j!·(j + 3))` of `φ(z) = (1 − e^{−z})/z`, two coefficients a row.
const PHI2: [[f64; 2]; 8] = {
    let (mut c, mut f, mut j) = ([[0.0; 2]; 8], 1.0, 0);
    while j < 16 {
        c[j / 2][j % 2] = 1.0 / (f * (j + 3) as f64);
        f *= -((j + 1) as f64);
        j += 1;
    }
    c
};

/// [`PHI2`]'s sum to `z = ln 2`, where the first term left out is below a tenth of an ulp.
#[inline(always)]
fn phi2<const N: usize>(z: [f64; N]) -> [f64; N] {
    let (mut even, mut odd) = ([0.0; N], [0.0; N]);
    for c in PHI2.iter().rev() {
        for i in 0..N {
            even[i] = even[i] * (z[i] * z[i]) + c[0];
            odd[i] = odd[i] * (z[i] * z[i]) + c[1];
        }
    }
    from_fn(|i| even[i] + z[i] * odd[i])
}

/// A sweep's product of two lane numbers. Written out where it is one of first order, so that a
/// call over few lanes is not spent on finding out which lanes there are.
trait Alg {
    fn l(&self) -> usize;
    /// `o += sign·u·v` (in a reverse, `u` an adjoint).
    fn mul(&self, sign: f64, o: &mut [f64], u: &[f64], v: &[f64]);
}

/// `[value, tangents]` times the same: a first-order forward, and a reverse along tangents. `N`
/// lanes, or as many as it holds where `N` is 0.
struct Jet<const N: usize>(usize);
/// Its transpose: the reverse of a first-order forward.
struct Adj<const N: usize>(usize);
/// Any other layout, by its product table.
struct Lanes {
    l: usize,
    /// The highest power of a lane number less its value that is not zero.
    order: usize,
    table: std::rc::Rc<Table>,
}

impl<const N: usize> Alg for Jet<N> {
    #[inline(always)]
    fn l(&self) -> usize {
        if N == 0 {
            self.0
        } else {
            N
        }
    }
    #[inline(always)]
    fn mul(&self, sign: f64, o: &mut [f64], u: &[f64], v: &[f64]) {
        let l = self.l();
        let (o, u, v) = (&mut o[..l], &u[..l], &v[..l]);
        let (u0, v0) = (sign * u[0], sign * v[0]);
        o[0] += u0 * v[0];
        for k in 1..l {
            o[k] += u[k] * v0 + u0 * v[k];
        }
    }
}

impl<const N: usize> Alg for Adj<N> {
    #[inline(always)]
    fn l(&self) -> usize {
        if N == 0 {
            self.0
        } else {
            N
        }
    }
    #[inline(always)]
    fn mul(&self, sign: f64, o: &mut [f64], u: &[f64], v: &[f64]) {
        let l = self.l();
        let (o, u, v) = (&mut o[..l], &u[..l], &v[..l]);
        let v0 = sign * v[0];
        let mut first = u[0] * v[0];
        for k in 1..l {
            first += u[k] * v[k];
            o[k] += u[k] * v0;
        }
        o[0] += sign * first;
    }
}

impl Lanes {
    fn of(layout: Layout, sweep: Sweep) -> Self {
        let l = layout.lanes();
        let table = table(layout, sweep, Closed::No, &full(l), &full(l));
        Lanes { l, order: entries_order(layout), table }
    }
    /// `Σ_k f[k]/k!·(x − x₀)ᵏ`: the lanes of a function with derivatives `f` at `x₀`.
    fn lift(&self, f: &[f64; 5], x: &[f64], o: &mut [f64]) {
        o[0] = f[0];
        for (o, x) in o[1..].iter_mut().zip(&x[1..]) {
            *o = f[1] * x;
        }
        if self.order > 1 {
            let mut d = x.to_vec();
            d[0] = 0.0;
            let mut p = d.clone();
            let mut c = 1.0;
            for (k, f) in f.iter().enumerate().take(self.order + 1).skip(2) {
                let mut q = vec![0.0; self.l];
                self.mul(1.0, &mut q, &p, &d);
                c /= k as f64;
                for (o, q) in o.iter_mut().zip(&q) {
                    *o += c * f * q;
                }
                p = q;
            }
        }
    }
}

impl Alg for Lanes {
    fn l(&self) -> usize {
        self.l
    }
    fn mul(&self, sign: f64, o: &mut [f64], u: &[f64], v: &[f64]) {
        bil(&self.table.runs, one(), [self.l; 3], sign, o, u, v);
    }
}

/// The index term of a product of two numbers.
fn one() -> &'static super::linear::Terms {
    static ONE: OnceLock<Sides> = OnceLock::new();
    &ONE.get_or_init(|| sides([(0, 0, 0)].into_iter()))[FWD]
}

/// Which arithmetic a sweep's product is.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Shape {
    Jet,
    Adj,
    Table,
}

/// The first-order shapes among the lane tables (`linear::entries`).
fn shape_of(layout: Layout, sweep: Sweep) -> Shape {
    let along = layout.base_lanes() == 1;
    match sweep {
        _ if layout.lanes() == 1 => Shape::Jet,
        Sweep::Curvature => Shape::Jet,
        Sweep::Forward if layout.m == 0 && (along || layout.tan == 0) => Shape::Jet,
        Sweep::Reverse if layout.m == 0 && (along || layout.tan == 0) => Shape::Adj,
        Sweep::TangentReverse if along => Shape::Jet,
        _ => Shape::Table,
    }
}

/// Run `$body` with `$a` the arithmetic of `$sweep` over `$layout`.
macro_rules! with_alg {
    (@run $alg:expr, $a:ident, $body:expr) => {{
        let $a = &$alg;
        $body
    }};
    ($layout:expr, $sweep:expr, |$a:ident| $body:expr) => {{
        let l = $layout.lanes();
        match shape_of($layout, $sweep) {
            Shape::Jet => match l {
                1 => with_alg!(@run Jet::<1>(l), $a, $body),
                2 => with_alg!(@run Jet::<2>(l), $a, $body),
                3 => with_alg!(@run Jet::<3>(l), $a, $body),
                4 => with_alg!(@run Jet::<4>(l), $a, $body),
                5 => with_alg!(@run Jet::<5>(l), $a, $body),
                6 => with_alg!(@run Jet::<6>(l), $a, $body),
                7 => with_alg!(@run Jet::<7>(l), $a, $body),
                8 => with_alg!(@run Jet::<8>(l), $a, $body),
                _ => with_alg!(@run Jet::<0>(l), $a, $body),
            },
            Shape::Adj => match l {
                2 => with_alg!(@run Adj::<2>(l), $a, $body),
                3 => with_alg!(@run Adj::<3>(l), $a, $body),
                4 => with_alg!(@run Adj::<4>(l), $a, $body),
                5 => with_alg!(@run Adj::<5>(l), $a, $body),
                6 => with_alg!(@run Adj::<6>(l), $a, $body),
                7 => with_alg!(@run Adj::<7>(l), $a, $body),
                8 => with_alg!(@run Adj::<8>(l), $a, $body),
                _ => with_alg!(@run Adj::<0>(l), $a, $body),
            },
            Shape::Table => with_alg!(@run Lanes::of($layout, $sweep), $a, $body),
        }
    }};
}

/// The lane counts whose arithmetic is written out ([`with_alg`]).
const FEW: usize = 8;

/// A call's inputs where they lie: number `i` in slot `slots[i]` of `buf`.
#[derive(Clone, Copy)]
pub struct Inputs<'a> {
    pub buf: &'a [f64],
    pub slots: &'a [u32],
}

impl<'a> Inputs<'a> {
    #[inline(always)]
    fn at(&self, i: u32, l: usize) -> &'a [f64] {
        &self.buf[self.slots[i as usize] as usize * l..][..l]
    }
}

/// Number `i` of the inputs' adjoints, laid out as [`Inputs`].
#[inline(always)]
fn bar<'a>(ib: &'a mut [f64], slots: &[u32], i: u32, l: usize) -> &'a mut [f64] {
    &mut ib[slots[i as usize] as usize * l..][..l]
}

/// Entry `i` of `v`, `l` lanes each.
#[inline(always)]
fn at(v: &[f64], i: usize, l: usize) -> &[f64] {
    debug_assert!((i + 1) * l <= v.len());
    // SAFETY: every number is a pair or an entry of a [`ModeSpec`], and `forward` and
    // `reverse` check their buffers against the counts of those once.
    unsafe { v.get_unchecked(i * l..(i + 1) * l) }
}
#[inline(always)]
fn at_mut(v: &mut [f64], i: usize, l: usize) -> &mut [f64] {
    debug_assert!((i + 1) * l <= v.len());
    // SAFETY: as in `at`.
    unsafe { v.get_unchecked_mut(i * l..(i + 1) * l) }
}

#[inline(always)]
fn add_to(o: &mut [f64], v: &[f64]) {
    o.iter_mut().zip(v).for_each(|(o, v)| *o += v);
}

/// A call's kept pass: per `B` of a gap its derivative to the larger rate, `l` lanes.
#[derive(Default)]
pub struct ModeLog {
    l: usize,
    d: Vec<f64>,
}

impl Drop for ModeLog {
    fn drop(&mut self) {
        give(std::mem::take(&mut self.d));
    }
}

impl ModeLog {
    /// Each number's lanes mapped by `f` (a linear map to `l` lanes).
    pub fn map(&self, l: usize, f: &impl Fn(&[f64]) -> Vec<f64>) -> ModeLog {
        ModeLog { l, d: f(&self.d) }
    }
}

/// The counts of a step matrix's entries, in their order: the rates, the pairs with a flux, and
/// the pairs with an infusion where one runs.
#[derive(Clone, Copy)]
struct Sizes {
    modes: usize,
    /// 1 with a depot.
    d: usize,
    nr: usize,
    fed: usize,
}

impl Sizes {
    fn pairs(&self, g: &Gap) -> usize {
        self.fed + usize::from(g.infused) * self.modes
    }
    /// Pair `k`: its mode's rate and its driver's.
    #[inline(always)]
    fn pair(&self, k: usize) -> (usize, usize) {
        if k < self.fed {
            (self.d + k, 0)
        } else {
            (self.d + k - self.fed, ZERO)
        }
    }
}

/// The infusions' driver: a rate of 0.
const ZERO: usize = 4;

/// `B(r, q)` over the time `t` for each rate `r` with one driver of rate `q`, `er` and `eq` their
/// exponentials, with its first and, where `second`, its second derivative to the larger rate.
/// Step by step over all `r`, which a compiler turns into operations on pairs.
#[inline(always)]
fn entries<const M: usize>(
    t: f64, (r, q): ([f64; M], f64), (er, eq): ([f64; M], f64), second: bool,
) -> [[f64; M]; 3] {
    let swap: [bool; M] = from_fn(|i| q < r[i]);
    let el: [f64; M] = from_fn(|i| if swap[i] { eq } else { er[i] });
    let eh: [f64; M] = from_fn(|i| if swap[i] { er[i] } else { eq });
    let d: [f64; M] = from_fn(|i| (q - r[i]).abs());
    let z: [f64; M] = from_fn(|i| d[i] * t);
    let near: [bool; M] = from_fn(|i| z[i] < std::f64::consts::LN_2);
    let (t2, mut o) = (t * t, [[0.0; M]; 3]);
    if !near.iter().all(|n| *n) {
        let v: [f64; M] = from_fn(|i| (el[i] - eh[i]) / d[i]);
        let dv: [f64; M] = from_fn(|i| (t * eh[i] - v[i]) / d[i]);
        (o[0], o[1]) = (v, dv);
        if second {
            for i in (0..M).filter(|&i| !near[i]) {
                o[2][i] = if z[i] <= 2.0 {
                    // Closed, it cancels: past `z = 2` by less than a factor 2.
                    t2 * t * el[i] * crate::ode::linear::exprel_with(-z[i], 0.0, 2)
                } else {
                    -(t2 * eh[i] + 2.0 * dv[i]) / d[i]
                };
            }
        }
    }
    if near.iter().any(|n| *n) {
        let p = phi2(z);
        let ddv: [f64; M] = from_fn(|i| t2 * t * el[i] * p[i]);
        let dv: [f64; M] = from_fn(|i| -0.5 * (t2 * eh[i] + d[i] * ddv[i]));
        let v: [f64; M] = from_fn(|i| t * eh[i] - d[i] * dv[i]);
        for (o, n) in o.iter_mut().zip([v, dv, ddv]) {
            for i in 0..M {
                o[i] = if near[i] { n[i] } else { o[i] };
            }
        }
    }
    o
}

/// Where [`ModeSpec::values`] leaves the `B`s and their derivatives.
struct Places<'a> {
    l: usize,
    out: &'a mut [f64],
    log: &'a mut [f64],
    second: &'a mut [f64],
}

impl Places<'_> {
    /// The `B`s from entry `first`, number `kept`, on.
    #[inline(always)]
    fn put<const M: usize>(&mut self, first: usize, kept: usize, b: [[f64; M]; 3]) {
        for m in 0..M {
            at_mut(self.out, first + m, self.l)[0] = b[0][m];
        }
        if !self.log.is_empty() {
            let log = &mut self.log[kept * self.l..][..M * self.l];
            (0..M).for_each(|m| log[m * self.l] = b[1][m]);
        }
        if !self.second.is_empty() {
            self.second[kept..][..M].copy_from_slice(&b[2]);
        }
    }
}

/// The adjoints of the smaller and of the larger rate of the `B`s with one driver, per mode.
struct Sums<const M: usize> {
    lo: [f64; M],
    hi: [f64; M],
}

impl<const M: usize> Sums<M> {
    /// Add those of one gap: `o` the `B`s' adjoints, `b` the `B`s, `bh` their derivatives.
    #[inline(always)]
    fn add(&mut self, t: f64, o: &[f64], b: &[f64], bh: &[f64]) {
        let (o, b, bh) = (&o[..M], &b[..M], &bh[..M]);
        for m in 0..M {
            let w = o[m] * bh[m];
            self.hi[m] += w;
            self.lo[m] -= w + o[m] * b[m] * t;
        }
    }
}

/// The time's adjoint of the same `B`s: `B_t = e(hi) − lo·B`, the driver's rate and exponential
/// `q` and `eq`.
fn time_bar(o: &[f64], b: &[f64], (r, q): (&[f64], f64), (er, eq): (&[f64], f64)) -> f64 {
    let mut to = 0.0;
    for (((o, b), &r), &er) in o.iter().zip(b).zip(r).zip(er) {
        let (lo, e_hi) = if q < r { (q, er) } else { (r, eq) };
        to += o * e_hi - o * b * lo;
    }
    to
}

/// The rates' numbers of a mode and its driver, the smaller rate first.
#[inline(always)]
fn ordered((m, d): (usize, usize), rate: impl Fn(usize) -> f64) -> (usize, usize) {
    if rate(d) < rate(m) {
        (d, m)
    } else {
        (m, d)
    }
}

/// `$call` with `$nr` the number of rates and `$m` that of modes, known when it is compiled.
macro_rules! with_shape {
    ($spec:expr, |$nr:ident, $m:ident| $call:expr) => {{
        macro_rules! shape {
            ($a:literal, $b:literal) => {{
                const $nr: usize = $a;
                const $m: usize = $b;
                $call
            }};
        }
        match ($spec.depot, $spec.modes) {
            // Degenerate volumes leave a walk without modes: its depot alone, or nothing.
            (false, 0) => {}
            (true, 0) => shape!(1, 0),
            (false, 1) => shape!(1, 1),
            (false, 2) => shape!(2, 2),
            (false, 3) => shape!(3, 3),
            (true, 1) => shape!(2, 1),
            (true, 2) => shape!(3, 2),
            (true, 3) => shape!(4, 3),
            // No disposition has more.
            _ => debug_assert!(false, "{} modes", $spec.modes),
        }
    }};
}

impl ModeSpec {
    pub fn n_in(&self) -> usize {
        self.n_in
    }
    pub fn n_out(&self) -> usize {
        self.n_out
    }
    /// Give every gap its place in the results.
    fn lay_out(&mut self) {
        let z = self.sizes();
        (self.n_out, self.pairs) = (0, 0);
        for g in &mut self.gaps {
            g.at = self.n_out as u32;
            self.n_out += z.nr + z.pairs(g);
            self.pairs += z.pairs(g);
        }
    }
    /// Each gap as a call of its own.
    pub(super) fn gap_by_gap(&self) -> Vec<super::GapCall<ModeSpec>> {
        let one = |g: &Gap| {
            let mut ins: Vec<u32> = Vec::new();
            let mut number = |i: u32| {
                let at = ins.iter().position(|&x| x == i).unwrap_or(ins.len());
                if at == ins.len() {
                    ins.push(i);
                }
                at as u32
            };
            let set: Vec<u32> = self.rates[g.set as usize].iter().map(|&i| number(i)).collect();
            let t = number(g.t);
            let dirs = (0..ins.len() as u32).filter(|&i| g.moves || i != t).collect();
            let gap = Gap { t, set: 0, at: 0, ..*g };
            let (n_in, rates, gaps) = (ins.len(), vec![set], vec![gap]);
            let mut spec = ModeSpec {
                n_in,
                rates,
                gaps,
                modes: self.modes,
                depot: self.depot,
                ..Self::default()
            };
            spec.lay_out();
            super::GapCall { spec, ins, dirs, at: g.at as usize }
        };
        self.gaps.iter().map(one).collect()
    }
    fn sizes(&self) -> Sizes {
        let (modes, d) = (self.modes, usize::from(self.depot));
        Sizes { modes, d, nr: d + modes, fed: d * modes }
    }
    /// The entries over `layout` into `out`; what a reverse reads besides them when `keep`.
    pub fn run(&self, layout: Layout, x: Inputs, keep: bool, out: &mut [f64]) -> Option<ModeLog> {
        assert!(out.len() >= self.n_out * layout.lanes());
        let (l, high) = (layout.lanes(), entries_order(layout) > 1);
        // First-order lanes are made of `B_hi` whether it is kept or not, the kept one's of `B_hihi`.
        let mut log = if keep || l > 1 && !high { take(self.pairs * l) } else { Vec::new() };
        let mut second = if keep && l > 1 && !high { take(self.pairs) } else { Vec::new() };
        if l == 1 {
            with_shape!(self, |NR, M| self.values::<NR, M>(1, x, out, &mut log, &mut []));
        } else {
            with_shape!(self, |NR, M| self.values::<NR, M>(l, x, out, &mut log, &mut second));
            if high {
                self.high_order(&Lanes::of(layout, Sweep::Forward), x, keep, out, &mut log);
            } else {
                with_alg!(layout, Sweep::Forward, |a| self
                    .first_order(a, x, out, &mut log, &second));
            }
        }
        give(second);
        if !keep {
            give(log);
            return None;
        }
        Some(ModeLog { l, d: log })
    }

    /// The entries' values, and into `log` and `second` (a number per `B`), where they are not
    /// empty, the derivatives to the larger rate.
    #[inline(always)]
    fn values<const NR: usize, const M: usize>(
        &self, l: usize, x: Inputs, out: &mut [f64], log: &mut [f64], second: &mut [f64],
    ) {
        let (mut kept, mut set, mut r) = (0, u32::MAX, [0.0; NR]);
        for gap in &self.gaps {
            // Consecutive gaps mostly have the same rates.
            if gap.set != set {
                set = gap.set;
                let rates = &self.rates[set as usize][..NR];
                r = from_fn(|k| x.at(rates[k], l)[0]);
            }
            let (t, first) = (x.at(gap.t, l)[0], gap.at as usize);
            let e = exp_each::<NR>(from_fn(|k| -r[k] * t));
            for k in 0..NR {
                at_mut(out, first + k, l)[0] = e[k];
            }
            let own = (from_fn(|m| r[NR - M + m]), from_fn(|m| e[NR - M + m]));
            let more = !second.is_empty();
            let mut to = Places { l, out: &mut *out, log: &mut *log, second: &mut *second };
            if NR > M {
                to.put(first + NR, kept, entries::<M>(t, (own.0, r[0]), (own.1, e[0]), more));
                kept += M;
            }
            if gap.infused {
                let b = entries::<M>(t, (own.0, 0.0), (own.1, 1.0), more);
                to.put(first + NR + (NR - M) * M, kept, b);
                kept += M;
            }
        }
    }

    /// [`Self::run`] with the inputs next to each other.
    pub fn run_packed(
        &self, layout: Layout, buf: &[f64], keep: bool, out: &mut [f64],
    ) -> Option<ModeLog> {
        let slots: Vec<u32> = (0..self.n_in as u32).collect();
        self.run(layout, Inputs { buf, slots: &slots }, keep, out)
    }

    /// The first derivatives next to the values: the partials times the rates' lanes.
    fn first_order<A: Alg>(
        &self, a: &A, x: Inputs, out: &mut [f64], log: &mut [f64], second: &[f64],
    ) {
        let (z, l) = (self.sizes(), a.l());
        assert!(out.len() >= self.n_out * l && log.len() >= self.pairs * l);
        // The infusions' rate 0 has no lanes of its own.
        let zero = vec![0.0; l];
        let (mut kept, mut set, mut r) = (0, u32::MAX, [&zero[..]; 5]);
        for gap in &self.gaps {
            if gap.set != set {
                set = gap.set;
                r.iter_mut().zip(&self.rates[set as usize]).for_each(|(r, &i)| *r = x.at(i, l));
            }
            let tl = x.at(gap.t, l);
            let (t, first) = (tl[0], gap.at as usize);
            for (k, r) in r[..z.nr].iter().enumerate() {
                let to = at_mut(out, first + k, l);
                let e = to[0];
                sum_lanes(a, to, [(-t * e, r)]);
                if gap.moves {
                    add_lanes(a, to, -r[0] * e, tl);
                }
            }
            for k in 0..z.pairs(gap) {
                let (lo, hi) = ordered(z.pair(k), |i| r[i][0]);
                let eh = if hi == ZERO { 1.0 } else { at(out, first + hi, l)[0] };
                let (to, w) = (at_mut(out, first + z.nr + k, l), at_mut(log, kept, l));
                let (b, bh, rl) = (to[0], w[0], r[lo][0]);
                let over = ([r[lo], r[hi], tl], gap.moves);
                partials(a, to, [-(t * b + bh), bh, eh - rl * b], over);
                if let Some(&bhh) = second.get(kept) {
                    partials(a, w, [-(t * bh + bhh), bhh, -t * eh - rl * bh], over);
                }
                kept += 1;
            }
        }
    }

    /// Any lanes next to the values: `e = exp(−r·t)` and `B = t·e(lo)·φ(z)` in their arithmetic.
    fn high_order(&self, a: &Lanes, x: Inputs, keep: bool, out: &mut [f64], log: &mut [f64]) {
        let (z, l) = (self.sizes(), a.l());
        // An entry's lanes, all but its value, from the terms `u·v`.
        let lanes = |to: &mut [f64], u: &[f64], v: &[f64]| {
            let value = to[0];
            to.fill(0.0);
            a.mul(1.0, to, u, v);
            to[0] = value;
        };
        let zero = vec![0.0; l];
        let mut work = vec![0.0; 4 * l];
        let mut kept = 0;
        for gap in &self.gaps {
            let (t, moves, rates) = (x.at(gap.t, l), gap.moves, &self.rates[gap.set as usize]);
            let (er, eb) = out[gap.at as usize * l..].split_at_mut(z.nr * l);
            for (k, &ri) in rates.iter().enumerate() {
                let u = &mut work[..l];
                times(a, moves, -1.0, x.at(ri, l), t, u);
                let to = at_mut(er, k, l);
                a.lift(&[to[0]; 5], u, to);
            }
            for k in 0..z.pairs(gap) {
                let rate = |i: usize| if i == ZERO { &zero[..] } else { x.at(rates[i], l) };
                let (lo, hi) = ordered(z.pair(k), |i| rate(i)[0]);
                let (zl, w) = work.split_at_mut(l);
                let (d, w) = w.split_at_mut(l);
                let (te, p) = w.split_at_mut(l);
                for ((d, h), lo) in d.iter_mut().zip(rate(hi)).zip(rate(lo)) {
                    *d = h - lo;
                }
                times(a, moves, 1.0, d, t, zl);
                // `φ⁽ᵏ⁾(z) = (−1)ᵏ·g⁽ᵏ⁾(−z)` of `g(z) = (eᶻ − 1)/z`.
                let orders = a.order + usize::from(keep);
                let g = crate::ode::linear::exprel_derivs(-zl[0], orders);
                let f = [g[0], -g[1], g[2], -g[3], g[4]];
                if lo == ZERO {
                    te.copy_from_slice(t);
                } else {
                    times(a, moves, 1.0, at(er, lo, l), t, te);
                }
                a.lift(&f, zl, p);
                lanes(at_mut(eb, k, l), te, p);
                if keep {
                    a.lift(&[f[1], f[2], f[3], f[4], 0.0], zl, p);
                    times(a, moves, 1.0, te, t, d);
                    lanes(at_mut(log, kept, l), d, p);
                    kept += 1;
                }
            }
        }
    }

    /// The reverse of the kept pass `log` at the lanes of `layout`, a prefix of the pass's: per
    /// seed (`sweeps` its pass) a block of `stride` in `bars`, the entries' adjoints from `outs`
    /// on, the inputs' before it in the slots of `x` (added to). `es` are the entries.
    #[allow(clippy::too_many_arguments)]
    pub fn run_rev(
        &self, layout: Layout, sweeps: impl Iterator<Item = Sweep>, log: &ModeLog, x: Inputs,
        es: &[f64], bars: &mut [f64], stride: usize, outs: usize,
    ) {
        let l = layout.lanes();
        let narrow = (log.l != l).then(|| log.map(l, &|v| compact(v, log.l, l)));
        let by_hi = &narrow.as_ref().unwrap_or(log).d;
        for (sweep, bars) in sweeps.zip(bars.chunks_exact_mut(stride)) {
            let (ib, ob) = bars.split_at_mut(outs);
            if l == 1 {
                with_shape!(self, |NR, M| self.values_back::<NR, M>(by_hi, x, es, ob, ib));
            } else {
                with_alg!(layout, sweep, |a| self.reverse(a, by_hi, x, es, ob, ib));
            }
        }
    }

    /// One seed of [`Self::run_rev`] over the values: the adjoints of a set of rates are summed
    /// over the consecutive gaps that have it, those of the two rates of a `B` as the smaller's
    /// and the larger's, which are told apart once per set.
    fn values_back<const NR: usize, const M: usize>(
        &self, by_hi: &[f64], x: Inputs, es: &[f64], ob: &[f64], ib: &mut [f64],
    ) {
        assert!(es.len() >= self.n_out && ob.len() >= self.n_out && by_hi.len() >= self.pairs);
        let fed = (NR - M) * M;
        let (mut kept, mut gaps) = (0, self.gaps.iter().peekable());
        while let Some(set) = gaps.peek().map(|g| g.set) {
            let rates = &self.rates[set as usize][..NR];
            let r: [f64; NR] = from_fn(|k| x.at(rates[k], 1)[0]);
            // Per `B` with a depot, then with an infusion.
            let mut to = [0.0; NR];
            let sums = || Sums { lo: [0.0; M], hi: [0.0; M] };
            let (mut depot, mut infusion) = (sums(), sums());
            while let Some(gap) = gaps.next_if(|g| g.set == set) {
                let (t, first) = (x.at(gap.t, 1)[0], gap.at as usize);
                let (o, e) = (&ob[first..self.n_out], &es[first..self.n_out]);
                for k in 0..NR {
                    // `e_r = −t·e`, `e_t = −r·e`.
                    to[k] -= o[k] * e[k] * t;
                }
                let own = (&r[NR - M..], &e[NR - M..NR]);
                let mut to_t = 0.0;
                if gap.moves {
                    (0..NR).for_each(|k| to_t -= o[k] * e[k] * r[k]);
                }
                if NR > M {
                    let (o, b) = (&o[NR..][..M], &e[NR..][..M]);
                    depot.add(t, o, b, &by_hi[kept..]);
                    kept += M;
                    if gap.moves {
                        to_t += time_bar(o, b, (own.0, r[0]), (own.1, e[0]));
                    }
                }
                if gap.infused {
                    let (o, b) = (&o[NR + fed..][..M], &e[NR + fed..][..M]);
                    infusion.add(t, o, b, &by_hi[kept..]);
                    kept += M;
                    if gap.moves {
                        to_t += time_bar(o, b, (own.0, 0.0), (own.1, 1.0));
                    }
                }
                if gap.moves {
                    bar(ib, x.slots, gap.t, 1)[0] += to_t;
                }
            }
            for m in 0..M {
                let i = NR - M + m;
                if NR > M {
                    let (lo, hi) = (depot.lo[m], depot.hi[m]);
                    let (own, driver) = if r[0] < r[i] { (hi, lo) } else { (lo, hi) };
                    to[i] += own;
                    to[0] += driver;
                }
                to[i] += if 0.0 < r[i] { infusion.hi[m] } else { infusion.lo[m] };
            }
            for (&i, to) in rates.iter().zip(to) {
                bar(ib, x.slots, i, 1)[0] += to;
            }
        }
    }

    /// One seed of [`Self::run_rev`] over more lanes.
    fn reverse<A: Alg>(
        &self, a: &A, by_hi: &[f64], x: Inputs, es: &[f64], ob: &[f64], ib: &mut [f64],
    ) {
        let (z, l) = (self.sizes(), a.l());
        assert!(es.len() >= self.n_out * l && ob.len() >= self.n_out * l);
        assert!(by_hi.len() >= self.pairs * l);
        let mut kept = 0;
        // Few lanes in local arrays: a known length there stays in registers.
        let mut wide = vec![0.0; if l > FEW { 2 * l } else { 0 }];
        for gap in &self.gaps {
            let (moves, rates) = (gap.moves, &self.rates[gap.set as usize]);
            let (t, first) = (x.at(gap.t, l), gap.at as usize);
            for k in 0..z.nr + z.pairs(gap) {
                let mut few = [0.0; 2 * FEW];
                let work = if l > FEW { &mut wide[..] } else { &mut few[..2 * l] };
                if l > FEW {
                    work.fill(0.0);
                }
                let (u, w) = work.split_at_mut(l);
                let bar_of = at(ob, first + k, l);
                a.mul(1.0, u, bar_of, at(es, first + k, l));
                if k < z.nr {
                    // `e_r = −t·e`, `e_t = −r·e`.
                    times_back(a, moves, -1.0, u, t, bar(ib, x.slots, rates[k], l));
                    if moves {
                        a.mul(-1.0, bar(ib, x.slots, gap.t, l), u, x.at(rates[k], l));
                    }
                    continue;
                }
                let rate = |i: usize| if i == ZERO { 0.0 } else { x.at(rates[i], l)[0] };
                let (lo, hi) = ordered(z.pair(k - z.nr), rate);
                a.mul(1.0, w, bar_of, at(by_hi, kept, l));
                kept += 1;
                if hi != ZERO {
                    add_to(bar(ib, x.slots, rates[hi], l), w);
                }
                if lo != ZERO {
                    let to = bar(ib, x.slots, rates[lo], l);
                    to.iter_mut().zip(&*w).for_each(|(o, v)| *o -= v);
                    times_back(a, moves, -1.0, u, t, to);
                }
                if moves {
                    let to = bar(ib, x.slots, gap.t, l);
                    if hi == ZERO {
                        add_to(to, bar_of);
                    } else {
                        a.mul(1.0, to, bar_of, at(es, first + hi, l));
                    }
                    if lo != ZERO {
                        a.mul(-1.0, to, u, x.at(rates[lo], l));
                    }
                }
            }
        }
    }
}

impl ModeSpec {
    /// The entries by the textbook formulas over any number type, an exponential per term and
    /// nothing shared.
    pub fn reference<T: PkNum>(&self, x: &[T]) -> Vec<T> {
        use crate::sens::num::{bateman, one_minus_exp_rel};
        let mut out = Vec::new();
        for g in &self.gaps {
            let rates: Vec<T> = self.rates[g.set as usize].iter().map(|&i| x[i as usize]).collect();
            let (t, lam) = (x[g.t as usize], &rates[usize::from(self.depot)..]);
            out.extend(rates.iter().map(|&r| (-(r * t)).exp()));
            if self.depot {
                out.extend(lam.iter().map(|&a| bateman(a, rates[0], t)));
            }
            if g.infused {
                out.extend(lam.iter().map(|&a| t * one_minus_exp_rel(a * t)));
            }
        }
        out
    }
}

/// The lanes past the value: `Σ f·x` over the terms `(f, x)`.
#[inline(always)]
fn sum_lanes<A: Alg, const K: usize>(a: &A, to: &mut [f64], by: [(f64, &[f64]); K]) {
    let l = a.l();
    let (to, by) = (&mut to[..l], by.map(|(f, x)| (f, &x[..l])));
    for j in 1..l {
        let mut s = by[0].0 * by[0].1[j];
        for (f, x) in &by[1..] {
            s += f * x[j];
        }
        to[j] = s;
    }
}
/// The lanes of a function of two rates and the time with the partials `by`, over the rates'
/// lanes and, where it `moves`, the time's.
#[inline(always)]
fn partials<A: Alg>(
    a: &A, to: &mut [f64], by: [f64; 3], ([lo, hi, t], moves): ([&[f64]; 3], bool),
) {
    sum_lanes(a, to, [(by[0], lo), (by[1], hi)]);
    if moves {
        add_lanes(a, to, by[2], t);
    }
}
#[inline(always)]
fn add_lanes<A: Alg>(a: &A, to: &mut [f64], f: f64, x: &[f64]) {
    let l = a.l();
    let (to, x) = (&mut to[..l], &x[..l]);
    for j in 1..l {
        to[j] += f * x[j];
    }
}

/// `o = sign·u·t`, `t` a plain number unless it `moves`.
#[inline(always)]
fn times<A: Alg>(a: &A, moves: bool, sign: f64, u: &[f64], t: &[f64], o: &mut [f64]) {
    if moves {
        o.fill(0.0);
        a.mul(sign, o, u, t);
    } else {
        let by = sign * t[0];
        o.iter_mut().zip(u).for_each(|(o, u)| *o = u * by);
    }
}

/// `ū += sign·ō·t` of [`times`].
#[inline(always)]
fn times_back<A: Alg>(a: &A, moves: bool, sign: f64, o: &[f64], t: &[f64], u: &mut [f64]) {
    if moves {
        a.mul(sign, u, o, t);
    } else {
        let by = sign * t[0];
        u.iter_mut().zip(o).for_each(|(u, o)| *u += o * by);
    }
}

/// Record the step matrices as one call.
pub fn record(spec: ModeSpec, inputs: &[Tr]) -> Vec<Tr> {
    let vals: Vec<f64> = inputs.iter().map(|v| v.v).collect();
    let mut out = vec![0.0; spec.n_out()];
    spec.run_packed(Layout::F64, &vals, false, &mut out);
    let spec = linear::Segment::Modes(Arc::new(spec));
    record_call(CallKind::Linear(spec), inputs.iter().map(|v| v.r as u32), &out)
}

#[cfg(test)]
#[path = "kernel_jit_modes_tests.rs"]
mod tests;
