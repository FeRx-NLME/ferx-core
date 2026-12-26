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
    /// Whether anything has been taken off the last step.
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
    /// The state `from` changed by `adds`, in its place where it is the last one and nothing has
    /// been taken off it: `from` is not to be used again.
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
fn phi2(z: f64) -> f64 {
    let (z2, mut even, mut odd) = (z * z, 0.0, 0.0);
    for c in PHI2.iter().rev() {
        even = even * z2 + c[0];
        odd = odd * z2 + c[1];
    }
    even + z * odd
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

/// A gap: its length and its rates by their numbers, the infusions' 0 at [`ZERO`].
struct Rates {
    t: f64,
    r: [f64; 5],
}

impl Rates {
    #[inline(always)]
    fn of(set: &[u32], t: f64, x: Inputs, l: usize) -> Self {
        let mut r = [0.0; 5];
        r.iter_mut().zip(set).for_each(|(r, &i)| *r = x.at(i, l)[0]);
        Rates { t, r }
    }
    /// A mode's rate and its driver's, the smaller first.
    #[inline(always)]
    fn pair(&self, (m, drv): (usize, usize)) -> (usize, usize) {
        if self.r[drv] < self.r[m] {
            (drv, m)
        } else {
            (m, drv)
        }
    }
    /// `e(rate)` of the first `n`.
    #[inline(always)]
    fn exps(&self, n: usize) -> [f64; 5] {
        let x = |k: usize| -self.r[k] * self.t;
        let e = if n <= 2 {
            let [a, b] = exp_each([x(0), x(1)]);
            [a, b, 1.0, 1.0]
        } else {
            exp_each([x(0), x(1), x(2), x(3)])
        };
        [e[0], e[1], e[2], e[3], 1.0]
    }
    /// `B` of the rates `lo` and `hi`, and its first and, where `second`, its second
    /// derivative to the second rate.
    #[inline(always)]
    fn entry(&self, ex: &[f64; 5], (lo, hi): (usize, usize), second: bool) -> [f64; 3] {
        let (t, d, el, eh) = (self.t, self.r[hi] - self.r[lo], ex[lo], ex[hi]);
        let (z, t2) = (d * t, t * t);
        if z < std::f64::consts::LN_2 {
            let bhh = t2 * t * el * phi2(z);
            let bh = -0.5 * (t2 * eh + d * bhh);
            return [t * eh - d * bh, bh, bhh];
        }
        let b = (el - eh) / d;
        let bh = (t * eh - b) / d;
        let bhh = match second {
            false => 0.0,
            // Closed, it cancels: past `z = 2` by less than a factor 2.
            true if z <= 2.0 => t2 * t * el * crate::ode::linear::exprel_with(-z, 0.0, 2),
            true => -(t2 * eh + 2.0 * bh) / d,
        };
        [b, bh, bhh]
    }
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
        self.n_out = 0;
        for g in &mut self.gaps {
            g.at = self.n_out as u32;
            self.n_out += z.nr + z.pairs(g);
        }
    }
    fn sizes(&self) -> Sizes {
        let (modes, d) = (self.modes, usize::from(self.depot));
        Sizes { modes, d, nr: d + modes, fed: d * modes }
    }
    /// The entries over `layout` into `out`; what a reverse reads besides them when `keep`.
    pub fn run(&self, layout: Layout, x: Inputs, keep: bool, out: &mut [f64]) -> Option<ModeLog> {
        assert!(out.len() >= self.n_out * layout.lanes());
        let n: usize = self.gaps.iter().map(|g| self.sizes().pairs(g)).sum();
        let mut log = if keep { take(n * layout.lanes()) } else { Vec::new() };
        if entries_order(layout) > 1 {
            self.high_order(&Lanes::of(layout, Sweep::Forward), x, keep, out, &mut log);
        } else {
            with_alg!(layout, Sweep::Forward, |a| self.first_order(a, x, keep, out, &mut log));
        }
        keep.then_some(ModeLog { l: layout.lanes(), d: log })
    }

    /// [`Self::run`] with the inputs next to each other.
    pub fn run_packed(
        &self, layout: Layout, buf: &[f64], keep: bool, out: &mut [f64],
    ) -> Option<ModeLog> {
        let slots: Vec<u32> = (0..self.n_in as u32).collect();
        self.run(layout, Inputs { buf, slots: &slots }, keep, out)
    }

    /// [`Self::run`] over a value and its first derivatives: the partials times the rates' lanes.
    fn first_order<A: Alg>(&self, a: &A, x: Inputs, keep: bool, out: &mut [f64], log: &mut [f64]) {
        let (z, l) = (self.sizes(), a.l());
        let mut kept = 0;
        for gap in &self.gaps {
            let (tl, rates) = (x.at(gap.t, l), &self.rates[gap.set as usize]);
            let (t, dt) = (tl[0], gap.moves.then_some(tl));
            let o = Rates::of(rates, t, x, l);
            let ex = o.exps(z.nr);
            for (k, &ri) in rates.iter().enumerate() {
                let (r, e) = (x.at(ri, l), ex[k]);
                let to = at_mut(out, gap.at as usize + k, l);
                to[0] = e;
                sum_lanes(a, to, [(-t * e, r)]);
                if let Some(dt) = dt {
                    add_lanes(a, to, -r[0] * e, dt);
                }
            }
            for k in 0..z.pairs(gap) {
                let (lo, hi) = o.pair(z.pair(k));
                let [b, bh, bhh] = o.entry(&ex, (lo, hi), l > 1 && keep);
                let to = at_mut(out, gap.at as usize + z.nr + k, l);
                to[0] = b;
                let rate = |i: usize| (i != ZERO).then(|| x.at(rates[i], l));
                let over = [rate(lo), rate(hi), dt];
                let (rl, eh) = (o.r[lo], ex[hi]);
                if l > 1 {
                    partials(a, to, [-(t * b + bh), bh, eh - rl * b], over);
                }
                if keep {
                    let w = at_mut(log, kept, l);
                    w[0] = bh;
                    if l > 1 {
                        partials(a, w, [-(t * bh + bhh), bhh, -t * eh - rl * bh], over);
                    }
                    kept += 1;
                }
            }
        }
    }

    /// [`Self::run`] over any lanes: `e = exp(−r·t)` and `B = t·e(lo)·φ(z)` in their arithmetic.
    fn high_order(&self, a: &Lanes, x: Inputs, keep: bool, out: &mut [f64], log: &mut [f64]) {
        let (z, l) = (self.sizes(), a.l());
        out.fill(0.0);
        let zero = vec![0.0; l];
        let mut work = vec![0.0; 4 * l];
        let mut kept = 0;
        for gap in &self.gaps {
            let (t, moves, rates) = (x.at(gap.t, l), gap.moves, &self.rates[gap.set as usize]);
            let o = Rates::of(rates, t[0], x, l);
            let ex = o.exps(z.nr);
            let (er, eb) = out[gap.at as usize * l..].split_at_mut(z.nr * l);
            for (k, &ri) in rates.iter().enumerate() {
                let u = &mut work[..l];
                times(a, moves, -1.0, x.at(ri, l), t, u);
                a.lift(&[ex[k]; 5], u, at_mut(er, k, l));
            }
            for k in 0..z.pairs(gap) {
                let (lo, hi) = o.pair(z.pair(k));
                let [b, bh, _] = o.entry(&ex, (lo, hi), false);
                let rate = |i: usize| if i == ZERO { &zero[..] } else { x.at(rates[i], l) };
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
                let to = at_mut(eb, k, l);
                a.mul(1.0, to, te, p);
                to[0] = b;
                if keep {
                    a.lift(&[f[1], f[2], f[3], f[4], 0.0], zl, p);
                    times(a, moves, 1.0, te, t, d);
                    let w = at_mut(log, kept, l);
                    a.mul(1.0, w, d, p);
                    w[0] = bh;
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
            with_alg!(layout, sweep, |a| self.reverse(a, by_hi, x, es, ob, ib));
        }
    }

    /// One seed of [`Self::run_rev`].
    fn reverse<A: Alg>(
        &self, a: &A, by_hi: &[f64], x: Inputs, es: &[f64], ob: &[f64], ib: &mut [f64],
    ) {
        let (z, l) = (self.sizes(), a.l());
        assert!(es.len() >= self.n_out * l && ob.len() >= self.n_out * l);
        let mut kept = 0;
        // Few lanes in local arrays: a known length there stays in registers.
        let mut wide = vec![0.0; if l > FEW { 2 * l } else { 0 }];
        for gap in &self.gaps {
            let (moves, rates) = (gap.moves, &self.rates[gap.set as usize]);
            let (t, first) = (x.at(gap.t, l), gap.at as usize);
            let o = Rates::of(rates, t[0], x, l);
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
                let (lo, hi) = o.pair(z.pair(k - z.nr));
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
/// The lanes of a function of a pair's two rates and the time with the partials `by`, over the
/// lanes of those that have any.
#[inline(always)]
fn partials<A: Alg>(a: &A, to: &mut [f64], by: [f64; 3], [lo, hi, t]: [Option<&[f64]>; 3]) {
    match (lo, hi) {
        (Some(lo), Some(hi)) => sum_lanes(a, to, [(by[0], lo), (by[1], hi)]),
        (Some(x), _) => sum_lanes(a, to, [(by[0], x)]),
        (_, Some(x)) => sum_lanes(a, to, [(by[1], x)]),
        _ => {}
    }
    if let Some(t) = t {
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
