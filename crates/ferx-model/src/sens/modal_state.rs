//! The amounts of a 1–3 compartment disposition, with or without a depot, carried from event to
//! event in the disposition's modes while its parameters change: the state of the event walk
//! ([`propagate`](super::propagate)) for predictions (`T = f64`) and every recording of them.
//!
//! **Coordinates.** With the micro rates `k_j1` back from peripheral `j`, `k_1j` into it and
//! `d_jm = k_j1 − λ_m`, mode `m` of the amounts `x` is `y_m = x_1 + Σ_j (k_j1/d_jm)·x_j` and the
//! amounts are `x_1 = Σ_m c_m·y_m`, `x_j = Σ_m (k_1j·c_m/d_jm)·y_m`, `c_m` the residue of the
//! central impulse response. Then `y_m' = −λ_m·y_m + g + R_m` with the depot's flux `g = KA·A`
//! and the infusions `R`, `R_m` their rates in the coordinates of mode `m`: the walk
//! of `kernel_jit::modes`.
//!
//! **A parameter change** leaves the amounts, so it is `y ← (into new)·(out of old)·y` and
//! `g ← (KA'/KA)·g`: nothing at all for one compartment and an unchanged `KA`.
//!
//! **Coinciding micro rates.** `λ_2` of three compartments lies between `k_21` and `k_31`, so at
//! `k_21 = k_31` both its `d` are 0 and `y_2` has a pole. The characteristic polynomial at `k_21`
//! and `k_31` gives `Π_m d_2m = k_12·k_21·δ` and `Π_m d_3m = −k_13·k_31·δ`, `δ = k_31 − k_21`: so
//! `d_22 = −δ·e_2` and `d_32 = δ·e_3` with `e_2, e_3 > 0` formed from the outer modes, and the
//! coordinate `δ·y_2` and its way back are smooth through `δ = 0`. (Away from it
//! `e_2 = (λ_2 − k_21)/δ` and `e_3 = (k_31 − λ_2)/δ` are the better numbers.) It is driven by `δ·g`,
//! a second flux. The two-compartment `d` are the roots of `d² ∓ u·d − k_12·k_21`,
//! `u = k_10 + k_12 − k_21`: the larger as a sum of positives, the other from their product.
//!
//! **An infusion into the depot** at rate `r` is `g = r + g̃` with `g̃' = −KA·g̃`: a constant input
//! `r` like the central one, and a step of `∓r` in `g̃` where it starts and ends.
//!
//! **A compartment without exchange** (`Q` or its volume not positive, or a depot with `KA` not
//! positive) has nothing to do with the others: its amount is a coordinate of its own that stands
//! still, and the rest is the smaller disposition. No flux may drive it, so a walk that meets such
//! parameters ([`ModalStates::over`]) has a flux for every mode, whose multiples may be 0, beside
//! the depot's own; the depot's is then its amount itself.
//!
//! **A steady state** is each mode's own geometric train, in closed form.

use super::num::{bateman_ss, ss_factor, BranchCmp, PkNum};
use super::one_cpt::{mode_infusion_ss, running_pulses};
use super::propagate::{cl_or_v_degenerate_g, PkDual};
use crate::parser::model_parser::rhs_regcode::kernel_jit::modes::ModeWalk;
use crate::pk::topology::Channel;
use crate::types::PkModel;

/// The infusion rate per [`Channel`] (central, the peripherals, the depot); `None`: none runs.
pub(crate) type Rates<T> = [Option<T>; 4];
const DEPOT: usize = 3;

/// Add `x` to the rate into `ch`.
pub(crate) fn add_rate<T: PkNum>(rates: &mut Rates<T>, ch: Channel, x: T) {
    let r = &mut rates[slot(ch)];
    *r = Some(r.map_or(x, |r| r + x));
}

fn slot(ch: Channel) -> usize {
    match ch {
        Channel::Central => 0,
        Channel::Periph1 => 1,
        Channel::Periph2 => 2,
        Channel::Depot => DEPOT,
    }
}

/// A dose of a steady state: a bolus's amount, or an infusion's rate and duration.
pub(crate) enum Pulse<T> {
    Bolus(T),
    Infusion(T, T),
}

/// A coefficient; the 0s and 1s of most models cost nothing.
#[derive(Clone, Copy)]
enum Coef<T> {
    Zero,
    One,
    Is(T),
}

impl<T: PkNum> Coef<T> {
    fn of(self, x: T) -> Option<T> {
        match self {
            Coef::Zero => None,
            Coef::One => Some(x),
            Coef::Is(c) => Some(c * x),
        }
    }
    fn times(self, o: Self) -> Self {
        match (self, o) {
            (Coef::Zero, _) | (_, Coef::Zero) => Coef::Zero,
            (Coef::One, x) | (x, Coef::One) => x,
            (Coef::Is(a), Coef::Is(b)) => Coef::Is(a * b),
        }
    }
    fn plus(self, o: Self) -> Self {
        match (self, o) {
            (Coef::Zero, x) | (x, Coef::Zero) => x,
            (a, b) => Coef::Is(a.number() + b.number()),
        }
    }
    fn number(self) -> T {
        match self {
            Coef::Zero => T::from_f64(0.0),
            Coef::One => T::from_f64(1.0),
            Coef::Is(x) => x,
        }
    }
}

/// One parameter set's coordinates.
struct Basis<T> {
    /// Its rate constants in the walk; `None` where the amounts themselves are the coordinates
    /// and no time ever passes.
    rates: Option<u32>,
    lam: Vec<T>,
    /// The depot's flux over its amount; [`Coef::One`], the amount itself, where it has none.
    ka: Coef<T>,
    /// Per mode, its coordinate of a unit amount in each compartment, central first; the first
    /// is also what drives it, over the depot's flux.
    into: Vec<Vec<Coef<T>>>,
    /// Per compartment, its amount of a unit of each mode.
    out: Vec<Vec<Coef<T>>>,
    /// Per compartment, the functional that reads it, once one has.
    reads: Vec<Option<u32>>,
}

/// The modes of two compartments: `(λ, into, out)`.
fn two<T: PkNum>(pk: &PkDual<T>) -> Modes<T> {
    let (k10, k12, k21) = (pk.cl / pk.v, pk.q / pk.v, pk.q / pk.v2);
    let (a, b, ab) = super::two_cpt::roots_g(k10, k12, k21);
    let (da, db) = super::two_cpt::offsets_g(k10, k12, k21, ab);
    let r = T::from_f64(1.0) / ab;
    let per = k12 * r;
    let less = |x: T| T::from_f64(0.0) - x;
    (
        vec![a, b],
        vec![vec![Coef::One, Coef::Is(less(k21 / da))], vec![Coef::One, Coef::Is(k21 / db)]],
        vec![vec![Coef::Is(da * r), Coef::Is(db * r)], vec![Coef::Is(less(per)), Coef::Is(per)]],
    )
}

/// The modes of three compartments, the middle one's coordinate scaled by `δ = k31 − k21`.
fn three<T: PkNum>(pk: &PkDual<T>) -> Modes<T> {
    let (k12, k13) = (pk.q / pk.v, pk.q3 / pk.v);
    let (a, b, g, k21, k31) =
        super::three_cpt::macro_rates_three_cpt_g(pk.cl, pk.v, pk.q, pk.v2, pk.q3, pk.v3);
    let less = |x: T| T::from_f64(0.0) - x;
    let (ab, bg, ag) = (a - b, b - g, a - g);
    // `d_2m`, `d_3m` of the outer modes, and `e_2`, `e_3` from the products over all three.
    let (a2, a3, g2, g3) = (k21 - a, k31 - a, k21 - g, k31 - g);
    let delta = k31 - k21;
    let (one, zero) = (T::from_f64(1.0), T::from_f64(0.0));
    // Or, `β` lying between the two, from `β` itself: `e_2 = (β − k21)/δ`, `e_3 = (k31 − β)/δ`. That
    // loses digits as `δ` goes to 0, the products as an outer root comes near a micro rate: what is
    // further from 0 decides, on the values. The other one's divisors are 1.
    let size = |x: T| T::select_if(BranchCmp::Lt, x, zero, less(x), x);
    let least = |x: T, y: T| T::select_if(BranchCmp::Lt, x, y, x, y);
    let near = least(least(size(a2), size(a3)), least(size(g2), size(g3)));
    let far = size(delta);
    let pick = |x: T, y: T| T::select_if(BranchCmp::Gt, far, near, x, y);
    let d = pick(delta, one);
    let e2 = pick((b - k21) / d, less(k12 * k21 / pick(one, a2 * g2)));
    let e3 = pick((k31 - b) / d, less(k13 * k31 / pick(one, a3 * g3)));
    // `Π_{n≠m}(λ_n − λ_m)` of the outer modes, and `(α − β)(β − γ)`.
    let (pa, pb, pg) = (one / (ab * ag), one / (ab * bg), one / (ag * bg));
    let is = Coef::Is;
    (
        vec![a, b, g],
        vec![
            vec![Coef::One, is(k21 / a2), is(k31 / a3)],
            vec![is(delta), is(less(k21 / e2)), is(k31 / e3)],
            vec![Coef::One, is(k21 / g2), is(k31 / g3)],
        ],
        vec![
            vec![is(a2 * a3 * pa), is(delta * e2 * e3 * pb), is(g2 * g3 * pg)],
            vec![is(k12 * a3 * pa), is(less(k12 * e3 * pb)), is(k12 * g3 * pg)],
            vec![is(k13 * a2 * pa), is(k13 * e2 * pb), is(k13 * g2 * pg)],
        ],
    )
}

type Modes<T> = (Vec<T>, Vec<Vec<Coef<T>>>, Vec<Vec<Coef<T>>>);

/// A smaller disposition's `modes` as those of `1 + periph` compartments: its compartments are
/// `of`'s first, and the others stand still, each a mode of its own.
fn with_apart<T: PkNum>((mut lam, into, out): Modes<T>, of: [usize; 3], periph: usize) -> Modes<T> {
    let (n, all) = (lam.len(), 1 + periph);
    lam.resize(all, T::from_f64(0.0));
    let grown = |small: &[Vec<Coef<T>>], place: &dyn Fn(usize, usize) -> (usize, usize)| {
        let mut m = vec![vec![Coef::Zero; all]; all];
        for i in 0..all {
            let (r, c) = place(i, i);
            m[r][c] = Coef::One;
        }
        for (i, row) in small.iter().enumerate() {
            for (j, &x) in row.iter().enumerate() {
                let (r, c) = place(i, j);
                m[r][c] = x;
            }
        }
        m
    };
    debug_assert!(n <= all);
    // Modes keep their order, compartments their places.
    let into = grown(&into, &|m, c| (m, of[c]));
    let out = grown(&out, &|c, m| (of[c], m));
    (lam, into, out)
}

/// A state of the walk; the empty system has none. A step, a dose or a change of rates takes it
/// and gives the next one, the change perhaps made in its place: so it is no `Copy`, and a second
/// way on from it is a [`ModalStates::branch`], after which it is not changed in place.
pub(crate) struct At<T> {
    step: u32,
    basis: usize,
    /// The infusions its components hold.
    rates: Rates<T>,
}

/// The states of one subject's walk.
pub(crate) struct ModalStates<T> {
    n_states: usize,
    /// Whether slot 0 of the state layout is a depot, and how many peripherals there are.
    depot: bool,
    periph: usize,
    walk: ModeWalk<T>,
    /// Whether every mode has a flux of its own, beside the depot's.
    apart: bool,
    /// Per parameter set met, the inputs that say which and its basis.
    known: Vec<(Vec<u32>, usize)>,
    bases: Vec<Basis<T>>,
}

impl<T: PkNum> ModalStates<T> {
    /// Over `pk_model`'s compartments, with infusions where `infused`, for a walk that meets the
    /// parameter sets `pks`: more of them only where every compartment exchanges.
    pub fn over<'p>(
        pk_model: PkModel, infused: bool, pks: impl IntoIterator<Item = &'p PkDual<T>>,
    ) -> Self {
        let (n_states, central) = pk_model.topology().state_layout();
        let (depot, modes) = (central == 1, n_states - central);
        // value-read-ok: a shape that serves both; `basis` guards each set's own.
        let none = |x: T| x.probe_value() <= 0.0;
        let apart = depot
            && pks.into_iter().any(|p| {
                none(p.ka)
                    || (modes > 1 && (none(p.q) || none(p.v2)))
                    || (modes > 2 && (none(p.q3) || none(p.v3)))
            });
        // Three compartments drive their middle mode with a multiple of the flux of its own.
        let flux: &[u8] = match (apart, modes) {
            (true, _) => &[1, 2, 3][..modes],
            (_, 3) => &[0, 1, 0],
            _ => &[0; 2][..modes],
        };
        let rate = &[0, 1, 2][..modes];
        let walk = ModeWalk::new(modes, depot.then_some(flux), infused.then_some(rate));
        let (known, bases) = (Vec::new(), Vec::new());
        Self { n_states, depot, periph: modes - 1, walk, apart, known, bases }
    }

    /// `s` once more: for a second way on from it.
    pub fn branch(&mut self, s: &Option<At<T>>) -> Option<At<T>> {
        s.as_ref().map(|s| {
            self.walk.branch(s.step);
            At { step: s.step, basis: s.basis, rates: s.rates }
        })
    }

    /// The basis of `pk`. `CL` and `V` are the caller's to check.
    fn basis(&mut self, pk: &PkDual<T>) -> usize {
        let mut key = [pk.cl, pk.v, pk.q, pk.v2, pk.q3, pk.v3][..2 + 2 * self.periph].to_vec();
        key.extend(self.depot.then_some(pk.ka));
        let ids: Vec<u32> = key.iter().map(|&x| self.walk.number(x)).collect();
        if let Some(k) = self.known.iter().rev().find(|k| k.0 == ids) {
            return k.1;
        }
        let some = |x: T| !x.br_cmp_c(BranchCmp::Le, 0.0);
        let first = self.periph > 0 && some(pk.q) && some(pk.v2);
        let second = self.periph > 1 && some(pk.q3) && some(pk.v3);
        let (lam, into, out) = match (first, second) {
            (true, true) => three(pk),
            (true, false) => with_apart(two(pk), [0, 1, 2], self.periph),
            (false, true) => {
                let p = PkDual { q: pk.q3, v2: pk.v3, ..*pk };
                with_apart(two(&p), [0, 2, 1], self.periph)
            }
            (false, false) => with_apart(
                (vec![pk.cl / pk.v], vec![vec![Coef::One]], vec![vec![Coef::One]]),
                [0, 1, 2],
                self.periph,
            ),
        };
        let feeds = self.depot && some(pk.ka);
        let (k, ka) = match feeds {
            true => (pk.ka, Coef::Is(pk.ka)),
            false => (T::from_f64(0.0), Coef::One),
        };
        let rates = Some(self.walk.rates(self.depot.then_some(k), &lam));
        let b = self.keep(Basis { rates, lam, ka, into, out, reads: Vec::new() });
        self.known.push((ids, b));
        b
    }

    fn keep(&mut self, mut b: Basis<T>) -> usize {
        b.reads = vec![None; self.n_states];
        self.bases.push(b);
        self.bases.len() - 1
    }

    /// The amounts as their own coordinates.
    fn amounts(&mut self) -> usize {
        let n = self.periph + 1;
        let row = |i| (0..n).map(|j| if i == j { Coef::One } else { Coef::Zero }).collect();
        let unit = || (0..n).map(row).collect();
        let (into, out) = (unit(), unit());
        self.keep(Basis { rates: None, lam: Vec::new(), ka: Coef::One, into, out, reads: vec![] })
    }

    /// Whether the depot empties into the central compartment in basis `b`.
    fn feeds(&self, b: usize) -> bool {
        matches!(self.bases[b].ka, Coef::Is(_))
    }

    /// Per flux of the walk, its multiple of the depot's in basis `b`.
    fn fluxes(&self, b: usize) -> Vec<Coef<T>> {
        if self.apart {
            // The amounts as coordinates ([`Self::amounts`]) are never driven either.
            let feeds = self.feeds(b);
            let into = self.bases[b].into.iter().map(|w| if feeds { w[0] } else { Coef::Zero });
            return std::iter::once(Coef::One).chain(into).collect();
        }
        let own = [Coef::One, if self.periph == 2 { self.bases[b].into[1][0] } else { Coef::One }];
        own[..if self.depot { 1 + usize::from(self.periph == 2) } else { 0 }].to_vec()
    }

    /// `g` more in the depot's flux.
    fn flux_adds(&self, b: usize, g: T) -> Vec<(u8, T, bool)> {
        let of = self.fluxes(b).into_iter().enumerate();
        of.filter_map(|(f, c)| c.of(g).map(|g| (ModeWalk::<T>::flux(f), g, false))).collect()
    }

    /// `amount` more in compartment `slot` of the state layout.
    fn amount_adds(&self, b: usize, slot: usize, amount: T) -> Vec<(u8, T, bool)> {
        let basis = &self.bases[b];
        if self.depot && slot == 0 {
            return basis.ka.of(amount).map_or(Vec::new(), |g| self.flux_adds(b, g));
        }
        let c = slot - usize::from(self.depot);
        let modes = basis.into.iter().enumerate();
        modes.filter_map(|(m, w)| w[c].of(amount).map(|y| (self.walk.mode(m), y, false))).collect()
    }

    /// The infusions in every mode's coordinate; one into the depot is one into the central
    /// compartment (and a step of its flux, [`Self::enter`]).
    fn rate_adds(&self, b: usize, rates: &Rates<T>) -> Vec<(u8, T, bool)> {
        let fed = rates[DEPOT].filter(|_| self.feeds(b));
        let of = |w: &Vec<Coef<T>>| {
            let each = (0..=self.periph).map(|c| (c, rates[c])).chain([(0, fed)]);
            let parts = each.filter_map(|(c, r)| w[c].of(r?));
            parts.fold(None, |s: Option<T>, x| Some(s.map_or(x, |s| s + x)))
        };
        let modes = self.bases[b].into.iter().enumerate();
        modes.map(|(m, w)| (self.walk.rate(m), of(w).unwrap_or(T::from_f64(0.0)), true)).collect()
    }

    fn same(&mut self, a: Coef<T>, b: Coef<T>) -> bool {
        match (a, b) {
            (Coef::Is(a), Coef::Is(b)) => self.walk.number(a) == self.walk.number(b),
            (Coef::One, Coef::One) | (Coef::Zero, Coef::Zero) => true,
            _ => false,
        }
    }

    /// The change from the coordinates of `from` to those of `to`, if any: the walk's terms, and
    /// what the depot's flux is multiplied by.
    fn change(&mut self, from: usize, to: usize) -> (Vec<(u8, u8, Option<T>)>, Coef<T>) {
        if from == to {
            return (Vec::new(), Coef::One);
        }
        let (old, new) = (self.bases[from].ka, self.bases[to].ka);
        let ka = if !self.depot || self.same(old, new) {
            Coef::One
        } else {
            Coef::Is(new.number() / old.number())
        };
        let mut terms = Vec::new();
        for (f, (new, old)) in self.fluxes(to).into_iter().zip(self.fluxes(from)).enumerate() {
            // A flux with a new multiple comes off the depot's own, whose multiple is never 0.
            let same = self.same(old, new);
            terms.push((f, if same { f } else { 0 }, if same { ka } else { new.times(ka) }));
        }
        let modes = self.walk.mode(0) as usize;
        let (old, new) = (&self.bases[from], &self.bases[to]);
        for (o, w) in new.into.iter().enumerate() {
            for m in 0..=self.periph {
                let each = w.iter().zip(&old.out).map(|(w, v)| w.times(v[m]));
                terms.push((modes + o, modes + m, each.fold(Coef::Zero, Coef::plus)));
            }
        }
        terms.retain(|t| !matches!(t.2, Coef::Zero));
        if terms.iter().all(|t| t.0 == t.1 && matches!(t.2, Coef::One)) {
            terms.clear();
        }
        let factor = |c| if let Coef::Is(x) = c { Some(x) } else { None };
        (terms.into_iter().map(|(o, c, x)| (o as u8, c as u8, factor(x))).collect(), ka)
    }

    /// `s` in the coordinates of basis `b`, with `rates` running.
    fn enter(&mut self, s: Option<At<T>>, b: usize, rates: &Rates<T>) -> At<T> {
        let held = s.as_ref().map_or([None; 4], |s| s.rates);
        let from = s.as_ref().map(|s| s.basis);
        let (terms, ka) = from.map_or((Vec::new(), Coef::One), |from| self.change(from, b));
        let is = |r: &Option<T>| r.map_or(Coef::Zero, Coef::Is);
        let same: Vec<bool> =
            held.iter().zip(rates).map(|(o, n)| self.same(is(o), is(n))).collect();
        let mut adds = Vec::new();
        if held.iter().chain(rates).any(Option::is_some)
            && (!terms.is_empty() || same.contains(&false))
        {
            adds = self.rate_adds(b, rates);
            if !(same[DEPOT] && matches!(ka, Coef::One)) {
                // The walk's flux is the depot's less the rate into it, where it has one: the old
                // one back in, the new one out.
                let zero = T::from_f64(0.0);
                let was = held[DEPOT].filter(|_| s.as_ref().is_some_and(|s| self.feeds(s.basis)));
                let (back, off) =
                    (was.and_then(|r| ka.of(r)), rates[DEPOT].filter(|_| self.feeds(b)));
                if back.is_some() || off.is_some() {
                    let g = back.unwrap_or(zero) - off.unwrap_or(zero);
                    adds.extend(self.flux_adds(b, g));
                }
            }
        }
        let step = match s {
            None => self.walk.start(adds),
            Some(s) if terms.is_empty() => self.walk.add(s.step, adds),
            Some(s) => self.walk.change(s.step, terms, adds),
        };
        At { step, basis: b, rates: *rates }
    }

    /// `s` after `dt` under `pk` and `rates`. `dt` may carry derivatives, and its value may be 0:
    /// that is how a moving boundary's sensitivity enters.
    ///
    /// - A degenerate `CL` or `V` ([`cl_or_v_degenerate_g`]) empties the system, as superposition
    ///   drops a dose with such parameters (#2104).
    /// - The empty system with nothing running stays empty, whatever the parameters: a `NaN` in
    ///   them reaches neither a reading before the first dose nor a later dose with valid ones.
    pub fn flow(
        &mut self, s: Option<At<T>>, dt: T, pk: &PkDual<T>, rates: &Rates<T>,
    ) -> Option<At<T>> {
        if cl_or_v_degenerate_g(pk.cl, pk.v) || s.is_none() && rates.iter().all(Option::is_none) {
            return None;
        }
        let b = self.basis(pk);
        let s = self.enter(s, b, rates);
        let set = self.bases[b].rates.expect("a parameter set's basis");
        // A depot that does not empty keeps what runs into it.
        let kept = rates[DEPOT].filter(|_| !self.feeds(b)).map(|r| self.flux_adds(b, r * dt));
        Some(At { step: self.walk.flow(s.step, dt, set, kept.unwrap_or_default()), ..s })
    }

    /// `s` with `amount` more in compartment `slot` of the state layout; `pk` are the parameters
    /// in force.
    pub fn bolus(&mut self, s: Option<At<T>>, slot: usize, amount: T, pk: &PkDual<T>) -> At<T> {
        if let Some(s) = s {
            let adds = self.amount_adds(s.basis, slot, amount);
            return At { step: self.walk.add(s.step, adds), ..s };
        }
        let valid = !cl_or_v_degenerate_g(pk.cl, pk.v);
        let basis = if valid { self.basis(pk) } else { self.amounts() };
        let step = self.walk.start(self.amount_adds(basis, slot, amount));
        At { step, basis, rates: [None; 4] }
    }

    /// The steady state of `pulse` into compartment `slot` every `ii`, `t` after its newest pulse
    /// (that one included); an infusion's running pulses are the caller's to carry on. `None`
    /// where there is none, which is noted for the user: `CL` or `V` degenerate, or a compartment
    /// that never empties. What it would hold is left out, and the newest pulse is the caller's,
    /// an ordinary dose into the empty system.
    pub fn steady(
        &mut self, pk: &PkDual<T>, slot: usize, pulse: &Pulse<T>, ii: f64, t: T,
    ) -> Option<At<T>> {
        // An infusion into no compartment of the model, which the walk carries nowhere either.
        if slot >= self.n_states {
            return None;
        }
        let fed = self.depot && slot == 0;
        let c = if fed { 0 } else { slot - usize::from(self.depot) };
        let b = match cl_or_v_degenerate_g(pk.cl, pk.v) {
            true => None,
            false => Some(self.basis(pk)).filter(|&b| {
                // The modes the pulse reaches. (The comparison is `ss_factor`'s own: no further
                // guard in a recording.)
                let at = &self.bases[b];
                let mut modes = at.into.iter().zip(&at.lam);
                let stays = |(w, lam): (&Vec<Coef<T>>, &T)| {
                    !matches!(w[c], Coef::Zero) && lam.br_cmp_c(BranchCmp::Le, 0.0)
                };
                !(fed && !self.feeds(b) || modes.any(stays))
            }),
        };
        let Some(b) = b else {
            crate::dosing::note_no_steady_state();
            return None;
        };
        let (basis, ka) = (&self.bases[b], pk.ka);
        let train = |rate: T| (-(rate * t)).exp() * ss_factor(rate, ii);
        let mode = |lam: T| match *pulse {
            Pulse::Bolus(amt) if fed => ka * amt * bateman_ss(lam, ka, t, ii),
            Pulse::Bolus(amt) => amt * train(lam),
            Pulse::Infusion(r, dur) if fed => {
                // The constant input, less a step of the flux at every start and plus one at
                // every end. A pulse as long as its interval has ended where the next one starts,
                // as in `mode_infusion_ss`: one more counted as running gives the same value and
                // the slope from before that end.
                let running = match dur.br_cmp_c(BranchCmp::Gt, ii) {
                    true => running_pulses(dur, ii, t),
                    false => f64::from(t.br_cmp(BranchCmp::Le, dur)),
                };
                let end = t - dur + T::from_f64(running * ii);
                mode_infusion_ss(lam, r, dur, ii, t)
                    + r * (bateman_ss(lam, ka, end, ii) - bateman_ss(lam, ka, t, ii))
            }
            Pulse::Infusion(r, dur) => mode_infusion_ss(lam, r, dur, ii, t),
        };
        let modes = basis.into.iter().zip(&basis.lam).enumerate();
        let mut adds: Vec<_> = modes
            .filter_map(|(m, (w, &lam))| w[c].of(mode(lam)).map(|y| (self.walk.mode(m), y, false)))
            .collect();
        if fed {
            let g = match *pulse {
                Pulse::Bolus(amt) => ka * amt * train(ka),
                Pulse::Infusion(r, dur) => ka * mode_infusion_ss(ka, r, dur, ii, t),
            };
            adds.extend(self.flux_adds(b, g));
        }
        Some(At { step: self.walk.start(adds), basis: b, rates: [None; 4] })
    }

    /// Read the central amount off `s`: its place in [`Self::finish`]'s result.
    pub fn read(&mut self, s: &At<T>) -> usize {
        self.read_slot(s, usize::from(self.depot))
    }

    /// Read the amount in a disposition compartment, `slot` of the state layout.
    pub fn read_slot(&mut self, s: &At<T>, slot: usize) -> usize {
        let basis = &self.bases[s.basis];
        let f = basis.reads[slot].unwrap_or_else(|| {
            let of = basis.out[slot - usize::from(self.depot)].iter().enumerate();
            let w: Vec<_> = of
                .filter(|(_, v)| !matches!(v, Coef::Zero))
                .map(|(m, v)| (self.walk.mode(m), v.number()))
                .collect();
            self.walk.functional(w)
        });
        self.bases[s.basis].reads[slot] = Some(f);
        self.walk.read(s.step, f)
    }

    /// The readings, number `i` passed through `done(i, ·)` ([`ModeWalk::finish_with`]).
    pub fn finish_with(self, done: &mut dyn FnMut(usize, T) -> T) -> Vec<T> {
        self.walk.finish_with(done)
    }

    #[cfg(test)]
    pub fn finish(self) -> Vec<T> {
        self.walk.finish()
    }
}

#[cfg(test)]
#[path = "modal_state_tests.rs"]
mod tests;
