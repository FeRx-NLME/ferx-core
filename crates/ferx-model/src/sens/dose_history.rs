//! The doses of a 1–3 compartment closed form as a recurrence over events, in the disposition's
//! modes, for predictions (`T = f64`) and every recording of them.
//!
//! The central concentration is `(1/V)·Σ c·y(λ)` over the modes `(c, λ)`, each amount `y` driven
//! by the depot `A` and the running infusions' rate `R`:
//!
//! ```text
//! A(τ) = A·e^{−KA·τ}        y(τ) = y·e^{−λτ} + KA·A·B(λ, KA, τ) + R·(1 − e^{−λτ})/λ
//! ```
//!
//! with `B` the Bateman function. A bolus adds to `A` or `y`, an infusion's start and end change
//! `R`, and a steady-state record arrives with its whole train. So the state is carried from
//! event to event and an observation reads the latest one: a set of exponentials per distinct
//! time between them, where superposition takes one per (dose, observation) pair. Every term is
//! positive, so nothing cancels. The history lists the events and what they add; the arithmetic
//! is one call (`kernel_jit::modes`), for values and recordings alike.

use super::num::{bateman_ss, ss_factor, BranchCmp, PkNum};
use super::one_cpt::mode_infusion_ss;
use crate::parser::model_parser::rhs_regcode::kernel_jit::modes::ModeWalk;
use crate::types::DoseEvent;

/// What the doses act on.
pub(crate) struct Disposition<T> {
    pub v: T,
    /// The absorption rate of a model whose boluses enter a depot.
    pub ka: Option<T>,
    /// `(c, λ)`; empty where the closed forms read 0 (a repeated root).
    pub modes: Vec<(T, T)>,
    /// Whether a steady state exists (not under a two-compartment `V2 ≤ 0` or `Q < 0`); a
    /// steady-state record counts for nothing otherwise.
    pub settles: bool,
    /// The concentration any dose has instead under a degenerate `CL` or `V` (#2104).
    pub fixed: Option<T>,
}

/// A dose as it enters: an infusion's window, the bioavailability, and its lag, which is the
/// history's unless it goes to a compartment with a lag of its own.
pub(crate) struct DoseInput<T> {
    pub rate: f64,
    pub duration: f64,
    pub f: T,
    pub lag: f64,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Bolus,
    Start,
    End,
}

/// `when`: its time before the history's lag; `at`: its time, summed as a recording's guard
/// sums it (`when + lag`), so that the two never round to opposite sides of an observation.
struct Event {
    when: f64,
    at: f64,
    kind: Kind,
    dose: usize,
}

/// What an observation reads ([`DoseHistory::seek`]).
struct Reading<T> {
    /// The walk's state after the last event and the time since.
    state: Option<(u32, T)>,
    /// Trains outside that state, and the time since the newest pulse of each.
    tails: Vec<(usize, T)>,
}

pub(crate) struct DoseHistory<'a, T> {
    doses: &'a [DoseEvent],
    inputs: Vec<DoseInput<T>>,
    disposition: Disposition<T>,
    lag_val: f64,
    lag: T,
    /// The reset floor and `SS=1` cutoff the events below are live at.
    live: Option<(f64, Option<usize>)>,
    events: Vec<Event>,
    /// The live steady-state infusions that arrive as a train, by arrival.
    trains: Vec<usize>,
    /// The walk's state after each event, as far as an observation has read.
    states: Vec<u32>,
    walk: ModeWalk<T>,
    /// The infusions running after the last of `states`: dose and rate.
    running: Vec<(usize, T)>,
}

fn plus<T: PkNum>(a: Option<T>, b: T) -> Option<T> {
    Some(a.map_or(b, |a| a + b))
}

impl<'a, T: PkNum> DoseHistory<'a, T> {
    pub fn new(
        doses: &'a [DoseEvent], disposition: Disposition<T>, lag_val: f64, lag: T,
        input: impl Fn(&DoseEvent) -> DoseInput<T>,
    ) -> Self {
        let inputs: Vec<DoseInput<T>> = doses.iter().map(input).collect();
        let lam: Vec<T> = disposition.modes.iter().map(|m| m.1).collect();
        let infused = doses.iter().zip(&inputs).any(|(d, i)| d.is_infusion() && i.duration > 0.0);
        let each = vec![0; lam.len()];
        let of = |drives: bool| drives.then_some(&each[..]);
        let mut walk = ModeWalk::new(lam.len(), of(disposition.ka.is_some()), of(infused));
        walk.rates(disposition.ka, &lam);
        Self {
            doses,
            inputs,
            disposition,
            lag_val,
            lag,
            live: None,
            events: Vec::new(),
            trains: Vec::new(),
            states: Vec::new(),
            walk,
            running: Vec::new(),
        }
    }

    /// Dose `k`'s lag less the history's.
    fn lag_shift(&self, k: usize) -> f64 {
        let lag = self.inputs[k].lag;
        if lag == self.lag_val {
            0.0
        } else {
            lag - self.lag_val
        }
    }

    fn lag_of(&self, k: usize) -> T {
        match self.lag_shift(k) {
            0.0 => self.lag,
            s => self.lag + T::from_f64(s),
        }
    }

    /// Whether dose `k` is a steady-state record whose arrival finds its train at the trough, so
    /// that it arrives as the train; past `lag = II` the train runs on from the record
    /// ([`Self::seek`]) and the dose itself arrives alone.
    fn arrives_as_train(&self, k: usize) -> bool {
        let d = &self.doses[k];
        d.ss && d.ii > 0.0 && crate::dosing::ss_arrival_is_trough_g(d, self.lag_of(k))
    }

    fn infuses(&self, k: usize) -> bool {
        self.doses[k].is_infusion() && self.inputs[k].duration > 0.0
    }

    /// Whether dose `k` counts for nothing: an infusion whose window `F ≤ 0` closed.
    fn is_void(&self, k: usize) -> bool {
        let d = &self.doses[k];
        d.is_infusion() && d.duration > 0.0 && !self.infuses(k)
    }

    /// The absorption rate dose `k` goes through; an infusion enters the central compartment.
    fn ka_of(&self, k: usize) -> Option<T> {
        self.disposition.ka.filter(|_| !self.doses[k].is_infusion())
    }

    /// List the events of the doses live at `live`.
    fn restart(&mut self, live: (f64, Option<usize>)) {
        let mut events = std::mem::take(&mut self.events);
        events.clear();
        self.trains.clear();
        for (k, d) in self.doses.iter().enumerate() {
            if !crate::dosing::evid_reset_live(d.time, live.0)
                || !crate::dosing::ss_reset_live(self.doses, live.1, k)
            {
                continue;
            }
            let train = self.arrives_as_train(k);
            if self.is_void(k) || train && !self.disposition.settles {
                continue;
            }
            let (shift, lag) = (self.lag_shift(k), self.inputs[k].lag);
            let mut push = |runs: f64, kind| {
                let time = d.time + runs;
                events.push(Event { when: time + shift, at: time + lag, kind, dose: k });
            };
            if !self.infuses(k) {
                push(0.0, Kind::Bolus);
            } else if !train {
                push(0.0, Kind::Start);
                push(self.inputs[k].duration, Kind::End);
            } else {
                // A steady-state infusion is read as its train (`seek`): its pulses may overlap
                // any number of times, each with an end of its own.
                self.trains.push(k);
            }
        }
        let arrival = |k: usize| self.doses[k].time + self.inputs[k].lag;
        self.trains.sort_by(|&a, &b| arrival(a).total_cmp(&arrival(b)));
        // At one time the ends are last: only past it have they happened (`reached`).
        events.sort_by(|a, b| {
            a.at.total_cmp(&b.at).then((a.kind == Kind::End).cmp(&(b.kind == Kind::End)))
        });
        self.events = events;
        self.states.clear();
        self.running.clear();
        self.live = Some(live);
    }

    /// How many events have happened by `t`. A recording guards the two that bound the count.
    /// An infusion's end has only past it: at the end itself the infusing side is read, whose
    /// lag derivative differs.
    fn reached(&self, t: f64) -> usize {
        let cc = |e: &Event| if e.kind == Kind::End { BranchCmp::Lt } else { BranchCmp::Le };
        let n = self.events.partition_point(|e| cc(e).holds(e.at, t));
        if T::RECORDS_BRANCHES {
            for e in self.events[n.saturating_sub(1)..].iter().take(2) {
                self.lag.br_shift_cmp(e.when, cc(e), t);
            }
        }
        n
    }

    /// What event `e` changes: `(component, amount, whether it replaces the component's)`.
    fn changes(&mut self, e: usize) -> Vec<(u8, T, bool)> {
        T::chunk_mark();
        let Event { kind, dose: k, .. } = self.events[e];
        let (d, inp) = (&self.doses[k], &self.inputs[k]);
        let (train, ii) = (self.arrives_as_train(k), d.ii);
        let flux = ModeWalk::<T>::flux(0);
        let modes = |y: &dyn Fn(T) -> T| -> Vec<(u8, T, bool)> {
            let modes = self.disposition.modes.iter().enumerate();
            modes.map(|(m, &(_, lam))| (self.walk.mode(m), y(lam), false)).collect()
        };
        match kind {
            Kind::Bolus => {
                let amt = inp.f * T::from_f64(d.amt);
                match self.ka_of(k) {
                    // A depot that releases nothing (`KA ≤ 0`) counts for nothing.
                    Some(ka) if ka.br_cmp_c(BranchCmp::Le, 0.0) => Vec::new(),
                    Some(ka) if train => {
                        let zero = T::from_f64(0.0);
                        // The train's amounts at its newest pulse, that pulse in the depot.
                        let mut a = modes(&|lam| ka * amt * bateman_ss(lam, ka, zero, ii));
                        a.push((flux, ka * amt * ss_factor(ka, ii), false));
                        a
                    }
                    Some(ka) => vec![(flux, ka * amt, false)],
                    None if train => modes(&|lam| amt * ss_factor(lam, ii)),
                    None => modes(&|_| amt),
                }
            }
            Kind::Start | Kind::End => {
                if kind == Kind::Start {
                    self.running.push((k, inp.f * T::from_f64(inp.rate)));
                } else {
                    self.running.retain(|x| x.0 != k);
                }
                // The sum of what runs, not a difference: it is 0 once nothing does.
                let rate = self.running.iter().fold(None, |r, x| plus(r, x.1));
                vec![(self.walk.rate(0), rate.unwrap_or(T::from_f64(0.0)), true)]
            }
        }
    }

    /// The state an observation at `t` in the segment from `reset_floor` reads, with the time
    /// since; and the `SS=1` records whose train is not in that state (an infusion's, one
    /// yet to arrive, or one that runs on from the record past `lag = II`), with the time since
    /// their newest pulse. At most one of them has its record by `t`, since it resets what
    /// precedes it; under a negative lag others arrive ahead of theirs.
    fn seek(&mut self, t: f64, reset_floor: f64) -> Reading<T> {
        let cutoff = crate::dosing::ss_reset_cutoff(self.doses, t);
        if self.live != Some((reset_floor, cutoff)) {
            self.restart((reset_floor, cutoff));
        }
        let n = self.reached(t);
        while self.states.len() < n {
            let i = self.states.len();
            let changes = self.changes(i);
            let next = match self.states.last() {
                None => self.walk.start(changes),
                Some(&s) => {
                    let gap = self.events[i].when - self.events[i - 1].when;
                    self.walk.flow(s, T::from_f64(gap), 0, changes)
                }
            };
            self.states.push(next);
        }
        let state = n
            .checked_sub(1)
            .map(|i| (self.states[i], T::from_f64(t - self.events[i].when) - self.lag));
        let tail = cutoff.and_then(|k| {
            let d = &self.doses[k];
            if !crate::dosing::evid_reset_live(d.time, reset_floor)
                || self.is_void(k)
                || !self.disposition.settles
            {
                return None;
            }
            let (lag, since) = (self.lag_of(k), T::from_f64(t - d.time));
            if !self.arrives_as_train(k) {
                return Some((k, since));
            }
            let arrived = if T::RECORDS_BRANCHES {
                self.lag.br_shift_cmp(d.time + self.lag_shift(k), BranchCmp::Le, t)
            } else {
                d.time + self.inputs[k].lag <= t
            };
            if !arrived {
                return Some((k, T::from_f64(t - d.time + d.ii) - lag));
            }
            self.infuses(k).then(|| (k, since - lag))
        });
        let mut tails = Vec::from_iter(tail);
        let ahead = || self.trains.iter().copied().filter(|&k| self.doses[k].time > t);
        let n = ahead().take_while(|&k| self.doses[k].time + self.inputs[k].lag <= t).count();
        if T::RECORDS_BRANCHES {
            // The last to have arrived and the first not to have.
            for k in ahead().skip(n.saturating_sub(1)).take(2) {
                self.lag.br_shift_cmp(self.doses[k].time + self.lag_shift(k), BranchCmp::Le, t);
            }
        }
        tails.extend(
            ahead().take(n).map(|k| (k, T::from_f64(t - self.doses[k].time) - self.lag_of(k))),
        );
        Reading { state, tails }
    }

    /// The readings `Σ_m w_m·y_m + d·A` at every `(time, reset floor)`: per time one number per
    /// entry `(w, d)` of `weights`, `A` the depot's amount, passed through `done(entry, ·)`. Under
    /// a degenerate disposition every one of them is its constant.
    pub fn read(
        mut self, at: impl Iterator<Item = (f64, f64)>, weights: &[(Vec<T>, bool)],
        done: &dyn Fn(usize, T) -> T,
    ) -> Vec<T> {
        let zero = T::from_f64(0.0);
        if let Some(c) = self.disposition.fixed {
            let each = |(t, floor)| {
                let r = self.seek(t, floor);
                let dosed = r.state.is_some() || !r.tails.is_empty();
                vec![if dosed { c } else { zero }; weights.len()]
            };
            return at.flat_map(each).collect();
        }
        // `A` is the flux over `KA`; a depot that releases nothing holds nothing.
        let ka = self.disposition.ka.filter(|ka| !ka.br_cmp_c(BranchCmp::Le, 0.0));
        let functionals: Vec<u32> = weights
            .iter()
            .map(|(w, depot)| {
                let mut f: Vec<_> =
                    w.iter().enumerate().map(|(m, &w)| (self.walk.mode(m), w)).collect();
                if let Some(ka) = ka.filter(|_| *depot) {
                    f.push((ModeWalk::<T>::flux(0), T::from_f64(1.0) / ka));
                }
                self.walk.functional(f)
            })
            .collect();
        // Per reading, whether the walk has a part in it, and the trains outside its state.
        let mut parts: Vec<(bool, Option<T>)> = Vec::new();
        for (t, floor) in at {
            let r = self.seek(t, floor);
            let step = r.state.map(|(s, tau)| self.walk.flow(s, tau, 0, Vec::new()));
            for ((w, depot), &f) in weights.iter().zip(&functionals) {
                let mut tail = None;
                for &(k, tau) in &r.tails {
                    T::chunk_mark();
                    for (&w, &(_, lam)) in w.iter().zip(&self.disposition.modes) {
                        if let Some(x) = self.train(k, lam, tau) {
                            tail = plus(tail, w * x);
                        }
                    }
                    if let Some(ka) = self.ka_of(k).and(ka).filter(|_| *depot) {
                        let d = &self.doses[k];
                        let amt = self.inputs[k].f * T::from_f64(d.amt);
                        tail = plus(tail, amt * (-(ka * tau)).exp() * ss_factor(ka, d.ii));
                    }
                }
                parts.push((step.map(|s| self.walk.read(s, f)).is_some(), tail));
            }
        }
        let of: Vec<usize> = (0..parts.len()).filter(|&p| parts[p].0).collect();
        let entry = |p: usize| p % weights.len();
        let walked = self.walk.finish_with(&mut |i, x| {
            let p = of[i];
            done(entry(p), parts[p].1.map_or(x, |tail| x + tail))
        });
        let mut walked = walked.into_iter();
        let mut all = Vec::with_capacity(parts.len());
        for (p, &(has, tail)) in parts.iter().enumerate() {
            all.push(match (has, tail) {
                (true, _) => walked.next().unwrap_or(zero),
                (false, Some(tail)) => done(entry(p), tail),
                (false, None) => zero,
            });
        }
        all
    }

    /// The central concentrations `Σ c·y(λ)/V` at every `(time, reset floor)`, none below 0.
    pub fn concentrations(self, at: impl Iterator<Item = (f64, f64)>) -> Vec<T> {
        let v = self.disposition.v;
        let w = self.disposition.modes.iter().map(|m| m.0).collect();
        // The sum over `V`, not weights `c/V`: those overflow at a `V` where the amounts, which
        // shrink with it, still give a concentration.
        self.read(at, &[(w, false)], &|_, sum| {
            let c = sum / v;
            // Production's `conc.max(0.0)`; a `NaN` passes.
            if c.br_cmp_c(BranchCmp::Lt, 0.0) {
                T::from_f64(0.0)
            } else {
                c
            }
        })
    }

    /// Mode `λ`'s amount from dose `k`'s steady-state train, `t` after its newest pulse.
    fn train(&self, k: usize, lam: T, t: T) -> Option<T> {
        let (d, inp) = (&self.doses[k], &self.inputs[k]);
        if self.infuses(k) {
            let rate = inp.f * T::from_f64(inp.rate);
            return Some(mode_infusion_ss(lam, rate, T::from_f64(inp.duration), d.ii, t));
        }
        let amt = inp.f * T::from_f64(d.amt);
        match self.ka_of(k) {
            Some(ka) if ka.br_cmp_c(BranchCmp::Le, 0.0) => None,
            Some(ka) => Some(ka * amt * bateman_ss(lam, ka, t, d.ii)),
            None => Some(amt * (-(lam * t)).exp() * ss_factor(lam, d.ii)),
        }
    }
}
