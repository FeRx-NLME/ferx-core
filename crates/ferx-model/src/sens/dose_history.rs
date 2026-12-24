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
//! event to event and an observation reads the latest one: a set of exponentials per event and
//! one per observation, where superposition takes one per (dose, observation) pair. Every term is
//! positive, so nothing cancels.

use super::num::{bateman, bateman_ss, one_minus_exp_rel, ss_factor, BranchCmp, PkNum};
use super::one_cpt::mode_infusion_ss;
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

/// The amounts just after an event; `None`: none yet.
#[derive(Clone, Copy)]
struct State<T> {
    depot: Option<T>,
    modes: Option<[T; 3]>,
    rate: Option<T>,
}

/// What an observation reads ([`DoseHistory::seek`]).
pub(crate) struct Reading<T> {
    state: Option<(State<T>, T)>,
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
    /// After each event, as far as an observation has read.
    states: Vec<State<T>>,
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
        let inputs = doses.iter().map(input).collect();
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

    /// Mode `λ`'s amount `dt` after `s`.
    fn mode_after(&self, s: &State<T>, m: usize, dt: T) -> Option<T> {
        let lam = self.disposition.modes[m].1;
        let mut y = s.modes.map(|a| a[m] * (-(lam * dt)).exp());
        if let (Some(a), Some(ka)) = (s.depot, self.disposition.ka) {
            y = plus(y, ka * a * bateman(lam, ka, dt));
        }
        if let Some(r) = s.rate {
            y = plus(y, r * dt * one_minus_exp_rel(lam * dt));
        }
        y
    }

    fn depot_after(&self, s: &State<T>, dt: T) -> Option<T> {
        Some(s.depot? * (-(self.disposition.ka? * dt)).exp())
    }

    /// Add `y(λ)` to every mode of `s`.
    fn add_modes(&self, s: &mut State<T>, y: impl Fn(T) -> T) {
        let mut own = s.modes;
        for (m, &(_, lam)) in self.disposition.modes.iter().enumerate() {
            let y = y(lam);
            let a = own.get_or_insert([T::from_f64(0.0); 3]);
            a[m] = if s.modes.is_some() { a[m] + y } else { y };
        }
        s.modes = own;
    }

    fn apply(&mut self, e: usize, s: &mut State<T>) {
        let Event { kind, dose: k, .. } = self.events[e];
        let (d, inp) = (&self.doses[k], &self.inputs[k]);
        let (train, ii) = (self.arrives_as_train(k), d.ii);
        match kind {
            Kind::Bolus => {
                let amt = inp.f * T::from_f64(d.amt);
                match self.ka_of(k) {
                    // A depot that releases nothing (`KA ≤ 0`) counts for nothing.
                    Some(ka) if ka.br_cmp_c(BranchCmp::Le, 0.0) => {}
                    Some(ka) if train => {
                        let zero = T::from_f64(0.0);
                        s.depot = plus(s.depot, amt * ss_factor(ka, ii));
                        // The train's amounts at its newest pulse, that pulse in the depot.
                        self.add_modes(s, |lam| ka * amt * bateman_ss(lam, ka, zero, ii));
                    }
                    Some(_) => s.depot = plus(s.depot, amt),
                    None if train => self.add_modes(s, |lam| amt * ss_factor(lam, ii)),
                    None => self.add_modes(s, |_| amt),
                }
            }
            Kind::Start => {
                self.running.push((k, inp.f * T::from_f64(inp.rate)));
                s.rate = self.running.iter().fold(None, |r, x| plus(r, x.1));
            }
            Kind::End => {
                self.running.retain(|x| x.0 != k);
                s.rate = self.running.iter().fold(None, |r, x| plus(r, x.1));
            }
        }
    }

    /// The state an observation at `t` in the segment from `reset_floor` reads, with the time
    /// since; and the `SS=1` records whose train is not in that state (an infusion's, one
    /// yet to arrive, or one that runs on from the record past `lag = II`), with the time since
    /// their newest pulse. At most one of them has its record by `t`, since it resets what
    /// precedes it; under a negative lag others arrive ahead of theirs.
    pub fn seek(&mut self, t: f64, reset_floor: f64) -> Reading<T> {
        let cutoff = crate::dosing::ss_reset_cutoff(self.doses, t);
        if self.live != Some((reset_floor, cutoff)) {
            self.restart((reset_floor, cutoff));
        }
        let n = self.reached(t);
        while self.states.len() < n {
            let i = self.states.len();
            T::chunk_mark();
            let mut next = State { depot: None, modes: None, rate: None };
            if let Some(prev) = self.states.last() {
                let dt = T::from_f64(self.events[i].when - self.events[i - 1].when);
                next.depot = self.depot_after(prev, dt);
                next.rate = prev.rate;
                for m in 0..self.disposition.modes.len() {
                    if let Some(y) = self.mode_after(prev, m, dt) {
                        next.modes.get_or_insert([T::from_f64(0.0); 3])[m] = y;
                    }
                }
            }
            self.apply(i, &mut next);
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

    /// What every compartment reads under a degenerate disposition.
    pub fn fixed(&self, r: &Reading<T>) -> Option<T> {
        let dosed = r.state.is_some() || !r.tails.is_empty();
        self.disposition.fixed.map(|c| if dosed { c } else { T::from_f64(0.0) })
    }

    /// The amount of every mode.
    pub fn amounts(&self, r: &Reading<T>) -> [Option<T>; 3] {
        let mut amounts = [None; 3];
        for (m, amount) in amounts.iter_mut().enumerate().take(self.disposition.modes.len()) {
            let mut y = r.state.as_ref().and_then(|(s, tau)| self.mode_after(s, m, *tau));
            for &(k, tau) in &r.tails {
                if let Some(x) = self.train(k, self.disposition.modes[m].1, tau) {
                    y = plus(y, x);
                }
            }
            *amount = y;
        }
        amounts
    }

    /// The depot's amount.
    pub fn depot(&self, r: &Reading<T>) -> T {
        let mut depot = r.state.as_ref().and_then(|(s, tau)| self.depot_after(s, *tau));
        for &(k, tau) in &r.tails {
            let d = &self.doses[k];
            if let Some(ka) = self.ka_of(k).filter(|ka| !ka.br_cmp_c(BranchCmp::Le, 0.0)) {
                let amt = self.inputs[k].f * T::from_f64(d.amt);
                depot = plus(depot, amt * (-(ka * tau)).exp() * ss_factor(ka, d.ii));
            }
        }
        depot.unwrap_or_else(|| T::from_f64(0.0))
    }

    /// `Σ c·y(λ)/V`: the central concentration of `amounts`.
    pub fn central(&self, amounts: &[Option<T>; 3]) -> T {
        let sum =
            amounts.iter().zip(&self.disposition.modes).fold(None, |sum, (y, &(c, _))| match y {
                Some(y) => plus(sum, c * *y),
                None => sum,
            });
        sum.map_or(T::from_f64(0.0), |s| s / self.disposition.v)
    }

    /// The central concentration at `t` in the segment from `reset_floor`.
    pub fn concentration(&mut self, t: f64, reset_floor: f64) -> T {
        let r = self.seek(t, reset_floor);
        self.fixed(&r).unwrap_or_else(|| {
            T::chunk_mark();
            self.central(&self.amounts(&r))
        })
    }

    /// Mode `λ`'s amount from dose `k`'s steady-state train, `t` after its newest pulse.
    fn train(&self, k: usize, lam: T, t: T) -> Option<T> {
        let (d, inp) = (&self.doses[k], &self.inputs[k]);
        if self.infuses(k) {
            let rate = inp.f * T::from_f64(inp.rate);
            return Some(mode_infusion_ss(lam, rate, inp.duration, d.ii, t));
        }
        let amt = inp.f * T::from_f64(d.amt);
        match self.ka_of(k) {
            Some(ka) if ka.br_cmp_c(BranchCmp::Le, 0.0) => None,
            Some(ka) => Some(ka * amt * bateman_ss(lam, ka, t, d.ii)),
            None => Some(amt * (-(lam * t)).exp() * ss_factor(lam, d.ii)),
        }
    }
}
