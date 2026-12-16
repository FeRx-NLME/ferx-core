//! Counts of ODE sensitivity lanes and what a per-state reachability analysis would remove
//! (#3638), printed under `FERX_PROFILE=1` by [`report`]. Measurement only: nothing here
//! changes a plan, a kernel or a result.
//!
//! The recorded ODE plan carries every state of a segment on the same lanes: the η directions
//! live anywhere in the segment's inputs (`DirMask`), for every state. The sensitivity of a
//! state in a direction vanishes identically when no path through the state Jacobian's
//! structurally nonzero entries leads to that state from the states whose right-hand side or
//! initial value depends on that direction; and the adjoint of a state vanishes when no
//! observed state can be reached from it. The analysis here follows both over the recording:
//! each loop call's outputs get the directions their *state* can carry, which the next call
//! then reads as its initial state's directions, where the production masks
//! (`direction_masks`) give every output the union of all the call's inputs.
use super::{def, direction_masks, uses, CallKind, DirMask, Flat};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::Mutex;

/// Whether the diagnostic is on (`FERX_PROFILE=1`).
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if FORCE.with(|f| f.get()) {
        return true;
    }
    static E: AtomicU8 = AtomicU8::new(0);
    match E.load(Relaxed) {
        0 => {
            let on = std::env::var("FERX_PROFILE").map(|v| v == "1").unwrap_or(false);
            E.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
        v => v == 2,
    }
}

#[cfg(test)]
thread_local! {
    /// A test that reads the counts turns them on for its own thread.
    pub(super) static FORCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Per output of a body its structural dependence on the body's inputs `ins`, as a bitset: an
/// instruction reads its operands, so a value depends on whatever its operands do. Branch-free:
/// a recorded body selects with `Select` and `Gate`, whose condition counts as an operand.
pub(super) fn out_deps(body: &[Flat], ins: &[u32], outs: &[u32]) -> Box<[Box<[u64]>]> {
    let words = ins.len().div_ceil(64).max(1);
    let mut dep: HashMap<u32, Vec<u64>> = HashMap::new();
    for (i, &r) in ins.iter().enumerate() {
        let mut v = vec![0u64; words];
        v[i / 64] |= 1 << (i % 64);
        dep.insert(r, v);
    }
    for f in body {
        let Some(d) = def(f) else { continue };
        let mut v = vec![0u64; words];
        for u in uses(f).into_iter().flatten() {
            if let Some(x) = dep.get(&u) {
                for (a, b) in v.iter_mut().zip(x) {
                    *a |= b;
                }
            }
        }
        dep.insert(d, v);
    }
    outs.iter()
        .map(|o| dep.get(o).cloned().unwrap_or_else(|| vec![0; words]).into_boxed_slice())
        .collect()
}

/// What the analysis found over the plans recorded so far.
#[derive(Default, Clone)]
pub(super) struct Plans {
    /// ODE loop calls, and the states they carry (sum, largest).
    pub(super) calls: u64,
    pub(super) states: u64,
    pub(super) max_states: usize,
    /// η directions of the layout (largest).
    pub(super) q: usize,
    /// Structurally nonzero Jacobian entries, and the entries a dense one has.
    pub(super) nnz: u64,
    pub(super) dense_entries: u64,
    /// First-order (state, direction) lanes: dense as the plan carries them, and after
    /// reachability. The same for the second-order payload's (state, direction pair) lanes.
    pub(super) dense1: u64,
    pub(super) reach1: u64,
    pub(super) dense2: u64,
    pub(super) reach2: u64,
    /// States, and those with a path to an observed (used) state.
    pub(super) adj_states: u64,
    pub(super) adj_needed: u64,
}

/// What the logged runs took.
#[derive(Default)]
struct Runs {
    n: u64,
    steps: Vec<u32>,
    bytes: u64,
    max_bytes: usize,
    l: usize,
}

static PLANS: Mutex<Option<Plans>> = Mutex::new(None);
static RUNS: Mutex<Option<Runs>> = Mutex::new(None);

/// Cap on the per-run step counts kept for the median.
const MAX_RUNS_KEPT: usize = 1 << 20;

/// A logged run took `steps` accepted steps at `l` lanes and left a log of `bytes`.
pub(super) fn note_run(l: usize, steps: usize, bytes: usize) {
    let mut g = RUNS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let r = g.get_or_insert_with(Runs::default);
    r.n += 1;
    r.bytes += bytes as u64;
    r.max_bytes = r.max_bytes.max(bytes);
    r.l = r.l.max(l);
    if r.steps.len() < MAX_RUNS_KEPT {
        r.steps.push(steps as u32);
    }
}

fn dirs_of(m: &DirMask, d: &DirMask, q: usize) -> usize {
    (0..q).filter(|&k| m.has(k) && d.has(k)).count()
}

/// One call's lanes: `(dense, reach)` first-order and second-order, and the adjoint's.
struct CallCounts {
    n: usize,
    nnz: usize,
    dense1: usize,
    reach1: usize,
    dense2: usize,
    reach2: usize,
    needed: usize,
    out: Vec<DirMask>,
}

/// The call's lane counts, given its arguments' masks (`args`, the production ones, for the
/// plan's dense set, and `ideal` for the sources), and which states' outputs are used.
fn call_counts(
    spec: &super::LoopSpec, real: &[DirMask], ideal: &[DirMask], used: &[bool], q: usize,
) -> Option<CallCounts> {
    let n = spec.n_state();
    let (adj, caps) = spec.rhs_structure()?;
    let all = ideal.iter().fold(DirMask::NONE, |a, m| a | m);
    // The directions the plan keeps lanes for in this call.
    let dense = real.iter().fold(DirMask::NONE, |a, m| a | m);
    // Sources: a state's initial value and what its right-hand side reads.
    let mut out: Vec<DirMask> = (0..n)
        .map(|i| {
            let mut s = ideal[i].clone();
            for &c in &caps[i] {
                s |= &ideal[n + c];
            }
            for c in spec.span_captures() {
                s |= &ideal[n + c];
            }
            if spec.has_switches() {
                s |= &all;
            }
            s
        })
        .collect();
    // Reach: along the Jacobian's nonzero entries, `d u_i/dt` reading `u_j`.
    loop {
        let mut changed = false;
        for i in 0..n {
            for &j in &adj[i] {
                if j != i {
                    let m = out[i].clone() | &out[j];
                    if m != out[i] {
                        out[i] = m;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    let d = (0..q).filter(|&k| dense.has(k)).count();
    let pairs = |x: usize| x * (x + 1) / 2;
    let (mut reach1, mut reach2) = (0, 0);
    for m in &out {
        let live = dirs_of(m, &dense, q);
        reach1 += live;
        reach2 += pairs(d) - pairs(d - live);
    }
    // The adjoint: a state matters when some used state is reachable from it.
    let mut need = used.to_vec();
    loop {
        let mut changed = false;
        for i in 0..n {
            if need[i] {
                for &j in &adj[i] {
                    if !need[j] {
                        need[j] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    Some(CallCounts {
        n,
        nnz: adj.iter().map(Vec::len).sum(),
        dense1: n * d,
        reach1,
        dense2: n * pairs(d),
        reach2,
        needed: need.iter().filter(|&&x| x).count(),
        out,
    })
}

/// Count the lanes of `code`'s ODE calls and add them to the totals ([`counts`]).
pub(super) fn analyse(
    code: &[Flat], n_regs: usize, eta_regs: &[(u32, usize)], loops: &[CallKind], outs: &[u32],
    q: usize,
) {
    let totals = counts(code, n_regs, eta_regs, loops, outs, q);
    if totals.calls == 0 {
        return;
    }
    let mut g = PLANS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let p = g.get_or_insert_with(Plans::default);
    p.calls += totals.calls;
    p.states += totals.states;
    p.max_states = p.max_states.max(totals.max_states);
    p.q = p.q.max(q);
    p.nnz += totals.nnz;
    p.dense_entries += totals.dense_entries;
    p.dense1 += totals.dense1;
    p.reach1 += totals.reach1;
    p.dense2 += totals.dense2;
    p.reach2 += totals.reach2;
    p.adj_states += totals.adj_states;
    p.adj_needed += totals.adj_needed;
}

/// The lanes of `code`'s ODE calls. `q` is the layout's η directions and `outs` the
/// recording's outputs.
pub(super) fn counts(
    code: &[Flat], n_regs: usize, eta_regs: &[(u32, usize)], loops: &[CallKind], outs: &[u32],
    q: usize,
) -> Plans {
    let real = direction_masks(code, n_regs, eta_regs, false);
    let mut used = vec![false; n_regs];
    for f in code {
        for u in uses(f).into_iter().flatten() {
            used[u as usize] = true;
        }
    }
    for &o in outs {
        used[o as usize] = true;
    }
    let mut m = vec![DirMask::NONE; n_regs];
    for &(r, k) in eta_regs {
        m[r as usize] = DirMask::eta(k);
    }
    let mut totals = Plans { q, ..Plans::default() };
    let (mut args, mut acc): (Vec<u32>, DirMask) = (Vec::new(), DirMask::NONE);
    let mut call: Option<Option<CallCounts>> = None;
    for (at, f) in code.iter().enumerate() {
        match *f {
            Flat::LoopArg { a } => {
                args.push(a);
                acc |= &m[a as usize];
            }
            Flat::Loop { id } => {
                call = None;
                if let Some(CallKind::Ode(spec)) = loops.get(id as usize) {
                    let n = spec.n_state();
                    // Which states' outputs a later instruction reads.
                    let mut used_out = vec![false; n];
                    for g in &code[at + 1..] {
                        if let Flat::LoopOut { d, k } = *g {
                            if used[d as usize] {
                                used_out[k as usize % n] = true;
                            }
                        } else {
                            break;
                        }
                    }
                    let r: Vec<DirMask> = args.iter().map(|&a| real[a as usize].clone()).collect();
                    let i: Vec<DirMask> = args.iter().map(|&a| m[a as usize].clone()).collect();
                    if r.len() == spec.n_in() {
                        call = Some(call_counts(spec, &r, &i, &used_out, q));
                    }
                    if let Some(Some(c)) = &call {
                        totals.calls += 1;
                        totals.states += c.n as u64;
                        totals.max_states = totals.max_states.max(c.n);
                        totals.nnz += c.nnz as u64;
                        totals.dense_entries += (c.n * c.n) as u64;
                        totals.dense1 += c.dense1 as u64;
                        totals.reach1 += c.reach1 as u64;
                        totals.dense2 += c.dense2 as u64;
                        totals.reach2 += c.reach2 as u64;
                        totals.adj_states += c.n as u64;
                        totals.adj_needed += c.needed as u64;
                    }
                }
                args.clear();
                acc = DirMask::NONE;
                continue;
            }
            Flat::LoopOut { d, k } => {
                m[d as usize] = match &call {
                    Some(Some(c)) => c.out[k as usize % c.n].clone(),
                    _ => acc.clone(),
                };
                continue;
            }
            Flat::LoadState { .. } => continue,
            Flat::LoadParam { .. } => {
                if let Some(d) = def(f) {
                    m[d as usize] = DirMask::FREE;
                }
                continue;
            }
            Flat::LoadSeed { .. }
            | Flat::LoadK { .. }
            | Flat::Cmp { .. }
            | Flat::And { .. }
            | Flat::Or { .. }
            | Flat::Not { .. }
            | Flat::Present { .. }
            | Flat::HostOut { .. } => {
                if let Some(d) = def(f) {
                    m[d as usize] = DirMask::NONE;
                }
                continue;
            }
            _ => {}
        }
        if let Some(d) = def(f) {
            let v = uses(f).iter().flatten().fold(DirMask::NONE, |a, &u| a | &m[u as usize]);
            m[d as usize] = v;
        }
    }
    totals
}

fn pct(a: u64, b: u64) -> f64 {
    if b == 0 {
        0.0
    } else {
        100.0 * a as f64 / b as f64
    }
}

/// The report's lines for the plans and runs counted.
fn lines(p: &Plans, r: Option<&Runs>) -> Vec<String> {
    let mut out = vec![
        format!(
            "[profile] ode plan: {} calls, {:.1} states/call (max {}), {} eta axes, Jacobian density {:.0}%",
            p.calls,
            p.states as f64 / p.calls as f64,
            p.max_states,
            p.q,
            pct(p.nnz, p.dense_entries)
        ),
        format!(
            "[profile] ode lanes removable by reachability: first order {} of {} ({:.1}%), second order {} of {} ({:.1}%); adjoint states unreachable from an observed state {} of {} ({:.1}%)",
            p.dense1 - p.reach1,
            p.dense1,
            pct(p.dense1 - p.reach1, p.dense1),
            p.dense2 - p.reach2,
            p.dense2,
            pct(p.dense2 - p.reach2, p.dense2),
            p.adj_states - p.adj_needed,
            p.adj_states,
            pct(p.adj_states - p.adj_needed, p.adj_states)
        ),
    ];
    let Some(r) = r else { return out };
    let mut s = r.steps.clone();
    s.sort_unstable();
    let med = s.get(s.len() / 2).copied().unwrap_or(0);
    // The share of a state's lanes the analysis removes: the value lane stays.
    let per = |a: u64, b: u64| (a - b) as f64 / p.states as f64;
    let (r1, r2) = (per(p.dense1, p.reach1), per(p.dense2, p.reach2));
    // A layout wider than the value and first-order lanes carries the second-order payload.
    let second = r.l > 1 + p.q;
    let share = if r.l == 0 { 0.0 } else { (r1 + if second { r2 } else { 0.0 }) / r.l as f64 };
    out.push(format!(
        "[profile] ode runs: {} logged, {} lanes/state, steps median {} max {}, log bytes mean {:.0} max {}, estimated removable {:.1}% ({:.0} bytes/run)",
        r.n,
        r.l,
        med,
        s.last().copied().unwrap_or(0),
        r.bytes as f64 / r.n as f64,
        r.max_bytes,
        100.0 * share,
        share * r.bytes as f64 / r.n as f64
    ));
    out
}

/// Print the counts (no-op unless `FERX_PROFILE=1`, or when no ODE plan was recorded).
pub fn report() {
    if !enabled() {
        return;
    }
    let plans = PLANS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(p) = plans.as_ref() else { return };
    let runs = RUNS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    for l in lines(p, runs.as_ref()) {
        eprintln!("{l}");
    }
}

#[cfg(test)]
mod tests {
    use super::super::{begin, end, PkNum, RecHooks, Recording, Tr};
    use super::*;
    use crate::ode::solver::{OdeAutoSwitchState, OdeSolverOptions};

    /// A feed-forward chain `u0 -> u1 -> u2`: η0 moves only the first state's initial value, η1
    /// only the last state's elimination rate. The recording's outputs are the states `used`
    /// at the span's end.
    fn chain(used: &[usize]) -> Recording {
        chain_with(used, false, false)
    }

    /// [`chain`], with the last rate a model parameter `theta` instead of η1's, and the outputs
    /// scaled after the call `post` (so the call's outputs are followed by another instruction).
    fn chain_with(used: &[usize], theta: bool, post: bool) -> Recording {
        FORCE.with(|f| f.set(true));
        let _rec = begin();
        let (e0, e1) = (Tr::eta(0, 0.1), Tr::eta(1, 0.1));
        let k = |c: f64| Tr::from_f64(c);
        let p = [if theta { Tr::theta(0, 0.5) } else { k(0.5) * e1.exp() }];
        let u0 = [k(1.0) + k(0.2) * e0, k(0.0), k(0.0)];
        let rhs = |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| {
            du[0] = -(k(0.5) * u[0]);
            du[1] = k(0.5) * u[0] - k(0.5) * u[1];
            du[2] = k(0.5) * u[1] - p[0] * u[2];
        };
        let opts = OdeSolverOptions { reltol: 1e-3, abstol: 1e-5, ..Default::default() };
        let mut auto = OdeAutoSwitchState::default();
        let (hard, _) = Tr::ode_segment(&rhs, &u0, (0.0, 4.0), &p, &[4.0], &[], &opts, &mut auto)
            .expect("records as a loop call");
        let y: Vec<u32> = used
            .iter()
            .map(|&i| if post { (hard[0].u[i] * k(2.0)).reg() } else { hard[0].u[i].reg() })
            .collect();
        end(Some(y)).expect("records")
    }

    fn count(rec: &Recording) -> Plans {
        counts(&rec.code, rec.n_regs as usize, &rec.eta_regs, &rec.loops, &rec.outs, 2)
    }

    /// A direction reaches the states downstream of where it enters and no other: η0 (the first
    /// state's initial value) all three, η1 (the last state's rate) only the last. Of the 3 × 2
    /// first-order lanes 2 vanish, and of the 3 × 3 second-order ones 2.
    #[test]
    fn a_feed_forward_chain_loses_the_lanes_no_path_reaches() {
        let p = count(&chain(&[0, 1, 2]));
        assert_eq!((p.calls, p.states, p.q), (1, 3, 2));
        assert_eq!((p.dense1, p.reach1), (6, 4));
        assert_eq!((p.dense2, p.reach2), (9, 7));
        // `du0` reads `u0`, `du1` reads `u0 u1`, `du2` reads `u1 u2`.
        assert_eq!((p.nnz, p.dense_entries), (5, 9));
        assert_eq!((p.adj_states, p.adj_needed), (3, 3));
    }

    /// An adjoint vanishes for a state from which no used state can be reached: observing the
    /// middle state leaves the last one out.
    #[test]
    fn a_state_that_cannot_reach_an_observed_state_has_no_adjoint() {
        let p = count(&chain(&[1]));
        assert_eq!((p.adj_states, p.adj_needed), (3, 2));
        // The sensitivities do not depend on what is observed.
        assert_eq!((p.dense1, p.reach1), (6, 4));
    }

    #[test]
    fn out_deps_follow_operands() {
        // out0 = in0 * in1, out1 = in2 + 1, out2 = in1, out3 = a register no input reaches.
        let body = [Flat::Mul { d: 10, a: 0, b: 1 }, Flat::AddK { d: 11, a: 2, c: 1.0 }];
        let d = out_deps(&body, &[0, 1, 2], &[10, 11, 1, 99]);
        assert_eq!(d[0][0], 0b011);
        assert_eq!(d[1][0], 0b100);
        assert_eq!(d[2][0], 0b010);
        assert_eq!(d[3][0], 0);
    }

    #[test]
    fn the_report_states_what_was_counted() {
        let rec = chain(&[0, 1, 2]);
        let p = count(&rec);
        FORCE.with(|f| f.set(true));
        note_run(4, 9, 1000);
        note_run(4, 3, 3000);
        let r = Runs { n: 2, steps: vec![9, 3], bytes: 4000, max_bytes: 3000, l: 4 };
        let l = lines(&p, Some(&r));
        assert_eq!(l.len(), 3);
        assert!(l[0].contains("1 calls, 3.0 states/call (max 3), 2 eta axes"), "{}", l[0]);
        assert!(l[0].contains("Jacobian density 56%"), "{}", l[0]);
        assert!(l[1].contains("first order 2 of 6 (33.3%)"), "{}", l[1]);
        assert!(l[1].contains("second order 2 of 9 (22.2%)"), "{}", l[1]);
        // Steps sorted [3, 9]: the median is the upper middle, the maximum 9. A layout of 4 lanes
        // beside 2 directions has the second-order payload: (2/3 + 2/3) of 4 lanes go.
        assert!(l[2].contains("2 logged, 4 lanes/state, steps median 9 max 9"), "{}", l[2]);
        assert!(l[2].contains("log bytes mean 2000 max 3000"), "{}", l[2]);
        assert!(l[2].contains("estimated removable 33.3%"), "{}", l[2]);
        assert_eq!(lines(&p, None).len(), 2);
        let g = RUNS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let kept = g.as_ref().expect("runs were noted");
        assert!(kept.steps.contains(&9) && kept.steps.contains(&3) && kept.l >= 4);
    }

    /// A parameter feeding a rate carries no η direction, so only η0 (the first state's initial
    /// value) has lanes, all of them reachable; scaling the outputs after the call changes no
    /// count.
    #[test]
    fn a_parameter_rate_and_trailing_instructions_leave_the_counts() {
        let p = count(&chain_with(&[0, 1, 2], true, true));
        assert_eq!((p.calls, p.states), (1, 3));
        assert_eq!((p.dense1, p.reach1), (3, 3));
        assert_eq!((p.dense2, p.reach2), (3, 3));
        assert_eq!((p.adj_states, p.adj_needed), (3, 3));
        // Only the middle state observed, through a trailing scale: the last has no adjoint.
        let p = count(&chain_with(&[1], true, true));
        assert_eq!((p.adj_states, p.adj_needed), (3, 2));
    }

    /// No recorded call, no counts: a body without an ODE call adds nothing.
    #[test]
    fn a_recording_without_a_call_counts_nothing() {
        let p = counts(&[], 0, &[], &[], &[], 3);
        assert_eq!((p.calls, p.states, p.q, p.dense1, p.adj_states), (0, 0, 3, 0, 0));
    }

    /// Degenerate shares: nothing counted is 0%, not a division by zero.
    #[test]
    fn a_share_of_nothing_is_zero() {
        assert_eq!(pct(0, 0), 0.0);
        assert_eq!(pct(1, 4), 25.0);
        let r = Runs::default();
        let l = lines(&Plans { calls: 1, states: 1, max_states: 1, ..Plans::default() }, Some(&r));
        assert!(l[2].contains("0 logged, 0 lanes/state"), "{}", l[2]);
        assert!(l[2].contains("estimated removable 0.0%"), "{}", l[2]);
    }

    /// Planning an ODE recording adds its call to the totals, running the plan logs a run, and
    /// the report (through the profile hook the CLI calls) prints them without panicking. Other
    /// tests add to the same totals, so each is checked to have grown.
    #[test]
    fn planning_and_running_a_recording_feeds_the_totals() {
        let calls = || PLANS.lock().unwrap().as_ref().map_or(0, |p| p.calls);
        let runs = || RUNS.lock().unwrap().as_ref().map_or(0, |r| r.n);
        let rec = chain(&[0, 1, 2]);
        let (c0, r0) = (calls(), runs());
        let l1 = super::super::Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
        let plan = rec.plan(l1, 2, 0).expect("plans");
        assert!(calls() > c0, "planning counts the call");
        let l = l1.lanes();
        let mut u = vec![0.0; 2 * l];
        for k in 0..2 {
            u[k * l] = 0.1;
            u[k * l + 1 + k] = 1.0;
        }
        plan.forward_kept(l1, &u, &[]).expect("runs");
        assert!(runs() > r0, "a logged run is noted");
        let steps = RUNS.lock().unwrap().as_ref().map(|r| r.steps.clone()).unwrap();
        assert!(steps.iter().any(|&s| s > 0), "the run took steps");
        report();
        crate::pk::event_driven::profile_report();
    }
}
