//! Which η directions can reach each state of a recorded ODE segment (#3638): `out_deps`, the
//! structure the segment's kernels are pruned by (`ode_loop::StateLanes`), and, under
//! `FERX_PROFILE=1`, counts of the sensitivity lanes that removes ([`report`]). The counting
//! changes no plan, kernel or result.
//!
//! The sensitivity of a
//! state in a direction vanishes identically when no path through the state Jacobian's
//! structurally nonzero entries leads to that state from the states whose right-hand side or
//! initial value depends on that direction; and the adjoint of a state vanishes when no
//! output of the recording can be reached from it. The counts here follow both over the
//! recording: each loop call's outputs get the directions their *state* can carry, which the
//! next call then reads as its initial state's directions; and a backward
//! pass carries what the recording's outputs need through every call to the ones before it.
//!
//! Each distinct recording structure is counted once, however often and at whatever layouts it
//! is planned, and [`report`] clears the totals, so a report covers the plans and runs since
//! the previous one. Turning the diagnostic on adds work (the right-hand sides' structure at
//! record time, a lock per logged run), so profiled timings are not comparable with unprofiled
//! ones.
use super::ode_loop::RhsStructure;
use super::{def, direction_masks, uses, CallKind, DirMask, Flat, Layout, LoopSpec};
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};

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
    /// A test that compares the pruned kernels with the unpruned ones turns pruning off for its
    /// own thread.
    pub(super) static NO_PRUNE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether segments are built with per-state lane masks (`StateLanes::reach`): always, but for a
/// test that compares them with the unpruned kernels.
pub(super) fn pruning() -> bool {
    #[cfg(test)]
    return !NO_PRUNE.with(|f| f.get());
    #[cfg(not(test))]
    true
}

/// Per output of a body its structural dependence on the body's inputs `ins`, as a bitset: an
/// instruction reads its operands, so a value depends on whatever its operands do (a flag, the
/// result of a comparison, depends on none). Branch-free:
/// a recorded body selects with `Select` and `Gate`, whose condition is a flag (it adds no
/// dependence; the selected arms do). A body's registers are single-assignment (each instruction defines a fresh one, and the inputs
/// are defined outside it), so no instruction overwrites an input's entry.
pub(super) fn out_deps(body: &[Flat], ins: &[u32], outs: &[u32]) -> Box<[Box<[u64]>]> {
    let words = ins.len().div_ceil(64).max(1);
    // A row per input, then one per instruction. The body's own registers are a dense range.
    let mut dep = vec![0u64; (ins.len() + body.len()) * words];
    for i in 0..ins.len() {
        dep[i * words + i / 64] |= 1 << (i % 64);
    }
    let given: HashMap<u32, usize, super::FxBuild> =
        ins.iter().enumerate().map(|(i, &r)| (r, i)).collect();
    let defs = || body.iter().filter_map(def);
    let first = defs().min().unwrap_or(0);
    let mut made = vec![usize::MAX; defs().max().map_or(0, |d| (d - first) as usize + 1)];
    let row = |made: &[usize], r: u32| {
        let own = r.checked_sub(first).and_then(|k| made.get(k as usize)).copied();
        own.filter(|&k| k != usize::MAX).or_else(|| given.get(&r).copied())
    };
    for (at, f) in (ins.len()..).zip(body) {
        let Some(d) = def(f) else { continue };
        // A comparison, a logical value, a host result or a stopped gradient has no derivative: a
        // step's accept test, which reads every state's error, does not couple them.
        let flag = matches!(
            f,
            Flat::Cmp { .. }
                | Flat::And { .. }
                | Flat::Or { .. }
                | Flat::Not { .. }
                | Flat::Present { .. }
                | Flat::HostOut { .. }
                // A value without its derivatives, as the recorded tangent has them.
                | Flat::Unary {
                    op: super::Unary::StopGrad
                        | super::Unary::Floor
                        | super::Unary::Ceil
                        | super::Unary::Round,
                    ..
                }
        );
        let (above, own) = dep.split_at_mut(at * words);
        for x in uses(f).into_iter().flatten().filter(|_| !flag).filter_map(|u| row(&made, u)) {
            for (a, b) in own.iter_mut().zip(&above[x * words..(x + 1) * words]) {
                *a |= b;
            }
        }
        made[(d - first) as usize] = at;
    }
    let of = |x: usize| &dep[x * words..(x + 1) * words];
    outs.iter()
        .map(|&o| row(&made, o).map_or_else(|| vec![0; words].into(), |x| of(x).into()))
        .collect()
}

/// What the analysis found over the plans recorded so far.
#[derive(Default, Clone)]
pub(super) struct Plans {
    /// ODE loop calls, and the states they carry (sum, largest).
    pub(super) calls: u64,
    pub(super) states: u64,
    pub(super) max_states: usize,
    /// ODE loop calls left out: their arguments do not match the call's inputs, or the
    /// right-hand side's structure was not recorded.
    pub(super) skipped: u64,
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
    /// States, and those with a path to an output of the recording.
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
    /// Lanes per state (largest).
    l: usize,
    /// Per layout the bytes of the logs' saved lanes, the part of a log that grows with the
    /// lanes per state.
    lane_bytes: HashMap<Layout, u64>,
}

static PLANS: Mutex<Option<Plans>> = Mutex::new(None);
static RUNS: Mutex<Option<Runs>> = Mutex::new(None);
/// The recording structures counted so far ([`structure_key`]).
static SEEN: Mutex<Option<HashSet<u64>>> = Mutex::new(None);

/// Cap on the per-run step counts kept for the median.
const MAX_RUNS_KEPT: usize = 1 << 20;

/// A run at `layout` took `steps` accepted steps at `l` lanes per state, and left a log of
/// `bytes`, `lane_bytes` of them saved lanes.
pub(super) fn note_run(layout: Layout, l: usize, steps: usize, lane_bytes: usize, bytes: usize) {
    let mut g = RUNS.lock().unwrap_or_else(PoisonError::into_inner);
    let r = g.get_or_insert_with(Runs::default);
    r.n += 1;
    r.bytes += bytes as u64;
    r.max_bytes = r.max_bytes.max(bytes);
    r.l = r.l.max(l);
    *r.lane_bytes.entry(layout).or_default() += lane_bytes as u64;
    if r.steps.len() < MAX_RUNS_KEPT {
        r.steps.push(steps as u32);
    }
}

fn dirs_of(m: &DirMask, d: &DirMask, q: usize) -> usize {
    (0..q).filter(|&k| m.has(k) && d.has(k)).count()
}

/// One call's lanes: `(dense, reach)` first-order and second-order.
struct CallCounts {
    n: usize,
    nnz: usize,
    dense1: usize,
    reach1: usize,
    dense2: usize,
    reach2: usize,
    out: Vec<DirMask>,
}

/// The call's right-hand side structure, when the call can be counted: its `n_args`
/// arguments are its `n` initial states followed by its captures, as the run reads them.
fn structure(spec: &LoopSpec, n_args: usize) -> Option<RhsStructure> {
    (n_args == spec.n_in()).then(|| spec.rhs_structure()).flatten()
}

/// The call's lane counts, given its arguments' masks (`real`, the production ones, for the
/// plan's dense set, and `ideal` for the sources).
fn call_counts(
    spec: &LoopSpec, (adj, caps): &RhsStructure, real: &[DirMask], ideal: &[DirMask], q: usize,
) -> CallCounts {
    let n = spec.n_state();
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
        // `∂²u_i/∂η_a∂η_b` vanishes unless both directions reach `u_i`: a state that does not
        // depend on `η_b` has a zero derivative in it at every `η`, and so in every `η_a` too.
        reach2 += pairs(live);
    }
    CallCounts {
        n,
        nnz: adj.iter().map(Vec::len).sum(),
        dense1: n * d,
        reach1,
        dense2: n * pairs(d),
        reach2,
        out,
    }
}

/// The states `used` and every state some used one can be reached from (`d u_i/dt` reading
/// `u_j` carries `u_i`'s adjoint to `u_j`).
fn needed_states(adj: &[Vec<usize>], used: Vec<bool>) -> Vec<bool> {
    let mut need = used;
    loop {
        let mut changed = false;
        for i in 0..adj.len() {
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
    need
}

/// Per loop call, as the position of its `Loop` instruction, its arguments' registers (the
/// `LoopArg`s since the previous call, as [`counts`] reads them) and its outputs' (`LoopOut`).
type CallSites = Vec<(usize, Vec<u32>, Vec<(u32, u32)>)>;

fn call_sites(code: &[Flat]) -> CallSites {
    let mut sites = Vec::new();
    let mut args = Vec::new();
    for (at, f) in code.iter().enumerate() {
        match *f {
            Flat::LoopArg { a } => args.push(a),
            Flat::Loop { .. } => {
                let outs = code[at + 1..]
                    .iter()
                    .map_while(|g| match *g {
                        Flat::LoopOut { d, k } => Some((d, k)),
                        _ => None,
                    })
                    .collect();
                sites.push((at, std::mem::take(&mut args), outs));
            }
            _ => {}
        }
    }
    sites
}

/// Per counted loop call (by the position of its `Loop` instruction) which of its states
/// have an adjoint that can be nonzero: a backward pass from the recording's outputs through
/// every instruction and call, so a state whose value no later call or output can reach has
/// none on any segment, not only the last.
fn adjoint_needed(
    code: &[Flat], n_regs: usize, loops: &[CallKind], outs: &[u32], sites: &CallSites,
) -> HashMap<usize, Vec<bool>> {
    let mut need = vec![false; n_regs];
    for &o in outs {
        need[o as usize] = true;
    }
    let mut found = HashMap::new();
    let mut site = sites.len();
    for at in (0..code.len()).rev() {
        match code[at] {
            Flat::Loop { id } => {
                site -= 1;
                let (_, args, louts) = &sites[site];
                let any = louts.iter().any(|&(d, _)| need[d as usize]);
                let ode = match loops.get(id as usize) {
                    Some(CallKind::Ode(spec)) => structure(spec, args.len()).map(|s| (spec, s)),
                    _ => None,
                };
                let Some((spec, (adj, caps))) = ode else {
                    // Not followed: every argument may matter.
                    for &a in args.iter().filter(|_| any) {
                        need[a as usize] = true;
                    }
                    continue;
                };
                let n = spec.n_state();
                let mut used = vec![false; n];
                for &(d, k) in louts {
                    used[k as usize % n] |= need[d as usize];
                }
                let mut st = needed_states(&adj, used);
                // A jump may couple any states and read what only the switch does: it is not
                // followed, so every argument may matter.
                if spec.has_switches() && any {
                    st = vec![true; n];
                    args.iter().for_each(|&a| need[a as usize] = true);
                }
                let mut mark = |a: usize| need[args[a] as usize] = true;
                for i in (0..n).filter(|&i| st[i]) {
                    mark(i);
                    caps[i].iter().for_each(|&c| mark(n + c));
                }
                if st.contains(&true) {
                    spec.span_captures().for_each(|c| mark(n + c));
                }
                found.insert(at, st);
            }
            // A call's arguments and outputs are handled at the call.
            Flat::LoopArg { .. } | Flat::LoopOut { .. } => {}
            // Values with no derivative pass no adjoint on.
            Flat::Cmp { .. }
            | Flat::And { .. }
            | Flat::Or { .. }
            | Flat::Not { .. }
            | Flat::Present { .. }
            | Flat::HostOut { .. } => {}
            ref f => {
                // An instruction without a destination (a host argument, a derivative read)
                // reads what it reads.
                if def(f).is_none_or(|d| need[d as usize]) {
                    for u in uses(f).into_iter().flatten() {
                        need[u as usize] = true;
                    }
                }
            }
        }
    }
    found
}

/// A recording's structure for [`analyse`]'s de-duplication: what [`counts`] reads.
fn structure_key(
    code: &[Flat], n_regs: usize, eta_regs: &[(u32, usize)], loops: &[CallKind], outs: &[u32],
    q: usize,
) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (code, n_regs, eta_regs, outs, q).hash(&mut h);
    for c in loops {
        match c {
            CallKind::Ode(s) => {
                let span: Vec<usize> = s.span_captures().collect();
                (s.n_in(), s.rhs_structure(), s.has_switches(), span).hash(&mut h);
            }
            _ => u8::MAX.hash(&mut h),
        }
    }
    h.finish()
}

/// The states from which no output of the recording is reached on any of its integrated
/// segments: what nothing the plan returns depends on, so no derivative of theirs is used (an
/// AUC kept for the output table). One set for the recording, so its segments share kernels.
/// Empty where every state is read, or the segments have not the same states.
pub(super) fn unread(code: &[Flat], n_regs: usize, loops: &[CallKind], outs: &[u32]) -> Vec<bool> {
    if !loops.iter().any(|l| matches!(l, CallKind::Ode(_))) {
        return Vec::new();
    }
    let sites = call_sites(code);
    let needed = adjoint_needed(code, n_regs, loops, outs, &sites);
    let ode = |at: usize| matches!(code[at], Flat::Loop { id } if matches!(loops[id as usize], CallKind::Ode(_)));
    let mut read: Option<Vec<bool>> = None;
    for at in sites.iter().map(|s| s.0).filter(|&at| ode(at)) {
        match (needed.get(&at), &mut read) {
            (Some(st), None) => read = Some(st.clone()),
            (Some(st), Some(r)) if st.len() == r.len() => {
                r.iter_mut().zip(st).for_each(|(r, &s)| *r |= s);
            }
            _ => return Vec::new(),
        }
    }
    let unread: Vec<bool> = read.unwrap_or_default().iter().map(|r| !r).collect();
    if unread.contains(&true) {
        unread
    } else {
        Vec::new()
    }
}

/// Count the lanes of `code`'s ODE calls and add them to the totals ([`counts`]), once per
/// distinct recording structure: a structure planned again (at another layout, by another
/// worker, after its template left the cache) adds nothing.
pub(super) fn analyse(
    code: &[Flat], n_regs: usize, eta_regs: &[(u32, usize)], loops: &[CallKind], outs: &[u32],
    q: usize,
) {
    let key = structure_key(code, n_regs, eta_regs, loops, outs, q);
    let fresh = SEEN
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get_or_insert_with(HashSet::new)
        .insert(key);
    if !fresh {
        return;
    }
    let totals = counts(code, n_regs, eta_regs, loops, outs, q);
    if totals.calls + totals.skipped == 0 {
        return;
    }
    let mut g = PLANS.lock().unwrap_or_else(PoisonError::into_inner);
    let p = g.get_or_insert_with(Plans::default);
    p.calls += totals.calls;
    p.states += totals.states;
    p.max_states = p.max_states.max(totals.max_states);
    p.skipped += totals.skipped;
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
    let real = direction_masks(code, n_regs, eta_regs, loops, &[]);
    let sites = call_sites(code);
    let needed = adjoint_needed(code, n_regs, loops, outs, &sites);
    let mut m = vec![DirMask::NONE; n_regs];
    for &(r, k) in eta_regs {
        m[r as usize] = DirMask::eta(k);
    }
    let mut totals = Plans { q, ..Plans::default() };
    let mut acc = DirMask::NONE;
    let mut call: Option<CallCounts> = None;
    let mut site = 0;
    for (at, f) in code.iter().enumerate() {
        match *f {
            Flat::LoopArg { a } => {
                acc |= &m[a as usize];
            }
            Flat::Loop { id } => {
                call = None;
                let args = &sites[site].1;
                site += 1;
                if let Some(CallKind::Ode(spec)) = loops.get(id as usize) {
                    match structure(spec, args.len()) {
                        Some(s) => {
                            let r: Vec<DirMask> =
                                args.iter().map(|&a| real[a as usize].clone()).collect();
                            let i: Vec<DirMask> =
                                args.iter().map(|&a| m[a as usize].clone()).collect();
                            let c = call_counts(spec, &s, &r, &i, q);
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
                            totals.adj_needed +=
                                needed.get(&at).map_or(c.n, |st| st.iter().filter(|&&x| x).count())
                                    as u64;
                            call = Some(c);
                        }
                        None => totals.skipped += 1,
                    }
                }
                acc = DirMask::NONE;
                continue;
            }
            Flat::LoopOut { d, k } => {
                m[d as usize] = match &call {
                    Some(c) => c.out[k as usize % c.n].clone(),
                    None => acc.clone(),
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

/// The share of a state's lanes at `layout` the analysis removes, from the plans' mean
/// per-state counts: the value lane stays; a tangent block repeats the base block's lanes, so
/// the share is the base block's. A contracted second-order payload (`th`, one lane)
/// loses none; a packed one the pairs. Directions beyond the
/// counted η ones (θ) are kept.
fn layout_share(p: &Plans, layout: Layout) -> f64 {
    if p.states == 0 {
        return 0.0;
    }
    let per = |a: u64, b: u64| (a - b) as f64 / p.states as f64;
    let r1 = per(p.dense1, p.reach1);
    let r2 = match (layout.m, layout.th) {
        (0, _) | (_, true) => 0.0,
        _ => per(p.dense2, p.reach2),
    };
    let r1 = if layout.n == 0 { 0.0 } else { r1 };
    (r1 + r2) / layout.base_lanes() as f64
}

/// The report's lines for the plans and runs counted.
fn lines(p: &Plans, r: Option<&Runs>) -> Vec<String> {
    let mut out = vec![
        format!(
            "[profile] ode plan: {} calls, {:.1} states/call (max {}), {} eta axes, Jacobian density {:.0}%{}",
            p.calls,
            p.states as f64 / p.calls.max(1) as f64,
            p.max_states,
            p.q,
            pct(p.nnz, p.dense_entries),
            if p.skipped > 0 { format!(", {} calls not counted", p.skipped) } else { String::new() }
        ),
        format!(
            "[profile] ode lanes removable by reachability: first order {} of {} ({:.1}%), second order {} of {} ({:.1}%); adjoint states unreachable from an output {} of {} ({:.1}%)",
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
    let kept = if (s.len() as u64) < r.n {
        format!(" (of the first {} runs)", s.len())
    } else {
        String::new()
    };
    let lane: u64 = r.lane_bytes.values().sum();
    let removable: f64 = r.lane_bytes.iter().map(|(&l, &b)| layout_share(p, l) * b as f64).sum();
    let n = r.n.max(1) as f64;
    out.push(format!(
        "[profile] ode runs: {} logged, {} lanes/state, steps median {} max {}{}, log bytes mean {:.0} max {}, saved-lane bytes mean {:.0}, estimated removable {:.1}% of them ({:.0} bytes/run)",
        r.n,
        r.l,
        med,
        s.last().copied().unwrap_or(0),
        kept,
        r.bytes as f64 / n,
        r.max_bytes,
        lane as f64 / n,
        if lane == 0 { 0.0 } else { 100.0 * removable / lane as f64 },
        removable / n
    ));
    out
}

/// Print the counts (no-op unless `FERX_PROFILE=1`, or when no ODE plan was recorded), and
/// clear them: the next report covers what is planned and run after this one.
pub fn report() {
    if !enabled() {
        return;
    }
    let plans = PLANS.lock().unwrap_or_else(PoisonError::into_inner).take();
    let runs = RUNS.lock().unwrap_or_else(PoisonError::into_inner).take();
    SEEN.lock().unwrap_or_else(PoisonError::into_inner).take();
    let Some(p) = plans else { return };
    for l in lines(&p, runs.as_ref()) {
        eprintln!("{l}");
    }
}

#[cfg(test)]
mod tests {
    use super::super::{begin, end, rec, PkNum, RecHooks, Recording, Tr};
    use super::*;
    use crate::ode::solver::{OdeAutoSwitchState, OdeSolverOptions};

    /// The tests that read or clear the process-wide totals take turns.
    static TOTALS: Mutex<()> = Mutex::new(());

    /// A feed-forward chain `u0 -> u1 -> u2`: η0 moves only the first state's initial value, η1
    /// only the last state's elimination rate. The recording's outputs are the states `used`
    /// at the span's end.
    fn chain(used: &[usize]) -> Recording {
        chain_with(used, false, false, 1)
    }

    /// [`chain`], with the last rate a model parameter `theta` instead of η1's, the outputs
    /// scaled after the call `post` (so the call's outputs are followed by another instruction),
    /// over `segments` consecutive spans, each starting from the state the previous one ended at
    /// (the outputs read at the last).
    fn chain_with(used: &[usize], theta: bool, post: bool, segments: usize) -> Recording {
        chain_full(used, theta, post, segments, crate::ode::solver::OdeMethod::Rk45)
    }

    fn chain_full(
        used: &[usize], theta: bool, post: bool, segments: usize,
        method: crate::ode::solver::OdeMethod,
    ) -> Recording {
        FORCE.with(|f| f.set(true));
        let _rec = begin();
        let (e0, e1) = (Tr::eta(0, 0.1), Tr::eta(1, 0.1));
        let k = |c: f64| Tr::from_f64(c);
        let p = [if theta { Tr::theta(0, 0.5) } else { k(0.5) * e1.exp() }];
        let mut u = vec![k(1.0) + k(0.2) * e0, k(0.0), k(0.0)];
        let rhs = |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| {
            du[0] = -(k(0.5) * u[0]);
            du[1] = k(0.5) * u[0] - k(0.5) * u[1];
            du[2] = k(0.5) * u[1] - p[0] * u[2];
        };
        let opts = OdeSolverOptions { reltol: 1e-3, abstol: 1e-5, method, ..Default::default() };
        let mut auto = OdeAutoSwitchState::default();
        for s in 0..segments {
            let span = (4.0 * s as f64, 4.0 * (s + 1) as f64);
            let (hard, _) = Tr::ode_segment(&rhs, &u, span, &p, &[span.1], &[], &opts, &mut auto)
                .expect("records as a loop call");
            u = hard[0].u.clone();
        }
        let y: Vec<u32> =
            used.iter().map(|&i| if post { (u[i] * k(2.0)).reg() } else { u[i].reg() }).collect();
        end(Some(y)).expect("records")
    }

    fn count(rec: &Recording) -> Plans {
        counts(&rec.code, rec.n_regs as usize, &rec.eta_regs, &rec.loops, &rec.outs, 2)
    }

    /// A direction reaches the states downstream of where it enters and no other: η0 (the first
    /// state's initial value) all three, η1 (the last state's rate) only the last. Of the 3 × 2
    /// first-order lanes 2 vanish; of the 3 × 3 second-order ones a pair survives only on a
    /// state both its directions reach, `(η0, η0)` on the first two and all three pairs on the
    /// last, so 5 stay and 4 vanish.
    #[test]
    fn a_feed_forward_chain_loses_the_lanes_no_path_reaches() {
        let p = count(&chain(&[0, 1, 2]));
        assert_eq!((p.calls, p.states, p.q, p.skipped), (1, 3, 2, 0));
        assert_eq!((p.dense1, p.reach1), (6, 4));
        assert_eq!((p.dense2, p.reach2), (9, 5));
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

    /// The adjoint is followed back across segments: the first segment's last state feeds only
    /// the second segment's last state, which no output reads, so it has no adjoint on either
    /// segment (4 of 6 needed, not the 5 a per-segment count gives). The directions follow the
    /// segments forward the same way.
    #[test]
    fn a_vanishing_adjoint_is_found_on_every_segment() {
        let p = count(&chain_with(&[1], false, false, 2));
        assert_eq!((p.calls, p.states), (2, 6));
        assert_eq!((p.adj_states, p.adj_needed), (6, 4));
        assert_eq!((p.dense1, p.reach1), (12, 8));
        assert_eq!((p.dense2, p.reach2), (18, 10));
        // Every state observed: every adjoint is needed on both segments.
        let p = count(&chain_with(&[0, 1, 2], false, false, 2));
        assert_eq!((p.adj_states, p.adj_needed), (6, 6));
        // The same under the default method, which may run a stiff stepper.
        let auto = chain_full(&[0, 1, 2], false, false, 2, crate::ode::solver::OdeMethod::Auto);
        let p = count(&auto);
        assert_eq!((p.adj_states, p.adj_needed), (6, 6));
    }

    /// The lanes a call's kernels are built for are the ones the counts name: η0 reaches all
    /// three states of the chain, η1 only the last.
    #[test]
    fn a_calls_states_carry_the_directions_that_reach_them() {
        let rec = chain(&[0, 1, 2]);
        let Some(CallKind::Ode(spec)) = rec.loops.first() else { panic!("an ODE call") };
        let dirs: Vec<Vec<usize>> =
            spec.state_dirs().iter().map(|m| (0..2).filter(|&k| m.has(k)).collect()).collect();
        assert_eq!(dirs, vec![vec![0], vec![0], vec![0, 1]]);
    }

    /// The directions of each state of a call, as the η indices.
    fn dirs_of(rec: &Recording, n_eta: usize) -> Vec<Vec<usize>> {
        let Some(CallKind::Ode(spec)) = rec.loops.first() else { panic!("an ODE call") };
        spec.state_dirs().iter().map(|m| (0..n_eta).filter(|&k| m.has(k)).collect()).collect()
    }

    const METHODS: [crate::ode::solver::OdeMethod; 6] = {
        use crate::ode::solver::OdeMethod as M;
        [M::Rk45, M::Vern7, M::Rosenbrock23, M::Rodas4, M::Rodas5P, M::Auto]
    };

    /// The reachability holds under every stepper, `auto` (the default, which may run a stiff
    /// one) included: η0 reaches the chain's three states, η1 only the last. A stiff stepper's
    /// solve is recorded over the Jacobian's structure, and its `u_new` is folded into the
    /// states' directions; recorded as a dense elimination, its states would all carry both.
    /// Mutations: a gate keeping every lane under a stiff stepper, the dense elimination
    /// (`scc_blocks` returning one block) — each leaves the Rosenbrock rows dense.
    #[test]
    fn every_stepper_prunes_a_feed_forward_chain() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        for m in METHODS {
            let rec = chain_full(&[0, 1, 2], false, false, 1, m);
            assert_eq!(dirs_of(&rec, 2), vec![vec![0], vec![0], vec![0, 1]], "{m:?}");
        }
    }

    /// The oracle the tests compare with builds every state over every direction.
    #[test]
    fn the_unpruned_oracle_keeps_every_lane() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        NO_PRUNE.with(|f| f.set(true));
        let rec = chain_full(&[0, 1, 2], false, false, 1, crate::ode::solver::OdeMethod::Rk45);
        NO_PRUNE.with(|f| f.set(false));
        assert!(dirs_of(&rec, 2).iter().all(|d| d == &vec![0, 1]));
    }

    /// A nonlinear four-state system, `u0 → u1 → u2 ⇄ u3`: η0 moves `u0`'s initial value, η1
    /// only `u2`'s elimination rate (saturable), so `u0` and `u1` carry η0 alone. `fast` scales
    /// the exchange between `u2` and `u3` (a stiff system at 300).
    fn coupled(method: crate::ode::solver::OdeMethod, fast: f64) -> Recording {
        FORCE.with(|f| f.set(true));
        let _rec = begin();
        let (e0, e1) = (Tr::eta(0, 0.1), Tr::eta(1, 0.1));
        let k = |c: f64| Tr::from_f64(c);
        let p = [k(0.5) * e1.exp()];
        let mut u = vec![k(1.0) + k(0.2) * e0, k(0.0), k(0.0), k(0.0)];
        let rhs = |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| {
            du[0] = -(k(0.5) * u[0]);
            du[1] = k(0.5) * u[0] - k(0.5) * u[1];
            du[2] = k(0.5) * u[1] - p[0] * u[2] / (k(1.0) + u[2]) - k(0.3 * fast) * u[2]
                + k(0.2) * u[3];
            du[3] = k(0.3 * fast) * u[2] - k(0.2) * u[3];
        };
        let opts = OdeSolverOptions { reltol: 1e-6, abstol: 1e-9, method, ..Default::default() };
        let mut auto = OdeAutoSwitchState::default();
        for s in 0..2 {
            let span = (4.0 * s as f64, 4.0 * (s + 1) as f64);
            let (hard, _) = Tr::ode_segment(&rhs, &u, span, &p, &[span.1], &[], &opts, &mut auto)
                .expect("records as a loop call");
            u = hard[0].u.clone();
        }
        end(Some(u.iter().map(|x| x.reg()).collect())).expect("records")
    }

    /// The outputs' lanes of a recording at `lay` (η seeded one-hot at the recorded point), and
    /// the η-gradient each output's reverse gives at the first-order layout.
    fn lanes_and_grads(
        rec: Recording, lay: Layout, n_eta: usize,
    ) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        lanes_and_grads_at(rec, lay, n_eta, &vec![0.1; n_eta])
    }

    /// [`lanes_and_grads`] at the η given.
    fn lanes_and_grads_at(
        rec: Recording, lay: Layout, n_eta: usize, eta: &[f64],
    ) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let n_out = rec.outs.len();
        let plan = rec.plan(lay, n_eta, 0).expect("plans");
        let l = lay.lanes();
        let mut u = vec![0.0; n_eta * l];
        for k in 0..n_eta {
            u[k * l] = eta[k];
            u[k * l + 1 + k] = 1.0;
        }
        let fwd = plan.forward_kept(lay, &u, &[]).expect("runs");
        let lanes = (0..n_out).map(|i| plan.kept_out(&fwd, i).to_vec()).collect();
        let grads = if lay.m > 0 {
            Vec::new()
        } else {
            (0..n_out)
                .map(|j| {
                    let mut du_bar = vec![0.0; n_out * l];
                    du_bar[j * l] = 1.0;
                    let mut ub = vec![0.0; n_eta * l];
                    assert!(plan.reverse_from(&fwd, lay, 1, &mut ub, &mut [], &du_bar), "reverses");
                    (0..n_eta).map(|k| ub[k * l]).collect()
                })
                .collect()
        };
        (lanes, grads)
    }
    /// The pruned kernels give the unpruned ones' lanes and gradients bit for bit, under every
    /// stepper, on a system whose states carry different directions (`u0`, `u1` η0 alone) and
    /// a stiff one (`fast = 300`), at the first-order and the packed second-order layout; and
    /// the lanes of a state outside its directions are exact zeros in the unpruned run too (the
    /// zeros the pruning drops). Mutation: a pruned lane that is not an exact zero (a solve
    /// coupling the states) shows as a difference; a `u_new` left out of the states' directions
    /// loses a lane and shows the same way.
    #[test]
    fn pruned_kernels_match_the_unpruned_ones_under_every_stepper() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        let first = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
        let packed = Layout { m: 3, ..first };
        for m in METHODS {
            for fast in [1.0, 300.0] {
                for lay in [first, packed] {
                    let run = |prune: bool| {
                        NO_PRUNE.with(|f| f.set(!prune));
                        let rec = coupled(m, fast);
                        NO_PRUNE.with(|f| f.set(false));
                        lanes_and_grads(rec, lay, 2)
                    };
                    let (dense, pruned) = (run(false), run(true));
                    assert_eq!(dense, pruned, "{m:?} fast {fast} {lay:?}");
                    let l = lay.lanes();
                    for state in 0..2 {
                        // η1 (lane 2) is outside `u0`'s and `u1`'s directions.
                        assert_eq!(dense.0[state][2], 0.0, "{m:?} fast {fast} state {state}");
                        assert!(dense.0[state][1] != 0.0 && dense.0[state].len() == l);
                    }
                    assert!(dense.0[2][2] != 0.0, "the last states carry η1");
                }
            }
        }
    }

    /// [`coupled`]'s first three states and a fourth, `a' = u2 − 0.3·a`, that none of them reads,
    /// over two segments with an in-step read-out each. The outputs are the three states at
    /// both read-outs, and `a` too where `read`; `unread`: what the recording is told of it.
    fn watched(
        method: crate::ode::solver::OdeMethod, fast: f64, read: bool, unread: &[bool],
    ) -> (Recording, Vec<bool>) {
        FORCE.with(|f| f.set(true));
        let _rec = begin();
        rec(|r| r.unread = unread.to_vec());
        let (e0, e1) = (Tr::eta(0, 0.1), Tr::eta(1, 0.1));
        let k = |c: f64| Tr::from_f64(c);
        let p = [k(0.5) * e1.exp()];
        // `a` starts from an effect of its own too.
        let mut u = vec![k(1.0) + k(0.2) * e0, k(0.0), k(0.0), k(0.4) * e1.exp()];
        let rhs = |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| {
            du[0] = -(k(0.5 * fast) * u[0]);
            du[1] = k(0.5 * fast) * u[0] - k(0.5) * u[1] + k(0.2) * u[2];
            du[2] = k(0.5) * u[1] - p[0] * u[2] / (k(1.0) + u[2]) - k(0.2) * u[2];
            du[3] = u[2] - k(0.3) * u[3] * u[3];
        };
        let opts = OdeSolverOptions { reltol: 1e-6, abstol: 1e-9, method, ..Default::default() };
        let mut auto = OdeAutoSwitchState::default();
        let mut y: Vec<u32> = Vec::new();
        for s in 0..2 {
            let span = (4.0 * s as f64, 4.0 * (s + 1) as f64);
            let mid = [span.0 + 1.3];
            let (hard, soft) =
                Tr::ode_segment(&rhs, &u, span, &p, &[span.1], &mid, &opts, &mut auto)
                    .expect("records as a loop call");
            u = hard[0].u.clone();
            let n = if read { 4 } else { 3 };
            y.extend(soft[0].u[..n].iter().chain(&u[..n]).map(|x| x.reg()));
        }
        let found = rec(|r| super::unread(&r.code, r.n_regs as usize, &r.loops, &y));
        (end(Some(y)).expect("records"), found)
    }

    /// A state no output is reached from is found unread, on both segments, and its segments keep
    /// no derivative of it: it carries no direction, though its initial value has one; the
    /// others' lanes and gradients, in-step read-outs included, are bit for bit those of the
    /// recording that keeps every derivative, under every stepper, at both orders; and a state
    /// that is read is not found. Mutations in `Staged::without`: a carried number of a read
    /// state stopped (the in-step read-out's left out, the forced steps' reads left out), the
    /// fixed point ended after one turn.
    #[test]
    fn an_unread_state_keeps_its_value_alone() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        let first = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
        let last = [false, false, false, true];
        for m in METHODS {
            for fast in [1.0, 300.0] {
                assert!(watched(m, fast, true, &[]).1.is_empty(), "{m:?}: every state is read");
                for lay in [first, Layout { m: 3, ..first }] {
                    let (whole, found) = watched(m, fast, false, &[]);
                    assert_eq!(found, last, "{m:?} fast {fast}");
                    assert!(!dirs_of(&whole, 2)[3].is_empty(), "it has directions of its own");
                    let (told, found) = watched(m, fast, false, &last);
                    assert_eq!(found, last, "{m:?}: found again when told");
                    let dirs = dirs_of(&told, 2);
                    assert!(dirs[3].is_empty() && dirs[..3] == dirs_of(&whole, 2)[..3], "{dirs:?}");
                    let (a, b) = (lanes_and_grads(whole, lay, 2), lanes_and_grads(told, lay, 2));
                    let finite = |v: &[Vec<f64>]| v.iter().flatten().all(|x| x.is_finite());
                    assert!(finite(&a.0) && finite(&a.1), "{m:?} fast {fast}");
                    assert_eq!(a, b, "{m:?} fast {fast} {lay:?}");
                }
            }
        }
    }

    /// A recorded segment takes the escalation guard's decision, and its log is the solve that was
    /// returned: the explicit one, where the stiff one was held at `min_dt` or did not finish. The
    /// decision against a dual solve's, the saves, an in-step sample and their lanes against a
    /// recording under that method alone (bit for bit), the reverse of each against its lanes, and
    /// a run along two directions at once (`forward_rows`, `reverse_rows`) against the lanes.
    /// Mutations: a second solve that keeps the points of the first (`Hook::begin`); the guard
    /// blind to a stiff attempt held at `min_dt`.
    #[test]
    fn a_recorded_segment_returns_the_solve_the_guard_keeps() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        use crate::ode::solver::OdeMethod;
        use crate::sens::dual2::Dual2;
        use crate::sens::num::PkNum;
        fn solve<T: PkNum>(
            e: [T; 2], rate: f64, max_steps: usize, method: OdeMethod, record: bool,
        ) -> (Vec<T>, crate::ode::solver::OdeSolverStats) {
            let k = |c: f64| T::from_f64(c);
            let opts = OdeSolverOptions {
                min_dt: 1e-2,
                initial_dt: 1e-2,
                max_steps,
                method,
                ..Default::default()
            };
            let p = [k(rate) * e[0].exp()];
            let u0 = [k(1.0) + e[1], k(0.0), k(0.0)];
            let rhs = |u: &[T], p: &[T], _t: T, du: &mut [T]| {
                du[0] = u[1] * k(10.0);
                du[1] = u[0] * k(-10.0);
                du[2] = (u[0] - u[2]) * p[0];
            };
            let (mut auto, mut st) = (OdeAutoSwitchState::default(), Default::default());
            let (span, hard, soft) = ((0.0, 1.0), [1.0], [0.55]);
            let (h, s) = if record {
                T::ode_segment(&rhs, &u0, span, &p, &hard, &soft, &opts, &mut auto)
                    .expect("records as a loop call")
            } else {
                crate::ode::solver::integrate_resolved_g(
                    &rhs,
                    &u0,
                    span,
                    &p,
                    &hard,
                    &soft,
                    &opts,
                    Some(&mut st),
                    &mut auto,
                )
            };
            (h.iter().chain(&s).flat_map(|x| x.u.clone()).collect(), st)
        }
        let lay = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
        let recorded = |rate: f64, max_steps: usize, method: OdeMethod| {
            FORCE.with(|f| f.set(true));
            let _rec = begin();
            let (y, _) = solve([Tr::eta(0, 0.0), Tr::eta(1, 0.0)], rate, max_steps, method, true);
            end(Some(y.iter().map(|x| x.reg()).collect())).expect("records")
        };
        let kept = OdeMethod::Rk45;
        for (rate, max_steps) in [(60.0, 10_000), (100.0, 10_000), (100.0, 20)] {
            let at = [Dual2::<2>::var(0.0, 0), Dual2::<2>::var(0.0, 1)];
            let (_, st) = solve(at, rate, max_steps, OdeMethod::Auto, false);
            assert_eq!((st.auto_stiff_segments, st.auto_stiff_rejected), (1, 1), "{st:?}");
            let auto = || recorded(rate, max_steps, OdeMethod::Auto);
            let (lanes, grads) = lanes_and_grads_at(auto(), lay, 2, &[0.0; 2]);
            let alone = lanes_and_grads_at(recorded(rate, max_steps, kept), lay, 2, &[0.0; 2]);
            let bits = |l: &[Vec<f64>], g: &[Vec<f64>]| {
                l.iter().chain(g).flatten().map(|x| x.to_bits()).collect::<Vec<_>>()
            };
            if max_steps > 20 {
                assert_eq!(
                    bits(&lanes, &grads),
                    bits(&alone.0, &alone.1),
                    "rate {rate}, {max_steps}"
                );
            }
            let plan = auto().plan(Layout::F64, 2, 0).expect("plans");
            let rows =
                plan.forward_rows(Layout::F64, &[0.0; 2], &[], &[1.0, 0.0, 0.0, 1.0], 2).unwrap();
            let mut worst = [0.0f64; 3];
            for (i, w) in lanes.iter().enumerate() {
                let [a, b] = [0, 1].map(|sd| plan.rows_out(&rows, i, sd));
                let mut bar = vec![0.0; lanes.len()];
                bar[i] = 1.0;
                let (mut ub, mut ut) = ([0.0; 2], [0.0; 4]);
                assert!(plan.reverse_rows(&rows, &bar, None, &mut ub, &mut [], &mut ut, &mut []));
                let got = [grads[i][..].to_vec(), vec![a.1[0], b.1[0]], ub.to_vec()];
                assert!(a.0[0] == w[0] || max_steps == 20 && a.0[0].is_nan());
                for (at, got) in got.iter().enumerate() {
                    for (g, w) in got.iter().zip(&w[1..]) {
                        // Out of steps, the re-solve reaches neither time: the value, its
                        // tangents and every adjoint it feeds are `NaN` together.
                        if max_steps == 20 {
                            assert!(lanes[i][0].is_nan() && w.is_nan(), "output {i}: {w}");
                            assert!(g.is_nan(), "output {i}, reader {at}: {g}");
                            continue;
                        }
                        let gap = (g - w).abs() / (1.0 + w.abs());
                        assert!(gap.is_finite());
                        worst[at] = worst[at].max(gap);
                    }
                }
            }
            eprintln!("rate {rate}, {max_steps}: reverse, rows, their reverse vs lanes {worst:?}");
            assert!(worst.iter().all(|w| *w < 1e-13), "rate {rate}, {max_steps}: {worst:?}");
        }
    }

    /// A recorded segment weighs a step as the dual solve does: a depot emptied at 1e3 to 1e80, beside two states in units 1e14 apart, by
    /// every stiff method, whose matrix the pivot tolerance refuses. The same steps leave the same
    /// numbers to rounding (`ode23s`, no attempt of which is close to its limit); where the last digit
    /// of an error estimate tips one, both are the solution. Mutation: the host's
    /// `LU_WEIGHED` read as a refusal; the blocks of such a matrix put to the pivot tolerance again.
    #[test]
    fn a_recorded_segment_weighs_a_step_as_the_dual_solve_does() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        use crate::ode::rosenbrock::{JacFnG, RhsGuard};
        use crate::ode::solver::OdeMethod;
        use crate::sens::dual2::Dual2;
        use crate::sens::num::PkNum;
        fn solve<T: PkNum>(
            e: [T; 2], (ka, unit): (f64, f64), method: OdeMethod, record: bool,
        ) -> Vec<T> {
            let k = |c: f64| T::from_f64(c);
            let vol = 1e10 / unit;
            let opts = OdeSolverOptions { method, ..Default::default() };
            let p = [k(ka / unit) * e[0].exp(), k(0.1 / unit) * e[1].exp()];
            let u0 = [k(100.0), k(0.0), k(0.0), k(100.0), k(0.0)];
            let rhs = |u: &[T], p: &[T], _t: T, du: &mut [T]| {
                du[0] = u[0] * p[0] * k(-1.0);
                du[1] = u[0] * p[0] - u[1] * p[1];
                du[2] = u[1] * k(vol);
                // An amount against a concentration in a volume of 1e-14.
                let flow = u[3] * k(0.1 / unit) - u[4] * k(1e-15 / unit);
                (du[3], du[4]) = (flow * k(-1.0), flow * k(1e14));
            };
            let jac = |_: &[T], p: &[T], _: T, j: &mut [T], ft: &mut [T]| {
                j.fill(k(0.0));
                ft.fill(k(0.0));
                (j[0], j[5], j[6], j[11]) = (p[0] * k(-1.0), p[0], p[1] * k(-1.0), k(vol));
                (j[18], j[19]) = (k(-0.1 / unit), k(1e-15 / unit));
                (j[23], j[24]) = (k(1e13 / unit), k(-0.1 / unit));
                true
            };
            let (mut auto, span, at) =
                (OdeAutoSwitchState::default(), (0.0, 2.0 * unit), [2.0 * unit]);
            let (h, _) = if record {
                T::ode_segment(&rhs, &u0, span, &p, &at, &[], &opts, &mut auto)
                    .expect("records as a loop call")
            } else {
                let jac: &JacFnG<'_, T> = &jac;
                let _g = RhsGuard::register_jac_g::<T>(&rhs, &jac);
                crate::ode::solver::integrate_resolved_g(
                    &rhs,
                    &u0,
                    span,
                    &p,
                    &at,
                    &[],
                    &opts,
                    None,
                    &mut auto,
                )
            };
            h[0].u[1..].to_vec()
        }
        let lay = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
        let (mut worst, mut off) = (0.0f64, [0.0f64; 2]);
        for method in [OdeMethod::Rosenbrock23, OdeMethod::Rodas4, OdeMethod::Rodas5P] {
            // The last in a unit of time in which every `1/(γh)` is under 1e-12.
            for (ka, unit) in [1e3, 1e11, 1e13, 1e17, 1e24, 1e54, 1e80]
                .map(|k| (k, 1.0))
                .into_iter()
                .chain([(1e3, 1e14)])
            {
                FORCE.with(|f| f.set(true));
                let _rec = begin();
                let y = solve([Tr::eta(0, 0.0), Tr::eta(1, 0.0)], (ka, unit), method, true);
                let rec = end(Some(y.iter().map(|x| x.reg()).collect())).expect("records");
                let (lanes, _) = lanes_and_grads_at(rec, lay, 2, &[0.0; 2]);
                let at = [Dual2::<2>::var(0.0, 0), Dual2::<2>::var(0.0, 1)];
                let dual = solve(at, (ka, unit), method, false);
                // The central state and the area under it, over 1e-10; `∂/∂ log` of `ka` and `ke`.
                let b = 100.0 * (-0.2f64).exp();
                let area = 1e13 * (1.0 - (-0.2f64).exp() - 0.1 / ka);
                let half = 50.0 * (1.0 + (-0.4f64).exp());
                let far = (100.0 - half) * 1e14;
                let want = [
                    [b, 0.0, -0.2 * b],
                    [area, 0.0, 2e10 * b - area],
                    [half, 0.0, 0.0],
                    [far, 0.0, 0.0],
                ];
                for ((l, d), w) in lanes.iter().zip(&dual).zip(want) {
                    let d = [d.value, d.grad[0], d.grad[1]];
                    for k in 0..3 {
                        let gap = (l[k] - d[k]).abs() / w[0];
                        let (el, ed) = ((l[k] - w[k]).abs() / w[0], (d[k] - w[k]).abs() / w[0]);
                        assert!(gap.is_finite() && el.is_finite(), "{method:?} {ka:e}");
                        if method == OdeMethod::Rosenbrock23 {
                            worst = worst.max(gap);
                        }
                        off = [off[0].max(el), off[1].max(ed)];
                    }
                }
            }
        }
        eprintln!("recorded vs dual {worst:.1e}, each from the solution {off:?}");
        assert!(off[0] < 2e-3 && off[1] < 1e-2, "{off:?}");
        assert!(worst < 1e-9, "{worst:.1e}");
    }

    /// The plain, the dual and the compiled loop decide alike on every step of a chain of one, two
    /// and three states emptied at rates from 1e3 to 1e40 (the last two of the three exchanging):
    /// as many attempts, as many of them rejected. From 1e14 on the pivot tolerance refuses `W` at
    /// a step the error allows, and in a unit of time of 1e-14 it refuses every small entry of a
    /// long step, that of a one-state block too. Then the step has to be weighed, which the compiled
    /// loop does a level further on (`linsolve::Swaps::Value`). A dual divides by multiplying with
    /// the reciprocal, so its last bit can tip one step.
    ///
    /// Mutations, each red here: what the step without row swaps refuses, the matrix or a one-state
    /// block of it, taken for singular; a one-state block of a weighed matrix put to the tolerance.
    #[test]
    fn the_three_loops_decide_alike_where_the_pivot_tolerance_refuses() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        use crate::ode::rosenbrock::{JacFnG, RhsGuard};
        use crate::ode::solver::{with_solver_stats, OdeMethod};
        use crate::sens::dual2::Dual2;
        use crate::sens::num::PkNum;
        fn solve<T: PkNum>(
            e: [T; 2], n: usize, (ka, unit): (f64, f64), method: OdeMethod, record: bool,
        ) -> Vec<T> {
            let k = |c: f64| T::from_f64(c);
            let opts = OdeSolverOptions { method, ..Default::default() };
            let p = [k(ka / unit) * e[0].exp(), k(0.3 / unit) * e[1].exp()];
            let back = k(0.2 / unit);
            let u0: Vec<T> = (0..n).map(|i| k(if i == 0 { 100.0 } else { 0.0 })).collect();
            let rhs = |u: &[T], p: &[T], _t: T, du: &mut [T]| {
                du[0] = u[0] * p[0] * k(-1.0);
                if u.len() == 2 {
                    du[1] = u[0] * p[0] - u[1] * p[1];
                } else if u.len() == 3 {
                    let flow = u[1] * p[1] - u[2] * back;
                    du[1] = u[0] * p[0] - flow;
                    du[2] = flow;
                }
            };
            let jac = |u: &[T], p: &[T], _: T, j: &mut [T], ft: &mut [T]| {
                j.fill(k(0.0));
                ft.fill(k(0.0));
                let n = u.len();
                j[0] = p[0] * k(-1.0);
                if n > 1 {
                    (j[n], j[n + 1]) = (p[0], p[1] * k(-1.0));
                }
                if n == 3 {
                    (j[5], j[7], j[8]) = (back, p[1], back * k(-1.0));
                }
                true
            };
            let (mut auto, span, at) =
                (OdeAutoSwitchState::default(), (0.0, 2.0 * unit), [2.0 * unit]);
            let (h, _) = if record {
                T::ode_segment(&rhs, &u0, span, &p, &at, &[], &opts, &mut auto)
                    .expect("records as a loop call")
            } else {
                let jac: &JacFnG<'_, T> = &jac;
                let _g = RhsGuard::register_jac_g::<T>(&rhs, &jac);
                crate::ode::solver::integrate_resolved_g(
                    &rhs,
                    &u0,
                    span,
                    &p,
                    &at,
                    &[],
                    &opts,
                    None,
                    &mut auto,
                )
            };
            h[0].u.clone()
        }
        let lay = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
        let (mut apart, mut worst) = (0, 0.0f64);
        for method in [OdeMethod::Rosenbrock23, OdeMethod::Rodas4, OdeMethod::Rodas5P] {
            for n in 1..=3 {
                let rates = [1e3, 1e11, 1e14, 1e20, 1e40].map(|k| (k, 1.0));
                for ka in rates.into_iter().chain([(1.0, 1e14)]) {
                    let at = [Dual2::<2>::var(0.0, 0), Dual2::<2>::var(0.0, 1)];
                    let (plain, a) = with_solver_stats(|| solve([0.0f64; 2], n, ka, method, false));
                    let (dual, b) = with_solver_stats(|| solve(at, n, ka, method, false));
                    FORCE.with(|f| f.set(true));
                    let rec = {
                        let _rec = begin();
                        let y = solve([Tr::eta(0, 0.0), Tr::eta(1, 0.0)], n, ka, method, true);
                        end(Some(y.iter().map(|x| x.reg()).collect())).expect("records")
                    };
                    let plan = rec.plan(lay, 2, 0).expect("plans");
                    let u = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
                    let (fwd, c) =
                        with_solver_stats(|| plan.forward_kept(lay, &u, &[]).expect("runs"));
                    let n_of = |s: &crate::ode::solver::OdeSolverStats| {
                        [s.attempted_steps, s.rejected_steps, s.kept_unfinished_segments()]
                    };
                    let case = format!("{method:?}, {n} states, {ka:?}");
                    eprintln!("{case}: {:?} {:?} {:?}", n_of(&a), n_of(&b), n_of(&c));
                    assert_eq!(n_of(&a), n_of(&c), "{case}: plain and compiled");
                    assert!(a.attempted_steps.abs_diff(b.attempted_steps) <= 1, "{case}: dual");
                    apart += usize::from(n_of(&a) != n_of(&b));
                    assert!(
                        a.attempted_steps < 1000 && a.kept_unfinished_segments() == 0,
                        "{case}"
                    );
                    for i in 0..n {
                        for g in [dual[i].value, plan.kept_out(&fwd, i)[0]] {
                            let gap = (g - plain[i]).abs();
                            assert!(gap.is_finite(), "{case}");
                            worst = worst.max(gap);
                        }
                    }
                }
            }
        }
        eprintln!("MEASURE worst {worst:.1e}, dual apart {apart}");
        // Measured: 1.4e-3 of 55 where the dual takes one step fewer, 1.4e-7 elsewhere; the
        // tolerance is 1e-4 of the value.
        assert!(worst < 5e-3 && apart <= 2, "{worst:.1e} {apart}");
    }

    /// A recorded segment of one, two and three decaying states is the dual solve by the same
    /// method, at its end and at an in-step sample. One state is its own case: every
    /// number a stepper carries, a stiff attempt's verdict too, is then a block of the length
    /// `CarriedLayout::reads` probes by. Mutation: that verdict left to the probe (as it was),
    /// or its block not kept.
    #[test]
    fn a_segment_of_few_states_is_the_dual_solve_by_every_method() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        use crate::sens::dual2::Dual2;
        use crate::sens::num::PkNum;
        fn system<T: PkNum>(n: usize, e: [T; 2]) -> (Vec<T>, [T; 1]) {
            let u0 = (0..n).map(|j| T::from_f64(1.0 + j as f64) + e[1]).collect();
            (u0, [T::from_f64(0.7) * e[0].exp()])
        }
        fn rhs<T: PkNum>(u: &[T], p: &[T], _t: T, du: &mut [T]) {
            for j in 0..u.len() {
                du[j] = -p[0] * u[j] * T::from_f64(1.0 + j as f64);
            }
        }
        let (span, hard, soft) = ((0.0, 3.0), [3.0], [1.3]);
        for method in METHODS {
            let mut worst = 0.0f64;
            for n in 1..=3 {
                let opts = OdeSolverOptions { method, ..Default::default() };
                let mut auto = OdeAutoSwitchState::default();
                let (u0, p) = system(n, [Dual2::<2>::var(0.1, 0), Dual2::<2>::var(0.1, 1)]);
                let (h, s) = crate::ode::solver::integrate_resolved_g(
                    &rhs, &u0, span, &p, &hard, &soft, &opts, None, &mut auto,
                );
                FORCE.with(|f| f.set(true));
                let rec = {
                    let _rec = begin();
                    let mut auto = OdeAutoSwitchState::default();
                    let (u0, p) = system(n, [Tr::eta(0, 0.1), Tr::eta(1, 0.1)]);
                    let (h, s) =
                        Tr::ode_segment(&rhs, &u0, span, &p, &hard, &soft, &opts, &mut auto)
                            .expect("records as a loop call");
                    end(Some(h.iter().chain(&s).flat_map(|x| &x.u).map(|x| x.reg()).collect()))
                        .expect("records")
                };
                let lay = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
                let (lanes, grads) = lanes_and_grads(rec, lay, 2);
                let want = h.iter().chain(&s).flat_map(|x| &x.u);
                for (j, (w, got)) in want.zip(&lanes).enumerate() {
                    let at = format!("{method:?}, {n} states, output {j}");
                    for (g, w) in got.iter().zip([w.value, w.grad[0], w.grad[1]]) {
                        let gap = (g - w).abs();
                        assert!(gap.is_finite(), "{at}");
                        worst = worst.max(gap);
                    }
                    assert!(got[1] < -1e-3, "{at}: the rate moves it");
                    for (g, w) in grads[j].iter().zip(&got[1..]) {
                        let gap = (g - w).abs();
                        assert!(gap < 1e-13, "{at}: reverse {gap:.1e}");
                    }
                }
            }
            eprintln!("few states, {method:?}: worst {worst:.1e}");
            // Measured 0 for the explicit methods, 1.5e-9 at most for the stiff ones, whose dual solve
            // differences the Jacobian the recording takes exactly.
            let bound = if METHODS[2..5].contains(&method) { 2e-8 } else { 1e-300 };
            assert!(worst < bound, "{method:?}: {worst:.1e}");
        }
    }

    /// Zero-order input `R` into a pool that has emptied by a power (`c' = R − k cᵖ`, from 1e-6 to
    /// 1e-100): a compiled run takes the steps the prediction takes, so its value is the
    /// prediction's and its derivatives in `ln k` and `ln R`, forward and reverse, are those of the
    /// solution. The reference is Runge-Kutta from an empty pool in `s`, `t = T s⁸`, differenced.
    /// Mutation: the compiled stepper's norm returned as `CarriedLayout::err` gives it (then
    /// `rosenbrock23` and `rodas4` lose the inflow, value and derivatives).
    #[test]
    fn a_compiled_run_sees_an_inflow_into_an_emptied_pool() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        use crate::sens::dual2::Dual2;
        use crate::sens::num::PkNum;
        fn rhs<T: PkNum>(u: &[T], p: &[T], _t: T, du: &mut [T]) {
            du[0] = p[1] - p[0] * u[0].pow(p[2]);
        }
        let (k, rate, stop) = (2.0f64, 20.0f64, 0.5);
        let (mut value, mut slope) = (0.0f64, 0.0f64);
        for p in [0.3, 0.5, 0.7, 0.9] {
            let reference = |k: f64, r: f64| {
                let g = |s: f64, c: f64| (r - k * c.max(0.0).powf(p)) * stop * 8.0 * s.powi(7);
                let h = 1.0 / 4000.0;
                (0..4000).fold(0.0, |c, i| {
                    let s = i as f64 * h;
                    let a = g(s, c);
                    let b = g(s + h / 2.0, c + h / 2.0 * a);
                    let d = g(s + h / 2.0, c + h / 2.0 * b);
                    c + h / 6.0 * (a + 2.0 * b + 2.0 * d + g(s + h, c + h * d))
                })
            };
            let want = reference(k, rate);
            let (up, down) = (1e-4f64.exp(), (-1e-4f64).exp());
            let dk = (reference(k * up, rate) - reference(k * down, rate)) / 2e-4;
            let dr = (reference(k, rate * up) - reference(k, rate * down)) / 2e-4;
            for start in [1e-6, 1e-12, 1e-20, 1e-30, 1e-60, 1e-100] {
                for method in &METHODS[2..5] {
                    let at = format!("{method:?}, c^{p} from {start:e}");
                    let opts = OdeSolverOptions { method: *method, ..Default::default() };
                    let f = rhs::<f64>;
                    let jac = move |u: &[f64], _: &[f64], _: f64, j: &mut [f64], ft: &mut [f64]| {
                        (j[0], ft[0]) = (-k * p * u[0].powf(p - 1.0), 0.0);
                        true
                    };
                    let f = move |u: &[f64], p: &[f64], t: f64, du: &mut [f64]| f(u, p, t, du);
                    let plain = {
                        let _j = crate::ode::rosenbrock::RhsGuard::register(&f, Some(&jac), None);
                        let ps = [k, rate, p];
                        crate::ode::solver::solve_ode(
                            &f,
                            &[start],
                            (0.0, stop),
                            &ps,
                            &[stop],
                            &opts,
                        )
                    };
                    FORCE.with(|f| f.set(true));
                    let rec = {
                        let _rec = begin();
                        let ln = |i: usize, v: f64| {
                            Tr::from_f64(v) * (Tr::eta(i, 0.1) - Tr::from_f64(0.1)).exp()
                        };
                        let ps = [ln(0, k), ln(1, rate), Tr::from_f64(p)];
                        let mut auto = OdeAutoSwitchState::default();
                        let u0 = [Tr::from_f64(start)];
                        let (h, _) = Tr::ode_segment(
                            &rhs,
                            &u0,
                            (0.0, stop),
                            &ps,
                            &[stop],
                            &[],
                            &opts,
                            &mut auto,
                        )
                        .expect("records as a loop call");
                        end(Some(vec![h[0].u[0].reg()])).expect("records")
                    };
                    let lay = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
                    let (lanes, grads) = lanes_and_grads(rec, lay, 2);
                    let (got, back) = (&lanes[0], &grads[0]);
                    assert!((got[0] - plain[0].u[0]).abs() < 1e-9, "{at}: {got:?} {plain:?}");
                    let off = (got[0] - want).abs() / want;
                    assert!(off < 5e-4, "{at}: {} for {want}", got[0]);
                    assert!(off.is_finite());
                    value = value.max(off);
                    let ps = [Dual2::<2>::var(0.0, 0).exp(), Dual2::<2>::var(0.0, 1).exp()];
                    let ps = [
                        ps[0] * Dual2::from_f64(k),
                        ps[1] * Dual2::from_f64(rate),
                        Dual2::from_f64(p),
                    ];
                    let dual = crate::ode::solver::solve_ode_g(
                        &|u: &[Dual2<2>], p: &[Dual2<2>], _: f64, du: &mut [Dual2<2>]| {
                            rhs(u, p, Dual2::from_f64(0.0), du)
                        },
                        &[Dual2::from_f64(start)],
                        (0.0, stop),
                        &ps,
                        &[stop],
                        &opts,
                    );
                    let dual = dual[0].u[0];
                    assert!((dual.value - want).abs() / want < 5e-4, "{at}: dual {}", dual.value);
                    let all = got[1..].iter().chain(back).chain(&dual.grad);
                    for (g, w) in all.zip([dk, dr, dk, dr, dk, dr]) {
                        let off = (g - w).abs() / want;
                        assert!(off < 5e-3, "{at}: {got:?} {back:?} {dual:?} for {dk} {dr}");
                        assert!(off.is_finite());
                        slope = slope.max(off);
                    }
                }
            }
        }
        eprintln!("MEASURE value {value:.1e}, derivatives {slope:.1e} of the amount");
    }

    /// The block solve's lanes are the dense elimination's to round-off, under every stepper,
    /// stiff or not (measured worst relative difference over these 24 cases: 0, bit-identical; the bound
    /// leaves a few ulp of headroom for another libm). Mutation:
    /// a block solve that drops a coupling (a wrong block order) moves a lane by O(1).
    #[test]
    fn the_block_solve_matches_the_dense_elimination_to_round_off() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        let first = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
        let mut worst = 0.0f64;
        for m in METHODS {
            for fast in [1.0, 300.0] {
                for lay in [first, Layout { m: 3, ..first }] {
                    let run = |dense: bool| {
                        crate::sens::linsolve::DENSE_SOLVE.with(|c| c.set(dense));
                        let rec = coupled(m, fast);
                        let r = lanes_and_grads(rec, lay, 2);
                        crate::sens::linsolve::DENSE_SOLVE.with(|c| c.set(false));
                        r
                    };
                    let (d, b) = (run(true), run(false));
                    for (x, y) in d.0.iter().flatten().zip(b.0.iter().flatten()) {
                        assert!(x.is_finite() && y.is_finite());
                        worst = worst.max((x - y).abs() / x.abs().max(1e-3));
                    }
                }
            }
        }
        eprintln!("block vs dense worst relative lane difference {worst:e}");
        assert!(worst < 1e-12, "{worst:e}");
    }

    /// A stiff step's solves down the diagonal (`linsolve::least_fill`) against the dense
    /// elimination with its row swaps, on every lane and in the reverse, and the first
    /// derivatives against differences of the values. A hub exchanging with four tissues that
    /// feed each other in a ring (its factors fill in, and the declared order, hub first, fills
    /// them whole) swaps nothing at any step. A state that follows another fast and holds it
    /// back (no mass balance: `W` has a positive entry off its diagonal) swaps: that attempt and
    /// the run's later ones are the pivoting step's. So does one that another holds back without
    /// an answer: no two states depend on each other, and the rows swap all the same.
    ///
    /// Mutations, each red here: `filled` without the fill-in; the swap verdict read as a
    /// singular matrix (the steps shrink); the pivoting step recorded without the swaps; the
    /// verdict left to the blocks of states that depend on each other (the last model).
    #[test]
    fn a_stiff_solve_down_the_diagonal_is_the_pivoting_one() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        use crate::ode::solver::OdeMethod as M;
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Model {
            Hub,
            HeldBack,
            OneWay,
        }
        let record = |method: M, model: Model, at: [f64; 2], reltol: f64| {
            FORCE.with(|f| f.set(true));
            let _rec = begin();
            let (e0, e1) = (Tr::eta(0, at[0]), Tr::eta(1, at[1]));
            let k = |c: f64| Tr::from_f64(c);
            let p = [k(40.0) * e0.exp(), k(3.0) * e1.exp()];
            let n = if model == Model::Hub { 5 } else { 3 };
            let mut u = vec![k(0.0); n];
            u[0] = k(1.0) + k(0.2) * e1;
            let rhs = |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| {
                if model == Model::Hub {
                    du[0] = -(k(4.0) * p[0] * u[0]) - k(0.3) * u[0] / (k(1.0) + u[0]);
                    for i in 1..5 {
                        let out = p[0] * u[i] * k(1.0 / i as f64);
                        du[0] = du[0] + out;
                        let before = if i == 1 { 4 } else { i - 1 };
                        du[i] = p[0] * u[0] - out + p[1] * (u[before] - u[i]);
                    }
                } else {
                    if model == Model::HeldBack {
                        du[0] = -(k(0.4) * u[1]) - p[1] * u[0];
                        du[1] = k(100.0) * p[0] * (u[0] - u[1]);
                    } else {
                        du[0] = -p[1] * u[0];
                        du[1] = k(5.0) - p[0] * u[0] - p[1] * u[1];
                    }
                    du[2] = p[1] * u[0] * u[0] - k(0.5) * u[2];
                }
            };
            let opts =
                OdeSolverOptions { reltol, abstol: 1e-2 * reltol, method, ..Default::default() };
            let mut auto = OdeAutoSwitchState::default();
            let (hard, _) =
                Tr::ode_segment(&rhs, &u, (0.0, 2.0), &p, &[2.0], &[], &opts, &mut auto)
                    .expect("records as a loop call");
            end(Some(hard[0].u.iter().map(|x| x.reg()).collect())).expect("records")
        };
        let first = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
        let swapped = || super::super::ode_loop::SWAPPED.with(|c| c.replace([0; 2]));
        let (mut worst, mut fd_gap) = (0.0f64, [0.0f64; 3]);
        for m in [M::Rosenbrock23, M::Rodas4, M::Rodas5P] {
            for model in [Model::Hub, Model::HeldBack, Model::OneWay] {
                for lay in [first, Layout { m: 3, ..first }] {
                    let run = |dense: bool| {
                        crate::sens::linsolve::DENSE_SOLVE.with(|c| c.set(dense));
                        let rec = record(m, model, [0.1, 0.1], 1e-4);
                        crate::sens::linsolve::DENSE_SOLVE.with(|c| c.set(false));
                        swapped();
                        (lanes_and_grads(rec, lay, 2), swapped())
                    };
                    let ((d, none), (b, some)) = (run(true), run(false));
                    assert_eq!(none, [0; 2], "the dense step swaps in its own solve");
                    // The one-way model has no block to swap in.
                    let takes = [model != Model::Hub, model == Model::HeldBack];
                    assert_eq!(some.map(|n| n > 0), takes, "{m:?} {model:?}: {some:?} swapped");
                    // The values, and so the steps, are the dense solve's to the bit.
                    for (x, y) in d.0.iter().zip(&b.0) {
                        assert_eq!(x[0].to_bits(), y[0].to_bits(), "{m:?} {model:?}");
                    }
                    let both = d.0.iter().chain(&d.1).flatten();
                    for (x, y) in both.zip(b.0.iter().chain(&b.1).flatten()) {
                        assert!(x.is_finite() && y.is_finite(), "{m:?} {model:?}: {x} vs {y}");
                        let gap = (x - y).abs() / (1.0 + x.abs());
                        worst = worst.max(gap); // nan-ok: both finite just above
                        assert!(gap < 1e-13, "{m:?} {model:?} {lay:?}: {x} vs {y}");
                    }
                }
                let h = 1e-4;
                let at =
                    |e: [f64; 2]| lanes_and_grads_at(record(m, model, e, 1e-9), first, 2, &e).0;
                let mid = at([0.1, 0.1]);
                for k in 0..2 {
                    let step = |s: f64| {
                        let mut e = [0.1, 0.1];
                        e[k] += s * h;
                        at(e)
                    };
                    for (o, (a, b)) in step(1.0).iter().zip(&step(-1.0)).enumerate() {
                        let (got, want) = (mid[o][1 + k], (a[0] - b[0]) / (2.0 * h));
                        assert!(got.is_finite() && want.is_finite(), "{m:?} {model:?} {o},{k}");
                        let gap = &mut fd_gap[model as usize];
                        *gap = gap.max((got - want).abs()); // nan-ok: both finite just above
                    }
                }
            }
        }
        eprintln!("worst against the dense solve {worst:.1e}, against differences {fd_gap:?}");
        // Measured 2.9e-15, and 9.4e-8 on the first two models; 9.1e-7 on the last, whose states
        // move by more: the differences' own error (`reltol / h` is 1e-5 of a state).
        assert!(fd_gap[0].max(fd_gap[1]) < 5e-7 && fd_gap[2] < 3e-6, "{fd_gap:?}");
    }

    /// A state that a later segment reads in its switch's function alone, as the threshold, is
    /// read: the crossing moves with it, and with it what the segment returns. Mutation: a
    /// switched call's captures not all marked.
    #[test]
    fn a_state_only_a_later_switch_reads_is_read() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        FORCE.with(|f| f.set(true));
        let _rec = begin();
        let k = |c: f64| Tr::from_f64(c);
        let grow = |u: &[Tr], _: &[Tr], _t: Tr, du: &mut [Tr]| {
            du[0] = k(0.1) * u[0];
            du[1] = k(-0.2) * u[1];
        };
        let u = [k(1.0) + Tr::eta(0, 0.1), k(1.0) + Tr::eta(1, 0.1)];
        let opts = OdeSolverOptions::default();
        let mut auto = OdeAutoSwitchState::default();
        let (h, _) = Tr::ode_segment(&grow, &u, (0.0, 1.0), &[], &[1.0], &[], &opts, &mut auto)
            .expect("records as a loop call");
        // The next segment starts from state 1; its rate halves where it falls below state 0.
        let sw = |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| {
            crate::ode::solver::note_switches(1);
            let g = u[0] - k(0.5) * p[0];
            let side = if u.len() > 2 { g + u[2] } else { g };
            let on = Tr::select_if(crate::sens::num::BranchCmp::Gt, side, k(0.0), k(1.0), k(0.5));
            du[0] = -(on * u[0]);
            du[1] = k(-0.1) * u[1];
            if du.len() > 2 {
                du[2] = g;
            }
        };
        let (p, start) = ([h[0].u[0]], [h[0].u[1], k(1.0)]);
        let (h, _) = Tr::ode_segment(&sw, &start, (1.0, 3.0), &p, &[3.0], &[], &opts, &mut auto)
            .expect("records as a loop call");
        let y = [h[0].u[0].reg()];
        let (found, switched) = rec(|r| {
            let of = |c: &CallKind| matches!(c, CallKind::Ode(s) if s.has_switches());
            let sites = call_sites(&r.code);
            let need = adjoint_needed(&r.code, r.n_regs as usize, &r.loops, &y, &sites);
            (need[&sites[0].0].clone(), r.loops.iter().any(of))
        });
        let _ = end(Some(y.to_vec()));
        assert!(switched, "the second segment watches its switch");
        assert_eq!(found, [true, true], "the first segment's states");
    }

    /// A guard that fails on the stages of a step no row of which is swapped, and which the driver
    /// takes again with the swaps, leaves the run valid: the values are those of the step recorded
    /// with the swaps from the start. The recording is made at another `η`, where nothing swaps. At
    /// this one the first step swaps (`60` below `1/(γh) + 1 = 41`): without it `u₀` comes out at 54
    /// in a stage, and the model's branch on it fails; with it no stage passes 1.22.
    ///
    /// Mutation, red here: the run's verdict not taken back with the discarded attempt.
    #[test]
    fn a_guard_that_fails_in_a_discarded_attempt_leaves_the_run() {
        use crate::ode::solver::OdeMethod as M;
        use crate::sens::linsolve::{Pivoting, Swaps};
        let h = 0.1;
        let run = |from: Swaps| {
            let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
            FORCE.with(|f| f.set(true));
            let level = Pivoting::set(from);
            let _rec = begin();
            let k = |c: f64| Tr::from_f64(c);
            let p = [Tr::eta(0, -2.0).exp()];
            let rhs = |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| {
                du[0] = -u[0] - k(50.0) * p[0] * u[1];
                du[1] = k(60.0) * p[0] * u[0] - u[1];
                if !Tr::guard_cmp(u[0], super::super::ir::Cc::Lt, k(4.0)) {
                    du[0] = k(0.0);
                }
            };
            let opts = OdeSolverOptions {
                reltol: 1e-4,
                abstol: 1e-6,
                initial_dt: h,
                method: M::Rodas4,
                ..Default::default()
            };
            let mut auto = OdeAutoSwitchState::default();
            let u = [k(1.0), k(1.0)];
            let (out, _) = Tr::ode_segment(&rhs, &u, (0.0, 2.0), &p, &[2.0], &[], &opts, &mut auto)
                .expect("records as a loop call");
            let rec = end(Some(out[0].u.iter().map(|x| x.reg()).collect())).expect("records");
            drop(level);
            super::super::ode_loop::SWAPPED.with(|c| c.set([0; 2]));
            let lay = Layout { n: 1, m: 0, th: false, wide: false, tan: 0 };
            let plan = rec.plan(lay, 1, 0).expect("plans");
            let fwd = plan.forward_kept(lay, &[0.0, 1.0], &[]).expect("the run completes");
            let lanes: Vec<f64> = (0..2).flat_map(|i| plan.kept_out(&fwd, i).to_vec()).collect();
            (lanes, super::super::ode_loop::SWAPPED.with(|c| c.get()))
        };
        let ((want, _), (got, some)) = (run(Swaps::Blocks), run(Swaps::None));
        assert!(some[1] > 0, "{some:?} swapped");
        for (x, y) in want.iter().zip(&got) {
            assert!(x.is_finite() && (x - y).abs() < 1e-12 * (1.0 + x.abs()), "{x} vs {y}");
        }
    }

    /// The derivatives' solves swap rows where a block of states that depend on each other does,
    /// not where the whole matrix does: against the step recorded with the whole matrix's swaps
    /// from the start, every value, lane and adjoint to the bit. Either two compartments exchange by
    /// their concentrations, the second a small volume (one block, regular down its diagonal, where
    /// partial pivoting takes the larger entry below it), or a state feeds a pair faster than it
    /// is lost (a block of its own, with nothing to swap with).
    ///
    /// Mutation, red here: the blocks' swaps taken with the whole matrix's.
    #[test]
    fn a_swap_of_the_whole_matrix_leaves_the_blocks_solves() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        use crate::ode::solver::OdeMethod as M;
        use crate::sens::linsolve::{Pivoting, Swaps};
        let first = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
        let run = |method: M, feeds: bool, lay: Layout, from: Swaps| {
            FORCE.with(|f| f.set(true));
            let level = Pivoting::set(from);
            let _rec = begin();
            let (e0, e1) = (Tr::eta(0, 0.1), Tr::eta(1, -0.2));
            let k = |c: f64| Tr::from_f64(c);
            let p = [k(30.0) * e0.exp(), k(3.0) * e1.exp()];
            let u = [k(1.0) + k(0.2) * e1, k(0.5), k(0.1)];
            let rhs = |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| {
                du[0] = -(p[1] * u[0]) / (k(1.0) + u[0]);
                if feeds {
                    du[1] = k(30.0) * p[0] * u[0] - p[1] * u[1] + k(0.3) * u[2];
                    du[2] = k(0.2) * u[1] - p[1] * u[2];
                } else {
                    du[0] = du[0] - p[1] * (u[0] - u[1]);
                    du[1] = k(30.0) * p[0] * (u[0] - u[1]);
                    du[2] = p[1] * u[0] * u[0] - k(0.5) * u[2];
                }
            };
            let opts =
                OdeSolverOptions { reltol: 1e-4, abstol: 1e-6, method, ..Default::default() };
            let mut auto = OdeAutoSwitchState::default();
            let (h, _) = Tr::ode_segment(&rhs, &u, (0.0, 2.0), &p, &[2.0], &[], &opts, &mut auto)
                .expect("records as a loop call");
            let rec = end(Some(h[0].u.iter().map(|x| x.reg()).collect())).expect("records");
            drop(level);
            super::super::ode_loop::SWAPPED.with(|c| c.set([0; 2]));
            let out = lanes_and_grads(rec, lay, 2);
            (out, super::super::ode_loop::SWAPPED.with(|c| c.get()))
        };
        for method in [M::Rosenbrock23, M::Rodas4, M::Rodas5P] {
            for feeds in [false, true] {
                for lay in [first, Layout { m: 3, ..first }] {
                    let at = format!("{method:?} feeds {feeds}");
                    let (want, none) = run(method, feeds, lay, Swaps::Value);
                    let (got, some) = run(method, feeds, lay, Swaps::None);
                    assert_eq!(none, [0; 2], "{at}: a block swaps");
                    assert!(some[0] > 0 && some[1] == 0, "{at}: {some:?} swapped");
                    let all = |(l, g): &(Vec<Vec<f64>>, Vec<Vec<f64>>)| {
                        l.iter().chain(g).flatten().copied().collect::<Vec<f64>>()
                    };
                    for (x, y) in all(&want).iter().zip(&all(&got)) {
                        assert!(x.is_finite(), "{at}");
                        assert_eq!(x.to_bits(), y.to_bits(), "{at}: {x} vs {y}");
                    }
                }
            }
        }
    }

    /// The swapping steps with a moving switch: the steps that locate the crossing are forced to
    /// one arm, and each has its own swapping twin. Against the dense solve on every lane and in
    /// the reverse.
    ///
    /// Mutations: `MethodBodies::swapping` always the unforced step -> the values differ; no
    /// rewind before a retaken attempt -> the reverse does.
    #[test]
    fn a_step_forced_to_a_switchs_arm_swaps_too() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        use crate::ode::solver::OdeMethod as M;
        use crate::sens::num::BranchCmp;
        let lay = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
        let mut worst = 0.0f64;
        for method in [M::Rosenbrock23, M::Rodas4, M::Rodas5P] {
            for thr in [0.9, 0.6, 0.3] {
                let run = |dense: bool| {
                    FORCE.with(|f| f.set(true));
                    crate::sens::linsolve::DENSE_SOLVE.with(|c| c.set(dense));
                    let _rec = begin();
                    let (e0, e1) = (Tr::eta(0, 0.1), Tr::eta(1, 0.1));
                    let k = |c: f64| Tr::from_f64(c);
                    let p = [k(40.0) * e0.exp(), e1.exp(), k(thr) * e1.exp()];
                    // At rest against the fast exchange, so that a retaken attempt is accepted.
                    let u = vec![k(1.0) + k(0.2) * e1, k(1.0) + k(0.2) * e1, k(0.0)];
                    let rhs = |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| {
                        let (g, wide) = (u[0] - p[2], u.len() > 3);
                        if !wide {
                            crate::ode::solver::note_switches(1);
                        }
                        let bias = if wide { u[3] } else { k(0.0) };
                        let r = Tr::select_if(BranchCmp::Gt, g + bias, k(0.0), k(1.0), k(3.0));
                        du[0] = -(k(0.4) * u[1]) - r * p[1] * u[0];
                        du[1] = k(100.0) * p[0] * (u[0] - u[1]);
                        du[2] = p[1] * u[0] * u[0] - k(0.5) * u[2];
                        if wide {
                            du[3] = g;
                        }
                    };
                    let opts = OdeSolverOptions {
                        reltol: 1e-4,
                        abstol: 1e-6,
                        method,
                        ..Default::default()
                    };
                    let mut auto = OdeAutoSwitchState::default();
                    let (h, _) =
                        Tr::ode_segment(&rhs, &u, (0.0, 3.0), &p, &[3.0], &[], &opts, &mut auto)
                            .expect("records as a loop call");
                    let rec = end(Some(h[0].u.iter().map(|x| x.reg()).collect())).expect("records");
                    crate::sens::linsolve::DENSE_SOLVE.with(|c| c.set(false));
                    super::super::ode_loop::FORCED_SWAPS.with(|c| c.set(0));
                    let out = lanes_and_grads(rec, lay, 2);
                    (out, super::super::ode_loop::FORCED_SWAPS.with(|c| c.get()))
                };
                let ((d, _), (b, forced)) = (run(true), run(false));
                assert!(forced > 0, "{method:?} {thr}: no forced step swapped");
                for (x, y) in d.0.iter().zip(&b.0) {
                    assert_eq!(x[0].to_bits(), y[0].to_bits(), "{method:?} {thr}");
                }
                let both = d.0.iter().chain(&d.1).flatten();
                for (x, y) in both.zip(b.0.iter().chain(&b.1).flatten()) {
                    assert!(x.is_finite() && y.is_finite(), "{method:?} {thr}: {x} vs {y}");
                    let gap = (x - y).abs() / (1.0 + x.abs());
                    worst = worst.max(gap); // nan-ok: both finite just above
                }
            }
        }
        eprintln!("worst forced gap {worst:.1e}");
        assert!(worst < 1e-12, "{worst:.1e}");
    }

    /// A moving switch (`u0`'s rate changes where `u0` crosses a threshold that depends on η1):
    /// the crossing time carries η1, the jump moves every state it reads by it, so every state of
    /// the chain carries η1 and the lanes still match the unpruned kernels bit for bit.
    #[test]
    fn a_moving_switch_adds_its_jump_to_the_directions() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        use crate::sens::num::BranchCmp;
        for m in METHODS {
            let run = |prune: bool| {
                NO_PRUNE.with(|f| f.set(!prune));
                FORCE.with(|f| f.set(true));
                let _rec = begin();
                let (e0, e1) = (Tr::eta(0, 0.1), Tr::eta(1, 0.1));
                let k = |c: f64| Tr::from_f64(c);
                let thr = k(0.6) * e1.exp();
                let u0 = vec![k(1.0) + k(0.2) * e0, k(0.0), k(0.0)];
                let rhs = move |u: &[Tr], _p: &[Tr], _t: Tr, du: &mut [Tr]| {
                    let n = 3;
                    let (g, bias) =
                        if u.len() > n { (u[0] - thr, u[n]) } else { (u[0] - thr, k(0.0)) };
                    if u.len() == n {
                        crate::ode::solver::note_switches(1);
                    }
                    let rate = Tr::select_if(BranchCmp::Gt, g + bias, k(0.0), k(0.2), k(0.8));
                    du[0] = -(rate * u[0]);
                    du[1] = k(0.5) * u[0] - k(0.5) * u[1];
                    du[2] = k(0.5) * u[1] - k(0.3) * u[2];
                    if u.len() > n {
                        du[n] = g;
                    }
                };
                let opts = OdeSolverOptions {
                    reltol: 1e-6,
                    abstol: 1e-9,
                    method: m,
                    ..Default::default()
                };
                let mut auto = OdeAutoSwitchState::default();
                let (hard, _) =
                    Tr::ode_segment(&rhs, &u0, (0.0, 4.0), &[], &[4.0], &[], &opts, &mut auto)
                        .expect("records as a loop call");
                let y: Vec<u32> = hard[0].u.iter().map(|x| x.reg()).collect();
                let rec = end(Some(y)).expect("records");
                NO_PRUNE.with(|f| f.set(false));
                rec
            };
            let rec = run(true);
            assert_eq!(
                dirs_of(&rec, 2),
                vec![vec![0, 1], vec![0, 1], vec![0, 1]],
                "{m:?}: the crossing time moves every state"
            );
            let lay = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
            assert_eq!(lanes_and_grads(run(false), lay, 2), lanes_and_grads(rec, lay, 2), "{m:?}");
        }
    }

    /// A moving switch moves only the states its arms differ on, and those downstream of them:
    /// `u3` (a state of its own, no η in its start or its rate) is not touched by the crossing,
    /// so it carries no direction although the crossing time carries both; `u4` reads `u1`, so
    /// the crossing moves it. The lanes and gradients match the unpruned kernels bit for bit
    /// (they keep the pass-through too: it is the recorded jump's structure, not a lane
    /// mask), and the state outside the switch's reach has no lane (the unpruned `u3` lanes are
    /// zero too). Mutation: every state moved (the arms' registers not compared, or the
    /// closure over the right-hand side's dependencies taking all) leaves `u3` carrying both.
    #[test]
    fn a_switch_moves_only_the_states_its_arms_differ_on() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        use crate::sens::num::BranchCmp;
        for m in METHODS {
            let run = |prune: bool| {
                NO_PRUNE.with(|f| f.set(!prune));
                FORCE.with(|f| f.set(true));
                let _rec = begin();
                let (e0, e1) = (Tr::eta(0, 0.1), Tr::eta(1, 0.1));
                let k = |c: f64| Tr::from_f64(c);
                let thr = k(0.6) * e1.exp();
                let u0 = vec![k(1.0) + k(0.2) * e0, k(0.0), k(0.0), k(2.0), k(0.0)];
                let rhs = move |u: &[Tr], _p: &[Tr], _t: Tr, du: &mut [Tr]| {
                    let n = 5;
                    let (g, bias) =
                        if u.len() > n { (u[0] - thr, u[n]) } else { (u[0] - thr, k(0.0)) };
                    if u.len() == n {
                        crate::ode::solver::note_switches(1);
                    }
                    let rate = Tr::select_if(BranchCmp::Gt, g + bias, k(0.0), k(0.2), k(0.8));
                    du[0] = -(rate * u[0]);
                    du[1] = k(0.5) * u[0] - k(0.5) * u[1];
                    du[2] = k(0.5) * u[1] - k(0.3) * u[2];
                    du[3] = -(k(0.4) * u[3]);
                    du[4] = k(0.5) * u[1] + k(0.1) * u[3] - k(0.3) * u[4];
                    if u.len() > n {
                        du[n] = g;
                    }
                };
                let opts = OdeSolverOptions {
                    reltol: 1e-6,
                    abstol: 1e-9,
                    method: m,
                    ..Default::default()
                };
                let mut auto = OdeAutoSwitchState::default();
                let (hard, _) =
                    Tr::ode_segment(&rhs, &u0, (0.0, 4.0), &[], &[4.0], &[], &opts, &mut auto)
                        .expect("records as a loop call");
                let y: Vec<u32> = hard[0].u.iter().map(|x| x.reg()).collect();
                let rec = end(Some(y)).expect("records");
                NO_PRUNE.with(|f| f.set(false));
                rec
            };
            let rec = run(true);
            let both = vec![0, 1];
            assert_eq!(
                dirs_of(&rec, 2),
                vec![both.clone(), both.clone(), both.clone(), vec![], both],
                "{m:?}: the crossing moves the chain, not the state of its own"
            );
            let lay = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
            let (pruned, dense) =
                (lanes_and_grads(rec, lay, 2), lanes_and_grads(run(false), lay, 2));
            assert_eq!(pruned, dense, "{m:?}");
            assert!(dense.0[3][1..].iter().all(|&x| x == 0.0), "{m:?}: u3 has no lane");
            assert!(dense.0[2][1] != 0.0 && dense.0[4][1] != 0.0);
        }
    }

    /// The dose cycle of `coupled`'s system at steady state: `u0` dosed by an amount carrying η0,
    /// `u2`'s elimination carrying η1. `None` as the call kind would be a failed recording.
    fn steady(method: crate::ode::solver::OdeMethod) -> Recording {
        FORCE.with(|f| f.set(true));
        let _rec = begin();
        let (e0, e1) = (Tr::eta(0, 0.1), Tr::eta(1, 0.1));
        let k = |c: f64| Tr::from_f64(c);
        let (dose, p) = (k(2.0) * e0.exp(), [k(0.5) * e1.exp()]);
        let rhs = |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| {
            du[0] = -(k(0.5) * u[0]);
            du[1] = k(0.5) * u[0] - k(0.5) * u[1];
            du[2] = k(0.5) * u[1] - p[0] * u[2] / (k(1.0) + u[2]) - k(0.3) * u[2];
        };
        let opts = OdeSolverOptions { reltol: 1e-8, abstol: 1e-10, method, ..Default::default() };
        let cycle = |u: &[Tr]| -> Option<Vec<Tr>> {
            let mut u = u.to_vec();
            u[0] = u[0] + dose;
            let mut auto = OdeAutoSwitchState::default();
            let (hard, _) =
                Tr::ode_segment(&rhs, &u, (0.0, 6.0), &p, &[6.0], &[], &opts, &mut auto)?;
            Some(hard[0].u.clone())
        };
        let solve: Box<super::super::SolveFn> = Box::new(|maps| {
            let mut u = vec![0.0; 3];
            for _ in 0..200 {
                u = maps[0](&u)?;
            }
            Some((u, super::super::Found::Fixed(0)))
        });
        let maps: [&dyn Fn(&[Tr]) -> Option<Vec<Tr>>; 1] = [&cycle];
        let y = super::super::record_fixed(3, &[], &[0.0; 3], &maps, solve).expect("records");
        end(Some(y.iter().map(|x| x.reg()).collect())).expect("records")
    }

    /// A steady-state dose prunes as any other: the state the cycle repeats carries the
    /// directions the cycle gives it (`u0` and `u1` η0 alone, `u2` both), in the call's outputs
    /// and in the segment inside the cycle, and the lanes and gradients are the unpruned
    /// kernels', every stepper, to second order. Measured worst relative difference 0 (bit for
    /// bit) on Linux; the bound leaves round-off for another libm. Mutations: every coordinate
    /// starting over all directions leaves the segment dense; stopping after the first recording
    /// drops `u2`'s η0 lane, which only reaches it through the state the cycle starts from.
    #[test]
    fn a_steady_state_dose_prunes_its_cycle() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        let first = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
        for m in METHODS {
            let rec = steady(m);
            let want = vec![vec![0], vec![0], vec![0, 1]];
            let as_ix = |d: &[super::super::DirMask]| -> Vec<Vec<usize>> {
                d.iter().map(|m| (0..2).filter(|&k| m.has(k)).collect()).collect()
            };
            let mut seen = (0, 0);
            for c in &rec.loops {
                match c {
                    CallKind::Ode(s) => {
                        seen.0 += 1;
                        assert_eq!(as_ix(s.state_dirs()), want, "{m:?}: the cycle's segment");
                    }
                    CallKind::Fixed(_) => {
                        seen.1 += 1;
                        assert_eq!(as_ix(c.state_dirs()), want, "{m:?}: the call");
                    }
                    _ => panic!("no other call"),
                }
            }
            assert_eq!(seen, (1, 1), "{m:?}: one cycle, recorded once in the end");
            let mut worst = 0.0f64;
            for lay in [first, Layout { m: 3, ..first }] {
                let run = |prune: bool| {
                    NO_PRUNE.with(|f| f.set(!prune));
                    let rec = steady(m);
                    NO_PRUNE.with(|f| f.set(false));
                    lanes_and_grads(rec, lay, 2)
                };
                let (dense, pruned) = (run(false), run(true));
                assert!(dense.0[2][1] != 0.0 && dense.0[2][2] != 0.0, "both reach the last");
                assert!(dense.0[0][2] == 0.0 && dense.0[1][2] == 0.0, "η1 reaches neither");
                let flat = |r: &(Vec<Vec<f64>>, Vec<Vec<f64>>)| -> Vec<f64> {
                    r.0.iter().chain(&r.1).flatten().copied().collect()
                };
                for (x, y) in flat(&dense).iter().zip(&flat(&pruned)) {
                    assert!(x.is_finite() && y.is_finite());
                    worst = worst.max((x - y).abs() / (1.0 + x.abs()));
                }
            }
            eprintln!("steady state, pruned vs unpruned, {m:?}: {worst:e}");
            assert!(worst < 1e-13, "{m:?}: {worst:e}");
        }
    }

    /// The jump at a moving switch reaches the states downstream of the one whose rate changes,
    /// although their own rates are the same on both arms: to second order the crossing moves
    /// them, so a jump that leaves them where they were (`moved_by_switch` without its closure)
    /// gives a wrong second derivative and an exact first one. The packed second-order lanes of
    /// `u1` (which reads the switched `u0`) and `u2` (which reads `u1` only) against central
    /// differences of the first-order lanes.
    #[test]
    fn a_switch_moves_the_states_downstream_of_it_to_second_order() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        use crate::sens::num::BranchCmp;
        let lanes = |lay: Layout, eta: [f64; 2]| -> Vec<Vec<f64>> {
            let _rec = begin();
            let (e0, e1) = (Tr::eta(0, eta[0]), Tr::eta(1, eta[1]));
            let k = |c: f64| Tr::from_f64(c);
            let thr = k(0.6) * e1.exp();
            let u0 = vec![k(1.0) + k(0.2) * e0, k(0.0), k(0.0)];
            let rhs = move |u: &[Tr], _p: &[Tr], _t: Tr, du: &mut [Tr]| {
                let n = 3;
                let (g, bias) = (u[0] - thr, if u.len() > n { u[n] } else { k(0.0) });
                if u.len() == n {
                    crate::ode::solver::note_switches(1);
                }
                let rate = Tr::select_if(BranchCmp::Gt, g + bias, k(0.0), k(0.2), k(0.8));
                du[0] = -(rate * u[0]);
                du[1] = k(0.5) * u[0] - k(0.5) * u[1];
                du[2] = k(0.5) * u[1] - k(0.3) * u[2];
                if u.len() > n {
                    du[n] = g;
                }
            };
            let opts = OdeSolverOptions {
                reltol: 1e-11,
                abstol: 1e-13,
                method: crate::ode::solver::OdeMethod::Rk45,
                ..Default::default()
            };
            let mut auto = OdeAutoSwitchState::default();
            let (hard, _) =
                Tr::ode_segment(&rhs, &u0, (0.0, 6.0), &[], &[6.0], &[], &opts, &mut auto)
                    .expect("records as a loop call");
            let y: Vec<u32> = hard[0].u.iter().map(|x| x.reg()).collect();
            let plan = end(Some(y)).expect("records").plan(lay, 2, 0).expect("plans");
            let l = lay.lanes();
            let mut u = vec![0.0; 2 * l];
            for k in 0..2 {
                u[k * l] = eta[k];
                u[k * l + 1 + k] = 1.0;
            }
            let fwd = plan.forward_kept(lay, &u, &[]).expect("runs");
            (0..3).map(|i| plan.kept_out(&fwd, i).to_vec()).collect()
        };
        let first = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
        let (at, h) = ([0.1, 0.1], 1e-4);
        let exact = lanes(Layout { m: 3, ..first }, at);
        let mut worst = 0.0f64;
        for l in 0..2 {
            let shifted = |s: f64| {
                lanes(first, std::array::from_fn(|k| at[k] + if k == l { s } else { 0.0 }))
            };
            let (hi, lo) = (shifted(h), shifted(-h));
            for i in 0..3 {
                for k in l..2 {
                    // The packed payload: (0,0), (1,0), (1,1).
                    let got = exact[i][3 + k * (k + 1) / 2 + l];
                    let fd = (hi[i][1 + k] - lo[i][1 + k]) / (2.0 * h);
                    eprintln!("∂²u{i}/∂η{k}∂η{l}: {got:.6e} vs {fd:.6e}");
                    assert!(got.is_finite() && fd.is_finite());
                    worst = worst.max((got - fd).abs());
                }
            }
        }
        eprintln!("second derivatives past a moving switch vs differences: {worst:e}");
        assert!(exact[2][5].abs() > 1e-3, "the crossing bends the last state: {}", exact[2][5]);
        assert!(worst < 1e-5, "{worst:e}");
    }

    /// Two independent compartments with a dose between two segments: `a` decays at a rate
    /// carrying η0 and is dosed by an amount carrying `dose_eta`, `b` decays at a rate carrying
    /// η1. The second segment's states carry what reaches them: `b` η1 alone whatever the dose,
    /// `a` η0 and the dose's.
    fn dosed(method: crate::ode::solver::OdeMethod, dose_eta: bool) -> Recording {
        FORCE.with(|f| f.set(true));
        let _rec = begin();
        let (e0, e1) = (Tr::eta(0, 0.1), Tr::eta(1, 0.1));
        let k = |c: f64| Tr::from_f64(c);
        let p = [k(0.5) * e0.exp(), k(0.3) * e1.exp()];
        let mut u = vec![k(1.0), k(2.0)];
        let rhs = |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| {
            du[0] = -(p[0] * u[0]);
            du[1] = -(p[1] * u[1]);
        };
        let opts = OdeSolverOptions { reltol: 1e-6, abstol: 1e-9, method, ..Default::default() };
        let mut auto = OdeAutoSwitchState::default();
        for s in 0..3 {
            let span = (4.0 * s as f64, 4.0 * (s + 1) as f64);
            let (hard, _) = Tr::ode_segment(&rhs, &u, span, &p, &[span.1], &[], &opts, &mut auto)
                .expect("records as a loop call");
            u = hard[0].u.clone();
            if s == 0 {
                // A dose into `a` (its amount carries η1 when asked).
                u[0] = u[0] + if dose_eta { k(1.0) * e1.exp() } else { k(1.0) };
            }
        }
        end(Some(u.iter().map(|x| x.reg()).collect())).expect("records")
    }

    fn dirs_of_call(rec: &Recording, call: usize, n_eta: usize) -> Vec<Vec<usize>> {
        let Some(CallKind::Ode(spec)) = rec.loops.get(call) else { panic!("an ODE call") };
        spec.state_dirs().iter().map(|m| (0..n_eta).filter(|&k| m.has(k)).collect()).collect()
    }

    /// A dose adds the directions of its own compartment and amount, and the states it does not
    /// touch stay pruned across the dose boundary (each segment's masks follow the actual reach,
    /// not the union of the earlier segments'). Mutation: the loop outputs taking the union of
    /// the call's inputs (the old walk) makes every later state carry both directions.
    #[test]
    fn a_dose_adds_only_its_compartments_directions_to_later_segments() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        for m in METHODS {
            let plain = dosed(m, false);
            for call in 0..3 {
                assert_eq!(
                    dirs_of_call(&plain, call, 2),
                    vec![vec![0], vec![1]],
                    "{m:?} segment {call}"
                );
            }
            let with_eta = dosed(m, true);
            assert_eq!(dirs_of_call(&with_eta, 0, 2), vec![vec![0], vec![1]], "{m:?}");
            for call in 1..3 {
                assert_eq!(
                    dirs_of_call(&with_eta, call, 2),
                    vec![vec![0, 1], vec![1]],
                    "{m:?} segment {call}"
                );
            }
        }
    }

    /// The per-segment masks give the unpruned kernels' lanes and gradients bit for bit.
    #[test]
    fn a_dosed_subject_matches_the_unpruned_kernels() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        let first = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
        let packed = Layout { m: 3, ..first };
        for m in METHODS {
            for lay in [first, packed] {
                let run = |prune: bool| {
                    NO_PRUNE.with(|f| f.set(!prune));
                    let rec = dosed(m, true);
                    NO_PRUNE.with(|f| f.set(false));
                    lanes_and_grads(rec, lay, 2)
                };
                assert_eq!(run(false), run(true), "{m:?} {lay:?}");
            }
        }
    }

    /// The bytes a kept forward of `rec` keeps for its reverse at `lay`.
    fn log_lane_bytes(rec: Recording, lay: Layout) -> usize {
        use super::super::CallLog;
        let plan = rec.plan(lay, 2, 0).expect("plans");
        let l = lay.lanes();
        let mut u = vec![0.0; 2 * l];
        for k in 0..2 {
            u[k * l] = 0.1;
            u[k * l + 1 + k] = 1.0;
        }
        let fwd = plan.forward_kept(lay, &u, &[]).expect("runs");
        fwd.logs.iter().map(|c| if let CallLog::Ode(lg) = c { lg.tape_bytes() } else { 0 }).sum()
    }

    /// A tape holds the lanes that can be nonzero: where a state carries one direction of two, that
    /// lane and the value, not every lane. The derivatives are the unpruned run's bit for bit and
    /// the pruned tape is smaller, at the first-order and the packed second-order layout.
    /// Each state meets a parameter: one that meets constants alone is nothing a reverse reads.
    /// Mutation: a body's kernels folded with every input dense give equal bytes.
    #[test]
    fn a_pruned_run_keeps_only_the_live_lanes_in_its_log() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        let first = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
        for m in METHODS {
            for lay in [first, Layout { m: 3, ..first }] {
                let run = |prune: bool| {
                    NO_PRUNE.with(|f| f.set(!prune));
                    let rec = dosed(m, false);
                    let again = dosed(m, false);
                    NO_PRUNE.with(|f| f.set(false));
                    (log_lane_bytes(again, lay), lanes_and_grads(rec, lay, 2))
                };
                let (dense, pruned) = (run(false), run(true));
                assert_eq!(dense.1, pruned.1, "{m:?} {lay:?}");
                assert!(pruned.0 < dense.0, "{m:?} {lay:?}: {} vs {}", pruned.0, dense.0);
                eprintln!("log lanes {m:?} {lay:?}: {} -> {} bytes", dense.0, pruned.0);
            }
        }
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

    /// The report's lines, with the byte estimate taken per layout over the saved lanes: at a
    /// first-order layout (`n = 2`, 3 lanes) a state loses 2/3 of a lane of 3; at a packed
    /// second-order one (`n = 2, m = 3`, 6 lanes) 2/3 + 4/3 of 6; at a contracted one
    /// (`th`, `m = 1`, 4 lanes) 2/3 of 4.
    #[test]
    fn the_report_states_what_was_counted() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        let rec = chain(&[0, 1, 2]);
        let p = count(&rec);
        let first = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
        let packed = Layout { m: 3, ..first };
        let th = Layout { m: 1, th: true, ..first };
        assert!((layout_share(&p, first) - 2.0 / 9.0).abs() < 1e-12);
        assert!((layout_share(&p, packed) - 2.0 / 18.0 - 4.0 / 18.0).abs() < 1e-12);
        assert!((layout_share(&p, th) - 2.0 / 12.0).abs() < 1e-12);
        // A tangent block repeats the base block, so the share is the base block's.
        assert_eq!(layout_share(&p, Layout { tan: 2, ..packed }), layout_share(&p, packed));
        assert_eq!(layout_share(&p, Layout::F64), 0.0);
        FORCE.with(|f| f.set(true));
        note_run(first, 3, 9, 900, 1000);
        note_run(packed, 6, 3, 1800, 3000);
        let lane_bytes = HashMap::from([(first, 900), (packed, 1800)]);
        let r = Runs { n: 2, steps: vec![9, 3], bytes: 4000, max_bytes: 3000, l: 6, lane_bytes };
        let l = lines(&p, Some(&r));
        assert_eq!(l.len(), 3);
        assert!(l[0].contains("1 calls, 3.0 states/call (max 3), 2 eta axes"), "{}", l[0]);
        assert!(l[0].contains("Jacobian density 56%") && !l[0].contains("not counted"), "{}", l[0]);
        assert!(l[1].contains("first order 2 of 6 (33.3%)"), "{}", l[1]);
        assert!(l[1].contains("second order 4 of 9 (44.4%)"), "{}", l[1]);
        // Steps sorted [3, 9]: the median is the upper middle, the maximum 9. Removable bytes
        // 900 · 2/9 + 1800 · 1/3 = 800 of 2700 (29.6%), 400 per run.
        assert!(l[2].contains("2 logged, 6 lanes/state, steps median 9 max 9, log"), "{}", l[2]);
        assert!(l[2].contains("log bytes mean 2000 max 3000"), "{}", l[2]);
        assert!(l[2].contains("saved-lane bytes mean 1350"), "{}", l[2]);
        assert!(l[2].contains("estimated removable 29.6% of them (400 bytes/run)"), "{}", l[2]);
        // Step counts kept for fewer runs than were logged are said to be.
        let short = Runs { n: 3, ..r };
        assert!(lines(&p, Some(&short))[2].contains("max 9 (of the first 2 runs)"));
        assert_eq!(lines(&p, None).len(), 2);
        // A skipped call is reported.
        let skipped = lines(&Plans { skipped: 2, ..p }, None);
        assert!(skipped[0].contains(", 2 calls not counted"), "{}", skipped[0]);
        let g = RUNS.lock().unwrap_or_else(PoisonError::into_inner);
        let kept = g.as_ref().expect("runs were noted");
        assert!(kept.steps.contains(&9) && kept.steps.contains(&3) && kept.l >= 6);
        assert!(kept.lane_bytes.get(&packed).is_some_and(|&b| b >= 1800));
    }

    /// A parameter feeding a rate carries no η direction, so only η0 (the first state's initial
    /// value) has lanes, all of them reachable; scaling the outputs after the call changes no
    /// count.
    #[test]
    fn a_parameter_rate_and_trailing_instructions_leave_the_counts() {
        let p = count(&chain_with(&[0, 1, 2], true, true, 1));
        assert_eq!((p.calls, p.states), (1, 3));
        assert_eq!((p.dense1, p.reach1), (3, 3));
        assert_eq!((p.dense2, p.reach2), (3, 3));
        assert_eq!((p.adj_states, p.adj_needed), (3, 3));
        // Only the middle state observed, through a trailing scale: the last has no adjoint.
        let p = count(&chain_with(&[1], true, true, 1));
        assert_eq!((p.adj_states, p.adj_needed), (3, 2));
    }

    /// No recorded call, no counts: a body without an ODE call adds nothing.
    #[test]
    fn a_recording_without_a_call_counts_nothing() {
        let p = counts(&[], 0, &[], &[], &[], 3);
        assert_eq!((p.calls, p.states, p.q, p.dense1, p.adj_states), (0, 0, 3, 0, 0));
    }

    /// A call whose arguments do not match its inputs is not counted, and says so; its
    /// outputs then carry the union of its arguments' directions and every argument is taken
    /// as needed.
    #[test]
    fn a_call_that_cannot_be_counted_is_skipped() {
        let rec = chain(&[0, 1, 2]);
        let at = rec.code.iter().position(|f| matches!(f, Flat::LoopArg { .. })).unwrap();
        let mut code = rec.code.clone();
        code.remove(at);
        let p = counts(&code, rec.n_regs as usize, &rec.eta_regs, &rec.loops, &rec.outs, 2);
        assert_eq!((p.calls, p.skipped, p.states), (0, 1, 0));
    }

    /// Degenerate shares: nothing counted is 0%, not a division by zero.
    #[test]
    fn a_share_of_nothing_is_zero() {
        assert_eq!(pct(0, 0), 0.0);
        assert_eq!(pct(1, 4), 25.0);
        let r = Runs::default();
        let l = lines(&Plans { calls: 1, states: 1, max_states: 1, ..Plans::default() }, Some(&r));
        assert!(l[2].contains("0 logged, 0 lanes/state"), "{}", l[2]);
        assert!(l[2].contains("estimated removable 0.0% of them"), "{}", l[2]);
        assert_eq!(
            layout_share(&Plans::default(), Layout { n: 2, m: 3, th: false, wide: false, tan: 0 }),
            0.0
        );
    }

    /// Planning an ODE recording adds its call to the totals once, however often its structure
    /// is planned; running the plan logs a run; and the report (through the profile hook the
    /// CLI calls) prints them and clears the totals.
    #[test]
    fn planning_and_running_a_recording_feeds_the_totals() {
        let _g = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        let calls = || PLANS.lock().unwrap().as_ref().map_or(0, |p| p.calls);
        let runs = || RUNS.lock().unwrap().as_ref().map_or(0, |r| r.n);
        FORCE.with(|f| f.set(true));
        report();
        assert_eq!((calls(), runs()), (0, 0), "a report clears the totals");
        let rec = chain(&[0, 1, 2]);
        let p = count(&rec);
        analyse(&rec.code, rec.n_regs as usize, &rec.eta_regs, &rec.loops, &rec.outs, 2);
        assert_eq!(calls(), 1, "a structure is counted once");
        analyse(&rec.code, rec.n_regs as usize, &rec.eta_regs, &rec.loops, &rec.outs, 2);
        assert_eq!(calls(), 1, "and not again");
        assert_eq!(PLANS.lock().unwrap().as_ref().map(|t| t.reach2), Some(p.reach2));
        report();
        assert_eq!(calls(), 0);
        let l1 = super::super::Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
        let plan = rec.plan(l1, 2, 0).expect("plans");
        let l = l1.lanes();
        let mut u = vec![0.0; 2 * l];
        for k in 0..2 {
            u[k * l] = 0.1;
            u[k * l + 1 + k] = 1.0;
        }
        plan.forward_kept(l1, &u, &[]).expect("runs");
        assert!(runs() > 0, "a logged run is noted");
        {
            let g = RUNS.lock().unwrap();
            let r = g.as_ref().unwrap();
            assert!(r.steps.iter().any(|&s| s > 0), "the run took steps");
            assert!(r.lane_bytes.get(&l1).is_some_and(|&b| b > 0), "at its layout");
        }
        crate::pk::event_driven::profile_report();
        assert_eq!(runs(), 0, "the profile hook reports and clears");
    }
}
