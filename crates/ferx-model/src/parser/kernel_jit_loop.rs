//! ODE segments in a compiled recording (#2786).
//!
//! An adaptive integration cannot be recorded as straight-line code: how many steps it takes,
//! and how long each is, depend on the values. So a segment the recording meets becomes a
//! **loop call**. Its step is recorded once as code — each stepper's *start* (RK45's `k1`, a
//! Rosenbrock Jacobian) and *step* (the stages over `dt`), plus the right-hand side alone for
//! the driver's stiffness probes — over fresh variables for the state, the stepper's carried
//! state, `t` and `dt`, reading the outer recording's values as captures. At run time the
//! unchanged adaptive driver (`ode::solver`) runs at `f64` over steppers that run those bodies
//! at the plan's layout: every decision is the driver's, on the value lane of the carried state,
//! read in place by the definitions the `f64` steppers' own reads call
//! ([`sol::CarriedLayout`]); every derivative lane rides beside it in the same slots, and a
//! continuous-extension read-out is taken per lane by the same definitions (it is linear in the
//! lanes).
//!
//! A segment of a model with moving switches (#2649) records more bodies: the switch functions
//! alone, `[u, t] → g`, for the driver's event location on values; per method and switch side a
//! step with that switch's arm forced, which the steps locating a crossing take; and per switch
//! and side the **jump** at a crossing, `[u, t] → u⁺`: the state carried through the crossing to
//! the other arm by flows of a value-zero duration whose derivatives are those of the crossing
//! time, so every lane, of every order the layout carries, jumps exactly (`jump_tr`). The
//! values do not move.
use super::*;
use crate::ode::solver::{self as sol, OdeMethod, OdeSolverOptions, StepClock};
use crate::ode::SolPointG;
use std::cell::RefCell;
use std::rc::Rc;

/// A recorded body: a chunk program over `[vars…, captures…]` → `[outputs…, guard]`.
pub struct LoopBody {
    prog: Arc<ChunkProgram>,
    lits: Box<[f64]>,
    n_vars: usize,
    /// Each of the program's capture inputs, as an index into the call's capture list.
    caps: Vec<usize>,
    n_out: usize,
    /// Whether the body took a branch, so its last output is the guard.
    guarded: bool,
    /// Per variable whether an instruction of the body reads it (#3078). A variable it does
    /// not read cannot move what it computes, so a log need not keep it; one it only passes
    /// through to an output ([`Self::copy_of`]) moves that output alone, its reverse carrying
    /// the output's adjoint back unchanged.
    reads: Box<[bool]>,
    /// Per output the variable it is, when the body passes that variable through unchanged.
    copy_of: Box<[Option<u32>]>,
    /// Per output the inputs (variables, then captures, as a bitset over the body's inputs) its
    /// value can depend on: the body's structural Jacobian, for the counts diagnostic
    /// (`reach::out_deps`). Recorded for the right-hand side alone, and only while the
    /// diagnostic is on; empty otherwise.
    deps: Box<[Box<[u64]>]>,
}

/// A method's step as bodies: `start` and `step`, `[u, carried, t, dt] → carried`, and
/// `accept`, `[carried] → [carried, u_new]` (the stepper's own accept: RK45's `k7 → k1`).
pub struct MethodBodies {
    method: OdeMethod,
    /// The carried state's length.
    c: usize,
    /// Where the driver's reads sit in the carried state.
    cl: sol::CarriedLayout,
    start: LoopBody,
    step: LoopBody,
    accept: LoopBody,
    /// The step with switch `k`'s arm forced to its side `pos`, at `2k + pos` (#2649): the
    /// steps that locate a crossing integrate the field on the arm before it throughout.
    forced: Vec<LoopBody>,
}

/// One ODE segment of a recording.
pub struct LoopSpec {
    n: usize,
    n_caps: usize,
    /// `[u, t] → f(u, t)`.
    rhs: LoopBody,
    /// Per method its bodies.
    methods: Vec<MethodBodies>,
    t_span: (f64, f64),
    /// The span's ends as captures, when they depend on the inputs (a lagged arrival, a
    /// window's end): the run reads them there instead of `t_span`.
    span_caps: [Option<usize>; 2],
    /// The last `saveat` time is the span's end: it moves with it.
    end_save: bool,
    saveat: Vec<f64>,
    interp_at: Vec<f64>,
    opts: OdeSolverOptions,
    /// The solver override `opts` were resolved under: a phase of the fit that arms another
    /// (a final inner loop or covariance step at tighter tolerances) must not run this call.
    ov: Option<sol::OdeSolverOverride>,
    /// The moving switches' functions, `[u, t] → g`, run at the value layout (#2649).
    sw_g: Option<LoopBody>,
    /// Per switch `k` and side, at `2k + pos`, the jump `[u, t] → u⁺` ([`jump_tr`]).
    jumps: Vec<LoopBody>,
    /// The bodies' index tables, built at the first layout resolved ([`LoopKernels::resolve`]).
    tables: OnceLock<Arc<LoopTables>>,
    /// Per state the η directions it can carry, at any time of the span (`StateLanes`).
    state_dirs: Vec<DirMask>,
}

/// A right-hand side's structure: per state the states, and the captures, its derivative reads.
pub(super) type RhsStructure = (Vec<Vec<usize>>, Vec<Vec<usize>>);

impl LoopSpec {
    /// The right-hand side's structure for the counts diagnostic: the states each state's
    /// derivative depends on, and the captures it depends on (indices into the call's captures).
    /// `None` unless the diagnostic is on.
    pub(super) fn rhs_structure(&self) -> Option<RhsStructure> {
        let b = &self.rhs;
        if b.deps.len() < self.n {
            return None;
        }
        let bit = |d: &[u64], j: usize| d[j / 64] >> (j % 64) & 1 == 1;
        let states = (0..self.n).map(|i| (0..self.n).filter(|&j| bit(&b.deps[i], j)).collect());
        let caps = (0..self.n).map(|i| {
            // Inputs are the variables (`n` states, then the clock), then the captures.
            (0..b.caps.len())
                .filter(|&c| bit(&b.deps[i], b.n_vars + c))
                .map(|c| b.caps[c])
                .collect()
        });
        Some((states.collect(), caps.collect()))
    }
    /// Per state the η directions it can carry over the span.
    pub(super) fn state_dirs(&self) -> &[DirMask] {
        &self.state_dirs
    }
    /// The states the call carries.
    pub(super) fn n_state(&self) -> usize {
        self.n
    }
    /// Whether the call has moving switches, whose jumps the diagnostic does not follow.
    pub(super) fn has_switches(&self) -> bool {
        self.sw_g.is_some()
    }
    /// The captures the span's ends depend on.
    pub(super) fn span_captures(&self) -> impl Iterator<Item = usize> + '_ {
        self.span_caps.iter().flatten().copied()
    }
    /// Outputs: every state component at each `saveat` time, then at each `interp_at` time.
    pub fn n_out(&self) -> usize {
        self.n * (self.saveat.len() + self.interp_at.len())
    }
    pub fn n_in(&self) -> usize {
        self.n + self.n_caps
    }
}

#[cfg(test)]
impl LoopSpec {
    /// Each method's step body (`[u, carried, t, dt] → carried`), for the lane-loop prototype's
    /// measurements (#3080).
    pub(super) fn step_programs(&self) -> Vec<(OdeMethod, Arc<ChunkProgram>)> {
        self.methods.iter().map(|m| (m.method, m.step.prog.clone())).collect()
    }
    /// The right-hand side body, `[u, t] → f(u, t)`.
    pub(super) fn rhs_program(&self) -> Arc<ChunkProgram> {
        self.rhs.prog.clone()
    }
}

/// The methods the driver may ask for under `opts`.
fn methods_for(opts: &OdeSolverOptions) -> Vec<OdeMethod> {
    let mut m = vec![OdeMethod::EXPLICIT_FALLBACK];
    match opts.method {
        OdeMethod::Auto => m.push(crate::ode::stiffness::stiff_method_for(opts)),
        OdeMethod::Linear | OdeMethod::Rk45 => {}
        other => m.push(other),
    }
    m.dedup();
    m
}

/// Chord steps [`jump_tr`] takes for the crossing time: its error is then `O(|Δp|⁵)`, so its
/// derivatives are exact through fourth order, the highest a recording reads, as the flows'
/// are (`rk4_dual`).
const JUMP_CHORD_STEPS: usize = 4;

/// `rhs`'s field at `(u, t)` with switch `k` of `n_sw` forced to the arm of its side `pos`
/// (#2649), through the switch program (`ode_switch::instrument`); returns the switch's
/// function there.
#[allow(clippy::too_many_arguments)]
fn forced_field(
    rhs: &dyn Fn(&[Tr], &[Tr], Tr, &mut [Tr]), u: &[Tr], params: &[Tr], t: Tr, k: usize,
    n_sw: usize, pos: bool, du: &mut [Tr],
) -> Tr {
    let n = u.len();
    let bias = if pos { sol::SWITCH_FORCE } else { -sol::SWITCH_FORCE };
    let mut ue = u.to_vec();
    ue.extend((0..n_sw).map(|j| Tr::k(if j == k { bias } else { 0.0 })));
    let mut d = vec![Tr::k(0.0); n + n_sw];
    rhs(&ue, params, t, &mut d);
    du[..n].copy_from_slice(&d[..n]);
    d[n + k]
}

/// The state just past moving switch `k` of `n_sw` (#2649), crossed at `(u, t)` from the side
/// where its function `g` is positive when `pos`, over `rhs`'s switch program (`u` longer
/// than the states, `ode_switch::instrument`).
///
/// With `f⁻`/`f⁺` the field on the arm before/after, the crossing time `t + δ(p)` solves
/// `G(δ) = g(φ⁻_δ(u), t + δ) = 0`, `φ⁻` the flow of `f⁻`. Its value is `0` (the driver ended the
/// step there); its derivatives are [`JUMP_CHORD_STEPS`] chord steps from `0` with the exact
/// slope `ġ = ∇g·f⁻ + ∂g/∂t` there, a recorded tangent of the program, each reading `G` at
/// the last and gaining one order. The state past the crossing at the same
/// time `t` is `φ⁺_{−δ}(φ⁻_δ(u))`, each flow one RK4 step over the value-zero `δ`
/// (`rk4_dual`), exact to fourth order. At first order this is the saltation
/// `u⁺ = u + (f⁻ − f⁺)·dt*/dp`, `dt*/dp = −(∂g/∂p + ∇g·∂u/∂p)/ġ`; at the higher orders FOCEI's
/// gradient and the covariance step read (to fourth), it carries the curvature of both flows
/// and of the crossing time, which the first-order formula drops.
#[allow(clippy::too_many_arguments)]
fn jump_tr(
    rhs: &dyn Fn(&[Tr], &[Tr], Tr, &mut [Tr]), u: &[Tr], params: &[Tr], t: Tr, k: usize,
    n_sw: usize, pos: bool, moved: &[bool],
) -> Vec<Tr> {
    let n = u.len();
    let zero = Tr::k(0.0);
    // The field at `(x, t + s)` on the arm of side `side`, into `du`; returns `g`.
    let field = |x: &[Tr], s: Tr, side: bool, du: &mut [Tr]| -> Tr {
        forced_field(rhs, x, params, t + s, k, n_sw, side, du)
    };
    let (before, after) = (pos, !pos);
    let mut f0 = vec![zero; n];
    let g0 = field(u, zero, before, &mut f0);
    // `ġ = d/ds g(u + s·f⁻, t + s)` at `s = 0`.
    let (mut fs, mut c, mut ft) = ([zero], [zero], [zero]);
    super::jacobian(
        &|s: &[Tr], _: &[Tr], _: Tr, out: &mut [Tr]| {
            let x: Vec<Tr> = u.iter().zip(&f0).map(|(&a, &b)| a + s[0] * b).collect();
            out[0] = field(&x, s[0], before, &mut vec![zero; n]);
        },
        &[zero],
        params,
        zero,
        &mut fs,
        &mut c,
        &mut ft,
    );
    let c = c[0];
    let jet = |x: Tr| x - x.value_only();
    let flow = |x: &[Tr], s0: Tr, h: Tr, side: bool| {
        crate::sens::ode_provider::rk4_dual(x, s0, h, &mut |y: &[Tr], s: Tr, du: &mut [Tr]| {
            field(y, s, side, du);
        })
    };
    // Chord steps from `δ = 0` (where `G` is `g0`): each multiplies the error by
    // `1 − G′(ξ)/ġ = O(δ)`, so after `JUMP_CHORD_STEPS` it is `O(|Δp|^(steps + 1))`.
    let mut d = jet(zero - g0 / c);
    for _ in 1..JUMP_CHORD_STEPS {
        let y = flow(u, zero, d, before);
        let g = field(&y, d, before, &mut vec![zero; n]);
        d = jet(d - g / c);
    }
    let y = flow(u, zero, d, before);
    let mut past = flow(&y, d, zero - d, after);
    // A state the switch does not reach is the same on both arms (the two flows of it are
    // the same flow, run forward and back): it passes through.
    for (p, (&m, &x)) in past.iter_mut().zip(moved.iter().zip(u)) {
        if !m {
            *p = x;
        }
    }
    past
}

/// The states whose crossing of switch `k` moves them: those whose right-hand side differs
/// between the arms, and every state that depends on one of them through `rhs_deps` (row `i`
/// the states `i`'s derivative reads, `reach::out_deps`). The arms are recorded in one body,
/// where a state whose expression is the same on both arms is one register; a state outside
/// the set has the same flow on both arms, so the saltation leaves it where it was.
fn moved_by_switch(
    rhs: &dyn Fn(&[Tr], &[Tr], Tr, &mut [Tr]), vals: &[f64], caps: &mut Vec<u32>, params: &[Tr],
    k: usize, n_sw: usize, rhs_deps: &[Box<[u64]>],
) -> Vec<bool> {
    let n = vals.len() - 1;
    let (arms, _) = record_body(vals, caps, |v| {
        let mut out = Vec::with_capacity(2 * n);
        for pos in [false, true] {
            let mut du = vec![Tr::k(0.0); n];
            forced_field(rhs, &v[..n], params, v[n], k, n_sw, pos, &mut du);
            out.extend(du);
        }
        out
    });
    let mut moved: Vec<bool> = (0..n).map(|i| arms.outs_r[i] != arms.outs_r[n + i]).collect();
    // Close it under the dependency.
    loop {
        let mut grown = false;
        for i in 0..n {
            if !moved[i]
                && rhs_deps
                    .get(i)
                    .is_some_and(|d| (0..n).any(|j| moved[j] && d[j / 64] >> (j % 64) & 1 == 1))
            {
                moved[i] = true;
                grown = true;
            }
        }
        if !grown {
            return moved;
        }
    }
}

/// Record `f` over fresh variables (their record-time values `vals`) as a body, cut out of the
/// open recording. Outer values the body reads become captures, added to `caps`. Returns the
/// body and its outputs' record-time values.
fn record_body(
    vals: &[f64], caps: &mut Vec<u32>, f: impl FnOnce(&[Tr]) -> Vec<Tr>,
) -> (Pending, Vec<f64>) {
    record_body_g(vals, caps, f, false)
}

/// `record_body`, keeping the body's structure (`LoopBody::deps`) when `deps` and the
/// counts diagnostic is on.
fn record_body_g(
    vals: &[f64], caps: &mut Vec<u32>, f: impl FnOnce(&[Tr]) -> Vec<Tr>, deps: bool,
) -> (Pending, Vec<f64>) {
    let (start_code, start_reg, outer_guard, outer_guarded) =
        rec(|r| (r.code.len(), r.n_regs, r.guard.take(), std::mem::take(&mut r.guarded)));
    let vars: Vec<Tr> =
        vals.iter().map(|&v| Tr::mk(v, node(None, |d| Flat::LoadK { d, c: v }), true)).collect();
    let outs = f(&vars);
    let out_vals: Vec<f64> = outs.iter().map(|o| o.v).collect();
    let (region, guard, pool) = rec(|r| {
        let region = r.cut(start_code);
        let g = r.guard.take();
        r.guard = outer_guard;
        r.guarded = outer_guarded;
        r.marks.retain(|&m| m <= start_code);
        // A body's registers exist only inside it: nothing outside may share them.
        r.cse.retain(|_, v| *v < start_reg);
        (region, g, r.pool.clone())
    });
    let var_regs: Vec<u32> = vars.iter().map(|v| v.r as u32).collect();
    let is_var = |r: u32| var_regs.contains(&r);
    let body: Vec<Flat> =
        region.into_iter().filter(|f| !matches!(f, Flat::LoadK { d, .. } if is_var(*d))).collect();
    // Captures: what the body reads that it does not define, past its variables.
    let mut ins: Vec<u32> = var_regs.clone();
    let mut seen: std::collections::HashSet<u32, super::FxBuild> =
        var_regs.iter().copied().collect();
    let mut cap_idx: Vec<usize> = Vec::new();
    // A variable is read when an instruction reads it or it is the guard. Their registers
    // ascend (made one after another above).
    let mut reads = vec![false; var_regs.len()].into_boxed_slice();
    for g in &body {
        for u in uses(g).into_iter().flatten() {
            if let Ok(j) = var_regs.binary_search(&u) {
                reads[j] = true;
            } else if seen.insert(u) {
                ins.push(u);
            }
        }
        if let Some(d) = def(g) {
            seen.insert(d);
        }
    }
    let mut outs_r: Vec<u32> = outs.iter().map(|o| o.r as u32).collect();
    // An output the body did not compute (a captured or literal register) is an input too —
    // and so is a guard condition shared with one recorded before the body (hash-consing).
    for &o in outs_r.iter().chain(guard.map(|g| g as u32).iter()) {
        if !seen.contains(&o) && seen.insert(o) {
            ins.push(o);
        }
    }
    for &r in &ins[var_regs.len()..] {
        let at = match caps.iter().position(|&c| c == r as u32) {
            Some(i) => i,
            None => {
                caps.push(r as u32);
                caps.len() - 1
            }
        };
        cap_idx.push(at);
    }
    let n_out = outs_r.len();
    if let Some(g) = guard {
        outs_r.push(g as u32);
    }
    if let Some(Ok(j)) = guard.map(|g| var_regs.binary_search(&(g as u32))) {
        reads[j] = true;
    }
    // An output that is a variable passes it through.
    let copy_of: Box<[Option<u32>]> = outs_r[..n_out]
        .iter()
        .map(|o| var_regs.iter().position(|v| v == o).map(|j| j as u32))
        .collect();
    let reach = super::reach::out_deps(&body, &ins, &outs_r[..n_out]);
    let keep_deps = deps && super::reach::enabled();
    (
        Pending {
            body,
            ins,
            outs_r,
            pool,
            n_vars: var_regs.len(),
            caps: cap_idx,
            n_out,
            guarded: guard.is_some(),
            reads,
            copy_of,
            reach,
            keep_deps,
        },
        out_vals,
    )
}

/// A recorded body whose chunk program is not yet built: building it takes the lanes its input
/// variables can carry, which follow from every body of the segment ([`Pending::finish`]).
struct Pending {
    body: Vec<Flat>,
    ins: Vec<u32>,
    outs_r: Vec<u32>,
    pool: Vec<f64>,
    n_vars: usize,
    caps: Vec<usize>,
    n_out: usize,
    guarded: bool,
    reads: Box<[bool]>,
    copy_of: Box<[Option<u32>]>,
    /// Per output the inputs it structurally depends on (`reach::out_deps`).
    reach: Box<[Box<[u64]>]>,
    /// Keep `reach` in the built body (the counts diagnostic).
    keep_deps: bool,
}

/// The directions of captured register `r`. A register past `masks` was made while the segment
/// was recorded, outside every body: a literal, which the steppers' workspaces start from (a
/// Jacobian entry no tangent reached). It carries none; read as unknown it would make every
/// state dense.
fn capture_mask(masks: &[DirMask], r: u32) -> DirMask {
    masks.get(r as usize).cloned().unwrap_or(DirMask::NONE)
}

impl Pending {
    /// The directions of each output, given those of the body's inputs, variables then
    /// captures: an output carries what any input it depends on does.
    fn out_masks(&self, ins: &[DirMask]) -> Vec<DirMask> {
        self.reach
            .iter()
            .map(|d| {
                let mut m = DirMask::NONE;
                for (w, &word) in d.iter().enumerate() {
                    let mut bits = word;
                    while bits != 0 {
                        m |= &ins[w * 64 + bits.trailing_zeros() as usize];
                        bits &= bits - 1;
                    }
                }
                m
            })
            .collect()
    }

    /// The body's inputs' directions: `vars` for its variables, then its captures'.
    fn in_masks(&self, vars: Vec<DirMask>, masks: &[DirMask]) -> Vec<DirMask> {
        let mut m = vars;
        m.extend(self.ins[self.n_vars..].iter().map(|&r| capture_mask(masks, r)));
        m
    }

    /// Build the chunk program; `var_mask(i)` is variable `i`'s directions.
    fn finish(self, masks: &[DirMask], var_mask: impl Fn(usize) -> DirMask) -> LoopBody {
        let spec: Vec<(DirMask, u16)> = self
            .ins
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                if i < self.n_vars {
                    (var_mask(i), u16::MAX)
                } else {
                    (capture_mask(masks, r), u16::MAX)
                }
            })
            .collect();
        let mut cache = chunk_cache().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (prog, lits) = build_chunk(&self.body, &self.ins, &self.outs_r, spec, &mut cache);
        LoopBody {
            prog,
            lits: lits.iter().map(|&k| self.pool[k as usize]).collect(),
            n_vars: self.n_vars,
            caps: self.caps,
            n_out: self.n_out,
            guarded: self.guarded,
            reads: self.reads,
            copy_of: self.copy_of,
            deps: if self.keep_deps { self.reach } else { Box::default() },
        }
    }
}

/// A method's bodies, recorded and not yet built ([`Pending`]).
struct Staged {
    method: OdeMethod,
    c: usize,
    cl: sol::CarriedLayout,
    start: Pending,
    step: Pending,
    accept: Pending,
    forced: Vec<Pending>,
}

/// The directions each variable of a segment's bodies can carry: per state of `u`, and per
/// method per element of its carried state. A direction outside it is an exact zero on every
/// lane the bodies read or write, so a kernel built for it drops that lane's work (#3638).
struct StateLanes {
    u: Vec<DirMask>,
    carried: Vec<Vec<DirMask>>,
}

impl StateLanes {
    /// Every direction, for every variable (the unpruned kernels, a test's oracle).
    fn dense(n: usize, staged: &[Staged]) -> StateLanes {
        StateLanes {
            u: vec![DirMask::ALL; n],
            carried: staged.iter().map(|s| vec![DirMask::ALL; s.c]).collect(),
        }
    }

    /// The directions of the states and of the carried states: the least fixed point of the
    /// segment's bodies over the directions of their inputs. A state carries the directions of
    /// its initial value (`u_in`) and of what its derivative reads, what a crossing's jump of
    /// the state reads, and what a step leaves in the state (`u_new` of the accept): a body's
    /// output carries what the inputs it structurally depends on do (`reach::out_deps`). The
    /// carried states follow from the start, step, forced steps and accept over the states'.
    /// A direction no path of nonzero entries of the right-hand side's Jacobian leads to is an
    /// exact zero on every lane the bodies read or write: a stiff stepper's solve is recorded
    /// over the Jacobian's structure (`linsolve::scc_blocks`), so it does not couple states the
    /// Jacobian does not, and a moving switch's saltation (the jump) adds the directions of its
    /// own inputs to the states it moves.
    fn reach(
        rhs: &Pending, jumps: &[Pending], staged: &[Staged], u_in: Vec<DirMask>, masks: &[DirMask],
    ) -> StateLanes {
        let n = u_in.len();
        let mut u = u_in;
        let mut carried: Vec<Vec<DirMask>> =
            staged.iter().map(|s| vec![DirMask::NONE; s.c]).collect();
        let grow = |dst: &mut [DirMask], src: &[DirMask]| {
            let mut grown = false;
            for (m, x) in dst.iter_mut().zip(src) {
                let y = m.clone() | x;
                if y != *m {
                    *m = y;
                    grown = true;
                }
            }
            grown
        };
        loop {
            let mut grown = false;
            let mut vars = u.clone();
            vars.push(DirMask::NONE);
            let du = rhs.out_masks(&rhs.in_masks(vars.clone(), masks));
            grown |= grow(&mut u, &du);
            for j in jumps {
                let moved = j.out_masks(&j.in_masks(vars.clone(), masks));
                grown |= grow(&mut u, &moved);
            }
            for (s, cm) in staged.iter().zip(&mut carried) {
                let c = s.c;
                let mut vars = u.clone();
                vars.extend_from_slice(cm);
                vars.extend([DirMask::NONE, DirMask::NONE]);
                let started = s.start.out_masks(&s.start.in_masks(vars.clone(), masks));
                let mut stepped = s.step.out_masks(&s.step.in_masks(vars.clone(), masks));
                for f in &s.forced {
                    let forced = f.out_masks(&f.in_masks(vars.clone(), masks));
                    grow(&mut stepped, &forced);
                }
                let accepted = s.accept.out_masks(&s.accept.in_masks(stepped, masks));
                grown |= grow(cm, &started);
                grown |= grow(cm, &accepted[..c]);
                grown |= grow(&mut u, &accepted[c..c + n]);
            }
            if !grown {
                break;
            }
        }
        StateLanes { u, carried }
    }

    /// Method `mi`'s bodies, built over these lanes.
    fn build(&self, mi: usize, s: Staged, masks: &[DirMask]) -> MethodBodies {
        let (n, c) = (self.u.len(), s.c);
        let cm = &self.carried[mi];
        let state_and_carried = |i: usize| {
            if i < n {
                self.u[i].clone()
            } else if i < n + c {
                cm[i - n].clone()
            } else {
                DirMask::NONE
            }
        };
        // The accept's inputs are what a step wrote, the forced ones too.
        let mut sv = self.u.clone();
        sv.extend_from_slice(cm);
        sv.extend([DirMask::NONE, DirMask::NONE]);
        let mut stepped = s.step.out_masks(&s.step.in_masks(sv.clone(), masks));
        for f in &s.forced {
            for (m, x) in stepped.iter_mut().zip(f.out_masks(&f.in_masks(sv.clone(), masks))) {
                *m |= &x;
            }
        }
        MethodBodies {
            method: s.method,
            c,
            cl: s.cl,
            start: s.start.finish(masks, state_and_carried),
            step: s.step.finish(masks, state_and_carried),
            accept: s.accept.finish(masks, |i| stepped[i].clone()),
            forced: s.forced.into_iter().map(|b| b.finish(masks, state_and_carried)).collect(),
        }
    }
}

/// The saved and interpolated points of a segment whose recording has failed: the entry state at
/// every time. The recording is discarded whatever it holds (`end` keeps the first reason), so
/// this stands in for bodies nothing will run.
fn entry_state(
    u0: &[Tr], saveat: &[f64], interp_at: &[f64],
) -> (Vec<SolPointG<Tr>>, Vec<SolPointG<Tr>>) {
    let at = |ts: &[f64]| -> Vec<SolPointG<Tr>> {
        ts.iter().map(|&t| SolPointG { t, u: u0.to_vec() }).collect()
    };
    (at(saveat), at(interp_at))
}

/// Record one ODE segment (see the module docs): the bodies, a value-only run for the
/// record-time outputs, and the call in the outer recording. A segment whose recording fails —
/// before the call, or because a body cannot be recorded or the run does not complete — returns
/// `entry_state`, never a value that sends the caller to the generic driver: that driver,
/// over the recording type, would append every adaptive step to a recording about to be
/// discarded, up to `max_steps` (#3161).
#[allow(clippy::too_many_arguments)]
pub(super) fn record_segment(
    rhs: &dyn Fn(&[Tr], &[Tr], Tr, &mut [Tr]), u0: &[Tr], t_span: (f64, f64), params: &[Tr],
    saveat: &[f64], interp_at: &[f64], opts: &OdeSolverOptions, auto: &mut sol::OdeAutoSwitchState,
) -> (Vec<SolPointG<Tr>>, Vec<SolPointG<Tr>>) {
    let n = u0.len();
    // The span the walk named, when its ends depend on the inputs.
    let span = <Tr as crate::sens::num::RecHooks>::take_span()
        .filter(|(a, b)| (a.v, b.v) == t_span && (a.dep || b.dep));
    // A recording that has already failed records no bodies.
    if rec(|r| r.failed.is_some()) {
        return entry_state(u0, saveat, interp_at);
    }
    // A certified-linear segment the exact path declined is integrated as `auto`.
    let opts = if opts.method == OdeMethod::Linear { opts.for_integration() } else { *opts };
    let (t0, tf) = t_span;
    let dt0 = opts.initial_dt.min((tf - t0) / 10.0).max(opts.min_dt);
    let masks = rec(|r| r.masks());
    let mut caps: Vec<u32> = Vec::new();
    let u0v: Vec<f64> = u0.iter().map(|x| x.v).collect();

    // The right-hand side alone: `[u, t] → du`. A model with moving switches says so here.
    let mut vals = u0v.clone();
    vals.push(t0);
    sol::take_switches();
    let (rhs_p, _) = record_body_g(
        &vals,
        &mut caps,
        |v| {
            let mut du = vec![Tr::k(0.0); n];
            rhs(&v[..n], params, v[n], &mut du);
            du
        },
        true,
    );
    let n_sw = sol::take_switches();
    // The switch functions and the jumps (#2649).
    let (g_p, jumps_p) = if n_sw == 0 {
        (None, Vec::new())
    } else {
        let (g, _) = record_body(&vals, &mut caps, |v| {
            let mut ue = v[..n].to_vec();
            ue.resize(n + n_sw, Tr::k(0.0));
            let mut du = vec![Tr::k(0.0); n + n_sw];
            rhs(&ue, params, v[n], &mut du);
            du.split_off(n)
        });
        let moved: Vec<Vec<bool>> = (0..n_sw)
            .map(|k| moved_by_switch(rhs, &vals, &mut caps, params, k, n_sw, &rhs_p.reach))
            .collect();
        let jumps = (0..2 * n_sw)
            .map(|m| {
                let (k, pos) = (m / 2, m % 2 == 1);
                record_body(&vals, &mut caps, |v| {
                    jump_tr(rhs, &v[..n], params, v[n], k, n_sw, pos, &moved[k])
                })
                .0
            })
            .collect();
        (Some(g), jumps)
    };
    // The steppers' solves are recorded over the right-hand side's structure: a stepper that
    // carries its Jacobian reads it back as variables (`linsolve::JacPattern`).
    let _pattern = crate::sens::linsolve::JacPattern::set(
        (0..n * n)
            .map(|k| {
                let (i, j) = (k / n, k % n);
                rhs_p.reach.get(i).is_some_and(|d| d[j / 64] >> (j % 64) & 1 == 1)
            })
            .collect(),
    );
    let mut staged = Vec::new();
    for m in methods_for(&opts) {
        let mut sb = sol::make_step_body::<Tr>(n, m);
        sb.set_dense_required(!interp_at.is_empty());
        let mut probe = Vec::new();
        sb.carried_into(&mut probe);
        let c = probe.len();
        // The start, from a zero carried state; the step, from the start's.
        let body = |carried: &[f64], start: bool, force: Option<usize>, caps: &mut Vec<u32>| {
            let mut vals = u0v.clone();
            vals.extend_from_slice(carried);
            vals.push(t0);
            vals.push(dt0);
            record_body(&vals, caps, |v| {
                let mut sb = sol::make_step_body::<Tr>(n, m);
                sb.set_dense_required(!interp_at.is_empty());
                sb.set_carried(&v[n..n + c]);
                let clock = StepClock { t: t0, dt: dt0, ts: v[n + c], dts: v[n + c + 1] };
                if start {
                    sb.start(rhs, &v[..n], params, &clock);
                } else if let Some(jm) = force {
                    let forced = |u: &[Tr], p: &[Tr], t: Tr, du: &mut [Tr]| {
                        forced_field(rhs, u, p, t, jm / 2, n_sw, jm % 2 == 1, du);
                    };
                    sb.step(&forced, &v[..n], params, &clock);
                } else {
                    sb.step(rhs, &v[..n], params, &clock);
                }
                let mut out = Vec::new();
                sb.carried_into(&mut out);
                out
            })
        };
        let (start, after) = body(&vec![0.0; c], true, None, &mut caps);
        let (step, stepped) = body(&after, false, None, &mut caps);
        let forced = (0..2 * n_sw).map(|jm| body(&after, false, Some(jm), &mut caps).0).collect();
        let (accept, _) = record_body(&stepped, &mut caps, |v| {
            let mut sb = sol::make_step_body::<Tr>(n, m);
            sb.set_dense_required(!interp_at.is_empty());
            sb.set_carried(v);
            sb.on_accept();
            let mut out = Vec::new();
            sb.carried_into(&mut out);
            out.extend_from_slice(&sb.u_new()[..n]);
            out
        });
        let cl = sol::CarriedLayout::of(n, m, !interp_at.is_empty());
        debug_assert!(cl.u_new_at() + n <= c);
        staged.push(Staged { method: m, c, cl, start, step, accept, forced });
    }
    if rec(|r| r.failed.is_some()) {
        return entry_state(u0, saveat, interp_at);
    }
    // A moving end is one more capture: no body reads it, the driver does.
    let mut span_caps = [None, None];
    if let Some((a, b)) = span {
        for (k, x) in [a, b].into_iter().enumerate() {
            if x.dep {
                let at = caps.iter().position(|&c| c == x.r).unwrap_or_else(|| {
                    caps.push(x.r);
                    caps.len() - 1
                });
                span_caps[k] = Some(at);
            }
        }
    }
    let end_save = span_caps[1].is_some() && saveat.last() == Some(&t_span.1);
    // A moving end shifts every state, by the directions it carries.
    let span_dirs = span
        .iter()
        .flat_map(|(a, b)| [a, b])
        .filter(|x| x.dep)
        .fold(DirMask::NONE, |m, x| m | masks.get(x.r as usize).unwrap_or(&DirMask::NONE));
    let u_in: Vec<DirMask> = u0.iter().map(|x| masks[x.r as usize].clone() | &span_dirs).collect();
    let reached = StateLanes::reach(&rhs_p, &jumps_p, &staged, u_in, &masks);
    let lanes = if super::reach::pruning() { reached } else { StateLanes::dense(n, &staged) };
    let state_lanes = |i: usize| lanes.u.get(i).cloned().unwrap_or(DirMask::NONE);
    let sw_g = g_p.map(|g| g.finish(&masks, state_lanes));
    let jumps: Vec<LoopBody> = jumps_p.into_iter().map(|j| j.finish(&masks, state_lanes)).collect();
    let rhs_body = rhs_p.finish(&masks, state_lanes);
    let methods: Vec<MethodBodies> =
        staged.into_iter().enumerate().map(|(mi, s)| lanes.build(mi, s, &masks)).collect();
    let spec = Arc::new(LoopSpec {
        n,
        n_caps: caps.len(),
        rhs: rhs_body,
        methods,
        t_span,
        span_caps,
        end_save,
        saveat: saveat.to_vec(),
        interp_at: interp_at.to_vec(),
        opts,
        ov: sol::current_ode_override(),
        sw_g,
        jumps,
        tables: OnceLock::new(),
        state_dirs: lanes.u.clone(),
    });
    // The record-time values: a run at the value-only layout.
    let vals = rec(|r| r.vals.clone());
    let mut inputs: Vec<f64> = u0v.clone();
    inputs.extend(caps.iter().map(|&c| vals.get(c as usize).copied().unwrap_or(f64::NAN)));
    let mut out = vec![0.0; spec.n_out()];
    // No kernel for this segment is structural (the subject's); a run that fails on its values
    // is this point's.
    let Some(kernels) = LoopKernels::resolve(&spec, Layout::F64, Sweep::Forward, None) else {
        fail_subject("an ODE segment has no kernels");
        return entry_state(u0, saveat, interp_at);
    };
    let ran = run_loop(&spec, &kernels, 1, &inputs, &mut out, auto, None);
    if !ran {
        if super::debug() {
            eprintln!(
                "kjit: record-time run failed: caps {caps:?} inputs {:?} span {:?} span_caps {:?}",
                &inputs[n..],
                t_span,
                spec.span_caps
            );
            rec(|r| {
                for &c in &caps {
                    let d = r.code.iter().find(|f| super::def(f) == Some(c as u32));
                    eprintln!("kjit:   cap {c}: vals {:?} def {d:?}", r.vals.get(c as usize));
                }
            });
        }
        fail_here("an ODE segment's record-time run failed");
        return entry_state(u0, saveat, interp_at);
    }
    // The call.
    let id = rec(|r| {
        r.ode = true;
        r.loops.push(super::CallKind::Ode(spec.clone()));
        r.loops.len() - 1
    }) as u32;
    for x in u0 {
        let a = x.r as u32;
        rec(|r| r.code.push(Flat::LoopArg { a }));
    }
    for &c in &caps {
        let a = c as u32;
        rec(|r| r.code.push(Flat::LoopArg { a }));
    }
    rec(|r| r.code.push(Flat::Loop { id }));
    let outs: Vec<Tr> = out
        .iter()
        .enumerate()
        .map(|(k, &v)| {
            let r = node(None, |d| Flat::LoopOut { d, k: k as u32 });
            Tr::mk(v, r, true)
        })
        .collect();
    let at = |times: &[f64], base: usize| -> Vec<SolPointG<Tr>> {
        times
            .iter()
            .enumerate()
            .map(|(j, &t)| SolPointG { t, u: outs[base + j * n..base + (j + 1) * n].to_vec() })
            .collect()
    };
    (at(saveat, 0), at(interp_at, saveat.len() * n))
}

/// A loop call's kernels at one layout: the right-hand side at the value layout (the driver's
/// own probes), and each method's start and step. Resolved once per plan and layout.
pub struct LoopKernels {
    rhs_f64: Arc<Tiered>,
    /// Per method: start, step, accept.
    methods: Vec<[Arc<Tiered>; 3]>,
    /// Per method, per forced step (`MethodBodies::forced`): its kernel.
    forced: Vec<Vec<Arc<Tiered>>>,
    /// The switch functions at the value layout (#2649).
    sw_f64: Option<Arc<Tiered>>,
    /// Per jump its kernel.
    jumps: Vec<Arc<Tiered>>,
    sl: Slots,
    /// The bodies' index tables, shared by every call of the same shape (#3079).
    t: Arc<LoopTables>,
    /// Per body, per variable, the lanes that can be nonzero (`live_lanes`): a log keeps only
    /// those.
    live: Live,
    /// The bodies are taped forwards ([`super::Sweep::Taped`]).
    taped: bool,
}

/// The live lanes of every body's variables, laid out as the bodies are (`LoopKernels::body`).
struct Live {
    /// The lane count they are for (the layout's); `0` where every lane is kept: with one lane,
    /// and at a tangent layout. A tangent block's lane is not zero wherever the base block's is
    /// (a state past a lagged arrival has a zero first-order lane whose tangent along the lag is
    /// not), so the base lanes' directions say nothing of it.
    lanes: usize,
    methods: Vec<[BodyLive; 3]>,
    forced: Vec<Vec<BodyLive>>,
    jumps: Vec<BodyLive>,
}

/// One body's live lanes: the distinct lists (shared, see [`interned_lanes`]) and per variable
/// the one it has.
#[derive(Default)]
struct BodyLive {
    lists: Vec<Option<Arc<[u32]>>>,
    ix: Box<[u16]>,
}

impl BodyLive {
    /// Variable `v`'s live lanes; `None` where that is all of them.
    fn of(&self, v: usize) -> Option<&[u32]> {
        self.lists[self.ix[v] as usize].as_deref()
    }
}

/// Per variable of `b` the lanes of its slot that can be nonzero at `layout`: the value lane,
/// and every other lane its directions reach ([`chunk_known`], the lanes its kernel reads).
fn live_lanes(b: &LoopBody, layout: Layout, rank: Option<&super::Rank>) -> BodyLive {
    if layout.tan > 0 {
        return BodyLive::default();
    }
    let spec = b.prog.spec_at(layout, rank);
    let known = super::chunk_known(layout, &spec);
    let lanes = layout.lanes();
    let mut out = BodyLive::default();
    let mut ix = Vec::with_capacity(b.n_vars);
    for v in 0..b.n_vars {
        let live: Vec<u32> = (0..lanes)
            .filter(|&k| k == 0 || known(0, (v * lanes + k) as u32).is_none())
            .map(|k| k as u32)
            .collect();
        let list = (live.len() < lanes).then(|| interned_lanes(live));
        let at = out.lists.iter().position(|x| *x == list).unwrap_or_else(|| {
            out.lists.push(list);
            out.lists.len() - 1
        });
        ix.push(at as u16);
    }
    out.ix = ix.into();
    out
}

/// The one shared copy of a lane list: a call's variables share a few distinct lists (one per
/// distinct set of directions), and so do every call's and layout's.
fn interned_lanes(v: Vec<u32>) -> Arc<[u32]> {
    static SET: OnceLock<Mutex<std::collections::HashSet<Arc<[u32]>>>> = OnceLock::new();
    let mut g =
        SET.get_or_init(Default::default).lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(a) = g.get(&v[..]) {
        return a.clone();
    }
    let a: Arc<[u32]> = v.into();
    g.insert(a.clone());
    a
}

/// A loop call's index tables: where each body reads and writes in the run's slots
/// ([`Slots`]). They follow from the call's shape alone — the state's length, the methods'
/// carried lengths, each body's captures and outputs — and not from the layout or the
/// subject, so one copy serves every plan, layout and segment of that shape ([`interned`]).
#[derive(PartialEq, Eq, Hash)]
struct LoopTables {
    /// The right-hand side's index table: its slots in order.
    rhs_idx: Vec<u32>,
    /// `0, 1, …` over the widest body's slots: a reverse body's index table.
    iota: Vec<u32>,
    /// Per method, per current carried region: the start's, step's and accept's index tables.
    methods: Vec<[[Vec<u32>; 3]; 2]>,
    /// Per method, per forced step, its index tables per current carried region.
    forced: Vec<Vec<[Vec<u32>; 2]>>,
    /// The switch functions' index table.
    sw: Option<Vec<u32>>,
    /// Per jump its index table.
    jumps: Vec<Vec<u32>>,
}

impl LoopTables {
    fn of(spec: &LoopSpec, sl: Slots) -> LoopTables {
        let slots = |b: &LoopBody| b.n_vars + b.caps.len() + b.n_out + b.guarded as usize;
        let widest = spec
            .methods
            .iter()
            .flat_map(|m| [&m.start, &m.step, &m.accept].into_iter().chain(&m.forced))
            .chain(&spec.jumps)
            .map(slots)
            .max()
            .unwrap_or(0);
        // A jump reads the state and the clock, and writes the new state into the first
        // carried region, dead until the fresh stepper that follows it.
        let mut vars: Vec<usize> = (0..spec.n).map(|j| sl.u + j).collect();
        vars.push(sl.t);
        let outs: Vec<usize> = (0..spec.n).map(|j| sl.carried[0] + j).collect();
        LoopTables {
            rhs_idx: (0..slots(&spec.rhs) as u32).collect(),
            iota: (0..widest as u32).collect(),
            methods: spec.methods.iter().map(|mb| tables(spec, mb, sl)).collect(),
            forced: spec
                .methods
                .iter()
                .map(|mb| mb.forced.iter().map(|b| step_tables(spec, mb, b, sl)).collect())
                .collect(),
            sw: spec.sw_g.as_ref().map(|b| (0..slots(b) as u32).collect()),
            jumps: spec.jumps.iter().map(|b| table(b, sl, &vars, &outs)).collect(),
        }
    }
}

/// The interned tables ([`interned`]), and the set's size at which it next drops the copies no
/// call holds any longer.
type TableSet = Mutex<(std::collections::HashSet<Arc<LoopTables>>, usize)>;

fn table_set() -> std::sync::MutexGuard<'static, (std::collections::HashSet<Arc<LoopTables>>, usize)>
{
    static SET: OnceLock<TableSet> = OnceLock::new();
    SET.get_or_init(TableSet::default).lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The one shared copy of `t`. A call's tables are the same at every layout and for every
/// subject whose segment has the same shape: on e7070 the per-plan, per-layout copies peaked at
/// 658 MB against 0.34 MB distinct (#3079). Copies no live call holds are dropped as the set
/// grows.
fn interned(t: LoopTables) -> Arc<LoopTables> {
    let mut g = table_set();
    let (set, prune_at) = &mut *g;
    intern_into(set, prune_at, t)
}

/// [`interned`] on a given set: the copy of `t` in `set`, inserted if absent. When the set has
/// reached `prune_at`, the copies only the set holds go first and the mark moves to twice what
/// is left (at least 64), so pruning stays amortised.
fn intern_into(
    set: &mut std::collections::HashSet<Arc<LoopTables>>, prune_at: &mut usize, t: LoopTables,
) -> Arc<LoopTables> {
    if let Some(a) = set.get(&t) {
        return a.clone();
    }
    if set.len() >= *prune_at {
        set.retain(|a| Arc::strong_count(a) > 1);
        *prune_at = (2 * set.len()).max(64);
    }
    let a = Arc::new(t);
    set.insert(a.clone());
    a
}

/// The distinct slot-table sets held (`FERX_KJIT_DEBUG`'s report), and their bytes.
pub(crate) fn table_stats() -> (usize, usize) {
    stats_of(&table_set().0)
}

/// The number of table sets in `set`, and the bytes of their tables.
fn stats_of(set: &std::collections::HashSet<Arc<LoopTables>>) -> (usize, usize) {
    let v = |v: &Vec<u32>| v.len() * 4;
    let bytes = set
        .iter()
        .map(|t| {
            v(&t.rhs_idx)
                + v(&t.iota)
                + t.methods.iter().flatten().flatten().map(v).sum::<usize>()
                + t.forced.iter().flatten().flatten().map(v).sum::<usize>()
                + t.sw.as_ref().map_or(0, v)
                + t.jumps.iter().map(v).sum::<usize>()
        })
        .sum();
    (set.len(), bytes)
}

/// A body's output slots in its index table.
fn out_slots<'a>(b: &LoopBody, table: &'a [u32]) -> &'a [u32] {
    let at = b.n_vars + b.caps.len();
    &table[at..at + b.n_out]
}

impl LoopSpec {
    /// Every body's input structure (the bodies a directional layout's kernels fold:
    /// [`super::Plan::th_rank`]).
    pub(super) fn body_specs(&self) -> impl Iterator<Item = &[(DirMask, u16)]> {
        self.methods
            .iter()
            .flat_map(|m| [&m.start, &m.step, &m.accept].into_iter().chain(&m.forced))
            .chain(&self.jumps)
            .map(|b| b.prog.spec.as_slice())
    }
}

impl LoopKernels {
    /// Body `kind` of method `m` (0 start, 1 step, 2 accept, `4 + j` forced step `j`; 3 jump
    /// `m`) with carried region `r` current: the body, its kernel, its index table.
    fn body<'a>(
        &'a self, spec: &'a LoopSpec, m: usize, kind: u8, r: usize,
    ) -> (&'a LoopBody, &'a Tiered, &'a [u32]) {
        match kind {
            0..=2 => {
                let (mb, k) = (&spec.methods[m], kind as usize);
                (
                    [&mb.start, &mb.step, &mb.accept][k],
                    &self.methods[m][k],
                    &self.t.methods[m][r][k],
                )
            }
            3 => (&spec.jumps[m], &self.jumps[m], &self.t.jumps[m]),
            j => {
                let j = j as usize - 4;
                (&spec.methods[m].forced[j], &self.forced[m][j], &self.t.forced[m][j][r])
            }
        }
    }

    /// The live lanes of body `kind`'s variables (see [`LoopKernels::body`]), `None` for a run
    /// whose lanes are not the layout's (every lane is kept).
    fn live(&self, l: usize, m: usize, kind: u8) -> Option<&BodyLive> {
        if self.live.lanes != l {
            return None;
        }
        Some(match kind {
            0..=2 => &self.live.methods[m][kind as usize],
            3 => &self.live.jumps[m],
            j => &self.live.forced[m][j as usize - 4],
        })
    }

    /// The kernels at `layout` for `sweep` (the bodies' passes; the right-hand side and the
    /// switch functions are always the value forward).
    pub fn resolve(
        spec: &LoopSpec, layout: Layout, sweep: Sweep, rank: Option<&super::Rank>,
    ) -> Option<Arc<LoopKernels>> {
        let get = |b: &LoopBody| b.prog.get_ranked(layout, sweep, rank);
        let rhs_f64 = spec.rhs.prog.get(Layout::F64, Sweep::Forward)?;
        let methods = spec
            .methods
            .iter()
            .map(|m| Some([get(&m.start)?, get(&m.step)?, get(&m.accept)?]))
            .collect::<Option<Vec<_>>>()?;
        let forced = spec
            .methods
            .iter()
            .map(|mb| mb.forced.iter().map(get).collect::<Option<Vec<_>>>())
            .collect::<Option<Vec<_>>>()?;
        let sw_f64 = match &spec.sw_g {
            Some(b) => Some(b.prog.get(Layout::F64, Sweep::Forward)?),
            None => None,
        };
        let jumps = spec.jumps.iter().map(get).collect::<Option<Vec<_>>>()?;
        let sl = Slots::of(spec);
        let t = spec.tables.get_or_init(|| interned(LoopTables::of(spec, sl))).clone();
        let lv = |b: &LoopBody| live_lanes(b, layout, rank);
        let live = Live {
            lanes: if layout.tan == 0 && layout.lanes() > 1 { layout.lanes() } else { 0 },
            methods: spec
                .methods
                .iter()
                .map(|m| [lv(&m.start), lv(&m.step), lv(&m.accept)])
                .collect(),
            forced: spec.methods.iter().map(|m| m.forced.iter().map(lv).collect()).collect(),
            jumps: spec.jumps.iter().map(lv).collect(),
        };
        let taped = sweep == Sweep::Taped;
        Some(Arc::new(LoopKernels { rhs_f64, methods, forced, sw_f64, jumps, sl, t, live, taped }))
    }
}

/// One event of a loop call's run, in order: what its reverse replays.
#[derive(Clone)]
pub enum Entry {
    /// A solve (re)starts from the initial state. A checkpoint ([`Entry::Ckpt`]) too.
    Begin,
    /// A stepper starts, its carried state fresh: the slots from the first carried region up to
    /// `zero` are zeroed.
    NewStepper { zero: usize },
    /// A checkpoint (#3078): no slot is known here, so a replay of the bodies after it starts
    /// from nothing but the saves they name ([`Log`]).
    Ckpt,
    /// Method `m`'s body `kind` (0 start, 1 step, 2 accept, `4 + j` forced step `j`) ran with
    /// carried region `r` current and the clock at `(t, dt)`; or, `kind` 3, jump `m` (#2649).
    /// Before it, the slots of saves `save..save + n_save` took the lanes logged with them; in a
    /// taped run it kept its values from `save` on.
    Body { m: usize, kind: u8, r: u8, t: f64, dt: f64, save: u32, n_save: u32 },
    /// The current state became output point `idx` of the hard (`saveat`) or soft list.
    Point { soft: bool, idx: usize, diverged: bool },
    /// An in-step read-out of method `m`'s continuous extension: component `i` of soft sample
    /// `idx`, at abscissa `theta` of a step of size `dt` (both constants of the reverse), off
    /// carried region `r`.
    Interp { m: usize, idx: usize, i: usize, theta: f64, dt: f64, r: u8 },
}

/// Where a loop run's lanes live: one buffer of slots,
/// `[u (n) | carried A (cm) | carried B (cm) | t | dt | captures | out (cm + n) | guard]`, `cm`
/// the largest carried state of the call's methods. Every body reads and writes there in place
/// through an index table; the two carried regions take turns as a body's input and output.
#[derive(Clone, Copy)]
struct Slots {
    u: usize,
    carried: [usize; 2],
    t: usize,
    caps: usize,
    guard: usize,
    total: usize,
}

impl Slots {
    pub fn of(spec: &LoopSpec) -> Slots {
        let (n, nc) = (spec.n, spec.n_caps);
        // A jump's new state goes into a carried region too.
        let cm = spec.methods.iter().map(|m| m.c).max().unwrap_or(0).max(n);
        let t = n + 2 * cm;
        let caps = t + 2;
        let guard = caps + nc;
        Slots { u: 0, carried: [n, n + cm], t, caps, guard, total: guard + 1 }
    }
}

/// Body `b`'s index table over `vars` and `outs` slots (and the captures', the guard's).
fn table(b: &LoopBody, sl: Slots, vars: &[usize], outs: &[usize]) -> Vec<u32> {
    let mut t: Vec<u32> = vars.iter().map(|&v| v as u32).collect();
    t.extend(b.caps.iter().map(|&c| (sl.caps + c) as u32));
    t.extend(outs.iter().map(|&o| o as u32));
    if b.guarded {
        t.push(sl.guard as u32);
    }
    t
}

/// A step-shaped body's index tables (`[u, carried, t, dt] → carried`), per current carried
/// region.
fn step_tables(spec: &LoopSpec, mb: &MethodBodies, b: &LoopBody, sl: Slots) -> [Vec<u32>; 2] {
    let (n, c) = (spec.n, mb.c);
    [0usize, 1].map(|r| {
        let mut vars: Vec<usize> = (0..n).map(|j| sl.u + j).collect();
        vars.extend((0..c).map(|j| sl.carried[r] + j));
        vars.push(sl.t);
        vars.push(sl.t + 1);
        let outs: Vec<usize> = (0..c).map(|j| sl.carried[1 - r] + j).collect();
        table(b, sl, &vars, &outs)
    })
}

/// A method's index tables, per current carried region: start, step, accept.
fn tables(spec: &LoopSpec, mb: &MethodBodies, sl: Slots) -> [[Vec<u32>; 3]; 2] {
    let (n, c) = (spec.n, mb.c);
    let us: Vec<usize> = (0..n).map(|j| sl.u + j).collect();
    let reg = |r: usize| -> Vec<usize> { (0..c).map(|j| sl.carried[r] + j).collect() };
    [0usize, 1].map(|r| {
        let mut vars = us.clone();
        vars.extend(reg(r));
        vars.push(sl.t);
        vars.push(sl.t + 1);
        let mut acc_outs = reg(1 - r);
        acc_outs.extend(us.iter().copied());
        [
            table(&mb.start, sl, &vars, &reg(1 - r)),
            table(&mb.step, sl, &vars, &reg(1 - r)),
            table(&mb.accept, sl, &reg(r), &acc_outs),
        ]
    })
}

thread_local! {
    /// Slot buffers of finished runs, for the next run on this thread.
    static BUFS: RefCell<Vec<Vec<f64>>> = const { RefCell::new(Vec::new()) };
}

/// A zeroed-length buffer from this thread's pool.
fn take_buf() -> Vec<f64> {
    let mut b = BUFS.with(|b| b.borrow_mut().pop()).unwrap_or_default();
    b.clear();
    b
}

/// Return a buffer to this thread's pool (a few are kept; the rest are freed).
fn give_buf(b: Vec<f64>) {
    BUFS.with(|p| {
        let mut p = p.borrow_mut();
        if p.len() < 16 {
            p.push(b);
        }
    });
}

/// Accepted steps between two checkpoints of a logged run (#3078): a reverse replays at most
/// this many steps' bodies from a checkpoint, at once.
const CKPT_EVERY: usize = 1;

/// A loop call's run log (#3078): its events in order, and a **checkpoint** of the lanes its
/// bodies read rather than every body's inputs. A slot's lanes are saved the first time a body
/// reads them since the last [`Entry::Ckpt`] without a body (or a fresh stepper's zeroing)
/// having written them since; the clock rides in the body's entry and the captures once in the
/// log. So the reverse regenerates every body's inputs by running the forward again from the
/// checkpoint — the bodies' own kernels at the forward's layout, on the same inputs, so the
/// same lanes bit for bit (`Regen`) — one span between checkpoints at a time.
///
/// A body's input that no instruction of it reads (`LoopBody::reads`) is not saved: nothing
/// it computes depends on it, nor its reverse. One it passes through to an output leaves that
/// output unknown when it was unknown itself, so the copy is saved only where a body really
/// reads it — a Rosenbrock start passes the last step's stages through, which the step
/// overwrites unread.
#[derive(Clone, Default)]
pub struct Log {
    pub entries: Vec<Entry>,
    /// The saved slots, in order; each one's lanes in `vals`.
    saves: Vec<u32>,
    /// Where each save's lanes start in `vals`: a save keeps the lanes its reader can read
    /// ([`LoopKernels::live`]), values first, then per seed of a rows run its tangents of the
    /// same lanes.
    at: Vec<usize>,
    vals: Vec<f64>,
    /// The forward's kernels, its lanes and seeds (0 for a run along one layout), and its
    /// captures' lanes (values, then per seed tangents): what a replay runs.
    kern: Option<Arc<LoopKernels>>,
    l: usize,
    seeds: usize,
    caps: Vec<f64>,
    /// What the bodies of a run over taped kernels kept for their reverse ([`run_loop_from_tape`]),
    /// `tape_len` doubles of it; such a log holds no saves.
    tape: Vec<f64>,
    tape_len: usize,
    /// Test builds keep every body's inputs as the log did before #3078, laid out as a replay
    /// regenerates them, and per entry where its block starts: each replay is checked against
    /// it, and [`REPLAY_FROM_FULL`] reverses from it instead.
    #[cfg(any(test, feature = "test-support"))]
    full: Vec<f64>,
    #[cfg(any(test, feature = "test-support"))]
    full_at: Vec<usize>,
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Reverse from the full test log instead of a replay: the reference a replay must match.
    pub static REPLAY_FROM_FULL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Bodies replayed so far on this thread.
    pub static REPLAYED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

thread_local! {
    /// Logs of dropped forwards, for the next forward on this thread.
    static LOGS: RefCell<Vec<Log>> = const { RefCell::new(Vec::new()) };
}

impl Log {
    /// An empty log, its buffers from this thread's pool.
    pub fn take() -> Log {
        let mut lg = LOGS.with(|p| p.borrow_mut().pop()).unwrap_or_default();
        lg.clear();
        lg
    }
    /// Return a log's buffers to this thread's pool (a few are kept; the rest are freed).
    pub fn give(mut self) {
        self.kern = None;
        LOGS.with(|p| {
            let mut p = p.borrow_mut();
            if p.len() < 16 {
                p.push(self);
            }
        });
    }
    fn clear(&mut self) {
        self.restart();
        self.kern = None;
        self.caps.clear();
        self.l = 0;
        self.seeds = 0;
    }
    /// Drop the events and the checkpoint: a solve starting again.
    fn restart(&mut self) {
        self.entries.clear();
        self.saves.clear();
        self.at.clear();
        self.vals.clear();
        self.tape_len = 0;
        #[cfg(any(test, feature = "test-support"))]
        {
            self.full.clear();
            self.full_at.clear();
        }
    }
    /// Log an event that is not a body.
    fn push(&mut self, e: Entry) {
        debug_assert!(!matches!(e, Entry::Body { .. }));
        self.entries.push(e);
        #[cfg(any(test, feature = "test-support"))]
        self.full_at.push(usize::MAX);
    }
    /// The lanes a slot carries in this log: its values and each seed's tangents.
    pub(super) fn w(&self) -> usize {
        self.l * (1 + self.seeds)
    }
    /// Accepted steps the log holds: one checkpoint each, while every step is checkpointed
    /// (`CKPT_EVERY = 1`).
    pub(super) fn steps(&self) -> usize {
        self.entries.iter().filter(|e| matches!(e, Entry::Ckpt)).count()
    }
    /// The bytes of the saved slots' lanes, the part of [`Self::bytes`] that grows with the
    /// lanes per state.
    pub(super) fn lane_bytes(&self) -> usize {
        self.vals.len() * 8
    }
    /// Heap the log holds, in bytes; the test-support builds' full copy (`full`) is not counted.
    pub(crate) fn bytes(&self) -> usize {
        self.entries.len() * std::mem::size_of::<Entry>()
            + self.saves.len() * 4
            + (self.vals.len() + self.caps.len() + self.tape_len) * 8
    }
    /// The bytes the log held before #3078: every body's inputs.
    #[cfg(test)]
    pub(crate) fn full_bytes(&self) -> usize {
        self.entries.len() * std::mem::size_of::<Entry>() + self.full.len() * 8
    }
}

/// Free this thread's pooled slot buffers, run logs and reverse offset tables
/// (`kernel_jit::release_thread_caches`, #3077): each keeps the largest run it ever served. A pool borrowed right now is left.
pub(super) fn release_thread_buffers() {
    let _ = BUFS.try_with(|p| p.try_borrow_mut().map(|mut p| *p = Vec::new()));
    let _ = LOGS.try_with(|p| p.try_borrow_mut().map(|mut p| *p = Vec::new()));
    let _ = IDX.try_with(|p| p.try_borrow_mut().map(|mut p| *p = Vec::new()));
}

/// How many slot buffers, run logs and reverse offset tables this thread's pools hold (test
/// seam).
#[cfg(any(test, feature = "test-support"))]
pub(super) fn pooled_buffers() -> usize {
    BUFS.with(|p| p.borrow().len())
        + LOGS.with(|p| p.borrow().len())
        + IDX.with(|p| p.borrow().len())
}

/// Pool one reverse offset table on this thread (test seam).
#[cfg(test)]
pub(super) fn pool_an_offset_table() {
    give_idx(vec![0; 64]);
}

/// A loop call running over one layout's kernels.
struct LoopRun {
    spec: Arc<LoopSpec>,
    kern: Arc<LoopKernels>,
    l: usize,
    sl: Slots,
    /// The slots' lanes.
    buf: RefCell<Vec<f64>>,
    /// `[u0 (n), captures]`, `l` lanes each.
    inputs: Vec<f64>,
    st: RefCell<RunState>,
    /// A run along several directions at once (#2980): per seed every slot's tangents, which
    /// follow `buf` through every operation the run applies to it.
    rows: Option<Rows>,
}

/// A rows run's tangents ([`run_loop_rows`]): per seed its slots' tangent lanes (`sl.total ×
/// l` each), its inputs' tangents, and what the run takes per seed — points and the pending
/// continuous extension.
struct Rows {
    seeds: usize,
    tb: RefCell<Vec<f64>>,
    tin: Vec<f64>,
    hard: RefCell<Vec<Vec<f64>>>,
    soft: RefCell<Vec<Vec<f64>>>,
    pend: RefCell<Vec<Vec<f64>>>,
}

#[derive(Default)]
struct RunState {
    /// The points taken so far, `n × l` lanes each: the `saveat` ones and the soft ones.
    hard: Vec<f64>,
    soft: Vec<f64>,
    pend: Vec<f64>,
    ok: bool,
    /// The run's events, when its reverse will be asked for.
    log: Option<Log>,
    /// The active stepper's method, as an index into the call's methods.
    active_m: usize,
    /// The carried region holding the active stepper's last attempt.
    active_cur: usize,
    /// The forced step steps take instead of the step, while a crossing is located (#2649).
    force: Option<usize>,
    /// Per slot, while logging, whether a replay from the last checkpoint reproduces its lanes
    /// here ([`Log`]): a body wrote them, or a save holds them.
    known: Vec<bool>,
    /// `known` at the last [`LoopRun::mark`].
    known_mark: Vec<bool>,
    /// A body's outputs' knownness, scratch.
    known_out: Vec<bool>,
    /// Accepted steps since the last checkpoint.
    since_ckpt: usize,
}

/// How far a run's log reached at one point ([`LoopRun::mark`]): its entries and saves (and
/// the run's `known` slots, kept beside it).
struct LogMark {
    entries: usize,
    saves: usize,
    tape: usize,
    #[cfg(any(test, feature = "test-support"))]
    full: usize,
}

impl LoopRun {
    /// Where the log stands now.
    fn mark(&self) -> LogMark {
        let mut st = self.st.borrow_mut();
        let st = &mut *st;
        let Some(log) = st.log.as_ref() else {
            return LogMark {
                entries: 0,
                saves: 0,
                tape: 0,
                #[cfg(any(test, feature = "test-support"))]
                full: 0,
            };
        };
        st.known_mark.clone_from(&st.known);
        LogMark {
            entries: log.entries.len(),
            saves: log.saves.len(),
            tape: log.tape_len,
            #[cfg(any(test, feature = "test-support"))]
            full: log.full.len(),
        }
    }

    /// Drop what the log took since `m`. The slots the dropped bodies wrote hold lanes no
    /// replay makes, so they are unknown again: a later read saves what they hold.
    fn rewind(&self, m: &LogMark) {
        let mut st = self.st.borrow_mut();
        let st = &mut *st;
        let Some(log) = st.log.as_mut() else { return };
        st.known.clone_from(&st.known_mark);
        for e in &log.entries[m.entries..] {
            if let Entry::Body { m: bm, kind, r, .. } = *e {
                let (b, _, table) = self.kern.body(&self.spec, bm, kind, r as usize);
                for &o in out_slots(b, table) {
                    st.known[o as usize] = false;
                }
            }
        }
        log.entries.truncate(m.entries);
        log.tape_len = m.tape;
        if let Some(&o) = log.at.get(m.saves) {
            log.vals.truncate(o);
        }
        log.saves.truncate(m.saves);
        log.at.truncate(m.saves);
        #[cfg(any(test, feature = "test-support"))]
        {
            log.full.truncate(m.full);
            log.full_at.truncate(m.entries);
        }
    }

    /// Save slot `s`'s lanes into the log: its values, and each seed's tangents.
    fn save(&self, log: &mut Log, buf: &[f64], s: usize, live: Option<&[u32]>) {
        let l = self.l;
        log.saves.push(s as u32);
        log.at.push(log.vals.len());
        let mut keep = |lanes: &[f64]| match live {
            Some(live) => log.vals.extend(live.iter().map(|&k| lanes[k as usize])),
            None => log.vals.extend_from_slice(lanes),
        };
        keep(&buf[s * l..(s + 1) * l]);
        if let Some(r) = self.rows.as_ref() {
            let tb = r.tb.borrow();
            let stride = self.sl.total * l;
            for sd in 0..r.seeds {
                keep(&tb[sd * stride + s * l..sd * stride + (s + 1) * l]);
            }
        }
    }

    /// An accepted step ended: every [`CKPT_EVERY`] of them, a checkpoint.
    fn accepted(&self) {
        let mut st = self.st.borrow_mut();
        let st = &mut *st;
        let Some(log) = st.log.as_mut() else { return };
        st.since_ckpt += 1;
        if st.since_ckpt >= CKPT_EVERY {
            st.since_ckpt = 0;
            log.push(Entry::Ckpt);
            st.known.fill(false);
        }
    }

    fn new(
        spec: &Arc<LoopSpec>, kern: &Arc<LoopKernels>, l: usize, inputs: &[f64], log: Option<Log>,
        rows: Option<(&[f64], usize)>,
    ) -> Self {
        let (n, nc) = (spec.n, spec.n_caps);
        let sl = kern.sl;
        let caps = sl.caps;
        let mut buf = take_buf();
        buf.resize(sl.total * l, 0.0);
        buf[caps * l..(caps + nc) * l].copy_from_slice(&inputs[n * l..(n + nc) * l]);
        let mut ins = take_buf();
        ins.extend_from_slice(inputs);
        let rows = rows.map(|(tin, seeds)| {
            let (stride, w_in) = (sl.total * l, (n + nc) * l);
            let mut tb = vec![0.0; seeds * stride];
            for sd in 0..seeds {
                tb[sd * stride + caps * l..sd * stride + (caps + nc) * l]
                    .copy_from_slice(&tin[sd * w_in + n * l..(sd + 1) * w_in]);
            }
            let per = || RefCell::new(vec![Vec::new(); seeds]);
            Rows {
                seeds,
                tb: RefCell::new(tb),
                tin: tin.to_vec(),
                hard: per(),
                soft: per(),
                pend: per(),
            }
        });
        let mut log = log;
        let known = if let Some(lg) = log.as_mut() {
            lg.clear();
            lg.kern = Some(kern.clone());
            lg.l = l;
            lg.caps.extend_from_slice(&inputs[n * l..(n + nc) * l]);
            if let Some(r) = rows.as_ref() {
                lg.seeds = r.seeds;
                let w_in = (n + nc) * l;
                for sd in 0..r.seeds {
                    lg.caps.extend_from_slice(&r.tin[sd * w_in + n * l..(sd + 1) * w_in]);
                }
            }
            vec![false; sl.total]
        } else {
            Vec::new()
        };
        LoopRun {
            rows,
            spec: spec.clone(),
            kern: kern.clone(),
            l,
            sl,
            buf: RefCell::new(buf),
            inputs: ins,
            st: RefCell::new(RunState {
                ok: true,
                log,
                hard: take_buf(),
                soft: take_buf(),
                known,
                ..Default::default()
            }),
        }
    }

    /// Run `b`'s kernel `k` in place through `table` (carried region `r` current); `false` when
    /// its guard fails. When the run keeps a log, saves the slots the body reads that a replay
    /// would not reproduce ([`Log`]) and logs the body.
    fn run(&self, b: &LoopBody, k: &Tiered, table: &[u32], m: usize, kind: u8, r: usize) -> bool {
        let l = self.l;
        let mut buf = self.buf.borrow_mut();
        // A taped kernel's tape, in the argument a forward does not read.
        let mut tape = std::ptr::null_mut();
        let logging = {
            let mut st = self.st.borrow_mut();
            let st = &mut *st;
            let ts = self.sl.t;
            if self.kern.taped {
                let log = st.log.as_mut().expect("a taped run keeps its log");
                let at = log.tape_len;
                log.tape_len += k.tape;
                if log.tape.len() < log.tape_len {
                    log.tape.resize(2 * log.tape_len, 0.0);
                }
                tape = log.tape[at..].as_mut_ptr();
                let (t, dt) = (buf[ts * l], buf[(ts + 1) * l]);
                log.entries.push(Entry::Body {
                    m,
                    kind,
                    r: r as u8,
                    t,
                    dt,
                    save: at as u32,
                    n_save: 0,
                });
                #[cfg(any(test, feature = "test-support"))]
                log.full_at.push(usize::MAX);
                false
            } else if let Some(log) = st.log.as_mut() {
                let save = log.saves.len();
                let live = self.kern.live(l, m, kind);
                for (v, (&s, &read)) in table[..b.n_vars].iter().zip(b.reads.iter()).enumerate() {
                    let s = s as usize;
                    // The clock rides in the entry.
                    if read && s != ts && s != ts + 1 && !st.known[s] {
                        self.save(log, &buf, s, live.and_then(|x| x.of(v)));
                        st.known[s] = true;
                    }
                }
                debug_assert!(
                    buf[ts * l + 1..(ts + 2) * l]
                        .iter()
                        .enumerate()
                        .all(|(i, &x)| { i + 1 == l || x == 0.0 }),
                    "the clock's lanes past its value are zero, as a replay sets them"
                );
                #[cfg(any(test, feature = "test-support"))]
                {
                    let at = log.full.len();
                    let stride = self.sl.total * l;
                    let tb = self.rows.as_ref().map(|r| r.tb.borrow());
                    for &s in &table[..b.n_vars] {
                        let s = s as usize;
                        log.full.extend_from_slice(&buf[s * l..(s + 1) * l]);
                        for sd in 0..log.seeds {
                            let tb = tb.as_ref().expect("a rows run");
                            log.full.extend_from_slice(
                                &tb[sd * stride + s * l..sd * stride + (s + 1) * l],
                            );
                        }
                    }
                    log.full_at.push(at);
                }
                log.entries.push(Entry::Body {
                    m,
                    kind,
                    r: r as u8,
                    t: buf[ts * l],
                    dt: buf[(ts + 1) * l],
                    save: save as u32,
                    n_save: (log.saves.len() - save) as u32,
                });
                true
            } else {
                false
            }
        };
        debug_assert!(
            buf.len() >= self.sl.total * l && table.iter().all(|&s| (s as usize) < self.sl.total),
            "a body call needs every slot's lanes in `buf`: {} < {} slots × {l} lanes",
            buf.len(),
            self.sl.total
        );
        // SAFETY: every slot in `table` is below `sl.total`, whose `l` lanes each `buf` holds,
        // laid out as the kernel's layout reads them; `tape` has room for the kernel's own.
        match self.rows.as_ref() {
            // SAFETY: as above, each seed's block of `tb` laid out like `buf`.
            Some(r) => unsafe {
                k.call_seeds(
                    buf.as_mut_ptr(),
                    r.tb.borrow_mut().as_mut_ptr(),
                    self.sl.total * l,
                    r.seeds,
                    table.as_ptr(),
                    b.lits.as_ptr(),
                )
            },
            None => unsafe { k.call(buf.as_mut_ptr(), tape, table.as_ptr(), b.lits.as_ptr()) },
        }
        if logging {
            // An output is known unless it is a copy of a variable a replay does not hold
            // (one passed through, never read): then it holds whatever the replay has there,
            // and a body that reads it later saves it.
            let mut st = self.st.borrow_mut();
            let st = &mut *st;
            let mut known = std::mem::take(&mut st.known_out);
            known.clear();
            known.extend(b.copy_of.iter().map(|c| {
                c.is_none_or(|j| {
                    let s = table[j as usize] as usize;
                    s == self.sl.t || s == self.sl.t + 1 || st.known[s]
                })
            }));
            for (&o, &k) in out_slots(b, table).iter().zip(&known) {
                st.known[o as usize] = k;
            }
            st.known_out = known;
        }
        let ok = !b.guarded || buf[self.sl.guard * l] == 1.0;
        if !ok && super::debug() {
            let vars: Vec<f64> = table[..b.n_vars].iter().map(|&s| buf[s as usize * l]).collect();
            eprintln!("kjit: loop body guard failed: method {m} kind {kind} vars {vars:?}");
        }
        ok
    }

    /// Take the current state's lanes as a point.
    fn take_point(&self, st: &mut RunState, soft: bool, diverged: bool) {
        let (n, l) = (self.spec.n, self.l);
        let buf = self.buf.borrow();
        let u = &buf[self.sl.u * l..(self.sl.u + n) * l];
        let dst = if soft { &mut st.soft } else { &mut st.hard };
        let idx = dst.len() / (n * l);
        if diverged {
            // `v · NaN` in every lane, as the dual tail is formed.
            dst.extend(u.iter().map(|&v| v * f64::NAN));
        } else {
            dst.extend_from_slice(u);
        }
        if let Some(r) = self.rows.as_ref() {
            let tb = r.tb.borrow();
            let stride = self.sl.total * l;
            let mut pts = if soft { r.soft.borrow_mut() } else { r.hard.borrow_mut() };
            for (sd, d) in pts.iter_mut().enumerate() {
                let tu = &tb[sd * stride + self.sl.u * l..sd * stride + (self.sl.u + n) * l];
                if diverged {
                    d.extend(tu.iter().map(|&v| v * f64::NAN));
                } else {
                    d.extend_from_slice(tu);
                }
            }
        }
        if let Some(log) = st.log.as_mut() {
            log.push(Entry::Point { soft, idx, diverged });
        }
    }

    fn fail(&self) {
        self.st.borrow_mut().ok = false;
    }
}

impl Drop for LoopRun {
    fn drop(&mut self) {
        give_buf(std::mem::take(self.buf.get_mut()));
        give_buf(std::mem::take(&mut self.inputs));
        let st = self.st.get_mut();
        give_buf(std::mem::take(&mut st.hard));
        give_buf(std::mem::take(&mut st.soft));
    }
}

/// [`sol::LaneHook`]: points take the current lanes. The second field is the switch
/// functions' scratch.
struct Hook(Rc<LoopRun>, RefCell<Vec<f64>>);

impl sol::LaneHook for Hook {
    fn stepper(&self, _n: usize, method: OdeMethod) -> Box<dyn sol::Stepper<f64>> {
        let run = self.0.clone();
        let m = match run.spec.methods.iter().position(|x| x.method == method) {
            Some(m) => m,
            None => {
                run.fail();
                0
            }
        };
        let mb = &run.spec.methods[m];
        let (cl, c) = (mb.cl, mb.c);
        {
            let mut st = run.st.borrow_mut();
            let st = &mut *st;
            st.active_m = m;
            if let Some(log) = st.log.as_mut() {
                // A replay zeroes the same slots.
                let zero = run.sl.carried[1] + c;
                log.push(Entry::NewStepper { zero });
                st.known[run.sl.carried[0]..zero].fill(true);
            }
        }
        // A fresh stepper's carried state is zero.
        {
            let sl = run.sl;
            let l = run.l;
            let mut buf = run.buf.borrow_mut();
            buf[sl.carried[0] * l..(sl.carried[1] + c) * l].fill(0.0);
            if let Some(r) = run.rows.as_ref() {
                let stride = sl.total * l;
                let mut tb = r.tb.borrow_mut();
                for sd in 0..r.seeds {
                    tb[sd * stride + sl.carried[0] * l..sd * stride + (sl.carried[1] + c) * l]
                        .fill(0.0);
                }
            }
        }
        Box::new(Lanes {
            u_new: vec![0.0; run.spec.n],
            run,
            m,
            cl,
            started: false,
            cur: 0,
            attempt_mark: None,
        })
    }
    fn begin(&self) {
        let run = &self.0;
        let (n, l) = (run.spec.n, run.l);
        run.buf.borrow_mut()[run.sl.u * l..(run.sl.u + n) * l]
            .copy_from_slice(&run.inputs[..n * l]);
        if let Some(r) = run.rows.as_ref() {
            let (stride, w_in) = (run.sl.total * l, (n + run.spec.n_caps) * l);
            let mut tb = r.tb.borrow_mut();
            for sd in 0..r.seeds {
                tb[sd * stride + run.sl.u * l..sd * stride + (run.sl.u + n) * l]
                    .copy_from_slice(&r.tin[sd * w_in..sd * w_in + n * l]);
            }
            for v in r.hard.borrow_mut().iter_mut().chain(r.soft.borrow_mut().iter_mut()) {
                v.clear();
            }
        }
        let mut st = run.st.borrow_mut();
        let st = &mut *st;
        st.hard.clear();
        st.soft.clear();
        if let Some(log) = st.log.as_mut() {
            // A checkpoint: the state's lanes are saved where a body first reads them.
            log.restart();
            log.push(Entry::Begin);
            st.known.fill(false);
            st.since_ckpt = 0;
        }
    }
    fn point(&self, soft: bool) {
        let mut st = self.0.st.borrow_mut();
        self.0.take_point(&mut st, soft, false);
    }
    fn interp(&self, theta: f64, dt: f64, i: usize) {
        let run = &self.0;
        let (n, l, sl) = (run.spec.n, run.l, run.sl);
        let mut st = run.st.borrow_mut();
        let st = &mut *st;
        let (m, idx) = (st.active_m, st.soft.len() / (n * l));
        if let Some(log) = st.log.as_mut() {
            log.push(Entry::Interp { m, idx, i, theta, dt, r: st.active_cur as u8 });
        }
        if st.pend.len() != n * l {
            st.pend.clear();
            st.pend.resize(n * l, 0.0);
        }
        // Every lane off the continuous extension, which is linear in the lanes: the step's
        // carried state at that lane's stride, from the state it started at.
        let cl = run.spec.methods[m].cl;
        let buf = run.buf.borrow();
        let base = sl.carried[st.active_cur] * l;
        for lane in 0..l {
            let c = sol::Carried::new(&buf[base + lane..], l);
            let u_old = buf[(sl.u + i) * l + lane];
            st.pend[i * l + lane] = cl.interp(c, theta, u_old, dt, i);
        }
        // The extension is linear in the lanes, so each seed's tangent is the same map of its
        // carried state's tangents.
        if let Some(r) = run.rows.as_ref() {
            let stride = sl.total * l;
            let tb = r.tb.borrow();
            for (sd, p) in r.pend.borrow_mut().iter_mut().enumerate() {
                if p.len() != n * l {
                    p.clear();
                    p.resize(n * l, 0.0);
                }
                let t = &tb[sd * stride..(sd + 1) * stride];
                for lane in 0..l {
                    let c = sol::Carried::new(&t[base + lane..], l);
                    let u_old = t[(sl.u + i) * l + lane];
                    p[i * l + lane] = cl.interp(c, theta, u_old, dt, i);
                }
            }
        }
    }
    fn interp_done(&self) {
        let mut st = self.0.st.borrow_mut();
        let st = &mut *st;
        st.soft.extend_from_slice(&st.pend);
        if let Some(r) = self.0.rows.as_ref() {
            for (s, p) in r.soft.borrow_mut().iter_mut().zip(r.pend.borrow().iter()) {
                s.extend_from_slice(p);
            }
        }
    }
    fn tail(&self, soft: bool, diverged: bool) {
        let mut st = self.0.st.borrow_mut();
        self.0.take_point(&mut st, soft, diverged);
    }
    fn switches(&self) -> usize {
        self.0.spec.jumps.len() / 2
    }
    fn force(&self, arm: Option<(usize, bool)>) {
        self.0.st.borrow_mut().force = arm.map(|(k, pos)| 2 * k + usize::from(pos));
    }
    fn switch_g(&self, u: &[f64], t: f64, out: &mut [f64]) {
        let run = &self.0;
        let (Some(b), Some(k), Some(idx)) = (&run.spec.sw_g, &run.kern.sw_f64, &run.kern.t.sw)
        else {
            return;
        };
        let (n, l) = (run.spec.n, run.l);
        let n_in = b.n_vars + b.caps.len();
        let mut buf = self.1.borrow_mut();
        buf.clear();
        buf.resize(idx.len(), 0.0);
        buf[..n].copy_from_slice(&u[..n]);
        buf[n] = t;
        for (j, &c) in b.caps.iter().enumerate() {
            buf[b.n_vars + j] = run.inputs[(n + c) * l];
        }
        // SAFETY: `idx` names every single-lane slot of `buf`, laid out as the body reads them.
        unsafe { k.call(buf.as_mut_ptr(), std::ptr::null_mut(), idx.as_ptr(), b.lits.as_ptr()) };
        if b.guarded && buf[n_in + b.n_out] != 1.0 {
            run.fail();
        }
        out.copy_from_slice(&buf[n_in..n_in + b.n_out]);
    }
    fn jump(&self, k: usize, pos: bool, t: f64) {
        let run = &self.0;
        let m = 2 * k + usize::from(pos);
        let (n, l, sl) = (run.spec.n, run.l, run.sl);
        run.buf.borrow_mut()[sl.t * l] = t;
        {
            // The jump writes only the lanes its states can carry; the rest of the slots it
            // writes into are what the state is copied from, so they start as zeros.
            let at = sl.carried[0] * l;
            run.buf.borrow_mut()[at..at + n * l].fill(0.0);
            if let Some(r) = run.rows.as_ref() {
                let stride = sl.total * l;
                let mut tb = r.tb.borrow_mut();
                for sd in 0..r.seeds {
                    tb[sd * stride + at..sd * stride + at + n * l].fill(0.0);
                }
            }
        }
        let (kern, table) = (&run.kern.jumps[m], &run.kern.t.jumps[m]);
        if !run.run(&run.spec.jumps[m], kern, table, m, 3, 0) {
            run.fail();
        }
        let src = sl.carried[0] * l;
        run.buf.borrow_mut().copy_within(src..src + n * l, sl.u * l);
        {
            // A replay copies the same lanes.
            let mut st = run.st.borrow_mut();
            if st.log.is_some() {
                for i in 0..n {
                    st.known[sl.u + i] = st.known[sl.carried[0] + i];
                }
            }
        }
        if let Some(r) = run.rows.as_ref() {
            let stride = sl.total * l;
            let mut tb = r.tb.borrow_mut();
            for sd in 0..r.seeds {
                let o = sd * stride;
                tb.copy_within(o + src..o + src + n * l, o + sl.u * l);
            }
        }
    }
}

/// A stepper over a loop call's lanes: every lane runs through the recorded bodies in the run's
/// buffer, and the driver's decisions (the error norm, the stiffness indicator, usability, the
/// continuous extension) read the value lane of the carried state in place
/// ([`sol::CarriedLayout`]), by the definitions the `f64` stepper's own reads call.
struct Lanes {
    run: Rc<LoopRun>,
    m: usize,
    cl: sol::CarriedLayout,
    /// Whether the carried state holds a step start for the current `(u, t)`.
    started: bool,
    u_new: Vec<f64>,
    /// Which carried region holds the current state.
    cur: usize,
    /// Where the run's logs stood before the last attempt's step body, while the driver has
    /// not yet accepted or rejected it ([`LoopRun::rewind`]).
    attempt_mark: Option<LogMark>,
}

impl Lanes {
    /// Run body `kind` (0 start, 1 step, 2 accept, `4 + j` forced step `j`); the carried
    /// regions swap.
    fn body(&mut self, kind: usize) {
        let run = &self.run;
        let (b, k, table) = run.kern.body(&run.spec, self.m, kind as u8, self.cur);
        if !run.run(b, k, table, self.m, kind as u8, self.cur) {
            run.fail();
        }
        self.cur = 1 - self.cur;
    }
    /// Read `f` off the value lane of the current carried state.
    pub fn value<R>(&self, f: impl FnOnce(sol::Carried<'_>) -> R) -> R {
        let (l, base) = (self.run.l, self.run.sl.carried[self.cur]);
        let buf = self.run.buf.borrow();
        f(sol::Carried::new(&buf[base * l..], l))
    }
}

impl sol::Stepper<f64> for Lanes {
    fn attempt(
        &mut self, _rhs: &sol::RhsG<'_, f64>, u: &[f64], _params: &[f64], t: f64, dt: f64,
        opts: &OdeSolverOptions,
    ) -> f64 {
        {
            let (l, ts) = (self.run.l, self.run.sl.t);
            let mut buf = self.run.buf.borrow_mut();
            buf[ts * l] = t;
            buf[(ts + 1) * l] = dt;
        }
        if !self.started {
            self.body(0);
        }
        let force = self.run.st.borrow().force;
        self.attempt_mark = Some(self.run.mark());
        self.body(force.map_or(1, |j| 4 + j));
        self.started = true;
        self.run.st.borrow_mut().active_cur = self.cur;
        let (l, base) = (self.run.l, self.run.sl.carried[self.cur]);
        let un = base + self.cl.u_new_at();
        let buf = self.run.buf.borrow();
        for (i, x) in self.u_new.iter_mut().enumerate() {
            *x = buf[(un + i) * l];
        }
        self.cl.err(sol::Carried::new(&buf[base * l..], l), u, dt, opts)
    }
    fn u_new(&self) -> &[f64] {
        &self.u_new
    }
    fn interpolate_component(&self, theta: f64, u_old: &[f64], dt: f64, i: usize) -> f64 {
        self.value(|c| self.cl.interp(c, theta, u_old[i], dt, i))
    }
    fn on_accept(&mut self) {
        self.attempt_mark = None;
        self.body(2);
        self.started = self.cl.start_kept_on_accept();
        self.run.accepted();
    }
    /// A rejected attempt leaves no trace (#3065): its step body leaves the logs, and the
    /// carried region it read is current again. The trial may have produced non-finite stages
    /// (a stage state overshooting where the right-hand side has no real value, as `f64::powf`
    /// of a negative base at a non-integer exponent), which the driver rejects on the value
    /// lane exactly as the `f64` stepper does; but kept in the log, the reverse carried the
    /// retry's adjoints back through that body's vector–Jacobian product, `0 · NaN = NaN` in
    /// every term of a stage nothing read, and every derivative of the subject came back `NaN`.
    /// The retry then reads the region the rejected attempt read, not the copies the attempt
    /// passed through, so nothing rests on a step body passing its inputs through bit for bit.
    fn on_reject(&mut self) {
        if let Some(m) = self.attempt_mark.take() {
            self.run.rewind(&m);
            self.cur = 1 - self.cur;
        }
    }
    fn err_exp(&self) -> f64 {
        self.cl.err_exp()
    }
    fn set_dense_required(&mut self, yes: bool) {
        // The bodies were recorded for the call's own read-outs.
        debug_assert_eq!(yes, !self.run.spec.interp_at.is_empty());
    }
    fn attempt_usable(&self) -> bool {
        self.value(|c| self.cl.usable(c))
    }
    fn stiffness_indicator(&self, dt: f64) -> Option<f64> {
        self.value(|c| self.cl.stiffness(c, dt))
    }
}

/// Run a loop call over `kern` (at `kern`'s layout, `l` lanes): `inputs` its inputs' lanes
/// (`[u0, captures]`), `out` its outputs' (every state component at each `saveat`, then each
/// `interp_at` time). `false` when another solver override is in force than the call was
/// recorded under, or a body's guard failed on some step. `log`, when given, receives the
/// run's events for its reverse.
#[allow(clippy::too_many_arguments)]
pub fn run_loop(
    spec: &Arc<LoopSpec>, kern: &Arc<LoopKernels>, l: usize, inputs: &[f64], out: &mut [f64],
    auto: &mut sol::OdeAutoSwitchState, log: Option<&mut Log>,
) -> bool {
    run_loop_g(spec, kern, l, inputs, out, auto, log, None)
}

/// A loop call along `seeds` directions at once (#2980): `kern` the kernels at the base layout
/// for [`super::Sweep::TangentRows`], `tin` per seed its inputs' tangents (laid out as
/// `inputs`), `tout` per seed its outputs' tangents (as `out`). The step decisions read the
/// values alone, so every seed takes the run's steps; each body runs its primal once and each
/// seed's tangent. `logs`, when given, receive the run's log in the first (its checkpoint
/// carrying every seed's tangents, [`Log`]); the others are left empty. [`run_loop_rev_rows`]
/// reverses every seed from it.
#[allow(clippy::too_many_arguments)]
pub fn run_loop_rows(
    spec: &Arc<LoopSpec>, kern: &Arc<LoopKernels>, l: usize, inputs: &[f64], tin: &[f64],
    seeds: usize, out: &mut [f64], tout: &mut [f64], auto: &mut sol::OdeAutoSwitchState,
    logs: Option<&mut [Log]>,
) -> bool {
    let mut main = logs.as_ref().map(|_| Log::take());
    let rows = RowsIo { tin, seeds, tout };
    let mut io = Some(rows);
    let ok = run_loop_g(spec, kern, l, inputs, out, auto, main.as_mut(), io.as_mut());
    if let (true, Some(logs), Some(mut main)) = (ok, logs, main) {
        for lg in logs.iter_mut() {
            lg.clear();
        }
        if let Some(first) = logs.first_mut() {
            std::mem::swap(first, &mut main);
        }
        main.give();
    }
    ok
}

/// A rows run's inputs and outputs ([`run_loop_rows`]).
struct RowsIo<'a> {
    tin: &'a [f64],
    seeds: usize,
    tout: &'a mut [f64],
}

#[allow(clippy::too_many_arguments)]
fn run_loop_g(
    spec: &Arc<LoopSpec>, kern: &Arc<LoopKernels>, l: usize, inputs: &[f64], out: &mut [f64],
    auto: &mut sol::OdeAutoSwitchState, log: Option<&mut Log>, rows: Option<&mut RowsIo<'_>>,
) -> bool {
    if sol::current_ode_override() != spec.ov {
        return false;
    }
    let mut log = log;
    let run = Rc::new(LoopRun::new(
        spec,
        kern,
        l,
        inputs,
        log.as_deref_mut().map(std::mem::take),
        rows.as_ref().map(|r| (r.tin, r.seeds)),
    ));
    let n = spec.n;
    // The driver's own right-hand side (its stiffness probes): the body at the value layout,
    // the captures at their value lanes.
    let rhs_run = run.clone();
    let rb = &spec.rhs;
    let n_in = rb.n_vars + rb.caps.len();
    let n_slots = n_in + rb.n_out + rb.guarded as usize;
    let mut rb_buf = take_buf();
    rb_buf.resize(n_slots, 0.0);
    for (j, &c) in rb.caps.iter().enumerate() {
        rb_buf[rb.n_vars + j] = inputs[(n + c) * l];
    }
    let rhs_buf = RefCell::new(rb_buf);
    let rhs_f = |u: &[f64], _p: &[f64], t: f64, du: &mut [f64]| {
        let r = &rhs_run;
        let b = &r.spec.rhs;
        let mut buf = rhs_buf.borrow_mut();
        buf[..n].copy_from_slice(&u[..n]);
        buf[n] = t;
        // SAFETY: `rhs_idx` names `n_slots` single-lane slots of `buf`.
        unsafe {
            r.kern.rhs_f64.call(
                buf.as_mut_ptr(),
                std::ptr::null_mut(),
                r.kern.t.rhs_idx.as_ptr(),
                b.lits.as_ptr(),
            )
        };
        if b.guarded && buf[n_in + b.n_out] != 1.0 {
            if super::debug() {
                eprintln!(
                    "kjit: loop rhs guard failed at t = {t:e}, u = {:?}, buf = {:?}, caps = {:?}",
                    &u[..n],
                    &buf[..],
                    b.caps
                );
            }
            r.fail();
        }
        du[..n].copy_from_slice(&buf[n_in..n_in + n]);
    };
    let mut u0 = take_buf();
    u0.extend((0..n).map(|j| inputs[j * l]));
    // The span, from the inputs where it moves with them.
    let end = |k: usize, rec: f64| spec.span_caps[k].map_or(rec, |c| inputs[(n + c) * l]);
    let t_span = (end(0, spec.t_span.0), end(1, spec.t_span.1));
    let moved_saveat;
    let saveat: &[f64] = if spec.end_save {
        let mut v = spec.saveat.clone();
        *v.last_mut().expect("the end") = t_span.1;
        moved_saveat = v;
        &moved_saveat
    } else {
        &spec.saveat
    };
    let hook: Rc<dyn sol::LaneHook> = Rc::new(Hook(run.clone(), RefCell::new(Vec::new())));
    let (hard, soft) = sol::with_lane_hook(hook, || {
        sol::integrate_nonlinear_f64(&rhs_f, &u0, t_span, saveat, &spec.interp_at, &spec.opts, auto)
    });
    give_buf(u0);
    give_buf(rhs_buf.into_inner());
    let mut st = run.st.borrow_mut();
    let nl = n * l;
    if !st.ok || st.hard.len() != hard.len() * nl || st.soft.len() != soft.len() * nl {
        if super::debug() {
            eprintln!(
                "kjit: loop run failed: ok {} hard {}/{} soft {}/{} span {:?} saveat {:?}",
                st.ok,
                st.hard.len() / nl,
                hard.len(),
                st.soft.len() / nl,
                soft.len(),
                t_span,
                saveat
            );
        }
        return false;
    }
    if let (Some(dst), Some(src)) = (log, st.log.take()) {
        *dst = src;
    }
    let nh = st.hard.len();
    out[..nh].copy_from_slice(&st.hard);
    out[nh..nh + st.soft.len()].copy_from_slice(&st.soft);
    if let (Some(io), Some(r)) = (rows, run.rows.as_ref()) {
        let w = nh + st.soft.len();
        let (hard, soft) = (r.hard.borrow(), r.soft.borrow());
        for sd in 0..io.seeds {
            let (h, s) = (&hard[sd], &soft[sd]);
            if h.len() != nh || s.len() != st.soft.len() {
                return false;
            }
            io.tout[sd * w..sd * w + nh].copy_from_slice(h);
            io.tout[sd * w + nh..(sd + 1) * w].copy_from_slice(s);
        }
    }
    true
}

/// The reverse of the log entries that are linear in the outputs' adjoints — a saved point
/// and an in-step read-out — over `nb` adjoint blocks of `out_adj` (a seed each in
/// [`run_loop_rev`], a value or tangent block in [`run_loop_rev_rows`]). A read-out is
/// linear in the step's carried state and its start state at its constant `(theta, dt)`;
/// its reverse is the transpose of that map, the coefficients read off the method's
/// [`sol::CarriedLayout`] by unit probes.
#[allow(clippy::too_many_arguments)]
fn rev_linear_entry(
    e: &Entry, spec: &LoopSpec, l: usize, nb: usize, out_adj: &[f64], ubar: &mut [f64],
    cbar: &mut Vec<f64>, probe: &mut Vec<f64>, a_c: &mut Vec<f64>,
) {
    let n_hard = spec.saveat.len();
    let nl = spec.n * l;
    let out_w = out_adj.len() / nb;
    match e {
        Entry::Point { soft, idx: k, diverged } => {
            let at = (if *soft { n_hard + k } else { *k }) * nl;
            for b in 0..nb {
                let src = &out_adj[b * out_w + at..b * out_w + at + nl];
                for (x, &g) in ubar[b * nl..(b + 1) * nl].iter_mut().zip(src) {
                    *x += if *diverged { g * f64::NAN } else { g };
                }
            }
        }
        Entry::Interp { m, idx: k, i, theta, dt, .. } => {
            let mb = &spec.methods[*m];
            let cl = mb.c * l;
            if cbar.len() != nb * cl {
                cbar.clear();
                cbar.resize(nb * cl, 0.0);
            }
            let a_u = interp_coefs(mb, *theta, *dt, *i, probe, a_c);
            let at = (n_hard + k) * nl + i * l;
            for b in 0..nb {
                for x in 0..l {
                    let g = out_adj[b * out_w + at + x];
                    ubar[b * nl + i * l + x] += g * a_u;
                    for (j, &a) in a_c.iter().enumerate() {
                        cbar[b * cl + j * l + x] += g * a;
                    }
                }
            }
        }
        _ => unreachable!("only the linear entries"),
    }
}

/// The coefficients of component `i` of method `mb`'s continuous extension, by unit probes: the
/// sample is `a_u·u_old[i] + Σ_j coef[j]·carried[j]`. Returns `a_u`.
fn interp_coefs(
    mb: &MethodBodies, theta: f64, dt: f64, i: usize, probe: &mut Vec<f64>, coef: &mut Vec<f64>,
) -> f64 {
    probe.clear();
    probe.resize(mb.c, 0.0);
    let a_u = mb.cl.interp(sol::Carried::new(probe, 1), theta, 1.0, dt, i);
    coef.clear();
    for j in 0..mb.c {
        probe[j] = 1.0;
        coef.push(mb.cl.interp(sol::Carried::new(probe, 1), theta, 0.0, dt, i));
        probe[j] = 0.0;
    }
    a_u
}

/// A reverse's view of its log's body inputs (#3078): the span between two checkpoints that
/// holds the body asked for, run forward again from its checkpoint — the saves restored where
/// the forward took them, the clock and captures set, each body's kernel at the forward's
/// layout through the forward's own index table — its bodies' inputs gathered as they go, laid
/// out as the log kept them before: per body its variables, `w` lanes each (values, then per
/// seed of a rows run its tangents). The forward is deterministic and every tier of a kernel
/// computes the same bits, so every input a body reads is the forward's own; one it does not
/// read, or only passes through, is whatever the replay holds there, which neither its
/// outputs that are read later nor its reverse's adjoints look at.
struct Regen {
    /// The entries regenerated, `lo..=hi`; `hi < lo` before the first.
    lo: usize,
    hi: usize,
    /// Per entry of the span, where its body's inputs start in `vars`.
    offs: Vec<usize>,
    vars: Vec<f64>,
    buf: Vec<f64>,
    tb: Vec<f64>,
}

impl Regen {
    fn new() -> Regen {
        Regen { lo: 1, hi: 0, offs: take_idx(), vars: take_buf(), buf: take_buf(), tb: take_buf() }
    }

    /// Where body entry `i`'s inputs start in `self.vars`.
    fn at(&mut self, spec: &LoopSpec, log: &Log, i: usize) -> usize {
        if !(self.lo..=self.hi).contains(&i) {
            let lo = log.entries[..=i]
                .iter()
                .rposition(|e| matches!(e, Entry::Begin | Entry::Ckpt))
                .unwrap_or(0);
            self.replay(spec, log, lo, i);
        }
        self.offs[i - self.lo]
    }

    /// Run the forward of entries `lo..=hi` again (`lo` a checkpoint), gathering every body's
    /// inputs; the last body's kernel need not run.
    fn replay(&mut self, spec: &LoopSpec, log: &Log, lo: usize, hi: usize) {
        let kern = log.kern.as_ref().expect("a log keeps its kernels");
        let (l, seeds) = (log.l, log.seeds);
        let (sl, n, nc) = (kern.sl, spec.n, spec.n_caps);
        let stride = sl.total * l;
        let (buf, tb) = (&mut self.buf, &mut self.tb);
        buf.clear();
        buf.resize(stride, 0.0);
        tb.clear();
        tb.resize(seeds * stride, 0.0);
        buf[sl.caps * l..(sl.caps + nc) * l].copy_from_slice(&log.caps[..nc * l]);
        for sd in 0..seeds {
            let o = sd * stride + sl.caps * l;
            tb[o..o + nc * l].copy_from_slice(&log.caps[(1 + sd) * nc * l..(2 + sd) * nc * l]);
        }
        self.offs.clear();
        self.vars.clear();
        for i in lo..=hi {
            match log.entries[i] {
                Entry::NewStepper { zero } => {
                    let z = sl.carried[0] * l..zero * l;
                    buf[z.clone()].fill(0.0);
                    for sd in 0..seeds {
                        tb[sd * stride + z.start..sd * stride + z.end].fill(0.0);
                    }
                    self.offs.push(usize::MAX);
                }
                Entry::Body { m, kind, r, t, dt, save, n_save } => {
                    let (b, k, table) = kern.body(spec, m, kind, r as usize);
                    let live = kern.live(l, m, kind);
                    for q in save as usize..(save + n_save) as usize {
                        let s = log.saves[q] as usize;
                        let v = &log.vals[log.at[q]..];
                        // The variable the forward saved it at: the first of its reads.
                        let var = (0..b.n_vars).find(|&j| b.reads[j] && table[j] as usize == s);
                        let lanes =
                            live.and_then(|x| x.of(var.expect("a saved slot is read by its body")));
                        let put = |dst: &mut [f64], v: &[f64]| match lanes {
                            Some(lanes) => {
                                dst.fill(0.0);
                                for (&k, &x) in lanes.iter().zip(v) {
                                    dst[k as usize] = x;
                                }
                            }
                            None => dst.copy_from_slice(&v[..l]),
                        };
                        let per = lanes.map_or(l, <[u32]>::len);
                        put(&mut buf[s * l..(s + 1) * l], v);
                        for sd in 0..seeds {
                            put(
                                &mut tb[sd * stride + s * l..sd * stride + (s + 1) * l],
                                &v[(1 + sd) * per..],
                            );
                        }
                    }
                    buf[sl.t * l] = t;
                    buf[(sl.t + 1) * l] = dt;
                    let at = self.vars.len();
                    self.offs.push(at);
                    for &s in &table[..b.n_vars] {
                        let s = s as usize;
                        self.vars.extend_from_slice(&buf[s * l..(s + 1) * l]);
                        for sd in 0..seeds {
                            self.vars.extend_from_slice(
                                &tb[sd * stride + s * l..sd * stride + (s + 1) * l],
                            );
                        }
                    }
                    #[cfg(any(test, feature = "test-support"))]
                    {
                        REPLAYED.with(|c| c.set(c.get() + 1));
                        let w = log.w();
                        let fa = log.full_at[i];
                        let full = &log.full[fa..fa + b.n_vars * w];
                        let got = &mut self.vars[at..];
                        for (j, &read) in b.reads.iter().enumerate() {
                            let (x, y) = (&got[j * w..(j + 1) * w], &full[j * w..(j + 1) * w]);
                            assert!(
                                !read || x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits()),
                                "a replayed body input differs from the forward's: entry {i}, \
                                 method {m} kind {kind} variable {j}: {x:?} vs {y:?}"
                            );
                        }
                        if REPLAY_FROM_FULL.with(std::cell::Cell::get) {
                            got[..full.len()].copy_from_slice(full);
                        }
                    }
                    if i == hi {
                        continue;
                    }
                    if kind == 3 {
                        // As the forward's jump: its destination starts as zeros.
                        let at = sl.carried[0] * l;
                        buf[at..at + n * l].fill(0.0);
                        for sd in 0..seeds {
                            tb[sd * stride + at..sd * stride + at + n * l].fill(0.0);
                        }
                    }
                    // SAFETY: as `LoopRun::run`: the forward's kernel through its own table over
                    // a buffer laid out as the forward's (and each seed's block of `tb`).
                    if seeds > 0 {
                        unsafe {
                            k.call_seeds(
                                buf.as_mut_ptr(),
                                tb.as_mut_ptr(),
                                stride,
                                seeds,
                                table.as_ptr(),
                                b.lits.as_ptr(),
                            )
                        }
                    } else {
                        unsafe {
                            k.call(
                                buf.as_mut_ptr(),
                                std::ptr::null_mut(),
                                table.as_ptr(),
                                b.lits.as_ptr(),
                            )
                        }
                    }
                    if kind == 3 {
                        let src = sl.carried[0] * l;
                        buf.copy_within(src..src + n * l, sl.u * l);
                        for sd in 0..seeds {
                            let o = sd * stride;
                            tb.copy_within(o + src..o + src + n * l, o + sl.u * l);
                        }
                    }
                }
                _ => self.offs.push(usize::MAX),
            }
        }
        self.lo = lo;
        self.hi = hi;
    }
}

impl Drop for Regen {
    fn drop(&mut self) {
        give_idx(std::mem::take(&mut self.offs));
        for b in [&mut self.vars, &mut self.buf, &mut self.tb] {
            give_buf(std::mem::take(b));
        }
    }
}

thread_local! {
    /// Offset tables of finished reverses, for the next on this thread.
    static IDX: RefCell<Vec<Vec<usize>>> = const { RefCell::new(Vec::new()) };
}

fn take_idx() -> Vec<usize> {
    let mut v = IDX.with(|b| b.borrow_mut().pop()).unwrap_or_default();
    v.clear();
    v
}

fn give_idx(v: Vec<usize>) {
    IDX.with(|p| {
        let mut p = p.borrow_mut();
        if p.len() < 16 {
            p.push(v);
        }
    });
}

/// The reverse of a loop call over `rev`'s reverse kernels at `l` lanes: from the adjoints of its
/// outputs `out_adj`, add those of its inputs into `in_adj` (both laid out as `run_loop`'s,
/// one block per seed of `seeds`). `log` is the forward run's, at `hl ≥ l` lanes: a reverse at
/// a layout whose lanes are a prefix of the forward's reads each body input's leading `l`
/// lanes, regenerated from the log's checkpoints (`Regen`). A discrete adjoint: every lane
/// operation of the run was a recorded body, so the log replayed backward through the bodies'
/// reverse passes is exact; each body's recomputed forward is shared by the seeds. An in-step
/// read-out is linear in the step's carried state and its start state, at its constant
/// `(theta, dt)`: its reverse is the transpose of that map, the coefficients read off the
/// method's [`sol::CarriedLayout`] by unit probes.
#[allow(clippy::too_many_arguments)]
pub fn run_loop_rev(
    spec: &LoopSpec, rev: &LoopKernels, l: usize, inputs: &[f64], log: &Log, hl: usize,
    seeds: usize, out_adj: &[f64], in_adj: &mut [f64],
) -> bool {
    let n = spec.n;
    let in_w = in_adj.len() / seeds;
    let nl = n * l;
    let cap_w = spec.n_caps * l;
    let mut ubar = take_buf();
    ubar.resize(seeds * nl, 0.0);
    let mut capbar = take_buf();
    capbar.resize(seeds * cap_w, 0.0);
    if log.l != hl || log.seeds != 0 {
        return false;
    }
    let (mut cbar, mut base, mut adj) = (take_buf(), take_buf(), take_buf());
    let (mut probe, mut a_c) = (take_buf(), take_buf());
    let mut rg = Regen::new();
    let mut table = Vec::new();
    for (i, e) in log.entries.iter().enumerate().rev() {
        match e {
            Entry::Point { .. } | Entry::Interp { .. } => rev_linear_entry(
                e, spec, l, seeds, out_adj, &mut ubar, &mut cbar, &mut probe, &mut a_c,
            ),
            Entry::NewStepper { .. } => cbar.clear(),
            Entry::Ckpt => {}
            // A jump (#2649): its new state's adjoint is the state's; its inputs' come back.
            Entry::Body { m, kind: 3, .. } => {
                let b = &spec.jumps[*m];
                let k = &rev.jumps[*m];
                let n_in = b.n_vars + b.caps.len();
                let n_slots = n_in + b.n_out + b.guarded as usize;
                let w = n_slots * l;
                base.clear();
                base.resize(w, 0.0);
                let at = rg.at(spec, log, i);
                for j in 0..b.n_vars {
                    base[j * l..(j + 1) * l]
                        .copy_from_slice(&rg.vars[at + j * hl..at + j * hl + l]);
                }
                for (j, &cp) in b.caps.iter().enumerate() {
                    base[(b.n_vars + j) * l..(b.n_vars + j + 1) * l]
                        .copy_from_slice(&inputs[(n + cp) * l..(n + cp + 1) * l]);
                }
                adj.clear();
                adj.resize(seeds * w, 0.0);
                for sd in 0..seeds {
                    adj[sd * w + n_in * l..sd * w + n_in * l + nl]
                        .copy_from_slice(&ubar[sd * nl..(sd + 1) * nl]);
                }
                // SAFETY: as the method bodies' reverse below.
                unsafe {
                    rev_body(
                        k,
                        &mut base,
                        &mut adj,
                        w,
                        seeds,
                        &rev.t.iota[..n_slots],
                        &b.lits,
                        &mut table,
                    )
                };
                for sd in 0..seeds {
                    let a = &adj[sd * w..(sd + 1) * w];
                    let cap = &mut capbar[sd * cap_w..(sd + 1) * cap_w];
                    for (j, &cp) in b.caps.iter().enumerate() {
                        for x in 0..l {
                            cap[cp * l + x] += a[(b.n_vars + j) * l + x];
                        }
                    }
                    ubar[sd * nl..(sd + 1) * nl].copy_from_slice(&a[..nl]);
                }
            }
            Entry::Begin => {
                for sd in 0..seeds {
                    for (x, &g) in in_adj[sd * in_w..sd * in_w + nl]
                        .iter_mut()
                        .zip(&ubar[sd * nl..(sd + 1) * nl])
                    {
                        *x += g;
                    }
                }
                break;
            }
            Entry::Body { m, kind, .. } => {
                let mb = &spec.methods[*m];
                let c = mb.c;
                let cl = c * l;
                if cbar.len() != seeds * cl {
                    cbar.clear();
                    cbar.resize(seeds * cl, 0.0);
                }
                let (b, k) = match kind {
                    0 => (&mb.start, &rev.methods[*m][0]),
                    1 => (&mb.step, &rev.methods[*m][1]),
                    2 => (&mb.accept, &rev.methods[*m][2]),
                    // A forced step (#2649) is a step.
                    j => (&mb.forced[*j as usize - 4], &rev.forced[*m][*j as usize - 4]),
                };
                let n_in = b.n_vars + b.caps.len();
                let n_slots = n_in + b.n_out + b.guarded as usize;
                let w = n_slots * l;
                base.clear();
                base.resize(w, 0.0);
                let at = rg.at(spec, log, i);
                for j in 0..b.n_vars {
                    base[j * l..(j + 1) * l]
                        .copy_from_slice(&rg.vars[at + j * hl..at + j * hl + l]);
                }
                for (j, &cp) in b.caps.iter().enumerate() {
                    base[(b.n_vars + j) * l..(b.n_vars + j + 1) * l]
                        .copy_from_slice(&inputs[(n + cp) * l..(n + cp + 1) * l]);
                }
                adj.clear();
                adj.resize(seeds * w, 0.0);
                // The outputs' adjoints: the carried state's, and an accept's new state's.
                for sd in 0..seeds {
                    let a = &mut adj[sd * w..(sd + 1) * w];
                    a[n_in * l..n_in * l + cl].copy_from_slice(&cbar[sd * cl..(sd + 1) * cl]);
                    if *kind == 2 {
                        a[n_in * l + cl..n_in * l + cl + nl]
                            .copy_from_slice(&ubar[sd * nl..(sd + 1) * nl]);
                    }
                }
                // SAFETY: as `LoopRun::call`; each seed's `adj` block is laid out like `base`,
                // whose slots in order `rev.iota` names.
                unsafe {
                    rev_body(
                        k,
                        &mut base,
                        &mut adj,
                        w,
                        seeds,
                        &rev.t.iota[..n_slots],
                        &b.lits,
                        &mut table,
                    )
                };
                for sd in 0..seeds {
                    let a = &adj[sd * w..(sd + 1) * w];
                    let cap = &mut capbar[sd * cap_w..(sd + 1) * cap_w];
                    for (j, &cp) in b.caps.iter().enumerate() {
                        for x in 0..l {
                            cap[cp * l + x] += a[(b.n_vars + j) * l + x];
                        }
                    }
                    let (ub, cb) =
                        (&mut ubar[sd * nl..(sd + 1) * nl], &mut cbar[sd * cl..(sd + 1) * cl]);
                    if *kind == 2 {
                        // An accept reads the carried state only; the state it replaced is
                        // read by the bodies before it.
                        cb.copy_from_slice(&a[..cl]);
                        ub.fill(0.0);
                    } else {
                        for (x, &g) in ub.iter_mut().zip(&a[..nl]) {
                            *x += g;
                        }
                        cb.copy_from_slice(&a[nl..nl + cl]);
                    }
                }
            }
        }
    }
    for sd in 0..seeds {
        for (x, &g) in in_adj[sd * in_w + nl..(sd + 1) * in_w]
            .iter_mut()
            .zip(&capbar[sd * cap_w..(sd + 1) * cap_w])
        {
            *x += g;
        }
    }
    for b in [ubar, capbar, cbar, base, adj, probe, a_c] {
        give_buf(b);
    }
    true
}

/// The reverse of a taped run ([`super::Sweep::Taped`]) over `rev`, the bodies' reverses from their
/// tapes: the discrete adjoint of the steps as they were taken, each body's at the values its
/// forward kept, so the run is integrated once. The adjoints live in the run's own slots
/// ([`Slots`]), one block per seed, and each body reads and adds to them in place through the
/// forward's index table: `du` of its outputs in, its inputs' and captures' out. Everything
/// else is as [`run_loop_rev`].
pub fn run_loop_from_tape(
    spec: &LoopSpec, rev: &LoopKernels, l: usize, log: &Log, seeds: usize, out_adj: &[f64],
    in_adj: &mut [f64],
) -> bool {
    if log.l != l || log.seeds != 0 {
        return false;
    }
    let (sl, nl) = (rev.sl, spec.n * l);
    let stride = sl.total * l;
    let mut adj = take_buf();
    adj.resize(seeds * stride, 0.0);
    let fill = |adj: &mut [f64], at: usize, slots: usize| {
        for a in adj.chunks_exact_mut(stride) {
            a[at * l..(at + slots) * l].fill(0.0);
        }
    };
    let out_w = out_adj.len() / seeds;
    let n_hard = spec.saveat.len();
    let (mut probe, mut coef, mut twice) = (take_buf(), take_buf(), Vec::new());
    for e in log.entries.iter().rev() {
        match *e {
            Entry::Point { soft, idx, diverged } => {
                let at = (if soft { n_hard + idx } else { idx }) * nl;
                for (a, g) in adj.chunks_exact_mut(stride).zip(out_adj.chunks_exact(out_w)) {
                    for (x, &g) in a[sl.u * l..][..nl].iter_mut().zip(&g[at..at + nl]) {
                        *x += if diverged { g * f64::NAN } else { g };
                    }
                }
            }
            Entry::Interp { m, idx, i, theta, dt, r } => {
                let mb = &spec.methods[m];
                let a_u = interp_coefs(mb, theta, dt, i, &mut probe, &mut coef);
                let (at, c0) = ((n_hard + idx) * nl + i * l, sl.carried[r as usize]);
                for (a, g) in adj.chunks_exact_mut(stride).zip(out_adj.chunks_exact(out_w)) {
                    for (x, &g) in g[at..at + l].iter().enumerate() {
                        a[(sl.u + i) * l + x] += g * a_u;
                        for (j, &c) in coef.iter().enumerate() {
                            a[(c0 + j) * l + x] += g * c;
                        }
                    }
                }
            }
            // The carried state starts fresh: nothing before it is read through it.
            Entry::NewStepper { .. } => fill(&mut adj, sl.carried[0], sl.t - sl.carried[0]),
            Entry::Ckpt => {}
            Entry::Begin => break,
            Entry::Body { m, kind, r, save, .. } => {
                let (b, k, table) = rev.body(spec, m, kind, r as usize);
                if kind == 3 {
                    // The state after a jump is the copy of what the jump wrote.
                    for a in adj.chunks_exact_mut(stride) {
                        a.copy_within(sl.u * l..sl.u * l + nl, sl.carried[0] * l);
                    }
                    fill(&mut adj, sl.u, spec.n);
                } else {
                    // The region the body read is dead after it: its adjoints start here.
                    fill(&mut adj, sl.carried[r as usize], spec.methods[m].c);
                }
                let tape = log.tape[save as usize..][..k.tape].as_ptr() as *mut f64;
                // A gradient's two adjoints are one call's, through a doubled table.
                let (table, stride, seeds) = if k.rows {
                    k.doubled(table, sl.total as u32, &mut twice);
                    (&twice[..], 2 * stride, 1)
                } else {
                    (table, stride, seeds)
                };
                let at = adj.as_mut_ptr();
                // SAFETY: `table` names slots below `sl.total`, each seed's block of `adj` holds
                // as many, and the kernel reads `k.tape` doubles of its tape.
                unsafe { k.call_seeds(tape, at, stride, seeds, table.as_ptr(), b.lits.as_ptr()) };
                match kind {
                    // An accept writes the state without reading it.
                    2 => fill(&mut adj, sl.u, spec.n),
                    3 => fill(&mut adj, sl.carried[0], spec.n),
                    _ => {}
                }
            }
        }
    }
    let in_w = in_adj.len() / seeds;
    for (a, g) in adj.chunks_exact(stride).zip(in_adj.chunks_exact_mut(in_w)) {
        let (u, caps) = (&a[sl.u * l..][..nl], &a[sl.caps * l..][..spec.n_caps * l]);
        for (x, &g) in g.iter_mut().zip(u.iter().chain(caps)) {
            *x += g;
        }
    }
    for b in [adj, probe, coef] {
        give_buf(b);
    }
    true
}

/// A body's reverse over `seeds` adjoint blocks of `w` lanes; [`super::Sweep::Gradient`]'s
/// kernel takes its two through a doubled slot table.
///
/// # Safety
/// As [`Tiered::call_seeds`], `iota` the body's slots in order.
#[allow(clippy::too_many_arguments)]
unsafe fn rev_body(
    k: &Tiered, base: &mut [f64], adj: &mut [f64], w: usize, seeds: usize, iota: &[u32],
    lits: &[f64], table: &mut Vec<u32>,
) {
    let (b, a) = (base.as_mut_ptr(), adj.as_mut_ptr());
    if k.rows {
        k.doubled(iota, iota.len() as u32, table);
        k.call_seeds(b, a, 2 * w, 1, table.as_ptr(), lits.as_ptr());
    } else {
        k.call_seeds(b, a, w, seeds, iota.as_ptr(), lits.as_ptr());
    }
}

/// [`run_loop_rev`] for a rows forward (#2980, `super::Sweep::TangentReverseRows` kernels at
/// the base layout, `l` lanes): forward over reverse with the adjoint seed every seed shares.
/// The adjoints are blocks — block 0 their values, block `1 + s` seed `s`'s tangents of them —
/// and every step of the reverse that is linear in them (points, the continuous extension, a
/// fresh stepper, the inputs at the start) applies to each block as `run_loop_rev`'s seeds;
/// a body runs its reverse once and each seed's tangent of it, on the shared `[values |
/// adjoint values]` and each seed's `[tangents | adjoint tangents]` through a doubled slot
/// table. `inputs`/`tin` the values and per-seed tangents of the call's inputs, `logs` the
/// seeds' logs ([`run_loop_rows`]: the first holds the run's, every seed's tangents in its
/// checkpoint), `out_adj`/`in_adj` laid out by block.
#[allow(clippy::too_many_arguments)]
pub fn run_loop_rev_rows(
    spec: &LoopSpec, rev: &LoopKernels, l: usize, inputs: &[f64], tin: &[f64], logs: &[&Log],
    out_adj: &[f64], in_adj: &mut [f64],
) -> bool {
    let seeds = logs.len();
    let Some(log) = logs.first() else {
        return false;
    };
    if log.seeds != seeds || log.l != l {
        return false;
    }
    let blocks = 1 + seeds;
    let n = spec.n;
    let in_w = in_adj.len() / blocks;
    let nl = n * l;
    let cap_w = spec.n_caps * l;
    let w_in = (n + spec.n_caps) * l;
    let mut ubar = vec![0.0; blocks * nl];
    let mut capbar = vec![0.0; blocks * cap_w];
    let (mut cbar, mut probe, mut a_c) = (Vec::new(), Vec::new(), Vec::new());
    // A body's reverse: the shared buffer and each seed's, through the doubled table — buffers
    // reused across the run's bodies.
    let (mut sh, mut ts, mut tbl) = (Vec::new(), Vec::new(), Vec::new());
    let mut rg = Regen::new();
    for (i, e) in log.entries.iter().enumerate().rev() {
        match e {
            Entry::Point { .. } | Entry::Interp { .. } => rev_linear_entry(
                e, spec, l, blocks, out_adj, &mut ubar, &mut cbar, &mut probe, &mut a_c,
            ),
            Entry::NewStepper { .. } => cbar.clear(),
            Entry::Ckpt => {}
            Entry::Body { m, kind: 3, .. } => {
                let b = &spec.jumps[*m];
                let k = &rev.jumps[*m];
                let n_in = b.n_vars + b.caps.len();
                let at = rg.at(spec, log, i);
                let w = rows_body_inputs(
                    b,
                    l,
                    n,
                    w_in,
                    seeds,
                    &rg.vars[at..],
                    inputs,
                    tin,
                    &mut sh,
                    &mut ts,
                );
                for bk in 0..blocks {
                    let a = rows_block(&mut sh, &mut ts, w, bk);
                    a[n_in * l..n_in * l + nl].copy_from_slice(&ubar[bk * nl..(bk + 1) * nl]);
                }
                rows_body_call(k, b, l, seeds, &mut sh, &mut ts, &mut tbl);
                for bk in 0..blocks {
                    let a = rows_block(&mut sh, &mut ts, w, bk);
                    for (j, &cp) in b.caps.iter().enumerate() {
                        for x in 0..l {
                            capbar[bk * cap_w + cp * l + x] += a[(b.n_vars + j) * l + x];
                        }
                    }
                    ubar[bk * nl..(bk + 1) * nl].copy_from_slice(&a[..nl]);
                }
            }
            Entry::Begin => {
                for bk in 0..blocks {
                    for (x, &g) in in_adj[bk * in_w..bk * in_w + nl]
                        .iter_mut()
                        .zip(&ubar[bk * nl..(bk + 1) * nl])
                    {
                        *x += g;
                    }
                }
                break;
            }
            Entry::Body { m, kind, .. } => {
                let mb = &spec.methods[*m];
                let c = mb.c;
                let cl = c * l;
                if cbar.len() != blocks * cl {
                    cbar.clear();
                    cbar.resize(blocks * cl, 0.0);
                }
                let (b, k) = match kind {
                    0 => (&mb.start, &rev.methods[*m][0]),
                    1 => (&mb.step, &rev.methods[*m][1]),
                    2 => (&mb.accept, &rev.methods[*m][2]),
                    j => (&mb.forced[*j as usize - 4], &rev.forced[*m][*j as usize - 4]),
                };
                let n_in = b.n_vars + b.caps.len();
                let accept = *kind == 2;
                let at = rg.at(spec, log, i);
                let w = rows_body_inputs(
                    b,
                    l,
                    n,
                    w_in,
                    seeds,
                    &rg.vars[at..],
                    inputs,
                    tin,
                    &mut sh,
                    &mut ts,
                );
                for bk in 0..blocks {
                    let a = rows_block(&mut sh, &mut ts, w, bk);
                    a[n_in * l..n_in * l + cl].copy_from_slice(&cbar[bk * cl..(bk + 1) * cl]);
                    if accept {
                        a[n_in * l + cl..n_in * l + cl + nl]
                            .copy_from_slice(&ubar[bk * nl..(bk + 1) * nl]);
                    }
                }
                rows_body_call(k, b, l, seeds, &mut sh, &mut ts, &mut tbl);
                for bk in 0..blocks {
                    let a = rows_block(&mut sh, &mut ts, w, bk);
                    for (j, &cp) in b.caps.iter().enumerate() {
                        for x in 0..l {
                            capbar[bk * cap_w + cp * l + x] += a[(b.n_vars + j) * l + x];
                        }
                    }
                    let (u, c) =
                        (&mut ubar[bk * nl..(bk + 1) * nl], &mut cbar[bk * cl..(bk + 1) * cl]);
                    if accept {
                        c.copy_from_slice(&a[..cl]);
                        u.fill(0.0);
                    } else {
                        for (x, &g) in u.iter_mut().zip(&a[..nl]) {
                            *x += g;
                        }
                        c.copy_from_slice(&a[nl..nl + cl]);
                    }
                }
            }
        }
    }
    for bk in 0..blocks {
        for (x, &g) in in_adj[bk * in_w + nl..(bk + 1) * in_w]
            .iter_mut()
            .zip(&capbar[bk * cap_w..(bk + 1) * cap_w])
        {
            *x += g;
        }
    }
    true
}

/// A rows reverse body's inputs (#2980): the shared `[values | ·]` and each seed's `[tangents |
/// ·]` from `vars` (per variable its values, then each seed's tangents: [`Regen`]), the
/// captures from the call's inputs; the adjoint halves zeroed. Returns the half width `w`
/// (`n_slots × l`).
#[allow(clippy::too_many_arguments)]
fn rows_body_inputs(
    b: &LoopBody, l: usize, n: usize, w_in: usize, seeds: usize, vars: &[f64], inputs: &[f64],
    tin: &[f64], sh: &mut Vec<f64>, ts: &mut Vec<f64>,
) -> usize {
    let hl = (1 + seeds) * l;
    let n_slots = b.n_vars + b.caps.len() + b.n_out + b.guarded as usize;
    let w = n_slots * l;
    sh.clear();
    sh.resize(2 * w, 0.0);
    ts.clear();
    ts.resize(seeds * 2 * w, 0.0);
    for j in 0..b.n_vars {
        sh[j * l..(j + 1) * l].copy_from_slice(&vars[j * hl..j * hl + l]);
        for sd in 0..seeds {
            let o = j * hl + (1 + sd) * l;
            ts[sd * 2 * w + j * l..sd * 2 * w + (j + 1) * l].copy_from_slice(&vars[o..o + l]);
        }
    }
    for (j, &cp) in b.caps.iter().enumerate() {
        let o = (b.n_vars + j) * l;
        sh[o..o + l].copy_from_slice(&inputs[(n + cp) * l..(n + cp + 1) * l]);
        for sd in 0..seeds {
            ts[sd * 2 * w + o..sd * 2 * w + o + l]
                .copy_from_slice(&tin[sd * w_in + (n + cp) * l..sd * w_in + (n + cp + 1) * l]);
        }
    }
    w
}

/// Block `bk`'s adjoint half: the shared buffer's for block 0, seed `bk − 1`'s after.
fn rows_block<'a>(sh: &'a mut [f64], ts: &'a mut [f64], w: usize, bk: usize) -> &'a mut [f64] {
    if bk == 0 {
        &mut sh[w..2 * w]
    } else {
        let o = (bk - 1) * 2 * w;
        &mut ts[o + w..o + 2 * w]
    }
}

/// A rows reverse body's kernel over the shared buffer and every seed's, through its doubled
/// table (built into `tbl`).
fn rows_body_call(
    k: &Tiered, b: &LoopBody, l: usize, seeds: usize, sh: &mut [f64], ts: &mut [f64],
    tbl: &mut Vec<u32>,
) {
    let n_slots = b.n_vars + b.caps.len() + b.n_out + b.guarded as usize;
    let iota: Vec<u32> = (0..n_slots as u32).collect();
    k.doubled(&iota, n_slots as u32, tbl);
    let t2 = &tbl[..];
    // SAFETY: `t2` names slots below `2·n_slots`, whose `l` lanes `sh` and each seed's block of
    // `ts` hold.
    unsafe {
        k.call_seeds(
            sh.as_mut_ptr(),
            ts.as_mut_ptr(),
            2 * n_slots * l,
            seeds,
            t2.as_ptr(),
            b.lits.as_ptr(),
        )
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ode::solver::{OdeAutoSwitchState, OdeSolverOptions};

    /// The loop call one ODE segment records: `states` decaying states, sampled at the span's
    /// end and at `soft`.
    fn segment(states: usize, rate: f64, span: f64, soft: &[f64]) -> Arc<LoopSpec> {
        let _rec = begin();
        let eta = Tr::eta(0, 0.1);
        let k = |c: f64| Tr::from_f64(c);
        let p = [k(rate) * eta.exp()];
        let u0: Vec<Tr> = (0..states).map(|j| k(1.0 + j as f64) + k(0.2) * eta).collect();
        let rhs = |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| {
            for j in 0..u.len() {
                du[j] = -p[0] * u[j];
            }
        };
        let opts = OdeSolverOptions { reltol: 1e-3, abstol: 1e-5, ..Default::default() };
        let mut auto = OdeAutoSwitchState::default();
        let (hard, sof) =
            Tr::ode_segment(&rhs, &u0, (0.0, span), &p, &[span], soft, &opts, &mut auto)
                .expect("records as a loop call");
        let y: Vec<u32> =
            hard.iter().chain(&sof).flat_map(|s| s.u.iter().map(|v| v.reg())).collect();
        let rec = end(Some(y)).expect("records");
        rec.loops
            .iter()
            .find_map(|c| match c {
                CallKind::Ode(s) => Some(s.clone()),
                _ => None,
            })
            .expect("one loop call")
    }

    /// A segment whose recording fails while its bodies are recorded is not integrated over the
    /// recording type (#3161): the solve hands back the entry state at every time, so the
    /// right-hand side runs only for the bodies, never once per adaptive step into a recording
    /// about to be discarded. Measured on a 20/h decay over two weeks at `reltol = 1e-8`: 14
    /// right-hand-side calls (the bodies), against 399 with the generic driver. Mutation: return
    /// `None` from `Tr::ode_segment` when the recording has failed (the fall-through before the
    /// fix) -> 399 calls fails the bound, and the outputs are integrated values, not the entry
    /// state.
    #[test]
    fn a_segment_whose_bodies_fail_is_not_traced_step_by_step() {
        let calls = std::cell::Cell::new(0usize);
        let _rec = begin();
        let eta = Tr::eta(0, 0.1);
        let p = [Tr::from_f64(20.0) * eta.exp()];
        let u0 = [Tr::from_f64(1.0) + Tr::from_f64(0.2) * eta];
        let rhs = |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| {
            calls.set(calls.get() + 1);
            // The failure a replay meeting another structure sets mid-recording.
            fail_subject("another structure than its template");
            du[0] = -p[0] * u[0];
        };
        let opts = OdeSolverOptions { method: OdeMethod::Auto, reltol: 1e-8, ..Default::default() };
        let mut auto = OdeAutoSwitchState::default();
        let out = crate::ode::solver::solve_ode_g_with_auto_state(
            &rhs,
            &u0,
            (0.0, 336.0),
            &p,
            &[1.0, 336.0],
            &opts,
            &mut auto,
        );
        let failed = end(Some(out.iter().map(|s| s.u[0].reg()).collect()));
        assert_eq!(failed.err().expect("the recording fails").1, FailScope::Subject);
        assert!(calls.get() < 50, "{} right-hand-side calls: the segment was traced", calls.get());
        for s in &out {
            assert_eq!(s.u[0].v, u0[0].v, "the entry state stands in at t = {}", s.t);
        }
    }

    /// A call's slot tables follow from its shape alone, so every layout of a plan and every
    /// subject whose segment has the same shape share one copy (#3079: on e7070 the per-plan,
    /// per-layout copies peaked at 658 MB against 0.34 MB distinct). Dies when `resolve` builds
    /// its own tables again (the layouts or the two segments stop sharing), and when the shared
    /// copy is not the one the call's own shape gives (a key coarser than the content: the
    /// three-state segment would get the two-state tables).
    #[test]
    fn segments_of_one_shape_share_their_slot_tables_across_layouts() {
        let a = segment(2, 0.8, 3.0, &[0.7, 1.3]);
        let b = segment(2, 0.3, 5.0, &[1.0, 4.0]);
        let c = segment(3, 0.8, 3.0, &[0.7, 1.3]);
        let tan = Layout { n: 1, m: 0, th: false, wide: false, tan: 0 };
        let r = |s: &LoopSpec, l: Layout, sw: Sweep| {
            LoopKernels::resolve(s, l, sw, None).expect("resolves")
        };
        let a_val = r(&a, Layout::F64, Sweep::Forward);
        let a_tan = r(&a, tan, Sweep::Forward);
        let a_rev = r(&a, tan, Sweep::Reverse);
        let b_val = r(&b, Layout::F64, Sweep::Forward);
        let c_val = r(&c, Layout::F64, Sweep::Forward);
        assert!(Arc::ptr_eq(&a_val.t, &a_tan.t), "one plan's layouts share the tables");
        assert!(Arc::ptr_eq(&a_val.t, &a_rev.t), "its reverse shares them too");
        assert!(Arc::ptr_eq(&a_val.t, &b_val.t), "a second subject's segment of the shape shares");
        for (s, k) in [(&a, &a_val), (&b, &b_val), (&c, &c_val)] {
            assert!(
                *k.t == LoopTables::of(s, Slots::of(s)),
                "the shared copy is the call's own tables"
            );
        }
        assert!(!Arc::ptr_eq(&a_val.t, &c_val.t), "another shape has its own");
        assert!(*a_val.t != *c_val.t, "and they differ");
        let (sets, bytes) = table_stats();
        assert!(sets >= 2 && bytes > 0, "the global set holds both shapes while calls hold them");
    }

    /// The set hands back the copy it holds for equal content, and drops only the copies no
    /// call holds once it reaches its mark. Dies when pruning stops (the set would grow without
    /// bound over a fit), when it drops a copy a call still holds (the next equal call would get
    /// a second copy), and when the debug report's byte count leaves out the fixture's tables.
    #[test]
    fn the_table_set_dedups_prunes_unheld_copies_and_counts_bytes() {
        let tables = |n| {
            let s = segment(n, 0.8, 3.0, &[0.7, 1.3]);
            LoopTables::of(&s, Slots::of(&s))
        };
        let (mut set, mut prune_at) = (std::collections::HashSet::new(), 0);
        let held = intern_into(&mut set, &mut prune_at, tables(2));
        assert_eq!(prune_at, 64, "the first insert sets the mark");
        let again = intern_into(&mut set, &mut prune_at, tables(2));
        assert!(Arc::ptr_eq(&held, &again), "equal content gets the held copy");
        drop(again);

        let one = tables(2);
        let words = |t: &LoopTables| {
            let n = |v: &Vec<u32>| v.len();
            n(&t.rhs_idx)
                + n(&t.iota)
                + t.methods.iter().flatten().flatten().map(n).sum::<usize>()
                + t.forced.iter().flatten().flatten().map(n).sum::<usize>()
                + t.sw.as_ref().map_or(0, n)
                + t.jumps.iter().map(n).sum::<usize>()
        };
        assert!(!one.methods.is_empty(), "the fixture has stepper bodies");
        assert_eq!(stats_of(&set), (1, 4 * words(&one)));

        drop(intern_into(&mut set, &mut prune_at, tables(3)));
        assert_eq!(set.len(), 2, "below the mark nothing is dropped");
        prune_at = 2;
        let four = intern_into(&mut set, &mut prune_at, tables(4));
        assert_eq!(set.len(), 2, "the unheld three-state copy went, the four-state one came");
        assert!(set.contains(&tables(2)) && set.contains(&tables(4)) && !set.contains(&tables(3)));
        assert_eq!(prune_at, 64, "the mark moves to twice what is left, at least 64");
        assert!(Arc::ptr_eq(&held, &intern_into(&mut set, &mut prune_at, tables(2))));
        assert_eq!(stats_of(&set), (2, 4 * (words(&held) + words(&four))));
    }
}
