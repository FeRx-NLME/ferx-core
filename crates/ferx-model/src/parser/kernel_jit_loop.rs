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
use std::sync::LazyLock;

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
    /// Where in the body's result (a carried state, a state after it) each output goes.
    outs: Vec<u32>,
    /// The carried numbers whose adjoints start at the body's reverse.
    fresh: Vec<std::ops::Range<usize>>,
    /// Per output the inputs (variables, then captures, as a bitset over the body's inputs) its
    /// value can depend on: the body's structural Jacobian (`reach::out_deps`). Kept for the
    /// right-hand side alone; empty otherwise.
    deps: Box<[Box<[u64]>]>,
}

/// A method's step as bodies: `start` and `step`, `[u, carried, t, dt] → carried`, and
/// `accept`, `[carried] → [carried, u_new]` (the stepper's own accept: RK45's `k7 → k1`). Each
/// writes what is read after it alone (`Reads`).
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
    /// Then, for a stepper that solves, the step and these with the value solves' row swaps, and
    /// where states are coupled again with the blocks' (`linsolve::Swaps`), [`Self::swapping`].
    forced: Vec<LoopBody>,
    /// Of a stepper whose accept only moves numbers (`next_start`): where in the carried state the
    /// next step finds the state and the carried numbers it reads. Its accept is not run.
    next: Option<Next>,
}

/// Where the step after an accepted one finds its inputs in the region that one wrote: `u` the
/// state's first number, `from` each carried number's place.
struct Next {
    u: usize,
    from: Vec<usize>,
}

/// [`Next`] of `method` over `n` states, `c` carried numbers: read off its `f64` stepper's own
/// accept, run on the numbers' places. `None` where the next step computes its start.
fn next_start(n: usize, method: OdeMethod, dense: bool, c: usize) -> Option<Next> {
    let cl = sol::CarriedLayout::of(n, method, dense);
    if !cl.start_kept_on_accept() {
        return None;
    }
    let mut sb = sol::make_step_body::<f64>(n, method);
    sb.set_dense_required(dense);
    sb.set_carried(&(0..c).map(|j| j as f64).collect::<Vec<_>>());
    sb.on_accept();
    let mut to = Vec::new();
    sb.carried_into(&mut to);
    Some(Next { u: cl.u_new_at(), from: to.into_iter().map(|x| x as usize).collect() })
}

/// A segment's bodies that carry lanes.
struct Bodies {
    /// Per method its bodies.
    methods: Vec<MethodBodies>,
    /// Per switch `k` and side, at `2k + pos`, the jump `[u, t] → u⁺` ([`jump_tr`]).
    jumps: Vec<LoopBody>,
}

impl MethodBodies {
    /// Step body `kind` (1, or `4 + j`) at `level` of its solves' row swaps (`linsolve::Swaps`),
    /// of `n_sw` switches' steps.
    fn swapping(kind: usize, level: usize, n_sw: usize) -> usize {
        match level {
            0 => kind,
            _ => 4 + 2 * n_sw + (level - 1) * (1 + 2 * n_sw) + kind.saturating_sub(3),
        }
    }
}

/// One ODE segment of a recording.
pub struct LoopSpec {
    n: usize,
    n_caps: usize,
    /// `[u, t] → f(u, t)`.
    rhs: LoopBody,
    /// The steps and jumps along the directions the segment carries, built when a layout first
    /// asks for them: one with a [`Basis`] may never.
    bodies: LazyLock<Bodies, Box<dyn FnOnce() -> Bodies + Send>>,
    t_span: (f64, f64),
    /// The span's ends as captures, when they depend on the inputs (a lagged arrival, a
    /// window's end): the run reads them there instead of `t_span`.
    span_caps: [Option<usize>; 2],
    /// The last `saveat` time is the span's end: it moves with it.
    end_save: bool,
    saveat: Vec<f64>,
    interp_at: Vec<f64>,
    /// The detector state a solve with one of its own entered with
    /// (`OdeAutoSwitchState::of_one_solve`); `None` for one that shares the plan's.
    own_auto: Option<sol::OdeAutoSwitchState>,
    opts: OdeSolverOptions,
    /// The solver override `opts` were resolved under: a phase of the fit that arms another
    /// (a final inner loop or covariance step at tighter tolerances) must not run this call.
    ov: Option<sol::OdeSolverOverride>,
    /// The moving switches' functions, `[u, t] → g`, run at the value layout (#2649).
    sw_g: Option<LoopBody>,
    /// The bodies' index tables, built at the first layout resolved ([`LoopKernels::resolve`]).
    tables: OnceLock<Arc<LoopTables>>,
    /// Per state the η directions it can carry, at any time of the span (`StateLanes`).
    state_dirs: Vec<DirMask>,
    /// The segment over its own inputs' directions (`None` in such a one itself).
    basis: Option<Basis>,
}

/// A segment's own tangent basis. A segment is a map `y = Φ(z)` of its inputs `z` (the state it
/// starts from, its captures), so the η reach it only through `z_η`, whose rank is at most `z`'s
/// length `d`: one unit direction per input spans every tangent, however many random effects
/// there are (with a `κ` per occasion they outgrow a segment's inputs). The steps run along
/// those `d`, and the chain rule at the call's boundary gives the η lanes, exactly:
///
/// ```text
/// forward                y_η  = J·z_η                              J = ∂Φ/∂z
/// reverse over forward   z̄_ηk = Jᵀȳ_ηk,  z̄ = ∇_z (ȳᵀΦ + Σ_b C_bᵀ·∂Φ/∂z_b),  C = Σ_k ȳ_ηk z_ηkᵀ
/// curvature              ∂z̄/∂η_k = Jᵀ·∂ȳ/∂η_k + (∂²(ȳᵀΦ)/∂z²)·z_ηk
/// ```
///
/// The step decisions read the values alone, so the steps are the same ones.
struct Basis {
    /// The segment, its bodies over the layout of `inputs.len()` directions.
    spec: Arc<LoopSpec>,
    /// Per direction the input it is.
    inputs: Vec<usize>,
    /// Per direction the η directions that input carries.
    live: Vec<Vec<usize>>,
    /// The η directions of the plan the segment belongs to.
    n_eta: usize,
    /// Whether they are fewer than the η directions the segment carries: a first-order run is
    /// then along them. (A composed row sweep always is, `super::own`: every segment's kernels
    /// are then one set, whichever η it carries.)
    shorter: bool,
}

impl Basis {
    /// `y += Σ_b j[b]·z_η[b]`: a row over this basis as one over the η, `z` the inputs' lanes, `l`
    /// each.
    fn expand(&self, j: &[f64], z: &[f64], l: usize, y: &mut [f64]) {
        for ((&c, &i), live) in j.iter().zip(&self.inputs).zip(&self.live) {
            if c != 0.0 {
                let zb = &z[i * l + 1..(i + 1) * l];
                live.iter().for_each(|&k| y[k] += c * zb[k]);
            }
        }
    }
    /// The transpose of [`Self::expand`]: `x[b] += Σ_k y[k]·z_η[b][k]`.
    fn gather(&self, y: &[f64], z: &[f64], l: usize, x: &mut [f64]) {
        for ((x, &i), live) in x.iter_mut().zip(&self.inputs).zip(&self.live) {
            let zb = &z[i * l + 1..(i + 1) * l];
            *x += live.iter().map(|&k| y[k] * zb[k]).sum::<f64>();
        }
    }
    /// A triangle over this basis' `n` directions as one over the η, added to `to`: `Zᵀ·T·Z`.
    fn square(&self, n: usize, tri: &[f64], z: &[f64], l: usize, to: &mut [f64]) {
        let mut half = vec![0.0; n * (l - 1)];
        for a in 0..n {
            for b in 0..=a {
                let t = tri[a * (a + 1) / 2 + b];
                for (a, b) in [(a, b), (b, a)].into_iter().take(1 + usize::from(a != b)) {
                    let zb = &z[self.inputs[b] * l + 1..];
                    self.live[b].iter().for_each(|&k| half[a * (l - 1) + k] += t * zb[k]);
                }
            }
        }
        for (a, h) in half.chunks_exact(l - 1).enumerate() {
            let za = &z[self.inputs[a] * l + 1..];
            for &k in &self.live[a] {
                let row = &mut to[k * (k + 1) / 2..][..=k];
                row.iter_mut().zip(h).for_each(|(t, h)| *t += za[k] * h);
            }
        }
    }
}

/// A right-hand side's structure: per state the states, and the captures, its derivative reads.
pub(super) type RhsStructure = (Vec<Vec<usize>>, Vec<Vec<usize>>);

impl LoopSpec {
    /// The right-hand side's structure: the states each state's derivative depends on, and the
    /// captures it depends on (indices into the call's captures).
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
    /// The directions a first-order run is along where they are the segment's own ([`Basis`]).
    #[cfg(test)]
    pub(super) fn own_directions(&self) -> Option<usize> {
        self.basis.as_ref().filter(|b| b.shorter).map(|b| b.inputs.len())
    }
    /// The call along its own inputs' directions, and the input each of them is ([`Basis`]).
    pub(super) fn along_inputs(&self) -> Option<(Arc<LoopSpec>, Vec<u32>)> {
        let b = self.basis.as_ref()?;
        Some((b.spec.clone(), b.inputs.iter().map(|&i| i as u32).collect()))
    }
    /// The operations of a step to each time the call stops at: the least it runs.
    pub(super) fn step_work(&self) -> usize {
        let step = self.bodies.methods.first().map_or(0, |m| m.step.prog.code.len());
        step * (self.saveat.len() + self.interp_at.len())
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
    /// Each method's step bodies (`[u, carried, t, dt] → carried`): the plain one, then those of
    /// [`MethodBodies::forced`].
    pub(super) fn step_programs(&self) -> Vec<(OdeMethod, Arc<ChunkProgram>)> {
        let of = |m: &MethodBodies| -> Vec<_> {
            let all = std::iter::once(&m.step).chain(&m.forced);
            all.map(|b| (m.method, b.prog.clone())).collect()
        };
        self.bodies.methods.iter().flat_map(of).collect()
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

/// `record_body`, keeping the body's structure (`LoopBody::deps`) when `keep_deps`.
fn record_body_g(
    vals: &[f64], caps: &mut Vec<u32>, f: impl FnOnce(&[Tr]) -> Vec<Tr>, keep_deps: bool,
) -> (Pending, Vec<f64>) {
    let (start_code, start_reg, outer_guard, outer_guarded) =
        rec(|r| (r.code.len(), r.n_regs, r.guard.take(), std::mem::take(&mut r.guarded)));
    let vars: Vec<Tr> =
        vals.iter().map(|&v| Tr::mk(v, node(None, |d| Flat::LoadK { d, c: v }), true)).collect();
    let outs = f(&vars);
    let out_vals: Vec<f64> = outs.iter().map(|o| o.v).collect();
    let (region, guard, mut pool) = rec(|r| {
        let region = r.cut(start_code);
        let g = r.guard.take();
        r.guard = outer_guard;
        r.guarded = outer_guarded;
        r.marks.retain(|&m| m <= start_code);
        r.free_regs(start_reg);
        (region, g, r.pool.clone())
    });
    let var_regs: Vec<u32> = vars.iter().map(|v| v.r as u32).collect();
    let is_var = |r: u32| var_regs.contains(&r);
    let mut body: Vec<Flat> =
        region.into_iter().filter(|f| !matches!(f, Flat::LoadK { d, .. } if is_var(*d))).collect();
    // Captures: what the body reads that it does not define, past its variables.
    let mut ins: Vec<u32> = var_regs.clone();
    let mut seen: std::collections::HashSet<u32, super::FxBuild> =
        var_regs.iter().copied().collect();
    let mut cap_idx: Vec<usize> = Vec::new();
    for g in &body {
        for u in uses(g).into_iter().flatten() {
            if seen.insert(u) {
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
    // An outer literal is one here too, not an input with an adjoint (a model's `0.2` is the
    // register of a tableau's).
    let lits: Vec<(u32, f64)> = rec(|r| {
        ins.iter().filter(|d| r.lits.contains(d)).map(|&d| (d, r.vals[d as usize])).collect()
    });
    ins.retain(|r| lits.iter().all(|(d, _)| d != r));
    let first = pool.len() as u32;
    pool.extend(lits.iter().map(|&(_, v)| v));
    body.splice(0..0, (first..).zip(&lits).map(|(k, &(d, _))| Flat::LoadSeed { d, k }));
    for &r in &ins[var_regs.len()..] {
        fail_stale(r, start_reg);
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
    let reach = super::reach::out_deps(&body, &ins, &outs_r[..n_out]);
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
            outs: (0..n_out as u32).collect(),
            reach,
            keep_deps,
        },
        out_vals,
    )
}

/// A register a body reads and does not define is a capture, so it was made before the body's
/// first, `start`. A later one is nothing the recording holds (a value kept from another
/// recording): fail the recording instead of indexing past it.
pub(super) fn fail_stale(r: u32, start: u32) {
    if r >= start {
        let why = "a body reads a value from outside the recording".to_string();
        rec(|x| {
            x.failed.get_or_insert((why, FailScope::Subject));
        });
    }
}

/// A recorded body whose chunk program is not yet built: building it takes the lanes its input
/// variables can carry, which follow from every body of the segment ([`Pending::finish`]).
#[derive(Clone)]
struct Pending {
    body: Vec<Flat>,
    ins: Vec<u32>,
    outs_r: Vec<u32>,
    pool: Vec<f64>,
    n_vars: usize,
    caps: Vec<usize>,
    n_out: usize,
    guarded: bool,
    /// The outputs' places in what the body computes ([`Self::keeping`]).
    outs: Vec<u32>,
    /// Per output the inputs it structurally depends on (`reach::out_deps`).
    reach: Box<[Box<[u64]>]>,
    /// Keep `reach` in the built body.
    keep_deps: bool,
}

/// The directions of captured register `r`. A register past `masks` was made while the segment
/// was recorded, outside every body: a literal, which the steppers' workspaces start from (a
/// Jacobian entry no tangent reached). It carries none; read as unknown it would make every
/// state dense.
fn capture_mask(masks: &[DirMask], r: u32) -> DirMask {
    masks.get(r as usize).cloned().unwrap_or(DirMask::NONE)
}

/// The directions of a captured register, and the one it is itself (`u16::MAX`: none), whose
/// lane is one.
type CapDirs<'a> = &'a dyn Fn(u32) -> (DirMask, u16);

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
    fn in_masks(&self, vars: Vec<DirMask>, caps: CapDirs<'_>) -> Vec<DirMask> {
        let mut m = vars;
        m.extend(self.ins[self.n_vars..].iter().map(|&r| caps(r).0));
        m
    }

    /// Build the chunk program; `var_mask(i)` is variable `i`'s directions.
    fn finish(self, caps: CapDirs<'_>, var_mask: impl Fn(usize) -> DirMask) -> LoopBody {
        let spec: Vec<(DirMask, u16)> = self
            .ins
            .iter()
            .enumerate()
            .map(|(i, &r)| if i < self.n_vars { (var_mask(i), u16::MAX) } else { caps(r) })
            .collect();
        let mut cache = chunk_cache().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (prog, lits) =
            build_chunk(&self.body, &self.ins, self.n_vars, &self.outs_r, spec, &mut cache);
        LoopBody {
            prog,
            lits: lits.iter().map(|&k| self.pool[k as usize]).collect(),
            n_vars: self.n_vars,
            caps: self.caps,
            n_out: self.n_out,
            guarded: self.guarded,
            outs: self.outs,
            fresh: Vec::new(),
            deps: if self.keep_deps { self.reach } else { Box::default() },
        }
    }

    /// Which of its first `n_vars` inputs the body's outputs `keep` and its guard are computed
    /// from, values included (a host call's arguments always are).
    fn reads(&self, keep: impl Fn(usize) -> bool) -> Vec<bool> {
        let outs = self.outs_r.iter().enumerate();
        let mut need: std::collections::HashSet<u32, super::FxBuild> =
            outs.filter(|&(k, _)| k >= self.n_out || keep(k)).map(|(_, &r)| r).collect();
        for f in self.body.iter().rev() {
            if def(f).is_none_or(|d| need.contains(&d)) {
                need.extend(uses(f).into_iter().flatten());
            }
        }
        self.ins[..self.n_vars].iter().map(|r| need.contains(r)).collect()
    }

    /// The first register the body does not use.
    fn next_reg(&self) -> u32 {
        (self.body.iter().filter_map(def))
            .chain(self.ins.iter().copied())
            .chain(self.outs_r.iter().copied())
            .max()
            .map_or(0, |r| r + 1)
    }

    /// The body with the outputs `stop` as values only, which so depend on nothing.
    fn stopping(mut self, stop: impl Fn(usize) -> bool) -> Pending {
        let first = self.next_reg();
        for (k, d) in (0..self.n_out).filter(|&k| stop(k)).zip(first..) {
            self.body.push(Flat::Unary { d, op: super::Unary::StopGrad, a: self.outs_r[k] });
            self.outs_r[k] = d;
            self.reach[k].fill(0);
        }
        self
    }

    /// The body with the outputs `keep` alone, those not in `jets` as values only.
    fn keeping(mut self, keep: impl Fn(usize) -> bool, jets: impl Fn(usize) -> bool) -> Pending {
        let mut next = self.next_reg();
        let guard = self.outs_r.split_off(self.n_out);
        let mut regs = Vec::new();
        for &k in self.outs.iter().filter(|&&k| keep(k as usize)) {
            let mut r = self.outs_r[k as usize];
            if !jets(k as usize) {
                self.body.push(Flat::Unary { d: next, op: super::Unary::StopGrad, a: r });
                (r, next) = (next, next + 1);
            }
            regs.push(r);
        }
        self.outs = self.outs.iter().copied().filter(|&k| keep(k as usize)).collect();
        self.n_out = regs.len();
        self.outs_r = regs;
        self.outs_r.extend(guard);
        self
    }
}

/// What of a method's carried state is read, and by whom. The bodies hand each other the whole
/// state; the numbers nothing reads are neither copied nor differentiated.
struct Reads {
    /// By the driver after an attempt, or as below: what a step writes.
    stepped: Vec<bool>,
    /// By the accept, or by the continuous extension: what of a step has derivatives.
    jets: Vec<bool>,
    /// By a step: what a start writes.
    step: Vec<bool>,
    /// By a start.
    start: Vec<bool>,
    /// By the body after an accept: what the accept writes besides the state.
    accepted: Vec<bool>,
}

impl Reads {
    /// The least fixed point over the bodies of `s`: what one keeps is what the next reads.
    fn of(s: &Staged, n: usize, dense: bool) -> Reads {
        let c = s.c;
        let (driver, extension) = s.cl.reads(n, c);
        let extension: Vec<bool> = extension.iter().map(|&x| x && dense).collect();
        let or = |a: &mut [bool], b: &[bool]| a.iter_mut().zip(b).for_each(|(a, &b)| *a |= b);
        let mut accepted = vec![false; c];
        loop {
            let mut jets = s.accept.reads(|k| k >= c || accepted[k]);
            or(&mut jets, &extension);
            let mut stepped = driver.clone();
            or(&mut stepped, &jets);
            let mut step = vec![false; c];
            for b in s.forced.iter().chain([&s.step]) {
                or(&mut step, &b.reads(|k| stepped[k])[n..n + c]);
            }
            let start = s.start.reads(|k| step[k])[n..n + c].to_vec();
            let next = if s.cl.start_kept_on_accept() { &step } else { &start };
            if *next == accepted {
                return Reads { stepped, jets, step, start, accepted };
            }
            or(&mut accepted, next);
        }
    }
}

/// The runs of `true` in `x`.
fn runs(x: &[bool]) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    for j in (0..x.len()).filter(|&j| x[j]) {
        match out.last_mut() {
            Some(r) if r.end == j => r.end += 1,
            _ => out.push(j..j + 1),
        }
    }
    out
}

/// A method's bodies, recorded and not yet built ([`Pending`]).
#[derive(Clone)]
struct Staged {
    method: OdeMethod,
    c: usize,
    cl: sol::CarriedLayout,
    start: Pending,
    step: Pending,
    accept: Pending,
    forced: Vec<Pending>,
}

impl Staged {
    /// The steps whose outputs depend on their inputs each in another way: what the directions
    /// of a step's outputs follow from. The forms that swap rows mostly depend as the first.
    fn steps(&self) -> Vec<&Pending> {
        let mut out = vec![&self.step];
        for f in &self.forced {
            let same = |b: &&Pending| b.ins[b.n_vars..] == f.ins[f.n_vars..] && b.reach == f.reach;
            if !out.iter().any(same) {
                out.push(f);
            }
        }
        out
    }

    /// The bodies with values alone wherever only the states `unread` (`reach::unread`) come
    /// from it: their new values, the carried numbers no other state's is computed from, and the
    /// read-outs between steps (`dense`). The steps are the same ones, which the values decide.
    fn without(self, unread: &[bool], dense: bool) -> Staged {
        let (n, c) = (unread.len(), self.c);
        let extension = self.cl.reads(n, c).1;
        let or = |a: &mut [bool], b: &[bool]| a.iter_mut().zip(b).for_each(|(a, &b)| *a |= b);
        let mut accepted = vec![false; c];
        loop {
            let mut stepped =
                self.accept.reads(|k| if k < c { accepted[k] } else { !unread[k - c] });
            // The extension's blocks are states'.
            for j in (0..c).filter(|&j| dense && extension[j]) {
                stepped[j] |= !unread[j % n];
            }
            let mut step = vec![false; c];
            for b in self.forced.iter().chain([&self.step]) {
                or(&mut step, &b.reads(|k| stepped[k])[n..n + c]);
            }
            let start = self.start.reads(|k| step[k])[n..n + c].to_vec();
            let next = if self.cl.start_kept_on_accept() { &step } else { &start };
            if *next == accepted {
                let stop = |b: Pending| b.stopping(|k| !stepped[k]);
                return Staged {
                    start: self.start.stopping(|k| !step[k]),
                    step: stop(self.step),
                    accept: self.accept.stopping(
                        |k| {
                            if k < c {
                                !accepted[k]
                            } else {
                                unread[k - c]
                            }
                        },
                    ),
                    forced: self.forced.into_iter().map(stop).collect(),
                    ..self
                };
            }
            or(&mut accepted, next);
        }
    }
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
        rhs: &Pending, jumps: &[Pending], staged: &[Staged], u_in: Vec<DirMask>, caps: CapDirs<'_>,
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
            let du = rhs.out_masks(&rhs.in_masks(vars.clone(), caps));
            grown |= grow(&mut u, &du);
            for j in jumps {
                let moved = j.out_masks(&j.in_masks(vars.clone(), caps));
                grown |= grow(&mut u, &moved);
            }
            for (s, cm) in staged.iter().zip(&mut carried) {
                let c = s.c;
                let mut vars = u.clone();
                vars.extend_from_slice(cm);
                vars.extend([DirMask::NONE, DirMask::NONE]);
                let started = s.start.out_masks(&s.start.in_masks(vars.clone(), caps));
                let mut stepped = vec![DirMask::NONE; c];
                for f in s.steps() {
                    grow(&mut stepped, &f.out_masks(&f.in_masks(vars.clone(), caps)));
                }
                let accepted = s.accept.out_masks(&s.accept.in_masks(stepped, caps));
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

    /// Method `mi`'s bodies, built over these lanes; `dense`: the segment has in-step read-outs.
    fn build(&self, mi: usize, s: Staged, dense: bool, caps: CapDirs<'_>) -> MethodBodies {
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
        let mut stepped = vec![DirMask::NONE; c];
        for f in s.steps() {
            for (m, x) in stepped.iter_mut().zip(f.out_masks(&f.in_masks(sv.clone(), caps))) {
                *m |= &x;
            }
        }
        let reads = Reads::of(&s, n, dense);
        let step = |b: Pending| {
            let b = b.keeping(|k| reads.stepped[k], |k| reads.jets[k]);
            LoopBody { fresh: runs(&reads.step), ..b.finish(caps, state_and_carried) }
        };
        let start = s.start.keeping(|k| reads.step[k], |_| true);
        let accept = s.accept.keeping(|k| k >= c || reads.accepted[k], |_| true);
        MethodBodies {
            method: s.method,
            c,
            cl: s.cl,
            start: LoopBody { fresh: runs(&reads.start), ..start.finish(caps, state_and_carried) },
            step: step(s.step),
            accept: LoopBody {
                fresh: runs(&reads.jets),
                ..accept.finish(caps, |i| stepped[i].clone())
            },
            forced: s.forced.into_iter().map(step).collect(),
            next: next_start(n, s.method, dense, c),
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
                sb.set_tolerances(&opts);
                sb.set_dense_required(!interp_at.is_empty());
                sb.set_carried(&v[n..n + c]);
                // The driver's own numbers: no derivative goes through them.
                let clock = StepClock {
                    t: t0,
                    dt: dt0,
                    ts: v[n + c].value_only(),
                    dts: v[n + c + 1].value_only(),
                };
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
        let cl = sol::CarriedLayout::of(n, m, !interp_at.is_empty());
        debug_assert!(cl.u_new_at() + n <= c);
        let (start, after) = body(&vec![0.0; c], true, None, &mut caps);
        let (step, stepped) = body(&after, false, None, &mut caps);
        let mut forced: Vec<Pending> =
            (0..2 * n_sw).map(|jm| body(&after, false, Some(jm), &mut caps).0).collect();
        if matches!(cl, sol::CarriedLayout::Ros { .. }) {
            use crate::sens::linsolve::{pattern_couples, Pivoting, Swaps};
            let blocks = pattern_couples(n).then_some(Swaps::Blocks);
            for swaps in std::iter::once(Swaps::Value).chain(blocks) {
                let _swaps = Pivoting::set(swaps);
                let steps = std::iter::once(None).chain((0..2 * n_sw).map(Some));
                forced.extend(steps.map(|jm| body(&after, false, jm, &mut caps).0));
            }
        }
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
        staged.push(Staged { method: m, c, cl, start, step, accept, forced });
    }
    if rec(|r| r.failed.is_some()) {
        return entry_state(u0, saveat, interp_at);
    }
    // A moving end is one more capture: no body reads it, the driver does.
    let n_read = caps.len();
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
    // The states nothing the plan returns depends on keep their values alone. A sub-plan
    // returns every state.
    let unread = rec(|r| if r.sub_vars.is_empty() { r.unread.clone() } else { Vec::new() });
    let unread = if unread.len() == n { unread } else { vec![false; n] };
    let (rhs_d, jumps_p, staged) = if unread.contains(&true) {
        let dense = !interp_at.is_empty();
        (
            rhs_p.clone().stopping(|k| unread[k]),
            jumps_p.into_iter().map(|j| j.stopping(|k| unread[k])).collect(),
            staged.into_iter().map(|s| s.without(&unread, dense)).collect(),
        )
    } else {
        (rhs_p.clone(), jumps_p, staged)
    };
    let end_save = span_caps[1].is_some() && saveat.last() == Some(&t_span.1);
    let own_auto = auto.is_of_one_solve().then_some(*auto);
    // A moving end shifts every state, by the directions it carries.
    // Kept though no test tells it apart: an end that moves is a capture as well (`span_caps`),
    // and reaches the states through the clock and the last step from there.
    let span_dirs = span
        .iter()
        .flat_map(|(a, b)| [a, b])
        .filter(|x| x.dep)
        .fold(DirMask::NONE, |m, x| m | masks.get(x.r as usize).unwrap_or(&DirMask::NONE));
    let of_state = |i: usize, m: DirMask| if unread[i] { DirMask::NONE } else { m };
    let u_in: Vec<DirMask> = (u0.iter().enumerate())
        .map(|(i, x)| of_state(i, masks[x.r as usize].clone() | &span_dirs))
        .collect();
    // `dirs`: per capture its directions, and the one it is itself.
    let build = |u_in: Vec<DirMask>, dirs: Vec<(DirMask, u16)>, basis: Option<Basis>| {
        let caps_r = caps.clone();
        let of = move |r: u32| {
            let at = caps_r.iter().position(|&c| c == r);
            at.map_or((DirMask::NONE, u16::MAX), |c| dirs[c].clone())
        };
        let reached = StateLanes::reach(&rhs_d, &jumps_p, &staged, u_in, &of);
        let lanes = if super::reach::pruning() { reached } else { StateLanes::dense(n, &staged) };
        let state_dirs = lanes.u.clone();
        // Run on values alone: one program, whatever the directions.
        let on_values =
            |p: &Pending| p.clone().finish(&|_| (DirMask::NONE, u16::MAX), |_| DirMask::NONE);
        let (staged, jumps_p) = (staged.clone(), jumps_p.clone());
        let dense = !interp_at.is_empty();
        let bodies = move || Bodies {
            methods: (staged.into_iter().enumerate())
                .map(|(mi, s)| lanes.build(mi, s, dense, &of))
                .collect(),
            jumps: (jumps_p.into_iter())
                .map(|j| j.finish(&of, |i| lanes.u.get(i).cloned().unwrap_or(DirMask::NONE)))
                .collect(),
        };
        Arc::new(LoopSpec {
            n,
            n_caps: caps.len(),
            rhs: on_values(&rhs_p),
            bodies: LazyLock::new(Box::new(bodies)),
            t_span,
            span_caps,
            end_save,
            saveat: saveat.to_vec(),
            interp_at: interp_at.to_vec(),
            own_auto,
            opts,
            ov: sol::current_ode_override(),
            sw_g: g_p.as_ref().map(on_values),
            tables: OnceLock::new(),
            state_dirs,
            basis,
        })
    };
    // The segment's own basis: a direction for each input a body reads that depends on θ or η
    // (the driver reads a moving end as a value, so nothing varies along it here).
    let of_input: Vec<DirMask> = (u0.iter().map(|x| x.r as u32).chain(caps.iter().copied()))
        .map(|r| capture_mask(&masks, r))
        .collect();
    let n_eta = rec(|r| r.eta_regs.iter().map(|&(_, k)| k + 1).max().unwrap_or(0));
    let live = |m: &DirMask| (0..n_eta).filter(|&k| m.has(k)).collect::<Vec<_>>();
    let own: Vec<usize> = (0..n + n_read).filter(|&i| of_input[i] != DirMask::NONE).collect();
    let all = of_input.iter().fold(DirMask::NONE, |a, m| a | m);
    let basis = {
        let dir = |i: usize| own.iter().position(|&x| x == i);
        let mask = |i: usize| dir(i).map_or(DirMask::NONE, |d| of_input[i].along(d));
        let dirs =
            (n..n + caps.len()).map(|i| (mask(i), dir(i).map_or(u16::MAX, |b| b as u16))).collect();
        Basis {
            spec: build((0..n).map(|i| of_state(i, mask(i))).collect(), dirs, None),
            live: own.iter().map(|&i| live(&of_input[i])).collect(),
            shorter: own.len() < live(&all).len(),
            inputs: own.clone(),
            n_eta,
        }
    };
    #[cfg(any(test, feature = "test-support"))]
    super::OWN_SEGMENTS.with(|c| c.set(c.get() + usize::from(basis.shorter)));
    let caps_in = of_input[n..].iter().map(|m| (m.clone(), u16::MAX)).collect();
    let spec = build(u_in, caps_in, Some(basis));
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
    /// Per method: start, step and, where it is run, accept.
    methods: Vec<Vec<Arc<Tiered>>>,
    /// Per method, per forced step (`MethodBodies::forced`): its kernel.
    forced: Vec<Vec<Arc<Tiered>>>,
    /// The switch functions at the value layout (#2649).
    sw_f64: Option<Arc<Tiered>>,
    /// Per jump its kernel.
    jumps: Vec<Arc<Tiered>>,
    sl: Slots,
    /// The bodies' index tables, shared by every call of the same shape (#3079).
    t: Arc<LoopTables>,
    /// The kernels' lanes per slot.
    l: usize,
    /// The bodies are taped forwards ([`super::Sweep::Taped`], [`super::Sweep::TapedRows`]).
    taped: bool,
    /// The most a body keeps just below the run's slots and each seed's
    /// ([`super::Sweep::TapedRows`]).
    pad: [usize; 2],
    /// The bodies are the segment's over its own directions ([`Basis`]).
    own: bool,
    /// The reverse the bodies are, off a tape.
    back: Option<super::Back>,
}

/// A loop call's index tables: where each body reads and writes in the run's slots
/// ([`Slots`]). They follow from the call's shape alone — the state's length, the methods'
/// carried lengths, each body's captures and outputs — and not from the layout or the
/// subject, so one copy serves every plan, layout and segment of that shape ([`interned`]).
#[derive(PartialEq, Eq, Hash)]
struct LoopTables {
    /// The right-hand side's index table: its slots in order.
    rhs_idx: Vec<u32>,
    /// Per method, per current carried region: the start's, step's and accept's index tables.
    methods: Vec<[[Vec<u32>; 3]; 2]>,
    /// Per method, per forced step, its index tables per current carried region.
    forced: Vec<Vec<[Vec<u32>; 2]>>,
    /// Per method that has a [`Next`], per current carried region: the step's and each forced
    /// step's index tables after an accepted step.
    next: Vec<[Vec<Vec<u32>>; 2]>,
    /// The switch functions' index table.
    sw: Option<Vec<u32>>,
    /// Per jump its index table.
    jumps: Vec<Vec<u32>>,
}

impl LoopTables {
    fn of(spec: &LoopSpec, sl: Slots) -> LoopTables {
        let slots = |b: &LoopBody| b.n_vars + b.caps.len() + b.n_out + b.guarded as usize;
        // A jump reads the state and the clock, and writes the new state into the first
        // carried region, dead until the fresh stepper that follows it.
        let mut vars: Vec<usize> = (0..spec.n).map(|j| sl.u + j).collect();
        vars.push(sl.t);
        let outs: Vec<usize> = (0..spec.n).map(|j| sl.carried[0] + j).collect();
        LoopTables {
            rhs_idx: (0..slots(&spec.rhs) as u32).collect(),
            methods: spec.bodies.methods.iter().map(|mb| tables(spec, mb, sl)).collect(),
            forced: spec
                .bodies
                .methods
                .iter()
                .map(|mb| mb.forced.iter().map(|b| step_tables(spec, mb, b, sl)).collect())
                .collect(),
            next: spec
                .bodies
                .methods
                .iter()
                .map(|mb| {
                    [0, 1].map(|r| {
                        let steps = std::iter::once(&mb.step).chain(&mb.forced);
                        let of = |x: &Next| steps.map(|b| next_table(mb, b, sl, x, r)).collect();
                        mb.next.as_ref().map_or(Vec::new(), of)
                    })
                })
                .collect(),
            sw: spec.sw_g.as_ref().map(|b| (0..slots(b) as u32).collect()),
            jumps: spec.bodies.jumps.iter().map(|b| table(b, sl, &vars, &outs)).collect(),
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
                + t.methods.iter().flatten().flatten().map(v).sum::<usize>()
                + t.forced.iter().flatten().flatten().map(v).sum::<usize>()
                + t.next.iter().flatten().flatten().map(v).sum::<usize>()
                + t.sw.as_ref().map_or(0, v)
                + t.jumps.iter().map(v).sum::<usize>()
        })
        .sum();
    (set.len(), bytes)
}

impl LoopSpec {
    /// Every body's input structure (the bodies a contracted layout's kernels fold:
    /// [`super::Plan::th_rank`]).
    pub(super) fn body_specs(&self) -> impl Iterator<Item = &[(DirMask, u16)]> {
        self.bodies
            .methods
            .iter()
            .flat_map(|m| [&m.start, &m.step, &m.accept].into_iter().chain(&m.forced))
            .chain(&self.bodies.jumps)
            .map(|b| b.prog.spec.as_slice())
    }
}

impl LoopKernels {
    /// Body `kind` of method `m` (0 start, 1 step, 2 accept, `4 + j` forced step `j`; 3 jump
    /// `m`) with carried region `r` current, `next` right after a step whose accept was not run
    /// ([`Next`]): the body, its kernel, its index table.
    fn body<'a>(
        &'a self, spec: &'a LoopSpec, m: usize, kind: u16, r: usize, next: bool,
    ) -> (&'a LoopBody, &'a Tiered, &'a [u32]) {
        if next {
            let mb = &spec.bodies.methods[m];
            let (b, k) = match (kind as usize).checked_sub(4) {
                None => (&mb.step, &self.methods[m][1]),
                Some(j) => (&mb.forced[j], &self.forced[m][j]),
            };
            return (b, k, &self.t.next[m][r][(kind as usize).saturating_sub(3)]);
        }
        match kind {
            0..=2 => {
                let (mb, k) = (&spec.bodies.methods[m], kind as usize);
                (
                    [&mb.start, &mb.step, &mb.accept][k],
                    &self.methods[m][k],
                    &self.t.methods[m][r][k],
                )
            }
            3 => (&spec.bodies.jumps[m], &self.jumps[m], &self.t.jumps[m]),
            j => {
                let j = j as usize - 4;
                (&spec.bodies.methods[m].forced[j], &self.forced[m][j], &self.t.forced[m][j][r])
            }
        }
    }

    /// The kernels at `layout` for `sweep` (the bodies' passes; the right-hand side and the
    /// switch functions are always the value forward).
    pub fn resolve(
        spec: &LoopSpec, layout: Layout, sweep: Sweep, rank: Option<&super::Rank>,
    ) -> Option<Arc<LoopKernels>> {
        // The layout whose directions the run is along: a reverse's is its forward's. Values
        // have none, and one set of kernels serves them.
        let along = if let Sweep::FromTape(_, hi) = sweep { hi } else { layout };
        let basis = spec.basis.as_ref().filter(|b| {
            let first = Layout { n: along.n, ..Layout::F64 };
            matches!(sweep, Sweep::Forward | Sweep::Taped | Sweep::TapedPairs | Sweep::FromTape(..))
                && b.shorter
                && along == first
                && [0, b.n_eta].contains(&(along.n as usize))
        });
        let at = |lay: Layout| match basis {
            Some(b) if lay.n > 0 => Layout { n: b.inputs.len() as u16, ..lay },
            _ => lay,
        };
        let sweep = match sweep {
            Sweep::FromTape(back, hi) => Sweep::FromTape(back, at(hi)),
            s => s,
        };
        let (layout, own) = (at(layout), basis.is_some());
        let spec = basis.map_or(spec, |b| &b.spec);
        let back = if let Sweep::FromTape(back, _) = sweep { Some(back) } else { None };
        let get = |b: &LoopBody| b.prog.get_ranked(layout, sweep, rank);
        let rhs_f64 = spec.rhs.prog.get(Layout::F64, Sweep::Forward)?;
        let methods = spec
            .bodies
            .methods
            .iter()
            .map(|m| {
                let accept = m.next.is_none().then_some(&m.accept);
                [&m.start, &m.step].into_iter().chain(accept).map(get).collect::<Option<Vec<_>>>()
            })
            .collect::<Option<Vec<_>>>()?;
        let forced = spec
            .bodies
            .methods
            .iter()
            .map(|mb| mb.forced.iter().map(get).collect::<Option<Vec<_>>>())
            .collect::<Option<Vec<_>>>()?;
        let sw_f64 = match &spec.sw_g {
            Some(b) => Some(b.prog.get(Layout::F64, Sweep::Forward)?),
            None => None,
        };
        let jumps = spec.bodies.jumps.iter().map(get).collect::<Option<Vec<_>>>()?;
        let sl = Slots::of(spec);
        let t = spec.tables.get_or_init(|| interned(LoopTables::of(spec, sl))).clone();
        let taped = matches!(sweep, Sweep::Taped | Sweep::TapedPairs | Sweep::TapedRows);
        let mut pad = [0; 2];
        if matches!(sweep, Sweep::TapedRows | Sweep::FromTapeRows) {
            for k in methods.iter().flatten().chain(forced.iter().flatten()).chain(&jumps) {
                pad = [0, 1].map(|i| k.tape[i].max(pad[i]));
            }
        }
        let l = layout.lanes();
        Some(Arc::new(LoopKernels {
            rhs_f64,
            methods,
            forced,
            sw_f64,
            jumps,
            sl,
            t,
            l,
            taped,
            pad,
            own,
            back,
        }))
    }
}

/// One event of a loop call's run, in order: what its reverse replays.
#[derive(Clone)]
pub enum Entry {
    /// A solve (re)starts from the initial state.
    Begin,
    /// A stepper starts, its carried state fresh.
    NewStepper,
    /// Method `m`'s body `kind` (0 start, 1 step, 2 accept, `4 + j` forced step `j`) ran with
    /// carried region `r` current and the clock at `(t, dt)`; or, `kind` 3, jump `m` (#2649). It
    /// kept its values from `tape` on (`Log::tape`). `next`: right after an accepted step whose
    /// accept was not run.
    Body { m: usize, kind: u16, r: u8, next: bool, t: f64, dt: f64, tape: usize },
    /// The step method `m` wrote into carried region `r` was accepted, its accept not run: the
    /// state is there now (`Next`).
    Accepted { m: usize, r: u8 },
    /// The state, from slot `at` on, was copied to the state's own slots.
    Settled { at: usize },
    /// The current state, from slot `at` on, became output point `idx` of the hard (`saveat`) or
    /// soft list.
    Point { soft: bool, idx: usize, unfinished: bool, at: usize },
    /// An in-step read-out of method `m`'s continuous extension: component `i` of soft sample
    /// `idx`, at abscissa `theta` of a step of size `dt` (both constants of the reverse), off
    /// carried region `r`; the state it started at from slot `at` on.
    Interp { m: usize, idx: usize, i: usize, theta: f64, dt: f64, r: u8, at: usize },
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
        let cm = spec.bodies.methods.iter().map(|m| m.c).max().unwrap_or(0).max(n);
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
    t.extend(b.outs.iter().map(|&k| outs[k as usize] as u32));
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

/// Step-shaped body `b`'s index table right after an accepted step that wrote carried region `r`:
/// the state and the carried numbers it reads are where that step left them, `x`.
fn next_table(mb: &MethodBodies, b: &LoopBody, sl: Slots, x: &Next, r: usize) -> Vec<u32> {
    let n = b.n_vars - mb.c - 2;
    let from = |j: usize| sl.carried[r] + j;
    let mut vars: Vec<usize> = (0..n).map(|j| from(x.u + j)).collect();
    vars.extend(x.from.iter().map(|&j| from(j)));
    vars.extend([sl.t, sl.t + 1]);
    let outs: Vec<usize> = (0..mb.c).map(|j| sl.carried[1 - r] + j).collect();
    table(b, sl, &vars, &outs)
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

/// The doubles of tape (2 MB) at which a run's next attempted step starts another leg ([`Log`]),
/// and the most a thread's logs keep between them. Every thread holds up to three of these: a
/// run's tape, a spare, and the leg a reverse makes again. At four times
/// this a stiff population's fit took 0.5 % fewer instructions and 21 MB more on one thread.
pub(super) const LEG: usize = 1 << 18;

#[cfg(test)]
thread_local! {
    /// Test switch: another [`LEG`].
    pub(super) static LEG_AT: std::cell::Cell<usize> = const { std::cell::Cell::new(LEG) };
}

fn leg_len() -> usize {
    #[cfg(test)]
    return LEG_AT.with(std::cell::Cell::get);
    #[cfg(not(test))]
    LEG
}

/// A loop call's run, kept for its reverse ([`run_loop_rev`]): its events in order, and what each
/// body kept of its own evaluation ([`super::Sweep::Taped`]).
///
/// A run of one leg keeps its tape, while its thread's logs have room for it (`LEG`: a stiff
/// run along many directions keeps megabytes a step, and a subject has a run per dose, #3078).
/// Another keeps only the state each leg started from, and the reverse makes a leg's tape when it
/// gets there by running its bodies again (`Log::retake`).
#[derive(Default)]
pub struct Log {
    pub entries: Vec<Entry>,
    /// The tape, `len` doubles in use: the buffer is reused uncleared.
    tape: Vec<f64>,
    len: usize,
    /// The doubles of `tape` counted in [`HELD`].
    held: usize,
    /// Per leg its first entry, the carried region current there, where its start is in `starts`
    /// and the slot its state is at.
    legs: Vec<(usize, u8, usize, usize)>,
    /// Per leg the state it started from, with that region where its first attempt reads it: the
    /// values' then each seed's tangents.
    starts: Vec<f64>,
    /// The captures' lanes, the values' then each seed's tangents.
    caps: Vec<f64>,
    seeds: usize,
    /// The kernels that ran.
    kern: Option<Arc<LoopKernels>>,
    /// Of a run along the segment's own directions ([`Basis`]): its outputs' lanes along them,
    /// and its inputs' lanes along the η.
    jac: Vec<f64>,
    z: Vec<f64>,
}

thread_local! {
    /// Logs of dropped forwards, for the next forward on this thread.
    static LOGS: RefCell<Vec<Log>> = const { RefCell::new(Vec::new()) };
    /// The doubles the tapes of this thread's logs hold, the pooled ones' too.
    static HELD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The tape no log kept, for the next run or retake.
    static SPARE: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

fn take_spare() -> Vec<f64> {
    SPARE.with(|s| std::mem::take(&mut *s.borrow_mut()))
}

pub(super) fn give_spare(tape: Vec<f64>) {
    SPARE.with(|s| {
        let mut s = s.borrow_mut();
        if tape.len() > s.len() {
            *s = tape;
        }
    });
}

impl Drop for Log {
    fn drop(&mut self) {
        let _ = HELD.try_with(|h| h.set(h.get().saturating_sub(self.held)));
    }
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
        self.entries.clear();
        self.legs.clear();
        self.starts.clear();
        self.len = 0;
    }
    /// Leg `i`'s tape into `tape`: its bodies run again from where it started, the same kernels
    /// on the same slots, so the same values.
    fn retake(&self, spec: &LoopSpec, i: usize, tape: &mut Vec<f64>) {
        let kern = self.kern.as_ref().expect("a log keeps its kernels");
        let (sl, l, nl) = (kern.sl, kern.l, spec.n * kern.l);
        let (w, stride) = (sl.total * l, sl.total * l + kern.pad[1]);
        let seeds = self.seeds;
        let (mut buf, mut tb) =
            (Padded::new(kern.pad[0], w), Padded::new(kern.pad[1], seeds * stride));
        let (from, r, start, u) = self.legs[i];
        let starts = &self.starts[start..self.legs.get(i + 1).map_or(self.starts.len(), |x| x.2)];
        let (c, cw) = (sl.carried[r as usize] * l, (sl.carried[1] - sl.carried[0]) * l);
        let starts = starts.chunks_exact(starts.len() / (1 + seeds));
        let mut caps = self.caps.chunks_exact((self.caps.len() / (1 + seeds)).max(1));
        for (a, s) in std::iter::once(&mut buf[..]).chain(tb.chunks_exact_mut(stride)).zip(starts) {
            match &s[nl..] {
                // Written before it is read: a test's `NaN` would reach the tape.
                [] => a[c..c + cw].fill(if cfg!(test) { f64::NAN } else { 0.0 }),
                s => a[c..c + cw].copy_from_slice(s),
            }
            a[u * l..][..nl].copy_from_slice(&s[..nl]);
            let k = caps.next().unwrap_or(&[]);
            a[sl.caps * l..][..k.len()].copy_from_slice(k);
        }
        let end = self.legs.get(i + 1).map_or(self.entries.len(), |x| x.0);
        for e in &self.entries[from..end] {
            let blocks = std::iter::once(&mut buf[..]).chain(tb.chunks_exact_mut(stride));
            match *e {
                Entry::NewStepper => {
                    blocks.for_each(|a| a[sl.carried[0] * l..sl.t * l].fill(0.0));
                }
                Entry::Settled { at } => {
                    blocks.for_each(|a| a.copy_within(at * l..at * l + nl, sl.u * l));
                }
                Entry::Body { m, kind, r, next, t, dt, tape: at } => {
                    let (b, k, table) = kern.body(spec, m, kind, r as usize, next);
                    if kind == 3 {
                        // As the run's jump: the lanes it does not write are copied into the
                        // state too.
                        blocks.for_each(|a| a[sl.carried[0] * l..][..nl].fill(0.0));
                    }
                    buf[sl.t * l] = t;
                    buf[(sl.t + 1) * l] = dt;
                    tape.resize(tape.len().max(at + k.tape[0] + seeds * k.tape[1]), 0.0);
                    call_body(b, k, table, &mut buf, &mut tb, stride, seeds, &mut tape[at..]);
                    if kind == 3 {
                        let c = sl.carried[0] * l;
                        for a in std::iter::once(&mut buf[..]).chain(tb.chunks_exact_mut(stride)) {
                            a.copy_within(c..c + nl, sl.u * l);
                        }
                    }
                }
                _ => {}
            }
        }
        give_buf(buf.v);
        give_buf(tb.v);
    }
    /// The run is over: keep its tape if it is the whole run's and the thread's logs have room.
    fn settle(&mut self) {
        HELD.with(|h| {
            let others = h.get().saturating_sub(self.held);
            if self.legs.len() > 1 || others + self.len > leg_len() {
                self.len = 0;
            }
            // A buffer a larger run grew goes back: held here, it would leave the thread's other
            // logs no room.
            if self.tape.len() > 2 * self.len {
                let own = self.tape[..self.len].to_vec();
                give_spare(std::mem::replace(&mut self.tape, own));
            }
            self.held = self.tape.len();
            h.set(others + self.held);
        });
    }
    /// Room for `n` more doubles, and where they start.
    fn grow(&mut self, n: usize) -> usize {
        let at = self.len;
        self.len += n;
        if self.tape.len() < self.len {
            self.tape.resize((2 * self.len).min(leg_len().max(self.len)), 0.0);
        }
        at
    }
    /// Accepted steps the log holds.
    pub(super) fn steps(&self) -> usize {
        let accept = |e: &&Entry| matches!(e, Entry::Body { kind: 2, .. } | Entry::Accepted { .. });
        self.entries.iter().filter(accept).count()
    }
    /// Whether the last of several legs holds no body.
    #[cfg(test)]
    pub(super) fn ends_in_an_empty_leg(&self) -> bool {
        self.legs.len() > 1
            && !self.entries[self.legs[self.legs.len() - 1].0..]
                .iter()
                .any(|e| matches!(e, Entry::Body { .. }))
    }
    /// The bytes of the bodies' tapes, the part of [`Self::bytes`] that grows with the lanes per
    /// state.
    pub(super) fn tape_bytes(&self) -> usize {
        self.tape.len().min(self.len) * 8
    }
    #[cfg(test)]
    pub(super) fn jumps(&self) -> usize {
        self.entries.iter().filter(|e| matches!(e, Entry::Body { kind: 3, .. })).count()
    }
    /// The legs that keep their state, of `n` lanes, and no carried region.
    #[cfg(test)]
    pub(super) fn lean_legs(&self, n: usize) -> usize {
        let ends = self.legs.iter().skip(1).map(|x| x.2).chain([self.starts.len()]);
        self.legs.iter().zip(ends).filter(|(x, e)| e - x.2 == n * (1 + self.seeds)).count()
    }
    /// The bytes the log holds.
    pub(crate) fn bytes(&self) -> usize {
        self.entries.len() * std::mem::size_of::<Entry>()
            + (self.starts.len() + self.caps.len()) * 8
            + self.tape_bytes()
    }
}

/// Free this thread's pooled slot buffers and run logs
/// (`kernel_jit::release_thread_caches`, #3077): each keeps the largest run it ever served. A
/// pool borrowed right now is left.
pub(super) fn release_thread_buffers() {
    let _ = BUFS.try_with(|p| p.try_borrow_mut().map(|mut p| *p = Vec::new()));
    let _ = LOGS.try_with(|p| p.try_borrow_mut().map(|mut p| *p = Vec::new()));
    let _ = SPARE.try_with(|p| p.try_borrow_mut().map(|mut p| *p = Vec::new()));
}

/// The doubles of tape this thread's logs hold.
#[cfg(test)]
pub(super) fn held() -> usize {
    HELD.with(std::cell::Cell::get)
}

/// How many slot buffers and run logs this thread's pools hold (test seam).
#[cfg(any(test, feature = "test-support"))]
pub(super) fn pooled_buffers() -> usize {
    BUFS.with(|p| p.borrow().len()) + LOGS.with(|p| p.borrow().len())
}

/// Lanes with `front` doubles before them, a rows kernel's own ([`LoopKernels::pad`]).
struct Padded {
    v: Vec<f64>,
    front: usize,
}

impl Padded {
    fn new(front: usize, len: usize) -> Padded {
        let mut v = take_buf();
        v.resize(front + len, 0.0);
        Padded { v, front }
    }
    /// The lanes, `front` doubles before which are the buffer's too.
    fn ptr(&mut self) -> *mut f64 {
        // SAFETY: the buffer holds at least `front` doubles.
        unsafe { self.v.as_mut_ptr().add(self.front) }
    }
    /// The `n` doubles that end where the lanes' offset `at` starts.
    fn below(&mut self, at: usize, n: usize) -> &mut [f64] {
        &mut self.v[self.front + at - n..self.front + at]
    }
}

impl std::ops::Deref for Padded {
    type Target = [f64];
    fn deref(&self) -> &[f64] {
        &self.v[self.front..]
    }
}

impl std::ops::DerefMut for Padded {
    fn deref_mut(&mut self) -> &mut [f64] {
        &mut self.v[self.front..]
    }
}

/// Run `b`'s kernel `k` in place through `table` over the slots `buf` and, of a rows run, each of
/// `seeds` blocks of `tb`, `stride` apart, writing what it keeps to `tape`.
#[allow(clippy::too_many_arguments)]
fn call_body(
    b: &LoopBody, k: &Tiered, table: &[u32], buf: &mut Padded, tb: &mut Padded, stride: usize,
    seeds: usize, mut tape: &mut [f64],
) {
    let (idx, lits) = (table.as_ptr(), b.lits.as_ptr());
    if seeds == 0 {
        // SAFETY: every slot in `table` is one of the run's, whose lanes `buf` holds, laid out as
        // the kernel's layout reads them; a taped kernel's tape, in the argument a forward does
        // not read, has room for what it keeps.
        unsafe { k.call(buf.ptr(), tape.as_mut_ptr(), idx, lits) };
        return;
    }
    // SAFETY: as above, for each seed's block of `tb` too, with room for the kernel's tape
    // before each.
    unsafe { k.call_seeds(buf.ptr(), tb.ptr(), stride, seeds, idx, lits) };
    for sd in 0..=seeds {
        let from = match sd {
            0 => buf.below(0, k.tape[0]),
            _ => tb.below((sd - 1) * stride, k.tape[1]),
        };
        let (to, rest) = tape.split_at_mut(from.len());
        to.copy_from_slice(from);
        tape = rest;
    }
}

/// A loop call running over one layout's kernels.
struct LoopRun {
    spec: Arc<LoopSpec>,
    kern: Arc<LoopKernels>,
    l: usize,
    sl: Slots,
    /// The slots' lanes.
    buf: RefCell<Padded>,
    /// `[u0 (n), captures]`, `l` lanes each.
    inputs: Vec<f64>,
    st: RefCell<RunState>,
    /// A run along several directions at once (#2980): per seed every slot's tangents, which
    /// follow `buf` through every operation the run applies to it.
    rows: Option<Rows>,
}

/// A rows run's tangents ([`run_loop_rows`]): per seed its slots' tangent lanes (`stride` doubles
/// each, the slots' and room for the next seed's tape), its inputs' tangents, and what the run
/// takes per seed — points and the pending
/// continuous extension.
struct Rows {
    seeds: usize,
    stride: usize,
    tb: RefCell<Padded>,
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
    /// The slot the current state is at: its own, or in the carried region of the step that was
    /// accepted last ([`Next`]).
    u: usize,
    /// The forced step steps take instead of the step, while a crossing is located (#2649).
    force: Option<usize>,
}

/// How far a run's log reached at one point ([`LoopRun::mark`]): its entries and tape.
struct LogMark {
    entries: usize,
    tape: usize,
}

impl LoopRun {
    /// Where the log stands now.
    fn mark(&self) -> LogMark {
        let st = self.st.borrow();
        let (entries, tape) = st.log.as_ref().map_or((0, 0), |l| (l.entries.len(), l.len));
        LogMark { entries, tape }
    }

    /// Before an attempted step or a jump, carried region `r` current: a new leg of the log where
    /// its tape is full. `carried`: what follows reads that region (a step that begins with its
    /// start body does not, as the start makes the region it reads, nor does a jump).
    fn leg(&self, r: usize, carried: bool) {
        let mut st = self.st.borrow_mut();
        let u = st.u;
        let Some(log) = st.log.as_mut() else { return };
        if log.legs.is_empty() || log.len >= leg_len() {
            log.legs.push((log.entries.len(), r as u8, log.starts.len(), u));
            log.len = 0;
            let (sl, l) = (self.sl, self.l);
            let mut keep = |a: &[f64]| {
                log.starts.extend_from_slice(&a[u * l..][..self.spec.n * l]);
                let c = sl.carried[r] * l;
                if carried {
                    log.starts.extend_from_slice(&a[c..c + (sl.carried[1] - sl.carried[0]) * l]);
                }
            };
            keep(&self.buf.borrow());
            if let Some(r) = self.rows.as_ref() {
                r.tb.borrow().chunks_exact(r.stride).for_each(keep);
            }
        }
    }

    /// The current state in its own slots, where a jump reads it and a fresh stepper leaves it.
    fn settle(&self) {
        let mut st = self.st.borrow_mut();
        let (at, to) = (st.u, self.sl.u);
        if at == to {
            return;
        }
        st.u = to;
        if let Some(log) = st.log.as_mut() {
            log.entries.push(Entry::Settled { at });
        }
        let (l, nl) = (self.l, self.spec.n * self.l);
        let copy = |a: &mut [f64]| a.copy_within(at * l..at * l + nl, to * l);
        copy(&mut self.buf.borrow_mut());
        if let Some(r) = self.rows.as_ref() {
            r.tb.borrow_mut().chunks_exact_mut(r.stride).for_each(copy);
        }
    }

    /// Drop what the log took since `m`.
    fn rewind(&self, m: &LogMark) {
        if let Some(log) = self.st.borrow_mut().log.as_mut() {
            log.entries.truncate(m.entries);
            log.len = m.tape;
        }
    }

    fn new(
        spec: &Arc<LoopSpec>, kern: &Arc<LoopKernels>, l: usize, inputs: &[f64], log: Option<Log>,
        rows: Option<(&[f64], usize)>,
    ) -> Self {
        let (n, nc) = (spec.n, spec.n_caps);
        let sl = kern.sl;
        let caps = sl.caps;
        let mut buf = Padded::new(kern.pad[0], sl.total * l);
        buf[caps * l..(caps + nc) * l].copy_from_slice(&inputs[n * l..(n + nc) * l]);
        let mut ins = take_buf();
        ins.extend_from_slice(inputs);
        let rows = rows.map(|(tin, seeds)| {
            let (stride, w_in) = (sl.total * l + kern.pad[1], (n + nc) * l);
            let mut tb = Padded::new(kern.pad[1], seeds * stride);
            for sd in 0..seeds {
                tb[sd * stride + caps * l..sd * stride + (caps + nc) * l]
                    .copy_from_slice(&tin[sd * w_in + n * l..(sd + 1) * w_in]);
            }
            let per = || RefCell::new(vec![Vec::new(); seeds]);
            Rows {
                seeds,
                stride,
                tb: RefCell::new(tb),
                tin: tin.to_vec(),
                hard: per(),
                soft: per(),
                pend: per(),
            }
        });
        let mut log = log;
        if let Some(log) = log.as_mut() {
            log.clear();
            if log.tape.is_empty() {
                log.tape = take_spare();
            }
            log.kern = Some(kern.clone());
            log.seeds = rows.as_ref().map_or(0, |r| r.seeds);
            log.caps.clear();
            log.caps.extend_from_slice(&inputs[n * l..(n + nc) * l]);
            for tin in rows.iter().flat_map(|r| r.tin.chunks_exact((n + nc) * l)) {
                log.caps.extend_from_slice(&tin[n * l..]);
            }
        }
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
                u: sl.u,
                ..Default::default()
            }),
        }
    }

    /// Run `b`'s kernel `k` in place through `table` (carried region `r` current); `false` when
    /// its guard fails. A run that keeps a log logs the body and what it kept.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self, b: &LoopBody, k: &Tiered, table: &[u32], m: usize, kind: u16, r: usize, next: bool,
    ) -> bool {
        let l = self.l;
        let mut buf = self.buf.borrow_mut();
        let mut st = self.st.borrow_mut();
        let seeds = self.rows.as_ref().map_or(0, |r| r.seeds);
        let tape = match st.log.as_mut() {
            Some(log) if self.kern.taped => {
                let at = log.grow(k.tape[0] + seeds * k.tape[1]);
                let (t, dt) = (buf[self.sl.t * l], buf[(self.sl.t + 1) * l]);
                log.entries.push(Entry::Body { m, kind, r: r as u8, next, t, dt, tape: at });
                &mut log.tape[at..]
            }
            _ => &mut [],
        };
        debug_assert!(
            buf.len() >= self.sl.total * l && table.iter().all(|&s| (s as usize) < self.sl.total),
            "a body call needs every slot's lanes in `buf`: {} < {} slots × {l} lanes",
            buf.len(),
            self.sl.total
        );
        match self.rows.as_ref() {
            Some(r) => {
                let tb = &mut r.tb.borrow_mut();
                call_body(b, k, table, &mut buf, tb, r.stride, seeds, tape)
            }
            None => {
                call_body(b, k, table, &mut buf, &mut Padded { v: vec![], front: 0 }, 0, 0, tape)
            }
        }
        // What the body left out is read by nothing: a reader of it would meet a `NaN`.
        #[cfg(test)]
        if kind != 3 {
            let (at, c) = (self.sl.carried[1 - r], self.spec.bodies.methods[m].c);
            for k in (0..c).filter(|&k| !b.outs.contains(&(k as u32))) {
                buf[(at + k) * l..(at + k + 1) * l].fill(f64::NAN);
            }
        }
        let ok = !b.guarded || buf[self.sl.guard * l] == 1.0;
        if !ok && super::debug() {
            let vars: Vec<f64> = table[..b.n_vars].iter().map(|&s| buf[s as usize * l]).collect();
            eprintln!("kjit: loop body guard failed: method {m} kind {kind} vars {vars:?}");
        }
        ok
    }

    /// Take the current state's lanes as a point.
    fn take_point(&self, st: &mut RunState, soft: bool, unfinished: bool) {
        let (n, l) = (self.spec.n, self.l);
        let buf = self.buf.borrow();
        let at = st.u;
        let u = &buf[at * l..(at + n) * l];
        let dst = if soft { &mut st.soft } else { &mut st.hard };
        let idx = dst.len() / (n * l);
        if unfinished {
            // `v · NaN` in every lane, as the dual tail is formed.
            dst.extend(u.iter().map(|&v| v * f64::NAN));
        } else {
            dst.extend_from_slice(u);
        }
        if let Some(r) = self.rows.as_ref() {
            let tb = r.tb.borrow();
            let stride = r.stride;
            let mut pts = if soft { r.soft.borrow_mut() } else { r.hard.borrow_mut() };
            for (sd, d) in pts.iter_mut().enumerate() {
                let tu = &tb[sd * stride + at * l..sd * stride + (at + n) * l];
                if unfinished {
                    d.extend(tu.iter().map(|&v| v * f64::NAN));
                } else {
                    d.extend_from_slice(tu);
                }
            }
        }
        if let Some(log) = st.log.as_mut() {
            log.entries.push(Entry::Point { soft, idx, unfinished, at });
        }
    }

    fn fail(&self) {
        self.st.borrow_mut().ok = false;
    }
}

impl Drop for LoopRun {
    fn drop(&mut self) {
        give_buf(std::mem::take(&mut self.buf.get_mut().v));
        if let Some(r) = self.rows.as_mut() {
            give_buf(std::mem::take(&mut r.tb.get_mut().v));
        }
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
        let m = match run.spec.bodies.methods.iter().position(|x| x.method == method) {
            Some(m) => m,
            None => {
                run.fail();
                0
            }
        };
        run.settle();
        let mb = &run.spec.bodies.methods[m];
        let (cl, c) = (mb.cl, mb.c);
        {
            let mut st = run.st.borrow_mut();
            let st = &mut *st;
            st.active_m = m;
            if let Some(log) = st.log.as_mut() {
                log.entries.push(Entry::NewStepper);
            }
        }
        // A fresh stepper's carried state is zero.
        {
            let sl = run.sl;
            let l = run.l;
            let mut buf = run.buf.borrow_mut();
            buf[sl.carried[0] * l..(sl.carried[1] + c) * l].fill(0.0);
            if let Some(r) = run.rows.as_ref() {
                let stride = r.stride;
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
            next: false,
            swaps: 0,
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
            let (stride, w_in) = (r.stride, (n + run.spec.n_caps) * l);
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
        st.u = run.sl.u;
        if let Some(log) = st.log.as_mut() {
            log.clear();
            log.entries.push(Entry::Begin);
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
            let r = st.active_cur as u8;
            log.entries.push(Entry::Interp { m, idx, i, theta, dt, r, at: st.u });
        }
        if st.pend.len() != n * l {
            st.pend.clear();
            st.pend.resize(n * l, 0.0);
        }
        // Every lane off the continuous extension, which is linear in the lanes: the step's
        // carried state at that lane's stride, from the state it started at.
        let cl = run.spec.bodies.methods[m].cl;
        let buf = run.buf.borrow();
        let base = sl.carried[st.active_cur] * l;
        for lane in 0..l {
            let c = sol::Carried::new(&buf[base + lane..], l);
            let u_old = buf[(st.u + i) * l + lane];
            st.pend[i * l + lane] = cl.interp(c, theta, u_old, dt, i);
        }
        // The extension is linear in the lanes, so each seed's tangent is the same map of its
        // carried state's tangents.
        if let Some(r) = run.rows.as_ref() {
            let stride = r.stride;
            let tb = r.tb.borrow();
            for (sd, p) in r.pend.borrow_mut().iter_mut().enumerate() {
                if p.len() != n * l {
                    p.clear();
                    p.resize(n * l, 0.0);
                }
                let t = &tb[sd * stride..(sd + 1) * stride];
                for lane in 0..l {
                    let c = sol::Carried::new(&t[base + lane..], l);
                    let u_old = t[(st.u + i) * l + lane];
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
    fn tail(&self, soft: bool, unfinished: bool) {
        let mut st = self.0.st.borrow_mut();
        self.0.take_point(&mut st, soft, unfinished);
    }
    fn switches(&self) -> usize {
        self.0.spec.bodies.jumps.len() / 2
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
        run.settle();
        run.leg(0, false);
        run.buf.borrow_mut()[sl.t * l] = t;
        {
            // The jump writes only the lanes its states can carry; the rest of the slots it
            // writes into are what the state is copied from, so they start as zeros.
            let at = sl.carried[0] * l;
            run.buf.borrow_mut()[at..at + n * l].fill(0.0);
            if let Some(r) = run.rows.as_ref() {
                let stride = r.stride;
                let mut tb = r.tb.borrow_mut();
                for sd in 0..r.seeds {
                    tb[sd * stride + at..sd * stride + at + n * l].fill(0.0);
                }
            }
        }
        let (kern, table) = (&run.kern.jumps[m], &run.kern.t.jumps[m]);
        if !run.run(&run.spec.bodies.jumps[m], kern, table, m, 3, 0, false) {
            run.fail();
        }
        let src = sl.carried[0] * l;
        run.buf.borrow_mut().copy_within(src..src + n * l, sl.u * l);
        if let Some(r) = run.rows.as_ref() {
            let stride = r.stride;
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
    /// Whether the current region is an accepted step's as that step wrote it ([`Next`]).
    next: bool,
    /// Whose rows an attempt's solves had to swap (a level of `linsolve::Swaps`): the steps after it
    /// start there, not each at none.
    swaps: usize,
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
        let (b, k, table) = run.kern.body(&run.spec, self.m, kind as u16, self.cur, self.next);
        if !run.run(b, k, table, self.m, kind as u16, self.cur, self.next) {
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
        &mut self, rhs: &sol::RhsG<'_, f64>, u: &[f64], params: &[f64], t: f64, dt: f64,
        opts: &OdeSolverOptions,
    ) -> f64 {
        {
            let (l, ts) = (self.run.l, self.run.sl.t);
            let mut buf = self.run.buf.borrow_mut();
            buf[ts * l] = t;
            buf[(ts + 1) * l] = dt;
        }
        self.run.leg(self.cur, self.started);
        if !self.started {
            self.body(0);
        }
        let force = self.run.st.borrow().force;
        self.attempt_mark = Some(self.run.mark());
        let kind = force.map_or(1, |j| 4 + j);
        let n_sw = self.run.spec.bodies.jumps.len() / 2;
        #[cfg(test)]
        if self.swaps > 0 && kind >= 4 {
            FORCED_SWAPS.with(|c| c.set(c.get() + 1));
        }
        let ok = self.run.st.borrow().ok;
        self.body(MethodBodies::swapping(kind, self.swaps, n_sw));
        while self.value(|c| self.cl.swaps(c)) {
            self.swaps += 1;
            #[cfg(test)]
            SWAPPED.with(|c| {
                let mut n = c.get();
                n[self.swaps - 1] += 1;
                c.set(n);
            });
            // The step again from where it started, with the next solves' row swaps. A guard that
            // failed on the stages of the solves without them says nothing of this step.
            self.run.st.borrow_mut().ok = ok;
            if let Some(m) = &self.attempt_mark {
                self.run.rewind(m);
            }
            self.cur = 1 - self.cur;
            self.body(MethodBodies::swapping(kind, self.swaps, n_sw));
        }
        self.started = true;
        self.run.st.borrow_mut().active_cur = self.cur;
        let (l, base) = (self.run.l, self.run.sl.carried[self.cur]);
        let un = base + self.cl.u_new_at();
        let buf = self.run.buf.borrow();
        for (i, x) in self.u_new.iter_mut().enumerate() {
            *x = buf[(un + i) * l];
        }
        let c = sol::Carried::new(&buf[base * l..], l);
        let sol::CarriedLayout::Ros { n, method } = self.cl else {
            return self.cl.err(c, u, dt, opts);
        };
        if !self.cl.usable(c) {
            return f64::INFINITY;
        }
        // The step's start (`f0`, `J`) is in the region the step read.
        let s = sol::Carried::new(&buf[self.run.sl.carried[1 - self.cur] * l..], l);
        let (un, mut x, mut f) = (self.cl.u_new_at(), Vec::new(), Vec::new());
        let at = |i: usize, xi: f64| {
            x.clear();
            x.extend_from_slice(&u[..n]);
            x[i] = xi;
            f.resize(n, 0.0);
            rhs(&x, params, t, &mut f);
            f[i]
        };
        crate::ode::rosenbrock::err_norm_over_tolerance(
            n,
            method,
            dt,
            |i| c.at(un + i),
            |i| c.at(un + n + i),
            |i| u[i],
            |i| s.at(n + i * n + i),
            |i| s.at(i),
            at,
            opts,
        )
    }
    fn u_new(&self) -> &[f64] {
        &self.u_new
    }
    fn interpolate_component(&self, theta: f64, u_old: &[f64], dt: f64, i: usize) -> f64 {
        self.value(|c| self.cl.interp(c, theta, u_old[i], dt, i))
    }
    fn on_accept(&mut self) {
        self.attempt_mark = None;
        if let Some(x) = &self.run.spec.bodies.methods[self.m].next {
            let mut st = self.run.st.borrow_mut();
            st.u = self.run.sl.carried[self.cur] + x.u;
            if let Some(log) = st.log.as_mut() {
                log.entries.push(Entry::Accepted { m: self.m, r: self.cur as u8 });
            }
            self.next = true;
            return;
        }
        self.body(2);
        self.started = false;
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

#[cfg(test)]
thread_local! {
    /// The attempts of this thread's runs that went on to the step with the value solves' row swaps,
    /// and to the one with the blocks'.
    pub(super) static SWAPPED: std::cell::Cell<[usize; 2]> = const { std::cell::Cell::new([0; 2]) };
    /// The steps forced to a switch's arm that swapped rows.
    pub(super) static FORCED_SWAPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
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
    let Some(b) = spec.basis.as_ref().filter(|_| kern.own) else {
        return run_loop_g(spec, kern, l, inputs, out, auto, log, None);
    };
    if l == 1 {
        return run_loop_g(&b.spec, kern, 1, inputs, out, auto, log, None);
    }
    let w = kern.l;
    let (mut own, mut jac) = (take_buf(), take_buf());
    own.resize(spec.n_in() * w, 0.0);
    jac.resize(spec.n_out() * w, 0.0);
    for (x, z) in own.chunks_exact_mut(w).zip(inputs.chunks_exact(l)) {
        x[0] = z[0];
    }
    for (d, &i) in b.inputs.iter().enumerate() {
        own[i * w + 1 + d] = 1.0;
    }
    let mut log = log;
    let ok = run_loop_g(&b.spec, kern, w, &own, &mut jac, auto, log.as_deref_mut(), None);
    if ok {
        for (y, j) in out.chunks_exact_mut(l).zip(jac.chunks_exact(w)) {
            y.fill(0.0);
            y[0] = j[0];
            b.expand(&j[1..], inputs, l, &mut y[1..]);
        }
    }
    if let Some(log) = log {
        log.z.clear();
        log.z.extend_from_slice(inputs);
        std::mem::swap(&mut log.jac, &mut jac);
    }
    give_buf(own);
    give_buf(jac);
    ok
}

/// A loop call along `seeds` directions at once (#2980): `kern` the kernels at the base layout
/// for [`super::Sweep::TapedRows`], `tin` per seed its inputs' tangents (laid out as
/// `inputs`), `tout` per seed its outputs' tangents (as `out`). The step decisions read the
/// values alone, so every seed takes the run's steps; each body runs its primal once and each
/// seed's tangent. `log` receives the run, every seed's in one, for [`run_loop_rev`].
#[allow(clippy::too_many_arguments)]
pub fn run_loop_rows(
    spec: &Arc<LoopSpec>, kern: &Arc<LoopKernels>, l: usize, inputs: &[f64], tin: &[f64],
    seeds: usize, out: &mut [f64], tout: &mut [f64], auto: &mut sol::OdeAutoSwitchState,
    log: &mut Log,
) -> bool {
    let mut rows = RowsIo { tin, seeds, tout };
    run_loop_g(spec, kern, l, inputs, out, auto, Some(log), Some(&mut rows))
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
    // A solve with a detector of its own keeps it, as on the generic paths, instead of the
    // one the plan's segments share.
    let mut own = spec.own_auto;
    let auto = own.as_mut().unwrap_or(auto);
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
    if let (Some(dst), Some(mut src)) = (log, st.log.take()) {
        src.settle();
        *dst = src;
    }
    let nh = st.hard.len();
    debug_assert_eq!(out.len(), nh + st.soft.len(), "a call writes all its results");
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

/// The coefficients of method `mb`'s continuous extension, by unit probes: component `i` of the
/// sample is `a_u·u_old[i] + Σ_b coef[b]·carried[b·n + i]`, `n` the states, whichever `i` it is.
/// Returns `a_u`.
fn interp_coefs(
    mb: &MethodBodies, n: usize, theta: f64, dt: f64, probe: &mut Vec<f64>, coef: &mut Vec<f64>,
) -> f64 {
    probe.clear();
    probe.resize(mb.c, 0.0);
    let a_u = mb.cl.interp(sol::Carried::new(probe, 1), theta, 1.0, dt, 0);
    coef.clear();
    for j in (0..mb.c).step_by(n) {
        probe[j] = 1.0;
        coef.push(mb.cl.interp(sol::Carried::new(probe, 1), theta, 0.0, dt, 0));
        probe[j] = 0.0;
    }
    a_u
}

/// The reverse of a loop call over `rev`, its bodies' reverses from their tapes: from the adjoints
/// of its outputs `out_adj`, add those of its inputs into `in_adj` (both laid out as
/// [`run_loop`]'s, one of `blocks` after another). The discrete adjoint of the steps as they
/// were taken, each body's at the values its forward kept, so the run is integrated once. `rev`'s
/// lanes are the forward's or its leading ones.
///
/// The adjoints live in the run's own slots (`Slots`), one block a seed, and each body reads and
/// adds to them in place through the forward's index table: its outputs' in, its inputs' and
/// captures' out. An in-step read-out is linear in the step's carried state and its start state,
/// at its constant `(theta, dt)`: its reverse is the transpose of that map (`interp_coefs`).
///
/// Of a rows run ([`run_loop_rows`], [`super::Sweep::FromTapeRows`]) block 0 is the adjoints'
/// values, which every seed shares, and block `1 + s` seed `s`'s tangents of them.
///
/// `tri`: a pair sweep's triangle ([`super::Sweep::Pairs`]), added to; empty for any other.
pub fn run_loop_rev(
    spec: &LoopSpec, rev: &LoopKernels, log: &Log, blocks: usize, out_adj: &[f64],
    in_adj: &mut [f64], tri: &mut [f64],
) -> bool {
    let Some(b) = spec.basis.as_ref().filter(|_| rev.own) else {
        return run_loop_rev_g(spec, rev, log, blocks, out_adj, in_adj, tri);
    };
    if rev.l == 1 {
        return run_loop_rev_g(&b.spec, rev, log, blocks, out_adj, in_adj, tri);
    }
    // The run's lanes, then the caller's.
    let (w, l) = (rev.l, 1 + b.n_eta);
    let (no, ni) = (spec.n_out(), spec.n_in());
    let curved = |blk: usize| match rev.back {
        Some(super::Back::Curvature) => true,
        Some(super::Back::Gradient) => blk == 1,
        Some(super::Back::Pairs) => true,
        _ => false,
    };
    let (mut oa, mut ia) = (take_buf(), take_buf());
    oa.resize(blocks * no * w, 0.0);
    ia.resize(blocks * ni * w, 0.0);
    for (blk, (o, y)) in oa.chunks_exact_mut(no * w).zip(out_adj.chunks_exact(no * l)).enumerate() {
        for (o, y) in o.chunks_exact_mut(w).zip(y.chunks_exact(l)) {
            o[0] = y[0];
            if !curved(blk) {
                b.gather(&y[1..], &log.z, l, &mut o[1..]);
            }
        }
    }
    let mut own_tri = vec![0.0; if tri.is_empty() { 0 } else { super::tri_slots(w) * w }];
    let ok = run_loop_rev_g(&b.spec, rev, log, blocks, &oa, &mut ia, &mut own_tri);
    if !own_tri.is_empty() {
        b.square(w - 1, &own_tri, &log.z, l, tri);
    }
    let adj = ia.chunks_exact(ni * w).zip(out_adj.chunks_exact(no * l));
    for (blk, (z, (own, y))) in in_adj.chunks_exact_mut(ni * l).zip(adj).enumerate() {
        for (z, own) in z.chunks_exact_mut(l).zip(own.chunks_exact(w)) {
            z[0] += own[0];
            if curved(blk) {
                b.expand(&own[1..], &log.z, l, &mut z[1..]);
            }
        }
        for (y, j) in y.chunks_exact(l).zip(log.jac.chunks_exact(w)) {
            if y[1..].iter().all(|&g| g == 0.0) {
                continue;
            }
            for (&i, &j) in b.inputs.iter().zip(&j[1..]) {
                for (z, &g) in z[i * l + 1..(i + 1) * l].iter_mut().zip(&y[1..]) {
                    *z += g * j;
                }
            }
        }
    }
    give_buf(oa);
    give_buf(ia);
    ok
}

/// [`run_loop_rev`] over the directions `rev`'s bodies are along.
fn run_loop_rev_g(
    spec: &LoopSpec, rev: &LoopKernels, log: &Log, blocks: usize, out_adj: &[f64],
    in_adj: &mut [f64], tri: &mut [f64],
) -> bool {
    let (sl, l, nl) = (rev.sl, rev.l, spec.n * rev.l);
    // A block's slots (a pair sweep's triangle the last), then room for the next one's tape.
    let slots = sl.total + tri.len() / l;
    let (w, stride) = (slots * l, slots * l + rev.pad[1]);
    let mut adj = Padded::new(rev.pad[0].max(rev.pad[1]), blocks * stride);
    let fill = |adj: &mut [f64], at: usize, slots: usize| {
        for a in adj.chunks_exact_mut(stride) {
            a[at * l..(at + slots) * l].fill(0.0);
        }
    };
    let out_w = out_adj.len() / blocks;
    let n_hard = spec.saveat.len();
    let (mut probe, mut coef, mut twice) = (take_buf(), take_buf(), Vec::new());
    let mut sample = (None, 0.0);
    // The leg whose tape is at hand, where the log has none of its own.
    let (whole, mut leg, mut again) = (log.len > 0, log.legs.len(), take_spare());
    for (at, e) in log.entries.iter().enumerate().rev() {
        match *e {
            Entry::Point { soft, idx, unfinished, at: u } => {
                let at = (if soft { n_hard + idx } else { idx }) * nl;
                for (a, g) in adj.chunks_exact_mut(stride).zip(out_adj.chunks_exact(out_w)) {
                    for (x, &g) in a[u * l..][..nl].iter_mut().zip(&g[at..at + nl]) {
                        *x += if unfinished { g * f64::NAN } else { g };
                    }
                }
            }
            Entry::Interp { m, idx, i, theta, dt, r, at: u } => {
                let mb = &spec.bodies.methods[m];
                // One set for a sample's components, which follow each other.
                let key = (m, theta.to_bits(), dt.to_bits());
                if sample.0 != Some(key) {
                    let a_u = interp_coefs(mb, spec.n, theta, dt, &mut probe, &mut coef);
                    sample = (Some(key), a_u);
                }
                let a_u = sample.1;
                let (at, c0) = ((n_hard + idx) * nl + i * l, sl.carried[r as usize]);
                for (a, g) in adj.chunks_exact_mut(stride).zip(out_adj.chunks_exact(out_w)) {
                    for (x, &g) in g[at..at + l].iter().enumerate() {
                        a[(u + i) * l + x] += g * a_u;
                        for (b, &c) in coef.iter().enumerate().filter(|(_, &c)| c != 0.0) {
                            a[(c0 + b * spec.n + i) * l + x] += g * c;
                        }
                    }
                }
            }
            // The carried state starts fresh: nothing before it is read through it.
            Entry::NewStepper => fill(&mut adj, sl.carried[0], sl.t - sl.carried[0]),
            Entry::Begin => break,
            Entry::Settled { at } => {
                for a in adj.chunks_exact_mut(stride) {
                    for j in 0..nl {
                        a[at * l + j] += std::mem::take(&mut a[sl.u * l + j]);
                    }
                }
            }
            // The region the accepted step read is dead after it: what that step, and the
            // read-outs inside it, add there starts here.
            Entry::Accepted { m, r } => {
                for f in &spec.bodies.methods[m].accept.fresh {
                    fill(&mut adj, sl.carried[1 - r as usize] + f.start, f.len());
                }
            }
            Entry::Body { m, kind, r, next, tape, .. } => {
                if !whole && (leg == log.legs.len() || at < log.legs[leg].0) {
                    // Not always the one before: a run given up on a rejected attempt can end in
                    // a leg that holds no body.
                    leg = log.legs.partition_point(|x| x.0 <= at) - 1;
                    log.retake(spec, leg, &mut again);
                }
                let (b, k, table) = rev.body(spec, m, kind, r as usize, next);
                if next {
                    // Its region's adjoints started at its accept; a step given up has none.
                } else if kind == 3 {
                    // The state after a jump is the copy of what the jump wrote.
                    for a in adj.chunks_exact_mut(stride) {
                        a.copy_within(sl.u * l..sl.u * l + nl, sl.carried[0] * l);
                    }
                    fill(&mut adj, sl.u, spec.n);
                } else {
                    // The region the body read is dead after it: its adjoints start here, those
                    // anything reads.
                    for f in &b.fresh {
                        fill(&mut adj, sl.carried[r as usize] + f.start, f.len());
                    }
                }
                let kept = &if whole { &log.tape } else { &again }[tape..];
                // A gradient's two adjoints are one call's, through a doubled table; a rows
                // reverse reads adjoints alone, both halves' slots the same.
                let (table, stride, seeds, base) = if k.tape[1] > 0 || rev.pad[1] > 0 {
                    k.doubled(table, 0, &mut twice);
                    let mut at = 0;
                    for bk in 0..blocks {
                        let n = k.tape[bk.min(1)];
                        adj.below(bk * stride, n).copy_from_slice(&kept[at..at + n]);
                        at += n;
                    }
                    (&twice[..], stride, blocks - 1, adj.ptr())
                } else if k.rows {
                    k.doubled(table, sl.total as u32, &mut twice);
                    (&twice[..], 2 * stride, 1, kept[..k.tape[0]].as_ptr() as *mut f64)
                } else {
                    let mut table = table;
                    if !tri.is_empty() {
                        twice.clear();
                        twice.extend_from_slice(table);
                        twice.extend(sl.total as u32..slots as u32);
                        table = &twice;
                    }
                    (table, stride, blocks, kept[..k.tape[0]].as_ptr() as *mut f64)
                };
                let first = blocks - seeds * (stride / (w + rev.pad[1]));
                // SAFETY: `table` names slots below `sl.total` (a doubled one's below twice it),
                // each seed's block of `adj` holds as many, and the kernel reads `k.tape` doubles
                // of its tape: at `base`, or before it and each seed's block.
                unsafe {
                    k.call_seeds(
                        base,
                        adj.ptr().add(first * (w + rev.pad[1])),
                        stride,
                        seeds,
                        table.as_ptr(),
                        b.lits.as_ptr(),
                    )
                };
                match kind {
                    // An accept writes the state without reading it.
                    2 => fill(&mut adj, sl.u, spec.n),
                    3 => fill(&mut adj, sl.carried[0], spec.n),
                    _ => {}
                }
            }
        }
    }
    tri.iter_mut().zip(&adj[sl.total * l..]).for_each(|(t, x)| *t += x);
    let in_w = in_adj.len() / blocks;
    for (a, g) in adj.chunks_exact(stride).zip(in_adj.chunks_exact_mut(in_w)) {
        let (u, caps) = (&a[sl.u * l..][..nl], &a[sl.caps * l..][..spec.n_caps * l]);
        for (x, &g) in g.iter_mut().zip(u.iter().chain(caps)) {
            *x += g;
        }
    }
    give_spare(again);
    for b in [adj.v, probe, coef] {
        give_buf(b);
    }
    true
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

    /// A step hands on what is read: RK45's next step reads the last stage (its first) and the
    /// state, so an accept writes those alone and a reverse starts the adjoints of those alone;
    /// the in-step read-outs add the step's first stage. The step keeps for its reverse the
    /// stages' states (12), the rate and the step's own two factors (`dt`, `dt·a21`), and nothing
    /// for the adjoints of the clock and of the tableau, which nothing reads. Mutations: an accept that writes the whole carried state, a clock with a
    /// derivative, and a kernel whose dead instructions count as readers (the tape is 27, the stages' slopes in it) each
    /// fail here; a read left out of `CarriedLayout::reads` meets the `NaN` that `LoopRun::run`
    /// leaves in tests.
    #[test]
    fn a_step_hands_on_only_what_is_read() {
        let bare = segment(2, 0.8, 3.0, &[]);
        let m = &bare.bodies.methods[0];
        assert_eq!((m.method, m.c), (OdeMethod::Rk45, 18));
        assert_eq!(m.start.outs, [0, 1]);
        assert_eq!(m.accept.outs, [0, 1, 18, 19]);
        assert_eq!(m.accept.fresh, [12..14, 16..18]);
        assert_eq!(m.step.fresh, [0..2]);
        // All but the second stage: the error norm, the state and, of the sixth stage's state
        // (14, 15) alone, the stiffness estimate, which a `NaN` would switch off unseen.
        assert_eq!(m.step.outs, (0..18).filter(|k| ![2, 3].contains(k)).collect::<Vec<u32>>());
        let soft = segment(2, 0.8, 3.0, &[0.7]);
        assert_eq!(soft.bodies.methods[0].accept.fresh, [0..2, 12..14, 16..18]);
        let k = LoopKernels::resolve(&bare, Layout::F64, Sweep::Taped, None).expect("resolves");
        assert_eq!(k.methods[0][1].tape, [15, 0]);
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
                + t.methods.iter().flatten().flatten().map(n).sum::<usize>()
                + t.forced.iter().flatten().flatten().map(n).sum::<usize>()
                + t.next.iter().flatten().flatten().map(n).sum::<usize>()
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
