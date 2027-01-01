//! Extended Kalman Filter for SDE-based ODE models.
//!
//! Given an Itô SDE  dX = f(X,t,θ) dt + diag(√σ²_w) dW  the EKF propagates
//! both the mean state and the state covariance
//! matrix P between events, then applies a scalar Kalman update at each
//! observation time.
//!
//! Covariance prediction (continuous-discrete EKF):
//!   dP/dt = F·P + P·Fᵀ + Q
//! together with the mean, in closed form where f is linear (`ode::linear_pair`), where F = ∂f/∂X is the **exact** state Jacobian (the right-hand side's forward tangent,
//! one `DualT<1, T>` pass per state) and Q = diag(σ²_w).
//!
//! Measurement update at obs j (scalar observation y_j of state obs_cmt, #1285):
//!   ŷ   = x̃`c`                   (one-step-ahead prediction, the reported IPRED)
//!   S   = P̃`c,c` + R_j          (innovation variance)
//!   K   = P̃`:,c` / S             (Kalman gain vector)
//!   x⁺  = x̃ + K·(y_j − ŷ)        (corrected mean; the next interval integrates from it)
//!   P⁺  = (I - K·eₓᵀ) · P̃      (updated covariance)
//!
//! Each observation returns the pre-update pair `(ŷ, P̃[c,c])`: the caller scores the
//! innovation `y_j − ŷ` against `R_j + P̃[c,c]`, the prediction-error decomposition of the
//! state-space likelihood (Overgaard et al. 2005; Tornøe et al. 2005).
//!
//! The filter is written once over a number type `T` ([`solve_ekf_g`]): `T = f64` is the
//! value path, and the recording type records it into a subject's compiled plan, so the
//! mean, the covariance and the Jacobian all carry exact derivatives. Matrices are flat
//! row-major `Vec<T>`; the state is a handful of compartments.

use crate::dosing::{
    is_real_infusion, note_ss_nonconvergence_if_capped, SsStopTracker, SS_EQUILIBRATION_CYCLES,
};
use crate::ode::linear_pair::{at, LinearPair};
use crate::ode::predictions::active_infusion_doses_g;
use crate::ode::solver::{
    solve_ode_g_with_auto_state, OdeAutoSwitchState, OdeMethod, OdeSolverOptions,
};
use crate::sens::jet::DualT;
use crate::sens::linsolve::structural_zero;
use crate::sens::num::vm::VmNum;
use crate::sens::num::BranchCmp;
use crate::sens::num::NonRecRead;
use crate::types::DoseEvent;
use std::cell::RefCell;

/// A right-hand side `du = f(u, p, t)` the filter can evaluate over any number type, so the
/// same code gives the mean (`T = f64` or the recording type) and, over `DualT<1, T>`, the
/// exact Jacobian. `scratch` is kept between the calls of one solve. `anchors` are the clocks the `[odes]` block reads besides `t`: the first
/// dose time (`TAFD`) and the last effective dose time (`TAD`), `NaN` where absent. The `TAD`
/// anchor is a number of the filter's type: a steady-state quiet window's is the (possibly
/// modeled) infusion window's negative.
pub trait EkfRhs {
    fn eval<U: VmNum>(
        &self, u: &[U], p: &[U], t: U, anchors: Anchors<U>, du: &mut [U], scratch: &mut [Vec<U>; 2],
    );
}

/// The `(TAFD, TAD)` clock anchors of [`EkfRhs::eval`].
pub type Anchors<T> = (f64, T);

/// The compiled `[odes]` program as the filter's right-hand side.
pub struct ProgramRhs<'a>(pub &'a crate::parser::model_parser::OdeRhsProgram);

impl EkfRhs for ProgramRhs<'_> {
    fn eval<U: VmNum>(
        &self, u: &[U], p: &[U], t: U, anchors: Anchors<U>, du: &mut [U],
        [vars, stack]: &mut [Vec<U>; 2],
    ) {
        crate::sens::ode_provider::eval_rhs_at_offset(
            self.0,
            u,
            p,
            t,
            U::from_f64(0.0),
            anchors.0,
            // No clock offset: the EKF ignores resets (`W_SDE_RESET`) but steps on the
            // reader's shifted `obs_times`, so on data that restarts `TIME`, `TIME` here
            // still reads the engine clock, unlike every other `[odes]` engine (#1978, #3610).
            0.0,
            anchors.1,
            du,
            vars,
            stack,
        );
    }
}

/// What a subject's filter moves by, the same in every interval.
struct System<'a, T: VmNum, R> {
    rhs: &'a R,
    params: &'a [T],
    /// The parameters as the tangents of a [`Drift`] read them.
    lifted: Vec<DualT<1, T>>,
    q_diag: &'a [T],
    opts: &'a OdeSolverOptions,
    linear: Option<LinearPair<T>>,
}

impl<'a, T: VmNum, R: EkfRhs> System<'a, T, R> {
    fn new(rhs: &'a R, params: &'a [T], q_diag: &'a [T], opts: &'a OdeSolverOptions) -> Self {
        let lifted: Vec<_> = params.iter().map(|&x| lift(x)).collect();
        // The method says that the right-hand side is affine in the states and reads no clock.
        let linear = (opts.method == OdeMethod::Linear).then(|| {
            let zero = T::from_f64(0.0);
            let drift = Drift::new(rhs, &[], (f64::NAN, zero), &lifted);
            let origin = vec![zero; q_diag.len()];
            let mut b = origin.clone();
            let a = drift.linearised(&origin, zero, &mut b);
            LinearPair::new(&a, b, q_diag)
        });
        System { rhs, params, lifted, q_diag, opts, linear }
    }
}

/// The right-hand side over one stretch of time, with its infusion rates and its clocks.
struct Drift<'a, T: VmNum, R> {
    rhs: &'a R,
    active: &'a [(usize, T)],
    anchors: Anchors<T>,
    params: &'a [DualT<1, T>],
    buffers: RefCell<Buffers<T>>,
}

/// What [`Drift::linearised`] fills at every stage; `jac` is its `F`.
struct Buffers<T: VmNum> {
    u: Vec<DualT<1, T>>,
    du: Vec<DualT<1, T>>,
    jac: Mat<T>,
    scratch: [Vec<DualT<1, T>>; 2],
}

fn lift<T: VmNum>(x: T) -> DualT<1, T> {
    DualT { v: x, g: [T::from_f64(0.0)] }
}

impl<'a, T: VmNum, R: EkfRhs> Drift<'a, T, R> {
    fn new(
        rhs: &'a R, active: &'a [(usize, T)], anchors: Anchors<T>, params: &'a [DualT<1, T>],
    ) -> Self {
        let buffers =
            Buffers { u: vec![], du: vec![], jac: vec![], scratch: [Vec::new(), Vec::new()] };
        Drift { rhs, active, anchors, params, buffers: RefCell::new(buffers) }
    }

    /// Writes `f` at `u` and returns `F = ∂f/∂X`: column `j` is the forward tangent in direction
    /// `e_j`. A recording type records the tangent as expressions, so the covariance's derivatives
    /// with respect to θ and η flow through `F` exactly.
    fn linearised(&self, u: &[T], t: T, f: &mut [T]) -> std::cell::Ref<'_, [T]> {
        let n = u.len();
        {
            let Buffers { u: ud, du, jac, scratch } = &mut *self.buffers.borrow_mut();
            ud.clear();
            ud.extend(u.iter().map(|&x| lift(x)));
            du.resize(n, lift(u[0]));
            jac.resize(n * n, u[0]);
            let anchors = (self.anchors.0, lift(self.anchors.1));
            for j in 0..n {
                ud[j].g = [T::from_f64(1.0)];
                self.rhs.eval(ud, self.params, lift(t), anchors, du, scratch);
                for i in 0..n {
                    jac[i * n + j] = du[i].g[0];
                }
                ud[j].g = [T::from_f64(0.0)];
            }
            f.iter_mut().zip(du).for_each(|(f, d)| *f = d.v);
        }
        for &(cmt, rate) in self.active.iter().filter(|a| a.0 < n) {
            f[cmt] = f[cmt] + rate;
        }
        std::cell::Ref::map(self.buffers.borrow(), |b| &b.jac[..])
    }

    /// The right-hand side of the pair: `du = f(u)` and `dP = F·P + P·Fᵀ + Q` with `F = ∂f/∂u` at
    /// the mean (Tornøe et al. 2005, *Pharm. Res.* 22:1247). Returns `F`.
    fn pair(&self, z: &[T], t: T, q_diag: &[T], dz: &mut [T]) -> std::cell::Ref<'_, [T]> {
        let n = q_diag.len();
        let jac = self.linearised(&z[..n], t, &mut dz[..n]);
        spread(&jac, z, dz, n);
        for (i, &q) in q_diag.iter().enumerate() {
            dz[at(n, i, i)] = dz[at(n, i, i)] + q;
        }
        jac
    }
}

/// `F·P + P·Fᵀ` of the pair `z`, into the variance of `dz`, and `F·c` of each column `c` it holds
/// beyond the pair.
fn spread<T: VmNum>(jac: &[T], z: &[T], dz: &mut [T], n: usize) {
    let fp = |i: usize, j: usize| {
        let row = (0..n).filter(|k| !structural_zero(jac[i * n + k]));
        row.fold(T::from_f64(0.0), |s, k| s + jac[i * n + k] * z[at(n, k, j)])
    };
    for i in 0..n {
        for j in 0..i {
            dz[at(n, i, j)] = fp(i, j) + fp(j, i);
        }
        dz[at(n, i, i)] = T::from_f64(2.0) * fp(i, i);
    }
    let pair = at(n, n, 0);
    for k in pair..z.len() {
        let (i, column) = ((k - pair) % n, k - (k - pair) % n);
        dz[k] = (0..n).fold(T::from_f64(0.0), |s, l| s + jac[i * n + l] * z[column + l]);
    }
}

type Mat<T> = Vec<T>;

fn zeros<T: VmNum>(n: usize) -> Mat<T> {
    vec![T::from_f64(0.0); n * n]
}

fn pair_of<T: VmNum>(u: &[T], p_mat: &[T]) -> Vec<T> {
    let n = u.len();
    let lower = (0..n).flat_map(|i| (0..=i).map(move |j| p_mat[i * n + j]));
    u.iter().copied().chain(lower).collect()
}

/// An assimilated record as the filter needs it for a later one whose residual is correlated with
/// its own: with `v` its innovation of variance `s`, independent of every earlier one.
struct Innovation<T> {
    /// The record and the state it read.
    j: usize,
    x: T,
    v: T,
    s: T,
    /// `Cov(X, v)`, which the drift moves on as it moves the state.
    state: Vec<T>,
    /// `Cov(y, v_k)` of this record with each earlier innovation.
    earlier: Vec<T>,
}

/// The covariance of the residuals of records `i` and `j` at their predictions.
pub type ResidualCovariance<'a, T> = &'a dyn Fn(usize, T, usize, T) -> T;

/// `P` of a solved pair, whole: a variance the solver leaves below zero, within its tolerance, is
/// zero.
fn variance_of<T: VmNum>(z: &[T], n: usize) -> Mat<T> {
    let entry = |k: usize| {
        let v = z[at(n, k / n, k % n)];
        let below = k % (n + 1) == 0 && v.br_cmp_c(BranchCmp::Lt, 0.0);
        if below {
            T::from_f64(0.0)
        } else {
            v
        }
    };
    (0..n * n).map(entry).collect()
}

/// Kalman update for a scalar observation of compartment `obs_cmt` with innovation `innov`
/// (`y − ŷ`): the mean `u` moves by `K·innov` (#1285).
///
/// Returns `(P_updated, p_obs_cmt)` where `p_obs_cmt` is P[obs_cmt, obs_cmt]
/// *before* the update — the component the caller adds to residual variance.
fn kalman_update<T: VmNum>(
    p_mat: &[T], u: &mut [T], obs_cmt: usize, r_obs: T, innov: T, n: usize,
) -> (Mat<T>, T) {
    let p_cc = p_mat[obs_cmt * n + obs_cmt];
    let s = p_cc + r_obs; // innovation variance
    if s.br_cmp_c(BranchCmp::Le, 0.0) {
        return (p_mat.to_vec(), p_cc);
    }
    let col = (0..n).map(|i| p_mat[i * n + obs_cmt]);
    (condition(p_mat, u, col, |j| p_mat[obs_cmt * n + j], s, innov, n), p_cc)
}

/// The mean `u` and covariance `P` given an innovation `innov` of variance `s` whose covariance
/// with the state is `col` (and `row`): `K = col / s`, `P⁺ = P − K·row`, symmetrised.
fn condition<T: VmNum>(
    p_mat: &[T], u: &mut [T], col: impl Iterator<Item = T>, row: impl Fn(usize) -> T, s: T,
    innov: T, n: usize,
) -> Mat<T> {
    let k: Vec<T> = col.map(|c| c / s).collect();
    for (ui, &ki) in u.iter_mut().zip(&k) {
        *ui = *ui + ki * innov;
    }
    let mut p_new = p_mat.to_vec();
    for i in 0..n {
        for j in 0..n {
            p_new[i * n + j] = p_new[i * n + j] - k[i] * row(j);
        }
    }
    let half = T::from_f64(0.5);
    let mut out = zeros::<T>(n);
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = (p_new[i * n + j] + p_new[j * n + i]) * half;
        }
    }
    out
}

/// [`assimilate`] for a residual correlated with those of the records before it (Bryson and
/// Johansen 1965, who carry the coloured noise as a state; here through the innovations, so that
/// it holds for any residual covariance). The residual `ε` of record `j` given the past has the
/// mean `Σ g_k·v_k/s_k` and the variance `R_jj − Σ g_k²/s_k`, `g_k = Cov(ε, v_k)`, and the
/// covariance `−Σ Cov(X, v_k)·g_k/s_k` with the state.
///
/// `ipred` is the record's mean given the past, the residual's own included, and `p_obs` what the
/// record's variance given the past exceeds the residual variance at `ipred` by: scored as
/// independent rows, the pairs give the records' joint likelihood.
#[allow(clippy::too_many_arguments)]
fn assimilate_correlated<T: VmNum>(
    u: &mut [T], p_mat: &mut Mat<T>, obs_cmt: usize, j: usize, r_of: &dyn Fn(usize, T) -> T, y: T,
    covariance: ResidualCovariance<'_, T>, past: &mut Vec<Innovation<T>>, n: usize,
) -> EkfObsPoint<T> {
    let zero = T::from_f64(0.0);
    // Where the clamp of `h(x) = max(x_c, 0)` holds, the record reads no state.
    let read = !u[obs_cmt].br_cmp_c(BranchCmp::Lt, 0.0);
    let x = if read { u[obs_cmt] } else { zero };
    let mut g: Vec<T> = Vec::with_capacity(past.len());
    for w in past.iter() {
        let direct = covariance(w.j, w.x, j, x);
        g.push(
            g.iter().zip(&w.earlier).zip(&*past).fold(direct, |a, ((&g, &l), k)| a - g * l / k.s),
        );
    }
    let (mut mean, mut own, mut cross) = (x, r_of(j, x), vec![zero; n]);
    for (w, &g) in past.iter().zip(&g) {
        let k = g / w.s;
        mean = mean + k * w.v;
        own = own - k * g;
        cross.iter_mut().zip(&w.state).for_each(|(c, &s)| *c = *c - k * s);
    }
    let mut s = own;
    let mut earlier = g;
    if read {
        s = s + p_mat[obs_cmt * n + obs_cmt] + T::from_f64(2.0) * cross[obs_cmt];
        cross.iter_mut().enumerate().for_each(|(i, c)| *c = *c + p_mat[i * n + obs_cmt]);
        earlier.iter_mut().zip(&*past).for_each(|(e, w)| *e = *e + w.state[obs_cmt]);
    }
    let v = y - mean;
    *p_mat = condition(p_mat, u, cross.iter().copied(), |j| cross[j], s, v, n);
    past.push(Innovation { j, x, v, s, state: cross, earlier });
    EkfObsPoint { ipred: mean, p_obs: s - r_of(j, mean) }
}

/// The pair `[u; P]` over `span` saved at `saveat`, in closed form where the system
/// is linear, else under [`Drift::pair`]. The span's
/// ends are numbers of the filter's type. A recording type records the segment over their
/// values (`PkNum::span_hint`), so an end that moves with the parameters moves the solve at run
/// time; their derivatives are the flow over their jets (`rk4_dual`, exact to every order the
/// recordings carry): the solve starts from the state flowed back by a moving start's jet, and
/// its point at a moving end is flowed on by the end's. On `f64` both are no-ops.
///
/// Each solve has a stiffness detector of its own ([`OdeAutoSwitchState::of_one_solve`]). With
/// `ends_early`, `saveat` stops short of the span's end and so does the solve: its steps are those
/// of the full solve up to the last `saveat` time.
fn integrate_pair<T: VmNum, R: EkfRhs>(
    system: &System<'_, T, R>, active: &[(usize, T)], z: &[T], span: (T, T), anchors: Anchors<T>,
    saveat: &[f64], ends_early: bool,
) -> Vec<crate::ode::solver::SolPointG<T>> {
    if let Some(linear) = &system.linear {
        let (mut from, mut u) = (span.0, z.to_vec());
        let point = |&t: &f64| {
            let to = point_time(t, span.1);
            u = linear.over(to - from, active).of(&u);
            from = to;
            crate::ode::solver::SolPointG { t, u: u.clone() }
        };
        return saveat.iter().map(point).collect();
    }
    let &System { rhs, params, q_diag, opts, .. } = system;
    let drift = Drift::new(rhs, active, anchors, &system.lifted);
    let f = |z: &[T], _: &[T], t: T, dz: &mut [T]| {
        drift.pair(z, t, q_diag, dz);
    };
    // An implicit step's `J` and `f_t` are exact tangents of the pair's right-hand side.
    let lifted_active: Vec<_> = active.iter().map(|&(c, r)| (c, lift(r))).collect();
    let lifted_q: Vec<_> = q_diag.iter().map(|&q| lift(q)).collect();
    let twice = std::cell::OnceCell::new();
    let jf = |z: &[T], _: &[T], t: T, j: &mut [T], ft: &mut [T]| {
        let params =
            twice.get_or_init(|| system.lifted.iter().map(|&x| lift(x)).collect::<Vec<_>>());
        let anchors = (anchors.0, lift(anchors.1));
        let tangent = Drift::new(rhs, &lifted_active, anchors, params);
        let (n, dim) = (q_diag.len(), z.len());
        let (zero, one) = (T::from_f64(0.0), T::from_f64(1.0));
        let mut zd: Vec<_> = z.iter().map(|&x| lift(x)).collect();
        let mut out = zd.clone();
        for k in 0..n {
            zd[k].g = [one];
            tangent.pair(&zd, lift(t), &lifted_q, &mut out);
            (0..dim).for_each(|i| j[i * dim + k] = out[i].g[0]);
            zd[k].g = [zero];
        }
        let jac = tangent.pair(&zd, DualT { v: t, g: [one] }, &lifted_q, &mut out);
        ft.iter_mut().zip(&out).for_each(|(f, o)| *f = o.g[0]);
        // `dP` is linear in `P`: its columns are `F`'s alone.
        let jac: Vec<T> = jac.iter().map(|f| f.v).collect();
        let (mut unit, mut column) = (vec![zero; dim], vec![zero; dim]);
        for k in n..dim {
            unit[k] = one;
            spread(&jac, &unit, &mut column, n);
            (0..dim).for_each(|i| j[i * dim + k] = column[i]);
            unit[k] = zero;
        }
        true
    };
    let jr: &crate::ode::rosenbrock::JacFnG<'_, T> = &jf;
    let _guard = crate::ode::rosenbrock::RhsGuard::register_jac_g::<T>(&f, &jr);
    T::span_hint(span.0, span.1);
    let (t0, t1) = (span.0.span_value(), span.1.span_value());
    // `x` flowed over the value-zero `h` from offset `s0` past `t_v`.
    let flow = |x: &[T], t_v: f64, s0: T, h: T| -> Vec<T> {
        crate::sens::ode_provider::rk4_dual(x, s0, h, &mut |y: &[T], s: T, out: &mut [T]| {
            drift.pair(y, T::from_f64(t_v) + s, q_diag, out);
        })
    };
    let u0 = match jet_part(span.0) {
        Some(d) => flow(z, t0, d, -d),
        None => z.to_vec(),
    };
    let mut auto = OdeAutoSwitchState::of_one_solve(ends_early);
    // Uncertified closure: never the exact path (see `solve_ode`).
    let mut sol = solve_ode_g_with_auto_state(
        &f,
        &u0,
        (t0, t1),
        params,
        saveat,
        &opts.for_integration(),
        &mut auto,
    );
    // Taken by the segment that recorded it; nothing else may.
    let _ = T::take_span();
    if let (Some(d), Some(last)) = (jet_part(span.1), sol.last_mut()) {
        if last.t.to_bits() == t1.to_bits() {
            last.u = flow(&last.u, t1, T::from_f64(0.0), d);
        }
    }
    sol
}

/// A time's derivatives alone (its value zero), when it moves with the inputs of a recording.
fn jet_part<T: VmNum>(t: T) -> Option<T> {
    (T::RECORDS_BRANCHES && !t.is_constant()).then(|| t - t.value_only())
}

/// A solve's saved point's time as a number of the filter's type: the span's (possibly
/// moving) `end` when it is that end, the constant otherwise.
fn point_time<T: VmNum>(t: f64, end: T) -> T {
    // The solver places the solve's last point at the span's end by construction (a recording
    // keeps it as the moving end, `end_save`); no decision is taken on the value.
    // value-read-ok: names the last point, as above
    if t.to_bits() == end.probe_value().to_bits() {
        end
    } else {
        T::from_f64(t)
    }
}

/// Periodic steady state of the EKF's `(mean, covariance)` pair for an `SS=1` record (#1260): the
/// state the filter would hold at the record had the dose been given every `II` since forever, with
/// no observation in between.
///
/// A cycle is *(apply the dose; integrate `II`)* on the ODE path's cycle-local clock (bolus, or an
/// `F`-reshaped active window then a quiet one, `equilibrate_ss_pk_state`), and the steady pair its
/// fixed point ([`ss_pair`]). A recording type records the cycle map once and the search on the
/// values, differentiating the pair implicitly.
///
/// Returns the zero pair for the shapes the ODE run-in also declines: `II ≤ 0` or a compartment
/// outside the state vector.
fn equilibrate_ss_ekf<T: VmNum, R: EkfRhs>(
    system: &System<'_, T, R>, dose: &DoseEvent, f_bio: T, (inf_rate, t_inf): (T, T),
) -> (Vec<T>, Mat<T>) {
    let n = system.q_diag.len();
    let zero = T::from_f64(0.0);
    let cmt_idx = dose.cmt_idx();
    if dose.ii <= 0.0 || cmt_idx >= n {
        return (vec![zero; n], zeros::<T>(n));
    }
    let is_inf = is_real_infusion(dose);
    // Overlapping pulses (`T_inf > II`): `m` earlier ones run through the whole cycle, the
    // newest for `r` (`dosing::ss_overlap_split_g`); `m = 0` otherwise.
    let (m, t_inf) = crate::dosing::ss_overlap_split_g(t_inf, dose.ii);
    let held = [(cmt_idx, inf_rate * T::from_f64(m as f64))];
    let held: &[(usize, T)] = if m > 0 { &held } else { &[] };
    // Every window opens on a clock whose origin is its cycle's pulse — `(0, II)` for a
    // bolus cycle, `(0, T_inf)` then `(0, II − T_inf)` for an infusion — the clock the ODE
    // bolus/infusion run-in integrates on (`equilibrate_ss_pk_state`'s exact solve and its
    // capped train alike), so a right-hand side reading `T` / `TIME` sees the same run-in on
    // both engines. `TAD` is anchored per window — `0` for a window opening at the pulse,
    // `−T_inf` for the quiet window that re-opens its clock after the active one — and `TAFD`
    // is left `NaN` (#1139).
    let inf_active: Vec<(usize, T)> =
        std::iter::once((cmt_idx, inf_rate)).chain(held.iter().copied()).collect();
    let ii = T::from_f64(dose.ii);
    let windows: Vec<(&[(usize, T)], T, T)> = if !is_inf {
        vec![(&[], ii, zero)]
    } else if (ii - t_inf).br_cmp_c(BranchCmp::Gt, 0.0) {
        vec![(&inf_active, t_inf, zero), (held, ii - t_inf, -t_inf)]
    } else {
        vec![(&inf_active, t_inf, zero)]
    };
    // Every cycle runs the same windows, so a linear system's moves over them are read once.
    let flows = system
        .linear
        .as_ref()
        .map(|l| windows.iter().map(|w| l.over(w.1, w.0)).collect::<Vec<_>>());
    // One cycle of the train on the pair: the dose, then its interval.
    let cycle = |z: &[T]| -> Option<Vec<T>> {
        let mut z = z.to_vec();
        if !is_inf {
            z[cmt_idx] = z[cmt_idx] + f_bio * T::from_f64(dose.amt);
        }
        for (k, &(active, t1, tad)) in windows.iter().enumerate() {
            z = match &flows {
                Some(flows) => flows[k].of(&z),
                None => {
                    let (span, anchors) = ((zero, t1), (f64::NAN, tad));
                    // value-read-ok: the span's own end as the solve's last save point (`end_save`)
                    let at = [t1.probe_value()];
                    let sol = integrate_pair(system, active, &z, span, anchors, &at, false);
                    sol.into_iter().last()?.u
                }
            };
        }
        Some(z)
    };
    let (dim, reltol) = (at(n, n, 0), system.opts.reltol);
    // A recording type (#2786) records the steady state as one call: the cycle map once, the
    // search on the values at run time, the derivatives implicit.
    let z = if T::RECORDS_BRANCHES {
        let solve: Box<crate::parser::model_parser::rhs_regcode::kernel_jit::SolveFn> =
            Box::new(move |maps| ss_pair::<f64>(n, reltol, maps[0]));
        match T::ss_fixed_point(dim, &[], &vec![0.0; dim], &[&cycle], solve) {
            Some(r) => r,
            None => unreachable!("a recording type records a fixed-point call"),
        }
    } else {
        ss_pair::<T>(n, reltol, &cycle).map(|(z, _)| z)
    };
    let z = z.unwrap_or_else(|| vec![zero; dim]);
    (z[..n].to_vec(), variance_of(&z, n))
}

/// The steady pair of [`equilibrate_ss_ekf`]: the mean's fixed point first, in which the variance
/// has no part, then from there the pair's, whose variance has an affine cycle ([`settle`]).
/// [`ss_train`] where one of them is not found.
fn ss_pair<T: VmNum>(
    n: usize, reltol: f64, cycle: &dyn Fn(&[T]) -> Option<Vec<T>>,
) -> Option<(Vec<T>, crate::parser::model_parser::rhs_regcode::kernel_jit::Found)> {
    use crate::parser::model_parser::rhs_regcode::kernel_jit::Found;
    let dim = at(n, n, 0);
    let mut z = vec![T::from_f64(0.0); dim];
    let found = [n, dim].iter().try_for_each(|&free| settle(&mut z, free, reltol, cycle));
    match found {
        Some(()) => Some((z, Found::Fixed(0))),
        None => ss_train(dim, cycle),
    }
}

/// Moves the first `free` entries of `z` to where `cycle` keeps them, by Newton's method. Its matrix is
/// measured by increments of `√reltol`, which balance the curvature with the solver's error, and
/// measured again when a step leaves more than half of the gap (own choice); the matrix only steers
/// the search. Under a saturable elimination the gap is convex and falls with the amount, so the
/// steps from zero rise to the fixed point and never pass it. A step that widens the gap gives way
/// to the cycle's own. `None` after [`SS_EQUILIBRATION_CYCLES`] steps.
fn settle<T: VmNum>(
    z: &mut [T], free: usize, reltol: f64, cycle: &dyn Fn(&[T]) -> Option<Vec<T>>,
) -> Option<()> {
    let size = |x: &[T]| x.iter().fold(0.0f64, |a, x| a.max(x.plain().abs()));
    let gap_of = |z: &[T], image: &[T]| -> Vec<T> {
        image[..free].iter().zip(z).map(|(&to, &from)| to - from).collect()
    };
    let mut image = cycle(z)?;
    let mut matrix: Vec<T> = Vec::new();
    let mut tracker = SsStopTracker::default();
    let mut before = f64::INFINITY;
    for step in 0..SS_EQUILIBRATION_CYCLES {
        let gap = gap_of(z, &image);
        let left = size(&gap);
        if left > 0.5 * before || matrix.is_empty() {
            matrix.resize(free * free, T::from_f64(0.0));
            for k in 0..free {
                let scale = [&[z[k], image[k]], &*z, &image[..]].map(size);
                let by = scale.into_iter().find(|&s| s > 0.0).map_or(1.0, |s| s * reltol.sqrt());
                let from = z[k];
                z[k] = from + T::from_f64(by);
                let moved = gap_of(z, &cycle(z)?);
                z[k] = from;
                for (r, (&to, &at)) in moved.iter().zip(&gap).enumerate() {
                    matrix[r * free + k] = (at - to) * T::from_f64(1.0 / by);
                }
            }
        }
        before = left;
        let moves = crate::sens::linsolve::solve_linear_system_g(&matrix, &gap, free)?;
        let train = image;
        z.iter_mut().zip(moves).for_each(|(z, by)| *z = *z + by);
        image = cycle(z)?;
        let widened = !(size(&gap_of(z, &image)) <= left);
        if widened {
            z[..free].copy_from_slice(&train[..free]);
            image = cycle(z)?;
        }
        let values: Vec<f64> = z[..free].iter().map(|z| z.plain()).collect();
        if tracker.should_stop(step, &values) {
            return Some(());
        }
    }
    None
}

/// The pulse train of [`equilibrate_ss_ekf`]: `cycle` applied from the zero pair until the
/// concatenated `(u, P)` stops moving by [`SsStopTracker`]'s criterion (read on the values) or
/// [`SS_EQUILIBRATION_CYCLES`] is spent, with the #867 non-convergence warning on a spent cap.
/// The pair and what it is for a compiled plan's derivatives (`Found`): the fixed point of
/// `cycle`, or the capped train's last iterate.
///
/// Non-recording: run at `f64` by a recording's run-time search (`T::ss_fixed_point`'s
/// `solve`), and at `T` only in `equilibrate_ss_ekf`'s `!T::RECORDS_BRANCHES` arm.
fn ss_train<T: VmNum>(
    dim: usize, cycle: &dyn Fn(&[T]) -> Option<Vec<T>>,
) -> Option<(Vec<T>, crate::parser::model_parser::rhs_regcode::kernel_jit::Found)> {
    use crate::parser::model_parser::rhs_regcode::kernel_jit::Found;
    let mut z = vec![T::from_f64(0.0); dim];
    let mut tracker = SsStopTracker::default();
    let mut converged = false;
    let mut cycles_run = 0;
    let mut pair = vec![0.0f64; dim];
    for m in 0..SS_EQUILIBRATION_CYCLES {
        z = cycle(&z)?;
        cycles_run = m + 1;
        for (x, y) in pair.iter_mut().zip(&z) {
            *x = y.plain();
        }
        if tracker.should_stop(m, &pair) {
            converged = true;
            break;
        }
    }
    let (incr_prev, incr_last, incr_mag) = tracker.recent_increments();
    note_ss_nonconvergence_if_capped(converged, incr_prev, incr_last, incr_mag);
    let found =
        if converged { Found::Fixed(0) } else { Found::Iterated { map: 0, count: cycles_run } };
    Some((z, found))
}

/// An infusion's bioavailable `(rate, window)` (#419) as `T`s, the value
/// [`DoseEvent::bioavailable_infusion`]'s: a duration-defined dose scales its rate by `F`, a
/// rate-defined one its window. `modeled` is a modeled `RATE=-2` dose's `D` (duration-defined)
/// or `RATE=-1` dose's `R` (rate-defined), floored as `resolve_rate` floors it, so the
/// window and rate carry its derivatives; `None` reads the (resolved) dose record.
fn infusion_of<T: VmNum>(dose: &DoseEvent, f_bio: T, modeled: Option<T>) -> (T, T) {
    use crate::types::InfusionDef::{DurationDefined, RateDefined};
    let amt = T::from_f64(dose.amt);
    let (rate, dur) = match (dose.infusion_def, modeled) {
        (DurationDefined, Some(d)) => {
            let d = d.guard_floor(DoseEvent::DURATION_FLOOR);
            (amt / d, d)
        }
        (RateDefined, Some(r)) => {
            let r = r.guard_floor(DoseEvent::RATE_FLOOR);
            (r, amt / r)
        }
        (_, None) => (T::from_f64(dose.rate), T::from_f64(dose.duration)),
    };
    match dose.infusion_def {
        DurationDefined => (f_bio * rate, dur),
        RateDefined => (rate, f_bio * dur),
    }
}

/// One observation point returned by `solve_ekf_g`.
#[derive(Debug, Clone, Copy)]
pub struct EkfObsPoint<T = f64> {
    /// One-step-ahead mean at the observable compartment: the filter's mean given every
    /// earlier assimilated record, *before* assimilating this one (#1285).
    pub ipred: T,
    /// EKF state covariance at the observable compartment (P[obs_cmt, obs_cmt])
    /// *before* assimilating this observation. Add to residual variance for V_total.
    pub p_obs: T,
}

impl<T: VmNum> EkfObsPoint<T> {
    pub fn of(v: f64) -> Self {
        EkfObsPoint { ipred: T::from_f64(v), p_obs: T::from_f64(v) }
    }
}

/// Read record `j` off the mean `u` and, when `y_of` gives it a value, assimilate it: the
/// pre-update pair `(ipred, P[c,c])` is returned, and `u` and `p_mat` are left conditioned on
/// the record (#1285). A record with no value is read only.
///
/// The observation function is `h(x) = max(x_c, 0)`, as `ode_predictions` clamps a negative
/// amount. Where the mean is negative `h` is flat, so its Jacobian is zero: the record's state
/// variance `H·P·Hᵀ` is `0`, its gain is zero, and neither the mean nor `P` moves — the
/// linearisation of the function the record is scored on, rather than the raw state's update
/// against a clamped innovation. A `NaN` mean is **kept** (#1539) and fails the scoring
/// downstream: rewriting it to `0.0` once served a plausible zero for a state the solver never
/// integrated.
fn assimilate<T: VmNum>(
    u: &mut [T], p_mat: &mut Mat<T>, obs_cmt: usize, j: usize, r_of: &dyn Fn(usize, T) -> T,
    y_of: &dyn Fn(usize, T) -> Option<T>, correlated: Option<ResidualCovariance<'_, T>>,
    past: &mut Vec<Innovation<T>>, n: usize,
) -> EkfObsPoint<T> {
    let x = u[obs_cmt];
    if let (Some(c), Some(y)) = (correlated, y_of(j, x)) {
        return assimilate_correlated(u, p_mat, obs_cmt, j, r_of, y, c, past, n);
    }
    if x.br_cmp_c(BranchCmp::Lt, 0.0) {
        return EkfObsPoint { ipred: T::from_f64(0.0), p_obs: T::from_f64(0.0) };
    }
    let p_cc = p_mat[obs_cmt * n + obs_cmt];
    if let Some(y) = y_of(j, x) {
        let (p_new, _) = kalman_update(p_mat, u, obs_cmt, r_of(j, x), y - x, n);
        *p_mat = p_new;
    }
    EkfObsPoint { ipred: x, p_obs: p_cc }
}

/// Propagate mean and covariance through a subject's dose+obs timeline.
///
/// `rhs`, `n_states`, `obs_cmt_idx` mirror `OdeSpec`. `diffusion_var` is the diagonal of Q (length
/// == n_states). `r_of(j, ipred)` is observation `j`'s measurement variance R given the filter's own
/// prediction there, so the Kalman update is correct for proportional and combined error models. The
/// returned `p_obs` values are the pre-update EKF covariance components, not inflated by R.
///
/// `y_of(j, ipred)` is the value observation `j` assimilates, `None` for a record the filter
/// reads but does not condition on (a censored or pseudo-observation row): neither the mean nor
/// the covariance is updated there. Every assimilated record moves the mean by `K·(y − ipred)`
/// and the mean integrates on from the corrected state (#1285); records sharing a time are
/// assimilated one after another, each against the state the previous one left, so the
/// returned pairs factorise the records' joint likelihood.
/// `dose_f_bio` is each dose's bioavailability (`Fn`, #369) and `params` the PK parameters (both of
/// the filter's number type, so derivatives flow through the mean and covariance); the EKF path
/// applies no lagtime. `doses` are resolved (`resolve_subject_doses`); `modeled[k]`, when given, is
/// dose `k`'s modeled `D`/`R` as such a number (`infusion_of`), empty for a caller on `f64`.
///
/// An infusion's window end moves with `F` (rate-defined) or its modeled `D`/`R`: it is a break time
/// of the filter's type, so the intervals' lengths carry its derivatives (the discrete filter is
/// differentiated as computed, with the timeline's order guarded).
///
/// Dose events are handled as in `ode_predictions`: boluses add to state; infusions inject a rate
/// term into the wrapped RHS. Covariance is reset to zero at the initial time and propagated forward;
/// an `SS=1` record replaces mean and covariance with their periodic steady state
/// (`equilibrate_ss_ekf`, #1260).
#[allow(clippy::too_many_arguments)]
pub fn solve_ekf_g<T: VmNum, R: EkfRhs>(
    rhs: &R, n_states: usize, obs_cmt_idx: usize, diffusion_var: &[T], params: &[T],
    dose_f_bio: &[T], modeled: &[Option<T>], initial_state: &[T], doses: &[DoseEvent],
    obs_times: &[f64], r_of: &dyn Fn(usize, T) -> T, y_of: &dyn Fn(usize, T) -> Option<T>,
    opts: OdeSolverOptions,
) -> Vec<EkfObsPoint<T>> {
    solve_ekf_correlated_g(
        rhs,
        n_states,
        obs_cmt_idx,
        diffusion_var,
        params,
        dose_f_bio,
        modeled,
        initial_state,
        doses,
        obs_times,
        r_of,
        None,
        y_of,
        opts,
    )
}

/// [`solve_ekf_g`] where `correlated` gives the covariance of two records' residuals.
#[allow(clippy::too_many_arguments)]
pub fn solve_ekf_correlated_g<T: VmNum, R: EkfRhs>(
    rhs: &R, n_states: usize, obs_cmt_idx: usize, diffusion_var: &[T], params: &[T],
    dose_f_bio: &[T], modeled: &[Option<T>], initial_state: &[T], doses: &[DoseEvent],
    obs_times: &[f64], r_of: &dyn Fn(usize, T) -> T, correlated: Option<ResidualCovariance<'_, T>>,
    y_of: &dyn Fn(usize, T) -> Option<T>, opts: OdeSolverOptions,
) -> Vec<EkfObsPoint<T>> {
    use std::collections::HashMap;
    let tf = T::from_f64;

    let n = n_states;
    let n_obs = obs_times.len();
    let system = System::new(rhs, params, diffusion_var, &opts);

    // Seed the EKF mean from the model's initial compartment amounts
    // (`init(state) = expr`); zeros for models without an init block. The
    // covariance still starts at zero — init sets the deterministic mean only.
    let mut u =
        if initial_state.len() == n { initial_state.to_vec() } else { vec![T::from_f64(0.0); n] };
    let mut p_mat = zeros::<T>(n);
    let mut results = vec![EkfObsPoint::<T>::of(0.0); n_obs];
    let mut past: Vec<Innovation<T>> = Vec::new();

    // The `[odes]` RHS reads TAFD and TAD from two clocks the walk anchors: the first dose
    // time for the whole subject, and the last effective dose time re-anchored per segment
    // (#1131: they were `NaN` once, through a params slice too short to hold them).
    let first_dose = crate::ode::predictions::earliest_dose_time(doses);
    let first_dose = if first_dose.is_finite() { first_dose } else { f64::NAN };
    // Every observation index at a given time, not just the last one: multiple records
    // can share a time (simultaneous PK/PD samples on different compartments), and a
    // `HashMap<u64, usize>` keeps only one of them — the rest would keep the
    // `EkfObsPoint { ipred: 0.0, p_obs: 0.0 }` prefill from above and feed a finite,
    // plausible zero into the likelihood. The boundary-read path below was hardened for
    // exactly this in #1226; the in-segment path was not, and measured on #1263
    // `obs_times = [2.0, 2.0, 8.0]` returned `ipred = 0.0` for the first of the pair
    // (#1263 review). Mirrors `predictions::build_obs_index_map`.
    let mut obs_map: HashMap<u64, Vec<usize>> = HashMap::new();
    for (i, &t) in obs_times.iter().enumerate() {
        obs_map.entry(t.to_bits()).or_default().push(i);
    }

    // Build break times (same logic as ode_predictions).
    //
    // The first break is the subject's own integration start, **not** a literal `0.0`:
    // for a subject whose records begin at `t > 0` a leading `[0, t_first]` segment is
    // pure fiction, and it is not free — the filter runs it, so `p_mat`
    // reaches the first observation carrying `q · t_first` of process noise the ODE path
    // never accumulates (measured 13× on #1263), and an `init(state)` mean decays across
    // it before the twin has started. `doses`/`obs_times` are what this engine is given,
    // so the start is the min over them rather than `subject_integration_start`'s wider
    // event set — the caller (`ode_predictions_ekf_with_diffusion`) passes the subject's
    // full dose and observation lists, and pk-only/reset rows are not honoured here at
    // all (`W_SDE_RESET`).
    let t_first = obs_times
        .iter()
        .chain(doses.iter().map(|d| &d.time))
        .cloned()
        .fold(f64::INFINITY, f64::min);
    // `fold(0.0, max)` matches `ode_predictions` (`:3225`), then clamped up to `t_first`.
    // Without the clamp a subject with **no observations** — `t_last` folds to `0.0`
    // while `t_first` is its first dose — pushes a `0.0` back into `break_times` and
    // restores the very phantom leading segment this seed removes. Nothing is scored for
    // such a subject, so it costs only wasted integration, but it would make the code
    // contradict the comment above.
    let t_last = obs_times.iter().cloned().fold(0.0f64, f64::max).max(if t_first.is_finite() {
        t_first
    } else {
        0.0
    });
    // Each infusion's bioavailable `(rate, window)`, its derivatives with it.
    let inf: Vec<(T, T)> = doses
        .iter()
        .enumerate()
        .map(|(k, d)| {
            if is_real_infusion(d) {
                infusion_of(d, dose_f_bio[k], modeled.get(k).copied().flatten())
            } else {
                (tf(0.0), tf(0.0))
            }
        })
        .collect();
    // `subject_integration_start`'s own dose-free fallback, spelled here because this
    // engine holds slices rather than a `&Subject`.
    let mut break_times: Vec<T> = vec![tf(if t_first.is_finite() { t_first } else { 0.0 })];
    for (k, dose) in doses.iter().enumerate() {
        break_times.push(tf(dose.time));
        if is_real_infusion(dose) {
            // `F`-reshaped window end, matching `active_infusions`' own membership test
            // (`predictions.rs:1520-1531`) and `collect_dose_break_times`. An unscaled
            // `dose.duration` puts the break past the true end, so the admission test
            // `end >= t_end - EPS` fails and the infusion is never admitted in *any*
            // segment — measured on #1263 as `ipred = 0.0` everywhere for `F = 0.5`.
            break_times.push(tf(dose.time) + inf[k].1);
            // Earlier SS pulses still running after the record (`T_inf > II`); no lagtime here.
            let (first, n) = crate::dosing::ss_residual_infusions_g(dose, tf(0.0), inf[k].1);
            // Only the stops the walk reaches (it ends at `t_last`).
            for j in crate::dosing::residual_end_indices_g(dose.time, first, dose.ii, n, t_last) {
                break_times.push(tf(dose.time) + first - tf(j as f64 * dose.ii));
            }
        }
    }
    break_times.push(tf(t_last));
    crate::sens::ode_provider::sort_times(&mut break_times);
    break_times.dedup_by(|a, b| a.br_absdiff_lt(*b, 1e-15));
    // A non-finite break time makes the subject non-finite (#1189) — see
    // `ode::predictions::times_have_non_finite`. `results` is prefilled with the
    // caller's default point, so overwrite it with NaN ipreds rather than returning a
    // finite-looking filter pass built on a timeline that could not be ordered.
    // Finite, as a branch per break (a guard on the verdict, not on each break's value).
    if crate::ode::predictions::abandon_non_finite_timeline(
        break_times.iter().map(|t| if t.br_abs_lt(f64::INFINITY) { 0.0 } else { f64::NAN }),
        None,
    ) {
        // `fill`, not a per-field loop: one spelling of the struct, so a field added to
        // `EkfObsPoint` cannot be left at its default here while the others go NaN.
        results.fill(EkfObsPoint::<T>::of(f64::NAN));
        return results;
    }

    // Apply-once mask (#1186): an infusion end (`dose.time + duration`) is a derived
    // break that can land within `EVENT_MATCH_TOL` of a later dose's own break, and
    // this loop rescans every dose at every break. The EKF path applies no lagtime, so
    // one mask (the arrival) covers it.
    let mut applied = vec![false; doses.len()];

    // Records read *at* the current break (#1226) — sorted once, hoisted, as on the ODE
    // engines.
    let obs_index = crate::ode::predictions::RecordIndex::new(obs_times);
    let mut boundary_obs: Vec<usize> = Vec::new();
    // Assimilate-once mask — the measurement analogue of the `applied` dose mask above.
    //
    // On the ODE engines a band write is an idempotent index assignment, so "the later write
    // wins" is the whole rule. Here it is **not** a write: each match runs a `kalman_update`
    // that mutates `p_mat`, so visiting the same measurement twice assimilates it twice and
    // returns an over-confident `p_obs` plus a distorted covariance for the rest of the
    // subject. Two ways that happens, and the first predates #1226: an observation exactly on
    // an interior break is saved by the segment ending there *and* read at that break as the
    // next `t_start`; and since the band is `1e-12` wide while `break_times` dedups at
    // `1e-15`, two breaks (a #1186 infusion-end / dose collision) can both claim one sample.
    let mut assimilated = vec![false; obs_times.len()];
    for k in 0..(break_times.len() - 1) {
        // The breaks as numbers of the filter's type (a window end moves), and their values
        // for the record reads and the infusions' membership, which the guarded order fixes.
        let (t_start_g, t_end_g) = (break_times[k], break_times[k + 1]);
        // The break values the f64 record reads and `segment_saveat` are built from; every
        // decision they make is recorded below as a verdict on the break itself (a moving
        // break's record band, the doses it names, the records a segment reads, the infusions
        // running across it), so a plan holds across the values that leave those verdicts alone.
        // value-read-ok: each decision is a recorded verdict on the break, as above
        let (t_start, t_end) = (t_start_g.probe_value(), t_end_g.probe_value());
        // `event_on_break` on `T` (#3602): within the band, and no later break at or before the
        // dose, which then fires there. Matched by the band alone, a dose with a break of its
        // own 1e-12 after a record fired at the record's break, and the record read it. Not on
        // the last segment: its end, the final break, is never a `t_start`, so a dose there
        // fires here by the band, and the pre/post split orders the records (nothing follows).
        let last = k + 2 == break_times.len();
        let near_start = |x: f64| {
            t_start_g.br_absdiff_lt(tf(x), crate::ode::predictions::EVENT_MATCH_TOL)
                && (last || tf(x).br_cmp(BranchCmp::Lt, t_end_g))
        };

        // Records read *at* t_start — the whole `EVENT_MATCH_TOL` band, through the same
        // helper as the ODE engines (#1226). A dose matches a break symmetrically within
        // `EVENT_MATCH_TOL`, so a record the reader moved one ULP below a co-timed dose
        // (#614/#1810) can share the band with it. Such a record is read **before** the band's
        // doses are applied, as `band_read_state` does on the ODE walks (#2124): every record
        // earlier than the band's first dose takes the pre-event pair, every other one the
        // post-event pair (#2510). At the subject's first instant the two always share a break,
        // and before this the record read post-dose there (and, before an `SS=1` dose, the
        // stationary covariance).
        if T::RECORDS_BRANCHES && !t_start_g.is_constant() {
            // A moving break: each record's membership of its band is a recorded verdict
            // (`reads_at_break`, in time order as `records_at_break` returns them).
            boundary_obs.clear();
            boundary_obs.extend(obs_index.sorted().iter().filter_map(|&(t, j)| {
                let d = tf(t) - t_start_g;
                (d.br_cmp_c(BranchCmp::Ge, 0.0)
                    && d.br_cmp_c(BranchCmp::Lt, crate::ode::predictions::EVENT_MATCH_TOL))
                .then_some(j)
            }));
        } else {
            obs_index.records_at_break(t_start, &mut boundary_obs);
        }
        // A record whose own break is the next one is read there, after the doses that break
        // now applies (#3602). The filter breaks at its first record, so a record one ULP
        // below a dose owns a break whose band also takes the record at the dose. The last
        // segment's records have no later break to go to.
        if !last {
            boundary_obs.retain(|&j| tf(obs_times[j]).br_cmp(BranchCmp::Lt, t_end_g));
        }
        let first_event = doses
            .iter()
            .enumerate()
            .filter(|&(di, d)| !applied[di] && near_start(d.time))
            .map(|(_, d)| d.time)
            .fold(f64::INFINITY, f64::min);
        for pre_event in [true, false] {
            if !pre_event {
                // Apply bolus doses at t_start (infusions enter via the wrapped RHS).
                for (di, dose) in doses.iter().enumerate() {
                    if applied[di] {
                        continue;
                    }
                    if near_start(dose.time) {
                        applied[di] = true;
                        // An `SS=1` record replaces the pair with the periodic trough (#1260); the
                        // record's own dose then lands on it below (bolus) or through
                        // `active_infusions` (infusion), exactly as on the ODE path.
                        if dose.ss && dose.ii > 0.0 {
                            let (u_ss, p_ss) =
                                equilibrate_ss_ekf(&system, dose, dose_f_bio[di], inf[di]);
                            u.copy_from_slice(&u_ss);
                            p_mat = p_ss;
                            // A state replaced by its steady state knows no earlier record.
                            for w in &mut past {
                                w.state.fill(tf(0.0));
                            }
                        }
                        if !is_real_infusion(dose) {
                            let cmt_idx = dose.cmt_idx();
                            if cmt_idx < n {
                                u[cmt_idx] = u[cmt_idx] + dose_f_bio[di] * T::from_f64(dose.amt);
                            }
                        }
                    }
                }
            }
            // A record in this break's band is assimilated here and nowhere else: the segment
            // ending at this break defers it (below), so it sees the events it follows — a
            // bolus, or an `SS=1` record's steady state (#2510) — before its innovation moves
            // the mean.
            for &obs_idx in &boundary_obs {
                if (obs_times[obs_idx] < first_event) != pre_event || assimilated[obs_idx] {
                    continue;
                }
                assimilated[obs_idx] = true;
                results[obs_idx] = assimilate(
                    &mut u,
                    &mut p_mat,
                    obs_cmt_idx,
                    obs_idx,
                    r_of,
                    y_of,
                    correlated,
                    &mut past,
                    n,
                );
            }
        }

        let saveat = crate::ode::predictions::segment_saveat(obs_times, t_start, t_end);
        // Which records a moving end reads is the verdict of each record's comparison with it.
        for &t in obs_times {
            if !t_start_g.is_constant() {
                let _ = (tf(t) - t_start_g)
                    .br_cmp_c(BranchCmp::Ge, crate::ode::predictions::EVENT_MATCH_TOL);
            }
            if !t_end_g.is_constant() {
                let _ = tf(t).br_cmp(BranchCmp::Le, t_end_g);
                // `segment_saveat` merges a record within `1e-12` of the end into the end's own
                // save point.
                let _ = tf(t).br_absdiff_lt(t_end_g, 1e-12);
            }
        }

        if t_end_g.br_absdiff_lt(t_start_g, 1e-15) {
            continue;
        }

        // Re-anchor TAD for this segment, *before* anything integrates with it. `&[]`, not a
        // zero-filled vector: this path applies no lagtime, and `tad_anchor_for` reads a
        // missing entry as zero lag.
        let anchors =
            (first_dose, tf(crate::ode::predictions::tad_anchor_for(doses, &[], t_start)));

        // Active infusion rates for this segment (shared with the FOCEI ODE
        // path so the F·RATE / span / lag / reset semantics stay in lockstep).
        // The EKF path has no per-dose lagtimes and no system resets. Membership is decided
        // through the branch API on the window `inf[k].1` (carrying `F` and a modeled `D`/`R`,
        // [`infusion_of`]) and the segment's ends, so a window that moves with the parameters
        // is a guarded comparison, not an exact value.
        let active: Vec<(usize, T)> = active_infusion_doses_g(
            &[],
            doses,
            t_start_g,
            t_end_g,
            &[],
            &|k, _| inf[k].1,
            f64::NEG_INFINITY,
            n,
        )
        .into_iter()
        .map(|(k, cmt, pulses)| {
            (cmt, if pulses == 1 { inf[k].0 } else { inf[k].0 * T::from_f64(pulses as f64) })
        })
        .collect();

        // A record in the next break's band is that break's to assimilate (above), after the
        // events there; the final break has no next, so its records are read here. Which
        // records a moving end defers is the verdict of each one's comparison with it.
        let defer_to_next = k + 2 < break_times.len();
        let deferred = |t: f64| {
            defer_to_next
                && if t_end_g.is_constant() {
                    crate::ode::predictions::reads_at_break(t, t_end)
                } else {
                    let d = tf(t) - t_end_g;
                    d.br_cmp_c(BranchCmp::Ge, 0.0)
                        && d.br_cmp_c(BranchCmp::Lt, crate::ode::predictions::EVENT_MATCH_TOL)
                }
        };

        // Move mean and covariance together and assimilate the records they reach. An assimilation
        // moves the mean, so the solve restarts from the corrected state at that record for the rest of the segment (#1285).
        let mut seg_start = t_start_g;
        let mut seg_u = u.clone();
        let mut seg_saveat: &[f64] = &saveat;
        // Whether record `j` is still to be assimilated here.
        let due = |j: usize, assimilated: &[bool]| !assimilated[j] && !deferred(obs_times[j]);
        loop {
            // Nothing past the first point with a record to assimilate is read: the solve
            // restarts there. So it ends there, short of the segment's end.
            let reach = seg_saveat
                .iter()
                .position(|t| {
                    let at = obs_map.get(&t.to_bits()).into_iter().flatten();
                    at.into_iter().any(|&j| due(j, &assimilated))
                })
                .map_or(seg_saveat.len(), |i| i + 1);
            // Beside the pair the transition matrix, by columns, while there are earlier
            // innovations whose covariance with the state it moves.
            let mut z = pair_of(&seg_u, &p_mat);
            if !past.is_empty() {
                z.extend((0..n * n).map(|k| tf(f64::from(k % (n + 1) == 0))));
            }
            let from: Vec<Vec<T>> = past.iter().map(|w| w.state.clone()).collect();
            let sol = integrate_pair(
                &system,
                &active,
                &z,
                (seg_start, t_end_g),
                anchors,
                &seg_saveat[..reach],
                reach < seg_saveat.len(),
            );
            let mut restart = None;
            for (i, pt) in sol.iter().enumerate() {
                let t_pt = point_time(pt.t, t_end_g);
                let mut u_pt = pt.u[..n].to_vec();
                p_mat = variance_of(&pt.u, n);
                let moved = pt.u[at(n, n, 0)..].chunks_exact(n);
                for (w, from) in past.iter_mut().zip(&from) {
                    w.state = vec![tf(0.0); n];
                    for (column, &x) in moved.clone().zip(from) {
                        w.state.iter_mut().zip(column).for_each(|(s, &c)| *s = *s + c * x);
                    }
                }
                // Every record at this point, in record order. Two co-timed records the reader
                // split by one ULP (#614, #1810) are two points of `saveat`, assimilated in turn.
                let mut moved = false;
                for &j in obs_map.get(&pt.t.to_bits()).into_iter().flatten() {
                    if !due(j, &assimilated) {
                        continue;
                    }
                    assimilated[j] = true;
                    results[j] = assimilate(
                        &mut u_pt,
                        &mut p_mat,
                        obs_cmt_idx,
                        j,
                        r_of,
                        y_of,
                        correlated,
                        &mut past,
                        n,
                    );
                    moved = true;
                }
                if i + 1 == seg_saveat.len() {
                    u.copy_from_slice(&u_pt);
                } else if moved {
                    restart = Some((t_pt, u_pt, i + 1));
                    break;
                }
            }
            match restart {
                Some((t_pt, u_pt, next)) => {
                    seg_start = t_pt;
                    seg_u = u_pt;
                    seg_saveat = &seg_saveat[next..];
                }
                None => break,
            }
        }
    }

    results
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::sens::num::PkNum;
    use approx::assert_relative_eq;

    /// A hand-written `f64` right-hand side as an [`EkfRhs`]: the tests' closures are not
    /// generic over a number type, so their tangent is a central finite difference of the
    /// closure (a test oracle; the production path is the program's exact tangent, pinned by
    /// `exact_jacobian_matches_central_fd_on_the_compiled_program`). The anchors land in the
    /// extended-parameter slots the closures read.
    struct FdRhs<'a>(&'a (dyn Fn(&[f64], &[f64], f64, &mut [f64]) + Send + Sync));

    impl EkfRhs for FdRhs<'_> {
        fn eval<U: VmNum>(
            &self, u: &[U], p: &[U], t: U, anchors: Anchors<U>, du: &mut [U], _: &mut [Vec<U>; 2],
        ) {
            let mut ext = vec![f64::NAN; crate::types::EXT_PARAMS_LEN];
            for (e, x) in ext.iter_mut().zip(p).take(crate::types::MAX_PK_PARAMS) {
                *e = x.plain();
            }
            ext[crate::types::MAX_PK_PARAMS] = anchors.0;
            ext[crate::types::MAX_PK_PARAMS + 1] = anchors.1.plain();
            ext[crate::types::TIME_OFFSET_SLOT] = 0.0;
            let (n, t0) = (u.len(), t.plain());
            let u0: Vec<f64> = u.iter().map(|x| x.plain()).collect();
            let mut f0 = vec![0.0; n];
            (self.0)(&u0, &ext, t0, &mut f0);
            let mut jac = vec![0.0; n * n];
            let (mut fp, mut fm) = (vec![0.0; n], vec![0.0; n]);
            for j in 0..n {
                let h = 1e-5 * (1.0 + u0[j].abs());
                let (mut up, mut um) = (u0.clone(), u0.clone());
                up[j] += h;
                um[j] -= h;
                (self.0)(&up, &ext, t0, &mut fp);
                (self.0)(&um, &ext, t0, &mut fm);
                for i in 0..n {
                    jac[i * n + j] = (fp[i] - fm[i]) / (2.0 * h);
                }
            }
            for i in 0..n {
                let mut acc = U::from_f64(f0[i]);
                for j in 0..n {
                    acc = acc + U::from_f64(jac[i * n + j]) * (u[j] - U::from_f64(u0[j]));
                }
                du[i] = acc;
            }
        }
    }

    /// The pre-generic entry point the tests were written against: an `f64` closure, the
    /// dose-attribute map for `F`, and a precomputed per-observation `R`.
    #[allow(clippy::too_many_arguments)]
    fn solve_ekf(
        rhs: &(dyn Fn(&[f64], &[f64], f64, &mut [f64]) + Send + Sync), n_states: usize,
        obs_cmt_idx: usize, diffusion_var: &[f64], pk_params_flat: &[f64],
        dose_attr_map: &crate::types::DoseAttrMap, initial_state: &[f64], doses: &[DoseEvent],
        obs_times: &[f64], r_obs_vec: &[f64], opts: OdeSolverOptions,
    ) -> Vec<EkfObsPoint> {
        let dose_f: Vec<f64> =
            doses.iter().map(|d| dose_attr_map.f_bio(d.cmt_raw(), pk_params_flat)).collect();
        solve_ekf_g::<f64, _>(
            &FdRhs(rhs),
            n_states,
            obs_cmt_idx,
            diffusion_var,
            pk_params_flat,
            &dose_f,
            &[],
            initial_state,
            doses,
            obs_times,
            &|j, _| r_obs_vec.get(j).copied().unwrap_or(1.0),
            &|_, f| Some(f),
            opts,
        )
    }

    /// 1-cpt IV bolus ODE: dA/dt = -ke·A.
    fn one_cpt_rhs(y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]) {
        let cl = p[crate::types::PK_IDX_CL];
        let v = p[crate::types::PK_IDX_V];
        let ke = if v > 0.0 { cl / v } else { 0.0 };
        dy[0] = -ke * y[0];
    }

    /// The same 1-cpt bolus with elimination modulated by a **model-time builtin**, read
    /// out of the extended-parameter slot the compiled `[odes]` RHS uses. `slot` is
    /// `MAX_PK_PARAMS` for TAFD or `MAX_PK_PARAMS + 1` for TAD; `coef` scales the term.
    ///
    /// This mirrors `parser/model_parser.rs`'s injection exactly, including the
    /// `.get(..).filter(is_finite).map_or(NAN, ..)` shape — so a short `params` slice
    /// yields `NaN` here for the same reason it does in production. Writing it any other
    /// way (e.g. indexing, or defaulting to 0.0) would make the fixture unable to
    /// reproduce the defect at all.
    fn time_reading_rhs(
        slot: usize, coef: f64,
    ) -> impl Fn(&[f64], &[f64], f64, &mut [f64]) + Send + Sync {
        move |y: &[f64], p: &[f64], t: f64, dy: &mut [f64]| {
            let cl = p[crate::types::PK_IDX_CL];
            let v = p[crate::types::PK_IDX_V];
            let ke = if v > 0.0 { cl / v } else { 0.0 };
            let builtin = p
                .get(slot)
                .copied()
                .filter(|x| x.is_finite())
                .map_or(f64::NAN, |anchor| t - anchor);
            dy[0] = -ke * y[0] * (1.0 + coef * builtin);
        }
    }

    fn make_pk(cl: f64, v: f64) -> Vec<f64> {
        let mut p = vec![0.0f64; crate::types::MAX_PK_PARAMS];
        p[crate::types::PK_IDX_CL] = cl;
        p[crate::types::PK_IDX_V] = v;
        // Default bioavailability to 1.0 (a raw zero-filled vector would set
        // F = 0, which after issue #122 zeroes every dose and would make
        // dose-driven comparisons vacuously pass). Mirrors PkParams::default().
        p[crate::types::PK_IDX_F] = 1.0;
        p
    }

    fn bolus_dose(amt: f64) -> DoseEvent {
        DoseEvent::new(0.0, amt, 1, 0.0, false, 0.0)
    }

    /// **The mean update against the scalar filter, exactly (#1285).**
    ///
    /// A zero-drift state (`d/dt(x) = 0`, `init(x) = 5`, diffusion `q`) observed with constant
    /// `R`: the Jacobian is zero, so `P ← P + q·Δ` and
    /// the mean is constant between records — every quantity of the filter is a hand recursion,
    /// computed here outside the engine: `ŷ = x`, `S = P + R`, `x ← x + P/S·(y − x)`,
    /// `P ← P·R/S`. This is the localisation form of Chen, Bauer & Li (2026): a parameter
    /// carried as a zero-drift state whose posterior moves with the data. Before #1285 it never
    /// moved (`ipred` stayed 5 at every record). Records sit inside one segment (the in-segment
    /// read, with a restart from each corrected state) and one pair shares a time (assimilated
    /// in turn).
    ///
    /// Measured on macOS arm64: worst relative gap 4.4e-16 over `ipred` and `p_obs`. Bound `1e-12`. Mutation: deleting the mean correction in `kalman_update`
    /// leaves `ipred` at 5 and fails at the second record.
    #[test]
    fn ekf_mean_update_matches_the_scalar_random_walk_filter() {
        let flat = |_: &[f64], _: &[f64], _: f64, dy: &mut [f64]| dy[0] = 0.0;
        let (q, r, x0) = (0.3, 0.04, 5.0);
        let times = [1.0, 2.5, 4.0, 4.0, 7.0, 7.5];
        let ys = [5.2, 6.1, 6.4, 6.0, 4.9, 5.3];
        let opts = OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..OdeSolverOptions::default() };
        let pts = solve_ekf_g::<f64, _>(
            &FdRhs(&flat),
            1,
            0,
            &[q],
            &make_pk(1.0, 1.0),
            &[],
            &[],
            &[x0],
            &[],
            &times,
            &|_, _| r,
            &|j, _| Some(ys[j]),
            opts,
        );
        let (mut x, mut p, mut t0) = (x0, 0.0f64, times[0]);
        let mut worst = 0.0f64;
        for (j, (&t, &y)) in times.iter().zip(&ys).enumerate() {
            p += q * (t - t0);
            let (got, want) = (pts[j], (x, p));
            for (g, w) in [(got.ipred, want.0), (got.p_obs, want.1)] {
                assert!(g.is_finite(), "record {j}: {got:?}");
                let rel = (g - w).abs() / w.abs().max(1e-300);
                worst = worst.max(if w == 0.0 { g.abs() } else { rel }); // nan-ok: `g` asserted finite above, `w` is the closed form
            }
            assert!(
                (got.ipred - want.0).abs() <= 1e-12 * want.0
                    && (got.p_obs - want.1).abs() <= 1e-12 * want.1.max(1e-300),
                "record {j} at t = {t}: filter {got:?}, closed form {want:?}"
            );
            let s = p + r;
            x += p / s * (y - x);
            p = p * r / s;
            t0 = t;
        }
        println!("EKF scalar random walk: worst relative gap {worst:.3e}");
        // Non-vacuity: the data moved the mean.
        assert!(pts.iter().any(|p| (p.ipred - x0).abs() > 1.0), "{pts:?}");
    }

    /// **A clamped record is the flat part of `h(x) = max(x, 0)` (#1285 review).** A zero-drift
    /// state at `1` (the filter starts at the first record, `P = 0`) is pulled below zero by a
    /// record at `−5` with a tight `R`. The records after it predict `0`, and since `h` is flat
    /// there they report `p_obs = 0` and leave the state and `P` alone: the last record is
    /// bit-identical to a run where the clamped records carry no value. Before, the innovation
    /// `y − 0` was applied to the raw negative state and `P` shrank at every clamped record.
    /// Mutation: dropping the early return fails the flat-record and bit-identity assertions.
    #[test]
    fn ekf_clamped_record_neither_moves_the_state_nor_shrinks_p() {
        let flat = |_: &[f64], _: &[f64], _: f64, dy: &mut [f64]| dy[0] = 0.0;
        let (q, r) = (0.3, 0.01);
        let times = [1.0, 2.0, 3.0, 4.0];
        let ys = [1.0, -5.0, 4.0, 4.0];
        let opts = OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..OdeSolverOptions::default() };
        let pts = solve_ekf_g::<f64, _>(
            &FdRhs(&flat),
            1,
            0,
            &[q],
            &make_pk(1.0, 1.0),
            &[],
            &[],
            &[1.0],
            &[],
            &times,
            &|_, _| r,
            &|j, _| Some(ys[j]),
            opts,
        );
        let p1 = q * 1.0;
        let x1 = 1.0 + p1 / (p1 + r) * (ys[1] - 1.0);
        assert!(x1 < 0.0, "premise: the second record drives the state negative ({x1})");
        assert!((pts[1].p_obs - p1).abs() <= 1e-12 * p1, "{pts:?}");
        for p in &pts[2..] {
            assert!(p.ipred == 0.0 && p.p_obs == 0.0, "a clamped record is flat: {pts:?}");
        }
        // The control: the clamped records carry no value, so they cannot move anything.
        let after = solve_ekf_g::<f64, _>(
            &FdRhs(&flat),
            1,
            0,
            &[q],
            &make_pk(1.0, 1.0),
            &[],
            &[],
            &[1.0],
            &[],
            &times,
            &|_, _| r,
            &|j, _| (j <= 1).then_some(ys[j]),
            opts,
        );
        assert_eq!(pts[3].ipred.to_bits(), after[3].ipred.to_bits());
        assert_eq!(pts[3].p_obs.to_bits(), after[3].p_obs.to_bits());
    }

    /// With zero diffusion the EKF must return identical ipred to `ode_predictions`.
    #[test]
    fn ekf_zero_diffusion_matches_ode_predictions() {
        use crate::ode::predictions::{ode_predictions, OdeSpec};
        use crate::types::Subject;

        let doses = vec![bolus_dose(100.0)];
        let obs_times = vec![1.0, 4.0, 8.0, 12.0];
        let pk = make_pk(5.0, 80.0);
        let diffusion_var = vec![0.0]; // zero diffusion

        let r_obs_vec: Vec<f64> = vec![0.01; obs_times.len()];
        let ekf_pts = solve_ekf(
            &one_cpt_rhs,
            1,
            0,
            &diffusion_var,
            &pk,
            &Default::default(),
            &[], // no init block in test: empty seeds zero state
            &doses,
            &obs_times,
            &r_obs_vec,
            OdeSolverOptions::default(),
        );

        let subj = Subject {
            id: "1".into(),
            doses: doses.clone(),
            obs_times: obs_times.clone(),
            observations: vec![0.0; obs_times.len()],
            obs_cmts: vec![1; obs_times.len()],
            cens: vec![0; obs_times.len()],
            ..Default::default()
        };
        let ode_spec = OdeSpec {
            readout: crate::ode::OdeReadout::ObsCmt(0),
            ..crate::types::test_helpers::bare_ode(Box::new(one_cpt_rhs))
        };
        let ode_preds = ode_predictions(&ode_spec, &pk, &[], &[], &subj);

        for (ekf, &ode) in ekf_pts.iter().zip(ode_preds.iter()) {
            assert_relative_eq!(ekf.ipred, ode, epsilon = 1e-4, max_relative = 1e-4);
            assert_relative_eq!(ekf.p_obs, 0.0, epsilon = 1e-10);
        }
    }

    /// #1131: an `[odes]` RHS reading a model-time builtin poisons the EKF, because
    /// `solve_ekf` was handed a bare `PkParams::values` — exactly `MAX_PK_PARAMS` long —
    /// while the RHS reads TAFD/TAD from slots `MAX_PK_PARAMS` and `+1`. `.get()` returned
    /// `None`, so both builtins evaluated to `NaN` for the whole trajectory.
    ///
    /// **Assert `p_obs`, never `ipred`.** The two failed differently and only one of them
    /// can carry this test: `ipred` is clamped by `if v.is_nan() { 0.0 }` in the assimilate
    /// branch, and by the time this was measured at `579d1e96` the sdtab column was already
    /// reporting the correct value-path numbers — so an `ipred` assertion passes both
    /// before and after the fix and cannot fail. `p_obs` has no such clamp, and it is what
    /// feeds the likelihood: the defect surfaced as the `1e20` objective sentinel.
    ///
    /// No SS dose and no lagtime here — the defect needs neither, which is why #1131 is
    /// not the steady-state bug it was filed alongside.
    #[test]
    fn time_reading_rhs_gets_finite_anchors_on_the_ekf_walk() {
        for (name, slot) in
            [("TAFD", crate::types::MAX_PK_PARAMS), ("TAD", crate::types::MAX_PK_PARAMS + 1)]
        {
            // Two doses: under a single dose TAD == TAFD, so a one-dose fixture cannot
            // tell the two slots apart and would agree with an engine that plumbed only
            // one of them.
            let doses = vec![bolus_dose(100.0), DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0)];
            let obs_times = vec![2.0, 4.0, 8.0, 24.0];
            let pk = make_pk(1.0, 20.0);
            let r_obs_vec: Vec<f64> = vec![0.01; obs_times.len()];

            let pts = solve_ekf(
                &time_reading_rhs(slot, 0.05),
                1,
                0,
                &[0.01],
                &pk,
                &Default::default(),
                &[],
                &doses,
                &obs_times,
                &r_obs_vec,
                OdeSolverOptions::default(),
            );

            assert_eq!(pts.len(), obs_times.len(), "{name}: wrong point count");
            for (j, pt) in pts.iter().enumerate() {
                // `is_finite` before anything else: a `NaN` compared with `<` or folded
                // through `f64::max` silently reads as "in range".
                assert!(
                    pt.p_obs.is_finite(),
                    "{name}: p_obs[{j}] = {} — the anchor slot is still absent",
                    pt.p_obs
                );
                assert!(
                    pt.p_obs > 0.0,
                    "{name}: p_obs[{j}] = {} — a non-positive variance would also be \
                     produced by an EKF that never propagated, so assert the positive",
                    pt.p_obs
                );
                assert!(
                    pt.ipred.is_finite() && pt.ipred > 0.0,
                    "{name}: ipred[{j}] = {} — drug is present at every one of these times",
                    pt.ipred
                );
            }
        }
    }

    /// The discriminator for the test above: with the modulation coefficient at zero the
    /// builtin contributes nothing, so the walk must be **bit-identical** to the plain
    /// `one_cpt_rhs`. Before the fix this failed for the opposite reason to the usual one
    /// — `0.0 * NaN` is `NaN`, so merely *mentioning* the builtin destroyed the run.
    #[test]
    fn a_zero_coefficient_model_time_term_is_bit_identical_to_omitting_it() {
        let doses = vec![bolus_dose(100.0), DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0)];
        let obs_times = vec![2.0, 4.0, 8.0, 24.0];
        let pk = make_pk(1.0, 20.0);
        let r_obs_vec: Vec<f64> = vec![0.01; obs_times.len()];
        let run = |rhs: &(dyn Fn(&[f64], &[f64], f64, &mut [f64]) + Send + Sync)| {
            solve_ekf(
                rhs,
                1,
                0,
                &[0.01],
                &pk,
                &Default::default(),
                &[],
                &doses,
                &obs_times,
                &r_obs_vec,
                OdeSolverOptions::default(),
            )
        };
        let plain = run(&one_cpt_rhs);
        for slot in [crate::types::MAX_PK_PARAMS, crate::types::MAX_PK_PARAMS + 1] {
            let zero_coef = run(&time_reading_rhs(slot, 0.0));
            for (j, (a, b)) in zero_coef.iter().zip(plain.iter()).enumerate() {
                assert_eq!(
                    a.ipred.to_bits(),
                    b.ipred.to_bits(),
                    "slot {slot}: ipred[{j}] {} vs {}",
                    a.ipred,
                    b.ipred
                );
                assert_eq!(
                    a.p_obs.to_bits(),
                    b.p_obs.to_bits(),
                    "slot {slot}: p_obs[{j}] {} vs {}",
                    a.p_obs,
                    b.p_obs
                );
            }
        }
    }

    /// The **value** oracle for #1131: with the diffusion variance at zero the EKF's mean walk reduces
    /// to the ordinary ODE integration, so `solve_ekf`'s `ipred` must equal `ode_predictions`' on a TAD-
    /// and a TAFD-reading RHS, the exact models the bare-slice defect destroyed.
    ///
    /// Both engines call `predictions::tad_anchor_for`, so this cannot observe a wrong *anchor rule*
    /// shared by both (that is what `nonmem_anchor/` is for). It observes the defect that was there: the
    /// EKF passing a slice too short for the RHS to read the slot at all. Deleting either the
    /// `seed_ext_params` call or the per-segment anchor write in `solve_ekf` turns the EKF column into the
    /// `0.0` clamp while the ODE column stays correct.
    ///
    /// A third reference independent of both engines keeps them from agreeing on a wrong answer: for
    /// `dA/dt = -ke·A·(1 + c·u)` the exponent integrates in closed form; with `u = TAD` the clock
    /// restarts at each arrival, with `u = TAFD` it does not, so the two slots have *different* closed
    /// forms after the second dose (a fixture plumbing one slot into both would fail).
    #[test]
    fn ekf_matches_the_ode_twin_and_a_closed_form_on_a_model_time_rhs() {
        use crate::ode::predictions::{ode_predictions, OdeSpec};
        use crate::types::Subject;

        let (cl, v) = (1.0f64, 20.0f64);
        let ke = cl / v;
        let c = 0.05f64;
        // Two doses: after a single dose TAD ≡ TAFD, so a one-dose fixture agrees with an
        // engine that plumbed one slot into both.
        let (t2, amt) = (12.0f64, 100.0f64);
        let doses = vec![
            DoseEvent::new(0.0, amt, 1, 0.0, false, 0.0),
            DoseEvent::new(t2, amt, 1, 0.0, false, 0.0),
        ];
        // Samples straddle the second dose, so the post-dose leg — where the two clocks
        // disagree — is actually scored.
        let obs_times = vec![2.0, 8.0, 14.0, 24.0];
        let pk = make_pk(cl, v);
        let opts = OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..OdeSolverOptions::default() };

        // ∫ (1 + c·u) over the leg, with `u` measured from `anchor`.
        let phase = |t_from: f64, t_to: f64, anchor: f64| -> f64 {
            let (a, b) = (t_from - anchor, t_to - anchor);
            (b - a) + c * (b * b - a * a) / 2.0
        };
        // `TAD` restarts at `t2`; `TAFD` keeps running from the first dose.
        let closed_form = |t: f64, restarts: bool| -> f64 {
            if t < t2 {
                amt * (-ke * phase(0.0, t, 0.0)).exp()
            } else {
                let at_t2 = amt * (-ke * phase(0.0, t2, 0.0)).exp();
                let anchor = if restarts { t2 } else { 0.0 };
                (at_t2 + amt) * (-ke * phase(t2, t, anchor)).exp()
            }
        };

        for (name, slot, restarts) in [
            ("TAFD", crate::types::MAX_PK_PARAMS, false),
            ("TAD", crate::types::MAX_PK_PARAMS + 1, true),
        ] {
            let rhs = time_reading_rhs(slot, c);
            let ekf_pts = solve_ekf(
                &rhs,
                1,
                0,
                &[0.0], // zero diffusion: the mean walk reduces to plain integration
                &pk,
                &Default::default(),
                &[],
                &doses,
                &obs_times,
                &vec![0.01; obs_times.len()],
                opts,
            );

            let subj = Subject {
                id: "1".into(),
                doses: doses.clone(),
                obs_times: obs_times.clone(),
                observations: vec![0.0; obs_times.len()],
                obs_cmts: vec![1; obs_times.len()],
                cens: vec![0; obs_times.len()],
                ..Default::default()
            };
            let ode_spec = OdeSpec {
                readout: crate::ode::OdeReadout::ObsCmt(0),
                solver_opts: opts,
                ..crate::types::test_helpers::bare_ode(Box::new(time_reading_rhs(slot, c)))
            };
            let ode_preds = ode_predictions(&ode_spec, &pk, &[], &[], &subj);

            for (j, &t) in obs_times.iter().enumerate() {
                let want = closed_form(t, restarts);
                let (ekf, ode) = (ekf_pts[j].ipred, ode_preds[j]);
                // `is_finite` first: a `NaN` compared with `<` reads as "in range", and the
                // `0.0` clamp in the assimilate branch would otherwise be judged only by
                // the relative check below.
                assert!(
                    ekf.is_finite() && ode.is_finite(),
                    "{name}: non-finite at t={t} — ekf {ekf}, ode {ode}"
                );
                assert!(
                    ekf > 0.0,
                    "{name}: ekf ipred at t={t} is {ekf} — the `is_nan()` clamp reports a \
                     poisoned walk as 0.0, which is exactly the #1131 signature"
                );
                assert_relative_eq!(ekf, ode, epsilon = 1e-6, max_relative = 1e-6);
                assert_relative_eq!(ekf, want, epsilon = 1e-6, max_relative = 1e-6);
            }
        }

        // The straddle: assert the two clocks actually disagree on this fixture, so the
        // loop above cannot quietly become the same assertion twice.
        let (tad_24, tafd_24) = (closed_form(24.0, true), closed_form(24.0, false));
        assert!(
            (tad_24 - tafd_24).abs() / tad_24 > 0.1,
            "TAD and TAFD must differ materially after the second dose \
             ({tad_24:.6} vs {tafd_24:.6}) or this fixture cannot tell the slots apart"
        );
    }

    /// #1226 on the EKF walk: an observation **one ULP after** a dose record is read post-dose, matching
    /// `ode_predictions`. This loop rescans every dose at every break as the ODE engines do and carried
    /// the same `t > t_start + 1e-12 && t <= t_end + 1e-12` segment filter plus an exact-bit `obs_map`
    /// boundary lookup, so the sample was claimed by the *pre*-dose segment. The EKF applies no lagtime,
    /// so one ULP after a dose record is the reachable geometry. Oracle: `ode_predictions` on the same
    /// fixture (anchored on NONMEM in `ode/predictions_tests.rs::lag_arrival_read_1226`) plus the closed
    /// form below. Mutation: reverting either the boundary band read or the segment filter drops `ipred`
    /// at the ULP sample by a whole 100 mg dose.
    #[test]
    fn ekf_reads_an_obs_one_ulp_after_a_dose_post_dose() {
        use crate::ode::predictions::{ode_predictions, OdeSpec};
        use crate::types::Subject;

        // Two doses so the second lands with the compartment non-empty: the pre/post-dose
        // pair is 45.38 vs 145.38 rather than 0 vs 100.
        let dose_time = 8.2f64;
        let obs_1ulp = f64::from_bits(dose_time.to_bits() + 1);
        let sep = obs_1ulp - dose_time;
        assert!(
            sep > 1e-15 && sep < crate::ode::predictions::EVENT_MATCH_TOL,
            "the sample must straddle the 1e-15 dedup and EVENT_MATCH_TOL (sep {sep:.3e})"
        );
        let doses = vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(dose_time, 100.0, 1, 0.0, false, 0.0),
        ];
        let obs_times = vec![obs_1ulp, 9.0];
        let pk = make_pk(1.0, 10.0);
        let opts = OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..OdeSolverOptions::default() };
        let ekf_pts = solve_ekf(
            &one_cpt_rhs,
            1,
            0,
            &[0.0], // zero diffusion, so ipred must equal `ode_predictions`
            &pk,
            &Default::default(),
            &[],
            &doses,
            &obs_times,
            &vec![0.01; obs_times.len()],
            opts,
        );

        // Closed form, independent of either engine: the first dose's residual plus the
        // second, which has already arrived.
        let ke = 0.1f64;
        let pre = 100.0 * (-ke * obs_1ulp).exp();
        let post = pre + 100.0 * (-ke * sep).exp();
        assert!(
            post - pre > 99.0,
            "the pre/post-dose pair must be a whole dose apart ({pre:.4} / {post:.4})"
        );
        assert!(
            ekf_pts[0].ipred.is_finite(),
            "the EKF returned a non-finite ipred at the ULP sample"
        );
        assert!(
            (ekf_pts[0].ipred - post).abs() < 1e-6,
            "EKF reads {:.8} one ULP after the dose — expected the post-dose {post:.8} \
             (pre-dose is {pre:.8})",
            ekf_pts[0].ipred
        );

        let subj = Subject {
            id: "1".into(),
            doses: doses.clone(),
            obs_times: obs_times.clone(),
            observations: vec![0.0; obs_times.len()],
            obs_cmts: vec![1; obs_times.len()],
            cens: vec![0; obs_times.len()],
            ..Default::default()
        };
        let ode_spec = OdeSpec {
            readout: crate::ode::OdeReadout::ObsCmt(0),
            solver_opts: opts,
            ..crate::types::test_helpers::bare_ode(Box::new(one_cpt_rhs))
        };
        let ode_preds = ode_predictions(&ode_spec, &pk, &[], &[], &subj);
        for (i, (ekf, &ode)) in ekf_pts.iter().zip(ode_preds.iter()).enumerate() {
            assert!(
                ekf.ipred.is_finite() && ode.is_finite(),
                "non-finite at obs {i}: ekf {} / ode {ode}",
                ekf.ipred
            );
            assert_relative_eq!(ekf.ipred, ode, epsilon = 1e-6, max_relative = 1e-6);
        }
    }

    /// Issue #122: the EKF dosing path must load the compartment with F·AMT
    /// (NONMEM convention). For this linear system, halving bioavailability
    /// halves every ipred.
    #[test]
    fn ekf_applies_f_bio_to_bolus_dose() {
        let obs_times = vec![1.0, 4.0, 8.0, 12.0];
        let diffusion_var = vec![0.0];
        let r_obs_vec: Vec<f64> = vec![0.01; obs_times.len()];
        let doses = vec![bolus_dose(100.0)];

        let mut pk_full = make_pk(5.0, 80.0);
        pk_full[crate::types::PK_IDX_F] = 1.0;
        let mut pk_half = make_pk(5.0, 80.0);
        pk_half[crate::types::PK_IDX_F] = 0.5;

        let run = |pk: &[f64]| {
            solve_ekf(
                &one_cpt_rhs,
                1,
                0,
                &diffusion_var,
                pk,
                &Default::default(),
                &[],
                &doses,
                &obs_times,
                &r_obs_vec,
                OdeSolverOptions::default(),
            )
        };
        let full = run(&pk_full);
        let half = run(&pk_half);
        for (f, h) in full.iter().zip(half.iter()) {
            assert!(f.ipred > 0.0, "expected positive ipred");
            assert_relative_eq!(h.ipred, 0.5 * f.ipred, epsilon = 1e-9, max_relative = 1e-6);
        }
    }

    /// #369 review #3: the EKF dose loop is a separate dose-application path, so
    /// assert it applies **per-compartment** bioavailability (`Fn`). Uses a
    /// 2-compartment accumulator (`d/dt = 0`) dosed into both compartments with
    /// bare `F = 0.5` overridden by `F2 = 0.25`; the observed amount is then the
    /// bioavailable dose for that compartment. (The EKF path applies no lagtime,
    /// so this checks `F` routing only.)
    #[test]
    fn ekf_applies_per_compartment_bioavailability() {
        fn two_cpt_zero_rhs(_y: &[f64], _p: &[f64], _t: f64, dy: &mut [f64]) {
            dy[0] = 0.0;
            dy[1] = 0.0;
        }
        let mut map = crate::types::DoseAttrMap::default();
        map.insert(crate::types::DoseAttr::F, 2, 9); // F2 -> spare slot 9

        let mut pk = vec![0.0f64; crate::types::MAX_PK_PARAMS];
        pk[crate::types::PK_IDX_F] = 0.5; // bare F (compartment 1)
        pk[9] = 0.25; // F2 (compartment 2)

        let doses = vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(0.0, 100.0, 2, 0.0, false, 0.0),
        ];
        let obs_times = vec![1.0];
        let diffusion_var = vec![0.0, 0.0];
        let r_obs_vec = vec![0.01; obs_times.len()];

        let run = |obs_cmt_idx: usize| -> f64 {
            solve_ekf(
                &two_cpt_zero_rhs,
                2,
                obs_cmt_idx,
                &diffusion_var,
                &pk,
                &map,
                &[],
                &doses,
                &obs_times,
                &r_obs_vec,
                OdeSolverOptions::default(),
            )[0]
            .ipred
        };
        assert!((run(0) - 50.0).abs() < 1e-9, "cmt1 F=0.5: {}", run(0));
        assert!((run(1) - 25.0).abs() < 1e-9, "cmt2 F2=0.25: {}", run(1));
    }

    /// Linear 1D SDE: dX = -ke·X dt + σ_w dW.
    ///
    /// The variance of the conditional distribution satisfies a Riccati ODE:
    ///   dP/dt = -2·ke·P + σ²_w
    /// with P(0) = 0. The analytic solution is:
    ///   P(t) = (σ²_w / (2·ke)) · (1 - exp(-2·ke·t))
    ///
    /// Without any observations (so no Kalman updates), the EKF should
    /// reproduce this. We verify at t = 1, 4, 8, 12 h.
    #[test]
    fn ekf_variance_matches_analytic_linear_sde() {
        let cl = 5.0_f64;
        let v = 100.0_f64;
        let ke = cl / v; // 0.05 h⁻¹
        let sigma2_w = 0.04_f64; // diffusion variance on central

        let doses = vec![bolus_dose(100.0)];
        let obs_times = vec![1.0, 4.0, 8.0, 12.0];
        let pk = make_pk(cl, v);

        // Use a large R so the Kalman update barely contracts P —
        // effectively "no assimilation", so P stays near the free-drift solution.
        let r_large = 1e8_f64;
        let r_obs_vec: Vec<f64> = vec![r_large; obs_times.len()];

        let ekf_pts = solve_ekf(
            &one_cpt_rhs,
            1,
            0,
            &[sigma2_w],
            &pk,
            &Default::default(),
            &[], // no init block in test: empty seeds zero state
            &doses,
            &obs_times,
            &r_obs_vec,
            OdeSolverOptions::default(),
        );

        for (i, &t) in obs_times.iter().enumerate() {
            let p_analytic = (sigma2_w / (2.0 * ke)) * (1.0 - (-2.0 * ke * t).exp());
            // At the solver's default tolerance.
            assert_relative_eq!(ekf_pts[i].p_obs, p_analytic, max_relative = 1e-3);
        }
    }

    /// With positive diffusion, p_obs must be strictly positive at all observation times.
    #[test]
    fn ekf_p_obs_positive_with_diffusion() {
        let doses = vec![bolus_dose(100.0)];
        let obs_times = vec![2.0, 6.0, 12.0];
        let pk = make_pk(5.0, 80.0);

        let r_obs_vec: Vec<f64> = vec![0.05; obs_times.len()];
        let ekf_pts = solve_ekf(
            &one_cpt_rhs,
            1,
            0,
            &[0.1],
            &pk,
            &Default::default(),
            &[], // no init block in test: empty seeds zero state
            &doses,
            &obs_times,
            &r_obs_vec,
            OdeSolverOptions::default(),
        );

        for pt in &ekf_pts {
            assert!(pt.p_obs > 0.0, "expected p_obs > 0 with diffusion, got {}", pt.p_obs);
        }
    }

    /// A measurement landing exactly on a dose break must be assimilated **once**, while its `ipred` is
    /// still the post-dose one.
    ///
    /// Unlike the ODE engines (an idempotent index assignment), the EKF runs a `kalman_update` that
    /// mutates `p_mat`. An observation on an interior break is saved by the segment ending there *and*
    /// read at that break as the next `t_start`, so it was assimilated twice: an over-confident `p_obs`
    /// and a distorted covariance for the rest of the subject. Measured here: `p_obs` at `t = 6` was
    /// **0.0437** against the correct **0.3460** (8×), and at `t = 12` 0.4420 against 0.4514. The defect
    /// **predates #1226** (the old exact-bit lookup matched an observation at `t_start` as the band does),
    /// but the band widens which records can reach it.
    ///
    /// **Oracle: a bolus does not touch `p_mat`.** Nudging the dose 1e-6 h earlier (far outside the match
    /// band, negligible propagation) must leave every `p_obs` unchanged; a double assimilation violates
    /// that by 8× and no reference implementation is needed. The split is asserted both ways: gating the
    /// *whole* boundary read on the mask (not only the `kalman_update`) makes `ipred` read pre-dose
    /// (68.73 instead of 168.73), reintroducing #1226.
    ///
    /// Mutations: drop the `assimilated` guard → `p_obs` at `t = 6` collapses to 0.0437; make the guard
    /// `continue` before writing `ipred` → `ipred` at `t = 6` reads 68.73.
    #[test]
    fn ekf_assimilates_a_measurement_on_a_dose_break_exactly_once() {
        let obs_times = vec![2.0, 6.0, 12.0];
        let pk = make_pk(5.0, 80.0);
        let r = vec![0.05; obs_times.len()];
        let run = |dose_time: f64| {
            solve_ekf(
                &one_cpt_rhs,
                1,
                0,
                &[0.1], // positive diffusion, so p_obs is a live quantity
                &pk,
                &Default::default(),
                &[],
                &[
                    DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
                    DoseEvent::new(dose_time, 100.0, 1, 0.0, false, 0.0),
                ],
                &obs_times,
                &r,
                OdeSolverOptions::default(),
            )
        };
        // A: the dose lands exactly on the t=6 observation. B: 1e-6 h earlier — a separate
        // break, negligible propagation.
        let a = run(6.0);
        let b = run(6.0 - 1e-6);

        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                x.p_obs.is_finite() && y.p_obs.is_finite(),
                "non-finite p_obs at obs {i}: {} / {}",
                x.p_obs,
                y.p_obs
            );
            assert!(
                x.p_obs > 0.0,
                "p_obs must stay positive with diffusion; got {} at obs {i}",
                x.p_obs
            );
            let rel = (x.p_obs - y.p_obs).abs() / y.p_obs;
            assert!(
                rel < 1e-6,
                "p_obs at t={} depends on whether the dose coincides with the sample \
                 ({:.10} vs {:.10}, rel {rel:.3e}) — a bolus does not touch the covariance, \
                 so this is the measurement being assimilated more than once",
                obs_times[i],
                x.p_obs,
                y.p_obs
            );
        }

        // …and the coincident record is still read post-dose: two 100 mg boluses, so the
        // post-dose mean is a whole dose above the pre-dose one.
        let ke = 5.0f64 / 80.0;
        let pre = 100.0 * (-ke * 6.0f64).exp();
        let post = pre + 100.0;
        assert!(
            post - pre > 99.0,
            "the pre/post-dose pair must be a whole dose apart ({pre:.4} / {post:.4})"
        );
        assert!(
            a[1].ipred.is_finite() && (a[1].ipred - post).abs() < 1e-3,
            "the EKF reads {:.6} at a sample on the dose break — expected the post-dose \
             {post:.6} (pre-dose is {pre:.6})",
            a[1].ipred
        );
    }

    // ── #1186 / #1189 on the EKF walk ───────────────────────────────────────
    //
    // This loop rescans `doses` at every break exactly as the ODE prediction engines do,
    // and it pushes an infusion-end break at `dose.time + duration` — a derived time that
    // can land within `EVENT_MATCH_TOL` of a later dose's own break. Its sort was a
    // `partial_cmp(..).unwrap()` too, so a non-finite time panicked here as well.

    /// A colliding infusion end must not make the later bolus land twice, and with zero
    /// diffusion the EKF must still equal `ode_predictions` — which is itself anchored on
    /// NONMEM `break_collision_inf` in `ode/predictions_tests.rs`.
    ///
    /// Mutation: delete `ekf.rs`'s `if applied[di] { continue; }` → the bolus doubles and
    /// the closed-form assert below fires (the `ode_predictions` cross-check would too,
    /// since only one of the two engines is mutated).
    #[test]
    fn ekf_infusion_end_collision_applies_the_bolus_once() {
        use crate::ode::predictions::{ode_predictions, OdeSpec};
        use crate::types::Subject;
        use std::collections::HashMap;

        // The rate whose computed duration `100/rate` lands strictly inside
        // `(1e-15, EVENT_MATCH_TOL)` of 8.2 — searched, then asserted, so the fixture
        // cannot drift out of the band it exists to test.
        let r0 = 100.0 / 8.2;
        let ulp = f64::EPSILON * r0;
        let (rate, dur) = (-200..=200)
            .filter_map(|k| {
                let r = r0 + (k as f64) * ulp;
                let d = 100.0 / r;
                let s = (d - 8.2f64).abs();
                (s > 1e-15 && s < crate::ode::predictions::EVENT_MATCH_TOL).then_some((r, d))
            })
            .next()
            .expect("no rate in the (1e-15, EVENT_MATCH_TOL) band");
        assert!(
            (dur - 8.2f64).abs() > 1e-15
                && (dur - 8.2f64).abs() < crate::ode::predictions::EVENT_MATCH_TOL,
            "the infusion end must straddle the 1e-15 dedup and EVENT_MATCH_TOL"
        );

        let doses = vec![
            DoseEvent::new(0.0, 100.0, 1, rate, false, 0.0),
            DoseEvent::new(8.2, 100.0, 1, 0.0, false, 0.0),
        ];
        let obs_times = vec![8.2001, 12.0, 24.0];
        let pk = make_pk(1.0, 10.0);
        let opts = OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..OdeSolverOptions::default() };
        let got = solve_ekf(
            &one_cpt_rhs,
            1,
            0,
            &[0.0],
            &pk,
            &crate::types::DoseAttrMap::default(),
            &[0.0],
            &doses,
            &obs_times,
            &vec![1.0; obs_times.len()],
            opts,
        );

        // Closed form: the infusion's washout plus exactly one bolus.
        let ke = 0.1_f64;
        for (i, &t) in obs_times.iter().enumerate() {
            let inf = (rate / ke) * (1.0 - (-ke * dur).exp()) * (-ke * (t - dur)).exp();
            let once = inf + 100.0 * (-ke * (t - 8.2)).exp();
            let twice = inf + 200.0 * (-ke * (t - 8.2)).exp();
            assert!(
                (once - twice).abs() > 1.0,
                "the once/twice oracles must differ at t={t} or this cannot fail"
            );
            assert!(got[i].ipred.is_finite(), "EKF non-finite at t={t}");
            assert_relative_eq!(got[i].ipred, once, max_relative = 1e-6);
        }

        // And against the objective engine at zero diffusion, so the two cannot drift.
        let ode = OdeSpec {
            solver_opts: opts,
            dose_attr_map: crate::types::DoseAttrMap::default(),
            ..crate::types::test_helpers::bare_ode(Box::new(one_cpt_rhs))
        };
        let subject = Subject {
            id: "1".into(),
            doses,
            obs_times: obs_times.clone(),
            observations: vec![1.0; obs_times.len()],
            obs_cmts: vec![1; obs_times.len()],
            covariates: HashMap::new(),
            cens: vec![0; obs_times.len()],
            occasions: vec![1; obs_times.len()],
            ..Default::default()
        };
        let want = ode_predictions(&ode, &pk, &[], &[], &subject);
        for (i, &t) in obs_times.iter().enumerate() {
            assert_relative_eq!(got[i].ipred, want[i], max_relative = 1e-8);
            let _ = t;
        }
    }

    // ── #3602: a dose or record with a break of its own inside another break's band ─────

    /// A dose 1e-12 after a record, with a break of its own, fires at its own break, and the
    /// record reads the state before it (#3602). Cells, against the closed form and the dense
    /// `ode_predictions` walk at zero diffusion:
    ///
    /// * **E1** — doses at `0`, `t` and `t + 9e-13`, a record at `t + 5e-13`, t ∈ {6, 20, 1000}.
    ///   Matched by the band alone, the third dose fired at break `t`, before the record read
    ///   (measured before the fix: 254.881 / 213.534 / 200.000 against 154.881 / 113.534 /
    ///   100.000, one whole dose).
    /// * **E2** — the same at spacings `5e-7` / `9e-7`, outside the band (control: green before).
    /// * **ULP pair** — a bolus at `t`, records at `t⁻ = t.next_down()` and `t`, t ∈ {8.2, 1000}.
    ///   The filter breaks at its first record, so `t⁻` owns a break whose band also takes the
    ///   record at `t`. With the dose bounded by the next break alone, that record read pre-dose
    ///   (measured: 0.0 against dense 100.0 at both t).
    /// * **Last segment** — doses at `0`, `t − 5e-13` and `t`, records at `2` and `t`, t ∈ {6,
    ///   1000}. The final break is never a `t_start`, so bounded by it the dose at `t` was lost
    ///   (measured: 154.881 / 100.000 against dense 254.881 / 200.000; #3606 round-1 review).
    ///
    /// Mutations: dropping `near_start`'s `Lt t_end_g` clause reddens E1 (+100) only; dropping
    /// the record bound (`boundary_obs.retain`) reddens the ULP pair only (and
    /// `ekf_split_tie_across_an_ss_dose_conditions_on_the_steady_state`); dropping the `last`
    /// exemption from `near_start` reddens the last-segment cells only.
    #[test]
    fn ekf_dose_with_its_own_break_in_a_record_band_fires_at_its_own_break() {
        // The covariance takes part in the filter's step control, so its steps are not the dense
        // walk's and the two agree to the solver's tolerance (1e-10): 1.8e-12 to 3.2e-12 measured,
        // against 0.39–1.0 for each defect below.
        const EKF_VS_DENSE: f64 = 1e-10;
        use crate::ode::predictions::{ode_predictions, OdeSpec};
        use crate::types::Subject;

        let pk = make_pk(1.0, 10.0);
        let opts = OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..OdeSolverOptions::default() };
        let ode = OdeSpec {
            solver_opts: opts,
            dose_attr_map: crate::types::DoseAttrMap::default(),
            ..crate::types::test_helpers::bare_ode(Box::new(one_cpt_rhs))
        };
        // Amount at `to` from boluses `(time, amt)` given at or before it (k = 0.1).
        let closed = |doses: &[DoseEvent], to: f64| -> f64 {
            doses
                .iter()
                .filter(|d| d.time <= to)
                .map(|d| d.amt * (-0.1 * (to - d.time)).exp())
                .sum()
        };
        let mut bad: Vec<String> = Vec::new();
        let mut gaps: Vec<f64> = Vec::new();
        let mut check = |case: &str, doses: Vec<DoseEvent>, obs: Vec<f64>, asserted: &[usize]| {
            let got = solve_ekf(
                &one_cpt_rhs,
                1,
                0,
                &[0.0],
                &pk,
                &crate::types::DoseAttrMap::default(),
                &[0.0],
                &doses,
                &obs,
                &vec![1.0; obs.len()],
                opts,
            );
            let subject = Subject {
                id: "1".into(),
                doses: doses.clone(),
                obs_times: obs.clone(),
                observations: vec![1.0; obs.len()],
                obs_cmts: vec![1; obs.len()],
                cens: vec![0; obs.len()],
                occasions: vec![1; obs.len()],
                ..Default::default()
            };
            let dense = ode_predictions(&ode, &pk, &[], &[], &subject);
            for &i in asserted {
                let cf = closed(&doses, obs[i]);
                assert!(got[i].ipred.is_finite() && dense[i].is_finite(), "{case}, row {i}");
                assert_relative_eq!(dense[i], cf, max_relative = 1e-8);
                let gap = (got[i].ipred - dense[i]).abs() / dense[i];
                gaps.push(gap);
                if !(gap <= EKF_VS_DENSE) {
                    bad.push(format!(
                        "{case}, row {i} (t = {}): EKF {} vs dense {} (closed form {cf})",
                        obs[i], got[i].ipred, dense[i]
                    ));
                }
            }
        };
        for t in [6.0f64, 20.0, 1000.0] {
            for (cell, rec, dose) in [("E1", 5e-13, 9e-13), ("E2", 5e-7, 9e-7)] {
                // E1's late dose is inside break `t`'s band, E2's is not.
                assert_eq!(
                    dose < crate::ode::predictions::EVENT_MATCH_TOL,
                    cell == "E1",
                    "{cell}: the late dose's place against break t's band"
                );
                let doses = vec![bolus_dose(100.0), DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0)];
                let mut late = doses.clone();
                late.push(DoseEvent::new(t + dose, 100.0, 1, 0.0, false, 0.0));
                // The dose has a break of its own: not deduped onto the record's (1e-15).
                assert!((t + dose) - (t + rec) > 1e-15, "{cell} at t = {t}");
                check(&format!("{cell} at t = {t}"), late, vec![t + rec, t + 2.0], &[0, 1]);
            }
        }
        for t in [8.2f64, 1000.0] {
            let doses = vec![DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0)];
            assert!(t - t.next_down() > 1e-15, "t⁻ must own a break at t = {t}");
            check(&format!("ULP pair at t = {t}"), doses, vec![t.next_down(), t, t + 4.0], &[1, 2]);
        }
        for t in [6.0f64, 1000.0] {
            // The last segment: a dose 5e-13 before the last record's dose, whose break is the
            // final one (never a `t_start`). The dose at `t` fires at the earlier break, by the
            // band (round-1 review #1: bounded by the final break, it was lost, 154.881 vs dense
            // 254.881 at t = 6).
            let doses = [0.0, t - 5e-13, t].map(|d| DoseEvent::new(d, 100.0, 1, 0.0, false, 0.0));
            check(&format!("last segment at t = {t}"), doses.to_vec(), vec![2.0, t], &[0, 1]);
        }
        let worst = gaps.iter().copied().fold(0.0, f64::max); // nan-ok: a NaN gap fails `gap <= EKF_VS_DENSE` above
        eprintln!("EKF vs dense, worst relative gap {worst:e}");
        assert!(bad.is_empty(), "EKF off the dense walk:\n{}", bad.join("\n"));
    }

    /// A non-finite time on this walk's timeline used to panic its `partial_cmp(..).unwrap()` sort; it
    /// must now return non-finite `ipred`s, not a finite filter pass on a timeline that could not be
    /// ordered (what `total_cmp` alone would give).
    ///
    /// **Defence in depth.** The route reaching the other engines (a non-finite *lag*) cannot reach this
    /// one: the EKF applies no lagtime and its only derived break is the infusion end, which
    /// [`is_real_infusion`] refuses to emit when `duration = amt/rate` is non-finite (that dose falls
    /// back to the bolus branch and the timeline stays orderable, measured). So the trigger is a
    /// non-finite *record* time via the hand-built `solve_ekf` entry; the guard exists because this
    /// walk's sort is the same one, not because a fitted dataset gets here.
    ///
    /// Mutation: restore `partial_cmp(..).unwrap()` → panic; delete the `times_have_non_finite` guard →
    /// finite `ipred`s and the assert below fires.
    #[test]
    fn ekf_non_finite_break_is_non_finite_not_a_panic() {
        let doses = vec![
            DoseEvent::new(f64::NAN, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(8.2, 100.0, 1, 0.0, false, 0.0),
        ];
        let obs_times: Vec<f64> = (1..=40).map(|i| i as f64 * 0.5).collect();
        assert!(
            obs_times.len() >= 21,
            "the timeline must exceed the 21-element threshold where sort_by starts \
             detecting a non-total comparator, or this cannot fail"
        );
        let pk = make_pk(1.0, 10.0);
        // Inside a `SolverStatsScope` so the #1234 counter is observable: this walk's
        // recorder is its own site, and no other test in the tree can see it (the fit-level
        // sweep never drives the EKF). Without the scope the call is unchanged.
        let scope = crate::ode::solver::SolverStatsScope::enter();
        let got = solve_ekf(
            &one_cpt_rhs,
            1,
            0,
            &[0.0],
            &pk,
            &crate::types::DoseAttrMap::default(),
            &[0.0],
            &doses,
            &obs_times,
            &vec![1.0; obs_times.len()],
            OdeSolverOptions::default(),
        );
        let stats = scope.collected();
        assert!(
            got.iter().all(|p| !p.ipred.is_finite()),
            "a non-finite timeline must give non-finite EKF ipreds, not a finite pass \
             with the bad dose silently dropped"
        );
        // Mutation: delete `ekf.rs`'s `abandon_non_finite_timeline` record (or route it
        // through the bare predicate again) → this fires naming the EKF walk, and no other
        // test in the tree moves.
        assert_eq!(
            stats.abandoned_non_finite_timeline, 1,
            "the EKF walk must record its abandoned walk too — it has its own guard and its \
             own return, and nothing else drives it: {stats:?}"
        );
        assert_eq!(
            stats.attempted_steps, 0,
            "EKF walk: nothing was integrated, so the step counters must stay zero — that is \
             why the abandoned counter has to exist: {stats:?}"
        );
    }

    /// **NONMEM anchor: a RATE-defined infusion under `F ≠ 1` on the EKF walk.**
    ///
    /// `F` reshapes an infusion's **duration**, not its rate (#419): NONMEM holds the data `RATE` and
    /// delivers `F·AMT` over `F·AMT/RATE`. `ekf.rs` pushed an unscaled `dose.time + dose.duration` as the
    /// window's break, so `active_infusions`' membership test (`predictions.rs:1520-1531`,
    /// `end >= t_end - EPS`) rejected the window in **every** segment and the infusion delivered zero
    /// mass (`ipred = 0.0` at every observation for `F = 0.5`, against `27.86 / 42.08 / 31.18` from
    /// `ode_predictions`, #1263).
    ///
    /// The reference is **NONMEM 7.6.0 PRED**: `nonmem_anchor/oral_central_inf_advan2_f06.ctl` (ADVAN2
    /// TRANS2, `CL=5, V=50, KA=1, F2=0.6, S2=V`, 100 mg at `RATE=25` into `CMT=2`, obs at
    /// `t = 1, 3, 6, 10, 16`), whose values are also pinned in
    /// `tests/oral_central_infusion_nonmem_anchor.rs` for the analytical paths; written here as the
    /// explicit two-state ODE twin so it reaches `solve_ekf`. Non-degenerate on both sides: `t = 1` is
    /// **inside** the window (same as the `F = 1` run) and `t = 3, 6, 10, 16` are **past** the
    /// `F`-shortened end at `2.4 h`, so an implementation ignoring `F` on the window would match the
    /// first point and miss the other four.
    #[test]
    fn ekf_infusion_under_f_matches_nonmem() {
        // `oral_central_inf_advan2_f06.tab`, NONMEM 7.6.0 PRED at FORMAT=,1PE17.10.
        const ADVAN2_F06: [f64; 5] = [
            4.7581290982e-01,
            1.0047315645e+00,
            7.4432344989e-01,
            4.9893492919e-01,
            2.7382129479e-01,
        ];
        let (cl, v, ka, f) = (5.0f64, 50.0f64, 1.0f64, 0.6f64);
        // Two states so this is genuinely the ADVAN2 system; the depot is never dosed
        // (the infusion bypasses it into CMT=2), so `A1 ≡ 0` exactly as under NONMEM.
        let rhs = move |y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
            let k = p[crate::types::PK_IDX_CL] / p[crate::types::PK_IDX_V];
            dy[0] = -ka * y[0];
            dy[1] = ka * y[0] - k * y[1];
        };
        // The dose enters CMT 2, so it takes `F2` (#3620): a bare `F` is compartment 1's.
        let f2_slot = crate::types::PK_IDX_LAGTIME + 1;
        let mut pk = make_pk(cl, v);
        pk[f2_slot] = f;
        let mut map = crate::types::DoseAttrMap::default();
        map.insert(crate::types::DoseAttr::F, 2, f2_slot);
        let obs_times = vec![1.0, 3.0, 6.0, 10.0, 16.0];
        // AMT=100, RATE=25 -> duration 4 h; F=0.6 shortens the window to 2.4 h.
        let doses = vec![DoseEvent::new(0.0, 100.0, 2, 25.0, false, 0.0)];
        let opts = OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..OdeSolverOptions::default() };

        let pts = solve_ekf(
            &rhs,
            2,
            1, // observable is the central compartment
            &[0.0, 0.0],
            &pk,
            &map,
            &[],
            &doses,
            &obs_times,
            &vec![0.01; obs_times.len()],
            opts,
        );

        // Measured realised relative errors against the committed NONMEM digits:
        // 4.84e-13 / 1.10e-11 / 1.79e-13 / 2.36e-11 / 5.24e-11 at t = 1/3/6/10/16, worst
        // 5.24e-11. That worst case is at the reference's own resolution — the `$TABLE`
        // prints 11 significant figures, so ~1e-11 is the floor a comparison against it
        // can reach and a tighter bound would be pinning the last printed digit. 1e-9,
        // i.e. 19× headroom over the realised worst case.
        let mut worst = 0.0f64;
        for (j, &t) in obs_times.iter().enumerate() {
            let got = pts[j].ipred / v;
            let want = ADVAN2_F06[j];
            // `is_finite` before folding: `f64::max` discards `NaN`, so a solve that
            // diverged would otherwise leave `worst` at whatever the good rows produced.
            assert!(got.is_finite(), "non-finite EKF ipred at t={t}: {got}");
            let rel = ((got - want) / want).abs();
            worst = worst.max(rel);
            assert!(rel < 1e-9, "t={t}: EKF {got:.10e} vs NONMEM {want:.10e} (rel {rel:.3e})");
        }
        assert!(worst > 0.0, "a zero worst-case error means the loop never compared anything");
    }

    /// **The TAFD anchor is the first dose time, not a literal zero.**
    ///
    /// Every other fixture in this module doses at `t = 0`, where
    /// `earliest_dose_time(doses)` and `0.0` are the same number — so replacing the seed
    /// with `seed_ext_params(pk_params_flat, 0.0)` left `cargo test --lib` at
    /// **4083 passed, 0 failed** (#1263 review). This fixture's first dose is at `t = 6`,
    /// and its closed form takes the anchor from `t1` rather than hard-coding `0.0`, so
    /// that mutation moves the TAFD arm and the test fails.
    ///
    /// The `TAD` arm is carried alongside deliberately: the two anchors coincide on the
    /// first dosing interval and separate only after the second dose, so a fixture that
    /// scored the first interval alone could not tell them apart either.
    #[test]
    fn ekf_tafd_anchors_at_the_first_dose_not_at_zero() {
        let (cl, v) = (1.0f64, 20.0f64);
        let ke = cl / v;
        let c = 0.05f64;
        // First dose at t = 6, NOT at 0 — the whole point of this fixture.
        let (t1, t2, amt) = (6.0f64, 18.0f64, 100.0f64);
        let doses = vec![
            DoseEvent::new(t1, amt, 1, 0.0, false, 0.0),
            DoseEvent::new(t2, amt, 1, 0.0, false, 0.0),
        ];
        let obs_times = vec![8.0, 14.0, 20.0, 30.0];
        let pk = make_pk(cl, v);
        let opts = OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..OdeSolverOptions::default() };

        // ∫ (1 + c·u) du over the leg, with `u` measured from `anchor`.
        let phase = |t_from: f64, t_to: f64, anchor: f64| -> f64 {
            let (a, b) = (t_from - anchor, t_to - anchor);
            (b - a) + c * (b * b - a * a) / 2.0
        };
        // `TAFD` anchors at `t1` for the whole record; `TAD` re-anchors at `t2`.
        let closed_form = |t: f64, restarts: bool| -> f64 {
            if t < t2 {
                amt * (-ke * phase(t1, t, t1)).exp()
            } else {
                let at_t2 = amt * (-ke * phase(t1, t2, t1)).exp();
                let anchor = if restarts { t2 } else { t1 };
                (at_t2 + amt) * (-ke * phase(t2, t, anchor)).exp()
            }
        };

        let mut worst = 0.0f64;
        for (name, slot, restarts) in [
            ("TAFD", crate::types::MAX_PK_PARAMS, false),
            ("TAD", crate::types::MAX_PK_PARAMS + 1, true),
        ] {
            let rhs = time_reading_rhs(slot, c);
            let pts = solve_ekf(
                &rhs,
                1,
                0,
                &[0.0], // zero diffusion: the mean walk reduces to plain integration
                &pk,
                &Default::default(),
                &[],
                &doses,
                &obs_times,
                &vec![0.01; obs_times.len()],
                opts,
            );
            for (j, &t) in obs_times.iter().enumerate() {
                let got = pts[j].ipred;
                let want = closed_form(t, restarts);
                assert!(got.is_finite(), "{name}: non-finite ipred at t={t}");
                let rel = ((got - want) / want).abs();
                worst = worst.max(rel);
                // Measured worst realised error across both arms: 5.24e-11 (TAD, t=30);
                // the TAFD arm's worst is 4.31e-11. Bounded at 1e-9 — 19× headroom over
                // the realised worst case, and the same order the `reltol = 1e-10`
                // integration above can support.
                assert!(
                    rel < 1e-9,
                    "{name} at t={t}: EKF {got} vs closed form {want} (rel {rel:.3e})"
                );
            }
        }
        assert!(worst > 0.0, "the comparison loop never ran");

        // The straddle: with the anchor mutated to a literal 0.0 the TAFD arm integrates
        // `1 + c·t` instead of `1 + c·(t − 6)`, so the two spellings must actually differ
        // here. Assert that they do, or this fixture silently becomes a tautology.
        let at_last = obs_times[obs_times.len() - 1];
        let with_true_anchor = closed_form(at_last, false);
        let with_zero_anchor = {
            let phase0 = |t_from: f64, t_to: f64| -> f64 {
                let (a, b) = (t_from, t_to);
                (b - a) + c * (b * b - a * a) / 2.0
            };
            let at_t2 = amt * (-ke * phase0(t1, t2)).exp();
            (at_t2 + amt) * (-ke * phase0(t2, at_last)).exp()
        };
        let sep = ((with_true_anchor - with_zero_anchor) / with_true_anchor).abs();
        assert!(
            sep > 0.05,
            "the t1=6 and t1=0 TAFD anchors must give materially different curves for \
             this fixture to pin the anchor at all — separation {sep:.3e}"
        );
    }

    /// **A subject whose records start after `t = 0` gets no phantom leading segment.**
    ///
    /// `break_times` was seeded with a literal `0.0` where the ODE path uses
    /// `subject_integration_start`. For a first event at `t = 24` that left a `[0, 24]`
    /// segment which the filter actually integrated, so `p_mat` arrived at the
    /// first observation carrying `q · 24` of process noise the ODE twin never accumulates
    /// — measured `p_obs = 6.5` against a true `0.5`, i.e. **13×** (#1263 review).
    ///
    /// The oracle is a closed form, not a twin: with `CL = 0` the drift vanishes, the
    /// Jacobian is zero and the Riccati equation is exactly `dP/dt = Q`, so
    /// `P(t) = q · (t − t_start)` with no solver error to absorb a wrong start.
    #[test]
    fn ekf_covariance_starts_at_the_first_record_not_at_zero() {
        let q = 0.25f64;
        let pk = make_pk(0.0, 20.0); // CL = 0 -> ke = 0 -> dP/dt = Q exactly
        let opts = OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..OdeSolverOptions::default() };

        // One variable: the same subject, shifted. Both must give the same `p_obs` at the
        // same elapsed time — a start-dependent answer is the defect.
        let mut seen = Vec::new();
        for shift in [0.0f64, 24.0] {
            let doses = vec![DoseEvent::new(shift, 100.0, 1, 0.0, false, 0.0)];
            let obs_times = vec![shift + 2.0, shift + 6.0];
            let pts = solve_ekf(
                &one_cpt_rhs,
                1,
                0,
                &[q],
                &pk,
                &Default::default(),
                &[],
                &doses,
                &obs_times,
                &vec![0.01; obs_times.len()],
                opts,
            );
            let got = pts[0].p_obs;
            assert!(got.is_finite(), "shift={shift}: non-finite p_obs {got}");
            // Measured error against the closed form: 0.0 exactly at both shifts.
            let want = q * 2.0;
            assert!(
                (got - want).abs() < 1e-12,
                "shift={shift}: p_obs {got} vs closed form q·Δt {want} — a leading \
                 [0, {shift}] segment would give q·(Δt+{shift}) = {}",
                q * (2.0 + shift)
            );
            seen.push(got);
        }
        // The straddle: the two shifts must be a real experiment. `q·2 = 0.5` and
        // `q·26 = 6.5` are far apart, so a start-dependent implementation cannot pass
        // both branches above by accident.
        assert!(
            (q * 26.0 - q * 2.0).abs() > 1.0,
            "the shifted and unshifted expectations must differ for this to be a test"
        );
        // The solver adds its steps to another start, so the two agree to rounding.
        assert_relative_eq!(seen[0], seen[1], max_relative = 1e-13);
    }

    /// Michaelis–Menten elimination, the nonlinear right-hand side #1260 was measured on:
    /// `VMAX = 20`, `KM = 50`, so the Riccati Jacobian `∂f/∂A = −VMAX·KM/(KM+A)²` moves with
    /// the mean's phase and a mean equilibrated wrong reaches `P`.
    fn mm_rhs(y: &[f64], _p: &[f64], _t: f64, dy: &mut [f64]) {
        dy[0] = -20.0 * y[0] / (50.0 + y[0]);
    }

    /// The `SS=1` fixture of #1260: one record at `t = 480`, `II = 12`, observed at 2, 5, 8
    /// and 11 h after it — and the explicit train it stands for, 41 ordinary doses at
    /// `0, 12, …, 480`. `ss` builds the record arm; `train` the oracle; `single` the same
    /// record with `SS=0`, which is what the filter used to compute.
    fn ss_fixture(
        amt: f64, rate: f64,
    ) -> (Vec<DoseEvent>, Vec<DoseEvent>, Vec<DoseEvent>, Vec<f64>) {
        let ss = vec![DoseEvent::new(480.0, amt, 1, rate, true, 12.0)];
        let single = vec![DoseEvent::new(480.0, amt, 1, rate, false, 0.0)];
        let train: Vec<DoseEvent> =
            (0..=40).map(|k| DoseEvent::new(12.0 * k as f64, amt, 1, rate, false, 0.0)).collect();
        (ss, train, single, vec![482.0, 485.0, 488.0, 491.0])
    }

    /// Worst relative error over `ipred` and `p_obs`, with every value asserted finite first
    /// (a `NaN` would fold out of `max`).
    fn worst_rel(a: &[EkfObsPoint], b: &[EkfObsPoint]) -> (f64, f64) {
        let mut w = (0.0f64, 0.0f64);
        for (x, y) in a.iter().zip(b) {
            for v in [x.ipred, x.p_obs, y.ipred, y.p_obs] {
                assert!(v.is_finite(), "non-finite EKF point: {v}");
            }
            w.0 = w.0.max((x.ipred - y.ipred).abs() / y.ipred.abs());
            w.1 = w.1.max((x.p_obs - y.p_obs).abs() / y.p_obs.abs());
        }
        w
    }

    /// **An `SS=1` record on a nonlinear right-hand side is the explicit train** (#1260).
    ///
    /// `solve_ekf` applied the record as a single dose from a zero state with `P = 0`, so
    /// the Jacobian was linearised around a one-dose mean and `P` started accumulating at
    /// the record. Measured before the fix, against the train: `p_obs` 55 % low 2 h after
    /// the record and still 2.2–3.4 % low after the first update (11.80 vs 12.05 at
    /// `t = 485`), the mean 10–15 % low (42.63 vs 47.18); the issue's 120.5-OFV gap on
    /// this model. The ODE path reproduces the train exactly on the same
    /// model (the issue's control), so the train is the oracle here too.
    ///
    /// Regression it catches: the run-in dropped, or `P` seeded at zero after the mean is
    /// equilibrated (the mean alone would pass `ipred` and fail `p_obs`). Non-degeneracy:
    /// the `SS=0` arm is asserted to sit far from the train on *both* quantities, so the
    /// bound below cannot be met by an implementation that ignores the flag.
    #[test]
    fn ekf_ss_record_matches_the_explicit_train_on_a_nonlinear_rhs() {
        let pk = make_pk(1.0, 20.0);
        let (ss, train, single, obs_times) = ss_fixture(100.0, 0.0);
        let run = |doses: &[DoseEvent]| {
            solve_ekf(
                &mm_rhs,
                1,
                0,
                &[5.0],
                &pk,
                &Default::default(),
                &[],
                doses,
                &obs_times,
                &vec![0.01; obs_times.len()],
                OdeSolverOptions::default(),
            )
        };
        let (got, want, was) = (run(&ss), run(&train), run(&single));
        let (e_mean, e_cov) = worst_rel(&got, &want);
        // Measured: 2.7e-14 / 3.2e-12 (the run-in and the train are the same quadrature,
        // and the train has converged to the stop tolerance after 41 cycles).
        assert!(
            e_mean < 1e-9 && e_cov < 1e-9,
            "SS=1 record vs the 41-dose train: worst relative error ipred {e_mean:.3e}, \
             p_obs {e_cov:.3e}"
        );
        // The settled train, mean and variance together, by classical Runge-Kutta outside ferx.
        let (want_mean, want_var) = (80.473_638_738, 17.620_121_022);
        let tight = OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..Default::default() };
        for (opts, tol) in [(OdeSolverOptions::default(), 1e-3), (tight, 1e-8)] {
            let r = &solve_ekf(
                &mm_rhs,
                1,
                0,
                &[5.0],
                &pk,
                &Default::default(),
                &[],
                &ss,
                &obs_times,
                &vec![0.01; obs_times.len()],
                opts,
            )[0];
            let (m, v) = (r.ipred / want_mean - 1.0, r.p_obs / want_var - 1.0);
            println!("against the outside reference: mean {m:.1e}, variance {v:.1e}");
            assert!(m.abs() < tol && v.abs() < tol, "mean {m:e}, variance {v:e}");
        }
        let (d_mean, d_cov) = worst_rel(&was, &want);
        assert!(
            d_mean > 5e-2 && d_cov > 1e-2,
            "the single-dose arm must be far from the train for this to test anything: \
             ipred {d_mean:.3e}, p_obs {d_cov:.3e} (measured 1.5e-1 / 5.5e-1)"
        );
    }

    /// Near saturation, where a cycle hardly contracts and the train of 50 pulses ends far short:
    /// the trough `u` and its variance in closed form. With `f(u) = V·u/(K + u)`, one interval gives
    /// `K·ln(1 + D/u) + D = V·II`, and the variance `f(u)²·(q·∫ᵤᵘ⁺ᴰ f⁻³ + P·f(u + D)⁻²)`.
    #[test]
    fn ekf_ss_near_saturation_is_the_closed_form() {
        let (dose, k, q, ii) = (100.0, 50.0, 5.0, 12.0);
        let opts = OdeSolverOptions { abstol: 1e-11, reltol: 1e-10, ..Default::default() };
        for v in [9.0, 10.0, 20.0, 40.0] {
            let rhs = move |y: &[f64], _: &[f64], _: f64, dy: &mut [f64]| {
                dy[0] = -v * y[0] / (k + y[0]);
            };
            let u = dose / f64::exp_m1((v * ii - dose) / k);
            let f = |u: f64| v * u / (k + u);
            let area = |u: f64| {
                (u + 3.0 * k * u.ln() - 3.0 * k * k / u - k.powi(3) / (2.0 * u * u)) / v.powi(3)
            };
            let kept = (f(u) / f(u + dose)).powi(2);
            let p = q * f(u).powi(2) * (area(u + dose) - area(u)) / (1.0 - kept);
            let record = [DoseEvent::new(0.0, dose, 1, 0.0, true, ii)];
            let r = solve_ekf(
                &rhs,
                1,
                0,
                &[q],
                &make_pk(1.0, 1.0),
                &Default::default(),
                &[],
                &record,
                &[ii],
                &[0.01],
                opts,
            )[0];
            let (mean, variance) = (r.ipred / u - 1.0, r.p_obs / p - 1.0);
            println!("V {v}: mean {mean:.1e}, variance {variance:.1e}");
            assert!(mean.abs() < 1e-6 && variance.abs() < 1e-6, "V {v}: {mean:e}, {variance:e}");
        }
    }

    /// **The seeded covariance is the stationary Riccati value, in closed form.**
    ///
    /// For `dA/dt = −k·A` the Riccati equation is scalar, `dP/dt = −2k·P + q`, whose
    /// stationary value is `q / 2k`. A bolus leaves `P` untouched, so
    /// the periodic trough of `P` *is* `q / 2k` — and once seeded
    /// there it stays there until the first Kalman update, so `p_obs` at the **first**
    /// observation after the record reads `q / 2k` to the run-in's stop tolerance. (Later
    /// observations read the regrowth after the update at `R = 0.01` collapses `P`, and are
    /// not a statement about the seed.) Before #1260 `P` was `0` at the record and read the
    /// one-step approximation of `q·(1 − e^{−2kΔ}) / 2k` — `0.185·q/2k` at `Δ = 2` here.
    ///
    /// The mean is checked at every observation against the closed-form periodic peak
    /// `D·e^{−kΔ} / (1 − e^{−k·II})`, at the solver's default tolerance.
    #[test]
    fn ekf_ss_covariance_seeds_at_the_stationary_riccati_value() {
        let (cl, v, q) = (1.0, 20.0, 0.25);
        let k = cl / v;
        let pk = make_pk(cl, v);
        let (ss, _, single, obs_times) = ss_fixture(100.0, 0.0);
        let run = |doses: &[DoseEvent]| {
            solve_ekf(
                &one_cpt_rhs,
                1,
                0,
                &[q],
                &pk,
                &Default::default(),
                &[],
                doses,
                &obs_times,
                &vec![0.01; obs_times.len()],
                OdeSolverOptions::default(),
            )
        };
        let got = run(&ss);
        let was = run(&single);
        let p_stationary = q / (2.0 * k);
        assert!(got[0].p_obs.is_finite() && was[0].p_obs.is_finite());
        // Measured: 2.5000000000020 against 2.5 (7.8e-13 relative).
        assert_relative_eq!(got[0].p_obs, p_stationary, max_relative = 1e-9);
        // The straddle: from `P = 0` at the record the covariance is nowhere near
        // stationary 2 h later (measured 0.4637, i.e. 0.185 of it).
        assert!(
            was[0].p_obs < 0.25 * p_stationary,
            "single-dose arm p_obs {} must sit well below q/2k = {p_stationary}",
            was[0].p_obs
        );
        for (j, pt) in got.iter().enumerate() {
            let dt = obs_times[j] - 480.0;
            let peak = 100.0 * (-k * dt).exp() / (1.0 - (-k * 12.0).exp());
            assert!(pt.ipred.is_finite());
            // Measured: 200.546448 against 200.545380 (5.3e-6 relative) at Δ = 2 — the
            // RK45 error at the default `reltol = 1e-4`, compounded over the run-in's
            // cycles by the accumulation factor `1/(1 − e^{−k·II})`. The bound is one
            // order above that; a `P`-only fix leaves the mean 55 % off.
            assert_relative_eq!(pt.ipred, peak, max_relative = 5e-5);
        }
    }

    /// A steady state that 50 cycles of the pulse train do not reach: `k = 0.002 /h` keeps 97.6 %
    /// of the mean and 95 % of `P` over a cycle. Two compartments, so that `P` has a
    /// covariance: the noise enters the first, which feeds the second.
    #[test]
    fn ekf_ss_is_reached_however_slow_the_elimination() {
        let k = 0.002;
        fn chain(y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]) {
            let k = p[0] / p[1];
            dy[0] = -k * y[0];
            dy[1] = k * y[0] - 3.0 * k * y[1];
        }
        let opts = OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..Default::default() };
        let q = 0.25;
        let r = &solve_ekf(
            &chain,
            2,
            1,
            &[q, 0.0],
            &make_pk(k * 50.0, 50.0),
            &Default::default(),
            &[],
            &[DoseEvent::new(480.0, 100.0, 1, 0.0, true, 12.0)],
            &[482.0],
            &[0.01],
            opts,
        )[0];
        // `u₁` is the periodic `A e^{−kt}`, `u₂ = A/2 e^{−kt} − B e^{−3kt}` with no jump at the
        // dose; `P₁₁ = q/2k`, `4k P₁₂ = k P₁₁`, `6k P₂₂ = 2k P₁₂`.
        let left = |r: f64| (-r * k * 12.0).exp();
        let a = 100.0 / (1.0 - left(1.0));
        let b = 0.5 * a * (1.0 - left(1.0)) / (1.0 - left(3.0));
        let mean = 0.5 * a * (-k * 2.0).exp() - b * (-3.0 * k * 2.0).exp();
        let var = q / (2.0 * k) / 12.0;
        println!("mean {:.1e}, variance {:.1e}", r.ipred / mean - 1.0, r.p_obs / var - 1.0);
        assert_relative_eq!(r.ipred, mean, max_relative = 1e-7);
        assert_relative_eq!(r.p_obs, var, max_relative = 1e-7);
    }

    /// **An `SS=1` infusion record is the explicit infusion train**, on a right-hand side
    /// that reads `TAD` — the shape TeunP measured at 24.1 % on #1263 (`45.60` vs `36.74`),
    /// where the walk's `TAD` anchor was folded into `[0, II)` as though a pulse train existed
    /// that this engine had never built. Now it builds one before the record: the run-in's active
    /// and quiet windows carry the cycle's own pulse as their `TAD` anchor, and the record's residual
    /// infusion is admitted by `active_infusions` as on the ODE path. `F = 0.5` on top, so
    /// the `F`-reshaped window (`bioavailable_infusion`) is exercised on both arms.
    #[test]
    fn ekf_ss_infusion_matches_the_explicit_train_on_a_tad_reading_rhs() {
        let rhs = time_reading_rhs(crate::types::MAX_PK_PARAMS + 1, 0.05);
        let mut pk = make_pk(1.0, 20.0);
        pk[crate::types::PK_IDX_F] = 0.5;
        // AMT 100 at RATE 20: a 5 h window, well inside II = 12.
        let (ss, train, single, obs_times) = ss_fixture(100.0, 20.0);
        let run = |doses: &[DoseEvent]| {
            solve_ekf(
                &rhs,
                1,
                0,
                &[2.0],
                &pk,
                &Default::default(),
                &[],
                doses,
                &obs_times,
                &vec![0.01; obs_times.len()],
                OdeSolverOptions::default(),
            )
        };
        let (got, want, was) = (run(&ss), run(&train), run(&single));
        let (e_mean, e_cov) = worst_rel(&got, &want);
        // Measured: 7.1e-13 / 9.9e-13.
        assert!(
            e_mean < 1e-9 && e_cov < 1e-9,
            "SS=1 infusion vs the explicit infusion train: worst relative error ipred \
             {e_mean:.3e}, p_obs {e_cov:.3e}"
        );
        let (d_mean, d_cov) = worst_rel(&was, &want);
        assert!(
            d_mean > 1e-1 && d_cov > 1e-1,
            "the single-infusion arm must be far from the train: ipred {d_mean:.3e}, \
             p_obs {d_cov:.3e} (measured 5.2e-1 / 7.6e-1)"
        );
    }

    /// **The run-in integrates on the ODE run-in's cycle-local clock**, so a right-hand side
    /// reading `T` / `TIME` is equilibrated identically by both engines — the objective takes
    /// `IPRED` from the ODE path and `p_obs` from this filter, and they must describe one
    /// history. For `dA/dt = −ke·A·(1 + c·T)` the cycle map on the local clock `(0, II)` is
    /// the constant `M = exp(−ke·(II + c·II²/2))`, so the periodic trough is `D·M/(1 − M)`
    /// in closed form, and the walk after the record at `t = 480` runs on the real clock:
    /// `A(480 + Δ) = (trough + D)·exp(−ke·(Δ + c·((480 + Δ)² − 480²)/2))`. Both engines
    /// are checked against that third reference, not only against each other.
    ///
    /// Regression it catches: a monotone `m·II` clock in the run-in (the first draft of
    /// #1260). Its 50th cycle integrates over `T ∈ (588, 600)`, where elimination is 31×
    /// the local-clock rate, so the trough collapses to ~0 and the seed is the single-dose
    /// state — the `SS=0` arm is asserted far from the closed form so that answer cannot
    /// pass. (A `TAD`-reading RHS cannot see the clock: its anchor moves with it, which is
    /// what `ekf_ss_infusion_matches_the_explicit_train_on_a_tad_reading_rhs` pins.)
    #[test]
    fn ekf_ss_run_in_shares_the_ode_run_in_clock_on_a_time_reading_rhs() {
        use crate::ode::predictions::{ode_predictions, OdeSpec};
        use crate::types::Subject;

        let (cl, v, c, ii, amt) = (1.0f64, 20.0f64, 0.05f64, 12.0f64, 100.0f64);
        let ke = cl / v;
        fn t_reading_rhs(y: &[f64], p: &[f64], t: f64, dy: &mut [f64]) {
            let ke = p[crate::types::PK_IDX_CL] / p[crate::types::PK_IDX_V];
            dy[0] = -ke * y[0] * (1.0 + 0.05 * t);
        }
        let pk = make_pk(cl, v);
        let (ss, _, single, obs_times) = ss_fixture(amt, 0.0);
        let opts = OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..OdeSolverOptions::default() };
        let run = |doses: &[DoseEvent]| {
            solve_ekf(
                &t_reading_rhs,
                1,
                0,
                &[0.0], // zero diffusion: the mean walk is plain integration
                &pk,
                &Default::default(),
                &[],
                doses,
                &obs_times,
                &vec![0.01; obs_times.len()],
                opts,
            )
        };
        let (got, was) = (run(&ss), run(&single));

        let subj = Subject {
            id: "1".into(),
            doses: ss.clone(),
            obs_times: obs_times.clone(),
            observations: vec![0.0; obs_times.len()],
            obs_cmts: vec![1; obs_times.len()],
            cens: vec![0; obs_times.len()],
            ..Default::default()
        };
        let ode_spec = OdeSpec {
            readout: crate::ode::OdeReadout::ObsCmt(0),
            solver_opts: opts,
            ..crate::types::test_helpers::bare_ode(Box::new(t_reading_rhs))
        };
        let ode = ode_predictions(&ode_spec, &pk, &[], &[], &subj);

        let m = (-ke * (ii + c * ii * ii / 2.0)).exp();
        let trough = amt * m / (1.0 - m);
        for (j, &t) in obs_times.iter().enumerate() {
            let d = t - 480.0;
            let want = (trough + amt)
                * (-ke * (d + c * ((480.0 + d).powi(2) - 480.0f64.powi(2)) / 2.0)).exp();
            assert!(got[j].ipred.is_finite() && ode[j].is_finite() && was[j].ipred.is_finite());
            // Measured against the closed form: EKF 8.5e-11 … 1.5e-9, ODE 8.6e-11 … 1.5e-9
            // (15.08059537 at Δ = 2 on all three); the bound is three orders above.
            assert_relative_eq!(got[j].ipred, want, max_relative = 1e-6);
            assert_relative_eq!(ode[j], want, max_relative = 1e-6);
            // The straddle: the single-dose seed is 4.58e-1 off at every sample, and under
            // the monotone-clock mutation the EKF reads 8.16755988 at Δ = 2 — the
            // single-dose arm's 8.16755980 to 8 figures — while the ODE twin stays put.
            assert!(
                (was[j].ipred - want).abs() / want > 0.2,
                "single-dose arm {} must sit far from the periodic closed form {want}",
                was[j].ipred
            );
        }
    }

    /// **An overlapping `SS=1` infusion (`T_inf > II`) is the explicit overlapping train.**
    /// The run-in used to return a zero pair for it (the single-dose answer, as the ODE run-in
    /// did); it now replays the always-running earlier pulse as a held rate, and the walk
    /// carries it past the record (`dosing::ss_residual_infusions_g`).
    ///
    /// Also on a right-hand side that reads `TAD`, observed past `II`: the record's own infusion
    /// ends 20 h after it, so a segment starts there, where an anchor folded into `[0, II)` (#3786)
    /// would put `TAD` at 8.
    #[test]
    fn ekf_overlapping_ss_infusion_is_the_explicit_train() {
        let pk = make_pk(1.0, 20.0);
        // AMT 100 at RATE 5: a 20 h window across II = 12.
        let (ss, train, single, mut obs_times) = ss_fixture(100.0, 5.0);
        obs_times.extend([492.0, 498.0, 510.0]);
        for coef in [0.0, 0.05] {
            let rhs = time_reading_rhs(crate::types::MAX_PK_PARAMS + 1, coef);
            let run = |doses: &[DoseEvent]| {
                solve_ekf(
                    &rhs,
                    1,
                    0,
                    &[1.0],
                    &pk,
                    &Default::default(),
                    &[],
                    doses,
                    &obs_times,
                    &vec![0.01; obs_times.len()],
                    OdeSolverOptions::default(),
                )
            };
            let (got, want, was) = (run(&ss), run(&train), run(&single));
            let (e_mean, e_cov) = worst_rel(&got, &want);
            // Measured on macOS arm64: 4.2e-11 / 3.0e-12, and 1.1e-12 / 3.4e-12 with `TAD`.
            assert!(
                e_mean < 1e-9 && e_cov < 1e-9,
                "overlapping SS=1 infusion vs the explicit train, TAD coefficient {coef}: worst \
                 relative error ipred {e_mean:.3e}, p_obs {e_cov:.3e}"
            );
            let (d_mean, d_cov) = worst_rel(&was, &want);
            assert!(
                d_mean > 1e-1 && d_cov > 1e-1,
                "the single-infusion arm must be far from the train: ipred {d_mean:.3e}, \
                 p_obs {d_cov:.3e}"
            );
        }
    }

    /// **A run-in that spends its cycle budget without converging warns** through the same
    /// #867 sink the ODE run-in uses, so `fit()` surfaces it. `VMAX·II = 60 < AMT = 100`:
    /// more drug arrives per cycle than can ever be eliminated, the trough climbs a
    /// constant step per cycle and no periodic steady state exists.
    #[test]
    fn ekf_ss_run_in_without_a_steady_state_warns() {
        fn saturated_rhs(y: &[f64], _p: &[f64], _t: f64, dy: &mut [f64]) {
            dy[0] = -5.0 * y[0] / (50.0 + y[0]);
        }
        let pk = make_pk(1.0, 20.0);
        let (ss, _, _, obs_times) = ss_fixture(100.0, 0.0);
        let pts = solve_ekf(
            &saturated_rhs,
            1,
            0,
            &[1.0],
            &pk,
            &Default::default(),
            &[],
            &ss,
            &obs_times,
            &vec![0.01; obs_times.len()],
            OdeSolverOptions::default(),
        );
        assert!(pts.iter().all(|p| p.ipred.is_finite() && p.p_obs.is_finite()));
        assert!(
            crate::dosing::last_ss_equilibration_warned(),
            "the EKF run-in must record its own non-convergence"
        );
        let warning = crate::dosing::last_ss_equilibration_warning();
        assert!(
            warning.as_deref().is_some_and(|w| w.contains("Steady-state (SS=1) equilibration")),
            "a model with no periodic steady state must surface the #867 warning from the \
             EKF run-in; got: {warning:?}"
        );
    }

    /// **Records sharing an observation time inside a segment are all filled, and assimilated
    /// in turn.**
    ///
    /// The in-segment read looked the point up in a `HashMap<u64, usize>`, which keeps one
    /// index per time — so for two records at the same instant the loser kept its
    /// `EkfObsPoint { ipred: 0.0, p_obs: 0.0 }` prefill and fed a finite, plausible zero
    /// into the likelihood. Measured: `obs_times = [2.0, 2.0, 8.0]` returned `ipred = 0.0`
    /// for index 0 and `90.4837418037` for index 1 (#1263 review). The boundary-read path
    /// was hardened for this in #1226; this is the same defect one branch over.
    ///
    /// Both halves are asserted: the duplicates are **filled**, and each is **assimilated**
    /// against the state the previous one left (#1285). Two records at one time are two
    /// measurements of the state, conditionally independent given it, so the second's prior is
    /// the first's posterior: that is what makes the pairs the filter returns factorise the
    /// records' joint likelihood. (Before the mean update the pair shared one update, which
    /// scored the second record as though the first had not been seen.)
    #[test]
    fn ekf_duplicate_in_segment_obs_times_are_assimilated_in_turn() {
        let pk = make_pk(1.0, 20.0);
        let opts = OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..OdeSolverOptions::default() };
        let doses = vec![bolus_dose(100.0)];
        // t = 2 is strictly inside the only segment [0, 8], so this exercises the
        // in-segment read rather than the boundary read.
        let dup = solve_ekf(
            &one_cpt_rhs,
            1,
            0,
            &[0.1],
            &pk,
            &Default::default(),
            &[],
            &doses,
            &[2.0, 2.0, 8.0],
            &[0.01; 3],
            opts,
        );
        // The single-record control: what one record at t = 2 gets.
        let single = solve_ekf(
            &one_cpt_rhs,
            1,
            0,
            &[0.1],
            &pk,
            &Default::default(),
            &[],
            &doses,
            &[2.0, 8.0],
            &[0.01; 2],
            opts,
        );

        for (i, p) in dup.iter().enumerate() {
            assert!(p.ipred.is_finite() && p.p_obs.is_finite(), "idx {i}: non-finite point {p:?}");
        }
        assert!(
            dup[0].ipred > 0.0,
            "the first of two records at t=2 kept its 0.0 prefill: {:?}",
            dup[0]
        );
        // The first record is the single-record run's; the helper observes every record at
        // its own prediction (a zero innovation), so the mean does not move between the two.
        assert_eq!(dup[0].p_obs.to_bits(), single[0].p_obs.to_bits());
        assert_eq!(dup[0].ipred.to_bits(), dup[1].ipred.to_bits());
        // The second record's prior is the first's posterior, and it is a different number.
        let (post, _) = kalman_update(&[dup[0].p_obs], &mut [0.0], 0, 0.01, 0.0, 1);
        assert_relative_eq!(dup[1].p_obs, post[0], max_relative = 1e-12);
        assert!(
            (post[0] - dup[0].p_obs).abs() > 1e-9,
            "the update must move p_mat, or the assertion above is vacuous"
        );
        // Two measurements reach the later record: its covariance is below the single run's.
        assert!(
            dup[2].p_obs < single[1].p_obs,
            "p_obs at t=8: {} with the duplicate, {} without",
            dup[2].p_obs,
            single[1].p_obs
        );
    }

    /// **A co-timed pair the reader split one ULP apart is filled, and is the unsplit pair.**
    ///
    /// Two observations at `TIME 4` with an EVID=2 row after the first reach the engine as `[4⁻, 4]`
    /// (#1810). The segment `saveat` deduped at `1e-15`, merging the pair, so the record at `4` was never
    /// saved and kept its `{ ipred: 0.0, p_obs: 0.0 }` prefill (a finite zero in the likelihood). With
    /// both times saved each record is read at its own point and assimilated in turn (#1285), which is
    /// the unsplit `[4, 4]` to rounding: one ULP of drift separates them.
    ///
    /// Bound `1e-12` relative. With the `1e-15` dedup restored, the record at `4` keeps its `0.0`
    /// prefill and the first assertion fails.
    #[test]
    fn ekf_reader_split_tie_is_the_unsplit_pair() {
        let pk = make_pk(1.0, 20.0);
        let opts = OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..OdeSolverOptions::default() };
        let doses = vec![bolus_dose(100.0)];
        let t = 4.0f64;
        assert!(
            t - t.next_down() < 1e-15,
            "the pair must be close enough for the old 1e-15 dedup to merge it"
        );
        let run = |obs: &[f64]| {
            solve_ekf(
                &one_cpt_rhs,
                1,
                0,
                &[0.1],
                &pk,
                &Default::default(),
                &[],
                &doses,
                obs,
                &[0.01; 3],
                opts,
            )
        };
        let split = run(&[t.next_down(), t, 8.0]);
        let unsplit = run(&[t, t, 8.0]);
        let mut worst = 0.0_f64;
        for (i, (s, u)) in split.iter().zip(&unsplit).enumerate() {
            assert!(
                s.ipred > 0.0 && s.p_obs > 0.0 && s.p_obs.is_finite(),
                "split idx {i}: {s:?} (a prefill reads 0.0)"
            );
            assert!(s.ipred.is_finite() && u.ipred.is_finite() && u.p_obs.is_finite());
            assert_relative_eq!(s.ipred, u.ipred, max_relative = 1e-12);
            // To the solver's tolerance: the split pair adds a solve over one ULP. Measured 1e-11.
            assert_relative_eq!(s.p_obs, u.p_obs, max_relative = 1e-10);
            worst = worst // nan-ok: both runs' rows asserted finite above
                .max((s.ipred - u.ipred).abs() / u.ipred)
                .max((s.p_obs - u.p_obs).abs() / u.p_obs);
        }
        println!("EKF reader-split tie: worst relative difference {worst:.3e}");
    }

    /// **An obs / dose / obs tie the reader split is assimilated in turn, across the dose.**
    ///
    /// Obs, bolus, obs at `TIME 4` reach the engine as `[4⁻, 4]` (#614), with a break at `4` between the
    /// pair. The `4⁻` record reads the state before the dose and the `4` record the state after; the
    /// second's prior is the first's posterior (#1285), with the bolus in between, which leaves the
    /// covariance alone. Before #2010's one-ULP-up lookup the `4⁻` record was assimilated against the
    /// in-segment point, then the boundary assimilated it again.
    #[test]
    fn ekf_reader_split_tie_across_a_dose_is_assimilated_in_turn() {
        let pk = make_pk(1.0, 20.0);
        let opts = OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..OdeSolverOptions::default() };
        let t = 4.0f64;
        let dosed = vec![bolus_dose(100.0), DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0)];
        let run_dosed = |obs: &[f64]| {
            solve_ekf(
                &one_cpt_rhs,
                1,
                0,
                &[0.1],
                &pk,
                &Default::default(),
                &[],
                &dosed,
                obs,
                &[0.01; 3],
                opts,
            )
        };
        let split = run_dosed(&[t.next_down(), t, 8.0]);
        let unsplit = run_dosed(&[t, t, 8.0]);
        for (i, s) in split.iter().enumerate() {
            assert!(
                s.ipred > 0.0 && s.p_obs > 0.0 && s.p_obs.is_finite(),
                "dosed split idx {i}: {s:?} (a prefill reads 0.0)"
            );
        }
        // The means straddle the dose: `4⁻` is pre-dose, `4` post-dose (`ipred` is the
        // amount here, so the step is the dose itself), and the post-dose one is the
        // unsplit run's.
        assert_relative_eq!(split[1].ipred - split[0].ipred, 100.0, max_relative = 1e-12);
        assert_relative_eq!(split[1].ipred, unsplit[1].ipred, max_relative = 1e-12);
        // The pair in turn: the post-dose record's prior is the pre-dose one's posterior (a
        // bolus does not touch the covariance), as for the unsplit pair, and the next
        // observation sees the covariance both updates leave.
        let (post, _) = kalman_update(&[split[0].p_obs], &mut [0.0], 0, 0.01, 0.0, 1);
        assert_relative_eq!(split[1].p_obs, post[0], max_relative = 1e-12);
        assert_relative_eq!(split[0].p_obs, unsplit[0].p_obs, max_relative = 1e-12);
        assert_relative_eq!(split[1].p_obs, unsplit[1].p_obs, max_relative = 1e-12);
        assert_relative_eq!(split[2].p_obs, unsplit[2].p_obs, max_relative = 1e-12);
    }

    /// #2510: an observation the reader moved one ULP below a co-timed dose (`SS=1` or not)
    /// reads the carried pre-dose mean *and covariance*. An SS record replaces the pair with
    /// the periodic trough, so a walk that applied it before reading the `t⁻` record would hand
    /// that record the stationary covariance. The reference is the same subject without the
    /// dose (nothing acts before it), and the control is the record at `t + 4`, which must see
    /// it.
    ///
    /// Measured before the fix: at `t = 0` the record read post-dose (`ipred` 100 for the
    /// bolus, 221.64 for the SS dose, against 0), because a dose matches a break symmetrically
    /// within `EVENT_MATCH_TOL` and the first break is the record's own. `t = 4` and `8.2`
    /// already read pre-dose and are controls. Mutation: reading the band after the doses
    /// (`pre_event` arm removed) fails the `t = 0` cases.
    #[test]
    fn ekf_observation_one_ulp_before_an_ss_dose_reads_the_carried_pair() {
        let pk = make_pk(1.0, 20.0);
        let opts = OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..OdeSolverOptions::default() };
        let run = |doses: &[DoseEvent], obs: &[f64]| {
            solve_ekf(
                &one_cpt_rhs,
                1,
                0,
                &[0.1],
                &pk,
                &Default::default(),
                &[],
                doses,
                obs,
                &[0.01; 2],
                opts,
            )
        };
        // `0`: the first instant, where the record is the integration start, so the record and
        // the dose share the first break. `4` and `8.2`: a later dose with residual drug, at two
        // ULP sizes. The EKF breaks on doses and infusion ends, not on observations, so there
        // the record is a save point of the segment ending at the dose's break.
        for (t, ss) in [0.0f64, 4.0, 8.2].into_iter().flat_map(|t| [(t, true), (t, false)]) {
            let history: Vec<DoseEvent> = if t > 0.0 { vec![bolus_dose(100.0)] } else { vec![] };
            let mut doses = history.clone();
            doses.push(DoseEvent::new(t, 100.0, 1, 0.0, ss, 12.0));
            let obs = [t.next_down(), t + 4.0];
            let with_ss = run(&doses, &obs);
            let without = run(&history, &obs);
            for p in &with_ss {
                // `p_obs ≥ 0`, not `> 0`: before the first instant no diffusion has acted, so
                // the carried covariance at `0⁻` is genuinely zero.
                assert!(
                    p.ipred.is_finite() && p.p_obs.is_finite() && p.p_obs >= 0.0,
                    "t = {t}, ss = {ss}: {p:?}"
                );
            }
            assert!(
                (with_ss[0].ipred - without[0].ipred).abs() <= 1e-12 * without[0].ipred.max(1.0),
                "t = {t}, ss = {ss}: ipred {} before the dose, want carried {}",
                with_ss[0].ipred,
                without[0].ipred
            );
            assert_relative_eq!(with_ss[0].p_obs, without[0].p_obs, max_relative = 1e-12);
            // Control: the SS dose reaches the later record.
            assert!(
                with_ss[1].ipred > without[1].ipred + 50.0,
                "t = {t}, ss = {ss}: the dose must reach t + 4: {} vs {}",
                with_ss[1].ipred,
                without[1].ipred
            );
        }
    }

    /// #2510 (review): a record read after an `SS=1` dose at its own break takes the steady
    /// state's covariance. The segment ending at `t` saves the records there and marks them
    /// assimilated against the carried covariance. The SS record then **replaces** `p_mat`
    /// with the periodic one, so a post-dose record must be assimilated afresh against it, and
    /// every later record conditions on that update. Before the fix only its mean was
    /// rewritten, so its `p_obs` and the covariance the next record saw were pre-dose. This
    /// held for a plain dose-then-observation tie (`unsplit`) before #2510. It also holds for
    /// an `obs / SS dose / obs` tie the reader now splits into `[t⁻, t]` (`split`). A bolus does
    /// not touch `p_mat`, which is why the non-SS pair keeps its single update
    /// (`ekf_reader_split_tie_across_a_dose_is_assimilated_in_turn`).
    ///
    /// The control is the same SS dose as the subject's **first** event. The SS record resets
    /// the system, so the history before it cannot reach a later read. With no segment ending
    /// at `t`, the boundary read is the record's only read. Bolus and a 2-h infusion, at `4`
    /// and `8.2`, over two histories:
    ///
    /// * a bolus at `0`, where the SS dose's own time is the break that applies it;
    /// * an infusion ending exactly at `t⁻`. That puts a break one ULP below the SS dose,
    ///   which matches it within `EVENT_MATCH_TOL`, so the dose is applied at a break that is
    ///   not its own time. A reset flag keyed on `dose.time == t_start` fails this history only.
    ///
    /// Each also has a duplicate post-dose record (`[t⁻, t, t, t + 4]`). The first copy reads
    /// the steady state, the second the state the first's update leaves (#1285).
    ///
    /// Measured before the fix: post-dose `p_obs` 0.3366 against the steady state's 1.0000.
    /// Mutation: dropping the re-assimilation fails the first case.
    #[test]
    fn ekf_split_tie_across_an_ss_dose_conditions_on_the_steady_state() {
        let pk = make_pk(1.0, 20.0);
        let opts = OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..OdeSolverOptions::default() };
        let run = |doses: &[DoseEvent], obs: &[f64]| {
            solve_ekf(
                &one_cpt_rhs,
                1,
                0,
                &[0.1],
                &pk,
                &Default::default(),
                &[],
                doses,
                obs,
                &vec![0.01; obs.len()],
                opts,
            )
        };
        for t in [4.0f64, 8.2] {
            // Rate 1, so the duration is the amount exactly and the end lands on `t⁻`.
            let ends_at_t_minus = DoseEvent::new(0.0, t.next_down(), 1, 1.0, false, 0.0);
            assert_eq!(
                ends_at_t_minus.time + ends_at_t_minus.duration,
                t.next_down(),
                "the infusion must end exactly one ULP below the SS dose"
            );
            for (history, prior) in [("bolus", bolus_dose(100.0)), ("infusion", ends_at_t_minus)] {
                for rate in [0.0, 50.0] {
                    let case = format!("t = {t}, {history} history, SS rate = {rate}");
                    let doses = [prior.clone(), DoseEvent::new(t, 100.0, 1, rate, true, 12.0)];
                    let split = run(&doses, &[t.next_down(), t, t + 4.0]);
                    let unsplit = run(&doses, &[t, t + 4.0]);
                    let dup = run(&doses, &[t.next_down(), t, t, t + 4.0]);
                    // The SS record resets the system, so the history before it cannot reach
                    // a later read, and a subject whose first event is the SS dose has no
                    // segment ending at `t` to read the record early: the boundary read is its
                    // only one. One control per observation vector.
                    //
                    // Open (#2567 review): under an SS **infusion**, the covariance at `t + 4`
                    // depends on whether the dose is applied at a break on its own time or at
                    // one a ULP below it (`t = 4`, measured 0.34315 against 0.34245, ~0.2%).
                    // Which one a subject gets is decided by the other breaks (the history, or
                    // an observation at `t⁻` being the integration start), not by this fix. So
                    // for an SS infusion only the post-dose rows are compared; for an SS bolus
                    // every row is.
                    let ctl = |obs: &[f64]| run(&doses[1..], obs);
                    let (c_split, c_unsplit, c_dup) = (
                        ctl(&[t.next_down(), t, t + 4.0]),
                        ctl(&[t, t + 4.0]),
                        ctl(&[t.next_down(), t, t, t + 4.0]),
                    );
                    for (i, p) in split.iter().chain(&dup).enumerate() {
                        assert!(
                            p.ipred.is_finite() && p.p_obs.is_finite() && p.p_obs > 0.0,
                            "{case}, idx {i}: {p:?}"
                        );
                    }
                    let mut rows = vec![
                        ("split post-dose", &split[1], &c_split[1]),
                        ("unsplit post-dose", &unsplit[0], &c_unsplit[0]),
                        ("duplicate 1st post-dose", &dup[1], &c_dup[1]),
                        ("duplicate 2nd post-dose", &dup[2], &c_dup[2]),
                    ];
                    if rate == 0.0 {
                        rows.extend([
                            ("split later", &split[2], &c_split[2]),
                            ("unsplit later", &unsplit[1], &c_unsplit[1]),
                            ("duplicate later", &dup[3], &c_dup[3]),
                        ]);
                    }
                    for (name, s, c) in rows {
                        assert!(
                            (s.ipred - c.ipred).abs() <= 1e-12 * c.ipred,
                            "{case}: {name} ipred {} vs control {}",
                            s.ipred,
                            c.ipred
                        );
                        assert!(
                            (s.p_obs - c.p_obs).abs() <= 1e-12 * c.p_obs,
                            "{case}: {name} p_obs {} vs first-event SS control {}",
                            s.p_obs,
                            c.p_obs
                        );
                    }
                    // The second copy conditions on the first: its prior is the first's posterior.
                    let (post, _) = kalman_update(&[dup[1].p_obs], &mut [0.0], 0, 0.01, 0.0, 1);
                    assert_relative_eq!(dup[2].p_obs, post[0], max_relative = 1e-12);
                    // Non-vacuity: the pre-dose record's covariance is not the steady state's,
                    // so a post-dose record keeping it would fail above.
                    assert!(
                        (split[0].p_obs - c_split[1].p_obs).abs() > 1e-6 * c_split[1].p_obs,
                        "{case}: pre {} and SS {} covariances coincide",
                        split[0].p_obs,
                        c_split[1].p_obs
                    );
                }
            }
        }
    }

    /// **The EKF covariance on a time-varying rate, against a quadrature oracle.**
    ///
    /// `time_reading_rhs_gets_finite_anchors_on_the_ekf_walk` asserts `p_obs > 0.0`. That is
    /// a real discriminator — `is_finite()` accepts `0.0` and this rejects it, so an EKF
    /// that never propagated fails — but it is a **floor**, not a bound: it passes for any
    /// positive magnitude, including an over-propagating Riccati step (#1263 review). This
    /// gives the same quantity a two-sided oracle.
    ///
    /// `dA/dt = -ke·A·(1 + c·TAFD)` is linear in the state with a time-varying rate
    /// `k(t) = ke·(1 + c·t)` for a single dose at `t = 0`, so the Riccati equation is the
    /// scalar `dP/dt = -2k(t)·P + Q` with `P(0) = 0`, whose solution is
    ///
    /// ```text
    ///   P(t) = Q · e^(-2Φ(t)) · ∫₀ᵗ e^(2Φ(s)) ds,   Φ(t) = ke·(t + c·t²/2)
    /// ```
    ///
    /// The inner integral is not elementary (it is an imaginary error function), so it is
    /// evaluated here by Simpson's rule at 20 000 intervals — arithmetic outside the filter
    /// entirely, not a second call into it. `R` is large so the Kalman update barely
    /// contracts `P` and the comparison is against the free-drift solution, the same device
    /// `ekf_variance_matches_analytic_linear_sde` uses for the constant-rate case.
    ///
    /// The `c = 0` arm is carried alongside as the degenerate control: it must reduce to the
    /// constant-rate closed form `(Q/2ke)·(1 − e^(−2·ke·t))`, and it must differ materially
    /// from the `c > 0` arm, or the fixture would not be testing the time-varying part at
    /// all.
    #[test]
    fn ekf_covariance_matches_a_quadrature_oracle_on_a_time_varying_rate() {
        let (cl, v) = (5.0f64, 100.0f64);
        let ke = cl / v; // 0.05 h⁻¹
        let q = 0.04f64;
        let obs_times = vec![1.0, 4.0, 8.0, 12.0];
        let pk = make_pk(cl, v);
        let doses = vec![bolus_dose(100.0)];
        // Large R: the update contracts P by ~Q/R per observation, i.e. negligibly, so
        // `p_obs` tracks the free-drift solution the oracle below computes.
        let r_obs_vec = vec![1e8f64; obs_times.len()];

        // ∫₀ᵗ e^(2Φ(s)) ds by Simpson's rule. Even `n`, so the composite rule applies.
        let simpson = |t: f64, c: f64| -> f64 {
            let n = 20_000usize;
            let h = t / n as f64;
            let phi = |s: f64| ke * (s + c * s * s / 2.0);
            let f = |s: f64| (2.0 * phi(s)).exp();
            let mut acc = f(0.0) + f(t);
            for i in 1..n {
                let w = if i % 2 == 0 { 2.0 } else { 4.0 };
                acc += w * f(i as f64 * h);
            }
            acc * h / 3.0
        };

        let mut worst = 0.0f64;
        let mut at_c0 = Vec::new();
        let mut at_c1 = Vec::new();
        for c in [0.0f64, 0.05] {
            let rhs = time_reading_rhs(crate::types::MAX_PK_PARAMS, c);
            let pts = solve_ekf(
                &rhs,
                1,
                0,
                &[q],
                &pk,
                &Default::default(),
                &[],
                &doses,
                &obs_times,
                &r_obs_vec,
                OdeSolverOptions::default(),
            );
            for (j, &t) in obs_times.iter().enumerate() {
                let phi_t = ke * (t + c * t * t / 2.0);
                let want = q * (-2.0 * phi_t).exp() * simpson(t, c);
                let got = pts[j].p_obs;
                // `is_finite` before folding — `f64::max` discards `NaN`, so a diverged
                // Riccati step would otherwise leave `worst` at whatever the good rows gave.
                assert!(got.is_finite(), "c={c}: non-finite p_obs at t={t}: {got}");
                let rel = ((got - want) / want).abs();
                worst = worst.max(rel);
                println!("c={c} t={t}: {rel:.1e}");
                // Measured at most 9e-7. The defect this fixture exists to catch (an engine that
                // ignores the model-time term, so `c=0.05` returns the `c=0` curve) is 23% wrong
                // at t=12.
                assert!(
                    rel < 1e-5,
                    "c={c} t={t}: EKF p_obs {got:.10e} vs quadrature {want:.10e} \
                     (rel {rel:.3e})"
                );
                if c == 0.0 {
                    at_c0.push(got);
                    // The degenerate arm must also reduce to the elementary closed form,
                    // which pins the quadrature itself rather than trusting it.
                    let closed = (q / (2.0 * ke)) * (1.0 - (-2.0 * ke * t).exp());
                    assert!(
                        ((want - closed) / closed).abs() < 1e-9,
                        "the c=0 quadrature must reproduce the constant-rate closed form: \
                         {want} vs {closed}"
                    );
                } else {
                    at_c1.push(got);
                }
            }
        }
        assert!(worst > 0.0, "the comparison loop never ran");

        // The straddle: a time-varying rate must actually move `p_obs`, or every assertion
        // above is satisfied by an engine that ignores the model-time term entirely — the
        // exact failure this fixture family exists to catch.
        let sep = at_c0.iter().zip(&at_c1).map(|(a, b)| ((a - b) / a).abs()).fold(0.0f64, f64::max);
        assert!(
            sep > 0.05,
            "the c=0 and c=0.05 covariance curves must differ materially — worst \
             separation {sep:.3e}"
        );
    }

    /// T8 (#1539): the EKF mean rides the same solver (`solve_ekf` → `solve_ode` →
    /// `integrate_dense_g`), so a decoupled state that diverges NaN-pads the observed mean too,
    /// rather than freezing it at its post-dose value. The EKF is a *caller* of that engine, not
    /// an independent reference — this test pins that it inherits the pad, nothing more.
    ///
    /// `central` observed, `X' = 0.5·X²` from `X(0) = 1` (pole at t = 2), one bolus of 100 at
    /// t = 12, zero diffusion. Before #1539 the mean at t = 20 and 40 was a frozen `100`; the
    /// `0·X` control gives the closed form `100·e^{−0.1(t−12)}`.
    ///
    /// Mutations that redden it: revert the solver's tail pad to the last state (a frozen
    /// `100`); rewrite a `NaN` mean to `0.0` in `ekf_ipred` again (a plausible zero).
    #[test]
    fn ekf_mean_is_nan_after_a_decoupled_state_diverges() {
        let run = |x_rate: f64| {
            let rhs = move |y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
                let ke = p[crate::types::PK_IDX_CL] / p[crate::types::PK_IDX_V];
                dy[0] = -ke * y[0];
                dy[1] = x_rate * y[1] * y[1];
            };
            let obs_times = [1.0, 20.0, 40.0];
            solve_ekf(
                &rhs,
                2,
                0,
                &[0.0, 0.0],
                &make_pk(5.0, 50.0),
                &Default::default(),
                &[0.0, 1.0],
                &[DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0)],
                &obs_times,
                &[0.01; 3],
                OdeSolverOptions::default(),
            )
            .iter()
            .map(|p| p.ipred)
            .collect::<Vec<f64>>()
        };
        let control = run(0.0);
        let diverged = run(0.5);
        assert_eq!(diverged[0].to_bits(), control[0].to_bits(), "{diverged:?} {control:?}");
        for (i, t) in [(1, 20.0), (2, 40.0)] {
            let want = 100.0 * (-0.1f64 * (t - 12.0)).exp();
            assert!(
                control[i].is_finite() && (control[i] - want).abs() <= 1e-3 * want,
                "control: {control:?}"
            );
            assert!(diverged[i].is_nan(), "t={t}: {diverged:?}");
        }
    }

    // ---- exact Jacobian and recording (the EKF written once over `T`) -------------------

    /// A Michaelis–Menten SDE model (nonlinear, so its Jacobian moves along the trajectory)
    /// with a proportional error, one random effect and an estimated diffusion.
    const MM_SDE: &str = "[parameters]\n  theta TVVMAX(5.0, 0.1, 100.0)\n  theta TVKM(2.0, 0.1, 100.0)\n  \
        theta TVV(10.0, 1.0, 100.0)\n  theta TVKA(1.0, 0.1, 10.0)\n  omega ETA_V ~ 0.05\n  \
        sigma PROP ~ 0.1 (sd)\n[individual_parameters]\n  VMAX = TVVMAX\n  KM = TVKM\n  \
        V = TVV * exp(ETA_V)\n  KA = TVKA\n[structural_model]\n  ode(obs_cmt=central, states=[depot, central])\n\
        [odes]\n  d/dt(depot) = -KA * depot\n  d/dt(central) = KA * depot / V - VMAX * central / (KM + central)\n\
        [diffusion]\n  central ~ 0.05\n[error_model]\n  DV ~ proportional(PROP)\n";

    /// Tight tolerances, so the f64 solve is a differentiable oracle (a central difference at
    /// a relative step of 1e-4 reads solver noise of order `reltol / 1e-4`).
    fn tight() -> OdeSolverOptions {
        OdeSolverOptions {
            abstol: 1e-13,
            reltol: 1e-11,
            method: crate::ode::solver::OdeMethod::Rk45,
            ..OdeSolverOptions::default()
        }
    }

    struct Fixture {
        model: crate::types::CompiledModel,
        pk: Vec<f64>,
        slots: [usize; 4],
        doses: Vec<DoseEvent>,
        obs: Vec<f64>,
    }

    fn fixture() -> Fixture {
        let model = crate::parser::model_parser::parse_model_string(MM_SDE).expect("parses");
        let p = &model.default_params;
        let eta = vec![0.0; model.n_eta];
        let pk = (model.pk_param_fn)(&p.theta, &eta, &std::collections::HashMap::new(), 0.0)
            .values
            .to_vec();
        let slot = |name: &str| {
            let i =
                model.indiv_param_names.iter().position(|n| n == name).expect("named parameter");
            model.pk_indices[i]
        };
        let slots = [slot("VMAX"), slot("KM"), slot("V"), slot("KA")];
        Fixture {
            model,
            pk,
            slots,
            doses: vec![
                DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
                DoseEvent::new(6.0, 100.0, 1, 0.0, false, 0.0),
            ],
            obs: vec![0.5, 1.0, 2.0, 4.0, 5.5, 7.0, 9.0, 12.0],
        }
    }

    /// The exact Jacobian is the compiled program's tangent: against a central difference of
    /// the same program on a nonlinear right-hand side, at three states.
    ///
    /// Measured worst relative error 2.0e-11 (the difference's own truncation, `h² f'''`);
    /// bound 1e-9 (50× headroom). Kills a tangent that drops the `KM + central` denominator's state
    /// dependence, or one that is read at the wrong state.
    #[test]
    fn exact_jacobian_matches_central_fd_on_the_compiled_program() {
        let fx = fixture();
        let ode = fx.model.ode_spec.as_ref().unwrap();
        let rhs = ProgramRhs(ode.rhs_program.as_ref().unwrap());
        let n = 2;
        let mut worst: f64 = 0.0;
        for u in [[3.0, 1.5], [0.2, 4.0], [10.0, 0.05]] {
            let params: Vec<_> = fx.pk.iter().map(|&x| lift(x)).collect();
            let anchors = (f64::NAN, f64::NAN);
            let drift = Drift::new(&rhs, &[], anchors, &params);
            let exact = drift.linearised(&u, 1.0, &mut [0.0; 2]);
            for j in 0..n {
                let h = 1e-5 * (1.0 + u[j].abs());
                let eval = |x: &[f64; 2]| {
                    let mut du = [0.0; 2];
                    rhs.eval::<f64>(
                        x,
                        &fx.pk,
                        1.0,
                        (f64::NAN, f64::NAN),
                        &mut du,
                        &mut Default::default(),
                    );
                    du
                };
                let (mut up, mut um) = (u, u);
                up[j] += h;
                um[j] -= h;
                let (fp, fm) = (eval(&up), eval(&um));
                for i in 0..n {
                    let fd = (fp[i] - fm[i]) / (2.0 * h);
                    assert!(exact[i * n + j].is_finite() && fd.is_finite());
                    worst = worst.max((exact[i * n + j] - fd).abs() / (1.0 + fd.abs()));
                }
            }
        }
        eprintln!("exact-vs-FD Jacobian worst relative error: {worst:e}");
        assert!(worst < 1e-9, "worst {worst:e}");
    }

    /// What the exact Jacobian changes in the value path: `p_obs` from the program's tangent
    /// against the same filter with the old central-FD Jacobian (`FD_H = 1e-5`), default
    /// solver options, on the MM model.
    ///
    /// Measured worst relative `p_obs` difference 6.2e-11 (printed); the exact path is the
    /// better-conditioned one. Bound 1e-9 (16× headroom).
    #[test]
    fn exact_jacobian_moves_p_obs_by_the_fd_truncation_only() {
        let fx = fixture();
        let ode = fx.model.ode_spec.as_ref().unwrap();
        let q = [0.0, 0.05];
        let dose_f = vec![1.0; fx.doses.len()];
        let r = |_: usize, f: f64| 0.01 * f * f + 1e-3;
        let opts = ode.effective_solver_opts();
        let exact = solve_ekf_g::<f64, _>(
            &ProgramRhs(ode.rhs_program.as_ref().unwrap()),
            2,
            1,
            &q,
            &fx.pk,
            &dose_f,
            &[],
            &[],
            &fx.doses,
            &fx.obs,
            &r,
            &|_, f| Some(f),
            opts,
        );
        let fd = solve_ekf_g::<f64, _>(
            &FdRhs(ode.rhs.as_ref()),
            2,
            1,
            &q,
            &fx.pk,
            &dose_f,
            &[],
            &[],
            &fx.doses,
            &fx.obs,
            &r,
            &|_, f| Some(f),
            opts,
        );
        let mut worst: f64 = 0.0;
        for (a, b) in exact.iter().zip(&fd) {
            assert!(a.p_obs.is_finite() && b.p_obs.is_finite() && a.p_obs > 0.0);
            // The Jacobian reaches the mean through the step control alone.
            assert_relative_eq!(a.ipred, b.ipred, max_relative = 1e-9);
            worst = worst.max((a.p_obs - b.p_obs).abs() / b.p_obs); // nan-ok: finite asserted above
        }
        eprintln!("exact-vs-FD-Jacobian p_obs worst relative difference: {worst:e}");
        assert!(worst < 1e-9, "worst {worst:e}");
    }

    /// An implicit method takes the pair's exact Jacobian, not a difference of its right-hand
    /// side: the run with the registration switched off (`EXACT_JAC_OFF`) differs from it, by no
    /// more than the difference's truncation. Kills an unregistered Jacobian (no difference) and
    /// a wrong one (a larger).
    #[test]
    fn an_implicit_method_takes_the_pairs_exact_jacobian() {
        let fx = fixture();
        let ode = fx.model.ode_spec.as_ref().unwrap();
        let mut opts = ode.effective_solver_opts();
        opts.method = crate::ode::solver::OdeMethod::Rodas4;
        let run = || {
            solve_ekf_g::<f64, _>(
                &ProgramRhs(ode.rhs_program.as_ref().unwrap()),
                2,
                1,
                &[0.0, 0.05],
                &fx.pk,
                &vec![1.0; fx.doses.len()],
                &[],
                &[],
                &fx.doses,
                &fx.obs,
                &|_, f| 0.01 * f * f + 1e-3,
                &|_, f| Some(f),
                opts.clone(),
            )
        };
        let exact = run();
        crate::ode::rosenbrock::EXACT_JAC_OFF.with(|c| c.set(true));
        let off = run();
        crate::ode::rosenbrock::EXACT_JAC_OFF.with(|c| c.set(false));
        let mut worst: f64 = 0.0;
        for (e, o) in exact.iter().zip(&off) {
            for (e, o) in [(e.ipred, o.ipred), (e.p_obs, o.p_obs)] {
                assert!(e.is_finite() && o.is_finite());
                worst = worst.max((e - o).abs() / o.abs()); // nan-ok: finite asserted above
            }
        }
        eprintln!("exact-vs-differenced Jacobian, relative difference: {worst:e}");
        assert!(worst > 1e-13, "the exact Jacobian was not read: {worst:e}");
        assert!(worst < 1e-5, "worst {worst:e}");
    }

    /// The filter recorded on the recording type (leaves: `VMAX`, `KM`, `V`, `KA`, the
    /// diffusion variance and the proportional `σ²` of the Kalman `R`) gives a plan whose
    /// forward reproduces the `f64` filter and whose one reverse gives the exact gradient of
    /// every `ipred_j` and `p_obs_j` — against central differences of the `f64` filter at
    /// tight solver tolerances.
    ///
    /// Measured worst relative error (printed); bound set from it with headroom. Kills a
    /// Jacobian whose tangent is dropped on the recording (`p_obs` then has no `VMAX`/`KM`/`V`
    /// derivative through `F`), a Kalman `R` held constant (no `σ²` derivative), and a plan
    /// that replays the recording point's values.
    #[test]
    fn recorded_filter_gradient_matches_central_fd() {
        use crate::parser::model_parser::rhs_regcode::kernel_jit as kj;
        use crate::sens::num::vm::Layout;
        let fx = fixture();
        let ode = fx.model.ode_spec.as_ref().unwrap();
        let rhs = ProgramRhs(ode.rhs_program.as_ref().unwrap());
        let dose_f = |_: usize| 1.0;
        let opts = tight();
        // leaves: VMAX, KM, V, KA, q, sig2
        let x0 = [5.0, 2.0, 10.0, 1.0, 0.05, 0.01];
        let n_in = x0.len();
        let run_f64 = |x: &[f64]| -> Vec<f64> {
            let mut pk = fx.pk.clone();
            for (s, v) in fx.slots.iter().zip(x) {
                pk[*s] = *v;
            }
            let f = vec![dose_f(0); fx.doses.len()];
            let r = move |_: usize, f: f64| x[5] * f * f + 1e-3;
            solve_ekf_g::<f64, _>(
                &rhs,
                2,
                1,
                &[0.0, x[4]],
                &pk,
                &f,
                &[],
                &[],
                &fx.doses,
                &fx.obs,
                &r,
                &|_, f| Some(f),
                opts,
            )
            .iter()
            .flat_map(|p| [p.ipred, p.p_obs])
            .collect()
        };
        let want = run_f64(&x0);
        let n_out = want.len();

        let _rec = kj::begin();
        let lv: Vec<kj::Tr> = x0.iter().enumerate().map(|(j, &v)| kj::Tr::theta(j, v)).collect();
        let mut params: Vec<kj::Tr> = fx.pk.iter().map(|&v| kj::Tr::from_f64(v)).collect();
        for (s, l) in fx.slots.iter().zip(&lv) {
            params[*s] = *l;
        }
        let one = kj::Tr::from_f64(1.0);
        let sig2 = lv[5];
        let r = move |_: usize, f: kj::Tr| sig2 * f * f + kj::Tr::from_f64(1e-3);
        let pts = solve_ekf_g::<kj::Tr, _>(
            &rhs,
            2,
            1,
            &[kj::Tr::from_f64(0.0), lv[4]],
            &params,
            &vec![one; fx.doses.len()],
            &[],
            &[],
            &fx.doses,
            &fx.obs,
            &r,
            &|_, f| Some(f),
            opts,
        );
        let regs: Vec<u32> = pts.iter().flat_map(|p| [p.ipred.reg(), p.p_obs.reg()]).collect();
        let rec = kj::end(Some(regs)).expect("the filter records");
        let plan = rec.plan(Layout::F64, 0, n_in).expect("plans");
        let mut out = vec![0.0; n_out + 1];
        let fwd = plan.forward_layout(Layout::F64, &[], &x0, &mut out).expect("forward");
        assert_eq!(out[n_out], 1.0, "guards hold at the recording point");
        for (g, w) in out[..n_out].iter().zip(&want) {
            assert_relative_eq!(*g, *w, max_relative = 1e-10);
        }
        // One reverse, a unit seed per output.
        let mut du_bar = vec![0.0; n_out * n_out];
        for o in 0..n_out {
            du_bar[o * n_out + o] = 1.0;
        }
        let mut p_bar = vec![0.0; n_out * n_in];
        assert!(plan.reverse_from(&fwd, Layout::F64, n_out, &mut [], &mut p_bar, &du_bar));

        // A replay at another point is the filter there, not the recording point's.
        let x1 = [4.0, 3.0, 12.0, 1.4, 0.08, 0.02];
        let mut out1 = vec![0.0; n_out + 1];
        plan.forward_layout(Layout::F64, &[], &x1, &mut out1).expect("forward");
        if out1[n_out] == 1.0 {
            let want1 = run_f64(&x1);
            for (g, w) in out1[..n_out].iter().zip(&want1) {
                assert_relative_eq!(*g, *w, max_relative = 1e-6);
            }
        }

        let mut worst: f64 = 0.0;
        for k in 0..n_in {
            let h = 1e-4 * x0[k].abs();
            let (mut xp, mut xm) = (x0, x0);
            xp[k] += h;
            xm[k] -= h;
            let (fp, fm) = (run_f64(&xp), run_f64(&xm));
            for o in 0..n_out {
                let fd = (fp[o] - fm[o]) / (2.0 * h);
                let ad = p_bar[o * n_in + k];
                assert!(fd.is_finite() && ad.is_finite());
                let scale = fd.abs().max(1e-3 * want[o].abs()).max(1e-12);
                worst = worst.max((ad - fd).abs() / scale); // nan-ok: finite asserted above
            }
        }
        eprintln!("recorded EKF gradient vs central FD, worst scaled error: {worst:e}");
        assert!(worst < 1e-4, "worst {worst:e}");
    }

    /// The filter's derivative in a moving infusion window's `D` (a modeled `RATE=-2` dose,
    /// handed in as `modeled`) — recorded on the recording type, one reverse — against central
    /// differences of the `f64` filter on the doses resolved at `D ± h`, for the doses at 0 and
    /// 6 (the second on residual drug, records both sides of each window end) and for an `SS=1`
    /// record (`II = 6`, the window the steady-state cycle's active/quiet split) under a
    /// `TAD`-reading right-hand side, whose quiet window's anchor is the window's negative.
    ///
    /// Kills the window's derivative dropped from a solve's span or from the steady-state cycle's
    /// split and `TAD` anchor.
    #[test]
    fn recorded_filter_follows_a_moving_infusion_window() {
        use crate::parser::model_parser::rhs_regcode::kernel_jit as kj;
        use crate::sens::num::vm::Layout;
        // `MM_SDE` with a modeled duration `D1` on the depot.
        let with_d1 = |src: &str| {
            crate::parser::model_parser::parse_model_string(
                &src.replace("  omega ETA_V", "  theta TVD1(1.9, 0.1, 10.0)\n  omega ETA_V")
                    .replace("  KA = TVKA\n", "  KA = TVKA\n  D1 = TVD1\n"),
            )
            .unwrap()
        };
        let plain = with_d1(MM_SDE);
        let tad = with_d1(&MM_SDE.replace(
            "VMAX * central / (KM + central)",
            "VMAX * central / (KM + central) * (1 + 0.05 * TAD)",
        ));
        let modeled = |t: f64, ss: bool| {
            DoseEvent::modeled(t, 100.0, 1, ss, 6.0, crate::types::RateMode::ModeledDuration)
        };
        let obs = [0.5, 1.0, 1.4, 1.8, 2.2, 2.6, 4.0, 6.5, 7.0, 7.4, 7.8, 8.2, 8.6, 10.0];
        let opts = tight();
        let r = |_: usize, f: f64| 0.01 * f * f + 1e-3;
        let d0 = 1.9;
        let mut worst: f64 = 0.0;
        for (label, model, doses) in [
            ("two doses", &plain, vec![modeled(0.0, false), modeled(6.0, false)]),
            ("SS", &plain, vec![modeled(0.0, true), modeled(6.0, false)]),
            ("SS + TAD", &tad, vec![modeled(0.0, true), modeled(6.0, false)]),
        ] {
            let ode = model.ode_spec.as_ref().unwrap();
            let rhs = &ProgramRhs(ode.rhs_program.as_ref().unwrap());
            let p = &model.default_params;
            let pk0 = (model.pk_param_fn)(&p.theta, &[0.0], &Default::default(), 0.0).values;
            let slot =
                model.pk_indices[model.indiv_param_names.iter().position(|n| n == "D1").unwrap()];
            let pk_at = |d: f64| {
                let mut pk = pk0.to_vec();
                pk[slot] = d;
                pk
            };
            let resolve = |d: f64| -> Vec<DoseEvent> {
                doses.iter().map(|x| x.resolve_rate(&ode.dose_attr_map, &pk_at(d))).collect()
            };
            let run_f64 = |d: f64| -> Vec<f64> {
                let f = vec![1.0; doses.len()];
                solve_ekf_g::<f64, _>(
                    rhs,
                    2,
                    1,
                    &[0.0, 0.05],
                    &pk_at(d),
                    &f,
                    &[],
                    &[],
                    &resolve(d),
                    &obs,
                    &r,
                    &|_, f| Some(f),
                    opts,
                )
                .iter()
                .flat_map(|p| [p.ipred, p.p_obs])
                .collect()
            };
            let want = run_f64(d0);
            let n_out = want.len();
            let _rec = kj::begin();
            let leaf = kj::Tr::theta(0, d0);
            let mut params: Vec<kj::Tr> = pk_at(d0).iter().map(|&v| kj::Tr::from_f64(v)).collect();
            params[slot] = leaf;
            let rt = |_: usize, f: kj::Tr| kj::Tr::from_f64(0.01) * f * f + kj::Tr::from_f64(1e-3);
            let pts = solve_ekf_g::<kj::Tr, _>(
                rhs,
                2,
                1,
                &[kj::Tr::from_f64(0.0), kj::Tr::from_f64(0.05)],
                &params,
                &vec![kj::Tr::from_f64(1.0); doses.len()],
                &vec![Some(leaf); doses.len()],
                &[],
                &resolve(d0),
                &obs,
                &rt,
                &|_, f| Some(f),
                opts,
            );
            let regs: Vec<u32> = pts.iter().flat_map(|p| [p.ipred.reg(), p.p_obs.reg()]).collect();
            let rec = kj::end(Some(regs)).expect("the filter records");
            let plan = rec.plan(Layout::F64, 0, 1).expect("plans");
            let mut out = vec![0.0; n_out + 1];
            let fwd = plan.forward_layout(Layout::F64, &[], &[d0], &mut out).expect("forward");
            assert_eq!(out[n_out], 1.0, "{label}: guards hold at the recording point");
            for (g, w) in out[..n_out].iter().zip(&want) {
                assert_relative_eq!(*g, *w, max_relative = 1e-10);
            }
            let mut du_bar = vec![0.0; n_out * n_out];
            for o in 0..n_out {
                du_bar[o * n_out + o] = 1.0;
            }
            let mut p_bar = vec![0.0; n_out];
            assert!(plan.reverse_from(&fwd, Layout::F64, n_out, &mut [], &mut p_bar, &du_bar));
            let h = 1e-4 * d0;
            let (fp, fm) = (run_f64(d0 + h), run_f64(d0 - h));
            let mut moved: f64 = 0.0;
            let mut case_worst: f64 = 0.0;
            for o in 0..n_out {
                let fd = (fp[o] - fm[o]) / (2.0 * h);
                assert!(fd.is_finite() && p_bar[o].is_finite(), "{label} output {o}");
                assert!(want[o].is_finite(), "{label} output {o}");
                let scale = fd.abs().max(1e-3 * want[o].abs()).max(1e-12);
                case_worst = case_worst.max((p_bar[o] - fd).abs() / scale); // nan-ok: operands asserted finite above; scale >= 1e-12
                if o % 2 == 1 {
                    moved = moved.max(fd.abs() / want[o].abs().max(1e-12));
                }
            }
            eprintln!("{label}: worst scaled error {case_worst:e}");
            worst = worst.max(case_worst); // nan-ok: case_worst folds asserted-finite terms
                                           // The window is live in the covariance, not only in the mean.
            assert!(moved > 1e-3, "{label}: D does not reach p_obs ({moved:e})");
        }
        eprintln!("recorded EKF moving window vs central FD, worst scaled error: {worst:e}");
        // Measured: 7.5e-8 (two doses, SS), 6.0e-7 (SS + TAD) — the difference's own error.
        assert!(worst < 1e-5, "worst {worst:e}");
    }

    /// A solve told to end at its last `saveat` time ([`integrate_pair`] with `ends_early`)
    /// returns the full solve's points bit for bit, takes fewer steps and is not counted as
    /// unfinished. A stiff attempt under `auto` runs to the end all the same, because the
    /// escalation guard judges the whole of it.
    ///
    /// Mutations: ending a stiff `auto` attempt early fails the step-count equality of the
    /// stiff arm; counting an early end as unfinished fails `unfinished_segments == 0`.
    #[test]
    fn a_solve_ending_at_its_last_save_is_the_prefix_of_the_full_solve() {
        use crate::ode::solver::{with_solver_stats, OdeMethod};
        let slow = |u: &[f64], _: &[f64], t: f64, du: &mut [f64]| du[0] = -0.3 * u[0] + t.sin();
        let stiff =
            |u: &[f64], _: &[f64], t: f64, du: &mut [f64]| du[0] = -2000.0 * (u[0] - t.sin());
        let saveat = [0.5, 1.3];
        let span = (0.0, 24.0);
        let solve = |rhs: &crate::ode::solver::RhsG<'_, f64>, method, early: bool| {
            let opts = OdeSolverOptions { method, ..OdeSolverOptions::default() };
            let mut auto = OdeAutoSwitchState::of_one_solve(early);
            with_solver_stats(|| {
                solve_ode_g_with_auto_state(rhs, &[1.0], span, &[], &saveat, &opts, &mut auto)
            })
        };
        for (label, rhs, method, ends) in [
            ("auto", &slow as &crate::ode::solver::RhsG<'_, f64>, OdeMethod::Auto, true),
            ("rk45", &slow, OdeMethod::Rk45, true),
            ("rodas5p", &stiff, OdeMethod::Rodas5P, true),
            ("stiff auto", &stiff, OdeMethod::Auto, false),
        ] {
            let (full, full_stats) = solve(rhs, method, false);
            let (early, early_stats) = solve(rhs, method, true);
            assert_eq!(early.len(), saveat.len(), "{label}");
            for (a, b) in full.iter().zip(&early) {
                assert_eq!(a.t.to_bits(), b.t.to_bits(), "{label}");
                assert_eq!(a.u[0].to_bits(), b.u[0].to_bits(), "{label}");
            }
            assert_eq!(early_stats.unfinished_segments, 0, "{label}");
            if ends {
                assert!(
                    early_stats.attempted_steps < full_stats.attempted_steps,
                    "{label}: {} of {} steps",
                    early_stats.attempted_steps,
                    full_stats.attempted_steps
                );
            } else {
                assert!(full_stats.auto_stiff_segments > 0, "{label}: the arm is stiff");
                assert_eq!(early_stats.attempted_steps, full_stats.attempted_steps, "{label}");
            }
        }
    }

    /// The mean is integrated once over each leg between records, not from every record to the
    /// end of the dose segment: on the `f64` filter and on a recorded plan's replay, the steps
    /// taken stay within a few per record of one solve over the whole span. Two doses, so that
    /// a segment starts on records already assimilated; every third record has no observation.
    ///
    /// Measured: 62 steps with 60 records against 1014 when each leg runs to the segment's
    /// end. Mutations: not asking [`integrate_pair`] to end early fails the `f64` count; a loop
    /// call that does not keep the request (`LoopSpec::own_auto`) fails the replay's.
    #[test]
    fn the_filter_integrates_each_leg_once() {
        use crate::ode::solver::with_solver_stats;
        use crate::parser::model_parser::rhs_regcode::kernel_jit as kj;
        use crate::sens::num::vm::Layout;
        let fx = fixture();
        let ode = fx.model.ode_spec.as_ref().unwrap();
        let rhs = ProgramRhs(ode.rhs_program.as_ref().unwrap());
        let n = 60;
        let obs: Vec<f64> = (1..=n).map(|i| 0.2 * i as f64).collect();
        let opts = OdeSolverOptions::default();
        let f = vec![1.0; fx.doses.len()];
        let r = |_: usize, f: f64| 0.01 * f * f + 1e-3;
        let y = |j: usize, f: f64| (j % 3 != 0).then_some(1.1 * f);
        let (pts, stats) = with_solver_stats(|| {
            solve_ekf_g::<f64, _>(
                &rhs,
                2,
                1,
                &[0.0, 0.05],
                &fx.pk,
                &f,
                &[],
                &[],
                &fx.doses,
                &obs,
                &r,
                &y,
                opts,
            )
        });
        assert!(pts.iter().all(|p| p.ipred.is_finite() && p.p_obs.is_finite()));
        let bound = 3 * n;
        assert!(stats.attempted_steps <= bound, "{} steps", stats.attempted_steps);

        let _rec = kj::begin();
        let leaf = kj::Tr::theta(0, fx.pk[fx.slots[2]]);
        let mut params: Vec<kj::Tr> = fx.pk.iter().map(|&v| kj::Tr::from_f64(v)).collect();
        params[fx.slots[2]] = leaf;
        let rt = |_: usize, f: kj::Tr| kj::Tr::from_f64(0.01) * f * f + kj::Tr::from_f64(1e-3);
        let yt = |j: usize, f: kj::Tr| (j % 3 != 0).then(|| kj::Tr::from_f64(1.1) * f);
        let traced = solve_ekf_g::<kj::Tr, _>(
            &rhs,
            2,
            1,
            &[kj::Tr::from_f64(0.0), kj::Tr::from_f64(0.05)],
            &params,
            &vec![kj::Tr::from_f64(1.0); fx.doses.len()],
            &[],
            &[],
            &fx.doses,
            &obs,
            &rt,
            &yt,
            opts,
        );
        let regs: Vec<u32> = traced.iter().flat_map(|p| [p.ipred.reg(), p.p_obs.reg()]).collect();
        let rec = kj::end(Some(regs)).expect("the filter records");
        let plan = rec.plan(Layout::F64, 0, 1).expect("plans");
        let mut out = vec![0.0; 2 * obs.len() + 1];
        let (fwd, replay) = with_solver_stats(|| {
            plan.forward_layout(Layout::F64, &[], &[fx.pk[fx.slots[2]]], &mut out)
        });
        assert!(fwd.is_some(), "forward");
        for (got, p) in out.chunks_exact(2).zip(&pts) {
            assert_relative_eq!(got[0], p.ipred, max_relative = 1e-10);
            assert_relative_eq!(got[1], p.p_obs, max_relative = 1e-10);
        }
        assert!(replay.attempted_steps > 0, "the replay's steps are counted");
        assert!(replay.attempted_steps <= bound, "replay: {} steps", replay.attempted_steps);
    }

    /// Under `auto` each mean solve has a stiffness detector of its own, on the recorded plan's
    /// replay as on the `f64` filter, so the plan's values are the filter's bit for bit. The
    /// case sits where that decides the stepper: an absorption rate of 25 /h, below the entry
    /// probe's threshold of 30, on which rk45 runs at its stability limit for a few steps of
    /// every leg. No leg alone ratifies a stiff verdict; a detector carried from leg to leg
    /// does, and switches the replay to a stiff stepper that the value path never takes (the
    /// fit's gradient and its objective then follow different trajectories). Two layouts: four
    /// dose segments of hourly records, where the legs end at a record; and a dose every three
    /// hours with one record between, where half the legs run to the segment's end.
    ///
    /// Measured: the replay equals the filter (difference 0). Mutations: the plan's calls
    /// sharing one detector differs by up to 2.9e-9 (relative) on the first layout; only the
    /// calls that end early having their own differs by 4.5e-12 on the second.
    #[test]
    fn a_replayed_filter_does_not_carry_the_stiffness_detector_between_legs() {
        use crate::parser::model_parser::rhs_regcode::kernel_jit as kj;
        use crate::sens::num::vm::Layout;
        let model = crate::parser::model_parser::parse_model_string(
            &MM_SDE
                .replace("theta TVKA(1.0, 0.1, 10.0)", "theta TVKA(25.0, 0.1, 100.0)")
                .replace("VMAX * central / (KM + central)", "0.017 * central"),
        )
        .expect("parses");
        let ode = model.ode_spec.as_ref().unwrap();
        let rhs = ProgramRhs(ode.rhs_program.as_ref().unwrap());
        let p = &model.default_params;
        let pk = (model.pk_param_fn)(&p.theta, &[0.0], &Default::default(), 0.0).values.to_vec();
        let v = model.pk_indices[model.indiv_param_names.iter().position(|n| n == "V").unwrap()];
        let opts = OdeSolverOptions::default();
        for (label, n_doses, ii, n_obs, at) in
            [("legs to a record", 4, 12.0, 48, 0.5), ("legs to the segment end", 24, 3.0, 24, 0.25)]
        {
            let doses: Vec<DoseEvent> = (0..n_doses)
                .map(|i| DoseEvent::new(f64::from(i) * ii, 100.0, 1, 0.0, false, 0.0))
                .collect();
            let gap = f64::from(n_doses) * ii / f64::from(n_obs);
            let obs: Vec<f64> = (0..n_obs).map(|i| (f64::from(i) + at) * gap).collect();
            let r = |_: usize, f: f64| 0.01 * f * f + 1e-3;
            let want = solve_ekf_g::<f64, _>(
                &rhs,
                2,
                1,
                &[0.0, 0.05],
                &pk,
                &vec![1.0; doses.len()],
                &[],
                &[],
                &doses,
                &obs,
                &r,
                &|_, f| Some(1.1 * f),
                opts,
            );

            let _rec = kj::begin();
            let leaf = kj::Tr::theta(0, pk[v]);
            let mut params: Vec<kj::Tr> = pk.iter().map(|&x| kj::Tr::from_f64(x)).collect();
            params[v] = leaf;
            let rt = |_: usize, f: kj::Tr| kj::Tr::from_f64(0.01) * f * f + kj::Tr::from_f64(1e-3);
            let traced = solve_ekf_g::<kj::Tr, _>(
                &rhs,
                2,
                1,
                &[kj::Tr::from_f64(0.0), kj::Tr::from_f64(0.05)],
                &params,
                &vec![kj::Tr::from_f64(1.0); doses.len()],
                &[],
                &[],
                &doses,
                &obs,
                &rt,
                &|_, f| Some(kj::Tr::from_f64(1.1) * f),
                opts,
            );
            let regs: Vec<u32> =
                traced.iter().flat_map(|p| [p.ipred.reg(), p.p_obs.reg()]).collect();
            let rec = kj::end(Some(regs)).expect("the filter records");
            let plan = rec.plan(Layout::F64, 0, 1).expect("plans");
            let mut out = vec![0.0; 2 * obs.len() + 1];
            let fwd = plan.forward_layout(Layout::F64, &[], &[pk[v]], &mut out);
            assert!(fwd.is_some(), "{label}: forward");
            assert_eq!(out[2 * obs.len()], 1.0, "{label}: guards hold at the recording point");
            let mut worst: f64 = 0.0;
            for (got, p) in out.chunks_exact(2).zip(&want) {
                for (g, w) in [(got[0], p.ipred), (got[1], p.p_obs)] {
                    assert!(g.is_finite() && w.is_finite(), "{label}");
                    let d = (g - w).abs() / w.abs().max(1e-3);
                    worst = worst.max(d); // nan-ok: operands asserted finite
                }
            }
            eprintln!("{label}: replay against the f64 filter, worst relative {worst:e}");
            assert!(worst == 0.0, "{label}: worst {worst:e}");
        }
    }
}
