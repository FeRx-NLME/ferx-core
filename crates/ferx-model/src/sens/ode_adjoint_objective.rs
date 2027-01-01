//! A subject's FOCE/FOCEI objective `F` and inner gradient `∇_η l` with their adjoints at every
//! input: the rows recorded, the matrix algebra in closed form.
//!
//! `F` reads the predictions' η-sensitivities `G` only through a matrix: FOCEI's
//! `H̃ = B + Σ_j α_j·G_jG_jᵀ`, FOCE's `I + S` with `S = LᵀGᵀD⁻¹GL`. Recorded entry by entry, that
//! is `O(n_obs·N²) + O(N³)` instructions to record, compile and reverse for `N` random effects.
//! Its derivative is known, though:
//!
//! ```text
//! ∂(½·log|H̃|)/∂H̃ = ½·H̃⁻¹  ⇒  α_j: ½·G_jᵀH̃⁻¹G_j,  G_j: α_j·H̃⁻¹G_j,  B: ½·H̃⁻¹
//! ```
//!
//! So the plan (`kernel::kernel_run`) holds only the scalars the rows, the prior and a
//! non-Gaussian term give (`α`, `B`, …: [`RowParts`], [`MarginalRows`]), the matrix step runs
//! once natively, and its derivatives seed the plan's reverse. `(∇_η l)_o = q_o + Σ_j s_j·G_jo`
//! needs no matrix at all: `s` and `q` are the plan's outputs, `G_jo` their seeds.
//!
//! A residual covariance `R` that couples rows adds matrix steps of its own (`coupled`): the plan
//! then gives its rows' variances and loadings. A model without random effects has no matrix step
//! and is recorded whole ([`objective`]).
use super::*;
use crate::math::PortableMath;
use crate::parser::model_parser::rhs_regcode::kernel_jit::Tr;
use crate::sens::focei_kernel::{
    exact_row_parts, foce_rows, focei_row_parts, frozen_grad_parts, GradParts, MarginalRows,
    NonGauss, RowParts,
};
use coupled::{Coupled, CoupledBar};
use kernel::Leaf;

/// The objective's inputs at one point.
pub(super) struct ObjectiveAt<'a> {
    pub ctx: &'a LikCtx<'a>,
    pub so: &'a StackedOmega,
    pub pv: &'a ParT<f64>,
    pub interaction: bool,
    /// The prediction rows (an SDE subject's variance rows after them) and their `G`.
    pub f: &'a [f64],
    pub g: &'a dyn Fn(usize, usize) -> f64,
    pub eta: &'a [f64],
    /// FOCE's population prediction, where the variance reads it.
    pub fpop: Option<&'a [f64]>,
    pub ng: Option<&'a NgJets>,
}

/// `F`, `∇_η l` and their adjoints. A lane is `0` (`F`) or `1 + o` (`(∇_η l)_o`).
pub(super) struct ObjectiveRun {
    pub value: f64,
    pub grad_l: Vec<f64>,
    pub f: Vec<Leaf>,
    pub fpop: Option<Vec<Leaf>>,
    pub eta: Vec<Leaf>,
    pub pr: ParT<Leaf>,
    pub om: Vec<Leaf>,
    pub ng: Option<NonGauss<Leaf>>,
    /// Per lane, the adjoint of every leaf above.
    pub base: Vec<Vec<f64>>,
    /// `∂F/∂G_jk`, row after row.
    pub g_bar: Vec<f64>,
    /// `∂(∇_η l)_o/∂G_jk = s_j` at `k = o`, else zero.
    pub s: Vec<f64>,
}

/// The lower-triangle entries of `H̃` that `B` can fill: pairs of random effects one Ω block, one
/// density group or the non-Gaussian term joins.
fn base_entries(
    ctx: &LikCtx, so: &StackedOmega, n: usize, ng: Option<&NgJets>,
) -> Vec<(usize, usize)> {
    let mut root: Vec<usize> = (0..n).collect();
    let mut join = |a: usize, b: usize| {
        let (ra, rb) = (root[a], root[b]);
        root.iter_mut().filter(|r| **r == rb).for_each(|r| *r = ra);
    };
    for &(i, j) in so.placed.iter().flat_map(|p| &p.1) {
        join(i, j);
    }
    for d in ctx.densities.iter() {
        d.etas.windows(2).for_each(|w| join(w[0], w[1]));
    }
    (1..ng.map_or(0, |j| j.g.len())).for_each(|k| join(0, k));
    (0..n).flat_map(|a| (0..=a).map(move |b| (a, b))).filter(|&(a, b)| root[a] == root[b]).collect()
}

/// The matrix step: its value, its derivatives at the plan's outputs that feed it (in their
/// order) and at `G`.
pub(super) struct MatrixStep {
    pub(super) value: f64,
    pub(super) seeds: Vec<f64>,
    pub(super) g_bar: Vec<f64>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `H` of [`RowParts`] factored, from its outputs `[α, β, γ, B's entries]`.
struct Factored<'a> {
    x: &'a [f64],
    g: &'a [f64],
    n: usize,
    n_obs: usize,
    /// The RUV random effect, where `β` is given.
    rr: Option<usize>,
    entries: &'a [(usize, usize)],
    chol: nalgebra::Cholesky<f64, nalgebra::Dyn>,
}

/// `h += w·v·vᵀ`, the lower triangle, column by column (`DMatrix` is column-major).
fn add_outer(h: &mut DMatrix<f64>, w: f64, v: &[f64]) {
    let n = v.len();
    if w == 0.0 {
        return;
    }
    for (b, &vb) in v.iter().enumerate().filter(|(_, &vb)| vb != 0.0) {
        let wb = w * vb;
        let col = &mut h.as_mut_slice()[b * n..(b + 1) * n];
        col[b..].iter_mut().zip(&v[b..]).for_each(|(c, &va)| *c += wb * va);
    }
}

impl<'a> Factored<'a> {
    /// `extra` is added to `B`. `None` where `H` is not positive definite.
    fn new(
        x: &'a [f64], g: &'a [f64], n: usize, n_obs: usize, rr: Option<usize>,
        entries: &'a [(usize, usize)], extra: Option<&DMatrix<f64>>,
    ) -> Option<Self> {
        let (rows, base) = x.split_at(x.len() - entries.len());
        let rr = rr.filter(|_| rows.len() > n_obs);
        let mut h = extra.cloned().unwrap_or_else(|| DMatrix::zeros(n, n));
        for (&(a, b), &v) in entries.iter().zip(base) {
            h[(a, b)] += v;
        }
        for (j, &al) in rows[..n_obs].iter().enumerate() {
            add_outer(&mut h, al, &g[j * n..(j + 1) * n]);
        }
        if let Some(r) = rr {
            let gamma = rows.get(2 * n_obs..).unwrap_or(&[]);
            let mut own = vec![0.0; n];
            for (j, &be) in rows[n_obs..2 * n_obs].iter().enumerate() {
                own.copy_from_slice(&g[j * n..(j + 1) * n]);
                if let Some(&ga) = gamma.get(j) {
                    own[r] = 0.0;
                    add_outer(&mut h, ga, &own);
                }
                for (k, &gk) in own.iter().enumerate() {
                    h[(r.max(k), r.min(k))] += be * gk * if k == r { 2.0 } else { 1.0 };
                }
            }
        }
        Some(Factored { x, g, n, n_obs, rr, entries, chol: h.cholesky()? })
    }

    fn half_log_det(&self) -> f64 {
        (0..self.n).map(|k| self.chol.l_dirty()[(k, k)].pln()).sum()
    }

    /// `∂(½·log|H|)/∂H`.
    fn log_det_bar(&self) -> DMatrix<f64> {
        self.chol.inverse() * 0.5
    }

    /// The symmetric adjoint of `H` for the adjoint `l_bar` of its factor `L` (lower triangle):
    /// `½·L⁻ᵀ(P + Pᵀ)L⁻¹`, `P` the lower triangle of `LᵀL̄` with its diagonal halved.
    fn factor_bar(&self, l_bar: &DMatrix<f64>) -> Option<DMatrix<f64>> {
        let l = self.chol.l();
        let m = l.tr_mul(l_bar);
        let s = DMatrix::from_fn(self.n, self.n, |a, b| 0.5 * m[(a.max(b), a.min(b))]);
        let left = l.tr_solve_lower_triangular(&s)?;
        Some(l.tr_solve_lower_triangular(&left.transpose())?)
    }

    /// The symmetric adjoint `h_bar` of `H` at the outputs `x` and at `G`.
    fn pull_back(&self, h_bar: &DMatrix<f64>) -> (Vec<f64>, Vec<f64>) {
        let n = self.n;
        let col = |k: usize| &h_bar.as_slice()[k * n..(k + 1) * n];
        let (n_obs, n_rows) = (self.n_obs, self.x.len() - self.entries.len());
        let mut seeds = vec![0.0; n_rows];
        let mut g_bar = vec![0.0; self.g.len()];
        for j in 0..n_obs {
            let gj = &self.g[j * n..(j + 1) * n];
            let mut p: Vec<f64> = (0..n).map(|k| dot(col(k), gj)).collect();
            seeds[j] = dot(&p, gj);
            let bar = &mut g_bar[j * n..(j + 1) * n];
            bar.iter_mut().zip(&p).for_each(|(b, &pk)| *b = 2.0 * self.x[j] * pk);
            let Some(r) = self.rr else { continue };
            // `p = H̄·G°`, and `G°`'s adjoint, whose entry `r` is dropped where `G°` has none.
            let gamma = (n_rows > 2 * n_obs).then(|| self.x[2 * n_obs + j]);
            if gamma.is_some() {
                p.iter_mut().zip(col(r)).for_each(|(pk, &hk)| *pk -= hk * gj[r]);
                seeds[2 * n_obs + j] = dot(&p, gj) - p[r] * gj[r];
            }
            seeds[n_obs + j] = 2.0 * p[r];
            let (be, ga) = (self.x[n_obs + j], gamma.unwrap_or(0.0));
            for k in (0..n).filter(|&k| gamma.is_none() || k != r) {
                bar[k] += 2.0 * (be * col(r)[k] + ga * p[k]);
            }
        }
        seeds.extend(self.entries.iter().map(|&e| lower_bar(h_bar, e)));
        (seeds, g_bar)
    }
}

/// The adjoint of one lower-triangle entry of a symmetric matrix that also fills its mirror.
fn lower_bar(h_bar: &DMatrix<f64>, (a, b): (usize, usize)) -> f64 {
    h_bar[(a, b)] * if a == b { 1.0 } else { 2.0 }
}

/// `½·log|H̃|` from the outputs `[α, β, γ, B's entries]`.
fn conditional_step(
    x: &[f64], g: &[f64], n: usize, n_obs: usize, rr: Option<usize>, entries: &[(usize, usize)],
) -> Option<MatrixStep> {
    let h = Factored::new(x, g, n, n_obs, rr, entries, None)?;
    let (seeds, g_bar) = h.pull_back(&h.log_det_bar());
    Some(MatrixStep { value: h.half_log_det(), seeds, g_bar })
}

/// `½·(min_w ‖w‖² + ‖D^-½(res − lg·w)‖² + log|I + S|)` from the outputs `[R⁰_jj, res_j]` of the
/// quantified rows, `lg = GL` their rows; the derivative at `lg` in `g_bar`. The rows are rotated
/// into the triangular factor of `I + S` (#2988), so nothing large is subtracted at any `S`, and
/// the derivatives are those of the least-squares form: `w` is its minimiser, so it contributes
/// none of its own.
pub(super) fn marginal_step(x: &[f64], lg: &[f64], n: usize) -> Option<MatrixStep> {
    let nq = x.len() / 2;
    let (rdiag, res) = x.split_at(nq);
    let row = |i: usize| &lg[i * n..(i + 1) * n];
    // Upper triangular `R` with `RᵀR = I + S`, and `z = Qᵀ·rhs`.
    let mut r = vec![0.0; n * n];
    (0..n).for_each(|k| r[k * n + k] = 1.0);
    let mut z = vec![0.0; n];
    let mut quad = 0.0;
    let mut v = vec![0.0; n];
    for i in 0..nq {
        let w = 1.0 / rdiag[i].sqrt();
        v.iter_mut().zip(row(i)).for_each(|(v, &x)| *v = x * w);
        let mut t = res[i] * w;
        for k in 0..n {
            if v[k] == 0.0 {
                continue;
            }
            let rk = &mut r[k * n..(k + 1) * n];
            let h = (rk[k] * rk[k] + v[k] * v[k]).sqrt();
            let (cs, sn) = (rk[k] / h, v[k] / h);
            rk[k] = h;
            for (a, b) in rk[k + 1..].iter_mut().zip(&mut v[k + 1..]) {
                (*a, *b) = (cs * *a + sn * *b, cs * *b - sn * *a);
            }
            (z[k], t) = (cs * z[k] + sn * t, cs * t - sn * z[k]);
        }
        quad += t * t;
    }
    let log_det: f64 = (0..n).map(|k| 2.0 * r[k * n + k].pln()).sum();
    let value = 0.5 * (quad + log_det);
    if !value.is_finite() {
        return None;
    }
    let back = |b: &mut [f64]| {
        for k in (0..n).rev() {
            let s = dot(&r[k * n + k + 1..(k + 1) * n], &b[k + 1..]);
            b[k] = (b[k] - s) / r[k * n + k];
        }
    };
    let mut w = z;
    back(&mut w);
    let (mut rd_bar, mut res_bar) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    let mut g_bar = vec![0.0; nq * n];
    for i in 0..nq {
        // `h = (I + S)⁻¹·lg_i`.
        let mut h = row(i).to_vec();
        for k in 0..n {
            h[k] /= r[k * n + k];
            let hk = h[k];
            h[k + 1..]
                .iter_mut()
                .zip(&r[k * n + k + 1..(k + 1) * n])
                .for_each(|(b, a)| *b -= hk * a);
        }
        back(&mut h);
        let iv = 1.0 / rdiag[i];
        let e = res[i] - dot(row(i), &w);
        rd_bar.push(-0.5 * iv * iv * (e * e + dot(row(i), &h)));
        res_bar.push(iv * e);
        for (k, b) in g_bar[i * n..(i + 1) * n].iter_mut().enumerate() {
            *b = iv * (h[k] - e * w[k]);
        }
    }
    rd_bar.extend(res_bar);
    Some(MatrixStep { value, seeds: rd_bar, g_bar })
}

/// What FOCE's marginal reads of `G`: per row the linearised mean `f₀_j = f_j − G_j·η` and
/// `lg_j = LᵀG_j` (a FREM row's `G_j` its unit column).
struct Linearised {
    f0: Vec<f64>,
    lg: Vec<f64>,
    /// `L`'s nonzero entries `(r, c)`.
    l: Vec<(usize, usize)>,
}

impl Linearised {
    fn new(at: &ObjectiveAt<'_>, g: &[f64], n_obs: usize) -> Self {
        let n = at.eta.len();
        let chol = &at.pv.omega.chol;
        let l: Vec<(usize, usize)> = (0..n)
            .flat_map(|r| (0..=r).map(move |c| (r, c)))
            .filter(|&(r, c)| chol[r][c] != 0.0)
            .collect();
        let mut lg = vec![0.0; n_obs * n];
        for (j, out) in lg.chunks_exact_mut(n.max(1)).enumerate() {
            l.iter().for_each(|&(r, c)| out[c] += chol[r][c] * g[j * n + r]);
        }
        let f0 = (0..n_obs).map(|j| at.f[j] - dot(&g[j * n..(j + 1) * n], at.eta)).collect();
        Linearised { f0, lg, l }
    }

    /// Takes `run.g_bar`, the adjoint of `lg` over the quantified rows, and the plan's at the
    /// leaves `f₀` and `G_jΩG_jᵀ` back to `f`, `η`, `G` and `L`.
    fn pull_back(
        &self, at: &ObjectiveAt<'_>, g: &[f64], quant: &[usize],
        (f0, var): &(Vec<Leaf>, Vec<Leaf>), run: &mut ObjectiveRun,
    ) {
        let (n, n_obs) = (at.eta.len(), f0.len());
        let bar = &mut run.base[0];
        let mut lg_bar = vec![0.0; n_obs * n];
        for (i, &j) in quant.iter().enumerate() {
            lg_bar[j * n..(j + 1) * n].copy_from_slice(&run.g_bar[i * n..(i + 1) * n]);
        }
        run.g_bar.fill(0.0);
        let chol = &at.pv.omega.chol;
        let mut l_bar = vec![0.0; n * n];
        for j in 0..n_obs {
            let (gj, lb) = (&g[j * n..(j + 1) * n], &mut lg_bar[j * n..(j + 1) * n]);
            let v = var[j].adj(bar);
            lb.iter_mut().zip(&self.lg[j * n..(j + 1) * n]).for_each(|(b, x)| *b += 2.0 * v * x);
            let gb = &mut run.g_bar[j * n..(j + 1) * n];
            for &(r, c) in &self.l {
                gb[r] += chol[r][c] * lb[c];
                l_bar[r * n + c] += gj[r] * lb[c];
            }
            let fb = f0[j].adj(bar);
            for k in 0..n {
                gb[k] -= fb * at.eta[k];
                add_adj(bar, run.eta[k], -fb * gj[k]);
            }
            add_adj(bar, run.f[j], fb);
            if at.ctx.frem_row(j).is_some() {
                gb.fill(0.0);
            }
        }
        // `L`'s zeros too: an entry at zero still has a derivative.
        for ((_, at_l, _), &leaf) in at.so.placed.iter().zip(&run.om) {
            for &(r, c) in at_l {
                let d = if chol[r][c] != 0.0 {
                    l_bar[r * n + c]
                } else {
                    (0..n_obs).map(|j| g[j * n + r] * lg_bar[j * n + c]).sum()
                };
                add_adj(bar, leaf, d);
            }
        }
    }
}

/// Where a coupling `R` is taken: the predictions, the random effect on the residual scale (or
/// FOCE's `R⁰`, which has none), and the slopes of its rows.
#[derive(Clone, Copy, PartialEq)]
struct CoupledRows {
    /// At `η`'s own predictions and residual scale, else at FOCE's population point.
    live: bool,
    slopes: bool,
}

impl CoupledRows {
    fn len(self, c: &Coupled) -> usize {
        c.len() * if self.slopes { 2 } else { 1 }
    }

    /// The rows' values (then slopes) at the predictions `f`.
    fn record(self, ctx: &LikCtx, rows: &[usize], f: &[Tr], eta: &[Tr], p: &ParT<Tr>) -> Vec<Tr> {
        let mut out = Vec::new();
        let mut slopes = Vec::new();
        for &j in rows {
            for d in ctx.covariance_row(j, f[j], self.live.then_some(eta), p) {
                out.push(d.v);
                slopes.push(d.g[0]);
            }
        }
        if self.slopes {
            out.extend(slopes);
        }
        out
    }
}

/// Adds a coupling `R`'s adjoints at the residuals and the correlation parameters to a lane.
fn add_coupled(bar: &mut [f64], f: &[Leaf], pr: &ParT<Leaf>, c: &CoupledBar) {
    f.iter().zip(&c.res).for_each(|(&l, &d)| add_adj(bar, l, -d));
    pr.rho.iter().chain(&pr.serial_rho).zip(&c.rho).for_each(|(&l, &d)| add_adj(bar, l, d));
}

/// Runs the objective's plan at `at` and reverses it: `F` alone, and with `grad_l` every
/// `(∇_η l)_o` too. `kind` keeps the callers' plans apart. `None` outside the objective's domain
/// (a variance or `H̃` that is not positive definite, or a variance whose prediction is missing).
pub(super) fn objective_run(
    kind: u8, model: &CompiledModel, subject: &Subject, at: &ObjectiveAt<'_>, grad_l: bool,
) -> Option<ObjectiveRun> {
    if crate::stats::likelihood::variance_preds_missing(model, subject, at.fpop) {
        return None;
    }
    let (n, n_rows, n_obs) = (at.eta.len(), at.f.len(), subject.observations.len());
    let ctx = at.ctx;
    let grad_l = grad_l && n > 0;
    let mut inp = kernel::Inputs::default();
    let f: Vec<Leaf> = at.f.iter().map(|&v| inp.leaf(v)).collect();
    let fpop: Option<Vec<Leaf>> = at.fpop.map(|v| v.iter().map(|&x| inp.leaf(x)).collect());
    let eta: Vec<Leaf> = at.eta.iter().map(|&v| inp.leaf(v)).collect();
    let (pr, om) = param_leaves(at.pv, at.so, &mut inp);
    // The non-Gaussian term's value, η-gradient and (symmetric, one input per k ≥ l) η-Hessian
    // as inputs; their θ-derivatives are contracted with the adjoints by the caller.
    let ng = at.ng.map(|j| ng_leaves(n, j, &mut inp));
    let mut run = ObjectiveRun {
        value: 0.0,
        grad_l: Vec::new(),
        f,
        fpop,
        eta,
        pr,
        om,
        ng,
        base: Vec::new(),
        g_bar: Vec::new(),
        s: Vec::new(),
    };
    #[cfg(any(test, feature = "test-support"))]
    let whole = WHOLE_KERNEL.with(|c| c.get());
    #[cfg(not(any(test, feature = "test-support")))]
    let whole = false;
    // FOCE integrates η out of the linearised model; beside a non-Gaussian term or a density
    // production scores the conditional form under either interaction setting.
    let marginal = !at.interaction && at.ng.is_none() && ctx.densities.is_empty();
    // No fit integrates out censored rows of a correlated residual: FOCE refuses them.
    if marginal && ctx.joint() {
        return None;
    }
    // Without random effects there is no matrix step to take out. `coupled`'s closed form has no
    // row for an SDE's filter variance: such a coupled subject is recorded whole.
    // The censored rows of a correlated residual are one term in all of them, recorded with it.
    if whole || n == 0 || (ctx.sde && ctx.couples()) || ctx.joint() {
        return recorded_whole(kind, model, subject, at, grad_l, inp, run);
    }
    let mut g = vec![0.0; n_rows * n];
    for (j, row) in g.chunks_exact_mut(n.max(1)).enumerate() {
        match ctx.frem_row(j).filter(|_| j < n_obs) {
            // A FREM row's `G` enters neither form: its unit column does, FOCE's here.
            Some((_, e, _)) => row[e] = 1.0,
            None => row.iter_mut().enumerate().for_each(|(k, x)| *x = (at.g)(j, k)),
        }
    }
    let lin = marginal.then(|| Linearised::new(at, &g, n_obs));
    let lin_leaves = lin.as_ref().map(|l| {
        let f0: Vec<Leaf> = l.f0.iter().map(|&v| inp.leaf(v)).collect();
        let var: Vec<Leaf> = (0..n_obs)
            .map(|j| {
                let lg = &l.lg[j * n..(j + 1) * n];
                if ctx.marginal_censored(j) {
                    inp.leaf(dot(lg, lg))
                } else {
                    Leaf::c(0.0)
                }
            })
            .collect();
        (f0, var)
    });
    let entries = if marginal { Vec::new() } else { base_entries(ctx, at.so, n, at.ng) };
    let rr = model.residual_error_eta;
    // The marginal keeps a coupling covariance also beside censored rows; `∇_η l` does not.
    let couples = if marginal { ctx.couples() } else { ctx.dense() };
    if marginal && couples && (0..n_obs).any(|j| ctx.frem_row(j).is_some()) {
        return None;
    }
    let coupled = match couples {
        true => Some(Coupled::new(ctx, at.pv, |j| {
            !ctx.marginal_censored(j) && ctx.frem_row(j).is_none()
        })?),
        false => None,
    };
    let quant: Vec<usize> = (0..n_obs)
        .filter(|&j| !ctx.marginal_censored(j) && !(couples && ctx.frem_row(j).is_some()))
        .collect();
    let rows_f = CoupledRows { live: !marginal, slopes: at.interaction };
    let rows_l = CoupledRows { live: at.fpop.is_none(), slopes: at.fpop.is_none() };
    let n_ruv = if at.interaction && rr.is_some() { 2 * n_obs } else { 0 };
    // The outputs: `F`'s scalar part, the matrix step's inputs, then `s` (or the rows it is
    // computed from, where they are not `F`'s) and `q`.
    let n_step = match &coupled {
        Some(c) => rows_f.len(c) + if marginal { quant.len() } else { entries.len() },
        None if marginal => 2 * quant.len(),
        None => n_obs + n_ruv + entries.len(),
    };
    let coupled_l = coupled.as_ref().filter(|_| ctx.dense());
    let n_s = match coupled_l {
        Some(_) if rows_l == rows_f => 0,
        Some(c) => rows_l.len(c),
        None => n_rows,
    };
    let n_out = 1 + n_step + if grad_l { n_s + n } else { 0 };
    let variant = kernel::variant_of(&(
        kind,
        at.interaction,
        n,
        run.fpop.is_some(),
        at.ng.map(|j| j.g.len()),
        &at.so.placed.iter().map(|p| &p.1).collect::<Vec<_>>(),
        grad_l,
        (couples, coupled_l.is_some()),
    ));
    let f64l = crate::sens::num::vm::Layout::F64;
    let kr = kernel::kernel_run(model, subject, variant, f64l, &inp.vals, n_out, &|lv| {
        let trs = |v: &[Leaf]| -> Vec<Tr> { v.iter().map(|l| l.tr(lv)).collect() };
        let (f, e) = (trs(&run.f), trs(&run.eta));
        let p0 = run.fpop.as_deref().map(trs);
        let p = param_tr(model, subject, &run.pr, lv)?;
        let ng = run.ng.as_ref().map(|j| ng_tr(j, lv));
        let mut out = Vec::with_capacity(n_out);
        let conditional = match &lin_leaves {
            Some((f0, var)) => {
                let (f0, var) = (trs(f0), trs(var));
                let MarginalRows { half_logs, rdiag, res, .. } =
                    foce_rows(ctx, &f, &f0, &|j| var[j], p0.as_deref(), couples, &e, &p)?;
                out.push(half_logs);
                out.extend(match couples {
                    true => rows_f.record(ctx, &quant, p0.as_ref().unwrap_or(&f0), &e, &p),
                    false => rdiag,
                });
                out.extend(res);
                None
            }
            None if couples => {
                let RowParts { f0, base, grad, .. } =
                    focei_row_parts(ctx, &f, &e, &p, ng.as_ref(), rows_f.slopes)?;
                out.push(f0);
                out.extend(rows_f.record(ctx, &quant, &f, &e, &p));
                out.extend(listed(&base, &entries)?);
                Some(grad)
            }
            None => {
                let RowParts { f0, base, alpha, beta, gamma, grad } =
                    focei_row_parts(ctx, &f, &e, &p, ng.as_ref(), at.interaction)?;
                let base = listed(&base, &entries)?;
                out.push(f0);
                out.extend(alpha.into_iter().chain(beta).chain(gamma));
                out.extend(base);
                Some(grad)
            }
        };
        if grad_l && coupled_l.is_some() {
            if rows_l != rows_f {
                out.extend(rows_l.record(ctx, &quant, p0.as_ref().unwrap_or(&f), &e, &p));
            }
            let own = match (&p0, conditional) {
                (Some(fz), _) => frozen_grad_parts(ctx, &f, &e, &p, fz)?,
                (None, Some(grad)) => grad,
                (None, None) => focei_row_parts(ctx, &f, &e, &p, None, true)?.grad,
            };
            out.extend(own.q);
        } else if grad_l {
            let GradParts { s, q } = match (&p0, conditional) {
                // FOCE's EBE is the frozen-variance objective's stationary point (#1722).
                (Some(fz), _) => {
                    let mut gp = frozen_grad_parts(ctx, &f, &e, &p, fz)?;
                    if let Some(j) = &ng {
                        gp.q.iter_mut().zip(&j.g).for_each(|(q, &x)| *q = *q + x);
                    }
                    gp
                }
                (None, Some(grad)) => grad,
                (None, None) => focei_row_parts(ctx, &f, &e, &p, None, true)?.grad,
            };
            out.extend(s.into_iter().chain(q));
        }
        Some(out)
    })?;
    #[cfg(any(test, feature = "test-support"))]
    PLAN_INSTRUCTIONS.with(|c| c.set(kr.plan().n_insts()));
    let vals: Vec<f64> = (1..=n_step).map(|o| kr.value(o)).collect();
    // The residuals a coupling `R` reads: the marginal's for `F`, the predictions' for `∇_η l`.
    let y = &subject.observations;
    let res: Vec<f64> = (0..n_obs).map(|j| y[j] - at.f[j]).collect();
    let mut marginal_res = Vec::new();
    if let (Some(c), true) = (&coupled, marginal) {
        marginal_res = vec![0.0; n_obs];
        quant.iter().zip(&vals[c.len()..]).for_each(|(&j, &r)| marginal_res[j] = r);
    }
    let coupled_at = match &coupled {
        Some(c) => Some(c.at(&vals[..rows_f.len(c)], if marginal { &marginal_res } else { &res })?),
        None => None,
    };
    let mut coupled_bar = None;
    let step = match (&lin, &coupled_at) {
        (Some(l), Some(r)) => {
            let (value, mut bar, lg_bar) = r.marginal(&l.lg, n)?;
            let mut seeds = std::mem::take(&mut bar.x);
            seeds.extend(quant.iter().map(|&j| bar.res[j]));
            bar.res.clear();
            coupled_bar = Some(bar);
            let g_bar = quant.iter().flat_map(|&j| &lg_bar[j * n..(j + 1) * n]).copied().collect();
            MatrixStep { value, seeds, g_bar }
        }
        (None, Some(r)) => {
            let h = Factored::new(
                &vals[vals.len() - entries.len()..],
                &g,
                n,
                0,
                None,
                &entries,
                Some(&r.curvature(&g, n, rr)),
            )?;
            let h_bar = h.log_det_bar();
            let (mut bar, g_bar) = r.curvature_bar(&h_bar, 1.0, &g, rr);
            let mut seeds = std::mem::take(&mut bar.x);
            seeds.extend(h.pull_back(&h_bar).0);
            coupled_bar = Some(bar);
            MatrixStep { value: r.data() + h.half_log_det(), seeds, g_bar }
        }
        (Some(l), None) => {
            let rows: Vec<f64> =
                quant.iter().flat_map(|&j| l.lg[j * n..(j + 1) * n].iter().copied()).collect();
            marginal_step(&vals, &rows, n)?
        }
        (None, None) => conditional_step(&vals, &g, n, n_obs, rr, &entries)?,
    };
    run.value = kr.value(0) + step.value;
    let keep: Vec<usize> = (0..=n_step).collect();
    let seed: Vec<f64> = std::iter::once(1.0).chain(step.seeds).collect();
    // With no other outputs the plan is its own cut.
    run.base =
        if grad_l { kr.reverse_values_of(&keep, &[seed])? } else { kr.reverse_values(&[seed])? };
    if let Some(bar) = &coupled_bar {
        add_coupled(&mut run.base[0], &run.f, &run.pr, bar);
    }
    run.g_bar = step.g_bar;
    run.g_bar.resize(n_rows * n, 0.0);
    if let (Some(l), Some(leaves)) = (&lin, &lin_leaves) {
        l.pull_back(at, &g, &quant, leaves, &mut run);
    }
    let first = 1 + n_step;
    if let (true, Some(c)) = (grad_l, coupled_l) {
        let own: Vec<f64> = (first..first + n_s).map(|o| kr.value(o)).collect();
        let (r, first_x) = match coupled_at {
            Some(r) if n_s == 0 => (r.with_residuals(&res), 1),
            _ => (c.at(&own, &res)?, first),
        };
        let on_scale = |o: usize| if rr == Some(o) { 1.0 } else { 0.0 };
        let (s, scale) = r.grad_l();
        run.grad_l = (0..n)
            .map(|o| {
                let rows: f64 = (0..n_obs).map(|j| s[j] * g[j * n + o]).sum();
                kr.value(first + n_s + o) + rows + on_scale(o) * scale
            })
            .collect();
        run.s = s;
        let live = if rows_l.live { 1.0 } else { 0.0 };
        let bars: Vec<CoupledBar> =
            (0..n).map(|o| r.grad_l_bar(|j| g[j * n + o], live * on_scale(o))).collect();
        let keep: Vec<usize> =
            (first_x..first_x + rows_l.len(c)).chain(first + n_s..n_out).collect();
        let seeds: Vec<Vec<f64>> = (bars.iter().enumerate())
            .map(|(o, b)| {
                let q = (0..n).map(|k| if k == o { 1.0 } else { 0.0 });
                b.x.iter().copied().chain(q).collect()
            })
            .collect();
        let mut lanes = kr.reverse_values_of(&keep, &seeds)?;
        lanes.iter_mut().zip(&bars).for_each(|(l, b)| add_coupled(l, &run.f, &run.pr, b));
        run.base.extend(lanes);
    } else if grad_l {
        run.s = (0..n_rows).map(|j| kr.value(first + j)).collect();
        let q = |o: usize| kr.value(first + n_rows + o);
        // A FREM row's `s` is zero, so its unit column adds nothing.
        run.grad_l = (0..n)
            .map(|o| q(o) + (0..n_rows).map(|j| run.s[j] * g[j * n + o]).sum::<f64>())
            .collect();
        run.base.extend(grad_l_rows(&kr, first, &g, n_rows, n)?);
    }
    Some(run)
}

/// `B`'s listed entries; `None` where another one is nonzero, which would be lost.
fn listed(base: &[Vec<Tr>], entries: &[(usize, usize)]) -> Option<Vec<Tr>> {
    let lost = (0..base.len()).any(|a| {
        (0..=a).any(|b| base[a][b].recorded() != 0.0 && entries.binary_search(&(a, b)).is_err())
    });
    debug_assert!(!lost, "`base_entries` misses an entry of `B`");
    (!lost).then(|| entries.iter().map(|&(a, b)| base[a][b]).collect())
}

/// Every `(∇_η l)_o`'s adjoint at the leaves, from the outputs `s`, `q` at `first..` of `kr`.
fn grad_l_rows(
    kr: &kernel::KernelRun, first: usize, g: &[f64], n_rows: usize, n: usize,
) -> Option<Vec<Vec<f64>>> {
    let keep: Vec<usize> = (first..first + n_rows + n).collect();
    let seeds: Vec<Vec<f64>> = (0..n)
        .map(|o| {
            let q = (0..n).map(|k| if k == o { 1.0 } else { 0.0 });
            (0..n_rows).map(|j| g[j * n + o]).chain(q).collect()
        })
        .collect();
    kr.reverse_values_of(&keep, &seeds)
}

/// `∇_η l`'s adjoints at the predictions and η (no non-Gaussian term), a row at a time.
pub(super) struct RowGradient {
    pub f: Vec<Leaf>,
    pub eta: Vec<Leaf>,
    /// Per component `o`, the adjoint of every leaf at fixed `G`.
    pub base: Vec<Vec<f64>>,
    /// Per row, its weight on `G_o`.
    pub s: Vec<f64>,
}

/// [`RowGradient`] at the predictions `p1`; `None` for a residual covariance that couples rows.
pub(super) fn row_gradient_adjoints(
    model: &CompiledModel, subject: &Subject, ctx: &LikCtx, so: &StackedOmega, pv: &ParT<f64>,
    p1: &PredLanes<&[f64]>, eta: &[f64],
) -> Option<RowGradient> {
    #[cfg(any(test, feature = "test-support"))]
    if WHOLE_KERNEL.with(|c| c.get()) {
        return None;
    }
    if ctx.dense() {
        return None;
    }
    let (n, n_rows) = (eta.len(), p1.rows());
    let mut inp = kernel::Inputs::default();
    let (pr, _) = param_leaves(pv, so, &mut inp);
    let f: Vec<Leaf> = (0..n_rows).map(|j| inp.leaf(p1.v(j))).collect();
    let eta: Vec<Leaf> = eta.iter().map(|&v| inp.leaf(v)).collect();
    let placed = so.placed.iter().map(|p| &p.1).collect::<Vec<_>>();
    let variant = kernel::variant_of(&(11u8, n_rows, n, &placed));
    let f64l = crate::sens::num::vm::Layout::F64;
    let kr = kernel::kernel_run(model, subject, variant, f64l, &inp.vals, n_rows + n, &|lv| {
        let trs = |v: &[Leaf]| -> Vec<Tr> { v.iter().map(|l| l.tr(lv)).collect() };
        let p = param_tr(model, subject, &pr, lv)?;
        let grad = focei_row_parts(ctx, &trs(&f), &trs(&eta), &p, None, true)?.grad;
        Some(grad.s.into_iter().chain(grad.q).collect())
    })?;
    let g: Vec<f64> = (0..n_rows * n).map(|i| p1.g(i / n, i % n)).collect();
    let base = grad_l_rows(&kr, 0, &g, n_rows, n)?;
    let s = (0..n_rows).map(|j| kr.value(j)).collect();
    Some(RowGradient { f, eta, base, s })
}

/// The quadrature anchor's `H_a`, `A`'s part off the grid and `∇_η l`, with the matrix algebra in
/// closed form as [`objective_run`]'s.
pub(super) struct AnchorRun<'a> {
    kr: kernel::KernelRun,
    h: Factored<'a>,
    c_leaves: &'a [Leaf],
    /// `A`'s part off the grid, and `∇_η l`.
    pub value: f64,
    pub grad_l: Vec<f64>,
    /// `(∇_η l)_o`'s weight of each row's `G_o`.
    pub s: Vec<f64>,
    /// Per lane (`A`'s part off the grid, then each `(∇_η l)_o`) the adjoint of every leaf.
    pub base: Vec<Vec<f64>>,
    /// `A`'s adjoint of `G`, row after row.
    pub g_bar: Vec<f64>,
}

/// What [`anchor_run`] records: the leaves (`inp`'s) and the subject.
pub(super) struct AnchorAt<'a> {
    pub ctx: &'a LikCtx<'a>,
    pub so: &'a StackedOmega,
    pub inp: &'a kernel::Inputs,
    pub pr: &'a ParT<Leaf>,
    pub f: &'a [Leaf],
    pub eta: &'a [Leaf],
    pub ng: Option<(&'a NgJets, &'a NonGauss<Leaf>)>,
    /// The exact Hessian (its `Q` part `C` given, its lower triangle the leaves `c_leaves`), else
    /// FOCEI's `H̃`.
    pub c: Option<(&'a DMatrix<f64>, &'a [Leaf])>,
    pub on_grid: bool,
}

/// The step's borrowed storage, the caller's.
#[derive(Default)]
pub(super) struct AnchorStore {
    x: Vec<f64>,
    entries: Vec<(usize, usize)>,
}

/// `None` where the recorded kernel must serve ([`crate::sens::focei_kernel::exact_row_parts`]'s
/// scope), or where `H_a` is not positive definite: the anchor's fallbacks (`factor_anchor`) are
/// the recorded kernel's.
pub(super) fn anchor_run<'a>(
    model: &CompiledModel, subject: &Subject, at: &AnchorAt<'a>, g: &'a [f64],
    store: &'a mut AnchorStore,
) -> Option<AnchorRun<'a>> {
    let ctx = at.ctx;
    #[cfg(any(test, feature = "test-support"))]
    if WHOLE_KERNEL.with(|c| c.get()) {
        return None;
    }
    let (n, n_rows, n_obs) = (at.eta.len(), at.f.len(), subject.observations.len());
    if n == 0 || ctx.dense() || (at.c.is_some() && ctx.sde) {
        return None;
    }
    let rr = model.residual_error_eta;
    store.entries = base_entries(ctx, at.so, n, at.ng.map(|j| j.0));
    let entries = &store.entries;
    let n_step = n_obs * rr.map_or(1, |_| if at.c.is_some() { 2 } else { 3 }) + entries.len();
    let n_out = 1 + n_step + n_rows + n;
    let variant = kernel::variant_of(&(
        10u8,
        at.c.is_some(),
        at.on_grid,
        n,
        at.ng.map(|j| j.0.g.len()),
        &at.so.placed.iter().map(|p| &p.1).collect::<Vec<_>>(),
    ));
    let f64l = crate::sens::num::vm::Layout::F64;
    let kr = kernel::kernel_run(model, subject, variant, f64l, &at.inp.vals, n_out, &|lv| {
        use crate::sens::num::PkNum;
        let trs = |v: &[Leaf]| -> Vec<Tr> { v.iter().map(|l| l.tr(lv)).collect() };
        let (f, e) = (trs(at.f), trs(at.eta));
        let p = param_tr(model, subject, at.pr, lv)?;
        let ng = at.ng.map(|j| ng_tr(j.1, lv));
        let RowParts { f0, base, alpha, beta, gamma, grad } = match at.c {
            Some(_) => exact_row_parts(ctx, &f, &e, &p, ng.as_ref())?,
            None => focei_row_parts(ctx, &f, &e, &p, ng.as_ref(), true)?,
        };
        // On a grid the nodes score `l`; the part off it is `A`'s constant and `½·log|H_a|`.
        let mut out = vec![if at.on_grid {
            Tr::from_f64(0.5 * n as f64 * std::f64::consts::PI.pln())
        } else {
            f0
        }];
        out.extend(alpha.into_iter().chain(beta).chain(gamma));
        out.extend(listed(&base, entries)?);
        out.extend(grad.s.into_iter().chain(grad.q));
        Some(out)
    })?;
    #[cfg(any(test, feature = "test-support"))]
    PLAN_INSTRUCTIONS.with(|c| c.set(kr.plan().n_insts()));
    store.x = (1..=n_step).map(|o| kr.value(o)).collect();
    let store = &*store;
    let h = Factored::new(&store.x, g, n, n_obs, rr, &store.entries, at.c.map(|c| c.0))?;
    let first = 1 + n_step;
    let s: Vec<f64> = (0..n_rows).map(|j| kr.value(first + j)).collect();
    let grad_l = (0..n)
        .map(|o| {
            kr.value(first + n_rows + o) + (0..n_rows).map(|j| s[j] * g[j * n + o]).sum::<f64>()
        })
        .collect();
    let mut run = AnchorRun {
        value: kr.value(0) + h.half_log_det(),
        grad_l,
        s,
        base: vec![vec![0.0; at.inp.vals.len()]],
        g_bar: vec![0.0; n_rows * n],
        c_leaves: at.c.map_or(&[], |c| c.1),
        kr,
        h,
    };
    run.add(1.0, &run.h.log_det_bar())?;
    run.base.extend(grad_l_rows(&run.kr, first, g, n_rows, n)?);
    Some(run)
}

impl AnchorRun<'_> {
    /// The anchor's Cholesky factor, its lower triangle row by row.
    pub fn factor(&self) -> Vec<f64> {
        let l = self.h.chol.l_dirty();
        (0..self.h.n).flat_map(|i| (0..=i).map(move |j| l[(i, j)])).collect()
    }

    /// Adds `A`'s adjoint `l_bar` of [`Self::factor`] to its adjoints.
    pub fn add_factor_adjoint(&mut self, l_bar: &[f64]) -> Option<()> {
        let n = self.h.n;
        let m =
            DMatrix::from_fn(
                n,
                n,
                |i, j| {
                    if j <= i {
                        l_bar[crate::sens::jet::tri(i, j)]
                    } else {
                        0.0
                    }
                },
            );
        let h_bar = self.h.factor_bar(&m)?;
        self.add(0.0, &h_bar)
    }

    /// Adds the adjoints of `value0·(output 0) + ⟨h_bar, H_a⟩` to `A`'s.
    fn add(&mut self, value0: f64, h_bar: &DMatrix<f64>) -> Option<()> {
        let (seeds, g_bar) = self.h.pull_back(h_bar);
        let keep: Vec<usize> = (0..=seeds.len()).collect();
        let seed: Vec<f64> = std::iter::once(value0).chain(seeds).collect();
        let row = self.kr.reverse_values_of(&keep, &[seed])?.pop()?;
        self.base[0].iter_mut().zip(&row).for_each(|(b, d)| *b += d);
        self.g_bar.iter_mut().zip(&g_bar).for_each(|(b, d)| *b += d);
        let pairs = (0..self.h.n).flat_map(|a| (0..=a).map(move |b| (a, b)));
        for (&leaf, e) in self.c_leaves.iter().zip(pairs) {
            add_adj(&mut self.base[0], leaf, lower_bar(h_bar, e));
        }
        Some(())
    }
}

fn add_adj(bar: &mut [f64], leaf: Leaf, d: f64) {
    if let Some(i) = leaf.i {
        bar[i as usize] += d;
    }
}

/// [`objective_run`] with everything on the plan, `G` its inputs: a model without random effects,
/// and the tests' oracle.
fn recorded_whole(
    kind: u8, model: &CompiledModel, subject: &Subject, at: &ObjectiveAt<'_>, grad_l: bool,
    mut inp: kernel::Inputs, mut run: ObjectiveRun,
) -> Option<ObjectiveRun> {
    let (n, n_rows) = (at.eta.len(), at.f.len());
    let gr: Vec<Vec<Leaf>> =
        (0..n_rows).map(|j| (0..n).map(|k| inp.leaf((at.g)(j, k))).collect()).collect();
    let n_out = 1 + if grad_l { n } else { 0 };
    let variant = kernel::variant_of(&(
        kind,
        "whole",
        at.interaction,
        n,
        run.fpop.is_some(),
        at.ng.map(|j| j.g.len()),
        &at.so.placed.iter().map(|p| &p.1).collect::<Vec<_>>(),
        grad_l,
    ));
    let f64l = crate::sens::num::vm::Layout::F64;
    let kr = kernel::kernel_run(model, subject, variant, f64l, &inp.vals, n_out, &|lv| {
        let trs = |v: &[Leaf]| -> Vec<Tr> { v.iter().map(|l| l.tr(lv)).collect() };
        let (f, e) = (trs(&run.f), trs(&run.eta));
        let g: Vec<Vec<Tr>> = gr.iter().map(|r| trs(r)).collect();
        let p0 = run.fpop.as_deref().map(trs);
        let p = param_tr(model, subject, &run.pr, lv)?;
        let (fv, lg) = match run.ng.as_ref() {
            Some(j) => {
                objective_ng(at.ctx, at.interaction, &f, &g, &e, p0.as_deref(), &ng_tr(j, lv), &p)?
            }
            None => objective(at.ctx, at.interaction, &f, &g, &e, p0.as_deref(), &p)?,
        };
        Some(std::iter::once(fv).chain(lg.into_iter().take(n_out - 1)).collect())
    })?;
    #[cfg(any(test, feature = "test-support"))]
    PLAN_INSTRUCTIONS.with(|c| c.set(kr.plan().n_insts()));
    run.value = kr.value(0);
    // A reverse runs its whole program for every seed, so `F` and `∇_η l` are each reversed on
    // their own cut of the plan.
    run.base = kr.reverse_values_of(&[0], &[vec![1.0]])?;
    if grad_l {
        let keep: Vec<usize> = (1..=n).collect();
        let unit = |o: usize| (0..n).map(|c| if c == o { 1.0 } else { 0.0 }).collect();
        run.base.extend(kr.reverse_values_of(&keep, &(0..n).map(unit).collect::<Vec<_>>())?);
        run.grad_l = (0..n).map(|o| kr.value(1 + o)).collect();
        run.s = gr.iter().map(|r| r[0].adj(&run.base[1])).collect();
        debug_assert!(
            gr.iter().zip(&run.s).all(|(r, &s)| (0..n).all(|o| (0..n).all(|k| {
                let a = r[k].adj(&run.base[1 + o]);
                if k == o {
                    (a - s).abs() <= 1e-9 * s.abs().max(a.abs())
                } else {
                    a == 0.0
                }
            }))),
            "`(∇_η l)_o` reads a row's `G` as `s·G_o`"
        );
    }
    run.g_bar = gr.iter().flatten().map(|l| l.adj(&run.base[0])).collect();
    Some(run)
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test switch: record the objective whole, matrix algebra and all — the closed forms' oracle.
    pub static WHOLE_KERNEL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The instructions of the last objective plan this thread ran.
    pub static PLAN_INSTRUCTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
