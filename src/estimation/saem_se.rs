//! SAEM's standard errors from SAEM's own likelihood: Louis' formula (Louis 1982; Kuhn &
//! Lavielle 2005) over a sampling phase at the final estimates.
//!
//! With `U(z; x) = −log p(y, z; x)`, `z` a subject's random effects, and any affine field
//! `v_a(z) = l_a + B_a (z − m)` per packed coordinate `a`, independent of the draws,
//!
//! ```text
//!   S_a  = U_a + ∇_z U·v_a − tr B_a
//!   Q_ab = U_ab + U_az v_b + U_bz v_a + v_a' U_zz v_b + tr(B_a B_b)
//!   I_ab = E[Q_ab] − Cov(S_a, S_b)
//! ```
//!
//! exactly: it is Louis' formula for the missing data `t` of `z = T(t; x)`, `T` following `v`.
//! The fields only set the Monte Carlo noise. Each starts as the shift of the subject's mode,
//! `l_a = −H⁻¹U_za` at the mode `m` with `H = U_zz` (no coefficient to learn), and is corrected,
//! as `Q` is, by the zero variance control variates of Mira, Solgi & Imparato (2013), `g_k` and
//! `g_k w_j − δ_kj` with `g = ∇_z U`, `w = z − m`. Their coefficients are ridge estimates with
//! the penalty of generalised cross-validation (Golub, Heath & Wahba 1979), so a subject learns
//! what its draws support; they come from one half of its draws and are applied to the other
//! (the cross-fitting is our own choice, and keeps both means unbiased).

use crate::estimation::cov_diagnostics::{decrement_is_non_stationary, newton_decrement};
use crate::estimation::covariance::{
    build_non_pd_fallback_proposal, combine_covariance, condition_on_held, embed_free,
    free_coordinate_names, free_coordinate_units, held_free_positions,
    invert_psd_with_floor_unit_free, published_covariance_method, s_singular_msg, stacked_mode,
    CoordUnits, CovStepOutcome,
};
use crate::estimation::parameterization::{pack_with_bounds, unpack_params, PackedStart};
use crate::estimation::saem_conddist::Sampler;
use crate::sens::ode_provider::adjoint::hessian::subject_joint_derivatives;
use crate::sens::ode_provider::adjoint::PackedPoint;
use crate::types::*;
use ferx_model::internal::*;
use nalgebra::{DMatrix, DVector};
use std::ops::AddAssign;
use std::sync::Mutex;

static TIMES: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];
const ORD: std::sync::atomic::Ordering = std::sync::atomic::Ordering::Relaxed;
fn tick(k: usize, t: std::time::Instant) {
    TIMES[k].fetch_add(t.elapsed().as_nanos() as u64, ORD);
}

/// Purpose tag of this pass's random number streams.
const STREAM_TAG: u64 = 555_000_000;

/// A draw: `z`, `∇U` over `[x, z]`, and on every `every`-th the Hessian there.
struct Draw {
    z: DVector<f64>,
    g: DVector<f64>,
    h: Option<DMatrix<f64>>,
}

struct SubjectDraws<'a> {
    chain: Sampler<'a>,
    halves: [Vec<Draw>; 2],
    frame: Frame,
}

/// A subject's mode `m`, its shift per free coordinate (`d × p`), and the coordinates
/// `u = R'(z − m)` of unit posterior spread, `H = RR'` at the mode: `R'` and `R⁻¹`.
struct Frame {
    mode: DVector<f64>,
    l: DMatrix<f64>,
    scale: DMatrix<f64>,
    unscale: DMatrix<f64>,
}

struct Problem<'a> {
    model: &'a CompiledModel,
    population: &'a Population,
    pt: PackedPoint<'a>,
    /// The free coordinates, then the random effects.
    dirs: Vec<(Option<usize>, Vec<f64>)>,
}

impl Problem<'_> {
    /// The mode's frame; no shift and `z`'s own units where `H` is not positive definite.
    fn frame(&self, i: usize, mode: DVector<f64>) -> Option<Frame> {
        let d = mode.len();
        let p = self.dirs.len() - d;
        let subject = &self.population.subjects[i];
        let h = subject_joint_derivatives(
            self.model,
            subject,
            &self.pt,
            mode.as_slice(),
            &self.dirs,
            true,
        )?
        .1?;
        let identity = DMatrix::identity(d, d);
        let chol = h.view((p, p), (d, d)).into_owned().cholesky();
        let (l, scale, unscale) = match chol {
            Some(chol) => {
                let r = chol.l();
                let l = -chol.solve(&h.view((p, 0), (d, p)).into_owned());
                (l, r.transpose(), r.solve_lower_triangular(&identity)?)
            }
            None => (DMatrix::zeros(d, p), identity.clone(), identity),
        };
        Some(Frame { mode, l, scale, unscale })
    }

    /// `block` more draws of subject `i`, the first half of them into the first half, with the
    /// Hessian on every `every`-th of each half.
    fn draw(&self, i: usize, s: &mut SubjectDraws<'_>, block: usize, every: usize) -> Option<()> {
        let subject = &self.population.subjects[i];
        for k in 0..block {
            let t = std::time::Instant::now();
            let z = DVector::from_vec(s.chain.draw());
            tick(0, t);
            let second = (k % (block - block / 2)) % every == 0;
            let t = std::time::Instant::now();
            let (g, h) = subject_joint_derivatives(
                self.model,
                subject,
                &self.pt,
                z.as_slice(),
                &self.dirs,
                second,
            )?;
            tick(if second { 1 } else { 3 }, t);
            TIMES[if second { 4 } else { 5 }].fetch_add(1, ORD);
            let g = DVector::from_vec(g);
            s.halves[usize::from(k >= block - block / 2)].push(Draw { z, g, h });
        }
        Some(())
    }
}

/// The controls of the draws `x`: `g_k`, then `g_k u_j − δ_kj`, with `g = ∇_u U`; each of mean
/// zero, and of unit variance on a normal posterior, so that one penalty serves all.
fn controls(p: usize, frame: &Frame, x: &[&Draw]) -> DMatrix<f64> {
    let d = frame.mode.len();
    let mut out = DMatrix::zeros(x.len(), d + d * d);
    for (mut row, x) in out.row_iter_mut().zip(x) {
        let g = &frame.unscale * x.g.rows(p, d);
        let u = &frame.scale * (&x.z - &frame.mode);
        for k in 0..d {
            row[k] = g[k];
            for j in 0..d {
                row[d + j * d + k] = g[k] * u[j] - f64::from(j == k);
            }
        }
    }
    out
}

fn centred(mut a: DMatrix<f64>) -> DMatrix<f64> {
    for mut col in a.column_iter_mut() {
        let mean = col.mean();
        col.add_scalar_mut(-mean);
    }
    a
}

/// The ridge coefficients of the columns of `y` on the controls of `x`, the penalty chosen by
/// generalised cross-validation: the least `Σ_a RSS_a / RSS⁰_a · (n / (n − 1 − df))²`, or none
/// of them.
fn learn(p: usize, frame: &Frame, x: &[&Draw], y: DMatrix<f64>) -> Option<DMatrix<f64>> {
    let y = centred(y);
    let n = x.len() as f64;
    let c = centred(controls(p, frame, x));
    let mut beta = DMatrix::zeros(c.ncols(), y.ncols());
    let svd = c.svd(true, true);
    let (u, v_t) = (svd.u?, svd.v_t?);
    let sv = svd.singular_values;
    let flat: Vec<f64> = y.column_iter().map(|c| c.norm_squared()).collect();
    let uty = u.transpose() * &y;
    let score = |shrink: &[f64]| {
        let df: f64 = shrink.iter().sum();
        let free = n - 1.0 - df;
        let rss = |a: usize| {
            let fitted: f64 = (shrink.iter().enumerate())
                .map(|(r, &f)| f * (2.0 - f) * uty[(r, a)].powi(2))
                .sum();
            (flat[a] - fitted).max(0.0) / flat[a]
        };
        let total: f64 = (0..flat.len()).filter(|&a| flat[a] > 0.0).map(rss).sum();
        (free >= 1.0).then(|| total * (n / free).powi(2))
    };
    let mut best = (score(&[])?, None);
    let largest = sv.max().powi(2);
    // A quarter decade per step, from the whole fit to none of it.
    for step in -48..=8 {
        let lambda = largest * 10f64.powf(f64::from(step) / 4.0);
        let shrink: Vec<f64> = sv.iter().map(|&s| s * s / (s * s + lambda)).collect();
        if let Some(gcv) = score(&shrink).filter(|&g| g < best.0) {
            best = (gcv, Some(lambda));
        }
    }
    if let Some(lambda) = best.1 {
        let mut scaled = uty;
        for (mut row, &s) in scaled.row_iter_mut().zip(sv.iter()) {
            row *= s / (s * s + lambda);
        }
        beta = v_t.transpose() * scaled;
    }
    Some(beta)
}

/// One half's means of `S`, `SS'` and `Q`, and its per-draw `S` and `Q`.
struct Means {
    s: DMatrix<f64>,
    ss: DMatrix<f64>,
    q: DMatrix<f64>,
    /// `S` per draw, one row each.
    rows: DMatrix<f64>,
    /// `Q` per draw with a Hessian, one row each.
    q_rows: DMatrix<f64>,
}

/// The means over `used`, the fields learnt from the draws `fit`.
fn half_means(p: usize, state: &SubjectDraws<'_>, fit: usize) -> Option<Means> {
    let frame = &state.frame;
    let (mode, l) = (&frame.mode, &frame.l);
    let d = mode.len();
    let all = |h: usize| state.halves[h].iter().collect::<Vec<_>>();
    let (fit, used) = (all(fit), all(1 - fit));
    // The score in the mode's field, `U_x + l'g`.
    let scores = |x: &[&Draw]| {
        DMatrix::from_fn(x.len(), p, |n, a| {
            x[n].g[a] + (0..d).map(|k| l[(k, a)] * x[n].g[p + k]).sum::<f64>()
        })
    };
    let beta = learn(p, frame, &fit, scores(&fit))?;
    let rows = scores(&used) - controls(p, frame, &used) * &beta;
    // The learnt field in `z`: `l_a − R⁻ᵀβ_lin` and `R⁻ᵀ B_u R'`, `B_u[k, j] = −β` of `g_k u_j`.
    let back = frame.unscale.transpose();
    let l = l - &back * beta.rows(0, d);
    let b: Vec<DMatrix<f64>> = (0..p)
        .map(|a| {
            let b_u = DMatrix::from_fn(d, d, |k, j| -beta[(d + j * d + k, a)]);
            &back * b_u * &frame.scale
        })
        .collect();
    let tr_bb = DMatrix::from_fn(p, p, |a, c| b[a].dot(&b[c].transpose()));
    // `Q` at every draw of `x` with a Hessian, one row each.
    let q_rows = |x: &[&Draw]| {
        let mut rows = DMatrix::zeros(x.len(), p * p);
        for (mut row, x) in rows.row_iter_mut().zip(x) {
            let h = x.h.as_ref().expect("filtered");
            let w = &x.z - mode;
            let mut v = l.clone();
            for (a, b) in b.iter().enumerate() {
                let bw = b * &w;
                v.column_mut(a).add_assign(&bw);
            }
            let cross = h.view((0, p), (p, d)) * &v;
            let zz = v.transpose() * h.view((p, p), (d, d)) * &v;
            let q = h.view((0, 0), (p, p)) + &cross + cross.transpose() + zz + &tr_bb;
            row.iter_mut().zip(q.iter()).for_each(|(r, &q)| *r = q);
        }
        rows
    };
    fn second<'a>(x: &[&'a Draw]) -> Vec<&'a Draw> {
        x.iter().copied().filter(|x| x.h.is_some()).collect()
    }
    let (fit_q, used_q) = (second(&fit), second(&used));
    let gamma = learn(p, frame, &fit_q, q_rows(&fit_q))?;
    let q_of = q_rows(&used_q) - controls(p, frame, &used_q) * gamma;
    let n = rows.nrows() as f64;
    Some(Means {
        s: DMatrix::from_fn(p, 1, |a, _| rows.column(a).mean()),
        ss: rows.transpose() * &rows / n,
        q: DMatrix::from_fn(p, p, |a, c| q_of.column(a + c * p).mean()),
        rows,
        q_rows: q_of,
    })
}

/// A subject's score, its information, the difference of the information's two halves, and
/// its two halves' means.
fn estimates(
    p: usize, state: &SubjectDraws<'_>,
) -> Option<(DVector<f64>, DMatrix<f64>, DMatrix<f64>, [Means; 2])> {
    let h = [half_means(p, state, 1)?, half_means(p, state, 0)?];
    let [a, b] = &h;
    let score = (&a.s + &b.s) * 0.5;
    // `E S E S'` from the two halves of the chain: no bias from the autocorrelation within one.
    let product = (&a.s * b.s.transpose() + &b.s * a.s.transpose()) * 0.5;
    let info = (&a.q + &b.q) * 0.5 - (&a.ss + &b.ss) * 0.5 + product;
    let one = |m: &Means| &m.q - &m.ss + &m.s * m.s.transpose();
    let diff = one(a) - one(b);
    Some((score.column(0).into_owned(), info, diff, h))
}

/// How many draws per Hessian make the Monte Carlo error cheapest: `m² = (cost of a Hessian /
/// cost of a score) · (variance of the score's term / variance of Q's)`, at the worst standard
/// error `c`, the cost of a Hessian counted as its directions.
fn draws_per_hessian(info: &DMatrix<f64>, halves: &[[Means; 2]], directions: usize) -> Option<f64> {
    let cov = info.clone().cholesky()?.inverse();
    let p = cov.ncols();
    let mut worst = (0.0, 0.0, 0.0);
    for a in 0..p {
        let c = cov.column(a).into_owned();
        let (mut vs, mut vq) = (0.0, 0.0);
        for h in halves.iter().flatten() {
            let s = (&h.rows * &c).add_scalar(-c.dot(&h.s.column(0))).map(|x| x * x);
            vs += s.variance();
            let cc = DVector::from_fn(p * p, |k, _| c[k % p] * c[k / p]);
            vq += (&h.q_rows * cc).variance();
        }
        let relative = (vs + vq) / cov[(a, a)].powi(2);
        if relative > worst.0 {
            worst = (relative, vs, vq);
        }
    }
    Some((directions as f64 * worst.1 / worst.2).sqrt()).filter(|m| m.is_finite())
}

/// The largest relative Monte Carlo error of a standard error, from the two halves of every
/// subject's chain: `√(Σᵢ (c'(I_i1 − I_i2)c)² / 4) / (2 C_aa)`, `c` column `a` of `C = I⁻¹`.
fn monte_carlo_error(info: &DMatrix<f64>, halves: &[DMatrix<f64>]) -> Option<f64> {
    let cov = info.clone().cholesky()?.inverse();
    let worst = (0..cov.ncols())
        .map(|a| {
            let c = cov.column(a);
            let var: f64 = halves.iter().map(|d| (c.dot(&(d * c))).powi(2)).sum::<f64>() / 4.0;
            var.sqrt() / (2.0 * cov[(a, a)])
        })
        .fold(0.0, f64::max);
    Some(worst).filter(|w| w.is_finite())
}

/// The covariance step of a SAEM estimate. `Err`: why this model is not served, with
/// nothing computed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn covariance_step(
    x_hat: &[f64], template: &ModelParameters, model: &CompiledModel, population: &Population,
    eta_hats: &[DVector<f64>], kappas: &[Vec<DVector<f64>>], options: &FitOptions,
) -> Result<CovStepOutcome, String> {
    let timer = std::time::Instant::now();
    if template.mixture.is_some() {
        return Err("a [mixture] model".into());
    }
    if model.n_kappa > 0 {
        return Err("inter-occasion variability".into());
    }
    if model.has_non_gaussian() {
        return Err("a non-Gaussian endpoint".into());
    }
    if model.is_sde() {
        return Err("a [diffusion] model".into());
    }
    if !options.analytic_cov_hessian || crate::types::GradientMethod::forced_fd(model) {
        return Err("analytic derivatives switched off".into());
    }
    if eta_hats.len() != population.subjects.len() {
        return Err("no mode for every subject".into());
    }
    let n = x_hat.len();
    let PackedStart { fixed, .. } = pack_with_bounds(template);
    let free: Vec<usize> = (0..n).filter(|&i| !fixed[i]).collect();
    let p = free.len();
    let params = unpack_params(x_hat, template);
    let pt = PackedPoint::new(template, x_hat).ok_or("a parameter vector of another shape")?;
    let d = model.n_eta;
    let unit = |k: usize| (None, (0..d).map(|j| f64::from(j == k)).collect());
    let dirs = free.iter().map(|&a| (Some(a), vec![0.0; d])).chain((0..d).map(unit)).collect();
    let problem = Problem { model, population, pt, dirs };
    if p == 0 {
        return Ok(CovStepOutcome {
            matrix: Some(DMatrix::zeros(n, n)),
            method: Some(options.covariance_method),
            wall_time_secs: timer.elapsed().as_secs_f64(),
            ..CovStepOutcome::skipped()
        });
    }

    let n_subjects = population.subjects.len();
    let subjects: Vec<Option<Mutex<SubjectDraws>>> = crate::par::map(n_subjects, |i| {
        let subject = &population.subjects[i];
        let mode = stacked_mode(model, subject, &eta_hats[i], kappas.get(i))?;
        let mode = DVector::from_column_slice(&mode);
        let frame = problem.frame(i, mode)?;
        #[rustfmt::skip]
        let chain = Sampler::new(
            model, population, i, &params, &eta_hats[i],
            kappas.get(i).map_or(&[][..], Vec::as_slice), options,
            STREAM_TAG + std::env::var("SE_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(0) * 7919,
        );
        Some(Mutex::new(SubjectDraws { chain, halves: [Vec::new(), Vec::new()], frame }))
    });
    let Some(subjects) = subjects.into_iter().collect::<Option<Vec<_>>>() else {
        return Err("no exact derivatives of the joint likelihood for some subject".into());
    };

    // A standard error from `N` subjects is itself known to about `1/√(2N)`: draw until the
    // Monte Carlo error is below that, at most as many draws as the fit had iterations.
    let target = 1.0
        / (2.0 * n_subjects as f64).sqrt()
        / std::env::var("SE_DIV").ok().and_then(|s| s.parse().ok()).unwrap_or(1.0);
    // A small first block, then doubling; a Hessian on every `1 + d`-th draw, then as the
    // measured variances say.
    let first = 8 * (1 + d);
    let mut every = 1 + d;
    // Six doublings of the first block (our own choice): an error eight times the target there
    // still reaches it.
    let max_draws = 64 * first;
    let mut drawn = 0;
    let (info, score, s, error) = loop {
        let block = if drawn == 0 { first } else { drawn.min(max_draws - drawn) };
        let done = crate::par::map(n_subjects, |i| {
            if crate::cancel::is_cancelled(&options.cancel) {
                return None;
            }
            let mut state = subjects[i].lock().ok()?;
            problem.draw(i, &mut state, block, every)?;
            let t = std::time::Instant::now();
            let out = estimates(p, &state);
            tick(2, t);
            out
        });
        if crate::cancel::is_cancelled(&options.cancel) {
            return Ok(CovStepOutcome::skipped());
        }
        let Some(done) = done.into_iter().collect::<Option<Vec<_>>>() else {
            return Err("no exact derivatives of the joint likelihood at some draw".into());
        };
        drawn += block;
        if std::env::var("SE_STATS").is_ok() {
            let t: Vec<f64> = TIMES.iter().map(|t| t.load(ORD) as f64).collect();
            // ESS per draw of each effect: initial positive sequence, mean over subjects.
            let mut ess = vec![0.0; d];
            for m in &subjects {
                let st = m.lock().unwrap();
                for k in 0..d {
                    for h in &st.halves {
                        let x: Vec<f64> = h.iter().map(|x| x.z[k]).collect();
                        let n = x.len();
                        let mean = x.iter().sum::<f64>() / n as f64;
                        let c = |l: usize| {
                            (0..n - l).map(|i| (x[i] - mean) * (x[i + l] - mean)).sum::<f64>()
                                / n as f64
                        };
                        let c0 = c(0);
                        let mut tau = -1.0;
                        let mut l = 0;
                        while l + 1 < n {
                            let pair = (c(l) + c(l + 1)) / c0;
                            if pair <= 0.0 {
                                break;
                            }
                            tau += 2.0 * pair;
                            l += 2;
                        }
                        ess[k] += 1.0 / f64::max(tau, 1.0) / (2 * n_subjects) as f64;
                    }
                }
            }
            eprintln!(
                    "SE_STATS drawn {drawn} hess {} at {:.3} ms, grad {} at {:.3} ms, sample {:.3} ms per draw, ess/draw {:?}",
                    t[4], t[1] * 1e-6 / t[4].max(1.0), t[5], t[3] * 1e-6 / t[5].max(1.0),
                    t[0] * 1e-6 / (drawn * n_subjects) as f64,
                    ess.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>()
                );
        }
        if std::env::var("SE_TIME").is_ok() {
            let t: Vec<f64> = TIMES.iter().map(|t| t.load(ORD) as f64 * 1e-9).collect();
            eprintln!(
                "SE_TIME drawn {drawn} wall {:.2}s cpu: sample {:.2} derivatives {:.2} fit {:.2}",
                timer.elapsed().as_secs_f64(),
                t[0],
                t[1] + t[3],
                t[2]
            );
        }
        let mut info = DMatrix::zeros(p, p);
        let mut score = DVector::zeros(p);
        let mut s = DMatrix::zeros(p, p);
        let mut halves = Vec::with_capacity(n_subjects);
        let mut means = Vec::with_capacity(n_subjects);
        for (g, i, diff, h) in done {
            means.push(h);
            s.ger(1.0, &g, &g, 1.0);
            score += g;
            info += i;
            halves.push(diff);
        }
        // Parameter priors are part of the objective that was minimised; `add_hessian` is of
        // the OFV, twice the negative log-likelihood.
        if !model.priors.is_empty() {
            let at: Vec<Option<usize>> =
                (0..n).map(|k| free.iter().position(|&f| f == k)).collect();
            crate::estimation::outer_optimizer::build_prior_set(model, template).add_hessian(
                &mut |i, j, v| {
                    if let (Some(a), Some(b)) = (at[i], at[j]) {
                        info[(a, b)] += 0.5 * v;
                    }
                },
            );
        }
        let info: DMatrix<f64> = (&info + info.transpose()) * 0.5;
        let error = monte_carlo_error(&info, &halves);
        if std::env::var("SE_TIME").is_ok() {
            eprintln!("SE_TIME reported error {error:?} target {target:.3}");
        }
        if let Some(m) = draws_per_hessian(&info, &means, p + d) {
            every = (m.round() as usize).clamp(1, 1 + d);
        }
        if std::env::var("SE_TIME").is_ok() {
            eprintln!("SE_TIME every {every}");
        }
        if drawn >= max_draws || error.is_some_and(|e| e <= target) {
            break (info, score, s, error);
        }
    };

    let units = free_coordinate_units(template, x_hat, &free, &model.nn_weight_theta_ranges());
    let mut warnings = Vec::new();
    if !error.is_some_and(|e| e <= target) {
        let reached = error.map_or_else(
            || "the observed information is not positive definite".to_string(),
            |e| format!("their Monte Carlo error is still {:.0}%", 100.0 * e),
        );
        warnings.push(format!(
            "SAEM standard errors: after {drawn} draws per subject, the most this pass takes, \
             {reached} (target {:.0}%), so none are reported.",
            100.0 * target
        ));
        return Ok(CovStepOutcome {
            method: published_covariance_method(None, options.covariance_method),
            wall_time_secs: timer.elapsed().as_secs_f64(),
            warnings,
            ..CovStepOutcome::skipped()
        });
    }
    let clean = |m: &DMatrix<f64>, units: &[CoordUnits]| {
        invert_psd_with_floor_unit_free(m, units).filter(|i| i.n_clipped == 0).map(|i| i.inverse)
    };
    let inverse = clean(&info, &units);
    let mut method = options.covariance_method;
    if inverse.is_none() && method != CovarianceMethod::CrossProduct {
        warnings.push(
            "SAEM standard errors: the observed information is not positive definite at the \
             estimates, so they are those of covariance_method = s, from the same draws."
                .into(),
        );
        method = CovarianceMethod::CrossProduct;
    }
    // The inverse conditional on the coordinates collapsed on the internal guard (#2797).
    let held = held_free_positions(x_hat, template, &free);
    let conditional = |m: &DMatrix<f64>| {
        condition_on_held(m, &held, |sub, keep| {
            clean(sub, &keep.iter().map(|&a| units[a]).collect::<Vec<_>>())
        })
    };
    let cov = match method {
        CovarianceMethod::CrossProduct => clean(&s, &units).map(|i| conditional(&s).unwrap_or(i)),
        _ => inverse
            .clone()
            .and_then(|r| combine_covariance(method, conditional(&info).unwrap_or(r), &s, &units)),
    };
    let mut fallback = None;
    if cov.is_none() {
        warnings.push(s_singular_msg(
            &s,
            &units,
            &free_coordinate_names(template, &free),
            n_subjects,
        ));
        fallback = build_non_pd_fallback_proposal(&(&info * 2.0), &free, n, 4.0, &units).into();
    }

    // The Newton decrement of the OFV at the estimates, on SAEM's own likelihood.
    let decrement = inverse
        .filter(|_| model.priors.is_empty())
        .map(|i| newton_decrement(&(score * 2.0), &(i * 0.5)));
    if let Some(d) = decrement.filter(|&d| decrement_is_non_stationary(d)) {
        warnings.push(format!(
            "SAEM stopped short of its maximum likelihood estimate: a Newton step on its own \
             likelihood is predicted to lower the OFV by {d:.2}. The standard errors are taken \
             at the reported estimates. Raise n_exploration / n_convergence."
        ));
    }
    if options.verbose {
        eprintln!("  [covariance] Louis' formula, {drawn} draws per subject");
    }
    let matrix = cov.map(|c| embed_free(&c, &free, n));
    Ok(CovStepOutcome {
        method: published_covariance_method(matrix.as_ref(), method),
        matrix,
        wall_time_secs: timer.elapsed().as_secs_f64(),
        warnings,
        sir_fallback_proposal: fallback,
        newton_decrement: decrement,
        non_stationary_optimum: false,
    })
}
