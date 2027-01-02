//! `saem_kernel = hmc` samples each subject's exact posterior, and the three things a fit with it
//! rests on: the curvature, chains that are not put on their mode and the θ that moves with the η.

use super::{
    from_mode, from_population, jump, likeliest_class, possible, restart, second_try, tolerance,
    transition, tried_again, Chain, Point, Posterior, Renewal, Target, Trajectory, HALVINGS, RETRY,
};
use crate::estimation::inner_optimizer::{find_ebe, find_ebe_for_stage};
use crate::estimation::saem::{mh_steps, MhScratch};
use crate::parser::model_parser::parse_model_string;
use crate::types::*;
use ferx_model::dist::StandardNormal;
use ferx_model::internal::IndivParamPartialsFields as _;
use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

pub(crate) const MODEL: &str = r"
[parameters]
  theta TVCL(3.0, 0.5, 30.0)
  theta TVV(20.0, 2.0, 200.0)
  omega ETA_CL ~ 0.09
  omega ETA_V ~ 0.05
  sigma PROP ~ 0.04

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV * exp(ETA_V)

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)
";

pub(crate) const IOV_MODEL: &str = r"
[parameters]
  theta TVCL(3.0, 0.5, 30.0)
  theta TVV(20.0, 2.0, 200.0)
  omega ETA_CL ~ 0.09
  kappa KAPPA_CL ~ 0.04
  sigma PROP ~ 0.04

[individual_parameters]
  CL = TVCL * exp(ETA_CL + KAPPA_CL)
  V  = TVV

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)
";

/// Two observations after one dose: a posterior far from Gaussian in (η_CL, η_V).
pub(crate) fn subject() -> Subject {
    Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![1.0, 8.0],
        observations: vec![4.1, 1.6],
        obs_cmts: vec![1; 2],
        cens: vec![0; 2],
        ..Default::default()
    }
}

/// Two occasions of two observations each, one dose per occasion.
pub(crate) fn iov_subject() -> Subject {
    Subject {
        id: "1".into(),
        doses: vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(48.0, 100.0, 1, 0.0, false, 0.0),
        ],
        dose_occasions: vec![1, 2],
        obs_times: vec![1.0, 8.0, 49.0, 56.0],
        observations: vec![4.4, 2.0, 4.6, 1.2],
        obs_cmts: vec![1; 4],
        occasions: vec![1, 1, 2, 2],
        cens: vec![0; 4],
        ..Default::default()
    }
}

/// Exact mean and covariance of `exp(−U(x))` by quadrature: a coarse grid over the prior's
/// ±6 sd finds the bulk, then a fine grid over its mean ± 7 sd integrates it.
pub(crate) fn grid_moments(
    dim: usize, prior_sd: &[f64], u: &mut dyn FnMut(&[f64]) -> f64,
) -> (Vec<f64>, DMatrix<f64>) {
    let pass = |centre: &[f64], half: &[f64], n: usize, u: &mut dyn FnMut(&[f64]) -> f64| {
        let total = n.pow(dim as u32);
        let mut pts = Vec::with_capacity(total);
        let mut vals = Vec::with_capacity(total);
        for idx in 0..total {
            let mut r = idx;
            let x: Vec<f64> = (0..dim)
                .map(|d| {
                    let i = r % n;
                    r /= n;
                    centre[d] - half[d] + 2.0 * half[d] * i as f64 / (n - 1) as f64
                })
                .collect();
            vals.push(u(&x));
            pts.push(x);
        }
        assert!(vals.iter().all(|v| v.is_finite()), "the NLL is finite on the grid");
        let umin = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let w: Vec<f64> = vals.iter().map(|v| (umin - v).exp()).collect();
        let sw: f64 = w.iter().sum();
        let mean: Vec<f64> = (0..dim)
            .map(|d| pts.iter().zip(&w).map(|(p, wi)| wi * p[d]).sum::<f64>() / sw)
            .collect();
        let mut cov = DMatrix::<f64>::zeros(dim, dim);
        for (p, wi) in pts.iter().zip(&w) {
            for a in 0..dim {
                for b in 0..dim {
                    cov[(a, b)] += wi * (p[a] - mean[a]) * (p[b] - mean[b]) / sw;
                }
            }
        }
        (mean, cov)
    };
    let zero = vec![0.0; dim];
    let wide: Vec<f64> = prior_sd.iter().map(|s| 6.0 * s).collect();
    let (m0, c0) = pass(&zero, &wide, if dim > 2 { 31 } else { 81 }, u);
    let half: Vec<f64> = (0..dim).map(|d| 7.0 * c0[(d, d)].sqrt()).collect();
    pass(&m0, &half, if dim > 2 { 41 } else { 161 }, u)
}

/// The chain's moments against the exact ones: means within four batch-means standard
/// errors (40 batches), covariances within 10 % of `sqrt(Σ_aa Σ_bb)`.
pub(crate) fn assert_moments(label: &str, draws: &[Vec<f64>], mean: &[f64], cov: &DMatrix<f64>) {
    let dim = mean.len();
    let n = draws.len();
    let m: Vec<f64> =
        (0..dim).map(|d| draws.iter().map(|x| x[d]).sum::<f64>() / n as f64).collect();
    let n_batch = 40;
    let bs = n / n_batch;
    for d in 0..dim {
        let bm: Vec<f64> = (0..n_batch)
            .map(|b| draws[b * bs..(b + 1) * bs].iter().map(|x| x[d]).sum::<f64>() / bs as f64)
            .collect();
        let mb = bm.iter().sum::<f64>() / n_batch as f64;
        let se = (bm.iter().map(|v| (v - mb).powi(2)).sum::<f64>()
            / (n_batch * (n_batch - 1)) as f64)
            .sqrt();
        assert!(
            (m[d] - mean[d]).abs() < 4.0 * se + 1e-3 * cov[(d, d)].sqrt(),
            "{label}: mean[{d}] {} vs exact {} (se {se:.2e})",
            m[d],
            mean[d]
        );
    }
    for a in 0..dim {
        for b in 0..dim {
            let c = draws.iter().map(|x| (x[a] - m[a]) * (x[b] - m[b])).sum::<f64>() / n as f64;
            let scale = (cov[(a, a)] * cov[(b, b)]).sqrt();
            assert!(
                (c - cov[(a, b)]).abs() < 0.1 * scale,
                "{label}: cov[{a},{b}] {c:.4e} vs exact {:.4e}",
                cov[(a, b)]
            );
        }
    }
}

pub(crate) fn target<'a>(
    model: &'a CompiledModel, s: &'a Subject, p: &'a ModelParameters,
) -> Target<'a> {
    Target {
        model,
        subject: s,
        theta: &p.theta,
        omega: &p.omega,
        omega_iov: p.omega_iov.as_ref(),
        sigma: &p.sigma.values,
        schedule: None,
        theta_score: false,
    }
}

fn fit_hmc(model: &CompiledModel, subjects: Vec<Subject>, covariates: &[&str]) -> FitResult {
    let population = Population {
        subjects,
        covariate_names: covariates.iter().map(|c| c.to_string()).collect(),
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let options = FitOptions {
        method: EstimationMethod::Saem,
        saem_kernel: SaemKernel::HMC,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    crate::fit(model, &population, &model.default_params, &options).expect("fits")
}

/// The number of steps is a quarter turn: on a unit normal the end point does not depend on
/// the start. The count follows `d^¼`, never below two.
#[test]
fn the_trajectory_forgets_its_start_on_a_unit_normal() {
    for (d, want) in [(1, 2), (12, 2), (34, 2), (50, 3), (500, 4)] {
        let Trajectory { step, steps } = Trajectory::unit_normal(d);
        assert_eq!(steps, want, "{d} dimensions");
        let (mut x, mut p) = (1.0, 0.0);
        for _ in 0..steps {
            p -= 0.5 * step * x;
            x += step * p;
            p -= 0.5 * step * x;
        }
        assert!(f64::abs(x) < 1e-12, "{d} dimensions: {x} of the start is left");
        let accept =
            2.0 * crate::stats::special::normal_cdf(-(d as f64).sqrt() * step * step / 8.0);
        assert!(accept > 0.65, "{d} dimensions: acceptance {accept}");
    }
}

/// At the default run length mode and curvature are renewed every fifth iteration of the
/// exploration and 18 times in the averaging phase.
#[test]
fn the_renewals_of_a_default_run() {
    let o = FitOptions::default();
    let k1 = o.saem_n_exploration;
    let mut renewal = Renewal::default();
    let due: Vec<usize> = (1..=k1 + o.saem_n_convergence)
        .filter(|&k| {
            let gamma = crate::estimation::saem::sa_step(k, k1, o.saem_step_exponent).min(0.2);
            renewal.due(k, gamma)
        })
        .collect();
    assert_eq!(due.iter().filter(|&&k| k > k1).count(), 18, "{due:?}");
    assert!(due.iter().filter(|&&k| k <= k1).eq((1..=k1).step_by(5).collect::<Vec<_>>().iter()));
}

/// A chain starts at a draw about its mode and no renewal puts it on the mode, which is no draw
/// of the posterior. With every parameter fixed, a chain no kernel moves keeps its first value in
/// every iteration, those of the renewals included: with one effect per subject, with occasions,
/// with a second mode to jump to and in a mixture. Where only the transitions are refused, the
/// burn-in's proposal from the mode still moves it.
#[test]
fn a_chain_is_never_put_on_its_mode() {
    let fixed = |t: &str| {
        let all = [("30.0)", "30.0, FIX)"), ("200.0)", "200.0, FIX)"), ("0.04\n", "0.04 FIX\n")];
        let t = all.iter().fold(t.to_string(), |t, (a, b)| t.replace(a, b));
        t.replace("0.09", "0.09 FIX").replace("0.05", "0.05 FIX")
    };
    // Two classes alike, so that a subject's draw of its class changes no value.
    let mixture = MODEL
        .replace(
            "  theta TVV(",
            "  theta TVCL2(3.0, 0.5, 30.0)\n  theta MIXL(0.0, FIX)\n  theta TVV(",
        )
        .replace("CL = TVCL *", "CL = if (MIXNUM == 1) TVCL * exp(ETA_CL) else TVCL2 *")
        .replace(
            "[structural_model]",
            "[mixture]\n  nsub = 2\n  logit(1) = MIXL\n\n[structural_model]",
        );
    // One late sample, above or below the predictions' peak: two modes.
    let modes = MODEL
        .replace("  omega ETA_CL ~ 0.09\n", "")
        .replace("TVCL * exp(ETA_CL)", "TVCL")
        .replace("ETA_V ~ 0.05", "ETA_V ~ 1.0")
        .replace("TVV(20.0", "TVV(26.0")
        .replace("PROP ~ 0.04", "ADD ~ 0.1 (sd) FIX")
        .replace("proportional(PROP)", "additive(ADD)")
        .replace("1.0\n", "1.0 FIX\n");
    let late = Subject {
        obs_times: vec![8.0],
        observations: vec![0.8],
        obs_cmts: vec![1],
        cens: vec![0],
        ..subject()
    };
    let jumps = SaemKernel::Moves(
        SaemMoves::new(&[(SaemMove::Hmc, 1), (SaemMove::Jump, 1)]).expect("a set"),
    );
    // The chain's NLL in every iteration, and that at its mode.
    let path = |text: &str, s: &Subject, kernel: &SaemKernel, id: &str| {
        let model = parse_model_string(&fixed(text)).expect("parses");
        let options = FitOptions {
            method: EstimationMethod::Saem,
            saem_kernel: kernel.clone(),
            saem_n_exploration: 12,
            saem_n_convergence: 2,
            optimizer_trace: true,
            run_covariance_step: false,
            verbose: false,
            ..FitOptions::default()
        };
        let mut s = s.clone();
        s.id = id.into();
        let p = &model.default_params;
        let mode = Posterior::at(&model, &s, p, None, None, &options).expect("served");
        let at_mode = target(&model, &s, p).nll(&mode.mode);
        if *kernel == jumps {
            let two = mode.modes(Some(vec![0.0]), &model, &s, p, None, &options);
            assert_eq!(two.others.len(), 1, "premise: a second mode");
        }
        let population = Population {
            subjects: vec![s],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        let fit = crate::fit(&model, &population, &model.default_params, &options).expect("fits");
        let trace = std::fs::read_to_string(fit.trace_path.expect("a trace")).expect("reads");
        let mut lines = trace.lines();
        let head = lines.next().expect("a header");
        let column = head.split(',').position(|c| c == "cond_nll").expect("the column");
        let of = |l: &str| l.split(',').nth(column).unwrap().parse::<f64>().expect("a number");
        (lines.map(of).collect::<Vec<_>>(), at_mode)
    };
    for (what, text, s, kernel) in [
        ("plain", MODEL, subject(), SaemKernel::HMC),
        ("occasions", IOV_MODEL, iov_subject(), SaemKernel::HMC),
        ("modes", &modes, late, jumps.clone()),
        ("mixture", &mixture, subject(), SaemKernel::HMC),
    ] {
        let (still, at_mode) = path(text, &s, &kernel, &format!("no move after 0 {what}"));
        assert_eq!(still.len(), 14, "{what}");
        assert!((still[0] - at_mode).abs() > 0.01, "{what}: starts at the mode's {at_mode}");
        assert!(still.iter().all(|v| (v - still[0]).abs() < 1e-9), "{what} moved: {still:?}");
    }
    let id = "no transition after 0 at a renewal";
    let (proposed, _) = path(MODEL, &subject(), &SaemKernel::HMC, id);
    assert!(proposed.iter().any(|v| (v - proposed[0]).abs() > 1e-6), "not moved: {proposed:?}");
}

/// A chain's first place, and its place after parameters left it without a density, is a draw from
/// `N(mode, H⁻¹)`: as wide as that, not merely off the mode. Where the draw has no density the
/// mode serves.
#[test]
fn a_chain_starts_as_wide_as_its_curvature() {
    let model = parse_model_string(MODEL).expect("parses");
    let (s, p) = (subject(), &model.default_params);
    let (target, options) = (target(&model, &s, p), FitOptions::default());
    let at = Posterior::at(&model, &s, p, None, None, &options).expect("served");
    let mut rng = StdRng::seed_from_u64(3860);
    let n = 4000;
    for start_again in [false, true] {
        let mut kept = Some(at.clone());
        let mut draw = || match start_again {
            true => restart(&model, &s, p, &mut kept, None, &options, &mut rng).expect("a place"),
            false => {
                let c = from_mode(&at, Vec::new(), true, &target, &mut rng).expect("a place");
                (c.z, c.nll)
            }
        };
        // Whitened by `L`, the draws are unit normal.
        let x: Vec<DVector<f64>> = (0..n)
            .map(|_| {
                let (z, nll) = draw();
                assert_eq!(nll, target.nll(&z));
                let d = DVector::from_vec(z) - DVector::from_column_slice(&at.mode);
                at.l.solve_lower_triangular(&d).expect("regular")
            })
            .collect();
        let mean = x.iter().fold(DVector::zeros(2), |a, v| a + v) / f64::from(n);
        let cov = x.iter().fold(DMatrix::zeros(2, 2), |a, v| a + v * v.transpose()) / f64::from(n);
        assert!(mean.norm() < 0.07, "{start_again}: mean {mean}");
        assert!((cov - DMatrix::identity(2, 2)).amax() < 0.1, "{start_again}");
    }
    let bounded = MODEL.replace("ETA_CL ~ 0.09", "ETA_CL ~ 0.09 density semicircle");
    let model = parse_model_string(&bounded).expect("parses");
    let p = &model.default_params;
    let mut kept = Posterior::at(&model, &s, p, None, None, &options);
    let wide = kept.as_mut().expect("served");
    wide.l = DMatrix::identity(2, 2) * 1e3;
    let mode = wide.mode.clone();
    let (z, _) = restart(&model, &s, p, &mut kept, None, &options, &mut rng).expect("a place");
    assert_eq!(z, mode);
}

/// With equal densities at the modes and equal shares the wider posterior has the larger marginal.
#[test]
fn the_likeliest_class_counts_the_width_of_its_posterior() {
    let of = |sd: f64, nll: f64| {
        let l = DMatrix::from_diagonal_element(2, 2, sd);
        let prior = DMatrix::zeros(2, 2);
        let h = prior.clone();
        Some((
            Posterior { mode: vec![0.0; 2], h, l, laplace: true, prior, others: Vec::new() },
            nll,
        ))
    };
    assert_eq!(likeliest_class(&[-0.7, -0.7], &[of(0.5, 3.0), of(0.1, 3.0)]), Some(0));
    assert_eq!(likeliest_class(&[-0.7, -0.7], &[of(0.1, 3.0), of(0.5, 3.0)]), Some(1));
    // Width 25 times against a density e⁵ times as high, then against the prior shares.
    assert_eq!(likeliest_class(&[-0.7, -0.7], &[of(0.5, 8.0), of(0.1, 3.0)]), Some(1));
    assert_eq!(likeliest_class(&[-6.0, -0.01], &[of(0.5, 3.0), of(0.1, 3.0)]), Some(1));
    assert_eq!(likeliest_class(&[0.0, 0.0], &[None, of(0.1, 3.0)]), Some(1));
    assert_eq!(likeliest_class(&[0.0], &[None]), None);
}

/// A subject nothing was observed in has its prior as posterior, an exact normal. In that:
/// - a scale 1.85 times too wide makes two steps a half turn, `x → −x`, which a trajectory of
///   fixed length and step never leaves; the drawn step does.
/// - scales 2 to 3 times too wide put the first step at the stability limit, so that rejections and
///   second tries are common: the moments stay the prior's.
/// - a scale 16 times too wide leaves the second try's own step at that limit, and nothing moves
///   but by a second try with halved steps.
#[test]
fn a_misjudged_scale_changes_neither_the_target_nor_the_reach() {
    let model = parse_model_string(MODEL).expect("parses");
    let mut s = subject();
    (s.obs_times, s.observations, s.obs_cmts, s.cens) = (vec![], vec![], vec![], vec![]);
    let p = &model.default_params;
    let target = target(&model, &s, p);
    let at = Posterior::at(&model, &s, p, None, None, &FitOptions::default()).expect("the prior");
    assert!(at.mode.iter().all(|m| m.abs() < 1e-12));
    assert!((&at.l - &p.omega.chol).amax() < 1e-12, "its posterior is not its prior: {}", at.l);
    for (scale, n) in [(1.0, 20_000), (1.85, 20_000), (2.4, 60_000), (3.0, 60_000), (16.0, 20_000)]
    {
        let l = &at.l * scale;
        let mut rng = StdRng::seed_from_u64(3784);
        let mut chain = Chain { nll: target.nll(&at.mode), z: at.mode.clone(), at: None };
        let (mut square, mut moved) = ([0.0; 2], 0);
        for _ in 0..n {
            moved += usize::from(transition(&mut chain, &l, &target, &mut rng) == Some(true));
            for d in 0..2 {
                square[d] += chain.z[d].powi(2) / n as f64;
            }
        }
        for d in 0..2 {
            let ratio = square[d] / p.omega.matrix[(d, d)];
            assert!((ratio - 1.0).abs() < 0.05, "scale {scale}, η{d}: variance ratio {ratio}");
        }
        println!("scale {scale}: {moved} of {n} moved");
        assert!(3 * moved > n, "scale {scale}: {moved} of {n} moved");
    }
}

/// The step is drawn, not read off the chain: on a normal posterior a trajectory's end is then an
/// affine function of its start, for the same draws.
#[test]
fn the_step_does_not_depend_on_the_state() {
    let model = parse_model_string(MODEL).expect("parses");
    let mut s = subject();
    (s.obs_times, s.observations, s.obs_cmts, s.cens) = (vec![], vec![], vec![], vec![]);
    let p = &model.default_params;
    let target = target(&model, &s, p);
    let l = &p.omega.chol;
    let affine = (0..20)
        .filter(|&seed| {
            let end = |at: f64| {
                let z: Vec<f64> = (0..2).map(|d| at * l[(d, d)]).collect();
                let mut chain = Chain { nll: target.nll(&z), z, at: None };
                transition(&mut chain, l, &target, &mut StdRng::seed_from_u64(seed));
                chain.z
            };
            let (a, b, c) = (end(0.0), end(0.3), end(0.6));
            (0..2).all(|d| (a[d] - 2.0 * b[d] + c[d]).abs() < 1e-12)
        })
        .count();
    // The others were rejected from one of the three starts.
    assert!(affine >= 17, "{affine} of 20");
}

/// The second try leaves the posterior alone: between any two ends the flow `e^{−H}·(1−α)·`
/// acceptance, where it is tried again, is the same both ways. (The draws themselves would show a
/// missing factor only after 10⁵ transitions, a hard edge in the posterior included.)
#[test]
fn a_second_try_balances_its_two_ends() {
    let flow = |h: f64, to: f64, a: f64, b: f64| {
        let again = f64::from(u8::from(tried_again(a)));
        (-h).exp() * (1.0 - a) * again * second_try(h, to, a, b).min(1.0)
    };
    for (h, to) in [(1.0, 1.0), (0.4, 2.3), (3.0, 0.7)] {
        for (a, b) in [(0.0, 0.0), (0.0, 0.16), (0.12, 0.05), (0.1, 0.6), (0.8, 0.1), (0.5, 1.0)] {
            let (there, back) = (flow(h, to, a, b), flow(to, h, b, a));
            assert!((there - back).abs() < 1e-14, "{h} to {to}, α {a} and {b}: {there}, {back}");
        }
    }
}

/// Where Gauss-Newton does not settle from the last mode, the full search finds the mode.
#[test]
fn an_unsettled_step_is_not_a_mode() {
    let model = parse_model_string(MODEL).expect("parses");
    let (s, p) = (subject(), &model.default_params);
    let at = |warm: Option<&[f64]>| {
        Posterior::at(&model, &s, p, warm, None, &FitOptions::default()).expect("served").mode
    };
    let mode = at(None);
    for warm in [[2.5, -2.0], [-3.0, 1.5], [0.1, 0.1]] {
        for (got, want) in at(Some(&warm)).iter().zip(&mode) {
            assert!((got - want).abs() < 1e-2, "from {warm:?}: {got}, the mode {want}");
        }
    }
}

/// A search that stops short of its own tolerance has not found the mode: its end is followed
/// until it settles, or is no posterior. The premise, that a search of so few iterations ends
/// away from the mode uncertified, is checked on the search itself.
#[test]
fn a_search_that_stops_short_is_not_a_mode() {
    let options = |inner_maxiter| FitOptions {
        method: EstimationMethod::Saem,
        inner_maxiter,
        ..FitOptions::default()
    };
    let mut short = 0;
    for (text, s) in [(MODEL, subject()), (IOV_MODEL, iov_subject())] {
        let model = parse_model_string(text).expect("parses");
        let p = &model.default_params;
        let mode = Posterior::at(&model, &s, p, None, None, &options(200)).expect("served").mode;
        let off = |z: &[f64]| z.iter().zip(&mode).map(|(a, b)| (a - b).abs()).sum::<f64>();
        for iterations in 1..=3 {
            let o = options(iterations);
            let ebe = find_ebe_for_stage(&model, &s, p, iterations, o.inner_tol, None, None, 0, &o);
            let end: Vec<f64> =
                ebe.eta.iter().chain(ebe.kappas.iter().flat_map(|k| k.iter())).copied().collect();
            println!("{iterations}: converged {}, {} from the mode", ebe.converged, off(&end));
            short += usize::from(!ebe.converged && off(&end) > 0.05);
            let o = FitOptions { inner_restarts: 0, ..o };
            if let Some(at) = Posterior::at(&model, &s, p, None, None, &o) {
                assert!(off(&at.mode) < 1e-2, "{:?} for the mode {mode:?}", at.mode);
            }
        }
    }
    assert!(short > 0, "no search stopped short: the test sees nothing");
}

/// Gauss-Newton can step over the edge of a density that vanishes there and settle outside, on the
/// data's own optimum. That is not taken for the mode.
#[test]
fn a_mode_is_inside_the_support_of_a_density() {
    for kind in ["symtriangular", "epanechnikov", "semicircle"] {
        let text = MODEL.replace("ETA_CL ~ 0.09", &format!("ETA_CL ~ 0.09 density {kind}"));
        let model = parse_model_string(&text).expect(kind);
        let (mut s, p) = (subject(), &model.default_params);
        for cl in [5.0, 7.0, 9.0] {
            s.observations = s.obs_times.iter().map(|t| 5.0 * (-cl / 20.0 * t).exp()).collect();
            let target = target(&model, &s, p);
            let at = |warm: Option<&[f64]>| {
                Posterior::at(&model, &s, p, warm, None, &FitOptions::default()).expect(kind).mode
            };
            // From all over the support, as where the mode was before the parameters moved.
            for i in 0..60 {
                let warm = [-0.55 + 0.1 * (i % 12) as f64, -0.6 + 0.3 * (i / 12) as f64];
                let mode = at(Some(&warm));
                assert!(possible(target.nll(&mode)), "{kind}, {cl}, from {warm:?}: {mode:?}");
            }
        }
    }
}

/// A chain that is outside the support, here with its mode, is put back in one go and then samples
/// the posterior: the moments of two effects, by quadrature, with `hmc` and, for a density that
/// ends where it is positive, with the random walk.
#[test]
fn a_chain_outside_the_support_comes_back() {
    for (kind, reach) in [("semicircle", 4.0), ("uniform", 3.0)] {
        let text = MODEL.replace("ETA_CL ~ 0.09", &format!("ETA_CL ~ 0.09 density {kind}"));
        let model = parse_model_string(&text).expect(kind);
        let (mut s, p) = (subject(), &model.default_params);
        // The data's optimum is at the edge.
        s.observations = s.obs_times.iter().map(|t| 5.0 * (-0.27 * t).exp()).collect();
        let target = target(&model, &s, p);
        let edge = (reach * 0.09f64).sqrt();
        let (mut mass, mut mean) = (0.0, vec![0.0; 2]);
        let mut second = DMatrix::<f64>::zeros(2, 2);
        let (n, lowest) = (400, target.nll(&[0.8 * edge, 0.0]));
        for i in 0..n * n {
            let unit = |i: usize| -1.0 + 2.0 * (i as f64 + 0.5) / n as f64;
            let z = [edge * unit(i % n), 1.5 * unit(i / n)];
            let w = (lowest - target.nll(&z)).exp();
            mass += w;
            for a in 0..2 {
                mean[a] += w * z[a];
                (0..2).for_each(|b| second[(a, b)] += w * z[a] * z[b]);
            }
        }
        mean.iter_mut().for_each(|m| *m /= mass);
        let cov = DMatrix::from_fn(2, 2, |a, b| second[(a, b)] / mass - mean[a] * mean[b]);

        let far = vec![edge + 0.2, 0.0];
        assert!(!possible(target.nll(&far)), "{kind}: premise");
        let mut rng = StdRng::seed_from_u64(3784);
        let (l, prior) = (DMatrix::identity(2, 2), DMatrix::zeros(2, 2));
        let mut at = Some(Posterior {
            mode: far,
            h: l.clone(),
            l,
            laplace: true,
            prior,
            others: Vec::new(),
        });
        let options = FitOptions::default();
        let (mut z, mut nll) =
            restart(&model, &s, p, &mut at, None, &options, &mut rng).expect("a mode");
        assert!(possible(nll) && z[0].abs() <= edge, "{kind}: put at {z:?}");
        let draws: Vec<Vec<f64>> = if kind == "semicircle" {
            let l = at.expect("a posterior").l;
            let mut chain = Chain { nll, z, at: None };
            let mut next = || {
                transition(&mut chain, &l, &target, &mut rng);
                chain.z.clone()
            };
            (0..160_000).map(|_| next()).collect()
        } else {
            let mut scratch = MhScratch::default();
            scratch.begin_subject(&model, &s, &p.theta, 2);
            let mut next = || {
                nll = mh_steps(
                    &mut z,
                    nll,
                    &s,
                    &model,
                    &p.theta,
                    &p.omega,
                    &p.sigma.values,
                    0.5,
                    None,
                    &mut rng,
                    8,
                    &mut scratch,
                    None,
                    None,
                )
                .1;
                z.clone()
            };
            (0..160_000).map(|_| next()).collect()
        };
        for part in draws.chunks(40_000) {
            let n = part.len() as f64;
            let m = part.iter().map(|z| z[0]).sum::<f64>() / n;
            let v = part.iter().map(|z| (z[0] - m).powi(2)).sum::<f64>() / n;
            println!("BACK {kind}: mean {m:.4} of {:.4}, variance {:.3}", mean[0], v / cov[(0, 0)]);
        }
        assert_moments(kind, &draws, &mean, &cov);
    }
}

/// Far down the tail of a two-compartment posterior, flat in absorption and volume together, the
/// curvature is 30 times the mode's and the first step is unstable. A chain there has to come
/// back at the rate the posterior asks for: with the second try half of them do within 25
/// transitions; without it in about 900.
#[test]
fn a_chain_comes_back_from_a_narrow_tail() {
    let text = std::fs::read_to_string("examples/two_cpt_oral_cov.ferx").expect("reads");
    let model = crate::parser::model_parser::parse_full_model(&text).expect("parses").model;
    let data = std::path::Path::new("data/two_cpt_oral_cov.csv");
    let population = crate::io::datareader::read_nonmem_csv(data, None, None).expect("reads");
    let s = population.subjects.iter().find(|s| s.id == "24").expect("subject 24");
    // Where a long fit had left the parameters and this subject's chain.
    let mut p = model.default_params.clone();
    p.theta = vec![4.9203, 47.092, 9.6739, 94.807, 1.2160, 0.75564, 0.54713];
    let omega = DVector::from_vec(vec![0.11058, 0.12130, 0.049188, 0.034765, 0.21142]);
    p.omega = OmegaMatrix::from_matrix(
        DMatrix::from_diagonal(&omega),
        p.omega.eta_names.clone(),
        p.omega.diagonal,
    );
    p.sigma.values = vec![0.018425];
    let far = vec![-0.4583, -0.56116, -0.091929, -0.17991, -1.13223];
    let target = target(&model, s, &p);
    let at = Posterior::at(&model, s, &p, None, None, &FitOptions::default()).expect("served");
    let ka = 4;
    assert!((at.mode[ka] + 0.613).abs() < 0.02, "the mode is at {:?}", at.mode);
    let back = (0..40)
        .filter(|&seed| {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut chain = Chain { nll: target.nll(&far), z: far.clone(), at: None };
            (0..150).any(|_| {
                transition(&mut chain, &at.l, &target, &mut rng);
                chain.z[ka] > 0.5 * (at.mode[ka] + far[ka])
            })
        })
        .count();
    assert!(back >= 35, "{back} of 40 chains came back within 150 transitions");
}

fn normal(d: usize, rng: &mut StdRng) -> DVector<f64> {
    DVector::from_fn(d, |_, _| rng.sample::<f64, _>(StandardNormal))
}

fn point(target: &Target<'_>, z: DVector<f64>, p: DVector<f64>) -> Point {
    Point { at: target.nll_gradient(z.as_slice(), None).expect("defined"), z, p }
}

/// The second try's trajectory is its own inverse wherever it is taken: from its end with the
/// momentum reversed it comes back to its start, which is what lets it be accepted as a
/// Metropolis proposal. It is so because an end from which fewer halvings pass is refused: every
/// trajectory refused here would, taken all the same, not have come back.
#[test]
fn a_refined_trajectory_returns_from_its_end() {
    let model = parse_model_string(MODEL).expect("parses");
    let (s, p) = (subject(), &model.default_params);
    let target = target(&model, &s, p);
    let at = Posterior::at(&model, &s, p, None, None, &FitOptions::default()).expect("served");
    let Trajectory { step, steps } = Trajectory::unit_normal(2);
    let steps = RETRY * steps;
    let mut rng = StdRng::seed_from_u64(3);
    let (mut taken, mut refused) = ([0; HALVINGS as usize + 1], [0; HALVINGS as usize + 1]);
    for i in 0..12_000 {
        // From the second try's own step to 24 times it, so that every number of halvings occurs.
        let step = step / RETRY as f64 * (1 + i % 24) as f64;
        let z = DVector::from_column_slice(&at.mode) + &at.l * normal(2, &mut rng) * 1.5;
        let from = point(&target, z, normal(2, &mut rng));
        // The trajectory without the look back.
        let first = |from: &Point| {
            (0..=HALVINGS).find_map(|h| {
                let (fine, within) = (1_usize << h, tolerance());
                let end =
                    from.leapfrog(1.0, &at.l, &target, step / fine as f64, steps * fine, within);
                Some((h as usize, end?))
            })
        };
        let reversed = |end: Point| Point { p: -end.p, ..end };
        let home = |back: Option<Point>| {
            back.is_some_and(|b| (&b.z - &from.z).amax() < 1e-9 && (&b.p + &from.p).amax() < 1e-9)
        };
        let Some((halvings, unchecked)) = first(&from) else { continue };
        match from.refined(&at.l, &target, step, steps) {
            Some(end) => {
                assert_eq!((&end.z, &end.p), (&unchecked.z, &unchecked.p));
                taken[halvings] += 1;
                assert!(home(reversed(end).refined(&at.l, &target, step, steps)), "start {i}");
            }
            None => {
                refused[halvings] += 1;
                assert!(!home(first(&reversed(unchecked)).map(|(_, b)| b)), "start {i}");
            }
        }
    }
    println!("taken {taken:?}, refused {refused:?} by halvings");
    assert!(taken.iter().all(|n| *n > 100), "taken {taken:?}");
    assert!(refused[1..].iter().all(|n| *n > 10) && refused[0] == 0, "refused {refused:?}");
}

/// Where a sixteenth of the step is still too long there is no second try. Here, 20 standard
/// deviations out on a normal posterior with a scale 30 times too wide, the finest trajectory
/// ends lower than it starts more often than not and would be accepted, but on the way the energy
/// is off by more than the tolerance.
#[test]
fn a_trajectory_no_halving_tames_is_refused() {
    let model = parse_model_string(MODEL).expect("parses");
    let mut s = subject();
    (s.obs_times, s.observations, s.obs_cmts, s.cens) = (vec![], vec![], vec![], vec![]);
    let p = &model.default_params;
    let target = target(&model, &s, p);
    let l = &p.omega.chol * 30.0;
    let far = &p.omega.chol * DVector::from_vec(vec![20.0, 0.0]);
    let Trajectory { step, steps } = Trajectory::unit_normal(2);
    let (step, steps) = (step / RETRY as f64, RETRY * steps);
    let mut rng = StdRng::seed_from_u64(16);
    let mut lower = 0;
    for _ in 0..200 {
        let from = point(&target, far.clone(), normal(2, &mut rng));
        assert!(from.refined(&l, &target, step, steps).is_none());
        let finest = from.leapfrog(1.0, &l, &target, step / 16.0, 16 * steps, f64::INFINITY);
        lower += usize::from(finest.expect("defined").energy() < from.energy());
        let mut chain = Chain { nll: from.at.nll, z: far.as_slice().to_vec(), at: None };
        assert_eq!(transition(&mut chain, &l, &target, &mut rng), Some(false));
        assert_eq!(chain.z, far.as_slice());
    }
    assert!(lower > 100, "{lower} of 200 finest trajectories end lower");
}

/// One effect on clearance and volume together and one on absorption, sampled after it is over,
/// with an assay error of 0.03 %: the data fix the level, so the volume, for each absorption
/// rate, and say little about the rate itself.
const TAIL_MODEL: &str = r"
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  omega ETA_V ~ 0.04
  omega ETA_KA ~ 0.25
  sigma PROP ~ 0.0003 (sd) FIX

[individual_parameters]
  CL = TVCL * exp(ETA_V)
  V  = TVV * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP)
";

/// One transition leaves draws from the posterior of [`TAIL_MODEL`] as they are. That posterior is
/// a curved line, 10⁻³ of the prior wide and three times as long upwards in the absorption rate
/// as the curvature at its mode says; in whitened coordinates the curvature along it is 40 times
/// the mode's at the 90 % point and 85 times at the 99 % point, where a fifth of the step is too
/// long. The draws are exact up to their weights: the rate from its profile on a fine grid, the
/// volume from the normal the data leave it at that rate. Half of them are from the upper tenth
/// of the rates alone, and weigh as much less. What this sees is a wrong acceptance: with every
/// second try accepted the mean of `−log p` rises by 6 of its standard errors, with the energy
/// left out of the second acceptance by 4.5. A trajectory that does not return changes the
/// moments too little for it (`a_refined_trajectory_returns_from_its_end`).
#[test]
fn one_transition_leaves_draws_from_a_narrow_tail_alone() {
    let model = parse_model_string(TAIL_MODEL).expect("parses");
    let times = [4.0, 8.0, 12.0, 24.0, 48.0, 72.0, 96.0, 120.0];
    let conc = |v: f64, a: f64, t: f64| {
        let ka = 1.5 * a.exp();
        10.0 / v.exp() * ka / (ka - 0.02) * ((-0.02 * t).exp() - (-ka * t).exp())
    };
    let observations: Vec<f64> = (times.iter().enumerate())
        .map(|(j, t)| conc(0.1, 0.6, *t) * (1.0 + 0.0003 * 1.4 * (2.4 * j as f64).sin()))
        .collect();
    let s = Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_cmts: vec![1; 8],
        cens: vec![0; 8],
        obs_times: times.to_vec(),
        observations: observations.clone(),
        ..Default::default()
    };
    let p = &model.default_params;
    let target = target(&model, &s, p);
    let at = Posterior::at(&model, &s, p, None, None, &FitOptions::default()).expect("served");
    // The volume the data ask for at a rate, and its standard deviation.
    let volume = |a: f64| {
        (times.iter().zip(&observations).map(|(t, y)| (conc(0.0, a, *t) / y).ln()).sum::<f64>())
            / 8.0
    };
    let sd = 0.0003 / 8.0_f64.sqrt();
    let (low, width, cells) = (-1.0, 0.005, 1000);
    let mid = |k: usize| low + (k as f64 + 0.5) * width;
    let profile: Vec<f64> = (0..cells).map(|k| target.nll(&[volume(mid(k)), mid(k)])).collect();
    assert!(profile.iter().all(|f| f.is_finite()));
    let least = profile.iter().copied().fold(f64::INFINITY, f64::min);
    let mut total = 0.0;
    let cumulative: Vec<f64> = (profile.iter())
        .map(|f| {
            total += (least - f).exp();
            total
        })
        .collect();
    // The cells of the upper tail, and the mass below them.
    let tail = ((1.0 - low) / width) as usize;
    let below = cumulative[tail - 1];
    let mut rng = StdRng::seed_from_u64(5);
    let n = 40_000;
    let Trajectory { step, steps } = Trajectory::unit_normal(2);
    let (mut halved, mut moved) = (0, 0);
    // The weight of each draw, and what the transition changed in each statistic.
    let (mut weights, mut changes) = (Vec::new(), Vec::new());
    for i in 0..n {
        let from = if i % 2 == 0 { 0.0 } else { below };
        let u = from + rng.random::<f64>() * (total - from);
        let k = cumulative.partition_point(|c| *c < u).min(cells - 1);
        let a = low + (k as f64 + rng.random::<f64>()) * width;
        let x = rng.sample::<f64, _>(StandardNormal);
        let z = vec![volume(a) + sd * x, a];
        let nll = target.nll(&z);
        // A cell of the tail is drawn `1 + total / (total − below)` times as often as its mass.
        let often = if k < tail { 1.0 } else { 1.0 + total / (total - below) };
        weights.push((profile[k] - nll + 0.5 * x * x).exp() / often);
        let from = point(&target, DVector::from_column_slice(&z), normal(2, &mut rng));
        let fifth = from.leapfrog(1.0, &at.l, &target, step / 5.0, 5 * steps, tolerance());
        halved += usize::from(fifth.is_none());
        let mut chain = Chain { nll, z: z.clone(), at: None };
        moved += usize::from(transition(&mut chain, &at.l, &target, &mut rng) == Some(true));
        let of = |z: &[f64], nll: f64| {
            let tail = |high: bool| f64::from(u8::from(high));
            [nll, z[1], z[1] * z[1], z[0], z[0] * z[1], tail(z[1] > 1.0), tail(z[1] < 0.25)]
        };
        let (before, after) = (of(&z, nll), of(&chain.z, chain.nll));
        changes.push(std::array::from_fn::<f64, 7, _>(|j| after[j] - before[j]));
    }
    let sum: f64 = weights.iter().sum();
    let effective = sum * sum / weights.iter().map(|w| w * w).sum::<f64>();
    println!("{halved} second tries need a halving, {moved} moved, {effective:.0} effective draws");
    for j in 0..7 {
        let mean = weights.iter().zip(&changes).map(|(w, c)| w * c[j]).sum::<f64>() / sum;
        let error =
            weights.iter().zip(&changes).map(|(w, c)| (w * (c[j] - mean)).powi(2)).sum::<f64>();
        let t = mean * sum / error.sqrt();
        println!("statistic {j}: change {mean:.3e}, t {t:.2}");
        assert!(t.abs() < 3.5, "statistic {j} changes by {mean:.3e}, t = {t:.2}");
    }
    assert!(effective > 0.5 * n as f64, "{effective} effective draws of {n}");
    assert!(halved > n / 100, "{halved} of {n} second tries need a halving");
}

/// A solve kept across an M-step gives what a new one does: after a mu-referenced θ moved with its
/// η, and Ω and σ changed. Checked against the native value and central differences of it, with
/// the forward's own directions, with a reverse, and with the reverse left for later.
#[test]
fn a_kept_solve_weighed_again_is_a_new_one() {
    let frem = Subject {
        obs_times: vec![0.0, 1.0, 8.0],
        observations: vec![75.0, 4.1, 1.6],
        obs_cmts: vec![1; 3],
        cens: vec![0; 3],
        fremtype: vec![100, 0, 0],
        ..subject()
    };
    let censored = Subject { cens: vec![0, 1], ..subject() };
    let m3 = format!("{MODEL}\n[fit_options]\n  bloq_method = m3\n");
    let combined = MODEL.replace("~ proportional(PROP)", "~ combined(PROP, ADD)");
    let combined = combined.replace("PROP ~ 0.04\n", "PROP ~ 0.04\n  sigma ADD ~ 0.3\n");
    #[cfg(feature = "survival")]
    let event = |time: f64, s: Subject| Subject {
        obs_records: vec![ObsRecord::Event {
            time,
            event_type: EventType::Exact,
            entry_time: 0.0,
            cmt: if s.doses.is_empty() { 2 } else { 3 },
        }],
        ..s
    };
    #[cfg(feature = "survival")]
    let joint =
        example("examples/pktte_joint.ferx") + "  ode_reltol = 1e-11\n  ode_abstol = 1e-13\n";
    let cases = [
        ("plain", MODEL, subject()),
        ("occasions", IOV_MODEL, iov_subject()),
        ("FREM", FREM_MODEL, frem),
        ("censored", &m3, censored),
        ("two σ", &combined, subject()),
        #[cfg(feature = "survival")]
        ("an event", &example("examples/tte_gompertz.ferx"), event(61.0, Subject::default())),
        #[cfg(feature = "survival")]
        ("an event in the ODE", &joint, event(30.0, Subject { obs_cmts: vec![2; 2], ..subject() })),
    ];
    for (label, text, s) in cases {
        let model = parse_model_string(text).expect("parses");
        // The θ of the first η.
        let anchor = &model.mu_refs[&model.eta_names[0]].theta_name;
        let anchor = model.theta_names.iter().position(|t| t == anchor).expect("declared");
        let mut after = model.default_params.clone();
        let n = model.n_eta + 2 * model.n_kappa;
        let z: Vec<f64> = (0..n).map(|d| [0.21, -0.13, 0.17][d % 3]).collect();
        // The first η's θ up by 0.1, the η down by as much; everything else about the prior and σ new.
        after.theta[anchor] *= 0.1_f64.exp();
        let mut moved = z.clone();
        moved[0] -= 0.1;
        after.omega = OmegaMatrix::from_matrix(
            &after.omega.matrix * 1.7,
            after.omega.eta_names.clone(),
            after.omega.diagonal,
        );
        after.sigma.values.iter_mut().for_each(|v| *v *= 0.6);
        for theta_score in [false, true] {
            let before = Target { theta_score, ..target(&model, &s, &model.default_params) };
            let now = Target { theta_score, ..target(&model, &s, &after) };
            let weighed = before.nll_gradient(&z, None).expect("a gradient").solve;
            let (value, unweighed) = before.nll_kept(&z);
            assert!((value - before.nll(&z)).abs() < 1e-9 * value.abs(), "{label}: {value}");
            for (how, kept) in [("weighed", Some(weighed)), ("left for later", unweighed)] {
                let got = now.nll_gradient(&moved, kept).expect("a gradient");
                let native = now.nll(&moved);
                let off = (got.nll - native).abs();
                assert!(off < 1e-9 * native.abs(), "{label}, {how}: {} for {native}", got.nll);
                let near = |got: f64, fd: f64, what: &str| {
                    assert!(
                        (got - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                        "{label}, {how}, {what}: {got}, FD {fd}"
                    );
                };
                for d in 0..n {
                    let h = if n == 3 && d == 2 && label == "FREM" { 1e-4 } else { 1e-5 };
                    let at = |by: f64| {
                        let mut z = moved.clone();
                        z[d] += by;
                        now.nll(&z)
                    };
                    near(got.gradient[d], (at(h) - at(-h)) / (2.0 * h), "a random effect");
                }
                // Not in the θ that moved: its raw derivative carries `1/θ`.
                for (t, d) in got.solve.d_theta.iter().take(model.n_theta).enumerate() {
                    if t == anchor {
                        continue;
                    }
                    let h = 1e-5 * after.theta[t];
                    let at = |by: f64| {
                        let mut p = after.clone();
                        p.theta[t] += by;
                        target(&model, &s, &p).nll(&moved)
                    };
                    near(*d, (at(h) - at(-h)) / (2.0 * h), "a θ");
                }
                assert_eq!(
                    got.solve.d_theta.is_empty(),
                    !theta_score && n <= 3 && (how == "weighed" || s.observations.is_empty())
                );
            }
        }
    }
}

fn example(path: &str) -> String {
    std::fs::read_to_string(path).expect("reads")
}

/// A step that moves the predictions at a chain's state drops its solve. (Every fit of a test
/// build compares each solve it uses again with a new one.)
/// - the rescaling of an η (PX);
/// - a covariate that varies within a subject;
/// - a θ without a gain, which the joint step leaves to the plain one: a count's dispersion, and a
///   volume far from the data in a joint model;
/// - with occasion effects, none of them.
#[test]
fn a_step_that_moves_the_predictions_drops_the_solves() {
    use crate::estimation::saem_shift::tests::exponent_fixture;
    let (model, population) = exponent_fixture();
    let run = |model: &CompiledModel, population: &Population, saem_px: bool| {
        let options = FitOptions {
            method: EstimationMethod::Saem,
            saem_kernel: SaemKernel::HMC,
            saem_px,
            saem_n_exploration: 40,
            saem_n_convergence: 20,
            run_covariance_step: false,
            verbose: false,
            ..FitOptions::default()
        };
        crate::fit(model, population, &model.default_params, &options).expect("fits")
    };
    run(&model, &population, true);
    let mut varying = population;
    for s in &mut varying.subjects {
        let wt = s.covariates["WT"];
        let at = |k: usize| [("WT".to_string(), wt * (1.0 + 0.1 * k as f64))].into_iter().collect();
        s.obs_covariates = (0..s.obs_times.len()).map(at).collect();
        s.dose_covariates = vec![at(0)];
    }
    let covariate = MODEL
        .replace("  omega ETA_CL", "  theta BWT(0.5, 0.01, 3.0)\n  omega ETA_CL")
        .replace(
            "[individual_parameters]\n",
            "[covariates]\n  WT continuous\n\n[individual_parameters]\n",
        )
        .replace("TVCL * exp(ETA_CL)", "TVCL * (WT/70)^BWT * exp(ETA_CL)");
    let model = parse_model_string(&covariate).expect("parses");
    run(&model, &varying, false);
    let occasions = |i: usize| Subject { id: i.to_string(), ..iov_subject() };
    let occasions = Population { subjects: (0..6).map(occasions).collect(), ..varying };
    run(&parse_model_string(IOV_MODEL).expect("parses"), &occasions, false);
    #[cfg(feature = "survival")]
    for (model, data, from) in [
        ("nonmem_anchor/count_nb.ferx", "nonmem_anchor/count_nb.csv", ["", ""]),
        ("examples/pktte_joint.ferx", "data/pktte_joint.csv", ["TVV(10.0", "TVV(2.0"]),
    ] {
        let text = example(model).replace(from[0], from[1]);
        let parsed = crate::parser::model_parser::parse_full_model(&text).expect("parses");
        let decls = &parsed.covariate_decls;
        let population =
            crate::api::read_population_for(&parsed.model, decls, data, None, None, None, &[]);
        run(&parsed.model, &population.expect("reads").0, false);
    }
}

/// Which η a shift can undo is read off the model: not one another line reads, nor one whose θ
/// goes somewhere else too.
#[test]
fn the_etas_of_a_shift_that_keeps_the_predictions() {
    let v = "TVV * exp(ETA_V)";
    let cases = [
        ("each its own", MODEL.to_string(), vec![0, 1]),
        ("η shared", MODEL.replace(v, "TVV * exp(ETA_V + 0.5 * ETA_CL)"), vec![1]),
        ("θ shared", MODEL.replace(v, "TVV * TVCL * exp(ETA_V)"), vec![]),
        (
            "its parameter assigned again",
            MODEL.replace(v, &format!("{v}\n  CL = CL * exp(0.5 * ETA_CL)")),
            vec![1],
        ),
        (
            "assigned again in a branch",
            MODEL.replace(v, &format!("{v}\n  if (WT > 70) {{\n    CL = CL * exp(0.5 * ETA_CL)\n  }}")),
            vec![1],
        ),
        ("a dose attribute", MODEL.replace(v, &format!("{v}\n  LAGTIME = TVCL / 100")), vec![1]),
        (
            "a θ that picks a branch",
            MODEL.replace(
                v,
                &format!("{v}\n  if (TVV > 1) {{\n    X = 1\n  }} else {{\n    X = 2\n  }}\n  LAGTIME = 0.01 * X"),
            ),
            vec![0],
        ),
        (
            "an η that picks a branch",
            MODEL.replace(
                v,
                &format!("{v}\n  X = 1\n  if (ETA_CL > 0) {{\n    X = 2\n  }}\n  LAGTIME = 0.01 * X"),
            ),
            vec![1],
        ),
        #[cfg(feature = "survival")]
        ("an event's", example("examples/tte_gompertz.ferx"), vec![0]),
    ];
    for (label, text, want) in cases {
        let model = parse_model_string(&text).unwrap_or_else(|e| panic!("{label}: {e}"));
        assert_eq!(model.indiv_param_partials.exclusive_etas(), want, "{label}");
    }
}

/// Where a second parameter reads the η of a mu-referenced θ, moving both changes the
/// predictions: no solve is kept, and the fit finds the data's θ.
#[test]
fn a_shared_random_effect_is_not_kept() {
    let shared = MODEL.replace("exp(ETA_V)", "exp(ETA_V + 0.5 * ETA_CL)");
    let model = parse_model_string(&shared).expect("parses");
    let subjects = (0..24)
        .map(|i| {
            let u = |a: usize| 2.0 * ((i * a % 24) as f64 + 0.5) / 24.0 - 1.0;
            let (e, f) = (0.5 * u(5), 0.35 * u(7));
            let (cl, v) = (4.0 * e.exp(), 25.0 * (f + 0.5 * e).exp());
            let obs_times = vec![1.0, 3.0, 6.0, 12.0];
            let noise = |j: usize| 1.0 + 0.04 * (2.4 * (i * 4 + j) as f64).sin();
            let c = |(j, t): (usize, &f64)| 100.0 / v * (-cl / v * t).exp() * noise(j);
            Subject {
                id: i.to_string(),
                observations: obs_times.iter().enumerate().map(c).collect(),
                obs_cmts: vec![1; 4],
                cens: vec![0; 4],
                obs_times,
                ..subject()
            }
        })
        .collect();
    let fit = fit_hmc(&model, subjects, &[]);
    for (t, want) in [(0, 4.0), (1, 25.0)] {
        assert!((fit.theta[t] / want - 1.0).abs() < 0.03, "θ[{t}] {}, data {want}", fit.theta[t]);
    }
    assert!(fit.sigma[0] < 0.04, "σ {}", fit.sigma[0]);
}

/// A covariate group whose θ or η a condition or a dose attribute reads too: its step moves the
/// predictions, and the fit uses no solve made before it (a test build checks every one it uses).
#[test]
fn a_group_read_elsewhere_keeps_no_solve() {
    let group = MODEL
        .replace("  omega ETA_CL", "  theta TH_WT(0.55, 0.05, 2.0)\n  omega ETA_CL")
        .replace("TVCL * exp", "TVCL * (WT/70)^TH_WT * exp");
    let (_, population) = crate::estimation::saem_shift::tests::exponent_fixture();
    let with = |line: &str| group.replace("exp(ETA_V)", &format!("exp(ETA_V)\n  {line}"));
    let branch = |c: &str| {
        with(&format!("S = 1\n  if ({c}) {{\n    S = 3\n  }}\n  LAGT = 0.1 * S"))
            .replace("v=V)", "v=V, lagtime=LAGT)")
    };
    // (By name, so for an ODE model.)
    let dose = with("ALAG1 = 0.5 * TH_WT").replace(
        "pk one_cpt_iv(cl=CL, v=V)",
        "ode(obs_cmt=central, states=[central])\n[odes]\n  d/dt(central) = -CL/V * central\n\
         [scaling]\n  obs_scale = V",
    );
    for (text, groups) in [(branch("TH_WT > 0.6"), 1), (branch("ETA_CL > 0"), 0), (dose, 1)] {
        let model = parse_model_string(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
        assert_eq!(model.covariate_mu_refs.len(), groups, "{text}");

        let fit = fit_hmc(&model, population.subjects.clone(), &["WT"]);
        assert!(fit.theta.iter().all(|t| t.is_finite()), "{text}: {:?}", fit.theta);
    }
}

/// A reader that the static reading does not know: what it found is taken out of the model. The
/// first step that signs is checked against new solves, and the fit then uses none across an
/// M-step (a test build checks every one it uses). For a mu shift and for a covariate group.
#[test]
fn an_unknown_reader_is_found_at_the_first_signed_step() {
    use ferx_model::internal::CovariateMuRefFields;
    let (_, population) = crate::estimation::saem_shift::tests::exponent_fixture();
    let subjects = || population.subjects.clone();
    let mut shift = parse_model_string(&MODEL.replace("exp(ETA_V)", "exp(ETA_V + 0.5 * ETA_CL)"))
        .expect("parses");
    assert_eq!(shift.indiv_param_partials.exclusive_etas(), [1]);
    let known = fit_hmc(&shift, subjects(), &["WT"]);
    *shift.indiv_param_partials.exclusive_etas_mut() = vec![0, 1];
    let found = fit_hmc(&shift, subjects(), &["WT"]);
    for (a, b) in known.theta.iter().zip(&found.theta) {
        assert!((a / b - 1.0).abs() < 1e-6, "{:?}, {:?}", known.theta, found.theta);
    }
    let text = MODEL
        .replace("  omega ETA_CL", "  theta TH_WT(0.55, 0.05, 2.0)\n  omega ETA_CL")
        .replace("TVCL * exp", "TVCL * (WT/70)^TH_WT * exp")
        .replace("exp(ETA_V)", "exp(ETA_V)\n  ALAG1 = 0.5 * TH_WT")
        .replace(
            "pk one_cpt_iv(cl=CL, v=V)",
            "ode(obs_cmt=central, states=[central])\n[odes]\n  d/dt(central) = -CL/V * central\n\
             [scaling]\n  obs_scale = V",
        );
    let mut group = parse_model_string(&text).expect("parses");
    assert!(group.covariate_mu_refs[0].moves_predictions());
    *group.covariate_mu_refs[0].moves_predictions_mut() = false;
    fit_hmc(&group, subjects(), &["WT"]);
}

/// The kernel reproduces the posterior's exact moments, by quadrature, on nonlinear models: over
/// two η, jointly over an η and two occasions' κ, and with a covariate row, a residual η, a
/// density that is not normal, a censored row and log-transformed data.
#[test]
fn hmc_samples_the_exact_posterior() {
    let covariate = Subject {
        fremtype: vec![100, 0, 0, 0],
        observations: vec![78.0, 2.0, 4.6, 1.2],
        occasions: vec![1; 4],
        dose_occasions: vec![1; 2],
        ..iov_subject()
    };
    let residual_eta = MODEL
        .replace("  sigma PROP", "  omega ETA_R ~ 0.04\n  sigma PROP")
        .replace("proportional(PROP)", "proportional(PROP)\n  iiv_on_ruv = ETA_R");
    let density = MODEL
        .replace("  omega ETA_CL", "  theta NU(5.0, 3.0, 100.0) FIX\n  omega ETA_CL")
        .replace("omega ETA_V ~ 0.05", "omega ETA_V ~ 0.05 density t(NU)");
    let censored = MODEL.to_string() + "\n[fit_options]\n  bloq_method = m3\n";
    let logged = MODEL.replace("proportional(PROP)", "log_additive(PROP)");
    let in_logs = Subject { observations: vec![4.1_f64.ln(), 1.6_f64.ln()], ..subject() };
    for (label, model, s) in [
        ("eta", MODEL, subject()),
        ("iov", IOV_MODEL, iov_subject()),
        ("a covariate row beside an occasion", FREM_IOV_MODEL, covariate),
        ("a residual η", &residual_eta, subject()),
        ("a t density", &density, subject()),
        ("a censored row", &censored, Subject { cens: vec![0, 1], ..subject() }),
        ("log-transformed data", &logged, in_logs),
    ] {
        let model = parse_model_string(model).expect("parses");
        let p = &model.default_params;
        let target = target(&model, &s, p);
        let at = Posterior::at(&model, &s, p, None, None, &FitOptions::default()).expect("served");
        let d = at.mode.len();
        let prior_sd: Vec<f64> = (0..d)
            .map(|j| match j.checked_sub(model.n_eta) {
                None => p.omega.matrix[(j, j)].sqrt(),
                Some(_) => p.omega_iov.as_ref().expect("a κ").matrix[(0, 0)].sqrt(),
            })
            .collect();
        let (mean, cov) = grid_moments(d, &prior_sd, &mut |z| target.nll(z));
        let mut rng = StdRng::seed_from_u64(2986);
        let mut chain = Chain { nll: target.nll(&at.mode), z: at.mode.clone(), at: None };
        let draws: Vec<Vec<f64>> = (0..20_000)
            .map(|_| {
                transition(&mut chain, &at.l, &target, &mut rng);
                chain.z.clone()
            })
            .collect();
        assert_moments(label, &draws, &mean, &cov);

        // Proposals from the population alone, from a start far out.
        let z: Vec<f64> = prior_sd.iter().map(|sd| 2.0 * sd).collect();
        let mut chain = Chain { nll: target.nll(&z), z, at: None };
        let draws: Vec<Vec<f64>> = (0..400_000)
            .map(|_| {
                from_population(&mut chain, &target, &mut rng);
                chain.z.clone()
            })
            .collect();
        assert!((chain.nll - target.nll(&chain.z)).abs() < 1e-9, "{label}: the chain's value");
        assert_moments(&format!("{label}, population"), &draws[1000..], &mean, &cov);
    }
}

/// One late sample after a dose: a small volume cleared fast and a large one fit it alike. A
/// trajectory stays on its side; with a proposal from the population each side gets its mass.
#[test]
fn proposals_from_the_population_cross_between_modes() {
    let text = MODEL
        .replace("  omega ETA_CL ~ 0.09\n", "")
        .replace("TVCL * exp(ETA_CL)", "TVCL")
        .replace("ETA_V ~ 0.05", "ETA_V ~ 0.25")
        .replace("PROP ~ 0.04", "ADD ~ 0.02 (sd)")
        .replace("proportional(PROP)", "additive(ADD)");
    let model = parse_model_string(&text).expect("parses");
    let p = &model.default_params;
    let late = Subject {
        obs_times: vec![8.0],
        observations: vec![1.4],
        obs_cmts: vec![1],
        cens: vec![0],
        ..subject()
    };
    let target = target(&model, &late, p);
    // The prediction is largest at `V = CL·t = 24`, above the sample: the valley. The mass beyond it,
    // by quadrature.
    let valley = 1.2_f64.ln();
    let grid: Vec<(f64, f64)> =
        (-3000..=3000).map(|k| k as f64 * 1e-3).map(|z| (z, (-target.nll(&[z])).exp())).collect();
    let all: f64 = grid.iter().map(|g| g.1).sum();
    let above = grid.iter().filter(|g| g.0 > valley).map(|g| g.1).sum::<f64>() / all;
    assert!((0.1..0.9).contains(&above), "two modes of mass: {above}, valley at {valley}");

    let at = Posterior::at(&model, &late, p, None, None, &FitOptions::default()).expect("served");
    let share = |population: bool| {
        let mut rng = StdRng::seed_from_u64(7);
        let mut chain = Chain { nll: target.nll(&at.mode), z: at.mode.clone(), at: None };
        let n = 20_000;
        let over = (0..n).filter(|_| {
            if population {
                from_population(&mut chain, &target, &mut rng);
            }
            transition(&mut chain, &at.l, &target, &mut rng);
            chain.z[0] > valley
        });
        over.count() as f64 / n as f64
    };
    let alone = share(false);
    assert!(alone.min(1.0 - alone) < 1e-3, "a trajectory crossed: {alone}");
    let with = share(true);
    assert!((with - above).abs() < 0.03, "{with} above the valley for {above}");
}

/// A proposal from the population is a draw of the effect's own density, not of a normal with its
/// Ω: the prior cancels from the ratio only then. One observation that says little leaves the
/// posterior close to that density.
#[test]
fn proposals_from_the_population_follow_the_effects_density() {
    for density in ["uniform", "t(NU)"] {
        let text = MODEL
            .replace("  omega ETA_CL ~ 0.09\n", "  theta NU(8.0, 3.0, 100.0) FIX\n")
            .replace("TVCL * exp(ETA_CL)", "TVCL")
            .replace("ETA_V ~ 0.05", &format!("ETA_V ~ 0.25 density {density}"))
            .replace("PROP ~ 0.04", "ADD ~ 3.0 (sd)")
            .replace("proportional(PROP)", "additive(ADD)");
        let model = parse_model_string(&text).expect("parses");
        let p = &model.default_params;
        let s = Subject {
            obs_times: vec![8.0],
            observations: vec![1.4],
            obs_cmts: vec![1],
            cens: vec![0],
            ..subject()
        };
        let target = target(&model, &s, p);
        let (mean, cov) = grid_moments(1, &[1.0], &mut |z| target.nll(z));
        let mut rng = StdRng::seed_from_u64(7);
        let mut chain = Chain { nll: target.nll(&[0.0]), z: vec![0.0], at: None };
        let draws: Vec<Vec<f64>> = (0..200_000)
            .map(|_| {
                from_population(&mut chain, &target, &mut rng);
                chain.z.clone()
            })
            .collect();
        assert_moments(density, &draws, &mean, &cov);
    }
}

/// A chain in a hill the mode's list does not have: the proposal at a renewal reaches it from
/// there, by the part of the prior's scale, and keeps the posterior (by quadrature). The mode's own t
/// never leaves such a place.
#[test]
fn the_proposal_from_the_mode_leaves_another_hill() {
    let text = MODEL
        .replace("  omega ETA_V ~ 0.05\n", "")
        .replace("TVV * exp(ETA_V)", "TVV")
        .replace("ETA_CL ~ 0.09", "ETA_CL ~ 1.0")
        .replace("exp(ETA_CL)", "exp(ETA_CL * (ETA_CL * ETA_CL - 1.0))")
        .replace("PROP ~ 0.04", "ADD ~ 0.15 (sd)")
        .replace("proportional(PROP)", "additive(ADD)");
    let model = parse_model_string(&text).expect("parses");
    let p = &model.default_params;
    let s = Subject {
        obs_times: vec![8.0],
        observations: vec![5.0 * (-1.2_f64).exp()],
        obs_cmts: vec![1],
        cens: vec![0],
        ..subject()
    };
    let target = target(&model, &s, p);
    // One mode of the three.
    let at = Posterior::at(&model, &s, p, None, None, &FitOptions::default()).expect("served");
    assert!(at.others.is_empty() && at.laplace);
    let (mean, cov) = grid_moments(1, &[1.0], &mut |z| target.nll(z));
    let mut rng = StdRng::seed_from_u64(7);
    let mut z = vec![if at.mode[0] > 0.5 { -1.0 } else { 1.0 }];
    let draws: Vec<Vec<f64>> = (0..200_000)
        .map(|_| {
            if let Some(chain) = from_mode(&at, z.clone(), false, &target, &mut rng) {
                z = chain.z;
            }
            z.clone()
        })
        .collect();
    assert_moments("from the mode", &draws, &mean, &cov);
}

/// Precise samples of `exp(-CL·t/V)` with `CL ∝ exp(η³ − η)`: η near -1, 0 and 1 give the same
/// curve, with deep valleys between. Searches from the prior find the three, and jumps alone give
/// each its share of the posterior, although they are proposed equally often.
#[test]
fn jumps_give_each_of_three_modes_its_mass() {
    let text = MODEL
        .replace("  omega ETA_V ~ 0.05\n", "")
        .replace("TVV * exp(ETA_V)", "TVV")
        .replace("ETA_CL ~ 0.09", "ETA_CL ~ 1.0")
        .replace("exp(ETA_CL)", "exp(ETA_CL * (ETA_CL * ETA_CL - 1.0))")
        .replace("PROP ~ 0.04", "ADD ~ 0.15 (sd)")
        .replace("proportional(PROP)", "additive(ADD)");
    let model = parse_model_string(&text).expect("parses");
    let p = &model.default_params;
    let s = Subject {
        obs_times: vec![8.0],
        observations: vec![5.0 * (-1.2_f64).exp()],
        obs_cmts: vec![1],
        cens: vec![0],
        ..subject()
    };
    let target = target(&model, &s, p);
    let options = FitOptions::default();
    let at = Posterior::at(&model, &s, p, None, None, &options).expect("served");
    // Standard normal draws of the prior, here one for each side and its centre.
    let at = [-1.0, 0.0, 1.0, 1.0]
        .into_iter()
        .fold(at, |at, n| at.modes(Some(vec![n]), &model, &s, p, None, &options));
    let at = at.modes(None, &model, &s, p, None, &options);
    assert_eq!(at.others.len(), 2, "three modes, each once and kept");

    // A stand-in at a chain's state is no mode: it leaves the list to the ends of the searches,
    // and stays only where there are none.
    let stand = || Posterior::around(&model, &s, p, vec![0.4]).expect("a curvature");
    let found = stand().modes(Some(vec![1.0]), &model, &s, p, None, &options);
    let parts = std::iter::once(&found).chain(found.others.iter().map(|o| &o.1));
    assert!(parts.clone().all(|q| q.laplace && (q.mode[0] - 0.4).abs() > 0.1), "{found:?}");
    let kept = stand().modes(None, &model, &s, p, None, &options);
    assert!(!kept.laplace && kept.mode == [0.4] && kept.others.is_empty(), "{kept:?}");

    let shares = |draws: &[f64]| {
        [-0.5, 0.5, f64::INFINITY]
            .map(|to| draws.iter().filter(|&&z| z < to).count() as f64 / draws.len() as f64)
    };
    let grid: Vec<(f64, f64)> =
        (-4000..=4000).map(|k| k as f64 * 1e-3).map(|z| (z, (-target.nll(&[z])).exp())).collect();
    let all: f64 = grid.iter().map(|g| g.1).sum();
    let exact = [-0.5, 0.5, f64::INFINITY]
        .map(|to| grid.iter().filter(|g| g.0 < to).map(|g| g.1).sum::<f64>() / all);
    assert!(exact[0] > 0.1 && exact[1] - exact[0] > 0.5, "unequal shares: {exact:?}");

    let (mean, cov) = grid_moments(1, &[1.0], &mut |z| target.nll(z));
    let mut rng = StdRng::seed_from_u64(7);
    let mut chain = Chain { nll: target.nll(&at.mode), z: at.mode.clone(), at: None };
    let draws: Vec<Vec<f64>> = (0..200_000)
        .map(|_| {
            jump(&mut chain, &at, &target, &mut rng);
            chain.z.clone()
        })
        .collect();
    let got = shares(&draws.iter().map(|z| z[0]).collect::<Vec<_>>());
    assert!(got.iter().zip(exact).all(|(g, e)| (g - e).abs() < 0.01), "{got:?} for {exact:?}");
    assert_moments("jumps", &draws, &mean, &cov);
}

/// A trajectory does not leave its basin, so the scale, and the burn-in's proposal, are at the lowest mode. In the
/// flip-flop model (absorption and elimination exchanged) the descent from the prior's mode ends
/// in the wrong one for some subject.
#[test]
fn the_mode_is_the_lowest() {
    let read = |p: &str| std::fs::read_to_string(p).expect("reads");
    let model =
        crate::parser::model_parser::parse_full_model(&read("examples/warfarin_ode_lagtime.ferx"))
            .expect("parses")
            .model;
    let data = std::path::Path::new("data/warfarin_ode_lagtime.csv");
    let population = crate::io::datareader::read_nonmem_csv(data, None, None).expect("reads");
    let p = &model.default_params;
    let gains: Vec<f64> = population
        .subjects
        .iter()
        .map(|s| {
            let target = target(&model, s, p);
            let at = Posterior::at(&model, s, p, None, None, &FitOptions::default());
            let descent = find_ebe(&model, s, p, 200, 1e-8, None, None, 0);
            target.nll(descent.eta.as_slice()) - target.nll(&at.expect("served").mode)
        })
        .collect();
    assert!(gains.iter().all(|g| *g > -1e-6), "a mode above the descent's end: {gains:?}");
    assert!(gains.iter().any(|g| *g > 5.0), "premise: no subject has a lower mode: {gains:?}");
}

/// Three random effects of which the data pin two, to 10⁻³ of the prior's sd, and leave the
/// third (`KA`, sampled long after absorption) near its prior.
const SHARP_MODEL: &str = r"
[parameters]
  theta TVCL(0.25, 0.001, 10.0)
  theta TVV(12.0, 0.1, 500.0)
  theta TVKA(1.2, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  omega ETA_V ~ 0.04
  omega ETA_KA ~ 0.25
  sigma PROP ~ 0.0003 (sd) FIX

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP)
";

/// Subject `i` of 24, its parameters spread over the prior and its residuals of the model's size.
fn sharp_subject(i: usize) -> Subject {
    let u = |a: usize| 2.0 * ((i * a % 24) as f64 + 0.5) / 24.0 - 1.0;
    let (cl, v, ka) =
        (0.2 * (0.5 * u(5)).exp(), 10.0 * (0.35 * u(7)).exp(), 1.5 * (0.8 * u(11)).exp());
    let k = cl / v;
    let obs_times = vec![4.0, 8.0, 12.0, 24.0, 48.0, 72.0, 96.0, 120.0];
    let observations = obs_times
        .iter()
        .enumerate()
        .map(|(j, t): (usize, &f64)| {
            let c = 100.0 / v * ka / (ka - k) * ((-k * t).exp() - (-ka * t).exp());
            c * (1.0 + 0.0003 * 1.4 * (2.4 * (i * 8 + j) as f64).sin())
        })
        .collect();
    Subject {
        id: i.to_string(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_cmts: vec![1; 8],
        cens: vec![0; 8],
        obs_times,
        observations,
        ..Default::default()
    }
}

/// The curvature is what lets a chain move when the data inform the effects unequally: in Ω's
/// scale hardly any transition is accepted.
#[test]
fn the_curvature_scales_unequally_informed_effects() {
    let model = parse_model_string(SHARP_MODEL).expect("parses");
    let (s, p) = (sharp_subject(3), &model.default_params);
    let target = target(&model, &s, p);
    let at = Posterior::at(&model, &s, p, None, None, &FitOptions::default()).expect("served");
    let moves = |l: &DMatrix<f64>| {
        let mut rng = StdRng::seed_from_u64(1);
        let mut chain = Chain { nll: target.nll(&at.mode), z: at.mode.clone(), at: None };
        (0..500).filter(|_| transition(&mut chain, l, &target, &mut rng) == Some(true)).count()
    };
    let (ours, prior) = (moves(&at.l), moves(&p.omega.chol));
    assert!(ours > 250 && prior < 25, "of 500 transitions {ours} moved, in Ω's scale {prior}");
}

/// A model whose assay error is known and small: from the prior's mode the chains start hundreds
/// of posterior standard deviations from the data and do not get there.
#[test]
fn a_known_precise_assay_does_not_strand_the_chains() {
    let model = parse_model_string(SHARP_MODEL).expect("parses");
    let fit = fit_hmc(&model, (0..24).map(sharp_subject).collect(), &[]);
    // Uniform on ±0.5, ±0.35, ±0.8: variances 0.083, 0.041, 0.21. The data leave the spread of
    // the absorption rate open: over 10 seeds its estimate is 0.20 to 0.42, mean 0.27.
    for (d, want, within) in [(0, 0.083, 0.25), (1, 0.041, 0.25), (2, 0.27, 0.6)] {
        let got = fit.omega[(d, d)];
        assert!((got / want - 1.0).abs() < within, "Ω[{d}] {got}, data {want}");
    }
    assert!((fit.theta[0] / 0.2 - 1.0).abs() < 0.05, "CL {}", fit.theta[0]);
    assert_eq!(fit.saem_n_subjects_hmc, Some(24));
}

const FREM_MODEL: &str = r"
[parameters]
  theta TVCL(3.0, 0.5, 30.0)
  theta TVV(20.0, 2.0, 200.0)
  theta TV_WT(70.0, 1.0, 200.0) FIX
  block_omega (ETA_CL, ETA_V, ETA_WT_FREM) = [0.09, 0.0, 0.05, 0.0, 0.0, 100.0]
  sigma PROP ~ 0.04
  sigma EPSCOV ~ 1e-6 FIX

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV * exp(ETA_V)

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)

[fit_options]
  frem_predictions = TV_WT/ETA_WT_FREM:100
  frem_sigma = EPSCOV
";

/// A covariate row whose η covaries with clearance's, in a model with an occasion effect.
const FREM_IOV_MODEL: &str = r"
[parameters]
  theta TVCL(3.0, 0.5, 30.0)
  theta TVV(20.0, 2.0, 200.0) FIX
  theta TV_WT(70.0, 1.0, 200.0)
  block_omega (ETA_CL, ETA_WT) = [0.09, 1.5, 100.0]
  kappa K_CL ~ 0.04
  sigma PROP ~ 0.04
  sigma COV ~ 5.0 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL + K_CL)
  V  = TVV

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)

[fit_options]
  frem_predictions = TV_WT/ETA_WT:100
  frem_sigma = COV
";

/// A FREM model: the covariate η is known to 10⁻⁴ of its prior's sd. Scaled by Ω no chain moves,
/// and the residual error takes up part of the spread between subjects. With an occasion effect
/// too every subject is served as without.
#[test]
fn a_frem_fit_keeps_its_pk_variability() {
    let occasions = FREM_MODEL
        .replace("  sigma PROP", "  kappa K_CL ~ 0.01\n  sigma PROP")
        .replace("exp(ETA_CL)", "exp(ETA_CL + K_CL)");
    for (text, occasions) in [(FREM_MODEL, false), (&occasions, true)] {
        a_frem_fit(text, occasions);
    }
}

fn a_frem_fit(text: &str, occasions: bool) {
    let model = parse_model_string(text).expect("parses");
    let n = 20;
    let subjects: Vec<Subject> = (0..n)
        .map(|i| {
            let u = |a: usize| 2.0 * ((i * a % n) as f64 + 0.5) / n as f64 - 1.0;
            let (cl, v) = (3.0 * (0.5 * u(3)).exp(), 20.0 * (0.35 * u(7)).exp());
            let obs_times = vec![0.0, 1.0, 3.0, 6.0, 12.0, 24.0];
            let mut observations: Vec<f64> = obs_times
                .iter()
                .enumerate()
                .map(|(j, t): (usize, &f64)| {
                    let eps = 0.03 * 1.4 * (2.4 * (i * 6 + j) as f64).sin();
                    100.0 / v * (-cl / v * t).exp() * (1.0 + eps)
                })
                .collect();
            observations[0] = 70.0 + 15.0 * u(3);
            Subject {
                id: i.to_string(),
                doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
                obs_cmts: vec![1; 6],
                cens: vec![0; 6],
                fremtype: vec![100, 0, 0, 0, 0, 0],
                occasions: if occasions { vec![1, 1, 1, 2, 2, 2] } else { vec![] },
                dose_occasions: if occasions { vec![1] } else { vec![] },
                obs_times,
                observations,
                ..Default::default()
            }
        })
        .collect();
    let fit = fit_hmc(&model, subjects, &[]);
    assert_eq!(fit.saem_n_subjects_hmc, Some(n), "occasions: {occasions}");
    assert!(!warns(&fit, "no gradient"), "{:?}", fit.warnings);
    assert!(fit.sigma[0] < 0.05, "the PK residual error is {}", fit.sigma[0]);
    // Uniform on ±0.5 and ±0.35: variances 0.083 and 0.041.
    for (d, want) in [(0, 0.083), (1, 0.041)] {
        let got = fit.omega[(d, d)];
        assert!((got / want - 1.0).abs() < 0.3, "Ω[{d}] {got}, data {want}");
    }
}

/// `mstep_damping` caps the joint step of θ and η in exploration as it caps the numerical M-step:
/// held near zero, the exponent stays at its start.
#[test]
fn damping_reaches_the_joint_step() {
    let (model, population) = crate::estimation::saem_shift::tests::exponent_fixture();
    let exponent = |damping| {
        let options = FitOptions {
            method: EstimationMethod::Saem,
            saem_kernel: SaemKernel::HMC,
            saem_mstep_damping: damping,
            saem_n_exploration: 20,
            saem_n_convergence: 0,
            run_covariance_step: false,
            verbose: false,
            ..FitOptions::default()
        };
        let fit = crate::fit(&model, &population, &model.default_params, &options).expect("fits");
        fit.theta[2]
    };
    let (held, free) = (exponent(Some(1e-6)), exponent(None));
    assert!((held - 0.4).abs() < 0.01, "held: BWT {held}");
    assert!((free - 0.75).abs() < 0.05, "free: BWT {free}");
}

/// A θ without a random effect, through a fit: with the plain M-step it has hardly left its start
/// at the end. A subject without observations takes part with its prior, and does not stop it.
#[test]
fn a_fit_reaches_a_theta_without_a_random_effect() {
    let (model, mut population) = crate::estimation::saem_shift::tests::exponent_fixture();
    let mut empty = population.subjects[0].clone();
    empty.id = "dose only".into();
    (empty.obs_times, empty.observations) = (vec![], vec![]);
    (empty.obs_cmts, empty.cens) = (vec![], vec![]);
    population.subjects.push(empty);
    let fit = fit_hmc(&model, population.subjects, &["WT"]);
    assert!((fit.theta[2] - 0.75).abs() < 0.03, "the exponent is {}", fit.theta[2]);
    assert_eq!(fit.saem_n_subjects_hmc, Some(31));
    assert!(!warns(&fit, "estimated parameter(s)"), "{:?}", fit.warnings);
}

fn warns(fit: &FitResult, text: &str) -> bool {
    fit.warnings.iter().any(|w| w.contains(text))
}

/// One subject on the random walk (FREM rows with occasions) keeps its η in the joint step; the
/// others still bring the θ to its value.
#[test]
fn one_subject_on_the_random_walk_does_not_stop_the_joint_step() {
    let (_, population) = crate::estimation::saem_shift::tests::exponent_fixture();
    let text = crate::estimation::saem_shift::tests::EXPONENT_MODEL
        .replace("  sigma PROP", "  kappa KAPPA_V ~ 0.001\n  sigma PROP")
        .replace("exp(ETA_V)", "exp(ETA_V + KAPPA_V)");
    let model = parse_model_string(&text).expect("parses");
    let mut subjects = population.subjects;
    for s in &mut subjects {
        s.occasions = vec![1; 4];
        s.dose_occasions = vec![1];
    }
    subjects[4].id = "no gradient after 0 beside the joint step".into();
    let fit = fit_hmc(&model, subjects, &["WT"]);
    assert_eq!(fit.saem_n_subjects_hmc, Some(29));
    // From 0.4. With an error of 0.03 % the walk hardly moves that subject, and where it stands
    // shifts the estimate: over five seeds 0.62 to 0.77, and 0.67 to 0.78 before the exploration
    // corrected its draws; 0.765 with every subject on hmc.
    assert!((fit.theta[2] - 0.7).abs() < 0.15, "the exponent is {}", fit.theta[2]);
    assert!(warns(&fit, "1 of 30 subjects have no gradient"), "{:?}", fit.warnings);
    assert!(!warns(&fit, "estimated parameter(s)"), "{:?}", fit.warnings);
}

/// [`EXPONENT_MODEL`](crate::estimation::saem_shift::tests::EXPONENT_MODEL) with an occasion
/// effect, and subject 4 called `id`.
fn occasions_with(id: &str) -> (CompiledModel, Vec<Subject>) {
    let (_, population) = crate::estimation::saem_shift::tests::exponent_fixture();
    let text = crate::estimation::saem_shift::tests::EXPONENT_MODEL
        .replace("  sigma PROP", "  kappa KAPPA_V ~ 0.001\n  sigma PROP")
        .replace("exp(ETA_V)", "exp(ETA_V + KAPPA_V)");
    let mut subjects = population.subjects;
    for s in &mut subjects {
        s.occasions = vec![1; 4];
        s.dose_occasions = vec![1];
    }
    subjects[4].id = id.into();
    (parse_model_string(&text).expect("parses"), subjects)
}

/// A subject that loses its gradient after the burn-in keeps its posterior, and from then on the
/// random walk serves it:
/// - its chain goes on moving, and the fit does not count it among those that stood still;
/// - the walk's acceptance is measured, on that subject alone;
/// - the others still bring the θ without a random effect to its value.
#[test]
fn a_subject_that_loses_its_gradient_walks() {
    let (model, subjects) = occasions_with("no gradient after 400 in a fit");
    let fit = fit_hmc(&model, subjects, &["WT"]);
    assert_eq!(fit.saem_n_subjects_hmc, Some(30));
    assert!(!warns(&fit, "did not move"), "{:?}", fit.warnings);
    let tail = fit.saem_mh_accept_tail.expect("the walk of one subject is measured");
    assert!(tail > 0.0 && tail < 1.0, "the walk's acceptance is {tail}");
    assert!((fit.theta[2] - 0.75).abs() < 0.05, "the exponent is {}", fit.theta[2]);
}

/// SAEM itself, on this thread, for what it leaves there to read.
fn saem_here(
    model: &CompiledModel, subjects: Vec<Subject>, rule: ScaleAdaptation, averaging: usize,
) -> crate::estimation::outer_optimizer::OuterResult {
    let population = Population {
        subjects,
        covariate_names: vec!["WT".into()],
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let options = FitOptions {
        method: EstimationMethod::Saem,
        saem_kernel: SaemKernel::HMC,
        saem_scale_adaptation: rule,
        saem_n_convergence: averaging,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    crate::estimation::saem::run_saem(model, &population, &model.default_params, &options)
        .expect("fits")
}

/// The scales of the random walk answer to the walk alone: at the end of a fit they are those of
/// its start (block, occasions, each η's own) for every subject hmc served throughout, and
/// adapted for the one that lost its gradient on the way. Under either rule of adaptation.
#[test]
fn hmc_leaves_the_scales_of_the_walk_alone() {
    for (rule, name) in [(ScaleAdaptation::Interval, "a"), (ScaleAdaptation::RobbinsMonro, "b")] {
        let id = format!("no gradient after 400 for the scales {name}");
        let (model, subjects) = occasions_with(&id);
        saem_here(&model, subjects, rule, 250);
        let scales = crate::estimation::saem::LAST_WALK_SCALES.with(|c| c.borrow().clone());
        assert_eq!(scales.len(), 30);
        for (i, scale) in scales.iter().enumerate() {
            let first = scale == &[0.3, 0.3, 1.0, 1.0];
            assert_eq!(first, i != 4, "{rule:?}, subject {i}: {scale:?}");
        }
    }
}

/// A subject whose mode is not found is served on the curvature at its chain's state, and asked
/// again at every renewal: one that never has a mode ends the fit without, one that has none
/// until after the renewals of the burn-in does not. Either way its chain moves as the others'.
/// That scale depends on the state, so the averaging phase keeps the one the exploration ends
/// with.
#[test]
fn a_subject_without_a_mode_is_served_at_its_state() {
    let stood = || crate::estimation::saem::LAST_WITHOUT_MODE.with(|c| c.borrow().clone());
    let fixture = |id: &str| {
        let (model, mut population) = crate::estimation::saem_shift::tests::exponent_fixture();
        population.subjects[4].id = id.into();
        (model, population.subjects)
    };
    let (model, subjects) = fixture("no posterior after 0 in the exploration");
    saem_here(&model, subjects, ScaleAdaptation::default(), 0);
    let explored = stood();
    assert_eq!(explored.len(), 1);
    for (id, left) in [("no posterior after 0", 1), ("no posterior until 6", 0)] {
        let (model, subjects) = fixture(id);
        let fit = saem_here(&model, subjects, ScaleAdaptation::default(), 250);
        assert_eq!(fit.saem_n_subjects_hmc, Some(30), "{id}");
        assert_eq!(stood().len(), left, "{id}");
        assert!(left == 0 || stood() == explored, "{:?} for {explored:?}", stood());
        let warns = |text: &str| fit.warnings.iter().any(|w| w.contains(text));
        assert!(!warns("no gradient") && !warns("did not move"), "{:?}", fit.warnings);
        let exponent = fit.params.theta[2];
        assert!((exponent - 0.75).abs() < 0.03, "{id}: the exponent is {exponent}");
    }
}

/// Where a subject has no score in θ the joint step cannot be taken. The fit then says so, and
/// says as well what it says of a θ that only the plain M-step moves.
#[test]
fn a_fit_whose_joint_step_stops_says_so() {
    let (model, mut population) = crate::estimation::saem_shift::tests::exponent_fixture();
    population.subjects[4].id = "no score after 100 in a fit".into();
    let fit = fit_hmc(&model, population.subjects, &["WT"]);
    assert!(warns(&fit, "of 400 iterations a subject had no score"), "{:?}", fit.warnings);
    assert!(warns(&fit, "estimated parameter(s) [BWT]"), "{:?}", fit.warnings);
}

/// The joint step is not asked for a residual correlation, which no prediction reads: a subject
/// without a score there stops nothing.
#[test]
fn a_residual_correlation_is_left_to_the_plain_m_step() {
    let (_, mut population) = crate::estimation::saem_shift::tests::exponent_fixture();
    let text = crate::estimation::saem_shift::tests::EXPONENT_MODEL
        .replace("theta BWT(0.4, 0.01, 3.0)", "theta BWT(0.75, FIX)\n  theta RHO(0.2, -0.9, 0.95)")
        .replace("proportional(PROP)", "proportional(PROP)\n  correlation ar1(RHO) by WT");
    let model = parse_model_string(&text).expect("parses");
    population.subjects[4].id = "no score after 0 beside a correlation".into();
    let fit = fit_hmc(&model, population.subjects, &["WT"]);
    assert_eq!(fit.saem_n_subjects_hmc, Some(30));
    assert!(!warns(&fit, "had no score"), "{:?}", fit.warnings);
    assert!(warns(&fit, "estimated parameter(s) [RHO]"), "{:?}", fit.warnings);
}

/// In a mixture every chain moves with the response of the class it was drawn into: clearances four
/// times apart in the two classes, one exponent.
#[test]
fn a_mixture_reaches_a_theta_without_a_random_effect() {
    use crate::estimation::saem_shift::tests::{exponent_fixture_with, exponent_mixture};
    let (_, population) = exponent_fixture_with(|i| if i % 2 == 0 { 1.0 } else { 4.0 });
    let text = exponent_mixture();
    let model = parse_model_string(&text).expect("parses");
    let fit = fit_hmc(&model, population.subjects, &["WT"]);
    let value = |n: &str| fit.theta[fit.theta_names.iter().position(|t| t == n).expect(n)];
    assert!((value("BWT") - 0.75).abs() < 0.05, "the exponent is {}", value("BWT"));
    assert!((value("TVCL") / 3.0 - 1.0).abs() < 0.1, "class 1: {}", value("TVCL"));
    assert!((value("TVCL2") / 12.0 - 1.0).abs() < 0.1, "class 2: {}", value("TVCL2"));
}

/// The same for an event endpoint, whose curvature is its own.
#[test]
#[cfg(feature = "survival")]
fn an_event_model_brings_its_thetas_to_the_optimum() {
    let read = |p: &str| std::fs::read_to_string(p).expect("reads");
    let model = crate::parser::model_parser::parse_full_model(&read("examples/tte_gompertz.ferx"))
        .expect("parses")
        .model;
    let subjects: Vec<Subject> = read("data/tte_gompertz.csv")
        .lines()
        .skip(1)
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            let event_type = if f[2] == "1" { EventType::Exact } else { EventType::RightCensored };
            let time = f[1].parse().expect("a time");
            Subject {
                id: f[0].into(),
                obs_records: vec![ObsRecord::Event { time, event_type, entry_time: 0.0, cmt: 2 }],
                ..Default::default()
            }
        })
        .collect();
    let fit = fit_hmc(&model, subjects, &[]);
    // The best of ten long fits: 398.559 by importance sampling, at α 0.0020, γ 0.050.
    assert!((fit.theta[1] / 0.05 - 1.0).abs() < 0.3, "γ {}", fit.theta[1]);
    assert!(!warns(&fit, "estimated parameter(s)"), "{:?}", fit.warnings);
}

/// One averaging iteration leaves some of 24 chains where they were, and the fit counts them; over
/// a whole averaging phase every chain moves.
#[test]
fn chains_that_do_not_move_are_counted() {
    let model = parse_model_string(SHARP_MODEL).expect("parses");
    let population = Population {
        subjects: (0..24).map(sharp_subject).collect(),
        covariate_names: vec![],
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    for (n, still) in [(1, true), (250, false)] {
        let options = FitOptions {
            method: EstimationMethod::Saem,
            saem_kernel: SaemKernel::HMC,
            saem_n_convergence: n,
            run_covariance_step: false,
            verbose: false,
            ..FitOptions::default()
        };
        let fit = crate::fit(&model, &population, &model.default_params, &options).expect("fits");
        assert_eq!(
            warns(&fit, "subjects did not move in the averaging"),
            still,
            "{n} iterations {:?} {:?}",
            fit.warnings,
            fit.omega
        );
    }
}

/// A θ the joint step has no curvature for, here one that only the residual's magnitude reads,
/// is left to the plain M-step, and the fit says so.
#[test]
fn a_fit_without_the_joint_step_says_so() {
    let (_, population) = crate::estimation::saem_shift::tests::exponent_fixture();
    let text = crate::estimation::saem_shift::tests::EXPONENT_MODEL
        .replace("  DV ~ proportional(PROP)", "  DV ~ proportional(PROP * BWT)")
        .replace(" * WTN ^ BWT", "");
    let model = parse_model_string(&text).expect("parses");
    let fit = fit_hmc(&model, population.subjects, &["WT"]);
    assert!(warns(&fit, "estimated parameter(s) [BWT]"), "{:?}", fit.warnings);
}

/// In the averaging phase a θ without a random effect moves by the Robbins–Monro step: its
/// estimate varies between seeds by far less than one draw's.
#[test]
fn the_joint_step_averages() {
    let (model, mut population) = crate::estimation::saem_shift::tests::exponent_fixture();
    // 40 % residual noise, a fixed pattern.
    for (i, s) in population.subjects.iter_mut().enumerate() {
        for (j, y) in s.observations.iter_mut().enumerate() {
            *y *= 1.0 + 0.4 * (((i * 7 + j * 11) % 13) as f64 / 6.0 - 1.0);
        }
    }
    let estimates: Vec<f64> = (1..=6)
        .map(|seed| {
            let options = FitOptions {
                method: EstimationMethod::Saem,
                saem_kernel: SaemKernel::HMC,
                saem_seed: Some(seed),
                saem_n_exploration: 40,
                saem_n_convergence: 200,
                run_covariance_step: false,
                verbose: false,
                ..FitOptions::default()
            };
            crate::fit(&model, &population, &model.default_params, &options).expect("fits").theta[2]
        })
        .collect();
    let mean = estimates.iter().sum::<f64>() / 6.0;
    let sd = (estimates.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / 5.0).sqrt();
    assert!(sd < 0.01, "sd over seeds {sd}: {estimates:?}");
}

/// `mstep_solver = score_sa` beside the joint step: the step owns the θ it has a gain for, the
/// averaged score moves σ. The exponent reaches the value the data were made with.
#[test]
fn the_averaged_score_moves_what_the_joint_step_does_not_own() {
    let (model, population) = crate::estimation::saem_shift::tests::exponent_fixture();
    for mu_referencing in [true, false] {
        let options = FitOptions {
            method: EstimationMethod::Saem,
            saem_kernel: SaemKernel::HMC,
            saem_mstep_solver: SaemMstepSolver::ScoreSa,
            mu_referencing,
            saem_n_exploration: 30,
            saem_n_convergence: 30,
            run_covariance_step: false,
            verbose: false,
            ..FitOptions::default()
        };
        let fit = crate::fit(&model, &population, &model.default_params, &options).expect("fits");
        assert!((fit.theta[2] - 0.75).abs() < 0.05, "BWT {}", fit.theta[2]);
        // Noise-free data: σ falls from its start.
        assert!(fit.sigma[0] < 0.02, "sigma {}", fit.sigma[0]);
    }
}

/// A subject the engine has no gradient for keeps the random walk, and the fit says so.
#[test]
fn a_subject_without_a_curvature_keeps_the_random_walk() {
    let model = parse_model_string(IOV_MODEL).expect("parses");
    let subjects = (0..6)
        .map(|i| {
            let mut s = iov_subject();
            s.id = if i < 2 { format!("no gradient after 0 at all {i}") } else { format!("{i}") };
            s
        })
        .collect();
    let fit = fit_hmc(&model, subjects, &[]);
    assert_eq!(fit.saem_n_subjects_hmc, Some(4));
    assert!(fit.warnings.iter().any(|w| w.contains("2 of 6 subjects have no gradient")));
}

/// One η-less subject's compartment-free model with arms nested in studies.
const NESTED_MODEL: &str = r"
[parameters]
  theta TVE(10.0, 0.1, 100.0)
  theta ET(2.0, 0.1, 100.0)
  level STUDY by STUDY in ID
  level ARM by ARM in STUDY
  kappa K_ST ~ 0.09 at STUDY
  kappa K_ARM ~ 0.16 at ARM
  sigma ADD ~ 2.0

[individual_parameters]
  E = TVE * exp(K_ST + K_ARM)

[structural_model]
  y = E * TIME / (TIME + ET)

[error_model]
  DV ~ additive(ADD)
";

/// One study of two arms, and a second study of one: three distinct κ draws in the first, two in
/// the second.
fn nested_population() -> (CompiledModel, Population) {
    nested_population_of(NESTED_MODEL)
}

/// `text` with a `t(NU)` density on every kappa line.
fn with_kappa_densities(text: &str, nu: f64) -> String {
    text.replace("at STUDY\n", "at STUDY density t(NU)\n")
        .replace("at ARM\n", "at ARM density t(NU)\n")
        .replace("  level STUDY", &format!("  theta NU({nu:.1}, 3.0, 200.0) FIX\n  level STUDY"))
}

fn nested_population_of(text: &str) -> (CompiledModel, Population) {
    let mut csv = String::from("ID,STUDY,ARM,TIME,DV\n");
    for (id, study, arm, dv) in [
        (1, 1, 1, [4.0, 11.5]),
        (1, 1, 2, [2.1, 6.0]),
        (2, 1, 1, [5.5, 13.0]),
        (2, 1, 2, [3.0, 7.0]),
        (2, 2, 1, [1.5, 5.0]),
    ] {
        for (t, dv) in [1.0, 8.0].into_iter().zip(dv) {
            csv.push_str(&format!("{id},{study},{arm},{t},{dv}\n"));
        }
    }
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("nested.csv");
    std::fs::write(&path, csv).unwrap();
    let (model, pop, _) = crate::estimation::inner_optimizer::test_helpers::load_iov_fixture(
        text,
        path.to_str().unwrap(),
        usize::MAX,
    );
    (model, pop)
}

/// The chain's `z` holds one block per group of each level, the state one κ per cell.
#[test]
fn a_nested_chain_holds_one_block_per_group() {
    use crate::estimation::saem_levels as levels;
    let (model, pop) = nested_population();
    let s = &pop.subjects[1];
    // Cells: (study 1, arm 1), (1, 2), (2, 1); z: study 1, study 2, the three arms.
    let z = [0.1, 0.2, 1.0, 2.0, 3.0];
    let cells = [0.1, 1.0, 0.1, 2.0, 0.2, 3.0];
    assert_eq!(&levels::stacked(&model, s, &z)[..], &cells);
    let kappas: Vec<Vec<f64>> = cells.chunks(2).map(<[f64]>::to_vec).collect();
    assert_eq!(levels::chain_z(&model, s, &[], &kappas), z);
    let mut state = vec![vec![0.0; 2]; 3];
    levels::set_state(&model, s, &z, &mut [], &mut state);
    assert_eq!(state, kappas);
    let at: Vec<_> = levels::kappa_blocks(&model, s, z.len()).iter().map(|b| b.1).collect();
    assert_eq!(at, [0, 1, 2, 3, 4]);

    // The second moment counts each group once: study 1's κ is read by two cells.
    let states = [vec![vec![0.5, 1.0], vec![0.5, 2.0]], kappas];
    let got =
        crate::estimation::saem::kappa_second_moment(&model, &pop, &[vec![], vec![]], &states);
    let study = (0.25 + 0.01 + 0.04) / 3.0;
    let arm = (1.0 + 4.0 + 1.0 + 4.0 + 9.0) / 5.0;
    assert!((got[(0, 0)] - study).abs() < 1e-14 && (got[(1, 1)] - arm).abs() < 1e-14, "{got}");
    assert_eq!((got[(0, 1)], got[(1, 0)]), (0.0, 0.0));
}

/// On the compact axes the value is the objective of the cells, its gradient the differences',
/// and the joint Jacobian the one by differences.
#[test]
fn a_nested_target_is_differentiated_over_its_groups() {
    use crate::estimation::saem_levels as levels;
    let (model, pop) = nested_population();
    let (s, p) = (&pop.subjects[1], &model.default_params);
    let target = target(&model, s, p);
    let z = vec![0.2, -0.1, 0.3, -0.2, 0.15];
    let at = target.nll_gradient(&z, None).expect("served");
    let cells = levels::stacked(&model, s, &z).into_owned();
    let kappas: Vec<Vec<f64>> = cells.chunks(2).map(<[f64]>::to_vec).collect();
    let nll = crate::stats::likelihood::individual_nll_iov(
        &model,
        s,
        &p.theta,
        &[],
        &kappas,
        &p.omega,
        p.omega_iov.as_ref(),
        &p.sigma.values,
    );
    assert!(nll.is_finite() && nll < 1e6);
    assert!((at.nll - nll).abs() < 1e-10, "{} and {nll}", at.nll);
    assert!((target.nll(&z) - nll).abs() < 1e-10);
    let h = 1e-6;
    let moved = |i: usize, d: f64| {
        let mut x = z.clone();
        x[i] += d;
        x
    };
    for i in 0..z.len() {
        let fd = (target.nll(&moved(i, h)) - target.nll(&moved(i, -h))) / (2.0 * h);
        assert!((at.gradient[i] - fd).abs() < 1e-6, "∂/∂z{i}: {} by FD {fd}", at.gradient[i]);
    }
    let (rows, jac) =
        crate::sens::ode_provider::adjoint::joint_jacobian(&model, s, &p.theta, &cells, &[0, 1])
            .expect("one forward");
    let f = |z: &[f64], theta: &[f64]| {
        crate::sens::ode_provider::adjoint::exact_obs_grads_in(
            &model,
            s,
            None,
            theta,
            None,
            &levels::stacked(&model, s, z),
        )
        .expect("served")
        .iter()
        .map(|o| o.f)
        .collect::<Vec<_>>()
    };
    let w = z.len() + 2;
    assert_eq!(jac.len(), rows.len() * w);
    for c in 0..w {
        let at = |d: f64| match c.checked_sub(z.len()) {
            None => f(&moved(c, d), &p.theta),
            Some(t) => {
                let mut theta = p.theta.clone();
                theta[t] += d;
                f(&z, &theta)
            }
        };
        for (j, (up, down)) in at(h).iter().zip(at(-h)).enumerate() {
            let fd = (up - down) / (2.0 * h);
            assert!((jac[j * w + c] - fd).abs() < 1e-5, "row {j}, column {c}: {fd}");
        }
    }
}

/// One hmc transition, and the random walk's group step, leave a nested subject's posterior as it
/// is: moments against quadrature over the study's κ and its two arms'.
#[test]
fn both_kernels_sample_a_nested_posterior() {
    use crate::estimation::saem_levels as levels;
    let (model, pop) = nested_population();
    let (s, p) = (&pop.subjects[0], &model.default_params);
    let target = target(&model, s, p);
    let (mean, cov) = grid_moments(3, &[0.3, 0.4, 0.4], &mut |z| target.nll(z));
    let at = Posterior::at(&model, s, p, None, None, &FitOptions::default()).expect("served");
    assert_eq!(at.mode.len(), 3);
    let mut rng = StdRng::seed_from_u64(1082);
    let mut chain = Chain { nll: target.nll(&at.mode), z: at.mode.clone(), at: None };
    let draws: Vec<Vec<f64>> = (0..40_000)
        .map(|_| {
            assert!(transition(&mut chain, &at.l, &target, &mut rng).is_some());
            chain.z.clone()
        })
        .collect();
    assert_moments("hmc", &draws, &mean, &cov);

    let draws: Vec<Vec<f64>> = (0..400_000)
        .map(|_| {
            from_population(&mut chain, &target, &mut rng);
            chain.z.clone()
        })
        .collect();
    assert_moments("population", &draws, &mean, &cov);

    let mut kappas = vec![vec![0.0; 2]; 2];
    let mut nll = target.nll(&[0.0; 3]);
    let mut pk = crate::pk::EventPkParams::default();
    let iov = p.omega_iov.as_ref().expect("has one");
    let draws: Vec<Vec<f64>> = (0..200_000)
        .map(|_| {
            let (_, n, new) = crate::estimation::saem::mh_kappa_steps(
                &mut kappas,
                nll,
                s,
                &model,
                &p.theta,
                &[],
                &p.omega,
                iov,
                &p.sigma.values,
                1.0,
                &mut rng,
                None,
                &mut pk,
            );
            assert_eq!(n, 3, "a proposal per group, not per cell");
            nll = new;
            levels::chain_z(&model, s, &[], &kappas)
        })
        .collect();
    assert_moments("rw", &draws, &mean, &cov);
}

/// A density on a kappa of each level is part of the prior of every group's block.
#[test]
fn a_nested_target_carries_the_densities_of_its_blocks() {
    let (model, pop) = nested_population_of(&with_kappa_densities(NESTED_MODEL, 4.0));
    let (s, p) = (&pop.subjects[1], &model.default_params);
    let target = target(&model, s, p);
    let z = vec![0.5, -0.4, 0.9, -0.7, 0.6];
    let at = target.nll_gradient(&z, None).expect("served");
    assert!((at.nll - target.nll(&z)).abs() < 1e-10);
    let h = 1e-6;
    for i in 0..z.len() {
        let moved = |d: f64| {
            let mut x = z.clone();
            x[i] += d;
            target.nll(&x)
        };
        let fd = (moved(h) - moved(-h)) / (2.0 * h);
        assert!((at.gradient[i] - fd).abs() < 1e-6, "∂/∂z{i}: {} by FD {fd}", at.gradient[i]);
    }
}

/// A level may carry no kappa: it has no block and no proposal, and both kernels and the
/// conditional distribution run beside a density on the other level.
#[test]
fn a_level_without_a_kappa_holds_no_block() {
    use crate::estimation::saem_levels as levels;
    let text = NESTED_MODEL
        .replace("  kappa K_ST ~ 0.09 at STUDY\n", "")
        .replace("K_ST + K_ARM", "ETA + K_ARM")
        .replace("  level STUDY", "  omega ETA ~ 0.04\n  level STUDY");
    let (model, pop) = nested_population_of(&with_kappa_densities(&text, 4.0));
    let (s, p) = (&pop.subjects[1], &model.default_params);
    let blocks = levels::kappa_blocks(&model, s, 4);
    assert_eq!(blocks, [(vec![0], 1), (vec![0], 2), (vec![0], 3)]);
    let mut kappas = vec![vec![0.0; 1]; 3];
    let (_, proposals, _) = crate::estimation::saem::mh_kappa_steps(
        &mut kappas,
        target(&model, s, p).nll(&[0.0; 4]),
        s,
        &model,
        &p.theta,
        &[0.0],
        &p.omega,
        p.omega_iov.as_ref().expect("has one"),
        &p.sigma.values,
        1.0,
        &mut StdRng::seed_from_u64(1),
        None,
        &mut crate::pk::EventPkParams::default(),
    );
    assert_eq!(proposals, 3, "one per arm, none for the studies");
    for kernel in [SaemKernel::RandomWalk, SaemKernel::HMC] {
        let o = FitOptions {
            method: EstimationMethod::Saem,
            saem_kernel: kernel,
            saem_n_exploration: 5,
            saem_n_convergence: 5,
            saem_conddist: true,
            saem_seed: Some(1),
            ..FitOptions::default()
        };
        assert!(quiet_fit(&model, &pop, p, o).ofv.is_finite(), "{kernel:?}");
    }
}

/// Each level's density is fitted on its own level's draws: a `t` near its Gaussian limit gives
/// the variances the model without densities gives. A density reading the other level's draws
/// reads zeros there, which shrinks its variance.
#[test]
fn a_nested_density_is_fitted_on_its_own_levels_draws() {
    let (plain, pop) = nested_additive();
    let (dense, dense_pop) = nested_additive_of(|text| with_kappa_densities(&text, 200.0));
    let o = FitOptions {
        method: EstimationMethod::Saem,
        saem_n_exploration: 60,
        saem_n_convergence: 40,
        saem_seed: Some(1),
        ..FitOptions::default()
    };
    let fit = |m: &CompiledModel, pop: &Population| {
        let got = quiet_fit(m, pop, &m.default_params, o.clone());
        got.omega_iov.expect("fitted").diagonal()
    };
    let (want, got) = (fit(&plain, &pop), fit(&dense, &dense_pop));
    for k in 0..2 {
        let ratio = got[k] / want[k];
        println!("kappa {k}: {ratio:.3}");
        assert!((0.8..1.25).contains(&ratio), "kappa {k}: {} against {}", got[k], want[k]);
    }
}

/// A step on the arms' κ makes each arm's block of the draw one the likelihood jumps in, and
/// leaves the studies'.
#[test]
fn a_step_on_a_level_is_a_jump_in_each_of_its_blocks() {
    use crate::estimation::saem_newton::jumping_axes;
    let step = "exp(K_ST + K_ARM) * (if (K_ARM > 0.1) 1.2 else 1.0)";
    let (model, pop) = nested_population_of(&NESTED_MODEL.replace("exp(K_ST + K_ARM)", step));
    assert_eq!(jumping_axes(&model, &pop.subjects[1]), [false, false, true, true, true]);
    let (model, pop) = nested_population();
    assert!(jumping_axes(&model, &pop.subjects[1]).is_empty());
}

/// [`NESTED_MODEL`] made linear in its random effects with additive error, so that FOCEI's
/// marginal is exact, and data of 20 subjects drawn from it.
fn nested_additive() -> (CompiledModel, Population) {
    nested_additive_of(|text| text)
}

/// [`nested_additive`]'s data under `edit` of its model.
fn nested_additive_of(edit: impl FnOnce(String) -> String) -> (CompiledModel, Population) {
    let text = NESTED_MODEL
        .replace("  level STUDY", "  omega ETA ~ 4.0\n  level STUDY")
        .replace("kappa K_ST ~ 0.09", "kappa K_ST ~ 2.0")
        .replace("kappa K_ARM ~ 0.16", "kappa K_ARM ~ 2.0")
        .replace("E = TVE * exp(K_ST + K_ARM)", "E = TVE + ETA + K_ST + K_ARM");
    let text = edit(text);
    let mut rng = StdRng::seed_from_u64(60);
    let mut draw = |sd: f64| sd * rng.sample::<f64, _>(StandardNormal);
    let mut csv = String::from("ID,STUDY,ARM,TIME,DV\n");
    for id in 1..=20 {
        let eta = draw(3.0);
        for study in 1..=2 {
            let ks = draw(2.0);
            for arm in 1..=2 {
                let e = 20.0 + eta + ks + draw(2.5);
                for t in [1.0, 2.0, 8.0, 24.0] {
                    let dv = e * t / (t + 3.0) + draw(1.0);
                    csv.push_str(&format!("{id},{study},{arm},{t},{dv:.4}\n"));
                }
            }
        }
    }
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("nested.csv");
    std::fs::write(&path, csv).unwrap();
    let (model, pop, _) = crate::estimation::inner_optimizer::test_helpers::load_iov_fixture(
        &text,
        path.to_str().unwrap(),
        usize::MAX,
    );
    (model, pop)
}

fn quiet_fit(
    model: &CompiledModel, pop: &Population, p: &ModelParameters, o: FitOptions,
) -> crate::FitResult {
    let o = FitOptions { run_covariance_step: false, verbose: false, ..o };
    crate::fit(model, pop, p, &o).expect("fits")
}

/// The exact −2 log L at a fit's estimates: FOCEI evaluated there.
fn exact_at(model: &CompiledModel, pop: &Population, got: &crate::FitResult) -> f64 {
    let mut p = model.default_params.clone();
    p.theta = got.theta.clone();
    p.omega = OmegaMatrix::from_matrix(got.omega.clone(), p.omega.eta_names.clone(), true);
    let names = p.omega_iov.as_ref().expect("has one").eta_names.clone();
    let diag = got.omega_iov.as_ref().expect("fitted").diagonal();
    p.omega_iov = Some(OmegaMatrix::from_diagonal(diag.as_slice(), names));
    p.sigma.values = got.sigma.clone();
    let o =
        FitOptions { method: EstimationMethod::FoceI, outer_maxiter: 0, ..FitOptions::default() };
    quiet_fit(model, pop, &p, o).ofv
}

/// SAEM fits a nested model with either kernel. The model is linear in its random effects with
/// additive error, so FOCEI's marginal is exact: it is the reference and the score. `ET` has no
/// random effect, so hmc moves it together with every draw.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn saem_reaches_the_exact_nested_marginal() {
    let (model, pop) = nested_additive();
    let focei = FitOptions { method: EstimationMethod::FoceI, ..FitOptions::default() };
    let best = quiet_fit(&model, &pop, &model.default_params, focei);
    for kernel in [SaemKernel::RandomWalk, SaemKernel::HMC] {
        let got = quiet_fit(
            &model,
            &pop,
            &model.default_params,
            FitOptions {
                method: EstimationMethod::Saem,
                saem_kernel: kernel,
                saem_seed: Some(1),
                ..FitOptions::default()
            },
        );
        assert!(
            !got.warnings.iter().any(|w| w.contains("instead of hmc")),
            "{kernel:?}: {:?}",
            got.warnings
        );
        let excess = exact_at(&model, &pop, &got) - best.ofv;
        println!("{kernel:?}: {excess:.3} above the exact optimum {:.3}", best.ofv);
        assert!(excess > -1e-3 && excess < 8.0, "{kernel:?}: {excess}");
    }
}

/// SAEM's importance-sampled and quadrature objectives of a nested model integrate over one κ
/// block per group: both reach the exact value at the estimates, the quadrature of a Gaussian
/// integrand to round-off.
#[test]
fn saem_readouts_integrate_the_nested_groups() {
    let (model, pop) = nested_additive();
    for (ofv, tol) in [(SaemOfv::Agq, 1e-5), (SaemOfv::Imp, 0.5)] {
        let o = FitOptions {
            method: EstimationMethod::Saem,
            saem_n_exploration: 5,
            saem_n_convergence: 5,
            saem_seed: Some(1),
            saem_ofv: ofv,
            saem_ofv_nodes: 3,
            ..FitOptions::default()
        };
        let got = quiet_fit(&model, &pop, &model.default_params, o);
        let readout = got.saem_objective.as_ref().expect("a SAEM objective");
        assert_eq!(readout.kind, ofv, "{:?}", got.warnings);
        let want = exact_at(&model, &pop, &got);
        println!("{ofv:?}: {} against {want}, se {:?}", got.ofv, readout.mc_standard_error);
        assert!((got.ofv - want).abs() < tol, "{ofv:?}: {} against {want}", got.ofv);
    }
}

/// Five subjects with scaled observations.
fn one_population(model: &CompiledModel) -> Population {
    let one = |i: usize| {
        let mut s = if model.n_kappa > 0 { iov_subject() } else { subject() };
        s.id = format!("{i}");
        s.observations.iter_mut().for_each(|y| *y *= 0.8 + 0.1 * i as f64);
        s
    };
    Population {
        subjects: (0..5).map(one).collect(),
        covariate_names: vec![],
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    }
}

fn fit_with(
    model: &CompiledModel, population: &Population, kernel: SaemKernel, label: &str,
) -> FitResult {
    let options = FitOptions {
        method: EstimationMethod::Saem,
        saem_kernel: kernel,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    crate::fit(model, population, &model.default_params, &options).expect(label)
}

/// A chain hardly moves at the edge of a density that ends where it is positive: the random walk
/// serves the whole model, as `saem_kernel = rw` does, and the fit names the effect. A kink, or a
/// density that vanishes at its edge, stays with `hmc`.
#[test]
fn a_density_with_an_edge_takes_the_walk_only_without_a_score() {
    let of = |kind: &str| MODEL.replace("ETA_CL ~ 0.09", &format!("ETA_CL ~ 0.09 density {kind}"));
    let block =
        "block_omega (ETA_CL, ETA_V) = [0.09, 0.02, 0.05] density copula(ETA_CL = uniform, \
                 ETA_V = logistic)";
    let copula = MODEL.replace("omega ETA_CL ~ 0.09", block).replace("  omega ETA_V ~ 0.05\n", "");
    let kappa = IOV_MODEL.replace("KAPPA_CL ~ 0.04", "KAPPA_CL ~ 0.04 density uniform");
    for (label, text, walks) in [
        ("uniform", of("uniform"), Some("ETA_CL")),
        ("laplace", of("laplace"), None),
        ("copula", copula, Some("ETA_CL")),
        ("occasions", kappa, Some("KAPPA_CL")),
        ("epanechnikov", of("epanechnikov"), None),
    ] {
        let mut model = parse_model_string(&text).unwrap_or_else(|e| panic!("{label}: {e}"));
        // An edge density runs on its normal score; the walk serves a model without one.
        if walks.is_some() {
            let population = one_population(&model);
            let r = fit_with(&model, &population, SaemKernel::HMC, label);
            assert!(!warns(&r, "has density"), "{label}: {:?}", r.warnings);
            assert_eq!(r.saem_n_subjects_hmc, Some(5), "{label}");
        }
        model.normal_scores = None;
        let population = one_population(&model);
        let fit = |kernel| fit_with(&model, &population, kernel, label);
        let hmc = fit(SaemKernel::HMC);
        let named = |eta: &str| format!("SAEM: {eta} has density");
        assert_eq!(walks.is_some_and(|eta| warns(&hmc, &named(eta))), walks.is_some(), "{label}");
        let same = hmc.theta == fit(SaemKernel::RandomWalk).theta;
        assert_eq!(same, walks.is_some(), "{label}");
        assert_eq!(hmc.saem_n_subjects_hmc, walks.map_or(Some(5), |_| None), "{label}");
    }
}
