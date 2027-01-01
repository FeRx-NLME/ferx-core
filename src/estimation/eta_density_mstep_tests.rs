use super::*;
use crate::stats::eta_density::{redraw_latents, DensityKind};
use rand::SeedableRng;

/// Every draw far from an edge.
const INSIDE: fn(usize, usize, Edge) -> Option<(f64, f64)> = |_, _, _| Some((1.0, 0.0));

#[test]
fn gaussian_update_preserves_the_previous_density_covariance_block() {
    let m = model_with(vec![EtaDensity::test_group(DensityKind::StudentT, vec![0, 2], vec![0])]);
    let previous = DMatrix::from_row_slice(3, 3, &[0.4, 0.0, 0.1, 0.0, 0.2, 0.0, 0.1, 0.0, 0.3]);
    let sufficient = DMatrix::from_row_slice(3, 3, &[1.4, 0.0, 0.5, 0.0, 0.8, 0.0, 0.5, 0.0, 1.3]);
    let expected = DMatrix::from_row_slice(3, 3, &[0.4, 0.0, 0.1, 0.0, 0.8, 0.0, 0.1, 0.0, 0.3]);
    let density = DensityMstep::new(&m, &[false; 3], &[true], &[(2.0, 8.0)]).unwrap();
    let mut omega = sufficient;
    density.restore_omega_blocks(&mut omega, &previous);
    assert_eq!(omega, expected);
}

/// A model shell carrying only density groups, enough for the M-step.
fn model_with(densities: Vec<EtaDensity>) -> CompiledModel {
    let mut m = crate::types::test_helpers::analytical_model(crate::types::GradientMethod::Auto);
    m.eta_densities = densities;
    m
}

/// `n` latent draws of each group at `omega`/`theta`, the simulation's own sampler.
fn draws(model: &CompiledModel, omega: &DMatrix<f64>, theta: &[f64], n: usize) -> Vec<Vec<f64>> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(1716);
    let chol = omega.clone().cholesky().unwrap().l();
    (0..n)
        .map(|_| {
            let z: Vec<f64> = (0..omega.nrows())
                .map(|_| {
                    ferx_model::dist::Distribution::sample(
                        &ferx_model::dist::StandardNormal,
                        &mut rng,
                    )
                })
                .collect();
            let mut e: Vec<f64> = (&chol * DVector::from_vec(z)).iter().copied().collect();
            redraw_latents(&model.eta_densities, omega, theta, &mut e, &mut rng);
            e
        })
        .collect()
}

/// The MCEM M-step recovers the parameters its draws were simulated at: ω of a gamma, ω
/// and μ of a beta, and ω and ν of a t, each from a perturbed start, on 40 000 draws. The
/// oracle is the simulation truth; the bound is set from the sampling error measured
/// below, not chosen.
/// Dies under: a wrong score (the fixed point moves), or a write-back to the wrong θ / Ω
/// entry.
#[test]
fn the_mcem_mstep_recovers_the_simulation_truth() {
    let model = model_with(vec![
        EtaDensity::test_group(DensityKind::Gamma, vec![0], vec![]),
        EtaDensity::test_group(DensityKind::Beta, vec![1], vec![0]),
        EtaDensity::test_group(DensityKind::StudentT, vec![2], vec![1]),
    ]);
    let truth_omega = DMatrix::from_diagonal(&DVector::from_vec(vec![0.15, 0.02, 0.09]));
    let truth_theta = [0.3, 6.0];
    let zs = draws(&model, &truth_omega, &truth_theta, 40_000);
    let w = 1.0 / zs.len() as f64;
    let weighted: Vec<(&[f64], f64)> = zs.iter().map(|z| (z.as_slice(), w)).collect();
    let ms = DensityMstep::new(&model, &[false; 3], &[false; 2], &[(0.001, 0.999), (2.1, 100.0)])
        .expect("density groups");
    let mut omega = DMatrix::from_diagonal(&DVector::from_vec(vec![0.3, 0.04, 0.2]));
    let mut theta = vec![0.5, 20.0];
    ms.maximise(&model, &weighted, &mut omega, &mut theta);
    let rel = |got: f64, want: f64| (got - want).abs() / want;
    let gaps = [
        rel(omega[(0, 0)], 0.15),
        rel(omega[(1, 1)], 0.02),
        rel(theta[0], 0.3),
        rel(omega[(2, 2)], 0.09),
        rel(theta[1], 6.0),
    ];
    eprintln!("relative gaps ω_gamma, ω_beta, μ, ω_t, ν: {gaps:?}");
    for g in gaps {
        assert!(g.is_finite());
    }
    // Measured (seed 1716, 40 000 draws): ω 0.6–0.7%, μ 0.01%, ν 2.3%, i.e. about one
    // sampling SE each (`√(2/N)` = 0.7% for a variance); bounds about 4× and 3×.
    let bounds = [0.03, 0.03, 0.03, 0.03, 0.07];
    for (g, b) in gaps.iter().zip(bounds) {
        assert!(*g < b, "{gaps:?}");
    }
}

/// A FIXed ω and a FIXed shape θ are left where they are.
#[test]
fn a_fixed_parameter_is_not_moved() {
    let model = model_with(vec![EtaDensity::test_group(DensityKind::Beta, vec![0], vec![0])]);
    let omega0 = DMatrix::from_element(1, 1, 0.03);
    let zs = draws(&model, &DMatrix::from_element(1, 1, 0.02), &[0.3], 2_000);
    let weighted: Vec<(&[f64], f64)> = zs.iter().map(|z| (z.as_slice(), 1.0 / 2_000.0)).collect();
    let ms = DensityMstep::new(&model, &[true], &[true], &[(0.001, 0.999)]).unwrap();
    let (mut omega, mut theta) = (omega0.clone(), vec![0.5]);
    ms.maximise(&model, &weighted, &mut omega, &mut theta);
    assert_eq!(omega, omega0);
    assert_eq!(theta, vec![0.5]);
    assert!(ms.owned_thetas().is_empty(), "a FIXed shape θ is not owned");
}

/// Each Ω prior's log-density, up to its constant, matches its textbook form: the
/// inverse Wishart and Wishart on a 2×2 block, and LKJ(η) with inverse-gamma variances,
/// whose 1×1 case is the inverse gamma alone. Differences between two blocks, so the
/// dropped constants cancel.
/// Dies under: a wrong exponent on `ln|Ω|`, the trace term transposed, or LKJ's
/// `(ω, R) → Ω` Jacobian dropped.
#[test]
fn every_omega_prior_is_its_textbook_density() {
    let lam = DMatrix::from_row_slice(2, 2, &[0.09, 0.02, 0.02, 0.05]);
    let (o1, o2) = (
        DMatrix::from_row_slice(2, 2, &[0.11, 0.01, 0.01, 0.04]),
        DMatrix::from_row_slice(2, 2, &[0.07, 0.025, 0.025, 0.06]),
    );
    let nu = 4.0;
    let n = 2.0;
    let iw = |o: &DMatrix<f64>| {
        -0.5 * (nu + n + 1.0) * o.determinant().ln()
            - 0.5 * (&lam * o.clone().try_inverse().unwrap()).trace()
    };
    let wi = |o: &DMatrix<f64>| {
        0.5 * (nu - n - 1.0) * o.determinant().ln()
            - 0.5 * nu * (lam.clone().try_inverse().unwrap() * o).trace()
    };
    let lkj = |o: &DMatrix<f64>, eta: f64, a: f64, b: &[f64]| {
        let d = [o[(0, 0)], o[(1, 1)]];
        let r = o[(0, 1)] / (d[0] * d[1]).sqrt();
        (eta - 1.0) * (1.0 - r * r).ln()
            + d.iter().zip(b).map(|(&w, &bi)| -(a + 1.0) * w.ln() - bi / w).sum::<f64>()
            - 0.5 * (d[0].ln() + d[1].ln())
    };
    let pri = [
        (BlockPrior::InverseWishart { nu, lambda: lam.clone() }, iw(&o1) - iw(&o2)),
        (BlockPrior::Wishart { nu, lambda: lam.clone() }, wi(&o1) - wi(&o2)),
        (
            BlockPrior::Lkj { eta: 2.5, a: 1.5, b: vec![0.045, 0.025] },
            lkj(&o1, 2.5, 1.5, &[0.045, 0.025]) - lkj(&o2, 2.5, 1.5, &[0.045, 0.025]),
        ),
    ];
    for (p, want) in pri {
        let got = p.log_density(&o1) - p.log_density(&o2);
        assert!((got - want).abs() < 1e-12, "{p:?}: {got} vs {want}");
    }
    // LKJ on one variance is its inverse gamma.
    let one = DMatrix::from_element(1, 1, 0.08);
    let ig = BlockPrior::InverseWishart { nu: 1.0, lambda: DMatrix::from_element(1, 1, 0.1) };
    let lk = BlockPrior::Lkj { eta: 3.0, a: 0.5, b: vec![0.05] };
    let two = DMatrix::from_element(1, 1, 0.15);
    let d_ig = ig.log_density(&one) - ig.log_density(&two);
    let d_lk = lk.log_density(&one) - lk.log_density(&two);
    assert!((d_ig - d_lk).abs() < 1e-12, "{d_ig} vs {d_lk}");
}

/// Under a `[mixture]` ω override on one density ETA, a class's subjects leave the base
/// step of that ETA's group only (#2669 review, finding 9): the other group steps on every
/// subject, exactly as an unfiltered step does, and the overridden group on the kept ones,
/// exactly as a step on that subset does.
/// Dies under: the filter applied to every group (the pre-fix SAEM), or to none.
#[test]
fn a_class_override_filters_only_its_own_group() {
    let g = |kind, eta| EtaDensity::test_group(kind, vec![eta], Vec::new());
    let model = model_with(vec![g(DensityKind::Gamma, 0), g(DensityKind::InvGamma, 1)]);
    let omega = DMatrix::from_diagonal(&DVector::from_vec(vec![0.09, 0.05]));
    let etas = draws(&model, &omega, &[], 400);
    // Subjects 0, 3, 6, … are in the class that overrides ETA 0's ω.
    let in_class = |i: usize| i % 3 == 0;
    let keep = |d: &EtaDensity, i: usize| !(in_class(i) && d.etas().contains(&0));
    let step = |etas: &[Vec<f64>], masked: bool| {
        let mut dm = DensityMstep::new(&model, &[false; 2], &[], &[]).unwrap();
        let mut om = DMatrix::from_diagonal(&DVector::from_vec(vec![0.2, 0.2]));
        if masked {
            dm.sa_step(&model, etas, &keep, &INSIDE, &mut om, &mut [], 1.0);
        } else {
            dm.sa_step(&model, etas, &|_, _| true, &INSIDE, &mut om, &mut [], 1.0);
        }
        om
    };
    let masked = step(&etas, true);
    let all = step(&etas, false);
    let kept: Vec<Vec<f64>> =
        etas.iter().enumerate().filter(|&(i, _)| !in_class(i)).map(|(_, e)| e.clone()).collect();
    let subset = step(&kept, false);
    assert_eq!(
        masked[(1, 1)].to_bits(),
        all[(1, 1)].to_bits(),
        "{} vs {}",
        masked[(1, 1)],
        all[(1, 1)]
    );
    assert_eq!(
        masked[(0, 0)].to_bits(),
        subset[(0, 0)].to_bits(),
        "{} vs {}",
        masked[(0, 0)],
        subset[(0, 0)]
    );
    assert_ne!(masked[(0, 0)], all[(0, 0)]);
}

/// The step of a bounded effect is on the score of the marginal: its mean over the posterior, by
/// quadrature, against differences of `ln p(y)`, with the edge well inside the reach of the data
/// and beside it. The prior's own score has another mean.
#[test]
fn a_bounded_effect_steps_on_the_score_of_the_marginal() {
    use crate::estimation::saem_hmc::Target;
    let text = |kind: &str, read: &str, sd: f64| {
        format!(
            "[parameters]\n  theta TVCL(3.0, 0.5, 30.0)\n  omega ETA ~ 0.06 density {kind}\n  \
             sigma PROP ~ {sd} (sd)\n[individual_parameters]\n  CL = TVCL * {read}\n  V = 20\n\
             [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  \
             DV ~ proportional(PROP)\n"
        )
    };
    // The effect in the data: near the uniform's upper edge, 0.42, and the Pareto's lower one.
    for (kind, read, effect) in [("uniform", "exp(ETA)", 0.38), ("pareto", "ETA", 0.84f64.ln())] {
        for sd in [0.03, 0.3] {
            let model = crate::parser::model_parser::parse_model_string(&text(kind, read, sd))
                .expect("parses");
            let subject = crate::types::Subject {
                doses: vec![crate::types::DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
                obs_times: vec![2.0, 8.0],
                observations: [2.0, 8.0]
                    .map(|t: f64| 5.0 * (-0.15 * effect.exp() * t).exp())
                    .into(),
                obs_cmts: vec![1; 2],
                cens: vec![0; 2],
                ..Default::default()
            };
            let (d, params) = (&model.eta_densities[0], &model.default_params);
            let layout = DensityMstep::new(&model, &[false], &[false], &[(0.5, 30.0)])
                .expect("a density")
                .layouts[0]
                .clone();
            let inverse = |w: f64| DMatrix::from_element(1, 1, 1.0 / w);
            let target = Target::at(&model, &subject, params, None, false);
            // `U_data(z)` and its slope.
            let data = |z: f64| {
                let at = target.nll_gradient(&[z], None).expect("a gradient");
                (at.solve.data.expect("a value"), at.solve.d_z[0])
            };
            let theta = &params.theta;
            let marginal = |psi: f64, sum: &mut dyn FnMut(f64, f64)| {
                let (psi, w) = (DVector::from_element(1, psi), (2.0 * psi).exp());
                let (low, high) = edges(&model.eta_densities, &[0.0], &inverse(w), theta)[0];
                let (high, n) = (high.min(low + 3.0), 20_000);
                let mut total = 0.0;
                for i in 0..n {
                    let z = low + (high - low) * (i as f64 + 0.5) / n as f64;
                    let omega = DMatrix::from_element(1, 1, w);
                    let ln_p = group_log_density(d, &layout, psi.as_slice(), &[z], &omega, theta);
                    let mass = (ln_p - data(z).0).exp() * (high - low) / n as f64;
                    total += mass;
                    sum(z, mass);
                }
                total
            };
            let (at, h) = (0.5 * 0.06f64.ln(), 1e-3);
            let want = (marginal(at + h, &mut |_, _| ()).ln()
                - marginal(at - h, &mut |_, _| ()).ln())
                / (2.0 * h);
            let omega = DMatrix::from_element(1, 1, 0.06);
            let edge = edges(&model.eta_densities, &[0.0], &inverse(0.06), theta)[0];
            let psi = DVector::from_element(1, at);
            let (mut with_edge, mut own) = (0.0, 0.0);
            let total = marginal(at, &mut |z, mass| {
                let (h, dh) = fade(&[z], &DMatrix::from_element(1, 1, 0.01), &[edge]);
                let pull = |_: usize| Some((h, (1.0 - h) * data(z).1 + dh[0]));
                let eta = [z];
                let parts = (d, &layout, &psi);
                with_edge += mass
                    * bounded_score_and_info(parts, &[(0, &eta)], pull, &omega, theta).unwrap().0
                        [0];
                own += mass
                    * score_and_info(d, &layout, &psi, &[(&eta, 1.0)], &omega, theta).unwrap().0[0];
            });
            let (with_edge, own) = (with_edge / total, own / total);
            assert!(
                (with_edge - want).abs() < 2e-3 * (1.0 + want.abs()),
                "{kind}, sd {sd}: {with_edge} for {want}"
            );
            assert!(
                (own - want).abs() > 0.05,
                "{kind}, sd {sd}: the edge does not show, {own} for {want}"
            );
        }
    }
}

/// A draw that the step leaves outside the support goes back to where it was between the edges, and
/// no other draw moves. A copula's margin has no such step, and is reported.
#[test]
fn a_draw_left_outside_is_carried_with_the_edge() {
    let model = |omega: &str| {
        crate::parser::model_parser::parse_model_string(&format!(
            "[parameters]\n  theta TVCL(3.0, 0.5, 30.0)\n  {omega}\n  sigma PROP ~ 0.04\n\
             [individual_parameters]\n  CL = TVCL * exp(ETA)\n  V = 20 * exp(ETB)\n\
             [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  \
             DV ~ proportional(PROP)\n"
        ))
        .expect("parses")
    };
    let etas: Vec<Vec<f64>> = [-0.42, -0.1, 0.0, 0.2].map(|z| vec![z, 0.1 * z]).into();
    let step_of = |m: &CompiledModel, etas: &[Vec<f64>], pull: Pull<'_>| {
        let mut dm =
            DensityMstep::new(m, &[false; 2], &[false], &[(0.5, 30.0)]).expect("a density");
        let mut omega = m.default_params.omega.matrix.clone();
        let mut theta = m.default_params.theta.clone();
        dm.sa_step(m, etas, &|_, _| true, pull, &mut omega, &mut theta, 1.0);
        (dm, (3.0 * omega[(0, 0)]).sqrt())
    };
    let step = |m: &CompiledModel, pull: Pull<'_>| step_of(m, &etas, pull);
    let uniform = model("omega ETA ~ 0.06 density uniform\n  omega ETB ~ 0.06");
    // No draw sees the edge, so each asks for a narrower support.
    let (dm, a) = step(&uniform, &INSIDE);
    let from = 0.18f64.sqrt();
    assert!(a < 0.42, "premise: the edge is at {a}");
    for z in &etas {
        let mut eta = z.clone();
        dm.carry(&mut eta, &|_| true);
        let carried = z[0].abs() >= a;
        let want = if carried { z[0] * a / from } else { z[0] };
        assert!((eta[0] - want).abs() < 1e-9 && eta[1] == z[1], "{eta:?} from {z:?}");
    }
    assert_eq!(dm.unreliable().count(), 0);
    assert_eq!(step(&uniform, &|_, _, _| None).0.unreliable().collect::<Vec<_>>(), [0]);
    let cut = model("omega ETA ~ 0.06 density truncated(uniform, -2, 2)\n  omega ETB ~ 0.06");
    assert_eq!(step(&cut, &INSIDE).0.unreliable().collect::<Vec<_>>(), [0], "not of a cut kind");
    // A step that would leave every draw outside is shorter: one is inside, the others follow.
    let mut far = etas.clone();
    far.retain(|z| z[0] == -0.42);
    let (dm, a) = step_of(&uniform, &far, &|_, _, _| Some((0.0, -40.0)));
    let mut eta = far[0].clone();
    dm.carry(&mut eta, &|_| true);
    assert!(eta[0].abs() < a, "{eta:?} for an edge at {a}");
    let copula = "block_omega (ETA, ETB) = [0.06, 0.01, 0.06] density copula(ETA = uniform, \
                  ETB = logistic)";
    assert_eq!(step(&model(copula), &INSIDE).0.unreliable().collect::<Vec<_>>(), [0, 1]);
}

/// A step along an edge is scaled by the information of the iterations before, whatever the scores
/// of its own draws.
#[test]
fn a_draw_at_the_edge_does_not_shorten_its_step() {
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(3.0, 0.5, 30.0)\n  omega ETA ~ 0.06 density uniform\n  \
         sigma PROP ~ 0.04\n[individual_parameters]\n  CL = TVCL * exp(ETA)\n  V = 20\n\
         [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  \
         DV ~ proportional(PROP)\n",
    )
    .expect("parses");
    let etas: Vec<Vec<f64>> = [-0.2, -0.1, 0.0, 0.1].map(|z| vec![z]).into();
    let mut dm = DensityMstep::new(&model, &[false], &[false], &[(0.5, 30.0)]).expect("a density");
    let mut omega = model.default_params.omega.matrix.clone();
    let mut theta = model.default_params.theta.clone();
    let mut step = |pull: Pull<'_>| {
        let from = omega[(0, 0)];
        dm.sa_step(&model, &etas, &|_, _| true, pull, &mut omega, &mut theta, 1.0);
        0.5 * (omega[(0, 0)] / from).ln()
    };
    // Four draws, each with the score −1: a step of −1, at most half.
    assert!((step(&INSIDE) + 0.5).abs() < 1e-9);
    // Scores of 5·(0.2, 0.1, 0, −0.1), one in all, over the four units before. Their own
    // information, 1.5, would give 0.5.
    let got = step(&|_, _, _| Some((0.0, 5.0)));
    assert!((got - 0.25).abs() < 1e-6, "{got}");
}

/// Six subjects with a log-uniform effect on the clearance, whose bounds are θs.
fn log_uniform(
    start: (f64, f64), sigma: &str, iterations: (usize, usize), seed: u64,
) -> crate::FitResult {
    let model = crate::parser::model_parser::parse_model_string(&format!(
        "[parameters]\n  theta LO({}, 0.05, 0.99)\n  theta HI({}, 1.01, 9.0)\n  \
         omega ETA ~ 1 FIX density loguniform(LO, HI)\n  sigma PROP ~ 0.1 (sd){sigma}\n\
         [individual_parameters]\n  CL = 3 * ETA\n  V = 20\n[structural_model]\n  \
         pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ proportional(PROP)\n",
        start.0, start.1
    ))
    .expect("parses");
    let subjects = (0..6).map(|i| crate::types::Subject {
        id: format!("{i}"),
        doses: vec![crate::types::DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![2.0, 6.0, 12.0],
        observations: [2.0, 6.0, 12.0]
            .map(|t: f64| {
                let effect = 0.5 * 4f64.powf((i as f64 + 0.5) / 6.0);
                5.0 * (-0.15 * effect * t).exp() * (1.0 + 0.05 * (i as f64 + t).sin())
            })
            .into(),
        obs_cmts: vec![1; 3],
        cens: vec![0; 3],
        ..Default::default()
    });
    let population = crate::types::Population {
        subjects: subjects.collect(),
        covariate_names: vec![],
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let options = crate::types::FitOptions {
        method: crate::types::EstimationMethod::Saem,
        saem_n_exploration: iterations.0,
        saem_n_convergence: iterations.1,
        saem_seed: Some(seed),
        run_covariance_step: false,
        verbose: false,
        ..Default::default()
    };
    crate::fit(&model, &population, &model.default_params, &options).expect("fits")
}

/// The sampler reads the shape θs the density step has just moved, also in the iterations without
/// a θ M-step. With older ones it leaves draws outside, which every fit in a test build checks.
#[test]
fn the_draws_are_of_the_density_as_it_is_now() {
    for seed in 1..=4 {
        let fit = log_uniform((0.7, 1.4), "", (150, 50), seed);
        assert!((0.45..0.65).contains(&fit.theta[0]), "{:?}", fit.theta);
        assert!((1.5..2.2).contains(&fit.theta[1]), "{:?}", fit.theta);
        assert!(!fit.warnings.iter().any(|w| w.contains("still moving")), "{:?}", fit.warnings);
    }
}

/// A run too short to reach the width says so.
#[test]
fn a_width_that_still_moves_is_named() {
    let fit = log_uniform((0.9, 1.1), " FIX", (1, 60), 1);
    let named = |w: &String| w.contains("width of ETA was still moving");
    assert!(fit.warnings.iter().any(named), "{:?}", fit.warnings);
}

/// A fit follows the edge, of a random effect and of an occasion effect: with the effects spread
/// evenly over a uniform's support the width comes near theirs, from half of it. On the prior's
/// score it shrinks to nothing.
#[test]
fn a_fit_follows_the_edge_of_a_uniform_effect() {
    let edge = 0.6;
    for of_occasions in [false, true] {
        let (declared, read) = match of_occasions {
            false => ("omega ETA ~ 0.03 density uniform", "ETA"),
            true => ("omega ETA ~ 0.01\n  kappa KAPPA ~ 0.03 density uniform", "ETA + KAPPA"),
        };
        let model = crate::parser::model_parser::parse_model_string(&format!(
            "[parameters]\n  theta TVCL(3.0, 0.5, 30.0)\n  {declared}\n  sigma PROP ~ 0.1 (sd)\n\
             [individual_parameters]\n  CL = TVCL * exp({read})\n  V = 20\n[structural_model]\n  \
             pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ proportional(PROP)\n"
        ))
        .expect("parses");
        let (n, occasions) = (24, if of_occasions { 3 } else { 1 });
        let subjects = (0..n).map(|i| {
            let mut s = crate::types::Subject { id: format!("{i}"), ..Default::default() };
            for o in 0..occasions {
                // Each occasion takes the effects in another order.
                let at = (i * [1, 5, 7][o] + 3 * o) % n;
                let effect = edge * (2.0 * (at as f64 + 0.5) / n as f64 - 1.0);
                let start = 100.0 * o as f64;
                s.doses.push(crate::types::DoseEvent::new(start, 100.0, 1, 0.0, false, 0.0));
                s.dose_occasions.push(o as u32 + 1);
                for (j, t) in [2.0, 6.0, 12.0].into_iter().enumerate() {
                    let noise = 1.0 + 0.05 * [1.0, -1.0, 0.5][(i + j + o) % 3];
                    s.obs_times.push(start + t);
                    s.observations.push(5.0 * (-0.15 * effect.exp() * t).exp() * noise);
                    s.obs_cmts.push(1);
                    s.cens.push(0);
                    s.occasions.push(o as u32 + 1);
                }
            }
            s
        });
        let population = crate::types::Population {
            subjects: subjects.collect(),
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        let options = crate::types::FitOptions {
            method: crate::types::EstimationMethod::Saem,
            run_covariance_step: false,
            verbose: false,
            ..Default::default()
        };
        let fit = crate::fit(&model, &population, &model.default_params, &options).expect("fits");
        let omega = if of_occasions { fit.omega_iov.as_ref().expect("an Ω") } else { &fit.omega };
        let got = (3.0 * omega[(0, 0)]).sqrt();
        assert!((got / edge - 1.0).abs() < 0.15, "occasions {of_occasions}: {got} for {edge}");
        assert!(!fit.warnings.iter().any(|w| w.contains("estimated width")), "{:?}", fit.warnings);
    }
}
