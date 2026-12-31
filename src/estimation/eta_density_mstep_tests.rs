use super::*;
use crate::stats::eta_density::{redraw_latents, DensityKind};
use rand::SeedableRng;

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
            dm.sa_step_where(&model, etas, &keep, &mut om, &mut [], 1.0);
        } else {
            dm.sa_step(&model, etas, &mut om, &mut [], 1.0);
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

/// A positive edge is followed: SAEM runs the effect on its normal score, where the width is a θ.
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
        assert!(fit.warnings.iter().any(|w| w.contains("saem_kernel = hmc")), "{:?}", fit.warnings);
    }
}
