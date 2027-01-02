//! Every move, and every set of them, samples a subject's exact posterior; a fit says what it ran.

use super::{run, stands_still, Past, Walk};
use crate::estimation::saem::MhScratch;
use crate::estimation::saem_hmc::tests::{
    assert_moments, grid_moments, iov_subject, subject, target, IOV_MODEL, MODEL,
};
use crate::estimation::saem_hmc::{Chain, Posterior};
use crate::parser::model_parser::parse_model_string;
use crate::types::*;
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::sync::Mutex;

fn set(moves: &[(SaemMove, u16)]) -> SaemKernel {
    SaemKernel::Moves(SaemMoves::new(moves).expect("a set"))
}

/// Moments against quadrature, each move alone and the named sets. Without hmc or a walk of their
/// own the occasion effects are moved by the population.
#[test]
fn every_set_samples_the_exact_posterior() {
    use SaemMove::*;
    let alone = |of| set(&[(of, 2)]);
    let sets = [
        alone(Population),
        alone(RandomWalk),
        alone(Componentwise),
        set(&[(RandomWalk, 1), (Past, 2)]),
        set(&[(Componentwise, 1), (Hmc, 1), (Population, 1)]),
        SaemKernel::FERX,
        SaemKernel::NONMEM,
    ];
    for (text, s) in [(MODEL, subject()), (IOV_MODEL, iov_subject())] {
        let model = parse_model_string(text).expect("parses");
        let p = &model.default_params;
        let target = target(&model, &s, p);
        let at = Posterior::at(&model, &s, p, None, None, &FitOptions::default()).expect("served");
        let d = at.mode.len();
        let prior_sd = vec![0.3; d];
        let (mean, cov) = grid_moments(d, &prior_sd, &mut |z| target.nll(z));
        let n_eta = model.n_eta;
        let cells = vec![vec![0.0; model.n_kappa]; if model.n_kappa > 0 { 2 } else { 0 }];
        for set in sets {
            // A walk over the η alone leaves the κ to the fit's own step.
            let reaches = [Population, Hmc].iter().any(|&m| set.has(m));
            if model.n_kappa > 0 && !reaches {
                continue;
            }
            let sd: Vec<f64> = (0..n_eta).map(|j| p.omega.matrix[(j, j)].sqrt()).collect();
            let each = vec![1.0; n_eta];
            let walk = Walk {
                scale: 1.0,
                of_block: None,
                each: &each,
                sd: &sd,
                cells: &cells,
                instead: (1, 1),
            };
            let past = Mutex::new(super::Past::default());
            let mut rng = StdRng::seed_from_u64(7);
            let mut scratch = MhScratch::default();
            scratch.begin_subject(&model, &s, &p.theta, n_eta);
            let mut chain = Chain { nll: target.nll(&at.mode), z: at.mode.clone(), at: None };
            let mut accepted = vec![0; set.moves().len()];
            let draws: Vec<Vec<f64>> = (0..120_000)
                .map(|_| {
                    let eta = chain.z[..n_eta].to_vec();
                    #[rustfmt::skip]
                    let done = run(
                        set, &mut chain, Some(&at), &target, &walk, Some(&past), &eta, &mut scratch,
                        &mut rng,
                    );
                    accepted.iter_mut().zip(&done.rates).for_each(|(a, r)| *a += r.0);
                    assert!(!done.walked);
                    chain.z.clone()
                })
                .collect();
            let label = format!("{set:?}, {} κ", model.n_kappa);
            // A posterior with one hill gets no jump.
            let moving = |(&a, m): (&usize, &(SaemMove, u16))| a > 1000 || m.0 == Jump && a == 0;
            assert!(accepted.iter().zip(set.moves()).all(moving), "{label}: {accepted:?}");
            assert!((chain.nll - target.nll(&chain.z)).abs() < 1e-9, "{label}: the kept value");
            assert_moments(&label, &draws[2000..], &mean, &cov);
        }
    }
}

/// The moments a chain proposes from stay where its draws were when the M-step takes a shift from
/// the η.
#[test]
fn the_past_follows_a_shift() {
    let mut past = Past::default();
    for z in [[0.1, 0.5], [0.4, 0.2], [-0.3, 0.1], [0.2, -0.4]] {
        past.keep(&z);
    }
    let (before, l) = past.normal().expect("four draws of two");
    past.follow(&[0.2 - 0.25]);
    let (after, same) = past.normal().expect("still");
    assert!((before[0] - after[0] - 0.25).abs() < 1e-12 && (before[1] - after[1]).abs() < 1e-12);
    assert!((l - same).amax() < 1e-12);
}

/// The shift is the M-step's: a chain that a mixture's move between classes has put elsewhere
/// since leaves the moments to propose from as they are.
#[test]
fn the_past_does_not_follow_the_chains_state() {
    let model = parse_model_string(MODEL).expect("parses");
    let s = subject();
    let target = target(&model, &s, &model.default_params);
    let walk = Walk { scale: 1.0, of_block: None, each: &[], sd: &[], cells: &[], instead: (1, 0) };
    for z in [[0.2, -0.4], [0.7, 0.3]] {
        let mut past = Past::default();
        past.keep(&[0.2, -0.4]);
        let past = Mutex::new(past);
        let mut chain = Chain { nll: target.nll(&z), z: z.to_vec(), at: None };
        let (mut scratch, mut rng) = (MhScratch::default(), StdRng::seed_from_u64(7));
        #[rustfmt::skip]
        run(
            set(&[(SaemMove::Past, 1)]), &mut chain, None, &target, &walk, Some(&past),
            &[0.1, -0.4], &mut scratch, &mut rng,
        );
        let past = past.lock().expect("free");
        assert!((past.shift[0] - 0.1).abs() < 1e-12 && past.shift[1] == 0.0, "{}", past.shift);
    }
}

fn fit(kernel: SaemKernel, rich: bool) -> FitResult {
    fit_model(&parse_model_string(MODEL).expect("parses"), kernel, rich)
}

fn fit_model(model: &CompiledModel, kernel: SaemKernel, rich: bool) -> FitResult {
    let times: Vec<f64> = (1..=if rich { 60 } else { 2 }).map(|k| k as f64 * 0.4).collect();
    let subjects = (0..6).map(|i| {
        let (cl, v) = (3.0 * (0.1 * i as f64).exp(), 20.0 * (0.05 * i as f64 - 0.1).exp());
        let noise = |k: usize| 1.0 + 0.04 * ((k * 7 + i * 3) % 5) as f64 / 2.0 - 0.04;
        Subject {
            id: i.to_string(),
            observations: (times.iter().enumerate())
                .map(|(k, t)| 100.0 / v * (-cl / v * t).exp() * noise(k))
                .collect(),
            obs_times: times.clone(),
            obs_cmts: vec![1; times.len()],
            cens: vec![0; times.len()],
            ..subject()
        }
    });
    let population = Population {
        subjects: subjects.collect(),
        covariate_names: vec![],
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let options = FitOptions {
        method: EstimationMethod::Saem,
        saem_kernel: kernel,
        saem_n_exploration: 40,
        saem_n_convergence: 30,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    crate::fit(model, &population, &model.default_params, &options).expect("fits")
}

/// The fit names the kernels it ran with the share of each that was accepted. A set that only
/// proposes from the population is stuck on rich data, and says so.
#[test]
fn a_fit_says_what_it_ran() {
    use SaemMove::*;
    let ran = |f: &FitResult| f.saem_kernels.clone().unwrap_or_default();
    let ferx = fit(SaemKernel::FERX, false);
    let text = ran(&ferx);
    assert!(text.starts_with("population 2 (") && text.contains("% accepted), jump 1 ("), "{text}");
    assert!(text.contains("), hmc 1 ("), "{text}");
    assert_eq!(ferx.saem_n_subjects_hmc, Some(6));
    let nonmem = fit(SaemKernel::NONMEM, false);
    let text = ran(&nonmem);
    let names = ["population 2 (", "past 2 (", "random_walk 2 (", "componentwise 2 ("];
    assert!(names.iter().all(|n| text.contains(n)) && !text.contains("(0.0%"), "{text}");
    assert_eq!(ran(&fit(SaemKernel::RandomWalk, false)), "");

    let alone = set(&[(Population, 1)]);
    assert!(stands_still(alone) && !stands_still(SaemKernel::FERX));
    let stuck = |f: &FitResult| f.warnings.iter().any(|w| w.contains("add hmc or random_walk"));
    assert!(stuck(&fit(alone, true)));
    assert!(!stuck(&fit(SaemKernel::FERX, true)));
}

/// A mixture's class is drawn anew in every iteration, and the chain's value is the class's: a
/// move's ratio starts from that one. [`run`] asserts it in a test build.
#[test]
fn a_mixtures_moves_start_from_the_value_of_the_drawn_class() {
    let text = MODEL
        .replace("  omega ETA_CL", "  theta MIXL(0.0, -10.0, 10.0)\n  omega ETA_CL")
        .replace(
            "[individual_parameters]",
            "[mixture]\n  nsub = 2\n  logit(1) = MIXL\n\n[individual_parameters]",
        )
        .replace(
            "V  = TVV * exp(ETA_V)",
            "V  = if (MIXNUM == 1) TVV * exp(ETA_V) else 1.15 * TVV * exp(ETA_V)",
        );
    for kernel in [SaemKernel::FERX, SaemKernel::NONMEM] {
        assert!(fit_model(&parse_model_string(&text).expect("parses"), kernel, false)
            .saem_kernels
            .is_some());
    }
}

/// With an effect whose density ends where it is positive hmc hardly moves. Where the model cannot
/// be fitted on its normal score the walk serves in its place, and the rest of the set stays.
#[test]
fn an_edge_density_keeps_the_rest_of_the_set() {
    let text = MODEL.replace("omega ETA_V ~ 0.05", "omega ETA_V ~ 0.05 density uniform");
    let mut model = parse_model_string(&text).expect("parses");
    model.normal_scores = None;
    let fit = fit_model(&model, SaemKernel::FERX, false);
    let ran = fit.saem_kernels.clone().unwrap_or_default();
    assert!(ran.starts_with("population 2 (") && !ran.contains("population 2 (0.0%"), "{ran}");
    assert!(ran.contains("jump 1 (none proposed), hmc 1 (the random walk instead)"), "{ran}");
    assert!(fit.warnings.iter().any(|w| w.contains("in its place")), "{:?}", fit.warnings);
}
