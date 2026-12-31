//! A θ without a random effect that moves a jump: its places, and the best interval found from
//! a start in a wrong one.
use super::*;
use crate::parser::model_parser::parse_model_string;
use crate::types::{DoseEvent, EstimationMethod, Subject};

fn lagged(start: f64) -> CompiledModel {
    let text = format!(
        "[parameters]\n  theta TVCL(3.0, 0.5, 30.0)\n  theta TVV(20.0, 2.0, 200.0)\n  \
         theta TVLAG({start}, 0.1, 5.5)\n  omega ETA_CL ~ 0.04\n  sigma ADD ~ 0.05\n\
         [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n  ALAG = TVLAG\n\
         [structural_model]\n  pk one_cpt_iv(cl=CL, v=V, lagtime=ALAG)\n\
         [error_model]\n  DV ~ additive(ADD)\n"
    );
    parse_model_string(&text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

/// Six subjects whose dose arrives at 1.3, between the records at 1 and 1.7.
fn population() -> Population {
    let times = [0.5, 1.0, 1.7, 3.0, 5.0];
    let subject = |i: usize| {
        let cl = 3.0 * (0.2 * [-1.2_f64, -0.6, -0.1, 0.2, 0.7, 1.1][i]).exp();
        let noise = |j: usize| 0.2 * [0.4, -0.7, 0.1, -0.3, 0.6][(i + j) % 5];
        let at = |j: usize| {
            let t: f64 = times[j] - 1.3;
            if t < 0.0 {
                0.0
            } else {
                5.0 * (-cl / 20.0 * t).exp()
            }
        };
        Subject {
            id: i.to_string(),
            doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
            obs_times: times.to_vec(),
            observations: (0..5).map(|j| at(j) + noise(j)).collect(),
            obs_cmts: vec![1; 5],
            cens: vec![0; 5],
            occasions: vec![1; 5],
            dose_occasions: vec![1],
            ..Default::default()
        }
    };
    Population {
        subjects: (0..6).map(subject).collect(),
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    }
}

/// The places are the times from the dose to each record.
#[test]
fn the_places_of_a_common_lag_are_the_records() {
    let (m, pop) = (lagged(3.5), population());
    let line = Line::of(&m, &pop, &m.default_params).expect("a θ that moves a jump");
    let ends: Vec<f64> = line.intervals.iter().map(|i| i.1).collect();
    assert_eq!(ends.len(), 6, "{:?}", line.intervals);
    for (got, want) in ends.iter().zip([0.5, 1.0, 1.7, 3.0, 5.0, 5.5]) {
        assert!((got - want).abs() < 1e-8 * want, "{got} is not {want}");
    }
}

/// From a start two intervals away the fit ends in the interval that holds the dose's arrival.
#[test]
fn a_start_in_a_wrong_interval_finds_the_right_one() {
    let (m, pop) = (lagged(3.5), population());
    for method in [EstimationMethod::FoceI, EstimationMethod::Laplace] {
        let options = FitOptions {
            method,
            interaction: true,
            run_covariance_step: true,
            verbose: false,
            ..FitOptions::default()
        };
        let line = Line::of(&m, &pop, &m.default_params).expect("a θ that moves a jump");
        let run = |p: &ModelParameters, o: &FitOptions| {
            crate::estimation::outer_optimizer::optimize_population(&m, &pop, p, o)
        };
        let (r, said) = line.fit(&m, &pop, &m.default_params, &options, run);
        let lag = r.params.theta[2];
        assert!((1.0..=1.7).contains(&lag), "{method:?}: {lag}; {said}");
        assert!(said.contains("rule out") && said.contains("[1.000000, 1.700000]"), "{said}");
        assert!(r.converged && !r.params.theta_fixed[2]);
        let cov = r.covariance_matrix.expect("a covariance matrix");
        assert!(cov[(0, 0)] > 0.0 && cov[(2, 2)] == 0.0, "the θ is held: {cov}");
    }
}
