//! #3578 follow-up: `floor_escaped` hands the collapse and rail probes a re-score of the stop
//! settled onto the stop's own modes (`settled_stop_rescore`). The fit, the re-score and the
//! probe are scripted around real evaluations of `warfarin_iov`: the stop has `ETA_CL`'s
//! variance collapsed to 1e-5 of its start, its re-score has subject 0's `H` ×4 (a cold solve on
//! the high side of a kink stands for it), and the probe scores 7e-4 above the stop. Settled,
//! the re-score is the stop's objective and the probe is uphill: no restart. Unsettled, the probe
//! reads downhill from the re-score and a restart runs.

use crate::estimation::floor_escape::rail_switch;
use crate::estimation::inner_optimizer::test_helpers::warfarin_iov_fixture;
use crate::estimation::outer_optimizer::{optimize_population, pop_nll_opts, OuterResult};
use crate::estimation::parameterization::{coordinate_names, pack_params, unpack_params};
use crate::types::{EstimationMethod, FitOptions, ModelParameters};

#[test]
fn floor_escaped_probes_against_the_settled_rescore_of_the_stop() {
    let _g = rail_switch::LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (model, pop, opts) = warfarin_iov_fixture();
    // FOCEI: under the fixture's FOCE the rule declines (its search holds `V` at `R⁰`).
    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        verbose: false,
        threads: Some(1),
        ..opts
    };
    let start = model.default_params.clone();
    let mut x = pack_params(&start);
    let i = coordinate_names(&start).iter().position(|n| n == "ETA_CL").expect("ETA_CL");
    x[i] += 0.5 * 1e-5f64.ln();
    let stop_params = unpack_params(&x, &start);
    let eval = |p: &ModelParameters| {
        optimize_population(&model, &pop, p, &FitOptions { outer_maxiter: 0, ..opts.clone() })
    };
    let stop_ofv = eval(&stop_params).ofv;
    assert!(stop_ofv.is_finite(), "premise: {stop_ofv}");
    let log = std::cell::RefCell::new(Vec::new());
    let run = |p: &ModelParameters, o: &FitOptions| -> OuterResult {
        log.borrow_mut().push(o.outer_maxiter);
        let call = log.borrow().len();
        match (call, o.outer_maxiter) {
            (1, _) | (4, _) => OuterResult { converged: true, ..eval(&stop_params) },
            (2, 0) => {
                assert_eq!(p.theta, stop_params.theta, "the re-score is at the stop");
                let mut r = eval(p);
                r.h_matrices[0] *= 4.0;
                let (e, h, k) = (&r.eta_hats, &r.h_matrices, &r.kappas);
                r.ofv = 2.0 * pop_nll_opts(&model, &pop, &r.params, e, h, k, o);
                assert!(r.ofv - stop_ofv > 1.0, "premise: {} vs {stop_ofv}", r.ofv);
                r
            }
            (3, 0) => OuterResult { ofv: stop_ofv + 7e-4, ..eval(p) },
            other => panic!("unexpected call {other:?}"),
        }
    };
    let probed = || rail_switch::COLLAPSE_PROBED.lock().unwrap_or_else(|e| e.into_inner());
    probed().clear();
    let r = super::floor_escaped(&model, &pop, &start, &opts, run);
    // `contains`: any fit in the process may push to this record (`rail_switch`).
    assert!(probed().iter().any(|n| n == "ETA_CL"), "the collapse probe raised ETA_CL");
    let log = log.into_inner();
    assert_eq!(log.len(), 3, "fit, re-score, probe; no restart: {log:?}");
    assert!(r.converged, "{:?}", r.warnings);
}
