//! #1909: an `ADDL`-implied dose takes its lag from its parent row and everything else
//! from the record that governs it.
#[allow(unused_imports)]
use ferx_model::internal::*;
// --- the imports of the original parent module (relocated test, #3041) ---
use ferx_model::pk::one_compartment::*;
use ferx_model::pk::three_compartment::*;
use ferx_model::pk::two_compartment::*;
use ferx_model::types::CompiledModel;
use ferx_model::types::DoseEvent;
use ferx_model::types::PkModel;
use ferx_model::types::PkParams;
use ferx_model::types::ScalingSpec;
use ferx_model::types::Subject;

use ferx_model::pk::*;
use std::io::Write as _;

const MODEL: &str = r#"
[parameters]
  theta TVCL(0.5, 0.01, 100.0)
  theta TVV(10.0, 0.1, 1000.0)
  theta TVKA(1.0, 0.01, 100.0)
  omega ETA_CL ~ 0.01
  sigma PROP ~ 0.1 (sd)
[individual_parameters]
  CL    = TVCL * exp(ETA_CL)
  V     = TVV
  KA    = TVKA
  F1    = 1 / X
  ALAG1 = 0.25 * X
  ALAG2 = 0.1 * X
[structural_model]
  ode(states=[depot, central])
[odes]
  d/dt(depot)   = -KA*depot
  d/dt(central) = KA*depot - CL/V*central
[scaling]
  y = central / V
[covariates]
  X continuous
[error_model]
  DV ~ proportional(PROP)
"#;

/// A train into each compartment, each with one implied dose that the observation at 18
/// (X = 4) governs; both dose rows have X = 1.
fn fixture() -> (CompiledModel, Subject) {
    let (model, mut pop) = fixture_population();
    (model, pop.subjects.remove(0))
}

fn fixture_population() -> (CompiledModel, crate::types::Population) {
    let model = crate::parser::model_parser::parse_full_model(MODEL).expect("fixture parses").model;
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(
        b"ID,TIME,DV,EVID,MDV,AMT,CMT,ADDL,II,X\n1,0,.,1,1,100,1,1,12,1\n\
          1,1,.,1,1,50,2,1,12,1\n1,18,5,0,0,.,2,.,.,4\n",
    )
    .unwrap();
    let pop = crate::io::datareader::read_nonmem_csv(f.path(), None, None).unwrap();
    (model, pop)
}

#[test]
fn an_implied_dose_takes_only_its_own_compartments_lag_from_its_parent() {
    let (model, subject) = fixture();
    let times: Vec<f64> = subject.doses.iter().map(|d| d.time).collect();
    assert_eq!(times, vec![0.0, 1.0, 12.0, 13.0]);
    assert_eq!(
        (0..4).map(|k| subject.implied_dose_parent(k)).collect::<Vec<_>>(),
        vec![None, None, Some(0), Some(1)]
    );
    let map = model.active_dose_attr_map();
    let (lag1, lag2) = (map.lag_slot(1).expect("ALAG1"), map.lag_slot(2).expect("ALAG2"));
    let f1 = map.indexed_slot(crate::types::DoseAttr::F, 1).expect("F1");
    assert!(lag1 != lag2 && lag1 != f1);

    let theta = model.default_params.theta.clone();
    let eta = vec![0.0; model.n_eta];
    let mut dose = Vec::new();
    compute_dose_pk_params_into(&model, &subject, &theta, &eta, &mut dose);
    let v = |k: usize, slot: usize| dose[k].values[slot];
    // The dose at 12 (into 1): ALAG1 from the parent (X = 1), F1 from the observation
    // (X = 4). Its ALAG2 is not its compartment's, so it stays the governing record's.
    assert_eq!((v(2, lag1), v(2, f1), v(2, lag2)), (0.25, 0.25, 0.4));
    // The dose at 13 (into 2): ALAG2 from its parent; ALAG1 is not its compartment's.
    assert_eq!((v(3, lag2), v(3, lag1)), (0.1, 1.0));
    // The dose rows keep their own.
    assert_eq!((v(0, lag1), v(0, f1), v(1, lag2)), (0.25, 1.0, 0.1));

    // The generic copy over seed vectors is the same copy.
    let mut seeds: Vec<Vec<f64>> = (0..subject.doses.len())
        .map(|k| {
            (model.pk_param_fn)(&theta, &eta, subject.dose_cov(k), subject.dose_param_time(k))
                .values
                .to_vec()
        })
        .collect();
    assert_ne!(seeds[2][lag1], dose[2].values[lag1], "the copy is not a no-op here");
    inherit_parent_dose_attrs_g(&model, &subject, &mut seeds);
    for (k, s) in seeds.iter().enumerate() {
        assert_eq!(s.as_slice(), &dose[k].values[..s.len()], "dose {k}");
    }
}

#[test]
fn the_tad_column_shifts_an_implied_dose_by_its_parents_lag() {
    // The last arrival before 18 is the dose at 13 into compartment 2: ALAG2 = 0.1 from its
    // parent (X = 1), so TAD = 18 − 13.1. Under the governing record's lag (X = 4) it would
    // arrive at 13.4, and TAD would read 4.6.
    let (model, pop) = fixture_population();
    let mut results = vec![crate::types::test_helpers::dummy_subject("1", model.n_eta, 1)];
    crate::api::compute_extra_output_columns(
        &model,
        &pop,
        &pop,
        &model.default_params.theta,
        &[],
        &mut results,
        None,
    );
    let want = 18.0 - (13.0 + 0.1);
    assert!(
        results[0].per_obs_tad.len() == 1 && (results[0].per_obs_tad[0] - want).abs() < 1e-12,
        "TAD {:?}, want [{want}]",
        results[0].per_obs_tad
    );
}

#[test]
fn the_adaptive_event_builder_takes_an_implied_doses_lag_from_its_parent() {
    // `compute_event_pk_params_iov` is the adaptive driver's per-event builder; with no
    // decision window open every record reads the baseline η.
    let (model, subject) = fixture();
    let theta = &model.default_params.theta;
    let eta = vec![0.0; model.n_eta];
    let mut want = Vec::new();
    compute_dose_pk_params_into(&model, &subject, theta, &eta, &mut want);
    let got = compute_event_pk_params_iov(&model, &subject, theta, &eta, &[], &[]);
    let lag1 = model.active_dose_attr_map().lag_slot(1).expect("lag slot");
    assert_eq!(got.dose[2].values[lag1], 0.25, "the parent row's ALAG1");
    for (k, (g, w)) in got.dose.iter().zip(&want).enumerate() {
        assert_eq!(g.values, w.values, "dose {k}");
    }
}

/// #2367: two lagged routes, one per compartment, on the fixture's data. The lags differ
/// between the dose rows (X = 1) and the observation at 18 that governs both implied doses
/// (X = 4).
const ROUTE_LAG_MODEL: &str = r#"
[parameters]
  theta TVCL(0.5, 0.01, 100.0)
  theta TVV(10.0, 0.1, 1000.0)
  theta TVKA(1.0, 0.01, 100.0)
  omega ETA_CL ~ 0.01
  sigma PROP ~ 0.1 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  KA = TVKA
  LA = 0.25 * X
  LC = 0.1 * X
[structural_model]
  ode(states=[depot, central])
[odes]
  d/dt(depot)   = first_order(ka=KA, lag=LA) - KA*depot
  d/dt(central) = first_order(ka=KA, lag=LC) + KA*depot - CL/V*central
[scaling]
  y = central / V
[covariates]
  X continuous
[error_model]
  DV ~ proportional(PROP)
"#;

#[test]
fn an_implied_dose_takes_its_own_routes_lag_from_its_parent() {
    assert_route_lags_follow_the_parent(ROUTE_LAG_MODEL);
}

/// The same with both routes `transit(n=…, mtt=…, lag=…)` (#2367's changelog covers every
/// lagged absorption kind). The copy is per forcing and blind to its kind, so this pins
/// that a second kind reaches it with the same slots, through the same three builders.
/// (A lone `zero_order(dur=…, lag=…)` compartment is not a case of it any more: its per-route
/// lag is the compartment's `ALAG{c}` from the parser on, #2786, and an implied dose takes
/// that through the compartment-lag copy every `ALAG` already rides.)
#[test]
fn an_implied_dose_takes_its_transit_routes_lag_from_its_parent() {
    let src = ROUTE_LAG_MODEL
        .replace("  LC = 0.1 * X\n", "  LC = 0.1 * X\n  NN = 2.0\n  MM = 1.5\n")
        .replace(
            "first_order(ka=KA, lag=LA) - KA*depot",
            "transit(n=NN, mtt=MM, lag=LA) - KA*depot",
        )
        .replace(
            "first_order(ka=KA, lag=LC) + KA*depot",
            "transit(n=NN, mtt=MM, lag=LC) + KA*depot",
        );
    assert!(src.matches("transit(").count() == 2, "{src}");
    assert_route_lags_follow_the_parent(&src);
}

/// #2873: the central route reads its lag variable as `ka` too. The implied dose at 13 takes
/// only the lag from its parent (X = 1); `ka` stays the governing record's (X = 4), as NONMEM
/// reads `KA` there. Sharing one slot copied both (`ka` = 0.1).
#[test]
fn an_implied_dose_reads_a_route_lag_variables_other_uses_at_its_governing_record() {
    let src = ROUTE_LAG_MODEL.replace("first_order(ka=KA, lag=LC)", "first_order(ka=LC, lag=LC)");
    assert!(src.contains("first_order(ka=LC, lag=LC)"), "{src}");
    assert_route_lags_follow_the_parent(&src);

    let (_, mut pop) = fixture_population();
    let subject = pop.subjects.remove(0);
    let model = crate::parser::model_parser::parse_full_model(&src).expect("parses").model;
    let f = model.ode_spec.as_ref().unwrap().input_rate.iter().find(|f| f.cmt == 1).unwrap();
    let ka = f.arg_slots[0];
    let mut dose = Vec::new();
    let eta = vec![0.0; model.n_eta];
    compute_dose_pk_params_into(&model, &subject, &model.default_params.theta, &eta, &mut dose);
    assert_eq!(dose[3].values[ka], 0.4, "ka at the governing record (X = 4)");
    assert_eq!(dose[1].values[ka], 0.1, "ka at the parent row (X = 1)");
}

fn assert_route_lags_follow_the_parent(model_src: &str) {
    let (_, mut pop) = fixture_population();
    let subject = pop.subjects.remove(0);
    let model = crate::parser::model_parser::parse_full_model(model_src)
        .expect("route-lag fixture parses")
        .model;
    let forcings = &model.ode_spec.as_ref().expect("ode model").input_rate;
    let route_lag = |cmt: usize| {
        forcings
            .iter()
            .find(|f| f.cmt == cmt)
            .and_then(|f| f.lag_slot)
            .unwrap_or_else(|| panic!("a lagged route into compartment {cmt}"))
    };
    let (la, lc) = (route_lag(0), route_lag(1));
    let lag_slot = |cmt: usize| model.active_dose_attr_map().lag_slot(cmt).expect("lag slot");
    assert!(
        la != lc
            && ![lag_slot(1), lag_slot(2)].contains(&la)
            && ![lag_slot(1), lag_slot(2)].contains(&lc),
        "fixture: route lag slots {la}, {lc} must not collide with compartment lag slots {:?}",
        [lag_slot(1), lag_slot(2)]
    );

    // Each implied dose copies its own route's lag, and not the other route's.
    let copies: Vec<_> = parent_dose_attr_copies(&model, &subject).collect();
    assert!(copies.contains(&(2, 0, la)) && copies.contains(&(3, 1, lc)));
    assert!(!copies.contains(&(2, 0, lc)) && !copies.contains(&(3, 1, la)));

    let theta = &model.default_params.theta;
    let eta = vec![0.0; model.n_eta];
    let mut dose = Vec::new();
    compute_dose_pk_params_into(&model, &subject, theta, &eta, &mut dose);
    let v = |k: usize, slot: usize| dose[k].values[slot];
    // The dose at 12 (into depot): LA from the parent (X = 1). LC is not its route's, so it
    // stays the governing record's (X = 4).
    assert_eq!((v(2, la), v(2, lc)), (0.25, 0.4));
    // The dose at 13 (into central): LC from its parent; LA is the governing record's.
    assert_eq!((v(3, lc), v(3, la)), (0.1, 1.0));

    // The adaptive driver's per-event builder and the generic copy over seed vectors make
    // the same copy (the PR's other builders; each would read the governing record's
    // route lag, 1.0 and 0.4, without it).
    let got = compute_event_pk_params_iov(&model, &subject, theta, &eta, &[], &[]);
    assert_eq!(got.dose[2].values[la], 0.25, "adaptive builder: the parent's LA");
    for (k, (g, w)) in got.dose.iter().zip(&dose).enumerate() {
        assert_eq!(g.values, w.values, "adaptive builder, dose {k}");
    }
    let mut seeds: Vec<Vec<f64>> = (0..subject.doses.len())
        .map(|k| {
            (model.pk_param_fn)(theta, &eta, subject.dose_cov(k), subject.dose_param_time(k))
                .values
                .to_vec()
        })
        .collect();
    assert_ne!(seeds[2][la], dose[2].values[la], "the seed copy is not a no-op here");
    inherit_parent_dose_attrs_g(&model, &subject, &mut seeds);
    for (k, s) in seeds.iter().enumerate() {
        assert_eq!(s.as_slice(), &dose[k].values[..s.len()], "seed copy, dose {k}");
    }
}

#[test]
fn a_parent_that_is_not_an_earlier_dose_record_is_ignored() {
    // Only a dose list edited after the read can hold one; the copy must not reach it.
    let (model, mut subject) = fixture();
    let set = |s: &mut Subject, parent: usize| {
        s.doses[2].implied_mut().as_mut().unwrap().parent = parent;
    };
    set(&mut subject, 3); // a later dose
    assert_eq!(subject.implied_dose_parent(2), None);
    set(&mut subject, 2); // itself
    assert_eq!(subject.implied_dose_parent(2), None);
    subject.doses[3].implied_mut().as_mut().unwrap().parent = 2; // an implied dose
    set(&mut subject, 0);
    assert_eq!(subject.implied_dose_parent(3), None);
    assert_eq!(subject.implied_dose_parent(2), Some(0));
    assert_eq!(
        parent_dose_attr_copies(&model, &subject).collect::<Vec<_>>(),
        vec![(2, 0, model.active_dose_attr_map().lag_slot(1).expect("lag slot"))]
    );
}
