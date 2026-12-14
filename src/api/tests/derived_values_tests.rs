//! `compute_extra_output_columns` reads covariate values from `values`, the population
//! as read, and the route (engine, predictions, occasion labels) from `population`, the
//! population `fitted_population` pruned (#3456). Each fixture hands the two different
//! contents, so a lookup that reads the wrong one returns a different number.
//!
//! The route population here is built the way `fit()` builds it: the same population
//! with `prune_irrelevant_tv_covariates` applied for the model's referenced covariates.
//! `WT` is read only by `[derived]` and `[output]`, so the prune clears its per-row
//! snapshots, and the route population holds `WT = 70` (the baseline) on every row.

use super::*;
use crate::parser::model_parser::parse_model_string;
use crate::types::{CompiledModel, Population, SubjectResult};
use nalgebra::DVector;

const MODEL: &str = "
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  kappa KAPPA_CL ~ 0.01
  sigma PROP_ERR ~ 0.02 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL + KAPPA_CL)
  V  = TVV
  KA = TVKA

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)

[covariates]
  WT continuous

[derived]
  XW  = WT
  MXW = max(WT, step=1)
  MCL = max(CL, step=1)

[output]
  WT
";

/// Doses at 0 and 24, samples at 1 and 25; `WT` 70 before t = 24 and 80 from t = 24.
const CSV: &str = "ID,TIME,DV,EVID,AMT,CMT,MDV,WT
1,0,.,1,100,1,1,70
1,1,5,0,.,1,0,70
1,24,.,1,100,1,1,80
1,25,6,0,.,1,0,80
";

/// The population as read (`values`) and its pruned copy (`route`). `tag` names the temp
/// file: the tests run on parallel threads of one process (#3460 review).
fn read_and_pruned(model: &CompiledModel, tag: &str) -> (Population, Population) {
    let path = std::env::temp_dir()
        .join(format!("ferx_derived_values_3456_{tag}_{}.csv", std::process::id()));
    std::fs::write(&path, CSV).unwrap();
    let values = crate::io::datareader::read_nonmem_csv(&path, None, None).unwrap();
    std::fs::remove_file(&path).ok();
    let mut route = values.clone();
    let pruned = route.prune_irrelevant_tv_covariates(&model.referenced_covariates);
    // The straddle: the route population lost the per-row `WT`, the values one kept it.
    // Without it every assertion below would pass on a fixture that cannot see #3456.
    assert_eq!(pruned, 1, "the prune must clear this subject's snapshots");
    assert!(!route.subjects[0].has_tv_covariates());
    assert!(values.subjects[0].has_tv_covariates());
    (values, route)
}

fn sr(n_eta: usize, n_obs: usize) -> SubjectResult {
    SubjectResult {
        id: "1".into(),
        eta: DVector::from_vec(vec![0.0; n_eta]),
        ipred: vec![1.0; n_obs],
        pred: vec![1.0; n_obs],
        iwres: vec![0.0; n_obs],
        cwres: vec![0.0; n_obs],
        npde: vec![],
        npd: vec![],
        epred: vec![],
        pwres: vec![],
        ofv_contribution: 0.0,
        cens: vec![0; n_obs],
        n_obs,
        pmix: None,
        mixest: None,
        extra_columns: Vec::new(),
        per_obs_tad: Vec::new(),
        per_discrete_tad: Vec::new(),
        #[cfg(feature = "survival")]
        per_tte_tad: Vec::new(),
        compartment_states: Vec::new(),
        discrete_rows: Vec::new(),
        #[cfg(feature = "survival")]
        tte_rows: Vec::new(),
    }
}

/// Run the pass and return the column named `name`.
fn column(
    model: &CompiledModel, route: &Population, values: &Population, kappas: &[DVector<f64>],
    name: &str,
) -> Vec<f64> {
    let mut results = vec![sr(model.n_eta, 2)];
    compute_extra_output_columns(
        model,
        route,
        values,
        &model.default_params.theta,
        &[kappas.to_vec()],
        &mut results,
        None,
    );
    let cols = &results[0].extra_columns;
    cols.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("no column `{name}`")).1.clone()
}

fn model() -> CompiledModel {
    parse_model_string(MODEL).unwrap()
}

/// T1: the per-row `[derived]` read and the `[output]` echo read each row's `WT`. Both
/// columns come from one `obs_cov(j)` lookup, so each is asserted by name. Reading the
/// route population there gives 70 on both rows of both columns.
#[test]
fn row_reads_take_each_rows_value_from_the_unpruned_population() {
    let model = model();
    let (values, route) = read_and_pruned(&model, "row");
    let k = [DVector::from_vec(vec![0.0])];
    assert_eq!(column(&model, &route, &values, &k, "XW"), vec![70.0, 80.0], "[derived] XW");
    assert_eq!(column(&model, &route, &values, &k, "WT"), vec![70.0, 80.0], "[output] WT");
}

/// T2: a dense grid over `WT` reads each governing record's `WT`. The grid runs from the
/// first record to the last, so its maximum is the 80 that holds from t = 24. Reading the
/// route population at the grid gives 70.
#[test]
fn grid_reads_take_each_records_value_from_the_unpruned_population() {
    let model = model();
    let (values, route) = read_and_pruned(&model, "grid");
    let k = [DVector::from_vec(vec![0.0])];
    assert_eq!(column(&model, &route, &values, &k, "MXW"), vec![80.0, 80.0]);
}

/// The occasion label at a grid record comes from the route population, which a derived
/// `iov_occasion` rule labels (`fitted_population`) and the population as read does not.
/// Here the route subject alone carries occasion 2 from t = 24, with κ = ln 2 there, so
/// `CL` at the second dose is `TVCL · 2` = 0.4 and the grid maximum is 0.4. Reading the
/// label from `values` (occasion 1 on every record, κ = 0) gives 0.2.
#[test]
fn grid_occasion_comes_from_the_route_population() {
    let model = model();
    let (mut values, mut route) = read_and_pruned(&model, "occ");
    for (pop, second) in [(&mut values, 1), (&mut route, 2)] {
        let s = &mut pop.subjects[0];
        s.occasions = vec![1, second];
        s.dose_occasions = vec![1, second];
    }
    let k = [DVector::from_vec(vec![0.0]), DVector::from_vec(vec![2.0_f64.ln()])];
    let mcl = column(&model, &route, &values, &k, "MCL");
    let want = 0.2 * 2.0;
    assert!(mcl.iter().all(|&c| (c - want).abs() < 1e-12), "MCL = {mcl:?}, want {want}");
}
