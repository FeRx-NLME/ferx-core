use std::collections::HashMap;

use nalgebra::DVector;

use super::*;
use crate::types::{DoseEvent, EstimationMethod, Optimizer};

/// A cold SEQMAP evaluation at `params`: the objective and the forecast table.
fn evaluate_cold(
    model: &CompiledModel, population: &Population, params: &ModelParameters, options: &FitOptions,
) -> Result<(f64, SeqMapResult), String> {
    let groups = population_groups(population, options)?;
    let (objective, evals) = cold_objective(model, population, &groups, params, options);
    Ok((objective.total, seqmap_result(population, &groups, &evals, &objective, options)))
}

/// `examples/warfarin.ferx` switched to SEQMAP, with its data, cut to `n_subj` subjects.
fn warfarin(n_subj: usize) -> (CompiledModel, Population, FitOptions) {
    let src = include_str!("../../examples/warfarin.ferx")
        .replace("method     = foce", "method = seqmap");
    let parsed = crate::parser::model_parser::parse_full_model(&src).expect("model parses");
    let (mut pop, _) = crate::api::read_population_for(
        &parsed.model,
        &parsed.covariate_decls,
        "data/warfarin.csv",
        None,
        None,
        None,
        &parsed.column_map,
    )
    .expect("data loads");
    pop.subjects.truncate(n_subj);
    let opts = FitOptions { verbose: false, ..parsed.fit_options };
    assert_eq!(opts.method, EstimationMethod::SeqMap);
    (parsed.model, pop, opts)
}

/// A one-compartment oral model whose clearance scales with a `WT` covariate, for the
/// covariate-censoring tests.
const WT_MODEL: &str = "
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.04
  sigma PROP_ERR ~ 0.1 (sd)
[individual_parameters]
  CL = TVCL * (WT / 70) * exp(ETA_CL)
  V  = TVV * exp(ETA_V)
  KA = TVKA
[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  method = seqmap
";

fn wt(v: f64) -> HashMap<String, f64> {
    HashMap::from([("WT".to_string(), v)])
}

/// Two doses (t = 0, 12) and five samples: one pre-dose-free peak, a trough at 11.9,
/// a trough drawn exactly at the second dose (t = 12), and two samples after it. `WT`
/// jumps from 70 to 140 at t = 12.
fn two_dose_subject() -> Subject {
    let obs_times = vec![2.0, 11.9, 12.0, 14.0, 23.0];
    let wt_at = |t: f64| wt(if t < 12.0 { 70.0 } else { 140.0 });
    Subject {
        id: "S".into(),
        doses: vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0),
        ],
        dose_covariates: vec![wt(70.0), wt(140.0)],
        obs_covariates: obs_times.iter().map(|&t| wt_at(t)).collect(),
        observations: vec![6.0, 3.0, 2.9, 9.0, 4.0],
        obs_cmts: vec![1; 5],
        cens: vec![0; 5],
        covariates: wt(70.0),
        obs_times,
        ..Subject::default()
    }
}

fn wt_model() -> (CompiledModel, FitOptions) {
    let parsed = crate::parser::model_parser::parse_full_model(WT_MODEL).expect("model parses");
    let opts = FitOptions { verbose: false, ..parsed.fit_options };
    (parsed.model, opts)
}

fn eval_subject(
    model: &CompiledModel, subject: &Subject, rule: &SeqMapGroup, params: &ModelParameters,
    options: &FitOptions,
) -> SubjectEval {
    let groups = seqmap_groups(subject, rule).expect("groups");
    let mu_k = compute_mu_k(model, &params.theta, options.mu_referencing);
    seqmap_subject(model, subject, &groups, params, &mu_k, options, &[])
}

// ── grouping ─────────────────────────────────────────────────────────────────────

#[test]
fn obs_grouping_is_one_group_per_observation_in_time_order() {
    let mut s = two_dose_subject();
    // Out-of-order rows must still come back time-ordered.
    s.obs_times.swap(0, 1);
    let g = seqmap_groups(&s, &SeqMapGroup::Obs).unwrap();
    assert_eq!(g, vec![vec![1], vec![0], vec![2], vec![3], vec![4]]);
}

#[test]
fn dose_grouping_puts_a_trough_at_the_next_dose_in_the_interval_it_closes() {
    let s = two_dose_subject();
    let g = seqmap_groups(&s, &SeqMapGroup::Dose).unwrap();
    // The t = 12 trough belongs to the first interval (Pharmpy convention), not the
    // second dose's.
    assert_eq!(g, vec![vec![0, 1, 2], vec![3, 4]]);
}

#[test]
fn column_grouping_orders_groups_by_earliest_time_and_names_a_missing_column() {
    let mut s = two_dose_subject();
    for (c, grp) in s.obs_covariates.iter_mut().zip([5.0, 5.0, 1.0, 1.0, 9.0]) {
        c.insert("GRP".into(), grp);
    }
    let g = seqmap_groups(&s, &SeqMapGroup::Column("GRP".into())).unwrap();
    assert_eq!(g, vec![vec![0, 1], vec![2, 3], vec![4]]);

    let err = seqmap_groups(&s, &SeqMapGroup::Column("NOPE".into())).unwrap_err();
    assert!(err.contains("seqmap_group = NOPE"), "{err}");
    assert!(err.contains("subject S"), "{err}");
    assert!(err.contains("TIME 2"), "{err}");
}

// ── truncation and censoring ────────────────────────────────────────────────────

#[test]
fn subject_with_obs_slices_every_per_observation_vec_alike() {
    let mut s = two_dose_subject();
    s.obs_raw_times = vec![102.0, 111.9, 112.0, 114.0, 123.0];
    s.occasions = vec![1, 1, 2, 2, 3];
    s.obs_l2 = vec![10, 11, 12, 13, 14];
    s.obs_rgroup = vec![20, 21, 22, 23, 24];
    s.fremtype = vec![0, 0, 0, 0, 0];
    s.cens = vec![0, 1, 0, -1, 0];
    s.obs_rows = vec![5, 6, 7, 8, 9];
    let t = subject_with_obs(&s, &[1, 3]);
    // Pinned by an exhaustive destructure: a new `Subject` field fails to compile here
    // until this test says whether it is per-observation.
    let Subject {
        id,
        doses,
        obs_times,
        obs_raw_times,
        observations,
        obs_cmts,
        covariates: _,
        dose_covariates,
        obs_covariates,
        pk_only_times: _,
        pk_only_raw_times: _,
        reset_period_times: _,
        pk_only_covariates: _,
        reset_times: _,
        restart_times: _,
        reset_covariates: _,
        cmt_toggles: _,
        cens,
        occasions,
        obs_l2,
        obs_rgroup,
        dose_occasions: _,
        reset_occasions: _,
        pk_only_occasions: _,
        fremtype,
        obs_records: _,
        obs_rows,
        record_rows: _,
        endpoint_covariates: _,
        endpoint_occasions: _,
        filled_cells: _,
        simulated_mixnum: _,
    } = t;
    assert_eq!(id, "S");
    assert_eq!(doses.len(), 2, "doses are kept");
    assert_eq!(dose_covariates.len(), 2);
    assert_eq!(obs_times, vec![11.9, 14.0]);
    assert_eq!(obs_raw_times, vec![111.9, 114.0]);
    assert_eq!(observations, vec![3.0, 9.0]);
    assert_eq!(obs_cmts, vec![1, 1]);
    assert_eq!(obs_covariates, vec![wt(70.0), wt(140.0)]);
    assert_eq!(cens, vec![1, -1]);
    assert_eq!(occasions, vec![1, 2]);
    assert_eq!(obs_l2, vec![11, 13]);
    assert_eq!(obs_rgroup, vec![21, 23]);
    assert_eq!(fremtype, vec![0, 0]);
    assert_eq!(obs_rows, vec![6, 8]);
    // An empty optional stays empty.
    let u = subject_with_obs(&two_dose_subject(), &[0]);
    assert!(u.occasions.is_empty() && u.obs_l2.is_empty() && u.obs_raw_times.is_empty());
}

#[test]
fn censoring_carries_the_value_at_the_cut_forward() {
    let s = two_dose_subject();
    let c = censor_covariates_after(&s, 11.9);
    assert_eq!(c.dose_covariates, vec![wt(70.0), wt(70.0)]);
    assert_eq!(c.obs_covariates, vec![wt(70.0); 5]);
    // At or after the change the record keeps its own value.
    let c = censor_covariates_after(&s, 12.0);
    assert_eq!(c.dose_covariates, vec![wt(70.0), wt(140.0)]);
    assert_eq!(c.obs_covariates[2..], vec![wt(140.0), wt(140.0), wt(140.0)]);
    // Before every record: the subject's baseline map.
    let c = censor_covariates_after(&s, -1.0);
    assert_eq!(c.obs_covariates, vec![wt(70.0); 5]);
}

/// Both sides of `seqmap_censor_covariates` in one test, so a flag stuck on either
/// branch reddens it. With censoring, the forecast of the t = 12 group (cut at 11.9) is
/// the forecast on a subject whose `WT` never changed; without it, the forecast sees the
/// later `WT = 140`.
#[test]
fn censor_flag_hides_later_covariates_only_when_set() {
    let (model, opts) = wt_model();
    let params = model.default_params.clone();
    let s = two_dose_subject();
    let mut flat = s.clone();
    flat.dose_covariates = vec![wt(70.0); 2];
    flat.obs_covariates = vec![wt(70.0); 5];

    let on = FitOptions { seqmap_censor_covariates: true, ..opts.clone() };
    let off = FitOptions { seqmap_censor_covariates: false, ..opts };
    let e_on = eval_subject(&model, &s, &SeqMapGroup::Obs, &params, &on);
    let e_off = eval_subject(&model, &s, &SeqMapGroup::Obs, &params, &off);
    let e_flat = eval_subject(&model, &flat, &SeqMapGroup::Obs, &params, &off);

    // Group 3 (t = 12) is forecast at the 11.9 cut-off.
    assert_eq!(e_on.forecast[2].to_bits(), e_flat.forecast[2].to_bits());
    assert_ne!(e_off.forecast[2], e_flat.forecast[2]);
    // Before the change nothing differs either way.
    assert_eq!(e_on.forecast[0].to_bits(), e_off.forecast[0].to_bits());
}

// ── the objective ────────────────────────────────────────────────────────────────

/// One group per subject (every sample in one column group) is the a-priori forecast:
/// the OFV is `Σ ln V + (y − f)²/V` at `η = 0`, with warfarin's proportional error
/// `V = (σ·y)²` at the **observation** by default and `V = (σ·f)²` at the forecast
/// under `seqmap_variance = forecast` — both computed here from the closed form, in one
/// test, so an option that never reaches the scorer reddens one of the two.
#[test]
fn a_single_group_scores_the_population_prediction() {
    let (model, pop, opts) = warfarin(3);
    let params = model.default_params.clone();
    let sd = params.sigma.values[0];
    assert_eq!(opts.seqmap_variance, SeqMapVariance::Observation);
    for variance_at in [SeqMapVariance::Observation, SeqMapVariance::Forecast] {
        let opts = FitOptions { seqmap_variance: variance_at, ..opts.clone() };
        for s in &pop.subjects {
            let one = vec![(0..s.obs_times.len()).collect::<Vec<_>>()];
            let mu_k = compute_mu_k(&model, &params.theta, opts.mu_referencing);
            let e = seqmap_subject(&model, s, &one, &params, &mu_k, &opts, &[]);
            let pred = crate::pk::compute_predictions_with_tv(&model, s, &params.theta, &[0.0; 3]);
            let want: f64 = s
                .observations
                .iter()
                .zip(&pred)
                .map(|(y, f)| {
                    let at = match variance_at {
                        SeqMapVariance::Observation => y,
                        SeqMapVariance::Forecast => f,
                        other => unreachable!("not iterated: {other:?}"),
                    };
                    let v = (sd * at) * (sd * at);
                    v.ln() + (y - f) * (y - f) / v
                })
                .sum();
            assert!(e.ofv.is_finite());
            assert!(
                (e.ofv - want).abs() <= 1e-10 * want.abs().max(1.0),
                "{variance_at:?}, subject {}: {} vs {want}",
                s.id,
                e.ofv
            );
            assert_eq!(e.etas, vec![DVector::zeros(3)]);
        }
    }
}

/// At the default `R(y)` the variance a forecast is judged against is the observation's,
/// so the forecast cannot move it: missing by `d` above or below the observation scores
/// the same. Under `seqmap_variance = forecast` (`R(f)`, the FOCEI convention) the high
/// miss scores far less (a combined error at y = 10, `d = 5`: 4.4 against 11.3) — the
/// incentive to bias forecasts upward the default removes. Both conventions in one
/// test, against hand values, so a scorer stuck on either reddens it.
#[test]
fn a_forecast_cannot_lower_its_penalty_by_inflating_its_own_variance() {
    let src = WT_MODEL
        .replace(
            "  sigma PROP_ERR ~ 0.1 (sd)\n",
            "  sigma PROP_ERR ~ 0.25 (sd)\n  sigma ADD_ERR ~ 0.91 (sd)\n",
        )
        .replace("DV ~ proportional(PROP_ERR)", "DV ~ combined(PROP_ERR, ADD_ERR)");
    let parsed = crate::parser::model_parser::parse_full_model(&src).expect("parses");
    let model = parsed.model;
    let params = model.default_params.clone();
    let mut s = two_dose_subject();
    s.observations = vec![10.0; 5];
    let score_at = |f: f64, variance_at: SeqMapVariance| {
        forecast_terms(
            &model,
            &s,
            &params.theta,
            &[f; 5],
            &[0.0, 0.0],
            &params.sigma.values,
            model.residual_cov_at(&params),
            variance_at,
            None,
            None,
        )[0]
    };
    let score = |f: f64| score_at(f, SeqMapVariance::Observation);
    let (high, low) = (score(15.0), score(5.0));
    // By hand: R(y) = (0.25·10)² + 0.91² = 7.0781; ln R + 25/R.
    let r_y: f64 = 2.5 * 2.5 + 0.91 * 0.91;
    let want = r_y.ln() + 25.0 / r_y;
    assert!((high - want).abs() < 1e-12, "{high} vs {want}");
    assert!((low - want).abs() < 1e-12, "{low} vs {want}");
    // At R(f) the same two misses are told apart by more than a factor of 2.
    let at_f = |f: f64| {
        let r: f64 = (0.25 * f) * (0.25 * f) + 0.91 * 0.91;
        r.ln() + 25.0 / r
    };
    assert!(at_f(5.0) > 2.0 * at_f(15.0), "fixture no longer straddles the gate");
    for f in [5.0, 15.0] {
        let got = score_at(f, SeqMapVariance::Forecast);
        assert!((got - at_f(f)).abs() < 1e-12, "R(f) at f = {f}: {got} vs {}", at_f(f));
    }
    // A perfect forecast scores ln R(y) alone.
    assert!((score(10.0) - r_y.ln()).abs() < 1e-12);
}

/// One row's score under `variance_at`, forecasting `f` for an observation of 10, on the
/// two-dose subject under `model` at its initial estimates.
fn score_one(model: &CompiledModel, f: f64, variance_at: SeqMapVariance) -> f64 {
    score_assay(model, f, variance_at, None, &model.default_params.sigma.values)
}

/// [`score_one`] with an assay error and the model's `σ` replaced by `sigma`.
fn score_assay(
    model: &CompiledModel, f: f64, variance_at: SeqMapVariance, assay: Option<SeqMapAssayError>,
    sigma: &[f64],
) -> f64 {
    let params = model.default_params.clone();
    let mut s = two_dose_subject();
    s.observations = vec![10.0; 5];
    forecast_terms(
        model,
        &s,
        &params.theta,
        &[f; 5],
        &vec![0.0; model.n_eta],
        sigma,
        model.residual_cov_at(&params),
        variance_at,
        assay,
        None,
    )[0]
}

/// The combined-error twin of `WT_MODEL` (σ_p 0.25, σ_a 0.91).
fn combined_wt_model() -> CompiledModel {
    let src = WT_MODEL
        .replace(
            "  sigma PROP_ERR ~ 0.1 (sd)\n",
            "  sigma PROP_ERR ~ 0.25 (sd)\n  sigma ADD_ERR ~ 0.91 (sd)\n",
        )
        .replace("DV ~ proportional(PROP_ERR)", "DV ~ combined(PROP_ERR, ADD_ERR)");
    crate::parser::model_parser::parse_full_model(&src).expect("parses").model
}

/// `midpoint` and `transform` against hand values on a combined error (y = 10), each
/// at a low and a high forecast, so a scorer that read `R` at `y`, at `f`, or that
/// dropped the log term reddens it: midpoint scales the squared error by `R((y+f)/2)`,
/// transform squares the asinh distance, and both keep `ln R(y)`. A perfect forecast
/// scores `ln R(y)` alone under both.
#[test]
fn midpoint_and_transform_scores_match_hand_values() {
    let model = combined_wt_model();
    let (sp, sa) = (0.25_f64, 0.91_f64);
    let r = |x: f64| (sp * x) * (sp * x) + sa * sa;
    let ln_r_y = r(10.0).ln();
    let g = |x: f64| (sp * x / sa).asinh() / sp;
    for f in [5.0, 20.0] {
        let want_mid = ln_r_y + (10.0 - f) * (10.0 - f) / r(0.5 * (10.0 + f));
        let got_mid = score_one(&model, f, SeqMapVariance::Midpoint);
        assert!((got_mid - want_mid).abs() < 1e-12, "midpoint at f = {f}: {got_mid} vs {want_mid}");
        // `average` divides by the mean of the two variances, not the variance at the
        // mean concentration — the two differ by 0.47 (f = 5) and 0.64 (f = 20) here.
        let want_avg = ln_r_y + (10.0 - f) * (10.0 - f) / (0.5 * (r(10.0) + r(f)));
        let got_avg = score_one(&model, f, SeqMapVariance::Average);
        // Measured realised error 0 at both forecasts (no reconstruction, two exp/ln
        // round trips); the bound matches midpoint's.
        assert!((got_avg - want_avg).abs() < 1e-12, "average at f = {f}: {got_avg} vs {want_avg}");
        assert!((got_avg - got_mid).abs() > 0.4, "average must not be midpoint");
        let want_tr = ln_r_y + (g(10.0) - g(f)).powi(2);
        let got_tr = score_one(&model, f, SeqMapVariance::Transform);
        // Measured worst realised error 7.1e-15 (the A, B reconstruction is exact
        // algebra on three rounded variances); the bound keeps ~1400× headroom.
        assert!((got_tr - want_tr).abs() < 1e-11, "transform at f = {f}: {got_tr} vs {want_tr}");
        // Neither is the R(y) or the R(f) score.
        for other in [SeqMapVariance::Observation, SeqMapVariance::Forecast] {
            let o = score_one(&model, f, other);
            assert!(
                (o - got_mid).abs() > 0.1 && (o - got_avg).abs() > 0.1 && (o - got_tr).abs() > 0.1,
                "{other:?}"
            );
        }
    }
    for v in [SeqMapVariance::Midpoint, SeqMapVariance::Average, SeqMapVariance::Transform] {
        assert!((score_one(&model, 10.0, v) - ln_r_y).abs() < 1e-12, "{v:?}");
    }
}

/// Under a proportional error a miss by a factor of 2 above the observation and one by a
/// factor of 2 below cost exactly the same under `midpoint` and `transform`, and do not
/// under `observation` (`R(y)` makes the low miss the cheap one) or `forecast` (`R(f)`
/// makes the high miss the cheap one) — the asymmetry these two exist to remove, with
/// both straddles asserted so the fixture cannot quietly become symmetric for all four.
#[test]
fn symmetric_scores_cost_a_ratio_miss_the_same_both_ways() {
    let (model, _, _) = warfarin(1);
    let gap = |v: SeqMapVariance| score_one(&model, 20.0, v) - score_one(&model, 5.0, v);
    for v in [SeqMapVariance::Midpoint, SeqMapVariance::Average, SeqMapVariance::Transform] {
        assert!(gap(v).abs() < 1e-9, "{v:?}: high − low = {}", gap(v));
    }
    assert!(gap(SeqMapVariance::Observation) > 1.0, "R(y): high miss dearer");
    assert!(gap(SeqMapVariance::Forecast) < -1.0, "R(f): low miss dearer");
    // Proportional σ: midpoint (4/9)/σ², transform (ln 2)²/σ², over ln R(y).
    let sd = model.default_params.sigma.values[0];
    let ln_r_y = (sd * 10.0).powi(2).ln();
    let rel = |got: f64, want: f64| (got - want).abs() <= 1e-10 * want;
    let mid = score_one(&model, 5.0, SeqMapVariance::Midpoint) - ln_r_y;
    assert!(rel(mid, (4.0 / 9.0) / (sd * sd)), "{mid}");
    let tr = score_one(&model, 5.0, SeqMapVariance::Transform) - ln_r_y;
    assert!(rel(tr, 2f64.ln().powi(2) / (sd * sd)), "{tr}");
    // Average: 2(r − 1)²/(1 + r²)/σ² at r = 1/2 is 0.4/σ².
    let avg = score_one(&model, 5.0, SeqMapVariance::Average) - ln_r_y;
    assert!(rel(avg, 0.4 / (sd * sd)), "{avg}");
}

/// Every `seqmap_variance` under an assay error, against hand values on `(0.05·x)² +
/// 0.1²` (y = 10, a low and a high forecast): the fixed error replaces the model's in
/// every `R`, and the model's `σ` no longer moves the score — while without the assay
/// error the same `σ` change does, so the test cannot pass on a scorer that ignores `σ`
/// altogether.
#[test]
fn assay_error_replaces_the_model_sigma_in_every_score() {
    let model = combined_wt_model();
    let assay = SeqMapAssayError { prop: 0.05, add: 0.1 };
    let r = |x: f64| assay.variance(x);
    assert_eq!(r(10.0), 0.25 + 0.01);
    let g = |x: f64| (0.05 * x / 0.1).asinh() / 0.05;
    let sigma = model.default_params.sigma.values.clone();
    let doubled: Vec<f64> = sigma.iter().map(|s| 2.0 * s).collect();
    for f in [5.0, 20.0] {
        let e2 = (10.0 - f) * (10.0 - f);
        let want = [
            (SeqMapVariance::Observation, r(10.0).ln() + e2 / r(10.0)),
            (SeqMapVariance::Forecast, r(f).ln() + e2 / r(f)),
            (SeqMapVariance::Midpoint, r(10.0).ln() + e2 / r(0.5 * (10.0 + f))),
            (SeqMapVariance::Average, r(10.0).ln() + e2 / (0.5 * (r(10.0) + r(f)))),
            (SeqMapVariance::Transform, r(10.0).ln() + (g(10.0) - g(f)).powi(2)),
        ];
        for (v, want) in want {
            let got = score_assay(&model, f, v, Some(assay), &sigma);
            // Measured worst realised relative error 9.1e-16 (transform at f = 20, from
            // the A, B reconstruction); the bound keeps ~100× headroom.
            assert!(
                (got - want).abs() < 1e-13 * want.abs().max(1.0),
                "{v:?} at f = {f}: {got} vs {want}"
            );
            let moved = score_assay(&model, f, v, Some(assay), &doubled);
            assert_eq!(got.to_bits(), moved.to_bits(), "{v:?}: σ moved the assay score");
            let own = score_assay(&model, f, v, None, &sigma);
            let own_moved = score_assay(&model, f, v, None, &doubled);
            assert!(
                (own - own_moved).abs() > 0.1,
                "{v:?}: without an assay error σ must move the score"
            );
        }
    }
}

/// With an assay error the model's `σ` still weights the MAP fits: doubling it leaves the
/// a-priori (group 1) term bit-identical — no MAP fit, so nothing reads `σ` — and moves
/// every later forecast. Without the assay error the group-1 term moves too, so the
/// straddle cannot hold for a scorer that kept reading the model's `σ`.
#[test]
fn assay_error_keeps_sigma_in_the_map_fits_only() {
    let (model, opts) = wt_model();
    let subject = two_dose_subject();
    let params = model.default_params.clone();
    let mut wide = params.clone();
    for s in wide.sigma.values.iter_mut() {
        *s *= 2.0;
    }
    let assay = FitOptions {
        seqmap_assay_error: Some(SeqMapAssayError { prop: 0.05, add: 0.1 }),
        ..opts.clone()
    };
    let a = eval_subject(&model, &subject, &SeqMapGroup::Obs, &params, &assay);
    let b = eval_subject(&model, &subject, &SeqMapGroup::Obs, &wide, &assay);
    assert_eq!(a.terms[0].to_bits(), b.terms[0].to_bits());
    assert_eq!(a.forecast[0].to_bits(), b.forecast[0].to_bits());
    for j in 1..a.forecast.len() {
        assert_ne!(
            a.forecast[j].to_bits(),
            b.forecast[j].to_bits(),
            "forecast {j} ignores the MAP σ"
        );
    }
    let own_a = eval_subject(&model, &subject, &SeqMapGroup::Obs, &params, &opts);
    let own_b = eval_subject(&model, &subject, &SeqMapGroup::Obs, &wide, &opts);
    assert!((own_a.terms[0] - own_b.terms[0]).abs() > 0.1);
}

/// The hybrid objective is `(1 − w)·score + w·(−2 ln L)`: `w = 0` evaluates no likelihood
/// and is the score bit for bit; `w = 0.5` weights both halves, with the score still the
/// sum of the table's rows and `−2 ln L` independent of `w`.
#[test]
fn hybrid_objective_weights_the_score_and_the_likelihood() {
    let (model, pop, opts) = warfarin(3);
    let params = model.default_params.clone();
    let (pure, table0) = evaluate_cold(&model, &pop, &params, &opts).unwrap();
    assert_eq!(table0.neg2ll, None);
    assert_eq!(table0.likelihood_weight, 0.0);
    assert_eq!(pure.to_bits(), table0.score.to_bits());

    let half = FitOptions { seqmap_likelihood_weight: 0.5, ..opts.clone() };
    let (ofv, table) = evaluate_cold(&model, &pop, &params, &half).unwrap();
    let l = table.neg2ll.expect("a weighted fit scores the likelihood");
    assert_eq!(table.score.to_bits(), pure.to_bits(), "the score ignores w");
    assert_eq!(ofv.to_bits(), (0.5 * pure + 0.5 * l).to_bits());
    let sum: f64 = table.subjects.iter().flat_map(|s| &s.ofv_term).sum();
    assert!((sum - table.score).abs() <= 1e-9 * table.score.abs());
    assert!((l - pure).abs() > 1.0, "the two halves differ on this fixture");

    let quarter = FitOptions { seqmap_likelihood_weight: 0.25, ..opts };
    let (ofv_q, table_q) = evaluate_cold(&model, &pop, &params, &quarter).unwrap();
    assert_eq!(table_q.neg2ll.unwrap().to_bits(), l.to_bits());
    assert_eq!(ofv_q.to_bits(), (0.75 * pure + 0.25 * l).to_bits());
    assert_eq!(hybrid_objective(3.0, Some(5.0), 0.0), 3.0);
}

/// A hybrid fit's reported OFV is the cold weighted objective at its estimates, and the
/// optimizer path (warm likelihood EBEs, restart checks) runs.
#[test]
fn hybrid_fit_reports_the_cold_weighted_objective() {
    let (model, pop, opts) = warfarin(2);
    let opts = FitOptions { outer_maxiter: 2, seqmap_likelihood_weight: 0.5, ..opts };
    let r = run_seqmap(&model, &pop, &model.default_params, &opts).unwrap();
    let (cold, table) = evaluate_cold(&model, &pop, &r.params, &opts).unwrap();
    assert_eq!(r.ofv.to_bits(), cold.to_bits());
    assert_eq!(r.seqmap.as_ref(), Some(&table), "the fit's table is that same evaluation");
    let l = table.neg2ll.unwrap();
    assert_eq!(cold.to_bits(), (0.5 * table.score + 0.5 * l).to_bits());
}

/// `transform_distance` against an independent numerical integral of `1/√R`, and each
/// special arm: additive (`B = 0`), proportional (`A = 0`, non-positive end → `NaN`), a
/// zero miss, and a midpoint variance off the quadratic shape (→ `NaN`, not a silently
/// wrong distance).
#[test]
fn transform_distance_is_the_integral_of_the_inverse_sd() {
    let simpson = |r: &dyn Fn(f64) -> f64, lo: f64, hi: f64| {
        let n = 20_000;
        let h = (hi - lo) / n as f64;
        let mut acc = 0.0;
        for i in 0..=n {
            let w = if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            acc += w / r(lo + i as f64 * h).sqrt();
        }
        acc * h / 3.0
    };
    let call = |r: &dyn Fn(f64) -> f64, y: f64, f: f64| {
        let s = y.abs().max(f.abs());
        transform_distance(y, f, s, r(s), r(2.0 * s), r(0.5 * (y + f)))
    };
    let combined = |x: f64| (0.25 * x) * (0.25 * x) + 0.91 * 0.91;
    let mut worst = 0.0_f64;
    for (y, f) in [(10.0, 5.0), (40.0, 0.05), (0.3, 60.0), (2.0, 0.0), (5.0, 5.0001)] {
        let got = call(&combined, y, f);
        let want = simpson(&combined, f, y);
        let err = (got - want).abs() / want.abs();
        assert!(err.is_finite(), "({y}, {f}): got {got}, want {want}");
        worst = worst.max(err);
    }
    // Measured worst relative error 2.1e-12 (Simpson's own error at n = 20 000);
    // the bound keeps ~470× headroom.
    assert!(worst < 1e-9, "worst relative error {worst}");
    let additive = |_: f64| 0.81;
    assert!((call(&additive, 10.0, 4.0) - 6.0 / 0.9).abs() < 1e-12);
    let prop = |x: f64| (0.2 * x) * (0.2 * x);
    assert!((call(&prop, 10.0, 5.0) - 2f64.ln() / 0.2).abs() < 1e-12);
    assert!(call(&prop, 10.0, 0.0).is_nan(), "log of a zero forecast");
    assert_eq!(call(&combined, 7.0, 7.0), 0.0);
    let s = 10.0;
    let bent =
        transform_distance(10.0, 5.0, s, combined(s), combined(2.0 * s), 1.01 * combined(7.5));
    assert!(bent.is_nan(), "a non-quadratic R must not be integrated as one");
}

/// No leakage, as a differential pair: changing the DV of group `k` or later must leave
/// group `k`'s forecast bit-identical, and changing an earlier group's DV must move it.
/// Either half alone is satisfied by an implementation that ignores the data entirely
/// (the second) or that fits on everything (the first).
#[test]
fn a_forecast_sees_earlier_groups_and_never_its_own() {
    let (model, pop, opts) = warfarin(1);
    let params = model.default_params.clone();
    let s = &pop.subjects[0];
    let k = 4; // forecast of the 5th observation
    let base = eval_subject(&model, s, &SeqMapGroup::Obs, &params, &opts);

    let mut later = s.clone();
    for y in &mut later.observations[k..] {
        *y *= 1.5;
    }
    let e_later = eval_subject(&model, &later, &SeqMapGroup::Obs, &params, &opts);
    assert_eq!(
        e_later.forecast[k].to_bits(),
        base.forecast[k].to_bits(),
        "group {k}'s forecast moved with its own or a later DV"
    );
    // ...while its score does move with its own DV.
    assert_ne!(e_later.terms[k], base.terms[k]);

    let mut earlier = s.clone();
    earlier.observations[k - 1] *= 1.5;
    let e_earlier = eval_subject(&model, &earlier, &SeqMapGroup::Obs, &params, &opts);
    assert_ne!(
        e_earlier.forecast[k], base.forecast[k],
        "group {k}'s forecast ignored an earlier DV"
    );
    // The a-priori forecast never depends on any DV.
    assert_eq!(e_earlier.forecast[0].to_bits(), base.forecast[0].to_bits());
}

/// The `η̂_<k` a group is forecast from is the MAP on exactly the earlier observations:
/// it matches the public `find_ebe` on a subject built by hand from those rows.
#[test]
fn group_eta_is_the_map_on_the_earlier_observations() {
    let (model, pop, opts) = warfarin(1);
    let params = model.default_params.clone();
    let s = &pop.subjects[0];
    let e = eval_subject(&model, s, &SeqMapGroup::Obs, &params, &opts);
    let k = 3;
    let mut by_hand = s.clone();
    by_hand.obs_times.truncate(k);
    by_hand.obs_raw_times.truncate(k);
    by_hand.observations.truncate(k);
    by_hand.obs_cmts.truncate(k);
    by_hand.cens.truncate(k);
    by_hand.obs_covariates.truncate(k);
    let mu_k = compute_mu_k(&model, &params.theta, opts.mu_referencing);
    let ebe = crate::estimation::inner_optimizer::find_ebe(
        &model,
        &by_hand,
        &params,
        opts.inner_maxiter,
        opts.inner_tol,
        None,
        Some(&mu_k),
        opts.inner_restarts,
    );
    let gap = (&e.etas[k] - &ebe.eta).amax();
    assert!(gap < 1e-4, "η̂_<{k} differs from find_ebe by {gap:e}");
    assert!(e.etas[k].amax() > 1e-3, "fixture's η̂ is not informative");
}

/// A row that cannot be scored sends the subject to the sentinel rather than being folded
/// out of a finite sum. (An invalid variance never gets here — `guard_variance` floors it
/// to `MIN_VARIANCE` — so the unscorable row is a non-finite forecast.)
#[test]
fn an_unscorable_row_is_the_sentinel_not_a_finite_sum() {
    let (model, pop, opts) = warfarin(1);
    let mut params = model.default_params.clone();
    params.theta[0] = f64::NAN; // TVCL: every forecast is NaN
    let e = eval_subject(&model, &pop.subjects[0], &SeqMapGroup::Obs, &params, &opts);
    assert!(e.terms.iter().all(|t| t.is_nan()), "{:?}", e.terms);
    assert_eq!(e.ofv, SUBJECT_SENTINEL_NLL);
}

#[test]
fn table_terms_sum_to_the_ofv_and_cold_evaluation_is_deterministic() {
    let (model, pop, opts) = warfarin(3);
    let params = model.default_params.clone();
    let (ofv, table) = evaluate_cold(&model, &pop, &params, &opts).unwrap();
    let (ofv2, table2) = evaluate_cold(&model, &pop, &params, &opts).unwrap();
    assert_eq!(ofv.to_bits(), ofv2.to_bits());
    assert_eq!(table, table2);
    let sum: f64 = table.subjects.iter().flat_map(|s| &s.ofv_term).sum();
    assert!((sum - ofv).abs() <= 1e-9 * ofv.abs());
    let s = &table.subjects[0];
    assert_eq!(s.group, (1..=s.obs_time.len()).collect::<Vec<_>>());
    assert_eq!(s.group_etas.len(), s.obs_time.len());
    assert!(s.group_etas[0].iter().all(|&v| v == 0.0));
}

/// `{model}-seqmap.csv`: one row per observation, the group's `η̂_<k` under the declared
/// η names, group 1's ETAs zero, and `OFV_TERM` summing to the OFV.
#[test]
fn seqmap_csv_writes_one_row_per_observation() {
    let (model, pop, opts) = warfarin(2);
    let params = model.default_params.clone();
    let (ofv, table) = evaluate_cold(&model, &pop, &params, &opts).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m-seqmap.csv");
    ferx_model::internal::write_seqmap_csv(&table, &model.eta_names, path.to_str().unwrap())
        .unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let mut lines = text.lines();
    assert_eq!(
        lines.next().unwrap(),
        "ID,TIME,DV,GROUP,FORECAST_IPRED,OFV_TERM,ETA_CL,ETA_V,ETA_KA"
    );
    let rows: Vec<Vec<&str>> = lines.map(|l| l.split(',').collect()).collect();
    assert_eq!(rows.len(), pop.n_obs());
    assert_eq!(rows[0][3], "1");
    assert_eq!(&rows[0][6..], ["0.000000"; 3]);
    assert_ne!(rows[1][6], "0.000000", "group 2 carries its η̂");
    let sum: f64 = rows.iter().map(|r| r[5].parse::<f64>().unwrap()).sum();
    // Six decimals per row.
    assert!((sum - ofv).abs() <= 1e-6 * rows.len() as f64, "{sum} vs {ofv}");
}

/// `maxiter = 0` evaluates at the initial estimates: the reported OFV is the cold
/// evaluation there, and nothing moves.
#[test]
fn maxiter_zero_reports_the_objective_at_the_initial_estimates() {
    let (model, pop, opts) = warfarin(3);
    let opts = FitOptions { outer_maxiter: 0, ..opts };
    let params = model.default_params.clone();
    let r = run_seqmap(&model, &pop, &params, &opts).unwrap();
    // The reported parameters went through the packed space (Ω's Cholesky round trip is
    // not bit-exact), so the OFV is bit-identical to a cold evaluation at *them*, and
    // within rounding of one at the declared estimates.
    let (at_reported, _) = evaluate_cold(&model, &pop, &r.params, &opts).unwrap();
    assert_eq!(r.ofv.to_bits(), at_reported.to_bits());
    let (at_init, _) = evaluate_cold(&model, &pop, &params, &opts).unwrap();
    assert!((r.ofv - at_init).abs() <= 1e-9 * at_init.abs(), "{} vs {at_init}", r.ofv);
    for (a, b) in r.params.theta.iter().zip(&params.theta) {
        assert!((a - b).abs() <= 1e-12 * b.abs(), "θ moved: {a} vs {b}");
    }
    assert!(r.covariance_matrix.is_none());
    assert!(r.warnings.iter().any(|w| w.contains("no covariance step")));
    assert_eq!(r.eta_hats.len(), pop.subjects.len(), "posthoc EBEs reported");
}

/// A value that comes back after the column moved on would put its later row in the earlier
/// group, so the group that ran between them is forecast from a row recorded after it
/// (values 1,1,2,2,1). Refused, naming the subject and column; the same column without the
/// return (1,1,2,2,2) is fine, so the refusal is the return and not the value count.
#[test]
fn a_column_value_that_returns_is_refused_and_one_that_does_not_is_grouped() {
    let with_groups = |vals: [f64; 5]| {
        let mut s = two_dose_subject();
        for (c, g) in s.obs_covariates.iter_mut().zip(vals) {
            c.insert("GRP".into(), g);
        }
        seqmap_groups(&s, &SeqMapGroup::Column("GRP".into()))
    };
    let err = with_groups([1.0, 1.0, 2.0, 2.0, 1.0]).unwrap_err();
    assert!(err.contains("seqmap_group = GRP") && err.contains("subject S"), "{err}");
    assert!(err.contains("`GRP` = 1 again at TIME 23"), "{err}");
    assert_eq!(with_groups([1.0, 1.0, 2.0, 2.0, 2.0]).unwrap(), vec![vec![0, 1], vec![2, 3, 4]]);
}

/// Two samples at one TIME (a parent and its metabolite, a duplicate assay) are one
/// group under `obs`: each is forecast from the MAP on the earlier instants only, so the two
/// forecasts coincide. Split into singletons the second would be forecast from a fit
/// that already contained the first, and the two forecasts would differ.
#[test]
fn obs_grouping_keeps_co_timed_samples_together() {
    let mut s = two_dose_subject();
    s.obs_times = vec![2.0, 11.9, 11.9, 14.0, 23.0];
    s.observations = vec![6.0, 3.0, 5.0, 9.0, 4.0];
    let g = seqmap_groups(&s, &SeqMapGroup::Obs).unwrap();
    assert_eq!(g, vec![vec![0], vec![1, 2], vec![3], vec![4]]);

    let (model, opts) = wt_model();
    let ev = eval_subject(&model, &s, &SeqMapGroup::Obs, &model.default_params, &opts);
    assert_eq!(ev.forecast[1].to_bits(), ev.forecast[2].to_bits(), "{:?}", ev.forecast);
    assert_ne!(ev.forecast[0].to_bits(), ev.forecast[1].to_bits());
}

/// `FitResult::ebe_convergence_warnings` counts outer iterations with an unconverged EBE; a
/// SEQMAP fit has no such iterations to count, and its unconverged (subject, group) MAP fits —
/// which can outnumber the subjects — are reported in a warning instead.
#[test]
fn unconverged_map_fits_are_a_warning_not_the_ebe_iteration_counter() {
    let (model, pop, opts) = warfarin(2);
    let o = FitOptions { outer_maxiter: 0, inner_maxiter: 1, inner_restarts: 0, ..opts };
    let r = run_seqmap(&model, &pop, &model.default_params, &o).unwrap();
    let w = r.warnings.iter().find(|w| w.contains("did not report convergence"));
    assert!(w.is_some(), "one inner iteration cannot converge: {:?}", r.warnings);
    assert_eq!(r.ebe_convergence_warnings, 0);
}

// ── scope and options ────────────────────────────────────────────────────────────

#[test]
fn scope_refusals_name_the_feature_and_only_apply_to_a_seqmap_chain() {
    let (model, _, opts) = warfarin(1);
    assert!(unsupported_model_reasons(&model, &opts).is_empty());

    let bad = FitOptions { optimizer: Optimizer::NloptLbfgs, nn_l2_lambda: 0.1, ..opts.clone() };
    let reasons = unsupported_model_reasons(&model, &bad);
    assert_eq!(reasons.len(), 2, "{reasons:?}");
    assert!(reasons[0].contains("nn_l2 / nn_smooth"), "{reasons:?}");
    assert!(reasons[1].contains("optimizer = auto or bobyqa"), "{reasons:?}");
    assert!(reasons.iter().all(|r| r.starts_with("method = seqmap does not support")));

    // One assay error cannot score several endpoints; on one endpoint it is in scope.
    let assay = FitOptions {
        seqmap_assay_error: Some(SeqMapAssayError { prop: 0.05, add: 0.1 }),
        ..opts.clone()
    };
    assert!(unsupported_model_reasons(&model, &assay).is_empty());
    let mut multi = crate::parser::model_parser::parse_full_model(
        &include_str!("../../examples/warfarin.ferx")
            .replace("method     = foce", "method = seqmap"),
    )
    .unwrap()
    .model;
    multi.error_spec = crate::types::ErrorSpec::PerCmt(HashMap::new());
    let reasons = unsupported_model_reasons(&multi, &assay);
    assert_eq!(reasons.len(), 1, "{reasons:?}");
    assert!(
        reasons[0].contains("seqmap_assay_error with more than one residual error model"),
        "{reasons:?}"
    );
    assert!(unsupported_model_reasons(&multi, &opts).is_empty());

    // The predictive variance needs a variance to add to: transform has none.
    for (variance, refused) in [
        (SeqMapVariance::Transform, true),
        (SeqMapVariance::Average, false),
        (SeqMapVariance::Forecast, false),
    ] {
        let o = FitOptions {
            seqmap_variance: variance,
            seqmap_predictive_variance: true,
            ..opts.clone()
        };
        let reasons = unsupported_model_reasons(&model, &o);
        assert_eq!(reasons.len(), usize::from(refused), "{variance:?}: {reasons:?}");
        if refused {
            assert!(
                reasons[0].contains("seqmap_predictive_variance with seqmap_variance = transform")
                    && reasons[0].contains("use observation, forecast, midpoint or average"),
                "{reasons:?}"
            );
        }
    }
    let transform = FitOptions { seqmap_variance: SeqMapVariance::Transform, ..opts.clone() };
    assert!(unsupported_model_reasons(&model, &transform).is_empty());

    let focei = FitOptions { method: EstimationMethod::FoceI, ..bad };
    assert!(unsupported_model_reasons(&model, &focei).is_empty());

    let (iov, _, iov_opts) =
        crate::estimation::inner_optimizer::test_helpers::warfarin_iov_fixture();
    // IOV is in scope, the predictive variance included (it stacks η and κ).
    let iov_seqmap = FitOptions {
        method: EstimationMethod::SeqMap,
        optimizer: Optimizer::Auto, // the fixture's BFGS is refused on its own
        seqmap_predictive_variance: true,
        ..iov_opts
    };
    assert!(unsupported_model_reasons(&iov, &iov_seqmap).is_empty());
}

/// `seqmap_variance = transform` rebuilds `R = A + B·x²` from three evaluations, so a residual
/// model of another shape is refused up front instead of scoring every row `NaN`. Both sides:
/// the power exponent is refused under `transform` and in scope under every other mode, and
/// the plain proportional twin is in scope under `transform`.
#[test]
fn transform_is_refused_for_a_residual_variance_that_is_not_quadratic() {
    let power = WT_MODEL
        .replace(
            "  sigma PROP_ERR ~ 0.1 (sd)\n",
            "  sigma PROP_ERR ~ 0.1 (sd)\n  theta RUV_POW(1.3, 0.01, 10.0)\n",
        )
        .replace("DV ~ proportional(PROP_ERR)", "DV ~ power(PROP_ERR, RUV_POW)");
    let power = crate::parser::model_parser::parse_full_model(&power).expect("parses").model;
    let (prop, opts) = wt_model();
    let transform = FitOptions { seqmap_variance: SeqMapVariance::Transform, ..opts.clone() };

    let reasons = unsupported_model_reasons(&power, &transform);
    assert_eq!(reasons.len(), 1, "{reasons:?}");
    assert!(reasons[0].contains("seqmap_variance = transform with this residual error model"));
    assert!(reasons[0].contains("Use observation, forecast, midpoint or average"), "{reasons:?}");
    assert!(unsupported_model_reasons(&prop, &transform).is_empty());
    for v in [SeqMapVariance::Observation, SeqMapVariance::Forecast, SeqMapVariance::Average] {
        let o = FitOptions { seqmap_variance: v, ..opts.clone() };
        assert!(unsupported_model_reasons(&power, &o).is_empty(), "{v:?}");
    }
}

/// A proportional-error row at DV = 0 has `R(y) = 0`, so every variance that reads `R` at
/// the observation gives it no finite score and the objective never moves (FOCEI, scoring
/// `R(f)`, fits it). Refused before the fit, naming the row; `forecast` and a positive DV are
/// fine, and `transform` also refuses a negative DV under pure proportional error, where its
/// distance is a log ratio.
#[test]
fn a_row_with_no_finite_score_is_refused_before_the_fit() {
    let (model, opts) = wt_model();
    let params = model.default_params.clone();
    let pop = |dv: f64| {
        let mut s = two_dose_subject();
        s.observations[2] = dv;
        Population {
            subjects: vec![s],
            covariate_names: vec!["WT".into()],
            dv_column: "DV".into(),
            input_columns: Vec::new(),
            exclusions: None,
            warnings: Vec::new(),
        }
    };
    let with = |v: SeqMapVariance| FitOptions { seqmap_variance: v, ..opts.clone() };
    let refusal = |dv: f64, v: SeqMapVariance| {
        let d = check_seqmap_data(&model, &pop(dv), &with(v), &params);
        assert!(d.len() <= 1);
        d.into_iter().next().map(|d| d.message.clone())
    };
    for v in [
        SeqMapVariance::Observation,
        SeqMapVariance::Midpoint,
        SeqMapVariance::Average,
        SeqMapVariance::Transform,
    ] {
        let m = refusal(0.0, v).unwrap_or_else(|| panic!("{v:?} scores DV = 0"));
        assert!(m.contains("subject S") && m.contains("TIME 12") && m.contains("DV = 0"), "{m}");
        assert!(m.contains("seqmap_variance = forecast"), "{m}");
        assert!(refusal(2.9, v).is_none(), "{v:?} scores a positive DV");
    }
    assert!(refusal(0.0, SeqMapVariance::Forecast).is_none());
    assert!(refusal(-1.0, SeqMapVariance::Transform).is_some(), "a log distance needs y > 0");
    assert!(refusal(-1.0, SeqMapVariance::Observation).is_none(), "R(y) = (yσ)² > 0");
    // Not a SEQMAP chain: nothing to refuse.
    let focei = FitOptions { method: EstimationMethod::FoceI, ..opts.clone() };
    assert!(check_seqmap_data(&model, &pop(0.0), &focei, &params).is_empty());
}

#[test]
fn parser_reads_the_method_and_its_options() {
    use crate::parser::model_parser::parse_method_token;
    assert_eq!(parse_method_token("SeqMap"), Ok(EstimationMethod::SeqMap));
    let with = |extra: &str| {
        let src = WT_MODEL.replace("method = seqmap", &format!("method = seqmap\n  {extra}"));
        crate::parser::model_parser::parse_full_model(&src).expect("parses").fit_options
    };
    assert_eq!(with("").seqmap_group, SeqMapGroup::Obs);
    assert!(!with("").seqmap_censor_covariates);
    assert_eq!(with("seqmap_group = DOSE").seqmap_group, SeqMapGroup::Dose);
    assert_eq!(with("seqmap_group = obs").seqmap_group, SeqMapGroup::Obs);
    let col = crate::parser::model_parser::parse_full_model(
        &WT_MODEL.replace("method = seqmap", "method = seqmap\n  seqmap_group = TDMGRP"),
    )
    .unwrap();
    assert_eq!(col.fit_options.seqmap_group, SeqMapGroup::Column("TDMGRP".into()));
    assert!(
        col.model.referenced_covariates.iter().any(|c| c == "TDMGRP"),
        "the grouping column is read from the data"
    );
    assert!(with("seqmap_censor_covariates = true").seqmap_censor_covariates);
    assert_eq!(with("").seqmap_variance, SeqMapVariance::Observation);
    assert_eq!(with("seqmap_variance = Forecast").seqmap_variance, SeqMapVariance::Forecast);
    assert_eq!(with("seqmap_variance = observation").seqmap_variance, SeqMapVariance::Observation);
    assert_eq!(with("seqmap_variance = midpoint").seqmap_variance, SeqMapVariance::Midpoint);
    assert_eq!(with("seqmap_variance = Average").seqmap_variance, SeqMapVariance::Average);
    assert_eq!(with("seqmap_variance = Transform").seqmap_variance, SeqMapVariance::Transform);
    assert_eq!(with("").seqmap_assay_error, None);
    assert_eq!(with("").seqmap_likelihood_weight, 0.0);
    let assay = |prop, add| Some(SeqMapAssayError { prop, add });
    assert_eq!(
        with("seqmap_assay_error = combined(0.05, 0.1)").seqmap_assay_error,
        assay(0.05, 0.1)
    );
    assert_eq!(
        with("seqmap_assay_error = Proportional(0.05)").seqmap_assay_error,
        assay(0.05, 0.0)
    );
    assert_eq!(with("seqmap_assay_error = additive(0.1)").seqmap_assay_error, assay(0.0, 0.1));
    assert_eq!(with("seqmap_assay_error = none").seqmap_assay_error, None);
    assert_eq!(with("seqmap_likelihood_weight = 0.5").seqmap_likelihood_weight, 0.5);
    let refused = |extra: &str| {
        crate::parser::model_parser::parse_full_model(
            &WT_MODEL.replace("method = seqmap", &format!("method = seqmap\n  {extra}")),
        )
        .err()
        .unwrap_or_else(|| panic!("`{extra}` was accepted"))
    };
    for bad in [
        "seqmap_assay_error = combined(0.05)",
        "seqmap_assay_error = additive(0.1, 0.2)",
        "seqmap_assay_error = exponential(0.1)",
        "seqmap_assay_error = 0.05",
        "seqmap_assay_error = combined(0.05, x)",
    ] {
        let e = refused(bad);
        assert!(
            e.contains("`combined(PROP, ADD)`, `proportional(PROP)`, `additive(ADD)` or `none`"),
            "{bad}: {e}"
        );
    }
    for bad in ["seqmap_assay_error = combined(0, 0)", "seqmap_assay_error = additive(-0.1)"] {
        let e = refused(bad);
        assert!(e.contains("non-negative and not both zero"), "{bad}: {e}");
    }
    for bad in ["seqmap_likelihood_weight = 1.5", "seqmap_likelihood_weight = -0.1"] {
        let e = refused(bad);
        assert!(e.contains("seqmap_likelihood_weight must be in [0.0, 1.0]"), "{bad}: {e}");
    }
    let bad = crate::parser::model_parser::parse_full_model(
        &WT_MODEL.replace("method = seqmap", "method = seqmap\n  seqmap_variance = ipred"),
    )
    .err()
    .expect("an unknown convention is refused");
    assert!(
        bad.contains("seqmap_variance")
            && bad.contains("`observation`, `forecast`, `midpoint`, `average` or `transform`"),
        "{bad}"
    );
}

// ── flat-ω probe ─────────────────────────────────────────────────────────────────

/// An `η` nothing reads leaves the forecasts unchanged when its `ω` moves, and is
/// named; an `η` on clearance is not. Both sides in one test, so a probe that never or
/// always fires reddens it.
#[test]
fn flat_omega_probe_names_only_an_unconstraining_eta() {
    let src = WT_MODEL
        .replace("  omega ETA_V  ~ 0.04\n", "  omega ETA_V  ~ 0.04\n  omega ETA_X  ~ 0.2\n")
        .replace("  KA = TVKA\n", "  KA = TVKA\n  UNUSED = exp(ETA_X)\n");
    let parsed = crate::parser::model_parser::parse_full_model(&src).expect("parses");
    let model = parsed.model;
    let opts = FitOptions { verbose: false, ..parsed.fit_options };
    let mut s = two_dose_subject();
    s.dose_covariates = vec![wt(70.0); 2];
    s.obs_covariates = vec![wt(70.0); 5];
    let (_, mut pop, _) = warfarin(1);
    pop.subjects = vec![s.clone(), Subject { id: "T".into(), ..s }];
    let params = model.default_params.clone();
    let groups = population_groups(&pop, &opts).unwrap();
    let x = pack_params(&params);
    let fixed = vec![false; x.len()];
    let objective = |x: &[f64]| {
        let p = unpack_seqmap(x, &params, opts.seqmap_estimate);
        cold_objective(&model, &pop, &groups, &p, &opts).0.total
    };
    let w = flat_omega_warnings(&params, &x, &fixed, objective(&x), objective);
    let eta_x = coordinate_names(&params)
        .into_iter()
        .find(|n| n.contains("ETA_X"))
        .expect("ETA_X coordinate");
    assert_eq!(w, vec![flat_omega_message(&eta_x)]);
}

// ── restart-until-stalled ────────────────────────────────────────────────────────

/// A scripted optimizer: each leg jumps to the next point of `path` (1-D), reports the
/// given outcome, and spends `evals`; `cold(z) = z[0]`, so the objective *is* the point.
fn scripted(path: &[(f64, bool, bool)], evals: usize) -> (Restarted, Vec<f64>) {
    let mut i = 0;
    let mut starts = Vec::new();
    let out = restart_until_stalled(
        vec![100.0],
        1_000,
        |z, _budget| {
            starts.push(z[0]);
            let (to, ok, budget_hit) = path[i.min(path.len() - 1)];
            i += 1;
            Leg { z: vec![to], ok, budget_hit, evals }
        },
        |z| z[0],
    );
    (out, starts)
}

/// The restart rule, each branch against a scripted optimizer:
/// - a leg that still gains more than `SEQMAP_RESTART_MIN_GAIN` is followed by a restart
///   *from its point*, and the first leg that gains less ends the fit converged — the
///   two straddle the threshold, so a rule that never restarts (BOBYQA's own stop, the
///   bug) or always restarts reddens it;
/// - a leg whose point scores worse cold never replaces the best one;
/// - the budget, an NLopt failure and the leg cap each end the fit on their own stop, which
///   `run_seqmap` reports as not converged.
#[test]
fn seqmap_restarts_until_a_leg_stops_paying() {
    let g = SEQMAP_RESTART_MIN_GAIN;
    // 100 → 60 (gain 40) → 59.5 (0.5) → 59.5 − g/2 (below the threshold): three legs.
    let last = 59.5 - g / 2.0;
    let (out, starts) =
        scripted(&[(60.0, true, false), (59.5, true, false), (last, true, false)], 10);
    assert_eq!(out.stop, RestartStop::Stalled);
    assert_eq!(out.legs, 3, "restarted while the gain exceeded the threshold");
    assert_eq!(starts, vec![100.0, 60.0, 59.5], "each restart starts from the best point");
    assert_eq!(out.z, vec![last], "a sub-threshold gain is still kept");

    // A leg that ends worse (warm-start noise) is discarded and stops the fit.
    let (out, _) = scripted(&[(60.0, true, false), (61.0, true, false)], 10);
    assert_eq!(out.stop, RestartStop::Stalled);
    assert_eq!(out.z, vec![60.0]);

    // Budget, failure and cap: never converged, best point kept.
    let (out, _) = scripted(&[(60.0, true, false), (50.0, false, true)], 10);
    assert_eq!((out.stop, out.z.clone()), (RestartStop::Budget, vec![50.0]));
    let (out, _) = scripted(&[(60.0, false, false)], 10);
    assert_eq!(out.stop, RestartStop::LegFailed);
    let ever_better: Vec<(f64, bool, bool)> =
        (1..=SEQMAP_MAX_LEGS + 2).map(|k| (100.0 - k as f64, true, false)).collect();
    let (out, starts) = scripted(&ever_better, 10);
    assert_eq!(out.stop, RestartStop::Cap);
    assert_eq!(starts.len(), SEQMAP_MAX_LEGS);
    // The shared budget: 1,000 evaluations at 400 per leg allows three legs.
    let (out, starts) = scripted(&ever_better, 400);
    assert_eq!((out.stop, starts.len()), (RestartStop::Budget, 3));
}

// ── posterior-predictive variance ────────────────────────────────────────────────

/// [`predictive_variance`]'s covariance-form (Kalman) update against the information form
/// `Σ = (Ω⁻¹ + J_pᵀ R_p⁻¹ J_p)⁻¹`, computed here independently, on a correlated `Ω`; and
/// `Σ = Ω` with no past rows. The two forms are algebraically equal, so they agree to
/// rounding — measured worst relative gap 2.2e-16; bound 1e-12. A skipped update (`Σ = Ω`
/// always) misses by tens of percent on the rows with past data, and a zero-variance `η`
/// (no `Ω⁻¹`) still has a finite answer, zero on a row that loads only on it.
#[test]
fn predictive_variance_is_the_linearized_posterior_predictive() {
    let omega = nalgebra::DMatrix::from_row_slice(2, 2, &[0.5, 0.1, 0.1, 0.2]);
    let jac = nalgebra::DMatrix::from_row_slice(
        5,
        2,
        &[1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 0.3, -1.5, 2.0, 4.0],
    );
    let past = [0usize, 2];
    let r_past = [0.4, 0.9];

    let prior = predictive_variance(&omega, &jac, &[], &[]).unwrap();
    let post = predictive_variance(&omega, &jac, &past, &r_past).unwrap();

    let jp = nalgebra::DMatrix::from_fn(2, 2, |r, c| jac[(past[r], c)]);
    let r_inv = nalgebra::DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
        2,
        r_past.iter().map(|r| 1.0 / r),
    ));
    let sigma_info = (omega.clone().try_inverse().unwrap() + jp.transpose() * r_inv * &jp)
        .try_inverse()
        .unwrap();
    let mut worst = 0.0_f64;
    for j in 0..5 {
        let row = jac.row(j);
        let want_prior = (&row * &omega * row.transpose())[(0, 0)];
        let want_post = (&row * &sigma_info * row.transpose())[(0, 0)];
        let err_prior = (prior[j] - want_prior).abs() / want_prior;
        let err_post = (post[j] - want_post).abs() / want_post;
        assert!(err_prior.is_finite() && err_post.is_finite(), "row {j}");
        worst = worst.max(err_prior).max(err_post);
        assert!(post[j] < prior[j], "row {j}: the past data must narrow it");
    }
    eprintln!("predictive_variance vs information form: worst rel gap {worst:e}");
    assert!(worst <= 1e-12, "{worst:e}");

    // A zero-variance η: no Ω⁻¹ exists, the covariance form does not need one.
    let degenerate = nalgebra::DMatrix::from_row_slice(2, 2, &[0.5, 0.0, 0.0, 0.0]);
    let p = predictive_variance(&degenerate, &jac, &past, &r_past).unwrap();
    // Only η₁ varies, so row 0 (`J = [1, 0]`) is the scalar posterior variance of η₁ given
    // past rows 0 and 2, which both load it with weight 1.
    let scalar = 1.0 / (1.0 / 0.5 + 1.0 / 0.4 + 1.0 / 0.9);
    assert!((p[0] - scalar).abs() <= 1e-15, "{} vs {scalar}", p[0]);
    let only_second = nalgebra::DMatrix::from_row_slice(1, 2, &[0.0, 3.0]);
    assert_eq!(predictive_variance(&degenerate, &only_second, &[], &[]).unwrap(), vec![0.0]);
    // Unusable inputs are `None`, not a finite guess.
    assert!(predictive_variance(&omega, &jac, &past, &[0.4, f64::NAN]).is_none());
    assert!(predictive_variance(&omega, &jac, &past, &[0.4]).is_none());
}

/// With a predictive variance `P` every `R(x)` in the score becomes `R(x) + P`, in the log
/// term and the squared-error scale alike — hand values on a combined error (y = 10,
/// f = 11, P = 3) for each variance convention, and for an assay error. `P = 0` is the
/// plain score to rounding (the log/exp round trip; bound 1e-13). Measured: the hand
/// values match exactly (gap 0); bound 1e-12.
#[test]
fn predictive_variance_adds_to_every_residual_variance_in_the_score() {
    let model = combined_wt_model();
    let params = model.default_params.clone();
    let mut s = two_dose_subject();
    s.observations = vec![10.0; 5];
    // The miss is small next to `R`, so `ln V + e²/V` is far from its minimum at `V = e²`
    // and adding `P` moves every score by more than 0.2.
    let (y, f, p) = (10.0_f64, 11.0_f64, 3.0_f64);
    let score = |variance_at, assay, pv: Option<&[f64]>| {
        forecast_terms(
            &model,
            &s,
            &params.theta,
            &[f; 5],
            &vec![0.0; model.n_eta],
            &params.sigma.values,
            model.residual_cov_at(&params),
            variance_at,
            assay,
            pv,
        )[0]
    };
    let r = |x: f64| (0.25 * x) * (0.25 * x) + 0.91 * 0.91;
    let e2 = (y - f) * (y - f);
    let cases = [
        (SeqMapVariance::Forecast, (r(f) + p).ln() + e2 / (r(f) + p)),
        (SeqMapVariance::Observation, (r(y) + p).ln() + e2 / (r(y) + p)),
        (SeqMapVariance::Midpoint, (r(y) + p).ln() + e2 / (r(0.5 * (y + f)) + p)),
        (SeqMapVariance::Average, (r(y) + p).ln() + e2 / (0.5 * (r(y) + p + r(f) + p))),
    ];
    let mut worst = 0.0_f64;
    for (v, want) in cases {
        let got = score(v, None, Some(&[p; 5]));
        assert!(got.is_finite() && want.is_finite(), "{v:?}");
        worst = worst.max((got - want).abs());
        // The plain score is a different number: the fixture straddles the term.
        assert!((score(v, None, None) - want).abs() > 0.2, "{v:?}");
        let zero = score(v, None, Some(&[0.0; 5]));
        assert!((zero - score(v, None, None)).abs() <= 1e-13, "{v:?}");
    }
    // An assay error is the `R` the predictive term adds to.
    let assay = SeqMapAssayError { prop: 0.05, add: 0.1 };
    let ra = |x: f64| assay.variance(x);
    let got = score(SeqMapVariance::Forecast, Some(assay), Some(&[p; 5]));
    let want = (ra(f) + p).ln() + e2 / (ra(f) + p);
    assert!(got.is_finite() && want.is_finite());
    worst = worst.max((got - want).abs());
    eprintln!("predictive score vs hand values: worst abs gap {worst:e}");
    assert!(worst <= 1e-12, "{worst:e}");
}

/// A model linear in `η` with an additive error: `y = (B + η_B) + (S + η_S)·t + ε`, with
/// correlated `η`. There the linearization is exact, so by the chain rule
/// `p(y) = Πₖ p(yₖ | y_<k)` the posterior-predictive SEQMAP score over one-observation
/// groups **is** the marginal `−2 ln L` — which FOCE(I) also computes exactly for this
/// model. Agreement checks the Jacobian, the posterior update, the prior predictive of the
/// first group and the score's assembly together, against the FOCEI likelihood path.
/// Without the predictive term the score is a different number.
///
/// Measured (macOS arm64): the two agree to 3.5e-14 relative (rounding plus the EBE
/// solves' tolerance, which enters both only at second order); bound 1e-8.
#[test]
fn predictive_score_is_the_marginal_likelihood_of_a_linear_gaussian_model() {
    const LINEAR: &str = "
[parameters]
  theta TVB(5.0, -100.0, 100.0)
  theta TVS(1.0, -100.0, 100.0)
  block_omega (ETA_B, ETA_S) = [0.8, 0.15, 0.3]
  sigma ADD ~ 0.5 (variance)
[individual_parameters]
  B = TVB + ETA_B
  S = TVS + ETA_S
[structural_model]
  y = B + S * TIME
[error_model]
  DV ~ additive(ADD)
[fit_options]
  method = seqmap
  seqmap_variance = forecast
  seqmap_predictive_variance = true
";
    let parsed = crate::parser::model_parser::parse_full_model(LINEAR).expect("parses");
    let model = parsed.model;
    let opts = FitOptions { verbose: false, ..parsed.fit_options };
    assert!(opts.seqmap_predictive_variance);
    let subject = |id: &str, ys: &[f64]| {
        let obs_times = vec![0.5, 1.0, 2.5, 4.0][..ys.len()].to_vec();
        Subject {
            id: id.into(),
            obs_covariates: vec![HashMap::new(); ys.len()],
            observations: ys.to_vec(),
            obs_cmts: vec![1; ys.len()],
            cens: vec![0; ys.len()],
            obs_times,
            ..Subject::default()
        }
    };
    let pop = Population {
        subjects: vec![
            subject("1", &[6.1, 5.2, 9.0, 11.3]),
            subject("2", &[4.0, 4.9, 6.2]),
            subject("3", &[7.5, 8.8, 10.1, 14.0]),
        ],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };
    let params = model.default_params.clone();
    let (score, table) = evaluate_cold(&model, &pop, &params, &opts).unwrap();
    let (neg2ll, _) = likelihood_neg2ll(&model, &pop, &params, None, &opts);
    let gap = (score - neg2ll).abs() / neg2ll.abs().max(1.0);
    eprintln!("prequential predictive {score} vs FOCEI -2LL {neg2ll}: rel gap {gap:e}");
    assert!(score.is_finite() && neg2ll.is_finite());
    assert!(table.predictive_variance);
    assert!(gap <= 1e-8, "{gap:e}");

    let plain = FitOptions { seqmap_predictive_variance: false, ..opts };
    let (without, _) = evaluate_cold(&model, &pop, &params, &plain).unwrap();
    assert!((without - neg2ll).abs() > 1.0, "{without} vs {neg2ll}");
}

// ── estimating a subset (seqmap_estimate) ────────────────────────────────────────

/// `SeqMapEstimate` naming exactly the given groups.
fn groups(theta: bool, omega: bool, sigma: bool) -> SeqMapEstimate {
    SeqMapEstimate { theta, omega, sigma }
}

/// The outer loop's free set is every non-FIXed coordinate whose group `seqmap_estimate`
/// names, for each single group and for `omega, sigma`. A coordinate FIXed in the model
/// stays out whatever is named, so the option only ever removes coordinates.
#[test]
fn seqmap_estimate_frees_exactly_the_named_groups() {
    let src = include_str!("../../examples/warfarin.ferx")
        .replace("method     = foce", "method = seqmap")
        .replace("theta TVKA(1.5, 0.01, 50.0)", "theta TVKA(1.5, 0.01, 50.0, FIX)")
        .replace("omega ETA_KA ~ 0.30", "omega ETA_KA ~ 0.30 FIX");
    let model = crate::parser::model_parser::parse_full_model(&src).expect("parses").model;
    let start = pack_with_bounds(&model.default_params);
    assert!(start.fixed.iter().any(|&f| f), "the fixture FIXes something");
    let kinds = coordinate_kinds(&model.default_params);
    let names = coordinate_names(&model.default_params);
    let named = |free: &[usize]| free.iter().map(|&i| names[i].clone()).collect::<Vec<_>>();
    let unfixed: Vec<usize> = (0..start.fixed.len()).filter(|&i| !start.fixed[i]).collect();
    let is_omega = |k: PackedCoordKind| {
        matches!(k, PackedCoordKind::OmegaDiagonal | PackedCoordKind::OmegaOffDiagonal)
    };

    for (est, keep, n) in [
        (SeqMapEstimate::ALL, &(|_| true) as &dyn Fn(PackedCoordKind) -> bool, 5),
        (groups(true, false, false), &|k| k == PackedCoordKind::Theta, 2),
        (groups(false, true, false), &is_omega, 2),
        (groups(false, false, true), &|k| k == PackedCoordKind::Sigma, 1),
        (groups(false, true, true), &|k| k != PackedCoordKind::Theta, 3),
    ] {
        let free = free_coordinates(&model.default_params, &start.fixed, est);
        let want: Vec<usize> = unfixed.iter().copied().filter(|&i| keep(kinds[i])).collect();
        assert_eq!(free, want, "{est:?}: {:?}", named(&free));
        assert_eq!(free.len(), n, "{est:?}: {:?}", named(&free));
    }
}

/// A fit that estimates only some groups returns every other group bit for bit as it
/// started (θ and σ unpack through a log and Ω through a Cholesky factor, so this needs
/// the copy in `unpack_seqmap`, not just a smaller free set) while moving the named ones.
/// The same fit estimating everything moves θ, so the fixture straddles the option.
#[test]
fn seqmap_estimate_fit_holds_the_unnamed_groups_bit_for_bit() {
    let (model, pop, opts) = warfarin(2);
    let start = model.default_params.clone();
    let fit = |est: SeqMapEstimate| {
        let o = FitOptions {
            outer_maxiter: 2,
            seqmap_variance: SeqMapVariance::Transform,
            seqmap_estimate: est,
            ..opts.clone()
        };
        run_seqmap(&model, &pop, &start, &o).unwrap().params
    };
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let omega_bits = |p: &ModelParameters| bits(p.omega.matrix.as_slice());
    let same_theta = |p: &ModelParameters| bits(&p.theta) == bits(&start.theta);
    let same_omega = |p: &ModelParameters| omega_bits(p) == omega_bits(&start);
    let same_sigma = |p: &ModelParameters| bits(&p.sigma.values) == bits(&start.sigma.values);

    let omega_only = fit(groups(false, true, false));
    assert!(same_theta(&omega_only) && same_sigma(&omega_only));
    assert!(!same_omega(&omega_only), "Ω is estimated");

    let variances = fit(groups(false, true, true));
    assert!(same_theta(&variances));
    assert!(!same_omega(&variances) || !same_sigma(&variances));

    let sigma_only = fit(groups(false, false, true));
    assert!(same_theta(&sigma_only) && same_omega(&sigma_only));
    assert!(!same_sigma(&sigma_only), "σ is estimated");

    assert!(!same_theta(&fit(SeqMapEstimate::ALL)));

    let (_, table) = evaluate_cold(
        &model,
        &pop,
        &omega_only,
        &FitOptions { seqmap_estimate: groups(false, true, false), ..opts.clone() },
    )
    .unwrap();
    assert_eq!(table.estimate, groups(false, true, false));
}

#[test]
fn parser_reads_seqmap_estimate() {
    let with = |extra: &str| {
        let src = WT_MODEL.replace("method = seqmap", &format!("method = seqmap\n  {extra}"));
        crate::parser::model_parser::parse_full_model(&src).map(|p| p.fit_options.seqmap_estimate)
    };
    assert_eq!(with("").unwrap(), SeqMapEstimate::ALL);
    assert_eq!(with("seqmap_estimate = all").unwrap(), SeqMapEstimate::ALL);
    assert_eq!(with("seqmap_estimate = omega").unwrap(), groups(false, true, false));
    assert_eq!(with("seqmap_estimate = Omega, sigma").unwrap(), groups(false, true, true));
    assert_eq!(with("seqmap_estimate = [theta, sigma]").unwrap(), groups(true, false, true));
    for bad in ["seqmap_estimate = eta", "seqmap_estimate = omega,", "seqmap_estimate = "] {
        let e = with(bad).unwrap_err();
        assert!(e.contains("seqmap_estimate"), "{bad}: {e}");
    }
}

// ── inter-occasion variability ───────────────────────────────────────────────────

/// A subject whose observations fall in occasions 1 and 2 while occasion 0 carries only
/// its first dose: the full subject's κ groups are `[1, 2, 0]` (observation occasions
/// first, then dose-only ones), but truncated to its occasion-1 samples they are
/// `[1, 0, 2]`. [`kappas_by_occasion`] must match by label: κ fitted for occasion 0 lands
/// in the full subject's third slot, and occasion 2 — which the truncation has only as a
/// dose — keeps the κ the fit gave it. A positional copy would swap occasions 0 and 2.
/// An occasion the fit has no group for at all gets the prior mean 0.
#[test]
fn kappas_follow_their_occasion_label_through_a_truncation() {
    let full = Subject {
        id: "IOV".into(),
        doses: vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(24.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(48.0, 100.0, 1, 0.0, false, 0.0),
        ],
        dose_occasions: vec![0, 1, 2],
        obs_times: vec![26.0, 30.0, 50.0, 60.0],
        observations: vec![5.0, 4.0, 6.0, 3.0],
        obs_cmts: vec![1; 4],
        cens: vec![0; 4],
        occasions: vec![1, 1, 2, 2],
        ..Subject::default()
    };
    let label = |s: &Subject| -> Vec<u32> { iov_occasion_groups(s).iter().map(|g| g.0).collect() };
    assert_eq!(label(&full), vec![1, 2, 0], "fixture: full-subject group order");
    let fit = subject_with_obs(&full, &[0, 1]);
    assert_eq!(label(&fit), vec![1, 0, 2], "fixture: truncation reorders the groups");

    let k = |v: f64| DVector::from_vec(vec![v]);
    // κ in the fit's own order: occasion 1 → 0.3, occasion 0 → −0.2, occasion 2 → 0.05.
    let got = kappas_by_occasion(&fit, &[k(0.3), k(-0.2), k(0.05)], &full, 1);
    assert_eq!(got, vec![vec![0.3], vec![0.05], vec![-0.2]]);

    // Without the occasion-2 dose, the truncation has no group for occasion 2 at all.
    let mut no_dose2 = full.clone();
    no_dose2.doses.truncate(2);
    no_dose2.dose_occasions.truncate(2);
    let fit = subject_with_obs(&no_dose2, &[0, 1]);
    assert_eq!(label(&fit), vec![1, 0]);
    let got = kappas_by_occasion(&fit, &[k(0.3), k(-0.2)], &no_dose2, 1);
    assert_eq!(got, vec![vec![0.3], vec![0.0], vec![-0.2]]);
}

/// A κ is a fresh draw per occasion from one variance, so a kappa model is the same model
/// as one with a separate η per occasion, each with that variance, switched by `TIME` — the
/// way NONMEM's `$OMEGA BLOCK(1) SAME` is often written. On `warfarin_iov` with the
/// occasions derived by `iov_occasion = time(110)` (no record lies in `[110, 120)`, so the
/// rule and the twin's `TIME >= 110` split every record alike), SEQMAP must forecast every
/// observation the same way under both and score the same OFV: the IOV MAP fits, the
/// label mapping of κ into the forecast, and `predict_iov` together, against the plain η
/// path. Both must also differ from the model without the occasion effect, so the
/// comparison cannot pass with κ ignored.
///
/// Measured (macOS arm64): worst forecast gap 3.1e-7 relative, OFV gap 4.6e-8 relative —
/// the two MAP searches stop at slightly different points (the IOV search runs on its own
/// optimizer path); bounds 1e-5 and 1e-6. Without the occasion effect the forecasts move by
/// up to 2.1 relative and the OFV from 69.8 to 329.7.
#[test]
fn seqmap_on_a_kappa_model_matches_its_two_eta_twin() {
    let base = include_str!("../../examples/warfarin_iov.ferx")
        .replace("method     = foce", "method = seqmap\n  maxiter = 0")
        .replace("kappa KAPPA_CL ~ 0.01", "kappa KAPPA_CL ~ 0.09");
    let kappa_src = base.replace("iov_column = OCC", "iov_occasion = time(110)");
    let twin_src = base
        .replace("iov_column = OCC\n", "")
        .replace(
            "kappa KAPPA_CL ~ 0.09",
            "omega ETA_K1 ~ 0.09\n  omega ETA_K2 ~ 0.09",
        )
        .replace(
            "CL = TVCL * exp(ETA_CL + KAPPA_CL)",
            "KAP = ETA_K1\n  if (TIME >= 110) {\n    KAP = ETA_K2\n  }\n  CL = TVCL * exp(ETA_CL + KAP)",
        );
    let none_src = twin_src.replace("exp(ETA_CL + KAP)", "exp(ETA_CL)");
    assert!(kappa_src.contains("iov_occasion") && twin_src.contains("ETA_K2"));

    let load = |src: &str, rule: bool, predictive: bool| {
        let parsed = crate::parser::model_parser::parse_full_model(src).expect("parses");
        let (mut pop, _) = crate::api::read_population_for(
            &parsed.model,
            &parsed.covariate_decls,
            "data/warfarin_iov.csv",
            None,
            None,
            None,
            &parsed.column_map,
        )
        .expect("data loads");
        pop.subjects.truncate(3);
        if rule {
            crate::api::apply_iov_occasion_rule(
                &mut pop,
                &parsed.fit_options.iov_occasion,
                false,
                &mut Vec::new(),
            );
        }
        let opts = FitOptions {
            verbose: false,
            seqmap_predictive_variance: predictive,
            ..parsed.fit_options
        };
        let params = parsed.model.default_params.clone();
        let (ofv, table) = evaluate_cold(&parsed.model, &pop, &params, &opts).expect("evaluates");
        (parsed.model, ofv, table)
    };
    let (kmodel, k_ofv, k_tab) = load(&kappa_src, true, false);
    assert!(kmodel.n_kappa == 1, "fixture: a kappa model");
    let (_, t_ofv, t_tab) = load(&twin_src, false, false);
    let (_, n_ofv, n_tab) = load(&none_src, false, false);

    let rows = |t: &SeqMapResult| -> Vec<f64> {
        t.subjects.iter().flat_map(|s| s.forecast_ipred.clone()).collect()
    };
    let (kf, tf, nf) = (rows(&k_tab), rows(&t_tab), rows(&n_tab));
    assert_eq!(kf.len(), tf.len());
    let mut worst = 0.0_f64;
    let mut worst_none = 0.0_f64;
    for ((k, t), n) in kf.iter().zip(&tf).zip(&nf) {
        assert!(k.is_finite() && t.is_finite() && n.is_finite(), "{k} {t} {n}");
        worst = worst.max((k - t).abs() / t.abs().max(1e-3));
        worst_none = worst_none.max((t - n).abs() / t.abs().max(1e-3));
    }
    let ofv_gap = (k_ofv - t_ofv).abs() / t_ofv.abs();
    eprintln!(
        "kappa vs two-eta twin: worst forecast rel gap {worst:e}, OFV {k_ofv} vs {t_ofv} \
         (rel {ofv_gap:e}); without the occasion effect: forecast gap {worst_none:e}, OFV {n_ofv}"
    );
    assert!(worst <= 1e-5, "{worst:e}");
    assert!(ofv_gap <= 1e-6, "{ofv_gap:e}");
    // The occasion effect moves the forecasts, so the agreement above is not vacuous.
    assert!(worst_none > 1e-2, "{worst_none:e}");
    assert!((n_ofv - t_ofv).abs() > 1.0, "{n_ofv} vs {t_ofv}");

    // `seqmap_predictive_variance` stacks κ with η: the kappa model's forecast variance —
    // the full `Ω_IOV` of an occasion no earlier sample reached, the κ posterior of one
    // they did — is the twin's, whose two occasion effects are ordinary ηs.
    let (_, kp_ofv, kp_tab) = load(&kappa_src, true, true);
    let (_, tp_ofv, tp_tab) = load(&twin_src, false, true);
    let terms = |t: &SeqMapResult| -> Vec<f64> {
        t.subjects.iter().flat_map(|s| s.ofv_term.clone()).collect()
    };
    let mut worst_term = 0.0_f64;
    for (k, t) in terms(&kp_tab).iter().zip(&terms(&tp_tab)) {
        assert!(k.is_finite() && t.is_finite(), "{k} {t}");
        worst_term = worst_term.max((k - t).abs() / t.abs().max(1.0));
    }
    let p_gap = (kp_ofv - tp_ofv).abs() / tp_ofv.abs();
    eprintln!(
        "predictive: kappa vs twin worst term gap {worst_term:e}, OFV {kp_ofv} vs {tp_ofv} \
         (rel {p_gap:e}); without the predictive term {k_ofv}"
    );
    assert!(worst_term <= 1e-5, "{worst_term:e}");
    assert!(p_gap <= 1e-6, "{p_gap:e}");
    // The predictive term changes the score, so the agreement is not the plain score's.
    assert!((kp_ofv - k_ofv).abs() > 1.0, "{kp_ofv} vs {k_ofv}");
}

/// The forecast's κ come from the truncated MAP fit **by occasion label** — checked at the
/// call site, on the one shape of subject where that differs from copying κ by position.
/// Occasion 7 is carried only by the dose at t = 24, between occasion-1 samples at 2 and
/// 28, so its κ governs the interval (2, 24] and the sample at 28 informs it. Truncated to
/// those two samples the groups are `[1, 7, 2]` (occasion 2 only as its t = 30 dose); the
/// full subject's are `[1, 2, 7]`. Forecasting the t = 32 sample, the interval (28, 30]
/// ending at the occasion-2 dose must run under occasion 2's κ̂ (0: no sample reaches it
/// yet), not under occasion 7's.
///
/// Reference: the same truncated MAP fit, mapped by label and predicted with `predict_iov`
/// here — the oracle shares the solver, so it pins the routing, not the solve. Measured
/// (macOS arm64): SEQMAP vs the label-mapped reference 0 (bit-identical: same solve, same
/// warm start); the positional mapping is 1.7e-2 relative away. Bounds 1e-9 and 1e-3.
#[test]
fn forecast_reads_each_kappa_by_occasion_label() {
    let src = include_str!("../../examples/warfarin_iov.ferx")
        .replace("method     = foce", "method = seqmap")
        .replace("kappa KAPPA_CL ~ 0.01", "kappa KAPPA_CL ~ 0.5");
    let parsed = crate::parser::model_parser::parse_full_model(&src).expect("parses");
    let (model, opts) = (parsed.model, FitOptions { verbose: false, ..parsed.fit_options });
    let params = model.default_params.clone();
    let subject = Subject {
        id: "LABEL".into(),
        doses: vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(24.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(30.0, 100.0, 1, 0.0, false, 0.0),
        ],
        dose_occasions: vec![1, 7, 2],
        obs_times: vec![2.0, 28.0, 32.0, 40.0],
        observations: vec![6.0, 1.5, 12.0, 8.0],
        obs_cmts: vec![1; 4],
        cens: vec![0; 4],
        occasions: vec![1, 1, 2, 2],
        ..Subject::default()
    };
    let occ = |s: &Subject| -> Vec<u32> { iov_occasion_groups(s).iter().map(|g| g.0).collect() };
    let fit = subject_with_obs(&subject, &[0, 1]);
    assert_eq!(occ(&subject), vec![1, 2, 7], "fixture: full-subject group order");
    assert_eq!(occ(&fit), vec![1, 7, 2], "fixture: truncation reorders the groups");

    let groups = seqmap_groups(&subject, &SeqMapGroup::Obs).unwrap();
    let mu_k = compute_mu_k(&model, &params.theta, opts.mu_referencing);
    let eval = seqmap_subject(&model, &subject, &groups, &params, &mu_k, &opts, &[]);

    // The group-2 (t = 28) fit's η̂ warm-starts the t = 32 one, as `seqmap_subject` does.
    let ebe_at = |keep: &[usize], init: &[f64]| {
        crate::estimation::inner_optimizer::find_ebe_for_stage(
            &model,
            &subject_with_obs(&subject, keep),
            &params,
            opts.inner_maxiter,
            opts.inner_tol,
            Some(init),
            Some(&mu_k),
            opts.inner_restarts,
            &opts,
        )
    };
    let first = ebe_at(&[0], &[0.0; 3]);
    let ebe = ebe_at(&[0, 1], first.eta.as_slice());
    let kap = |v: &DVector<f64>| v[0];
    let by_k: Vec<f64> = ebe.kappas.iter().map(kap).collect();
    assert!(by_k[1].abs() > 0.05, "fixture: occasion 7's κ̂ is informed, {by_k:?}");
    let predict = |kappas: Vec<Vec<f64>>| {
        crate::pk::predict_iov(&model, &subject, &params.theta, ebe.eta.as_slice(), &kappas)[2]
    };
    // Full order [1, 2, 7]: by label [κ1, κ2, κ7]; by position the fit's [κ1, κ7, κ2].
    let by_label = predict(vec![vec![by_k[0]], vec![by_k[2]], vec![by_k[1]]]);
    let by_position = predict(vec![vec![by_k[0]], vec![by_k[1]], vec![by_k[2]]]);
    let got = eval.forecast[2];
    let gap = (got - by_label).abs() / by_label.abs();
    let wrong = (by_position - by_label).abs() / by_label.abs();
    eprintln!("label-mapped forecast {by_label}, SEQMAP {got} (rel {gap:e}); positional {by_position} (rel {wrong:e})");
    assert!(gap <= 1e-9, "{gap:e}");
    assert!(wrong > 1e-3, "fixture no longer separates the mappings: {wrong:e}");
}
