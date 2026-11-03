use std::collections::HashMap;

use nalgebra::DVector;

use super::*;
use crate::types::{DoseEvent, EstimationMethod, Optimizer};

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
    let opts = FitOptions {
        verbose: false,
        ..parsed.fit_options
    };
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
    let opts = FitOptions {
        verbose: false,
        ..parsed.fit_options
    };
    (parsed.model, opts)
}

fn eval_subject(
    model: &CompiledModel,
    subject: &Subject,
    rule: &SeqMapGroup,
    params: &ModelParameters,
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
        reset_covariates: _,
        cens,
        occasions,
        obs_l2,
        obs_rgroup,
        dose_occasions: _,
        reset_occasions: _,
        pk_only_occasions: _,
        fremtype,
        obs_records: _,
        endpoint_covariates: _,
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

    let on = FitOptions {
        seqmap_censor_covariates: true,
        ..opts.clone()
    };
    let off = FitOptions {
        seqmap_censor_covariates: false,
        ..opts
    };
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
/// the OFV is `Σ ln V + (y − f)²/V` at `η = 0`, with `V = (σ·f)²` for warfarin's
/// proportional error, computed here from the closed form.
#[test]
fn a_single_group_scores_the_population_prediction() {
    let (model, pop, opts) = warfarin(3);
    let params = model.default_params.clone();
    let sd = params.sigma.values[0];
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
                let v = (sd * f) * (sd * f);
                v.ln() + (y - f) * (y - f) / v
            })
            .sum();
        assert!(e.ofv.is_finite());
        assert!(
            (e.ofv - want).abs() <= 1e-10 * want.abs().max(1.0),
            "subject {}: {} vs {want}",
            s.id,
            e.ofv
        );
        assert_eq!(e.etas, vec![DVector::zeros(3)]);
    }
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
    crate::io::output::write_seqmap_csv(&table, &model.eta_names, path.to_str().unwrap()).unwrap();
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
    assert!(
        (sum - ofv).abs() <= 1e-6 * rows.len() as f64,
        "{sum} vs {ofv}"
    );
}

/// `maxiter = 0` evaluates at the initial estimates: the reported OFV is the cold
/// evaluation there, and nothing moves.
#[test]
fn maxiter_zero_reports_the_objective_at_the_initial_estimates() {
    let (model, pop, opts) = warfarin(3);
    let opts = FitOptions {
        outer_maxiter: 0,
        ..opts
    };
    let params = model.default_params.clone();
    let r = run_seqmap(&model, &pop, &params, &opts);
    // The reported parameters went through the packed space (Ω's Cholesky round trip is
    // not bit-exact), so the OFV is bit-identical to a cold evaluation at *them*, and
    // within rounding of one at the declared estimates.
    let (at_reported, _) = evaluate_cold(&model, &pop, &r.params, &opts).unwrap();
    assert_eq!(r.ofv.to_bits(), at_reported.to_bits());
    let (at_init, _) = evaluate_cold(&model, &pop, &params, &opts).unwrap();
    assert!(
        (r.ofv - at_init).abs() <= 1e-9 * at_init.abs(),
        "{} vs {at_init}",
        r.ofv
    );
    for (a, b) in r.params.theta.iter().zip(&params.theta) {
        assert!((a - b).abs() <= 1e-12 * b.abs(), "θ moved: {a} vs {b}");
    }
    assert!(r.covariance_matrix.is_none());
    assert!(r.warnings.iter().any(|w| w.contains("no covariance step")));
    assert_eq!(
        r.eta_hats.len(),
        pop.subjects.len(),
        "posthoc EBEs reported"
    );
}

// ── scope and options ────────────────────────────────────────────────────────────

#[test]
fn scope_refusals_name_the_feature_and_only_apply_to_a_seqmap_chain() {
    let (model, _, opts) = warfarin(1);
    assert!(unsupported_model_reasons(&model, &opts).is_empty());

    let bad = FitOptions {
        optimizer: Optimizer::NloptLbfgs,
        nn_l2_lambda: 0.1,
        ..opts.clone()
    };
    let reasons = unsupported_model_reasons(&model, &bad);
    assert_eq!(reasons.len(), 2, "{reasons:?}");
    assert!(reasons[0].contains("nn_l2 / nn_smooth"), "{reasons:?}");
    assert!(
        reasons[1].contains("optimizer = auto or bobyqa"),
        "{reasons:?}"
    );
    assert!(reasons
        .iter()
        .all(|r| r.starts_with("method = seqmap does not support")));

    let focei = FitOptions {
        method: EstimationMethod::FoceI,
        ..bad
    };
    assert!(unsupported_model_reasons(&model, &focei).is_empty());

    let (iov, _, iov_opts) =
        crate::estimation::inner_optimizer::test_helpers::warfarin_iov_fixture();
    let reasons = unsupported_model_reasons(
        &iov,
        &FitOptions {
            method: EstimationMethod::SeqMap,
            ..iov_opts
        },
    );
    assert!(
        reasons
            .iter()
            .any(|r| r.contains("inter-occasion variability")),
        "{reasons:?}"
    );
}

#[test]
fn parser_reads_the_method_and_both_options() {
    use crate::parser::model_parser::parse_method_token;
    assert_eq!(parse_method_token("SeqMap"), Ok(EstimationMethod::SeqMap));
    let with = |extra: &str| {
        let src = WT_MODEL.replace("method = seqmap", &format!("method = seqmap\n  {extra}"));
        crate::parser::model_parser::parse_full_model(&src)
            .expect("parses")
            .fit_options
    };
    assert_eq!(with("").seqmap_group, SeqMapGroup::Obs);
    assert!(!with("").seqmap_censor_covariates);
    assert_eq!(with("seqmap_group = DOSE").seqmap_group, SeqMapGroup::Dose);
    assert_eq!(with("seqmap_group = obs").seqmap_group, SeqMapGroup::Obs);
    let col = crate::parser::model_parser::parse_full_model(&WT_MODEL.replace(
        "method = seqmap",
        "method = seqmap\n  seqmap_group = TDMGRP",
    ))
    .unwrap();
    assert_eq!(
        col.fit_options.seqmap_group,
        SeqMapGroup::Column("TDMGRP".into())
    );
    assert!(
        col.model
            .referenced_covariates
            .iter()
            .any(|c| c == "TDMGRP"),
        "the grouping column is read from the data"
    );
    assert!(with("seqmap_censor_covariates = true").seqmap_censor_covariates);
}

// ── flat-ω probe ─────────────────────────────────────────────────────────────────

/// An `η` nothing reads leaves the forecasts unchanged when its `ω` moves, and is
/// named; an `η` on clearance is not. Both sides in one test, so a probe that never or
/// always fires reddens it.
#[test]
fn flat_omega_probe_names_only_an_unconstraining_eta() {
    let src = WT_MODEL
        .replace(
            "  omega ETA_V  ~ 0.04\n",
            "  omega ETA_V  ~ 0.04\n  omega ETA_X  ~ 0.2\n",
        )
        .replace("  KA = TVKA\n", "  KA = TVKA\n  UNUSED = exp(ETA_X)\n");
    let parsed = crate::parser::model_parser::parse_full_model(&src).expect("parses");
    let model = parsed.model;
    let opts = FitOptions {
        verbose: false,
        ..parsed.fit_options
    };
    let mut s = two_dose_subject();
    s.dose_covariates = vec![wt(70.0); 2];
    s.obs_covariates = vec![wt(70.0); 5];
    let (_, mut pop, _) = warfarin(1);
    pop.subjects = vec![
        s.clone(),
        Subject {
            id: "T".into(),
            ..s
        },
    ];
    let params = model.default_params.clone();
    let groups = population_groups(&pop, &opts).unwrap();
    let x = pack_params(&params);
    let fixed = vec![false; x.len()];
    let (ofv, _) = evaluate_cold(&model, &pop, &params, &opts).unwrap();
    let w = flat_omega_warnings(&model, &pop, &groups, &params, &x, &fixed, ofv, &opts);
    let eta_x = coordinate_names(&params)
        .into_iter()
        .find(|n| n.contains("ETA_X"))
        .expect("ETA_X coordinate");
    assert_eq!(w, vec![flat_omega_message(&eta_x)]);
}
