use super::perturb_init;
use crate::estimation::parameterization::theta_packs_log;
use crate::types::{FitOptions, ModelParameters, OmegaMatrix, SigmaVector};
#[allow(unused_imports)]
use ferx_model::internal::*;

fn make_params(theta: Vec<f64>, theta_lower: Vec<f64>, theta_upper: Vec<f64>) -> ModelParameters {
    let n = theta.len();
    ModelParameters {
        theta,
        theta_names: (0..n).map(|i| format!("T{i}")).collect(),
        theta_lower,
        theta_upper,
        theta_fixed: vec![false; n],
        sigma: SigmaVector { values: vec![0.1], names: vec!["ERR".into()] },
        ..crate::types::test_helpers::bare_params(OmegaMatrix::from_diagonal(
            &[0.04],
            vec!["ETA_CL".into()],
        ))
    }
}

#[test]
fn test_perturb_start0_is_identity() {
    let p = make_params(vec![5.0, 50.0], vec![0.1, 1.0], vec![100.0, 500.0]);
    let perturbed = perturb_init(&p, 0, 0.5, 42);
    assert_eq!(perturbed.theta, p.theta);
}

#[test]
fn test_perturb_changes_theta() {
    let p = make_params(vec![5.0, 50.0], vec![0.1, 1.0], vec![100.0, 500.0]);
    let perturbed = perturb_init(&p, 1, 0.3, 42);
    // With sigma=0.3 and seed=43 (42+1), at least one theta should differ
    let changed = perturbed.theta.iter().zip(p.theta.iter()).any(|(a, b)| (a - b).abs() > 1e-10);
    assert!(changed, "start 1 should perturb theta");
}

#[test]
fn test_perturb_stays_in_bounds() {
    let p = make_params(vec![5.0, 50.0], vec![0.1, 1.0], vec![100.0, 500.0]);
    for k in 1..=10 {
        let perturbed = perturb_init(&p, k, 2.0, 42); // large sigma to stress-test bounds
        for (i, &t) in perturbed.theta.iter().enumerate() {
            assert!(
                t >= p.theta_lower[i],
                "start {k}: theta[{i}]={t} < lower={}",
                p.theta_lower[i]
            );
            assert!(
                t <= p.theta_upper[i],
                "start {k}: theta[{i}]={t} > upper={}",
                p.theta_upper[i]
            );
        }
    }
}

#[test]
fn test_perturb_identity_packed_theta() {
    // theta_lower < 0 → identity packing → additive perturbation
    let p = make_params(vec![0.5], vec![-5.0], vec![5.0]);
    assert!(!theta_packs_log(p.theta_lower[0]));
    let perturbed = perturb_init(&p, 1, 0.3, 99);
    assert!(perturbed.theta[0] >= -5.0 && perturbed.theta[0] <= 5.0);
}

/// #3768: a `FIX` theta keeps its bits in every start, whichever way it packs and wherever
/// it sits against its bounds, and the free thetas around it start where they do when
/// nothing is fixed: the fixed theta's random number is drawn and not used.
#[test]
fn perturb_init_holds_fixed_thetas_and_moves_the_free_ones_as_before() {
    // Log-packed: 0 free, 1 FIX, 4 FIX below its lower bound. Identity-packed: 2 FIX, 3 free.
    let mut p = make_params(
        vec![5.0, 0.9, -0.5, 0.25, 0.01],
        vec![0.1, 0.02, -5.0, -5.0, 0.1],
        vec![100.0, 20.0, 5.0, 5.0, 10.0],
    );
    let packs: Vec<bool> = p.theta_lower.iter().map(|&lo| theta_packs_log(lo)).collect();
    assert_eq!(packs, [true, true, false, false, true], "premise: both packings are covered");
    let all_free = p.clone();
    // Start 1 as the code before #3768 drew it, so existing fits without `FIX` keep theirs.
    assert_eq!(
        perturb_init(&all_free, 1, 0.3, 42).theta,
        [5.1430590763319355, 1.2547469052833737, -0.39975837412632914, 0.18809255243428114, 0.1]
    );
    p.theta_fixed = vec![false, true, true, false, true];
    for k in 1..=10 {
        let (held, free) = (perturb_init(&p, k, 0.3, 42), perturb_init(&all_free, k, 0.3, 42));
        for i in 0..p.theta.len() {
            assert_ne!(
                free.theta[i].to_bits(),
                p.theta[i].to_bits(),
                "premise: start {k} moves {i}"
            );
            let want = if p.theta_fixed[i] { p.theta[i] } else { free.theta[i] };
            assert_eq!(held.theta[i].to_bits(), want.to_bits(), "start {k}, theta {i}");
        }
    }
}

#[test]
fn test_n_starts_option_parsed() {
    let mut opts = FitOptions::default();
    assert_eq!(opts.n_starts, 1);
    opts.n_starts = 4;
    assert_eq!(opts.n_starts, 4);
}

#[test]
fn test_n_starts_and_seed_via_parser() {
    use crate::parser::model_parser::apply_fit_option;
    let mut opts = FitOptions::default();
    apply_fit_option(&mut opts, "n_starts", "4").expect("n_starts parses");
    assert_eq!(opts.n_starts, 4);
    apply_fit_option(&mut opts, "multi_start_seed", "123").expect("multi_start_seed parses");
    assert_eq!(opts.multi_start_seed, Some(123));
    apply_fit_option(&mut opts, "start_sigma", "0.5").expect("start_sigma parses");
    assert!((opts.start_sigma - 0.5).abs() < 1e-10);
}

#[test]
fn test_per_start_saem_seed_derivation() {
    use super::per_start_seed;
    let base: u64 = 12345;
    // Start 0 keeps the user's seed; later starts hash (base, k).
    assert_eq!(per_start_seed(base, 0), base);
    assert_eq!(per_start_seed(base, 3), crate::rng::stream_seed(base, &[3]));
    // All starts under one base get distinct seeds, including at u64::MAX.
    for b in [base, u64::MAX] {
        let seeds: std::collections::HashSet<u64> = (0..8).map(|k| per_start_seed(b, k)).collect();
        assert_eq!(seeds.len(), 8);
    }
    // #3021: start k under seed s must not replay start k - 1 under seed s + 1.
    for k in 2..8 {
        assert_ne!(per_start_seed(base, k), per_start_seed(base + 1, k - 1));
    }
}

/// Starts k > 0 get their own SAEM and Bayes streams when the chain runs that sampler
/// (#3021), keep the user's seed otherwise (so a result never reports a seed nothing
/// used), and always keep the IS seeds, so every start's IS-evaluated OFV is scored on
/// common draws.
#[test]
fn per_start_options_reseed_the_samplers_the_chain_runs_and_share_the_is_seeds() {
    use super::{per_start_options, per_start_seed};
    use crate::estimation::bayes::BAYES_DEFAULT_SEED;
    use crate::estimation::saem::SAEM_DEFAULT_SEED;
    use crate::types::EstimationMethod;
    let sampled = FitOptions {
        methods: vec![EstimationMethod::Saem, EstimationMethod::Bayes],
        saem_seed: Some(7),
        bayes_seed: None,
        imp_seed: Some(5),
        impmap_seed: None,
        global_search: true,
        checkpoint: true,
        ..FitOptions::default()
    };
    for k in 1..6 {
        let o = per_start_options(&sampled, k);
        // Set seed: hashed from it. Unset: hashed from the sampler's own default.
        assert_eq!(o.saem_seed, Some(per_start_seed(7, k)));
        assert_eq!(o.bayes_seed, Some(per_start_seed(BAYES_DEFAULT_SEED, k)));
        // Start k never replays start 0's stream.
        assert_ne!(o.saem_seed, Some(7));
        assert_ne!(o.bayes_seed, Some(BAYES_DEFAULT_SEED));
        // The IS seeds are the user's, unchanged.
        assert_eq!(o.imp_seed, Some(5));
        assert_eq!(o.impmap_seed, None);
        assert!(!o.global_search);
        assert!(!o.checkpoint);
    }
    let seeds: std::collections::HashSet<_> =
        (1..6).map(|k| per_start_options(&sampled, k).saem_seed).collect();
    assert_eq!(seeds.len(), 5, "every start gets its own SAEM seed");

    // `methods` empty: `method` is the chain. SAEM alone re-seeds SAEM from its default.
    let saem_only = FitOptions {
        method: EstimationMethod::Saem,
        methods: Vec::new(),
        saem_seed: None,
        bayes_seed: Some(3),
        ..FitOptions::default()
    };
    let o = per_start_options(&saem_only, 2);
    assert_eq!(o.saem_seed, Some(per_start_seed(SAEM_DEFAULT_SEED, 2)));
    assert_eq!(o.bayes_seed, Some(3), "no Bayes stage: the user's seed is kept");

    // A FOCEI chain runs neither sampler, so nothing is derived.
    let focei = FitOptions {
        method: EstimationMethod::FoceI,
        methods: Vec::new(),
        saem_seed: None,
        bayes_seed: None,
        ..FitOptions::default()
    };
    let o = per_start_options(&focei, 3);
    assert_eq!((o.saem_seed, o.bayes_seed), (None, None));
}

// ── #2867: the per-start records ───────────────────────────────────────────────────────

use super::{multistart_prefers, select_start};
use crate::diagnostics::{Diagnostic, EngineError};
use crate::types::test_helpers::empty_fit_result;
use crate::types::{
    classify_warning, FitResult, StartRecord, StartSpread, WarningCode, WarningSeverity,
};

/// A warning that reaches a result as a plain string and classifies `Critical`: nothing
/// types it at source, so only the classifier can put it into a status.
const ILL_CONDITIONED: &str = "condition number 3.2e9 exceeds 1e6";

fn start_fit(ofv: f64, converged: bool, theta: f64) -> FitResult {
    FitResult {
        ofv,
        converged,
        theta: vec![theta],
        n_iterations: 7,
        wall_time_secs: 0.25,
        ..empty_fit_result()
    }
}

/// The selection as `fit_unstamped` ran it before #2867, kept here as the oracle: the
/// winner's index under `multistart_prefers`, first start winning a tie.
fn old_selection(results: &[(usize, Result<FitResult, EngineError>)]) -> Option<usize> {
    let mut best: Option<(usize, f64, bool)> = None;
    for (k, res) in results {
        if let Ok(r) = res {
            let better = match best {
                None => true,
                Some((_, o, c)) => multistart_prefers(o, c, r.ofv, r.converged),
            };
            if better {
                best = Some((*k, r.ofv, r.converged));
            }
        }
    }
    best.map(|b| b.0)
}

fn mixed_results() -> Vec<(usize, Result<FitResult, EngineError>)> {
    vec![
        (
            0,
            Ok(FitResult {
                warnings: vec![ILL_CONDITIONED.to_string()],
                ..start_fit(12.0, true, 1.0)
            }),
        ),
        (1, Err(EngineError::uncoded("start refused"))),
        (2, Ok(start_fit(10.0, false, 2.0))),
        (3, Ok(start_fit(11.0, true, 3.0))),
        (4, Ok(start_fit(f64::NAN, true, 4.0))),
        (5, Ok(start_fit(11.0, true, 5.0))),
    ]
}

/// One row per start in start order, `selected` on exactly the winner, and the winner is
/// the start the pre-#2867 loop picked: converged start 3 at 11.0, ahead of the lower but
/// not-converged start 2 and of start 5, which ties it and comes later.
#[test]
fn select_start_records_every_start_and_picks_what_the_ranking_picks() {
    let expected = old_selection(&mixed_results());
    assert_eq!(expected, Some(3), "premise: the ranking picks start 3");
    let (best, failed, starts) = select_start(mixed_results(), |r| r.ofv, false);
    let (k, winner) = best.expect("a start ran");
    assert_eq!(Some(k), expected);
    assert_eq!(winner.theta, vec![3.0]);
    assert_eq!(failed, vec!["start 1: start refused".to_string()]);

    assert_eq!(starts.iter().map(|s| s.start).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4, 5]);
    let selected: Vec<usize> = starts.iter().filter(|s| s.selected).map(|s| s.start).collect();
    assert_eq!(selected, vec![3]);
    assert_eq!(starts[3].ofv, Some(winner.ofv));
    assert_eq!(starts[3].theta, winner.theta);
    assert_eq!(starts[3].status.as_deref(), Some("converged"));
    assert!(starts[3].status_reasons.is_empty());
    assert_eq!((starts[3].n_iterations, starts[3].wall_time_secs), (7, 0.25));
    assert_eq!(starts[2].status.as_deref(), Some("not_converged"));
    assert!(!starts[2].converged);
    // Start 0's critical warning is a plain string on its result, with nothing in
    // `warnings_structured` yet. Its row's status must count it all the same: it is what the
    // fit's own status would say had this start been returned.
    let critical = classify_warning(ILL_CONDITIONED);
    assert_eq!(
        (&critical.severity, &critical.category),
        (&WarningSeverity::Critical, &WarningCode::ConditionNumber),
        "premise: the fixture's warning is critical"
    );
    assert_eq!(starts[0].status.as_deref(), Some("converged_with_issues"));
    assert_eq!(starts[0].status_reasons, vec!["condition_number"]);
    // No penalty: no second column.
    assert!(starts.iter().all(|s| s.objective.is_none()));
    // A NaN OFV is recorded as absent, on a start that still ran.
    assert_eq!((starts[4].ofv, starts[4].converged), (None, true));
    assert!(starts[4].error.is_none());
}

/// A failed start keeps its message and its diagnostic code, and nothing a result would
/// carry. The code column is what #2073 reads.
#[test]
fn a_failed_start_keeps_its_message_and_code() {
    let coded = EngineError::from_diagnostic(Diagnostic::error("E_AGQ_NODES_ZERO", "no nodes"));
    assert_eq!(coded.code(), Some("E_AGQ_NODES_ZERO"), "premise");
    let text = coded.to_string();
    let (best, _, starts) =
        select_start(vec![(0, Err(coded)), (1, Ok(start_fit(5.0, true, 1.0)))], |r| r.ofv, false);
    assert_eq!(best.map(|b| b.0), Some(1));
    assert_eq!(
        starts[0],
        StartRecord {
            start: 0,
            ofv: None,
            penalized: false,
            objective: None,
            converged: false,
            status: None,
            status_reasons: Vec::new(),
            n_iterations: 0,
            wall_time_secs: 0.0,
            theta: Vec::new(),
            selected: false,
            error: Some(text),
            error_code: Some("E_AGQ_NODES_ZERO".into()),
        }
    );
    assert!(starts[1].selected);
    // An uncoded failure has the message and no code; with no start that ran, none is
    // selected.
    let (best, _, starts) =
        select_start(vec![(0, Err(EngineError::uncoded("boom")))], |r| r.ofv, false);
    assert!(best.is_none());
    assert_eq!(starts[0].error.as_deref(), Some("boom"));
    assert_eq!(starts[0].error_code, None);
    assert!(!starts[0].selected);
}

/// Under a penalty the ranked value is recorded beside the OFV, and the winner is the
/// lowest *ranked* start: start 0 has the higher OFV and the lower penalized objective.
#[test]
fn select_start_records_the_ranked_objective_under_a_penalty() {
    let results =
        || vec![(0, Ok(start_fit(-100.0, true, 0.5))), (1, Ok(start_fit(-105.0, true, 4.0)))];
    // penalty = theta², so start 1 pays 16 for its 5 OFV.
    let rank = |r: &FitResult| r.ofv + r.theta[0] * r.theta[0];
    let (best, _, starts) = select_start(results(), rank, true);
    assert_eq!(best.map(|b| b.0), Some(0));
    assert_eq!(starts[0].objective, Some(-99.75));
    assert_eq!(starts[1].objective, Some(-89.0));
    assert_eq!((starts[0].ofv, starts[1].ofv), (Some(-100.0), Some(-105.0)));
    assert!(starts.iter().all(|s| s.penalized));
    // The same ranking without the flag picks the same start and writes no column.
    let (best, _, starts) = select_start(results(), rank, false);
    assert_eq!(best.map(|b| b.0), Some(0));
    assert!(starts.iter().all(|s| !s.penalized && s.objective.is_none()));

    // No start has a finite penalized value. The rows still say they were ranked on one, so
    // the summary does not fall back to their OFVs, where the returned start 0 would be
    // printed as "best" over start 1, 5 OFV lower.
    let (best, _, starts) = select_start(results(), |_| f64::NAN, true);
    assert_eq!(best.map(|b| b.0), Some(0));
    assert!(starts.iter().all(|s| s.penalized && s.objective.is_none()));
    assert_eq!(
        StartSpread::of(&starts).line(),
        "Multi-start: 2 starts, 2 converged; no penalized objective to compare (start 0 returned)"
    );

    // A start whose ranked value is not finite (here a NaN θ makes the penalty NaN) keeps
    // its OFV and records no objective. The summary then leaves it out, as the ranking did:
    // it is not compared on its unpenalized −90 against the others' penalized values, where
    // it would read as a converged start 9.75 above the best.
    let mut with_nan = results();
    with_nan.push((2, Ok(start_fit(-90.0, true, f64::NAN))));
    let (best, _, starts) = select_start(with_nan, rank, true);
    assert_eq!(best.map(|b| b.0), Some(0));
    assert_eq!((starts[2].ofv, starts[2].objective), (Some(-90.0), None));
    let spread = StartSpread::of(&starts);
    assert_eq!((spread.n_compared, spread.n_unusable), (2, 1));
    assert_eq!(
        spread.line(),
        "Multi-start: 3 starts, 3 converged; best penalized objective -99.7500 (start 0); \
         1 of 2 converged starts within 1.0 of best; 1 converged above it: start 1 (+10.75); \
         1 without a usable penalized objective"
    );
}

/// The fit YAML's `multi_start:` block: the summary numbers and one row per start. Absent
/// for a fit with no rows, so a single-start YAML is unchanged.
#[test]
fn multi_start_yaml_block_lists_the_summary_and_every_start() {
    use crate::io::output::multi_start_yaml;
    assert_eq!(multi_start_yaml(&empty_fit_result()).unwrap(), "");

    let (best, _, starts) = select_start(mixed_results(), |r| r.ofv, false);
    let mut fit = best.unwrap().1;
    fit.n_starts = 6;
    fit.multi_start_seed = Some(42);
    fit.starts = starts;
    let ran = "n_iterations: 7, wall_time_secs: 0.250000";
    let want = [
        "".to_string(),
        "multi_start:".into(),
        "  n_starts: 6".into(),
        "  seed: 42".into(),
        "  selected_start: 3".into(),
        "  n_converged: 4".into(),
        "  n_not_converged: 1".into(),
        "  n_failed: 1".into(),
        "  compared: ofv".into(),
        "  best: 11.000000".into(),
        "  agree_within: 1.0".into(),
        "  n_compared: 3".into(),
        "  n_within: 3".into(),
        "  range: 1.000000".into(),
        "  starts:".into(),
        format!("    - {{start: 0, ofv: 12.000000, converged: true, status: converged_with_issues, status_reasons: [\"condition_number\"], {ran}, selected: false, theta: [1.000000]}}"),
        "    - {start: 1, ofv: null, converged: false, status: failed, n_iterations: 0, wall_time_secs: 0.000000, selected: false, theta: [], error: \"start refused\"}".into(),
        format!("    - {{start: 2, ofv: 10.000000, converged: false, status: not_converged, {ran}, selected: false, theta: [2.000000]}}"),
        format!("    - {{start: 3, ofv: 11.000000, converged: true, status: converged, {ran}, selected: true, theta: [3.000000]}}"),
        format!("    - {{start: 4, ofv: null, converged: true, status: converged, {ran}, selected: false, theta: [4.000000]}}"),
        format!("    - {{start: 5, ofv: 11.000000, converged: true, status: converged, {ran}, selected: false, theta: [5.000000]}}"),
        "".into(),
    ]
    .join("\n");
    assert_eq!(multi_start_yaml(&fit).unwrap(), want);

    // Without a seed the key is not written.
    fit.multi_start_seed = None;
    assert!(!multi_start_yaml(&fit).unwrap().contains("seed:"));

    // A non-finite θ is written as `null`: a bare `NaN` is a string to a YAML 1.1 reader.
    fit.starts[5].theta = vec![f64::NAN, f64::INFINITY, 5.0];
    let yaml = multi_start_yaml(&fit).unwrap();
    assert!(yaml.contains("theta: [null, null, 5.000000]}"), "{yaml}");

    // Under a penalty the block says what it compared and each penalized row carries the
    // objective, `null` when it has no finite one; a coded failure carries its code.
    fit.starts[3].penalized = true;
    fit.starts[3].objective = Some(13.5);
    fit.starts[0].penalized = true;
    fit.starts[1].error_code = Some("E_X".into());
    let yaml = multi_start_yaml(&fit).unwrap();
    assert!(yaml.contains("{start: 0, ofv: 12.000000, objective: null, converged: true"), "{yaml}");
    assert!(yaml.contains("{start: 2, ofv: 10.000000, converged: false"), "{yaml}");
    assert!(yaml.contains("  compared: penalized_objective\n"), "{yaml}");
    assert!(yaml.contains("  best: 13.500000\n"), "{yaml}");
    assert!(
        yaml.contains("{start: 3, ofv: 11.000000, objective: 13.500000, converged: true"),
        "{yaml}"
    );
    assert!(yaml.contains("error: \"start refused\", error_code: \"E_X\"}"), "{yaml}");
}
