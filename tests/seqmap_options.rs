//! `fit()`-level plumbing of the SEQMAP options, on the proseval anchor model
//! (`nonmem_anchor/seqmap_vanco_thomson.ferx`): every fit stops after at most two outer
//! iterations, so these are plumbing tests, not convergence ones (Tier 2).

const MODEL: &str = "nonmem_anchor/seqmap_vanco_thomson.ferx";
const DATA: &str = "nonmem_anchor/seqmap_vanco_thomson.csv";

fn fit_with(options: &str) -> ferx_core::FitResult {
    let src = std::fs::read_to_string(MODEL)
        .expect("model present")
        .replace("  method  = seqmap\n  maxiter = 0\n", options);
    assert!(src.contains(options), "the fit options were replaced");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.ferx");
    std::fs::write(&path, src).unwrap();
    let data = std::fs::canonicalize(DATA).unwrap();
    ferx_core::run_model_with_data(path.to_str().unwrap(), Some(data.to_str().unwrap()))
        .expect("fit runs")
        .0
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn chain(estimate: &str) -> ferx_core::FitResult {
    fit_with(&format!(
        "  method  = [focei, seqmap]\n  maxiter = 2\n  covariance = false\n  \
         seqmap_variance = transform\n  seqmap_estimate = {estimate}\n"
    ))
}

/// `method = [focei, seqmap]` with `seqmap_estimate`: FOCEI estimates every parameter, then
/// SEQMAP re-estimates only the named groups, every other one held at FOCEI's estimate.
///
/// The check is against the chain's own first stage run alone: each held group of the
/// chained fit must be bit-identical to a standalone FOCEI fit with the same options (the
/// SEQMAP stage never moves it), while the named group differs (the SEQMAP stage did run,
/// and estimated it). A chain that dropped the option, or re-started SEQMAP from the model's
/// initial estimates instead of FOCEI's, fails a held-group comparison.
#[test]
fn chained_seqmap_holds_the_unnamed_groups_at_focei() {
    let focei = fit_with("  method  = focei\n  maxiter = 2\n  covariance = false\n");
    let omega = |r: &ferx_core::FitResult| bits(r.omega.as_slice());

    let variances = chain("omega, sigma");
    assert_eq!(bits(&variances.theta), bits(&focei.theta), "θ is FOCEI's");
    assert!(
        omega(&variances) != omega(&focei) || bits(&variances.sigma) != bits(&focei.sigma),
        "the SEQMAP stage estimated Ω and σ"
    );

    let omega_only = chain("omega");
    assert_eq!(bits(&omega_only.theta), bits(&focei.theta), "θ is FOCEI's");
    assert_eq!(bits(&omega_only.sigma), bits(&focei.sigma), "σ is FOCEI's");
    assert_ne!(omega(&omega_only), omega(&focei), "Ω was re-estimated");
    let table = omega_only.seqmap.as_ref().expect("the SEQMAP stage reports its table");
    assert!(!table.estimate.theta && table.estimate.omega && !table.estimate.sigma);
}

/// The likelihood half of a hybrid SEQMAP objective (`seqmap_likelihood_weight`) is the
/// FOCEI `−2 ln L` that `fit()` itself reports.
///
/// At `w = 1` the hybrid objective is that likelihood alone, so a `maxiter = 0` SEQMAP fit
/// and a `maxiter = 0` FOCEI fit of the same model at the same estimates must report the
/// same OFV — a check against the FOCEI path's own objective, not against the helper the
/// hybrid calls. A missing factor of 2, the FOCE (no-interaction) marginal, or the score
/// leaking into the `w = 1` total all move the OFV by far more than the bound.
///
/// Measured (macOS arm64): the two OFVs are bit-identical (176.77737281391336) — both
/// solve the EBEs cold from `η = 0` under the same inner-loop policy and score them with
/// the same marginal. The bound allows rounding (1e-12 relative) in case a future change
/// reorders a sum; a wrong factor, marginal or weight moves it by whole units.
#[test]
fn hybrid_at_weight_one_is_the_focei_objective() {
    let focei = fit_with("  method  = focei\n  maxiter = 0\n  covariance = false\n");
    let hybrid = fit_with("  method  = seqmap\n  maxiter = 0\n  seqmap_likelihood_weight = 1\n");
    let half = fit_with("  method  = seqmap\n  maxiter = 0\n  seqmap_likelihood_weight = 0.5\n");

    let table = hybrid.seqmap.as_ref().expect("a seqmap fit carries its table");
    let neg2ll = table.neg2ll.expect("a weighted fit reports its likelihood");
    assert!(focei.ofv.is_finite() && hybrid.ofv.is_finite());
    assert_eq!(hybrid.ofv.to_bits(), neg2ll.to_bits(), "w = 1 is the likelihood alone");
    let gap = (hybrid.ofv - focei.ofv).abs();
    eprintln!("FOCEI {} vs hybrid w=1 {}: gap {gap:e}", focei.ofv, hybrid.ofv);
    assert!(gap <= 1e-12 * focei.ofv.abs().max(1.0), "gap {gap}");

    // The score differs from the likelihood here, so w = 0.5 is not either one alone.
    let t = half.seqmap.as_ref().unwrap();
    assert!((t.score - neg2ll).abs() > 1.0, "{} vs {neg2ll}", t.score);
    assert_eq!(half.ofv.to_bits(), (0.5 * t.score + 0.5 * t.neg2ll.unwrap()).to_bits());
    let sum: f64 = t.subjects.iter().flat_map(|s| &s.ofv_term).sum();
    assert!((sum - t.score).abs() <= 1e-9 * t.score.abs());
}

/// A trailing AGQ readout owns the published objective: under `method = [seqmap, laplace]` +
/// `agq_eval_only` the OFV is the adaptive-quadrature −2 log L, a likelihood, so AIC and BIC
/// exist; a SEQMAP stage that owns its OFV has none. `FitResult::method` stays SeqMap (the last
/// *estimating* stage), so a gate keyed on it alone reads both chains as "forecast score". An
/// `imp_eval_only` stage keeps SEQMAP's score in `ofv` (its −2 log L goes to
/// `importance_sampling`), so that chain still has none.
#[test]
fn an_agq_readout_after_seqmap_restores_the_information_criteria() {
    let seqmap = fit_with("  method  = seqmap\n  maxiter = 0\n  covariance = false\n");
    assert!(seqmap.aic.is_none() && seqmap.bic.is_none());

    let imp = fit_with(
        "  method  = [seqmap, imp]\n  maxiter = 0\n  covariance = false\n  \
         imp_eval_only = true\n  imp_samples = 200\n  imp_seed = 7\n",
    );
    assert_eq!(imp.ofv.to_bits(), seqmap.ofv.to_bits(), "the OFV is still SEQMAP's score");
    assert!(imp.aic.is_none() && imp.bic.is_none());

    let agq = fit_with(
        "  method  = [seqmap, laplace]\n  maxiter = 0\n  covariance = false\n  \
         agq_eval_only = true\n  n_agq = 3\n",
    );
    assert_eq!(agq.method, ferx_core::EstimationMethod::SeqMap);
    let (aic, bic) = (agq.aic.expect("the AGQ −2 log L has an AIC"), agq.bic.expect("and a BIC"));
    assert!(aic.is_finite() && bic.is_finite());
    assert_ne!(agq.ofv.to_bits(), seqmap.ofv.to_bits(), "the OFV is the AGQ marginal");
    let two_k = aic - agq.ofv_data;
    assert!(two_k >= 2.0 && (two_k - two_k.round()).abs() < 1e-9, "AIC = OFV + 2k, got {two_k}");
}
