//! Extracted verbatim from `api/mod.rs` (production peel). See the module-
//! doc / Key Modules table for the split rationale.
use super::*;
use crate::cold_sort::ColdSort;
use crate::estimation::parameterization::theta_se_from_packed;
use crate::estimation::parameterization::{
    chol_lt_idx, omega_cholesky_jacobian, omega_packed_len, rho_chain, rho_packed_start,
    PackedCoordKind,
};
use crate::stats::likelihood::{
    build_frem_r_override, compute_cwres_cov, foce_subject_nll_cov, foce_subject_nll_iov_cov,
    foce_subject_nll_iov_linearized, iov_linearization, population_variance_preds_iov,
};
use crate::stats::residual_error::compute_iwres_with_correlations;
#[allow(unused_imports)]
use ferx_model::internal::*;
use ferx_model::math::PortableMath;
use nalgebra::{DMatrix, DVector};

pub(crate) use crate::types::is_last_estimating_stage;

pub(crate) use crate::estimation::parameterization::step_held;

/// Rebuild `warnings_structured` from the current `warnings` vec.
///
/// Called after all late-injected warnings (LTBS splice, multi-start metadata)
/// have been appended so the structured field is always in sync with the flat list.
///
/// Each message is classified into a typed [`crate::types::WarningCode`] +
/// severity and — for the numeric diagnostics whose values are already stored
/// as typed fields on the `FitResult` — enriched with a machine-readable
/// `details` payload sourced from those fields (issue #781, increment 1). The
/// numbers thus come from typed state, not from re-parsing the message prose;
/// converting the remaining ~80 string push-sites to full at-source emission is
/// a later increment.
pub(crate) fn rebuild_warnings_structured(result: &mut FitResult) {
    // Entries emitted typed at source (`native_warnings`, already carrying a
    // `details` payload) are keyed by message and take precedence; every other
    // message is string-classified and then field-enriched. Keying by message
    // keeps this idempotent — a second rebuild re-captures the native entries.
    // Key by the *original* warning string: `classify_warning` strips a
    // `[METHOD]` chain prefix into `source_method`, so a native entry produced
    // in a multi-stage chain must reconstruct that prefix to match the raw
    // `warnings` entry (an unprefixed entry keys by its message unchanged).
    let native: std::collections::HashMap<String, crate::types::WarningEntry> =
        std::mem::take(&mut result.warnings_structured)
            .into_iter()
            .map(|e| {
                let key = match &e.source_method {
                    Some(m) => format!("[{m}] {}", e.message),
                    None => e.message.clone(),
                };
                (key, e)
            })
            .collect();
    let stats = DiagStats {
        dw_statistic: result.dw_statistic,
        iwres_lag1_r: result.iwres_lag1_r,
        shrinkage_eps: result.shrinkage_eps,
        cov_condition_number: result.cov_condition_number,
        cov_eigenvalues: result.cov_eigenvalues.as_deref(),
        covariance_method: result.covariance_method,
        shrinkage_eta: &result.shrinkage_eta,
        eta_names: &result.eta_names,
    };
    let entries: Vec<crate::types::WarningEntry> = result
        .warnings
        .iter()
        .map(|w| {
            if let Some(entry) = native.get(w) {
                entry.clone()
            } else {
                let mut e = crate::types::classify_warning(w);
                e.details = diagnostic_details(&e.category, &stats);
                e
            }
        })
        .collect();
    result.warnings_structured = entries;
}

/// Typed inputs for [`diagnostic_details`], sourced from `FitResult`'s fields.
/// `Default` gives finite-zero scalars, `None` options, and empty slices, so a
/// test can set only the fields a case needs via struct-update syntax.
#[derive(Default)]
pub(crate) struct DiagStats<'a> {
    pub(crate) dw_statistic: f64,
    pub(crate) iwres_lag1_r: f64,
    pub(crate) shrinkage_eps: f64,
    pub(crate) cov_condition_number: Option<f64>,
    pub(crate) cov_eigenvalues: Option<&'a [f64]>,
    /// Which estimator produced the two above (#1382). `None` when no covariance
    /// matrix was produced, in which case neither statistic exists either.
    pub(crate) covariance_method: Option<crate::types::CovarianceMethod>,
    pub(crate) shrinkage_eta: &'a [f64],
    pub(crate) eta_names: &'a [String],
}

/// Machine-readable `details` payload for the numeric diagnostic warning codes,
/// sourced from the typed `FitResult` fields rather than parsed from the message
/// text. A non-finite (`NaN`/`±Inf`) statistic is never emitted as a JSON `null`
/// (`serde_json` maps non-finite floats to `null`) — instead:
///
/// - the single/paired-stat codes (`DwAutocorrelation`, `EpsShrinkage`,
///   `ConditionNumber`) return `None` (whole `details` key omitted) when a
///   required statistic is missing or non-finite;
/// - the covariance codes (`CovarianceFailed`, `CovarianceRegularized`) build a
///   partial object, **skipping** individual non-finite/absent fields and
///   emitting whatever is available; they return `None` only when nothing is.
///
/// `cov_condition_number` in particular is documented as `+Inf` for a
/// near-singular parameter space, so it is dropped from the payload there.
pub(crate) fn diagnostic_details(
    code: &crate::types::WarningCode, s: &DiagStats,
) -> Option<serde_json::Value> {
    use crate::types::WarningCode;
    match code {
        WarningCode::DwAutocorrelation
            if s.dw_statistic.is_finite() && s.iwres_lag1_r.is_finite() =>
        {
            Some(serde_json::json!({
                "durbin_watson": s.dw_statistic,
                "iwres_lag1_autocorr": s.iwres_lag1_r,
            }))
        }
        WarningCode::EpsShrinkage if s.shrinkage_eps.is_finite() => Some(serde_json::json!({
            "eps_shrinkage": s.shrinkage_eps,
            "eps_shrinkage_pct": 100.0 * s.shrinkage_eps,
        })),
        WarningCode::EtaShrinkage => {
            // The high-shrinkage ETAs behind the message, with each shrinkage
            // as a percent — sourced from the typed `shrinkage_eta` field.
            let high: Vec<serde_json::Value> = high_shrinkage_eta_indices(s.shrinkage_eta)
                .into_iter()
                .map(|i| {
                    serde_json::json!({
                        "eta": eta_label(s.eta_names, i),
                        "shrinkage_pct": 100.0 * s.shrinkage_eta[i],
                    })
                })
                .collect();
            if high.is_empty() {
                None
            } else {
                Some(serde_json::json!({
                    "threshold_pct": 100.0 * ETA_SHRINKAGE_WARN_THRESHOLD,
                    "high_shrinkage_etas": high,
                }))
            }
        }
        // #1382: the condition number goes out with the estimator that produced
        // it. `docs/warnings.qmd` listed this payload as `condition_number` alone,
        // which is not enough to act on — 1.42e8 under `rsr` and 3.68e5 under `s`
        // are the same fit, and only one of them is comparable to a NONMEM run.
        // The key is omitted, not `null`, when there is no matrix to label.
        WarningCode::ConditionNumber => match s.cov_condition_number {
            Some(c) if c.is_finite() => {
                let mut obj = serde_json::Map::new();
                obj.insert("condition_number".to_string(), serde_json::json!(c));
                insert_covariance_method(&mut obj, s.covariance_method);
                Some(serde_json::Value::Object(obj))
            }
            _ => None,
        },
        WarningCode::CovarianceFailed | WarningCode::CovarianceRegularized => {
            covariance_details(s.cov_condition_number, s.cov_eigenvalues, s.covariance_method)
        }
        _ => None,
    }
}

/// Add the `covariance_method` token to a `details` object when there is one
/// (#1382). Absent — not `null` — when no covariance matrix was produced, which
/// is the `CovarianceFailed` case: naming an estimator for a matrix that does not
/// exist would invite a reader to compare a number that was never computed.
fn insert_covariance_method(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    covariance_method: Option<crate::types::CovarianceMethod>,
) {
    if let Some(m) = covariance_method {
        obj.insert("covariance_method".to_string(), serde_json::json!(m.label()));
    }
}

/// `details` for the covariance-step warning codes: the estimator that produced
/// the matrix (#1382), the condition number and, when the covariance matrix was
/// produced (so eigenvalues exist — typically the regularized case, not a hard
/// failure), the smallest eigenvalue and the count of negative ones (which
/// diagnose a non-PD Hessian). Non-finite values are skipped; returns `None` if
/// nothing usable is available.
fn covariance_details(
    cov_condition_number: Option<f64>, cov_eigenvalues: Option<&[f64]>,
    covariance_method: Option<crate::types::CovarianceMethod>,
) -> Option<serde_json::Value> {
    let mut obj = serde_json::Map::new();
    insert_covariance_method(&mut obj, covariance_method);
    if let Some(c) = cov_condition_number {
        if c.is_finite() {
            obj.insert("condition_number".to_string(), serde_json::json!(c));
        }
    }
    if let Some(eigs) = cov_eigenvalues {
        let finite: Vec<f64> = eigs.iter().copied().filter(|v| v.is_finite()).collect();
        if !finite.is_empty() {
            let min = finite.iter().copied().fold(f64::INFINITY, f64::min);
            let n_neg = finite.iter().filter(|&&v| v < 0.0).count();
            obj.insert("min_eigenvalue".to_string(), serde_json::json!(min));
            obj.insert("n_negative_eigenvalues".to_string(), serde_json::json!(n_neg));
        }
    }
    if obj.is_empty() {
        None
    } else {
        Some(serde_json::Value::Object(obj))
    }
}

/// Probe whether NLopt CRS2-LM (used for global_search) is available.
pub(crate) fn probe_nlopt_algorithms() -> Vec<String> {
    fn dummy_obj(_x: &[f64], _grad: Option<&mut [f64]>, _data: &mut ()) -> f64 {
        0.0
    }
    let available = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _opt =
            nlopt::Nlopt::new(nlopt::Algorithm::Crs2Lm, 1, dummy_obj, nlopt::Target::Minimize, ());
    }));
    if available.is_err() {
        vec!["NLopt CRS2-LM not available in this build — global_search = true will fail. \
             Install a full NLopt build: brew install nlopt / apt install libnlopt-dev"
            .to_string()]
    } else {
        vec![]
    }
}

/// Eigenvalues and condition number of the correlation matrix of free
/// (non-fixed) parameters.  Fixed parameters have zero diagonal in the
/// covariance matrix and are excluded so that the correlation scaling does not
/// divide by zero and the condition number reflects only the identifiable
/// parameter space.
///
/// Returns `(None, None)` when `cov` is `None` or fewer than two free
/// parameters exist (after excluding parameters whose diagonal entry is
/// `<= 0`).  Parameters with non-positive diagonals are treated as fixed and
/// silently excluded; the remaining free subblock is used for the computation.
/// Threshold below which an off-diagonal omega/kappa entry is treated as
/// structurally zero for correlation reporting.  Matches the threshold used
/// in `io/output.rs` when emitting the `correlation:` field.
const OFFDIAG_EPS: f64 = 1e-15;

/// Each BSV ETA's type, the one its OMEGA row reports: what
/// [`compute_param_corr`] keys on.
pub(crate) fn eta_types(model: &CompiledModel, eta_names: &[String]) -> Vec<Option<EtaParamType>> {
    eta_names.iter().map(|name| crate::io::output::eta_type(&model.eta_param_info, name)).collect()
}

/// The BSV and IOV parameter-scale correlations of a fit (`FitResult::omega_param_corr`,
/// `omega_iov_param_corr`), from each random effect's type and signs at the fitted
/// `params` on `population` (#3256, #3262). Split out of `fit()` so the whole path,
/// the measured factor included, is unit-testable.
pub(crate) fn param_corrs(
    model: &CompiledModel, params: &ModelParameters, population: &Population,
    warnings: &mut Vec<String>,
) -> (Option<DMatrix<f64>>, Option<DMatrix<f64>>) {
    let names = &params.omega.eta_names;
    let factors = factor_signs(model, &params.theta, population);
    let bsv = compute_param_corr(
        &params.omega.matrix,
        &eta_types(model, names),
        &eta_signs(model, names, &factors),
        names,
        "omega_param_corr",
        warnings,
    );
    let iov = params.omega_iov.as_ref().and_then(|iov| {
        let kappa_types: Vec<_> =
            (0..model.kappa_names.len()).map(|k| model.kappa_param_types.get(k).copied()).collect();
        compute_param_corr(
            &iov.matrix,
            &kappa_types,
            &kappa_signs(model, &factors),
            &model.kappa_names,
            "omega_iov_param_corr",
            warnings,
        )
    });
    (bsv, iov)
}

/// The two signs a random effect enters its parameter with (#3262), both by
/// use: `eta`, η's sign on its scale ([`CompiledModel::random_effect_signs`]),
/// and `factor`, the sign of a log-normal parameter's value on the data
/// ([`factor_signs`]). `None` is "no single sign".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RandomEffectSign {
    pub(crate) eta: Option<i8>,
    pub(crate) factor: Option<i8>,
}

/// Slot `slot`'s signs, from the parsed η sign and the measured `factors`.
fn signs_at(model: &CompiledModel, factors: &[Option<i8>], slot: usize) -> RandomEffectSign {
    RandomEffectSign {
        eta: model.random_effect_signs.get(slot).copied().flatten(),
        factor: factors.get(slot).copied().unwrap_or(Some(1)),
    }
}

/// Each BSV ETA's signs, by name (#3262). `factors` is [`factor_signs`], by slot.
pub(crate) fn eta_signs(
    model: &CompiledModel, eta_names: &[String], factors: &[Option<i8>],
) -> Vec<Option<RandomEffectSign>> {
    eta_names
        .iter()
        .map(|name| {
            let k = model.eta_names.iter().position(|n| n == name)?;
            Some(signs_at(model, factors, k))
        })
        .collect()
}

/// Each kappa's signs, parallel to `kappa_names` (#3262).
pub(crate) fn kappa_signs(
    model: &CompiledModel, factors: &[Option<i8>],
) -> Vec<Option<RandomEffectSign>> {
    (0..model.kappa_names.len())
        .map(|k| Some(signs_at(model, factors, model.eta_names.len() + k)))
        .collect()
}

/// Each random effect's **factor sign**, by slot (BSV ETAs, then kappas; #3262,
/// #3274 review r1 finding 4, r2): the sign of every parameter of the slot on
/// which it is log-normal, at the fitted `theta`, η = 0 and each subject's
/// covariates at each of its observation records (its baseline covariates when
/// it has none), in every mixture class. A slot's parameters are the scale
/// walk's own (`IndivParamPartials::slot_parameters`, review r4), the set its
/// η sign is read on, less dead code. That is the sign of the
/// η-free factor `A` of `P = A·e^{±η}`, however it is spelled, from a negative
/// θ or a covariate. "Log-normal on `P`" is the #1724 definition,
/// `∂ log|P| / ∂η = ±1`, checked by central differences at η = 0 and η = 0.5
/// at the subject's first record where `P` is finite and non-zero, so an
/// additive `P = A + η` with `|A| = 1` does not pass. `None` when the sign differs between parameters, subjects or
/// records, or when a parameter of the slot is not evaluated; `Some(1)` when no
/// parameter qualifies.
pub(crate) fn factor_signs(
    model: &CompiledModel, theta: &[f64], population: &Population,
) -> Vec<Option<i8>> {
    const H: f64 = 1e-4;
    let n_slots = model.n_eta + model.n_kappa;
    // Each slot's parameters, as indices into `indiv_param_names`.
    let slot_params: Vec<Vec<usize>> = (0..n_slots)
        .map(|k| {
            let names = model.indiv_param_partials.slot_parameters().get(k);
            (0..model.indiv_param_names.len())
                .filter(|&i| names.is_some_and(|n| n.contains(&model.indiv_param_names[i])))
                .collect()
        })
        .collect();
    // A slot with a parameter that is not evaluated (an `if`/`else` name read only
    // by `[binary_model]`, `[count_model]` or `[markov_model]`, which
    // `indiv_param_names` does not
    // promote) cannot be measured: `None`, never a silent `+` (#3274 review r5).
    let unevaluated: Vec<bool> = (0..n_slots)
        .map(|k| {
            model
                .indiv_param_partials
                .slot_parameters()
                .get(k)
                .is_some_and(|names| names.iter().any(|n| !model.indiv_param_names.contains(n)))
        })
        .collect();
    let classes: Vec<Option<usize>> = match &model.mixture {
        Some(m) => (1..=m.n_classes).map(Some).collect(),
        None => vec![None],
    };
    let mut seen: Vec<Vec<Option<i8>>> = vec![Vec::new(); n_slots];
    for subject in &population.subjects {
        let records: Vec<(&std::collections::HashMap<String, f64>, f64)> =
            if subject.obs_times.is_empty() {
                vec![(&subject.covariates, 0.0)]
            } else {
                (0..subject.obs_times.len())
                    .map(|j| (subject.obs_cov(j), subject.param_time_obs(j)))
                    .collect()
            };
        for &class in &classes {
            let at =
                |cov, time, eta: &[f64]| model.indiv_param_values(theta, eta, cov, time, class);
            // Whether slot `k` is log-normal on parameter `i`, decided once per
            // subject, at the first record where `i` is finite and non-zero
            // (#3274 review r3 finding 1): `ln|P|` has no slope where `P = 0`.
            let mut ln_on: Vec<Vec<Option<bool>>> =
                slot_params.iter().map(|ps| vec![None; ps.len()]).collect();
            let zero = vec![0.0; n_slots];
            for &(cov, time) in &records {
                let p = at(cov, time, &zero);
                for (k, decided) in ln_on.iter_mut().enumerate() {
                    let params = &slot_params[k];
                    let usable: Vec<bool> =
                        params.iter().map(|&i| p[i].is_finite() && p[i] != 0.0).collect();
                    if (0..params.len()).any(|r| usable[r] && decided[r].is_none()) {
                        let slope = |e: f64| {
                            let mut eta = vec![0.0; n_slots];
                            eta[k] = e + H;
                            let up = at(cov, time, &eta);
                            eta[k] = e - H;
                            (up, at(cov, time, &eta))
                        };
                        let ((u0, d0), (u1, d1)) = (slope(0.0), slope(0.5));
                        let unit = |u: f64, d: f64| {
                            let c = (u.abs().pln() - d.abs().pln()) / (2.0 * H);
                            c.is_finite() && (c.abs() - 1.0).abs() < 1e-5
                        };
                        for (r, &i) in params.iter().enumerate() {
                            if usable[r] && decided[r].is_none() {
                                decided[r] = Some(unit(u0[i], d0[i]) && unit(u1[i], d1[i]));
                            }
                        }
                    }
                    for (r, &i) in params.iter().enumerate() {
                        if usable[r] && decided[r] == Some(true) {
                            seen[k].push(Some(if p[i] > 0.0 { 1 } else { -1 }));
                        }
                    }
                }
            }
        }
    }
    seen.into_iter()
        .zip(unevaluated)
        .map(|(s, unevaluated)| {
            if unevaluated {
                None
            } else if s.is_empty() {
                Some(1)
            } else {
                crate::parser::model_parser::agreed_sign(s.into_iter())
            }
        })
        .collect()
}

/// `"X"`, or `"X and Y"`, for the ETAs of a pair that a fallback names, with
/// the verb agreeing (`one`, `many`).
fn named_pair(names: &[&str], one: &str, many: &str) -> String {
    let verb = if names.len() == 1 { one } else { many };
    format!("{} {verb}", names.join(" and "))
}

/// ETA `k`'s type name for the eta-level warning (`unknown` when untyped).
fn named_scale(types: &[Option<EtaParamType>], k: usize) -> &'static str {
    types.get(k).copied().flatten().map_or("unknown", crate::io::fitrx::eta_param_type_to_str)
}

/// `ω_ij / √(ω_ii ω_jj)`, or 0 when a variance is not positive.
fn eta_level(cov: f64, w_ii: f64, w_jj: f64) -> f64 {
    let den = (w_ii * w_jj).sqrt();
    if den > 0.0 {
        cov / den
    } else {
        0.0
    }
}

/// `corr(e^{η_i}, η_j) = ω_ij / √(ω_jj (e^{ω_ii} − 1))`, by Stein's lemma
/// (`Cov(e^{η_i}, η_j) = ω_ij e^{ω_ii/2}`, `Var(e^{η_i}) = e^{ω_ii}(e^{ω_ii} − 1)`).
/// Not symmetric: `i` is the log-normal index (#3256).
fn ln_add(cov: f64, w_ii: f64, w_jj: f64) -> f64 {
    let den = (w_jj * w_ii.pexp_m1()).sqrt();
    if den > 0.0 {
        cov / den
    } else {
        0.0
    }
}

/// The closed-form parameter-scale correlation of a pair of log-normal (`ln_*`)
/// or additive ETAs at covariance `cov` (already signed, #3262).
fn closed_form(ln_i: bool, ln_j: bool, cov: f64, w_ii: f64, w_jj: f64) -> f64 {
    match (ln_i, ln_j) {
        (true, true) => {
            let den = ((w_ii.pexp() - 1.0) * (w_jj.pexp() - 1.0)).sqrt();
            if den > 0.0 {
                (cov.pexp() - 1.0) / den
            } else {
                0.0
            }
        }
        (false, false) => eta_level(cov, w_ii, w_jj),
        (true, false) => ln_add(cov, w_ii, w_jj),
        (false, true) => ln_add(cov, w_jj, w_ii),
    }
}

/// Compute a parameter-level correlation matrix from an omega/kappa matrix.
///
/// The formula is chosen from each ETA's type alone (`types`, parallel to
/// the diagonal: the type the OMEGA rows report; #3256). `log_normal` means
/// `P = A · e^η` with `A` free of that ETA (a shift or power after the `exp`
/// is `custom`: `model_parser_tests.rs` "(c) shifted (was LogNormal)"), so
/// the value is the correlation of the `e^η` factors:
///
/// - log_normal × log_normal: `(e^{ω_ij}−1)/√((e^{ω_ii}−1)(e^{ω_jj}−1))`;
/// - additive × additive: `ω_ij/√(ω_ii·ω_jj)` (eta-level);
/// - log_normal(i) × additive(j): `ω_ij/√(ω_jj (e^{ω_ii}−1))`;
/// - any pair with `logit`, `logit_probability`, `custom` or an unknown type:
///   eta-level, with a warning naming both types. No closed form exists
///   (for logit the value depends on the typical value).
///
/// The closed forms read `s_i·s_j·ω_ij`, with `s` each ETA's sign (`signs`,
/// parallel to `types`; #3262): `exp(-η)` and `TV - η` are `e^{−η}` and `−η`,
/// whose covariance with the other factor flips. A log-normal ETA's parameter
/// `P = A·e^{±η}` with `A < 0` flips the whole correlation, so it is multiplied
/// by the factor signs `a` of its log-normal members (an additive `A ± η`
/// correlates as `±η`, whatever `A`; #3274 review r1 finding 4). An ETA with
/// no single η sign, or a log-normal one whose factor has no single sign,
/// falls back to eta-level with a warning naming it. The type is checked
/// first, then the η sign, then the factor, so a pair has one reason.
///
/// Returns `None` when the matrix is diagonal (no off-diagonals above
/// `OFFDIAG_EPS`).
pub(crate) fn compute_param_corr(
    omega: &DMatrix<f64>, types: &[Option<EtaParamType>], signs: &[Option<RandomEffectSign>],
    names: &[String], warn_prefix: &str, warnings: &mut Vec<String>,
) -> Option<DMatrix<f64>> {
    use EtaParamType::{Additive, LogNormal};
    let n = omega.nrows();
    debug_assert_eq!(
        types.len(),
        n,
        "types must be parallel to omega diagonal (got {} for n={})",
        types.len(),
        n,
    );
    debug_assert_eq!(
        names.len(),
        n,
        "names must be parallel to omega diagonal (got {} for n={})",
        names.len(),
        n,
    );
    debug_assert_eq!(signs.len(), n, "signs must be parallel to omega diagonal");
    let has_offdiag = (0..n).any(|i| (0..i).any(|j| omega[(i, j)].abs() > OFFDIAG_EPS));
    if !has_offdiag {
        return None;
    }
    let mut corr = DMatrix::identity(n, n);
    for i in 0..n {
        for j in 0..i {
            let cov = omega[(i, j)];
            if cov.abs() <= OFFDIAG_EPS {
                continue;
            }
            let w_ii = omega[(i, i)];
            let w_jj = omega[(j, j)];
            let name_i = names.get(i).map(|s| s.as_str()).unwrap_or("?");
            let name_j = names.get(j).map(|s| s.as_str()).unwrap_or("?");
            let (t_i, t_j) = (types.get(i).copied().flatten(), types.get(j).copied().flatten());
            let closed = |t| matches!(t, Some(LogNormal | Additive));
            let (r_i, r_j) = (signs.get(i).copied().flatten(), signs.get(j).copied().flatten());
            let ln = |t| t == Some(LogNormal);
            let factor = |r: Option<RandomEffectSign>, t| {
                if ln(t) {
                    r.and_then(|r| r.factor)
                } else {
                    Some(1)
                }
            };
            let (s_i, s_j) = (r_i.and_then(|r| r.eta), r_j.and_then(|r| r.eta));
            let (a_i, a_j) = (factor(r_i, t_i), factor(r_j, t_j));
            // The type first: a pair with no closed form is the plain
            // eta-level value its warning names, whatever the signs (review r1
            // finding 1). The sign enters only the closed forms.
            let c = if !(closed(t_i) && closed(t_j)) {
                let (s_i, s_j) = (named_scale(types, i), named_scale(types, j));
                warnings.push(format!(
                    "{warn_prefix}: {name_i} × {name_j} are not both log-normal \
                     ({name_i} is {s_i}, {name_j} is {s_j}); falling back to eta-level correlation",
                ));
                eta_level(cov, w_ii, w_jj)
            } else if let (Some(a), Some(b)) = (s_i, s_j) {
                if let (Some(fa), Some(fb)) = (a_i, a_j) {
                    let c = closed_form(ln(t_i), ln(t_j), f64::from(a * b) * cov, w_ii, w_jj);
                    f64::from(fa * fb) * c
                } else {
                    let mixed: Vec<&str> = [(a_i, name_i), (a_j, name_j)]
                        .into_iter()
                        .filter_map(|(s, name)| s.is_none().then_some(name))
                        .collect();
                    warnings.push(format!(
                        "{warn_prefix}: {name_i} × {name_j}: {} no single parameter sign on \
                         the data (the factor besides exp(η) differs in sign between \
                         parameters, subjects, records or mixture classes, or a parameter is \
                         not evaluated); falling back to eta-level correlation",
                        named_pair(&mixed, "has", "have"),
                    ));
                    eta_level(cov, w_ii, w_jj)
                }
            } else {
                let mixed: Vec<&str> = [(s_i, name_i), (s_j, name_j)]
                    .into_iter()
                    .filter_map(|(s, name)| s.is_none().then_some(name))
                    .collect();
                warnings.push(format!(
                    "{warn_prefix}: {name_i} × {name_j}: {} with both signs \
                     (+η and −η); falling back to eta-level correlation",
                    named_pair(&mixed, "enters", "enter"),
                ));
                eta_level(cov, w_ii, w_jj)
            };
            corr[(i, j)] = c;
            corr[(j, i)] = c;
        }
    }
    Some(corr)
}

/// Whether a Gauss-Newton stage's warning survives into `FitResult.warnings`.
///
/// The #1006 post-fit warning says a fixed-effects-only GN result "may be badly
/// wrong". That is only true if nothing re-optimises it. `run_foce_gn` exempts
/// `gn_hybrid` itself, but it cannot exempt a hand-written `method = [gn, focei]`
/// chain — `fit_inner` blanks `stage_opts.methods` per stage, so the GN stage sees
/// `method = gn` and no chain. This is the other half of that exemption, applied
/// where the chain *is* visible: a GN stage followed by a further estimating stage
/// drops the warning, a trailing one keeps it. The #2438 BHHH rank warning, which also says
/// to let something else finish the fit, follows the same rule. Every other warning passes
/// through.
pub(crate) fn keep_gn_zero_eta_warning(warning: &str, is_last_estimating: bool) -> bool {
    use crate::estimation::gauss_newton::{
        is_gn_rank_deficient_warning, GN_ZERO_ETA_NONCONVERGENCE_WARNING,
    };
    is_last_estimating
        || (warning != GN_ZERO_ETA_NONCONVERGENCE_WARNING && !is_gn_rank_deficient_warning(warning))
}

/// Resolve the reported [`CovarianceStatus`] from the three signals that
/// determine it: whether the covariance step was requested, whether it produced
/// a covariance matrix, and whether the SIR fallback (`covariance_fallback =
/// sir`) produced a result. Pulled out of `fit()` so the precedence — a real
/// covariance always wins over a fallback, which wins over a plain failure — is
/// unit-testable without driving a full fit to a non-PD Hessian.
pub(crate) fn resolve_covariance_status(
    run_covariance_step: bool, has_covariance_matrix: bool, has_sir_fallback: bool,
) -> CovarianceStatus {
    if !run_covariance_step {
        CovarianceStatus::NotRequested
    } else if has_covariance_matrix {
        CovarianceStatus::Computed
    } else if has_sir_fallback {
        CovarianceStatus::SirFallback
    } else {
        CovarianceStatus::Failed
    }
}

/// Pure gate for the non-PD-Hessian SIR fallback: should it run? It fires only
/// when the user asked for SIR at all — either explicitly opting into the
/// fallback (`covariance_fallback = sir`) **or** simply requesting SIR
/// (`sir = true`, #972) — the FD-Hessian covariance did **not** succeed
/// (`!has_covariance_matrix`), a normal `sir = true` run did **not** already
/// produce intervals (`!normal_sir_ran`), and `compute_covariance` actually
/// handed back a fallback proposal (`has_fallback_proposal`). Split out of
/// [`resolve_sir_fallback`] so the decision is unit-testable without driving a
/// fit to a non-PD Hessian (#264).
///
/// `sir_requested` arms the same fallback as `covariance_fallback = sir`
/// because the two options were otherwise wired to independent paths: a user
/// who set only `sir = true` and hit a non-PD Hessian got no SIR at all, even
/// though the rectified-|λ| proposal for exactly that case had already been
/// built (#972).
pub(crate) fn should_run_sir_fallback(
    fallback_is_sir: bool, sir_requested: bool, has_covariance_matrix: bool, normal_sir_ran: bool,
    has_fallback_proposal: bool,
) -> bool {
    (fallback_is_sir || sir_requested)
        && !has_covariance_matrix
        && !normal_sir_ran
        && has_fallback_proposal
}

/// Warning for the case where `sir = true` was requested but no SIR intervals
/// could be produced at all — neither from an inverted covariance nor from the
/// non-PD fallback proposal. Returns `None` whenever SIR did run, a covariance
/// exists (so the standard path already reported its own failure), or SIR was
/// never requested.
///
/// The message distinguishes the genuinely different causes, since the old
/// single warning pointed every user at `covariance = true` even when the
/// covariance step *had* run and failed (#972):
///
/// - the fit is Bayesian → the covariance/SIR steps are deliberately not run
///   (posterior credible intervals are reported instead), so neither
///   `covariance = true` nor anything else would produce SIR intervals;
/// - the covariance step was never run → enabling it is the fix;
/// - the covariance step ran and produced neither a covariance matrix nor a
///   fallback proposal → SIR has nothing to draw from. The *cause* is whatever
///   `compute_covariance` already reported (a divergent eigendecomposition, a
///   flat / non-finite FD stencil, a non-finite base OFV, a singular score
///   cross-product under `covariance_method = s`/`rsr`, …), so this message
///   points at that warning rather than asserting one specific cause it cannot
///   know (review #975).
///
/// When a proposal *was* built the fallback fired and [`resolve_sir_fallback`]
/// has already pushed its own `"SIR fallback failed: …"` warning, so this
/// returns `None` to avoid stacking two messages on one failure.
pub(crate) fn sir_unavailable_warning(
    sir_requested: bool, covariance_requested: bool, bayes_fit: bool, has_covariance_matrix: bool,
    has_fallback_proposal: bool, sir_ran: bool,
) -> Option<String> {
    if !sir_requested || has_covariance_matrix || sir_ran {
        return None;
    }
    // Wording note (applies to every message below): none of them may contain
    // "covariance step failed", "covariance failed", "degenerate",
    // "ill-conditioned" or "condition number" — `classify_warning`
    // (src/types.rs) tests those substrings *before* "sir requested", so any of
    // them would misroute a SIR warning to `covariance_failed` /
    // `optimizer_health` / `condition_number`.
    if bayes_fit {
        // Bayesian fits report posterior credible intervals and never run the
        // covariance step, so telling the user to enable `covariance = true`
        // (which may well already be set) would be the same useless advice #972
        // set out to remove.
        return Some(
            "SIR requested but not run: Bayesian estimation reports posterior \
             credible intervals instead of a Hessian-based covariance, which SIR \
             would have to draw from."
                .to_string(),
        );
    }
    if !covariance_requested {
        return Some(
            "SIR requested but covariance matrix is not available. \
             Enable covariance = true in [fit_options]."
                .to_string(),
        );
    }
    if has_fallback_proposal {
        // The non-PD fallback ran off the rectified-|λ| proposal and failed;
        // that path reports its own error.
        return None;
    }
    Some(
        "SIR requested but the covariance step did not succeed and no usable SIR \
         proposal could be built from it, so SIR could not run — see the \
         covariance warning above for the cause."
            .to_string(),
    )
}

/// Run the non-PD-Hessian SIR fallback when [`should_run_sir_fallback`] permits.
///
/// Returns `Some(SirResult)` when the fallback fired and SIR succeeded; `None`
/// when the gate declined, the run was cancelled, or SIR itself failed (the
/// failure case pushes a `"SIR fallback failed: …"` warning). Extracted from
/// `fit_inner` so the gate → `run_sir_core` → warning wiring is exercised by a
/// unit test with a controlled (tame) proposal, rather than relying on a real
/// non-PD fit — which the optimizer's fixed warmup budget cannot reach and a
/// degenerate fixture cannot reliably survive in SIR (#264).
///
/// The draws re-solve from the fit's joint mode, `eta_hats` with `kappas`, as the normal
/// SIR's do, so an IOV draw does not restart κ at 0 (#2261). Built here rather than by the
/// caller, so the unit test that reaches this path sees the warm start the fit hands.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_sir_fallback(
    options: &FitOptions, has_covariance_matrix: bool, normal_sir_ran: bool,
    fallback_proposal: Option<&DMatrix<f64>>, model: &CompiledModel, population: &Population,
    params: &ModelParameters, eta_hats: &[DVector<f64>], kappas: &[Vec<DVector<f64>>], ofv: f64,
    warnings: &mut Vec<String>,
) -> Option<crate::estimation::sir::SirResult> {
    if crate::cancel::is_cancelled(&options.cancel) {
        return None;
    }
    if !should_run_sir_fallback(
        options.covariance_fallback == CovarianceFallback::Sir,
        options.sir,
        has_covariance_matrix,
        normal_sir_ran,
        fallback_proposal.is_some(),
    ) {
        return None;
    }
    let proposal =
        fallback_proposal.expect("should_run_sir_fallback guarantees a proposal is present");
    if options.verbose {
        eprintln!("\nRunning SIR fallback (non-PD Hessian)...");
    }
    let warm = crate::estimation::outer_optimizer::joint_warm_starts(eta_hats, kappas);
    match crate::estimation::sir::run_sir_core(
        model, population, params, &warm, proposal, ofv, options,
    ) {
        Ok(sir) => {
            for w in &sir.warnings {
                warnings.push(format!("SIR fallback: {}", w));
            }
            Some(sir)
        }
        Err(e) => {
            warnings.push(format!("SIR fallback failed: {}", e));
            None
        }
    }
}

/// Copy a SIR run onto `out` (#1713): the one mapping from `SirResult` to the
/// `FitResult` SIR fields, shared by `fit()` and `run_sir`.
///
/// `normal` is the SIR on the covariance-step proposal; `fallback` the one on
/// the non-PD fallback proposal (`resolve_sir_fallback`). The normal run wins
/// when both are present. With neither, every SIR field is cleared, so a fit
/// whose SIR did not run reports `sir_seed = None` whatever seed it was handed
/// (#1758).
pub(crate) fn apply_sir_result(
    out: &mut FitResult, normal: Option<&crate::estimation::sir::SirResult>,
    fallback: Option<&crate::estimation::sir::SirResult>,
) {
    let sir = normal.or(fallback);
    out.sir_ci_theta = sir.map(|s| s.ci_theta.clone());
    out.sir_ci_omega = sir.map(|s| s.ci_omega.clone());
    out.sir_ci_sigma = sir.map(|s| s.ci_sigma.clone());
    out.sir_ci_kappa = sir.and_then(|s| s.kappa_ci());
    out.sir_ess = sir.map(|s| s.effective_sample_size);
    out.sir_resamples_packed = sir.and_then(|s| s.resamples_packed.clone());
    out.sir_resamples_columns = sir.and_then(|s| s.resamples_columns.clone());
    out.sir_diagnostics = sir.and_then(|s| s.diagnostics.clone());
    out.sir_seed = sir.map(|s| s.settings.seed);
    out.sir_settings = sir.map(|s| s.settings.clone());
}

pub(crate) fn cov_diagnostics(cov: Option<&DMatrix<f64>>) -> (Option<Vec<f64>>, Option<f64>) {
    let cov = match cov {
        Some(m) => m,
        None => return (None, None),
    };
    let n = cov.nrows();
    let free: Vec<usize> = (0..n).filter(|&i| cov[(i, i)] > 0.0).collect();
    if free.len() < 2 {
        return (None, None);
    }
    let sub = DMatrix::from_fn(free.len(), free.len(), |a, b| cov[(free[a], free[b])]);
    let std_devs: Vec<f64> = (0..free.len()).map(|a| sub[(a, a)].sqrt()).collect();
    let cor =
        DMatrix::from_fn(free.len(), free.len(), |a, b| sub[(a, b)] / (std_devs[a] * std_devs[b]));
    let eig = cor.symmetric_eigen();
    let mut eigenvalues: Vec<f64> = eig.eigenvalues.iter().cloned().collect();
    eigenvalues.cold_sort_by(&|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let min_ev = eigenvalues.last().copied().unwrap_or(0.0);
    let max_ev = eigenvalues.first().copied().unwrap_or(0.0);
    let condition_number = if min_ev > 1e-10 { max_ev / min_ev } else { f64::INFINITY };
    (Some(eigenvalues), Some(condition_number))
}

/// Compute per-subject diagnostics (IPRED, PRED, IWRES, CWRES)
///
/// `mixest` (#985) carries the fitted per-subject mixture class (0-based, from
/// `OuterResult::mixture_posteriors`) and is `None` for every non-mixture fit.
/// Every prediction below is evaluated under that subject's class guard: the η̂
/// handed in are the MIXEST-class EBEs, so building predictions from them with
/// `MIXNUM` left at its class-1 default would pair a class-2 η̂ with class-1
/// typical values and silently corrupt IPRED/PRED/IWRES/CWRES (and the per-subject
/// OFV) for every subject the fit assigned to another class. For the same reason
/// the subject's Ω and Σ are its class's (`mixture::class_params`), not the base.
///
/// `agq` is the published objective's `(n_agq, anchor)` when it is a quadrature one: the
/// OFV contribution is then that objective's term ([`ContributionSource`]).
///
/// # Parallel over subjects, and why the stats come back as a value (#1329)
///
/// Each subject is independent — one prediction sweep, no cross-subject term and
/// no reduction — so this runs on the fit's own pool and the results keep their
/// subject order. Nothing is reassociated, so no output moves by a ULP.
///
/// `collect_solver_stats` is the one thing that could not simply be
/// `par_iter`-ed. [`crate::ode::solver::SolverStatsScope`] is **thread-local**:
/// a scope the caller opens around this function sees the caller's thread only,
/// so fanning out without moving the scope inside would have silently reported
/// zero `min_dt` clamps and zero `auto` escalations — the counters reading clean
/// for exactly the integrations they exist to surface. Each subject task
/// therefore opens its own scope, and the per-subject counters are merged here,
/// **in subject order**, before returning. The merge is over `usize` counters so
/// the order does not change the sums; it is fixed anyway, so a future
/// non-additive field cannot become worker-count dependent without this comment
/// being wrong.
///
/// Pass `false` on a model that integrates nothing: entering a scope *activates*
/// per-segment recording, and a closed-form model has no segments to record.
pub(crate) fn compute_subject_results(
    model: &CompiledModel, population: &Population, params: &ModelParameters,
    eta_hats: &[DVector<f64>], h_matrices: &[DMatrix<f64>],
    kappas_per_subject: &[Vec<DVector<f64>>], interaction: bool, mixest: Option<&[usize]>,
    agq: Option<(usize, crate::types::HessianAnchor)>, collect_solver_stats: bool,
) -> (Vec<SubjectResult>, crate::ode::solver::OdeSolverStats) {
    let per_subject: Vec<(SubjectResult, crate::ode::solver::OdeSolverStats)> =
        crate::par::map(population.subjects.len(), |i| {
            let subject = &population.subjects[i];
            // Declared before the mixture guard so it is dropped *after* it: the
            // scope must still be open while this subject's integrations run.
            let stats_scope =
                collect_solver_stats.then(crate::ode::solver::SolverStatsScope::enter);
            // Hold this subject's fitted class for the whole per-subject block.
            let class = mixest.and_then(|m| m.get(i)).copied();
            let _mix_guard =
                class.map(|c| crate::parser::model_parser::MixtureClassGuard::enter(c + 1));
            // ...and that class's Ω and Σ (#2266 review 3): the guard moves only
            // `MIXNUM`, so scoring IWRES/CWRES and the OFV contribution with the base
            // (class-1) Ω/Σ would describe a class-2 subject by class 1's residual
            // model — and `name_nonfinite_subjects` selects on that contribution.
            // Class 1's entries equal the base, so a class-1 subject is unchanged.
            let class_params = class
                .filter(|_| params.mixture.is_some())
                .map(|c| crate::estimation::mixture::class_params(params, c));
            let params = class_params.as_ref().unwrap_or(params);
            let eta = &eta_hats[i];
            let h = &h_matrices[i];
            let kappas: &[DVector<f64>] =
                if i < kappas_per_subject.len() { kappas_per_subject[i].as_slice() } else { &[] };

            // Individual predictions: f(eta_hat), with occasion-specific kappas for IOV.
            // Uses the continuous per-occasion-aware prediction (issue #104) for IOV
            // and the TV-aware dispatcher for everyone else — so the sdtab IPRED/IWRES
            // match the IPRED that drove the FOCEI marginal at fit time.
            //
            // Previously this branch called `model_preds` with a single per-subject
            // `pk_params_ind` from `subject.covariates`, which on TV-covariate data
            // silently took the **non-TV** dose-superposition path while the OFV
            // was being computed on the event-driven path that honours per-event
            // covariate snapshots. Result: sdtab IPRED collapsed to ~0 in the
            // terminal phase for subjects with even mild TV covariates, IWRES
            // exploded, and the EPS-shrinkage warning fired even when the actual
            // fit (and the inner-loop EBE) were fine. Caught on the jasmine peds
            // vancomycin testdata — see `[[focei-laplace-not-sheiner-beal]]`.
            // For IOV subjects: ipred via predict_iov; compartment states are not
            // yet supported on the IOV path (tracked as follow-up), so they stay empty.
            // For all other subjects: compute_predictions_with_states returns both ipred
            // and the per-obs compartment state vector in one pass.
            //
            // An IOV subject's linearization is built once, here, and shared by IPRED,
            // CWRES and the OFV contribution below — the same `[η, κ₁…κ_K]` system the
            // fit's marginal scored (#1948).
            let omega_iov = (!kappas.is_empty()).then(|| {
                params.omega_iov.as_ref().expect("omega_iov present when kappas non-empty")
            });
            let iov_lin = omega_iov.and_then(|omega_iov| {
                iov_linearization(
                    model,
                    subject,
                    &params.theta,
                    eta,
                    h,
                    &params.omega,
                    kappas,
                    omega_iov,
                )
            });
            let (mut ipred, compartment_states) = if let Some(lin) = &iov_lin {
                (lin.ipreds.clone(), vec![])
            } else if !kappas.is_empty() {
                // κ shape mismatch (never produced by the EBE pipeline): the OFV below
                // is the marginal's sentinel and CWRES is NaN; IPRED is still f(η̂, κ̂).
                let kappa_slices: Vec<Vec<f64>> =
                    kappas.iter().map(|k| k.as_slice().to_vec()).collect();
                let iov_ipred = crate::pk::predict_iov(
                    model,
                    subject,
                    &params.theta,
                    eta.as_slice(),
                    &kappa_slices,
                );
                (iov_ipred, vec![])
            } else {
                crate::pk::compute_predictions_with_states(
                    model,
                    subject,
                    &params.theta,
                    eta.as_slice(),
                )
            };

            // Population predictions: f(eta = 0, kappa = 0). Routes through the
            // TV-cov-aware predictor (the same path `predict()` uses), so the sdtab
            // PRED column honours time-varying covariates, EVID=3/4 resets, and the
            // FREM prediction override — and stays consistent with the public
            // `predict()` output (#456).
            let zero_eta = vec![0.0_f64; model.n_eta + model.n_kappa];
            let pred =
                crate::pk::compute_predictions_with_tv(model, subject, &params.theta, &zero_eta);

            // Per-observation custom residual magnitude (#484): η-independent
            // (θ/covariate/TIME only), so build it once and feed both the IWRES
            // and CWRES diagnostics so they match the magnitude-aware OFV.
            let ruv_mult = model.ruv_obs_mult(subject, &params.theta);

            // An SDE model's IPRED is its filter's one-step-ahead prediction, the one its
            // objective scores (#1285); the state readouts stay the ODE's.
            let sde_p_obs = if model.is_sde() {
                let (f, p) = crate::stats::likelihood::ekf_rows(
                    model,
                    subject,
                    &params.theta,
                    eta.as_slice(),
                    &params.sigma.values,
                    &params.residual_correlations,
                    ruv_mult.as_deref(),
                );
                ipred = f;
                p
            } else {
                Vec::new()
            };

            // IWRES (NaN on rows censored *for this fit* — see compute_cwres for
            // CWRES handling).
            let mut iwres = compute_iwres_with_correlations(
                &subject.observations,
                &ipred,
                model.error_spec.obs_keys(subject).as_ref(),
                &model.error_spec,
                &params.sigma.values,
                // The fitted correlations, not the declaration (#847).
                &params.residual_correlations,
                ruv_mult.as_deref(),
            );
            // IIV on residual error (#409): the individual residual SD is scaled
            // by exp(η̂_ruv), so IWRES = (y−f)/(SD·exp(η̂_ruv)) = base / exp(η̂_ruv).
            // FREM covariate rows have no PK residual; their IWRES is left as-is.
            let ruv_sd = model.residual_var_scale(eta.as_slice()).sqrt();
            if ruv_sd != 1.0 {
                for (j, w) in iwres.iter_mut().enumerate() {
                    if subject.fremtype.get(j).copied().unwrap_or(0) == 0 {
                        *w /= ruv_sd;
                    }
                }
            }
            // An SDE row's innovation is scored against `R + P` (#1285), so its IWRES is too:
            // `(y − f)/√R` rescaled by `√(R/(R + P))`.
            for (j, &p) in sde_p_obs.iter().enumerate() {
                let r = ((subject.observations[j] - ipred[j]) / iwres[j]).powi(2);
                if r.is_finite() && r > 0.0 {
                    iwres[j] *= (r / (r + p)).sqrt();
                }
            }
            // Only a row the *fit* scored as censored is blanked: under the
            // default `bloq_method = drop` a `CENS != 0` row was fitted as an
            // ordinary observation, so it keeps its IWRES (and its weight in
            // ε-shrinkage, which counts the finite ones) — #1499.
            for (j, c) in subject.cens.iter().enumerate() {
                if model.bloq_in_force().is_censored_row(*c) {
                    iwres[j] = f64::NAN;
                }
            }

            // CWRES
            let frem_r_override = build_frem_r_override(
                model.frem_config.as_ref(),
                &subject.fremtype,
                &params.sigma.values,
            );
            // `R` where the marginal evaluates it — `IPRED` under an interaction
            // fit, the population prediction f(η=0) under FOCE — which is what
            // NONMEM's `CWRES` does (pinned in `compute_cwres`'s doc comment).
            // Additive error keeps the linearized `f0` (bit-identical: `R` does
            // not depend on the prediction). An IOV subject's FOCE `R` is at η = 0 *and*
            // κ = 0, read from the marginal's own helper so the two cannot part.
            let iov_pop_preds = match &iov_lin {
                Some(lin) if !interaction => population_variance_preds_iov(
                    model,
                    subject,
                    &params.theta,
                    lin.n_eta,
                    lin.n_iov,
                    lin.n_occasions,
                ),
                _ => None,
            };
            let r_preds: Option<&[f64]> = if !model.has_f_dependent_variance() {
                None
            } else if interaction {
                Some(ipred.as_slice())
            } else if iov_lin.is_some() {
                iov_pop_preds.as_deref()
            } else {
                Some(pred.as_slice())
            };
            // Under IOV, CWRES linearizes over b = [η, κ₁…κ_K] with
            // Σ_b = blkdiag(Ω, Ω_IOV × K), as NONMEM's does (#1948); `b̂` leads with η̂,
            // so the IIV-on-RUV read of `b̂[residual_error_eta]` is unchanged.
            // `R` is over all of a subject's uncensored rows, so where one of them has none (the
            // solve at η = 0 did not reach it) no row can be decorrelated.
            let undefined = !interaction && {
                let bloq = model.bloq_in_force();
                let read = r_preds.map(|p| {
                    let cens = |j: usize| subject.cens.get(j).copied().unwrap_or(0);
                    let row = |(j, &f)| if bloq.is_censored_row(cens(j)) { 0.0 } else { f };
                    p.iter().enumerate().map(row).collect::<Vec<f64>>()
                });
                crate::stats::likelihood::variance_preds_missing(model, subject, read.as_deref())
            };
            let cwres = match (&iov_lin, kappas.is_empty()) {
                (None, false) => vec![f64::NAN; subject.observations.len()],
                _ if undefined => vec![f64::NAN; subject.observations.len()],
                (lin, _) => {
                    let (b_hat, h_b, omega_b) = match lin {
                        Some(lin) => (&lin.b_hat, &lin.h_full, &lin.sigma_b),
                        None => (eta, h, &params.omega),
                    };
                    compute_cwres_cov(
                        subject,
                        &ipred,
                        b_hat,
                        h_b,
                        omega_b,
                        &params.sigma.values,
                        &model.error_spec,
                        model.residual_cov_at(params),
                        frem_r_override.as_deref(),
                        model.residual_error_eta,
                        ruv_mult.as_deref(),
                        r_preds,
                        model.bloq_in_force(),
                    )
                }
            };

            // OFV contribution: the quadrature objective's own term when it has one (#3149),
            // so the contributions sum to its OFV; else the FOCE/FOCEI marginal.
            let ofv_i = if let Some((n_agq, anchor)) = agq {
                crate::estimation::agq::agq_subject_term(
                    model,
                    subject,
                    params,
                    eta.as_slice(),
                    kappas,
                    n_agq,
                    anchor,
                )
            } else if !kappas.is_empty() {
                match &iov_lin {
                    Some(lin) => foce_subject_nll_iov_linearized(
                        model,
                        subject,
                        &params.theta,
                        &params.sigma.values,
                        model.residual_cov_at(params),
                        interaction,
                        lin,
                    ),
                    // A κ shape mismatch: the marginal's own refusal (its sentinel).
                    None => foce_subject_nll_iov_cov(
                        model,
                        subject,
                        &params.theta,
                        eta,
                        h,
                        &params.omega,
                        &params.sigma.values,
                        model.residual_cov_at(params),
                        interaction,
                        kappas,
                        omega_iov.expect("kappas non-empty"),
                    ),
                }
            } else {
                foce_subject_nll_cov(
                    model,
                    subject,
                    &params.theta,
                    eta,
                    h,
                    &params.omega,
                    &params.sigma.values,
                    model.residual_cov_at(params),
                    interaction,
                )
            };

            let subject_result = SubjectResult {
                id: subject.id.clone(),
                eta: eta.clone(),
                ipred,
                pred,
                iwres,
                cwres,
                // Filled post-fit (only when npde_nsim > 0); see compute_npde_npd.
                npde: vec![],
                npd: vec![],
                epred: vec![],
                pwres: vec![],
                ofv_contribution: 2.0 * ofv_i,
                cens: subject.cens.clone(),
                n_obs: subject.observations.len(),
                // Mixture posteriors (#977) are threaded on post-fit in fit.rs from
                // the converged MixtureEval; None for every non-mixture subject.
                pmix: None,
                mixest: None,
                extra_columns: vec![],
                per_obs_tad: vec![],
                per_discrete_tad: vec![],
                #[cfg(feature = "survival")]
                per_tte_tad: vec![],
                compartment_states,
                // Discrete-endpoint (binary) per-record diagnostics at this subject's
                // EBE η (§8.8.5). Empty for every model without a binary endpoint, so
                // existing output is untouched.
                #[cfg(feature = "survival")]
                discrete_rows: {
                    let mut rows = crate::categorical::binary_diagnostics(
                        model,
                        subject,
                        &params.theta,
                        eta.as_slice(),
                    );
                    // Count records (#2877): mean at η = 0 / EBE and the Pearson residual.
                    rows.extend(crate::categorical::count_diagnostics(
                        model,
                        subject,
                        &params.theta,
                        eta.as_slice(),
                    ));
                    rows
                },
                #[cfg(not(feature = "survival"))]
                discrete_rows: Vec::new(),
                // TTE per-record residuals at the same EBE, off the curves the OFV
                // contribution above scored (#901). Empty without a TTE endpoint.
                #[cfg(feature = "survival")]
                tte_rows: crate::stats::likelihood::tte_diagnostics(
                    model,
                    subject,
                    &params.theta,
                    eta.as_slice(),
                ),
            };
            // Read while the scope is still open; dropping it restores whatever
            // scope (usually none) this worker had before.
            let stats = stats_scope.map(|s| s.collected()).unwrap_or_default();
            (subject_result, stats)
        });

    let mut solver_stats = crate::ode::solver::OdeSolverStats::default();
    let mut subjects = Vec::with_capacity(per_subject.len());
    for (subject_result, stats) in per_subject {
        solver_stats.merge(&stats);
        subjects.push(subject_result);
    }
    (subjects, solver_stats)
}

/// Per-kappa weight of the *median* subject-occasion in this dataset (#1031),
/// parallel to `CompiledModel::kappa_names`; `None` for an unweighted kappa.
///
/// This is the arm size that makes a reported γ readable: a `weight = NARM`
/// kappa estimated at γ = 2.0 on a logit scale looks alarming until it is
/// divided, and `γ/√median(N)` — 0.14 at N = 200 — is the between-arm SD a
/// reader is actually looking for. One weight is taken per subject-occasion
/// (the occasion's first observation, or the subject's covariates when the
/// occasion carries only doses), matching the granularity κ is drawn at.
pub(crate) fn kappa_weight_typicals(
    model: &CompiledModel, population: &Population, theta: &[f64],
) -> Vec<Option<f64>> {
    if !model.has_weighted_kappa() {
        return Vec::new();
    }
    model
        .kappa_weights
        .iter()
        .enumerate()
        .map(|(k, w)| {
            let w = w.as_ref()?;
            let mut vals: Vec<f64> = Vec::new();
            for subj in &population.subjects {
                let cells = crate::stats::likelihood::iov_occasion_groups(subj);
                // Under nested levels (#1082 PR4) a κ is drawn once per group of its own
                // level, so one weight is taken per group: its first cell with an
                // observation (`W` is constant within the group, or the data check
                // warned). Without levels every cell is its own group.
                let groups: Vec<Vec<usize>> =
                    match crate::stats::nested_levels::NestedLayout::of(model, subj) {
                        Some(layout) if layout.n_cells() == cells.len() => {
                            let l = model.nested_levels().map_or(0, |n| n.kappa_level[k]);
                            let mut groups = vec![Vec::new(); layout.level_count(l)];
                            for g in 0..cells.len() {
                                groups[layout.cell_group(g, l)].push(g);
                            }
                            groups
                        }
                        _ => (0..cells.len()).map(|g| vec![g]).collect(),
                    };
                for group in groups {
                    let first_obs = group.iter().find_map(|&g| cells[g].1.first());
                    // A group with no observation: under nested levels its own record — an
                    // `MDV = 1` row, then a dose — since a whole study can be such a group
                    // and the subject's covariates are another group's (review r1 #5).
                    // One-level IOV keeps the subject's covariates, as before.
                    let own_record = || {
                        if !model.has_nested_levels() {
                            return None;
                        }
                        let occs: Vec<u32> = group.iter().map(|&g| cells[g].0).collect();
                        let pk_only = (0..subj.pk_only_times.len())
                            .find(|&m| {
                                subj.pk_only_occasions.get(m).is_some_and(|o| occs.contains(o))
                            })
                            .map(|m| (subj.pk_only_cov(m), subj.param_time_pk_only(m)));
                        pk_only
                            .or_else(|| {
                                (0..subj.doses.len())
                                    .find(|&d| {
                                        subj.dose_occasions.get(d).is_some_and(|o| occs.contains(o))
                                    })
                                    .map(|d| (subj.dose_cov(d), subj.dose_param_time(d)))
                            })
                            // A group only a reset row carries (#1153 review r1 #3).
                            .or_else(|| {
                                (0..subj.reset_times.len())
                                    .find(|&r| {
                                        subj.reset_occasions
                                            .get(r)
                                            .is_some_and(|o| occs.contains(o))
                                    })
                                    .map(|r| {
                                        (subj.reset_cov(r), subj.param_time_at(subj.reset_times[r]))
                                    })
                            })
                    };
                    let (cov, time) = match first_obs {
                        Some(&j) => (subj.obs_cov(j), subj.param_time_obs(j)),
                        None => own_record().unwrap_or((&subj.covariates, 0.0)),
                    };
                    let v = (w.eval)(theta, cov, time);
                    if v.is_finite() {
                        vals.push(v);
                    }
                }
            }
            if vals.is_empty() {
                return None;
            }
            vals.cold_sort_by(&|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            Some(vals[vals.len() / 2])
        })
        .collect()
}

/// The informed κ̂ vectors of `kappas_per_subject`: each subject's groups filtered by
/// `informed` (parallel per subject, from `iov_group_informed`), with the group's
/// position in that subject's own list kept. A group with no mask entry is kept.
fn informed_kappas<'a>(
    kappas_per_subject: &'a [Vec<DVector<f64>>], informed: &'a [Vec<bool>],
) -> impl Iterator<Item = (usize, &'a DVector<f64>)> + 'a {
    kappas_per_subject.iter().enumerate().flat_map(move |(i, occ_kappas)| {
        let mask = informed.get(i);
        occ_kappas
            .iter()
            .enumerate()
            .filter(move |(g, _)| mask.and_then(|m| m.get(*g)).copied().unwrap_or(true))
    })
}

/// `1 - sqrt(mean(κ̂²)) / sqrt(var)` over `kappas` for kappa `k`; NaN when `var` is
/// non-positive or fewer than two vectors are pooled.
fn kappa_shrinkage_over(kappas: &[&DVector<f64>], var: f64, k: usize) -> f64 {
    let vals: Vec<f64> = kappas.iter().map(|kv| kv[k]).collect();
    shrinkage_of(&vals, var)
}

/// `1 - sqrt(mean(v²)) / sqrt(var)` over `vals`; NaN when `var` is non-positive or fewer
/// than two values are pooled. The one shrinkage formula of the κ pools, per cell and
/// per level (#1082 PR4).
fn shrinkage_of(vals: &[f64], var: f64) -> f64 {
    let n = vals.len();
    if var <= 0.0 || n < 2 {
        return f64::NAN;
    }
    let ms = vals.iter().map(|v| v.powi(2)).sum::<f64>() / n as f64;
    1.0 - ms.sqrt() / var.sqrt()
}

/// Kappa shrinkage pooled across the informed subject-occasion pairs.
///
/// `1 - sqrt(mean(κ̂²)) / sqrt(omega_iov_kk)` for each kappa k, where the mean
/// runs over every (subject, occasion group) pair that `informed` marks — a group no
/// observation can read has κ̂ = 0 (the prior mode) and would push the shrinkage up
/// while leaving the objective unchanged (#1911). A subject with no informed group
/// contributes nothing. Returns NaN for a given kappa when the corresponding diagonal
/// of `omega_iov` is non-positive or when fewer than two informed pairs remain.
pub(crate) fn compute_kappa_shrinkage(
    kappas_per_subject: &[Vec<DVector<f64>>], informed: &[Vec<bool>], omega_iov: &DMatrix<f64>,
) -> Vec<f64> {
    let n_kappa = omega_iov.nrows();
    if n_kappa == 0 {
        return vec![];
    }
    let all_kappas: Vec<&DVector<f64>> =
        informed_kappas(kappas_per_subject, informed).map(|(_, kv)| kv).collect();
    (0..n_kappa).map(|k| kappa_shrinkage_over(&all_kappas, omega_iov[(k, k)], k)).collect()
}

/// `(shrinkage_kappa, shrinkage_kappa_by_occ)` of a fit over `population`: both pooled
/// over the groups `iov_group_informed` marks, so the console, `format_summary`, the
/// `.fitrx` bundle and `FitResult` all read one informed rule (#1911). A compartment-free
/// `model` carries no state between records, so there only a group's own observations
/// inform it.
pub(crate) fn kappa_shrinkages(
    model: &CompiledModel, population: &Population, kappas_per_subject: &[Vec<DVector<f64>>],
    omega_iov: &DMatrix<f64>,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let informed: Vec<Vec<bool>> = population
        .subjects
        .iter()
        .map(|s| crate::stats::likelihood::iov_group_informed_for(model, s))
        .collect();
    (
        compute_kappa_shrinkage(kappas_per_subject, &informed, omega_iov),
        compute_kappa_shrinkage_by_occ(kappas_per_subject, &informed, omega_iov),
    )
}

/// The per-level κ facts of a fit of a model with nested levels (#1082 PR4), read off
/// the per-cell κ̂ (`kappas_per_subject`, parallel to each subject's cells):
///
/// - `kappa_levels`: each κ's level name, parallel to `kappa_names`;
/// - `by_level`: each level's κ̂ once per group, with the group's labels
///   ([`crate::LevelKappaEbes`]);
/// - `shrinkage`: each κ's shrinkage pooled over the **groups of its own level**, not
///   the cells. A study κ̂ is one value per study, read by every arm; pooled over cells
///   it would be counted once per arm. Only informed groups count (#1911): a group is
///   informed when one of its cells is ([`crate::stats::likelihood::iov_group_informed`]),
///   since every cell of the group reads the same κ.
///
/// `None` for a model without nested levels; a subject without a layout or with a κ̂
/// list of the wrong length contributes nothing.
pub(crate) struct NestedKappaFacts {
    pub(crate) kappa_levels: Vec<String>,
    pub(crate) by_level: Vec<crate::types::LevelKappaEbes>,
    pub(crate) shrinkage: Vec<f64>,
}

pub(crate) fn nested_kappa_facts(
    model: &CompiledModel, population: &Population, kappas_per_subject: &[Vec<DVector<f64>>],
    omega_iov: &DMatrix<f64>,
) -> Option<NestedKappaFacts> {
    use crate::stats::nested_levels::NestedLayout;
    let levels = model.nested_levels()?;
    let kappa_levels: Vec<String> =
        levels.kappa_level.iter().map(|&l| levels.levels[l].name.clone()).collect();
    let mut by_level: Vec<crate::types::LevelKappaEbes> = levels
        .levels
        .iter()
        .enumerate()
        .map(|(l, level)| crate::types::LevelKappaEbes {
            level: level.name.clone(),
            columns: levels.levels[..=l].iter().map(|x| x.column.clone()).collect(),
            kappa_names: (0..model.n_kappa)
                .filter(|&k| levels.kappa_level[k] == l)
                .map(|k| model.kappa_names[k].clone())
                .collect(),
            groups: Vec::with_capacity(population.subjects.len()),
        })
        .collect();
    // Per κ, the informed groups' κ̂ of its level, pooled over subjects.
    let mut pooled: Vec<Vec<f64>> = vec![Vec::new(); model.n_kappa];
    for (i, subj) in population.subjects.iter().enumerate() {
        let cells = kappas_per_subject.get(i);
        let layout =
            NestedLayout::of(model, subj).filter(|n| cells.is_some_and(|c| c.len() == n.n_cells()));
        let (Some(layout), Some(cells)) = (layout, cells) else {
            for entry in &mut by_level {
                entry.groups.push(Vec::new());
            }
            continue;
        };
        let informed = crate::stats::likelihood::iov_group_informed_for(model, subj);
        for (l, entry) in by_level.iter_mut().enumerate() {
            let ks = layout.kappas_at(l);
            let mut group_informed = vec![false; layout.level_count(l)];
            for g in 0..layout.n_cells() {
                if informed.get(g).copied().unwrap_or(true) {
                    group_informed[layout.cell_group(g, l)] = true;
                }
            }
            let groups = layout
                .first_cells(l)
                .into_iter()
                .enumerate()
                .map(|(gi, g)| {
                    let kappa: Vec<f64> = ks.iter().map(|&k| cells[g][k]).collect();
                    if group_informed[gi] {
                        for (&k, &v) in ks.iter().zip(&kappa) {
                            pooled[k].push(v);
                        }
                    }
                    crate::types::LevelGroupEbe { labels: layout.labels(g, l), kappa }
                })
                .collect();
            entry.groups.push(groups);
        }
    }
    let shrinkage =
        (0..model.n_kappa).map(|k| shrinkage_of(&pooled[k], omega_iov[(k, k)])).collect();
    Some(NestedKappaFacts { kappa_levels, by_level, shrinkage })
}

/// Kappa shrinkage broken out by occasion index.
///
/// Returns `shrinkage_by_occ[occ_idx][kappa_idx]` where `occ_idx` is the
/// **0-based position within each subject's own occasion list** — i.e. the
/// order in which distinct OCC values were first encountered in that subject's
/// rows (matching `split_obs_by_occasion`). Only the groups `informed` marks enter a
/// slot, as for [`compute_kappa_shrinkage`]; a slot with fewer than two informed pairs
/// is NaN.
///
/// **Important limitation for unbalanced designs:** `occ_idx` is a position
/// index, *not* the raw OCC column value.  When subjects have different OCC
/// sequences (e.g., a late-entry subject whose data begins at OCC 2), their
/// position 0 maps to OCC 2 while other subjects' position 0 maps to OCC 1.
/// Pooling across position 0 then mixes kappas from different occasions.
/// For unbalanced designs use the pooled `shrinkage_kappa` instead, and
/// interpret per-occasion values only when the OCC column is aligned across
/// all subjects.
///
/// Returns an empty outer vec when fewer than two distinct occasions are present
/// or no kappa parameters exist.
pub(crate) fn compute_kappa_shrinkage_by_occ(
    kappas_per_subject: &[Vec<DVector<f64>>], informed: &[Vec<bool>], omega_iov: &DMatrix<f64>,
) -> Vec<Vec<f64>> {
    let n_kappa = omega_iov.nrows();
    if n_kappa == 0 {
        return vec![];
    }
    // Determine max number of occasions across subjects.
    let n_occ = kappas_per_subject.iter().map(|v| v.len()).max().unwrap_or(0);
    if n_occ < 2 {
        return vec![];
    }
    (0..n_occ)
        .map(|occ_idx| {
            let occ_kappas: Vec<&DVector<f64>> = informed_kappas(kappas_per_subject, informed)
                .filter(|(g, _)| *g == occ_idx)
                .map(|(_, kv)| kv)
                .collect();
            (0..n_kappa).map(|k| kappa_shrinkage_over(&occ_kappas, omega_iov[(k, k)], k)).collect()
        })
        .collect()
}

/// ETA shrinkage: `1 - sqrt(mean(eta_hat_k^2)) / sqrt(omega_kk)` for each random effect k.
///
/// Uses the uncentered second moment with `n` divisor (NONMEM / PsN / Monolix
/// convention), reflecting the population assumption that `E[eta_k] = 0`. This
/// differs from the centered, unbiased sample variance (n-1 divisor) — for small
/// `n` the unbiased form inflates SD by sqrt(n/(n-1)) and routinely produces
/// spurious negative shrinkage even on well-fit models.
pub(crate) fn compute_eta_shrinkage(subjects: &[SubjectResult], omega: &DMatrix<f64>) -> Vec<f64> {
    let n_eta = omega.nrows();
    let n_subj = subjects.len();
    if n_subj < 2 || n_eta == 0 {
        return vec![f64::NAN; n_eta];
    }
    (0..n_eta)
        .map(|k| {
            let omega_var = omega[(k, k)];
            if omega_var <= 0.0 {
                return f64::NAN;
            }
            let omega_sd = omega_var.sqrt();
            let ms = subjects.iter().map(|s| s.eta[k].powi(2)).sum::<f64>() / n_subj as f64;
            1.0 - ms.sqrt() / omega_sd
        })
        .collect()
}

/// EPS shrinkage: `1 - sqrt(mean(IWRES^2))` across all valid (non-NaN) residuals.
///
/// IWRES has model-imposed mean 0 and variance 1, so the uncentered second
/// moment with `n` divisor is the natural estimator (matches NONMEM).
pub(crate) fn compute_eps_shrinkage(subjects: &[SubjectResult]) -> f64 {
    let vals: Vec<f64> =
        subjects.iter().flat_map(|s| s.iwres.iter().copied()).filter(|v| v.is_finite()).collect();
    let n = vals.len();
    if n < 2 {
        return f64::NAN;
    }
    let ms = vals.iter().map(|v| v.powi(2)).sum::<f64>() / n as f64;
    1.0 - ms.sqrt()
}

/// Threshold below which negative `shrinkage_eps` triggers a warning.
///
/// Small negative values are normal sampling noise around 0 on well-fit models
/// (the NONMEM uncentered estimator has a small downward bias when the sample
/// mean of IWRES is non-zero). Past this threshold the residual error model
/// genuinely fails to absorb the residuals at the EBE etas and the user should
/// see it.
const EPS_SHRINKAGE_WARN_THRESHOLD: f64 = -0.05;

/// Build the user-facing warning for notably-negative EPS shrinkage, or
/// `None` if the value is finite and above the threshold (or NaN).
pub(crate) fn eps_shrinkage_warning(shrinkage_eps: f64) -> Option<String> {
    if !shrinkage_eps.is_finite() || shrinkage_eps >= EPS_SHRINKAGE_WARN_THRESHOLD {
        return None;
    }
    Some(format!(
        "EPS shrinkage is notably negative ({:.1}%): mean(IWRES^2) > 1, \
         which means the residual error model does not absorb the residuals \
         at the final EBE etas. Common causes: SAEM converged to a local \
         optimum with under-fit sigma (try `method = [saem, focei]` to polish \
         with FOCEI, or different starts); model misspecification on a subset \
         of subjects; sigma at a bound. Inspect the IWRES distribution in the \
         sdtab.",
        100.0 * shrinkage_eps
    ))
}

/// ETA-shrinkage warning threshold (fraction). 0.30 is the classic
/// Savic & Karlsson (2009) 30% rule of thumb: above it, an EBE-based
/// diagnostic — and the individual estimates of that random effect — are
/// poorly informed by the data (η shrinks toward 0).
const ETA_SHRINKAGE_WARN_THRESHOLD: f64 = 0.30;

/// Indices of the ETAs whose shrinkage meets/exceeds the warning threshold.
/// `shrinkage` is per-ETA shrinkage as a fraction (0..1); non-finite entries
/// are ignored.
pub(crate) fn high_shrinkage_eta_indices(shrinkage: &[f64]) -> Vec<usize> {
    shrinkage
        .iter()
        .enumerate()
        .filter(|(_, &s)| s.is_finite() && s >= ETA_SHRINKAGE_WARN_THRESHOLD)
        .map(|(i, _)| i)
        .collect()
}

/// Label for the `i`-th ETA, falling back to a non-empty `eta_{i}` placeholder
/// when the name is missing — so both the message and the `details` payload
/// stay unambiguous.
fn eta_label(eta_names: &[String], i: usize) -> String {
    eta_names.get(i).cloned().unwrap_or_else(|| format!("eta_{i}"))
}

/// Build the user-facing warning for high ETA shrinkage, or `None` when no ETA
/// exceeds the threshold. `shrinkage` is per-ETA shrinkage as a fraction;
/// `eta_names` labels them in the same order.
pub(crate) fn eta_shrinkage_warning(shrinkage: &[f64], eta_names: &[String]) -> Option<String> {
    let high = high_shrinkage_eta_indices(shrinkage);
    if high.is_empty() {
        return None;
    }
    let list = high
        .iter()
        .map(|&i| format!("{} ({:.0}%)", eta_label(eta_names, i), 100.0 * shrinkage[i]))
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "High ETA shrinkage (\u{2265} {:.0}%): {}. EBE-based diagnostics for these \
         random effects are unreliable and the data poorly inform their individual \
         estimates; consider removing the IIV on the affected parameter(s) or \
         collecting more informative data.",
        100.0 * ETA_SHRINKAGE_WARN_THRESHOLD,
        list
    ))
}

/// Relative tolerance within which a theta estimate counts as sitting on its
/// lower/upper optimizer bound: a fraction of the packed range for a
/// log-packed theta, a fraction of the bound's own magnitude (floored at 1)
/// for an identity-packed one.
const BOUNDARY_REL_TOL: f64 = 1e-3;

/// Which bound a theta estimate is pinned to and the **effective** natural-space
/// bound value the optimizer actually constrains to, or `None` when the estimate
/// is interior.
///
/// A log-packed theta (lower bound `>= 0`) is judged in the optimizer's packed
/// space, so "at" its bound means within a constant factor, not a constant
/// absolute gap. An identity-packed theta (lower bound `< 0`) is judged by
/// its distance to **each bound on that bound's own scale**, never by its
/// position as a fraction of the declared range: the two are the same thing
/// for `(-1, 1)` and very different for the `[covariate_model]` defaults `(-100, 1e6)`,
/// where a range fraction would call every estimate below ~900 "at the lower
/// bound" — which is what every `[covariate_model]` power / exponential θ
/// carries, and what excluded every candidate of the first covsearch run
/// (#1180).
///
/// The floors/caps mirror `compute_bounds` / `pack_params`: a log-packed theta
/// floors its estimate and lower bound at `1e-10` and caps the upper at `1e9`,
/// so the reported bound matches the constraint that was actually active (and
/// agrees with the estimate). Degenerate/non-finite bounds yield `None`.
pub(crate) fn theta_boundary_side(est: f64, lower: f64, upper: f64) -> Option<(&'static str, f64)> {
    use crate::estimation::parameterization::theta_packs_log;
    if !(est.is_finite() && lower.is_finite() && upper.is_finite()) || upper <= lower {
        return None;
    }
    if theta_packs_log(lower) {
        let lo = lower.max(1e-10);
        let hi = upper.min(1e9);
        let (pe, pl, pu) = (est.max(1e-10).pln(), lo.pln(), hi.pln());
        let range = pu - pl;
        if range <= 0.0 {
            return None;
        }
        let frac = (pe - pl) / range;
        if frac <= BOUNDARY_REL_TOL {
            Some(("lower", lo))
        } else if frac >= 1.0 - BOUNDARY_REL_TOL {
            Some(("upper", hi))
        } else {
            None
        }
    } else {
        // The tolerance is a fraction of the bound's magnitude, floored at 1
        // so a bound of zero still has one — and capped by the same fraction
        // of the declared range, so a narrow interval (`(-1e-4, 1e-4)`) keeps
        // its midpoint interior rather than having the floor swallow it.
        let range = upper - lower;
        let near =
            |bound: f64| (est - bound).abs() <= BOUNDARY_REL_TOL * bound.abs().max(1.0).min(range);
        if near(lower) {
            Some(("lower", lower))
        } else if near(upper) {
            Some(("upper", upper))
        } else {
            None
        }
    }
}

/// Free (non-fixed) theta estimates pinned to an optimizer bound, as
/// `(name, estimate, effective_bound, side)` per hit.
fn boundary_estimates(params: &ModelParameters) -> Vec<(String, f64, f64, &'static str)> {
    use crate::estimation::parameterization::theta_guard_is_internal;
    let mut hits = Vec::new();
    for i in 0..params.theta.len() {
        if params.theta_fixed.get(i).copied().unwrap_or(false) {
            continue;
        }
        let est = params.theta[i];
        if let Some((side, bound)) =
            theta_boundary_side(est, params.theta_lower[i], params.theta_upper[i])
        {
            // A log-packed theta whose declared range reaches past ferx's
            // 1e-10 / 1e9 implementation caps did not hit a user bound. Route
            // an actual cap hit to `parameter_at_runaway_guard` instead, where
            // the remediation does not tell the user to relax a bound they
            // never declared (or cannot relax past the internal cap).
            if theta_guard_is_internal(params, i, side) {
                // Internal theta guards exist only on the log-packed path.
                let packed_est = est.max(1e-10).pln();
                let packed_bound = if side == "lower" {
                    params.theta_lower[i].max(1e-10).pln()
                } else {
                    params.theta_upper[i].min(1e9).pln()
                };
                if packed_guard_eq(packed_est, packed_bound) {
                    continue;
                }
            }
            let name =
                params.theta_names.get(i).cloned().unwrap_or_else(|| format!("THETA{}", i + 1));
            hits.push((name, est, bound, side));
        }
    }
    hits
}

/// A free parameter coordinate pinned to one of the internal packed-space
/// guards. `estimate` is the ordinary reporting-scale value, while the packed
/// values identify the literal optimizer guard that was reached.
struct RunawayGuardHit {
    /// The coordinate's position in the packed vector.
    index: usize,
    name: String,
    estimate: f64,
    packed_estimate: f64,
    packed_guard: f64,
    side: &'static str,
    kind: PackedCoordKind,
}

impl RunawayGuardHit {
    /// Whether the estimate *ran away* to a rail rather than *collapsed* to a
    /// floor at zero.
    ///
    /// The side alone does not answer this. Ω / Ω_IOV off-diagonals are the raw
    /// `L[i,j]` bounded symmetrically at ±10, so a correlation coordinate driven
    /// to −10 is the same runaway as its +10 twin and nothing about it collapsed
    /// toward zero. Only the log-packed coordinates (Theta, Ω diagonal, Σ) have a
    /// lower rail that means collapse.
    fn is_runaway(&self) -> bool {
        self.side == "upper" || self.kind == PackedCoordKind::OmegaOffDiagonal
    }

    /// The word carried into both the message and `details.verdict`; the message
    /// token `classify_warning` keys on to recover the severity from a flat
    /// (e.g. multi-start-spliced) string.
    fn verdict(&self) -> &'static str {
        if self.is_runaway() {
            "runaway"
        } else {
            "collapse"
        }
    }
}

/// Tiny packed-space tolerance for an optimizer guard hit. The optimizer may
/// clamp exactly in scaled space, then recover the packed coordinate through
/// `(bound / scale) * scale`; that round-trip can land a few ULPs off the literal
/// guard. This tolerance admits that arithmetic noise without treating a value
/// merely near a wide safety rail as a hit.
const INTERNAL_GUARD_REL_TOL: f64 = 4.0 * f64::EPSILON;

fn packed_guard_eq(estimate: f64, guard: f64) -> bool {
    estimate == guard || (estimate - guard).abs() <= INTERNAL_GUARD_REL_TOL * guard.abs().max(1.0)
}

/// Return the bound reached by a packed coordinate, allowing only the few ULPs
/// introduced by optimizer scaling/unscaling. Degenerate or non-finite bounds
/// are never internal guard hits.
pub(crate) fn packed_guard_side(
    estimate: f64, lower: f64, upper: f64,
) -> Option<(&'static str, f64)> {
    if !estimate.is_finite() || !lower.is_finite() || !upper.is_finite() || lower >= upper {
        return None;
    }
    if packed_guard_eq(estimate, lower) {
        Some(("lower", lower))
    } else if packed_guard_eq(estimate, upper) {
        Some(("upper", upper))
    } else {
        None
    }
}

/// Free coordinates pinned to internal packed-space guards.
///
/// The walk uses the same packing, bounds, names, and FIX mask as the optimizer.
/// THETA coordinates are included only where `compute_bounds` substituted its
/// hidden 1e-10 / 1e9 cap for the declared range; every later coordinate is an
/// internal OMEGA/SIGMA, OMEGA_IOV, or mixture guard.
fn runaway_guard_estimates(params: &ModelParameters) -> Vec<RunawayGuardHit> {
    use crate::estimation::parameterization::theta_guard_is_internal;
    use crate::estimation::parameterization::{
        coordinate_kinds, coordinate_names, coordinate_values, pack_with_bounds, PackedStart,
    };

    let PackedStart {
        packed,
        bounds,
        fixed,
        // #1307's pack-move list is not this caller's object.
        moves: _,
    } = pack_with_bounds(params);
    let names = coordinate_names(params);
    let estimates = coordinate_values(params);
    let kinds = coordinate_kinds(params);
    let end = packed
        .len()
        .min(bounds.lower.len())
        .min(bounds.upper.len())
        .min(names.len())
        .min(estimates.len())
        .min(kinds.len());

    (0..end)
        .filter(|&i| !fixed.get(i).copied().unwrap_or(false))
        .filter_map(|i| {
            packed_guard_side(packed[i], bounds.lower[i], bounds.upper[i]).and_then(
                |(side, packed_guard)| {
                    if i < params.theta.len() && !theta_guard_is_internal(params, i, side) {
                        return None;
                    }
                    Some(RunawayGuardHit {
                        index: i,
                        name: names[i].clone(),
                        estimate: estimates[i],
                        packed_estimate: packed[i],
                        packed_guard,
                        side,
                        kind: kinds[i],
                    })
                },
            )
        })
        .collect()
}

/// The packed coordinates the post-fit guard warning calls a **collapse** — a free
/// coordinate on a log-packed lower rail, a θ only where that floor is ferx's own — with
/// their kinds, for the outer optimizer's floor escape (#2339). The same walk as the
/// warning, so the escape and the warning cannot disagree on which coordinates collapsed.
pub(crate) fn collapsed_coordinates(params: &ModelParameters) -> Vec<(usize, PackedCoordKind)> {
    runaway_guard_estimates(params)
        .into_iter()
        .filter(|h| !h.is_runaway())
        .map(|h| (h.index, h.kind))
        .collect()
}

/// The packed coordinates the covariance step holds at the internal guard (#2797): the
/// [`collapsed_coordinates`] (a lower rail on a log-packed coordinate; a runaway is never
/// held, D1), `[mixture]` per-class overrides included (#2809: listed with their class, so
/// no consumer reads one as the base parameter). Ascending. One walk for the step and for
/// `FitResult::held_at_bound`, so the list and the matrix cannot disagree on which
/// coordinates are held.
pub(crate) fn held_guard_coordinates(params: &ModelParameters) -> Vec<usize> {
    collapsed_coordinates(params).into_iter().map(|(i, _)| i).collect()
}

/// `FitResult::held_at_bound` for the estimate `params` (#2797): the
/// [`HeldReason::ProfiledBound`] levels (`profiled_levels_at_bound`, θ indices) and the
/// [`HeldReason::CollapsedAtGuard`] coordinates ([`held_guard_coordinates`]), in packed
/// order, each with the name and family the estimate table shows it under.
pub(crate) fn held_at_bound_list(
    params: &ModelParameters, profiled_levels_at_bound: &[usize],
) -> Vec<HeldAtBound> {
    use crate::estimation::parameterization::{coordinate_names, packed_segments};
    let segs = packed_segments(params);
    let names = coordinate_names(params);
    let mut out: Vec<HeldAtBound> = profiled_levels_at_bound
        .iter()
        .filter(|&&k| k < params.theta.len())
        .map(|&k| HeldAtBound {
            name: params.theta_names.get(k).cloned().unwrap_or_default(),
            kind: ParameterKind::Theta,
            index: k,
            packed_index: k,
            reason: HeldReason::ProfiledBound,
            class: None,
        })
        .collect();
    for p in held_guard_coordinates(params) {
        if out.iter().any(|h| h.packed_index == p) {
            continue;
        }
        let Some((kind, index, class)) = packed_diagonal_parameter(params, &segs, p) else {
            continue;
        };
        out.push(HeldAtBound {
            name: names.get(p).cloned().unwrap_or_default(),
            kind,
            index,
            packed_index: p,
            reason: HeldReason::CollapsedAtGuard,
            class,
        });
    }
    out.sort_by_key(|h| h.packed_index);
    out
}

/// The `(family, index, class)` a packed coordinate reports under — θ index, Ω diagonal,
/// σ, or κ (Ω_IOV) diagonal — for a θ or a diagonal Ω / Ω_IOV coordinate (a block's packed
/// `L_ii` names `Omega(i)`, D4) or a σ, with `class: None`. A `[mixture]` per-class
/// override (#2809) names the base η or σ it replaces and its 1-based class
/// (`omega(2)` → `Some(2)`); an Ω override is always diagonal (the parser refuses a block
/// one). `None` for an off-diagonal or a ρ, neither of which is ever held.
fn packed_diagonal_parameter(
    params: &ModelParameters, segs: &crate::estimation::parameterization::PackedSegments, p: usize,
) -> Option<(ParameterKind, usize, Option<usize>)> {
    use crate::estimation::parameterization::lower_tri_iter;
    let diag_of = |om: &crate::types::OmegaMatrix, off: usize| {
        lower_tri_iter(om.dim(), om.diagonal).nth(off).and_then(|(i, j)| (i == j).then_some(i))
    };
    if p < segs.omega_start() {
        Some((ParameterKind::Theta, p, None))
    } else if p < segs.sigma_start() {
        diag_of(&params.omega, p - segs.omega_start()).map(|i| (ParameterKind::Omega, i, None))
    } else if p < segs.iov_start() {
        Some((ParameterKind::Sigma, p - segs.sigma_start(), None))
    } else if p < segs.mixture_omega_start() {
        let iov = params.omega_iov.as_ref()?;
        diag_of(iov, p - segs.iov_start()).map(|i| (ParameterKind::Kappa, i, None))
    } else if p < segs.mixture_sigma_start() {
        let mix = params.mixture.as_ref()?;
        let &(c, e) = mix.omega_override_addr.get(p - segs.mixture_omega_start())?;
        Some((ParameterKind::Omega, e, Some(c + 1)))
    } else if p < segs.rho_start() {
        let mix = params.mixture.as_ref()?;
        let &(c, s) = mix.sigma_override_addr.get(p - segs.mixture_sigma_start())?;
        Some((ParameterKind::Sigma, s, Some(c + 1)))
    } else {
        None
    }
}

/// Construct a fit-end [`WarningEntry`] with the invariant fields every native
/// emitter shares (`severity: Warning`, `source_method: None`), varying only
/// `category`, `message`, and `details`.
fn warning_entry(
    category: WarningCode, message: String, details: Option<serde_json::Value>,
) -> WarningEntry {
    warning_entry_with_severity(WarningSeverity::Warning, category, message, details)
}

/// [`warning_entry`] for the emitters whose severity depends on what they found.
fn warning_entry_with_severity(
    severity: WarningSeverity, category: WarningCode, message: String,
    details: Option<serde_json::Value>,
) -> WarningEntry {
    WarningEntry { severity, category, message, source_method: None, details }
}

/// The `[odes]` RHS-route note (#2681) as a fit warning, once per fit: informational,
/// with the construct that kept the interpreter (or why no native code) in `details`.
/// `None` for a model with no `[odes]` block or one whose RHS runs as native code.
pub(crate) fn ode_rhs_route_warning(model: &CompiledModel) -> Option<(String, WarningEntry)> {
    let (_, msg, details) = model.ode_spec.as_ref()?.rhs_program.as_ref()?.route_note()?;
    let entry = warning_entry_with_severity(
        WarningSeverity::Info,
        WarningCode::OdeRhsRoute,
        msg.clone(),
        Some(details),
    );
    Some((msg, entry))
}

/// The fit's subjects whose compiled plan failed at runtime and so took finite-difference
/// derivatives (`W_PLAN_FD_FALLBACK`, #2786), counted from what ran: in theory never, so the
/// message asks for a report. `None` when every plan held.
pub(crate) fn plan_fd_fallback_warning(
    counts: &crate::parser::model_parser::rhs_regcode::kernel_jit::PlanFailureCounts, n: usize,
) -> (String, WarningEntry) {
    let (k, why) = (counts.any, &counts.why);
    let msg = format!(
        "W_PLAN_FD_FALLBACK: {k} of {n} subjects fell back to finite-difference derivatives \
         because their compiled plan failed ({why}); results are correct but slower — please \
         report this as a bug."
    );
    let details = serde_json::json!({ "n_subjects": k, "n_total": n, "reason": why });
    (msg.clone(), warning_entry(WarningCode::GradientFallback, msg, Some(details)))
}

/// A standalone post-fit step's (`run_covariance`, `run_sir`) own plan failures, over a clone of
/// an earlier fit's result. The incoming fit's route labels and its `W_PLAN_FD_FALLBACK` describe
/// how *its estimation* computed gradients, which this step did not rerun: they are kept as they
/// are. A step whose own plans failed adds one more warning naming the step (`step`: "the
/// covariance step"), replacing the one an earlier call of the same step left. Called while the
/// call's [`register`](crate::parser::model_parser::rhs_regcode::kernel_jit::register) guard is
/// alive, since the failures leave with the scope.
pub(crate) fn refresh_plan_fd_fallback(
    model: &CompiledModel, population: &Population, step: &str, out: &mut FitResult,
) {
    let tag = format!("W_PLAN_FD_FALLBACK ({step}):");
    out.warnings.retain(|w| !w.starts_with(&tag));
    out.warnings_structured.retain(|e| !e.message.starts_with(&tag));
    let Some(c) = crate::parser::model_parser::rhs_regcode::kernel_jit::plan_failure_counts(
        model,
        &population.subjects,
    ) else {
        return;
    };
    let (n, why) = (population.subjects.len(), &c.why);
    let msg = format!(
        "{tag} {} of {n} subjects fell back to finite-difference derivatives in {step} because \
         their compiled plan failed ({why}); the estimation's gradient routes above are \
         unchanged; results are correct but slower — please report this as a bug.",
        c.any
    );
    let details = serde_json::json!({
        "step": step, "n_subjects": c.any, "n_total": n, "reason": why
    });
    out.warnings.push(msg.clone());
    out.warnings_structured.push(warning_entry(WarningCode::GradientFallback, msg, Some(details)));
}

/// Report `counts` (`None`: no plan failed) on `out`: the warning, and each route's label from
/// its own count — a θ-only failure is the outer gradient's alone, a covariance-step one
/// neither's. The labels restart from the base route they were rewritten from, so a result that
/// already carries a rewritten label (an earlier fit's) reads what these counts say and
/// nothing else. The one place the warning and the labels are made from the same counts.
pub(crate) fn apply_plan_failures(
    out: &mut FitResult,
    counts: Option<&crate::parser::model_parser::rhs_regcode::kernel_jit::PlanFailureCounts>,
    n: usize,
) {
    let (inner, outer) = counts.map_or((0, 0), |c| (c.inner, c.outer));
    out.gradient_method_inner =
        plan_fallback_label(&plan_fallback_base(&out.gradient_method_inner), inner, n);
    out.gradient_method_outer =
        plan_fallback_label(&plan_fallback_base(&out.gradient_method_outer), outer, n);
    if let Some(c) = counts {
        let (msg, entry) = plan_fd_fallback_warning(c, n);
        out.warnings.push(msg);
        out.warnings_structured.push(entry);
    }
}

/// The route label [`plan_fallback_label`] rewrote `label` from: `analytic` for either of its
/// forms (it rewrites only an analytic route), `label` itself otherwise.
fn plan_fallback_base(label: &str) -> String {
    if label == PLAN_FAILED_ALL_FD || label.starts_with("analytic ×") {
        crate::build_info::GradientMethodKind::Analytic.as_str().to_string()
    } else {
        label.to_string()
    }
}

const PLAN_FAILED_ALL_FD: &str = "finite differences (compiled plan failed)";

/// The route label of a fit with `k` of `n` subjects on finite differences because their
/// plans failed (#2949): `label` unchanged for `k = 0` or for a label that is not the analytic
/// route (`N/A`, or `finite differences` already: no plan fed that gradient, so none failed
/// it); every subject on FD reads `finite differences (compiled plan failed)`; a split reads
/// like the banner's, `analytic ×a, FD ×k`.
pub(crate) fn plan_fallback_label(label: &str, k: usize, n: usize) -> String {
    if k == 0 || !crate::build_info::is_analytic_label(label) {
        label.to_string()
    } else if k >= n {
        PLAN_FAILED_ALL_FD.to_string()
    } else {
        format!("analytic ×{}, FD ×{k}", n - k)
    }
}

/// Shared scaffold for the list-style fit-end warnings: given a set of `hits`,
/// return `None` when empty, otherwise join a human `list` string (`line` per
/// hit), format the message (`msg` over the joined list), build the structured
/// `details`, and wrap it in a [`WarningEntry`] as `Some((message, entry))`.
fn list_warning<H>(
    hits: Vec<H>, category: WarningCode, line: impl Fn(&H) -> String, msg: impl Fn(&str) -> String,
    details: impl Fn(&[H]) -> serde_json::Value,
) -> Option<(String, WarningEntry)> {
    if hits.is_empty() {
        return None;
    }
    let list = hits.iter().map(|h| line(h)).collect::<Vec<_>>().join(", ");
    let msg = msg(&list);
    let entry = warning_entry(category, msg.clone(), Some(details(&hits)));
    Some((msg, entry))
}

/// The `[covariate_model]` relation table echoed on [`FitResult`] (#1111),
/// with each relation's θ estimate and standard error joined on.
///
/// This is what an SCM harness or an agent reads back after a fit: the
/// covariate model that ran, the constants it resolved to, and the effect
/// sizes. Without it the caller would have to re-derive which θ belongs to
/// which relation by parsing θ names — exactly the string surgery this block
/// exists to remove.
pub(crate) fn covariate_relation_estimates(
    model: &crate::types::CompiledModel, theta_names: &[String], theta: &[f64],
    se_theta: Option<&Vec<f64>>, theta_fixed: &[bool],
) -> Vec<crate::types::CovariateRelationEstimate> {
    let Some(spec) = model.covariate_model.as_ref() else {
        return Vec::new();
    };
    spec.relations
        .iter()
        .map(|rel| crate::types::CovariateRelationEstimate {
            parameter: rel.parameter.clone(),
            covariate: rel.covariate.clone(),
            form: rel.form.label().to_string(),
            center_source: rel.center.map(|c| c.label()),
            center: rel.resolved_center,
            expression: match &rel.form {
                crate::types::CovariateForm::Expr(text) => Some(text.clone()),
                _ => None,
            },
            thetas: rel
                .thetas
                .iter()
                .map(|t| {
                    let idx = theta_names.iter().position(|n| *n == t.name);
                    let fixed = idx.is_some_and(|i| theta_fixed.get(i).copied().unwrap_or(false));
                    crate::types::CovariateThetaEstimate {
                        name: t.name.clone(),
                        estimate: idx.and_then(|i| theta.get(i).copied()).unwrap_or(t.init),
                        // A FIXed θ has no standard error to report, and a fit
                        // with no covariance step has none for any θ.
                        se: if fixed {
                            None
                        } else {
                            idx.and_then(|i| se_theta.and_then(|se| se.get(i).copied()))
                        },
                        fixed,
                        level: t.level,
                    }
                })
                .collect(),
        })
        .collect()
}

/// Build the human message + native structured entry (with `details`) for
/// theta estimates pinned to an optimizer bound, or `None` when none are.
pub(crate) fn boundary_estimate_warning(
    params: &ModelParameters,
) -> Option<(String, WarningEntry)> {
    list_warning(
        boundary_estimates(params),
        WarningCode::BoundaryEstimate,
        |(name, est, _bound, side)| format!("{name} ({est:.4} at {side} bound)"),
        |list| {
            format!(
                "Parameter estimate(s) pinned to an optimizer bound: {list}. This often \
                 indicates non-identifiability or a too-tight bound; inspect the affected \
                 parameter(s) and consider relaxing the bound or simplifying the model."
            )
        },
        |hits| {
            let params_json: Vec<serde_json::Value> = hits
                .iter()
                .map(|(name, est, bound, side)| {
                    serde_json::json!({
                        "parameter": name,
                        "estimate": est,
                        "bound": bound,
                        "side": side,
                    })
                })
                .collect();
            serde_json::json!({ "parameters": params_json })
        },
    )
}

/// The warning for profiled levels the bounded profile solve ended on a declared bound
/// (#2112), from `hits` as [`crate::estimation::profile::ProfileLayout::at_bound`] lists
/// them, or `None` when there are none. `BoundaryEstimate`, so every consumer of a
/// boundary estimate (`estimate_near_boundary`, bootstrap's skip, strict mode) reads it
/// unchanged; [`boundary_estimate_warning`] never sees these levels, whose template box
/// is open.
///
/// It names the free coefficient only: a sum-to-zero dependent level has no bound and is
/// not held. Not "optimizer bound": the box is the profile solve's, not NLopt's.
///
/// `with_se`: the covariance step produced a matrix, which held these levels at their
/// bounds; the warning then says what that does to the standard errors.
pub(crate) fn profiled_bound_warning(
    theta_names: &[String], hits: &[(usize, f64, bool)], with_se: bool,
) -> Option<(String, WarningEntry)> {
    list_warning(
        hits.to_vec(),
        WarningCode::BoundaryEstimate,
        |&(k, est, upper)| {
            let side = if upper { "upper" } else { "lower" };
            format!("{} ({est:.4} at {side} bound)", theta_names[k])
        },
        |list| {
            let se = if with_se {
                " Their standard errors are not available; the other estimates' standard \
                 errors are computed with them held at the bound."
            } else {
                ""
            };
            format!(
                "{PROFILED_BOUND_PREFIX} {list}. The profile solve holds each at its bound. \
                 This often indicates non-identifiability or a too-tight bound; inspect the \
                 affected level(s) and consider relaxing the bound.{se}"
            )
        },
        |hits| {
            let params_json: Vec<serde_json::Value> = hits
                .iter()
                .map(|&(k, est, upper)| {
                    serde_json::json!({
                        "parameter": theta_names[k],
                        "estimate": est,
                        "bound": est,
                        "side": if upper { "upper" } else { "lower" },
                    })
                })
                .collect();
            serde_json::json!({ "parameters": params_json })
        },
    )
}

/// The opening of [`profiled_bound_warning`]'s text, by which a refresh finds the copy it
/// replaces.
const PROFILED_BOUND_PREFIX: &str = "Profiled level(s) on a declared bound:";

/// The profiled levels `params` sets on their block's declared box (#2112), as
/// `FitResult.profiled_levels_at_bound` lists them (θ indices, ascending), with their
/// at-bound warning ([`profiled_bound_warning`]; `with_se`: the covariance step produced a
/// matrix). The covariance step holds exactly these levels, derived from the same
/// `(θ̂, box)`, so `fit()` and `run_covariance` both report them through here.
pub(crate) fn profiled_bound_report(
    model: &crate::types::CompiledModel, population: &crate::types::Population,
    params: &crate::types::ModelParameters, with_se: bool,
) -> (Vec<usize>, Option<(String, WarningEntry)>) {
    let hits = crate::estimation::profile::ProfileLayout::build(model, population, params)
        .map(|layout| layout.at_bound(&params.theta))
        .unwrap_or_default();
    (sorted_indices(&hits), profiled_bound_warning(&params.theta_names, &hits, with_se))
}

/// `run_covariance`'s refresh of the at-bound report on a re-run step: the incoming fit's
/// field and at-bound warning describe a step this call replaced — one run without the
/// step, a bundle saved before the field existed, or estimates the step's re-solve moved
/// onto a bound — so both are rebuilt and the old warning dropped. From `held`, the levels
/// the step itself held (`ProfileCtx::covariance_at_estimate`), when it got that far;
/// otherwise from `params`, as [`profiled_bound_report`] reads the fit's estimates.
pub(crate) fn refresh_profiled_bound_report(
    model: &crate::types::CompiledModel, population: &crate::types::Population,
    params: &crate::types::ModelParameters, held: Option<Vec<(usize, f64, bool)>>,
    result: &mut FitResult,
) {
    // The stale entry in `warnings_structured` goes with its message: `run_covariance`
    // rebuilds the structured list from `warnings` (`rebuild_warnings_structured`).
    result.warnings.retain(|w| !w.starts_with(PROFILED_BOUND_PREFIX));
    let with_se = result.covariance_matrix.is_some();
    let (held, warning) = match held {
        Some(hits) => {
            (sorted_indices(&hits), profiled_bound_warning(&params.theta_names, &hits, with_se))
        }
        None => profiled_bound_report(model, population, params, with_se),
    };
    if let Some((msg, entry)) = warning {
        result.warnings.push(msg);
        result.warnings_structured.push(entry);
    }
    result.profiled_levels_at_bound = held;
}

/// `FitResult::held_at_bound` and what follows from it (#2797), for the estimate `params`
/// and the matrix already in `result`: the list (from `result.profiled_levels_at_bound`,
/// final by now), and a `0.0` in `se_*` for each collapse the step held, as for a FIX
/// parameter (a block's held `L_ii` would otherwise leave `Ω_ii` the SE of its free
/// `L_ij` alone). One place for `fit()` and `run_covariance`, so both report the same.
pub(crate) fn apply_held_at_bound(params: &ModelParameters, result: &mut FitResult) {
    result.held_at_bound = held_at_bound_list(params, &result.profiled_levels_at_bound);
    let cov = result.covariance_matrix.clone();
    for h in &result.held_at_bound {
        if h.reason != HeldReason::CollapsedAtGuard || !step_held(cov.as_ref(), h.packed_index) {
            continue;
        }
        // A `[mixture]` override's slot is `se_mixture_overrides` (#2833), already `0.0`:
        // the step left its covariance row zero. Its `(kind, index)` names the base
        // parameter, whose SE it must not touch (#2809).
        if h.class.is_some() {
            continue;
        }
        // `se_omega` of a block Ω is its whole lower triangle, so the held variance's slot
        // is read off the layout, not the ETA index (#2812 review r1 #1); `se_kappa` is one
        // per κ whatever the block structure, as are `se_theta` and `se_sigma`.
        let n_eta = result.omega.nrows();
        let (se, slot) = match h.kind {
            ParameterKind::Theta => (result.se_theta.as_mut(), Some(h.index)),
            ParameterKind::Omega => {
                let len = result.se_omega.as_ref().map_or(0, Vec::len);
                (
                    result.se_omega.as_mut(),
                    crate::types::omega_se_slot(len, n_eta, h.index, h.index),
                )
            }
            ParameterKind::Sigma => (result.se_sigma.as_mut(), Some(h.index)),
            ParameterKind::Kappa => (result.se_kappa.as_mut(), Some(h.index)),
        };
        if let Some(v) = se.zip(slot).and_then(|(se, k)| se.get_mut(k)) {
            *v = 0.0;
        }
    }
}

/// `run_covariance`'s refresh of the guard warning and `held_at_bound` (#2797): a re-run
/// step can hold a collapse the incoming fit's did not, or fail where it succeeded, so the
/// sentence about the standard errors is rebuilt from this step's matrix, and the old
/// copy dropped. `converged` is not revisited: a runaway demoted it in `fit()` already,
/// and this call never promotes.
pub(crate) fn refresh_held_at_bound_report(params: &ModelParameters, result: &mut FitResult) {
    result.warnings.retain(|w| !w.contains(RUNAWAY_GUARD_PREFIX));
    let mut ignored = result.converged;
    if let Some((msg, entry)) =
        runaway_guard_warning_for(&mut ignored, params, result.covariance_matrix.as_ref())
    {
        result.warnings.push(msg);
        result.warnings_structured.push(entry);
    }
    apply_held_at_bound(params, result);
}

/// `run_covariance`'s report of the profiled levels its step ran at (#2419). Handed level
/// estimates that are not the profile solve's β̂ at the other estimates (edited after the
/// fit), the step's re-solve moves them and computes its matrix there. The re-solved `levels` (`(θ index, value)`, from
/// [`crate::estimation::profile::ResolvedLevels`]) are written into `params.theta`, from
/// which the caller reports the estimates and their SEs (the delta method reads them), so
/// the estimates, the matrix, the SEs and the at-bound report all describe one point; the
/// returned warning says they moved and by how much. `None`, `params` untouched, when no
/// level moved by a bit: a replay of the fit's own β̂ stays bit-identical.
///
/// Writing them, rather than only warning, is what keeps a held level's `estimate` equal
/// to its `at_bound` value. The objective and the EBEs are not recomputed, and the warning
/// says that too. `with_matrix`: the step produced a matrix.
pub(crate) fn report_resolved_levels(
    levels: &[(usize, f64)], params: &mut crate::types::ModelParameters, with_matrix: bool,
) -> Option<String> {
    let moved: Vec<(usize, f64, f64)> = levels
        .iter()
        .filter(|&&(k, v)| params.theta[k].to_bits() != v.to_bits())
        .map(|&(k, v)| (k, params.theta[k], v))
        .collect();
    let &(k, from, to) =
        moved.iter().max_by(|a, b| (a.2 - a.1).abs().total_cmp(&(b.2 - b.1).abs()))?;
    for &(k, _, v) in &moved {
        params.theta[k] = v;
    }
    let at = if with_matrix {
        "The reported estimates are these re-solved levels, the point the covariance matrix \
         and the standard errors are computed at."
    } else {
        "The reported estimates are these re-solved levels; the covariance step failed there \
         and reports no standard errors."
    };
    Some(format!(
        "W_COV_PROFILED_LEVELS_RESOLVED: the covariance step re-profiled {} of the {} \
         profiled levels away from the estimates run_covariance was handed; the largest move \
         is {}, from {from:.6} to {to:.6} ({:+.2e}). {at} The objective function value and \
         the EBEs are still the incoming fit's.",
        moved.len(),
        levels.len(),
        params.theta_names[k],
        to - from,
    ))
}

/// The θ indices of `hits`, ascending: `FitResult.profiled_levels_at_bound`'s order.
fn sorted_indices(hits: &[(usize, f64, bool)]) -> Vec<usize> {
    let mut held: Vec<usize> = hits.iter().map(|&(k, _, _)| k).collect();
    held.sort_unstable();
    held
}

/// **The user-facing half of #1303's gate.** Demote `converged` when the OFV
/// `fit()` is about to publish is not a reportable objective, and build the
/// typed warning saying why — `None` when the objective is sound.
///
/// This is not a second copy of the estimators' gate; it is the same
/// [`gate_converged_on_objective`](crate::estimation::outer_optimizer::gate_converged_on_objective)
/// applied to a *different number*. Each estimator gates the objective **it**
/// reports (`OuterResult::ofv`, the clean −2 log L); `FitResult::ofv` is
/// `ofv_data + ofv_prior`, and the parameter-prior penalty (#254) is evaluated
/// here, after the last optimizer has returned. So a finite −2 log L plus a
/// non-finite penalty — a prior whose density is zero at the estimate, an
/// overflowing log-normal prior on a runaway θ — produces a `FitResult` whose
/// published `ofv` no estimator ever saw. The chained case is the same shape:
/// `method = [vi, focei]` reports the last stage's objective, and a multi-start
/// splice re-homes warnings across runs.
///
/// Severity is [`WarningSeverity::Critical`] and the code is
/// [`WarningCode::Convergence`], matching the other verdict-demoting warnings
/// (`W_VI_BAD_BASIN`, the runaway-guard hit): every quantity derived from the
/// objective — OFV, AIC, BIC, the standard errors, any likelihood-ratio test —
/// is meaningless, so this is not an advisory.
///
/// **Why a warning and not an `Err`** (the question #1303 asks to decide): the
/// diagnostics a user needs to *find* the bad subject all live on the
/// `FitResult` this would throw away — `W_ODE_SOLVER_DIAGNOSTICS`' abandoned-walk
/// count (#1296), the per-subject sdtab rows, the EBEs that show which subject
/// diverged. An `Err(String)` carries one line of prose and deletes the rest.
/// Nor is the sentinel case an error in any useful sense: a repelled fit has
/// real, finite parameter estimates and is exactly the "scored but rejected"
/// candidate `ferx-search`'s model-space search expects from
/// [`crate::model_selection::Strictness::require_converged`] — turning it into
/// an exception would abort a search instead of stepping past one candidate.
/// The place to *error* on this population is the front door, where
/// `check_model_data` can name the offending record before a fit is paid for
/// (#1235/#1286 own that); a back-door `Err` after four outer iterations tells
/// the user strictly less. So: the boolean carries the verdict, the warning
/// carries the reason, and `Err` stays for inputs that can be rejected up front.
pub(crate) fn nonfinite_objective_warning(
    converged: &mut bool, ofv: f64, method: EstimationMethod, options: &FitOptions,
) -> Option<(String, WarningEntry)> {
    if crate::estimation::outer_optimizer::publishes_no_objective(method, options) {
        return None;
    }
    let msg = crate::estimation::outer_optimizer::gate_converged_on_objective(converged, ofv)?;
    let details = serde_json::json!({
        "ofv": json_value(ofv),
        "reason": crate::estimation::outer_optimizer::nonfinite_objective_reason(ofv),
        "divergence_cutoff": crate::estimation::outer_policy::DIVERGENCE_OFV,
        "method": method.label(),
    });
    let entry = warning_entry_with_severity(
        WarningSeverity::Critical,
        WarningCode::Convergence,
        msg.clone(),
        Some(details),
    );
    Some((msg, entry))
}

/// Demote a fit whose importance-sampling marginal shows the run failed, and say
/// which way (#2652).
///
/// `ofv` is not the number at stake here. Under IMP / IMPMAP it is a Laplace pass, so
/// `nonfinite_objective_warning` never saw the two fits this exists for: cefepime with
/// a marginal of `inf` (before #2651), and cefepime with a marginal of 13,354.7 (Linux,
/// before #2650) against NONMEM's 4282.9. Both reported `converged: true`.
///
/// * **Unusable marginal.** The same two rules as
///   `impmap::gate_converged_on_mcem_objective`. This arm also covers an
///   `imp_eval_only` readout, where the estimates are another stage's: the fit still
///   publishes a marginal it cannot stand behind.
/// * **Risen marginal.** See `impmap::mcem_objective_rise`. `lowest` is `None` when
///   no MCEM stage produced the reported estimates, so this arm needs an estimating
///   IMP / IMPMAP stage.
///
/// `marginal` is `None` when no marginal was published, which leaves the verdict alone:
/// an estimating stage whose marginal pass was skipped is not checked for a rise.
pub(crate) fn mcem_marginal_warning(
    converged: &mut bool, marginal: Option<f64>, lowest: Option<f64>, n_obs: usize,
) -> Option<(String, WarningEntry)> {
    use crate::estimation::impmap::{
        mcem_objective_rise, objective_converged, MCEM_RISE_TOLERANCE,
    };
    use crate::estimation::outer_optimizer::{nonfinite_objective_reason, ofv_is_valid};
    let marginal = marginal?;
    let (msg, details) = if !(ofv_is_valid(marginal) && objective_converged(marginal)) {
        let reason = nonfinite_objective_reason(marginal);
        let msg = format!(
            "{NONFINITE_MARGINAL_TOKEN}: the importance-sampling marginal −2 log L at the final \
             estimates is {reason} ({marginal:?}), so the fit is reported converged: false."
        );
        let details = serde_json::json!({
            "marginal": json_value(marginal),
            "reason": reason,
        });
        (msg, details)
    } else {
        let lowest = lowest?;
        let rise = mcem_objective_rise(marginal, lowest, n_obs)?;
        let msg = format!(
            "{MCEM_OBJECTIVE_ROSE_TOKEN}: the importance-sampling marginal −2 log L at the final \
             estimates ({marginal:.4}) is {rise:.4} above the lowest value the iterations \
             reached ({lowest:.4}), so the fit is reported converged: false. An EM iteration \
             should not raise the objective, so the run left that point and did not return."
        );
        let details = serde_json::json!({
            "marginal": marginal,
            "lowest_iteration_objective": lowest,
            "rise": rise,
            "tolerance": MCEM_RISE_TOLERANCE,
        });
        (msg, details)
    };
    *converged = false;
    let entry = warning_entry_with_severity(
        WarningSeverity::Critical,
        WarningCode::Convergence,
        msg.clone(),
        Some(details),
    );
    Some((msg, entry))
}

/// Demote a fit whose IMP / IMPMAP objective had not settled when the iteration limit
/// stopped it, and say which way (#2686). See `impmap::McemObjectiveTrail::settling`.
///
/// `trail` is `None` when no MCEM stage produced the estimates. `marginal` is `None`
/// when no marginal was published, which leaves only the falling-floor test.
///
/// A run too short to test keeps its verdict, and hears that the verdict then only says
/// the run did not diverge. A run long enough whose trace cannot be read is demoted:
/// nothing in it shows the run settled.
pub(crate) fn mcem_settling_warning(
    converged: &mut bool, trail: Option<&crate::estimation::impmap::McemObjectiveTrail>,
    marginal: Option<crate::estimation::impmap::FinalMarginal>,
) -> Option<(String, WarningEntry)> {
    use crate::estimation::impmap::{McemSettling, MCEM_SETTLE_MIN_WINDOW};
    let trail = trail?;
    let label = &trail.label;
    let n = trail.objectives.len();
    let (severity, msg, details) = match trail.settling(marginal) {
        McemSettling::Settled => return None,
        McemSettling::TooShort => {
            let needed = 3 * MCEM_SETTLE_MIN_WINDOW;
            let msg = format!(
                "{MCEM_SETTLING_UNTESTED_TOKEN}: {label}: {n} iteration(s) are too few to test \
                 whether the objective settled, so `converged` only says the run did not \
                 diverge. The test needs `{}` of at least {needed}.",
                trail.iterations_option
            );
            let details = serde_json::json!({ "iterations": n, "needed": needed });
            (WarningSeverity::Warning, msg, details)
        }
        McemSettling::Unusable { window, usable } => {
            *converged = false;
            let msg = format!(
                "{MCEM_NOT_SETTLED_TOKEN}: {label}: the run's objective trace cannot be read, \
                 so the fit is reported converged: false. One of its last two windows of \
                 {window} iterations has only {usable} finite value(s) of objective or \
                 Monte-Carlo SE, and reading a window takes {MCEM_SETTLE_MIN_WINDOW}. Those \
                 iterations produced no usable likelihood, so find out why before relying on \
                 the estimates."
            );
            let details = serde_json::json!({
                "reason": "unusable_trace",
                "window": window,
                "usable": usable,
                "needed": MCEM_SETTLE_MIN_WINDOW,
            });
            (WarningSeverity::Critical, msg, details)
        }
        McemSettling::Falling { window, previous_floor, floor, previous_mc_se, mc_se } => {
            *converged = false;
            let msg = format!(
                "{MCEM_NOT_SETTLED_TOKEN}: {label}: the objective was still falling when the \
                 run reached its limit of {n} iterations, so the fit is reported converged: \
                 false. Its floor fell from {previous_floor:.2} to {floor:.2} over the last \
                 two windows of {window} iterations (Monte-Carlo SEs {previous_mc_se:.2} and \
                 {mc_se:.2}), so the estimates are likely short of the optimum. Raise `{}`.",
                trail.iterations_option
            );
            let details = serde_json::json!({
                "reason": "falling",
                "window": window,
                "previous_floor": previous_floor,
                "floor": floor,
                "previous_mc_se": previous_mc_se,
                "mc_se": mc_se,
            });
            (WarningSeverity::Critical, msg, details)
        }
        McemSettling::AboveMarginal { window, floor, marginal, mc_se } => {
            *converged = false;
            let msg = format!(
                "{MCEM_NOT_SETTLED_TOKEN}: {label}: the iteration objective stayed well above \
                 the final marginal, so the fit is reported converged: false. Over the last \
                 {window} iterations its floor was {floor:.2} (Monte-Carlo SE {mc_se:.2}) \
                 against a marginal of {:.2} (SE {:.2}), so the iterations were not sampling \
                 the posterior well and the estimates may be short of the optimum. Raise `{}`, \
                 use a heavy-tailed proposal (`{}`), or chain a FOCE/FOCEI stage first.",
                marginal.value, marginal.mc_se, trail.samples_option, trail.proposal_option
            );
            let details = serde_json::json!({
                "reason": "above_marginal",
                "window": window,
                "floor": floor,
                "marginal": marginal.value,
                "marginal_mc_se": marginal.mc_se,
                "mc_se": mc_se,
            });
            (WarningSeverity::Critical, msg, details)
        }
    };
    let entry =
        warning_entry_with_severity(severity, WarningCode::Convergence, msg.clone(), Some(details));
    Some((msg, entry))
}

/// Stable token of [`mcem_settling_warning`]'s demoting arms.
pub(crate) const MCEM_NOT_SETTLED_TOKEN: &str = "W_MCEM_NOT_SETTLED";

/// Stable token of [`mcem_settling_warning`]'s note on a run too short to test.
pub(crate) const MCEM_SETTLING_UNTESTED_TOKEN: &str = "W_MCEM_SETTLING_UNTESTED";

/// Stable token of [`mcem_marginal_warning`]'s unusable-marginal arm.
pub(crate) const NONFINITE_MARGINAL_TOKEN: &str = "W_NONFINITE_MARGINAL";

/// Stable token of [`mcem_marginal_warning`]'s risen-marginal arm.
pub(crate) const MCEM_OBJECTIVE_ROSE_TOKEN: &str = "W_MCEM_OBJECTIVE_ROSE";

/// How many subjects `W_NONFINITE_OBJECTIVE`'s message names before it says "and N
/// more"; the `details` payload lists every one (#2038).
pub(crate) const NONFINITE_SUBJECTS_NAMED: usize = 10;

/// How closely the subjects' contributions (non-finite ones at the estimator's
/// `2·1e20` clamp) plus the prior must add up to the gated objective, relative to it,
/// before [`name_nonfinite_subjects`] rereads the label from them (#2265). It tells
/// "these subjects are this objective" apart from "the objective was evaluated at
/// another point".
///
/// Measured on macOS arm64, `|clamped_total − ofv| / ofv` at the reread of a real
/// `fit()` is **exactly 0**, under FOCEI and FOCE, at `1.44e20` (#2265's unclamped subject) and at
/// `1.5e14` with a parameter prior of `72.4` / `2.83` folded in, where one ulp is
/// `0.03`, so the prior is visible in the sum
/// (`api::nonfinite_objective_tests::a_fit_rereads_an_unclamped_subject_past_1e20_as_too_large`).
/// The subjects and the prior *are* the objective, so the agreement is an identity, and
/// the bound only has to cover summation order: at most `n·ε`, `1.1e-10` at a million
/// subjects. `1e-9` keeps 10× over that. The reread runs only past the `1e14` cutoff,
/// so the bound is also at least `1e5` in absolute terms, beyond any difference between
/// two scorings of an objective of ordinary size. The other side is far away: L1's
/// "another point" row, `1.44e20` under `2e20`, is 28% out.
///
/// It was `1e-2`, which also accepted unclamped subjects summing to `1.99e20` under an
/// objective clamped at `2e20`, 0.5% out, and relabelled that objective "too large".
/// L1 brackets the value from both sides: a `1e-10` gap rereads, and a 0.5% gap does
/// not. A miss costs only the reread: the label stays the total's reading.
pub(crate) const REREAD_AGREEMENT: f64 = 1e-9;

/// One separately scored part of a subject's objective contribution (#2267): a
/// non-Gaussian data term at `η̂`, or the IOV marginal's refusal of FREM rows. `nll` is
/// the raw value, not the OFV-scale `2·` the contribution carries.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ContributionTerm {
    pub(crate) name: String,
    pub(crate) nll: f64,
}

/// What `SubjectResult::ofv_contribution` is, relative to the objective
/// `W_NONFINITE_OBJECTIVE` gated (#2267).
///
/// `compute_subject_results` scores a quadrature objective — `laplace` at any `n_agq`,
/// `focei` with `n_agq > 1`, an `agq_eval_only` readout included — with its own term
/// (`agq_subject_term`, #3149), and every other one with the post-hoc FOCE or FOCEI
/// marginal (`foce_subject_nll_cov` / the IOV form), under the fitted class for a
/// mixture. The published objective is classified by what it *is*, not by the
/// estimator's name: FOCE, FOCEI, both Gauss–Newton methods, SAEM under
/// `saem_ofv = focei`, IMP, IMPMAP (estimating or `imp_eval_only` standalone) and VI's
/// `vi_final_ofv = laplace` all publish `2·pop_nll` — the sum of these same scores at the
/// same EBEs. Three objectives are something else, and can be unusable while every score
/// is usable or the reverse:
///
/// * `bayes`, whose `ofv` is `2·Σ` joint NLL at the posterior mean, not a marginal;
/// * a SAEM objective that replaced `2·pop_nll` (`FitResult::saem_objective`: SAEMOBJ, or
///   the importance-sampled or quadrature readout, #3168), whose contributions still sum
///   to `SaemObjective::foce_ofv`;
/// * a mixture, whose objective is the class-marginal.
///
/// Plus the case where the objective's FOCE/FOCEI flag is not the one the scores were
/// computed under. `prior` is the parameter-prior penalty `fit()` adds to the data
/// objective, a population-level term no subject carries.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ContributionSource {
    /// `"FOCE"`, `"FOCEI"` or the quadrature objective's name: what each contribution scores.
    pub(crate) score: String,
    /// The objective's name when the contributions are not its terms, else `None`.
    pub(crate) objective: Option<String>,
    /// The parameter-prior penalty in the gated objective (`ofv_prior`; `0` unpriored).
    pub(crate) prior: f64,
}

impl ContributionSource {
    /// The source for the objective `method` published, with contributions scored under
    /// `options.interaction` (the post-fit options), `mixture` when the fit is one, and
    /// `prior` the penalty added to it. `saem` is `FitResult::saem_objective`'s kind: the
    /// evaluator that replaced a SAEM fit's `2·pop_nll` objective, if one did (#3168).
    pub(crate) fn of(
        method: EstimationMethod, options: &FitOptions, mixture: bool, prior: f64,
        saem: Option<crate::types::SaemOfv>,
    ) -> Self {
        use crate::types::SaemOfv;
        let agq = FitOptions::agq_nodes_for(method, options.n_agq);
        let mut name = match saem {
            Some(SaemOfv::Saem) => "SAEM (SAEMOBJ)".to_string(),
            Some(SaemOfv::Imp) => "SAEM importance-sampled".to_string(),
            Some(SaemOfv::Agq) => "SAEM adaptive-quadrature".to_string(),
            Some(SaemOfv::Focei) | None => method.label().to_string(),
        };
        if let Some(n) = agq.filter(|&n| n > 1) {
            name = format!("{name} (n_agq = {n})");
        }
        if method == EstimationMethod::Bayes {
            name.push_str(" posterior-mean");
        }
        if mixture {
            name.push_str(" mixture");
        }
        // A non-mixture quadrature objective is scored with its own term (#3149).
        if agq.is_some() && !mixture {
            return Self { score: name, objective: None, prior };
        }
        let same = method != EstimationMethod::Bayes
            && saem.is_none()
            && !mixture
            && crate::types::interaction_for(method, options.interaction) == options.interaction;
        let score = if options.interaction { "FOCEI" } else { "FOCE" }.to_string();
        Self { score, objective: (!same).then_some(name), prior }
    }
}

/// The separately scored terms of `subject`'s contribution at `eta` (#2267), for
/// [`name_nonfinite_subjects`], under the subject's fitted mixture class and that class's
/// Ω and Σ. When `h_matrix` (its `∂f/∂η`, `n_obs × n_eta`) is given and shaped for it,
/// these are the parts the marginal `compute_subject_results` scored records on the way,
/// under the same `interaction` flag:
///
/// * a subject without κ (`kappas` empty): `stats::likelihood::foce_subject_contribution_parts`
///   — the FOCE, row-wise FOCEI or dense-`R` FOCEI branch, or the joint form of a subject
///   with time-to-event, categorical or CTMM records, whose curvature carries their
///   Hessian;
/// * an IOV subject: the same branches over the stacked `[η, κ]` linearization
///   (`stats::likelihood::foce_subject_iov_contribution_parts`, review r6), or the FREM
///   refusal alone, or — when its κ̂ do not line up with its occasion groups, which the
///   marginal refuses — that mismatch.
///
/// Without a usable `h_matrix`, each non-Gaussian data term alone.
#[allow(clippy::too_many_arguments)]
pub(crate) fn contribution_terms(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, eta: &DVector<f64>,
    h_matrix: Option<&DMatrix<f64>>, interaction: bool, kappas: &[DVector<f64>],
    mix_class: Option<usize>,
) -> Vec<ContributionTerm> {
    let iov = !kappas.is_empty();
    if iov && crate::stats::likelihood::iov_refuses_frem(model, subject) {
        return vec![ContributionTerm {
            name: "IOV + FREM refusal".into(),
            nll: crate::stats::likelihood::IOV_FREM_REFUSAL_NLL,
        }];
    }
    let _mix_guard =
        mix_class.map(|c| crate::parser::model_parser::MixtureClassGuard::enter(c + 1));
    // That class's Ω and Σ, as `compute_subject_results` scores the contribution (#2266).
    let class_params = mix_class
        .filter(|_| params.mixture.is_some())
        .map(|c| crate::estimation::mixture::class_params(params, c));
    let params = class_params.as_ref().unwrap_or(params);
    let shaped = h_matrix.filter(|h| {
        h.nrows() == subject.observations.len()
            && h.ncols() == eta.len()
            && params.omega.matrix.nrows() == eta.len()
    });
    #[cfg_attr(not(feature = "survival"), allow(unused_mut))]
    let mut terms: Vec<(String, f64)> = Vec::new();
    match (iov, shaped, params.omega_iov.as_ref()) {
        (false, Some(h), _) => {
            terms = crate::stats::likelihood::foce_subject_contribution_parts(
                model,
                subject,
                &params.theta,
                eta,
                h,
                &params.omega,
                &params.sigma.values,
                model.residual_cov_at(params),
                interaction,
            )
        }
        // The linearization `compute_subject_results` builds, from the same inputs.
        (true, Some(h), Some(omega_iov)) => {
            terms = match crate::stats::likelihood::iov_linearization(
                model,
                subject,
                &params.theta,
                eta,
                h,
                &params.omega,
                kappas,
                omega_iov,
            ) {
                Some(lin) => crate::stats::likelihood::foce_subject_iov_contribution_parts(
                    model,
                    subject,
                    &params.theta,
                    &params.sigma.values,
                    model.residual_cov_at(params),
                    interaction,
                    &lin,
                ),
                None => vec![(
                    "IOV random effects (κ̂ do not match the occasion groups)".to_string(),
                    f64::NAN,
                )],
            }
        }
        #[cfg(feature = "survival")]
        _ => terms.extend(crate::stats::likelihood::non_gaussian_terms(
            model,
            subject,
            &params.theta,
            eta.as_slice(),
        )),
        #[cfg(not(feature = "survival"))]
        _ => {}
    }
    terms.into_iter().map(|(name, nll)| ContributionTerm { name, nll }).collect()
}

/// The per-subject term scorer `name_nonfinite_subjects` calls for each subject it
/// names: population index, data, post-fit result.
pub(crate) type TermScorer<'a> =
    dyn Fn(usize, &Subject, &SubjectResult) -> Vec<ContributionTerm> + 'a;

/// A non-finite value as JSON: a number when finite, else its `Debug` string, since
/// JSON has no `NaN`.
fn json_value(v: f64) -> serde_json::Value {
    if v.is_finite() {
        serde_json::json!(v)
    } else {
        serde_json::json!(v.to_string())
    }
}

/// How many indices `it` yields, and the first: all a warning reads of a set of
/// flagged observations, without collecting them (#2269).
fn count_and_first(it: impl Iterator<Item = usize>) -> (usize, Option<usize>) {
    it.fold((0, None), |(n, first), j| (n + 1, first.or(Some(j))))
}

/// Name the subjects behind a [`nonfinite_objective_warning`] (#2038): append one
/// sentence to `msg` and to `entry.message`, and an `unusable_subjects` array to
/// `entry.details` (not `subjects`, which `flip_flop` uses for an array of IDs).
/// The `details` reach the Rust API, the JSON and YAML outputs (`warning_details:`)
/// and a `.fitrx` reload (#2268), but not yet the R package, so the message says where
/// the subjects beyond the first [`NONFINITE_SUBJECTS_NAMED`] are and where they are
/// not.
///
/// A subject qualifies when its own post-fit objective contribution fails
/// `ofv_is_valid` — `NaN`, infinite, or at least `DIVERGENCE_OFV`. That is the
/// selector, and the per-record clauses only describe it; both score a mixture
/// subject under its fitted class's Ω and Σ, so they cannot disagree on its class.
/// Selecting on a non-finite
/// `IPRED`/`PRED` instead would name every subject with no Gaussian observation,
/// whose predictions are `NaN` by convention ("no prediction available") and which
/// contribute nothing wrong. A `NaN` prediction on a scored record cannot hide the
/// other way: the likelihood maps the subject's objective to the sentinel.
///
/// For each subject named, the sentence gives the contribution, then three clauses:
///
/// 1. **The records whose own likelihood term is unusable (#2266)**, with the
///    written `TIME`, `DV` and `IPRED` of the first. The term is the record's own
///    `−2 log L` in the FOCEI conditional data term at η̂, recorded off the scorer's
///    own sweep (`conditional_obs_neg2ll_terms`): raw `IPRED`, unclamped `V`, the
///    fitted correlations, an SDE's process-noise variance, an `iiv_on_ruv` scale
///    and an M3 censored term are all in it. A mixture subject is evaluated under
///    its fitted class (`mixest`, 0-based), with that class's Σ. The term is
///    unusable when it fails the same `ofv_is_valid` test as the objective. This is
///    the record to look at first. A runaway η̂ can leave an early record with a
///    finite `IPRED` of 0 that a proportional error scores at `DV² × 1e12` (the
///    variance floor), and the first non-finite *prediction* then names a later
///    record, or none: on the same subject the closed form and the ODE disagree on
///    the predictions but agree on this record. A runaway residual-error η makes `V`
///    infinite, which `IWRES` (divided by `√V`) reports as `0` and the scorer
///    rejects. A subject with no Gaussian observation has no such clause.
/// 2. The observations whose `IPRED` or `PRED` is not finite, with the written
///    `TIME` of the first, as #2038 wrote it. When none is, it says so ("no Gaussian
///    observation" for a subject that has none).
/// 3. Each term `terms` scores
/// that is itself unusable (#2267): a Gaussian part — the residual term (a proportional
/// error on a prediction of 0 scores `DV² × 1e12` per observation at the variance
/// floor), a residual variance that is not finite and positive, the censored (M3) term,
/// the random-effect prior, the curvature log-determinant or an `H̃` that is not
/// positive definite — a time-to-event term at the `1e20` hazard sentinel, a
/// categorical or CTMM term, the IOV + FREM refusal, or a quadrature objective's own
/// term, which `fit` scores first (#3195). When every scored term is
/// usable it says that, so a reader knows the failure is in how they combine (only
/// their sum, FOCE's linearization, the non-Gaussian curvature) rather than in one of
/// them.
///
/// A term is judged on the OFV scale the contribution carries, `2·nll`, against the
/// same cutoff, and shown as its raw `nll`: a raw term of `6e13` makes a `1.2e14`
/// contribution and is named.
///
/// The contributions are the post-hoc FOCE/FOCEI score, or a quadrature objective's own
/// term (`source`). When the objective is not their sum (see [`ContributionSource`]), the sentence says so after
/// the list. An unusable parameter-prior penalty — a population-level term no subject
/// carries — is named after the list too. And when no subject qualifies, the warning
/// says why rather than ending silently (#2267), in the first of these that holds:
/// the prior penalty is unusable; the objective is one the scores are not terms of
/// (so they cannot locate its failure, and their sum is reported only as usable or not);
/// the scores and the prior are each usable but their sum is past the cutoff; or their
/// sum is usable, so the objective was evaluated at another point than the estimates
/// and EBEs the subjects were scored at. When their sum is past the cutoff, it names
/// the largest [`NONFINITE_SUBJECTS_NAMED`] contributions, largest first, as
/// `largest_subjects` in the details too (#2265).
///
/// **The label is reread from the subjects (#2265)** when they can say more than the
/// total: a finite objective, contributions that are its terms, and a sum, with the
/// prior, that is past the cutoff and adds up to the objective
/// ([`REREAD_AGREEMENT`]). Then the objective is "at the divergence sentinel" when a
/// named subject's contribution is non-finite (the estimator clamped it), is `2·1e20`
/// or `2·1e18` (the likelihood guards and the IOV + FREM refusal), or holds a term at
/// one of those; otherwise "too large to be a fit". When that differs from the
/// total's reading, the gate's sentence is rebuilt with it and `details["reason"]`
/// follows; `reason_read_from` says which reading the label is.
///
/// `subjects` is `compute_subject_results`' output, in population order; a subject
/// whose position does not match `population` gets no `TIME`, and since its `DV`s
/// are then unknown, no likelihood clause and no terms either.
pub(crate) fn name_nonfinite_subjects(
    msg: String, entry: &mut WarningEntry, subjects: &[SubjectResult], population: &Population,
    model: &CompiledModel, params: &ModelParameters, mixest: Option<&[usize]>,
    source: &ContributionSource, terms: &TermScorer<'_>,
) -> String {
    use crate::estimation::outer_policy::ofv_is_valid;
    // A term's `nll` is raw; the contribution it sits in is `2·nll`-scaled.
    let term_failed = |t: &ContributionTerm| !ofv_is_valid(2.0 * t.nll);
    let prior_failed = !ofv_is_valid(source.prior);
    struct Named<'a> {
        s: &'a SubjectResult,
        /// Observations with a non-finite `IPRED` or `PRED`: count and first index.
        n_bad: usize,
        first_bad: Option<usize>,
        /// Observations whose own likelihood term is unusable: count and first index.
        n_unusable: usize,
        first_unusable: Option<usize>,
        data: Option<&'a Subject>,
        terms: Vec<ContributionTerm>,
    }
    let named: Vec<Named<'_>> = subjects
        .iter()
        .enumerate()
        .filter(|(_, s)| !ofv_is_valid(s.ofv_contribution))
        .map(|(i, s)| {
            let (n_bad, first_bad) = count_and_first((0..s.n_obs).filter(|&j| {
                !(s.ipred.get(j).is_some_and(|v| v.is_finite())
                    && s.pred.get(j).is_some_and(|v| v.is_finite()))
            }));
            let data = population.subjects.get(i).filter(|d| d.id == s.id);
            let (n_unusable, first_unusable) = count_and_first(
                data.map(|d| {
                    // The subject's fitted class (#985): held for the evaluation, so
                    // a `MIXNUM`-keyed residual selector or magnitude reads it, and
                    // that class's Σ, as `compute_subject_results` holds the guard.
                    let class = mixest.and_then(|m| m.get(i)).copied();
                    let _mix_guard =
                        class.map(|c| crate::parser::model_parser::MixtureClassGuard::enter(c + 1));
                    let class_params = class
                        .filter(|_| params.mixture.is_some())
                        .map(|c| crate::estimation::mixture::class_params(params, c));
                    let p = class_params.as_ref().unwrap_or(params);
                    crate::stats::likelihood::conditional_obs_neg2ll_terms(
                        model,
                        d,
                        &p.theta,
                        &s.ipred,
                        s.eta.as_slice(),
                        &p.sigma.values,
                        model.residual_cov_at(p),
                    )
                })
                .unwrap_or_default()
                .iter()
                .enumerate()
                .filter(|(_, &t)| !ofv_is_valid(t))
                .map(|(j, _)| j),
            );
            let terms = data.map(|d| terms(i, d, s)).unwrap_or_default();
            Named { s, n_bad, first_bad, n_unusable, first_unusable, data, terms }
        })
        .collect();
    let caveat = source.objective.as_deref().map(|objective| {
        format!(
            " These are post-hoc {} contributions at the EBEs, not terms of the {objective} \
             objective, which ferx does not split by subject.",
            source.score
        )
    });
    let contributions = subjects.iter().map(|s| s.ofv_contribution).sum::<f64>();
    let total = contributions + source.prior;
    // The label, reread from the subjects (#2265). The gate drew it on the total, which
    // misreads an unclamped subject past `1e20` as clamped and a subject refused at
    // `1e18` as unclamped. The subjects can only correct it when they are the objective:
    // its terms, and their sum with the prior fails the way the objective did and
    // adds up to it. A `NaN` or infinite objective keeps its label: that one is
    // read, not inferred.
    use crate::stats::likelihood::{IOV_FREM_REFUSAL_NLL, SUBJECT_SENTINEL_NLL};
    // The estimator clamps a non-finite subject to `1e20` and doubles it.
    let clamped_total = subjects
        .iter()
        .map(|s| {
            if s.ofv_contribution.is_finite() {
                s.ofv_contribution
            } else {
                2.0 * SUBJECT_SENTINEL_NLL
            }
        })
        .sum::<f64>()
        + source.prior;
    // A non-finite objective is carried as a string, so it reads as `None` here.
    let gated_ofv = entry.details.as_ref().and_then(|d| d["ofv"].as_f64());
    let reread = gated_ofv
        .filter(|&ofv| {
            source.objective.is_none()
                && !ofv_is_valid(total)
                && (clamped_total - ofv).abs() <= REREAD_AGREEMENT * ofv.abs()
        })
        .map(|_| {
            let rail = |nll: f64| nll == SUBJECT_SENTINEL_NLL || nll == IOV_FREM_REFUSAL_NLL;
            // A non-finite post-hoc contribution is one the estimator clamped.
            let clamped = named.iter().any(|n| {
                !n.s.ofv_contribution.is_finite()
                    || rail(n.s.ofv_contribution / 2.0)
                    || n.terms.iter().any(|t| rail(t.nll))
            });
            use crate::estimation::outer_optimizer::{REASON_AT_SENTINEL, REASON_TOO_LARGE};
            if clamped {
                REASON_AT_SENTINEL
            } else {
                REASON_TOO_LARGE
            }
        });
    let msg = match (reread, gated_ofv) {
        (Some(reason), Some(ofv))
            if reason != crate::estimation::outer_optimizer::nonfinite_objective_reason(ofv) =>
        {
            crate::estimation::outer_optimizer::nonfinite_objective_message(ofv, reason)
        }
        _ => msg,
    };
    // Nobody is unusable on their own and the sum is the objective's failure: the
    // largest contributions are where it comes from (#2265).
    let mut largest: Vec<&SubjectResult> = Vec::new();
    let full = if named.is_empty() {
        let score = &source.score;
        // A quadrature objective's contributions are its own terms, not a post-hoc score.
        let post_hoc = if matches!(score.as_str(), "FOCE" | "FOCEI") { "post-hoc " } else { "" };
        let lead = format!(
            "{msg} No subject can be named: every subject's {post_hoc}{score} contribution \
             at these estimates is usable"
        );
        let prior = source.prior;
        let and_prior = if prior != 0.0 {
            format!(", and so is the parameter-prior penalty ({prior:?})")
        } else {
            String::new()
        };
        match (prior_failed, source.objective.as_deref()) {
            (true, _) => format!(
                "{lead}, and the parameter-prior penalty, a population-level term no \
                 subject carries, is not ({prior:?})."
            ),
            // The scores are not terms of this objective, so they cannot say where it
            // failed (review r6): their sum is reported for what it is, not as a cause.
            (false, Some(objective)) => {
                let sum = if ofv_is_valid(total) {
                    format!("their sum ({total:?}) is usable")
                } else {
                    format!("their sum ({total:?}) is past the cutoff as well")
                };
                format!(
                    "{lead}{and_prior}, but the {objective} objective is not their sum and \
                     ferx does not split it by subject, so these scores cannot locate its \
                     failure; {sum}."
                )
            }
            (false, None) => {
                if ofv_is_valid(total) {
                    format!(
                        "{lead}{and_prior}, and so is their sum ({total:?}), so the objective \
                         was evaluated at another point than the estimates and EBEs the \
                         subjects are scored at."
                    )
                } else {
                    largest = subjects.iter().collect();
                    largest.sort_by(|a, b| b.ofv_contribution.total_cmp(&a.ofv_contribution));
                    largest.truncate(NONFINITE_SUBJECTS_NAMED);
                    let list = largest
                        .iter()
                        .map(|s| format!("{} ({:?})", s.id, s.ofv_contribution))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let which = if largest.len() < subjects.len() {
                        let share = 100.0 * largest.iter().map(|s| s.ofv_contribution).sum::<f64>()
                            / contributions;
                        format!(
                            "the {} largest of {}, together {share:.0}% of the sum of the \
                             contributions, are",
                            largest.len(),
                            subjects.len()
                        )
                    } else {
                        "largest first, they are".to_string()
                    };
                    format!(
                        "{lead}{and_prior}, but their sum ({total:?}) is past the cutoff. \
                         The objective fails only as a sum; {which} {list}."
                    )
                }
            }
        }
    } else {
        let describe = |n: &Named<'_>| {
            let records = match (n.first_bad, n.data) {
                (None, _) if n.s.n_obs == 0 => "no Gaussian observation".to_string(),
                (None, _) => "every IPRED and PRED finite".to_string(),
                (Some(j), Some(d)) => format!(
                    "a non-finite IPRED or PRED on {} of {} observations, the first at TIME {}",
                    n.n_bad,
                    n.s.n_obs,
                    d.readout_time(j)
                ),
                (Some(_), None) => format!(
                    "a non-finite IPRED or PRED on {} of {} observations",
                    n.n_bad, n.s.n_obs
                ),
            };
            let failed: Vec<String> = n
                .terms
                .iter()
                .filter(|t| term_failed(t))
                .map(|t| format!("{} = {:?}", t.name, t.nll))
                .collect();
            let terms = match failed.len() {
                0 if n.terms.is_empty() => String::new(),
                0 => ", every separately scored term usable".to_string(),
                1 => format!(", failed term: {}", failed[0]),
                _ => format!(", failed terms: {}", failed.join(", ")),
            };
            let residuals = match (n.first_unusable, n.data) {
                (_, None) => Some("likelihood terms not checked".to_string()),
                (_, Some(_)) if n.s.n_obs == 0 => None,
                (None, Some(_)) => {
                    Some("every observation's likelihood term usable on its own".to_string())
                }
                (Some(j), Some(d)) => Some(format!(
                    "an unusable likelihood term on {} of {} observations, the first at TIME \
                     {} (DV {}, IPRED {})",
                    n.n_unusable,
                    n.s.n_obs,
                    d.readout_time(j),
                    d.observations.get(j).copied().unwrap_or(f64::NAN),
                    n.s.ipred.get(j).copied().unwrap_or(f64::NAN)
                )),
            };
            let residuals = residuals.map(|r| format!("{r}; ")).unwrap_or_default();
            format!(
                "{} (contribution {:?}, {residuals}{records}{terms})",
                n.s.id, n.s.ofv_contribution
            )
        };
        let mut list = named
            .iter()
            .take(NONFINITE_SUBJECTS_NAMED)
            .map(describe)
            .collect::<Vec<_>>()
            .join("; ");
        if named.len() > NONFINITE_SUBJECTS_NAMED {
            list.push_str(&format!(
                "; and {} more, listed as `unusable_subjects` in the structured warning's \
                 details (Rust API, JSON and YAML output, .fitrx; not yet in the R package)",
                named.len() - NONFINITE_SUBJECTS_NAMED
            ));
        }
        let prior = if prior_failed {
            format!(
                " The parameter-prior penalty, a population-level term no subject carries, is \
                 unusable as well ({:?}).",
                source.prior
            )
        } else {
            String::new()
        };
        format!(
            "{msg} {} of {} subjects have an objective contribution that is itself unusable: \
             {list}.{}{prior}",
            named.len(),
            subjects.len(),
            caveat.unwrap_or_default()
        )
    };
    let payload: Vec<serde_json::Value> = named
        .iter()
        .map(|n| {
            let failed: Vec<serde_json::Value> = n
                .terms
                .iter()
                .filter(|t| term_failed(t))
                .map(|t| serde_json::json!({"term": t.name, "nll": json_value(t.nll)}))
                .collect();
            serde_json::json!({
                "id": n.s.id,
                "ofv_contribution": json_value(n.s.ofv_contribution),
                "nonfinite_predictions": n.n_bad,
                "n_obs": n.s.n_obs,
                "first_time": n.first_bad.zip(n.data).map(|(j, d)| d.readout_time(j)),
                "unusable_terms": n.data.map(|_| n.n_unusable),
                "first_unusable_term_time": n.first_unusable.zip(n.data).map(|(j, d)| d.readout_time(j)),
                "failed_terms": failed,
            })
        })
        .collect();
    if let Some(serde_json::Value::Object(map)) = entry.details.as_mut() {
        map.insert("unusable_subjects".into(), serde_json::Value::Array(payload));
        map.insert("contribution_score".into(), serde_json::json!(source.score));
        map.insert(
            "contributions_are_objective_terms".into(),
            serde_json::json!(source.objective.is_none()),
        );
        map.insert("ofv_prior".into(), json_value(source.prior));
        if let Some(reason) = reread {
            map.insert("reason".into(), serde_json::json!(reason));
        }
        map.insert(
            "reason_read_from".into(),
            serde_json::json!(if reread.is_some() { "subjects" } else { "total" }),
        );
        if !largest.is_empty() {
            map.insert(
                "largest_subjects".into(),
                serde_json::Value::Array(
                    largest
                        .iter()
                        .map(|s| serde_json::json!({"id": s.id, "ofv_contribution": s.ofv_contribution}))
                        .collect(),
                ),
            );
        }
    }
    entry.message = full.clone();
    full
}

/// Build the warning for parameter estimates pinned to an internal
/// runaway guard, or `None` when every free coordinate is interior.
///
/// A *runaway* hit also demotes `converged` and reports at `Critical` (#1118):
/// the coordinate stopped at an implementation rail, so the point is by
/// construction not an interior optimum and a consumer keying off the boolean
/// must not keep it. A *collapse* hit stays a plain `Warning` and leaves
/// `converged` alone — a variance falling to the floor is usually a genuinely
/// unsupported component for the user to remove rather than a numerical runaway,
/// so demoting there would be noise. This mirrors `vi::run::bad_basin_warning`,
/// which owns the same consequence for the final ELBO check.
///
/// Which of the two a hit is comes from [`RunawayGuardHit::is_runaway`], not
/// from the side: an Ω off-diagonal is rail-bounded symmetrically, so its lower
/// rail is a runaway too.
/// The opening of the guard warning's text, by which a refresh finds the copy it replaces.
const RUNAWAY_GUARD_PREFIX: &str = "Internal optimizer parameter guard reached by estimate(s):";

/// The guard warning, given the covariance matrix the step produced (`None`: no
/// matrix). A collapse is a [`HeldReason::CollapsedAtGuard`] coordinate, whose SE is not
/// reported (#2797); the sentence saying so depends on whether the step held it (a clean
/// `R`: the other SEs are conditional on it) or not (a floored `R` or an `S` fallback: no
/// claim about the others), and is absent without a matrix — there are no SEs to qualify.
/// A runaway is never held (D1). `details.parameters[].held` mirrors `cov_fixed`.
pub(crate) fn runaway_guard_warning_for(
    converged: &mut bool, params: &ModelParameters, cov: Option<&DMatrix<f64>>,
) -> Option<(String, WarningEntry)> {
    let hits = runaway_guard_estimates(params);
    if hits.is_empty() {
        return None;
    }
    let list = hits
        .iter()
        .map(|hit| {
            format!(
                "{} (estimate {:.4}; packed coordinate {:.4} at {} guard, {})",
                hit.name,
                hit.estimate,
                hit.packed_estimate,
                hit.side,
                hit.verdict()
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let has_runaway = hits.iter().any(|hit| hit.is_runaway());
    let has_collapse = hits.iter().any(|hit| !hit.is_runaway());
    // An estimate held at an implementation rail is not a solution of the
    // problem the user posed, whatever the outer optimizer's stop rule reported.
    if has_runaway {
        *converged = false;
    }
    let mut guidance = String::from(match (has_collapse, has_runaway) {
        (true, false) => {
            "The affected parameter(s) collapsed toward zero at an implementation floor \
             rather than reaching an interior optimum; consider removing or simplifying \
             the unsupported parameter, random effect, or error component."
        }
        (false, true) => {
            "The affected parameter(s) ran to an implementation rail rather than \
             reaching an interior optimum; do not treat the value(s) as reliable estimates. \
             Reported converged: false. Revisit the model, data, initial estimates, or \
             estimation method."
        }
        (true, true) => {
            "Collapse hits indicate parameters falling toward zero; consider removing \
             or simplifying those unsupported components. Runaway hits indicate estimates \
             held at an implementation rail and are reported converged: false; revisit the \
             model, data, initial estimates, or estimation method."
        }
        (false, false) => unreachable!("every guard hit is a runaway or a collapse"),
    });
    // The Σ ceiling (exp(5) ≈ 148 on the stored SD scale) is the one rail an
    // otherwise sound model can legitimately reach — an additive error on
    // unscaled DV (ng/mL, cell counts) can have a residual SD above it — and the
    // remediation is then the data scale, not the model. Name it, because the
    // generic advice above does not.
    if hits.iter().any(|hit| hit.is_runaway() && hit.kind == PackedCoordKind::Sigma) {
        guidance.push_str(
            " A SIGMA at the ceiling can also mean the residual error is genuinely that \
             large on the scale of the data: rescale DV, or use a proportional or \
             log-transformed error model.",
        );
    }
    // #2797: the collapses the step reports no SE for (`held_guard_coordinates`, `[mixture]`
    // overrides included since #2809), and whether it held them.
    let held_set = held_guard_coordinates(params);
    let collapsed: Vec<&RunawayGuardHit> =
        hits.iter().filter(|hit| held_set.contains(&hit.index)).collect();
    if cov.is_some() && !collapsed.is_empty() {
        let held = collapsed.iter().all(|hit| step_held(cov, hit.index));
        let subject = if has_runaway {
            let names =
                collapsed.iter().map(|hit| hit.name.as_str()).collect::<Vec<_>>().join(", ");
            format!("The standard errors of the collapsed parameter(s) {names} are")
        } else {
            "Their standard errors are".to_string()
        };
        guidance.push_str(&format!(" {subject} not reported"));
        guidance.push_str(if held {
            "; the other standard errors are computed with them held at the floor."
        } else {
            "."
        });
    }
    let msg = format!("{RUNAWAY_GUARD_PREFIX} {list}. {guidance}");
    let params_json: Vec<serde_json::Value> = hits
        .iter()
        .map(|hit| {
            serde_json::json!({
                "parameter": hit.name,
                "estimate": hit.estimate,
                "packed_estimate": hit.packed_estimate,
                "packed_guard": hit.packed_guard,
                "side": hit.side,
                "verdict": hit.verdict(),
                "held": held_set.contains(&hit.index) && step_held(cov, hit.index),
            })
        })
        .collect();
    let details = serde_json::json!({
        "guard_space": "packed",
        "parameters": params_json,
    });
    let entry = warning_entry_with_severity(
        if has_runaway { WarningSeverity::Critical } else { WarningSeverity::Warning },
        WarningCode::ParameterAtRunawayGuard,
        msg.clone(),
        Some(details),
    );
    Some((msg, entry))
}

/// Relative-standard-error threshold (percent) above which a free THETA is
/// flagged as imprecisely estimated. 50% is a common rule of thumb for fixed
/// effects (well-estimated parameters typically sit well below it).
const RSE_WARN_THRESHOLD_PCT: f64 = 50.0;

/// Free THETAs whose RSE exceeds [`RSE_WARN_THRESHOLD_PCT`]; empty when the
/// covariance step produced no SEs.
fn inflated_rse_thetas(
    se_theta: &Option<Vec<f64>>, params: &ModelParameters,
) -> Vec<(String, f64, f64, f64)> {
    let Some(se) = se_theta else {
        return Vec::new();
    };
    crate::model_selection::theta_rses_above(
        &params.theta,
        &params.theta_fixed,
        &params.theta_names,
        se,
        RSE_WARN_THRESHOLD_PCT,
    )
}

/// Build the human message + native structured entry (with `details`) for
/// free THETAs whose relative standard error exceeds the threshold, or `None`.
pub(crate) fn inflated_rse_warning(
    se_theta: &Option<Vec<f64>>, params: &ModelParameters,
) -> Option<(String, WarningEntry)> {
    list_warning(
        inflated_rse_thetas(se_theta, params),
        WarningCode::InflatedRse,
        // One decimal so a borderline value (e.g. 50.4%) is not displayed as
        // "50%" — which would read as below the threshold it just tripped.
        |(name, _est, _se, rse)| format!("{name} ({rse:.1}%)"),
        |list| {
            format!(
                "High relative standard error (RSE > {:.0}%): {list}. These parameter(s) \
                 are imprecisely estimated — often a sign of over-parameterization or \
                 data that do not inform them; consider simplifying the model.",
                RSE_WARN_THRESHOLD_PCT
            )
        },
        |hits| {
            let params_json: Vec<serde_json::Value> = hits
                .iter()
                .map(|(name, est, se, rse)| {
                    serde_json::json!({
                        "parameter": name,
                        "estimate": est,
                        "se": se,
                        "rse_pct": rse,
                    })
                })
                .collect();
            serde_json::json!({
                "threshold_pct": RSE_WARN_THRESHOLD_PCT,
                "parameters": params_json,
            })
        },
    )
}

/// Standard error, on the log scale, above which a combination of log-packed THETAs is
/// practically unidentifiable (#3657): the data do not determine it to within a factor of `e`.
///
/// Measured on the fits that motivated it (Linux, FOCEI, analytic R-matrix): the largest
/// such standard error of every well-determined fit there was ≤ 0.21; the unidentified
/// directions were 65 (full TMDD, `KON` running toward infinity) and 307 and 856 (two-target
/// binding, `KD2` and `S0` both estimated). Of 15 `examples/` fits with a covariance (from the
/// first 25 alphabetically with a same-named `data/` file), two warn: `bioavailability` (`TVCL`, `TVV` beside `F`;
/// 2326) and `emax_pkpd` (`TVE0`, `TVGAMMA`; 1.32, `TVE0` at RSE 124 %). An RSE of 100 % is
/// about 1 on this scale.
const UNIDENTIFIABLE_LOG_SE: f64 = 1.0;

/// The share of a weak direction (sum of squared loadings) its named THETAs must make up.
const UNIDENTIFIABLE_LOADING_SHARE: f64 = 0.9;

/// A combination of log-packed THETAs the data do not determine: the eigenvector of the
/// THETAs' covariance block with a standard error above [`UNIDENTIFIABLE_LOG_SE`].
struct WeakDirection {
    log_se: f64,
    /// `(θ index, loading)`, largest `|loading|` first, until they make up
    /// [`UNIDENTIFIABLE_LOADING_SHARE`] of the direction.
    loadings: Vec<(usize, f64)>,
}

/// The weak directions of `cov`'s block of free, log-scale THETAs, largest standard error
/// first. Empty without a covariance, or when the block has a non-finite entry.
///
/// Only THETAs whose packed coordinate is a log are examined: a log-packed one
/// (`theta_lower >= 0`, coordinate `log θ`), and an identity-packed one the model uses on the
/// log scale (`transform[i]` is [`ThetaTransform::Log`], `exp(THETA)`; #3659 review r1). A
/// standard error there is a relative one in every coordinate alike, so the eigenvalues of
/// the block compare across THETAs. Any other identity-packed THETA's coordinate carries its
/// own unit; a partner of the block among those, or among Ω and σ, is not named.
fn weak_directions(
    cov: Option<&DMatrix<f64>>, params: &ModelParameters, transform: &[ThetaTransform],
) -> Vec<WeakDirection> {
    let Some(cov) = cov else {
        return Vec::new();
    };
    let idx: Vec<usize> = (0..params.theta.len().min(cov.nrows()))
        .filter(|&i| {
            !params.theta_fixed.get(i).copied().unwrap_or(false)
                && (crate::estimation::parameterization::theta_packs_log(params.theta_lower[i])
                    || transform.get(i) == Some(&ThetaTransform::Log))
        })
        .collect();
    let block = DMatrix::from_fn(idx.len(), idx.len(), |a, b| cov[(idx[a], idx[b])]);
    if idx.is_empty() || block.iter().any(|v| !v.is_finite()) {
        return Vec::new();
    }
    let eig = block.symmetric_eigen();
    let mut out: Vec<WeakDirection> = (0..idx.len())
        .filter(|&k| eig.eigenvalues[k] > UNIDENTIFIABLE_LOG_SE * UNIDENTIFIABLE_LOG_SE)
        .map(|k| {
            let v = eig.eigenvectors.column(k);
            let mut order: Vec<usize> = (0..idx.len()).collect();
            order.sort_by(|&a, &b| v[b].abs().total_cmp(&v[a].abs()));
            let mut share = 0.0;
            let loadings = order
                .into_iter()
                .take_while(|&a| {
                    let more = share < UNIDENTIFIABLE_LOADING_SHARE;
                    share += v[a] * v[a];
                    more
                })
                .map(|a| (idx[a], v[a]))
                .collect();
            WeakDirection { log_se: eig.eigenvalues[k].sqrt(), loadings }
        })
        .collect();
    out.sort_by(|a, b| b.log_se.total_cmp(&a.log_se));
    out
}

/// The `practically_unidentifiable` warning (#3657), or `None` when the covariance has no
/// weak direction ([`weak_directions`]). Names the THETAs that make up the weak directions,
/// in THETA order, and the remedies.
pub(crate) fn practically_unidentifiable_warning(
    cov: Option<&DMatrix<f64>>, params: &ModelParameters, transform: &[ThetaTransform],
) -> Option<(String, WarningEntry)> {
    let dirs = weak_directions(cov, params, transform);
    let worst = dirs.first()?.log_se;
    let name = |i: usize| params.theta_names[i].clone();
    let mut named: Vec<usize> = dirs.iter().flat_map(|d| d.loadings.iter().map(|l| l.0)).collect();
    named.sort_unstable();
    named.dedup();
    // A direction that names one THETA is that THETA alone; only a direction naming several
    // is a combination, and only then is a ratio or product of them determined (#3659 review
    // r1). Single THETAs first, then each distinct set of several with its count, in THETA
    // order whatever the eigensolver's order.
    let mut sets: Vec<Vec<usize>> = dirs
        .iter()
        .map(|d| {
            let mut s: Vec<usize> = d.loadings.iter().map(|l| l.0).collect();
            s.sort_unstable();
            s
        })
        .collect();
    sets.sort();
    let names = |s: &[usize]| s.iter().map(|&i| name(i)).collect::<Vec<_>>().join(", ");
    let singles: Vec<usize> = sets.iter().filter(|s| s.len() == 1).map(|s| s[0]).collect();
    let mut items: Vec<String> = Vec::new();
    if !singles.is_empty() {
        items.push(names(&singles));
    }
    for group in sets.chunk_by(|a, b| a == b).filter(|g| g[0].len() > 1) {
        items.push(match group.len() {
            1 => format!("a combination of {}", names(&group[0])),
            k => format!("{k} combinations of {}", names(&group[0])),
        });
    }
    let fix = if singles.len() < sets.len() {
        "Fix one of them at a value from the literature or an earlier study; reparameterize so \
         the model estimates what the data do determine (for example their ratio or product)"
    } else if singles.len() == 1 {
        "Fix it at a value from the literature or an earlier study"
    } else {
        "Fix them at values from the literature or an earlier study"
    };
    let what = format!("the data do not determine {}", items.join("; "));
    let se = if dirs.len() == 1 { "standard error" } else { "largest standard error" };
    let msg = format!(
        "Practically unidentifiable: {what} ({se} {worst:.2} on the log scale; \
         above {UNIDENTIFIABLE_LOG_SE}, not determined to within a factor of e). {fix}; \
         replace a process the fit drives toward a limit by that limit (for example a binding \
         rate running toward infinity by a quasi-equilibrium or quasi-steady-state form); or \
         change the design or the observed quantity so the data inform it."
    );
    let details = serde_json::json!({
        "log_se_threshold": UNIDENTIFIABLE_LOG_SE,
        "parameters": named.iter().map(|&i| name(i)).collect::<Vec<_>>(),
        "directions": dirs
            .iter()
            .map(|d| serde_json::json!({
                "log_se": d.log_se,
                "loadings": d
                    .loadings
                    .iter()
                    .map(|&(i, l)| serde_json::json!({ "parameter": name(i), "loading": l }))
                    .collect::<Vec<_>>(),
            }))
            .collect::<Vec<_>>(),
    });
    let entry = warning_entry(WarningCode::PracticallyUnidentifiable, msg.clone(), Some(details));
    Some((msg, entry))
}

/// The codes of the post-fit warnings read off the covariance matrix and the standard errors.
const SE_DERIVED_CODES: [WarningCode; 3] = [
    WarningCode::InflatedRse,
    WarningCode::HighCorrelation,
    WarningCode::PracticallyUnidentifiable,
];

/// Replaces `out`'s SE-derived warnings ([`SE_DERIVED_CODES`]) by those of its current
/// covariance matrix and standard errors, with the helpers `fit_inner` calls: after
/// `run_covariance` swaps the matrix, the fit's own ones describe a matrix that is gone
/// (#3659 review r1). Their structured entries follow at the next
/// [`rebuild_warnings_structured`], which keys the entries by message.
pub(crate) fn refresh_se_derived_warnings(
    model: &CompiledModel, params: &ModelParameters, out: &mut FitResult,
) {
    out.warnings.retain(|w| !SE_DERIVED_CODES.contains(&classify_warning(w).category));
    let fresh = [
        inflated_rse_warning(&out.se_theta, params),
        high_correlation_warning(out),
        practically_unidentifiable_warning(
            out.covariance_matrix.as_ref(),
            params,
            &model.theta_transform,
        ),
    ];
    for (msg, entry) in fresh.into_iter().flatten() {
        out.warnings.push(msg);
        out.warnings_structured.push(entry);
    }
}

/// Absolute correlation above which a parameter pair is flagged as
/// collinear/non-identified. `0.95` is a common rule of thumb.
const CORRELATION_WARN_THRESHOLD: f64 = 0.95;

/// THETA (fixed-effect) pairs whose estimate correlation exceeds the threshold,
/// as `(name_a, name_b, correlation)`. Restricted to the THETA block — it
/// occupies the first `theta_names.len()` packed entries with unambiguous names,
/// and fixed-effect collinearity is the most actionable/interpretable case
/// (omega/sigma live in Cholesky space, where both the correlation and the
/// packed labels are murkier). Fixed / zero-variance thetas (diagonal `<= 0`)
/// are skipped. Empty when there is no covariance matrix.
pub(crate) fn high_correlation_pairs(
    cov: Option<&DMatrix<f64>>, theta_names: &[String],
) -> Vec<(String, String, f64)> {
    let Some(cov) = cov else {
        return Vec::new();
    };
    let n_theta = theta_names.len().min(cov.nrows());
    let mut pairs = Vec::new();
    for a in 0..n_theta {
        if cov[(a, a)] <= 0.0 {
            continue;
        }
        for b in (a + 1)..n_theta {
            if cov[(b, b)] <= 0.0 {
                continue;
            }
            // sqrt(var_a) * sqrt(var_b) avoids the overflow/underflow that
            // `(var_a * var_b).sqrt()` can hit for extreme variances.
            let denom = cov[(a, a)].sqrt() * cov[(b, b)].sqrt();
            if denom <= 0.0 || !denom.is_finite() {
                continue;
            }
            let r = cov[(a, b)] / denom;
            if r.is_finite() && r.abs() >= CORRELATION_WARN_THRESHOLD {
                pairs.push((theta_names[a].clone(), theta_names[b].clone(), r));
            }
        }
    }
    pairs
}

/// Build the human message + native structured entry (with `details`) for
/// highly correlated THETA pairs in the fit's covariance matrix, or `None`.
pub(crate) fn high_correlation_warning(result: &FitResult) -> Option<(String, WarningEntry)> {
    list_warning(
        high_correlation_pairs(result.covariance_matrix.as_ref(), &result.theta_names),
        WarningCode::HighCorrelation,
        |(a, b, r)| format!("{a} ~ {b} ({r:.2})"),
        |list| {
            format!(
                "Highly correlated parameter pair(s) (|r| >= {CORRELATION_WARN_THRESHOLD:.2}): \
                 {list}. Highly correlated estimates indicate over-parameterization or \
                 non-identifiability; consider fixing or removing one of each pair."
            )
        },
        |pairs| {
            let pairs_json: Vec<serde_json::Value> = pairs
                .iter()
                .map(|(a, b, r)| {
                    serde_json::json!({ "parameter_a": a, "parameter_b": b, "correlation": r })
                })
                .collect();
            serde_json::json!({
                "threshold": CORRELATION_WARN_THRESHOLD,
                "pairs": pairs_json,
            })
        },
    )
}

/// Build the human message + native structured entry for a fit that never left
/// its initial estimates, or `None` when it did (or when there is nothing to
/// judge by).
///
/// Surfaces [`crate::stalled_at_init`] — which already existed as a public
/// predicate (#751) but was reachable only by a caller who thought to ask — as a
/// warning on the result, alongside `boundary_estimate` (#997 §2).
///
/// **Why this is not the ratio test the issue proposed.** #997 §2 asked for a
/// warning on `theta / theta_init ≈ 1`, and its own author then withdrew the
/// suggestion: on his anchor model the data were simulated at `KON = 1000` and
/// started there, so the *correct* arm left `KON` at 0.999 of its initial value
/// and a per-parameter ratio test fired hardest on the arm that was right. The
/// predicate here is not that test. It asks whether **any** free coordinate
/// moved, over θ, Ω and σ together, and it prefers the optimizer's own
/// scaled-space escape verdict when the run recorded one. A well-chosen start
/// that one parameter stays at is not a stall; a fit where nothing at all moved
/// is, whatever the start was worth.
///
/// `converged` is deliberately left alone — unlike
/// [`runaway_guard_warning_for`], which demotes it. A runaway hit is by construction
/// not an interior optimum; a stall at the start *can* be one (the initial
/// estimates may simply be the optimum, the degenerate but real case of a fit
/// restarted from its own output). What the warning asserts is that the OFV is
/// the OFV of the initial values and so carries no information about the model —
/// a judgement for the caller, and one `Strictness::reject_init_stall` already
/// makes for search harnesses that want it fatal.
pub(crate) fn stalled_at_init_warning(
    result: &FitResult, options: &FitOptions,
) -> Option<(String, WarningEntry)> {
    // An evaluation-only run reports the objective at the initial estimates *by
    // request*: `outer_maxiter = 0` (NONMEM `MAXEVAL=0`), or a chain with no estimating
    // stage (a standalone `imp_eval_only` or `agq_eval_only`, #2716). The predicate is
    // perfectly correct there and the warning tells the caller nothing they did not ask
    // for, so it is suppressed — the one case where "the estimates are the initial
    // values" is the answer rather than a symptom. The second spelling is read from
    // `options` because the result records no trace of it: its `outer_maxiter` is the
    // untouched default, and an estimating IMP fit carries the same `method_chain` and
    // `importance_sampling`.
    if result.outer_maxiter == 0 || options.evaluation_only_chain() {
        return None;
    }
    if crate::model_selection::stalled_at_init(result) != Some(true) {
        return None;
    }
    // Which reading fired, so the message can quote the tolerance that applies.
    // `stalled_at_init` prefers `left_init` whenever the result carries it.
    let from_optimizer = result.left_init.is_some();
    let free_thetas: Vec<(String, f64, f64)> = result
        .theta_names
        .iter()
        .enumerate()
        .filter(|(i, _)| !result.theta_fixed.get(*i).copied().unwrap_or(false))
        .filter_map(|(i, name)| {
            Some((name.clone(), *result.theta.get(i)?, *result.theta_init.get(i)?))
        })
        .collect();
    let list = free_thetas
        .iter()
        .map(|(name, est, init)| format!("{name} ({init:.4} → {est:.4})"))
        .collect::<Vec<_>>()
        .join(", ");
    let basis = if from_optimizer {
        "the optimizer's own escape test (no packed coordinate moved by 1% of its scaled range)"
    } else {
        "a comparison against the initial estimates (no free THETA, OMEGA or SIGMA moved by 1%)"
    };
    // A start the optimizer verified to be an optimum never reaches here (#2506:
    // `stalled_at_init` clears it). Any other start may still have been one — the
    // verification can be inconclusive or out of budget — so the message must not claim
    // otherwise.
    let meaning = "Unless the initial values were already an optimum (a warm start from a \
                   previous fit's estimates, which this fit could not verify), the reported \
                   objective is the objective *of the initial values* and says nothing about \
                   the model";
    let msg = format!(
        "W_STALLED_AT_INIT: the fit never left its initial estimates, by {basis}. {meaning}, \
         even though `converged` may be true — a fit that never moved has a flat objective \
         trace to plateau on. Unmoved free THETA: {list}. Check the optimizer's own diagnostics \
         (`final_gradient`), try different initial estimates, or a gradient-based \
         `optimizer` if this fit used a derivative-free one."
    );
    let entry = warning_entry(
        WarningCode::StalledAtInit,
        msg.clone(),
        Some(serde_json::json!({
            "verdict_source": if from_optimizer { "optimizer_escape_test" } else { "natural_scale" },
            "n_free_parameters": result.n_parameters,
            "theta": free_thetas
                .iter()
                .map(|(name, est, init)| serde_json::json!({
                    "parameter": name,
                    "estimate": est,
                    "init": init,
                }))
                .collect::<Vec<_>>(),
        })),
    );
    Some((msg, entry))
}

/// Build the human message + native structured entry for a **twin-less** IG absorption
/// closed form whose *fitted* per-subject EBE crosses into the flip-flop regime, or `None`
/// (transit's closed form serves every rate, #3258).
///
/// The up-front [`check_absorption_flip_flop_no_twin`] reject only samples η = 0
/// typical values. The flip-flop boundary is parameter-dependent, so a subject
/// whose empirical-Bayes CL/V (or MAT/CV²) drives `ke` past the tilting
/// abscissa passes that check but still hits the closed form's clamp — an
/// identically-zero profile that silently degenerates *that subject's* likelihood
/// contribution (#785). A twin-*carrying* model reroutes such subjects to the ODE
/// twin per-eval (correct), so this fires only when there is no twin (a `lagtime` /
/// `f` / user-`[odes]` form declined the desugar).
///
/// Runs at fit end, once the EBEs are known, and *warns* rather than erroring — the
/// fit already completed — pointing at the ODE `igd()` forcing form,
/// which reroutes per-eval at the actual η.
pub(crate) fn absorption_flip_flop_ebe_warning(
    model: &CompiledModel, population: &Population, theta: &[f64], eta_hats: &[DVector<f64>],
) -> Option<(String, WarningEntry)> {
    // Only a twin-less IG closed form can degenerate this way: a twin-carrying
    // model reroutes per-eval, a non-absorption model has no flip-flop regime.
    if !crate::api::twinless_absorption_closed_form(model) {
        return None;
    }
    // Twin-less IG closed forms reject IOV up front, so `eta_hats` carry exactly
    // the `n_eta` BSV etas (`n_kappa == 0`). Guard the length so an unexpected shape
    // skips the subject rather than panicking inside `pk_params_at_time`.
    let expected = model.n_eta + model.n_kappa;
    let crossers: Vec<String> = population
        .subjects
        .iter()
        .zip(eta_hats)
        .filter(|(subject, eta)| {
            eta.len() == expected
                && crate::pk::absorption_flip_flop_at(model, subject, theta, eta.as_slice())
        })
        .map(|(subject, _)| subject.id.clone())
        .collect();
    if crossers.is_empty() {
        return None;
    }
    let (abscissa_label, ode_fn, params) = ("IG abscissa 1/(2·MAT·CV²)", "igd()", "MAT / CV² / CL");
    let id_list = crossers.join(", ");
    let msg = format!(
        "{} subject(s) [{}] enter the analytic absorption closed form's clamp region — the \
         flip-flop regime (disposition rate ≥ {}), or (for a 2-cpt model) coincident disposition \
         eigenvalues — at their fitted empirical-Bayes estimates, where the closed form returns \
         an identically-zero concentration profile, silently degenerating those subjects' \
         likelihood contributions. The typical-value (η = 0) parameters are in-domain, so this \
         is not caught at fit start, and this twin-less model (a user `[odes]` / `[scaling]` / \
         `[initial_conditions]` form, or a parameter whose name collides with a reserved \
         `f`/`lagtime` slot) has no ODE twin to reroute to. \
         Rewrite it as an explicit ODE `{}` model (which reroutes per-eval at the actual η), or \
         check the {} starting estimates.",
        model.pk_model.canonical_name(),
        id_list,
        abscissa_label,
        ode_fn,
        params
    );
    let entry = warning_entry(
        WarningCode::FlipFlop,
        msg.clone(),
        Some(serde_json::json!({
            "phase": "ebe",
            "model": model.pk_model.canonical_name(),
            "subjects": crossers,
        })),
    );
    Some((msg, entry))
}

/// Build the human message + native structured entry for a closed-form fit whose final
/// estimates put a non-positive or non-finite `CL` or `V` on any record, or `None` (#2104).
///
/// The closed-form engines give such a record one of two outcomes, and the message states
/// whichever occurred — the two sentences are gated on their own record counts:
///
/// - **non-positive or infinite** — served a concentration of 0 (superposition drops the
///   dose, the event-driven walk empties every compartment over the interval the record
///   governs), so the fit completes and scores the subject against a confident, finite
///   prediction;
/// - **`NaN`** (an invalid covariate expression, say) — served `NaN` once a dose has
///   arrived, so the subject's likelihood is repelled through the sentinel, and 0 before
///   any dose. Which of the two a record got depends on the timeline, so the message states
///   the rule rather than claiming an outcome per record.
///
/// NONMEM would not have made either prediction: PREDPP reports a non-positive PK parameter
/// as a PRED error. `eta_hats` are the BSV EBEs and `kappas` the per-subject occasion κ, as
/// [`compute_subject_results`] takes them; `mixest` evaluates a mixture subject under its
/// own fitted class.
pub(crate) fn degenerate_cl_v_warning(
    model: &CompiledModel, population: &Population, theta: &[f64], eta_hats: &[DVector<f64>],
    kappas: &[Vec<DVector<f64>>], mixest: Option<&[usize]>,
) -> Option<(String, WarningEntry)> {
    let no_kappas: Vec<DVector<f64>> = Vec::new();
    let hits: Vec<(String, Vec<(f64, bool)>)> = population
        .subjects
        .iter()
        .zip(eta_hats)
        .enumerate()
        .filter_map(|(si, (subject, eta))| {
            // `MIXNUM` is 1-based; `mixest` is the 0-based fitted class.
            let class = mixest.and_then(|m| m.get(si)).map(|&c| c + 1);
            let _mix = class.map(crate::parser::model_parser::MixtureClassGuard::enter);
            let ks = kappas.get(si).unwrap_or(&no_kappas);
            let records = crate::pk::invalid_cl_v_records(
                model,
                subject,
                theta,
                eta.as_slice(),
                ks.iter().map(|k| k.as_slice()).collect::<Vec<_>>().as_slice(),
            );
            (!records.is_empty()).then(|| (subject.id.clone(), records))
        })
        .collect();
    let (first_id, first_records) = hits.first()?;
    let all = || hits.iter().flat_map(|(_, r)| r.iter());
    let n_records = all().count();
    let n_nan = all().filter(|&&(_, nan)| nan).count();
    let n_zero = n_records - n_nan;
    let ids: Vec<&str> = hits.iter().map(|(id, _)| id.as_str()).collect();
    let mut msg = format!(
        "W_DEGENERATE_CL_V: {} subject(s) [{}] have a non-positive or non-finite CL or V on {} \
         record(s) at the final estimates (first at TIME {} in subject {}).",
        hits.len(),
        ids.join(", "),
        n_records,
        first_records[0].0,
        first_id,
    );
    if n_zero > 0 {
        msg.push_str(&format!(
            " On {n_zero} of them CL or V is non-positive or infinite: the closed-form PK \
             engines serve a concentration of 0 there and drop any drug in the body over an \
             interval such a record governs, so the fit scored a confident, finite prediction."
        ));
    }
    if n_nan > 0 {
        msg.push_str(&format!(
            " On {n_nan} of them CL or V is NaN: an observation there is predicted NaN once a \
             dose has arrived, which repels that subject's likelihood, and 0 before any dose."
        ));
    }
    msg.push_str(
        " NONMEM would refuse these records: PREDPP rejects a non-positive PK parameter as an \
         error. Check the individual-parameter model — a linear covariate term such as \
         CL = TVCL * (1 + THETA * (AGE - 40)) can go negative on one record, and a covariate \
         value the expression cannot use gives NaN — and prefer a form that keeps CL and V \
         positive, such as an exponential or power model.",
    );
    let entry = warning_entry(
        WarningCode::DegenerateClearanceOrVolume,
        msg.clone(),
        Some(serde_json::json!({
            "model": model.pk_model.canonical_name(),
            "n_records": n_records,
            "n_zero_records": n_zero,
            "n_nan_records": n_nan,
            "subjects": hits
                .iter()
                .map(|(id, records)| serde_json::json!({
                    "id": id,
                    "times": records.iter().map(|r| r.0).collect::<Vec<_>>(),
                    "nan_times": records.iter().filter(|r| r.1).map(|r| r.0).collect::<Vec<_>>(),
                }))
                .collect::<Vec<_>>(),
        })),
    );
    Some((msg, entry))
}

/// The `W_` token that opens the post-fit ODE-solver diagnostics message, and the string
/// [`classify_warning`](crate::types::classify_warning) keys the `ode_solver` code off.
const ODE_SOLVER_WARNING_TOKEN: &str = "W_ODE_SOLVER_DIAGNOSTICS";

/// Which pass deposited the [`crate::ode::OdeSolverStats`] a solver-diagnostics message is
/// built from (#1304).
///
/// The counters are the same on every pass; what differs is what the message may claim about
/// them. `fit()`'s post-fit sweep runs at the *final estimates* over every subject once;
/// `predict()` / `simulate()` run at whatever parameters the caller passed, and `simulate()`
/// integrates `n_sim` replicates of each subject rather than one. Hard-coding the post-fit
/// wording and then reusing the function from the other entry points would have told a
/// `predict()` caller their *fit* had a problem — at parameters no fit ever visited.
///
/// The variants are exactly the entry points that open a
/// [`crate::ode::solver::SolverStatsScope`], and
/// `the_production_scope_sites_are_the_phases_this_enum_lists` pins that correspondence against
/// the source — so a new scope cannot be opened without choosing a phase for it, which is the
/// #1304 defect in reverse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SolverStatsPhase {
    /// `fit()`'s post-fit prediction sweep (plus the one sensitivity-sweep counter).
    PostfitPredictions,
    /// One [`crate::api::predict_diag`] pass.
    Predict,
    /// One [`crate::api::predict_survival_diag`] pass (#2164).
    #[cfg(feature = "survival")]
    PredictSurvival,
    /// One [`crate::api::simulate_with_options_diag`] pass.
    Simulate,
    /// One [`crate::api::simulate_adaptive`] pass.
    SimulateAdaptive,
    /// One [`crate::api::simulate_with_uncertainty_diag`] run, over every parameter draw.
    SimulateUncertainty,
}

impl SolverStatsPhase {
    /// The `phase` field of the warning's structured `details` payload.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::PostfitPredictions => "postfit_predictions",
            Self::Predict => "predict",
            #[cfg(feature = "survival")]
            Self::PredictSurvival => "predict_survival",
            Self::Simulate => "simulate",
            Self::SimulateAdaptive => "simulate_adaptive",
            Self::SimulateUncertainty => "simulate_with_uncertainty",
        }
    }

    /// Where in parameter space the counters were collected, as a prepositional phrase the
    /// message drops in after "the ODE solver …".
    ///
    /// Only the post-fit sweep may say "final estimates": it is the only phase that runs after
    /// an optimizer. Everywhere else the parameters are the caller's argument, and a fit may
    /// never have happened at all.
    fn at_label(self) -> &'static str {
        match self {
            Self::PostfitPredictions => "at the final estimates",
            Self::Predict | Self::Simulate | Self::SimulateAdaptive => "at the supplied parameters",
            #[cfg(feature = "survival")]
            Self::PredictSurvival => "at the supplied parameters",
            // Many parameter sets, none of them the caller's argument as such.
            Self::SimulateUncertainty => "at the drawn parameter sets",
        }
    }

    /// What a wrongly integrated pass returns, as the object of "… and return …" (#3196
    /// review): only a fit has an OFV.
    fn wrong_result(self) -> &'static str {
        match self {
            Self::PostfitPredictions => "a wrong OFV",
            Self::Predict => "wrong predictions",
            #[cfg(feature = "survival")]
            Self::PredictSurvival => "wrong predictions",
            Self::Simulate | Self::SimulateAdaptive | Self::SimulateUncertainty => {
                "wrong simulated trajectories"
            }
        }
    }

    /// What paid for a discarded escalation *and* the re-solve that replaced it, as the
    /// subject of "… paid for both solves".
    ///
    /// The clause used to say "the fit" unconditionally, which is false from every phase but
    /// one — a `predict()` caller has not run a fit, and telling them one paid for something
    /// invents a run that never happened. Split out rather than reworded into a passive
    /// ("both solves were paid for") because *who* absorbed the cost is the actionable part:
    /// on a `simulate()` it is this call, repeated per replicate.
    fn payer(self) -> &'static str {
        match self {
            Self::PostfitPredictions => "the fit",
            Self::Predict => "this predict() pass",
            #[cfg(feature = "survival")]
            Self::PredictSurvival => "this predict_survival() pass",
            Self::Simulate => "this simulate() pass",
            Self::SimulateAdaptive => "this simulate_adaptive() run",
            Self::SimulateUncertainty => "this simulate_with_uncertainty() run",
        }
    }

    /// The sentence naming which pass produced the counters, so a reader can tell a
    /// one-per-subject sweep from an `n_sim`-replicate one.
    ///
    /// Attached to **both** severities. It was on the warning only at first, so the
    /// informational escalation note — the more common message on a stiff model — named no pass
    /// at all and its counters read as the fit's wherever they came from.
    fn provenance(self) -> &'static str {
        match self {
            Self::PostfitPredictions => {
                "Counters are from the post-fit prediction pass over all subjects."
            }
            Self::Predict => "Counters are from this predict() pass over all subjects.",
            #[cfg(feature = "survival")]
            Self::PredictSurvival => {
                "Counters are from this predict_survival() pass over all subjects."
            }
            Self::Simulate => {
                "Counters are from this simulate() pass over all subjects and replicates."
            }
            Self::SimulateAdaptive => {
                "Counters are from this simulate_adaptive() pass over all subjects and \
                 replicates."
            }
            Self::SimulateUncertainty => {
                "Counters are from this simulate_with_uncertainty() run over all parameter \
                 draws, subjects and replicates."
            }
        }
    }
}

/// The token for the *informational* half — `auto` escalated and it worked.
///
/// A separate token rather than a shared one because severity has to survive the round trip:
/// [`classify_warning`](crate::types::classify_warning) sees only the message text, so a
/// consumer that re-classifies from `FitResult.warnings` (reading back a `{model}-fit.yaml`,
/// say) would otherwise promote this note to a `Warning`.
const ODE_SOLVER_INFO_TOKEN: &str = "W_ODE_SOLVER_ESCALATION_NOTE";

/// The fit's count of solves that stopped short of their last requested time, or `None` when
/// every solve finished: `during` over the whole run up to the post-fit pass (the starts, the
/// searches, the samplers, the covariance step), and those of `at_estimates`, that pass's own.
///
/// The post-fit counters cannot tell the first half: such a solve makes its point unusable, so
/// a fit passes through it and ends where every solve finishes, having been turned away from
/// points that may be good ones. Divergences are not counted, on either side: no step budget
/// repairs them, and `W_ODE_SOLVER_DIAGNOSTICS` reports the ones at the estimates.
///
/// `foce_at_zero`: a FOCE stage held its residual variance at the prediction for `η = 0`, a solve
/// FOCEI does not make (#3767).
pub(crate) fn unfinished_solves_warning(
    during: usize, at_estimates: &crate::ode::OdeSolverStats, max_steps: usize, foce_at_zero: bool,
) -> Option<(String, WarningEntry)> {
    let at = at_estimates.stopped_short_segments();
    if during == 0 && at == 0 {
        return None;
    }
    let consequence = if at == 0 {
        "Every solve at the final estimates finished, but the fit was kept away from the \
         parameter values where one did not"
    } else {
        "At the final estimates some predictions (PRED or IPRED) of the subjects they belong to \
         may be NaN; without its individual predictions a subject has no usable objective"
    };
    let focei = if foce_at_zero {
        " FOCE without interaction also needs the solve at eta = 0; where only that one stops, \
         method = focei avoids it."
    } else {
        ""
    };
    let msg = format!(
        "W_ODE_SOLVE_UNFINISHED: {during} ODE solve(s) during the fit and {at} at the final \
         estimates stopped before their last requested time, most often because they used up \
         ode_max_steps ({max_steps}). The times a solve did not reach are NaN, so the point it \
         was made at is rejected, not scored. {consequence}. Raise ode_max_steps, loosen \
         ode_reltol, or name a stiff ode_method (rodas5p, rodas4, rosenbrock23).{focei} If a state reaches 0 and its \
         elimination is not smooth there (a power below 1, or a switch such as if (x > 0)), no \
         setting helps reliably: write the elimination so that it falls smoothly to 0."
    );
    let details = serde_json::json!({
        "unfinished_during_fit": during,
        "unfinished_at_estimates": at,
        "ode_max_steps": max_steps,
    });
    let entry = warning_entry(WarningCode::OdeSolver, msg.clone(), Some(details));
    Some((msg, entry))
}

/// Whether a fit integrates an `[odes]` system at all — and therefore whether the post-fit
/// pass has any solver statistics to collect.
///
/// The twin matters: a closed-form transit / inverse-Gaussian model carries no `ode_spec` of
/// its own, but its time-varying-covariate / `TIME` / IOV / SS subjects integrate the
/// [`AbsorptionOdeEquivalent`] — which `sync_ode_solver_opts` configures with the same
/// tolerances and the same `stiff_abort_after` budget. Gating on `ode_spec` alone would let
/// exactly those rerouted subjects clamp, escalate, or abort with nothing reported.
pub(crate) fn integrates_odes(model: &CompiledModel) -> bool {
    model.ode_spec.is_some() || model.absorption_ode_equivalent.is_some()
}

/// The `FitOptions` view [`ode_solver_diagnostics_warning`] reads, for an entry point that has
/// no `FitOptions` at all (#1304).
///
/// `predict()` / `simulate()` / `simulate_adaptive()` take no fit options: the solver settings
/// they run at are the ones stamped onto the model's [`OdeSpec`](crate::ode::predictions::OdeSpec)
/// at parse time (`sync_ode_solver_opts`), so the message must name *those*, not
/// `FitOptions::default()`'s. Naming the defaults would tell a user running
/// `ode_method = rodas5p` from their model file that `ode_method = auto` had misbehaved.
///
/// Only three fields are read back out — `ode_method`, `ode_stiff_abort_after` and `ode_reltol`
/// (which stiff method `auto` escalates to, #3206) — and that is asserted, not assumed:
/// `the_solver_warning_reads_only_the_options_this_view_carries` scans the function's source,
/// so a fourth `options.` read fails the test rather than silently
/// reporting a default through this view.
///
/// A closed-form model with an [`AbsorptionOdeEquivalent`](crate::types::AbsorptionOdeEquivalent)
/// carries no `ode_spec` of its own but integrates the twin (#814), so the twin's settings are
/// the fallback. A model that integrates nothing never reaches here — the caller gates on
/// [`integrates_odes`] before opening a scope at all.
pub(crate) fn solver_reporting_options(model: &CompiledModel) -> FitOptions {
    let spec = model.ode_spec.as_ref().or_else(|| {
        model.absorption_ode_equivalent.as_ref().and_then(|eq| eq.built().ode_spec.as_ref())
    });
    let solver = spec.map(|s| s.effective_solver_opts()).unwrap_or_default();
    FitOptions {
        ode_method: solver.method,
        ode_stiff_abort_after: solver.stiff_abort_after,
        ode_reltol: solver.reltol,
        ..Default::default()
    }
}

/// The `FitOptions` view [`ode_solver_diagnostics_warning`] reads in `fit()`: each of the
/// fields it reads is the caller's value where the caller set one, and otherwise the model
/// file's pin ([`solver_reporting_options`]), the same rule the integrator applies through
/// `FitOptions::ode_solver_override` (#1212). Reading the caller's options straight through
/// would name `ode_method = auto` for a model that pins `rk45` and is fitted with default
/// options (#3273).
pub(crate) fn fit_reporting_options(model: &CompiledModel, options: &FitOptions) -> FitOptions {
    let set = options.ode_solver_override();
    let pinned = solver_reporting_options(model);
    FitOptions {
        ode_method: set.method.unwrap_or(pinned.ode_method),
        ode_stiff_abort_after: set.stiff_abort_after.unwrap_or(pinned.ode_stiff_abort_after),
        ode_reltol: set.reltol.unwrap_or(pinned.ode_reltol),
        ..options.clone()
    }
}

/// Every diagnostic a non-`fit()` entry point can report (#1280 / #1304).
///
/// **One implementation, five callers.** `predict_diag`, `predict_survival_diag` (#2164),
/// `simulate_with_options_diag`, `simulate_adaptive` and `simulate_with_uncertainty_diag`
/// (#1645) all report exactly this list, so a diagnostic added to any source below reaches all
/// five at once and none of them can carry a different subset than the others —
/// `every_diagnostic_carrying_entry_point_reports_the_same_bundle` asserts that equality across
/// them on a fixture that trips both halves.
///
/// # What is in it, and what is not
///
/// The rule is **a finding about the model or the data is carried; a finding about the fit's
/// configuration or the optimizer's start is not** — because on these entry points there is no
/// fit and no optimizer, so such a finding would be about something that is not happening.
///
/// Carried, in `fit()`'s own order (`api::fit`):
///
/// 1. [`CompiledModel::parse_warnings`](crate::types::CompiledModel::parse_warnings) — e.g.
///    `W_ABSORPTION_TWIN_DECLINED`, which changes what a *prediction* does.
/// 2. [`Population::warnings`](crate::types::Population::warnings), through the same
///    `reader_warning_suppressed` filter `fit()` and `ferx check` use, so all three suppress
///    exactly the same reader findings. `W_CMT_DEFAULTED` is the one that filter
///    actually withholds — from a model where `CMT` selects nothing (#1009);
///    `W_ADDL_MISSING_II` and `W_IOV_OCC_MISSING` pass through it unchanged. One
///    qualification since #1409: that filter takes a `&FitOptions` for the one
///    `W_CMT_DEFAULTED` channel that lives on the options rather than on the model — a
///    `[data_selection]` clause comparing `CMT` — and these entry points have none, so it is
///    passed a default. See the call site. On `simulate_adaptive` alone `W_NO_DOSES` is
///    withheld as well (#1645). Its observation — zero dose events parsed although scored
///    observations are present — is true there, but its advice (check the dataset for an
///    `AMT` column with dose rows) is not: the controller supplies the regimen, so a dose-free
///    dataset is the expected input on that entry point.
/// 3. [`crate::api::check_model_data_warnings`] — the `W_STEADY_STATE_*` / `W_SDE_*` /
///    `W_MODELED_*` / `W_COMPARTMENT_FREE_DOSES` /
///    `W_PER_CMT_UNMATCHED` / `W_OBS_CMT_UNREAD` / `W_OBS_CMT_NOT_PREDICTED` bundle. `W_PER_CMT_UNMATCHED` is the
///    one whose membership was argued rather than inherited (#1405 review): a declared
///    per-CMT entry that no observation matched is a statement about the model and the
///    data the caller handed in, and `predict()` dispatches through the same map, so the
///    entry is exactly as inert there as in a fit. Its mirror `W_OBS_CMT_UNREAD` and
///    `W_OBS_CMT_NOT_PREDICTED` (#3621) are the same kind of statement, so they ride along. Each has a
///    `predict_and_simulate_report_it_too` pinning it on both paths.
///    Followed by `W_NEGATIVE_LAGTIME`, the non-fit severity of `fit()`'s
///    `E_NEGATIVE_LAGTIME` (#1189): one predicate, an error where data errors run and a
///    warning where the lag is served.
/// 4. [`crate::api::check_experimental_features`] — data-independent; a feature is
///    experimental whichever door you use it through.
/// 5. The ODE-solver diagnostics of the pass that just ran.
///
/// **Deliberately not carried**, and the reason is structural rather than editorial:
///
/// * The warning half of `check_model_options`. It takes a `&FitOptions` these entry points do
///   not have, and synthesizing one would report findings about *defaults the caller never
///   chose* — the same trap [`solver_reporting_options`] exists to avoid. Its subject is an
///   estimator/optimizer combination that is not running (`W_GN_NO_RANDOM_EFFECTS` and
///   friends).
/// * The warning half of `check_packed_start_in_box` (#1251). Its subject is the packed vector
///   the **outer optimizer** starts from; nothing is packed on a prediction or a simulation.
/// * `fit()`'s operational notes — the FD-fallback count, the thread-count hint, the
///   covariance-step cost estimate, the NLopt availability probe. All describe a run that is
///   not happening.
///
/// `the_bundle_carries_every_model_and_data_source_fit_carries` pins (1)–(4) end to end, and
/// `the_bundle_excludes_the_findings_that_are_about_a_fit` pins the exclusions, so this comment
/// cannot quietly stop matching the code.
///
/// Within what it carries the list is **not** filtered per entry point. The one exception,
/// `W_NO_DOSES` on `simulate_adaptive` (item 2), is a finding whose advice is wrong on that
/// entry point's expected input, which is a different test from reading oddly. Dropping a code
/// because it reads oddly outside a fit is the special-case-on-shared-infrastructure arrangement that
/// produced the "which entry point sees which finding" confusion #1280 was filed about. Two
/// members are phrased for a fit (`W_ADDITIVE_INIT_SCALE` advises on optimizer basins;
/// `W_MODELED_*_NONPOSITIVE` calls its values "initial estimates"), and they are still true of
/// the numbers being served — a σ_add that cannot absorb the data is as visible in a simulated
/// DV column as in a fit.
///
/// `stats` is what the caller's [`crate::ode::solver::SolverStatsScope`] collected; pass
/// `OdeSolverStats::default()` on a model that integrates nothing (no scope, no counters, no
/// warning — `ode_solver_diagnostics_warning` returns `None` on an all-zero payload).
pub(crate) fn non_fit_diagnostics(
    model: &CompiledModel, population: &Population, params: &ModelParameters,
    stats: &crate::ode::OdeSolverStats, phase: SolverStatsPhase,
) -> Vec<String> {
    let mut out: Vec<String> = model.parse_warnings.clone();
    // No `[data_selection]` clauses: these entry points are handed a `Population` the
    // caller already read, so whether a filter consumed the resolved `CMT` on the way
    // in is not visible from here. Every other `W_CMT_DEFAULTED` channel is a property
    // of the model and is answered in full; only `CmtConsumer::DataSelectionFilter` is
    // dark on this path, for the same structural reason `check_model_options` is
    // excluded wholesale — there is no `&FitOptions` to read, and synthesizing one
    // would report on defaults the caller never chose (#1409). Built once rather than
    // inside the closure, which would rebuild it per warning.
    let no_selection = FitOptions::default();
    out.extend(
        population
            .warnings
            .iter()
            .filter(|w| !crate::api::validation::reader_warning_suppressed(model, &no_selection, w))
            // The adaptive driver's controller supplies the whole regimen, so a dataset that
            // carries only an observation grid is its expected input. `W_NO_DOSES` says that
            // zero dose events were parsed, which is true, and then advises checking the dataset
            // for an `AMT` column with dose rows, which is wrong here (#1645). Every other caller's regimen
            // can only come from the data. A controller that never doses is not this warning's
            // to report: it never described the run, and the empty dose ledger is visible.
            .filter(|w| {
                !(phase == SolverStatsPhase::SimulateAdaptive && w.starts_with("W_NO_DOSES"))
            })
            .cloned(),
    );
    out.extend(
        crate::api::check_model_data_warnings(model, population, params)
            .into_iter()
            .map(|d| d.message),
    );
    // `fit()` refuses a negative lag (`E_NEGATIVE_LAGTIME`, #1189); these entry points run no
    // data errors and serve it, so they report the same predicate as a warning.
    out.extend(
        crate::api::validation::negative_lagtime_warning(model, population, &params.theta)
            .map(|d| d.message),
    );
    out.extend(crate::api::check_experimental_features(model).into_iter().map(|d| d.message));
    if let Some((msg, _)) =
        ode_solver_diagnostics_warning(stats, &solver_reporting_options(model), phase)
    {
        out.push(msg);
    }
    out
}

/// The token of [`fd_h_not_tightened_warning`]; `classify_warning` matches it.
const FD_H_NOT_TIGHTENED_TOKEN: &str = "W_FD_JACOBIAN_NOT_TIGHTENED";

/// The warning for `redone` of `n_subjects` subjects whose finite-difference `H` at the final
/// estimates fell back to the fit's own ODE settings (#2701), or `None` when none did. The
/// wording holds for a fit tighter than the Jacobian's target too, whose tolerances are its own.
pub(crate) fn fd_h_not_tightened_warning(
    redone: usize, n_subjects: usize,
) -> Option<(String, WarningEntry)> {
    use crate::estimation::inner_optimizer::{
        ODE_FD_JACOBIAN_ABSTOL, ODE_FD_JACOBIAN_MAX_STEPS_FACTOR, ODE_FD_JACOBIAN_RELTOL,
    };
    if redone == 0 {
        return None;
    }
    let msg = format!(
        "{FD_H_NOT_TIGHTENED_TOKEN}: {redone} of {n_subjects} subjects' finite-difference \
         Jacobian could not be integrated cleanly at the final estimates, at no looser than \
         ode_reltol = {ODE_FD_JACOBIAN_RELTOL:.0e} / ode_abstol = \
         {ODE_FD_JACOBIAN_ABSTOL:.0e} with {ODE_FD_JACOBIAN_MAX_STEPS_FACTOR} times \
         ode_max_steps, and was taken at the fit's own ODE settings instead. Integration \
         error enters the objective's determinant term through this Jacobian, so the OFV \
         may be off. Raise ode_max_steps or ode_stiff_abort_after, or name a stiff \
         ode_method, so the solve can finish (#2701)."
    );
    let details = serde_json::json!({ "subjects": redone, "n_subjects": n_subjects });
    let entry = warning_entry(WarningCode::OdeSolver, msg.clone(), Some(details));
    Some((msg, entry))
}

/// The typed `W_ODE_OFV_NOT_SETTLED` warning for a tolerance check whose OFV moved (#2994), or
/// `None` when it did not. The text is
/// [`crate::estimation::ode_tolerance_check::not_settled_warning`]'s; the details carry both
/// objectives and both tolerance pairs so a consumer need not parse the message.
pub(crate) fn ode_ofv_not_settled_warning(
    s: &crate::estimation::ode_tolerance_check::OdeToleranceShift,
) -> Option<(String, WarningEntry)> {
    let msg = crate::estimation::ode_tolerance_check::not_settled_warning(s)?;
    let finite = |x: f64| x.is_finite().then_some(x);
    let details = serde_json::json!({
        "fit_ofv": finite(s.fit_ofv),
        "tight_ofv": finite(s.tight_ofv),
        "shift": finite(s.shift()),
        "fit_reltol": s.fit_reltol,
        "fit_abstol": s.fit_abstol,
        "tight_reltol": s.tight_reltol,
        "tight_abstol": s.tight_abstol,
        "inner_tol": s.inner_tol,
    });
    let entry = warning_entry(WarningCode::OdeSolver, msg.clone(), Some(details));
    Some((msg, entry))
}

/// The typed `W_ODE_OFV_SETTLEMENT_UNCHECKED` warning for a tolerance check that applied but
/// could not run (#2994 review r1): the scope carrying the tighter tolerance could not be built.
pub(crate) fn ode_ofv_not_checked_warning(
    u: &crate::estimation::ode_tolerance_check::Unchecked,
) -> (String, WarningEntry) {
    let msg =
        crate::estimation::ode_tolerance_check::not_checked_warning(&u.reason, u.ofv_unreliable);
    unchecked_entry(msg, &u.reason, u.ofv_unreliable)
}

/// The typed `W_ODE_OFV_SETTLEMENT_UNCHECKED` warning for a tolerance check the fit's own
/// options switched off (`ode_ofv_check = false`, #3157).
/// `ofv_unreliable`: the post-fit solver pass at the final estimates did not integrate cleanly.
pub(crate) fn ode_ofv_check_off_warning(ofv_unreliable: bool) -> (String, WarningEntry) {
    unchecked_entry(
        crate::estimation::ode_tolerance_check::check_off_warning(ofv_unreliable),
        "ode_ofv_check = false",
        ofv_unreliable,
    )
}

fn unchecked_entry(msg: String, reason: &str, ofv_unreliable: bool) -> (String, WarningEntry) {
    let details = serde_json::json!({ "reason": reason, "ofv_unreliable": ofv_unreliable });
    let entry = warning_entry(WarningCode::OdeSolver, msg.clone(), Some(details));
    (msg, entry)
}

/// The one place a non-`fit()` entry point decides whether to open a
/// [`crate::ode::solver::SolverStatsScope`] (#1304).
///
/// `None` when the model integrates nothing: entering a scope *activates* per-segment
/// recording, and a closed-form model has no segments to record — so the tee would be pure
/// overhead on the path that needs it least. Gating in one place is what keeps `predict()`,
/// `simulate()` and `simulate_adaptive()` from drifting into three different answers to "does
/// this model have solver statistics".
///
/// Read the counters with `scope.as_ref().map(|s| s.collected()).unwrap_or_default()` **while
/// the scope is still alive**; dropping it restores whatever scope was open outside.
pub(crate) fn solver_stats_scope(
    model: &CompiledModel,
) -> Option<crate::ode::solver::SolverStatsScope> {
    integrates_odes(model).then(crate::ode::solver::SolverStatsScope::enter)
}

/// Run `f` inside [`solver_stats_scope`], returning what it produced together with the counters
/// it deposited.
///
/// For the **serial** non-fit passes. `simulate()` and `simulate_adaptive()` both walk their
/// subjects in a plain `for` loop, because the RNG draw order is part of their contract, so one
/// scope covers the whole pass. A *parallel* pass cannot use this: the scope is thread-local,
/// so a scope opened here would see only the calling thread's work and report clean counters
/// for exactly the integrations it exists to surface. `predict()` therefore opens one scope per
/// subject task and merges, the same shape [`compute_subject_results`] uses.
///
/// `simulate_adaptive` uses [`solver_stats_scope`] directly rather than this wrapper: its loop
/// propagates `?` out of the enclosing function, which a closure cannot do. An early return
/// there simply drops the scope, which is right — nothing is reported on a run that failed.
pub(crate) fn with_solver_stats<T>(
    model: &CompiledModel, f: impl FnOnce() -> T,
) -> (T, crate::ode::OdeSolverStats) {
    let scope = solver_stats_scope(model);
    let out = f();
    let stats = scope.as_ref().map(|s| s.collected()).unwrap_or_default();
    (out, stats)
}

/// Turn the post-fit pass's [`OdeSolverStats`] into the fit's one ODE-solver warning (#1080
/// Part B item 2).
///
/// Until now no production path reported solver statistics at all: `auto` could escalate a
/// model's segments, have the escalation rejected, and re-solve explicitly, and the only trace
/// was in counters the test suite could read and a user could not. A rejected escalation in
/// particular is the single most actionable ODE diagnostic there is — the probe was right that
/// the segment is stiff and wrong about which method could integrate it — and it is the user,
/// not ferx, who can act on it by naming a different `ode_method`.
///
/// Two severities, because the two things being reported are not the same kind of event:
///
/// * **Warning** — a step clamped at `min_dt`, an escalation was discarded, its explicit
///   fallback also failed, a segment ended before its requested horizon, a segment was cut
///   short by `ode_stiff_abort_after`, or a walk was abandoned before integrating because its
///   timeline could not be ordered (#1234). Each means part of some subject's trajectory was
///   stepped over the tolerance, re-solved, or never produced, i.e. the integration was not
///   clean.
/// * **Info** — `auto` escalated and everything worked. Routine on a stiff model (the TMDD
///   `cr` testdata escalates 240 of 580 segments) and not a problem, but it *is* a decision
///   the user never asked for and could not otherwise see.
///
/// Every counter but one comes from the post-fit per-subject **prediction** pass, so they
/// describe the production dispatch (TV covariates, resets, the event-driven walker, IOV) at
/// the final estimates — one `f64` sweep, not the thousands of likelihood evaluations that
/// preceded it.
///
/// The exception is `auto_stiff_rejected_jets`: `f64` carries no jets, so no prediction sweep
/// can take that decision, and neither can a compiled plan's ODE loop, which integrates on the
/// value lane. `fit_inner` therefore never sets it (#3076: the per-subject sensitivity sweep
/// that once tried to read it observed only plans, and cost gigabytes). Only a caller that
/// solves at a dual type directly can hand this function a non-zero count.
///
/// A fit whose solver only misbehaved at parameter values the optimizer passed through and
/// left behind therefore reads clean here, which is the honest scope: the warning is about the
/// trajectories the fit *reports*, not about every one it visited.
pub(crate) fn ode_solver_diagnostics_warning(
    stats: &crate::ode::OdeSolverStats, options: &FitOptions, phase: SolverStatsPhase,
) -> Option<(String, WarningEntry)> {
    // Clamps taken inside escalations the guard discarded describe a trajectory nobody
    // received — the explicit re-solve replaced it — so they must not drive the clamp
    // clause below. They are reported through `auto_stiff_rejected` instead. A stall *is* the
    // rejection trigger, so without this subtraction every rejected escalation would be told
    // its predictions were inaccurate when the guard had just repaired them.
    let clamped = stats.kept_clamped_steps();
    let rejected = stats.auto_stiff_rejected;
    // The rejections only a dual solve could have taken (#1204): never set by `fit_inner`,
    // whose solves are `f64` or plans (#3076), so non-zero only from a caller solving at a
    // dual type. Reported as its own clause rather than folded into the
    // rejection wording above, because the remedy is the opposite one: an ordinary rejection
    // says "name a different stiff method", a jet rejection says naming one will not help.
    let rejected_jets = stats.auto_stiff_rejected_jets;
    let fallback_failed = stats.auto_fallback_failed;
    // Like clamps, an unfinished stiff attempt that the guard discarded did not reach the
    // caller. Only the explicit fallback (or a named/kept method) belongs in the returned-
    // trajectory clause.
    let unfinished_kept = stats.kept_unfinished_segments();
    let aborted = stats.stiff_aborted_segments;
    // `unfinished_kept` is a roll-up: a segment abandoned by `ode_stiff_abort_after` stops
    // while `t < tf`, so it is *also* an unfinished segment, and the abort clause below already
    // reports it with the budget that caused it. Report only the remainder here, so the clauses
    // partition the damaged segments instead of counting the aborted ones twice — a reader who
    // adds them up must get the number of segments, not double it. (The clamp clause counts
    // *steps*, so it cannot collide with a segment count the same way; its own segment-level
    // overlap is described in the wording below.)
    // Segments that stopped because a state went non-finite (#1539). Counted by the solver on
    // returned results only (a discarded escalation's are zeroed), disjoint from `aborted`, and a
    // subset of `unfinished_kept` — so it comes out of the remainder too. No solver setting
    // repairs one, which is why they get a clause of their own.
    let diverged = stats.diverged_segments;
    // Handed a non-finite state, so never started: the segments after one of the stops above,
    // which that stop's clause already covers, or a subject whose state was non-finite before
    // any solve (a dose or an initial condition), which only this count shows.
    let entered = stats.entered_non_finite_segments;
    let unfinished_other = stats.stopped_short_segments().saturating_sub(aborted);
    let never_started = if diverged + unfinished_other + aborted == 0 { entered } else { 0 };
    // Every damaged result is non-finite by the model's doing: no finite unfinished or aborted segment, and every
    // discarded escalation's explicit re-solve failed too (so none was repaired by the
    // fallback, which is the case the `rodas5p` advice is about). Then no `ode_method` or
    // tolerance advice is true — no stepper integrates `x → ∞` — and the clauses that carry it
    // drop it.
    //
    // A jet rejection (`rejected_jets`) is deliberately not a conjunct: its own clause already
    // says a different `ode_method` will not help, so keeping the knob advice beside it would
    // only restore a contradiction (#1577 review, row 1).
    let only_diverged = diverged + never_started > 0
        && unfinished_other == 0
        && aborted == 0
        && rejected == fallback_failed;
    // Walks abandoned before a driver was ever called, because the timeline could not be
    // ordered (#1189, counted since #1234). Disjoint from every counter above by construction:
    // those all describe a segment that *started*, and here none did — which is exactly why it
    // needs its own clause. Without it this is the one damaged outcome that leaves the whole
    // stats block at zero and so reads identical to a subject there was nothing to integrate
    // for. It is not part of the `unfinished_kept` roll-up either — an abandoned walk has no
    // segments at all, so folding it in would report it as a segment that started and stopped,
    // which is a different (and less alarming) failure than the one that happened.
    let abandoned = stats.abandoned_non_finite_timeline;
    let escalated = stats.auto_stiff_segments;
    // Segments whose stepper changed part-way through (#1080 Part C). Reported as a clause on
    // the escalation note rather than as a warning of its own: a mid-segment switch is `auto`
    // doing exactly what it is for on a model whose stiffness appears after the dose, and the
    // thing worth telling the user is that the decision was taken *later*, not that it was
    // taken at all.
    let switched = stats.auto_switched_segments;
    // Two wordings, because the two messages give the clause a different antecedent. The info
    // message has just said "escalated N segment(s)", so "N of them" reads correctly there; the
    // warning message ends on a list of clamped steps and abandoned segments, where "of them"
    // would attach to whichever clause happened to come last.
    let switched_info_clause = if switched > 0 {
        format!(
            " {switched} of them changed stepper part-way through the segment, because a \
             mid-segment re-probe disagreed with the verdict the segment started on \
             (ode_auto_switch)."
        )
    } else {
        String::new()
    };
    let switched_warn_clause = if switched > 0 {
        format!(
            " {switched} segment(s) changed stepper part-way through, because a mid-segment \
             re-probe disagreed with the verdict the segment started on (ode_auto_switch)."
        )
    } else {
        String::new()
    };
    // Split in two (#1234 review §2). Every counter but `abandoned` describes an integration
    // that *ran* and came back inaccurate; `abandoned` describes one that never started. The
    // difference decides both the lead-in verb and whether the solver-knob advice applies, so
    // the two cannot share one flag.
    let unclean_integration = clamped > 0
        || rejected > 0
        || rejected_jets > 0
        || fallback_failed > 0
        || unfinished_kept > 0
        || aborted > 0
        || diverged > 0;
    let unclean = unclean_integration || abandoned > 0;
    if !unclean && escalated == 0 {
        return None;
    }

    let details = Some(serde_json::json!({
        "phase": phase.as_str(),
        "ode_method": options.ode_method.as_str(),
        "attempted_steps": stats.attempted_steps,
        "accepted_steps": stats.accepted_steps,
        "rejected_steps": stats.rejected_steps,
        "min_step_clamped_steps": stats.min_step_clamped_steps,
        "stiff_min_step_clamped_steps": stats.stiff_min_step_clamped_steps,
        "discarded_clamped_steps": stats.discarded_clamped_steps,
        "kept_clamped_steps": clamped,
        "auto_stiff_segments": escalated,
        "auto_switched_segments": stats.auto_switched_segments,
        "auto_stiff_rejected": rejected,
        "auto_stiff_rejected_jets": rejected_jets,
        "auto_fallback_failed": fallback_failed,
        "unfinished_segments": stats.unfinished_segments,
        "discarded_unfinished_segments": stats.discarded_unfinished_segments,
        "kept_unfinished_segments": unfinished_kept,
        "stiff_aborted_segments": aborted,
        "abandoned_non_finite_timeline": abandoned,
        "diverged_segments": diverged,
        "entered_non_finite_segments": entered,
    }));

    if !unclean {
        // Escalation only: the probe fired, the stiff method coped, nothing was discarded.
        let msg = format!(
            "{ODE_SOLVER_INFO_TOKEN}: ode_method = auto escalated {escalated} integration \
             segment(s) to a stiff stepper {at}; every other segment used \
             {explicit}, no escalation was rejected, and no step clamped at the minimum step \
             size.{switched_info_clause} {provenance} Informational. The escalated \
             segments are the ones the stiffness probe judged stiff, a verdict that can be wrong \
             on a model that is not stiff. To skip the probe, name the stiff method \
             (ode_method = {stiff}, the one auto escalated to), which then runs every segment. \
             Pin {explicit} only if those segments are not stiff: on a stiff system it can \
             exhaust its step budget and leave them unfinished, or return {wrong}, which \
             W_ODE_SOLVER_DIAGNOSTICS reports. \
             Compare the results against a stiff method before keeping it.",
            explicit = crate::ode::OdeMethod::EXPLICIT_FALLBACK.as_str(),
            // #3206: the method `auto` escalates to, not a fixed pair.
            stiff = crate::ode::stiffness::stiff_method_for(&crate::ode::OdeSolverOptions {
                reltol: options.ode_reltol,
                ..Default::default()
            })
            .as_str(),
            wrong = phase.wrong_result(),
            at = phase.at_label(),
            provenance = phase.provenance(),
        );
        let entry = WarningEntry {
            severity: WarningSeverity::Info,
            category: WarningCode::OdeSolver,
            message: msg.clone(),
            source_method: None,
            details,
        };
        return Some((msg, entry));
    }

    let mut parts: Vec<String> = Vec::new();
    // A segment that stopped short returns an integrated prefix and a `NaN` tail.
    if diverged > 0 {
        parts.push(format!(
            "{diverged} returned segment(s) had a state become non-finite — the [odes] \
             right-hand side diverged — so every output time after that point is NaN rather \
             than an integrated value. The NaN covers every state of the segment, not only the \
             one that diverged: the states are integrated together, so none of them was \
             integrated past that point"
        ));
    }
    if never_started > 0 {
        parts.push(format!(
            "{never_started} segment(s) were handed a state that was already non-finite, so \
             nothing was integrated and every output time in them is NaN. Check the doses, the \
             [initial_conditions] and any bioavailability that feeds them"
        ));
    }
    // An abandoned walk returns no trajectory at all.
    if abandoned > 0 {
        parts.push(format!(
            "{abandoned} solver walk(s) were abandoned before integrating because the \
             subject's timeline could not be ordered — a NaN or infinite dose time, lagtime, \
             route lag, or infusion duration {at} — so those subjects' \
             predictions are NaN by construction, and they contributed nothing to any other \
             counter in this payload because nothing was integrated for them. This counts \
             walks, not subjects: one subject reaches more than one engine in this pass (its \
             predictions and its [odes] state readout are separate walks), so it contributes \
             more than one. Check the dose records and any exponential covariate model on ALAG \
             / F / D / R for a value that overflows at typical covariates",
            at = phase.at_label(),
        ));
    }
    if clamped > 0 {
        // When every damaged segment diverged, the "stability-limited" reading is the stepper
        // chasing a non-finite error norm down to `min_dt` — so only the mechanism is stated.
        let reading = if only_diverged {
            ""
        } else {
            ", so those segments are stability-limited rather than accuracy-limited"
        };
        parts.push(format!(
            "{clamped} step(s) clamped at the minimum step size — the local-error test failed \
             and the step was accepted anyway because dt could not shrink further{reading}"
        ));
    }
    if rejected > 0 {
        // The diagnosis is about a segment the stiff method could not integrate but some method
        // could. When every damaged segment diverged, it is not true: the escalation failed
        // because the state went non-finite, which no method integrates (#1577 review, row 2).
        let diagnosis = if only_diverged {
            ""
        } else {
            " — the stiff method it picked could not integrate them"
        };
        // What was observed is that the stiff attempt failed and the explicit re-solve
        // repaired the segment, so the advice names the explicit method (for the whole run only
        // when no stiff solution was kept), never another stiff one (#3158: the advice used to send users to `rodas5p`, which failed the same way).
        // Only a repaired segment supports it: one whose re-solve failed too is the
        // `fallback_failed` clause's.
        let repaired = rejected.saturating_sub(fallback_failed);
        let explicit = crate::ode::OdeMethod::EXPLICIT_FALLBACK.as_str();
        let next = if repaired == 0 {
            String::new()
        } else {
            let which =
                if fallback_failed > 0 { format!("{repaired} of them") } else { "them".into() };
            // Pinning the explicit method reproduces `auto`'s result only when `auto` kept no
            // stiff solution: every escalation rejected. Otherwise the kept ones are segments
            // the explicit method may not integrate, so the advice is to stay on `auto`.
            let kept = escalated.saturating_sub(rejected);
            let pin = if kept == 0 {
                format!(
                    ", so naming ode_method = {explicit} gives the same result without the \
                     discarded stiff attempts"
                )
            } else {
                format!(
                    ". Keep ode_method = auto rather than naming {explicit} for the whole run: \
                     auto kept the stiff solution of the other {kept} escalation(s), which \
                     {explicit} may not integrate"
                )
            };
            format!(
                "; {explicit}, which auto fell back to, integrated {which}{pin}. Naming a stiff \
                 method (rodas5p, rosenbrock23, rodas4) explicitly is not the remedy: a named \
                 method has no fallback, so it returns whatever it could integrate",
            )
        };
        parts.push(format!(
            "{rejected} of {escalated} stiff escalation(s) chosen by ode_method = auto were \
             discarded as unusable and re-solved with {explicit}{diagnosis}, and {payer} paid \
             for both solves (the {discarded} step(s) those attempts clamped are not in the \
             count above: the guard replaced the trajectory they produced){next}",
            explicit = crate::ode::OdeMethod::EXPLICIT_FALLBACK.as_str(),
            discarded = stats.discarded_clamped_steps,
            payer = phase.payer(),
        ));
    }
    if rejected_jets > 0 {
        // Self-contained, and deliberately not "N of the M rejections above": those come from
        // the post-fit *prediction* sweep and this counter from a dual *sensitivity* solve,
        // so the two are not nested and phrasing them as a subset would invent a
        // relationship the numbers do not have. The remedy differs too — the clause above
        // sends the user to another `ode_method`, and this one explicitly tells them not to
        // bother, so the wording has to stand on its own or the two read as contradicting.
        parts.push(format!(
            "{rejected_jets} segment(s) of the analytic-sensitivity solve were discarded and \
             re-solved with {explicit}: their predicted values were all finite while their \
             analytic derivatives — the gradients FOCE/FOCEI differentiate — had overflowed to \
             inf/NaN. The stiff method integrated those segments; the trajectory simply reached \
             a magnitude the sensitivities cannot represent, so naming a different ode_method \
             will not help. Check the model's units and scaling (a state in ng rather than mg, \
             an unbounded growth term, a rate constant on the wrong clock) before trusting the \
             estimates. This count comes from a sensitivity solve and is separate from the \
             escalation counts reported above",
            explicit = crate::ode::OdeMethod::EXPLICIT_FALLBACK.as_str(),
        ));
    }
    if fallback_failed > 0 {
        // Deliberately self-contained rather than "N of those explicit re-solves": the clause
        // it would lean on is the `rejected` one, and `parts` is joined in whatever order the
        // counters happen to be non-zero.
        parts.push(format!(
            "{fallback_failed} segment(s) had both attempts fail — the discarded stiff \
             escalation and the {explicit} re-solve that replaced it were both unusable, so no \
             clean trajectory existed and the returned result is the unfinished or non-finite \
             {explicit} fallback",
            explicit = crate::ode::OdeMethod::EXPLICIT_FALLBACK.as_str(),
        ));
    }
    if unfinished_other > 0 {
        parts.push(format!(
            "{unfinished_other} returned segment(s) stopped before their requested end time, so \
             every output time after that point is NaN — they exhausted ode_max_steps, or could \
             not form a step at the minimum step size; segments abandoned by \
             ode_stiff_abort_after are counted in their own clause instead of this one"
        ));
    }
    if aborted > 0 {
        parts.push(format!(
            "{aborted} segment(s) were abandoned early by ode_stiff_abort_after{budget}, which \
             bounds their cost and leaves their remaining output times NaN",
            budget = options.ode_stiff_abort_after.map(|b| format!(" = {b}")).unwrap_or_default(),
        ));
    }

    // The lead-in has to survive the abandoned-only case: "did not integrate cleanly"
    // understates a walk that never integrated at all and whose predictions are every one
    // `NaN`.
    let lead = if unclean_integration {
        "did not integrate cleanly"
    } else {
        "did not produce a usable integration"
    };
    // #1234 review §2: the solver-knob advice is about an integration that ran badly, and
    // saying it unconditionally contradicted this PR's own `docs/model-file/ode-models.qmd`
    // ("It is not an `ode_method` problem and no solver setting fixes it") — as the *last*
    // sentence of the message and the only one naming concrete knobs. So it is attached to
    // the counters it is true of, and an abandoned walk gets the advice that applies to it.
    // A jet rejection is not one of them (#1347): it counts toward `unclean_integration`
    // because a discard and re-solve did happen, but its own clause says naming a different
    // `ode_method` will not help, so it must not reach this sentence on its own.
    let knob_advice_applies =
        clamped > 0 || rejected > 0 || fallback_failed > 0 || unfinished_kept > 0 || aborted > 0;
    let solver_knob_advice = if knob_advice_applies && !only_diverged {
        " Consider a different ode_method, a larger ode_max_steps, a looser ode_reltol / \
         ode_abstol, or checking the parameter estimates that produce these dynamics."
    } else {
        ""
    };
    let abandoned_advice = if abandoned > 0 {
        " The abandoned walk(s) are not an ode_method or tolerance problem — nothing was \
         integrated for them, so no solver setting changes the outcome; fix the record or \
         the parameter that produces the non-finite time."
    } else {
        ""
    };
    // #1539: the one unfinished shape no solver setting repairs, so its advice is the model's.
    let diverged_advice = if diverged > 0 {
        " The diverged segment(s) are not an ode_method or tolerance problem — no stepper \
         integrates past a state that has become non-finite; check the [odes] right-hand \
         side and the parameter values that drive it."
    } else {
        ""
    };
    let msg = format!(
        "{ODE_SOLVER_WARNING_TOKEN}: the ODE solver {lead} {at} \
         (ode_method = {method}): {body}. {provenance}\
         {solver_knob_advice}{diverged_advice}{abandoned_advice}{switched_warn_clause}",
        at = phase.at_label(),
        method = options.ode_method.as_str(),
        body = parts.join("; "),
        provenance = phase.provenance(),
    );
    let entry = warning_entry(WarningCode::OdeSolver, msg.clone(), details);
    Some((msg, entry))
}

/// Extract standard errors from covariance matrix on the packed parameter scale,
/// then transform back to the original scale via delta method.
pub(crate) fn extract_standard_errors(
    cov: &Option<DMatrix<f64>>, template: &ModelParameters,
) -> (Option<Vec<f64>>, Option<Vec<f64>>, Option<Vec<f64>>, Option<Vec<f64>>) {
    let cov = match cov {
        Some(c) => c,
        None => return (None, None, None, None),
    };

    let n = cov.nrows();
    let n_theta = template.theta.len();
    let n_eta = template.omega.dim();
    let n_sigma = template.sigma.values.len();

    // SE on packed scale
    let se_packed: Vec<f64> = (0..n)
        .map(|i| {
            let v = cov[(i, i)];
            if v > 0.0 {
                v.sqrt()
            } else {
                0.0
            }
        })
        .collect();

    // Theta: SE on original scale. Log-packed thetas (lower bound >= 0) are
    // optimized as x = log(theta), so SE(theta) = theta * SE(x) (delta method).
    // Identity-packed thetas (negative lower bound — e.g. covariate exponents,
    // exposure–hazard slopes) are optimized on the natural scale already, so
    // SE(theta) = SE(x): multiplying by the estimate would mis-scale it (and
    // flip the sign for a negative estimate). See `theta_packs_log`.
    let se_theta: Vec<f64> = (0..n_theta)
        .map(|i| {
            // Guard a truncated `cov` (fewer rows than `template.theta`) the same
            // way the omega/sigma/kappa branches below do — report 0.0 rather than
            // panicking away an otherwise-converged fit.
            if i >= n {
                0.0
            } else {
                theta_se_from_packed(cov[(i, i)], template.theta[i], template.theta_lower[i])
            }
        })
        .collect();

    // Omega: SE via multivariate delta method on Cholesky parameterization.
    //
    // Ω = L L^T, so omega_ij = Σ_{k≤min(i,j)} L_ik * L_jk.
    // Packed params: x = log(L_ii) for diagonals, x = L_ij for off-diags.
    // SE²(omega_ij) = g^T * C_omega * g, where g = ∂omega_ij/∂x.
    //
    // For diagonal omega the off-diagonal L elements are zero, so the formula
    // simplifies to the original: SE(omega_ii) = 2 * omega_ii * SE(log L_ii).
    // For block omega we compute the full lower triangle.
    let omega_start = n_theta;
    let se_omega: Vec<f64> = if template.omega.diagonal {
        (0..n_eta)
            .map(|i| {
                let idx = omega_start + i;
                if idx < n {
                    2.0 * template.omega.matrix[(i, i)] * se_packed[idx]
                } else {
                    0.0
                }
            })
            .collect()
    } else {
        let n_lt = omega_packed_len(n_eta, false);

        // Extract omega sub-block of the full covariance matrix.
        let cov_omega = cov.view((omega_start, omega_start), (n_lt, n_lt));

        // Row r of the Jacobian is ∂omega_{ij}/∂x for the r-th lower-triangle
        // element — single source: `omega_cholesky_jacobian`, which the
        // natural-scale correlation gate (`natural_scale_covariance`) shares.
        let jac = omega_cholesky_jacobian(&template.omega.chol);
        let mut se_vec = Vec::with_capacity(n_lt);
        for r in 0..n_lt {
            let grad = jac.row(r);
            // SE²(omega_{ij}) = g^T * C_omega * g
            let mut var = 0.0;
            for a in 0..n_lt {
                if grad[a] == 0.0 {
                    continue;
                }
                for b in 0..n_lt {
                    if grad[b] == 0.0 {
                        continue;
                    }
                    var += grad[a] * cov_omega[(a, b)] * grad[b];
                }
            }
            se_vec.push(if var > 0.0 { var.sqrt() } else { 0.0 });
        }
        se_vec
    };

    // Sigma: SE via delta method (log-transformed)
    let sigma_start = omega_start + omega_packed_len(n_eta, template.omega.diagonal);
    let se_sigma: Vec<f64> = (0..n_sigma)
        .map(|i| {
            let idx = sigma_start + i;
            if idx < n {
                template.sigma.values[i] * se_packed[idx]
            } else {
                0.0
            }
        })
        .collect();

    // IOV (kappa): SE for diagonal variances of omega_iov.
    //
    // The packed Cholesky layout is column-major (see `pack_params`); the flat
    // index of `L[i,i]` within the IOV block is `chol_lt_idx(i, i, n_kappa)` (the
    // single source of that offset — do not re-spell the formula here).
    // Same delta-method approximation as `se_omega`: SE(var_i) ≈ 2 * var_i * SE(log L_ii),
    // which is exact for diagonal IOV and a first-order approximation for block_kappa.
    // Off-diagonal covariance SEs are not currently reported (matches BSV omega).
    let kappa_start = sigma_start + n_sigma;
    let se_kappa: Option<Vec<f64>> = template.omega_iov.as_ref().map(|iov| {
        let n_kappa = iov.dim();
        (0..n_kappa)
            .map(|i| {
                let idx = if iov.diagonal {
                    kappa_start + i
                } else {
                    kappa_start + chol_lt_idx(i, i, n_kappa)
                };
                if idx < n {
                    2.0 * iov.matrix[(i, i)] * se_packed[idx]
                } else {
                    0.0
                }
            })
            .collect()
    });

    (Some(se_theta), Some(se_omega), Some(se_sigma), se_kappa)
}

/// Standard errors of a `[mixture]` fit's per-class overrides (#2833), parallel to
/// [`FitResult::mixture_overrides`](crate::types::FitResult::mixture_overrides) and on its
/// scales. Each override packs `ln` of its class's standard deviation — an Ω override the
/// Cholesky diagonal `ln L_ee`, a σ override `ln σ` — so the delta method gives
/// `SE(var) = 2·var·SE(packed)` for Ω and `SE(σ) = σ·SE(packed)` for Σ.
///
/// The Ω rule is exact only because an Ω override is accepted on a **diagonal** base
/// alone (the parser refuses one on a block Ω, `mixture_block_omega_override_rejected`):
/// there `L_ee = sd`. Lifting that refusal makes this formula wrong.
///
/// Rows come from [`mixture_override_params`](crate::estimation::parameterization::mixture_override_params),
/// so the offsets are the packed-segment helpers', never re-spelled here. A fixed override
/// reports `0.0`, as a pinned θ/Ω/σ does. `None` with no override or no matrix.
pub(crate) fn extract_mixture_override_se(
    cov: &Option<DMatrix<f64>>, template: &ModelParameters,
) -> Option<Vec<f64>> {
    let mix = template.mixture.as_ref()?;
    let params = crate::estimation::parameterization::mixture_override_params(template);
    if params.is_empty() {
        return None;
    }
    let cov = cov.as_ref()?;
    let n = cov.nrows();
    Some(
        params
            .iter()
            .map(|p| {
                let idx = p.packed_index;
                // A truncated `cov` reports 0.0, as the other `se_*` extractions do.
                if p.fixed || idx >= n {
                    return 0.0;
                }
                let var = cov[(idx, idx)];
                let se_packed = if var > 0.0 { var.sqrt() } else { 0.0 };
                let c = p.class - 1;
                match p.kind {
                    crate::types::ParameterKind::Omega => {
                        2.0 * mix.omega[c].matrix[(p.index, p.index)] * se_packed
                    }
                    _ => mix.sigma[c].values[p.index] * se_packed,
                }
            })
            .collect(),
    )
}

/// Standard errors for the estimated `block_sigma` correlations (#847), on the
/// natural ρ scale.
///
/// Kept apart from [`extract_standard_errors`] rather than widening its tuple:
/// the ρ block is packed **last** (after Ω_IOV and the mixture overrides), so it
/// needs its own offset — [`rho_packed_start`] — and none of that tuple's
/// existing offsets.
///
/// The packed coordinate is the Fisher-z `z = atanh(ρ)`, so the delta method
/// gives `SE(ρ) = SE(z)·|dρ/dz| = SE(z)·(1 − ρ²)`. A `FIX`ed correlation is
/// excluded from the reduced-Hessian free set and reports `0.0`, exactly like a
/// pinned theta/omega/sigma.
pub(crate) fn extract_residual_correlation_se(
    cov: &Option<DMatrix<f64>>, template: &ModelParameters,
) -> Option<Vec<f64>> {
    if template.residual_correlations.is_empty() {
        return None;
    }
    let cov = cov.as_ref()?;
    let n = cov.nrows();
    let start = rho_packed_start(template);
    Some(
        template
            .residual_correlations
            .iter()
            .enumerate()
            .map(|(k, corr)| {
                let idx = start + k;
                // Guard a truncated `cov` the same way the theta/omega/sigma
                // branches above do — report 0.0, never panic away a fit.
                if idx >= n {
                    return 0.0;
                }
                let var = cov[(idx, idx)];
                if var > 0.0 {
                    var.sqrt() * rho_chain(corr.rho)
                } else {
                    0.0
                }
            })
            .collect(),
    )
}
