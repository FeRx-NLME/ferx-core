//! FREM (Full Random Effects Model) data and model transformation.
//!
//! Transforms a base PK model + dataset into a FREM model that treats
//! covariates as additional dependent variables. The covariance structure
//! of an extended omega matrix captures covariate-parameter relationships
//! implicitly.
//!
//! # Workflow
//!
//! 1. Parse the base model + read the base dataset
//! 2. [`transform_dataset_for_frem`] — augment dataset with covariate pseudo-observations
//! 3. [`generate_frem_model`] — write a new `.ferx` model file with extended parameters
//! 4. Fit the resulting FREM model normally
#[allow(unused_imports)]
use ferx_model::internal::*;

use crate::columns::{ambiguous_column_message, case_twin, column_match, ColumnMatch};
use crate::types::{CompiledModel, Population, RateMode};
use nalgebra::DMatrix;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Prior-fit parameter values used to seed a generated FREM model's initial
/// values, instead of the base model's declared inits (issue #239). Typically
/// built from a completed [`crate::types::FitResult`] of the base model: its
/// `theta`/`theta_names` and `omega`/`eta_names` carry exactly this shape.
///
/// Names are matched case-insensitively against the base model's declared
/// theta/eta names; a name with no match is left at its declared init value,
/// so a fit from a slightly different model (extra or missing parameters)
/// degrades gracefully rather than erroring.
#[derive(Debug, Clone)]
pub struct FremFitInit {
    /// Theta name -> fitted value.
    pub theta: Vec<(String, f64)>,
    /// Eta names, parallel to the rows/columns of `omega`.
    pub eta_names: Vec<String>,
    /// Fitted omega (BSV) covariance matrix, indexed by `eta_names`.
    pub omega: DMatrix<f64>,
}

/// Statistics and metadata from the FREM data transformation.
#[derive(Debug, Clone)]
pub struct FremDataInfo {
    /// Final covariate names (including binarized categoricals).
    pub covariate_names: Vec<String>,
    /// Population mean of each covariate.
    pub covariate_means: Vec<f64>,
    /// Population variance of each covariate.
    pub covariate_variances: Vec<f64>,
    /// FREMTYPE value for each covariate (100, 200, 300, ...).
    pub fremtype_map: Vec<(String, u16)>,
    /// Number of PK etas in the base model.
    pub n_base_etas: usize,
}

/// Result of [`prepare_frem`].
#[derive(Debug, Clone)]
pub struct FremPrepareResult {
    pub model_path: std::path::PathBuf,
    pub data_path: std::path::PathBuf,
    pub covariate_means: Vec<(String, f64)>,
    pub covariate_variances: Vec<(String, f64)>,
    pub fremtype_map: Vec<(String, u16)>,
    pub n_total_etas: usize,
    /// Advisory messages surfaced at conversion time (e.g. estimated parameters
    /// without a random effect, which IMP/IMPMAP estimate poorly — see #406).
    pub warnings: Vec<String>,
}

/// Information about how a categorical covariate is expanded into indicators.
#[derive(Debug, Clone)]
struct CategoricalExpansion {
    /// Original covariate name (e.g., "RACE").
    original_name: String,
    /// Reference level (most frequent; omitted from indicators).
    _reference_level: f64,
    /// Non-reference levels, sorted ascending. Each becomes an indicator column.
    indicator_levels: Vec<f64>,
    /// Indicator column names (e.g., ["RACE_2", "RACE_3"]).
    indicator_names: Vec<String>,
}

/// Transform a dataset for FREM by adding covariate pseudo-observation rows.
///
/// For each subject, inserts one row per covariate with:
/// - TIME = time of first observation
/// - DV = covariate value
/// - EVID = 0, MDV = 0, AMT = 0
/// - FREMTYPE = covariate index * 100 (100, 200, 300, ...)
///
/// Categorical covariates with K > 2 levels are automatically binarized into
/// K-1 indicator variables (matching PsN/NONMEM convention). The most frequent
/// level is used as the reference. Binary categoricals (K = 2) are kept as-is.
///
/// Missing covariate values (default: -99) are handled by:
/// - Excluding them from population mean/variance computation
/// - Omitting the pseudo-observation row for that subject/covariate
/// This matches PsN/NONMEM FREM behaviour where the omega correlation structure
/// effectively imputes missing covariates.
///
/// Returns the augmented CSV content (as a string) and metadata.
/// FREM is a covariate model on the PK etas, and the transformed dataset is written
/// from the Gaussian rows (`obs_times`) only. A non-Gaussian endpoint's rows live in
/// `obs_records` and would be dropped from the file silently — while the model-blind
/// read `prepare_frem` used to do (#1199) kept them as Gaussian rows and mis-stated
/// the covariate statistics. Neither is FREM on a joint model; refuse by name
/// (`E_FREM_NON_GAUSSIAN_ENDPOINT`), at both entry points and before anything else
/// (covariate resolution included) can report a less specific cause.
fn reject_non_gaussian_endpoints(base_model: &CompiledModel) -> Result<(), String> {
    #[cfg(feature = "survival")]
    if base_model.has_non_gaussian() {
        let mut cmts: Vec<usize> = base_model.endpoints.keys().copied().collect();
        cmts.sort_unstable();
        return Err(format!(
            "E_FREM_NON_GAUSSIAN_ENDPOINT: FREM is defined for Gaussian endpoints only; the \
             model declares a non-Gaussian endpoint (`[event_model]` / `[binary_model]` / \
             `[markov_model]`) on CMT {cmts:?}. Run the FREM step on the PK model without \
             that block."
        ));
    }
    #[cfg(not(feature = "survival"))]
    let _ = base_model;
    Ok(())
}

pub fn transform_dataset_for_frem(
    population: &Population, base_model: &CompiledModel, covariates: &[String],
    categorical_covariates: &[String], missing_value: Option<f64>,
) -> Result<(String, FremDataInfo), String> {
    let missing_val = missing_value.unwrap_or(-99.0);
    reject_non_gaussian_endpoints(base_model)?;
    // Two requested names that differ only in case would generate the same `TV_*`
    // and `ETA_*_FREM` names, or resolve to one column read twice; refuse them as
    // written, before resolution can merge them (#3533).
    reject_covariate_case_twins(covariates)?;
    // Resolve each covariate to the data header it reads, and read its values under
    // that header everywhere below (#3533): a case-insensitive existence check over an
    // exact read let `WT` over a column `wt` pass, then read every value as missing.
    let mut resolved = Vec::with_capacity(covariates.len());
    for cov in covariates {
        resolved.push(frem_data_column(population, cov)?.ok_or_else(|| {
            format!(
                "FREM covariate '{}' not found in dataset (available: {:?})",
                cov, population.covariate_names
            )
        })?);
    }
    let covariates = &resolved[..];
    // A categorical resolves by the same rule, so `race` over a column `RACE` is
    // expanded into indicators. One that reads no column is refused: kept as written,
    // it would find no levels and leave its covariate modelled as continuous.
    let categorical_covariates = categorical_covariates
        .iter()
        .map(|c| {
            frem_data_column(population, c)?.ok_or_else(|| {
                format!(
                    "FREM categorical covariate '{}' not found in dataset (available: {:?})",
                    c, population.covariate_names
                )
            })
        })
        .collect::<Result<Vec<String>, String>>()?;

    // ── Categorical expansion ──────────────────────────────────────
    // For each categorical covariate with K > 2 levels, expand into K-1
    // indicator variables. Binary (K=2) categoricals are kept as-is.
    let mut expansions: HashMap<String, CategoricalExpansion> = HashMap::new();
    for cat_name in &categorical_covariates {
        // Collect unique levels across all subjects, excluding missing values.
        let mut level_counts: HashMap<i64, usize> = HashMap::new();
        for subj in &population.subjects {
            if let Some(&val) = subj.covariates.get(cat_name) {
                if val.is_finite() && (val - missing_val).abs() > 0.5 {
                    *level_counts.entry(val as i64).or_insert(0) += 1;
                }
            }
        }
        let n_levels = level_counts.len();
        if n_levels <= 2 {
            continue; // Binary or constant — keep as-is, no expansion needed.
        }

        // Reference level = most frequent.
        let reference = *level_counts.iter().max_by_key(|(_, &count)| count).unwrap().0;

        // Non-reference levels, sorted ascending.
        let mut other_levels: Vec<i64> =
            level_counts.keys().copied().filter(|&l| l != reference).collect();
        other_levels.sort();

        let indicator_names: Vec<String> =
            other_levels.iter().map(|l| format!("{}_{}", cat_name, l)).collect();
        let indicator_levels: Vec<f64> = other_levels.iter().map(|&l| l as f64).collect();

        expansions.insert(
            cat_name.clone(),
            CategoricalExpansion {
                original_name: cat_name.clone(),
                _reference_level: reference as f64,
                indicator_levels,
                indicator_names,
            },
        );
    }

    // Build the final expanded covariate list: replace expanded categoricals
    // with their indicators, keep everything else as-is.
    let mut expanded_covariates: Vec<String> = Vec::new();
    for cov in covariates {
        if let Some(exp) = expansions.get(cov) {
            expanded_covariates.extend(exp.indicator_names.iter().cloned());
        } else {
            expanded_covariates.push(cov.clone());
        }
    }

    // Helper: look up the value of an expanded covariate for a subject.
    // Returns None if the covariate is missing (equals missing_val).
    let get_expanded_value = |subj: &crate::types::Subject, exp_name: &str| -> Option<f64> {
        // Check if this is an indicator from an expansion.
        for exp in expansions.values() {
            if let Some(pos) = exp.indicator_names.iter().position(|n| n == exp_name) {
                let original_val = subj.covariates.get(&exp.original_name)?;
                // If the original categorical is missing, all indicators are missing.
                if (original_val - missing_val).abs() < 0.5 {
                    return None;
                }
                let level = exp.indicator_levels[pos];
                return Some(if (*original_val - level).abs() < 0.5 { 1.0 } else { 0.0 });
            }
        }
        // Not an indicator — look up the original covariate.
        let val = subj.covariates.get(exp_name).copied()?;
        if (val - missing_val).abs() < 0.5 {
            None // Continuous covariate is missing
        } else {
            Some(val)
        }
    };

    // Collect expanded covariate values across all subjects for statistics.
    let n_exp = expanded_covariates.len();
    let mut cov_values: Vec<Vec<f64>> = vec![Vec::new(); n_exp];
    for subject in &population.subjects {
        for (k, exp_name) in expanded_covariates.iter().enumerate() {
            if let Some(val) = get_expanded_value(subject, exp_name) {
                if val.is_finite() {
                    cov_values[k].push(val);
                }
            }
        }
    }

    // Compute means and variances.
    let mut covariate_means = Vec::with_capacity(n_exp);
    let mut covariate_variances = Vec::with_capacity(n_exp);
    for (k, vals) in cov_values.iter().enumerate() {
        if vals.is_empty() {
            return Err(format!(
                "FREM covariate '{}' has no valid (finite) values across subjects",
                expanded_covariates[k]
            ));
        }
        let n = vals.len() as f64;
        let mean = vals.iter().sum::<f64>() / n;
        let var = if vals.len() > 1 {
            vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0)
        } else {
            1.0 // fallback for single-subject
        };
        covariate_means.push(mean);
        covariate_variances.push(if var > 1e-10 { var } else { 1e-10 }); // guard against zero variance
    }

    // Build FREMTYPE map for expanded covariates.
    let fremtype_map: Vec<(String, u16)> = expanded_covariates
        .iter()
        .enumerate()
        .map(|(k, name)| (name.clone(), (k as u16 + 1) * 100))
        .collect();

    // Collect indicator column names that need to be added to the CSV.
    let mut indicator_col_names: Vec<String> = Vec::new();
    for exp in expansions.values() {
        for name in &exp.indicator_names {
            indicator_col_names.push(name.clone());
        }
    }
    indicator_col_names.sort(); // deterministic column order

    // Build augmented CSV.
    // Header: ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,II,SS,CENS,FREMTYPE,<original_covariates>,<indicator_cols>
    let mut csv = String::new();
    let mut header_parts = vec![
        "ID".to_string(),
        "TIME".to_string(),
        "DV".to_string(),
        "EVID".to_string(),
        "AMT".to_string(),
        "CMT".to_string(),
        "RATE".to_string(),
        "MDV".to_string(),
        "II".to_string(),
        "SS".to_string(),
        "CENS".to_string(),
        "FREMTYPE".to_string(),
    ];
    for cov_name in &population.covariate_names {
        header_parts.push(cov_name.clone());
    }
    for ind_name in &indicator_col_names {
        header_parts.push(ind_name.clone());
    }
    csv.push_str(&header_parts.join(","));
    csv.push('\n');

    // Helper to append original + indicator covariate columns for a subject row.
    let append_cov_columns = |row: &mut Vec<String>, subj: &crate::types::Subject| {
        for cov_name in &population.covariate_names {
            row.push(
                subj.covariates
                    .get(cov_name)
                    .map(|v| format!("{}", v))
                    .unwrap_or_else(|| ".".to_string()),
            );
        }
        for ind_name in &indicator_col_names {
            row.push(
                get_expanded_value(subj, ind_name)
                    .map(|v| format!("{}", v))
                    .unwrap_or_else(|| ".".to_string()),
            );
        }
    };

    for subject in &population.subjects {
        let first_obs_time = subject.obs_times.first().copied().unwrap_or(0.0);

        // Collect all records for this subject, then sort by time.
        // Each record: (time, evid_priority, row_string)
        // evid_priority: 0=dose (EVID=1), 1=cov pseudo-obs, 2=PK obs
        // Within the same time, doses come first, then pseudo-obs, then PK obs.
        let mut records: Vec<(f64, u8, String)> = Vec::new();

        // Dose rows.
        for dose in &subject.doses {
            let mut row = vec![
                subject.id.clone(),
                format!("{}", dose.time),
                ".".to_string(),
                "1".to_string(), // EVID
                format!("{}", dose.amt),
                format!("{}", dose.cmt_raw()),
                // Reconstruct the RATE column from the dose's rate mode. NONMEM
                // overloads RATE with negative sentinels for modeled infusions:
                // RATE=-2 (ModeledDuration, D{cmt}) and RATE=-1 (ModeledRate,
                // R{cmt}). `dose.rate` holds 0.0 for those, so writing it raw
                // silently drops the sentinel and turns a modeled zero-order
                // absorption into an instantaneous bolus (see FREM MAT drift).
                match dose.rate_mode {
                    RateMode::ModeledDuration => "-2".to_string(),
                    RateMode::ModeledRate => "-1".to_string(),
                    RateMode::Fixed => format!("{}", dose.rate),
                },
                "1".to_string(), // MDV
                if dose.ii > 0.0 { format!("{}", dose.ii) } else { "0".to_string() }, // II
                if dose.ss { "1".to_string() } else { "0".to_string() }, // SS
                "0".to_string(), // CENS
                "0".to_string(), // FREMTYPE
            ];
            append_cov_columns(&mut row, subject);
            records.push((dose.time, 0, row.join(",")));
        }

        // Covariate pseudo-observation rows.
        // Skip pseudo-obs for covariates where the subject has a missing value.
        for (k, exp_name) in expanded_covariates.iter().enumerate() {
            let cov_val = match get_expanded_value(subject, exp_name) {
                Some(v) => v,
                None => continue, // Missing covariate — omit pseudo-obs row
            };
            let ft = fremtype_map[k].1;
            let mut row = vec![
                subject.id.clone(),
                format!("{}", first_obs_time),
                format!("{}", cov_val),
                "0".to_string(), // EVID
                "0".to_string(), // AMT
                "1".to_string(), // CMT (will be overridden by FREMTYPE dispatch)
                "0".to_string(), // RATE
                "0".to_string(), // MDV
                "0".to_string(), // II
                "0".to_string(), // SS
                "0".to_string(), // CENS
                format!("{}", ft),
            ];
            append_cov_columns(&mut row, subject);
            records.push((first_obs_time, 1, row.join(",")));
        }

        // Original PK observation rows.
        for (j, (&time, &dv)) in
            subject.obs_times.iter().zip(subject.observations.iter()).enumerate()
        {
            let cmt = subject.obs_cmts.get(j).copied().unwrap_or(1);
            let cens_flag = subject.cens.get(j).copied().unwrap_or(0);
            let mut row = vec![
                subject.id.clone(),
                format!("{}", time),
                format!("{}", dv),
                "0".to_string(), // EVID
                "0".to_string(), // AMT
                format!("{}", cmt),
                "0".to_string(),          // RATE
                "0".to_string(),          // MDV
                "0".to_string(),          // II
                "0".to_string(),          // SS
                format!("{}", cens_flag), // CENS
                "0".to_string(),          // FREMTYPE (PK observation)
            ];
            append_cov_columns(&mut row, subject);
            records.push((time, 2, row.join(",")));
        }

        // Sort by (time, evid_priority) to ensure chronological order.
        // Within the same time: doses first, then pseudo-obs, then PK obs.
        records.sort_by(|a, b| {
            a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1))
        });

        for (_, _, row_str) in &records {
            csv.push_str(row_str);
            csv.push('\n');
        }
    }

    let info = FremDataInfo {
        covariate_names: expanded_covariates,
        covariate_means,
        covariate_variances,
        fremtype_map,
        n_base_etas: base_model.n_eta,
    };

    Ok((csv, info))
}

/// The data header `cov` reads by the column name rule (`columns::column_match`), or
/// `None` when no header does. Two headers that `cov` matches only by case, none
/// spelt as written, are refused with `E_FREM_AMBIGUOUS_COLUMN` (#3533).
fn frem_data_column(population: &Population, cov: &str) -> Result<Option<String>, String> {
    match column_match(population.covariate_names.iter().map(|n| (n.as_str(), n)), cov) {
        ColumnMatch::One(n) => Ok(Some(n.clone())),
        ColumnMatch::None => Ok(None),
        ColumnMatch::Ambiguous(names) => Err(format!(
            "E_FREM_AMBIGUOUS_COLUMN: {}.",
            ambiguous_column_message(&format!("FREM covariate `{cov}`"), "data columns", &names)
        )),
    }
}

/// Refuse a `fit_init` whose θ names, or whose η names, hold two that differ only in
/// case (#3533). The warm start matches names case-insensitively, so the second would
/// get the first one's value. The parser refuses such a model, but a hand-built
/// [`FremFitInit`] never passes through it. Called by both public entry points.
fn reject_fit_init_case_twins(fit_init: Option<&FremFitInit>) -> Result<(), String> {
    let Some(fi) = fit_init else { return Ok(()) };
    let theta: Vec<&str> = fi.theta.iter().map(|(n, _)| n.as_str()).collect();
    let eta: Vec<&str> = fi.eta_names.iter().map(String::as_str).collect();
    for (kind, names) in [("theta", theta), ("eta", eta)] {
        if let Some((i, j)) = case_twin(&names) {
            return Err(format!(
                "E_FREM_CASE_TWINS: the supplied `fit` names {kind} `{}` and {kind} `{}`, \
                 which differ only in case. The warm start matches names case-insensitively, \
                 so both would get one value. Rename one.",
                names[i], names[j]
            ));
        }
    }
    Ok(())
}

/// Refuse covariates whose upper-case names collide (`WT` with `wt`, #3533): each
/// becomes `TV_<UPPER>` and `ETA_<UPPER>_FREM`, so the generated model would declare
/// one θ and one η twice.
fn reject_covariate_case_twins(covariate_names: &[String]) -> Result<(), String> {
    let upper: Vec<String> = covariate_names.iter().map(|n| n.to_uppercase()).collect();
    for (i, u) in upper.iter().enumerate() {
        if let Some(j) = upper[i + 1..].iter().position(|v| v == u) {
            return Err(format!(
                "E_FREM_CASE_TWINS: FREM covariates `{}` and `{}` would both generate \
                 `TV_{u}` and `ETA_{u}_FREM`. Select one of them.",
                covariate_names[i],
                covariate_names[i + 1 + j]
            ));
        }
    }
    Ok(())
}

/// Generate a FREM `.ferx` model file from a base model and FREM metadata.
///
/// The generated model extends the base with:
/// - Fixed theta for each covariate's typical value (TV_COV)
/// - Extended block omega with PK + covariate etas. An `iiv_on_ruv` eta the
///   base leaves uncorrelated stays outside it, as its own diagonal omega
/// - Fixed near-zero sigma for covariate observations (EPSCOV)
/// - Individual parameters for covariates: `COV_X = TV_X + ETA_X_FREM`
/// - FREM fit options mapping FREMTYPE → (theta, eta) predictions
pub fn generate_frem_model(
    base_model_text: &str, base_model: &CompiledModel, frem_info: &FremDataInfo,
    output_data_path: &Path, fit_init: Option<&FremFitInit>,
) -> Result<String, String> {
    reject_fit_init_case_twins(fit_init)?;
    reject_covariate_case_twins(&frem_info.covariate_names)?;
    // Parse the base model text to extract blocks.
    let blocks = parse_blocks(base_model_text)?;

    let mut model = String::new();

    // ── [parameters] block ──
    model.push_str("# FREM model (auto-generated)\n\n");
    model.push_str("[parameters]\n");

    // Copy base thetas, substituting the init value with the prior fit's
    // estimate when one is supplied (issue #239) so a subsequent fit of the
    // FREM model warm-starts from converged PK parameters instead of the
    // original declared inits.
    static THETA_INIT_RE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
        Regex::new(r"(?i)^\s*theta\s+(\w+)\s*\(\s*([0-9eE.+-]+)").unwrap()
    });
    let theta_init_re = &*THETA_INIT_RE;
    let mut declared_thetas = HashSet::new();
    if let Some(params_lines) = blocks.get("parameters") {
        for line in params_lines {
            let trimmed = line.trim();
            if trimmed.starts_with("theta ") {
                if let Some(m) = theta_init_re.captures(trimmed) {
                    declared_thetas.insert(m[1].to_ascii_uppercase());
                }
                let out = match fit_init {
                    Some(fi) => override_theta_init(trimmed, fi, &theta_init_re),
                    None => trimmed.to_string(),
                };
                model.push_str(&format!("  {}\n", out));
            }
        }
    }

    // An auto-declared shape θ (`ETA_CL ~ boxcox()`, #1716) has no `theta` line to
    // override: under `fit_init`, name it on its `[eta_shape]` line and declare it at the
    // fit's value, as every other θ is warm-started.
    let mut eta_shape_lines = blocks.get("eta_shape").cloned().unwrap_or_default();
    let init_of = |n: &str| {
        let fi = fit_init?;
        let (_, v) = fi.theta.iter().find(|(m, _)| m.eq_ignore_ascii_case(n))?;
        v.is_finite().then(|| v.to_string())
    };
    for line in &mut eta_shape_lines {
        if let Some((named, decl)) = crate::parser::eta_shape::pin_auto_theta(line, init_of) {
            *line = named;
            model.push_str(&format!("  {decl}\n"));
        }
    }

    // `density t()` and other auto-shapes are named during parsing. The emitted
    // copula uses those names, so give each missing declaration its compiled bounds.
    let params = &base_model.default_params;
    for &k in base_model.eta_densities.iter().flat_map(|d| d.shape_thetas()) {
        let name = &base_model.theta_names[k];
        if declared_thetas.insert(name.to_ascii_uppercase()) {
            let init = init_of(name).unwrap_or_else(|| params.theta[k].to_string());
            let fixed = if params.theta_fixed[k] { ", FIX" } else { "" };
            model.push_str(&format!(
                "  theta {name}({init}, {}, {}{fixed})\n",
                params.theta_lower[k], params.theta_upper[k],
            ));
        }
    }

    // Add fixed covariate thetas.
    for (k, cov_name) in frem_info.covariate_names.iter().enumerate() {
        let mean = frem_info.covariate_means[k];
        model.push_str(&format!("  theta TV_{}({}, FIX)\n", cov_name.to_uppercase(), mean));
    }
    model.push('\n');

    // Build extended block_omega: PK etas + covariate etas.
    let n_base = base_model.n_eta;
    let n_cov = frem_info.covariate_names.len();

    // PK-PK omega from base model, overridden entry-by-entry with the prior
    // fit's omega (issue #239) when a matching eta pair is present.
    let base_omega: Vec<Vec<f64>> = (0..n_base)
        .map(|i| {
            (0..n_base)
                .map(|j| {
                    let declared = base_model.default_params.omega.matrix[(i, j)];
                    fit_init
                        .and_then(|fi| {
                            fit_omega_value(fi, &base_model.eta_names[i], &base_model.eta_names[j])
                        })
                        .unwrap_or(declared)
                })
                .collect()
        })
        .collect();

    // The `iiv_on_ruv` eta scales the residual, not a structural parameter, so
    // covariates do not explain it: NONMEM / PsN FREM keep it in its own
    // diagonal $OMEGA outside the covariate block (#904). Emit it standalone
    // when the base model declares no covariance between it and another eta;
    // one the base puts in a block with a PK eta stays in the block to keep that
    // covariance free, but starts with zero covariate cross-terms. The test is
    // structural (`free_mask`), not numeric: a block entry declared or fitted as
    // exactly 0.0 is still an estimable covariance.
    let ruv_eta = base_model.residual_error_eta.filter(|&k| k < n_base);
    let free = &base_model.default_params.omega.free_mask;
    let standalone_ruv = ruv_eta.filter(|&k| (0..n_base).all(|j| j == k || !free[(k, j)]));
    if let Some(k) = standalone_ruv {
        let fix = if base_model.default_params.omega_fixed.get(k).copied().unwrap_or(false) {
            " FIX"
        } else {
            ""
        };
        model.push_str(&format!(
            "  omega {} ~ {:.6e}{}\n\n",
            base_model.eta_names[k], base_omega[k][k], fix
        ));
    }
    let block_base: Vec<usize> = (0..n_base).filter(|&i| Some(i) != standalone_ruv).collect();
    let n_pk = block_base.len();
    let n_total = n_pk + n_cov;

    let mut all_eta_names: Vec<String> =
        block_base.iter().map(|&i| base_model.eta_names[i].clone()).collect();
    for cov_name in &frem_info.covariate_names {
        all_eta_names.push(format!("ETA_{}_FREM", cov_name.to_uppercase()));
    }

    // Build the omega matrix: PK diagonal from base, COV diagonal from variance,
    // off-diagonals = small scaled values.
    let mut omega_matrix = vec![vec![0.0f64; n_total]; n_total];
    for (a, &i) in block_base.iter().enumerate() {
        for (b, &j) in block_base.iter().enumerate() {
            omega_matrix[a][b] = base_omega[i][j];
        }
    }
    // COV-COV diagonal from sample variances.
    for k in 0..n_cov {
        omega_matrix[n_pk + k][n_pk + k] = frem_info.covariate_variances[k];
    }
    // PK-COV cross-terms: small initial values for gradient signal.
    for (a, &i) in block_base.iter().enumerate() {
        if Some(i) == ruv_eta {
            continue;
        }
        for k in 0..n_cov {
            let cross = 0.01 * (omega_matrix[a][a] * omega_matrix[n_pk + k][n_pk + k]).sqrt();
            omega_matrix[a][n_pk + k] = cross;
            omega_matrix[n_pk + k][a] = cross;
        }
    }

    // Write block_omega as lower triangle. #1716: a base model with `density` ETAs makes the
    // joined block a Gaussian copula: each PK ETA keeps its own margin (`normal` for a
    // Gaussian one) and every covariate ETA is a `normal` margin, the Gaussian
    // pseudo-observation FREM reads. On one line, so the clause sits on the declaration.
    let eta_names_str = all_eta_names.join(", ");
    // Median-one untruncated lognormals use Gaussian latents in the base model.
    // The original expressions copied below still expect their lognormal effects.
    let median_lognormal: HashSet<&str> = base_model
        .eta_param_info
        .iter()
        .filter(|eta| {
            eta.distribution.as_ref().is_some_and(|d| {
                d.form == "density" && d.kind == "lognormal" && d.truncation.is_none()
            })
        })
        .map(|eta| eta.eta_name.as_str())
        .collect();
    if !base_model.eta_densities.is_empty() || !median_lognormal.is_empty() {
        let mut margins = Vec::with_capacity(n_total);
        for &i in &block_base {
            let d = base_model.eta_densities.iter().find(|d| d.etas().contains(&i));
            margins.push(match d {
                None if median_lognormal.contains(base_model.eta_names[i].as_str()) => {
                    "lognormal".to_string()
                }
                None => "normal".to_string(),
                Some(d) => {
                    if d.etas().len() > 1 || d.is_truncated() || d.has_margins() {
                        return Err(format!(
                            "prepare_frem: `{}` follows a `{}` block, truncation or copula; FREM \
                             joins its ETA into a copula, so it takes a univariate `density`",
                            base_model.eta_names[i],
                            d.kind().name()
                        ));
                    }
                    let names: Vec<&str> = d
                        .shape_thetas()
                        .iter()
                        .map(|&k| base_model.theta_names[k].as_str())
                        .collect();
                    if names.is_empty() {
                        d.kind().name().to_string()
                    } else {
                        format!("{}({})", d.kind().name(), names.join(", "))
                    }
                }
            });
        }
        margins.extend((0..n_cov).map(|_| "normal".to_string()));
        // Named, as `copula(…)` requires: margin k belongs to block ETA k.
        let margins: Vec<String> =
            all_eta_names.iter().zip(&margins).map(|(e, m)| format!("{e} = {m}")).collect();
        let vals: Vec<String> = (0..n_total)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .map(|(i, j)| format!("{:.6e}", omega_matrix[i][j]))
            .collect();
        model.push_str(&format!(
            "  block_omega ({}) = [{}] density copula({})\n\n",
            eta_names_str,
            vals.join(", "),
            margins.join(", ")
        ));
    } else {
        model.push_str(&format!("  block_omega ({}) = [\n", eta_names_str));
        for i in 0..n_total {
            model.push_str("    ");
            for j in 0..=i {
                if j > 0 {
                    model.push_str(", ");
                }
                model.push_str(&format!("{:.6e}", omega_matrix[i][j]));
            }
            if i < n_total - 1 {
                model.push(',');
            }
            model.push('\n');
        }
        model.push_str("  ]\n\n");
    }

    // Copy base sigmas.
    if let Some(params_lines) = blocks.get("parameters") {
        for line in params_lines {
            let trimmed = line.trim();
            if trimmed.starts_with("sigma ") {
                model.push_str(&format!("  {}\n", trimmed));
            }
        }
    }
    // Add fixed covariate sigma. Must stay *after* the base-sigma copy above:
    // the generated `[error_model]` is the base model's verbatim, and a
    // single-endpoint one consumes the flat sigma vector positionally (#1001),
    // so emitting EPSCOV first would leave every generated FREM model failing to
    // parse with `E_SIGMA_ORDER_MISMATCH`. `frem_sigma` itself binds by name and
    // does not care where EPSCOV lands. Pinned end-to-end by
    // `test_generate_frem_model_preserves_scaling_block`, which parses the
    // generated text.
    model.push_str("  sigma EPSCOV ~ 1e-6 FIX\n\n");

    // ── [individual_parameters] block ──
    model.push_str("[individual_parameters]\n");
    if let Some(indiv_lines) = blocks.get("individual_parameters") {
        for line in indiv_lines {
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                model.push_str(&format!("  {}\n", trimmed));
            }
        }
    }
    // Add covariate individual parameters.
    for cov_name in &frem_info.covariate_names {
        let upper = cov_name.to_uppercase();
        model.push_str(&format!("  COV_{} = TV_{} + ETA_{}_FREM\n", upper, upper, upper));
    }
    model.push('\n');

    // ── [structural_model] block ──
    model.push_str("[structural_model]\n");
    if let Some(struct_lines) = blocks.get("structural_model") {
        for line in struct_lines {
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                model.push_str(&format!("  {}\n", trimmed));
            }
        }
    }
    model.push('\n');

    // ── Structural-companion blocks carried over verbatim ──
    // [scaling] and [odes] describe the structural prediction and are NOT
    // reconstructed elsewhere; dropping them silently changes the model the
    // FREM run fits. Notably, omitting `[scaling] obs_scale` (e.g. NONMEM's
    // `CP = A*1000/V`) rescales every prediction, which the estimator then
    // compensates by collapsing a PK typical value (TVCL drove to ~1e-2 instead
    // of ~7 on the workshop FREM model). Copy each block as-is when present.
    // [eta_shape] (#1716) shapes the base model's ETAs, which FREM keeps by name; its
    // new covariate ETAs are unshaped. Without it the FREM run would fit the unshaped
    // model, and an auto-declared shape θ (`boxcox()` → `LAMBDA_ETA_CL`) exists only
    // through this block, so it is carried verbatim too.
    for block_name in ["scaling", "odes", "eta_shape"] {
        let block_lines = if block_name == "eta_shape" {
            Some(&eta_shape_lines).filter(|l| !l.is_empty())
        } else {
            blocks.get(block_name)
        };
        if let Some(block_lines) = block_lines {
            if block_lines.iter().any(|l| !l.trim().is_empty() && !l.trim().starts_with('#')) {
                model.push_str(&format!("[{}]\n", block_name));
                for line in block_lines {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() && !trimmed.starts_with('#') {
                        model.push_str(&format!("  {}\n", trimmed));
                    }
                }
                model.push('\n');
            }
        }
    }

    // ── [error_model] block ──
    model.push_str("[error_model]\n");
    if let Some(err_lines) = blocks.get("error_model") {
        for line in err_lines {
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                model.push_str(&format!("  {}\n", trimmed));
            }
        }
    }
    model.push('\n');

    // ── [fit_options] block ──
    model.push_str("[fit_options]\n");
    // Copy base fit options; preserve the user's method if present, default to focei.
    let mut has_method = false;
    if let Some(fit_lines) = blocks.get("fit_options") {
        for line in fit_lines {
            let trimmed = line.trim();
            if trimmed.starts_with("method") {
                has_method = true;
                model.push_str(&format!("  {}\n", trimmed));
            } else if !trimmed.is_empty()
                && !trimmed.starts_with('#')
                && !trimmed.starts_with("frem_")
            {
                model.push_str(&format!("  {}\n", trimmed));
            }
        }
    }
    if !has_method {
        model.push_str("  method     = focei\n");
    }

    // Add FREM-specific fit options.
    // FREMTYPE column is auto-detected by datareader; no fit_option needed.
    let mut frem_preds: Vec<String> = Vec::new();
    for cov_name in &frem_info.covariate_names {
        let upper = cov_name.to_uppercase();
        let ft =
            frem_info.fremtype_map.iter().find(|(n, _)| n == cov_name).map(|(_, v)| *v).unwrap();
        frem_preds.push(format!("TV_{}/ETA_{}_FREM:{}", upper, upper, ft));
    }
    model.push_str(&format!("  frem_predictions = {}\n", frem_preds.join(", ")));
    model.push_str("  frem_sigma = EPSCOV\n");

    // Data path reference (as a comment for documentation).
    model.push_str(&format!("\n# Data: {}\n", output_data_path.display()));

    Ok(model)
}

/// Look up the fitted omega value for an eta pair by name (case-insensitive).
/// Returns `None` when either name is absent from `fit_init`, so the caller
/// falls back to the base model's declared omega. Also returns `None` (rather
/// than panicking) when a matched name index falls outside `omega` — i.e. a
/// malformed `FremFitInit` whose `eta_names` is longer than the matrix is
/// dimensioned — so an inconsistent public-API input degrades gracefully.
fn fit_omega_value(fit_init: &FremFitInit, name_i: &str, name_j: &str) -> Option<f64> {
    let idx_i = fit_init.eta_names.iter().position(|n| n.eq_ignore_ascii_case(name_i))?;
    let idx_j = fit_init.eta_names.iter().position(|n| n.eq_ignore_ascii_case(name_j))?;
    if idx_i >= fit_init.omega.nrows() || idx_j >= fit_init.omega.ncols() {
        return None;
    }
    Some(fit_init.omega[(idx_i, idx_j)])
}

/// Advisory warnings for a `fit_init` that shares no theta / eta names with the
/// base model — the likely sign a fit of a *different* model was passed in, so
/// the generated FREM model silently fell back to the declared inits (issue
/// #239). Returns one message per axis (theta, eta) that has candidate names on
/// both sides yet matches none; an empty vec means the fit lines up (or has
/// nothing to compare). Pure over its inputs so it is unit-testable without the
/// file IO of [`prepare_frem`].
fn fit_init_name_warnings(base_model: &CompiledModel, fi: &FremFitInit) -> Vec<String> {
    let mut warnings = Vec::new();
    let theta_matched = base_model
        .theta_names
        .iter()
        .any(|n| fi.theta.iter().any(|(fn_, _)| fn_.eq_ignore_ascii_case(n)));
    if !base_model.theta_names.is_empty() && !fi.theta.is_empty() && !theta_matched {
        warnings.push(
            "FREM conversion: the supplied `fit` has no theta names matching the base \
             model, so the model file's declared theta init values were used instead."
                .to_string(),
        );
    }
    let eta_matched = base_model
        .eta_names
        .iter()
        .any(|n| fi.eta_names.iter().any(|fn_| fn_.eq_ignore_ascii_case(n)));
    if !base_model.eta_names.is_empty() && !fi.eta_names.is_empty() && !eta_matched {
        warnings.push(
            "FREM conversion: the supplied `fit`'s omega has no eta names matching the \
             base model, so the model file's declared omega init values were used instead."
                .to_string(),
        );
    }
    warnings
}

/// Rewrite a `theta NAME(init, ...)` declaration line, substituting `init`
/// with the value from a prior fit (issue #239) when the fit has an entry
/// for `NAME`. Bounds, `FIX` flags, and trailing comments are left byte-for-byte
/// untouched — only the numeric init token matched by `re` is replaced.
fn override_theta_init(line: &str, fit_init: &FremFitInit, re: &Regex) -> String {
    let Some(caps) = re.captures(line) else {
        return line.to_string();
    };
    let name = &caps[1];
    let value = match fit_init.theta.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)) {
        Some((_, v)) => *v,
        None => return line.to_string(),
    };
    let init_span = caps.get(2).unwrap();
    format!("{}{}{}", &line[..init_span.start()], value, &line[init_span.end()..])
}

/// Resolve which covariates (and their categorical/continuous split) go into the
/// FREM model. The model's `[covariates]` block is the source of truth: it
/// declares the covariates and tags each continuous or categorical.
///
/// - The `[covariates]` block is **required**; without it there is nothing to
///   FREM, and an error is returned.
/// - `covariate_filter` is an optional **subset filter** over the declared
///   covariates. Empty → use every declared covariate. Non-empty → use only the
///   named ones, in the order given; each name must be declared in the block
///   (an undeclared name is an error).
/// - The categorical/continuous split always comes from each selected
///   declaration's `kind`, unless `categorical_override` is supplied non-empty
///   (an escape hatch for callers that don't go through a `[covariates]` block's
///   kinds).
fn resolve_frem_covariates(
    covariate_filter: &[String], categorical_override: Option<&[String]>,
    covariate_decls: Option<&[crate::types::CovariateDecl]>,
) -> Result<(Vec<String>, Vec<String>), String> {
    use crate::types::CovariateKind;

    // The [covariates] block is the source of truth and is required. Distinguish
    // an absent block from a present-but-empty one so the diagnostic is accurate.
    let decls = match covariate_decls {
        Some(d) if !d.is_empty() => d,
        Some(_) => {
            return Err("The model's [covariates] block is empty. Declare at least one \
                        covariate (each tagged continuous or categorical) for FREM to fold in."
                .to_string());
        }
        None => {
            return Err("FREM needs covariates declared in the model's [covariates] block (each \
                        tagged continuous or categorical). The model has no [covariates] block — \
                        add one listing the covariates to fold into the FREM model."
                .to_string());
        }
    };

    // Select declared covariates: all of them, or the named subset.
    let selected: Vec<&crate::types::CovariateDecl> = if covariate_filter.is_empty() {
        decls.iter().collect()
    } else {
        let mut sel: Vec<&crate::types::CovariateDecl> = Vec::with_capacity(covariate_filter.len());
        for name in covariate_filter {
            // Match the declaration by the column name rule (#3533): as written, else
            // the one declaration `name` is the upper- or lower-case spelling of. The
            // declared (canonical) name is what gets used downstream.
            let decl = match column_match(decls.iter().map(|d| (d.name.as_str(), d)), name) {
                ColumnMatch::One(d) => d,
                ColumnMatch::None => {
                    return Err(format!(
                        "FREM covariate '{}' is not declared in the model's [covariates] block. \
                         The `covariates` argument selects a subset of the declared covariates \
                         (declared: {}).",
                        name,
                        decls.iter().map(|d| d.name.as_str()).collect::<Vec<_>>().join(", ")
                    ));
                }
                ColumnMatch::Ambiguous(names) => {
                    return Err(ambiguous_declaration(name, &names));
                }
            };
            // Reject duplicates so we never emit a covariate (and its eta /
            // FREMTYPE rows) twice, which would produce a degenerate model.
            if sel.iter().any(|d| d.name == decl.name) {
                return Err(format!(
                    "FREM covariate '{}' is listed more than once in the `covariates` filter.",
                    decl.name
                ));
            }
            sel.push(decl);
        }
        sel
    };

    let names: Vec<String> = selected.iter().map(|d| d.name.clone()).collect();
    let cats: Vec<String> = match categorical_override {
        Some(c) if !c.is_empty() => {
            // The override must reference covariates actually in the FREM set,
            // else it silently points at a covariate that won't be modelled. Each
            // resolves by the column name rule to its selected (canonical) name.
            let mut cats = Vec::with_capacity(c.len());
            for cov in c {
                match column_match(names.iter().map(|n| (n.as_str(), n)), cov) {
                    ColumnMatch::One(n) => cats.push(n.clone()),
                    ColumnMatch::None => {
                        return Err(format!(
                            "FREM categorical override '{}' is not among the selected covariates ({}).",
                            cov,
                            names.join(", ")
                        ));
                    }
                    ColumnMatch::Ambiguous(twins) => {
                        return Err(ambiguous_declaration(cov, &twins))
                    }
                }
            }
            cats
        }
        _ => selected
            .iter()
            .filter(|d| d.kind == CovariateKind::Categorical)
            .map(|d| d.name.clone())
            .collect(),
    };
    Ok((names, cats))
}

/// A FREM covariate name that two or more `[covariates]` declarations match only by
/// case, none as written (#3533).
fn ambiguous_declaration(name: &str, twins: &[&str]) -> String {
    format!(
        "E_FREM_AMBIGUOUS_COLUMN: {}.",
        ambiguous_column_message(
            &format!("FREM covariate `{name}`"),
            "[covariates] declarations",
            twins
        )
    )
}

/// The conversion-time advisory for an estimated θ no closed-form mu-reference
/// shift moves, split by whether it carries an ETA (#1715) — attaching one is
/// the remedy only for the second list. Empty when both lists are.
fn unanchored_theta_warnings(with_eta: &[String], no_eta: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    if !no_eta.is_empty() {
        out.push(format!(
            "FREM conversion: estimated parameter(s) [{}] have no associated ETA. When fitting \
             this model with IMP/IMPMAP, a fixed-effect-only parameter is estimated solely through \
             the importance-weighted M-step, which is biased for weakly-identified parameters and \
             may converge to the wrong value. Add an ETA to each (e.g. `P = TVP * exp(ETA_P)` with \
             a small, optionally FIX, omega — ferx mu-references automatically), hold it FIX, or \
             fit with FOCEI.",
            no_eta.join(", ")
        ));
    }
    if !with_eta.is_empty() {
        out.push(format!(
            "FREM conversion: estimated parameter(s) [{}] enter an individual parameter that \
             carries an ETA, but not as a mu-referenced typical value (`log P = log TVP + \
             ETA_P`) — e.g. a transformed ETA (Box-Cox, power), a parameter inside that \
             transform, one scaling the ETA, or a covariate coefficient. When fitting this model \
             with IMP/IMPMAP, such a parameter has no closed-form shift and is estimated solely \
             through the importance-weighted M-step, which is biased for weakly-identified \
             parameters and may converge to the wrong value. This is no reason to remove the \
             transform: cross-check the fit against FOCEI, or hold the parameter FIX.",
            with_eta.join(", ")
        ));
    }
    out
}

/// Orchestrate FREM preparation: parse model, read data, transform, generate, write.
///
/// The model's `[covariates]` block defines the covariates to fold into the FREM
/// omega block and tags each continuous or categorical — it is the source of
/// truth and is **required**.
///
/// `covariates` is an optional **subset filter** over the declared covariates:
/// empty means "use every declared covariate"; a non-empty list selects only
/// those (each must be declared in the block, else an error). It does not
/// introduce covariates the model hasn't declared.
///
/// `categorical_covariates` is an optional override for the categorical split;
/// when `None`/empty the split is taken from each selected declaration's `kind`.
///
/// `fit_init` optionally seeds the generated FREM model's PK theta and omega
/// init values from a completed fit of the base model (issue #239), so a
/// subsequent fit of the FREM model warm-starts from converged parameters
/// instead of the base model file's declared inits. `None` preserves the
/// prior behaviour of copying the declared inits verbatim.
#[allow(clippy::too_many_arguments)]
pub fn prepare_frem(
    model_path: &Path, data_path: &Path, covariates: &[String],
    categorical_covariates: Option<&[String]>, output_model_path: Option<&Path>,
    output_data_path: Option<&Path>, missing_value: Option<f64>, fit_init: Option<&FremFitInit>,
) -> Result<FremPrepareResult, String> {
    use crate::io::datareader::read_nonmem_csv_mapped;
    reject_fit_init_case_twins(fit_init)?;

    // Full parse so the optional `[covariates]` block is available for fallback.
    // One read (#1752): the FREM model is generated from the same text that was
    // parsed, not from a later read of the file.
    let crate::io::model_source::ModelSource { text: base_text, parsed, .. } =
        crate::io::model_source::ModelSource::read(model_path)?;
    let base_model = &parsed.model;
    reject_non_gaussian_endpoints(base_model)?;
    // Honour the model's `[data]` column mapping (#730) so FREM prep reads the
    // same columns as `fit()`/`check` do — otherwise a mapped TIME/DV header is
    // missed here even though it works everywhere else.
    let population = read_nonmem_csv_mapped(data_path, None, None, &parsed.column_map)?;

    // Resolve the covariate list (explicit args, else the model's [covariates]
    // block) — see `resolve_frem_covariates`.
    let (resolved_covariates, resolved_categorical) = resolve_frem_covariates(
        covariates,
        categorical_covariates,
        parsed.covariate_decls.as_deref(),
    )?;

    // Transform dataset.
    let (csv_content, frem_info) = transform_dataset_for_frem(
        &population,
        base_model,
        &resolved_covariates,
        &resolved_categorical,
        missing_value,
    )?;

    // Determine output paths.
    let model_stem = model_path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    let model_dir = model_path.parent().unwrap_or_else(|| Path::new("."));

    let default_model_path = model_dir.join(format!("{}_frem.ferx", model_stem));
    let default_data_path = model_dir.join(format!("{}_frem_data.csv", model_stem));

    let out_model = output_model_path.unwrap_or(&default_model_path);
    let out_data = output_data_path.unwrap_or(&default_data_path);

    // Generate FREM model.
    let model_text = generate_frem_model(&base_text, base_model, &frem_info, out_data, fit_init)?;

    // Write outputs.
    std::fs::write(out_data, &csv_content)
        .map_err(|e| format!("Failed to write FREM data CSV: {}", e))?;
    std::fs::write(out_model, &model_text)
        .map_err(|e| format!("Failed to write FREM model file: {}", e))?;

    let n_total = base_model.n_eta + frem_info.covariate_names.len();

    // Conversion-time advisory: estimated parameters no closed-form mu-reference
    // shift moves are estimated poorly by IMP/IMPMAP (the importance-weighted
    // M-step is biased for weakly-identified fixed effects — see #406). Flag them
    // now: one with no random effect can have an ETA added before fitting (ferx
    // mu-references automatically); one whose ETA is there in a form the shift
    // cannot use (a Box-Cox ETA, its shape θ) is told so instead (#1715).
    let mut warnings: Vec<String> = Vec::new();
    // No class-aware mu-ref thetas are excluded here: conversion time does not
    // know the estimator, `mu_referencing`, or the packing/IIV filters that decide
    // whether the class-aware shift actually runs, so the advisory stays
    // conservative and flags every ETA-less estimated parameter (#996 review).
    // The covariate-group thetas, by contrast, *are* excluded — and here they
    // come from the parsed `covariate_mu_refs` rather than a resolved group
    // list, for the same reason: conversion time cannot run
    // `resolve_covariate_mu_groups` (no population, no Ω for this fit). Each of
    // them carries an ETA in the model text, so telling the user to add one
    // would be wrong whichever engine ends up moving it.
    let parsed_cov_group_thetas: Vec<usize> = base_model
        .covariate_mu_refs
        .iter()
        .flat_map(|g| g.theta_names.iter())
        .filter_map(|n| base_model.theta_names.iter().position(|t| t == n))
        .collect();
    let (with_eta, no_eta) = crate::estimation::impmap::partition_by_eta(
        base_model,
        crate::estimation::impmap::non_fixed_unanchored_thetas(
            base_model,
            &base_model.default_params.theta_fixed,
            &parsed_cov_group_thetas,
            &[],
        ),
    );
    warnings.extend(unanchored_theta_warnings(&with_eta, &no_eta));

    // Advise when `fit_init` was supplied but shares no names with the base
    // model — most likely a fit of a different model was passed in, so the
    // generated FREM model silently fell back to the declared inits.
    if let Some(fi) = fit_init {
        warnings.extend(fit_init_name_warnings(base_model, fi));
    }

    Ok(FremPrepareResult {
        model_path: out_model.to_path_buf(),
        data_path: out_data.to_path_buf(),
        covariate_means: frem_info
            .covariate_names
            .iter()
            .zip(frem_info.covariate_means.iter())
            .map(|(n, &m)| (n.clone(), m))
            .collect(),
        covariate_variances: frem_info
            .covariate_names
            .iter()
            .zip(frem_info.covariate_variances.iter())
            .map(|(n, &v)| (n.clone(), v))
            .collect(),
        fremtype_map: frem_info.fremtype_map.clone(),
        n_total_etas: n_total,
        warnings,
    })
}

/// Simple block parser for .ferx model files.
/// Returns a map of block name → lines within that block.
fn parse_blocks(content: &str) -> Result<HashMap<String, Vec<String>>, String> {
    let mut blocks: HashMap<String, Vec<String>> = HashMap::new();
    let mut current_block: Option<String> = None;

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            let name = trimmed[1..trimmed.len() - 1].to_string();
            current_block = Some(name.clone());
            blocks.entry(name).or_default();
        } else if let Some(ref block) = current_block {
            blocks.get_mut(block).unwrap().push(line.to_string());
        }
    }

    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::*;
    #[allow(unused_imports)]
    use std::collections::HashMap;

    /// #1715 at conversion time: a θ whose ETA is there in a non-mu-referenceable
    /// form is not told to add one, and an ETA-less θ keeps the pre-#1715 text.
    /// One fragment per sentence of the new message, and every cell of
    /// (with-ETA list, ETA-less list).
    #[test]
    fn frem_unanchored_theta_advisory_text() {
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(unanchored_theta_warnings(&[], &[]).is_empty());

        let with_eta_sentences = [
            "enter an individual parameter that carries an ETA, but not as a mu-referenced typical value",
            "e.g. a transformed ETA (Box-Cox, power)",
            "has no closed-form shift and is estimated solely through the importance-weighted M-step",
            "no reason to remove the transform: cross-check the fit against FOCEI, or hold the parameter FIX",
        ];
        let ws = unanchored_theta_warnings(&names(&["TVCL", "LAMBDA"]), &[]);
        assert_eq!(ws.len(), 1, "{ws:?}");
        let w = &ws[0];
        assert!(w.starts_with("FREM conversion: estimated parameter(s) [TVCL, LAMBDA] "), "{w}");
        for frag in with_eta_sentences {
            assert!(w.contains(frag), "missing {frag:?} in: {w}");
        }
        assert!(!w.contains("no associated ETA") && !w.contains("Add an ETA"), "{w}");

        let ws = unanchored_theta_warnings(&[], &names(&["TVKA"]));
        assert_eq!(ws.len(), 1, "{ws:?}");
        assert!(ws[0].contains("[TVKA] have no associated ETA"), "{}", ws[0]);
        assert!(ws[0].contains("Add an ETA to each"), "{}", ws[0]);
        assert!(!ws[0].contains(with_eta_sentences[0]), "{}", ws[0]);

        let ws = unanchored_theta_warnings(&names(&["LAMBDA"]), &names(&["TVKA"]));
        assert_eq!(ws.len(), 2, "{ws:?}");
        assert!(ws.iter().any(|w| w.contains("[TVKA] have no associated ETA")), "{ws:?}");
        assert!(
            ws.iter().any(|w| w.contains("[LAMBDA]") && w.contains(with_eta_sentences[0])),
            "{ws:?}"
        );
    }

    /// #1715 end to end through `prepare_frem`: the Box-Cox typical value and
    /// its shape θ get the transformed-ETA advisory, the ETA-less `TVKA` the
    /// "add an ETA" one, and the mu-referenced `TVV` neither.
    #[test]
    fn prepare_frem_splits_the_unanchored_theta_advisory() {
        let tmp = tempfile::tempdir().unwrap();
        let model_path = tmp.path().join("boxcox.ferx");
        std::fs::write(
            &model_path,
            r"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta LAMBDA(0.5, 0.05, 2.0)
  theta TVV(10.0, 0.1, 1000.0)
  theta TVKA(1.0, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  omega ETA_V ~ 0.04
  sigma EPS ~ 0.04

[covariates]
  WT continuous

[individual_parameters]
  ETAT = (exp(ETA_CL)^LAMBDA - 1) / LAMBDA
  CL   = TVCL * exp(ETAT)
  V    = TVV * exp(ETA_V)
  KA   = TVKA

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(EPS)
",
        )
        .unwrap();
        let data_path = tmp.path().join("boxcox.csv");
        std::fs::write(
            &data_path,
            "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,WT\n\
             1,0,.,1,100,1,0,1,70\n1,1,5.0,0,.,1,0,0,70\n1,4,3.0,0,.,1,0,0,70\n\
             2,0,.,1,100,1,0,1,80\n2,1,4.0,0,.,1,0,0,80\n2,4,2.5,0,.,1,0,0,80\n",
        )
        .unwrap();
        let res = prepare_frem(
            &model_path,
            &data_path,
            &["WT".to_string()],
            None,
            Some(&tmp.path().join("frem.ferx")),
            Some(&tmp.path().join("frem.csv")),
            None,
            None,
        )
        .expect("prepare_frem");
        let ws = &res.warnings;
        let no_eta = ws
            .iter()
            .find(|w| w.contains("have no associated ETA"))
            .unwrap_or_else(|| panic!("expected the ETA-less advisory, got {ws:?}"));
        assert!(no_eta.contains("[TVKA]"), "{no_eta}");
        let with_eta = ws
            .iter()
            .find(|w| w.contains("but not as a mu-referenced typical value"))
            .unwrap_or_else(|| panic!("expected the transformed-ETA advisory, got {ws:?}"));
        assert!(with_eta.contains("[TVCL, LAMBDA]"), "{with_eta}");
        assert!(ws.iter().all(|w| !w.contains("TVV")), "{ws:?}");
    }

    fn make_test_population() -> Population {
        let subjects = vec![
            Subject {
                id: "1".to_string(),
                doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
                obs_times: vec![1.0, 2.0, 4.0],
                obs_raw_times: vec![1.0, 2.0, 4.0],
                observations: vec![5.0, 8.0, 6.0],
                obs_cmts: vec![1, 1, 1],
                covariates: {
                    let mut m = HashMap::new();
                    m.insert("WT".to_string(), 70.0);
                    m.insert("AGE".to_string(), 30.0);
                    m
                },
                cens: vec![0, 0, 0],
                ..Default::default()
            },
            Subject {
                id: "2".to_string(),
                doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
                obs_times: vec![1.0, 2.0],
                obs_raw_times: vec![1.0, 2.0],
                observations: vec![4.0, 7.0],
                obs_cmts: vec![1, 1],
                covariates: {
                    let mut m = HashMap::new();
                    m.insert("WT".to_string(), 80.0);
                    m.insert("AGE".to_string(), 40.0);
                    m
                },
                cens: vec![0, 0],
                ..Default::default()
            },
        ];
        Population {
            subjects,
            covariate_names: vec!["WT".to_string(), "AGE".to_string()],
            dv_column: "dv".to_string(),
            input_columns: Vec::new(),
            exclusions: None,
            warnings: Vec::new(),
        }
    }

    fn make_test_model() -> CompiledModel {
        CompiledModel {
            pk_model: PkModel::OneCptOral,
            error_spec: ErrorSpec::Single(ErrorModel::Proportional),
            pk_param_fn: Box::new(|_, _, _, _t: f64| PkParams::default()),
            n_theta: 3,
            n_eta: 3,
            theta_names: vec!["TVCL".into(), "TVV".into(), "TVKA".into()],
            eta_names: vec!["ETA_CL".into(), "ETA_V".into(), "ETA_KA".into()],
            indiv_param_names: vec!["CL".into(), "V".into(), "KA".into()],
            indiv_param_partials: IndivParamPartials::empty(),
            omega_init_as_sd: vec![false, false, false],
            tv_fn: Some(Box::new(|_t, _c| vec![0.2, 10.0, 1.5])),
            pk_indices: vec![0, 1, 4],
            eta_map: vec![0, 1, 2],
            pk_idx_f64: vec![0.0, 1.0, 4.0],
            sel_flat: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            referenced_covariates: vec![],
            ..crate::types::test_helpers::bare_model(ModelParameters {
                theta: vec![0.2, 10.0, 1.5],
                theta_names: vec!["TVCL".into(), "TVV".into(), "TVKA".into()],
                theta_lower: vec![0.001, 0.1, 0.01],
                theta_upper: vec![10.0, 500.0, 50.0],
                theta_fixed: vec![false, false, false],
                omega_fixed: vec![false, false, false],
                sigma: SigmaVector { values: vec![0.02], names: vec!["PROP_ERR".into()] },
                ..crate::types::test_helpers::bare_params(OmegaMatrix::from_diagonal(
                    &[0.09, 0.04, 0.30],
                    vec!["ETA_CL".into(), "ETA_V".into(), "ETA_KA".into()],
                ))
            })
        }
    }

    #[test]
    fn test_transform_dataset_row_count() {
        let pop = make_test_population();
        let model = make_test_model();
        let covs = vec!["WT".to_string(), "AGE".to_string()];
        let (csv, info) = transform_dataset_for_frem(&pop, &model, &covs, &[], None).unwrap();

        // Subject 1: 1 dose + 2 cov obs + 3 PK obs = 6 rows
        // Subject 2: 1 dose + 2 cov obs + 2 PK obs = 5 rows
        // Total: 11 data rows + 1 header = 12 lines
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines.len(), 12);
        assert_eq!(info.covariate_names.len(), 2);
        assert_eq!(info.n_base_etas, 3);
    }

    #[test]
    fn test_transform_dataset_fremtype_values() {
        let pop = make_test_population();
        let model = make_test_model();
        let covs = vec!["WT".to_string(), "AGE".to_string()];
        let (csv, info) = transform_dataset_for_frem(&pop, &model, &covs, &[], None).unwrap();

        assert_eq!(info.fremtype_map[0], ("WT".to_string(), 100));
        assert_eq!(info.fremtype_map[1], ("AGE".to_string(), 200));

        // Check that FREMTYPE column values are correct.
        let lines: Vec<&str> = csv.lines().collect();
        let header = lines[0];
        let ft_col = header.split(',').position(|h| h == "FREMTYPE").unwrap();

        // Line 2 = dose row for subject 1 → FREMTYPE=0
        assert_eq!(lines[1].split(',').nth(ft_col).unwrap(), "0");
        // Lines 3-4 = covariate obs for subject 1 → FREMTYPE=100, 200
        assert_eq!(lines[2].split(',').nth(ft_col).unwrap(), "100");
        assert_eq!(lines[3].split(',').nth(ft_col).unwrap(), "200");
        // Lines 5-7 = PK obs for subject 1 → FREMTYPE=0
        assert_eq!(lines[4].split(',').nth(ft_col).unwrap(), "0");
    }

    #[test]
    fn test_transform_dataset_preserves_modeled_rate_sentinel() {
        // Regression: the FREM dataset writer must reconstruct the RATE column
        // from `rate_mode`, not from `dose.rate` (which is 0.0 for a modeled
        // infusion). Dropping the -2/-1 sentinel turns a modeled zero-order
        // absorption into an instantaneous bolus, so structural absorption
        // parameters (e.g. MAT) drift when the FREM model is re-fit.
        let mut pop = make_test_population();
        // Subject 1: RATE=-2 (ModeledDuration, D{cmt}).
        pop.subjects[0].doses =
            vec![DoseEvent::modeled(0.0, 100.0, 1, false, 0.0, RateMode::ModeledDuration)];
        // Subject 2: RATE=-1 (ModeledRate, R{cmt}).
        pop.subjects[1].doses =
            vec![DoseEvent::modeled(0.0, 100.0, 1, false, 0.0, RateMode::ModeledRate)];
        let model = make_test_model();
        let covs = vec!["WT".to_string(), "AGE".to_string()];
        let (csv, _) = transform_dataset_for_frem(&pop, &model, &covs, &[], None).unwrap();

        let lines: Vec<&str> = csv.lines().collect();
        let header = lines[0];
        let rate_col = header.split(',').position(|h| h == "RATE").unwrap();
        let evid_col = header.split(',').position(|h| h == "EVID").unwrap();

        // Collect the RATE value on every dose row (EVID=1), in file order.
        let dose_rates: Vec<&str> = lines[1..]
            .iter()
            .filter(|l| l.split(',').nth(evid_col) == Some("1"))
            .map(|l| l.split(',').nth(rate_col).unwrap())
            .collect();
        assert_eq!(dose_rates, vec!["-2", "-1"]);
    }

    #[test]
    fn test_transform_dataset_preserves_fixed_positive_rate() {
        // A literal RATE>0 infusion must round-trip its numeric rate unchanged.
        let mut pop = make_test_population();
        pop.subjects[0].doses = vec![DoseEvent::new(0.0, 100.0, 1, 25.0, false, 0.0)];
        let model = make_test_model();
        let covs = vec!["WT".to_string(), "AGE".to_string()];
        let (csv, _) = transform_dataset_for_frem(&pop, &model, &covs, &[], None).unwrap();

        let lines: Vec<&str> = csv.lines().collect();
        let header = lines[0];
        let rate_col = header.split(',').position(|h| h == "RATE").unwrap();
        let evid_col = header.split(',').position(|h| h == "EVID").unwrap();
        // Subject 1's dose row is the first EVID=1 line.
        let rate = lines[1..]
            .iter()
            .find(|l| l.split(',').nth(evid_col) == Some("1"))
            .map(|l| l.split(',').nth(rate_col).unwrap())
            .unwrap();
        assert_eq!(rate.parse::<f64>().unwrap(), 25.0);
    }

    #[test]
    fn test_transform_dataset_covariate_means() {
        let pop = make_test_population();
        let model = make_test_model();
        let covs = vec!["WT".to_string(), "AGE".to_string()];
        let (_, info) = transform_dataset_for_frem(&pop, &model, &covs, &[], None).unwrap();

        // WT: (70 + 80) / 2 = 75
        assert!((info.covariate_means[0] - 75.0).abs() < 1e-10);
        // AGE: (30 + 40) / 2 = 35
        assert!((info.covariate_means[1] - 35.0).abs() < 1e-10);
    }

    #[test]
    fn test_transform_dataset_covariate_variances() {
        let pop = make_test_population();
        let model = make_test_model();
        let covs = vec!["WT".to_string()];
        let (_, info) = transform_dataset_for_frem(&pop, &model, &covs, &[], None).unwrap();

        // WT: var = ((70-75)^2 + (80-75)^2) / (2-1) = 50
        assert!((info.covariate_variances[0] - 50.0).abs() < 1e-10);
    }

    #[test]
    fn test_transform_dataset_missing_covariate_errors() {
        let pop = make_test_population();
        let model = make_test_model();
        let covs = vec!["NONEXISTENT".to_string()];
        let result = transform_dataset_for_frem(&pop, &model, &covs, &[], None);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("NONEXISTENT"));
    }

    #[test]
    fn test_generate_frem_model_valid_ferx() {
        let base_text = r"
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.04
  omega ETA_KA ~ 0.30
  sigma PROP_ERR ~ 0.02

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)

[fit_options]
  method = focei
  maxiter = 300
";

        let pop = make_test_population();
        let model = make_test_model();
        let covs = vec!["WT".to_string(), "AGE".to_string()];
        let (_, info) = transform_dataset_for_frem(&pop, &model, &covs, &[], None).unwrap();

        let result =
            generate_frem_model(base_text, &model, &info, Path::new("test_frem_data.csv"), None);
        assert!(result.is_ok());

        let model_text = result.unwrap();

        // Should contain fixed covariate thetas.
        assert!(model_text.contains("theta TV_WT("));
        assert!(model_text.contains("FIX"));
        assert!(model_text.contains("theta TV_AGE("));

        // Should contain block_omega with all etas.
        assert!(model_text.contains("block_omega"));
        assert!(model_text.contains("ETA_CL"));
        assert!(model_text.contains("ETA_WT_FREM"));
        assert!(model_text.contains("ETA_AGE_FREM"));

        // Should contain covariate individual parameters.
        assert!(model_text.contains("COV_WT = TV_WT + ETA_WT_FREM"));
        assert!(model_text.contains("COV_AGE = TV_AGE + ETA_AGE_FREM"));

        // Should contain EPSCOV.
        assert!(model_text.contains("EPSCOV"));

        // Should contain FREM fit options.
        assert!(model_text.contains("frem_predictions"));
        assert!(model_text.contains("frem_sigma = EPSCOV"));
    }

    #[test]
    fn test_generate_frem_model_omega_dimensions() {
        let base_text = crate::test_models::ONE_CPT_ORAL_2;

        let pop = make_test_population();
        let model = make_test_model();
        let covs = vec!["WT".to_string()];
        let (_, info) = transform_dataset_for_frem(&pop, &model, &covs, &[], None).unwrap();

        let model_text =
            generate_frem_model(base_text, &model, &info, Path::new("test.csv"), None).unwrap();

        // 3 PK etas + 1 cov eta = 4 total, lower triangle has 4*(4+1)/2 = 10 values
        let block_start = model_text.find("block_omega").unwrap();
        let bracket_start = model_text[block_start..].find('[').unwrap() + block_start;
        let bracket_end = model_text[bracket_start..].find(']').unwrap() + bracket_start;
        let values_str = &model_text[bracket_start + 1..bracket_end];
        let n_values: usize = values_str.split(',').filter(|s| !s.trim().is_empty()).count();
        assert_eq!(n_values, 10); // 4*(4+1)/2
    }

    #[test]
    fn test_generate_frem_model_uses_fit_init_theta_and_omega() {
        // Issue #239: when a prior fit is supplied, its theta/omega estimates
        // seed the generated FREM model's PK init values instead of the base
        // model file's declared inits.
        let base_text = crate::test_models::ONE_CPT_ORAL_2;

        let pop = make_test_population();
        let model = make_test_model();
        let covs = vec!["WT".to_string()];
        let (_, info) = transform_dataset_for_frem(&pop, &model, &covs, &[], None).unwrap();

        let fit_init = FremFitInit {
            theta: vec![
                ("TVCL".to_string(), 0.321),
                ("TVV".to_string(), 12.7),
                ("TVKA".to_string(), 1.42),
            ],
            eta_names: vec!["ETA_CL".into(), "ETA_V".into(), "ETA_KA".into()],
            omega: DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![0.11, 0.05, 0.28])),
        };

        let model_text =
            generate_frem_model(base_text, &model, &info, Path::new("test.csv"), Some(&fit_init))
                .unwrap();

        // Fitted theta values replace the declared inits, bounds untouched.
        assert!(
            model_text.contains("theta TVCL(0.321, 0.001, 10.0)"),
            "expected fitted TVCL init, got:\n{model_text}"
        );
        assert!(
            model_text.contains("theta TVV(12.7, 0.1, 500.0)"),
            "expected fitted TVV init, got:\n{model_text}"
        );
        assert!(
            model_text.contains("theta TVKA(1.42, 0.01, 50.0)"),
            "expected fitted TVKA init, got:\n{model_text}"
        );

        // Fitted omega diagonal (0.11, 0.05, 0.28) replaces the declared
        // (0.09, 0.04, 0.30) on the PK-PK block of the block_omega lower
        // triangle: rows 0, 2, 5 (1-indexed diagonal positions 1, 3, 6).
        let block_start = model_text.find("block_omega").unwrap();
        let bracket_start = model_text[block_start..].find('[').unwrap() + block_start;
        let bracket_end = model_text[bracket_start..].find(']').unwrap() + bracket_start;
        let rows: Vec<Vec<f64>> = model_text[bracket_start + 1..bracket_end]
            .lines()
            .map(|l| l.trim().trim_end_matches(','))
            .filter(|l| !l.is_empty())
            .map(|l| l.split(',').map(|v| v.trim().parse::<f64>().unwrap()).collect())
            .collect();
        assert!((rows[0][0] - 0.11).abs() < 1e-9, "ETA_CL diag: {:?}", rows[0]);
        assert!((rows[1][1] - 0.05).abs() < 1e-9, "ETA_V diag: {:?}", rows[1]);
        assert!((rows[2][2] - 0.28).abs() < 1e-9, "ETA_KA diag: {:?}", rows[2]);
    }

    #[test]
    fn test_generate_frem_model_tolerates_fit_init_omega_dim_mismatch() {
        // Regression: a malformed `FremFitInit` whose `eta_names` is longer than
        // its `omega` is dimensioned must degrade gracefully (fall back to the
        // declared omega) instead of panicking on an out-of-bounds index inside
        // `fit_omega_value`. The base model has 3 PK etas; here `omega` is only
        // 2x2, so the ETA_KA lookup (index 2) is out of range.
        let base_text = crate::test_models::ONE_CPT_ORAL_2;

        let pop = make_test_population();
        let model = make_test_model();
        let covs = vec!["WT".to_string()];
        let (_, info) = transform_dataset_for_frem(&pop, &model, &covs, &[], None).unwrap();

        // eta_names names all 3 PK etas, but omega is only 2x2 (ETA_KA -> idx 2
        // is out of bounds).
        let fit_init = FremFitInit {
            theta: vec![("TVCL".to_string(), 0.321)],
            eta_names: vec!["ETA_CL".into(), "ETA_V".into(), "ETA_KA".into()],
            omega: DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![0.11, 0.05])),
        };

        // Must not panic; the in-range ETA_CL/ETA_V entries are seeded from the
        // fit, ETA_KA falls back to the declared 0.30.
        let model_text =
            generate_frem_model(base_text, &model, &info, Path::new("test.csv"), Some(&fit_init))
                .unwrap();

        let block_start = model_text.find("block_omega").unwrap();
        let bracket_start = model_text[block_start..].find('[').unwrap() + block_start;
        let bracket_end = model_text[bracket_start..].find(']').unwrap() + bracket_start;
        let rows: Vec<Vec<f64>> = model_text[bracket_start + 1..bracket_end]
            .lines()
            .map(|l| l.trim().trim_end_matches(','))
            .filter(|l| !l.is_empty())
            .map(|l| l.split(',').map(|v| v.trim().parse::<f64>().unwrap()).collect())
            .collect();
        assert!((rows[0][0] - 0.11).abs() < 1e-9, "ETA_CL diag: {:?}", rows[0]);
        assert!((rows[1][1] - 0.05).abs() < 1e-9, "ETA_V diag: {:?}", rows[1]);
        // ETA_KA out of range in fit omega -> declared 0.30 retained.
        assert!((rows[2][2] - 0.30).abs() < 1e-9, "ETA_KA diag: {:?}", rows[2]);
    }

    #[test]
    fn test_fit_init_name_warnings() {
        let model = make_test_model(); // thetas TVCL/TVV/TVKA, etas ETA_CL/V/KA

        // Names line up (case-insensitively) -> no advisory.
        let ok = FremFitInit {
            theta: vec![("tvcl".into(), 0.3)],
            eta_names: vec!["eta_cl".into()],
            omega: DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![0.1])),
        };
        assert!(fit_init_name_warnings(&model, &ok).is_empty());

        // A different model's fit: no theta and no eta names match -> two
        // advisories, one per axis.
        let wrong = FremFitInit {
            theta: vec![("FOO".into(), 1.0)],
            eta_names: vec!["ETA_BAR".into()],
            omega: DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![0.1])),
        };
        let w = fit_init_name_warnings(&model, &wrong);
        assert_eq!(w.len(), 2, "{w:?}");
        assert!(w[0].contains("theta names"));
        assert!(w[1].contains("eta names"));

        // Theta matches but eta does not -> only the eta advisory.
        let theta_only = FremFitInit {
            theta: vec![("TVCL".into(), 0.3)],
            eta_names: vec!["ETA_BAR".into()],
            omega: DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![0.1])),
        };
        let w = fit_init_name_warnings(&model, &theta_only);
        assert_eq!(w.len(), 1, "{w:?}");
        assert!(w[0].contains("eta names"));

        // Nothing to compare (empty fit) -> no advisory.
        let empty = FremFitInit { theta: vec![], eta_names: vec![], omega: DMatrix::zeros(0, 0) };
        assert!(fit_init_name_warnings(&model, &empty).is_empty());
    }

    #[test]
    fn test_override_theta_init_fallbacks() {
        static THETA_HEAD_RE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
            Regex::new(r"(?i)^\s*theta\s+(\w+)\s*\(\s*([0-9eE.+-]+)").unwrap()
        });
        let re = &*THETA_HEAD_RE;
        let fit = FremFitInit {
            theta: vec![("TVCL".into(), 0.321)],
            eta_names: vec![],
            omega: DMatrix::zeros(0, 0),
        };

        // Matched name -> init token replaced, bounds untouched.
        assert_eq!(
            override_theta_init("theta TVCL(0.2, 0.001, 10.0)", &fit, &re),
            "theta TVCL(0.321, 0.001, 10.0)"
        );
        // Name not present in the fit -> line returned unchanged.
        assert_eq!(
            override_theta_init("theta TVV(10.0, 0.1, 500.0)", &fit, &re),
            "theta TVV(10.0, 0.1, 500.0)"
        );
        // Line the regex cannot parse -> returned unchanged.
        assert_eq!(override_theta_init("theta MALFORMED", &fit, &re), "theta MALFORMED");
    }

    #[test]
    fn test_fit_omega_value_lookup_and_bounds() {
        let fit = FremFitInit {
            theta: vec![],
            eta_names: vec!["ETA_CL".into(), "ETA_V".into()],
            omega: DMatrix::from_row_slice(2, 2, &[0.11, 0.02, 0.02, 0.05]),
        };
        // In-range, case-insensitive, symmetric.
        assert_eq!(fit_omega_value(&fit, "eta_cl", "eta_v"), Some(0.02));
        assert_eq!(fit_omega_value(&fit, "ETA_V", "ETA_V"), Some(0.05));
        // Name absent -> None.
        assert_eq!(fit_omega_value(&fit, "ETA_CL", "ETA_KA"), None);

        // Name present but index outside the (smaller) omega -> None, no panic.
        let mismatched = FremFitInit {
            theta: vec![],
            eta_names: vec!["ETA_CL".into(), "ETA_V".into(), "ETA_KA".into()],
            omega: DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![0.11, 0.05])),
        };
        assert_eq!(fit_omega_value(&mismatched, "ETA_KA", "ETA_KA"), None);
        assert_eq!(fit_omega_value(&mismatched, "ETA_CL", "ETA_KA"), None);
    }

    #[test]
    fn test_generate_frem_model_preserves_scaling_block() {
        // Regression (#406): the base model's `[scaling] obs_scale` block must be
        // carried into the generated FREM model. Dropping it rescales every
        // prediction (here NONMEM's CP = A*1000/V), which the estimator then
        // compensates by collapsing a PK typical value (TVCL → ~1e-2).
        let base_text = r"
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.04
  omega ETA_KA ~ 0.30
  sigma PROP_ERR ~ 0.02

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[scaling]
  obs_scale = 0.001

[error_model]
  DV ~ proportional(PROP_ERR)
";
        let pop = make_test_population();
        let model = make_test_model();
        let covs = vec!["WT".to_string()];
        let (_, info) = transform_dataset_for_frem(&pop, &model, &covs, &[], None).unwrap();

        let model_text =
            generate_frem_model(base_text, &model, &info, Path::new("test.csv"), None).unwrap();

        assert!(
            model_text.contains("[scaling]"),
            "generated FREM model dropped the [scaling] block:\n{model_text}"
        );
        assert!(
            model_text.contains("obs_scale = 0.001"),
            "generated FREM model dropped obs_scale:\n{model_text}"
        );
        // The generated model must still parse (block placement is valid).
        crate::parser::model_parser::parse_model_string(&model_text)
            .expect("generated FREM model parses");
    }

    /// #1721 review: the base model's `[eta_shape]` is carried into the FREM model, so the
    /// FREM run fits the shaped model, and an auto-declared shape θ (`boxcox()` →
    /// `LAMBDA_ETA_CL`) is declared there too. Dies under: the block dropped (the generated
    /// model reads `exp(ETA_CL)` unshaped and declares no λ).
    #[test]
    fn test_generate_frem_model_keeps_eta_shape() {
        let base_text = r"
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.04
  omega ETA_KA ~ 0.30
  sigma PROP_ERR ~ 0.02

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)

[eta_shape]
  ETA_CL ~ boxcox()

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)
";
        let pop = make_test_population();
        let model = make_test_model();
        let covs = vec!["WT".to_string()];
        let (_, info) = transform_dataset_for_frem(&pop, &model, &covs, &[], None).unwrap();
        let model_text =
            generate_frem_model(base_text, &model, &info, Path::new("test.csv"), None).unwrap();
        assert!(
            model_text.contains("[eta_shape]") && model_text.contains("ETA_CL ~ boxcox()"),
            "{model_text}"
        );
        let frem = crate::parser::model_parser::parse_model_string(&model_text)
            .expect("generated FREM model parses");
        assert!(frem.theta_names.iter().any(|n| n == "LAMBDA_ETA_CL"), "{:?}", frem.theta_names);
        // The shape is read: the same FREM model without the block gives another CL at
        // ETA_CL = 0.5 (Box-Cox at λ = 0.01 maps 0.5 to 0.50125).
        let unshaped_text = model_text.replace("[eta_shape]", "").replace("ETA_CL ~ boxcox()", "");
        let unshaped = crate::parser::model_parser::parse_model_string(&unshaped_text)
            .expect("the unshaped twin parses");
        let at = |m: &CompiledModel| {
            let mut eta = vec![0.0; m.n_eta];
            eta[0] = 0.5;
            let th: Vec<f64> = m
                .theta_names
                .iter()
                .map(|n| {
                    let k = frem.theta_names.iter().position(|x| x == n).unwrap();
                    frem.default_params.theta[k]
                })
                .collect();
            format!("{:?}", (m.pk_param_fn)(&th, &eta, &std::collections::HashMap::new(), 0.0))
        };
        assert_ne!(at(&frem), at(&unshaped), "the FREM model reads ETA_CL unshaped");

        // #1721 review r3, row 1: under `fit_init` the auto-declared λ warm-starts from the
        // fit like every other θ, instead of restarting at its default 0.01. Dies under: the
        // `pin_auto_theta` pass dropped (λ back at 0.01). Review r4, row A: FREM hands the
        // helper raw lines, so the commented line must pin too. Dies under: the comment not
        // stripped in `pin_auto_theta` (the commented case falls back to 0.01).
        let fit_init = FremFitInit {
            theta: vec![("TVCL".into(), 0.3), ("LAMBDA_ETA_CL".into(), -0.42)],
            eta_names: vec![],
            omega: DMatrix::zeros(0, 0),
        };
        let commented = base_text.replace("ETA_CL ~ boxcox()", "ETA_CL ~ boxcox()  # heavy tail");
        for text in [base_text, commented.as_str()] {
            let warm =
                generate_frem_model(text, &model, &info, Path::new("test.csv"), Some(&fit_init))
                    .unwrap();
            assert!(warm.contains("ETA_CL ~ boxcox(LAMBDA_ETA_CL)"), "{warm}");
            let warm = crate::parser::model_parser::parse_model_string(&warm)
                .expect("the warm-started FREM model parses");
            let k = warm.theta_names.iter().position(|n| n == "LAMBDA_ETA_CL").expect("λ declared");
            assert_eq!(warm.default_params.theta[k], -0.42, "{text}");
        }
    }

    /// FREM-converts `base_text` (covariates WT, AGE) and parses the result.
    fn frem_convert_and_parse(
        base_text: &str, fit_init: Option<&FremFitInit>,
    ) -> (String, CompiledModel) {
        let base =
            crate::parser::model_parser::parse_model_string(base_text).expect("base model parses");
        let pop = make_test_population();
        let covs = vec!["WT".to_string(), "AGE".to_string()];
        let (_, info) = transform_dataset_for_frem(&pop, &base, &covs, &[], None).unwrap();
        let text =
            generate_frem_model(base_text, &base, &info, Path::new("t.csv"), fit_init).unwrap();
        let parsed = crate::parser::model_parser::parse_model_string(&text)
            .unwrap_or_else(|e| panic!("generated FREM model does not parse: {e}\n{text}"));
        (text, parsed)
    }

    fn eta_index(model: &CompiledModel, name: &str) -> usize {
        model
            .eta_names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("no eta {name} in {:?}", model.eta_names))
    }

    #[test]
    fn frem_preserves_lognormal_margins_and_declares_automatic_density_shapes() {
        let text = "[parameters]\n  theta CL0(0.2)\n  theta V0(10.0)\n  \
                    omega ETA_CL ~ 0.09 density lognormal\n  omega ETA_V ~ 0.04\n  \
                    sigma ADD ~ 0.1 (sd)\n\n[individual_parameters]\n  CL = CL0 * ETA_CL\n  \
                    V = V0 * exp(ETA_V)\n\n[structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\n\
                    [error_model]\n  DV ~ additive(ADD)\n";
        let mixed = text.replace("omega ETA_V ~ 0.04", "omega ETA_V ~ 0.04 density t()");
        for base_text in [text, mixed.as_str()] {
            let (generated, model) = frem_convert_and_parse(base_text, None);
            assert!(generated.contains("ETA_CL = lognormal"), "{generated}");
            let params = &model.default_params;
            let mut eta = nalgebra::DVector::zeros(model.n_eta);
            let cl = eta_index(&model, "ETA_CL");
            for latent in [0.0_f64, -0.3] {
                eta[cl] = latent;
                let pk = (model.pk_param_fn)(&params.theta, eta.as_slice(), &HashMap::new(), 0.0);
                assert!((pk.cl() - 0.2 * latent.exp()).abs() < 1e-14);
            }
            if base_text == mixed.as_str() {
                assert!(model.theta_names.iter().any(|name| name == "NU_ETA_V"));
            }

            // With additive error the conditional FOCE and FOCEI objectives agree.
            // An observed covariate row has its own σ; scoring it as PK breaks equality.
            let mut s = make_test_population().subjects.remove(0);
            s.fremtype = vec![100, 0, 0];
            s.observations[0] = 75.005;
            eta.fill(0.0);
            let h = DMatrix::from_element(s.observations.len(), model.n_eta, 0.2);
            let objective = |interaction| {
                crate::stats::likelihood::foce_subject_nll(
                    &model,
                    &s,
                    &params.theta,
                    &eta,
                    &h,
                    &params.omega,
                    &params.sigma.values,
                    &[],
                    interaction,
                )
            };
            let (foce, focei) = (objective(false), objective(true));
            assert!(foce.is_finite() && focei.is_finite());
            assert!((foce - focei).abs() < 1e-9, "FOCE {foce} vs FOCEI {focei}");
        }
    }

    const IIV_ON_RUV_BASE: &str = r"
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  omega ETA_CL  ~ 0.09
  omega ETA_RUV ~ 0.30
  omega ETA_V   ~ 0.04
  sigma ADD ~ 0.2 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ log_additive(ADD)
  iiv_on_ruv = ETA_RUV
";

    #[test]
    fn generate_frem_model_keeps_the_iiv_on_ruv_eta_out_of_the_covariate_block() {
        // #904: the generator put every base eta — the `iiv_on_ruv` one too —
        // into the FREM block with nonzero covariate cross-terms, so covariates
        // were modelled as explaining residual-error IIV. NONMEM / PsN FREM keep
        // it in its own $OMEGA. ETA_RUV is declared *between* two PK etas so a
        // wrong index map in the block rebuild shows up on ETA_V.
        // The fit carries a nonzero ETA_CL × ETA_RUV covariance the diagonal
        // base never declared: structure comes from the base, so ETA_RUV still
        // leaves the block.
        let fit_init = FremFitInit {
            theta: Vec::new(),
            eta_names: vec!["ETA_CL".into(), "ETA_RUV".into()],
            omega: DMatrix::from_row_slice(2, 2, &[0.11, 0.02, 0.02, 0.25]),
        };
        let (text, m) = frem_convert_and_parse(IIV_ON_RUV_BASE, Some(&fit_init));

        let block_line = text.lines().find(|l| l.contains("block_omega")).unwrap();
        assert!(
            !block_line.contains("ETA_RUV"),
            "iiv_on_ruv eta is inside the FREM block:\n{text}"
        );
        assert!(
            text.contains("omega ETA_RUV ~ 2.500000e-1\n"),
            "no standalone ETA_RUV omega seeded from the fit:\n{text}"
        );

        let ruv = eta_index(&m, "ETA_RUV");
        assert_eq!(m.residual_error_eta, Some(ruv), "iiv_on_ruv no longer binds ETA_RUV");
        let om = &m.default_params.omega.matrix;
        let (cl, v) = (eta_index(&m, "ETA_CL"), eta_index(&m, "ETA_V"));
        assert_eq!(om[(cl, cl)], 0.11, "ETA_CL lost its fitted variance");
        assert_eq!(om[(v, v)], 0.04, "ETA_V lost its declared variance");
        for cov in ["ETA_WT_FREM", "ETA_AGE_FREM"] {
            let c = eta_index(&m, cov);
            assert_eq!(om[(ruv, c)], 0.0, "ETA_RUV × {cov} is not zero");
            // The straddle: a PK eta still gets its covariate cross-term.
            assert!(om[(cl, c)] > 0.0, "ETA_CL × {cov} lost its cross-term");
            assert!(om[(v, c)] > 0.0, "ETA_V × {cov} lost its cross-term");
        }
        assert!(!m.default_params.omega_fixed[ruv]);

        // A FIXed base ETA_RUV stays FIXed.
        let fixed = IIV_ON_RUV_BASE.replace("ETA_RUV ~ 0.30", "ETA_RUV ~ 0.30 FIX");
        let (text, m) = frem_convert_and_parse(&fixed, None);
        assert!(
            m.default_params.omega_fixed[eta_index(&m, "ETA_RUV")],
            "FIX on the iiv_on_ruv omega was dropped:\n{text}"
        );
    }

    #[test]
    fn generate_frem_model_keeps_a_correlated_iiv_on_ruv_eta_in_the_block() {
        // A base model that correlates the iiv_on_ruv eta with a PK eta keeps
        // that covariance — so it stays in the block — but covariates still get
        // no cross-term on it (#904).
        let base = IIV_ON_RUV_BASE
            .replace(
                "  omega ETA_CL  ~ 0.09\n  omega ETA_RUV ~ 0.30\n",
                "  block_omega (ETA_CL, ETA_RUV) = [0.09, 0.01, 0.30]\n",
            )
            .to_string();
        assert!(base.contains("block_omega (ETA_CL, ETA_RUV)"));
        let (text, m) = frem_convert_and_parse(&base, None);

        let block_line = text.lines().find(|l| l.contains("block_omega")).unwrap();
        assert!(block_line.contains("ETA_RUV"), "correlated ETA_RUV left the block:\n{text}");
        let om = &m.default_params.omega.matrix;
        let (cl, ruv) = (eta_index(&m, "ETA_CL"), eta_index(&m, "ETA_RUV"));
        assert_eq!(om[(cl, ruv)], 0.01, "ETA_CL × ETA_RUV covariance lost:\n{text}");
        for cov in ["ETA_WT_FREM", "ETA_AGE_FREM"] {
            let c = eta_index(&m, cov);
            assert_eq!(om[(ruv, c)], 0.0, "ETA_RUV × {cov} is not zero:\n{text}");
            assert!(om[(cl, c)] > 0.0, "ETA_CL × {cov} lost its cross-term");
        }

        // The block membership is structural: a covariance declared as exactly
        // 0.0 inside the block, or fitted to exactly 0.0, is still a free
        // parameter and must stay estimable in the FREM block.
        let zero_init = base.replace("[0.09, 0.01, 0.30]", "[0.09, 0.0, 0.30]");
        assert!(zero_init.contains("[0.09, 0.0, 0.30]"));
        let zero_fit = FremFitInit {
            theta: Vec::new(),
            eta_names: vec!["ETA_CL".into(), "ETA_RUV".into()],
            omega: DMatrix::from_row_slice(2, 2, &[0.09, 0.0, 0.0, 0.30]),
        };
        for (label, b, fi) in [
            ("declared 0.0", zero_init.as_str(), None),
            ("fitted 0.0", base.as_str(), Some(&zero_fit)),
        ] {
            let (text, m) = frem_convert_and_parse(b, fi);
            let block_line = text.lines().find(|l| l.contains("block_omega")).unwrap();
            assert!(
                block_line.contains("ETA_RUV"),
                "{label}: ETA_RUV left the block, dropping a free covariance:\n{text}"
            );
            let (cl, ruv) = (eta_index(&m, "ETA_CL"), eta_index(&m, "ETA_RUV"));
            assert!(
                m.default_params.omega.free_mask[(cl, ruv)],
                "{label}: ETA_CL × ETA_RUV is no longer a free covariance:\n{text}"
            );
        }
    }

    #[test]
    fn frem_partition_samples_missing_covariate_etas() {
        // Regression (#406): a subject missing a covariate pseudo-obs row (the
        // FREM data omits rows for missing covariate values) must NOT bail to the
        // unstable full-dimensional IS. subject_frem_partition puts the missing
        // covariate eta into the *sampled* set (with the PK etas) and pins only
        // the observed covariate eta at its data deviation.
        let mut map = std::collections::HashMap::new();
        map.insert(100u16, (0usize, 1usize)); // FREMTYPE 100 -> (theta 0, eta 1) OBSERVED
        map.insert(300u16, (0usize, 3usize)); // FREMTYPE 300 -> (theta 0, eta 3) MISSING
        let fc = FremConfig { fremtype_to_indices: map, covariate_sigma_index: 0 };
        let mut subj = make_test_population().subjects.remove(0);
        subj.obs_times = vec![1.0, 1.0];
        subj.obs_raw_times = vec![1.0, 1.0];
        subj.observations = vec![5.0, 7.0]; // row1 = PK obs, row2 = FREMTYPE 100 cov obs
        subj.obs_cmts = vec![1, 1];
        subj.cens = vec![0, 0];
        subj.fremtype = vec![0, 100]; // FREMTYPE 300 (eta 3) has NO row -> missing

        let theta = vec![0.2, 10.0, 1.5];
        let (sampled, observed, d) =
            crate::estimation::importance_sampling::subject_frem_partition(
                &subj,
                &theta,
                &fc,
                &[0, 2], // pk etas
                &[1, 3], // covariate etas
            )
            .expect("Some when at least one covariate observed");

        assert_eq!(sampled, vec![0, 2, 3], "missing cov eta 3 joins the sampled PK set");
        assert_eq!(observed, vec![1], "only eta 1 (FREMTYPE 100) is observed");
        assert_eq!(d.len(), 1);
        assert!((d[0] - (7.0 - 0.2)).abs() < 1e-12, "d = cov_obs - TV");
    }

    #[test]
    fn obs_nll_does_not_clamp_negative_covariate_pseudo_obs() {
        // Regression (#406): a FREM covariate pseudo-observation predicts a
        // covariate *value* (TV+eta), which can be ≤ 0 for centered/standardized/
        // log-scale covariates. obs_nll_subject_into must NOT clamp that prediction
        // to 1e-12 (which would fabricate a huge residual and corrupt the
        // Rao-Blackwellised IS marginal/weights). Here the covariate obs is -5.0
        // and eta is chosen so the prediction is exactly -5.0 (residual 0), so the
        // row must contribute only 0.5·ln(R). Without the fix the clamped
        // prediction (1e-12) gives residual ≈ -5 and obs_nll ≈ 0.5·(25/R) ≈ 3.1e4.
        let mut model = make_test_model();
        let mut map = std::collections::HashMap::new();
        map.insert(100u16, (0usize, 1usize)); // FREMTYPE 100 -> (theta TVCL idx 0, eta idx 1)
        model.frem_config = Some(FremConfig {
            fremtype_to_indices: map,
            covariate_sigma_index: 0, // sigma[0] = 0.02 -> R = 4e-4
        });

        let mut subj = make_test_population().subjects.remove(0);
        subj.obs_times = vec![1.0];
        subj.obs_raw_times = vec![1.0];
        subj.observations = vec![-5.0]; // negative covariate pseudo-obs
        subj.obs_cmts = vec![1];
        subj.cens = vec![0];
        subj.fremtype = vec![100];

        let theta = model.default_params.theta.clone(); // [0.2, 10.0, 1.5]
                                                        // pred(cov row) = theta[0] + eta[1] = 0.2 + eta[1]; want -5.0 -> eta[1] = -5.2
        let eta = vec![0.0, -5.2, 0.0];
        let sigma = model.default_params.sigma.values.clone();
        let mut scratch = crate::pk::EventPkParams::with_capacity_for(&subj);

        let nll = crate::stats::likelihood::obs_nll_subject_into(
            &model,
            &subj,
            &theta,
            &sigma,
            model.residual_cov_theta(&theta),
            &eta,
            &mut scratch,
        );
        assert!(nll.is_finite(), "obs_nll should be finite, got {nll}");
        // R = 0.02² = 4e-4; with residual 0 the row contributes 0.5·ln(4e-4) ≈ -3.9.
        assert!(
            nll < 1.0,
            "negative covariate pseudo-obs with residual 0 should give a small \
             obs_nll (~-3.9), not the clamped ~3.1e4; got {nll}"
        );
    }

    #[test]
    fn test_parse_blocks() {
        let content = "[parameters]\n  theta TVCL(0.2)\n\n[error_model]\n  DV ~ additive(ERR)\n";
        let blocks = parse_blocks(content).unwrap();
        assert!(blocks.contains_key("parameters"));
        assert!(blocks.contains_key("error_model"));
        assert_eq!(blocks["parameters"].len(), 2); // theta line + empty line
    }

    fn decl(name: &str, kind: CovariateKind) -> CovariateDecl {
        CovariateDecl { levels: None, name: name.to_string(), kind }
    }

    #[test]
    fn resolve_covariates_uses_all_declared_when_no_filter() {
        // Empty filter → every declared covariate; categorical split from `kind`.
        let decls = vec![
            decl("WT", CovariateKind::Continuous),
            decl("CRCL", CovariateKind::Continuous),
            decl("SEX", CovariateKind::Categorical),
        ];
        let (covs, cats) = resolve_frem_covariates(&[], None, Some(&decls)).unwrap();
        assert_eq!(covs, vec!["WT", "CRCL", "SEX"]);
        assert_eq!(cats, vec!["SEX"]);
    }

    #[test]
    fn apply_frem_prediction_override_replaces_only_covariate_rows() {
        // FREMTYPE > 0 rows are replaced with theta[k] + eta[m]; PK rows (FREMTYPE 0)
        // are left untouched.
        let mut model = make_test_model();
        // Map FREMTYPE 100 -> (theta TVCL idx 0, eta ETA_V idx 1).
        let mut map = std::collections::HashMap::new();
        map.insert(100u16, (0usize, 1usize));
        model.frem_config = Some(FremConfig { fremtype_to_indices: map, covariate_sigma_index: 0 });

        let mut subj = make_test_population().subjects.remove(0); // 3 obs
        subj.fremtype = vec![0, 100, 0];

        let theta = model.default_params.theta.clone(); // [0.2, 10.0, 1.5]
        let eta = vec![0.1, 0.2, 0.3];
        let mut preds = vec![5.0, 8.0, 6.0];
        crate::pk::apply_frem_prediction_override(&model, &subj, &theta, &eta, &mut preds);

        assert_eq!(preds[0], 5.0); // PK row untouched
        assert_eq!(preds[2], 6.0); // PK row untouched
        assert_eq!(preds[1], theta[0] + eta[1]); // covariate row = TVCL + ETA_V = 0.4
    }

    #[test]
    fn resolve_covariates_filter_selects_subset_in_filter_order() {
        // A non-empty filter selects a subset; order follows the filter, kinds
        // come from the block.
        let decls = vec![
            decl("WT", CovariateKind::Continuous),
            decl("CRCL", CovariateKind::Continuous),
            decl("SEX", CovariateKind::Categorical),
        ];
        let (covs, cats) =
            resolve_frem_covariates(&["SEX".to_string(), "WT".to_string()], None, Some(&decls))
                .unwrap();
        assert_eq!(covs, vec!["SEX", "WT"]);
        assert_eq!(cats, vec!["SEX"]);
    }

    #[test]
    fn resolve_covariates_filter_with_undeclared_name_errors() {
        // Filtering to a covariate not in the block is an error.
        let decls = vec![decl("WT", CovariateKind::Continuous)];
        let err = resolve_frem_covariates(&["AGE".to_string()], None, Some(&decls)).unwrap_err();
        assert!(err.contains("AGE") && err.contains("[covariates]"), "got: {err}");
    }

    #[test]
    fn resolve_covariates_categorical_override() {
        // The override forces the categorical split regardless of block kinds.
        let decls =
            vec![decl("WT", CovariateKind::Continuous), decl("SEX", CovariateKind::Categorical)];
        let (covs, cats) =
            resolve_frem_covariates(&[], Some(&["WT".to_string()]), Some(&decls)).unwrap();
        assert_eq!(covs, vec!["WT", "SEX"]);
        assert_eq!(cats, vec!["WT"]);
    }

    #[test]
    fn resolve_covariates_filter_is_case_insensitive_and_canonicalizes() {
        // Filter matches the declaration case-insensitively; the declared
        // (canonical) name is returned.
        let decls = vec![decl("WT", CovariateKind::Continuous)];
        let (covs, _) = resolve_frem_covariates(&["wt".to_string()], None, Some(&decls)).unwrap();
        assert_eq!(covs, vec!["WT"]);
    }

    #[test]
    fn resolve_covariates_filter_rejects_duplicates() {
        let decls =
            vec![decl("WT", CovariateKind::Continuous), decl("AGE", CovariateKind::Continuous)];
        // Exact and case-variant duplicates both error.
        assert!(resolve_frem_covariates(&["WT".to_string(), "WT".to_string()], None, Some(&decls))
            .is_err());
        let err =
            resolve_frem_covariates(&["WT".to_string(), "wt".to_string()], None, Some(&decls))
                .unwrap_err();
        assert!(err.contains("more than once"), "got: {err}");
    }

    #[test]
    fn resolve_covariates_categorical_override_must_be_selected() {
        // An override naming a covariate that isn't in the FREM set is an error.
        let decls =
            vec![decl("WT", CovariateKind::Continuous), decl("SEX", CovariateKind::Categorical)];
        // SEX is excluded by the filter, so overriding it categorical is invalid.
        let err =
            resolve_frem_covariates(&["WT".to_string()], Some(&["SEX".to_string()]), Some(&decls))
                .unwrap_err();
        assert!(err.contains("not among the selected"), "got: {err}");
    }

    /// #3533 regression (L135): `covariates = ["WT"]` over a data column `wt` reads
    /// the column. Dies under: the case-insensitive existence check over an exact read
    /// restored (every value reads as missing, so the transform refuses).
    #[test]
    fn a_covariate_reads_its_column_by_the_name_rule() {
        let mut pop = make_test_population();
        pop.covariate_names = vec!["wt".to_string(), "AGE".to_string()];
        for s in &mut pop.subjects {
            let v = s.covariates.remove("WT").unwrap();
            s.covariates.insert("wt".to_string(), v);
        }
        let (csv, info) =
            transform_dataset_for_frem(&pop, &make_test_model(), &["WT".to_string()], &[], None)
                .expect("`WT` reads the column `wt`");
        assert_eq!(info.covariate_names, ["wt"]);
        assert_eq!(info.covariate_means, [75.0]);
        // One pseudo-observation per subject, carrying its value.
        assert!(csv.contains("\n1,1,70,0,0,1,0,0,0,0,0,100,"), "{csv}");
        assert!(csv.contains("\n2,1,80,0,0,1,0,0,0,0,0,100,"), "{csv}");
    }

    /// #3533: a covariate two data columns match only by case, neither as written,
    /// is refused rather than read from the first.
    #[test]
    fn a_covariate_matching_two_columns_by_case_is_refused() {
        let mut pop = make_test_population();
        pop.covariate_names = vec!["Wt".to_string(), "wT".to_string()];
        let err =
            transform_dataset_for_frem(&pop, &make_test_model(), &["WT".to_string()], &[], None)
                .unwrap_err();
        assert!(err.starts_with("E_FREM_AMBIGUOUS_COLUMN: FREM covariate `WT`"), "{err}");
        assert!(err.contains("`Wt` and `wT`"), "{err}");
    }

    /// #3533: θ or η names in a hand-built `FremFitInit` that differ only in case are
    /// refused by both public entry points. Dies under: the `reject_fit_init_case_twins`
    /// call removed from either (`generate_frem_model` then warm-starts both twins from
    /// the first; `prepare_frem` goes on to read the missing model file instead).
    #[test]
    fn fit_init_case_twins_are_refused_by_both_entry_points() {
        let model = make_test_model();
        let (_, info) = transform_dataset_for_frem(
            &make_test_population(),
            &model,
            &["WT".to_string()],
            &[],
            None,
        )
        .unwrap();
        let theta_twins = FremFitInit {
            theta: vec![("TVCL".to_string(), 0.111), ("tvcl".to_string(), 0.555)],
            eta_names: vec!["ETA_CL".into()],
            omega: DMatrix::from_element(1, 1, 0.1),
        };
        let eta_twins = FremFitInit {
            theta: vec![("TVCL".to_string(), 0.111)],
            eta_names: vec!["ETA_CL".into(), "eta_cl".into()],
            omega: DMatrix::from_element(2, 2, 0.1),
        };
        let missing = Path::new("/nonexistent/3533/model.ferx");
        for (fi, kind, b) in [(&theta_twins, "theta", "tvcl"), (&eta_twins, "eta", "eta_cl")] {
            let want = format!("{kind} `{b}`, which differ only in case");
            let generated = generate_frem_model(
                crate::test_models::ONE_CPT_ORAL_2,
                &model,
                &info,
                Path::new("t.csv"),
                Some(fi),
            )
            .unwrap_err();
            let prepared =
                prepare_frem(missing, missing, &[], None, None, None, None, Some(fi)).unwrap_err();
            for err in [generated, prepared] {
                assert!(err.starts_with("E_FREM_CASE_TWINS: "), "{kind}: {err}");
                assert!(err.contains(&want), "{kind}: {err}");
                assert!(err.ends_with("both would get one value. Rename one."), "{kind}: {err}");
            }
        }
    }

    /// #3533: selecting `WT` and `wt` together would generate `TV_WT` and
    /// `ETA_WT_FREM` twice; refused before any name is built, by
    /// `transform_dataset_for_frem` on the names as written (over two columns, or over
    /// a lone `WT` both resolve to) and by `generate_frem_model` on a hand-built
    /// `FremDataInfo`. Dies under: either `reject_covariate_case_twins` call removed
    /// (the transform then reads `WT` twice, or the model declares `TV_WT` twice).
    #[test]
    fn covariates_whose_generated_names_collide_are_refused() {
        let mut two_columns = make_test_population();
        two_columns.covariate_names = vec!["WT".to_string(), "wt".to_string()];
        for s in &mut two_columns.subjects {
            s.covariates.insert("wt".to_string(), 1.0 + s.covariates["WT"]);
        }
        let model = make_test_model();
        let twins = ["WT".to_string(), "wt".to_string()];
        let want = "E_FREM_CASE_TWINS: FREM covariates `WT` and `wt` would both generate \
                    `TV_WT` and `ETA_WT_FREM`. Select one of them.";
        for pop in [&two_columns, &make_test_population()] {
            let err = transform_dataset_for_frem(pop, &model, &twins, &[], None).unwrap_err();
            assert_eq!(err, want, "{:?}", pop.covariate_names);
        }
        let (_, mut info) = transform_dataset_for_frem(
            &make_test_population(),
            &model,
            &["WT".to_string(), "AGE".to_string()],
            &[],
            None,
        )
        .unwrap();
        info.covariate_names[1] = "wt".to_string();
        info.fremtype_map[1].0 = "wt".to_string();
        let err = generate_frem_model(
            crate::test_models::ONE_CPT_ORAL_2,
            &model,
            &info,
            Path::new("t.csv"),
            None,
        )
        .unwrap_err();
        assert_eq!(err, want);
    }

    /// #3533: a categorical resolves to its column by the name rule, so `race` over a
    /// column `RACE` is expanded into indicators (before, it found no levels and RACE
    /// was modelled as continuous). One that reads no column (`Race`) is refused
    /// rather than silently left unexpanded. Dies under: the categorical map restored
    /// to `c.clone()` (first assertion), or its not-found error turned back into a
    /// fallback to the name as written (second).
    #[test]
    fn a_categorical_resolves_by_the_name_rule_and_a_missing_one_is_refused() {
        let pop = make_test_population_with_race();
        let model = make_test_model();
        let covs = ["WT".to_string(), "RACE".to_string()];
        let (_, info) =
            transform_dataset_for_frem(&pop, &model, &covs, &["race".to_string()], None).unwrap();
        assert_eq!(info.covariate_names, ["WT", "RACE_2", "RACE_3"]);
        let err = transform_dataset_for_frem(&pop, &model, &covs, &["Race".to_string()], None)
            .unwrap_err();
        assert!(err.starts_with("FREM categorical covariate 'Race' not found in dataset"), "{err}");
    }

    /// #3533: with `WT` and `wt` both declared, `covariates = ["wt"]` selects `wt`.
    /// Dies under: the first case-insensitive `find` restored (selects `WT`).
    #[test]
    fn resolve_covariates_filter_selects_the_declaration_spelt_as_written() {
        let decls =
            vec![decl("WT", CovariateKind::Continuous), decl("wt", CovariateKind::Categorical)];
        let (covs, cats) =
            resolve_frem_covariates(&["wt".to_string()], None, Some(&decls)).unwrap();
        assert_eq!((covs, cats), (vec!["wt".to_string()], vec!["wt".to_string()]));
        // `WT` over `Wt` and `wT`, neither spelt as written: refused, not the first.
        let twins =
            vec![decl("Wt", CovariateKind::Continuous), decl("wT", CovariateKind::Continuous)];
        let err = resolve_frem_covariates(&["WT".to_string()], None, Some(&twins)).unwrap_err();
        assert!(err.starts_with("E_FREM_AMBIGUOUS_COLUMN: FREM covariate `WT`"), "{err}");
        assert!(err.contains("`Wt` and `wT`"), "{err}");
    }

    /// #3533: a categorical override resolves to the selected declaration's name.
    #[test]
    fn resolve_covariates_categorical_override_is_canonicalised() {
        let decls = vec![decl("WT", CovariateKind::Continuous)];
        let (_, cats) =
            resolve_frem_covariates(&[], Some(&["wt".to_string()]), Some(&decls)).unwrap();
        assert_eq!(cats, ["WT"]);
    }

    fn make_test_population_with_race() -> Population {
        let mut subjects = Vec::new();
        // 3 subjects with RACE: 1 (most common), 2, 3
        for (id, race) in &[("1", 1.0), ("2", 1.0), ("3", 2.0), ("4", 3.0)] {
            subjects.push(Subject {
                id: id.to_string(),
                doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
                obs_times: vec![1.0],
                obs_raw_times: vec![1.0],
                observations: vec![5.0],
                obs_cmts: vec![1],
                covariates: {
                    let mut m = HashMap::new();
                    m.insert("WT".to_string(), 70.0);
                    m.insert("RACE".to_string(), *race);
                    m
                },
                cens: vec![0],
                ..Default::default()
            });
        }
        Population {
            subjects,
            covariate_names: vec!["WT".to_string(), "RACE".to_string()],
            dv_column: "dv".to_string(),
            input_columns: Vec::new(),
            exclusions: None,
            warnings: Vec::new(),
        }
    }

    #[test]
    fn test_categorical_binarization_expands_race() {
        let pop = make_test_population_with_race();
        let model = make_test_model();
        let covs = vec!["WT".to_string(), "RACE".to_string()];
        let cats = vec!["RACE".to_string()];
        let (csv, info) = transform_dataset_for_frem(&pop, &model, &covs, &cats, None).unwrap();

        // RACE has 3 levels (1,2,3) → expanded to RACE_2, RACE_3.
        // Final covariates: WT, RACE_2, RACE_3 (3 total, not 2).
        assert_eq!(info.covariate_names, vec!["WT", "RACE_2", "RACE_3"]);
        assert_eq!(info.fremtype_map.len(), 3);
        assert_eq!(info.fremtype_map[0], ("WT".to_string(), 100));
        assert_eq!(info.fremtype_map[1], ("RACE_2".to_string(), 200));
        assert_eq!(info.fremtype_map[2], ("RACE_3".to_string(), 300));

        // Check RACE_2 mean: 1 out of 4 subjects has RACE=2 → mean=0.25
        assert!((info.covariate_means[1] - 0.25).abs() < 1e-10);
        // Check RACE_3 mean: 1 out of 4 has RACE=3 → mean=0.25
        assert!((info.covariate_means[2] - 0.25).abs() < 1e-10);

        // CSV should have RACE_2 and RACE_3 indicator columns.
        let header = csv.lines().next().unwrap();
        assert!(header.contains("RACE_2"));
        assert!(header.contains("RACE_3"));

        // Each subject should have 3 pseudo-obs (WT, RACE_2, RACE_3).
        let ft_col = header.split(',').position(|h| h == "FREMTYPE").unwrap();
        let dv_col = header.split(',').position(|h| h == "DV").unwrap();
        let lines: Vec<&str> = csv.lines().collect();

        // Subject 1 (RACE=1): RACE_2 pseudo-obs DV=0, RACE_3 pseudo-obs DV=0
        // Find subject 1's FREMTYPE=200 row (RACE_2)
        let subj1_race2 = lines.iter().find(|l| {
            let parts: Vec<&str> = l.split(',').collect();
            parts[0] == "1" && parts[ft_col] == "200"
        });
        assert!(subj1_race2.is_some());
        let parts: Vec<&str> = subj1_race2.unwrap().split(',').collect();
        assert_eq!(parts[dv_col], "0"); // RACE=1 → RACE_2 indicator = 0

        // Subject 3 (RACE=2): RACE_2 pseudo-obs DV=1
        let subj3_race2 = lines.iter().find(|l| {
            let parts: Vec<&str> = l.split(',').collect();
            parts[0] == "3" && parts[ft_col] == "200"
        });
        assert!(subj3_race2.is_some());
        let parts: Vec<&str> = subj3_race2.unwrap().split(',').collect();
        assert_eq!(parts[dv_col], "1"); // RACE=2 → RACE_2 indicator = 1
    }

    #[test]
    fn test_binary_categorical_not_expanded() {
        // NCI-like binary covariate (levels 0, 1) should NOT be expanded.
        let mut pop = make_test_population();
        for (i, subj) in pop.subjects.iter_mut().enumerate() {
            subj.covariates.insert("NCI".to_string(), if i == 0 { 0.0 } else { 1.0 });
        }
        pop.covariate_names.push("NCI".to_string());

        let model = make_test_model();
        let covs = vec!["WT".to_string(), "NCI".to_string()];
        let cats = vec!["NCI".to_string()];
        let (_, info) = transform_dataset_for_frem(&pop, &model, &covs, &cats, None).unwrap();

        // NCI has only 2 levels → kept as-is, not expanded.
        assert_eq!(info.covariate_names, vec!["WT", "NCI"]);
        assert_eq!(info.fremtype_map.len(), 2);
    }

    #[test]
    fn test_missing_covariate_values_excluded() {
        // Subject 1: WT=70, AGE=30, HT=170
        // Subject 2: WT=80, AGE=40, HT=-99 (missing)
        let mut pop = make_test_population();
        for subj in pop.subjects.iter_mut() {
            if subj.id == "1" {
                subj.covariates.insert("HT".to_string(), 170.0);
            } else {
                subj.covariates.insert("HT".to_string(), -99.0);
            }
        }
        pop.covariate_names.push("HT".to_string());

        let model = make_test_model();
        let covs = vec!["WT".to_string(), "HT".to_string(), "AGE".to_string()];
        let (csv, info) = transform_dataset_for_frem(&pop, &model, &covs, &[], None).unwrap();

        // HT mean should be computed from subject 1 only (170.0), not (170 + (-99)) / 2.
        let ht_idx = info.covariate_names.iter().position(|n| n == "HT").unwrap();
        assert!(
            (info.covariate_means[ht_idx] - 170.0).abs() < 1e-10,
            "HT mean = {} (expected 170.0)",
            info.covariate_means[ht_idx]
        );

        // Subject 2 should NOT have a FREMTYPE=200 (HT) pseudo-obs row.
        let lines: Vec<&str> = csv.lines().collect();
        let header = lines[0];
        let ft_col = header.split(',').position(|h| h == "FREMTYPE").unwrap();
        let id_col = header.split(',').position(|h| h == "ID").unwrap();

        let subj2_ht = lines.iter().find(|l| {
            let parts: Vec<&str> = l.split(',').collect();
            parts[id_col] == "2" && parts[ft_col] == "200"
        });
        assert!(subj2_ht.is_none(), "Subject 2 should not have HT pseudo-obs (HT is missing)");

        // Subject 1 should have the HT pseudo-obs row.
        let subj1_ht = lines.iter().find(|l| {
            let parts: Vec<&str> = l.split(',').collect();
            parts[id_col] == "1" && parts[ft_col] == "200"
        });
        assert!(subj1_ht.is_some(), "Subject 1 should have HT pseudo-obs");
    }

    #[test]
    fn test_missing_categorical_excluded() {
        // RACE: subject 1=1, subject 2=-99 (missing), subject 3=2
        // (Need 3 subjects for a polychotomous test.)
        let mut pop = make_test_population();
        // Add a third subject.
        pop.subjects.push(Subject {
            id: "3".to_string(),
            observations: vec![3.0],
            obs_times: vec![1.0],
            obs_raw_times: vec![1.0],
            obs_cmts: vec![1],
            doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
            covariates: {
                let mut m = HashMap::new();
                m.insert("WT".to_string(), 90.0);
                m.insert("AGE".to_string(), 50.0);
                m.insert("RACE".to_string(), 2.0);
                m
            },
            cens: vec![0],
            ..Default::default()
        });
        // Subject 1: RACE=1, Subject 2: RACE=-99
        pop.subjects[0].covariates.insert("RACE".to_string(), 1.0);
        pop.subjects[1].covariates.insert("RACE".to_string(), -99.0);
        pop.covariate_names.push("RACE".to_string());

        let model = make_test_model();
        let covs = vec!["WT".to_string(), "RACE".to_string()];
        let cats = vec!["RACE".to_string()];
        let (csv, info) = transform_dataset_for_frem(&pop, &model, &covs, &cats, None).unwrap();

        // RACE has 3 subjects but only 2 valid (1 and 2) → K=2 levels → binary, not expanded.
        // So "RACE" stays as-is in covariate_names.
        assert!(
            info.covariate_names.contains(&"RACE".to_string()),
            "Binary RACE should not be expanded: {:?}",
            info.covariate_names
        );

        // Subject 2 (RACE=-99) should not have a RACE pseudo-obs row.
        let lines: Vec<&str> = csv.lines().collect();
        let header = lines[0];
        let ft_col = header.split(',').position(|h| h == "FREMTYPE").unwrap();
        let id_col = header.split(',').position(|h| h == "ID").unwrap();

        // RACE is the 2nd covariate → FREMTYPE=200
        let subj2_race = lines.iter().find(|l| {
            let parts: Vec<&str> = l.split(',').collect();
            parts[id_col] == "2" && parts[ft_col] == "200"
        });
        assert!(subj2_race.is_none(), "Subject 2 should not have RACE pseudo-obs (missing)");
    }

    #[test]
    fn resolve_covariates_requires_block() {
        // Missing vs empty [covariates] block → distinct, accurate messages.
        let missing = resolve_frem_covariates(&[], None, None).unwrap_err();
        assert!(missing.contains("no [covariates] block"), "got: {missing}");
        let empty = resolve_frem_covariates(&[], None, Some(&[])).unwrap_err();
        assert!(empty.contains("is empty"), "got: {empty}");
        // A filter doesn't change the requirement.
        assert!(resolve_frem_covariates(&["WT".to_string()], None, None).is_err());
    }

    /// #1199: FREM prep on a model with a non-Gaussian endpoint is refused by name.
    /// The transformed dataset is written from the Gaussian rows only, so a routed
    /// joint population would lose its event rows silently; the model-blind read
    /// `prepare_frem` used before kept them by accident and mis-stated the
    /// covariate statistics. Both entry points, so neither path stays silent.
    #[cfg(feature = "survival")]
    #[test]
    fn a_non_gaussian_endpoint_is_rejected_by_name() {
        let src = std::fs::read_to_string("examples/pktte_joint.ferx").unwrap();
        let m = crate::parser::model_parser::parse_full_model(&src).unwrap().model;
        let (pop, _) = crate::api::read_population_for(
            &m,
            &None,
            "data/pktte_joint.csv",
            None,
            None,
            None,
            &[],
        )
        .unwrap();
        let err = transform_dataset_for_frem(&pop, &m, &["WT".to_string()], &[], None)
            .expect_err("joint model must be refused");
        assert!(err.contains("E_FREM_NON_GAUSSIAN_ENDPOINT") && err.contains("CMT [3]"), "{err}");

        let err = prepare_frem(
            Path::new("examples/pktte_joint.ferx"),
            Path::new("data/pktte_joint.csv"),
            &["WT".to_string()],
            None,
            None,
            None,
            None,
            None,
        )
        .expect_err("prepare_frem must refuse the joint model too");
        assert!(err.contains("E_FREM_NON_GAUSSIAN_ENDPOINT"), "{err}");

        // The binary arm of `has_non_gaussian()` trips the same guard.
        let src = std::fs::read_to_string("examples/binary_logistic.ferx").unwrap();
        let m = crate::parser::model_parser::parse_full_model(&src).unwrap().model;
        let (pop, _) = crate::api::read_population_for(
            &m,
            &None,
            "data/binary_logistic.csv",
            None,
            None,
            None,
            &[],
        )
        .unwrap();
        let err = transform_dataset_for_frem(&pop, &m, &["X".to_string()], &[], None)
            .expect_err("binary model must be refused");
        assert!(err.contains("E_FREM_NON_GAUSSIAN_ENDPOINT") && err.contains("CMT [3]"), "{err}");
    }
}
