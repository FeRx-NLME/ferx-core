use crate::cold_sort::ColdSort;
use crate::types::*;

pub use crate::types::estimates_json::{compact_theta_blocks, THETA_BLOCK_COMPACT_MIN};
pub use crate::types::estimates_json::{
    cv_pct, kappa_weight_facts, param_corr_fallback, rse_pct, sd_from_var, se_held, yaml_quote,
};
use crate::types::estimates_json::{override_rows, param_rows, theta_row, ParamRow, SeState};

pub use crate::types::estimates_json::se_cell;

fn fixed_label(name: &str) -> String {
    format!("{} [FIX]", name)
}

/// `"  (median of CL)"` for a θ that is a parameter's typical value (#2669), else `""`.
fn theta_role_suffix(result: &FitResult, name: &str) -> String {
    result
        .typical_values
        .iter()
        .find(|v| v.theta == name)
        .map_or(String::new(), |v| format!("  ({} of {})", v.statistic.label(), v.parameter))
}

/// θ `i`'s label, SE and %RSE cells in the console θ tables (`print_results` and
/// `format_summary` both), from its row (#3241): `---` for a FIX θ, `N/A` for a held θ
/// (#2112) and for a missing or non-finite SE (#2225), `---` for the %RSE of an estimate
/// at zero, where it is undefined. One function, so the two tables cannot drift.
fn theta_row_cells(result: &FitResult, i: usize, name: &str) -> (String, String, String) {
    let row = theta_row(result, i);
    match row.se {
        SeState::Fixed => (fixed_label(name), "---".to_string(), "---".to_string()),
        SeState::Free(s) => (
            name.to_string(),
            format!("{:.6}", s),
            row.rse().map_or("---".to_string(), |r| format!("{:.1}", r)),
        ),
        SeState::Held(_) | SeState::Absent => {
            (name.to_string(), "N/A".to_string(), "N/A".to_string())
        }
    }
}

/// Above this a console CV% switches from `{:.1}` to scientific notation (#1883):
/// `{:.1}` printed a 36-digit CV% for a variance near 156.
const CV_PCT_FIXED_MAX: f64 = 1e6;

/// A CV% for a console row: `{:.1}` below [`CV_PCT_FIXED_MAX`], three significant
/// figures in scientific notation (`7.64e35`) above, `inf` past overflow. The `e`
/// spelling parses back in R and Python (ferx-r's tests rely on it).
fn console_cv_pct(cv: f64) -> String {
    if cv.is_finite() && cv >= CV_PCT_FIXED_MAX {
        format!("{:.2e}", cv)
    } else {
        format!("{:.1}", cv)
    }
}

/// The IS proposal's degrees of freedom as a YAML scalar: `{:.4}` when finite,
/// else `.inf`, for the same reason as [`yaml_cv_pct`] — `imp_proposal_df =
/// normal` is ν = ∞ on an otherwise healthy result (#2651).
fn yaml_proposal_df(nu: f64) -> String {
    if nu.is_finite() {
        format!("{:.4}", nu)
    } else {
        ".inf".to_string()
    }
}

/// A float as a YAML scalar at `{:.6}`, or YAML's own `.nan` / `.inf` / `-.inf` when it is not
/// finite: Rust's `NaN` / `inf` would be read back as strings (#2973, the class of #3006).
fn yaml_f64_6(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else if v.is_nan() {
        ".nan".to_string()
    } else if v > 0.0 {
        ".inf".to_string()
    } else {
        "-.inf".to_string()
    }
}

/// Largest absolute component of [`FitResult::final_gradient`], or `None` without
/// one (#1934). A non-finite component makes the result `NaN` (a plain
/// `f64::max` fold would drop it).
fn final_gradient_max_abs(result: &FitResult) -> Option<f64> {
    let g = result.final_gradient.as_ref()?;
    Some(g.iter().fold(0.0_f64, |m, x| {
        if !x.is_finite() || m.is_nan() {
            f64::NAN
        } else {
            m.max(x.abs())
        }
    }))
}

/// The `Final gradient:` line under `Converged:` (#1934), or `None`: |g|∞ in the
/// packed optimizer coordinates, labelled with its source. Exposes a false stop
/// (#1934: |g|∞ 1.14 against ~1e-3 at the optimum).
fn final_gradient_line(result: &FitResult) -> Option<String> {
    let norm = final_gradient_max_abs(result)?;
    let source = result.final_gradient_source.as_deref().unwrap_or("unknown");
    Some(format!("Final gradient: |g|∞ = {norm:.3e} (packed coordinates, source: {source})"))
}

/// The `Status:` line (#2799): [`FitResult::status`]'s label, then its reason labels in
/// parentheses when there are any. Printed by `print_results` and `format_summary` after the
/// `Final gradient:` line, which #1934 pins directly under `Converged:`.
pub fn status_line(result: &FitResult) -> String {
    let status = result.status();
    let reasons: Vec<String> = status.reasons().iter().map(|r| r.label()).collect();
    if reasons.is_empty() {
        format!("Status:     {}", status.label())
    } else {
        format!("Status:     {} ({})", status.label(), reasons.join(", "))
    }
}

/// The console note for a random-effect variance on its scale (#1643): CV% for
/// log-normal, SD for additive and logit, nothing for custom; `None` type
/// (unknown, e.g. a pre-#1643 `.fitrx`) keeps the log-normal CV%. `weighted`
/// marks a sample-size-weighted kappa (#1031), labelled as the weight-1 arm
/// (#1666); see [`spread_note`].
fn variance_note(t: Option<EtaParamType>, var: f64, weighted: bool) -> Option<String> {
    let at_weight = if weighted { " at weight 1" } else { "" };
    spread_note(t, var, at_weight)
}

/// The spread of a random effect with variance `var` at the arm described, on the
/// scale of type `t`, qualified by `at`: `CV% = cv_pct(var){at}` (log-normal /
/// unknown), `SD = √var{at}` (additive, `, logit scale` for logit), nothing for
/// custom. Shared by a kappa's row and its weight line (#1697). Takes the variance:
/// the typical arm's CV% is `cv_pct(var / n)`, not `100 · √var / √n` (#1858).
fn spread_note(t: Option<EtaParamType>, var: f64, at: &str) -> Option<String> {
    match t {
        None | Some(EtaParamType::LogNormal) => {
            Some(format!("CV% = {}{}", console_cv_pct(cv_pct(var)), at))
        }
        Some(EtaParamType::Additive) => Some(format!("SD = {:.4}{}", sd_from_var(var), at)),
        Some(EtaParamType::Logit | EtaParamType::LogitProbability) => {
            Some(format!("SD = {:.4}{}, logit scale", sd_from_var(var), at))
        }
        Some(EtaParamType::Custom) => None,
    }
}

/// The YAML line for a random-effect variance on its scale (#1643), rendered from
/// [`crate::types::estimates_json::spread_field`]: `cv_pct` (log-normal / unknown), `sd` (additive,
/// logit), nothing for custom. For a weighted kappa it is the weight-1 figure
/// (#1666); see [`typical_cv_yaml_line`] for the typical arm (#1858).
#[cfg(test)]
fn variance_yaml_line(t: Option<EtaParamType>, var: f64) -> Option<String> {
    crate::types::estimates_json::spread_field(t, var)
        .map(|(k, v)| format!("    {k}: {}", v.yaml(false)))
}

/// A weighted kappa's `cv_pct_at_typical_weight` YAML line (`cv_pct(var / n)`) for
/// log-normal and unknown types, else `None`. Rendered from
/// [`crate::types::estimates_json::typical_cv_field`].
#[cfg(test)]
fn typical_cv_yaml_line(t: Option<EtaParamType>, var_at: f64) -> Option<String> {
    crate::types::estimates_json::typical_cv_field(t, var_at)
        .map(|(k, v)| format!("    {k}: {}", v.yaml(false)))
}

/// What a non-Gaussian ETA follows (#1716), from `FitResult::eta_param_info`: the
/// `distribution` of the first entry for the ETA called `name` that has one, `None` for a
/// Gaussian ETA.
pub fn eta_distribution<'a>(
    result: &'a FitResult, name: &str,
) -> Option<&'a crate::types::EtaDistribution> {
    result
        .eta_param_info
        .iter()
        .filter(|i| i.eta_name == name)
        .find_map(|i| i.distribution.as_ref())
}

/// [`eta_distribution`] with a θ-valued truncation bound at the fit's estimate (#2669),
/// owned: what every reported effect, percentile and note reads.
pub(crate) fn resolved_eta_distribution(
    result: &FitResult, name: &str,
) -> Option<crate::types::EtaDistribution> {
    eta_distribution(result, name).map(|d| resolve_at_fit(result, d))
}

/// `d` resolved at the fit's θ ([`crate::stats::eta_density::resolve_distribution`]).
fn resolve_at_fit(
    result: &FitResult, d: &crate::types::EtaDistribution,
) -> crate::types::EtaDistribution {
    crate::stats::eta_density::resolve_distribution(d, |n| {
        let k = result.theta_names.iter().position(|t| t == n)?;
        result.theta.get(k).copied()
    })
}

/// What IOV kappa `k` follows (#1716): `FitResult::kappa_distributions`, `None` for a
/// Gaussian κ (or a result from before the field).
pub fn kappa_distribution(result: &FitResult, k: usize) -> Option<&crate::types::EtaDistribution> {
    result.kappa_distributions.get(k).and_then(Option::as_ref)
}

/// The fitted values of a distribution's shape θs, read from `theta` by name; `None`
/// when a name is not in the fit.
pub(crate) fn distribution_shapes(
    result: &FitResult, d: &crate::types::EtaDistribution,
) -> Option<Vec<f64>> {
    d.shape_thetas
        .iter()
        .map(|n| {
            let k = result.theta_names.iter().position(|t| t == n)?;
            result.theta.get(k).copied()
        })
        .collect()
}

/// The 5th, 50th and 95th percentiles of BSV ETA `i`'s random effect at the fit's
/// estimates (#1716), or `None` for a Gaussian ETA (whose CV%/SD the labels give) or a
/// distribution whose parameters admit none. A density's percentiles are of the effect
/// the model reads (`m(z)`: a Gamma clearance's multiplier, not its latent); a
/// transform's are of `h(η)`. The shapes are read from `theta` by name.
pub fn eta_effect_quantiles(result: &FitResult, i: usize) -> Option<[f64; 3]> {
    eta_effect_quantiles_at(result, i, &result.theta, result.omega[(i, i)])
}

/// [`eta_effect_quantiles`] at `theta` and ETA `i`'s variance `omega_ii` instead of the
/// fit's estimates (a parameter draw), with the fit's names and distributions.
pub fn eta_effect_quantiles_at(
    result: &FitResult, i: usize, theta: &[f64], omega_ii: f64,
) -> Option<[f64; 3]> {
    let by_name = |n: &str| {
        let k = result.theta_names.iter().position(|t| t == n)?;
        theta.get(k).copied()
    };
    let d = crate::stats::eta_density::resolve_distribution(
        eta_distribution(result, eta_name(result, i))?,
        by_name,
    );
    let shapes: Option<Vec<f64>> = d.shape_thetas.iter().map(|n| by_name(n)).collect();
    crate::stats::eta_density::effect_quantiles(&d, omega_ii, &shapes?)
}

/// The EBEs as reported (#1721 review, #2669): `m(ẑ)`, the effect the model reads, for a
/// `density` ETA, and the EBE itself for a Gaussian or transform one. `SubjectResult::eta`
/// holds the latent `ẑ`, the coordinates the estimators work in (the `.fitrx` file keeps
/// it, so a reload continues exactly); every output, and `ferx_core::api::SuppliedEtas`,
/// is on this scale. A θ-valued truncation bound is read at the fit's estimate. One row
/// per subject, one column per BSV ETA.
pub fn eta_effects(result: &FitResult) -> Vec<Vec<f64>> {
    let dists: Vec<Option<crate::types::EtaDistribution>> = (0..result.omega.nrows())
        .map(|i| resolved_eta_distribution(result, eta_name(result, i)))
        .collect();
    result
        .subjects
        .iter()
        .map(|s| {
            s.eta
                .iter()
                .enumerate()
                .map(|(i, &z)| match dists.get(i).and_then(Option::as_ref) {
                    Some(d) => crate::stats::eta_density::effect_of_latent(d, z),
                    None => z,
                })
                .collect()
        })
        .collect()
}

/// The note for one non-Gaussian random effect of variance or scale `omega`: its
/// distribution, its exact mean with the CV% (a nonzero mean) or SD (a zero mean) where
/// both moments exist in closed form, and the 5/50/95% percentiles of its effect.
fn distribution_note_for(
    result: &FitResult, d: &crate::types::EtaDistribution, omega: f64,
) -> String {
    let mut note = format!("{} {}", d.form, d.kind);
    if !d.shape_thetas.is_empty() {
        note.push_str(&format!("({})", d.shape_thetas.join(", ")));
    }
    // Where ω is not the effect's variance, say what it is (#2669 review): a user switching
    // `logistic` → `t` keeps the number, and it changes meaning.
    match d.kind.as_str() {
        "t" | "cauchy" if d.form == "density" => note.push_str(", ω = scale²"),
        "levy" if d.form == "density" => note.push_str(", ω = scale"),
        _ => {}
    }
    if let Some((lo, hi)) = d.truncation {
        let side = |b: Option<f64>, inf: &str| b.map_or(inf.to_string(), |v| format!("{v}"));
        note.push_str(&format!(" truncated to [{}, {}]", side(lo, "-inf"), side(hi, "inf")));
    }
    let shapes = distribution_shapes(result, d);
    // The mean pins the scale: `density lognormal_mean` has mean 1, where `TV·exp(η)` (and
    // `density lognormal`) has median 1 (#1721 review, finding 5).
    if let Some((m, v)) =
        shapes.as_deref().and_then(|s| crate::stats::eta_density::effect_moments_of(d, omega, s))
    {
        if m.abs() > 1e-12 {
            note.push_str(&format!(
                " (mean {}, CV% = {})",
                fmt_mean(m),
                console_cv_pct(100.0 * v.sqrt() / m.abs())
            ));
        } else {
            note.push_str(&format!(" (mean 0, SD = {:.4})", v.sqrt()));
        }
    }
    if let Some([a, b, c]) =
        shapes.as_deref().and_then(|s| crate::stats::eta_density::effect_quantiles(d, omega, s))
    {
        // A bisected median of a symmetric kind lands a hair below 0: print `0.0000`.
        let z = |v: f64| if v.abs() < 5e-5 { 0.0 } else { v };
        let (a, b, c) = (z(a), z(b), z(c));
        note.push_str(&format!(": 5/50/95% = {a:.4} / {b:.4} / {c:.4}"));
    }
    note
}

/// A mean of exactly 1 prints as `1`; another (a beta's μ) to four decimals.
fn fmt_mean(m: f64) -> String {
    if m == 1.0 {
        "1".to_string()
    } else {
        format!("{m:.4}")
    }
}

/// The console note for BSV ETA `i` when it is non-Gaussian (#1716): its distribution,
/// its exact mean with CV% or SD where those exist, and the percentiles of its effect,
/// e.g. `density gamma (mean 1, CV% = 17.3): 5/50/95% = 0.7328 / 0.9900 / 1.3013`.
/// `None` for a Gaussian ETA. [`OmegaRowsInput::from_result`] prints it in place of the
/// CV%/SD; ferx-r passes it back through [`OmegaRowsInput`].
pub fn eta_distribution_note(result: &FitResult, i: usize) -> Option<String> {
    let d = resolved_eta_distribution(result, eta_name(result, i))?;
    let mut note = distribution_note_for(result, &d, result.omega[(i, i)]);
    if let Some(Some(ci)) = result.eta_effect_quantile_ci.get(i) {
        let z = |v: f64| if v.abs() < 5e-5 { 0.0 } else { v };
        let iv: Vec<String> =
            ci.iter().map(|[a, b]| format!("[{:.4}, {:.4}]", z(*a), z(*b))).collect();
        note.push_str(&format!("; 95% CI {}", iv.join(" / ")));
    }
    Some(note)
}

/// [`eta_distribution_note`] for IOV kappa `k`, at its `omega_iov` variance.
pub fn kappa_distribution_note(result: &FitResult, k: usize) -> Option<String> {
    let d = resolve_at_fit(result, kappa_distribution(result, k)?);
    let w = result.omega_iov.as_ref()?.get((k, k)).copied()?;
    Some(distribution_note_for(result, &d, w))
}

/// The type of the ETA called `name`, looked up **by name** in `eta_param_info`
/// (statement order, one entry per use): all agree → that type; disagreement →
/// `Custom`; none → `None`.
pub fn eta_type(info: &[EtaParamInfo], name: &str) -> Option<EtaParamType> {
    let mut types = info.iter().filter(|i| i.eta_name == name).map(|i| i.param_type);
    let first = types.next()?;
    Some(if types.all(|t| t == first) { first } else { EtaParamType::Custom })
}

/// `"  (note)"` for a row, or `""` when there is nothing to say or the
/// covariance step failed (`show_cv == false`).
fn note_suffix(note: Option<String>, show_cv: bool) -> String {
    match note {
        Some(n) if show_cv => format!("  ({})", n),
        _ => String::new(),
    }
}

/// Whether the console shows a CV%/SD parenthetical: not when the covariance
/// step failed or fell back to SIR (the SEs are then meaningless).
fn status_shows_cv(status: &CovarianceStatus) -> bool {
    !matches!(status, CovarianceStatus::Failed | CovarianceStatus::SirFallback)
}

/// The typical-value θ an ETA is added to directly (`THETA + ETA`,
/// `inv_logit(THETA + ETA)`), read by [`OmegaRowsOptions::typical_value_spread`].
#[derive(Debug, Clone, PartialEq)]
pub struct EtaLinkedTheta {
    /// The θ's name, as printed in the `at NAME = …` clause.
    pub name: String,
    /// The θ's estimate as the fit reports it (`FitResult::theta`), untransformed.
    pub value: f64,
    /// The θ's transform (`FitResult::theta_transform`); `None` when unknown.
    /// Decides whether a logit ETA's θ is already a probability.
    pub transform: Option<ThetaTransform>,
}

/// The facts an `--- OMEGA Estimates ---` row reads, borrowed from a [`FitResult`]
/// ([`OmegaRowsInput::from_result`]) or a wrapper's copy (ferx-r, #1859); both print
/// through [`format_omega_rows_from`]. The OMEGA twin of [`KappaRowsInput`].
///
/// Slices are indexed by ETA; a short slice reads as the defaults (named `ETA`, not
/// fixed, no SE, unknown type, no linked θ).
#[derive(Debug, Clone)]
pub struct OmegaRowsInput<'a> {
    /// The between-subject covariance matrix; one row per ETA, its diagonal
    /// printed.
    pub omega: &'a nalgebra::DMatrix<f64>,
    /// ETA names; a missing name prints as `ETA`.
    pub eta_names: &'a [String],
    /// Per-ETA FIX flag: a fixed ETA is labelled `[FIX]` with `SE = ---`.
    pub omega_fixed: &'a [bool],
    /// The SEs as in `FitResult::se_omega` (per ETA, or packed lower triangle for a
    /// block Ω), read through [`crate::types::omega_se_at`]; missing prints `N/A`.
    pub se_omega: Option<&'a [f64]>,
    /// Per-ETA scale, resolved **by name** from `FitResult::eta_param_info`:
    /// `Custom` on disagreement, `None` when unknown (prints the log-normal CV%).
    pub eta_param_types: Vec<Option<EtaParamType>>,
    /// Per-ETA SD-init flag (`FitResult::omega_init_as_sd`), for
    /// [`OmegaRowsOptions::init_as_sd`].
    pub omega_init_as_sd: &'a [bool],
    /// Per-ETA linked θ, resolved by name like `eta_param_types`: the one θ
    /// every use of the ETA links to, `None` when they disagree or none does.
    /// For [`OmegaRowsOptions::typical_value_spread`].
    pub eta_linked_thetas: Vec<Option<EtaLinkedTheta>>,
    /// The covariance step's status: a failed or SIR-fallback step suppresses
    /// every CV%/SD (#1698).
    pub covariance_status: CovarianceStatus,
    /// Per-ETA note for a non-Gaussian ETA (#1716): its distribution and the percentiles
    /// of its effect, printed in place of the CV%/SD a Gaussian label gives.
    pub eta_distribution_notes: Vec<Option<String>>,
}

impl<'a> OmegaRowsInput<'a> {
    /// The input view of `r`, its ETA types and linked θs resolved by name from
    /// `eta_param_info`. A fixed-effects-only fit (`n_eta = 0`) gives a view
    /// that prints no rows.
    pub fn from_result(r: &'a FitResult) -> Self {
        let n_eta = r.omega.nrows();
        Self {
            omega: &r.omega,
            eta_names: &r.eta_names,
            omega_fixed: &r.omega_fixed,
            se_omega: r.se_omega.as_deref(),
            eta_param_types: (0..n_eta)
                .map(|i| eta_type(&r.eta_param_info, eta_name(r, i)))
                .collect(),
            omega_init_as_sd: &r.omega_init_as_sd,
            eta_linked_thetas: (0..n_eta).map(|i| eta_linked_theta(r, eta_name(r, i))).collect(),
            covariance_status: r.covariance_status.clone(),
            eta_distribution_notes: (0..n_eta).map(|i| eta_distribution_note(r, i)).collect(),
        }
    }
}

/// The θ the ETA called `name` is linked to, by [`eta_type`]'s by-name rule;
/// `None` on disagreement, no link, or a name not in `theta_names`.
fn eta_linked_theta(result: &FitResult, name: &str) -> Option<EtaLinkedTheta> {
    let mut links = result
        .eta_param_info
        .iter()
        .filter(|i| i.eta_name == name)
        .map(|i| i.linked_theta.as_deref());
    let first = links.next()??;
    if !links.all(|l| l == Some(first)) {
        return None;
    }
    let k = result.theta_names.iter().position(|t| t == first)?;
    Some(EtaLinkedTheta {
        name: first.to_string(),
        value: *result.theta.get(k)?,
        transform: result.theta_transform.get(k).copied(),
    })
}

/// How [`format_omega_rows_from`] renders its rows. `Default` is what the CLI and
/// [`format_summary`] print; build with `..Default::default()`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OmegaRowsOptions {
    /// A scale tag after the label, in a 12-wide column: `[log-normal]`,
    /// `[additive]`, `[logit]` (both logit types) or `[custom]`; blank for an
    /// unknown type.
    pub type_tag: bool,
    /// Extend the note with the ETA's spread at its linked θ: additive
    /// `+/-1 SD = [θ − SD, θ + SD] at NAME = θ` (#3250), logit
    /// `+/-1 SD = [lo, hi]` on the probability scale. Absent whenever the note is.
    pub typical_value_spread: bool,
    /// `  [initial specified as SD]` after the SE of an ETA whose initial value
    /// was written `omega NAME ~ X (sd)`.
    pub init_as_sd: bool,
}

/// The `--- OMEGA Estimates ---` diagonal rows of [`print_results`].
fn format_omega_rows(result: &FitResult) -> String {
    format_omega_rows_held(
        &OmegaRowsInput::from_result(result),
        OmegaRowsOptions::default(),
        &|i| se_held(result, ParameterKind::Omega, i).is_some(),
    )
}

/// The row tag [`OmegaRowsOptions::type_tag`] prints for type `t`.
fn eta_type_tag(t: Option<EtaParamType>) -> &'static str {
    match t {
        Some(EtaParamType::LogNormal) => "[log-normal]",
        Some(EtaParamType::Additive) => "[additive]",
        Some(EtaParamType::Logit | EtaParamType::LogitProbability) => "[logit]",
        Some(EtaParamType::Custom) => "[custom]",
        None => "",
    }
}

/// The clause [`OmegaRowsOptions::typical_value_spread`] appends, or `None`:
/// additive `, +/-1 SD = [θ − SD, θ + SD] at NAME = θ`, logit
/// `, +/-1 SD = [lo, hi]` around `logit(θ)` when θ is a probability, skipped when
/// not finite.
///
/// The additive spread is a range, not `CV% = SD/θ·100`: that CV% grows without
/// limit as θ nears 0 (a θ at a 0 lower bound, a location θ such as an intercept)
/// and changes sign with θ, where the range stays finite and exact for every θ
/// (#3236, #3250).
fn typical_value_clause(
    t: Option<EtaParamType>, var: f64, theta: &EtaLinkedTheta,
) -> Option<String> {
    use crate::sens::num::PkNum;
    let sd = sd_from_var(var);
    match t {
        Some(EtaParamType::Additive) => theta.value.is_finite().then(|| {
            format!(
                ", +/-1 SD = [{:.4}, {:.4}] at {} = {:.4}",
                theta.value - sd,
                theta.value + sd,
                theta.name,
                theta.value
            )
        }),
        Some(EtaParamType::Logit | EtaParamType::LogitProbability) => {
            let on_probability_scale = match theta.transform {
                Some(tf) => tf == ThetaTransform::LogitProbability,
                None => t == Some(EtaParamType::LogitProbability),
            };
            let centre = if on_probability_scale { PkNum::logit(theta.value) } else { theta.value };
            centre.is_finite().then(|| {
                format!(
                    ", +/-1 SD = [{:.3}, {:.3}]",
                    PkNum::inv_logit(centre - sd),
                    PkNum::inv_logit(centre + sd)
                )
            })
        }
        _ => None,
    }
}

/// The OMEGA rows of the CLI and [`format_summary`]: one
/// `name = variance  (note)  SE = …` line per ETA. The note is the exact CV%
/// (#1858) or the SD on the ETA's scale (#1643); absent for custom ETAs and when
/// covariance failed or fell back to SIR. Fixed: `name [FIX] = …  SE = ---`.
/// Off-diagonal correlations are not included.
pub fn format_omega_rows_from(input: &OmegaRowsInput, opts: OmegaRowsOptions) -> String {
    format_omega_rows_held(input, opts, &|_| false)
}

/// [`format_omega_rows_from`] with `held(i)` marking the ETAs whose SE is not available
/// (#2797, [`se_held`]): their SE cell prints `N/A`.
fn format_omega_rows_held(
    input: &OmegaRowsInput, opts: OmegaRowsOptions, held: &dyn Fn(usize) -> bool,
) -> String {
    use std::fmt::Write;
    // Destructured so a flag added later fails to compile here until honoured.
    let OmegaRowsOptions { type_tag, typical_value_spread, init_as_sd } = opts;
    let n_eta = input.omega.nrows();
    let show_cv = status_shows_cv(&input.covariance_status);
    let mut out = String::new();
    for i in 0..n_eta {
        let var = input.omega[(i, i)];
        let name = input.eta_names.get(i).map_or("ETA", |s| s.as_str());
        let is_fixed = input.omega_fixed.get(i).copied().unwrap_or(false);
        let label = if is_fixed { fixed_label(name) } else { name.to_string() };
        let se_str = if is_fixed {
            "---".to_string()
        } else {
            se_cell(
                input
                    .se_omega
                    .and_then(|se| crate::types::omega_se_at_in(se, n_eta, i, i))
                    .filter(|_| !held(i)),
            )
        };
        let eta_type = input.eta_param_types.get(i).copied().flatten();
        // A non-Gaussian ETA's note (its distribution, mean, CV% and percentiles) is long,
        // so it goes on its own line under the row (#2669 review); the row keeps no CV%,
        // since ω is on none of the Gaussian scales.
        let dist_note = input.eta_distribution_notes.get(i).cloned().flatten();
        let mut note = if dist_note.is_some() { None } else { variance_note(eta_type, var, false) };
        if typical_value_spread {
            let clause = input
                .eta_linked_thetas
                .get(i)
                .and_then(Option::as_ref)
                .and_then(|theta| typical_value_clause(eta_type, var, theta));
            if let (Some(n), Some(c)) = (note.as_mut(), clause) {
                n.push_str(&c);
            }
        }
        let note = note_suffix(note, show_cv);
        let tag = if type_tag { format!(" {:<12}", eta_type_tag(eta_type)) } else { String::new() };
        let sd_init = if init_as_sd && input.omega_init_as_sd.get(i).copied().unwrap_or(false) {
            "  [initial specified as SD]"
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "  {:<20}{} = {:.6}{}  SE = {}{}",
            label, tag, var, note, se_str, sd_init
        );
        if let Some(d) = dist_note.filter(|_| show_cv) {
            let _ = writeln!(out, "  {:<20}   {d}", "");
        }
    }
    out
}

/// The CV% of the residual-error component of `row`, or `None` when it is in `DV`
/// units (an additive σ on the natural scale, a `log_combined` ADD) or scaled per
/// observation (`magnitude`: its SD is σ·m_i, so σ alone gives the CV only where
/// m_i = 1, #3251): the exact log-normal [`cv_pct`]`(σ²)` for an SD on the log scale
/// under log-transform-both-sides (`log_scale`), `σ·100` for a natural-scale
/// proportional σ (exact: `SD(Y)/F = σ`). The one rule for every σ CV%: console,
/// mixture overrides, YAML, and a wrapper's rows through [`format_sigma_row`] (#3236).
pub(crate) fn sigma_cv_pct(row: &SigmaRow) -> Option<f64> {
    if row.magnitude {
        return None;
    }
    if row.log_scale {
        return Some(cv_pct(row.value * row.value));
    }
    (row.sigma_type == Some(SigmaType::Proportional)).then_some(row.value * 100.0)
}

/// Entry `i` of a per-sigma flag of a [`FitResult`]; `false` when unrecorded.
fn sigma_flag_at(flags: &[bool], i: usize) -> bool {
    flags.get(i).copied().unwrap_or(false)
}

/// One `--- SIGMA ---` row as [`format_sigma_row`] prints it: a base σ, or a
/// `[mixture]` per-class σ override, read on its base's scale. The console builds it
/// from a [`FitResult`]; a wrapper (ferx-r) builds it from its copy of the fit, so
/// both print the row, and its CV%, the engine computes (#3236).
#[derive(Debug, Clone, PartialEq)]
pub struct SigmaRow<'a> {
    /// The label; ` [FIX]` is appended when `fixed`.
    pub name: &'a str,
    /// σ, on the SD scale (`FitResult::sigma`).
    pub value: f64,
    /// `FitResult::sigma_types`; `None` when unknown (no CV%, no type tag).
    pub sigma_type: Option<SigmaType>,
    /// `FitResult::sigma_log_scale`: an SD on the log scale under
    /// log-transform-both-sides, whose CV% is `√(exp(σ²) − 1)·100`.
    pub log_scale: bool,
    /// `FitResult::sigma_magnitude`: scaled per observation by a `weight =`, a
    /// magnitude expression or a `power(...)` exponent, so no CV% (#3251).
    pub magnitude: bool,
    /// Fixed by the model: the label gets ` [FIX]`, the SE prints `---`.
    pub fixed: bool,
    /// The SE; `None` (none computed, or held at a bound) prints `N/A`.
    pub se: Option<f64>,
    /// `FitResult::sigma_init_as_sd`, for [`SigmaRowsOptions::init_as_sd`].
    pub init_as_sd: bool,
}

/// How [`format_sigma_row`] renders a row. `Default` is what the CLI and
/// [`format_summary`] print; build with `..Default::default()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SigmaRowsOptions {
    /// `[proportional]` / `[additive]` after the name, in a 14-wide column;
    /// nothing for an unknown type.
    pub type_tag: bool,
    /// `var = σ²` in the note.
    pub variance: bool,
    /// `SD = σ` in the note of an additive σ.
    pub additive_sd: bool,
    /// `  [initial specified as SD]` after the SE of a σ declared `(sd)`.
    pub init_as_sd: bool,
    /// The width the name (with ` [FIX]`) is padded to: 20 on the console.
    pub name_width: usize,
}

impl Default for SigmaRowsOptions {
    fn default() -> Self {
        Self {
            type_tag: false,
            variance: false,
            additive_sd: false,
            init_as_sd: false,
            name_width: 20,
        }
    }
}

/// One SIGMA row, newline included: `  NAME = σ  (note)  SE = …`. The note joins,
/// in this order, an additive σ's `SD = …` ([`SigmaRowsOptions::additive_sd`]),
/// `var = …` ([`SigmaRowsOptions::variance`]) and the CV% where one applies (a
/// proportional σ, or an SD on the log scale, neither scaled per observation); it
/// is left out when empty.
///
/// With every option on (name width 16, or 20 for an override) this is ferx-r's SIGMA
/// row, byte for byte, for every realistic σ. Two edges differ: a CV% of 1e6 or more
/// prints in scientific notation (`1.34e6`, as every console CV% does), and a
/// non-finite SE prints `N/A`.
pub fn format_sigma_row(row: &SigmaRow, opts: SigmaRowsOptions) -> String {
    let name = if row.fixed { fixed_label(row.name) } else { row.name.to_string() };
    let tag = match (opts.type_tag, row.sigma_type) {
        (true, Some(SigmaType::Proportional)) => format!(" {:<14}", "[proportional]"),
        (true, Some(SigmaType::Additive)) => format!(" {:<14}", "[additive]"),
        _ => String::new(),
    };
    let mut note = Vec::new();
    if opts.additive_sd && row.sigma_type == Some(SigmaType::Additive) {
        note.push(format!("SD = {:.4}", row.value));
    }
    if opts.variance {
        note.push(format!("var = {:.6}", row.value * row.value));
    }
    if let Some(cv) = sigma_cv_pct(row) {
        note.push(format!("CV% = {}", console_cv_pct(cv)));
    }
    let note = if note.is_empty() { String::new() } else { format!("  ({})", note.join(", ")) };
    let se = if row.fixed { "---".to_string() } else { se_cell(row.se) };
    let sd_mark =
        if opts.init_as_sd && row.init_as_sd { "  [initial specified as SD]" } else { "" };
    format!(
        "  {name:<width$}{tag} = {:.6}{note}  SE = {se}{sd_mark}\n",
        row.value,
        width = opts.name_width
    )
}

/// The [`SigmaRow`] of σ `i` of `result` labelled `name` at `value` (a base σ or an
/// override of it), not fixed and without an SE: the caller sets those.
pub(crate) fn sigma_row_at<'a>(
    result: &FitResult, i: usize, name: &'a str, value: f64,
) -> SigmaRow<'a> {
    SigmaRow {
        name,
        value,
        sigma_type: result.sigma_types.get(i).copied(),
        log_scale: sigma_flag_at(&result.sigma_log_scale, i),
        magnitude: sigma_flag_at(&result.sigma_magnitude, i),
        fixed: false,
        se: None,
        init_as_sd: result.sigma_init_as_sd.get(i).copied().unwrap_or(false),
    }
}

/// The `--- SIGMA Estimates ---` rows, one [`format_sigma_row`] per σ at the default
/// options: `name = σ  (CV% = …)  SE = …` where [`sigma_cv_pct`] gives a CV% (a
/// proportional σ, or an SD on the log scale), `name = σ  SE = …` otherwise, `[FIX]`
/// with `SE = ---` when fixed.
fn format_sigma_rows(result: &FitResult) -> String {
    let mut out = String::new();
    for (i, &s) in result.sigma.iter().enumerate() {
        let name = result.sigma_names.get(i).map(|n| n.as_str()).unwrap_or("EPS");
        let se = result
            .se_sigma
            .as_ref()
            .and_then(|se| se.get(i).copied())
            .filter(|_| se_held(result, ParameterKind::Sigma, i).is_none());
        let row = SigmaRow {
            fixed: result.sigma_fixed.get(i).copied().unwrap_or(false),
            se,
            ..sigma_row_at(result, i, name, s)
        };
        out.push_str(&format_sigma_row(&row, SigmaRowsOptions::default()));
    }
    out
}

/// The `--- Mixture per-class overrides ---` section (#2833), or `""`. Rows read
/// like OMEGA / SIGMA rows; `SE = ---` when fixed, `SE = N/A` when held.
fn format_mixture_override_rows(result: &FitResult) -> String {
    use std::fmt::Write;
    let rows = override_rows(result);
    if rows.is_empty() {
        return String::new();
    }
    let show_cv = status_shows_cv(&result.covariance_status);
    let mut out = String::from("\n--- Mixture per-class overrides ---\n");
    for row in &rows {
        let name = row.param.name.as_str();
        let label = if row.se == SeState::Fixed { fixed_label(name) } else { name.to_string() };
        let se = row.se_text();
        let _ = match row.param.kind {
            ParameterKind::Omega => {
                let t = eta_type(&result.eta_param_info, row.base_name(result));
                let note = note_suffix(variance_note(t, row.value, false), show_cv);
                writeln!(out, "  {:<20} = {:.6}{}  SE = {}", label, row.value, note, se)
            }
            _ => {
                let sigma = SigmaRow {
                    fixed: row.se == SeState::Fixed,
                    se: row.se.se(),
                    ..sigma_row_at(result, row.param.index, name, row.value)
                };
                out.push_str(&format_sigma_row(&sigma, SigmaRowsOptions::default()));
                Ok(())
            }
        };
    }
    out
}

/// The facts a `--- KAPPA (IOV) Estimates ---` row reads, from a [`FitResult`]
/// ([`KappaRowsInput::from_result`]) or a wrapper's copy (ferx-r, #1825); both
/// print through [`format_kappa_rows_from`]. Slices are indexed by kappa; a short
/// slice reads as the defaults.
#[derive(Debug, Clone)]
pub struct KappaRowsInput<'a> {
    /// The IOV covariance matrix; one row per kappa, its diagonal printed.
    pub omega_iov: &'a nalgebra::DMatrix<f64>,
    /// Kappa names; a missing name prints as `KAPPA`.
    pub kappa_names: &'a [String],
    /// Per-kappa FIX flag: a fixed kappa is labelled `[FIX]` with `SE = ---`.
    pub kappa_fixed: &'a [bool],
    /// Diagonal SEs, one per kappa, as `run_covariance` writes them; `None`
    /// (or a missing or non-finite entry) prints `SE = N/A`.
    pub se_kappa: Option<&'a [f64]>,
    /// Per-kappa scale (#1643). Empty means unknown (a fit saved before #1643)
    /// and prints the log-normal CV%.
    pub kappa_param_types: &'a [EtaParamType],
    /// Per-κ note for a κ with a `density` (#1716), parallel to `kappa_names`: its
    /// distribution and effect percentiles, printed in place of the CV%/SD. Empty (or a
    /// `None` entry) prints the type's spread.
    pub kappa_distribution_notes: Vec<Option<String>>,
    /// Per-kappa weight column of a sample-size-weighted kappa (#1031); `None`
    /// for an unweighted one.
    pub kappa_weights: &'a [Option<String>],
    /// Per-kappa typical (median-arm) weight, for the weight line's spread.
    pub kappa_weight_typical: &'a [Option<f64>],
    /// Per-kappa level of a model with nested levels (#1082 PR4), printed after the
    /// name as `K_ST at STUDY`. Empty — every model with at most one level — prints
    /// no level; a short slice prints none for the missing kappas.
    pub kappa_levels: &'a [String],
    /// The covariance step's status: a failed or SIR-fallback step suppresses
    /// every CV%/SD (#1698).
    pub covariance_status: CovarianceStatus,
}

impl<'a> KappaRowsInput<'a> {
    /// The input view of `r`, or `None` when the fit has no IOV.
    pub fn from_result(r: &'a FitResult) -> Option<Self> {
        Some(Self {
            omega_iov: r.omega_iov.as_ref()?,
            kappa_names: &r.kappa_names,
            kappa_fixed: &r.kappa_fixed,
            se_kappa: r.se_kappa.as_deref(),
            kappa_param_types: &r.kappa_param_types,
            kappa_distribution_notes: (0..r.kappa_names.len())
                .map(|k| kappa_distribution_note(r, k))
                .collect(),
            kappa_weights: &r.kappa_weights,
            kappa_weight_typical: &r.kappa_weight_typical,
            kappa_levels: &r.kappa_levels,
            covariance_status: r.covariance_status.clone(),
        })
    }
}

/// How [`format_kappa_rows_from`] renders its rows. `Default` is what the CLI
/// and [`format_summary`] print.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KappaRowsOptions {
    /// Spell `→` as `->` and `κ` as `kappa`, for consoles without UTF-8 (R in a C
    /// locale).
    pub ascii: bool,
}

/// The `--- KAPPA (IOV) Estimates ---` diagonal rows of [`print_results`], each
/// followed by its weighted-kappa line (#1031) when it has one.
fn format_kappa_rows(result: &FitResult) -> String {
    KappaRowsInput::from_result(result).map_or_else(String::new, |input| {
        format_kappa_rows_held(&input, KappaRowsOptions::default(), &|i| {
            se_held(result, ParameterKind::Kappa, i).is_some()
        })
    })
}

/// The KAPPA (IOV) rows of the CLI and [`format_summary`]: one
/// `name = variance  (note)  SE = …` line per kappa, each weighted kappa (#1031)
/// followed by its weight line. Off-diagonal correlations are not included.
pub fn format_kappa_rows_from(input: &KappaRowsInput, opts: KappaRowsOptions) -> String {
    format_kappa_rows_held(input, opts, &|_| false)
}

/// [`format_kappa_rows_from`] with `held(i)` marking the kappas whose SE is not available
/// (#2797, [`se_held`]): their SE cell prints `N/A`.
fn format_kappa_rows_held(
    input: &KappaRowsInput, opts: KappaRowsOptions, held: &dyn Fn(usize) -> bool,
) -> String {
    use std::fmt::Write;
    let (arrow, kappa) = if opts.ascii { ("->", "kappa") } else { ("→", "κ") };
    let iov = input.omega_iov;
    let show_cv = status_shows_cv(&input.covariance_status);
    let mut out = String::new();
    for i in 0..iov.nrows() {
        let var = iov[(i, i)];
        let is_fixed = input.kappa_fixed.get(i).copied().unwrap_or(false);
        let name = kappa_name_in(input.kappa_names, i);
        // Nested levels (#1082 PR4): the level the κ is drawn at, `K_ST at STUDY`.
        let at_level = match input.kappa_levels.get(i) {
            Some(level) => format!("{name} at {level}"),
            None => name.to_string(),
        };
        let label = if is_fixed { fixed_label(&at_level) } else { at_level };
        let se_str = if is_fixed {
            "---".to_string()
        } else {
            se_cell(input.se_kappa.and_then(|se| se.get(i).copied()).filter(|_| !held(i)))
        };
        let weight = kappa_weight_facts(input.kappa_weights, input.kappa_weight_typical, i, var);
        let kappa_type = input.kappa_param_types.get(i).copied();
        let dist_note = input.kappa_distribution_notes.get(i).cloned().flatten();
        let note = note_suffix(
            if dist_note.is_some() {
                None
            } else {
                variance_note(kappa_type, var, weight.is_some())
            },
            show_cv,
        );
        let _ = writeln!(out, "  {:<20} = {:.6}{}  SE = {}", label, var, note, se_str);
        // On its own line, as a BSV ETA's (#2669 review).
        if let Some(d) = dist_note.filter(|_| show_cv) {
            let _ = writeln!(out, "  {:<20}   {d}", "");
        }
        // Weighted IOV (#1031): the estimate is the unweighted γ², so also print
        // the spread at the typical arm via the same `spread_note` (#1683, #1697),
        // wherever the note is shown (#1698). The YAML writes it regardless.
        if let Some((w, typical)) = weight {
            let spread = typical.filter(|_| show_cv).and_then(|(n, var_at)| {
                spread_note(kappa_type, var_at, &format!(" at {} = {:.4}", w, n))
            });
            let _ = match spread {
                Some(spread) => writeln!(
                    out,
                    "  {:<20}   weight = {}  {}  {} ({} ~ N(0, {}/{}))",
                    "", w, arrow, spread, kappa, name, w
                ),
                None => writeln!(
                    out,
                    "  {:<20}   weight = {} ({} ~ N(0, {}/{}))",
                    "", w, kappa, name, w
                ),
            };
        }
    }
    out
}

/// The name of kappa `k`, or `"KAPPA"` when the result carries none.
fn kappa_name(result: &FitResult, k: usize) -> &str {
    kappa_name_in(&result.kappa_names, k)
}

/// Kappa `k`'s name with its level under nested levels (#1082 PR4), `K_ST at STUDY`,
/// for the lines that report a per-level quantity (shrinkage); the bare name otherwise.
fn kappa_name_at_level(result: &FitResult, k: usize) -> String {
    let name = kappa_name(result, k);
    match result.kappa_levels.get(k) {
        Some(level) => format!("{name} at {level}"),
        None => name.to_string(),
    }
}

/// The console's `--- Kappa Shrinkage (pooled) ---` lines (#2083), empty without
/// kappa shrinkage. Pooled lines name each κ's level under nested levels.
pub fn format_kappa_shrinkage_lines(result: &FitResult) -> Vec<String> {
    let mut lines = Vec::new();
    if result.shrinkage_kappa.is_empty() {
        return lines;
    }
    let pct = |sh: f64| {
        if sh.is_finite() {
            format!("{:.1}%", sh * 100.0)
        } else {
            "NaN".to_string()
        }
    };
    lines.push("\n--- Kappa Shrinkage (pooled) ---".to_string());
    for (k, &sh) in result.shrinkage_kappa.iter().enumerate() {
        lines.push(format!("  {} shrinkage: {}", kappa_name_at_level(result, k), pct(sh)));
    }
    if !result.shrinkage_kappa_by_occ.is_empty() {
        lines.push("  Per-occasion:".to_string());
        for (occ_idx, occ_sh) in result.shrinkage_kappa_by_occ.iter().enumerate() {
            let parts: Vec<String> = occ_sh
                .iter()
                .enumerate()
                .map(|(k, &sh)| format!("{} {}", kappa_name(result, k), pct(sh)))
                .collect();
            lines.push(format!("    Occasion slot {}: {}", occ_idx + 1, parts.join(", ")));
        }
    }
    lines
}

/// [`kappa_name`] over the bare name list.
fn kappa_name_in(names: &[String], k: usize) -> &str {
    names.get(k).map(|s| s.as_str()).unwrap_or("KAPPA")
}

/// The name of ETA `k`, or `"ETA"` when the result carries none.
pub fn eta_name(result: &FitResult, k: usize) -> &str {
    result.eta_names.get(k).map(|s| s.as_str()).unwrap_or("ETA")
}

/// Where an [`OffDiagCorr::corr`] came from, so a wrapper can label it: the
/// covariance step's parameter-correlation matrix, or the cov/√var fallback
/// when none was given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffDiagCorrSource {
    /// The `param_corr` matrix entry `(i, j)`.
    ParamCorr,
    /// `cov / (√var_i · √var_j)`, or 0 when either variance is not positive.
    /// Used when no `param_corr` matrix was given, or it has no `(i, j)` entry.
    Fallback,
}

/// One reported off-diagonal entry `(i, j)`, `j < i`, of a random-effect
/// covariance matrix: the names, the covariance and its correlation. Returned
/// by [`offdiag_corrs`].
#[derive(Debug, Clone, PartialEq)]
pub struct OffDiagCorr<'a> {
    /// Row of the entry (the later random effect).
    pub i: usize,
    /// Column of the entry, `j < i`.
    pub j: usize,
    /// Name of random effect `i`.
    pub name_i: &'a str,
    /// Name of random effect `j`.
    pub name_j: &'a str,
    /// The covariance `m[(i, j)]`.
    pub cov: f64,
    /// The correlation, from the source named by `corr_source`.
    pub corr: f64,
    /// Whether `corr` is the `param_corr` entry or the cov/√var fallback.
    pub corr_source: OffDiagCorrSource,
}

/// The off-diagonal entries of `m` (Ω, or Ω_IOV of a `block_kappa`) that the
/// console and [`format_summary`] report: every `(i, j)`, `j < i`, with
/// `|cov| > 1e-15`, in row-major lower-triangle order. The correlation is the
/// given `param_corr` entry, else `cov / (√var_i · √var_j)` (0 for a non-positive
/// variance); [`OffDiagCorr::corr_source`] says which. A missing name reads as
/// `default_name`. One source for every writer and wrappers (#1682, #2231).
pub fn offdiag_corrs<'a>(
    m: &nalgebra::DMatrix<f64>, param_corr: Option<&nalgebra::DMatrix<f64>>, names: &'a [String],
    default_name: &'a str,
) -> Vec<OffDiagCorr<'a>> {
    let name = |k: usize| names.get(k).map_or(default_name, |s| s.as_str());
    let mut out = Vec::new();
    for i in 0..m.nrows() {
        for j in 0..i {
            let cov = m[(i, j)];
            if cov.abs() <= 1e-15 {
                continue;
            }
            let (corr, corr_source) = match param_corr.and_then(|pc| pc.get((i, j))) {
                Some(&c) => (c, OffDiagCorrSource::ParamCorr),
                None => (
                    param_corr_fallback(None, cov, m[(i, i)], m[(j, j)], i, j),
                    OffDiagCorrSource::Fallback,
                ),
            };
            out.push(OffDiagCorr {
                i,
                j,
                name_i: name(i),
                name_j: name(j),
                cov,
                corr,
                corr_source,
            });
        }
    }
    out
}

/// The console's `--- Correlations ---` block under the OMEGA rows of
/// [`print_results`], or `""` for a diagonal Ω.
fn format_omega_corr_rows(result: &FitResult) -> String {
    use std::fmt::Write;
    let n_eta = result.omega.nrows();
    let corrs =
        offdiag_corrs(&result.omega, result.omega_param_corr.as_ref(), &result.eta_names, "ETA");
    let mut out = String::new();
    if corrs.is_empty() {
        return out;
    }
    out.push_str("  --- Correlations ---\n");
    for c in corrs {
        let se_str = match crate::types::omega_se_at(&result.se_omega, n_eta, c.i, c.j) {
            Some(s) => format!("  SE = {:.6}", s),
            None => String::new(),
        };
        let _ = writeln!(
            out,
            "  {} × {} = {:.6}  (param corr = {:.4}){}",
            c.name_i, c.name_j, c.cov, c.corr, se_str,
        );
    }
    out
}

/// The console's `--- Correlations ---` block under the KAPPA rows of
/// [`print_results`] (block_kappa), or `""` for a diagonal or absent Ω_IOV.
fn format_kappa_corr_rows(result: &FitResult) -> String {
    use std::fmt::Write;
    let Some(iov) = result.omega_iov.as_ref() else {
        return String::new();
    };
    let corrs =
        offdiag_corrs(iov, result.omega_iov_param_corr.as_ref(), &result.kappa_names, "KAPPA");
    let mut out = String::new();
    if corrs.is_empty() {
        return out;
    }
    out.push_str("  --- Correlations ---\n");
    for c in corrs {
        let _ = writeln!(
            out,
            "  {} × {} = {:.6}  (param corr = {:.4})",
            c.name_i, c.name_j, c.cov, c.corr,
        );
    }
    out
}

/// Summary statistics over an NN's flat weight vector for the compact
/// Comma-separated `{:.6}` rendering of a float vector, for the
/// `center:` / `scale:` lines of the `neural_networks:` YAML block.
#[cfg(feature = "nn")]
fn fmt_f64_list(v: &[f64]) -> String {
    v.iter().map(|x| format!("{:.6}", x)).collect::<Vec<_>>().join(", ")
}

/// `neural_networks:` section in the fit YAML / CLI output. Empty input
/// yields all zeros (defensive — shouldn't happen in practice because
/// the parser refuses zero-weight NNs).
#[cfg(feature = "nn")]
fn weight_summary(w: &[f64]) -> (f64, f64, f64, f64) {
    if w.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let n = w.len() as f64;
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    let mut sum = 0.0;
    for &v in w {
        if v < mn {
            mn = v;
        }
        if v > mx {
            mx = v;
        }
        sum += v;
    }
    let mean = sum / n;
    let var = w.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
    (mn, mx, mean, var.sqrt())
}

/// `(min, median, max)` of a block's values, as every writer prints for a block
/// from [`compact_theta_blocks`]. The median is the **lower** middle value on an
/// even count. Public so bindings print the same median (#1812). Ordered by
/// [`f64::total_cmp`]: a `NaN` sorts past `+inf` (or, sign bit set, below `-inf`) rather
/// than being dropped. Empty → `(NaN, NaN, NaN)`; `compact_theta_blocks` never yields an
/// empty block.
pub fn block_summary(values: &[f64]) -> (f64, f64, f64) {
    if values.is_empty() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let mut sorted: Vec<f64> = values.to_vec();
    sorted.cold_sort_by(&|a, b| a.total_cmp(b));
    let n = sorted.len();
    (sorted[0], sorted[(n - 1) / 2], sorted[n - 1])
}

/// One compact θ block as the console, `format_summary` and the fit YAML report
/// it — the single place its count and summary are computed, so the three cannot
/// drift (#1891).
struct ThetaBlockSummary {
    /// Coefficients the fit estimated.
    n_free: usize,
    /// Coefficients held `FIX` — the whole block by its declaration's `FIX`, or
    /// single θs fixed through `theta_fixed` (an API caller, or the outer
    /// optimizer freezing a θ with no effect on the objective).
    n_fixed: usize,
    /// `(min, median, max)` over **every** coefficient, FIX included: a fixed
    /// level is still what the model predicts with.
    min: f64,
    median: f64,
    max: f64,
}

impl ThetaBlockSummary {
    /// `"21 free coefficients"`, or `"3 free, 18 FIX coefficients"` once any
    /// coefficient is fixed — a FIX θ is not free, so it is never counted as one.
    fn count_label(&self) -> String {
        if self.n_fixed == 0 {
            format!("{} free coefficients", self.n_free)
        } else {
            format!("{} free, {} FIX coefficients", self.n_free, self.n_fixed)
        }
    }
}

/// The THETA BLOCKS section, or `""` when no block is compact. One writer for
/// `print_results` and `format_summary` (lines indented by `indent`).
fn format_theta_blocks_section(
    result: &FitResult, theta_blocks: &[(String, std::ops::Range<usize>)], indent: &str,
) -> String {
    use std::fmt::Write;
    if theta_blocks.is_empty() {
        return String::new();
    }
    let mut out = String::from("\n--- THETA BLOCKS ---\n");
    for (block, range) in theta_blocks {
        let s = theta_block_summary(result, range.clone());
        // #1065: a profiled block's levels are solved for, not searched.
        let profiled =
            if result.profiled_blocks.contains(block) { ", profiled (not searched)" } else { "" };
        let _ = writeln!(
            out,
            "{indent}{}  {}{profiled}   min {:.4}  median {:.4}  max {:.4}",
            block,
            s.count_label(),
            s.min,
            s.median,
            s.max
        );
    }
    out
}

fn theta_block_summary(result: &FitResult, range: std::ops::Range<usize>) -> ThetaBlockSummary {
    let n_fixed =
        range.clone().filter(|&i| result.theta_fixed.get(i).copied().unwrap_or(false)).count();
    let (min, median, max) = block_summary(&result.theta[range.clone()]);
    ThetaBlockSummary { n_free: range.len() - n_fixed, n_fixed, min, median, max }
}

/// Render the per-parameter prior report (#254), or nothing without priors. One
/// writer for the console and the file summary. `shift` is `(x̂ − m)/s` in the
/// prior's space (whether data and prior disagree); `family` is decided by the
/// parameter's bounds — see [`crate::estimation::priors`].
fn write_prior_summary(out: &mut impl std::fmt::Write, result: &FitResult) {
    if result.prior_summary.is_empty() {
        return;
    }
    let _ = writeln!(out, "\n--- Parameter Priors (penalized ML / MAP) ---");
    let _ = writeln!(
        out,
        "  {:<16} {:>12} {:>12} {:>8} {:>10}  {}",
        "PARAMETER", "PRIOR", "ESTIMATE", "SHIFT", "PENALTY", "PRIOR 95%"
    );
    for p in &result.prior_summary {
        let _ = writeln!(
            out,
            "  {:<16} {:>12.5} {:>12.5} {:>8.2} {:>10.3}  [{:.4}, {:.4}] ({})",
            p.name,
            p.prior_value,
            p.estimate,
            p.shift_in_prior_sds,
            p.penalty,
            p.prior_lower_95,
            p.prior_upper_95,
            p.family,
        );
    }
    let _ = writeln!(
        out,
        "  SHIFT is (estimate − prior) in prior SDs. Standard errors above are the \
         curvature of\n  the penalized objective — MAP standard errors, not posterior SDs."
    );
}

/// Whether `ofv` is the final Laplace pass of an IMP/IMPMAP fit (#2654), which
/// NONMEM's `METHOD=IMP` objective is not. `FitResult::method` alone is not enough:
/// a trailing `agq_eval_only` overwrites `ofv`, while a trailing `imp_eval_only`
/// leaves it; a standalone `imp_eval_only` run counts too.
fn ofv_is_imp_laplace(result: &FitResult) -> bool {
    use crate::types::EstimationMethod::{Imp, Impmap};
    if !matches!(result.method, Imp | Impmap) || result.ofv_is_importance_sampling {
        return false;
    }
    let chain = &result.method_chain;
    let last_estimator = chain.iter().rposition(|m| *m == result.method);
    last_estimator.is_none_or(|i| chain[i + 1..].iter().all(|m| *m == Imp))
}

/// The importance-sampling marginal, printed next to `ofv` so the two cannot be
/// mistaken for one another. `None` when the fit has no marginal, or when the marginal
/// *is* `ofv` (a SAEM fit under `saem_ofv = imp`, whose OFV row carries its SE).
fn is_marginal_line(result: &FitResult) -> Option<String> {
    if result.ofv_is_importance_sampling
        || result.saem_objective.as_ref().is_some_and(|o| o.kind == SaemOfv::Imp)
    {
        return None;
    }
    result.importance_sampling.as_ref().map(|is| {
        format!(
            "IS marginal -2LL:  {:.4}  (MC SE = {:.4}, K = {})",
            is.minus2_log_likelihood, is.mc_standard_error, is.n_samples
        )
    })
}

/// How the OFV row of a SAEM fit names what it is (#2973), `None` when it is the
/// FOCE/Laplace objective.
fn saem_ofv_label(result: &FitResult) -> Option<String> {
    if result.ofv_is_importance_sampling {
        let is = result.importance_sampling.as_ref()?;
        return Some(format!(
            "OFV (IS -2LL; MC SE = {:.4}, K = {})",
            is.mc_standard_error, is.n_samples
        ));
    }
    let o = result.saem_objective.as_ref()?;
    Some(match o.kind {
        SaemOfv::Saem => {
            "OFV (SAEM objective, NONMEM SAEMOBJ convention; not a likelihood)".to_string()
        }
        SaemOfv::Imp => format!(
            "OFV (IS -2LL, NONMEM IMP EONLY=1; MC SE = {:.4}, K = {})",
            o.mc_standard_error.unwrap_or(f64::NAN),
            o.n_samples.unwrap_or(0)
        ),
        SaemOfv::Agq => format!("OFV (AGQ -2LL, {} nodes)", o.n_nodes.unwrap_or(0)),
        SaemOfv::Focei => "OFV".to_string(),
    })
}

/// The console line standing in for AIC/BIC when the fit has none (#2973).
fn ic_unavailable_line(result: &FitResult) -> &'static str {
    match &result.saem_objective {
        Some(o) if o.kind == SaemOfv::Saem => {
            "AIC/BIC: n/a \u{2014} the SAEM objective is not a likelihood; set saem_ofv = imp \
             (or agq/focei) for information criteria"
        }
        _ if result.method == EstimationMethod::SeqMap => {
            "AIC/BIC: n/a \u{2014} the SEQMAP objective is a forecast score, not a likelihood"
        }
        _ => "AIC/BIC: n/a \u{2014} the fit reports no likelihood",
    }
}

/// What a reader comparing this objective with a NONMEM `.lst` needs to be told
/// (#2654). Empty for a fit with no importance-sampling stage, so its output is
/// unchanged. Shared by the console, the summary file and the YAML comments.
fn objective_notes(result: &FitResult) -> Vec<&'static str> {
    let laplace = ofv_is_imp_laplace(result);
    let mut notes = Vec::new();
    if result.ofv_is_importance_sampling {
        notes.push(
            "OFV, AIC and BIC come from the importance-sampling marginal: a `density` with a \
             kink or an edge has no valid Laplace objective.",
        );
        return notes;
    }
    if let Some(o) = &result.saem_objective {
        notes.push(match o.kind {
            SaemOfv::Saem => {
                "OFV is NONMEM's SAEMOBJ convention (the SAEM objective, not a likelihood): do not \
                 compare it across models. There is no AIC or BIC for it (they are null); \
                 the FOCE/Laplace value is reported separately, and saem_ofv = imp gives the importance-sampled -2LL (NONMEM IMP EONLY=1)."
            }
            SaemOfv::Imp => {
                "OFV, AIC and BIC come from the importance-sampled -2LL at the SAEM estimates \
                 (NONMEM IMP EONLY=1); the FOCE/Laplace value is reported separately as a diagnostic."
            }
            _ => {
                "OFV, AIC and BIC come from adaptive Gauss-Hermite quadrature at the SAEM \
                 estimates; the FOCE/Laplace value is reported separately as a diagnostic."
            }
        });
        return notes;
    }
    if laplace {
        notes.push("OFV, AIC and BIC come from a final Laplace pass, not the IS marginal.");
    }
    match &result.importance_sampling {
        // A partial marginal is not what NONMEM reports either; the importance
        // sampling section says so.
        Some(is) if is.kappa_treatment != KappaTreatment::FixedAtMode => {
            notes.push("Compare NONMEM METHOD=IMP objectives with the IS marginal, not OFV.");
        }
        None if laplace => notes.push("This result carries no IS marginal."),
        _ => {}
    }
    notes
}

/// The objective rows of the console report and the summary file, which differ
/// only in `indent`.
fn write_objective_lines(out: &mut String, result: &FitResult, indent: &str) {
    use std::fmt::Write as _;
    let ofv_label = saem_ofv_label(result).unwrap_or_else(|| {
        if ofv_is_imp_laplace(result) {
            "OFV (Laplace)".to_string()
        } else {
            "OFV".to_string()
        }
    });
    let _ = writeln!(out, "{indent}{ofv_label}:  {:.4}", result.ofv);
    // Under priors (#254) the OFV is penalized, so print the split and label AIC/BIC
    // with the half they are computed from.
    if !result.prior_summary.is_empty() {
        let _ = writeln!(out, "{indent}  data:  {:.4}", result.ofv_data);
        let _ = writeln!(out, "{indent}  prior: {:.4}", result.ofv_prior);
    }
    // NaN under a kink or edge density, which has no FOCE/Laplace objective (#2669).
    if let Some(o) = result.saem_objective.as_ref().filter(|o| o.foce_ofv.is_finite()) {
        let _ = writeln!(out, "{indent}FOCE/Laplace OFV (diagnostic):  {:.4}", o.foce_ofv);
    }
    if let Some(line) = is_marginal_line(result) {
        let _ = writeln!(out, "{indent}{line}");
    }
    match (result.aic, result.bic) {
        (Some(aic), Some(bic)) => {
            let _ = writeln!(out, "{indent}AIC:  {aic:.4}");
            let _ = writeln!(out, "{indent}BIC:  {bic:.4}");
        }
        _ => {
            let _ = writeln!(out, "{indent}{}", ic_unavailable_line(result));
        }
    }
    for note in objective_notes(result) {
        let _ = writeln!(out, "{indent}{note}");
    }
}

/// The covariance-step status with its estimator appended, e.g.
/// `computed (R⁻¹SR⁻¹, covariance_method = rsr)` (#1382): condition numbers are not
/// comparable across estimators (one fit: 1.42e8 sandwich, 3.68e5 `s`). Bare status
/// without a matrix.
fn covariance_status_label(result: &FitResult) -> String {
    let status = match result.covariance_status {
        CovarianceStatus::Computed => "computed",
        CovarianceStatus::Failed => "FAILED",
        CovarianceStatus::NotRequested => "not requested",
        CovarianceStatus::SirFallback => "SIR fallback",
    };
    match result.covariance_method {
        Some(m) => format!("{status} ({}, covariance_method = {})", m.formula(), m.label()),
        None => status.to_string(),
    }
}

/// The note printed directly above the first `SE` column, naming the estimator
/// those standard errors were inverted out of (#1382). `None` when no covariance
/// matrix was produced, in which case every `SE` cell renders as `---` anyway.
fn standard_error_source_note(result: &FitResult) -> Option<String> {
    result.covariance_method.map(|m| {
        format!("Standard errors from {} (covariance_method = {})", m.formula(), m.label())
    })
}

/// The console line naming the settings a SIR block was produced under
/// (#1758): scale, degrees of freedom, draw counts and seed.
fn sir_settings_line(st: &crate::estimation::sir_settings::SirSettings) -> String {
    format!(
        "Settings: scale {}, df {}, {} samples / {} resamples, seed {}",
        st.scale.label(),
        st.df,
        st.samples,
        st.resamples,
        st.seed
    )
}

/// Print NONMEM-style results to stderr
pub fn print_results(result: &FitResult) {
    eprintln!("\n{}", "=".repeat(60));
    eprintln!("NONLINEAR MIXED EFFECTS MODEL ESTIMATION");
    eprintln!("{}", "=".repeat(60));

    eprintln!("\nConverged: {}", if result.converged { "YES" } else { "NO" });
    if let Some(line) = final_gradient_line(result) {
        eprintln!("{line}");
    }
    eprintln!("{}", status_line(result));
    if result.method_chain.len() > 1 {
        let chain: Vec<&str> = result.method_chain.iter().map(|m| m.label()).collect();
        eprintln!("Estimation chain:  {}", chain.join(" → "));
    } else {
        eprintln!("Estimation method: {}", result.method.label());
    }
    if result.ode_linear_exact {
        eprintln!("ODE solution:      exact (linear system, matrix exponential)");
    }
    eprintln!("Iterations: {}", result.n_iterations);

    eprintln!("\n--- Objective Function ---");
    {
        let mut buf = String::new();
        write_objective_lines(&mut buf, result, "");
        write_prior_summary(&mut buf, result);
        if !buf.is_empty() {
            eprint!("{buf}");
        }
    }

    eprintln!(
        "\nSubjects: {}  Observations: {}  Parameters: {}",
        result.n_subjects, result.n_obs, result.n_parameters
    );

    // NN weight thetas — listed as a compact summary block below instead
    // of one row per weight (Option E; see plans/dcm-and-low-dim-node.md).
    #[cfg(feature = "nn")]
    let nn_theta_indices: std::collections::HashSet<usize> = result
        .neural_networks
        .iter()
        .flat_map(|nn| nn.weights_offset..nn.weights_offset + nn.n_weights)
        .collect();
    #[cfg(not(feature = "nn"))]
    let nn_theta_indices: std::collections::HashSet<usize> = std::collections::HashSet::new();

    // #1064: summarise large θ level blocks below rather than in the main table.
    let theta_blocks = compact_theta_blocks(&result.theta_names);
    let blocked_theta_indices: std::collections::HashSet<usize> =
        theta_blocks.iter().flat_map(|(_, r)| r.clone()).collect();

    // Theta estimates
    eprintln!("\n--- THETA Estimates ---");
    if let Some(note) = standard_error_source_note(result) {
        eprintln!("{note}");
    }
    eprintln!("{:<16} {:>12} {:>12} {:>10}", "Parameter", "Estimate", "SE", "%RSE");
    eprintln!("{}", "-".repeat(52));
    for (i, name) in result.theta_names.iter().enumerate() {
        if nn_theta_indices.contains(&i) || blocked_theta_indices.contains(&i) {
            continue;
        }
        let est = result.theta[i];
        let (label, se_str, rse_str) = theta_row_cells(result, i, name);
        eprintln!(
            "{:<16} {:>12.6} {:>12} {:>10}{}",
            label,
            est,
            se_str,
            rse_str,
            theta_role_suffix(result, name)
        );
    }

    // Compact θ level block summary (#1064). Only independently estimated
    // contrast coefficients live in `FitResult`; dependent levels are derived.
    eprint!("{}", format_theta_blocks_section(result, &theta_blocks, ""));

    // Compact NN-weight summary block (Option E). Skipped when no
    // `[covariate_nn]` blocks were declared.
    #[cfg(feature = "nn")]
    if !result.neural_networks.is_empty() {
        eprintln!("\n--- NEURAL NETWORKS ---");
        for nn in &result.neural_networks {
            let w = &result.theta[nn.weights_offset..nn.weights_offset + nn.n_weights];
            let (mn, mx, mean, sd) = weight_summary(w);
            let shape: Vec<String> = nn.shape.iter().map(|s| s.to_string()).collect();
            eprintln!(
                "{}  shape=[{}]  activation={}/{}  n_weights={}",
                nn.name,
                shape.join(", "),
                nn.hidden_activation,
                nn.output_activation,
                nn.n_weights,
            );
            eprintln!(
                "  inputs:  [{}]   outputs: [{}]",
                nn.input_names.join(", "),
                nn.output_names.join(", "),
            );
            eprintln!("  weights: min {:.4}  max {:.4}  mean {:.4}  std {:.4}", mn, mx, mean, sd);
        }
    }

    // Omega estimates
    let n_eta = result.omega.nrows();
    // A fixed-effects-only fit (`n_eta = 0`, #989) prints no OMEGA section (an empty
    // header would read as a failure), as the YAML writer does.
    if n_eta > 0 {
        eprintln!("\n--- OMEGA Estimates ---");
    }
    eprint!("{}", format_omega_rows(result));
    eprint!("{}", format_omega_corr_rows(result));

    // Sigma estimates
    let err_type = match result.error_model {
        ErrorModel::Additive => "additive",
        ErrorModel::Proportional => "proportional",
        ErrorModel::Combined => "combined",
        ErrorModel::LogCombined => "log_combined",
    };
    eprintln!("\n--- SIGMA Estimates ({}) ---", err_type);
    eprint!("{}", format_sigma_rows(result));
    eprint!("{}", format_mixture_override_rows(result));

    // IOV (KAPPA) estimates
    if result.omega_iov.is_some() {
        eprintln!("\n--- KAPPA (IOV) Estimates ---");
        eprint!("{}", format_kappa_rows(result));
        // Off-diagonal covariances/correlations (block_kappa)
        eprint!("{}", format_kappa_corr_rows(result));
    }

    // Importance sampling marginal log-likelihood
    if let Some(ref imp) = result.importance_sampling {
        eprintln!("\n--- Importance Sampling (marginal log-likelihood) ---");
        eprintln!(
            "  -2 log L (IS): {:.4}  (MC SE = {:.4}, K = {}, ν = {})",
            imp.minus2_log_likelihood, imp.mc_standard_error, imp.n_samples, imp.proposal_df,
        );
        eprintln!("  ESS / K: min = {:.3}, median = {:.3}", imp.ess_min, imp.ess_median);
        if imp.adapt_passes > 0 {
            eprintln!("  Proposal adaptation: up to {} pilot passes", imp.adapt_passes);
        }
        match imp.kappa_treatment {
            KappaTreatment::FixedAtMode => {
                eprintln!(
                    "  Note: κ fixed at EBE (partial marginal — not fully comparable to NONMEM IMP)"
                );
            }
            KappaTreatment::Marginalized => {
                eprintln!("  κ marginalised over IS proposal");
            }
            KappaTreatment::NotApplicable => {}
        }
        if !imp.low_ess_subjects.is_empty() {
            eprintln!(
                "  Low-ESS subjects ({}): {}",
                imp.low_ess_subjects.len(),
                imp.low_ess_subjects
                    .iter()
                    .take(5)
                    .map(|(id, frac)| format!("{}={:.2}", id, frac))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }

    // Bayesian posterior
    if let Some(ref b) = result.bayes {
        eprintln!("\n--- Bayesian posterior (Gibbs-within-HMC) ---");
        eprintln!(
            "  chains = {}, warmup = {}, draws/chain = {}, max R-hat = {:.3}",
            b.n_chains, b.n_warmup, b.n_draws_per_chain, b.max_rhat
        );
        if b.n_divergent > 0 {
            eprintln!("  divergent transitions: {}", b.n_divergent);
        }
        eprintln!(
            "  {:<14} {:>10} {:>10} {:>10} {:>10} {:>6} {:>8}",
            "param", "mean", "sd", "2.5%", "97.5%", "Rhat", "ESS"
        );
        for s in &b.summaries {
            eprintln!(
                "  {:<14} {:>10.4} {:>10.4} {:>10.4} {:>10.4} {:>6.3} {:>8.0}",
                s.name, s.mean, s.sd, s.q025, s.q975, s.rhat, s.ess_bulk
            );
        }
    }

    // SIR results
    if let Some(ess) = result.sir_ess {
        eprintln!("\n--- SIR Uncertainty (95% CI) ---");
        if let Some(ref settings) = result.sir_settings {
            eprintln!("{}", sir_settings_line(settings));
        }
        eprintln!("Effective sample size: {:.1}", ess);
        if let Some(ref ci) = result.sir_ci_theta {
            for (i, name) in result.theta_names.iter().enumerate() {
                if i < ci.len() {
                    eprintln!("  {} : [{:.6}, {:.6}]", name, ci[i].0, ci[i].1);
                }
            }
        }
        if let Some(ref ci) = result.sir_ci_omega {
            let n_eta = result.omega.nrows();
            for i in 0..n_eta.min(ci.len()) {
                let name = eta_name(result, i);
                eprintln!("  {} : [{:.6}, {:.6}]", name, ci[i].0, ci[i].1);
            }
        }
        if let Some(ref ci) = result.sir_ci_sigma {
            for (i, (lo, hi)) in ci.iter().enumerate() {
                let name = result.sigma_names.get(i).map(|s| s.as_str()).unwrap_or("EPS");
                eprintln!("  {} : [{:.6}, {:.6}]", name, lo, hi);
            }
        }
        if let Some(ref ci) = result.sir_ci_kappa {
            for (k, (lo, hi)) in ci.iter().enumerate() {
                eprintln!("  {} : [{:.6}, {:.6}]", kappa_name(result, k), lo, hi);
            }
        }
    }

    // Shrinkage
    if !result.shrinkage_eta.is_empty() {
        eprintln!("\n--- Shrinkage ---");
        for (k, &sh) in result.shrinkage_eta.iter().enumerate() {
            if sh.is_finite() {
                let name = eta_name(result, k);
                eprintln!("  {} shrinkage: {:.1}%", name, sh * 100.0);
            }
        }
        if result.shrinkage_eps.is_finite() {
            eprintln!("  EPS shrinkage:  {:.1}%", result.shrinkage_eps * 100.0);
        }
    }
    for line in format_kappa_shrinkage_lines(result) {
        eprintln!("{line}");
    }

    // Run info
    eprintln!("\n--- Run Info ---");
    eprintln!("  Covariance: {}", covariance_status_label(result));
    eprintln!("  Wall time:  {:.1}s", result.wall_time_secs);
    eprintln!("  ferx v{}", result.ferx_version);

    // Data selection exclusions
    if let Some(excl) = &result.exclusions {
        eprintln!("\n--- Data Selection ---");
        eprintln!(
            "  Records read: {}  Obs excluded: {}  Doses excluded: {}  Other excluded: {}",
            excl.n_records_total, excl.n_obs_excluded, excl.n_dose_excluded, excl.n_other_excluded
        );
        if !excl.excluded_subject_ids.is_empty() {
            eprintln!("  Subjects excluded entirely: {}", excl.excluded_subject_ids.join(", "));
        }
        if !excl.fired_ignore.is_empty() {
            eprintln!("  Fired ignore conditions:");
            for c in &excl.fired_ignore {
                eprintln!("    * {}", c);
            }
        }
        if !excl.fired_accept.is_empty() {
            eprintln!("  Fired accept conditions (failed):");
            for c in &excl.fired_accept {
                eprintln!("    * {}", c);
            }
        }
    }

    // Warnings
    if !result.warnings.is_empty() {
        eprintln!("\n--- Warnings ---");
        for w in &result.warnings {
            eprintln!("  * {}", w);
        }
    }

    eprintln!("{}\n", "=".repeat(60));
}

/// Render a concise, `psn::sumo`-style summary of a completed fit as a `String`
/// (unlike [`print_results`], which streams the full report to stderr):
/// convergence, objective, the parameter table with %RSE, key diagnostics and run
/// metadata. What `ferx summary <run.fitrx>` prints.
pub fn format_summary(result: &FitResult) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let bar = "=".repeat(60);

    let _ = writeln!(out, "{bar}");
    let _ = writeln!(out, "ferx run summary — {}", result.model_name);
    let _ = writeln!(out, "{bar}");

    // --- Run status ---
    if result.method_chain.len() > 1 {
        let chain: Vec<&str> = result.method_chain.iter().map(|m| m.label()).collect();
        let _ = writeln!(out, "Method:     {}", chain.join(" → "));
    } else {
        let _ = writeln!(out, "Method:     {}", result.method.label());
    }
    let _ = writeln!(out, "Converged:  {}", if result.converged { "YES" } else { "NO" });
    if let Some(line) = final_gradient_line(result) {
        let _ = writeln!(out, "{line}");
    }
    let _ = writeln!(out, "{}", status_line(result));
    let _ = writeln!(out, "Iterations: {}", result.n_iterations);
    let _ = writeln!(
        out,
        "Subjects: {}   Observations: {}   Parameters: {}",
        result.n_subjects, result.n_obs, result.n_parameters
    );

    // --- Objective function ---
    let _ = writeln!(out, "\n--- Objective Function ---");
    write_objective_lines(&mut out, result, "  ");
    write_prior_summary(&mut out, result);

    // NN weight thetas are excluded from the per-parameter table (they can
    // number in the hundreds); `print_results` skips them the same way.
    #[cfg(feature = "nn")]
    let nn_theta_indices: std::collections::HashSet<usize> = result
        .neural_networks
        .iter()
        .flat_map(|nn| nn.weights_offset..nn.weights_offset + nn.n_weights)
        .collect();
    #[cfg(not(feature = "nn"))]
    let nn_theta_indices: std::collections::HashSet<usize> = std::collections::HashSet::new();

    // #1064: large θ level blocks get their own compact section.
    let theta_blocks = compact_theta_blocks(&result.theta_names);
    let blocked_theta_indices: std::collections::HashSet<usize> =
        theta_blocks.iter().flat_map(|(_, r)| r.clone()).collect();

    // --- THETA ---
    let _ = writeln!(out, "\n--- THETA ---");
    if let Some(note) = standard_error_source_note(result) {
        let _ = writeln!(out, "  {note}");
    }
    let _ = writeln!(out, "  {:<16} {:>12} {:>12} {:>8}", "Parameter", "Estimate", "SE", "%RSE");
    for (i, name) in result.theta_names.iter().enumerate() {
        if nn_theta_indices.contains(&i) || blocked_theta_indices.contains(&i) {
            continue;
        }
        let est = result.theta[i];
        let (label, se_str, rse_str) = theta_row_cells(result, i, name);
        let _ = writeln!(
            out,
            "  {:<16} {:>12.6} {:>12} {:>8}{}",
            label,
            est,
            se_str,
            rse_str,
            theta_role_suffix(result, name)
        );
    }
    out.push_str(&format_theta_blocks_section(result, &theta_blocks, "  "));

    // --- OMEGA ---
    let n_eta = result.omega.nrows();
    if n_eta > 0 {
        let _ = writeln!(out, "\n--- OMEGA ---");
        // The console's rows verbatim (#1859), as the KAPPA section below
        // (#1657), so the two cannot drift.
        out.push_str(&format_omega_rows(result));
        // Off-diagonal correlations (block omega).
        for c in
            offdiag_corrs(&result.omega, result.omega_param_corr.as_ref(), &result.eta_names, "ETA")
        {
            let _ = writeln!(out, "  corr({}, {}) = {:.4}", c.name_i, c.name_j, c.corr);
        }
    }

    // --- KAPPA (IOV) --- the console's rows verbatim (#1657), so the two
    // cannot drift; includes the weighted-kappa line (#1031).
    if let Some(iov) = result.omega_iov.as_ref() {
        let _ = writeln!(out, "\n--- KAPPA (IOV) ---");
        out.push_str(&format_kappa_rows(result));
        // Off-diagonal correlations (block_kappa, #1667), in the OMEGA style
        // above and from the same matrix the console reads.
        for c in
            offdiag_corrs(iov, result.omega_iov_param_corr.as_ref(), &result.kappa_names, "KAPPA")
        {
            let _ = writeln!(out, "  corr({}, {}) = {:.4}", c.name_i, c.name_j, c.corr);
        }
    }

    // --- SIGMA ---
    let err_type = match result.error_model {
        ErrorModel::Additive => "additive",
        ErrorModel::Proportional => "proportional",
        ErrorModel::Combined => "combined",
        ErrorModel::LogCombined => "log_combined",
    };
    let _ = writeln!(out, "\n--- SIGMA ({}) ---", err_type);
    // The console's rows verbatim, as OMEGA and KAPPA above.
    out.push_str(&format_sigma_rows(result));
    out.push_str(&format_mixture_override_rows(result));

    // --- Diagnostics ---
    let _ = writeln!(out, "\n--- Diagnostics ---");
    let _ = writeln!(out, "  Covariance: {}", covariance_status_label(result));
    if let Some(cn) = result.cov_condition_number {
        // The estimator is named on the line above; repeat the token here because
        // a condition number is the figure most often copied out on its own, and
        // it means different things under `r`, `s` and `rsr` (#1382).
        match result.covariance_method {
            Some(m) => {
                let _ = writeln!(
                    out,
                    "  Condition number: {:.1}  (covariance_method = {})",
                    cn,
                    m.label()
                );
            }
            None => {
                let _ = writeln!(out, "  Condition number: {:.1}", cn);
            }
        }
    }
    if !result.shrinkage_eta.is_empty() {
        let parts: Vec<String> = result
            .shrinkage_eta
            .iter()
            .enumerate()
            .filter(|(_, sh)| sh.is_finite())
            .map(|(k, sh)| {
                let name = eta_name(result, k);
                format!("{} {:.1}%", name, sh * 100.0)
            })
            .collect();
        if !parts.is_empty() {
            let _ = writeln!(out, "  Eta shrinkage: {}", parts.join(", "));
        }
    }
    // Kappa shrinkage (#1667): pooled, then one self-naming line per occasion slot;
    // non-finite entries are dropped as for the ETAs.
    let kappa_parts = |sh: &[f64]| -> Vec<String> {
        sh.iter()
            .enumerate()
            .filter(|(_, sh)| sh.is_finite())
            .map(|(k, sh)| format!("{} {:.1}%", kappa_name(result, k), sh * 100.0))
            .collect()
    };
    // Pooled per κ: under nested levels over the groups of the κ's own level, which the
    // name then says (#1082 PR4).
    let pooled: Vec<String> = result
        .shrinkage_kappa
        .iter()
        .enumerate()
        .filter(|(_, sh)| sh.is_finite())
        .map(|(k, sh)| format!("{} {:.1}%", kappa_name_at_level(result, k), sh * 100.0))
        .collect();
    if !pooled.is_empty() {
        let _ = writeln!(out, "  Kappa shrinkage: {}", pooled.join(", "));
    }
    for (occ, sh) in result.shrinkage_kappa_by_occ.iter().enumerate() {
        let parts = kappa_parts(sh);
        if !parts.is_empty() {
            let _ =
                writeln!(out, "  Kappa shrinkage, occasion slot {}: {}", occ + 1, parts.join(", "));
        }
    }
    if result.shrinkage_eps.is_finite() {
        let _ = writeln!(out, "  EPS shrinkage: {:.1}%", result.shrinkage_eps * 100.0);
    }

    // --- Run info ---
    let _ = writeln!(out, "\n--- Run Info ---");
    let _ = writeln!(out, "  Wall time: {:.1}s", result.wall_time_secs);
    let _ = writeln!(out, "  ferx v{}", result.ferx_version);
    if !result.warnings.is_empty() {
        let _ = writeln!(out, "  Warnings: {}", result.warnings.len());
        for w in &result.warnings {
            let _ = writeln!(out, "    * {}", w);
        }
    }
    let _ = writeln!(out, "{bar}");

    out
}

/// Render a Markdown table comparing several `(label, fit)` runs side by side
/// (`ferx summary` with two or more bundles): run info (method, convergence,
/// OFV/AIC/BIC, ΔOFV vs the first run, runtime, sizes), then THETA / OMEGA / SIGMA
/// tables over the union of names (`—` marks an absent parameter).
pub fn format_comparison(runs: &[(String, &FitResult)]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    if runs.is_empty() {
        return out;
    }

    // Emit one Markdown table row: `| head | c0 | c1 | ... |`.
    fn row(out: &mut String, head: &str, cells: &[String]) {
        let mut line = format!("| {} |", head);
        for c in cells {
            let _ = write!(line, " {} |", c);
        }
        let _ = writeln!(out, "{}", line);
    }

    let labels: Vec<&str> = runs.iter().map(|(l, _)| l.as_str()).collect();
    let n = runs.len();

    // --- Header + run-info block ---
    row(&mut out, "Run", &labels.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    // Separator: one `---` per column, including the leading metric column.
    {
        let seps: Vec<String> = std::iter::repeat("---".to_string()).take(n).collect();
        row(&mut out, "---", &seps);
    }

    let method_label = |r: &FitResult| -> String {
        if r.method_chain.len() > 1 {
            r.method_chain.iter().map(|m| m.label()).collect::<Vec<_>>().join(" → ")
        } else {
            r.method.label().to_string()
        }
    };

    row(&mut out, "Model", &runs.iter().map(|(_, r)| r.model_name.clone()).collect::<Vec<_>>());
    row(&mut out, "Method", &runs.iter().map(|(_, r)| method_label(r)).collect::<Vec<_>>());
    row(
        &mut out,
        "Converged",
        &runs
            .iter()
            .map(|(_, r)| if r.converged { "yes".to_string() } else { "no".to_string() })
            .collect::<Vec<_>>(),
    );
    row(&mut out, "OFV", &runs.iter().map(|(_, r)| format!("{:.4}", r.ofv)).collect::<Vec<_>>());
    // ΔOFV relative to the first run (0 for the reference column).
    let ref_ofv = runs[0].1.ofv;
    row(
        &mut out,
        "ΔOFV",
        &runs.iter().map(|(_, r)| format!("{:+.4}", r.ofv - ref_ofv)).collect::<Vec<_>>(),
    );
    row(
        &mut out,
        "AIC",
        &runs
            .iter()
            .map(|(_, r)| r.aic.map_or("n/a".to_string(), |v| format!("{v:.4}")))
            .collect::<Vec<_>>(),
    );
    row(
        &mut out,
        "BIC",
        &runs
            .iter()
            .map(|(_, r)| r.bic.map_or("n/a".to_string(), |v| format!("{v:.4}")))
            .collect::<Vec<_>>(),
    );
    row(
        &mut out,
        "Runtime (s)",
        &runs.iter().map(|(_, r)| format!("{:.1}", r.wall_time_secs)).collect::<Vec<_>>(),
    );
    row(
        &mut out,
        "Iterations",
        &runs.iter().map(|(_, r)| r.n_iterations.to_string()).collect::<Vec<_>>(),
    );
    row(
        &mut out,
        "Subjects",
        &runs.iter().map(|(_, r)| r.n_subjects.to_string()).collect::<Vec<_>>(),
    );
    row(
        &mut out,
        "Observations",
        &runs.iter().map(|(_, r)| r.n_obs.to_string()).collect::<Vec<_>>(),
    );
    row(
        &mut out,
        "Parameters",
        &runs.iter().map(|(_, r)| r.n_parameters.to_string()).collect::<Vec<_>>(),
    );

    // --- Parameter estimate tables ---
    // Build the union of parameter names in first-seen order across runs.
    let union_names = |get: &dyn Fn(&FitResult) -> Vec<String>| -> Vec<String> {
        let mut seen = std::collections::HashSet::new();
        let mut names = Vec::new();
        for (_, r) in runs {
            for name in get(r) {
                if seen.insert(name.clone()) {
                    names.push(name);
                }
            }
        }
        names
    };

    // Estimate cell for parameter `name` in run `r`, `—` if the run lacks it.
    // `%RSE` is appended in parens when the θ row has one (#3241): not for a FIX or held
    // θ, a missing or non-finite SE, or an estimate at zero.
    let theta_cell = |r: &FitResult, name: &str| -> String {
        match r.theta_names.iter().position(|n| n == name) {
            None => "—".to_string(),
            Some(i) => {
                let row = theta_row(r, i);
                match row.rse() {
                    Some(rse) => format!("{:.4} ({:.1}%)", row.estimate, rse),
                    None => format!("{:.4}", row.estimate),
                }
            }
        }
    };

    let theta_names = union_names(&|r| r.theta_names.clone());
    if !theta_names.is_empty() {
        let _ = writeln!(out, "\n**THETA**\n");
        row(&mut out, "Parameter", &labels.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        let seps: Vec<String> = std::iter::repeat("---".to_string()).take(n).collect();
        row(&mut out, "---", &seps);
        for name in &theta_names {
            let cells: Vec<String> = runs.iter().map(|(_, r)| theta_cell(r, name)).collect();
            row(&mut out, name, &cells);
        }
    }

    let omega_names = union_names(&|r| r.eta_names.clone());
    if !omega_names.is_empty() {
        let _ = writeln!(out, "\n**OMEGA** (variances)\n");
        row(&mut out, "Parameter", &labels.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        let seps: Vec<String> = std::iter::repeat("---".to_string()).take(n).collect();
        row(&mut out, "---", &seps);
        for name in &omega_names {
            let cells: Vec<String> = runs
                .iter()
                .map(|(_, r)| match r.eta_names.iter().position(|nm| nm == name) {
                    Some(i) => format!("{:.4}", r.omega[(i, i)]),
                    None => "—".to_string(),
                })
                .collect();
            row(&mut out, name, &cells);
        }
    }

    let sigma_names = union_names(&|r| r.sigma_names.clone());
    if !sigma_names.is_empty() {
        let _ = writeln!(out, "\n**SIGMA**\n");
        row(&mut out, "Parameter", &labels.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        let seps: Vec<String> = std::iter::repeat("---".to_string()).take(n).collect();
        row(&mut out, "---", &seps);
        for name in &sigma_names {
            let cells: Vec<String> = runs
                .iter()
                .map(|(_, r)| match r.sigma_names.iter().position(|nm| nm == name) {
                    Some(i) => format!("{:.4}", r.sigma[i]),
                    None => "—".to_string(),
                })
                .collect();
            row(&mut out, name, &cells);
        }
    }

    out
}

/// Generate SDTAB-like output as vectors of (header, values) pairs.
///
/// The `ID` column is a best-effort number: the subject's ID parsed as `f64`, or its
/// 1-based position when the ID is not numeric. It is lossy for text IDs and for IDs
/// such as `1` / `1.0` / `001`. [`write_sdtab_csv`] writes the ID text from the data
/// instead (#3231).
pub fn sdtab(result: &FitResult, population: &Population) -> Vec<(String, Vec<f64>)> {
    sdtab_rows(result, population).0
}

/// [`sdtab`]'s columns, plus each row's 0-based index into `result.subjects`.
fn sdtab_rows(
    result: &FitResult, population: &Population,
) -> (Vec<(String, Vec<f64>)>, Vec<usize>) {
    let n_total: usize = result.subjects.iter().map(|s| s.ipred.len()).sum();

    let any_cens = result.subjects.iter().any(|s| s.cens.iter().any(|&c| c != 0));
    let any_occ = population
        .subjects
        .iter()
        .any(|s| !s.occasions.is_empty() || !s.endpoint_occasions.is_empty());
    // Discrete and TTE rows always carry their endpoint CMT, the only thing telling
    // them from Gaussian rows, so their presence forces the column on.
    #[cfg(feature = "survival")]
    let has_endpoint_rows =
        |s: &SubjectResult| !s.discrete_rows.is_empty() || !s.tte_rows.is_empty();
    #[cfg(not(feature = "survival"))]
    let has_endpoint_rows = |s: &SubjectResult| !s.discrete_rows.is_empty();
    let any_discrete = result.subjects.iter().any(has_endpoint_rows);
    let any_multicmt =
        any_discrete || population.subjects.iter().any(|s| s.obs_cmts.iter().any(|&c| c != 1));
    // `ROW` (#3591): written when some row knows its data-file row, so a population built
    // in memory keeps the table it had.
    #[cfg(feature = "survival")]
    let tte_has_row = |s: &SubjectResult| s.tte_rows.iter().any(|r| r.row.is_some());
    #[cfg(not(feature = "survival"))]
    let tte_has_row = |_: &SubjectResult| false;
    let any_row = population.subjects.iter().any(|s| !s.obs_rows.is_empty())
        || result
            .subjects
            .iter()
            .any(|s| s.discrete_rows.iter().any(|r| r.row.is_some()) || tte_has_row(s));

    let mut ids = Vec::with_capacity(n_total);
    let mut row_subject = Vec::with_capacity(n_total);
    let mut row_col = Vec::with_capacity(n_total);
    let mut times = Vec::with_capacity(n_total);
    let mut dvs = Vec::with_capacity(n_total);
    let mut cens_col = Vec::with_capacity(n_total);
    let mut occ_col = Vec::with_capacity(n_total);
    let mut cmt_col = Vec::with_capacity(n_total);
    let mut preds = Vec::with_capacity(n_total);
    let mut ipreds = Vec::with_capacity(n_total);
    let mut cwres_vec = Vec::with_capacity(n_total);
    let mut iwres_vec = Vec::with_capacity(n_total);
    let mut npde_vec = Vec::with_capacity(n_total);
    let mut npd_vec = Vec::with_capacity(n_total);
    let mut epred_vec = Vec::with_capacity(n_total);
    let mut pwres_vec = Vec::with_capacity(n_total);
    let mut ebe_ofv_col = Vec::with_capacity(n_total);
    let mut n_obs_col = Vec::with_capacity(n_total);
    // NPDE/NPD are only computed when `[fit_options] npde_nsim > 0`; emit the
    // columns only when at least one subject carries them.
    let any_npde = result.subjects.iter().any(|s| !s.npde.is_empty() || !s.npd.is_empty());
    // A scored time-to-event record (#1889) needs the columns too: on a TTE-only fit
    // no subject has a Gaussian vector to switch them on.
    #[cfg(feature = "survival")]
    let any_npde = any_npde || crate::types::any_tte_npde(&result.subjects);

    // Mixture (#977): emit MIXEST + PMIX_1..PMIX_K only for a mixture fit. `K` is
    // the posterior-vector length (identical across subjects for a given model).
    let n_mix_classes =
        result.subjects.iter().find_map(|s| s.pmix.as_ref().map(|p| p.len())).unwrap_or(0);
    let any_mixture = n_mix_classes > 0;
    let mut mixest_col = Vec::with_capacity(n_total);
    // The generating class of a `--simulate` population (#2372). An `[output] MIXNUM`
    // on a `[mixture]` model (#2784) replaces this column rather than duplicating it.
    let any_mixnum = population.subjects.iter().any(|s| s.simulated_mixnum.is_some())
        && !mixnum_requested(result);
    let mut mixnum_col = Vec::with_capacity(n_total);
    let mut pmix_cols: Vec<Vec<f64>> = vec![Vec::with_capacity(n_total); n_mix_classes];

    for (si, sr) in result.subjects.iter().enumerate() {
        let subj = &population.subjects[si];
        for j in 0..sr.ipred.len() {
            ids.push(sr.id.parse::<f64>().unwrap_or(si as f64 + 1.0));
            row_subject.push(si);
            row_col.push(row_cell(subj.obs_row(j)));
            // Raw data TIME (joins back to the input CSV and covtab); falls back to
            // `obs_times` for in-memory subjects.
            times.push(subj.readout_time(j));
            dvs.push(subj.observations[j]);
            cens_col.push(sr.cens.get(j).copied().unwrap_or(0) as f64);
            // An unlabelled observation reads κ = 0, not occasion 0's (#3271): missing.
            occ_col.push(crate::pk::obs_row_occasion(subj, j).map_or(f64::NAN, f64::from));
            cmt_col.push(subj.obs_cmt(j) as f64);
            preds.push(sr.pred[j]);
            ipreds.push(sr.ipred[j]);
            cwres_vec.push(sr.cwres[j]);
            iwres_vec.push(sr.iwres[j]);
            if any_npde {
                npde_vec.push(sr.npde.get(j).copied().unwrap_or(f64::NAN));
                npd_vec.push(sr.npd.get(j).copied().unwrap_or(f64::NAN));
                epred_vec.push(sr.epred.get(j).copied().unwrap_or(f64::NAN));
                pwres_vec.push(sr.pwres.get(j).copied().unwrap_or(f64::NAN));
            }
            ebe_ofv_col.push(sr.ofv_contribution);
            n_obs_col.push(sr.n_obs as f64);
            if any_mixnum {
                mixnum_col.push(subj.simulated_mixnum.map_or(f64::NAN, |k| k as f64));
            }
            if any_mixture {
                // Subject-level scalars repeated across the subject's obs rows.
                mixest_col.push(sr.mixest.map(|c| c as f64).unwrap_or(f64::NAN));
                for (k, col) in pmix_cols.iter_mut().enumerate() {
                    let p = sr.pmix.as_ref().and_then(|v| v.get(k)).copied();
                    col.push(p.unwrap_or(f64::NAN));
                }
            }
        }
    }

    let mut cols = vec![("ID".to_string(), ids)];
    if any_row {
        cols.push((ROW_COLUMN.to_string(), row_col));
    }
    cols.extend([("TIME".to_string(), times), ("DV".to_string(), dvs)]);
    if any_cens {
        cols.push(("CENS".to_string(), cens_col));
    }
    if any_occ {
        cols.push(("OCC".to_string(), occ_col));
    }
    if any_multicmt {
        cols.push(("CMT".to_string(), cmt_col));
    }
    cols.extend([
        ("PRED".to_string(), preds),
        ("IPRED".to_string(), ipreds),
        ("CWRES".to_string(), cwres_vec),
        ("IWRES".to_string(), iwres_vec),
    ]);
    if any_npde {
        cols.push(("NPDE".to_string(), npde_vec));
        cols.push(("NPD".to_string(), npd_vec));
        // EPRED / PWRES come out of the same simulation (#2871). `EWRES` is the
        // NONMEM name for the same residual, written as a second column so a ported
        // `$TABLE ... EWRES` post-processing script finds it under either name.
        cols.push(("EPRED".to_string(), epred_vec));
        cols.push(("EWRES".to_string(), pwres_vec.clone()));
        cols.push(("PWRES".to_string(), pwres_vec));
    }
    cols.extend([("EBE_OFV".to_string(), ebe_ofv_col), ("N_OBS".to_string(), n_obs_col)]);
    if any_mixnum {
        // The class the row was simulated under, NONMEM's `MIXNUM` in a `$SIMULATION`
        // table; MIXEST beside it is the class the fit assigns.
        cols.push(("MIXNUM".to_string(), mixnum_col));
    }
    if any_mixture {
        // MIXEST (most-probable class) then PMIX_1..PMIX_K (posterior weights),
        // mirroring the NONMEM `MIXEST` / per-class probability table layout.
        cols.push(("MIXEST".to_string(), mixest_col));
        for (k, col) in pmix_cols.into_iter().enumerate() {
            cols.push((format!("PMIX_{}", k + 1), col));
        }
    }

    // Nested levels (#1082): one column per kappa holding the κ̂ of the row's own
    // group at that level (per-row, unlike η), found by the row's labels in
    // `LevelKappaEbes::columns`. NaN when the labels name no group of the fit.
    for level in &result.ebe_kappas_by_level {
        for (k, name) in level.kappa_names.iter().enumerate() {
            let mut col = Vec::with_capacity(n_total);
            for (si, sr) in result.subjects.iter().enumerate() {
                let subj = &population.subjects[si];
                let groups = level.groups.get(si).map(Vec::as_slice).unwrap_or(&[]);
                for j in 0..sr.ipred.len() {
                    let cov = subj.obs_cov(j);
                    let labels: Option<Vec<u64>> =
                        level.columns.iter().map(|c| cov.get(c).map(|v| v.to_bits())).collect();
                    let v = labels
                        .and_then(|l| {
                            groups.iter().find(|g| {
                                g.labels.iter().map(|v| v.to_bits()).eq(l.iter().copied())
                            })
                        })
                        .and_then(|g| g.kappa.get(k).copied())
                        .unwrap_or(f64::NAN);
                    col.push(v);
                }
            }
            cols.push((name.clone(), col));
        }
    }

    // sdtab intentionally emits no ETA columns (see
    // tests/map_estimates_outputs.rs::sdtab_omits_eta_columns_after_fit).

    // TAFD, per reset-occasion (`occasion_first_dose_time`), so stacked occasions
    // each restart it; offset-invariant on the internal clock.
    {
        let vals: Vec<f64> = result
            .subjects
            .iter()
            .zip(population.subjects.iter())
            .flat_map(|(_sr, subj)| subj.obs_times.iter().map(move |&t| subj.sdtab_tafd_at(t)))
            .collect();
        cols.push(("TAFD".to_string(), vals));
    }

    // TAD — mandatory, SS-aware. When compute_extra_output_columns has run
    // (lagtime models or models with [derived]/[output] blocks), per_obs_tad
    // already reflects the individual lagtime; fall back to lagtime=0 otherwise.
    {
        let vals: Vec<f64> = result
            .subjects
            .iter()
            .zip(population.subjects.iter())
            .flat_map(|(sr, subj)| {
                (0..sr.ipred.len()).map(|j| {
                    if !sr.per_obs_tad.is_empty() {
                        return sr.per_obs_tad[j];
                    }
                    // Data-derived TAD under NONMEM's record order (a dose at the
                    // observation's TIME counts). The `[error_model]` `TAD` built-in
                    // differs — see `Subject::time_after_dose` (#1182).
                    subj.time_after_dose_at_or_before(j)
                })
            })
            .collect();
        cols.push(("TAD".to_string(), vals));
    }

    // extra_columns from [derived] and [output] blocks.
    if let Some(first_with_extra) = result.subjects.iter().find(|sr| !sr.extra_columns.is_empty()) {
        let extra_names: Vec<String> =
            first_with_extra.extra_columns.iter().map(|(n, _)| n.clone()).collect();
        for col_name in &extra_names {
            let vals: Vec<f64> = result
                .subjects
                .iter()
                .flat_map(|sr| {
                    sr.extra_columns
                        .iter()
                        .find(|(n, _)| n == col_name)
                        .map(|(_, v)| v.as_slice())
                        .unwrap_or(&[])
                        .to_vec()
                })
                .collect();
            cols.push((col_name.clone(), vals));
        }
    }

    append_discrete_rows(&mut cols, &mut row_subject, result, population);
    #[cfg(feature = "survival")]
    append_tte_rows(&mut cols, &mut row_subject, result, population);

    // One entry per row: an over-long map would give later blocks stale subjects.
    debug_assert_eq!(row_subject.len(), cols[0].1.len(), "sdtab row→subject map length");
    (cols, row_subject)
}

/// The sdtab column holding each row's 1-based data-file row (#3591), the key a row joins
/// back to its data record on.
pub const ROW_COLUMN: &str = "ROW";

/// A `ROW` cell: the row number, or NaN (an empty cell) when the row has none.
fn row_cell(row: Option<usize>) -> f64 {
    row.map_or(f64::NAN, |r| r as f64)
}

/// Whether `[output]` asked for `MIXNUM` on a `[mixture]` model (#2784), written by
/// `compute_extra_output_columns` as an extra column of that name.
fn mixnum_requested(result: &FitResult) -> bool {
    result.subjects.iter().any(|sr| sr.extra_columns.iter().any(|(n, _)| n == "MIXNUM"))
}

/// The `MIXNUM` cell of subject `si`'s non-Gaussian rows: its simulated class
/// (#2372), else its fitted `MIXEST` when requested (#2784).
fn subject_mixnum(result: &FitResult, population: &Population, si: usize, requested: bool) -> f64 {
    let simulated = population.subjects[si].simulated_mixnum;
    let fitted = requested.then(|| result.subjects[si].mixest).flatten();
    simulated.or(fitted).map_or(f64::NAN, |k| k as f64)
}

/// Append one sdtab row per discrete (binary) observation record, after the
/// Gaussian rows (§8.8.5). Extends **whatever columns exist** in one place (each
/// column is built by its own pass), filling known ones and NaN (blank) elsewhere,
/// so new columns stay correct by default. `CWRES` is blank (no Gaussian residual
/// variance); `IWRES` carries the Pearson residual.
fn append_discrete_rows(
    cols: &mut [(String, Vec<f64>)], row_subject: &mut Vec<usize>, result: &FitResult,
    population: &Population,
) {
    let n_discrete: usize = result.subjects.iter().map(|s| s.discrete_rows.len()).sum();
    if n_discrete == 0 {
        return;
    }
    let mixnum_requested = mixnum_requested(result);
    // Each row's own record's label, as a Gaussian sample's (#3586).
    let occ: Vec<Vec<f64>> = result
        .subjects
        .iter()
        .zip(&population.subjects)
        .map(|(sr, subj)| {
            subj.endpoint_occasion_cells(
                sr.discrete_rows.iter().map(|r| (r.cmt, r.model_time, r.row)),
            )
        })
        .collect();
    for (name, values) in cols.iter_mut() {
        for (si, sr) in result.subjects.iter().enumerate() {
            let subj = &population.subjects[si];
            for (k, row) in sr.discrete_rows.iter().enumerate() {
                values.push(match name.as_str() {
                    // The ID column exists exactly once (`ID` is in `OUTPUT_MANDATORY`,
                    // so `[output]` cannot echo it, and `DERIVED_BUILTIN_NAMES` refuses
                    // a `[derived] ID`), so this records each row once.
                    "ID" => {
                        row_subject.push(si);
                        sr.id.parse::<f64>().unwrap_or(si as f64 + 1.0)
                    }
                    ROW_COLUMN => row_cell(row.row),
                    "TIME" => row.time,
                    "DV" => row.dv,
                    "CMT" => row.cmt as f64,
                    "PRED" => row.pred,
                    "IPRED" => row.ipred,
                    "IWRES" => row.iwres,
                    "EBE_OFV" => sr.ofv_contribution,
                    // A subject-level scalar, like EBE_OFV: the class the record was
                    // simulated under (#2372), or the fitted one under `[output]
                    // MIXNUM` (#2784).
                    "MIXNUM" => subject_mixnum(result, population, si, mixnum_requested),
                    // Blank: `SubjectResult::n_obs` counts Gaussian observations only.
                    "N_OBS" => f64::NAN,
                    // The Gaussian row's engines at the row's engine time, which carries
                    // the record-order tie (#2568): a Gaussian sample at the same record
                    // position reads the same cell (#3586).
                    "TAFD" => subj.sdtab_tafd_at(row.model_time),
                    "TAD" => match sr.per_discrete_tad.get(k) {
                        Some(&tad) => tad,
                        None => subj.sdtab_tad_at(row.model_time),
                    },
                    "OCC" => occ[si][k],
                    // CWRES, CENS, NPDE, NPD and any [derived] / [output] column:
                    // undefined for a discrete record → blank cell.
                    _ => f64::NAN,
                });
            }
        }
    }
}

/// The four per-record time-to-event residual columns (#901), in sdtab order. The
/// `.fitrx` bundle's `predictions_tte.csv` (#911) reads its header from this list, so the
/// sdtab and the bundle name the same columns.
#[cfg(feature = "survival")]
pub const TTE_RESIDUAL_COLUMNS: [&str; 4] = ["COXSNELL", "MARTINGALE", "DEVIANCE", "PIT"];

/// Append one sdtab row per time-to-event record, after the Gaussian and discrete
/// rows (#901), grouped by family so per-family splitting (ferx-r) keeps working.
///
/// Creates `COXSNELL`, `MARTINGALE`, `DEVIANCE` and `PIT` only when some subject has
/// a TTE row. Other columns are extended as in [`append_discrete_rows`]: `ID`,
/// `TIME`, `DV` (event indicator), `CMT`, `EBE_OFV`, `MIXNUM` carry values, the rest
/// is blank.
#[cfg(feature = "survival")]
fn append_tte_rows(
    cols: &mut Vec<(String, Vec<f64>)>, row_subject: &mut Vec<usize>, result: &FitResult,
    population: &Population,
) {
    let n_tte: usize = result.subjects.iter().map(|s| s.tte_rows.len()).sum();
    if n_tte == 0 {
        return;
    }
    let mixnum_requested = mixnum_requested(result);
    let n_before = cols.first().map_or(0, |(_, v)| v.len());
    for name in TTE_RESIDUAL_COLUMNS {
        cols.push((name.to_string(), vec![f64::NAN; n_before]));
    }
    // Each row's own record's label, as a Gaussian sample's (#3586).
    let occ: Vec<Vec<f64>> = result
        .subjects
        .iter()
        .zip(&population.subjects)
        .map(|(sr, subj)| {
            subj.endpoint_occasion_cells(sr.tte_rows.iter().map(|r| (r.cmt, r.model_time, r.row)))
        })
        .collect();
    for (name, values) in cols.iter_mut() {
        for (si, sr) in result.subjects.iter().enumerate() {
            let subj = &population.subjects[si];
            for (k, row) in sr.tte_rows.iter().enumerate() {
                values.push(match name.as_str() {
                    // The ID column exists exactly once (`ID` is in `OUTPUT_MANDATORY`,
                    // so `[output]` cannot echo it, and `DERIVED_BUILTIN_NAMES` refuses
                    // a `[derived] ID`), so this records each row once.
                    "ID" => {
                        row_subject.push(si);
                        sr.id.parse::<f64>().unwrap_or(si as f64 + 1.0)
                    }
                    ROW_COLUMN => row_cell(row.row),
                    "TIME" => row.time,
                    "DV" => row.dv,
                    "CMT" => row.cmt as f64,
                    "EBE_OFV" => sr.ofv_contribution,
                    "MIXNUM" => subject_mixnum(result, population, si, mixnum_requested),
                    "COXSNELL" => row.coxsnell,
                    "MARTINGALE" => row.martingale,
                    "DEVIANCE" => row.deviance,
                    "PIT" => row.pit,
                    // One score, both columns: NPDE = NPD for a single event (#1889).
                    // `EPRED` / `EWRES` / `PWRES` stay blank.
                    "NPDE" | "NPD" => row.npde,
                    // As on a discrete row (#3586).
                    "TAFD" => subj.sdtab_tafd_at(row.model_time),
                    "TAD" => match sr.per_tte_tad.get(k) {
                        Some(&tad) => tad,
                        None => subj.sdtab_tad_at(row.model_time),
                    },
                    "OCC" => occ[si][k],
                    // N_OBS counts Gaussian observations only (see append_discrete_rows).
                    _ => f64::NAN,
                });
            }
        }
    }
}

/// Escape a field for a comma-delimited output file.
pub fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') {
        let escaped = s.replace('"', "\"\"");
        format!("\"{}\"", escaped)
    } else {
        s.to_string()
    }
}

/// Write SDTAB as a CSV file.
pub fn write_sdtab_csv(
    result: &FitResult, population: &Population, path: &str,
) -> Result<(), String> {
    // A `.fitrx` bundle carries TTE (#911) and discrete (#2695) rows; one written
    // before #911 has none, and writing its table would silently miss every event
    // row, so refuse. "No subject carries a TTE row" stands in for "no TTE entry":
    // a fit of a TTE model always has rows (`E_ENDPOINT_NO_RECORDS`).
    #[cfg(feature = "survival")]
    if result.restored_from_checkpoint {
        if let Some(msg) = result
            .model_text
            .as_deref()
            .and_then(|src| crate::parser::model_parser::parse_full_model(src).ok())
            .and_then(|parsed| restored_sdtab_refusal(&parsed.model, result))
        {
            return Err(msg);
        }
    }

    let (cols, row_subject) = sdtab_rows(result, population);
    if cols.is_empty() {
        return Err("No data to write".to_string());
    }

    let n_rows = cols[0].1.len();
    let mut f =
        std::fs::File::create(path).map_err(|e| format!("Failed to create {}: {}", path, e))?;

    use std::io::Write;

    // Header
    let header: Vec<&str> = cols.iter().map(|(name, _)| name.as_str()).collect();
    writeln!(f, "{}", header.join(",")).map_err(|e| e.to_string())?;

    // Any non-finite value is written as an empty cell. Broader than `fmt_num`
    // (which blanks only NaN), so switching to it would change derived columns.
    // The ID cell is the subject's ID text, verbatim (#3231): the numeric column
    // merges `1` / `1.0` / `001` and turns text IDs into positions.
    for row in 0..n_rows {
        let vals: Vec<String> = cols
            .iter()
            .map(|(name, values)| {
                let v = values[row];
                if name == "ID" {
                    csv_escape(&result.subjects[row_subject[row]].id)
                } else if !v.is_finite() {
                    String::new()
                } else if name == ROW_COLUMN {
                    // A row number, written exactly so it joins as an integer (#3591).
                    format!("{v:.0}")
                } else {
                    format!("{:.6}", v)
                }
            })
            .collect();
        writeln!(f, "{}", vals.join(",")).map_err(|e| e.to_string())?;
    }

    Ok(())
}

/// Why the restored fit cannot write sdtab, or `None`: the model declares a TTE
/// endpoint but no subject has a TTE row (a pre-#911 `.fitrx`).
#[cfg(feature = "survival")]
fn restored_sdtab_refusal(
    model: &crate::types::CompiledModel, result: &FitResult,
) -> Option<String> {
    let has_rows = result.subjects.iter().any(|s| !s.tte_rows.is_empty());
    (model.has_tte() && !has_rows).then(|| {
        "refusing to write sdtab: this fit was restored from a `.fitrx` bundle written \
         before time-to-event rows were bundled, and the model declares a time-to-event \
         endpoint, so the table would be silently missing those rows. \
         Re-run the fit to write sdtab, or, if the live fit is still in hand, save it again \
         with a current ferx (#911)."
            .to_string()
    })
}

/// Write the covariate table (`[covariates]`) as CSV: `ID, TIME, EVID, USED,
/// <declared covariates...>`, one row per input record, `NaN` as empty cells, IDs
/// escaped by the `csv` writer. `USED` is 1 for a record the fit used, 0 for one
/// `[data_selection]` removed (#3369).
pub fn write_covtab_csv(table: &crate::types::CovariateTable, path: &str) -> Result<(), String> {
    let mut wtr = csv::WriterBuilder::new()
        .from_path(path)
        .map_err(|e| format!("Failed to create {}: {}", path, e))?;

    let mut header: Vec<String> = vec!["ID".into(), "TIME".into(), "EVID".into(), "USED".into()];
    header.extend(table.names.iter().cloned());
    wtr.write_record(&header).map_err(|e| e.to_string())?;

    for row in &table.rows {
        let mut rec: Vec<String> = Vec::with_capacity(4 + row.values.len());
        rec.push(row.id.clone());
        rec.push(fmt_num(row.time));
        rec.push(row.evid.to_string());
        rec.push(u8::from(row.used).to_string());
        rec.extend(row.values.iter().map(|&v| fmt_num(v)));
        wtr.write_record(&rec).map_err(|e| e.to_string())?;
    }

    wtr.flush().map_err(|e| e.to_string())?;
    Ok(())
}

/// Write the SAEM conditional-distribution summary (`saem_conddist = true`, #257)
/// as long-format CSV: `ID, ETA, COND_MEAN, COND_SD, COND_MODE` (MCMC mean / SD of
/// `p(η_i | y_i; θ̂)` beside the EBE), the analogue of saemix's `cond.mean.phi`.
/// `Err` without conditional-distribution results.
pub fn write_conddist_csv(result: &FitResult, path: &str) -> Result<(), String> {
    let cd = result
        .cond_dist
        .as_ref()
        .ok_or("fit has no conditional-distribution results (saem_conddist was not enabled)")?;

    let mut wtr = csv::WriterBuilder::new()
        .from_path(path)
        .map_err(|e| format!("Failed to create {}: {}", path, e))?;
    wtr.write_record(["ID", "ETA", "COND_MEAN", "COND_SD", "COND_MODE"])
        .map_err(|e| e.to_string())?;

    // On the effect scale, as the conditional mean and SD are (#2669).
    let effects = eta_effects(result);
    for (i, subj) in result.subjects.iter().enumerate() {
        let mean_i = cd.cond_mean.get(i);
        let sd_i = cd.cond_sd.get(i);
        for (j, eta_name) in result.eta_names.iter().enumerate() {
            let mean = mean_i.and_then(|m| m.get(j)).copied().unwrap_or(f64::NAN);
            let sd = sd_i.and_then(|s| s.get(j)).copied().unwrap_or(f64::NAN);
            // The conditional mode is the EBE already on the subject result: the effect at
            // the latent mode for a `density` ETA.
            let mode = effects.get(i).and_then(|e| e.get(j)).copied().unwrap_or(f64::NAN);
            wtr.write_record([
                subj.id.clone(),
                eta_name.clone(),
                fmt_num(mean),
                fmt_num(sd),
                fmt_num(mode),
            ])
            .map_err(|e| e.to_string())?;
        }
    }

    wtr.flush().map_err(|e| e.to_string())?;
    Ok(())
}

/// Write retained conditional-distribution draws as wide CSV:
/// `ID, SAMPLE, <eta_names...>` (Monolix's `simulatedRandomEffects.txt`). `Err`
/// if none were retained.
pub fn write_conddist_samples_csv(result: &FitResult, path: &str) -> Result<(), String> {
    let cd = result
        .cond_dist
        .as_ref()
        .ok_or("fit has no conditional-distribution results (saem_conddist was not enabled)")?;
    if cd.samples.iter().all(|s| s.is_empty()) {
        return Err(
            "no conditional-distribution draws retained (saem_conddist_keep_samples was false)"
                .to_string(),
        );
    }

    let mut wtr = csv::WriterBuilder::new()
        .from_path(path)
        .map_err(|e| format!("Failed to create {}: {}", path, e))?;
    let mut header: Vec<String> = vec!["ID".into(), "SAMPLE".into()];
    header.extend(result.eta_names.iter().cloned());
    wtr.write_record(&header).map_err(|e| e.to_string())?;

    for (i, subj) in result.subjects.iter().enumerate() {
        let Some(draws) = cd.samples.get(i) else {
            continue;
        };
        for (s, draw) in draws.iter().enumerate() {
            let mut rec: Vec<String> = Vec::with_capacity(2 + draw.len());
            rec.push(subj.id.clone());
            rec.push((s + 1).to_string());
            rec.extend(draw.iter().map(|&v| fmt_num(v)));
            wtr.write_record(&rec).map_err(|e| e.to_string())?;
        }
    }

    wtr.flush().map_err(|e| e.to_string())?;
    Ok(())
}

/// Emit the conditional-distribution CSVs (#257), returning status / warning
/// lines to print. Empty when the pass was off; otherwise writes
/// `{model}-conddist.csv`, plus `{model}-conddist-samples.csv` when draws were
/// retained, surfacing write errors.
pub fn write_conddist_outputs(result: &FitResult, model_name: &str) -> Vec<String> {
    let mut messages = Vec::new();
    let Some(cd) = result.cond_dist.as_ref() else {
        return messages;
    };

    let cd_path = format!("{}-conddist.csv", model_name);
    match write_conddist_csv(result, &cd_path) {
        Ok(()) => messages.push(format!("Conditional distribution written to {}", cd_path)),
        Err(e) => messages.push(format!("Warning: failed to write conddist: {}", e)),
    }

    // Raw draws — only write when samples were retained; skip quietly otherwise.
    if !cd.samples.iter().all(|s| s.is_empty()) {
        let samples_path = format!("{}-conddist-samples.csv", model_name);
        match write_conddist_samples_csv(result, &samples_path) {
            Ok(()) => {
                messages.push(format!("Conditional-distribution draws written to {}", samples_path))
            }
            Err(e) => messages.push(format!("Warning: failed to write conddist draws: {}", e)),
        }
    }

    messages
}

/// Write `{model_name}-seqmap.csv` for a SEQMAP fit (`FitResult::seqmap`); a no-op
/// returning no message for every other fit. Returns the status lines to print.
pub fn write_seqmap_outputs(result: &FitResult, model_name: &str) -> Vec<String> {
    let Some(sm) = result.seqmap.as_ref() else {
        return Vec::new();
    };
    let path = format!("{}-seqmap.csv", model_name);
    vec![match write_seqmap_csv(sm, &result.eta_names, &path) {
        Ok(()) => format!("Sequential forecasts written to {}", path),
        Err(e) => format!("Warning: failed to write seqmap table: {}", e),
    }]
}

/// One row per observation: `ID, TIME, DV, GROUP, FORECAST_IPRED, OFV_TERM`, then the
/// `η̂_<k` of the row's group (one column per `eta_names` entry, named as declared).
/// `GROUP = 1` is the a-priori forecast, whose ETAs are zero.
pub(crate) fn write_seqmap_csv(
    sm: &crate::types::SeqMapResult, eta_names: &[String], path: &str,
) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut header = vec![
        "ID".to_string(),
        "TIME".into(),
        "DV".into(),
        "GROUP".into(),
        "FORECAST_IPRED".into(),
        "OFV_TERM".into(),
    ];
    header.extend(eta_names.iter().cloned());
    writeln!(f, "{}", header.join(","))?;
    for s in &sm.subjects {
        for j in 0..s.obs_time.len() {
            let g = s.group[j];
            let mut row = vec![
                s.id.clone(),
                fmt_num(s.obs_time[j]),
                fmt_num(s.dv[j]),
                g.to_string(),
                fmt_num(s.forecast_ipred[j]),
                fmt_num(s.ofv_term[j]),
            ];
            let eta = g.checked_sub(1).and_then(|k| s.group_etas.get(k));
            row.extend(
                (0..eta_names.len())
                    .map(|e| fmt_num(eta.and_then(|v| v.get(e)).copied().unwrap_or(f64::NAN))),
            );
            writeln!(f, "{}", row.join(","))?;
        }
    }
    f.flush()
}

/// Format a numeric cell for CSV output: NaN → empty (missing), else 6 dp.
///
/// Shared with `io::fitrx` (via its `fmt_f64` wrapper) so bundle CSVs and sdtab
/// covariate/conddist CSVs format floats identically. NOTE: `write_sdtab_csv`
/// deliberately does *not* use this — it blanks on `!is_finite()` (also ±Inf),
/// a documented divergence.
pub fn fmt_num(v: f64) -> String {
    if v.is_nan() {
        String::new()
    } else {
        format!("{:.6}", v)
    }
}

/// Format a covariance matrix entry in YAML 1.1-compatible scientific notation.
///
/// Rust's `{:.6e}` omits the `+` sign on non-negative exponents (e.g. `1.0` →
/// `"1.000000e0"`), which YAML 1.1 parsers (R yaml, PyYAML) reject as a float
/// and read back as a string.  This helper always emits an explicit sign:
/// `"1.000000e+0"`, `"1.234567e-4"`, etc.
fn fmt_cov_entry(v: f64) -> String {
    let s = format!("{:.6e}", v);
    // Insert '+' before a bare non-negative exponent, e.g. "e0" → "e+0".
    if let Some(pos) = s.find('e') {
        let exp = &s[pos + 1..];
        if !exp.starts_with('-') {
            return format!("{}e+{}", &s[..pos], exp);
        }
    }
    s
}

/// Whether the fit's Ω and κ blocks are packed as diagonals or full Cholesky
/// lower triangles, as `(omega_diagonal, kappa_diagonal)`.
///
/// Read from `FitResult::omega_is_diagonal` / `kappa_is_diagonal` when the
/// fit recorded them (#1177). A bundle saved before that, or a hand-built
/// result, falls back to inferring the layout from the size `n` of a
/// packed-space matrix on the result (its covariance matrix) — the count of
/// coordinates left after θ, σ, the trailing mixture overrides and the
/// `block_sigma` correlations (`trailing_packed_count`, #2833) — which is a
/// guess: when `n_eta == n_kappa > 1` with exactly one of the two a block, both
/// assignments give the same count and the block is assumed to be Ω. Labels
/// only; nothing that gates a candidate reads the inferred layout.
pub fn packed_layout(result: &FitResult, n: usize) -> (bool, bool) {
    if let Some(od) = result.omega_is_diagonal {
        let kd = result.kappa_is_diagonal.unwrap_or(result.kappa_names.len() <= 1);
        return (od, kd);
    }
    let n_theta = result.theta_names.len();
    let n_eta = result.omega.nrows();
    let n_sigma = result.sigma_names.len();
    let n_kappa = result.kappa_names.len();

    let n_omega_diag = n_eta;
    let n_omega_full = crate::estimation::parameterization::omega_packed_len(n_eta, false);
    let n_kappa_diag = n_kappa;
    // `omega_packed_len(0, false) == 0`, so this covers the no-IOV case too.
    let n_kappa_full = crate::estimation::parameterization::omega_packed_len(n_kappa, false);
    let n_remaining = n.saturating_sub(n_theta + n_sigma + trailing_packed_count(result));

    // Try all four diagonal/block combinations; take the first match.
    //
    // Known ambiguity: when n_eta == n_kappa > 1 and the two structures differ
    // (one diagonal, one full-block), both (false, true) and (true, false)
    // yield the same n_remaining and the code always picks (false, true) —
    // full-block omega + diagonal kappa.  In that rare case the packed names
    // will be wrong for the minority of models where kappa is full-block while
    // omega is diagonal.  A proper fix requires storing `omega_is_block` /
    // `kappa_is_block` on `FitResult` so the output layer doesn't have to
    // infer the structure.
    let combos = [
        (true, true, n_omega_diag + n_kappa_diag),
        (false, true, n_omega_full + n_kappa_diag),
        (true, false, n_omega_diag + n_kappa_full),
        (false, false, n_omega_full + n_kappa_full),
    ];
    combos
        .iter()
        .find(|(_, _, size)| *size == n_remaining)
        .map(|(od, kd, _)| (*od, *kd))
        .unwrap_or((n_eta <= 1, n_kappa <= 1))
}

/// The packed coordinates after Ω_IOV (#2833): one per `[mixture]` override — counted from
/// its recorded values, else its descriptors — and one per `block_sigma` correlation.
fn trailing_packed_count(result: &FitResult) -> usize {
    let n_overrides =
        result.mixture_overrides.as_ref().map_or(result.mixture_override_params.len(), Vec::len);
    n_overrides + result.residual_correlations.len()
}

/// Build the ordered parameter name list that matches `pack_params` layout:
/// `[theta..., omega_packed..., sigma..., kappa_packed..., mixture overrides...,
/// block_sigma correlations...]`.
///
/// A mixture override is named from [`FitResult::mixture_override_params`] (#2833): an Ω
/// override packs `ln L_ee` like a base diagonal, so `log_chol_{name}`; a σ override packs
/// `ln σ` like a base σ, so its bare name (`EPS_MIX2`). A `block_sigma` correlation follows,
/// as `EPS_A~EPS_B` (the trace's [`crate::estimation::parameterization::coordinate_names`]
/// spelling). A result that records override values but no descriptors (a hand-built one,
/// or a bundle written before the field) leaves those rows and every one after them to the
/// `param_N` padding, since it cannot say which is which.
///
/// For a diagonal omega/kappa each entry is `log_chol_{eta_name}` — the packed
/// value is `log(L_ii)` where `omega = L Lᵀ` (Cholesky diagonal, log-transformed).
/// For a full-block omega/kappa the column-major lower-triangle entries are
/// `log_chol_{eta_i}` on the diagonal (`log(L_ii)`) and `chol_{eta_i}_{eta_j}`
/// (i > j) off-diagonal (`L_ij`, not log-transformed).
pub fn packed_param_names(result: &FitResult, n: usize) -> Vec<String> {
    use crate::estimation::parameterization::{packed_coords, pair_or, PackedCoord};
    let (omega_diagonal, kappa_diagonal) = packed_layout(result, n);
    let n_kappa = result.kappa_names.len();
    // Overrides and ρ only with one descriptor per override value; else the padding.
    let n_override_values = result.mixture_overrides.as_ref().map_or(0, Vec::len);
    let (overrides, rho) = if result.mixture_override_params.len() == n_override_values {
        (&result.mixture_override_params[..], &result.residual_correlations[..])
    } else {
        (&[][..], &[][..])
    };
    let coords = packed_coords(
        result.theta_names.len(),
        (result.omega.nrows(), omega_diagonal),
        result.sigma_names.len(),
        (n_kappa > 0).then_some((n_kappa, kappa_diagonal)),
        overrides.iter().map(|p| (p.kind, p.index, p.class)),
        rho,
    );
    let name = |v: &[String], k: usize| v.get(k).map_or(String::new(), Clone::clone);
    // Diagonal `log(L_ii)`, off-diagonal `L_ij`.
    let chol = |v: &[String], i: usize, j: usize| {
        if i == j {
            format!("log_chol_{}", name(v, i))
        } else {
            format!("chol_{}_{}", name(v, i), name(v, j))
        }
    };
    let mut override_params = overrides.iter();
    let mut names: Vec<String> = coords
        .into_iter()
        .map(|c| match c {
            PackedCoord::Theta(i) => name(&result.theta_names, i),
            PackedCoord::Omega(i, j) => chol(&result.eta_names, i, j),
            PackedCoord::Sigma(i) => name(&result.sigma_names, i),
            PackedCoord::Kappa(i, j) => chol(&result.kappa_names, i, j),
            // One coordinate per descriptor, in order (`overrides` built both).
            PackedCoord::Override { .. } => {
                override_params.next().map_or_else(String::new, |p| match p.kind {
                    ParameterKind::Omega => format!("log_chol_{}", p.name),
                    _ => p.name.clone(),
                })
            }
            PackedCoord::Rho(i, j) => {
                pair_or(&result.sigma_names, i, j, "~", || format!("SIGMA({},{})", i + 1, j + 1))
            }
        })
        .collect();

    // Pad with generic names if the covariance matrix is larger than expected
    // (shouldn't happen in practice, but prevents index-out-of-bounds).
    while names.len() < n {
        names.push(format!("param_{}", names.len() + 1));
    }
    names.truncate(n);
    names
}

/// The **natural-scale** name of every packed coordinate of `result`, in packed order
/// (#3241): the labels of the rows and columns of the fit's covariance matrix once its
/// block Ω/κ segments are on the natural `ω_ij` scale — `parameter_correlation` and
/// `natural_scale_covariance` in ferx-core — where [`packed_param_names`] names the
/// stored, Cholesky-scale coordinates (`log_chol_ETA_CL`, `chol_ETA_V_ETA_CL`).
///
/// Spelled as ferx-r's `cov_matrix` dimnames: a θ, η, σ or κ by its declared name; a
/// block covariance `ROW ~ COL` (`ETA_V ~ ETA_CL`); a `[mixture]` override
/// `<base> (class k)`; a `block_sigma` ρ `EPS_A ~ EPS_B`. Fallbacks: `THETA<i>`,
/// `OMEGA(i,j)`, `SIGMA(i)`, `KAPPA<i>` / `KAPPA(i,j)`.
///
/// The Ω and κ layouts are read from `FitResult::omega_is_diagonal` /
/// `kappa_is_diagonal` and never inferred from a size: `None` when a block of more than
/// one η or κ has no recorded layout, or when the result records override values
/// without one descriptor each.
pub fn natural_coordinate_names(result: &FitResult) -> Option<Vec<String>> {
    use crate::estimation::parameterization::{named_or, packed_coords, pair_or, PackedCoord};
    // A one-dimensional segment has one layout, recorded or not.
    let layout = |n: usize, recorded: Option<bool>| if n <= 1 { Some(true) } else { recorded };
    let omega = (result.omega.nrows(), layout(result.omega.nrows(), result.omega_is_diagonal)?);
    let kappa = match result.omega_iov.as_ref() {
        Some(iov) => Some((iov.nrows(), layout(iov.nrows(), result.kappa_is_diagonal)?)),
        None => None,
    };
    let n_overrides = result.mixture_overrides.as_ref().map_or(0, Vec::len);
    if result.mixture_override_params.len() != n_overrides {
        return None;
    }
    let coords = packed_coords(
        result.theta_names.len(),
        omega,
        result.sigma_names.len(),
        kappa,
        result.mixture_override_params.iter().map(|p| (p.kind, p.index, p.class)),
        &result.residual_correlations,
    );

    let eta = |k: usize| named_or(&result.eta_names, k, || format!("OMEGA({},{})", k + 1, k + 1));
    let sigma = |k: usize| named_or(&result.sigma_names, k, || format!("SIGMA({})", k + 1));
    let names = coords.into_iter().map(|c| match c {
        PackedCoord::Theta(i) => named_or(&result.theta_names, i, || format!("THETA{}", i + 1)),
        PackedCoord::Omega(i, j) if i == j => eta(i),
        PackedCoord::Omega(i, j) => {
            pair_or(&result.eta_names, i, j, " ~ ", || format!("OMEGA({},{})", i + 1, j + 1))
        }
        PackedCoord::Sigma(i) => sigma(i),
        PackedCoord::Kappa(i, j) if i == j => {
            named_or(&result.kappa_names, i, || format!("KAPPA{}", i + 1))
        }
        PackedCoord::Kappa(i, j) => {
            pair_or(&result.kappa_names, i, j, " ~ ", || format!("KAPPA({},{})", i + 1, j + 1))
        }
        PackedCoord::Override { kind: ParameterKind::Omega, index, class } => {
            format!("{} (class {class})", eta(index))
        }
        PackedCoord::Override { index, class, .. } => format!("{} (class {class})", sigma(index)),
        PackedCoord::Rho(i, j) => format!("{} ~ {}", sigma(i), sigma(j)),
    });
    Some(names.collect())
}

/// Write the complete fit result as machine-readable JSON to `path` (#777).
///
/// Unlike the curated human YAML, this is the *entire* [`FitResult`] — every
/// estimate, standard error, diagnostic, per-subject record, and provenance
/// field — under a stable, versioned schema (top-level `schema_version`). It is
/// the channel an agentic / programmatic consumer reads. Pretty-printed for
/// readability; the shape is defined by `FitResult`'s serde derives and the
/// `crate::serde_nalgebra` matrix/vector shims.
pub fn write_result_json(result: &FitResult, path: &str) -> Result<(), String> {
    let json = serde_json::to_string_pretty(&result.to_json_value())
        .map_err(|e| format!("Failed to serialize fit to JSON: {}", e))?;
    std::fs::write(path, json).map_err(|e| format!("Failed to write {}: {}", path, e))
}

/// Write the curated, human-readable parameter estimates and uncertainty as
/// YAML to `path` (`{model}-fit.yaml`). This is a selected subset for reading;
/// for the complete machine-readable result use [`write_result_json`].
/// The `warning_details:` block (#2268): every structured warning that carries a
/// `details` payload, with its code, message and the payload itself, so the data a
/// message points at (`W_NONFINITE_OBJECTIVE`'s `unusable_subjects`, `flip_flop`'s
/// subjects, …) reaches a YAML reader. `warnings:` above stays a list of strings for
/// existing consumers. Strings and the payload are written as JSON, which is valid
/// YAML flow syntax and escapes whatever the message contains. Absent when no
/// warning has a payload.
fn write_yaml_warning_details(
    f: &mut impl std::io::Write, entries: &[crate::types::WarningEntry],
) -> Result<(), String> {
    fn json<T: serde::Serialize + ?Sized>(v: &T) -> Result<String, String> {
        serde_json::to_string(v).map_err(|e| e.to_string())
    }
    let with_details: Vec<_> =
        entries.iter().filter_map(|e| e.details.as_ref().map(|d| (e, d))).collect();
    if with_details.is_empty() {
        return Ok(());
    }
    let mut out = String::from("\nwarning_details:\n");
    for (e, details) in with_details {
        out.push_str(&format!("  - code: {}\n", e.category));
        out.push_str(&format!("    severity: {}\n", json(&e.severity)?));
        if let Some(m) = &e.source_method {
            out.push_str(&format!("    source_method: {}\n", json(m)?));
        }
        out.push_str(&format!("    message: {}\n", json(&e.message)?));
        out.push_str(&format!("    details: {}\n", json(details)?));
    }
    f.write_all(out.as_bytes()).map_err(|e| e.to_string())
}

/// The `multi_start:` block (#2867): the spread of a multi-start fit's starts and one row
/// per start, from [`FitResult::starts`]. Empty for a fit with no rows (`n_starts = 1`), so
/// a single-start YAML is unchanged. Rows are flow maps; strings are JSON-quoted.
pub fn multi_start_yaml(result: &FitResult) -> Result<String, String> {
    use std::fmt::Write;
    if result.starts.is_empty() {
        return Ok(String::new());
    }
    fn json<T: serde::Serialize + ?Sized>(v: &T) -> Result<String, String> {
        serde_json::to_string(v).map_err(|e| e.to_string())
    }
    let opt = |v: Option<f64>| v.map_or("null".to_string(), |v| format!("{v:.6}"));
    let spread = crate::types::StartSpread::of(&result.starts);
    let mut out = String::from("\nmulti_start:\n");
    let _ = writeln!(out, "  n_starts: {}", spread.n_starts);
    if let Some(seed) = result.multi_start_seed {
        let _ = writeln!(out, "  seed: {seed}");
    }
    if let Some((k, _)) = spread.selected {
        let _ = writeln!(out, "  selected_start: {k}");
    }
    let _ = writeln!(out, "  n_converged: {}", spread.n_converged);
    let _ = writeln!(out, "  n_not_converged: {}", spread.n_not_converged);
    let _ = writeln!(out, "  n_failed: {}", spread.n_failed);
    // What `best`, `range` and the count are measured on: the value that ranked the starts.
    let compared = if spread.penalized { "penalized_objective" } else { "ofv" };
    let _ = writeln!(out, "  compared: {compared}");
    let _ = writeln!(out, "  best: {}", opt(spread.best));
    let _ = writeln!(out, "  agree_within: {:.1}", crate::types::START_AGREE_OFV);
    let _ = writeln!(out, "  n_compared: {}", spread.n_compared);
    let _ = writeln!(out, "  n_within: {}", spread.n_within);
    let _ = writeln!(out, "  range: {}", opt(spread.range));
    let _ = writeln!(out, "  starts:");
    for s in &result.starts {
        let mut row = format!("start: {}, ofv: {}", s.start, opt(s.ofv));
        // On every penalized row, `null` when it has no finite one.
        if s.penalized {
            let _ = write!(row, ", objective: {}", opt(s.objective));
        }
        let status = s.status.as_deref().unwrap_or("failed");
        let _ = write!(row, ", converged: {}, status: {status}", s.converged);
        // As `model.status_reasons` above: JSON-quoted, since a label can hold `: `.
        if !s.status_reasons.is_empty() {
            let _ = write!(row, ", status_reasons: {}", json(&s.status_reasons)?);
        }
        let _ = write!(
            row,
            ", n_iterations: {}, wall_time_secs: {:.6}, selected: {}",
            s.n_iterations, s.wall_time_secs, s.selected
        );
        let theta: Vec<String> =
            s.theta.iter().map(|v| opt(Some(*v).filter(|v| v.is_finite()))).collect();
        let _ = write!(row, ", theta: [{}]", theta.join(", "));
        if let Some(e) = &s.error {
            let _ = write!(row, ", error: {}", json(e)?);
        }
        if let Some(c) = &s.error_code {
            let _ = write!(row, ", error_code: {}", json(c)?);
        }
        let _ = writeln!(out, "    - {{{row}}}");
    }
    Ok(out)
}

pub fn write_estimates_yaml(result: &FitResult, path: &str) -> Result<(), String> {
    use std::io::Write;

    let mut f =
        std::fs::File::create(path).map_err(|e| format!("Failed to create {}: {}", path, e))?;

    writeln!(f, "model:").map_err(|e| e.to_string())?;
    writeln!(f, "  converged: {}", result.converged).map_err(|e| e.to_string())?;
    // |g|∞ of the optimizer's final gradient beside the verdict it qualifies
    // (#1934). Omitted when the fit reported none, like `covariance_method`
    // below; `.nan` (YAML's spelling) when a component is non-finite.
    if let Some(norm) = final_gradient_max_abs(result) {
        let v = if norm.is_nan() { ".nan".to_string() } else { fmt_cov_entry(norm) };
        writeln!(f, "  final_gradient_max_abs: {v}").map_err(|e| e.to_string())?;
        let source = result.final_gradient_source.as_deref().unwrap_or("unknown");
        writeln!(f, "  final_gradient_source: {source}").map_err(|e| e.to_string())?;
    }
    // #2785: the scale-aware stationarity measure `converged` is gated on, and the
    // optimizer's own stop state, which the verdict can overrule either way. Each omitted
    // when the fit has none to report.
    if let Some(d) = result.newton_decrement {
        let v = if d.is_nan() { ".nan".to_string() } else { fmt_cov_entry(d) };
        writeln!(f, "  newton_decrement: {v}").map_err(|e| e.to_string())?;
    }
    if let Some(stop) = &result.optimizer_stop {
        writeln!(f, "  optimizer_stop: {stop}").map_err(|e| e.to_string())?;
    }
    // #2799: the usability verdict beside `converged`, always present. The reasons are
    // JSON-quoted, as in `warnings:` below: a collapse label carries parameter names.
    let status = result.status();
    writeln!(f, "  status: {}", status.token()).map_err(|e| e.to_string())?;
    let reasons = status
        .reasons()
        .iter()
        .map(|r| serde_json::to_string(&r.label()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    writeln!(f, "  status_reasons: [{}]", reasons.join(", ")).map_err(|e| e.to_string())?;
    writeln!(f, "  method: {}", result.method.label()).map_err(|e| e.to_string())?;
    if result.method_chain.len() > 1 {
        let chain: Vec<&str> = result.method_chain.iter().map(|m| m.label()).collect();
        writeln!(f, "  method_chain: [{}]", chain.join(", ")).map_err(|e| e.to_string())?;
    }
    // Which estimator produced every SE, eigenvalue and condition number below
    // (#1382). Emitted only when a covariance matrix exists — a fit with no
    // covariance step has no estimator to name, and an unconditional `null` key
    // would read as "the label is missing" rather than "there is nothing to
    // label". Spelled as the `[fit_options]` token so it can be pasted back.
    if let Some(m) = result.covariance_method {
        writeln!(f, "  covariance_method: {}", m.label()).map_err(|e| e.to_string())?;
    }
    writeln!(f, "  uses_ode_solver: {}", result.uses_ode_solver).map_err(|e| e.to_string())?;
    // Which ODE path ran (#852): `ode_method` in the settings records what was asked for
    // (`auto`), not what `auto` resolved to. Emitted only for ODE models, where it means something.
    if result.uses_ode_solver {
        writeln!(f, "  ode_linear_exact: {}", result.ode_linear_exact)
            .map_err(|e| e.to_string())?;
        // The tolerance the fit ran at, which its data may have scaled (#2960).
        if let Some(s) = &result.scoring_settings {
            writeln!(f, "  ode_abstol: {:e}", s.ode_abstol).map_err(|e| e.to_string())?;
        }
    }
    writeln!(f, "  uses_sde: {}", result.uses_sde).map_err(|e| e.to_string())?;
    if let Some(n_hmc) = result.saem_n_subjects_hmc {
        let n_mh = result.n_subjects.saturating_sub(n_hmc);
        writeln!(f, "  saem_n_subjects_hmc: {n_hmc}").map_err(|e| e.to_string())?;
        writeln!(f, "  saem_n_subjects_mh: {n_mh}").map_err(|e| e.to_string())?;
    }
    // The numerical M-step optimizer `mstep_optimizer = auto` resolved to (SAEM / IMP / IMPMAP).
    if let Some(opt) = &result.mstep_optimizer_used {
        writeln!(f, "  mstep_optimizer: {opt}").map_err(|e| e.to_string())?;
    }
    // Effective seed of the NPDE/NPD simulation (only when those diagnostics
    // ran), so the sdtab NPDE/NPD columns can be regenerated exactly.
    if let Some(seed) = result.npde_seed {
        writeln!(f, "  npde_seed: {seed}").map_err(|e| e.to_string())?;
    }
    // …and its propensity-score match method, only when the reference was matched (#3388).
    if let Some(m) = result.npde_match {
        writeln!(f, "  npde_match: {}", m.label()).map_err(|e| e.to_string())?;
    }

    writeln!(f, "\nobjective_function:").map_err(|e| e.to_string())?;
    writeln!(f, "  ofv: {:.6}", result.ofv).map_err(|e| e.to_string())?;
    // Emitted only on an importance-sampling fit (#2654), so any other fit's YAML
    // is byte-identical to what it was before.
    if ofv_is_imp_laplace(result) {
        writeln!(f, "  ofv_type: laplace").map_err(|e| e.to_string())?;
    }
    // An IMP fit of a kink or edge density (#2669): `ofv` is the IS marginal itself.
    if result.ofv_is_importance_sampling {
        writeln!(f, "  ofv_type: importance_sampling").map_err(|e| e.to_string())?;
    }
    // A SAEM fit's objective (#2973): what `ofv` is, its Monte-Carlo SE, and the
    // FOCE/Laplace value it replaced. Absent under `saem_ofv = focei` and for every other
    // method, so their YAML is unchanged.
    if let Some(o) = &result.saem_objective {
        let ty = match o.kind {
            SaemOfv::Saem => "saem_objective",
            SaemOfv::Imp => "importance_sampling",
            _ => "agq",
        };
        writeln!(f, "  ofv_type: {ty}").map_err(|e| e.to_string())?;
        if let Some(se) = o.mc_standard_error {
            writeln!(f, "  ofv_mc_standard_error: {}", yaml_f64_6(se))
                .map_err(|e| e.to_string())?;
        }
        if let Some(k) = o.n_samples {
            writeln!(f, "  ofv_n_samples: {k}").map_err(|e| e.to_string())?;
        }
        if let Some(n) = o.n_nodes {
            writeln!(f, "  ofv_n_nodes: {n}").map_err(|e| e.to_string())?;
        }
        writeln!(f, "  ofv_foce_laplace: {}", yaml_f64_6(o.foce_ofv)).map_err(|e| e.to_string())?;
    }
    if let Some(ref is) = result.importance_sampling {
        writeln!(f, "  marginal_minus2_log_likelihood: {:.6}", is.minus2_log_likelihood)
            .map_err(|e| e.to_string())?;
        writeln!(f, "  marginal_mc_standard_error: {:.6}", is.mc_standard_error)
            .map_err(|e| e.to_string())?;
    }
    for note in objective_notes(result) {
        writeln!(f, "  # {note}").map_err(|e| e.to_string())?;
    }
    // Emitted only under a prior (#254), so an unpriored fit's YAML is
    // byte-identical to what it was before this feature.
    if !result.prior_summary.is_empty() {
        writeln!(f, "  ofv_data: {:.6}", result.ofv_data).map_err(|e| e.to_string())?;
        writeln!(f, "  ofv_prior: {:.6}", result.ofv_prior).map_err(|e| e.to_string())?;
        writeln!(f, "  # aic/bic are computed from ofv_data: a penalized objective")
            .map_err(|e| e.to_string())?;
        writeln!(f, "  # is not a log-likelihood.").map_err(|e| e.to_string())?;
    }
    for (key, v) in [("aic", result.aic), ("bic", result.bic)] {
        match v {
            Some(v) => writeln!(f, "  {key}: {v:.6}"),
            None => writeln!(f, "  {key}: null"),
        }
        .map_err(|e| e.to_string())?;
    }

    if !result.prior_summary.is_empty() {
        writeln!(f, "\nparameter_priors:").map_err(|e| e.to_string())?;
        for p in &result.prior_summary {
            writeln!(f, "  - name: {}", p.name).map_err(|e| e.to_string())?;
            writeln!(f, "    prior_value: {:.6}", p.prior_value).map_err(|e| e.to_string())?;
            writeln!(f, "    estimate: {:.6}", p.estimate).map_err(|e| e.to_string())?;
            writeln!(f, "    shift_in_prior_sds: {:.6}", p.shift_in_prior_sds)
                .map_err(|e| e.to_string())?;
            writeln!(f, "    penalty: {:.6}", p.penalty).map_err(|e| e.to_string())?;
            writeln!(f, "    family: {}", p.family).map_err(|e| e.to_string())?;
            writeln!(f, "    prior_95: [{:.6}, {:.6}]", p.prior_lower_95, p.prior_upper_95)
                .map_err(|e| e.to_string())?;
        }
    }

    writeln!(f, "\ndata:").map_err(|e| e.to_string())?;
    writeln!(f, "  n_subjects: {}", result.n_subjects).map_err(|e| e.to_string())?;
    writeln!(f, "  n_observations: {}", result.n_obs).map_err(|e| e.to_string())?;
    writeln!(f, "  n_parameters: {}", result.n_parameters).map_err(|e| e.to_string())?;

    // #1064: an unstructured-placebo block can carry hundreds of coefficients. Four
    // keys each would bury the structural parameters under 3,200 lines of
    // nuisance, so a large block is emitted below as a compact coefficient list
    // under `theta_blocks:` rather than as top-level keys.
    // The per-θ listing skips those, and `[covariate_nn]` weights, which go to a compact
    // `neural_networks:` block (`crate::types::estimates_json::listed_theta_indices`).
    let theta_blocks = compact_theta_blocks(&result.theta_names);

    write!(f, "{}", crate::types::estimates_json::theta_section(result).yaml())
        .map_err(|e| e.to_string())?;

    // #1065: every profiled block, compacted below or not.
    if !result.profiled_blocks.is_empty() {
        writeln!(
            f,
            "\nprofiled_blocks: {}",
            crate::types::estimates_json::yaml_flow_names(&result.profiled_blocks)
        )
        .map_err(|e| e.to_string())?;
    }
    if !theta_blocks.is_empty() {
        writeln!(f, "\ntheta_blocks:").map_err(|e| e.to_string())?;
        for (block, range) in &theta_blocks {
            let s = theta_block_summary(result, range.clone());
            writeln!(f, "  {}:", crate::types::estimates_json::yaml_name(block, false))
                .map_err(|e| e.to_string())?;
            writeln!(f, "    n_free_coefficients: {}", s.n_free).map_err(|e| e.to_string())?;
            writeln!(f, "    n_fixed_coefficients: {}", s.n_fixed).map_err(|e| e.to_string())?;
            if result.profiled_blocks.contains(block) {
                writeln!(f, "    profiled: true").map_err(|e| e.to_string())?;
            }
            writeln!(f, "    min: {:.6}", s.min).map_err(|e| e.to_string())?;
            writeln!(f, "    median: {:.6}", s.median).map_err(|e| e.to_string())?;
            writeln!(f, "    max: {:.6}", s.max).map_err(|e| e.to_string())?;
            writeln!(f, "    coefficients:").map_err(|e| e.to_string())?;
            for i in range.clone() {
                let label = result.theta_names[i]
                    .strip_prefix(&format!("{block}["))
                    .and_then(|r| r.strip_suffix(']'))
                    .unwrap_or(&result.theta_names[i]);
                // Quoted always, as before, but escaped: a label is data (#3006).
                let label = yaml_quote(label);
                // A FIX coefficient reads as a fixed scalar θ does above (#1891):
                // flagged, with no SE — it was not estimated. The θ row's state (#3241).
                let row = theta_row(result, i);
                match row.se {
                    SeState::Fixed => writeln!(
                        f,
                        "      - {{ label: {}, estimate: {:.6}, fixed: true, se: ~, rse_pct: ~ }}",
                        label, result.theta[i]
                    ),
                    // A profiled level held on its bound (#2112): estimated, but held by
                    // the covariance step, so no SE.
                    SeState::Held(reason) => {
                        let at_bound = if reason == HeldReason::ProfiledBound {
                            "at_bound: true, "
                        } else {
                            ""
                        };
                        writeln!(
                            f,
                            "      - {{ label: {}, estimate: {:.6}, {}se: ~, rse_pct: ~, held: {} }}",
                            label,
                            result.theta[i],
                            at_bound,
                            reason.as_str()
                        )
                    }
                    SeState::Free(se) => writeln!(
                        f,
                        "      - {{ label: {}, estimate: {:.6}, se: {:.6}, rse_pct: {} }}",
                        label,
                        result.theta[i],
                        se,
                        row.rse().map_or("~".to_string(), |r| format!("{r:.2}"))
                    ),
                    SeState::Absent => writeln!(
                        f,
                        "      - {{ label: {}, estimate: {:.6}, se: ~, rse_pct: ~ }}",
                        label, result.theta[i]
                    ),
                }
                .map_err(|e| e.to_string())?;
            }
        }
    }

    // Compact NN-weights summary (Option E). Lists shape, activations,
    // weight count, and basic statistics over the trained weight values
    // — none of which need to be one-line-per-weight to be useful for
    // sanity-checking a fit. Full per-weight values are still recoverable
    // from `result.theta` slices keyed by `weights_offset` + `n_weights`.
    #[cfg(feature = "nn")]
    if !result.neural_networks.is_empty() {
        writeln!(f, "\nneural_networks:").map_err(|e| e.to_string())?;
        for nn in &result.neural_networks {
            let key = crate::types::estimates_json::yaml_name(&nn.name, false);
            writeln!(f, "  {key}:").map_err(|e| e.to_string())?;
            writeln!(
                f,
                "    shape: [{}]",
                nn.shape.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ")
            )
            .map_err(|e| e.to_string())?;
            writeln!(f, "    hidden_activation: {}", nn.hidden_activation)
                .map_err(|e| e.to_string())?;
            writeln!(f, "    output_activation: {}", nn.output_activation)
                .map_err(|e| e.to_string())?;
            let inputs = crate::types::estimates_json::yaml_flow_names(&nn.input_names);
            writeln!(f, "    inputs: {inputs}").map_err(|e| e.to_string())?;
            let outputs = crate::types::estimates_json::yaml_flow_names(&nn.output_names);
            writeln!(f, "    outputs: {outputs}").map_err(|e| e.to_string())?;
            writeln!(f, "    n_weights: {}", nn.n_weights).map_err(|e| e.to_string())?;
            // Emitted only when the model actually normalises, so a plain network's
            // block is byte-identical to before. The reported weights are meaningless
            // without the `(x − center) / scale` they were fitted under, so a consumer
            // reconstructing the network from this file must see both vectors.
            if nn.input_center.iter().any(|c| *c != 0.0) || nn.input_scale.iter().any(|s| *s != 1.0)
            {
                writeln!(f, "    center: [{}]", fmt_f64_list(&nn.input_center))
                    .map_err(|e| e.to_string())?;
                writeln!(f, "    scale: [{}]", fmt_f64_list(&nn.input_scale))
                    .map_err(|e| e.to_string())?;
            }
            // Summary statistics over the trained weight values.
            let w_slice = &result.theta[nn.weights_offset..nn.weights_offset + nn.n_weights];
            let (mn, mx, mean, sd) = weight_summary(w_slice);
            writeln!(f, "    weights_summary:").map_err(|e| e.to_string())?;
            writeln!(f, "      min:  {:.6}", mn).map_err(|e| e.to_string())?;
            writeln!(f, "      max:  {:.6}", mx).map_err(|e| e.to_string())?;
            writeln!(f, "      mean: {:.6}", mean).map_err(|e| e.to_string())?;
            writeln!(f, "      std:  {:.6}", sd).map_err(|e| e.to_string())?;
        }
    }

    // #1111: the `[covariate_model]` relation table — what covariate model ran,
    // what each symbolic centring statistic resolved to, and each generated θ
    // with its estimate and SE. Emitted so a covariate search reads the run's
    // covariate model back from the fit output instead of re-parsing the model
    // file. Absent for the models that declare no such block.
    if !result.covariate_relations.is_empty() {
        writeln!(f, "\ncovariate_model:").map_err(|e| e.to_string())?;
        for rel in &result.covariate_relations {
            writeln!(f, "  - parameter: {}", yaml_quote(&rel.parameter))
                .map_err(|e| e.to_string())?;
            writeln!(f, "    covariate: {}", yaml_quote(&rel.covariate))
                .map_err(|e| e.to_string())?;
            writeln!(f, "    form: {}", yaml_quote(&rel.form)).map_err(|e| e.to_string())?;
            if let Some(center) = rel.center {
                // Both forms: the value the expression was built with, and the
                // statistic it was written as — a run launched symbolically is
                // reproducible only if the output says which median it landed on.
                match rel.center_source.as_deref() {
                    Some(src) if src != format!("{center}") => {
                        writeln!(f, "    center: {center}  # resolved from {src}")
                    }
                    _ => writeln!(f, "    center: {center}"),
                }
                .map_err(|e| e.to_string())?;
            }
            if let Some(expr) = &rel.expression {
                writeln!(f, "    expression: {}", yaml_quote(expr)).map_err(|e| e.to_string())?;
            }
            // `none` and `expr` generate no θ. A bare `thetas:` key parses as
            // `null`, not as an empty list, which disagrees with the `Vec`
            // field on `FitResult` — emit the explicit empty sequence.
            if rel.thetas.is_empty() {
                writeln!(f, "    thetas: []").map_err(|e| e.to_string())?;
            } else {
                writeln!(f, "    thetas:").map_err(|e| e.to_string())?;
            }
            for theta in &rel.thetas {
                writeln!(f, "      - name: {}", yaml_quote(&theta.name))
                    .map_err(|e| e.to_string())?;
                writeln!(f, "        estimate: {:.6}", theta.estimate)
                    .map_err(|e| e.to_string())?;
                match theta.se {
                    Some(se) => writeln!(f, "        se: {se:.6}"),
                    None => writeln!(f, "        se: null"),
                }
                .map_err(|e| e.to_string())?;
                if theta.fixed {
                    writeln!(f, "        fixed: true").map_err(|e| e.to_string())?;
                }
                if let Some(level) = theta.level {
                    writeln!(f, "        level: {level}").map_err(|e| e.to_string())?;
                }
            }
        }
    }

    // #2911: the estimate sections, built once and shared with `fit.json`'s `estimates`.
    write!(f, "{}", crate::types::estimates_json::omega_section(result).yaml())
        .map_err(|e| e.to_string())?;
    write!(f, "{}", crate::types::estimates_json::sigma_section(result).yaml())
        .map_err(|e| e.to_string())?;
    if let Some(s) = crate::types::estimates_json::block_sigma_section(result)? {
        write!(f, "{}", s.yaml()).map_err(|e| e.to_string())?;
    }
    if let Some(s) = crate::types::estimates_json::omega_iov_section(result) {
        write!(f, "{}", s.yaml()).map_err(|e| e.to_string())?;
    }
    if let Some(s) = crate::types::estimates_json::mixture_overrides_section(result) {
        write!(f, "{}", s.yaml()).map_err(|e| e.to_string())?;
    }
    // The same sections under `estimates:`, the path `fit.json` uses too (#2911).
    write!(f, "{}", crate::types::estimates_json::estimates_yaml(result)?)
        .map_err(|e| e.to_string())?;

    // Importance-sampling marginal log-likelihood section
    if let Some(ref imp) = result.importance_sampling {
        writeln!(f, "\nimportance_sampling:").map_err(|e| e.to_string())?;
        writeln!(f, "  minus2_log_likelihood: {:.6}", imp.minus2_log_likelihood)
            .map_err(|e| e.to_string())?;
        writeln!(f, "  mc_standard_error: {:.6}", imp.mc_standard_error)
            .map_err(|e| e.to_string())?;
        writeln!(f, "  n_samples: {}", imp.n_samples).map_err(|e| e.to_string())?;
        writeln!(f, "  proposal_df: {}", yaml_proposal_df(imp.proposal_df))
            .map_err(|e| e.to_string())?;
        writeln!(f, "  ess_min: {:.4}", imp.ess_min).map_err(|e| e.to_string())?;
        writeln!(f, "  ess_median: {:.4}", imp.ess_median).map_err(|e| e.to_string())?;
        writeln!(f, "  adapt_passes: {}", imp.adapt_passes).map_err(|e| e.to_string())?;
        let kt = match imp.kappa_treatment {
            KappaTreatment::NotApplicable => "not_applicable",
            KappaTreatment::FixedAtMode => "fixed_at_mode",
            KappaTreatment::Marginalized => "marginalized",
        };
        writeln!(f, "  kappa_treatment: {}", kt).map_err(|e| e.to_string())?;
        if imp.low_ess_subjects.is_empty() {
            writeln!(f, "  low_ess_subjects: []").map_err(|e| e.to_string())?;
        } else {
            writeln!(f, "  low_ess_subjects:").map_err(|e| e.to_string())?;
            for (id, frac) in &imp.low_ess_subjects {
                writeln!(f, "    - id: \"{}\"", id).map_err(|e| e.to_string())?;
                writeln!(f, "      ess_fraction: {:.4}", frac).map_err(|e| e.to_string())?;
            }
        }
    }

    // Bayesian posterior section
    if let Some(ref b) = result.bayes {
        writeln!(f, "\nbayes:").map_err(|e| e.to_string())?;
        writeln!(f, "  n_chains: {}", b.n_chains).map_err(|e| e.to_string())?;
        writeln!(f, "  n_warmup: {}", b.n_warmup).map_err(|e| e.to_string())?;
        writeln!(f, "  n_draws_per_chain: {}", b.n_draws_per_chain).map_err(|e| e.to_string())?;
        writeln!(f, "  n_divergent: {}", b.n_divergent).map_err(|e| e.to_string())?;
        writeln!(f, "  max_rhat: {:.4}", b.max_rhat).map_err(|e| e.to_string())?;
        writeln!(f, "  parameters:").map_err(|e| e.to_string())?;
        for s in &b.summaries {
            writeln!(f, "    - name: \"{}\"", s.name).map_err(|e| e.to_string())?;
            writeln!(f, "      mean: {:.6}", s.mean).map_err(|e| e.to_string())?;
            writeln!(f, "      sd: {:.6}", s.sd).map_err(|e| e.to_string())?;
            writeln!(f, "      q025: {:.6}", s.q025).map_err(|e| e.to_string())?;
            writeln!(f, "      median: {:.6}", s.median).map_err(|e| e.to_string())?;
            writeln!(f, "      q975: {:.6}", s.q975).map_err(|e| e.to_string())?;
            writeln!(f, "      rhat: {:.4}", s.rhat).map_err(|e| e.to_string())?;
            writeln!(f, "      ess_bulk: {:.1}", s.ess_bulk).map_err(|e| e.to_string())?;
            writeln!(f, "      ess_tail: {:.1}", s.ess_tail).map_err(|e| e.to_string())?;
            writeln!(f, "      mcse: {:.6}", s.mcse).map_err(|e| e.to_string())?;
        }
    }

    // VI section. The ELBO is reported here rather than as the OFV because it is a
    // lower bound — see `ViResult`. `elbo_trace` is emitted in full: judging whether
    // a stochastic optimizer has settled needs the trace, not a final value.
    if let Some(ref v) = result.vi {
        writeln!(f, "\nvi:").map_err(|e| e.to_string())?;
        writeln!(f, "  # -2*ELBO is a bound on -2 log L, NOT an OFV: it is not")
            .map_err(|e| e.to_string())?;
        writeln!(f, "  # comparable with a FOCE/SAEM objective or across families.")
            .map_err(|e| e.to_string())?;
        writeln!(f, "  neg_two_elbo: {:.6}", v.neg_two_elbo).map_err(|e| e.to_string())?;
        writeln!(f, "  data_term: {:.6}", v.data_term).map_err(|e| e.to_string())?;
        writeln!(f, "  kl_term: {:.6}", v.kl_term).map_err(|e| e.to_string())?;
        writeln!(f, "  family: {}", v.family).map_err(|e| e.to_string())?;
        writeln!(f, "  n_iterations: {}", v.n_iterations).map_err(|e| e.to_string())?;
        writeln!(f, "  n_mc_samples: {}", v.n_mc_samples).map_err(|e| e.to_string())?;
        writeln!(f, "  kl: {}", v.kl).map_err(|e| e.to_string())?;
        writeln!(f, "  n_kl_fallback_subjects: {}", v.n_kl_fallback_subjects)
            .map_err(|e| e.to_string())?;
        writeln!(f, "  converged: {}", v.converged).map_err(|e| e.to_string())?;
        writeln!(f, "  n_fd_subjects: {}", v.n_fd_subjects).map_err(|e| e.to_string())?;
        // Read alongside `converged`, not after it: a flat objective cannot tell a
        // converged fit from a stuck one, and this can. ~1 is ideal.
        // Emitted only when set, so an ordinary VI fit's YAML is unchanged. When it is
        // set, everything else under `vi:` describes VI's parameter point rather than the
        // one this file reports — see `ViResult::superseded_by`.
        if let Some(ref by) = v.superseded_by {
            writeln!(f, "  superseded_by: {}", yaml_quote(by)).map_err(|e| e.to_string())?;
        }
        writeln!(f, "  elbo_tightness_ratio: {:.3}", v.elbo_tightness_ratio)
            .map_err(|e| e.to_string())?;
        writeln!(f, "  elbo_trace:").map_err(|e| e.to_string())?;
        for t in &v.elbo_trace {
            writeln!(f, "    - {:.6}", t).map_err(|e| e.to_string())?;
        }
        // The penalized objective the optimizer actually minimized (and judged
        // convergence on). Empty is the "identical to elbo_trace" sentinel (an
        // unregularized fit, or a result written before this field existed), so emit
        // only when it is non-empty — never a `objective_trace:` header over an empty
        // list, which would serialize as a YAML null block. An unregularized fit's YAML
        // is therefore unchanged.
        if !v.objective_trace.is_empty() {
            writeln!(f, "  objective_trace:").map_err(|e| e.to_string())?;
            for t in &v.objective_trace {
                writeln!(f, "    - {:.6}", t).map_err(|e| e.to_string())?;
            }
        }

        // Per-subject variational posterior. This is the object VI produces that no other
        // method here does — FOCE and Laplace need a Hessian for the covariance — so it is
        // emitted rather than left reachable only from the Rust/R API. Keyed by subject ID
        // so a row can be matched back to the data without relying on ordering.
        //
        // `eta_covs` is the *variational* covariance, which is known to understate the true
        // posterior variance (see docs/estimation/vi.qmd). It is for individual-level
        // reporting and shrinkage, not a route to population standard errors.
        if !v.eta_means.is_empty() {
            let eta_names = crate::types::estimates_json::yaml_flow_names(&result.eta_names);
            writeln!(f, "  eta_names: {eta_names}").map_err(|e| e.to_string())?;
            writeln!(f, "  eta_posterior:").map_err(|e| e.to_string())?;
            for (i, mean) in v.eta_means.iter().enumerate() {
                let id = result.subjects.get(i).map(|s| s.id.as_str()).unwrap_or("unknown");
                // Quoted: a subject ID is free-form data — `001` would otherwise parse
                // back as the integer 1, and `a: b` or `#x` would change the document's
                // shape or truncate the value, defeating the point of keying by the
                // original ID.
                writeln!(f, "    - id: {}", yaml_quote(id)).map_err(|e| e.to_string())?;
                let means: Vec<String> = mean.iter().map(|m| format!("{:.6}", m)).collect();
                writeln!(f, "      mean: [{}]", means.join(", ")).map_err(|e| e.to_string())?;
                // Full covariance, row by row: the off-diagonals are the point of a
                // full-rank family, so a diagonal-only summary would discard what
                // distinguishes it from `mean_field`.
                if let Some(cov) = v.eta_covs.get(i) {
                    writeln!(f, "      cov:").map_err(|e| e.to_string())?;
                    for row in cov {
                        let cells: Vec<String> = row.iter().map(|c| format!("{:.8}", c)).collect();
                        writeln!(f, "        - [{}]", cells.join(", "))
                            .map_err(|e| e.to_string())?;
                    }
                }
                // Per-occasion kappa means, when the model has IOV. Omitted entirely
                // otherwise rather than emitted as an empty list.
                if let Some(kappas) = v.kappa_means.get(i) {
                    if !kappas.is_empty() {
                        writeln!(f, "      kappa_means:").map_err(|e| e.to_string())?;
                        for occ in kappas {
                            let cells: Vec<String> =
                                occ.iter().map(|k| format!("{:.6}", k)).collect();
                            writeln!(f, "        - [{}]", cells.join(", "))
                                .map_err(|e| e.to_string())?;
                        }
                    }
                }
            }
        }
    }

    // SIR section
    if let Some(ess) = result.sir_ess {
        writeln!(f, "\nsir:").map_err(|e| e.to_string())?;
        if let Some(ref st) = result.sir_settings {
            // The settings that produced the intervals below (#1758); the
            // complete record, ODE and inner-loop settings included, is in `.fitrx`.
            writeln!(f, "  settings:").map_err(|e| e.to_string())?;
            writeln!(f, "    scale: {}", st.scale.label()).map_err(|e| e.to_string())?;
            writeln!(f, "    df: {}", st.df).map_err(|e| e.to_string())?;
            writeln!(f, "    samples: {}", st.samples).map_err(|e| e.to_string())?;
            writeln!(f, "    resamples: {}", st.resamples).map_err(|e| e.to_string())?;
            writeln!(f, "    seed: {}", st.seed).map_err(|e| e.to_string())?;
        }
        writeln!(f, "  effective_sample_size: {:.1}", ess).map_err(|e| e.to_string())?;
        if let Some(ref ci) = result.sir_ci_theta {
            writeln!(f, "  ci_theta:").map_err(|e| e.to_string())?;
            for (i, name) in result.theta_names.iter().enumerate() {
                if i < ci.len() {
                    let key = crate::types::estimates_json::yaml_name(name, false);
                    writeln!(f, "    {key}:").map_err(|e| e.to_string())?;
                    writeln!(f, "      lower: {:.6}", ci[i].0).map_err(|e| e.to_string())?;
                    writeln!(f, "      upper: {:.6}", ci[i].1).map_err(|e| e.to_string())?;
                }
            }
        }
        if let Some(ref ci) = result.sir_ci_omega {
            writeln!(f, "  ci_omega:").map_err(|e| e.to_string())?;
            for (i, (lo, hi)) in ci.iter().enumerate() {
                let key = result
                    .eta_names
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| format!("omega_{}_{}", i + 1, i + 1));
                let key = crate::types::estimates_json::yaml_name(&key, false);
                writeln!(f, "    {key}:").map_err(|e| e.to_string())?;
                writeln!(f, "      lower: {:.6}", lo).map_err(|e| e.to_string())?;
                writeln!(f, "      upper: {:.6}", hi).map_err(|e| e.to_string())?;
            }
        }
        if let Some(ref ci) = result.sir_ci_sigma {
            writeln!(f, "  ci_sigma:").map_err(|e| e.to_string())?;
            for (i, (lo, hi)) in ci.iter().enumerate() {
                let key = result
                    .sigma_names
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| format!("sigma_{}", i + 1));
                let key = crate::types::estimates_json::yaml_name(&key, false);
                writeln!(f, "    {key}:").map_err(|e| e.to_string())?;
                writeln!(f, "      lower: {:.6}", lo).map_err(|e| e.to_string())?;
                writeln!(f, "      upper: {:.6}", hi).map_err(|e| e.to_string())?;
            }
        }
        if let Some(ref ci) = result.sir_ci_kappa {
            writeln!(f, "  ci_kappa:").map_err(|e| e.to_string())?;
            for (k, (lo, hi)) in ci.iter().enumerate() {
                let key = result
                    .kappa_names
                    .get(k)
                    .cloned()
                    .unwrap_or_else(|| format!("kappa_{}", k + 1));
                let key = crate::types::estimates_json::yaml_name(&key, false);
                writeln!(f, "    {key}:").map_err(|e| e.to_string())?;
                writeln!(f, "      lower: {:.6}", lo).map_err(|e| e.to_string())?;
                writeln!(f, "      upper: {:.6}", hi).map_err(|e| e.to_string())?;
            }
        }
    }

    if let Some(excl) = &result.exclusions {
        writeln!(f, "\nexclusions:").map_err(|e| e.to_string())?;
        writeln!(f, "  n_records_total: {}", excl.n_records_total).map_err(|e| e.to_string())?;
        writeln!(f, "  n_obs_excluded: {}", excl.n_obs_excluded).map_err(|e| e.to_string())?;
        writeln!(f, "  n_dose_excluded: {}", excl.n_dose_excluded).map_err(|e| e.to_string())?;
        writeln!(f, "  n_other_excluded: {}", excl.n_other_excluded).map_err(|e| e.to_string())?;
        if !excl.excluded_subject_ids.is_empty() {
            writeln!(f, "  excluded_subject_ids:").map_err(|e| e.to_string())?;
            for id in &excl.excluded_subject_ids {
                writeln!(f, "    - \"{}\"", id).map_err(|e| e.to_string())?;
            }
        }
        if !excl.fired_ignore.is_empty() {
            writeln!(f, "  fired_ignore:").map_err(|e| e.to_string())?;
            for c in &excl.fired_ignore {
                writeln!(f, "    - \"{}\"", c).map_err(|e| e.to_string())?;
            }
        }
        if !excl.fired_accept.is_empty() {
            writeln!(f, "  fired_accept:").map_err(|e| e.to_string())?;
            for c in &excl.fired_accept {
                writeln!(f, "    - \"{}\"", c).map_err(|e| e.to_string())?;
            }
        }
    }

    f.write_all(multi_start_yaml(result)?.as_bytes()).map_err(|e| e.to_string())?;

    // Covariance matrix block (optimizer parameterization).
    // Emitted when the covariance step succeeded or was regularized, giving
    // downstream tools (bootstrap, SIR, uncertainty propagation) the full
    // parameter covariance without re-running the fit.
    if let Some(ref cov) = result.covariance_matrix {
        let n = cov.nrows();
        let names = packed_param_names(result, n);
        writeln!(f, "\ncovariance_matrix:").map_err(|e| e.to_string())?;
        writeln!(
            f,
            "  # optimizer parameterization: theta log-transformed when lower bound >= 0 \
             (identity otherwise), sigma log-transformed, omega/kappa Cholesky-factored"
        )
        .map_err(|e| e.to_string())?;
        // #1382: a bootstrap / SIR / uncertainty-propagation tool reading this block
        // is consuming one of three different matrices; say which.
        if let Some(m) = result.covariance_method {
            writeln!(f, "  estimator: {} # {}", m.label(), m.formula())
                .map_err(|e| e.to_string())?;
        }
        let params = crate::types::estimates_json::yaml_flow_names(&names);
        writeln!(f, "  parameters: {params}").map_err(|e| e.to_string())?;
        writeln!(f, "  rows:").map_err(|e| e.to_string())?;
        for i in 0..n {
            let row: Vec<String> = (0..n).map(|j| fmt_cov_entry(cov[(i, j)])).collect();
            let key = crate::types::estimates_json::yaml_name(&names[i], false);
            writeln!(f, "    {key}: [{}]", row.join(", ")).map_err(|e| e.to_string())?;
        }
    }

    if !result.warnings.is_empty() {
        writeln!(f, "\nwarnings:").map_err(|e| e.to_string())?;
        // JSON-quoted, as in `warning_details:` below: a message interpolates
        // subject IDs and parser text, so it can hold `"` or `\` (#2268).
        for w in &result.warnings {
            let quoted = serde_json::to_string(w).map_err(|e| e.to_string())?;
            writeln!(f, "  - {quoted}").map_err(|e| e.to_string())?;
        }
    }
    write_yaml_warning_details(&mut f, &result.warnings_structured)?;

    // Run timing + thread count (#704 — replaces the separate `-timing.txt` file).
    // Key names match `FitResult`/`.fitrx` field names (`n_threads_used`,
    // `in_docker`) so the same data isn't spelled two different ways across formats.
    // Per-method convergence time and the covariance step are broken out
    // separately (#713) so a chain like `[focei, imp]` reports where the wall
    // time actually went instead of one opaque total.
    writeln!(f, "\nestimation:").map_err(|e| e.to_string())?;
    // Index explicitly rather than `.zip()`: a length mismatch (only expected
    // for a pre-#713 `.fitrx` bundle, where `method_wall_times_secs` defaults
    // to empty) must not silently drop trailing `method_chain` keys.
    for (i, m) in result.method_chain.iter().enumerate() {
        let secs = result.method_wall_times_secs.get(i).copied().unwrap_or(0.0);
        let key = m.label().to_lowercase().replace('-', "_");
        writeln!(f, "  {}_wall_time_secs: {:.6}", key, secs).map_err(|e| e.to_string())?;
    }
    writeln!(f, "  covariance_wall_time_secs: {:.6}", result.covariance_wall_time_secs)
        .map_err(|e| e.to_string())?;
    writeln!(f, "  ofv_settlement_wall_time_secs: {:.6}", result.ofv_settlement_wall_time_secs)
        .map_err(|e| e.to_string())?;
    writeln!(f, "  subject_results_wall_time_secs: {:.6}", result.subject_results_wall_time_secs)
        .map_err(|e| e.to_string())?;
    writeln!(f, "  wall_time_secs: {:.6}", result.wall_time_secs).map_err(|e| e.to_string())?;
    writeln!(f, "  n_threads_used: {}", result.n_threads_used).map_err(|e| e.to_string())?;

    // System/account info the fit ran under, for troubleshooting (#704).
    writeln!(f, "\nenvironment:").map_err(|e| e.to_string())?;
    writeln!(f, "  os: {}", result.environment.os).map_err(|e| e.to_string())?;
    writeln!(f, "  arch: {}", result.environment.arch).map_err(|e| e.to_string())?;
    writeln!(f, "  in_docker: {}", result.environment.in_docker).map_err(|e| e.to_string())?;
    // Quoted/escaped: an OS username is free-form text and may contain YAML-
    // significant characters (e.g. a colon in a Windows domain account).
    writeln!(f, "  username: {}", yaml_quote(&result.environment.username))
        .map_err(|e| e.to_string())?;
    writeln!(f, "  ferx_version: {}", result.ferx_version).map_err(|e| e.to_string())?;

    Ok(())
}

/// One row of [`parameter_table`]: `label  estimate  SE  %RSE  type`, from its
/// [`ParamRow`] (#3241). A fixed parameter is labelled `[FIX]` and prints `---` for both;
/// so does a free one whose SE the covariance step did not produce or produced non-finite.
/// The %RSE of an estimate at zero (`|est| <= 1e-12`, where [`rse_pct`] is `NaN`) is
/// undefined and also prints `---`, beside its SE. A free parameter whose SE is not
/// available because it sits on a bound (held, [`se_held`], #2797) prints `N/A` in both.
fn parameter_table_row(name: &str, row: &ParamRow, kind: &str) -> String {
    let label = if row.se == SeState::Fixed { fixed_label(name) } else { name.to_string() };
    let (se_str, rse_str) = match row.se {
        SeState::Held(_) => ("N/A".to_string(), "N/A".to_string()),
        SeState::Free(s) => {
            (format!("{:.6}", s), row.rse().map_or("---".to_string(), |r| format!("{:.1}", r)))
        }
        SeState::Fixed | SeState::Absent => ("---".to_string(), "---".to_string()),
    };
    format!("{:<20} {:>12.6} {:>12} {:>10} {:>10}", label, row.estimate, se_str, rse_str, kind)
}

/// Parameter table as text: one row per θ, Ω variance, estimated Ω covariance,
/// Σ, `[mixture]` override, κ variance and estimated κ covariance, each with its SE
/// and %RSE — the rows of `param_rows` (#3241), which the fit YAML/JSON list too.
///
/// Rows are named as in the fit YAML and the console: θ, ETA, sigma and kappa
/// names, an off-diagonal as `ETA_V × ETA_CL`. An off-diagonal is listed when
/// it is a model parameter, by the fit's recorded layout
/// (`omega_is_diagonal` / `kappa_is_diagonal`) and not by its size: a diagonal
/// Ω's structural zeros are not estimates, while a block covariance is listed
/// even at (or near) zero when the fit carries the evidence for it. See
/// `estimated_offdiag_pairs` for the rule and the two cases it cannot
/// resolve. The `Type` column states the scale: `OMEGA var`,
/// `OMEGA cov`, `SIGMA SD` (σ is stored as a standard deviation, as the fit
/// YAML's `estimate` is), `KAPPA var`, `KAPPA cov`. The SEs are the ones
/// `run_covariance` writes (`se_theta`, `se_omega` through
/// [`crate::types::omega_se_at`], `se_sigma`, `se_kappa`); an SE that is absent
/// — no covariance step, or a block-κ covariance, which has none — or non-finite
/// prints `---`, as does a fixed parameter's.
pub fn parameter_table(result: &FitResult) -> String {
    let mut lines = Vec::new();
    lines.push(format!(
        "{:<20} {:>12} {:>12} {:>10} {:>10}",
        "Parameter", "Estimate", "SE", "%RSE", "Type"
    ));
    lines.push("-".repeat(68));

    for row in param_rows(result) {
        let (i, j) = (row.i, row.j);
        let (name, kind) = match (row.kind, j, row.over) {
            (_, _, Some(p)) => {
                let family = match p.kind {
                    ParameterKind::Omega => "OMEGA var",
                    _ => "SIGMA SD",
                };
                (p.name.clone(), format!("{family} (class {})", p.class))
            }
            (ParameterKind::Theta, _, _) => (result.theta_names[i].clone(), "THETA".into()),
            (ParameterKind::Omega, None, _) => {
                (eta_name(result, i).to_string(), "OMEGA var".into())
            }
            (ParameterKind::Omega, Some(j), _) => {
                (format!("{} × {}", eta_name(result, i), eta_name(result, j)), "OMEGA cov".into())
            }
            (ParameterKind::Sigma, _, _) => (
                result.sigma_names.get(i).map_or("EPS", |n| n.as_str()).to_string(),
                "SIGMA SD".into(),
            ),
            (ParameterKind::Kappa, None, _) => {
                (kappa_name(result, i).to_string(), "KAPPA var".into())
            }
            (ParameterKind::Kappa, Some(j), _) => (
                format!("{} × {}", kappa_name(result, i), kappa_name(result, j)),
                "KAPPA cov".into(),
            ),
        };
        lines.push(parameter_table_row(&name, &row, &kind));
    }

    lines.join("\n")
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use nalgebra::DMatrix;

    /// Build a near-empty `FitResult` with just enough data for the YAML
    /// emitter to produce a sigma block. All fields the sigma block does not
    /// read are zeroed / empty.
    fn make_sigma_only_result(error_model: ErrorModel, sigma: Vec<f64>) -> FitResult {
        let sigma_types = error_model.sigma_types();
        let n = sigma.len();
        FitResult {
            ofv_data: 0.0,
            ofv_prior: 0.0,
            prior_summary: Vec::new(),
            residual_correlation_fixed: Vec::new(),
            se_residual_correlations: None,
            covariate_relations: Vec::new(),
            restored_from_checkpoint: false,
            method: EstimationMethod::Foce,
            method_chain: vec![EstimationMethod::Foce],
            method_wall_times_secs: vec![0.0],
            covariance_wall_time_secs: 0.0,
            ofv_settlement_wall_time_secs: 0.0,
            subject_results_wall_time_secs: 0.0,
            converged: true,
            ofv: 0.0,
            aic: Some(0.0),
            bic: Some(0.0),
            theta: Vec::new(),
            theta_names: Vec::new(),
            eta_names: Vec::new(),
            omega: DMatrix::zeros(0, 0),
            sigma,
            sigma_names: (0..n).map(|i| format!("EPS_{}", i + 1)).collect(),
            residual_correlations: Vec::new(),
            error_model,
            covariance_matrix: None,
            se_theta: None,
            se_omega: None,
            se_sigma: None,
            theta_fixed: Vec::new(),
            omega_fixed: Vec::new(),
            sigma_fixed: vec![false; n],
            omega_init_as_sd: Vec::new(),
            sigma_init_as_sd: vec![false; n],
            subjects: Vec::new(),
            n_obs: 0,
            n_subjects: 0,
            n_parameters: 0,
            n_iterations: 0,
            interaction: false,
            warnings: Vec::new(),
            warnings_structured: Vec::new(),
            sir_ci_theta: None,
            sir_ci_omega: None,
            sir_ci_sigma: None,
            sir_ci_kappa: None,
            sir_ess: None,
            sir_resamples_packed: None,
            sir_resamples_columns: None,
            sir_diagnostics: None,
            importance_sampling: None,
            saem_objective: None,
            ofv_is_importance_sampling: false,
            typical_values: Vec::new(),
            eta_effect_quantile_ci: Vec::new(),
            impmap_trace: None,
            bayes: None,
            vi: None,
            seqmap: None,
            omega_iov: None,
            kappa_names: Vec::new(),
            kappa_fixed: Vec::new(),
            kappa_init_as_sd: Vec::new(),
            kappa_weights: Vec::new(),
            kappa_weight_typical: Vec::new(),
            se_kappa: None,
            shrinkage_kappa: Vec::new(),
            shrinkage_kappa_by_occ: Vec::new(),
            ebe_kappas: Vec::new(),
            ebe_kappa_occasions: Vec::new(),
            kappa_levels: Vec::new(),
            ebe_kappas_by_level: Vec::new(),
            saem_mu_ref_m_step_evals_saved: None,
            saem_n_subjects_hmc: None,
            saem_mh_accept_tail: None,
            mstep_optimizer_used: None,
            gradient_method_inner: String::new(),
            gradient_method_outer: String::new(),
            uses_ode_solver: false,
            ode_linear_exact: false,
            uses_sde: false,
            n_threads_used: 1,
            nlopt_missing_algorithms: Vec::new(),
            covariance_n_evals_estimated: None,
            trace_path: None,
            trace_csv: None,
            cov_fixed: Vec::new(),
            interface_extras: None,
            ebe_convergence_warnings: 0,
            max_unconverged_subjects: 0,
            total_ebe_fallbacks: 0,
            total_ebe_nm_polished: 0,
            covariance_status: CovarianceStatus::NotRequested,
            covariance_method: None,
            shrinkage_eta: Vec::new(),
            cond_dist: None,
            shrinkage_eps: f64::NAN,
            iwres_lag1_r: f64::NAN,
            dw_statistic: f64::NAN,
            wall_time_secs: 0.0,
            model_name: "test".to_string(),
            ferx_version: env!("CARGO_PKG_VERSION").to_string(),
            environment: crate::environment::EnvironmentInfo::default(),
            eta_param_info: Vec::new(),
            kappa_param_types: Vec::new(),
            kappa_distributions: Vec::new(),
            data_bindings: Default::default(),
            theta_transform: Vec::new(),
            theta_lower: Vec::new(),
            sigma_log_scale: Vec::new(),
            sigma_magnitude: Vec::new(),
            sigma_types,
            cov_eigenvalues: None,
            cov_condition_number: None,
            bic_inputs: Default::default(),
            profiled_blocks: Vec::new(),
            profiled_levels_at_bound: Vec::new(),
            held_at_bound: Vec::new(),
            eta_log_transformed: Vec::new(),
            omega_param_corr: None,
            omega_iov_param_corr: None,
            model_path: None,
            data_path: None,
            model_hash: None,
            data_hash: None,
            model_text: None,
            reader_settings: None,
            population_fingerprint: None,
            iov_occasion: None,
            theta_init: Vec::new(),
            omega_init: DMatrix::zeros(0, 0),
            sigma_init: Vec::new(),
            obs_time_range: None,
            final_gradient: None,
            final_gradient_source: None,
            optimizer: "bobyqa".to_string(),
            n_starts: 1,
            multi_start_seed: None,
            starts: Vec::new(),
            saem_seed: None,
            sir_seed: None,
            sir_settings: None,
            scoring_settings: None,
            imp_seed: None,
            npde_seed: None,
            npde_match: None,
            bloq_method: "drop".to_string(),
            outer_maxiter: 0,
            outer_gtol: 0.0,
            inits_from_nca: None,
            covariate_names: Vec::new(),
            input_columns: vec![],
            #[cfg(feature = "nn")]
            neural_networks: Vec::new(),
            covariate_table: None,
            exclusions: None,
            packed_estimate: None,
            mixture_overrides: None,
            mixture_override_params: Vec::new(),
            se_mixture_overrides: None,
            left_init: None,
            stationary_start: false,
            omega_is_diagonal: None,
            kappa_is_diagonal: None,
            newton_decrement: None,
            optimizer_stop: None,
            eval_budget_spent: false,
            evaluation_only: false,
        }
    }

    #[test]
    fn format_summary_contains_key_sections() {
        // Build a small-but-representative fit: two thetas (one fixed), a
        // diagonal 2×2 omega, one proportional sigma, a condition number,
        // shrinkage, and a warning — enough to exercise every section and the
        // fixed-label / CV% / %RSE branches.
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r.method = EstimationMethod::FoceI;
        r.method_chain = vec![EstimationMethod::FoceI];
        r.converged = true;
        r.ofv = 123.45;
        r.aic = Some(130.0);
        r.bic = Some(140.0);
        r.n_subjects = 12;
        r.n_obs = 96;
        r.n_parameters = 4;
        r.n_iterations = 7;
        r.theta = vec![1.5, 10.0];
        r.theta_names = vec!["CL".into(), "V".into()];
        r.theta_fixed = vec![false, true];
        r.se_theta = Some(vec![0.15, 0.0]);
        r.omega = DMatrix::from_row_slice(2, 2, &[0.09, 0.0, 0.0, 0.04]);
        r.eta_names = vec!["ETA_CL".into(), "ETA_V".into()];
        r.omega_fixed = vec![false, false];
        r.covariance_status = CovarianceStatus::Computed;
        r.cov_condition_number = Some(42.0);
        r.shrinkage_eta = vec![0.05, 0.10];
        r.shrinkage_eps = 0.08;
        r.wall_time_secs = 3.2;
        r.warnings = vec!["heads up".into()];

        let s = format_summary(&r);
        assert!(s.contains("ferx run summary — test"));
        assert!(s.contains("Method:     FOCEI"));
        assert!(s.contains("Converged:  YES"));
        assert!(s.contains("Subjects: 12   Observations: 96   Parameters: 4"));
        assert!(s.contains("OFV:  123.4500"));
        assert!(s.contains("--- THETA ---"));
        assert!(s.contains("%RSE"));
        // Free theta shows an SE; fixed theta is labelled and SE-suppressed.
        assert!(s.contains("CL"));
        assert!(s.contains("V [FIX]"));
        assert!(s.contains("--- OMEGA ---"));
        assert!(s.contains("ETA_CL"));
        assert!(s.contains("(CV% ="));
        assert!(s.contains("--- SIGMA (proportional) ---"));
        assert!(s.contains("Condition number: 42.0"));
        assert!(s.contains("Eta shrinkage:"));
        assert!(s.contains("EPS shrinkage: 8.0%"));
        assert!(s.contains("Warnings: 1"));
        assert!(s.contains("heads up"));
        // #1382 non-degeneracy for the test below: this fixture has no estimator,
        // so the bare forms are what an unlabelled result must still print.
        assert!(s.contains("  Covariance: computed\n"));
        assert!(s.contains("Condition number: 42.0\n"));
    }

    /// #1382: the printed summary names the estimator behind the SE column, the
    /// covariance status and the condition number.
    ///
    /// Three places, not one, and each is separately load-bearing: the SE note is
    /// the only thing on screen next to the `SE` column, the status line is where
    /// a reader looks for "did the covariance step work", and the condition number
    /// is the figure most often copied out on its own — 1.42e8 under `rsr` and
    /// 3.68e5 under `s` are the same fit, and only one is comparable to a given
    /// NONMEM run.
    ///
    /// The `format_summary_contains_key_sections` fixture above pins the
    /// *unlabelled* rendering of the same two lines, so this cannot pass by the
    /// suffix being unconditional.
    #[test]
    fn format_summary_names_the_covariance_estimator() {
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r.theta = vec![1.5];
        r.theta_names = vec!["CL".into()];
        r.theta_fixed = vec![false];
        r.se_theta = Some(vec![0.15]);
        r.covariance_status = CovarianceStatus::Computed;
        r.cov_condition_number = Some(1.42e8);
        r.covariance_method = Some(crate::types::CovarianceMethod::Sandwich);

        let s = format_summary(&r);
        assert!(
            s.contains("Standard errors from R⁻¹SR⁻¹ (covariance_method = rsr)"),
            "the SE column must say what was inverted:\n{s}"
        );
        assert!(
            s.contains("Covariance: computed (R⁻¹SR⁻¹, covariance_method = rsr)"),
            "the status line must name the estimator:\n{s}"
        );
        // The whole line, not the two halves (#1382 review): asserting
        // `contains("(covariance_method = rsr)")` separately from
        // `contains("Condition number: …")` passes on the *SE note's* suffix, so
        // deleting the suffix from this line alone left the test green. Verified
        // by deleting it: the split form passed, this form fails.
        assert!(
            s.contains("  Condition number: 142000000.0  (covariance_method = rsr)\n"),
            "the condition number must carry the estimator on its own line — it is \
             the figure most often copied out alone:\n{s}"
        );
    }

    /// #852: the fit YAML says which ODE path ran — both values on an ODE fit, and no key at
    /// all on an analytical one, where "exact linear: false" would read as "integrated".
    #[test]
    fn write_estimates_yaml_records_the_ode_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let yaml_for = |uses_ode: bool, exact: bool, name: &str| {
            let mut r = comprehensive_result();
            r.uses_ode_solver = uses_ode;
            r.ode_linear_exact = exact;
            let path = dir.path().join(name);
            write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
            std::fs::read_to_string(&path).expect("yaml read")
        };
        let exact = yaml_for(true, true, "exact.yaml");
        assert!(exact.contains("  ode_linear_exact: true\n"), "{exact}");
        let integrated = yaml_for(true, false, "integrated.yaml");
        assert!(integrated.contains("  ode_linear_exact: false\n"), "{integrated}");
        let analytical = yaml_for(false, false, "analytical.yaml");
        assert!(!analytical.contains("ode_linear_exact"), "{analytical}");
        // The tolerance the fit ran at (#2960), under the same gate.
        let mut r = comprehensive_result();
        r.scoring_settings = Some(crate::estimation::population_check::ScoringSettings {
            ode_abstol: 4e-10,
            ..Default::default()
        });
        for uses_ode in [true, false] {
            r.uses_ode_solver = uses_ode;
            let path = dir.path().join("abstol.yaml");
            write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
            let yaml = std::fs::read_to_string(&path).expect("yaml read");
            assert_eq!(yaml.contains("  ode_abstol: 4e-10\n"), uses_ode, "{yaml}");
        }
    }

    /// #1382: the fit YAML records the estimator, spelled as the `[fit_options]`
    /// token so it can be pasted straight back into a model file — and omits the
    /// key entirely when there is no matrix to label, rather than emitting a
    /// `null` that reads as a missing label for a number that exists.
    #[test]
    fn write_estimates_yaml_records_the_covariance_estimator() {
        let mut r = comprehensive_result();
        r.covariance_method = Some(crate::types::CovarianceMethod::CrossProduct);
        r.covariance_matrix = Some(DMatrix::identity(3, 3));

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("yaml read");
        assert!(
            yaml.contains("  covariance_method: s\n"),
            "the model block must record the estimator:\n{yaml}"
        );
        assert!(
            yaml.contains("  estimator: s # S⁻¹"),
            "the covariance_matrix block feeds bootstrap / SIR / uncertainty \
             propagation, which consume one of three different matrices:\n{yaml}"
        );

        // No matrix → no label anywhere, and no `null` key.
        let mut bare = comprehensive_result();
        bare.covariance_method = None;
        bare.covariance_matrix = None;
        let path2 = dir.path().join("bare.yaml");
        write_estimates_yaml(&bare, path2.to_str().unwrap()).expect("yaml write");
        let yaml2 = std::fs::read_to_string(&path2).expect("yaml read");
        assert!(
            !yaml2.contains("covariance_method:"),
            "an unlabelled fit must omit the key, not emit null:\n{yaml2}"
        );
    }

    /// #1934: |g|∞ is the largest *absolute* component, and a non-finite
    /// component poisons it instead of being dropped by `f64::max`. The NaN is
    /// placed first and last because a fold that only checks the incoming
    /// component (or only the accumulator) recovers on one of the two.
    #[test]
    fn final_gradient_max_abs_takes_the_largest_magnitude_and_keeps_nan() {
        let mut r = comprehensive_result();
        r.final_gradient = None;
        assert_eq!(final_gradient_max_abs(&r), None);
        r.final_gradient = Some(vec![0.1, -2.0, 1.5]);
        assert_eq!(final_gradient_max_abs(&r), Some(2.0));
        for g in [vec![f64::NAN, 1.0, 2.0], vec![1.0, 2.0, f64::NAN], vec![1.0, f64::INFINITY]] {
            r.final_gradient = Some(g.clone());
            assert!(
                final_gradient_max_abs(&r).unwrap().is_nan(),
                "{g:?} must report NaN, not the finite components' max"
            );
        }
    }

    /// #1934: `ferx summary` prints |g|∞ and its source on the line right under
    /// `Converged:`, and prints no such line when the fit reported no gradient.
    /// Both sides in one test, so a line made unconditional (or never printed)
    /// fails here. `print_results` shares `final_gradient_line`; the CLI test
    /// `fit_with_data_writes_outputs_and_bundle` pins that it is called.
    #[test]
    fn format_summary_prints_the_final_gradient_under_converged() {
        let mut r = comprehensive_result();
        r.converged = true;
        r.final_gradient = Some(vec![1.14, -0.497, 0.0083]);
        r.final_gradient_source = Some("optimizer".into());
        let s = format_summary(&r);
        assert!(
            s.contains(
                "Converged:  YES\nFinal gradient: |g|∞ = 1.140e0 \
                 (packed coordinates, source: optimizer)\n"
            ),
            "{s}"
        );

        r.final_gradient = None;
        r.final_gradient_source = None;
        let s = format_summary(&r);
        assert!(!s.contains("Final gradient"), "{s}");
    }

    /// #2799: three results, one per status, with the reason sets the classifier gives.
    fn status_cases() -> Vec<(&'static str, FitResult)> {
        use crate::types::{classify_warning, HeldAtBound, HeldReason, ParameterKind};
        let base = || {
            let mut r = comprehensive_result();
            r.warnings.clear();
            r.warnings_structured.clear();
            r.held_at_bound.clear();
            r.eval_budget_spent = false;
            r.evaluation_only = false;
            r.covariance_status = crate::types::CovarianceStatus::Computed;
            r
        };
        let mut converged = base();
        converged.converged = true;
        // Bill's shape (#2799 plan row 7): converged, step failed, a collapse it did not hold.
        let mut issues = base();
        issues.converged = true;
        issues.covariance_status = crate::types::CovarianceStatus::Failed;
        issues.cov_fixed.clear();
        issues.held_at_bound = vec![HeldAtBound {
            name: "ETA_STUDY".into(),
            kind: ParameterKind::Omega,
            index: 0,
            packed_index: 3,
            reason: HeldReason::CollapsedAtGuard,
            class: None,
        }];
        let w = "Covariance step failed: Hessian is not positive definite".to_string();
        issues.warnings_structured = vec![classify_warning(&w)];
        issues.warnings = vec![w];
        let mut eval = base();
        eval.converged = false;
        eval.evaluation_only = true;
        vec![("converged", converged), ("issues", issues), ("evaluation only", eval)]
    }

    /// #2799: `ferx summary` prints the `Status:` line, after `Final gradient:` (whose
    /// adjacency to `Converged:` #1934 pins) and before `Iterations:`, one case per status:
    /// no parentheses on an empty list, the reasons in order otherwise. `print_results` shares
    /// `status_line`. Mutation: drop the line from `format_summary` → every case.
    #[test]
    fn format_summary_prints_the_status_line() {
        let want = [
            "Status:     CONVERGED\n",
            "Status:     CONVERGED WITH ISSUES (covariance_failed, collapsed_at_guard: ETA_STUDY)\n",
            "Status:     NOT CONVERGED (evaluation_only)\n",
        ];
        for ((name, mut r), line) in status_cases().into_iter().zip(want) {
            r.final_gradient = Some(vec![1.0e-3]);
            r.final_gradient_source = Some("optimizer".into());
            let s = format_summary(&r);
            assert!(s.contains(line), "{name}: {s}");
            assert!(!s.contains("()"), "{name}: {s}");
            let at = |needle: &str| s.find(needle).unwrap_or_else(|| panic!("{needle}: {s}"));
            assert!(
                at("Final gradient:") < at("Status:") && at("Status:") < at("Iterations:"),
                "{name}: {s}"
            );
        }
    }

    /// #2799: the fit YAML writes `status:` and `status_reasons:` in the `model:` block,
    /// always, one case per status (`[]` on an empty list). Mutation: drop either line → every
    /// case.
    #[test]
    fn estimates_yaml_writes_status_and_reasons() {
        let dir = tempfile::tempdir().expect("tempdir");
        let want = [
            ("converged", "[]"),
            ("converged_with_issues", r#"["covariance_failed", "collapsed_at_guard: ETA_STUDY"]"#),
            ("not_converged", r#"["evaluation_only"]"#),
        ];
        for ((name, r), (token, reasons)) in status_cases().into_iter().zip(want) {
            let path = dir.path().join(format!("{token}.yaml"));
            write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
            let yaml = std::fs::read_to_string(&path).expect("yaml read");
            assert!(yaml.contains(&format!("  status: {token}\n")), "{name}: {yaml}");
            assert!(yaml.contains(&format!("  status_reasons: {reasons}\n")), "{name}: {yaml}");
        }
    }

    /// #2785: the fit YAML records the Newton decrement and the NLopt stop state in the
    /// `model:` block, beside the verdict they qualify, and omits each when the fit has none.
    #[test]
    fn write_estimates_yaml_records_the_decrement_and_the_stop_state() {
        let dir = tempfile::tempdir().expect("tempdir");
        let yaml_of = |d: Option<f64>, stop: Option<&str>, name: &str| {
            let mut r = comprehensive_result();
            r.newton_decrement = d;
            r.optimizer_stop = stop.map(String::from);
            let path = dir.path().join(name);
            write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
            std::fs::read_to_string(&path).expect("yaml read")
        };
        let yaml = yaml_of(Some(337.4), Some("Failure"), "both.yaml");
        assert!(yaml.contains("  newton_decrement: 3.374000e+2\n"), "{yaml}");
        assert!(yaml.contains("  optimizer_stop: Failure\n"), "{yaml}");
        let yaml = yaml_of(Some(f64::NAN), None, "nan.yaml");
        assert!(yaml.contains("  newton_decrement: .nan\n"), "{yaml}");
        assert!(!yaml.contains("optimizer_stop"), "{yaml}");
        let yaml = yaml_of(None, None, "none.yaml");
        assert!(!yaml.contains("newton_decrement"), "{yaml}");
    }

    /// #1934: the fit YAML records |g|∞ and its source in the `model:` block,
    /// omits both keys when there is no gradient, and spells a non-finite norm
    /// as YAML's `.nan` rather than Rust's `NaN` (a string to a YAML reader), and
    /// writes a non-negative exponent with its `+` — `1.140000e0` is a string too.
    #[test]
    fn write_estimates_yaml_records_the_final_gradient() {
        let dir = tempfile::tempdir().expect("tempdir");
        let yaml_of = |g: Option<Vec<f64>>, src: Option<&str>, name: &str| {
            let mut r = comprehensive_result();
            r.final_gradient = g;
            r.final_gradient_source = src.map(String::from);
            let path = dir.path().join(name);
            write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
            std::fs::read_to_string(&path).expect("yaml read")
        };

        let yaml = yaml_of(Some(vec![-1.14, 0.5]), Some("finite_difference"), "g.yaml");
        assert!(
            yaml.contains(
                "  final_gradient_max_abs: 1.140000e+0\n  final_gradient_source: finite_difference\n"
            ),
            "{yaml}"
        );

        let yaml = yaml_of(None, None, "none.yaml");
        assert!(!yaml.contains("final_gradient"), "{yaml}");

        let yaml = yaml_of(Some(vec![f64::NAN]), Some("optimizer"), "nan.yaml");
        assert!(yaml.contains("  final_gradient_max_abs: .nan\n"), "{yaml}");
    }

    #[test]
    fn block_summary_reports_min_median_max_over_the_sorted_values() {
        // The median is the lower of the two middle values on an even count —
        // these are a nuisance block, not a quantity anyone interpolates.
        assert_eq!(block_summary(&[3.0, -1.0, 2.0]), (-1.0, 2.0, 3.0));
        assert_eq!(block_summary(&[4.0, 1.0, 3.0, 2.0]), (1.0, 2.0, 4.0));
        assert_eq!(block_summary(&[7.5]), (7.5, 7.5, 7.5));
    }

    #[test]
    fn block_summary_of_an_empty_slice_is_nan_not_a_panic() {
        // Public since #1812: a binding can hand it any slice, so the empty case
        // must not index out of bounds.
        let (mn, md, mx) = block_summary(&[]);
        assert!(mn.is_nan() && md.is_nan() && mx.is_nan());
    }

    #[test]
    fn a_small_block_stays_inline_in_the_theta_table() {
        // Below `THETA_BLOCK_COMPACT_MIN` the behaviour must be exactly what it
        // was before level blocks existed: one row per θ, no block section.
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        let n = THETA_BLOCK_COMPACT_MIN - 1;
        r.theta = (1..=n).map(|i| i as f64).collect();
        r.theta_names = (1..=n).map(|i| format!("SMALL[L={i}]")).collect();
        r.theta_fixed = vec![false; n];
        r.se_theta = None;

        assert!(compact_theta_blocks(&r.theta_names).is_empty());
        let summary = format_summary(&r);
        assert!(!summary.contains("THETA BLOCKS"), "{summary}");
        assert!(summary.contains("SMALL[L=1]"), "{summary}");
    }

    #[test]
    fn print_results_renders_the_compact_block_section() {
        // `print_results` writes to stderr, so this asserts it runs the block
        // branch without panicking on the slicing rather than on its text —
        // the YAML and summary paths above cover the wording.
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        let n = THETA_BLOCK_COMPACT_MIN + 2;
        r.theta = (1..=n).map(|i| i as f64).collect();
        r.theta_names = (1..=n).map(|i| format!("PLACEBO[L={i}]")).collect();
        r.theta_fixed = vec![false; n];
        r.se_theta = Some(vec![0.01; n]);
        print_results(&r);

        let blocks = compact_theta_blocks(&r.theta_names);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].1.len(), n);
    }

    #[test]
    fn two_adjacent_blocks_are_reported_separately() {
        // Runs are keyed on the name before the bracket, so two blocks sitting
        // next to each other in the θ vector must not merge into one.
        let n = THETA_BLOCK_COMPACT_MIN;
        let mut names: Vec<String> = (1..=n).map(|i| format!("A[L={i}]")).collect();
        names.extend((1..=n).map(|i| format!("B[L={i}]")));
        let blocks = compact_theta_blocks(&names);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].0, "A");
        assert_eq!(blocks[1].0, "B");
        assert_eq!(blocks[0].1, 0..n);
        assert_eq!(blocks[1].1, n..2 * n);
    }

    #[test]
    fn compact_theta_output_reports_free_coefficients_not_levels() {
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r.theta = (1..=21).map(|i| i as f64).collect();
        r.theta_names = (1..=21).map(|i| format!("PLACEBO[L={i}]")).collect();
        r.theta_fixed = vec![false; 21];
        r.se_theta = None;

        let summary = format_summary(&r);
        assert!(summary.contains("PLACEBO  21 free coefficients"));
        assert!(!summary.contains("PLACEBO  21 levels"));

        let file = tempfile::NamedTempFile::new().unwrap();
        write_estimates_yaml(&r, file.path().to_str().unwrap()).unwrap();
        let yaml = std::fs::read_to_string(file.path()).unwrap();
        assert!(yaml.contains("n_free_coefficients: 21"));
        assert!(yaml.contains("coefficients:"));
        assert!(!yaml.contains("n_levels:"));
    }

    /// #1065: a profiled block says so on its console line and in the YAML, both
    /// as a list (which also covers a block too small to compact) and on its compact
    /// entry. An unprofiled block, beside it, says nothing of the kind.
    #[test]
    fn a_profiled_block_is_reported_as_profiled_in_the_console_and_yaml() {
        let n = THETA_BLOCK_COMPACT_MIN + 1;
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r.theta = (1..=2 * n).map(|i| i as f64).collect();
        r.theta_names = (1..=n)
            .map(|i| format!("PLACEBO[L={i}]"))
            .chain((1..=n).map(|i| format!("ARMFX[L={i}]")))
            .collect();
        r.theta_fixed = vec![false; 2 * n];
        r.se_theta = None;
        r.profiled_blocks = vec!["PLACEBO".to_string()];

        let blocks = compact_theta_blocks(&r.theta_names);
        let console = format_theta_blocks_section(&r, &blocks, "");
        assert!(
            console.contains("PLACEBO  21 free coefficients, profiled (not searched)   min"),
            "{console}"
        );
        assert!(console.contains("ARMFX  21 free coefficients   min"), "{console}");

        let file = tempfile::NamedTempFile::new().unwrap();
        write_estimates_yaml(&r, file.path().to_str().unwrap()).unwrap();
        let yaml = std::fs::read_to_string(file.path()).unwrap();
        assert!(yaml.contains("\nprofiled_blocks: [PLACEBO]\n"), "{yaml}");
        assert_eq!(yaml.matches("    profiled: true\n").count(), 1, "{yaml}");
        let placebo = &yaml[yaml.find("  PLACEBO:").unwrap()..yaml.find("  ARMFX:").unwrap()];
        assert!(placebo.contains("    profiled: true\n"), "{placebo}");

        r.profiled_blocks.clear();
        let file = tempfile::NamedTempFile::new().unwrap();
        write_estimates_yaml(&r, file.path().to_str().unwrap()).unwrap();
        let yaml = std::fs::read_to_string(file.path()).unwrap();
        assert!(!yaml.contains("profiled"), "{yaml}");
    }

    /// #2112: a profiled level the covariance step held on its bound prints no SE — `N/A`
    /// in the console table, `se: ~` with `at_bound: true` in the YAML — for a block small
    /// enough to print as θ rows and for a compacted one alike, while a free level beside
    /// it keeps its SE. Its value is still printed: it was estimated, not FIXed. The console
    /// cells are `format_summary`'s; `print_results` writes the same `theta_row_cells`.
    #[test]
    fn a_profiled_level_held_on_its_bound_prints_no_se() {
        let n = THETA_BLOCK_COMPACT_MIN + 1;
        for (levels, compact) in [(2, false), (n, true)] {
            let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
            r.theta = (1..=levels).map(|i| i as f64 / 4.0).collect();
            r.theta_names = (1..=levels).map(|i| format!("PLACEBO[L={i}]")).collect();
            r.theta_fixed = vec![false; levels];
            r.se_theta = Some(vec![0.125; levels]);
            r.se_theta.as_mut().unwrap()[1] = 0.0;
            r.profiled_blocks = vec!["PLACEBO".to_string()];
            r.profiled_levels_at_bound = vec![1];
            assert_eq!(!compact_theta_blocks(&r.theta_names).is_empty(), compact);

            let file = tempfile::NamedTempFile::new().unwrap();
            write_estimates_yaml(&r, file.path().to_str().unwrap()).unwrap();
            let yaml = top_level_yaml(&std::fs::read_to_string(file.path()).unwrap());
            if compact {
                assert!(
                    yaml.contains(
                        "      - { label: \"L=2\", estimate: 0.500000, at_bound: true, se: ~, \
                         rse_pct: ~, held: profiled_bound }\n"
                    ),
                    "{yaml}"
                );
                assert!(
                    yaml.contains("      - { label: \"L=1\", estimate: 0.250000, se: 0.125000, "),
                    "{yaml}"
                );
            } else {
                assert!(
                    yaml.contains(
                        "  PLACEBO[L=2]:\n    estimate: 0.500000\n    at_bound: true\n    se: ~\n    \
                         rse_pct: ~\n    held: profiled_bound\n"
                    ),
                    "{yaml}"
                );
                assert!(
                    yaml.contains("  PLACEBO[L=1]:\n    estimate: 0.250000\n    se: 0.125000\n"),
                    "{yaml}"
                );
                let summary = format_summary(&r);
                let row = |name: &str| {
                    summary
                        .lines()
                        .find(|l| l.trim_start().starts_with(name))
                        .unwrap_or_else(|| panic!("{name}: {summary}"))
                        .split_whitespace()
                        .collect::<Vec<_>>()
                };
                assert_eq!(row("PLACEBO[L=2]"), ["PLACEBO[L=2]", "0.500000", "N/A", "N/A"]);
                assert_eq!(row("PLACEBO[L=1]")[2], "0.125000");
            }
            assert_eq!(yaml.matches("at_bound: true").count(), 1, "{yaml}");
            assert!(!yaml.contains("fixed: true"), "{yaml}");
        }
    }

    /// T4 (#2809): a `[mixture]` override entry names its base `(kind, index)`, so
    /// `se_held` must skip it — or the base's SE prints `N/A` in every renderer — while a
    /// base entry at the same `(kind, index)` still counts (both sides of the gate).
    #[test]
    fn se_held_never_reads_a_mixture_override_entry_as_its_base() {
        let mut r = crate::types::test_helpers::minimal_fit_result();
        let entry = |name: &str, class| HeldAtBound {
            name: name.into(),
            kind: ParameterKind::Omega,
            index: 0,
            packed_index: 3,
            reason: HeldReason::CollapsedAtGuard,
            class,
        };
        r.held_at_bound = vec![entry("eta_CL_MIX2", Some(2))];
        assert_eq!(se_held(&r, ParameterKind::Omega, 0), None);
        let table = parameter_table(&r);
        let row =
            table.lines().find(|l| l.starts_with("eta_CL ")).unwrap_or_else(|| panic!("{table}"));
        assert!(!row.contains("N/A"), "{table}");
        assert!(row.contains("0.010000"), "{table}");

        r.held_at_bound = vec![entry("eta_CL", None)];
        assert_eq!(se_held(&r, ParameterKind::Omega, 0), Some(HeldReason::CollapsedAtGuard));
    }

    /// #2797 test 2: every renderer reads `se_held`, for every kind × reason. A held row
    /// prints `N/A` (console and parameter table) or `se: ~` plus `held: <reason>` (YAML),
    /// a profiled level keeps its `at_bound: true`, and — the negative — a row that is not
    /// held prints its number. The stored SE of a held row is deliberately non-zero here,
    /// so a renderer that reads the number instead of the list prints it and fails.
    #[test]
    fn a_held_parameter_prints_no_se_in_every_renderer() {
        use crate::types::{HeldAtBound, HeldReason, ParameterKind};
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1, 0.2]);
        r.sigma_names = vec!["PROP_A".into(), "PROP_B".into()];
        r.sigma_fixed = vec![false; 2];
        r.se_sigma = Some(vec![0.0123, 0.0456]);
        r.theta = vec![0.5, 2.0, 3.0];
        r.theta_names = vec!["TVCL".into(), "TVV".into(), "TVKA".into()];
        r.theta_fixed = vec![false; 3];
        r.se_theta = Some(vec![0.0311, 0.0322, 0.0333]);
        r.eta_names = vec!["ETA_CL".into(), "ETA_KA".into()];
        r.omega = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![0.09, 6.1e-6]));
        r.omega_fixed = vec![false; 2];
        r.se_omega = Some(vec![0.0177, 0.0188]);
        r.kappa_names = vec!["K_CL".into(), "K_KA".into()];
        r.omega_iov =
            Some(DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![0.04, 6.1e-6])));
        r.kappa_fixed = vec![false; 2];
        r.se_kappa = Some(vec![0.0144, 0.0155]);
        let held = |name: &str, kind, index, packed_index, reason| HeldAtBound {
            name: name.into(),
            kind,
            index,
            packed_index,
            reason,
            class: None,
        };
        r.held_at_bound = vec![
            held("TVV", ParameterKind::Theta, 1, 1, HeldReason::ProfiledBound),
            held("TVKA", ParameterKind::Theta, 2, 2, HeldReason::CollapsedAtGuard),
            held("ETA_KA", ParameterKind::Omega, 1, 4, HeldReason::CollapsedAtGuard),
            held("PROP_B", ParameterKind::Sigma, 1, 6, HeldReason::CollapsedAtGuard),
            held("K_KA", ParameterKind::Kappa, 1, 8, HeldReason::CollapsedAtGuard),
        ];
        // The predicate itself, each kind × reason, and its negative.
        assert_eq!(se_held(&r, ParameterKind::Theta, 1), Some(HeldReason::ProfiledBound));
        assert_eq!(se_held(&r, ParameterKind::Theta, 2), Some(HeldReason::CollapsedAtGuard));
        assert_eq!(se_held(&r, ParameterKind::Theta, 0), None);
        assert_eq!(se_held(&r, ParameterKind::Omega, 1), Some(HeldReason::CollapsedAtGuard));
        assert_eq!(se_held(&r, ParameterKind::Omega, 0), None);
        assert_eq!(se_held(&r, ParameterKind::Sigma, 1), Some(HeldReason::CollapsedAtGuard));
        assert_eq!(se_held(&r, ParameterKind::Kappa, 1), Some(HeldReason::CollapsedAtGuard));
        assert_eq!(se_held(&r, ParameterKind::Kappa, 0), None);

        // Console (`format_summary`, whose rows `print_results` shares).
        let summary = format_summary(&r);
        let line = |name: &str| {
            summary
                .lines()
                .find(|l| l.trim_start().starts_with(&format!("{name} ")))
                .unwrap_or_else(|| panic!("{name}: {summary}"))
                .to_string()
        };
        for name in ["TVV", "TVKA"] {
            assert_eq!(
                line(name).split_whitespace().collect::<Vec<_>>()[2..],
                ["N/A", "N/A"],
                "{summary}"
            );
        }
        assert!(line("TVCL").contains("0.031100"), "{summary}");
        assert!(line("ETA_KA").ends_with("SE = N/A"), "{summary}");
        assert!(line("ETA_CL").contains("SE = 0.017700"), "{summary}");
        assert!(line("PROP_B").ends_with("SE = N/A"), "{summary}");
        assert!(line("PROP_A").ends_with("SE = 0.012300"), "{summary}");
        let print = format_kappa_rows(&r);
        assert!(print.contains("SE = N/A"), "{print}");
        assert!(print.contains("SE = 0.014400"), "{print}");
        assert!(!print.contains("0.015500"), "{print}");

        // Parameter table.
        let table = parameter_table(&r);
        let cells = |name: &str| {
            let l = table
                .lines()
                .find(|l| l.starts_with(&format!("{name} ")))
                .unwrap_or_else(|| panic!("{name}: {table}"));
            l.split_whitespace().collect::<Vec<_>>()[2..4].join(" ")
        };
        for name in ["TVV", "TVKA", "ETA_KA", "PROP_B", "K_KA"] {
            assert_eq!(cells(name), "N/A N/A", "{name}: {table}");
        }
        for (name, se) in [
            ("TVCL", "0.031100"),
            ("ETA_CL", "0.017700"),
            ("PROP_A", "0.012300"),
            ("K_CL", "0.014400"),
        ] {
            assert!(cells(name).starts_with(se), "{name}: {table}");
        }

        // YAML.
        let file = tempfile::NamedTempFile::new().unwrap();
        write_estimates_yaml(&r, file.path().to_str().unwrap()).unwrap();
        let yaml = top_level_yaml(&std::fs::read_to_string(file.path()).unwrap());
        assert!(
            yaml.contains("  TVV:\n    estimate: 2.000000\n    at_bound: true\n    se: ~\n    rse_pct: ~\n    held: profiled_bound\n"),
            "{yaml}"
        );
        assert!(
            yaml.contains("  TVKA:\n    estimate: 3.000000\n    se: ~\n    rse_pct: ~\n    held: collapsed_at_guard\n"),
            "{yaml}"
        );
        for name in ["ETA_KA", "PROP_B", "K_KA"] {
            let block = yaml
                .split(&format!("  {name}:\n"))
                .nth(1)
                .unwrap_or_else(|| panic!("{name}: {yaml}"));
            let block: Vec<&str> = block.lines().take_while(|l| l.starts_with("    ")).collect();
            let block = block.join("\n");
            assert!(block.contains("    se: ~\n    held: collapsed_at_guard"), "{name}: {block}");
        }
        assert!(yaml.contains("    se: 0.017700\n"), "{yaml}");
        assert!(yaml.contains("    se: 0.012300\n"), "{yaml}");
        assert!(yaml.contains("    se: 0.014400\n"), "{yaml}");
        assert!(!yaml.contains("0.018800") && !yaml.contains("0.045600"), "{yaml}");
        assert_eq!(yaml.matches("at_bound: true").count(), 1, "{yaml}");
        assert_eq!(yaml.matches("held: collapsed_at_guard").count(), 4, "{yaml}");
    }

    #[test]
    fn compact_theta_block_never_counts_a_fix_coefficient_as_free() {
        // #1891: a FIX θ is not free. A level block's `FIX` fixes every level; a
        // single θ can be fixed through `theta_fixed`, so a block may be partly
        // fixed. min/median/max cover every coefficient — the FIX values are the
        // ones the model predicts with — so fixing the three smallest leaves
        // `min 1.0000`; a summary over free levels only would read `min 4.0000`.
        //
        // Two scalar θs sit before the block, as they do in a real model, so the
        // block does not start at θ index 0: `V` is FIX and both are far outside
        // the block's values, so reading the block by relative index (`0..n`)
        // miscounts the FIX levels and moves min/max.
        let n = THETA_BLOCK_COMPACT_MIN + 1;
        let cases: [(&str, Vec<bool>, &str, usize, usize); 3] = [
            (
                "free",
                vec![false; n],
                "PLACEBO  21 free coefficients   min 1.0000  median 11.0000  max 21.0000",
                21,
                0,
            ),
            (
                "fully FIX",
                vec![true; n],
                "PLACEBO  0 free, 21 FIX coefficients   min 1.0000  median 11.0000  max 21.0000",
                0,
                21,
            ),
            (
                "partly FIX",
                (0..n).map(|i| i < 3).collect(),
                "PLACEBO  18 free, 3 FIX coefficients   min 1.0000  median 11.0000  max 21.0000",
                18,
                3,
            ),
        ];
        for (case, fixed, line, n_free, n_fixed) in cases {
            let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
            r.theta = [100.0, 200.0].into_iter().chain((1..=n).map(|i| i as f64)).collect();
            r.theta_names = ["CL".to_string(), "V".to_string()]
                .into_iter()
                .chain((1..=n).map(|i| format!("PLACEBO[L={i}]")))
                .collect();
            r.theta_fixed = [false, true].into_iter().chain(fixed.clone()).collect();
            r.se_theta = Some(vec![0.5; n + 2]);
            let blocks = compact_theta_blocks(&r.theta_names);
            assert_eq!(blocks, vec![("PLACEBO".to_string(), 2..n + 2)]);

            // Console: `print_results` prints this section verbatim to stderr.
            assert_eq!(
                format_theta_blocks_section(&r, &blocks, ""),
                format!("\n--- THETA BLOCKS ---\n{line}\n"),
                "{case}: console"
            );

            let summary = format_summary(&r);
            assert!(summary.contains(&format!("  {line}\n")), "{case}: summary\n{summary}");

            let file = tempfile::NamedTempFile::new().unwrap();
            write_estimates_yaml(&r, file.path().to_str().unwrap()).unwrap();
            let yaml = std::fs::read_to_string(file.path()).unwrap();
            assert!(
                yaml.contains(&format!(
                    "    n_free_coefficients: {n_free}\n    n_fixed_coefficients: {n_fixed}\n    min: 1.000000\n"
                )),
                "{case}: yaml counts\n{yaml}"
            );
            // Each coefficient says whether it was estimated: a FIX one carries
            // `fixed: true` and no SE, a free one its SE.
            for (i, &is_fixed) in fixed.iter().enumerate() {
                let entry = if is_fixed {
                    format!(
                        "label: \"L={}\", estimate: {:.6}, fixed: true, se: ~, rse_pct: ~ }}",
                        i + 1,
                        (i + 1) as f64
                    )
                } else {
                    format!(
                        "label: \"L={}\", estimate: {:.6}, se: 0.500000,",
                        i + 1,
                        (i + 1) as f64
                    )
                };
                assert!(yaml.contains(&entry), "{case}: yaml entry {i}\n{yaml}");
            }
        }
    }

    #[test]
    fn format_summary_block_omega_shows_correlation() {
        // A correlated (block) omega must surface a `corr(...)` line.
        let mut r = make_sigma_only_result(ErrorModel::Additive, vec![1.0]);
        r.theta = vec![2.0];
        r.theta_names = vec!["CL".into()];
        r.theta_fixed = vec![false];
        r.omega = DMatrix::from_row_slice(2, 2, &[0.09, 0.03, 0.03, 0.04]);
        r.eta_names = vec!["ETA_CL".into(), "ETA_V".into()];
        r.omega_fixed = vec![false, false];

        let s = format_summary(&r);
        assert!(s.contains("corr(ETA_V, ETA_CL) ="));
    }

    #[test]
    fn format_summary_no_cov_suppresses_cv_and_rse() {
        // Failed covariance → no SE table, CV% suppressed, method chain shown,
        // fixed omega/sigma labelled, no condition number, no warnings.
        let mut r = make_sigma_only_result(ErrorModel::Additive, vec![0.5]);
        r.method = EstimationMethod::FoceI;
        r.method_chain = vec![EstimationMethod::Saem, EstimationMethod::FoceI];
        r.converged = false;
        r.theta = vec![1.5];
        r.theta_names = vec!["CL".into()];
        r.theta_fixed = vec![false];
        r.se_theta = None;
        r.omega = DMatrix::from_row_slice(1, 1, &[0.09]);
        r.eta_names = vec!["ETA_CL".into()];
        r.omega_fixed = vec![true];
        r.sigma_fixed = vec![true];
        r.covariance_status = CovarianceStatus::Failed;
        r.cov_condition_number = None;
        r.shrinkage_eta = vec![f64::NAN];
        r.shrinkage_eps = f64::NAN;

        let s = format_summary(&r);
        // Method chain joined with the arrow.
        assert!(s.contains("SAEM → FOCEI"));
        assert!(s.contains("Converged:  NO"));
        // No se_theta → N/A in the %RSE column, no CV% under failed covariance.
        assert!(s.contains("N/A"));
        assert!(!s.contains("CV% ="));
        // Fixed omega/sigma are [FIX]-labelled; condition number omitted.
        assert!(s.contains("ETA_CL [FIX]"));
        assert!(!s.contains("Condition number"));
        // No finite shrinkage or warnings → those lines are absent.
        assert!(!s.contains("Eta shrinkage:"));
        assert!(!s.contains("EPS shrinkage:"));
        assert!(!s.contains("Warnings:"));
    }

    fn yaml_for(error_model: ErrorModel, sigma: Vec<f64>) -> String {
        let result = make_sigma_only_result(error_model, sigma);
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&result, path.to_str().unwrap()).expect("yaml write");
        std::fs::read_to_string(&path).expect("yaml read")
    }

    // ─── Option E: NN-aware fit YAML rendering ───────────────────────────

    /// Build a minimal FitResult with one `[covariate_nn]` block worth of
    /// theta entries so we can exercise the YAML writer's compact rendering.
    #[cfg(feature = "nn")]
    fn make_nn_result() -> FitResult {
        // 1 user theta (TVKA) + a 2->3->2 NN: W_1 6, b_1 3, W_2 6, b_2 2 → 17 weights.
        let mut theta = vec![1.5_f64];
        let mut theta_names = vec!["TVKA".to_string()];
        // NN weight names — pattern: W_<NAME>_<l>_<i>_<j>, B_<NAME>_<l>_<i>.
        for l in 1..3 {
            let (n_l, n_lm1) = if l == 1 { (3, 2) } else { (2, 3) };
            for i in 1..=n_l {
                for j in 1..=n_lm1 {
                    theta.push(0.1 * (i + j) as f64);
                    theta_names.push(format!("W_TYPICAL_PK_{}_{}_{}", l, i, j));
                }
            }
            for i in 1..=n_l {
                theta.push(0.01 * i as f64);
                theta_names.push(format!("B_TYPICAL_PK_{}_{}", l, i));
            }
        }
        let n = theta.len();
        let theta_fixed = vec![false; n];

        let mut base = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        base.theta = theta;
        base.theta_names = theta_names;
        base.theta_fixed = theta_fixed;
        base.neural_networks = vec![NeuralNetworkInfo {
            name: "TYPICAL_PK".to_string(),
            shape: vec![2, 3, 2],
            hidden_activation: "tanh".to_string(),
            output_activation: "softplus".to_string(),
            n_weights: 17,
            weights_offset: 1,
            input_names: vec!["WT".to_string(), "CRCL".to_string()],
            output_names: vec!["CL".to_string(), "V".to_string()],
            input_center: vec![0.0, 0.0],
            input_scale: vec![1.0, 1.0],
        }];
        base
    }

    /// #1758: the SIR block names the settings its intervals came from — the
    /// console line and the YAML `settings:` map — and says nothing when the fit
    /// carries no record. Mutations: drop the console `if let` or the YAML block
    /// (their assertions die); swap any two fields in either (the values are
    /// all distinct, so the strings differ).
    #[test]
    fn sir_block_reports_the_settings_it_ran_under() {
        let st = crate::estimation::sir_settings::SirSettings {
            samples: 200,
            resamples: 100,
            seed: 7,
            df: 3.0,
            scale: crate::types::SirScale::Natural,
            ..Default::default()
        };
        assert_eq!(
            sir_settings_line(&st),
            "Settings: scale natural, df 3, 200 samples / 100 resamples, seed 7"
        );

        let write = |result: &FitResult| {
            let dir = tempfile::tempdir().expect("tempdir");
            let path = dir.path().join("fit.yaml");
            write_estimates_yaml(result, path.to_str().unwrap()).expect("yaml write");
            std::fs::read_to_string(&path).expect("yaml read")
        };
        let mut r = crate::types::test_helpers::minimal_fit_result();
        r.sir_ess = Some(82.5);
        r.sir_ci_theta = Some(vec![(1.0, 2.0)]);
        let bare = write(&r);
        assert!(bare.contains("\nsir:"), "{bare}");
        assert!(!bare.contains("  settings:"), "no record, no settings block:\n{bare}");

        r.sir_settings = Some(st);
        let yaml = write(&r);
        assert!(
            yaml.contains(
                "\nsir:\n  settings:\n    scale: natural\n    df: 3\n    samples: 200\n    \
                 resamples: 100\n    seed: 7\n  effective_sample_size: 82.5\n"
            ),
            "{yaml}"
        );
    }

    /// The fitted weights are only interpretable alongside the `(x − center) / scale` they
    /// were fitted under, so a normalised network must report both vectors — and an
    /// un-normalised one must not grow two identity lines it never needed.
    #[cfg(feature = "nn")]
    #[test]
    fn yaml_reports_nn_normalization_only_when_the_model_declares_it() {
        let write = |result: &FitResult| {
            let dir = tempfile::tempdir().expect("tempdir");
            let path = dir.path().join("fit.yaml");
            write_estimates_yaml(result, path.to_str().unwrap()).expect("yaml write");
            std::fs::read_to_string(&path).expect("yaml read")
        };

        // Identity transform (the default): no `center:` / `scale:` lines at all.
        let plain = write(&make_nn_result());
        assert!(
            !plain.contains("    center: ["),
            "an un-normalised network must not report a center:\n{plain}"
        );
        assert!(
            !plain.contains("    scale: ["),
            "an un-normalised network must not report a scale:\n{plain}"
        );

        // Declared normalisation: both vectors, in input order.
        let mut result = make_nn_result();
        result.neural_networks[0].input_center = vec![70.0, 90.0];
        result.neural_networks[0].input_scale = vec![15.0, 30.0];
        let yaml = write(&result);
        assert!(
            yaml.contains("    center: [70.000000, 90.000000]"),
            "center missing or misformatted:\n{yaml}"
        );
        assert!(
            yaml.contains("    scale: [15.000000, 30.000000]"),
            "scale missing or misformatted:\n{yaml}"
        );
    }

    #[cfg(feature = "nn")]
    #[test]
    fn yaml_collapses_nn_weight_thetas_into_summary_section() {
        let result = make_nn_result();
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&result, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("yaml read");

        // The user-declared theta (TVKA) is still in the per-theta listing.
        assert!(yaml.contains("  TVKA:"), "TVKA must appear in theta section:\n{yaml}");

        // None of the 17 NN-weight thetas appear in the per-theta listing.
        for layer in 1..3 {
            let n_l = if layer == 1 { 3 } else { 2 };
            let n_lm1 = if layer == 1 { 2 } else { 3 };
            for i in 1..=n_l {
                for j in 1..=n_lm1 {
                    let name = format!("W_TYPICAL_PK_{}_{}_{}:", layer, i, j);
                    assert!(
                        !yaml.contains(&name),
                        "NN weight `{}` should NOT appear in per-theta section:\n{yaml}",
                        name
                    );
                }
            }
        }

        // The compact `neural_networks:` section IS present.
        assert!(yaml.contains("\nneural_networks:"), "neural_networks section missing:\n{yaml}");
        assert!(yaml.contains("  TYPICAL_PK:"), "NN block name missing:\n{yaml}");
        assert!(yaml.contains("    shape: [2, 3, 2]"), "shape missing:\n{yaml}");
        assert!(yaml.contains("hidden_activation: tanh"), "hidden activation missing:\n{yaml}");
        assert!(yaml.contains("output_activation: softplus"), "output activation missing:\n{yaml}");
        assert!(yaml.contains("inputs: [WT, CRCL]"), "inputs missing:\n{yaml}");
        assert!(yaml.contains("outputs: [CL, V]"), "outputs missing:\n{yaml}");
        assert!(yaml.contains("n_weights: 17"), "n_weights missing:\n{yaml}");
        assert!(yaml.contains("weights_summary:"), "weights_summary missing:\n{yaml}");
        assert!(yaml.contains("      min:"), "min stat missing:\n{yaml}");
        assert!(yaml.contains("      max:"), "max stat missing:\n{yaml}");
    }

    /// Regression: `format_summary` must exclude NN weight thetas from the
    /// THETA table (they can number in the hundreds), matching the YAML writer
    /// and `print_results`. Without the `nn_theta_indices` skip this dumps one
    /// row per weight.
    #[cfg(feature = "nn")]
    #[test]
    fn format_summary_excludes_nn_weight_thetas() {
        let result = make_nn_result();
        let s = format_summary(&result);

        // The user-declared theta is still listed.
        assert!(s.contains("TVKA"), "TVKA must appear in THETA table:\n{s}");

        // None of the 17 NN-weight thetas appear.
        for layer in 1..3 {
            let n_l = if layer == 1 { 3 } else { 2 };
            let n_lm1 = if layer == 1 { 2 } else { 3 };
            for i in 1..=n_l {
                for j in 1..=n_lm1 {
                    let name = format!("W_TYPICAL_PK_{}_{}_{}", layer, i, j);
                    assert!(
                        !s.contains(&name),
                        "NN weight `{}` should NOT appear in THETA table:\n{s}",
                        name
                    );
                }
            }
        }
    }

    /// Sanity: when no `[covariate_nn]` blocks are declared, the YAML
    /// should NOT have a `neural_networks:` section at all.
    #[cfg(feature = "nn")]
    #[test]
    fn yaml_no_neural_networks_section_when_block_absent() {
        let result = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&result, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("yaml read");
        assert!(
            !yaml.contains("neural_networks:"),
            "neural_networks section should be absent when no NN blocks:\n{yaml}"
        );
    }

    #[test]
    fn sigma_yaml_proportional_emits_variance_and_cv_pct() {
        let yaml = yaml_for(ErrorModel::Proportional, vec![0.1]);
        // sigma is on the SD scale: variance = 0.1² = 0.01, cv_pct = 10.
        assert!(yaml.contains("estimate: 0.100000"), "yaml=\n{}", yaml);
        assert!(yaml.contains("variance: 0.010000"), "yaml=\n{}", yaml);
        assert!(yaml.contains("cv_pct: 10.00"), "yaml=\n{}", yaml);
        assert!(yaml.contains("type: proportional"), "yaml=\n{}", yaml);
    }

    #[test]
    fn sigma_yaml_additive_emits_variance_but_no_cv_pct() {
        let yaml = yaml_for(ErrorModel::Additive, vec![0.5]);
        assert!(yaml.contains("estimate: 0.500000"), "yaml=\n{}", yaml);
        assert!(yaml.contains("variance: 0.250000"), "yaml=\n{}", yaml);
        assert!(yaml.contains("type: additive"), "yaml=\n{}", yaml);
        // Additive sigma is in observation units — no scale-free CV applies.
        assert!(
            !yaml.lines().any(|l| l.trim_start().starts_with("cv_pct:")),
            "yaml unexpectedly contains cv_pct:\n{}",
            yaml
        );
    }

    #[test]
    fn sigma_yaml_combined_distinguishes_components() {
        let yaml = top_level_yaml(&yaml_for(ErrorModel::Combined, vec![0.2, 0.5]));
        // First sigma is proportional (CV%), second is additive (no CV).
        assert!(yaml.contains("type: proportional"), "yaml=\n{}", yaml);
        assert!(yaml.contains("type: additive"), "yaml=\n{}", yaml);
        assert!(yaml.contains("cv_pct: 20.00"), "yaml=\n{}", yaml);
        // Variances: 0.2² = 0.04 and 0.5² = 0.25.
        assert!(yaml.contains("variance: 0.040000"), "yaml=\n{}", yaml);
        assert!(yaml.contains("variance: 0.250000"), "yaml=\n{}", yaml);
        // Exactly one cv_pct line for the prop component.
        assert_eq!(
            yaml.lines().filter(|l| l.trim_start().starts_with("cv_pct:")).count(),
            1,
            "yaml=\n{}",
            yaml
        );
    }

    // ── sdtab helpers ────────────────────────────────────────────────────────

    fn sdtab_subject_result(id: &str, n_obs: usize) -> SubjectResult {
        SubjectResult {
            id: id.to_string(),
            eta: nalgebra::DVector::zeros(0),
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
            extra_columns: vec![],
            per_obs_tad: vec![],
            per_discrete_tad: vec![],
            #[cfg(feature = "survival")]
            per_tte_tad: vec![],
            compartment_states: vec![],
            discrete_rows: Vec::new(),
            #[cfg(feature = "survival")]
            tte_rows: Vec::new(),
        }
    }

    /// Round-trip the conditional-distribution CSV writers (#257): a populated
    /// `cond_dist` produces the documented `-conddist.csv` / `-conddist-samples.csv`
    /// layouts, and the two error paths (no `cond_dist`, no retained samples)
    /// return `Err` without creating a file.
    #[test]
    fn write_conddist_csv_and_samples_roundtrip() {
        let mut s0 = sdtab_subject_result("1", 2);
        s0.eta = nalgebra::DVector::from_vec(vec![0.10, -0.20]);
        let mut s1 = sdtab_subject_result("2", 2);
        s1.eta = nalgebra::DVector::from_vec(vec![0.30, 0.40]);
        let mut r = minimal_sdtab_result(vec![s0, s1]);
        r.eta_names = vec!["ETA_CL".to_string(), "ETA_V".to_string()];
        r.cond_dist = Some(CondDist {
            cond_mean: vec![vec![0.11, -0.19], vec![0.29, 0.41]],
            cond_sd: vec![vec![0.05, 0.06], vec![0.07, 0.08]],
            samples: vec![
                vec![vec![0.10, -0.20], vec![0.12, -0.18]],
                vec![vec![0.28, 0.40], vec![0.30, 0.42]],
            ],
            shrinkage: vec![0.2, 0.3],
            nsamp: 2,
            burnin: 1,
        });

        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("m");
        let model_name = model.to_str().unwrap();

        // Drive the CLI dispatch helper: with retained draws it writes both files
        // and reports both.
        let msgs = write_conddist_outputs(&r, model_name);
        assert_eq!(msgs.len(), 2, "expected conddist + samples messages: {msgs:?}");
        assert!(msgs[0].starts_with("Conditional distribution written to"));
        assert!(msgs[1].starts_with("Conditional-distribution draws written to"));

        // --- conditional mean/SD/mode CSV ---
        let lines: Vec<String> = std::fs::read_to_string(format!("{model_name}-conddist.csv"))
            .unwrap()
            .lines()
            .map(|l| l.to_string())
            .collect();
        assert_eq!(lines[0], "ID,ETA,COND_MEAN,COND_SD,COND_MODE");
        // header + 2 subjects × 2 eta
        assert_eq!(lines.len(), 5);
        // subject 1, ETA_CL: mean 0.11, sd 0.05, mode = eta[0] = 0.10
        assert_eq!(lines[1], "1,ETA_CL,0.110000,0.050000,0.100000");
        // subject 2, ETA_V: mean 0.41, sd 0.08, mode = eta[1] = 0.40
        assert_eq!(lines[4], "2,ETA_V,0.410000,0.080000,0.400000");

        // --- raw draws CSV ---
        let slines: Vec<String> =
            std::fs::read_to_string(format!("{model_name}-conddist-samples.csv"))
                .unwrap()
                .lines()
                .map(|l| l.to_string())
                .collect();
        assert_eq!(slines[0], "ID,SAMPLE,ETA_CL,ETA_V");
        // header + 2 subjects × 2 draws
        assert_eq!(slines.len(), 5);
        assert_eq!(slines[1], "1,1,0.100000,-0.200000");
        assert_eq!(slines[4], "2,2,0.300000,0.420000");

        // --- dispatch: no conditional-distribution results → no files, no messages ---
        let mut r_none = minimal_sdtab_result(vec![]);
        r_none.cond_dist = None;
        assert!(write_conddist_outputs(&r_none, model_name).is_empty());
        // The writers themselves return Err on a missing cond_dist.
        assert!(write_conddist_csv(&r_none, "unused").is_err());
        assert!(write_conddist_samples_csv(&r_none, "unused").is_err());

        // --- dispatch: cond_dist present but no draws retained → only the mean/SD
        // file is written (one message); the samples writer is skipped quietly. ---
        let mut s = sdtab_subject_result("1", 1);
        s.eta = nalgebra::DVector::from_vec(vec![0.0]);
        let mut r_nodraws = minimal_sdtab_result(vec![s]);
        r_nodraws.eta_names = vec!["ETA_CL".to_string()];
        r_nodraws.cond_dist = Some(CondDist {
            cond_mean: vec![vec![0.0]],
            cond_sd: vec![vec![0.1]],
            samples: vec![vec![]],
            shrinkage: vec![f64::NAN],
            nsamp: 0,
            burnin: 0,
        });
        let model2 = dir.path().join("n");
        let msgs2 = write_conddist_outputs(&r_nodraws, model2.to_str().unwrap());
        assert_eq!(msgs2.len(), 1, "samples skipped when no draws: {msgs2:?}");
        // And the samples writer returns Err directly for the no-draws case.
        assert!(write_conddist_samples_csv(&r_nodraws, "unused").is_err());
    }

    fn sdtab_subject(id: &str, n_obs: usize, obs_cmts: Vec<usize>) -> Subject {
        Subject {
            id: id.to_string(),
            obs_times: (0..n_obs).map(|j| j as f64 + 1.0).collect(),
            observations: vec![1.0; n_obs],
            obs_cmts,
            cens: vec![0; n_obs],
            ..Default::default()
        }
    }

    fn minimal_sdtab_result(subjects: Vec<SubjectResult>) -> FitResult {
        let sigma_types = ErrorModel::Proportional.sigma_types();
        FitResult {
            ofv_data: 0.0,
            ofv_prior: 0.0,
            prior_summary: Vec::new(),
            residual_correlation_fixed: Vec::new(),
            se_residual_correlations: None,
            covariate_relations: Vec::new(),
            restored_from_checkpoint: false,
            method: EstimationMethod::Foce,
            method_chain: vec![EstimationMethod::Foce],
            method_wall_times_secs: vec![0.0],
            covariance_wall_time_secs: 0.0,
            ofv_settlement_wall_time_secs: 0.0,
            subject_results_wall_time_secs: 0.0,
            converged: true,
            ofv: 0.0,
            aic: Some(0.0),
            bic: Some(0.0),
            theta: Vec::new(),
            theta_names: Vec::new(),
            eta_names: Vec::new(),
            omega: DMatrix::zeros(0, 0),
            sigma: vec![0.1],
            sigma_names: vec!["eps".to_string()],
            residual_correlations: Vec::new(),
            error_model: ErrorModel::Proportional,
            covariance_matrix: None,
            se_theta: None,
            se_omega: None,
            se_sigma: None,
            theta_fixed: Vec::new(),
            omega_fixed: Vec::new(),
            sigma_fixed: vec![false],
            omega_init_as_sd: Vec::new(),
            sigma_init_as_sd: vec![false],
            subjects,
            n_obs: 0,
            n_subjects: 0,
            n_parameters: 0,
            n_iterations: 0,
            interaction: false,
            warnings: Vec::new(),
            warnings_structured: Vec::new(),
            sir_ci_theta: None,
            sir_ci_omega: None,
            sir_ci_sigma: None,
            sir_ci_kappa: None,
            sir_ess: None,
            sir_resamples_packed: None,
            sir_resamples_columns: None,
            sir_diagnostics: None,
            importance_sampling: None,
            saem_objective: None,
            ofv_is_importance_sampling: false,
            typical_values: Vec::new(),
            eta_effect_quantile_ci: Vec::new(),
            impmap_trace: None,
            bayes: None,
            vi: None,
            seqmap: None,
            omega_iov: None,
            kappa_names: Vec::new(),
            kappa_fixed: Vec::new(),
            kappa_init_as_sd: Vec::new(),
            kappa_weights: Vec::new(),
            kappa_weight_typical: Vec::new(),
            se_kappa: None,
            shrinkage_kappa: Vec::new(),
            shrinkage_kappa_by_occ: Vec::new(),
            ebe_kappas: Vec::new(),
            ebe_kappa_occasions: Vec::new(),
            kappa_levels: Vec::new(),
            ebe_kappas_by_level: Vec::new(),
            saem_mu_ref_m_step_evals_saved: None,
            saem_n_subjects_hmc: None,
            saem_mh_accept_tail: None,
            mstep_optimizer_used: None,
            gradient_method_inner: String::new(),
            gradient_method_outer: String::new(),
            uses_ode_solver: false,
            ode_linear_exact: false,
            uses_sde: false,
            n_threads_used: 1,
            nlopt_missing_algorithms: Vec::new(),
            covariance_n_evals_estimated: None,
            trace_path: None,
            trace_csv: None,
            cov_fixed: Vec::new(),
            interface_extras: None,
            ebe_convergence_warnings: 0,
            max_unconverged_subjects: 0,
            total_ebe_fallbacks: 0,
            total_ebe_nm_polished: 0,
            covariance_status: CovarianceStatus::NotRequested,
            covariance_method: None,
            shrinkage_eta: Vec::new(),
            cond_dist: None,
            shrinkage_eps: f64::NAN,
            iwres_lag1_r: f64::NAN,
            dw_statistic: f64::NAN,
            wall_time_secs: 0.0,
            model_name: "test".to_string(),
            ferx_version: env!("CARGO_PKG_VERSION").to_string(),
            environment: crate::environment::EnvironmentInfo::default(),
            eta_param_info: Vec::new(),
            kappa_param_types: Vec::new(),
            kappa_distributions: Vec::new(),
            data_bindings: Default::default(),
            theta_transform: Vec::new(),
            theta_lower: Vec::new(),
            sigma_log_scale: Vec::new(),
            sigma_magnitude: Vec::new(),
            sigma_types,
            cov_eigenvalues: None,
            cov_condition_number: None,
            bic_inputs: Default::default(),
            profiled_blocks: Vec::new(),
            profiled_levels_at_bound: Vec::new(),
            held_at_bound: Vec::new(),
            eta_log_transformed: Vec::new(),
            omega_param_corr: None,
            omega_iov_param_corr: None,
            model_path: None,
            data_path: None,
            model_hash: None,
            data_hash: None,
            model_text: None,
            reader_settings: None,
            population_fingerprint: None,
            iov_occasion: None,
            theta_init: Vec::new(),
            omega_init: DMatrix::zeros(0, 0),
            sigma_init: Vec::new(),
            obs_time_range: None,
            final_gradient: None,
            final_gradient_source: None,
            optimizer: "bobyqa".to_string(),
            n_starts: 1,
            multi_start_seed: None,
            starts: Vec::new(),
            saem_seed: None,
            sir_seed: None,
            sir_settings: None,
            scoring_settings: None,
            imp_seed: None,
            npde_seed: None,
            npde_match: None,
            bloq_method: "drop".to_string(),
            outer_maxiter: 0,
            outer_gtol: 0.0,
            inits_from_nca: None,
            covariate_names: Vec::new(),
            input_columns: vec![],
            #[cfg(feature = "nn")]
            neural_networks: Vec::new(),
            covariate_table: None,
            exclusions: None,
            packed_estimate: None,
            mixture_overrides: None,
            mixture_override_params: Vec::new(),
            se_mixture_overrides: None,
            left_init: None,
            stationary_start: false,
            omega_is_diagonal: None,
            kappa_is_diagonal: None,
            newton_decrement: None,
            optimizer_stop: None,
            eval_budget_spent: false,
            evaluation_only: false,
        }
    }

    // ── Step 1: sdtab ID column uses the subject's original numeric ID ────────

    #[test]
    fn sdtab_id_column_uses_subject_id_not_loop_index() {
        // Subjects with non-consecutive IDs — the classic clinical-data case.
        let result = minimal_sdtab_result(vec![
            sdtab_subject_result("101", 1),
            sdtab_subject_result("202", 1),
            sdtab_subject_result("303", 1),
        ]);
        let population = Population {
            subjects: vec![
                sdtab_subject("101", 1, vec![1]),
                sdtab_subject("202", 1, vec![1]),
                sdtab_subject("303", 1, vec![1]),
            ],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };

        let cols = sdtab(&result, &population);
        let id_col = cols
            .iter()
            .find(|(name, _)| name == "ID")
            .map(|(_, v)| v.clone())
            .expect("ID column missing");

        assert_eq!(
            id_col,
            vec![101.0, 202.0, 303.0],
            "expected original subject IDs, got {:?}",
            id_col
        );
    }

    /// An observation past the end of `occasions` reads κ = 0 (#3271), so its `OCC` is
    /// missing, not occasion 0's label (#3279). The labelled rows keep theirs, 0 included.
    #[test]
    fn sdtab_occ_is_missing_for_an_unlabelled_observation() {
        let result = minimal_sdtab_result(vec![sdtab_subject_result("1", 3)]);
        let mut subject = sdtab_subject("1", 3, vec![1, 1, 1]);
        subject.occasions = vec![0, 1];
        let population = Population {
            subjects: vec![subject],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        let cols = sdtab(&result, &population);
        let occ = &cols.iter().find(|(name, _)| name == "OCC").expect("OCC column").1;
        assert_eq!(occ[..2], [0.0, 1.0]);
        assert!(occ[2].is_nan(), "OCC = {occ:?}");
    }

    // ── Step 2: sdtab CMT column appears only for multi-endpoint datasets ─────

    #[test]
    fn sdtab_cmt_column_present_for_multi_cmt() {
        let result = minimal_sdtab_result(vec![sdtab_subject_result("1", 2)]);
        let population = Population {
            subjects: vec![sdtab_subject("1", 2, vec![1, 2])],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };

        let cols = sdtab(&result, &population);
        let cmt_col = cols
            .iter()
            .find(|(name, _)| name == "CMT")
            .map(|(_, v)| v.clone())
            .expect("CMT column should be present for multi-endpoint data");

        assert_eq!(cmt_col, vec![1.0, 2.0]);
    }

    #[test]
    fn sdtab_npde_columns_present_when_populated() {
        let mut sr = sdtab_subject_result("1", 2);
        sr.npde = vec![0.3, -1.2];
        sr.npd = vec![0.4, -1.0];
        sr.epred = vec![5.5, 2.25];
        sr.pwres = vec![0.7, f64::NAN];
        let result = minimal_sdtab_result(vec![sr]);
        let population = Population {
            subjects: vec![sdtab_subject("1", 2, vec![1, 1])],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };

        let cols = sdtab(&result, &population);
        let npde = cols
            .iter()
            .find(|(name, _)| name == "NPDE")
            .map(|(_, v)| v.clone())
            .expect("NPDE column should be present when populated");
        let npd = cols
            .iter()
            .find(|(name, _)| name == "NPD")
            .map(|(_, v)| v.clone())
            .expect("NPD column should be present when populated");
        assert_eq!(npde, vec![0.3, -1.2]);
        assert_eq!(npd, vec![0.4, -1.0]);
        // #2871: EPRED and the population-weighted residual under both its names,
        // carried row for row (a `NaN` PWRES stays `NaN`, not dropped or zeroed).
        let col = |n: &str| {
            cols.iter()
                .find(|(name, _)| name == n)
                .map(|(_, v)| v.clone())
                .unwrap_or_else(|| panic!("{n} column should be present when populated"))
        };
        assert_eq!(col("EPRED"), vec![5.5, 2.25]);
        for name in ["PWRES", "EWRES"] {
            let v = col(name);
            assert_eq!(v[0], 0.7, "{name}");
            assert!(v[1].is_nan(), "{name}: {v:?}");
        }
        let names: Vec<&str> = cols.iter().map(|(n, _)| n.as_str()).collect();
        let at = |n: &str| names.iter().position(|x| *x == n).unwrap();
        assert!(
            at("NPD") < at("EPRED") && at("EPRED") < at("EWRES") && at("EWRES") < at("PWRES"),
            "the simulation columns sit together after NPD: {names:?}"
        );
    }

    #[test]
    fn sdtab_npde_columns_absent_by_default() {
        // sdtab_subject_result leaves npde/npd empty (the npde_nsim = 0 default).
        let result = minimal_sdtab_result(vec![sdtab_subject_result("1", 2)]);
        let population = Population {
            subjects: vec![sdtab_subject("1", 2, vec![1, 1])],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };

        let cols = sdtab(&result, &population);
        assert!(
            cols.iter().all(|(name, _)| !matches!(
                name.as_str(),
                "NPDE" | "NPD" | "EPRED" | "PWRES" | "EWRES"
            )),
            "NPDE/NPD/EPRED/PWRES/EWRES columns should be absent when npde_nsim = 0"
        );
    }

    #[test]
    fn sdtab_mixture_columns_present_and_repeated_across_obs() {
        // Two subjects, class-2 and class-1 winners; posteriors repeat across each
        // subject's observation rows (subject-level scalars), MIXEST is 1-based.
        let mut s0 = sdtab_subject_result("1", 2);
        s0.pmix = Some(vec![0.2, 0.8]);
        s0.mixest = Some(2);
        let mut s1 = sdtab_subject_result("2", 1);
        s1.pmix = Some(vec![0.9, 0.1]);
        s1.mixest = Some(1);
        let result = minimal_sdtab_result(vec![s0, s1]);
        let population = Population {
            subjects: vec![sdtab_subject("1", 2, vec![1, 1]), sdtab_subject("2", 1, vec![1])],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };

        let cols = sdtab(&result, &population);
        let col = |name: &str| {
            cols.iter()
                .find(|(n, _)| n == name)
                .map(|(_, v)| v.clone())
                .unwrap_or_else(|| panic!("{name} column should be present for a mixture fit"))
        };
        // 3 rows total (2 + 1), subject-level values repeated per row.
        assert_eq!(col("MIXEST"), vec![2.0, 2.0, 1.0]);
        assert_eq!(col("PMIX_1"), vec![0.2, 0.2, 0.9]);
        assert_eq!(col("PMIX_2"), vec![0.8, 0.8, 0.1]);
    }

    #[test]
    fn sdtab_mixnum_is_the_simulated_class_beside_the_fitted_mixest() {
        // #2372: a `--simulate` population carries each subject's generating class; the
        // sdtab writes it as MIXNUM, repeated across the subject's rows, independently of
        // the fitted MIXEST (here deliberately the other class for subject 1).
        let mut s0 = sdtab_subject_result("1", 2);
        s0.pmix = Some(vec![0.2, 0.8]);
        s0.mixest = Some(2);
        let mut s1 = sdtab_subject_result("2", 1);
        s1.pmix = Some(vec![0.9, 0.1]);
        s1.mixest = Some(1);
        let result = minimal_sdtab_result(vec![s0, s1]);
        let mut p0 = sdtab_subject("1", 2, vec![1, 1]);
        p0.simulated_mixnum = Some(1);
        let mut p1 = sdtab_subject("2", 1, vec![1]);
        p1.simulated_mixnum = Some(2);
        let mut population = Population {
            subjects: vec![p0, p1],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        let col = |cols: &[(String, Vec<f64>)], name: &str| {
            cols.iter().find(|(n, _)| n == name).map(|(_, v)| v.clone())
        };
        let cols = sdtab(&result, &population);
        assert_eq!(col(&cols, "MIXNUM"), Some(vec![1.0, 1.0, 2.0]));
        assert_eq!(col(&cols, "MIXEST"), Some(vec![2.0, 2.0, 1.0]));
        let names: Vec<&str> = cols.iter().map(|(n, _)| n.as_str()).collect();
        let at = |n: &str| names.iter().position(|&c| c == n).unwrap();
        assert_eq!(at("MIXNUM") + 1, at("MIXEST"), "MIXNUM sits before MIXEST");

        // Data read from a file carries no generating class: no MIXNUM column.
        for s in &mut population.subjects {
            s.simulated_mixnum = None;
        }
        assert_eq!(col(&sdtab(&result, &population), "MIXNUM"), None);
    }

    /// A discrete-endpoint row reports its subject's simulated class too (#2372), where
    /// every other unknown column is blank.
    #[cfg(feature = "survival")]
    #[test]
    fn sdtab_mixnum_fills_a_discrete_row() {
        let mut s0 = sdtab_subject_result("1", 1);
        s0.discrete_rows.push(crate::types::DiscreteObsDiagnostic {
            cmt: 2,
            time: 4.0,
            model_time: 4.0,
            dv: 1.0,
            pred: 0.5,
            ipred: 0.6,
            iwres: 0.8,
            row: None,
        });
        let result = minimal_sdtab_result(vec![s0]);
        let mut p0 = sdtab_subject("1", 1, vec![1]);
        p0.simulated_mixnum = Some(2);
        let population = Population {
            subjects: vec![p0],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        let cols = sdtab(&result, &population);
        let mixnum = &cols.iter().find(|(n, _)| n == "MIXNUM").expect("MIXNUM").1;
        assert_eq!(mixnum, &vec![2.0, 2.0], "the Gaussian row, then the discrete row");
    }

    /// #3586 fixture: each subject's Gaussian samples, and one binary record (CMT 3) at
    /// each sample's engine time. Subject 1: doses at 2, 14 and 26, a record before the
    /// first dose, the dose at 14 listed first, and a trough listed before the dose at 26
    /// (one ULP below it, as the reader puts it, #2568). Subject 2: an `SS = 1, II = 12`
    /// dose at 0. Subject 3: `dose / record / dose` at 10, the first dose and the record
    /// moved down `RESET_TIE_GAP` by the reader (#3545). Subject 4: a reset occasion whose
    /// engine clock runs 100 ahead of the written one (engine 110 is written 10).
    fn discrete_tad_fixture() -> (FitResult, Population) {
        use crate::types::{DiscreteObsDiagnostic, DoseEvent};
        let dose = |t: f64| DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0);
        let subjects = vec![
            (
                vec![dose(2.0), dose(14.0), dose(26.0)],
                vec![1.0, 6.0, 14.0, 26f64.next_down(), 30.0],
                vec![],
                0.0,
            ),
            (
                vec![DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0)],
                vec![5.0, 17.0, 29.0],
                vec![],
                0.0,
            ),
            (vec![dose(10.0 - 1e-10), dose(10.0)], vec![10.0 - 1e-10], vec![], 0.0),
            (vec![dose(0.0), dose(104.0)], vec![4.0, 110.0], vec![100.0], 100.0),
        ];
        let mut results = Vec::new();
        let mut pop = Vec::new();
        for (i, (doses, times, resets, shift)) in subjects.into_iter().enumerate() {
            let id = (i + 1).to_string();
            let mut s = sdtab_subject(&id, times.len(), vec![1; times.len()]);
            let mut sr = sdtab_subject_result(&id, times.len());
            for &t in &times {
                // The written TIME: the engine clock less the occasion shift past a reset.
                let raw = if resets.iter().any(|&r| r <= t) { t - shift } else { t };
                sr.discrete_rows.push(DiscreteObsDiagnostic {
                    cmt: 3,
                    time: raw,
                    model_time: t,
                    dv: 1.0,
                    pred: 0.5,
                    ipred: 0.5,
                    iwres: 0.0,
                    row: None,
                });
            }
            s.obs_times = times;
            s.doses = doses;
            s.reset_times = resets;
            pop.push(s);
            results.push(sr);
        }
        let population = Population {
            subjects: pop,
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        (minimal_sdtab_result(results), population)
    }

    /// `(TAD, TAFD)` of the Gaussian rows, then of the discrete rows, in sdtab order.
    fn tad_tafd_split(result: &FitResult, population: &Population) -> [(Vec<f64>, Vec<f64>); 2] {
        let cols = sdtab(result, population);
        let get = |n: &str| cols.iter().find(|(c, _)| c == n).expect(n).1.clone();
        let (tad, tafd) = (get("TAD"), get("TAFD"));
        let g: usize = result.subjects.iter().map(|s| s.n_obs).sum();
        assert_eq!(tad.len(), 2 * g, "one discrete row per Gaussian row");
        [(tad[..g].to_vec(), tafd[..g].to_vec()), (tad[g..].to_vec(), tafd[g..].to_vec())]
    }

    /// #3586: a binary / count sdtab row carries the `TAD` and `TAFD` of a Gaussian
    /// sample at its engine time, bit for bit, from the same fallback engine.
    ///
    /// Dies on: the `TAD` or `TAFD` arm of `append_discrete_rows` back to `NaN`;
    /// `row.time` read for `row.model_time` (subject 4, whose clocks differ by 100);
    /// `DataTadTie::RecordOrder` swapped for `DoseGroup` (the record at 14 reads 12, not
    /// 0); the steady-state branch of `data_tad_at` dropped (subject 2 reads 17 and 29).
    #[test]
    fn sdtab_discrete_rows_carry_the_gaussian_tad_and_tafd() {
        let (result, population) = discrete_tad_fixture();
        let [(g_tad, g_tafd), (d_tad, d_tafd)] = tad_tafd_split(&result, &population);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&d_tad), bits(&g_tad), "TAD: discrete {d_tad:?}, Gaussian {g_tad:?}");
        assert_eq!(bits(&d_tafd), bits(&g_tafd), "TAFD: discrete {d_tafd:?}, Gaussian {g_tafd:?}");
        // The values themselves, so a change to the shared engine cannot pass as agreement.
        let want_tad =
            [f64::NAN, 4.0, 0.0, 26f64.next_down() - 14.0, 4.0, 5.0, 5.0, 5.0, 0.0, 4.0, 6.0];
        assert_eq!(bits(&d_tad), bits(&want_tad), "{d_tad:?}");
        let want_tafd =
            [-1.0, 4.0, 12.0, 26f64.next_down() - 2.0, 28.0, 5.0, 17.0, 29.0, 0.0, 4.0, 6.0];
        assert_eq!(bits(&d_tafd), bits(&want_tafd), "{d_tafd:?}");
    }

    /// #3586: when `compute_extra_output_columns` ran (a lag, `[derived]` or `[output]`),
    /// a discrete row's `TAD` is its `per_discrete_tad` entry, as a Gaussian row's is its
    /// `per_obs_tad` entry. The fixture's values are unlike the fallback's.
    ///
    /// Dies on: `per_discrete_tad` ignored (the row reads the fallback); indexed by
    /// anything but the row's position in `discrete_rows`.
    #[test]
    fn sdtab_discrete_tad_reads_per_discrete_tad() {
        let (mut result, population) = discrete_tad_fixture();
        let mut want = Vec::new();
        for (si, sr) in result.subjects.iter_mut().enumerate() {
            let lagged: Vec<f64> =
                (0..sr.n_obs).map(|k| 100.0 * (si + 1) as f64 + k as f64).collect();
            sr.per_obs_tad = lagged.clone();
            sr.per_discrete_tad = lagged.clone();
            want.extend(lagged);
        }
        let [(g_tad, _), (d_tad, _)] = tad_tafd_split(&result, &population);
        assert_eq!(d_tad, want);
        assert_eq!(g_tad, want, "the Gaussian rows read per_obs_tad alike");
    }

    /// [`discrete_tad_fixture`] with each discrete row made a time-to-event row at the same
    /// engine and written time.
    #[cfg(feature = "survival")]
    fn tte_tad_fixture() -> (FitResult, Population) {
        let (mut result, population) = discrete_tad_fixture();
        for sr in &mut result.subjects {
            sr.tte_rows = std::mem::take(&mut sr.discrete_rows)
                .into_iter()
                .map(|d| crate::types::TteObsDiagnostic {
                    model_time: d.model_time,
                    ..tte_row(d.time, 0.0, 0.5)
                })
                .collect();
        }
        (result, population)
    }

    /// #3586: a time-to-event sdtab row carries `TAD` and `TAFD` as a discrete row does:
    /// the Gaussian sample's cells at its engine time, bit for bit.
    ///
    /// Dies on: the `TAD` or `TAFD` arm of `append_tte_rows` back to `NaN`; `row.time`
    /// read for `row.model_time` (subject 4).
    #[cfg(feature = "survival")]
    #[test]
    fn sdtab_tte_rows_carry_the_gaussian_tad_and_tafd() {
        let (result, population) = tte_tad_fixture();
        let [(g_tad, g_tafd), (t_tad, t_tafd)] = tad_tafd_split(&result, &population);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert!(t_tad[1..].iter().all(|t| t.is_finite()), "premise: dosed rows {t_tad:?}");
        assert_eq!(bits(&t_tad), bits(&g_tad), "TAD: TTE {t_tad:?}, Gaussian {g_tad:?}");
        assert_eq!(bits(&t_tafd), bits(&g_tafd), "TAFD: TTE {t_tafd:?}, Gaussian {g_tafd:?}");
    }

    /// #3586: a time-to-event row's `TAD` is its `per_tte_tad` entry when one was computed.
    ///
    /// Dies on: `per_tte_tad` ignored.
    #[cfg(feature = "survival")]
    #[test]
    fn sdtab_tte_tad_reads_per_tte_tad() {
        let (mut result, population) = tte_tad_fixture();
        let mut want = Vec::new();
        for (si, sr) in result.subjects.iter_mut().enumerate() {
            let lagged: Vec<f64> =
                (0..sr.n_obs).map(|k| 100.0 * (si + 1) as f64 + k as f64).collect();
            sr.per_obs_tad = lagged.clone();
            sr.per_tte_tad = lagged.clone();
            want.extend(lagged);
        }
        let [(g_tad, _), (t_tad, _)] = tad_tafd_split(&result, &population);
        assert_eq!(t_tad, want);
        assert_eq!(g_tad, want);
    }

    /// `fixture` with every subject's endpoint rows mirrored as records on CMT `cmt`
    /// (`record` builds one at an engine time), each labelled `10·subject + k`, its
    /// Gaussian sample at the same index labelled alike. Returns the labels in sdtab order.
    fn label_occasions(
        result: &FitResult, population: &mut Population,
        record: impl Fn(f64) -> crate::types::ObsRecord,
    ) -> Vec<f64> {
        let mut want = Vec::new();
        for (si, (sr, s)) in result.subjects.iter().zip(&mut population.subjects).enumerate() {
            let labels: Vec<u32> = (0..sr.n_obs).map(|k| (10 * si + k) as u32).collect();
            s.obs_records = s.obs_times.iter().map(|&t| record(t)).collect();
            s.occasions = labels.clone();
            s.endpoint_occasions = labels.clone();
            want.extend(labels.iter().map(|&o| f64::from(o)));
        }
        want
    }

    /// The `OCC` column, split into its Gaussian and its endpoint rows.
    fn occ_split(result: &FitResult, population: &Population) -> (Vec<f64>, Vec<f64>) {
        let cols = sdtab(result, population);
        let occ = cols.iter().find(|(c, _)| c == "OCC").expect("OCC column").1.clone();
        let g: usize = result.subjects.iter().map(|s| s.n_obs).sum();
        (occ[..g].to_vec(), occ[g..].to_vec())
    }

    /// #3586: a binary / count sdtab row's `OCC` is its own record's label, as a Gaussian
    /// sample's is; a record on another CMT at the same time does not share it, and two
    /// records on the row's CMT and time with different labels leave it blank.
    ///
    /// Dies on: the `OCC` arm back to `NaN`; the CMT dropped from the match (the count
    /// record at subject 1's first time makes that row ambiguous); the disagreement check
    /// dropped (the first label wins); the length check dropped (a short label vector
    /// still labels the leading records); `any_occ` blind to `endpoint_occasions` (no
    /// `OCC` column once only the records carry labels).
    #[test]
    fn sdtab_discrete_rows_carry_their_records_occasion() {
        use crate::types::ObsRecord;
        let (result, mut population) = discrete_tad_fixture();
        let record = |t: f64| ObsRecord::DiscreteState { time: t, raw_time: t, state: 1, cmt: 3 };
        let want = label_occasions(&result, &mut population, record);
        let (g_occ, d_occ) = occ_split(&result, &population);
        assert_eq!(g_occ, want);
        assert_eq!(d_occ, want);

        // Another CMT at subject 1's first time, under another label: no effect.
        let s0 = &mut population.subjects[0];
        let t0 = s0.obs_times[0];
        s0.obs_records.push(ObsRecord::Count { time: t0, raw_time: t0, count: 0, cmt: 4 });
        s0.endpoint_occasions.push(99);
        assert_eq!(occ_split(&result, &population).1, want);

        // A second record on CMT 3 at that time, labelled differently: blank; alike: kept.
        let s0 = &mut population.subjects[0];
        s0.obs_records.push(record(t0));
        s0.endpoint_occasions.push(98);
        let d_occ = occ_split(&result, &population).1;
        assert!(d_occ[0].is_nan(), "{d_occ:?}");
        assert_eq!(d_occ[1..], want[1..]);
        *population.subjects[0].endpoint_occasions.last_mut().unwrap() = 0;
        assert_eq!(occ_split(&result, &population).1, want);

        // Labels that do not line up with the records label nothing on that subject.
        let s1 = &mut population.subjects[1];
        s1.endpoint_occasions.pop();
        let n0 = result.subjects[0].n_obs;
        let d_occ = occ_split(&result, &population).1;
        let n1 = result.subjects[1].n_obs;
        assert!(d_occ[n0..n0 + n1].iter().all(|o| o.is_nan()), "{d_occ:?}");
        assert_eq!(d_occ[..n0], want[..n0]);
        assert_eq!(d_occ[n0 + n1..], want[n0 + n1..]);

        // Labels on the records only: the column is still written.
        for s in &mut population.subjects {
            s.occasions.clear();
        }
        let (g_occ, d_occ) = occ_split(&result, &population);
        assert!(g_occ.iter().all(|o| o.is_nan()), "{g_occ:?}");
        assert_eq!(d_occ[..n0], want[..n0]);
    }

    /// #3586: a row that carries its data-file row (#3591) reads the label of the record
    /// from that row, exactly: two records on one CMT at one engine time keep their own
    /// labels, where the `(CMT, time)` fallback leaves both blank. A row whose data row
    /// has no record reads blank, not the fallback; a data row behind two records with
    /// different labels reads blank. A row whose data row holds a record at another engine
    /// time (a `ROW` from another file layout) reads by `(CMT, time)` instead.
    ///
    /// Dies on: the row key dropped (every row takes the fallback: the tied pair reads
    /// blank); the fallback taken for a missing key (the stray row reads a label); the
    /// conflict check dropped (the doubled row reads a label); the `(CMT, time)` check on
    /// a hit dropped (subject 2's first row reads its second record's label).
    #[test]
    fn sdtab_endpoint_occ_reads_the_rows_own_record() {
        use crate::types::ObsRecord;
        let (mut result, mut population) = discrete_tad_fixture();
        let record = |t: f64| ObsRecord::DiscreteState { time: t, raw_time: t, state: 1, cmt: 3 };
        let want = label_occasions(&result, &mut population, record);
        // Data rows 100, 101, … in record order, on the records and on the rows.
        let mut next = 100;
        for (sr, s) in result.subjects.iter_mut().zip(&mut population.subjects) {
            s.record_rows = (next..next + s.obs_records.len()).collect();
            for (row, &r) in sr.discrete_rows.iter_mut().zip(&s.record_rows) {
                row.row = Some(r);
            }
            next += s.obs_records.len();
        }
        assert_eq!(occ_split(&result, &population).1, want, "keyed by row, as by time");

        // Subject 1's second record moved onto the first's engine time, labels kept.
        let t0 = population.subjects[0].obs_times[0];
        population.subjects[0].obs_records[1] = record(t0);
        result.subjects[0].discrete_rows[1].model_time = t0;
        let d_occ = occ_split(&result, &population).1;
        assert_eq!(d_occ[..2], want[..2], "each tied row keeps its own label: {d_occ:?}");

        // A row naming a data row with no record: blank.
        result.subjects[0].discrete_rows[2].row = Some(9999);
        let d_occ = occ_split(&result, &population).1;
        assert!(d_occ[2].is_nan(), "{d_occ:?}");

        // One data row behind two records with different labels: blank.
        let s = &mut population.subjects[0];
        s.record_rows[4] = s.record_rows[3];
        result.subjects[0].discrete_rows[4].row = Some(s.record_rows[3]);
        let d_occ = occ_split(&result, &population).1;
        assert!(d_occ[3].is_nan() && d_occ[4].is_nan(), "{d_occ:?}");
        assert_eq!(d_occ[5..], want[5..]);

        // Subject 2's first row naming the data row of its second record: read by time.
        let n0 = result.subjects[0].n_obs;
        let second = population.subjects[1].record_rows[1];
        result.subjects[1].discrete_rows[0].row = Some(second);
        let d_occ = occ_split(&result, &population).1;
        assert_ne!(want[n0], want[n0 + 1], "premise: the two records differ");
        assert_eq!(d_occ[n0..], want[n0..], "{d_occ:?}");
    }

    /// The time-to-event twin of [`sdtab_endpoint_occ_reads_the_rows_own_record`]: an
    /// event and a censor on one CMT at one engine time keep their own labels.
    ///
    /// Dies on: `append_tte_rows` passing no row (`r.row` → `None`: the tied pair reads
    /// blank through the `(CMT, time)` fallback).
    #[cfg(feature = "survival")]
    #[test]
    fn sdtab_tte_occ_reads_the_rows_own_record() {
        use crate::types::{EventType, ObsRecord};
        let (mut result, mut population) = tte_tad_fixture();
        let record = |t: f64, e: EventType| ObsRecord::Event {
            time: t,
            event_type: e,
            entry_time: 0.0,
            cmt: 4,
        };
        let want =
            label_occasions(&result, &mut population, |t| record(t, EventType::RightCensored));
        let mut next = 100;
        for (sr, s) in result.subjects.iter_mut().zip(&mut population.subjects) {
            s.record_rows = (next..next + s.obs_records.len()).collect();
            for (row, &r) in sr.tte_rows.iter_mut().zip(&s.record_rows) {
                row.cmt = 4;
                row.row = Some(r);
            }
            next += s.obs_records.len();
        }
        let t0 = population.subjects[0].obs_times[0];
        population.subjects[0].obs_records[1] = record(t0, EventType::Exact);
        result.subjects[0].tte_rows[1].model_time = t0;
        assert_ne!(want[0], want[1], "premise: the tied records differ");
        let d_occ = occ_split(&result, &population).1;
        assert_eq!(d_occ, want, "{d_occ:?}");
    }

    /// #3586: a time-to-event sdtab row's `OCC` is its record's label, and the column is
    /// written when only endpoint records carry labels.
    ///
    /// Dies on: the TTE `OCC` arm back to `NaN`; `any_occ` blind to `endpoint_occasions`
    /// (no `OCC` column once the Gaussian labels are gone).
    #[cfg(feature = "survival")]
    #[test]
    fn sdtab_tte_rows_carry_their_records_occasion() {
        use crate::types::{EventType, ObsRecord};
        let (result, mut population) = tte_tad_fixture();
        let record = |t: f64| ObsRecord::Event {
            time: t,
            event_type: EventType::RightCensored,
            entry_time: 0.0,
            cmt: 4,
        };
        let want = label_occasions(&result, &mut population, record);
        assert_eq!(occ_split(&result, &population), (want.clone(), want.clone()));
        for s in &mut population.subjects {
            s.occasions.clear();
        }
        let (g_occ, t_occ) = occ_split(&result, &population);
        assert!(g_occ.iter().all(|o| o.is_nan()), "{g_occ:?}");
        assert_eq!(t_occ, want);
    }

    /// `[output] MIXNUM` on a mixture fit (#2784) arrives as an extra column holding the
    /// class. On a simulated population the sdtab must then carry **one** `MIXNUM`
    /// column — the requested one — not the engine's simulated-class column beside it
    /// under the same name.
    ///
    /// Dies on: `any_mixnum` ignoring the request (two `MIXNUM` columns).
    #[test]
    fn sdtab_output_mixnum_replaces_the_simulated_class_column() {
        let mut s0 = sdtab_subject_result("1", 2);
        s0.pmix = Some(vec![0.2, 0.8]);
        s0.mixest = Some(2);
        s0.extra_columns = vec![("MIXNUM".into(), vec![1.0, 1.0])];
        let result = minimal_sdtab_result(vec![s0]);
        let mut p0 = sdtab_subject("1", 2, vec![1, 1]);
        p0.simulated_mixnum = Some(1);
        let population = Population {
            subjects: vec![p0],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        let cols = sdtab(&result, &population);
        let mixnum: Vec<&Vec<f64>> =
            cols.iter().filter(|(n, _)| n == "MIXNUM").map(|(_, v)| v).collect();
        assert_eq!(mixnum, vec![&vec![1.0, 1.0]], "exactly one MIXNUM column");
        // Control: without the request the engine column is still written.
        let mut plain = result.clone();
        plain.subjects[0].extra_columns.clear();
        let n = sdtab(&plain, &population).iter().filter(|(n, _)| n == "MIXNUM").count();
        assert_eq!(n, 1, "the simulated-class column without [output] MIXNUM");
    }

    /// Under `[output] MIXNUM` on a fit of data read from a file (no simulated class), a
    /// discrete row's `MIXNUM` is the subject's fitted `MIXEST` — the value the extra
    /// column carries on its Gaussian rows (#2784) — where before it read the simulated
    /// class only and was blank. Without the request it stays blank.
    ///
    /// Dies on: `subject_mixnum` ignoring `mixest`, or reading it unrequested.
    #[cfg(feature = "survival")]
    #[test]
    fn sdtab_output_mixnum_fills_a_discrete_row_with_the_fitted_class() {
        let mut s0 = sdtab_subject_result("1", 1);
        s0.pmix = Some(vec![0.1, 0.9]);
        s0.mixest = Some(2);
        s0.extra_columns = vec![("MIXNUM".into(), vec![2.0])];
        s0.discrete_rows.push(crate::types::DiscreteObsDiagnostic {
            cmt: 2,
            time: 4.0,
            model_time: 4.0,
            dv: 1.0,
            pred: 0.5,
            ipred: 0.6,
            iwres: 0.8,
            row: None,
        });
        let result = minimal_sdtab_result(vec![s0]);
        let population = Population {
            subjects: vec![sdtab_subject("1", 1, vec![1])],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        let cols = sdtab(&result, &population);
        let mixnum = &cols.iter().find(|(n, _)| n == "MIXNUM").expect("MIXNUM").1;
        assert_eq!(mixnum, &vec![2.0, 2.0], "the Gaussian row, then the discrete row");

        let mut plain = result.clone();
        plain.subjects[0].extra_columns.clear();
        assert!(
            sdtab(&plain, &population).iter().all(|(n, _)| n != "MIXNUM"),
            "no MIXNUM column without the request or a simulated class"
        );
    }

    #[cfg(feature = "survival")]
    fn scored_tte_row(time: f64, npde: f64) -> crate::types::TteObsDiagnostic {
        crate::types::TteObsDiagnostic { npde, ..tte_row(time, 1.0, 0.5) }
    }

    #[cfg(feature = "survival")]
    fn sdtab_population(subjects: Vec<Subject>) -> Population {
        Population {
            subjects,
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        }
    }

    /// T9 (#1889). A TTE-only fit whose records carry an npde has `NPDE` and `NPD`
    /// columns, each TTE row holding the score in **both**; `EPRED`, `EWRES` and
    /// `PWRES` are blank there. With no finite score the columns do not exist.
    ///
    /// Dies on: `any_npde` left Gaussian-only (no columns); the score written to
    /// `NPDE` alone; `any_npde` forced on (the second half); an unscored record
    /// (NaN) switching the columns on.
    #[cfg(feature = "survival")]
    #[test]
    fn sdtab_tte_npde_fills_npde_and_npd() {
        let population =
            sdtab_population(vec![sdtab_subject("1", 0, vec![]), sdtab_subject("2", 0, vec![])]);
        let result_with = |scores: [f64; 2]| {
            let mut s0 = sdtab_subject_result("1", 0);
            s0.tte_rows.push(scored_tte_row(5.0, scores[0]));
            let mut s1 = sdtab_subject_result("2", 0);
            s1.tte_rows.push(scored_tte_row(7.0, scores[1]));
            minimal_sdtab_result(vec![s0, s1])
        };
        let col = |cols: &[(String, Vec<f64>)], name: &str| {
            cols.iter().find(|(n, _)| n == name).map(|(_, v)| v.clone())
        };

        // One record scored, one not (NaN): the columns exist, the unscored cell is blank.
        let cols = sdtab(&result_with([-1.1, f64::NAN]), &population);
        for name in ["NPDE", "NPD"] {
            let v = col(&cols, name).unwrap_or_else(|| panic!("{name} column"));
            assert_eq!(v.len(), 2);
            assert_eq!(v[0], -1.1, "{name}");
            assert!(v[1].is_nan(), "{name} of the unscored record");
        }
        for name in ["EPRED", "EWRES", "PWRES"] {
            let v = col(&cols, name).unwrap_or_else(|| panic!("{name} column"));
            assert!(v.iter().all(|x| x.is_nan()), "{name} on TTE rows");
        }
        assert_eq!(col(&cols, "COXSNELL").unwrap(), [0.5, 0.5]);

        // No finite score anywhere: the table a fit without npde writes.
        let cols = sdtab(&result_with([f64::NAN, f64::NAN]), &population);
        for name in ["NPDE", "NPD", "EPRED", "EWRES", "PWRES"] {
            assert!(col(&cols, name).is_none(), "{name} with no score");
        }
        assert!(col(&cols, "COXSNELL").is_some());
    }

    /// T10 (#1889). A joint fit: Gaussian rows carry the Gaussian vectors, TTE rows
    /// the record's own score, each for its own subject. The third subject has no TTE
    /// record at all.
    ///
    /// Dies on: a TTE row reading the Gaussian vector; the score of another subject;
    /// `NPD` on a Gaussian row reading `NPDE`.
    #[cfg(feature = "survival")]
    #[test]
    fn sdtab_joint_npde_keeps_each_row_its_own_score() {
        let population = sdtab_population(vec![
            sdtab_subject("1", 1, vec![1]),
            sdtab_subject("2", 1, vec![1]),
            sdtab_subject("3", 1, vec![1]),
        ]);
        let subject = |id: &str, gaussian: [f64; 2], tte: Option<f64>| {
            let mut s = sdtab_subject_result(id, 1);
            s.npde = vec![gaussian[0]];
            s.npd = vec![gaussian[1]];
            s.epred = vec![4.0];
            s.pwres = vec![0.5];
            if let Some(score) = tte {
                s.tte_rows.push(scored_tte_row(9.0, score));
            }
            s
        };
        let result = minimal_sdtab_result(vec![
            subject("1", [0.3, 0.35], Some(-1.1)),
            subject("2", [-0.3, -0.35], Some(1.1)),
            subject("3", [0.7, 0.75], None),
        ]);
        let cols = sdtab(&result, &population);
        let col = |name: &str| {
            cols.iter()
                .find(|(n, _)| n == name)
                .map(|(_, v)| v.clone())
                .unwrap_or_else(|| panic!("{name} column"))
        };
        // Three Gaussian rows, then the two TTE rows (subjects 1 and 2).
        assert_eq!(col("ID"), [1.0, 2.0, 3.0, 1.0, 2.0]);
        assert_eq!(col("NPDE"), [0.3, -0.3, 0.7, -1.1, 1.1]);
        assert_eq!(col("NPD"), [0.35, -0.35, 0.75, -1.1, 1.1]);
        let epred = col("EPRED");
        assert_eq!(epred[..3], [4.0, 4.0, 4.0]);
        assert!(epred[3..].iter().all(|x| x.is_nan()));
        assert!(col("PWRES")[3..].iter().all(|x| x.is_nan()));
    }

    #[cfg(feature = "survival")]
    fn tte_row(time: f64, dv: f64, dh: f64) -> crate::types::TteObsDiagnostic {
        crate::types::TteObsDiagnostic {
            cmt: 4,
            time,
            model_time: time,
            dv,
            coxsnell: dh,
            martingale: dv - dh,
            deviance: -0.5,
            pit: (-dh).exp(),
            npde: f64::NAN,
            row: None,
        }
    }

    /// T8 (#901): the TTE rows are a **third block** — after every Gaussian row and every
    /// discrete row, never interleaved by subject — carrying `ID`, `TIME`, `DV`, `CMT`
    /// and `EBE_OFV`; the four residual columns exist only when some subject has a TTE
    /// row, blank on every earlier row; `CMT` is forced on even when the Gaussian rows are
    /// single-CMT; and an unknown column (`IPRED`, `N_OBS`) is blank on a TTE row.
    ///
    /// Dies on: the columns created unconditionally, the TTE rows appended before the
    /// discrete ones or per subject, the residual columns not NaN-filled for earlier
    /// rows, `CMT` not forced, a residual landing in the wrong column.
    #[cfg(feature = "survival")]
    #[test]
    fn sdtab_tte_rows_are_a_third_block_with_their_own_columns() {
        let population = Population {
            subjects: vec![sdtab_subject("1", 1, vec![1]), sdtab_subject("2", 1, vec![1])],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        let col = |cols: &[(String, Vec<f64>)], name: &str| {
            cols.iter().find(|(n, _)| n == name).map(|(_, v)| v.clone())
        };

        // No TTE rows: none of the four columns, and no forced CMT.
        let plain =
            minimal_sdtab_result(vec![sdtab_subject_result("1", 1), sdtab_subject_result("2", 1)]);
        let cols = sdtab(&plain, &population);
        for name in TTE_RESIDUAL_COLUMNS {
            assert!(col(&cols, name).is_none(), "{name} without a TTE row");
        }
        assert!(col(&cols, "CMT").is_none());

        // TTE rows alone, no discrete row to force it: `CMT` is still written.
        let mut t1 = sdtab_subject_result("2", 1);
        t1.tte_rows.push(tte_row(5.0, 1.0, 0.5));
        let tte_only = minimal_sdtab_result(vec![sdtab_subject_result("1", 1), t1]);
        let cols = sdtab(&tte_only, &population);
        assert_eq!(col(&cols, "CMT").unwrap(), [1.0, 1.0, 4.0]);

        let mut s0 = sdtab_subject_result("1", 1);
        s0.ofv_contribution = 11.0;
        s0.discrete_rows.push(crate::types::DiscreteObsDiagnostic {
            cmt: 3,
            time: 2.0,
            model_time: 2.0,
            dv: 1.0,
            pred: 0.5,
            ipred: 0.6,
            iwres: 0.8,
            row: None,
        });
        s0.tte_rows.push(tte_row(7.0, 1.0, 0.25));
        let mut s1 = sdtab_subject_result("2", 1);
        s1.ofv_contribution = 22.0;
        s1.tte_rows.push(tte_row(5.0, 1.0, 0.5));
        s1.tte_rows.push(tte_row(9.0, 0.0, 0.75));
        let result = minimal_sdtab_result(vec![s0, s1]);
        let cols = sdtab(&result, &population);
        let n = cols[0].1.len();
        assert!(cols.iter().all(|(_, v)| v.len() == n), "ragged sdtab");
        // 2 Gaussian rows, 1 discrete row, 3 TTE rows — in that order.
        assert_eq!(n, 6);
        assert_eq!(col(&cols, "ID").unwrap(), [1.0, 2.0, 1.0, 1.0, 2.0, 2.0]);
        assert_eq!(col(&cols, "CMT").unwrap(), [1.0, 1.0, 3.0, 4.0, 4.0, 4.0]);
        assert_eq!(col(&cols, "TIME").unwrap()[3..], [7.0, 5.0, 9.0]);
        assert_eq!(col(&cols, "DV").unwrap()[3..], [1.0, 1.0, 0.0]);
        assert_eq!(col(&cols, "EBE_OFV").unwrap()[3..], [11.0, 22.0, 22.0]);
        let names: Vec<&str> = cols.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names[names.len() - 4..], TTE_RESIDUAL_COLUMNS);
        let want = [
            ("COXSNELL", [0.25, 0.5, 0.75]),
            ("MARTINGALE", [0.75, 0.5, -0.75]),
            ("DEVIANCE", [-0.5, -0.5, -0.5]),
            ("PIT", [(-0.25f64).exp(), (-0.5f64).exp(), (-0.75f64).exp()]),
        ];
        for (name, tail) in want {
            let v = col(&cols, name).unwrap();
            assert!(v[..3].iter().all(|x| x.is_nan()), "{name} on earlier rows");
            assert_eq!(v[3..], tail, "{name}");
        }
        for name in ["IPRED", "N_OBS"] {
            assert!(col(&cols, name).unwrap()[3..].iter().all(|x| x.is_nan()));
        }

        // A simulated population's generating class reaches the TTE rows too (#2372),
        // per subject: review round 1, row 3 (MIXNUM blanked on TTE rows survived).
        let mut population = population;
        population.subjects[0].simulated_mixnum = Some(1);
        population.subjects[1].simulated_mixnum = Some(2);
        let cols = sdtab(&result, &population);
        assert_eq!(col(&cols, "MIXNUM").unwrap()[3..], [1.0, 2.0, 2.0]);
    }

    /// T9 (#901), T6 (#911): the restored-fit refusal over model × {binary, TTE, both,
    /// neither} × {TTE rows, none}. A `.fitrx` bundle carries the TTE rows since #911, so a
    /// restored fit is refused only when its model declares a TTE endpoint **and** no
    /// subject has a row — a bundle written before #911. Discrete rows round-trip (#2695),
    /// so a binary model is never refused.
    ///
    /// Dies on: a refusal that still reads the binary endpoints, one that ignores the TTE
    /// endpoint, one keyed on the TTE endpoint alone (refuses a restored fit that has its
    /// rows), one keyed on the rows alone (refuses a binary or Gaussian model), and the
    /// deletion of either sentence of the message.
    #[cfg(feature = "survival")]
    #[test]
    fn restored_sdtab_refusal_is_keyed_on_a_tte_endpoint_without_rows() {
        const PARAMS: &str = "
[parameters]
  theta TH0(0.1, 0.001, 10.0)
  omega ETA ~ 0.1
";
        const BINARY: &str = "
[binary_model]
  cmt   = 3
  logit = TH0 + ETA
";
        const TTE: &str = "
[event_model]
  cmt    = 2
  family = exponential
  scale  = TH0 * exp(ETA)
";
        const GAUSSIAN: &str = "
[individual_parameters]
  CL = TH0 * exp(ETA)
  V  = 1.0
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ additive(SIG)
";
        let no_rows = minimal_sdtab_result(vec![sdtab_subject_result("1", 1)]);
        let mut with_rows = no_rows.clone();
        with_rows.subjects[0].tte_rows.push(tte_row(5.0, 1.0, 0.5));
        let refusal = |body: &str, sigma: bool, result: &FitResult| {
            let src = format!("{PARAMS}{}{body}", if sigma { "  sigma SIG ~ 0.1\n" } else { "" });
            let model = crate::parser::model_parser::parse_model_string(&src)
                .unwrap_or_else(|e| panic!("{e}\n{src}"));
            restored_sdtab_refusal(&model, result)
        };
        // Binary rows round-trip (#2695), so a binary model alone is not refused, and
        // neither is a Gaussian one — with or without TTE rows on the result.
        for r in [&no_rows, &with_rows] {
            assert_eq!(refusal(BINARY, false, r), None);
            assert_eq!(refusal(GAUSSIAN, true, r), None);
        }
        // A TTE model whose bundle carried its rows (#911) is not refused either.
        assert_eq!(refusal(TTE, false, &with_rows), None);
        assert_eq!(refusal(&format!("{BINARY}{TTE}"), false, &with_rows), None);
        // A TTE model with no rows is a bundle written before #911: refused.
        let tte = refusal(TTE, false, &no_rows).expect("TTE without rows refused");
        assert_eq!(refusal(&format!("{BINARY}{TTE}"), false, &no_rows).as_ref(), Some(&tte));
        // First sentence: what the bundle lacks and why that matters.
        assert!(tte.contains("restored from a `.fitrx` bundle written before"), "{tte}");
        assert!(tte.contains("time-to-event rows were bundled"), "{tte}");
        assert!(tte.contains("declares a time-to-event endpoint"), "{tte}");
        assert!(tte.contains("silently missing those rows"), "{tte}");
        // Second sentence: the two ways out, and the issue.
        assert!(tte.contains("Re-run the fit"), "{tte}");
        assert!(tte.contains("save it again with a current ferx"), "{tte}");
        assert!(tte.contains("#911"), "{tte}");
        // No longer true after #911, and never about the binary endpoint.
        assert!(!tte.contains("does not round-trip"), "{tte}");
        assert!(!tte.contains("binary"), "{tte}");

        // Wired into the writer: a restored TTE fit with its rows writes the table ...
        let population = Population {
            subjects: vec![sdtab_subject("1", 1, vec![1])],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        let dir = tempfile::tempdir().unwrap();
        let mut restored = with_rows.clone();
        restored.restored_from_checkpoint = true;
        restored.model_text = Some(format!("{PARAMS}{TTE}"));
        let ok_path = dir.path().join("sdtab_rows.csv");
        write_sdtab_csv(&restored, &population, ok_path.to_str().unwrap())
            .expect("a restored TTE fit with its rows writes sdtab");
        assert!(ok_path.exists());

        // ... and one without them is refused before any file exists.
        let mut result = no_rows;
        result.restored_from_checkpoint = true;
        result.model_text = Some(format!("{PARAMS}{TTE}"));
        let path = dir.path().join("sdtab.csv");
        let err = write_sdtab_csv(&result, &population, path.to_str().unwrap()).unwrap_err();
        assert_eq!(err, tte);
        assert!(!path.exists());
    }

    #[test]
    fn sdtab_mixture_columns_absent_for_non_mixture_fit() {
        // sdtab_subject_result leaves pmix/mixest None (the non-mixture default).
        let result = minimal_sdtab_result(vec![sdtab_subject_result("1", 2)]);
        let population = Population {
            subjects: vec![sdtab_subject("1", 2, vec![1, 1])],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };

        let cols = sdtab(&result, &population);
        assert!(
            cols.iter().all(|(name, _)| name != "MIXEST" && !name.starts_with("PMIX_")),
            "MIXEST/PMIX_* columns should be absent for a non-mixture fit"
        );
    }

    #[test]
    fn sdtab_cmt_column_absent_for_single_cmt() {
        let result = minimal_sdtab_result(vec![sdtab_subject_result("1", 2)]);
        let population = Population {
            subjects: vec![sdtab_subject("1", 2, vec![1, 1])],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };

        let cols = sdtab(&result, &population);
        assert!(
            cols.iter().all(|(name, _)| name != "CMT"),
            "CMT column should be absent when all obs_cmts == 1"
        );
    }

    #[test]
    fn sdtab_omits_eta_columns_even_when_etas_present() {
        // Fast (no-fit) mirror of the slow-tests integration guard
        // `tests/map_estimates_outputs.rs::sdtab_omits_eta_columns_after_fit`.
        // sdtab is strictly per-observation; per-subject EBEs live in
        // `ebe_etas` on the R side, so even a BSV model with named etas must
        // NOT surface ETA* columns. This runs under `cargo test --lib`, so the
        // contract is enforced on every PR — not only in the nightly slow-tests
        // (a column-shape regression slipped in once because the only guard
        // required a full fit; this catches that class pre-merge).
        let mut sr = sdtab_subject_result("1", 2);
        sr.eta = nalgebra::DVector::from_vec(vec![0.1, -0.2]);
        let mut result = minimal_sdtab_result(vec![sr]);
        result.eta_names = vec!["ETA_CL".to_string(), "ETA_V".to_string()];

        let population = Population {
            subjects: vec![sdtab_subject("1", 2, vec![1, 1])],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };

        let cols = sdtab(&result, &population);
        let names: Vec<&str> = cols.iter().map(|(n, _)| n.as_str()).collect();

        let eta_cols: Vec<&&str> = names.iter().filter(|n| n.starts_with("ETA")).collect();
        assert!(
            eta_cols.is_empty(),
            "sdtab must not contain ETA columns (EBEs live in ebe_etas); found: {eta_cols:?}"
        );

        // Per-observation contract still holds (a future accidental column drop
        // also fails here).
        for required in [
            "ID", "TIME", "DV", "PRED", "IPRED", "CWRES", "IWRES", "EBE_OFV", "N_OBS", "TAFD",
            "TAD",
        ] {
            assert!(
                names.contains(&required),
                "sdtab missing required column `{required}`; have: {names:?}"
            );
        }
    }

    // ── Fix 4: non-numeric subject IDs fall back to 1-based loop index ───────

    /// When a subject ID cannot be parsed as f64 the in-memory sdtab ID column
    /// falls back to the 1-based loop index rather than panicking or silently
    /// emitting 0. The written CSV carries the ID text instead (#3231).
    #[test]
    fn sdtab_id_column_falls_back_for_non_numeric_ids() {
        let result = minimal_sdtab_result(vec![
            sdtab_subject_result("PT-001", 1),
            sdtab_subject_result("PT-002", 1),
        ]);
        let population = Population {
            subjects: vec![
                sdtab_subject("PT-001", 1, vec![1]),
                sdtab_subject("PT-002", 1, vec![1]),
            ],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };

        let cols = sdtab(&result, &population);
        let id_col = cols
            .iter()
            .find(|(name, _)| name == "ID")
            .map(|(_, v)| v.clone())
            .expect("ID column missing");

        // Fallback: 1-based loop indices (1.0, 2.0), not NaN or 0.
        assert_eq!(
            id_col,
            vec![1.0, 2.0],
            "non-numeric IDs should fall back to 1-based index, got {:?}",
            id_col
        );
    }

    // ── #3231: the written sdtab carries the subject's ID text ───────────────

    /// A population whose subject `i` has `ids[i]` and `n_obs[i]` Gaussian rows.
    fn id_text_population(ids: &[&str], n_obs: &[usize]) -> Population {
        Population {
            subjects: ids
                .iter()
                .zip(n_obs)
                .map(|(id, &n)| sdtab_subject(id, n, vec![1; n]))
                .collect(),
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        }
    }

    /// The `ID` cells of `write_sdtab_csv`'s file, parsed back with the `csv` crate.
    fn written_sdtab_ids(result: &FitResult, population: &Population) -> Vec<String> {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("sdtab.csv");
        write_sdtab_csv(result, population, path.to_str().unwrap()).expect("write sdtab");
        let mut reader = csv::Reader::from_path(&path).expect("open sdtab");
        let n_cols = reader.headers().expect("header").len();
        assert_eq!(&reader.headers().unwrap()[0], "ID");
        reader
            .records()
            .map(|r| {
                let r = r.expect("record");
                assert_eq!(r.len(), n_cols, "a split row: {r:?}");
                r[0].to_string()
            })
            .collect()
    }

    /// Each subject's ID text is written verbatim, so IDs the numeric column merges
    /// (`1` / `1.0` / `001`), or turns into a position that collides with a real
    /// subject (`S1` at position 4, next to `4`), stay distinct. Unequal obs counts
    /// make row index ≠ subject index.
    ///
    /// Dies on: the `{:.6}` numeric ID writer; dropping `csv_escape` (`P,7` splits
    /// the row); `result.subjects[row].id` without the row→subject map.
    #[test]
    fn written_sdtab_id_is_the_subject_id_text_verbatim() {
        let ids = ["1", "1.0", "001", "S1", "4", "P,7"];
        let n_obs = [2, 1, 3, 1, 2, 1];
        let result = minimal_sdtab_result(
            ids.iter().zip(n_obs).map(|(id, n)| sdtab_subject_result(id, n)).collect(),
        );
        let population = id_text_population(&ids, &n_obs);

        let written = written_sdtab_ids(&result, &population);
        let want: Vec<String> = ids
            .iter()
            .zip(n_obs)
            .flat_map(|(id, n)| std::iter::repeat(id.to_string()).take(n))
            .collect();
        assert_eq!(written, want);
        let distinct: std::collections::BTreeSet<&String> = written.iter().collect();
        assert_eq!(distinct.len(), ids.len(), "the six IDs stay pairwise distinct");
    }

    /// Numeric IDs are written as the data spells them, not as `101.000000`; `NaN`
    /// and `1e400` (which parse as non-finite numbers) are not blanked; an ID
    /// reused in a non-contiguous block (two subjects, one text) keeps its text on
    /// both and is not renumbered.
    ///
    /// Dies on: the `{:.6}` numeric ID writer.
    #[test]
    fn written_sdtab_numeric_ids_are_not_reformatted() {
        let ids = ["101", "202", "NaN", "1e400", "101"];
        let n_obs = [1, 1, 1, 1, 1];
        let result = minimal_sdtab_result(
            ids.iter().zip(n_obs).map(|(id, n)| sdtab_subject_result(id, n)).collect(),
        );
        let population = id_text_population(&ids, &n_obs);
        assert_eq!(written_sdtab_ids(&result, &population), ids);
    }

    /// Discrete rows (appended after every Gaussian row) name the subject that owns
    /// them, not the subject at the same row position.
    ///
    /// Dies on: the discrete append site not recording (or misrecording) its row's
    /// subject.
    #[test]
    fn written_sdtab_discrete_rows_name_their_subject() {
        let discrete = |time: f64| crate::types::DiscreteObsDiagnostic {
            cmt: 2,
            time,
            model_time: time,
            dv: 1.0,
            pred: 0.5,
            ipred: 0.6,
            iwres: 0.8,
            row: None,
        };
        let s0 = sdtab_subject_result("A", 1);
        let mut s1 = sdtab_subject_result("B7", 2);
        s1.discrete_rows.push(discrete(3.0));
        s1.discrete_rows.push(discrete(4.0));
        let mut s2 = sdtab_subject_result("C", 1);
        s2.discrete_rows.push(discrete(5.0));
        let result = minimal_sdtab_result(vec![s0, s1, s2]);
        let population = id_text_population(&["A", "B7", "C"], &[1, 2, 1]);
        assert_eq!(
            written_sdtab_ids(&result, &population),
            ["A", "B7", "B7", "C", "B7", "B7", "C"],
            "4 Gaussian rows, then 3 discrete rows"
        );
    }

    /// Time-to-event rows (the last block) name the subject that owns them, after a
    /// discrete row, so the discrete → TTE hand-off is exercised.
    ///
    /// Dies on: the TTE append site not recording (or misrecording) its row's
    /// subject; either append site recording once per column instead of once per
    /// row (the row-map length assert in `sdtab_rows`, PR #3263 review S1).
    #[cfg(feature = "survival")]
    #[test]
    fn written_sdtab_tte_rows_name_their_subject() {
        let mut s0 = sdtab_subject_result("A", 2);
        s0.discrete_rows.push(crate::types::DiscreteObsDiagnostic {
            cmt: 2,
            time: 3.0,
            model_time: 3.0,
            dv: 1.0,
            pred: 0.5,
            ipred: 0.6,
            iwres: 0.8,
            row: None,
        });
        let mut s1 = sdtab_subject_result("B7", 1);
        s1.tte_rows.push(tte_row(5.0, 1.0, 0.5));
        s1.tte_rows.push(tte_row(9.0, 0.0, 0.75));
        let mut s2 = sdtab_subject_result("C", 1);
        s2.tte_rows.push(tte_row(7.0, 1.0, 0.25));
        let result = minimal_sdtab_result(vec![s0, s1, s2]);
        let population = id_text_population(&["A", "B7", "C"], &[2, 1, 1]);
        assert_eq!(
            written_sdtab_ids(&result, &population),
            ["A", "A", "B7", "C", "A", "B7", "B7", "C"],
            "4 Gaussian rows, 1 discrete row, then 3 TTE rows"
        );
    }

    // ── fmt_num / fixed_label: pure formatting helpers ───────────────────────

    #[test]
    fn fmt_num_nan_is_blank_finite_is_six_dp() {
        assert_eq!(fmt_num(f64::NAN), "");
        assert_eq!(fmt_num(1.5), "1.500000");
        assert_eq!(fmt_num(0.0), "0.000000");
        assert_eq!(fmt_num(-2.25), "-2.250000");
    }

    #[test]
    fn fixed_label_appends_fix_tag() {
        assert_eq!(fixed_label("CL"), "CL [FIX]");
    }

    // ── write_sdtab_csv: round-trips through the file writer ──────────────────

    #[test]
    fn write_sdtab_csv_emits_header_and_blanks_nan_residuals() {
        // One subject, two observations; the second observation is BLOQ, so its
        // CWRES/IWRES are NaN and must serialize to an empty cell, not "NaN".
        let sr = SubjectResult {
            id: "7".to_string(),
            eta: nalgebra::DVector::zeros(0),
            ipred: vec![10.0, 5.0],
            pred: vec![11.0, 6.0],
            iwres: vec![0.25, f64::NAN],
            cwres: vec![-0.5, f64::NAN],
            npde: vec![],
            npd: vec![],
            epred: vec![],
            pwres: vec![],
            ofv_contribution: 3.0,
            cens: vec![0, 1],
            n_obs: 2,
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
        };
        let result = minimal_sdtab_result(vec![sr]);
        let population = Population {
            subjects: vec![sdtab_subject("7", 2, vec![1, 1])],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: Vec::new(),
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("sdtab.csv");
        write_sdtab_csv(&result, &population, path.to_str().unwrap()).expect("sdtab write");
        let csv = std::fs::read_to_string(&path).expect("sdtab read");

        let mut lines = csv.lines();
        let header = lines.next().expect("header line");
        assert!(header.starts_with("ID,TIME,DV"), "header={header}");
        // Subject is BLOQ on one row → CENS column appears.
        assert!(header.contains("CENS"), "CENS column expected: {header}");
        assert!(header.contains("CWRES") && header.contains("IWRES"));

        let rows: Vec<&str> = lines.collect();
        assert_eq!(rows.len(), 2, "two observation rows expected");
        // The ID cell is the data's ID text, not `7.000000` (#3231).
        assert!(rows[0].starts_with("7,"), "row={}", rows[0]);
        // BLOQ row: trailing CWRES/IWRES cells are blank (empty between commas).
        assert!(rows[1].contains(",,"), "NaN residuals should be blank cells, got: {}", rows[1]);
    }

    // ── write_covtab_csv: CSV escaping + NaN-as-blank ────────────────────────

    #[test]
    fn write_covtab_csv_escapes_ids_and_blanks_missing() {
        use crate::types::{CovariateKind, CovariateRow, CovariateTable};
        let table = CovariateTable {
            names: vec!["WT".to_string(), "SEX".to_string()],
            kinds: vec![CovariateKind::Continuous, CovariateKind::Categorical],
            rows: vec![
                CovariateRow {
                    id: "A,1".to_string(), // comma must be quoted by the csv writer
                    time: 0.0,
                    evid: 1,
                    values: vec![70.0, 1.0],
                    used: true,
                },
                CovariateRow {
                    id: "B".to_string(),
                    time: 1.5,
                    evid: 0,
                    values: vec![f64::NAN, 0.0], // missing WT → blank cell
                    used: false,                 // removed by [data_selection]
                },
            ],
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("covtab.csv");
        write_covtab_csv(&table, path.to_str().unwrap()).expect("covtab write");
        let csv = std::fs::read_to_string(&path).expect("covtab read");

        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines[0], "ID,TIME,EVID,USED,WT,SEX");
        // ID with a comma is quoted, not split across columns.
        assert!(
            lines[1].starts_with("\"A,1\",0.000000,1,1,70.000000,1.000000"),
            "row 1 escaping wrong: {}",
            lines[1]
        );
        // Missing WT serializes to an empty cell.
        assert_eq!(lines[2], "B,1.500000,0,0,,0.000000");
    }

    // ── parameter_table: theta / omega / sigma rows ──────────────────────────

    fn full_param_result(se_theta: Option<Vec<f64>>) -> FitResult {
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r.theta = vec![2.0, 0.0];
        r.theta_names = vec!["CL".to_string(), "ZERO".to_string()];
        r.theta_fixed = vec![false, true];
        r.se_theta = se_theta;
        r.omega = DMatrix::from_row_slice(2, 2, &[0.09, 0.01, 0.01, 0.04]);
        r.eta_names = vec!["ETA_CL".to_string(), "ETA_V".to_string()];
        r
    }

    /// The cells after `label` on the row named exactly `label`, as
    /// `[estimate, se, rse, type]` (the two-word type rejoined). Panics naming
    /// the label when no row has it.
    fn table_cells(table: &str, label: &str) -> [String; 4] {
        let line = table
            .lines()
            .find(|l| {
                // The label must be the whole name: the next cell is the
                // estimate, so `ETA_V` does not match `ETA_V × ETA_CL`.
                l.strip_prefix(label).is_some_and(|r| {
                    r.starts_with(' ')
                        && r.split_whitespace().next().is_some_and(|c| c.parse::<f64>().is_ok())
                })
            })
            .unwrap_or_else(|| panic!("no `{label}` row in:\n{table}"));
        let cells: Vec<&str> = line[label.len()..].split_whitespace().collect();
        [cells[0].to_string(), cells[1].to_string(), cells[2].to_string(), cells[3..].join(" ")]
    }

    /// `full_param_result` (a 2×2 block Ω) with every SE the covariance step
    /// writes: θ, the packed lower triangle of Ω, Σ.
    fn param_table_result_with_ses() -> FitResult {
        let mut r = full_param_result(Some(vec![0.2, 0.0]));
        // Packed column-major lower triangle: (1,1), (2,1), (2,2). Three
        // distinct values, so a packed-index mix-up reads the wrong one.
        r.se_omega = Some(vec![0.011, 0.003, 0.004]);
        r.se_sigma = Some(vec![0.02]);
        r
    }

    /// #1748: Ω and Σ rows are named by their ETA / sigma names, carry the
    /// covariance step's SE and %RSE, and state their scale.
    #[test]
    fn parameter_table_names_omega_sigma_rows_and_reports_their_ses() {
        let table = parameter_table(&param_table_result_with_ses());
        // Catches: θ SE dropped. 0.2 / 2.0 = 10%.
        assert_eq!(table_cells(&table, "CL"), ["2.000000", "0.200000", "10.0", "THETA"]);
        // Catches: Ω SE hard-coded to `---` (the defect), positional labels,
        // and an SE read from the wrong packed index (0.003 / 0.004).
        // 0.011 / 0.09 = 12.2%.
        assert_eq!(table_cells(&table, "ETA_CL"), ["0.090000", "0.011000", "12.2", "OMEGA var"]);
        // 0.004 / 0.04 = 10%; a diagonal index for (2,2) would read 0.003.
        assert_eq!(table_cells(&table, "ETA_V"), ["0.040000", "0.004000", "10.0", "OMEGA var"]);
        // Catches: the block covariance unnamed or without its own SE
        // (0.003 / 0.01 = 30%).
        assert_eq!(
            table_cells(&table, "ETA_V × ETA_CL"),
            ["0.010000", "0.003000", "30.0", "OMEGA cov"]
        );
        // Catches: Σ SE hard-coded, positional label, and a scale that does
        // not say Σ is an SD. 0.02 / 0.1 = 20%.
        assert_eq!(table_cells(&table, "EPS_1"), ["0.100000", "0.020000", "20.0", "SIGMA SD"]);
        // Catches: the positional labels coming back alongside the names.
        assert!(!table.contains("OMEGA(") && !table.contains("SIGMA("), "{table}");
        // A fixed θ is labelled and has no SE, even though `se_theta` has an
        // entry for it. Catches: a fixed θ printed as if estimated.
        assert_eq!(table_cells(&table, "ZERO [FIX]"), ["0.000000", "---", "---", "THETA"]);
    }

    /// #1748: with no covariance step every SE and %RSE is `---`, and only then.
    #[test]
    fn parameter_table_dashes_se_when_absent() {
        let table = parameter_table(&full_param_result(None));
        for label in ["CL", "ETA_CL", "ETA_V", "ETA_V × ETA_CL", "EPS_1"] {
            let [_, se, rse, _] = table_cells(&table, label);
            assert_eq!((se.as_str(), rse.as_str()), ("---", "---"), "{label}:\n{table}");
        }
    }

    /// #1748: a diagonal Ω's structural-zero off-diagonals are not estimates,
    /// so they get no row; a fixed ETA is labelled `[FIX]` with no SE.
    #[test]
    fn parameter_table_skips_a_diagonal_omegas_off_diagonals() {
        let mut r = param_table_result_with_ses();
        r.omega = DMatrix::from_row_slice(2, 2, &[0.09, 0.0, 0.0, 0.04]);
        r.se_omega = Some(vec![0.011, 0.004]); // diagonal layout: one per ETA
        r.omega_fixed = vec![false, true];
        let table = parameter_table(&r);
        // Catches: the structural zero listed as a covariance estimate.
        assert!(!table.contains("OMEGA cov") && !table.contains('×'), "{table}");
        assert_eq!(table.matches("OMEGA var").count(), 2, "{table}");
        // Catches: the diagonal-layout SE not read.
        assert_eq!(table_cells(&table, "ETA_CL"), ["0.090000", "0.011000", "12.2", "OMEGA var"]);
        // Catches: a fixed ETA printed as estimated, with the SE slot's value.
        assert_eq!(table_cells(&table, "ETA_V [FIX]"), ["0.040000", "---", "---", "OMEGA var"]);
    }

    /// #1748: the IOV κ rows `format_summary` gained in #1657 — each variance
    /// with its SE, a block-κ covariance named like Ω's with `---` (the
    /// covariance step reports no SE for it).
    #[test]
    fn parameter_table_lists_iov_kappa_rows() {
        let mut r = param_table_result_with_ses();
        r.omega_iov = Some(DMatrix::from_row_slice(2, 2, &[0.05, 0.002, 0.002, 0.03]));
        r.kappa_names = vec!["KAPPA_CL".into(), "KAPPA_V".into()];
        r.kappa_fixed = vec![false, false];
        r.se_kappa = Some(vec![0.005, 0.006]);
        let table = parameter_table(&r);
        // Catches: no κ rows (the omission), and a kappa SE from the wrong slot.
        // 0.005 / 0.05 = 10%, 0.006 / 0.03 = 20%.
        assert_eq!(table_cells(&table, "KAPPA_CL"), ["0.050000", "0.005000", "10.0", "KAPPA var"]);
        assert_eq!(table_cells(&table, "KAPPA_V"), ["0.030000", "0.006000", "20.0", "KAPPA var"]);
        // Catches: a block-κ covariance dropped, or given a borrowed SE.
        assert_eq!(
            table_cells(&table, "KAPPA_V × KAPPA_CL"),
            ["0.002000", "---", "---", "KAPPA cov"]
        );
        // No IOV → no κ rows. Catches: κ rows printed from an absent matrix.
        let no_iov = parameter_table(&param_table_result_with_ses());
        assert!(!no_iov.contains("KAPPA"), "{no_iov}");
    }

    /// #1748: a `block_omega … FIX` / `block_kappa … FIX` fixes every entry
    /// of the block (the parser refuses a partly fixed one), so its covariance
    /// row is `[FIX]` with no SE, like its variances — even when `se_omega`
    /// carries a slot for it.
    #[test]
    fn parameter_table_marks_a_fixed_blocks_covariance_fix() {
        let mut r = param_table_result_with_ses();
        r.omega_fixed = vec![true, true];
        r.omega_iov = Some(DMatrix::from_row_slice(2, 2, &[0.05, 0.002, 0.002, 0.03]));
        r.kappa_names = vec!["KAPPA_CL".into(), "KAPPA_V".into()];
        r.kappa_fixed = vec![true, true];
        // Non-zero SE slots, so a fixed row that kept its SE would show one.
        r.se_kappa = Some(vec![0.005, 0.006]);
        let table = parameter_table(&r);
        // Catches: the κ variances of a fixed block printed as estimated (the
        // fixed flag dropped at the κ-variance call site).
        assert_eq!(table_cells(&table, "KAPPA_CL [FIX]"), ["0.050000", "---", "---", "KAPPA var"]);
        assert_eq!(table_cells(&table, "KAPPA_V [FIX]"), ["0.030000", "---", "---", "KAPPA var"]);
        // Catches: an off-diagonal of a fixed block printed as estimated.
        assert_eq!(
            table_cells(&table, "ETA_V × ETA_CL [FIX]"),
            ["0.010000", "---", "---", "OMEGA cov"]
        );
        assert_eq!(
            table_cells(&table, "KAPPA_V × KAPPA_CL [FIX]"),
            ["0.002000", "---", "---", "KAPPA cov"]
        );
    }

    /// #1748 review: a fixed σ and a fixed κ variance are `[FIX]` with no SE
    /// even when their SE slot holds a number; the free twin beside each, with
    /// the same estimate and SE, keeps its SE. Every cell is checked.
    #[test]
    fn parameter_table_marks_fixed_sigma_and_kappa_variances() {
        let mut r = param_table_result_with_ses();
        r.sigma = vec![0.1, 0.1];
        r.sigma_names = vec!["EPS_FREE".into(), "EPS_FIXED".into()];
        r.sigma_fixed = vec![false, true];
        r.se_sigma = Some(vec![0.02, 0.02]);
        r.omega_iov = Some(DMatrix::from_row_slice(2, 2, &[0.05, 0.0, 0.0, 0.05]));
        r.kappa_is_diagonal = Some(true);
        r.kappa_names = vec!["KAPPA_FREE".into(), "KAPPA_FIXED".into()];
        r.kappa_fixed = vec![false, true];
        r.se_kappa = Some(vec![0.005, 0.005]);
        let table = parameter_table(&r);
        // Free controls: the SE is there to be suppressed.
        assert_eq!(table_cells(&table, "EPS_FREE"), ["0.100000", "0.020000", "20.0", "SIGMA SD"]);
        assert_eq!(
            table_cells(&table, "KAPPA_FREE"),
            ["0.050000", "0.005000", "10.0", "KAPPA var"]
        );
        // Catches: the fixed flag dropped at the σ call site.
        assert_eq!(table_cells(&table, "EPS_FIXED [FIX]"), ["0.100000", "---", "---", "SIGMA SD"]);
        // Catches: the fixed flag dropped at the κ-variance call site.
        assert_eq!(
            table_cells(&table, "KAPPA_FIXED [FIX]"),
            ["0.050000", "---", "---", "KAPPA var"]
        );
    }

    /// #1748 review: an Ω covariance row is chosen by the recorded layout, not
    /// by its size. A block covariance that came to rest at exactly 0 is still
    /// an estimate and keeps its row and SE; a diagonal Ω with the identical
    /// matrix (and initial matrix) has no covariance row.
    #[test]
    fn parameter_table_lists_a_zero_block_covariance_by_layout() {
        let mut block = param_table_result_with_ses();
        block.omega = DMatrix::from_row_slice(2, 2, &[0.09, 0.0, 0.0, 0.04]);
        // Declared `block_omega (ETA_CL, ETA_V) = [0.09, 0.01, 0.04]`.
        block.omega_init = DMatrix::from_row_slice(2, 2, &[0.09, 0.01, 0.01, 0.04]);
        block.omega_is_diagonal = Some(false);
        let mut diagonal = block.clone();
        diagonal.omega_is_diagonal = Some(true);

        // Catches: rows selected by value (`|cov| > 1e-15`), which drops this
        // row and its SE. The %RSE of a zero estimate is undefined: `---`, not
        // `NaN`, beside the SE that is there.
        let t = parameter_table(&block);
        assert_eq!(table_cells(&t, "ETA_V × ETA_CL"), ["0.000000", "0.003000", "---", "OMEGA cov"]);
        // Catches: a diagonal layout's structural zero listed as an estimate.
        let t = parameter_table(&diagonal);
        assert!(!t.contains("OMEGA cov") && !t.contains('×'), "{t}");

        // With no covariance step the declared initial value alone keeps the
        // row. Catches: the initial value ignored (the SE above would hide it).
        let mut no_cov = block.clone();
        no_cov.se_omega = None;
        let t = parameter_table(&no_cov);
        assert_eq!(table_cells(&t, "ETA_V × ETA_CL"), ["0.000000", "---", "---", "OMEGA cov"]);

        // An unrecorded layout (a `.fitrx` saved before #1177) falls back to
        // the same estimate-or-initial rule.
        block.omega_is_diagonal = None;
        let t = parameter_table(&block);
        assert_eq!(table_cells(&t, "ETA_V × ETA_CL")[3], "OMEGA cov", "{t}");
    }

    /// #1748 review: a non-zero covariance below the old `1e-15` cut is listed,
    /// for Ω and for κ, while the same κ matrix under a diagonal layout is not.
    /// An exactly-zero block-κ covariance is the documented gap: `FitResult`
    /// has no initial κ matrix to tell it from a structural zero.
    #[test]
    fn parameter_table_lists_a_tiny_covariance_and_gates_kappa_by_layout() {
        let mut r = param_table_result_with_ses();
        r.omega = DMatrix::from_row_slice(2, 2, &[0.09, 1e-17, 1e-17, 0.04]);
        r.omega_is_diagonal = Some(false);
        r.omega_iov = Some(DMatrix::from_row_slice(2, 2, &[0.05, 1e-17, 1e-17, 0.03]));
        r.kappa_names = vec!["KAPPA_CL".into(), "KAPPA_V".into()];
        r.kappa_is_diagonal = Some(false);
        // Catches: the old value threshold, under which both rows vanish.
        let t = parameter_table(&r);
        assert_eq!(table_cells(&t, "ETA_V × ETA_CL"), ["0.000000", "0.003000", "---", "OMEGA cov"]);
        assert_eq!(table_cells(&t, "KAPPA_V × KAPPA_CL"), ["0.000000", "---", "---", "KAPPA cov"]);
        // Catches: κ rows selected without the layout gate.
        let mut diagonal = r.clone();
        diagonal.kappa_is_diagonal = Some(true);
        let t = parameter_table(&diagonal);
        assert!(!t.contains("KAPPA cov"), "{t}");
        // The gap, pinned so the rustdoc and amd.qmd stay true.
        let mut zero = r.clone();
        zero.omega_iov = Some(DMatrix::from_row_slice(2, 2, &[0.05, 0.0, 0.0, 0.03]));
        let t = parameter_table(&zero);
        assert!(!t.contains("KAPPA cov"), "{t}");
    }

    /// A 3-ETA mixed Ω, `block_omega (ETA_CL, ETA_V)` + `omega ETA_KA`, with
    /// the within-block covariance `cov` initialised at `init_cov`. The packed
    /// SEs follow `run_covariance` on such a fit: the cross-block slots (2,0)
    /// and (2,1) are exactly 0, the held coordinates' SE.
    fn mixed_block_omega_result(cov: f64, init_cov: f64) -> FitResult {
        let mut r = param_table_result_with_ses();
        r.eta_names = vec!["ETA_CL".into(), "ETA_V".into(), "ETA_KA".into()];
        let m =
            |c: f64| DMatrix::from_row_slice(3, 3, &[0.09, c, 0.0, c, 0.04, 0.0, 0.0, 0.0, 0.3]);
        r.omega = m(cov);
        r.omega_init = m(init_cov);
        r.omega_fixed = vec![false; 3];
        r.omega_is_diagonal = Some(false);
        // Column-major packed lower triangle: (0,0) (1,0) (2,0) (1,1) (2,1) (2,2).
        r.se_omega = Some(vec![0.011, 0.003, 0.0, 0.004, 0.0, 0.05]);
        r
    }

    /// #1748 review round 2: `block_omega (ETA_CL, ETA_V) = [0.09, 0.0, 0.04]`
    /// declares a covariance initialised at 0, and a fit (or an evaluation at
    /// the initial estimates) can leave it there. Its SE is positive, so it is
    /// an estimate and keeps its row. The cross-block entries of the same
    /// matrix are equally 0 in estimate and initial value, but their SE is
    /// exactly 0: they stay out.
    #[test]
    fn parameter_table_keeps_a_zero_initialised_block_covariance_by_its_se() {
        let t = parameter_table(&mixed_block_omega_result(0.0, 0.0));
        // Catches: selection by estimate / initial value alone (round 1).
        assert_eq!(table_cells(&t, "ETA_V × ETA_CL"), ["0.000000", "0.003000", "---", "OMEGA cov"]);
        // Catches: every off-diagonal of a non-diagonal layout listed, or a
        // zero SE counted as evidence (`>= 0`).
        assert!(!t.contains("ETA_KA ×"), "{t}");
        assert_eq!(t.matches("OMEGA cov").count(), 1, "{t}");
        // With no covariance step the zero-initialised entry has no evidence
        // left and is omitted — the documented gap, pinned.
        let mut no_cov = mixed_block_omega_result(0.0, 0.0);
        no_cov.se_omega = None;
        let t = parameter_table(&no_cov);
        assert!(!t.contains("OMEGA cov"), "{t}");
        // A present but zero SE is not evidence either: a `FIX` block's held
        // coordinates get SE exactly 0 even when the covariance step ran, so
        // `block_omega (ETA_CL, ETA_V) = [0.09, 0.0, 0.04] FIX` is omitted too —
        // the same gap, pinned with SEs present.
        let mut fixed = mixed_block_omega_result(0.0, 0.0);
        fixed.omega_fixed = vec![true, true, false];
        fixed.se_omega = Some(vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.05]);
        let t = parameter_table(&fixed);
        assert!(!t.contains("OMEGA cov"), "{t}");
        assert_eq!(table_cells(&t, "ETA_KA"), ["0.300000", "0.050000", "16.7", "OMEGA var"]);
    }

    /// #1748 review round 2: a mixed block + diagonal Ω and κ list the
    /// within-block covariance and neither cross-block structural zero, with
    /// SEs (Ω) and without (Ω with no covariance step, and κ, which has none).
    #[test]
    fn parameter_table_omits_the_cross_block_zeros_of_a_mixed_layout() {
        let mut r = mixed_block_omega_result(0.01, 0.01);
        let t = parameter_table(&r);
        assert_eq!(
            table_cells(&t, "ETA_V × ETA_CL"),
            ["0.010000", "0.003000", "30.0", "OMEGA cov"]
        );
        // Catches: the whole lower triangle of a non-diagonal layout listed.
        assert!(!t.contains("ETA_KA ×"), "{t}");
        r.se_omega = None;
        let t = parameter_table(&r);
        assert_eq!(table_cells(&t, "ETA_V × ETA_CL"), ["0.010000", "---", "---", "OMEGA cov"]);
        assert!(!t.contains("ETA_KA ×"), "{t}");

        // κ: `block_kappa (KAPPA_CL, KAPPA_V)` + `kappa KAPPA_KA`.
        r.omega_iov = Some(DMatrix::from_row_slice(
            3,
            3,
            &[0.05, 0.002, 0.0, 0.002, 0.03, 0.0, 0.0, 0.0, 0.02],
        ));
        r.kappa_names = vec!["KAPPA_CL".into(), "KAPPA_V".into(), "KAPPA_KA".into()];
        r.kappa_is_diagonal = Some(false);
        let t = parameter_table(&r);
        assert_eq!(table_cells(&t, "KAPPA_V × KAPPA_CL"), ["0.002000", "---", "---", "KAPPA cov"]);
        // Catches: the cross-block κ zeros listed.
        assert!(!t.contains("KAPPA_KA ×"), "{t}");
        assert_eq!(t.matches("KAPPA cov").count(), 1, "{t}");
    }

    // ── format_comparison: multi-run Markdown table ──────────────────────────

    #[test]
    fn format_comparison_tabulates_runs_side_by_side() {
        let mut a = full_param_result(Some(vec![0.2, 0.0]));
        a.model_name = "run_a".into();
        a.ofv = 100.0;
        a.wall_time_secs = 12.5;
        let mut b = full_param_result(Some(vec![0.3, 0.0]));
        b.model_name = "run_b".into();
        b.ofv = 90.0;
        b.wall_time_secs = 8.0;

        let md = format_comparison(&[("run_a".into(), &a), ("run_b".into(), &b)]);

        // Header row carries both run labels.
        assert!(md.contains("| Run | run_a | run_b |"), "{md}");
        // Markdown separator row present.
        assert!(md.contains("| --- | --- | --- |"), "{md}");
        // Run-info rows.
        assert!(md.contains("| OFV | 100.0000 | 90.0000 |"), "{md}");
        // ΔOFV is relative to the first run (0 for the reference column).
        assert!(md.contains("| ΔOFV | +0.0000 | -10.0000 |"), "{md}");
        assert!(md.contains("| Runtime (s) | 12.5 | 8.0 |"), "{md}");
        // Section headers + a THETA estimate with %RSE (SE 0.2 / est 2.0 = 10%).
        assert!(md.contains("**THETA**"), "{md}");
        assert!(md.contains("| CL | 2.0000 (10.0%)"), "{md}");
        assert!(md.contains("**OMEGA**"), "{md}");
        assert!(md.contains("**SIGMA**"), "{md}");
    }

    /// A SEQMAP fit has no information criterion (`aic`/`bic` are `None`): the console says
    /// why in SEQMAP's own words, the YAML writes `null` and the comparison table `n/a`, while
    /// the same fit with values prints both — so a writer that always or never skips them, or
    /// a message that names the wrong estimator, reddens this.
    #[test]
    fn a_seqmap_fit_prints_no_information_criteria() {
        let dir = tempfile::tempdir().expect("tempdir");
        let with = crate::types::test_helpers::minimal_fit_result();
        let mut without = with.clone();
        without.method = EstimationMethod::SeqMap;
        without.aic = None;
        without.bic = None;
        let yaml = |r: &FitResult, name: &str| {
            let path = dir.path().join(name);
            write_estimates_yaml(r, path.to_str().unwrap()).expect("yaml write");
            std::fs::read_to_string(&path).expect("yaml read")
        };

        let (sum_with, sum_without) = (format_summary(&with), format_summary(&without));
        assert!(sum_with.contains("AIC:  110.0000") && sum_with.contains("BIC:  115.0000"));
        assert!(!sum_with.contains("SEQMAP"), "{sum_with}");
        assert!(
            sum_without.contains("AIC/BIC: n/a \u{2014} the SEQMAP objective is a forecast score")
                && !sum_without.contains("AIC:  ")
                && !sum_without.contains("no likelihood"),
            "{sum_without}"
        );
        let (y_with, y_without) = (yaml(&with, "with.yaml"), yaml(&without, "without.yaml"));
        assert!(y_with.contains("  aic: 110.") && y_with.contains("  bic: 115."), "{y_with}");
        assert!(
            y_without.contains("  aic: null") && y_without.contains("  bic: null"),
            "{y_without}"
        );
        assert!(!y_without.contains("NaN"), "{y_without}");
        let md = format_comparison(&[("a".into(), &with), ("b".into(), &without)]);
        assert!(md.contains("| AIC | 110.0000 | n/a |"), "{md}");
        assert!(md.contains("| BIC | 115.0000 | n/a |"), "{md}");
    }

    #[test]
    fn format_comparison_marks_missing_parameters() {
        let a = full_param_result(None); // thetas: CL, ZERO
        let mut b = full_param_result(None);
        b.theta = vec![2.0];
        b.theta_names = vec!["CL".into()]; // no ZERO
        b.theta_fixed = vec![false];

        let md = format_comparison(&[("a".into(), &a), ("b".into(), &b)]);
        // ZERO exists only in run `a`; run `b`'s cell is an em dash.
        let zero_row = md.lines().find(|l| l.starts_with("| ZERO |")).expect("ZERO row");
        assert!(zero_row.contains("—"), "{zero_row}");
    }

    #[test]
    fn format_comparison_empty_is_empty() {
        assert!(format_comparison(&[]).is_empty());
    }

    // ── print_results: stderr smoke test (exercises both header branches) ────

    #[test]
    fn print_results_smoke_single_and_chain() {
        // Single-method, with SEs and a fixed theta.
        print_results(&full_param_result(Some(vec![0.2, 0.0])));
        // Method chain (>1) + no SEs → the alternate header + "N/A" branch.
        let mut chained = full_param_result(None);
        chained.method_chain = vec![EstimationMethod::Saem, EstimationMethod::FoceI];
        chained.converged = false;
        print_results(&chained);
    }

    // ── comprehensive report fixtures: exercise every optional section ────────

    use crate::types::{ImportanceSamplingResult, KappaTreatment};

    /// A FitResult with *every* optional reporting section populated: free +
    /// fixed thetas with SEs, a 2×2 block omega (off-diagonal correlation),
    /// a combined (proportional + additive) sigma, a 2×2 block omega_iov,
    /// importance-sampling results with a low-ESS subject, SIR CIs for
    /// theta/omega/sigma, eta/eps/kappa shrinkage (with a NaN entry), a
    /// computed covariance, and a warning. Drives the maximal branch coverage
    /// of both `print_results` and `write_estimates_yaml` in one pass.
    /// The per-subject variational posterior reaches the YAML.
    ///
    /// `FitResult::vi::eta_means` / `eta_covs` were previously reachable only from the Rust
    /// and R APIs, which made the CLI unable to support any per-subject comparison against
    /// another tool — the concrete blocker was Tier 2 of `VI_VALIDATION.md` Anchor B.
    ///
    /// Three things are asserted, and the ID keying is the one that matters most: a row that
    /// could not be matched back to a subject would be useless for exactly the comparison
    /// this emission exists to enable.
    #[test]
    fn vi_per_subject_posterior_is_emitted_with_ids_and_full_covariance() {
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r.method = EstimationMethod::Vi;
        r.method_chain = vec![EstimationMethod::Vi];
        r.eta_names = vec!["ETA_CL".into(), "ETA_V".into()];
        r.subjects = vec![sdtab_subject_result("subj-A", 1), sdtab_subject_result("subj-B", 1)];
        r.vi = Some(ViResult {
            neg_two_elbo: -12.5,
            data_term: -20.0,
            kl_term: 3.75,
            n_iterations: 100,
            converged: true,
            family: "full_rank".into(),
            n_mc_samples: 8,
            kl: "analytic".into(),
            n_kl_fallback_subjects: 0,
            elbo_trace: vec![1.0, 0.5],
            objective_trace: vec![1.0, 0.5],
            eta_means: vec![vec![0.25, -0.5], vec![-0.125, 0.75]],
            // Deliberately non-diagonal: a diagonal-only emission would pass a
            // weaker test and would discard what a full-rank family is for.
            eta_covs: vec![
                vec![vec![0.04, 0.01], vec![0.01, 0.09]],
                vec![vec![0.16, -0.02], vec![-0.02, 0.25]],
            ],
            kappa_means: vec![Vec::new(), Vec::new()],
            n_fd_subjects: 0,
            elbo_tightness_ratio: 1.02,
            superseded_by: None,
        });

        let dir = std::env::temp_dir().join(format!("ferx_vi_yaml_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml writes");
        let out = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_dir_all(&dir).ok();

        assert!(
            out.contains("eta_names: [ETA_CL, ETA_V]"),
            "eta names must be emitted so the vectors below can be read; got:\n{out}"
        );
        // Keyed by ID, in subject order. Quoted, because a subject ID is free-form data.
        assert!(
            out.contains("- id: \"subj-A\"") && out.contains("- id: \"subj-B\""),
            "each posterior must carry its subject id; got:\n{out}"
        );
        assert!(
            out.contains("mean: [0.250000, -0.500000]"),
            "variational means must round-trip; got:\n{out}"
        );
        // The off-diagonal is the assertion with teeth.
        assert!(
            out.contains("- [0.04000000, 0.01000000]")
                && out.contains("- [0.01000000, 0.09000000]"),
            "the full covariance including off-diagonals must be emitted; got:\n{out}"
        );
        assert!(
            !out.contains("kappa_means"),
            "a non-IOV fit must not emit an empty kappa_means block; got:\n{out}"
        );
    }

    /// Subject IDs that mean something else in YAML must survive the round trip.
    ///
    /// The point of keying the posterior by ID is that a row can be matched back to the
    /// data. An unquoted `001` parses back as the integer `1`, `a: b` changes the
    /// document's shape, `#x` truncates to nothing, and an embedded quote can make the
    /// file unparseable — each of which defeats that. The IDs here are all real shapes
    /// (zero-padded numeric IDs are the norm in NONMEM datasets).
    #[test]
    fn vi_posterior_ids_are_quoted_and_escaped() {
        let ids = ["001", "a: b", "#x", "say \"hi\"", "true"];
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r.method = EstimationMethod::Vi;
        r.method_chain = vec![EstimationMethod::Vi];
        r.eta_names = vec!["ETA_CL".into()];
        r.subjects = ids.iter().map(|id| sdtab_subject_result(id, 1)).collect();
        r.vi = Some(ViResult {
            neg_two_elbo: -1.0,
            data_term: -2.0,
            kl_term: 0.5,
            n_iterations: 10,
            converged: true,
            family: "full_rank".into(),
            n_mc_samples: 8,
            kl: "analytic".into(),
            n_kl_fallback_subjects: 0,
            elbo_trace: vec![1.0],
            objective_trace: vec![1.0],
            eta_means: ids.iter().map(|_| vec![0.0]).collect(),
            eta_covs: ids.iter().map(|_| vec![vec![0.01]]).collect(),
            kappa_means: ids.iter().map(|_| Vec::new()).collect(),
            n_fd_subjects: 0,
            elbo_tightness_ratio: 1.0,
            superseded_by: None,
        });

        let dir = std::env::temp_dir().join(format!("ferx_vi_ids_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml writes");
        let out = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_dir_all(&dir).ok();

        for id in ["001", "a: b", "#x", "true"] {
            assert!(
                out.contains(&format!("- id: \"{id}\"")),
                "id {id:?} must be emitted as a quoted YAML string; got:\n{out}"
            );
        }
        assert!(
            out.contains("- id: \"say \\\"hi\\\"\""),
            "an embedded quote must be escaped, not left to break the document; got:\n{out}"
        );

        // Every subject is still present and on its own row: one ID swallowing the next
        // is the failure mode an unquoted `a: b` would produce.
        assert_eq!(
            out.matches("- id: ").count(),
            ids.len(),
            "expected one row per subject; got:\n{out}"
        );
    }

    /// A non-VI fit emits no `eta_posterior` block at all.
    #[test]
    fn non_vi_fits_emit_no_eta_posterior() {
        let r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        let dir = std::env::temp_dir().join(format!("ferx_novi_yaml_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml writes");
        let out = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert!(
            !out.contains("eta_posterior"),
            "only a VI fit has a variational posterior to report; got:\n{out}"
        );
    }

    /// A minimal VI `FitResult` with `objective_trace` under the caller's control, for
    /// the empty-sentinel emission tests below.
    fn vi_result_with_objective_trace(objective_trace: Vec<f64>) -> FitResult {
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r.method = EstimationMethod::Vi;
        r.method_chain = vec![EstimationMethod::Vi];
        r.eta_names = vec!["ETA_CL".into()];
        r.subjects = vec![sdtab_subject_result("subj-A", 1)];
        r.vi = Some(ViResult {
            neg_two_elbo: -1.0,
            data_term: -2.0,
            kl_term: 0.5,
            n_iterations: 2,
            converged: true,
            family: "full_rank".into(),
            n_mc_samples: 8,
            kl: "analytic".into(),
            n_kl_fallback_subjects: 0,
            elbo_trace: vec![2.0, 1.0],
            objective_trace,
            eta_means: vec![vec![0.0]],
            eta_covs: vec![vec![vec![0.01]]],
            kappa_means: vec![Vec::new()],
            n_fd_subjects: 0,
            elbo_tightness_ratio: 1.0,
            superseded_by: None,
        });
        r
    }

    fn write_to_string(r: &FitResult) -> String {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(r, path.to_str().unwrap()).expect("yaml writes");
        std::fs::read_to_string(&path).expect("yaml read")
    }

    /// The empty `objective_trace` is the "identical to `elbo_trace`" sentinel — an
    /// unregularized fit, or a result written before the field existed (#1305). It must
    /// never be emitted as a bare `objective_trace:` header, which YAML reads back as a
    /// null scalar rather than an empty sequence (the same trap #1111 hit with an empty
    /// `thetas:` list). A populated trace, by contrast, must be emitted so a consumer can
    /// read the penalized objective convergence was judged on.
    #[test]
    fn empty_objective_trace_is_omitted_and_a_populated_one_is_emitted() {
        // Empty sentinel → no block at all, but the clean bound it points at is present.
        let yaml = write_to_string(&vi_result_with_objective_trace(Vec::new()));
        assert!(
            !yaml.contains("objective_trace"),
            "an empty objective_trace must not emit a header (a YAML null block); got:\n{yaml}"
        );
        assert!(
            yaml.contains("  elbo_trace:"),
            "the clean bound the sentinel falls back to must still be emitted; got:\n{yaml}"
        );

        // Non-empty (regularization active) → emitted as a real sequence.
        let yaml = write_to_string(&vi_result_with_objective_trace(vec![3.0, 2.0]));
        assert!(
            yaml.contains("  objective_trace:\n    - 3.000000\n    - 2.000000"),
            "a populated objective_trace must be emitted as a sequence; got:\n{yaml}"
        );
    }

    /// A `ViResult` serialized before #1305 has no `objective_trace` key. `#[serde(default)]`
    /// must deserialize it to the empty sentinel (never fail), so a consumer falls back to
    /// `elbo_trace` — the invariant the field's docs promise. Pinned by serializing a current
    /// result, deleting the key, and round-tripping.
    #[test]
    fn legacy_vi_result_without_objective_trace_deserializes_to_empty_sentinel() {
        let FitResult { vi, .. } = vi_result_with_objective_trace(vec![3.0, 2.0]);
        let vi = vi.expect("vi result present");

        let mut json = serde_json::to_value(&vi).expect("serialize");
        json.as_object_mut()
            .expect("ViResult serializes to a JSON object")
            .remove("objective_trace")
            .expect("the current struct still carries the field before we drop it");
        assert!(
            json.get("objective_trace").is_none(),
            "the key must be gone, to model a pre-#1305 document"
        );

        let back: ViResult = serde_json::from_value(json).expect("legacy result must deserialize");
        assert!(
            back.objective_trace.is_empty(),
            "a missing objective_trace must default to the empty sentinel, not fail; got {} entries",
            back.objective_trace.len()
        );
        assert_eq!(
            back.elbo_trace, vi.elbo_trace,
            "the rest of the result must survive the legacy round-trip"
        );
    }

    fn comprehensive_result() -> FitResult {
        let mut r = make_sigma_only_result(ErrorModel::Combined, vec![0.1, 0.5]);
        // theta: one free (with SE), one fixed.
        r.theta = vec![2.0, 0.0];
        r.theta_names = vec!["CL".into(), "BASE".into()];
        r.theta_fixed = vec![false, true];
        r.se_theta = Some(vec![0.2, 0.0]);
        // omega: 2×2 block with an off-diagonal; second eta fixed; param_corr
        // left None so the correlation fallback path is taken.
        r.omega = DMatrix::from_row_slice(2, 2, &[0.09, 0.02, 0.02, 0.04]);
        r.eta_names = vec!["ETA_CL".into(), "ETA_V".into()];
        r.omega_fixed = vec![false, true];
        r.se_omega = Some(vec![0.01, 0.0]);
        r.omega_param_corr = None;
        // sigma: combined → [Proportional, Additive]; one fixed.
        r.sigma_fixed = vec![false, true];
        r.se_sigma = Some(vec![0.01, 0.02]);
        // omega_iov: 2×2 block kappa with an off-diagonal; second kappa fixed.
        r.omega_iov = Some(DMatrix::from_row_slice(2, 2, &[0.05, 0.01, 0.01, 0.03]));
        r.kappa_names = vec!["KAPPA_CL".into(), "KAPPA_V".into()];
        r.kappa_fixed = vec![false, true];
        r.se_kappa = Some(vec![0.005, 0.0]);
        r.omega_iov_param_corr = None;
        // importance sampling, with a low-ESS subject.
        r.importance_sampling = Some(ImportanceSamplingResult {
            minus2_log_likelihood: -1234.5,
            mc_standard_error: 1.2,
            low_ess_subjects: vec![("S3".into(), 0.05)],
            n_samples: 500,
            proposal_df: 5.0,
            ess_min: 0.05,
            ess_median: 0.6,
            adapt_passes: 5,
            kappa_treatment: KappaTreatment::FixedAtMode,
        });
        // SIR CIs for theta/omega/sigma.
        r.sir_ess = Some(123.4);
        r.sir_ci_theta = Some(vec![(1.8, 2.2), (-0.1, 0.1)]);
        r.sir_ci_omega = Some(vec![(0.07, 0.11), (0.03, 0.05)]);
        r.sir_ci_sigma = Some(vec![(0.08, 0.12), (0.4, 0.6)]);
        r.sir_ci_kappa = Some(vec![(0.04, 0.07), (0.02, 0.04)]);
        // Shrinkage (a NaN entry exercises the is_finite guard).
        r.shrinkage_eta = vec![0.12, f64::NAN];
        r.shrinkage_eps = 0.05;
        r.shrinkage_kappa = vec![0.20, f64::NAN];
        r.shrinkage_kappa_by_occ = vec![vec![0.10, f64::NAN]];
        r.covariance_status = CovarianceStatus::Computed;
        // 2 theta + 3 omega (full 2×2) + 2 sigma + 3 kappa (full 2×2) = 10
        r.covariance_matrix = Some(DMatrix::identity(10, 10));
        r.warnings = vec!["example warning".into()];
        r.bayes = Some(crate::types::BayesResult {
            summaries: vec![crate::types::PosteriorSummary {
                name: "CL".into(),
                mean: 2.0,
                sd: 0.2,
                q025: 1.6,
                median: 2.0,
                q975: 2.4,
                rhat: 1.01,
                ess_bulk: 1500.0,
                ess_tail: 1400.0,
                mcse: 0.005,
            }],
            n_chains: 4,
            n_warmup: 1000,
            n_draws_per_chain: 1000,
            n_divergent: 0,
            max_rhat: 1.01,
            draws: None,
        });
        r
    }

    /// #3006: a fit with a θ level block and the covariance step on wrote
    /// `parameters: [INT, TEFF[TIME=0.5], …]`, whose `[` opens a nested flow sequence,
    /// so no YAML parser could read the file. Parse the whole document back and check
    /// every place a level name lands — the flow lists and the block keys — reads as
    /// the name itself.
    #[test]
    fn write_estimates_yaml_with_level_names_parses_back() {
        let mut r = comprehensive_result();
        let names = ["TEFF[TIME=0.5]", "TEFF[TIME=1]"];
        r.theta_names = names.iter().map(|s| s.to_string()).collect();
        r.theta_fixed = vec![false, false];
        r.profiled_blocks = vec!["TEFF".into()];
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("yaml read");
        let parsed = serde_saphyr::from_str::<serde_json::Value>(&yaml);
        assert!(parsed.is_ok(), "fit.yaml must parse: {parsed:?}\n{yaml}");
        let doc = parsed.unwrap();

        let params = doc["covariance_matrix"]["parameters"].as_array();
        assert!(params.is_some(), "parameters is a sequence:\n{yaml}");
        let params = params.unwrap();
        assert_eq!(params.len(), 10, "{params:?}");
        assert_eq!(params[0], names[0], "{params:?}");
        assert_eq!(params[1], names[1], "{params:?}");
        assert_eq!(params[2], "log_chol_ETA_CL", "{params:?}");
        for name in names {
            let row = &doc["covariance_matrix"]["rows"][name];
            assert_eq!(row.as_array().map(Vec::len), Some(10), "rows.{name}: {row}");
            assert!(doc["theta"][name].is_object(), "theta.{name}");
            assert!(doc["sir"]["ci_theta"][name].is_object(), "sir.ci_theta.{name}");
        }
        assert_eq!(doc["profiled_blocks"], serde_json::json!(["TEFF"]));
        // Only the flow list needed quotes: block keys keep their bare spelling.
        assert!(yaml.contains("\n    TEFF[TIME=0.5]: ["), "{yaml}");
        assert!(
            yaml.contains("  parameters: [\"TEFF[TIME=0.5]\", \"TEFF[TIME=1]\", log_chol_ETA_CL,"),
            "{yaml}"
        );
    }

    /// The `sir:` section of a fit YAML, through the line before the next
    /// top-level key.
    fn yaml_sir_section(r: &FitResult) -> String {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(r, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("yaml read");
        let mut lines = yaml.lines().skip_while(|l| *l != "sir:");
        assert_eq!(lines.next(), Some("sir:"), "a sir: section");
        lines.take_while(|l| l.starts_with(' ')).map(|l| format!("{l}\n")).collect()
    }

    /// #1705: the fit YAML's `sir:` section gains a `ci_kappa:` block keyed by
    /// `kappa_names`, in order, appended after `ci_sigma:` — and **only** that.
    /// The section without a kappa interval must be the section with it minus
    /// exactly that block, so a fit with no kappa writes the bytes it wrote
    /// before #1705. Mutations: drop the block or swap the name lookup → the
    /// expected block is missing; print the header for `None` → the
    /// no-kappa section gains a line.
    #[test]
    fn write_estimates_yaml_sir_ci_kappa_is_one_appended_block() {
        let with = comprehensive_result();
        let mut without = with.clone();
        without.sir_ci_kappa = None;
        let kappa_block = "  ci_kappa:\n    KAPPA_CL:\n      lower: 0.040000\n      upper: 0.070000\n    KAPPA_V:\n      lower: 0.020000\n      upper: 0.040000\n";
        let a = yaml_sir_section(&with);
        let b = yaml_sir_section(&without);
        assert!(!b.contains("ci_kappa"), "no κ interval, no key:\n{b}");
        assert!(b.contains("  ci_sigma:"), "{b}");
        assert_eq!(a, format!("{b}{kappa_block}"), "with:\n{a}\nwithout:\n{b}");
    }

    #[test]
    fn write_estimates_yaml_emits_all_sections() {
        let r = comprehensive_result();
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("yaml read");

        // Theta: free with SE, and fixed entry.
        assert!(yaml.contains("  CL:") && yaml.contains("    se: 0.200000"));
        assert!(yaml.contains("  BASE:") && yaml.contains("    fixed: true"));
        // Omega diagonal + off-diagonal covariance block.
        assert!(yaml.contains("\nomega:"));
        assert!(yaml.contains("  ETA_V__ETA_CL:"));
        assert!(yaml.contains("    covariance: 0.020000"));
        // Sigma: combined → proportional emits cv_pct, additive does not.
        assert!(yaml.contains("error model: combined"));
        assert!(yaml.contains("    type: proportional") && yaml.contains("    type: additive"));
        // IOV block + kappa off-diagonal.
        assert!(yaml.contains("\nomega_iov:"));
        assert!(yaml.contains("  KAPPA_V__KAPPA_CL:"));
        // Importance sampling block.
        assert!(yaml.contains("\nimportance_sampling:"));
        assert!(yaml.contains("  kappa_treatment: fixed_at_mode"));
        assert!(yaml.contains("  low_ess_subjects:") && yaml.contains("- id: \"S3\""));
        assert!(yaml.contains("  adapt_passes: 5\n"));
        // Bayesian posterior block.
        assert!(yaml.contains("\nbayes:"));
        assert!(yaml.contains("  max_rhat: 1.0100"));
        assert!(yaml.contains("  parameters:") && yaml.contains("    - name: \"CL\""));
        // SIR section with all three CI blocks.
        assert!(yaml.contains("\nsir:"));
        assert!(
            yaml.contains("  ci_theta:")
                && yaml.contains("  ci_omega:")
                && yaml.contains("  ci_sigma:")
        );
        // Covariance matrix block.
        assert!(yaml.contains("\ncovariance_matrix:"), "covariance_matrix block missing");
        assert!(
            yaml.contains("  parameters: [CL, BASE, log_chol_ETA_CL, chol_ETA_V_ETA_CL, log_chol_ETA_V, EPS_1, EPS_2, log_chol_KAPPA_CL, chol_KAPPA_V_KAPPA_CL, log_chol_KAPPA_V]"),
            "covariance_matrix parameter list wrong:\n{yaml}"
        );
        // Warnings.
        assert!(yaml.contains("\nwarnings:") && yaml.contains("- \"example warning\""));
        // #704: estimation timing/threads + environment snapshot.
        // #713: per-method convergence time + covariance step broken out.
        assert!(yaml.contains("\nestimation:"));
        assert!(yaml.contains("  foce_wall_time_secs:"));
        assert!(yaml.contains("  covariance_wall_time_secs:"));
        assert!(yaml.contains("  wall_time_secs:"));
        assert!(yaml.contains("  n_threads_used:"));
        assert!(yaml.contains("\nenvironment:"));
        assert!(yaml.contains(&format!("  os: {}", r.environment.os)));
        assert!(yaml.contains(&format!("  arch: {}", r.environment.arch)));
        assert!(yaml.contains(&format!("  in_docker: {}", r.environment.in_docker)));
        assert!(yaml.contains(&format!("  username: {}", yaml_quote(&r.environment.username))));
        assert!(yaml.contains(&format!("  ferx_version: {}", r.ferx_version)));
    }

    /// The `[covariate_model]` echo has to be readable as YAML *and* agree
    /// with the `Vec` fields on `FitResult` (#1111 review).
    ///
    /// A relation with no θ — `none`, `expr` — emitted a bare `thetas:`, which
    /// YAML reads as `null` rather than as an empty sequence, so a consumer
    /// deserializing into `Vec<CovariateThetaEstimate>` failed on exactly the
    /// relations the block generates nothing for. The categorical level and
    /// the `expr` body are the other two pieces a caller cannot otherwise
    /// recover without re-parsing the model file.
    #[test]
    fn write_yaml_covariate_model_keeps_levels_expression_and_empty_theta_list() {
        let mut r = comprehensive_result();
        r.covariate_relations = vec![
            CovariateRelationEstimate {
                parameter: "CL".to_string(),
                covariate: "SEX".to_string(),
                form: "categorical".to_string(),
                center_source: Some("mode".to_string()),
                center: Some(0.0),
                expression: None,
                thetas: vec![CovariateThetaEstimate {
                    name: "THETA_CL_SEX_1".to_string(),
                    estimate: 0.25,
                    se: Some(0.05),
                    fixed: false,
                    level: Some(1.0),
                }],
            },
            CovariateRelationEstimate {
                parameter: "V".to_string(),
                covariate: "WT".to_string(),
                form: "expr".to_string(),
                center_source: None,
                center: None,
                expression: Some("1 + 0.1 * WT".to_string()),
                thetas: Vec::new(),
            },
        ];
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("yaml read");

        assert!(yaml.contains("\ncovariate_model:"), "{yaml}");
        // The categorical θ names its level…
        assert!(yaml.contains("        level: 1"), "{yaml}");
        // …the `expr` relation carries the expression that actually ran…
        assert!(yaml.contains("    expression: \"1 + 0.1 * WT\""), "{yaml}");
        // …and its empty θ list is an empty *sequence*, not `null`.
        assert!(yaml.contains("    thetas: []"), "{yaml}");
        // (A relation that does generate θ still opens a block sequence.)
        assert!(yaml.contains("    thetas:\n      - name:"), "{yaml}");
    }

    #[test]
    fn write_yaml_emits_reconstructible_block_sigma() {
        // Index order mirrors what `build_residual_correlations` actually
        // emits: `sigma_i` is the block's *row* name and `sigma_j` its
        // *column* name, so `block_sigma (PROP_ERR, ADD_ERR)` yields (1, 0)
        // and the key `ADD_ERR__PROP_ERR`. Pinning (0, 1) would assert an
        // ordering the parser can never produce, hiding an i/j swap.
        let mut r = make_sigma_only_result(ErrorModel::Combined, vec![0.2, 1.0]);
        r.sigma_names = vec!["PROP_ERR".into(), "ADD_ERR".into()];
        r.sigma_fixed = vec![false, false];
        r.residual_correlations =
            vec![crate::types::ResidualCorrelation { sigma_i: 1, sigma_j: 0, rho: 0.5 }];
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("yaml read");

        assert!(yaml.contains("\nblock_sigma:"), "{yaml}");
        assert!(yaml.contains("  ADD_ERR__PROP_ERR:"), "{yaml}");
        assert!(yaml.contains("    covariance: 0.100000"), "{yaml}");
        assert!(yaml.contains("    correlation: 0.500000"), "{yaml}");
        // A `FitResult` with no `residual_correlation_fixed` is one written
        // before #847, when every `block_sigma` off-diagonal was fixed by
        // construction — so it must still read as fixed, with no SE.
        assert!(yaml.contains("    correlation_fixed: true"), "{yaml}");
        assert!(yaml.contains("    covariance_fixed: false"), "{yaml}");
        assert!(yaml.contains("    correlation_se: ~"), "{yaml}");
    }

    /// #847: a bare `block_sigma` estimates its off-diagonal, so the YAML must
    /// report it as free and carry its natural-scale SE.
    #[test]
    fn write_yaml_reports_estimated_block_sigma_correlation() {
        let mut r = make_sigma_only_result(ErrorModel::Combined, vec![0.2, 1.0]);
        r.sigma_names = vec!["PROP_ERR".into(), "ADD_ERR".into()];
        r.sigma_fixed = vec![false, false];
        r.residual_correlations =
            vec![crate::types::ResidualCorrelation { sigma_i: 1, sigma_j: 0, rho: 0.5 }];
        r.residual_correlation_fixed = vec![false];
        r.se_residual_correlations = Some(vec![0.031_25]);
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("yaml read");

        assert!(yaml.contains("    correlation_fixed: false"), "{yaml}");
        assert!(yaml.contains("    correlation_se: 0.031250"), "{yaml}");
        // A free rho keeps the covariance free even when both SDs are pinned.
        assert!(yaml.contains("    covariance_fixed: false"), "{yaml}");
    }

    /// A free rho makes the covariance free even with both sigma SDs `FIX`ed —
    /// the covariance is `rho·sigma_i·sigma_j`, so all three factors must be
    /// pinned before it is (#847).
    #[test]
    fn write_yaml_block_sigma_covariance_free_when_only_sigmas_fixed() {
        let mut r = make_sigma_only_result(ErrorModel::Combined, vec![0.2, 1.0]);
        r.sigma_names = vec!["PROP_ERR".into(), "ADD_ERR".into()];
        r.sigma_fixed = vec![true, true];
        r.residual_correlations =
            vec![crate::types::ResidualCorrelation { sigma_i: 1, sigma_j: 0, rho: 0.5 }];
        r.residual_correlation_fixed = vec![false];
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("yaml read");

        assert!(yaml.contains("    correlation_fixed: false"), "{yaml}");
        assert!(yaml.contains("    covariance_fixed: false"), "{yaml}");
    }

    #[test]
    fn write_yaml_block_sigma_marks_covariance_fixed_when_sigmas_are_fixed() {
        // `block_sigma (...) = [...] FIX` marks every sigma in the block fixed,
        // so the covariance those SDs scale is fixed as well.
        let mut r = make_sigma_only_result(ErrorModel::Combined, vec![0.2, 1.0]);
        r.sigma_names = vec!["PROP_ERR".into(), "ADD_ERR".into()];
        r.sigma_fixed = vec![true, true];
        r.residual_correlations =
            vec![crate::types::ResidualCorrelation { sigma_i: 1, sigma_j: 0, rho: 0.5 }];
        r.residual_correlation_fixed = vec![true];
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("yaml read");

        assert!(yaml.contains("    covariance_fixed: true"), "{yaml}");
        assert!(yaml.contains("    correlation_fixed: true"), "{yaml}");
        // A pinned correlation reports no SE, like every other FIXed coordinate.
        assert!(yaml.contains("    correlation_se: ~"), "{yaml}");
    }

    #[test]
    fn write_yaml_splits_timing_per_method_chain_stage() {
        // #713: a chained fit (e.g. `[focei, imp]`) should report each stage's
        // convergence time under its own key, plus the covariance step
        // separately, instead of one opaque `wall_time_secs` total.
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r.method_chain = vec![EstimationMethod::FoceI, EstimationMethod::Imp];
        r.method_wall_times_secs = vec![32.5, 15.3];
        r.covariance_wall_time_secs = 8.3;
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("yaml read");
        assert!(yaml.contains("  focei_wall_time_secs: 32.500000"), "{yaml}");
        assert!(yaml.contains("  imp_wall_time_secs: 15.300000"), "{yaml}");
        assert!(yaml.contains("  covariance_wall_time_secs: 8.300000"), "{yaml}");
    }

    #[test]
    fn write_yaml_timing_survives_short_method_wall_times_secs() {
        // #713 review: a `.fitrx` bundle saved before this field existed
        // deserializes `method_wall_times_secs` to an empty Vec (`#[serde(default)]`)
        // while `method_chain` is unaffected. Indexing with `.get(i)` must still
        // emit every `{method}_wall_time_secs` key (at 0.0) rather than silently
        // truncating via `.zip()`.
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r.method_chain = vec![EstimationMethod::FoceI, EstimationMethod::Imp];
        r.method_wall_times_secs = vec![];
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("yaml read");
        assert!(yaml.contains("  focei_wall_time_secs: 0.000000"), "{yaml}");
        assert!(yaml.contains("  imp_wall_time_secs: 0.000000"), "{yaml}");
    }

    #[test]
    fn write_yaml_escapes_username_with_yaml_significant_characters() {
        // #704 review: an OS username is free-form text (e.g. a Windows domain
        // account) and may contain a colon or quote, which would otherwise
        // corrupt the YAML document.
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r.environment.username = "DOMAIN\\svc: build \"prod\"".to_string();
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("yaml read");
        assert!(
            yaml.contains("  username: \"DOMAIN\\\\svc: build \\\"prod\\\"\""),
            "username not properly quoted/escaped:\n{yaml}"
        );
    }

    #[test]
    fn yaml_quote_escapes_newline_and_carriage_return() {
        // Copilot review on #706: a raw embedded newline would otherwise get
        // silently folded away by YAML's line-folding rules (or break the
        // single-line assumption the rest of this writer relies on).
        assert_eq!(yaml_quote("a\nb"), "\"a\\nb\"");
        assert_eq!(yaml_quote("a\r\nb"), "\"a\\r\\nb\"");
        // `#`/`:` need no extra handling once the value is quoted.
        assert_eq!(yaml_quote("a#b: c"), "\"a#b: c\"");
    }

    #[test]
    fn write_yaml_emits_npde_seed_only_when_present() {
        // When NPDE ran, the resolved seed is recorded; otherwise the line is absent.
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r.npde_seed = Some(20240601);
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        assert!(
            std::fs::read_to_string(&path).unwrap().contains("  npde_seed: 20240601"),
            "npde_seed should be emitted when set"
        );

        r.npde_seed = None;
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        assert!(
            !std::fs::read_to_string(&path).unwrap().contains("npde_seed"),
            "npde_seed line should be absent when NPDE did not run"
        );
    }

    /// #3388: the match method is recorded beside the seed, only when the reference was
    /// matched, each method under its own spelling.
    #[test]
    fn write_yaml_emits_npde_match_only_when_matched() {
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        for m in crate::propensity_match::MatchMethod::ALL {
            r.npde_match = Some(m);
            write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
            let text = std::fs::read_to_string(&path).unwrap();
            assert!(text.contains(&format!("  npde_match: {}\n", m.label())), "{m:?}");
        }
        r.npde_match = None;
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        assert!(!std::fs::read_to_string(&path).unwrap().contains("npde_match"));
    }

    /// A weighted kappa (#1031) prints the weight and, when the dataset gave
    /// one, the effective SD at the median arm — the number that makes a raw
    /// γ readable. Both arms (typical known / unknown) are exercised.
    #[test]
    fn print_results_reports_a_weighted_kappa() {
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r.omega_iov = Some(DMatrix::from_element(1, 1, 4.0));
        r.kappa_names = vec!["KAPPA_EMAX".to_string()];
        r.kappa_fixed = vec![false];
        r.kappa_init_as_sd = vec![true];
        r.kappa_weights = vec![Some("NARM".to_string())];
        r.kappa_weight_typical = vec![Some(400.0)];
        print_results(&r);
        // No typical arm size (an empty or all-non-finite weight column):
        // the weight still prints, without the derived SD.
        r.kappa_weight_typical = vec![None];
        print_results(&r);
    }

    /// The three renderers of the per-parameter prior report (#254) — the file
    /// summary, the YAML, and the stderr printer — must all emit it, and all
    /// three must stay silent on an unpriored fit.
    ///
    /// The report is the only place a MAP fit says how far the data pulled each
    /// estimate from its prior, so a renderer that silently drops it leaves a
    /// penalized fit indistinguishable from an unpenalized one in the output the
    /// user actually reads. Every assertion below is paired with its negative on
    /// the *same* `FitResult` with `prior_summary` cleared, so none of them can
    /// pass on a renderer that prints the block unconditionally.
    #[test]
    fn the_prior_report_renders_in_the_summary_the_yaml_and_the_printer() {
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r.ofv = 110.0;
        r.ofv_data = 100.0;
        r.ofv_prior = 10.0;
        r.prior_summary = vec![
            crate::types::PriorSummary {
                name: "TVCL".to_string(),
                prior_value: 0.15,
                estimate: 0.132,
                shift_in_prior_sds: -0.48,
                penalty: 0.2304,
                family: "lognormal".to_string(),
                prior_lower_95: 0.0919,
                prior_upper_95: 0.2449,
            },
            crate::types::PriorSummary {
                name: "HILL".to_string(),
                prior_value: 1.0,
                estimate: 1.4,
                shift_in_prior_sds: 0.8,
                penalty: 0.64,
                family: "normal".to_string(),
                prior_lower_95: 0.02,
                prior_upper_95: 1.98,
            },
        ];

        // --- The file summary -------------------------------------------------
        let summary = format_summary(&r);
        assert!(summary.contains("Parameter Priors"), "{summary}");
        // Both rows, and the OFV split labelled under the penalized total.
        assert!(summary.contains("TVCL"), "{summary}");
        assert!(summary.contains("HILL"), "{summary}");
        assert!(summary.contains("lognormal"), "{summary}");
        assert!(summary.contains("normal"), "{summary}");
        assert!(summary.contains("data:  100.0000"), "{summary}");
        assert!(summary.contains("prior: 10.0000"), "{summary}");
        // The shift is the column the report exists for, so it must be the
        // standardized one and not a raw difference (−0.48, not −0.018).
        assert!(summary.contains("-0.48"), "{summary}");

        // --- The YAML ---------------------------------------------------------
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("read yaml");
        assert!(yaml.contains("\nparameter_priors:"), "{yaml}");
        assert!(yaml.contains("  - name: TVCL"), "{yaml}");
        assert!(yaml.contains("    shift_in_prior_sds: -0.480000"), "{yaml}");
        assert!(yaml.contains("    penalty: 0.230400"), "{yaml}");
        assert!(yaml.contains("    family: lognormal"), "{yaml}");
        assert!(yaml.contains("    prior_95: [0.091900, 0.244900]"), "{yaml}");
        assert!(yaml.contains("  ofv_data: 100.000000"), "{yaml}");
        assert!(yaml.contains("  ofv_prior: 10.000000"), "{yaml}");

        // --- The stderr printer ----------------------------------------------
        // No capture here; this is the smoke half — the formatting it shares
        // with the summary is asserted above, through the one `write_prior_summary`.
        print_results(&r);

        // --- The negative, on the same result --------------------------------
        // Without this every assertion above is satisfied by a renderer that
        // emits the block unconditionally, which would put an empty prior table
        // into every unpriored fit's output.
        r.prior_summary.clear();
        r.ofv_prior = 0.0;
        r.ofv_data = r.ofv;
        let plain = format_summary(&r);
        assert!(!plain.contains("Parameter Priors"), "{plain}");
        assert!(!plain.contains("prior:"), "{plain}");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        let plain_yaml = std::fs::read_to_string(&path).expect("read yaml");
        assert!(!plain_yaml.contains("parameter_priors:"), "{plain_yaml}");
        assert!(!plain_yaml.contains("ofv_prior:"), "{plain_yaml}");
        assert!(!plain_yaml.contains("ofv_data:"), "{plain_yaml}");
        print_results(&r);
    }

    /// A fit shaped like `chain`, whose `method` is the last estimating stage.
    fn imp_objective_result(
        method: EstimationMethod, chain: &[EstimationMethod], marginal: Option<KappaTreatment>,
    ) -> FitResult {
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r.method = method;
        r.method_chain = chain.to_vec();
        r.ofv = 4326.6;
        r.importance_sampling = marginal.map(|kappa_treatment| ImportanceSamplingResult {
            minus2_log_likelihood: 4299.6,
            mc_standard_error: 0.75,
            low_ess_subjects: Vec::new(),
            n_samples: 1000,
            proposal_df: 5.0,
            ess_min: 0.5,
            ess_median: 0.8,
            kappa_treatment,
            adapt_passes: 0,
        });
        r
    }

    fn objective_yaml(r: &FitResult) -> String {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(r, path.to_str().unwrap()).expect("yaml write");
        std::fs::read_to_string(&path).expect("yaml read")
    }

    const LAPLACE_NOTE: &str = "come from a final Laplace pass";
    const COMPARE_NOTE: &str = "Compare NONMEM METHOD=IMP objectives";
    const NO_MARGINAL_NOTE: &str = "carries no IS marginal";

    #[test]
    fn imp_and_impmap_fits_name_ofv_as_laplace_next_to_the_marginal() {
        use EstimationMethod::{FoceI, Imp, Impmap};
        for (method, chain) in [
            (Imp, vec![Imp]),
            (Impmap, vec![Impmap]),
            (Imp, vec![FoceI, Imp]),
            // A trailing `imp_eval_only` stage leaves `ofv` with the estimator.
            (Impmap, vec![Impmap, Imp]),
        ] {
            let r = imp_objective_result(method, &chain, Some(KappaTreatment::Marginalized));
            let summary = format_summary(&r);
            assert!(summary.contains("  OFV (Laplace):  4326.6000"), "{summary}");
            assert!(
                summary.contains("  IS marginal -2LL:  4299.6000  (MC SE = 0.7500, K = 1000)"),
                "{summary}"
            );
            assert!(summary.contains(LAPLACE_NOTE), "{summary}");
            assert!(summary.contains(COMPARE_NOTE), "{summary}");
            assert!(!summary.contains(NO_MARGINAL_NOTE), "{summary}");

            let yaml = objective_yaml(&r);
            assert!(yaml.contains("  ofv: 4326.600000\n"), "{yaml}");
            assert!(yaml.contains("  ofv_type: laplace\n"), "{yaml}");
            assert!(yaml.contains("  marginal_minus2_log_likelihood: 4299.600000\n"), "{yaml}");
            assert!(yaml.contains("  marginal_mc_standard_error: 0.750000\n"), "{yaml}");
            assert!(yaml.contains(&format!("  # OFV, AIC and BIC {LAPLACE_NOTE}")));
            assert!(yaml.contains(&format!("  # {COMPARE_NOTE}")), "{yaml}");
        }
    }

    /// A skipped marginal eval (or a restored `.fitrx`) leaves `ofv` just as Laplace,
    /// and there is then nothing to point the reader at.
    #[test]
    fn imp_fit_without_a_marginal_says_so_and_points_nowhere() {
        use EstimationMethod::Imp;
        let r = imp_objective_result(Imp, &[Imp], None);
        let summary = format_summary(&r);
        assert!(summary.contains("OFV (Laplace):"), "{summary}");
        assert!(summary.contains(LAPLACE_NOTE), "{summary}");
        assert!(summary.contains(NO_MARGINAL_NOTE), "{summary}");
        assert!(!summary.contains(COMPARE_NOTE), "{summary}");
        assert!(!summary.contains("IS marginal -2LL"), "{summary}");

        let yaml = objective_yaml(&r);
        assert!(yaml.contains("  ofv_type: laplace\n"), "{yaml}");
        assert!(!yaml.contains("marginal_minus2_log_likelihood"), "{yaml}");
    }

    /// `method` reports the last estimator, so `[imp, laplace]` + `agq_eval_only` still
    /// says IMP while `ofv` is the quadrature marginal: calling that Laplace would be false.
    #[test]
    fn imp_fit_finished_by_a_later_objective_stage_is_not_called_laplace() {
        use EstimationMethod::{Imp, Impmap, Laplace};
        for (method, chain) in [
            (Imp, vec![Imp, Laplace]),
            // The trailing `imp_eval_only` must not hide the AGQ stage before it.
            (Impmap, vec![Impmap, Laplace, Imp]),
        ] {
            let r = imp_objective_result(method, &chain, None);
            let summary = format_summary(&r);
            assert!(summary.contains("  OFV:  4326.6000"), "{summary}");
            assert!(!summary.contains("Laplace pass"), "{summary}");
            assert!(!summary.contains(NO_MARGINAL_NOTE), "{summary}");
            assert!(!objective_yaml(&r).contains("ofv_type"));
        }
    }

    /// `[focei, imp]` + `imp_eval_only` keeps FOCEI's objective, so `ofv` gets no
    /// Laplace label, but its marginal is still the NONMEM-comparable number.
    #[test]
    fn evaluation_only_marginal_sits_next_to_the_estimators_ofv() {
        use EstimationMethod::{FoceI, Imp};
        let r = imp_objective_result(FoceI, &[FoceI, Imp], Some(KappaTreatment::NotApplicable));
        let summary = format_summary(&r);
        assert!(summary.contains("  OFV:  4326.6000"), "{summary}");
        assert!(summary.contains("IS marginal -2LL:  4299.6000"), "{summary}");
        assert!(summary.contains(COMPARE_NOTE), "{summary}");
        assert!(!summary.contains(LAPLACE_NOTE), "{summary}");

        let yaml = objective_yaml(&r);
        assert!(!yaml.contains("ofv_type"), "{yaml}");
        assert!(yaml.contains("  marginal_minus2_log_likelihood:"), "{yaml}");
    }

    /// κ held at its mode is a partial marginal, which NONMEM does not report either.
    #[test]
    fn partial_marginal_is_not_offered_as_the_nonmem_number() {
        use EstimationMethod::Imp;
        let r = imp_objective_result(Imp, &[Imp], Some(KappaTreatment::FixedAtMode));
        let summary = format_summary(&r);
        assert!(summary.contains("IS marginal -2LL:"), "{summary}");
        assert!(summary.contains(LAPLACE_NOTE), "{summary}");
        assert!(!summary.contains(COMPARE_NOTE), "{summary}");
        assert!(!summary.contains(NO_MARGINAL_NOTE), "{summary}");
    }

    #[test]
    fn a_fit_with_no_importance_sampling_keeps_its_objective_output() {
        use EstimationMethod::FoceI;
        let r = imp_objective_result(FoceI, &[FoceI], None);
        let summary = format_summary(&r);
        assert!(summary.contains("  OFV:  4326.6000\n  AIC:"), "{summary}");
        assert!(summary.contains("  BIC:  "), "{summary}");
        assert!(!summary.contains("marginal"), "{summary}");
        let yaml = objective_yaml(&r);
        assert!(yaml.contains("  ofv: 4326.600000\n  aic:"), "{yaml}");
    }

    /// #2973 review: the readout's YAML floats spell a non-finite value as YAML does (`.nan`,
    /// `.inf`, `-.inf`), never Rust's `NaN` / `inf`, which a YAML reader loads as a string.
    /// Mutation: write `ofv_foce_laplace` with `{:.6}` again.
    #[test]
    fn saem_objective_yaml_floats_are_yaml_scalars_when_not_finite() {
        assert_eq!(yaml_f64_6(1.5), "1.500000");
        assert_eq!(yaml_f64_6(f64::NAN), ".nan");
        assert_eq!(yaml_f64_6(f64::INFINITY), ".inf");
        assert_eq!(yaml_f64_6(f64::NEG_INFINITY), "-.inf");
        use EstimationMethod::Saem;
        let mut r = imp_objective_result(Saem, &[Saem], Some(KappaTreatment::NotApplicable));
        r.saem_objective = Some(SaemObjective {
            kind: SaemOfv::Imp,
            mc_standard_error: Some(f64::NAN),
            n_samples: Some(10),
            n_nodes: None,
            foce_ofv: f64::NAN,
        });
        let yaml = objective_yaml(&r);
        assert!(yaml.contains("  ofv_mc_standard_error: .nan\n"), "{yaml}");
        assert!(yaml.contains("  ofv_foce_laplace: .nan\n"), "{yaml}");
    }

    /// #2973: a SAEM fit under the default `saem_ofv = saem` has no information criterion.
    /// The YAML keeps the keys as `null`, the console says why and names the fix, and a
    /// likelihood readout (`imp`) or a non-SAEM fit prints its numbers as before.
    /// Mutations: print AIC/BIC from `ofv`; drop the fix from the n/a line; write `0` for the
    /// key; swap the Saem/Imp arms of `ic_unavailable_line`.
    #[test]
    fn saem_default_prints_no_aic_bic_and_names_the_fix() {
        use EstimationMethod::Saem;
        let mut r = imp_objective_result(Saem, &[Saem], Some(KappaTreatment::NotApplicable));
        r.saem_objective = Some(SaemObjective {
            kind: SaemOfv::Saem,
            mc_standard_error: None,
            n_samples: None,
            n_nodes: None,
            foce_ofv: 4326.6,
        });
        r.aic = None;
        r.bic = None;
        let summary = format_summary(&r);
        assert!(
            summary.contains(
                "AIC/BIC: n/a \u{2014} the SAEM objective is not a likelihood; set saem_ofv = imp \
                 (or agq/focei) for information criteria"
            ),
            "{summary}"
        );
        assert!(!summary.contains("AIC:  ") && !summary.contains("BIC:  "), "{summary}");
        let yaml = objective_yaml(&r);
        assert!(yaml.contains("  aic: null\n  bic: null\n"), "{yaml}");

        // A likelihood readout prints both numbers and no n/a line.
        r.saem_objective.as_mut().unwrap().kind = SaemOfv::Imp;
        r.aic = Some(4400.0);
        r.bic = Some(4410.0);
        let summary = format_summary(&r);
        assert!(summary.contains("AIC:  4400.0000") && summary.contains("BIC:  4410.0000"));
        assert!(!summary.contains("AIC/BIC: n/a"), "{summary}");
        let yaml = objective_yaml(&r);
        assert!(yaml.contains("  aic: 4400.000000\n  bic: 4410.000000\n"), "{yaml}");

        // A non-SAEM fit with no criterion (no likelihood at all) says so without the SAEM advice.
        r.saem_objective = None;
        r.aic = None;
        r.bic = None;
        let summary = format_summary(&r);
        assert!(summary.contains("AIC/BIC: n/a"), "{summary}");
        assert!(
            !summary.contains(
                "saem_ofv = imp \
             (or"
            ),
            "{summary}"
        );
    }

    /// #2973: a SAEM fit whose OFV is the importance-sampled (or quadrature) −2 log L says so
    /// in the report and the YAML, prints the FOCE/Laplace value as a separate diagnostic, and
    /// does not repeat the IS marginal on a second row. Each sentence has its own assertion,
    /// and the `saem_ofv = focei` fit (no `saem_objective`) carries none of it.
    #[test]
    fn saem_objective_is_labelled_with_the_foce_value_as_a_diagnostic() {
        use EstimationMethod::Saem;
        let mut r = imp_objective_result(Saem, &[Saem], Some(KappaTreatment::NotApplicable));
        r.ofv = 4299.6;
        r.saem_objective = Some(SaemObjective {
            kind: SaemOfv::Imp,
            mc_standard_error: Some(0.75),
            n_samples: Some(1000),
            n_nodes: None,
            foce_ofv: 4326.6,
        });
        let summary = format_summary(&r);
        assert!(
            summary.contains(
                "OFV (IS -2LL, NONMEM IMP EONLY=1; MC SE = 0.7500, K = 1000):  4299.6000"
            ),
            "{summary}"
        );
        assert!(summary.contains("FOCE/Laplace OFV (diagnostic):  4326.6000"), "{summary}");
        assert!(summary.contains("importance-sampled -2LL at the SAEM estimates"), "{summary}");
        assert!(
            !summary.contains("IS marginal -2LL"),
            "the marginal is the OFV row, not a second one: {summary}"
        );
        // Not the IMP-estimator wording: a SAEM fit is not an `ofv_is_imp_laplace` fit.
        assert!(!summary.contains(LAPLACE_NOTE) && !summary.contains(COMPARE_NOTE), "{summary}");
        let yaml = objective_yaml(&r);
        for line in [
            "  ofv: 4299.600000\n",
            "  ofv_type: importance_sampling\n",
            "  ofv_mc_standard_error: 0.750000\n",
            "  ofv_n_samples: 1000\n",
            "  ofv_foce_laplace: 4326.600000\n",
        ] {
            assert!(yaml.contains(line), "{line:?} missing from {yaml}");
        }
        assert!(!yaml.contains("ofv_n_nodes"), "{yaml}");

        // The quadrature spelling: a node count, no Monte-Carlo SE.
        r.saem_objective = Some(SaemObjective {
            kind: SaemOfv::Agq,
            mc_standard_error: None,
            n_samples: None,
            n_nodes: Some(11),
            foce_ofv: 4326.6,
        });
        r.importance_sampling = None;
        let summary = format_summary(&r);
        assert!(summary.contains("OFV (AGQ -2LL, 11 nodes):  4299.6000"), "{summary}");
        assert!(summary.contains("adaptive Gauss-Hermite quadrature"), "{summary}");
        let yaml = objective_yaml(&r);
        assert!(yaml.contains("  ofv_type: agq\n"), "{yaml}");
        assert!(yaml.contains("  ofv_n_nodes: 11\n"), "{yaml}");
        assert!(
            !yaml.contains("ofv_mc_standard_error") && !yaml.contains("ofv_n_samples"),
            "{yaml}"
        );

        // `saem_ofv = focei`: nothing of the above.
        r.saem_objective = None;
        let summary = format_summary(&r);
        assert!(!summary.contains("diagnostic") && !summary.contains("IS -2LL"), "{summary}");
        let yaml = objective_yaml(&r);
        assert!(!yaml.contains("ofv_type") && !yaml.contains("ofv_foce_laplace"), "{yaml}");
    }

    #[test]
    fn print_results_smoke_comprehensive() {
        // Exercises the maximal-section path of the stderr printer.
        print_results(&comprehensive_result());
    }

    #[test]
    fn write_yaml_and_print_handle_no_se_and_failed_covariance() {
        // No SEs on any non-fixed parameter (→ `se: ~` / N/A arms), a failed
        // covariance step (→ show_cv=false / "FAILED"), an IS block with the
        // Marginalized κ treatment and no low-ESS subjects, and no SIR /
        // shrinkage / warnings.
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r.theta = vec![2.0];
        r.theta_names = vec!["CL".into()];
        r.theta_fixed = vec![false];
        r.se_theta = None;
        r.omega = DMatrix::from_row_slice(1, 1, &[0.09]);
        r.eta_names = vec!["ETA_CL".into()];
        r.omega_fixed = vec![false];
        r.se_omega = None;
        r.sigma_fixed = vec![false];
        r.se_sigma = None;
        r.omega_iov = Some(DMatrix::from_row_slice(1, 1, &[0.04]));
        r.kappa_names = vec!["KAPPA_CL".into()];
        r.kappa_fixed = vec![false];
        r.se_kappa = None;
        r.importance_sampling = Some(ImportanceSamplingResult {
            minus2_log_likelihood: -10.0,
            mc_standard_error: 0.5,
            low_ess_subjects: Vec::new(),
            n_samples: 100,
            proposal_df: 4.0,
            ess_min: 0.9,
            ess_median: 0.95,
            adapt_passes: 0,
            kappa_treatment: KappaTreatment::Marginalized,
        });
        r.covariance_status = CovarianceStatus::Failed;

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("yaml read");
        assert!(yaml.contains("    se: ~"), "missing-SE entries render as `se: ~`");
        assert!(yaml.contains("  kappa_treatment: marginalized"));
        assert!(yaml.contains("  low_ess_subjects: []"));

        // print_results: failed-covariance branch (no CV%, "FAILED").
        print_results(&r);

        // Flip the IS κ treatment to NotApplicable to cover that match arm too.
        if let Some(is) = r.importance_sampling.as_mut() {
            is.kappa_treatment = KappaTreatment::NotApplicable;
        }
        print_results(&r);
    }

    #[test]
    fn write_yaml_emits_covariance_matrix_block() {
        // Diagonal omega (1 eta), 1 theta, 1 sigma → packed: [CL, log_chol_ETA_CL, EPS_1]
        let mut r = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r.theta = vec![2.0];
        r.theta_names = vec!["CL".into()];
        r.theta_fixed = vec![false];
        r.omega = DMatrix::from_row_slice(1, 1, &[0.09]);
        r.eta_names = vec!["ETA_CL".into()];
        r.omega_fixed = vec![false];
        // 3×3 identity covariance matrix
        r.covariance_matrix = Some(DMatrix::identity(3, 3));
        r.covariance_status = CovarianceStatus::Computed;

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("yaml read");

        assert!(yaml.contains("\ncovariance_matrix:"), "block header missing");
        assert!(
            yaml.contains("  parameters: [CL, log_chol_ETA_CL, EPS_1]"),
            "parameter list wrong:\n{yaml}"
        );
        assert!(yaml.contains("    CL: ["), "CL row missing");
        assert!(yaml.contains("    log_chol_ETA_CL: ["), "log_chol_ETA_CL row missing");
        assert!(yaml.contains("    EPS_1: ["), "EPS_1 row missing");
        // Identity matrix: diagonal 1 → "1.000000e+0", off-diagonal 0 → "0.000000e+0"
        assert!(yaml.contains("1.000000e+0"), "diagonal 1 missing or wrong exponent format");
        assert!(yaml.contains("0.000000e+0"), "off-diagonal 0 missing or wrong exponent format");

        // Full-block omega (2 etas): packed names include chol_ off-diagonal entry
        let mut r2 = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        r2.theta = vec![2.0];
        r2.theta_names = vec!["CL".into()];
        r2.theta_fixed = vec![false];
        r2.omega = DMatrix::from_row_slice(2, 2, &[0.09, 0.02, 0.02, 0.04]);
        r2.eta_names = vec!["ETA_CL".into(), "ETA_V".into()];
        r2.omega_fixed = vec![false, false];
        // 1 theta + 3 omega (full 2×2) + 1 sigma = 5
        r2.covariance_matrix = Some(DMatrix::identity(5, 5));
        r2.covariance_status = CovarianceStatus::Computed;

        let path2 = dir.path().join("fit2.yaml");
        write_estimates_yaml(&r2, path2.to_str().unwrap()).expect("yaml write");
        let yaml2 = std::fs::read_to_string(&path2).expect("yaml read");

        assert!(
            yaml2.contains(
                "  parameters: [CL, log_chol_ETA_CL, chol_ETA_V_ETA_CL, log_chol_ETA_V, EPS_1]"
            ),
            "full-block omega parameter list wrong:\n{yaml2}"
        );
        // No covariance_matrix block when covariance_matrix is None
        let r3 = make_sigma_only_result(ErrorModel::Proportional, vec![0.1]);
        let path3 = dir.path().join("fit3.yaml");
        write_estimates_yaml(&r3, path3.to_str().unwrap()).expect("yaml write");
        let yaml3 = std::fs::read_to_string(&path3).expect("yaml read");
        assert!(
            !yaml3.contains("covariance_matrix:"),
            "block should be absent when covariance_matrix is None"
        );
    }

    #[cfg(feature = "nn")]
    #[test]
    fn print_results_smoke_with_neural_network_block() {
        // Covers the `--- NEURAL NETWORKS ---` print branch.
        print_results(&make_nn_result());
    }

    // ── #1643: ETA / KAPPA rows describe the variance on the effect's scale ──

    /// T4: one assert per cell of the message's input space (type × weighted ×
    /// sign of the variance). Exact strings, so deleting either phrase — "at
    /// weight 1", "logit scale" — or swapping CV% for SD reddens a cell.
    #[test]
    fn variance_note_input_space() {
        use EtaParamType::*;
        let ln = 0.050133; // exact CV% 22.67 (√var·100 would be 22.39)
        let add = 156.036966; // sqrt = 12.491476 — the #1643 MBMA kappa
        let note = |t, v, w| variance_note(t, v, w);
        let s = |x: &str| Some(x.to_string());

        // Unknown type (old bundle / ETA without info) and log-normal: the CV%.
        assert_eq!(note(None, ln, false), s("CV% = 22.7"));
        assert_eq!(note(Some(LogNormal), ln, false), s("CV% = 22.7"));
        // Weighted log-normal kappa: the CV% of a weight-1 arm, labelled so
        // (#1666) — an unknown type prints the same CV% and gets the same label.
        assert_eq!(note(Some(LogNormal), ln, true), s("CV% = 22.7 at weight 1"));
        assert_eq!(note(None, ln, true), s("CV% = 22.7 at weight 1"));
        // #1858: the CV% is the exact `√(exp(var) − 1)·100`, not `√var·100`. At
        // var = 0.2 the two differ at print precision (47.1 against 44.7) on
        // every log-normal / unknown cell, weighted or not, so putting the
        // first-order form back reddens each.
        for t in [None, Some(LogNormal)] {
            assert_eq!(note(t, 0.2, false), s("CV% = 47.1"), "{t:?}");
            assert_eq!(note(t, 0.2, true), s("CV% = 47.1 at weight 1"), "{t:?}");
            // ... and on the weight line, which is fed the arm's variance.
            assert_eq!(
                spread_note(t, 0.2, " at NARM = 4.0000"),
                s("CV% = 47.1 at NARM = 4.0000"),
                "{t:?}"
            );
        }
        // Large variances, where the first-order form is furthest off: 2.37
        // (the warfarin_iov ETA_KA) is 311.4, not 154.0; a tiny one keeps its
        // digits (`exp_m1`, not `exp(var) − 1`).
        assert_eq!(note(Some(LogNormal), 2.37, false), s("CV% = 311.4"));
        // Measured: exp_m1 gives 1.0000000000000250e-4, `exp(v) − 1` gives
        // 1.0000444e-4 (4.4e-9 off); the bound sits between them.
        assert!((cv_pct(1e-12) - 1e-4).abs() < 1e-15, "{}", cv_pct(1e-12));
        // Additive: SD, not a CV%; weighted says which arm size the SD is for.
        assert_eq!(note(Some(Additive), add, false), s("SD = 12.4915"));
        assert_eq!(note(Some(Additive), add, true), s("SD = 12.4915 at weight 1"));
        // Logit: SD on the logit scale, both logit spellings.
        assert_eq!(note(Some(Logit), add, false), s("SD = 12.4915, logit scale"));
        assert_eq!(note(Some(LogitProbability), add, false), s("SD = 12.4915, logit scale"));
        assert_eq!(note(Some(Logit), add, true), s("SD = 12.4915 at weight 1, logit scale"));
        // Custom: nothing at all — no CV%, no SD, no N/A.
        assert_eq!(note(Some(Custom), add, false), None);
        assert_eq!(note(Some(Custom), add, true), None);
        // Non-positive variance: zero, never NaN.
        assert_eq!(note(Some(LogNormal), -1.0, false), s("CV% = 0.0"));
        assert_eq!(note(Some(Additive), -1.0, false), s("SD = 0.0000"));
        assert_eq!(note(Some(Logit), 0.0, false), s("SD = 0.0000, logit scale"));

        // The covariance-failed rule still suppresses every parenthetical.
        assert_eq!(note_suffix(s("SD = 1.0000"), true), "  (SD = 1.0000)");
        assert_eq!(note_suffix(s("SD = 1.0000"), false), "");
        assert_eq!(note_suffix(None, true), "");

        // YAML key per type.
        assert_eq!(variance_yaml_line(None, ln), s("    cv_pct: 22.67"));
        assert_eq!(variance_yaml_line(Some(LogNormal), ln), s("    cv_pct: 22.67"));
        // #1858: the YAML's `cv_pct` and the typical-arm key are the exact CV%
        // too (44.72 under `√var·100`); the typical-arm key exists only for
        // the CV% types.
        for t in [None, Some(LogNormal)] {
            assert_eq!(variance_yaml_line(t, 0.2), s("    cv_pct: 47.05"));
            assert_eq!(typical_cv_yaml_line(t, 0.2), s("    cv_pct_at_typical_weight: 47.05"));
        }
        for t in [Additive, Logit, LogitProbability, Custom] {
            assert_eq!(typical_cv_yaml_line(Some(t), 0.2), None, "{t:?}");
        }
        // Past var ≈ 709.78 `exp_m1` overflows: both YAML keys write YAML's
        // `.inf`, never Rust's `inf` (a string to a YAML reader). Straddled:
        // 709 is still a finite figure on both keys, 710 is not, so a guard
        // that fires always or never reddens one half; the console keeps `inf`.
        assert!(cv_pct(709.0).is_finite() && cv_pct(710.0).is_infinite());
        for t in [None, Some(LogNormal)] {
            for (line, key) in [
                (variance_yaml_line(t, 709.0), "cv_pct"),
                (typical_cv_yaml_line(t, 709.0), "cv_pct_at_typical_weight"),
            ] {
                let line = line.expect("a CV% type writes the key");
                let v = line.strip_prefix(&format!("    {key}: ")).expect(&line);
                assert!(v.parse::<f64>().is_ok_and(f64::is_finite), "{line}");
            }
            assert_eq!(variance_yaml_line(t, 710.0), s("    cv_pct: .inf"));
            assert_eq!(typical_cv_yaml_line(t, 710.0), s("    cv_pct_at_typical_weight: .inf"));
            assert_eq!(note(t, 710.0, false), s("CV% = inf"));
        }
        // #1883: a console CV% switches to three significant figures in
        // scientific notation at 1e6, instead of printing every integer digit.
        // Straddled on both sides of the bound, through `variance_note` (var
        // 18 → 810308.4, var 19 → 1.34e6) and at the bound itself, so a switch
        // that fires always, never, or at the wrong side of 1e6 reddens a cell.
        for t in [None, Some(LogNormal)] {
            assert_eq!(note(t, 18.0, false), s("CV% = 810308.4"), "{t:?}");
            assert_eq!(note(t, 19.0, false), s("CV% = 1.34e6"), "{t:?}");
            assert_eq!(note(t, 19.0, true), s("CV% = 1.34e6 at weight 1"));
        }
        assert_eq!(console_cv_pct(999_999.9), "999999.9");
        assert_eq!(console_cv_pct(1e6), "1.00e6");
        assert_eq!(console_cv_pct(f64::INFINITY), "inf");
        // The YAML keeps its full `{:.2}` figure: only the console is shortened.
        assert_eq!(variance_yaml_line(None, 19.0), s("    cv_pct: 1335972.68"));
        assert_eq!(variance_yaml_line(Some(Additive), add), s("    sd: 12.491476"));
        assert_eq!(variance_yaml_line(Some(Logit), add), s("    sd: 12.491476"));
        assert_eq!(variance_yaml_line(Some(LogitProbability), add), s("    sd: 12.491476"));
        assert_eq!(variance_yaml_line(Some(Custom), add), None);
        assert_eq!(variance_yaml_line(Some(Additive), -1.0), s("    sd: 0.000000"));

        // #1666: the same cells on every surface that prints them — console
        // rows (`print_results` writes `format_kappa_rows`), `format_summary`,
        // and the fit YAML — weighted and unweighted twins side by side, so
        // dropping the suffix and emitting it unconditionally both redden.
        let mk = |weighted: bool, typed: bool| {
            let mut r = classified_result();
            r.omega_iov =
                Some(DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![ln, add, add, 0.3])));
            r.kappa_names = ["K_LN", "K_ADD", "K_LGT", "K_C"].map(String::from).to_vec();
            r.kappa_fixed = vec![false; 4];
            r.kappa_param_types =
                if typed { vec![LogNormal, Additive, Logit, Custom] } else { Vec::new() };
            if weighted {
                r.kappa_weights = vec![Some("NARM".into()); 4];
                r.kappa_weight_typical = vec![Some(4.0); 4];
            }
            r
        };
        for weighted in [false, true] {
            let w = if weighted { " at weight 1" } else { "" };
            let r = mk(weighted, true);
            for (surface, text) in
                [("console", format_kappa_rows(&r)), ("summary", format_summary(&r))]
            {
                for (name, want) in [
                    ("K_LN", format!("= 0.050133  (CV% = 22.7{w})  SE =")),
                    ("K_ADD", format!("= 156.036966  (SD = 12.4915{w})  SE =")),
                    ("K_LGT", format!("= 156.036966  (SD = 12.4915{w}, logit scale)  SE =")),
                    ("K_C", "= 0.300000  SE =".to_string()),
                ] {
                    let row = line_with(&text, name);
                    assert!(row.contains(&want), "{surface} weighted={weighted}: {row}");
                }
            }
            // An old bundle (no types): the CV% row carries the same label. The
            // exact CV% of an additive γ² read as log-normal is ~7.64e35 —
            // absurd, as the 1249.1 it printed before was — and prints in
            // scientific notation, not as 36 integer digits (#1883).
            let old = format_kappa_rows(&mk(weighted, false));
            let row = line_with(&old, "K_ADD");
            assert!(row.contains(&format!("= 156.036966  (CV% = 7.64e35{w})  SE =")), "{old}");
        }

        // #1683 / #1697: the weight line under a weighted kappa is its row's
        // note at the typical arm, worded by the same `spread_note` — CV% under
        // a CV% row (log-normal; unknown type), SD under an SD row (additive),
        // `SD = … at NARM = …, logit scale` under a logit row, in the row's
        // own `(SD = … at weight 1, logit scale)` order. A custom row has no
        // note, so its line has no spread (the bare `weight = NARM (κ ~ …)`).
        // Exact lines, typed and untyped, on both surfaces: the LN line
        // printing `SD =`, the additive / logit line printing `CV% =`, the
        // logit tag dropped, moved, or put on the additive line, or a custom
        // spread reappearing, each reddens a cell. The additive line is
        // byte-identical to before #1697. Typical arm n = 4, so the arm's
        // variance is var / 4: SD = √(var / 4), CV% = cv_pct(var / 4) (#1858).
        // (K_LN's 11.2 does not separate that from 100·√var/2 = 11.20; the
        // var = 0.8 block below does.)
        //
        // #1698: the spread follows the row note's `show_cv` gate. Both sides
        // of the gate in this one loop, every status spelled out — a computed
        // or not-requested (`covariance = false`, the commonest) step prints
        // the spread, a failed or SIR-fallback one the bare line — so forcing
        // the gate either way reddens a cell.
        let pad = " ".repeat(25);
        let weight_line = |name: &str, spread: Option<&str>| match spread {
            Some(spread) => format!("{pad}weight = NARM  →  {spread} (κ ~ N(0, {name}/NARM))"),
            None => format!("{pad}weight = NARM (κ ~ N(0, {name}/NARM))"),
        };
        for (status, show) in [
            (CovarianceStatus::Computed, true),
            (CovarianceStatus::NotRequested, true),
            (CovarianceStatus::Failed, false),
            (CovarianceStatus::SirFallback, false),
        ] {
            for (typed, cells) in [
                (
                    true,
                    [
                        ("K_LN", Some("CV% = 11.2 at NARM = 4.0000")),
                        ("K_ADD", Some("SD = 6.2457 at NARM = 4.0000")),
                        ("K_LGT", Some("SD = 6.2457 at NARM = 4.0000, logit scale")),
                        ("K_C", None),
                    ],
                ),
                (
                    false,
                    [
                        ("K_LN", Some("CV% = 11.2 at NARM = 4.0000")),
                        ("K_ADD", Some("CV% = 2.96e10 at NARM = 4.0000")),
                        ("K_LGT", Some("CV% = 2.96e10 at NARM = 4.0000")),
                        ("K_C", Some("CV% = 27.9 at NARM = 4.0000")),
                    ],
                ),
            ] {
                let mut r = mk(true, typed);
                r.covariance_status = status.clone();
                assert_eq!(status_shows_cv(&r.covariance_status), show, "{status:?}");
                for (surface, text) in
                    [("console", format_kappa_rows(&r)), ("summary", format_summary(&r))]
                {
                    for (name, spread) in cells {
                        let want = weight_line(name, spread.filter(|_| show));
                        let got = text
                            .lines()
                            .find(|l| l.ends_with(&format!("(κ ~ N(0, {name}/NARM))")))
                            .unwrap_or_else(|| {
                                panic!("{surface}: no weight line for {name}:\n{text}")
                            });
                        assert_eq!(got, want, "{surface} {status:?} typed={typed} {name}");
                    }
                }
            }
        }
        // The other logit spelling gets the same tag (`spread_note` takes the
        // arm's variance: 39.009242 = 156.036966 / 4, SD 6.2457).
        assert_eq!(
            spread_note(Some(LogitProbability), 39.009242, " at NARM = 4.0000"),
            s("SD = 6.2457 at NARM = 4.0000, logit scale")
        );

        // #1858: a weighted log-normal / unknown kappa whose row and weight line
        // both separate the exact CV% from `√var·100`. γ² = 0.8 at NARM = 4:
        // the row is cv_pct(0.8) = 110.7 (89.4 first-order); the weight line is
        // cv_pct(0.8 / 4) = 47.1 — not 100·√0.8/2 = 44.7 (the line computed
        // from the SD), not 110.7 (the row's variance, n dropped), not 75.1
        // (the SD handed in where the variance belongs). Console and summary,
        // typed and untyped, and the YAML's `cv_pct` / `cv_pct_at_typical_weight`.
        for typed in [true, false] {
            let mut r = classified_result();
            r.omega_iov = Some(DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![0.8])));
            r.kappa_names = vec!["K_W".into()];
            r.kappa_fixed = vec![false];
            r.kappa_param_types = if typed { vec![LogNormal] } else { Vec::new() };
            r.kappa_weights = vec![Some("NARM".into())];
            r.kappa_weight_typical = vec![Some(4.0)];
            for (surface, text) in
                [("console", format_kappa_rows(&r)), ("summary", format_summary(&r))]
            {
                assert!(
                    line_with(&text, "K_W").contains("= 0.800000  (CV% = 110.7 at weight 1)  SE ="),
                    "{surface} typed={typed}:\n{text}"
                );
                assert!(
                    text.contains(&weight_line("K_W", Some("CV% = 47.1 at NARM = 4.0000"))),
                    "{surface} typed={typed}:\n{text}"
                );
            }
            let yaml = yaml_of(&r);
            let entry = "  K_W:\n    variance: 0.800000\n    cv_pct: 110.70\n    \
                         weight: \"NARM\"\n    weight_typical: 4.000000\n    \
                         sd_at_typical_weight: 0.447214\n    \
                         cv_pct_at_typical_weight: 47.05\n    se: ~\n";
            assert!(yaml.contains(entry), "typed={typed}: missing\n{entry}\nin\n{yaml}");
        }
        // Unweighted: no weight line on either surface, and the rows are
        // byte-identical to before #1697 / #1698 on both sides of the gate.
        for status in [CovarianceStatus::Computed, CovarianceStatus::Failed] {
            let mut plain = mk(false, true);
            plain.covariance_status = status.clone();
            let rows = format_kappa_rows(&plain);
            let want = if status == CovarianceStatus::Computed {
                "  K_LN                 = 0.050133  (CV% = 22.7)  SE = N/A\n\
                 \x20 K_ADD                = 156.036966  (SD = 12.4915)  SE = N/A\n\
                 \x20 K_LGT                = 156.036966  (SD = 12.4915, logit scale)  SE = N/A\n\
                 \x20 K_C                  = 0.300000  SE = N/A\n"
            } else {
                "  K_LN                 = 0.050133  SE = N/A\n\
                 \x20 K_ADD                = 156.036966  SE = N/A\n\
                 \x20 K_LGT                = 156.036966  SE = N/A\n\
                 \x20 K_C                  = 0.300000  SE = N/A\n"
            };
            assert_eq!(rows, want, "{status:?}");
            for (surface, text) in [("console", rows), ("summary", format_summary(&plain))] {
                assert!(!text.contains("weight = "), "{surface}:\n{text}");
            }
        }

        // YAML: `cv_pct` stays the weight-1 figure on a weighted log-normal
        // entry, followed by the #1660 weight keys and (#1858) the typical
        // arm's exact CV%, which only a CV% type gets: one such key in a file
        // with a log-normal, an additive, a logit and a custom weighted kappa.
        let yaml = top_level_yaml(&yaml_of(&mk(true, true)));
        let entry = "  K_LN:\n    variance: 0.050133\n    cv_pct: 22.67\n    \
                     weight: \"NARM\"\n    weight_typical: 4.000000\n    \
                     sd_at_typical_weight: 0.111952\n    \
                     cv_pct_at_typical_weight: 11.23\n    se: ~\n";
        assert!(yaml.contains(entry), "missing\n{entry}\nin\n{yaml}");
        assert_eq!(yaml.matches("cv_pct_at_typical_weight").count(), 1, "{yaml}");
        // #1698: the YAML does not follow the console's `show_cv` gate — a
        // failed covariance step writes the same entry, `cv_pct` and
        // `sd_at_typical_weight` included.
        let mut failed = mk(true, true);
        failed.covariance_status = CovarianceStatus::Failed;
        let failed_yaml = yaml_of(&failed);
        assert!(failed_yaml.contains(entry), "missing\n{entry}\nin\n{failed_yaml}");
        // Unweighted: byte-identical to the weighted file less its weight keys,
        // and the log-normal entry is the pre-#1666 one.
        let plain = top_level_yaml(&yaml_of(&mk(false, true)));
        assert!(
            plain.contains("  K_LN:\n    variance: 0.050133\n    cv_pct: 22.67\n    se: ~\n"),
            "{plain}"
        );
        let stripped: String = yaml
            .lines()
            .filter(|l| {
                !(l.starts_with("    weight: ")
                    || l.starts_with("    weight_typical: ")
                    || l.starts_with("    sd_at_typical_weight: ")
                    || l.starts_with("    cv_pct_at_typical_weight: "))
            })
            .map(|l| format!("{l}\n"))
            .collect();
        assert_eq!(stripped, plain);
    }

    /// #1825: the public `format_kappa_rows_from`, over an input a wrapper
    /// builds field by field from its own copy of the fit (here: from the
    /// `FitResult`'s fields by hand, not through `from_result`), prints exactly
    /// what the CLI's `format_kappa_rows` prints — across every cell of
    /// `variance_note_input_space` (type × weighted × covariance status) plus a
    /// FIX kappa with SEs on the others. A field dropped or mis-wired in
    /// `from_result` reddens the equality; so does one ignored by the new fn.
    ///
    /// `ascii: true` is the same text with exactly `→` → `->` and `κ` → `kappa`:
    /// no byte above 127, and equal to the default with those two
    /// substitutions, so the ASCII path cannot drift in wording. Both glyphs
    /// must occur in some default output (`saw_*`), or the substitution check
    /// would compare text that never contained them.
    #[test]
    fn kappa_rows_from_input_matches_fit_result_rows() {
        use EtaParamType::*;
        let mut saw_arrow = false;
        let mut saw_kappa = false;
        let mut cells = 0;
        for typed in [false, true] {
            for weighted in [false, true] {
                for fix in [false, true] {
                    for status in [
                        CovarianceStatus::Computed,
                        CovarianceStatus::NotRequested,
                        CovarianceStatus::Failed,
                        CovarianceStatus::SirFallback,
                    ] {
                        let mut r = classified_result();
                        r.omega_iov =
                            Some(DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![
                                0.050133, 156.036966, 156.036966, 0.3,
                            ])));
                        r.kappa_names =
                            ["K_LN", "K_ADD", "K_LGT", "K_C"].map(String::from).to_vec();
                        r.kappa_fixed = vec![false, fix, false, false];
                        if fix {
                            r.se_kappa = Some(vec![0.011, 0.022, 0.033, 0.044]);
                        }
                        if typed {
                            r.kappa_param_types = vec![LogNormal, Additive, Logit, Custom];
                        }
                        if weighted {
                            r.kappa_weights = vec![Some("NARM".into()); 4];
                            r.kappa_weight_typical = vec![Some(4.0), Some(4.0), None, Some(4.0)];
                        }
                        r.covariance_status = status.clone();
                        let input = KappaRowsInput {
                            omega_iov: r.omega_iov.as_ref().unwrap(),
                            kappa_names: &r.kappa_names,
                            kappa_fixed: &r.kappa_fixed,
                            se_kappa: r.se_kappa.as_deref(),
                            kappa_param_types: &r.kappa_param_types,
                            kappa_distribution_notes: Vec::new(),
                            kappa_weights: &r.kappa_weights,
                            kappa_weight_typical: &r.kappa_weight_typical,
                            kappa_levels: &r.kappa_levels,
                            covariance_status: r.covariance_status.clone(),
                        };
                        let cell =
                            format!("typed={typed} weighted={weighted} fix={fix} {status:?}");
                        let cli = format_kappa_rows(&r);
                        let default = format_kappa_rows_from(&input, KappaRowsOptions::default());
                        assert_eq!(default, cli, "{cell}");
                        let via_result = KappaRowsInput::from_result(&r).expect("has IOV");
                        assert_eq!(
                            format_kappa_rows_from(&via_result, KappaRowsOptions::default()),
                            cli,
                            "from_result {cell}"
                        );
                        if fix {
                            assert!(cli.contains("K_ADD [FIX]"), "{cell}:\n{cli}");
                            assert!(cli.contains("SE = 0.011000"), "{cell}:\n{cli}");
                        }

                        let ascii =
                            format_kappa_rows_from(&input, KappaRowsOptions { ascii: true });
                        assert!(ascii.is_ascii(), "{cell}:\n{ascii}");
                        assert_eq!(
                            ascii,
                            default.replace('→', "->").replace('κ', "kappa"),
                            "{cell}"
                        );
                        saw_arrow |= default.contains('→');
                        saw_kappa |= default.contains('κ');
                        cells += 1;
                    }
                }
            }
        }
        assert_eq!(cells, 32);
        assert!(saw_arrow && saw_kappa, "no fixture printed a weight line");
        // No IOV: no input, and the CLI rows are empty.
        let mut none = classified_result();
        none.omega_iov = None;
        assert!(KappaRowsInput::from_result(&none).is_none());
        assert_eq!(format_kappa_rows(&none), "");
    }

    /// #1667: `format_summary`'s KAPPA section carries a block kappa's
    /// correlations, read from `omega_iov_param_corr` (not Ω's matrix, not the
    /// cov/√var fallback — all three give different numbers here), and none for
    /// a diagonal Ω_IOV; Diagnostics carries kappa shrinkage, finite entries only.
    #[test]
    fn format_summary_kappa_corr_and_shrinkage() {
        let diag = classified_result();
        let s = format_summary(&diag);
        assert!(!s.contains("corr("), "{s}");
        assert!(!s.contains("Kappa shrinkage"), "{s}");

        let mut r = classified_result();
        let iov = r.omega_iov.as_mut().unwrap();
        iov[(1, 0)] = 0.5;
        iov[(0, 1)] = 0.5;
        let mut iov_corr = DMatrix::identity(3, 3);
        iov_corr[(1, 0)] = 0.7;
        iov_corr[(0, 1)] = 0.7;
        r.omega_iov_param_corr = Some(iov_corr);
        let mut eta_corr = DMatrix::identity(2, 2);
        eta_corr[(1, 0)] = -0.25;
        eta_corr[(0, 1)] = -0.25;
        r.omega_param_corr = Some(eta_corr);
        r.shrinkage_eta = vec![0.12, 0.08];
        r.shrinkage_kappa = vec![0.20, f64::NAN, 0.30];
        // The third kappa has no name: its entries fall back to "KAPPA".
        r.kappa_names.truncate(2);
        r.shrinkage_kappa_by_occ = vec![vec![0.10, f64::NAN, f64::INFINITY], vec![f64::NAN; 3]];
        let s = format_summary(&r);

        // Fallback cov/√(var_i·var_j) would print 0.1788; Ω's matrix -0.2500.
        let kappa_at = s.find("--- KAPPA (IOV) ---").unwrap();
        let corr_at = s
            .find("\n  corr(K_ADD, K_LN) = 0.7000\n")
            .unwrap_or_else(|| panic!("no kappa corr line in:\n{s}"));
        assert!(kappa_at < corr_at && corr_at < s.find("--- SIGMA").unwrap(), "{s}");
        assert_eq!(s.matches("corr(").count(), 1, "{s}");

        let diag_at = s.find("--- Diagnostics ---").unwrap();
        let eta_at = s.find("  Eta shrinkage: eta_CL 12.0%, eta_V 8.0%\n").unwrap();
        let pooled_at = s
            .find("\n  Kappa shrinkage: K_LN 20.0%, KAPPA 30.0%\n")
            .unwrap_or_else(|| panic!("no pooled kappa shrinkage in:\n{s}"));
        assert!(diag_at < eta_at && eta_at < pooled_at, "{s}");
        assert!(s.contains("\n  Kappa shrinkage, occasion slot 1: K_LN 10.0%\n"), "{s}");
        // An occasion with nothing finite prints no line; nothing prints NaN/inf.
        assert!(!s.contains("occasion slot 2"), "{s}");
        assert!(!s.contains("NaN") && !s.contains("inf%"), "{s}");
    }

    /// A result with two ETAs whose `eta_param_info` is in the **reverse** of
    /// `eta_names` order (statement order, #1643 §0e), plus three kappas.
    fn classified_result() -> FitResult {
        let mut r = crate::types::test_helpers::minimal_fit_result();
        r.covariance_status = CovarianceStatus::Computed;
        r.eta_names = vec!["eta_CL".into(), "eta_V".into()];
        r.omega = DMatrix::from_row_slice(2, 2, &[0.1, 0.0, 0.0, 0.2]);
        r.omega_fixed = vec![false, false];
        let info = |n: &str, t| EtaParamInfo {
            eta_name: n.into(),
            param_type: t,
            linked_theta: None,
            individual_param_name: n.to_uppercase(),
            distribution: None,
        };
        r.eta_param_info =
            vec![info("eta_V", EtaParamType::Additive), info("eta_CL", EtaParamType::LogNormal)];
        r.omega_iov = Some(DMatrix::from_row_slice(
            3,
            3,
            &[0.050133, 0.0, 0.0, 0.0, 156.036966, 0.0, 0.0, 0.0, 0.3],
        ));
        r.kappa_names = vec!["K_LN".into(), "K_ADD".into(), "K_C".into()];
        r.kappa_fixed = vec![false; 3];
        r.kappa_param_types =
            vec![EtaParamType::LogNormal, EtaParamType::Additive, EtaParamType::Custom];
        r
    }

    fn line_with<'a>(text: &'a str, name: &str) -> &'a str {
        text.lines()
            .find(|l| l.trim_start().starts_with(&format!("{name} ")))
            .unwrap_or_else(|| panic!("no row for {name} in:\n{text}"))
    }

    /// T5: the KAPPA rows read `kappa_param_types` by kappa index, the log-normal
    /// and additive rows in one test so swapping the index flips both.
    #[test]
    fn kappa_rows_follow_kappa_param_types() {
        let r = classified_result();
        let rows = format_kappa_rows(&r);
        let ln = line_with(&rows, "K_LN");
        assert!(ln.contains("= 0.050133  (CV% = 22.7)  SE ="), "{ln}");
        assert!(!ln.contains("SD"), "{ln}");
        let add = line_with(&rows, "K_ADD");
        assert!(add.contains("= 156.036966  (SD = 12.4915)  SE ="), "{add}");
        assert!(!add.contains("CV%"), "{add}");
        let c = line_with(&rows, "K_C");
        assert!(c.contains("= 0.300000  SE ="), "{c}");

        // A weighted additive kappa: the SD is labelled as the weight-1 SD, and
        // the #1031 line still follows with the SD at the typical weight.
        let mut w = classified_result();
        w.kappa_weights = vec![None, Some("NARM".into()), None];
        w.kappa_weight_typical = vec![None, Some(4.0), None];
        let rows = format_kappa_rows(&w);
        let add = line_with(&rows, "K_ADD");
        assert!(add.contains("(SD = 12.4915 at weight 1)"), "{add}");
        assert!(rows.contains("weight = NARM  →  SD = 6.2457 at NARM = 4.0000"), "{rows}");

        // A bundle saved before #1643 carries no types: today's CV% on every row.
        let mut old = classified_result();
        old.kappa_param_types.clear();
        let rows = format_kappa_rows(&old);
        assert!(line_with(&rows, "K_ADD").contains("(CV% = 7.64e35)"), "{rows}");

        // Covariance failed: no parenthetical on any row.
        let mut failed = classified_result();
        failed.covariance_status = CovarianceStatus::Failed;
        assert!(!format_kappa_rows(&failed).contains('('));
    }

    /// T6: an ETA's type is looked up by name, not by position in
    /// `eta_param_info` (which is in statement order).
    #[test]
    fn omega_rows_look_eta_types_up_by_name() {
        let r = classified_result();
        for text in [format_omega_rows(&r), format_summary(&r)] {
            let cl = line_with(&text, "eta_CL");
            assert!(cl.contains("= 0.100000  (CV% = 32.4)  SE ="), "{cl}");
            let v = line_with(&text, "eta_V");
            assert!(v.contains("= 0.200000  (SD = 0.4472)  SE ="), "{v}");
        }

        // One ETA classified differently in two parameters: Custom, so no note.
        let mut both = classified_result();
        both.eta_param_info.push(EtaParamInfo {
            eta_name: "eta_V".into(),
            param_type: EtaParamType::LogNormal,
            linked_theta: None,
            individual_param_name: "Q".into(),
            distribution: None,
        });
        assert_eq!(eta_type(&both.eta_param_info, "eta_V"), Some(EtaParamType::Custom));
        assert_eq!(eta_type(&both.eta_param_info, "eta_CL"), Some(EtaParamType::LogNormal));
        assert_eq!(eta_type(&both.eta_param_info, "eta_KA"), None);
        assert!(line_with(&format_omega_rows(&both), "eta_V").contains("= 0.200000  SE ="));
    }

    /// T7: both YAML sites (`omega`, `omega_iov`) write the key for the type.
    #[test]
    fn yaml_writes_cv_pct_or_sd_by_type() {
        let r = classified_result();
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(&r, path.to_str().unwrap()).expect("yaml write");
        let yaml = std::fs::read_to_string(&path).expect("yaml read");
        for want in [
            "  eta_CL:\n    variance: 0.100000\n    cv_pct: 32.43\n",
            "  eta_V:\n    variance: 0.200000\n    sd: 0.447214\n",
            "  K_LN:\n    variance: 0.050133\n    cv_pct: 22.67\n",
            "  K_ADD:\n    variance: 156.036966\n    sd: 12.491476\n",
            "  K_C:\n    variance: 0.300000\n    se: ~\n",
        ] {
            assert!(yaml.contains(want), "missing\n{want}\nin\n{yaml}");
        }
    }

    fn yaml_of(r: &FitResult) -> String {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fit.yaml");
        write_estimates_yaml(r, path.to_str().unwrap()).expect("yaml write");
        std::fs::read_to_string(&path).expect("yaml read")
    }

    /// #2651: `imp_proposal_df = normal` reports ν = ∞ on a healthy result, which
    /// a YAML reader must get back as a number, not Rust's string `inf`.
    #[test]
    fn yaml_writes_an_infinite_proposal_df_as_yaml_infinity() {
        let is_with = |proposal_df| ImportanceSamplingResult {
            minus2_log_likelihood: -10.0,
            mc_standard_error: 0.5,
            low_ess_subjects: Vec::new(),
            n_samples: 100,
            proposal_df,
            ess_min: 0.9,
            ess_median: 0.95,
            kappa_treatment: KappaTreatment::NotApplicable,
            adapt_passes: 0,
        };
        let mut r = classified_result();
        r.importance_sampling = Some(is_with(f64::INFINITY));
        assert!(yaml_of(&r).contains("\n  proposal_df: .inf\n"));
        r.importance_sampling = Some(is_with(5.0));
        assert!(yaml_of(&r).contains("\n  proposal_df: 5.0000\n"));
    }

    /// `classified_result` with `K_ADD` weighted by `NARM`, typical arm 4.
    fn weighted_result() -> FitResult {
        let mut w = classified_result();
        w.kappa_weights = vec![None, Some("NARM".into()), None];
        w.kappa_weight_typical = vec![None, Some(4.0), None];
        w
    }

    /// #1657: `format_summary` carries the KAPPA section — every kappa, its
    /// type-appropriate note, and the weighted line — and it is the console's
    /// rows verbatim. A fit without IOV has no such section.
    #[test]
    fn format_summary_has_the_kappa_section() {
        let w = weighted_result();
        let summary = format_summary(&w);
        let at = summary
            .find("\n--- KAPPA (IOV) ---\n")
            .unwrap_or_else(|| panic!("no KAPPA header in:\n{summary}"));
        // Placed between OMEGA and SIGMA.
        assert!(summary.find("--- OMEGA ---").unwrap() < at, "{summary}");
        assert!(at < summary.find("--- SIGMA").unwrap(), "{summary}");
        assert!(
            summary.contains(&format_kappa_rows(&w)),
            "summary drifted from the console rows:\n{summary}"
        );
        let ln = line_with(&summary, "K_LN");
        assert!(ln.contains("= 0.050133  (CV% = 22.7)  SE ="), "{ln}");
        let add = line_with(&summary, "K_ADD");
        assert!(add.contains("= 156.036966  (SD = 12.4915 at weight 1)  SE ="), "{add}");
        let c = line_with(&summary, "K_C");
        assert!(c.contains("= 0.300000  SE ="), "{c}");
        assert!(
            summary
                .contains("weight = NARM  →  SD = 6.2457 at NARM = 4.0000 (κ ~ N(0, K_ADD/NARM))"),
            "{summary}"
        );

        let mut no_iov = classified_result();
        no_iov.omega_iov = None;
        let s = format_summary(&no_iov);
        assert!(!s.contains("KAPPA"), "{s}");
        assert!(!s.contains("K_LN"), "{s}");
    }

    /// #1660: a weighted kappa's YAML entry adds `weight`, `weight_typical` and
    /// `sd_at_typical_weight` — the numbers the console's weight line prints —
    /// between `sd` and `se`, and changes nothing else in the file: removing
    /// exactly those lines gives the unweighted file byte for byte.
    #[test]
    fn yaml_reports_a_weighted_kappa() {
        let w = weighted_result();
        let yaml = top_level_yaml(&yaml_of(&w));
        let entry = "  K_ADD:\n    variance: 156.036966\n    sd: 12.491476\n    \
                     weight: \"NARM\"\n    weight_typical: 4.000000\n    \
                     sd_at_typical_weight: 6.245738\n    se: ~\n";
        assert!(yaml.contains(entry), "missing\n{entry}\nin\n{yaml}");
        // The same number the console prints: the YAML's value, read back and
        // rounded to the console's 4 decimals, is the one on the weight line.
        let sd_at: f64 = yaml
            .lines()
            .find_map(|l| l.strip_prefix("    sd_at_typical_weight: "))
            .expect("sd_at_typical_weight line")
            .parse()
            .expect("numeric sd_at_typical_weight");
        let rows = format_kappa_rows(&w);
        let console = format!("SD = {sd_at:.4} at NARM = 4.0000");
        assert!(rows.contains(&console), "{console} not in\n{rows}");

        // Unweighted kappas (and every ETA): byte-identical to the same fit
        // with no weights at all.
        let plain = top_level_yaml(&yaml_of(&classified_result()));
        assert!(!plain.contains("weight"), "{plain}");
        let stripped: String = yaml
            .lines()
            .filter(|l| {
                !(l.starts_with("    weight: ")
                    || l.starts_with("    weight_typical: ")
                    || l.starts_with("    sd_at_typical_weight: "))
            })
            .map(|l| format!("{l}\n"))
            .collect();
        assert_eq!(stripped, plain);

        // The reader of the fit YAML (priors from a previous fit) still finds a
        // weighted kappa's variance and SE past the three new keys.
        let mut with_se = weighted_result();
        with_se.se_kappa = Some(vec![0.01, 64.215384, 0.02]);
        let parsed = crate::io::fit_estimates::parse_estimates_yaml(&yaml_of(&with_se))
            .expect("parse fit YAML");
        let k = parsed.iter().find(|e| e.name == "K_ADD").expect("K_ADD read back");
        assert_eq!(k.value, 156.036966);
        assert_eq!(k.se, Some(64.215384));

        // No usable typical weight (unknown, or a non-positive one from a
        // hand-built / old bundle): `weight` alone, as the console's fallback.
        for typical in [None, Some(0.0)] {
            let mut no_typ = weighted_result();
            no_typ.kappa_weight_typical = vec![None, typical, None];
            let yaml = yaml_of(&no_typ);
            let entry = "  K_ADD:\n    variance: 156.036966\n    sd: 12.491476\n    \
                         weight: \"NARM\"\n    se: ~\n";
            assert!(yaml.contains(entry), "{typical:?}: missing\n{entry}\nin\n{yaml}");
        }
    }

    // ── #1682: one off-diagonal walk behind all four correlation surfaces ──

    /// A block Ω (3 ETAs, the third unnamed) and block Ω_IOV (3 kappas, the
    /// third unnamed), each with an entry on every side of the `1e-15` cut:
    /// Ω(2,0) = 1e-15 exactly (dropped), Ω(2,1) = 2e-15 (kept), Ω_IOV(2,1) =
    /// −3e-15 (kept, so the cut is on `|cov|`). `omega_param_corr`,
    /// `omega_iov_param_corr` and the cov/√var fallback give three different
    /// numbers for the (1,0) pairs, so reading the wrong source shows. Every
    /// packed Ω SE is distinct, so the console's off-diagonal SE pins the
    /// `(i, j)` it is read at — `(i, i)` or `(j, j)` prints another number.
    fn corr_result() -> FitResult {
        let mut r = weighted_result();
        r.omega =
            DMatrix::from_row_slice(3, 3, &[0.1, 0.02, 1e-15, 0.02, 0.2, 2e-15, 1e-15, 2e-15, 0.3]);
        r.omega_fixed = vec![false; 3];
        r.se_omega = Some(vec![0.01, 0.02, 0.03, 0.04, 0.05, 0.06]);
        let mut ec = DMatrix::identity(3, 3);
        ec[(1, 0)] = -0.25;
        ec[(0, 1)] = -0.25;
        r.omega_param_corr = Some(ec);
        let iov = r.omega_iov.as_mut().unwrap();
        iov[(1, 0)] = 0.5;
        iov[(0, 1)] = 0.5;
        iov[(2, 1)] = -3e-15;
        iov[(1, 2)] = -3e-15;
        let mut kc = DMatrix::identity(3, 3);
        kc[(1, 0)] = 0.7;
        kc[(0, 1)] = 0.7;
        r.omega_iov_param_corr = Some(kc);
        r.kappa_names.truncate(2);
        r
    }

    /// #2231: the public `offdiag_corrs` facts a wrapper formats itself —
    /// which pairs (the `1e-15` cut on `|cov|`, row-major lower triangle), their
    /// names with the caller's default for a missing one, and the correlation
    /// with its source: the `param_corr` entry when given, the cov/√var
    /// fallback without one, and the fallback (not a panic) when a wrapper's
    /// `param_corr` is smaller than the matrix.
    #[test]
    fn offdiag_corrs_public_facts() {
        let r = corr_result();
        let iov = r.omega_iov.as_ref().unwrap();
        let facts = |m,
                     pc,
                     names,
                     default|
         -> Vec<(usize, usize, String, String, f64, f64, OffDiagCorrSource)> {
            offdiag_corrs(m, pc, names, default)
                .into_iter()
                .map(|c| {
                    (
                        c.i,
                        c.j,
                        c.name_i.to_string(),
                        c.name_j.to_string(),
                        c.cov,
                        c.corr,
                        c.corr_source,
                    )
                })
                .collect()
        };
        use OffDiagCorrSource::{Fallback, ParamCorr};
        let s = |x: &str| x.to_string();

        assert_eq!(
            facts(&r.omega, r.omega_param_corr.as_ref(), &r.eta_names, "ETA"),
            vec![
                (1, 0, s("eta_V"), s("eta_CL"), 0.02, -0.25, ParamCorr),
                (2, 1, s("ETA"), s("eta_V"), 2e-15, 0.0, ParamCorr),
            ],
            "Ω with param_corr"
        );
        assert_eq!(
            facts(iov, r.omega_iov_param_corr.as_ref(), &r.kappa_names, "KAPPA"),
            vec![
                (1, 0, s("K_ADD"), s("K_LN"), 0.5, 0.7, ParamCorr),
                (2, 1, s("KAPPA"), s("K_ADD"), -3e-15, 0.0, ParamCorr),
            ],
            "Ω_IOV with param_corr"
        );

        let want_fb = 0.02 / (0.1f64.sqrt() * 0.2f64.sqrt());
        let fb = facts(&r.omega, None, &r.eta_names, "ETA");
        assert_eq!(fb.len(), 2, "fallback keeps the same pairs");
        assert_eq!((fb[0].5, fb[0].6), (want_fb, Fallback), "no param_corr");

        // A 1x1 param_corr has no (1, 0) entry: fallback, no out-of-bounds panic.
        let short = DMatrix::identity(1, 1);
        let fb = facts(&r.omega, Some(&short), &r.eta_names, "ETA");
        assert_eq!((fb[0].5, fb[0].6), (want_fb, Fallback), "short param_corr");

        // A non-positive variance makes the fallback 0, not NaN.
        let mut m = r.omega.clone();
        m[(0, 0)] = 0.0;
        let fb = facts(&m, None, &[], "X");
        assert_eq!((fb[0].2.as_str(), fb[0].5, fb[0].6), ("X", 0.0, Fallback));
    }

    /// The console's correlation blocks and `format_summary`'s `corr(...)`
    /// lines, exact, for the same fixture: which pairs appear (the `1e-15` cut,
    /// on `|cov|`), which correlation source each surface reads (Ω's matrix for
    /// ETAs, Ω_IOV's for kappas, the fallback without one), and the `ETA` /
    /// `KAPPA` name fallbacks. Both surfaces are asserted in one test so a
    /// change to the shared walk reddens each by name.
    #[test]
    fn offdiag_corrs_agree_across_console_and_summary() {
        let summary_corr = |s: &str| -> String {
            s.lines().filter(|l| l.starts_with("  corr(")).map(|l| format!("{l}\n")).collect()
        };

        // Every surface is compared before anything fails, so a mutation of the
        // shared walk names each surface it reaches, not only the first.
        let r = corr_result();
        let s = format_summary(&r);
        let kappa_at = s.find("--- KAPPA (IOV) ---").unwrap();
        let surfaces = [
            (
                "console OMEGA",
                format_omega_corr_rows(&r),
                "  --- Correlations ---\n  \
                 eta_V × eta_CL = 0.020000  (param corr = -0.2500)  SE = 0.020000\n  \
                 ETA × eta_V = 0.000000  (param corr = 0.0000)  SE = 0.050000\n",
            ),
            (
                "console KAPPA",
                format_kappa_corr_rows(&r),
                "  --- Correlations ---\n  \
                 K_ADD × K_LN = 0.500000  (param corr = 0.7000)\n  \
                 KAPPA × K_ADD = -0.000000  (param corr = 0.0000)\n",
            ),
            (
                "summary OMEGA",
                summary_corr(&s[..kappa_at]),
                "  corr(eta_V, eta_CL) = -0.2500\n  \
                 corr(ETA, eta_V) = 0.0000\n",
            ),
            (
                "summary KAPPA",
                summary_corr(&s[kappa_at..]),
                "  corr(K_ADD, K_LN) = 0.7000\n  \
                 corr(KAPPA, K_ADD) = 0.0000\n",
            ),
        ];
        let wrong: Vec<String> = surfaces
            .iter()
            .filter(|(_, got, want)| got != want)
            .map(|(name, got, want)| format!("{name}:\n got: {got:?}\nwant: {want:?}"))
            .collect();
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));

        // No precomputed correlation: both surfaces fall back to cov/√var.
        let mut fb = corr_result();
        fb.omega_param_corr = None;
        fb.omega_iov_param_corr = None;
        assert!(
            format_omega_corr_rows(&fb)
                .contains("eta_V × eta_CL = 0.020000  (param corr = 0.1414)"),
            "console OMEGA fallback"
        );
        assert!(
            format_kappa_corr_rows(&fb).contains("K_ADD × K_LN = 0.500000  (param corr = 0.1788)"),
            "console KAPPA fallback"
        );
        let s = format_summary(&fb);
        assert!(s.contains("  corr(eta_V, eta_CL) = 0.1414\n"), "summary OMEGA fallback:\n{s}");
        assert!(s.contains("  corr(K_ADD, K_LN) = 0.1788\n"), "summary KAPPA fallback:\n{s}");

        // Diagonal, and IOV-free: no correlation block, no header, anywhere.
        let diag = classified_result();
        let mut no_iov = classified_result();
        no_iov.omega_iov = None;
        for (tag, r) in [("diagonal", &diag), ("no IOV", &no_iov)] {
            assert_eq!(format_omega_corr_rows(r), "", "{tag}");
            assert_eq!(format_kappa_corr_rows(r), "", "{tag}");
            assert_eq!(summary_corr(&format_summary(r)), "", "{tag}");
        }
    }

    /// #1859: an OMEGA fixture spanning every input the rows read — one ETA of
    /// each `EtaParamType` plus one with no `eta_param_info` entry *and* no
    /// name (prints `ETA`, unknown type → log-normal CV%), a diagonal or block
    /// Ω (block → SEs packed lower-triangle, read through `omega_se_at`'s
    /// `chol_lt_idx` branch; diagonal → one SE per ETA), an optional FIX on the
    /// additive ETA, SEs present or absent, and the covariance status. The
    /// variances put each note in a regime the old first-order CV% gets wrong
    /// (0.2: 47.1 exact against 44.7; 2.37: 311 against 154, #1858).
    fn omega_rows_result(block: bool, fix: bool, se: bool, status: CovarianceStatus) -> FitResult {
        use EtaParamType::*;
        let mut r = crate::types::test_helpers::minimal_fit_result();
        let vars = [0.2, 156.036966, 0.5, 0.3, 0.4, 2.37];
        let n = vars.len();
        r.omega = DMatrix::from_diagonal(&nalgebra::DVector::from_row_slice(&vars));
        if block {
            for (i, j, c) in [(1, 0, 0.03), (2, 0, -0.04), (5, 3, 0.05), (4, 2, 0.06)] {
                r.omega[(i, j)] = c;
                r.omega[(j, i)] = c;
            }
        }
        r.eta_names =
            ["eta_LN", "eta_ADD", "eta_LGT", "eta_LP", "eta_C"].map(String::from).to_vec();
        r.omega_fixed = vec![false, fix, false, false, false, false];
        let info = |n: &str, t, th: Option<&str>| EtaParamInfo {
            eta_name: n.into(),
            param_type: t,
            linked_theta: th.map(String::from),
            individual_param_name: n.to_uppercase(),
            distribution: None,
        };
        // Statement order, not `eta_names` order: the type is found by name.
        // Linked θs (#1884 extras) for the additive and both logit ETAs; the
        // log-normal one is mu-referenced (no link).
        r.eta_param_info = vec![
            info("eta_C", Custom, None),
            info("eta_LP", LogitProbability, Some("TH_LP")),
            info("eta_LGT", Logit, Some("TH_LGT")),
            info("eta_ADD", Additive, Some("TVV")),
            info("eta_LN", LogNormal, None),
        ];
        r.theta_names = ["TVCL", "TVV", "TH_LGT", "TH_LP"].map(String::from).to_vec();
        r.theta = vec![5.0, 62.5, 0.4, 0.7];
        // Parallel to `theta` (the summary's θ table indexes it by θ).
        r.se_theta = Some(vec![0.5, 6.0, 0.05, 0.07]);
        r.theta_fixed = vec![false; 4];
        r.theta_transform = vec![
            ThetaTransform::Log,
            ThetaTransform::Identity,
            ThetaTransform::Logit,
            ThetaTransform::LogitProbability,
        ];
        r.omega_init_as_sd = vec![true, false, false, false, false, false];
        let n_se = if block { n * (n + 1) / 2 } else { n };
        r.se_omega = se.then(|| (1..=n_se).map(|k| k as f64 / 1000.0).collect());
        r.covariance_status = status;
        r
    }

    /// #1859: the console's OMEGA rows, frozen byte for byte as the private
    /// `format_omega_rows` printed them **before** it became a call to
    /// `format_omega_rows_from` (captured at `14cca400`), on five cells of
    /// `omega_rows_result` that between them take every axis value: diagonal
    /// and block Ω (the block SEs are the packed `(i,i)` entries 0.012, 0.016,
    /// … where a diagonal read would give 0.003, 0.004), FIX, every ETA type
    /// plus an unnamed untyped one, SEs absent, and the four covariance
    /// statuses (Failed and SirFallback: no note on any row). Asserted on the
    /// console, on `from_result` through the public fn, and on
    /// `format_summary`, which now prints the same rows verbatim (its OMEGA
    /// label column was 16 wide; it is the console's 20, as KAPPA's has been
    /// since #1657).
    #[test]
    fn omega_rows_match_frozen_console_rows() {
        use CovarianceStatus::*;
        let typed_rows = |se: [&str; 6], fix: bool| -> String {
            let add = if fix {
                "  eta_ADD [FIX]        = 156.036966  (SD = 12.4915)  SE = ---\n".to_string()
            } else {
                format!("  eta_ADD              = 156.036966  (SD = 12.4915)  SE = {}\n", se[1])
            };
            format!(
                "  eta_LN               = 0.200000  (CV% = 47.1)  SE = {}\n{add}\
                 \x20 eta_LGT              = 0.500000  (SD = 0.7071, logit scale)  SE = {}\n  \
                 eta_LP               = 0.300000  (SD = 0.5477, logit scale)  SE = {}\n  \
                 eta_C                = 0.400000  SE = {}\n  \
                 ETA                  = 2.370000  (CV% = 311.4)  SE = {}\n",
                se[0], se[2], se[3], se[4], se[5]
            )
        };
        let diag_se = ["0.001000", "0.002000", "0.003000", "0.004000", "0.005000", "0.006000"];
        let block_se = ["0.001000", "", "0.012000", "0.016000", "0.019000", "0.021000"];
        let bare_rows = |se: [&str; 6]| -> String {
            format!(
                "  eta_LN               = 0.200000  SE = {}\n  \
                 eta_ADD [FIX]        = 156.036966  SE = ---\n  \
                 eta_LGT              = 0.500000  SE = {}\n  \
                 eta_LP               = 0.300000  SE = {}\n  \
                 eta_C                = 0.400000  SE = {}\n  \
                 ETA                  = 2.370000  SE = {}\n",
                se[0], se[2], se[3], se[4], se[5]
            )
        };
        let cells = [
            ((false, false, true, Computed), typed_rows(diag_se, false)),
            ((true, true, true, Computed), typed_rows(block_se, true)),
            ((true, false, false, NotRequested), typed_rows(["N/A"; 6], false)),
            ((false, true, true, Failed), bare_rows(diag_se)),
            ((true, true, true, SirFallback), bare_rows(block_se)),
        ];
        let mut wrong = Vec::new();
        for ((block, fix, se, status), want) in cells {
            let cell = format!("block={block} fix={fix} se={se} {status:?}");
            let r = omega_rows_result(block, fix, se, status);
            let summary = format_summary(&r);
            let summary_rows = summary
                .split_once("--- OMEGA ---\n")
                .map(|(_, rest)| {
                    rest.lines()
                        .take_while(|l| !l.is_empty() && !l.starts_with("  corr("))
                        .map(|l| format!("{l}\n"))
                        .collect::<String>()
                })
                .unwrap_or_default();
            let via_result = format_omega_rows_from(
                &OmegaRowsInput::from_result(&r),
                OmegaRowsOptions::default(),
            );
            for (surface, got) in [
                ("console", format_omega_rows(&r)),
                ("from_result", via_result),
                ("summary", summary_rows),
            ] {
                if got != want {
                    wrong.push(format!("{surface} {cell}:\n got: {got:?}\nwant: {want:?}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// #1859: an `OmegaRowsInput` built field by field the way ferx-r builds
    /// it — its own copies of the fields, the ETA types and linked θs resolved
    /// by name from tables rather than through `eta_type` /
    /// `eta_linked_theta` — prints exactly what `from_result` prints, across
    /// all 32 cells of `omega_rows_result` (Ω shape × FIX × SEs × covariance
    /// status) and all 8 `OmegaRowsOptions` combinations; with the default
    /// options both equal the console. A field `from_result` drops or
    /// mis-wires reddens the equality, as does one the fn ignores; the frozen
    /// strings in `omega_rows_match_frozen_console_rows` and
    /// `omega_rows_extras_render_as_frozen` pin what the shared answer is.
    #[test]
    fn omega_rows_from_input_built_field_by_field() {
        use EtaParamType::*;
        let by_name = |n: &str| match n {
            "eta_LN" => Some(LogNormal),
            "eta_ADD" => Some(Additive),
            "eta_LGT" => Some(Logit),
            "eta_LP" => Some(LogitProbability),
            "eta_C" => Some(Custom),
            _ => None,
        };
        let linked = |n: &str| {
            let (name, value, transform) = match n {
                "eta_ADD" => ("TVV", 62.5, ThetaTransform::Identity),
                "eta_LGT" => ("TH_LGT", 0.4, ThetaTransform::Logit),
                "eta_LP" => ("TH_LP", 0.7, ThetaTransform::LogitProbability),
                _ => return None,
            };
            Some(EtaLinkedTheta { name: name.into(), value, transform: Some(transform) })
        };
        let mut options = Vec::new();
        for type_tag in [false, true] {
            for typical_value_spread in [false, true] {
                for init_as_sd in [false, true] {
                    options.push(OmegaRowsOptions { type_tag, typical_value_spread, init_as_sd });
                }
            }
        }
        let mut cells = 0;
        for block in [false, true] {
            for fix in [false, true] {
                for se in [false, true] {
                    for status in [
                        CovarianceStatus::Computed,
                        CovarianceStatus::NotRequested,
                        CovarianceStatus::Failed,
                        CovarianceStatus::SirFallback,
                    ] {
                        let cell = format!("block={block} fix={fix} se={se} {status:?}");
                        let r = omega_rows_result(block, fix, se, status.clone());
                        let omega = r.omega.clone();
                        let names = r.eta_names.clone();
                        let fixed = r.omega_fixed.clone();
                        let se_omega = r.se_omega.clone();
                        let init_sd = r.omega_init_as_sd.clone();
                        let input = OmegaRowsInput {
                            omega: &omega,
                            eta_names: &names,
                            omega_fixed: &fixed,
                            se_omega: se_omega.as_deref(),
                            eta_param_types: (0..omega.nrows())
                                .map(|i| names.get(i).and_then(|n| by_name(n)))
                                .collect(),
                            omega_init_as_sd: &init_sd,
                            eta_linked_thetas: (0..omega.nrows())
                                .map(|i| names.get(i).and_then(|n| linked(n)))
                                .collect(),
                            covariance_status: status,
                            eta_distribution_notes: Vec::new(),
                        };
                        let via_result = OmegaRowsInput::from_result(&r);
                        assert_eq!(via_result.eta_param_types, input.eta_param_types, "{cell}");
                        assert_eq!(via_result.eta_linked_thetas, input.eta_linked_thetas, "{cell}");
                        for &opts in &options {
                            let by_hand = format_omega_rows_from(&input, opts);
                            assert_eq!(
                                format_omega_rows_from(&via_result, opts),
                                by_hand,
                                "from_result {cell} {opts:?}"
                            );
                            assert_eq!(by_hand.lines().count(), 6, "{cell}:\n{by_hand}");
                            if opts == OmegaRowsOptions::default() {
                                assert_eq!(by_hand, format_omega_rows(&r), "console {cell}");
                            }
                        }
                        cells += 1;
                    }
                }
            }
        }
        assert_eq!(cells, 32);
    }

    /// #1884 review finding 1: ferx-r's OMEGA-row extras, each behind its own
    /// `OmegaRowsOptions` flag, frozen against values computed outside the
    /// engine (Python: additive `√156.036966 / 62.5 · 100 = 20.0`; logit
    /// `inv_logit(0.4 ∓ √0.5) = [0.424, 0.752]`; probability-scale θ
    /// `inv_logit(logit(0.7) ∓ √0.3) = [0.574, 0.801]`). All three flags on a
    /// computed block-Ω fit, then on a failed one — the spread clause is part
    /// of the note and goes with it (#1698), while the tag and the SD-init
    /// mark stay. Each flag alone changes only its own part of a row, so
    /// deleting one flag's code reddens the cell naming it.
    #[test]
    fn omega_rows_extras_render_as_frozen() {
        let all = OmegaRowsOptions { type_tag: true, typical_value_spread: true, init_as_sd: true };
        let rows = |r: &FitResult, o| format_omega_rows_from(&OmegaRowsInput::from_result(r), o);

        let computed = omega_rows_result(true, false, true, CovarianceStatus::Computed);
        assert_eq!(
            rows(&computed, all),
            "  eta_LN               [log-normal] = 0.200000  (CV% = 47.1)  SE = 0.001000  \
             [initial specified as SD]\n  \
             eta_ADD              [additive]   = 156.036966  \
             (SD = 12.4915, +/-1 SD = [50.0085, 74.9915] at TVV = 62.5000)  SE = 0.007000\n  \
             eta_LGT              [logit]      = 0.500000  \
             (SD = 0.7071, logit scale, +/-1 SD = [0.424, 0.752])  SE = 0.012000\n  \
             eta_LP               [logit]      = 0.300000  \
             (SD = 0.5477, logit scale, +/-1 SD = [0.574, 0.801])  SE = 0.016000\n  \
             eta_C                [custom]     = 0.400000  SE = 0.019000\n  \
             ETA                               = 2.370000  (CV% = 311.4)  SE = 0.021000\n"
        );

        let failed = omega_rows_result(false, true, true, CovarianceStatus::Failed);
        assert_eq!(
            rows(&failed, all),
            "  eta_LN               [log-normal] = 0.200000  SE = 0.001000  \
             [initial specified as SD]\n  \
             eta_ADD [FIX]        [additive]   = 156.036966  SE = ---\n  \
             eta_LGT              [logit]      = 0.500000  SE = 0.003000\n  \
             eta_LP               [logit]      = 0.300000  SE = 0.004000\n  \
             eta_C                [custom]     = 0.400000  SE = 0.005000\n  \
             ETA                               = 2.370000  SE = 0.006000\n"
        );

        // One flag at a time, against the default rows.
        let default = rows(&computed, OmegaRowsOptions::default());
        let only = |o: OmegaRowsOptions| rows(&computed, o);
        assert_eq!(
            only(OmegaRowsOptions { init_as_sd: true, ..Default::default() }),
            default.replacen("SE = 0.001000\n", "SE = 0.001000  [initial specified as SD]\n", 1),
            "init_as_sd alone"
        );
        assert_eq!(
            only(OmegaRowsOptions { typical_value_spread: true, ..Default::default() }),
            default
                .replace(
                    "(SD = 12.4915)",
                    "(SD = 12.4915, +/-1 SD = [50.0085, 74.9915] at TVV = 62.5000)"
                )
                .replace(
                    "(SD = 0.7071, logit scale)",
                    "(SD = 0.7071, logit scale, +/-1 SD = [0.424, 0.752])"
                )
                .replace(
                    "(SD = 0.5477, logit scale)",
                    "(SD = 0.5477, logit scale, +/-1 SD = [0.574, 0.801])"
                ),
            "typical_value_spread alone"
        );
        let tagged = only(OmegaRowsOptions { type_tag: true, ..Default::default() });
        // The tag is a 13-character insertion (" " + 12-wide column) after the
        // 22-character label column; cutting it out must give the default.
        let untag = |s: &str| -> String {
            s.lines().map(|l| format!("{}{}\n", &l[..22], &l[35..])).collect()
        };
        assert_eq!(untag(&tagged), default, "type_tag alone:\n{tagged}");
        assert!(tagged.contains("eta_ADD              [additive]   = "), "{tagged}");
    }

    /// #1884 extras: the spread clause's edge cases on `typical_value_clause`
    /// directly, and `eta_linked_theta`'s by-name rule. Additive (#3250): the
    /// `+/-1 SD = [θ − SD, θ + SD]` range for every finite θ — positive, at 0,
    /// tiny, negative — where the old `CV% = SD/θ·100` grew without limit as θ
    /// neared 0; a non-finite θ adds nothing. Logit: the θ's transform decides
    /// the scale and wins over the ETA's type; an unknown transform falls back
    /// to the ETA's type, both ways (the pair straddles that gate); a
    /// probability-scale θ outside (0, 1) adds nothing. Log-normal and custom
    /// add nothing.
    #[test]
    fn omega_rows_typical_value_clause_edges() {
        use EtaParamType::*;
        let th = |value, transform| EtaLinkedTheta { name: "TH".into(), value, transform };
        let id = Some(ThetaTransform::Identity);
        let add = |value: f64| typical_value_clause(Some(Additive), 0.25, &th(value, id));
        // SD = 0.5, so the range is [θ − 0.5, θ + 0.5].
        let range = [
            (5.0, ", +/-1 SD = [4.5000, 5.5000] at TH = 5.0000"),
            (0.7, ", +/-1 SD = [0.2000, 1.2000] at TH = 0.7000"),
            (-4.13, ", +/-1 SD = [-4.6300, -3.6300] at TH = -4.1300"),
            // θ at a 0 lower bound, and a tiny θ with no known bound: the CV% was
            // unbounded (5.00e13 at 1e-12); the range is not.
            (0.0, ", +/-1 SD = [-0.5000, 0.5000] at TH = 0.0000"),
            (1e-12, ", +/-1 SD = [-0.5000, 0.5000] at TH = 0.0000"),
        ];
        for (value, want) in range {
            assert_eq!(add(value).as_deref(), Some(want), "θ = {value}");
        }
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(add(value), None, "θ = {value}");
        }
        // A zero variance: a zero-width range, not a sentinel.
        assert_eq!(
            typical_value_clause(Some(Additive), 0.0, &th(2.0, id)).as_deref(),
            Some(", +/-1 SD = [2.0000, 2.0000] at TH = 2.0000")
        );
        let as_logit = Some(", +/-1 SD = [0.538, 0.777]");
        let as_prob = Some(", +/-1 SD = [0.574, 0.801]");
        for (t, tf, want) in [
            (LogitProbability, None, as_prob),
            (Logit, None, as_logit),
            (LogitProbability, Some(ThetaTransform::Logit), as_logit),
            (Logit, Some(ThetaTransform::LogitProbability), as_prob),
        ] {
            assert_eq!(
                typical_value_clause(Some(t), 0.3, &th(0.7, tf)).as_deref(),
                want,
                "{t:?} {tf:?}"
            );
        }
        assert_eq!(
            typical_value_clause(
                Some(LogitProbability),
                0.3,
                &th(1.5, Some(ThetaTransform::LogitProbability))
            ),
            None
        );
        for t in [Some(LogNormal), Some(Custom), None] {
            assert_eq!(typical_value_clause(t, 0.3, &th(0.7, id)), None, "{t:?}");
        }

        // By name: the fixture's links resolve with value and transform; an ETA
        // whose two uses link different θs, or that links a θ not in
        // `theta_names`, or has no entry, gets none.
        let mut r = omega_rows_result(false, false, false, CovarianceStatus::Computed);
        assert_eq!(
            eta_linked_theta(&r, "eta_LP"),
            Some(EtaLinkedTheta {
                name: "TH_LP".into(),
                value: 0.7,
                transform: Some(ThetaTransform::LogitProbability),
            })
        );
        let info = |n: &str, th: &str| EtaParamInfo {
            eta_name: n.into(),
            param_type: Additive,
            linked_theta: Some(th.into()),
            individual_param_name: "Q".into(),
            distribution: None,
        };
        r.eta_param_info.push(info("eta_ADD", "TVV"));
        assert_eq!(eta_linked_theta(&r, "eta_ADD").map(|t| t.value), Some(62.5));
        r.eta_param_info.push(info("eta_ADD", "TVCL"));
        assert_eq!(eta_linked_theta(&r, "eta_ADD"), None);
        r.eta_param_info.push(info("eta_C", "NOT_A_THETA"));
        assert_eq!(eta_linked_theta(&r, "eta_C"), None);
        assert_eq!(eta_linked_theta(&r, "ETA"), None);
        assert_eq!(eta_linked_theta(&r, "eta_LN"), None);
    }

    /// #1859: a short or empty slice reads as the field's default for the
    /// missing ETAs — `ETA`, not fixed, `SE = N/A`, unknown type (log-normal
    /// CV%), no SD-init mark, no linked θ — and a zero-row Ω prints nothing, on
    /// the console and in a fixed-effects-only (`n_eta = 0`) summary, which has
    /// no OMEGA section.
    #[test]
    fn omega_rows_from_short_slices_and_no_omega() {
        let omega = DMatrix::from_row_slice(2, 2, &[0.2, 0.0, 0.0, 0.5]);
        let input = OmegaRowsInput {
            omega: &omega,
            eta_names: &[],
            omega_fixed: &[],
            se_omega: Some(&[0.01]),
            eta_param_types: vec![Some(EtaParamType::Additive)],
            omega_init_as_sd: &[],
            eta_linked_thetas: Vec::new(),
            covariance_status: CovarianceStatus::Computed,
            eta_distribution_notes: Vec::new(),
        };
        let want = "  ETA                  = 0.200000  (SD = 0.4472)  SE = 0.010000\n  \
                    ETA                  = 0.500000  (CV% = 80.5)  SE = N/A\n";
        assert_eq!(format_omega_rows_from(&input, OmegaRowsOptions::default()), want);
        let spread_and_sd =
            OmegaRowsOptions { typical_value_spread: true, init_as_sd: true, ..Default::default() };
        assert_eq!(format_omega_rows_from(&input, spread_and_sd), want);

        let mut none = crate::types::test_helpers::minimal_fit_result();
        none.omega = DMatrix::zeros(0, 0);
        none.eta_names.clear();
        none.omega_fixed.clear();
        none.se_omega = None;
        assert_eq!(format_omega_rows(&none), "");
        let view = OmegaRowsInput::from_result(&none);
        assert!(view.eta_param_types.is_empty() && view.eta_linked_thetas.is_empty());
        assert!(!format_summary(&none).contains("--- OMEGA ---"));
    }

    /// #1884 review finding 2: a SIGMA fixture spanning every input the rows
    /// read — proportional (CV% = σ·100) and additive, a FIX entry, a fourth σ
    /// with no name (prints `EPS`) and no type, and `se_sigma` absent, short
    /// (the last σ reads `N/A`) or full.
    fn sigma_rows_result(fix: bool, se: Option<usize>) -> FitResult {
        let mut r = crate::types::test_helpers::minimal_fit_result();
        r.sigma = vec![0.15, 0.8, 0.05, 1.2];
        r.sigma_names = ["EPS_PROP", "EPS_ADD", "EPS_P2"].map(String::from).to_vec();
        r.sigma_types = vec![SigmaType::Proportional, SigmaType::Additive, SigmaType::Proportional];
        r.sigma_fixed = vec![false, false, fix, false];
        r.se_sigma = se.map(|n| (1..=n).map(|k| k as f64 / 100.0).collect());
        r
    }

    /// #3236: `format_sigma_row` with every option on reproduces ferx-r's own
    /// SIGMA rows, so the wrapper can print the engine's row (and its CV%) instead
    /// of computing one. The first five strings are the output of ferx-r's
    /// `.ferx_sigma_row()` at ferx-r `4d0c374`, run under Rscript: proportional,
    /// fixed additive, unknown type, an `(sd)` init, a width-20 override. The
    /// sixth is the LTBS row R gets wrong (no CV%): the engine adds the exact
    /// log-normal one. Each option is straddled (off drops exactly its part), so
    /// a stuck option reddens one row. Default options are pinned by
    /// `sigma_rows_match_frozen_rows`.
    #[test]
    fn sigma_row_reproduces_ferx_r_layout() {
        use SigmaType::*;
        let r_opts = |name_width| SigmaRowsOptions {
            type_tag: true,
            variance: true,
            additive_sd: true,
            init_as_sd: true,
            name_width,
        };
        let row = |name, value, sigma_type, fixed, se, init_as_sd| SigmaRow {
            name,
            value,
            sigma_type,
            log_scale: false,
            magnitude: false,
            fixed,
            se,
            init_as_sd,
        };
        let cases = [
            (
                row("EPS_PROP", 0.15, Some(Proportional), false, Some(0.01), false),
                16,
                "  EPS_PROP         [proportional] = 0.150000  (var = 0.022500, CV% = 15.0)  SE = 0.010000\n",
            ),
            (
                row("EPS_ADD", 0.8, Some(Additive), true, None, false),
                16,
                "  EPS_ADD [FIX]    [additive]     = 0.800000  (SD = 0.8000, var = 0.640000)  SE = ---\n",
            ),
            (
                row("EPS_X", 1.2, None, false, None, false),
                16,
                "  EPS_X            = 1.200000  (var = 1.440000)  SE = N/A\n",
            ),
            (
                row("PROP_SD", 0.1, Some(Proportional), false, Some(0.02), true),
                16,
                "  PROP_SD          [proportional] = 0.100000  (var = 0.010000, CV% = 10.0)  SE = 0.020000  [initial specified as SD]\n",
            ),
            (
                row("add (class 2)", 0.7, Some(Additive), false, Some(0.035), false),
                20,
                "  add (class 2)        [additive]     = 0.700000  (SD = 0.7000, var = 0.490000)  SE = 0.035000\n",
            ),
            (
                SigmaRow { log_scale: true, ..row("S", 0.5, Some(Additive), false, None, false) },
                16,
                "  S                [additive]     = 0.500000  (SD = 0.5000, var = 0.250000, CV% = 53.3)  SE = N/A\n",
            ),
        ];
        for (r, width, want) in &cases {
            assert_eq!(format_sigma_row(r, r_opts(*width)), *want);
        }
        // Each option off removes exactly its own part.
        let (prop, add, sd) = (&cases[0].0, &cases[1].0, &cases[3].0);
        let off = |f: fn(&mut SigmaRowsOptions)| {
            let mut o = r_opts(16);
            f(&mut o);
            o
        };
        assert_eq!(
            format_sigma_row(prop, off(|o| o.type_tag = false)),
            "  EPS_PROP         = 0.150000  (var = 0.022500, CV% = 15.0)  SE = 0.010000\n"
        );
        assert_eq!(
            format_sigma_row(prop, off(|o| o.variance = false)),
            "  EPS_PROP         [proportional] = 0.150000  (CV% = 15.0)  SE = 0.010000\n"
        );
        assert_eq!(
            format_sigma_row(add, off(|o| o.additive_sd = false)),
            "  EPS_ADD [FIX]    [additive]     = 0.800000  (var = 0.640000)  SE = ---\n"
        );
        assert_eq!(
            format_sigma_row(sd, off(|o| o.init_as_sd = false)),
            "  PROP_SD          [proportional] = 0.100000  (var = 0.010000, CV% = 10.0)  SE = 0.020000\n"
        );
    }

    /// #1884 review finding 2: the SIGMA rows, frozen from what
    /// `format_summary` printed **before** its loop became a call to the shared
    /// `format_sigma_rows` (captured at `bb1f72f0`, 16-wide), re-padded to the
    /// console's 20 — the one difference between the two old copies. Asserted
    /// on the shared rows and on the summary, which now prints them verbatim
    /// (the console's `eprint!` cannot be captured; it prints the same string).
    #[test]
    fn sigma_rows_match_frozen_rows() {
        let row = |label: &str, rest: &str| format!("  {label:<20} = {rest}\n");
        let cells = [
            ((false, Some(4)), ["0.010000", "0.020000", "0.030000", "0.040000"]),
            ((true, Some(3)), ["0.010000", "0.020000", "---", "N/A"]),
            ((false, None), ["N/A"; 4]),
        ];
        for ((fix, se), s) in cells {
            let want = [
                row("EPS_PROP", &format!("0.150000  (CV% = 15.0)  SE = {}", s[0])),
                row("EPS_ADD", &format!("0.800000  SE = {}", s[1])),
                row(
                    if fix { "EPS_P2 [FIX]" } else { "EPS_P2" },
                    &format!("0.050000  (CV% = 5.0)  SE = {}", s[2]),
                ),
                row("EPS", &format!("1.200000  SE = {}", s[3])),
            ]
            .concat();
            let r = sigma_rows_result(fix, se);
            assert_eq!(format_sigma_rows(&r), want, "fix={fix} se={se:?}");
            let summary = format_summary(&r);
            assert!(
                summary.contains(&format!("--- SIGMA (proportional) ---\n{want}")),
                "summary fix={fix} se={se:?}:\n{summary}"
            );
        }
    }

    /// #2225: a non-finite SE in an otherwise present `se_*` vector prints
    /// `N/A`, the same as a missing one — never `NaN`/`inf` — in every console
    /// row block (KAPPA, OMEGA, SIGMA, THETA; THETA's %RSE column too). Each
    /// block carries a finite neighbour that must still print its value, so a
    /// fix that blanked the whole vector would fail.
    #[test]
    fn non_finite_se_prints_na_in_every_row_block() {
        // KAPPA: the ferx-r#546 shape, `se_kappa = c(0.01, NA)`, plus +inf.
        let iov = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![0.09, 0.04, 0.25]));
        let names = ["KA", "KB", "KC"].map(String::from).to_vec();
        let se = [0.01, f64::NAN, f64::INFINITY];
        let input = KappaRowsInput {
            omega_iov: &iov,
            kappa_names: &names,
            kappa_fixed: &[],
            se_kappa: Some(&se),
            kappa_param_types: &[],
            kappa_distribution_notes: Vec::new(),
            kappa_weights: &[],
            kappa_weight_typical: &[],
            kappa_levels: &[],
            covariance_status: CovarianceStatus::Computed,
        };
        let rows = format_kappa_rows_from(&input, KappaRowsOptions::default());
        let ses: Vec<&str> = rows.lines().map(|l| l.rsplit("SE = ").next().unwrap()).collect();
        assert_eq!(ses, ["0.010000", "N/A", "N/A"], "kappa:\n{rows}");

        // OMEGA: diagonal Ω, the first ETA's SE NaN, the second +inf.
        let mut r = omega_rows_result(false, false, true, CovarianceStatus::Computed);
        let se_omega = r.se_omega.as_mut().unwrap();
        se_omega[0] = f64::NAN;
        se_omega[1] = f64::INFINITY;
        let rows = format_omega_rows(&r);
        let ses: Vec<&str> = rows
            .lines()
            .map(|l| l.rsplit("SE = ").next().unwrap().split_whitespace().next().unwrap())
            .collect();
        assert_eq!(
            ses,
            ["N/A", "N/A", "0.003000", "0.004000", "0.005000", "0.006000"],
            "omega:\n{rows}"
        );

        // THETA (the summary's table): a NaN SE blanks SE and %RSE alike.
        r.se_theta = Some(vec![0.5, f64::NAN, 0.05, f64::NEG_INFINITY]);
        let summary = format_summary(&r);
        let theta_row = |label: &str, est: f64, se: &str, rse: &str| {
            format!("  {:<16} {:>12.6} {:>12} {:>8}\n", label, est, se, rse)
        };
        for want in [
            theta_row("TVCL", 5.0, "0.500000", "10.0"),
            theta_row("TVV", 62.5, "N/A", "N/A"),
            theta_row("TH_LP", 0.7, "N/A", "N/A"),
        ] {
            assert!(summary.contains(&want), "want {want:?} in:\n{summary}");
        }

        // SIGMA: the second σ's SE NaN, the fourth -inf.
        let mut r = sigma_rows_result(false, Some(4));
        r.se_sigma = Some(vec![0.01, f64::NAN, 0.03, f64::NEG_INFINITY]);
        let rows = format_sigma_rows(&r);
        let ses: Vec<&str> = rows.lines().map(|l| l.rsplit("SE = ").next().unwrap()).collect();
        assert_eq!(ses, ["0.010000", "N/A", "0.030000", "N/A"], "sigma:\n{rows}");

        for text in [format_summary(&r), summary] {
            for bad in ["NaN", "inf"] {
                assert!(!text.contains(bad), "{bad} printed:\n{text}");
            }
        }
    }
}

#[cfg(test)]
#[path = "output_mixture_override_tests.rs"]
mod mixture_override_tests;

/// `yaml` without its `estimates:` block (#2911): the header and every indented line
/// under it. For tests pinning the top-level estimate sections by counting a key across
/// the whole file — the block repeats those sections, and `output_estimates_tests` pins
/// it field for field against them.
#[cfg(any(test, feature = "test-support"))]
pub fn top_level_yaml(yaml: &str) -> String {
    let mut out = String::new();
    let mut skipping = false;
    for line in yaml.split_inclusive('\n') {
        if !line.starts_with(' ') && !line.trim().is_empty() {
            skipping = line == "estimates:\n";
        }
        if !skipping {
            out.push_str(line);
        }
    }
    out
}

pub use crate::types::estimates_json::listed_theta_indices;

#[cfg(test)]
use crate::types::estimates_json::{yaml_flow_name, yaml_flow_names, yaml_name};
#[cfg(test)]
#[path = "output_estimates_tests.rs"]
mod estimates_tests;
