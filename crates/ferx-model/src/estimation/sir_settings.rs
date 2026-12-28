//! SIR's settings, its per-draw diagnostics record and its percentile interval. Below the estimators so `types` and the level
//! binding can name them (#3041).
use crate::cold_sort::ColdSort;
use crate::types::*;

/// Every [`FitOptions`] setting that changes a SIR result, as one SIR run used
/// it (#1758). Carried on [`FitResult::sir_settings`] so a later
/// `run_sir` on that fit re-scores under the same settings by
/// default, and so a reader can tell which scale, degrees of freedom and seed
/// produced the reported intervals.
///
/// Recorded inside `run_sir_core` from the options it scored with, never by a
/// caller, so the record cannot disagree with the draws.
///
/// `method` and `interaction` are not here: they already ride on the
/// [`FitResult`] (`method`, `interaction`), and which of them SIR scores is
/// `run_sir`'s business (#1710).
///
/// `Default` is `SirSettings::from_options(&FitOptions::default())`, the
/// settings of a SIR run that changed nothing.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SirSettings {
    /// `sir_samples`: proposal draws.
    pub samples: usize,
    /// `sir_resamples`: draws kept by the resampling step.
    pub resamples: usize,
    /// The seed the draws used, resolved: `sir_seed`, or the built-in default
    /// when that was unset. So the run is reproducible from this field alone.
    pub seed: u64,
    /// `sir_df`: Student-t proposal degrees of freedom.
    pub df: f64,
    /// `sir_scale`: the scale SIR's flat prior is flat on (#1723).
    pub scale: SirScale,
    /// `sir_keep_samples`: whether the resampled vectors were retained.
    pub keep_samples: bool,
    /// `sir_keep_diagnostics`: whether the per-draw record was retained (#3540).
    /// Absent in records written before #3540, which kept none, so it reads as
    /// `false` there although the option now defaults to `true`.
    #[serde(default)]
    pub keep_diagnostics: bool,
    /// The inner-loop and ODE settings each draw's EBE re-solve and objective ran
    /// under (#426). The same record a fit carries on
    /// [`FitResult::scoring_settings`](crate::types::FitResult::scoring_settings), taken here
    /// from the options SIR was handed. `inner_restarts` is recorded for completeness:
    /// the draws are warm-started and run no inner multi-start.
    pub scoring: crate::estimation::population_check::ScoringSettings,
}

impl SirSettings {
    /// The settings a SIR run under `options` uses: each field copied, the seed
    /// resolved to the built-in default when `options.sir_seed` is `None`.
    pub fn from_options(options: &FitOptions) -> Self {
        Self {
            samples: options.sir_samples,
            resamples: options.sir_resamples,
            seed: options.sir_seed.unwrap_or(DEFAULT_SIR_SEED),
            df: options.sir_df,
            scale: options.sir_scale,
            keep_samples: options.sir_keep_samples,
            keep_diagnostics: options.sir_keep_diagnostics,
            scoring: crate::estimation::population_check::ScoringSettings::from_options(options),
        }
    }

    /// The first field outside the `[fit_options]` domain, if any (#1770): `df`, then the
    /// scoring half. Fields are named as the record names them (`df`, not `sir_df`).
    pub(crate) fn check_domain(
        &self,
    ) -> Result<(), crate::estimation::population_check::OutOfDomain> {
        crate::estimation::population_check::sir_df_in_domain("df", self.df)?;
        self.scoring.check_domain()
    }
}

/// What became of one SIR proposal draw (#3540): scored, or the check that
/// rejected it before it could earn a weight. A rejected draw has weight 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SirDrawOutcome {
    /// Scored: a finite OFV, and a log-weight from it.
    Accepted,
    /// A packed coordinate fell outside its bound; `index` is the first such
    /// packed index (a column of [`SirDiagnostics::draws_packed`]).
    OutOfBounds {
        /// The first packed index outside its bound.
        index: usize,
    },
    /// In bounds, but a non-finite θ, or a non-positive σ / Ω / κ variance.
    InadmissibleValues,
    /// Scored, but the OFV was not finite.
    NonFiniteOfv,
    /// A subject was rejected at its inner start even when re-solved cold, so
    /// the draw has no score (#2382).
    StartRejected,
    /// The fit was cancelled before the draw was scored.
    Cancelled,
}

/// The per-draw record of one SIR run (#3540), kept under
/// `sir_keep_diagnostics = true` (the default): what a delta-OFV curve, a proposal-versus-resample
/// comparison, a weight-concentration or a resampling-proportion diagnostic is
/// drawn from.
///
/// Every per-draw vector has one entry per proposal draw `k = 0..samples`, in draw
/// order. The target SIR weighs against is flat on the `sir_scale` the run used
/// (`SirSettings::scale`), times any declared prior.
///
/// ferx resamples **with replacement** (proportional to the weights), so a draw
/// can appear in `resampled_indices` more than once; a without-replacement
/// "sample exhaustion" diagnostic has no direct analogue.
///
/// On the wire every float round-trips exactly: `NaN` is `null`, `±∞` the strings
/// `"inf"` / `"-inf"`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SirDiagnostics {
    /// The OFV at the estimates every `dofv` is relative to: the data OFV plus the
    /// prior penalty (none without a prior).
    #[serde(with = "crate::io::serde_nan::scalar")]
    pub ofv_hat: f64,
    /// One descriptor per packed column, in pack order (#1863): column `j` of every
    /// `draws_packed` entry is `columns[j]`, which names it and says how to
    /// back-transform it.
    pub columns: Vec<crate::estimation::parameterization::PackedColumn>,
    /// Each proposal draw on the packed scale (`pack_params` layout), FIX-ed
    /// coordinates at their estimate. A rejected draw can hold `+∞` (a logit θ
    /// drawn past its limit maps there, and is then out of bounds).
    #[serde(with = "crate::io::serde_nan::exact_vec_vec")]
    pub draws_packed: Vec<Vec<f64>>,
    /// `ofv_k − ofv_hat`, the prior penalty included on both sides: exactly the
    /// ΔOFV the weight scores. `NaN` for every draw that was not `accepted`.
    #[serde(with = "crate::io::serde_nan::exact_vec")]
    pub dofv: Vec<f64>,
    /// `log q_k − log q̂`: the proposal's log density at the draw relative to its
    /// centre (on the proposal's own scale). Defined for every draw.
    #[serde(with = "crate::io::serde_nan::exact_vec")]
    pub log_proposal_density: Vec<f64>,
    /// The log-Jacobian term of the weight, relative to the estimate: the
    /// logit-θ draw-scale term, plus the natural-scale term under
    /// `sir_scale = natural`. `0` when neither applies. Defined for every draw inside
    /// the box with admissible values; `NaN` for one that is not (outcome
    /// `out_of_bounds` or `inadmissible_values`) and for a `cancelled` draw.
    #[serde(with = "crate::io::serde_nan::exact_vec")]
    pub log_jacobian: Vec<f64>,
    /// The unnormalised log importance weight,
    /// `−dofv/2 + log_jacobian − log_proposal_density`; `−∞` for a draw that was
    /// not accepted. Normalising `exp(log_weight − max)` gives the weights the
    /// resampling and the ESS used.
    #[serde(with = "crate::io::serde_nan::exact_vec")]
    pub log_weight: Vec<f64>,
    /// What became of each draw.
    pub outcome: Vec<SirDrawOutcome>,
    /// The proposal draw each resample came from, in resampling order
    /// (`sir_resamples` entries): with-replacement multiplicity and order are both
    /// recoverable, and `draws_packed[resampled_indices[i]]` is
    /// `sir_resamples_packed[i]` when both are kept.
    pub resampled_indices: Vec<usize>,
}

/// The 95% interval SIR reports: the 2.5th and 97.5th percentiles of `values`
/// under Hyndman–Fan type 7 (#1864), the default of R's `quantile()`, numpy's
/// `quantile` and Julia's `Statistics.quantile`, so a consumer recomputes it
/// from the resamples with any of them. `(NaN, NaN)` for an empty sample.
pub fn percentile_ci(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let mut sorted = values.to_vec();
    sorted.cold_sort_by(&|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    (quantile_type7(&sorted, 0.025), quantile_type7(&sorted, 0.975))
}

/// Hyndman–Fan type 7 quantile of an ascending, non-empty sample: with
/// `h = (n − 1)·p`, `(1 − g)·x[⌊h⌋] + g·x[⌊h⌋ + 1]` (0-based, `g = h − ⌊h⌋`),
/// R's own arithmetic, which skips the blend when `g = 0`. Between equal values it is skipped too: its
/// rounding could put the interval's lower end above its upper one.
fn quantile_type7(sorted: &[f64], p: f64) -> f64 {
    let h = (sorted.len() - 1) as f64 * p;
    let lo = h.floor() as usize;
    let g = h - lo as f64;
    if g == 0.0 || sorted[lo] == sorted[lo + 1] {
        return sorted[lo];
    }
    (1.0 - g) * sorted[lo] + g * sorted[lo + 1]
}

/// The SIR seed when `sir_seed` is unset.
pub const DEFAULT_SIR_SEED: u64 = 12345;

impl Default for SirSettings {
    fn default() -> Self {
        Self::from_options(&FitOptions::default())
    }
}
