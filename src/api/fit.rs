//! Extracted verbatim from `api/mod.rs` (production peel). See the module-
//! doc / Key Modules table for the split rationale.
use super::*;
use crate::diagnostics::{first_error, EngineError};
use crate::estimation::inner_optimizer::EbeVariance;
use crate::estimation::outer_optimizer::optimize_population;
use crate::estimation::parameterization::theta_packs_log;
use crate::estimation::saem;
use crate::estimation::{jump_classes, normal_scores};
use crate::pk;
use ferx_model::dist::{Distribution, StandardNormal};
#[allow(unused_imports)]
use ferx_model::internal::*;
use ferx_model::math::PortableMath;
use nalgebra::{DMatrix, DVector};
use rand::SeedableRng;
use std::time::Instant;

/// Where a run's optimizer trace is written when `FitOptions::optimizer_trace`
/// is set.
///
/// Unique per call, not merely per process-second. The path used to be
/// `/tmp/ferx_trace_{pid}_{unix_seconds}.csv`, which two `fit()` calls in the
/// same process and the same wall-clock second share — and the second one
/// truncates the first, so a caller fitting several models (or a test running
/// two fits back to back) silently lost a trace and read the wrong run's rows.
/// The nanosecond field plus a monotonic counter make each call's path its own,
/// and the counter is what covers a clock with coarse sub-second resolution.
fn trace_file_path() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    let (secs, nanos) = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| (d.as_secs(), d.subsec_nanos()))
        .unwrap_or((0, 0));
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    format!("/tmp/ferx_trace_{pid}_{secs}_{nanos:09}_{seq}.csv")
}

/// Build the `FitResult.neural_networks` summary from the compiled model's
/// `[covariate_nn]` blocks. Empty when no NN blocks are present, so output
/// writers can always iterate `result.neural_networks` without branching.
#[cfg(feature = "nn")]
fn build_neural_network_infos(model: &CompiledModel) -> Vec<NeuralNetworkInfo> {
    use crate::nn::CovariateMapper;
    model
        .covariate_nns
        .iter()
        .map(|nn| NeuralNetworkInfo {
            name: nn.name.clone(),
            shape: nn.mapper.mlp().layer_sizes().to_vec(),
            hidden_activation: nn.mapper.mlp().hidden_activation().as_str().to_string(),
            output_activation: nn.mapper.mlp().output_activation().as_str().to_string(),
            n_weights: nn.mapper.n_weights(),
            weights_offset: nn.weights_offset,
            input_names: nn.mapper.input_names().to_vec(),
            output_names: nn.mapper.output_names().to_vec(),
            input_center: nn.mapper.input_center().to_vec(),
            input_scale: nn.mapper.input_scale().to_vec(),
        })
        .collect()
}

/// The `[derived] compartments[i]` warnings for subjects whose individual parameters
/// vary along their timeline — `W_DERIVED_CMT_TV_ANALYTICAL` and `W_DERIVED_CMT_TV_ODE`,
/// at most one of each.
///
/// Each subject is classified on the engine that serves it at the fitted `(θ, η̂)`
/// ([`pk::effective_model_for_eval`], the same call `compute_predictions_with_states`
/// makes). A closed-form transit/IG subject rerouted to its ODE twin gets the twin's exact
/// states mapped into the closed form's layout (#3179), so it warns about nothing. IOV
/// subjects (non-empty κ) are skipped: their states are empty for a different reason,
/// `W_DERIVED_CMT_IOV_UNSUPPORTED`.
///
/// | engine | TV covariate or `TIME`-reading individual params | states | warning |
/// |---|---|---|---|
/// | analytical | neither | superposition, exact | — |
/// | analytical | either or both | empty → NaN | `_TV_ANALYTICAL` |
/// | ODE | neither (a reset, or an `[odes]` RHS reading time, keeps one snapshot) | exact | — |
/// | ODE | either or both | disposition frozen at the first observation | `_TV_ODE` |
/// | ODE twin of a closed-form transit/IG | any | the twin's, exact, mapped | — |
///
/// The analytical row's `TIME` column asks [`pk::model_uses_time_anywhere`], the
/// predicate its state routing asks; the ODE row's asks
/// [`pk::ode_cmt_states_approximate`]. Each message names the cause(s) present among
/// its own subjects, so a fit with only a `TIME`-reading model is not told about
/// covariates it does not have.
pub(crate) fn derived_cmt_time_varying_warnings(
    model: &CompiledModel, population: &Population, theta: &[f64], eta_hats: &[DVector<f64>],
    kappas: &[Vec<DVector<f64>>],
) -> Vec<String> {
    // (any subject with a TV covariate, any subject on a TIME-reading model), per engine.
    let mut analytical = (false, false);
    let mut ode = (false, false);
    for (i, subject) in population.subjects.iter().enumerate() {
        if kappas.get(i).is_some_and(|k| !k.is_empty()) {
            continue;
        }
        let eta = eta_hats.get(i).map_or(&[][..], |e| e.as_slice());
        let m = pk::effective_model_for_eval(model, subject, theta, eta);
        if model.ode_spec.is_none() && m.ode_spec.is_some() {
            continue;
        }
        let (slot, tv_cov, time) = if m.ode_spec.is_some() {
            if !pk::ode_cmt_states_approximate(m, subject) {
                continue;
            }
            let tv_cov = subject.has_tv_covariates();
            (&mut ode, tv_cov, pk::model_uses_time_builtin(m))
        } else {
            let (tv_cov, time) = (subject.has_tv_covariates(), pk::model_uses_time_anywhere(m));
            if !(tv_cov || time) {
                continue;
            }
            (&mut analytical, tv_cov, time)
        };
        slot.0 |= tv_cov;
        slot.1 |= time;
    }
    let cause = |(tv_cov, time): (bool, bool)| match (tv_cov, time) {
        (true, true) => "time-varying covariates or individual parameters that read TIME",
        (true, false) => "time-varying covariates",
        _ => "individual parameters that read TIME",
    };
    let mut out = Vec::new();
    if analytical.0 || analytical.1 {
        out.push(format!(
            "W_DERIVED_CMT_TV_ANALYTICAL: analytical model with {} — compartment \
             states are not available for those subjects; [derived] expressions that \
             reference compartments[i] evaluate to NaN for them.",
            cause(analytical)
        ));
    }
    if ode.0 || ode.1 {
        out.push(format!(
            "W_DERIVED_CMT_TV_ODE: ODE model with {} — compartment states for those \
             subjects are approximate (the disposition parameters at the first \
             observation are held for the whole state pass; ipred is exact). Use \
             compartments[i] results with care for those subjects.",
            cause(ode)
        ));
    }
    out
}

#[cfg(test)]
#[path = "tests/phase_release_tests.rs"]
mod phase_release_tests;

#[cfg(test)]
#[path = "tests/dw_autocorrelation_warning_tests.rs"]
mod dw_autocorrelation_warning_tests;

#[cfg(test)]
#[path = "tests/derived_cmt_tv_warning_tests.rs"]
mod derived_cmt_tv_warning_tests;

#[cfg(test)]
#[path = "tests/optimizer_label_tests.rs"]
mod optimizer_label_tests;

#[cfg(test)]
#[path = "tests/joint_warm_start_tests.rs"]
mod joint_warm_start_tests;

#[cfg(test)]
#[path = "tests/floor_escaped_settle_tests.rs"]
mod floor_escaped_settle_tests;

#[cfg(all(test, feature = "nn"))]
#[path = "tests/nn_info_tests.rs"]
mod nn_info_tests;

#[cfg(all(test, feature = "nn"))]
#[path = "tests/nn_regularization_warning_tests.rs"]
mod nn_regularization_warning_tests;

/// High-level fit: model file path + data file path → FitResult
///
/// `data_path` is `None` to rely solely on the model's own `[data]` block
/// (#690); when both are given, `data_path` overrides the model's, with a
/// warning recorded on the result (see [`resolve_data_path`]).
pub fn fit_from_files(
    model_path: &str, data_path: Option<&str>, covariate_columns: Option<&[&str]>,
    options: Option<FitOptions>,
) -> Result<FitResult, EngineError> {
    // Parse the full model so an authoritative `[covariates]` block is visible
    // here (the file's `[fit_options]` are still ignored — the caller's
    // `options` win, preserving historical behaviour).
    //
    // The file is read **once** (#1752): the parse, the binders below, `model_hash`
    // and `model_text` all come from this one read, so an edit to the file while
    // the fit runs cannot bind against a different version than was parsed.
    let crate::io::model_source::ModelSource {
        text: model_text, hash: model_hash, mut parsed, ..
    } = crate::api::run::read_model_source(model_path)?;
    // A `[covariates]` declaration takes precedence over the explicit
    // `covariate_columns` argument; otherwise fall back to the argument (or
    // legacy auto-detect when both are absent).
    let opts = options.unwrap_or_default();
    // The settings the data are read with, recorded on the fit (#1685): the model
    // file's `[data]` renames, `[covariates]` and `[data_selection]`, with the
    // caller's selection clauses merged in. The file's `[fit_options]` are ignored
    // here by design, its `iov_column` included: the occasion column read is the
    // caller's `opts.iov_column` (#832), or none. Its `[data_selection]` is not
    // ignored.
    let mut reader_settings =
        super::run::with_call_selection(ReaderSettings::from_parsed(&parsed), &opts);
    reader_settings.fallback_columns =
        covariate_columns.map(|c| c.iter().map(|s| s.to_string()).collect::<Vec<String>>());
    reader_settings.iov_column = opts.iov_column.clone();
    // The options handed to `fit()` have to carry the merged clauses too, or
    // `CmtConsumer::DataSelectionFilter` is asked about an empty list and withholds
    // `W_CMT_DEFAULTED` on a fit that really was filtered on a compartment the reader
    // invented (#1409 review). Only the selection strings are merged; every other key
    // still comes from the caller.
    let opts = FitOptions {
        ignore_exprs: reader_settings.ignore_exprs.clone(),
        accept_exprs: reader_settings.accept_exprs.clone(),
        ignore_subjects: reader_settings.ignore_subjects.clone(),
        ..opts
    };
    let (data_path, data_path_warning) = resolve_data_path(parsed.data_path.as_deref(), data_path)
        .map_err(crate::entry_refusals::data_path_missing)?;
    let data_path = data_path.as_str();
    // One read of the dataset (#2140): the population and `data_hash` are the same
    // bytes, so a CSV edited while the fit runs is not recorded as the fitted data.
    let (mut population, covariate_table, data_hash) =
        crate::api::run::read_population_hashed_diag(&parsed.model, &reader_settings, data_path)
            .map_err(EngineError::from_diagnostic)?;
    // #1064: bind level blocks against the data before anything reads
    // the parameter vector — the level count, and therefore `n_theta`, is a
    // property of the dataset. Mirrors `run_model_with_data_inits`.
    crate::api::bind_theta_levels(&mut parsed, &model_text, &mut population)?;
    // #1111: resolve any symbolic `[covariate_model]` statistic
    // (`center = median`, `ref = mode`, `levels = auto`) against the same
    // dataset. `assert_covariate_model_bound` names this entry point as one
    // that binds them, so it has to actually do it.
    crate::api::bind_covariate_stats(&mut parsed, &model_text, &population)?;
    let model = parsed.model;
    // No model stamps: `fit` resolves `opts.gradient_method` (#1613) and `opts.bloq_method`
    // (#1824) per call. One options-side pin keeps this entry point's contract — the file's
    // `[fit_options]` are ignored, so a caller with no opinion gets the default `drop`, not the
    // `bloq_method` the parser read off the file onto the model.
    let opts = FitOptions {
        bloq_method: Some(opts.bloq_method.unwrap_or(crate::types::BloqMethod::Drop)),
        ..opts
    };
    let mut result = fit(&model, &population, &model.default_params, &opts)?;
    result.covariate_table = covariate_table;
    if let Some(w) = data_path_warning {
        result.warnings.push(w);
        rebuild_warnings_structured(&mut result);
    }
    // The model's hash and text, and the data's hash, are the reads that were
    // parsed and fitted (#1752, #2140).
    result.model_path = Some(model_path.to_string());
    result.data_path = Some(data_path.to_string());
    result.model_hash = Some(model_hash);
    result.data_hash = Some(data_hash);
    result.model_text = Some(model_text);
    result.reader_settings = Some(reader_settings);
    Ok(result)
}

/// The outer optimizer reported on `FitResult::optimizer`: the one that actually ran.
///
/// For the FOCE/FOCEI path the requested optimizer is resolved through
/// `estimation::outer_optimizer::resolve_outer_optimizer` — the function the outer loop
/// itself dispatches on — and not a second copy of the rule (#1540). `auto` is reported
/// with what it resolved to (e.g. `auto (nlopt_lbfgs)`, #490). A mixture model replaces an
/// explicit optimizer that cannot carry the mixture objective (built-in BFGS/L-BFGS,
/// trust-region) with what `auto` resolves to (#3025); that replacement is reported under
/// its own label (e.g. `nlopt_lbfgs`), and the outer loop's downgrade warning says why. `has_mixture` is the same
/// `init_params.mixture.is_some()` the outer loop keys on.
pub(crate) fn reported_optimizer_label(
    method: EstimationMethod, options: &FitOptions, model: &CompiledModel, has_mixture: bool,
) -> String {
    match method {
        EstimationMethod::Saem => "saem".to_string(),
        EstimationMethod::FoceGn => "gn".to_string(),
        EstimationMethod::FoceGnHybrid => "gn".to_string(),
        // IMP/IMPMAP never run the outer optimizer — their M-step uses an
        // internal BOBYQA regardless of `options.optimizer`, so report that
        // rather than a setting that had no effect.
        EstimationMethod::Impmap => "impmap-bobyqa".to_string(),
        EstimationMethod::Imp => "imp-bobyqa".to_string(),
        _ => {
            let (resolved, _) = crate::estimation::outer_policy::resolve_outer_optimizer(
                stage_optimizer_request(method, options.optimizer),
                model,
                has_mixture,
                crate::sens::provider::analytic_outer_gradient_available(model),
            );
            if options.optimizer == Optimizer::Auto {
                format!("auto ({})", resolved.label())
            } else {
                resolved.label().to_string()
            }
        }
    }
}

/// Warning for an explicit `optimizer = bobyqa` on a problem too large for it
/// (#1064), or `None` when the choice is fine.
///
/// `auto` switches away from BOBYQA above [`BOBYQA_MAX_DIM`] on its own (see
/// [`Optimizer::resolve_auto`]); an explicit `bobyqa` is the user's call and is
/// honoured, but it must not be a silent hour. BOBYQA interpolates a quadratic
/// over the whole parameter space, so the model it has to build grows
/// quadratically in the parameter count.
///
/// A free function rather than an inline block so both branches are reachable
/// from a unit test without running a fit with several hundred free parameters.
pub(crate) fn bobyqa_scale_warning(optimizer: Optimizer, dim: usize) -> Option<String> {
    if optimizer != Optimizer::Bobyqa || dim <= crate::types::BOBYQA_MAX_DIM {
        return None;
    }
    Some(format!(
        "optimizer = bobyqa with {dim} free parameters: BOBYQA builds a quadratic \
         interpolation model over the whole parameter space, which grows \
         quadratically in the parameter count and is unlikely to make progress at \
         this size. `optimizer = nlopt_lbfgs` (or the default `auto`, which switches \
         above {}) costs O(n) finite-difference passes instead.",
        crate::types::BOBYQA_MAX_DIM
    ))
}

/// [`dw_autocorrelation_warning`] for a model with a `correlation` line (#1081),
/// where `dw` is taken on the residuals decorrelated by the fitted `R`
/// (`whitened_residual_autocorrelation`). The statistic then reports dependence the
/// line does **not** explain, so the advice is about the line first: under `cs`
/// every pair of a block correlates equally, and serial dependence that decays with
/// the lag is what `ar1` models (measured on the naproxen MBMA at NONMEM's optima,
/// with the statistic split by arm and pair-normalised since #2798: `cs` leaves DW
/// 1.63, `ar1` 1.96 — the classic whole-subject form read 1.43 and 1.69).
///
/// `across_blocks` is [`dw_across_blocks`]: `Some` when the statistic paired rows of
/// consecutive blocks (#2858). The positive text then says so and names the line that
/// would correlate them, since no structure of the line as written can.
pub(crate) fn dw_autocorrelation_warning_decorrelated(
    dw: f64, line: &str, kind: crate::types::ResidualSerialKind, across_blocks: Option<SubjectLine>,
) -> Option<String> {
    if !dw.is_finite() {
        return None;
    }
    let what = format!("in the residuals decorrelated by `{line}` (Durbin-Watson = {dw:.2})");
    if dw < 1.5 {
        let advice = match kind {
            crate::types::ResidualSerialKind::Cs => {
                " Compound symmetry correlates every two rows of a block equally; if the \
                 dependence decays with the distance between visits, `ar1` models that. \
                 Otherwise the structural model may be missing dynamics."
            }
            crate::types::ResidualSerialKind::Ar1 => {
                " The structural model may be missing dynamics, or the grouping may not \
                 cover the rows that are dependent."
            }
            crate::types::ResidualSerialKind::Car1 => {
                " `car1` decays the correlation with the time between rows; if it follows \
                 the visit order instead, `ar1` models that. Otherwise the structural model \
                 may be missing dynamics, or the grouping may not cover the rows that are \
                 dependent."
            }
        };
        let across = match &across_blocks {
            None => String::new(),
            Some(by) => format!(
                " The blocks of this line follow one another in time, so the statistic \
                 also pairs rows of consecutive blocks, which the line leaves \
                 independent.{}",
                by.sentence(kind)
            ),
        };
        Some(format!(
            "Positive autocorrelation remains {what}: the within-group correlation does \
             not explain it.{advice}{across}"
        ))
    } else if dw > 2.5 {
        Some(format!(
            "Negative autocorrelation {what}. The residual correlation may be \
             over-estimated, or the error model misspecified."
        ))
    } else {
        None
    }
}

/// How a `correlation` line that spans a subject is written (#2858): `by` the
/// subject column when every subject's id is a number, else `by` a placeholder
/// column with what it has to be. A `by` column is read as a number, so on a text
/// id the line `by ID` puts every row in no block.
///
/// The subject column is named as the data spell it. `by` is case-sensitive while
/// the reader's `ID` role is not: on a file whose header is `id`, the line `by ID`
/// is refused ("covariate(s) not found in data (case-sensitive): ID"). A
/// `[data] ID = SUBJ` mapping renames the column, and `by ID` then reads it
/// (measured: the same objective as on a file with an `ID` header).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SubjectLine {
    /// `by` this column: the data's subject column, `ID` unless spelt otherwise.
    ById(String),
    ByNumericColumn,
}

impl SubjectLine {
    pub(crate) fn of(prepared: &Population) -> Self {
        if prepared.subjects.iter().all(|s| s.id.parse::<f64>().is_ok()) {
            // The header as written; a population built without a file has none.
            let header = prepared
                .input_columns
                .iter()
                .find(|c| c.eq_ignore_ascii_case("ID"))
                .map_or("ID", String::as_str);
            SubjectLine::ById(header.to_string())
        } else {
            SubjectLine::ByNumericColumn
        }
    }

    fn column(&self) -> &str {
        match self {
            SubjectLine::ById(header) => header,
            SubjectLine::ByNumericColumn => "COL",
        }
    }

    /// The sentence naming the line that spans a subject, for a model whose
    /// `correlation` line has structure `kind` (review of #2883, row 1).
    ///
    /// Under `ar1` / `car1` only the `by` changes. Under `cs` the structure has to
    /// change too: compound symmetry over a whole subject is the covariance a
    /// subject-level random effect gives, so next to an additive one ρ and its
    /// variance are not identified together. Measured on
    /// `tests/data/dw_sequential_algebraic/rich.csv`: `cs(RHO) by ID` converges to
    /// −132.318001, the objective of the model without a line, with ρ left at 0.30.
    fn sentence(&self, kind: crate::types::ResidualSerialKind) -> String {
        let (by, clause) = (self.column(), self.clause());
        match kind {
            crate::types::ResidualSerialKind::Cs => format!(
                " A `correlation ar1(RHO) by {by}` line correlates all rows of one \
                 subject{clause}, decaying with the number of visits between them; \
                 `car1(RHO)` decays it with the time between rows instead. `cs` over a \
                 whole subject is the correlation a subject-level random effect already \
                 gives, so it would add nothing."
            ),
            crate::types::ResidualSerialKind::Ar1 | crate::types::ResidualSerialKind::Car1 => {
                format!(" A line `by {by}` correlates all rows of one subject{clause}.")
            }
        }
    }

    fn clause(&self) -> &'static str {
        match self {
            SubjectLine::ById(_) => "",
            SubjectLine::ByNumericColumn => {
                ", with COL a numeric data column that has one value per subject \
                 (`ID` is not numeric in this data)"
            }
        }
    }
}

/// The fewest cross-block pairs [`dw_cross_block_warning`] reads (#2858). The
/// Durbin–Watson statistic over `n` independent pairs has a standard deviation of
/// about `2/√n`, so the 1.5 threshold is `√n/4` deviations below 2: 1.96 at 62
/// pairs. Measured on independent rows in `cross_block_dw_is_calibrated_on_white_noise`:
/// a false-positive rate of 2.25% at 62 pairs, 13.3% at 20. The pooled warning has no such
/// floor; this one is a second look at a subset, so it gets one.
pub(crate) const DW_CROSS_BLOCK_MIN_PAIRS: usize = 62;

/// The warning for positive autocorrelation **between consecutive blocks** of a
/// `correlation` line (#2858), or `None`. `cross` is `whitened_cross_block_dw`: the
/// count of lag pairs that join two blocks in time and the statistic over them.
/// `pooled` is the fit's `dw_statistic`.
///
/// It speaks only when the pooled warning does not (`pooled` not below 1.5): that
/// one already names the subject line when the statistic paired across blocks. The
/// case it exists for is a line `by` the visits with several rows per visit, where
/// the pairs inside a block, which the line models, outnumber the ones across and
/// pull the pooled statistic into the band.
///
/// A non-finite `pooled` is silent. No fit reaches it: every pair that joins two
/// blocks is also a pooled pair, so the pooled statistic is finite whenever this
/// one is.
pub(crate) fn dw_cross_block_warning(
    cross: (usize, f64), pooled: f64, line: &str, kind: crate::types::ResidualSerialKind,
    by: &SubjectLine,
) -> Option<String> {
    let (pairs, dw) = cross;
    if pairs < DW_CROSS_BLOCK_MIN_PAIRS
        || !dw.is_finite()
        || dw >= 1.5
        || !pooled.is_finite()
        || pooled < 1.5
    {
        return None;
    }
    Some(format!(
        "Positive autocorrelation between consecutive blocks of `{line}` (Durbin-Watson = \
         {dw:.2} over the {pairs} pairs that join two blocks; {pooled:.2} over all pairs). \
         The blocks follow one another in time, and the line leaves rows of different \
         blocks independent.{}",
        by.sentence(kind)
    ))
}

/// Whether the decorrelated statistic paired rows **across** residual blocks on
/// `prepared` (#2858), and if so how a line spanning the subject is written: some
/// subject has more than one block and its blocks run in time
/// (`residual_blocks_run_in_time`), so `split_by_residual_group` joined them.
pub(crate) fn dw_across_blocks(prepared: &Population) -> Option<SubjectLine> {
    prepared
        .subjects
        .iter()
        .any(|s| {
            s.obs_rgroup.windows(2).any(|w| w[0] != w[1])
                && crate::stats::residual_error::residual_blocks_run_in_time(s)
        })
        .then(|| SubjectLine::of(prepared))
}

/// Which remedies the positive-DW warning may name (#2798): only ones the fitted
/// model can take.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DwAdvice {
    /// A model with compartments (closed form or ODE): today's structural advice,
    /// byte for byte.
    Compartmental,
    /// A compartment-free model ([`CompiledModel::is_algebraic`]): it has no
    /// absorption, compartment, `ka` or `F` to change, so the advice is a
    /// `correlation` line `by` the group whose rows may be dependent — `group` is
    /// the name such a line can read, or `None` when the model declares no grouping
    /// a `by` can name.
    Algebraic { group: Option<String> },
    /// A compartment-free model whose subjects carry occasions that all **run in
    /// time** (#2858): the statistic was taken across them, so a `correlation` line
    /// has to span the subject. A line `by` the occasions cannot, as a block never
    /// joins rows of two occasions. `by` is how the line that does is written.
    AlgebraicInTime { by: SubjectLine },
}

/// The [`DwAdvice`] for `model` fitted under `options` on `prepared` (#2798).
///
/// `group` names a grouping only when the statistic **split** there (#2829): when
/// some subject of `prepared` (the population the fit scored) has occasions that do
/// not run in time (`occasions_run_in_time`). It is then what a `correlation … by`
/// line would have to write to read that grouping:
/// - nested levels: the **innermost** level's **name** — `by ARM` naming a level
///   reads its groups nested by key (`residual_level`), where its column would read
///   the column within `ID` and merge arms of different studies;
/// - `iov_column`, which a **single** `level X by COL in ID` also sets (the parser
///   writes the level's column into it): that **column**. A one-level model has no
///   named level a `by` can read (`residual_level` needs more than one).
///
/// When no subject is split and some subject carries more than one occasion, the
/// statistic paired rows **across** occasions that run in time, and the advice is
/// [`DwAdvice::AlgebraicInTime`] (#2858), whatever declared the occasions (a column,
/// a level, nested levels or a derived rule): a line `by` that grouping is the one
/// line that cannot model those pairs. Measured on `tests/data/dw_sequential_algebraic`:
/// with one row per occasion `ar1(RHO) by OCC` leaves the OFV at −37.739613 and ρ at
/// its initial value, where `by ID` reaches −124.232414.
///
/// Otherwise `group` is `None`: the model declares no grouping, or no subject has
/// two occasions. Also `None` for
/// occasions a derived rule wrote (`iov_occasion = dose` / `time(...)` on a model
/// with a kappa, `run::occasions_are_derived`): they come from the timeline, so no
/// column labels them, and the rule overrides `iov_column`. On one running clock
/// such labels are in time anyway; on a clock that restarts, `time(...)` windows
/// come back and are split at, and this arm is what keeps the overridden column out.
///
/// `options`, not `model.fit_options`, because the column a fit groups by is the
/// caller's (#1783).
pub(crate) fn dw_advice(
    model: &CompiledModel, options: &FitOptions, prepared: &Population,
) -> DwAdvice {
    if !model.is_algebraic() {
        return DwAdvice::Compartmental;
    }
    let split_at_occasions =
        prepared.subjects.iter().any(|s| !crate::stats::residual_error::occasions_run_in_time(s));
    if !split_at_occasions {
        // More than one label in some subject: only then is there a pair that
        // crosses occasions for the advice to speak about.
        let across_occasions =
            prepared.subjects.iter().any(|s| s.occasions.windows(2).any(|w| w[0] != w[1]));
        if across_occasions {
            return DwAdvice::AlgebraicInTime { by: SubjectLine::of(prepared) };
        }
    }
    let group = if !split_at_occasions {
        None
    } else if let Some(levels) = model.nested_levels() {
        levels.levels.last().map(|l| l.name.clone())
    } else if crate::api::run::occasions_are_derived(model, options) {
        None
    } else {
        options.iov_column.clone()
    };
    DwAdvice::Algebraic { group }
}

/// The pooled-IWRES autocorrelation warning for a Durbin-Watson statistic, or
/// `None` when `dw` is non-finite or inside the `[1.5, 2.5]` band.
///
/// The positive text depends on `advice` (#2798): a compartmental model gets the
/// structural remedies, a compartment-free one a `correlation` line. The negative
/// text does not.
///
/// A free function rather than an inline block so the exact text is reachable
/// from a unit test without running a fit (the suffix dropped below outlived
/// #1285 precisely because nothing tested it), and deliberately the same for an
/// ODE and a closed-form model (only a compartment-free one differs): it used
/// to append " For ODE models, SDE process noise may also help." whenever
/// `model.ode_spec` was present. `[diffusion]` is not that remedy. The EKF
/// propagates the state covariance and never corrects the state mean with the
/// observed data (#1285), so the fitted object is the
/// deterministic ODE mean with an inflated residual variance: it re-weights the
/// fit rather than supplying the missing dynamics the statistic is reporting.
/// Measured on a 2-cpt population fitted as 1-cpt, one variable changed:
/// adding `central ~ 0.01` moved DW (the classic form, before #2798) from 0.40 to
/// 0.77 — still below the
/// threshold, so the warning fires again — while CL moved from 0.99 to 2.49
/// against a truth of 1.0. The hint returns with the mean update.
pub(crate) fn dw_autocorrelation_warning(dw: f64, advice: &DwAdvice) -> Option<String> {
    if !dw.is_finite() {
        return None;
    }
    if dw < 1.5 {
        let what = format!("Positive IWRES autocorrelation detected (Durbin-Watson = {dw:.2}).");
        // The `correlation` line is FOCE/FOCEI only (validation.rs, #1081), and `cs`
        // is never suggested: over a kappa-carrying grouping it is refused
        // (E_RESIDUAL_CORRELATION_CONFOUNDED_KAPPA).
        const CAR1_AND_METHOD: &str = "`car1(RHO)` decays the correlation with the time \
             between rows instead. The line needs method = foce or focei.";
        Some(match advice {
            DwAdvice::Compartmental => format!(
                "{what} Structural model may be missing dynamics. Consider a transit \
                 absorption model, additional compartment, or IOV on ka/F."
            ),
            DwAdvice::Algebraic { group: Some(g) } => format!(
                "{what} Rows of one `{g}` group may share what the structural model \
                 leaves out. A `correlation ar1(RHO) by {g}` line in [error_model] lets \
                 them correlate, decaying with the number of visits between them; \
                 {CAR1_AND_METHOD}"
            ),
            DwAdvice::AlgebraicInTime { by } => {
                let (by, column) = (by.column(), by.clause());
                format!(
                    "{what} Consecutive rows of one subject may share what the structural \
                     model leaves out, across its occasions too: they follow one another in \
                     time, so the statistic pairs rows of different occasions. A \
                     `correlation ar1(RHO) by {by}` line in [error_model] correlates all rows \
                     of one subject{column}, decaying with the number of visits between \
                     them; {CAR1_AND_METHOD} A line `by` the occasions themselves cannot \
                     model this: a block never joins rows of two occasions."
                )
            }
            DwAdvice::Algebraic { group: None } => format!(
                "{what} Rows of one subject may share what the structural model leaves \
                 out, such as the visits of one arm or occasion. A `correlation \
                 ar1(RHO) by COL` line in [error_model] lets them correlate, with COL any \
                 data column that labels the group (the innermost level's name when \
                 levels are nested); {CAR1_AND_METHOD} A `level` for that grouping with a \
                 `kappa … at` it can absorb the shared part instead."
            ),
        })
    } else if dw > 2.5 {
        Some(format!(
            "Negative IWRES autocorrelation detected (Durbin-Watson = {:.2}). \
             Possible over-parameterization or misspecified error model.",
            dw
        ))
    } else {
        None
    }
}

/// Perturb initial parameters for multi-start optimisation.
///
/// Start 0 always returns the unmodified params. Starts 1..n multiply each
/// log-packed theta by `exp(N(0, sigma))` and shift identity-packed thetas
/// (negative lower bound) by `sigma * N(0,1)`. A `FIX` theta keeps its value in
/// every start, bounds clamp included (#3768). Omega and sigma are left
/// unchanged — their starting values are typically less important than theta.
pub(crate) fn perturb_init(
    params: &ModelParameters, start_idx: usize, sigma: f64, base_seed: u64,
) -> ModelParameters {
    if start_idx == 0 {
        return params.clone();
    }
    let mut rng = rand::rngs::SmallRng::seed_from_u64(crate::rng::stream_seed(
        base_seed,
        &[start_idx as u64],
    ));
    let normal = StandardNormal;
    let mut p = params.clone();
    for (i, t) in p.theta.iter_mut().enumerate() {
        let z: f64 = normal.sample(&mut rng);
        // After the draw, so the thetas behind a `FIX` one start where they do without it.
        if p.theta_fixed.get(i).copied().unwrap_or(false) {
            continue;
        }
        let lower = p.theta_lower.get(i).copied().unwrap_or(0.0);
        if theta_packs_log(lower) {
            *t *= (sigma * z).pexp();
        } else {
            *t += sigma * z;
        }
        // Clamp to bounds to avoid starting outside the feasible region
        let lo = p.theta_lower.get(i).copied().unwrap_or(f64::NEG_INFINITY);
        let hi = p.theta_upper.get(i).copied().unwrap_or(f64::INFINITY);
        *t = t.clamp(lo, hi);
    }
    p
}

/// Where multi-start start `k` begins when start 0 begins at `params`: [`perturb_init`]
/// under the fit's own `start_sigma` and `multi_start_seed`.
fn start_point(params: &ModelParameters, k: usize, options: &FitOptions) -> ModelParameters {
    perturb_init(params, k, options.start_sigma, options.multi_start_seed.unwrap_or(42))
}

/// The seed of one sampler (SAEM, Bayes, IMP, IMPMAP) on multi-start start `k`: start 0
/// keeps the user's seed, every later start hashes `(base, k)` (#3021: `base + k` made
/// start `k` under seed `s` replay start `k - 1` under seed `s + 1`).
pub(crate) fn per_start_seed(base: u64, k: usize) -> u64 {
    if k == 0 {
        base
    } else {
        crate::rng::stream_seed(base, &[k as u64])
    }
}

/// The options multi-start start `k > 0` runs with:
/// - `saem_seed` / `bayes_seed`: when the method chain runs that sampler, derived by
///   [`per_start_seed`] from the user's seed, or from the sampler's own default when it
///   is unset, so each start gets a different MH/MCMC trajectory. A chain without the
///   sampler keeps the user's value, so the result does not report a seed nothing used.
///   The Bayes sampler keys off `bayes_seed`, so without it every start runs an
///   identical RNG trajectory (differing only by the perturbed init): wasted compute and
///   false multi-start robustness. Start 0 keeps the user's seeds for reproducibility.
/// - `imp_seed` / `impmap_seed` stay shared on purpose: they also seed the IS evaluation
///   that every start's ranked OFV comes from, and common draws are what make two starts
///   on the same optimum score the same. Per-start IS draws would make `select_start`
///   pick the luckiest Monte Carlo noise and break `StartSpread`'s 1.0 OFV agreement.
/// - `global_search`: CRS2-LM ignores the starting point and samples freely in
///   `[lower, upper]`, so running it on starts 1..n overrides the perturbation and makes
///   multi-start a no-op for those starts. It runs on start 0 only.
/// - `checkpoint`: there is one checkpoint file, so only start 0 writes and resumes it.
///   Shared, every start resumed from the same point and the spread was gone (#3768).
pub(crate) fn per_start_options(options: &FitOptions, k: usize) -> FitOptions {
    let chain = if options.methods.is_empty() {
        std::slice::from_ref(&options.method)
    } else {
        options.methods.as_slice()
    };
    let derive = |runs: bool, s: Option<u64>, default: u64| {
        if runs {
            Some(per_start_seed(s.unwrap_or(default), k))
        } else {
            s
        }
    };
    let runs = |m: EstimationMethod| chain.contains(&m);
    FitOptions {
        saem_seed: derive(
            runs(EstimationMethod::Saem),
            options.saem_seed,
            crate::estimation::saem::SAEM_DEFAULT_SEED,
        ),
        bayes_seed: derive(
            runs(EstimationMethod::Bayes),
            options.bayes_seed,
            crate::estimation::bayes::BAYES_DEFAULT_SEED,
        ),
        global_search: false,
        checkpoint: false,
        ..options.clone()
    }
}

/// Multi-start ranking: should the candidate `(c_ofv, c_conv)` replace the
/// current best `(b_ofv, b_conv)`?
///
/// **Validity is the primary key.** A run whose OFV is non-finite or
/// sentinel-large (block_sigma `R` gone indefinite, a divergent peripheral
/// compartment, …) is a failed fit even if it reports `converged = true` — the
/// inner objective returns the ~1e20 sentinel and the outer optimizer can
/// "converge" on it. Such a run must never beat a valid but unconverged start
/// (e.g. the exact-inits start 0), which the old "converged-first" rule allowed,
/// so multi-start could return a divergence with a huge OFV. Within the same
/// validity class: prefer converged, then lower OFV.
///
/// The validity cutoff sits well below the ~1e20 inner-objective sentinel but
/// far above any legitimate population OFV, so a real fit never trips it; a NaN
/// OFV is non-finite and therefore also invalid, so it can never block a finite
/// valid candidate. See `estimation::outer_optimizer::ofv_is_valid`.
pub(crate) fn multistart_prefers(b_ofv: f64, b_conv: bool, c_ofv: f64, c_conv: bool) -> bool {
    let valid = crate::estimation::outer_policy::ofv_is_valid;
    match (valid(b_ofv), valid(c_ofv)) {
        (false, true) => true,
        (true, false) => false,
        _ => (!b_conv && c_conv) || (b_conv == c_conv && c_ofv < b_ofv),
    }
}

/// Pick the start a multi-start fit returns, and record what every start did (#2867).
///
/// `results` is one entry per start, in start order. Returns the winner (`None` when every
/// start failed), the failed starts' `start k: <error>` texts, and one [`StartRecord`] per
/// start with `selected` set on the winner's row.
///
/// The ranking is [`multistart_prefers`] over `rank_ofv` and `converged`, first start
/// winning a tie. The records are written beside it and never read by it. `penalized` says
/// `rank_ofv` is not the reported OFV (`nn_l2` / `nn_smooth`), so each row carries it as
/// `objective`.
pub(crate) fn select_start(
    results: Vec<(usize, Result<FitResult, EngineError>)>, rank_ofv: impl Fn(&FitResult) -> f64,
    penalized: bool,
) -> (Option<(usize, FitResult)>, Vec<String>, Vec<StartRecord>) {
    let mut best: Option<(usize, FitResult)> = None;
    let mut failed_starts: Vec<String> = Vec::new();
    let mut starts: Vec<StartRecord> = Vec::with_capacity(results.len());
    for (k, res) in results {
        match res {
            Ok(mut r) => {
                // The status reads `warnings_structured`, which a start's result does not
                // carry yet: classify its warnings first, or the row misses every critical
                // warning that is not typed at source. Idempotent, and the winner is rebuilt
                // again once the fit-level notes are added.
                rebuild_warnings_structured(&mut r);
                let status = r.status();
                let ofv = Some(r.ofv).filter(|v| v.is_finite());
                starts.push(StartRecord {
                    start: k,
                    ofv,
                    penalized,
                    objective: ofv
                        .filter(|_| penalized)
                        .map(|_| rank_ofv(&r))
                        .filter(|v| v.is_finite()),
                    converged: r.converged,
                    status: Some(status.token().to_string()),
                    status_reasons: status.reasons().iter().map(|x| x.label()).collect(),
                    n_iterations: r.n_iterations,
                    wall_time_secs: r.wall_time_secs,
                    theta: r.theta.clone(),
                    selected: false,
                    error: None,
                    error_code: None,
                });
                let better = match &best {
                    None => true,
                    Some((_, b)) => {
                        multistart_prefers(rank_ofv(b), b.converged, rank_ofv(&r), r.converged)
                    }
                };
                if better {
                    best = Some((k, r));
                }
            }
            Err(e) => {
                starts.push(StartRecord {
                    start: k,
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
                    error: Some(e.to_string()),
                    error_code: e.code().map(str::to_string),
                });
                failed_starts.push(format!("start {k}: {e}"));
            }
        }
    }
    if let Some((k, _)) = &best {
        if let Some(row) = starts.iter_mut().find(|s| s.start == *k) {
            row.selected = true;
        }
    }
    (best, failed_starts, starts)
}

pub(crate) use crate::estimation::nn_reg::applies_nn_regularization;

/// A pre-run warning when `nn_l2` / `nn_smooth` are set but the chain's final
/// stage does not apply them (see [`applies_nn_regularization`]). `None` when
/// both are `0.0`, when the model has no `[covariate_nn]` block (the penalty
/// is then a no-op regardless of method), or when the final stage does apply
/// them — an earlier non-FOCE stage in a chain like `[saem, focei]` is fine,
/// since the regularized stage is the one whose estimates are reported.
pub(crate) fn nn_regularization_unapplied_warning(
    model: &CompiledModel, options: &FitOptions, chain: &[EstimationMethod],
) -> Option<String> {
    let set: Vec<&str> = [("nn_l2", options.nn_l2_lambda), ("nn_smooth", options.nn_smooth_lambda)]
        .into_iter()
        .filter(|(_, l)| *l > 0.0)
        .map(|(k, _)| k)
        .collect();
    if set.is_empty() || !model.has_covariate_nn() {
        return None;
    }
    let last = *chain.last()?;
    if applies_nn_regularization(last) {
        return None;
    }
    Some(format!(
        "{} {} set but the final estimation stage (`{}`) does not apply covariate-NN \
         regularization — the fit is unregularized. The penalties are applied by the \
         FOCE-family methods (foce, focei, laplace, gn, gn_hybrid) and by vi; use one of \
         those as the final stage, or drop the option.",
        set.join(" / "),
        if set.len() == 1 { "is" } else { "are" },
        last.label(),
    ))
}

/// Main fit entry point: CompiledModel + Population → FitResult.
///
/// When `options.threads` is `Some(n)`, the fit runs inside a scoped rayon
/// pool of `n` workers, so this setting is per-call (different fits in the
/// same process can use different thread counts). When `None`, the shared
/// big-stack fit pool is used, sized to the width a front end declared with
/// [`configure_global_thread_pool`](crate::configure_global_thread_pool) if any,
/// else a positive `RAYON_NUM_THREADS` (#2800), else available cores minus one,
/// at least two where two cores exist, capped at 8 (#707).
/// Rayon's own global pool is not used either way, and `--threads N` no longer
/// sizes it (#1460).
///
/// `[data_selection]` filtering (`options.ignore_exprs` / `accept_exprs` /
/// `ignore_subjects`) is **not** applied here: it happens at CSV read time in
/// the file-based entry points (`run_model_with_data`, `fit_from_files`). This
/// function expects an already-filtered `Population` and simply echoes its
/// `exclusions` summary onto the result. Callers building a `Population` in
/// memory should filter their records beforehand.
///
/// The result carries a fingerprint of `population` as given
/// ([`FitResult::population_fingerprint`], #1685) — before any internal copy is
/// pruned, log-transformed or given derived occasions — which `run_sir`,
/// `run_covariance` and `load_fit` check the population they run on against.
pub fn fit(
    model: &CompiledModel, population: &Population, init_params: &ModelParameters,
    options: &FitOptions,
) -> Result<FitResult, EngineError> {
    // A refused or failed fit has no `FitResult` to carry the reader's warnings, so
    // the error carries them: an entry refusal can be caused by what they report, e.g.
    // `W_FILTER_COLUMN_ABSENT` on an `accept` that emptied the population (#3209).
    let mut result = fit_unstamped(model, population, init_params, options).map_err(|e| {
        e.with_warnings(crate::api::validation::reported_reader_warnings(
            model, options, population,
        ))
    })?;
    crate::parser::model_parser::rhs_regcode::kernel_jit::report();
    // Under a derived `iov_occasion` rule the fit overwrites the occasion labels, so
    // the ones the population carries are not part of what it was given (#1685
    // review r1 #1): `run_model_with_data` hands back its population with them set.
    let derived = crate::api::run::occasions_are_derived(model, options);
    result.population_fingerprint = Some(PopulationFingerprint::of_with(population, derived));
    // The rule those occasions were derived under (#1783): a post-hoc step derives
    // them again with it, and a file entry point's rule is the caller's, not the file's.
    result.iov_occasion = Some(options.iov_occasion.clone());
    Ok(result)
}

/// The population `fit()` scores: `population` pruned of time-varying covariates
/// the model never reads, given the occasions a derived `iov_occasion` rule makes,
/// and log-transformed for a `log(DV) ~ …` model (#1783). The **one** preparation:
/// `fit()` runs it on the population it was given, and `run_sir` /
/// `run_covariance` on the population they resolve, with the rule the fit
/// recorded, so a post-hoc step scores the fit's θ on the population the fit did.
///
/// `population` is copied only when a step applies; a re-read owned one is
/// modified in place. `warnings` receives this preparation's notes: the rule set
/// without kappa, the rule overriding `iov_column` (`had_column`), and DV ≤ 0
/// under LTBS. The single-occasion refusal and the occasion-count warning stay
/// in `fit()`.
///
/// The pruned population decides each subject's route (engine, predictions,
/// compartment states). `[derived]` and `[output]` read covariate values from the
/// population handed in here, before the prune (`fit_inner`'s `values`), so the
/// prune never changes an output value (#3456).
pub(crate) fn fitted_population<'a>(
    model: &CompiledModel, rule: &IovOccasionRule, had_column: bool,
    population: std::borrow::Cow<'a, Population>, warnings: &mut Vec<String>,
) -> std::borrow::Cow<'a, Population> {
    // If any subject has per-event covariate snapshots that don't carry
    // a variation in covariates the model actually references (e.g.
    // DAY / STIME columns in NONMEM-format datasets), clear those
    // snapshots so the downstream prediction path routes through the
    // cheap analytical/no-TV fast path instead of the event-driven
    // path. Bigger wins on SAD-style datasets where every subject has
    // a varying DAY column but no model expression touches DAY.
    // Log-transform-both-sides (LTBS) case 2 (`log(DV) ~ additive`): the data's
    // DV is on the natural scale, so log-transform every observation once here,
    // before any prediction is scored against it. Case 1 (`DV ~ log_additive`,
    // `dv_pre_logged`) leaves the already-log DV untouched. Logging into the
    // owned clone leaves the caller's `Population` (and any `simulate` reuse of
    // it) unmodified, and avoids double-logging on repeated `fit()` calls.
    let needs_dv_log = model.log_transform && !model.dv_pre_logged;
    // A model-side IOV occasion rule (`iov_occasion = dose | time(...)`) derives
    // the occasion labels from each subject's timeline instead of a data column.
    // Only meaningful when the model actually declares kappa: without it the
    // derived labels feed nothing, so skip the clone + derivation entirely and
    // tell the user the option is a no-op rather than silently paying for it.
    let iov_rule_set = *rule != IovOccasionRule::Column;
    if iov_rule_set && model.n_kappa == 0 {
        warnings.push(
            "iov_occasion is set in [fit_options] but the model declares no kappa (IOV) \
             random effects, so it has no effect and no occasions were derived."
                .to_string(),
        );
    }
    // A nested model's groups are its level cells (#1082), which a derived rule would
    // overwrite. `fit()` refuses such a rule up front; the post-hoc steps that prepare
    // with the fit's recorded rule must not regroup either, so the cells win here.
    let derive_occ = iov_rule_set && model.n_kappa > 0 && !model.has_nested_levels();
    // A `correlation … by COL` line reads its blocks off the `by` columns (#1081).
    let needs_rgroup = model.residual_serial.is_some();
    // Nested levels (#1082): each record's level labels name its cell, written into the
    // occasion labels the prediction reads.
    let needs_cells = model.has_nested_levels();
    let needs_prune = population.subjects.iter().any(|s| {
        !s.dose_covariates.is_empty()
            || !s.obs_covariates.is_empty()
            || !s.pk_only_covariates.is_empty()
            // EVID=3/4 snapshots count too (#1133) — `prune_irrelevant_tv_covariates`
            // now scans and clears them, so a subject whose only populated vector is
            // `reset_covariates` must reach it rather than being gated out here.
            || !s.reset_covariates.is_empty()
    });
    if !(needs_prune || needs_dv_log || derive_occ || needs_rgroup || needs_cells) {
        return population;
    }
    let mut population = population;
    let p = population.to_mut();
    if needs_cells {
        crate::stats::nested_levels::assign_level_cells(model, p);
    }
    if needs_prune {
        p.prune_irrelevant_tv_covariates(&model.referenced_covariates);
    }
    if derive_occ {
        apply_iov_occasion_rule(p, rule, had_column, warnings);
    }
    if needs_rgroup {
        crate::stats::residual_error::assign_residual_groups(model, p);
    }
    if needs_dv_log {
        let n_nonpos = log_transform_observations(p, model.frem_config.is_some());
        if n_nonpos > 0 {
            warnings.push(format!(
                "LTBS (log(DV) ~ ...): {n_nonpos} observation(s) had DV ≤ 0, which \
                 cannot be log-transformed; they were floored to log({LTBS_FLOOR:e}). \
                 Check the data scale, or use `DV ~ log_additive(...)` if DV is \
                 already log-transformed.",
                LTBS_FLOOR = crate::pk::LTBS_FLOOR,
            ));
        }
    }
    population
}

fn fit_unstamped(
    model: &CompiledModel, population: &Population, init_params: &ModelParameters,
    options: &FitOptions,
) -> Result<FitResult, EngineError> {
    // #2960: the default `ode_abstol` on the scale of the data. First, so that everything
    // below, the pool scope and the recorded settings included, sees the one value.
    let scaled = super::ode_abstol::scaled_ode_abstol(model, population, options)
        .map(|ode_abstol| FitOptions { ode_abstol, ..options.clone() });
    let options = scaled.as_ref().unwrap_or(options);
    // #426: this call's `inner_optimizer` / `ebe_warm_start` are armed by `install_on_fit_pool`
    // (on the thread that runs the fit, and on the workers of the pool it picks), not here: unlike the ODE
    // override below, nothing before the pool solves an EBE. They were process globals that
    // every fit wrote and none restored, so a fit in another thread could switch this one's
    // inner solver mid-run.
    // #1212: carry this call's ODE solver settings the last hop to the integrator. The
    // spec's `solver_opts` is stamped at parse time by `sync_ode_solver_opts`, every
    // integration path reads it off the spec, and `fit` has only `&CompiledModel` — so without
    // this a `FitOptions { ode_reltol: 1e-10, .. }` (or an `ode_method` naming a stiff stepper)
    // ran at the parse-time value and reported success. Armed here rather than in `fit_inner`
    // so the pre-fit validation below — which runs on this thread, before any pool — sees the
    // same options as the fit; the guard disarms on every exit path, including an early `?`,
    // so a later `predict` on the same model is unaffected. The fan-out is covered separately,
    // by `install_on_fit_pool`: arming reaches this thread only, and the workers that do the
    // integrating get the value from the pool built for it. The guard is dropped right before
    // `install_on_fit_pool`, which arms it again on the thread that runs the fit: held across
    // that `install`, a worker blocked in it would hand this value to the jobs of its own pool
    // that it runs while waiting (#1801 review, finding 2).
    let ode_solver_override =
        crate::ode::solver::arm_ode_solver_override(options.ode_solver_override());
    // #1613: this call's `gradient = fd` is carried like the inner settings above — by
    // `install_on_fit_pool` (`FitScope::fd`), not here: none of the validation before the pool
    // reaches a gradient reader. `CompiledModel` is not `Clone`, so `fit` cannot stamp
    // `options.gradient_method` onto the model as the file entry points did, and before #1613 a
    // direct `fit()` with `FitOptions { gradient_method: Fd, .. }` ran on the analytic gradient
    // with no warning. A reader added before the pool must arm `crate::types::arm_forced_fd`.
    // #1824: this call's `bloq_method` override, by contrast, *is* read before the pool — the
    // data checks and the FOCE-M3 warning below ask `bloq_in_force` — so it is armed here, like
    // the ODE override, and dropped with it before `install_on_fit_pool` re-arms it through
    // `FitScope::bloq`. Before #1824 only the file entry points stamped it onto the model, and
    // a direct `fit()` with `FitOptions { bloq_method: M3, .. }` on a `drop` model scored the
    // censored rows as ordinary observations and reported `drop`.
    let bloq_override = crate::types::arm_bloq_override(options.bloq_method);
    // #1064: a `theta NAME[...]` block has no levels until it is bound
    // to data. Fitting one unbound would gather out of an empty level table and
    // predict NaN everywhere; refuse, and name the ways out — first the public
    // binder, since a caller that reached `fit()` assembled the inputs itself (#1384).
    // `E_THETA_LEVELS_UNBOUND`, the code `predict` and `simulate` give it (#1772).
    first_error(&crate::api::validation::check_unbound_theta_levels(
        model,
        crate::api::validation::UnboundLevelsEntry::Fit,
    ))?;
    // #1764: `init_params` against the model's layout. A short θ fitted to a finite,
    // meaningless objective; a long θ or a mis-sized Ω / σ / Ω_IOV panicked in the
    // gradient or the inner solve, and a long σ was carried into the result unused.
    // The same checks the post-fit entry points run; `fit` returns their message.
    crate::api::check_theta_length(model, &init_params.theta)?;
    // #1716: the combinations a `density` random effect is not carried beside yet.
    if let Some(m) = crate::stats::eta_density::fit_refusal(model, options, init_params) {
        return Err(crate::entry_refusals::density_unsupported(m));
    }
    crate::api::check_param_shape(model, &crate::api::ParamBlock::all_of(init_params))?;
    // Mixture models (#977). The K-fold log-sum-exp objective runs the outer optimizer
    // `resolve_outer_optimizer` picks, `auto` as for a single population (#3025).
    // Estimators the mixture objective is not wired for and per-class Ω/Σ under Bayes are
    // refused rather than silently ignoring the mixture structure; so are `init_params`
    // with no per-class Ω/Σ (`E_PARAM_SHAPE` / `E_MIXTURE_METHOD`, #1788). Inter-occasion
    // variability under a mixture fits (#985): the per-class inner solve carries the shared
    // base `omega_iov`, and the outer gradient is the exact one at every class's modes
    // (`mixture_gradient_salvaged`).
    first_error(&crate::api::validation::check_mixture_options(model, options, init_params))?;
    // The run's SS non-convergence notes are its search's and leave with this scope; the fit
    // reports those of its pass at the estimates (`ss_notes_at_estimates`, #1522).
    let _ss_run = crate::dosing::run_scope();
    // Reject one_cpt_transit + unsupported feature (SS/IOV/TV-cov/infusion, #386)
    // before any prediction reaches the superposition dispatch's `unreachable!` arms.
    // `E_TRANSIT_UNSUPPORTED` / `E_IG_UNSUPPORTED`, as `ferx check` and `predict` (#1772).
    first_error(&check_absorption_closed_form_support_diags(model, population))?;
    // Reject a twin-less IG closed form that starts in the flip-flop regime (#776):
    // it returns an identically-zero profile that silently degenerates the objective and,
    // unlike a twin-carrying model, has no ODE twin to reroute to. Parameter-dependent, so
    // evaluated at η = 0 typical values here rather than in `check_absorption_closed_form_support`.
    // `E_IG_FLIP_FLOP` (#1772; transit has no flip-flop regime, #3258).
    first_error(&check_absorption_flip_flop_no_twin_diags(model, population, &init_params.theta))?;
    // Reject a depot-referencing analytic Form C readout on reset subjects (#650):
    // the depot amount can't be superposed across an EVID=3/4 reset, so predicting
    // would silently read a zero depot. Fail loudly instead.
    first_error(&check_analytic_readout_support(model, population))?;
    // RTTE (repeated-event) likelihoods — clock-forward telescoping and clock-reset
    // gap-time — require time-sorted records and do not support interval-censored /
    // non-finite times, all of which would otherwise fold into a silent 1e20 sentinel.
    // Reject a hand-built model/dataset up front.
    // `E_RTTE_RECORDS` (#1788).
    #[cfg(feature = "survival")]
    first_error(&check_rtte_records_diags(model, population))?;
    // A survival hazard that references a time-varying covariate would be silently
    // evaluated at the baseline value (analytic hazard) or with PK params frozen at t=0
    // (ODE-accumulated hazard) — reject rather than mis-fit (#741).
    #[cfg(feature = "survival")]
    first_error(&check_survival_tv_covariates(model, population))?;
    // A TIME-dependent disposition on a drug-driven CTMM generator's `[odes]` solve
    // (#1918). The ODE-accumulated hazard's state pass reads `$PK` per record (#1920).
    #[cfg(feature = "markov")]
    first_error(&check_ctmm_time_dependent_pk_diags(model))?;
    // Binary/categorical (#760): reject an observed state outside {0,1} up front. The
    // datareader accepts any non-negative integer DV on a discrete CMT (it can't tell
    // binary from ordinal), so the Bernoulli endpoint must reject `state ≥ 2` itself —
    // fail-loud rather than silently score a non-binary code. `E_BINARY_STATE` (#1788).
    #[cfg(feature = "survival")]
    first_error(&crate::api::validation::check_binary_states(model, population))?;
    // CTMM (#759): an observed DV code that is not one of the endpoint's declared `states`,
    // or out-of-order observation times, either of which would otherwise fold into a
    // silent sentinel. `E_CTMM_RECORDS` (#1788). A time-inhomogeneous Q(t) on a hand-built
    // model with no ODE system is refused above, fail-closed, by the #1918 check.
    #[cfg(feature = "markov")]
    first_error(&crate::api::validation::check_ctmm_records(model, population))?;
    // LTBS sanity checks for hand-built `CompiledModel`s. The parser already enforces
    // these for `.ferx` models, but a Rust caller could otherwise set `log_transform =
    // true` together with a proportional/combined error, a per-CMT spec or an SDE, which
    // would make the likelihood inconsistent. `E_LTBS_UNSUPPORTED` (#1788).
    first_error(&crate::api::validation::check_ltbs_model(model))?;
    // IIV on residual error (`iiv_on_ruv`, #409): a dedicated η, and an interaction or
    // Monte-Carlo method at every stage. `E_IIV_ON_RUV_SHARED_ETA` /
    // `E_IIV_ON_RUV_METHOD` (#1788).
    first_error(&crate::api::validation::check_iiv_on_ruv(model, options))?;
    // FREM beside kappa without interaction: `E_IOV_FREM_METHOD`.
    first_error(&crate::api::validation::check_iov_frem(model, options))?;
    // Data-dependent fatal checks (covariates present, per-CMT scaling and
    // per-CMT error-model coverage). These can't run in the parser — it doesn't
    // see the data. `ferx check` runs the same `check_model_data` to report
    // every finding; here we stop at the first error to preserve fit()'s
    // historical fail-fast behavior and exact error strings.
    first_error(&crate::api::validation::check_model_data_rule_at(
        model,
        population,
        &options.iov_occasion,
        init_params,
    ))?;
    // AGQ + IOV: the tensor grid is `n_agq^d` with `d = n_eta + K·n_kappa`, and `K` (the
    // occasion count) is a property of the *data*, so `check_model_options` cannot check
    // this cap. `E_AGQ_GRID_TOO_LARGE`, the code it gives the η-only grid (#1788). The
    // helper counts `K` after a derived `iov_occasion` rule has labelled the population,
    // as `fitted_population` below labels it.
    first_error(&crate::api::validation::check_agq_grid_iov(model, population, options))?;
    let mut ltbs_warnings: Vec<String> = Vec::new();
    let derive_occ = crate::api::run::occasions_are_derived(model, options);
    let pop_pruned = fitted_population(
        model,
        &options.iov_occasion,
        options.iov_column.is_some(),
        std::borrow::Cow::Borrowed(population),
        &mut ltbs_warnings,
    );
    let pop_ref: &Population = &pop_pruned;

    // A model-side occasion rule must actually partition the timeline. The
    // dataset-column path is guarded by `E_IOV_MISSING_OCC`; the derived path
    // suppresses that check (labels arrive at fit time), so re-establish the same
    // invariant on the *derived* labels here (#757):
    //   - if every subject collapses to a single occasion, the per-occasion kappa
    //     is added once per subject exactly like an eta — confounded with
    //     between-subject variability and unidentifiable — so error, as the
    //     column path would have;
    //   - if the count explodes (e.g. `iov_occasion = dose` on an ADDL train,
    //     where each expanded dose opens an occasion), the inner per-subject
    //     problem balloons; warn so the multiplication isn't silent.
    // The single-occasion refusal is `check_model_data_rule_at`'s
    // (`E_IOV_SINGLE_OCCASION`, #1788), so `ferx check --data` reports it too; only the
    // warning is here.
    if derive_occ {
        // Distinct occasion labels seen across observations and doses, per subject; the
        // `--simulate` pre-check reads the same count on its template (#2052).
        let max_occ = crate::api::max_obs_dose_occasions(pop_ref);
        // Above this many occasions per subject the derivation has almost
        // certainly over-partitioned (e.g. a long ADDL dose train); the fit still
        // runs but the inner kappa dimensionality is n_iov * max_occ per subject.
        const IOV_OCCASION_WARN_LIMIT: usize = 20;
        if max_occ > IOV_OCCASION_WARN_LIMIT {
            ltbs_warnings.push(format!(
                "iov_occasion derived {max_occ} occasions for at least one subject — the \
                 inner per-subject problem grows with the occasion count. If this came from \
                 an ADDL/steady-state dose train, prefer `iov_occasion = time(...)` windows \
                 or an `iov_column` that groups administrations into fewer occasions."
            ));
        }
    }

    // Pre-pool validation is over; `install_on_fit_pool` re-arms on the thread it runs on.
    drop(ode_solver_override);
    drop(bloq_override);

    // What the estimators score: the records up to each subject's last scored one (#2778).
    // Everything above ran on every record. `pop_ref` stays for the outputs reading past it.
    let scored = crate::api::scored_population(model, std::borrow::Cow::Borrowed(pop_ref));
    let scored_ref: &Population = &scored;

    // Single-start fast path (default)
    if options.n_starts <= 1 {
        // #3366: a converged fit with a near-singular Ω correlation is refit once from its
        // own θ̂/σ̂ with the initial Ω, on the same pool, and warns when that lands lower.
        // Compared on the objective the fits minimised, as multi-start ranks them.
        let nn_reg = crate::estimation::nn_reg::NnRegularizer::build(model, population, options);
        let ranking = super::lower_optimum_probe::Ranking {
            rank: |r: &FitResult| r.ofv + nn_reg.penalty_value(&r.theta),
            penalized: nn_reg.is_active(),
        };
        let run = || {
            fit_inner(model, scored_ref, pop_ref, population, init_params, options, 0).map(
                |result| {
                    let probe = super::lower_optimum_probe::lower_optimum_warning(
                        &result,
                        init_params,
                        options,
                        &ranking,
                        |start, opts| {
                            fit_inner(model, scored_ref, pop_ref, population, start, opts, 0)
                        },
                    );
                    (result, probe)
                },
            )
        };
        // A pinned positive `threads` builds a fit-scoped pool sized to it (and surfaces a
        // build failure as `Err`, as before). The unpinned default reuses the shared
        // big-stack pool; if that one-time build ever failed we run on the ambient pool
        // rather than turning a previously-successful default fit into an `Err`.
        let res = install_on_fit_pool(options, run)?;
        return res.map(|(mut result, probe)| {
            if let Some((msg, entry)) = probe {
                result.warnings.push(msg);
                result.warnings_structured.push(entry);
            }
            result.warnings.splice(0..0, ltbs_warnings);
            rebuild_warnings_structured(&mut result);
            result
        });
    }

    // Multi-start: run n_starts fits in parallel, return the lowest-OFV converged result.
    // One pool serves both levels (outer start × inner per-subject) — a fresh ThreadPool per
    // start inside the outer into_par_iter() would spawn n_starts independent pools all
    // competing on the same CPUs. Which pool that is follows the same rule as the
    // single-start arm above: a pinned positive `threads` is an upper bound on the worker
    // threads this `fit()` call uses, so it is honored here too. It has to be — a tool that
    // pins `threads` from a `PoolPlan` and also sets `n_starts > 1` would otherwise get its
    // replicate-level pool *and* the full-width shared pool underneath every replicate
    // (#1115). Unpinned, the shared big-stack pool handles both levels as before.
    let n = options.n_starts;

    // Warn once (before the parallel section) that global_search only runs on start 0.
    let mut pre_warnings: Vec<String> = ltbs_warnings;
    if let Some(w) = bobyqa_scale_warning(options.optimizer, model.free_packed_dim()) {
        pre_warnings.push(w);
    }
    if options.global_search && n > 1 {
        pre_warnings.push(format!(
            "global_search = true with n_starts = {n}: CRS2-LM only runs on start 0 \
             (it ignores the starting point and would override the theta perturbation \
             on starts 1..{n})"
        ));
    }

    let par_starts = || -> Vec<(usize, Result<FitResult, EngineError>)> {
        crate::par::map(n, |k| {
            let init_k = start_point(init_params, k, options);
            let opts_k_storage;
            let opts_ref: &FitOptions = if k == 0 {
                options
            } else {
                opts_k_storage = per_start_options(options, k);
                &opts_k_storage
            };
            // The checkpoint sink is per thread, and a worker waiting inside start 0 can
            // pick up another start: set start 0's aside, or it would lose it.
            let result = crate::io::checkpoint::suspended(|| {
                fit_inner(model, scored_ref, pop_ref, population, &init_k, opts_ref, k)
            });
            (k, result)
        })
    };

    // Run the start fan-out on the pinned fit-scoped pool when `threads` is set, else on the
    // shared big-stack pool; fall back to the ambient pool only if that one-time build failed.
    let results: Vec<(usize, Result<FitResult, EngineError>)> =
        install_on_fit_pool(options, par_starts)?;

    // Pick the best start (see `multistart_prefers` for the ranking). Under
    // covariate-NN regularization every start minimised the *penalized*
    // objective, so the ranking uses it too: `FitResult.ofv` is the clean −2LL,
    // and ranking on that alone would crown the least-regularized start — the
    // opposite of what the penalty asks for. `+ 0.0` when unregularized.
    let nn_reg = crate::estimation::nn_reg::NnRegularizer::build(model, population, options);
    let rank_ofv = |r: &FitResult| r.ofv + nn_reg.penalty_value(&r.theta);
    // Only start 0 reads the checkpoint, and only the winner's warnings are returned: keep
    // what start 0 said about the file, or a fit another start wins would not say it.
    let checkpoint_note = results.first().and_then(|(_, r)| r.as_ref().ok()).and_then(|r| {
        let says = |w: &&String| {
            w.starts_with("Resuming from checkpoint") || w.starts_with("Ignoring checkpoint")
        };
        r.warnings.iter().find(says).cloned()
    });
    let (best, failed_starts, starts) = select_start(results, rank_ofv, nn_reg.is_active());

    match best {
        // Every start failed: say *why*, or a search table reads "All
        // multi-start fits failed" over a candidate whose model the engine
        // refused to start at all (#1256: a seeded ω block at the rail),
        // which is a different repair from a fit that diverged.
        None => Err(EngineError::uncoded(format!(
            "All multi-start fits failed: {}",
            failed_starts.join("; ")
        ))),
        Some((k, mut result)) => {
            result.warnings.splice(0..0, pre_warnings);
            if k != 0 {
                result.warnings.extend(checkpoint_note);
            }
            if !failed_starts.is_empty() {
                result.warnings.push(format!(
                    "Multi-start: {} of {n} starts failed: {}",
                    failed_starts.len(),
                    failed_starts.join("; ")
                ));
            }
            if !result.converged {
                result.warnings.push(format!(
                    "No multi-start run converged ({n} starts); returning best OFV from start {k}"
                ));
            }
            // #2867: what the starts did, on every multi-start fit — "all agree" is the
            // answer the user ran multi-start for, so it is said when start 0 wins too.
            result.warnings.push(StartSpread::of(&starts).line());
            result.starts = starts;
            rebuild_warnings_structured(&mut result);
            Ok(result)
        }
    }
}

/// The etas a SAEM run started with these options would actually build a
/// covariate mu-reference group for (#619) — `run_saem`'s two outer gates
/// (`mu_referencing`, non-mixture) *and* `resolve_covariate_mu_groups` itself,
/// which additionally drops a group for weak IIV, a conflicting single-anchor
/// pair, or an all-`FIX`ed theta list.
///
/// Kept as one function because the caller is the pre-run warning assembly in
/// [`fit_inner`], which must not disagree with what the estimator will do —
/// mirroring only the two outer gates suppressed the #621 warning for every
/// group the resolver drops, which is exactly where it is true (#918 review).
pub(crate) fn saem_active_covariate_group_etas<'m>(
    model: &'m CompiledModel, population: &Population, init_params: &ModelParameters,
    options: &FitOptions,
) -> Vec<&'m str> {
    if !options.mu_referencing || model.mixture.is_some() {
        return Vec::new();
    }
    let split = crate::estimation::saem::classify_mu_ref_pairs(model, &init_params.theta_lower);
    let conflicts = crate::estimation::saem::saem_mu_ref_pairs_for_cov_groups(&split);
    let (groups, _notes) = crate::estimation::covariate_mu_ref::resolve_covariate_mu_groups(
        model,
        population,
        &conflicts,
        &init_params.theta_fixed,
        &init_params.omega.matrix,
    );
    crate::estimation::covariate_mu_ref::group_etas(&groups)
        .into_iter()
        .filter_map(|k| model.eta_names.get(k).map(String::as_str))
        .collect()
}

/// The etas whose `MIXNUM`-switched typical value a SAEM run started with these
/// options would move through the class-aware closed-form shift (#2458): such
/// an η is mu-referenced in that run, even though `model.mu_refs` (single-anchor
/// only) has no entry for it. Resolved through `run_saem`'s own gates and pair
/// split (`saem_mixture_closed_form_pairs`), so under IOV or `mu_referencing =
/// false`, where the switched θ really is numerical, nothing is returned.
pub(crate) fn saem_active_mixture_switched_etas<'m>(
    model: &'m CompiledModel, init_params: &ModelParameters, options: &FitOptions,
) -> Vec<&'m str> {
    if !options.mu_referencing || model.mixture.is_none() {
        return Vec::new();
    }
    let mask: Vec<bool> = init_params
        .theta_lower
        .iter()
        .map(|&lo| crate::estimation::parameterization::theta_packs_log(lo))
        .collect();
    let split = crate::estimation::saem::classify_mixture_mu_ref_pairs(model, &mask);
    let kept =
        crate::estimation::saem::saem_mixture_closed_form_pairs(split.eligible, model.n_kappa);
    kept.iter()
        .filter(|p| !crate::estimation::saem_mixture::is_class_shared(p))
        .filter_map(|p| model.eta_names.get(p.eta_idx).map(String::as_str))
        .collect()
}

/// `active_group_etas` names the etas the run about to start will actually
/// build a covariate mu-reference group for (#619) — the resolved list, not the
/// parsed one. Group membership is *not* a property of the model: `run_saem`
/// builds none under `mu_referencing = false` and none for a mixture (the class
/// draw would have to enter the group's prior term, which has not been
/// derived), and `resolve_covariate_mu_groups` drops individual groups for weak
/// IIV, a conflicting single-anchor pair, or an all-`FIX`ed theta list. Reading
/// the group off `model.covariate_mu_refs` would silence this warning in
/// exactly the cases where nothing mu-references the parameter — and
/// `mu_referencing = false` is the case the warning exists for (#621, #918
/// review). Pass `&[]` where no group runs.
pub(crate) fn saem_non_mu_referenced_individual_params_warning(
    model: &CompiledModel, active_group_etas: &[&str],
) -> Option<String> {
    let mut names = Vec::new();
    for (param_name, &eta_idx) in model.indiv_param_names.iter().zip(model.eta_map.iter()) {
        if eta_idx < 0 {
            continue;
        }
        // Skip parser-internal readout parameters (#486). A `[scaling] y = ... + ETA(k)`
        // readout is desugared into `__ferx_ro_eta{k} = ETA(k)`, which `detect_mu_refs` has
        // no pattern for — so it lands here and the user is told to mu-reference a parameter
        // that does not appear in their model file and that they cannot act on. Matches the
        // four sibling consumers of this list (`output_columns.rs`, `validation.rs` ×2,
        // `model_parser.rs`), all of which already filter (PR #950 review #3).
        if crate::parser::model_parser::is_synthetic_readout_param(param_name) {
            continue;
        }

        let Some(eta_name) = model.eta_names.get(eta_idx as usize) else {
            continue;
        };
        // A multi-theta typical value (#619) is mu-referenced too: SAEM moves
        // its thetas through the covariate mu-reference group — but only when
        // the run builds one for *this* eta.
        let has_group = active_group_etas.contains(&eta_name.as_str());
        if !model.mu_refs.contains_key(eta_name) && !has_group {
            names.push(param_name.as_str());
        }
    }

    if names.is_empty() {
        None
    } else {
        Some(format!(
            "individual parameter(s) not mu-referenced: {}. This can strongly \
             affect convergence; prefer forms such as `CL = TVCL * exp(ETA_CL)` when possible. \
             An additive ETA is mu-referenced when its line adds one bare THETA, that one \
             ETA, and terms that read neither (`BASE = TVE0 + PLACEBO + ETA_E0`): give each \
             typical value a THETA of its own, not a multiple of one, and its own ETA. \
             That THETA and that ETA must reach the model only through that line; when \
             either also reaches it another way, splitting the line does not help (#2544).",
            names.join(", ")
        ))
    }
}

/// A FOCE-family outer optimizer `run` (profiled or not) with the log-packing floor escape
/// of #2339 around it: a fit that stops with a θ on ferx's internal `1e-10` floor while the
/// objective still falls as it rises is restarted, or not reported as converged. Ranked on
/// the penalized objective, as `optimize_nlopt` ranks its attempts. The #2461 check that
/// the reported objective is not above the fit's start runs inside, on the reported run.
fn floor_escaped(
    model: &CompiledModel, population: &Population, params: &ModelParameters, options: &FitOptions,
    run: impl Fn(&ModelParameters, &FitOptions) -> crate::estimation::outer_optimizer::OuterResult,
) -> crate::estimation::outer_optimizer::OuterResult {
    let nn_reg = crate::estimation::nn_reg::NnRegularizer::build(model, population, options);
    let priors = crate::estimation::outer_optimizer::build_prior_set(model, params);
    let n_subj = population.subjects.len();
    crate::estimation::floor_escape::escape_floor(
        params,
        options,
        n_subj,
        run,
        |p| {
            nn_reg.penalty_value(&p.theta)
                + priors.penalty(&crate::estimation::parameterization::pack_params(p))
        },
        |stop, rescore| {
            crate::estimation::outer_optimizer::settled_stop_rescore(
                model, population, options, stop, rescore,
            )
        },
    )
}

/// The optimizer a stage hands to the outer loop. A Laplace stage turns `auto` into NLopt
/// L-BFGS (the quadrature objective has an analytic gradient and BOBYQA false-converges on
/// it); a mixture takes the same promotion, as `resolve_outer_optimizer`'s mixture rule
/// sends its `auto` to L-BFGS on the exact mixture gradient for every method (#3025). An
/// explicit choice is never changed.
pub(crate) fn stage_optimizer_request(method: EstimationMethod, requested: Optimizer) -> Optimizer {
    if matches!(method, EstimationMethod::Laplace) && requested == Optimizer::Auto {
        Optimizer::NloptLbfgs
    } else {
        requested
    }
}

/// The adaptive-Gauss–Hermite `−2 log L` at `params`, with the EBEs reconverged there: the
/// grid is centred on the conditional mode and scaled by its Hessian, so a mode carried over
/// from another method would misplace it. `opts` is a quadrature stage's options
/// (`agq_nodes()` is `Some`); its inner tolerance, Hessian seed and anchor are used as given.
/// Shared by the `agq_eval_only` stage and the `saem_ofv = agq` readout (#2973), so the two
/// agree at the same parameters.
#[allow(clippy::type_complexity)]
fn agq_marginal_at(
    model: &CompiledModel, population: &Population, params: &ModelParameters,
    warm: Option<&[DVector<f64>]>, opts: &FitOptions,
) -> (f64, Vec<DVector<f64>>, Vec<DMatrix<f64>>, Vec<Vec<DVector<f64>>>) {
    let n_nodes = opts.agq_nodes().unwrap_or(1);
    let mu_k = crate::estimation::parameterization::compute_mu_k(
        model,
        &params.theta,
        opts.mu_referencing,
    );
    // Seeded like the estimator stages and `run_covariance` (#1389): at a loose
    // `inner_tol` the seeded and unseeded solves stop at η̂ that differ at the
    // ~1e-11 level, and this OFV should agree with the one a preceding
    // Laplace/AGQ stage reported at the same parameters.
    let (eta_hats, h_matrices, _stats, kappas) =
        crate::estimation::inner_optimizer::run_inner_loop_warm_seeded(
            model,
            population,
            params,
            opts.inner_maxiter,
            opts.inner_tol,
            warm,
            Some(&mu_k),
            opts.min_obs_for_convergence_check as usize,
            opts.inner_restarts,
            crate::estimation::inner_optimizer::InnerHessianSeed::for_options(opts),
            opts,
            crate::estimation::inner_optimizer::PrevEtas::Solved,
        );
    let nll = crate::estimation::agq::agq_population_nll(
        model,
        population,
        params,
        &eta_hats,
        &kappas,
        n_nodes,
        opts.hessian_anchor(),
    );
    (2.0 * nll, eta_hats, h_matrices, kappas)
}

/// The warning for a covariance step skipped under a kink or edge density (#2669 review,
/// finding 1).
fn density_no_covariance_warning(kind: &str, eta: &str) -> String {
    format!(
        "W_DENSITY_NO_COVARIANCE: covariance step and SIR skipped: `{eta}` follows `density \
         {kind}`, which has a kink or an edge where its density is positive. The covariance \
         step differentiates the FOCE/Laplace objective, which reads a prior curvature this \
         kind does not have, so its standard errors would not be valid. Fit with `method = \
         bayes` for posterior intervals."
    )
}

/// The objective a SAEM fit reports at its final estimates (#2973), by `saem_ofv`: NONMEM's
/// SAEM objective (accumulated during the run), the importance-sampled `−2 log L` (NONMEM
/// `IMP EONLY=1`) or the adaptive-quadrature one. `prev` is the SAEM stage's result, whose
/// EBEs and Hessians seed the evaluator and whose `ofv` (the FOCE/Laplace objective) is kept
/// as `SaemObjective::foce_ofv`. An `Err` (or a non-finite value) is the caller's cue to fall
/// back, with a warning.
fn saem_reported_objective(
    model: &CompiledModel, population: &Population,
    prev: &crate::estimation::outer_optimizer::OuterResult, opts: &FitOptions, kind: SaemOfv,
) -> Result<(f64, SaemObjective, Option<ImportanceSamplingResult>), String> {
    match kind {
        SaemOfv::Focei => Err("saem_ofv = focei reports the FOCE/Laplace objective".into()),
        SaemOfv::Saem => {
            let ofv = prev.saem_objective_value.filter(|v| v.is_finite()).ok_or_else(|| {
                crate::estimation::saem_objective::unsupported(model)
                    .unwrap_or(
                        "the run had no convergence-phase draw, or a subject's joint \
                             density was not finite",
                    )
                    .to_string()
            })?;
            let obj = SaemObjective {
                kind,
                mc_standard_error: None,
                n_samples: None,
                n_nodes: None,
                foce_ofv: prev.ofv,
            };
            Ok((ofv, obj, None))
        }
        SaemOfv::Imp => {
            let mut o = opts.clone();
            o.imp_samples = opts.saem_ofv_samples;
            o.imp_adapt_samples = opts.saem_ofv_pilot_samples;
            let is = if model.mixture.is_some() {
                crate::estimation::importance_sampling::run_importance_sampling_mixture(
                    model,
                    population,
                    &prev.params,
                    &o,
                )
            } else {
                crate::estimation::importance_sampling::run_importance_sampling(
                    model,
                    population,
                    &prev.params,
                    &prev.eta_hats,
                    &prev.h_matrices,
                    &prev.kappas,
                    &o,
                )
            }?;
            let obj = SaemObjective {
                kind,
                mc_standard_error: Some(is.mc_standard_error),
                n_samples: Some(is.n_samples),
                n_nodes: None,
                foce_ofv: prev.ofv,
            };
            Ok((is.minus2_log_likelihood, obj, Some(is)))
        }
        SaemOfv::Agq => {
            let n_nodes = opts.saem_ofv_nodes;
            if model.mixture.is_some() {
                return Err("saem_ofv = agq does not support mixture models".into());
            }
            if model.n_eta == 0 {
                return Err("saem_ofv = agq needs at least one random effect".into());
            }
            if model.n_eta > 3 {
                return Err(format!(
                    "saem_ofv = agq grids {n_nodes}^n_eta nodes per subject and is limited to \
                     three random effects (this model has {})",
                    model.n_eta
                ));
            }
            // The model-file parser checks this range; a `FitOptions` built in code does not
            // pass through it, and `gauss_hermite` asserts it.
            if !(2..=crate::estimation::gauss_hermite::MAX_AGQ_NODES).contains(&n_nodes) {
                return Err(format!(
                    "saem_ofv_nodes must be in 2..={}, got {n_nodes}",
                    crate::estimation::gauss_hermite::MAX_AGQ_NODES
                ));
            }
            // IOV stacks every occasion's κ into the grid (d = n_η + n_occ·n_κ), which the
            // n_η bound above does not see: cap the grid itself, as `check_agq_grid_iov` does
            // for an AGQ stage.
            if model.n_kappa > 0 {
                let d = population
                    .subjects
                    .iter()
                    .map(|s| crate::estimation::saem_levels::width(model, s))
                    .max()
                    .unwrap_or(0);
                let grid = crate::estimation::agq::grid_size(n_nodes, d);
                if grid > crate::estimation::agq::MAX_AGQ_GRID {
                    return Err(format!(
                        "with IOV the quadrature grid stacks {d} random effects \
                         ({n_nodes}^{d} nodes per subject, above the {} limit)",
                        crate::estimation::agq::MAX_AGQ_GRID
                    ));
                }
            }
            // Evaluated exactly as an `agq_eval_only` stage would be at these estimates: a
            // `laplace` stage with `n_agq = saem_ofv_nodes`, at the tolerance quadrature
            // needs (`fit_inner` tightens a quadrature stage's `inner_tol` the same way).
            let mut o = opts.clone();
            o.method = EstimationMethod::Laplace;
            o.methods = Vec::new();
            o.interaction =
                crate::types::interaction_for(EstimationMethod::Laplace, opts.interaction);
            o.n_agq = n_nodes;
            o.inner_tol = o.inner_tol.min(1e-8);
            let warm =
                crate::estimation::outer_optimizer::joint_warm_starts(&prev.eta_hats, &prev.kappas);
            let (ofv, ..) = agq_marginal_at(model, population, &prev.params, Some(&warm), &o);
            let obj = SaemObjective {
                kind,
                mc_standard_error: None,
                n_samples: None,
                n_nodes: Some(n_nodes),
                foce_ofv: prev.ofv,
            };
            Ok((ofv, obj, None))
        }
    }
}

/// The occasion label of each κ̂ in `kappas` (#3424), parallel to it: each fitted
/// subject's `iov_occasion_groups` labels, the order every estimator sizes its κ̂ by. A
/// subject with no κ̂ (its inner solve failed) gets none; a model without κ gives no labels.
fn kappa_occasion_labels(
    model: &CompiledModel, population: &Population, kappas: &[Vec<DVector<f64>>],
) -> Vec<Vec<u32>> {
    if model.n_kappa == 0 {
        return Vec::new();
    }
    population
        .subjects
        .iter()
        .zip(kappas)
        .map(|(s, k)| {
            if k.is_empty() {
                return Vec::new();
            }
            let labels = crate::stats::likelihood::iov_group_labels(s);
            debug_assert_eq!(labels.len(), k.len(), "κ̂ are sized by iov_occasion_groups");
            labels
        })
        .collect()
}

/// One fit of `population`, the records the estimators score (`scored_population`, #2778).
/// `all_records` is the same population with every record, for the data warnings and the
/// `[derived]` outputs, whose grids run past the last observation. `values` is
/// `all_records` before `fitted_population` pruned it: the covariate values the
/// `[derived]` and `[output]` columns read (#3456).
///
/// `start` is the multi-start index `init_params` was perturbed for (0 for a single fit).
fn fit_inner(
    model: &CompiledModel, population: &Population, all_records: &Population, values: &Population,
    init_params: &ModelParameters, options: &FitOptions, start: usize,
) -> Result<FitResult, EngineError> {
    // `SS=1` doses into a `zero_order()` compartment are lowered to the infusions they are
    // once, here, not by a clone of the subject in every walk (#2786). Validation has seen
    // the data as read.
    let attr_map = model.active_dose_attr_map();
    let lowered = crate::dosing::lower_population_zero_order_ss(population, attr_map);
    // The data as read: the data warnings below describe what the user wrote, not the lowered
    // infusions (`RATE=-2`, `D1`) the engines walk, which are absent from their data and model.
    let all_records_read: &Population = all_records;
    let all_lowered = (!std::ptr::eq(population, all_records))
        .then(|| crate::dosing::lower_population_zero_order_ss(all_records, attr_map));
    let all_records: &Population = match (&all_lowered, &lowered) {
        (Some(a), _) => &**a,
        (None, l) => &**l,
    };
    let population: &Population = &lowered;
    // The plans' keys read this fit's fingerprints instead of hashing per lookup.
    let _prints = crate::parser::model_parser::rhs_regcode::kernel_jit::register_held(
        model,
        &population.subjects,
        &init_params.theta_fixed,
    );
    // The fit's last phase boundary (#3077): whatever the last plan consumer is — the settle
    // check applies to integrated models only — the plans and every worker's caches go here,
    // before the registration above ends the scope.
    let _release_last_phase = crate::parser::model_parser::rhs_regcode::kernel_jit::ReleaseOnDrop;
    // LTBS needs the inner EBE loop converged tighter than the default for
    // reproducible standard errors (see `FitOptions::effective_inner_tol` /
    // `LTBS_FIT_INNER_TOL`). Resolve it once here so both the outer optimisation and
    // the covariance step (which reconverges tighter still via `effective_cov_inner_tol`)
    // work from the same tightened tolerance. `min` never loosens an explicit
    // user setting; non-LTBS models are untouched (same `options` reference).
    let ltbs_opts;
    let options = {
        let eff = options.effective_inner_tol(model.uses_closed_form_ltbs_inner());
        if eff < options.inner_tol {
            ltbs_opts = FitOptions { inner_tol: eff, ..options.clone() };
            &ltbs_opts
        } else {
            options
        }
    };
    let fit_start = Instant::now();
    let chain = options.method_chain();
    let n_stages = chain.len();
    // Compute up-front so we can both surface the warnings before the fit
    // starts (a long-running fit shouldn't bury a "this option is unused"
    // notice at the end) and carry them through into FitResult.warnings.
    // Model-aware: the `ode_*` solver knobs are framework-level for every *method*
    // but conditional on the *model* (#518) — on a model that never integrates they
    // are silently dropped, so say so rather than staying quiet.
    let mut pre_run_warnings = options.unsupported_keys_warnings_with_model(model);
    // Surface a "no method specified, defaulting to FOCEI" notice through the
    // same channel so it reaches both stderr and FitResult.warnings.
    if let Some(w) = options.method_default_warning() {
        pre_run_warnings.push(w);
    }
    // Covariate-NN regularization is applied by the FOCE-family outer
    // optimizers only. A programmatic caller (ferx-r sets the two fields
    // directly, bypassing `user_set_keys`) asking for it under SAEM / IMP /
    // Bayes / VI as the final stage would otherwise get an unregularized fit
    // with no signal at all.
    if let Some(w) = nn_regularization_unapplied_warning(model, options, &chain) {
        pre_run_warnings.push(w);
    }
    // Emitted whenever the chain runs SAEM, independent of `options.mu_referencing`:
    // the non-mu-referenced case is *most* at risk under SAEM when mu-centering is
    // off, so gating on the opt-in flag would silence the warning exactly when it
    // matters most (#621). This is assembled before the startup banner so verbose
    // runs show it before SAEM begins.
    if chain.iter().any(|&m| m == EstimationMethod::Saem) {
        // Resolve the groups the way `run_saem` will — the two gates it applies
        // first, then `resolve_covariate_mu_groups` itself, which drops a group
        // for weak IIV, a conflicting single-anchor pair or an all-FIXed theta
        // list. Mirroring only the two outer gates suppressed this warning for
        // the dropped groups, which is precisely where it is true (#918 review).
        // A MIXNUM-switched value the run takes into its closed form is
        // mu-referenced as well (#2458), through the same split `run_saem` uses.
        let mut active_group_eta_names =
            saem_active_covariate_group_etas(model, population, init_params, options);
        active_group_eta_names.extend(saem_active_mixture_switched_etas(
            model,
            init_params,
            options,
        ));
        if let Some(w) =
            saem_non_mu_referenced_individual_params_warning(model, &active_group_eta_names)
        {
            pre_run_warnings.push(if n_stages > 1 {
                format!("[SAEM] {w}")
            } else {
                format!("SAEM: {w}")
            });
        }
    }

    // RTTE (repeated time-to-event) fit under a Laplace-based method (FOCE/FOCEI/GN)
    // severely underestimates the frailty variance ω² at low event rates (Karlsson et
    // al. 2009: −91% to −96% bias below a 43% event rate). SAEM and IMP are unbiased.
    // Warn but keep Laplace available — it is fast and fine for fixed-effects or
    // high-event-rate RTTE. §3.3 of `plans/tte-survival-markov.md`. Two gates: (1) the
    // model carries a frailty (`n_eta > 0`); a fixed-effects RTTE fit has no ω² to
    // underestimate, so the warning would be spurious. (2) The **final/estimating** stage
    // must be Laplace-based — a warm-start chain like `[focei, imp]` or `[saem, focei]`
    // whose terminal estimator is SAEM/IMP is already unbiased and must not warn.
    // (`n_eta > 0` can over-fire on a joint model whose PK — not hazard — carries the
    // etas; that spurious *advisory* is preferable to probing the hazard, which silently
    // misses a covariate-gated frailty like `exp(ETA·WT)` and drops the warning entirely.)
    #[cfg(feature = "survival")]
    if model.has_rtte()
        && model.n_eta > 0
        && matches!(
            chain.last(),
            Some(
                EstimationMethod::Foce
                    | EstimationMethod::FoceI
                    | EstimationMethod::FoceGn
                    | EstimationMethod::FoceGnHybrid
            )
        )
    {
        pre_run_warnings.push(
            "RTTE fit under a Laplace-based method (FOCE/FOCEI/GN) can severely \
             underestimate the frailty variance ω² at low event rates (Karlsson et al. \
             2009). Prefer `method = saem` or `method = imp`; Laplace remains available \
             for fixed-effects or high-event-rate RTTE."
                .to_string(),
        );
    }

    // Capture thread count before chain runs (current_num_threads() reports
    // whichever Rayon pool is active — the scoped pool when threads=Some, else the
    // shared big-stack default pool this call was installed on).
    let n_threads_used = rayon::current_num_threads();

    // Initialise the per-iteration optimizer trace if requested. `finish()`
    // below is called **only** when this call actually installed a writer: the
    // trace state is a thread-local and `fit_inner` runs inside a shared Rayon
    // pool, so a `fit()` that blocks in `install` can have another fit's job
    // stolen onto its thread. An unconditional `finish()` there takes the
    // *other* fit's writer out from under it, and that fit's
    // `FitResult::trace_path` comes back `None` (observed in CI, where enough
    // fits run concurrently to make it near-certain). A fit that never asked
    // for a trace now leaves the thread-local alone.
    let mut trace_installed = false;
    if options.optimizer_trace {
        let path = trace_file_path();
        // Header carries one `val:<name>`/`grad:<name>` column per optimized
        // coordinate. The coordinate structure (and hence the names) is fixed
        // across a method chain, so the template's names serve every stage.
        let coord_names = crate::estimation::parameterization::coordinate_names(init_params);
        // Both outcomes follow the warning convention and go into
        // `FitResult.warnings` rather than straight to stderr — these were the
        // only two prints on the fit path that were not behind `verbose`
        // (#1115). The success line has to be a warning rather than a gated
        // `eprintln!`: the filename embeds the pid and a timestamp, so a quiet
        // caller that asked for a trace would otherwise have no way to learn
        // where it was written. A verbose run still sees both, via the
        // `pre_run_warnings` dump below.
        if let Err(e) = crate::estimation::trace::init(path.clone(), &coord_names) {
            pre_run_warnings.push(format!("could not open trace file {}: {}", path, e));
        } else {
            trace_installed = true;
            pre_run_warnings.push(format!("optimizer trace written to {}", path));
        }
    }

    // Reset gradient timing counters for this fit so FERX_TIME_GRADIENTS
    // readouts are per-call rather than cumulative across a long R session.
    let time_gradients = crate::estimation::inner_optimizer::GRADIENT_TIMINGS
        .arm(std::env::var("FERX_TIME_GRADIENTS").ok().as_deref());
    if time_gradients {
        crate::estimation::inner_optimizer::GRADIENT_TIMINGS.reset();
    }
    if options.verbose {
        let chain_str: Vec<&str> = chain.iter().map(|m| m.label()).collect();
        // rayon::current_num_threads() reports whichever pool par_iter would use
        // from the current call — the scoped pool when options.threads is Some,
        // otherwise the shared big-stack default pool. `fit_inner` runs inside
        // that pool (install_on_fit_pool), so this stays accurate in both paths.
        let n_threads = rayon::current_num_threads();
        let thread_word = if n_threads == 1 { "thread" } else { "threads" };
        if !pre_run_warnings.is_empty() {
            eprintln!("--- Warnings ---");
            for w in &pre_run_warnings {
                eprintln!("  * {}", w);
            }
            eprintln!();
        }
        eprintln!(
            "Starting estimation (chain: {}) on {} {}...",
            chain_str.join(" → "),
            n_threads,
            thread_word
        );
        eprintln!(
            "  {} subjects, {} observations",
            population.subjects.len(),
            population.n_scored_records()
        );
        eprintln!("  {} thetas, {} etas, {} sigmas", model.n_theta, model.n_eta, model.n_epsilon);
        // Report the route each method actually uses. Gradient-based estimators
        // (FOCE/FOCEI/GN) are driven by the inner-loop gradient; IMP consumes
        // the EBE Hessian built via that same route. SAEM is sampling-based, so
        // it reports its E-step kernel (MH/HMC) instead of a gradient route.
        // AGQ included: it runs the same inner EBE solve as FOCE/FOCEI (it only replaces
        // the *population* objective), so the inner analytic-vs-FD η-gradient route this
        // reports is exactly as relevant to it.
        let uses_gradient_route = chain.iter().any(|m| {
            matches!(
                m,
                EstimationMethod::Foce
                    | EstimationMethod::FoceI
                    | EstimationMethod::FoceGn
                    | EstimationMethod::FoceGnHybrid
                    | EstimationMethod::Imp
                    | EstimationMethod::Impmap
                    | EstimationMethod::Laplace
            )
        });
        if uses_gradient_route {
            eprintln!(
                "  gradient: {}",
                crate::estimation::inner_optimizer::gradient_route_summary(
                    model,
                    population,
                    options.gradient_method,
                )
            );
        }
        if chain.iter().any(|m| *m == EstimationMethod::Saem) {
            eprintln!(
                "  sampler:  {}",
                crate::estimation::saem::saem_sampler_summary_for(model, population, options)
            );
        }
    }

    // Model / estimation-option compatibility guards: SDE vs SAEM / GN / AD,
    // IMP chain placement, and trust-region vs IOV. Extracted into
    // `check_model_options` so `ferx check` reports the same incompatibilities;
    // here we stop at the first error to preserve fail-fast behavior and exact
    // error strings. (Per-CMT error models cannot reach the EKF path — the
    // parser rejects Form C `y[CMT=N]` readouts on SDE models — so an SDE model
    // is always single-endpoint here, which the EKF residual-variance
    // assumption in stats/likelihood.rs relies on.)
    let option_diags = check_model_options(model, options);
    first_error(&option_diags)?;

    // A free variance whose initial value packs onto the optimizer's own lower
    // rail (#1229). Evaluated on `init_params`, not `model.default_params`:
    // `--inits-from-nca` and the ferx-r override path both replace the parsed
    // inits, and it is the vector the optimizer actually starts from that gets
    // clamped. Placed here — before every population-dependent check — because
    // the predicate needs no data and fails identically for every method.
    first_error(&check_variance_init_rails(init_params, options))?;
    // #254: refuse a prior that cannot be applied, before any optimizer runs.
    // See `check_parameter_priors` for why an unapplied prior is an error and
    // not a warning.
    first_error(&crate::api::validation::check_parameter_priors(model, init_params, options))?;

    // An initial estimate that packs strictly outside its own box and is
    // silently clamped there (#1251). Computed **once**, into a local: it
    // returns a mix of errors (a θ outside the user's own declared range) and
    // warnings (the internal Ω / Σ / hidden-θ-cap rails, and that same θ on an
    // evaluation-only run, #2865), and `first_error`
    // consumes only the errors. The non-errors are pushed into
    // `accumulated_warnings` at the `option_diags` block below — which is not
    // declared until ~50 lines from here, so this cannot simply be inlined.
    // Getting that wrong reports every one of these from `ferx check` and drops
    // them silently from `fit()`, the #1033 failure mode.
    let start_box_diags = check_packed_start_in_box(init_params, options);
    first_error(&start_box_diags)?;

    // Pre-compute n_params (uses init_params, available before chain runs):
    // the coordinates the outer optimizer actually searches — neither FIX nor
    // a block + diagonal Ω structural zero (`CompiledModel::free_packed_dim`).
    let held_mask = crate::estimation::parameterization::packed_fixed_mask(init_params);
    // What the covariance step differentiates: a `profile`d block's levels (#1065) are
    // re-profiled inside its stencil, not stenciled, so its cost and its scale routing
    // read the structural count.
    let profiled = model.indiv_param_partials.theta_blocks().profiled_theta_indices();
    let n_params_pre = held_mask
        .iter()
        .enumerate()
        .filter(|&(i, &b)| !b && profiled.binary_search(&i).is_err())
        .count();

    // Probe NLopt algorithm availability only when global_search will actually
    // run — otherwise the CRS2-LM warning is misleading for users who never
    // requested it.
    let nlopt_missing = if options.global_search { probe_nlopt_algorithms() } else { Vec::new() };

    // Covariance step cost warning: fire before chain so user sees it
    // immediately. The count is checked arithmetic, so an absurd parameter
    // count cannot wrap and produce a bogus estimate; on overflow we still warn
    // but suppress the numeric estimate. No note at all when the step will run
    // an estimator that builds no `R` (#1803).
    // The route is predicted from the covariance step's own scope walk (#2054): no note on
    // the analytic R-matrix.
    let covariance_route = crate::estimation::covariance::predicted_r_route(model, options);
    let covariance_cost = crate::estimation::covariance::pre_fit_covariance_cost(
        n_params_pre,
        options,
        !model.priors.is_empty(),
        covariance_route,
    );
    let covariance_n_evals_estimated = covariance_cost.flatten();

    // Compute observation time range from the population.
    let obs_time_range: Option<(f64, f64)> = {
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        for s in &population.subjects {
            for &t in &s.obs_times {
                if t < mn {
                    mn = t;
                }
                if t > mx {
                    mx = t;
                }
            }
        }
        if mn.is_finite() {
            Some((mn, mx))
        } else {
            None
        }
    };

    // Run each stage in sequence, feeding params forward.
    let mut stage_params: ModelParameters = init_params.clone();
    let mut result: Option<crate::estimation::outer_optimizer::OuterResult> = None;
    // The last estimating stage's own result where it ran on the twin in normal scores.
    let mut twin_run = None;
    // Whether that stage summed over the intervals between the likelihood's jumps.
    let mut jumps_split = false;
    // A θ that it fitted interval by interval, which has no standard error.
    let mut step_theta: Option<usize> = None;
    let mut accumulated_warnings: Vec<String> = model.parse_warnings.clone();
    accumulated_warnings.extend(pre_run_warnings);
    // Data-reader warnings (W_ADDL_MISSING_II, W_IOV_OCC_MISSING, W_MISSING_DV,
    // W_CMT_DEFAULTED, …) accumulated by read_nonmem_csv into
    // population.warnings. The list is illustrative, not exhaustive — every code
    // the reader emits is in the `src/diagnostics.rs` registry table, which is the
    // one place that has to stay complete.
    //
    // Through the shared filter, so `ferx check` suppresses exactly what `fit()`
    // does — see `reader_warning_suppressed`.
    accumulated_warnings
        .extend(crate::api::validation::reported_reader_warnings(model, options, population));

    // Inner-gradient FD-fallback notice for the gradient-driven methods: if some
    // (but not all) subjects fall outside the analytic (adjoint) scope, surface
    // it through warnings (not just the startup banner) per the AGENTS.md rule.
    if chain.iter().any(|m| {
        matches!(
            m,
            EstimationMethod::Foce
                | EstimationMethod::FoceI
                | EstimationMethod::FoceGn
                | EstimationMethod::FoceGnHybrid
                | EstimationMethod::Imp
                | EstimationMethod::Impmap
                | EstimationMethod::Laplace
        )
    }) {
        if let Some(w) = crate::estimation::inner_optimizer::fd_fallback_warning(
            model,
            population,
            &init_params.theta,
        ) {
            accumulated_warnings.push(w);
        }
    }

    // The outer-gradient FD-fallback notice (#1154) is *not* emitted here. It reports
    // which subjects actually took the per-subject reconverged-FD outer gradient, which
    // is only knowable once the gradient has run — `outer_optimizer::optimize_population`
    // owns the runtime log and pushes the warning onto its own `OuterResult::warnings`.
    // A probe at this point would have to guess a parameter point, and the provider's
    // declines are parameter-dependent (an EBE off a strict mode, a non-finite plan result),
    // so a guess reports fallbacks that never happen.

    // Emit NLopt / covariance warnings before any work starts.
    accumulated_warnings.extend(nlopt_missing.iter().cloned());

    // Data-dependent warnings: malformed steady-state rows, EVID=3/4 resets
    // under an SDE model, and a negative typical-value lag time. Extracted into
    // `check_model_data_warnings` so `ferx check` reports the same findings;
    // message text is unchanged. Probed against `population` (not the pruned
    // copy) and `init_params`, matching the historical inline checks.
    for d in check_model_data_warnings(model, all_records_read, init_params) {
        accumulated_warnings.push(d.message);
    }
    // Fit-only, so not in the bundle above that `simulate()` shares (#2459). Reads the
    // censoring method through `bloq_in_force`, armed by `fit_unstamped` (#1824).
    if let Some(d) =
        crate::api::validation::check_zero_dv_magnitude_only(model, all_records_read, init_params)
    {
        accumulated_warnings.push(d.message);
    }
    // Warning-severity *option* diagnostics (e.g. W_GN_NO_RANDOM_EFFECTS, #1006):
    // the findings worth saying but not worth refusing, since an option *combination*
    // may well have been chosen deliberately. `first_error` above consumes only
    // errors, so without this a warning added to `check_model_options` is reported by
    // `ferx check` and silently dropped by `fit()` — the same treatment
    // `check_model_data_warnings` gets, one line up. Reuses the `option_diags` already
    // computed for `first_error`; re-calling `check_model_options` here would emit
    // every one of these twice.
    for d in option_diags.iter().filter(|d| !d.is_error()) {
        accumulated_warnings.push(d.message.clone());
    }
    // The warning half of the packed-start-in-box check (#1251) — the internal
    // Ω / Σ / hidden-θ-cap rails, a value the packer moved, and a θ outside its
    // declared range on an evaluation-only run (#2865). Its error half was consumed by `first_error`
    // above, on the same `Vec`, for exactly the reason the comment above gives.
    for d in start_box_diags.iter().filter(|d| !d.is_error()) {
        accumulated_warnings.push(d.message.clone());
    }
    // Experimental-feature notices (data-independent; see check_experimental_features).
    for d in check_experimental_features(model) {
        accumulated_warnings.push(d.message);
    }
    // A `[covariate_nn]` started with no `init` (#1561). Reads the caller's start, so
    // a warm start from a fitted point stays quiet.
    #[cfg(feature = "nn")]
    for d in crate::api::validation::check_nn_bare_output_start(model, &init_params.theta) {
        accumulated_warnings.push(d.message);
    }
    // A `[covariate_nn]` input the data drive into saturation (#2549).
    #[cfg(feature = "nn")]
    for d in crate::api::validation::check_nn_input_scale(model, all_records_read) {
        accumulated_warnings.push(d.message);
    }
    if let Some(note) =
        crate::estimation::covariance::pre_fit_covariance_cost_note(n_params_pre, covariance_cost)
    {
        accumulated_warnings.push(note);
    }

    // inits_from_nca: derive NCA-based starting values before the optimizer
    // loop, using the strategy the user selected (nca / nca_sweep / nca_ebe).
    if let Some(method) = options.inits_from_nca {
        // The `?` is defensive, not reachable through `fit()`: both checks `inits_from_nca`
        // can fail on are in `check_model_data_rule`, whose first error `fit()` has already
        // returned before entering this function. No test covers it for that reason.
        let suggested = crate::suggest_start::inits_from_nca(model, population, method)?;
        // These replace `init_params`, so its perturbation is applied to them instead.
        stage_params = start_point(&suggested.params, start, options);
        accumulated_warnings.extend(suggested.warnings);
    }

    // Capture initial parameter values after NCA override so the stored
    // values reflect what the optimizer actually started from.  Placed here
    // rather than at the top of the function so that inits_from_nca-derived
    // values are captured correctly (init_params is never mutated; only
    // stage_params is updated by the NCA block above).
    let theta_init = stage_params.theta.clone();
    let omega_init = stage_params.omega.matrix.clone();
    let sigma_init = stage_params.sigma.values.clone();

    let mut total_iterations: usize = 0;
    let mut is_result: Option<ImportanceSamplingResult> = None;
    // `Some` once a SAEM stage's `ofv` was replaced by its IS / quadrature −2 log L (#2973).
    let mut saem_objective: Option<SaemObjective> = None;
    // Which stage last **wrote** `result.ofv` — i.e. who owns the number this fit
    // will publish as `FitResult::ofv` (#1303).
    //
    // It cannot be derived from the chain, and both obvious guesses are wrong on
    // a real configuration:
    //
    //   * `chain.last()` — an `imp_eval_only` stage deliberately does **not**
    //     touch `result`; its importance-sampled −2 log L goes to
    //     `FitResult::importance_sampling`, and the preceding estimator's
    //     objective stays in `ofv`. So `method = [vi, imp]` + `imp_eval_only`
    //     publishes *VI's* objective, under IMP's name.
    //   * `final_method` (the last **estimating** stage) — an AGQ readout stage is
    //     evaluation-only *and* replaces `prev.ofv` with its quadrature marginal,
    //     so `method = [focei, laplace]` + `agq_eval_only` publishes the
    //     eval-only stage's objective, not the estimator's.
    //
    // The two evaluation-only families differ in exactly this, so the only
    // honest answer is to record it where the write happens. Consumed by the
    // non-finite-objective gate, whose one exemption (`publishes_no_objective`:
    // VI's deliberate `NaN` under `vi_final_ofv = none`) is a statement about
    // *whose* objective this is — naming the wrong stage either demotes a
    // perfectly good VI fit or exempts a real objective from the gate.
    //
    // `None` only until the first stage writes one.
    let mut objective_stage: Option<EstimationMethod> = None;
    // The options of the stage that owns the published objective, so the post-fit ODE
    // tolerance check (#2994) re-scores *that* objective under that stage's own method,
    // `n_agq` and inner settings — an estimating Laplace stage tightens `inner_tol`, which the
    // top-level options do not carry (#2994 review r2). `None` while no stage the check can
    // re-score owns it.
    let mut objective_stage_opts: Option<FitOptions> = None;
    // A VI stage's result must survive later stages of a chain: `method = [vi, imp]`
    // is the *recommended* way to finish a VI fit, and reading `vi` off only the
    // final stage would silently discard it exactly when it was used correctly.
    let mut vi_result: Option<crate::types::ViResult> = None;
    // Which stage produced `vi_result`, so a later *estimating* stage can be recorded on
    // it. See `ViResult::superseded_by`: the block is kept (a trailing `agq_eval_only`
    // readout is the recommended way to finish a VI fit) but must not read as though it
    // described the parameters the fit ends up reporting.
    let mut vi_stage_idx: Option<usize> = None;
    // The methods running as pure likelihood evaluators for this fit. Chain-wide, not
    // per-stage, so it is built once here and read both inside the loop and after it.
    let eval_only_methods: Vec<EstimationMethod> = options.eval_only_methods();
    // Per-stage convergence wall time, parallel to `chain`/`method_chain`
    // (#713). Excludes the covariance step, which is timed separately below
    // and only ever runs on the last estimating stage.
    let mut method_wall_times_secs: Vec<f64> = Vec::with_capacity(n_stages);
    let mut covariance_wall_time_secs: f64 = 0.0;
    // #426: the scoring settings of the stage that produced the estimates — the last stage
    // that estimates (not a trailing evaluator), whose options also ran the inline
    // covariance step — falling back to the last stage run for a chain of evaluators only. Taken from `stage_opts`, not
    // `options`: a quadrature stage tightens its own `inner_tol`.
    let mut estimating_scoring: Option<crate::ScoringSettings> = None;
    let mut last_scoring: Option<crate::ScoringSettings> = None;

    // ── Checkpoint / restart (#755) ──────────────────────────────────────────
    // With a checkpoint path configured, resume from a compatible saved
    // checkpoint (unless it fails the model/data integrity or layout check) and
    // arm the periodic writer. `start_stage` skips chain stages that were
    // already completed before the interruption.
    //
    // Clear any sink left active by a *previous* fit on this (pooled) worker
    // thread that returned early with an error and so never hit
    // `finish_success`. Without this, a subsequent checkpoint-disabled fit —
    // which skips `init` below — would inherit the stale sink and leak writes /
    // removals to the old path.
    crate::io::checkpoint::abandon();
    let mut start_stage = 0usize;
    if options.checkpoint {
        if let Some(ckpt_path) = options.checkpoint_path.as_deref() {
            let coord_names = crate::estimation::parameterization::coordinate_names(init_params);
            if let Some(cp) = crate::io::checkpoint::load(ckpt_path) {
                // Resume only when both integrity hashes are present *and* match.
                // Treating absent hashes (None == None) as a match would let a
                // run resume with no integrity guarantee at all — exactly the
                // stale-state resume this check exists to prevent. The file
                // runner always supplies both hashes; a direct `fit()` caller
                // that omits them simply starts fresh.
                let hashes_present = cp.model_hash.is_some()
                    && cp.data_hash.is_some()
                    && options.checkpoint_model_hash.is_some()
                    && options.checkpoint_data_hash.is_some();
                let hashes_match = cp.model_hash == options.checkpoint_model_hash
                    && cp.data_hash == options.checkpoint_data_hash;
                let hashes_ok = hashes_present && hashes_match;
                let layout_ok = cp.coord_names == coord_names
                    && cp.stage_idx < n_stages
                    && cp.packed.len()
                        == crate::estimation::parameterization::packed_len(init_params);
                // #1617 review round 8: and the recorded objective has to be one. A file
                // written by a build predating #1617 can hold the EBE guard's *rejection
                // penalty* instead of an objective — those writes are gated on a feasible
                // evaluation now, but the gate cannot reach a file that already exists, and
                // nothing else here would refuse it: `SCHEMA_VERSION` is unchanged (the
                // layout is compatible) and `ferx_version` is recorded but not compared. Its
                // `packed` is then the scaled midpoint of the declared bounds, so a resume
                // would adopt that as its own start and report it — #1617's point defect,
                // surviving an upgrade.
                //
                // Identified **structurally**, by where the point sits, and only then by
                // its magnitude. Round 9 of review killed the magnitude-only version,
                // rightly: `Checkpoint::ofv` means different things per method — for SAEM it
                // is an arbitrary iteration's conditional NLL, not an objective at a minimum
                // — and `ofv_is_valid` admits finite values up to `1e14`, so a threshold
                // alone would refuse (and the first version *deleted*) a legitimate
                // large-objective or early-SAEM checkpoint, throwing away hours of progress.
                //
                // The fingerprint is exact instead: `guard_penalty_value` is minimised at the
                // centre of the box, and that centre is scale-free — `c_s · scale =
                // (lower + upper) / 2` — so a penalty checkpoint's `packed` is the midpoint
                // of the *packed* bounds in every coordinate. Measured on the unfixed code:
                // `[-1.956011463563535, 1.9560115078359035, -2.4e-8, -1.5]` against exact
                // midpoints `[-1.956011502714073, 1.956011502714073, 0.0, -1.5]`, agreeing to
                // 4e-8, which is where the 1e-6 relative tolerance comes from. Requiring the
                // magnitude *as well* makes a false positive need a `>= GUARD_PENALTY_BASE`
                // objective **and** the box centre in every coordinate at once; `>=` rather
                // than `<` so a `NaN` ofv does not satisfy it.
                let start = crate::estimation::parameterization::pack_with_bounds(init_params);
                let packed_bounds = &start.bounds;
                let at_box_centre = cp.packed.len() == packed_bounds.lower.len()
                    && cp.packed.iter().enumerate().all(|(i, &x)| {
                        let c = (packed_bounds.lower[i] + packed_bounds.upper[i]) / 2.0;
                        (x - c).abs() <= 1e-6 * (1.0 + c.abs())
                    });
                let objective_ok = !(at_box_centre
                    && cp.ofv >= crate::estimation::outer_optimizer::GUARD_PENALTY_BASE);
                // #3768: a build before it could move a `FIX` value, and the file then holds
                // the moved one. Its free estimates and finished stages belong to that other
                // model, so the file is refused, not patched. 1e-6 as above: a held value
                // differs from the model's by the round-off of the optimizer's scaling only.
                let moved_fix = (0..start.packed.len()).filter(|_| layout_ok).find(|&i| {
                    let (x, held) = (cp.packed[i], start.packed[i]);
                    let unmoved = (x - held).abs() <= 1e-6 * (1.0 + held.abs());
                    start.fixed[i] && !unmoved
                });
                if hashes_ok && layout_ok && objective_ok && moved_fix.is_none() {
                    stage_params =
                        crate::estimation::parameterization::unpack_params(&cp.packed, init_params);
                    start_stage = cp.stage_idx;
                    let banner = format!(
                        "Resuming from checkpoint {}: stage {}/{} ({}), iteration {}, OFV {:.4}. \
                         Pass --clean to start fresh.",
                        ckpt_path,
                        cp.stage_idx + 1,
                        n_stages,
                        chain.get(cp.stage_idx).map(|m| m.label()).unwrap_or("?"),
                        cp.iter,
                        cp.ofv,
                    );
                    if options.verbose {
                        eprintln!("{banner}");
                    }
                    accumulated_warnings.push(banner);
                } else {
                    // Provably stale/incompatible = hashes present but different,
                    // or a layout mismatch. Only then delete the file. When hashes
                    // are simply unavailable we can't prove staleness, so we start
                    // fresh but keep the checkpoint (a later run that does supply
                    // hashes may still use it; a successful fit removes it anyway).
                    // Deliberately **not** `|| !objective_ok` (#1617 review round 9). This
                    // block's own rule is that deletion requires *proof* of staleness — "when
                    // hashes are simply unavailable we can't prove staleness, so we start
                    // fresh but keep the checkpoint" — and a fingerprint, however tight, is an
                    // inference. Refusing to resume already closes the defect; deleting is the
                    // half that cannot be undone if the inference is ever wrong, and it buys
                    // nothing, because a successful fit removes the file through
                    // `finish_success` anyway. The cost of keeping it is one warning per run.
                    let stale = (hashes_present && !hashes_match) || !layout_ok;
                    let reason = if hashes_present && !hashes_match {
                        "model or data changed since it was written"
                    } else if !layout_ok {
                        "its parameter layout does not match this model"
                    } else if !objective_ok {
                        "it holds the EBE guard's rejection penalty at the midpoint of \
                         the parameter bounds, so the run that wrote it had no feasible \
                         evaluation; the file is kept but not resumed from"
                    } else if let Some(i) = moved_fix.filter(|_| hashes_ok) {
                        &format!(
                            "it holds another value for the `FIX` parameter {} than the model, \
                             as a run of an earlier ferx version could write",
                            coord_names[i]
                        )
                    } else {
                        "its model/data integrity hashes are unavailable"
                    };
                    let msg =
                        format!("Ignoring checkpoint {} ({}); starting fresh.", ckpt_path, reason);
                    if options.verbose {
                        eprintln!("{msg}");
                    }
                    accumulated_warnings.push(msg);
                    if stale {
                        crate::io::checkpoint::remove(ckpt_path);
                    }
                }
            }
            crate::io::checkpoint::init(
                ckpt_path.to_string(),
                env!("CARGO_PKG_VERSION").to_string(),
                options.checkpoint_model_hash.clone(),
                options.checkpoint_data_hash.clone(),
                chain.iter().map(|m| m.label().to_string()).collect(),
                coord_names,
                options.checkpoint_interval_secs,
            );
        }
    }

    // A stage held the residual variance at the prediction for `η = 0` (#3767).
    let mut foce_at_zero = false;
    for (stage_idx, &method) in chain.iter().enumerate() {
        // Resume: stages before the checkpoint's stage are already done. Record
        // zero wall time for them so `method_wall_times_secs` stays parallel to
        // `chain` (downstream reporting zips the two).
        if stage_idx < start_stage {
            method_wall_times_secs.push(0.0);
            continue;
        }
        if crate::cancel::is_cancelled(&options.cancel) {
            return Err(EngineError::uncoded("cancelled by user"));
        }
        crate::io::checkpoint::set_stage(stage_idx);
        let stage_start = std::time::Instant::now();
        let mut stage_opts = options.clone();
        stage_opts.method = method;
        stage_opts.methods = Vec::new();
        // Per-stage interaction flag: FOCEI=on, FOCE=off, others inherit from user options.
        stage_opts.interaction = crate::types::interaction_for(method, options.interaction);
        foce_at_zero |= matches!(
            method,
            EstimationMethod::Foce | EstimationMethod::FoceGn | EstimationMethod::FoceGnHybrid
        ) && EbeVariance::for_options(&stage_opts, model)
            == EbeVariance::Population;
        // AGQ resolves `auto` to L-BFGS, because it *has* a gradient: the analytic
        // posterior-weighted score over the quadrature nodes (`estimation::agq`), with the
        // reconverged-FD gradient as the always-correct fallback.
        //
        // BOBYQA — what `resolve_auto` hands every other FD-only fit — **false-converges**
        // on this objective (the #317 failure mode): on warfarin it stops 0.015 OFV units
        // above the optimum at the default `inner_tol`, and *worsens* to 0.18 as `inner_tol`
        // is tightened, because a smoother objective merely lets its trust-region stopping
        // rule trip sooner (63 -> 34 evaluations, still reporting "converged"). Its ω
        // estimates land ~3% off NONMEM LAPLACIAN. L-BFGS on the analytic gradient matches
        // NONMEM to 4-5 significant figures on every parameter, in 0.39 s against FOCEI's
        // 0.29 s. See docs/estimation/agq.qmd. An explicit `optimizer = ...` is honoured.
        stage_opts.optimizer = stage_optimizer_request(method, stage_opts.optimizer);
        // The **quadrature** methods need a tighter EBE than plain FOCE/FOCEI: their analytic
        // grid gradient assumes b̂ is exactly the mode (Bartlett identity), so a loose b̂ from
        // a poor start yields a non-descent direction that stalls the outer optimizer.
        // Measured on warfarin (#251): the shared default 1e-5 fails to converge from a 1.3×
        // start, while 1e-8 is robust across realistic starts at negligible cost near the
        // optimum (the OFV is insensitive to inner_tol there). This is anchor-independent —
        // `focei` with `n_agq > 1` reuses the same mode-dependent gradient (#251 review #3),
        // so it needs the tighter EBE too; only plain FOCE/FOCEI (`agq_nodes() == None`, whose
        // Gauss-Newton `log|H̃|` is forgiving of a loose b̂) keeps the looser default. `.min`
        // so an explicit tighter `inner_tol` is preserved.
        if stage_opts.agq_nodes().is_some() {
            stage_opts.inner_tol = stage_opts.inner_tol.min(1e-8);
        }
        // Run the covariance step (and SIR) only on the last *estimating* stage,
        // so a chain doesn't recompute the expensive FD covariance after every
        // method (#615). See `is_last_estimating_stage` for the eval-only-IMP rule.
        let is_last_estimating = is_last_estimating_stage(&chain, stage_idx, &eval_only_methods);
        if !is_last_estimating {
            stage_opts.run_covariance_step = false;
            stage_opts.sir = false;
        }
        // Bayesian estimation reports posterior credible intervals, not a
        // Hessian-based covariance matrix; the FD covariance / SIR steps are
        // meaningless (and wasteful) for it.
        if matches!(method, EstimationMethod::Bayes) {
            stage_opts.run_covariance_step = false;
            stage_opts.sir = false;
        }
        // FOCE without interaction under a density (#2669 review): the Sheiner–Beal marginal
        // integrates η as Gaussian, so it takes the conditional form instead, and its OFV is
        // not like-for-like with the Gaussian twin's FOCE OFV.
        if model.has_densities()
            && !stage_opts.interaction
            && matches!(
                method,
                EstimationMethod::Foce | EstimationMethod::FoceGn | EstimationMethod::FoceGnHybrid
            )
            && !accumulated_warnings.iter().any(|w| w.starts_with("W_DENSITY_FOCE_CONDITIONAL"))
        {
            accumulated_warnings.push(
                "W_DENSITY_FOCE_CONDITIONAL: FOCE without interaction scores a `density` random \
                 effect with the conditional (FOCEI-style) form, because the Sheiner–Beal \
                 marginal it uses for Gaussian models integrates η as Gaussian. Its OFV is \
                 therefore not comparable with the FOCE OFV of a Gaussian model; use FOCEI \
                 (`interaction = true`) for both models when comparing them."
                    .to_string(),
            );
        }
        // A stage that reads the prior's curvature runs on the twin in normal scores where a
        // density has none.
        let scores = normal_scores::of_stage(model, &stage_params, method, &stage_opts);
        let lowered = scores.map(|s| s.lower(&stage_params));
        if scores.is_some() && (stage_opts.run_covariance_step || stage_opts.sir) {
            if let Some(note) =
                normal_scores::kink_covariance(model, &stage_params, &mut stage_opts)
            {
                accumulated_warnings.push(note);
            }
        }
        let keep_samples = stage_opts.saem_conddist_keep_samples;
        if let (Some(_), EstimationMethod::Saem) = (scores, method) {
            stage_opts.saem_conddist_keep_samples = true;
        }
        let (run_model, run_params) = match (scores, &lowered) {
            (Some(s), Some(p)) => (&s.model, p),
            _ => (model, &stage_params),
        };
        // A stage whose terms are normal at a mode sums over the intervals between the jumps.
        let split = jump_classes::of_stage(run_model, population, run_params, &stage_opts);
        accumulated_warnings.extend(split.warnings);
        jumps_split = split.splits;
        let run_params = split.params.as_ref().unwrap_or(run_params);
        // A density with a kink or an edge (#2669 review, finding 1): the covariance step
        // differentiates the FOCE/FOCEI/AGQ objective, which reads a prior curvature such a
        // kind does not have, and SIR's proposal is that step's matrix. Skipped, with the
        // reason, rather than reported as standard errors.
        if scores.is_none() && (stage_opts.run_covariance_step || stage_opts.sir) {
            if let Some((k, eta)) = crate::stats::eta_density::kink_kind(model, &stage_params) {
                stage_opts.run_covariance_step = false;
                stage_opts.sir = false;
                if !accumulated_warnings.iter().any(|w| w.starts_with("W_DENSITY_NO_COVARIANCE")) {
                    accumulated_warnings.push(density_no_covariance_warning(k.name(), &eta));
                }
            }
        }
        // `of_run`, not `from_options`: a model stamped `gradient = fd` (or an SDE model)
        // ran this stage on finite differences under `Auto` options, and the record must
        // say so (#1835).
        let stage_scoring = crate::ScoringSettings::of_run(model, &stage_opts);
        // `is_last_estimating` is also true for the literal last stage when that stage is an
        // evaluator (`agq_eval_only` / `imp_eval_only`): only a stage that estimates may
        // write the record, or a trailing Laplace readout's 1e-8 replaces the 1e-5 the
        // inline covariance step ran at.
        if is_last_estimating && !eval_only_methods.contains(&method) {
            estimating_scoring = Some(stage_scoring.clone());
        }
        last_scoring = Some(stage_scoring);

        if options.verbose && n_stages > 1 {
            eprintln!("\n── Stage {}/{}: {} ──", stage_idx + 1, n_stages, method.label());
        }

        // AGQ evaluation-only stage (`agq_eval_only`): not an estimator. Reconverges the
        // EBEs at the incoming parameters, evaluates the adaptive-Gauss–Hermite marginal
        // there, and overwrites only the reported OFV — the preceding stage's parameters,
        // EBEs and Hessians stay canonical.
        //
        // The EBEs are recomputed rather than reused because adaptive quadrature centres its
        // grid on the conditional mode and scales it by the posterior Hessian; a mode carried
        // over from a method that never converged one (VI reports variational means, not
        // modes) would put the grid in the wrong place. Deterministic throughout, which is
        // the whole point relative to `method = [..., imp]` with `imp_eval_only`.
        if method == EstimationMethod::Laplace && stage_opts.agq_eval_only {
            // Warm from the preceding stage's joint mode, κ̂ included, so an IOV subject does
            // not restart κ at 0 (#2261).
            let warm = result.as_ref().filter(|_| scores.is_none()).map(|r| {
                crate::estimation::outer_optimizer::joint_warm_starts(&r.eta_hats, &r.kappas)
            });
            use crate::estimation::outer_optimizer::OuterResult;
            let mut evaluated = if run_params.mixture.is_some() {
                // The class-marginal, as a Laplace stage that takes no step reports it.
                let at_start = FitOptions { outer_maxiter: 0, ..stage_opts.clone() };
                optimize_population(run_model, population, run_params, &at_start)
            } else {
                let warm = warm.as_deref();
                let (ofv, eta_hats, h_matrices, kappas) =
                    agq_marginal_at(run_model, population, run_params, warm, &stage_opts);
                OuterResult {
                    ofv,
                    eta_hats,
                    h_matrices,
                    kappas,
                    // Not a verdict yet: the standalone arm below gates one.
                    converged: false,
                    ..OuterResult::from_params(run_params.clone())
                }
            };
            // This stage writes `result.ofv` on both branches, so it owns the
            // published objective even though it estimates nothing (#1303).
            objective_stage = Some(method);
            objective_stage_opts = Some(stage_opts.clone());
            match result.as_mut() {
                // Chained: keep the estimator's parameters and replace only the OFV, so the
                // reported objective is the quadrature marginal at the point it reached.
                Some(prev) => prev.ofv = evaluated.ofv,
                // Standalone: there is nothing to preserve, so this becomes the canonical
                // result at the (unchanged) initial parameters.
                None => {
                    // #1303: no optimizer ran, so "converged" here only ever
                    // meant "the quadrature evaluated". It must still not claim
                    // success at an objective that is `NaN` or a sentinel —
                    // `agq_population_nll` can return either on a subject whose
                    // timeline or variance is degenerate.
                    let mut converged = true;
                    let gate_warning =
                        crate::estimation::outer_optimizer::gate_converged_on_objective(
                            &mut converged,
                            evaluated.ofv,
                        );
                    let warnings = gate_warning.into_iter().collect();
                    let evaluated = OuterResult { converged, warnings, ..evaluated };
                    twin_run = scores.map(|s| (s, normal_scores::kept(&evaluated)));
                    result = Some(match scores {
                        Some(s) => normal_scores::lift(s, evaluated, &stage_params),
                        None => evaluated,
                    });
                }
            }
            method_wall_times_secs.push(stage_start.elapsed().as_secs_f64());
            continue;
        }

        // IMP evaluation-only stage (`imp_eval_only`, NONMEM `IMP EONLY=1`): not an
        // estimator. Consumes the previous stage's params / EBEs / Hessians,
        // writes its result to `is_result`, and skips the params/result update at
        // the bottom of the loop so the preceding stage's `OuterResult` continues
        // to be the canonical one. The default estimating IMP path is handled by
        // the `EstimationMethod::Imp` arm of the `match method` below.
        if method == EstimationMethod::Imp && stage_opts.imp_eval_only {
            // Standalone IMP (no preceding estimator): evaluate the EBEs/Hessians
            // at the initial parameters so IMP can report the −2 log L there.
            // This synthetic stage also becomes the canonical `OuterResult` so
            // the rest of the fit (sdtab, FitResult) sees the (unchanged) params.
            if result.is_none() {
                let mu_k = crate::estimation::parameterization::compute_mu_k(
                    model,
                    &stage_params.theta,
                    stage_opts.mu_referencing,
                );
                // Scored by `pop_nll(.., stage_opts.interaction)` below, so the EBEs follow
                // that marginal's residual-variance convention (#1722).
                let (eta_hats, h_matrices, _stats, kappas) =
                    crate::estimation::inner_optimizer::run_inner_loop_warm_seeded(
                        model,
                        population,
                        &stage_params,
                        stage_opts.inner_maxiter,
                        stage_opts.inner_tol,
                        None,
                        Some(&mu_k),
                        stage_opts.min_obs_for_convergence_check as usize,
                        stage_opts.inner_restarts,
                        crate::estimation::inner_optimizer::InnerHessianSeed::None,
                        &stage_opts,
                        crate::estimation::inner_optimizer::PrevEtas::Placeholder,
                    );
                let nll = crate::estimation::outer_optimizer::pop_nll(
                    model,
                    population,
                    &stage_params,
                    &eta_hats,
                    &h_matrices,
                    &kappas,
                    stage_opts.interaction,
                );
                // #1303 — as in the AGQ arm above: an evaluation-only stage still
                // publishes a `(converged, ofv)` pair, and must not claim the
                // first at a `NaN` or sentinel value of the second.
                //
                // Only *this* branch owns the objective. The chained branch below
                // (a preceding estimator exists) writes `is_result` and leaves
                // `result.ofv` alone, so `objective_stage` must stay pointing at
                // that estimator — which is the #1303 review's P1.
                objective_stage = Some(method);
                objective_stage_opts = None;
                let ofv = 2.0 * nll;
                let mut converged = true;
                let gate_warning = crate::estimation::outer_optimizer::gate_converged_on_objective(
                    &mut converged,
                    ofv,
                );
                result = Some(crate::estimation::outer_optimizer::OuterResult {
                    ofv,
                    converged,
                    eta_hats,
                    h_matrices,
                    kappas,
                    warnings: gate_warning.into_iter().collect(),
                    // No covariance step on an evaluation-only stage, so no estimator to name (#1382).
                    ..crate::estimation::outer_optimizer::OuterResult::from_params(
                        stage_params.clone(),
                    )
                });
            }
            let prev = result.as_ref().expect(
                "IMP stage: prior OuterResult must exist (synthesised above when standalone)",
            );
            // Mixture (#985): evaluate the class-marginal IS objective
            // −2 Σ log Σ_k p_ik L_ik (per-class MAP + IS, combined), rather than
            // the single-population marginal.
            let is_call = if model.mixture.is_some() {
                crate::estimation::importance_sampling::run_importance_sampling_mixture(
                    model,
                    population,
                    &prev.params,
                    &stage_opts,
                )
            } else {
                crate::estimation::importance_sampling::run_importance_sampling(
                    model,
                    population,
                    &prev.params,
                    &prev.eta_hats,
                    &prev.h_matrices,
                    &prev.kappas,
                    &stage_opts,
                )
            };
            match is_call {
                Ok(r) => {
                    // Surface a *separate* warning for any subject whose
                    // ESS-fraction collapsed to zero. These are already in
                    // `low_ess_subjects` (assuming threshold > 0), but
                    // complete proposal collapse is qualitatively distinct
                    // from merely-low ESS — each collapsed subject inflates
                    // the reported MC SE by ~1 unit (see Geweke variance
                    // fallback in `importance_sampling.rs`).
                    let collapsed: Vec<&str> = r
                        .low_ess_subjects
                        .iter()
                        .filter(|(_, f)| *f <= 0.0)
                        .map(|(id, _)| id.as_str())
                        .collect();
                    if !collapsed.is_empty() {
                        let preview = if collapsed.len() <= 5 {
                            collapsed.join(", ")
                        } else {
                            let head = collapsed[..5].join(", ");
                            format!("{} (+{} more)", head, collapsed.len() - 5)
                        };
                        let msg = format!(
                            "IMP: {} subject(s) had ESS = 0 (proposal collapse): {}. \
                             The reported MC SE is inflated by ~1 per collapsed subject; \
                             consider raising `imp_samples` or `imp_proposal_df`, \
                             or check the EBE/Hessian quality of these subjects.",
                            collapsed.len(),
                            preview
                        );
                        accumulated_warnings.push(if n_stages > 1 {
                            format!("[IMP] {}", msg)
                        } else {
                            msg
                        });
                    }
                    if let Some(msg) =
                        crate::estimation::importance_sampling::marginal_reliability_warning(&r)
                    {
                        accumulated_warnings.push(if n_stages > 1 {
                            format!("[IMP] {}", msg)
                        } else {
                            msg
                        });
                    }
                    // `[saem, imp]` + `imp_eval_only` is NONMEM's `SAEM` → `IMP EONLY=1`
                    // workflow spelled out: as NONMEM's final `$EST` step's value does, its IS
                    // value becomes the reported objective under `saem_ofv = saem` (the
                    // default) or `imp` (#2973). This is the terminal stage (validation), so
                    // nothing later overwrites it.
                    let after_saem =
                        chain[..stage_idx].iter().rev().find(|m| !eval_only_methods.contains(m))
                            == Some(&EstimationMethod::Saem);
                    if after_saem
                        && matches!(stage_opts.saem_ofv, SaemOfv::Saem | SaemOfv::Imp)
                        && r.minus2_log_likelihood.is_finite()
                    {
                        if let Some(prev) = result.as_mut() {
                            saem_objective = Some(SaemObjective {
                                kind: SaemOfv::Imp,
                                mc_standard_error: Some(r.mc_standard_error),
                                n_samples: Some(r.n_samples),
                                n_nodes: None,
                                foce_ofv: prev.ofv,
                            });
                            prev.ofv = r.minus2_log_likelihood;
                        }
                    }
                    is_result = Some(r);
                }
                Err(e) => {
                    accumulated_warnings.push(if n_stages > 1 {
                        format!("[IMP] {}", e)
                    } else {
                        format!("IMP: {}", e)
                    });
                }
            }
            method_wall_times_secs.push(stage_start.elapsed().as_secs_f64());
            continue;
        }

        let stage_result = match method {
            EstimationMethod::Saem => {
                saem::run_saem(run_model, population, run_params, &stage_opts)
                    .map_err(EngineError::uncoded)?
            }
            EstimationMethod::Impmap => {
                // Warm-start the first MAP inner loop from the preceding stage's
                // EBEs when chained (e.g. [focei, impmap] / [saem, impmap]).
                let warm = normal_scores::warm_etas(scores, run_params, result.as_ref());
                crate::estimation::impmap::run_impmap_stage(
                    run_model,
                    population,
                    run_params,
                    warm.as_deref(),
                    &stage_opts,
                )
                .map_err(EngineError::uncoded)?
            }
            EstimationMethod::FoceGn | EstimationMethod::FoceGnHybrid => {
                let gn = |p: &ModelParameters, o: &FitOptions| {
                    crate::estimation::gauss_newton::run_foce_gn(model, population, p, o)
                };
                let result = gn(&stage_params, &stage_opts);
                // #2506: GN publishes no `left_init`, so a run that did not move is
                // probed. GN reports `n_iterations = maxiter` however early it stopped,
                // so there is no "rest of the budget" to read: the probe gets a fresh
                // `outer_maxiter`.
                crate::estimation::outer_optimizer::verify_unmoved_start(
                    model,
                    population,
                    &stage_params,
                    &stage_opts,
                    result,
                    stage_opts.outer_maxiter,
                    |x, _| crate::estimation::gauss_newton::gn_scale(x, &stage_opts),
                    gn,
                )
            }
            EstimationMethod::Imp => {
                // Estimating IMP (NONMEM `METHOD=IMP`). The evaluation-only path
                // (`imp_eval_only`) is handled by the IMP branch above and never
                // reaches here. Warm-start from the preceding stage's EBEs when
                // chained (e.g. [saem, imp]).
                let warm = normal_scores::warm_etas(scores, run_params, result.as_ref());
                crate::estimation::impmap::run_imp_stage(
                    run_model,
                    population,
                    run_params,
                    warm.as_deref(),
                    &stage_opts,
                )
                .map_err(EngineError::uncoded)?
            }
            EstimationMethod::Bayes => {
                crate::estimation::bayes::run_bayes(model, population, &stage_params, &stage_opts)
                    .map_err(EngineError::uncoded)?
            }
            EstimationMethod::Vi => {
                crate::estimation::vi::run_vi(run_model, population, run_params, &stage_opts)
                    .map_err(EngineError::uncoded)?
            }
            // #1065: a `profile`d block takes its own outer loop over the structural
            // parameters; `check_profiled_levels` has refused every method but foce, focei
            // and laplace at one node. A run that did not leave its start is probed
            // (#2591), as on every other outer optimizer.
            _ if !model.indiv_param_partials.theta_blocks().profiled_names().is_empty() => {
                floor_escaped(run_model, population, run_params, &stage_opts, |p, o| {
                    crate::estimation::profile::optimize_profiled_probed(
                        run_model, population, p, o,
                    )
                })
            }
            _ => {
                let run = |p: &ModelParameters, o: &FitOptions| {
                    floor_escaped(run_model, population, p, o, |p, o| {
                        optimize_population(run_model, population, p, o)
                    })
                };
                // A θ that moves a jump without a random effect is fitted interval by interval.
                match split.line.as_ref().filter(|_| stage_opts.outer_maxiter > 0) {
                    Some(line) => {
                        let (r, said) =
                            line.fit(run_model, population, run_params, &stage_opts, run);
                        accumulated_warnings.push(said);
                        step_theta = Some(line.theta());
                        r
                    }
                    None => run(run_params, &stage_opts),
                }
            }
        };
        twin_run = scores.map(|s| (s, normal_scores::kept(&stage_result)));
        let mut stage_result = match scores {
            Some(s) => {
                let at = stage_result.params.theta.clone();
                let mut lifted = normal_scores::lift(s, stage_result, &stage_params);
                normal_scores::lift_cond_dist(s, model, &at, &mut lifted, keep_samples);
                lifted
            }
            None => stage_result,
        };
        if split.params.is_some() {
            stage_result.params.mixture = None;
            stage_result.mixture_posteriors = None;
        }

        let stage_cov_secs = stage_result.covariance_wall_time_secs;
        method_wall_times_secs
            .push((stage_start.elapsed().as_secs_f64() - stage_cov_secs).max(0.0));
        covariance_wall_time_secs += stage_cov_secs;

        if stage_result.vi.is_some() {
            vi_result = stage_result.vi.clone();
            vi_stage_idx = Some(stage_idx);
        }
        stage_params = stage_result.params.clone();
        total_iterations += stage_result.n_iterations;
        for w in
            stage_result.warnings.iter().filter(|w| keep_gn_zero_eta_warning(w, is_last_estimating))
        {
            accumulated_warnings.push(if n_stages > 1 {
                format!("[{}] {}", method.label(), w)
            } else {
                w.clone()
            });
        }
        // An estimating stage replaces the whole `OuterResult`, objective included,
        // so it becomes the owner of the published `ofv` (#1303).
        objective_stage = Some(method);
        objective_stage_opts = Some(stage_opts.clone());
        result = Some(stage_result);

        // SAEM's reported objective (#2973): by default NONMEM's SAEM objective (SAEMOBJ),
        // or by `saem_ofv` the importance-sampled / quadrature −2 log L; the FOCE/Laplace
        // value moves to `SaemObjective::foce_ofv`. A chain that carries its own evaluator
        // stage after SAEM (`imp_eval_only` / `agq_eval_only`) is explicit and handled by
        // that stage; an eval-only flag naming a method the chain does not run is inert and
        // does not count. Best-effort like the IMP marginal below: a model the evaluator
        // cannot score keeps the FOCE/Laplace `ofv`, with a warning.
        if method == EstimationMethod::Saem
            && is_last_estimating
            && stage_idx + 1 == chain.len()
            && stage_opts.saem_ofv != SaemOfv::Focei
        {
            let prev = result.as_mut().expect("stage result was just set");
            let mut tried = stage_opts.saem_ofv;
            let outcome = loop {
                let attempt = saem_reported_objective(model, population, prev, &stage_opts, tried)
                    .and_then(|x| {
                        if x.0.is_finite() {
                            Ok(x)
                        } else {
                            Err(format!("the value is not finite ({})", x.0))
                        }
                    });
                match attempt {
                    Ok(x) => break Some(x),
                    Err(e) if tried == SaemOfv::Saem => {
                        accumulated_warnings.push(format!(
                            "saem_ofv = saem unavailable ({e}); reporting the importance-sampled \
                             −2 log L instead."
                        ));
                        tried = SaemOfv::Imp;
                    }
                    Err(e) if tried == SaemOfv::Agq => {
                        accumulated_warnings.push(format!(
                            "saem_ofv = agq unavailable ({e}); reporting the importance-sampled \
                             −2 log L instead."
                        ));
                        tried = SaemOfv::Imp;
                    }
                    Err(e) => {
                        accumulated_warnings.push(format!(
                            "SAEM objective: importance-sampled −2 log L skipped ({e}); \
                             reporting the FOCE/Laplace OFV."
                        ));
                        break None;
                    }
                }
            };
            if let Some((ofv, obj, is)) = outcome {
                if let Some(msg) = is
                    .as_ref()
                    .and_then(crate::estimation::importance_sampling::marginal_reliability_warning)
                {
                    accumulated_warnings.push(msg);
                }
                prev.ofv = ofv;
                saem_objective = Some(obj);
                is_result = is;
            }
        }

        // NONMEM-comparable IMP / IMPMAP objective. The reported `OuterResult.ofv`
        // is a final FOCE *Laplace* pass (kept for cross-method AIC/BIC
        // comparability, like SAEM). NONMEM `METHOD=IMP` instead reports the
        // importance-sampling Monte-Carlo *marginal* −2 log L (the `.ext` #OBJV).
        // Evaluate that marginal at the final estimates and surface it alongside
        // on `FitResult.importance_sampling`, so callers comparing to NONMEM read
        // the matching number. Best-effort: a failure (e.g. SDE, IOV without
        // Ω_iov, n_eta = 0) leaves the field unset with a warning, never aborts.
        //
        // Keyed on the last *estimating* stage: a trailing evaluator leaves these
        // parameters reported, and an `agq_eval_only` stage replaces only `ofv`, so
        // the marginal is still what shows whether they collapsed (#2652). A trailing
        // `imp_eval_only` stage repeats the evaluation and its result wins.
        if is_last_estimating && matches!(method, EstimationMethod::Imp | EstimationMethod::Impmap)
        {
            let r = result.as_ref().expect("stage result was just set");
            let (scored_model, r) = normal_scores::scored(model, twin_run.as_ref(), r);
            let marg_call = crate::estimation::impmap::evaluate_final_marginal(
                scored_model,
                population,
                &r,
                &stage_opts,
                method,
            );
            match marg_call {
                Ok(is) => {
                    if let Some(msg) =
                        crate::estimation::importance_sampling::marginal_reliability_warning(&is)
                    {
                        accumulated_warnings.push(if n_stages > 1 {
                            format!("[{}] {}", method.label(), msg)
                        } else {
                            msg
                        });
                    }
                    is_result = Some(is);
                }
                Err(e) => accumulated_warnings.push(if n_stages > 1 {
                    format!("[{}] marginal −2 log L eval skipped: {}", method.label(), e)
                } else {
                    format!("marginal −2 log L eval skipped: {}", e)
                }),
            }
        }
    }

    if crate::cancel::is_cancelled(&options.cancel) {
        return Err(EngineError::uncoded("cancelled by user"));
    }

    let mut result = result.expect("method chain must have at least one stage");
    // A density with a kink or an edge (#2669 review, finding 1): the FOCE/Laplace pass an
    // IMP / IMPMAP fit reports, and the one SAEM keeps as a diagnostic, read a prior
    // curvature the kind does not have. IMP reports its importance-sampling marginal
    // instead, which scores the prior itself; no number is reported where none is valid.
    let mut ofv_is_importance_sampling = false;
    // A SAEM run on the twin scored its objectives on a normal prior.
    let saem_on_twin = twin_run.is_some() && chain.last() == Some(&EstimationMethod::Saem);
    let kink = crate::stats::eta_density::kink_kind(model, &stage_params);
    if let Some((k, eta)) = kink.filter(|_| !saem_on_twin) {
        // The last estimating stage, or the evaluator of an evaluation-only run.
        let last = chain
            .iter()
            .rev()
            .copied()
            .find(|m| !eval_only_methods.contains(m))
            .or_else(|| chain.last().copied());
        if let Some(o) = saem_objective.as_mut() {
            o.foce_ofv = f64::NAN;
        }
        // A trailing `agq_eval_only` stage's quadrature is the reported `ofv`, and it
        // integrates the prior itself: it stands.
        let reports_laplace = !options.agq_eval_only
            && (matches!(last, Some(EstimationMethod::Imp | EstimationMethod::Impmap))
                || (last == Some(EstimationMethod::Saem) && saem_objective.is_none()));
        if reports_laplace {
            match is_result.as_ref().filter(|is| is.minus2_log_likelihood.is_finite()) {
                Some(is) => {
                    result.ofv = is.minus2_log_likelihood;
                    ofv_is_importance_sampling = true;
                }
                None => {
                    result.ofv = f64::NAN;
                    accumulated_warnings.push(format!(
                        "W_DENSITY_NO_OBJECTIVE: `{eta}` follows `density {}`, which has a kink \
                         or an edge, so the FOCE/Laplace objective does not apply to it, and no \
                         importance-sampling −2 log L was evaluated to report instead: `ofv` is \
                         NaN and there is no AIC or BIC. See the warning above for why the \
                         marginal is missing.",
                        k.name()
                    ));
                }
            }
        }
    }
    // Estimation is over: its plans go before the post-fit phases record their own, so the
    // post-fit peak replaces the estimation plateau instead of stacking on it (#3077).
    crate::parser::model_parser::rhs_regcode::kernel_jit::release_fit_plans();
    // Overwrite with chain-aware totals
    result.n_iterations = total_iterations;

    // Mark a VI block that a later *estimating* stage has overtaken. The block is kept —
    // a trailing `agq_eval_only` / `imp_eval_only` readout is how a VI fit is meant to be
    // finished, and the per-subject variational covariance is the only one in the result —
    // but on `method = [vi, focei]` everything on it describes VI's parameter point, not
    // the one the fit reports. `is_last_estimating_stage` is the same predicate the loop
    // used, so trailing evaluators do not count as superseding.
    if let (Some(vi), Some(idx)) = (vi_result.as_mut(), vi_stage_idx) {
        if !is_last_estimating_stage(&chain, idx, &eval_only_methods) {
            let by = chain[idx + 1..]
                .iter()
                .rposition(|m| !eval_only_methods.contains(m))
                .map(|off| chain[idx + 1 + off].label().to_string());
            if let Some(by) = by {
                vi.superseded_by = Some(by.clone());
                accumulated_warnings.push(format!(
                    "VI: the reported theta/Omega/sigma come from the later {by} stage, but \
                     the vi block (eta_means, eta_covs, ELBO, elbo_tightness_ratio) still \
                     describes the parameter point VI ended on. Read it there, or run VI as the \
                     last estimating stage (a trailing agq_eval_only / imp_eval_only readout does \
                     not move the estimates)."
                ));
            }
        }
    }

    result.warnings = accumulated_warnings;

    // Thread warnings (post-chain, uses n_threads_used captured above): where the count
    // came from, an unusable `RAYON_NUM_THREADS`, oversubscribed cores (#2800, #1811), and
    // more workers than subjects.
    result.warnings.extend(crate::pool::fit_thread_warnings(
        options.threads,
        n_threads_used,
        population.subjects.len(),
        chain.iter().any(|&m| m == EstimationMethod::Saem),
    ));

    // Compute per-subject diagnostics. For a mixture (#985) each subject's
    // diagnostics are evaluated under its own MIXEST class: `result.eta_hats` are
    // the winning class's EBEs, so predictions built with `MIXNUM` at the class-1
    // default would mix a class-2 η̂ with class-1 typical values.
    let mixest_classes: Option<Vec<usize>> =
        result.mixture_posteriors.as_ref().map(|mp| mp.mixest.clone());
    // Report the last estimating stage using the same evaluator classification as
    // covariance and diagnostics. Neither evaluation-only IMP nor an AGQ readout
    // changes the estimator that produced the parameters. Preserve the full chain.
    let final_method = chain
        .iter()
        .rev()
        .copied()
        .find(|m| !eval_only_methods.contains(m))
        .unwrap_or(*chain.last().expect("chain non-empty"));
    // Every post-fit computation scores the marginal the last estimating stage optimised
    // (#1710): sdtab CWRES, the M3 warning, SIR and its fallback, and the recorded
    // `FitResult::interaction`. The stage loop set each stage's flag from its method; the
    // top-level `options.interaction` is only what non-FOCE stages inherit, and it defaults
    // to `true`, so reading it here scored a `method = foce` fit's SIR weights under the
    // FOCEI objective — 151 units away from the FOCE one at warfarin_iov's estimates, and an
    // SIR ESS of 4.9 / 1000 where the fitted marginal gives 396. Shadowed, so no reader below
    // can reach the unresolved flag.
    let post_opts = FitOptions {
        interaction: crate::types::interaction_for(final_method, options.interaction),
        ..options.clone()
    };
    let options = &post_opts;

    // ODE models run this pass under solver-statistics collection (#1080 Part B): it is the one
    // production sweep that integrates every subject at the final estimates through the
    // ordinary dispatch, so it is where `min_dt` clamps and `auto`'s escalation/rejection
    // decisions can be observed without threading a stats sink through every predictor. Costs
    // one thread-local read per segment on the ODE path and nothing at all elsewhere.
    //
    // The scope used to be opened *here*, around the call. It is now opened per subject inside
    // it and the counters come back as a return value, because the pass is parallel over
    // subjects (#1329) and `SolverStatsScope` is thread-local — a scope held on this thread
    // would have reported zero of everything. The `bool` is what the `.then()` used to decide.
    let ode_model = integrates_odes(model);
    // A quadrature objective's own `(n_agq, anchor)`, so each subject's contribution is its
    // term (#3149). Not a mixture's: its class-marginal is not split by subject.
    let agq_term = objective_stage_opts
        .as_ref()
        .filter(|_| mixest_classes.is_none())
        .and_then(|o| Some((o.agq_nodes()?, o.hessian_anchor())));
    // Resolved above (`post_opts`), and read once for both subject passes.
    let interaction = options.interaction;
    let t_subject_results = std::time::Instant::now();
    // Read before the pass, which counts its own.
    let unfinished_during_fit = crate::ode::solver::unfinished_solves_of_run();
    // The SS non-convergence notes this fit reports are this pass's, at its estimates (#1522).
    let ((mut subjects, ode_solver_stats), ss_notes) = crate::dosing::ss_notes_at_estimates(|| {
        compute_subject_results(
            model,
            population,
            &result.params,
            &result.eta_hats,
            &result.h_matrices,
            &result.kappas,
            interaction,
            mixest_classes.as_deref(),
            agq_term,
            ode_model,
        )
    });
    if let Some((s, on)) = &twin_run {
        let (scored, _) = compute_subject_results(
            &s.model,
            population,
            &on.params,
            &on.eta_hats,
            &on.h_matrices,
            &on.kappas,
            interaction,
            mixest_classes.as_deref(),
            agq_term,
            false,
        );
        for (own, twin) in subjects.iter_mut().zip(scored) {
            own.ofv_contribution = twin.ofv_contribution;
        }
    }
    if jumps_split {
        let at = objective_stage_opts.as_ref().unwrap_or(options);
        let classes = mixest_classes.as_deref();
        let (model, on) = normal_scores::scored(model, twin_run.as_ref(), &result);
        let left = jump_classes::rescore(model, population, &on.params, at, classes, &mut subjects);
        let new = left.filter(|w| !result.warnings.contains(w));
        result.warnings.extend(new);
    }
    result.warnings.extend(ss_notes);
    let subject_results_wall_time_secs = t_subject_results.elapsed().as_secs_f64();
    // No second, sensitivity sweep here (#3076). One used to run the analytic η-Hessian per
    // subject at the estimates, for the one counter an `f64` pass cannot set,
    // `auto_stiff_rejected_jets` — but the derivative solves are compiled plans whose ODE loops
    // integrate on the value lane, where the jet clause cannot fire either, so it read zero
    // while costing gigabytes on a large ODE model.

    // Mixture (#977 Phase 5): thread the converged per-subject posteriors onto
    // each SubjectResult so output.rs can emit the PMIX_1..PMIX_K and MIXEST
    // columns. MIXEST is stored 1-based to match the NONMEM `MIXEST` convention.
    if let Some(mp) = &result.mixture_posteriors {
        for (sr, (pmix, mixest)) in subjects.iter_mut().zip(mp.pmix.iter().zip(mp.mixest.iter())) {
            sr.pmix = Some(pmix.clone());
            sr.mixest = Some(mixest + 1);
        }
        // #2907: a fit that ends with two classes merged, or one class empty, has fewer
        // distinct classes than `nsub` — often a local optimum the user should know about.
        let collapse = crate::estimation::mixture::merged_classes_from(&mp.class_nll, &mp.pmix);
        result.warnings.extend(crate::estimation::mixture::merged_classes_warning(&collapse));
    }

    // Post-fit: compute [derived] and [output] columns, and populate per_obs_tad
    // (with individual lagtime) for the mandatory TAD column in output.rs.
    if !model.derived_exprs.is_empty() || !model.output_columns.is_empty() || model.has_dose_lag() {
        compute_extra_output_columns(
            model,
            all_records,
            values,
            &result.params.theta,
            &result.kappas,
            &mut subjects,
            mixest_classes.as_deref(),
        );
    }

    // Post-fit: simulation-based NPDE / NPD diagnostics (issue #260). Opt-in via
    // `[fit_options] npde_nsim`; skipped entirely when 0 so the common path pays
    // nothing. Subjects are built in population order, so the zip aligns.
    if options.npde_nsim > 0 {
        let (per_subj, npde_warnings) = crate::stats::npde::compute_npde_npd_diag(
            model,
            population,
            &result.params,
            options.npde_nsim,
            options.npde_seed,
            // `population` already carries the labels a derived `iov_occasion` rule gives
            // (`fitted_population`), so there is no rule to apply here (#1980).
            None,
            options.npde_match,
        )?;
        // The reference distribution's flip-flop count (#1928) has no other channel: the
        // η = 0 refusal and the #785 EBE warning never see the reference draws. So do the
        // counts of subjects left without an NPDE (#3573). Not the no-occasion warning:
        // that one is the fit's own, already reported for the fit.
        result.warnings.extend(npde_warnings.into_iter().filter(|w| {
            ["W_SIMULATED_FLIP_FLOP", "W_NPDE_CENSORED_SUBJECTS", "W_NPDE_RANK_DEFICIENT"]
                .iter()
                .any(|code| w.starts_with(code))
        }));
        for (sr, sn) in subjects.iter_mut().zip(per_subj) {
            sr.npde = sn.npde;
            sr.npd = sn.npd;
            sr.epred = sn.epred;
            sr.pwres = sn.pwres;
        }
    }

    // The single-event time-to-event records' npde (#1889), from draws of their own, so
    // the Gaussian scores above are what they are without it. A model with no TTE
    // endpoint makes no call. An input the score would be wrong on (repeated events,
    // competing risks, left truncation, an interval-censored record) and a failed
    // reference simulation are a warning, never a failed fit: those fits succeeded
    // before the score existed.
    #[cfg(feature = "survival")]
    if options.npde_nsim > 0 && !model.tte_cmts().is_empty() {
        let (scores, npde_warnings) = crate::stats::npde::compute_tte_npde_for_fit(
            model,
            population,
            &result.params,
            options.npde_nsim,
            options.npde_seed,
            None,
        );
        if let Some(per_subj) = scores {
            // One score per record, in `tte_rows` order; a subject with no TTE record
            // has neither. Zipped by subject, never flattened.
            for (sr, scores) in subjects.iter_mut().zip(per_subj) {
                for (row, score) in sr.tte_rows.iter_mut().zip(scores) {
                    row.npde = score.npde;
                }
            }
        }
        result.warnings.extend(npde_warnings);
    }

    let n_obs = population.n_scored_records();
    // #1065: a profiled block's levels are held from the optimizer but estimated from
    // the data, so they count — the profiled and unprofiled fits of one model report one
    // `n_parameters` and one BIC.
    let counted_mask = crate::model_selection::counted_held_mask(model, init_params, &held_mask);
    let n_params = counted_mask.iter().filter(|&&b| !b).count();

    // Parameter priors (#254). `result.ofv` is the clean −2LL that every
    // optimizer reports (the penalty is excluded from it by construction), so
    // the prior half is recomputed here at the final estimate and the two are
    // published separately.
    //
    // `ofv` becomes the **penalized total** — the objective that was actually
    // minimised, and the quantity NONMEM's `$PRIOR` also reports — so a
    // converged minimum, a ΔOFV between two priored models, and the printed
    // "Final OFV" all mean the same thing. `ofv_prior` is exactly zero for an
    // unpriored fit, which is every fit that existed before this feature, so
    // nothing moves there.
    //
    // **AIC and BIC keep using `ofv_data`.** A penalized objective is not a log
    // likelihood, and an information criterion computed from one is not an
    // information criterion — it would silently reward a tighter prior.
    let prior_set = crate::estimation::outer_optimizer::build_prior_set(model, &result.params);
    let packed_final = crate::estimation::parameterization::pack_params(&result.params);
    let ofv_prior = prior_set.penalty(&packed_final);
    let prior_summary = prior_set.summarize(&packed_final);
    let ofv_data = result.ofv;
    let ofv = ofv_data + ofv_prior;
    // The SAEM objective (`saem_ofv = saem`) is NONMEM's SAEMOBJ, not a likelihood: no
    // information criterion exists for it, so AIC/BIC are `None` (#2973). Every other
    // reported objective (FOCE/Laplace, IS, AGQ) is a likelihood and they are built from it.
    let ic_ofv: Option<f64> = match &saem_objective {
        Some(o) if o.kind == SaemOfv::Saem => None,
        _ => Some(ofv_data),
    };
    // A non-finite value (a VI fit with no objective, a record-free BIC) is `None` too: one
    // way to say "no information criterion", and a `.fitrx` round trip that is lossless.
    let aic = ic_ofv.map(|o| o + 2.0 * n_params as f64).filter(|v| v.is_finite());
    // BIC = ofv_data + k·ln(n), n every scored record (Gaussian and non-Gaussian), so an
    // endpoint-only fit's BIC is finite.
    let bic = ic_ofv
        .filter(|_| n_obs > 0)
        .map(|o| o + n_params as f64 * (n_obs as f64).pln())
        .filter(|v| v.is_finite());
    // Delattre class tally behind the BIC variants (#1177): the same packed
    // held mask `n_params` was counted from, split by segment.
    let bic_inputs =
        crate::model_selection::bic_inputs_for(model, init_params, &counted_mask, n_obs);
    debug_assert_eq!(
        bic_inputs.n_free(),
        n_params,
        "BIC class tally must partition the free packed parameters"
    );

    // Extract SEs from covariance matrix using converged parameter values
    let (mut se_theta, se_omega, se_sigma, se_kappa) =
        extract_standard_errors(&result.covariance_matrix, &result.params);
    // A θ fitted interval by interval has a set of intervals and no standard error.
    if let Some(se) = se_theta.as_mut().zip(step_theta).and_then(|(se, k)| se.get_mut(k)) {
        *se = f64::NAN;
    }
    let se_residual_correlations =
        extract_residual_correlation_se(&result.covariance_matrix, &result.params);
    let se_mixture_overrides =
        crate::api::extract_mixture_override_se(&result.covariance_matrix, &result.params);

    // Optional SIR step
    let mut warnings = std::mem::take(&mut result.warnings);
    // Warnings emitted *typed at source* (with a `details` payload) rather than
    // string-classified. Seeded into `FitResult.warnings_structured`;
    // `rebuild_warnings_structured` prefers these over re-classifying the string.
    let mut native_warnings: Vec<WarningEntry> = Vec::new();

    // A `[derived]` IPRED/PRED read on a dense model grid (#3423) for a subject whose
    // prediction engine has no readouts: NaN, said once.
    warnings.extend(crate::pk::readouts::dense_unsupported_warning(model, &all_records.subjects));
    // Warn when [derived] expressions that reference compartments[i] will
    // silently evaluate to NaN due to unsupported model/subject configurations.
    // Gate on `uses_compartments` so that a `[derived]` block with only IPRED/DV
    // integrals (no compartment references) does not emit spurious CMT warnings.
    if model.derived_exprs.iter().any(|s| s.uses_compartments) {
        // IOV (kappa) subjects: the predict_iov path does not compute compartment
        // states — they stay as vec![] so compartments[i] yields NaN.
        if result.kappas.iter().any(|ks| !ks.is_empty()) {
            warnings.push(
                "W_DERIVED_CMT_IOV_UNSUPPORTED: subjects with IOV (kappa) parameters \
                 do not have compartment states available; [derived] expressions that \
                 reference compartments[i] evaluate to NaN for those subjects."
                    .to_string(),
            );
        }
        // Time-varying individual parameters (TV covariates, or a `TIME`-reading
        // individual-parameter program): NaN states on the analytical engine,
        // approximate ones on the ODE engine. Decided per subject on the engine that
        // actually serves it (#1855).
        warnings.extend(derived_cmt_time_varying_warnings(
            model,
            all_records,
            &result.params.theta,
            &result.eta_hats,
            &result.kappas,
        ));
        // Analytical model with EVID=3/4 resets: superposition is invalid across
        // reset boundaries. Per-obs compartment states are empty (→ NaN) and the
        // grid-integral path also returns NaN for affected sessions.
        // ODE models with resets are handled correctly (ode_dense_solve_states applies
        // the reset as a break-point); this warning is analytical-only.
        //
        // An `[odes] init(...)` re-seeded at a reset reads the reset row's own snapshot
        // in the state pass, as `ipred` does (#1133, #2133); only the disposition stays
        // at the first-observation snapshot, which W_DERIVED_CMT_TV_ODE above covers.
        // A reset on the subject's first record is a no-op, so its states exist (#3094).
        if model.ode_spec.is_none() && all_records.subjects.iter().any(|s| s.has_effective_resets())
        {
            warnings.push(
                "W_DERIVED_CMT_RESET_ANALYTICAL: analytical model with EVID=3/4 \
                 reset events — compartment states and compartment-based integrals \
                 are not available for subjects with resets; [derived] expressions \
                 that reference compartments[i] evaluate to NaN for those subjects. \
                 Use an ODE model if compartment states across resets are required."
                    .to_string(),
            );
        }
        // Analytical model with an [initial_conditions] baseline (#521): ipred is
        // init-aware, but the superposition state reconstruction does not seed the
        // baseline amount into the compartment vectors, so per-obs states (and the
        // grid-integral path) return empty (→ NaN) rather than report amounts that
        // disagree with ipred.
        if model.ode_spec.is_none() && !model.analytical_init.is_empty() {
            warnings.push(
                "W_DERIVED_INIT_ANALYTICAL: analytical model with an \
                 [initial_conditions] baseline — compartment states are not \
                 available for baseline models (predictions are exact); [derived] \
                 expressions that reference compartments[i] evaluate to NaN. Use an \
                 ODE model with init(...) in [odes] if compartment amounts are required."
                    .to_string(),
            );
        }
        // Analytical model with a dose into a compartment the superposition state
        // helper cannot express — a zero-order input into the oral depot (#400),
        // or any bolus outside compartment 1 / infusion outside central (#375).
        // ipred is exact (those subjects reroute to the event-driven walk), but
        // per-obs compartment states return empty (→ NaN) rather than report
        // silently-wrong amounts.
        if model.ode_spec.is_none()
            && all_records
                .subjects
                .iter()
                .any(|s| crate::pk::dose_needs_event_walk(model.pk_model, s))
        {
            warnings.push(
                "W_DERIVED_CMT_ORAL_DEPOT_INFUSION_ANALYTICAL: analytical model with a \
                 dose the closed-form superposition cannot place — a zero-order input \
                 into the oral depot (RATE=-2 D1 / infusion into compartment 1), or a \
                 bolus into a compartment other than 1, or an infusion into a \
                 non-central compartment — compartment states are not available for \
                 those subjects (predictions are exact); [derived] expressions that \
                 reference compartments[i] evaluate to NaN for them. Use an ODE model \
                 if per-compartment amounts are required."
                    .to_string(),
            );
        }
    }

    // M3 censoring under non-interaction FOCE is a consistent Sheiner–Beal fit (the
    // censored rows leave the linearized marginal and re-enter as `−logΦ` at the
    // population variance; plain FOCE no longer promotes censored subjects to interaction
    // — non-IOV since #367, IOV since #591). It is a *different optimum* from FOCEI-M3,
    // mirroring NONMEM `METHOD=1 LAPLACE` with vs without `INTER`. Since M3 is run with
    // interaction in most practice, surface the non-interaction choice so a user does not
    // report FOCE-M3 estimates while expecting the FOCEI-M3 ones (#599). Gated on
    // `final_method`, not `options.method` (the chain's last stage): under `[foce, imp]` +
    // `imp_eval_only` the estimates are FOCE-M3 though the last stage is IMP (#1726).
    if matches!(model.bloq_in_force(), BloqMethod::M3)
        && matches!(final_method, EstimationMethod::Foce | EstimationMethod::FoceGn)
        && !options.interaction
        && population.subjects.iter().any(|s| s.has_censored_observation())
    {
        warnings.push(
            "M3 censoring under FOCE uses non-interaction (Sheiner–Beal) semantics; \
             FOCE-M3 and FOCEI-M3 are different optima (as in NONMEM METHOD=1 LAPLACE \
             with vs without INTER). Set method=focei for interaction semantics, or method=laplace \
             with n_agq > 1 under proportional or combined error (#2647)."
                .to_string(),
        );
    }
    // SIR and its fallback score every draw with the objective the last estimating stage
    // minimised — its method as well as its interaction flag (#1755) — through the same
    // builder `run_sir` uses on the fit, so the two cannot drift. `post_opts` alone keeps
    // the top-level `method`: on a chain `[focei, laplace]` that weighted the Laplace
    // estimates with the FOCEI objective. Its inner-loop and ODE settings are the producing
    // stage's record too, overwritten onto the top-level options (#1806): a quadrature stage
    // ran at `inner_tol <= 1e-8`, and the draws are re-solved at what the objective was
    // minimised at. So `sir_settings.scoring == scoring_settings` on every fit. One binding
    // feeds both the SIR run and its non-PD fallback below. Always `Some`: `method_chain()` is
    // never empty, a checkpoint resume requires `stage_idx < n_stages`, and every stage that
    // runs writes `last_scoring` before it can exit.
    let scoring_settings = estimating_scoring.or(last_scoring);
    let sir_opts = crate::estimation::fit_inputs::scoring_options(
        final_method,
        options.interaction,
        &scoring_settings
            .as_ref()
            .expect("every stage that runs records its scoring settings")
            .overwrite(options),
    );
    // The SIR draws re-solve each EBE from the fit's joint mode, κ̂ included, as `run_sir`
    // does from the stored fit and the fallback below does, so an IOV draw does not restart
    // κ at 0 (#2261).
    let (scored_model, scored) = normal_scores::scored(model, twin_run.as_ref(), &result);
    let (split, _) =
        jump_classes::for_standard_errors(scored_model, population, &scored.params, &sir_opts);
    let scored_params = split.as_ref().unwrap_or(&scored.params);
    let sir_warm =
        crate::estimation::outer_optimizer::joint_warm_starts(&scored.eta_hats, &scored.kappas);
    let keep_draws = sir_opts.sir_keep_samples;
    // A run on the twin is lifted draw by draw.
    let sir_opts = FitOptions { sir_keep_samples: keep_draws || twin_run.is_some(), ..sir_opts };
    let lift_sir = |sir| match &twin_run {
        Some((s, on)) => normal_scores::lift_sir(s, sir, &on.params, &result.params, keep_draws),
        None => sir,
    };
    let sir_result = if options.sir && !crate::cancel::is_cancelled(&options.cancel) {
        if let Some(ref cov) = scored.covariance_matrix {
            if options.verbose {
                eprintln!("\nRunning SIR...");
            }
            match crate::estimation::sir::run_sir_core(
                scored_model,
                population,
                scored_params,
                &sir_warm,
                cov,
                result.ofv,
                &sir_opts,
            ) {
                Ok(sir) => {
                    for w in &sir.warnings {
                        warnings.push(format!("SIR: {}", w));
                    }
                    Some(lift_sir(sir))
                }
                Err(e) => {
                    warnings.push(format!("SIR failed: {}", e));
                    None
                }
            }
        } else {
            // No covariance matrix — but this is not the end of the road for a
            // `sir = true` request: the non-PD fallback below is armed by
            // `sir = true` as well as by `covariance_fallback = sir` (#972).
            // The warning, if SIR really cannot run, is emitted after the
            // fallback has had its chance.
            None
        }
    } else {
        None
    };

    // SIR fallback: when the FD Hessian is non-PD and the user asked for SIR
    // (`covariance_fallback = sir` or `sir = true`), run SIR with the rectified
    // |eigenvalue| proposal built inside compute_covariance.
    let sir_fallback_result = resolve_sir_fallback(
        &sir_opts,
        result.covariance_matrix.is_some(),
        sir_result.is_some(),
        scored.sir_fallback_proposal.as_ref(),
        scored_model,
        population,
        scored_params,
        &scored.eta_hats,
        &scored.kappas,
        result.ofv,
        &mut warnings,
    )
    .map(lift_sir);

    // Only now, with both SIR paths resolved, can we tell a user who asked for
    // SIR *why* they got none — and point them at the right knob (#972).
    if !crate::cancel::is_cancelled(&options.cancel) {
        if let Some(msg) = sir_unavailable_warning(
            options.sir,
            options.run_covariance_step,
            result.bayes.is_some(),
            result.covariance_matrix.is_some(),
            result.sir_fallback_proposal.is_some(),
            sir_result.is_some() || sir_fallback_result.is_some(),
        ) {
            warnings.push(msg);
        }
    }

    let grad_inner =
        crate::build_info::gradient_method_inner(&crate::build_info::BUILD_INFO, model);
    let grad_outer = crate::build_info::gradient_method_outer(
        &crate::build_info::BUILD_INFO,
        final_method,
        options.optimizer,
        model,
    );

    // Flush and close the trace file; capture path for FitResult. Guarded on
    // having installed one — see the `trace_installed` comment above.
    let trace_path = if trace_installed { crate::estimation::trace::finish() } else { None };
    // The file is a temporary one, so the fit keeps its text. `None` here leaves
    // `trace_path` as the only record, which a bundle cannot carry.
    let trace_csv = trace_path.as_deref().and_then(|path| {
        std::fs::read_to_string(path)
            .map_err(|e| warnings.push(format!("could not read trace file {path}: {e}")))
            .ok()
    });

    // Estimation completed: delete the resume checkpoint (nothing left to
    // resume). Any post-estimation error below still returns Err, but a fresh
    // fit — not a resume — is the right recovery for those. No-op when
    // checkpointing was not active.
    crate::io::checkpoint::finish_success();

    // Shrinkage
    let mut shrinkage_eta = compute_eta_shrinkage(&subjects, &result.params.omega.matrix);
    // #1716: a density ETA's ω is its *effect's* variance and its latent is not centred
    // at 0, so its shrinkage is taken on the effect: `1 − RMS(m(ẑ) − μ)/σ` with the
    // kind's exact prior mean μ and SD σ; NaN where those have no closed form.
    crate::stats::eta_density::effect_shrinkage(
        model,
        &result.params.theta,
        &result.params.omega.matrix,
        &subjects,
        &mut shrinkage_eta,
    );
    let shrinkage_eps = compute_eps_shrinkage(&subjects);
    // Nested levels (#1082 PR4): per-level κ̂, and each κ's shrinkage over the groups
    // of its own level, which replaces the per-cell pool. The per-slot breakdown has no
    // per-level meaning (a slot would mix studies and arms) and stays empty.
    let nested_kappa = result.params.omega_iov.as_ref().and_then(|omega_iov| {
        crate::api::postfit::nested_kappa_facts(
            model,
            population,
            &result.kappas,
            &omega_iov.matrix,
        )
    });
    let (shrinkage_kappa, shrinkage_kappa_by_occ) = match (&result.params.omega_iov, &nested_kappa)
    {
        (_, Some(facts)) => (facts.shrinkage.clone(), Vec::new()),
        (Some(omega_iov), None) => {
            kappa_shrinkages(model, population, &result.kappas, &omega_iov.matrix)
        }
        (None, None) => (Vec::new(), Vec::new()),
    };

    if let Some(w) = eps_shrinkage_warning(shrinkage_eps) {
        warnings.push(w);
    }
    if let Some(w) = eta_shrinkage_warning(&shrinkage_eta, &result.params.omega.eta_names) {
        warnings.push(w);
    }
    // Theta estimates pinned to an optimizer bound — emitted typed at source
    // with a `details` payload (#781).
    if let Some((msg, entry)) = boundary_estimate_warning(&result.params) {
        warnings.push(msg);
        native_warnings.push(entry);
    }
    // Profiled levels the bounded profile solve ended on their block's box (#2112):
    // their template box is open, so `boundary_estimates` cannot see them. The covariance
    // step held the same levels — `at_bound` of the same estimates and box.
    let (profiled_levels_at_bound, at_bound_warning) = profiled_bound_report(
        model,
        population,
        &result.params,
        result.covariance_matrix.is_some(),
    );
    if let Some((msg, entry)) = at_bound_warning {
        warnings.push(msg);
        native_warnings.push(entry);
    }
    // Parameter estimates pinned to hidden packed-space implementation guards.
    // This is distinct from a user-declared theta bound: the affected result
    // reached an implementation safety limit (#1099).
    //
    // An upper-guard hit also demotes `converged` (#1118). Unlike a declared
    // THETA bound — where a boundary hit can be a valid constrained optimum — an
    // internal ceiling cannot be, so the flag would otherwise hand a programmatic
    // consumer a point that is by construction not an interior optimum.
    // `result.params` holds the *final* stage's estimates, so a chained
    // `method = [vi, focei]` is gated on its last stage, like `run_covariance_step`.
    let mut converged = result.converged;
    // The objective gate (#1303), applied to the OFV this `FitResult` publishes
    // — `ofv_data + ofv_prior`, which includes a penalty evaluated after the last
    // optimizer returned and so is a different number from the one any estimator
    // gated. Placed ahead of the parameter-level warnings because it is the
    // stronger statement: at a `NaN` or sentinel objective the estimates are not
    // a minimum of anything, so the boundary / RSE / shrinkage diagnostics below
    // are describing a point rather than a solution.
    //
    // The stage passed is the tracked **owner** of `result.ofv` (see
    // `objective_stage` where it is declared), not a position in the chain.
    // Neither `chain.last()` nor `final_method` is right for both evaluation-only
    // families, and getting it wrong demotes a converged VI fit that was finished
    // the recommended way (`method = [vi, imp]` + `imp_eval_only`).
    let objective_stage = objective_stage.unwrap_or(final_method);
    if let Some((msg, mut entry)) =
        nonfinite_objective_warning(&mut converged, ofv, objective_stage, options)
    {
        // The estimator that produced this objective has already pushed the same
        // sentence as a plain string — `[STAGE] `-prefixed when the chain has more
        // than one stage. Drop that copy and keep this one: they say the same
        // thing, but only this one carries the typed `details` payload
        // (`ofv`, `reason`, `divergence_cutoff`, `method`) that `docs/warnings.qmd`
        // documents and a programmatic consumer reads.
        //
        // Matched on suffix rather than equality so the chain prefix does not
        // defeat it, and the message interpolates the offending value, so a
        // *different* stage's non-finite objective in the same chain is a
        // different string and survives.
        warnings.retain(|w| !w.ends_with(msg.as_str()));
        // Only this copy sees the per-subject results, so only it names the
        // subjects (#2038) and rereads the label from them (#2265) — after the
        // de-duplication, which matches the estimator's copy on the sentence both
        // share before any reread.
        // The source says what the contributions score, and the scorer splits out the terms
        // the predictions cannot describe (#2267): under quadrature only the data terms, as
        // the FOCE/FOCEI curvature parts are not parts of its term (#3149). The quadrature
        // term itself is then scored first, so a subject with no non-Gaussian data term
        // still names the term that failed (#3195).
        let source = ContributionSource::of(
            objective_stage,
            options,
            mixest_classes.is_some(),
            ofv_prior,
            saem_objective.as_ref().map(|o| o.kind),
        );
        let scorer = |i: usize, data: &Subject, s: &SubjectResult| {
            let quadrature = agq_term.map(|(n_agq, _)| super::postfit::ContributionTerm {
                name: format!("quadrature marginal (n_agq = {n_agq})"),
                nll: s.ofv_contribution / 2.0,
            });
            let (model, result) = normal_scores::scored(model, twin_run.as_ref(), &result);
            let data_terms = contribution_terms(
                model,
                data,
                &result.params,
                twin_run.as_ref().map_or(&s.eta, |(_, on)| &on.eta_hats[i]),
                result.h_matrices.get(i).filter(|_| agq_term.is_none()),
                options.interaction,
                result.kappas.get(i).map_or(&[][..], |k| k.as_slice()),
                mixest_classes.as_ref().and_then(|m| m.get(i).copied()),
            );
            quadrature.into_iter().chain(data_terms).collect()
        };
        let msg = name_nonfinite_subjects(
            msg,
            &mut entry,
            &subjects,
            population,
            model,
            &result.params,
            mixest_classes.as_deref(),
            &source,
            &scorer,
        );
        warnings.push(msg);
        native_warnings.push(entry);
    }
    if let Some((msg, entry)) =
        runaway_guard_warning_for(&mut converged, &result.params, result.covariance_matrix.as_ref())
    {
        warnings.push(msg);
        native_warnings.push(entry);
    }
    // Imprecisely estimated thetas (high relative standard error) — likewise
    // emitted typed at source with `details` (#781).
    if let Some((msg, entry)) = inflated_rse_warning(&se_theta, &result.params) {
        warnings.push(msg);
        native_warnings.push(entry);
    }
    // Combinations of THETAs the covariance says the data do not determine, with the
    // remedies (#3657).
    if let Some((msg, entry)) = practically_unidentifiable_warning(
        result.covariance_matrix.as_ref(),
        &result.params,
        &model.theta_transform,
    ) {
        warnings.push(msg);
        native_warnings.push(entry);
    }
    // The marginal is published beside `ofv`, and under IMP / IMPMAP it is the objective
    // that shows a collapse: the gate above read the Laplace `ofv` (#2652).
    if let Some((msg, entry)) = mcem_marginal_warning(
        &mut converged,
        is_result.as_ref().map(|r| r.minus2_log_likelihood),
        result.mcem_lowest_objective,
        population.n_obs(),
    ) {
        warnings.push(msg);
        native_warnings.push(entry);
    }
    // Every IMP / IMPMAP run stops at its iteration limit, finished or not (#2686).
    if let Some((msg, entry)) = mcem_settling_warning(
        &mut converged,
        result.mcem_objective_trail.as_ref(),
        is_result.as_ref().map(|r| crate::estimation::impmap::FinalMarginal {
            value: r.minus2_log_likelihood,
            mc_se: r.mc_standard_error,
        }),
    ) {
        warnings.push(msg);
        native_warnings.push(entry);
    }
    // ODE-solver health at the final estimates (#1080 Part B): min-`dt` clamps, `auto`
    // escalations, and escalations the guard discarded — none of which any production path
    // reported before. Emitted typed at source, at `Info` severity when the only thing to
    // report is that `auto` escalated and it worked.
    // #3206 / #3273: the solver settings the fit integrated at (a model file's pin, unless the
    // caller set one) — `ode_reltol` names the stiff method `auto` escalated to. Resolved from
    // the options rather than the thread's armed override, so it does not depend on where that
    // guard is dropped.
    if let Some((msg, entry)) = ode_solver_diagnostics_warning(
        &ode_solver_stats,
        &super::postfit::fit_reporting_options(model, options),
        SolverStatsPhase::PostfitPredictions,
    ) {
        warnings.push(msg);
        native_warnings.push(entry);
    }
    if let Some(spec) = model.integrator_spec() {
        if let Some((msg, entry)) = super::postfit::unfinished_solves_warning(
            unfinished_during_fit,
            &ode_solver_stats,
            spec.effective_solver_opts().max_steps,
            foce_at_zero,
        ) {
            warnings.push(msg);
            native_warnings.push(entry);
        }
    }
    // The final `H` of an integrated model on the FD route, where the tighter solve the
    // Jacobian runs at could not finish (#2701). That solve is no part of the prediction
    // pass, so `ode_solver_stats` above cannot see it. A mixture's objective reads every
    // contributing class's `H`, of which `result` keeps one, so its evaluation counted them.
    let fd_h_redone = result.mixture_posteriors.as_ref().map_or_else(
        || {
            crate::estimation::inner_optimizer::fd_h_subjects_redone(
                model,
                population,
                &result.params,
                &result.eta_hats,
                &result.kappas,
            )
        },
        |posteriors| posteriors.n_fd_h_redone,
    );
    if let Some((msg, entry)) =
        super::postfit::fd_h_not_tightened_warning(fd_h_redone, population.subjects.len())
    {
        warnings.push(msg);
        native_warnings.push(entry);
    }
    // Whether the OFV is settled at the ODE tolerance the fit integrated at (#2994): the EBEs
    // and the objective re-solved once at one decade tighter. The objective checked is the
    // one published, so its stage is the tracked owner of `ofv` (`objective_stage`), not
    // `final_method`: a trailing `agq_eval_only` readout publishes its quadrature marginal
    // while the stored modes stay the estimator's, so its check runs under the readout's own
    // options; an estimating owner is checked under its own stage options too, not the
    // top-level ones. Both sides re-find the modes the same way from the stored ones, so only
    // the tolerance differs between them (#2994 review r7). A mixture's
    // objective is the K-class marginal, which this single-population re-score would not
    // reproduce, and the Monte-Carlo estimators publish an objective it does not compute, so
    // both are out of scope.
    let mut ofv_settlement_wall_time_secs = 0.0;
    {
        use crate::estimation::ode_tolerance_check as otc;
        use crate::parser::model_parser::rhs_regcode::kernel_jit::release_fit_plans;
        // The owner's options are recorded by every stage this check can re-score; an
        // `imp_eval_only` owner records none and is out of scope anyway.
        let stage = objective_stage_opts.filter(|o| otc::method_in_scope(o.method) && !jumps_split);
        if let (Some(stage), None) = (stage, &result.mixture_posteriors) {
            // The check re-records every subject at a tighter solver override, which a plan
            // carries (`Plan::ode_override`): it starts from no plans of the phases before it
            // (SIR's draws, the output columns) and leaves none behind (#3077).
            let shift = if otc::tightened_override(model, &stage).is_none() {
                None
            } else if !stage.ode_ofv_check {
                // With the check off, the post-fit pass is the only solver-health reading at
                // the final estimates, so a damaged solve is not called unaffected (#3154).
                let unreliable = otc::unclean_integration(&ode_solver_stats).is_some();
                let (msg, entry) = super::postfit::ode_ofv_check_off_warning(unreliable);
                warnings.push(msg);
                native_warnings.push(entry);
                None
            } else {
                let t_check = std::time::Instant::now();
                release_fit_plans();
                let (model, on) = normal_scores::scored(model, twin_run.as_ref(), &result);
                let shift = otc::ofv_tolerance_shift(
                    model,
                    population,
                    &on.params,
                    &on.eta_hats,
                    &on.kappas,
                    &stage,
                );
                release_fit_plans();
                // A check cancelled mid-pass did not run: its time stays `0.0`.
                if shift.is_some() {
                    ofv_settlement_wall_time_secs = t_check.elapsed().as_secs_f64();
                }
                shift
            };
            match shift {
                Some(Ok(shift)) => {
                    if let Some((msg, entry)) = super::postfit::ode_ofv_not_settled_warning(&shift)
                    {
                        warnings.push(msg);
                        native_warnings.push(entry);
                    }
                }
                Some(Err(unchecked)) => {
                    let (msg, entry) = super::postfit::ode_ofv_not_checked_warning(&unchecked);
                    warnings.push(msg);
                    native_warnings.push(entry);
                }
                None => {}
            }
        }
    }
    // Twin-less transit/IG absorption closed form whose fitted per-subject EBE crosses
    // into the flip-flop regime — a silently degenerate subject the η = 0 fit-start
    // reject could not catch (#785). Emitted typed at source.
    if let Some((msg, entry)) =
        absorption_flip_flop_ebe_warning(model, population, &result.params.theta, &result.eta_hats)
    {
        warnings.push(msg);
        native_warnings.push(entry);
    }

    // A non-positive or infinite CL / V on any record at the final estimates: the
    // closed-form engines served those records 0, which NONMEM would refuse (#2104).
    if let Some((msg, entry)) = degenerate_cl_v_warning(
        model,
        population,
        &result.params.theta,
        &result.eta_hats,
        &result.kappas,
        mixest_classes.as_deref(),
    ) {
        warnings.push(msg);
        native_warnings.push(entry);
    }

    // Under a `correlation` line the raw IWRES are correlated by construction; the
    // statistic is taken on them decorrelated by the fitted `R` instead (#1081).
    // Either way each subject's series is split at its residual blocks and at its
    // occasions when these are parallel (#2798); blocks and occasions that run in
    // time stay one series (#2829, #2858).
    // Both are read off `population` — the prepared one this fit scored, whose
    // occasions carry the `iov_column`, a derived rule's labels or the level cells.
    let (iwres_lag1_r, dw_statistic) = if model.residual_serial.is_some() {
        crate::stats::residual_error::whitened_residual_autocorrelation(
            model,
            population,
            &result.params,
            &subjects,
        )
    } else {
        crate::stats::residual_error::grouped_iwres_autocorrelation(population, &subjects)
    };

    // Covariance status. Bayesian fits report posterior credible intervals
    // instead of a Hessian covariance, so the covariance step is never
    // "requested" for them (reporting it as FAILED would be misleading). Nor is
    // it for a chain with no estimating stage — a standalone `imp_eval_only` /
    // `agq_eval_only` evaluation owns no step (`covariance_stage`), so with the
    // default `covariance = true` it read FAILED with no warning, and
    // `FitResult::status` then printed a covariance failure that never happened
    // (#2799 r1).
    let covariance_status = resolve_covariance_status(
        options.run_covariance_step && result.bayes.is_none() && !options.evaluation_only_chain(),
        result.covariance_matrix.is_some(),
        sir_fallback_result.is_some(),
    );

    let wall_time_secs = fit_start.elapsed().as_secs_f64();

    let (cov_eigenvalues, cov_condition_number) =
        cov_diagnostics(result.covariance_matrix.as_ref());

    // Per-eta mu-ref log flags, stored on `FitResult::eta_log_transformed`
    // (and in `.fitrx`). The parameter-scale correlation does not read them:
    // it is keyed on each ETA's type alone (#3256), because the flag is false
    // for a log-normal kappa inside `exp(ETA_V + KAPPA_V)`.
    let eta_log_transformed: Vec<bool> = result
        .params
        .omega
        .eta_names
        .iter()
        .map(|name| model.mu_refs.get(name).map(|r| r.log_transformed()).unwrap_or(false))
        .collect();

    let (omega_param_corr, omega_iov_param_corr) =
        super::postfit::param_corrs(model, &result.params, population, &mut warnings);

    // DW autocorrelation warnings
    let serial_line = model
        .residual_serial
        .as_ref()
        .zip(crate::api::validation::residual_correlation_line(model));
    let across_blocks = serial_line.as_ref().and_then(|_| dw_across_blocks(population));
    let dw_warning = match &serial_line {
        Some((serial, line)) => dw_autocorrelation_warning_decorrelated(
            dw_statistic,
            line,
            serial.kind,
            across_blocks.clone(),
        ),
        None => dw_autocorrelation_warning(dw_statistic, &dw_advice(model, options, population)),
    };
    if let Some(msg) = dw_warning {
        warnings.push(msg);
    }
    if let (Some((serial, line)), Some(by)) = (&serial_line, &across_blocks) {
        let cross = crate::stats::residual_error::whitened_cross_block_dw(
            model,
            population,
            &result.params,
            &subjects,
        );
        warnings.extend(dw_cross_block_warning(cross, dw_statistic, line, serial.kind, by));
    }
    // The published method is `None` whenever the step produced no matrix, so the method
    // gate inside is the only gate (#2415 review row 3).
    warnings.extend(crate::api::rsr_one_subject_levels_warning(
        model,
        population,
        result.covariance_method,
    ));

    let optimizer_label =
        reported_optimizer_label(final_method, options, model, init_params.mixture.is_some());

    let mut fit_result = FitResult {
        restored_from_checkpoint: false,
        cov_fixed: Vec::new(),
        interface_extras: None,
        // #1111: the `[covariate_model]` echo, joined to the θ this fit
        // estimated. Filled in just below, once `fit_result` owns the θ vector.
        covariate_relations: Vec::new(),
        method: final_method,
        method_chain: chain.clone(),
        method_wall_times_secs,
        covariance_wall_time_secs,
        ofv_settlement_wall_time_secs,
        subject_results_wall_time_secs,
        converged,
        ofv,
        ofv_data,
        ofv_prior,
        prior_summary,
        aic,
        bic,
        theta: result.params.theta.clone(),
        theta_names: result.params.theta_names.clone(),
        eta_names: result.params.omega.eta_names.clone(),
        omega: result.params.omega.matrix.clone(),
        sigma: result.params.sigma.values.clone(),
        sigma_names: result.params.sigma.names.clone(),
        // The **fitted** correlations, not the model's declaration: a non-`FIX`
        // `block_sigma` estimates its off-diagonal (#847), so reading these off
        // `model` would report the initial value as if it were the estimate.
        residual_correlations: result.params.residual_correlations.clone(),
        residual_correlation_fixed: result.params.residual_correlation_fixed.clone(),
        error_model: model.error_model,
        covariance_matrix: result.covariance_matrix,
        // The optimizer's exact packed vector (FOCE/FOCEI paths), so a later
        // `run_covariance` reproduces this fit's covariance step bit-for-bit (#816
        // follow-up). `None` for estimators that don't pack in Cholesky space.
        packed_estimate: result.packed_estimate,
        // The per-class override values no other field records (#1765), read off
        // the final parameters every estimator hands back, so SAEM (which packs
        // nothing) records them too.
        mixture_overrides: result
            .params
            .mixture
            .as_ref()
            .and_then(crate::estimation::parameterization::mixture_override_values),
        // Each override's name, class, packed row and FIX state, so a renderer can label it
        // (#2833).
        mixture_override_params: crate::estimation::parameterization::mixture_override_params(
            &result.params,
        ),
        se_mixture_overrides,
        left_init: result.left_init,
        stationary_start: result.stationary_start,
        omega_is_diagonal: Some(result.params.omega.diagonal),
        kappa_is_diagonal: result.params.omega_iov.as_ref().map(|m| m.diagonal),
        se_theta,
        se_omega,
        se_sigma,
        se_residual_correlations,
        theta_fixed: result.params.theta_fixed.clone(),
        omega_fixed: result.params.omega_fixed.clone(),
        sigma_fixed: result.params.sigma_fixed.clone(),
        omega_init_as_sd: model.omega_init_as_sd.clone(),
        sigma_init_as_sd: model.sigma_init_as_sd.clone(),
        subjects,
        n_obs,
        n_subjects: population.subjects.len(),
        n_parameters: n_params,
        n_iterations: result.n_iterations,
        interaction: options.interaction,
        warnings,
        warnings_structured: native_warnings,
        // Filled by `apply_sir_result` below, the one SIR → FitResult mapping (#1713).
        sir_ci_theta: None,
        sir_ci_omega: None,
        sir_ci_sigma: None,
        sir_ci_kappa: None,
        sir_ess: None,
        sir_resamples_packed: None,
        sir_resamples_columns: None,
        sir_diagnostics: None,
        importance_sampling: is_result,
        saem_objective,
        ofv_is_importance_sampling,
        impmap_trace: result.impmap_trace.clone(),
        bayes: result.bayes.clone(),
        vi: vi_result.clone(),
        omega_iov: result.params.omega_iov.as_ref().map(|m| m.matrix.clone()),
        kappa_names: model.kappa_names.clone(),
        kappa_fixed: result.params.kappa_fixed.clone(),
        kappa_init_as_sd: model.kappa_init_as_sd.clone(),
        // Left empty unless a kappa actually carries a weight, so an ordinary
        // IOV fit's YAML/fitrx output is byte-identical to before #1031.
        kappa_weights: if model.has_weighted_kappa() {
            model.kappa_weights.iter().map(|w| w.as_ref().map(|w| w.expr.clone())).collect()
        } else {
            Vec::new()
        },
        kappa_weight_typical: kappa_weight_typicals(model, population, &result.params.theta),
        se_kappa,
        shrinkage_kappa,
        shrinkage_kappa_by_occ,
        ebe_kappas: result.kappas.clone(),
        ebe_kappa_occasions: kappa_occasion_labels(model, population, &result.kappas),
        kappa_levels: nested_kappa.as_ref().map_or_else(Vec::new, |f| f.kappa_levels.clone()),
        ebe_kappas_by_level: nested_kappa.map_or_else(Vec::new, |f| f.by_level),
        saem_mu_ref_m_step_evals_saved: result.saem_mu_ref_m_step_evals_saved,
        saem_n_subjects_hmc: result.saem_n_subjects_hmc,
        saem_mh_accept_tail: result.saem_mh_accept_tail,
        mstep_optimizer_used: result.mstep_optimizer_used,
        gradient_method_inner: grad_inner.as_str().to_string(),
        gradient_method_outer: grad_outer.as_str().to_string(),
        uses_ode_solver: model.is_ode_based(),
        // Read while this fit's ODE override is still armed, so a caller's
        // `FitOptions::ode_method = rk45` on a linear model reports `false` (#852). Routed is
        // not enough: a segment the propagator declined at the final estimates was integrated,
        // so the predictions are not all exact and the flag must say so.
        ode_linear_exact: model
            .ode_spec
            .as_ref()
            .is_some_and(|o| o.effective_solver_opts().method == crate::ode::OdeMethod::Linear)
            && ode_solver_stats.linear_declined_segments == 0,
        uses_sde: model.is_sde(),
        n_threads_used,
        nlopt_missing_algorithms: nlopt_missing,
        covariance_n_evals_estimated,
        trace_path,
        trace_csv,
        ebe_convergence_warnings: result.ebe_convergence_warnings,
        max_unconverged_subjects: result.max_unconverged_subjects,
        total_ebe_fallbacks: result.total_ebe_fallbacks,
        total_ebe_nm_polished: result.total_ebe_nm_polished,
        covariance_status,
        // #1382: the estimator that actually produced `covariance_matrix`, carried
        // up from the covariance step rather than read back off
        // `options.covariance_method` — the two part company whenever #1064's
        // large-problem router swaps a defaulted `r` for the cross-product, and
        // `stage_opts` is a per-stage clone besides.
        covariance_method: result.covariance_method,
        shrinkage_eta,
        cond_dist: result.cond_dist.clone(),
        shrinkage_eps,
        iwres_lag1_r,
        dw_statistic,
        wall_time_secs,
        model_name: model.name.clone(),
        ferx_version: env!("CARGO_PKG_VERSION").to_string(),
        environment: crate::environment::detect(),
        eta_param_info: model.eta_param_info.clone(),
        kappa_param_types: model.kappa_param_types.clone(),
        kappa_distributions: model.kappa_distributions.clone(),
        typical_values: crate::stats::eta_density::typical_values(model),
        eta_effect_quantile_ci: Vec::new(),
        data_bindings: model.data_bindings().clone(),
        theta_transform: model.theta_transform.clone(),
        theta_lower: result.params.theta_lower.clone(),
        sigma_types: model.error_spec.sigma_types(result.params.sigma.values.len()),
        sigma_log_scale: model
            .error_spec
            .sigma_log_scale(result.params.sigma.values.len(), model.log_transform),
        sigma_magnitude: (0..result.params.sigma.values.len())
            .map(|k| model.ruv_magnitude.as_ref().is_some_and(|m| m.scales_slot(k)))
            .collect(),
        cov_eigenvalues,
        cov_condition_number,
        bic_inputs,
        profiled_blocks: model.indiv_param_partials.theta_blocks().profiled_names(),
        profiled_levels_at_bound,
        held_at_bound: Vec::new(),
        eta_log_transformed,
        omega_param_corr,
        omega_iov_param_corr,
        // Path/hash fields stay None at this layer; `fit_from_files` and the
        // CLI populate them after a successful fit. In-memory `fit()` callers
        // don't have meaningful paths.
        model_path: None,
        data_path: None,
        model_hash: None,
        data_hash: None,
        model_text: None,
        reader_settings: None,
        population_fingerprint: None,
        iov_occasion: None,
        theta_init,
        omega_init,
        sigma_init,
        obs_time_range,
        final_gradient: result.final_gradient.clone(),
        final_gradient_source: result.final_gradient_source.clone(),
        newton_decrement: result.newton_decrement,
        optimizer_stop: result.optimizer_stop.clone(),
        eval_budget_spent: result.eval_budget_spent,
        evaluation_only: options.evaluation_only_run(),
        optimizer: optimizer_label,
        n_starts: options.n_starts,
        multi_start_seed: options.multi_start_seed,
        starts: Vec::new(),
        saem_seed: options.saem_seed,
        sir_seed: None,
        sir_settings: None,
        scoring_settings,
        imp_seed: options.imp_seed,
        // Record the *resolved* NPDE seed (default included) so the diagnostic
        // is reproducible from the output; `None` when NPDE did not run.
        npde_seed: if options.npde_nsim > 0 {
            Some(crate::stats::npde::effective_seed(options.npde_seed))
        } else {
            None
        },
        npde_match: options.npde_match.filter(|_| options.npde_nsim > 0),
        bloq_method: model.bloq_in_force().label().to_string(),
        outer_maxiter: options.outer_maxiter,
        outer_gtol: options.outer_gtol,
        inits_from_nca: options.inits_from_nca.map(|m| {
            use crate::types::NcaInit;
            match m {
                NcaInit::Nca => "nca",
                NcaInit::Sweep => "nca_sweep",
                NcaInit::Ebe => "nca_ebe",
            }
            .to_string()
        }),
        covariate_names: population.covariate_names.clone(),
        input_columns: population.input_columns.clone(),
        #[cfg(feature = "nn")]
        neural_networks: build_neural_network_infos(model),
        // Populated by the file-based entry points (`fit_from_files`,
        // `run_model_with_data`) when the model declares a `[covariates]`
        // block; the in-memory `fit()` path has no raw rows to echo.
        covariate_table: None,
        exclusions: population.exclusions.clone(),
    };
    // The normal SIR when it ran, else the non-PD fallback's (#1713).
    apply_sir_result(&mut fit_result, sir_result.as_ref(), sir_fallback_result.as_ref());
    // The 95% intervals of the distribution ETAs' reported percentiles (#2669).
    fit_result.eta_effect_quantile_ci =
        crate::estimation::uncertainty_samples::eta_effect_quantile_cis(&fit_result, model, 500);

    if time_gradients {
        let (an_c, an_n, fd_c, fd_n, jac_an_c, jac_an_n, jac_fd_c, jac_fd_n) =
            crate::estimation::inner_optimizer::GRADIENT_TIMINGS.snapshot();
        let ms = |n: u64| (n as f64) / 1_000_000.0;
        let avg_us = |n: u64, c: u64| {
            if c == 0 {
                0.0
            } else {
                (n as f64) / (c as f64) / 1_000.0
            }
        };
        eprintln!("--- Gradient timings (FERX_TIME_GRADIENTS=1) ---");
        eprintln!(
            "  BFGS (analytic): {:>8} calls, {:>10.2} ms total, {:>8.2} µs/call",
            an_c,
            ms(an_n),
            avg_us(an_n, an_c)
        );
        eprintln!(
            "  BFGS (FD):       {:>8} calls, {:>10.2} ms total, {:>8.2} µs/call",
            fd_c,
            ms(fd_n),
            avg_us(fd_n, fd_c)
        );
        eprintln!(
            "  Jac  (analytic): {:>8} calls, {:>10.2} ms total, {:>8.2} µs/call",
            jac_an_c,
            ms(jac_an_n),
            avg_us(jac_an_n, jac_an_c)
        );
        eprintln!(
            "  Jac  (FD):       {:>8} calls, {:>10.2} ms total, {:>8.2} µs/call",
            jac_fd_c,
            ms(jac_fd_n),
            avg_us(jac_fd_n, jac_fd_c)
        );
    }

    // Highly correlated parameter pairs — emitted typed at source with a
    // `details` payload (#781). Appended post-construction because it needs the
    // packed parameter names, which are derived from the assembled `FitResult`;
    // `rebuild_warnings_structured` preserves this native entry by message.
    if let Some((msg, entry)) = high_correlation_warning(&fit_result) {
        fit_result.warnings.push(msg);
        fit_result.warnings_structured.push(entry);
    }

    // A fit that never left its initial estimates (#997 §2). Appended
    // post-construction for the same reason as `high_correlation_warning`: the
    // predicate it surfaces (`crate::stalled_at_init`) reads the assembled
    // `FitResult` — `left_init`, `theta_init`/`theta`, and the fixed masks —
    // none of which exist as one object before this point.
    if let Some((msg, entry)) = crate::api::stalled_at_init_warning(&fit_result, options) {
        fit_result.warnings.push(msg);
        fit_result.warnings_structured.push(entry);
    }

    // Which engine ran the `[odes]` RHS, when it was not native code (#2681): a property
    // of the model, reported once per fit rather than per stage of a chain.
    if let Some((msg, entry)) = crate::api::postfit::ode_rhs_route_warning(model) {
        fit_result.warnings.push(msg);
        fit_result.warnings_structured.push(entry);
    }
    // Subjects whose compiled plan failed and took finite differences instead (#2786).
    // Counted once: the warning and both route labels read the same counts.
    if let Some(c) = crate::parser::model_parser::rhs_regcode::kernel_jit::plan_failure_counts(
        model,
        &population.subjects,
    ) {
        // The realised route, not the model's: those subjects ran finite differences.
        crate::api::postfit::apply_plan_failures(
            &mut fit_result,
            Some(&c),
            population.subjects.len(),
        );
    }

    // The `[covariate_model]` echo (#1111): the relations as declared, joined to
    // the θ this fit estimated and their standard errors. Built here rather than
    // in the literal above because it reads the assembled θ vector.
    fit_result.covariate_relations = crate::api::covariate_relation_estimates(
        model,
        &fit_result.theta_names,
        &fit_result.theta,
        fit_result.se_theta.as_ref(),
        &fit_result.theta_fixed,
    );
    // #2797: every coordinate whose SE is not available because it sits on a bound, from
    // the reported estimate — after any floor-escape restart, which wraps the whole
    // estimator run, its covariance step included, so the list and the matrix describe one
    // point. Before `cov_fixed`, which marks the collapses the step held.
    crate::api::apply_held_at_bound(&result.params, &mut fit_result);
    // The final parameters, not `init_params`: an estimator can hold more than it was
    // given, as SAEM does a mixture's σ overrides, and the step ran on these.
    fit_result.cov_fixed =
        crate::estimation::parameterization::cov_fixed_mask(&result.params, &fit_result);

    Ok(fit_result)
}

#[cfg(test)]
mod bobyqa_scale_warning_tests {
    use super::bobyqa_scale_warning;
    use crate::types::{Optimizer, BOBYQA_MAX_DIM};

    #[test]
    fn no_warning_at_or_below_the_threshold() {
        assert!(bobyqa_scale_warning(Optimizer::Bobyqa, BOBYQA_MAX_DIM).is_none());
        assert!(bobyqa_scale_warning(Optimizer::Bobyqa, 1).is_none());
    }

    #[test]
    fn an_explicit_bobyqa_above_the_threshold_warns() {
        let w = bobyqa_scale_warning(Optimizer::Bobyqa, BOBYQA_MAX_DIM + 1)
            .expect("an explicit bobyqa at this size must not be a silent hour");
        assert!(w.contains("optimizer = bobyqa"), "{w}");
        assert!(w.contains("nlopt_lbfgs"), "the message must name the way out: {w}");
    }

    #[test]
    fn other_optimizers_are_never_warned_about() {
        // `auto` resolves itself (see `Optimizer::resolve_auto`); the rest are
        // gradient-based and cost O(n).
        for opt in [
            Optimizer::Auto,
            Optimizer::NloptLbfgs,
            Optimizer::Slsqp,
            Optimizer::Mma,
            Optimizer::TrustRegion,
        ] {
            assert!(
                bobyqa_scale_warning(opt, BOBYQA_MAX_DIM * 10).is_none(),
                "{opt:?} must not warn"
            );
        }
    }
}

#[cfg(test)]
mod trace_file_path_tests {
    use super::trace_file_path;

    #[test]
    fn two_calls_never_share_a_path() {
        // The regression: the path was `{pid}_{unix_seconds}`, so two fits in
        // the same second wrote to the same file and the second truncated the
        // first. A fit takes well under a second on a small model, so this was
        // reachable from an ordinary two-model script, not only from a test.
        let a = trace_file_path();
        let b = trace_file_path();
        assert_ne!(a, b, "two traces must not share a file");
        // Still recognisable, and still under /tmp.
        for p in [&a, &b] {
            assert!(
                p.starts_with("/tmp/ferx_trace_") && p.ends_with(".csv"),
                "unexpected trace path {p}"
            );
        }
        // A thousand calls inside one process-second must all be distinct —
        // the counter, not the clock, is what guarantees that, so pin it with
        // more calls than a coarse clock could separate.
        let mut seen = std::collections::HashSet::new();
        for _ in 0..1_000 {
            assert!(seen.insert(trace_file_path()), "duplicate trace path");
        }
    }
}
