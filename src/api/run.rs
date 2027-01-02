//! Extracted verbatim from `api/mod.rs` (production peel). See the module-
//! doc / Key Modules table for the split rationale.
use super::*;
use crate::diagnostics::EngineError;
use crate::io::data_source::DataSource;
use crate::io::datareader::{
    read_nonmem_csv_routed, read_nonmem_csv_routed_from, CsvInput, MissingDvPolicy, SelectionFilter,
};
#[allow(unused_imports)]
use ferx_model::internal::*;
use ferx_model::math::PortableMath;
use std::collections::HashMap;
use std::path::Path;

pub(crate) use crate::model_checks::{
    model_routes_rows_by_cmt, obs_routing_for, referenced_columns,
};

pub use ferx_model::types::ReaderSettings;

/// Log-transform every observation (including M3 LLOQ values carried on CENS
/// rows — they live in the same `observations` vector) in place, for LTBS case 2
/// (`log(DV) ~ additive`, natural-scale data). Returns the count of non-positive
/// DV values, which are floored to [`crate::pk::LTBS_FLOOR`] before the log so the
/// result stays finite. Case 1 (`DV ~ log_additive`, `dv_pre_logged`) must NOT
/// call this — the DV is already on the log scale.
///
/// Under `frem`, a covariate row (`fremtype > 0`) keeps its DV: its prediction is
/// `θ + η` on the covariate's own scale.
pub(crate) fn log_transform_observations(pop: &mut Population, frem: bool) -> usize {
    let mut n_nonpos = 0usize;
    for subject in &mut pop.subjects {
        for (j, v) in subject.observations.iter_mut().enumerate() {
            if frem && subject.fremtype.get(j).is_some_and(|&ft| ft > 0) {
                continue;
            }
            // A non-finite DV is left alone. `f64::max` returns the *non-NaN*
            // operand, so `NaN.max(LTBS_FLOOR).ln()` would quietly turn a NaN
            // design placeholder (#957) into a finite, extreme "observation" and
            // let a mis-routed simulation population fit to completion. Leave it
            // non-finite so `E_NONFINITE_DV` (and any downstream `is_finite`
            // guard) still sees it.
            if !v.is_finite() {
                continue;
            }
            if *v <= 0.0 {
                n_nonpos += 1;
            }
            *v = v.max(crate::pk::LTBS_FLOOR).pln();
        }
    }
    n_nonpos
}

/// True if two paths point at the same file. The model's `[data] path` is
/// dir-joined to the model file's directory by `parse_full_model_file`, while
/// an externally supplied path (CLI `--data`, R) is passed through raw — so
/// the same file can differ textually (`./warfarin.csv` vs `warfarin.csv`).
/// Falls back to plain string equality when either path doesn't resolve on
/// disk (e.g. fixture names in unit tests).
pub(super) fn paths_equivalent(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    match (Path::new(a).canonicalize(), Path::new(b).canonicalize()) {
        (Ok(pa), Ok(pb)) => pa == pb,
        _ => false,
    }
}

/// Resolves the dataset path a fit should use, applying override-with-warning
/// semantics between a model file's optional `[data] path = ...` (#690) and an
/// externally supplied path (CLI `--data`, R).
///
/// - Neither given → `Err` (nothing to fit against).
/// - Only one given → that one, no warning.
/// - Both given and equal (see `paths_equivalent`) → the shared path, no
///   warning.
/// - Both given and different → `external_path` wins; a warning is returned
///   (not printed — see "Warning and Error Conventions" in AGENTS.md) for the
///   caller to attach to `FitResult.warnings` or a `ferx check` diagnostic.
pub fn resolve_data_path(
    model_data_path: Option<&str>, external_data_path: Option<&str>,
) -> Result<(String, Option<String>), String> {
    match (external_data_path, model_data_path) {
        (Some(ext), Some(model_p)) if !paths_equivalent(ext, model_p) => Ok((
            ext.to_string(),
            Some(format!(
                "dataset path overridden: using `{ext}` instead of the model's \
                 `[data] path = {model_p}`"
            )),
        )),
        (Some(ext), _) => Ok((ext.to_string(), None)),
        (None, Some(model_p)) => Ok((model_p.to_string(), None)),
        (None, None) => Err("no dataset specified — pass a data path, or set `path = ...` in the \
             model file's `[data]` block"
            .to_string()),
    }
}

/// Run a model file with a NONMEM-format CSV dataset. `data_path` is `None` to
/// rely solely on the model's own `[data]` block (#690); when both are given,
/// `data_path` overrides the model's, with a warning recorded on the result.
/// Returns (FitResult, Population) so caller can write sdtab.
pub fn run_model_with_data(
    model_path: &str, data_path: Option<&str>,
) -> Result<(FitResult, Population), EngineError> {
    run_model_with_data_inits(model_path, data_path, None)
}

/// A model file and its dataset, parsed and read but **not yet fitted** — every
/// input [`fit`] needs, assembled by [`prepare_run`].
///
/// Getting from a `.ferx` file to a fittable state is not one call: the data
/// path has to be resolved against the model's own `[data]` block, the
/// `[data_selection]` filter compiled, the population read through the model's
/// covariate declarations and column map, `theta NAME[...]` level blocks bound
/// against the data (which re-parses the model with the real θ count, #1064),
/// and the initial [`ModelParameters`] built from the parsed model. A caller
/// that wants any of that *without* fitting — a tool running many fits over
/// resampled data, an R caller inspecting or `predict()`ing a model — previously
/// had to run a fit to get there.
///
/// The fields are the entrypoint's own intermediate state, made public rather
/// than reconstructed: [`run_model_with_data_inits`] is implemented on top of
/// this, so there is one code path and a tool cannot silently diverge from what
/// the CLI does.
pub struct PreparedRun {
    /// The parsed model, with `theta NAME[...]` blocks bound to the data and
    /// `gradient_method` resolved onto `parsed.model`.
    pub parsed: ParsedModel,
    /// The dataset, filtered by `[data_selection]` and carrying any level-index
    /// columns synthesized during binding.
    pub population: Population,
    /// Initial parameter estimates from the model file, ready to pass to [`fit`].
    pub init_params: ModelParameters,
    /// The covariate table, when the model declares covariates.
    pub covariate_table: Option<CovariateTable>,
    /// The dataset actually read, after resolving `data_path` against `[data]`.
    pub data_path: String,
    /// Set when an explicit `data_path` overrode the model's `[data] path`.
    pub data_path_warning: Option<String>,
    /// SHA-256 of the model file, `None` if it could not be hashed.
    pub model_hash: Option<String>,
    /// SHA-256 of the dataset, `None` if it could not be hashed.
    pub data_hash: Option<String>,
    /// The model file's text from the one read that was parsed, bound and hashed
    /// (#1752), stored on the fit as `model_text`.
    pub(crate) model_text: String,
    /// The settings `population` was read with, stored on the fit as
    /// `reader_settings` (#1685).
    pub(crate) reader_settings: ReaderSettings,
}

/// Parse a model file and read its dataset, stopping short of the fit.
///
/// See [`PreparedRun`]. `data_path` is `None` to rely on the model's `[data]`
/// block; when both are given the argument wins and
/// [`PreparedRun::data_path_warning`] records it.
///
/// Unlike [`run_model_with_data`] this is **quiet** — it prints nothing — because
/// its caller may be running it hundreds of times.
pub fn prepare_run(model_path: &str, data_path: Option<&str>) -> Result<PreparedRun, EngineError> {
    prepare_run_with_inits(model_path, data_path, None)
}

/// [`prepare_run`] with the CLI's `--inits-from-nca` override, which has to be
/// applied before `build_init_params` reads the parsed model.
pub fn prepare_run_with_inits(
    model_path: &str, data_path: Option<&str>, inits_override: Option<crate::types::NcaInit>,
) -> Result<PreparedRun, EngineError> {
    // One read of the model file (#1752): the parse, the binders, `model_hash` and
    // the stored `model_text` are all this read, never a later version of the file.
    let crate::io::model_source::ModelSource {
        text: model_text, hash: model_hash, mut parsed, ..
    } = read_model_source(model_path)?;
    set_model_name(&mut parsed.model, model_path);
    if let Some(method) = inits_override {
        parsed.fit_options.inits_from_nca = Some(method);
    }

    let (data_path, data_path_warning) = resolve_data_path(parsed.data_path.as_deref(), data_path)
        .map_err(crate::entry_refusals::data_path_missing)?;

    // The settings this read uses are the ones the fit records (#1685).
    let reader_settings = ReaderSettings::from_parsed(&parsed);
    // One read of the dataset (#2140): the population and `data_hash` are the same
    // bytes, so an edit to the CSV after this point is never recorded as fitted.
    let (mut population, covariate_table, data_hash) =
        read_population_hashed_diag(&parsed.model, &reader_settings, &data_path)
            .map_err(EngineError::from_diagnostic)?;

    // #1064: a `theta NAME[COL, ...]` block declares one θ per observed
    // combination, so its level count is a property of the data. Bind it now —
    // this synthesizes the per-record index column on every subject and
    // re-parses the model with the real θ count — before anything reads
    // `parsed.model`'s parameter vector.
    crate::api::bind_theta_levels(&mut parsed, &model_text, &mut population)?;
    // #1111: and resolve any symbolic `[covariate_model]` statistic
    // (`center = median`, `ref = mode`, `levels = auto`) against the same
    // dataset, which likewise re-parses so the desugared expression carries
    // the resolved constant.
    crate::api::bind_covariate_stats(&mut parsed, &model_text, &population)?;

    let init_params = build_init_params(&parsed);
    // `fit` honours `fit_options.gradient_method` by itself (#1613), so this stamp is not what
    // makes the fit run on FD. It stays because `PreparedRun.parsed.model` outlives that call:
    // a caller hands it to post-hoc steps (`run_covariance`, `run_sir`) that it may
    // drive without the same options, and the model's flag is what keeps those on FD.
    // Idempotent, and the same rule `check` mirrors (SDE forces FD).
    parsed.model.gradient_method =
        crate::types::GradientMethod::effective(&parsed.model, &parsed.fit_options);

    // Both hashes are taken before the fit (the checkpoint integrity check needs the
    // data's, #755) and reused for the post-fit result stamping. Each is the hash of
    // the read above that was parsed (#1752, #2140).
    let model_hash = Some(model_hash);
    let data_hash = Some(data_hash);

    Ok(PreparedRun {
        parsed,
        population,
        init_params,
        covariate_table,
        data_path,
        data_path_warning,
        model_hash,
        data_hash,
        model_text,
        reader_settings,
    })
}

/// Settings a front end (the `ferx` CLI, an R caller) named **explicitly**, which
/// therefore win over the model file's `[fit_options]` (#1416).
///
/// The distinction each field encodes is *"did the caller name this key"*, not
/// *"is its value different from the default"*: `threads: Some(0)` is a caller
/// who asked for the engine's own worker count and means it, and it overrides a
/// model file's `threads = 8` exactly as `Some(1)` would. `None` is the key going
/// unmentioned, and leaves the model file in charge. This is the same rule
/// `ferx_fit(settings = ...)` follows on the R side, and the opposite of the
/// `FitOptions::default()` field-comparison rule — a front end is a caller, not a
/// set of defaults.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RunOverrides {
    /// Overrides `[fit_options] inits_from_nca` (the CLI's `--inits-from-nca`).
    pub inits_from_nca: Option<crate::types::NcaInit>,
    /// Overrides `[fit_options] threads` (the CLI's `--threads`). `Some(0)` means
    /// the engine default was asked for by name; see [`FitOptions::threads`].
    pub threads: Option<usize>,
}

/// Apply a front end's explicit `threads` choice onto the model file's
/// `[fit_options]`, returning the conflict warning when the two disagree (#1416).
///
/// A model-file `threads` of `0` or absent is not a conflict — the file pinned
/// nothing — so only a positive, differing model-file count is reported. The
/// override itself is unconditional whenever the caller named the key.
pub(crate) fn apply_threads_override(
    options: &mut FitOptions, requested: Option<usize>,
) -> Option<String> {
    let requested = requested?;
    let from_file = options.threads;
    options.threads = Some(requested);
    match from_file {
        Some(from_file) if from_file > 0 && from_file != requested => {
            let asked = if requested == 0 {
                "the default worker count".to_string()
            } else {
                format!("{requested}")
            };
            Some(format!(
                "thread count overridden: using {asked} instead of the model's \
                 `[fit_options] threads = {from_file}`"
            ))
        }
        _ => None,
    }
}

/// Like [`run_model_with_data`], but lets the caller (e.g. the CLI's
/// `--inits-from-nca` flag) override the model file's `inits_from_nca` fit
/// option. When `inits_override` is `None` the model-file value is used as-is;
/// when `Some(method)` it forces that NCA strategy regardless of the file.
pub fn run_model_with_data_inits(
    model_path: &str, data_path: Option<&str>, inits_override: Option<crate::types::NcaInit>,
) -> Result<(FitResult, Population), EngineError> {
    run_model_with_overrides(
        model_path,
        data_path,
        &RunOverrides { inits_from_nca: inits_override, threads: None },
    )
}

/// [`run_model_with_data`] with every front-end override a caller can name; see
/// [`RunOverrides`]. This is the entrypoint the `ferx` CLI uses, so a flag it
/// surfaces (`--threads`, `--inits-from-nca`) beats the model file rather than
/// being silently vetoed by it (#1416).
pub fn run_model_with_overrides(
    model_path: &str, data_path: Option<&str>, overrides: &RunOverrides,
) -> Result<(FitResult, Population), EngineError> {
    let inits_override = overrides.inits_from_nca;
    let PreparedRun {
        mut parsed,
        mut population,
        init_params,
        covariate_table,
        data_path,
        data_path_warning,
        model_hash,
        data_hash,
        model_text,
        reader_settings,
    } = prepare_run_with_inits(model_path, data_path, inits_override)?;
    let data_path = data_path.as_str();

    // Printed here rather than in `prepare_run`, which is used by tools running
    // hundreds of fits and must stay silent.
    eprintln!("Model: {}", parsed.model.name);
    eprintln!(
        "Data:  {} subjects, {} observations from {}",
        population.subjects.len(),
        population.n_scored_records(),
        data_path
    );

    // An explicitly named `--threads` beats `[fit_options] threads`, and says so
    // when the two disagree (#1416) — the same precedence `--data` already has
    // over the `[data]` block, applied before `fit()` sizes its pool.
    let threads_warning = apply_threads_override(&mut parsed.fit_options, overrides.threads);

    // Checkpoint / restart (#755): write `{model_stem}.tmp` next to the CLI
    // outputs and resume from it on a re-run of the same model + data. Disabled
    // by `[fit_options] checkpoint = false`. The CLI's `--clean` flag removes an
    // existing checkpoint before this runs, forcing a fresh start.
    if parsed.fit_options.checkpoint {
        let stem = Path::new(model_path).file_stem().and_then(|s| s.to_str()).unwrap_or("model");
        parsed.fit_options.checkpoint_path = Some(format!("{stem}.tmp"));
        parsed.fit_options.checkpoint_model_hash = model_hash.clone();
        parsed.fit_options.checkpoint_data_hash = data_hash.clone();
    }

    let mut result = fit(&parsed.model, &population, &init_params, &parsed.fit_options)?;
    result.covariate_table = covariate_table;
    let mut appended = false;
    for w in [data_path_warning, threads_warning].into_iter().flatten() {
        result.warnings.push(w);
        appended = true;
    }
    if appended {
        rebuild_warnings_structured(&mut result);
    }
    result.model_path = Some(model_path.to_string());
    result.data_path = Some(data_path.to_string());
    result.model_hash = model_hash;
    result.data_hash = data_hash;
    result.model_text = Some(model_text);
    result.reader_settings = Some(reader_settings);
    derive_output_occasions(&parsed.model, &parsed.fit_options, &mut population);
    Ok((result, population))
}

/// Whether `fit()` replaces the population's occasion labels with ones derived from
/// a model-side `iov_occasion` rule (#757). The one predicate for `fit()`'s own
/// derivation, [`derive_output_occasions`], and the population fingerprint, which
/// then leaves the overwritten labels out (#1685 review r1 #1).
pub(crate) fn occasions_are_derived(model: &CompiledModel, options: &FitOptions) -> bool {
    model.n_kappa > 0 && options.iov_occasion != IovOccasionRule::Column
}

/// Mirror [`fit`]'s model-side IOV occasion derivation onto a caller-owned
/// population so downstream output — sdtab's `OCC` column and any per-occasion
/// diagnostic keyed on [`Subject::occasions`] — reflects the derived labels.
/// `fit()` derives occasions only on its internal population clone, so without
/// this the returned population still has empty `occasions` under a
/// `dose`/`time(...)` rule and the OCC column silently vanishes versus an
/// equivalent `iov_column` run (#757). No-op unless the model declares kappa and
/// a derived rule is active; `had_column = false` + a throwaway sink because the
/// override warning already fired inside `fit()`.
pub(crate) fn derive_output_occasions(
    model: &CompiledModel, options: &FitOptions, population: &mut Population,
) {
    if !occasions_are_derived(model, options) {
        return;
    }
    let mut sink = Vec::new();
    apply_iov_occasion_rule(population, &options.iov_occasion, false, &mut sink);
}

/// Run a model file with simulated data (from [simulation] block).
/// Returns (FitResult, Population) so caller can write sdtab.
/// What [`simulation_design_covariates`] returns: the population's covariate
/// names, in declaration order, plus one covariate map per synthetic subject.
pub(crate) type SimulationDesignCovariates = (Vec<String>, Vec<HashMap<String, f64>>);

/// Resolve `[simulation] covariate NAME = ...` into the population's covariate
/// names plus one covariate map per synthetic subject (#1083).
///
/// A simulated trial exists to invent arms that are in no dataset — *"what would
/// a 300-subject arm of this design look like?"* — so there is no row to read
/// `NARM` or `WPSE` from, and the covariates the design turns on have to be
/// stated as part of the design. Requiring them is the convention: an unresolved
/// weight has no defensible default (a silent `1` gives a simulated arm the
/// variability of a single-subject arm, a silent `0` gives it none, and
/// `BinOp::Div` underflows to `0.0` rather than `inf`, so neither shows up as a
/// `NaN`).
///
/// The missing-value report is deliberately *not* the shared `check_covariates`
/// message: on this path there is no data file, so "not found in data … Available
/// covariate columns: (none)" reads as a typo report on a column that was never
/// going to exist, and it names no fix.
///
/// Returned in declaration order. The per-subject vector has one entry per
/// subject; the parser has already broadcast a scalar and checked every list
/// against `n_subjects`, so a short list cannot reach here.
///
/// Subject-level only: `obs_cov` / `dose_cov` fall back to `Subject::covariates`
/// when the per-record vectors are empty, and a synthetic arm's design covariates
/// — its size, its reported standard error — are constant over the arm by
/// construction.
pub(crate) fn simulation_design_covariates(
    sim_spec: &SimulationSpec, model: &CompiledModel,
) -> Result<SimulationDesignCovariates, String> {
    let names: Vec<String> = sim_spec.covariates.iter().map(|(n, _)| n.clone()).collect();

    let missing: Vec<&str> = model
        .referenced_covariates
        .iter()
        // A a level block index column (#1064) is synthesized per record by
        // `bind_theta_levels` from the design's own covariates and observation
        // grid — it is not something the user can state, so demanding it here
        // would make every level-block model unsimulatable, naming a column with a
        // reserved `__level_` prefix as the fix.
        .filter(|name| !crate::parser::model_parser::is_level_index_column(name))
        .filter(|name| !names.iter().any(|n| n == *name))
        .map(|s| s.as_str())
        .collect();
    // A nested level's column (#1082) is missing for a different reason than a weight's:
    // a design states one value per subject, so it cannot hold the groups below a subject
    // that the level exists to model. Stating the column gives every subject one group at
    // each level, so the generic "add `covariate ARM = <value>`" advice would lead to a
    // design that `fit()` refuses whenever a kappa has a twin (#2084).
    let missing_levels: Vec<(&str, &str)> = model
        .nested_levels()
        .map(|nl| {
            nl.levels
                .iter()
                .filter(|l| missing.contains(&l.column.as_str()))
                .map(|l| (l.name.as_str(), l.column.as_str()))
                .collect()
        })
        .unwrap_or_default();
    if !missing_levels.is_empty() {
        return Err(format!(
            "[simulation]: the model's nested level(s) {} read their groups from column(s) \
             that the simulation design does not supply. A [simulation] design gives each \
             subject one value per covariate, so it cannot express several groups of a level \
             within a subject. Stating `covariate {} = <value>` gives every subject a single \
             group at each level, which the fit refuses with `E_LEVEL_SINGLE_MEMBER` whenever \
             a kappa reads the same parameters as a random effect of the level above it. To \
             simulate groups below a subject, use `simulate()` on a dataset that carries the \
             level columns row by row.",
            missing_levels
                .iter()
                .map(|(name, col)| format!("`{name}` (column `{col}`)"))
                .collect::<Vec<_>>()
                .join(", "),
            missing_levels[0].1,
        ));
    }
    if !missing.is_empty() {
        return Err(format!(
            "[simulation]: the model references covariate(s) {} that the simulation design \
             does not supply. A simulated trial invents arms that are in no dataset, so their \
             covariates — an arm size behind `weight = N`, a reported standard error behind \
             `weight = SE`, a body weight — are part of the design and must be stated: add \
             `covariate {} = <value>` (or `= [v1, ...]`, one per subject) to [simulation].",
            missing.iter().map(|n| format!("`{n}`")).collect::<Vec<_>>().join(", "),
            missing[0],
        ));
    }

    let per_subject: Vec<HashMap<String, f64>> = (0..sim_spec.n_subjects)
        .map(|i| sim_spec.covariates.iter().map(|(n, vals)| (n.clone(), vals[i])).collect())
        .collect();
    Ok((names, per_subject))
}

/// The population the `[simulation]` block describes, before anything is simulated on it, with
/// the model bound to it; or the refusal of a design the model cannot be simulated on.
fn simulation_design(
    parsed: &mut ParsedModel, sim_spec: &SimulationSpec, text: &str,
) -> Result<Population, EngineError> {
    use std::collections::HashMap;

    if sim_spec.run.n_sim.is_some_and(|n| n > 1) {
        return Err(crate::entry_refusals::simulation_design(
            "[simulation]: `n_sim` above 1 asks for several datasets, and this run simulates \
             one and fits it — drop `n_sim`, or simulate on a dataset",
        ));
    }

    // TTE endpoints (survival only): a synthetic subject must carry one
    // right-censored template row per cause CMT — otherwise `--simulate` emits
    // zero TTE rows (the synthetic `obs_records` are empty). The administrative
    // `[simulation] horizon` is the censoring time for those rows; the per-subject
    // draw then overwrites each template with its realised outcome (#522). Compute
    // the cause-CMT list once, outside the per-subject loop.
    #[cfg(feature = "survival")]
    let tte_cmts: Vec<usize> = parsed.model.tte_cmts();
    #[cfg(feature = "survival")]
    if !tte_cmts.is_empty() && sim_spec.horizon.is_none() {
        return Err(crate::entry_refusals::simulate_horizon(
            "[simulation] with a TTE endpoint requires `horizon = <t>` \
             (the administrative censoring time at which event-free subjects are \
             right-censored)",
        ));
    }

    // A synthetic design must have something to observe. The parser's
    // `times`-or-`horizon` rule is deliberately permissive (a pure-TTE model has
    // no continuous `times`), so enforce the model-specific requirement here, once
    // the endpoints are known (#522 review):
    //   - a model with a residual-error (continuous) endpoint needs `times` — this
    //     keeps the pre-#522 contract and closes the gap where a Gaussian, or a
    //     joint PK+TTE, model given only `horizon` would silently build
    //     zero-`observation` subjects and fit on empty continuous data;
    //   - a pure-TTE model (no error model, hence no sigma) instead needs a
    //     `horizon`, already enforced above.
    // A declared `[error_model]` is the signal for "produces continuous
    // observations": it is the only thing that allocates sigma, and every model
    // otherwise carries a default `pk_model`, so the structural model alone can't
    // distinguish intent.
    // CTMM (#759) cannot be simulated — there is no sampling of a discrete-state trajectory
    // from the generator (#820). Return a clear Err here rather than fall through
    // to the "nothing to simulate" message (CTMM-only) or the all-zero Gaussian emitter
    // (with `times`); the library `simulate()` chokepoint panics on the same case.
    // A DTMM (#3319) is simulated from data, never from a synthetic design: its chain
    // starts at each subject's first observed state.
    #[cfg(feature = "markov")]
    if parsed.model.has_dtmm() {
        return Err(crate::entry_refusals::dtmm_unsupported(
            "[simulation]: a [markov_model] `type = dtmm` endpoint cannot be simulated from a \
             synthetic design — its chain starts at each subject's first observed state, which \
             a [simulation] block does not give. Simulate on a dataset (--data) instead.",
        ));
    }
    #[cfg(feature = "markov")]
    if parsed.model.has_ctmm() {
        // `E_CTMM_UNSUPPORTED`, the code `simulate*` gives it (#2062 review N2).
        return Err(crate::entry_refusals::ctmm_unsupported(
            "[simulation]: a [markov_model] (CTMM) endpoint cannot be simulated — \
             sampling a discrete-state trajectory from the generator is not supported (#820). \
             fit() supports CTMM; --simulate does not.",
        ));
    }
    let model_has_continuous = !parsed.model.default_params.sigma.values.is_empty();
    let model_has_tte = parsed.model.has_tte();
    // Binary endpoints observe on the **fixed grid** (§8.8.2), so — like a continuous
    // endpoint and unlike TTE — they need `times`, not a `horizon` (#760 Slice 1b).
    #[cfg(feature = "survival")]
    let binary_cmts: Vec<usize> = parsed.model.binary_cmts();
    #[cfg(not(feature = "survival"))]
    let binary_cmts: Vec<usize> = Vec::new();
    // Count endpoints (#2877) observe on the same fixed grid.
    #[cfg(feature = "survival")]
    let count_cmts: Vec<usize> = parsed.model.count_cmts();
    #[cfg(not(feature = "survival"))]
    let count_cmts: Vec<usize> = Vec::new();
    if sim_spec.obs_times.is_empty() {
        if model_has_continuous {
            return Err(crate::entry_refusals::simulation_design(
                "[simulation] has no `times`, but the model has a continuous \
                 (residual-error) endpoint that needs observation times — add \
                 `times = [...]` (a joint PK + TTE design needs both `times` and a \
                 `horizon`)",
            ));
        }
        if !count_cmts.is_empty() {
            return Err(crate::entry_refusals::simulation_design(
                "[simulation] has no `times`, but the model has a [count_model] endpoint. \
                 A count is observed on a fixed schedule, so it needs `times = [...]` (a \
                 `horizon` alone gives it nothing to observe)",
            ));
        }
        if !binary_cmts.is_empty() {
            return Err(crate::entry_refusals::simulation_design(
                "[simulation] has no `times`, but the model has a [binary_model] endpoint. \
                 A binary outcome is observed on a fixed schedule, not located in time like \
                 a TTE event, so it needs `times = [...]` (a `horizon` alone gives it nothing \
                 to observe)",
            ));
        }
        if !model_has_tte {
            return Err(crate::entry_refusals::simulation_design(
                "[simulation] has no `times` and the model has no TTE endpoint \
                 to observe at a `horizon` — nothing to simulate",
            ));
        }
    }

    // The Gaussian observation grid exists only for a model that actually has a
    // continuous endpoint. A binary-only (or TTE + binary) design also needs `times` —
    // discrete outcomes are observed on the fixed grid — but materialising the grid as
    // `observations`/`obs_cmts` would fabricate |times| phantom Gaussian rows on CMT 1,
    // which `check_per_cmt_error_model` then rejects ("[error_model] has no entry for
    // observed compartment(s) 1"). The binary rows live in `obs_records` instead, so a
    // model with no residual error contributes an empty Gaussian grid.
    let n_gauss = if model_has_continuous { sim_spec.obs_times.len() } else { 0 };
    // Per-subject covariate values from `[simulation] covariate NAME = ...` (#1083).
    let (sim_covariate_names, sim_subject_covariates) =
        simulation_design_covariates(sim_spec, &parsed.model)
            .map_err(crate::entry_refusals::simulation_covariate_missing)?;
    let subject_covariates = |i: usize| -> HashMap<String, f64> {
        sim_subject_covariates.get(i - 1).cloned().unwrap_or_default()
    };

    // Build template population
    let subjects: Vec<Subject> = (1..=sim_spec.n_subjects)
        .map(|i| Subject {
            obs_rgroup: Vec::new(),
            id: format!("{}", i),
            doses: vec![DoseEvent::new(0.0, sim_spec.dose_amt, sim_spec.dose_cmt, 0.0, false, 0.0)],
            obs_times: if model_has_continuous { sim_spec.obs_times.clone() } else { Vec::new() },
            obs_raw_times: Vec::new(),
            // A `[simulation]` design has no data file, so no row to report (#3591).
            obs_rows: Vec::new(),
            record_rows: Vec::new(),
            observations: vec![0.0; n_gauss],
            obs_cmts: vec![1; n_gauss],
            covariates: subject_covariates(i),
            dose_covariates: Vec::new(),
            obs_covariates: Vec::new(),
            pk_only_times: Vec::new(),
            pk_only_raw_times: Vec::new(),
            reset_period_times: Vec::new(),
            pk_only_covariates: Vec::new(),
            reset_times: Vec::new(),
            restart_times: Vec::new(),
            reset_covariates: Vec::new(),
            cmt_toggles: Vec::new(),
            cens: vec![0; n_gauss],
            occasions: Vec::new(),
            obs_l2: Vec::new(),
            dose_occasions: Vec::new(),
            reset_occasions: Vec::new(),
            pk_only_occasions: Vec::new(),
            fremtype: Vec::new(),
            // One right-censored template row per cause CMT, at the administrative
            // horizon (overwritten by the draw). Empty when the model has no TTE
            // endpoint, reproducing the previous all-Gaussian behaviour. The
            // `expect` cannot fire: a non-empty `tte_cmts` guarantees `horizon` is
            // `Some` (the TTE-requires-horizon check above returns early). (#522)
            #[cfg(feature = "survival")]
            obs_records: tte_cmts
                .iter()
                .map(|&cmt| crate::types::ObsRecord::Event {
                    time: sim_spec
                        .horizon
                        .expect("TTE endpoints require a horizon (checked above)"),
                    event_type: crate::types::EventType::RightCensored,
                    entry_time: 0.0,
                    cmt,
                })
                // Binary template rows: one placeholder per (binary CMT × observation
                // time), since a binary endpoint observes on the fixed grid. `state = 0`
                // is a placeholder overwritten by the draw in the write-back below —
                // the same template-then-realise shape the TTE rows above use (#522).
                // Without these the sampler has no records to walk and `--simulate`
                // emits zero binary rows (#760 Slice 1b).
                .chain(binary_cmts.iter().flat_map(|&cmt| {
                    sim_spec.obs_times.iter().map(move |&time| {
                        crate::types::ObsRecord::DiscreteState {
                            time,
                            // Synthetic `[simulation]` subjects carry no resets, so the
                            // internal and user clocks coincide.
                            raw_time: time,
                            state: 0,
                            cmt,
                        }
                    })
                }))
                // Count template rows (#2877), the same shape: `count = 0` is overwritten
                // by the draw in the write-back below.
                .chain(count_cmts.iter().flat_map(|&cmt| {
                    sim_spec.obs_times.iter().map(move |&time| crate::types::ObsRecord::Count {
                        time,
                        raw_time: time,
                        count: 0,
                        cmt,
                    })
                }))
                .collect(),
            // `obs_records` is unconditional since Phase 4.0, but the only records
            // this synthetic TTE subject carries are `Event`s (survival-gated); with
            // the feature off there is no TTE endpoint, so the vec is empty.
            #[cfg(not(feature = "survival"))]
            obs_records: Vec::new(),
            endpoint_covariates: Vec::new(),
            endpoint_occasions: Vec::new(),
            filled_cells: Vec::new(),
            simulated_mixnum: None,
        })
        .collect();
    let mut template = Population {
        subjects,
        covariate_names: sim_covariate_names,
        dv_column: "dv".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };

    // #1064: bind level blocks against the synthetic design, exactly as
    // the data path binds them against a dataset — the levels come from the
    // `[simulation]` covariates and observation grid. Every level gets the
    // declaration's broadcast init, since the DSL has no way to state per-level
    // simulation values; a design that needs distinct ones should use the
    // explicit `theta NAME[N]` form and its own index column.
    crate::api::bind_theta_levels(parsed, text, &mut template)?;
    // #1111: the simulation design is the dataset here, so a symbolic
    // covariate statistic resolves against the simulated covariates.
    crate::api::bind_covariate_stats(parsed, text, &template)?;

    // #2005: the template has no occasion labels, so without a model-side rule `fit()`
    // would refuse it with `E_IOV_MISSING_OCC` — after simulating, and with the dataset
    // advice (set `iov_column`), which cannot label a simulated population. Refuse here
    // instead, with the one remedy that works on this path. Every refusal above keeps
    // its precedence.
    if let Some(d) = check_simulation_iov_occasions(
        &parsed.model,
        &template,
        &parsed.fit_options.iov_occasion,
        parsed.fit_options.iov_column.as_deref(),
    ) {
        return Err(EngineError::from_diagnostic(d));
    }
    // #2052: with a derived rule, `fit()` refuses a population whose every subject has
    // at most one occasion, again after simulating and with dataset advice. The
    // template already carries the `times` grid and the one dose, so the count derived
    // on it is the one `fit()` would see.
    if let Some(d) = check_simulation_iov_single_occasion(
        &parsed.model,
        &template,
        &parsed.fit_options.iov_occasion,
    ) {
        return Err(EngineError::from_diagnostic(d));
    }
    Ok(template)
}

/// Simulate `n_sim` replicates of the population [`simulation_design`] built.
fn simulate_design(
    parsed: &mut ParsedModel, sim_spec: &SimulationSpec, template: &Population, n_sim: usize,
) -> Result<SimulationOutput, EngineError> {
    // The simulation's only: the model gets its own back before the fit below, which reads a
    // setting of its options that is at the default as "keep the model's" (#1212).
    let sim_solver = super::run_spec::solver_options(&sim_spec.run, &parsed.fit_options)?;
    parsed.model.sync_ode_solver_opts(&sim_solver);
    // Pass the administrative `horizon` through so TTE causes censor at the
    // planned study end (#522). `match_method = None` makes this identical to
    // `simulate_with_seed` for the Gaussian path (same seeded RNG, no matching),
    // and the `None`-matching branch cannot error.
    let output = simulate_with_options_diag(
        &parsed.model,
        template,
        &parsed.model.default_params,
        n_sim,
        &SimulateOptions {
            seed: Some(sim_spec.run.seed.unwrap_or(RunOptions::DEFAULT_SEED)),
            match_method: None,
            horizon: sim_spec.horizon,
            // The template subjects carry no occasion labels, so a derived rule is the
            // only way an IOV model's κ is drawn here (#1955). Without one,
            // `check_simulation_iov_occasions` above has already refused the template
            // with `E_IOV_MISSING_OCC` (#2005), so `W_IOV_NO_OCCASIONS` never reaches here.
            iov_occasion: Some(parsed.fit_options.iov_occasion.clone()),
        },
    )
    // The step's prefix goes into the message, `"simulation failed: {e}"` byte for byte,
    // with the simulation's diagnostic kept for `code()` / `block()`. Not `in_context`:
    // `context()` names an entry point, and it would overwrite an inner one (#2062 review
    // 2, F4).
    .map_err(|e| {
        let text = format!("simulation failed: {e}");
        match e.diagnostic() {
            Some(d) => EngineError::from_diagnostic_keeping_text(d.clone(), text),
            None => EngineError::uncoded(text),
        }
    })?;
    parsed.model.sync_ode_solver_opts(&parsed.fit_options);
    Ok(output)
}

/// Every refusal a run of the `[simulation]` design raises up to its simulation: the run's own
/// steps, with no replicate.
pub(super) fn check_simulation_design(
    parsed: &mut ParsedModel, text: &str,
) -> Result<(), EngineError> {
    let sim_spec =
        parsed.simulation.clone().ok_or_else(crate::entry_refusals::simulation_block_missing)?;
    let template = simulation_design(parsed, &sim_spec, text)?;
    simulate_design(parsed, &sim_spec, &template, 0).map(drop)
}

/// Simulate the synthetic design of a `[simulation]` block and fit the simulated data.
///
/// `model_path` is a model file, or a run spec (`.ferxsim`, #948) whose model or itself holds
/// the block. The block's ODE solver settings apply to the simulation; the fit runs at the
/// model's `[fit_options]`. One dataset is simulated, so `n_sim` above 1 is refused.
pub fn run_model_simulate(model_path: &str) -> Result<(FitResult, Population), EngineError> {
    run_model_simulate_with_overrides(model_path, &RunOverrides::default())
}

/// [`run_model_simulate`] with the front-end overrides of [`RunOverrides`], so
/// `ferx model.ferx --simulate --threads 1` is not vetoed by the model file's
/// `[fit_options] threads` either (#1416). `inits_from_nca` is inert here — a
/// simulated design has no observed data to run NCA on.
pub fn run_model_simulate_with_overrides(
    model_path: &str, overrides: &RunOverrides,
) -> Result<(FitResult, Population), EngineError> {
    use std::collections::HashMap;

    // One read of the model file (#1752), as in `prepare_run_with_inits`.
    let spec = super::RunSpec::load(model_path)?;
    let unused = spec.unused_by_design()?;
    let super::RunSpec { text, model_path, model_text, model_hash, mut parsed, .. } = spec;
    let model_path = &*model_path.to_string_lossy();
    let sim_spec =
        parsed.simulation.clone().ok_or_else(crate::entry_refusals::simulation_block_missing)?;
    let seed = sim_spec.run.seed.unwrap_or(RunOptions::DEFAULT_SEED);
    set_model_name(&mut parsed.model, model_path);

    eprintln!("Model: {}", parsed.model.name);

    let template = simulation_design(&mut parsed, &sim_spec, &text)?;

    // Simulate
    eprintln!("Simulating {} subjects (seed={seed})...", sim_spec.n_subjects);
    let SimulationOutput { results: sim_results, warnings: mut sim_warnings, .. } =
        simulate_design(&mut parsed, &sim_spec, &template, 1)?;
    sim_warnings.extend(super::run_spec::solver_conflicts(&sim_spec.run, &parsed.fit_options));
    sim_warnings.extend(unused);

    // Group the simulation results by subject id once (they are emitted in
    // subject order, but a map keeps the write-back independent of that), then
    // write each subject's outcomes back in a single pass instead of re-scanning
    // all of `sim_results` per subject twice (Gaussian, then TTE).
    let mut sims_by_id: HashMap<&str, Vec<&SimulationResult>> = HashMap::new();
    for s in &sim_results {
        sims_by_id.entry(s.id.as_str()).or_default().push(s);
    }

    #[cfg(feature = "survival")]
    let binary_cmts: Vec<usize> = parsed.model.binary_cmts();
    #[cfg(feature = "survival")]
    let count_cmts: Vec<usize> = parsed.model.count_cmts();
    let mut population = template;
    // A subject that produced *zero* simulated rows (a binary-only design whose
    // linear predictor is NaN for every record — see the binary write-back below)
    // still owns template `DiscreteState` placeholders that must be cleaned up, so
    // the per-subject body has to run even with no draws. Binding to an empty slice
    // (rather than `continue`-ing) lets the placeholder-dropping pass reach it; the
    // Gaussian and TTE write-backs are self-guarding no-ops on an empty `sims`.
    let no_sims: Vec<&SimulationResult> = Vec::new();
    for subject in &mut population.subjects {
        let sims = sims_by_id.get(subject.id.as_str()).unwrap_or(&no_sims);
        // The class the subject was simulated under (#2372). One replicate, so every row
        // of the subject carries the same one; the sdtab writes it as `MIXNUM`.
        subject.simulated_mixnum = sims.first().and_then(|s| s.mixnum);

        // Gaussian write-back: only continuous outcomes map onto `observations`.
        // A TTE `Event` row would trip `continuous_value()`'s debug-assert, so
        // skip it here (the TTE outcomes go into `obs_records` below). Enumerating
        // *after* the filter makes `j` index the continuous subsequence, matching
        // the per-subject observation grid.
        for (j, s) in sims
            .iter()
            .filter(|s| matches!(s.outcome, crate::types::SimOutcome::Continuous { .. }))
            .enumerate()
        {
            if j < subject.observations.len() {
                // Under LTBS the simulated DV is on the log scale and may be
                // negative, so the positivity floor only applies to natural-scale
                // simulation. A `NaN` (an ODE solve that did not get there, #3738) stays one:
                // `max` would make it 0.001, a number the fit then takes for data.
                let v = s.outcome.continuous_value();
                let keep = parsed.model.log_transform || v.is_nan();
                subject.observations[j] = if keep { v } else { v.max(0.001) };
            }
        }

        // TTE write-back (#522): replace the subject's template rows with the
        // realised simulated outcomes — `Exact` at the drawn event time, or
        // `RightCensored` at the horizon when no cause fired — so the fitted
        // dataset (and any output) carries the simulated events rather than the
        // placeholders.
        #[cfg(feature = "survival")]
        {
            let events: Vec<crate::types::ObsRecord> = sims
                .iter()
                .filter_map(|s| match s.outcome {
                    crate::types::SimOutcome::Event { time, observed } => {
                        Some(crate::types::ObsRecord::Event {
                            time,
                            event_type: if observed {
                                crate::types::EventType::Exact
                            } else {
                                crate::types::EventType::RightCensored
                            },
                            // Synthetic `[simulation]` subjects always enter at 0
                            // (no left truncation), matching the template row
                            // above; keep the two in sync if this path ever gains
                            // delayed entry.
                            entry_time: 0.0,
                            cmt: s.cmt,
                        })
                    }
                    _ => None,
                })
                .collect();
            if !events.is_empty() {
                // Replace only the TTE rows. An earlier version assigned `events`
                // wholesale, which silently destroyed the binary `DiscreteState`
                // templates created above — so a joint TTE + binary `--simulate`
                // emitted zero binary rows, reintroducing the very bug the binary
                // producer exists to fix.
                subject.obs_records.retain(|r| !matches!(r, crate::types::ObsRecord::Event { .. }));
                subject.obs_records.splice(0..0, events);
            }
        }

        // Binary write-back (#760 Slice 1b): stamp each simulated 0/1 outcome onto its
        // template `DiscreteState` row, so the fitted dataset carries the drawn states
        // rather than the all-zero placeholders. Unlike the TTE arm above this is an
        // **in-place merge**, not a wholesale replace, so it composes with whatever
        // records already exist instead of dropping them.
        //
        // Rows are paired per CMT in emission order: `simulate_binary` walks
        // `obs_records` in order and pushes one row per record, and `sims` preserves
        // that order, so the k-th `Category` row on a CMT is the k-th `DiscreteState`
        // row on that CMT. A short `sims` list (records skipped for a NaN predictor —
        // warned about at draw time) leaves the remaining templates untouched rather
        // than shifting every later row onto the wrong record.
        #[cfg(feature = "survival")]
        {
            // Pair each simulated draw with its template by identity `(cmt, raw_time)`,
            // holding a queue per key so that duplicated `[simulation] times` (the parser
            // permits `times = [0.5, 0.5, 2]`) each receive their own draw instead of
            // collapsing onto one. A per-CMT queue alone would misalign after a skipped
            // record; a bare map would drop a duplicate's draw. This does both.
            //
            // A template that receives **no** draw is removed, not left at its
            // placeholder. `simulate_binary` skips a record whose predictor is NaN
            // (warning at draw time), and a placeholder `state = 0` left behind would
            // pass `validate_binary_states` and then be scored by the Bernoulli
            // likelihood as a genuine observed failure — fabricated data, which is worse
            // than the misalignment this replaced.
            let mut drawn: HashMap<(usize, u64), std::collections::VecDeque<usize>> =
                HashMap::new();
            for s in sims {
                if let crate::types::SimOutcome::Category { state } = s.outcome {
                    drawn.entry((s.cmt, s.time.to_bits())).or_default().push_back(state);
                }
            }
            // Runs unconditionally — and now genuinely so. Two gates once suppressed it:
            // an inner `!drawn.is_empty()` (a partially-NaN subject kept its placeholders)
            // and the outer per-subject `continue` on a `sims_by_id` miss (a *fully*
            // NaN-skipped binary-only subject produces zero rows, so `sims_by_id.get`
            // returned `None` and every placeholder reached `fit()` as a fabricated
            // observed 0). The loop now binds an empty `sims` instead of `continue`-ing,
            // so this drop reaches the all-NaN subject too.
            {
                // `retain_records` drops a record's covariate snapshot with it (#2562).
                subject.retain_records(|rec| {
                    let crate::types::ObsRecord::DiscreteState { state, cmt, raw_time, .. } = rec
                    else {
                        return true; // not a discrete row — untouched
                    };
                    // Only this endpoint family's rows are ours to stamp or drop. A CTMM
                    // `DiscreteState` row is also a discrete row, and matching it here
                    // would silently delete it once CTMM simulation lands (#820) —
                    // unreachable today only because CTMM `--simulate` is rejected
                    // upstream, which is exactly the kind of latent data loss this PR
                    // exists to remove.
                    if !binary_cmts.contains(cmt) {
                        return true;
                    }
                    match drawn.get_mut(&(*cmt, raw_time.to_bits())).and_then(|q| q.pop_front()) {
                        Some(next) => {
                            *state = next;
                            true
                        }
                        // No draw for this record (NaN predictor): drop it rather than
                        // fit its placeholder as an observed 0.
                        None => false,
                    }
                });
            }
        }

        // Count write-back (#2877): the binary write-back's shape on `Count` rows —
        // paired by `(cmt, raw_time)` with a queue per key, and a template that received
        // no draw (a record with no count law, warned at draw time) dropped rather than
        // fitted as an observed 0.
        #[cfg(feature = "survival")]
        if !count_cmts.is_empty() {
            let mut drawn: HashMap<(usize, u64), std::collections::VecDeque<u32>> = HashMap::new();
            for s in sims {
                if let crate::types::SimOutcome::Count { count } = s.outcome {
                    drawn.entry((s.cmt, s.time.to_bits())).or_default().push_back(count);
                }
            }
            subject.retain_records(|rec| {
                let crate::types::ObsRecord::Count { count, cmt, raw_time, .. } = rec else {
                    return true;
                };
                match drawn.get_mut(&(*cmt, raw_time.to_bits())).and_then(|q| q.pop_front()) {
                    Some(next) => {
                        *count = next;
                        true
                    }
                    None => false,
                }
            });
        }
    }

    // Every record, not only the Gaussian ones, so a TTE-only `--simulate` run doesn't
    // misleadingly report "0 observations" (#522 review, #3232).
    eprintln!(
        "Loaded {} subjects, {} observations",
        population.subjects.len(),
        population.n_scored_records()
    );

    let init_params = build_init_params(&parsed);
    // Same `--threads` precedence as the data path (#1416).
    let threads_warning = apply_threads_override(&mut parsed.fit_options, overrides.threads);
    let mut result = fit(&parsed.model, &population, &init_params, &parsed.fit_options)?;
    if let Some(w) = threads_warning {
        result.warnings.push(w);
    }
    // No data file to hash — data is simulated in-process. The model's hash and
    // text are the read that was parsed (#1752).
    result.model_path = Some(model_path.to_string());
    result.model_hash = Some(model_hash);
    result.model_text = Some(model_text);
    // Surface any per-subject simulation diagnostics (#762/#763) alongside the fit
    // warnings so the CLI reports a degenerate simulated subject rather than dropping it.
    // `fit()` already built `warnings_structured` from the fit warnings; rebuild it
    // unconditionally so the appended sim warnings also reach the typed / JSON surface
    // (#778/#779), where `classify_warning` tags them `WarningCode::Simulation`. The
    // rebuild is idempotent — a pure function of `result.warnings` — so an empty
    // `sim_warnings` (the common case, and every non-survival build) just reproduces the
    // fit's structured list.
    //
    // Appended **without exact duplicates**. Since #1280 `sim_warnings` also carries the
    // model/data bundle, and this entry point simulates and then fits the *same* model, so
    // every member of that bundle is produced a second time by `fit()` in identical wording —
    // a user running `--simulate` would see each finding twice. Nothing that was in
    // `sim_warnings` before #1280 could collide this way (a degenerate hazard draw has no
    // `fit()` analogue), so the filter removes only the new duplication.
    //
    // Deliberately an *exact* string match, not a code match: the two
    // `W_ODE_SOLVER_DIAGNOSTICS` messages describe different passes — the simulation's, at the
    // template parameters, and the fit's, at the final estimates — carry different counters,
    // and say which is which. Collapsing them by code would drop a real finding.
    for w in sim_warnings {
        if !result.warnings.contains(&w) {
            result.warnings.push(w);
        }
    }
    rebuild_warnings_structured(&mut result);
    // The labels the fit derived on its own copy, onto the population returned for sdtab,
    // as the data path does: without them `OCC` is not written (#1979 review).
    derive_output_occasions(&parsed.model, &parsed.fit_options, &mut population);
    Ok((result, population))
}

/// Read and parse a model file once (#1752), coded by `ferx check`'s model-read
/// classifier (#1772): a file that cannot be read is `E_MODEL_READ`, one that does
/// not parse the parse's code. The message is `ModelSource::read`'s, byte for byte
/// (`model_source_refusal`; #2062 review B1).
pub(crate) fn read_model_source(
    model_path: &str,
) -> Result<crate::io::model_source::ModelSource, EngineError> {
    crate::io::model_source::ModelSource::load(Path::new(model_path), None, "")
        .map_err(crate::api::model_source_refusal)
}

/// Give a model that declares no `model NAME` line the file stem as its name.
/// Shared with `validate_model_file`, so a fit and a check report the same name
/// for the same file (#1395: the check report used the stem unconditionally).
pub(crate) fn set_model_name(model: &mut CompiledModel, path: &str) {
    if model.name == crate::parser::model_parser::UNNAMED_MODEL {
        if let Some(stem) = Path::new(path).file_stem().and_then(|s| s.to_str()) {
            model.name = stem.to_string();
        }
    }
}

fn build_init_params(parsed: &ParsedModel) -> ModelParameters {
    parsed.model.default_params.clone()
}

/// Covariates referenced by the model but missing from the `[covariates]`
/// declaration. These are still read (leniently) so the model works; the parser
/// has already warned that they ought to be declared.
fn undeclared_referenced(model: &CompiledModel, decls: &[CovariateDecl]) -> Vec<String> {
    referenced_columns(model).into_iter().filter(|c| !decls.iter().any(|d| &d.name == c)).collect()
}

/// Build a `SelectionFilter` from a model file's `FitOptions` alone.
/// Returns `None` when no selection rules are set.
///
/// Shared with `ferx check` (`api::validation::check_selection_filter`, #1465), so
/// the records a check reads are the records the CLI fit scores. A second spelling
/// is what the defect was: `validate_model_file` passed `filter: None` while this
/// builder sat two lines from the same `parsed.fit_options`. `validation.rs` does
/// still hold a deliberately *partial* one — `data_selection_reads_cmt` drops
/// `ignore_subjects`, which never reads a row's `CMT` — and that one is not this.
pub(crate) fn build_selection_filter(opts: &FitOptions) -> Result<Option<SelectionFilter>, String> {
    if opts.ignore_exprs.is_empty()
        && opts.accept_exprs.is_empty()
        && opts.ignore_subjects.is_empty()
    {
        return Ok(None);
    }
    SelectionFilter::from_opts(&opts.ignore_exprs, &opts.accept_exprs, &opts.ignore_subjects)
        .map(Some)
}

/// The merged `[data_selection]` expression strings — the model file's plus the
/// caller's (e.g. from the R wrapper), de-duplicated, ignore OR'd and accept AND'd —
/// that [`ReaderSettings::with_call_selection`] records and
/// [`read_population_with`] compiles.
///
/// Split out so the *strings* can be had without the compiled filter (#1409 review).
/// `fit_from_files` reads its population through the merged filter but hands `fit()`
/// the caller's options alone, so `CmtConsumer::DataSelectionFilter` was asked about
/// an empty clause list while the fit had in fact been filtered on a defaulted `CMT`.
/// One implementation of the merge answers both questions, so the filter that runs
/// and the filter the warning reasons about cannot come apart.
pub(crate) fn merge_selection_exprs(
    model_opts: &FitOptions, call_opts: &FitOptions,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    // Merge by accumulating unique strings from both sources.
    let mut ignore = model_opts.ignore_exprs.clone();
    let mut accept = model_opts.accept_exprs.clone();
    let mut subjects = model_opts.ignore_subjects.clone();
    for s in &call_opts.ignore_exprs {
        let t = s.trim().to_string();
        if !ignore.iter().any(|e| e == &t) {
            ignore.push(t);
        }
    }
    for s in &call_opts.accept_exprs {
        let t = s.trim().to_string();
        if !accept.iter().any(|e| e == &t) {
            accept.push(t);
        }
    }
    for s in &call_opts.ignore_subjects {
        // Strip surrounding quotes so a caller-supplied `"3"` matches the same
        // subject as a `.ferx` `ignore_subjects = 3` (the model-file parser
        // already quote-strips). Without this the two sources disagree and a
        // duplicate across them fails to dedup.
        let t = s.trim().trim_matches('"').trim_matches('\'').trim().to_string();
        if !t.is_empty() && !subjects.iter().any(|e| e == &t) {
            subjects.push(t);
        }
    }
    (ignore, accept, subjects)
}

/// Read a model file's dataset the way a fit of that file reads it: its
/// `[covariates]` declarations, `[data]` column renames, `iov_column` and
/// `[data_selection]` filter, routed by the model. [`prepare_run`] reads with
/// this, and so do `run_sir` / `run_covariance` when they re-read `fit.data_path`
/// (#1622), so the re-read cannot drop a clause the fit applied: before it, the
/// re-read took no selection filter and a fit with `ignore_subjects` came back
/// with the ignored subjects in it.
///
/// A failure is the [`Diagnostic`](crate::Diagnostic) `ferx check` gives it
/// ([`read_population_with_diag`]).
pub(crate) fn read_population_as_fitted(
    parsed: &ParsedModel, data_path: &str,
) -> Result<(Population, Option<CovariateTable>), crate::Diagnostic> {
    read_population_with_diag(&parsed.model, &ReaderSettings::from_parsed(parsed), data_path)
}

/// Read `data_path` for `model` with `settings`: [`read_population_for`] with every
/// argument taken from one [`ReaderSettings`] (#1685). The file entry points read
/// through this, so the settings they record on the fit are the ones they used.
///
/// A failure carries the code `ferx check` gives it (#1772): `E_PARSE` on block
/// `data_selection` for a clause that does not compile, `E_MISSING_COVARIATE` /
/// `E_COVARIATE_NOT_NUMERIC` for a covariate the reader finds missing or non-numeric,
/// `E_DATA` for any other read failure.
pub fn read_population_with(
    model: &CompiledModel, settings: &ReaderSettings, data_path: &str,
) -> Result<(Population, Option<CovariateTable>), EngineError> {
    read_population_with_diag(model, settings, data_path).map_err(EngineError::from_diagnostic)
}

/// [`read_population_with`], refusing with the [`Diagnostic`](crate::Diagnostic)
/// `ferx check` gives the same failure (#1774): a selection clause that does not
/// compile through `selection_filter_diagnostic`, a read failure through
/// `data_read_diagnostic`. The message is [`read_population_with`]'s, byte for byte.
pub(crate) fn read_population_with_diag(
    model: &CompiledModel, settings: &ReaderSettings, data_path: &str,
) -> Result<(Population, Option<CovariateTable>), crate::Diagnostic> {
    let filter = reader_filter(settings)?;
    read_population_filtered(model, settings, filter.as_ref(), CsvInput::Path(Path::new(data_path)))
}

/// [`read_population_with`] over a dataset already read into a [`DataSource`]
/// (#2140): the population is parsed from [`DataSource::bytes`], so it and
/// [`DataSource::hash`] describe the same read, where reading the path for the
/// population and hashing it separately could see two versions of the file. A
/// caller holding the dataset in memory builds the source with
/// [`DataSource::from_bytes`] and needs no file at all.
///
/// The same reader as [`read_population_with`], so a source read from a file gives
/// the population, the codes and the messages a read of that file's path gives.
pub fn read_population_with_source(
    model: &CompiledModel, settings: &ReaderSettings, source: &DataSource,
) -> Result<(Population, Option<CovariateTable>), EngineError> {
    reader_filter(settings)
        .and_then(|filter| {
            read_population_filtered(
                model,
                settings,
                filter.as_ref(),
                CsvInput::Bytes(&source.bytes),
            )
        })
        .map_err(EngineError::from_diagnostic)
}

/// Read `data_path` once with `settings` and return the population with the
/// SHA-256 of the bytes it was parsed from (#2140): the read the file entry points
/// stamp `data_hash` from. Failures are [`read_population_with_diag`]'s, in its
/// order: a selection clause that does not compile is reported before the file is
/// opened.
pub(crate) fn read_population_hashed_diag(
    model: &CompiledModel, settings: &ReaderSettings, data_path: &str,
) -> Result<(Population, Option<CovariateTable>, String), crate::Diagnostic> {
    let filter = reader_filter(settings)?;
    let source =
        DataSource::read(data_path).map_err(|e| super::validation::data_read_diagnostic(&e))?;
    let (population, table) =
        read_population_filtered(model, settings, filter.as_ref(), CsvInput::Bytes(&source.bytes))?;
    Ok((population, table, source.hash))
}

/// The `[data_selection]` filter `settings` read with, coded as `ferx check` codes
/// a clause that does not compile.
fn reader_filter(settings: &ReaderSettings) -> Result<Option<SelectionFilter>, crate::Diagnostic> {
    reader_selection_filter(settings).map_err(super::validation::selection_filter_diagnostic)
}

/// The one body behind every [`ReaderSettings`] read: [`read_population_for`] with
/// its arguments taken from `settings`, over a path or bytes.
fn read_population_filtered(
    model: &CompiledModel, settings: &ReaderSettings, filter: Option<&SelectionFilter>,
    input: CsvInput<'_>,
) -> Result<(Population, Option<CovariateTable>), crate::Diagnostic> {
    let fallback: Option<Vec<&str>> =
        settings.fallback_columns.as_ref().map(|cols| cols.iter().map(String::as_str).collect());
    read_population_for_policy(
        model,
        &settings.covariate_decls,
        input,
        fallback.as_deref(),
        settings.iov_column.as_deref(),
        filter,
        &settings.column_map,
        MissingDvPolicy::Skip,
    )
    .map_err(|e| super::validation::data_read_diagnostic(&e))
}

/// Read `data_path` routed by `model`, for the callers that hold a `CompiledModel`
/// but no `ParsedModel`: the `.fitrx` reload (`io::fitrx::load_fit`) and the
/// post-hoc `run_covariance` / `run_sir` re-read of `fit.data_path` when the fit
/// recorded no model file to take the reader settings from. The same reader call
/// as [`read_population_for`] with no covariate declarations and no row filter
/// (but the same model-referenced columns, #1936), so
/// the endpoint's rows come back as event records, not as Gaussian observations
/// (#1199). With a model file, [`read_population_as_fitted`] is the reader.
pub(crate) fn read_population_routed_by(
    model: &CompiledModel, data_path: &Path, iov_column: Option<&str>,
    column_map: &[(String, String)],
) -> Result<Population, String> {
    read_nonmem_csv_routed(
        data_path,
        None,
        None,
        // The same columns `read_population_for` reads for this model (#1936), so
        // a reload's `covariate_names` match the fit's (`PopulationFingerprint`).
        &referenced_columns(model),
        iov_column,
        None,
        &obs_routing_for(model, MissingDvPolicy::Skip),
        column_map,
    )
    .map(|(population, _)| population)
}

/// Read a [`Population`] from `data_path` using the correct reader for `model`.
///
/// When the model declares a `[covariates]` block this routes through the strict
/// reader (validates declared columns exist + are numeric, builds the table, and
/// reads referenced-but-undeclared covariates leniently as `extra`). Otherwise
/// it falls back to the lenient reader with `fallback_columns` (the legacy
/// `covariate_columns` argument, or `None` for auto-detect). Either way every
/// column the model references is read, including a record column or the
/// `iov_column` that auto-detection would skip (#1936).
///
/// When the model contains `[event_model]` blocks (TTE endpoints), TTE rows are
/// automatically routed to `subject.obs_records` instead of the Gaussian parallel
/// vectors. Library consumers (e.g. the R glue) should call this instead of the
/// individual `read_nonmem_csv*` functions so that TTE routing is applied.
pub fn read_population_for(
    model: &CompiledModel, covariate_decls: &Option<Vec<CovariateDecl>>, data_path: &str,
    fallback_columns: Option<&[&str]>, iov_column: Option<&str>, filter: Option<&SelectionFilter>,
    column_map: &[(String, String)],
) -> Result<(Population, Option<CovariateTable>), String> {
    read_population_for_policy(
        model,
        covariate_decls,
        CsvInput::Path(Path::new(data_path)),
        fallback_columns,
        iov_column,
        filter,
        column_map,
        MissingDvPolicy::Skip,
    )
}

/// [`read_population_for`] for a dataset that will be **simulated from** rather
/// than fitted (#957).
///
/// Identical in every respect but one: an `EVID=0`, `MDV=0` record whose `DV`
/// cell is missing (`.` / `NA` / blank) is kept as a **design point** — a
/// sampling time whose observation has not been generated yet — instead of being
/// skipped as a forgotten `MDV=1` (#258). Writing `DV = .` at every sampling time
/// is the natural way to express a design (and is what NONMEM's `$SIMULATION`
/// accepts), so the fitting reading would otherwise return zero simulated rows
/// for the most idiomatic template there is.
///
/// The kept row carries a placeholder DV (`NaN` for a Gaussian endpoint, the
/// endpoint's first declared state code for an integer-coded one) which the
/// simulated value replaces; do **not** pass the returned population to [`fit`].
/// That contract is enforced, not merely documented: a non-finite observation is
/// rejected by `E_NONFINITE_DV` ([`check_model_data`]) at `fit()` entry.
/// `MDV=1` still excludes the record — that is the user explicitly saying it is
/// not an observation.
pub fn read_population_for_simulation(
    model: &CompiledModel, covariate_decls: &Option<Vec<CovariateDecl>>, data_path: &str,
    fallback_columns: Option<&[&str]>, iov_column: Option<&str>, filter: Option<&SelectionFilter>,
    column_map: &[(String, String)],
) -> Result<(Population, Option<CovariateTable>), String> {
    read_population_for_policy(
        model,
        covariate_decls,
        CsvInput::Path(Path::new(data_path)),
        fallback_columns,
        iov_column,
        filter,
        column_map,
        MissingDvPolicy::KeepAsDesign,
    )
}

/// Shared body of [`read_population_for`] (fit: `MissingDvPolicy::Skip`) and
/// [`read_population_for_simulation`] (`KeepAsDesign`). The policy is the only
/// difference between them.
#[allow(clippy::too_many_arguments)]
fn read_population_for_policy(
    model: &CompiledModel, covariate_decls: &Option<Vec<CovariateDecl>>, input: CsvInput<'_>,
    fallback_columns: Option<&[&str]>, iov_column: Option<&str>, filter: Option<&SelectionFilter>,
    column_map: &[(String, String)], missing_dv: MissingDvPolicy,
) -> Result<(Population, Option<CovariateTable>), String> {
    let routing = obs_routing_for(model, missing_dv);
    let (decls, extra) = match covariate_decls {
        Some(d) => (Some(d.as_slice()), undeclared_referenced(model, d)),
        // No block: still read every column the model references (#1936).
        None => (None, referenced_columns(model)),
    };
    read_nonmem_csv_routed_from(
        input,
        fallback_columns,
        decls,
        &extra,
        iov_column,
        filter,
        &routing,
        column_map,
    )
}

/// `settings` with the caller's `[data_selection]` clauses merged in, the
/// way [`fit_from_files`](crate::fit_from_files) merges its options with the
/// model file's: de-duplicated, ignore OR'd and accept AND'd.
pub(crate) fn with_call_selection(
    mut settings: ReaderSettings, call: &FitOptions,
) -> ReaderSettings {
    let own = FitOptions {
        ignore_exprs: std::mem::take(&mut settings.ignore_exprs),
        accept_exprs: std::mem::take(&mut settings.accept_exprs),
        ignore_subjects: std::mem::take(&mut settings.ignore_subjects),
        ..FitOptions::default()
    };
    let (ignore, accept, subjects) = merge_selection_exprs(&own, call);
    settings.ignore_exprs = ignore;
    settings.accept_exprs = accept;
    settings.ignore_subjects = subjects;
    settings
}

/// The `[data_selection]` filter `settings` describe, if any.
fn reader_selection_filter(settings: &ReaderSettings) -> Result<Option<SelectionFilter>, String> {
    if settings.ignore_exprs.is_empty()
        && settings.accept_exprs.is_empty()
        && settings.ignore_subjects.is_empty()
    {
        return Ok(None);
    }
    SelectionFilter::from_opts(
        &settings.ignore_exprs,
        &settings.accept_exprs,
        &settings.ignore_subjects,
    )
    .map(Some)
}
