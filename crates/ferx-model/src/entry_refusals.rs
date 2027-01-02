//! The codes of the refusals only an entry point raises (#1774).
//!
//! `ferx check` cannot reach these: it has no `SimulateOptions`, no adaptive controller
//! and no adaptive spec, and it does not ask whether a model can be predicted or
//! simulated (`fit()` supports CTMM, so a CTMM model is valid). Each code is assigned
//! here and nowhere else, one constructor per cause, so two call sites refusing for the
//! same reason cannot give two codes. Every constructor keeps the caller's message as
//! is, so `to_string()` is the text the refusal had before it carried a code.
//!
//! The two refusals that reuse a code `ferx check` or another entry point already has
//! (`E_PARAM_SHAPE`, `E_MISSING_COVARIATE`) are built here too, by name.
//!
//! So are the input refusals of the post-hoc steps on a fit, `run_sir` and
//! `run_covariance` (#1774 part b): `ferx check` has no fit, so it cannot reach an
//! input missing from one (`E_FIT_INPUT_MISSING`), a file changed since it
//! (`E_FIT_INPUT_CHANGED`) or a model that is not its own (`E_FIT_INPUT_MODEL`,
//! and `E_THETA_LENGTH` for the θ count), and it runs no SIR, so it cannot refuse
//! SIR's settings (`E_SIR_OPTIONS`) or a fit with nothing free to sample
//! (`E_SIR_NOTHING_TO_SAMPLE`). Their re-reads of the model and data files are
//! not here: those failures are `ferx check`'s own, and are coded by its read
//! classifiers in `validation.rs`.
//!
//! Two more have no `ferx check` path (#2044): ODE solver settings on a hand-built
//! `FitOptions` (`E_ODE_SOLVER_OPTIONS`; `ferx check` reads a model file, whose
//! parser refuses the same values as `E_PARSE`), and a logit-scaled θ estimated
//! outside (0, 1), which only a fit has (`E_LOGIT_THETA_OUT_OF_RANGE`).

use crate::diagnostics::{Diagnostic, EngineError};

/// The one builder: an error diagnostic with an optional block.
fn diag(code: &str, block: Option<&str>, message: String) -> Diagnostic {
    let d = Diagnostic::error(code, message);
    match block {
        Some(b) => d.with_block(b),
        None => d,
    }
}

fn coded(code: &str, block: Option<&str>, message: String) -> EngineError {
    EngineError::from_diagnostic(diag(code, block, message))
}

/// `E_PARAM_SHAPE`: an Ω, σ or Ω_IOV whose shape is not the model's (#1764), including
/// a missing Ω_IOV on a model with κ, which `simulate*` refuses with #1019's message.
pub fn param_shape(message: impl Into<String>) -> EngineError {
    coded("E_PARAM_SHAPE", None, message.into())
}

/// `E_MISSING_COVARIATE` on block `adaptive_dosing`: an `[adaptive_dosing] observe`
/// expression reads a covariate the data lack, the cause `ferx check` gives that code for
/// a model expression. `simulate_adaptive_from_spec` adds its context.
pub fn observe_covariate_missing(message: impl Into<String>) -> EngineError {
    coded("E_MISSING_COVARIATE", Some("adaptive_dosing"), message.into())
}

/// `E_NESTED_LEVEL_SIMULATE_UNSUPPORTED`: a model with nested levels (more than one
/// `level`, #1082) reached an adaptive-dosing entry point, whose seeded κ stream draws
/// one κ per occasion and has no per-level draw yet. `simulate*` draws per level since
/// #1082 PR4.
pub fn nested_level_simulate_unsupported() -> EngineError {
    coded(
        "E_NESTED_LEVEL_SIMULATE_UNSUPPORTED",
        Some("parameters"),
        "adaptive dosing does not yet support nested levels (more than one `level`): it \
         draws one kappa per occasion, and a kappa at an outer level must be drawn once per \
         group and shared by the groups inside it. `simulate()` and \
         `simulate_with_uncertainty()` support the model."
            .to_string(),
    )
}

/// `E_LEVEL_MIXED_WITH_IOV_COLUMN` on a `simulate*` entry point: a derived `iov_occasion`
/// rule handed with a nested model, whose groups are its level cells (#1082 PR4). `fit()`
/// refuses the same rule.
pub fn level_mixed_with_iov_rule(first_level: &str) -> EngineError {
    coded(
        "E_LEVEL_MIXED_WITH_IOV_COLUMN",
        Some("fit_options"),
        format!(
            "the simulate options set `iov_occasion` on a model that declares `level \
             {first_level}`. The levels already define the groups; leave `iov_occasion` unset \
             (or `column`)."
        ),
    )
}

/// `E_CTMM_UNSUPPORTED`: a `[markov_model]` CTMM endpoint reached `predict*` / `simulate*`,
/// which have no state-occupancy path yet (#759, #820).
#[cfg(feature = "markov")]
pub fn ctmm_unsupported(message: impl Into<String>) -> EngineError {
    coded("E_CTMM_UNSUPPORTED", Some("markov_model"), message.into())
}

/// `E_DTMM_UNSUPPORTED`: a `[markov_model] type = dtmm` endpoint reached an entry point with
/// no DTMM path (#3319): `predict()` with no continuous observation, a `[simulation]` design,
/// or `simulate*` on a model with IOV.
#[cfg(feature = "markov")]
pub fn dtmm_unsupported(message: impl Into<String>) -> EngineError {
    coded("E_DTMM_UNSUPPORTED", Some("markov_model"), message.into())
}

/// `E_VPC_TTE_INPUT`: an input `vpc_tte`, `vpc_rtte`, `vpc_kmmc` or `vpc_cif` would draw
/// a wrong curve or band from (#1886, #1887) — several TTE endpoints and no `cmt`, an
/// endpoint of the wrong kind (repeated events for `vpc_tte`, `vpc_kmmc` and `vpc_cif`, a
/// single event for `vpc_rtte`), left truncation, an interval-censored record, bad band
/// probabilities, too few replicates, too many strata, a missing KMMC covariate, a subject
/// without a record on every cause, and the like. `ferx check` has no VPC options, so only
/// those four entry points raise it.
#[cfg(feature = "survival")]
pub fn vpc_tte_input(message: impl Into<String>) -> EngineError {
    coded("E_VPC_TTE_INPUT", None, message.into())
}

/// `E_NPDE_TTE_INPUT`: an input `compute_tte_npde` would score wrongly (#1889) — no TTE
/// endpoint, more than one (competing risks), a repeated-events endpoint, left
/// truncation, an interval-censored record, more than one record per subject on the
/// endpoint, a time that is not finite and non-negative, a duplicated subject id, no
/// record on the endpoint, or `nsim = 0`. At fit time the same input is the warning
/// `W_NPDE_TTE_SKIPPED`, never this error.
#[cfg(feature = "survival")]
pub fn npde_tte_input(message: impl Into<String>) -> EngineError {
    coded("E_NPDE_TTE_INPUT", None, message.into())
}

/// `E_NPDE_INPUT`: an input `compute_npde_npd` would score wrongly (#3573): `nsim = 0`,
/// which draws no reference distribution, so every score would be `NaN`. A fit never
/// raises it, since `npde_nsim = 0` skips the NPDE step.
pub fn npde_input(message: impl Into<String>) -> EngineError {
    coded("E_NPDE_INPUT", None, message.into())
}

/// `E_DENSITY_UNSUPPORTED`: a non-Gaussian random-effect distribution (`density`, #1716)
/// beside a feature or under an estimator whose objective does not carry it yet.
pub fn density_unsupported(message: impl Into<String>) -> EngineError {
    coded("E_DENSITY_UNSUPPORTED", Some("parameters"), message.into())
}

/// `E_TTE_NOT_SIMULATABLE`: a TTE endpoint and population the event-time simulator
/// cannot draw from — more than one recurrent stream on a subject, a recurrent cause
/// beside a competing single-event one, several records of a subject on one
/// single-event CMT (#3797), an EVID=3/4 reset under a recurrent or an
/// ODE-accumulated hazard, or left truncation under an ODE-accumulated hazard.
#[cfg(feature = "survival")]
pub fn tte_not_simulatable(message: impl Into<String>) -> EngineError {
    coded("E_TTE_NOT_SIMULATABLE", Some("event_model"), message.into())
}

/// `E_SIMULATE_HORIZON`: the simulation's administrative horizon is missing where a
/// recurrent or ODE-accumulated TTE endpoint needs one, is not finite and positive, or
/// lies below a subject's entry time. `run_model_simulate` raises it for a `[simulation]`
/// block with a TTE endpoint of any kind and no `horizon`, the censoring time of its
/// template rows (#1788).
pub fn simulate_horizon(message: impl Into<String>) -> EngineError {
    coded("E_SIMULATE_HORIZON", None, message.into())
}

/// `E_DATA_PATH_MISSING`: a file entry point (`fit_from_files`, `prepare_run` and the
/// `run_model_with_data*` family) was given no data path and the model file has no
/// `[data] path` — no `[data]` block, or one that only maps columns (#2914) — so
/// there is nothing to fit against (#1788). `ferx check` skips its
/// data checks in that case instead of refusing, so only the entry points raise it.
/// `resolve_data_path` keeps returning the same text as a `String`.
pub fn data_path_missing(message: String) -> EngineError {
    coded("E_DATA_PATH_MISSING", None, message)
}

/// `E_MISSING_BLOCK` on block `simulation`: `run_model_simulate` on a model file with no
/// `[simulation]` block (#1788), the code `ferx check` gives a required block that is
/// absent.
pub fn simulation_block_missing() -> EngineError {
    coded(
        "E_MISSING_BLOCK",
        Some("simulation"),
        "Model file has no [simulation] block — use --data instead".to_string(),
    )
}

/// `E_SIMULATION_DESIGN` on block `simulation`: a `[simulation]` design that gives the
/// model's endpoints nothing to observe — no `times` for a continuous or binary endpoint,
/// or no `times` and no TTE endpoint to observe at a `horizon` (#1788).
pub fn simulation_design(message: impl Into<String>) -> EngineError {
    coded("E_SIMULATION_DESIGN", Some("simulation"), message.into())
}

/// `E_MISSING_COVARIATE` on block `simulation`: the model references a covariate the
/// `[simulation]` design does not state (#1083, #1788). The design is the dataset of a
/// simulated trial, so this is the code `ferx check` gives a dataset missing one.
pub fn simulation_covariate_missing(message: String) -> EngineError {
    coded("E_MISSING_COVARIATE", Some("simulation"), message)
}

/// `E_PROPENSITY_INPUT`: propensity-score matching was requested on a population it
/// cannot compute posthoc etas from — empty, a subject with no observations, a
/// subject with a non-finite `DV`, or a `[mixture]` model, whose posthoc etas would be
/// estimated under class 1 rather than each subject's own class (#2163).
pub fn propensity_input(message: impl Into<String>) -> EngineError {
    coded("E_PROPENSITY_INPUT", None, message.into())
}

/// `E_ADAPTIVE_UNSUPPORTED`: a model the adaptive-dosing driver cannot simulate
/// faithfully — no `[odes]` block, an SDE, a covariate-selected `[error_model]`, a
/// residual `correlation` line — or a base regimen × EVID=3/4 reset under a time-varying
/// covariate or IOV. Once the driver runs (#1983): a base regimen it cannot
/// replay under a time-varying covariate or IOV, a non-finite break time, or a dose
/// clock the RHS reads before any dose. `block` is the block at fault, when one is.
pub fn adaptive_unsupported(block: Option<&str>, message: impl Into<String>) -> EngineError {
    EngineError::from_diagnostic(adaptive_unsupported_diag(block, message))
}

/// [`adaptive_unsupported`] as a [`Diagnostic`], for `compile_adaptive`'s ODE gate.
pub fn adaptive_unsupported_diag(block: Option<&str>, message: impl Into<String>) -> Diagnostic {
    diag("E_ADAPTIVE_UNSUPPORTED", block, message.into())
}

/// `E_ADAPTIVE_OPTIONS`: `AdaptiveSimulateOptions` that give no usable schedule — an
/// empty or not finite and strictly increasing `decision_times`, more decisions than
/// `max_decisions`, or one the driver cannot key against a subject's own break times
/// (#1983) — monitors it cannot read, or that set `decision_times` / `monitors` where
/// the `[adaptive_dosing]` spec already owns them.
pub fn adaptive_options(message: impl Into<String>) -> EngineError {
    coded("E_ADAPTIVE_OPTIONS", None, message.into())
}

/// `E_RUN_SPEC`: a run-spec file (`.ferxsim`, #948) that does not describe a run — no
/// `[model]` block, a `[simulation]` or `[adaptive_dosing]` block that is also in the model
/// file, one that belongs to the model file or is no block at all, one written twice, a line outside any block — or a run whose
/// block or arguments do not fit the kind of simulation asked for.
pub fn run_spec_diag(block: Option<&str>, message: impl Into<String>) -> Diagnostic {
    diag("E_RUN_SPEC", block, message.into())
}

/// `E_SUPPLIED_ETAS`: per-subject η (and κ) handed to an adaptive run,
/// `predict_survival_at_etas_diag` or `simulate_at_etas_diag` that cannot be used as given
/// (#1594, #1885, #3424): a table whose IDs and rows differ in count, a row that is not one
/// finite value per named η (or κ), a repeated ID (or ID and occasion), η or κ names that
/// are not the model's in the model's order, a `[mixture]` model, a subject with no
/// supplied η (an adaptive run only under `UnmatchedSubjects::Refuse`), and, for
/// `simulate_at_etas_diag`, `match_method`, a fit's κ̂ without labels or under another
/// occasion rule, supplied κ on nested levels, or a subject without κ.
pub fn supplied_etas(message: impl Into<String>) -> EngineError {
    coded("E_SUPPLIED_ETAS", None, message.into())
}

/// `E_DUPLICATE_SUBJECT_ID`: a population in which one subject id names two subjects
/// (`Population::repeated_id`), refused where the
/// run uses the id string as a key (#3469): an adaptive run (its assay noise, κ and
/// mixture class are drawn per id), `simulate*` on a `[mixture]` model (the class is drawn
/// per id), and supplied η (matched to subjects by id). `why` is the entry's sentence on
/// what it keys by id. `fit()` and `simulate*` on any other model key nothing on the id,
/// so they accept such a population.
pub fn repeated_subject_id(
    population: &crate::types::Population, why: &str,
) -> Result<(), EngineError> {
    match population.repeated_id() {
        None => Ok(()),
        Some((id, first, second)) => Err(coded(
            "E_DUPLICATE_SUBJECT_ID",
            None,
            format!(
                "subject id {id} is used by subjects {first} and {second} of the population \
                 (the data reader starts a new subject wherever ID changes). {why} Give each \
                 subject a unique ID."
            ),
        )),
    }
}

/// `E_ADAPTIVE_CONTROLLER_ACTION`: a controller returned an action the driver refuses —
/// a dose with a non-finite or negative amount, a rate that is not positive and finite,
/// compartment 0 or one past the model's states, a compartment fed by an input-rate
/// function or carrying a lag, or a `Stop` with actions after it (#1983). The
/// controller is the caller's code, so this is an input refusal, although it depends on
/// the simulated state and `ferx check` cannot see it. `simulate_adaptive` only: on
/// `simulate_adaptive_from_spec` the controller is compiled from the spec's `route`, so
/// the same refusal is [`adaptive_spec`].
pub fn adaptive_controller_action(message: impl Into<String>) -> EngineError {
    coded("E_ADAPTIVE_CONTROLLER_ACTION", None, message.into())
}

/// A refusal of the reactive driver (`ode_predictions_adaptive_impl`) as the code its
/// kind names (#1983). Its runtime failures carry no code and do not come here.
pub fn adaptive_driver_refusal(
    kind: crate::ode::AdaptiveRefusalKind, message: String,
) -> EngineError {
    use crate::ode::AdaptiveRefusalKind as K;
    match kind {
        K::Options => adaptive_options(message),
        K::Unsupported => adaptive_unsupported(None, message),
        K::ControllerAction => adaptive_controller_action(message),
        // The data-row check's code (`check_residual_magnitude`): the same mistake, met
        // at a decision instead of an observation row (#2741).
        K::RuvMagnitude => coded("E_RUV_MAGNITUDE_NONPOSITIVE", Some("error_model"), message),
    }
}

/// `E_ADAPTIVE_SPEC`: an `[adaptive_dosing]` spec that does not compile against the
/// model — an invariant the block parser checks, an `assay_cmt` out of range or with no
/// `[error_model]` to draw its assay from (#1983), a `route` compartment out of range or
/// fed by an input-rate function, a `route` dose the driver refuses (#1983), or an
/// `observe` expression that does not compile.
pub fn adaptive_spec(message: impl Into<String>) -> Diagnostic {
    diag("E_ADAPTIVE_SPEC", Some("adaptive_dosing"), message.into())
}

/// `E_ADAPTIVE_DOSE_VALUE`: an `[adaptive_dosing]` dose expression (`start_dose`,
/// `dose_bounds`, `levels`) whose value for one subject breaks a dose invariant — not
/// finite, negative, a `start_dose` outside the bounds or off the ladder, a rung outside
/// the bounds, a ladder that does not increase, no multiple of `round_to` within the
/// bounds, or a low bound of 0 with `round_to` under percentage steps (#944). Checked for
/// every subject before
/// any subject runs, except an oracle subject (`dose_knowledge = oracle`), checked in each
/// replicate after its draw; the message names the subject (and that replicate) and the
/// values read.
pub fn adaptive_dose_value(message: impl Into<String>) -> EngineError {
    coded("E_ADAPTIVE_DOSE_VALUE", Some("adaptive_dosing"), message.into())
}

/// `E_ADAPTIVE_DOSE_KNOWLEDGE`: an `[adaptive_dosing]` dose expression reads a
/// subject's individual parameter or random effect, and some subject's η are drawn by
/// the simulation, under `dose_knowledge = known` (#944). Refused before any subject
/// runs; the message lists the drawn subjects and the three routes.
pub fn adaptive_dose_knowledge(message: impl Into<String>) -> EngineError {
    coded("E_ADAPTIVE_DOSE_KNOWLEDGE", Some("adaptive_dosing"), message.into())
}

/// `E_THETA_LENGTH`: a θ whose length is not the model's (#1614, #1615) — a
/// parameter vector handed to a `simulate*` / `predict*` entry point, or the fit's θ
/// against the model `run_sir` / `run_covariance` run on (#1774).
pub fn theta_length(message: impl Into<String>) -> EngineError {
    coded("E_THETA_LENGTH", None, message.into())
}

/// `E_FIT_INPUT_MISSING`: a post-hoc step on a fit (`run_sir`, `run_covariance`)
/// needs an input that neither the caller passed nor the fit records — the model
/// file's path, the data file's path, SIR's covariance matrix, the population of an
/// IOV model passed as `model = Some` on a fit with no recorded reader settings, the
/// occasion rule of an IOV fit whose population carries no occasion labels, or the
/// fitted values of a `[mixture]` fit's per-class overrides (which
/// `simulate_with_uncertainty` needs too), and the covariance matrix or SIR
/// resamples `simulate_with_uncertainty` draws from, absent or empty (#2044).
pub fn fit_input_missing(message: impl Into<String>) -> EngineError {
    coded("E_FIT_INPUT_MISSING", None, message.into())
}

/// `E_FIT_INPUT_CHANGED`: a file a post-hoc step re-reads (`fit.model_path`,
/// `fit.data_path`) no longer has the SHA-256 the fit recorded.
pub fn fit_input_changed(message: impl Into<String>) -> EngineError {
    EngineError::from_diagnostic(fit_input_changed_diag(message))
}

/// [`fit_input_changed`] as a [`Diagnostic`], for the model-read classifier
/// (`validation::model_source_diagnostic`), which codes the model file's hash
/// failure beside its read and parse failures.
pub fn fit_input_changed_diag(message: impl Into<String>) -> Diagnostic {
    diag("E_FIT_INPUT_CHANGED", None, message.into())
}

/// `E_FIT_INPUT_MODEL`: the model a post-hoc step would run on is not the one the
/// fit was made with — a supplied model bound with other data-derived bindings than
/// the fit's, or (on a fit that records none) with covariate statistics the
/// population does not reproduce, a model whose η count is not the width of the
/// fit's per-subject η̂, a `[mixture]` fit whose packed estimate has another layout
/// or no longer reproduces its reported estimates, or a covariance matrix that is
/// not the size of the model's packed parameters (SIR's proposal, or the covariance
/// or SIR resamples `simulate_with_uncertainty` draws from, #2044).
pub fn fit_input_model(message: impl Into<String>) -> EngineError {
    coded("E_FIT_INPUT_MODEL", None, message.into())
}

/// `E_SIR_OPTIONS`: SIR settings the importance resampler cannot run with —
/// `sir_resamples` above `sir_samples`, a `sir_df` that is not a valid Student-t
/// degrees of freedom, or `sir_scale = natural` on a model with `prior(...)`.
pub fn sir_options(message: impl Into<String>) -> EngineError {
    coded("E_SIR_OPTIONS", None, message.into())
}

/// `E_ODE_SOLVER_OPTIONS`: ODE solver settings on a caller's `FitOptions` that no
/// solver can run with — an `ode_reltol` / `ode_abstol` that is not finite and
/// positive, or `ode_max_steps = 0` (#2044). A model file's `[fit_options]` never
/// gets here: the parser refuses the same values as `E_PARSE`, so only a hand-built
/// `FitOptions` handed to `run_sir` / `run_covariance` / `run_sir_core` reaches it.
pub fn ode_solver_options(message: impl Into<String>) -> EngineError {
    coded("E_ODE_SOLVER_OPTIONS", None, message.into())
}

/// `E_LOGIT_THETA_OUT_OF_RANGE` on block `parameters`: a free θ used as
/// `logit(θ)` inside an `inv_logit` (`inv_logit(logit(θ) + …)`, #3625) whose estimate is not strictly inside (0, 1), so it has
/// no logit-scale draw (#1548, #2044). Reachable only with a declared upper bound
/// above 1; the suggestion is that fix, and `Display` folds it in after the message,
/// so `to_string()` is the text the refusal had before it carried a code.
pub fn logit_theta_out_of_range(name: &str, estimate: f64) -> Diagnostic {
    diag(
        "E_LOGIT_THETA_OUT_OF_RANGE",
        Some("parameters"),
        format!(
            "Cannot draw parameter uncertainty for {name}: it is used as \
             logit({name}) inside inv_logit, so it must lie strictly inside \
             (0, 1), but its estimate is {estimate}."
        ),
    )
    .with_suggestion("declare its upper bound below 1 (e.g. 0.999) and refit")
}

/// `E_SIR_NOTHING_TO_SAMPLE`: every packed parameter of the fit is FIX, so SIR has
/// no free direction to propose in. The model's own `[parameters]`, not the SIR
/// settings, which is why it is not `E_SIR_OPTIONS`.
pub fn sir_nothing_to_sample(message: impl Into<String>) -> EngineError {
    coded("E_SIR_NOTHING_TO_SAMPLE", Some("parameters"), message.into())
}
