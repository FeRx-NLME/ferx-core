//! Extracted verbatim from `api/mod.rs` (production peel). See the module-
//! doc / Key Modules table for the split rationale.
use super::*;
use crate::diagnostics::{first_error, EngineError};
use crate::sim::adaptive::{
    AdaptiveRun, AdaptiveSubjectMetrics, ControllerCtx, DecisionLogEntry, DoseAction,
    DoseLedgerEntry, MonitorSpec,
};
use crate::sim::adaptive_audit::DecisionAudit;
#[allow(unused_imports)]
use ferx_model::internal::*;
use nalgebra::DVector;
use rand::RngExt;
use std::collections::HashMap;

/// Reject an adaptive-dosing simulation on a covariate-selected error model (#658).
///
/// The adaptive assay resolves residual variance by the monitored **compartment**
/// number (`residual_variance_at(cmt, …)`), but `ErrorSpec::Selected`'s `endpoints`
/// map is keyed by the selector's **0-based branch index**, not CMT. A CMT-keyed
/// lookup misses and `variance_at` returns `NaN`, silently corrupting the assay
/// draw. The combination has no coherent meaning today, so reject it loudly rather
/// than emit NaN observations.
pub(crate) fn reject_selected_error_for_adaptive(model: &CompiledModel) -> Result<(), EngineError> {
    if matches!(model.error_spec, ErrorSpec::Selected { .. }) {
        return Err(crate::entry_refusals::adaptive_unsupported(
            Some("error_model"),
            "adaptive-dosing simulation does not support a covariate-selected `[error_model]` \
             (`if (COV …) { … } else { … }`): the assay keys residual error by the monitored \
             compartment, but a selected error model keys endpoints by covariate branch. Use a \
             single-endpoint error model for the monitored signal.",
        ));
    }
    Ok(())
}

/// The model-vs-data checks both public adaptive entry points run before anything
/// else touches the population: `check_simulation_data` (the list every other
/// simulate entry point runs, #1083), then the `Selected` error-model reject (#658).
///
/// One helper, not two copies: `simulate_adaptive` once ran only the second half,
/// so a model covariate absent from the data read as `0.0` and the run returned
/// `Ok` — the frozen-replay verifier passed too, since it replays the same
/// snapshots (#1571).
pub(crate) fn check_adaptive_model_data(
    model: &CompiledModel, population: &Population,
) -> Result<(), EngineError> {
    if model.has_nested_levels() {
        return Err(crate::entry_refusals::nested_level_simulate_unsupported());
    }
    first_error(&check_simulation_data(model, population))?;
    reject_selected_error_for_adaptive(model)
}

/// Reject the model / data combinations the reactive driver cannot yet simulate
/// *faithfully*. The adaptive path carries no process noise, so an SDE `[diffusion]`
/// model would be **silently** wrong — a violation of the "never a silent wrong
/// answer" contract this module promises. Until it is properly supported (#717),
/// reject it with a typed error. Both public entry points funnel through
/// `run_adaptive_population`, so guarding there covers `simulate_adaptive` and
/// `simulate_adaptive_from_spec`.
///
/// Time-varying covariates (and a `TIME`-in-PK model) are **no longer** rejected:
/// the driver recomputes PK per event/segment from the covariate active in that
/// segment (#700). Inter-occasion variability (IOV / `kappa`) is **no longer**
/// rejected either: a fresh κ is drawn per decision (occasion g starts at decision g)
/// and threaded through the per-segment eta (#701). A segment runs under the κ of the
/// record that ends it, and every decision is a record, so the piece of a window that
/// ends at decision g+1 runs under κ_{g+1} (#2771, #2895). System-reset events
/// (EVID=3) are **no longer** rejected: the reactive driver now zeros the
/// compartments at each reset and turns off infusions opened before it, and the
/// frozen-replay verifier is reset-aware, so the reset is honored and checked (#716).
pub(crate) fn reject_unsupported_adaptive(
    model: &CompiledModel, population: &Population,
) -> Result<(), EngineError> {
    // Two subjects with one id would draw identical assay noise, κ and mixture class, and
    // share one row of supplied η (#3469).
    crate::entry_refusals::repeated_subject_id(
        population,
        "An adaptive run keys each subject's random draws (assay noise, κ, mixture class) by \
         subject id, so the two subjects would draw the same values.",
    )?;
    if model.is_sde() {
        return Err(crate::entry_refusals::adaptive_unsupported(
            Some("diffusion"),
            "adaptive-dosing simulation does not support stochastic (`[diffusion]` / SDE) \
             models: the reactive integrator is deterministic and would silently drop the \
             process-noise term. Use the deterministic ODE model for adaptive dosing.",
        ));
    }
    // The controller's `Dv` readings draw assay noise one row at a time
    // (`assay_resid_var`), which carries no between-row term: repeated readings in
    // one block would come out independent (#1081).
    if let Some(line) = crate::api::validation::residual_correlation_line(model) {
        return Err(crate::entry_refusals::adaptive_unsupported(
            Some("error_model"),
            format!(
                "adaptive-dosing simulation does not support `{line}`: the controller draws its \
                 assay noise one reading at a time, so readings in one block would be \
                 independent. Drop the line for the adaptive simulation."
            ),
        ));
    }
    // LTBS (`log(DV) ~ additive(…)`) puts the prediction and σ on the log scale. The
    // driver reads and noises the linear readout and returns it unlogged, so a `Dv`
    // signal would carry a log-scale σ on a linear value and every trajectory row
    // would disagree with `simulate()` (#2129).
    if model.log_transform {
        return Err(crate::entry_refusals::adaptive_unsupported(
            Some("error_model"),
            "adaptive-dosing simulation does not support a log-transformed error model \
             (`log(DV) ~ …` / `DV ~ log_additive(…)`): the controller reads and noises the \
             linear readout and the trajectories are returned unlogged, so they would not be \
             on the model's scale. Use an untransformed error model for the adaptive \
             simulation.",
        ));
    }
    // Time-varying covariates (and `TIME`-in-PK, #700), IOV (#701), and system-reset
    // events (EVID=3, #716) are all now supported by the reactive driver and are no
    // longer rejected here.
    Ok(())
}

/// Options for [`simulate_adaptive`].
///
/// `#[non_exhaustive]`: later knobs (per-subject schedules, the `Dv` path) land
/// as added fields; construct via [`AdaptiveSimulateOptions::default`] and assign
/// the fields you need.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AdaptiveSimulateOptions {
    /// Seed for reproducibility. `None` draws η from entropy.
    pub seed: Option<u64>,
    /// Decision schedule on the subject clock — the times the controller is
    /// consulted. The same schedule is used for every subject in this slice.
    /// Must be non-empty: an empty schedule never consults the controller and is
    /// rejected (it would otherwise be a silent dose-free run).
    pub decision_times: Vec<f64>,
    /// Signals the controller may read at each decision. Each monitor resolves on
    /// its own [`crate::sim::adaptive::ObserveMode`]: `Ipred` reads the latent
    /// prediction; `Dv` adds the endpoint's assay-noise draw (`IPRED + ε·√σ²`) on
    /// the monitor's per-subject RNG substream (#391 S1.5).
    pub monitors: Vec<MonitorSpec>,
    /// Run the frozen-schedule replay verifier after each (subject, replicate)
    /// (default `true`), and on [`simulate_adaptive_from_spec`] the decision audit,
    /// which replays the block's rules on the logged signals (#947). A divergence is a
    /// typed `Err` that taints the whole result — never a buried warning (#391 Part E).
    pub verify: bool,
    /// Per-run decision cap — the runaway / closed-loop guard. The driver errors
    /// if a schedule exceeds it.
    pub max_decisions: usize,
    /// The dosing interval in force at the first decision (#945). `None` (the
    /// default) makes every point of `decision_times` due, as before; `Some(Δ)`
    /// consults the controller only once `Δ` has passed since the last decision it
    /// was consulted at, and logs the points in between as
    /// [`crate::sim::adaptive::DecisionOutcome::NotDue`]. `Δ` must be positive and
    /// finite, and every due time it produces must land on a point of
    /// `decision_times`. A controller changes it with
    /// [`crate::sim::adaptive::DoseAction::SetInterval`].
    pub start_interval: Option<f64>,
    /// Which covariate row a decision carries as a record (#2895): see
    /// [`crate::sim::adaptive::DecisionCovariates`]. `None` (the default) is LOCF, the
    /// row the controller reads. A declarative `[adaptive_dosing]` block sets it with its
    /// own `decision_covariates` key instead, so `simulate_adaptive_from_spec` refuses a
    /// `Some` here, as it refuses `decision_times`.
    pub decision_covariates: Option<crate::sim::adaptive::DecisionCovariates>,
    /// Assay replicates per `(draw, sim, subject)` (#946), `R ≥ 1`, default `1`. Each
    /// subject's η and mixture class are drawn once per `(draw, sim)` and held fixed across
    /// reps `1..=R`, while IOV κ and the `Dv` assay noise are redrawn per rep, so the
    /// controller re-runs on the same patient under new within-subject noise. Every row
    /// except the trajectories (`ledger`, `decisions`, `metrics`) carries its `rep`;
    /// `trajectories` holds rep 1 only. `R ≥ 2` is what lets
    /// [`super::decompose_adaptive`] separate the within-subject layer from BSV, at `R×`
    /// the runs. `R = 1` is bit-identical to a run without replicates. Allowed on both
    /// entries.
    pub n_reps: usize,
}

impl Default for AdaptiveSimulateOptions {
    fn default() -> Self {
        Self {
            seed: None,
            decision_times: Vec::new(),
            monitors: Vec::new(),
            verify: true,
            max_decisions: 10_000,
            start_interval: None,
            decision_covariates: None,
            n_reps: 1,
        }
    }
}

/// Result of [`simulate_adaptive`]: the three Part-D artifacts that must agree,
/// returned as one verified unit so a caller can never pair a trajectory with
/// the wrong ledger. All three are long-form rows tagged by `(draw, sim, id)`.
///
/// `#[non_exhaustive]`: the remaining Part-D artifacts (a run manifest) land as added
/// fields without breaking callers who receive this struct. The population summary is
/// not a field: [`super::summarize_adaptive`] computes it from this result.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AdaptiveSimulationResult {
    /// Per-observation predictions: one row per (replicate, subject, obs time).
    /// `ipred` and the `Continuous` value are the individual prediction. Assay-
    /// noised DV monitoring (used for the controller's decisions) is applied inside
    /// the run via each `Dv` monitor's RNG substream, not emitted as a separate row.
    pub trajectories: Vec<SimulationResult>,
    /// Every dose the controllers actually issued, tagged by `(draw, sim)`.
    pub ledger: Vec<DoseLedgerEntry>,
    /// One row per decision (including holds), in schedule order, up to and
    /// including any `Stop`.
    pub decisions: Vec<DecisionLogEntry>,
    /// Per-subject outcome metrics (#391 S2.4): one row per realized `(subject,
    /// draw, sim)` run — cumulative dose, dose-change / hold / discontinuation
    /// counts, the signal summary (on the latent signal, #946), and `pct_readings_in_window` when the block
    /// declares a `target_window`. Derived from `ledger` + `decisions` alone (no
    /// re-integration). The population summary with bands across parameter draws is
    /// [`super::summarize_adaptive`].
    pub metrics: Vec<AdaptiveSubjectMetrics>,
    /// The parameter sets of a run with parameter uncertainty
    /// ([`AdaptiveInputs::with_uncertainty`], #946): one per draw, in draw order, the θ,
    /// Ω, σ and Ω_IOV every row tagged with that `draw` was simulated under. Empty for a
    /// run without uncertainty, whose every row is `draw = 1` at the inputs' parameters.
    pub parameters: Vec<DrawnParameters>,
    /// The run's inputs that fix its random numbers (#946): the seed, the point parameters
    /// and the decision grid. [`super::decompose_contrast`] and
    /// [`super::summarize_contrast`] read it to refuse two arms that do not share them.
    pub manifest: AdaptiveRunManifest,
    /// The shared non-fit diagnostics bundle (#1280 / #1304): parse warnings, data-reader
    /// warnings, the model/data checks, experimental-feature notices, and this run's
    /// ODE-solver diagnostics — the same list [`crate::SimulationOutput::warnings`] carries,
    /// built once by `postfit::non_fit_diagnostics`, which documents what it leaves out.
    ///
    /// Adaptive dosing is the path where a silent solver diagnostic matters most: the
    /// controller reads the simulated state to choose the next dose, so a segment that
    /// freeze-padded its tail does not merely mis-plot — it feeds the wrong signal into the
    /// next decision, and the realized ledger inherits it.
    ///
    /// Ahead of the bundle comes this run's steady-state (`SS=1`) equilibration
    /// non-convergence note, when a nonlinear pulse train hit its cycle cap short of steady
    /// state — the note [`crate::SimulationOutput::warnings`] carries on the same input
    /// (#867, #1652). Empty for a clean run on a well-formed model.
    pub warnings: Vec<String>,
}

/// The inputs of an adaptive run that fix its random numbers (#946): see
/// [`AdaptiveSimulationResult::manifest`]. With the same seed, parameters and grid, two runs
/// of one model and population draw the same η, κ, assay ε, mixture classes and parameter
/// draws, whatever their controllers do: η is drawn once per `(draw, sim, subject)` before
/// the controller runs, and κ and ε are keyed by the grid index, never by how many doses or
/// decisions came before.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AdaptiveRunManifest {
    /// [`AdaptiveSimulateOptions::seed`]. `None` drew from entropy.
    pub seed: Option<u64>,
    /// The parameters the run was given ([`AdaptiveInputs`]'s `params`); under parameter
    /// uncertainty the point estimate the draws centre on.
    pub point_parameters: ModelParameters,
    /// The decision grid the controller was consulted on, which keys the κ occasions and
    /// the assay draws.
    pub decision_times: Vec<f64>,
}

/// One parameter draw of an adaptive run with parameter uncertainty (#946): see
/// [`AdaptiveSimulationResult::parameters`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DrawnParameters {
    /// The draw, 1-based: the `draw` tag of the rows simulated under it.
    pub draw: usize,
    /// θ, Ω, σ, Ω_IOV (and a `[mixture]` model's class overrides) of this draw, with
    /// the fit's FIX and held-at-bound coordinates at their point estimates.
    pub parameters: ModelParameters,
}

/// Simulate state-reactive ("adaptive" / feedback) dosing over a population
/// (epic #391, **beta**).
///
/// For each subject and each of `n_sim` replicates: draw η ~ N(0, Ω), then run
/// one integration driven by a **fresh** controller minted from
/// `make_controller`. The controller is consulted at each `opts.decision_times`
/// point — it reads the declared `opts.monitors` (and the live state /
/// covariates / dose history via [`ControllerCtx`]) and returns the
/// [`DoseAction`]s to apply. The engine owns the timeline, applies
/// bioavailability / lag downstream exactly as for a static dose, and records
/// every realized dose ([`AdaptiveSimulationResult::ledger`]) and every decision
/// ([`AdaptiveSimulationResult::decisions`], including holds).
///
/// ## Controller factory — one per (subject, replicate)
///
/// `make_controller` is a **factory**, not a single shared closure: a fresh
/// controller is built for each run. Real controllers carry per-subject state
/// (debounce / `confirm` counters, windowed AUC, the current titration rung); a
/// single shared `FnMut` would leak that state across subjects and replicates —
/// a silent wrong answer that stateless test controllers never expose. A fresh
/// controller per run makes the isolation structural. A stateless rule is just a
/// factory whose closure ignores its environment, e.g.
/// `|| |ctx: &ControllerCtx| { … }`.
///
/// ## Requirements — typed errors, never a silent wrong answer
///
/// - **Non-empty decision schedule.** An empty `opts.decision_times` never
///   consults the controller (a silent dose-free run) and is rejected.
/// - **ODE model.** The reactive driver runs on the ODE engine; a model with no
///   `[odes]` block is rejected.
/// - **Model covariates in the data.** The same model-vs-data checks as
///   [`simulate`](crate::simulate) and [`simulate_adaptive_from_spec`]: a
///   covariate the model reads but the data does not carry is an error, never a
///   silent `0.0` (#1571).
/// - **Pre-scheduled base regimen (#702).** A subject MAY carry pre-scheduled doses
///   (a loading / maintenance regimen), which are integrated and augmented by the
///   controller. Supported on constant-covariate, time-varying-covariate (#930), and
///   IOV (#931) models. A base regimen also composes with system resets (EVID=3/4) on all
///   three (#932): the reset zeros the state and turns off a base infusion opened before it,
///   and an EVID=4 reset+dose row's dose lands after its own reset. A steady-state / lagged /
///   built-in-input-rate base dose is supported on the constant-covariate path (#719); under a time-varying
///   covariate or IOV those (and a modeled-`RATE` dose) are a typed error — a #930/#931
///   follow-up. A dose-free subject is the fully controller-driven special case.
/// - **`Ipred` or `Dv` monitors.** A `Dv` monitor adds its endpoint's residual error
///   to the reading, drawn on a dedicated assay substream (#391 S1.5); a `Dv` monitor on
///   a compartment with no `[error_model]` entry is rejected before any subject runs.
/// - **Verification (default on).** Each run's realized ledger is replayed
///   through the static engine and checked against the reactive trajectory; a
///   divergence beyond solver tolerance is an `Err`.
///
/// Every row is tagged `draw = 1`: this entry draws only between-subject η, κ and the
/// assay at the given parameters. To propagate a fit's parameter uncertainty as well,
/// use [`simulate_adaptive_with_inputs`] with [`AdaptiveInputs::with_uncertainty`]
/// (#946).
///
/// Equivalent to [`simulate_adaptive_with_inputs`] with `AdaptiveInputs::new(params)`.
pub fn simulate_adaptive<F, C>(
    model: &CompiledModel, population: &Population, params: &ModelParameters, n_sim: usize,
    make_controller: F, opts: &AdaptiveSimulateOptions,
) -> Result<AdaptiveSimulationResult, EngineError>
where
    F: Fn() -> C,
    C: FnMut(&ControllerCtx) -> Vec<DoseAction>,
{
    simulate_adaptive_with_inputs(
        model,
        population,
        &AdaptiveInputs::new(params),
        n_sim,
        make_controller,
        opts,
    )
}

/// [`simulate_adaptive`], taking its parameter point and any per-subject η as
/// [`AdaptiveInputs`] (#1594).
///
/// With [`AdaptiveInputs::with_etas`], each subject the [`SuppliedEtas`] carry is
/// simulated at its own η in every replicate, instead of a draw from Ω; κ and a `Dv`
/// monitor's assay are drawn as before. Each subject's η is drawn on a stream keyed by
/// its ID (#947), so every other subject's drawn η is the one the same seed gives
/// without supplied η.
///
/// # Errors
///
/// As [`simulate_adaptive`], plus `E_SUPPLIED_ETAS` when the model has a `[mixture]`
/// (the run draws each subject's class from the mixing probabilities, which can differ
/// from the class each η̂ was estimated under), the supplied η are not named as the model's, or a
/// simulated subject has none under [`UnmatchedSubjects::Refuse`] (the default).
pub fn simulate_adaptive_with_inputs<F, C>(
    model: &CompiledModel, population: &Population, inputs: &AdaptiveInputs<'_>, n_sim: usize,
    make_controller: F, opts: &AdaptiveSimulateOptions,
) -> Result<AdaptiveSimulationResult, EngineError>
where
    F: Fn() -> C,
    C: FnMut(&ControllerCtx) -> Vec<DoseAction>,
{
    let params = inputs.params;
    let ode = model.ode_spec.as_ref().ok_or_else(|| {
        crate::entry_refusals::adaptive_unsupported(
            None,
            "simulate_adaptive requires an ODE model (the reactive driver runs on the ODE \
             engine); this model has no [odes] block",
        )
    })?;

    // First the data checks every simulate entry point runs: a model covariate
    // absent from the data would otherwise read as 0.0 (#1571). Then the
    // `Selected` reject: the adaptive assay keys residual variance by the monitored
    // compartment number (`residual_variance_at(cmt, …)`), but a `Selected` error
    // model's endpoints are keyed by the covariate selector's 0-based branch index,
    // not CMT — `map.get(&cmt)` would miss and `variance_at` returns NaN, corrupting
    // the assay draw. Reject the combination rather than emit NaN observations (#658).
    check_adaptive_model_data(model, population)?;
    // θ against the model's layout (#1614): this path does not run
    // `check_simulate_preconditions`, so the shared gate is called here directly.
    super::simulate::check_theta_length(model, &params.theta)?;
    // Ω / σ / Ω_IOV likewise (#1764): σ is read by a `Dv` monitor's assay.
    super::check_param_shape(model, &super::ParamBlock::all_of(params))?;

    // An empty schedule means the controller is never consulted: the result is a
    // dose-free simulation that the verifier (replaying an empty ledger) passes
    // trivially. That is almost always a forgotten `decision_times` (the field
    // defaults to empty), so reject it rather than return a silent no-op — the
    // same "never a silent wrong answer" contract as the other preconditions.
    if opts.decision_times.is_empty() {
        return Err(crate::entry_refusals::adaptive_options(
            "simulate_adaptive requires a non-empty decision schedule \
             (`AdaptiveSimulateOptions::decision_times`); with no decision times the controller \
             is never consulted and no dose is ever issued",
        ));
    }

    // Programmatic path: cmt-based monitors (no compiled `observe` expression) and
    // a `Vec<DoseAction>` controller with no rule provenance. Adapt both into the
    // engine's paired-monitor / `ControllerDecision` contract; the all-`None`
    // `observe`/`rule` keeps the reactive driver byte-for-byte identical to the
    // pre-S2 behaviour.
    let monitors: Vec<crate::sim::adaptive::AdaptiveMonitor> = opts
        .monitors
        .iter()
        .map(|spec| crate::sim::adaptive::AdaptiveMonitor { spec, observe: None, obs_scale: None })
        .collect();
    // The caller's controllers take no subject: the factory ignores the index. A closure
    // has no rules to replay, so C1 does not audit it (#947).
    let make = move |_subject: usize, _drawn: &DrawnValues<'_>| {
        let mut c = make_controller();
        Ok((
            move |ctx: &ControllerCtx| crate::sim::adaptive::ControllerDecision {
                actions: c(ctx),
                rule: None,
            },
            false,
            None,
        ))
    };
    run_adaptive_population(
        model,
        ode,
        population,
        inputs,
        n_sim,
        &opts.decision_times,
        &monitors,
        |_supplied: &[Option<Vec<f64>>]| Ok(make),
        // Programmatic path: no declarative block, so no target band — the
        // window-dependent metric (`pct_readings_in_window`) is left unreported.
        None,
        // ...and no `auc_target`, so the window AUC is skipped and
        // `auc_target_attainment` is left unreported.
        None,
        opts,
        AdaptiveEntry::Programmatic,
        // A caller's controller has no dose expressions.
        &[],
        opts.decision_covariates.unwrap_or_default(),
    )
}

/// The entry point a run came through. Each words and codes the refusals of its own
/// inputs: `opts` and the caller's controller on [`simulate_adaptive`], the
/// `[adaptive_dosing]` spec — which the controller is compiled from — on
/// [`simulate_adaptive_from_spec`] (#1983).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdaptiveEntry {
    Programmatic,
    /// `route_cmt` is the compartment the spec's `route` doses into.
    Spec {
        route_cmt: usize,
    },
}

impl AdaptiveEntry {
    /// A `Dv` monitor on a compartment no `[error_model]` covers: an option on one entry,
    /// `assay_cmt` on the other.
    fn dv_without_error_model(self, m: &crate::sim::adaptive::MonitorSpec) -> EngineError {
        match self {
            AdaptiveEntry::Programmatic => crate::entry_refusals::adaptive_options(format!(
                "monitor '{}' requests DV observation on compartment {} but no [error_model] \
                 defines residual error there",
                m.name, m.cmt
            )),
            // Under `with_assay_error` the one monitor reads `assay_cmt`.
            AdaptiveEntry::Spec { .. } => spec_refusal(format!(
                "[adaptive_dosing]: `with_assay_error = true` draws the assay from the \
                 [error_model] of assay_cmt = {}, but no [error_model] defines residual error \
                 there",
                m.cmt
            )),
        }
    }

    /// A refusal of the reactive driver, as its kind's code — except a refused action on
    /// the spec path, where the controller is compiled from the spec's `route`, so the
    /// input at fault is the spec (`E_ADAPTIVE_SPEC`), not a caller's controller.
    fn driver_refusal(self, kind: crate::ode::AdaptiveRefusalKind, message: String) -> EngineError {
        match (self, kind) {
            (AdaptiveEntry::Spec { .. }, crate::ode::AdaptiveRefusalKind::ControllerAction) => {
                spec_refusal(message)
            }
            _ => crate::entry_refusals::adaptive_driver_refusal(kind, message),
        }
    }

    /// The spec's `route` compartment, refused before any subject runs where the model
    /// alone decides it (#1983 review, finding 1): out of range, or fed by a built-in
    /// input-rate function — the driver's own checks on a controller's dose. A dose lag on
    /// it depends on the drawn parameters, so the driver keeps that one, coded by
    /// [`driver_refusal`](Self::driver_refusal) as the spec's too. `None` off the spec path.
    fn route_refusal(self, ode: &crate::ode::OdeSpec) -> Option<EngineError> {
        let AdaptiveEntry::Spec { route_cmt } = self else {
            return None;
        };
        if route_cmt == 0 || route_cmt > ode.n_states {
            return Some(spec_refusal(format!(
                "[adaptive_dosing]: route cmt = {route_cmt} is out of range (model has {} \
                 compartment(s))",
                ode.n_states
            )));
        }
        if crate::ode::input_rate_consumes_cmt(ode, route_cmt) {
            return Some(spec_refusal(format!(
                "[adaptive_dosing]: route cmt = {route_cmt} is fed by a built-in input-rate \
                 (absorption) function; the controller cannot dose into an input-rate \
                 compartment"
            )));
        }
        None
    }
}

/// Every subject's dose plan (#944), in population order: the block's numbers, with
/// each dose expression evaluated from θ and the covariates in force at the first
/// decision, `at[0]` — the row `locf_decision_cov` resolves there, the same resolver the
/// driver hands `ctx.covariates` and the IOV block uses, so the expression reads what a
/// controller reads at decision 0. Before the subject's first record that is
/// `subject.covariates`, as in the driver. Every subject is checked here, before any is
/// simulated: the first whose plan breaks an invariant is refused
/// (`E_ADAPTIVE_DOSE_VALUE`). A block of numbers gives every subject the same plan.
///
/// An individual parameter that no draw reaches (no η, κ or `MIXNUM` upstream) is known for
/// every subject and is evaluated at η = 0, where it is exact. When an expression reads a
/// subject's own values (an individual parameter a draw reaches, a random effect), the
/// knowledge rule decides per subject. A subject whose η are supplied
/// reads its supplied η, with κ = 0: κ is drawn per occasion, so it is never known. A
/// drawn subject's values are the simulation's truth, so under `dose_knowledge = known`
/// the run is refused, naming the drawn subjects (`E_ADAPTIVE_DOSE_KNOWLEDGE`); under
/// `oracle` its plan is `None` here and is evaluated per replicate, after the draw
/// ([`oracle_dose_plan`]).
fn resolve_dose_plans(
    model: &CompiledModel, population: &Population, params: &ModelParameters,
    spec: &crate::sim::adaptive::AdaptiveDosingSpec,
    exprs: &crate::sim::adaptive_control::CompiledDoseExprs, supplied: &[Option<Vec<f64>>],
) -> Result<Vec<Option<crate::sim::adaptive::SubjectDosePlan>>, EngineError> {
    if let Some(plan) = spec.literal_dose_plan() {
        return Ok(vec![Some(plan); population.subjects.len()]);
    }
    let reads_values = exprs.reads_subject_values();
    let reads_pk = exprs.reads_indiv_params();
    if reads_values && spec.dose_knowledge == crate::sim::adaptive::DoseKnowledge::Known {
        let drawn: Vec<&str> = population
            .subjects
            .iter()
            .zip(supplied)
            .filter(|(_, e)| e.is_none())
            .map(|(s, _)| s.id.as_str())
            .collect();
        if !drawn.is_empty() {
            return Err(dose_knowledge_refusal(model, exprs, &drawn, population.subjects.len()));
        }
    }
    population
        .subjects
        .iter()
        .zip(supplied)
        .map(|(subject, eta)| {
            let n_full = model.n_eta + model.n_kappa;
            let values = match (reads_values, eta) {
                // Drawn, under `oracle` (a `known` run was refused above).
                (true, None) => return Ok(None),
                (true, Some(eta)) => {
                    let mut e = eta.clone();
                    e.resize(n_full, 0.0);
                    Some(e)
                }
                // Only individual parameters no draw reaches (`TVCLW = TVCL * (WT / 70)`):
                // exact at η = 0, so the same for every subject, supplied or drawn.
                (false, _) if reads_pk => Some(vec![0.0; n_full]),
                (false, _) => None,
            };
            subject_dose_plan(model, subject, &params.theta, spec, exprs, values.as_deref(), None)
                .map(Some)
        })
        .collect()
}

/// One subject's dose plan, evaluated at the first decision `at[0]` on the subject's
/// engine clock (`decisions_on_engine_clock`, #3470), where the driver runs it: the
/// covariates `locf_decision_cov` resolves there and, when `eta` is given (`[η | κ]`), the
/// PK `pk_param_fn` gives under it at those covariates and at the `TIME` as written there
/// (`param_time_at`, #1969) — the same call that builds `decision_pk[0]`, so an oracle
/// subject under IOV reads exactly the PK its first dose acts under. A plan that breaks
/// an invariant is `E_ADAPTIVE_DOSE_VALUE`, naming the replicate when there is one.
fn subject_dose_plan(
    model: &CompiledModel, subject: &Subject, theta: &[f64],
    spec: &crate::sim::adaptive::AdaptiveDosingSpec,
    exprs: &crate::sim::adaptive_control::CompiledDoseExprs, eta: Option<&[f64]>,
    replicate: Option<crate::sim::adaptive::ReplicateTag>,
) -> Result<crate::sim::adaptive::SubjectDosePlan, EngineError> {
    let at0 = decisions_on_engine_clock(subject, &spec.at[..1])[0];
    let records = crate::ode::predictions::AdaptiveRecordIndex::new(subject, subject.doses.len());
    let covs =
        crate::ode::predictions::locf_decision_cov(&records, at0, subject, &subject.covariates);
    let pk = eta.map(|e| (model.pk_param_fn)(theta, e, covs, subject.param_time_at(at0)));
    let values = eta
        .zip(pk.as_ref())
        .map(|(eta, pk)| crate::sim::adaptive_control::SubjectValues { eta, pk });
    let r = exprs.resolve(spec, model, theta, covs, values.as_ref());
    match r.violation {
        None => Ok(r.plan),
        Some(v) => Err(crate::entry_refusals::adaptive_dose_value(v.subject_message(
            spec,
            &r.plan,
            &subject.id,
            replicate,
            &r.reads,
        ))
        .in_context("simulate_adaptive_from_spec")),
    }
}

/// An oracle subject's dose plan in one replicate (`dose_knowledge = oracle`, #944):
/// the expressions read the subject's drawn values — `[η | κ₀]`, the first decision's
/// occasion under IOV — under the replicate's θ (its mixture class's, on a `[mixture]`
/// model, whose class `MIXNUM` reads).
fn oracle_dose_plan(
    model: &CompiledModel, subject: &Subject, spec: &crate::sim::adaptive::AdaptiveDosingSpec,
    exprs: &crate::sim::adaptive_control::CompiledDoseExprs, drawn: &DrawnValues<'_>,
) -> Result<crate::sim::adaptive::SubjectDosePlan, EngineError> {
    subject_dose_plan(
        model,
        subject,
        drawn.theta,
        spec,
        exprs,
        Some(drawn.eta),
        Some(drawn.replicate),
    )
}

/// `E_ADAPTIVE_DOSE_KNOWLEDGE` (#944): a dose expression reads a subject value and
/// these subjects' η are drawn, under `dose_knowledge = known`. Names every key and value
/// read, so a block is not refused one read at a time, and the drawn subjects only — a
/// supplied subject may read them.
fn dose_knowledge_refusal(
    model: &CompiledModel, exprs: &crate::sim::adaptive_control::CompiledDoseExprs, drawn: &[&str],
    n_subjects: usize,
) -> EngineError {
    let reads = exprs.subject_value_reads();
    let kind = |name: &str| {
        if model.eta_names.iter().any(|n| n == name) {
            "a random effect"
        } else {
            "an individual parameter"
        }
    };
    let what = reads
        .iter()
        .map(|(key, name)| format!("{key} reads {name}, {}", kind(name)))
        .collect::<Vec<_>>()
        .join(", and ");
    let first = reads[0].1;
    let (truth, it, value, column, those) = if reads.len() == 1 {
        (format!("{first} is"), "it", "the known value", "a data column", "that")
    } else {
        ("these are".to_string(), "them", "the known values", "data columns", "those")
    };
    crate::entry_refusals::adaptive_dose_knowledge(format!(
        "[adaptive_dosing] {what}, but the random effects of {} of {n_subjects} subject(s) \
         are drawn by the simulation ({}), so {truth} the simulated truth, which no \
         prescriber knows at dosing time. To dose from {it}: carry {value} as {column} \
         (e.g. {first}_KNOWN) and read {those}; supply each subject's random effects (e.g. \
         a previous fit's estimates, as `etas` in R, or through `AdaptiveInputs::with_etas` \
         and `simulate_adaptive_from_spec_with_inputs` in Rust); or set dose_knowledge = \
         oracle for a perfect-information comparison arm, which is flagged in the results.",
        drawn.len(),
        super::adaptive_inputs::list_ids(drawn),
    ))
    .in_context("simulate_adaptive_from_spec")
}

/// `W_ADAPTIVE_DOSE_ORACLE` (#944): `n_oracle` of the run's subjects were dosed from
/// their drawn values. `None` when none was.
fn dose_oracle_warning(
    exprs: &crate::sim::adaptive_control::CompiledDoseExprs, n_oracle: usize, n_subjects: usize,
) -> Option<String> {
    if n_oracle == 0 {
        return None;
    }
    let reads = exprs
        .subject_value_reads()
        .iter()
        .map(|(key, name)| format!("{key} reads {name}"))
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "W_ADAPTIVE_DOSE_ORACLE: {n_oracle} of {n_subjects} subject(s) were dosed from their \
         simulated individual values (dose_knowledge = oracle; {reads}). This is a \
         perfect-information arm: no prescriber has these values. Each such subject's \
         metrics have dose_oracle = true."
    ))
}

/// One dose plan whose lowest reachable dose the smallest increase step cannot raise
/// (#2810): the subject's index in the population, and the replicate for an oracle
/// subject, whose plan is evaluated per replicate (with its parameter draw under
/// uncertainty, #946).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct AbsorbedPlan {
    pub(super) subject: usize,
    pub(super) replicate: Option<crate::sim::adaptive::ReplicateTag>,
    pub(super) found: crate::sim::adaptive::AbsorbedIncrease,
}

/// Subjects named per group in `W_ADAPTIVE_STEP_ABSORBED` before the rest are counted.
const ABSORBED_STEP_SHOWN: usize = 10;

/// `W_ADAPTIVE_STEP_ABSORBED` (#2810): with `round_to`, the smallest `increase N%`
/// rounds back to the same dose at a dose some subjects can be at, so that rule fires
/// there and the dose does not move. `None` when no plan in `plans` has such a dose. One
/// line for the run: the subjects are counted, then named (the first
/// [`ABSORBED_STEP_SHOWN`] of each group) with the dose, split by whether the start dose
/// itself is absorbed.
///
/// An oracle subject's plan differs per replicate, so it is named per group with the
/// number of replicates in that group, the first of them, and that replicate's dose. It
/// is in both groups when its replicates differ in case (#2890 review r1 row 6).
/// `n_replicates` is the run's replicate count, `n_draws × n_sim × n_reps` (#946), where
/// the first replicate is named by its draw (under uncertainty), sim and rep (with
/// replicates).
pub(super) fn absorbed_step_warning(
    spec: &crate::sim::adaptive::AdaptiveDosingSpec, population: &Population, n_replicates: usize,
    mut plans: Vec<AbsorbedPlan>,
) -> Option<String> {
    use crate::sim::adaptive::{AbsorbedIncrease, DoseGrid};
    let (s, p) = (spec.round_to?, spec.smallest_increase_percent()?);
    plans.sort_by_key(|a| (a.subject, a.replicate));
    let mut ids: Vec<usize> = plans.iter().map(|a| a.subject).collect();
    ids.dedup();
    if ids.is_empty() {
        return None;
    }
    let group = |from_start: bool| {
        // One entry per subject in this group: its first plan here, and how many.
        let mut subjects: Vec<(AbsorbedPlan, usize)> = Vec::new();
        for a in
            plans.iter().filter(|a| matches!(a.found, AbsorbedIncrease::FromStart(_)) == from_start)
        {
            match subjects.last_mut() {
                Some((first, n)) if first.subject == a.subject => *n += 1,
                _ => subjects.push((*a, 1)),
            }
        }
        let named: Vec<String> = subjects
            .iter()
            .map(|(a, n)| {
                let id = &population.subjects[a.subject].id;
                let dose = a.found.dose();
                match a.replicate {
                    None => format!("'{id}' at {dose}"),
                    Some(k) => {
                        let first = match (k.draw, k.rep) {
                            (None, None) => k.sim.to_string(),
                            _ => k.sim_label(),
                        };
                        format!(
                            "'{id}' in {n} of {n_replicates} replicate(s), first in {first} at \
                             {dose}"
                        )
                    }
                }
            })
            .collect();
        let shown = named.iter().take(ABSORBED_STEP_SHOWN).cloned().collect::<Vec<_>>().join(", ");
        match named.len() {
            0 => None,
            n if n > ABSORBED_STEP_SHOWN => {
                Some(format!("{shown} and {} more", n - ABSORBED_STEP_SHOWN))
            }
            _ => Some(shown),
        }
    };
    let from_start =
        group(true).map(|l| format!(" From the start dose on: {l}.")).unwrap_or_default();
    let stepped_down = group(false)
        .map(|l| format!(" Once the decrease rules have brought the dose down: {l}."))
        .unwrap_or_default();
    // The third remedy holds only where a subject's upper bound leaves room for it, and
    // needs the start dose raised with the low bound (#2890 review r1 row 3).
    let (lowest, or_higher_doses) = match DoseGrid::lowest_raised_by(s, p) {
        Some(d) => (
            format!(" The lowest dose this step can raise is {d}."),
            format!(
                ", or, where a subject's upper bound allows, a start dose and a dose_bounds \
                 low of at least {d}"
            ),
        ),
        None => (String::new(), String::new()),
    };
    Some(format!(
        "W_ADAPTIVE_STEP_ABSORBED: with round_to = {s}, `increase {p}%` (the smallest \
         increase step) cannot raise a dose that {} of {} subject(s) can be at: the step \
         rounds back to the same dose, so each time that rule fires there the dose stays \
         where it is.{from_start}{stepped_down}{lowest} To let these doses rise, use a \
         smaller round_to or a larger increase step{or_higher_doses}.",
        ids.len(),
        population.subjects.len(),
    ))
}

/// A subject's drawn values in one replicate, handed to the controller factory so an
/// oracle dose plan can read them (#944): the replicate (with its parameter draw under
/// uncertainty, #946), its θ, and `[η | κ₀]`.
pub(crate) struct DrawnValues<'a> {
    replicate: crate::sim::adaptive::ReplicateTag,
    theta: &'a [f64],
    eta: &'a [f64],
}

/// The remedy `W_FREM_DRAWN_ETA` gives on an adaptive run. When a dose expression reads a
/// data covariate (#944), it first names the keys and covariates: the dose is computed
/// from the data, while a drawn subject's PK follows its drawn covariate η (#2245).
fn frem_drawn_remedy(dose_covariates: &[(&str, &str)]) -> String {
    let doses = if dose_covariates.is_empty() {
        String::new()
    } else {
        let reads = dose_covariates
            .iter()
            .map(|(key, cov)| format!("{key} reads {cov}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "The [adaptive_dosing] dose expressions compute each subject's doses from the \
             covariate values in the data ({reads}), which these subjects' PK does not follow. "
        )
    };
    format!(
        "{doses}A controller reading `ControllerCtx::covariates` doses these subjects on \
         covariate values their PK does not follow. Supply the FREM fit's EBEs as \
         `SuppliedEtas` (`AdaptiveInputs::with_etas`), which are conditioned on each \
         subject's covariate rows."
    )
}

/// `E_ADAPTIVE_SPEC` (block `adaptive_dosing`) in `simulate_adaptive_from_spec`'s context.
fn spec_refusal(message: String) -> EngineError {
    EngineError::from_diagnostic(crate::entry_refusals::adaptive_spec(message))
        .in_context("simulate_adaptive_from_spec")
}

/// Check a starting dosing interval against the review grid before any subject runs
/// (#945). Until a controller changes it, a constant interval schedules every consulted
/// decision from the first grid point on — a hold consumes its slot exactly as a dose
/// does — so the due times are a function of the inputs alone, and an interval that
/// sends one between two grid points is refused here, not on the first subject. The
/// driver re-checks after every `SetInterval`, which this cannot foresee.
fn check_start_interval(decision_times: &[f64], interval: f64) -> Result<(), String> {
    if !(interval.is_finite() && interval > 0.0) {
        return Err(format!("start_interval must be positive and finite; got {interval}"));
    }
    crate::ode::adaptive_walk_due_times(decision_times, decision_times[0], interval)
        .map_err(|msg| format!("start_interval {interval} {msg}"))
}

/// The subject's decision times on the engine clock (#3470): a decision at or after an
/// EVID=3/4 reset's written `TIME` moves by that reset's shift `engine − written`, as the
/// reader moved the reset and every row after it. A decision at the reset's own `TIME`
/// then runs at the reset's engine time, where the driver applies the reset before the
/// decision hook, as an EVID=4 row's own dose; a later one runs with the records written
/// at its `TIME`, so it reads their covariates, not the row before.
///
/// `read_nonmem_csv` runs a reset tied with the latest earlier record `RESET_TIE_GAP`
/// (1e-10 h) after it, and every later row with it, so the shift adds up over ties. A
/// reset after every record stays at its written time (#1609) and adds nothing, so a
/// subject with no tie maps nothing. The shift is the reset row's, not each later row's
/// own `time + offset`: the two differ by rounding, below `EVENT_MATCH_TOL` up to `TIME`
/// about 4000 h, which is the tolerance the driver matches a decision to a record with.
///
/// Only an **in-order** reset counts: its written `TIME` is not before any earlier
/// record. A reset whose `TIME` goes back (a restarting period) ends the mapping for the
/// subject: a written decision time is ambiguous there, since that `TIME` exists in both
/// periods, so the user writes every decision from the restart on on the engine clock.
///
/// Reads the written times the reader kept (`reset_period_times` and the raw-time
/// vectors). An in-memory subject has none, so its two clocks agree and nothing maps.
/// The caller reports a mapped decision at the time written in `decision_times`.
fn decisions_on_engine_clock<'a>(
    s: &Subject, decision_times: &'a [f64],
) -> std::borrow::Cow<'a, [f64]> {
    use crate::ode::predictions::EVENT_MATCH_TOL;
    let after = |t: f64, reset: f64| t >= reset - EVENT_MATCH_TOL;
    // `(written TIME, shift)` of each in-order reset, and the engine time of the first
    // restart, from which decisions are on the engine clock.
    let mut shifts: Vec<(f64, f64)> = Vec::new();
    let mut restart = f64::INFINITY;
    for &engine in &s.reset_times {
        let written = s.param_time_at(engine);
        let earlier_records = (0..s.obs_times.len())
            .filter(|&j| s.obs_times[j] < engine)
            .map(|j| s.readout_time(j))
            .chain(
                (0..s.pk_only_times.len())
                    .filter(|&m| s.pk_only_times[m] < engine)
                    .map(|m| s.param_time_pk_only(m)),
            )
            .chain(
                s.doses
                    .iter()
                    .filter(|d| d.implied().is_none() && d.time < engine)
                    .map(|d| s.param_time_at(d.time)),
            )
            .chain(s.reset_times.iter().filter(|&&t| t < engine).map(|&t| s.param_time_at(t)));
        // A restart ends the mapping for this subject, not just for this reset: from here
        // on decisions are written on the engine clock, so no later reset's written `TIME`
        // is on the decision clock, in order or not (#2595 review r1, row 1). `reset_times`
        // is ascending, so every later reset is skipped.
        if earlier_records.into_iter().any(|w| written < w) {
            restart = engine;
            break;
        }
        shifts.push((written, engine - written));
    }
    if shifts.iter().all(|&(_, shift)| shift == 0.0) {
        return std::borrow::Cow::Borrowed(decision_times);
    }
    let shift_at = |d: f64| {
        if after(d, restart) {
            return 0.0;
        }
        shifts.iter().rev().find(|&&(written, _)| after(d, written)).map_or(0.0, |&(_, s)| s)
    };
    std::borrow::Cow::Owned(decision_times.iter().map(|&d| d + shift_at(d)).collect())
}

/// Report a dose or decision the driver ran at a mapped decision time at the time written
/// in `decision_times` (#3470), so the ledger reads on the user's clock.
fn written_decision_time(t: f64, mapped: &[f64], decision_times: &[f64]) -> f64 {
    mapped.iter().position(|&m| m == t).map_or(t, |g| decision_times[g])
}

/// Shared per-(subject, replicate) orchestration behind [`simulate_adaptive`] and
/// [`simulate_adaptive_from_spec`]: draw η ~ N(0, Ω) (or take the subject's supplied
/// η, #1594), mint a **fresh** controller,
/// run the reactive ODE driver, (optionally) verify the frozen-schedule replay,
/// and stamp the replicate tags onto the trajectory / ledger / decision rows.
///
/// The decision schedule and monitors are passed explicitly: the programmatic
/// entry takes them from `opts`, the declarative entry derives them from the
/// `[adaptive_dosing]` spec. Each [`AdaptiveMonitor`](crate::sim::adaptive) carries
/// its own optional compiled `observe` expression (the declarative signal) or
/// `None` (the programmatic cmt readout, byte-for-byte unchanged), and the
/// controller returns a `ControllerDecision` so the ledger can record which rule
/// fired.
///
/// Both entries resolve `ode` and validate the schedule before calling, so this
/// helper assumes them well-formed and focuses on the run loop.
///
/// `prepare` runs once, after the supplied η are resolved and before any subject is
/// simulated, and returns the controller factory, which takes the subject's index in
/// `population` and its drawn values in the replicate. The spec entry evaluates each
/// subject's dose plan there (#944), so a subject whose dose values break an invariant
/// is refused before any subject runs; only an oracle subject's plan waits for its draw.
/// The factory returns the controller, whether its doses read drawn values (the
/// metrics' `dose_oracle`), and, for a declarative controller, the decision audit that
/// replays its rules under `opts.verify` (C1, #947); `None` for a closure controller.
#[allow(clippy::too_many_arguments)]
fn run_adaptive_population<'s, P, F, C>(
    model: &CompiledModel, ode: &crate::ode::OdeSpec, population: &Population,
    inputs: &AdaptiveInputs<'_>, n_sim: usize, decision_times: &[f64],
    monitors: &[crate::sim::adaptive::AdaptiveMonitor], prepare: P,
    target_window: Option<(f64, f64)>, auc_target: Option<(f64, f64)>,
    opts: &AdaptiveSimulateOptions, entry: AdaptiveEntry, dose_covariates: &[(&str, &str)],
    decision_covariates: crate::sim::adaptive::DecisionCovariates,
) -> Result<AdaptiveSimulationResult, EngineError>
where
    P: FnOnce(&[Option<Vec<f64>>]) -> Result<F, EngineError>,
    F: Fn(usize, &DrawnValues<'_>) -> Result<(C, bool, Option<DecisionAudit<'s>>), EngineError>,
    C: FnMut(&ControllerCtx) -> crate::sim::adaptive::ControllerDecision,
{
    // Start the process-global SS-equilibration non-convergence sink clean (#867, #1652). This
    // must stay the FIRST statement: the base-snapshot precompute below runs its own SS
    // equilibrations, and a clear placed after it would drop the note they wrote. The frozen-
    // replay verifier writes into the same window — same run, deduped.
    let _ss_run = crate::dosing::run_scope();
    crate::dosing::clear_ss_nonconvergence_warnings();
    let params = inputs.params;

    // Reject model/data the reactive driver cannot faithfully simulate (SDE) with a
    // typed error — never a silent wrong answer (#391). IOV, time-varying covariates,
    // and system resets are now supported (#700/#701/#716). Both public entry points
    // funnel through here.
    reject_unsupported_adaptive(model, population)?;

    // #721: the reactive path skipped the shared dose-precondition guards that
    // `simulate()` / `predict()` / `fit()` all run before integrating — modeled `RATE`
    // (#324), analytic-absorption closed-form model/data compatibility, and built-in
    // absorption input-rate pathway fractions / SS / infusion / domain (#588). Without
    // them a feedback-dosed model with, e.g., malformed absorption fractions, an
    // out-of-domain absorption parameter, or (once base regimens are supported, #702) a
    // modeled `RATE` would silently mis-deliver the dose — the exact class #588 closed
    // for the static paths. Surface them as a typed error (the `check_*` form `fit()`
    // uses, and the form `reject_unsupported_adaptive` just above already uses): this
    // `Result`-returning chokepoint — and its ferx-r FFI surface — then fails with one
    // uniform, recoverable error contract instead of aborting the process. (Since #898
    // every `Result`-returning predict / simulate entry point does the same.) This list is
    // shorter than `simulate`'s `check_simulate_preconditions` — no flip-flop and no
    // time-varying-covariate-on-a-hazard check — and is not kept in step with it.
    // (`check_absorption_closed_form_support` is a no-op here — it returns `None` unless
    // the model is an analytic absorption closed form, which this ODE-only path rejects
    // up front — but is wired for parity and #702 base-regimen support.)
    first_error(&check_modeled_dose_rates(model, population))?;
    // Live for this ODE-only path since #899: `check_dose_compartments` runs the range rule
    // (reject a dose `CMT` past the declared state count) and the `CMT=0`-infusion rule for ODE
    // models, so an adaptive-dosing dataset with an out-of-range or `CMT=0`-infusion seed dose now
    // returns a recoverable `Err` here instead of the engine silently dropping it. (It was a no-op
    // for ODE models before #899 — do not "simplify" this call away as dead code.)
    // It also runs `check_cmt_toggles` (#2732), on the base data alone: a compartment on/off
    // record is honoured by the driver (#2753), and an observation row of a compartment the
    // data leave off is still refused, though a controller dose would turn it on.
    first_error(&check_dose_compartments(model, population))?;
    first_error(&check_absorption_closed_form_support_diags(model, population))?;
    first_error(&check_absorption_dosing(model, population))?;

    // Each subject's supplied η (#1594), in population order; `None` draws it. Refused
    // here, before any subject runs, when the η are not named as the model's or a
    // subject has none under `UnmatchedSubjects::Refuse`.
    let supplied_etas = inputs.resolve(model, population)?;
    // Each subject's controller factory; on the spec entry, every subject's dose plan,
    // evaluated and checked here (#944).
    let make_controller = prepare(&supplied_etas)?;

    // The occasion bookkeeping assumes a strictly-increasing decision schedule:
    // `occasion_of` (per-decision-window κ selection) scans ascending and stops at the
    // first later time, and `decision_index_of` keys windows by exact time bits. An
    // unsorted schedule would mis-map a record to the wrong occasion's κ, and a
    // duplicated time would split the window-open index from the materialiser's
    // occasion — both silently, since the frozen-replay verifier reuses the same
    // occasion arrays and cannot catch a shared-wrong-input (#701 review). The
    // declarative `[adaptive_dosing]` path already enforces this on its `at` list via
    // `validate_increasing_finite`; guard the programmatic `simulate_adaptive` path
    // here too, at the shared funnel, with the *same* validator (finite + strictly
    // ascending ⇒ no duplicates) so the two paths cannot drift.
    crate::sim::adaptive::validate_increasing_finite(decision_times, "`decision_times`")
        .map_err(crate::entry_refusals::adaptive_options)?;
    // Each subject's decision times on the engine clock (#3470). Data-only, so once per run,
    // not per replicate. The input is strictly increasing; adding a shift can round two
    // neighbouring times onto one, which the driver cannot order.
    let subject_decisions: Vec<std::borrow::Cow<'_, [f64]>> =
        population.subjects.iter().map(|s| decisions_on_engine_clock(s, decision_times)).collect();
    for (s, d) in population.subjects.iter().zip(&subject_decisions) {
        if let Some(g) = d.windows(2).position(|w| w[1] <= w[0]) {
            return Err(crate::entry_refusals::adaptive_options(format!(
                "subject '{}': decision times {} and {} land on one engine time, {}, once \
                 moved with the rows after a reset that ties with the record before it \
                 (#3470); keep one of them",
                s.id,
                decision_times[g],
                decision_times[g + 1],
                d[g + 1]
            )));
        }
    }

    let n_eta = model.n_eta;

    // Root seed of every substream of the run: η (#947), κ, the controller assay
    // (DV-mode monitors, S1.5), the mixture class and the parameter draws. Each is
    // salted apart, so enabling a `Dv` monitor never shifts the η draws. With no run
    // seed it is drawn from a fresh entropy source.
    let assay_root: u64 = match opts.seed {
        Some(s) => s,
        None => {
            let mut entropy: rand::rngs::StdRng = rand::make_rng();
            entropy.random::<u64>()
        }
    };

    // Parameter uncertainty (#946): the draws, on a stream of their own rooted at the
    // same root, so the η stream never sees them and draw 1 uses the normals the same
    // seed gives without uncertainty. Without uncertainty the one "draw" is `params`.
    let drawn_params = inputs.resolve_draws(model, assay_root)?;
    let uncertain = drawn_params.is_some();
    let draw_params: Vec<&ModelParameters> = match &drawn_params {
        Some(d) => d.iter().collect(),
        None => vec![params],
    };

    let mut trajectories: Vec<SimulationResult> = Vec::new();
    let mut ledger: Vec<DoseLedgerEntry> = Vec::new();
    let mut decisions: Vec<DecisionLogEntry> = Vec::new();
    let mut metrics: Vec<AdaptiveSubjectMetrics> = Vec::new();

    // The driver's refusals that are a function of the inputs alone (#1983): checked here,
    // before any subject is simulated, rather than on the first subject the driver reaches.
    //
    // #702/#930/#931/#932: a pre-scheduled base regimen (loading / maintenance dose) is
    // supported on the constant-covariate path (the controller augments it), on the time-
    // varying-covariate path (#930) and under inter-occasion variability (#931, each base
    // dose's F resolved from its own occasion-κ / covariate snapshot in the driver). It
    // composes with system resets (EVID=3/4) on every one of them: the reset zeros the state
    // and lowers `reset_floor`, which turns off a base infusion opened before it (base
    // infusions live in `shadow.doses`, gated by `active_infusions`), and the reset-aware
    // static verifiers (`ode_predictions_with_extra_breaks`, and `adaptive_frozen_replay_tv`
    // on the time-varying / IOV path) apply Reset < Dose as the reference engines do. An
    // EVID=4 row records both a reset and a dose, so its dose is a base dose landing at the
    // reset instant — zeroed, then applied. The time-varying / IOV half (the #932 follow-up)
    // is pinned by the degenerate oracle against `predict()` / `predict_iov` on a bolus, a
    // running infusion, an EVID=4 dose and a dose train across the reset
    // (`adaptive_base_regimen_with_reset_under_{tv_covariate,iov}_…`).
    if decision_times.len() > opts.max_decisions {
        return Err(crate::entry_refusals::adaptive_options(format!(
            "decision schedule has {} points, exceeding max_decisions = {} (runaway guard); \
             raise `max_decisions` in the simulate options if the schedule is intentional",
            decision_times.len(),
            opts.max_decisions
        )));
    }
    if let Some(d) = opts.start_interval {
        check_start_interval(decision_times, d).map_err(crate::entry_refusals::adaptive_options)?;
    }
    if opts.n_reps == 0 {
        return Err(crate::entry_refusals::adaptive_options(
            "n_reps must be >= 1 (the number of assay replicates per subject run); 1 is a run \
             without replicates"
                .to_string(),
        ));
    }
    for (k, am) in monitors.iter().enumerate() {
        let m = am.spec;
        // Signals are keyed by name: with two monitors of one name the controller reads only
        // the last (`ControllerCtx::signals` is a map), and the summary counts each run twice.
        if monitors[..k].iter().any(|o| o.spec.name == m.name) {
            return Err(crate::entry_refusals::adaptive_options(format!(
                "two monitors are named '{}'; give each monitor its own name",
                m.name
            )));
        }
        if m.cmt == 0 || m.cmt > ode.n_states {
            return Err(crate::entry_refusals::adaptive_options(format!(
                "monitor '{}' observes compartment {} but the model has {} state(s)",
                m.name, m.cmt, ode.n_states
            )));
        }
        // S1.5 edge (a): a `Dv` monitor reads σ off the `[error_model]` of its compartment;
        // with none there it is a typed error, never a guessed σ. The predicate is the one
        // `assay_resid_var` applies when the driver draws the assay.
        if m.mode == crate::sim::adaptive::ObserveMode::Dv
            && !model.has_residual_error_for_cmt(m.cmt, &params.sigma.values)
        {
            return Err(entry.dv_without_error_model(m));
        }
    }
    if let Some(e) = entry.route_refusal(ode) {
        return Err(e);
    }

    // Reused per-event PK buffer (#700): filled in place per (sim, subject) on the
    // time-varying path via `compute_event_pk_params_into`, so the hot loop keeps
    // its backing `Vec`s instead of allocating three fresh ones per replicate. The
    // values are recomputed every iteration (η is redrawn); only the allocation is
    // reused. Unused on the constant path (`event_pk` stays `None`).
    let mut event_pk_buf = crate::pk::EventPkParams::default();

    // ODE-solver diagnostics for this run (#1304). One scope around the whole (serial) loop:
    // the sink is thread-local and this loop does not fan out, so it sees every integration.
    // Held as a binding rather than through `with_solver_stats` because the loop body
    // propagates `?` out of this function — an early return then just drops the scope, which
    // is right: nothing is reported for a run that failed.
    //
    // This is what makes two of #1296's eight `abandoned_non_finite_timeline` recorders —
    // the reactive driver (`ode_predictions_adaptive_impl`) and its frozen replay
    // (`adaptive_frozen_replay_tv`) — reachable in production at all. Before it they recorded
    // into an inactive sink on every path a user could take.
    let stats_scope = super::solver_stats_scope(model);

    // Every decision is a record (#2895), so an `ADDL`-implied dose between a decision and
    // the next data record is governed by that decision. The driver, its replay and the #748
    // check read this one copy per subject; the per-event condition is the one that gives the
    // run its decision records below. It depends on the subject, the schedule and the rule
    // alone, so it is built once, not per replicate (#2948 review row 5).
    let governed_subjects: Vec<std::borrow::Cow<'_, Subject>> = population
        .subjects
        .iter()
        .zip(&subject_decisions)
        .map(|(subject, decision_times)| {
            if model.n_kappa > 0 || crate::pk::subject_needs_per_event_pk(model, subject) {
                let index =
                    crate::ode::predictions::AdaptiveRecordIndex::new(subject, subject.doses.len());
                let covs = crate::ode::predictions::decision_record_covs(
                    decision_covariates,
                    &index,
                    decision_times,
                    subject,
                );
                crate::ode::predictions::with_implied_doses_governed_by_decisions(
                    subject,
                    decision_times,
                    &covs,
                )
            } else {
                std::borrow::Cow::Borrowed(subject)
            }
        })
        .collect();

    // The draw loop is outermost (#946): each draw simulates new virtual patients, through
    // the draw in η's substream key. Draw 1 uses the standard normals of the run without
    // uncertainty, under its own Ω, so a draw at the point estimate reproduces that run.
    for (draw_idx, &draw_params) in draw_params.iter().enumerate() {
        let draw = draw_idx + 1;
        // η (and κ below) are drawn from the declared Ω, a zero η exactly 0 (#1605). The
        // verifier's κ re-draw resolves its factor through the same call. On a `[mixture]`
        // model each subject draws a class first and runs under its Ω, Σ and `MIXNUM`
        // (#2163), keyed off the same root as the assay and κ substreams. Rebuilt per draw:
        // each class's parameters are the draw's.
        let classes = super::simulate::SimClasses::new(model, draw_params, assay_root)?;
        for sim_idx in 0..n_sim {
            let sim = sim_idx + 1;
            for (subject_idx, ((as_read, supplied), governed)) in
                population.subjects.iter().zip(&supplied_etas).zip(&governed_subjects).enumerate()
            {
                let subject: &Subject = governed;
                // This subject's decision times on the engine clock (#3470); everything the
                // driver and its verifiers read below uses them.
                let written_decisions = decision_times;
                let decision_times: &[f64] = &subject_decisions[subject_idx];
                // Held for the whole subject: the driver (and its window AUC) and the verifiers all
                // read `MIXNUM`, and every use of `params` below is this class's.
                // The class is a between-subject draw: keyed by `(draw, sim)`, never by an
                // assay replicate.
                let class = classes.enter(subject, draw, sim);
                let params = class.params;
                let eta_factor = class.eta_factor;
                // Draw η ~ N(0, Ω). `eta_slice` (η with κ appended as zeros) is the
                // **baseline** window — the parameters before the first decision, and
                // the reactive driver's fixed eta on a non-IOV run.
                //
                // η is drawn on a substream keyed by (subject id, sim, draw) (#947), so a
                // subject's η is the same whichever subjects run beside it and in whatever
                // order; a supplied subject (#1594) draws nothing. Never keyed by the assay
                // rep: η stays fixed across `n_reps`.
                let mut eta_slice: Vec<f64> = match supplied {
                    Some(eta) => eta.clone(),
                    None => {
                        let (z, mut rng) = crate::sim::adaptive::subject_eta_normals_with_rng(
                            assay_root,
                            &subject.id,
                            crate::sim::adaptive::replicate_key(sim, draw, 1),
                            n_eta,
                        );
                        let mut e: Vec<f64> =
                            (eta_factor * DVector::from_column_slice(&z)).iter().copied().collect();
                        // #1716: a density group draws its own latent.
                        crate::stats::eta_density::redraw_latents(
                            &model.eta_densities,
                            &params.omega.matrix,
                            &params.theta,
                            &mut e,
                            &mut rng,
                        );
                        e
                    }
                };
                eta_slice.resize(n_eta + model.n_kappa, 0.0);

                // Assay replicates (#946): η and the class above stay fixed while κ and the
                // assay noise are redrawn per rep, through the rep in the substream key. A
                // run with `n_reps = 1` makes one pass at `replicate_key(sim, draw, 1)`, the
                // key it had before replicates existed.
                for rep in 1..=opts.n_reps {
                    // How messages name this run: "sim s", "draw d, sim s" under uncertainty,
                    // then ", rep r" with replicates.
                    let tag = crate::sim::adaptive::ReplicateTag {
                        draw: uncertain.then_some(draw),
                        sim,
                        rep: (opts.n_reps > 1).then_some(rep),
                    };
                    let at = tag.sim_label();
                    // The κ and assay substreams' replicate key: `sim` itself in draw 1, rep 1.
                    let key = crate::sim::adaptive::replicate_key(sim, draw, rep);

                    // Inter-occasion variability (#701): draw a fresh κ per decision and build
                    // the per-occasion eta `[η_bsv | κ_g]`, plus `decision_pk[g]` = the PK at
                    // decision g under occasion g's κ. Occasion g starts at decision g. The
                    // driver threads into each segment the eta of the record that ENDS it, and
                    // every decision is a record (#2895), so the piece ending at decision g+1 runs
                    // under κ_{g+1}; `decision_pk[g]` is what the decision reads. κ is
                    // drawn on a dedicated substream keyed by (subject, replicate), disjoint
                    // from the η and assay streams, so a non-IOV model (`n_kappa == 0`) draws
                    // nothing and this whole block is skipped — the path stays byte-identical.
                    let (eta_occ, decision_pk): (
                        Option<Vec<Vec<f64>>>,
                        Option<Vec<crate::types::PkParams>>,
                    ) = if model.n_kappa > 0 {
                        let omega_iov =
                            params.omega_iov.as_ref().expect("omega_iov present when n_kappa > 0");
                        let kappa_factor = omega_iov.sim_draw_factor(
                            model.default_params.omega_iov.as_ref(),
                            &model.default_params.kappa_fixed,
                        );
                        let kappa_base = crate::sim::adaptive::subject_kappa_base_seed(
                            assay_root,
                            &subject.id,
                            key,
                        );
                        let n_occ = decision_times.len();
                        // The subject as loaded carries only its base regimen, so every dose row
                        // is a record (`n_base = doses.len()`), exactly as in the driver.
                        let records = crate::ode::predictions::AdaptiveRecordIndex::new(
                            subject,
                            subject.doses.len(),
                        );
                        let mut eta_occ = Vec::with_capacity(n_occ);
                        let mut decision_pk = Vec::with_capacity(n_occ);
                        for g in 0..n_occ {
                            let zk: Vec<f64> = (0..model.n_kappa)
                                .map(|k| {
                                    crate::sim::adaptive::kappa_standard_normal(kappa_base, g, k)
                                })
                                .collect();
                            let mut kappa_g = &*kappa_factor * DVector::from_column_slice(&zk);
                            crate::sim::adaptive::kappa_density_redraw(
                                model,
                                &omega_iov.matrix,
                                &params.theta,
                                kappa_base,
                                g,
                                kappa_g.as_mut_slice(),
                            );
                            let mut e: Vec<f64> = eta_slice[..n_eta].to_vec();
                            e.extend(kappa_g.iter().copied());
                            // PK at decision g under occasion g's κ, at the covariate the
                            // driver actually sees at that decision. This MUST match the
                            // driver's live `decision_cov` (predictions.rs) exactly: the row of
                            // the record in force at the decision — the latest dose / EVID=2 /
                            // obs / EVID=3-4 reset row at or before it (#1148) — else the t=0
                            // baseline. A private scan here is how this path once skipped dose
                            // rows while the driver read them (2.6× apart on identical data), and
                            // the frozen-replay verifier, which reuses this same `decision_pk`,
                            // could not catch it. Sharing the one `locf_decision_cov` resolver the
                            // driver uses makes the two a single source of truth (#701 review).
                            let dcov = crate::ode::predictions::locf_decision_cov(
                                &records,
                                decision_times[g],
                                subject,
                                &subject.covariates,
                            );
                            // `TIME` as written at the decision (#1969): the identity unless the
                            // decision falls in a reset period that restarts `TIME`.
                            decision_pk.push((model.pk_param_fn)(
                                &params.theta,
                                &e,
                                dcov,
                                subject.param_time_at(decision_times[g]),
                            ));
                            eta_occ.push(e);
                        }
                        (Some(eta_occ), Some(decision_pk))
                    } else {
                        (None, None)
                    };

                    // Per-event PK when PK varies across the horizon: an IOV κ that switches
                    // per occasion (#701), or a time-varying covariate / pk-only row / `TIME`
                    // built-in (#700). The reactive driver then resolves PK per segment from
                    // these snapshots. `None` ⇒ constant PK, driven from the frozen `pk`
                    // snapshot below. The IOV snapshot is owned (recomputed per replicate as κ
                    // is redrawn); the #700-only path reuses `event_pk_buf`. One shared
                    // predicate (`subject_needs_per_event_pk`) gates the #700 branch, the
                    // materialiser, and the base × reset guard so they cannot drift apart.
                    let event_pk_iov: Option<crate::pk::EventPkParams> =
                        eta_occ.as_ref().map(|eo| {
                            // IOV: each obs / pk-only record carries its occasion's κ (and any
                            // #700 covariate); records before the first decision use the baseline.
                            crate::pk::compute_event_pk_params_iov(
                                model,
                                subject,
                                &params.theta,
                                &eta_slice,
                                eo,
                                decision_times,
                            )
                        });
                    let event_pk: Option<&crate::pk::EventPkParams> =
                        if let Some(ev) = event_pk_iov.as_ref() {
                            Some(ev)
                        } else if crate::pk::subject_needs_per_event_pk(model, subject) {
                            crate::pk::compute_event_pk_params_into(
                                model,
                                subject,
                                &params.theta,
                                &eta_slice,
                                &mut event_pk_buf,
                            );
                            Some(&event_pk_buf)
                        } else {
                            None
                        };

                    // Every decision is a record of the per-event walk (#2895): its covariate row
                    // (`decision_covariates`), `TIME` as written at the decision, and the decision's
                    // own `[η | κ_g]` — the `pk_param_fn` call that builds `decision_pk[g]` above,
                    // so under `locf` the two are equal to the bit. The constant path has one PK
                    // throughout and takes no records.
                    let decision_records = event_pk.map(|_| {
                        let index = crate::ode::predictions::AdaptiveRecordIndex::new(
                            subject,
                            subject.doses.len(),
                        );
                        let cov = crate::ode::predictions::decision_record_covs(
                            decision_covariates,
                            &index,
                            decision_times,
                            subject,
                        );
                        let pk = decision_times
                            .iter()
                            .zip(&cov)
                            .enumerate()
                            .map(|(g, (&t, c))| {
                                let e: &[f64] = eta_occ.as_ref().map_or(&eta_slice, |eo| &eo[g]);
                                (model.pk_param_fn)(&params.theta, e, c, subject.param_time_at(t))
                            })
                            .collect();
                        crate::ode::predictions::DecisionRecords {
                            times: decision_times,
                            pk,
                            cov,
                            readout: decision_pk.clone(),
                        }
                    });

                    // Baseline PK snapshot at the start of the simulation horizon (t=0).
                    let pk =
                        (model.pk_param_fn)(&params.theta, &eta_slice, &subject.covariates, 0.0);
                    // The one binding the driver and its frozen replay both read (#947 C3).
                    crate::sim::adaptive::note_baseline_pk((draw, sim, rep), &subject.id, &pk);

                    // Controller-assay capability for any `Dv` monitor: resolve the
                    // endpoint's residual variance by CMT (scaled by this subject's
                    // `ruv_scale` for IIV-on-RUV), or `None` when no [error_model] covers
                    // that compartment (S1.5 edge a). The base seed keys this
                    // (subject, replicate)'s controller-assay substream.
                    let ruv_scale = model.residual_var_scale(&eta_slice);
                    let resid_var = |row: &crate::sim::adaptive::AssayRow| {
                        assay_resid_var(model, params, row, ruv_scale)
                    };
                    let assay = crate::sim::adaptive::AssayNoise {
                        resid_var: &resid_var,
                        needs_tad: model
                            .ruv_magnitude
                            .as_ref()
                            .is_some_and(|rm| rm.is_active() && rm.uses_tad()),
                        base_seed: crate::sim::adaptive::subject_assay_base_seed(
                            assay_root,
                            &subject.id,
                            key,
                        ),
                    };

                    // `[scaling]` Form A/B divides the model's readout (#2129): a monitor that
                    // reads it (no `observe` expression) gets the divisor of its compartment,
                    // at the covariate row and written `TIME` the driver reads it at, as an
                    // observation row on that record divides by (#3248), under the η the driver
                    // hands the readout (the decision window's `[η | κ]` under IOV).
                    let has_obs_scale = !matches!(model.scaling, crate::types::ScalingSpec::None);
                    let monitor_scales: Vec<_> = monitors
                        .iter()
                        .map(|am| {
                            let cmt = am.spec.cmt;
                            move |eta: &[f64], cov: &HashMap<String, f64>, t: f64| {
                                crate::pk::obs_scale_at(model, &params.theta, eta, cov, t, cmt)
                            }
                        })
                        .collect();
                    let subject_monitors: Vec<crate::sim::adaptive::AdaptiveMonitor> = monitors
                        .iter()
                        .zip(&monitor_scales)
                        .map(|(am, scale)| crate::sim::adaptive::AdaptiveMonitor {
                            spec: am.spec,
                            observe: am.observe,
                            obs_scale: (has_obs_scale && am.observe.is_none())
                                .then_some(scale as &crate::sim::adaptive::MonitorScale<'_>),
                        })
                        .collect();
                    let monitors = subject_monitors.as_slice();

                    // A fresh controller per (subject, replicate) — see the factory note. An
                    // oracle dose plan reads the first decision's `[η | κ₀]` (#944).
                    let drawn = DrawnValues {
                        replicate: tag,
                        theta: &params.theta,
                        eta: eta_occ.as_ref().map_or(&eta_slice, |e| &e[0]),
                    };
                    let (mut controller, dose_oracle, audit) =
                        make_controller(subject_idx, &drawn)?;
                    // The exposure metric's window AUCs (#391 S2.5b), integrated by the driver on its
                    // own walk (#943): requested only when an `auc_target` is declared (its sole
                    // consumer) and a monitor exists to read.
                    let mut window_aucs: Vec<f64> = Vec::new();
                    let want_aucs = auc_target.is_some() && !monitors.is_empty();
                    // A refusal carries the code of its kind; a runtime failure carries none (#1983).
                    let run: AdaptiveRun = crate::ode::ode_predictions_adaptive_impl(
                        ode,
                        &pk.values,
                        event_pk,
                        decision_records.as_ref(),
                        eta_occ.as_deref(),
                        &params.theta,
                        &eta_slice,
                        subject,
                        decision_times,
                        monitors,
                        &mut controller,
                        opts.max_decisions,
                        Some(&assay),
                        want_aucs.then_some(&mut window_aucs),
                        opts.start_interval,
                    )
                    .map_err(|e| match e {
                        crate::ode::AdaptiveDriverError::Refusal { kind, message } => entry
                            .driver_refusal(
                                kind,
                                format!("subject '{}' ({at}): {message}", subject.id),
                            ),
                        crate::ode::AdaptiveDriverError::Runtime(message) => EngineError::uncoded(
                            format!("subject '{}' ({at}): {message}", subject.id),
                        ),
                    })?;

                    if opts.verify {
                        // C1 (#947): a declarative controller's decisions, replayed from its
                        // rules on the signals the log recorded. The verifiers below check
                        // what the doses did; this checks that the rules chose them.
                        audit_decisions(
                            audit.as_ref(),
                            decision_times,
                            &run.decisions,
                            &run.ledger,
                            &subject.id,
                            &at,
                        )?;
                        // #748: the frozen-replay verifier below reuses the *same* precomputed
                        // snapshots (`event_pk`, `decision_pk`, `eta_occ`) the driver did, so it
                        // validates that the two *consume* them identically — never that they are
                        // *correct*. A build-loop that fed a leaf the wrong covariate / occasion /
                        // κ (the #732 & #739 "decision covariate frozen at t=0" class) is applied
                        // by both sides and passes the replay bit-exact. Close that blind spot by
                        // independently re-deriving each snapshot from primitives and bit-asserting
                        // it against what the driver was handed — default-on, before the replay.
                        //
                        // C2' (#947) then re-derives each controller dose's `F` from the PK the
                        // decision reads, since the replay reuses the ledger's `f_applied`.
                        verify_adaptive_snapshots(
                            model,
                            params,
                            subject,
                            &eta_slice,
                            decision_times,
                            assay_root,
                            (draw, sim, rep),
                            eta_occ.as_deref(),
                            decision_pk.as_deref(),
                            event_pk,
                        )
                        .and_then(|read_pk| verify_dose_f(ode, &read_pk, &run))
                        .map_err(|e| {
                            EngineError::uncoded(format!(
                            "adaptive snapshot verification failed for subject '{}' ({at}): {e}",
                            subject.id
                        ))
                        })?;
                        if let Some(recs) = decision_records.as_ref() {
                            let eta_of = |g: usize| -> Vec<f64> {
                                eta_occ
                                    .as_ref()
                                    .map_or_else(|| eta_slice.clone(), |eo| eo[g].clone())
                            };
                            // The subject as read, not the re-governed copy: a re-governed implied
                            // dose carries a row the code under check wrote (#2948 review row 2).
                            verify_decision_records(
                                model,
                                &params.theta,
                                as_read,
                                decision_times,
                                decision_covariates,
                                &eta_of,
                                recs,
                            )
                            .map_err(|e| {
                                EngineError::uncoded(format!(
                            "adaptive snapshot verification failed for subject '{}' ({at}): {e}",
                            subject.id
                        ))
                            })?;
                        }

                        crate::ode::verify_adaptive_frozen_replay(
                            ode,
                            &pk.values,
                            event_pk,
                            decision_records.as_ref(),
                            eta_occ.as_deref(),
                            &params.theta,
                            &eta_slice,
                            subject,
                            decision_times,
                            &run,
                        )
                        .map_err(|e| {
                            EngineError::uncoded(format!(
                        "frozen-schedule replay verification failed for subject '{}' ({at}): {e}",
                        subject.id
                    ))
                        })?;
                    }

                    // Tagged trajectory rows (Ipred only). `run.predictions` is indexed
                    // by the subject's observation grid, exactly like `emit_subject_rows`.
                    // The driver (and the replay that verified it) return the bare readout;
                    // `adaptive_rows_to_model_scale` puts it on the scale `simulate()` reports
                    // (`[scaling]`, #2129; the FREM covariate rows, #2156). Rep 1 only:
                    // `SimulationResult` carries no rep tag (#946), so later reps' rows could
                    // not be told apart; their outcomes are in the metrics, ledger and
                    // decisions.
                    let mut predictions = run.predictions;
                    if rep > 1 {
                        predictions.clear();
                    } else {
                        adaptive_rows_to_model_scale(
                            model,
                            subject,
                            &params.theta,
                            &eta_slice,
                            eta_occ.as_deref(),
                            decision_times,
                            &mut predictions,
                        );
                    }
                    for (j, &pred) in predictions.iter().enumerate() {
                        trajectories.push(SimulationResult {
                            draw,
                            sim,
                            id: subject.id.clone(),
                            time: obs_row_time(subject, j),
                            cmt: subject.obs_cmts[j],
                            ipred: pred,
                            outcome: SimOutcome::Continuous { value: pred },
                            mixnum: class.mixnum(),
                        });
                    }

                    // The window AUCs cover the **realized** decisions only (the driver truncates to
                    // `run.decisions`), NOT the full scheduled `decision_times`: after a `Stop` the
                    // controller discontinues and the later scheduled decisions never happen, so
                    // scoring their dose-free, washed-out windows would fold discontinuation —
                    // already a first-class outcome (`discontinued` / `time_to_discontinuation`) —
                    // into the exposure metric as silent misses (double-counting one event into two
                    // metrics). Confining to realized decisions keeps `auc_target_attainment` a clean
                    // "of the windows we dosed, how many hit target", on the same realized basis as
                    // `pct_readings_in_window`. For a run that never discontinues the two decision lists
                    // are identical.
                    //
                    // Dropping the post-`Stop` windows loses no *dosed* window: a declarative `Stop`
                    // is dose-free (`adaptive_control::Controller::apply` maps it to
                    // `[DoseAction::Stop]`, never `[dose, Stop]`), so the last realized window already
                    // covers the last dose. The one controller that *can* dose-then-stop is the
                    // programmatic `Vec<DoseAction>` API, and that path runs with `auc_target = None`
                    // (no AUC is requested) — so a dose issued *at* a stop never coincides with this
                    // metric. If that ever changes, the final dose's window would need explicit
                    // handling — the `debug_assert!` below is the tripwire for exactly that, and
                    // `sim::adaptive::run_has_dose_on_stop` (with its unit test plus the
                    // `..._after_discontinuation` test) pins the dose-free-`Stop` invariant this
                    // relies on.
                    debug_assert!(
                        !want_aucs || !crate::sim::adaptive::run_has_dose_on_stop(&run.decisions),
                        "auc_target_attainment: a Stop carried a final dose (`[dose, Stop]`); its \
                 post-stop exposure window is unscored under realized-window scoring — the \
                 dose-free-Stop invariant no longer holds, so that window now needs explicit \
                 handling"
                    );

                    // Per-subject outcome metrics for this run, computed from its realized
                    // ledger + decision log (S2.4) and the window AUC series (S2.5b). Taken
                    // before the rows are moved into the population vectors below; the
                    // `(subject, draw, sim)` key is stamped here rather than read from the
                    // rows (whose tags the single-subject driver still leaves at 0).
                    let mut subject_metrics = crate::sim::adaptive::compute_subject_metrics(
                        &subject.id,
                        draw,
                        sim,
                        &run.ledger,
                        &run.decisions,
                        target_window,
                        auc_target,
                        &window_aucs,
                    );
                    subject_metrics.rep = rep;
                    subject_metrics.eta_supplied = supplied.is_some();
                    subject_metrics.dose_oracle = dose_oracle;
                    metrics.push(subject_metrics);

                    // Stamp the replicate tags onto the ledger + decision rows — the
                    // single-subject driver emits draw/sim = 0.
                    // A decision moved onto a tied reset's engine time is reported at the
                    // time it was written (#3470).
                    for mut e in run.ledger {
                        e.draw = draw;
                        e.sim = sim;
                        e.rep = rep;
                        e.time = written_decision_time(e.time, decision_times, written_decisions);
                        ledger.push(e);
                    }
                    for mut d in run.decisions {
                        d.draw = draw;
                        d.sim = sim;
                        d.rep = rep;
                        d.time = written_decision_time(d.time, decision_times, written_decisions);
                        decisions.push(d);
                    }
                }
            }
        }
    }

    // Read while the scope is still alive, then drop it.
    let stats = stats_scope.as_ref().map(|s| s.collected()).unwrap_or_default();
    drop(stats_scope);

    // The SS note first, then the bundle — the order the simulate paths use.
    let mut warnings = crate::dosing::take_ss_nonconvergence_warnings();
    // A supplied η (#1594) is the FREM fit's EBE, conditioned on the subject's own covariate
    // rows, so only the subjects whose η was drawn are counted (#2245).
    warnings.extend(super::frem_drawn_eta_warning(
        model,
        population.subjects.len(),
        population.subjects.iter().zip(&supplied_etas).filter(|(_, e)| e.is_none()).map(|(s, _)| s),
        &frem_drawn_remedy(dose_covariates),
    ));
    warnings.extend(super::non_fit_diagnostics(
        model,
        population,
        params,
        &stats,
        super::SolverStatsPhase::SimulateAdaptive,
    ));
    let parameters = drawn_params
        .unwrap_or_default()
        .into_iter()
        .enumerate()
        .map(|(k, parameters)| DrawnParameters { draw: k + 1, parameters })
        .collect();
    let manifest = AdaptiveRunManifest {
        seed: opts.seed,
        point_parameters: params.clone(),
        decision_times: decision_times.to_vec(),
    };
    Ok(AdaptiveSimulationResult {
        trajectories,
        ledger,
        decisions,
        metrics,
        parameters,
        manifest,
        warnings,
    })
}

/// Put the adaptive driver's bare readout rows on the scale `simulate()` reports: the
/// steps the `pk` sink (`compute_predictions_with_tv` / `predict_iov`) runs after the
/// engine, in the sink's order.
///
/// 1. `[scaling]` Form A/B (#2129): each row's divisor at its record (#3248) — under IOV,
///    under its decision window's `[η | κ]`, the eta the driver read the row with
///    (`occasion_of`, as `compute_event_pk_params_iov` resolves it), as `predict_iov`
///    scales each occasion under its own κ.
/// 2. The LTBS log-wrap. A no-op today, since `reject_unsupported_adaptive` refuses a
///    log-transformed model; it is here so this function mirrors the sink step for step.
///    Steps 2 and 3 are the sink's own `pk::finish_on_observation_scale`, so a step the
///    sink's tail gains reaches this conversion too (#2259).
/// 3. The FREM override (#2156): a `FREMTYPE > 0` covariate pseudo-observation is
///    `θ_k + η_m`, not the readout. `eta_slice` is `[η_bsv | 0…0]`, so the BSV indices
///    `frem_predictions` names read it directly, with or without IOV — the sink passes
///    the BSV η too.
///
/// Form C (`y = <expr>`) is applied inside the ODE engine, so it is already in `preds`.
/// Pinned bit for bit against the full sink by
/// `adaptive_frem_tests::row_conversion_matches_the_full_pk_sink`.
pub(crate) fn adaptive_rows_to_model_scale(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta_slice: &[f64],
    eta_occ: Option<&[Vec<f64>]>, decision_times: &[f64], preds: &mut [f64],
) {
    match eta_occ {
        None => crate::pk::apply_scaling(model, subject, theta, eta_slice, preds),
        Some(eo) if !matches!(model.scaling, crate::types::ScalingSpec::None) => {
            for (j, pred) in preds.iter_mut().enumerate() {
                let eta_j = crate::pk::occasion_of(decision_times, subject.obs_times[j])
                    .map_or(eta_slice, |g| eo[g].as_slice());
                let scale = crate::pk::obs_scale_at(
                    model,
                    theta,
                    eta_j,
                    subject.obs_cov(j),
                    subject.param_time_obs(j),
                    subject.obs_cmts[j],
                );
                *pred = crate::pk::divide_by_obs_scale(*pred, scale);
            }
        }
        Some(_) => {}
    }
    crate::pk::finish_on_observation_scale(model, subject, theta, eta_slice, preds);
}

/// Validate that the per-(subject, replicate) PK snapshots the reactive driver was
/// handed — and which the frozen-schedule replay verifier reuses **verbatim** — are
/// *correct*, not merely *consumed identically* by both engines (#748).
///
/// `run_adaptive_population` precomputes, once, the PK snapshots it feeds to both the
/// driver and `verify_adaptive_frozen_replay`: the baseline `pk` (t=0), `eta_occ[g]`
/// (the per-decision-window `[η_bsv | κ_g]`), `decision_pk[g]` (the PK at decision
/// `g`), and `event_pk` (the per-record obs / pk-only PK). Because the replay consumes
/// the identical arrays, a **build-loop** error — a wrong covariate, occasion, or κ
/// fed to a leaf — is applied by both sides and passes the replay bit-exact. That is
/// exactly how the "decision covariate frozen at t=0" defect reached production twice
/// (#732, #739): each time only a hand-written regression test using an off-record
/// `f_applied` readout could catch it, because the default-on verifier could not.
///
/// This check closes that blind spot for the three per-occasion / per-event snapshots
/// #748 names. It **independently re-derives** `eta_occ`, `decision_pk`, and `event_pk`
/// from the run's *primitive* inputs — θ, the drawn BSV η (`eta_slice`), the subject's
/// covariates, the decision schedule, and (re-drawn here) the per-occasion κ substream
/// — by calling the **leaf** rules directly (`pk_param_fn`, `occasion_of`,
/// `subject_kappa_base_seed` / `kappa_standard_normal`; the decision's covariate row comes
/// from [`decision_covs_by_scan`], see below), NOT by
/// re-invoking the build loop's composite assembler. In particular `event_pk` is
/// rebuilt record-by-record inline (occasion via `occasion_of`, PK via `pk_param_fn`
/// at the record's own covariate) rather than through `compute_event_pk_params_iov`,
/// so a wrong occasion or covariate the *composite* would introduce is caught too —
/// not only a wrong array argument. It then bit-asserts (`to_bits`) each re-derivation
/// against what the driver received; `pk_param_fn` and the seeded κ substream are pure,
/// so a correct build agrees to the bit and a divergent one fails loudly, default-on,
/// for **every** model.
///
/// The teeth come from this being a **second orchestration over the same leaves**: it
/// **must not** be refactored to call the build loop's composite assembler, or a defect
/// edited into that assembler would be mirrored on both sides and slip through again.
/// The occasion map and the κ draw are the single source of truth and are unit-tested in
/// isolation; the covariate row a decision reads is the exception, derived twice on
/// purpose (next paragraph); θ and `eta_slice`
/// are trusted primitive draws (not "built" snapshots) so — like the seed and Ω — they
/// are consumed, not re-derived.
///
/// **The decision's covariate row is derived twice, on purpose** (#1599). Everywhere else
/// the rule is "one implementation", and the driver, its frozen replay and the IOV build
/// do share one record index (`AdaptiveRecordIndex::in_force`). That rule exists so two
/// *production* paths cannot drift; this check's output reaches no user, and its only job
/// is to disagree when the shared rule is wrong — which a call into the same resolver
/// cannot do. It did not: before #1148 the verifier passed a 3× `F` error because it
/// shared the scan, and before #1599 it passed a 2.4× one for the same reason. So, on
/// every per-event path, [`decision_covs_by_scan`] re-derives each decision's covariate
/// row from the subject's raw records with no shared code, the row `locf_decision_cov`
/// picks — the function the driver builds `ctx.covariates` with — is bit-checked against
/// it ([`check_decision_cov`]), and the IOV `decision_pk[g]` is rebuilt from the derived
/// row. Two things are still shared and trusted: the `Subject` row accessors (data, not
/// the rule) and `EVENT_MATCH_TOL`. Not seen: a driver that stopped calling
/// `locf_decision_cov` — this function never receives `ctx.covariates` itself; the #1148
/// tests' `crcl_seen` assertions pin that wiring.
///
/// Scope: the constant-path baseline `pk` (a single t=0 evaluation at the subject-static
/// covariate) is a shared snapshot too, but a trivial one — it is not re-derived per run
/// here; a Tier-1 test re-derives it from the leaves instead (#947 C3,
/// `adaptive_baseline_pk_tests`). On the constant-covariate / non-IOV path (no `eta_occ`,
/// no `event_pk`) this function checks nothing.
///
/// On success it returns, per decision, the PK the driver is specified to read there,
/// re-derived from the same primitives (#947): the input of [`verify_dose_f`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_adaptive_snapshots(
    model: &CompiledModel, params: &ModelParameters, subject: &Subject, eta_slice: &[f64],
    decision_times: &[f64], assay_root: u64, (draw, sim, rep): (usize, usize, usize),
    eta_occ: Option<&[Vec<f64>]>, decision_pk: Option<&[PkParams]>,
    event_pk: Option<&crate::pk::EventPkParams>,
) -> Result<Vec<PkParams>, String> {
    let n_eta = model.n_eta;

    // ── Every per-event path: each decision's covariate row, derived independently ──
    // (#1599). The constant path never consults the record index, so there is nothing to
    // check there.
    let derived_rec = if event_pk.is_some() || decision_pk.is_some() {
        let derived = decision_records_by_scan(subject, decision_times);
        let records =
            crate::ode::predictions::AdaptiveRecordIndex::new(subject, subject.doses.len());
        for (g, &t) in decision_times.iter().enumerate() {
            let picked = crate::ode::predictions::locf_decision_cov(
                &records,
                t,
                subject,
                &subject.covariates,
            );
            check_decision_cov(g, t, derived[g].0, picked)?;
        }
        Some(derived)
    } else {
        None
    };

    // ── IOV path: re-derive eta_occ + decision_pk, then event_pk inline ─────────
    if let (Some(eta_occ), Some(decision_pk)) = (eta_occ, decision_pk) {
        let omega_iov = params.omega_iov.as_ref().ok_or_else(|| {
            "an IOV run (eta_occ / decision_pk present) carries no omega_iov — a build-loop \
             invariant violation (#748)"
                .to_string()
        })?;
        // The build loop's factor (#1605): a re-draw from bare `chol` would disagree
        // with it on every zero κ and fail the bit-equality below.
        let kappa_factor = omega_iov.sim_draw_factor(
            model.default_params.omega_iov.as_ref(),
            &model.default_params.kappa_fixed,
        );
        // The replicate key through the one helper the build loop calls (#946): the key is
        // shared, the draw below is re-derived independently.
        let kappa_base = crate::sim::adaptive::subject_kappa_base_seed(
            assay_root,
            &subject.id,
            crate::sim::adaptive::replicate_key(sim, draw, rep),
        );
        let n_occ = decision_times.len();

        if eta_occ.len() != n_occ || decision_pk.len() != n_occ {
            return Err(format!(
                "occasion snapshot arrays are mis-sized: expected {n_occ} (one per decision), \
                 got eta_occ.len()={}, decision_pk.len()={} (#748)",
                eta_occ.len(),
                decision_pk.len()
            ));
        }

        let derived_rec = derived_rec
            .as_deref()
            .expect("decision_pk present ⇒ the covariate rows were derived above");
        let mut eta_occ_check: Vec<Vec<f64>> = Vec::with_capacity(n_occ);
        let mut read_pk: Vec<PkParams> = Vec::with_capacity(n_occ);
        for g in 0..n_occ {
            // Re-draw occasion g's κ on the dedicated substream and assemble the
            // per-window eta [η_bsv | κ_g] — an independent copy of the build loop.
            let zk: Vec<f64> = (0..model.n_kappa)
                .map(|k| crate::sim::adaptive::kappa_standard_normal(kappa_base, g, k))
                .collect();
            let mut kappa_g = &*kappa_factor * DVector::from_column_slice(&zk);
            crate::sim::adaptive::kappa_density_redraw(
                model,
                &omega_iov.matrix,
                &params.theta,
                kappa_base,
                g,
                kappa_g.as_mut_slice(),
            );
            let mut e: Vec<f64> = eta_slice[..n_eta].to_vec();
            e.extend(kappa_g.iter().copied());

            if !slice_bits_eq(&e, &eta_occ[g]) {
                return Err(format!(
                    "eta_occ[{g}] (occasion κ for the decision at t={}) diverges from an \
                     independent re-draw — a wrong occasion→κ keying or [η | κ] assembly in the \
                     build loop. The frozen-replay verifier reuses this array and cannot catch \
                     it (#748).",
                    decision_times[g]
                ));
            }

            // decision_pk[g] must equal pk_param_fn at the covariate the driver's live
            // `decision_cov` uses — the in-force record's row, NOT the frozen t=0 baseline
            // (the twice-fixed #732 / #739 defect). The row is the independently derived one
            // (#1599), not the build loop's `locf_decision_cov`, so a defect in that resolver
            // fails here as well as in `check_decision_cov` above.
            let dpk = (model.pk_param_fn)(
                &params.theta,
                &e,
                derived_rec[g].0,
                subject.param_time_at(decision_times[g]),
            );
            if !pk_bits_eq(&dpk, &decision_pk[g]) {
                return Err(format!(
                    "decision_pk[{g}] (decision at t={}) diverges from an independent \
                     re-derivation at the LOCF decision covariate — the 'decision covariate \
                     frozen at t=0' class fixed in #732 / #739. Both the driver and the \
                     frozen-replay verifier consume this snapshot, so the replay cannot catch \
                     it (#748).",
                    decision_times[g]
                ));
            }
            eta_occ_check.push(e);
            // Under IOV a decision reads `decision_pk[g]`: the decision's own `TIME`.
            read_pk.push(dpk);
        }

        // event_pk (per-record obs / pk-only PK) re-derived from the *check's* occasion
        // eta, so a corrupt build eta_occ cannot launder itself into event_pk.
        let ev = event_pk.ok_or_else(|| {
            "an IOV run carries no event_pk — κ makes PK per-occasion, so obs / pk-only records \
             must each carry a per-event snapshot (#748)"
                .to_string()
        })?;
        check_event_pk_records(
            model,
            &params.theta,
            eta_slice,
            subject,
            decision_times,
            Some(&eta_occ_check),
            ev,
        )?;
        return Ok(read_pk);
    }

    // ── TV-covariate / TIME-in-PK path without IOV ──────────────────────────────
    // Every record uses the baseline η; re-derive per record and compare.
    if let Some(ev) = event_pk {
        check_event_pk_records(model, &params.theta, eta_slice, subject, decision_times, None, ev)?;
        // Off IOV a decision reads the snapshot of the record in force, built at THAT
        // record's `TIME`, not the decision's (#947 audit 3 row 6). This differs from the
        // IOV rule above for a model whose PK reads `TIME` (#3482); this follows each.
        let derived_rec = derived_rec.expect("event_pk present ⇒ the rows were derived above");
        return Ok(derived_rec
            .iter()
            .map(|&(cov, pt)| (model.pk_param_fn)(&params.theta, eta_slice, cov, pt))
            .collect());
    }

    // ── Constant-covariate path: every decision reads the t=0 baseline. ─
    let baseline = (model.pk_param_fn)(&params.theta, eta_slice, &subject.covariates, 0.0);
    Ok(vec![baseline; decision_times.len()])
}

/// C2' (#947): every controller dose's `F`, re-derived and bit-compared with the ledger.
///
/// The driver resolves one `F` per dose and writes it both to the dose it integrates and
/// to the ledger's `f_applied`; the frozen replay then reads `f_applied` back. So an `F`
/// the driver took from the wrong PK snapshot is applied by both sides and the replay
/// agrees with it. Here `F` is `f_bio` at `read_pk[g]`, the PK
/// [`verify_adaptive_snapshots`] re-derived for the dose's decision `g`, so such a run
/// fails instead.
///
/// It also checks that each decision's ledger rows number its decision-log entry's
/// `n_dosed()`, so the ledger the replay reads and the decision log cannot disagree. It
/// does not see the doses the driver integrates; the replay compares those.
pub(crate) fn verify_dose_f(
    ode: &crate::ode::OdeSpec, read_pk: &[PkParams], run: &crate::sim::adaptive::AdaptiveRun,
) -> Result<(), String> {
    // One pass over the ledger (#3486 review r1 row 2): rows per decision index.
    let mut rows = vec![0usize; read_pk.len()];
    for e in &run.ledger {
        let Some(n) = rows.get_mut(e.decision_idx) else {
            return Err(format!(
                "the dose at t={} names decision {}, but the run has {} decision time(s) (#947).",
                e.time,
                e.decision_idx,
                read_pk.len()
            ));
        };
        *n += 1;
    }
    for d in &run.decisions {
        let rows = rows.get(d.decision_idx).copied().unwrap_or(0);
        if rows != d.outcome.n_dosed() {
            return Err(format!(
                "decision {} at t={} logged {} dose(s) but the dose ledger holds {rows} row(s) \
                 for it (#947).",
                d.decision_idx,
                d.time,
                d.outcome.n_dosed()
            ));
        }
    }
    for e in &run.ledger {
        let want = ode.dose_attr_map.f_bio(e.cmt, &read_pk[e.decision_idx].values);
        if !f64_bits_eq(want, e.f_applied) {
            return Err(format!(
                "decision {} at t={}: the dose into compartment {} applied F = {}, but the PK \
                 this decision reads gives F = {want}. The applied F came from another PK \
                 snapshot, and the frozen replay reuses it, so only this check sees it (#947).",
                e.decision_idx, e.time, e.cmt, e.f_applied
            ));
        }
    }
    Ok(())
}

/// The controller-assay residual variance of one `Dv` reading `row`: `simulate()`'s
/// variance for an observation row at the decision (#2741) — the same magnitude
/// evaluator (`RuvMagnitude::eval_key`, on `row.cmt`'s endpoint), the same variance
/// tail (`residual_variance_for_key`), `ruv_scale` applied. `Ok(None)` when no
/// `[error_model]` covers `row.cmt` (S1.5 edge a). It uses the `block_sigma`
/// correlations of the parameter set being simulated (`draw_correlations`, #1733),
/// not the model's declared ρ. One reading is one row, so only the
/// within-observation cross term applies.
///
/// A model without an active magnitude passes `mult = None`, the legacy form: the
/// `_scaled` form at a row of ones differs from it in the last bit on about half of
/// all predictions (measured on #2741), so a bare model's readings stay bit-identical.
///
/// `Err` when a multiplier or a `power` exponent is not positive and finite at the
/// decision. `check_residual_magnitude` sees the data's observation rows only, at the
/// initial θ; a decision can sit on a row it never evaluated (an `EVID=2` row, a
/// decision between records), so the assay checks its own.
pub(crate) fn assay_resid_var(
    model: &CompiledModel, params: &ModelParameters, row: &crate::sim::adaptive::AssayRow,
    ruv_scale: f64,
) -> Result<Option<f64>, String> {
    let sigma = &params.sigma.values;
    if !model.has_residual_error_for_cmt(row.cmt, sigma) {
        return Ok(None);
    }
    let mult = match model.ruv_magnitude.as_ref().filter(|rm| rm.is_active()) {
        Some(rm) => {
            let m = rm.eval_key(row.cmt, &params.theta, row.cov, row.time, row.tad);
            if let Some(k) = m.iter().position(|v| !(v.is_finite() && *v > 0.0)) {
                return Err(assay_magnitude_message(model, params, row, k, m[k]));
            }
            Some(m)
        }
        None => None,
    };
    let correlations = super::simulate::draw_correlations(model, params);
    Ok(Some(model.residual_variance_for_key(
        row.cmt,
        row.ipred,
        sigma,
        correlations.pairs,
        ruv_scale,
        mult.as_deref(),
    )))
}

/// The refusal of a magnitude entry `k` of the assay's row that evaluated to `value`
/// (#2741). The lower half of the row is the multiplier per flat σ slot, the upper the
/// `power` exponent (`RuvMagnitude::eval_obs`). A `CMT=N:` block names the endpoint,
/// so the σ is found on its line.
fn assay_magnitude_message(
    model: &CompiledModel, params: &ModelParameters, row: &crate::sim::adaptive::AssayRow,
    k: usize, value: f64,
) -> String {
    let n = params.sigma.values.len();
    let (what, slot) = if k >= n { ("power exponent", k - n) } else { ("magnitude", k) };
    let name =
        params.sigma.names.get(slot).map_or_else(|| format!("slot {slot}"), |s| format!("`{s}`"));
    let line = if matches!(model.error_spec, ErrorSpec::PerCmt(_)) {
        format!(" on the `CMT={}:` line", row.cmt)
    } else {
        String::new()
    };
    format!(
        "[error_model] the residual-error {what} of sigma {name}{line} evaluates to {value} at \
         this `Dv` reading, TIME {} as written — it must be strictly positive and finite. The \
         assay draws the reading's residual error from it, and the check on the data's \
         observation rows does not see a decision. Check θ and the covariates its expression \
         reads in the row in force at this decision.",
        row.time
    )
}

/// Two `f64`s are the same to the bit (so two runs of the *same* deterministic
/// computation agree, and a NaN equals itself). Used by the #748 snapshot check,
/// where any difference is a real build divergence, not solver slack.
#[inline]
fn f64_bits_eq(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

/// Bit-equality of two PK parameter snapshots (#748).
pub(crate) fn pk_bits_eq(a: &PkParams, b: &PkParams) -> bool {
    a.values.iter().zip(b.values.iter()).all(|(x, y)| f64_bits_eq(*x, *y))
}

/// Bit-equality of two eta slices (#748).
fn slice_bits_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| f64_bits_eq(*x, *y))
}

/// The covariate row each decision reads, derived from the subject's raw records with **no
/// code shared** with `AdaptiveRecordIndex` (#1599) — see [`verify_adaptive_snapshots`] for
/// why a second derivation is the point here. Parallel to `decision_times`.
///
/// The rule, written out: the latest data record at or before `t` (within
/// `EVENT_MATCH_TOL`) — a base dose row, an EVID=2 row, an observation or an EVID=3/4
/// reset row; at one instant the last processed, i.e. observation over EVID=2 over dose
/// over reset, and within one kind the row listed last; the subject's baseline covariates
/// before the first record. An `ADDL`-implied dose is not a data record (#2528): it carries
/// its governing record's covariates, recorded after it. `subject.doses` must hold the base
/// regimen only, as it does in `run_adaptive_population`.
///
/// One sorted pass over the records walked alongside the decisions in time order, so this
/// default-on check costs O((R + D) log) per subject and replicate, not O(R × D).
pub(super) fn decision_covs_by_scan<'a>(
    subject: &'a Subject, decision_times: &[f64],
) -> Vec<&'a HashMap<String, f64>> {
    decision_records_by_scan(subject, decision_times).into_iter().map(|(cov, _)| cov).collect()
}

/// [`decision_covs_by_scan`] with the `TIME` as written of the record each row comes from
/// (#947): the `TIME` `[individual_parameters]` read when that record's PK snapshot was
/// built, which is the snapshot a non-IOV decision reads. Before the first record it is
/// the baseline row and a literal `0.0`, the `TIME` of the t=0 baseline snapshot.
pub(super) fn decision_records_by_scan<'a>(
    subject: &'a Subject, decision_times: &[f64],
) -> Vec<(&'a HashMap<String, f64>, f64)> {
    // Pushed in processing order at an instant — resets, doses, EVID=2 rows, observations,
    // each kind in file order — and sorted by time only. `sort_by` is stable, so the push
    // order IS the tie order: one mechanism, not a key that restates it.
    let mut rows: Vec<(f64, (&HashMap<String, f64>, f64))> = Vec::new();
    rows.extend((0..subject.reset_times.len()).map(|r| {
        let t = subject.reset_times[r];
        (t, (subject.reset_cov(r), subject.param_time_at(t)))
    }));
    rows.extend(
        (0..subject.doses.len())
            .filter(|&k| subject.doses[k].implied().is_none())
            .map(|k| (subject.doses[k].time, (subject.dose_cov(k), subject.dose_param_time(k)))),
    );
    rows.extend((0..subject.pk_only_times.len()).map(|m| {
        (subject.pk_only_times[m], (subject.pk_only_cov(m), subject.param_time_pk_only(m)))
    }));
    rows.extend(
        (0..subject.obs_times.len())
            .map(|j| (subject.obs_times[j], (subject.obs_cov(j), subject.param_time_obs(j)))),
    );
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut order: Vec<usize> = (0..decision_times.len()).collect();
    order.sort_by(|&a, &b| decision_times[a].total_cmp(&decision_times[b]));
    let baseline = (&subject.covariates, 0.0);
    let mut out = vec![baseline; decision_times.len()];
    let mut next = 0;
    let mut in_force = baseline;
    for g in order {
        let horizon = decision_times[g] + crate::ode::predictions::EVENT_MATCH_TOL;
        while next < rows.len() && rows[next].0 <= horizon {
            in_force = rows[next].1;
            next += 1;
        }
        out[g] = in_force;
    }
    out
}

/// The row of the next data record at or after each decision (`decision_covariates =
/// nocb`, #2895), derived from the subject's raw records with **no code shared** with
/// `AdaptiveRecordIndex`, as [`decision_covs_by_scan`] derives the LOCF row. `None` for a
/// decision with no record at or after it. Parallel to `decision_times`.
///
/// The rule, written out: the record with the smallest time `≥ t`, compared exactly
/// (decisions and records are bit-identical breaks); at one instant an EVID=3/4 reset
/// first, then a dose (an `ADDL`-implied one too: it terminates a segment, carrying its
/// governing record's covariates), an EVID=2 row, an observation — the first listed
/// within a kind, except resets, where the last listed wins (the index keys co-timed
/// resets by time and keeps the last).
pub(super) fn decision_nocb_covs_by_scan<'a>(
    subject: &'a Subject, decision_times: &[f64],
) -> Vec<Option<&'a HashMap<String, f64>>> {
    let mut rows: Vec<(f64, &HashMap<String, f64>)> = Vec::new();
    // Reversed, so that the stable sort leaves the last listed reset first at its instant.
    rows.extend(
        (0..subject.reset_times.len())
            .rev()
            .map(|r| (subject.reset_times[r], subject.reset_cov(r))),
    );
    rows.extend((0..subject.doses.len()).map(|k| (subject.doses[k].time, subject.dose_cov(k))));
    rows.extend(
        (0..subject.pk_only_times.len())
            .map(|m| (subject.pk_only_times[m], subject.pk_only_cov(m))),
    );
    rows.extend((0..subject.obs_times.len()).map(|j| (subject.obs_times[j], subject.obs_cov(j))));
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    decision_times
        .iter()
        .map(|&t| rows.get(rows.partition_point(|r| r.0 < t)).map(|r| r.1))
        .collect()
}

/// The #748 check for the decision records of a per-event run (#2895): each decision's
/// covariate row and PK snapshot re-derived from primitives and bit-compared with what the
/// driver and its replay were both handed. A wrong record would be applied by both, so the
/// replay cannot see it.
///
/// The row comes from the independent scans — [`decision_covs_by_scan`] for LOCF,
/// [`decision_nocb_covs_by_scan`] (falling back to the LOCF scan past the last record) for
/// NOCB — and the PK from `pk_param_fn` at that row, the decision's `TIME` as written and
/// `eta(g)`: `[η | κ_g]` under IOV (already bit-checked by [`verify_adaptive_snapshots`]),
/// else η.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_decision_records(
    model: &CompiledModel, theta: &[f64], subject: &Subject, decision_times: &[f64],
    rule: crate::sim::adaptive::DecisionCovariates, eta: &dyn Fn(usize) -> Vec<f64>,
    records: &crate::ode::predictions::DecisionRecords,
) -> Result<(), String> {
    let n = decision_times.len();
    if records.pk.len() != n
        || records.cov.len() != n
        || !slice_bits_eq(records.times, decision_times)
    {
        return Err(format!(
            "the decision records are mis-sized or off the schedule: expected {n} (one per \
             decision), got pk.len()={}, cov.len()={} (#2895)",
            records.pk.len(),
            records.cov.len()
        ));
    }
    let locf = decision_covs_by_scan(subject, decision_times);
    let nocb = match rule {
        // Exhaustive on purpose (#2948 review row 1), like the engine's match: a new rule must
        // get its own re-derivation, not fall into the LOCF one the engine might share.
        crate::sim::adaptive::DecisionCovariates::Nocb => {
            Some(decision_nocb_covs_by_scan(subject, decision_times))
        }
        crate::sim::adaptive::DecisionCovariates::Locf => None,
        _ => return Err("a decision-covariate rule this check does not know".to_string()),
    };
    for (g, &t) in decision_times.iter().enumerate() {
        let row = nocb.as_ref().and_then(|v| v[g]).unwrap_or(locf[g]);
        check_decision_cov(g, t, row, records.cov[g])
            .map_err(|e| format!("decision record (#2895): {e}"))?;
        let want = (model.pk_param_fn)(theta, &eta(g), row, subject.param_time_at(t));
        if !pk_bits_eq(&want, &records.pk[g]) {
            return Err(format!(
                "the record of decision {g} at t={t} carries a PK snapshot that diverges from an \
                 independent re-derivation at its covariate row, its TIME and its occasion. The \
                 driver and the frozen replay share this snapshot, so the replay cannot catch it \
                 (#2895)."
            ));
        }
    }
    Ok(())
}

/// Bit-compare the covariate row the shared record index picked for decision `g` against
/// the independently derived one (#1599). Same keys, same bits, or an `Err` naming the
/// decision and the first covariate that differs.
pub(super) fn check_decision_cov(
    g: usize, t: f64, derived: &HashMap<String, f64>, picked: &HashMap<String, f64>,
) -> Result<(), String> {
    let mut keys: Vec<&String> = derived.keys().chain(picked.keys()).collect();
    keys.sort();
    keys.dedup();
    for key in keys {
        let (want, got) = (derived.get(key), picked.get(key));
        if want.map(|v| v.to_bits()) != got.map(|v| v.to_bits()) {
            let show = |v: Option<&f64>| v.map_or("absent".to_string(), |v| v.to_string());
            return Err(format!(
                "decision {g} at t={t} reads covariate {key} = {} from the record index, but an \
                 independent scan of the subject's records gives {}. The controller saw the \
                 index's value, and the driver and the frozen replay share that index, so the \
                 replay cannot catch it (#1599).",
                show(got),
                show(want)
            ));
        }
    }
    Ok(())
}

/// Re-derive each per-record (base dose / obs / EVID=2 pk-only) PK snapshot **inline** —
/// occasion via [`occasion_of`](crate::pk::occasion_of), PK via `pk_param_fn` at the
/// record's own covariate — and bit-check it against the `event_pk` the driver used
/// (#748).
///
/// This is an *independent second derivation*, NOT a re-call of
/// `compute_event_pk_params_iov`: a wrong occasion grouping or per-record covariate the
/// composite builder would introduce is caught here, not only a wrong array argument.
/// `eta_occ_check` is the independently re-derived per-window eta (IOV); `None` ⇒ the
/// non-IOV path, where every record uses the baseline `eta_slice`. A pre-scheduled base
/// regimen (#702) populates `event_pk.dose` — under a TV covariate (#930) or per-occasion
/// κ (#931) — and each base dose's snapshot is re-derived here too: the driver AND the
/// frozen-replay verifier both read `event_pk.dose[k]` for that dose's F, so a build-loop
/// error there would be applied by both and the replay could not catch it. The dose-free
/// base subject carries no dose events, so `event_pk.dose` stays empty and the loop is a
/// no-op.
fn check_event_pk_records(
    model: &CompiledModel, theta: &[f64], eta_slice: &[f64], subject: &Subject,
    decision_times: &[f64], eta_occ_check: Option<&[Vec<f64>]>, got: &crate::pk::EventPkParams,
) -> Result<(), String> {
    // Eta in effect at a record time `t`: occasion `g`'s per-window eta when IOV is
    // active and a window is open, else the baseline (matches the driver's `eta_for`
    // over the same `occasion_of`).
    let eta_at = |t: f64| -> &[f64] {
        match eta_occ_check {
            Some(eo) => match crate::pk::occasion_of(decision_times, t) {
                Some(g) => eo[g].as_slice(),
                None => eta_slice,
            },
            None => eta_slice,
        }
    };

    if got.dose.len() != subject.doses.len() {
        return Err(format!(
            "event_pk.dose has {} entr(ies) but the subject has {} dose record(s) (#748)",
            got.dose.len(),
            subject.doses.len()
        ));
    }
    // The engine clock picks the occasion; `$PK` reads the TIME as written (#1969). An
    // `ADDL`-implied dose takes both from its governing record (#1909, #2371) — read off the
    // raw field here, not through `Subject::dose_occasion_time`, the builder's helper — and
    // its lag from its parent row (#1909).
    let mut want_dose: Vec<crate::types::PkParams> = (0..subject.doses.len())
        .map(|k| {
            let d = &subject.doses[k];
            (model.pk_param_fn)(
                theta,
                eta_at(d.implied().map_or(d.time, |i| i.gov_time)),
                subject.dose_cov(k),
                subject.dose_param_time(k),
            )
        })
        .collect();
    crate::pk::inherit_parent_dose_attrs(model, subject, &mut want_dose);
    for (k, want) in want_dose.iter().enumerate() {
        let pt = subject.dose_param_time(k);
        if !pk_bits_eq(want, &got.dose[k]) {
            return Err(format!(
                "event_pk.dose[{k}] (base dose at t={pt}) diverges from an independent \
                 re-derivation — a wrong per-dose covariate or occasion κ in the per-event PK \
                 builder, reused verbatim by the frozen-replay verifier, which cannot catch it \
                 (#748)"
            ));
        }
    }
    if got.obs.len() != subject.obs_times.len() {
        return Err(format!(
            "event_pk.obs has {} entr(ies) but the subject has {} observation record(s) (#748)",
            got.obs.len(),
            subject.obs_times.len()
        ));
    }
    for j in 0..subject.obs_times.len() {
        let (t, pt) = (subject.obs_times[j], subject.param_time_obs(j));
        let want = (model.pk_param_fn)(theta, eta_at(t), subject.obs_cov(j), pt);
        if !pk_bits_eq(&want, &got.obs[j]) {
            return Err(format!(
                "event_pk.obs[{j}] (record at t={pt}) diverges from an independent re-derivation \
                 — a wrong per-event covariate or occasion κ in the per-event PK builder, reused \
                 verbatim by the frozen-replay verifier, which cannot catch it (#748)"
            ));
        }
    }
    if got.pk_only.len() != subject.pk_only_times.len() {
        return Err(format!(
            "event_pk.pk_only has {} entr(ies) but the subject has {} EVID=2 record(s) (#748)",
            got.pk_only.len(),
            subject.pk_only_times.len()
        ));
    }
    for m in 0..subject.pk_only_times.len() {
        let (t, pt) = (subject.pk_only_times[m], subject.param_time_pk_only(m));
        let want = (model.pk_param_fn)(theta, eta_at(t), subject.pk_only_cov(m), pt);
        if !pk_bits_eq(&want, &got.pk_only[m]) {
            return Err(format!(
                "event_pk.pk_only[{m}] (EVID=2 record at t={pt}) diverges from an independent \
                 re-derivation — a wrong per-event covariate or occasion κ (#748)"
            ));
        }
    }
    // EVID=3/4 rows (#1133). This one is exactly the case the guard exists for: the driver
    // and the frozen-replay verifier BOTH read `event_pk.reset[r]` to re-seed
    // `[odes] init(...)`, so a wrong covariate or κ in the builder is applied identically on
    // both sides and the replay reports bit-equality on a wrong trajectory.
    if got.reset.len() != subject.reset_times.len() {
        return Err(format!(
            "event_pk.reset has {} entr(ies) but the subject has {} EVID=3/4 record(s) (#1133)",
            got.reset.len(),
            subject.reset_times.len()
        ));
    }
    for r in 0..subject.reset_times.len() {
        let (t, pt) = (subject.reset_times[r], subject.param_time_at(subject.reset_times[r]));
        let want = (model.pk_param_fn)(theta, eta_at(t), subject.reset_cov(r), pt);
        if !pk_bits_eq(&want, &got.reset[r]) {
            return Err(format!(
                "event_pk.reset[{r}] (EVID=3/4 record at t={pt}) diverges from an independent \
                 re-derivation — a wrong reset-row covariate or occasion κ, which the driver \
                 and the frozen-schedule replay would both apply and neither could catch \
                 (#748/#1133)"
            ));
        }
    }
    Ok(())
}

/// Simulate a declarative `[adaptive_dosing]` block over a population — the
/// file-driven counterpart to [`simulate_adaptive`] (epic #391, **beta**).
///
/// Where [`simulate_adaptive`] takes a hand-written controller closure, this entry
/// point takes the parsed `[adaptive_dosing]` `spec` and compiles it into the
/// *same* reactive engine: the `observe` expression becomes the monitored signal,
/// the `when … : …` ladder becomes the controller, and the block's `at` becomes
/// the decision schedule. Everything downstream — the dose ledger, the decision
/// log (including holds), and the frozen-schedule replay verifier — is identical
/// to the programmatic path, so the declarative block inherits every S1 guarantee
/// (a re-emitted fixed regimen reproduces [`simulate`] bit-for-bit via the
/// verifier; a genuinely reactive schedule is replay-checked each run).
///
/// Obtain `spec` from [`crate::parse_full_model_file`]
/// (`ParsedModel::adaptive_dosing`, `None` when the model declares no block).
///
/// ## The spec owns the schedule and the monitor
///
/// The decision schedule (`spec.at`) and the monitored signal (`spec.observe`)
/// come from the block, so `opts.decision_times` and `opts.monitors` **must be
/// left empty**: setting either is a typed error rather than a silently-ignored
/// field (the spec would otherwise have two sources of truth). The same holds for
/// the dosing interval (#945): the block's `start_interval` is used, and a set
/// `opts.start_interval` is refused. `opts.seed`,
/// `opts.verify`, and `opts.max_decisions` apply exactly as for
/// [`simulate_adaptive`].
///
/// The `observe` expression is compiled against the model, so it titrates on the
/// derived signal it names — `observe = central / V` drives on the concentration,
/// not the raw compartment amount. With `with_assay_error`, the designated
/// endpoint's residual error noises the reading on the S1.5 controller-assay
/// substream; an `observe` whose endpoint is ambiguous is rejected at parse time.
///
/// Equivalent to [`simulate_adaptive_from_spec_with_inputs`] with
/// `AdaptiveInputs::new(params)`.
pub fn simulate_adaptive_from_spec(
    model: &CompiledModel, population: &Population, params: &ModelParameters, n_sim: usize,
    spec: &crate::sim::adaptive::AdaptiveDosingSpec, opts: &AdaptiveSimulateOptions,
) -> Result<AdaptiveSimulationResult, EngineError> {
    simulate_adaptive_from_spec_with_inputs(
        model,
        population,
        &AdaptiveInputs::new(params),
        n_sim,
        spec,
        opts,
    )
}

/// [`simulate_adaptive_from_spec`], taking its parameter point and any per-subject η
/// as [`AdaptiveInputs`] (#1594). Supplied η behave as on
/// [`simulate_adaptive_with_inputs`].
///
/// # Errors
///
/// As [`simulate_adaptive_from_spec`], plus `E_SUPPLIED_ETAS` as on
/// [`simulate_adaptive_with_inputs`].
pub fn simulate_adaptive_from_spec_with_inputs(
    model: &CompiledModel, population: &Population, inputs: &AdaptiveInputs<'_>, n_sim: usize,
    spec: &crate::sim::adaptive::AdaptiveDosingSpec, opts: &AdaptiveSimulateOptions,
) -> Result<AdaptiveSimulationResult, EngineError> {
    let params = inputs.params;
    // The spec is the single source of truth for the decision schedule and the
    // monitored signal; an `opts` that *also* sets them is ambiguous (two
    // schedules, two monitors) — reject it rather than silently pick one.
    if !opts.decision_times.is_empty() {
        return Err(crate::entry_refusals::adaptive_options(
            "simulate_adaptive_from_spec takes its decision schedule from the \
             [adaptive_dosing] block's `at`; leave `opts.decision_times` empty",
        ));
    }
    if !opts.monitors.is_empty() {
        return Err(crate::entry_refusals::adaptive_options(
            "simulate_adaptive_from_spec takes its monitor from the [adaptive_dosing] \
             block's `observe`; leave `opts.monitors` empty",
        ));
    }
    if opts.start_interval.is_some() {
        return Err(crate::entry_refusals::adaptive_options(
            "simulate_adaptive_from_spec takes its dosing interval from the \
             [adaptive_dosing] block's `intervals` / `start_interval`; leave \
             `opts.start_interval` empty",
        ));
    }
    if opts.decision_covariates.is_some() {
        return Err(crate::entry_refusals::adaptive_options(
            "simulate_adaptive_from_spec takes its decision covariates from the \
             [adaptive_dosing] block's `decision_covariates`; leave \
             `opts.decision_covariates` empty",
        ));
    }
    // The block's starting interval reaches the driver through the same option the
    // programmatic entry uses, so both run one due mask and one up-front grid check.
    let mut opts = opts.clone();
    opts.start_interval = spec.start_interval;
    let opts = &opts;

    // Compile the block against the model: the `observe` expression, the single
    // `signal` monitor (carrying the assay endpoint under `with_assay_error`), and
    // the per-(subject, replicate) controller factory. This is also the ODE gate —
    // the reactive driver runs on the ODE engine, so an analytical model is rejected
    // here rather than allowed to silently produce nothing.
    let compiled = crate::sim::adaptive_control::compile_adaptive(model, spec)
        .map_err(|d| EngineError::from_diagnostic(d).in_context("simulate_adaptive_from_spec"))?;
    // Parity with `fit()`: model-referenced covariates (e.g. a `Selected` error
    // model's selector) must be present too, not just the `observe` signal (#658) —
    // and a weighted κ / weighted residual must resolve to a positive weight before
    // it silently underflows to zero (#1083). Same list every other simulate entry
    // point runs. Then a `Selected` error model, which keys endpoints by selector
    // branch, not CMT, so the compartment-keyed assay would draw NaN (#658). Shared
    // with `simulate_adaptive` (#1571).
    check_adaptive_model_data(model, population)?;
    // θ against the model's layout (#1614), as in `simulate_adaptive`; Ω / σ / Ω_IOV too (#1764).
    super::simulate::check_theta_length(model, &params.theta)?;
    super::check_param_shape(model, &super::ParamBlock::all_of(params))?;
    // An `observe` covariate absent from the data would silently read 0.0 and
    // drive the controller off a wrong signal (`central / WT` → central / 0 = inf).
    // Apply the same loud check fits use for model covariates (`check_covariates`),
    // through the same per-subject predicate (#2181).
    let missing: Vec<&str> = compiled
        .observe_covariates
        .iter()
        .filter(|name| !super::validation::population_carries(population, name))
        .map(|s| s.as_str())
        .collect();
    if !missing.is_empty() {
        let available = super::validation::available_covariate_columns(population);
        // The same cause as `ferx check`'s `E_MISSING_COVARIATE`, so the same code (#1774).
        return Err(crate::entry_refusals::observe_covariate_missing(format!(
            "[adaptive_dosing] `observe` references covariate(s) not found in data \
             (case-sensitive): {}. Available covariate columns: {}.",
            missing.join(", "),
            available
        ))
        .in_context("simulate_adaptive_from_spec"));
    }
    // A dose expression's covariate likewise (#944): it would read 0.0 and dose from it.
    // Reported for the first key that reads a missing one, listing that key's.
    let dose_covs = compiled.dose_exprs.covariates();
    if let Some(&(key, _)) =
        dose_covs.iter().find(|(_, name)| !super::validation::population_carries(population, name))
    {
        let missing: Vec<&str> = dose_covs
            .iter()
            .filter(|(k, name)| {
                *k == key && !super::validation::population_carries(population, name)
            })
            .map(|&(_, name)| name)
            .collect();
        let available = super::validation::available_covariate_columns(population);
        return Err(crate::entry_refusals::observe_covariate_missing(format!(
            "[adaptive_dosing] `{key}` references covariate(s) not found in data \
             (case-sensitive): {}. Available covariate columns: {}.",
            missing.join(", "),
            available
        ))
        .in_context("simulate_adaptive_from_spec"));
    }
    let ode = model
        .ode_spec
        .as_ref()
        .expect("compile_adaptive accepted the model, so it carries an ODE spec");
    // Pair the single `signal` monitor with its compiled `observe` expression (the
    // latent/`Ipred` case); under `Dv` `compiled.observe` is `None`, so the driver
    // reads the model's own output for that cmt — value and σ from one source.
    let monitors = vec![crate::sim::adaptive::AdaptiveMonitor {
        spec: &compiled.monitors[0],
        observe: compiled.observe.as_ref(),
        obs_scale: None,
    }];

    let exprs = &compiled.dose_exprs;
    // The plans whose smallest increase step the dose grid absorbs (#2810). An oracle
    // subject's plan is evaluated inside the run, once per replicate, hence the lock.
    let absorbed_store = std::sync::Mutex::new(Vec::<AbsorbedPlan>::new());
    let absorbed = &absorbed_store;
    let note_absorbed =
        move |subject: usize,
              replicate: Option<crate::sim::adaptive::ReplicateTag>,
              plan: &crate::sim::adaptive::SubjectDosePlan| {
            if let Some(found) = spec.absorbed_increase(plan) {
                absorbed
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(AbsorbedPlan { subject, replicate, found });
            }
        };
    let mut result = run_adaptive_population(
        model,
        ode,
        population,
        inputs,
        n_sim,
        &spec.at,
        &monitors,
        |supplied: &[Option<Vec<f64>>]| {
            let plans = resolve_dose_plans(model, population, params, spec, exprs, supplied)?;
            for (i, plan) in plans.iter().enumerate() {
                if let Some(plan) = plan {
                    note_absorbed(i, None, plan);
                }
            }
            let make = compiled.make_controller.as_ref();
            // Built for every run: `verify` is tested once, where the audit is called, so a
            // second gate here could not change which runs are audited. The plans are
            // shared, so a run's audit costs a reference count, not a copy of its plan.
            let plans: Vec<_> = plans.into_iter().map(|p| p.map(std::sync::Arc::new)).collect();
            Ok(move |i: usize, drawn: &DrawnValues<'_>| match &plans[i] {
                Some(plan) => {
                    Ok((make(plan), false, Some(DecisionAudit { spec, plan: plan.clone() })))
                }
                None => {
                    let plan =
                        oracle_dose_plan(model, &population.subjects[i], spec, exprs, drawn)?;
                    note_absorbed(i, Some(drawn.replicate), &plan);
                    let audit = DecisionAudit { spec, plan: std::sync::Arc::new(plan) };
                    Ok((make(&audit.plan), true, Some(audit)))
                }
            })
        },
        // The declarative block's optional therapeutic band feeds the
        // `pct_readings_in_window` metric (it never influences dosing).
        spec.target_window,
        // ...and the optional exposure band feeds `auc_target_attainment` (likewise
        // metrics-only); `Some` here is what turns on the window AUC.
        spec.auc_target,
        opts,
        AdaptiveEntry::Spec {
            route_cmt: match spec.route {
                crate::sim::adaptive::AdaptiveRoute::Bolus { cmt }
                | crate::sim::adaptive::AdaptiveRoute::Infuse { cmt, .. } => cmt,
            },
        },
        // `W_FREM_DRAWN_ETA` names only the covariates the model's own expressions do
        // not read (#2667 review r1 row 6b). For a column the PK reads directly the
        // clause "which these subjects' PK does not follow" would be false.
        // `referenced_covariates` is wider than the PK (error magnitudes, endpoint and
        // mixture expressions, level columns), so a covariate read only there is left
        // out too (review r2 N4): the warning stays silent rather than say something
        // false.
        &frem_only_dose_covariates(model, &dose_covs),
        spec.decision_covariates,
    )?;
    // Never silent (#944): the subjects dosed from their drawn values, counted once each.
    let mut oracle_ids: Vec<&str> =
        result.metrics.iter().filter(|m| m.dose_oracle).map(|m| m.subject.as_str()).collect();
    oracle_ids.sort_unstable();
    oracle_ids.dedup();
    if let Some(w) = dose_oracle_warning(exprs, oracle_ids.len(), population.subjects.len()) {
        result.warnings.push(w);
    }
    let absorbed_plans =
        absorbed_store.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
    // Under uncertainty every draw runs `n_sim` replicates, each `n_reps` times (#946).
    let n_replicates = n_sim * result.parameters.len().max(1) * opts.n_reps;
    if let Some(w) = absorbed_step_warning(spec, population, n_replicates, absorbed_plans) {
        result.warnings.push(w);
    }
    Ok(result)
}

/// C1 (#947) on one `(subject, replicate)` run: the decision audit of a declarative
/// controller, against `schedule`, the subject's decision times on the engine clock the
/// driver ran (`decisions_on_engine_clock`). `audit` is `None` for a closure controller,
/// which has no rules to replay, so the run passes unaudited.
pub(crate) fn audit_decisions(
    audit: Option<&DecisionAudit<'_>>, schedule: &[f64], decisions: &[DecisionLogEntry],
    ledger: &[DoseLedgerEntry], subject: &str, at: &str,
) -> Result<(), EngineError> {
    let Some(audit) = audit else { return Ok(()) };
    crate::sim::adaptive_audit::note_audited(subject);
    audit.check(schedule, decisions, ledger).map_err(|e| {
        EngineError::uncoded(format!("decision audit failed for subject '{subject}' ({at}): {e}"))
    })
}

/// The dose-expression covariates (key, name) that the model's own expressions do not
/// read (`referenced_covariates`): on a FREM model those reach a drawn subject's PK only
/// through its drawn covariate η.
fn frem_only_dose_covariates<'a>(
    model: &CompiledModel, dose_covariates: &[(&'a str, &'a str)],
) -> Vec<(&'a str, &'a str)> {
    dose_covariates
        .iter()
        .filter(|(_, name)| !model.referenced_covariates.iter().any(|r| r == name))
        .copied()
        .collect()
}
