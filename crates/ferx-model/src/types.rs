use nalgebra::{DMatrix, DVector};
use std::collections::HashMap;

// Re-export the milestone-2 sensitivity partials placeholder so
// `CompiledModel` can hold one and external callers (test fixtures and the
// `generate_data` data-generation binary) can construct an empty one. The
// inner `Expression` AST stays parser-private — only `IndivParamPartials::empty`
// and the `Debug`/`Clone` derives are reachable from outside the crate.
pub use crate::parser::model_parser::IndivParamPartials;
pub use crate::parser::model_parser::ThetaBlocks;

// A child module, so its exhaustive destructure of `DoseEvent` can name the
// private `cmt` field (#1685).
pub mod estimates_json;
pub mod population_fingerprint;
pub use population_fingerprint::subject_list_difference;
pub use population_fingerprint::Difference as PopulationDifference;
pub use population_fingerprint::PopulationFingerprint;
/// Which NCA-based starting-value strategy `inits_from_nca` should run.
///
/// User-facing names (fit option, CLI flag, R argument): `nca`, `nca_sweep`,
/// `nca_ebe`. A boolean `true` maps to [`NcaInit::Sweep`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NcaInit {
    /// Non-compartmental analysis arithmetic only (fastest).
    Nca,
    /// NCA, then an etas = 0 rRMSE grid sweep for parameters NCA can't estimate.
    #[default]
    Sweep,
    /// NCA, then an EBE-based (etas ≠ 0) rRMSE grid sweep; falls back to
    /// `Sweep` for ODE models.
    Ebe,
}

/// Everything the dataset reader reads a file with besides the model's endpoint
/// routing: the `[data]` column renames, the covariate declarations (or, without
/// them, the explicit covariate columns), the IOV column and the `[data_selection]`
/// clauses, the model file's merged with any a caller added (#1685).
///
/// A file entry point builds one, reads with it through `read_population_with`,
/// and records it on [`FitResult::reader_settings`], so the recorded settings are
/// the ones the data were read with by construction. `run_sir`, `run_covariance`
/// and `load_fit` re-read `fit.data_path` with them: a row filter the model file
/// does not state (a `fit_from_files` option, `ferx_fit(settings = list(ignore =
/// ...))` in R) is then applied again, where re-reading with the model file's
/// settings dropped it.
///
/// Build one with [`ReaderSettings::from_parsed`] and adjust its fields; it is
/// `#[non_exhaustive]`, so a struct literal outside ferx-core does not compile.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct ReaderSettings {
    /// `[data]` renames, `(model name, CSV column)`.
    #[serde(default)]
    pub column_map: Vec<(String, String)>,
    /// The `[covariates]` block. When `Some`, it decides which columns are read as
    /// covariates and `fallback_columns` is not read.
    #[serde(default)]
    pub covariate_decls: Option<Vec<CovariateDecl>>,
    /// Covariate columns for a model with no `[covariates]` block (the
    /// `covariate_columns` argument of `fit_from_files`);
    /// `None` auto-detects.
    #[serde(default)]
    pub fallback_columns: Option<Vec<String>>,
    /// The occasion column for an IOV model.
    #[serde(default)]
    pub iov_column: Option<String>,
    /// `[data_selection] ignore` clauses, OR'd.
    #[serde(default)]
    pub ignore_exprs: Vec<String>,
    /// `[data_selection] accept` clauses, AND'd.
    #[serde(default)]
    pub accept_exprs: Vec<String>,
    /// `[data_selection] ignore_subjects`.
    #[serde(default)]
    pub ignore_subjects: Vec<String>,
}

impl ReaderSettings {
    /// The settings a fit of the model file reads its data with: its `[data]`
    /// renames, `[covariates]`, `[fit_options] iov_column` and `[data_selection]`.
    pub fn from_parsed(parsed: &ParsedModel) -> Self {
        ReaderSettings {
            column_map: parsed.column_map.clone(),
            covariate_decls: parsed.covariate_decls.clone(),
            fallback_columns: None,
            iov_column: parsed.fit_options.iov_column.clone(),
            ignore_exprs: parsed.fit_options.ignore_exprs.clone(),
            accept_exprs: parsed.fit_options.accept_exprs.clone(),
            ignore_subjects: parsed.fit_options.ignore_subjects.clone(),
        }
    }
}

/// Whether `stage_idx` is the last *estimating* stage of `chain` — the single
/// stage that owns the covariance / SIR step. Running it on every stage is
/// wasteful and not expected (#615); only the final estimate needs SEs.
///
/// An evaluation-only IMP (`imp_eval_only`, NONMEM `IMP EONLY=1`) is a likelihood
/// evaluation, not an estimator, so trailing eval-only IMP stages cede the
/// covariance step to the preceding estimator. A default (estimating) IMP is a
/// real estimator that owns the step itself, so it must not be skipped. Split out
/// of `fit()` so the per-stage gating is unit-testable.
pub fn is_last_estimating_stage(
    chain: &[EstimationMethod], stage_idx: usize, eval_only: &[EstimationMethod],
) -> bool {
    let is_last = stage_idx + 1 == chain.len();
    // Every remaining stage is a pure evaluator, so *this* one is the last that estimates.
    // `eval_only` is the set of methods running in evaluation-only mode for this fit —
    // `imp` under `imp_eval_only`, `laplace` under `agq_eval_only`. An empty slice means
    // nothing is an evaluator, so only the literal last stage qualifies.
    let trailing_all_eval_only = !chain[stage_idx + 1..].is_empty()
        && chain[stage_idx + 1..].iter().all(|m| eval_only.contains(m));
    is_last || trailing_all_eval_only
}

impl BicInputs {
    /// Total free parameters in the tally; equals `FitResult::n_parameters`
    /// for a result produced by `fit()`.
    pub fn n_free(&self) -> usize {
        self.theta_random + self.theta_fixed + self.omega + self.kappa + self.sigma
    }

    /// Free parameters penalised on `ln(n_subjects)` by the mixed BIC.
    pub fn n_random_class(&self) -> usize {
        self.theta_random + self.omega + self.kappa + if self.sigma_random { self.sigma } else { 0 }
    }

    /// Free parameters penalised on `ln(n_obs)` by the mixed BIC.
    pub fn n_fixed_class(&self) -> usize {
        self.theta_fixed + if self.sigma_random { 0 } else { self.sigma }
    }
}

#[cfg(any(test, feature = "test-support"))]
pub use population_fingerprint::SCHEME as POPULATION_FINGERPRINT_SCHEME;

/// How a dose's infusion `rate`/`duration` are determined.
///
/// NONMEM overloads the `RATE` column with negative codes that make the
/// infusion **parameter-driven** rather than data-driven (see
/// [`crate::io`] data-format docs):
///   - `RATE = -2` → the infusion *duration* is the model parameter `D{cmt}`
///     ([`RateMode::ModeledDuration`]); the rate is then `amt / duration`.
///   - `RATE = -1` → the infusion *rate* is the model parameter `R{cmt}`
///     ([`RateMode::ModeledRate`]); the duration is then `amt / rate`.
///
/// The modeled values are not known at parse/read time (they depend on the
/// per-iteration `theta`/`eta`/covariates), so a coded dose stores its mode
/// here and is resolved to a concrete ([`RateMode::Fixed`]) dose per iteration
/// by `DoseEvent::resolve_rate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RateMode {
    /// `RATE ≥ 0`: `rate`/`duration` are the literal stored values. The default
    /// keeps every existing `DoseEvent` construction (and serialized data)
    /// behaving exactly as before.
    #[default]
    Fixed,
    /// `RATE = -2`: infusion duration is the modeled parameter `D{cmt}` resolved
    /// from the dose compartment via the model's `DoseAttrMap`.
    ModeledDuration,
    /// `RATE = -1`: infusion *rate* is the modeled parameter `R{cmt}` resolved
    /// from the dose compartment via the model's `DoseAttrMap`. The duration is
    /// then `amt / rate` (the NONMEM-faithful mirror of [`Self::ModeledDuration`]).
    ModeledRate,
}

/// How an infusion's `(rate, duration)` was *specified*, which fixes how
/// bioavailability `F` reshapes it (NONMEM convention; issue #419).
///
/// `F` always delivers the same total exposure `F·amt`, but for `F ≠ 1` it keeps
/// one of `(rate, duration)` fixed and scales the other:
///   - [`Self::RateDefined`] (`RATE>0` data **and** `RATE=-1` → `R{cmt}`): hold
///     the rate, scale the duration to `F·amt/rate`.
///   - [`Self::DurationDefined`] (`RATE=-2` → `D{cmt}`): hold the duration, scale
///     the rate to `F·amt/duration` (ferx's original behaviour for every infusion,
///     correct only for this case).
///
/// Unlike [`RateMode`], this tag is **persistent** — it is *not* consumed by
/// `DoseEvent::resolve_rate` (which collapses the mode to [`RateMode::Fixed`]),
/// because the `F` rule is applied downstream, after resolution. It is the single
/// piece of state that lets `DoseEvent::bioavailable_infusion` stay the one
/// source of truth across every prediction path. Only meaningful for infusions; a
/// bolus never reads it. Defaults to [`Self::RateDefined`] — the NONMEM default and
/// the correct value for every `RATE>0` dose and every synthetic infusion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InfusionDef {
    /// Rate-specified: `RATE>0` (data) and `RATE=-1` (`R{cmt}`). `F` scales the
    /// duration.
    #[default]
    RateDefined,
    /// Duration-specified: `RATE=-2` (`D{cmt}`). `F` scales the rate.
    DurationDefined,
}

/// Clamp `x` to a lower `floor`: returns `x` when `x > floor`, otherwise `floor`.
///
/// The single home for the "pull a transient mid-fit excursion back off the
/// domain wall" clamp shared by `DoseEvent::DURATION_FLOOR` (modeled infusion
/// duration `D ≤ 0`) and `crate::pk::absorption::PreparedInputRate::MIN_PARAM`
/// (transit `mtt`, inverse-Gaussian `mat`/`cv2` ≤ 0). Both keep a downstream `amt/D` /
/// `ktr.ln()` finite at the wall so the optimiser can climb back to the interior
/// without perturbing a converged (interior) fit. Centralising it keeps the
/// `NaN`-falls-to-floor subtlety in one place — every `>` is false for `NaN`, so
/// a `NaN` input also returns `floor`. The explicit comparison (not `f64::max`)
/// is what makes the `NaN`-to-`floor` behaviour deliberate rather than incidental.
///
/// **A caller that must not treat a non-finite input as a small positive one
/// tests for that first** — see `DoseEvent::resolve_rate`, which repels the
/// subject instead (#1284). The clamp answers "`x` is on the wrong side of the
/// wall, pull it back"; `NaN` is not a side.
#[inline]
pub fn clamp_above_floor(x: f64, floor: f64) -> f64 {
    if x > floor {
        x
    } else {
        floor
    }
}

/// A single dose event (bolus, infusion, or oral)
#[derive(Clone)]
pub struct DoseEvent {
    pub time: f64,
    pub amt: f64,
    /// 1-based target compartment as authored (`CMT`), with `CMT=0` meaning
    /// NONMEM's *default dose compartment* (compartment 1). **Private on purpose**
    /// (#912): read it through [`Self::cmt_idx`] (0-based state index),
    /// [`Self::cmt_1based`] (1-based compartment, `0`→`1`), or [`Self::cmt_raw`]
    /// (the literal authored value). Keeping the field private is what makes the
    /// recurring `cmt - 1` underflow bug (#899) unrepresentable at the call site —
    /// a bare `- 1` cannot be written against it.
    pub(crate) cmt: usize,
    pub rate: f64,
    pub duration: f64,
    pub ss: bool,
    pub ii: f64,
    /// How `rate`/`duration` are determined. [`RateMode::Fixed`] for ordinary
    /// (data-driven) doses; a modeled variant for a NONMEM coded `RATE`, which
    /// is resolved per iteration by `Self::resolve_rate`.
    pub rate_mode: RateMode,
    /// How this infusion was *specified*, which fixes how bioavailability `F`
    /// reshapes it (see [`InfusionDef`] and `Self::bioavailable_infusion`, #419).
    /// Persistent across `Self::resolve_rate`. Only read for infusions.
    pub infusion_def: InfusionDef,
    /// Whether this dose came from an `EVID=4` row (reset + dose). The reader stores such
    /// a row twice — here and as a `Subject::reset_times` entry at the same time — and this
    /// is what tells it apart from a separate `EVID=3` row co-timed with a dose, which the
    /// engines treat identically but which is a second data record (#2104's warning counts
    /// records). Crate-private, like `cmt`, so it widens no public API.
    pub(crate) evid4: bool,
    /// `Some` for a dose an `ADDL` cell implies rather than a dose record (#1909), which
    /// NONMEM gives no `$PK` call of its own; see [`ImpliedDose`]. Set only by the reader,
    /// so a dose built in memory is a record, as before. Crate-private, like `evid4`.
    pub(crate) implied: Option<ImpliedDose>,
    /// The time this dose's input stops because its compartment was turned off (#2732),
    /// `+∞` when it never does: the first `EVID=2`, `CMT=-N` row on its compartment after
    /// its record, or after its parent's for an `ADDL`-implied dose. NONMEM cancels the
    /// input whatever stage it has reached, measured in `nonmem_anchor/cmt_toggle.ctl`: an
    /// infusion stops and does not resume when the compartment comes back, a lagged dose
    /// still in flight never lands, and the rest of an `ADDL` train never arrives. Read
    /// through `ode::predictions::ResetGate`. `+∞` on every stored subject: only the copy a
    /// state walk takes from `Subject::with_cmt_cutoffs` carries a finite one, derived from
    /// `Subject::cmt_toggles`, so no edit to those rows can leave it stale. Crate-private,
    /// like `evid4`.
    pub(crate) off_at: f64,
}

/// One compartment on/off record (#2732): an `EVID=2` row with `CMT=N` (on) or `CMT=-N`
/// (off) on a subject that turns a compartment off somewhere.
///
/// Off zeroes the amount and holds it at zero: the state's own `d/dt` is discarded, so
/// mass flowing in is lost, and any term reading the state sees zero. On restarts it from
/// zero, without re-applying `init(...)`. A dose arrival also turns its compartment on,
/// and a reset turns every compartment on.
///
/// A subject built in memory fills this and `Subject::pk_only_times` and nothing else: what
/// the row does to dose input is derived from them. It has no file order, so records at the
/// row's exact time take the engines' order, `Reset < Dose < PkOnly < Obs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CmtToggle {
    /// Index into `Subject::pk_only_times` of the row. The row is an ordinary record,
    /// so it takes its time, and its place among co-timed records, from there.
    pub pk_only: usize,
    /// 0-based state index.
    pub state: usize,
    /// `true` for on, `false` for off.
    pub on: bool,
}

/// The time each dose's input stops: the first off row on its compartment at or after its
/// record, or after its parent's for an `ADDL`-implied dose, since the train was scheduled
/// there. `+∞` when no off row follows. The one rule for `DoseEvent::off_at` (#2732).
///
/// "At" is the engines' order: a dose sorts ahead of a co-timed row, so the row stops it. The
/// reader leaves no such tie, having put the two a ULP apart in file order.
pub fn cmt_off_times(
    doses: &[DoseEvent], toggles: &[CmtToggle], pk_only_times: &[f64],
) -> Vec<f64> {
    doses
        .iter()
        .map(|d| {
            let record = d.implied.map_or(d.time, |i| doses[i.parent].time);
            cmt_off_time(record, d.cmt_idx(), toggles, pk_only_times, CoTimedOff::Stops)
        })
        .collect()
}

/// How an off row at exactly a dose's record time counts in [`cmt_off_time`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoTimedOff {
    /// The engines' order for a data record: the dose sorts ahead of the row, so the row
    /// stops it ([`cmt_off_times`]).
    Stops,
    /// A dose an adaptive controller decided (#2753). The decision sees the state after
    /// every on/off row at its time, so its dose is a record after the row, as the reader
    /// orders a dose row listed after it: the row does not stop it.
    After,
}

/// The time the input of a dose recorded at `record` into state `cmt_idx` stops: the first
/// off row on that compartment at or after the record (strictly after, under
/// [`CoTimedOff::After`]), `+∞` when none follows. The one rule for `DoseEvent::off_at`,
/// shared by [`cmt_off_times`] and the adaptive driver's controller doses.
pub fn cmt_off_time(
    record: f64, cmt_idx: usize, toggles: &[CmtToggle], pk_only_times: &[f64], cotimed: CoTimedOff,
) -> f64 {
    toggles
        .iter()
        .filter(|c| !c.on && c.state == cmt_idx)
        .filter_map(|c| pk_only_times.get(c.pk_only).copied())
        .filter(|&t| match cotimed {
            CoTimedOff::Stops => t >= record,
            CoTimedOff::After => t > record,
        })
        .fold(f64::INFINITY, f64::min)
}

/// Which records parameterise an `ADDL`-implied dose (#1909). NONMEM evaluates `$PK` only
/// at event records, and an implied dose is not one. Measured against NONMEM 7.5.1
/// (`nonmem_anchor/addl_*`), it takes its lag (the compartment's and, since #2367, a
/// route's own) from the dose row whose `ADDL` implies it, and everything else — `F`, the disposition the interval ending at it runs under, and
/// the `TIME` and `OCC` `$PK` sees — from the **governing** record, the first record at
/// or after the dose in (`TIME`, file order). The reader stores the governing record's
/// covariates and `OCC` in the dose's own `Subject::dose_covariates` /
/// `Subject::dose_occasions` entries, and the fields here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpliedDose {
    /// Index in `Subject::doses` of the explicit dose whose `ADDL` implies this one. It
    /// sorts earlier, since `II > 0`.
    pub parent: usize,
    /// The `TIME` as written of the governing record.
    pub param_time: f64,
    /// The engine time of the governing record as the subject holds it — after the reader's
    /// one-ULP record-order moves (#614, #1810) — or the parent's when nothing governs the
    /// dose. The adaptive path picks the dose's occasion (decision window) here, as the
    /// static path takes the governing record's `OCC` (#2371).
    pub gov_time: f64,
}

/// The derived rendering minus `evid4` and `implied`: ferx-search's journal hashes
/// `{doses:?}` into its data fingerprint, and printing either would move every such digest
/// and refuse every resume. `evid4` labels a record for a warning without changing what
/// any fit sees. `implied` is derived from the same file, so it names no change of data.
impl std::fmt::Debug for DoseEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DoseEvent")
            .field("time", &self.time)
            .field("amt", &self.amt)
            .field("cmt", &self.cmt)
            .field("rate", &self.rate)
            .field("duration", &self.duration)
            .field("ss", &self.ss)
            .field("ii", &self.ii)
            .field("rate_mode", &self.rate_mode)
            .field("infusion_def", &self.infusion_def)
            .finish()
    }
}

impl DoseEvent {
    pub fn new(time: f64, amt: f64, cmt: usize, rate: f64, ss: bool, ii: f64) -> Self {
        let duration = if rate > 0.0 { amt / rate } else { 0.0 };
        Self {
            time,
            amt,
            cmt,
            rate,
            duration,
            ss,
            ii,
            rate_mode: RateMode::Fixed,
            // A data-driven dose is rate-specified (`RATE>0`); a bolus never reads
            // this. Either way `RateDefined` is the correct default (#419).
            infusion_def: InfusionDef::RateDefined,
            evid4: false,
            implied: None,
            off_at: f64::INFINITY,
        }
    }

    /// Construct a dose whose infusion `rate`/`duration` are *modeled* (a NONMEM
    /// coded `RATE`). The concrete `rate`/`duration` are unknown until the
    /// per-iteration parameters are available, so they are left at `0.0` and
    /// filled in by `Self::resolve_rate`; until then [`Self::is_infusion`]
    /// still reports `true` from the mode.
    pub fn modeled(time: f64, amt: f64, cmt: usize, ss: bool, ii: f64, mode: RateMode) -> Self {
        // The definition tag mirrors the coded mode and persists past
        // `resolve_rate` (which clears `rate_mode` to `Fixed`): `RATE=-1`/`R{cmt}`
        // is rate-specified, `RATE=-2`/`D{cmt}` is duration-specified (#419).
        let infusion_def = match mode {
            RateMode::ModeledDuration => InfusionDef::DurationDefined,
            RateMode::Fixed | RateMode::ModeledRate => InfusionDef::RateDefined,
        };
        Self {
            time,
            amt,
            cmt,
            rate: 0.0,
            duration: 0.0,
            ss,
            ii,
            rate_mode: mode,
            infusion_def,
            evid4: false,
            implied: None,
            off_at: f64::INFINITY,
        }
    }

    /// Domain floor for a modeled infusion `duration` when clamping a transient
    /// mid-fit excursion (see [`Self::resolve_rate`]). Mirrors
    /// [`crate::pk::absorption::PreparedInputRate::MIN_PARAM`]: far below any
    /// realistic duration, so it never perturbs a converged fit — it only keeps
    /// a transient `D ≤ 0` from turning `amt / D` into a non-finite rate. A
    /// **non-finite** `D` is not clamped here — it repels the subject
    /// ([`Self::non_finite`], #1284).
    pub(crate) const DURATION_FLOOR: f64 = 1e-8;

    /// Domain floor for a modeled infusion `rate` (`RATE = -1` → `R{cmt}`), the
    /// mirror of [`Self::DURATION_FLOOR`]. A transient `R ≤ 0` mid-search would
    /// otherwise make `amt / R` (the implied duration) non-finite; clamping `R`
    /// to this floor keeps it finite (delivering the dose over a very long
    /// duration) without perturbing a converged fit, whose optimum is interior.
    /// A **non-finite** `R` is not clamped here — it repels the subject
    /// ([`Self::non_finite`], #1284).
    pub(crate) const RATE_FLOOR: f64 = 1e-8;

    /// The resolved dose for a modeled `D{n}` / `R{n}` that came back
    /// **non-finite** — the out-of-domain outcome, not a clamped one (#1284).
    ///
    /// Every field the engines derive a number from is `NaN`, **including
    /// `time`**, and the `time` is the operative one. The `(rate, duration)`
    /// pair alone cannot carry non-finiteness past
    /// [`crate::dosing::is_real_infusion`]: that predicate requires
    /// `rate > 0 && duration > 0 && duration.is_finite()`, and no assignment to
    /// the pair satisfies it while being non-finite — a `NaN` rate already fails
    /// [`Self::is_infusion`]'s `rate > 0.0`. So the dose falls to the **bolus**
    /// branch, which reads only `amt`, and the whole excursion is served as a
    /// finite instantaneous bolus: measured 2.03× high at one elimination
    /// half-time on a 1-cpt model, with no diagnostic on any channel.
    ///
    /// A `NaN` `time` instead lands where every engine already looks. It is the
    /// same shape a `NaN` `ALAG` produces (`dose.time + lag`), so the #1189
    /// machinery absorbs it unchanged: each walk pushes `d.time` onto its
    /// timeline, [`crate::ode::predictions::times_have_non_finite`] /
    /// `EventSchedule::non_finite_event_time` sees it, and the subject comes
    /// back `NaN` — which the estimation guards already read as a diverged solve
    /// and the optimizer as a wall. One repulsion channel for every non-finite
    /// dose attribute, rather than a second one threaded through four walks.
    ///
    /// The two **superposition** walks build no timeline, so they carry the same
    /// predicate spelled for them, once, in
    /// [`crate::pk::superposition_arrival_non_finite`] — read by the value twin
    /// (`predict_concentration`) and the state twin (`analytical_state_at_times`)
    /// alike. Guarding only the first is what let a repelled subject still report
    /// a drug-free compartment amount (#1399 review).
    ///
    /// `amt`, `cmt`, `ss` and `ii` are kept: nothing derives a *time* from them,
    /// and preserving them keeps the event recognisable in a debug dump.
    fn non_finite(&self) -> DoseEvent {
        DoseEvent {
            time: f64::NAN,
            rate: f64::NAN,
            duration: f64::NAN,
            rate_mode: RateMode::Fixed,
            ..self.clone()
        }
    }

    /// Resolve a modeled-`RATE` dose into a concrete ([`RateMode::Fixed`]) dose
    /// for this iteration's per-dose `PkParams` (`params` = `PkParams::values`).
    ///
    /// **Single source of truth** for the modeled-`RATE` rule. Every prediction
    /// entrypoint maps its doses through this *before* integrating, so all
    /// downstream machinery (ODE forcing, SS equilibration, the break-time
    /// timeline) sees only a concrete `rate`/`duration` and a new dose-application
    /// path cannot silently diverge — the recurring failure mode that F (#327),
    /// lag (#369), and duration/rate (#324) each had to thread through every path.
    ///
    /// It is **`F`-agnostic**: it derives `(rate, duration)` from the *raw*
    /// `amt`, leaving bioavailability to the existing per-compartment `F`
    /// machinery downstream (so `F` is applied exactly once — `F·amt` delivered
    /// over `D`, matching NONMEM's `F·RATE` for an infusion).
    ///
    /// f64-only / FD-only by construction. The ODE engine has no analytic-
    /// sensitivity path, and the analytical engine routes any subject with a modeled dose to FD
    /// (see `resolve_gradient_method`, #394) precisely because resolving a duration
    /// or rate here would drop its `∂/∂η`, so no `Dual` twin is ever needed. A
    /// transient `D ≤ 0` is clamped to [`Self::DURATION_FLOOR`]; a transient
    /// `R ≤ 0` to [`Self::RATE_FLOOR`]. A **non-finite** `D`/`R` is a different
    /// case and gets a different answer — [`Self::non_finite`] (#1284), not the
    /// floor.
    pub(crate) fn resolve_rate(&self, attr_map: &DoseAttrMap, params: &[f64]) -> DoseEvent {
        match self.rate_mode {
            RateMode::Fixed => self.clone(),
            RateMode::ModeledDuration => {
                // The slot's existence is an invariant enforced by
                // `check_model_data` (a `RATE=-2` dose with no matching `D{cmt}`
                // is rejected before any prediction runs).
                let slot = attr_map
                    .indexed_slot(DoseAttr::Duration, self.cmt)
                    .expect("modeled-duration dose slot validated by check_model_data");
                let d_raw = params.get(slot).copied().unwrap_or(0.0);
                if !d_raw.is_finite() {
                    return self.non_finite();
                }
                let duration = clamp_above_floor(d_raw, Self::DURATION_FLOOR);
                DoseEvent {
                    rate: self.amt / duration,
                    duration,
                    rate_mode: RateMode::Fixed,
                    ..self.clone()
                }
            }
            RateMode::ModeledRate => {
                // Mirror of `ModeledDuration`: the `R{cmt}` slot's existence is an
                // invariant enforced by `check_model_data` (a `RATE=-1` dose with
                // no matching `R{cmt}` is rejected before any prediction runs).
                let slot = attr_map
                    .indexed_slot(DoseAttr::Rate, self.cmt)
                    .expect("modeled-rate dose slot validated by check_model_data");
                let r_raw = params.get(slot).copied().unwrap_or(0.0);
                if !r_raw.is_finite() {
                    return self.non_finite();
                }
                let rate = clamp_above_floor(r_raw, Self::RATE_FLOOR);
                DoseEvent {
                    rate,
                    duration: self.amt / rate,
                    rate_mode: RateMode::Fixed,
                    ..self.clone()
                }
            }
        }
    }

    pub fn is_infusion(&self) -> bool {
        // A modeled-duration dose is an infusion even before `resolve_rate` fills
        // in the concrete `rate` (which is `0.0` until then).
        self.rate > 0.0 || !self.is_fixed()
    }

    /// 0-based state-vector index for this dose's target compartment.
    ///
    /// `CMT` is 1-based, and `CMT=0` is NONMEM's *default dose compartment* —
    /// compartment 1 — so both `CMT=0` and `CMT=1` map to index `0` (#899, #912).
    /// This is the single named home for the `cmt → state index` conversion:
    /// before it, ~a dozen sites open-coded `cmt - 1` (which underflows on
    /// `CMT=0`), `cmt.saturating_sub(1)`, or `if cmt >= 1 { cmt - 1 }` (which
    /// silently drops `CMT=0`), and they disagreed — the four-behaviour bug #899
    /// set out to remove. Index a state vector, or match a 0-based
    /// `InputRateForcing::cmt`, through this — never a bare `- 1`.
    #[inline]
    pub fn cmt_idx(&self) -> usize {
        self.cmt.saturating_sub(1)
    }

    /// 1-based target compartment with `CMT=0` resolved to compartment 1 (#899).
    ///
    /// The 1-based complement of [`Self::cmt_idx`], for comparing against a
    /// 1-based compartment number or a set of them (`f.cmt + 1`, `ALAG{n}`'s
    /// index). `CMT=0` and `CMT=1` both return `1`. Use this — not the raw
    /// `self.cmt` — whenever a `CMT=0` dose must be treated as compartment 1,
    /// otherwise the default dose compartment silently misses the lookup.
    #[inline]
    pub fn cmt_1based(&self) -> usize {
        self.cmt.max(1)
    }

    /// Write `CMT=0` as the compartment 1 it means. For a dose rewritten into an infusion
    /// ([`crate::dosing::lower_zero_order_ss`]): a `CMT=0` infusion has no rate channel, so the
    /// lowered dose names its compartment.
    pub(crate) fn resolve_default_cmt(&mut self) {
        self.cmt = self.cmt.max(1);
    }

    /// The literal authored `CMT`, `0` included — the escape hatch for the few
    /// sites that need the raw value rather than a resolved index: detecting a
    /// `CMT=0` dose (`d.cmt_raw() == 0`), echoing it in a diagnostic, or passing
    /// it to a callee that performs its own `0`→`1` mapping (e.g.
    /// [`DoseAttrMap::indexed_slot`], which does `cmt.max(1)` internally). Prefer
    /// [`Self::cmt_idx`] or [`Self::cmt_1based`]; reach for this only when the
    /// *unresolved* value is what you actually mean.
    ///
    /// `pub(crate)` on purpose (#912 review): the raw value is the one that can be
    /// mis-decremented (`cmt_raw() - 1` re-opens the underflow the private field
    /// closes), so it is kept off the public surface where adversarial review does
    /// not reach. The public read API is the two *resolved* accessors above.
    #[inline]
    pub(crate) fn cmt_raw(&self) -> usize {
        self.cmt
    }

    /// True when this dose's `rate`/`duration` are concrete (data-driven), i.e.
    /// [`RateMode::Fixed`] — either an ordinary dose or one already passed through
    /// `Self::resolve_rate`. False for a still-modeled NONMEM coded `RATE`.
    ///
    /// **Single source of truth** for "is this dose resolved?". Every prediction
    /// path that snapshots `rate`/`duration` (the ODE resolve shadows, and the
    /// analytical / AD tripwires) tests this rather than re-spelling the
    /// `matches!(rate_mode, Fixed)` predicate, so the second modeled variant
    /// (`RATE=-1` → `Rn`, #324) changed "resolved" in exactly one place instead
    /// of across every dose-application site.
    pub fn is_fixed(&self) -> bool {
        matches!(self.rate_mode, RateMode::Fixed)
    }

    /// Bioavailable `(rate, duration)` for this **resolved** infusion under
    /// bioavailability `f_bio` (issue #419).
    ///
    /// **Single source of truth** for the mode-aware `F`-on-infusion rule. NONMEM
    /// keeps the *specified* quantity and scales the other so total exposure is
    /// `F·amt` either way:
    ///   - [`InfusionDef::RateDefined`] (`RATE>0`, `RATE=-1`): `(rate, F·duration)`.
    ///   - [`InfusionDef::DurationDefined`] (`RATE=-2`): `(F·rate, duration)`.
    ///
    /// Every prediction path derives its infusion `F` handling from this: the
    /// injected/closed-form rate is the returned `rate`, and the infusion window /
    /// break-time end is the returned `duration`. A bolus scales its amount instead
    /// (`F·amt`, [`Self::with_bioavailability`]); the oral depot bakes `F`
    /// in (so the analytical path passes the `1.0` branch of `route_f_scale`). The
    /// analytic-sensitivity engine (`sens/`) applies `F` as a `route_f_scale`
    /// post-multiply, so it declines a rate-defined infusion under `F ≠ 1` (which
    /// reshapes rather than scales) to the FD gradient. At `F = 1` both arms are
    /// the no-op identity, so every infusion is unchanged.
    pub(crate) fn bioavailable_infusion(&self, f_bio: f64) -> (f64, f64) {
        match self.infusion_def {
            InfusionDef::RateDefined => (self.rate, f_bio * self.duration),
            InfusionDef::DurationDefined => (f_bio * self.rate, self.duration),
        }
    }

    /// A clone of this infusion with `rate`/`duration` replaced by the
    /// bioavailable pair from [`Self::bioavailable_infusion`]. Lets the analytical
    /// superposition closed forms (which read `dose.rate`/`dose.duration`) consume
    /// the `F`-reshaped infusion without an extra post-multiply (#419).
    pub(crate) fn with_bioavailable_infusion(&self, f_bio: f64) -> DoseEvent {
        let (rate, duration) = self.bioavailable_infusion(f_bio);
        DoseEvent { rate, duration, ..self.clone() }
    }

    /// This dose with its bioavailability `f_bio` applied once, up front: an infusion
    /// reshaped ([`Self::with_bioavailable_infusion`], #419), a bolus's amount scaled to
    /// `F · amt`. `f_bio` is the dose's own compartment's (`DoseAttrMap::f_bio_for_dose`:
    /// the bare `F` is compartment 1's, NONMEM's `F1`, #327, #3620). What the event walk
    /// injects, so no site of the walk applies `F` again. The superposition closed forms
    /// apply the same two rules (`route_f_scale`, the oral `*_oral_f` forms, and
    /// [`Self::with_bioavailable_infusion`]); the sensitivity walk scales each dose by its
    /// own `F` dual. A change to either rule must be mirrored in those sites.
    pub(crate) fn with_bioavailability(&self, f_bio: f64) -> DoseEvent {
        if self.is_infusion() {
            self.with_bioavailable_infusion(f_bio)
        } else {
            DoseEvent { amt: f_bio * self.amt, ..self.clone() }
        }
    }

    /// The infusions one steady-state cycle of this dose replays, at the cycle origin with
    /// `ss`/`ii` cleared: the newest pulse over `[0, r)` and, when the pulses overlap
    /// (`T_inf > II`), the `m` earlier ones that run through the whole cycle as one window of
    /// rate `m·rate` (`crate::dosing::ss_overlap_split_g`). Preserves the
    /// bioavailability-reshaped `(rate, duration)` this dose already carries — unlike
    /// [`Self::new`], which would recompute `duration = amt/rate` and drop `F` (#419). Lives
    /// here because it constructs a `DoseEvent` by functional update, which the private `cmt`
    /// field forbids outside this module (#912).
    pub(crate) fn ss_cycle_doses(&self) -> Vec<DoseEvent> {
        let (m, r) = crate::dosing::ss_overlap_split_g(self.duration, self.ii);
        let at = |rate: f64, duration: f64| DoseEvent {
            time: 0.0,
            ss: false,
            ii: 0.0,
            rate,
            duration,
            ..self.clone()
        };
        let mut out = vec![at(self.rate, r)];
        if m > 0 {
            out.push(at(m as f64 * self.rate, self.ii));
        }
        out
    }
}

/// Fixed-layout PK parameters — replaces HashMap<String, f64> for AD compatibility.
///
/// Index convention:
///   0: CL      (clearance)
///   1: V       (volume, or V1 for 2-cmt)
///   2: Q/Q2    (intercompartmental clearance, central ↔ peripheral 1; 2-cmt and 3-cmt)
///   3: V2      (peripheral volume 1; 2-cmt and 3-cmt)
///   4: KA      (absorption rate constant, oral only)
///   5: F       (bioavailability, default 1.0)
///   6: Q3      (intercompartmental clearance, 3-cmt: central ↔ peripheral 2)
///   7: V3      (peripheral volume 2, 3-cmt only)
///   8: LAGTIME (dose/absorption lagtime, default 0.0; equivalent to NONMEM ALAG)
///
/// Slots 0–8 are the named PK parameters above. Slots 9–12 hold the analytic
/// transit / inverse-Gaussian parameters (`PK_IDX_N`, `PK_IDX_MTT`,
/// `PK_IDX_MAT`, `PK_IDX_CV2`); for an ODE model they, like every higher slot,
/// are spare capacity for additional "structural" parameters (rate constants,
/// Emax/EC50, baselines, …). `ode_param_slots` routes any name
/// `PkParams::name_to_index` recognises to its fixed slot and structural names
/// to the lowest remaining free slots, while keeping slots
/// `PK_IDX_F` and `PK_IDX_LAGTIME` reserved so an undeclared F/lagtime keeps its
/// default rather than being aliased by a structural parameter (issue #122).
/// The headroom here therefore bounds how many structural parameters an ODE
/// model can declare.
///
/// This must be a compile-time constant because the hand-rolled `Dual2`
/// analytic sensitivities (`src/sens/provider.rs`) build stack arrays
/// `[Dual2<M>; MAX_PK_PARAMS]` inside the per-observation loop, and Rust
/// array lengths must be known at compile time (a `Vec` there would mean a
/// heap allocation per observation on the FOCE/FOCEI hot path). The cost of
/// a larger ceiling is stack, on two fronts: `PkParams` holds
/// `MAX_PK_PARAMS * 8` bytes (~1 KB at 128, negligible), but the `Dual2`
/// arrays scale with both the slot count and the dual width `M` (capped at
/// `MAX_SCALE_AXES = 16`) — up to ~279 KB per array at the current ceiling,
/// constructed per observation on rayon worker threads (~2 MB stacks). See
/// `tests/large_ode_slot_headroom.rs` for the stack-safety smoke tests.
pub const MAX_PK_PARAMS: usize = 128;

/// The `ext_params` slot the `[odes]` right-hand side reads the clock offset of the current
/// reset period from: engine time minus the written `TIME` (#1978). The RHS seeds `TIME`/`T`
/// as `t − offset`. `0.0` for a subject without a reset that restarts `TIME`, where the
/// engine clock is the written clock.
pub const TIME_OFFSET_SLOT: usize = MAX_PK_PARAMS + 2;

/// The length of the extended parameter buffer the `[odes]` right-hand side reads: the PK
/// slots, then the `TAFD` and `TAD` anchors, then [`TIME_OFFSET_SLOT`].
pub const EXT_PARAMS_LEN: usize = MAX_PK_PARAMS + 3;

pub const PK_IDX_CL: usize = 0;
pub const PK_IDX_V: usize = 1;
pub const PK_IDX_Q: usize = 2;
pub const PK_IDX_V2: usize = 3;
pub const PK_IDX_KA: usize = 4;
pub const PK_IDX_F: usize = 5;
pub const PK_IDX_Q3: usize = 6;
pub const PK_IDX_V3: usize = 7;
pub const PK_IDX_LAGTIME: usize = 8;
/// Transit-compartment count `n` (Savic continuous-N) for the analytic
/// `one_cpt_transit` absorption model (#386). Lives in the spare slot region
/// (≥9); only that model reads it, so it does not shrink ODE structural headroom.
pub const PK_IDX_N: usize = 9;
/// Mean transit time `mtt` for the analytic `one_cpt_transit` model (#386).
pub const PK_IDX_MTT: usize = 10;
/// Mean absorption time `mat` (`μ`) for the analytic `one_cpt_ig` inverse-Gaussian
/// absorption model (#790). Spare-region slot (≥9), read only by the IG models.
pub const PK_IDX_MAT: usize = 11;
/// Relative dispersion `cv2` (`CV²`) of the inverse-Gaussian absorption-time
/// distribution for the analytic `one_cpt_ig` model (#790); shape `λ = mat/cv2`.
pub const PK_IDX_CV2: usize = 12;

/// The engine-reserved PK slots: bioavailability (`F`) and absorption lag
/// (`lagtime`). `ode_param_slots` keeps these free for an undeclared F/lagtime
/// (issue #122), both the analytical and ODE engines apply them to the dose
/// itself rather than the RHS, and the "computed but never used" census exempts
/// parameters routed here. Single source of truth so those sites can't drift.
pub const RESERVED_PK_SLOTS: [usize; 2] = [PK_IDX_F, PK_IDX_LAGTIME];

/// When the engine consumes a dose attribute, and therefore whether a model that
/// *also* reads the same individual parameter can be diagnosed without a dataset
/// in hand. See [`DoseAttrConsumption::of`] and issue #993.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DoseAttrConsumption {
    /// Applied to **every** dose that reaches the compartment, whatever the dataset
    /// says: bioavailability (`F`, `F{n}`) scales the amount, absorption lag
    /// (`LAGTIME`/`ALAG`, `ALAG{n}`/`LAGTIME{n}`) shifts the event time. A model
    /// that also reads such a parameter on the prediction path applies it twice for
    /// any dosed subject, so the parser can reject it outright.
    EveryDose,
    /// Consulted only when a dose carries a **coded `RATE`** — `D{n}` on `RATE=-2`
    /// (modeled duration), `R{n}` on `RATE=-1` (modeled rate). On an ordinary
    /// dataset the parameter is inert, so `R1` as a plain rate constant is a
    /// perfectly correct model; the collision can only be judged with the data, in
    /// `crate::model_checks::check_modeled_dose_rates`.
    CodedRateOnly,
}

impl DoseAttrConsumption {
    /// The dose-attribute meaning an `[individual_parameters]` name carries on an
    /// ODE model, or `None` for an ordinary parameter. Returns the attribute, when
    /// the engine consumes it, and the compartment it applies to (`None` for the
    /// bare forms, which are compartment 1's, #3620).
    ///
    /// The engine applies these at the **dose event**, never through the `[odes]`
    /// RHS, so they are the one class of parameter that is load-bearing while
    /// textually absent — which is why the "computed but never used" census exempts
    /// them. The flip side is that a model which *also* reads one on the prediction
    /// path gets it applied twice, silently (#993). Single source of truth for both
    /// halves: the census exemption and the double-use diagnostic.
    ///
    /// `slot` is the parameter's `ode_param_slots` assignment. That is what makes a
    /// **bare** `F`/`LAGTIME`/`ALAG` a dose attribute — the name alone is not
    /// enough, since the routing is what binds it to [`PK_IDX_F`] /
    /// [`PK_IDX_LAGTIME`]. Pass `None` for an analytical model, whose parameters
    /// take no such slot; the compartment-indexed forms are recognised by name
    /// through [`DoseAttr::from_indexed_name`] on either engine.
    ///
    /// Deliberately **not** a list of forbidden names: `F` and `LAGTIME` are the
    /// correct spellings for what they mean, and `D{n}`/`R{n}` are what a NONMEM
    /// user reaches for. The name is fine; the name read as something *else* in the
    /// same model is the defect (#995).
    pub fn of(name: &str, slot: Option<usize>) -> Option<(DoseAttr, Self, Option<usize>)> {
        // Bare `F` / `LAGTIME` / `ALAG`: a dose attribute only because
        // `ode_param_slots` routed it to a reserved slot. Keyed off the real routing
        // rather than the name so it cannot drift from `ode_param_slots`.
        if let Some(s) = slot {
            if s == PK_IDX_F {
                return Some((DoseAttr::F, Self::EveryDose, None));
            }
            if s == PK_IDX_LAGTIME {
                return Some((DoseAttr::Lag, Self::EveryDose, None));
            }
        }
        // Compartment-indexed `F{n}` / `ALAG{n}` / `LAGTIME{n}` / `D{n}` / `R{n}`,
        // via the same predicate that builds `DoseAttrMap`.
        let (attr, cmt) = DoseAttr::from_indexed_name(name)?;
        let when = match attr {
            DoseAttr::F | DoseAttr::Lag => Self::EveryDose,
            DoseAttr::Duration | DoseAttr::Rate => Self::CodedRateOnly,
        };
        Some((attr, when, Some(cmt)))
    }
}

/// A dose-modifying attribute that NONMEM keys by **compartment** — `Fn`
/// (bioavailability), `ALAGn` (absorption lag), `Dn` (modeled infusion
/// *duration*, `RATE=-2`), `Rn` (modeled infusion *rate*, `RATE=-1`). A dose
/// into compartment `n` uses the attribute declared for `n`; a bare `F`/`lagtime`
/// is compartment 1's (`F1`/`ALAG1`), never a default for another compartment
/// (see [`DoseAttrMap`], #3620).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DoseAttr {
    /// Bioavailability fraction (`Fn`); default 1.0.
    F,
    /// Absorption/dose lag time (`ALAGn`); default 0.0.
    Lag,
    /// Modeled infusion duration (`Dn`, `RATE=-2`). No bare default — a coded
    /// `RATE=-2` row with no matching `Dn` is an error (as in NONMEM).
    Duration,
    /// Modeled infusion rate (`Rn`, `RATE=-1`). No bare default — see above.
    Rate,
}

/// Resolves a dose's effective bioavailability / lag / modeled duration / rate
/// from the per-dose [`PkParams`] vector, keyed by the dose's **compartment**.
///
/// NONMEM makes these dose attributes compartment-indexed (`F1`/`F2`,
/// `ALAG1`/`ALAG2`, `D1`/`D2`, `R1`/`R2`); the single `PK_IDX_F`/`PK_IDX_LAGTIME`
/// slots can only carry compartment 1's value. This map is the **single source of
/// truth** for "which slot holds attribute `a` for compartment `c`" on both engines
/// (`pk` models declare `F{n}`/`ALAG{n}` for n ≥ 2 by name too, #3620), so every
/// dose-application path (ODE RHS, analytical walk, sensitivities, FD gradient)
/// resolves identically and a new path cannot drift.
///
/// Resolution order for a dose into 1-based compartment `cmt` (`CMT=0` is 1):
///   1. the indexed entry `(attr, cmt)` if the model declared one (`Fn`/`ALAGn`/…);
///   2. for `F`/`Lag` and compartment 1 only, the bare slot (`PK_IDX_F` = 1.0,
///      `PK_IDX_LAGTIME` = 0.0): the bare spelling is NONMEM's `F1`/`ALAG1`
///      (`takes_bare_dose_attrs`, #3620);
///   3. otherwise no slot: F = 1 and lag = 0, NONMEM's defaults. `Duration`/`Rate`
///      have no bare slot (a coded `RATE` with no matching `Dn`/`Rn` parameter is
///      rejected upstream), so [`Self::indexed_slot`] returns `None` and the caller
///      errors.
#[derive(Debug, Clone, Default)]
pub struct DoseAttrMap {
    /// `(attribute, 1-based compartment) -> PkParams slot`. Empty for the common
    /// single-route / bare-`F`/`lagtime` model, where a compartment-1 lookup falls
    /// through to the reserved slot.
    indexed: HashMap<(DoseAttr, usize), usize>,
    /// The entries whose parameter is **also** read on the model's prediction path
    /// (`[odes]` RHS / `[scaling]` readout), carrying the parameter's name for the
    /// diagnostic. Only `Duration`/`Rate` ever land here: an `F{n}`/`ALAG{n}` in the
    /// same position is already a parse error, since those apply to *every* dose,
    /// whereas a `D{n}`/`R{n}` is inert unless the data codes `RATE=-2`/`-1`. That
    /// makes the collision data-dependent, so it is judged in
    /// `api::validation::check_modeled_dose_rates` rather than by the parser (#993).
    prediction_path_reads: HashMap<(DoseAttr, usize), String>,
    /// `1-based compartment -> PkParams slot` of the `dur` of the **sole** `zero_order()`
    /// forcing feeding it (#2786): a compartment fed by nothing but one zero-order window. An
    /// `SS=1` dose into such a compartment is lowered to a duration-modeled infusion that reads
    /// its window from this slot ([`crate::dosing::lower_zero_order_ss`]), so the steady-state
    /// seed, the residual windows and the exact derivatives are the infusion's own. Kept apart
    /// from `indexed` so a model's `D{n}` bookkeeping (and [`Self::is_empty`]) is unchanged.
    zero_order: HashMap<usize, (usize, Option<usize>)>,
}

impl DoseAttr {
    /// Short noun for this attribute, for diagnostics ("bioavailability", …).
    /// Kept beside [`DoseAttrConsumption::of`] so a message can never name one
    /// attribute and describe another.
    pub fn noun(self) -> &'static str {
        match self {
            DoseAttr::F => "bioavailability",
            DoseAttr::Lag => "absorption lag",
            DoseAttr::Duration => "modeled infusion duration",
            DoseAttr::Rate => "modeled infusion rate",
        }
    }

    /// What the engine does with it at the dose event, phrased to complete
    /// "the engine already …".
    pub fn applied_as(self) -> &'static str {
        match self {
            DoseAttr::F => "scales each dose amount by it",
            DoseAttr::Lag => "delays each dose event by it",
            DoseAttr::Duration => "uses it as the infusion duration (RATE=-2)",
            DoseAttr::Rate => "uses it as the infusion rate (RATE=-1)",
        }
    }

    /// Whether `name` is a compartment-indexed dose attribute the engine reads
    /// **by name**, so that no textual reference is needed to keep it alive: every
    /// indexed form — `F{n}`, `ALAG{n}`/`LAGTIME{n}`, `D{n}`, `R{n}` — on either
    /// engine. A `pk` model routes `F{n}`/`ALAG{n}` by name as an ODE model does
    /// (`F1`/`ALAG1` to the bare slots, n ≥ 2 to spare slots, #3620), and `D{n}`/`R{n}`
    /// to spare slots consulted solely through coded-`RATE` data. A compartment-free
    /// model has no doses, so it takes none and must not ask.
    ///
    /// Single source of truth for the "computed but never used" census and the
    /// `edit` layer's declaration pruner, which must agree: a name the census
    /// calls load-bearing and the pruner deletes is how #2789 lost `D1`.
    pub(crate) fn is_read_by_name(name: &str) -> bool {
        Self::from_indexed_name(name).is_some()
    }

    /// Recognise a compartment-indexed dose-attribute parameter name, returning
    /// `(attr, 1-based compartment)`. Case-insensitive; the numeric suffix must
    /// be a positive integer (so `F0` is *not* an attribute, and bare `F` /
    /// `lagtime` — handled by the reserved slots — return `None`).
    ///
    /// Recognised: `F{n}` (bioavailability), `ALAG{n}` / `LAGTIME{n}` (lag),
    /// `D{n}` (modeled infusion *duration*, `RATE=-2`; #324), and `R{n}` (modeled
    /// infusion *rate*, `RATE=-1`; #324). `S{n}` is excluded — that is the
    /// `[scaling]` block's compartment scale, a separate concept.
    ///
    /// Both `D{n}` and `R{n}` carry a collision risk (a `D`- or `R`-prefixed name
    /// could be an ordinary ODE rate constant), so neither is forcibly *reserved*
    /// here: recognising the name merely makes the [`DoseAttrMap`] entry available
    /// (harmless if never dosed against — the entry is consulted only by
    /// `DoseEvent::resolve_rate` when a `RATE=-2`/`-1` dose targets compartment
    /// `n`), and the data-driven gate (`E_MODELED_DURATION_NO_PARAM` /
    /// `E_MODELED_RATE_NO_PARAM`) lives in `check_model_data`. NONMEM treats `D{n}`
    /// / `R{n}` as reserved `$PK` names the same way, so a model that names a
    /// non-dose parameter `R1` while also dosing `RATE=-1` into compartment 1 is
    /// the user's collision to resolve, not ours.
    ///
    /// Recognising a name does not by itself make it a dose attribute — the
    /// caller still gates on engine (compartment-indexed `F`/`Lag`/`Duration` are
    /// ODE-only) and on the compartment existing. `alag` and `lagtime` both map
    /// to [`DoseAttr::Lag`], matching the existing bare `alag`/`lagtime` aliases.
    pub fn from_indexed_name(name: &str) -> Option<(DoseAttr, usize)> {
        // The prefixes are mutually exclusive — no name starts with two of them,
        // and none is a prefix of another (`lagtime`/`alag`/`f`/`d`/`r` all differ
        // in their first byte except the two lag aliases, which are disjoint) — so
        // the iteration order does not affect the result.
        for (prefix, attr) in [
            ("lagtime", DoseAttr::Lag),
            ("alag", DoseAttr::Lag),
            ("f", DoseAttr::F),
            ("d", DoseAttr::Duration),
            ("r", DoseAttr::Rate),
        ] {
            let Some(head) = name.get(..prefix.len()) else {
                continue;
            };
            if head.eq_ignore_ascii_case(prefix) {
                let suffix = &name[prefix.len()..];
                // The suffix must be a pure positive integer; `f_bio`, `cl`, etc.
                // (non-numeric or empty suffixes) are not attributes.
                if !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
                    if let Ok(cmt) = suffix.parse::<usize>() {
                        if cmt >= 1 {
                            return Some((attr, cmt));
                        }
                    }
                }
            }
        }
        None
    }
}

impl DoseAttrMap {
    /// Record that compartment `cmt`'s `attr` is held in PkParams `slot`.
    pub fn insert(&mut self, attr: DoseAttr, cmt: usize, slot: usize) {
        self.indexed.insert((attr, cmt), slot);
    }

    /// Record that `name` — the `D{cmt}`/`R{cmt}` parameter for `attr` — is also
    /// read on the prediction path, so a coded-`RATE` dose that lands on it can be
    /// reported as a double use once the data is known (#993). Recording is
    /// unconditional and cheap; whether it *matters* depends on the dataset, which
    /// is why nothing here rejects.
    pub fn mark_prediction_path_read(&mut self, attr: DoseAttr, cmt: usize, name: &str) {
        self.prediction_path_reads.insert((attr, cmt), name.to_string());
    }

    /// The parameter name for `(attr, cmt)` when it is read on the prediction path,
    /// else `None`. See [`Self::mark_prediction_path_read`].
    pub fn prediction_path_read(&self, attr: DoseAttr, cmt: usize) -> Option<&str> {
        self.prediction_path_reads.get(&(attr, cmt)).map(String::as_str)
    }

    /// `true` when no compartment-indexed attribute is recorded — the common
    /// case (bare-`F`/`lagtime` model, no `D{cmt}`). Lets the dose-resolution
    /// step short-circuit before scanning a subject's doses: with no indexed
    /// slot there can be no modeled-`RATE` dose to resolve.
    pub fn is_empty(&self) -> bool {
        self.indexed.is_empty()
    }

    /// The PkParams slot holding `attr` for compartment `cmt`, if the model
    /// declared a compartment-indexed parameter for it.
    ///
    /// `cmt` is 1-based, and `CMT=0` — NONMEM's *default dose compartment* — is
    /// compartment 1, so it resolves to the `{attr}1` entry (#899). Without the
    /// `max(1)` a dose written `CMT=0` misses the indexed map and silently falls
    /// back to the bare slot: on a model declaring `F1 = 0.6` and nothing else,
    /// `PkParams::default()` leaves `PK_IDX_F` at **1.0**, so the dose would be
    /// delivered at full amount with no error and no warning — the same silent
    /// class #899 exists to remove, and the last *dose-application* site where a
    /// `CMT=0` dose was silently mis-applied. (One validation gate lingered past
    /// this: `check_absorption_closed_form_support` still *rejected* a `CMT=0`
    /// dose on a closed-form absorption model as non-depot — a loud error, not a
    /// silent mis-dose — corrected in the same spirit by the #913 review.)
    ///
    /// On an analytical model `F1`/`ALAG1` are the bare slots themselves (the parser
    /// routes them there), so its map holds `F{n}`/`ALAG{n}` for n ≥ 2 and
    /// `D{cmt}`/`R{cmt}` only (#3620) — and a `CMT=0` modeled-`RATE` dose is an infusion
    /// by `DoseEvent::is_infusion`, which `check_dose_compartments` rejects on both
    /// engines.
    pub fn indexed_slot(&self, attr: DoseAttr, cmt: usize) -> Option<usize> {
        self.indexed.get(&(attr, cmt.max(1))).copied().or_else(|| {
            // A dose lowered from a pure zero-order compartment reads its duration from the
            // forcing's `dur` slot (#2786).
            if attr == DoseAttr::Duration {
                self.zero_order.get(&cmt.max(1)).map(|z| z.0)
            } else {
                None
            }
        })
    }

    /// Record that 1-based compartment `cmt` is fed by one `zero_order()` forcing and nothing
    /// else, its `dur` read from PkParams `slot` (#2786). `route_lag_slot` is the forcing's own
    /// `lag=` slot when it is the **only** lag the compartment's doses carry (no `ALAG{c}`, no
    /// bare `lagtime`): a dose lowered to an infusion reads it as the dose's lag
    /// ([`Self::lagtime_for_dose`]); the forcing keeps it for every other dose.
    pub(crate) fn set_zero_order(
        &mut self, cmt: usize, slot: usize, route_lag_slot: Option<usize>,
    ) {
        self.zero_order.insert(cmt, (slot, route_lag_slot));
    }

    /// The `dur` slot of the sole zero-order forcing feeding 1-based `cmt`, if it has exactly
    /// that ([`Self::set_zero_order`]).
    pub(crate) fn zero_order_slot(&self, cmt: usize) -> Option<usize> {
        self.zero_order.get(&cmt.max(1)).map(|z| z.0)
    }

    /// The per-route lag slot a dose lowered from 1-based pure zero-order `cmt` carries as its
    /// own lag ([`Self::set_zero_order`]), if there is one.
    pub(crate) fn lowered_route_lag_slot(&self, cmt: usize) -> Option<usize> {
        self.zero_order.get(&cmt.max(1)).and_then(|z| z.1)
    }

    /// Whether some pure zero-order compartment hands its route lag to its lowered doses.
    pub(crate) fn has_lowered_route_lag(&self) -> bool {
        self.zero_order.values().any(|z| z.1.is_some())
    }

    /// The route-lag slot of `d` when `d` is an `SS=1` dose into a pure zero-order compartment
    /// whose lag lives on the route: the dose the engines walk lowered to an infusion
    /// ([`crate::dosing::lower_zero_order_ss`]), read here lowered or not (a user-coded SS
    /// infusion into such a compartment is refused by validation, so the two are one set).
    fn lowered_dose_lag_slot(&self, d: &DoseEvent) -> Option<usize> {
        if d.ss && d.ii > 0.0 {
            self.lowered_route_lag_slot(d.cmt_1based())
        } else {
            None
        }
    }

    /// `lag_slot_of` for the dose `d`: a dose lowered from a route-lagged zero-order
    /// compartment lags by the route's `lag=` slot (its lag now lives on the dose); every other
    /// dose by its compartment's lag. `None` when the dose carries no lag (lag 0, no tangent).
    /// The one reader every dose-lag consumer goes through.
    pub(crate) fn lag_slot_for_dose(&self, d: &DoseEvent) -> Option<usize> {
        self.lowered_dose_lag_slot(d).or_else(|| self.lag_slot_of(d.cmt_raw()))
    }

    /// [`Self::lagtime`] for the dose `d` ([`Self::lag_slot_for_dose`]).
    pub(crate) fn lagtime_for_dose(&self, d: &DoseEvent, params: &[f64]) -> f64 {
        read_slot_or(self.lag_slot_for_dose(d), params, 0.0)
    }

    /// [`Self::f_bio`] for the dose `d`: its compartment's bioavailability.
    pub(crate) fn f_bio_for_dose(&self, d: &DoseEvent, params: &[f64]) -> f64 {
        self.f_bio(d.cmt_raw(), params)
    }

    /// Whether any compartment is a pure zero-order one.
    pub(crate) fn has_zero_order(&self) -> bool {
        !self.zero_order.is_empty()
    }

    /// Whether any compartment-indexed entry for `attr` is declared (e.g. `F1`/`F2`
    /// for [`DoseAttr::F`]). The bare slot (`PK_IDX_F`/`PK_IDX_LAGTIME`) is the
    /// fallback and is *not* recorded here, so this is true only for the
    /// per-compartment form.
    pub fn has_indexed_attr(&self, attr: DoseAttr) -> bool {
        self.indexed.keys().any(|&(a, _)| a == attr)
    }

    /// The PkParams slot holding bioavailability for a dose into 1-based `cmt`: `F{cmt}` if
    /// declared, else the bare `PK_IDX_F` for compartment 1 only, else `None` (F = 1, no
    /// tangent). See `takes_bare_dose_attrs` (#3620).
    pub(crate) fn f_slot(&self, cmt: usize) -> Option<usize> {
        self.slot_or_bare(DoseAttr::F, cmt, PK_IDX_F)
    }

    /// The PkParams slot a lag time for 1-based `cmt` is stored in: `ALAG{cmt}` if
    /// compartment-indexed, else the bare `PK_IDX_LAGTIME`. The bare slot is compartment 1's
    /// only (#3620), so for any other compartment without `ALAG{cmt}` it holds no lag that
    /// compartment's doses take; read the applied lag with [`Self::lagtime`].
    pub fn lag_slot(&self, cmt: usize) -> usize {
        self.indexed_slot(DoseAttr::Lag, cmt).unwrap_or(PK_IDX_LAGTIME)
    }

    /// The PkParams slot holding the lag time a dose into 1-based `cmt` takes: `ALAG{cmt}` if
    /// declared, else the bare `PK_IDX_LAGTIME` for compartment 1 only, else `None` (no lag).
    /// Single-sources the slot resolution every value and derivative path reads (#3620).
    pub(crate) fn lag_slot_of(&self, cmt: usize) -> Option<usize> {
        self.slot_or_bare(DoseAttr::Lag, cmt, PK_IDX_LAGTIME)
    }

    /// Bioavailability for a dose into 1-based `cmt` (`f_slot`); 1.0 when no slot
    /// applies.
    pub fn f_bio(&self, cmt: usize, params: &[f64]) -> f64 {
        read_slot_or(self.f_slot(cmt), params, 1.0)
    }

    /// Lag time for a dose into 1-based `cmt` (`lag_slot_of`: `ALAG{cmt}`, else the bare lag for compartment 1 only); 0.0 when no slot applies.
    pub fn lagtime(&self, cmt: usize, params: &[f64]) -> f64 {
        read_slot_or(self.lag_slot_of(cmt), params, 0.0)
    }

    /// `attr`'s slot for `cmt`: the indexed entry, else `bare_slot` when `cmt` takes the bare
    /// attributes, else `None`. The bare value is compartment 1's, never a fallback for another
    /// compartment (NONMEM's `F1`/`ALAG1`, #3620).
    fn slot_or_bare(&self, attr: DoseAttr, cmt: usize, bare_slot: usize) -> Option<usize> {
        self.indexed_slot(attr, cmt).or_else(|| takes_bare_dose_attrs(cmt).then_some(bare_slot))
    }
}

/// Whether a dose into 1-based `cmt` (`CMT=0` is compartment 1) takes the **bare** `F` /
/// `lagtime`. The bare spelling is NONMEM's `F1` / `ALAG1`: it belongs to compartment 1 and
/// reaches no other dose, which takes its own `F{n}`/`ALAG{n}` or F = 1, lag = 0 (#3620). The
/// one predicate every engine reads, through [`DoseAttrMap`].
#[inline]
pub(crate) fn takes_bare_dose_attrs(cmt: usize) -> bool {
    cmt.max(1) == 1
}

/// `params[slot]`, or `dflt` when there is no slot or the slice is short (an analytical
/// model's vector may stop before a spare slot).
#[inline]
fn read_slot_or(slot: Option<usize>, params: &[f64], dflt: f64) -> f64 {
    slot.and_then(|s| params.get(s).copied()).unwrap_or(dflt)
}

#[derive(Debug, Clone, Copy)]
pub struct PkParams {
    pub values: [f64; MAX_PK_PARAMS],
}

impl Default for PkParams {
    fn default() -> Self {
        let mut v = [0.0; MAX_PK_PARAMS];
        v[PK_IDX_F] = 1.0; // bioavailability defaults to 1
        Self { values: v }
    }
}

impl PkParams {
    pub fn cl(&self) -> f64 {
        self.values[PK_IDX_CL]
    }
    pub fn v(&self) -> f64 {
        self.values[PK_IDX_V]
    }
    pub fn q(&self) -> f64 {
        self.values[PK_IDX_Q]
    }
    pub fn v2(&self) -> f64 {
        self.values[PK_IDX_V2]
    }
    pub fn ka(&self) -> f64 {
        self.values[PK_IDX_KA]
    }
    /// Transit-compartment count `n` (Savic continuous-N) for the analytic
    /// `one_cpt_transit` model (#386); `0` for every other model.
    pub fn n_transit(&self) -> f64 {
        self.values[PK_IDX_N]
    }
    /// Mean transit time `mtt` for the analytic `one_cpt_transit` model (#386).
    pub fn mtt(&self) -> f64 {
        self.values[PK_IDX_MTT]
    }
    /// Mean absorption time `mat` (`μ`) for the analytic `one_cpt_ig` model (#790);
    /// `0` for every other model.
    pub fn mat(&self) -> f64 {
        self.values[PK_IDX_MAT]
    }
    /// Relative dispersion `cv2` (`CV²`) for the analytic `one_cpt_ig` model (#790);
    /// the IG shape is `λ = mat/cv2`.
    pub fn cv2(&self) -> f64 {
        self.values[PK_IDX_CV2]
    }
    pub fn f_bio(&self) -> f64 {
        self.values[PK_IDX_F]
    }

    pub fn q3(&self) -> f64 {
        self.values[PK_IDX_Q3]
    }
    pub fn v3(&self) -> f64 {
        self.values[PK_IDX_V3]
    }
    pub fn lagtime(&self) -> f64 {
        self.values[PK_IDX_LAGTIME]
    }

    /// Map a PK parameter name to its index in the fixed-size array.
    ///
    /// `"alag"` is accepted as an alias for `"lagtime"` for NONMEM familiarity.
    pub fn name_to_index(name: &str) -> Option<usize> {
        match name {
            "cl" => Some(PK_IDX_CL),
            "v" | "v1" => Some(PK_IDX_V),
            "q" | "q2" => Some(PK_IDX_Q),
            "v2" => Some(PK_IDX_V2),
            "ka" => Some(PK_IDX_KA),
            "f" => Some(PK_IDX_F),
            "q3" => Some(PK_IDX_Q3),
            "v3" => Some(PK_IDX_V3),
            "lagtime" | "alag" => Some(PK_IDX_LAGTIME),
            // Savic transit-absorption params for `pk one_cpt_transit` (#386).
            "n" => Some(PK_IDX_N),
            "mtt" => Some(PK_IDX_MTT),
            // Inverse-Gaussian absorption params for `pk one_cpt_ig` (#790).
            "mat" => Some(PK_IDX_MAT),
            "cv2" => Some(PK_IDX_CV2),
            _ => None,
        }
    }

    /// Build from named HashMap (bridge for parser compatibility)
    #[cfg(any(test, feature = "test-support"))]
    pub fn from_hashmap(map: &HashMap<String, f64>) -> Self {
        let mut p = Self::default();
        if let Some(&v) = map.get("cl") {
            p.values[PK_IDX_CL] = v;
        }
        if let Some(&v) = map.get("v") {
            p.values[PK_IDX_V] = v;
        }
        if let Some(&v) = map.get("v1") {
            p.values[PK_IDX_V] = v;
        }
        if let Some(&v) = map.get("q") {
            p.values[PK_IDX_Q] = v;
        }
        if let Some(&v) = map.get("q2") {
            p.values[PK_IDX_Q] = v;
        }
        if let Some(&v) = map.get("v2") {
            p.values[PK_IDX_V2] = v;
        }
        if let Some(&v) = map.get("ka") {
            p.values[PK_IDX_KA] = v;
        }
        if let Some(&v) = map.get("f") {
            p.values[PK_IDX_F] = v;
        }
        if let Some(&v) = map.get("q3") {
            p.values[PK_IDX_Q3] = v;
        }
        if let Some(&v) = map.get("v3") {
            p.values[PK_IDX_V3] = v;
        }
        if let Some(&v) = map.get("lagtime").or_else(|| map.get("alag")) {
            p.values[PK_IDX_LAGTIME] = v;
        }
        p
    }
}

/// A single subject with dosing and observation data
#[derive(Debug, Clone, Default)]
pub struct Subject {
    pub id: String,
    pub doses: Vec<DoseEvent>,
    pub obs_times: Vec<f64>,
    /// Original (unshifted) observation times from the data file's TIME column,
    /// parallel to `obs_times`. For subjects with stacked reset occasions whose
    /// TIME restarts (see `io/datareader`), `obs_times` carries the internal
    /// monotonic timeline while this keeps the raw value for the user-clock
    /// diagnostics: sdtab/covtab TIME and `predict()`/`simulate()` TIME.
    /// `[derived]` integral windows use raw times so per-occasion AUC is
    /// correct. Populated for every observation read from a CSV (equal to
    /// `obs_times` when no shift occurred); empty only for in-memory subjects,
    /// where consumers fall back to `obs_times`.
    pub obs_raw_times: Vec<f64>,
    pub observations: Vec<f64>,
    pub obs_cmts: Vec<usize>,
    /// Subject-representative covariate values (first non-missing value per
    /// covariate). Used by the AD fast path and as a fallback when neither
    /// `dose_covariates` nor `obs_covariates` is populated.
    pub covariates: HashMap<String, f64>,
    /// Per-dose covariate snapshot (LOCF), parallel to `doses`. When the
    /// dataset has no time-varying covariates, this is empty and consumers
    /// fall back to `covariates`. NONMEM-equivalent: the value of `$PK`
    /// inputs at each dose record.
    pub dose_covariates: Vec<HashMap<String, f64>>,
    /// Per-observation covariate snapshot (LOCF), parallel to `obs_times`.
    /// Same fallback semantics as `dose_covariates`.
    pub obs_covariates: Vec<HashMap<String, f64>>,
    /// Times of the non-dose records that are not scored: EVID=2 "other event"
    /// rows (typically covariate-change markers) and EVID=0/MDV=1 rows. Kept
    /// for every subject, time-varying covariates or not: a record is where
    /// NONMEM starts the system when it precedes the first dose and
    /// observation, and `subject_integration_start` reads it from here
    /// (#1809). The event-driven propagators see them as a third event kind
    /// that does not mutate compartment amounts but does refresh the
    /// piecewise-constant rate matrix from the row's covariate values.
    pub pk_only_times: Vec<f64>,
    /// The `TIME` each pk-only record was written with, parallel to `pk_only_times`
    /// (#1969). The two differ by one ULP for a row the reader moved below a co-timed
    /// dose to keep file order (#1810), and by the reset shift in a period whose `TIME`
    /// restarts. Empty for an in-memory subject; `Subject::param_time_pk_only` then
    /// falls back to `pk_only_times`.
    pub pk_only_raw_times: Vec<f64>,
    /// `(engine time, TIME as written)` of every dose and reset row the reader shifted
    /// onto the monotonic timeline because a reset restarted `TIME` (#1969), ascending
    /// in engine time. Empty for a subject with no such period. Read through
    /// `Subject::param_time_at`: a dose row is never moved one ULP, so its engine time
    /// finds its row here exactly. A reset is moved one ULP only with a trough listed
    /// after it at a dose tie (#2728); the reader then adds a row for both its moved time
    /// and the tie, so it and the doses there each find their own. A dose listed after a
    /// co-timed record that must not see it makes the part of the tie before it move down
    /// `RESET_TIE_GAP` (#2568); each moved engine time gets a row, and so does the tie,
    /// which restores the offset before the move. The written time is stored rather than
    /// recomputed as `engine − offset`, which is inexact for most decimal times
    /// (`(0.1 + 73.1) − 73.1` is `0.09999999999999432`).
    pub reset_period_times: Vec<(f64, f64)>,
    /// Per-pk-only-record covariate snapshot (LOCF), parallel to
    /// `pk_only_times`. Empty when no TV covariates (NONMEM-equivalent: `$PK`
    /// runs at the record but with the same values), and then
    /// [`Subject::pk_only_cov`] falls back to the subject-static map.
    pub pk_only_covariates: Vec<HashMap<String, f64>>,
    /// Times of system-reset events (NONMEM EVID=3 "reset" and EVID=4
    /// "reset + dose"). At each of these times every compartment amount is
    /// set back to zero. For EVID=4 the row's dose is *also* recorded in
    /// `doses`; the reset is applied first (state-propagating paths use a
    /// `Reset < Dose` tie-break at a shared time). Empty for the common case
    /// of no reset rows — superposition stays valid and consumers skip the
    /// state-propagating path. Resets break dose superposition, so a subject
    /// with any reset is forced onto the event-driven analytical / ODE path.
    pub reset_times: Vec<f64>,
    /// Engine times of the resets that restart `TIME` (written `TIME` before the latest
    /// earlier record), ascending, each also in `reset_times` (#3612). Each starts a new dose
    /// history: `TAFD` and `TAD` read only the doses of their restart period. A reset that
    /// does not restart `TIME` (a continuous `EVID=3`, or one tied with the record before it)
    /// is not listed and changes neither clock. Empty for a subject with no such reset.
    pub restart_times: Vec<f64>,
    /// Per-EVID-3/4 covariate snapshot (LOCF), parallel to `reset_times`.
    /// Empty when no TV covariates.
    ///
    /// A reset row is a NONMEM data record — `$PK` runs at it — so this is the
    /// snapshot that re-seeds `[odes] init(...)` when the reset restarts the
    /// episode (#1133). Populated only when the subject has TV covariates; with
    /// constant covariates `reset_cov` falls back to the subject-static map and
    /// every convention agrees.
    pub reset_covariates: Vec<HashMap<String, f64>>,
    /// Compartment on/off records (#2732), in file order. Empty for a subject that never
    /// turns a compartment off: an `EVID=2`, `CMT=N` row with nothing to turn back on
    /// changes nothing and is not kept. See [`CmtToggle`].
    pub cmt_toggles: Vec<CmtToggle>,
    /// Censoring flag per observation (0 = quantified, 1 = below LLOQ, -1 = above ULOQ).
    /// On censored rows, `observations[j]` holds the corresponding LOQ limit.
    pub cens: Vec<i8>,
    /// Occasion index per observation row (parallel to `obs_times`).
    /// Empty when no IOV column is present in the data.
    pub occasions: Vec<u32>,
    /// `L2` grouping id per observation row (parallel to `obs_times`), the
    /// NONMEM data item that ties several records into one correlated
    /// observation unit. Rows sharing an `L2` value (within a subject) are
    /// correlated together by `block_sigma`; a `0` (or empty vector when the
    /// data has no `L2` column) means "ungrouped", and those rows fall back to
    /// the `(time, occasion)` pairing rule. This is what lets a user pair, e.g.,
    /// the total and unbound rows of one blood draw explicitly rather than
    /// relying on co-temporal row order (#827).
    pub obs_l2: Vec<i64>,
    /// Residual block per observation row (parallel to `obs_times`) under a
    /// `correlation … by COL` line (#1081): rows sharing a value correlate, `0`
    /// marks a row in no block. Assigned from the `by` column(s) by
    /// `assign_residual_groups` when a population is prepared for such a model;
    /// empty otherwise.
    pub obs_rgroup: Vec<u32>,
    /// Occasion index per dose event (parallel to `doses`).
    /// Empty when no IOV column is present in the data.
    pub dose_occasions: Vec<u32>,
    /// Occasion index per EVID=3/4 reset row (parallel to `reset_times`).
    /// Empty when no IOV column is present in the data.
    ///
    /// A reset row is a data record, so NONMEM runs `$PK` at it under **that row's own**
    /// `OCC` — measured in `nonmem_anchor/reset_init_snapshot_J.ctl`, where a reset row
    /// carrying `OCC = 2` between `OCC = 1` records seeds `A_0` under occasion 2's
    /// multiplier (42.0, against 14.0 for the preceding record's) (#1133). An occasion
    /// only reset rows carry is its own κ group (#1153); a reset with no label runs
    /// under κ = 0.
    pub reset_occasions: Vec<u32>,
    /// Occasion index per pk-only record (EVID=2, or EVID=0/MDV=1; parallel to
    /// `pk_only_times`). Empty when no IOV column is present in the data.
    ///
    /// A pk-only row is a data record, so NONMEM runs `$PK` at it under that row's own
    /// `OCC`, and under the end-of-interval rule that snapshot governs the interval
    /// ending at the row. Measured in `nonmem_anchor/iov_pk_only_*_X.ctl`: an `EVID=2` row
    /// carrying `OCC = 2` between `OCC = 1` records moves the objective away from both
    /// κ = 0 and the preceding record's occasion (#1876). A subject assembled in memory
    /// without this runs its pk-only rows under κ = 0, as an unlabelled reset or dose row
    /// does (#1153).
    pub pk_only_occasions: Vec<u32>,
    /// FREM observation type per observation (parallel to `obs_times`).
    /// 0 = PK observation, 100/200/300/... = covariate observation.
    /// Empty when FREMTYPE column is absent from the data.
    pub fremtype: Vec<u16>,
    /// Non-Gaussian observation records (TTE events, discrete states, counts).
    /// Empty for all-Gaussian subjects. Populated by the data reader when the
    /// model declares a non-Gaussian endpoint for the row's CMT.
    ///
    /// Compiled unconditionally (Phase 4.0): the discrete-state / count plumbing
    /// is the shared foundation for the categorical (Track C) and Markov
    /// (Track D) endpoints, so it must be present on the default build. Only the
    /// TTE `Event` variant it can hold stays behind the `survival` feature.
    pub obs_records: Vec<ObsRecord>,
    /// 1-based data-file row of each Gaussian observation, parallel to `obs_times`
    /// (#3591): the record's position among the file's data records, header excluded,
    /// counted before any `[data_selection]` (the row in the file, not in the kept set).
    /// Reported as the `ROW` column of sdtab and `simulate()` rows, so output joins back
    /// to its record exactly. Empty for an in-memory subject; read through
    /// [`Self::obs_row`].
    pub obs_rows: Vec<usize>,
    /// 1-based data-file row of each of [`Self::obs_records`], parallel to it (#3591),
    /// numbered as [`Self::obs_rows`]. A time-to-event record carries the row that
    /// placed it: an exact event its own row, a right censor its `DV=0` row, an
    /// interval its `DV=2` right bound. Empty for an in-memory subject, and cleared by
    /// any edit that cannot keep it parallel; read through [`Self::record_row`].
    pub record_rows: Vec<usize>,
    /// LOCF covariate snapshot of each data row routed to a non-Gaussian endpoint (the
    /// rows behind [`Self::obs_records`]), in reading order. Empty when no covariate is
    /// time-varying, like the other per-event snapshots.
    ///
    /// **Not** parallel to `obs_records` — one TTE row can yield two records, or none
    /// until its interval closes — and no engine evaluates `$PK` from it. It exists so
    /// [`Self::time_varying_covariate_names`] sees a covariate that changes only on an
    /// endpoint row (a CTMM state, a TTE event): without it such a change reached no
    /// snapshot at all, and an endpoint that reads the baseline was not refused (#1854).
    pub endpoint_covariates: Vec<HashMap<String, f64>>,
    /// Occasion label of each of [`Self::obs_records`], parallel to it: the `OCC` of the
    /// data row behind the record (an interval-censored event's right bound), or the
    /// model-side rule's label for its engine time. Empty without an occasion column or
    /// rule, as [`Self::occasions`] is. The sdtab `OCC` of a binary, count or
    /// time-to-event row reads it (#3586).
    pub endpoint_occasions: Vec<u32>,
    /// `(column, TIME as written)` of the first dose, observation, pk-only or reset
    /// record with no numeric value in a covariate column whose value the reader took
    /// from another record instead, one entry per such column, in reading order
    /// (#2036). A record with a blank cell reads the value before it (the first value,
    /// before any), which is NONMEM's carry-forward for a covariate but would put a
    /// record of a nested-level model in the previous record's group: `fit()` refuses
    /// a level column listed here (`E_LEVEL_MISSING_LABEL`). Filled by every CSV
    /// reader, including the model-blind `read_nonmem_csv*`; a column the
    /// model-aware reader reads without carry-forward (a level column) holds `NaN` in
    /// that record's snapshot instead and is not listed. Hashed into the population
    /// fingerprint, since the snapshots of a filled cell and of one holding the carried
    /// value are identical. Empty for an in-memory subject.
    pub filled_cells: Vec<(String, f64)>,
    /// The mixture class (`MIXNUM`, 1-based) this subject's data were *simulated* under,
    /// on a population `run_model_simulate*` drew from a `[mixture]` model's
    /// `[simulation]` block (#2372): the generating class, as opposed to the fitted
    /// `SubjectResult::mixest`. The sdtab writes it as `MIXNUM`. `None` for data read
    /// from a file, an in-memory subject, and a model without `[mixture]`.
    pub simulated_mixnum: Option<usize>,
}

/// The `TIME` observation `j` was written with: `obs_raw_times[j]`, falling back to
/// the engine clock `obs_times[j]` for an in-memory subject that carries no raw
/// times. [`Subject::readout_time`] over a subject's own vectors; the slice form
/// is for callers that are handed the vectors, not the subject.
pub fn written_time(obs_times: &[f64], obs_raw_times: &[f64], j: usize) -> f64 {
    obs_raw_times.get(j).copied().unwrap_or_else(|| obs_times.get(j).copied().unwrap_or(0.0))
}

/// `Subject::param_time_at` over a `reset_period_times` table, ascending in engine time.
/// Free so the reader can ask it before the `Subject` exists (#1909).
pub fn period_written_time(table: &[(f64, f64)], engine_t: f64) -> f64 {
    let after = table.partition_point(|&(e, _)| e <= engine_t);
    match after.checked_sub(1).map(|i| table[i]) {
        Some((e, w)) if e == engine_t => w,
        Some((e, w)) => engine_t - (e - w),
        None => engine_t,
    }
}

/// Whether observations `j` and `k` are one instant, so the engines see both at the
/// same time and a key or a pairing on "the same time" should join them: the same
/// engine time, up to the one ULP the reader moves a record below a co-timed one to
/// keep file order (#614, #1810).
///
/// The exact engine clock parts a moved observation from its co-timed twin (#1959).
/// The written time joins two stacked-reset periods that restart `TIME`, which the
/// engines run at different times. With the one-ULP tolerance the engine clock is
/// enough on its own: the reader moves a record by exactly one ULP and never twice,
/// and a reset shifts a later period past the earlier one's last time plus a gap, so
/// two records within one ULP on the engine clock were written at one time. An
/// extra "same written time" clause rejected no input the reader can produce (#1964
/// review, finding 3).
pub fn same_instant(obs_times: &[f64], j: usize, k: usize) -> bool {
    let at = |i: usize| obs_times.get(i).copied().unwrap_or(0.0);
    let (a, b) = (at(j), at(k));
    a == b || a.next_down() == b || b.next_down() == a
}

/// Which doses at or near an observation's time the data-`TAD` kernel counts
/// (`Subject::data_tad_at`).
#[derive(Clone, Copy)]
enum DataTadTie {
    /// The sdtab column: a dose counts iff `time ≤ obs_t`, exactly. The engine
    /// clock already carries record order (#614/#1810), so this is the history the
    /// row's `PRED` comes from (#3422).
    RecordOrder,
    /// The dose-group convention of [`Subject::time_after_dose`]: a non-`SS` dose at
    /// the observation's time is skipped (`time < obs_t − 1e-12`), whichever side of
    /// it the sample is listed; an `SS` dose there counts unless the reader moved the
    /// sample one ULP below it (a sample listed before every co-timed dose), the
    /// [`Self::RecordOrder`] rule (#3422).
    DoseGroup,
}

impl Subject {
    pub fn has_censored_observation(&self) -> bool {
        self.cens.iter().any(|&c| c != 0)
    }

    /// True when the subject carries per-event covariate snapshots (i.e. at
    /// least one covariate was time-varying in the source data). When false,
    /// callers can use `covariates` directly and skip the per-event evaluation
    /// loop.
    pub fn has_tv_covariates(&self) -> bool {
        !self.dose_covariates.is_empty() || !self.obs_covariates.is_empty()
    }

    /// True when this subject carries any system-reset event (EVID=3 or
    /// EVID=4). Resets zero all compartment amounts, which dose superposition
    /// cannot express, so the prediction dispatcher routes these subjects onto
    /// the state-propagating event-driven analytical / ODE path regardless of
    /// whether they have time-varying covariates.
    pub fn has_resets(&self) -> bool {
        !self.reset_times.is_empty()
    }

    /// Whether some reset can change the state: one that a dose, observation or other record
    /// precedes (#2081). A reset on the subject's first record re-seeds the state the solve
    /// starts from, so it is a no-op; the reader shifts a reset that is not first past every
    /// record before it, so the shifted times decide, and a record that ties it in time but
    /// comes first in the file still counts. A subject with endpoint records counts as having
    /// one whenever it has a reset. A leading row skipped for its missing `DV`
    /// (`W_MISSING_DV`) is read as an `MDV=1` record (#2368), so a reset after it is effective.
    ///
    /// Read by what a no-op reset should not change: the inner multi-start's scan, the
    /// analytical `[derived]` states and `W_DERIVED_CMT_RESET_ANALYTICAL`, and `W_SDE_RESET`
    /// (#3094). Engine routing stays on [`Self::has_resets`]: which engine computes a
    /// prediction, its gradient and its cached schedule are chosen by one predicate in
    /// `pk`, `sens/provider`, `absorption_walk`, `modified_release` and `cacheable_schedule`,
    /// and moving one alone would split a subject's value and gradient across engines
    /// (the results agree to rounding either way, #2081). The entry refusals of a reset on
    /// an absorption closed form or a depot readout stay with that routing.
    pub(crate) fn has_effective_resets(&self) -> bool {
        if !self.has_resets() {
            return false;
        }
        let first = (self.doses.iter().map(|d| d.time))
            .chain(self.obs_times.iter().copied())
            .chain(self.pk_only_times.iter().copied())
            .fold(f64::INFINITY, f64::min);
        !self.obs_records.is_empty() || self.reset_times.iter().any(|&t| t > first)
    }

    /// True when this subject turns a compartment off (`EVID=2`, `CMT=-N`, #2732).
    pub fn has_cmt_toggles(&self) -> bool {
        !self.cmt_toggles.is_empty()
    }

    /// True when this subject's state can jump at a record: a reset or a compartment
    /// on/off row. Neither has a place in the dense ODE walk, so such a subject takes the
    /// event-driven one.
    pub fn has_state_events(&self) -> bool {
        self.has_resets() || self.has_cmt_toggles()
    }

    /// This subject with each `DoseEvent::off_at` set from `cmt_toggles`, for a state walk to
    /// read. Borrowed for a subject with no on/off row. The copy is the cost of keeping the
    /// cutoffs off the stored subject, paid only by subjects with such a row, and small
    /// against the solve it precedes.
    pub(crate) fn with_cmt_cutoffs(&self) -> std::borrow::Cow<'_, Subject> {
        use std::borrow::Cow;
        if self.cmt_toggles.is_empty() {
            return Cow::Borrowed(self);
        }
        let off_times = cmt_off_times(&self.doses, &self.cmt_toggles, &self.pk_only_times);
        let mut owned = self.clone();
        for (d, off_at) in owned.doses.iter_mut().zip(off_times) {
            d.off_at = off_at;
        }
        Cow::Owned(owned)
    }

    /// `DoseEvent::off_at` for a dose an adaptive controller decided at `t` into state
    /// `cmt_idx` (#2753): see [`CoTimedOff::After`]. The driver sets it at injection and the
    /// frozen replay on each ledger dose, so the two cut the same input at the same row.
    pub(crate) fn controller_dose_off_at(&self, t: f64, cmt_idx: usize) -> f64 {
        cmt_off_time(t, cmt_idx, &self.cmt_toggles, &self.pk_only_times, CoTimedOff::After)
    }

    /// True when any dose record on this subject is flagged steady-state
    /// (SS=1). Used to gate paths that don't yet honour SS (event-driven,
    /// AD propagators, ODE) — see `estimation/inner_optimizer.rs` and the
    /// SS warning in `api.rs`.
    pub fn has_ss_doses(&self) -> bool {
        self.doses.iter().any(|d| d.ss)
    }

    /// True when any dose is a *periodic* steady-state dose: flagged `SS=1`
    /// **and** carrying a positive dosing interval `II > 0`. This is the precise
    /// predicate the analytic-sensitivity gates use to decline steady-state
    /// combinations they don't yet handle (the dual SS-equilibration needs the
    /// `II` recurrence). Distinct from [`has_ss_doses`](Self::has_ss_doses),
    /// which tests the `SS` flag alone; the single source of truth for the
    /// `d.ss && d.ii > 0.0` gate scan shared by `ode_provider.rs` and
    /// `estimation/inner_optimizer.rs`.
    pub fn has_periodic_ss_dose(&self) -> bool {
        self.doses.iter().any(|d| d.ss && d.ii > 0.0)
    }

    /// True when every dose carries concrete (`Fixed`) `rate`/`duration` — i.e.
    /// no dose is still a modeled NONMEM coded `RATE` awaiting
    /// `DoseEvent::resolve_rate`. The common case (no coded doses) is `true`,
    /// so the ODE resolve shadows return `Cow::Borrowed` and the analytical / AD
    /// tripwires pass. Single source of truth alongside [`DoseEvent::is_fixed`]
    /// (#324 / #383): a future coded variant changes "resolved" in one place.
    pub fn all_doses_fixed(&self) -> bool {
        self.doses.iter().all(|d| d.is_fixed())
    }

    /// True when any dose is a *rate-defined* infusion (`RATE>0` data or
    /// `RATE=-1` → `R{cmt}`), i.e. one whose infusion *window* bioavailability
    /// `F` reshapes (NONMEM scales the duration to `F·amt/rate`; #419). A
    /// duration-defined infusion (`RATE=-2`) is excluded — `F` scales its rate,
    /// not its window. Used to decide whether a cached
    /// [`crate::pk::event_driven::EventSchedule`] (whose break times bake in the
    /// window) would go stale as `F` varies across the inner search - the same
    /// reason [`CompiledModel::has_lagtime`] gates that cache.
    pub fn has_rate_defined_infusion(&self) -> bool {
        self.doses
            .iter()
            .any(|d| d.is_infusion() && matches!(d.infusion_def, InfusionDef::RateDefined))
    }

    /// Time of the first dose of the reset-occasion containing `obs_time`,
    /// used as the TAFD (time-after-first-dose) reference. For a subject with
    /// no resets this is just the earliest dose (the conventional TAFD origin);
    /// for stacked reset occasions it is the first dose at or after the most
    /// recent reset, so TAFD resets per occasion instead of measuring from the
    /// very first occasion across the shifted timeline (issue #195 review).
    /// `obs_time` is on the same (internal, possibly shifted) clock as
    /// `doses[*].time` and `reset_times`, so the result is correct regardless
    /// of any occasion shift. Returns `f64::INFINITY` when the occasion
    /// containing `obs_time` has no dose at or after its reset — which includes
    /// the no-doses-at-all case and a pure-reset (EVID=3) occasion with no
    /// subsequent dose; callers treat a non-finite result as an undefined TAFD
    /// (NaN). The search stops at the next reset that restarts `TIME` (#3612): an
    /// occasion with no dose before it (a washout) has no first dose, rather than the next
    /// period's. Both comparisons are exact: a reset tied with the record before it runs
    /// 1e-10 h after that record (#3470), so any slack moves the record across it.
    pub fn occasion_first_dose_time(&self, obs_time: f64) -> f64 {
        let seg_start = self
            .reset_times
            .iter()
            .copied()
            .filter(|&r| r <= obs_time)
            .fold(f64::NEG_INFINITY, f64::max);
        let end = self.period_bounds(obs_time).1;
        self.doses
            .iter()
            .map(|d| d.time)
            .filter(|&t| t >= seg_start && t < end)
            .fold(f64::INFINITY, f64::min)
    }

    /// Every per-record covariate snapshot of the subject — observation, dose, PK-only,
    /// reset and non-Gaussian endpoint rows — each a map some predictor reads at its
    /// record. Not the subject-static `covariates` map. The one list of record kinds for
    /// the covariate presence check (`population_carries`, #2671), so a kind cannot be
    /// left out of one caller and kept in another.
    pub(crate) fn record_maps(&self) -> impl Iterator<Item = &HashMap<String, f64>> {
        self.obs_covariates
            .iter()
            .chain(&self.dose_covariates)
            .chain(&self.pk_only_covariates)
            .chain(&self.reset_covariates)
            .chain(&self.endpoint_covariates)
    }

    /// The CMT of observation `j`, `1` (the reader's default) for a subject built
    /// without `obs_cmts`. The one source of the sdtab `CMT` column and the
    /// `[derived]` `CMT` built-in (#3445), so the two cannot disagree.
    pub(crate) fn obs_cmt(&self, j: usize) -> usize {
        self.obs_cmts.get(j).copied().unwrap_or(1)
    }

    /// Covariate snapshot at observation index `j`. Falls back to the
    /// subject-static `covariates` map when per-event snapshots aren't present.
    pub fn obs_cov(&self, j: usize) -> &HashMap<String, f64> {
        self.obs_covariates.get(j).unwrap_or(&self.covariates)
    }

    /// This subject's Gaussian observations plus its non-Gaussian records (time-to-event,
    /// discrete-state, count), which are disjoint: the count `min_obs_for_convergence_check`
    /// compares against (#2111). A Markov chain's first record is counted although no term
    /// scores it (the likelihood scores transitions), so a two-record Markov subject counts
    /// two for one scored transition. Measured on the
    /// Gaussian observations alone, a binary-only or time-to-event-only subject counted as
    /// having none, so its unconverged EBE was never counted and never warned about. The reader's
    /// "emptied by `[data_selection]`" test reads it too (#3148).
    pub(crate) fn n_scored_rows(&self) -> usize {
        self.observations.len() + self.obs_records.len()
    }

    /// The reader's per-row covariate snapshot, **aligned with [`Self::obs_records`]**, or
    /// `None` when there is none to align.
    ///
    /// [`Self::endpoint_covariates`] holds one LOCF snapshot per data row routed to a
    /// non-Gaussian endpoint, in reading order, taken after the row's own cells are read, so
    /// the snapshot of a state row carries that row's covariate values. It is empty when no
    /// covariate varies within the subject, and the baseline map is then exact. A
    /// discrete-state or count row yields exactly one record and one snapshot, so the two
    /// lists are parallel, unless the subject also carries time-to-event rows, which can
    /// yield zero or two records per row. Those subjects, and an in-memory subject whose
    /// snapshot length does not match, return `None`. `crate::model_checks::check_survival_tv_covariates`
    /// refuses such a subject when a predictor covariate varies, so `None` only ever stands
    /// for "the baseline is exact". Shared by the binary predictor (#2562) and the DTMM
    /// probabilities (#2473).
    pub(crate) fn record_covariate_snapshots(&self) -> Option<&[HashMap<String, f64>]> {
        let snaps = &self.endpoint_covariates;
        let aligned =
            !snaps.is_empty() && snaps.len() == self.obs_records.len() && !self.has_event_records();
        aligned.then_some(snaps.as_slice())
    }

    /// Whether any of [`Self::obs_records`] is a time-to-event record, the one kind a data
    /// row can yield zero or two of.
    pub(crate) fn has_event_records(&self) -> bool {
        #[cfg(feature = "survival")]
        {
            self.obs_records.iter().any(|r| matches!(r, ObsRecord::Event { .. }))
        }
        #[cfg(not(feature = "survival"))]
        {
            false
        }
    }

    /// `Vec::retain_mut` on [`Self::obs_records`] that keeps the per-record covariate
    /// snapshots aligned (#2562): when [`Self::record_covariate_snapshots`] lines up with
    /// the records, a dropped record drops its snapshot too. [`Self::record_rows`] (#3591)
    /// and [`Self::endpoint_occasions`] (#3586) stay parallel, or are cleared when they
    /// were not.
    #[cfg(feature = "survival")]
    pub(crate) fn retain_records(&mut self, mut keep: impl FnMut(&mut ObsRecord) -> bool) {
        let aligned = self.record_covariate_snapshots().is_some();
        let mut kept: Vec<bool> = Vec::with_capacity(self.obs_records.len());
        self.obs_records.retain_mut(|rec| {
            let k = keep(rec);
            kept.push(k);
            k
        });
        if aligned {
            let mut k = kept.iter();
            self.endpoint_covariates.retain(|_| k.next().copied().unwrap_or(true));
        }
        if self.record_rows.len() == kept.len() {
            let mut k = kept.iter();
            self.record_rows.retain(|_| *k.next().expect("`kept` is parallel to `record_rows`"));
        } else {
            self.record_rows.clear();
        }
        if self.endpoint_occasions.len() == kept.len() {
            let mut k = kept.iter();
            self.endpoint_occasions
                .retain(|_| *k.next().expect("`kept` is parallel to `endpoint_occasions`"));
        } else {
            self.endpoint_occasions.clear();
        }
    }

    /// The sdtab `OCC` of this subject's endpoint rows, given in order as `(CMT, engine
    /// time, source row)` (#3586). A row that carries its data-file row (#3591) reads the
    /// label of the record from that row, through [`Self::record_rows`]: exact, and one
    /// map per subject. A row without one (an in-memory subject, a bundle written without
    /// `ROW`), or whose data row holds a record on another CMT or engine time (rows from
    /// another file layout than this population's), falls back to
    /// [`Self::endpoint_occasion_at`]. `NaN` where no single label is found, like an
    /// unlabelled Gaussian sample's.
    pub(crate) fn endpoint_occasion_cells(
        &self, rows: impl Iterator<Item = (usize, f64, Option<usize>)>,
    ) -> Vec<f64> {
        let n = self.obs_records.len();
        // Each data row's record `(CMT, engine time, label)`; `None` marks a data row
        // behind two records that differ in any of them.
        let mut by_row: HashMap<usize, Option<(usize, f64, u32)>> = HashMap::new();
        if self.endpoint_occasions.len() == n && self.record_rows.len() == n {
            let records = self.obs_records.iter().zip(&self.endpoint_occasions);
            for (&r, (rec, &occ)) in self.record_rows.iter().zip(records) {
                let (cmt, t) = rec.cmt_and_time();
                let cell = by_row.entry(r).or_insert(Some((cmt, t, occ)));
                if *cell != Some((cmt, t, occ)) {
                    *cell = None;
                }
            }
        }
        rows.map(|(cmt, t, row)| match row.filter(|_| !by_row.is_empty()).map(|r| by_row.get(&r)) {
            Some(Some(Some((c, u, occ)))) if (*c, *u) == (cmt, t) => Some(*occ),
            Some(Some(Some(_))) | None => self.endpoint_occasion_at(cmt, t),
            Some(_) => None,
        })
        .map(|occ| occ.map_or(f64::NAN, f64::from))
        .collect()
    }

    /// The occasion label of the endpoint record on `cmt` at engine time `t`, from
    /// [`Self::endpoint_occasions`] (#3586). `None`, like an unlabelled Gaussian sample's,
    /// when the labels do not line up with the records, when no record matches, or when
    /// two matching records carry different labels.
    pub(crate) fn endpoint_occasion_at(&self, cmt: usize, t: f64) -> Option<u32> {
        if self.endpoint_occasions.len() != self.obs_records.len() {
            return None;
        }
        let mut labels = self
            .obs_records
            .iter()
            .zip(&self.endpoint_occasions)
            .filter(|(r, _)| r.cmt_and_time() == (cmt, t))
            .map(|(_, &occ)| occ);
        let first = labels.next()?;
        labels.all(|occ| occ == first).then_some(first)
    }

    /// The covariate map record `r` of [`Self::obs_records`] is evaluated with: its own
    /// snapshot when `snaps` (this subject's [`Self::record_covariate_snapshots`], taken
    /// once per walk) aligns, else the baseline map.
    pub(crate) fn record_cov<'a>(
        &'a self, snaps: Option<&'a [HashMap<String, f64>]>, r: usize,
    ) -> &'a HashMap<String, f64> {
        snaps.and_then(|s| s.get(r)).unwrap_or(&self.covariates)
    }

    /// Covariate snapshot at dose index `k`. Same fallback as `obs_cov`.
    pub fn dose_cov(&self, k: usize) -> &HashMap<String, f64> {
        self.dose_covariates.get(k).unwrap_or(&self.covariates)
    }

    /// The `TIME` a *record-level* expression sees at observation index `j`: the
    /// raw data-file time ([`Subject::obs_raw_times`]), falling back to the
    /// internal monotonic [`Subject::obs_times`] for in-memory subjects that
    /// don't carry it.
    ///
    /// This is the user clock, and it is the convention every other per-record
    /// object already uses — sdtab/covtab `TIME`, `predict()`/`simulate()` `TIME`,
    /// `[derived]` integral windows, and the custom residual-magnitude model
    /// ([`CompiledModel::ruv_obs_mult`], documented as "matching what NONMEM's
    /// `$ERROR` sees"). A `[scaling]` Form C readout is the `$ERROR` twin — it is
    /// anchored against NONMEM's `$ERROR` in
    /// `tests/scaling_time_readout_nonmem_anchor.rs` — so it reads the same clock
    /// (#1028). The two differ for subjects with stacked reset occasions whose
    /// data TIME restarts, where `obs_times` is the shifted integrator timeline,
    /// and by one ULP for an observation the reader moved below a co-timed record
    /// to keep file order (#614, #1810); the integrator itself keeps using
    /// `obs_times`, exactly as NONMEM's `$DES` clock is not its `$ERROR` `TIME`.
    /// A level key or a message that names a record's time reads this (#1959).
    pub fn readout_time(&self, j: usize) -> f64 {
        written_time(&self.obs_times, &self.obs_raw_times, j)
    }

    /// The data-file row of observation `j` ([`Self::obs_rows`]); `None` for an
    /// in-memory subject.
    pub fn obs_row(&self, j: usize) -> Option<usize> {
        self.obs_rows.get(j).copied()
    }

    /// The data-file row of record `r` of [`Self::obs_records`] ([`Self::record_rows`]);
    /// `None` for an in-memory subject.
    pub fn record_row(&self, r: usize) -> Option<usize> {
        self.record_rows.get(r).copied()
    }

    /// The `TIME` `[individual_parameters]` (and a kappa `weight`) reads at observation
    /// `j`: the TIME as written, as NONMEM's `$PK` sees it (#1969). The same value as
    /// [`Subject::readout_time`]; the engines keep ordering and integrating on
    /// `obs_times`.
    pub(crate) fn param_time_obs(&self, j: usize) -> f64 {
        self.readout_time(j)
    }

    /// The `TIME` `[individual_parameters]` reads at pk-only record `m` (EVID=2 or
    /// EVID=0/MDV=1): [`Subject::pk_only_raw_times`], falling back to the engine
    /// clock `pk_only_times` for an in-memory subject (#1969).
    pub(crate) fn param_time_pk_only(&self, m: usize) -> f64 {
        written_time(&self.pk_only_times, &self.pk_only_raw_times, m)
    }

    /// The `TIME` `[individual_parameters]` reads at a dose or reset row at engine time
    /// `engine_t` (#1969). A row of a reset period that restarts `TIME` finds its
    /// written time in [`Subject::reset_period_times`]. An engine time with no row there
    /// (a dose the adaptive engine appended, a decision time) takes the offset of the
    /// latest row at or before it. Before the first shifted row, and for a subject
    /// with none, the engine clock is the written clock.
    pub(crate) fn param_time_at(&self, engine_t: f64) -> f64 {
        period_written_time(&self.reset_period_times, engine_t)
    }

    /// Engine minus written time over the segment that starts at engine time `t_start`
    /// (#1978): the offset the `[odes]` RHS subtracts from its clock to read `TIME` as
    /// written ([`TIME_OFFSET_SLOT`]), that of the latest [`Self::reset_period_times`] row at
    /// or before `t_start` ([`Self::param_time_at`]'s offset, taken exactly). Taken at the
    /// segment's start, never its end: a segment never spans a reset row, and a reset row at
    /// its end belongs to the next period. Exactly `0.0` before the first shifted row and for
    /// a subject with none.
    ///
    /// Generic so a walk can ask it at a time that moves with a lag: the comparison with
    /// each row goes through the branch API, so a recording type guards the row order
    /// instead of reading the time's value (which fails the recording, #2786).
    pub(crate) fn segment_time_offset<T: crate::sens::num::PkNum>(&self, t_start: T) -> f64 {
        use crate::sens::num::BranchCmp::Le;
        let table = &self.reset_period_times;
        let after = table.partition_point(|&(e, _)| T::from_f64(e).br_cmp(Le, t_start));
        after.checked_sub(1).map_or(0.0, |i| table[i].0 - table[i].1)
    }

    /// The restart period holding `t`: `[latest restart ≤ t, next restart)`, `(−∞, +∞)` for a
    /// subject with none (#3612). A reset that restarts `TIME` starts a new dose history for
    /// `TAFD` and `TAD`, so both read only the doses of this period. A restart row belongs to
    /// the period it opens, as in [`Self::segment_time_offset`]; dose membership is by record
    /// time ([`Self::in_period`]). Generic: compares through the branch API, as that does.
    pub(crate) fn period_bounds<T: crate::sens::num::PkNum>(&self, t: T) -> (f64, f64) {
        use crate::sens::num::BranchCmp::Le;
        let r = &self.restart_times;
        debug_assert!(
            r.iter().all(|x| self.reset_times.contains(x)),
            "every restart is a reset row: {r:?} vs {:?}",
            self.reset_times
        );
        let after = r.partition_point(|&e| T::from_f64(e).br_cmp(Le, t));
        (
            after.checked_sub(1).map_or(f64::NEG_INFINITY, |i| r[i]),
            r.get(after).copied().unwrap_or(f64::INFINITY),
        )
    }

    /// Whether dose `d` belongs to the restart period `bounds` ([`Self::period_bounds`]).
    pub(crate) fn in_period(bounds: (f64, f64), d: &DoseEvent) -> bool {
        bounds.0 <= d.time && d.time < bounds.1
    }

    /// The doses of `t`'s restart period with their lags (a lag `lags` does not hold reads
    /// `zero`), the dose history `TAD` reads there (#3611). Borrowed unchanged for a subject
    /// with no restart, so every reader is bit for bit as before.
    pub(crate) fn period_doses<'a, L: Clone>(
        &'a self, t: f64, lags: &'a [L], zero: L,
    ) -> (std::borrow::Cow<'a, [DoseEvent]>, std::borrow::Cow<'a, [L]>) {
        use std::borrow::Cow;
        if self.restart_times.is_empty() {
            return (Cow::Borrowed(&self.doses), Cow::Borrowed(lags));
        }
        let b = self.period_bounds(t);
        let (doses, lags) = self
            .doses
            .iter()
            .enumerate()
            .filter(|(_, d)| Self::in_period(b, d))
            .map(|(i, d)| (d.clone(), lags.get(i).cloned().unwrap_or_else(|| zero.clone())))
            .unzip();
        (Cow::Owned(doses), Cow::Owned(lags))
    }

    /// Whether an observation falls in a dose history with no dose (#3612): the subject's
    /// first period, or a restart period, with an observation and no dose. `TAFD` and `TAD`
    /// have no value there.
    pub(crate) fn observes_a_dose_free_period(&self) -> bool {
        std::iter::once(f64::NEG_INFINITY).chain(self.restart_times.iter().copied()).any(|start| {
            let b = self.period_bounds(start);
            self.obs_times.iter().any(|&t| b.0 <= t && t < b.1)
                && !self.doses.iter().any(|d| Self::in_period(b, d))
        })
    }

    /// The `TAFD` anchor the `[odes]` RHS reads at `t`: the first dose of `t`'s restart period
    /// (#3612), `NaN` when it has none (a dose-free subject, or a washout period). The
    /// subject's first dose for a subject with no restart. Constant within a period, so it
    /// changes only at a restart row, which is already a segment break.
    pub(crate) fn segment_tafd_anchor<T: crate::sens::num::PkNum>(&self, t: T) -> f64 {
        let b = self.period_bounds(t);
        let first = self
            .doses
            .iter()
            .filter(|d| Self::in_period(b, d))
            .map(|d| d.time)
            .fold(f64::INFINITY, f64::min);
        if first.is_finite() {
            first
        } else {
            f64::NAN
        }
    }

    /// The `TIME` `[individual_parameters]` reads at dose `k`: its own row's
    /// ([`Self::param_time_at`]), or for an `ADDL`-implied dose the governing record's
    /// (#1909, [`ImpliedDose`]). The parent's, for an implied dose's lag, is this at
    /// [`Self::implied_dose_parent`].
    pub(crate) fn dose_param_time(&self, k: usize) -> f64 {
        let d = &self.doses[k];
        match d.implied {
            Some(i) => i.param_time,
            None => self.param_time_at(d.time),
        }
    }

    /// The engine time whose occasion (decision window) dose `k` runs under on the adaptive
    /// path: its own, or for an `ADDL`-implied dose the governing record's (#2371,
    /// [`ImpliedDose::gov_time`]), as [`Self::dose_param_time`] reads that record's `TIME`.
    pub(crate) fn dose_occasion_time(&self, k: usize) -> f64 {
        let d = &self.doses[k];
        d.implied.map_or(d.time, |i| i.gov_time)
    }

    /// The explicit dose whose `ADDL` implies dose `k` (#1909), whose `$PK` gives `k`
    /// its lag. `None` for a dose record, and for an index that does not name an
    /// earlier explicit dose, which only a dose list edited after the read can hold.
    pub(crate) fn implied_dose_parent(&self, k: usize) -> Option<usize> {
        let p = self.doses.get(k)?.implied?.parent;
        (p < k && self.doses[p].implied.is_none()).then_some(p)
    }

    /// Whether observations `j` and `k` are one instant: see [`same_instant`].
    pub(crate) fn same_instant(&self, j: usize, k: usize) -> bool {
        same_instant(&self.obs_times, j, k)
    }

    /// Time after dose at observation `j`, from the data alone — no lag time,
    /// steady-state aware (a `SS` dose with an interval contributes the most
    /// recent implied dose time) — with the **dose-group convention for a dose
    /// and an observation at the same time**: an observation at exactly the time of
    /// a non-`SS` dose belongs to the *previous* dose, whichever side of the
    /// dose record it sits on, so a trough drawn at the dosing time reads
    /// `TAD = II` rather than `0`; at the first dose that is dose group `0`
    /// below. An observation at the time of an `SS` dose follows record order:
    /// listed after the dose it stays with it (`TAD = 0`), listed before it
    /// belongs to the previous dose (#3422). This is what the `TAD` built-in of
    /// an `[error_model]` magnitude expression reads and what `ruvsearch` cuts
    /// its time-varying candidates on (#1182); `ferx-search`'s tests compare it
    /// with the reference implementation that tool follows.
    ///
    /// An observation **before the first dose** is dose group `0`: the time
    /// accumulates within each dose group, so a pre-dose record reads its offset
    /// from the subject's *first* pre-dose record — `0` for a single baseline sample,
    /// never `NaN`. (A subject with no dose at all is one such group, so its
    /// every observation reads time since the first record.) The pre-dose
    /// anchor is the earliest observation, `EVID=2` or reset record ahead of
    /// the first dose. Never `NaN` for an in-range `j`; a `NaN` here would
    /// fail the model at `check_residual_magnitude` for a dataset with a
    /// baseline sample, and put those rows in the late group of a
    /// time-varying candidate.
    ///
    /// It is deliberately **not** the sdtab `TAD` column's convention. That
    /// column follows NONMEM's record order — the dose is applied first at a
    /// shared time, so the same trough reads `0` — which is also how ferx's
    /// predictor breaks the tie; see `time_after_dose_at_or_before`.
    pub fn time_after_dose(&self, j: usize) -> f64 {
        match self.obs_times.get(j) {
            Some(&obs_t) => self.time_after_dose_at(obs_t),
            None => f64::NAN,
        }
    }

    /// [`Self::time_after_dose`] at engine time `obs_t`, which need not be an
    /// observation of this subject: the adaptive controller's assay reads it at a
    /// decision time (#2741), on the record of doses realized so far. At an
    /// observation's time it is that observation's value, bit for bit. Never `NaN`
    /// for a finite `obs_t`: with no dose at or before it, the time since the
    /// earliest record ahead of the first dose, `obs_t` itself counted.
    pub(crate) fn time_after_dose_at(&self, obs_t: f64) -> f64 {
        let tad = self.data_tad_at(obs_t, DataTadTie::DoseGroup);
        if tad.is_finite() {
            return tad;
        }
        self.pre_dose_tad_at(obs_t)
    }

    /// Dose group `0` at engine time `obs_t`: the time since the
    /// subject's first record ahead of the first dose. See
    /// [`Self::time_after_dose`].
    ///
    /// `obs_t` is folded into the minimum. Through [`Self::time_after_dose`] that
    /// changes nothing, since `obs_t` is then an observation ahead of the first dose
    /// and already in the set. At a decision time with no record there it is what
    /// keeps the value at `0` rather than negative: a decision at `0` on records from
    /// `1` would otherwise read `−1` (#2741).
    fn pre_dose_tad_at(&self, obs_t: f64) -> f64 {
        let first_dose = self.doses.iter().map(|d| d.time).fold(f64::INFINITY, f64::min);
        let first_record = self
            .obs_times
            .iter()
            .chain(self.pk_only_times.iter())
            .chain(self.reset_times.iter())
            .copied()
            .filter(|&t| t < first_dose - 1e-12)
            .fold(obs_t, f64::min);
        obs_t - first_record
    }

    /// The sdtab `TAD` fallback: time after the last dose **at or before**
    /// observation `j`, NONMEM's record-order convention (a dose record ahead
    /// of an observation at the same `TIME` is the most recent dose, `TAD =
    /// 0`) and the same tie rule as the lag-aware `tad_at_time` in
    /// `api/output_columns.rs`. Steady-state aware, no lag time, `NaN` before
    /// the first dose. See [`Self::time_after_dose`] for why the `TAD`
    /// built-in reads the same-time trough differently.
    ///
    /// The tie is decided on the engine clock with an exact `≤`: the reader
    /// already puts a sample listed before its co-timed dose one ULP earlier
    /// (#614/#1810), so this reads the previous dose there, the same history the
    /// row's `PRED` comes from (#3422). Never negative.
    pub(crate) fn time_after_dose_at_or_before(&self, j: usize) -> f64 {
        match self.obs_times.get(j) {
            Some(&obs_t) => self.sdtab_tad_at(obs_t),
            None => f64::NAN,
        }
    }

    /// The sdtab `TAD` fallback at engine time `t`, the kernel of
    /// [`Self::time_after_dose_at_or_before`]. A binary or count record reads it at its
    /// own engine time, which the reader moves at a co-timed dose as it moves a
    /// Gaussian sample (#2568), so both rows at one record position carry the same
    /// value (#3586).
    pub(crate) fn sdtab_tad_at(&self, t: f64) -> f64 {
        self.data_tad_at(t, DataTadTie::RecordOrder)
    }

    /// The sdtab `TAFD` at engine time `t`: time after the first dose of the occasion
    /// holding `t` ([`Self::occasion_first_dose_time`]), `NaN` when that occasion has no
    /// dose. Negative before the occasion's first dose. The one source of the column for
    /// Gaussian and discrete rows, and of ferx-core's `tafd_tad_for_subject` (#3586).
    pub(crate) fn sdtab_tafd_at(&self, t: f64) -> f64 {
        let first_dose = self.occasion_first_dose_time(t);
        if first_dose.is_finite() {
            t - first_dose
        } else {
            f64::NAN
        }
    }

    /// The one data-TAD kernel behind both conventions. `tie` decides which
    /// doses at or near the observation's time count; see [`DataTadTie`]. Only the doses
    /// of `obs_t`'s restart period count (#3611): `NaN` before that period's first dose,
    /// as before a subject's.
    fn data_tad_at(&self, obs_t: f64, tie: DataTadTie) -> f64 {
        let start = self.period_bounds(obs_t).0;
        let last_eff = self
            .doses
            .iter()
            .filter(|d| d.time >= start)
            .filter(|d| match tie {
                DataTadTie::RecordOrder => d.time <= obs_t,
                DataTadTie::DoseGroup if d.ss => d.time <= obs_t,
                DataTadTie::DoseGroup => d.time < obs_t - 1e-12,
            })
            .map(|d| {
                if d.ss && d.ii > 0.0 {
                    let elapsed = obs_t - d.time;
                    obs_t - elapsed.rem_euclid(d.ii)
                } else {
                    d.time
                }
            })
            .fold(f64::NEG_INFINITY, f64::max);
        if last_eff.is_finite() {
            obs_t - last_eff
        } else {
            f64::NAN
        }
    }

    /// Covariate snapshot at pk-only record index `m` (an EVID=2 or
    /// EVID=0/MDV=1 row). Same fallback as the others — for time-constant
    /// covariates this returns the subject-static map, and since #1809 such a
    /// subject routinely carries `pk_only_times` with no snapshots.
    pub fn pk_only_cov(&self, m: usize) -> &HashMap<String, f64> {
        self.pk_only_covariates.get(m).unwrap_or(&self.covariates)
    }

    /// Covariate snapshot at EVID=3/4 row index `r`. Same fallback as the others —
    /// for time-constant covariates this returns the subject-static map.
    ///
    /// The reader's invariant is `reset_covariates.len() ∈ {0, reset_times.len()}`, empty
    /// exactly when the subject has no time-varying covariate, so the fallback is only ever
    /// taken on a subject where it is also the right answer. An in-memory `Subject` that
    /// sets `reset_times` without `reset_covariates` gets the subject-static map — which is
    /// what most fixtures want, and why this is a fallback rather than an index.
    ///
    /// An EVID=3/4 row **is** a NONMEM data record: `$PK` runs at it, so an
    /// `[odes] init(state) = <expr>` re-seeded at the reset is evaluated with *this*
    /// row's values, not the preceding record's (#1133).
    pub fn reset_cov(&self, r: usize) -> &HashMap<String, f64> {
        self.reset_covariates.get(r).unwrap_or(&self.covariates)
    }

    /// Names of covariates whose value **varies within this subject**, i.e. is
    /// not constant across the subject-static baseline (`covariates`) and the
    /// per-observation / per-dose / per-EVID2 / reset / endpoint LOCF
    /// snapshots. Returns an empty vector when the subject has no time-varying
    /// covariates (the common case — snapshots are empty or all equal).
    ///
    /// This is the *which-covariate* companion to the boolean
    /// [`has_tv_covariates`](Self::has_tv_covariates): guards that only care
    /// whether a *specific* referenced covariate varies (e.g. survival hazards,
    /// #741) intersect this set with their reference list, rather than rejecting
    /// on the mere presence of any time-varying covariate. Unlike
    /// `has_tv_covariates`, it also inspects `pk_only_covariates` (EVID=2 rows),
    /// so a covariate that changes only on an "other event" row is detected.
    /// Names are returned sorted for a deterministic diagnostic.
    pub fn time_varying_covariate_names(&self) -> Vec<String> {
        // First value seen per covariate; a later differing value marks it varying.
        let mut first_seen: HashMap<&str, f64> = HashMap::new();
        let mut varying: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        // Seeded with the subject-static map (#1854): it is the baseline every
        // "evaluate `$PK` once at the start" path reads (the inhomogeneous CTMM solve,
        // the survival hazards), and the reader takes it from the first finite value on
        // *any* row — including one later dropped by `[data_selection]` or skipped for a
        // missing DV, which leaves no snapshot behind. A covariate whose every retained
        // snapshot differs from that baseline is therefore time-varying for those paths.
        let snapshots = std::iter::once(&self.covariates)
            .chain(self.obs_covariates.iter())
            .chain(self.dose_covariates.iter())
            .chain(self.pk_only_covariates.iter())
            // EVID=3/4 rows too (#1133): a reset row's `$PK` seeds `[odes] init(...)`, so a
            // covariate that steps only on a reset row is load-bearing and must be reported
            // as varying — the same reason `pk_only_covariates` is chained here.
            .chain(self.reset_covariates.iter())
            // Endpoint rows (CTMM states, TTE events; #1854): the subject's baseline can
            // come from one, and a change there is a change in the data.
            .chain(self.endpoint_covariates.iter());
        for snap in snapshots {
            for (name, &val) in snap {
                match first_seen.get(name.as_str()) {
                    // Exact inequality is correct: values are LOCF copies of the
                    // parsed CSV f64, so a genuine change differs bit-for-bit and a
                    // carried-forward value is identical. A NaN covariate (which
                    // should not occur) compares unequal and is conservatively flagged.
                    Some(&prev) if prev != val => {
                        varying.insert(name.clone());
                    }
                    Some(_) => {}
                    None => {
                        first_seen.insert(name.as_str(), val);
                    }
                }
            }
        }
        varying.into_iter().collect()
    }
}

/// Summary of records excluded by `[data_selection]` `ignore`/`accept` rules.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Default)]
pub struct ExclusionSummary {
    /// Subject IDs that had all records removed (zero doses and observations remaining).
    pub excluded_subject_ids: Vec<String>,
    /// Number of observation records (EVID==0, MDV==0) excluded.
    pub n_obs_excluded: usize,
    /// The distinct **resolved** compartments of the excluded records this same summary
    /// counts in [`Self::n_obs_excluded`], ascending. Empty when the clauses removed no
    /// such record.
    ///
    /// The count alone cannot say *what* a filter took away, and that is the question a
    /// per-CMT diagnostic has to answer: `W_PER_CMT_UNMATCHED` names `[data_selection]`
    /// as a possible cause only when a compartment it removed is one of the unmatched
    /// entries, so `ignore = CMT == 3` is not offered as the reason a `[CMT=2]` entry is
    /// dead (#1405).
    ///
    /// **Not the same set as `Subject::obs_cmts`**, and the difference is not an
    /// oversight. Classification happens where the filter runs, before the reader has
    /// decided whether a row becomes a scored observation: an `EVID=0, MDV=0` row whose
    /// `DV` is `.` is counted here and then dropped by the reader's default
    /// `MissingDvPolicy::Skip`, and a row on a declared TTE / discrete-state / count
    /// endpoint is routed to `Subject::obs_records` instead. Re-deciding that here would be a second copy of a predicate the reader
    /// owns, so this field reports what it can see and its consumers claim no more than
    /// that (#1456 review r2).
    pub obs_cmts_excluded: Vec<usize>,
    /// Number of dose records (EVID 1/4) excluded.
    pub n_dose_excluded: usize,
    /// Number of other records excluded that are neither a scored observation
    /// nor a dose — EVID==2 (other event), EVID==3 (reset), missing-DV
    /// observation rows (EVID==0, MDV==1), and records whose type could not be
    /// read (an `EVID`, `MDV` or EVID-inferring `AMT` cell that is not a number)
    /// that a `[data_selection]` rule removed without reading that cell (#1501).
    /// Tracked so the reported counts sum to every excluded record and the
    /// summary can't read all-zeros while rows were dropped.
    pub n_other_excluded: usize,
    /// Total CSV records read before any filtering.
    pub n_records_total: usize,
    /// `ignore` / `ignore_subjects` clauses that matched at least one record,
    /// in declaration order.
    pub fired_ignore: Vec<String>,
    /// `accept` clauses that rejected at least one record, in declaration order.
    pub fired_accept: Vec<String>,
}

/// A collection of subjects
#[derive(Debug, Clone)]
pub struct Population {
    pub subjects: Vec<Subject>,
    pub covariate_names: Vec<String>,
    pub dv_column: String,
    /// All column headers from the data CSV in original order (ID, TIME, DV, AMT, ...,
    /// covariates). Preserved verbatim so downstream consumers can echo a NONMEM-style
    /// `$INPUT` line. Empty for in-memory `Population` values that were not read from a file.
    pub input_columns: Vec<String>,
    /// Present when `[data_selection]` rules were applied; `None` when no filtering
    /// was requested or the population was constructed in-memory.
    pub exclusions: Option<ExclusionSummary>,
    /// Non-fatal warnings generated while reading the dataset (e.g. ADDL with missing II,
    /// unparseable OCC values). Propagated into `FitResult.warnings` by `fit()`.
    pub warnings: Vec<String>,
}

impl Population {
    /// The id whose second subject comes first in population order, with the 1-based
    /// positions of its first two subjects (#3469): `1, 2, 3, 2, 1` gives id 2 at 2 and 4. The data reader starts a new
    /// subject wherever `ID` changes, as NONMEM does, so rows of one ID separated by
    /// another ID's rows are two subjects with one id.
    pub(crate) fn repeated_id(&self) -> Option<(&str, usize, usize)> {
        let mut first: HashMap<&str, usize> = HashMap::with_capacity(self.subjects.len());
        for (i, s) in self.subjects.iter().enumerate() {
            if let Some(&j) = first.get(s.id.as_str()) {
                return Some((&s.id, j + 1, i + 1));
            }
            first.insert(&s.id, i);
        }
        None
    }

    /// Gaussian observations only. A binary, count, Markov or time-to-event record
    /// is not one; [`Self::n_scored_records`] counts those too.
    pub fn n_obs(&self) -> usize {
        self.subjects.iter().map(|s| s.observations.len()).sum()
    }

    /// Every record the fit scores: Gaussian observations plus non-Gaussian records
    /// (time-to-event, discrete-state, count), summed over
    /// `Subject::n_scored_rows`. The `n` of the BIC, `FitResult::n_obs` and the
    /// "N observations" log lines, so an endpoint-only fit no longer reports 0 (#3232).
    pub fn n_scored_records(&self) -> usize {
        self.subjects.iter().map(Subject::n_scored_rows).sum()
    }

    /// Drop per-event covariate snapshots that don't carry any
    /// variation in covariates the model actually references.
    ///
    /// The data reader populates `dose_covariates` / `obs_covariates` /
    /// `pk_only_covariates` whenever *any* non-standard CSV column
    /// varies within a subject — including pure time-tracker columns
    /// like `DAY` or `STIME` that no model expression touches. The
    /// downstream prediction path then takes the heavy event-driven
    /// route (one `pk_param_fn` call per event, plus state propagation
    /// across each interval) instead of the analytical superposition
    /// fast path that runs `pk_param_fn` once per subject. This pre-fit
    /// pass clears the snapshots for any subject whose model-referenced
    /// covariates are all time-constant, so the existing
    /// `has_tv_covariates()`-based dispatcher routes those subjects
    /// through the fast path automatically.
    ///
    /// The prune decides only the route, never a value: `fit()`'s `[derived]` and
    /// `[output]` pass reads covariate values from the population as read, before
    /// this prune, so a time-varying column read only there keeps its per-row
    /// values (#3456).
    ///
    /// Returns the number of subjects whose snapshots were cleared
    /// (for diagnostic / warning purposes).
    pub fn prune_irrelevant_tv_covariates(&mut self, referenced: &[String]) -> usize {
        let mut pruned = 0;
        for subj in &mut self.subjects {
            if subj.dose_covariates.is_empty()
                && subj.obs_covariates.is_empty()
                && subj.pk_only_covariates.is_empty()
                && subj.reset_covariates.is_empty()
            {
                continue; // already on the fast path
            }
            let mut any_relevant_tv = false;
            'covs: for cov in referenced {
                let base = subj.covariates.get(cov).copied();
                for snap in subj
                    .dose_covariates
                    .iter()
                    .chain(subj.obs_covariates.iter())
                    .chain(subj.pk_only_covariates.iter())
                    // EVID=3/4 rows are records (#1133): a covariate that differs from the
                    // subject-static baseline ONLY on a reset row still changes the
                    // `[odes] init(...)` re-seed, so pruning on the other three alone would
                    // clear the snapshots, drop the subject to the constant fast path, and
                    // silently restore the pre-#1133 answer for exactly that dataset.
                    .chain(subj.reset_covariates.iter())
                {
                    if snap.get(cov).copied() != base {
                        any_relevant_tv = true;
                        break 'covs;
                    }
                }
            }
            if !any_relevant_tv {
                subj.dose_covariates.clear();
                subj.obs_covariates.clear();
                subj.pk_only_covariates.clear();
                // Cleared together with the rest, or the subject would be left in a state no
                // reader produces — empty dose/obs snapshots (so `has_tv_covariates()` is
                // false and `compute_event_pk_params_into` takes the constant branch) while
                // `reset_cov(r)` still returns a per-row map that `predict_iov` and the
                // sensitivity seeders read directly. FOCEI and IMP would then re-seed the
                // same subject from different covariates.
                subj.reset_covariates.clear();
                pruned += 1;
            }
        }
        pruned
    }
}

/// Whether a declared covariate is continuous or categorical.
///
/// Both kinds are carried as `f64` in the data path (categoricals must be
/// numerically coded — see [`CovariateDecl`]). The distinction is metadata for
/// downstream consumers (R-side summary statistics, covariate-search
/// algorithms) that treat the two differently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CovariateKind {
    Continuous,
    Categorical,
}

impl CovariateKind {
    /// Lowercase label used in the `[covariates]` block and in output.
    pub fn label(&self) -> &'static str {
        match self {
            CovariateKind::Continuous => "continuous",
            CovariateKind::Categorical => "categorical",
        }
    }
}

/// One entry from the optional `[covariates]` DSL block: a dataset column the
/// modeller declares as a covariate, tagged continuous or categorical. This is
/// a declaration of *availability* — it does not imply the covariate is used in
/// the structural model.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CovariateDecl {
    /// Column name, case-sensitive, matching the CSV header.
    pub name: String,
    pub kind: CovariateKind,
    /// Declared levels of a categorical covariate — `SEX categorical(levels =
    /// [0, 1])`. `None` for a continuous covariate, and for a categorical one
    /// declared without levels (legal on its own; only a `[covariate_model]`
    /// `categorical(...)` relation needs them).
    #[serde(default)]
    pub levels: Option<CovariateLevels>,
}

/// Where the levels of a categorical covariate come from.
///
/// Expanding `categorical(ref = …)` into one θ per non-reference level needs
/// the level set *at parse time*, so silently reading it off the dataset would
/// make the generated θ vector — its length, its names, its order — a property
/// of the data rather than of the model file. [`CovariateLevels::Auto`] is the
/// opt-in to exactly that, and like a symbolic centering statistic it leaves
/// the relation unresolved until [`crate::covariate_stats::bind_covariate_stats`] has seen
/// the population.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CovariateLevels {
    /// `levels = [0, 1]` — stated in the file, in the order written.
    Declared(Vec<f64>),
    /// `levels = auto` — discovered from the data, ascending.
    Auto,
}

impl CovariateLevels {
    /// The declared levels, or `None` for `auto` (not yet resolved).
    pub fn declared(&self) -> Option<&[f64]> {
        match self {
            CovariateLevels::Declared(v) => Some(v),
            CovariateLevels::Auto => None,
        }
    }
}

impl CovariateDecl {
    /// A declaration with no levels — the shape every `[covariates]` line had
    /// before `levels = [...]` existed.
    pub fn new(name: impl Into<String>, kind: CovariateKind) -> Self {
        CovariateDecl { name: name.into(), kind, levels: None }
    }
}

// ── `[covariate_model]` — declarative covariate relationships (#1111) ───────

/// The functional form of one `[covariate_model]` relation.
///
/// The five non-`Expr` continuous/categorical forms are the five PsN `scm`
/// states, so a model translated from an `scm` run has a form here for every
/// state it can be in:
///
/// | PsN state | ferx form |
/// |---|---|
/// | 1 `none` | [`CovariateForm::None`] |
/// | 2 `linear` (continuous) | [`CovariateForm::Linear`] |
/// | 2 `linear` (categorical) | [`CovariateForm::Categorical`] |
/// | 3 `hockey-stick` | [`CovariateForm::Hockey`] |
/// | 4 `exponential` | [`CovariateForm::Exponential`] |
/// | 5 `power` | [`CovariateForm::Power`] |
/// | arbitrary `[code]` | [`CovariateForm::Expr`] |
///
/// [`CovariateForm::LinearRelative`] and [`CovariateForm::Categorical2`] have
/// no PsN state number: each is an exact reparameterization of the state above
/// it — `θ_rel = c·θ_abs` for the former, `θ_cat2 = 1 + θ_cat` for the latter —
/// so the pair gives the same OFV on the same data and differs only in the
/// scale θ and its SE are reported on. `Categorical2` is Pharmpy MFL's `cat2`.
/// `#[non_exhaustive]`: adding a variant to a public enum breaks any downstream
/// exhaustive `match`, which is what made #1312's `Categorical2` a breaking
/// change rather than an additive one. Level grouping (`groups = [[1,2],[3,4]]`,
/// the out-of-scope note on that issue) is the next variant, so the attribute
/// goes in with the release that already breaks — from here on a new form is
/// genuinely additive. Variants stay constructible; only downstream exhaustive
/// matching is forbidden, so a caller writes a `_` arm.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CovariateForm {
    /// Factor `1`. Declares no θ and changes no expression — the point is that
    /// a search can write "tested, rejected" into the file and have the
    /// generated model round-trip through the parser unchanged.
    None,
    /// `1 + θ·(COV − c)`. θ carries the reciprocal of the covariate's units.
    Linear,
    /// `1 + θ·(COV/c − 1)`. Dimensionless θ; ferx extension.
    LinearRelative,
    /// `exp(θ·(COV − c))`.
    Exponential,
    /// `(COV/c)^θ`.
    Power,
    /// `COV <= b ? 1 + θ_lo·(COV − b) : 1 + θ_hi·(COV − b)` — two θ, so the
    /// relation→θ map is one-to-many from the start rather than retrofitted.
    Hockey,
    /// `1 + θ_k` at each non-reference level, `1` at the reference level.
    Categorical,
    /// `θ_k` at each non-reference level, `1` at the reference level — Pharmpy
    /// MFL's `cat2`. Same degrees of freedom as [`CovariateForm::Categorical`]
    /// (one θ per non-reference level) and an exact reparameterization of it
    /// (`θ_cat2 = 1 + θ_cat`); what moves is the **null**, from `θ = 0` to
    /// `θ = 1`, and with it the reading of `fix = v`.
    Categorical2,
    /// Verbatim ferx expression, the equivalent of PsN's `[code]` escape hatch.
    /// The string is the expression source with the surrounding quotes removed.
    Expr(String),
}

impl CovariateForm {
    /// The spelling used in the `[covariate_model]` block and in output.
    pub fn label(&self) -> &'static str {
        match self {
            CovariateForm::None => "none",
            CovariateForm::Linear => "linear",
            CovariateForm::LinearRelative => "linear_relative",
            CovariateForm::Exponential => "exponential",
            CovariateForm::Power => "power",
            CovariateForm::Hockey => "hockey",
            CovariateForm::Categorical => "categorical",
            CovariateForm::Categorical2 => "categorical2",
            CovariateForm::Expr(_) => "expr",
        }
    }

    /// Whether the form reads a categorical covariate. Cross-checked against
    /// the `[covariates]` declaration, so `categorical` on a column declared
    /// `continuous` (or a continuous form on a categorical column) is rejected
    /// rather than silently producing a factor keyed on a level that does not
    /// exist.
    pub fn is_categorical(&self) -> bool {
        matches!(self, CovariateForm::Categorical | CovariateForm::Categorical2)
    }
}

/// How a relation's effect combines with the parameter it acts on (#1313).
///
/// The default, and everything the block could express before, is
/// [`CovariateOp::Multiply`]: the effect is a factor on a top-level product.
/// [`CovariateOp::Add`] makes it a term added to the parameter instead —
/// `CL = TVCL * exp(ETA_CL) + θ·(WT − 70)`, the MFL `COVARIATE(CL, WT, lin, +)`
/// operator.
///
/// # ferx's additive effect is null-at-zero; Pharmpy's is not
///
/// Pharmpy reuses the *multiplicative* template under `+`, so its additive
/// linear effect adds `1 + θ·(WT − median)`: a covariate sitting at its centre
/// adds `1` to the parameter, and `θ = 0` is not "no effect". ferx drops that
/// leading `1` — `θ·(COV − c)` for `linear`, `exp(θ·(COV − c)) − 1` for
/// `exponential`, `(COV/c)^θ − 1` for `power`, `θ_k` per non-reference level
/// for `categorical` — so that θ = 0, a covariate at its centre and a *missing*
/// covariate all mean the same thing: no effect. The units work out too, which
/// they do not when a dimensionless `1` is added to a clearance.
///
/// The cost is that a model translated from Pharmpy with `+` does **not**
/// round-trip to the same equations; the two differ by a constant `1` on the
/// parameter. The MFL coverage check says so out loud rather than translating
/// silently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CovariateOp {
    /// `param * effect` — a factor on a top-level product, and the default.
    #[default]
    Multiply,
    /// `param + effect` — a term added to the parameter, null at `θ = 0`.
    Add,
}

impl CovariateOp {
    /// The spelling used in the `[covariate_model]` block and in output: `*`
    /// or `+`.
    pub fn label(&self) -> &'static str {
        match self {
            CovariateOp::Multiply => "*",
            CovariateOp::Add => "+",
        }
    }

    /// The value a relation contributes for a subject whose covariate is
    /// missing: `1` for a factor, `0` for an added term.
    ///
    /// Sharing one neutral element across both operators is the bug this
    /// method exists to prevent — a missing covariate under `+` would
    /// otherwise silently add `1` to the parameter.
    pub fn neutral(&self) -> f64 {
        match self {
            CovariateOp::Multiply => 1.0,
            CovariateOp::Add => 0.0,
        }
    }
}

/// The centering / breakpoint / reference constant of a relation, either a
/// literal or a statistic to be read off the dataset.
///
/// Requiring a literal would make every generated covariate model
/// dataset-specific, which defeats the automation this block exists for; so
/// PsN's data-derived statistics are spelled out symbolically here and resolved
/// by [`crate::covariate_stats::bind_covariate_stats`]. Recommendation for users: literals
/// for a final model (reproducible from the file alone), symbolic for an
/// automated search.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CovariateStat {
    Literal(f64),
    Median,
    Mean,
    Min,
    Max,
    /// The most common level — PsN's reference category for `categorical`.
    Mode,
}

impl CovariateStat {
    /// The spelling used in the block, for the echo of the *source* form
    /// alongside the resolved value.
    pub fn label(&self) -> String {
        match self {
            CovariateStat::Literal(v) => format!("{v}"),
            CovariateStat::Median => "median".into(),
            CovariateStat::Mean => "mean".into(),
            CovariateStat::Min => "min".into(),
            CovariateStat::Max => "max".into(),
            CovariateStat::Mode => "mode".into(),
        }
    }

    /// The literal value, when the statistic is one.
    pub fn literal(&self) -> Option<f64> {
        match self {
            CovariateStat::Literal(v) => Some(*v),
            _ => None,
        }
    }
}

/// One θ generated by a relation, with the init and bounds it is declared with.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CovariateTheta {
    /// `THETA_<PARAM>_<COV>`, with `_LO`/`_HI` for `hockey` and `_<LEVEL>` for
    /// `categorical` — or the name given explicitly after `=>`.
    pub name: String,
    pub init: f64,
    pub lower: f64,
    pub upper: f64,
    /// `true` when the relation carried `fix = v`; the θ is declared `FIX` at
    /// `init` and not estimated.
    pub fixed: bool,
    /// For `categorical`, the level this θ contrasts against the reference.
    pub level: Option<f64>,
}

/// One line of the `[covariate_model]` block, as structured data.
///
/// This is the machine-readable surface an SCM harness or an agent consumes: it
/// states what covariate model was run without anyone having to parse the
/// `.ferx` file. Relations are line-oriented and independent, so adding or
/// dropping one is a pure line insert/delete.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CovariateRelation {
    /// The `[individual_parameters]` name the effect acts on, e.g. `CL`.
    pub parameter: String,
    /// The `[covariates]` column, e.g. `WT`.
    pub covariate: String,
    pub form: CovariateForm,
    /// How the effect combines with the parameter — a factor (`*`, the
    /// default and the spelling every relation had before #1313) or an added
    /// term (`+`). Written as a trailing token on the block line.
    #[serde(default)]
    pub op: CovariateOp,
    /// `center = …` / `breakpoint = …` / `ref = …`, as written. `None` for
    /// `none` and `expr(...)`, which take no constant.
    pub center: Option<CovariateStat>,
    /// The value `center` resolved to. Equal to the literal when one was
    /// written; filled from the data by [`crate::covariate_stats::bind_covariate_stats`]
    /// when the statistic was symbolic; `None` while still unresolved.
    pub resolved_center: Option<f64>,
    /// `fix = v`, when given.
    pub fix: Option<f64>,
    /// The θ this relation declares: one for the single-slope forms, two for
    /// `hockey`, one per non-reference level for `categorical`, none for `none`
    /// and `expr(...)`. Empty while the relation is unresolved.
    pub thetas: Vec<CovariateTheta>,
    /// The block line verbatim, for the echo and for error messages.
    pub source_line: String,
}

impl CovariateRelation {
    /// Whether this relation still needs data-derived statistics before it can
    /// be desugared — a symbolic `center`/`ref`, or a form whose default
    /// bounds are functions of the covariate's median/min/max.
    ///
    /// An unresolved relation is **not** desugared into the expression, and
    /// every entry point rejects a model that still carries one, so it can
    /// never silently fit without the covariate effect it declares.
    pub fn needs_data(&self) -> bool {
        // `none` declares nothing and `expr(...)` is verbatim: neither has a
        // constant to resolve or a default bound to derive, so neither can be
        // held up by the absence of a dataset.
        if matches!(self.form, CovariateForm::None | CovariateForm::Expr(_)) {
            return false;
        }
        (self.center.is_some() && self.resolved_center.is_none()) || self.thetas.is_empty()
    }
}

/// The parsed, desugared `[covariate_model]` block.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CovariateModelSpec {
    pub relations: Vec<CovariateRelation>,
    /// The `[individual_parameters]` lines as they were rewritten — what
    /// `ferx check` and `ferx_model_show()` print, so the expression actually
    /// built is auditable against NONMEM.
    pub desugared_individual_parameters: Vec<String>,
    /// The `theta NAME(init, lower, upper)` lines appended to `[parameters]`.
    pub generated_thetas: Vec<String>,
}

impl CovariateModelSpec {
    /// The relations that could not be desugared for want of data-derived
    /// statistics. Non-empty means the model must be run through
    /// [`crate::covariate_stats::bind_covariate_stats`] before it can fit.
    pub fn unresolved(&self) -> Vec<&CovariateRelation> {
        self.relations.iter().filter(|r| r.needs_data()).collect()
    }
}

/// Summary statistics of one covariate over a dataset — what a symbolic
/// `center = median` / `ref = mode` / `levels = auto` resolves against (#1111).
///
/// Computed over **one value per subject** for a subject-static covariate, and
/// over every distinct value a subject takes for a time-varying one, matching
/// PsN's per-individual weighting: a subject with 40 samples must not drag the
/// median toward their own weight.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CovariateSummary {
    pub median: f64,
    pub mean: f64,
    pub min: f64,
    pub max: f64,
    /// The most common value — the reference level of a `categorical` relation.
    /// Ties break toward the smaller value, so the choice is reproducible.
    pub mode: f64,
    /// Distinct observed values, ascending — what `levels = auto` resolves to.
    pub levels: Vec<f64>,
}

impl CovariateSummary {
    /// The statistic `stat` names, or the literal it carries.
    pub fn value_of(&self, stat: CovariateStat) -> f64 {
        match stat {
            CovariateStat::Literal(v) => v,
            CovariateStat::Median => self.median,
            CovariateStat::Mean => self.mean,
            CovariateStat::Min => self.min,
            CovariateStat::Max => self.max,
            CovariateStat::Mode => self.mode,
        }
    }
}

/// One relation echoed on [`FitResult`], with the estimate and SE of each θ it
/// generated — the table a covariate search reads back after a fit.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CovariateRelationEstimate {
    pub parameter: String,
    pub covariate: String,
    /// [`CovariateForm::label`] of the relation's form.
    pub form: String,
    /// `center`/`breakpoint`/`ref` as written (`"median"`, `"70"`).
    pub center_source: Option<String>,
    /// …and the value it resolved to.
    pub center: Option<f64>,
    /// The body of an `expr("...")` relation — the expression that actually
    /// multiplied into the parameter. `None` for every other form, whose
    /// factor is determined by `form` + `center` + `thetas`. Without it `form:
    /// "expr"` says a hand-written factor ran but not which one, which is not
    /// enough for a caller to reproduce or report the model.
    pub expression: Option<String>,
    pub thetas: Vec<CovariateThetaEstimate>,
}

/// One θ of a [`CovariateRelationEstimate`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CovariateThetaEstimate {
    pub name: String,
    pub estimate: f64,
    /// `None` when no covariance step ran, or when the θ is `FIX`ed.
    pub se: Option<f64>,
    pub fixed: bool,
    /// For a `categorical` relation, the level this θ contrasts against the
    /// reference — carried over from [`CovariateTheta::level`]. `None` for
    /// every other form. Without it a caller with explicitly named θ cannot
    /// say which estimate belongs to which level without re-parsing the model.
    pub level: Option<f64>,
}

/// A single row of the [`CovariateTable`], echoing one input dataset record.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq)]
pub struct CovariateRow {
    pub id: String,
    /// `TIME` of the source row. `NaN` when the cell is not a number, which only a
    /// row `[data_selection]` removed can carry — on a kept row it fails the read.
    pub time: f64,
    /// EVID of the source row (0=obs, 1=dose, 2=other, 3=reset, 4=reset+dose). On
    /// a row `[data_selection]` removed, a cell that is not an EVID reads as 0.
    pub evid: u32,
    /// Covariate values, parallel to [`CovariateTable::names`]. A missing value
    /// (blank / `.` / `NA` in the source) is encoded as `f64::NAN`.
    pub values: Vec<f64>,
    /// Whether the record reached the fit: `false` when `[data_selection]`
    /// (`ignore`, `accept`, `ignore_subjects`) removed it, or removed every dose
    /// and observation of its subject, which drops the whole subject (#3369).
    pub used: bool,
}

/// Echo of the declared covariate columns from the input dataset, one row per
/// input record (including dose / EVID rows — unlike the observation-only
/// sdtab), including records `[data_selection]` removed, which carry
/// [`CovariateRow::used`] `= false`. Produced at data-read time when a `[covariates]` block is present,
/// and attached to [`FitResult::covariate_table`]. Missing values are
/// `f64::NAN`. Restricted to declared columns to bound memory.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Default, PartialEq)]
pub struct CovariateTable {
    /// Declared covariate names, in declaration order. Parallel to each row's
    /// `values` and to `kinds`.
    pub names: Vec<String>,
    /// Continuous/categorical tag per covariate, parallel to `names`.
    pub kinds: Vec<CovariateKind>,
    pub rows: Vec<CovariateRow>,
}

/// Between-subject variability matrix (Omega)
#[derive(Debug, Clone)]
pub struct OmegaMatrix {
    pub matrix: DMatrix<f64>,
    pub chol: DMatrix<f64>,
    pub eta_names: Vec<String>,
    pub diagonal: bool,
    /// Which (i,j) entries are free parameters (not structural zeros).
    /// Diagonal entries are always free. Off-diagonals are free only when
    /// both etas belong to the same `block_omega` declaration; cross-block
    /// and standalone-vs-block entries are structural zeros and stay false.
    /// Used by the SAEM M-step to zero sampling correlations that bleed into
    /// structurally-absent entries via `(1/N) Σ ηη^T`.
    pub free_mask: DMatrix<bool>,
    /// Per-eta: was this eta **declared inside** a `block_omega` /
    /// `block_kappa` line, rather than on its own `omega` / `kappa` line?
    ///
    /// Declaration provenance, which `free_mask` cannot supply: a **one-eta**
    /// `block_omega (ETA_CL) = [0.09]` is accepted, and has no off-diagonal, so
    /// it is indistinguishable from a standalone `omega ETA_CL` by covariance
    /// structure alone (#1394). Only a diagnostic that quotes the user's own
    /// spelling back at them needs this; every numerical path reads `free_mask`
    /// and `diagonal`, which are unchanged.
    ///
    /// Empty, or all-`false`, means "no block declaration is recorded" — which
    /// is the honest answer for every `OmegaMatrix` rebuilt from a bare matrix
    /// (`from_matrix`, and so the ferx-r entry points): there the caller passed
    /// numbers, not a declaration, so there is no spelling to preserve.
    /// `pub(crate)` on purpose: it is a diagnostic-wording aid, not public API,
    /// and nothing outside the crate builds an `OmegaMatrix` by struct literal.
    pub(crate) block_declared: Vec<bool>,
    /// The factor a **simulation** draws η from, when it differs from `chol`
    /// (#1605). `None` means "draw from `chol`", which is every positive-definite
    /// input.
    ///
    /// `Some` only when the input matrix had **structural zeros** — an η whose
    /// diagonal is exactly `0` and whose whole row and column are exactly `0`
    /// (`omega ETA ~ 0.0`, with or without `FIX`). The constructor regularises
    /// such a matrix by `+ 1e-8·I` so that `matrix`, `chol`, `inv` and `log_det`
    /// stay finite for the fit; that regularisation would draw the zero η with
    /// sd `1e-4` and add `1e-8` to every other η's variance too. This factor is
    /// built from the *input* instead: the non-zero sub-block factored on its
    /// own, the zero rows and columns left at exactly `0`. A genuinely indefinite
    /// input has no such split and stays `None`, drawing from `chol` as before.
    ///
    /// Read it through [`OmegaMatrix::sim_draw_factor`], never directly: that is
    /// where a zero carried by a fit's `1e-8` (which has no `sim_chol`) is
    /// recovered from the declaration. `pub(crate)` for the same reason as
    /// `block_declared`.
    pub(crate) sim_chol: Option<DMatrix<f64>>,
    /// Pre-computed Ω⁻¹. Cached at construction so per-call code paths
    /// (`individual_nll_into`, SAEM MH proposals) don't have to clone the
    /// matrix, run Cholesky, and invert on every evaluation.
    pub inv: DMatrix<f64>,
    /// Pre-computed `log|Ω| = 2·Σᵢ log(L_ii)`. Same motivation as `inv`.
    pub log_det: f64,
}

impl OmegaMatrix {
    pub fn from_matrix_with_mask(
        m: DMatrix<f64>, names: Vec<String>, diagonal: bool, free_mask: DMatrix<bool>,
    ) -> Self {
        let n = m.nrows();
        // If the input matrix is PD we use it as-is. If Cholesky fails we
        // regularise (eigenvalue floor) and switch to the regularised
        // matrix from here on, so `matrix`, `chol`, `inv`, and `log_det`
        // all describe the *same* matrix downstream — otherwise the
        // FOCE inner loop's eta_prior (read from `matrix`) would be
        // inconsistent with the cached `inv` (computed from `m_reg`).
        let (matrix, chol, inv, sim_chol) = match m.clone().cholesky() {
            Some(c) => (m, c.l(), c.inverse(), None),
            None => {
                // Taken from `m`, before the regularisation below touches it (#1605).
                let sim_chol = structural_zero_factor(&m);
                // Structural zeros alone made Ω singular: the floor goes on their diagonals and
                // nowhere else, so a `0 FIX` placeholder that stays no longer adds `1e-8` to the
                // other ηs' variances (#3150). Any other failure takes the eigenvalue floor.
                let m_reg = if sim_chol.is_some() {
                    let mut floored = m.clone();
                    for (i, _) in zero_rows(&m).iter().enumerate().filter(|(_, &z)| z) {
                        floored[(i, i)] = 1e-8;
                    }
                    floored
                } else {
                    let min_eig = m.clone().symmetric_eigen().eigenvalues.min();
                    let reg = if min_eig < 0.0 { -min_eig + 1e-8 } else { 1e-8 };
                    &m + DMatrix::identity(n, n) * reg
                };
                let c = m_reg.clone().cholesky().expect("Regularized matrix must be PD");
                (m_reg, c.l(), c.inverse(), sim_chol)
            }
        };
        // log|Ω| = 2·Σᵢ log(L_ii). Negative or zero diagonals shouldn't
        // happen post-regularisation but we fall back to f64::INFINITY so
        // downstream NLL code can short-circuit cleanly instead of NaNing.
        let mut log_det = 0.0;
        for i in 0..n {
            let lii = chol[(i, i)];
            if lii > 0.0 {
                log_det += lii.ln();
            } else {
                log_det = f64::INFINITY;
                break;
            }
        }
        log_det *= 2.0;
        Self {
            matrix,
            chol,
            eta_names: names,
            diagonal,
            free_mask,
            block_declared: vec![false; n],
            sim_chol,
            inv,
            log_det,
        }
    }

    /// Record which etas were declared inside a `block_omega` / `block_kappa`
    /// line (#1394). The parser is the only caller: it is the only place that
    /// has seen the declaration. A length that disagrees with the matrix
    /// dimension is ignored rather than panicking, since the field only steers
    /// how a diagnostic is worded.
    pub(crate) fn with_block_declared(mut self, block_declared: Vec<bool>) -> Self {
        if block_declared.len() == self.dim() {
            self.block_declared = block_declared;
        }
        self
    }

    pub fn from_matrix(m: DMatrix<f64>, names: Vec<String>, diagonal: bool) -> Self {
        let n = m.nrows();
        // Infer free_mask: diagonal entries always free; for non-diagonal
        // matrices, off-diagonals are free iff non-zero. This is the correct
        // inference when reconstructing an OmegaMatrix from a final estimate
        // matrix where the original block structure has already been imposed.
        // For initial parsing of `block_omega` declarations, use
        // `from_matrix_with_mask` directly so cross-block zeros are preserved.
        let mut free_mask = DMatrix::from_element(n, n, false);
        for i in 0..n {
            for j in 0..n {
                free_mask[(i, j)] = i == j || (!diagonal && m[(i, j)] != 0.0);
            }
        }
        Self::from_matrix_with_mask(m, names, diagonal, free_mask)
    }

    pub fn from_diagonal(variances: &[f64], names: Vec<String>) -> Self {
        let n = variances.len();
        let mut m = DMatrix::zeros(n, n);
        for i in 0..n {
            m[(i, i)] = variances[i];
        }
        Self::from_matrix(m, names, true)
    }

    /// Construct from a known lower-Cholesky factor `L` such that Ω = L Lᵀ.
    /// Avoids the Cholesky factorisation that `from_matrix*` runs, which the
    /// SAEM/FOCEI hot paths hit on every NLopt M-step and every outer
    /// iteration via `unpack_params`. Ω⁻¹ is computed from `L` directly:
    /// Ω⁻¹ = L⁻ᵀ L⁻¹, where L⁻¹ comes from one lower-triangular solve
    /// against the identity.
    pub fn from_chol_factor(
        l: DMatrix<f64>, names: Vec<String>, diagonal: bool, free_mask: DMatrix<bool>,
    ) -> Self {
        let n = l.nrows();
        let matrix = &l * l.transpose();
        // L⁻¹ via lower-triangular solve: L · X = I ⇒ X = L⁻¹.
        // `solve_lower_triangular(&I)` returns Some(_) iff L is non-singular;
        // L Lᵀ is PD by construction so a positive-diagonal L is guaranteed
        // unless the caller hands us a degenerate factor — fall back to a
        // full Cholesky on the materialised matrix in that degenerate case
        // so the cache is at least populated rather than panicking.
        let identity = DMatrix::<f64>::identity(n, n);
        let inv = match l.solve_lower_triangular(&identity) {
            Some(l_inv) => &l_inv.transpose() * &l_inv,
            None => matrix.clone().cholesky().expect("L Lᵀ should be PD by construction").inverse(),
        };
        let mut log_det = 0.0;
        for i in 0..n {
            let lii = l[(i, i)];
            if lii > 0.0 {
                log_det += lii.ln();
            } else {
                log_det = f64::INFINITY;
                break;
            }
        }
        log_det *= 2.0;
        Self {
            matrix,
            chol: l,
            eta_names: names,
            diagonal,
            free_mask,
            block_declared: vec![false; n],
            // A factor has no exact zero to preserve: a FIX-0 η reaches here as
            // `L_ii = 1e-4`, and `sim_draw_factor` recovers it from the declaration.
            sim_chol: None,
            inv,
            log_det,
        }
    }

    pub fn dim(&self) -> usize {
        self.matrix.nrows()
    }

    /// Per η: is it a structural zero of the matrix this was built from — a
    /// declared `~ 0.0`, diagonal and whole row/column exactly `0` (#1605)?
    /// All-`false` for a positive-definite input and for one built from a factor.
    pub(crate) fn structural_zeros(&self) -> Vec<bool> {
        let n = self.dim();
        match &self.sim_chol {
            Some(l) => (0..n).map(|i| l.row(i).iter().all(|&x| x == 0.0)).collect(),
            None => vec![false; n],
        }
    }

    /// The factor a simulation draws `η = L·z` from (#1605). Every draw site —
    /// `simulate`, `simulate_adaptive` and its verifier, the NPDE reference — goes
    /// through here, for η and κ alike, and still draws the full `z` vector, so the
    /// RNG stream is the same whichever factor comes back.
    ///
    /// `self` is the Ω being simulated from; `declared` / `declared_fixed` are the
    /// model's own declaration (`model.default_params`). A structural-zero η draws
    /// exactly `0` and every other η draws from its own variance, without the
    /// `1e-8` the constructor adds to keep the fit finite:
    ///
    /// - `self` carries its own zeros (`sim_chol`): the declared Ω simulated
    ///   directly, `FIX` or not.
    /// - `self` came from a fit, whose Ω holds the regularised `1e-8` rather than
    ///   the zero: an η is recovered as a zero when the declaration fixes it **and**
    ///   declares it `0` **and** `self` still holds it at the regularisation floor.
    ///   A `FIX` value never moves, so the declaration is the truth; the floor check
    ///   keeps a caller who supplies a real variance for that η from losing it.
    /// - Otherwise `chol`, borrowed, exactly as before.
    pub(crate) fn sim_draw_factor<'a>(
        &'a self, declared: Option<&OmegaMatrix>, declared_fixed: &[bool],
    ) -> std::borrow::Cow<'a, DMatrix<f64>> {
        use std::borrow::Cow;
        if let Some(l) = &self.sim_chol {
            return Cow::Borrowed(l);
        }
        let n = self.dim();
        let zeros: Vec<bool> = match declared.filter(|d| d.dim() == n) {
            Some(d) => d
                .structural_zeros()
                .iter()
                .enumerate()
                .map(|(i, &z)| {
                    z && declared_fixed.get(i).copied().unwrap_or(false)
                        && self.matrix[(i, i)] <= SIM_ZERO_RECOVERY_CEILING
                })
                .collect(),
            None => vec![false; n],
        };
        if !zeros.iter().any(|&z| z) {
            return Cow::Borrowed(&self.chol);
        }
        match factor_with_zeros(&self.matrix, &zeros) {
            Some(l) => Cow::Owned(l),
            None => Cow::Borrowed(&self.chol),
        }
    }
}

/// The largest diagonal a fit-carried Ω may hold on a `FIX`-ed declared zero and
/// still be read back as that zero by `OmegaMatrix::sim_draw_factor` (#1605).
/// A fit holds such an η at the constructor's `1e-8` floor, reached as
/// `exp(ln 1e-4)²`, which lands 10 ULP above `1e-8` (measured through the
/// parameterisation round trip; `a_fit_carried_fix_zero_is_recovered_from_the_declaration`
/// bounds it). Twice the floor clears that by ~1e-8 and stays far below any variance a
/// caller would supply on purpose; that test also pins a supplied `3e-8` as honoured.
pub const SIM_ZERO_RECOVERY_CEILING: f64 = 2e-8;

/// Which rows of `m` are structural zeros: the whole row and column exactly `0`.
fn zero_rows(m: &DMatrix<f64>) -> Vec<bool> {
    let n = m.nrows();
    (0..n).map(|i| (0..n).all(|j| m[(i, j)] == 0.0 && m[(j, i)] == 0.0)).collect()
}

/// `OmegaMatrix::sim_chol` for an input `m` whose Cholesky failed: `Some` when
/// `m` has structural zeros (diagonal exactly `0`, whole row and column exactly
/// `0`) and the rest factors on its own; `None` otherwise (#1605).
pub fn structural_zero_factor(m: &DMatrix<f64>) -> Option<DMatrix<f64>> {
    let zeros = zero_rows(m);
    if !zeros.iter().any(|&z| z) {
        return None;
    }
    factor_with_zeros(m, &zeros)
}

/// Lower Cholesky factor of `m` with the `zeros` rows and columns dropped,
/// scattered back to `n × n` with those rows and columns exactly `0`. `None` when
/// the remaining block is not positive definite. Off-diagonal entries between a
/// zero and a non-zero η are ignored: on a declared zero they are `0` by
/// definition, and on a fit-carried one they are the regularisation's residue.
pub fn factor_with_zeros(m: &DMatrix<f64>, zeros: &[bool]) -> Option<DMatrix<f64>> {
    let n = m.nrows();
    let keep: Vec<usize> = (0..n).filter(|&i| !zeros[i]).collect();
    let k = keep.len();
    let mut l = DMatrix::zeros(n, n);
    if k == 0 {
        return Some(l);
    }
    let sub = DMatrix::from_fn(k, k, |a, b| m[(keep[a], keep[b])]);
    let sub_l = sub.cholesky()?.l();
    for (a, &i) in keep.iter().enumerate() {
        for (b, &j) in keep.iter().enumerate() {
            l[(i, j)] = sub_l[(a, b)];
        }
    }
    Some(l)
}

/// Residual error parameters (Sigma)
#[derive(Debug, Clone)]
pub struct SigmaVector {
    pub values: Vec<f64>,
    pub names: Vec<String>,
}

/// Correlation between two named residual-error terms.
///
/// `sigma_i` and `sigma_j` index [`SigmaVector::values`]. The covariance used
/// at runtime is `rho * sigma_i * sigma_j`, so the existing positive SD
/// parameterization remains unchanged while off-diagonal residual covariance is
/// carried into subject-level R matrices.
///
/// A plain `block_sigma (...) = [...]` **estimates** `rho` (NONMEM `$SIGMA
/// BLOCK(n)` semantics, #847); `block_sigma (...) = [...] FIX` holds it at the
/// declared value. Which of the two applies is carried alongside the value in
/// [`ModelParameters::residual_correlation_fixed`], not in this struct, so the
/// serialized shape stays what `FitResult` consumers already parse.
///
/// "Holds it at the declared value" is exact, at any `|rho| < 1` the parser
/// accepts, and that had to be repaired to be true: the packer applied the
/// *estimation* rail — Fisher-z `|z| <= 3`, i.e. `|rho| <= 0.995_055` — to a
/// `FIX`-ed correlation as well as to a free one, so every declaration above it
/// collapsed onto that single value and the fit scored a covariance the model
/// file never wrote, with nothing reported (#1307). The rail governs only the
/// free case now. The free case keeps it, and it is not a defect there: a `rho`
/// running to `-0.999_93` on a 12-observation fixture is a degenerate optimum,
/// not an estimate — see `RHO_Z_BOUND`. A start past the rail is clamped onto it
/// and reported as `W_INIT_NOT_REPRESENTABLE`.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq)]
pub struct ResidualCorrelation {
    pub sigma_i: usize,
    pub sigma_j: usize,
    pub rho: f64,
}

/// The correlation structure of a `correlation <kind>(RHO) by COL` line (#1081).
///
/// Named after nlme's `corCompSymm` / `corAR1` / `corCAR1`.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidualSerialKind {
    /// Compound symmetry: every pair of rows in a block correlates by `ρ`.
    Cs,
    /// First-order autoregressive on the time-ordered rows of a block: rows `a`
    /// and `b` positions apart correlate by `ρ^a−b`, whatever the time between them.
    Ar1,
    /// Continuous-time first-order autoregressive (nlme's `corCAR1`): rows at data
    /// times `t_a` and `t_b` correlate by `ρ^|t_a − t_b|`, so the correlation decays
    /// with the time between them, not with how many rows lie in between.
    Car1,
}

impl ResidualSerialKind {
    /// The spelling the model file uses (`cs`, `ar1`, `car1`).
    pub fn keyword(self) -> &'static str {
        match self {
            ResidualSerialKind::Cs => "cs",
            ResidualSerialKind::Ar1 => "ar1",
            ResidualSerialKind::Car1 => "car1",
        }
    }
}

/// Within-group residual correlation declared by `correlation <kind>(RHO) by COL`
/// in `[error_model]` (#1081).
///
/// The rows of one subject that share a value of the `by` column(s) form one
/// residual block, with `R_jk = C_jk(ρ) · Σ_s c_{j,s} c_{k,s} σ_s²` off the
/// diagonal: `c` are the same magnitude- and `weight =`-scaled sigma loadings the
/// diagonal uses, so a weighted additive endpoint gets `R = σ² · W C W`. Rows in
/// different blocks, or of different subjects, are independent. `ρ` is the
/// ordinary θ `rho_theta`, so bounds, `FIX`, priors, SE and SIR apply to it
/// unchanged; the model reads it nowhere else.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq)]
pub struct ResidualSerial {
    pub kind: ResidualSerialKind,
    /// Index of `ρ` in θ.
    pub rho_theta: usize,
    /// The data columns whose combined value, within `ID`, names a block.
    pub by: Vec<String>,
}

/// Spread of a user-declared parameter prior (#254).
///
/// Exactly one form is given per prior. `Rse` is the ergonomic one the feature
/// exists for — a number read straight off a published parameter table — and
/// `Sd` is the escape hatch for a θ that can be negative, where a *relative*
/// standard error is meaningless.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq)]
pub enum PriorSpread {
    /// Relative standard error as a **fraction**. `rse = 25%` in the model file
    /// arrives here as `0.25`; the parser is what normalizes the two spellings,
    /// so nothing downstream has to know which one was written.
    Rse(f64),
    /// Absolute standard deviation, on the same scale the parameter was
    /// declared on.
    Sd(f64),
}

/// Which `[parameters]` family a prior is declared on (#254).
///
/// θ names and η names are separate namespaces, so a model may legally carry
/// `theta CL(…)` and `omega CL ~ 0.09` at once. Resolving a prior by name alone
/// cannot tell those apart, and both producers of a prior know which one was
/// meant — the parser saw the declaration the `prior(...)` was attached to, and
/// `[priors] from_fit` matched the source estimate on family as well as name. So
/// the family travels with the prior rather than being re-derived from a string.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParameterKind {
    Theta,
    Omega,
    Sigma,
    Kappa,
}

impl ParameterKind {
    /// The `[parameters]` keyword this family is declared with, for diagnostics.
    pub fn keyword(self) -> &'static str {
        match self {
            ParameterKind::Theta => "theta",
            ParameterKind::Omega => "omega",
            ParameterKind::Sigma => "sigma",
            ParameterKind::Kappa => "kappa",
        }
    }
}

/// A prior declared on one parameter, for penalized-ML / MAP estimation (#254).
///
/// Written inline next to the parameter it constrains:
///
/// ```text
/// [parameters]
///   theta TVCL(0.2, 0.001, 10.0)  prior(0.15, rse = 25%)
///   omega ETA_CL ~ 0.09           prior(0.09, rse = 40%)
/// ```
///
/// **`value` is on the scale the parameter was declared on** — a variance for a
/// bare `omega X ~ v`, an SD under `(sd)` — and so is a [`PriorSpread::Sd`].
/// That single rule is the whole user-facing convention: the RSE comes off the
/// same row of the same table as the value, and no conversion is ever asked for.
///
/// What the prior *becomes* — a normal on θ, a lognormal on θ, a lognormal on a
/// variance — is decided by how the parameter packs, not by this struct.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq)]
pub struct ParameterPrior {
    /// Name of the theta, omega/eta, sigma or kappa this prior applies to, as
    /// declared in `[parameters]`.
    pub name: String,
    /// Prior central value, on the declared scale.
    pub value: f64,
    /// Prior spread.
    pub spread: PriorSpread,
    /// Which family [`Self::name`] refers to, when the producer knew.
    ///
    /// `None` means "resolve by name alone", which is unambiguous for every
    /// model that does not reuse one name across two families and is what a
    /// caller building a prior by hand can always fall back to. `Some` is what
    /// the parser and `[priors] from_fit` supply, and it is the only thing that
    /// can resolve `theta CL` against `omega CL` in the same model.
    #[serde(default)]
    pub kind: Option<ParameterKind>,
}

/// One priored parameter's line in the fit report (#254).
///
/// Named `shift_in_prior_sds` rather than `shift` because the informative
/// number is the standardized one: "CL landed 1.8 prior SDs above the prior"
/// says whether the data and the prior disagree, where a raw difference only
/// says the parameter moved.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq)]
pub struct PriorSummary {
    /// Parameter name as declared.
    pub name: String,
    /// Prior central value, on the scale the parameter was declared on.
    pub prior_value: f64,
    /// Final estimate, on that same declared scale.
    pub estimate: f64,
    /// `(x̂ − m) / s` in packed space — how far the estimate sits from the prior
    /// mean in prior standard deviations. Signed.
    pub shift_in_prior_sds: f64,
    /// This parameter's contribution to [`FitResult::ofv_prior`] (the square of
    /// `shift_in_prior_sds`).
    pub penalty: f64,
    /// Realised prior family: `"lognormal"` for a log-packed coordinate,
    /// `"normal"` for an identity-packed one. Reported because it is decided by
    /// the parameter's declared lower bound, not by the prior declaration — so
    /// widening a θ's bounds to allow negative values moves its prior from
    /// lognormal to normal, and this field is where that becomes visible.
    pub family: String,
    /// Lower end of the implied 95% prior interval, on the declared scale.
    pub prior_lower_95: f64,
    /// Upper end of the implied 95% prior interval, on the declared scale.
    pub prior_upper_95: f64,
}

/// Full set of model parameters
#[derive(Debug, Clone)]
pub struct ModelParameters {
    pub theta: Vec<f64>,
    pub theta_names: Vec<String>,
    pub theta_lower: Vec<f64>,
    pub theta_upper: Vec<f64>,
    /// Per-theta FIX flags (NONMEM-style). Fixed thetas are not estimated;
    /// they retain their initial value and receive SE = 0 in the cov step.
    pub theta_fixed: Vec<bool>,
    pub omega: OmegaMatrix,
    /// Per-eta FIX flags. For diagonal omegas: flag fixes the variance.
    /// For block omegas: all etas within a fixed block share `true`, and
    /// every Cholesky element whose row *or* column is flagged is held
    /// constant during optimization. Parser rejects fixing an eta that
    /// belongs to a block unless the whole block is fixed.
    pub omega_fixed: Vec<bool>,
    pub sigma: SigmaVector,
    /// Per-sigma FIX flags.
    pub sigma_fixed: Vec<bool>,
    /// Live `block_sigma` off-diagonal residual correlations (#847), in the same
    /// order and with the same `sigma_i`/`sigma_j` indices as
    /// [`CompiledModel::residual_correlations`]. The model's copy holds the
    /// *declared* value; this one moves during the fit whenever the block is not
    /// `FIX`, so every residual-covariance consumer must read it from here (or
    /// from the parameters threaded alongside) rather than from the frozen
    /// model.
    pub residual_correlations: Vec<ResidualCorrelation>,
    /// Per-residual-correlation FIX flags, parallel to `residual_correlations`.
    /// `true` for a `block_sigma ... FIX` declaration.
    pub residual_correlation_fixed: Vec<bool>,
    /// Inter-occasion variability matrix (Omega_IOV). `None` when no `kappa`
    /// declarations appear in the model file.  Always diagonal for Option A.
    pub omega_iov: Option<OmegaMatrix>,
    /// Per-kappa FIX flags (parallel to `omega_iov` diagonal).
    pub kappa_fixed: Vec<bool>,
    /// Per-class Omega/Sigma for `$MIXTURE` models (#977). `Some` iff the model
    /// carries a `[mixture]` block; the base (class-1) Omega/Sigma stay in
    /// `omega`/`sigma`, while this holds the full per-class matrices (class 1 is
    /// a copy of the base) plus the packing addresses of the per-class
    /// overrides. `None` for a single-population model.
    pub mixture: Option<MixtureParams>,
}

/// Numeric per-class Omega/Sigma for a `$MIXTURE` model (#977 Phase 2).
///
/// The mixing-probability coefficients are ordinary thetas (they ride the theta
/// vector and pack identically), so this struct only carries the per-class
/// random-effect / residual variances. Non-overridden classes hold a copy of the
/// base Omega/Sigma; each `[mixture]` `omega(k)` / `sigma(k)` declaration becomes
/// one entry in the corresponding `*_override_addr` list, which drives the
/// per-class packed segment in `estimation::parameterization`.
#[derive(Debug, Clone)]
pub struct MixtureParams {
    /// Per-class Omega, length K. Index `c` is class `c + 1`; index 0 (class 1)
    /// equals the base `ModelParameters::omega`.
    pub omega: Vec<OmegaMatrix>,
    /// Per-class Sigma, length K. Index 0 (class 1) equals the base sigma.
    pub sigma: Vec<SigmaVector>,
    /// Packed-order addresses of the Omega overrides: `(class_index_0based,
    /// eta_index)`. Class index is >= 1 (class 1 is the base and is never
    /// overridden). One packed scalar — `ln` of the class matrix's Cholesky
    /// diagonal — is emitted per entry, in this order.
    pub omega_override_addr: Vec<(usize, usize)>,
    /// FIX flag per Omega override (parallel to `omega_override_addr`).
    pub omega_override_fixed: Vec<bool>,
    /// Packed-order addresses of the Sigma overrides: `(class_index_0based,
    /// sigma_index)`.
    pub sigma_override_addr: Vec<(usize, usize)>,
    /// FIX flag per Sigma override (parallel to `sigma_override_addr`).
    pub sigma_override_fixed: Vec<bool>,
}

impl ModelParameters {
    /// Return `true` if any parameter is marked FIX.
    #[cfg(any(test, feature = "test-support"))]
    pub fn has_any_fixed(&self) -> bool {
        self.theta_fixed.iter().any(|&b| b)
            || self.omega_fixed.iter().any(|&b| b)
            || self.sigma_fixed.iter().any(|&b| b)
            || self.residual_correlation_fixed.iter().any(|&b| b)
            || self.kappa_fixed.iter().any(|&b| b)
    }
}

/// One mixing-probability expression for a `$MIXTURE` class (#977).
///
/// The inner `Expression` AST is parser-private (`pub(crate)`, mirroring
/// [`IndivParamPartials`]); external users see the class index and form but
/// cannot pattern-match the tree. Evaluated per subject over theta + covariates
/// to yield the class logit (or probability); softmax-normalized across classes.
#[derive(Debug, Clone)]
pub struct MixingExpr {
    /// 1-based class this expression scores. For the `logit` form only classes
    /// `1..=n_classes-1` carry an expression (the last class is the softmax
    /// reference with implicit logit 0).
    pub class: usize,
    /// `true` for `logit(k) = …` (raw logit, softmax-normalized); `false` for
    /// `p(k) = …` (probability, must lie in (0,1) and is renormalized).
    pub is_logit: bool,
    /// Mixing expression over theta + covariates. Parser-private AST.
    pub(crate) expr: crate::parser::model_parser::Expression,
    /// The same expression compiled once, at parse, to the θ-only program the exact mixing
    /// gradient evaluates on its tape (`mixing_logp_grad_exact`).
    pub(crate) program: crate::parser::model_parser::RuvMagDerivProgram,
}

/// A per-class Omega/Sigma override declared in a `[mixture]` block via
/// `omega(k) NAME ~ var` / `sigma(k) NAME ~ var` (#977). An omitted class shares
/// the base (class-1) Omega/Sigma. Phase 1 stores the raw declaration; Phase 2
/// builds the per-class numeric matrices from it.
#[derive(Debug, Clone)]
pub struct MixtureClassOverride {
    /// 1-based class this override applies to (2..=n_classes; class 1 is base).
    pub class: usize,
    /// Random-effect (eta) or residual (sigma) name being overridden — must name
    /// a base declaration.
    pub name: String,
    /// Initial value: variance for omega, variance-or-SD for sigma per `as_sd`.
    pub init: f64,
    /// `true` when written on the SD scale (`(sd)` suffix).
    pub as_sd: bool,
    /// FIX flag.
    pub fixed: bool,
}

/// `$MIXTURE` model structure attached to [`CompiledModel`] (#977).
///
/// Holds the number of subpopulations, the per-class mixing expressions, and any
/// per-class Omega/Sigma overrides. The class-specific *typical values* are not
/// stored here — they live in `[individual_parameters]` as `MIXNUM`-branched
/// expressions and are shared/split entirely by the user.
///
/// `#[non_exhaustive]`: this struct is built by the parser, and #996 had to add a
/// field to it — a source-breaking change for any downstream crate constructing
/// it with a struct literal. Marking it non-exhaustive makes the next field
/// addition non-breaking; construct it inside this crate (where literals are
/// still allowed) or read it field-by-field.
#[derive(Debug, Clone)]
#[cfg_attr(not(feature = "test-support"), non_exhaustive)]
pub struct MixtureSpec {
    /// Number of subpopulations K (>= 2).
    pub n_classes: usize,
    /// Mixing-probability expressions (see [`MixingExpr`]). Both forms score
    /// classes `1..=K-1` (`n_classes - 1` entries); the last class is implicit —
    /// the softmax reference (logit 0) for the `logit` form, or the probability
    /// complement `1 − Σ` for the `p` form.
    pub mixing: Vec<MixingExpr>,
    /// Covariate names referenced by the mixing expressions (for data checks).
    pub logit_covariates: Vec<String>,
    /// Per-class Omega overrides (empty ⇒ all classes share the base Omega).
    pub omega_overrides: Vec<MixtureClassOverride>,
    /// Per-class Sigma overrides (empty ⇒ all classes share the base Sigma).
    pub sigma_overrides: Vec<MixtureClassOverride>,
    /// Class-aware mu-references detected from `[individual_parameters]` (#996).
    ///
    /// Empty unless a typical value is written as a `MIXNUM`-switched chain whose
    /// every arm is the *same* log-mu-ref pattern on the *same* eta, e.g.
    /// `CL = if (MIXNUM == 1) TVCL1 * exp(ETA_CL) else TVCL2 * exp(ETA_CL)`.
    /// This is the only structured per-class θ mapping in the codebase — the
    /// class-specific typical values otherwise live purely as `MIXNUM`-branched
    /// expressions (see the type doc above).
    ///
    /// What each estimator does with it differs:
    ///
    /// - **IMP / IMPMAP** apply the responsibility-weighted per-class shift
    ///   `log θ_k += (Σ_i PMIX_ic · η̄_ic) / (Σ_i PMIX_ic)` to every anchor here,
    ///   switched and class-shared alike.
    /// - **SAEM** applies the hard-class per-class shift
    ///   `log θ_k += mean_{i : c_i = k}(η_i)` to every anchor here, switched and
    ///   class-shared alike, except a class-*switched* anchor under IOV, which
    ///   stays on the numerical M-step: the shift needs the E-step's orbit move,
    ///   which moves a subject's class together with its η (#2458), and that is
    ///   not yet derived under IOV. A class-*shared* anchor (the same theta in
    ///   every class slot) is also one `CompiledModel::mu_refs` can express.
    ///
    /// An eta appears here at most once, and only when its class-aware
    /// assignment is the *last* one for that eta, so this never contradicts
    /// `CompiledModel::mu_refs`.
    pub mu_refs: Vec<MixtureMuRef>,
}

/// A `MIXNUM`-switched log-mu-reference: one eta paired with one anchor theta
/// **per class** (#996).
///
/// Produced by the parser when every arm of a `MIXNUM` chain matches the same
/// mu-ref pattern on the same eta. `theta_names[c]` is the anchor for class
/// `c + 1`; the same theta name may repeat (a class-shared typical value), which
/// is what makes the degenerate one-theta case reduce to the classical pooled
/// mu-ref update.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MixtureMuRef {
    /// Eta this mu-reference is attached to.
    pub eta_name: String,
    /// Anchor theta name per class; `theta_names[c]` serves class `c + 1`.
    /// Length is always the mixture's `n_classes`.
    pub theta_names: Vec<String>,
    /// Always `true` today — only log-mu-ref patterns (`THETA*exp(ETA)` /
    /// `exp(log(THETA)+ETA)`) are detected, mirroring `get_mu_ref_pairs`'s
    /// filter. Kept explicit so an additive class-aware pattern can be added
    /// without changing the consumer's shape.
    pub log_transformed: bool,
}

/// Supported PK structural models.
///
/// IV (bolus and/or infusion) administration is represented by a single
/// variant per compartment count; the bolus-vs-infusion choice is made
/// per dose event from the dataset's RATE column (see
/// `DoseEvent::is_infusion`). This mirrors NONMEM, nlmixr2, and Monolix
/// and lets a subject mix bolus and infusion doses in one record.
/// Oral routes remain a separate variant because they have a distinct
/// model structure (absorption rate constant KA, bioavailability F).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PkModel {
    OneCptIv,
    OneCptOral,
    /// 1-cpt with Savic transit-compartment absorption via the analytic
    /// exponential-tilting closed form (#386). Requires `cl`, `v`, `n` (transit
    /// count), `mtt` (mean transit time); `f`/`lagtime` optional as for oral.
    OneCptTransit,
    /// 1-cpt with Freijer & Post inverse-Gaussian absorption via the analytic
    /// exponential-tilting closed form (#790) — the same `igd(mat, cv2)` density the
    /// ODE forcing path implements, skipping the ODE solve. Requires `cl`, `v`,
    /// `mat` (mean absorption time), `cv2` (relative dispersion); `f`/`lagtime`
    /// optional as for oral.
    OneCptIg,
    TwoCptIv,
    TwoCptOral,
    /// 2-cpt with Savic transit-compartment absorption via the analytic
    /// exponential-tilting closed form (#386 PR D). Requires `cl`, `v1`, `q`,
    /// `v2`, `n` (transit count), `mtt` (mean transit time); `f`/`lagtime`
    /// optional as for oral.
    TwoCptTransit,
    /// 2-cpt with Freijer & Post inverse-Gaussian absorption via the analytic
    /// exponential-tilting closed form (#790). Requires `cl`, `v1`, `q`, `v2`,
    /// `mat` (mean absorption time), `cv2` (relative dispersion); `f`/`lagtime`
    /// optional as for oral.
    TwoCptIg,
    ThreeCptIv,
    ThreeCptOral,
}

impl PkModel {
    /// Canonical PK slots that MUST be mapped in a `[structural_model]` `pk(...)`
    /// line for this model, each paired with the conventional name shown in
    /// parser errors. `f`/`lagtime` are intentionally absent — they are optional
    /// and default to 1.0 / 0.0 (see `PkParams::default`).
    ///
    /// Slots are canonical (`name_to_index` values), so the `v`/`v1` and `q`/`q2`
    /// aliases satisfy the same requirement. The display names mirror the
    /// "Required Parameters" table in `docs/model-file/structural-model.qmd`;
    /// the parser enforces what that table documents (issue #309).
    pub(crate) fn required_pk_params(&self) -> &'static [(usize, &'static str)] {
        match self {
            PkModel::OneCptIv => &[(PK_IDX_CL, "cl"), (PK_IDX_V, "v")],
            PkModel::OneCptOral => &[(PK_IDX_CL, "cl"), (PK_IDX_V, "v"), (PK_IDX_KA, "ka")],
            PkModel::OneCptTransit => {
                &[(PK_IDX_CL, "cl"), (PK_IDX_V, "v"), (PK_IDX_N, "n"), (PK_IDX_MTT, "mtt")]
            }
            PkModel::OneCptIg => {
                &[(PK_IDX_CL, "cl"), (PK_IDX_V, "v"), (PK_IDX_MAT, "mat"), (PK_IDX_CV2, "cv2")]
            }
            PkModel::TwoCptIv => {
                &[(PK_IDX_CL, "cl"), (PK_IDX_V, "v1"), (PK_IDX_Q, "q"), (PK_IDX_V2, "v2")]
            }
            PkModel::TwoCptOral => &[
                (PK_IDX_CL, "cl"),
                (PK_IDX_V, "v1"),
                (PK_IDX_Q, "q"),
                (PK_IDX_V2, "v2"),
                (PK_IDX_KA, "ka"),
            ],
            PkModel::TwoCptTransit => &[
                (PK_IDX_CL, "cl"),
                (PK_IDX_V, "v1"),
                (PK_IDX_Q, "q"),
                (PK_IDX_V2, "v2"),
                (PK_IDX_N, "n"),
                (PK_IDX_MTT, "mtt"),
            ],
            PkModel::TwoCptIg => &[
                (PK_IDX_CL, "cl"),
                (PK_IDX_V, "v1"),
                (PK_IDX_Q, "q"),
                (PK_IDX_V2, "v2"),
                (PK_IDX_MAT, "mat"),
                (PK_IDX_CV2, "cv2"),
            ],
            PkModel::ThreeCptIv => &[
                (PK_IDX_CL, "cl"),
                (PK_IDX_V, "v1"),
                (PK_IDX_Q, "q2"),
                (PK_IDX_V2, "v2"),
                (PK_IDX_Q3, "q3"),
                (PK_IDX_V3, "v3"),
            ],
            PkModel::ThreeCptOral => &[
                (PK_IDX_CL, "cl"),
                (PK_IDX_V, "v1"),
                (PK_IDX_Q, "q2"),
                (PK_IDX_V2, "v2"),
                (PK_IDX_Q3, "q3"),
                (PK_IDX_V3, "v3"),
                (PK_IDX_KA, "ka"),
            ],
        }
    }

    /// The canonical short model name (e.g. `one_cpt_oral`), used in parser
    /// diagnostics. Long-form aliases (`one_compartment_oral`) normalise to this.
    ///
    /// Deliberately the inverse of the string→`PkModel` match in
    /// `parse_structural_model` (which additionally accepts the long-form
    /// aliases, so the two can't be a single bidirectional table);
    /// `canonical_name_round_trips_through_parser` guards them against drift.
    pub(crate) fn canonical_name(&self) -> &'static str {
        match self {
            PkModel::OneCptIv => "one_cpt_iv",
            PkModel::OneCptOral => "one_cpt_oral",
            PkModel::OneCptTransit => "one_cpt_transit",
            PkModel::OneCptIg => "one_cpt_ig",
            PkModel::TwoCptIv => "two_cpt_iv",
            PkModel::TwoCptOral => "two_cpt_oral",
            PkModel::TwoCptTransit => "two_cpt_transit",
            PkModel::TwoCptIg => "two_cpt_ig",
            PkModel::ThreeCptIv => "three_cpt_iv",
            PkModel::ThreeCptOral => "three_cpt_oral",
        }
    }

    /// The (1-based) compartments the **analytical** engine can deliver a
    /// zero-order infusion into — i.e. the only compartments a modeled infusion
    /// *duration* `D{cmt}` (`RATE=-2`, #324/#394) may target. Single source of
    /// truth, kept in lockstep with the infusion-routing `match (pk_model, d.cmt)`
    /// in [`crate::pk::event_driven`] (and the equivalent superposition dispatch):
    /// the **central** compartment for every model, plus the **peripheral**
    /// compartment(s) for the 2-/3-cpt IV models, and — since #400 — the oral
    /// **depot** (cmt 1), a zero-order release into the depot followed by
    /// first-order `ka` absorption into central, and — since #375 — the oral
    /// models' **peripheral**(s) too (the oral propagators reuse the IV forced
    /// response; nothing flows back into the depot). That makes the set
    /// `1..=n_states` for all six walk-supported models; transit/IG stay `&[]`
    /// (they have no walk, and reroute an infusion to their ODE twin). A
    /// `D{cmt}` outside this set is rejected at parse time rather than silently
    /// mis-routed (no-TV path) or panicking (event-driven path).
    pub(crate) fn infusable_compartments(&self) -> &'static [usize] {
        self.topology().infusable_compartments()
    }

    /// Resolve a `[structural_model]` model name (canonical or long-form alias,
    /// e.g. `one_cpt_iv` / `one_compartment_iv`) to its `PkModel`. `None` for any
    /// unrecognised name (including the retired `*_bolus` / `*_infusion` spellings,
    /// which the parser handles separately with a migration error).
    ///
    /// The single source of truth for name → model, shared by the analytical `pk`
    /// parser (`parse_structural_model`) and the `ode_template` desugarer, so the
    /// accepted aliases can't drift between the two paths. The inverse of
    /// `canonical_name` (which omits the aliases); `from_name_round_trips_and_accepts_aliases`
    /// and `canonical_name_round_trips_through_parser` pin them together.
    pub(crate) fn from_name(name: &str) -> Option<PkModel> {
        match name {
            "one_cpt_iv" | "one_compartment_iv" => Some(PkModel::OneCptIv),
            "one_cpt_oral" | "one_compartment_oral" => Some(PkModel::OneCptOral),
            "one_cpt_transit" | "one_compartment_transit" => Some(PkModel::OneCptTransit),
            "one_cpt_ig" | "one_compartment_ig" => Some(PkModel::OneCptIg),
            "two_cpt_iv" | "two_compartment_iv" => Some(PkModel::TwoCptIv),
            "two_cpt_oral" | "two_compartment_oral" => Some(PkModel::TwoCptOral),
            "two_cpt_transit" | "two_compartment_transit" => Some(PkModel::TwoCptTransit),
            "two_cpt_ig" | "two_compartment_ig" => Some(PkModel::TwoCptIg),
            "three_cpt_iv" | "three_compartment_iv" => Some(PkModel::ThreeCptIv),
            "three_cpt_oral" | "three_compartment_oral" => Some(PkModel::ThreeCptOral),
            _ => None,
        }
    }

    /// Whether this is an **absorption** model — the dose enters an input
    /// compartment (cmt 1) and is absorbed into central (cmt 2), as opposed to IV
    /// (dose directly into central, cmt 1). True for first-order oral *and* the
    /// `one_cpt_transit` model. The name is historical: what it gates is the
    /// compartment layout / dose routing, not `ka` specifically (oral reads `ka`,
    /// transit reads `n`/`mtt`; which slots a model actually consumes is
    /// [`PkModel::consumes_pk_slot`] via [`PkModel::required_pk_params`], not this
    /// predicate). (`f` is read by every model since #327 — it scales IV doses too.)
    pub(crate) fn is_oral(&self) -> bool {
        matches!(
            self,
            PkModel::OneCptOral
                | PkModel::OneCptTransit
                | PkModel::OneCptIg
                | PkModel::TwoCptOral
                | PkModel::TwoCptTransit
                | PkModel::TwoCptIg
                | PkModel::ThreeCptOral
        )
    }

    /// Whether the analytical solver for this model actually reads the given PK
    /// slot. This is the single source of truth for "is a mapped param used", and
    /// it mirrors what the `pk/` closed forms consume — pinned to real solver
    /// behaviour by `consumes_pk_slot_matches_solver` in `pk/mod.rs`, so a future
    /// variant that reads a new slot can't silently drift from this:
    ///   - every required structural slot (`required_pk_params`);
    ///   - `lagtime`, applied to *every* dose (`predict_concentration` shifts the
    ///     effective dose time for IV and oral alike);
    ///   - `f` (bioavailability), applied to *every* dose and route — IV bolus,
    ///     infusion, and oral depot — scaling the bioavailable amount/rate
    ///     (#327). Both the superposition and event-driven analytical paths read
    ///     it for every model, IV included, so it is never inert.
    pub(crate) fn consumes_pk_slot(&self, slot: usize) -> bool {
        slot == PK_IDX_LAGTIME
            || slot == PK_IDX_F
            || self.required_pk_params().iter().any(|(s, _)| *s == slot)
    }
}

/// Supported residual error models
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorModel {
    Additive,
    Proportional,
    Combined,
    /// Combined proportional + additive error under log-transform-both-sides
    /// (`log(DV) ~ combined(PROP, ADD)` / `DV ~ log_combined(PROP, ADD)`, #2729):
    /// `Var(log y) = PROP² + ADD²/F²`, NONMEM's `W = SQRT(PROP**2 + ADD**2/IPR**2)`.
    /// `PROP` is on the log scale (unitless); `ADD` is in natural `DV` units, and `F`
    /// is the natural-scale prediction floored at the LTBS floor
    /// (`IF (IPR.LT.1E-12) IPR=1E-12`). The residual is scored on the log scale, so
    /// the variance is written in the log prediction `g = log(max(F, floor))` as
    /// `PROP² + ADD²·exp(−2g)`. Only meaningful with `log_transform = true`.
    LogCombined,
}

/// How a sigma parameter enters the residual error model.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum SigmaType {
    Proportional,
    Additive,
}

impl ErrorModel {
    /// Return the `SigmaType` for each sigma, in the order they appear in `FitResult.sigma`.
    pub fn sigma_types(self) -> Vec<SigmaType> {
        match self {
            ErrorModel::Proportional => vec![SigmaType::Proportional],
            ErrorModel::Additive => vec![SigmaType::Additive],
            ErrorModel::Combined | ErrorModel::LogCombined => {
                vec![SigmaType::Proportional, SigmaType::Additive]
            }
        }
    }

    /// [`Self::sigma_types`]`[slot]` without the allocation, for per-observation hot loops.
    pub(crate) fn sigma_type(self, slot: usize) -> Option<SigmaType> {
        match (self, slot) {
            (ErrorModel::Proportional, 0) => Some(SigmaType::Proportional),
            (ErrorModel::Additive, 0) => Some(SigmaType::Additive),
            (ErrorModel::Combined | ErrorModel::LogCombined, 0) => Some(SigmaType::Proportional),
            (ErrorModel::Combined | ErrorModel::LogCombined, 1) => Some(SigmaType::Additive),
            _ => None,
        }
    }

    /// Number of sigma parameters this error model consumes.
    pub fn n_sigma(self) -> usize {
        match self {
            ErrorModel::Additive | ErrorModel::Proportional => 1,
            ErrorModel::Combined | ErrorModel::LogCombined => 2,
        }
    }
}

/// Closure signature for [`ErrorSelector::eval`]: maps one observation's
/// covariate snapshot to a 0-based endpoint key into `ErrorSpec::Selected
/// .endpoints` (issue #658). Total — the parser requires a final `else`, so
/// every observation resolves to some declared endpoint.
pub type ErrorSelectFn = Box<dyn Fn(&HashMap<String, f64>) -> usize + Send + Sync>;

/// Covariate-driven residual-error endpoint selector (issue #658).
///
/// Maps one observation's covariate snapshot to a 0-based endpoint key into the
/// `ErrorSpec::Selected.endpoints` map, resolving a user `if (COV …) { … } else
/// { … }` in `[error_model]`. The selection depends only on covariates — never
/// on θ/η or the prediction — so it is constant across the inner EBE loop and
/// the FOCE/FOCEI outer iterations (the σ-gradient rides the existing per-CMT
/// σ channel once the endpoint is chosen). The closure mirrors the boxed-closure
/// pattern used by [`ScaleFn`]; `branch_labels` carries source-order branch
/// descriptions purely for `Debug`/diagnostics.
pub struct ErrorSelector {
    /// Covariate map → 0-based endpoint key. Total: the parser requires a final
    /// `else`, so every observation resolves to some declared endpoint.
    pub eval: ErrorSelectFn,
    /// Human-readable branch descriptions (source order), for `Debug` output.
    pub branch_labels: Vec<String>,
}

impl std::fmt::Debug for ErrorSelector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ErrorSelector({:?})", self.branch_labels)
    }
}

/// Residual error specification for a model.
///
/// `Single` applies one error model to every observation (the default and the
/// only form analytical-PK models support). `PerCmt` dispatches a distinct
/// error model per observed compartment — the multi-endpoint / simultaneous
/// PK-PD case (issue #14). The map key is the 1-based CMT index from the data
/// file's CMT column, matching `subject.obs_cmts[i]`. `Selected` (issue #658)
/// dispatches on a key resolved per observation from a covariate `if/else`
/// selector instead of the CMT column; its `endpoints` map is keyed by the
/// selector's 0-based branch index and is otherwise identical in shape/handling
/// to `PerCmt` (every downstream method treats the two alike — see the shared
/// `PerCmt(map) | Selected { endpoints: map, .. }` arms).
pub enum ErrorSpec {
    /// One error model for all observations.
    Single(ErrorModel),
    /// Per-CMT error models. Each endpoint carries its own `ErrorModel` and the
    /// indices into the flat global `sigma.values` vector that supply its
    /// sigmas (declaration order in the `[parameters]` block).
    PerCmt(HashMap<usize, EndpointError>),
    /// Covariate-selected error models (issue #658). `selector` resolves each
    /// observation's covariate snapshot to a 0-based key into `endpoints`; the
    /// `EndpointError` values carry the same `error_model` + `sigma_idx` layout
    /// as `PerCmt`.
    Selected { selector: ErrorSelector, endpoints: HashMap<usize, EndpointError> },
}

impl std::fmt::Debug for ErrorSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ErrorSpec::Single(em) => f.debug_tuple("Single").field(em).finish(),
            ErrorSpec::PerCmt(map) => f.debug_tuple("PerCmt").field(map).finish(),
            ErrorSpec::Selected { selector, endpoints } => f
                .debug_struct("Selected")
                .field("selector", selector)
                .field("endpoints", endpoints)
                .finish(),
        }
    }
}

impl Default for ErrorSpec {
    fn default() -> Self {
        ErrorSpec::Single(ErrorModel::Additive)
    }
}

impl ErrorSpec {
    /// Per-observation endpoint dispatch keys for `subject`.
    ///
    /// For `Single`/`PerCmt` this is exactly the data CMT column
    /// (`subject.obs_cmts`, borrowed with no allocation). For `Selected` the
    /// covariate selector is evaluated on each observation's covariate snapshot
    /// (`subject.obs_cov(j)`, which falls back to the subject-level covariates
    /// when no per-observation snapshot exists — the per-row Form C semantics).
    /// The returned keys are what every residual-dispatch method
    /// (`variance_at`, `sigma_loadings`, `dvar_df`, …) expects as its `cmt`
    /// argument.
    pub fn obs_keys<'a>(&self, subject: &'a Subject) -> std::borrow::Cow<'a, [usize]> {
        match self {
            ErrorSpec::Selected { selector, .. } => std::borrow::Cow::Owned(
                (0..subject.obs_cmts.len()).map(|j| (selector.eval)(subject.obs_cov(j))).collect(),
            ),
            _ => std::borrow::Cow::Borrowed(&subject.obs_cmts),
        }
    }

    /// Endpoint dispatch key for a single observation `j` of `subject`. The
    /// `O(1)` analogue of [`obs_keys`](Self::obs_keys) for callers that resolve
    /// one observation at a time (e.g. the per-observation simulation loop),
    /// avoiding a full key-vector allocation per call for `Selected` specs.
    pub fn obs_key(&self, subject: &Subject, j: usize) -> usize {
        match self {
            ErrorSpec::Selected { selector, .. } => (selector.eval)(subject.obs_cov(j)),
            _ => subject.obs_cmts[j],
        }
    }
}

/// Per-observation multiplier for one flat sigma slot (#484).
///
/// Evaluates the residual-error *magnitude factor* for a single observation
/// from `(theta, observation-covariate map, TIME, TAD)`. The factor multiplies
/// that sigma's loading, so the slot's variance contribution becomes
/// `(loading · factor · sigma)²`. Inputs are deliberately limited to
/// quantities that do **not** depend on the random effects (η) or the
/// prediction beyond the built-in proportional loading, so the multiplier is
/// constant across the inner EBE loop for a fixed θ. The covariate map must
/// supply any model covariates the expression names; `TIME` is provided by the
/// parser's event-time built-in and `TAD` — the data-file time after dose with
/// the dose-group convention, [`Subject::time_after_dose`] (#1182) — is
/// the fourth argument.
///
/// The same signature serves a `power(...)` exponent program
/// ([`RuvMagnitude::per_sigma_exponent`]): the closure then returns the
/// exponent the slot's proportional loading is raised to, not a multiplier.
pub type RuvMagFn = Box<dyn Fn(&[f64], &HashMap<String, f64>, f64, f64) -> f64 + Send + Sync>;

/// Closure signature for a kappa's `weight = <expr>` (#1031): `(theta,
/// covariates, time) -> weight`. Same inputs as [`RuvMagFn`] and for the same
/// reason — a variance weight may not depend on the random effects it scales.
pub type KappaWeightFn = Box<dyn Fn(&[f64], &HashMap<String, f64>, f64) -> f64 + Send + Sync>;

/// A kappa's declared sample-size weight (#1031): `kappa K ~ γ² weight = W`
/// means `κ_ik ~ N(0, Ω_IOV / W_ik)`.
///
/// Carried on [`CompiledModel::kappa_weights`] for reporting and validation
/// only — the scaling itself is desugared into the individual-parameter
/// expressions at parse time.
pub struct KappaWeight {
    /// The weight expression exactly as written in the model file.
    pub expr: String,
    /// Evaluates the weight for one record's covariate snapshot.
    pub eval: KappaWeightFn,
}

impl std::fmt::Debug for KappaWeight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KappaWeight").field("expr", &self.expr).finish_non_exhaustive()
    }
}

/// One endpoint's magnitude programs (#2731), for a `CMT=N:` line or an `if/else`
/// branch: the same two parallel tables as [`RuvMagnitude::per_sigma`] and
/// [`RuvMagnitude::per_sigma_deriv`], indexed on the flat sigma vector, with `None`
/// for a slot this endpoint leaves bare or does not load.
pub struct EndpointMagnitude {
    pub(crate) per_sigma: Vec<Option<RuvMagFn>>,
    pub(crate) per_sigma_deriv: Vec<Option<crate::parser::model_parser::RuvMagDerivProgram>>,
    /// [`RuvMagnitude::per_sigma_pred`] of this endpoint.
    pub(crate) per_sigma_pred: Vec<Option<PredMagnitude>>,
}

/// A residual magnitude that reads the prediction `IPRED` (#3121): the postfix program
/// `ops` ([`FOp`](crate::stats::residual_error::FOp)) over `f`, whose `Push`es take the
/// values of `leaves` in order — the expression's prediction-free subtrees, each an
/// ordinary magnitude program over `(θ, covariates, TIME, TAD)`. A row carries the program
/// with its leaf values in its tail (`RuvMagnitude::eval_obs`), so every variance consumer
/// evaluates `h(f)` from the row it already receives.
pub(crate) struct PredMagnitude {
    pub(crate) ops: Vec<crate::stats::residual_error::FOp>,
    pub(crate) leaves: Vec<RuvMagFn>,
    pub(crate) leaf_derivs: Vec<crate::parser::model_parser::RuvMagDerivProgram>,
}

impl PredMagnitude {
    /// Append this program to a row's tail: `len`, then `(code, arg)` per op, a `Push`
    /// taking the next leaf value from `leaf`.
    fn encode<T: crate::sens::num::vm::VmNum>(
        &self, out: &mut Vec<T>, mut leaf: impl FnMut(usize) -> Option<T>,
    ) -> Option<()> {
        use crate::stats::residual_error::FOp;
        out.push(T::from_f64(self.ops.len() as f64));
        let mut next = 0;
        for &op in &self.ops {
            out.push(T::from_f64(op.code()));
            out.push(if op == FOp::Push {
                next += 1;
                leaf(next - 1)?
            } else {
                T::from_f64(0.0)
            });
        }
        Some(())
    }
}

/// Custom residual-error magnitude (#484): one optional multiplier per flat
/// sigma slot, indexed positionally to match `ErrorSpec::Single`'s sigma
/// consumption order. `per_sigma[k] == None` means slot `k` is a bare sigma
/// (multiplier ≡ 1, the legacy path); `Some(f)` makes the slot's magnitude
/// vary with TIME / covariates / theta.
///
/// A multi-endpoint block carries its expressions in `per_endpoint` instead and
/// leaves `per_sigma` all `None`: two endpoints may share a sigma under different
/// factors, so a slot's multiplier depends on which endpoint the row resolves to.
///
/// `#[non_exhaustive]`: `per_sigma_deriv` (#576/#486) is the first field added
/// since this type shipped; marking the struct non-exhaustive now means a
/// future field addition can't again break an external struct-literal
/// construction — build via [`Default::default()`] plus field assignment (or
/// `..Default::default()`) instead.
#[derive(Default)]
#[non_exhaustive]
pub struct RuvMagnitude {
    pub per_sigma: Vec<Option<RuvMagFn>>,
    /// Whether any slot's magnitude expression references a `θ` (#484/#1029).
    ///
    /// A θ-free magnitude — every `weight = <covariate expr>` model, and the
    /// TIME/covariate-only #484 forms — is a per-observation *constant* for a
    /// fixed dataset, so an analytic θ gradient that chains only through the
    /// prediction (`∂nll/∂f · ∂f/∂θ`) is still exact. A θ-*dependent* one adds a
    /// direct `∂V/∂θ` channel that such a gradient omits, so the estimators
    /// without one (the Gauss-Newton Laplace/Sheiner–Beal gradients) consult
    /// this flag and route those subjects to their magnitude-aware
    /// finite-difference fallback instead.
    pub theta_dependent: bool,
    /// Parallel to `per_sigma`: the compiled `Dual2` θ-derivative program for the
    /// same non-bare slot (#576/#486), or `None` for a bare slot. Lets the
    /// analytic outer θ/σ gradient differentiate the magnitude directly — a new
    /// direct-θ term in `∂R/∂θ` — instead of falling back to FD. The runtime
    /// closure in `per_sigma` still serves every value-only caller (inner loop,
    /// IWRES, simulation).
    pub per_sigma_deriv: Vec<Option<crate::parser::model_parser::RuvMagDerivProgram>>,
    /// The `power(σ, P)` residual form (#1182): one optional **exponent**
    /// program per flat sigma slot, parallel to `per_sigma`. `Some(p)` on a
    /// proportional-type slot raises that slot's loading from `f` to
    /// `sign(f)·|f|^p` — `Y = F + EPS · F**THETA` in NONMEM — so the variance
    /// contribution becomes `(m · |f|^p · σ)²`; `p ≡ 1` is exactly the
    /// proportional loading. An additive slot ignores its exponent (its
    /// loading is the constant `1`). Empty, or all `None`, when the model has
    /// no power form.
    ///
    /// The exponent rides the same per-observation channel as the multiplier:
    /// when any exponent slot is active, [`eval_obs`](Self::eval_obs) returns
    /// a row of length `2·per_sigma.len()` — multipliers in the lower half,
    /// exponents in the upper half — and every `_scaled` variance function in
    /// `stats/residual_error.rs` reads the exponent of slot `k` at
    /// `row[n_sigma + k]`. That layout, not a second matrix, is what lets the
    /// exponent reach every estimator through the plumbing the magnitude
    /// already has (see `residual_error::slot_exponent`).
    pub per_sigma_exponent: Vec<Option<RuvMagFn>>,
    /// Parallel to `per_sigma_exponent`: the `Dual2` θ-derivative program of each
    /// exponent, so the analytic outer θ gradient carries `∂R/∂p · ∂p/∂θ`.
    pub per_sigma_exponent_deriv: Vec<Option<crate::parser::model_parser::RuvMagDerivProgram>>,
    /// Whether any multiplier or exponent expression reads the `TAD` built-in
    /// (#1182). [`CompiledModel::ruv_obs_mult`] is the inner objective's
    /// per-call path — BFGS line search, FD gradient, Nelder–Mead — and
    /// [`Subject::time_after_dose`] is an `O(n_doses)` scan per observation,
    /// so the scan runs only when an expression can see the result. Set by
    /// the parser; `false` for every model built before this field existed.
    pub(crate) uses_tad: bool,
    /// Per-endpoint magnitudes of a `CMT=N:` or `if/else` block (#2731), keyed as
    /// [`ErrorSpec::obs_key`] keys the row: the data `CMT` for `PerCmt`, the branch
    /// index for `Selected`. An endpoint with only bare sigmas has no entry, and its
    /// rows read `per_sigma`, which such a block leaves all `None`. Empty for a
    /// single-endpoint block.
    pub(crate) per_endpoint: HashMap<usize, EndpointMagnitude>,
    /// Parallel to `per_sigma`: the slot's magnitude when it reads `IPRED` (#3121), whose
    /// `per_sigma` entry is then `None` (multiplier `1`). Empty when no slot reads it.
    pub(crate) per_sigma_pred: Vec<Option<PredMagnitude>>,
}

impl std::fmt::Debug for RuvMagnitude {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let slots: Vec<&str> = (0..self.per_sigma.len())
            .map(|k| match (&self.per_sigma[k], self.per_sigma_pred.get(k)) {
                (Some(_), _) => "expr",
                (None, Some(Some(_))) => "ipred",
                _ => "bare",
            })
            .collect();
        if self.has_exponent() {
            let exps: Vec<&str> = self
                .per_sigma_exponent
                .iter()
                .map(|s| if s.is_some() { "power" } else { "-" })
                .collect();
            write!(f, "RuvMagnitude({:?}, exponent {:?})", slots, exps)
        } else if !self.per_endpoint.is_empty() {
            let mut keys: Vec<usize> = self.per_endpoint.keys().copied().collect();
            keys.sort_unstable();
            write!(f, "RuvMagnitude(endpoints {:?})", keys)
        } else {
            write!(f, "RuvMagnitude({:?})", slots)
        }
    }
}

impl RuvMagnitude {
    /// Whether any slot carries a non-trivial multiplier or a power exponent. A
    /// `RuvMagnitude` whose slots are all `None` behaves identically to no
    /// custom magnitude.
    pub fn is_active(&self) -> bool {
        self.per_sigma.iter().any(|s| s.is_some())
            || self.has_exponent()
            || self.has_endpoint_magnitude()
            || self.reads_prediction()
    }

    /// Whether flat sigma slot `k` carries a per-observation multiplier or a power
    /// exponent on any endpoint, so its SD is `σ` only where the magnitude is 1 (#3251).
    pub(crate) fn scales_slot(&self, k: usize) -> bool {
        let at = |m: &[Option<RuvMagFn>], p: &[Option<PredMagnitude>]| {
            m.get(k).is_some_and(|s| s.is_some()) || p.get(k).is_some_and(|s| s.is_some())
        };
        at(&self.per_sigma, &self.per_sigma_pred)
            || self.per_sigma_exponent.get(k).is_some_and(|s| s.is_some())
            || self.per_endpoint.values().any(|e| at(&e.per_sigma, &e.per_sigma_pred))
    }

    /// Whether some slot's magnitude reads the prediction `IPRED` (#3121), so the
    /// variance depends on `f` through the magnitude and rows carry a program tail.
    pub(crate) fn reads_prediction(&self) -> bool {
        let any = |p: &[Option<PredMagnitude>]| p.iter().any(|s| s.is_some());
        any(&self.per_sigma_pred) || self.per_endpoint.values().any(|e| any(&e.per_sigma_pred))
    }

    /// Whether the magnitude is keyed by endpoint, a `CMT=N:` or `if/else` block
    /// (#2731). [`eval_obs`](Self::eval_obs) cannot see such a magnitude: it has no
    /// endpoint to look up.
    pub(crate) fn has_endpoint_magnitude(&self) -> bool {
        !self.per_endpoint.is_empty()
    }

    /// The magnitude programs of the endpoint observation `j` of `subject` resolves
    /// to, or `None` to read the single-endpoint tables. The key is resolved only for
    /// a block that has endpoint magnitudes, since a `Selected` key evaluates the
    /// selector and this runs on the inner objective's per-call path.
    fn endpoint_for(
        &self, spec: &ErrorSpec, subject: &Subject, j: usize,
    ) -> Option<&EndpointMagnitude> {
        if self.per_endpoint.is_empty() {
            return None;
        }
        self.per_endpoint.get(&spec.obs_key(subject, j))
    }

    /// The per-sigma programs endpoint `key` reads: its own when the block has an
    /// entry for it, else the single-endpoint tables.
    fn fns_for_key(&self, key: usize) -> (&[Option<RuvMagFn>], &[Option<PredMagnitude>]) {
        match self.per_endpoint.get(&key) {
            Some(ep) => (&ep.per_sigma, &ep.per_sigma_pred),
            None => (&self.per_sigma, &self.per_sigma_pred),
        }
    }

    /// [`eval_obs`](Self::eval_obs) on the programs of endpoint `key` (keyed as
    /// [`ErrorSpec::obs_key`] keys a row), at the given covariate row, `TIME` and
    /// `TAD`. A magnitude reads `(θ, covariates, TIME, TAD)` and nothing else, so it
    /// needs no observation row: the adaptive controller's assay evaluates it at a
    /// decision (#2741), and [`eval_subject_obs`](Self::eval_subject_obs) at a data row.
    pub(crate) fn eval_key(
        &self, key: usize, theta: &[f64], covariates: &HashMap<String, f64>, time: f64, tad: f64,
    ) -> Vec<f64> {
        let (fns, preds) = self.fns_for_key(key);
        self.eval_row(fns, preds, theta, covariates, time, tad)
    }

    /// Whether any slot carries a `power(...)` exponent (#1182). When true,
    /// [`eval_obs`](Self::eval_obs) rows carry the exponent half.
    pub fn has_exponent(&self) -> bool {
        self.per_sigma_exponent.iter().any(|s| s.is_some())
    }

    /// The `TAD` value to feed [`eval_obs`](Self::eval_obs) for observation
    /// `j` of `subject`: the data TAD when an expression reads it, else a
    /// placeholder that skips the per-dose scan (`uses_tad`).
    pub(crate) fn tad_for(&self, subject: &Subject, j: usize) -> f64 {
        if self.uses_tad {
            subject.time_after_dose(j)
        } else {
            0.0
        }
    }

    /// Per-sigma multiplier vector for one observation. Slot `k` evaluates its
    /// program; bare slots return `1.0`. The returned vector has length
    /// `per_sigma.len()` — or `2·per_sigma.len()` when a power exponent is
    /// active, the exponents (`1.0` for a slot without one) following the
    /// multipliers. `tad` is the record's time after dose
    /// ([`Subject::time_after_dose`]).
    ///
    /// This reads the single-endpoint tables, so for a `CMT=N:` or `if/else` block it
    /// returns all ones; [`CompiledModel::ruv_obs_mult`] resolves each row's endpoint.
    pub fn eval_obs(
        &self, theta: &[f64], obs_covariates: &HashMap<String, f64>, time: f64, tad: f64,
    ) -> Vec<f64> {
        self.eval_row(&self.per_sigma, &self.per_sigma_pred, theta, obs_covariates, time, tad)
    }

    /// [`eval_obs`](Self::eval_obs) of observation `j` of `subject`, on the magnitude
    /// programs of the endpoint it resolves to under `spec`.
    pub(crate) fn eval_subject_obs(
        &self, spec: &ErrorSpec, subject: &Subject, j: usize, theta: &[f64],
    ) -> Vec<f64> {
        // The key is resolved only for a block with endpoint magnitudes: a `Selected`
        // key evaluates the selector, and this runs on the inner objective's path.
        let key = if self.per_endpoint.is_empty() { 0 } else { spec.obs_key(subject, j) };
        self.eval_key(
            key,
            theta,
            subject.obs_cov(j),
            subject.readout_time(j),
            self.tad_for(subject, j),
        )
    }

    fn eval_row(
        &self, fns: &[Option<RuvMagFn>], preds: &[Option<PredMagnitude>], theta: &[f64],
        obs_covariates: &HashMap<String, f64>, time: f64, tad: f64,
    ) -> Vec<f64> {
        let mut out: Vec<f64> = fns
            .iter()
            .map(|slot| match slot {
                Some(f) => f(theta, obs_covariates, time, tad),
                None => 1.0,
            })
            .collect();
        let n = self.per_sigma.len();
        if self.has_exponent() || self.reads_prediction() {
            out.extend((0..n).map(|k| match self.per_sigma_exponent.get(k) {
                Some(Some(f)) => f(theta, obs_covariates, time, tad),
                _ => 1.0,
            }));
        }
        if self.reads_prediction() {
            for k in 0..n {
                match preds.get(k) {
                    Some(Some(p)) => p
                        .encode(&mut out, |i| Some(p.leaves[i](theta, obs_covariates, time, tad)))
                        .expect("an f64 leaf always evaluates"),
                    _ => out.push(0.0),
                }
            }
        }
        out
    }

    /// [`eval_subject_obs`](Self::eval_subject_obs) over any VM number type, from the
    /// compiled slot programs (`per_sigma_deriv` / `per_sigma_exponent_deriv`): the same
    /// two-half row (multipliers, then exponents when a power form is active), each a
    /// function of the caller's θ. `None` when an active slot has no compiled program.
    pub(crate) fn eval_subject_obs_g<T: crate::sens::num::vm::VmNum>(
        &self, spec: &ErrorSpec, subject: &Subject, j: usize, theta: &[T],
    ) -> Option<Vec<T>> {
        let obs_covariates = subject.obs_cov(j);
        let time = subject.readout_time(j);
        let tad = self.tad_for(subject, j);
        let half = |fns: &[Option<RuvMagFn>],
                    progs: &[Option<crate::parser::model_parser::RuvMagDerivProgram>]|
         -> Option<Vec<T>> {
            (0..self.per_sigma.len())
                .map(|k| match fns.get(k) {
                    Some(Some(_)) => {
                        progs.get(k)?.as_ref()?.eval_g(theta, obs_covariates, time, tad)
                    }
                    _ => Some(T::from_f64(1.0)),
                })
                .collect()
        };
        let (mut out, preds) = match self.endpoint_for(spec, subject, j) {
            Some(ep) => (half(&ep.per_sigma, &ep.per_sigma_deriv)?, &ep.per_sigma_pred),
            None => (half(&self.per_sigma, &self.per_sigma_deriv)?, &self.per_sigma_pred),
        };
        if self.has_exponent() || self.reads_prediction() {
            out.extend(half(&self.per_sigma_exponent, &self.per_sigma_exponent_deriv)?);
        }
        if self.reads_prediction() {
            for k in 0..self.per_sigma.len() {
                match preds.get(k) {
                    Some(Some(p)) => p.encode(&mut out, |i| {
                        p.leaf_derivs[i].eval_g(theta, obs_covariates, time, tad)
                    })?,
                    _ => out.push(T::from_f64(0.0)),
                }
            }
        }
        Some(out)
    }
}

/// One endpoint of a multi-endpoint (`ErrorSpec::PerCmt`) residual error model.
#[derive(Debug, Clone)]
pub struct EndpointError {
    pub error_model: ErrorModel,
    /// Positions into the flat global `sigma.values` supplying this endpoint's
    /// sigmas. Length equals `error_model.n_sigma()`.
    pub sigma_idx: Vec<usize>,
}

/// Transformation applied to a theta on the natural scale.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThetaTransform {
    /// Theta is on the natural scale (no transformation).
    Identity,
    /// Theta is on the log scale; back-transform = exp(theta).
    Log,
    /// Theta is on the logit scale: `inv_logit(THETA + ETA)`. User sets THETA
    /// on the logit scale (e.g. logit(0.7) ≈ 0.847).
    Logit,
    /// Theta is on the probability scale: `inv_logit(logit(THETA) + ETA)`.
    /// User sets THETA directly in (0,1) (e.g. 0.70 for 70% bioavailability).
    LogitProbability,
}

/// Distribution / parameterisation of an ETA random effect.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum EtaParamType {
    /// `TVCL * exp(ETA)` or `exp(THETA + ETA)` — log-normal.
    LogNormal,
    /// `TVCL + ETA` — normal (additive).
    Additive,
    /// `inv_logit(THETA + ETA)` — logit-normal; THETA on the logit scale.
    Logit,
    /// `inv_logit(logit(THETA) + ETA)` — logit-normal; THETA on the (0,1) scale.
    LogitProbability,
    /// Pattern not automatically recognised.
    Custom,
}

/// Per-ETA transformation metadata, carried in `FitResult`.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
pub struct EtaParamInfo {
    pub eta_name: String,
    pub param_type: EtaParamType,
    /// Theta paired with this ETA. Set only when the ETA is added directly to a single THETA in
    /// the same expression (e.g. `THETA * exp(ETA)` or `inv_logit(THETA + ETA)`).
    /// Not set for mu-ref patterns like `TVCL * exp(ETA)` where the THETA is a scale factor.
    pub linked_theta: Option<String>,
    /// Name of the individual parameter this ETA appears in (e.g. `"CL"`).
    pub individual_param_name: String,
    /// A non-Gaussian distribution of the ETA (#1716): a `density` on its omega line or a
    /// shape `transform` / `[eta_shape]` on it. `None` for a Gaussian ETA, and for a fit
    /// saved before #1716.
    #[serde(default)]
    pub distribution: Option<EtaDistribution>,
}

/// Which summary of an individual parameter's distribution a θ is (#2669): what its row
/// in the parameter table says, e.g. `TVCL` is the **median** of CL under
/// `CL = TVCL * exp(ETA_CL)` and the **mean** under `density gamma`'s `CL = TVCL * ETA_CL`.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq)]
pub struct TypicalValue {
    /// The θ's name.
    pub theta: String,
    /// The individual parameter it is the typical value of (`CL`).
    pub parameter: String,
    /// Which summary of that parameter's between-subject distribution it is.
    pub statistic: TypicalStatistic,
}

/// See [`TypicalValue`].
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TypicalStatistic {
    /// The population mean (an additive Gaussian ETA; a mean-1 positive density).
    Mean,
    /// The population median (`TV·exp(η)` with a symmetric η; a logit-normal fraction).
    Median,
    /// `exp(E[ln P])`: `TV·exp(η)` with an asymmetric, mean-0 η (`gumbel`, `gev`, `nig`).
    GeometricMean,
}

impl TypicalStatistic {
    /// The word printed on a θ row.
    pub fn label(self) -> &'static str {
        match self {
            TypicalStatistic::Mean => "mean",
            TypicalStatistic::Median => "median",
            TypicalStatistic::GeometricMean => "geometric mean",
        }
    }
}

/// How a non-Gaussian ETA is distributed (#1716), for reporting.
#[non_exhaustive]
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq)]
pub struct EtaDistribution {
    /// `"density"`: the ETA follows the kind (the estimators hold its latent);
    /// `"transform"`: η ~ N(0, ω) and the model reads `h(η)`.
    pub form: String,
    /// The kind's model-file name (`gamma`, `t`, `boxcox`, …); a copula ETA's own margin.
    pub kind: String,
    /// The θ names of its shapes (ν, μ, λ, …), in the kind's argument order.
    pub shape_thetas: Vec<String>,
    /// `Some((lo, hi))` for `truncated(…)`, `None` (infinite) on an open side. A bound that
    /// is a θ holds its value at the model's initial estimates here; its name is in
    /// [`Self::truncation_thetas`], and every reported effect reads the fitted value
    /// (`stats::eta_density::resolve_distribution`, #2669).
    #[serde(default)]
    pub truncation: Option<(Option<f64>, Option<f64>)>,
    /// The θ names of a truncation's θ-valued bounds, `(lo, hi)`; `None` on a side that is
    /// a number or open, and for no truncation.
    #[serde(default)]
    pub truncation_thetas: (Option<String>, Option<String>),
}

/// PK parameter function: maps `(theta, eta, covariates, time)` -> PkParams.
///
/// `time` is the event/observation time on the PK timeline. It feeds the `TIME`
/// built-in (`Expression::Time`) and the analytical `pk_time_mapping` slots: the
/// closure sets the model-time thread-local from it for the duration of the
/// evaluation. Threading it through the signature (rather than relying on the
/// caller to wrap in `with_model_time`) makes the compiler force every call site
/// to supply the time, so no path can silently evaluate `TIME` at `0.0` (#610).
/// Callers for which `TIME` is irrelevant (the model does not use the built-in)
/// may pass any value, e.g. `0.0`.
pub type PkParamFn =
    Box<dyn Fn(&[f64], &[f64], &HashMap<String, f64>, f64) -> PkParams + Send + Sync>;

/// Closure signature for `CompiledModel::tv_fn`: the typical-value evaluator.
/// Receives `(theta, covariates)` and returns one typical value per
/// `[individual_parameters]` assignment, in declaration order — parallel to
/// `pk_indices` and `eta_map`.
pub type TvFn = Box<dyn Fn(&[f64], &HashMap<String, f64>) -> Vec<f64> + Send + Sync>;

/// Closure signature for `[scaling] obs_scale = <expr>` (Form B). Receives
/// `(theta, eta, covariates, pk_params)` and returns the per-subject scale
/// factor used to divide the raw prediction. `pk_params` is the subject-
/// static evaluation of `model.pk_param_fn`, so the scale expression can
/// reference individual parameters (e.g. `obs_scale = 1000 / V`) — the
/// closure looks up V via its PK slot in `pk_params.values`.
pub type ScaleFn =
    Box<dyn Fn(&[f64], &[f64], &HashMap<String, f64>, &PkParams) -> f64 + Send + Sync>;

/// A non-zero initial compartment amount on an **analytical** PK model
/// (`[initial_conditions] init(NAME) = <expr>`; issue #521). The analytical
/// engine has no state vector to seed, so an initial amount `A₀` in
/// compartment `cmt` is layered onto the dose-driven prediction as the
/// closed-form impulse response of an `F`-bypassed bolus of `A₀` into `cmt`
/// at t=0 — exact for the linear superposition models. This mirrors NONMEM's
/// `A_0(cmt)` and the ODE path's `init(...)` directive, which seeds the
/// integrator state instead.
///
/// `amount_fn` shares the [`ScaleFn`] signature: it receives
/// `(theta, eta, covariates, pk_params)` and returns `A₀`, so the expression
/// may reference thetas, etas, covariates, and individual parameters (e.g.
/// `init(central) = CONC0 * V`).
///
/// `#[non_exhaustive]`: constructed only inside the crate (the parser), and the
/// field set grew once already (`amount_deriv`, #524). The marker keeps adding
/// further compiled-program fields a non-breaking change for external callers.
#[non_exhaustive]
pub struct AnalyticalInit {
    /// 1-based compartment index the initial amount is deposited into.
    pub cmt: usize,
    /// Evaluates the initial amount `A₀` for a subject. See type docs.
    pub amount_fn: ScaleFn,
    /// The same `A₀` expression compiled to a `Dual2`-differentiable program
    /// (issue #524), so the analytic FOCE/FOCEI provider can differentiate the
    /// init impulse `A₀ · kernel(t, pk)` exactly instead of falling back to
    /// finite differences. Reuses [`crate::parser::model_parser::ScaleDerivProgram`] — the init amount has the
    /// same `(θ, η, individual-param, covariate)` shape as an `obs_scale`
    /// expression. `None` only for hand-constructed inits with no parsed
    /// expression (those keep the FD fallback).
    pub amount_deriv: Option<crate::parser::model_parser::ScaleDerivProgram>,
}

/// A full Form C output readout (`[scaling] y = <expr>`) lifted onto an
/// **analytical** PK model (issue #650).
///
/// Analytical closed forms return the built-in central-compartment
/// *concentration*. A Form C readout **replaces** that concentration with an
/// arbitrary expression that may reference compartment **amounts** by name
/// (`central` always; `depot` for oral models — peripheral amounts are rejected
/// at parse, mirroring `[initial_conditions]`), individual parameters, thetas,
/// etas, covariates, and `if/else`. This is the analytic analogue of the ODE
/// Form C readout stored on [`crate::ode::OdeSpec::readout`]; analytical models
/// have `ode_spec == None`, so the readout lives here instead.
///
/// The predictor reconstructs the compartment-amount vector (central =
/// concentration × `V`; depot = superposed `F·D·exp(-ka·t)`) in `state_names`
/// order and feeds it, plus individual params / covariates, to the shared
/// `PkNum`-generic evaluator `crate::parser::model_parser::OdeOutputProgram::eval_output_g`
/// — the same one the ODE provider uses — so FOCE/FOCEI sensitivities stay
/// analytic over `Dual2`/`Dual2` (no finite-difference fallback on the
/// supported paths).
///
/// `#[non_exhaustive]`: constructed only inside the crate (the parser).
#[cfg_attr(not(feature = "test-support"), non_exhaustive)]
pub struct AnalyticReadout {
    /// The compiled readout: `OdeReadout::Single` for uniform `y = <expr>`,
    /// `OdeReadout::PerCmt` for per-CMT `y[CMT=N] = <expr>`. Reuses the ODE
    /// readout enum and its f64 `OdeOutputFn` closure(s).
    pub readout: crate::ode::OdeReadout,
    /// Sensitivity program for the uniform `Single` readout (issue #650), so the
    /// analytic gradient can differentiate it over a dual type. `None` for
    /// per-CMT (each `PerCmtReadout` carries its own program) and for readouts
    /// that are not dual-evaluable (those fall back to FD, matching ODE).
    pub program: Option<crate::parser::model_parser::OdeOutputProgram>,
    /// Canonical compartment names in `state[]` order — `["central"]` for IV
    /// models, `["depot", "central"]` for oral. Parallel to the amount vector
    /// the predictor builds and to the readout program's `n_states` layout.
    pub state_names: Vec<String>,
}

impl AnalyticReadout {
    /// Whether the readout reads the oral **depot** amount (state slot 0 in the
    /// `["depot", "central"]` layout).
    ///
    /// The depot amount is reconstructed by dose superposition, which is invalid
    /// across EVID=3/4 resets — a reset zeros the compartments and the closed
    /// form has no way to restart the accumulation. So `fit`/`predict` reject a
    /// depot-referencing readout on a subject that carries a reset, rather than
    /// silently feeding a zero depot into the readout (issue #650 review). A
    /// readout that only reads `central` is unaffected (the central concentration
    /// is already reset-correct).
    pub(crate) fn references_depot(&self) -> bool {
        if self.state_names.first().map(String::as_str) != Some("depot") {
            return false;
        }
        match &self.readout {
            crate::ode::OdeReadout::ObsCmt(_) => false,
            crate::ode::OdeReadout::Single(_) => {
                self.program.as_ref().is_some_and(|p| p.references_state(0))
            }
            crate::ode::OdeReadout::PerCmt(map) => {
                map.values().any(|r| r.program.as_ref().is_some_and(|p| p.references_state(0)))
            }
        }
    }
}

/// How the structural model's raw output is mapped to the observed `DV`.
///
/// Set by the `[scaling]` block in `.ferx` model files. The convention is
/// **divisive**: `pred_scaled = pred_raw / scale`. This matches the natural
/// reading of `obs_scale = V/1000` as "divide amount by V/1000 to get
/// concentration in the user's units."
///
/// Forms A/B (this enum) post-multiply analytical and ODE predictions
/// uniformly at the end of the prediction dispatcher. Form C (ODE-only
/// `y = <expr>`) is handled inside the ODE timeline loop via
/// `OdeSpec::output_fn` instead — it replaces the state readout entirely,
/// so it doesn't share the post-multiply path.
#[derive(Default)]
pub enum ScalingSpec {
    /// No scaling: prediction is returned as-is.
    #[default]
    None,
    /// Constant divisor applied to every prediction.
    ScalarScale(f64),
    /// Per-subject divisor evaluated from `(theta, eta, covariates, pk)`.
    /// Used for expressions like `obs_scale = 1000 / V`. `deriv` is the same
    /// expression compiled to a `Dual2`-differentiable program (issue #367), so
    /// the analytic gradient path can differentiate `f / scale` exactly;
    /// `None` for hand-constructed specs / closures with no parsed expression
    /// (those fall back to finite differences).
    ExpressionScale {
        scale_fn: ScaleFn,
        deriv: Option<crate::parser::model_parser::ScaleDerivProgram>,
    },
    /// Per-CMT dispatch for multi-analyte models (parent+metabolite,
    /// sum-of-moieties, free vs total, ...). Key is the 1-based CMT
    /// index from the data file's CMT column (matches
    /// `subject.obs_cmts[i]`, which is `usize`). Each entry is one of
    /// `None` / `ScalarScale` / `ExpressionScale` (no nested `PerCmt`
    /// — parser enforces).
    ///
    /// Fit-time validation requires every observed CMT in the population
    /// to have an entry; missing entries fall through to NaN predictions
    /// at runtime as a defensive guard against hand-constructed
    /// CompiledModels.
    PerCmt(HashMap<usize, ScalingSpec>),
}

impl ScalingSpec {
    /// Materialise the scale factors of observations on `obs_cmts`, all at one
    /// `(covariates, pk)` snapshot.
    ///
    /// Returns a `Vec<f64>` of length `obs_cmts.len()`, each entry
    /// `scale_for_cmt`. Production does not divide by one snapshot for a whole
    /// subject: `pk::obs_scale_divisors` evaluates each observation at its own record's
    /// covariates and `TIME`, as NONMEM's `S2 = V` reads `V` on the current record (#3248),
    /// and the adjoint plan divides by the same per-observation scale on the tape. See
    /// `docs/model-file/scaling.qmd`.
    ///
    /// Invalid scale values (0, negative, NaN, inf — e.g. from a covariate
    /// that's missing, or from a `1/(TVV-x)` near a singularity) propagate
    /// as `NaN` so the downstream divide produces a NaN prediction and
    /// the outer NLL goes NaN, matching the established loud-failure
    /// semantic used everywhere else in the scaling path.
    pub fn build_obs_scale_array(
        &self, theta: &[f64], eta: &[f64], covariates: &HashMap<String, f64>, pk: &PkParams,
        obs_cmts: &[usize],
    ) -> Vec<f64> {
        obs_cmts.iter().map(|&cmt| self.scale_for_cmt(theta, eta, covariates, pk, cmt)).collect()
    }

    /// The divisor of one observation on compartment `cmt`, at the `(covariates, pk)` snapshot
    /// the caller evaluated for it: the single implementation behind
    /// [`Self::build_obs_scale_array`] and `pk::obs_scale_divisors` (#3248). Invalid values
    /// come back `NaN`, as documented there.
    pub(crate) fn scale_for_cmt(
        &self, theta: &[f64], eta: &[f64], covariates: &HashMap<String, f64>, pk: &PkParams,
        cmt: usize,
    ) -> f64 {
        let s = match self {
            Self::None => return 1.0,
            Self::ScalarScale(k) => *k,
            Self::ExpressionScale { scale_fn, .. } => scale_fn(theta, eta, covariates, pk),
            Self::PerCmt(map) => match map.get(&cmt) {
                // Nested PerCmt is rejected at parse time; a hand-constructed CompiledModel
                // that bypasses validation lands here and gets NaN (loud failure → NaN OFV)
                // rather than 1.0, which would silently mis-scale a release-build fit (PR #85).
                Some(Self::PerCmt(_)) => {
                    debug_assert!(false, "nested PerCmt rejected at parse time");
                    f64::NAN
                }
                Some(inner) => return inner.scale_for_cmt(theta, eta, covariates, pk, cmt),
                // Validation in `fit()` catches this; defensive NaN.
                None => f64::NAN,
            },
        };
        if s > 0.0 && s.is_finite() {
            s
        } else {
            f64::NAN
        }
    }

    /// Returns true if this spec is a Form C readout shape that the AD
    /// path can't represent (currently only Form C lives outside
    /// `ScalingSpec` — see `OdeReadout::requires_fd`).
    ///
    /// `ScalingSpec` variants — including `ExpressionScale` and
    /// `PerCmt` — are all AD-compatible now via the per-observation scale
    /// array produced by `build_obs_scale_array`. Always returns `false`.
    /// Kept for symmetry with `OdeReadout::requires_fd` and forward
    /// compatibility (e.g. a future variant that genuinely can't fold
    /// into a Const slice).
    #[inline]
    #[cfg(any(test, feature = "test-support"))]
    pub fn requires_fd(&self) -> bool {
        match self {
            Self::None | Self::ScalarScale(_) | Self::ExpressionScale { .. } | Self::PerCmt(_) => {
                false
            }
        }
    }

    /// Returns true when materialising this spec needs a `pk_param_fn`
    /// evaluation. Only `ExpressionScale` consults `pk` (either directly
    /// or as an inner entry inside `PerCmt`). Lets callers skip the
    /// pk eval — which may be expensive on models with parsed expressions
    /// or NN forward passes — for the common `None` / `ScalarScale`
    /// cases. (Caught by Copilot review on PR #85.)
    #[inline]
    pub fn needs_pk_eval(&self) -> bool {
        match self {
            Self::None | Self::ScalarScale(_) => false,
            Self::ExpressionScale { .. } => true,
            Self::PerCmt(map) => map.values().any(Self::needs_pk_eval),
        }
    }

    /// **VESTIGIAL** (retained for the retired Enzyme-AD inner path; not consulted
    /// by any live routing — its only caller, `inner_optimizer::analytical_ad_unsupported`,
    /// is itself dead). Historically returned `true` when an `ExpressionScale` made the
    /// frozen-materialisation AD inner gradient unsafe, so the inner loop fell back to FD.
    ///
    /// Post-#486 this is **no longer how an η-dependent `obs_scale` is handled**: the live
    /// FOCE/FOCEI inner and outer gradients apply the exact η/θ quotient rule analytically
    /// (`provider::apply_expression_scale[_inner]`); only LTBS / TV-cov / IOV combinations
    /// route to FD, via their own gates — not this predicate. The historical ~12 OFV gap
    /// referenced the frozen-scale AD approximation, which is no longer used. Kept solely
    /// so the dead classifier compiles; do not re-wire it into routing without first
    /// removing the analytic `ExpressionScale` handling.
    #[inline]
    pub fn breaks_ad_inner_gradient(&self) -> bool {
        match self {
            Self::None | Self::ScalarScale(_) => false,
            Self::ExpressionScale { .. } => true,
            Self::PerCmt(map) => map.values().any(Self::breaks_ad_inner_gradient),
        }
    }
}

impl std::fmt::Debug for ScalingSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None => write!(f, "ScalingSpec::None"),
            Self::ScalarScale(k) => write!(f, "ScalingSpec::ScalarScale({})", k),
            Self::ExpressionScale { .. } => write!(f, "ScalingSpec::ExpressionScale {{ .. }}"),
            Self::PerCmt(map) => {
                let cmts: Vec<usize> = {
                    let mut v: Vec<usize> = map.keys().copied().collect();
                    v.sort();
                    v
                };
                write!(f, "ScalingSpec::PerCmt({:?})", cmts)
            }
        }
    }
}

/// The link function connecting an ETA's anchor theta to the individual
/// parameter — i.e. the scale on which `η` enters additively.
///
/// The mu-scale is `g(θ)`: the individual parameter is `g⁻¹(g(θ) + η)`.
/// Consumers that need the mu value itself use
/// [`crate::estimation::parameterization::compute_mu_k`]; consumers that only
/// care whether the parameter is lognormal use [`MuRef::log_transformed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuTransform {
    /// `P = THETA * exp(ETA)` / `exp(log(THETA) + ETA)` — mu-scale `log(θ)`.
    Log,
    /// `P = THETA + ETA` — mu-scale `θ`.
    Identity,
    /// `P = inv_logit(THETA + ETA)` — THETA is *already* on the logit scale,
    /// so the mu-scale is `θ` itself.
    Logit,
    /// `P = inv_logit(logit(THETA) + ETA)` — THETA is on the probability
    /// scale `(0,1)` and the mu-scale is `logit(θ)`.
    LogitProbability,
}

/// Associates an ETA with its mu-referencing anchor theta.
#[derive(Debug, Clone)]
pub struct MuRef {
    pub theta_name: String,
    /// Which link function relates `theta_name` to the individual parameter.
    pub transform: MuTransform,
}

impl MuRef {
    /// True when the individual parameter is lognormal in this ETA — patterns
    /// `THETA*exp(ETA)` and `exp(log(THETA)+ETA)`. False for the additive and
    /// both logit forms.
    ///
    /// This is the historical `log_transformed` flag; consumers that reason
    /// about the *mu scale* (rather than "is this eta lognormal?") should match
    /// on [`MuRef::transform`] instead.
    pub fn log_transformed(&self) -> bool {
        matches!(self.transform, MuTransform::Log)
    }
}

/// A mu-reference whose typical value is a function of **several** thetas and
/// subject covariates (#619) — the shape [`MuRef`] cannot hold because there is
/// no single anchor theta:
///
/// ```text
/// CL = (TVCL_NR + (CRCL - 90) * THETA_CRCL) * exp(ETA_CL)    # additive covariate
/// CL = TVCL * (WT / 70) ^ THETA_WT * exp(ETA_CL)              # estimated exponent
/// F  = inv_logit(LOGIT_F + THETA_SEX * SEX + ETA_F)           # logit-scale covariate
/// ```
///
/// The eta still enters additively on the mu scale, `P_i = g⁻¹(g(A_i(θ)) + η_i)`
/// with `A_i` the eta-free typical value evaluated at subject `i`'s covariates,
/// so the EM M-step for the group's thetas is well-posed: hold
/// `φ_i = g(A_i(θ)) + η_i` fixed and re-fit `θ` to the population of `φ_i`
/// (NONMEM's `MU_k = LOG(THETA(1) + (CRCL-90)*THETA(2))`). SAEM and IMP/IMPMAP
/// consume this; every other estimator ignores it, and [`CompiledModel::mu_refs`]
/// is unchanged by its presence (an eta may appear in both when the typical
/// value also matches a single-anchor pattern — the single-anchor entry keeps
/// serving the inner-loop centring and reporting consumers exactly as before).
#[derive(Debug, Clone)]
pub struct CovariateMuRef {
    /// The BSV eta this typical value carries.
    pub eta_name: String,
    /// Every theta the typical value reads, in declaration order. At least two —
    /// a single-theta typical value is a plain [`MuRef`] (the crate-internal
    /// `colliding_anchors` entries are the one exception).
    pub theta_names: Vec<String>,
    /// Which link relates the typical value to the individual parameter:
    /// [`MuTransform::Log`] for `A * exp(η)` / `exp(log(A) + η)`,
    /// [`MuTransform::Logit`] for `inv_logit(A + η)`. Never `Identity` or
    /// `LogitProbability` — those forms are not recorded.
    pub transform: MuTransform,
    /// Data covariates the typical value reads (names as written).
    pub covariate_names: Vec<String>,
    /// The subset of [`Self::theta_names`] the rest of the model also reads:
    /// every theta that reaches the likelihood by a route other than this
    /// typical value, including through another covariate mu-reference.
    ///
    /// Empty is the ordinary case. This is a description of the model, not the
    /// engine decision: two typical values sharing a theta (`CL` and `V1` both
    /// reading `TH_WT`) each list it here, yet SAEM and IMP/IMPMAP merge them
    /// into one group whose M-step can still drop the data term (#1620). What
    /// decides that is the crate-internal `read_outside_groups` — the same walk
    /// with every group's defining statement excluded — together with the
    /// mu-references the estimator left out of the group.
    pub shared_thetas: Vec<String>,
    /// The subset of [`Self::theta_names`] that reaches the likelihood through
    /// something **other than a recorded covariate mu-reference** — the same
    /// reachability walk as [`Self::shared_thetas`], with the taint stopped at
    /// *every* group's defining statement instead of only this one's.
    ///
    /// Two groups sharing a theta (`CL` and `V1` both reading `TH_WT`) list it
    /// in `shared_thetas` — each reads it outside the other — but not here.
    /// That distinction is what lets the estimator merge them into one joint
    /// M-step and still take the exact engine: once every member's `φ_i` is
    /// frozen, a theta read only by the members no longer reaches the data
    /// (#1620). A theta listed here keeps the observation term whatever the
    /// grouping.
    pub(crate) read_outside_groups: Vec<String>,
    /// Whether a right-hand side other than this group's own typical value also
    /// reads [`Self::eta_name`].
    ///
    /// The eta-side twin of `read_outside_groups`, and the second reason the
    /// exact engine can be inadmissible: the group step re-centres `η_ik` to
    /// hold `φ_i` fixed, which only leaves the data alone when this typical
    /// value is the eta's *only* consumer. Like such a theta it does not drop
    /// the group — it forces the prior-plus-data engine, which evaluates the
    /// observation term with the shift applied.
    pub(crate) eta_shared: bool,
    /// [`Self::read_outside_groups`] with the taint also stopped at every
    /// recorded **single-anchor** statement (`V2 = TVV2 * exp(ETA_V2)`, see
    /// [`Self::colliding_anchors`]).
    ///
    /// That anchor's `φ_i` is frozen only when the estimator takes it into the
    /// group (#1630); when it does not, the anchor's theta is live in the data
    /// after all, and the estimator adds it back. So this field is exact only
    /// together with that add-back, which is why `read_outside_groups` stays.
    pub(crate) read_outside_groups_and_anchors: Vec<String>,
    /// The single-anchor mu-references whose one theta this typical value also
    /// reads — `V2 = TVV2 * exp(ETA_V2)` next to a group on `V1 = TVV2 * TH_R *
    /// (WT/70)^TH_WT * exp(ETA_V1)` (#1630). Each is a one-theta entry of this
    /// same type, its reachability fields filled the same way, so SAEM and
    /// IMP/IMPMAP can take it into the group's joint M-step as a member instead
    /// of declining the group. Empty on the entries themselves.
    pub(crate) colliding_anchors: Vec<CovariateMuRef>,
    /// The eta-free typical value `A(θ, covariates)`, with every local
    /// `[individual_parameters]` definition it referenced resolved: each one
    /// emitted once as a line of the program and read by reference (#1699).
    pub(crate) typical: crate::parser::model_parser::TypicalProgram,
}

// ─────────────────────────────────────────────────────────────────────────────
//  Non-Gaussian endpoint types  (Phase 1: TTE / survival)
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(feature = "survival")]
/// Censoring type for a TTE event record.
#[derive(Debug, Clone)]
pub enum EventType {
    Exact,
    RightCensored,
    /// Event occurred in the half-open interval (left, right].
    IntervalCensored {
        left: f64,
        right: f64,
    },
}

/// A single non-Gaussian observation record on a subject.
///
/// Compiled unconditionally (Phase 4.0) so the categorical/count (Track C) and
/// Markov (Track D) endpoints share one observation stream on the default build.
/// Only the TTE `Event` variant stays behind the `survival` feature — the same
/// mixed-`cfg` shape `SimOutcome` already uses. The record variant is chosen by
/// the CMT's declared endpoint, never guessed from the DV value (§8.1).
#[derive(Debug, Clone)]
pub enum ObsRecord {
    /// TTE / survival event observation (gated behind the `survival` feature).
    #[cfg(feature = "survival")]
    Event {
        time: f64,
        event_type: EventType,
        /// Left truncation / delayed entry time (0.0 when none).
        /// The likelihood conditions on survival past entry_time:
        ///   H_eff(T) = H(T) − H(entry_time)
        entry_time: f64,
        cmt: usize,
    },
    /// Discrete-state observation: an integer category or Markov state index.
    /// Serves binary/ordinal (Track C) and DTMM/CTMM state observations
    /// (Track D); the CMT's declared endpoint disambiguates the meaning.
    /// Discrete-state (binary / categorical / Markov) observation. `time` is the
    /// **internal** occasion-shifted clock the engine and likelihood run on;
    /// `raw_time` is the TIME the input CSV carried, and is what every reported row
    /// (sdtab, `simulate()`, `predict_categorical`) must use so output joins back to
    /// the input and to covtab. They differ only for reset-delimited occasions.
    DiscreteState { time: f64, raw_time: f64, state: usize, cmt: usize },
    /// Non-negative integer count observation (Poisson / negative-binomial, Track C).
    /// Carries both clocks for the same reason [`Self::DiscreteState`] does — reporting
    /// must use `raw_time` or the rows cannot be joined back to the input.
    Count { time: f64, raw_time: f64, count: u32, cmt: usize },
}

impl ObsRecord {
    /// The record's CMT and engine time (an interval-censored event's right bound).
    pub(crate) fn cmt_and_time(&self) -> (usize, f64) {
        match self {
            #[cfg(feature = "survival")]
            ObsRecord::Event { cmt, time, .. } => (*cmt, *time),
            ObsRecord::DiscreteState { cmt, time, .. } | ObsRecord::Count { cmt, time, .. } => {
                (*cmt, *time)
            }
        }
    }

    /// The CMT the row was routed to — the same value for every variant.
    #[cfg(feature = "survival")]
    pub(crate) fn cmt(&self) -> usize {
        match self {
            ObsRecord::Event { cmt, .. }
            | ObsRecord::DiscreteState { cmt, .. }
            | ObsRecord::Count { cmt, .. } => *cmt,
        }
    }
}

#[cfg(feature = "survival")]
/// Analytic parametric hazard families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HazardFamily {
    Exponential,
    Weibull,
    Gompertz,
}

#[cfg(feature = "survival")]
/// Closure type for computing hazard parameters from (theta, eta, covariates).
///
/// Return layout by family:
///   Exponential: `[lambda]`
///   Weibull:     `[scale, shape]`
///   Gompertz:    `[alpha, gamma, loghr_term]`  (loghr_term cumulates log-hazard
///                 contributions from covariates; 0.0 when no covariates)
pub type HazardParamFn =
    Box<dyn Fn(&[f64], &[f64], &HashMap<String, f64>) -> Vec<f64> + Send + Sync>;

#[cfg(feature = "survival")]
/// Hazard specification for a TTE endpoint.
pub enum HazardSpec {
    Analytic {
        family: HazardFamily,
        param_fn: HazardParamFn,
    },
    /// Drug-driven hazard accumulated as an extra ODE state (joint PK-TTE, Phase 2).
    ///
    /// The parser appends a synthetic cumulative-hazard compartment to the model's
    /// ODE system (`__chz' = hazard`, initial value 0); `chz_state` is that
    /// compartment's index in the ODE state vector. The TTE likelihood reads
    /// `H(t)` from the integrated state `u[chz_state]` and `h(t)` from its
    /// derivative `du[chz_state]`, rather than from a closed-form family.
    OdeAccumulated {
        chz_state: usize,
    },
}

#[cfg(feature = "survival")]
impl std::fmt::Debug for HazardSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HazardSpec::Analytic { family, .. } => {
                write!(f, "HazardSpec::Analytic({family:?})")
            }
            HazardSpec::OdeAccumulated { chz_state } => {
                write!(f, "HazardSpec::OdeAccumulated(chz_state={chz_state})")
            }
        }
    }
}

#[cfg(feature = "survival")]
/// Hazard clock for a **repeated** TTE (RTTE) endpoint — how time is measured
/// between successive events (§3.3 of `plans/tte-survival-markov.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtteClock {
    /// Clock-forward / total time (Andersen–Gill), the default. The hazard is a
    /// function of *absolute* time; the cumulative hazard accumulates continuously
    /// over `[0, T]` and is **not** reset at events. NLL `Σ_k log h(t_k) − H(T)`.
    Forward,
    /// Clock-reset / gap time (renewal). The hazard depends on time *since the
    /// previous event*; the accumulator resets to 0 at each event. NLL
    /// `Σ_k log h(Δ_k) − Σ_k H(Δ_k)`. For an analytic hazard family this is exact with
    /// no ODE — the closed form is evaluated on each gap `Δ_k`
    /// ([`crate::survival::rtte_reset_nll_from_curves`]). A drug-driven ODE hazard would
    /// need the selective per-state reset (§8.8.6) and is still rejected at parse.
    Reset,
}

#[cfg(feature = "survival")]
/// Whether a TTE endpoint observes a single event per subject (standard TTE /
/// competing risks) or repeated events (RTTE). Orthogonal to [`HazardSpec`]'s
/// analytic-vs-ODE axis: a recurrent endpoint can carry either hazard shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TteRecurrence {
    /// Standard TTE: at most one event (plus optional censoring) per subject.
    /// The per-record likelihood terms are independent (Phase 1 / 1b / 2).
    Single,
    /// Repeated TTE (RTTE): multiple events per subject on one endpoint. The
    /// cumulative-hazard terms couple across a subject's records — see
    /// [`crate::survival::rtte_forward_nll_from_curves`].
    Repeated { clock: RtteClock },
}

#[cfg(feature = "survival")]
/// Link function for a categorical endpoint's linear predictor: logit (the default) or
/// probit (#2603). `cloglog` is rejected at parse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkFn {
    /// Logistic (log-odds) link: `p = 1 / (1 + exp(-lp))`.
    Logit,
    /// Probit link: `p = Φ(lp)`, the standard-normal CDF (#2603).
    Probit,
}

#[cfg(feature = "survival")]
/// Closure computing a categorical endpoint's linear predictor `lp` from
/// `(theta, eta, covariates)` — the log-odds for a `Binary` logit endpoint.
/// Mirrors [`HazardParamFn`]: evaluated once per observation record with a
/// *baseline* covariate snapshot (no time argument), so a time-varying covariate
/// on the predictor would be silently frozen and is guarded at parse.
pub type LinearPredictorFn =
    Box<dyn Fn(&[f64], &[f64], &HashMap<String, f64>) -> f64 + Send + Sync>;

#[cfg(feature = "survival")]
/// Distribution family of a `[count_model]` endpoint (#2877).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CountFamily {
    /// Poisson: `P(Y = k) = λᵏ e^{−λ} / k!`, variance `λ`.
    Poisson,
    /// Negative binomial in the mean / size parameterisation (`type = negbin`): mean `λ`,
    /// size `r > 0`, variance `λ + λ²/r`. The Poisson is the `r → ∞` limit.
    NegBin,
}

#[cfg(feature = "survival")]
/// Which scale a `[count_model]` mean expression is written on (#2877): `lambda = …` gives
/// the mean itself (it must evaluate to a finite positive number), `log_lambda = …` gives
/// `log λ` (any finite number).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CountMeanScale {
    /// `lambda = …`: the expression is the mean count `λ`.
    Linear,
    /// `log_lambda = …`: the expression is `log λ`.
    Log,
}

#[cfg(feature = "survival")]
/// Closure evaluating a `[count_model]` endpoint's parameters at one record from
/// `(theta, eta, covariates)`: `[mean, size]`, the mean on the endpoint's
/// [`CountMeanScale`] and the negative-binomial size `r` (`NaN` for a Poisson endpoint,
/// which has none). Called under the record's model-time scope, as
/// [`LinearPredictorFn`] is.
pub type CountParamFn =
    Box<dyn Fn(&[f64], &[f64], &HashMap<String, f64>) -> [f64; 2] + Send + Sync>;

#[cfg(feature = "markov")]
/// Closure building a CTMM generator matrix `Q(θ, η, covariates, state)` — the
/// S×S transition-intensity (generator) matrix for a continuous-time Markov
/// endpoint.
///
/// The off-diagonals `q_jk ≥ 0` (`j ≠ k`) are the `[markov_model] transition`
/// intensities; the builder fills the diagonal row-sum-zero
/// (`q_jj = −Σ_{k≠j} q_jk`) so the caller always receives a valid generator.
///
/// The `state` slice is the model's **ODE state vector at the current time**,
/// supplied only on the **time-inhomogeneous** (drug/PD-driven `Q(t)`, Phase 6,
/// #817) path so an intensity may reference an ODE state by name (e.g. a
/// concentration `central/V` or a PD response compartment). The builder resolves
/// those names against `state` via the endpoint's
/// [`generator_states`](EndpointLikelihood::Ctmm::generator_states) index map.
/// On the **time-homogeneous** (Phase 5) path no intensity references a state, so
/// callers pass an empty slice and the argument is ignored — the generator is
/// then a pure function of a *baseline* `(θ, η, covariates)` snapshot, and a
/// time-varying covariate on an intensity would be silently frozen (guarded at
/// parse/fit-setup).
pub type GeneratorFn = Box<
    dyn Fn(&[f64], &[f64], &HashMap<String, f64>, &[f64]) -> nalgebra::DMatrix<f64> + Send + Sync,
>;

#[cfg(feature = "markov")]
/// Closure evaluating every declared DTMM transition probability `P_jk(θ, η, covariates)`
/// at one record, in the order of the endpoint's
/// [`transitions`](EndpointLikelihood::Dtmm::transitions) list. Called under the record's
/// model-time scope, so a `TIME` term in an expression reads that record's time. The stay
/// probabilities are not returned — the endpoint fills `P_jj = 1 − Σ_{k≠j} P_jk`.
pub type TransitionProbFn =
    Box<dyn Fn(&[f64], &[f64], &HashMap<String, f64>) -> Vec<f64> + Send + Sync>;

#[cfg(feature = "survival")]
/// Per-CMT endpoint likelihood specification.
pub enum EndpointLikelihood {
    Gaussian(EndpointError),
    Tte {
        hazard: HazardSpec,
        /// Single event (standard TTE) vs. repeated events (RTTE). Defaults to
        /// `Single`; set to `Repeated` only when the model declares `type = rtte`.
        recurrence: TteRecurrence,
        /// Covariate names referenced by this hazard's **closed-form parameters**
        /// (analytic families — scale/shape/alpha/gamma/loghr). The analytic hazard
        /// is evaluated once per record with a *baseline* covariate snapshot (the
        /// [`HazardParamFn`] takes no time argument), so a time-varying covariate
        /// here would be silently frozen; `crate::model_checks::check_survival_tv_covariates`
        /// rejects that up front (#741). Empty for [`HazardSpec::OdeAccumulated`],
        /// whose covariate dependencies flow through the ODE system and are guarded
        /// by the whole-subject time-varying-covariate check instead.
        hazard_covariates: Vec<String>,
        /// Resolved, dual-evaluable form of an [`HazardSpec::Analytic`] hazard's parameter
        /// expressions, in the [`HazardParamFn`] layout minus a trailing absent `loghr`, for
        /// the **exact** η-Hessian of the FOCEI Laplace term (#2437).
        ///
        /// `None` for an [`HazardSpec::OdeAccumulated`] hazard (served by the RHS program) and
        /// for a hazard whose `param_fn` is an opaque Rust closure, which has no expression
        /// tree to compile; its terms then take FD. A parsed analytic hazard always has one.
        hazard_program: Option<crate::parser::model_parser::EndpointExprProgram>,
    },
    /// Binary / Bernoulli endpoint — mixed-effects logistic regression (§3.5 of
    /// `plans/categorical-endpoint-phase4.md`). `state ∈ {0,1}` is observed via
    /// [`ObsRecord::DiscreteState`]; the data term is `−Σ[y·log p + (1−y)·log(1−p)]`
    /// with `p = link⁻¹(lp)`.
    Binary {
        link: LinkFn,
        /// Linear predictor `lp` (log-odds) as a function of (theta, eta, covariates).
        lp_fn: LinearPredictorFn,
        /// Resolved, dual-evaluable form of the same predictor, for the **analytic**
        /// inner gradient: it yields `∂lp/∂(θ,η)` exactly, which the endpoint chains
        /// through the closed-form Bernoulli score `(p − y)` instead of
        /// finite-differencing the whole data term (#2024).
        ///
        /// `None` — and the endpoint keeps its FD gradient — only for an opaque Rust closure
        /// `lp_fn`; a parsed predictor always has one. A program past the gradient's
        /// dual dispatch cap still serves the exact η-Hessian; the gradient checks its own
        /// scope (#2437).
        lp_program: Option<crate::parser::model_parser::EndpointExprProgram>,
        /// Covariate names referenced by the linear predictor (including any reached
        /// transitively through `[individual_parameters]`). Evaluated at a baseline
        /// snapshot (the [`LinearPredictorFn`] takes no time argument), so a covariate
        /// listed here that turns out to be time-varying in the data is rejected at fit
        /// setup by `crate::model_checks::check_survival_tv_covariates` — the categorical
        /// analogue of [`Self::Tte`]'s `hazard_covariates` (#741).
        lp_covariates: Vec<String>,
    },
    /// Continuous-time Markov model (CTMM) endpoint — the discrete state
    /// `s ∈ {0..S−1}` is observed via [`ObsRecord::DiscreteState`] at irregular
    /// times, and the per-subject data term is `−Σ_m log P(Δt_m)[s_m, s_{m+1}]`
    /// with the transition-probability matrix `P(Δt) = expm(Q·Δt)` (§3.4/§8.7 of
    /// `plans/tte-survival-markov.md`). A time-homogeneous generator `Q(θ,η,cov)`
    /// is built once per subject from a baseline covariate snapshot; a drug-driven
    /// one (non-empty `generator_states`) is evaluated at the ODE states along
    /// each gap. Neither reads the record time. Gated behind `markov`
    /// (which implies `survival`).
    #[cfg(feature = "markov")]
    Ctmm {
        /// Number of states `S` (the generator is `S×S`).
        n_states: usize,
        /// Data DV code for each state, indexed by 0-based generator index:
        /// `state_codes[i]` is the integer DV value that denotes state `i`. The
        /// endpoint maps an observed [`ObsRecord::DiscreteState`] `state` (the raw
        /// DV code) back to its generator index through this table, so states may
        /// be coded with any non-negative integers (e.g. `1`/`2`), not only
        /// `0..S−1`. Length `== n_states`; codes are unique (checked at parse).
        state_codes: Vec<usize>,
        /// Builds the generator `Q(θ,η,cov,state)` — see [`GeneratorFn`].
        generator_fn: GeneratorFn,
        /// Resolved, dual-evaluable form of the same intensities, for the **analytic**
        /// derivatives: the likelihood evaluated on a dual number type (`expm(Q·Δt)` on it,
        /// or for a time-**inhomogeneous** endpoint the occupancy ODE with the ODE states
        /// from the dual state solve) instead of finite-differencing it (#759).
        ///
        /// `None` — and the endpoint keeps its FD gradient — only for an opaque Rust closure
        /// `generator_fn`; a parsed generator always has one.
        generator_program: Option<crate::parser::model_parser::CtmmGeneratorProgram>,
        /// Covariate names referenced by any transition intensity (including any
        /// reached transitively through `[individual_parameters]`). Evaluated at a
        /// baseline snapshot, so a covariate listed here that is time-varying in
        /// the data is rejected at fit setup by
        /// `crate::model_checks::check_survival_tv_covariates` — the CTMM analogue of
        /// [`Self::Tte`]'s `hazard_covariates` and [`Self::Binary`]'s
        /// `lp_covariates` (#741).
        generator_covariates: Vec<String>,
        /// ODE **state** names referenced by any transition intensity, paired with
        /// their index in the model's ODE state vector: `(state_name, ode_index)`.
        /// Non-empty **iff** the endpoint is time-**inhomogeneous** (drug/PD-driven
        /// `Q(t)`, Phase 6 #817) — an intensity references a model state, so the
        /// generator must be re-evaluated as the state evolves over each observation
        /// gap (occupancy ODE, [`crate::markov::ctmm_inhomogeneous_transition`])
        /// rather than built once per subject. **Empty** ⇒ time-homogeneous (Phase 5,
        /// `expm(Q·Δt)`). [`generator_fn`](Self::Ctmm::generator_fn) reads its `state`
        /// argument through this map.
        generator_states: Vec<(String, usize)>,
    },
    /// Discrete-time Markov model (DTMM) endpoint (Phase 4b, #2473) — the discrete state
    /// `s ∈ {0..S−1}` is observed via [`ObsRecord::DiscreteState`], and the probability of
    /// the state at scored record `k` depends on the state observed at record `k−1`:
    /// the per-subject data term is `−Σ_{k≥1} log P_k[s_{k−1}, s_k]`, the NONMEM
    /// `PREVIOUS`-DV `$PRED` likelihood. The subject's first scored record is conditioned
    /// on (it contributes nothing). `P_k` is a **per-record** transition-probability
    /// matrix, not a function of `Δt`: the `[markov_model] transition` expressions are
    /// the off-diagonal probabilities `P_jk`, evaluated at record `k` (its `TIME` and its
    /// covariates), and the stay probability `P_jj = 1 − Σ_{k≠j} P_jk` is filled in. A
    /// probability that reads an ODE model state (a drug-driven DTMM) is refused at parse.
    /// Gated behind `markov`.
    #[cfg(feature = "markov")]
    Dtmm {
        /// Number of states `S`.
        n_states: usize,
        /// Data DV code per state, indexed by 0-based state index — as
        /// [`Self::Ctmm`]'s `state_codes`.
        state_codes: Vec<usize>,
        /// `(from, to)` state indices of each declared off-diagonal transition, parallel
        /// to the outputs of [`prob_fn`](Self::Dtmm::prob_fn) (and of `prob_program`).
        /// `from != to`, pairs unique (checked at parse).
        transitions: Vec<(usize, usize)>,
        /// Evaluates every declared transition probability at one record — see
        /// [`TransitionProbFn`].
        prob_fn: TransitionProbFn,
        /// Resolved, dual-evaluable form of the same probabilities (one output per
        /// transition), for the **analytic** inner gradient: `∂P_jk/∂(θ,η)` exactly,
        /// chained through `∂(−log P)/∂P` instead of finite-differencing the data term.
        /// `None` — and the endpoint keeps its FD gradient — only for an opaque Rust closure
        /// `prob_fn`; a parsed probability always has one.
        prob_program: Option<crate::parser::model_parser::EndpointExprProgram>,
        /// Covariate names referenced by any transition probability (including those
        /// reached through `[individual_parameters]`). Read at the **record being scored**,
        /// from the reader's per-row snapshot (`Subject::endpoint_covariates`); a subject
        /// whose snapshot cannot be aligned with its records while one of these varies is
        /// refused at fit setup by `crate::model_checks::check_survival_tv_covariates` (#741).
        prob_covariates: Vec<String>,
    },
    /// Count endpoint (#2877): a non-negative integer DV observed via
    /// [`ObsRecord::Count`], scored per record against a Poisson or negative-binomial law
    /// with mean `λ(θ, η, covariates, TIME)` — the `[count_model]` block. The data term is
    /// `−Σ log P(Y = k_r)`, constant `ln Γ(k + 1)` included (NONMEM's `F_FLAG = 1`
    /// `−2·log PMF` convention).
    Count {
        family: CountFamily,
        /// Scale the mean expression is written on (`lambda` / `log_lambda`).
        scale: CountMeanScale,
        /// `[mean, size]` at one record — see [`CountParamFn`].
        param_fn: CountParamFn,
        /// Resolved, dual-evaluable form of the same expressions (the mean, then `r` for a
        /// negative binomial), for the exact inner / outer derivatives through the
        /// discrete term's plan. `None` — the endpoint keeps its FD gradient — when an
        /// expression cannot be represented exactly.
        param_program: Option<crate::parser::model_parser::EndpointExprProgram>,
        /// Covariate names the mean and size read (including through
        /// `[individual_parameters]`). Read at each record's own covariate snapshot, as
        /// [`Self::Binary`]'s `lp_covariates` are.
        count_covariates: Vec<String>,
    },
    // Ordinal deferred to Phase 4
}

#[cfg(feature = "survival")]
impl std::fmt::Debug for EndpointLikelihood {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EndpointLikelihood::Gaussian(e) => write!(f, "Gaussian({e:?})"),
            EndpointLikelihood::Tte { hazard, recurrence, .. } => {
                write!(f, "Tte({hazard:?}, {recurrence:?})")
            }
            EndpointLikelihood::Binary { link, .. } => write!(f, "Binary({link:?})"),
            EndpointLikelihood::Count { family, scale, .. } => {
                write!(f, "Count({family:?}, {scale:?})")
            }
            #[cfg(feature = "markov")]
            EndpointLikelihood::Ctmm { n_states, state_codes, .. } => {
                write!(f, "Ctmm(n_states={n_states}, codes={state_codes:?})")
            }
            #[cfg(feature = "markov")]
            EndpointLikelihood::Dtmm { n_states, state_codes, transitions, .. } => write!(
                f,
                "Dtmm(n_states={n_states}, codes={state_codes:?}, transitions={transitions:?})"
            ),
        }
    }
}

/// Outcome of a single simulated observation — replaces the previous `dv_sim: f64` field.
///
/// `Continuous` preserves the existing Gaussian path unchanged.
/// `Event` carries TTE-specific outputs (gated behind `survival` feature).
/// `Category`/`Count` (Phase 4.0) are the shared categorical/count/Markov draw
/// shapes; they compile unconditionally but have no producer until Track C/D.
#[derive(Debug, Clone)]
pub enum SimOutcome {
    /// Gaussian continuous prediction + residual noise (the only variant before Phase 1).
    Continuous { value: f64 },
    /// TTE event: simulated event time and whether it occurred before the censoring horizon.
    #[cfg(feature = "survival")]
    Event { time: f64, observed: bool },
    /// Categorical / discrete-state draw (binary, ordinal, DTMM/CTMM state) — Phase 4+.
    Category { state: usize },
    /// Count draw (Poisson / negative-binomial) — Phase 4+.
    Count { count: u32 },
}

impl SimOutcome {
    /// Extract the continuous value for Gaussian outcomes; NAN for all others.
    ///
    /// Calling this on a TTE `Event` row is a logic error; a `debug_assert` fires
    /// in debug builds to catch misuse early.
    pub fn continuous_value(&self) -> f64 {
        match self {
            SimOutcome::Continuous { value } => *value,
            #[cfg(feature = "survival")]
            SimOutcome::Event { .. } => {
                debug_assert!(
                    false,
                    "continuous_value() called on a TTE Event row — filter by CMT type first"
                );
                f64::NAN
            }
            SimOutcome::Category { .. } | SimOutcome::Count { .. } => {
                debug_assert!(
                    false,
                    "continuous_value() called on a categorical/count row — filter by CMT type first"
                );
                f64::NAN
            }
        }
    }
}

/// Prediction for one (subject, time, CMT) point — the predict-side analogue of
/// [`SimOutcome`] (`plans/tte-survival-markov.md` §8.8.1).
///
/// A non-Gaussian endpoint's prediction is a **probability vector or a curve, never
/// one scalar**, which is why the legacy `crate::api::PredictionResult` (`pred: f64`)
/// cannot carry it. That struct is unchanged and still backs the Gaussian
/// `crate::predict`; this enum backs the per-endpoint predictors
/// (`crate::api::predict_categorical` today).
///
/// Only variants with a **live producer** are declared. The plan also sketches
/// `Survival` and `Rate` arms; TTE prediction already ships as the richer
/// `crate::api::SurvivalPredictionResult` (S/H/h + CIF + median/mean, more than a
/// three-field variant would hold), so adding it would be an untestable dead arm. `Rate`
/// is the count endpoint's (#2877).
#[derive(Debug, Clone, PartialEq)]
pub enum Prediction {
    /// Gaussian continuous prediction (the existing scalar path).
    Continuous { pred: f64 },
    /// Category probabilities `P(Y = k)`, indexed by the endpoint's own state
    /// order. Binary uses `[1 − p, p]` so index == the observed 0/1 DV code.
    /// CTMM occupancy `π(t)` reuses this variant (#820), indexed by generator
    /// state; callers map back to DV codes through the endpoint's `state_codes`.
    CatProbs { probs: Vec<f64> },
    /// Count-endpoint prediction (#2877): the mean count `lambda` of the record and, for a
    /// negative-binomial endpoint, its size `r` (`None` for a Poisson endpoint).
    /// [`Prediction::prob`] turns it into `P(Y = k)`.
    Rate { lambda: f64, size: Option<f64> },
}

impl Prediction {
    /// `P(Y = k)` for state index `k` (or count `k`), or `None` when this is not a
    /// categorical or count prediction or `k` is out of range — for a count, above
    /// `u32::MAX`, the largest count a record carries. Keeps callers from indexing `probs`
    /// directly and panicking on a shape they did not check.
    pub fn prob(&self, k: usize) -> Option<f64> {
        match self {
            Prediction::CatProbs { probs } => probs.get(k).copied(),
            Prediction::Rate { lambda, size } => {
                let k = u32::try_from(k).ok()?;
                Some(crate::stats::special::count_pmf(*lambda, *size, f64::from(k)))
            }
            Prediction::Continuous { .. } => None,
        }
    }
}

/// A prediction attached to a specific endpoint CMT — the multi-endpoint analogue
/// of `crate::api::PredictionResult`, which has no CMT field because it predates
/// per-CMT endpoints.
#[derive(Debug, Clone, PartialEq)]
pub struct EndpointPredictionResult {
    pub id: String,
    /// CMT of the endpoint that produced this prediction.
    pub cmt: usize,
    /// Raw data TIME of the observation being predicted (matches sdtab / input).
    pub time: f64,
    /// Observed outcome at this record, when the dataset carries one — the 0/1 DV
    /// for a binary endpoint. Paired here so a caller can form a residual without
    /// re-joining against the input population.
    pub observed: Option<f64>,
    pub prediction: Prediction,
}

/// One `level NAME by COLUMN in PARENT` declaration in `[parameters]` (#1082): the
/// records of a subject that share a `COLUMN` value inside one group of `PARENT` (`ID`,
/// or the level declared just before it) form one group of this level.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LevelSpec {
    /// The level's name, which `kappa … at NAME` refers to.
    pub name: String,
    /// The data column whose value labels a record's group.
    pub column: String,
    /// `ID`, or the name of the level this one nests in.
    pub parent: String,
}

/// The variability levels below `ID` of a model that declares more than one (#1082).
///
/// The levels form one chain, `levels[0]` in `ID` and each later level in the one before
/// it, and a group is identified by its key path: `ARM = 1` in study 1 and `ARM = 1` in
/// study 2 are different groups. Each κ lives at exactly one level and is drawn once per
/// group of it, and all levels of a subject are integrated jointly in that subject's
/// marginal.
///
/// A model with one level — `iov_column` / `iov_occasion`, or a single `level` line,
/// which is its explicit spelling — has `None` here and is today's inter-occasion
/// variability.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NestedLevels {
    /// The levels, outermost first.
    pub levels: Vec<LevelSpec>,
    /// The level index of each κ, parallel to `CompiledModel::kappa_names`.
    pub kappa_level: Vec<usize>,
    /// Per random effect in `[η…, κ…]` order, the individual parameters whose own
    /// expression reads it — the `readers` the single-member check compares.
    pub readers: Vec<Vec<String>>,
}

/// The identity of a constructed model, keying its compiled plans (#2786). Minted from a global
/// counter, never reused, so a model built at a dropped one's address cannot be served its
/// plans; a clone is a new model and mints its own. Dropping it purges the model's plans.
#[derive(Debug)]
pub struct PlanId(u64);

impl PlanId {
    /// A fresh identity.
    pub fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        PlanId(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
    }
    pub(crate) fn get(&self) -> u64 {
        self.0
    }
}

impl Default for PlanId {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for PlanId {
    fn clone(&self) -> Self {
        Self::new()
    }
}

impl Drop for PlanId {
    fn drop(&mut self) {
        crate::parser::model_parser::rhs_regcode::kernel_jit::drop_model(self.0);
    }
}

/// A compiled model ready for estimation
pub struct CompiledModel {
    /// The model's identity: keys its compiled plans.
    pub plan_id: PlanId,
    pub name: String,
    pub pk_model: PkModel,
    pub error_model: ErrorModel,
    /// Residual error specification. For single-endpoint models this is
    /// `ErrorSpec::Single(error_model)`; for multi-endpoint models it carries
    /// the per-CMT dispatch and `error_model` holds a representative endpoint.
    pub error_spec: ErrorSpec,
    /// Fixed residual-error correlations declared by `block_sigma`.
    ///
    /// Empty for ordinary diagonal `$SIGMA` models. When non-empty, the
    /// residual-error helpers use each observation's sigma loadings to add both
    /// within-observation covariance terms (for `combined(...)` endpoints) and
    /// cross-observation covariance terms for paired same-time/same-occasion
    /// endpoint rows. This covers NONMEM `$SIGMA BLOCK` combined-error models
    /// and paired multi-endpoint records such as total/unbound assays.
    pub residual_correlations: Vec<ResidualCorrelation>,
    /// Within-group residual correlation from a `correlation <kind>(RHO) by COL`
    /// line (#1081). `None` for every model without one, and for one whose `ρ`
    /// θ is `FIX`ed at 0 (the parser drops the line, as it drops a `FIX` zero
    /// `block_sigma` off-diagonal).
    pub residual_serial: Option<ResidualSerial>,
    /// Non-Gaussian random-effect densities (#1716): each group is one Ω block whose ETAs
    /// follow a `density KIND(…)` (`gamma`, `t(ν)`, `copula(…)`, …) instead of `N(0, Ω)`. Empty for a
    /// Gaussian model. Every prior consumer adds
    /// `crate::stats::eta_density::correction_g` to its Gaussian term.
    pub eta_densities: Vec<crate::stats::eta_density::EtaDensity>,
    /// Non-Gaussian IOV densities (#1716): each group is one Ω_IOV block whose κs follow a
    /// `density` (κ positions `0..n_kappa`); every occasion's κ follows it. Empty for
    /// Gaussian IOV.
    pub kappa_densities: Vec<crate::stats::eta_density::EtaDensity>,
    pub pk_param_fn: PkParamFn,
    pub n_theta: usize,
    /// Number of between-subject variability (BSV) ETAs.
    pub n_eta: usize,
    /// Number of inter-occasion variability (IOV) kappa parameters.
    /// Zero when no `kappa` declarations are present.
    pub n_kappa: usize,
    pub n_epsilon: usize,
    pub theta_names: Vec<String>,
    /// BSV ETA names only (length == n_eta).
    pub eta_names: Vec<String>,
    /// IOV kappa names (length == n_kappa). Empty when no IOV.
    pub kappa_names: Vec<String>,
    /// Names of the individual parameters assigned in `[individual_parameters]`,
    /// in first-assignment order: every top-level assignment, plus a name
    /// assigned on every branch of an `if`/`else` when `[odes]`,
    /// `[structural_model]`, `[scaling]` or `[derived]` reads it (#357). The
    /// parser-synthesized `__ferx_ro_*` / `__ferx_pktime_*` parameters follow.
    /// Used by the FFI to label per-subject EBE individual parameter values (e.g.
    /// `CL`, `V`, `Ka`).
    ///
    /// **To read the i-th name's *value*, call
    /// [`indiv_param_values`](Self::indiv_param_values) (or
    /// [`indiv_param_value_map`](Self::indiv_param_value_map)), not
    /// `PkParams.values[pk_indices[i]]`.** `pk_indices` is parallel to this list on
    /// both engines, but it maps to the PK *slots* the engine consumes, and on an
    /// analytical model a placeholder entry is indistinguishable from a genuine `CL`
    /// entry — so the slot read silently returns `CL`'s value for every unbound name
    /// (#1356).
    ///
    /// Where `pk_indices[i]` comes from differs by engine:
    /// - **ODE and compartment-free models** route every name through
    ///   `ode_param_slots`: a canonical PK name (`CL`, `V`, `KA`, `F`,
    ///   `LAGTIME`, …, per `PkParams::name_to_index`) takes its fixed PK slot,
    ///   and every other name takes the lowest free slot that is not one of the
    ///   engine-reserved F/lagtime slots. A model declaring `V, KA, KE` in that
    ///   order therefore stores them at slots `1, 4, 0`, not `0, 1, 2`.
    /// - **Analytical models** give `pk_indices[i]` a real slot only when the
    ///   name is bound on the `[structural_model]` line (its canonical PK slot)
    ///   or referenced by a readout (#650, a spare slot). Every other name gets
    ///   a placeholder `0`, which aliases the `CL` slot rather than holding that
    ///   name's value; a name that differs from a bound name only in case (`v`
    ///   next to `V`) instead gets that bound name's slot (#1356). Most such names
    ///   (e.g. an intermediate `TVCL`) are never written to `PkParams`; a
    ///   modeled-dose `D{n}`/`R{n}` is written, to a spare slot above
    ///   `PK_IDX_LAGTIME`, but still cannot be read back through `pk_indices`.
    ///
    /// Bound: an ODE or compartment-free model whose names do not all fit the
    /// `MAX_PK_PARAMS`-slot layout is rejected at parse time by
    /// `ode_param_slots`, so on that layout every entry has a real slot.
    pub indiv_param_names: Vec<String>,
    /// Symbolic partial derivatives of every top-level `[individual_parameters]`
    /// assignment w.r.t. each θ and η axis, precomputed at parse time. Outer
    /// Vec is parallel to `indiv_param_names`; inner Vecs have length
    /// `n_theta` (user-declared θ) and `n_eta + n_kappa` (extended η) on the
    /// θ and η sides respectively.
    ///
    /// Reserved for a future analytical-η-gradient path. The original
    /// downstream consumers (Tier 4a milestones 3-5: augmented ODE RHS,
    /// Form C readout sensitivities, `gradient = sens` estimator wiring)
    /// were reverted in #145 after the `gradient = sens` path failed to
    /// deliver a wall-time win at low n_η. The partials themselves are
    /// still produced at parse time and are exercised by parser unit
    /// tests; they're kept on `CompiledModel` so the primitive is in
    /// place when a future symbolic-gradient consumer lands.
    ///
    /// Field itself is `pub` so external test fixtures and the
    /// `generate_data` binary can write `IndivParamPartials::empty()` into
    /// it. The inner Expression AST stays private — outside callers can
    /// only stuff in an empty placeholder, not read or mutate the
    /// parser-produced partials.
    #[allow(dead_code)] // no runtime consumer after #145; see field doc.
    pub indiv_param_partials: IndivParamPartials,
    pub default_params: ModelParameters,
    /// Per-eta flag (parallel to `eta_names` / omega diagonal): `true` when
    /// the user wrote `omega NAME ~ X (sd)` and the parser squared the value.
    /// Pure display metadata — the stored `default_params.omega` is always on
    /// the variance scale. Always `false` for etas declared inside a
    /// `block_omega`, which is variance-only.
    pub omega_init_as_sd: Vec<bool>,
    /// Per-sigma flag (parallel to `default_params.sigma.values`): `true` when
    /// the user wrote `sigma NAME ~ X (sd)`. Since #56 the .ferx default for
    /// sigma is variance — the parser `sqrt`s the variance-scale input into
    /// the internal SD representation. With `(sd)` the value is stored as-is.
    pub sigma_init_as_sd: Vec<bool>,
    /// Per-kappa flag (parallel to `kappa_names`): `true` when the user wrote
    /// `kappa NAME ~ X (sd)`. Empty when no kappa declarations are present.
    pub kappa_init_as_sd: Vec<bool>,
    /// Per-kappa sample-size weight (parallel to `kappa_names`, #1031): `Some`
    /// when the user wrote `kappa NAME ~ X weight = <expr>`, declaring
    /// `κ_ik ~ N(0, Ω_IOV / W_ik)` — the between-treatment-arm variability of a
    /// longitudinal MBMA, whose arm-level random effect scales with the number
    /// of subjects behind the arm. Empty when no kappa declarations are present.
    ///
    /// The scaling itself is applied by the parser, which desugars every
    /// reference to a weighted kappa in `[individual_parameters]` into
    /// `KAPPA / sqrt(W)`. That reparameterisation is exactly the hand-written
    /// form it replaces (`κ/√W` with `κ ~ N(0, Ω_IOV)` *is* `κ' ~ N(0, Ω_IOV/W)`),
    /// so every estimator, sensitivity, and diagnostic sees a model it already
    /// supports, and the estimated Ω_IOV stays the unweighted γ² a published
    /// analysis reports. This field is what the model carries for *reporting* —
    /// the source text plus an evaluator for the effective SD at a typical arm
    /// size (`γ/√W`), which is the number a reader actually needs.
    pub kappa_weights: Vec<Option<KappaWeight>>,
    /// Per-parameter priors declared with an inline `prior(value, rse = …)`
    /// (#254). Empty for an ordinary maximum-likelihood fit, in which case every
    /// objective is bit-identical to one computed before this field existed.
    ///
    /// This rides the **model**, not [`FitOptions`], because a prior changes the
    /// estimates: a caller who parses a `.ferx` file and then hands `fit()` a
    /// `FitOptions::default()` must not silently get an unpenalized fit back.
    /// (The covariate-NN regularizer makes the opposite choice — `nn_l2` is a
    /// `[fit_options]` key — because there the penalty is a *tuning* knob a
    /// caller legitimately sweeps.)
    ///
    /// Resolved against the packed layout by the internal `PriorSet` once per
    /// estimation stage.
    pub priors: Vec<ParameterPrior>,
    /// `[priors] from_fit = "…"` — the previous fit to import a prior from
    /// (#254 phase 2), as the path was written.
    ///
    /// This is the model-updating path: a published or previously-run model
    /// becomes the prior for a fit on new, sparse data, without the user
    /// transcribing a parameter table. Every free parameter the source fit
    /// reports with a usable standard error and whose name and family match a
    /// parameter of *this* model becomes `prior(estimate, rse = SE/estimate)` on
    /// this model's declared scale. An inline [`Self::priors`] entry on the same
    /// parameter wins, so one imported prior can be overridden without dropping
    /// the rest.
    ///
    /// A relative path is resolved against the **model file's** directory
    /// (`parse_model_file` / `parse_full_model_file`), matching how `[data]
    /// path` resolves; a model parsed from a string in memory has no directory
    /// and resolves against the process's working directory.
    ///
    /// **Consumed by the parser.** Every parse entry point calls
    /// `parser::model_parser::expand_prior_from_fit`, which reads the source fit,
    /// appends the imported priors to [`Self::priors`], records what it declined
    /// to import in [`Self::parse_warnings`], and leaves this field `None`. So a
    /// model that came from a file or a string has already been expanded, and a
    /// `Some` here means the expansion has not run.
    ///
    /// Once per *parse*, not once per fit — and a model needing data-derived
    /// bindings (`covariate_stats`, `levels`) is parsed twice, so it
    /// reads the file twice. Both reads precede any estimation, which is what
    /// the guarantee below is about.
    ///
    /// The read deliberately does *not* live in the estimation path. It used to,
    /// and that was wrong twice over: `build_prior_set` turns a failure into an
    /// *empty* prior set, and `run_covariance` / `run_sir` never call the
    /// validation that would have caught it — so a source fit that moved between
    /// the fit and the post-fit step silently un-penalized the standard errors.
    /// Reading per stage also left a window in which the file could change
    /// mid-fit, so the prior the optimizer minimised and the prior the report
    /// printed need not have been the same one.
    ///
    /// A caller that assembles a `CompiledModel` field by field and sets this
    /// must call `expand_prior_from_fit` itself; an unexpanded model is refused
    /// rather than fit unpenalized.
    pub prior_from_fit: Option<String>,
    /// Detected mu-referencing relationships: eta_name → (theta_name, transform).
    /// Populated by the parser; empty map means no mu-referencing detected.
    pub mu_refs: HashMap<String, MuRef>,
    /// Same as `mu_refs` but for IOV kappa parameters (kappa_name → MuRef).
    pub kappa_mu_refs: HashMap<String, MuRef>,
    /// Multi-theta (covariate) mu-references, one per eta (#619). Populated by
    /// the parser alongside `mu_refs`; consumed by the SAEM / IMP / IMPMAP
    /// M-steps only. Empty when no typical value reads two or more thetas.
    pub covariate_mu_refs: Vec<CovariateMuRef>,
    /// Computes covariate-adjusted typical values per subject for AD.
    /// Returns one value per `[individual_parameters]` assignment (in
    /// declaration order), evaluated with eta = 0. Covariates and theta are
    /// folded in; only eta is differentiated. The AD inner loop then
    /// computes `pk[pk_indices[i]] = tv[i] * exp(dot(sel_flat[i,:], eta))`,
    /// so `tv.len() == pk_indices.len() == eta_map.len() == sel_flat.len() / n_eta`,
    /// and the eta application is driven by `sel_flat` rather than being
    /// positional. When `Some`, enables AD gradient computation in the
    /// inner loop; when `None` (e.g. ODE models), falls back to FD.
    pub tv_fn: Option<TvFn>,
    /// Maps each `[individual_parameters]` assignment (by declaration order)
    /// to its PK parameter slot. E.g. for a model with CL, V, KA:
    /// `[PK_IDX_CL, PK_IDX_V, PK_IDX_KA] = [0, 1, 4]`. Parallel to the
    /// output of `tv_fn` and to `eta_map`; used by AD to route each tv
    /// value to the correct PK slot. Note: the index here is the
    /// assignment/tv index, *not* the eta index — see `eta_map` for the
    /// latter (they diverge when some params are eta-free).
    ///
    /// Also parallel to `indiv_param_names`; see that field for how each
    /// engine assigns the slot. On an analytical model a name that is neither
    /// bound on the `[structural_model]` line nor referenced by a readout gets a
    /// placeholder `0`, which aliases `PK_IDX_CL`, or the slot of a bound name
    /// it matches case-insensitively (#1356).
    pub pk_indices: Vec<usize>,
    /// Per-tv eta index: `eta_map[i]` is the eta index referenced by the
    /// i-th `[individual_parameters]` assignment, or -1 if the assignment
    /// references no eta (e.g. `Q = TVQ`). Parallel to `pk_indices` and the
    /// output of `tv_fn`; used by the AD path to correctly combine eta
    /// with each tv slot. Before this field existed the AD loop assumed
    /// `pk_indices.len() == n_eta` with 1:1 positional correspondence,
    /// which silently misaligned eta and produced NaN gradients for models
    /// with eta-free PK parameters like 2-cpt where `Q` is fixed.
    pub eta_map: Vec<i32>,
    /// Precomputed `pk_indices` as `Vec<f64>` — the form the AD functions
    /// actually want. Cached here so each BFGS gradient call doesn't
    /// reallocate and recast a tiny vector; on a 110k-find_ebe fit that
    /// saves several million allocations.
    pub pk_idx_f64: Vec<f64>,
    /// Precomputed one-hot eta selector (row-major, n_tv × n_eta) derived
    /// from `eta_map`. Same motivation as `pk_idx_f64`: built once, reused
    /// for every AD gradient evaluation.
    pub sel_flat: Vec<f64>,
    /// ODE specification. When `Some`, predictions use ODE integration instead of
    /// analytical PK equations. The `pk_param_fn` output is flattened and passed
    /// to the ODE RHS function as the parameter vector.
    pub ode_spec: Option<crate::ode::OdeSpec>,
    /// Compartment-indexed modeled-dose attributes (`D{cmt}` for `RATE=-2`) for
    /// **analytical** PK models (#324, #394). ODE models carry their own map on
    /// [`crate::ode::OdeSpec::dose_attr_map`] and leave this `Default` (empty) —
    /// the analytical dispatch paths read this field, the ODE paths read the
    /// `OdeSpec` one. Empty for the common analytical model with no `RATE=-2`
    /// dosing; populated by the parser when a `D{cmt}` individual parameter is
    /// declared. Used by [`crate::pk::compute_predictions`] callers to resolve
    /// modeled-duration doses to a concrete `rate`/`duration` before the
    /// closed-form math (mirrors the ODE `resolve_subject_doses` step).
    pub dose_attr_map: DoseAttrMap,
    /// Index of the first diffusion theta in the theta vector, and the parallel
    /// mapping from diffusion-theta index to ODE state index.
    /// `None` when no `[diffusion]` block is present.
    /// Used by `ekf_rows` to read current diffusion variances from `theta`
    /// without requiring mutation of `ode_spec` during estimation.
    pub diffusion_theta_start: Option<usize>,
    /// For each diffusion theta (offset from `diffusion_theta_start`),
    /// the index of the ODE state it applies to. Parallel to the diffusion
    /// theta slice of `theta`. Empty when `diffusion_theta_start` is `None`.
    pub diffusion_state_indices: Vec<usize>,
    /// The model's own LOQ-censoring method: the file's `[fit_options] bloq_method`
    /// when the parser read one, `Drop` otherwise. It is what a call that leaves
    /// [`FitOptions::bloq_method`] at `None` runs under; a call setting it `Some`
    /// overrides this for that call only (#1824). Engine code reads the method in
    /// force through `CompiledModel::bloq_in_force`, never this field.
    pub bloq_method: BloqMethod,
    /// Covariate names referenced by any expression in the model (preserved
    /// in the case the modeller wrote). Validated against the data's covariate
    /// columns before a fit so that a missing/misspelt covariate fails loudly
    /// instead of silently evaluating to zero.
    pub referenced_covariates: Vec<String>,
    /// The parsed, desugared `[covariate_model]` block (#1111). `None` when the
    /// block is absent — every model written before this block existed, and
    /// every model that states its covariate effects classically inside
    /// `[individual_parameters]`.
    ///
    /// The block is *sugar*: it is rewritten into ordinary
    /// `[individual_parameters]` expressions and `theta` declarations before
    /// anything else reads the model, so nothing downstream of the parser
    /// special-cases it. This field is the structured echo of what was written
    /// — the surface a covariate search reads instead of the `.ferx` text.
    pub covariate_model: Option<CovariateModelSpec>,
    /// Mirror of [`FitOptions::gradient_method`] so the inner loop can
    /// dispatch at runtime without threading the options struct through
    /// every call site. Set by `fit_from_files`
    /// automatically; callers invoking `fit` with a
    /// hand-built `CompiledModel` must set this field to match
    /// `options.gradient_method` themselves. A mismatch is not detected —
    /// `find_ebe` reads this field, not `options`.
    pub gradient_method: GradientMethod,
    /// Warnings generated at parse time (e.g. mu-referencing disabled for
    /// conditional parameters).  Prepended to `FitResult.warnings` by `fit()`.
    pub parse_warnings: Vec<String>,
    /// True when an individual parameter is assigned inside an `if`-branch that
    /// references an ETA (e.g. `if (WT>70) { CL = TVCL*exp(ETA_CL) } else {...}`).
    /// Set by the parser. The analytical AD kernels can't represent the branch
    /// structure, so `inner_optimizer::analytical_ad_unsupported` routes such
    /// models to FD. (Structured replacement for matching the "conditional
    /// parameter" `parse_warnings` string.)
    pub has_conditional_eta_params: bool,
    /// True when the prediction has a kink an inner search can stall at: an `if`, `min`, `max`,
    /// `clamp`, `abs`, `floor`, `ceil` or `round` whose condition or operand depends on a
    /// random effect or a state, in `[individual_parameters]` or a `[scaling]` `y` readout. Set by
    /// the parser (#3210). It turns the inner stall escape on by default on an ODE model (a
    /// closed-form model has no stall stop; [`FitOptions::inner_kick`] turns it on everywhere). `[odes]` switches and η-moved event
    /// times are kinks it does not detect.
    pub prediction_has_kink: bool,
    /// The individual parameters ([`Self::indiv_param_names`]) that read a random effect.
    pub eta_params: Vec<usize>,
    /// Per-ETA transformation metadata derived from the `[individual_parameters]`
    /// expressions at parse time. Length ≤ n_eta (only ETAs whose expression was
    /// classified are present). Forwarded into `FitResult`.
    pub eta_param_info: Vec<EtaParamInfo>,
    /// Scale each IOV kappa enters its individual parameter on, **parallel to
    /// `kappa_names`** (#1643): `LogNormal` under `exp`, `Logit` under
    /// `inv_logit`, `Additive` when only `+`/`-` sit between the kappa and the
    /// assignment, `Custom` otherwise (or when its uses disagree). Never
    /// `LogitProbability`. Forwarded into `FitResult`.
    pub kappa_param_types: Vec<EtaParamType>,
    /// What each IOV kappa follows when it carries a `density` (#1716), parallel to
    /// `kappa_names`; `None` for a Gaussian κ, empty for a model with none. Forwarded into
    /// `FitResult` for the KAPPA rows' notes.
    pub kappa_distributions: Vec<Option<EtaDistribution>>,
    /// The sign each random effect enters its scale with (#3262), by slot: the
    /// BSV ETAs (`eta_names`), then the kappas (`kappa_names`). `Some(1)` for
    /// `exp(η)` or `TV + η`, `Some(-1)` for `exp(-η)`, `TV / exp(η)` or `TV - η`,
    /// `None` when its uses disagree (`+η` in one parameter or `if` branch, `-η`
    /// in another). Read **by use**, on the variables the scale walk takes as
    /// the ETA's parameters (one a consuming block reads, or one nothing reads),
    /// as the ETA's type is (`MTT = TV * exp(η)` read only as `KTR = 4 / MTT` is
    /// `−`). Meaningful only beside a `LogNormal` or `Additive` type. The sign of
    /// the η-free factor (`-TV * exp(η)`) is measured at fit time instead, on the
    /// data. `omega_param_corr` and `omega_iov_param_corr` read both.
    pub random_effect_signs: Vec<Option<i8>>,
    /// Per-theta transformation: `theta_transform[i]` describes whether theta i
    /// is used on the natural (Identity), log, or logit scale. Length == n_theta.
    pub theta_transform: Vec<ThetaTransform>,
    /// Per-theta Delattre class for the mixed BIC (#1177): `true` when theta i
    /// enters — directly or through intermediate `[individual_parameters]`
    /// assignments — an individual parameter that carries an ETA or KAPPA, so it
    /// is penalised on `ln(n_subjects)` rather than `ln(n_obs)` (Delattre et al.
    /// 2014; compatible with Pharmpy's `calculate_bic`). Length == n_theta;
    /// `[covariate_model]` thetas are classified after desugaring.
    pub theta_eta_linked: Vec<bool>,
    /// Parsed `[covariate_nn NAME]` blocks (one entry per block in the model
    /// file). Empty when the `nn` feature is off or no block is present.
    ///
    /// Consumed by `build_pk_param_fn` and `tv_fn`: each NN's forward output is
    /// pre-computed once per call and looked up by `Expression::NnOutput` via
    /// the `NAME.OUTPUT` dot-access syntax. Weights live in `theta` starting at
    /// `weights_offset` for `mapper.n_weights()` slots, so they participate in
    /// the optimizer vector like any other theta.
    #[cfg(feature = "nn")]
    pub covariate_nns: Vec<crate::nn::CovariateNn>,
    /// How the structural model's raw output is mapped to the observed `DV`.
    /// Default `ScalingSpec::None` preserves the historical behaviour where
    /// the prediction is returned unchanged. Forms A/B from the `[scaling]`
    /// block populate this field; Form C lives on `ode_spec.output_fn`.
    pub scaling: ScalingSpec,
    /// Log-transform-both-sides (LTBS) active. When `true`, the effective
    /// prediction is `log(f)` and the residual error is additive on the log
    /// scale (matching NONMEM's `Y = LOG(F) + EPS`). Set by the parser when
    /// the `[error_model]` uses `log(DV) ~ additive(...)` or
    /// `DV ~ log_additive(...)`. The prediction sinks log-wrap their output
    /// when this is set, so IPRED/PRED/IWRES/CWRES and simulated DV are all
    /// reported on the log scale.
    pub log_transform: bool,
    /// Only meaningful when `log_transform` is `true`. `true` means the data's
    /// `DV` column is *already* on the log scale (case 1, `DV ~ log_additive`),
    /// so `fit()` must NOT log-transform it again; `false` means `DV` is on the
    /// natural scale (case 2, `log(DV) ~ additive`) and `fit()` log-transforms
    /// the observations once at load. Ignored when `log_transform` is `false`.
    pub dv_pre_logged: bool,
    /// Derived expression specifications from `[derived]` block.
    /// Empty when no `[derived]` block is present. Evaluated post-fit.
    pub derived_exprs: Vec<DerivedExprSpec>,
    /// Column names from `[output]` block. Validated at fit time.
    pub output_columns: Vec<String>,
    /// Per-CMT non-Gaussian endpoint specifications.
    /// Empty for models with only Gaussian observations.
    /// Keyed by the CMT value declared in `[event_model]` / future blocks.
    /// A `BTreeMap`, so iteration is in ascending CMT order on every compile: every
    /// sum, emitted row and first-wins message over endpoints is reproducible (#2531).
    #[cfg(feature = "survival")]
    pub endpoints: std::collections::BTreeMap<usize, EndpointLikelihood>,
    /// FREM configuration. When `Some`, the model uses FREMTYPE-based
    /// observation dispatch: covariate pseudo-observations use individual
    /// parameter values as predictions and a near-zero additive sigma.
    pub frem_config: Option<FremConfig>,
    /// IIV on residual error (NONMEM `Y = IPRED + EPS*EXP(ETA)`). When `Some(k)`,
    /// eta index `k` is a random effect that scales the residual standard
    /// deviation per subject: the residual variance for every observation is
    /// multiplied by `exp(2*eta[k])`. The eta is declared as an ordinary
    /// `omega` in `[parameters]` and wired here via `iiv_on_ruv = NAME` in
    /// `[error_model]`; it is NOT referenced by any individual parameter, so it
    /// carries no `EtaParamInfo` entry and the PK closure ignores it. See #409.
    pub residual_error_eta: Option<usize>,
    /// Non-zero initial compartment amounts for **analytical** PK models, from
    /// the `[initial_conditions]` block (issue #521). Empty for the common case
    /// (zero initial state) and for ODE models (which seed state via
    /// `ode_spec.init_fn` instead). Each entry layers a closed-form
    /// `F`-bypassed bolus impulse onto the dose-driven prediction; see
    /// [`AnalyticalInit`] and `pk::add_analytical_init`.
    pub analytical_init: Vec<AnalyticalInit>,
    /// Full Form C output readout (`[scaling] y = <expr>`) for **analytical** PK
    /// models (issue #650). `None` for the common case (built-in concentration
    /// readout), for Forms A/B (`obs_scale`, stored in [`Self::scaling`]), and
    /// for ODE models (whose Form C readout lives on `ode_spec.readout`). When
    /// `Some`, the readout replaces the built-in concentration prediction; see
    /// [`AnalyticReadout`].
    pub analytic_readout: Option<AnalyticReadout>,
    /// Custom residual-error magnitude (#484). `None` for the common case where
    /// every sigma is a bare parameter (the legacy variance path). `Some` when
    /// the `[error_model]` makes a sigma's magnitude an expression of TIME /
    /// covariates / theta; the FOCE/FOCEI likelihood then scales each
    /// observation's sigma loadings by [`RuvMagnitude::eval_obs`].
    pub ruv_magnitude: Option<RuvMagnitude>,
    /// A synthesized ODE representation of an analytical absorption model that carries one,
    /// used as a runtime fallback when the closed form cannot serve a particular subject. The
    /// analytic transit (`one_cpt_transit` / `two_cpt_transit`, #386) and inverse-Gaussian
    /// (`one_cpt_ig` / `two_cpt_ig`, #790) closed forms assume constant parameters over each
    /// absorption window, so a mid-profile `TIME` switch or time-varying covariates route to
    /// this exact ODE (`transit()` / `igd()`) equivalent instead (a full boxed sub-model, built
    /// eagerly at parse time so it reuses the whole ODE prediction/sensitivity path unchanged).
    /// For IG it is also the target of the parameter-dependent flip-flop reroute (`ke` outside
    /// the tilting convergence domain); transit's closed form serves every rate (#3258).
    ///
    /// `None` means the model has **no ODE fallback**, for any of three reasons: it is not a
    /// closed-form absorption model at all; it is one the desugar declines by name (a
    /// `lagtime`/`f` mapping that shadows a reserved slot, a user `[odes]` / `[scaling]` /
    /// `[initial_conditions]` block, a dose-attribute parameter in a disposition role); or the
    /// twin *was* reconstructed and its own parse rejected it (#1008), in which case the model
    /// carries a `W_ABSORPTION_TWIN_DECLINED` [`Self::parse_warnings`] entry naming the reason —
    /// read it with `absorption_twin_decline_reason`. The cause set is open-ended by
    /// construction (the twin is an ODE model, so every ODE-scoped parse check applies to it and
    /// not to the analytical primary), so do not treat `None` as "outside the desugar's scope".
    /// See [`CompiledModel::effective_for`], [`AbsorptionOdeEquivalent`], and the parser's
    /// `absorption_ode_equivalent_source` (#486, #790, #1008).
    pub absorption_ode_equivalent: Option<AbsorptionOdeEquivalent>,
    /// `$MIXTURE`-style discrete latent subpopulations (#977). `Some` when the
    /// model file carries a `[mixture]` block: the subject marginal becomes a
    /// covariate-weighted mixture over `n_classes` class-conditional
    /// likelihoods, and the reserved `MIXNUM` index (1..=K) selects
    /// class-specific typical values in `[individual_parameters]`. `None` for an
    /// ordinary single-population model. Phase 1 (#977) parses and validates the
    /// spec; `fit()` errors until the objective is wired.
    pub mixture: Option<MixtureSpec>,
}

/// The ODE representation of an analytical absorption model that carries one (a plain
/// `one_cpt_transit` / `two_cpt_transit`, or `one_cpt_ig` / `two_cpt_ig`), built **eagerly at
/// parse time** from the equivalent's reconstructed `.ferx` source.
///
/// It used to be built lazily (a `OnceLock` compiled the source on first use, so a fit whose
/// subjects never hit the fallback paid no extra parse), with a build failure turned into a
/// `.expect()` panic on the grounds that the source "is reconstructed from already-validated
/// blocks". That reasoning was structurally wrong: the twin is an **ODE** model while the
/// primary is **analytical**, so every ODE-scoped parse check runs on the twin and not on the
/// primary, and a model the primary accepts can produce a twin the parser rejects — which
/// surfaced as an internal panic mid-fit, the first time a TV-covariate / `TIME` / IOV / SS /
/// infusion subject rerouted (#1003 hit it twice; #1008 found a third live door, an individual
/// parameter named `CENTRAL`/`PERIPH` colliding with the twin's state names). Building at
/// parse time makes the failure a parse-time **decline** instead: `parse_full_model` attaches
/// `None`, records a parse warning, and the model stays closed-form, exactly as if the desugar
/// had declined it. The cost is one extra parse of the twin source per transit/IG model
/// (~12 ms measured at `ci-test` opt level, ≈ the primary's own parse; paid once, where the
/// lazy path paid the same parse on first reroute). See [`CompiledModel::effective_for`]
/// (#486, #790, #1008).
pub struct AbsorptionOdeEquivalent {
    built: Box<CompiledModel>,
}

impl AbsorptionOdeEquivalent {
    /// Parse the reconstructed twin source into the boxed sub-model. `Err` carries the twin
    /// parser's own message; the caller (`parse_full_model`) declines the twin and records it
    /// as a parse warning rather than failing the primary parse (#1008). The source contains
    /// no `pk one_cpt_transit`/…/`pk two_cpt_ig` line, so this parse cannot recurse into the
    /// desugar that produced it.
    pub(crate) fn build(source: &str) -> Result<Self, String> {
        let built = crate::parser::model_parser::parse_model_string(source)?;
        Ok(Self { built: Box::new(built) })
    }

    /// The ODE equivalent sub-model.
    pub(crate) fn built(&self) -> &CompiledModel {
        &self.built
    }

    /// Stamp the call-time ODE solver tolerances onto the twin so rerouted subjects integrate
    /// at the requested accuracy. Called by [`CompiledModel::sync_ode_solver_opts`]. Without
    /// this, a closed-form transit/IG primary is analytic — its own `ode_spec` stamp is a
    /// no-op — so every rerouted (TV-cov / `TIME` / IOV) subject silently integrated at the
    /// tolerance baked into the twin's re-emitted `[fit_options]` (#814). The twin is itself
    /// an ODE model, so this stamps its `ode_spec.solver_opts`; it carries no nested twin, so
    /// the twin-branch in `sync_ode_solver_opts` is a no-op.
    pub(crate) fn sync_solver_opts(&mut self, opts: &FitOptions) {
        self.built.sync_ode_solver_opts(opts);
    }
}

/// The marker that separates the fixed `W_ABSORPTION_TWIN_DECLINED` text from the twin parser's
/// own reason (#1008). Written by [`absorption_twin_declined_warning`] and read back by
/// [`absorption_twin_decline_reason`], so the round-trip is one constant rather than two
/// independent substring guesses. The fixed text contains no other occurrence, so splitting on
/// the first one recovers the reason exactly — including a reason that itself says "Reason:".
pub const TWIN_DECLINE_REASON_MARKER: &str = " Reason: ";

/// The parse warning recorded when an absorption model's ODE twin was reconstructed but its own
/// parse rejected it (#1008).
///
/// The reason goes **last**, behind [`TWIN_DECLINE_REASON_MARKER`], for two reasons: the fixed
/// consequence text (which features the model just lost) reads first, and the variable tail is
/// recoverable verbatim by [`absorption_twin_decline_reason`] so the up-front rejection messages
/// in `api::validation` can quote it. The twin parser's message is trimmed and given a sentence
/// terminator — most parser errors carry none, and without this the reason ran into the
/// following sentence.
pub fn absorption_twin_declined_warning(reason: &str) -> String {
    let reason = reason.trim();
    let terminator = if reason.ends_with(['.', '!', '?']) { "" } else { "." };
    format!(
        "This absorption model's ODE equivalent could not be built, so the model stays \
         closed-form. Subjects needing the ODE fallback (time-varying covariates, a \
         `TIME`-dependent parameter, IOV, steady-state or infusion doses, or the flip-flop \
         regime) will be rejected with an explicit error instead of silently rerouting \
         (W_ABSORPTION_TWIN_DECLINED, #1008).{TWIN_DECLINE_REASON_MARKER}{reason}{terminator}"
    )
}

/// The `#1008` twin-decline reason `model` recorded at parse time, or `None` when its twin was
/// never declined that way (it built, or the desugar declined it by name before reconstructing
/// a source).
///
/// The reason lives in [`CompiledModel::parse_warnings`] rather than in a field of its own:
/// `CompiledModel` is not `#[non_exhaustive]`, so a new public field would be a breaking change
/// for struct-literal construction, and `parse_warnings` is already the model's parse-diagnostics
/// channel. That makes the `W_ABSORPTION_TWIN_DECLINED` token load-bearing — it is what
/// `classify_warning` and `api::validation::parse_warning_to_code` key on too — so it is written
/// and read in one place here.
pub fn absorption_twin_decline_reason(model: &CompiledModel) -> Option<&str> {
    model
        .parse_warnings
        .iter()
        .find(|w| w.contains("W_ABSORPTION_TWIN_DECLINED"))
        .and_then(|w| w.split_once(TWIN_DECLINE_REASON_MARKER))
        .map(|(_, reason)| reason)
}

/// The parse note that lists the `omega NAME ~ 0 FIX` placeholder ηs a model dropped (#3150),
/// and the token `parse_warning_to_code` keys on. It carries no `classify_warning` arm, so it is
/// an ordinary warning. Like the twin-decline reason it lives in
/// [`CompiledModel::parse_warnings`], not in a field of its own.
pub const ZERO_FIX_ETA_TOKEN: &str = "W_ZERO_FIX_ETA_DROPPED";

/// The [`ZERO_FIX_ETA_TOKEN`] note of `model`, if it dropped any placeholder η. An input sized
/// for the declared Ω (a supplied Ω, a table of η) is refused for its shape; this is what the
/// refusal quotes so the user sees which ηs are gone.
pub fn dropped_zero_eta_note(model: &CompiledModel) -> Option<&str> {
    model.parse_warnings.iter().map(String::as_str).find(|w| w.starts_with(ZERO_FIX_ETA_TOKEN))
}

/// FREM (Full Random Effects Model) configuration.
///
/// Maps FREMTYPE observation-type values to (theta_index, eta_index) pairs
/// so the likelihood can compute covariate pseudo-observation predictions
/// as `theta[theta_idx] + eta[eta_idx]` and use a near-zero additive sigma.
#[derive(Debug, Clone)]
pub struct FremConfig {
    /// Maps FREMTYPE value (100, 200, ...) → (theta_index, eta_index).
    /// For FREMTYPE observations, the prediction is
    /// `theta[theta_idx] + eta[eta_idx]`.
    pub fremtype_to_indices: HashMap<u16, (usize, usize)>,
    /// Index into `sigma_values` for the covariate error sigma (EPSCOV).
    pub covariate_sigma_index: usize,
}

/// Inner-loop (per-subject EBE) gradient method.
///
/// The inner optimizer is BFGS; what differs across variants is how the
/// gradient of the individual NLL w.r.t. ETA is computed.
///
/// - `Auto` (default): the exact adjoint gradient (the compiled per-subject plans) for every
///   model the parser accepts — closed-form, ODE, compartment-free, LTBS, expression scale,
///   SDE, IOV. `Fd` is taken only for a subject whose plan fails at a point (reported as
///   `W_PLAN_FD_FALLBACK`). The resolved per-subject route is reported in the startup banner.
/// - `Fd`: central finite differences on the forward NLL. Performs `2·n_eta`
///   forward evaluations per gradient, so cost scales linearly with the
///   number of random effects. Always available, including for ODE models.
/// - `Ad`: retired. The Enzyme automatic-differentiation path was removed in
///   favour of the analytic `Dual2` provider; requesting it errors with
///   `E_AD_RETIRED`. Retained as a parse-then-error alias so old model files
///   surface a clear migration message. Use `Auto` or `Fd` instead.
///
/// ## Numerical equivalence
///
/// The analytic `Dual2` gradient is exact up to floating-point roundoff; FD
/// introduces `O(1e-9)` noise per component. For well-conditioned problems
/// both converge to the same OFV within line-search tolerance.
///
/// Serialised as its `[fit_options]` token (`auto` / `ad` / `fd`), the spelling a fit's
/// [`ScoringSettings`](crate::estimation::population_check::ScoringSettings) records it under (#1835).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GradientMethod {
    #[default]
    Auto,
    Ad,
    Fd,
}

// Where a call's `gradient = fd` lives while it runs (#1613): one thread-local, and the pool
// that carries it — the shape `estimation::inner_optimizer::LOCAL_INNER` has, for the same
// reasons. `fit` takes `&CompiledModel` and `CompiledModel` is not `Clone`, so the call cannot
// stamp its options onto the model; before #1613 only the file entry points did, and a direct
// `fit()` with `FitOptions { gradient_method: Fd, .. }` ran on the analytic gradient with no
// warning. The flag is per thread rather than per model, so it also reaches a closed-form
// absorption model's ODE twin (`CompiledModel::effective_for`), a separate `CompiledModel`
// no stamp ever touched.
thread_local! {
    /// `None` outside any fit-scoped call (and on every worker of the shared pool), which
    /// reads as "not forced".
    static LOCAL_FORCED_FD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Install `fd` for a pool worker's whole lifetime (its `start_handler`).
pub fn install_worker_forced_fd(fd: bool) {
    LOCAL_FORCED_FD.set(Some(fd));
}

/// Arms this call's `gradient = fd` on this thread until the guard drops, restoring whatever
/// was in force before on every exit path. Arming reaches this thread only; the fan-out is
/// carried by `pool::FitScope`, exactly as for the inner settings.
#[must_use = "the forced-FD flag is disarmed as soon as this guard drops"]
pub struct ForcedFdGuard {
    prev: Option<bool>,
}

/// See [`ForcedFdGuard`]. `false` arms `Some(false)`, so a nested call that did not ask for
/// FD reads "not forced", not the enclosing call's flag.
pub fn arm_forced_fd(fd: bool) -> ForcedFdGuard {
    ForcedFdGuard { prev: LOCAL_FORCED_FD.replace(Some(fd)) }
}

impl Drop for ForcedFdGuard {
    fn drop(&mut self) {
        LOCAL_FORCED_FD.set(self.prev);
    }
}

impl GradientMethod {
    /// Whether the running call must use finite differences for every gradient it takes:
    /// the model says `gradient = fd`, **or** the fit-scoped call this thread is serving
    /// does (`FitOptions::gradient_method`, armed by `fit`, `run_covariance` and `run_sir`).
    ///
    /// **The one predicate** every consumer of the flag reads — the outer gradient and the
    /// `auto` optimizer pick, the inner η-gradient route, the covariance R-matrix scope and
    /// the IOV FD reason. A union, like [`GradientMethod::effective`]: `Fd` from either side
    /// wins and `Auto` is neutral.
    pub(crate) fn forced_fd(model: &CompiledModel) -> bool {
        model.gradient_method == GradientMethod::Fd || LOCAL_FORCED_FD.get().unwrap_or(false)
    }

    /// The gradient method the outer loop will actually use for this
    /// `(model, options)` pair — **the** answer to "is this fit on finite
    /// differences?", for a caller that has both.
    ///
    /// `fit()`, `run_covariance` and `run_sir` resolve this per call (#1613): each arms
    /// its own `options.gradient_method` for the duration of the run, and every reader
    /// asks [`GradientMethod::forced_fd`], which also reads the model's flag. This function is the same rule for a
    /// caller that holds the pair but runs nothing — `check` mirrors it — and
    /// `run_model_with_data` still stamps it onto the model it hands back, which outlives
    /// the fit.
    ///
    /// It is deliberately the **union** of the three sources:
    ///
    /// - `validate_model_file` (`ferx check`) hands `check_model_options` the model
    ///   straight out of the parser, whose `gradient_method` is still `Auto` while
    ///   `[fit_options] gradient = fd` sits in the *options* — reading the model
    ///   alone there says `Auto` for a fit that will run on FD (#1381 review).
    /// - a Rust caller invoking `fit()` directly may have set
    ///   `model.gradient_method` by hand and never touched `options` — reading the
    ///   options alone would miss it, and the loop honours the model.
    ///
    /// Taking either source's `Fd` is right in all three cases and idempotent on an
    /// already-stamped model.
    pub(crate) fn effective(model: &CompiledModel, options: &FitOptions) -> GradientMethod {
        if model.gradient_method == GradientMethod::Fd
            || options.gradient_method == GradientMethod::Fd
        {
            GradientMethod::Fd
        } else {
            options.gradient_method
        }
    }
}

impl CompiledModel {
    /// Whether the model carries a `[covariate_nn]` block (always `false` without the
    /// `nn` feature).
    pub(crate) fn has_covariate_nn(&self) -> bool {
        #[cfg(feature = "nn")]
        return !self.covariate_nns.is_empty();
        #[cfg(not(feature = "nn"))]
        return false;
    }

    /// The θ index range of each `[covariate_nn]` block's weights,
    /// `weights_offset..weights_offset + n_weights` (empty without the `nn` feature).
    pub(crate) fn nn_weight_theta_ranges(&self) -> Vec<std::ops::Range<usize>> {
        #[cfg(feature = "nn")]
        return self
            .covariate_nns
            .iter()
            .map(|nn| {
                use crate::nn::CovariateMapper;
                nn.weights_offset..nn.weights_offset + nn.mapper.n_weights()
            })
            .collect();
        #[cfg(not(feature = "nn"))]
        return Vec::new();
    }

    /// Vector and data-bound θ level blocks declared by `[parameters]`.
    ///
    /// This metadata lives behind the existing opaque `indiv_param_partials`
    /// field so the feature remains compatible with external `CompiledModel`
    /// struct literals.
    pub fn theta_blocks(&self) -> &ThetaBlocks {
        &self.indiv_param_partials.theta_blocks
    }

    /// The data-derived bindings (level blocks, covariate statistics) this
    /// model was parsed with (#1621). Set only by the parse, so it always
    /// describes the θ layout and covariate centres the model was compiled
    /// with; empty for a model with neither, or one never bound.
    pub fn data_bindings(&self) -> &crate::parser::model_parser::DataBindings {
        &self.indiv_param_partials.data_bindings
    }

    /// Whether this model was laid out on a fit's data-derived bindings (#1730),
    /// by `bind_from_fit`, `layout_from_fit` or the deprecated
    /// `bind_theta_levels_from_fit`, rather than bound to data or never bound.
    pub(crate) fn bound_from_fit(&self) -> bool {
        self.indiv_param_partials.bound_from_fit
    }

    /// Returns true when this model uses ODE integration; false for analytical PK.
    pub fn is_ode_based(&self) -> bool {
        self.ode_spec.is_some()
    }

    /// Returns true when the `ode_*` solver knobs actually reach an integrator for
    /// this model — i.e. when [`CompiledModel::sync_ode_solver_opts`] has something to
    /// stamp them onto.
    ///
    /// Not the same predicate as [`Self::is_ode_based`]. A **closed-form**
    /// transit/IG model is analytic, yet carries an absorption ODE twin
    /// (`absorption_ode_equivalent`, #814) that its TV-covariate / `TIME` / IOV
    /// subjects integrate on — and `sync_ode_solver_opts` stamps the tolerances onto
    /// that twin too. So the keys are live there even though `ode_spec` is `None`,
    /// and warning "this model has no `[odes]` block" would be wrong.
    pub(crate) fn honors_ode_solver_opts(&self) -> bool {
        self.ode_spec.is_some() || self.absorption_ode_equivalent.is_some()
    }

    /// The spec this model integrates on: its own, or for a closed form its absorption twin's
    /// (a model has one or the other). `None` for a model that never integrates. The twin
    /// counts even when no current subject reaches it, since IG's flip-flop reroute is decided
    /// per `(θ, η)` and can reach it at a perturbed point only (#520 review).
    pub(crate) fn integrator_spec(&self) -> Option<&crate::ode::predictions::OdeSpec> {
        self.ode_spec.as_ref().or_else(|| {
            self.absorption_ode_equivalent.as_ref().and_then(|eq| eq.built().ode_spec.as_ref())
        })
    }

    /// Returns true for a **compartment-free** (`$PRED`-equivalent) model — one
    /// whose `[structural_model]` declares its prediction as an equation with no
    /// compartments underneath (issue #811).
    ///
    /// Such a model has no ODE spec *and* no closed form: its prediction is the
    /// readout alone. [`Self::pk_model`] holds a placeholder that must never be
    /// dispatched on, so every site that reads it — the closed-form predictors,
    /// the dose/absorption validators, the analytic sensitivity gates, the
    /// starting-estimate heuristics — branches on this predicate first.
    ///
    /// **Derived, not stored**, so the two cannot drift: an
    /// [`AnalyticReadout`] with an EMPTY `state_names` *is* the marker, and one
    /// can only be built by the parser (the type is `#[non_exhaustive]` and
    /// every compartment-bearing readout carries at least `central`).
    pub fn is_algebraic(&self) -> bool {
        self.ode_spec.is_none()
            && self.analytic_readout.as_ref().is_some_and(|ar| ar.state_names.is_empty())
    }

    /// False when the model declares no structural model at all (#3342): no
    /// `[structural_model]` block, as in an endpoint-only binary, count, CTMM, DTMM or
    /// TTE/RTTE model. Its [`pk_model`](Self::pk_model) is then a placeholder that must
    /// never be dispatched on or reported. True for analytical PK, ODE and
    /// compartment-free ([`is_algebraic`](Self::is_algebraic)) models, and for any
    /// TTE/RTTE model that declares a structural model, whether or not its hazard reads it.
    ///
    /// **Derived, not stored**: the parser accepts a missing `[structural_model]` only
    /// together with a missing `[error_model]`, which leaves an empty per-CMT
    /// [`error_spec`](Self::error_spec), and every model with a structural model has a
    /// non-empty one.
    pub fn has_structural_model(&self) -> bool {
        self.ode_spec.is_some()
            || self.is_algebraic()
            || !matches!(&self.error_spec, ErrorSpec::PerCmt(m) if m.is_empty())
    }

    /// The model that should actually serve `subject`'s predictions / sensitivities.
    ///
    /// For a closed-form absorption model (transit `one_cpt_transit` / `two_cpt_transit`, or
    /// inverse-Gaussian `one_cpt_ig` / `two_cpt_ig`) whose closed form cannot cope with this
    /// subject — a `TIME`-dependent structural parameter or time-varying covariates make the
    /// disposition switch mid-absorption, which the per-dose absorption convolution assumes
    /// constant, or IOV (`n_kappa > 0`, #719) needs cross-occasion dose carryover (#104) that
    /// the superposition cannot express, or a **steady-state** (`SS=1`) dose (#719) needs the
    /// periodic pulse train equilibrated through the absorption kernel — which the ODE twin
    /// does (`ode::predictions::equilibrate_ss_state`) but the closed form has no periodic-sum
    /// form for — return its exact ODE (`transit()` / `igd()`) equivalent
    /// (`absorption_ode_equivalent`, built at parse time); otherwise `self`. Constant-parameter,
    /// non-IOV, non-SS subjects keep the fast, exact closed form. The equivalent shares this
    /// model's θ/η layout, so callers pass the same parameter vector (#486, #790). A no-op
    /// (`self`) for every model without an ODE twin.
    pub fn effective_for<'a>(&'a self, subject: &Subject) -> &'a CompiledModel {
        if let Some(eq) = &self.absorption_ode_equivalent {
            if crate::parser::model_parser::compiled_model_uses_time_builtin(self)
                || subject.has_tv_covariates()
                || self.n_kappa > 0
                // Steady-state doses reroute to the ODE twin (#719): the closed-form
                // superposition has no periodic-sum SS form, but the twin equilibrates the
                // dose through the absorption kernel (a pulse-train trough + periodic forward
                // `R_in`). The SS + lagtime combination the twin can't yet serve is rejected
                // upfront by `check_absorption_closed_form_support`, so it never reaches here.
                || subject.has_periodic_ss_dose()
                // Infusion doses reroute to the ODE twin too (#719 gap 2): the closed form
                // absorbs an instantaneous bolus, but the twin delivers the dose as a zero-order
                // source feeding the kernel (`R_in_inf`). The SS-infusion / zero-order-window
                // combinations the twin can't yet serve are rejected upfront.
                || subject.doses.iter().any(|d| d.is_infusion())
            {
                return eq.built();
            }
        }
        self
    }

    /// The compartment-indexed dose-attribute map (`D{cmt}` for `RATE=-2`, …) for
    /// **this model's engine**: the `OdeSpec`'s map for ODE models, the analytical
    /// `dose_attr_map` field otherwise. Single source of truth for "which map
    /// applies", so a caller cannot accidentally read the empty analytical default
    /// on an ODE model (or vice versa) and silently resolve nothing (#383/#394).
    pub(crate) fn active_dose_attr_map(&self) -> &DoseAttrMap {
        match &self.ode_spec {
            Some(ode) => &ode.dose_attr_map,
            None => &self.dose_attr_map,
        }
    }

    /// Mutable [`Self::active_dose_attr_map`], for the parser to annotate the map
    /// after both engines' maps have been built — currently only
    /// [`DoseAttrMap::mark_prediction_path_read`] (#993), which is discovered when
    /// `[scaling]` is parsed, after the ODE spec already exists.
    pub(crate) fn active_dose_attr_map_mut(&mut self) -> &mut DoseAttrMap {
        match &mut self.ode_spec {
            Some(ode) => &mut ode.dose_attr_map,
            None => &mut self.dose_attr_map,
        }
    }

    /// Copy the configured ODE solver tolerances from `opts` onto this model's
    /// [`OdeSpec`](crate::ode::predictions::OdeSpec) (no-op for the `OdeSpec` of an analytical model). Call this once
    /// after the model file's `[fit_options]` and any call-time `settings` overrides
    /// have been merged into `opts`, so the integrator uses the requested accuracy.
    /// The parser calls it at parse time, so `.ferx` `[fit_options]` and any
    /// entry that integrates the parsed spec as-is (`predict`, `fit_from_files`)
    /// already use the configured accuracy.
    ///
    /// Also carries the same tolerances into the absorption ODE twin
    /// ([`AbsorptionOdeEquivalent`]) when the model has one, so a closed-form
    /// transit/IG model — analytic itself, but whose TV-cov / `TIME` / IOV subjects
    /// integrate on the twin — honors a call-time `ode_reltol`/`ode_abstol`/
    /// `ode_max_steps` on the rerouted path too (#814). This runs even though the
    /// primary's own `ode_spec` is `None`, so on such a model the call is no longer a
    /// full no-op.
    ///
    /// Note: `fit` takes `&CompiledModel` and so cannot call this — the
    /// integrator reads [`OdeSpec::solver_opts`](crate::ode::predictions::OdeSpec::solver_opts),
    /// never `FitOptions::ode_reltol` directly. As of #1212 it does not have to: `fit` arms a
    /// fit-scoped override (`FitOptions::ode_solver_override`) that every integration path
    /// merges over the baked value, and runs on a rayon pool whose workers carry the same
    /// value, so a caller-supplied `ode_reltol` / `ode_method` / … reaches the solver on every
    /// thread without an owned model — and cannot be seen by a concurrent fit that asked for
    /// something else. Only the fields moved away from the `FitOptions` defaults are carried,
    /// so this stamping still wins wherever the caller expressed no opinion.
    ///
    /// Calling this on an owned model before `fit` (as the R wrapper's `ferx_fit` does) remains
    /// correct and is still the way `predict` / `simulate`, which take no fit options at all,
    /// get the requested accuracy. Idempotent.
    ///
    /// It is also how the two are kept *consistent*. The fit-scoped override lasts exactly one
    /// `fit` call, so a caller who passes `ode_reltol = 1e-10` to `fit(&model, …)` and then
    /// calls `predict(&model, …)` gets a fit whose IPREDs were integrated at `1e-10` and
    /// predictions integrated at the model file's value, with nothing to say the two differ.
    /// Sync an owned model when both paths have to agree.
    ///
    /// That includes a fit that set no `ode_abstol`, which runs at a value scaled to its data
    /// (#2960). Its ODE settings are `FitResult::scoring_settings`: pass
    /// `scoring.ode_options(&parsed.fit_options)`
    /// ([`ScoringSettings::ode_options`](crate::estimation::population_check::ScoringSettings::ode_options))
    /// here before predicting or simulating from the fit (#3565).
    ///
    /// One asymmetry to know when reading the two together: this stamps all its fields
    /// unconditionally, so an `opts` field left at the `FitOptions` default overwrites a model
    /// file that pinned one — the opposite of the override's "a default reads as no opinion"
    /// rule. That is why the R wrapper builds `opts` from the parsed `[fit_options]` and merges
    /// `settings` onto it, rather than from `FitOptions::default()`.
    pub fn sync_ode_solver_opts(&mut self, opts: &FitOptions) {
        if let Some(ode) = self.ode_spec.as_mut() {
            ode.solver_opts.reltol = opts.ode_reltol;
            ode.solver_opts.abstol = opts.ode_abstol;
            ode.solver_opts.abstol_pinned = opts.sets_ode_abstol();
            ode.solver_opts.max_steps = opts.ode_max_steps;
            ode.solver_opts.method = opts.ode_method;
            ode.solver_opts.stiff_abort_after = opts.ode_stiff_abort_after;
            ode.solver_opts.auto_switch = opts.ode_auto_switch;
        }
        // Also carry the call-time tolerances into the absorption ODE twin (#814). A
        // closed-form transit/IG primary is analytic — the block above is a no-op — but its
        // TV-cov / `TIME` / IOV subjects integrate on the twin (`effective_for`), which must
        // honor the requested accuracy rather than the parse-default baked into its source.
        // Runs whether or not the primary carries an `ode_spec`.
        if let Some(eq) = self.absorption_ode_equivalent.as_mut() {
            eq.sync_solver_opts(opts);
        }
    }

    /// Returns true when the model has a `[diffusion]` block (SDE / EKF path).
    pub fn is_sde(&self) -> bool {
        self.diffusion_theta_start.is_some()
    }

    /// True for the **closed-form LTBS** path — the one that runs the analytic
    /// `g = ln(f)` *inner* EBE gradient whose ~1e-9 provider-vs-predictor gap makes the
    /// covariance step tolerance-sensitive (PR #665). ODE-LTBS shares `solve_ode_g` with
    /// the objective (no gap), so it does not need the tightened fit/covariance
    /// tolerances. Used by [`FitOptions::effective_inner_tol`] /
    /// [`FitOptions::effective_cov_inner_tol`].
    ///
    /// **IOV is included as of #486.** The `n_kappa == 0` carve-out that used to sit here was
    /// justified solely by LTBS × IOV routing its inner loop to FD — which
    /// `analytic_inner_common_bail` no longer does, since the closed-form event recorder
    /// (`record_analytic_events`) now applies the same `ln` over the stacked axes. A κ-carrying
    /// closed-form LTBS model therefore runs the *same* analytic ln-jet inner gradient, carries the
    /// *same* gap, and needs the same tolerances; leaving it out would have produced quietly
    /// inflated standard errors with unchanged point estimates. This predicate must move with
    /// `analytic_inner_common_bail`'s `log_transform` scope, not independently of it.
    pub fn uses_closed_form_ltbs_inner(&self) -> bool {
        self.log_transform && self.ode_spec.is_none()
    }

    /// Returns true when the model has a time-to-event (`[event_model]`)
    /// endpoint. The analytical single-snapshot AD kernel computes the
    /// PK-observation NLL, not the hazard/survival likelihood, so its
    /// eta-gradient through the hazard (especially the shape parameters) is
    /// wrong - `tte_weibull` / `tte_gompertz` diverged ~2-5 OFV from FD under
    /// AD, so TTE models take the FD inner gradient (via the live gates
    /// `analytic_inner_grad_supported` / `subject_has_survival_records`, not the
    /// vestigial `analytical_ad_unsupported`).
    #[cfg(feature = "survival")]
    pub fn has_tte(&self) -> bool {
        self.endpoints.values().any(|e| matches!(e, EndpointLikelihood::Tte { .. }))
    }

    /// CMTs routed to a `Tte` endpoint, sorted ascending. Keeps the
    /// "is this a TTE endpoint" predicate in one place (shared with
    /// [`has_tte`](Self::has_tte)); callers that need the cause list — e.g.
    /// building one censoring template row per cause in `run_model_simulate` —
    /// use this instead of inlining the `matches!` filter.
    #[cfg(feature = "survival")]
    pub fn tte_cmts(&self) -> Vec<usize> {
        let mut c: Vec<usize> = self
            .endpoints
            .iter()
            .filter_map(|(cmt, ep)| matches!(ep, EndpointLikelihood::Tte { .. }).then_some(*cmt))
            .collect();
        c.sort_unstable();
        c
    }

    /// True if any endpoint is a **repeated** TTE (RTTE) endpoint. Drives the
    /// Laplace-bias warning in `fit()`: RTTE ω² is severely underestimated under
    /// FOCE/FOCEI (Karlsson et al. 2009), so an RTTE fit whose final stage is
    /// Laplace-based warns and recommends `method = saem`/`imp`. It does **not**
    /// change the method — the default estimator stays `FoceI`.
    #[cfg(feature = "survival")]
    pub fn has_rtte(&self) -> bool {
        self.endpoints.values().any(|e| {
            matches!(e, EndpointLikelihood::Tte { recurrence: TteRecurrence::Repeated { .. }, .. })
        })
    }

    /// True if any endpoint is a [`Binary`](EndpointLikelihood::Binary) (logistic)
    /// endpoint — Phase 4 categorical, Track C (#760).
    #[cfg(feature = "survival")]
    pub fn has_binary(&self) -> bool {
        self.endpoints.values().any(|e| matches!(e, EndpointLikelihood::Binary { .. }))
    }

    /// CMTs routed to a `Binary` endpoint, sorted ascending. The datareader routes
    /// these rows to [`ObsRecord::DiscreteState`] via `ObsRouting.discrete`.
    #[cfg(feature = "survival")]
    pub fn binary_cmts(&self) -> Vec<usize> {
        let mut c: Vec<usize> = self
            .endpoints
            .iter()
            .filter_map(|(cmt, ep)| matches!(ep, EndpointLikelihood::Binary { .. }).then_some(*cmt))
            .collect();
        c.sort_unstable();
        c
    }

    /// True if any endpoint is a [`Count`](EndpointLikelihood::Count) (Poisson /
    /// negative-binomial) endpoint (#2877).
    #[cfg(feature = "survival")]
    pub fn has_count(&self) -> bool {
        self.endpoints.values().any(|e| matches!(e, EndpointLikelihood::Count { .. }))
    }

    /// CMTs routed to a `Count` endpoint, ascending (`endpoints` is a `BTreeMap`). The
    /// datareader routes these rows to [`ObsRecord::Count`] via `ObsRouting.count`.
    #[cfg(feature = "survival")]
    pub fn count_cmts(&self) -> Vec<usize> {
        self.endpoints
            .iter()
            .filter_map(|(cmt, ep)| matches!(ep, EndpointLikelihood::Count { .. }).then_some(*cmt))
            .collect()
    }

    /// True if any endpoint is a [`Ctmm`](EndpointLikelihood::Ctmm)
    /// (continuous-time Markov) endpoint — Phase 5, Track D (#759).
    #[cfg(feature = "markov")]
    pub fn has_ctmm(&self) -> bool {
        self.endpoints.values().any(|e| matches!(e, EndpointLikelihood::Ctmm { .. }))
    }

    /// True if any endpoint is a [`Dtmm`](EndpointLikelihood::Dtmm) (discrete-time Markov)
    /// endpoint — Phase 4b (#2473).
    #[cfg(feature = "markov")]
    pub fn has_dtmm(&self) -> bool {
        self.endpoints.values().any(|e| matches!(e, EndpointLikelihood::Dtmm { .. }))
    }

    /// CMTs routed to a `Dtmm` endpoint, sorted ascending. Like [`Self::ctmm_cmts`], these
    /// rows route to [`ObsRecord::DiscreteState`].
    #[cfg(feature = "markov")]
    pub fn dtmm_cmts(&self) -> Vec<usize> {
        let mut c: Vec<usize> = self
            .endpoints
            .iter()
            .filter_map(|(cmt, ep)| matches!(ep, EndpointLikelihood::Dtmm { .. }).then_some(*cmt))
            .collect();
        c.sort_unstable();
        c
    }

    /// CMTs routed to a `Ctmm` endpoint, sorted ascending. The datareader routes
    /// these rows to [`ObsRecord::DiscreteState`] via `ObsRouting.discrete`, the
    /// same discrete-state plumbing the `Binary` endpoint uses.
    #[cfg(feature = "markov")]
    pub fn ctmm_cmts(&self) -> Vec<usize> {
        let mut c: Vec<usize> = self
            .endpoints
            .iter()
            .filter_map(|(cmt, ep)| matches!(ep, EndpointLikelihood::Ctmm { .. }).then_some(*cmt))
            .collect();
        c.sort_unstable();
        c
    }

    /// True if the model carries any **discrete** (non-Gaussian, non-TTE) endpoint scored
    /// by `discrete_subject_nll` — the binary / Bernoulli family, the Poisson /
    /// negative-binomial count family (#2877) and the discrete-time Markov (DTMM, #2473)
    /// endpoint; ordinal extends this match. This is the family-agnostic gate for the discrete data term and its η-Hessian
    /// contribution, so a new discrete family is enabled here and in `discrete_subject_nll`
    /// without editing a likelihood dispatch site. (The CTMM is not in it: it has its own
    /// `ctmm_subject_nll` dispatch.)
    #[cfg(feature = "survival")]
    pub fn has_discrete(&self) -> bool {
        self.endpoints.values().any(|e| match e {
            EndpointLikelihood::Binary { .. } | EndpointLikelihood::Count { .. } => true,
            #[cfg(feature = "markov")]
            EndpointLikelihood::Dtmm { .. } => true,
            _ => false,
        })
    }

    /// True if the model carries **any non-Gaussian endpoint** (TTE/RTTE, the
    /// Phase-4 categorical/count families, or a Phase-5 CTMM). This is the
    /// predicate the estimation machinery gates on when choosing the **FD-Hessian
    /// Laplace** inner/outer path and disabling the analytic outer gradient —
    /// those choices are correct for every non-Gaussian data term, not TTE
    /// specifically. Equals [`has_tte`](Self::has_tte) exactly when no
    /// discrete/Markov endpoint is present, so existing TTE behaviour is
    /// unchanged.
    #[cfg(feature = "survival")]
    pub fn has_non_gaussian(&self) -> bool {
        #[cfg(feature = "markov")]
        let ctmm = self.has_ctmm();
        #[cfg(not(feature = "markov"))]
        let ctmm = false;
        self.has_tte() || self.has_discrete() || ctmm
    }

    /// Always false without the `survival` feature - TTE endpoints can't be
    /// parsed, so no model can carry one.
    #[cfg(not(feature = "survival"))]
    pub fn has_tte(&self) -> bool {
        false
    }

    /// Always false without the `survival` feature - no non-Gaussian endpoint
    /// (TTE or categorical) can be parsed.
    #[cfg(not(feature = "survival"))]
    pub fn has_non_gaussian(&self) -> bool {
        false
    }

    /// Always false without the `survival` feature - `[count_model]` can't be parsed.
    #[cfg(not(feature = "survival"))]
    pub fn has_count(&self) -> bool {
        false
    }

    /// Always false without the `survival` feature - `[binary_model]` can't be parsed.
    #[cfg(not(feature = "survival"))]
    pub fn has_binary(&self) -> bool {
        false
    }

    /// Always false without the `survival` feature - no discrete (categorical/count)
    /// endpoint can be parsed.
    #[cfg(not(feature = "survival"))]
    pub fn has_discrete(&self) -> bool {
        false
    }

    /// Value of every `[individual_parameters]` name at `(theta, eta, covariates,
    /// time)`, parallel to [`indiv_param_names`](Self::indiv_param_names) (#1356).
    ///
    /// **Use this, not `PkParams.values[pk_indices[i]]`, to read a name's value.**
    /// `pk_indices` is a map to the PK *slots* the engine consumes, and on an
    /// analytical model a name that is neither bound on the `[structural_model]`
    /// line nor referenced by a `[scaling] y` readout has no slot of its own: its
    /// entry is a placeholder `0`, so the slot read silently returns `CL`'s value.
    /// An intermediate such as `TVCL = THCL * 3` is the common case, and a modeled
    /// dose `D{n}`/`R{n}` — whose value *is* written, to a spare slot `pk_indices`
    /// does not record — is another. This method reads the evaluator's own var
    /// slot for each name, which every name has on either engine.
    ///
    /// `eta` is the extended vector the `pk_param_fn` consumes (BSV η followed by
    /// IOV κ). `time` feeds the `TIME` built-in (#610), so pass the event or
    /// observation time the values are wanted at; a model that does not read the
    /// built-in ignores it.
    ///
    /// The parser-synthesized internal parameters (`__ferx_ro_*`, `__ferx_pktime_*`;
    /// #486) are present here, positionally, because the result is parallel to
    /// `indiv_param_names`. Use [`indiv_param_value_map`](Self::indiv_param_value_map)
    /// for a user-facing name → value map, which drops them.
    ///
    /// `mixture_class` selects the `MIXNUM` subpopulation (1-based) an
    /// `[individual_parameters]` expression branches on — pass `Some(mixest + 1)` for
    /// a fitted subject, since [`SubjectResult::mixest`] is 0-based. **A mixture
    /// model needs it**: `MIXNUM` reads a thread-local that defaults to class 1, so
    /// `None` on a model such as `CL = if (MIXNUM == 1) TVCL1 else TVCL2` returns
    /// class-1 values for every subject, including a class-2 one. `None` is correct —
    /// and the only meaningful value — for a model with no `[mixture]` block.
    ///
    /// Falls back to the `pk_indices` slot read — with its placeholder caveat — for
    /// a hand-built `CompiledModel` whose `indiv_param_partials` carries no compiled
    /// program (test fixtures, `generate_data`). Every parsed model has one.
    ///
    /// # Panics
    ///
    /// If `mixture_class` is `Some(k)` with `k == 0` or `k` past the model's class
    /// count (1 when the model declares no `[mixture]` block). An out-of-range class
    /// matches no `MIXNUM` arm, so it would otherwise return whichever `else` branch
    /// happens to be last — a silently wrong number of exactly the kind this method
    /// exists to remove. Every in-tree caller derives the class from a fit, where it
    /// cannot be out of range.
    pub fn indiv_param_values(
        &self, theta: &[f64], eta: &[f64], covariates: &HashMap<String, f64>, time: f64,
        mixture_class: Option<usize>,
    ) -> Vec<f64> {
        let n_classes = self.mixture.as_ref().map_or(1, |m| m.n_classes);
        if let Some(k) = mixture_class {
            assert!(
                k >= 1 && k <= n_classes,
                "indiv_param_values: mixture class {k} is out of range for a model with \
                 {n_classes} class(es) (MIXNUM is 1-based; pass `Some(mixest + 1)`, or \
                 `None` for a model with no [mixture] block)"
            );
        }
        let _mix_guard = mixture_class.map(crate::parser::model_parser::MixtureClassGuard::enter);
        let Some(prog) = self.indiv_param_partials.indiv_param_program.as_ref() else {
            let pk = (self.pk_param_fn)(theta, eta, covariates, time);
            return self
                .pk_indices
                .iter()
                .map(|&i| pk.values.get(i).copied().unwrap_or(0.0))
                .collect();
        };
        #[cfg(feature = "nn")]
        let nn_outputs: Vec<Vec<f64>> = self
            .covariate_nns
            .iter()
            .map(|nn| {
                use crate::nn::CovariateMapper;
                let n_w = nn.mapper.n_weights();
                let weights = &theta[nn.weights_offset..nn.weights_offset + n_w];
                nn.mapper.forward_raw(weights, covariates).expect(
                    "NN forward_raw failed in indiv_param_values: this indicates a \
                     weight-offset/length wiring bug (missing covariates are \
                     substituted with 0.0, not errored on)",
                )
            })
            .collect();
        #[cfg(not(feature = "nn"))]
        let nn_outputs: Vec<Vec<f64>> = Vec::new();
        let mut vals = prog.eval_param_values(theta, eta, covariates, time, &nn_outputs);
        // The program's var-slot prefix and `indiv_param_names` are built from the
        // same list, so this is an identity in practice; resize rather than index
        // blind so a hand-edited fixture cannot make a caller's `zip` silently drop
        // the tail of the name list.
        debug_assert_eq!(
            vals.len(),
            self.indiv_param_names.len(),
            "indiv_param_values must be parallel to indiv_param_names"
        );
        vals.resize(self.indiv_param_names.len(), 0.0);
        vals
    }

    /// User-facing name → value map of the `[individual_parameters]` block at
    /// `(theta, eta, covariates, time)` — [`indiv_param_values`](Self::indiv_param_values)
    /// keyed by name, with the parser-synthesized internal parameters
    /// (`__ferx_ro_*` Form-C readout, `__ferx_pktime_*` direct-`TIME` mapping; #486)
    /// dropped so they never surface as an sdtab / EBE column.
    ///
    /// This is what sdtab `[output]` columns, `[derived]` expressions and the
    /// ferx-r `individual_estimates` table read (#1356).
    ///
    /// `mixture_class` carries the same contract — and the same panic — as
    /// [`indiv_param_values`](Self::indiv_param_values): pass `Some(mixest + 1)` on a
    /// mixture model, `None` otherwise.
    ///
    /// # Panics
    ///
    /// If `mixture_class` is out of range; see
    /// [`indiv_param_values`](Self::indiv_param_values).
    pub fn indiv_param_value_map(
        &self, theta: &[f64], eta: &[f64], covariates: &HashMap<String, f64>, time: f64,
        mixture_class: Option<usize>,
    ) -> HashMap<String, f64> {
        let values = self.indiv_param_values(theta, eta, covariates, time, mixture_class);
        self.indiv_param_names
            .iter()
            .zip(values)
            .filter(|(name, _)| {
                !crate::parser::model_parser::is_synthetic_readout_param(name.as_str())
            })
            .map(|(name, v)| (name.clone(), v))
            .collect()
    }

    /// `(pk_slot, name index)` for every individual parameter that owns a PK slot —
    /// **the slot lookup that cannot return a placeholder** (#1899). The name index
    /// is into [`indiv_param_names`](Self::indiv_param_names).
    ///
    /// `pk_indices` cannot serve as one. On an analytical model a name that no
    /// `pk(...)` role binds and no readout reads gets the placeholder `0`, which is
    /// `CL`'s slot (#1356), so a `pk_indices` scan read forwards answers `CL`'s value
    /// for that name and read backwards answers that name for `CL`. Both misreads
    /// were live: the closed-form log-normal sensitivity fallback keyed `∂p/∂η` rows
    /// by slot and let an intermediate's row overwrite `CL`'s, and
    /// `suggest_start::find_theta_for_slot` wrote NCA's clearance estimate onto an
    /// intermediate's θ.
    ///
    /// The rows come from the individual-parameter program's resolved
    /// `(pk_slot, var_slot)` pairs, which exist only for a name with a slot of its
    /// own: a role binding, a spare readout / `obs_scale` / `init` slot (#650,
    /// #1898), a modeled-dose `D{n}`/`R{n}` value slot, and on the ODE layout every
    /// declared name. Order is the program's (analytical: alphabetical by PK name),
    /// so it matches `IndivParamProgram::pk_slots_ref` row for row — which is what lets
    /// the sensitivity fallback hand its caller the same `(rows, slots)` shape the
    /// program path does.
    ///
    /// **Each slot appears at most once, but a name may appear more than once.** The
    /// one-variable-two-roles reject (#1359) is about two `pk(...)` *roles*, and the
    /// modeled-dose mapping is not a role: `pk one_cpt_iv(cl=D1, v=V)` alongside
    /// `D1 = …` parses, and its rows are `[(CL, D1), (V, V), (9, D1)]` — three rows
    /// for two declared names, measured. So a `find` by slot is unambiguous where a
    /// `position` over `pk_indices` was not, and that is the property the two
    /// consumers rely on; `rows.len()` is **not** bounded by `pk_indices.len()`. What
    /// bounds it for the sensitivity fallback is
    /// `sens::provider::closed_form_slot_count_supported`, which caps the program's
    /// own pair list — of which these rows are a subset — at `MAX_CLOSED_FORM_SLOTS`.
    ///
    /// Falls back to `pk_indices` — placeholder and all — for a hand-built
    /// `CompiledModel` carrying no program (test fixtures, `generate_data`), where
    /// every entry is a real slot by construction. Every parsed model has a program.
    pub(crate) fn pk_slot_rows(&self) -> Vec<(usize, usize)> {
        match self.indiv_param_partials.indiv_param_program.as_ref() {
            Some(prog) => {
                // A top-level name's var slot is its `indiv_param_names` index, and
                // the `tv` / `sel_flat` vectors a consumer pairs a row with are that
                // long, so a pair pointing past them must not be indexed.
                //
                // No in-tree model reaches it: every PK role, modeled-dose and
                // readout-spare mapping resolves to a top-level name (an `if`/`else`
                // assignment that one of those blocks reads is promoted to one,
                // #357/#1900/#1904). Measured — deleting the filter leaves the whole
                // `--lib` suite green — so this is a guard, not a behaviour. The
                // `debug_assert` is the point of it: a future mapping that broke the
                // invariant would otherwise lose a gradient row silently, which is
                // the #1899 failure mode again, so it fails the test suite loudly
                // and only release builds fall back to dropping the row.
                debug_assert!(
                    prog.pk_var_slots().iter().all(|&(_, i)| i < self.indiv_param_names.len()),
                    "pk_var_slots must point at top-level names: {:?} vs {} names",
                    prog.pk_var_slots(),
                    self.indiv_param_names.len()
                );
                prog.pk_var_slots()
                    .iter()
                    .copied()
                    .filter(|&(_, i)| i < self.indiv_param_names.len())
                    .collect()
            }
            None => {
                self.pk_indices.iter().copied().enumerate().map(|(i, slot)| (slot, i)).collect()
            }
        }
    }

    /// The [`indiv_param_names`](Self::indiv_param_names) index whose **own** PK slot
    /// is `pk_slot`, or `None` when no parameter owns that slot.
    ///
    /// The inverse direction of [`pk_slot_rows`](Self::pk_slot_rows), and the
    /// placeholder-free replacement for `pk_indices.iter().position(|&s| s == slot)`:
    /// that scan returns the first *declared* name whose entry equals the slot, so an
    /// unbound intermediate declared above `CL` answers for `PK_IDX_CL` (#1899).
    pub(crate) fn indiv_param_for_pk_slot(&self, pk_slot: usize) -> Option<usize> {
        self.pk_slot_rows().into_iter().find(|&(slot, _)| slot == pk_slot).map(|(_, i)| i)
    }

    /// Returns true when the model routes a compartment lag time to
    /// [`PK_IDX_LAGTIME`]. Used by the prediction dispatcher and inner optimizer
    /// to choose between cached-schedule / AD fast paths and the lagtime-
    /// aware slow paths.
    ///
    /// Checks the two routes by which a lag can be wired in:
    ///   1. `pk_indices` contains `PK_IDX_LAGTIME` whenever a *declared* parameter
    ///      is routed to the lag slot: on the analytical engine by a `lagtime=` /
    ///      `alag=` binding on the `[structural_model]` line, on the ODE (and
    ///      compartment-free) layout by `ode_param_slots` sending a bare
    ///      `LAGTIME`/`ALAG` name to its canonical slot. A bare `LAGTIME` declared
    ///      on the analytical engine *without* a `lagtime=` binding never reaches
    ///      the slot (the parser warns that it is computed but never used) and is
    ///      deliberately **not** a lag here — the earlier name scan that made it
    ///      one took such models off the lag-free fast paths for nothing (#1359).
    ///      One variable bound to two roles (`f=X, lagtime=X`), which would leave
    ///      `pk_indices` recording only one of them, is a parse error (#1359).
    ///   2. On the ODE engine, a compartment-indexed `ALAGn`/`LAGTIMEn` (#369)
    ///      is not a canonical PK name, so `ode_param_slots` gives it an ordinary
    ///      structural slot that `pk_indices` cannot identify; it is found by
    ///      scanning `indiv_param_names`. On the analytical engine `ALAG1` is the
    ///      bare slot (route 1) and an `ALAGn`, n ≥ 2, takes a spare slot recorded
    ///      in the dose-attribute map (#3620).
    ///
    ///   3. A numeric **literal** on the analytical line (`lagtime=0.5`) writes
    ///      the slot with no variable behind it, so `pk_indices` cannot record
    ///      it; the parser lists such slots in `indiv_param_partials`. Measured
    ///      before this arm existed (review of #1441): the (pre-#2093) closed-form
    ///      scope gate admitted the model, the forward sensitivity provider ran the
    ///      lag-free walk and its
    ///      values sat 120 % (oral, first sample) / 11 % (IV bolus) from the
    ///      production predictor that applied the lag — a wrong gradient on the
    ///      default estimator. A literal lag is a *fixed* break, but every
    ///      consumer of this predicate handles a lag whose derivative is zero,
    ///      so routing it through the lag-aware paths is correct and only
    ///      forgoes the fast path.
    ///
    /// A `lagtime=` binding to a name assigned only inside an `if` without
    /// `else` used to resolve in `build_pk_param_fn` while missing from
    /// `indiv_param_names`; the parser now refuses such a name ("assigned inside
    /// an `if`, but not on every path through it"), so no model reaches this
    /// predicate with it (pinned by
    /// `a_conditional_lag_separates_records_like_a_plain_one`).
    pub fn has_lagtime(&self) -> bool {
        self.routes_lag_slot() || self.has_indexed_dose_attr(DoseAttr::Lag, None)
    }

    /// Whether a random effect moves a dose time of `subject`: an absorption lag (a route's
    /// included), a zero-order window, or an infusion's end (a modeled duration or rate, or the
    /// bioavailability of a given rate). The prediction has a kink where such a time crosses an
    /// observation, so the subject's objective has one in `η`.
    pub fn random_effect_moves_a_dose_time(&self, subject: &Subject) -> bool {
        let reads = |slot: usize| {
            self.eta_params.iter().any(|&i| self.pk_indices.get(i).copied().unwrap_or(i) == slot)
        };
        let infused =
            subject.doses.iter().any(|d| d.rate > 0.0 || !matches!(d.rate_mode, RateMode::Fixed));
        // By name: on an analytical model `D{n}` has no slot of its own.
        let named = self.eta_params.iter().any(|&i| {
            match DoseAttr::from_indexed_name(&self.indiv_param_names[i]) {
                Some((DoseAttr::Lag, _)) => true,
                Some(_) => infused,
                None => false,
            }
        });
        named
            || (self.routes_lag_slot() && reads(PK_IDX_LAGTIME))
            || (infused && self.routes_slot(PK_IDX_F) && reads(PK_IDX_F))
            || self.ode_spec.as_ref().is_some_and(|o| {
                o.input_rate.iter().any(|f| {
                    let window = matches!(f.kind, crate::pk::absorption::InputRateKind::ZeroOrder);
                    f.lag_slot.is_some_and(reads)
                        || (window && f.arg_slots.iter().any(|&s| reads(s)))
                })
            })
    }

    /// Whether a random effect reaches an `[odes]` condition, directly or through a state: the
    /// prediction has a kink where the switch crosses an observation, or, without a state or
    /// clock in the condition, where the random effect flips it.
    pub fn random_effect_moves_an_ode_switch(&self) -> bool {
        let program = self.ode_spec.as_ref().and_then(|o| o.rhs_program.as_ref());
        program.is_some_and(|p| {
            p.condition_params()
                .iter()
                .any(|c| self.eta_params.iter().any(|&i| self.indiv_param_names[i] == *c))
        })
    }

    /// [`Self::has_lagtime`], or a per-route `lag=` that `SS=1` doses into a pure zero-order
    /// compartment carry as their own lag once lowered to infusions (#2786). Only the sites
    /// that read a *lowered* dose's lag ask this; everywhere else a route lag stays on the
    /// route and the model stays on the lag-free paths.
    pub(crate) fn has_dose_lag(&self) -> bool {
        self.has_lagtime()
            || self.ode_spec.as_ref().is_some_and(|o| o.dose_attr_map.has_lowered_route_lag())
    }

    /// Routes 1 and 3 of [`Self::has_lagtime`]: the bare lag slot is written,
    /// by a declared parameter (`pk_indices`) or by a literal on the `pk(...)`
    /// line (`const_pk_slots`).
    fn routes_lag_slot(&self) -> bool {
        self.routes_slot(PK_IDX_LAGTIME)
    }

    /// Whether PK slot `slot` is written, by a declared parameter (`pk_indices`) or by a
    /// literal on the `pk(...)` line (`const_pk_slots`).
    pub(crate) fn routes_slot(&self, slot: usize) -> bool {
        self.pk_indices.contains(&slot)
            || self.indiv_param_partials.const_pk_slots().contains(&slot)
    }

    /// Route 2 of [`Self::has_lagtime`] / [`Self::has_bioavailability`]: a
    /// compartment-indexed `ALAGn`/`LAGTIMEn`/`Fn` (#369). An ODE model gives them
    /// ordinary structural slots, so they are recognised by name; an analytical model
    /// routes `F{n}`/`ALAG{n}` (n ≥ 2) to spare slots recorded in its map (#3620). With
    /// `cmt = Some(c)` only the entry indexed for 1-based `c` counts
    /// ([`Self::has_lagtime_on_cmt`]).
    fn has_indexed_dose_attr(&self, attr: DoseAttr, cmt: Option<usize>) -> bool {
        // An entry the parser registered without the name (a per-route `lag=` on a lone
        // zero-order compartment is its `ALAG{c}`, #2786; an analytical `F{n}`).
        let map = self.active_dose_attr_map();
        let in_map = match cmt {
            None => map.has_indexed_attr(attr),
            Some(c) => map.indexed_slot(attr, c).is_some(),
        };
        in_map
            || (self.ode_spec.is_some()
                && self.indiv_param_names.iter().any(|n| {
                    matches!(
                        DoseAttr::from_indexed_name(n),
                        Some((a, indexed_cmt)) if a == attr && cmt.is_none_or(|c| c == indexed_cmt)
                    )
                }))
    }

    /// True when any built-in absorption input-rate forcing carries a per-route
    /// lag (`fn(..., lag=L)`, #857) — the forcing switches on at its own
    /// `t_dose + lag_cmt + lag_route`, distinct from the compartment lag
    /// ([`Self::has_lagtime`]). Used to route a route-lag subject onto the
    /// event-driven analytic walk (`integrate_tvcov_g`), where each route's onset
    /// discontinuity is injected as its own rate-on saltation (#859) — mirroring
    /// how `has_lagtime` routes an estimated compartment lag there. A model with
    /// no `ode_spec` (analytical PK) has no input-rate forcings, so this is false.
    pub(crate) fn has_route_absorption_lag(&self) -> bool {
        self.ode_spec.as_ref().is_some_and(|o| o.has_route_lag())
    }

    /// Compartment-scoped variant of [`Self::has_lagtime`]: true only when a
    /// lag actually resolves for a dose into 1-based `cmt` — a bare
    /// `LAGTIME`/`ALAG` for compartment 1 (the bare lag is `ALAG1`, never another
    /// compartment's, `takes_bare_dose_attrs`, #3620) or an `ALAG{cmt}`/`LAGTIME{cmt}`
    /// indexed specifically for this compartment. Unlike `has_lagtime`, a lag declared
    /// on a *different* compartment does not count — used to scope the SS+lag
    /// rejection (#719 gap 1) to the actual SS-dosed compartment.
    pub fn has_lagtime_on_cmt(&self, cmt: usize) -> bool {
        (takes_bare_dose_attrs(cmt) && self.routes_lag_slot())
            || self.has_indexed_dose_attr(DoseAttr::Lag, Some(cmt))
    }

    /// True when the model wires in a bioavailability `F`/`Fn` parameter (on
    /// either engine). Mirrors [`Self::has_lagtime`]: [`PK_IDX_F`] is in
    /// `pk_indices` when `f=` binds it on the analytical `[structural_model]`
    /// line, or when an ODE / compartment-free model declares a bare `F`
    /// (`ode_param_slots` routes the canonical name to that slot); a
    /// compartment-indexed `Fn` is found by name (ODE) or in the analytical
    /// dose-attribute map (#3620). An analytical `F` declared without an `f=` binding is never applied
    /// and is not a bioavailability here (#1359). A literal `f=0.8` is not one
    /// either, deliberately: unlike the lag (route 3 of [`Self::has_lagtime`]) a
    /// constant `F` is read off the slot by both the production predictor and the
    /// (then forward) sensitivity path (measured equal to 1e-9 in the #1441 review), and this
    /// predicate's one consumer asks whether `F` can *change* across the inner
    /// search, which a literal cannot. Used with
    /// [`Subject::has_rate_defined_infusion`] to skip the event-driven
    /// [`crate::pk::event_driven::EventSchedule`] cache when `F` could reshape an
    /// infusion window across the inner search (#419).
    pub fn has_bioavailability(&self) -> bool {
        self.pk_indices.contains(&PK_IDX_F) || self.has_indexed_dose_attr(DoseAttr::F, None)
    }

    /// The residual covariance structure of the parameter set `params` — its live
    /// `block_sigma` correlations (#847) and, under a `correlation` line, the `ρ`
    /// its θ carries (#1081). What every dense-`R` builder is handed when it
    /// scores those parameters.
    pub(crate) fn residual_cov_at<'a>(
        &'a self, params: &'a ModelParameters,
    ) -> crate::stats::residual_error::ResidualCov<'a> {
        self.residual_cov_with(&params.residual_correlations, &params.theta)
    }

    /// The residual covariance structure at θ `theta` with the **declared**
    /// `block_sigma` correlations — for the estimators that hold those at the
    /// declaration (SAEM, HMC, VI, AGQ, IMP; #847). A `correlation` line's `ρ` is
    /// a θ, so it is read from `theta` like any other θ: there is no declared `ρ`
    /// to fall back on, and no form of this function that omits `theta` (#1081).
    pub(crate) fn residual_cov_theta<'a>(
        &'a self, theta: &[f64],
    ) -> crate::stats::residual_error::ResidualCov<'a> {
        self.residual_cov_with(&self.residual_correlations, theta)
    }

    pub(crate) fn residual_cov_with<'a>(
        &'a self, pairs: &'a [ResidualCorrelation], theta: &[f64],
    ) -> crate::stats::residual_error::ResidualCov<'a> {
        let serial = self.residual_serial.as_ref().map(|s| {
            crate::stats::residual_error::SerialCov {
                kind: s.kind,
                // An out-of-range index cannot come from the parser; NaN makes
                // the `R` it builds fail its factorisation loudly rather than
                // score independent residuals.
                rho: theta.get(s.rho_theta).copied().unwrap_or(f64::NAN),
            }
        });
        crate::stats::residual_error::ResidualCov { pairs, serial }
    }

    /// Can this model's residual covariance `R` couple two observation rows? The
    /// one "take the dense-`R` path" question (#1081); see `ResidualCov::is_dense`.
    /// Structural: true for a `block_sigma` off-diagonal or a `correlation` line,
    /// whatever value either holds.
    pub(crate) fn residual_is_dense(&self) -> bool {
        self.residual_cov_theta(&[]).is_dense()
    }

    /// Residual variance for one observation, dispatching on its compartment.
    /// Thin convenience wrapper over [`ErrorSpec::variance_at`] for call sites
    /// that already hold the `&CompiledModel`.
    pub fn residual_variance_at(&self, cmt: usize, f_pred: f64, sigma: &[f64]) -> f64 {
        self.error_spec.variance_at_with_correlations(
            cmt,
            f_pred,
            sigma,
            &self.residual_correlations,
        )
    }

    /// Residual variance for one observation with a per-observation custom
    /// magnitude (#484). `mult` is the per-sigma multiplier vector for this
    /// observation (from [`RuvMagnitude::eval_obs`]); a `None` falls back to the
    /// plain [`residual_variance_at`](Self::residual_variance_at).
    pub fn residual_variance_at_scaled(
        &self, cmt: usize, f_pred: f64, sigma: &[f64], mult: Option<&[f64]>,
    ) -> f64 {
        match mult {
            Some(m) => self.error_spec.variance_at_scaled(
                cmt,
                f_pred,
                sigma,
                &self.residual_correlations,
                m,
            ),
            None => self.residual_variance_at(cmt, f_pred, sigma),
        }
    }

    /// Per-observation residual-magnitude multipliers for `subject` at `theta`
    /// (#484), as an `[obs][sigma-slot]` matrix, or `None` when no custom
    /// magnitude is active. Evaluated once per outer iteration (it depends on
    /// θ, observation covariates, and TIME — never on η), so the FOCE/FOCEI
    /// data term, Laplace curvature term, and inner EBE objective can all share
    /// one matrix and stay mutually consistent. The TIME fed to each row is the
    /// raw data-file time ([`Subject::readout_time`], matching what NONMEM's
    /// `$ERROR` sees), falling back to `obs_times` for in-memory subjects.
    pub fn ruv_obs_mult(&self, subject: &Subject, theta: &[f64]) -> Option<Vec<Vec<f64>>> {
        let rm = self.ruv_magnitude.as_ref()?;
        if !rm.is_active() {
            return None;
        }
        let n = subject.observations.len();
        let mut out = Vec::with_capacity(n);
        for j in 0..n {
            out.push(rm.eval_subject_obs(&self.error_spec, subject, j, theta));
        }
        Some(out)
    }

    /// True when a residual error model is defined for `cmt` *and* its sigmas
    /// resolve in `sigma`, so a DV (assay-noised) observation can be drawn there.
    /// False for a [`ErrorSpec::PerCmt`] spec that omits `cmt` (or whose endpoint
    /// `sigma_idx` falls outside `sigma`), or a `Single` model whose `sigma` is
    /// shorter than its error model needs (`< n_sigma` — e.g. a `Combined` model
    /// carrying one σ, down to no `[error_model]` at all). `simulate_adaptive`
    /// consults this before drawing a DV monitor so an un-modeled compartment is a
    /// typed error rather than a fabricated σ (#391 S1.5 edge a) — and so
    /// [`residual_variance_at`](Self::residual_variance_at), which indexes
    /// `sigma[0..n_sigma]` for a `Single` model (and the endpoint's `sigma_idx` for
    /// a `PerCmt` one), is never reached with a `sigma` too short to cover it
    /// (which would otherwise **panic** for `Single` or return **NaN** for
    /// `PerCmt`). The two branches are symmetric: each requires `sigma` to cover
    /// every index the variance computation will read.
    pub fn has_residual_error_for_cmt(&self, cmt: usize, sigma: &[f64]) -> bool {
        match &self.error_spec {
            ErrorSpec::Single(em) => sigma.len() >= em.n_sigma(),
            ErrorSpec::PerCmt(map) => map.get(&cmt).is_some_and(|ep| {
                // The endpoint must carry enough sigma indices for its model *and*
                // every one must resolve in `sigma`; `variance_at` reads
                // `sigma_idx[0..n_sigma]`, so either shortfall yields a NaN variance.
                ep.sigma_idx.len() >= ep.error_model.n_sigma()
                    && ep.sigma_idx.iter().all(|&i| i < sigma.len())
            }),
            // `Selected` dispatches on a covariate-resolved branch key, not `cmt`,
            // so "residual error for this CMT" isn't meaningful per-CMT. Every
            // observation resolves to some endpoint (the parser requires a final
            // `else`), so residual error is defined iff *every* endpoint is
            // well-formed against `sigma`. (Selected is not combined with the
            // adaptive-dosing monitor path that consults this guard.)
            ErrorSpec::Selected { endpoints, .. } => {
                !endpoints.is_empty()
                    && endpoints.values().all(|ep| {
                        ep.sigma_idx.len() >= ep.error_model.n_sigma()
                            && ep.sigma_idx.iter().all(|&i| i < sigma.len())
                    })
            }
        }
    }

    /// Whether a custom residual-error magnitude (#484) is active. The per-observation magnitude
    /// expression makes the residual variance depend on θ directly (not only through the prediction
    /// `f`). The analytic gradient now carries this via a direct-θ channel (recorded on the adjoint
    /// tape via `RuvMagDerivProgram::eval_g`; the inner loop via `residual_inner_obs`), so **both**
    /// loops are analytic on FOCE and FOCEI (#644/#659) — including combined with `iiv_on_ruv` on
    /// the closed-form (#673/#677) and ODE (#486) paths, since the outer assembly is
    /// provider-agnostic. Per-subject FD fallbacks remain only for magnitude combined with an
    /// M3-censored row or more θ than the magnitude program's `Dual2`
    /// dispatch serves (see #486's remaining-FD register). The FD forward NLL is itself
    /// magnitude-aware, so those fallbacks stay exact.
    #[inline]
    pub fn has_custom_ruv_magnitude(&self) -> bool {
        self.ruv_magnitude.as_ref().is_some_and(|m| m.is_active())
    }

    /// Exact number of free coordinates the outer optimizer searches over.
    /// This uses the same packed FIX and structural-zero masks as estimation,
    /// including diagonal/separate BSV and IOV blocks and mixture overrides.
    pub fn free_packed_dim(&self) -> usize {
        crate::estimation::parameterization::packed_fixed_mask(&self.default_params)
            .iter()
            .filter(|held| !**held)
            .count()
    }

    /// Whether any kappa carries a `weight = <expr>` modifier (#1031).
    #[inline]
    pub fn has_weighted_kappa(&self) -> bool {
        self.kappa_weights.iter().any(|w| w.is_some())
    }

    /// Whether any random effect follows a non-Gaussian `density` (#1716): a BSV ETA or
    /// an IOV κ.
    pub(crate) fn has_densities(&self) -> bool {
        !self.eta_densities.is_empty() || !self.kappa_densities.is_empty()
    }

    /// Whether the model declares more than one variability level below `ID` (#1082).
    #[inline]
    pub(crate) fn has_nested_levels(&self) -> bool {
        self.indiv_param_partials.nested_levels.is_some()
    }

    /// The nested variability levels of a model that declares more than one `level`
    /// (#1082); `None` for every other model, including one with a single level.
    #[inline]
    pub(crate) fn nested_levels(&self) -> Option<&NestedLevels> {
        self.indiv_param_partials.nested_levels.as_ref()
    }

    /// Whether individual parameter `name` depends on a draw — an η or κ, or `MIXNUM`,
    /// through any intermediate or `if` condition (#944). `true` for every name on a
    /// hand-built model that never went through the parser (no record of its
    /// dependencies), so a caller never treats a drawn value as known.
    pub(crate) fn indiv_param_is_random(&self, name: &str) -> bool {
        self.indiv_param_partials
            .random_indiv_params
            .as_ref()
            .is_none_or(|r| r.binary_search_by(|n| n.as_str().cmp(name)).is_ok())
    }

    /// The names a `[derived]` expression looks up at evaluation time, other than
    /// its built-ins (`IPRED`, `DV`, `TIME`, …) and earlier `[derived]` columns (#2599).
    /// A covariate overrides an individual parameter or a compartment of the same
    /// name there, so each is a read of the dataset column it names whenever one
    /// exists. Not in [`CompiledModel::referenced_covariates`], since a
    /// `[derived]`-only name is not a required column.
    pub(crate) fn derived_reads(&self) -> &[String] {
        &self.indiv_param_partials.derived_reads
    }

    /// The covariates the model reads that cannot reach a Gaussian prediction or error
    /// model: read only by endpoint blocks or by `[individual_parameters]` statements no
    /// live Gaussian read reaches (#3621 review rounds 3 to 6).
    pub(crate) fn non_gaussian_covariates(&self) -> &[String] {
        &self.indiv_param_partials.non_gaussian_covariates
    }

    /// The `ode_template` the model was written with (`one_cpt_oral`), `None` for a model
    /// written as `pk`, `[odes]` or an algebraic prediction (#3621).
    pub(crate) fn ode_template_name(&self) -> Option<&str> {
        self.indiv_param_partials.ode_template_name.as_deref()
    }

    /// `(derived column, name)` for each `[derived]` read only the data can resolve
    /// (#3445): the names `check_derived_names` looks up in the population.
    pub(crate) fn derived_data_names(&self) -> &[(String, String)] {
        &self.indiv_param_partials.derived_data_names
    }

    /// Whether some residual magnitude reads the prediction `IPRED` (#3121).
    #[inline]
    pub(crate) fn ruv_reads_prediction(&self) -> bool {
        self.ruv_magnitude.as_ref().is_some_and(|m| m.reads_prediction())
    }

    /// Whether the residual variance depends on the prediction `f`: through the error
    /// model's loadings ([`ErrorSpec::has_f_dependent_variance`]) or through a magnitude
    /// that reads `IPRED` (#3121). Gates the FOCE population-variance (`R⁰` at `f(η = 0)`)
    /// treatment, so an additive model whose magnitude reads `IPRED` takes it too.
    #[inline]
    pub(crate) fn has_f_dependent_variance(&self) -> bool {
        self.error_spec.has_f_dependent_variance() || self.ruv_reads_prediction()
    }

    /// Whether an *active* custom residual magnitude depends on `θ`
    /// (see [`RuvMagnitude::theta_dependent`]).
    ///
    /// `false` for the θ-free case — every `weight = <covariate expr>` model
    /// (#1029) and the TIME/covariate-only #484 forms — where an analytic θ
    /// gradient that chains through the prediction alone is still exact.
    #[inline]
    pub fn has_theta_dependent_ruv_magnitude(&self) -> bool {
        self.ruv_magnitude.as_ref().is_some_and(|m| m.is_active() && m.theta_dependent)
    }

    /// Whether the `[error_model]` is a `power(...)` form (#1182): a
    /// proportional-type slot raised to an exponent
    /// ([`RuvMagnitude::per_sigma_exponent`]). Every estimator reads the
    /// exponent through the `_scaled` variance dispatch in
    /// `stats/residual_error.rs`; an exponent that names a θ is a θ-dependent
    /// magnitude ([`Self::has_theta_dependent_ruv_magnitude`]) like any other.
    pub fn has_ruv_exponent(&self) -> bool {
        self.ruv_magnitude.as_ref().is_some_and(|m| m.has_exponent())
    }

    /// Multiplicative factor applied to the residual *variance* for a subject
    /// whose random-effect vector is `eta`, from the IIV-on-RUV term
    /// (`Y = IPRED + EPS*EXP(ETA)`). Returns `exp(2*eta[k])` when
    /// `residual_error_eta == Some(k)` and `k` is in range, else `1.0`.
    ///
    /// Because every residual-error model writes the variance as
    /// `(scale·σ)²` terms summed, multiplying the whole variance by
    /// `exp(2*eta_k)` is exactly equivalent to scaling the residual SD by
    /// `exp(eta_k)` — i.e. `EPS·EXP(ETA)` — for additive, proportional, and
    /// combined alike.
    #[inline]
    pub fn residual_var_scale(&self, eta: &[f64]) -> f64 {
        match self.residual_error_eta {
            Some(k) => match eta.get(k) {
                Some(&e) => (2.0 * e).exp(),
                None => 1.0,
            },
            None => 1.0,
        }
    }

    /// Residual *variance* for resampling observation row `j` of `subject`
    /// during simulation or NPDE, including the FREM and IIV-on-RUV splits that
    /// a bare [`residual_variance_at`](Self::residual_variance_at) call misses:
    ///
    /// * FREM covariate pseudo-observations (`FREMTYPE > 0`) follow the additive
    ///   model `Y = θ+η+ε` with the covariate sigma (EPSCOV), independent of the
    ///   PK error model, and are **not** scaled by the PK residual-error IIV —
    ///   mirroring the likelihood (`stats/likelihood.rs`) and the IWRES path
    ///   (`api.rs`). Their `f_pred` is the `θ+η` override, so feeding it into the
    ///   PK error model would scale the noise by the covariate magnitude (e.g.
    ///   proportional error), which is wrong.
    /// * All other rows use the PK error model scaled by `ruv_scale` (pass
    ///   [`residual_var_scale`](Self::residual_var_scale)).
    ///
    /// `mult` is the per-sigma custom-magnitude multiplier row (#484) for this
    /// observation, from [`ruv_obs_mult`](Self::ruv_obs_mult); `None` (or a row
    /// of ones) reproduces the legacy unscaled variance. FREM covariate rows are
    /// never magnitude-scaled — the multiplier acts on the PK residual only,
    /// mirroring the likelihood and IWRES paths.
    ///
    /// `correlations` are the `block_sigma` correlations of the parameter set
    /// being simulated — normally `ModelParameters::residual_correlations`, or
    /// the model's declaration when that set carries none. They are an explicit
    /// argument, not read from `self`, because `self.residual_correlations` is
    /// the *declared* ρ: drawing a fitted model's residuals at it while using
    /// the fitted σ was the NPDE defect of #1733. Only the within-observation
    /// cross term enters here; covariance *between* rows needs the dense `R`
    /// draw `simulate()` uses for paired rows.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn sim_residual_variance(
        &self, subject: &Subject, j: usize, f_pred: f64, sigma: &[f64],
        correlations: &[ResidualCorrelation], ruv_scale: f64, mult: Option<&[f64]>,
    ) -> f64 {
        if let Some(ref fc) = self.frem_config {
            if subject.fremtype.get(j).copied().unwrap_or(0) > 0 {
                let s = sigma[fc.covariate_sigma_index];
                return (s * s).max(1e-12);
            }
        }
        self.residual_variance_for_key(
            self.error_spec.obs_key(subject, j),
            f_pred,
            sigma,
            correlations,
            ruv_scale,
            mult,
        )
    }

    /// The PK residual variance of one row on endpoint `key` (as
    /// [`ErrorSpec::obs_key`] keys it): the tail of
    /// [`sim_residual_variance`](Self::sim_residual_variance) after its FREM branch,
    /// shared with the adaptive controller's assay (#2741), which has a key and no
    /// row. `mult = None` is the legacy unscaled form, bit for bit: the `_scaled`
    /// form at a row of ones is *not* (it associates the product differently), so a
    /// model without a magnitude must pass `None`.
    pub(crate) fn residual_variance_for_key(
        &self, key: usize, f_pred: f64, sigma: &[f64], correlations: &[ResidualCorrelation],
        ruv_scale: f64, mult: Option<&[f64]>,
    ) -> f64 {
        let v = match mult {
            Some(m) => self.error_spec.variance_at_scaled(key, f_pred, sigma, correlations, m),
            None => self.error_spec.variance_at_with_correlations(key, f_pred, sigma, correlations),
        };
        v * ruv_scale
    }

    /// The compartment names a `[derived]` expression reads: the ODE state names,
    /// else [`analytical_compartment_names`](Self::analytical_compartment_names).
    pub(crate) fn derived_state_names(&self) -> &[String] {
        self.ode_spec
            .as_ref()
            .map(|s| s.state_names.as_slice())
            .unwrap_or_else(|| self.analytical_compartment_names())
    }

    /// Canonical compartment names for analytical models, used in `[derived]` expressions.
    /// For ODE models use `ode_spec.state_names` instead.
    /// Returns a `'static` slice so it can be used in `DerivedContext` without lifetime issues.
    pub fn analytical_compartment_names(&self) -> &'static [String] {
        debug_assert!(
            self.ode_spec.is_none(),
            "analytical_compartment_names called on an ODE model — use ode_spec.state_names instead"
        );
        // A compartment-free model (#811) has no compartments to name. Its
        // `pk_model` is a placeholder, so the match below would advertise
        // `["central"]` — and `[derived]` would then resolve a bare `central` to a
        // compartment reference that reads NaN forever, instead of reporting it as
        // the undefined name it is.
        if self.is_algebraic() {
            return &[];
        }
        use std::sync::OnceLock;
        // Exhaustive `match` on `pk_model` so adding an 11th `PkModel` variant is a
        // COMPILE error here (a missing arm), not a runtime index-out-of-bounds on a
        // fixed-size array. Each arm lazily materialises its own owned `Vec<String>`
        // from the compartment-name literals in `pk::topology` — the single source of
        // truth — that the public `&'static [String]` API returns.
        macro_rules! cached_names {
            ($lock:ident) => {{
                static $lock: OnceLock<Vec<String>> = OnceLock::new();
                $lock
                    .get_or_init(|| {
                        self.pk_model
                            .topology()
                            .compartment_names
                            .iter()
                            .map(|s| s.to_string())
                            .collect()
                    })
                    .as_slice()
            }};
        }
        match self.pk_model {
            PkModel::OneCptIv => cached_names!(ONE_CPT_IV),
            PkModel::OneCptOral => cached_names!(ONE_CPT_ORAL),
            PkModel::OneCptTransit => cached_names!(ONE_CPT_TRANSIT),
            PkModel::OneCptIg => cached_names!(ONE_CPT_IG),
            PkModel::TwoCptIv => cached_names!(TWO_CPT_IV),
            PkModel::TwoCptOral => cached_names!(TWO_CPT_ORAL),
            PkModel::TwoCptTransit => cached_names!(TWO_CPT_TRANSIT),
            PkModel::TwoCptIg => cached_names!(TWO_CPT_IG),
            PkModel::ThreeCptIv => cached_names!(THREE_CPT_IV),
            PkModel::ThreeCptOral => cached_names!(THREE_CPT_ORAL),
        }
    }
}

impl std::fmt::Debug for CompiledModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledModel")
            .field("name", &self.name)
            .field("pk_model", &self.pk_model)
            .field("error_model", &self.error_model)
            .field("error_spec", &self.error_spec)
            .field("n_theta", &self.n_theta)
            .field("n_eta", &self.n_eta)
            .field("n_kappa", &self.n_kappa)
            .finish()
    }
}

/// One discrete-endpoint (binary) observation's post-fit diagnostics — the
/// non-Gaussian analogue of a row of [`SubjectResult`]'s parallel `ipred`/`iwres`
/// vectors (`plans/tte-survival-markov.md` §8.8.5).
///
/// Kept as its own row type rather than appended to those vectors because a discrete
/// record is not on the Gaussian observation grid: it has no residual variance, no
/// CWRES, and its `ipred` is a probability rather than a concentration. Every column
/// the Gaussian rows carry but a discrete row cannot define is emitted as an empty
/// sdtab cell.
///
/// Not behind `survival`, unlike the code that computes it: a `.fitrx` bundle read by a
/// build without that feature keeps these rows, and writes them back when it is re-saved.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq)]
pub struct DiscreteObsDiagnostic {
    /// CMT of the endpoint that produced this record.
    pub cmt: usize,
    /// Raw data TIME (joins back to the input CSV).
    pub time: f64,
    /// The record's engine time: the internal (occasion-shifted) clock, after the
    /// reader's record-order move at a co-timed dose (#2568). The sdtab `TAD` and
    /// `TAFD` of the row are read at it (#3586). `NaN` when unknown (a `.fitrx` bundle
    /// written before #3586), and then both cells are blank.
    #[serde(default = "nan_f64")]
    pub model_time: f64,
    /// Observed outcome (the 0/1 DV for a binary endpoint).
    pub dv: f64,
    /// Population prediction `P(Y = 1)` at η = 0.
    pub pred: f64,
    /// Individual prediction `P(Y = 1)` at the subject's EBE η.
    pub ipred: f64,
    /// Standardized (Pearson) residual `(y − p)/√(p(1−p))` at the EBE. NaN at a
    /// degenerate `p ∈ {0,1}`, where it is undefined.
    pub iwres: f64,
    /// 1-based data-file row of the record (#3591), the sdtab `ROW`; `None` for an
    /// in-memory subject or a bundle written without the column.
    #[serde(default)]
    pub row: Option<usize>,
}

/// One time-to-event record's post-fit residuals at the subject's EBE (#901), in the
/// counting-process convention of R's `survival::residuals(…, collapse = FALSE)`.
///
/// `ΔH` is the cumulative-hazard increment the likelihood scored for the record, over
/// its own risk interval: `H(T) − H(entry)` for a single event, `H(tₖ) − H(tₖ₋₁)` on a
/// clock-forward recurrent stream, `H(Δₖ)` on a clock-reset gap. Every residual cell is
/// NaN (an empty sdtab cell) for an interval-censored record, which has no single
/// `ΔH`, and for a subject whose survival likelihood is the `1e20` sentinel at its EBE.
///
/// `ΔH` is the scored value, not a cleaned one. An ODE-accumulated hazard that is flat
/// over the record can score it a solver round-off below 0 (the likelihood tolerates
/// `abstol + reltol·|H|`), and then `coxsnell` is that tiny negative, `martingale` is
/// `δ − ΔH` exactly, and `pit` is a hair above 1. Only `deviance` clamps `ΔH` at 0, which
/// can leave it at `−0` against a tiny positive `martingale`.
#[cfg(feature = "survival")]
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq)]
pub struct TteObsDiagnostic {
    /// CMT of the TTE endpoint that produced this record.
    pub cmt: usize,
    /// Data TIME as written (joins back to the input CSV).
    pub time: f64,
    /// The record's engine time, as [`DiscreteObsDiagnostic::model_time`]: the sdtab
    /// `TAD` and `TAFD` of the row are read at it (#3586). For an interval-censored record
    /// it is the right bound, the time `time` writes. `NaN` when unknown (a `.fitrx`
    /// bundle written before #3586).
    #[serde(default = "nan_f64")]
    pub model_time: f64,
    /// Event indicator `δ`: 1 for an event, 0 for a right censor, NaN for an
    /// interval-censored record.
    pub dv: f64,
    /// Cox–Snell residual `ΔH`: Exp(1), with censoring, under the model.
    pub coxsnell: f64,
    /// Martingale residual `δ − ΔH`: mean 0 under the model.
    pub martingale: f64,
    /// Deviance residual `sign(M)·√(2·[ΔH − δ − δ·ln ΔH])` (`−√(2ΔH)` for a censor):
    /// a symmetrised martingale residual, roughly N(0, 1) for a large expected count.
    pub deviance: f64,
    /// Probability-integral transform `exp(−ΔH)`, the survival over the record's risk
    /// interval conditional on its start. U(0, 1) over events under the model only when
    /// nothing is censored: censoring keeps the events that came early, so their `pit`
    /// leans high. Under censoring, check `coxsnell` against Exp(1) with a censored
    /// estimate instead.
    pub pit: f64,
    /// Simulation-based npde of a single-event record (#1889), from
    /// `crate::stats::npde::compute_tte_npde`: `Φ⁻¹` of the fraction of population
    /// replicates with an earlier event, imputed above that fraction for a
    /// right-censored time. NaN unless the fit ran with `[fit_options] npde_nsim > 0`
    /// and the record could be scored. NPDE and NPD are the same number for a single
    /// event, so the sdtab writes this field to both columns. Absent from a value
    /// serialised before #1889, which reads back as NaN.
    #[serde(default = "nan_f64")]
    pub npde: f64,
    /// 1-based data-file row of the record (#3591), the sdtab `ROW`; `None` for an
    /// in-memory subject, or a bundle or value written without it.
    #[serde(default)]
    pub row: Option<usize>,
}

/// Serde default of an optional score or time: NaN, "not computed". The derive default
/// of an `f64` is `0.0`, a valid-looking score, and a time that would give a wrong `TAD`.
pub fn nan_f64() -> f64 {
    f64::NAN
}

/// Whether any time-to-event row of `subjects` carries a finite npde (#1889). The one
/// answer both the sdtab (whether `NPDE` / `NPD` columns exist for a fit whose only
/// scores are on TTE rows) and the `.fitrx` writer (whether `predictions_tte.csv` gets
/// its `NPDE` column) read.
#[cfg(feature = "survival")]
pub fn any_tte_npde(subjects: &[SubjectResult]) -> bool {
    subjects.iter().any(|s| s.tte_rows.iter().any(|r| r.npde.is_finite()))
}

/// Per-subject estimation results
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
pub struct SubjectResult {
    pub id: String,
    #[serde(with = "crate::serde_nalgebra::dvector")]
    pub eta: DVector<f64>,
    pub ipred: Vec<f64>,
    pub pred: Vec<f64>,
    pub iwres: Vec<f64>,
    pub cwres: Vec<f64>,
    /// Normalized prediction distribution errors (simulation-based, decorrelated
    /// within subject). Empty unless `[fit_options] npde_nsim > 0`. Populated
    /// post-fit by `crate::stats::npde`; emitted as the `NPDE` sdtab column.
    pub npde: Vec<f64>,
    /// Normalized prediction discrepancies (simulation-based, no decorrelation).
    /// Empty unless `[fit_options] npde_nsim > 0`. Emitted as the `NPD` column.
    pub npd: Vec<f64>,
    /// Monte-Carlo expected prediction `E_sim[y]` from the NPDE simulation (NONMEM's
    /// `$TABLE EPRED`). Empty unless `[fit_options] npde_nsim > 0`. Emitted as the
    /// `EPRED` column.
    #[serde(default)]
    pub epred: Vec<f64>,
    /// Monte-Carlo population-weighted residual `Σ_sim^(-1/2) (y − E_sim[y])`
    /// (Monolix `PWRES`, NONMEM `EWRES`), symmetric-root decorrelated. Empty unless
    /// `[fit_options] npde_nsim > 0`. Emitted as the `PWRES` and `EWRES` columns.
    /// See `crate::stats::npde::SubjectNpde::pwres`.
    #[serde(default)]
    pub pwres: Vec<f64>,
    /// The subject's term of the published objective: its quadrature term under `laplace` and
    /// AGQ (#3149), else the post-hoc FOCE/FOCEI score at its EBEs, which sums to the OFV only
    /// for those marginals (not `bayes`, a mixture, or SAEM/IMP readouts of another objective).
    pub ofv_contribution: f64,
    pub cens: Vec<i8>,
    /// Number of Gaussian observations for this subject (MDV=0 rows). Unlike
    /// [`FitResult::n_obs`], a binary, count, Markov or time-to-event record is not counted,
    /// so these do not sum to it for a fit with such records (#3232).
    pub n_obs: usize,
    /// Posterior class-membership probabilities `PMIX_ik` for a `[mixture]` model
    /// (length = number of classes `K`); `None` for non-mixture fits. Formed from
    /// the converged fit as `PMIX_ik ∝ p_ik · exp(−nll_ik)` (normalised over `k`)
    /// and emitted as the `PMIX_1..PMIX_K` sdtab columns. (#977)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pmix: Option<Vec<f64>>,
    /// Most-probable class `MIXEST_i` (1-based, NONMEM `MIXEST` convention) for a
    /// `[mixture]` model; `None` for non-mixture fits. `argmax_k PMIX_ik`, emitted
    /// as the `MIXEST` sdtab column. (#977)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixest: Option<usize>,
    /// Extra sdtab columns from `[derived]` and `[output]` blocks, computed
    /// post-fit. Each entry is (column_name, per-observation values). Subject-
    /// level aggregates (max, AUC, tmax) are repeated across all observation rows.
    pub extra_columns: Vec<(String, Vec<f64>)>,
    /// Per-observation TAD computed with individual lagtime. Populated by
    /// `compute_extra_output_columns` whenever the model has a lagtime or `[derived]`/`[output]`
    /// blocks exist. Empty if those conditions are not met; output.rs falls back to
    /// a lagtime=0 approximation in that case (correct for the common case).
    pub per_obs_tad: Vec<f64>,
    /// The lag-aware `TAD` of each [`Self::discrete_rows`] entry, parallel to it, from the
    /// same engine as [`Self::per_obs_tad`] at the row's `model_time` (#3586). Empty when
    /// that pass did not run (no lag time, `[derived]` or `[output]`), and output.rs then
    /// reads the same fallback as for a Gaussian row. Each row kind is gated on its own
    /// vector: a fit with no Gaussian rows has `per_obs_tad` empty and this one filled.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_discrete_tad: Vec<f64>,
    /// [`Self::per_discrete_tad`] for [`Self::tte_rows`] (#3586).
    #[cfg(feature = "survival")]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_tte_tad: Vec<f64>,
    /// Full compartment state vector at each observation time. For ODE models this
    /// is the raw solver state `u[i]` in whatever units the ODE defines (typically
    /// amounts for standard PK ODEs). For SDE models (`[diffusion]` block), these are
    /// the deterministic ODE states, not EKF-filtered states. For analytical models
    /// this is the natural per-compartment value (amounts for depot, concentrations for
    /// central/peripheral). Indexed `[obs_j][cmt_i]`.
    /// Empty for IOV subjects and analytical TV-covariate subjects (those cases yield
    /// NaN in `[derived]`; see W_DERIVED_CMT_IOV_UNSUPPORTED / W_DERIVED_CMT_TV_ANALYTICAL).
    /// Scaling (`apply_scaling`, Form A/C) is never applied here — only `ipred` is scaled.
    pub compartment_states: Vec<Vec<f64>>,
    /// Post-fit diagnostics for this subject's **discrete** (binary) endpoint records,
    /// one entry per record (§8.8.5). Empty for models with no discrete endpoint, which
    /// keeps every existing `FitResult` serialization byte-identical.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub discrete_rows: Vec<DiscreteObsDiagnostic>,
    /// Post-fit residuals for this subject's **time-to-event** records, one entry per
    /// record in ascending endpoint CMT (#901). Empty for models with no TTE endpoint, so
    /// every existing `FitResult` serialization stays byte-identical.
    #[cfg(feature = "survival")]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tte_rows: Vec<TteObsDiagnostic>,
}

/// Per-subject conditional distribution of the random effects, produced by the
/// opt-in SAEM conditional-distribution pass (`saem_conddist = true`, #257).
///
/// All per-subject vectors are indexed in the same order as the fit's subjects.
/// This is the SAEM analogue of saemix `conddist.saemix` / Monolix's
/// "Conditional Distribution" task — the distribution `p(η_i | y_i; θ̂)` rather
/// than just its mode (the EBE on `SubjectResult.eta`).
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
pub struct CondDist {
    /// Conditional mean of η per subject: `cond_mean[i]` has length `n_eta`.
    pub cond_mean: Vec<Vec<f64>>,
    /// Conditional SD of η per subject (sample SD over the retained draws).
    pub cond_sd: Vec<Vec<f64>>,
    /// Retained draws per subject: `samples[i]` is `nsamp × n_eta`. Empty for
    /// every subject unless `saem_conddist_keep_samples` was set.
    pub samples: Vec<Vec<Vec<f64>>>,
    /// Distribution-based η-shrinkage per eta:
    /// `1 - SD_over_subjects(cond_mean[·][j]) / sqrt(Ω_jj)`. `NaN` when there
    /// are fewer than two subjects.
    pub shrinkage: Vec<f64>,
    /// Number of retained draws per subject (after burn-in).
    pub nsamp: usize,
    /// Burn-in sweeps discarded before accumulation.
    pub burnin: usize,
}

// ── Derived expression types ──────────────────────────────────────────────────

/// Context threaded into every `[derived]` expression evaluation.
pub struct DerivedContext<'a> {
    pub theta: &'a [f64],
    pub eta: &'a [f64],
    pub indiv_params: &'a HashMap<String, f64>,
    pub covariates: &'a HashMap<String, f64>,
    pub ipred: f64,
    pub pred: f64,
    pub dv: f64,
    pub time: f64,
    pub tafd: f64,
    pub tad: f64,
    /// The row's CMT, read as the `CMT` built-in (#3445). A dense grid point has
    /// no row: there it is the column's `cmt = N`, else `NaN` (#3457).
    pub cmt: f64,
    pub prev_derived: &'a HashMap<String, f64>,
    /// Raw compartment state at this observation time. For ODE models this is
    /// the solver state `u[i]`; for SDE models these are deterministic ODE states
    /// (not EKF-filtered). For analytical models it follows the convention in
    /// the `compartment_states` docs on `SubjectResult`. Empty slice for IOV subjects,
    /// analytical TV-covariate subjects, and grid-integral points when
    /// `uses_compartments` is false.
    pub compartments: &'a [f64],
    /// Names parallel to `compartments` — ODE state names or analytical names.
    pub compartment_names: &'a [String],
}

pub type DerivedEvalFn = Box<dyn Fn(&DerivedContext<'_>) -> f64 + Send + Sync>;
pub type DerivedFilterFn = Box<dyn Fn(&DerivedContext<'_>) -> bool + Send + Sync>;

pub struct DerivedExprSpec {
    pub name: String,
    pub kind: DerivedKind,
    /// True if any sub-expression in `kind` references `compartments[i]` or a
    /// named ODE state variable.  Used to gate `W_DERIVED_CMT_*` warnings so
    /// they fire only when compartment states are actually requested.
    pub uses_compartments: bool,
    /// True when the expression reads `IPRED` or `PRED` on a dense model grid (an `integral`
    /// that is not on the observation times, an aggregate with `step=`, or `at()`, #3423). Gates
    /// `W_DERIVED_DENSE_UNSUPPORTED` so it fires only where such a read is requested.
    pub dense_prediction: bool,
}

pub enum DerivedKind {
    /// Evaluated independently at each observation row.
    PerRow { eval: DerivedEvalFn },
    /// Reduction (max/min/tmax), optionally filtered: over the observation rows, or with
    /// `step` over a model grid of that step joined with the observation times (#3423).
    /// Without `window` the scalar is repeated for all rows of the subject; with it each row
    /// gets its window's value, a window being `[from, to)` plus the left limit at `to`.
    Aggregate {
        func: AggFunction,
        value: DerivedEvalFn,
        filter: Option<DerivedFilterFn>,
        step: Option<f64>,
        window: Option<IntegralWindow>,
        /// `cmt = N` (#3443): the 1-based compartment the column reads. Grid points read
        /// compartment `N`, and only observation rows on CMT `N` contribute. `None`: every
        /// row, and the grid reads the subject's one observed compartment.
        cmt: Option<usize>,
    },
    /// Numeric integration over a time window.
    Integral {
        integrand: DerivedEvalFn,
        /// When `Some`, only time points where this evaluates to true contribute.
        condition: Option<DerivedFilterFn>,
        /// True when integrand references DV → use observation times only.
        data_based: bool,
        /// True when the integrand references `compartments[i]` or a named ODE
        /// state variable. When true and the integral uses a fine grid, the ODE
        /// solver (or analytical formula) is re-run at grid points for accuracy.
        uses_compartments: bool,
        window: IntegralWindow,
        step: IntegralStep,
        /// `cmt = N` (#3443), as on [`DerivedKind::Aggregate`].
        cmt: Option<usize>,
    },
    /// `at(expr, time = T)` / `at(expr, tad = X)` (#3423): `value` at one dense readout, the
    /// left limit (the level before any dose at that instant). `time = T` gives one value per
    /// `EVID=3/4` session on the user's clock; `tad = X` one per row, read `X` after the dose
    /// that row's `TAD` is measured from.
    At {
        value: DerivedEvalFn,
        target: AtTarget,
        /// `cmt = N` (#3443), as on [`DerivedKind::Aggregate`].
        cmt: Option<usize>,
    },
}

/// Where [`DerivedKind::At`] reads (#3423).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AtTarget {
    /// `time = T`: at `TIME = T` on the user's clock, in each session.
    Time(f64),
    /// `tad = X`: `X` after the dose the row's `TAD` is measured from.
    Tad(f64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggFunction {
    Max,
    Min,
    Tmax,
}

#[derive(Debug, Clone)]
pub enum IntegralWindow {
    Explicit {
        from: f64,
        to: f64,
    },
    /// One integral per period-aligned window; each observation gets its window's value.
    Periodic {
        period: f64,
        anchor: f64,
    },
}

#[derive(Debug, Clone, Copy)]
pub enum IntegralStep {
    /// Use observation times only (DV integrals; fallback when model unavailable).
    ObsTimes,
    /// Fine internal grid with this step size (hours).
    Fixed(f64),
    /// Auto: (to − from) / 500.
    Auto,
}

/// How per-occasion kappa random effects are treated in the IS marginal likelihood.
///
/// `Marginalized` — kappa is jointly sampled with eta using a block-diagonal
/// posterior Hessian. The IS -2LL integrates over both η and κ uncertainty,
/// making it directly comparable to NONMEM's `$EST METHOD=IMP LAPLACIAN=1`.
/// `FixedAtMode` — kappa is held at its EBE (κ̂) and only eta is sampled. This is a
/// *partial* marginal likelihood that ignores κ uncertainty. (Legacy; no longer
/// used for IOV models.)
/// `NotApplicable` — model has no kappa declarations.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum KappaTreatment {
    NotApplicable,
    FixedAtMode,
    Marginalized,
}

/// Result of the importance-sampling marginal log-likelihood step.
///
/// Produced by the `Imp` stage in a method chain (`method = [..., imp]`).
/// Surfaced on `FitResult.importance_sampling`.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
pub struct ImportanceSamplingResult {
    /// `−2 · Σᵢ log p(yᵢ | θ)` estimated by importance sampling. Lower-bias
    /// alternative to the FOCE/Laplace OFV when subject posteriors are
    /// non-Gaussian (sparse data, strong nonlinearity). For IOV models,
    /// this uses joint (eta, kappa) sampling and is directly comparable
    /// to the FOCE OFV.
    pub minus2_log_likelihood: f64,
    /// Monte-Carlo standard error on `minus2_log_likelihood`. Scales with
    /// `1/sqrt(n_samples)`; halve by quadrupling `imp_samples`.
    pub mc_standard_error: f64,
    /// `(subject_id, ESS/K)` for every subject whose normalized effective sample
    /// size fraction fell below `FitOptions::imp_low_ess_threshold`. Empty list
    /// means every subject's proposal matched its posterior well.
    pub low_ess_subjects: Vec<(String, f64)>,
    /// Number of importance samples drawn per subject (`FitOptions::imp_samples`,
    /// or `impmap_samples` for IMPMAP). This is the configured count: the final
    /// evaluation does not inherit a count ramped up by `imp_auto`/`impmap_auto`.
    pub n_samples: usize,
    /// Student-t proposal degrees of freedom (`FitOptions::imp_proposal_df`);
    /// `f64::INFINITY` for a multivariate-normal proposal.
    pub proposal_df: f64,
    /// Minimum across-subject normalized ESS fraction (ESS / K). 1.0 = ideal,
    /// near 0 = degenerate proposal for at least one subject.
    pub ess_min: f64,
    /// Median across-subject normalized ESS fraction.
    pub ess_median: f64,
    /// Treatment of per-occasion kappa random effects.  See [`KappaTreatment`].
    pub kappa_treatment: KappaTreatment,
    /// The pilot passes configured to adapt each subject's proposal before these
    /// draws (`FitOptions::imp_adapt_passes`), which is a maximum: a subject stops
    /// early at a pass with unusable moments, and a FREM Rao-Blackwellised
    /// subject runs none. `0` is the single Laplace proposal.
    #[serde(default)]
    pub adapt_passes: usize,
}

/// One row of the IMPMAP per-iteration parameter trace.
///
/// Analogous to one line in NONMEM's `.ext` file for `METHOD=IMPMAP`.
/// Positive `iteration` values are EM iterations; special negative values
/// mark the final (averaged) estimate and standard errors.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
pub struct ImpmapTraceRow {
    /// EM iteration number (1-based). Special values:
    /// `-1_000_000_000` = final averaged estimate,
    /// `-1_000_000_001` = standard errors (when covariance step ran).
    pub iteration: i64,
    pub theta: Vec<f64>,
    /// Lower triangle of the omega matrix, row-major: `(0,0), (1,0), (1,1), …`
    pub omega_lower_tri: Vec<f64>,
    pub sigma: Vec<f64>,
    /// Objective function value (−2·log-likelihood from importance sampling).
    pub ofv: f64,
}

/// Per-iteration parameter trace from IMPMAP, analogous to NONMEM `.ext`.
///
/// Surfaced on `FitResult.impmap_trace` when the final estimating stage is
/// IMPMAP. Column names follow NONMEM convention (`THETA1`, `OMEGA(1,1)`, …).
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Default)]
pub struct ImpmapTrace {
    pub rows: Vec<ImpmapTraceRow>,
    pub theta_names: Vec<String>,
    /// e.g. `"OMEGA(1,1)"`, `"OMEGA(2,1)"`, `"OMEGA(2,2)"`, …
    pub omega_names: Vec<String>,
    pub sigma_names: Vec<String>,
}

/// Posterior summary for a single scalar parameter, computed across all
/// post-warmup, post-thinning draws from every chain.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
pub struct PosteriorSummary {
    /// Parameter name (e.g. `TVCL`, `OMEGA(1,1)`, `SIGMA(1)`).
    pub name: String,
    pub mean: f64,
    pub sd: f64,
    /// 2.5% posterior quantile (lower 95% credible bound).
    pub q025: f64,
    pub median: f64,
    /// 97.5% posterior quantile (upper 95% credible bound).
    pub q975: f64,
    /// Split-R̂ convergence diagnostic. Values near 1.0 indicate the chains
    /// have mixed; `> 1.01` flags non-convergence.
    pub rhat: f64,
    /// Bulk effective sample size (mixing of the centre of the distribution).
    pub ess_bulk: f64,
    /// Tail effective sample size (mixing of the 5%/95% quantiles).
    pub ess_tail: f64,
    /// Monte-Carlo standard error of the posterior mean.
    pub mcse: f64,
}

/// Result of a variational-inference fit (`EstimationMethod::Vi`). Surfaced on
/// [`FitResult::vi`].
///
/// # The ELBO is not an OFV
///
/// [`neg_two_elbo`](Self::neg_two_elbo) is `−2 ×` a *lower bound* on the log
/// marginal likelihood. It is comparable between VI fits of the same data with
/// the same variational family, and **not** comparable with a FOCE/FOCEI/SAEM
/// OFV, with a `−2 log L`, or across families — a richer family raises the bound
/// without the model fitting any better. Use [`FitOptions::vi_final_ofv`], or a
/// `method = [vi, imp]` chain with [`FitOptions::imp_eval_only`], to obtain a
/// genuine marginal likelihood.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
#[cfg_attr(not(feature = "test-support"), non_exhaustive)]
pub struct ViResult {
    /// `−2 × ELBO` at the reported (Polyak-averaged) estimate. Scaled by `−2` so
    /// it moves in the same direction as an OFV; see the type docs for why it is
    /// nonetheless not one.
    pub neg_two_elbo: f64,
    /// The `Σᵢ E_q[−log p(yᵢ|η)]` half of `−ELBO`, unscaled.
    pub data_term: f64,
    /// The `Σᵢ KL(qᵢ ‖ N(0,Ω))` half of `−ELBO`, unscaled. Grows as the
    /// variational posteriors move away from the population prior.
    pub kl_term: f64,
    /// Adam iterations actually run, which under early stopping is normally well below
    /// the `vi_iters` ceiling. Always equal to `elbo_trace.len()`.
    pub n_iterations: usize,
    /// Whether the objective had settled by the end of the run, judged on a
    /// **moving average** rather than a single-iteration change (the objective is a
    /// Monte-Carlo estimate, so per-iteration deltas are noise). The trace it is
    /// judged on is the one the optimizer actually descended: the clean `−2·ELBO`
    /// ([`elbo_trace`](Self::elbo_trace)) for an unregularized fit, and the penalized
    /// [`objective_trace`](Self::objective_trace) when covariate-NN regularization
    /// (`nn_l2` / `nn_smooth`) is active — where the clean bound can keep drifting
    /// after the penalized objective has settled, so judging on the ELBO would report
    /// a converged DCM as unconverged.
    ///
    /// This is the same predicate that stops the run, so `false` means the fit reached
    /// the `vi_iters` ceiling while still moving — a result to re-run, not to report.
    pub converged: bool,
    /// Variational family used (`full_rank` / `mean_field`).
    pub family: String,
    /// Monte-Carlo draws per subject per iteration.
    pub n_mc_samples: usize,
    /// Which KL route actually ran (`analytic` / `mc`). Reported rather than echoed
    /// from the option because a family with no closed form falls back.
    pub kl: String,
    /// Subjects whose KL was sampled despite `vi_kl = analytic`. Non-zero means the
    /// family has no closed form; the estimator is still unbiased, just noisier.
    pub n_kl_fallback_subjects: usize,
    /// Per-iteration `−2 × ELBO`, for convergence plots.
    pub elbo_trace: Vec<f64>,
    /// Per-iteration value of the objective the optimizer actually minimized:
    /// `−2 × ELBO + covariate-NN penalty` (the `nn_l2` / `nn_smooth` penalty on the
    /// same `−2LL` scale). This — not [`elbo_trace`](Self::elbo_trace) — is what the
    /// convergence and early-stopping tests read, because a regularized fit descends
    /// the penalized objective while [`elbo_trace`](Self::elbo_trace) reports only the
    /// clean bound; judging convergence on the bound would let a DCM run to the
    /// `vi_iters` ceiling as the two quantities drift apart.
    ///
    /// **Empty means "identical to [`elbo_trace`](Self::elbo_trace)".** An
    /// unregularized fit descends the clean bound itself, so its penalized objective
    /// equals `elbo_trace` element for element; rather than store a duplicate, that
    /// case is encoded as an empty vector, which is also what a result serialized
    /// before this field existed deserializes to (`#[serde(default)]`). So a consumer
    /// reads `objective_trace` when it is non-empty and falls back to `elbo_trace`
    /// otherwise — the YAML writer omits the field entirely in the empty case rather
    /// than emitting a null block. A non-empty `objective_trace` appears only when
    /// covariate-NN regularization (`nn_l2` / `nn_smooth` with a `[covariate_nn]`
    /// block) makes it genuinely differ from the clean bound.
    #[serde(default)]
    pub objective_trace: Vec<f64>,
    /// Per-subject variational posterior means — VI's analogue of the EBEs, and
    /// what is reported as `eta_hat`.
    pub eta_means: Vec<Vec<f64>>,
    /// Per-subject, per-occasion variational posterior means for the IOV `κ`, in
    /// occasion order. Empty for a model without IOV.
    ///
    /// Reported separately from `eta_means` because `μ` spans the stacked vector
    /// `[η, κ₁ … κ_K]` under IOV: `eta_means` is its BSV head, and these are the blocks
    /// behind it.
    pub kappa_means: Vec<Vec<Vec<f64>>>,
    /// Per-subject variational posterior covariances, row-major.
    ///
    /// A by-product of the fit rather than an extra computation: VI gets each
    /// subject's posterior uncertainty for free where FOCE/Laplace need a Hessian.
    /// Note the known caveat — variational posteriors tend to *understate*
    /// posterior variance relative to MCMC — so these are for individual-level
    /// reporting and shrinkage, not for population standard errors, which come
    /// from the ordinary covariance step.
    pub eta_covs: Vec<Vec<Vec<f64>>>,
    /// Subjects whose `∂/∂η` used finite differences rather than the analytic
    /// provider. Non-zero means the fit was much slower than it needed to be, not
    /// that it was wrong.
    pub n_fd_subjects: usize,
    /// How loose the reported bound is, as a multiple of how loose a
    /// posterior-shaped `q` would make it.
    ///
    /// The data term is `E_q[−log p(y|η)]`; evaluated at the variational means it is
    /// `−log p(y|μ)`. The gap between them is `≈ ½ tr(H·S)`, which is `d/2` per subject
    /// when `S ≈ H⁻¹`. This is the measured gap divided by that expectation, so `1`
    /// is ideal and single digits are unremarkable on a nonlinear model.
    ///
    /// **Read this before trusting `converged`.** A large value means the optimizer
    /// settled somewhere the bound is meaningless — which a flat objective and stable
    /// parameters cannot distinguish from success. A deep compartment model that
    /// reported `converged: true` at 889 OFV worse than FOCEI scored ~380 here.
    pub elbo_tightness_ratio: f64,
    /// The label of the later **estimating** stage that moved `(θ, Ω, σ)` after this VI
    /// stage ran, or `None` when nothing did.
    ///
    /// A VI result survives the rest of a chain because `method = [vi, laplace]` with
    /// `agq_eval_only` — a pure readout — is the recommended way to finish a VI fit, and
    /// dropping it there would discard the object exactly when it was produced correctly.
    /// But `method = [vi, focei]` re-estimates: the `FitResult`'s θ/Ω/σ and subject
    /// diagnostics then come from FOCEI, while everything here — `eta_means`, `eta_covs`,
    /// both ELBO halves and `elbo_tightness_ratio` — still describes the *pre-FOCEI*
    /// parameter point. That is a legitimate thing to report, but not without saying so.
    /// Non-`None` means: interpret these numbers at the parameters VI ended on, not at the
    /// ones the fit reports. A warning on `FitResult.warnings` says the same in prose.
    ///
    /// `None` on any chain whose VI stage was the last estimating one, including when
    /// evaluation-only stages (`imp_eval_only`, `agq_eval_only`) follow it.
    #[serde(default)]
    pub superseded_by: Option<String>,
}

/// Result of a full MCMC Bayesian fit (`EstimationMethod::Bayes`). Surfaced on
/// [`FitResult::bayes`]. Carries posterior summaries + convergence diagnostics
/// instead of a single point estimate; the optimizer-style fields on
/// `FitResult` (theta/omega/sigma) are populated with the posterior means so
/// downstream consumers that expect a point estimate still work.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
pub struct BayesResult {
    /// Per-parameter posterior summaries, ordered θ, then Ω entries, then Σ.
    pub summaries: Vec<PosteriorSummary>,
    /// Number of independent chains run.
    pub n_chains: usize,
    /// Warmup sweeps per chain (discarded from the posterior).
    pub n_warmup: usize,
    /// Retained sampling draws per chain (post-warmup, post-thinning).
    pub n_draws_per_chain: usize,
    /// Total divergent HMC transitions across all chains. Non-zero counts
    /// indicate posterior geometry the sampler could not traverse reliably.
    pub n_divergent: usize,
    /// Worst (largest) split-R̂ across all parameters; convenience for a
    /// single-number convergence check.
    pub max_rhat: f64,
    /// Raw posterior draws, row-major `[chain][draw][param]` flattened, retained
    /// only when the caller requests them (large). `None` otherwise.
    pub draws: Option<Vec<f64>>,
}

/// Outcome of the post-estimation covariance step.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq)]
pub enum CovarianceStatus {
    /// User set `covariance = false`; step was not attempted.
    NotRequested,
    /// Covariance matrix was successfully computed.
    Computed,
    /// Step was attempted but failed (e.g. singular Hessian).
    Failed,
    /// Covariance Hessian was non-PD (analytic R-matrix or FD stencil alike); SIR was
    /// run as a fallback and succeeded.
    SirFallback,
}

/// Which curvature the `trust_region` outer optimizer builds its quadratic model from
/// (`[fit_options] trust_region_hessian`, #3638).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrustRegionHessian {
    /// BHHH `4 Σ dᵢdᵢᵀ` from the per-subject total derivatives (default). Always positive
    /// semi-definite, free, but rank at most the number of subjects.
    #[default]
    Bhhh,
    /// The exact observed-information Hessian of the objective the covariance step builds
    /// from the adjoint; falls back to BHHH at any point where it is out of scope or not
    /// finite.
    Exact,
    /// The exact Hessian where BHHH is rank-deficient (fewer subjects than free parameters,
    /// or an ill-conditioned outer product), BHHH elsewhere.
    Auto,
}

/// What to do when the covariance step produces a non-positive-definite Hessian.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CovarianceFallback {
    /// Do nothing; leave the covariance step as failed (default).
    #[default]
    None,
    /// Run SIR with a proposal built from the rectified (|eigenvalue|) Hessian,
    /// inflated 4× for heavier tails. Parameter uncertainty is then reported as
    /// 95% credible intervals from the SIR posterior quantiles instead of
    /// `H⁻¹`-based standard errors.
    Sir,
}

/// Which estimator to use for the parameter covariance matrix, mirroring
/// NONMEM's `$COVARIANCE MATRIX=` options. All three share the same FD Hessian
/// `R` (the observed information) and per-subject score cross-product
/// `S = Σᵢ gᵢgᵢᵀ`; they differ only in how those are combined.
///
/// Serialized (and printed) as the same token the `[fit_options]` key accepts —
/// `r` / `s` / `rsr` — so the value a user writes, the value a fit reports and
/// the value a `.fitrx` bundle stores are one spelling rather than three.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum CovarianceMethod {
    /// `R⁻¹` — inverse observed-information (Hessian) matrix. The model-based
    /// covariance; assumes the model is correctly specified (default, NONMEM
    /// `MATRIX=R`).
    #[default]
    #[serde(rename = "r")]
    Hessian,
    /// `S⁻¹` — inverse cross-product (outer-product-of-gradients) matrix. The
    /// empirical-information covariance (NONMEM `MATRIX=S`).
    #[serde(rename = "s")]
    CrossProduct,
    /// `R⁻¹ S R⁻¹` — the Huber–White "sandwich". Robust to model
    /// mis-specification; NONMEM's default (`MATRIX=RSR`).
    #[serde(rename = "rsr")]
    Sandwich,
}

impl CovarianceMethod {
    /// The `[fit_options] covariance_method` token for this estimator — `r`,
    /// `s` or `rsr`.
    ///
    /// **The single spelling.** The serde rename above, the `.fitrx` wire value,
    /// the fit YAML, the CLI diagnostics line and the warning `details` payload
    /// all read this, and [`CovarianceMethod::from_label`] is its inverse, so a
    /// reported estimator can be pasted straight back into a model file. The
    /// parser additionally accepts the long aliases (`hessian` / `cross_product`
    /// / `sandwich`); those are input-only and are never emitted.
    pub fn label(self) -> &'static str {
        match self {
            CovarianceMethod::Hessian => "r",
            CovarianceMethod::CrossProduct => "s",
            CovarianceMethod::Sandwich => "rsr",
        }
    }

    /// The matrix expression this estimator inverts — `R⁻¹`, `S⁻¹` or
    /// `R⁻¹SR⁻¹`. Printed next to [`label`](CovarianceMethod::label) wherever a
    /// standard error or condition number is reported, because the token alone
    /// does not say what was inverted.
    pub fn formula(self) -> &'static str {
        match self {
            CovarianceMethod::Hessian => "R⁻¹",
            CovarianceMethod::CrossProduct => "S⁻¹",
            CovarianceMethod::Sandwich => "R⁻¹SR⁻¹",
        }
    }

    /// Inverse of [`label`](CovarianceMethod::label): the canonical token back to
    /// the variant. `None` for anything else — the long parser aliases are
    /// deliberately not accepted here, so a round-trip through `label` is the
    /// only thing that round-trips.
    pub fn from_label(s: &str) -> Option<CovarianceMethod> {
        match s {
            "r" => Some(CovarianceMethod::Hessian),
            "s" => Some(CovarianceMethod::CrossProduct),
            "rsr" => Some(CovarianceMethod::Sandwich),
            _ => None,
        }
    }
}

/// Severity level for a structured warning entry.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum WarningSeverity {
    Critical,
    Warning,
    Info,
}

/// Stable, typed taxonomy for a structured warning (issue #778).
///
/// Each variant is the machine-branchable *code* an agent or the R wrapper keys
/// off — a stable contract, unlike free-text message wording. Serialized (and
/// via [`WarningCode::as_str`]) as a fixed snake_case token; those tokens are a
/// public API surface and must not change once released. Add variants as new
/// warning classes appear; never repurpose an existing token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(not(feature = "test-support"), non_exhaustive)]
pub enum WarningCode {
    /// Optimizer did not reach the convergence criterion.
    Convergence,
    /// Informational note about the covariance step (e.g. its evaluation cost).
    CovarianceStep,
    /// The covariance step failed — no standard errors are available.
    CovarianceFailed,
    /// The covariance step succeeded but was regularized / degraded (eigenvalue
    /// floor applied, or a non-finite off-diagonal stencil); SEs may be
    /// over-optimistic.
    CovarianceRegularized,
    /// Correlation / condition-number problem in the covariance.
    ConditionNumber,
    /// Optimizer-health issue (trust-radius collapse, degeneracy).
    OptimizerHealth,
    /// VI's final ELBO tightness diagnostic found that a flat objective represents
    /// a bad basin rather than a usable variational approximation.
    ViBadBasin,
    /// Residual (IWRES) autocorrelation — Durbin–Watson out of range.
    DwAutocorrelation,
    /// ETA distribution departs from normality (Shapiro–Wilk).
    EtaNormality,
    /// An experimental feature (SDE, neural-network components) was used.
    Experimental,
    /// BLOQ / M3 censoring handling caveat.
    BloqMethod,
    /// Sampling-importance-resampling (SIR) issue.
    Sir,
    /// Importance-sampling issue (ESS = 0, proposal collapse).
    ImportanceSampling,
    /// EPS (residual) shrinkage is notably high / negative.
    EpsShrinkage,
    /// One or more ETA (random-effect) shrinkages exceed the threshold — the
    /// data poorly inform those individual random effects.
    EtaShrinkage,
    /// One or more THETA estimates are pinned to an optimizer bound — a sign of
    /// non-identifiability or a too-tight bound.
    BoundaryEstimate,
    /// One or more optimizer coordinates are pinned to an internal guard: an
    /// implicit THETA cap or an OMEGA / SIGMA safety limit. Unlike a declared
    /// THETA bound, this is an implementation constraint, so the affected fit
    /// result is not an interior optimum.
    ParameterAtRunawayGuard,
    /// One or more **initial estimates** pack outside their own optimizer box
    /// and were silently clamped onto it before the first objective evaluation
    /// (#1251). A property of the *start*, decided before any fitting.
    ///
    /// Deliberately **not** [`WarningCode::BoundaryEstimate`], which is about
    /// where a fit *ended*: `model_selection::estimate_near_boundary` reads that
    /// category, and it drives `bootstrap`'s `skip_estimate_near_boundary` and
    /// `Strictness::reject_on_boundary` — both on by default. Reusing it would
    /// make a start-side notice drop bootstrap replicates and reject search
    /// candidates, under a failure line reading "estimate pinned to a declared
    /// bound: … *starts at* …".
    InitOutsideBounds,
    /// One or more declared values could not be **represented** in the packed
    /// space at all, so the optimizer started from a different number than the
    /// model file declares (#1307).
    ///
    /// Deliberately **not** [`WarningCode::InitOutsideBounds`], and the two are
    /// not degrees of the same thing. That one is a start the box moved, and its
    /// coordinate is genuinely outside its box. This one is a start the *packer*
    /// moved, before any box existed — `pack_params` applies its guard first and
    /// the box is then built from the already-moved value, so every coordinate
    /// reported here is perfectly **in-box**. A consumer that read the two as one
    /// code would conclude from "no `init_outside_bounds`" that the declared
    /// values reached the optimizer, which is exactly the inference #1307 exists
    /// to stop.
    ///
    /// Reachable two ways, both of them log-packing limits rather than
    /// modelling advice: a θ / Ω-diagonal / Σ / `[mixture]`-override value at or
    /// below the log-packing floor of `1e-10`, where `ln` has nothing to
    /// return, and a **free** residual correlation past the Fisher-z estimation
    /// rail. A `FIX`-ed correlation is not among them: its rail was a choice
    /// about what may be *searched*, and #1307 removed it.
    InitNotRepresentable,
    /// The fit never left its initial estimates: **no** free θ, Ω or σ coordinate
    /// moved, so the reported OFV is the OFV *of the initial values* and says
    /// nothing about the model (#751's signature, surfaced as a warning by #997 §2).
    ///
    /// Distinct from [`WarningCode::Convergence`], which reports that the
    /// optimizer's own stopping rule was not met: a stall at the start is most
    /// often accompanied by `converged = true`, since a fit that never moved has
    /// a perfectly flat objective trace to plateau on.
    ///
    /// Read from `crate::stalled_at_init`, which prefers the optimizer's own
    /// scaled-space escape verdict ([`FitResult::left_init`]) and falls back to a
    /// natural-scale comparison against the initial estimates. It fires only when
    /// *nothing* moved — a well-chosen start that the optimizer correctly leaves
    /// in place on one parameter while moving another is not a stall.
    StalledAtInit,
    /// The empirical Bayes estimates at the final parameters depend on where the inner
    /// loop starts: re-solving them cold at the reported estimates lands on a materially
    /// worse objective than the EBEs the optimizer itself was minimising against — or on
    /// no usable number at all (#833). Every EBE-derived diagnostic (IPRED, IWRES, CWRES,
    /// shrinkage, the covariance step's inner solve) is therefore start-dependent.
    ///
    /// It reports a *measurement*, not a diagnosis: two things produce it — an individual
    /// objective with more than one mode at these estimates, and an `inner_maxiter` a cold
    /// start cannot converge within — and the two objectives alone do not distinguish
    /// them. The message names both.
    ///
    /// Distinct from [`WarningCode::Convergence`]: the *outer* fit may be perfectly
    /// converged; this is about the inner problem at the point it converged to. The
    /// reported fit uses whichever EBE set scores the lowest objective, so the number is
    /// the best of the candidates, not a coin flip.
    EbeStartDependent,
    /// Subjects' EBEs at the final parameters were certified where the inner search stalled at
    /// a large gradient that no stall escape checked: a kink the search could not
    /// cross on a non-smooth individual objective (#3205). Distinct from
    /// [`WarningCode::EbeStartDependent`]: no second start was compared.
    EbeNotStationary,
    /// One or more THETA estimates have a large relative standard error — poorly
    /// estimated / imprecise parameters.
    InflatedRse,
    /// One or more parameter pairs are highly correlated in the covariance —
    /// over-parameterization / non-identifiability.
    HighCorrelation,
    /// One or more combinations of log-scaled THETAs have a standard error above 1 on the
    /// log scale in the covariance: the data do not determine them to within a factor of
    /// `e` (#3657). Names the THETAs that make up each such combination and the remedies
    /// (fix, reparameterize, replace a fast process by its limit, or change the design).
    /// Distinct from [`WarningCode::InflatedRse`], which grades each THETA alone.
    PracticallyUnidentifiable,
    /// Dataset-quality issue (missing DV, ADDL/II, non-positive DV, …).
    DataQuality,
    /// Omega structure caveat (a block pairing ETAs with no closed-form
    /// parameter-scale correlation, reported at the eta level).
    OmegaStructure,
    /// A gradient / sampler fallback was taken (e.g. HMC → Metropolis-Hastings).
    GradientFallback,
    /// Mu-referencing note or missing-mu-reference caveat.
    MuReferencing,
    /// Optimizer-configuration note (`global_search`).
    OptimizerConfig,
    /// Multi-start informational note.
    MultiStart,
    /// The run was cancelled by the user.
    Cancelled,
    /// Thread-count efficiency note.
    Threads,
    /// A simulation-time, per-subject diagnostic — a degenerate hazard draw, or an
    /// over-large recurrent-event stream that was skipped/censored — surfaced by
    /// `simulate_with_options_diag` and echoed into `FitResult.warnings` on a
    /// `--simulate` run (#762, #763). Distinct from the fit-time optimizer/data codes:
    /// it flags a pathological simulated subject, not an estimation problem.
    Simulation,
    /// A transit / inverse-Gaussian absorption closed form entered the flip-flop
    /// regime (disposition rate ≥ the tilting abscissa), where it returns an
    /// identically-zero *dose-driven* profile. One cause, three phases: auto-rerouted to the
    /// ODE twin (an informational heads-up, #776); or, on a twin-less model, a silently
    /// degenerate likelihood contribution at a subject's fitted EBE (#785), or a dosed
    /// simulated individual whose drawn η crossed the abscissa, so none of its rows carries
    /// any contribution from the doses it was given (`W_SIMULATED_FLIP_FLOP`, #1823) — neither of which the
    /// η = 0 entry-point reject can catch. Note that such a row is not necessarily
    /// `ipred == 0.0`: a baseline, a Form-C readout, a log transform or the FREM override
    /// runs after the clamp, so the count is the only reliable way to find these
    /// individuals.
    FlipFlop,
    /// An analytic transit / inverse-Gaussian model's ODE twin could not be built, so
    /// the model keeps no ODE fallback (#1008). The twin is an ODE model while the
    /// primary is analytical, so an ODE-scoped parse check can reject a twin whose
    /// primary the parser accepts — most often an individual parameter named after one
    /// of the twin's own states (`CENTRAL` / `PERIPH`). The model still fits as a pure
    /// closed form; what it loses is the reroute, so any subject that needs it (TV
    /// covariates, `TIME`-dependent parameters, IOV, SS / infusion doses, the flip-flop
    /// regime) is rejected with an explicit error rather than mis-served.
    AbsorptionTwinDeclined,
    /// A non-fixed theta whose outer gradient is ≈ 0 at the initial estimate — it
    /// has no effect on the objective (unmapped, or dropped from the structural /
    /// scaling model). The pre-flight guard freezes it at its initial value so the
    /// remaining parameters can be estimated instead of the whole fit dying on an
    /// eval-1 optimizer `Failure` (#826).
    FlatParameter,
    /// An ODE-solver diagnostic from the post-fit pass (#1080 Part B): steps clamped at the
    /// minimum step size (a stability-limited, freeze-padded segment), a stiff escalation the
    /// `auto` guard discarded, or a segment cut short by `ode_stiff_abort_after`. Distinct
    /// from the optimizer codes — it says the *integration* under the final estimates was not
    /// clean, whatever the optimizer made of it.
    OdeSolver,
    /// `simulate_with_uncertainty` skipped some of its parameter draws because they fell in
    /// the flip-flop regime of a twin-less transit / inverse-Gaussian closed form (#1485).
    /// One warning per run, carrying the count and the 1-based draw indices. Distinct from
    /// [`WarningCode::FlipFlop`]: the rows returned are a sample of a truncated parameter
    /// distribution, so intervals built from them are biased, not merely fewer.
    UncertaintyDrawsSkipped,
    /// The final estimates put a non-positive or non-finite `CL` or `V` on at least one
    /// record of a closed-form (1-/2-/3-cpt IV / oral) model (`W_DEGENERATE_CL_V`, #2104).
    /// Both closed-form engines serve a non-positive or infinite value a concentration of 0
    /// — the dose is dropped — and a `NaN` a `NaN`; NONMEM would refuse either record:
    /// PREDPP treats a non-positive PK parameter as an error.
    DegenerateClearanceOrVolume,
    /// Informational: the `[odes]` right-hand side does not run as native code — a
    /// construct keeps it on the bytecode interpreter (`W_ODE_RHS_INTERPRETED`), or the
    /// host has no native code for it (`W_ODE_RHS_NOT_NATIVE`), #2681. The results are
    /// unchanged; the fit is slower.
    OdeRhsRoute,
    /// The near-singular-Ω probe (#3366): the fit converged with an estimated Ω
    /// correlation at `|ρ| ≥ 0.99`, so ferx refit once from its own θ̂/σ̂ with the initial
    /// Ω. `W_LOWER_OPTIMUM_FOUND` (Critical): the refit reached an OFV (penalized objective
    /// under a covariate-NN penalty) more than 0.5 lower, so the reported estimates — left
    /// unchanged — are a local optimum; the refit's estimates are in the message and, as
    /// JSON, in the entry's `details.refit`. `W_LOWER_OPTIMUM_NOT_FOUND` (Info): the refit
    /// did not land that much lower, or failed.
    LowerOptimumProbe,
    /// Unrecognised message — fallback bucket.
    General,
}

impl WarningCode {
    /// The stable snake_case token (identical to the serde representation).
    /// This is the string an agent / the R wrapper branches on.
    pub fn as_str(&self) -> &'static str {
        match self {
            WarningCode::Convergence => "convergence",
            WarningCode::CovarianceStep => "covariance_step",
            WarningCode::CovarianceFailed => "covariance_failed",
            WarningCode::CovarianceRegularized => "covariance_regularized",
            WarningCode::ConditionNumber => "condition_number",
            WarningCode::OptimizerHealth => "optimizer_health",
            WarningCode::ViBadBasin => "vi_bad_basin",
            WarningCode::DwAutocorrelation => "dw_autocorrelation",
            WarningCode::EtaNormality => "eta_normality",
            WarningCode::Experimental => "experimental",
            WarningCode::BloqMethod => "bloq_method",
            WarningCode::Sir => "sir",
            WarningCode::ImportanceSampling => "importance_sampling",
            WarningCode::EpsShrinkage => "eps_shrinkage",
            WarningCode::EtaShrinkage => "eta_shrinkage",
            WarningCode::BoundaryEstimate => "boundary_estimate",
            WarningCode::ParameterAtRunawayGuard => "parameter_at_runaway_guard",
            WarningCode::InitOutsideBounds => "init_outside_bounds",
            WarningCode::InitNotRepresentable => "init_not_representable",
            WarningCode::StalledAtInit => "stalled_at_init",
            WarningCode::EbeStartDependent => "ebe_start_dependent",
            WarningCode::EbeNotStationary => "ebe_not_stationary",
            WarningCode::InflatedRse => "inflated_rse",
            WarningCode::HighCorrelation => "high_correlation",
            WarningCode::PracticallyUnidentifiable => "practically_unidentifiable",
            WarningCode::DataQuality => "data_quality",
            WarningCode::OmegaStructure => "omega_structure",
            WarningCode::GradientFallback => "gradient_fallback",
            WarningCode::MuReferencing => "mu_referencing",
            WarningCode::OptimizerConfig => "optimizer_config",
            WarningCode::MultiStart => "multi_start",
            WarningCode::Cancelled => "cancelled",
            WarningCode::Threads => "threads",
            WarningCode::Simulation => "simulation",
            WarningCode::FlipFlop => "flip_flop",
            WarningCode::AbsorptionTwinDeclined => "absorption_twin_declined",
            WarningCode::FlatParameter => "flat_parameter",
            WarningCode::OdeSolver => "ode_solver",
            WarningCode::UncertaintyDrawsSkipped => "uncertainty_draws_skipped",
            WarningCode::DegenerateClearanceOrVolume => "degenerate_clearance_or_volume",
            WarningCode::OdeRhsRoute => "ode_rhs_route",
            WarningCode::LowerOptimumProbe => "lower_optimum_probe",
            WarningCode::General => "general",
        }
    }
}

impl std::fmt::Display for WarningCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A structured warning with severity, typed code, and message.
///
/// Populated in parallel with `FitResult.warnings` (which remains for
/// backward compatibility). The `category` is a typed [`WarningCode`] — the
/// stable, machine-branchable taxonomy — replacing the former free-text
/// category string (issue #778).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WarningEntry {
    pub severity: WarningSeverity,
    /// Typed warning code (stable snake_case serde token).
    pub category: WarningCode,
    /// Human-readable message. For messages that carry a multi-stage chain
    /// prefix such as `[FOCEI] ...`, only the body after the prefix is stored
    /// here; the method tag is moved into `source_method`. For unprefixed
    /// messages this is identical to the corresponding entry in
    /// `FitResult.warnings`.
    pub message: String,
    /// For multi-stage chains, the method that produced this warning.
    pub source_method: Option<String>,
    /// Optional structured payload with machine-readable numbers behind the
    /// message (e.g. `{"durbin_watson": 1.2}` or `{"condition_number": 1.4e6}`),
    /// so an agent reads the value directly instead of parsing prose. Populated
    /// by native at-source emitters; `None` on the string-classified fallback
    /// path ([`classify_warning`]). Omitted from JSON when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<serde_json::Value>,
}

/// Classify a free-text warning message into a structured `WarningEntry`.
///
/// This is the single source of truth for warning severity/category in
/// ferx-core. The R wrapper consumes the structured output directly and never
/// re-classifies message text. Multi-stage chain prefixes (`[FOCEI] ...`) are
/// stripped into `source_method`; the remaining message is matched against the
/// fixed category vocabulary. Unrecognised messages fall back to
/// `Warning`/`general`.
pub fn classify_warning(raw: &str) -> WarningEntry {
    // Strip a leading "[METHOD] " chain prefix into source_method.
    let (source_method, msg) = if let Some(rest) = raw.strip_prefix('[') {
        if let Some(idx) = rest.find(']') {
            let tag = &rest[..idx];
            let body = rest[idx + 1..].trim_start();
            (Some(tag.to_string()), body.to_string())
        } else {
            (None, raw.to_string())
        }
    } else {
        (None, raw.to_string())
    };

    let lower = msg.to_lowercase();

    // (severity, category) keyed off distinctive substrings. Order matters:
    // more specific patterns first.
    // `if_same_then_else`: several arms below deliberately share an outcome —
    // notably the four `DataQuality` arms (ADDL/II, IOV occasion, missing DV,
    // and the LTBS/SS/EVID data group). Each is a distinct warning family that
    // merely classifies the same today, so they are kept as separate,
    // individually commented arms; collapsing them into one `||` condition
    // would erase the grouping and make re-categorising a single family a
    // rewrite instead of a one-line edit. Scoped to this statement rather than
    // the whole fn so a future duplicated arm in another chain still lints.
    #[allow(clippy::if_same_then_else)]
    let (severity, category) = if lower.starts_with("multi-start:") {
        // #2799: the multi-start notes `fit()` appends to the returned run — "k of n starts
        // failed: <errors>" and the #2867 summary of the starts. A prefix-token arm ahead of
        // *every* other arm, because the failure note interpolates the sibling starts' own
        // error text: a "did not converge" or covariance-failure phrase in it would land on a
        // Critical arm and mark a healthy returned fit as failing. The note is about runs that
        // were not returned, so it is informational.
        (WarningSeverity::Info, WarningCode::MultiStart)
    } else if lower.contains("w_vi_bad_basin") {
        // #1098: VI's final bound-quality check demotes `converged`; keep this
        // distinct from a budget-limited convergence failure so programmatic
        // consumers can choose new starts or a chained initializer.
        (WarningSeverity::Critical, WarningCode::ViBadBasin)
    } else if lower.starts_with("w_mcem_mstep_") {
        // #2718: the IMP / IMPMAP weighted M-step left a parameter at its start, or NLopt
        // failed it, and `converged` is demoted. A token arm ahead of the prose ones: the
        // first message advises "mu-reference", which the `MuReferencing` arm below would
        // claim as `Info`.
        (WarningSeverity::Critical, WarningCode::Convergence)
    } else if lower.contains("w_absorption_twin_declined") {
        // #1008: the analytic absorption model kept no ODE twin. Not an estimation problem —
        // the fit that follows is a pure closed form — but the model has silently lost the
        // reroute, so it is worth its own code rather than the `general` bucket.
        //
        // First in the chain, ahead of *every* prose arm, because this message interpolates
        // the twin parser's own error text: any substring an arm below matches ("condition
        // number", "ill-conditioned", "did not converge", …) could arrive inside that reason
        // and misclassify a decline as a Critical estimation failure. The message also *lists*
        // the flip-flop reroute among the features the model just lost, which is how the
        // `flip-flop regime` arm claimed it during development. An explicit `W_` token beats
        // a prose match, so it is tested before any of them rather than just before the one
        // that happened to collide.
        (WarningSeverity::Warning, WarningCode::AbsorptionTwinDeclined)
    } else if lower.starts_with("w_density_no_covariance") {
        // #2669: the covariance step was skipped by design under a kink or edge density.
        // A token arm ahead of the prose ones, whose "covariance step" arms read failure.
        (WarningSeverity::Warning, WarningCode::CovarianceStep)
    } else if lower.starts_with("w_density_foce_conditional")
        || lower.starts_with("w_density_no_objective")
    {
        // #2669: what a density fit's objective is. Token arm ahead of the prose ones, whose
        // "FOCE" and "objective" wording would claim them.
        (WarningSeverity::Warning, WarningCode::OptimizerConfig)
    } else if lower.starts_with("w_tte_solve_failed") {
        // #2087: a simulated subject's ODE-accumulated event-time solve failed and the
        // subject was censored. Ahead of every prose arm for the reason the arm above gives:
        // the message interpolates the ODE solver's own failure text ("step budget",
        // "non-finite", "stability-limited", "singular Jacobian", …), which prose arms below
        // would claim as an estimation or solver-health problem.
        (WarningSeverity::Warning, WarningCode::Simulation)
    } else if lower.starts_with("w_plan_fd_fallback") {
        // #2786: a compiled plan failed and its subjects took finite differences. Token arm
        // ahead of the prose ones: the message quotes the plan layer's own failure reason.
        (WarningSeverity::Warning, WarningCode::GradientFallback)
    } else if lower.starts_with("w_ode_rhs_") {
        // #2681: which engine runs the `[odes]` RHS. Informational, and a token arm ahead of
        // the prose ones: the message names the construct, and "interpreter" or a function
        // name must not reach an estimation arm.
        (WarningSeverity::Info, WarningCode::OdeRhsRoute)
    } else if lower.contains("w_degenerate_cl_v") {
        // #2104: a non-positive or non-finite CL / V at the final estimates. A token arm ahead
        // of the generic "degenerate" → optimizer-health prose arm, which its wording would
        // otherwise match.
        (WarningSeverity::Warning, WarningCode::DegenerateClearanceOrVolume)
    } else if lower.contains("w_uncertainty_draws_skipped") {
        // #1485: skipped uncertainty draws, one warning per run. A token arm ahead of the
        // prose ones because the message says "flip-flop regime" — the `FlipFlop` arm below
        // would otherwise claim it and lose the count's own category.
        (WarningSeverity::Warning, WarningCode::UncertaintyDrawsSkipped)
    } else if lower.contains("w_simulated_flip_flop") {
        // #1823: simulated individuals whose drawn η crossed into a twin-less transit / IG
        // closed form's flip-flop regime, so their dose-driven contribution came back
        // identically zero (the whole *profile* need not be zero — a baseline or readout
        // layered on after the clamp survives it). Shares
        // `FlipFlop` with the η = 0 reroute note (#776) and the fitted-EBE crossing (#785) —
        // one cause, three phases, told apart by the message. A token arm rather than the
        // `flip-flop regime` prose arm below, because the message interpolates the twin
        // parser's own error text when the twin was built and declined (#1008), and that text
        // can carry a substring a later prose arm claims.
        (WarningSeverity::Warning, WarningCode::FlipFlop)
    } else if lower.contains("w_init_not_representable") {
        // #1307: a declared value the *packer* altered before any box existed —
        // a `1e-10` log floor, or the Fisher-z rail on a free ρ. Matched on its
        // own `W_` token and placed with the other token arms.
        //
        // Ahead of `w_init_outside_bounds` below, and not merely for tidiness:
        // `contains` is a substring test over the whole message, and this one
        // names that sibling token when it explains why the box check stayed
        // silent on the same coordinate. Ordered the other way, the sibling arm
        // would claim this message and report a coordinate that is, by
        // construction, inside its box.
        (WarningSeverity::Warning, WarningCode::InitNotRepresentable)
    } else if lower.contains("w_init_outside_bounds") {
        // #1251: an initial estimate that packs outside its own box and is
        // clamped there before the first objective evaluation. Matched on its
        // `W_` token and placed with the other token arms, ahead of every prose
        // arm — the message names a coordinate and quotes bounds, and the
        // nearest prose arm ("optimizer bound") is a *post-fit* boundary
        // estimate whose category drives `skip_estimate_near_boundary` and
        // `reject_on_boundary`. A near-miss phrasing there would silently drop
        // bootstrap replicates.
        (WarningSeverity::Warning, WarningCode::InitOutsideBounds)
    } else if lower.contains("w_theta_init_outside_bounds") {
        // #2865: the evaluation-only half of `E_THETA_INIT_OUTSIDE_BOUNDS` — a
        // `theta` start outside its own declared range at `maxiter = 0`, clamped
        // and scored at the bound. The same category as the arm above (a start
        // the box moved), through its own arm because neither token contains the
        // other. A token arm for the same reason too: the message quotes a
        // "bound", and the "optimizer bound" prose arm is `BoundaryEstimate`,
        // which would drop bootstrap replicates.
        (WarningSeverity::Warning, WarningCode::InitOutsideBounds)
    } else if lower.contains("w_stalled_at_init") {
        // #997 §2: the fit never left its initial estimates. Matched on its `W_`
        // token and placed with the other token arms, ahead of every prose one.
        // The message quotes the *initial* values of the parameters that did not
        // move, and the prose arms below claim on substrings like "did not
        // converge" and "initial" — but the category here is deliberately not
        // `Convergence`: a stalled fit usually reports `converged = true`, and a
        // consumer branching on `convergence` would read the opposite of what
        // happened.
        (WarningSeverity::Warning, WarningCode::StalledAtInit)
    } else if lower.starts_with("w_lower_optimum_found") {
        // #3366: a refit from the final θ̂/σ̂ with the initial Ω found a lower OFV. A token
        // arm ahead of the prose ones: the message names omega, a correlation and "local
        // optimum", which prose arms could claim. Critical, so the fit's status reads
        // `converged_with_issues`; `converged` itself is not touched.
        (WarningSeverity::Critical, WarningCode::LowerOptimumProbe)
    } else if lower.starts_with("w_lower_optimum_not_found") {
        // #3366: the same probe ran and found nothing lower (or its refit failed, whose
        // interpolated error text is why this is a token arm ahead of the prose ones).
        (WarningSeverity::Info, WarningCode::LowerOptimumProbe)
    } else if lower.contains("w_ebe_start_dependent") {
        // #833: the inner loop has more than one mode at the final estimates. Matched
        // on its `W_` token and placed with the other token arms: the message quotes
        // OFV values and names the EBE-derived diagnostics, and the prose arms below
        // claim on substrings like "shrinkage" (`eta_shrinkage`, whose category drives
        // a different user action entirely) and "converge".
        (WarningSeverity::Warning, WarningCode::EbeStartDependent)
    } else if lower.contains("w_ebe_not_stationary") {
        // #3205: matched on its token, like the arm above, ahead of the prose arms.
        (WarningSeverity::Warning, WarningCode::EbeNotStationary)
    } else if lower.contains("w_cov_analytic_salvage") {
        // #1514: the covariance step assembled the exact analytic R-matrix for most of the
        // population and finite-differenced the terms of the subjects outside its scope.
        // Informational — the information matrix is complete and the estimates and OFV are
        // unchanged — so it shares `CovarianceStep` with the other cost/route notes rather
        // than claiming `CovarianceRegularized`, which asserts the eigenvalue floor fired.
        // Not "nothing changed": the salvaged subjects' terms come off a different estimator,
        // so the standard errors move slightly, which is the reason the note is emitted.
        //
        // Matched on its own `W_` token and placed with the other token arms, ahead of every
        // prose one: the message says "covariance step" and names a subject count, which the
        // `covariance step:` + `parameters` arm far below would otherwise claim only by
        // accident of wording.
        (WarningSeverity::Info, WarningCode::CovarianceStep)
    } else if lower.contains("w_cov_non_stationary_estimate") {
        // #1781: `R` needed an eigenvalue floor at a SAEM / IMP / IMPMAP / VI estimate, which
        // that method never optimised the objective of. Two forms, one token: `S⁻¹` replaced
        // the requested estimator (degraded but present — `CovarianceRegularized`, and *not*
        // `REGULARIZED_PREFIX`, so the #1512 strictness gate on the eigen-floor does not fire
        // on a matrix that was never floored), or `S` was unavailable as well and no SEs were
        // produced. Matched on its token, ahead of the prose arms: both forms say "covariance
        // step" and "not positive definite", which the `CovarianceFailed` prose arm below would
        // otherwise claim for the success form too.
        //
        // #2541 adds a third form: `R` was positive definite and returned, but the gradient
        // says the estimate is not stationary. Nothing was floored or replaced, so it is a
        // warning on the covariance route like `w_cov_quadrature_declined`, not
        // `CovarianceRegularized`. Only the two #1781 forms say "eigenvalue floor".
        if lower.contains("covariance step failed") {
            (WarningSeverity::Critical, WarningCode::CovarianceFailed)
        } else if lower.contains("eigenvalue floor") {
            (WarningSeverity::Warning, WarningCode::CovarianceRegularized)
        } else {
            (WarningSeverity::Warning, WarningCode::CovarianceStep)
        }
    } else if lower.contains("w_cov_quadrature_objective") {
        // #1781: a SAEM / IMP / IMPMAP estimate on a non-Gaussian model had its R and S taken
        // on the quadrature marginal instead of the FOCEI objective. A route note like the
        // salvage one above: the matrix is complete and nothing was floored. Its own token,
        // ahead of the prose arms, because the message says "covariance step" and "FOCEI".
        (WarningSeverity::Info, WarningCode::CovarianceStep)
    } else if lower.contains("w_cov_quadrature_declined") {
        // #1781: the same fit where the quadrature could not be used (mixture, IOV, grid), so
        // the standard errors are the FOCEI objective's curvature at a point that objective
        // need not minimise. Present but unreliable — a warning on the covariance route, not
        // `CovarianceRegularized`, which asserts the eigenvalue floor fired.
        (WarningSeverity::Warning, WarningCode::CovarianceStep)
    } else if lower.contains("w_cov_ode_tolerance_not_tightened") {
        // #520: the covariance step's finite-difference matrices were meant to integrate at the
        // `1e-6` / `1e-8` plateau and ran at the fit's own tolerance instead, because the scope
        // carrying it could not be built. Present but possibly inflated SEs — a warning on the
        // covariance route, not `CovarianceRegularized`, which asserts the eigenvalue floor
        // fired. Its own token, ahead of the prose arms, so `run_covariance` (which replaces
        // `CovarianceStep` warnings) cannot leave a stale copy behind after a clean re-run.
        (WarningSeverity::Warning, WarningCode::CovarianceStep)
    } else if lower.contains("w_cov_nn_penalty") {
        // #1352: what a regularized DCM fit's standard errors are. A route note on the
        // covariance step, so `run_covariance` replaces it with the step it reruns. Info
        // where `R` carries the penalty (`r` / `rsr`: penalized-ML SEs, as asked); Warning
        // under `s`, whose SEs ignore it. Its own token, ahead of the prose arms: the
        // message says "covariance" and "penalized" in words other arms could claim.
        if lower.contains("not represented") {
            (WarningSeverity::Warning, WarningCode::CovarianceStep)
        } else {
            (WarningSeverity::Info, WarningCode::CovarianceStep)
        }
    } else if lower.contains("w_cov_profiled_levels_resolved") {
        // #2419: `run_covariance` reports the profiled levels its step's re-solve moved to. A
        // note on the step, so the next `run_covariance` replaces it with its own. Its own
        // token ahead of the prose arms: the message says "covariance step failed" when the
        // step did, which the `starts_with` arm below would otherwise not see but `contains`
        // arms would.
        (WarningSeverity::Warning, WarningCode::CovarianceStep)
    } else if lower.contains("w_cov_rsr_one_subject_levels") {
        // #2108 review row 3: some θ levels' `rsr` SEs are not usable, the rest are. A note
        // on the step, so `run_covariance` replaces it with the step it reruns. Its own
        // token ahead of the prose arms: the message says "covariance" and "standard error".
        (WarningSeverity::Warning, WarningCode::CovarianceStep)
    } else if lower.contains("w_profile_fd_gradient") {
        // #2405: some subjects' profile-solve level gradients fell back from the adjoint to
        // reconverged differences, in the fit or in the covariance step. A route note — the
        // levels are the same minimum, the solve slower — so `GradientFallback` at `Info`.
        // Its own token ahead of the prose arms: the message says "covariance step" and
        // "finite differences".
        (WarningSeverity::Info, WarningCode::GradientFallback)
    } else if lower.contains("w_ode_solver_escalation_note") {
        // #1080 Part B: the informational half — `ode_method = auto` escalated and the stiff
        // method coped. Its own token, so re-classifying the plain message text recovers the
        // `Info` severity the emitter used rather than promoting a routine note to a warning.
        (WarningSeverity::Info, WarningCode::OdeSolver)
    } else if lower.contains("w_ode_solver_diagnostics") {
        // #1080 Part B: the post-fit solver-statistics pass. Matched on its `W_` token and
        // placed with the other token arm, ahead of the prose ones — the message names
        // methods and quotes counters, and "did not converge" style prose could plausibly be
        // added to it later without anyone remembering this chain exists.
        (WarningSeverity::Warning, WarningCode::OdeSolver)
    } else if lower.contains("w_fd_jacobian_not_tightened") {
        // #2701: a finite-difference `H` at the final estimates ran at the fit's tolerance
        // because the Jacobian's tighter solve could not finish. Its own token, ahead of the
        // prose arms: the message says "finite-difference" and "objective".
        (WarningSeverity::Warning, WarningCode::OdeSolver)
    } else if lower.contains("w_ode_ofv_not_settled")
        || lower.contains("w_ode_ofv_settlement_unchecked")
    {
        // #2994: re-solving at one decade tighter ODE tolerance moved the OFV, or could not be
        // set up. Own tokens, ahead of the prose arms: the messages say "objective" and
        // "non-finite".
        (WarningSeverity::Warning, WarningCode::OdeSolver)
    } else if lower.contains("w_nonfinite_objective") {
        // #1303: the convergence verdict was demoted because the objective at
        // the final estimates is `NaN`, infinite, or the clamped divergence
        // sentinel. Matched on its `W_` token and placed with the other token
        // arms, ahead of every prose arm — the message quotes the offending
        // value and lists candidate causes ("infusion duration", "residual
        // variance", …), any of which a later edit could grow into a phrase a
        // prose arm below claims. Same `(Critical, Convergence)` verdict the
        // prose arm gives, reached deterministically.
        (WarningSeverity::Critical, WarningCode::Convergence)
    } else if lower.contains("w_no_feasible_eval") {
        // #1617: not one of the outer optimizer's trials was feasible — every one was
        // rejected by the EBE convergence guard or returned a non-finite objective — so
        // the verdict was demoted and the estimates reported are the ones the fit started
        // from. Same `(Critical, Convergence)` as the generic non-convergence line it
        // accompanies: a run that never scored the real objective is exactly the case
        // `require_converged` exists to reject.
        //
        // Matched on its `W_` token and placed with the other token arms, ahead of every
        // prose one. The message says "did not converge" nowhere — it says "no OFV was
        // ever minimised" — so the prose `convergence` arm below does **not** claim it,
        // and without this arm it would fall through to the `general` bucket at `Warning`
        // severity. Its non-finite arm also lists the same candidate causes
        // `W_NONFINITE_OBJECTIVE` does ("infusion duration", "residual variance", …),
        // which is prose a later edit could grow into a phrase one of the arms below
        // claims.
        (WarningSeverity::Critical, WarningCode::Convergence)
    } else if lower.contains("w_non_stationary_optimum") {
        // #2785: the covariance step's Newton decrement says an estimate its method minimised
        // is not a stationary point, and the verdict was demoted. `(Critical, Convergence)`
        // like the generic line it accompanies, so `require_converged` and a consumer keyed
        // on `convergence` read the same thing. A token arm ahead of the prose ones: the
        // message names "standard errors" and quotes coordinate labels, which spell
        // whatever the model's θ are called.
        (WarningSeverity::Critical, WarningCode::Convergence)
    } else if lower.contains("w_per_cmt_unmatched") {
        // #1405: a declared per-CMT `[scaling]` / `[error_model]` / `y[CMT=N]` entry
        // that no observation matched. Matched on its `W_` token and placed with the
        // other token arms, ahead of every prose one. Measured on the chain as it
        // stands: no arm claims "scaling" or "error model", so the *current* prose
        // cannot collide — but the message names compartments and offers causes, and
        // the broad `parameters` arm near the end of the chain would claim it the
        // moment anyone reworded it. A token arm makes the position irrelevant.
        //
        // `DataQuality` and not a code of its own, deliberately: the finding is that
        // the *dataset* does not exercise what the model declares, which is the same
        // advice the reader's own `W_CMT_DEFAULTED` / `W_MISSING_DV` family carries,
        // and `ferx-r`'s `ferx_get_warnings()` already has remediation guidance keyed
        // on `data_quality`. That arm serves several unrelated inputs, so a test
        // asserting only the category asserts almost nothing — assert the token.
        (WarningSeverity::Warning, WarningCode::DataQuality)
    } else if lower.contains("w_obs_cmt_unread") || lower.contains("w_obs_cmt_not_predicted") {
        // #3621: the mirror of `w_per_cmt_unmatched` — observations on several
        // compartments predicted by one output, or on a `pk` compartment the closed form
        // does not predict. A token arm for the same reason, and
        // `DataQuality` for the same reason: the advice is about what the dataset holds.
        (WarningSeverity::Warning, WarningCode::DataQuality)
    } else if lower.starts_with("w_covariate_missing") {
        // #2041: a covariate column with no value for some subjects. A token arm
        // ahead of every prose arm, because the message interpolates the
        // covariate's name and the subjects' IDs — strings the *data* spells — so
        // a covariate called `DURBIN` would otherwise be claimed by the
        // Durbin-Watson arm below.
        (WarningSeverity::Warning, WarningCode::DataQuality)
    } else if lower.starts_with("w_zero_dv_magnitude_only") {
        // #2459: DV = 0 rows under a variance that vanishes at f = 0. A token arm ahead of
        // the prose ones: the message says the fit can stop at a wrong optimum "that still
        // reports converged", which a convergence arm must not claim as a Critical failure.
        (WarningSeverity::Warning, WarningCode::DataQuality)
    } else if lower.starts_with("covariance step failed") {
        // #2158: every covariance-step failure reason starts with this prefix (after the
        // chain tag stripped above), and the prefix — not a phrase inside the reason —
        // decides the class. First of the prose arms, because a reason goes on to say why
        // the step failed, in words the arms below claim: the profiled step's "the profile
        // solve did not converge at the estimates" was filed `Convergence` by the arm below,
        // reporting a covariance failure on a converged fit as optimizer non-convergence.
        // After the token arms, which classify their own (`W_COV_NON_STATIONARY_ESTIMATE`'s
        // failure form starts with its token, not with this prefix).
        (WarningSeverity::Critical, WarningCode::CovarianceFailed)
    } else if lower.contains("did not converge")
        || lower.contains("without convergence")
        || lower.contains("no multi-start run converged")
        // #2341: the outer optimizer's own verdicts that demote `converged` without saying
        // "did not converge" — the profiled path's "optimizer stopped without converging
        // (<status>)", and the profiled and BOBYQA verification-leg messages (leg cap, spent
        // budget), which all say the fit "is not reported as converged". Matched on those
        // two phrases rather than a bare "without converging", which the SS-equilibration
        // cycle-cap warning also uses.
        || lower.contains("optimizer stopped without converging")
        || lower.contains("not reported as converged")
    {
        (WarningSeverity::Critical, WarningCode::Convergence)
    } else if lower.contains("covariance step failed")
        || lower.contains("covariance failed")
        || (lower.contains("covariance step") && lower.contains("not positive definite"))
    {
        // "ses not available" intentionally omitted — too broad.
        // The compound check catches format_non_pd_warning ("Covariance step:
        // Hessian is not positive definite") whose prefix differs from "failed:"
        // messages. It must be compound so that "SIR failed: covariance not
        // positive definite" (no "covariance step" token) still routes to "sir".
        (WarningSeverity::Critical, WarningCode::CovarianceFailed)
    } else if lower.contains("covariance step regularized")
        || lower.contains("off-diagonal fd stencil")
    {
        // Regularisation warning and off-diagonal NaN soft warning both indicate a
        // degraded-but-present covariance step result. Severity within the message
        // (minor/moderate/severe, or "over-optimistic") informs guidance.
        (WarningSeverity::Warning, WarningCode::CovarianceRegularized)
    } else if lower.contains("ill-conditioned") || lower.contains("condition number") {
        // Note: "covariance step failed: Hessian has ill-conditioned entries" contains
        // "ill-conditioned" but is caught by "covariance step failed" above (else-if chain).
        // Any future covariance message that contains "ill-conditioned" but NOT "failed:"
        // would land here instead — keep this ordering in mind when adding new messages.
        (WarningSeverity::Critical, WarningCode::ConditionNumber)
    } else if lower.starts_with("w_tte_degenerate") || lower.starts_with("w_rtte_degenerate") {
        // Simulation-time per-subject hazard diagnostics (#762/#763). Must precede the
        // generic "degenerate" → optimizer-health branch below, whose substring these
        // otherwise match — these flag a pathological *simulated subject*, not an
        // estimation/optimizer problem.
        (WarningSeverity::Warning, WarningCode::Simulation)
    } else if lower.contains("w_iov_no_occasions") || lower.contains("w_frem_drawn_eta") {
        // #1955: an IOV model simulated subjects that carry no occasion label at κ = 0.
        // #2245: a FREM model simulated subjects at a drawn covariate η.
        // Simulated subjects handled specially, like the arm above; matched on the token
        // so no prose arm has to stay clear of the wording.
        (WarningSeverity::Warning, WarningCode::Simulation)
    } else if lower.contains("flip-flop regime") {
        // Transit / IG absorption closed form in the flip-flop regime (#776/#785):
        // auto-rerouted to the ODE twin (informational) or, twin-less at a fitted
        // EBE, a silently degenerate subject. Precedes the generic "degenerate"
        // branch so a flip-flop message never misroutes to optimizer-health.
        (WarningSeverity::Warning, WarningCode::FlipFlop)
    } else if lower.contains("trust radius")
        || lower.contains("degenerate")
        || lower.contains("resumed from the best point seen")
        // #2832's adopted rail completion; its not-converged twin says "not reported as
        // converged" and is filed by the convergence arm above first.
        || lower.contains("resumed from just above the guard")
        // #3005's adopted collapse completion, the same shape.
        || lower.contains("re-inflated to the initial value")
    {
        (WarningSeverity::Warning, WarningCode::OptimizerHealth)
    } else if lower.contains("autocorrelation") || lower.contains("durbin") {
        (WarningSeverity::Warning, WarningCode::DwAutocorrelation)
    } else if lower.contains("shapiro") || lower.contains("non-normal") {
        (WarningSeverity::Warning, WarningCode::EtaNormality)
    } else if lower.contains("experimental feature") {
        // Experimental-feature notices (issue #175): SDE and neural-network
        // components emit a runtime warning so results are applied with caution.
        (WarningSeverity::Warning, WarningCode::Experimental)
    } else if lower.contains("m3 bloq")
        || lower.contains("bloq handling")
        || lower.contains("m3 censoring")
        || lower.contains("censoring handling")
    {
        (WarningSeverity::Warning, WarningCode::BloqMethod)
    } else if lower.contains("sir failed")
        || lower.contains("sir requested")
        || lower.starts_with("sir:")
        || lower.starts_with("sir fallback:")
    {
        // The `sir:` / `sir fallback:` prefixes carry the proposal-conditioning
        // diagnostics (#1021) — a rank-deficient or bound-shrunk proposal. They
        // reach this arm because no earlier pattern matches them: the shrinkage
        // message mentions "the covariance step" but not "not positive definite",
        // so the compound covariance arm above does not claim it.
        (WarningSeverity::Warning, WarningCode::Sir)
    } else if lower.contains("ess = 0") || lower.contains("proposal collapse") {
        (WarningSeverity::Warning, WarningCode::ImportanceSampling)
    } else if lower.contains("eps shrinkage") {
        (WarningSeverity::Warning, WarningCode::EpsShrinkage)
    } else if lower.starts_with("eta shrinkage") || lower.contains(" eta shrinkage") {
        // Word-boundary match so "beta shrinkage" (or similar) does not collide.
        (WarningSeverity::Warning, WarningCode::EtaShrinkage)
    } else if lower.contains("internal optimizer parameter guard") {
        // #1118: a runaway hit is an estimate held at an implementation rail —
        // not an interior optimum — and demotes `converged`, so it is Critical.
        // A collapse hit (a component falling to the floor at zero) is usually a
        // modelling decision to make, and stays a plain Warning. Each hit is
        // listed as "... at <side> guard, <verdict>", so the verdict — not the
        // bare side, which an Ω off-diagonal's symmetric rails make ambiguous —
        // survives into the flat message a re-classified (e.g.
        // multi-start-spliced) warning carries.
        if lower.contains("guard, runaway") {
            (WarningSeverity::Critical, WarningCode::ParameterAtRunawayGuard)
        } else {
            (WarningSeverity::Warning, WarningCode::ParameterAtRunawayGuard)
        }
    } else if lower.contains("optimizer bound")
        || lower.starts_with("profiled level(s) on a declared bound")
    {
        // Distinctive phrase; the eps-shrinkage message's "sigma at a bound" is
        // matched earlier and never reaches here. The second is a profiled level
        // the bounded profile solve holds on its block's box (#2112), whose text says
        // "declared bound" because the box is not NLopt's. The covariance step's
        // refusal for the same levels ("Covariance step failed: profiled level(s) … sit on
        // a declared bound") never reaches here: the `covariance step failed` arm above
        // claims it first, by arm order. Anchoring this one at the start is not what keeps
        // it out (#2402 review r2).
        (WarningSeverity::Warning, WarningCode::BoundaryEstimate)
    } else if lower.starts_with("practically unidentifiable") {
        (WarningSeverity::Warning, WarningCode::PracticallyUnidentifiable)
    } else if lower.contains("relative standard error") {
        (WarningSeverity::Warning, WarningCode::InflatedRse)
    } else if lower.contains("highly correlated") {
        (WarningSeverity::Warning, WarningCode::HighCorrelation)
    } else if lower.starts_with("w_addl_missing_ii") || lower.contains("addl > 0 but ii") {
        (WarningSeverity::Warning, WarningCode::DataQuality)
    } else if lower.starts_with("w_iov_occ_missing")
        || lower.contains("missing or unparseable values in iov_column")
    {
        (WarningSeverity::Warning, WarningCode::DataQuality)
    } else if lower.starts_with("w_missing_dv") {
        (WarningSeverity::Warning, WarningCode::DataQuality)
    } else if lower.contains("no dose is applied") {
        // #1443: dose records on a compartment-free model, from
        // `check_model_data_warnings`. `fit()` pushes the message without its
        // `W_` code, so the route is the phrase — placed with the other data-quality
        // arms so ferx-r's remediation table (keyed on the category) finds it.
        (WarningSeverity::Warning, WarningCode::DataQuality)
    } else if lower.starts_with("w_cmt_defaulted") {
        // #1009: rows whose compartment the reader chose because the dataset did
        // not say. Matched on its `W_` token and placed with the other reader
        // arms, ahead of the prose arm below — the message quotes offending cell
        // spellings, so a future edit could grow a phrase a prose arm claims.
        (WarningSeverity::Warning, WarningCode::DataQuality)
    } else if lower.contains("ltbs")
        || lower.contains("non-positive dv")
        || lower.contains("ss=1 dose")
        || lower.contains("ss=1 infusion")
        || lower.contains("evid=3/4")
        || lower.contains("lagtime evaluates")
    {
        (WarningSeverity::Warning, WarningCode::DataQuality)
    } else if lower.contains("not both log-normal")
        // An ETA with no single sign (#3262).
        || lower.contains("enters with both signs")
        || lower.contains("enter with both signs")
        // A log-normal parameter whose η-free factor changes sign (#3274 r1 finding 4).
        || lower.contains("no single parameter sign")
        // The pre-#3249 wording, still in warnings saved by earlier fits.
        || lower.contains("mixed lognormal")
        || lower.contains("mixed log-normal")
    {
        (WarningSeverity::Warning, WarningCode::OmegaStructure)
    } else if lower.contains("hmc is unavailable") {
        // "falls back to" intentionally removed: no emitted message uses that exact
        // phrase. The SAEM HMC message is fully covered by "hmc is unavailable".
        (WarningSeverity::Info, WarningCode::GradientFallback)
    } else if lower.contains("not mu-referenced") {
        (WarningSeverity::Warning, WarningCode::MuReferencing)
    } else if lower.contains("mu-ref") || lower.contains("mu-referencing") {
        (WarningSeverity::Info, WarningCode::MuReferencing)
    } else if lower.contains("global_search disabled") {
        // Runtime failure: CRS2-LM init failed — the optimiser ran without global search.
        (WarningSeverity::Warning, WarningCode::OptimizerConfig)
    } else if lower.contains("global_search") {
        (WarningSeverity::Info, WarningCode::OptimizerConfig)
    } else if lower.contains("multi-start") {
        (WarningSeverity::Info, WarningCode::MultiStart)
    } else if lower.contains("cancelled by user") {
        (WarningSeverity::Info, WarningCode::Cancelled)
    } else if lower.contains("_max_time`") {
        // #2687: the fit stopped on its wall-clock limit, so `converged` is false.
        (WarningSeverity::Warning, WarningCode::Convergence)
    } else if lower.contains("logical cpu(s) available")
        || (lower.contains("rayon_num_threads") && lower.contains("was ignored"))
    {
        // #1811 / #2800: an explicit count oversubscribes the cores, or a set
        // `RAYON_NUM_THREADS` could not be used — the user asked for something the
        // fit did not (or could not usefully) do.
        (WarningSeverity::Warning, WarningCode::Threads)
    } else if lower.contains("thread count overridden") {
        // #1416: a front end's explicit `--threads` beat the model file's
        // `[fit_options] threads`. A Warning, not Info, for the same reason the
        // `--data` override is one — the two inputs disagreed and one was dropped.
        (WarningSeverity::Warning, WarningCode::Threads)
    } else if lower.contains("threads configured") || lower.contains("threads than subjects") {
        (WarningSeverity::Info, WarningCode::Threads)
    } else if lower.contains("n\u{00b2} ofv")
        || lower.contains("n^2 ofv")
        || (lower.contains("parameters") && lower.contains("covariance step:"))
    {
        (WarningSeverity::Info, WarningCode::CovarianceStep)
    } else if lower.contains("has no effect on the objective") {
        // Pre-flight flat-theta guard (#826): a theta with an ≈0 outer gradient at
        // the initial estimate was frozen at its init so the fit could proceed.
        (WarningSeverity::Warning, WarningCode::FlatParameter)
    } else {
        (WarningSeverity::Warning, WarningCode::General)
    };

    WarningEntry { severity, category, message: msg, source_method, details: None }
}

/// The κ̂ of one level of a model with nested levels (#1082 PR4), in
/// [`FitResult::ebe_kappas_by_level`].
///
/// A κ at a level is drawn once per group of it and shared by every record of the
/// group: one study κ for all arms of a study. `groups[i]` lists subject `i`'s groups of
/// this level in the order their first record appears, each with its label path and its
/// κ̂ — the same values [`FitResult::ebe_kappas`] repeats once per cell.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq)]
pub struct LevelKappaEbes {
    /// The level's name (`level STUDY by …`).
    pub level: String,
    /// The data columns of this level's label path, outermost level first, ending with
    /// this level's own column: `["STUDY", "ARM"]` for an arm inside a study. Under
    /// nesting by key a group is named by the whole path, since `ARM = 1` labels an arm
    /// in every study.
    pub columns: Vec<String>,
    /// The kappas that live at this level, in declaration order.
    pub kappa_names: Vec<String>,
    /// Per subject (parallel to [`FitResult::subjects`]), per group of this level.
    pub groups: Vec<Vec<LevelGroupEbe>>,
}

/// One group's κ̂ in a [`LevelKappaEbes`].
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq)]
pub struct LevelGroupEbe {
    /// The group's label in each of [`LevelKappaEbes::columns`].
    pub labels: Vec<f64>,
    /// κ̂ of each of [`LevelKappaEbes::kappa_names`].
    pub kappa: Vec<f64>,
}

/// One estimated `[mixture]` per-class override (`omega(k)` / `sigma(k)`, #977), as listed in
/// [`FitResult::mixture_override_params`] (#2833): what a renderer needs to name its row and
/// read its state. Parallel to [`FitResult::mixture_overrides`] (its value) and
/// [`FitResult::se_mixture_overrides`] (its standard error).
///
/// Not to be confused with [`MixtureClassOverride`], the parsed declaration.
/// `#[non_exhaustive]` so a later field is not a breaking change; ferx builds it, a caller
/// reads it.
#[cfg_attr(not(feature = "test-support"), non_exhaustive)]
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct MixtureOverrideParam {
    /// The override's name, as
    /// [`crate::estimation::parameterization::coordinate_names`] spells it: the base name with a
    /// `_MIX{class}` suffix, e.g. `"ETA_CL_MIX2"`, `"EPS_MIX2"`.
    pub name: String,
    /// [`ParameterKind::Omega`] or [`ParameterKind::Sigma`].
    pub kind: ParameterKind,
    /// The index of the **base** η (Ω diagonal) or σ the override replaces in its class —
    /// the same convention as [`HeldAtBound::index`] for an override entry.
    pub index: usize,
    /// The class, 1-based like the model file, the `_MIX{c}` name and
    /// [`HeldAtBound::class`].
    pub class: usize,
    /// Its row in [`FitResult::covariance_matrix`].
    pub packed_index: usize,
    /// Held by the model: a user `FIX`, or an override an estimator held at its initial
    /// value (SAEM's σ override, #985). Read from the model's packed FIX mask, **not** from
    /// [`FitResult::cov_fixed`], which also marks a coordinate the covariance step held on
    /// the internal guard — that one is listed in [`FitResult::held_at_bound`] instead.
    pub fixed: bool,
}

/// One coordinate the covariance step reports no standard error for (#2797), as listed in
/// [`FitResult::held_at_bound`]: its SE displays as not available, and — when the step held
/// it (it is marked in [`FitResult::cov_fixed`]) — every other SE is conditional on it at
/// its estimate.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct HeldAtBound {
    /// The parameter's name as in the estimate table: `"ETA_KA"`, `"K_ARM"`, `"TVE0"`.
    pub name: String,
    /// The family the parameter is reported under.
    pub kind: ParameterKind,
    /// Its index within that family: into `theta`, the Ω diagonal, `sigma`, or the κ
    /// (Ω_IOV) diagonal. For a `[mixture]` per-class override (`class` is `Some`), the
    /// index of the **base** η or σ the override replaces in that class.
    pub index: usize,
    /// Its row in [`FitResult::covariance_matrix`] and [`FitResult::cov_fixed`].
    pub packed_index: usize,
    /// Why it is held.
    pub reason: HeldReason,
    /// `Some(c)` when the entry is a `[mixture]` per-class override — `omega(c)` or
    /// `sigma(c)`, 1-based like the model file, the `_MIX{c}` name and NONMEM's `MIXNUM`
    /// (#2809). The entry is then the override, **not** the base parameter that `kind` and
    /// `index` name: a consumer matching entries to the base estimate table by
    /// `(kind, index)` must skip it. `None` for a base parameter, and absent from the
    /// serialised form, so a bundle with no override entry is byte-unchanged; a reader
    /// that predates the field drops it and would read the override as the base.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<usize>,
}

/// Why a coordinate is in [`FitResult::held_at_bound`].
#[non_exhaustive]
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HeldReason {
    /// A profiled level the bounded profile solve ended on its block's declared box
    /// (#2112); [`FitResult::profiled_levels_at_bound`] lists the same levels.
    ProfiledBound,
    /// A free coordinate collapsed onto ferx's internal lower guard (#2797): an Ω or κ
    /// diagonal or a σ at the floor of its log packing, or a θ on the internal 1e-10 floor
    /// that replaces an undeclared lower bound. The same coordinates the
    /// `parameter_at_runaway_guard` warning calls a collapse.
    CollapsedAtGuard,
    /// A reason this build does not know (#2817): read from a `.fitrx` bundle or
    /// `FitResult` JSON written by a later ferx that added one. ferx never produces it.
    /// The entry still counts as held, so its SE displays as not available; it is
    /// neither a profiled bound nor a guard collapse, so nothing that acts on either
    /// treats it as one. Written back as `"unknown"` — the original token is not kept.
    #[serde(other)]
    Unknown,
}

/// Reads a `held_at_bound` list leniently (#2817): an entry whose `kind` this build does
/// not know (a parameter family a later ferx added) is dropped instead of failing the
/// whole `.fitrx` bundle or `FitResult` JSON. Nothing could use such an entry: there is
/// no family to display its SE under, and a build that cannot pack the family cannot
/// draw from or hold it. An unknown `reason` is not dropped. It reads as
/// [`HeldReason::Unknown`] and stays held. `ParameterKind` itself is left strict, since
/// priors and every per-family `match` read it.
pub fn held_at_bound_lenient<'de, D>(d: D) -> Result<Vec<HeldAtBound>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(serde::Deserialize)]
    enum KindRead {
        Theta,
        Omega,
        Sigma,
        Kappa,
        #[serde(other)]
        Unknown,
    }
    #[derive(serde::Deserialize)]
    struct HeldRead {
        name: String,
        kind: KindRead,
        index: usize,
        packed_index: usize,
        reason: HeldReason,
        // #2809: the `[mixture]` class must survive this read, or an override entry
        // loads as its base parameter.
        #[serde(default)]
        class: Option<usize>,
    }
    let rows: Vec<HeldRead> = serde::Deserialize::deserialize(d)?;
    Ok(rows
        .into_iter()
        .filter_map(|h| {
            let kind = match h.kind {
                KindRead::Theta => ParameterKind::Theta,
                KindRead::Omega => ParameterKind::Omega,
                KindRead::Sigma => ParameterKind::Sigma,
                KindRead::Kappa => ParameterKind::Kappa,
                KindRead::Unknown => return None,
            };
            Some(HeldAtBound {
                name: h.name,
                kind,
                index: h.index,
                packed_index: h.packed_index,
                reason: h.reason,
                class: h.class,
            })
        })
        .collect())
}

impl HeldReason {
    /// The snake_case token the YAML and `.fitrx` outputs write.
    pub fn as_str(self) -> &'static str {
        match self {
            HeldReason::ProfiledBound => "profiled_bound",
            HeldReason::CollapsedAtGuard => "collapsed_at_guard",
            HeldReason::Unknown => "unknown",
        }
    }
}

/// Full fit result
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
pub struct FitResult {
    /// Final method in the chain (same as `method_chain.last()`).
    pub method: EstimationMethod,
    /// Full sequence of methods executed, in order. Always has at least one entry.
    pub method_chain: Vec<EstimationMethod>,
    pub converged: bool,
    /// The objective that was minimised. Equal to `ofv_data + ofv_prior`, so for
    /// a model with no `prior(...)` declarations (#254) it is the plain −2 log L
    /// it has always been.
    pub ofv: f64,
    /// The data half of [`Self::ofv`] — the −2 log L with no prior penalty.
    ///
    /// This is what [`Self::aic`] and [`Self::bic`] are computed from, and what
    /// should be compared against an unpriored fit of the same model.
    ///
    /// Required on read (#3420): defaulting a missing key to `0.0` would make
    /// `crate::model_selection::bic` return its penalty alone. Every ferx writer
    /// emits it, and no reader accepts a file that predates it.
    pub ofv_data: f64,
    /// The prior half of [`Self::ofv`]: `Σ ((x̂ − m)/s)²` over the priored
    /// coordinates (#254). Exactly `0.0` when no prior is declared.
    ///
    /// Normalisation constants are omitted here just as they are on the data
    /// side (ferx's −2 log L drops `N·log(2π)`), so this is not absolutely
    /// comparable to a NONMEM `$PRIOR` objective — compare ΔOFV against a null
    /// twin instead.
    #[serde(default)]
    pub ofv_prior: f64,
    /// Per-parameter prior report (#254): where the prior sat, where the
    /// estimate landed, and how far apart they are in prior SDs. Empty when no
    /// prior is declared.
    ///
    /// When this is non-empty the standard errors in `se_*` are the curvature of
    /// the **penalized** objective — MAP / penalized-ML SEs, not posterior SDs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prior_summary: Vec<PriorSummary>,
    /// `ofv_data + 2k`, or `None` when the reported objective is not a likelihood: a SAEM
    /// fit under `saem_ofv = saem` (NONMEM's SAEMOBJ, #2973). Set `saem_ofv = imp`
    /// (or `agq` / `focei`) for a value. Also `None` when the value is not finite (an
    /// estimator with no objective, such as a VI fit under `vi_final_ofv = none`).
    pub aic: Option<f64>,
    /// `ofv_data + k·ln(n)`; `None` whenever [`Self::aic`] is, and also for a fit with no
    /// records to count (`n = 0`).
    pub bic: Option<f64>,
    pub theta: Vec<f64>,
    pub theta_names: Vec<String>,
    /// Names of the random effects (etas), parallel to the omega diagonal.
    pub eta_names: Vec<String>,
    #[serde(with = "crate::serde_nalgebra::dmatrix")]
    pub omega: DMatrix<f64>,
    pub sigma: Vec<f64>,
    /// Names of the sigma parameters, parallel to `sigma`.
    pub sigma_names: Vec<String>,
    /// Residual-error correlations in force for this fit.
    ///
    /// A plain `block_sigma` estimates these alongside theta/omega/sigma (#847);
    /// a `block_sigma ... FIX` block holds them at the declared value — exactly,
    /// at any `|rho| < 1`, which before #1307 was true only below `0.995_055`
    /// (see [`ResidualCorrelation`]) — see `residual_correlation_fixed`.
    /// Together with `sigma`, they make the fitted residual covariance
    /// reconstructible as `rho * sigma[i] * sigma[j]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub residual_correlations: Vec<ResidualCorrelation>,
    /// FIX flags parallel to `residual_correlations` (#847). Empty for a fit
    /// loaded from a pre-#847 artifact, where every correlation was fixed by
    /// construction; readers should treat a missing entry as `true` only when
    /// `residual_correlations` predates this field.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub residual_correlation_fixed: Vec<bool>,
    /// Residual error model (additive, proportional, combined).
    ///
    /// For multi-endpoint (per-CMT) models this is only the *representative*
    /// endpoint's error model; it does not describe the other endpoints.
    /// `sigma_types` (parallel to `sigma`/`sigma_names`) carries the correct
    /// per-sigma classification and should be preferred by consumers that need
    /// to distinguish endpoints.
    pub error_model: ErrorModel,
    #[serde(with = "crate::serde_nalgebra::option_dmatrix")]
    pub covariance_matrix: Option<DMatrix<f64>>,
    pub se_theta: Option<Vec<f64>>,
    /// Standard errors for omega elements.
    ///
    /// - **Diagonal omega**: length = n_eta, one SE per variance.
    /// - **Block omega**: length = n_eta·(n_eta+1)/2, column-major lower
    ///   triangle (same layout as the packed Cholesky). Use
    ///   [`omega_se_at`] to index by (i, j).
    pub se_omega: Option<Vec<f64>>,
    pub se_sigma: Option<Vec<f64>>,
    /// Standard errors for the estimated `block_sigma` correlations (#847), on
    /// the natural ρ scale, parallel to `residual_correlations`. `0.0` for a
    /// `FIX`ed entry, matching how the other `se_*` vectors report a pinned
    /// coordinate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub se_residual_correlations: Option<Vec<f64>>,
    /// FIX flags carried through from the model so the output layer can
    /// render `FIXED` for SE columns rather than the (meaningless) zero
    /// they acquire from the reduced-Hessian covariance step.
    pub theta_fixed: Vec<bool>,
    pub omega_fixed: Vec<bool>,
    pub sigma_fixed: Vec<bool>,
    /// Per-eta SD-init flag (parallel to the omega diagonal): `true` when the
    /// initial value was written as `omega NAME ~ X (sd)`. Lets downstream
    /// printers annotate the estimate with `[initial specified as SD]`.
    /// Always `false` for block-omega entries.
    pub omega_init_as_sd: Vec<bool>,
    /// Per-sigma SD-init flag (parallel to `sigma`): `true` when the initial
    /// value was written as `sigma NAME ~ X (sd)`, `false` for the variance
    /// default.
    pub sigma_init_as_sd: Vec<bool>,
    pub subjects: Vec<SubjectResult>,
    /// Every record the fit scored, Gaussian and non-Gaussian alike
    /// ([`Population::n_scored_records`]): the `n` of the BIC (#3232).
    pub n_obs: usize,
    pub n_subjects: usize,
    pub n_parameters: usize,
    pub n_iterations: usize,
    pub interaction: bool,
    pub warnings: Vec<String>,
    /// Structured counterpart to `warnings` — same entries with severity and category metadata.
    pub warnings_structured: Vec<WarningEntry>,
    // SIR results (optional)
    pub sir_ci_theta: Option<Vec<(f64, f64)>>,
    pub sir_ci_omega: Option<Vec<(f64, f64)>>,
    pub sir_ci_sigma: Option<Vec<(f64, f64)>>,
    /// SIR 95% CI for each IOV kappa variance (the `omega_iov` diagonal, in
    /// `kappa_names` order) — the counterpart of `sir_ci_omega` for the
    /// between-occasion / between-arm block (#1705). `None` when SIR did not
    /// run or the model declares no kappa; absent in `.fitrx` bundles written
    /// before #1705, which load as `None`.
    #[serde(default)]
    pub sir_ci_kappa: Option<Vec<(f64, f64)>>,
    pub sir_ess: Option<f64>,
    /// Resampled packed parameter vectors retained from the SIR step, available
    /// when `FitOptions.sir_keep_samples = true`. Each `Vec<f64>` is a draw in
    /// the packed parameter space — same layout as `pack_params`; column `k` is
    /// described by `sir_resamples_columns[k]`.
    /// Consumed by `simulate_with_uncertainty()` with `UncertaintyMethod::Sir`.
    pub sir_resamples_packed: Option<Vec<Vec<f64>>>,
    /// One descriptor per column of `sir_resamples_packed` — name, block and
    /// packing kind, in pack order (#1863) — so a reader can back-transform each
    /// column with [`PackingKind::unpack`](crate::estimation::parameterization::PackingKind::unpack)
    /// instead of rebuilding the packing rule from the model file. Set whenever
    /// `sir_resamples_packed` is by a SIR run; `None` in `.fitrx` bundles written
    /// before #1863.
    #[serde(default)]
    pub sir_resamples_columns: Option<Vec<crate::estimation::parameterization::PackedColumn>>,
    /// The per-draw SIR record (#3540): every proposal draw, its ΔOFV, proposal
    /// density, Jacobian, log-weight and outcome, and the resampling order — what a
    /// delta-OFV or resampling-proportion diagnostic is drawn from. `Some` whenever
    /// SIR ran with `FitOptions.sir_keep_diagnostics = true` (the default); absent in `.fitrx`
    /// bundles written before #3540. See [`SirDiagnostics`](crate::estimation::sir_settings::SirDiagnostics).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sir_diagnostics: Option<crate::estimation::sir_settings::SirDiagnostics>,
    /// Importance-sampling marginal log-likelihood result. `Some` when an
    /// `Imp` stage ran in the method chain (`method = [..., imp]`). The
    /// `−2 log L_IS` value is lower-bias than the FOCE/Laplace `ofv` for
    /// sparsely-sampled subjects and is the preferred quantity for AIC/BIC
    /// model comparison in those settings. See [`ImportanceSamplingResult`].
    pub importance_sampling: Option<ImportanceSamplingResult>,
    /// `Some` when `ofv` of a SAEM fit is NONMEM's SAEM objective or the importance-sampled /
    /// quadrature `−2 log L` (`saem_ofv`, default `saem`, #2973) rather than the FOCE/Laplace objective, which it
    /// then carries as [`SaemObjective::foce_ofv`]. `None` for every other fit and for
    /// `saem_ofv = focei`.
    #[serde(default)]
    pub saem_objective: Option<SaemObjective>,
    /// `ofv` (and so AIC/BIC) is the importance-sampling marginal `−2 log L`
    /// ([`Self::importance_sampling`]) rather than the final Laplace pass of an IMP / IMPMAP
    /// fit (#2669): a `density` kind with a kink or an edge has no valid Laplace objective.
    #[serde(default)]
    pub ofv_is_importance_sampling: bool,
    /// Per θ that is an individual parameter's typical value, which summary of it the θ is
    /// (#2669): printed on its row and written to the YAML as `typical_value_of`. Empty for
    /// a θ that is no single parameter's typical value, and for a fit saved before it.
    #[serde(default)]
    pub typical_values: Vec<TypicalValue>,
    /// Per BSV ETA with a reported distribution, the 95% interval of each of its effect's
    /// 5th, 50th and 95th percentiles (`[[lo, hi]; 3]`), by simulation from the covariance
    /// step's matrix (#2669): 500 asymptotic draws of the parameters, the exact
    /// percentiles at each. Empty without a covariance matrix; `None` for a Gaussian ETA.
    #[serde(default)]
    pub eta_effect_quantile_ci: Vec<Option<[[f64; 2]; 3]>>,
    /// Per-iteration IMPMAP parameter trace, analogous to NONMEM `.ext` file
    /// output. `Some` when the final estimating stage was IMPMAP.
    pub impmap_trace: Option<ImpmapTrace>,
    /// Full MCMC Bayesian result. `Some` when `method = bayes` was run;
    /// carries posterior summaries + convergence diagnostics. See [`BayesResult`].
    pub bayes: Option<BayesResult>,
    /// Variational-inference result. `Some` when `method = vi` was run; carries
    /// the ELBO (which is **not** an OFV — see [`ViResult`]) and the per-subject
    /// variational posteriors.
    pub vi: Option<ViResult>,
    // IOV results (present when kappa declarations exist in the model)
    #[serde(with = "crate::serde_nalgebra::option_dmatrix")]
    pub omega_iov: Option<DMatrix<f64>>,
    pub kappa_names: Vec<String>,
    pub kappa_fixed: Vec<bool>,
    /// Per-kappa SD-init flag (parallel to the `omega_iov` diagonal). Same
    /// semantics as `omega_init_as_sd` — `true` when the user wrote
    /// `kappa NAME ~ X (sd)`. Always `false` for block_kappa entries.
    pub kappa_init_as_sd: Vec<bool>,
    /// Per-kappa sample-size weight source text (parallel to `kappa_names`,
    /// #1031): `Some("NARM")` for `kappa K ~ γ² weight = NARM`. Empty for a
    /// model with no weighted kappa, so an existing fit YAML is byte-identical.
    ///
    /// The estimate reported for a weighted kappa is the *unweighted* γ² — the
    /// quantity a published MBMA reports — and the arm's effective SD is
    /// `γ/√W`; see `kappa_weight_typical` for the arm size that goes with it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kappa_weights: Vec<Option<String>>,
    /// Median weight over this dataset's subject-occasions, parallel to
    /// `kappa_weights` (#1031). `Some(200.0)` next to `weight = NARM` means the
    /// median arm carried 200 subjects, so the effective between-arm SD there is
    /// `γ/√200` — the number a reader needs to judge a γ that looks alarming
    /// undivided. `None` when that kappa has no weight.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kappa_weight_typical: Vec<Option<f64>>,
    pub se_kappa: Option<Vec<f64>>,
    /// Pooled kappa shrinkage: one value per kappa parameter, averaged over the
    /// subject-occasion pairs an observation informs — an occasion group no observation
    /// can read (κ̂ = 0, the prior mode) is left out (#1911). Empty when `n_kappa == 0`.
    pub shrinkage_kappa: Vec<f64>,
    /// Per-occasion kappa shrinkage: `shrinkage_kappa_by_occ[occ_idx][kappa_idx]`.
    /// `occ_idx` is the 0-based position within each subject's own occasion list
    /// (order in which distinct OCC values first appear in that subject's rows),
    /// **not** the raw OCC column value.  For unbalanced designs where subjects
    /// have different OCC sequences, a given `occ_idx` may map to different OCC
    /// values across subjects — use `shrinkage_kappa` (pooled) in that case.
    /// Only informed groups enter a slot; one fewer than two subjects inform is `NaN`.
    /// Empty when `n_kappa == 0` or only one occasion is present.
    pub shrinkage_kappa_by_occ: Vec<Vec<f64>>,
    /// Per-subject, per-occasion kappa EBEs.
    /// `ebe_kappas[i][k]` is the kappa vector for subject i, occasion k.
    /// Outer vec is empty when `n_kappa == 0`.
    ///
    /// Under nested levels (#1082) `k` is the occasion **cell** — one combination of
    /// labels, one arm of one study — and the vector is the κ that cell reads, so a
    /// study κ̂ appears once per arm. [`Self::ebe_kappas_by_level`] holds each κ̂ once,
    /// per group of its own level.
    #[serde(with = "crate::serde_nalgebra::vec_vec_dvector")]
    pub ebe_kappas: Vec<Vec<DVector<f64>>>,
    /// The occasion label each κ̂ belongs to, parallel to [`Self::ebe_kappas`]:
    /// `ebe_kappa_occasions[i][k]` is the label (the occasion column's value, or the label
    /// `iov_occasion` derived) of `ebe_kappas[i][k]` (#3424). The order is the fitted
    /// subject's occasion groups: occasions with observations in first-seen order, then
    /// dose-only, pk-only and reset occasions. A subject whose κ̂ is empty has no labels.
    ///
    /// Empty when `n_kappa == 0`, and for a fit read from a `.fitrx` written before the
    /// labels were bundled. Under nested levels (#1082) a label names an occasion cell.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ebe_kappa_occasions: Vec<Vec<u32>>,
    /// The level each kappa lives at, parallel to `kappa_names`, for a model with
    /// nested levels (#1082): `kappa K_ST … at STUDY` gives `"STUDY"`. Empty for every
    /// other model, including a single `level` (today's IOV), so their output is
    /// unchanged. The KAPPA rows print it as `at STUDY`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kappa_levels: Vec<String>,
    /// The κ̂ of a model with nested levels, one entry per level, outermost first
    /// (#1082 PR4): each group's κ̂ once, with the labels that name the group. Empty
    /// for every other model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ebe_kappas_by_level: Vec<LevelKappaEbes>,
    /// Estimated OFV evaluations saved by the SAEM mu-ref gradient step M-step.
    /// Non-None only when method=saem and mu_referencing=true.
    pub saem_mu_ref_m_step_evals_saved: Option<u64>,
    /// Number of subjects that used HMC at least once during the SAEM E-step.
    /// `None` when `n_leapfrog = 0` (MH-only) or for non-SAEM methods.
    pub saem_n_subjects_hmc: Option<usize>,
    /// Combined (primary block + componentwise) Metropolis-Hastings acceptance
    /// over the trailing post-burn-in SAEM iterations — the exact quantity the
    /// acceptance diagnostic in `FitResult::warnings` reports on, exposed so a
    /// caller can check E-step mixing without parsing a message. `None` for
    /// non-SAEM methods and for a run that made no post-burn-in proposal.
    ///
    /// Compare it against the target the same warning quotes: roughly 0.40 for
    /// the block kernel and 0.44 for the componentwise sweep, proposal-weighted
    /// across whichever ran (issue #1444).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saem_mh_accept_tail: Option<f64>,
    /// Exploration-phase length SAEM actually ran (fixed `n_exploration`, or the
    /// iteration the automatic stop chose). `None` for non-SAEM methods.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saem_n_exploration_used: Option<usize>,
    /// How the gradient E-step kernel ran (`saem_kernel = hmc | nuts`); `None` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saem_gradient_kernel: Option<SaemGradientKernelStats>,
    /// The SAEM E-step's kernels as they ran, per chain per iteration (`hmc 1, imh 1`): the
    /// `saem_kernel` preset with the `isample_*` counts the caller set. `None` for non-SAEM
    /// methods and the legacy `rw` / `imh` kernels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saem_kernels: Option<String>,
    /// The numerical θ/σ M-step optimizer a SAEM, IMP or IMPMAP fit actually ran
    /// (`newton`, `bobyqa` or `lbfgs`): what `[fit_options] mstep_optimizer = auto`
    /// (the default) resolved to for this model. `None` for other methods and where no
    /// numerical solve runs: `mstep_solver = score_sa` replaces it, and a single free
    /// additive/proportional σ with every free θ mu-referenced is updated in closed form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mstep_optimizer_used: Option<String>,
    /// Gradient method used in the inner (per-subject EBE) BFGS loop.
    pub gradient_method_inner: String,
    /// Gradient method used in the outer (population parameter) optimizer.
    pub gradient_method_outer: String,
    /// True when the model uses ODE integration; false for analytical PK.
    pub uses_ode_solver: bool,
    /// True when the `[odes]` system was certified linear and propagated exactly by the matrix
    /// exponential instead of integrated (#852) — `ode_method = auto` on a qualifying model,
    /// or `ode_method = linear`. False for an analytical model, a nonlinear system, or a
    /// linear one whose `ode_method` names an integrator. Also false when the propagator
    /// declined any segment of the prediction pass at the final estimates
    /// ([`OdeSolverStats::linear_declined_segments`](crate::ode::OdeSolverStats)), since those
    /// segments were integrated.
    ///
    /// `#[serde(default)]`: a fit JSON written before #852 has no such key, and reads back as
    /// `false` — the route those fits did run on.
    #[serde(default)]
    pub ode_linear_exact: bool,
    /// True when the model has a `[diffusion]` block (SDE / EKF likelihood).
    pub uses_sde: bool,
    /// Number of Rayon worker threads used during this fit.
    pub n_threads_used: usize,
    /// NLopt algorithms requested but not available in this platform build.
    pub nlopt_missing_algorithms: Vec<String>,
    /// Estimated OFV evaluations for the covariance step's `R` matrix on the
    /// finite-difference route (`2·n_params²`), set when `run_covariance_step =
    /// true`, `n_parameters > 30`, the step's estimator reads `R` — never under
    /// `covariance_method = s`, which builds no `R` (#1803) — and `R` is not
    /// expected on the analytic assembly (`analytic_cov_hessian`) for every
    /// subject, which evaluates none of them (#2054). When only a minority of
    /// subjects falls outside the analytic scope, the count is the same
    /// `2·n_params²` but each evaluation covers just those subjects (#1514). A
    /// prediction made before the fit: a subject can still bail out of the
    /// analytic assembly at run time.
    pub covariance_n_evals_estimated: Option<usize>,
    /// Path to the per-iteration optimizer trace CSV, present when
    /// `FitOptions::optimizer_trace = true`.
    pub trace_path: Option<String>,
    /// The text of that trace file, read when the fit finished. The file is a
    /// temporary one, so this is what `.fitrx` carries (as `trace.csv`) and what
    /// outlives it; `None` when no trace was asked for or the file could not be read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace_csv: Option<String>,
    /// Number of outer iterations in which at least one subject had an
    /// unconverged EBE.  Always `0` for SAEM (which uses MH sampling). An evaluation whose
    /// inner pass stopped once the EBE guard's rejection was certain (#2709) always counts
    /// here. The full pass would instead have counted as a non-finite objective if its OFV
    /// was non-finite and only the unconverged fraction tripped the guard. The evaluation is
    /// rejected with the same penalty either way.
    pub ebe_convergence_warnings: u32,
    /// Worst-case number of unconverged subjects in a single outer iteration. An evaluation
    /// whose inner pass stopped once the EBE guard's rejection was certain (#2709) counts the
    /// subjects it solved, so its count is a lower bound; a run with no feasible evaluation
    /// never stops one.
    pub max_unconverged_subjects: u32,
    /// How many times, summed over every inner loop (not a count of distinct subjects), an
    /// inner solve returned a fallback's point (`EbeResult::used_fallback`): the recovery
    /// after the primary search failed its certificate, or the runaway-EBE guard's. A solve
    /// whose fallback point a multi-start candidate then replaced is not counted (#2589), nor
    /// a subject an inner pass left unsolved once the EBE guard's rejection was certain (#2709).
    /// Counted only by the outer loop under an NLopt optimizer (`auto`, `bobyqa`, `slsqp`,
    /// `mma`, and `nlopt_lbfgs` with its model-file aliases `lbfgs` / `bfgs`), for FOCE,
    /// FOCEI, Laplace and AGQ alike; by a fit with a `profile`d level block; and by Bayes'
    /// posterior-mean inner loop. Every other path reports `0` without counting, e.g.
    /// `optimizer = trust_region`, SAEM, `gn` and `gn_hybrid` (whose FOCEI polish does not
    /// carry its count over), VI, IMP / IMPMAP, an evaluation-only stage, and the built-in
    /// optimizer a Rust caller reaches with [`Optimizer::Bfgs`] / [`Optimizer::Lbfgs`].
    pub total_ebe_fallbacks: u32,
    /// Under `inner_optimizer = nelder_mead`: how many times, summed over every inner loop
    /// like `total_ebe_fallbacks` (not a count of distinct subjects), a subject's Nelder–Mead
    /// stop was not a mode and the stationarity certificate moved it there with the gradient.
    /// The primary search's moved point is not a fallback. Always `0` under every other
    /// `inner_optimizer`, and counted only on the paths that count `total_ebe_fallbacks`
    /// (#2571). A subject an inner pass left unsolved once the EBE guard's rejection was
    /// certain (#2709) is not counted.
    pub total_ebe_nm_polished: u32,
    /// Outcome of the post-estimation covariance step.
    pub covariance_status: CovarianceStatus,
    /// Which estimator produced `covariance_matrix`, the standard errors,
    /// `cov_eigenvalues` and `cov_condition_number` — `R⁻¹`, `S⁻¹` or the
    /// `R⁻¹SR⁻¹` sandwich (#1382).
    ///
    /// **Not a copy of [`FitOptions::covariance_method`].** Above
    /// [`COV_HESSIAN_MAX_DIM`] free parameters a *defaulted* `r` off the analytic
    /// R-matrix is routed onto the cross-product (#1064), so the estimator that ran is not always the
    /// one that was asked for; this field is the one that ran, carried up from
    /// the covariance step rather than re-derived.
    ///
    /// `Some` exactly when `covariance_matrix` is `Some`. A step that was not
    /// requested, was skipped, failed, or fell back to SIR produces no matrix
    /// and therefore no label — there is nothing for an estimator name to
    /// describe. The numbers this labels are not comparable across estimators:
    /// the same fit was measured at condition number 1.42e8 under the sandwich
    /// and 3.68e5 under `s`, and both are correct for their estimator.
    #[serde(default)]
    pub covariance_method: Option<CovarianceMethod>,
    /// ETA shrinkage per random effect: `1 - SD(eta_hat_k) / sqrt(omega_kk)`.
    /// `NaN` when `omega_kk` is zero. Computed from the conditional **mode**
    /// (EBE); for the distribution-based counterpart see
    /// `cond_dist.shrinkage`.
    pub shrinkage_eta: Vec<f64>,
    /// Per-subject conditional distribution of the random effects from the
    /// opt-in SAEM conditional-distribution pass. `Some` only when
    /// `method = saem` and `saem_conddist = true`; `None` otherwise (#257).
    pub cond_dist: Option<CondDist>,
    /// EPS shrinkage: `1 - SD(IWRES)`.  `NaN` when fewer than 2 valid residuals.
    pub shrinkage_eps: f64,
    /// Pooled lag-1 Pearson correlation of IWRES across subjects.
    /// `NaN` when no series has ≥ 2 valid IWRES values (a series is a subject's
    /// rows, split at its `correlation … by` blocks and its occasions where these
    /// are parallel; blocks and occasions that run in time stay one series).
    pub iwres_lag1_r: f64,
    /// Pooled Durbin-Watson statistic for IWRES within subjects.
    /// 2.0 = no autocorrelation; < 1.5 = positive; > 2.5 = negative.
    /// `NaN` when no series has ≥ 2 valid IWRES values, as for `iwres_lag1_r`.
    pub dw_statistic: f64,
    /// Wall-clock time for the complete fit in seconds.
    pub wall_time_secs: f64,
    /// Wall-clock time spent converging each stage of `method_chain`, parallel
    /// to it, in seconds. Excludes the covariance step (see
    /// `covariance_wall_time_secs`), which only ever runs on the last
    /// estimating stage (#615).
    pub method_wall_times_secs: Vec<f64>,
    /// Wall-clock time spent on the post-estimation covariance step (FD
    /// Hessian / SIR-fallback proposal construction), in seconds. `0.0` when
    /// the covariance step was not run (#713).
    pub covariance_wall_time_secs: f64,
    /// Wall-clock time spent on the post-fit OFV tolerance check (`W_ODE_OFV_NOT_SETTLED`,
    /// #2994), in seconds: two inner-loop passes over every subject, one a decade tighter.
    /// `0.0` when it did not run (no ODE integration, `ode_ofv_check = false`, or out of scope)
    /// and for a fit restored from a `.fitrx` bundle (#3157).
    #[serde(default)]
    pub ofv_settlement_wall_time_secs: f64,
    /// Wall-clock time spent building the per-subject results (IPRED, PRED, the CWRES
    /// linearisation) after the estimates, in seconds. `0.0` for a fit restored from a `.fitrx`
    /// bundle (#3157).
    #[serde(default)]
    pub subject_results_wall_time_secs: f64,
    /// Model name (from the `.ferx` file or "Unnamed").
    pub model_name: String,
    /// ferx-core library version (from Cargo.toml at compile time).
    pub ferx_version: String,
    /// OS/arch/Docker/username snapshot of the machine the fit ran on (#704).
    pub environment: crate::environment::EnvironmentInfo,
    /// Per-ETA transformation metadata (see `EtaParamInfo`). Used by the R
    /// layer to pick the correct CI / CV% formula for each random effect.
    pub eta_param_info: Vec<EtaParamInfo>,
    /// Scale of each IOV kappa, parallel to `kappa_names` (see
    /// `CompiledModel::kappa_param_types`, #1643). Picks CV% (log-normal) vs
    /// SD (additive, logit) for the KAPPA rows. Empty on a hand-built result;
    /// consumers then fall back to the log-normal CV%.
    pub kappa_param_types: Vec<EtaParamType>,
    /// What each IOV kappa follows when it carries a `density` (#1716), parallel to
    /// `kappa_names` (`CompiledModel::kappa_distributions`): the KAPPA rows' distribution
    /// notes. Empty on a result from before it.
    #[serde(default)]
    pub kappa_distributions: Vec<Option<EtaDistribution>>,
    /// The data-derived bindings the fitted model was compiled from (#1621):
    /// each θ level block's observed levels and contrast, and the covariate
    /// statistics behind symbolic `[covariate_model]` centres. Rebuilding the
    /// fitted model on other data — a design for `simulate`, a reloaded
    /// `.fitrx` — needs exactly these, not ones re-resolved from that data.
    /// Empty for a model with no data-derived binding; omitted from JSON when empty.
    #[serde(default, skip_serializing_if = "crate::parser::model_parser::DataBindings::is_empty")]
    pub data_bindings: crate::parser::model_parser::DataBindings,
    /// Per-theta transformation (Identity / Log / Logit), parallel to `theta`.
    /// Tells the R layer whether a theta must be back-transformed before display.
    pub theta_transform: Vec<ThetaTransform>,
    /// Declared lower bound of each θ, parallel to `theta` (`-inf` when
    /// unbounded). Empty when unknown (a hand-built result or older JSON).
    /// Saved in `.fitrx` bundles (#3236).
    #[serde(default)]
    pub theta_lower: Vec<f64>,
    /// Per-sigma type (Proportional / Additive), parallel to `sigma`.
    pub sigma_types: Vec<SigmaType>,
    /// Per-sigma: `true` for an SD on the log scale under log-transform-both-sides
    /// (an additive σ, a `log_combined` PROP), parallel to `sigma`. Its CV% is
    /// `√(exp(σ²) − 1)·100`, not `σ·100` (#3236). Empty when unknown (a hand-built
    /// result or older JSON), read as natural scale.
    #[serde(default)]
    pub sigma_log_scale: Vec<bool>,
    /// Per-sigma: `true` when a `weight =`, a magnitude expression or a `power(...)`
    /// exponent scales the σ per observation, parallel to `sigma`. Its SD is then σ
    /// only where the magnitude is 1, so it prints no CV% (#3251). Empty when unknown
    /// (a hand-built result or older JSON), read as unscaled.
    #[serde(default)]
    pub sigma_magnitude: Vec<bool>,
    /// Eigenvalues of the correlation matrix of free (non-fixed) parameters,
    /// sorted descending. `None` when the covariance step was not run, failed,
    /// or fewer than two free parameters exist.
    pub cov_eigenvalues: Option<Vec<f64>>,
    /// Ratio of the largest to smallest eigenvalue of the correlation matrix of
    /// free parameters. `f64::INFINITY` when the smallest eigenvalue is
    /// non-positive (signals a near-singular parameter space). `None` when
    /// `cov_eigenvalues` is `None`.
    pub cov_condition_number: Option<f64>,
    /// Which coordinates of [`Self::covariance_matrix`] the step held, parallel to its
    /// rows (#424), so a held row is told from a degenerate one without reading it off a
    /// zero diagonal. Empty when there is no matrix, or when the packed layout does not
    /// have the matrix's dimension.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cov_fixed: Vec<bool>,
    /// Whether each BSV eta has a single-θ log mu-reference (`TVCL * exp(ETA)`,
    /// `true`). Parallel to `eta_names` / omega diagonal. This is not the
    /// ETA's type: a log-normal ETA with a covariate-scaled or log-θ typical
    /// value, in a conditional, or sharing its `exp` with another random
    /// effect is `false` here (#3256); the OMEGA rows' type is
    /// [`EtaParamInfo::param_type`].
    pub eta_log_transformed: Vec<bool>,
    /// Parameter-level correlation matrix for BSV omega, chosen from each
    /// ETA's type (#3256): the correlation of the `exp(±η)` (or `±η`) factors,
    /// with `c_ij = s_i·s_j·ω_ij` and `s` each ETA's sign
    /// ([`CompiledModel::random_effect_signs`], #3262), for log-normal ×
    /// log-normal `(exp(c_ij)−1)/√((exp(ω_ii)−1)(exp(ω_jj)−1))`, log-normal(i)
    /// × additive(j) `c_ij/√(ω_jj(exp(ω_ii)−1))` and additive × additive
    /// `c_ij/√(ω_ii·ω_jj)`, each times `a_i·a_j`, the signs of the log-normal
    /// members' parameter values on the data (`a = 1` for an additive one).
    /// Eta-level `ω_ij/√(ω_ii·ω_jj)`, with a warning, for any other pair, an
    /// ETA that enters with both signs, or a log-normal ETA with no single
    /// parameter sign on the data (across its parameters, subjects, records and
    /// mixture classes, or with a parameter that is not evaluated).
    /// `None` when omega is diagonal (no
    /// off-diagonals).
    #[serde(with = "crate::serde_nalgebra::option_dmatrix")]
    pub omega_param_corr: Option<DMatrix<f64>>,
    /// Parameter-level correlation matrix for IOV block kappa, analogous to
    /// `omega_param_corr`.  `None` when `omega_iov` is absent or diagonal.
    #[serde(with = "crate::serde_nalgebra::option_dmatrix")]
    pub omega_iov_param_corr: Option<DMatrix<f64>>,
    /// Path to the `.ferx` model file used for this fit, as supplied by the
    /// caller. `Some` when the fit was launched via `fit_from_files` or
    /// `run_model_with_data`; `None` when `fit()` was called with an in-memory
    /// `CompiledModel`. Stored verbatim (no canonicalisation) so paths don't
    /// leak the runner's home directory into shared `.fitrx` bundles.
    pub model_path: Option<String>,
    /// Path to the NONMEM-format CSV data file used for this fit, as supplied
    /// by the caller. `Some` / `None` follows the same rules as `model_path`.
    pub data_path: Option<String>,
    /// SHA-256 hex digest (64 chars, lowercase) of the model file bytes at
    /// fit time. Used by `run_sir` to refuse stale data when the caller
    /// re-supplies a model or asks the function to re-read from `model_path`.
    /// Computed only when the fit was launched from a file path.
    pub model_hash: Option<String>,
    /// SHA-256 hex digest of the data file bytes at fit time. Same semantics
    /// as `model_hash`.
    pub data_hash: Option<String>,
    /// Verbatim content of the `.ferx` model file. `Some` when the fit was
    /// launched via `fit_from_files` / CLI or loaded from a `.fitrx` bundle;
    /// `None` for in-memory `fit()` callers who never had a file path.
    pub model_text: Option<String>,
    /// The settings the data were read with (#1685): `[data]` renames,
    /// `[covariates]`, `iov_column`, and the `[data_selection]` clauses with any a
    /// caller added. `run_sir`, `run_covariance` and `load_fit` re-read
    /// `data_path` with these. `Some` when the fit was launched from a data file
    /// (`fit_from_files`, `prepare_run`, the CLI); `None` for an in-memory `fit()`.
    #[serde(default)]
    pub reader_settings: Option<crate::types::ReaderSettings>,
    /// A fingerprint of the population `fit()` was given (#1685). Every post-hoc
    /// step refuses a population that does not match it. `None` on a hand-built
    /// result; a fingerprint from another encoding scheme is treated as absent, with a
    /// warning.
    #[serde(default)]
    pub population_fingerprint: Option<PopulationFingerprint>,
    /// The IOV occasion rule the fit derived its occasions under (#1783): the
    /// `iov_occasion` of the options `fit()` ran with, which a file entry point
    /// takes from the caller, not from the model file's `[fit_options]`.
    /// `run_sir` and `run_covariance` derive the population's occasions with it,
    /// as `fit()` did. `Some` for every fit; `None` on a hand-built result, for which
    /// the post-hoc steps fall back to the model file's rule when they read the file.
    #[serde(default)]
    pub iov_occasion: Option<IovOccasionRule>,
    /// Initial theta values as supplied to the optimizer, parallel to `theta`
    /// and `theta_names`.
    pub theta_init: Vec<f64>,
    /// Initial omega matrix (variance scale), same layout as `omega`.
    #[serde(with = "crate::serde_nalgebra::dmatrix")]
    pub omega_init: DMatrix<f64>,
    /// Initial sigma values, parallel to `sigma` and `sigma_names`.
    pub sigma_init: Vec<f64>,
    /// `(min_time, max_time)` across all observation records. `None` only when
    /// there are no observations at all.
    pub obs_time_range: Option<(f64, f64)>,
    /// Gradient of the objective **the optimizer minimised** at the best-OFV
    /// parameter point, in the packed parameter space (log-theta,
    /// Cholesky-omega, log-sigma). That is the OFV itself for an ordinary fit;
    /// under covariate-NN regularization (`nn_l2` / `nn_smooth` > 0) it is
    /// `∇(OFV + penalty)`, since the stationarity of the *penalized* objective
    /// is what a regularized fit converges on — the gradient of the reported
    /// (unpenalized) `ofv` is not ≈ 0 at that point by design. `Some` only for
    /// NLopt gradient-based runs (SLSQP, L-BFGS, MMA) when at least one
    /// gradient-requesting iteration improved the OFV, and for trust-region and
    /// GN. For a *derivative-free* NLopt run (BOBYQA) it is the post-fit
    /// analytic or finite-difference gradient described under
    /// [`Self::final_gradient_source`];
    /// `None` for the built-in BFGS and SAEM.
    ///
    /// **It is always the gradient at the estimates reported beside it.** That is
    /// the load-bearing half of the contract, and the one a multi-stage method can
    /// break silently: `gn_hybrid` reports the FOCEI polish's estimates whenever the
    /// polish improves on the Gauss-Newton phase, so it reports the polish's
    /// gradient too — and `None` when the polish computed none, rather than the GN
    /// phase's vector from a point that is no longer the answer.
    pub final_gradient: Option<Vec<f64>>,
    /// Where [`Self::final_gradient`] came from — the one thing a consumer needs
    /// in order to read it (#997 §1).
    ///
    /// - `"optimizer"` — the optimizer's own gradient, evaluated during the fit
    ///   at the best-OFV point. Free: it had to be computed anyway.
    /// - `"analytic"` — the exact gradient of the same (penalized) objective,
    ///   computed **after** the fit at the reported estimates for a run whose
    ///   optimizer supplied none: the analytic outer gradient at the final modes
    ///   (EBE response included) plus the penalty gradients. Taken wherever every
    ///   subject is in the analytic gradient's scope; gated by
    ///   [`FitOptions::report_final_gradient`] like the stencil below, which it
    ///   replaces at the cost of one gradient instead of `2·n_free` objectives.
    /// - `"finite_difference"` — a central-difference gradient of the same
    ///   (penalized) objective, computed **after** the fit at the reported
    ///   estimates purely so a derivative-free run has something to check
    ///   `converged` against, where the analytic one does not serve. Costs `2·n_free` extra objective evaluations —
    ///   one gradient's worth — and is gated by
    ///   [`FitOptions::report_final_gradient`]. The EBEs are re-solved
    ///   (warm-started) inside the stencil, so it is the gradient of the
    ///   marginal objective, not a fixed-EBE approximation to it.
    ///
    /// `None` exactly when `final_gradient` is `None`.
    ///
    /// The distinction matters because the two differ in *what they prove*: an
    /// optimizer gradient near zero is a stationarity claim the optimizer itself
    /// acted on, whereas an FD gradient near zero is an independent check on a
    /// run that had no gradient at all — which is the case (BOBYQA converging to
    /// a worse optimum and reporting `converged = true`) #997 was filed about.
    #[serde(default)]
    pub final_gradient_source: Option<String>,
    /// The Newton decrement `½·gᵀH⁻¹g` of the OFV at the reported estimates, in OFV units
    /// (#2541, #2785): the OFV a Newton step from them is predicted to remove. Because the
    /// covariance is `R⁻¹ = 2·H⁻¹`, its square root is the distance to the quadratic model's
    /// minimum in standard errors, so it is scale-aware where
    /// [`Self::final_gradient`]'s raw magnitude is not.
    ///
    /// Computed by the covariance step at the modes it reconverges, so `None` whenever that
    /// step did not test it: no step (`run_covariance_step = false`), `covariance_method = s`
    /// (no `R`), an `R` that needed an eigenvalue floor at a FOCE-family estimate, a
    /// profiled fit, or a cancelled run. For FOCE, FOCEI, Laplace / AGQ and Gauss–Newton a
    /// value above 1 demotes [`Self::converged`] with `W_NON_STATIONARY_OPTIMUM`; for SAEM,
    /// IMP, IMPMAP and VI it raises `W_COV_NON_STATIONARY_ESTIMATE` and leaves the verdict.
    #[serde(default)]
    pub newton_decrement: Option<f64>,
    /// The outer optimizer's own stop state (#2785): on the NLopt path the
    /// `SuccessState` / `FailState` name (`"FtolReached"`, `"XtolReached"`,
    /// `"MaxEvalReached"`, `"Failure"`, `"RoundoffLimited"`, …) of the leg that produced
    /// the reported estimates. `None` for every other optimizer.
    ///
    /// [`Self::converged`] is a verdict *built on* this, not a copy of it: a bare
    /// `"Failure"` the plateau check accepts is converged (#751), and an `"FtolReached"` at
    /// a non-stationary point is not (#2785). Kept so a reader can see which.
    #[serde(default)]
    pub optimizer_stop: Option<String>,
    /// Whether the outer optimizer spent its evaluation budget (`maxiter`) on the leg that
    /// produced the reported estimates (#2799) — the typed form of the "increase maxiter"
    /// warnings. Read from the optimizer's final state, after a stagnation latch that
    /// landed on the last permitted evaluation has been attributed to the guard rather than
    /// the budget, and after a polish that spent it (which [`Self::optimizer_stop`], taken
    /// from the primary leg, does not see). Set by every outer optimizer with a `maxiter`
    /// budget: NLopt (profiled or not), the trust region (`MaxItersReached`), pure
    /// Gauss–Newton and `optimizer = bfgs` (a loop that ran out of iterations). `false` for
    /// SAEM, IMP, IMPMAP, Bayes and VI, which report their own iteration caps in warnings,
    /// and for the Gauss–Newton hybrid, whose polish runs a fixed budget rather than the
    /// user's. Read by [`Self::status`].
    #[serde(default)]
    pub eval_budget_spent: bool,
    /// Whether no stage of the run estimated: it scored the given values by request
    /// (#2799). That is `maxiter = 0` on an estimator that reads it as NONMEM's
    /// `MAXEVAL=0` (FOCE, FOCEI, Laplace/AGQ, Gauss–Newton and the Gauss–Newton hybrid,
    /// profiled and mixture fits), or a standalone `imp_eval_only` / `agq_eval_only` chain.
    /// Not `maxiter = 0` alone: SAEM, IMP, IMPMAP, Bayes and VI search regardless of it.
    /// Read by [`Self::status`].
    #[serde(default)]
    pub evaluation_only: bool,
    // ── Run settings (for runlog / reproducibility) ──────────────────────────
    /// Outer optimizer used for this fit, as a lowercase label ("bobyqa",
    /// "slsqp", "nlopt_lbfgs", "mma", "bfgs", "lbfgs", "trust_region"). When the
    /// `optimizer = auto` default resolved the choice, the label is the compound
    /// form `"auto (<resolved>)"` — e.g. `"auto (nlopt_lbfgs)"` — recording both
    /// the setting and what actually ran. An explicit choice is reported as what
    /// ran too: a `[mixture]` model replaces an optimizer that cannot carry the
    /// mixture objective with what [`Optimizer::Auto`] resolves to, reported as such
    /// (e.g. `"nlopt_lbfgs"` on the exact gradient; #1540, #3025). SAEM/GN/IMP
    /// report their own fixed labels ("saem", "gn", "imp-bobyqa", "impmap-bobyqa").
    /// Always populated; the label is the same regardless of method chain length.
    /// Consumers that
    /// match on the label should accept the `auto (...)` prefix (#490).
    pub optimizer: String,
    /// Number of random multi-starts attempted. 1 means a single fit from
    /// the model-file initial values (no multi-start).
    pub n_starts: usize,
    /// Seed used to perturb initial values across multi-starts.  `None` when
    /// `n_starts == 1` (no perturbation applied) or when no seed was set and
    /// the run used a random seed derived from the system clock.
    pub multi_start_seed: Option<u64>,
    /// What each start of a multi-start fit did (#2867): one [`StartRecord`] per start, in
    /// start order, exactly one of them `selected`. Empty when `n_starts == 1`. The other
    /// starts' full results are not kept; these rows are what remains of them.
    #[serde(default)]
    pub starts: Vec<StartRecord>,
    /// Seed used for the SAEM MCMC E-step.  `None` for non-SAEM methods or
    /// when no explicit seed was set in `[fit_options]`. When start `k > 0` of a
    /// multi-start SAEM fit wins, this is that start's derived seed
    /// (`per_start_seed`, #3021), the one that reproduces it.
    pub saem_seed: Option<u64>,
    /// The seed the SIR draws actually used: `sir_seed` when it was set, the
    /// built-in default otherwise, so the run is reproducible from this field
    /// alone. `None` exactly when SIR did not run (#1758), as for `npde_seed`.
    /// Equal to `sir_settings.seed` whenever SIR ran. Where the two disagree — a
    /// `sir_settings.seed` edited after the fit — `sir_settings.seed` is canonical:
    /// `run_sir` draws with it, and `save_fit` writes this field from
    /// it (#1770).
    ///
    /// Except on a fit produced before #1758 (a `.fitrx` with no `sir.settings`),
    /// where the field echoes the seed the fit was *given*: `None` for a SIR run
    /// on the default seed, `Some` even when SIR did not run. `run_sir` on such a
    /// fit draws with this seed when the caller sets none.
    pub sir_seed: Option<u64>,
    /// Every setting the reported SIR draws were scored under (#1758): the
    /// scale, degrees of freedom, draw counts, seed, inner-loop and ODE
    /// settings. `None` exactly when SIR did not run.
    ///
    /// `run_sir` reads it: a setting its caller leaves at the
    /// default is taken from here, so `run_sir` on this fit with default options
    /// repeats the reported SIR.
    #[serde(default)]
    pub sir_settings: Option<crate::estimation::sir_settings::SirSettings>,
    /// The inner-loop and ODE settings of the stage that produced the estimates (and ran
    /// the inline covariance step) (#426): on a `method = [..]` chain, the last stage that
    /// estimates, with its own `inner_tol` (a quadrature stage runs at 1e-8 or tighter)
    /// rather than the top-level one. A trailing evaluator (`agq_eval_only`,
    /// `imp_eval_only`) does not write it, though the reported OFV may be that evaluator's. Set by every `fit()`; `None`
    /// only on a hand-built result.
    ///
    /// `run_covariance` reads it: a setting its caller leaves
    /// at the default is taken from here, so `run_covariance` on this fit with
    /// default options reconverges the EBEs as the fit's inline covariance step did.
    #[serde(default)]
    pub scoring_settings: Option<crate::estimation::population_check::ScoringSettings>,
    /// Seed used for the importance-sampling Monte Carlo step.  `None` when IS
    /// was not run or no explicit seed was set.
    pub imp_seed: Option<u64>,
    /// Effective RNG seed used for the simulation-based NPDE/NPD diagnostics —
    /// the value actually fed to the simulator, including the built-in default
    /// when `[fit_options] npde_seed` was left unset, so the diagnostic is
    /// reproducible from this field alone. `None` when NPDE did not run
    /// (`npde_nsim = 0`).
    pub npde_seed: Option<u64>,
    /// The propensity-score match method the NPDE/NPD reference ran under
    /// (`[fit_options] npde_match`, #3388). `None` when NPDE did not run or ran
    /// unmatched, so with [`FitResult::npde_seed`] the scores are reproducible from the
    /// result alone.
    pub npde_match: Option<crate::propensity_match::MatchMethod>,
    /// LOQ censoring handling method: "drop" (treat CENS rows as ordinary) or
    /// "m3" (M3 likelihood for censored observations).
    pub bloq_method: String,
    /// The [`FitOptions::outer_maxiter`] the fit ran with.
    pub outer_maxiter: usize,
    /// Gradient-norm convergence tolerance for the outer optimizer.
    pub outer_gtol: f64,
    /// NCA initialisation method used to derive starting values, if any.
    /// One of "nca", "nca_sweep", "nca_ebe", or `None` when the model-file
    /// initial values were used directly.
    pub inits_from_nca: Option<String>,
    /// Names of covariate columns present in the dataset, in the order they
    /// appear in the data file's header.  Mirrors the NONMEM `$INPUT` echo —
    /// lets `ferx_runlog()` report which covariates were available without
    /// requiring the caller to re-read the CSV.  Empty for in-memory `fit()`
    /// calls that never touch a file.
    pub covariate_names: Vec<String>,
    /// All column headers from the data CSV in original order (ID, TIME, DV, AMT, ...,
    /// covariates), analogous to NONMEM `$INPUT`. Empty for in-memory `fit()` calls.
    pub input_columns: Vec<String>,
    /// One entry per `[covariate_nn NAME]` block in the model, populated by
    /// `fit()` from `CompiledModel.covariate_nns`. Empty when the `nn`
    /// feature is off or no block is declared. Output writers
    /// (`write_estimates_yaml`, `print_results`, `.fitrx`) use this to
    /// collapse the wall of per-weight thetas (`W_NN_l_i_j`, `B_NN_l_i`)
    /// into a single readable `neural_networks:` summary section — see
    /// `plans/dcm-and-low-dim-node.md` "Option E".
    #[cfg(feature = "nn")]
    pub neural_networks: Vec<NeuralNetworkInfo>,
    /// Echo of the declared covariate columns from the input dataset (ID, TIME,
    /// EVID + one column per declared covariate, one row per input record).
    /// `Some` only when the model has a `[covariates]` block AND the fit was
    /// launched from a data file; `None` for the in-memory `crate::fit` entry point
    /// (which has no raw rows) or when no `[covariates]` block is declared.
    /// Missing values are `f64::NAN`. See [`CovariateTable`].
    pub covariate_table: Option<CovariateTable>,
    /// A JSON document holding an interface's own data: the R package's call settings,
    /// objects a user added beside the fit, and so on. Core stores and returns the text
    /// byte for byte and never reads it. `crate::io::fitrx::save_fit` requires only that
    /// it is well-formed JSON. `None` until an interface sets it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interface_extras: Option<String>,
    /// Echo of the `[covariate_model]` relations with the estimate and SE of
    /// each θ they generated (#1111). Empty when the model declares no
    /// `[covariate_model]` block.
    ///
    /// This is what an SCM harness or an agent reads back after a fit — the
    /// covariate model that ran, its resolved centering constants, and the
    /// effect sizes — so it never has to regex the model file or join θ names
    /// back to relations itself.
    #[serde(default)]
    pub covariate_relations: Vec<CovariateRelationEstimate>,
    /// Record-level exclusion statistics; `Some` when `[data_selection]` rules
    /// were active during the fit (or the caller supplied `ignore`/`accept`
    /// expressions).  `None` means no filtering was requested.
    pub exclusions: Option<ExclusionSummary>,
    /// The optimizer's **exact** final packed parameter vector (log-theta,
    /// Cholesky-omega lower triangle, log-sigma, over the free parameters), lifted
    /// from `OuterResult::packed_estimate`. Lets `crate::run_covariance` reproduce the
    /// inline covariance step's FD-Hessian bit-for-bit by reusing this exact
    /// Cholesky factor instead of re-decomposing `omega` (which is not the
    /// round-trip inverse of the stored `L·Lᵀ`; the FD Hessian amplifies the
    /// difference on ill-conditioned ω directions — the divergence #816 review
    /// surfaced). `Some` for every packed-Cholesky-space optimizer — the NLopt and
    /// BFGS outer loops, the trust region, and Gauss-Newton (pure and hybrid). `None`
    /// for SAEM and importance-sampling (which rebuild `omega` from the reported
    /// matrix, so both paths re-decompose identically and already agree), for Bayes
    /// (no Hessian covariance step), and for hand-built results.
    ///
    /// **Persisted by the `.fitrx` bundle** (#1815): `save_fit`
    /// writes it as `fit.json`'s `packed_estimate` key and
    /// `load_fit` reads it back bit-for-bit, so a
    /// `run_covariance` on a reloaded fit repeats the inline step. `FitResult`'s own
    /// serde still skips it (`#[serde(skip)]`): that is not the bundle format. Every consumer
    /// reads it only when it unpacks bit-for-bit to this result's `theta` / `omega` /
    /// `sigma` / `omega_iov` / `residual_correlations` under the supplied model, so
    /// estimates edited after the fit are evaluated where they now say, never at this
    /// stale centre.
    #[serde(skip)]
    pub packed_estimate: Option<Vec<f64>>,
    /// The fitted values of a `[mixture]` model's per-class Ω/Σ overrides
    /// (`omega(k)` / `sigma(k)` in `[mixture]`, #1765), on the natural scale: one
    /// class **variance** per Ω override in
    /// [`MixtureParams::omega_override_addr`] order, then one class σ value (the
    /// scale the base `sigma` reports) per Σ override in
    /// [`MixtureParams::sigma_override_addr`] order.
    ///
    /// The base `omega` / `sigma` rebuild every class entry that is not
    /// overridden, so this is the only part of a mixture fit's parameters no other
    /// field records. `crate::run_sir`, `crate::run_covariance` and
    /// `crate::simulate_with_uncertainty` read it (ahead of `packed_estimate`) to
    /// rebuild the per-class matrices the fit had. `Some` for every estimator that
    /// produces a `[mixture]` fit with at least one override — SAEM included, which
    /// carries no `packed_estimate`; `None` otherwise and for hand-built results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture_overrides: Option<Vec<f64>>,
    /// One descriptor per entry of [`FitResult::mixture_overrides`], in the same order
    /// (#2833): the override's name, family, base index, class, packed row and FIX state, so
    /// a renderer can label its row. Empty for a fit with no override and for a result that
    /// predates the field.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mixture_override_params: Vec<MixtureOverrideParam>,
    /// Standard errors of [`FitResult::mixture_overrides`] (#2833), parallel to it and on its
    /// scales: an Ω override's class **variance**, a σ override's σ (the scale the base
    /// `se_sigma` reports). `0.0` for a fixed override
    /// ([`MixtureOverrideParam::fixed`]), as the other `se_*` vectors report a pinned
    /// coordinate, **and** for an override the covariance step held on the internal guard,
    /// which is not `fixed` but has an entry with its `class` in
    /// [`FitResult::held_at_bound`]: read that list before printing a `0.0` as an SE.
    /// `None` with no override or no covariance matrix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub se_mixture_overrides: Option<Vec<f64>>,
    /// The outer optimizer's own verdict on whether the fit left its initial
    /// estimates — its `INIT_ESCAPE_STEP_S` test (#751) in scaled packed space,
    /// on the point the reported estimates are built from. `Some(false)` is the
    /// #751 stall signature; `crate::stalled_at_init` prefers this to its own
    /// natural-scale comparison when it is present. `Some` for the NLopt outer
    /// loop (BOBYQA, SLSQP, L-BFGS, MMA), and for the built-in BFGS, the trust
    /// region and Gauss-Newton when they report a #2506 start-probe result;
    /// otherwise `None` for those three, and for SAEM / IMP / Bayes / VI, an
    /// `outer_maxiter = 0` evaluation and hand-built results.
    #[serde(default)]
    pub left_init: Option<bool>,
    /// The fit did not leave its initial estimates (`left_init == Some(false)`),
    /// and they were verified to be an optimum (#2506): a restart of the outer
    /// optimizer from a perturbation of them converged back to their objective,
    /// to within 0.1 OFV. The result is that restart's — its estimates, still
    /// within the escape step of the start, and its own `converged` verdict.
    /// That is a warm start at an optimum (a bootstrap sample, a refit from a
    /// previous fit's estimates), which `crate::stalled_at_init` does not call a
    /// stall. `false` whenever that was not shown: the fit left its start, the
    /// restart was inconclusive or had no budget left, the estimator does not run
    /// the restart (SAEM, IMP, Bayes, VI). A stall the restart *improved on* is reported
    /// as the restart's own estimates, which left the start.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stationary_start: bool,
    /// Whether the BSV Ω was estimated as a diagonal (`omega NAME ~ v`, one
    /// packed coordinate per η) or a full Cholesky block (`block_omega`, a
    /// lower triangle) — the packed layout of `covariance_matrix`, which the
    /// result otherwise does not record. `None` on hand-built results; consumers that need
    /// the layout (`crate::natural_scale_covariance`) then never guess it from the matrix
    /// size: they read the matrix as stored only where every block off-diagonal is zero
    /// (exact there), and give up otherwise (#3605).
    #[serde(default)]
    pub omega_is_diagonal: Option<bool>,
    /// The same for the IOV κ block (`omega_iov`): `Some` when the fit has
    /// one, `None` without IOV or when unrecorded.
    #[serde(default)]
    pub kappa_is_diagonal: Option<bool>,
    /// True when this result was reconstructed from a `.fitrx` checkpoint by
    /// `crate::io::fitrx::load_fit` rather than produced by a live fit.
    ///
    /// The checkpoint carries per-record time-to-event diagnostics
    /// (`SubjectResult::tte_rows`) since #911, but a bundle written before that has none.
    /// This flag lets [`crate::io::output::write_sdtab_csv`] refuse a restored fit whose
    /// model declares a time-to-event endpoint and whose subjects carry no TTE row (rows
    /// genuinely dropped) while still writing a live fit. It is paired with the model's
    /// declared endpoints, parsed from [`Self::model_text`]. Runtime-only: `#[serde(skip)]`,
    /// so no `.fitrx` / JSON / ferx-r format change, and a live fit always carries `false`.
    #[serde(skip)]
    pub restored_from_checkpoint: bool,
    /// Free-parameter tally by Delattre class, the inputs to the BIC variants
    /// (`crate::bic`, #1177). All zero on a hand-built result, for which `bic()`
    /// returns `NaN`.
    #[serde(default)]
    pub bic_inputs: BicInputs,
    /// The θ level blocks declared `profile` (#1065), in declaration order. Their
    /// levels are solved for at every outer evaluation rather than searched by the
    /// optimizer; they still sit in `theta` / `theta_names` and still count in
    /// `n_parameters` and `bic_inputs`. Empty for a model without one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub profiled_blocks: Vec<String>,
    /// The θ indices of the profiled levels the bounded profile solve ended exactly on
    /// their block's declared box (#2112), ascending. The covariance step holds each at
    /// its bound: its row and column of `covariance_matrix` are zero, its `se_theta` is
    /// `0.0` and printed as not available, as a FIX θ's is, and every other standard error
    /// is conditional on it. Empty when no level sits on a bound.
    ///
    /// **Deprecated** in favour of [`Self::held_at_bound`], which lists these levels as
    /// [`HeldReason::ProfiledBound`] entries alongside every other held coordinate. Still
    /// filled, from the same source, for one release.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub profiled_levels_at_bound: Vec<usize>,
    /// Every coordinate whose standard error is not available because it sits on a bound
    /// (#2797), in packed order: the profiled levels on their declared box
    /// ([`HeldReason::ProfiledBound`]) and the free coordinates collapsed on ferx's internal
    /// guard ([`HeldReason::CollapsedAtGuard`]). Filled from the reported estimate, whether
    /// or not the covariance step ran or succeeded.
    ///
    /// The list says "this SE is not available"; [`Self::cov_fixed`] says whether the step
    /// held the coordinate, and so whether every other SE is conditional on it. A collapse
    /// is held only when the step's `R` was clean (no eigenvalue floor, no `S` fallback):
    /// otherwise the matrix and the SEs are the unconditional ones, the coordinate is not
    /// marked in `cov_fixed`, and its stored `se_*` keeps the unconditional value. A held
    /// coordinate's stored `se_*` is `0.0`, as a FIX parameter's is (never `NaN`, which
    /// would break every consumer that sums or folds SEs). Display reads this list, not the
    /// number.
    ///
    /// Read leniently: an entry of a parameter family this build does not know is
    /// dropped on load rather than failing the whole read (#2817).
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "held_at_bound_lenient"
    )]
    pub held_at_bound: Vec<HeldAtBound>,
}

/// Free-parameter counts by Delattre et al. (2014) class, plus the record count
/// the observation-level BIC penalty uses (#1177). Filled by `fit()` from the
/// packed free-parameter mask; consumed by `crate::bic`.
///
/// The five counts sum to `FitResult::n_parameters`. Class membership follows
/// `pharmpy.modeling.calculate_bic`: every free Ω / Ω_IOV element is random; a
/// free θ is random when it enters an individual parameter that carries an η or
/// κ (`CompiledModel::theta_eta_linked`) and fixed otherwise; σ (and any
/// `block_sigma` correlation) is fixed unless the residual error itself carries
/// an η (`iiv_on_ruv`), in which case it joins the random class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct BicInputs {
    /// Records the observation-level penalty counts: Gaussian observations plus,
    /// under the `survival` feature, time-to-event records — the same `n` that
    /// `FitResult::bic` uses, so `bic(result, BicType::Fixed)` equals it.
    pub n_obs: usize,
    /// Free θ linked to a random effect (penalised on `ln(n_subjects)`).
    pub theta_random: usize,
    /// Free θ not linked to any random effect (penalised on `ln(n_obs)`).
    pub theta_fixed: usize,
    /// Free BSV Ω elements (diagonal and, for `block_omega`, off-diagonal),
    /// including mixture per-class Ω overrides. This is the `iiv` BIC's count.
    pub omega: usize,
    /// Free IOV Ω elements (`[iov]` κ variances and covariances).
    pub kappa: usize,
    /// Free residual-error elements: σ, mixture per-class σ overrides, and
    /// `block_sigma` correlations.
    pub sigma: usize,
    /// `true` when the residual error carries an η (`iiv_on_ruv`), which moves
    /// the `sigma` count into the random class of the mixed BIC.
    pub sigma_random: bool,
}

impl FitResult {
    /// Schema version for the machine-readable JSON serialization (#777).
    ///
    /// Bump on any breaking change to the JSON shape (renamed/removed fields,
    /// changed nesting). Additive fields do not require a bump. Agent/tool
    /// consumers pin on this via the top-level `schema_version` key.
    /// [`Self::from_json_str`] refuses any other version.
    ///
    /// 2 (#3369): `covariate_table` rows gained the required `used` flag.
    pub const JSON_SCHEMA_VERSION: u32 = 2;

    /// Serialize this fit to a complete, agent-friendly `serde_json::Value`,
    /// with a top-level `schema_version` key injected alongside every field.
    ///
    /// This is the in-process counterpart to writing `{model}-fit.json`:
    /// Rust/R callers get the structured payload without a file round-trip.
    /// Non-finite floats (`NaN`/`±Inf`) serialize to JSON `null`, matching the
    /// empty-cell convention of the YAML/CSV writers.
    pub fn to_json_value(&self) -> serde_json::Value {
        let mut v = serde_json::to_value(self).expect("FitResult is serializable");
        if let serde_json::Value::Object(map) = &mut v {
            map.insert("schema_version".to_string(), serde_json::json!(Self::JSON_SCHEMA_VERSION));
            // #2799: the derived usability verdict, as `schema_version` is derived: there is no
            // stored field, so a reader gets it from the same facts the result carries.
            map.insert(
                "status".to_string(),
                serde_json::to_value(self.status()).expect("FitStatus is serializable"),
            );
            // #2911: the parameter estimates keyed by name, in the fit YAML's own layout —
            // `estimates.theta.CL.estimate` is the YAML's `theta.CL.estimate` — so a reader
            // of final estimates does not branch on which file it was handed. Derived, like
            // `status`: `from_json_str` ignores it and reads the vectors above.
            map.insert("estimates".to_string(), estimates_json::estimates_json(self));
        }
        v
    }

    /// Read a fit back from the JSON [`Self::to_json_value`] writes (a
    /// `--output-format json` fit file).
    ///
    /// The inverse of that writer's one lossy step: a non-finite float was
    /// written as `null`, and a `null` read into a plain `f64` comes back as
    /// `NaN` (an `Option<f64>` reads it as `None`). A plain
    /// `serde_json::from_str::<FitResult>` refuses such a file — any fit whose
    /// diagnostics came out undefined, e.g. `dw_statistic` when no subject has
    /// two IWRES values. A missing `schema_version`, or one other than [`Self::JSON_SCHEMA_VERSION`], is
    /// refused (there is no migration: refit); the `status` key is ignored (the status is
    /// recomputed from the fields by [`Self::status`]).
    pub fn from_json_str(text: &str) -> Result<FitResult, serde_json::Error> {
        let value: serde_json::Value = serde_json::from_str(text)?;
        match value.get("schema_version") {
            Some(v) if *v == Self::JSON_SCHEMA_VERSION => {}
            Some(v) => {
                return Err(serde::de::Error::custom(format!(
                    "unsupported fit JSON schema_version {v}; expected {} (refit to read it)",
                    Self::JSON_SCHEMA_VERSION
                )));
            }
            None => {
                return Err(serde::de::Error::custom(format!(
                    "fit JSON has no schema_version; expected {} (refit to read it)",
                    Self::JSON_SCHEMA_VERSION
                )));
            }
        }
        serde::Deserialize::deserialize(crate::io::serde_nan::NullAsNan(value))
    }
}

/// Look up the SE for omega element (i, j) from the `se_omega` vector.
///
/// `se_omega` may be diagonal-only (length = n_eta) or full lower-triangle
/// (length = n_eta·(n_eta+1)/2, column-major).  Returns `None` when
/// `se_omega` is `None`, the index is out of bounds, or the format is
/// diagonal and an off-diagonal element is requested.
pub fn omega_se_at(se_omega: &Option<Vec<f64>>, n_eta: usize, i: usize, j: usize) -> Option<f64> {
    omega_se_at_in(se_omega.as_deref()?, n_eta, i, j)
}

/// [`omega_se_at`] over a borrowed SE slice, for a caller holding the packed
/// vector without its `Option<Vec<_>>` (`OmegaRowsInput`, #1859).
pub fn omega_se_at_in(se: &[f64], n_eta: usize, i: usize, j: usize) -> Option<f64> {
    se.get(omega_se_slot(se.len(), n_eta, i, j)?).copied()
}

/// The position of Ω element `(i, j)` in an `se_omega` vector of length `len`, or `None`
/// when that layout has no slot for it. The one reading of the layout, shared by the
/// lookup ([`omega_se_at_in`]) and the writer that zeroes a held variance's SE
/// (`apply_held_at_bound`, #2797), so the two cannot disagree on a block Ω.
pub fn omega_se_slot(len: usize, n_eta: usize, i: usize, j: usize) -> Option<usize> {
    let (r, c) = if i >= j { (i, j) } else { (j, i) }; // ensure r >= c
    let n_lt = crate::estimation::parameterization::omega_packed_len(n_eta, false);
    if len == n_lt && n_lt != n_eta {
        // Full lower-triangle format (block omega). The packed index is the
        // shared column-major `chol_lt_idx` (same convention as `pack_params`).
        //
        // DELIBERATE behavior change vs the old inline offset (NOT pure motion):
        // an out-of-range `r >= n_eta` now returns `None`. The old code did
        // `se.get(col_offset + (r - c))`, which for e.g. `(3,0)` on an n_eta=3
        // block returned `Some(se[3])` — a silently-wrong SE for a flat index
        // that happened to land inside the packed vector. `None` is the correct
        // answer. This is only reachable by an external caller: every in-repo
        // caller loops `i,j < n_eta`, so the guard is inert internally. The
        // guard also keeps `chol_lt_idx`'s `debug_assert!(i < n)` from firing.
        (r < n_eta).then(|| crate::estimation::parameterization::chol_lt_idx(r, c, n_eta))
    } else {
        // Diagonal-only format: only (i, i) is available.
        (r == c).then_some(r)
    }
}

/// Minimal per-NN metadata carried on `FitResult` so output writers can
/// summarise NN weights without re-walking `theta_names` to detect them.
#[cfg(feature = "nn")]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct NeuralNetworkInfo {
    /// Block name from the model file (e.g. `TYPICAL_PK`).
    pub name: String,
    /// Layer shape including input and output dimensions
    /// (e.g. `[2, 16, 5]` for 2 inputs → 16 hidden → 5 outputs).
    pub shape: Vec<usize>,
    /// Hidden-layer activation name (e.g. `"tanh"`, `"relu"`).
    pub hidden_activation: String,
    /// Output-layer activation name.
    pub output_activation: String,
    /// Total weight + bias count for this NN.
    pub n_weights: usize,
    /// Index into `FitResult.theta` (and `FitResult.theta_names`) where
    /// this NN's contiguous weight block starts.
    pub weights_offset: usize,
    /// Input covariate names in declaration order.
    pub input_names: Vec<String>,
    /// PK output names in declaration order.
    pub output_names: Vec<String>,
    /// Per-input `center`, in `input_names` order (all-zero when the model
    /// declares no normalisation).
    ///
    /// Recorded because the network computes on `(x − center) / scale`, not on
    /// the raw covariate: without these the reported `weights_offset` slice of
    /// `theta` cannot be evaluated on new data. Consumers that reconstruct the
    /// network from the fit output (`ferx-r`'s `.fitrx` round-trip) need both
    /// vectors. `init` is deliberately **not** recorded — it is a starting value
    /// for the optimizer, superseded by the fitted weights, and says nothing
    /// about what the converged network computes.
    pub input_center: Vec<f64>,
    /// Per-input `scale`, in `input_names` order (all-one when the model declares
    /// no normalisation). See [`NeuralNetworkInfo::input_center`].
    pub input_scale: Vec<f64>,
}

/// How the IOV occasion partition — which data rows belong to which occasion —
/// is determined. IOV *random effects* (`kappa`) are always declared in the
/// model DSL; this only controls where the occasion **labels** come from.
///
/// The chosen rule populates `Subject::occasions` / `Subject::dose_occasions`,
/// the same vectors the dataset-column path fills, so everything downstream
/// (`split_obs_by_occasion`, the inner-loop kappa expansion) is unchanged.
///
/// A fit records the rule it ran under ([`FitResult::iov_occasion`], #1783); in
/// `fit.json` it is `"column"`, `"per_dose"` or `{"time_windows": [24.0, 48.0]}`.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IovOccasionRule {
    /// Default: occasion labels come from the dataset column named by
    /// [`FitOptions::iov_column`] (or none, if that is unset).
    #[default]
    Column,
    /// Dose-triggered: each administration begins a new occasion. An
    /// observation takes the occasion of the most recent dose at or before its
    /// time (dose-before-observation tie-break at equal TIME). ADDL-expanded
    /// doses each start their own occasion.
    PerDose,
    /// Time-window breakpoints. The (strictly increasing) edges define bins:
    /// `time(24, 48)` → occasions `[-inf,24) = 0`, `[24,48) = 1`, `[48,inf) = 2`.
    /// A row's occasion is the number of breakpoints at or before its time.
    TimeWindows(Vec<f64>),
}

/// Options for fit()
#[derive(Debug, Clone)]
pub struct FitOptions {
    /// Primary estimation method (used when `methods` is empty).
    /// When `methods` is non-empty, `method` is ignored for execution and
    /// is set to the final method in the chain for backwards-compatible reporting.
    pub method: EstimationMethod,
    /// Sequence of estimation methods to run. Each stage's converged parameters
    /// are used as the initial values for the next stage. The final stage
    /// produces the reported fit (covariance, diagnostics, OFV). Leave empty
    /// to run a single stage using `method`.
    pub methods: Vec<EstimationMethod>,
    /// The outer optimizer's budget (`maxiter`). On the NLopt optimizers it caps objective
    /// evaluations: `outer_maxiter × (n + 1)`, plus `40 × (n + 1)` for BOBYQA, where `n` is the
    /// packed parameter count (FIXed ones and every Ω-block entry included; a fit with a
    /// `profile`d block counts only its free set). On `trust_region`, Gauss–Newton and the
    /// built-in `Optimizer::Bfgs` / `Lbfgs` it caps iterations (#1430). `0` is evaluation-only.
    pub outer_maxiter: usize,
    pub outer_gtol: f64,
    /// Relative **step** tolerance for the derivative-free outer optimizer
    /// (`Bobyqa`): NLopt's `xtol_rel`, controlling how far the trust radius must
    /// shrink to declare success. Default `1e-4` (~0.01% move in the natural-scale
    /// parameter). Other optimizers use their own fixed internal tolerances.
    pub outer_xtol: f64,
    /// Relative **objective** tolerance for the derivative-free outer optimizer
    /// (`Bobyqa`): NLopt's `ftol_rel`, the relative OFV change below which the
    /// optimizer stops. `None` (the default) auto-selects per model: `1e-8` for a
    /// pure-TTE model (an *exactly*-evaluated hazard objective, where the looser
    /// historical `1e-6` stopped short on a near-flat frailty-ω² ridge — #469 — and
    /// the reported variance landed above its own minimum), and `1e-6` otherwise.
    /// The `1e-6` floor for non-TTE fits is deliberate: on a *noisy* objective
    /// (ODE solver error, FD-inner FOCE) a tighter `ftol` is unreachable, so BOBYQA
    /// grinds toward its maxeval budget instead of converging. `Some(x)` pins `x`
    /// for every model, overriding the auto-selection.
    pub outer_ftol: Option<f64>,
    pub inner_maxiter: usize,
    pub inner_tol: f64,
    /// Guarded multi-start count for the inner EBE search (`[fit_options]
    /// inner_restarts`, default `1`; set `0` to disable). A multimodal individual objective —
    /// e.g. saturable protein binding, which admits a high-V/low-conc and a
    /// low-V/high-conc basin for the same data — can trap a single warm-started
    /// BFGS in the wrong basin, inflating that subject's objective. When `> 0`,
    /// a subject re-solves the EBE **on a cold start** from `inner_restarts`
    /// Ω-scaled alternate seeds and keeps the lowest-objective mode; the outer
    /// loop's warm start then carries the chosen basin forward, so the scan runs
    /// only on cold solves: the pre-flight, the first evaluation of each optimizer
    /// leg (including a #1565 basin restart) and the final re-solve (an all-zero
    /// start counts as cold unless an earlier pass returned it as the mode, #2014, #2688). The `global_search` pre-search's probes run
    /// without it. Subjects on the event-driven path
    /// (system resets / time-varying covariates) re-seed every random effect;
    /// every other subject is probed per coordinate for a weakly-identified
    /// (flat individual objective / high per-subject shrinkage) random effect and
    /// re-seeds only those — the #891 case, where a distant lower posterior mode
    /// hides from a single descent. Unimodal, well-identified subjects are
    /// unaffected — an alternate seed that reconverges to the same mode is not
    /// accepted — so `0` and the untriggered subjects stay bit-identical.
    pub inner_restarts: usize,
    /// When an inner EBE solve restarts from a small kick of each informative coordinate and
    /// keeps a lower mode (`[fit_options] inner_kick = auto | true | false`, #3159, #3219).
    /// **Default [`InnerKick::Auto`].** A clipped prediction (`if (x - TH < 0) 0 else x - TH`)
    /// makes a second local minimum of a subject's individual objective a barrier away from
    /// the first, which no descent from the first reaches; the kicks do (at most 16
    /// coordinates, two descents of at most 12 iterations each, per subject and solve). A
    /// subject with one mode ends where it started.
    ///
    /// - `auto` kicks on a model whose prediction has a kink
    ///   ([`CompiledModel::prediction_has_kink`], #3210) when the inner gradient is analytic,
    ///   except in the OFV settlement check's re-score passes (#2994). On every other model
    ///   it is `false`, bit for bit. On a flagged model the reported EBE can be the lower mode,
    ///   so the OFV can move against `false`.
    /// - `true` kicks in every solve that reads `inner_kick`, on every model (measured 2-20×
    ///   on four fast ODE examples without a kink), and turns the stall escape on for every
    ///   model. Solves that do not read it yet: #3395.
    /// - `false` never kicks. The stall escape still runs on a flagged model.
    ///
    /// The search's solves kick too: kicked in the final pass only, the #833 recovery reported
    /// the search's unkicked EBEs, which score lower on OFV. The stall escape checks a stall
    /// at ‖∇‖ ≥ 1 by gradient sampling and leaves along the valley when the sampled
    /// gradients' hull excludes zero; it runs on a flagged model under every value, since a
    /// smooth ODE objective stalls there too.
    pub inner_kick: InnerKick,
    /// Size of the inner multi-start's quasi-random screen (`[fit_options] inner_screen`,
    /// default `100`; set `0` to disable, #2013). Runs inside the cold multi-start
    /// [`inner_restarts`](Self::inner_restarts) gates, before its per-coordinate scan, so it
    /// runs only on the same cold solves and `inner_restarts = 0` disables it too. Each
    /// subject scores `inner_screen` Sobol points drawn from `N(0, 4Ω)` on its individual
    /// objective, descends from up to 3 of its 32 lowest, lowest first, each more than 0.5 from
    /// those before it in the Ω⁻¹ metric (#2863), and keeps a result only when it is lower
    /// than the mode it already has and more than 0.5 from it in the Ω⁻¹ metric. A per-
    /// coordinate scan cannot reach a mode that is off every axis — the flip-flop twin of
    /// a one-compartment oral subject, where `CL`, `V` and `KA` move together — and this
    /// can. The stream is keyed by the subject's ID, so a subject screens the same points
    /// whatever the thread count or its position in the data. A larger screen is not
    /// guaranteed to reach a mode a smaller one does: on the #2863 repro, 2000 points
    /// reach the lower mode that 400 do, but 4000 do not. The IOV inner solve has no
    /// multi-start and runs no screen.
    pub inner_screen: usize,
    /// Seed the inner multi-start with the subject's flip-flop twin (`[fit_options]
    /// inner_twin_seed`, default `true`; set `false` to disable, #2095). On a closed-form
    /// `one_cpt_oral` model, swapping `ka` and `k = CL/V` with `V' = V·k/ka` gives the same
    /// concentration curve, so the cold multi-start maps the incumbent η̂'s `(CL, V, KA)` to
    /// that twin, translates `η_V` and `η_KA` by `ln(k/ka)`, and runs one descent from
    /// there. It is kept under the screen's acceptance: lower by more than `1e-9` and more
    /// than 0.5 from the incumbent in the Ω⁻¹ metric. Runs inside the cold multi-start
    /// [`inner_restarts`](Self::inner_restarts) gates, before the
    /// [`inner_screen`](Self::inner_screen), so `inner_restarts = 0` disables it too.
    /// Applies only where `V` and `KA` are each log-normal on a random effect of their own
    /// (`θ·exp(η)`, covariate factors allowed) that moves no other PK parameter, and only
    /// for a subject whose every dose goes into the depot and whose parameters do not change
    /// in time; any other model or subject (a central bolus or infusion, a `y = ...`
    /// readout, an `init(...)` that reads `V` or `KA`, FREM or a non-Gaussian endpoint, a
    /// covariate change on any record,
    /// ODE models, the two- and three-compartment oral models) takes no seed and solves exactly as with `false`.
    pub inner_twin_seed: bool,
    /// Inner EBE-reconvergence tolerance used **only by the covariance step**
    /// (`[fit_options] cov_inner_tol`), decoupled from the fit's `inner_tol`. The
    /// covariance R-matrix is a second-difference of the reconverged OFV, and that
    /// reconvergence is far more sensitive to EBE precision than the fit itself —
    /// on a flat / weakly-identified surface an EBE converged only to a loose
    /// `inner_tol` can leave enough residual noise to perturb the standard errors
    /// (e.g. the heavily-censored M3 + IOV case in #654).
    ///
    /// `None` (default) uses `inner_tol`, tightened to at most
    /// [`LTBS_COV_INNER_TOL`](Self::LTBS_COV_INNER_TOL) (`1e-8`) **for LTBS models**
    /// (whose `g = ln(f)` covariance Hessian needs it); non-LTBS models keep
    /// `inner_tol`, so their SEs are byte-identical. Set explicitly to opt any model
    /// in (e.g. `cov_inner_tol = 1e-11` for the #654 heavily-censored M3 + IOV case)
    /// or to override the LTBS default. See [`FitOptions::effective_cov_inner_tol`].
    pub cov_inner_tol: Option<f64>,
    /// RK45 ODE solver relative tolerance (`[fit_options] ode_reltol`, or via
    /// `ferx_fit(settings = list(ode_reltol = ...))`). Default `1e-4`. Only
    /// affects ODE models. The default reproduces analytical closed forms in
    /// PRED to ~1e-4, but the FOCE OFV amplifies solver error, so a tighter
    /// value (e.g. `1e-10`) is needed for the ODE-form OFV to match the
    /// analytical OFV. Copied onto `OdeSpec::solver_opts` via
    /// [`CompiledModel::sync_ode_solver_opts`] at parse time, and carried to the integrator
    /// for a programmatic `fit` by `FitOptions::ode_solver_override` — which
    /// also states the one rule worth knowing: a field left at its default is read as "no
    /// opinion" and yields to a model file that pinned one (#1212).
    pub ode_reltol: f64,
    /// RK45 ODE solver absolute tolerance (`[fit_options] ode_abstol`).
    /// Default `1e-6`, which `fit()` scales down when the observations or doses are smaller
    /// than 1 and the user did not set the key (#2960). See [`FitOptions::ode_reltol`].
    pub ode_abstol: f64,
    /// RK45 ODE solver maximum step count per integration segment
    /// (`[fit_options] ode_max_steps`). Default `10000`. Raise if a tight
    /// `ode_reltol` exhausts the step budget on stiff multi-compartment
    /// segments. See [`FitOptions::ode_reltol`].
    pub ode_max_steps: usize,
    /// ODE stepper (`[fit_options] ode_method`). Default
    /// [`Auto`](crate::ode::OdeMethod::Auto) (#978) — an a-priori Jacobian eigenvalue probe
    /// picks the stepper per integration segment, keeping the explicit
    /// [`Rk45`](crate::ode::OdeMethod::Rk45) on everything that is not stability-limited.
    /// Naming a method pins it and skips the probe; `rk45` reproduces the pre-#978 default
    /// exactly. The stiff alternatives (`rosenbrock23`, `rodas4`, `rodas5p`) are
    /// linearly-implicit; see [`crate::ode::OdeMethod`] for when they pay and which
    /// integration paths honour them. Copied onto `OdeSpec::solver_opts` via
    /// [`CompiledModel::sync_ode_solver_opts`], alongside the tolerances.
    pub ode_method: crate::ode::OdeMethod,
    /// Abort an ODE segment once this many of its steps have clamped at the solver's
    /// minimum step size (`[fit_options] ode_stiff_abort_after`, #708/#1080). Default
    /// `None` — grind on to [`ode_max_steps`](Self::ode_max_steps), the pre-#1080
    /// behaviour.
    ///
    /// A clamp means the step failed its error test and was accepted anyway because `dt`
    /// could not shrink further, i.e. the segment is stability-limited rather than
    /// accuracy-limited. Setting a budget bounds what such a segment costs; the tail it
    /// did not integrate is freeze-padded with the last state, so this is a
    /// cost/accuracy trade, not a free win — the fit's ODE-solver warning reports how
    /// many segments were cut short. Prefer `ode_method = auto` (the default) or a named
    /// stiff method first; reach for this when a fit is grinding and you want it to say
    /// so quickly. Copied onto `OdeSpec::solver_opts` via
    /// [`CompiledModel::sync_ode_solver_opts`].
    pub ode_stiff_abort_after: Option<u32>,
    /// Let `ode_method = auto` change stepper **inside** an integration segment, not only at
    /// its start (`[fit_options] ode_auto_switch`, #1080 Part C). Default `true`; ignored
    /// under a named `ode_method`, which is pinned.
    ///
    /// The a-priori probe reads the Jacobian at the segment's entry state, which is the state
    /// a binding model looks least stiff at — both factors of `KON · C · R` are zero when the
    /// dose lands. With this on, the probe is re-read every 25 accepted steps and the stepper
    /// is swapped in place when the verdict changes, keeping the state integrated so far.
    /// Setting it to `false` restores one method per segment, chosen at its start. Copied onto
    /// `OdeSpec::solver_opts` via [`CompiledModel::sync_ode_solver_opts`].
    pub ode_auto_switch: bool,
    /// Whether an ODE fit re-scores its OFV one decade tighter after the estimates and warns
    /// with `W_ODE_OFV_NOT_SETTLED` when it moves (`[fit_options] ode_ofv_check`, #2994).
    /// Default `true`. The check re-finds every subject's EBEs twice, so on a run that only
    /// scores a model at given estimates (`maxiter = 0`) it can cost as much as the
    /// evaluation. With `false` the fit says so (`W_ODE_OFV_SETTLEMENT_UNCHECKED`) instead of
    /// leaving a silent gap. Read from the stage that owns the published OFV (#3157).
    pub ode_ofv_check: bool,
    pub run_covariance_step: bool,
    /// When `true` (the default) and the model is in analytic-covariance scope, the
    /// covariance R-matrix is the **exact analytic Hessian** of the FOCE/FOCEI marginal
    /// (#436), assembled from third-order sensitivities instead of second-differencing the
    /// reconverged objective. Out-of-scope models fall back to the finite-difference stencil
    /// regardless — it is correct for everything — so this key only ever chooses between two
    /// routes to the same quantity. Set `false` to force finite differences.
    pub analytic_cov_hessian: bool,
    /// *Initial* relative step size for the finite-difference Hessian in the
    /// covariance step. The actual step for parameter i is
    /// `fd_hessian_step * (1 + |x_hat[i]|)`. Default `1e-2`. ferx halves this
    /// automatically (up to 8×) if a diagonal stencil comes back non-finite, so
    /// manual tuning is rarely needed for overflow. Decrease it (e.g. `1e-3`) on a smooth,
    /// tightly reconverged objective, where the stencil's O(h²) truncation bias dominates
    /// (SE(ρ̂) 0.30% low at the default on the `car1` residual-correlation anchor, #1975);
    /// keep or raise it where EBE-reconvergence noise, which grows as h shrinks, dominates.
    ///
    /// A fit with a `profile`d θ level block steps its structural (`A_p`) covariance
    /// stencil at `3e-3` unless this is set ([`Self::fd_hessian_step_set`]). Its profile
    /// objective's FD Hessian is ~10× further from the exact one than the unprofiled stencil
    /// at the same step. The θ × level block keeps this step.
    pub fd_hessian_step: f64,
    /// Whether `fd_hessian_step` was set explicitly rather than left at its default. The
    /// parser sets it with the key. It exists so a profiled fit's covariance step can take
    /// its own default step and still honour an explicit one, including an explicit `1e-2`.
    /// A caller that builds `FitOptions` and sets `fd_hessian_step` itself sets this too,
    /// or a profiled fit ignores the value.
    pub fd_hessian_step_set: bool,
    /// What to do when the covariance Hessian is non-positive-definite.
    ///
    /// Not FD-specific despite the historical wording elsewhere: the non-PD branch runs on
    /// whichever `R` was assembled, so it applies equally to the exact analytic R-matrix
    /// (see [`analytic_cov_hessian`](Self::analytic_cov_hessian)).
    /// Default [`CovarianceFallback::None`] leaves the covariance step as failed.
    /// [`CovarianceFallback::Sir`] runs SIR with a fallback proposal covariance
    /// built from the rectified (`|eigenvalue|`) Hessian, inflated 4×.
    pub covariance_fallback: CovarianceFallback,
    /// Which covariance estimator to assemble, mirroring NONMEM `$COV MATRIX=`.
    /// Default [`CovarianceMethod::Hessian`] (`R⁻¹`). [`CovarianceMethod::CrossProduct`]
    /// (`S⁻¹`) and [`CovarianceMethod::Sandwich`] (`R⁻¹SR⁻¹`) add the per-subject
    /// score cross-product `S`; currently supported for FOCEI, FOCE, IOV and mixture fits.
    pub covariance_method: CovarianceMethod,
    /// Whether `covariance_method` was set explicitly rather than left at its
    /// default. Exists only so the high-dimension routing guard (#1064) can
    /// tell "the user asked for `MATRIX=R`" from "nobody said anything": at a
    /// few hundred free parameters the FD-of-OFV `R` matrix reconverges every
    /// subject's EBEs at each of `2·n²` objective evaluations, so a *defaulted*
    /// `Hessian` routes to the cross-product and an explicit one is honoured
    /// with a warning about the cost.
    pub covariance_method_set: bool,
    /// The η–ε interaction flag a stage whose method does not fix it inherits
    /// (Gauss-Newton, Laplace, …); FOCE and FOCEI override it per stage through
    /// `interaction_for`, so read it through that rather than directly (#1710).
    /// `tests/interaction_for_is_the_one_resolver.rs` fails on a new production read
    /// of the field outside its allow-list (#1727).
    pub interaction: bool,
    pub verbose: bool,
    /// Outer-loop (population parameter) optimizer. Defaults to
    /// [`Optimizer::Auto`], which picks `nlopt_lbfgs` when the analytic FOCE/FOCEI
    /// gradient is available and `bobyqa` when only finite differences are (#490).
    pub optimizer: Optimizer,
    /// Inner-loop (EBE) optimizer. `Auto` keeps the size-based default; any other
    /// value pins the inner solver with no dimension-based switching.
    pub inner_optimizer: InnerOptimizer,
    /// Compute a finite-difference gradient at the reported estimates when the
    /// outer optimizer supplied none of its own — i.e. for a derivative-free
    /// NLopt run (BOBYQA). Default `true` (#997 §1).
    ///
    /// This is a *reporting* quantity: it is computed once, after the fit, and
    /// never steers the optimizer. It exists because `converged = true` from a
    /// derivative-free run is otherwise unfalsifiable — there is nothing in the
    /// result to distinguish "the objective stopped moving" from "the optimizer
    /// stopped moving". Cost is `2·n_free` objective evaluations, the same as a
    /// single gradient step of the optimizers that report one for free.
    ///
    /// Set `false` to skip it when that cost is not worth paying (a large ODE
    /// model whose every objective evaluation is seconds). The fit is otherwise
    /// bit-identical either way — nothing downstream reads `final_gradient`.
    pub report_final_gradient: bool,
    /// Read by nothing. It was never a `[fit_options]` key, and no optimizer takes its
    /// L-BFGS history length from it. The field goes at the next minor release, with
    /// `gn_lambda` (#1841).
    #[deprecated(since = "0.5.0", note = "never read; removed at the next minor release (#1841)")]
    pub lbfgs_memory: usize,
    /// Run a gradient-free global pre-search (NLopt GN_CRS2_LM) before local optimization.
    pub global_search: bool,
    /// Max evaluations for the global pre-search (0 = auto).
    pub global_maxeval: usize,
    // SAEM-specific options
    /// Length of SAEM's exploration phase (step size γ = 1).
    ///
    /// `None` (the default, `n_exploration` absent from the model file) ends the
    /// phase by NONMEM's termination test with an autocorrelation-chosen interval:
    /// at least [`Self::saem_exploration_min`] iterations, then as soon as no
    /// tracked trajectory (complete-data −log L, θ, Ω, σ) shows a significant trend
    /// over its latest ten spaced iterates, but never beyond
    /// [`Self::saem_exploration_max`]. `Some(n)` — `n_exploration = n` — is a
    /// fixed length and takes precedence over both bounds. The length a run
    /// used is reported in [`FitResult::saem_n_exploration_used`].
    pub saem_n_exploration: Option<usize>,
    /// Minimum exploration length under the automatic stop (default 150, the
    /// former fixed length and Monolix's minimum). Ignored when
    /// `saem_n_exploration` is `Some`.
    pub saem_exploration_min: usize,
    /// Maximum exploration length under the automatic stop (default 4000, NONMEM's
    /// `NBURN` under `AUTO=1`). Ignored when `saem_n_exploration` is `Some`.
    pub saem_exploration_max: usize,
    pub saem_n_convergence: usize,
    /// Independent η chains per subject in SAEM (default `2`, NONMEM's `ISAMPLE=2`).
    /// Each SAEM iteration draws one η per chain and the sufficient statistics and
    /// M-step use all of them, which lowers the Monte Carlo noise of every
    /// iteration. Implemented as Monolix describes its chains: the dataset is
    /// replicated `n` times for the SAEM iterations, and the final EBEs, OFV and
    /// covariance step use the original subjects. `1` is the single-chain SAEM.
    pub saem_n_chains: usize,
    /// The SAEM E-step's kernels, as counts per chain per iteration (#2986): any combination,
    /// run in the fixed order `hmc, nuts, mala, m1, imh, m1b, m2, m3`, every one of them leaving the
    /// subject's conditional posterior invariant. A count left `None` is taken from the
    /// [`Self::saem_kernel`] preset (see [`SaemKernel`]); a count set here overrides it.
    /// `0` turns a kernel off. Ignored under the legacy presets `rw` and `imh`.
    ///
    /// `m1`: independence proposals from the population density `N(0, Ω)` (NONMEM
    /// `ISAMPLE_M1`).
    pub saem_isample_m1: Option<usize>,
    /// `imh`: f-SAEM independence proposals from the subject's Laplace approximation
    /// `N(η̂_i, c·Γ_i)` (Karimi, Lavielle & Moulines 2020), refreshed every
    /// `saem_imh_refresh` iterations, during exploration only (the f-SAEM authors' practice;
    /// #2986). Where the model is outside its scope its count runs as `m1`.
    pub saem_isample_imh: Option<usize>,
    /// `m1b`: independence proposals from the chain's running conditional mean and covariance
    /// (NONMEM `ISAMPLE_M1B`).
    pub saem_isample_m1b: Option<usize>,
    /// `hmc`: preconditioned Hamiltonian Monte Carlo transitions on the AD engine's exact
    /// η-gradient (joint with κ under IOV). A chain the engine gives no gradient for runs two
    /// `m2` and two `m3` moves in their place that iteration.
    pub saem_isample_hmc: Option<usize>,
    /// `nuts`: No-U-Turn transitions, otherwise as `hmc`.
    pub saem_isample_nuts: Option<usize>,
    /// `mala`: preconditioned Metropolis-adjusted Langevin transitions — one leapfrog step,
    /// the proposal `η + ½ε²·M⁻¹(−∇U) + ε·L·ξ` — with their own step size, adapted towards
    /// an acceptance probability of 0.574; otherwise as `hmc`.
    pub saem_isample_mala: Option<usize>,
    /// `m2`: block random-walk proposals `η + s·chol(Ω)·z` (NONMEM `ISAMPLE_M2`).
    pub saem_isample_m2: Option<usize>,
    /// `m3`: componentwise random-walk sweeps (NONMEM `ISAMPLE_M3`).
    pub saem_isample_m3: Option<usize>,
    /// [`SaemKernel::Nonmem`]: target acceptance of the random-walk kernels (NONMEM
    /// `IACCEPT`, default 0.4).
    pub saem_iaccept: f64,
    /// [`SaemKernel::Nonmem`]: NONMEM's `MCETA` for SAEM — when larger than `isample_m1`,
    /// kernels M1, M2 and M3 each run this many proposals on the **first** iteration, a
    /// robust initial search for each subject's η (NONMEM 7.5; `AUTO=2` uses 100). `0`
    /// (the default, NONMEM's) leaves the first iteration like every other.
    pub saem_mceta: usize,
    /// Exponent `α` of the convergence-phase SA step `γ_k = (k − K₁)^-α`
    /// (#3433). Default `0.6`; `1.0` is the classical Robbins–Monro `1/(k − K₁)`
    /// that ferx used before.
    ///
    /// When the fraction of missing information `r` is high, `1/k` forgets the
    /// state the exploration phase ended in only like `k^-(1−r)`, so that
    /// state's noise stays in the estimate (a frailty ω² on the
    /// `rtte_exponential` anchor sat 2.5 seed-SE below the exact MLE). A
    /// slower-decaying step forgets it faster, at the price of noisier
    /// iterates. Must be in `(0.5, 1]`.
    pub saem_step_exponent: f64,
    /// Number of block-kernel MH proposals per subject per SAEM outer
    /// iteration, or `0` — the default, written `n_mh_steps = auto` in a model
    /// file — to size it from the dataset.
    ///
    /// The automatic rule is `estimation::saem::auto_n_mh_steps`: `2.5`
    /// proposals per observation per subject per η, clamped to `[6, 20]`.
    /// A dataset dense enough to reach the cap keeps exactly the pre-#1459
    /// fixed default of 20; a sparse one — where the step-scale controller
    /// holds the kernel at its acceptance target and every extra proposal is
    /// linear cost for no extra mixing — gets 6 or 7, for 29–41 % less CPU at
    /// indistinguishable estimates on four real datasets (#1459).
    ///
    /// The componentwise sweep count `max(2, n_mh_steps / n_eta)`
    /// (`estimation::saem::componentwise_sweeps`)
    /// is derived from the *resolved* value (the kernel is skipped entirely for
    /// single-η models); together the two keep a block Ω from collapsing to a
    /// near rank-1 correlation matrix (#191).
    ///
    /// Set an explicit count to override the rule: raise it (30–50) when the
    /// acceptance diagnostic shows the chain far from target or the M-step
    /// still tracking correlated samples, lower it for the older/faster
    /// behaviour on a simple well-identified model.
    ///
    /// **`method = bayes` reads this option but not the rule**: under `auto` its
    /// η block keeps the historical fixed count of 20. The rule is calibrated on
    /// SAEM quantities, and what makes a low count safe there is SAEM's
    /// componentwise kernel, which that sampler does not run — see
    /// `estimation::saem::resolve_n_mh_steps_bayes`. An explicit count applies
    /// to both.
    pub saem_n_mh_steps: usize,
    /// Iterations between step-scale adaptations under
    /// [`ScaleAdaptation::Interval`]. Also governs the κ (IOV) scales under
    /// either rule — see [`FitOptions::saem_scale_adaptation`].
    pub saem_adapt_interval: usize,
    /// How the primary-block and componentwise MH step scales are adapted.
    ///
    /// Defaults to [`ScaleAdaptation::Interval`], the historical rule, so an
    /// existing fit's estimates do not change. [`ScaleAdaptation::RobbinsMonro`]
    /// is opt-in via `[fit_options] scale_adaptation = robbins_monro`; it
    /// reaches a target rate the interval rule cannot, but it is not a free
    /// win on every model — see the SAEM docs page.
    ///
    /// The **κ (IOV) scales stay on the interval rule under both settings**,
    /// which is a scope limit rather than a claim: the per-occasion kernel
    /// makes one proposal per occasion per iteration, so a single iteration's
    /// rate for one subject is a ratio of small integers, and the
    /// Robbins-Monro arm has not been measured there. The block and
    /// componentwise kernels have `n_mh_steps` and `n_cw_sweeps` proposals per
    /// iteration to average over.
    pub saem_scale_adaptation: ScaleAdaptation,
    /// Dead band on the acceptance rate for [`ScaleAdaptation::RobbinsMonro`],
    /// set via `[fit_options] scale_deadband = <lo>,<hi>`. Defaults to
    /// `0.15,0.60` (`types::DEFAULT_SCALE_DEADBAND`) since #1449; `None`
    /// (`scale_deadband = none`) steps the scale on every iteration, which is
    /// the unbanded Robbins-Monro rule of #1444.
    ///
    /// With `Some((lo, hi))` the step is skipped whenever that iteration's
    /// acceptance rate lies in `[lo, hi]` **inclusive**, for both the primary
    /// block kernel (target 0.40) and each componentwise coordinate (target
    /// 0.44); outside the band the ordinary Robbins-Monro step applies. The
    /// band is one absolute acceptance window shared by both kernels, not a
    /// distance from each kernel's own target.
    ///
    /// The motivating case is a chain that *starts* near target: driving it
    /// exactly onto the nominal 0.40 has been measured to make the final
    /// estimate worse (the pembrolizumab bench of #1449, 0.45 → 0.42 and a
    /// worse importance-sampling −2 log L), while the chains Robbins-Monro
    /// exists for sit at 2–4 %. A band leaves the first alone and still
    /// rescues the second.
    ///
    /// Note what a *wide* band does: the rule only ever fires on rates outside
    /// it, so a band wider than the spread of the per-iteration rate freezes
    /// the scales instead of disabling the dead band. `scale_deadband = none`
    /// (or an empty band, `lo == hi`) is the spelling that restores plain
    /// Robbins-Monro; a band covering all of `[0, 1]` is rejected by the
    /// parser for exactly that reason.
    ///
    /// A band set **here** rather than in a model file skips that validation,
    /// so `run_saem` puts it through
    /// `estimation::saem::sanitize_scale_deadband` first: an empty, reversed,
    /// out-of-range or everything-covering band is dropped (leaving the
    /// unbanded rule) with a warning in `FitResult.warnings`, rather than
    /// freezing the step scales for the whole fit.
    ///
    /// Ignored under [`ScaleAdaptation::Interval`], which has no per-iteration
    /// step to skip.
    pub saem_scale_deadband: Option<(f64, f64)>,
    /// Optional exploration-phase cap on the stochastic-approximation step for
    /// the **numerical θ/σ M-step** (issue #1011); `None` uses the model-keyed
    /// default of `estimation::saem::default_mstep_damping`: `1.0` — **off** —
    /// since #1415, except for a model with `iiv_on_ruv`, which keeps #1011's
    /// `0.03` (the one shape on which the undamped channel was measured to
    /// drift).
    ///
    /// Below `1.0` the M-step result is blended in as `θ ← θ + γ_θ·(θ* − θ)`
    /// during exploration and averaged at the convergence-phase step
    /// `γ = (k−k1)^-α` (see [`FitOptions::saem_step_exponent`]) after that,
    /// instead of assigned. That cap divides the number of EM steps the
    /// exploration phase amounts to, and was measured (#1415) to hold every
    /// theta with no ETA near its initial estimate rather than estimate it;
    /// it is kept as an opt-in for the FREM `iiv_on_ruv` shape of #1011, where
    /// the undamped channel drifts. Smaller damps harder. Must be in `(0, 1]`.
    ///
    /// Ignored when the numerical M-step has no θ to estimate (every θ
    /// mu-referenced or `FIX`), and for mixture models — see
    /// `estimation::saem::damps_numerical_mstep`.
    pub saem_mstep_damping: Option<f64>,
    /// Which solver moves the numerical θ/σ M-step (#1458). Defaults to
    /// [`SaemMstepSolver::Bobyqa`], the historical single-draw re-maximisation,
    /// so an existing fit's estimates do not change.
    pub saem_mstep_solver: SaemMstepSolver,
    /// Optimizer of the numerical θ/σ M-step, shared by SAEM (`bobyqa` solver),
    /// IMP and IMPMAP. Defaults to [`MstepOptimizer::Auto`]: Fisher scoring where the
    /// model is in its scope, BOBYQA run to its tolerance elsewhere.
    /// `[fit_options] mstep_optimizer`.
    pub mstep_optimizer: MstepOptimizer,
    /// Number of E-step draws the **`bobyqa`** M-step objective is averaged over
    /// (#1458). `1` (the default) is the historical single-draw objective.
    ///
    /// `K > 1` evaluates the frozen-η objective as the mean over this
    /// iteration's η draw and the previous `K − 1` iterations' draws, so the
    /// maximiser it returns is the maximiser of an average rather than the
    /// average of maximisers — the Jensen bias of the single-draw path falls
    /// roughly as `1/K`. The cost is `K` times the M-step's objective
    /// evaluations, and the saving is real only when consecutive draws
    /// decorrelate; under the default sticky random-walk E-step they largely do
    /// not. Ignored under [`SaemMstepSolver::ScoreSa`], whose Robbins-Monro
    /// average already spans every past draw.
    ///
    /// Restricted to the same non-IOV, non-mixture scope as `score_sa`; outside
    /// it the fit falls back to `K = 1` with a warning.
    pub saem_mstep_draws: usize,
    /// Number of initial exploration iterations during which the BSV/IOV Ω
    /// M-step is suppressed (Ω held at its initial value) while the MH chain
    /// warms up. Prevents the iteration-1 Ω collapse on sparse data, where a
    /// cold-start chain (η = 0, few MH steps) yields a tiny `(1/N)Σηηᵀ` that
    /// the γ=1 M-step would otherwise install as Ω, starving the proposal.
    /// Clamped to the exploration length (the minimum under the automatic stop) at use. `0` disables the burn-in.
    pub saem_omega_burnin: usize,
    /// Parameter-expanded SAEM (PX-SAEM; Lavielle & Meza 2007), `[fit_options]
    /// saem_px`. After each Ω sufficient-statistic update, every eligible η
    /// (mu-referenced, diagonal, not FIX) is rescaled by the factor that best
    /// explains the data at the current draws, and Ω's statistic with it. This
    /// moves the scale of η at the rate the data dictate rather than at EM's
    /// `1 − r`, which is what makes Ω slow under high missing information. Default
    /// `false`; see `docs/estimation/saem.qmd` (#3495).
    pub saem_px: bool,
    pub saem_seed: Option<u64>,
    /// Run a post-fit conditional-distribution pass after SAEM converges.
    ///
    /// When `true`, after the population parameters are fixed the existing MH
    /// kernels are re-run per subject (warm-started at the EBE mode) and the
    /// draws are *accumulated* to estimate each subject's conditional mean and
    /// SD of η — the analogue of saemix `conddist.saemix` / Monolix's
    /// "Conditional Distribution" task. Default `false` (mode-only output,
    /// unchanged behaviour). See `docs/estimation/saem.qmd` (#257).
    pub saem_conddist: bool,
    /// Number of retained MH sweeps per subject in the conditional-distribution
    /// pass (after burn-in). Larger values tighten the conditional mean/SD
    /// estimates at linear wall cost. Only used when `saem_conddist = true`.
    pub saem_conddist_nsamp: usize,
    /// Burn-in sweeps discarded before accumulation in the conditional-
    /// distribution pass, to forget the EBE-mode warm start. Only used when
    /// `saem_conddist = true`.
    pub saem_conddist_burnin: usize,
    /// Retain the raw per-subject draws (not just mean/SD) from the
    /// conditional-distribution pass on the result. Adds
    /// `n_subjects * nsamp * n_eta * 8` bytes; default `false`.
    pub saem_conddist_keep_samples: bool,
    /// Number of leapfrog steps per HMC proposal in the SAEM E-step.
    /// `0` (default) uses the Metropolis-Hastings random-walk sampler.
    /// A positive value (e.g. `3`) enables HMC; requires an analytical PK
    /// model (the HMC `∂NLL/∂η` is the `Dual2` analytic gradient) — falls
    /// back to MH otherwise.
    pub saem_n_leapfrog: usize,
    /// The SAEM E-step's primary kernel, set via `[fit_options] saem_kernel`
    /// (#1449). Defaults to [`SaemKernel::Nonmem`], NONMEM's four η kernels (#2986);
    /// [`SaemKernel::RandomWalk`] is the historical block random walk and
    /// [`SaemKernel::Imh`] the opt-in f-SAEM independent Metropolis-Hastings kernel. See
    /// [`SaemKernel`] for when each pays.
    pub saem_kernel: SaemKernel,
    /// Parameter-expanded Omega update, `[fit_options] saem_px_omega` (default `off`); see
    /// [`SaemPx`].
    pub saem_px_omega: SaemPx,
    /// Independent-MH proposals per subject per SAEM iteration under
    /// [`SaemKernel::Imh`] (`[fit_options] saem_imh_proposals`). Each costs one
    /// individual-NLL evaluation; they **replace** the `n_mh_steps` block
    /// random-walk proposals, while the componentwise sweep still runs. Default
    /// 2. Must be ≥ 1.
    pub saem_imh_proposals: usize,
    /// SAEM iterations between rebuilds of a subject's cached IMH proposal
    /// `(η̂_i, Γ_i)` (`[fit_options] saem_imh_refresh`). Default 5. A stale
    /// proposal costs sampling efficiency, never correctness — an
    /// independence sampler targets the current conditional for any proposal
    /// fixed before the move, and a refresh starts from the previous centre (or
    /// the prior mean), never from the chain's current η — while a refresh costs
    /// one analytic η-gradient and one η-Jacobian. A subject whose refresh
    /// declines takes the random walk and retries after the same interval. Rebuilding every iteration (`1`) was measured to be a net
    /// loss; 5–10 is the win. Must be ≥ 1.
    pub saem_imh_refresh: usize,
    /// Weight `α` of the **defensive** prior component of the IMH proposal,
    /// `q = (1 − α)·N(η̂, c·Γ) + α·N(0, Ω)` (`[fit_options]
    /// saem_imh_defensive`). Default 0.05; must lie in `[0, 0.5]`.
    ///
    /// Without it a pure Laplace proposal can be *correctly* stuck: when
    /// `CL = TVCL·e^η` meets informative data the conditional is far flatter
    /// than its own curvature at the mode, the chain's starting point `η = 0`
    /// can sit 20 proposal SDs out while scoring only ~15 objective units above
    /// the mode, and the sampler rejects every proposal for the whole run
    /// (measured: 0 of 200 accepted). Mixing in the prior bounds the importance
    /// ratio and restores acceptance. `0` disables it.
    pub saem_imh_defensive: f64,
    /// Information gate on [`SaemKernel::Imh`]: the fewest mean observations
    /// per subject **per random effect** at which the kernel runs
    /// (`[fit_options] saem_imh_min_obs_per_eta`). Default 2.0; `0` disables
    /// the gate. Below it the fit uses the random walk, with a warning.
    ///
    /// f-SAEM's premise is a conditional `p(η_i | y_i)` much narrower than the
    /// prior. With fewer observations than random effects it barely is, and the
    /// kernel is affordable but unhelpful: measured at 0.9 obs/η (vancomycin) it
    /// moved the estimate further from a long-run reference, while at 2.3–3.7
    /// (busulfan, warfarin) it helped. It is a population mean on purpose: one
    /// kernel for the whole run, not one per subject depending on how many
    /// samples each happened to give.
    pub saem_imh_min_obs_per_eta: f64,
    // Bayes (Gibbs-within-HMC) options — see EstimationMethod::Bayes.
    /// Number of warmup (burn-in + adaptation) sweeps per chain, discarded from
    /// the reported posterior. HMC step size / leapfrog count adapt during this
    /// phase. Default 1000.
    pub bayes_warmup: usize,
    /// The prior on each Ω block under `method = bayes` (#1716). The inverse Wishart is the
    /// conjugate default; Wishart and LKJ (on the correlation, with the same
    /// inverse-gamma margins on the variances) move every block by Metropolis instead.
    pub bayes_omega_prior: OmegaPrior,
    /// Number of post-warmup sampling sweeps retained per chain (before
    /// thinning). Default 1000.
    pub bayes_iters: usize,
    /// Number of independent chains (run with distinct seeds; used for
    /// split-R̂ / cross-chain diagnostics). Default 4.
    pub bayes_chains: usize,
    /// Keep every `bayes_thin`-th sampling draw. `1` (default) keeps all draws.
    pub bayes_thin: usize,
    /// Base RNG seed for the Bayes sampler. Chain `c` uses a seed derived from
    /// this. `None` draws a nondeterministic seed.
    pub bayes_seed: Option<u64>,
    /// Read by nothing. Gauss-Newton has used a trust region, not Levenberg-Marquardt
    /// damping, since 0.1.0 (#68), so there is no damping factor for this to set. The
    /// `[fit_options]` key is still parsed and draws a warning (#1841); the key and this
    /// field go at the next minor release.
    #[deprecated(
        since = "0.5.0",
        note = "has no effect: Gauss-Newton has used a trust region since 0.1.0; \
                the field is removed at the next minor release (#1841)"
    )]
    pub gn_lambda: f64,
    /// L2 (weight-decay) regularization strength for `[covariate_nn]` weights
    /// (NN-only). Adds `nn_l2_lambda · Σ wᵢ²` over the network **weight** blocks
    /// (biases excluded) to the population objective the optimizer minimizes,
    /// with the matching analytic gradient term. `0.0` (default) is a strict
    /// no-op — existing fits stay byte-identical. Reported `ofv`/AIC/BIC remain
    /// the unpenalized −2LL. Set via `[fit_options]` key `nn_l2`.
    pub nn_l2_lambda: f64,
    /// Smoothness (curvature) regularization strength for `[covariate_nn]`
    /// outputs (NN-only). Penalizes the finite-difference 2nd derivative of each
    /// output along each input's marginal partial-dependence curve (z-scored
    /// input space, other inputs at median), adding `nn_smooth_lambda · Σ C²` to
    /// the optimizer objective with its analytic gradient. Punishes wiggles,
    /// leaving monotone slopes free. `0.0` (default) is a strict no-op. Reported
    /// `ofv`/AIC/BIC remain the unpenalized −2LL. Set via `[fit_options]` key
    /// `nn_smooth`.
    pub nn_smooth_lambda: f64,
    // SIR options
    pub sir: bool,
    pub sir_samples: usize,
    pub sir_resamples: usize,
    pub sir_seed: Option<u64>,
    /// When `true` and SIR is enabled, the resampled packed parameter vectors
    /// are retained on `FitResult.sir_resamples_packed` for downstream use by
    /// `simulate_with_uncertainty()`. Adds `n_resamples * n_packed * 8` bytes
    /// to the result; default `false`.
    pub sir_keep_samples: bool,
    /// When `true` and SIR is enabled, the per-draw record of the SIR run
    /// (every proposal draw, its ΔOFV, weight and outcome, and the resampling
    /// order) is retained on `FitResult.sir_diagnostics` (#3540). Adds about
    /// `sir_samples * (n_packed + 6) * 8` bytes to the result (about 170 KB at
    /// the default 1000 draws of 15 parameters); default `true`, since that is
    /// small. Set `false` to drop it from a large run.
    /// Set via `[fit_options]` key `sir_keep_diagnostics`.
    pub sir_keep_diagnostics: bool,
    /// Degrees of freedom for the Student-t SIR proposal distribution.
    /// Heavier tails than the normal improve ESS for parameters near boundaries
    /// (omega variances, constrained thetas). Default 5.0 follows Dosne (2017).
    /// `f64::INFINITY` (`sir_df = normal` / `mvn` in `[fit_options]`) selects the
    /// multivariate-normal proposal itself (#1819).
    pub sir_df: f64,
    /// The scale SIR's target is flat on — see [`SirScale`]. Default
    /// [`SirScale::Packed`] (#1723). Set via `[fit_options]` key `sir_scale`.
    pub sir_scale: SirScale,
    // Importance-sampling options (consumed by the `Imp` chain stage; ignored
    // otherwise). By default `imp` is a Monte-Carlo EM **estimator** matching
    // NONMEM `METHOD=IMP`: the conditional mode + first-order variance are found
    // only on the first iteration, then the proposal is re-centered from the
    // previous iteration's importance-sample mean/covariance, and θ/Ω/σ are
    // updated from the importance-weighted posterior moments each iteration. Set
    // `imp_eval_only = true` (NONMEM `EONLY=1`) to instead evaluate
    // `−2 log L = −2 Σᵢ log ∫ p(yᵢ|η,θ)p(η|θ) dη` at the fixed input parameters
    // without updating them.
    /// Gauss–Hermite nodes **per random effect** for `method = laplace` and
    /// `method = focei` (#251). **Default 1.**
    ///
    /// `n_agq = 1` is the classical single-point method (Laplace under the exact anchor,
    /// FOCEI under the Gauss-Newton anchor). `n_agq > 1` is adaptive Gauss–Hermite
    /// quadrature: it refines the marginal toward the exact integral and is what makes the
    /// exact-anchor path unbiased on strongly non-Gaussian integrands. The tensor grid costs
    /// `n_agq^n_eta` likelihood evaluations per subject per outer iteration, so raise it
    /// deliberately — odd values are conventional (they keep a node exactly at the mode).
    /// Capped by [`crate::estimation::gauss_hermite::MAX_AGQ_NODES`], with the *grid* additionally
    /// capped by `crate::estimation::agq::MAX_AGQ_GRID`.
    pub n_agq: usize,

    // ---- Variational inference (`method = vi`) ----
    /// Maximum Adam iterations ("epochs"). Default 25000.
    ///
    /// This is a **ceiling, not a budget**: the run stops as soon as the objective has
    /// settled on a windowed moving average and a Polyak averaging window has been
    /// collected after that point, so an easy fit costs a second or two and only a hard
    /// one approaches the cap. A single-iteration improvement test is deliberately *not*
    /// used — the ELBO is a Monte-Carlo estimate and such a test would stop on noise.
    /// `FitResult::vi.n_iterations` reports what actually ran, and `.converged` whether
    /// the objective had in fact settled.
    ///
    /// The default was 1000 before the warfarin/NONMEM anchor showed that even a small,
    /// benign dataset (32 subjects, 3 etas) needs tens of thousands of iterations to
    /// reach the FOCEI minimum — at 1000 it stopped with σ² 159× too large. Early
    /// stopping is what makes a ceiling this high free for the easy cases.
    pub vi_iters: usize,
    /// Monte-Carlo draws per subject per iteration. Default 32.
    ///
    /// Janssen et al. use 3, and their supplementary Table 2 reports 1 loses no accuracy
    /// at roughly three times the throughput. Two anchors here disagree, and both fail
    /// the same way — a fit that stops early and reports success at a visibly worse
    /// point, rather than one that is obviously broken:
    ///
    /// * **warfarin vs the NONMEM FOCEI reference**: `σ²` lands +220% at 3 draws, +72%
    ///   at 8, +39% at 16 and +20% at 32, while `θ` and `Ω` move by under 0.25%
    ///   throughout. The residual-error estimate is the Monte-Carlo-limited one.
    /// * **IOV recovery at K=4**: at 3 draws `TVCL` comes back 0.85 against a true 1.0
    ///   and `σ` 0.137 against 0.10, with `converged: true` after 2500 iterations; at 8
    ///   draws every parameter is indistinguishable from SAEM and FOCEI on the same data.
    ///
    /// That is the settling criterion behaving correctly — it asks whether the remaining
    /// drift is distinguishable from noise, and at 3 draws it is not, while the objective
    /// is still moving. Raising the draws lowers the noise floor rather than papering
    /// over it.
    ///
    /// # Why the default is 32 and not 8
    ///
    /// This draw count sets the noise floor the settling test measures against, so it does
    /// not merely make a fit noisier — it decides *where the fit stops*, and therefore what
    /// gets certified. Measured on `data/warfarin.csv` (~1% proportional residual) against
    /// AGQ (`n_agq = 9`: `σ = 0.010565`, OFV `−285.977`) and FOCEI (identical `σ`):
    ///
    /// | draws | `σ` | vs AGQ | OFV | gap |
    /// |---|---|---|---|---|
    /// | 8 | 0.013810 | +31% | −276.335 | 9.64 |
    /// | 32 | 0.011657 | +10% | −284.554 | 1.42 |
    /// | 128 | 0.011115 | +5% | −285.606 | 0.37 |
    ///
    /// At 8 the fit is wrong by a margin that matters — and, crucially, *not always
    /// flagged*: the drift check only demotes a run still descending when it stops, and at
    /// 8 draws the run can instead settle at a biased fixed point of the sampled objective
    /// where the trace tail has genuinely plateaued and `elbo_tightness_ratio` reads a
    /// healthy `0.989`. With `vi_seed = 99` and otherwise default options that returned
    /// `converged: true` at `σ = 0.013761`, 9.4 OFV units short. A default must not certify
    /// that. At 32 no seed tried certified a materially wrong fit (`σ` +10% on the three
    /// that converged; a bad-basin seed was correctly reported `converged: false`).
    ///
    /// The cost is sublinear, because a lower noise floor also lets the run settle sooner:
    /// 4× the draws cost 2.3× the wall time on this fit (3.4 s → 7.7 s).
    ///
    /// Raise it further when the residual error itself matters; `σ` is the parameter that
    /// keeps improving with more draws long after `θ` and `Ω` have stopped. Lower it only
    /// when you have checked `σ` against a `laplace` / `focei` fit of the same data.
    pub vi_mc_samples: usize,
    /// Adam learning rate. Default 0.02. Janssen et al. use 0.1, dropping to 0.01 when
    /// unstable.
    ///
    /// The closed-form `Ω` update removes their main source of instability, but not the
    /// one that bites here: at 0.05 the `σ` trajectory is non-monotone in iteration
    /// count — a 30 000-iteration run landed *further* from the truth than a 10 000-
    /// iteration one on the same data (σ 0.031 vs 0.022). That disappears at 0.02 and
    /// below, which is why the default sits here rather than at the paper's value.
    pub vi_lr: f64,
    /// Global-L2 gradient clip for the Adam steps. Default `1e4`; `0` disables it.
    ///
    /// Each iteration, if the gradient vector is longer than this it is rescaled to this
    /// length, keeping its direction. The point is not to shorten the step — Adam
    /// normalizes the step size anyway — but to bound Adam's second moment `v`, which
    /// averages *squared* gradients with a ~1000-iteration memory at `beta2 = 0.999`. One
    /// catastrophic gradient otherwise inflates `v` by so many orders of magnitude that
    /// every subsequent step is numerically zero for the rest of the run.
    ///
    /// VI meets such gradients from ordinary starting values: under proportional error a
    /// prediction near zero sends `(y−f)²/(σf)²` to ~`1e14`. Without clipping, warfarin
    /// from the `ferx-testdata` initial estimates freezes and reports `σ` welded to its
    /// `exp(5)` runaway bound, ~1594 objective units short of FOCEI (#1097); with it, the
    /// same fit reproduces the NONMEM FOCEI estimates to five significant figures.
    ///
    /// The value is deliberately not a sensitive tuning knob — on warfarin every setting
    /// from `1` to `1e5` recovers the reference and only `0` fails — because clipping is
    /// asymptotically a no-op: Adam is scale-invariant in steady state, so a clip that
    /// binds uniformly leaves the trajectory unchanged. Lower it only if a fit's trace
    /// oscillates violently; there is little reason to raise it.
    pub vi_grad_clip: f64,
    /// Variational family. Default [`ViFamily::FullRank`].
    pub vi_family: ViFamily,
    /// How `Ω` is updated. Default [`ViOmegaUpdate::ClosedForm`].
    pub vi_omega_update: ViOmegaUpdate,
    /// How `σ` is updated each iteration. See [`ViSigmaUpdate`].
    pub vi_sigma_update: ViSigmaUpdate,
    /// Polyak averaging window: how many trailing iterations to average for the
    /// reported estimate. `None` averages the final 25%.
    ///
    /// Not optional in spirit — the last iterate of a stochastic optimizer is a
    /// draw carrying the full gradient noise of its final step, so reporting it
    /// unaveraged would make two runs of the same fit disagree by more than the
    /// estimator's actual accuracy.
    pub vi_avg_last: Option<usize>,
    /// How `∂/∂η` is obtained. Default [`ViEtaGrad::Auto`].
    pub vi_eta_grad: ViEtaGrad,
    /// How the KL half of the ELBO is evaluated. Default [`ViKl::Analytic`].
    pub vi_kl: ViKl,
    /// Whether to evaluate a genuine marginal likelihood at the converged VI
    /// estimate, and which. Default [`ViFinalOfv::None`] — see that type for why
    /// the ELBO is not written to `ofv`.
    pub vi_final_ofv: ViFinalOfv,
    /// Seed for the common random numbers. `None` uses a fixed default, so runs
    /// are reproducible across invocations.
    pub vi_seed: Option<u64>,
    /// Number of importance samples per subject. Default 1000. Recommended
    /// 2000–5000 for publication-quality MC SE (cost scales linearly).
    pub imp_samples: usize,
    /// Degrees of freedom for the Student-t proposal. Default 5.0 (heavy-tailed
    /// — robust to mild proposal misspecification). Must be ≥ 1. The token
    /// `normal` (parsed to `f64::INFINITY`) selects a multivariate-normal
    /// proposal.
    pub imp_proposal_df: f64,
    /// RNG seed for the IS sampling. `None` falls back to a fixed default so
    /// runs are reproducible across invocations.
    pub imp_seed: Option<u64>,
    /// Subjects with normalized effective sample size below this fraction
    /// (ESS / K) are flagged in the result. Default 0.1. Set to 0 to silence
    /// the flag entirely.
    pub imp_low_ess_threshold: f64,
    /// Pilot passes that adapt each subject's proposal before a marginal
    /// `−2 log L` is evaluated: `imp_eval_only`, and the marginal reported after
    /// an estimating `imp` / `impmap` stage. Not the MCEM iterations. Default 5,
    /// matching NONMEM `EONLY=1 NITER=5`; each pass costs one more `imp_samples`
    /// draws per subject. `0` keeps the single Laplace proposal, which reads high
    /// on sparse subjects (#2653).
    pub imp_adapt_passes: usize,
    /// Draws per pilot pass of the evaluation's proposal adaptation (`imp_adapt_passes`).
    /// `0` (default) runs every pilot at the full `imp_samples`, as NONMEM's `EONLY=1`
    /// iterations do; a smaller value (clamped to `2..=imp_samples`) fits the proposal's
    /// centre and scale from fewer draws and keeps the final readout at `imp_samples`, so the
    /// estimate stays unbiased while the evaluation costs `(passes·pilot + K)/((passes + 1)·K)`
    /// of the full one. Read by the evaluation only, not by the estimating `imp` iterations.
    pub imp_adapt_samples: usize,
    /// Number of MCEM iterations for the estimating `imp` path (ignored when
    /// `imp_eval_only`). Default 200.
    pub imp_iterations: usize,
    /// Number of terminal iterations whose parameters are averaged to form the
    /// reported estimate (Monte-Carlo variance reduction). Default 50. Ignored
    /// when `imp_eval_only`.
    pub imp_averaging: usize,
    /// When `true`, `imp` evaluates `−2 log L` at the fixed input parameters and
    /// does not estimate (NONMEM `IMP EONLY=1`); it must then be the terminal
    /// chain stage. When `false` (default), `imp` is an MCEM estimator
    /// (NONMEM `METHOD=IMP`).
    pub imp_eval_only: bool,
    /// When `true`, a `laplace` stage **evaluates** `−2 log L` by adaptive Gauss–Hermite
    /// quadrature at the fixed input parameters instead of estimating, and must then be the
    /// terminal chain stage. The AGQ analogue of [`Self::imp_eval_only`].
    ///
    /// The point is a *deterministic* marginal likelihood at a point some other method
    /// reached. `method = [vi, laplace]` with `agq_eval_only = true` and `n_agq = 21` is the
    /// recommended way to turn a VI fit's ELBO — which is only a bound — into a real
    /// `−2 log L`, and unlike the `imp` route it carries no Monte-Carlo error, so two runs
    /// agree bit for bit. `vi_final_ofv = laplace` is the same idea fixed at one node.
    ///
    /// The EBEs are reconverged at the incoming parameters before the grid is laid, because
    /// adaptive quadrature centres itself on the conditional mode.
    pub agq_eval_only: bool,
    /// Which objective a SAEM fit reports as its OFV (AIC/BIC exist only for a likelihood readout): see
    /// [`SaemOfv`]. Default [`SaemOfv::Saem`], NONMEM's `SAEMOBJ`; `imp` is its `IMP EONLY=1` follow-up.
    /// Read only when SAEM is the last estimating stage and the chain has no explicit
    /// evaluator stage of its own.
    pub saem_ofv: SaemOfv,
    /// Importance samples per subject for the `saem_ofv = imp` readout. Default 3000, the
    /// `NITER=5 ISAMPLE=3000` setting `docs/estimation/importance-sampling.qmd` matches
    /// NONMEM's `EONLY=1` at. Independent of `imp_samples`, which the estimating `imp`
    /// stage and an explicit `imp_eval_only` stage use.
    pub saem_ofv_samples: usize,
    /// Quadrature nodes per random effect for the `saem_ofv = agq` readout. Default 11: on a 500-subject, 3-eta fit 5, 7, 11 and 15 nodes gave 5224.76, 5221.22, 5220.31 and 5220.21, so 11 is within 0.1 of the converged value where 7 is 1.0 high.
    pub saem_ofv_nodes: usize,
    /// Draws per pilot pass of the `saem_ofv = imp` readout's proposal adaptation (see
    /// [`Self::imp_adapt_samples`]); the final readout always draws `saem_ofv_samples`. `0`
    /// runs the pilots at the full count.
    pub saem_ofv_pilot_samples: usize,
    // IMPMAP (Importance Sampling assisted by Mode A Posteriori) options,
    // consumed by the `Impmap` estimating stage. IMPMAP runs a Monte-Carlo EM
    // loop: each iteration re-centers a per-subject importance-sampling proposal
    // at the freshly-computed conditional mode (MAP) and first-order variance,
    // then updates θ/Ω/σ from the importance-weighted posterior moments.
    /// Number of MCEM iterations (M-step parameter updates). Default 200.
    pub impmap_iterations: usize,
    /// Importance samples drawn per subject per iteration (K). Default 300.
    /// Larger K reduces Monte-Carlo noise in the M-step at linear cost.
    pub impmap_samples: usize,
    /// Proposal degrees of freedom. `f64::INFINITY` selects a multivariate
    /// normal proposal (parsed from `normal`); a finite value selects a
    /// heavier-tailed Student-t. Default `4.0` (Student-t). A Gaussian proposal
    /// (`= normal`, NONMEM's IMPMAP default) has lighter tails than the posterior
    /// of weakly-identified parameters, so importance weights blow up in the tail
    /// and bias the M-step moments; the heavier-tailed t default avoids that.
    pub impmap_proposal_df: f64,
    /// RNG seed for the IMPMAP sampling. `None` falls back to a fixed default so
    /// runs are reproducible across invocations.
    pub impmap_seed: Option<u64>,
    /// Number of terminal iterations whose parameters are averaged to form the
    /// reported estimate (Monte-Carlo variance reduction). Default 50.
    pub impmap_averaging: usize,
    /// Subjects whose normalized effective sample size (ESS / K) falls below
    /// this fraction are flagged as poorly-sampled. Default 0.1.
    pub impmap_low_ess_threshold: f64,
    /// When `true`, IMPMAP collects per-iteration parameter values into
    /// `FitResult.impmap_trace` (analogous to NONMEM `.ext` output). Default `false`.
    pub impmap_trace: bool,
    /// Number of additional random starting points for per-subject MAP
    /// (analogous to NONMEM MCETA). 0 = single start (current behaviour).
    pub impmap_mceta: usize,
    /// Use Sobol quasi-random sequences for IMPMAP's IS draws instead of
    /// pseudo-random. Applies to every proposal form — MVN, Student-t, and the
    /// defensive mixture (#1965). Default false.
    pub impmap_sobol: bool,
    /// Estimating IMP's counterpart of [`Self::impmap_sobol`]: Sobol
    /// quasi-random draws for the MCEM E-step (#1965). Does not affect
    /// `imp_eval_only`, which stays pseudo-random. Default false.
    pub imp_sobol: bool,
    /// FREM only: Rao-Blackwellise the covariate ETAs (integrate them analytically,
    /// sample only the PK ETAs) in IMP/IMPMAP importance sampling. Default `true`
    /// — strongly recommended, since brute-force sampling of the near-singular
    /// covariate dimensions has very poor ESS. Set `false` only to diagnose the
    /// RB path against the full-dimensional sampler.
    pub frem_rao_blackwell: bool,
    /// Adaptive importance-sample count for IMP (NONMEM `AUTO`). When `true` (the
    /// default), `imp_samples` is the *starting* count and the floor. K rises, up to
    /// 10000 and at most doubling per iteration, while the **per-subject** objective
    /// Monte-Carlo SE (the total SE over √N, as a median of the last five iterations)
    /// exceeds 0.05, but only once the objective
    /// has settled or the averaging window is about to start, so the descent of a
    /// cold start cannot set K for the whole run. K halves again when the SE falls
    /// below 0.025, and stops rising once `SE²·K` has doubled since the first rise,
    /// which means extra samples are not lowering the SE. High-dimensional / FREM fits
    /// then reach a low-noise objective instead of carrying a sample-count-dependent
    /// M-step bias, but a fit that stays above the target while its SE does scale runs
    /// at the cap, at about ten times the per-iteration cost of K = 1000. Set `false`
    /// to pin the sample count. Estimating path only: an `imp_eval_only` evaluation
    /// draws a fixed `imp_samples` and warns if this is set (#2717).
    pub imp_auto: bool,
    /// Adaptive importance-sample count for IMPMAP (NONMEM `AUTO`/`STDOBJ`). As
    /// [`FitOptions::imp_auto`] but moves `impmap_samples`. Default `true`.
    pub impmap_auto: bool,
    /// Wall-clock limit in seconds on the IMP iterations, checked after each iteration. On
    /// reaching it the fit keeps its estimate, finishes post-fit work and reports
    /// `converged = false` with a warning. `None` (default) means no limit.
    pub imp_max_time: Option<f64>,
    /// As [`FitOptions::imp_max_time`], for IMPMAP.
    pub impmap_max_time: Option<f64>,
    /// Minimum ISCALE factor for adaptive IS proposal scaling (NONMEM ISCALE_MIN); the
    /// proposal covariance is multiplied by iscale². `iscale_min == iscale_max == 1.0`
    /// disables. Default 0.1. Estimating iterations only; `imp_eval_only` warns (#2717).
    pub iscale_min: f64,
    /// Maximum ISCALE factor for adaptive IS proposal scaling (NONMEM ISCALE_MAX).
    /// Default 10.0. Same scope as [`Self::iscale_min`].
    pub iscale_max: f64,
    /// Defensive-mixture weight for the IMP/IMPMAP proposal (#528): a fraction `alpha` of
    /// each subject's samples come from the prior `N(0, Ω)` and every sample is scored under
    /// the mixture, bounding each weight by `p(y|η)/alpha` so a weakly-identified subject
    /// cannot hijack the M-step (it bounds the weights, not the ESS). Applies to estimating
    /// IMP/IMPMAP (incl. FREM Rao-Blackwell) and the eval-only IS pass. In `[0, 1)`; default
    /// `0.0` (opt-in; bit-comparable with NONMEM), e.g. `0.1` to enable. Alias
    /// `impmap_defensive_alpha`. With Sobol QMC the component choice is stratified (#1965).
    /// Raises the per-subject ESS floor by ≈`alpha`.
    pub imp_defensive_alpha: f64,
    /// How LOQ-censored observations are handled for this call. See [`BloqMethod`].
    /// `None` (default) uses [`CompiledModel::bloq_method`]; `Some(m)` overrides it, so
    /// `Some(Drop)` turns M3 off (#1824). `run_covariance` / `run_sir` read the fit's
    /// [`FitResult::bloq_method`] instead, falling back to this field.
    pub bloq_method: Option<BloqMethod>,
    /// Monte-Carlo replicates per subject for the post-fit NPDE/NPD diagnostics; `0`
    /// (default) disables them. Typical `1000`. See `crate::stats::npde`.
    pub npde_nsim: usize,
    /// RNG seed for the NPDE/NPD simulation; `None` uses a fixed default.
    pub npde_seed: Option<u64>,
    /// Propensity-score matching of the NPDE/NPD reference distribution's η to the
    /// subjects' posthoc η (`[fit_options] npde_match = optimal | nearest | rank`,
    /// #3388), as `SimulateOptions::match_method` does for the VPC. `None` (default)
    /// draws each subject's η independently. Applies to the Gaussian NPDE/NPD/EPRED/PWRES,
    /// not the time-to-event NPDE.
    pub npde_match: Option<crate::propensity_match::MatchMethod>,
    /// Maximum Steihaug CG iterations (trust-region only). `None` (default):
    /// `ceil(sqrt(n_params)).clamp(5, n_params)`; `Some(50)` recovers the old fixed budget.
    pub steihaug_max_iters: Option<usize>,
    /// Curvature of the trust-region quadratic model (trust-region only, #3638). Default
    /// [`TrustRegionHessian::Bhhh`].
    pub trust_region_hessian: TrustRegionHessian,
    /// Use detected mu-referencing to centre ETA starting points (default `true`).
    pub mu_referencing: bool,
    /// Rayon worker threads for the per-subject parallel loops. `None` / `Some(0)`: the
    /// width from `configure_global_thread_pool`, else a positive `RAYON_NUM_THREADS` (read
    /// once per process, #2800), else cores minus one (at least two, capped at 8). `Some(n)`
    /// exclusively leases a pool of width `n` for this call.
    pub threads: Option<usize>,
    /// Independent optimizations from perturbed starts (`1`, default, is a single run). Runs
    /// in parallel; the lowest-OFV converged run is returned. Start 0 uses the exact
    /// initials; starts 1..n are perturbed by `start_sigma`.
    pub n_starts: usize,
    /// Perturbation size for starts 1..n: log-packed θ × `exp(N(0, start_sigma))`,
    /// identity-packed θ + `start_sigma * N(0,1)`. Default `0.3`.
    pub start_sigma: f64,
    /// RNG seed for the multi-start perturbations (independent of `saem_seed`); `None` → 42.
    pub multi_start_seed: Option<u64>,
    /// Dataset column identifying each row's occasion; populates `Subject::occasions` /
    /// `dose_occasions` for kappa estimation. Requires a `kappa` declaration.
    pub iov_column: Option<String>,
    /// Model-side IOV occasion rule. `PerDose` / `TimeWindows` derive occasions from the
    /// timeline and override `iov_column` with a warning.
    pub iov_occasion: IovOccasionRule,
    /// Cooperative cancellation token; when flipped, `fit()` returns
    /// `Err("cancelled by user")` at the next safe point.
    pub cancel: Option<crate::cancel::CancelFlag>,
    /// Keys the user explicitly set, in application order (drives the unused-key warnings).
    pub user_set_keys: Vec<String>,
    /// Inner-loop gradient method. See [`GradientMethod`].
    pub gradient_method: GradientMethod,
    /// How often, in gradient evaluations, to re-solve each subject's EBEs during the
    /// population gradient: `0` (default) never (fixed-EBE analytic gradient), `1` every
    /// evaluation, `N` on evals `0, N, 2N, …`. The reconverged gradient adds the
    /// inner-response term whose absence stalls SLSQP on ill-conditioned fits, at ~5–6× the
    /// per-gradient cost. IOV models always reconverge.
    pub reconverge_gradient_interval: usize,
    /// Write a per-iteration optimizer trace CSV (path in `FitResult::trace_path`).
    pub optimizer_trace: bool,
    /// Divide each packed coordinate by its initial magnitude before the outer optimizer.
    /// Default `false` (#99): not trajectory-transparent (it rescales the gradient cap,
    /// quasi-Newton Hessian and xtol/ftol), and on log-packed coordinates `ln(20) ≈ 3` turns
    /// a unit step into a ~20× jump in V, halting ~2.5 OFV units short.
    pub scale_params: bool,
    /// Parameter-scaling strategy; supersedes [`FitOptions::scale_params`] when non-`None`.
    /// Default `Auto`. See [`ParameterScaling`].
    pub parameter_scaling: ParameterScaling,
    /// Fraction of subjects allowed unconverged EBEs before the outer optimizer rejects the
    /// step (OFV = ∞). `1.0` disables. Default `0.1`.
    pub max_unconverged_frac: f64,
    /// Minimum observations (Gaussian plus non-Gaussian records, #2111) for a subject to
    /// count toward `max_unconverged_frac`. Default `2`.
    pub min_obs_for_convergence_check: u32,
    /// Outer-loop stagnation guard (default `true`): NLopt optimizers stop once there is no
    /// OFV improvement above 1e-3 over `max(3·(n+1), 50)` evals — `max(n+1, 10)` for a
    /// FOCE/FOCEI gradient-based optimizer that has improved and is not growing its steps
    /// (#1530); `n` counts free parameters (#2597).
    pub stagnation_guard: bool,
    /// Warm-start the Nelder–Mead fallback of a failed inner BFGS from the partial η̂
    /// instead of η=0 (≈1.7× fewer prediction walks on a 2-cpt unidentifiable-V2
    /// benchmark). Opt-in: it perturbs the outer trajectory and can derail gradient-based
    /// optimisers (e.g. MMA).
    pub ebe_warm_start: bool,
    /// Run `crate::suggest_start::inits_from_nca` with this strategy before the optimizer.
    pub inits_from_nca: Option<crate::types::NcaInit>,
    /// `[data_selection] ignore` / `ignore_subjects` expressions (`&&`-joined clauses); a
    /// record is excluded when any clause is true. Compiled to `FilterClause` at read time.
    pub ignore_exprs: Vec<String>,
    /// `[data_selection] accept` expressions; a record is excluded when any is false.
    pub accept_exprs: Vec<String>,
    /// Subject IDs to exclude wholesale (compared as strings against `Subject::id`).
    pub ignore_subjects: Vec<String>,
    /// FREM prediction map (`"TV_WT/ETA_WT_FREM:100, ..."`): θ/η pairs to FREMTYPE values.
    pub frem_predictions: Option<String>,
    /// FREM covariate sigma name (e.g. "EPSCOV").
    pub frem_sigma: Option<String>,
    /// Periodic checkpointing (#755, default `true`): with `checkpoint_path` set, θ/Ω/Σ,
    /// stage, iteration and OFV are written at most every `checkpoint_interval_secs`; the
    /// file is removed on success.
    pub checkpoint: bool,
    /// Minimum seconds between checkpoint writes (default 300).
    pub checkpoint_interval_secs: u64,
    /// `.tmp` checkpoint path (`{stem}.tmp`); `None` disables checkpointing. Runtime-only.
    pub checkpoint_path: Option<String>,
    /// SHA-256 of the model file, checked on resume. Runtime-only.
    pub checkpoint_model_hash: Option<String>,
    /// SHA-256 of the data CSV, checked on resume. Runtime-only.
    pub checkpoint_data_hash: Option<String>,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            method: EstimationMethod::FoceI,
            methods: Vec::new(),
            outer_maxiter: 500,
            outer_gtol: 1e-6,
            // `outer_ftol = None` → 1e-8 for pure TTE, 1e-6 elsewhere (#469): 1e-6 stopped short on
            // the frailty-ω² ridge (0.204 vs the 0.175 consensus; 0.176 at 1e-8), but 1e-8 is
            // unreachable on noisy (ODE/FD-inner) objectives.
            outer_xtol: 1e-4,
            outer_ftol: None,
            inner_maxiter: 200,
            // 1e-5: a looser inner tolerance leaves EBE noise that makes BOBYQA false-converge a
            // few OFV units high on flat surfaces (LTBS now matches NONMEM to <0.001 OFV, ~1.5×
            // cost); 1e-6 over-converges some ill-conditioned fits (3x3 block-Ω, KA=KE+exp(...))
            // into a worse basin.
            inner_tol: 1e-5,
            // One Ω-scaled restart pass; only accepts a strictly-lower mode. See
            // `FitOptions::inner_restarts`.
            inner_restarts: 1,
            inner_kick: InnerKick::Auto,
            // #2013; see `FitOptions::inner_screen`.
            inner_screen: 100,
            // #2095; see `FitOptions::inner_twin_seed`.
            inner_twin_seed: true,
            cov_inner_tol: None,
            // Match `OdeSolverOptions::default()`.
            ode_reltol: 1e-4,
            ode_abstol: 1e-6,
            ode_max_steps: 10_000,
            ode_method: crate::ode::OdeMethod::Auto,
            ode_stiff_abort_after: None,
            ode_auto_switch: true,
            ode_ofv_check: true,
            run_covariance_step: true,
            fd_hessian_step: 1e-2,
            fd_hessian_step_set: false,
            covariance_fallback: CovarianceFallback::None,
            covariance_method: CovarianceMethod::Hessian,
            covariance_method_set: false,
            analytic_cov_hessian: true,
            interaction: true,
            verbose: true,
            // `Auto` resolves per model (`Optimizer::resolve_auto`); see
            // `docs/estimation/optimizers.qmd` (#490).
            optimizer: Optimizer::Auto,
            inner_optimizer: InnerOptimizer::Auto,
            report_final_gradient: true,
            #[allow(deprecated)] // removed with the field at the next minor (#1841)
            lbfgs_memory: 5,
            global_search: false,
            global_maxeval: 0,
            saem_n_exploration: None,
            saem_exploration_min: 150,
            saem_exploration_max: 4000,
            saem_n_convergence: 1000,
            saem_n_chains: 2,
            saem_isample_m1: None,
            saem_isample_m1b: None,
            saem_isample_m2: None,
            saem_isample_m3: None,
            saem_isample_imh: None,
            saem_isample_hmc: None,
            saem_isample_nuts: None,
            saem_isample_mala: None,
            saem_iaccept: 0.4,
            saem_mceta: 0,
            saem_step_exponent: 0.6,
            // 0 = `auto`: resolved from the dataset by
            // `estimation::saem::auto_n_mh_steps` (#1459).
            saem_n_mh_steps: 0,
            saem_adapt_interval: 50,
            saem_scale_adaptation: ScaleAdaptation::default(),
            saem_scale_deadband: Some(DEFAULT_SCALE_DEADBAND),
            saem_mstep_damping: None,
            saem_mstep_solver: SaemMstepSolver::default(),
            mstep_optimizer: MstepOptimizer::default(),
            saem_mstep_draws: 1,
            saem_omega_burnin: 20,
            saem_px: false,
            saem_seed: None,
            saem_conddist: false,
            saem_conddist_nsamp: 200,
            saem_conddist_burnin: 20,
            saem_conddist_keep_samples: false,
            saem_n_leapfrog: 0,
            saem_kernel: SaemKernel::default(),
            saem_px_omega: SaemPx::default(),
            saem_imh_proposals: 2,
            saem_imh_refresh: 5,
            saem_imh_defensive: 0.05,
            saem_imh_min_obs_per_eta: 2.0,
            bayes_warmup: 1000,
            bayes_omega_prior: OmegaPrior::InverseWishart,
            bayes_iters: 1000,
            bayes_chains: 4,
            bayes_thin: 1,
            bayes_seed: None,
            #[allow(deprecated)] // removed with the field at the next minor (#1841)
            gn_lambda: 0.01,
            sir: false,
            sir_samples: 1000,
            sir_resamples: 250,
            sir_seed: None,
            sir_keep_samples: false,
            sir_keep_diagnostics: true,
            sir_df: 5.0,
            sir_scale: SirScale::Packed,
            n_agq: 1,
            vi_iters: 25_000,
            vi_mc_samples: 32,
            vi_lr: 0.02,
            vi_grad_clip: 1e4,
            vi_family: ViFamily::default(),
            vi_omega_update: ViOmegaUpdate::default(),
            vi_sigma_update: ViSigmaUpdate::default(),
            vi_avg_last: None,
            vi_eta_grad: ViEtaGrad::default(),
            vi_kl: ViKl::default(),
            vi_final_ofv: ViFinalOfv::default(),
            vi_seed: None,
            imp_samples: 1000,
            imp_proposal_df: 5.0,
            imp_seed: None,
            imp_low_ess_threshold: 0.1,
            imp_adapt_passes: 5,
            imp_adapt_samples: 0,
            imp_iterations: 200,
            imp_averaging: 50,
            imp_eval_only: false,
            agq_eval_only: false,
            saem_ofv: SaemOfv::default(),
            saem_ofv_samples: 3000,
            saem_ofv_nodes: 11,
            saem_ofv_pilot_samples: 300,
            impmap_iterations: 200,
            impmap_samples: 300,
            impmap_proposal_df: 4.0,
            impmap_seed: None,
            impmap_averaging: 50,
            impmap_low_ess_threshold: 0.1,
            impmap_trace: false,
            impmap_mceta: 0,
            impmap_sobol: false,
            imp_sobol: false,
            frem_rao_blackwell: true,
            imp_auto: true,
            impmap_auto: true,
            imp_max_time: None,
            impmap_max_time: None,
            iscale_min: 0.1,
            iscale_max: 10.0,
            imp_defensive_alpha: 0.0,
            bloq_method: None,
            npde_nsim: 0,
            npde_seed: None,
            npde_match: None,
            steihaug_max_iters: None,
            trust_region_hessian: TrustRegionHessian::Bhhh,
            mu_referencing: true,
            threads: None,
            n_starts: 1,
            start_sigma: 0.3,
            multi_start_seed: None,
            iov_column: None,
            iov_occasion: IovOccasionRule::Column,
            cancel: None,
            user_set_keys: Vec::new(),
            gradient_method: GradientMethod::default(),
            reconverge_gradient_interval: 0,
            optimizer_trace: false,
            nn_l2_lambda: 0.0,
            nn_smooth_lambda: 0.0,
            scale_params: false,
            parameter_scaling: ParameterScaling::Auto,
            max_unconverged_frac: 0.1,
            min_obs_for_convergence_check: 2,
            stagnation_guard: true,
            ebe_warm_start: false,
            inits_from_nca: None,
            ignore_exprs: Vec::new(),
            accept_exprs: Vec::new(),
            ignore_subjects: Vec::new(),
            frem_predictions: None,
            frem_sigma: None,
            checkpoint: true,
            checkpoint_interval_secs: 300,
            checkpoint_path: None,
            checkpoint_model_hash: None,
            checkpoint_data_hash: None,
        }
    }
}

/// The parameter scale SIR's flat prior lives on (#1723). The choices differ only where
/// the likelihood is flat, i.e. where a variance's interval comes from.
/// [`SirScale::Packed`]: optimizer scale; a weakly bounded variance's lower limit tracks
/// the packed box floor. [`SirScale::Natural`]: reported scale (PsN convention); no box
/// dependence, heavier upper tail, proposal re-centred on this target's mode.
/// Serialised as its label (`packed` / `natural`) in `.fitrx` bundles (#1758).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SirScale {
    /// Flat on the packed (optimizer) scale (default).
    #[default]
    Packed,
    /// Flat on the reported (natural) scale.
    Natural,
}

impl SirScale {
    /// The `[fit_options] sir_scale` spelling.
    pub fn label(self) -> &'static str {
        match self {
            SirScale::Packed => "packed",
            SirScale::Natural => "natural",
        }
    }
}

/// LOQ censoring handling. `Drop`: CENS rows are ordinary observations. `M3`: Beal's M3,
/// a censored row contributes a normal-tail probability (LLOQ from DV on CENS=1, ULOQ on
/// CENS=-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BloqMethod {
    Drop,
    M3,
}

impl BloqMethod {
    pub fn label(self) -> &'static str {
        match self {
            BloqMethod::Drop => "drop",
            BloqMethod::M3 => "m3",
        }
    }

    /// Is a row carrying `CENS` flag `cens` censored for this fit? Only under
    /// [`BloqMethod::M3`]. Every consumer routes here so diagnostics and likelihood agree
    /// (#1499).
    pub fn is_censored_row(self, cens: i8) -> bool {
        matches!(self, BloqMethod::M3) && cens != 0
    }

    /// Does any row of `cens` count as censored for this fit?
    pub fn has_censored_row(self, cens: &[i8]) -> bool {
        cens.iter().any(|&c| self.is_censored_row(c))
    }

    /// The method a [`label`](Self::label) names; `None` otherwise.
    pub(crate) fn from_label(label: &str) -> Option<Self> {
        match label {
            "drop" => Some(BloqMethod::Drop),
            "m3" => Some(BloqMethod::M3),
            _ => None,
        }
    }
}

// A call's `bloq_method` override (#1824), shaped like `LOCAL_FORCED_FD` (#1613): `fit`
// cannot stamp options onto a non-`Clone` `CompiledModel`. Per thread, so it also
// reaches an absorption model's ODE twin.
thread_local! {
    /// `None` outside a fit-scoped call or when no override was set.
    static LOCAL_BLOQ_OVERRIDE: std::cell::Cell<Option<BloqMethod>> =
        const { std::cell::Cell::new(None) };
}

/// How many threads hold an override (`LOCAL_BLOQ_OVERRIDE` is `Some`), so
/// [`CompiledModel::bloq_in_force`] can skip the thread-local read — on macOS a
/// `_tlv_get_addr` call, once per likelihood evaluation (~3 % of an SAEM fit, #2986) —
/// whenever no thread holds one, which is every fit without a per-call `bloq_method`.
///
/// Every change is a read-modify-write, so each value after a thread's increment includes
/// it until that thread decrements: a thread holding an override never reads `0`. A thread
/// that reads `0` holds none, and its thread-local would read `None` too. A thread that
/// exits holding one leaves the count raised; that only turns the shortcut off.
static BLOQ_OVERRIDES_HELD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Set this thread's override, keeping [`BLOQ_OVERRIDES_HELD`] in step. Returns the previous.
fn replace_bloq_override(bloq: Option<BloqMethod>) -> Option<BloqMethod> {
    use std::sync::atomic::Ordering::Relaxed;
    let prev = LOCAL_BLOQ_OVERRIDE.replace(bloq);
    match (prev.is_some(), bloq.is_some()) {
        (false, true) => {
            BLOQ_OVERRIDES_HELD.fetch_add(1, Relaxed);
        }
        (true, false) => {
            BLOQ_OVERRIDES_HELD.fetch_sub(1, Relaxed);
        }
        _ => {}
    }
    prev
}

/// Install `bloq` for a pool worker's whole lifetime (its `start_handler`).
pub fn install_worker_bloq_override(bloq: Option<BloqMethod>) {
    replace_bloq_override(bloq);
}

/// Arms this call's `bloq_method` override on this thread until dropped (fan-out via
/// `pool::FitScope`).
#[must_use = "the bloq_method override is disarmed as soon as this guard drops"]
pub struct BloqOverrideGuard {
    prev: Option<BloqMethod>,
}

/// See [`BloqOverrideGuard`]. `None` arms `None`, so a nested call reads its own model.
pub fn arm_bloq_override(bloq: Option<BloqMethod>) -> BloqOverrideGuard {
    BloqOverrideGuard { prev: replace_bloq_override(bloq) }
}

impl Drop for BloqOverrideGuard {
    fn drop(&mut self) {
        replace_bloq_override(self.prev);
    }
}

impl CompiledModel {
    /// The LOQ method the running call scores this model under: the call's override, else
    /// [`bloq_method`](Self::bloq_method) (#1824). The one reader of the field
    /// (`tests/bloq_in_force_is_the_one_reader.rs`).
    pub(crate) fn bloq_in_force(&self) -> BloqMethod {
        if BLOQ_OVERRIDES_HELD.load(std::sync::atomic::Ordering::Relaxed) == 0 {
            return self.bloq_method;
        }
        LOCAL_BLOQ_OVERRIDE.get().unwrap_or(self.bloq_method)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Optimizer {
    /// Pick the outer optimizer from the model (default): [`Optimizer::NloptLbfgs`] with an
    /// analytic gradient, [`Optimizer::Bobyqa`] on FD, `NloptLbfgs` above
    /// [`BOBYQA_MAX_DIM`]. A `[mixture]` model follows the same rule on the exact mixture
    /// gradient (#3025). Benchmarks (#490).
    /// See [`Optimizer::resolve_auto`].
    Auto,
    Bfgs,
    Lbfgs,
    /// NLopt LD_SLSQP. On ill-conditioned fits the fixed-EBE gradient bias can stall it
    /// hundreds of OFV units high; try `reconverge_gradient_interval = 1` or `Bobyqa`.
    Slsqp,
    /// NLopt LD_LBFGS
    NloptLbfgs,
    /// NLopt LD_MMA — Method of Moving Asymptotes
    Mma,
    /// NLopt LN_BOBYQA, derivative-free; re-evaluates the objective at every trial point, so
    /// it avoids the fixed-EBE gradient bias. See `docs/estimation/optimizers.qmd`.
    Bobyqa,
    /// Newton trust-region with Steihaug CG subproblem (via argmin)
    TrustRegion,
}

/// The default [`FitOptions::saem_scale_deadband`]: the Robbins-Monro step is
/// skipped while an iteration's acceptance is between 15% and 60%.
///
/// Measured rather than picked (#1449): four candidate bands were compared on
/// the importance-sampled −2 log L over seven benchmarks × 6 seeds. All four
/// are tie-or-better than the shipped defaults everywhere; this one has the
/// best total (−8.75 summed over the seven, against −4.37 for `0.25,0.60`,
/// −5.84 for `0.05,0.75` and −3.66 for `0.30,0.55`) and it is the only one
/// that is *better* rather than merely tie on vancomycin, the bench the
/// unbanded rule loses (`+0.98` against a `0.94` cross-seed sd, versus `−0.13`
/// here).
///
/// Two of those four candidates — `0.25,0.60` and `0.30,0.55` — produced
/// **bit-identical** fits on all four benches whose kernel resolves to 6
/// proposals and 2 componentwise sweeps, and differed only on the three that
/// resolve to 9 or 7. That is the quantisation of a per-iteration rate showing
/// through: at 6 proposals both bands contain `1/3` and `1/2` and exclude
/// `1/6` and `2/3`, so they are the *same band*, while at 7 they part over
/// `4/7 = 0.571`. A band's edges only matter where they separate two attainable
/// `n_accepted / n_proposals`.
pub const DEFAULT_SCALE_DEADBAND: (f64, f64) = (0.15, 0.60);

/// How SAEM adapts its per-subject MH step scales `δ` (`scale_adaptation`). On
/// `examples/warfarin_saem.ferx` the interval rule stayed at 2-4% acceptance against a
/// 40% target for 400 iterations (#1444).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScaleAdaptation {
    /// The historical rule, opt-in since #1449 as `scale_adaptation =
    /// interval`: every `adapt_interval` iterations, multiply `δ` by 1.1 if
    /// the window's acceptance is above target and by 0.9 otherwise.
    ///
    /// Note its reach. Over a 400-iteration run at the default
    /// `adapt_interval = 50` it fires **8** times, each by a fixed factor, so
    /// `δ` can move by at most `1.1^8 ≈ 2.1×` up or `0.9^8 ≈ 0.43×` down no
    /// matter how far from target the chain is.
    Interval,
    /// Robbins-Monro every iteration: `log δ += c·k^-0.6·(accept_k − target)` (diminishing
    /// adaptation, Roberts & Rosenthal 2007). Default since #1449, with the dead band of
    /// [`FitOptions::saem_scale_deadband`]; see the SAEM docs for the measurements.
    #[default]
    RobbinsMonro,
}

/// Parameter-expanded Omega update of the SAEM M-step (PX-SAEM, Liu, Rubin & Wu 1998;
/// Lavielle & Meza 2007), set via `[fit_options] saem_px_omega`. The draws are rescaled by the
/// matrix `A` that maximises the data part of the expected complete-data log-likelihood and
/// Omega's statistic becomes `A S Aᵀ`; `A = I` is the plain update and `A -> I` at the
/// maximum-likelihood estimate, so the same likelihood is maximised.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SaemPx {
    /// The plain update (the default).
    #[default]
    Off,
    /// Expanded update while the exploration phase runs, plain afterwards. Measured on a
    /// 5-eta two-compartment model: the whole gain of `All` at a lower cost.
    Exploration,
    /// Expanded update on every iteration after the Omega burn-in.
    All,
}

/// The SAEM E-step's primary kernel, set via `[fit_options] saem_kernel`
/// (#1449).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SaemKernel {
    /// The block random walk `η + δ_i·chol(Ω)·z`, `n_mh_steps` proposals, plus the
    /// componentwise sweep (the default before #2986).
    RandomWalk,
    /// The f-SAEM independent MH kernel (Karimi, Lavielle & Moulines, CSDA 2020):
    /// `saem_imh_proposals` draws per subject from `N(η̂_i, c·Γ_i)` with
    /// `Γ_i⁻¹ = HᵀR⁻¹H + ½C̃ᵀC̃ + Ω⁻¹` (the FOCEI curvature) plus a small defensive prior
    /// component. The componentwise sweep still runs.
    ///
    /// Opt-in and gated on scope (analytical PK or ODE since #2639; no IOV, `iiv_on_ruv`,
    /// mixture, FREM, SDE, `block_sigma`, M3, non-Gaussian endpoint or LTBS) and on
    /// information ([`FitOptions::saem_imh_min_obs_per_eta`]); otherwise the random walk runs
    /// with a warning. A subject without a curvature uses the random walk until its next
    /// refresh. Neither gate reads a clock, so seeded fits are reproducible.
    Imh,
    /// NONMEM's SAEM/BAYES η kernels (Users Guide 7.5.1, `ISAMPLE_M1/M1B/M2/M3`), per
    /// chain per iteration, in NONMEM's order: `isample_m1` independence proposals from
    /// the population density `N(0, Ω)`; `isample_m1b` from the subject's running
    /// conditional mean and covariance (its draws since the Ω burn-in); `isample_m2`
    /// block random-walk proposals `η + s·chol(Ω)·z`; `isample_m3` componentwise sweeps.
    /// The random-walk scales are adapted towards `iaccept` (0.4) within NONMEM's
    /// `ISCALE` bounds `[1e-6, 1e6]`. The preset `m1 2, m1b 2, m2 2, m3 2` (#2986).
    Nonmem,
    /// NONMEM's independence kernels 1 and 1B, then one **preconditioned HMC** transition in
    /// place of kernels 2 and 3 (#2986). The mass matrix is the inverse of the chain's running
    /// conditional covariance (kernel 1B's moments; `Ω` before it has them), so the
    /// near-Gaussian posterior is close to `N(0, I)` in the integrator's coordinates; the
    /// integration time is about `π/2` (jittered), which there gives a nearly independent
    /// draw in a few leapfrog steps; the step size is adapted per chain towards a Metropolis
    /// acceptance probability of 0.8 during exploration and frozen after. The η-gradient is
    /// the AD engine's exact one (with IOV, the stacked `[η, κ]` gradient's η block at the
    /// chain's κ); a subject it gives none for takes kernels 2 and 3 instead. The default
    /// (#2986): the preset `hmc 1, imh 1`.
    #[default]
    Hmc,
    /// As [`SaemKernel::Hmc`], with a **NUTS** transition (Stan's multinomial No-U-Turn
    /// sampler: trajectories doubled until they U-turn, diverge or reach depth 5) in place of
    /// the fixed-length HMC one; the step size adapts towards a mean acceptance statistic of
    /// 0.8.
    Nuts,
    /// As [`SaemKernel::Hmc`], with **MALA** transitions (the Metropolis-adjusted Langevin
    /// algorithm: one leapfrog step, i.e. a gradient-drifted Gaussian proposal under the same
    /// metric) in place of the HMC one, with their own step size adapted towards 0.574 (the
    /// optimal MALA acceptance rate, Roberts & Rosenthal 1998). Cheaper per transition than
    /// HMC and more local: the preset `mala 3, imh 1`.
    Mala,
}

/// Which solver moves the SAEM numerical θ/σ M-step (`[fit_options] mstep_solver`,
/// #1458). The two arms do not share a fixed point when the E-step draws are dispersed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SaemMstepSolver {
    /// The default: a short BOBYQA re-maximisation of the frozen-η conditional objective at
    /// this iteration's η draw; the maximiser is assigned (or blended under `mstep_damping`).
    #[default]
    Bobyqa,
    /// Stochastic approximation on the **score and expected information**, with
    /// one Levenberg-Marquardt-damped Newton step per M-step on the averaged
    /// quantities (Kuhn & Lavielle 2005; #1458).
    ///
    /// Both averaged quantities are *linear* in the per-draw contribution, so
    /// the recursion has no Jensen term — unlike an average of maximisers,
    /// which converges to `E[θ*(η)]` rather than to the maximiser of
    /// `E[Q(θ, η)]`. That bias is what makes a θ with no ETA (a covariate
    /// effect, a structural parameter left without IIV) land away from its
    /// optimum, and it grows when the E-step mixes better.
    ///
    /// Opt-in, and **restricted to the plain Gaussian residual scope** the
    /// expected information has a closed form on: no IOV, no mixture, no M3, no
    /// TTE endpoint, no `block_sigma` residual correlation, no `[covariate_nn]`
    /// θ, no residual magnitude. FREM is in scope since #1421. A fit outside
    /// that scope falls back to [`SaemMstepSolver::Bobyqa`] with a warning
    /// naming the reason.
    ///
    /// It was a **candidate default** in #1449 and did not become one: it is
    /// tie-or-better than `bobyqa` on the importance-sampled −2 log L of all
    /// eight SAEM benchmarks at 25–54 % less CPU, but on the sparse
    /// combined-error fixture of #1445 it scatters a weakly identified
    /// *minority* `σ_add` that the objective barely sees — 0.85 / 0.38 / 2.66
    /// over three seeds against a simulation truth of 1.8, where `bobyqa`
    /// returns 1.99 / 1.62 / 1.59. See
    /// `tests/saem_combined_error.rs::score_sa_does_not_bring_back_the_additive_sigma_collapse`.
    ScoreSa,
}

/// Optimizer of the numerical θ/σ M-step of SAEM, IMP and IMPMAP, set via
/// `[fit_options] mstep_optimizer`.
///
/// Every arm minimises the same smooth, deterministic frozen-η (SAEM) or
/// importance-weighted (IMP/IMPMAP) observation objective, in the same packed
/// log/identity space, over the same bounds and relative tolerance. They differ in what
/// the solve reads from the objective. BOBYQA (and Newton's continuation) runs to its
/// tolerance under a runaway guard of 100 evaluations per interpolation point; `lbfgs`
/// keeps the `mstep_maxiter * (n + 1)` budget of a gradient method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MstepOptimizer {
    /// `newton` where the model is inside Newton's scope (the adjoint serves it and the
    /// likelihood is a plain Gaussian one, not a mixture), `bobyqa` otherwise. Silent: the
    /// fit's `mstep_optimizer` output line and `FitResult::mstep_optimizer_used` record what
    /// it resolved to (the default).
    #[default]
    Auto,
    /// NLopt BOBYQA, derivative-free, run to its tolerance.
    Bobyqa,
    /// NLopt L-BFGS on the exact fixed-η score: the per-subject adjoint θ score
    /// and the analytic σ score (the one `mstep_solver = score_sa` already
    /// uses). One value-and-gradient pass replaces the `n + 1` value passes
    /// BOBYQA's interpolation model needs per step. Where a subject's plan
    /// declines (a model outside the adjoint's scope) that subject's θ score is
    /// a forward difference, as everywhere the fixed-η score is used.
    Lbfgs,
    /// Fisher scoring (damped Gauss-Newton) on the same exact score and the expected
    /// information from the same adjoint recording (`estimation::mstep_newton`):
    /// a handful of fused value-gradient-information passes from the warm start. A subject
    /// outside the information's closed form (and a mixture) keeps the BOBYQA solve. A solve
    /// that stalls or loses its information at run time continues with BOBYQA from the
    /// point it reached on what is left of the one BOBYQA budget (every pass,
    /// value or fused, counts as one evaluation), and the fit's warnings count those M-steps.
    Newton,
}

impl MstepOptimizer {
    /// The `[fit_options] mstep_optimizer` token.
    pub fn as_str(self) -> &'static str {
        match self {
            MstepOptimizer::Auto => "auto",
            MstepOptimizer::Bobyqa => "bobyqa",
            MstepOptimizer::Lbfgs => "lbfgs",
            MstepOptimizer::Newton => "newton",
        }
    }
}

/// When an inner EBE solve runs the second-mode kicks, set via `[fit_options] inner_kick`
/// (#3159, #3219); see [`FitOptions::inner_kick`]. Serialised as its token (`auto` / `true` /
/// `false`). A record written before #3219 holds a bool, read as `true` → `Always`,
/// `false` → `Never`. `Default` is `Never`, what a record without the key reads (its fit never
/// kicked) and the historical solve; [`FitOptions::default`] sets `Auto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
pub enum InnerKick {
    /// Kick on a model whose prediction has a flagged kink, on the analytic inner gradient,
    /// except in the passes that re-score a fit at fixed parameters. The option's default.
    #[serde(rename = "auto")]
    Auto,
    /// Kick in every solve that reads `inner_kick`, on every model.
    #[serde(rename = "true")]
    Always,
    /// Never kick.
    #[default]
    #[serde(rename = "false")]
    Never,
}

/// The bool a `[fit_options]` token spells: `true t yes 1 on` / `false f no 0 off`, in any case.
/// The one list every bool option and [`InnerKick`] read.
pub(crate) fn bool_token(token: &str) -> Option<bool> {
    match token.to_lowercase().as_str() {
        "true" | "t" | "yes" | "1" | "on" => Some(true),
        "false" | "f" | "no" | "0" | "off" => Some(false),
        _ => None,
    }
}

impl InnerKick {
    /// The value an `inner_kick` token names: `auto`, or any spelling of a bool
    /// ([`bool_token`]), in any case.
    pub(crate) fn from_token(token: &str) -> Option<Self> {
        if token.eq_ignore_ascii_case("auto") {
            return Some(Self::Auto);
        }
        bool_token(token).map(|b| if b { Self::Always } else { Self::Never })
    }
}

impl<'de> serde::Deserialize<'de> for InnerKick {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(untagged)]
        enum Recorded {
            Bool(bool),
            Token(String),
        }
        match Recorded::deserialize(d)? {
            Recorded::Bool(true) => Ok(Self::Always),
            Recorded::Bool(false) => Ok(Self::Never),
            Recorded::Token(t) => Self::from_token(&t).ok_or_else(|| {
                serde::de::Error::custom(format!(
                    "inner_kick: expected auto, true or false, got {t:?}"
                ))
            }),
        }
    }
}

/// Inner-loop (EBE) optimizer, set via `[fit_options] inner_optimizer`. Lets the
/// user pin the per-subject solver explicitly instead of the size-based default.
/// Serialised as its `[fit_options]` token (`auto` / `bfgs` / `lbfgs` /
/// `nelder_mead`), the spelling a `.fitrx` bundle records it under (#1758).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InnerOptimizer {
    /// Dense BFGS, on the structured metric where the subject has exact gradients and no kink;
    /// without that metric, L-BFGS at/above
    /// `crate::estimation::inner_optimizer::INNER_LBFGS_MIN_DIM`. Nelder–Mead remains the on-failure fallback in every mode.
    #[default]
    Auto,
    /// Always dense BFGS, regardless of inner dimension.
    Bfgs,
    /// Always limited-memory L-BFGS, regardless of inner dimension.
    Lbfgs,
    /// Always Nelder–Mead (derivative-free).
    NelderMead,
}

/// Parameter-scaling strategy for the outer optimizer; supersedes the legacy
/// [`FitOptions::scale_params`] bool when not `None`. `Rescale2` + `bfgs` reaches OFV
/// −1198.97 on `two_cpt_oral_cov` (nlmixr2 −1199.24) where unscaled optimizers stall near
/// −1152/−1192, but bound width is unrelated to curvature: it harms `Bobyqa` (`emax_pkpd`
/// −36.76 → −13.51, `three_cpt_iv` −730.6 → −715.9) and drove L-BFGS into a bound on
/// ill-conditioned fits, hence the default [`Auto`](Self::Auto) resolves to `Abs`
/// (`outer_optimizer::resolve_scaling`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum ParameterScaling {
    /// Default: `Abs` for the gradient-based optimizers (`Bfgs`, `Lbfgs`, `NloptLbfgs`,
    /// `Slsqp` — which also keeps its IOV cold-start win, #335), else unscaled with the
    /// legacy `scale_params` / IOV auto-enable.
    #[default]
    Auto,
    /// No scaling: the legacy `scale_params` bool (and the IOV+SLSQP auto-enable).
    None,
    /// Normalise each coordinate by `|packed value|` (1.0 fallback near zero).
    Abs,
    /// nlmixr2-style: normalise by the half-width of the bound range, toward `(−1, 1)`.
    Rescale2,
}

impl Optimizer {
    pub fn label(self) -> &'static str {
        // `bfgs`/`lbfgs` no longer round-trip: the parser maps both to `NloptLbfgs` (#483).
        match self {
            Optimizer::Auto => "auto",
            Optimizer::Bfgs => "bfgs",
            Optimizer::Lbfgs => "lbfgs",
            Optimizer::Slsqp => "slsqp",
            Optimizer::NloptLbfgs => "nlopt_lbfgs",
            Optimizer::Mma => "mma",
            Optimizer::Bobyqa => "bobyqa",
            Optimizer::TrustRegion => "trust_region",
        }
    }

    /// Resolve [`Optimizer::Auto`] for `model` (other variants unchanged):
    /// [`Optimizer::NloptLbfgs`] when the analytic outer gradient is available (the same
    /// predicate as `build_info::gradient_method_outer`), else [`Optimizer::Bobyqa`] (#490),
    /// except L-BFGS above [`BOBYQA_MAX_DIM`] free parameters (#1064).
    pub fn resolve_auto(self, model: &CompiledModel) -> Optimizer {
        self.resolve_auto_given_analytic(
            model,
            crate::sens::provider::analytic_outer_gradient_available(model),
        )
    }

    /// [`Optimizer::resolve_auto`] with the analytic predicate supplied by the caller, so the
    /// `gradient = fd` coupling warning (#1381) can ask the counterfactual off this one rule.
    pub(crate) fn resolve_auto_given_analytic(
        self, model: &CompiledModel, analytic_outer_gradient: bool,
    ) -> Optimizer {
        if self != Optimizer::Auto {
            return self;
        }
        // #1064: BOBYQA's interpolation set is O(n²) points; above the threshold O(n) FD passes
        // win.
        if model.free_packed_dim() > BOBYQA_MAX_DIM {
            return Optimizer::NloptLbfgs;
        }
        // Shared predicate so `auto` never disagrees with the outer loop's gradient dispatch.
        if analytic_outer_gradient {
            Optimizer::NloptLbfgs
        } else {
            Optimizer::Bobyqa
        }
    }
}

/// Free packed dimension above which [`Optimizer::Auto`] refuses BOBYQA (#1064).
/// BOBYQA's interpolation set grows quadratically; past 64 it, not the objective,
/// dominates the wall clock.
pub const BOBYQA_MAX_DIM: usize = 64;

/// Free packed dimension above which a defaulted `covariance_method = r` routes to the
/// cross-product (#1064) when `R` would be the stencil (`2·n²` reconverged objectives:
/// ~20,000 at n = 100, ~1.3 million at n = 800). The cross-product builds no `R` (#1803).
pub const COV_HESSIAN_MAX_DIM: usize = 100;

/// Estimation method
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum EstimationMethod {
    Foce,
    FoceI,
    FoceGn,
    FoceGnHybrid,
    Saem,
    /// Importance Sampling (NONMEM `METHOD=IMP`). By default a Monte-Carlo EM estimator that
    /// finds modes only on the first iteration, then re-centers the proposal on the previous
    /// importance-sample moments. Reports IS `−2 log L` on `FitResult.importance_sampling`.
    /// With `imp_eval_only = true` (`IMP EONLY=1`) it evaluates at fixed parameters and must
    /// be the terminal chain stage. Contrast [`Impmap`](Self::Impmap).
    Imp,
    /// Importance Sampling assisted by MAP (NONMEM `METHOD=IMPMAP`): re-evaluates each
    /// subject's mode and first-order variance every iteration to center the proposal.
    Impmap,
    /// Full MCMC Bayesian estimation (NONMEM `METHOD=BAYES` parity): Gibbs-within-HMC over
    /// η blocks and conjugate population draws. Reports posterior summaries on
    /// `FitResult.bayes`.
    Bayes,
    /// The Laplace approximation with the exact Hessian (NONMEM `LAPLACIAN`), generalised to
    /// adaptive Gauss–Hermite quadrature by `n_agq` (#251). `n_agq = 1` reduces term for term
    /// to Laplace; `n_agq > 1` integrates the real likelihood, so it handles non-Gaussian
    /// endpoints without approximation. Deterministic; cost `n_agq^n_eta` evaluations per
    /// subject (see `crate::estimation::agq::MAX_AGQ_GRID`).
    ///
    /// The Hessian anchor distinguishes it from [`FoceI`](Self::FoceI) (Gauss-Newton
    /// `CᵀC + Ω⁻¹`): the exact one reproduces NONMEM's LAPLACIAN to six figures on warfarin.
    /// See [`FitOptions::hessian_anchor`]. There is no separate `Agq` method.
    Laplace,
    /// Variational inference (Janssen et al. 2024, generalised): optimise a per-subject
    /// posterior `q_φᵢ(η)` jointly with `θ, Ω, Σ` by maximising the ELBO; no inner loop.
    ///
    /// The objective is a lower bound, so `FitResult::ofv` is `NaN` unless
    /// [`FitOptions::vi_final_ofv`] asks for a marginal likelihood. No IOV or non-Gaussian
    /// endpoints; see `crate::estimation::vi::elbo::unsupported_data_term_reason`.
    Vi,
}

/// Which Hessian scales the Gauss–Hermite grid (and the `½log|H|` term). Any PD scaling
/// has the same `n → ∞` limit: [`Laplace`](EstimationMethod::Laplace) →
/// [`Exact`](Self::Exact), [`FoceI`](EstimationMethod::FoceI) →
/// [`GaussNewton`](Self::GaussNewton).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HessianAnchor {
    /// Exact conditional Hessian `∂²nll/∂b²`. `Laplace` / adaptive GH quadrature.
    Exact,
    /// Gauss-Newton (Almquist) `H̃ = Ω⁻¹ + Σ pⱼaⱼaⱼᵀ`: always PD, first `f`-derivatives
    /// only, so its `½log|H̃|` gradient is analytic.
    GaussNewton,
}

impl EstimationMethod {
    /// Whether this estimator reads `outer_maxiter = 0` as NONMEM `MAXEVAL=0` (FOCE, FOCEI,
    /// Laplace, Gauss–Newton and the GN hybrid, whose FOCEI polish is skipped at
    /// `maxiter = 0`, #3261). The one list behind [`FitOptions::evaluation_only_run`]
    /// and `api::validation::outer_search_runs` (#2865). An allow-list: a new estimator
    /// counts as searching until added.
    pub(crate) fn evaluates_at_maxiter_zero(self) -> bool {
        matches!(
            self,
            EstimationMethod::Foce
                | EstimationMethod::FoceI
                | EstimationMethod::FoceGn
                | EstimationMethod::FoceGnHybrid
                | EstimationMethod::Laplace
        )
    }

    /// Whether this method's objective integrates over random effects, so `n_eta = 0`
    /// leaves nothing to integrate (#1050). Exhaustive `match` so a new variant must decide.
    pub(crate) fn requires_random_effects(self) -> bool {
        match self {
            EstimationMethod::Saem
            | EstimationMethod::Imp
            | EstimationMethod::Impmap
            | EstimationMethod::Bayes => true,
            EstimationMethod::Foce
            | EstimationMethod::FoceI
            | EstimationMethod::FoceGn
            | EstimationMethod::FoceGnHybrid
            | EstimationMethod::Laplace
            | EstimationMethod::Vi => false,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            EstimationMethod::Foce => "FOCE",
            EstimationMethod::FoceI => "FOCEI",
            EstimationMethod::FoceGn => "FOCE-GN",
            EstimationMethod::FoceGnHybrid => "FOCE-GN-Hybrid",
            EstimationMethod::Saem => "SAEM",
            EstimationMethod::Imp => "IMP",
            EstimationMethod::Impmap => "IMPMAP",
            EstimationMethod::Bayes => "BAYES",
            EstimationMethod::Laplace => "LAPLACE",
            EstimationMethod::Vi => "VI",
        }
    }
}

/// Which variational family approximates each subject's random-effect posterior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum ViFamily {
    /// Full-rank Gaussian `N(μ, LLᵀ)` (default): represents posterior η correlation.
    #[default]
    FullRank,
    /// Diagonal Gaussian: `O(d)` parameters per subject, looser bound when correlated.
    MeanField,
}

/// How `Ω` is updated each iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum ViOmegaUpdate {
    /// `Ω* = (1/N) Σᵢ (Sᵢ + μᵢμᵢᵀ)`, the exact ELBO maximiser under the analytic KL
    /// (default); avoids the Ω fluctuation Janssen et al. report (their Fig. 3).
    #[default]
    ClosedForm,
    /// Step `Ω` with Adam alongside `θ` and `Σ` (for comparison with the published method).
    Adam,
}

/// How `σ` is updated each iteration. Adam-stepping σ is unreliable: on warfarin at `vi_lr = 0.02` it
/// lands 34% above the ML value even from the FOCEI point, 11.4 ELBO units short, while
/// the gradient matches central differences to 1e-6. Hence the closed form, as for `Ω`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum ViSigmaUpdate {
    /// Replace `σ` with the exact ELBO maximiser (default):
    /// `σ*² = (1/n_obs) · Σ E_q[(y − f(η))² / f(η)²]` (`f²` only for proportional); see
    /// `crate::estimation::vi::closed_form_sigma`. Combined error, several σs,
    /// per-endpoint/covariate error, correlated residuals, M3, IIV-on-RUV, FREM or a FIXed σ
    /// fall back to `Adam` with a warning.
    #[default]
    ClosedForm,
    /// Step `σ` with Adam alongside `θ` (the pre-fix behaviour; expect the bias above).
    Adam,
}

/// `imp` keys the `saem_ofv = imp` readout reads (`saem_reported_objective` in `api/fit.rs`).
const SAEM_IMP_READOUT_KEYS: &[&str] =
    &["imp_seed", "imp_proposal_df", "imp_low_ess_threshold", "imp_adapt_passes"];

/// Which objective a SAEM fit reports as its OFV (`saem_ofv`, #2973). Default is NONMEM's
/// `SAEMOBJ` (not a likelihood; AIC/BIC `None`); the FOCE/Laplace value stays on
/// [`SaemObjective::foce_ofv`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum SaemOfv {
    /// NONMEM's `SAEMOBJ`: `−2 Σ_i log( mean p(y_i, η_i) )` over the convergence phase (no
    /// `2π` constants; `estimation/saem_objective.rs`). Not a likelihood; a mixture reports
    /// `imp` with a warning.
    #[default]
    Saem,
    /// Importance-sampled `−2 log L` at the final estimates (NONMEM `IMP EONLY=1`):
    /// `saem_ofv_samples` draws per subject, seeded by `imp_seed`.
    Imp,
    /// Adaptive GH quadrature, `saem_ofv_nodes` per η; beyond three η (and for mixtures)
    /// falls back to `imp` with a warning.
    Agq,
    /// The FOCE/Laplace objective at the SAEM estimates (pre-#2973 behaviour).
    Focei,
}

/// How a SAEM fit's gradient E-step kernel ran (`saem_kernel = hmc | nuts | mala`, #2986), so a
/// caller can see a sampler that struggled without parsing a warning.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq)]
pub struct SaemGradientKernelStats {
    /// Gradient transitions run (per chain per iteration where the AD engine gave the
    /// η-gradient).
    pub transitions: u64,
    /// Chain-iterations the engine gave no gradient for, which ran NONMEM's kernels 2 and 3.
    pub declined: u64,
    /// Transitions in the averaging phase whose energy error exceeded 1000 or went
    /// non-finite, or whose gradient failed mid-trajectory (rejected; Stan's divergences).
    /// Exploration's are not counted: it starts far from the posterior.
    pub divergences: u64,
    /// Mean leapfrog steps per transition.
    pub mean_leapfrog: f64,
    /// Mean acceptance probability (HMC, MALA) or acceptance statistic (NUTS) over the
    /// averaging phase, where the step size is frozen; `None` when that phase ran no
    /// transition. With MALA beside HMC or NUTS, the trajectory kernel's: MALA has a step size
    /// and target (0.574) of its own.
    pub mean_accept: Option<f64>,
    /// Median over chains of the frozen step size, in the metric's whitened coordinates
    /// (bounded to `[0.02, 1.9]`); the trajectory kernel's where one runs, as `mean_accept`.
    pub median_step_size: f64,
}

/// What the OFV of a SAEM fit is, when it is not the FOCE/Laplace value (#2973). Surfaced on
/// [`FitResult::saem_objective`]; `None` there means `ofv` is the FOCE/Laplace objective.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
pub struct SaemObjective {
    /// Which evaluator produced `FitResult::ofv` (never [`SaemOfv::Focei`]).
    pub kind: SaemOfv,
    /// Monte-Carlo standard error of `ofv` under [`SaemOfv::Imp`]; `None` under `saem` and `agq`.
    pub mc_standard_error: Option<f64>,
    /// Importance samples per subject under `imp`; `None` under `saem` and `agq`.
    pub n_samples: Option<usize>,
    /// Quadrature nodes per random effect under `agq`; `None` under `saem` and `imp`.
    pub n_nodes: Option<usize>,
    /// The FOCE/Laplace objective `2·pop_nll` at the same estimates (pre-#2973 OFV).
    pub foce_ofv: f64,
}

/// The prior on an Ω block under `method = bayes` (#1716; Pumas's `InverseWishart`,
/// `Wishart`, `LKJ` / `LKJCholesky`). Each is centred on the declared Ω: the inverse
/// Wishart and the Wishart have ν = n + 2 and the declared Ω as scale (Wishart: as mean).
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub enum OmegaPrior {
    /// Conjugate inverse Wishart (the default).
    #[default]
    InverseWishart,
    /// Wishart, mean the declared Ω.
    Wishart,
    /// LKJ(η) on the correlation, inverse-gamma on each variance.
    Lkj { eta: f64 },
}

/// Which marginal likelihood, if any, to evaluate at the converged VI estimate (the ELBO is a
/// bound, never written to `FitResult::ofv`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum ViFinalOfv {
    /// Leave `ofv` as `NaN` and warn (default).
    #[default]
    None,
    /// Reconverge EBEs and report the Laplace/FOCE `2·pop_nll`. For IS `−2 log L`, chain
    /// `method = [vi, imp]` with `imp_eval_only = true`.
    Laplace,
}

/// How `∂/∂η` of the VI data term is obtained (the analytic `Dual2` provider covers ODE,
/// `iiv_on_ruv`, SS and resets, so FD fallback is rare).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum ViEtaGrad {
    /// Analytic where served, central FD where declined (default).
    #[default]
    Auto,
    /// Analytic only — fail rather than silently drop to a much slower path.
    Analytic,
    /// FD everywhere (diagnostic).
    Fd,
}

/// How `KL(q ‖ N(0, Ω))` is evaluated: a variance choice (both unbiased); the analytic KL
/// lets `Ω` be taken in closed form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum ViKl {
    /// Closed-form KL and derivatives (default); a family without one falls back to
    /// [`ViKl::Mc`] with a warning.
    #[default]
    Analytic,
    /// Monte-Carlo KL with the path-derivative ("sticking the landing", Roeder et al. 2017)
    /// estimator: needed by families with no closed form, and a cross-check of the analytic
    /// KL (like [`ViEtaGrad::Fd`]). Noisier; raise `vi_mc_samples`.
    Mc,
}

/// The η–ε interaction flag for a stage running `method`: FOCEI on, FOCE off, else
/// `inherited`. The single copy of the rule (#1710), used by the stage loop, the parser,
/// the post-fit block and the standalone SIR / covariance entries.
pub fn interaction_for(method: EstimationMethod, inherited: bool) -> bool {
    match method {
        EstimationMethod::FoceI => true,
        EstimationMethod::Foce => false,
        _ => inherited,
    }
}

impl FitOptions {
    /// The inner-loop settings for this call's EBE solves (#426).
    pub(crate) fn inner_settings(&self) -> crate::estimation::inner_settings::InnerSettings {
        crate::estimation::inner_settings::InnerSettings {
            mode: self.inner_optimizer,
            warm: self.ebe_warm_start,
        }
    }

    /// Whether this call asked for FD gradients (#1613); see [`GradientMethod::forced_fd`].
    pub(crate) fn forces_fd(&self) -> bool {
        self.gradient_method == GradientMethod::Fd
    }

    /// Whether the `ode_abstol` key was set explicitly, at any value (#2960).
    pub(crate) fn sets_ode_abstol(&self) -> bool {
        self.user_set_keys.iter().any(|k| k == "ode_abstol")
    }

    /// The ODE solver fields this caller moved away from their defaults (#1212), armed by
    /// [`fit`](crate::fit) for the run and merged over the spec's parse-time
    /// `OdeSpec::solver_opts`. A field is carried only when it differs from
    /// [`FitOptions::default`] (equal to [`OdeSolverOptions::default`](crate::ode::OdeSolverOptions),
    /// pinned by a test), so a model file's pinned tolerance wins over an untouched field.
    /// `ode_abstol` is also carried when its key was set, at whatever value (#2960): a caller
    /// who names `1e-6` gets it over a model file that pinned something else.
    pub(crate) fn ode_solver_override(&self) -> crate::ode::solver::OdeSolverOverride {
        let d = Self::default();
        crate::ode::solver::OdeSolverOverride {
            reltol: (self.ode_reltol != d.ode_reltol).then_some(self.ode_reltol),
            abstol: (self.ode_abstol != d.ode_abstol || self.sets_ode_abstol())
                .then_some(self.ode_abstol),
            max_steps: (self.ode_max_steps != d.ode_max_steps).then_some(self.ode_max_steps),
            method: (self.ode_method != d.ode_method).then_some(self.ode_method),
            stiff_abort_after: (self.ode_stiff_abort_after != d.ode_stiff_abort_after)
                .then_some(self.ode_stiff_abort_after),
            auto_switch: (self.ode_auto_switch != d.ode_auto_switch)
                .then_some(self.ode_auto_switch),
        }
    }

    /// Silence this fit's per-iteration console output (`verbose = false`, #1115). Every
    /// non-fatal message is still collected into `FitResult::warnings`.
    /// ```
    /// use ferx_model::types::FitOptions;
    /// assert!(!FitOptions::default().quiet().verbose);
    /// ```
    pub fn quiet(mut self) -> Self {
        self.verbose = false;
        self
    }

    /// The methods to execute: `methods` if non-empty, else `[method]`.
    pub fn method_chain(&self) -> Vec<EstimationMethod> {
        if self.methods.is_empty() {
            vec![self.method]
        } else {
            self.methods.clone()
        }
    }

    /// The methods running as pure evaluators (`imp` under `imp_eval_only`, `laplace` under
    /// `agq_eval_only`), chain-wide. Feeds [`crate::types::is_last_estimating_stage`].
    pub(crate) fn eval_only_methods(&self) -> Vec<EstimationMethod> {
        let mut v = Vec::new();
        if self.imp_eval_only {
            v.push(EstimationMethod::Imp);
        }
        if self.agq_eval_only {
            v.push(EstimationMethod::Laplace);
        }
        v
    }

    /// Whether every stage is a pure evaluator (standalone `imp_eval_only` /
    /// `agq_eval_only`), so the fit reports the initial estimates by request (#2716).
    pub(crate) fn evaluation_only_chain(&self) -> bool {
        let eval_only = self.eval_only_methods();
        self.method_chain().iter().all(|m| eval_only.contains(m))
    }

    /// Whether no stage estimates (#2799), the source of [`FitResult::evaluation_only`]:
    /// each stage is an evaluator ([`Self::evaluation_only_chain`]) or reads
    /// `outer_maxiter = 0` as `MAXEVAL=0` (`EstimationMethod::evaluates_at_maxiter_zero`).
    pub(crate) fn evaluation_only_run(&self) -> bool {
        let eval_only = self.eval_only_methods();
        self.method_chain().iter().all(|m| {
            eval_only.contains(m) || (self.outer_maxiter == 0 && m.evaluates_at_maxiter_zero())
        })
    }

    /// The stage that owns the post-fit covariance step: the last estimating stage (#615).
    /// Answers which stage owns it, not whether it runs.
    pub(crate) fn covariance_stage(&self) -> Option<EstimationMethod> {
        let chain = self.method_chain();
        let eval_only = self.eval_only_methods();
        (0..chain.len())
            .find(|&i| crate::types::is_last_estimating_stage(&chain, i, &eval_only))
            .map(|i| chain[i])
    }

    /// The first stage with no η–ε interaction (FOCE, or GN without `interaction`), or
    /// `None`. `iiv_on_ruv` needs interaction, so `crate::fit` refuses such a stage and
    /// `ruvsearch` reads this (#1182). Walks the whole chain: `method` is only the last stage.
    pub fn non_interaction_stage(&self) -> Option<EstimationMethod> {
        self.method_chain().into_iter().find(|m| match m {
            EstimationMethod::Foce => true,
            EstimationMethod::FoceGn | EstimationMethod::FoceGnHybrid => !self.interaction,
            _ => false,
        })
    }

    /// The AGQ node count when this stage's method is AGQ, else `None`. The single predicate
    /// the objective, gradient dispatch and reporting consult, so they cannot disagree
    /// about which method runs. Reads the per-stage `self.method`.
    pub fn agq_nodes(&self) -> Option<usize> {
        Self::agq_nodes_for(self.method, self.n_agq)
    }

    /// Stage-level quadrature dispatch without cloning the surrounding fit options.
    pub(crate) fn agq_nodes_for(method: EstimationMethod, n_agq: usize) -> Option<usize> {
        match method {
            // `n_agq = 1` is Laplace, `> 1` adaptive GH; same objective, gradient and stencil.
            EstimationMethod::Laplace => Some(n_agq.max(1)),
            // FOCEI with `n_agq > 1` is the Gauss-Newton-anchored quadrature refinement, live
            // for every in-analytic-scope model; `n_agq = 1` (the default) is plain FOCEI and
            // takes its own path (`None`). `check_model_options` rejects `focei, n_agq > 1`
            // only *outside* the analytic sensitivity scope (`E_FOCEI_NAGQ_UNSUPPORTED`).
            EstimationMethod::FoceI if n_agq > 1 => Some(n_agq),
            _ => None,
        }
    }

    /// Which Hessian scales the quadrature grid for this (stage's) method. Only meaningful
    /// when [`agq_nodes`](Self::agq_nodes) is `Some`: `Laplace` anchors on the exact
    /// conditional Hessian, `FoceI` on the Gauss-Newton `H̃`. See [`HessianAnchor`].
    pub fn hessian_anchor(&self) -> HessianAnchor {
        match self.method {
            EstimationMethod::FoceI => HessianAnchor::GaussNewton,
            _ => HessianAnchor::Exact,
        }
    }

    /// Covariance-step inner EBE tolerance that closed-form LTBS models tighten to when
    /// `cov_inner_tol` is unset: the `g = ln(f)` wrap amplifies a loose EBE into the Hessian
    /// (~65% inflated warfarin θ SEs at the `1e-5` default; correct at `≤ 1e-8`). Only the
    /// closed-form LTBS path (IOV included, #486; see
    /// [`CompiledModel::uses_closed_form_ltbs_inner`]) is tightened: blanket tightening drives
    /// some ill-conditioned inner Hessians indefinite.
    pub const LTBS_COV_INNER_TOL: f64 = 1e-8;

    /// Effective covariance-step inner tolerance: explicit `cov_inner_tol`, else `inner_tol`
    /// capped at [`LTBS_COV_INNER_TOL`](Self::LTBS_COV_INNER_TOL) when `ltbs_closed_form`.
    pub fn effective_cov_inner_tol(&self, ltbs_closed_form: bool) -> f64 {
        self.cov_inner_tol.unwrap_or_else(|| {
            if ltbs_closed_form {
                self.inner_tol.min(Self::LTBS_COV_INNER_TOL)
            } else {
                self.inner_tol
            }
        })
    }

    /// Fit inner EBE tolerance ceiling for closed-form LTBS models (IOV included, #486): the
    /// ~1e-9 provider-vs-`compute_predictions` gap makes the outer optimiser land
    /// nondeterministically on flat Ω directions at the loose default; `1e-6` pins them.
    pub const LTBS_FIT_INNER_TOL: f64 = 1e-6;

    /// Effective fit inner tolerance: `inner_tol`, capped at
    /// [`LTBS_FIT_INNER_TOL`](Self::LTBS_FIT_INNER_TOL) for closed-form LTBS unless the user
    /// set `inner_tol` explicitly.
    pub fn effective_inner_tol(&self, ltbs_closed_form: bool) -> f64 {
        let user_set_inner_tol = self.user_set_keys.iter().any(|k| k == "inner_tol");
        if ltbs_closed_form && !user_set_inner_tol {
            self.inner_tol.min(Self::LTBS_FIT_INNER_TOL)
        } else {
            self.inner_tol
        }
    }

    /// One warning per user-set key that no method in the chain consumes, listing the
    /// method-specific keys that are applicable (framework keys are not listed).
    pub fn unsupported_keys_warnings(&self) -> Vec<String> {
        if self.user_set_keys.is_empty() {
            return Vec::new();
        }
        let chain = self.method_chain();
        // A key is legit as long as some stage consumes it.
        let mut applicable: std::collections::BTreeSet<&'static str> =
            std::collections::BTreeSet::new();
        applicable.extend(framework_keys().iter().copied());
        let mut method_only: std::collections::BTreeSet<&'static str> =
            std::collections::BTreeSet::new();
        for &m in &chain {
            method_only.extend(method_specific_keys(m).iter().copied());
        }
        // The `saem_ofv = imp` readout runs the importance-sampling evaluator on these
        // options, so its seed and proposal keys are read (#3318). The readout runs only
        // when SAEM ends the chain; `imp_samples` / `imp_adapt_samples` are overridden by
        // the `saem_ofv_*` counts and stay unread.
        if chain.last() == Some(&EstimationMethod::Saem) && self.saem_ofv == SaemOfv::Imp {
            method_only.extend(SAEM_IMP_READOUT_KEYS.iter().copied());
        }
        applicable.extend(method_only.iter().copied());
        let chain_label: String = if chain.len() == 1 {
            chain[0].label().to_string()
        } else {
            chain.iter().map(|m| m.label()).collect::<Vec<_>>().join(" → ")
        };
        let available: Vec<&'static str> = method_only.iter().copied().collect();

        let mut seen = std::collections::HashSet::new();
        let mut warnings = Vec::new();
        for key in &self.user_set_keys {
            if key == "method" || key == "methods" {
                continue;
            }
            // A deprecated key gets its own notice rather than "not used by method".
            if let Some(notice) = deprecated_key_notice(key) {
                if seen.insert(key.clone()) {
                    warnings.push(notice.to_string());
                }
                continue;
            }
            if applicable.contains(key.as_str()) {
                continue;
            }
            if !seen.insert(key.clone()) {
                continue;
            }
            warnings.push(format!(
                "fit option `{}` is not used by method `{}` and will be ignored. \
                 Method-specific options for `{}`: {}",
                key,
                chain_label,
                chain_label,
                available.join(", ")
            ));
        }
        warnings.extend(self.inert_covariance_key_notices());
        warnings.extend(self.inert_imp_eval_only_key_notices());
        warnings
    }

    /// Notices for the MCEM-only `imp` keys set on a chain whose `imp` stage only evaluates.
    ///
    /// `iscale_*` and `imp_auto` are read by the estimating path only; the evaluator draws at
    /// a fixed scale and `imp_samples` (#2717). Keyed on `user_set_keys` because `imp_auto`
    /// defaults to `true`; a key another stage reads stays quiet.
    fn inert_imp_eval_only_key_notices(&self) -> Vec<String> {
        let chain = self.method_chain();
        if !self.imp_eval_only || !chain.contains(&EstimationMethod::Imp) {
            return Vec::new();
        }
        let read_by_another_stage = |key: &str| {
            chain
                .iter()
                .filter(|&&m| m != EstimationMethod::Imp)
                .any(|&m| method_specific_keys(m).contains(&key))
        };
        let mut seen = std::collections::HashSet::new();
        let mut notices = Vec::new();
        for key in &self.user_set_keys {
            let notice = match key.as_str() {
                "iscale_min" | "iscale_max" => format!(
                    "fit option `{key}` bounds the proposal-scale search of the estimating \
                     IMP iterations, but `imp_eval_only` runs an evaluation, which does not \
                     search a scale, so it has no effect. An evaluation's proposal is adapted \
                     only by `imp_adapt_passes`."
                ),
                "imp_auto" => "fit option `imp_auto` adapts the sample count of the estimating \
                     IMP iterations, but `imp_eval_only` runs an evaluation, which draws a \
                     fixed `imp_samples` per subject in each pass, so it has no effect. Raise \
                     `imp_samples` to lower the evaluation's Monte-Carlo error."
                    .to_string(),
                _ => continue,
            };
            if read_by_another_stage(key) || !seen.insert(key.clone()) {
                continue;
            }
            notices.push(notice);
        }
        notices
    }

    /// Notices for [`covariance_keys`] set on a chain whose covariance step never runs.
    /// Bayes reports posterior intervals and runs no covariance step, so all six keys are
    /// inert when [`Self::covariance_stage`] is Bayes. One rule over the group, not omission
    /// from each method's key list, which would print the typo diagnostic instead (#956).
    fn inert_covariance_key_notices(&self) -> Vec<String> {
        if !matches!(self.covariance_stage(), Some(EstimationMethod::Bayes)) {
            return Vec::new();
        }
        let mut seen = std::collections::HashSet::new();
        let mut notices = Vec::new();
        for key in &self.user_set_keys {
            if !covariance_keys().contains(&key.as_str()) {
                continue;
            }
            if !seen.insert(key.clone()) {
                continue;
            }
            notices.push(format!(
                "fit option `{key}` configures the post-fit covariance step, but this fit \
                 ends in Bayesian estimation, which reports posterior credible intervals \
                 instead of Hessian standard errors and runs no covariance step, so it \
                 has no effect."
            ));
        }
        notices
    }

    /// [`Self::unsupported_keys_warnings`] plus the **model-conditional** notices.
    /// The `ode_*` keys are method-agnostic but model-conditional: a silent no-op on a model
    /// that does not integrate (#517, #518).
    pub(crate) fn unsupported_keys_warnings_with_model(
        &self, model: &CompiledModel,
    ) -> Vec<String> {
        let mut warnings = self.unsupported_keys_warnings();
        if model.honors_ode_solver_opts() {
            return warnings;
        }
        let mut seen = std::collections::HashSet::new();
        for key in &self.user_set_keys {
            if !ode_solver_keys().contains(&key.as_str()) {
                continue;
            }
            if !seen.insert(key.clone()) {
                continue;
            }
            warnings.push(format!(
                "fit option `{key}` configures the ODE integrator, but this model has \
                 no `[odes]` block (and no closed-form absorption ODE twin), so it \
                 has no effect."
            ));
        }
        warnings
    }

    /// Warn when no method was set in the model file or by the caller (wrappers and the
    /// parser push `"method"` onto `user_set_keys`), so `method` silently defaulted.
    pub fn method_default_warning(&self) -> Option<String> {
        if self.user_set_keys.iter().any(|k| k == "method") {
            return None;
        }
        Some(format!(
            "No estimation method was specified in the model file or the call; \
             defaulting to `{}`. Set `method` in [fit_options] or pass it \
             explicitly to silence this warning.",
            self.method.label()
        ))
    }
}

/// `[fit_options]` keys the parser still accepts but nothing reads, each with the
/// warning [`FitOptions::unsupported_keys_warnings`] emits when it is set, on any method.
///
/// Each entry is removed, key and field together, at the next minor release.
pub fn deprecated_keys() -> &'static [(&'static str, &'static str)] {
    &[(
        "gn_lambda",
        "fit option `gn_lambda` has no effect: Gauss-Newton has used a trust region, not \
         Levenberg-Marquardt damping, since ferx 0.1.0. Remove the key from your settings; \
         it will be rejected from the next minor release.",
    )]
}

/// The [`deprecated_keys`] notice for `key`, if it is deprecated.
pub fn deprecated_key_notice(key: &str) -> Option<&'static str> {
    deprecated_keys().iter().find(|(k, _)| *k == key).map(|(_, notice)| *notice)
}

/// The `ode_*` subset of [`framework_keys`]: knobs that only ever reach the ODE
/// Kept separate so `FitOptions::unsupported_keys_warnings_with_model` can treat these
/// as model-conditional; a unit test pins the subset relation.
pub fn ode_solver_keys() -> &'static [&'static str] {
    &[
        "ode_reltol",
        "ode_abstol",
        "ode_max_steps",
        "ode_method",
        "ode_stiff_abort_after",
        "ode_auto_switch",
        "ode_ofv_check",
    ]
}

/// The covariance subset of [`framework_keys`]: knobs that only ever reach the post-fit
/// covariance step (`crate::estimation::covariance::run_covariance_step`).
///
/// Kept separate because the covariance step is skipped when the covariance stage is
/// Bayes; a unit test pins the subset relation. `cov_inner_tol` belongs here, not per
/// method: its applicability depends on whether the step runs (#956).
pub fn covariance_keys() -> &'static [&'static str] {
    &[
        "covariance",
        "covariance_method",
        "covariance_fallback",
        "analytic_cov_hessian",
        "fd_hessian_step",
        "cov_inner_tol",
    ]
}

/// Framework-level fit-option keys, consumed by every method (kept separate from
/// `method_specific_keys` so warnings suggest only method-specific keys).
pub fn framework_keys() -> &'static [&'static str] {
    &[
        // Covariance step (`covariance_keys()`, kept in the same order).
        "covariance",
        "covariance_method",
        "covariance_fallback",
        "analytic_cov_hessian",
        "fd_hessian_step",
        "cov_inner_tol",
        "verbose",
        "sir",
        "sir_samples",
        "sir_resamples",
        "sir_seed",
        "sir_keep_samples",
        "sir_keep_diagnostics",
        "sir_df",
        "sir_scale",
        "bloq_method",
        "bloq",
        "npde_nsim",
        "npde_seed",
        "npde_match",
        "mu_referencing",
        "threads",
        "n_starts",
        "start_sigma",
        "multi_start_seed",
        "gradient",
        "gradient_method",
        "iov_column",
        "iov_occasion",
        "optimizer_trace",
        "scale_params",
        "parameter_scaling",
        "max_unconverged_frac",
        "min_obs_for_convergence_check",
        "ebe_warm_start",
        "report_final_gradient",
        "inits_from_nca",
        "frem_predictions",
        "frem_sigma",
        // ODE-solver knobs: gated on the model being ODE, not on the method.
        "ode_reltol",
        "ode_abstol",
        "ode_max_steps",
        "ode_method",
        "ode_stiff_abort_after",
        "ode_auto_switch",
        "ode_ofv_check",
        // Checkpoint / restart (#755): method-independent.
        "checkpoint",
        "checkpoint_interval_secs",
    ]
}

/// Fit-option keys meaningful only for a particular method. `method` / `methods` are
/// omitted (they select the chain itself).
pub fn method_specific_keys(m: EstimationMethod) -> &'static [&'static str] {
    match m {
        EstimationMethod::Foce => &[
            "maxiter",
            "inner_maxiter",
            "inner_tol",
            "inner_restarts",
            "inner_kick",
            "inner_screen",
            "inner_twin_seed",
            "inner_optimizer",
            "optimizer",
            "outer_xtol",
            "outer_ftol",
            "steihaug_max_iters",
            "trust_region_hessian",
            "global_search",
            "global_maxeval",
            "stagnation_guard",
            "reconverge_gradient_interval",
            "nn_l2",
            "nn_smooth",
        ],
        // `n_agq = 1` is plain FOCEI, `> 1` is GN-anchored quadrature.
        EstimationMethod::FoceI => &[
            "n_agq",
            "maxiter",
            "inner_maxiter",
            "inner_tol",
            "inner_restarts",
            "inner_kick",
            "inner_screen",
            "inner_twin_seed",
            "inner_optimizer",
            "optimizer",
            "outer_xtol",
            "outer_ftol",
            "steihaug_max_iters",
            "trust_region_hessian",
            "global_search",
            "global_maxeval",
            "stagnation_guard",
            "reconverge_gradient_interval",
            "nn_l2",
            "nn_smooth",
        ],
        // `n_agq = 1` is Laplace, `> 1` is adaptive Gauss–Hermite quadrature.
        EstimationMethod::Laplace => &[
            "n_agq",
            "agq_eval_only",
            "maxiter",
            "inner_maxiter",
            "inner_tol",
            "inner_restarts",
            "inner_kick",
            "inner_screen",
            "inner_twin_seed",
            "inner_optimizer",
            "optimizer",
            "outer_xtol",
            "outer_ftol",
            "steihaug_max_iters",
            "trust_region_hessian",
            "global_search",
            "global_maxeval",
            "stagnation_guard",
            "reconverge_gradient_interval",
            "nn_l2",
            "nn_smooth",
        ],
        EstimationMethod::FoceGn => &[
            "maxiter",
            "inner_maxiter",
            "inner_tol",
            "inner_restarts",
            "inner_kick",
            "inner_screen",
            "inner_twin_seed",
            "inner_optimizer",
            "nn_l2",
            "nn_smooth",
        ],
        EstimationMethod::FoceGnHybrid => &[
            "maxiter",
            "inner_maxiter",
            "inner_tol",
            "inner_restarts",
            "inner_kick",
            "inner_screen",
            "inner_twin_seed",
            "inner_optimizer",
            "optimizer",
            "outer_xtol",
            "outer_ftol",
            "steihaug_max_iters",
            "trust_region_hessian",
            "global_search",
            "global_maxeval",
            "stagnation_guard",
            "reconverge_gradient_interval",
            "nn_l2",
            "nn_smooth",
        ],
        EstimationMethod::Saem => &[
            "inner_maxiter",
            "inner_tol",
            "inner_optimizer",
            "n_exploration",
            "n_exploration_min",
            "n_exploration_max",
            "n_convergence",
            "n_chains",
            "isample_m1",
            "isample_m1b",
            "isample_m2",
            "isample_m3",
            "isample_imh",
            "isample_hmc",
            "isample_nuts",
            "isample_mala",
            "iaccept",
            "mceta",
            "saem_step_exponent",
            "n_mh_steps",
            "n_leapfrog",
            "saem_n_leapfrog",
            "adapt_interval",
            "scale_adaptation",
            "saem_scale_adaptation",
            "scale_deadband",
            "saem_scale_deadband",
            "mstep_damping",
            "saem_mstep_damping",
            "mstep_solver",
            "saem_mstep_solver",
            "mstep_draws",
            "saem_mstep_draws",
            "mstep_optimizer",
            "saem_kernel",
            "saem_px_omega",
            "saem_imh_proposals",
            "saem_imh_refresh",
            "saem_imh_defensive",
            "saem_imh_min_obs_per_eta",
            "omega_burnin",
            "saem_px",
            "conddist",
            "saem_conddist",
            "conddist_nsamp",
            "conddist_burnin",
            "conddist_keep_samples",
            "seed",
            "saem_seed",
            "saem_ofv",
            "saem_ofv_samples",
            "saem_ofv_nodes",
            "saem_ofv_pilot_samples",
        ],
        EstimationMethod::Imp => &[
            "imp_samples",
            "imp_proposal_df",
            "imp_seed",
            "imp_low_ess_threshold",
            "imp_adapt_passes",
            "imp_adapt_samples",
            "imp_iterations",
            "imp_averaging",
            "imp_eval_only",
            "imp_sobol",
            "inner_maxiter",
            "inner_tol",
            "iscale_min",
            "iscale_max",
            "frem_rao_blackwell",
            "imp_auto",
            "imp_max_time",
            "imp_defensive_alpha",
            "mstep_optimizer",
        ],
        EstimationMethod::Impmap => &[
            "inner_maxiter",
            "inner_tol",
            "inner_optimizer",
            "impmap_iterations",
            "impmap_samples",
            "impmap_proposal_df",
            "impmap_seed",
            "impmap_averaging",
            "impmap_low_ess_threshold",
            "imp_adapt_passes",
            "impmap_trace",
            "impmap_mceta",
            "impmap_sobol",
            "iscale_min",
            "iscale_max",
            "frem_rao_blackwell",
            "impmap_auto",
            "impmap_max_time",
            // Both spellings write the same field (#528).
            "impmap_defensive_alpha",
            "imp_defensive_alpha",
            "mstep_optimizer",
        ],
        EstimationMethod::Bayes => &[
            "inner_maxiter",
            "inner_tol",
            "n_mh_steps",
            "n_leapfrog",
            "bayes_warmup",
            "bayes_iters",
            "bayes_chains",
            "bayes_thin",
            "bayes_seed",
            "bayes_omega_prior",
        ],
        EstimationMethod::Vi => &[
            // Only for `vi_final_ofv = laplace` EBE reconvergence.
            "inner_maxiter",
            "inner_tol",
            "vi_iters",
            "vi_mc_samples",
            "vi_lr",
            "vi_grad_clip",
            "vi_family",
            "vi_omega_update",
            "vi_sigma_update",
            "vi_avg_last",
            "vi_eta_grad",
            "vi_kl",
            "vi_final_ofv",
            "vi_seed",
        ],
    }
}

/// Trial design specification parsed from `[simulation]` block
#[derive(Debug, Clone)]
pub struct SimulationSpec {
    pub n_subjects: usize,
    pub dose_amt: f64,
    pub dose_cmt: usize,
    pub obs_times: Vec<f64>,
    pub seed: u64,
    /// Administrative censoring horizon for TTE endpoints (`[simulation] horizon`): overrides
    /// the per-record `observation_window` for every cause. Required when the model has a
    /// TTE endpoint and synthetic subjects are generated.
    pub horizon: Option<f64>,
    /// Optional per-subject covariates: (name, values) — length must equal n_subjects
    pub covariates: Vec<(String, Vec<f64>)>,
}

/// Full parsed model including simulation spec and fit options
pub struct ParsedModel {
    pub model: CompiledModel,
    pub simulation: Option<SimulationSpec>,
    /// Parsed `[adaptive_dosing]` block (#391); `None` when absent.
    pub adaptive_dosing: Option<crate::sim::adaptive::AdaptiveDosingSpec>,
    pub fit_options: FitOptions,
    /// `[covariates]` block declarations. `None` when absent (every non-standard column is a
    /// covariate); `Some` is authoritative. Drives the readers and
    /// [`FitResult::covariate_table`].
    pub covariate_decls: Option<Vec<CovariateDecl>>,
    /// `[data] path`, resolved relative to the model file (#690). An external path always
    /// overrides it — see `crate::api::resolve_data_path`.
    pub data_path: Option<String>,
    /// `[data]` column remappings `(canonical_role_lowercase, actual_csv_header)` (#730),
    /// e.g. `("time", "TAFD")`.
    pub column_map: Vec<(String, String)>,
    /// 1-based source line of each unnamed `[block]` header, keyed by lowercased block type
    /// (used by `ferx check`). Empty for programmatic models.
    pub block_lines: std::collections::HashMap<String, usize>,
    /// Data-derived bindings this parse was given (#1064, #1111), carried so a second
    /// binder re-parses with them still in hand.
    pub bindings: crate::parser::model_parser::ParseBindings,
}

// #2799: the usability verdict beside `converged`, in its own file.
#[path = "types_fit_status.rs"]
pub mod fit_status;
pub use fit_status::{FitStatus, StatusReason};

// #2867: what each start of a multi-start fit did, and the summary of their spread.
#[path = "types_multi_start.rs"]
pub mod multi_start;
pub use multi_start::StartRecord;
pub use multi_start::{StartSpread, START_AGREE_OFV};

/// Minimal `CompiledModel` factories for unit tests.
#[cfg(any(test, feature = "test-support"))]
#[path = "types_test_helpers.rs"]
pub mod test_helpers;
