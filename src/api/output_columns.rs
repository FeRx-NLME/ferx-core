//! Extracted verbatim from `api/mod.rs` (production peel). See the module-
//! doc / Key Modules table for the split rationale.
use super::*;
use crate::cold_sort::ColdSort;
use nalgebra::DVector;
use std::collections::HashMap;

/// Time after the most recent **absorbed** dose at time `t` (SS-aware), shifting
/// each dose by its own lag from `dose_lagtimes`. Missing entries — a slice
/// shorter than `subject.doses`, or `&[]` — default to zero lag. Returns NaN when
/// no dose has a referent at `t`. Shared by the per-observation TAD column and
/// the model-based integral grid so both apply identical per-dose-lag logic.
///
/// Delegates to [`crate::dosing::tad_at`], which folds the same per-dose
/// [`crate::dosing::tad_referent`] the ODE predictors integrate under — so the reported
/// column and the injected `TAD` cannot disagree. They did before #1126: inside a seeded
/// steady-state dose's pre-arrival window this fold had no candidate at all and the sdtab
/// cell came out **blank**, while the predictors were integrating under an anchor of their
/// own. `tad_at`'s no-referent answer is `NaN`, the sdtab convention, rather than the
/// predictors' first-arrival fallback, which exists to keep an integration finite and would
/// report a negative `TAD` in a column that means "not yet dosed".
///
/// Kept as a named wrapper rather than inlined at its two call sites (the per-observation
/// column and the `[derived]` integral grid) because those call it with a `&Subject` and the
/// doc above is what they are reading.
///
/// Not to be confused with `io::output`'s sdtab **fallback**, which is the branch taken when
/// no lagged per-observation `TAD` was computed at all: that one reads
/// [`crate::types::Subject::data_tad`], which is lag-free and carries #1182's tie convention.
/// This is the lag-aware column those values populate.
pub(crate) use crate::model_checks::{is_mixture_class_column, output_echo_columns, MIXNUM_COLUMN};

fn tad_at_time(subject: &Subject, t: f64, dose_lagtimes: &[f64]) -> f64 {
    crate::dosing::tad_at(&subject.doses, dose_lagtimes, t)
}

/// Compute TAFD (time after first dose) and TAD (time after last dose, SS-aware)
/// for observation index `obs_idx` of `subject`.
///
/// `dose_lagtimes[d]` is the absorption lag for dose `d`, evaluated with that
/// dose's occasion kappa and covariate snapshot (see [`crate::pk::predict_iov`]).
/// Each dose's effective arrival is `dose.time + dose_lagtimes[d]`, so under a lag
/// that varies across doses — IOV on the lag, or a time-varying covariate — a dose
/// given in one occasion is shifted by its *own* lag rather than the observation's,
/// which matters for the most-recent-dose pick (e.g. BID dosing spanning two
/// occasions). Missing entries default to zero lag, so callers with no lag can
/// pass `&[]`. TAFD is unaffected — measured from the raw first-dose time, not the
/// lagged arrival.
pub fn tafd_tad_for_subject(
    subject: &Subject, obs_idx: usize, dose_lagtimes: &[f64],
) -> (f64, f64) {
    let obs_time = subject.obs_times[obs_idx];
    let first_dose_time = subject.occasion_first_dose_time(obs_time);
    let tafd = if first_dose_time.is_finite() { obs_time - first_dose_time } else { f64::NAN };
    let tad = tad_at_time(subject, obs_time, dose_lagtimes);
    (tafd, tad)
}

/// Trapezoid integration over (time, value) pairs.
/// Observation times are not guaranteed to be sorted (preserved in input row
/// order), so sort by time before integrating to prevent negative dt windows.
///
/// `pub(crate)` so the reactive driver's window AUC (`auc_target_attainment`, #391
/// S2.5b, #943) shares this one implementation rather than carrying a second copy of
/// the rule. The sort is stable, so two nodes at one time — the value a break found and
/// the value it left — keep their order and form a zero-width panel.
pub(crate) fn trapezoid(points: &[(f64, f64)]) -> f64 {
    if points.len() < 2 {
        return f64::NAN;
    }
    let mut sorted = points.to_vec();
    sorted.cold_sort_by(&|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut auc = 0.0;
    for w in sorted.windows(2) {
        let dt = w[1].0 - w[0].0;
        auc += dt * (w[0].1 + w[1].1) * 0.5;
    }
    auc
}

/// One dense readout's `[derived]` context: its governing record's covariates, full
/// `[η | κ]` and individual parameters (#3423).
struct GridRecord<'s> {
    cov: &'s HashMap<String, f64>,
    eta: Vec<f64>,
    indiv: HashMap<String, f64>,
}

/// The model's IPRED and PRED at `readouts` on compartment `cmt` (the column's `cmt = N`,
/// #3443), and each readout's governing-record context (`recs[at[k]]`) (#3423). The
/// predictions come from `pk::readouts::individual_predictions_at`
/// — IPRED at the subject's `η̂` and κ̂, PRED at `η = κ = 0`, as the sdtab's — and are `NaN`
/// where that engine has no readouts, or when `with_predictions` is false (the expression
/// reads neither).
struct DenseGrid<'s> {
    /// The expression reads a prediction this subject's engine cannot give between records:
    /// the column is `NaN` (a `max` must not fold the `NaN`s away to `-inf`).
    unsupported: bool,
    ipred: Vec<f64>,
    pred: Vec<f64>,
    at: Vec<usize>,
    recs: Vec<GridRecord<'s>>,
    /// The column's `cmt = N`, the CMT a grid point reads (#3457).
    cmt: Option<usize>,
}

/// The `[derived]` context of dense readout `k` of `dg` (#3423): its governing record's
/// covariates, `[η | κ]` and individual parameters, the model's IPRED/PRED there, `time` on the
/// user's clock and the grid's `TAFD`/`TAD`. A readout has no row, so no `DV`; its CMT is the
/// column's `cmt = N` (#3457), else `NaN` (#3445). Dense compartment states are a follow-up
/// (#3423 §6).
fn grid_context<'a>(
    theta: &'a [f64], dg: &'a DenseGrid<'_>, k: usize, time: f64, (tafd, tad): (f64, f64),
    prev_derived: &'a HashMap<String, f64>, compartment_names: &'a [String],
) -> crate::types::DerivedContext<'a> {
    let rec = &dg.recs[dg.at[k]];
    crate::types::DerivedContext {
        theta,
        eta: &rec.eta,
        indiv_params: &rec.indiv,
        covariates: rec.cov,
        ipred: dg.ipred[k],
        pred: dg.pred[k],
        dv: f64::NAN,
        time,
        tafd,
        tad,
        cmt: dg.cmt.map_or(f64::NAN, |n| n as f64),
        prev_derived,
        compartments: &[],
        compartment_names,
    }
}

/// The time an `at()` target reads (#3423), snapped onto a dose arrival or a reset within
/// [`crate::dosing::TAD_EPS`]. A referent plus a dosing interval, or a typed `time = T`, can
/// miss an arrival by an ULP (an `ADDL` dose is `t0 + k·II`, a lagged one `t + lag`), and a
/// left-limit readout one ULP past a bolus reads its peak.
fn snap_onto(target: f64, events: &[f64]) -> f64 {
    events.iter().copied().find(|e| (target - e).abs() <= crate::dosing::TAD_EPS).unwrap_or(target)
}

#[allow(clippy::too_many_arguments)]
fn dense_grid<'s>(
    model: &CompiledModel, subject: &Subject, vsubject: &'s Subject, theta: &[f64],
    eta_hat: &[f64], kappas: &[DVector<f64>], combined_for: &dyn Fn(u32) -> Vec<f64>,
    mix_class: Option<usize>, cmt: Option<usize>, readouts: &[crate::pk::readouts::Readout],
    with_predictions: bool,
) -> DenseGrid<'s> {
    use crate::pk::readouts::{governing_records, individual_predictions_at, record_inputs};
    let nan = || vec![f64::NAN; readouts.len()];
    let unsupported =
        with_predictions && crate::pk::readouts::dense_support(model, subject, cmt).is_err();
    let (ipred, pred) = if with_predictions && !unsupported {
        let rows: Vec<&[f64]> = kappas.iter().map(|k| k.as_slice()).collect();
        let zero = vec![0.0_f64; model.n_eta + model.n_kappa];
        let no_kappa: &[&[f64]] = &[];
        (
            individual_predictions_at(model, subject, theta, eta_hat, &rows, cmt, readouts)
                .unwrap_or_else(|_| nan()),
            individual_predictions_at(model, subject, theta, &zero, no_kappa, cmt, readouts)
                .unwrap_or_else(|_| nan()),
        )
    } else {
        (nan(), nan())
    };
    let mut recs: Vec<GridRecord<'s>> = Vec::new();
    let mut at = Vec::with_capacity(readouts.len());
    let mut last = None;
    for rec in governing_records(subject, readouts).unwrap_or_default() {
        if last != Some(rec) {
            // Covariate values from the population as read; the occasion label (a derived
            // `iov_occasion` rule writes it into the route population) and the clock from
            // the route subject (#3456).
            let (_, occ, t) = record_inputs(subject, rec);
            let (cov, _, _) = record_inputs(vsubject, rec);
            let eta = combined_for(occ);
            let indiv = model.indiv_param_value_map(theta, &eta, cov, t, mix_class);
            recs.push(GridRecord { cov, eta, indiv });
            last = Some(rec);
        }
        at.push(recs.len() - 1);
    }
    DenseGrid { unsupported, ipred, pred, at, recs, cmt }
}

/// Readouts for a dense aggregate (#3423) over `[lo, hi]` of session `s`: the grid
/// `lo + k·step`, joined with the session's observation times. A right-open window `[lo, hi)`
/// adds the left limit at `hi` (`Before`): the trough before a dose at the window's edge is
/// this window's, the next dose's peak the next window's.
fn aggregate_readouts(
    lo: f64, hi: f64, step: f64, right_open: bool, obs_times: impl Iterator<Item = f64>,
) -> Vec<crate::pk::readouts::Readout> {
    use crate::pk::readouts::Readout;
    let inside = |t: f64| t >= lo && if right_open { t < hi } else { t <= hi };
    let n = ((hi - lo) / step + 1e-9).floor() as usize;
    let mut rs: Vec<Readout> =
        (0..=n).map(|k| lo + k as f64 * step).filter(|&t| inside(t)).map(Readout::after).collect();
    rs.extend(obs_times.filter(|&t| inside(t)).map(Readout::after));
    if right_open {
        rs.push(Readout::before(hi));
    }
    rs.sort_by(|a, b| a.time.total_cmp(&b.time).then(a.side.cmp(&b.side)));
    rs.dedup();
    rs
}

/// The value an `[output]` echo column `name` reads at one row: the row's covariates
/// first, then its individual parameters, each matched by `derived_match` (#3476), the
/// rule `[derived]` reads use. The key spelt as written wins, else the single key
/// `name` is the all-upper or all-lower spelling of; never a `HashMap`'s iteration
/// order, which gave `WT` and `wt` a per-row random winner. An ambiguous source reads
/// `NaN` and stops there (validation refuses that name before any run); no match in
/// either source reads `NaN`.
fn echo_value(cov: &HashMap<String, f64>, indiv: &HashMap<String, f64>, name: &str) -> f64 {
    use crate::parser::model_parser::{derived_match, DerivedMatch};
    for source in [cov, indiv] {
        match derived_match(source.iter().map(|(k, &v)| (k.as_str(), v)), name) {
            DerivedMatch::One(v) => return v,
            DerivedMatch::Ambiguous(_) => return f64::NAN,
            DerivedMatch::None => {}
        }
    }
    f64::NAN
}

/// Compute all [derived] and [output] columns post-fit, storing results in
/// each SubjectResult's `extra_columns` field.
/// `population` is the route population (pruned by `fitted_population`): it decides
/// each subject's engine, predictions, compartment states and occasion labels.
/// `values` holds the same subjects and records as read, before the prune: every
/// covariate value `[derived]` or `[output]` reads comes from it, so the prune decides
/// only the route, never a value (#3456). Callers that never prune pass the same
/// population twice.
/// `mixest` (#985) is the fitted per-subject mixture class (0-based); `None` for
/// non-mixture fits. `[derived]` / `[output]` expressions and `pk_param_fn` can
/// branch on `MIXNUM`, so each subject's columns are evaluated under its own class
/// guard rather than the class-1 default.
pub(crate) fn compute_extra_output_columns(
    model: &CompiledModel, population: &Population, values: &Population, theta: &[f64],
    kappas_per_subject: &[Vec<DVector<f64>>], subjects: &mut [SubjectResult],
    mixest: Option<&[usize]>,
) {
    use crate::types::{AggFunction, DerivedContext, DerivedKind, IntegralStep, IntegralWindow};

    debug_assert_eq!(
        values.subjects.len(),
        population.subjects.len(),
        "`values` must hold the same subjects as `population` (#3456)"
    );
    let per_subject = |si: usize| -> (Vec<f64>, Vec<(String, Vec<f64>)>) {
        let sr = &subjects[si];
        let mut cols: Vec<(String, Vec<f64>)> = Vec::new();
        // `MIXNUM` is 1-based; `mixest` is the 0-based fitted class.
        let mix_class: Option<usize> = mixest.and_then(|m| m.get(si)).map(|&c| c + 1);
        let _mix_guard = mix_class.map(crate::parser::model_parser::MixtureClassGuard::enter);
        let subject = &population.subjects[si];
        let vsubject = &values.subjects[si];
        debug_assert!(
            vsubject.obs_times.len() == subject.obs_times.len()
                && vsubject.doses.len() == subject.doses.len()
                && vsubject.pk_only_times.len() == subject.pk_only_times.len(),
            "`values` must hold the same records as `population` (#3456)"
        );
        let eta_hat = sr.eta.as_slice();
        let n_obs = sr.ipred.len();

        // Per-observation full eta vector [BSV η … | occasion κ …].
        //
        // `eta_hat` (= `sr.eta`) is BSV-only (length `n_eta`); for IOV models
        // (`n_kappa > 0`) `pk_param_fn` and `[derived]` expressions expect the
        // full `n_eta + n_kappa` vector, with the kappas belonging to *this
        // observation's occasion*. Mirror `pk::predict_iov`'s occasion→kappa
        // selection exactly so the post-fit derived/diagnostic columns use the
        // same per-occasion kappa as the predictions that drove the fit. Without
        // this the kappa slots silently read 0 for every observation (issue #238).
        let subj_kappas: &[DVector<f64>] =
            kappas_per_subject.get(si).map(|v| v.as_slice()).unwrap_or(&[]);
        let layout = crate::stats::stacked_layout::StackedLayout::of(model, subject);
        let combined_for = |occ_id: u32| -> Vec<f64> {
            let mut c = Vec::with_capacity(eta_hat.len() + model.n_kappa);
            c.extend_from_slice(eta_hat);
            if model.n_kappa > 0 {
                match layout.group_of(occ_id) {
                    Some(k) if k < subj_kappas.len() => {
                        c.extend_from_slice(subj_kappas[k].as_slice())
                    }
                    _ => c.extend(std::iter::repeat_n(0.0, model.n_kappa)),
                }
            }
            c
        };
        let per_obs_eta_full: Vec<Vec<f64>> = (0..n_obs)
            .map(|j| combined_for(crate::pk::obs_row_occasion(subject, j).unwrap_or(u32::MAX)))
            .collect();

        // Per-dose absorption lag, each evaluated with that dose's occasion kappa
        // and covariate snapshot (mirrors predict_iov's per-dose PK params). TAD
        // shifts every dose by its own lag, so a dose given in one occasion is not
        // mis-shifted by the observation's lag — matters when the lag varies across
        // doses (IOV on the lag, or a time-varying covariate) and dosing spans the
        // differing values (e.g. BID across two occasions). Computed once per
        // subject (dose-indexed). Skipped entirely when the model declares no lag:
        // `dose_lagtimes` stays empty and `tad_at_time` falls back to zero lag,
        // so the common no-lag case pays nothing for this per-dose pass.
        let dose_lagtimes: Vec<f64> = if model.has_dose_lag() {
            let mut pk_dose: Vec<_> = (0..subject.doses.len())
                .map(|d| {
                    let occ = crate::pk::dose_row_occasion(subject, d).unwrap_or(u32::MAX);
                    let eta_d = combined_for(occ);
                    // Evaluate at this dose's time so a `TIME`-dependent lag (or
                    // any TIME-built-in parameter) is honoured per dose (#610), the
                    // TIME as written, as the prediction reads it (#1969).
                    (model.pk_param_fn)(
                        theta,
                        &eta_d,
                        subject.dose_cov(d),
                        subject.dose_param_time(d),
                    )
                })
                .collect();
            // An `ADDL`-implied dose is shifted by its parent row's lag (#1909): the
            // same post-pass the prediction's per-dose builders run, so TAD follows
            // `PARENT_DOSE_ATTRS` rather than a copy of it.
            crate::pk::inherit_parent_dose_attrs(model, subject, &mut pk_dose);
            pk_dose
                .iter()
                .enumerate()
                .map(|(d, pk_d)| {
                    // On ODE models the lag is keyed by dose compartment (`ALAGn`;
                    // issue #369), so resolve through `dose_attr_map` — the same
                    // single source of truth the prediction paths use — rather than
                    // the bare `PK_IDX_LAGTIME` slot, which a model declaring only
                    // `ALAG2` leaves at 0 (TAD would then ignore that route's lag).
                    // The analytical engine has one fixed route → the bare lag.
                    match &model.ode_spec {
                        Some(ode) => {
                            ode.dose_attr_map.lagtime_for_dose(&subject.doses[d], &pk_d.values)
                        }
                        None => pk_d.lagtime(),
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        // Per-observation PK params, indiv maps, TAFD, TAD
        let mut per_obs_cov: Vec<&HashMap<String, f64>> = Vec::with_capacity(n_obs);
        let mut per_obs_indiv: Vec<HashMap<String, f64>> = Vec::with_capacity(n_obs);
        let mut per_obs_tafd: Vec<f64> = Vec::with_capacity(n_obs);
        let mut per_obs_tad: Vec<f64> = Vec::with_capacity(n_obs);

        for (j, eta_full) in per_obs_eta_full.iter().enumerate() {
            let cov_j = vsubject.obs_cov(j);
            // Evaluate at this observation's time so the sdtab individual-parameter
            // columns honour the `TIME` built-in per row, matching IPRED (#610): the
            // TIME as written, the clock the prediction's parameters read (#1969).
            // The subject's own mixture class is passed explicitly rather than left to
            // the ambient guard above: `MIXNUM` defaults to class 1, so a lookup that
            // relies on the guard is one refactor away from reporting class-1 typical
            // values for every class-2 subject (PR #1379 review).
            let indiv_j = model.indiv_param_value_map(
                theta,
                eta_full,
                cov_j,
                subject.param_time_obs(j),
                mix_class,
            );
            let (tafd_j, tad_j) = tafd_tad_for_subject(subject, j, &dose_lagtimes);
            per_obs_cov.push(cov_j);
            per_obs_indiv.push(indiv_j);
            per_obs_tafd.push(tafd_j);
            per_obs_tad.push(tad_j);
        }

        // Compartment states and names for [derived] expressions.
        // Empty slices are used for observations where states are not available
        // (IOV subjects, analytical TV-covariate subjects — see W_DERIVED_CMT_* warnings).
        // The same names the parser and `check_derived_names` resolve against (#3445).
        let model_cmt_names: &[String] = model.derived_state_names();
        let per_obs_cmts: Vec<&[f64]> = (0..n_obs)
            .map(|j| sr.compartment_states.get(j).map(|v| v.as_slice()).unwrap_or(&[]))
            .collect();

        // Session infrastructure for EVID=3/4 stacked subjects.
        // For subjects with no resets (the common case) n_sessions=1, session_obs[0]
        // holds all observation indices, session_shift[0]=0, and obs_session[j]=0
        // for every j — zero overhead, identical downstream behaviour.
        let raw_time_of = |j: usize| -> f64 { subject.readout_time(j) };
        let n_sessions = subject.reset_times.len() + 1;
        let (session_obs, session_shift): (Vec<Vec<usize>>, Vec<f64>) = {
            let mut groups: Vec<Vec<usize>> = vec![Vec::new(); n_sessions];
            for j in 0..n_obs {
                // 1e-9: datareader inserts RESET_SEGMENT_GAP = 1.0 h between
                // sessions, so no real observation lands within 1e-9 h of a
                // reset boundary.  Larger than the ±1e-12 used for integral
                // window filters, which must match exact user-supplied endpoints.
                let s = subject
                    .reset_times
                    .iter()
                    .filter(|&&r| r <= subject.obs_times[j] + 1e-9)
                    .count();
                groups[s].push(j);
            }
            let shifts: Vec<f64> = groups
                .iter()
                .map(|g| g.first().map(|&j| subject.obs_times[j] - raw_time_of(j)).unwrap_or(0.0))
                .collect();
            (groups, shifts)
        };
        // Invert session_obs: obs_session[j] = session index for observation j.
        // Derived by inversion in O(n_obs) rather than re-scanning reset_times.
        let mut obs_session = vec![0usize; n_obs];
        for (s, indices) in session_obs.iter().enumerate() {
            for &j in indices {
                obs_session[j] = s;
            }
        }

        // Translate a raw-clock [from_raw, to_raw] window into the shifted
        // internal clock for session `s`, clamped so the grid never escapes
        // the session's boundaries.  Returns None when the window lies
        // entirely outside the session (grid should yield NaN).
        //
        // Clamping is only a no-op for the common crossover case where the
        // EVID=4 reset occurs at raw TIME=0 (so from_raw+shift == reset).
        // For resets at raw TIME>0 the lower clamp prevents the grid from
        // starting before the session, and the upper clamp prevents it from
        // crossing into the next session.
        let session_grid_window = |s: usize, from_raw: f64, to_raw: f64| -> Option<(f64, f64)> {
            let reset_start = if s == 0 { f64::NEG_INFINITY } else { subject.reset_times[s - 1] };
            let reset_end = subject.reset_times.get(s).copied().unwrap_or(f64::INFINITY);
            let from_sh = (from_raw + session_shift[s]).max(reset_start);
            let to_sh = (to_raw + session_shift[s]).min(reset_end);
            if from_sh < to_sh {
                Some((from_sh, to_sh))
            } else {
                None
            }
        };

        // [output] columns: covariates + indiv params not already in derived
        for col_name in output_echo_columns(model) {
            let mut col_vals = Vec::with_capacity(n_obs);
            for j in 0..n_obs {
                let v = echo_value(per_obs_cov[j], &per_obs_indiv[j], col_name);
                col_vals.push(v);
            }
            cols.push((col_name.clone(), col_vals));
        }

        // `[output] MIXNUM` on a `[mixture]` model (#2784): the subject's class, a
        // subject-level scalar repeated across its rows — the class its data were
        // simulated under where there is one, else the class this pass runs under (the
        // fitted MIXEST of a fit, the drawn class of a simulation). Written under the
        // canonical name so the sdtab writer recognises it and does not emit its own
        // simulated-class `MIXNUM` column beside it.
        if model.output_columns.iter().any(|c| is_mixture_class_column(model, c)) {
            let class = subject.simulated_mixnum.or(mix_class).map_or(f64::NAN, |k| k as f64);
            cols.push((MIXNUM_COLUMN.to_string(), vec![class; n_obs]));
        }

        // [derived] columns, evaluated in declaration order.
        // prev_derived_vecs stores the full per-row vector for each column evaluated
        // so far. For Aggregate/Integral (same scalar every row), all elements are
        // identical. This allows sequential references (`B = f(A)`) to see the
        // correct per-row value at index j, not just the last row's value.
        let mut prev_derived_vecs: HashMap<String, Vec<f64>> = HashMap::new();

        for spec in &model.derived_exprs {
            // `cmt = N` (#3443): the compartment grid points read, and the only CMT whose
            // observation rows count.
            let col_cmt = match &spec.kind {
                DerivedKind::Aggregate { cmt, .. }
                | DerivedKind::Integral { cmt, .. }
                | DerivedKind::At { cmt, .. } => *cmt,
                DerivedKind::PerRow { .. } => None,
            };
            let row_on_cmt = |j: usize| col_cmt.map_or(true, |n| subject.obs_cmts[j] == n);
            // Session-restricted LOCF of the earlier `[derived]` columns at grid time `t`,
            // over the rows on the column's CMT only: a grid point reads `CMT` as `N`, so it
            // must not carry a value forward from a row on another CMT (#3461 review).
            let grid_prev_at = |t: f64, s: usize| -> HashMap<String, f64> {
                prev_derived_vecs
                    .iter()
                    .map(|(name, vals)| {
                        let rows = session_obs[s].iter().copied().filter(|&j| row_on_cmt(j));
                        let first = rows.clone().next();
                        let val = rows
                            .map(|j| (subject.obs_times[j], vals[j]))
                            .filter(|&(obs_t, _)| obs_t <= t + 1e-12)
                            .last()
                            .map(|(_, v)| v)
                            .or_else(|| first.map(|j| vals[j]))
                            .unwrap_or(f64::NAN);
                        (name.clone(), val)
                    })
                    .collect()
            };
            // TAFD and TAD at grid time `t`, by the per-observation columns' rules.
            let grid_tafd_tad = |t: f64| -> (f64, f64) {
                let fd = subject.occasion_first_dose_time(t);
                let tafd = if fd.is_finite() { t - fd } else { f64::NAN };
                // Same per-dose-lag TAD as the per-observation column (shared `tad_at_time`),
                // so a `[derived]` grid value over TAD agrees with the `sdtab` TAD column
                // under IOV/TV-cov lag.
                (tafd, tad_at_time(subject, t, &dose_lagtimes))
            };
            let dense_at = |rs: &[crate::pk::readouts::Readout]| {
                dense_grid(
                    model,
                    subject,
                    vsubject,
                    theta,
                    eta_hat,
                    subj_kappas,
                    &combined_for,
                    mix_class,
                    col_cmt,
                    rs,
                    spec.dense_prediction,
                )
            };
            let col_vals: Vec<f64> = match &spec.kind {
                DerivedKind::PerRow { eval } => (0..n_obs)
                    .map(|j| {
                        let row_prev: HashMap<String, f64> =
                            prev_derived_vecs.iter().map(|(k, v)| (k.clone(), v[j])).collect();
                        let ctx = DerivedContext {
                            theta,
                            eta: &per_obs_eta_full[j],
                            indiv_params: &per_obs_indiv[j],
                            covariates: per_obs_cov[j],
                            ipred: sr.ipred[j],
                            pred: sr.pred[j],
                            dv: subject.observations[j],
                            time: raw_time_of(j),
                            tafd: per_obs_tafd[j],
                            tad: per_obs_tad[j],
                            cmt: subject.obs_cmt(j) as f64,
                            prev_derived: &row_prev,
                            compartments: per_obs_cmts[j],
                            compartment_names: model_cmt_names,
                        };
                        eval(&ctx)
                    })
                    .collect(),

                DerivedKind::Aggregate { func, value, filter, step, window, .. } => {
                    // The aggregate of `(time on the user's clock, value)` points, skipping
                    // `NaN` values; `NaN` when no point has one (a fold would give `±inf`).
                    let reduce = |pts: &[(f64, f64)]| -> f64 {
                        let pts: Vec<(f64, f64)> =
                            pts.iter().copied().filter(|(_, v)| !v.is_nan()).collect();
                        if pts.is_empty() {
                            return f64::NAN;
                        }
                        match func {
                            AggFunction::Max => {
                                pts.iter().map(|(_, v)| *v).fold(f64::NEG_INFINITY, f64::max)
                            }
                            AggFunction::Min => {
                                pts.iter().map(|(_, v)| *v).fold(f64::INFINITY, f64::min)
                            }
                            // Time of maximum value, on the dataset TIME clock so the sdtab
                            // column reflects the user's clock.
                            AggFunction::Tmax => pts
                                .iter()
                                .max_by(|(_, a), (_, b)| {
                                    a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                                })
                                .map(|(t, _)| *t)
                                .unwrap_or(f64::NAN),
                        }
                    };
                    // Observation row `j`, when it is on the column's CMT and passes the filter.
                    let obs_point = |j: usize| -> Option<(f64, f64)> {
                        if !row_on_cmt(j) {
                            return None;
                        }
                        let row_prev: HashMap<String, f64> =
                            prev_derived_vecs.iter().map(|(k, v)| (k.clone(), v[j])).collect();
                        let ctx = DerivedContext {
                            theta,
                            eta: &per_obs_eta_full[j],
                            indiv_params: &per_obs_indiv[j],
                            covariates: per_obs_cov[j],
                            ipred: sr.ipred[j],
                            pred: sr.pred[j],
                            dv: subject.observations[j],
                            time: raw_time_of(j),
                            tafd: per_obs_tafd[j],
                            tad: per_obs_tad[j],
                            cmt: subject.obs_cmt(j) as f64,
                            prev_derived: &row_prev,
                            compartments: per_obs_cmts[j],
                            compartment_names: model_cmt_names,
                        };
                        let include = filter.as_ref().map_or(true, |f| f(&ctx));
                        include.then(|| (raw_time_of(j), value(&ctx)))
                    };
                    // The dense aggregate (#3423) over session `s`'s readouts `rs`.
                    let dense_value = |rs: &[crate::pk::readouts::Readout], s: usize| -> f64 {
                        let dg = dense_at(rs);
                        if dg.unsupported {
                            return f64::NAN;
                        }
                        let pts: Vec<(f64, f64)> = rs
                            .iter()
                            .enumerate()
                            .filter_map(|(k, r)| {
                                let prev = grid_prev_at(r.time, s);
                                let t_raw = r.time - session_shift[s];
                                let ctx = grid_context(
                                    theta,
                                    &dg,
                                    k,
                                    t_raw,
                                    grid_tafd_tad(r.time),
                                    &prev,
                                    model_cmt_names,
                                );
                                let include = filter.as_ref().map_or(true, |f| f(&ctx));
                                include.then(|| (t_raw, value(&ctx)))
                            })
                            .collect();
                        reduce(&pts)
                    };
                    let session_obs_times =
                        |s: usize| session_obs[s].iter().map(|&j| subject.obs_times[j]);
                    // The aggregate over the window `[from_raw, to_raw)` of session `s`.
                    let window_value = |s: usize, from_raw: f64, to_raw: f64| -> f64 {
                        match step {
                            Some(st) => match session_grid_window(s, from_raw, to_raw) {
                                Some((fs, ts)) => dense_value(
                                    &aggregate_readouts(fs, ts, *st, true, session_obs_times(s)),
                                    s,
                                ),
                                None => f64::NAN,
                            },
                            None => {
                                let pts: Vec<(f64, f64)> = session_obs[s]
                                    .iter()
                                    .filter(|&&j| {
                                        let t = raw_time_of(j);
                                        t >= from_raw - 1e-12 && t < to_raw - 1e-12
                                    })
                                    .filter_map(|&j| obs_point(j))
                                    .collect();
                                reduce(&pts)
                            }
                        }
                    };
                    match (window, step) {
                        (None, None) => {
                            let pts: Vec<(f64, f64)> = (0..n_obs).filter_map(obs_point).collect();
                            vec![reduce(&pts); n_obs]
                        }
                        (None, Some(st)) => {
                            // Over each session's span: its first dose or observation to its
                            // last observation.
                            let mut result = vec![f64::NAN; n_obs];
                            for (s, js) in session_obs.iter().enumerate() {
                                let (Some(&first), Some(&last)) = (js.first(), js.last()) else {
                                    continue;
                                };
                                let start = if s == 0 {
                                    f64::NEG_INFINITY
                                } else {
                                    subject.reset_times[s - 1]
                                };
                                let hi = subject.obs_times[last];
                                let lo = subject
                                    .doses
                                    .iter()
                                    .map(|d| d.time)
                                    .filter(|&t| t >= start && t <= hi)
                                    .fold(subject.obs_times[first], f64::min);
                                let val = dense_value(
                                    &aggregate_readouts(lo, hi, *st, false, session_obs_times(s)),
                                    s,
                                );
                                for &j in js {
                                    result[j] = val;
                                }
                            }
                            result
                        }
                        (Some(IntegralWindow::Explicit { from, to }), _) => {
                            let mut result = vec![f64::NAN; n_obs];
                            for (s, js) in session_obs.iter().enumerate() {
                                let val = window_value(s, *from, *to);
                                for &j in js {
                                    result[j] = val;
                                }
                            }
                            result
                        }
                        (Some(IntegralWindow::Periodic { period, anchor }), _) => {
                            // One value per window; rows sharing a window share the evaluation.
                            let mut memo: HashMap<(usize, u64), f64> = HashMap::new();
                            (0..n_obs)
                                .map(|j| {
                                    let n_periods = ((raw_time_of(j) - anchor) / period).floor();
                                    let from_raw = anchor + n_periods * period;
                                    let s = obs_session[j];
                                    *memo.entry((s, from_raw.to_bits())).or_insert_with(|| {
                                        window_value(s, from_raw, from_raw + period)
                                    })
                                })
                                .collect()
                        }
                    }
                }

                DerivedKind::At { value, target, .. } => {
                    // Whether session `s` reads at `t` (internal clock): after its start and up
                    // to its reset, whose left limit is still this session's. At a session's
                    // first instant the left limit is the previous session's: `NaN`.
                    let in_session = |s: usize, t: f64| {
                        let start =
                            if s == 0 { f64::NEG_INFINITY } else { subject.reset_times[s - 1] };
                        let end = subject.reset_times.get(s).copied().unwrap_or(f64::INFINITY);
                        t > start && t <= end
                    };
                    // A jump happens only at a dose's arrival or a reset. Both targets snap
                    // onto one: an `ADDL` arrival `t0 + k·II` can sit an ULP below the typed
                    // `time = T`, and `T + session_shift` can miss a shifted dose the same way.
                    let events: Vec<f64> = subject
                        .doses
                        .iter()
                        .enumerate()
                        .map(|(d, dose)| dose.time + dose_lagtimes.get(d).copied().unwrap_or(0.0))
                        .chain(subject.reset_times.iter().copied())
                        .collect();
                    // Each row's readout `(time, session)` on the internal clock, if any.
                    let row_target: Vec<Option<(f64, usize)>> = (0..n_obs)
                        .map(|j| {
                            let s = obs_session[j];
                            let t = match *target {
                                crate::types::AtTarget::Time(t_raw) => t_raw + session_shift[s],
                                crate::types::AtTarget::Tad(x) => {
                                    subject.obs_times[j] - per_obs_tad[j] + x
                                }
                            };
                            let t = snap_onto(t, &events);
                            in_session(s, t).then_some((t, s))
                        })
                        .collect();
                    let mut points: Vec<(f64, usize)> =
                        row_target.iter().flatten().copied().collect();
                    points.sort_by(|a, b| a.0.total_cmp(&b.0));
                    points.dedup_by(|a, b| a.0 == b.0);
                    let readouts: Vec<crate::pk::readouts::Readout> = points
                        .iter()
                        .map(|&(t, _)| crate::pk::readouts::Readout::before(t))
                        .collect();
                    let dg = dense_at(&readouts);
                    let values: Vec<f64> = points
                        .iter()
                        .enumerate()
                        .map(|(k, &(t, s))| {
                            if dg.unsupported {
                                return f64::NAN;
                            }
                            let prev = grid_prev_at(t, s);
                            let ctx = grid_context(
                                theta,
                                &dg,
                                k,
                                t - session_shift[s],
                                grid_tafd_tad(t),
                                &prev,
                                model_cmt_names,
                            );
                            value(&ctx)
                        })
                        .collect();
                    row_target
                        .iter()
                        .map(|rt| {
                            rt.map_or(f64::NAN, |(t, _)| {
                                let k = points.partition_point(|p| p.0 < t);
                                values[k]
                            })
                        })
                        .collect()
                }

                DerivedKind::Integral {
                    integrand,
                    condition,
                    data_based,
                    uses_compartments,
                    window,
                    step,
                    ..
                } => {
                    // Trapezoidal integral over [from, to] in raw-clock coordinates,
                    // restricted to the observation indices in `j_indices` on the column's CMT (#3443).
                    //
                    // Raw time is used for the window filter, the trapezoid x-axis, and
                    // ctx.time so user expressions see the dataset TIME column value.
                    // TAFD and TAD come from per_obs_tafd/tad (shifted clock; the shift
                    // cancels because doses are on the same shifted timeline).
                    //
                    // Returns NaN when fewer than two points fall in [from, to] —
                    // correct for sparse or empty sessions; never silently inherited.
                    let eval_integral_obs_for = |j_indices: &[usize], from: f64, to: f64| -> f64 {
                        let pts: Vec<(f64, f64)> = j_indices
                            .iter()
                            .filter_map(|&j| {
                                let t_raw = raw_time_of(j);
                                if !row_on_cmt(j) || t_raw < from - 1e-12 || t_raw > to + 1e-12 {
                                    return None;
                                }
                                let row_prev: HashMap<String, f64> = prev_derived_vecs
                                    .iter()
                                    .map(|(k, v)| (k.clone(), v[j]))
                                    .collect();
                                let ctx = DerivedContext {
                                    theta,
                                    eta: &per_obs_eta_full[j],
                                    indiv_params: &per_obs_indiv[j],
                                    covariates: per_obs_cov[j],
                                    ipred: sr.ipred[j],
                                    pred: sr.pred[j],
                                    dv: subject.observations[j],
                                    time: t_raw,
                                    tafd: per_obs_tafd[j],
                                    tad: per_obs_tad[j],
                                    cmt: subject.obs_cmt(j) as f64,
                                    prev_derived: &row_prev,
                                    compartments: per_obs_cmts[j],
                                    compartment_names: model_cmt_names,
                                };
                                if condition.as_ref().map_or(false, |f| !f(&ctx)) {
                                    return None;
                                }
                                Some((t_raw, integrand(&ctx)))
                            })
                            .collect();
                        trapezoid(&pts)
                    };

                    let use_obs = *data_based || matches!(step, IntegralStep::ObsTimes);

                    // Per-session grid snapshots: covariate, lagtime, and indiv params
                    // from each session's first observation.  Only allocated for
                    // model-based integrals (`!use_obs`); stays empty — and is never
                    // indexed — when `use_obs = true`.
                    //
                    // This is the same "representative first-obs" approximation the old
                    // single-session grid used; it extends correctly per-session here.
                    let session_grid_cov: Vec<&HashMap<String, f64>> = if use_obs {
                        vec![]
                    } else {
                        session_obs
                            .iter()
                            .map(|g| {
                                g.first().map(|&j| per_obs_cov[j]).unwrap_or(&subject.covariates)
                            })
                            .collect()
                    };
                    // Per-session representative full eta vector (BSV η + the κ of
                    // the session's first observation's occasion). Mirrors the
                    // first-obs approximation used for session_grid_cov/indiv, so a
                    // model-based integral over an IOV session uses that occasion's
                    // κ rather than κ=0 (issue #238).
                    let session_grid_eta_full: Vec<&[f64]> = if use_obs {
                        vec![]
                    } else {
                        session_obs
                            .iter()
                            .map(|g| {
                                g.first()
                                    .map(|&j| per_obs_eta_full[j].as_slice())
                                    .unwrap_or(eta_hat)
                            })
                            .collect()
                    };

                    // Fine-grid trapezoidal integral for session `session_idx`.
                    // `from` / `to` must be in the shifted internal clock (raw + shift,
                    // clamped to session boundaries by `session_grid_window`).
                    // Nearest-IPRED and LOCF are restricted to the session's own obs
                    // so cross-session contamination can't occur.
                    // ctx.time is the shifted grid point — a known limitation: grid
                    // expressions referencing TIME see the internal clock, not raw TIME.
                    let eval_integral_grid = |from: f64, to: f64, session_idx: usize| -> f64 {
                        let grid_cov = session_grid_cov[session_idx];
                        let grid_eta_full = session_grid_eta_full[session_idx];
                        let n_steps = match step {
                            IntegralStep::Fixed(s) => {
                                let n = ((to - from) / s).ceil() as usize + 1;
                                n.max(2)
                            }
                            _ => 501,
                        };
                        let dt = (to - from) / (n_steps - 1) as f64;
                        // The last point is `to` exactly: one ULP past a reset would read the
                        // next session.
                        let grid_times: Vec<f64> = (0..n_steps)
                            .map(|k| if k + 1 == n_steps { to } else { from + k as f64 * dt })
                            .collect();
                        // The model's IPRED/PRED at each grid point and its governing record's
                        // context (#3423) — not the nearest observation's. The right edge is
                        // the left limit: a dose or a reset at `to` belongs to what follows.
                        let readouts: Vec<crate::pk::readouts::Readout> = grid_times
                            .iter()
                            .enumerate()
                            .map(|(k, &t)| {
                                if k + 1 == n_steps {
                                    crate::pk::readouts::Readout::before(t)
                                } else {
                                    crate::pk::readouts::Readout::after(t)
                                }
                            })
                            .collect();
                        let dg = dense_at(&readouts);

                        // Pre-compute per-grid-point compartment states when the integrand
                        // references compartments[i] or named state variables. For ODE models
                        // we re-run the solver at grid points (exact); for analytical models
                        // we evaluate the superposition formula at each grid point.
                        let grid_cmt_states: Vec<Vec<f64>> = if *uses_compartments {
                            // The engine serving this subject: the model itself, or the ODE
                            // twin of a closed-form transit/IG model (#1580).
                            let served = crate::pk::effective_model_for_eval(
                                model,
                                subject,
                                theta,
                                grid_eta_full,
                            );
                            if model.n_kappa > 0 {
                                // IOV subjects: a single fixed PK snapshot (one occasion's
                                // kappa) cannot represent a dose history spanning multiple
                                // occasions — the analytical superposition / single-pass
                                // solve here would mix occasions and be silently wrong
                                // (the same reason predict_iov uses the event-driven path).
                                // Return empty so every grid point evaluates to NaN,
                                // consistent with per-obs compartment_states being empty
                                // for IOV subjects. W_DERIVED_CMT_IOV_UNSUPPORTED explains why.
                                vec![]
                            } else if crate::parser::model_parser::compiled_model_uses_time_builtin(
                                model,
                            ) {
                                // TIME built-in in the individual parameters: a single
                                // fixed PK snapshot (grid_cov at one time) cannot
                                // represent parameters that vary along the grid, while
                                // ipred honours each event's time via the event-driven
                                // path. Return empty so every grid point evaluates to
                                // NaN — the same convention as IOV/TV/reset above.
                                //
                                // **Deliberately the narrow predicate.** The condition
                                // this arm needs is "the PK *snapshot* is not valid
                                // across the grid", which is a property of
                                // `pk_param_fn` — exactly what the narrow predicate
                                // asks. An `[odes]` RHS that reads `TAD`/`TAFD`/`T`/
                                // `TIME` does *not* make `pk_param_fn` time-dependent:
                                // the clock it reads is the solver's, and the dense
                                // driver sets its own `TAD` anchor at every segment
                                // boundary — `apply_segment_boundary` calling
                                // `tad_anchor`, which carries #1073's finite
                                // first-arrival fallback. (Not `integrate_segment`:
                                // that is the *event-driven* engine's, and the dense
                                // driver never calls it.) For such a model the `t=0`
                                // snapshot is exact and the dense arm below returns a
                                // correct number, so widening to
                                // `pk::model_uses_time_anywhere` here would replace it
                                // with an all-NaN column.
                                //
                                // Nor is `compute_predictions_with_states` a precedent
                                // for widening: its ODE branch returns populated states
                                // for an `[odes]` model (`uses_time` routes to
                                // `ode_predictions_event_driven_with_states`, which
                                // still computes states via `ode_dense_solve_states`),
                                // and empty states only for a twin-served closed-form
                                // subject outside `twin_states_mappable` (#1580, #3179).
                                // Widening here would make a `[derived]`
                                // integral NaN while the adjacent per-obs
                                // `compartments[i]` column stayed finite.
                                vec![]
                            } else if subject.has_cmt_toggles() {
                                // The dense walk this grid would take has no compartment
                                // on/off record, so it would integrate through the off
                                // window (#2732). NaN, like every case here with no valid
                                // answer.
                                vec![]
                            } else if let Some(ode) = served.ode_spec.as_ref().filter(|_| {
                                // A closed-form transit/IG subject its ODE twin serves takes the
                                // twin's dense solve, mapped into the closed form's layout, as
                                // per-obs (#3179) — or none where that mapping does not apply,
                                // also as per-obs (#1580).
                                model.ode_spec.is_some()
                                    || crate::pk::twin_states_mappable(served, subject)
                            }) {
                                // Time-independent params: the disposition is one snapshot
                                // (t=0) across the grid; the ODE solver supplies its own clock.
                                // Every dose-record quantity — absorption kernel, pathway
                                // fraction, route lag, zero-order `dur`, compartment lag, `F`,
                                // `D{n}`/`R{n}`, the SS run-in — is read at its own dose record
                                // (#1575), as IPRED and the per-obs states read it: a
                                // time-varying covariate on one of them is not frozen at
                                // `grid_cov`.
                                let pk_j =
                                    (served.pk_param_fn)(theta, grid_eta_full, grid_cov, 0.0);
                                let mut pk_at_dose = Vec::new();
                                crate::pk::compute_dose_pk_params_into(
                                    served,
                                    subject,
                                    theta,
                                    grid_eta_full,
                                    &mut pk_at_dose,
                                );
                                let states =
                                    crate::ode::predictions::ode_dense_solve_states_reading(
                                        ode,
                                        &pk_j.values,
                                        crate::ode::predictions::DoseReads::PerDose(&pk_at_dose),
                                        subject,
                                        &grid_times,
                                    );
                                if model.ode_spec.is_some() {
                                    states
                                } else {
                                    crate::pk::twin_states_in_closed_form_layout(
                                        model,
                                        &pk_j.values,
                                        ode,
                                        subject,
                                        theta,
                                        grid_eta_full,
                                        grid_cov,
                                        &grid_times,
                                        states,
                                    )
                                }
                            } else if served.ode_spec.is_some() {
                                // A twin-served subject outside `twin_states_mappable`: no
                                // states in the closed form's layout, as per-obs (#1580).
                                vec![]
                            } else if model.is_algebraic() {
                                // A compartment-free model (#811) has no compartments to
                                // report on the grid, and its `pk_model` is a placeholder the
                                // superposition below would read as a real one — returning
                                // all-zero one-compartment amounts as if they were this
                                // model's state. Empty → NaN, the convention every other
                                // out-of-scope case here uses. Mirrors the per-obs branch in
                                // `compute_predictions_with_states`.
                                vec![]
                            } else if !model.analytical_init.is_empty() {
                                // Analytical model + [initial_conditions] baseline (#521):
                                // the superposition state reconstruction does not seed the
                                // baseline amount, so states would disagree with the
                                // init-aware ipred. Return empty so every grid point
                                // evaluates to NaN, consistent with per-obs compartment_states
                                // being empty for baseline models. W_DERIVED_INIT_ANALYTICAL
                                // in fit_inner tells the user why.
                                vec![]
                            } else if subject.has_effective_resets() {
                                // Analytical model + EVID=3/4 reset: superposition is invalid
                                // across reset boundaries (a first-record one is a no-op,
                                // #3094). Return empty so every grid point
                                // evaluates to NaN, consistent with per-obs compartment_states
                                // being empty for such subjects. W_DERIVED_CMT_RESET_ANALYTICAL
                                // in fit_inner tells the user why.
                                vec![]
                            } else if subject.has_tv_covariates() {
                                // Analytical model + TV covariates: superposition would use
                                // a single fixed PK snapshot (grid_cov) while ipred honours
                                // per-observation TV parameters — the states would be
                                // silently wrong and finite rather than NaN.  Return empty
                                // (same as the per-obs path in compute_predictions_with_states)
                                // so every grid point evaluates to NaN, consistent with
                                // W_DERIVED_CMT_TV_ANALYTICAL warning.
                                vec![]
                            } else if crate::pk::dose_needs_event_walk(model.pk_model, subject) {
                                // Analytical model + a dose the superposition state helper
                                // cannot place: a zero-order input into the oral depot
                                // (#400), any bolus outside compartment 1, or any infusion
                                // outside central (#375). `single_dose_states` never reads
                                // `dose.cmt` — it picks the closed form from the *model* —
                                // so it would return silently-wrong finite amounts (measured
                                // 38% low on a `two_cpt_iv` peripheral-bolus AUC against a
                                // 1e-12 ODE twin). Return empty so every grid point evaluates
                                // to NaN, matching the per-obs path in
                                // compute_predictions_with_states and the
                                // W_DERIVED_CMT_ORAL_DEPOT_INFUSION_ANALYTICAL warning, which
                                // promises exactly that. Must stay the *same* predicate as
                                // the per-obs path: when this branch used the narrower
                                // `has_oral_depot_infusion` the two disagreed, and a
                                // `[derived]` grid integral returned a confident wrong number
                                // while the adjacent per-obs column was NaN.
                                vec![]
                            } else {
                                // Time-independent params: one snapshot (t=0) is exact
                                // across the grid (uses_time handled above).
                                let pk_j = (model.pk_param_fn)(theta, grid_eta_full, grid_cov, 0.0);
                                crate::pk::analytical_state_at_times(
                                    model.pk_model,
                                    subject,
                                    &pk_j,
                                    &grid_times,
                                )
                            }
                        } else {
                            vec![]
                        };

                        let pts: Vec<(f64, f64)> = grid_times
                            .iter()
                            .enumerate()
                            .filter_map(|(k, &t)| {
                                let (tafd_k, tad_k) = grid_tafd_tad(t);
                                let grid_prev_t = grid_prev_at(t, session_idx);
                                let rec = &dg.recs[dg.at[k]];
                                let grid_cmts: &[f64] = if *uses_compartments {
                                    grid_cmt_states.get(k).map(|v| v.as_slice()).unwrap_or(&[])
                                } else {
                                    &[]
                                };
                                let ctx = DerivedContext {
                                    theta,
                                    eta: &rec.eta,
                                    indiv_params: &rec.indiv,
                                    covariates: rec.cov,
                                    ipred: dg.ipred[k],
                                    pred: dg.pred[k],
                                    dv: f64::NAN,
                                    time: t,
                                    tafd: tafd_k,
                                    tad: tad_k,
                                    // A grid point has no row: its CMT is the column's
                                    // `cmt = N` (#3457), else NaN (#3445).
                                    cmt: col_cmt.map_or(f64::NAN, |n| n as f64),
                                    prev_derived: &grid_prev_t,
                                    compartments: grid_cmts,
                                    compartment_names: model_cmt_names,
                                };
                                if condition.as_ref().map_or(false, |f| !f(&ctx)) {
                                    return None;
                                }
                                Some((t, integrand(&ctx)))
                            })
                            .collect();
                        trapezoid(&pts)
                    };

                    match window {
                        IntegralWindow::Explicit { from, to } => {
                            // Unified loop: single-session subjects (n_sessions=1)
                            // produce one iteration covering all obs — identical result
                            // to the old `vec![val; n_obs]` scalar path.  Multi-session
                            // subjects integrate each session independently; sessions
                            // with no obs in the window return NaN (never inherited).
                            let mut result = vec![f64::NAN; n_obs];
                            for (s, j_indices) in session_obs.iter().enumerate() {
                                if j_indices.is_empty() {
                                    continue;
                                }
                                let val = if use_obs {
                                    eval_integral_obs_for(j_indices, *from, *to)
                                } else {
                                    match session_grid_window(s, *from, *to) {
                                        Some((fs, ts)) => eval_integral_grid(fs, ts, s),
                                        None => f64::NAN,
                                    }
                                };
                                for &j in j_indices {
                                    result[j] = val;
                                }
                            }
                            result
                        }
                        IntegralWindow::Periodic { period, anchor } => {
                            // Per-observation integral whose window is aligned to the
                            // raw-clock period containing obs j.  Session restriction
                            // prevents Session 1 and Session 2 observations at the same
                            // raw TIME from contaminating each other's AUC.
                            // Rows sharing a window share its evaluation (a grid window walks
                            // the subject once, #3423).
                            let mut memo: HashMap<(usize, u64), f64> = HashMap::new();
                            (0..n_obs)
                                .map(|j| {
                                    let t_raw = raw_time_of(j);
                                    let n_periods = ((t_raw - anchor) / period).floor();
                                    let from_raw = anchor + n_periods * period;
                                    let to_raw = from_raw + period;
                                    let s = obs_session[j];
                                    *memo.entry((s, from_raw.to_bits())).or_insert_with(|| {
                                        if use_obs {
                                            eval_integral_obs_for(&session_obs[s], from_raw, to_raw)
                                        } else {
                                            match session_grid_window(s, from_raw, to_raw) {
                                                Some((fs, ts)) => eval_integral_grid(fs, ts, s),
                                                None => f64::NAN,
                                            }
                                        }
                                    })
                                })
                                .collect()
                        }
                    }
                }
            };

            // Store full per-row vector so subsequent derived columns can
            // look up the correct value at each observation row index j.
            prev_derived_vecs.insert(spec.name.clone(), col_vals.clone());
            cols.push((spec.name.clone(), col_vals));
        }
        // Per-obs TAD (with individual lagtime) goes back with the columns so output.rs
        // can use it for the mandatory TAD column without re-evaluating PK parameters.
        (per_obs_tad, cols)
    };
    // One subject per task (#3458): each reads only its own `SubjectResult` and the
    // shared inputs, and the mixture class guard is entered inside the task, on the
    // thread that evaluates. Results are written back in subject order.
    let per_subject_cols =
        crate::pool::install_on_engine_pool(|| crate::par::map(subjects.len(), per_subject));
    for (sr, (per_obs_tad, cols)) in subjects.iter_mut().zip(per_subject_cols) {
        sr.per_obs_tad = per_obs_tad;
        sr.extra_columns.extend(cols);
    }
}

#[cfg(test)]
#[path = "tests/output_columns_echo_tests.rs"]
mod tests;
