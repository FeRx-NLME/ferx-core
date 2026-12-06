//! Dense readouts of the individual prediction (#3423).
//!
//! A readout reads the prediction at a time that is **not** a data record, without altering
//! the walk: it branches off a copy of the state at the previous event and is propagated with
//! the parameters of the record governing that interval (the next record, the end-of-interval
//! convention of `dosing::governing_record_indices`, except before a reset: `session_governing`).
//! The walk's own state, and so every
//! observation's prediction, is untouched. Adding the readout as a data row instead would make
//! it a record and change the parameter path the fit used (13 % on a `TIME`-dependent `CL`,
//! 0.74 % on a time-varying covariate, measured in the #3423 plan).
//!
//! A readout at a record time has a side. [`ReadSide::After`] reads what an observation there
//! reads (after that time's doses); [`ReadSide::Before`] reads the left limit (the trough
//! before a same-time dose).

use crate::dosing::{FirstRecord, GoverningRecords};
use crate::types::{CompiledModel, Subject};
use std::ops::Range;

/// Which limit a readout at a record time takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ReadSide {
    /// The left limit: before the events at that time.
    Before,
    /// After every event at that time, as an observation there reads.
    After,
}

/// One dense readout: a time and, at a record time, its side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Readout {
    pub(crate) time: f64,
    pub(crate) side: ReadSide,
}

impl Readout {
    pub(crate) fn after(time: f64) -> Self {
        Readout { time, side: ReadSide::After }
    }

    pub(crate) fn before(time: f64) -> Self {
        Readout { time, side: ReadSide::Before }
    }
}

/// Whether `rs` is in the order the walks consume it: by time, then `Before` ahead of `After`.
pub(crate) fn readouts_sorted(rs: &[Readout]) -> bool {
    rs.windows(2).all(|w| (w[0].time, w[0].side) <= (w[1].time, w[1].side))
}

/// Hands a walk the readouts due at each point, in order. The walks call it at three places:
/// before the first event (`take_through(t0, false)`, read off the initial state), on entering
/// each interval `(cur_t, t_event]` (`take_through(cur_t, true)` for the `After` reads at
/// `cur_t`, then `take_through(t_event, false)` for the branch through the interval), and after
/// the last event (`take_through(cur_t, true)`, then [`Self::rest`]).
pub(crate) struct ReadoutCursor<'a> {
    rs: &'a [Readout],
    k: usize,
}

impl<'a> ReadoutCursor<'a> {
    pub(crate) fn new(rs: &'a [Readout]) -> Self {
        debug_assert!(readouts_sorted(rs), "readouts must be sorted by (time, side)");
        ReadoutCursor { rs, k: 0 }
    }

    /// Every remaining readout due by `t`: before `t`, and at `t` on the `Before` side — or on
    /// either side when `after` is true. Returns their index range into the readout slice.
    pub(crate) fn take_through(&mut self, t: f64, after: bool) -> Range<usize> {
        let start = self.k;
        while let Some(r) = self.rs.get(self.k) {
            let due = r.time < t || (r.time == t && (after || r.side == ReadSide::Before));
            if !due {
                break;
            }
            self.k += 1;
        }
        start..self.k
    }

    /// Every readout not yet taken (those past the last event).
    pub(crate) fn rest(&mut self) -> Range<usize> {
        let start = self.k;
        self.k = self.rs.len();
        start..self.k
    }
}

/// The data record governing each readout: the record whose parameters the walk propagates the
/// readout's interval with, and whose covariates and occasion its `[scaling]` and `[derived]`
/// context read. `Before`: the first record at or after the time; `After`: the last record at
/// the time when there is one, else the next; past the last record, the last. In a stretch an
/// `EVID=3/4` reset ends before the next record, the last record before it
/// (`GoverningRecords::pre_reset`, the same rule as `session_governing` in the walks).
/// `None` for a subject with no record.
pub(crate) fn governing_records(subject: &Subject, rs: &[Readout]) -> Option<Vec<FirstRecord>> {
    let recs = GoverningRecords::new(subject, |rec| rec)?;
    Some(
        rs.iter()
            .map(|r| {
                let after = r.side == ReadSide::After;
                let next = if after { recs.at_after(r.time) } else { recs.at(r.time) };
                *recs.pre_reset(r.time, after, &subject.reset_times).unwrap_or(next)
            })
            .collect(),
    )
}

/// `gov` (`dosing::governing_record_indices` over a walk's events), except that an event whose
/// next record-or-reset is a reset takes the last record before it: the stretch a reset ends
/// belongs to the session before it (#3423), not to the next session's first record. Only the
/// readout branches take it: every walk itself keeps `gov` (the walk discards that stretch at
/// the reset, so no observation can see it, and its arithmetic stays the same with or without
/// readouts). Known residual: after a non-record event in that stretch (an infusion end, a
/// lagged arrival), a readout branches off walk state that `gov` advanced under the next
/// session's record.
pub(crate) fn session_governing(
    gov: &[Option<usize>], is_record: impl Fn(usize) -> bool, is_reset: impl Fn(usize) -> bool,
) -> Vec<Option<usize>> {
    let mut ends_at_reset = vec![false; gov.len()];
    let mut flag = false;
    for i in (0..gov.len()).rev() {
        if is_record(i) {
            flag = false;
        } else if is_reset(i) {
            flag = true;
        }
        ends_at_reset[i] = flag;
    }
    let mut last = None;
    (0..gov.len())
        .map(|i| {
            let g = if ends_at_reset[i] { last.or(gov[i]) } else { gov[i] };
            if is_record(i) {
                last = Some(i);
            }
            g
        })
        .collect()
}

/// Why a subject gets no dense readouts (#3423): its engine has none. The `[derived]` column is
/// `NaN` with `W_DERIVED_DENSE_UNSUPPORTED`, which names [`Self::engine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DenseUnsupported {
    /// A compartment-free model (#811), or a subject with no Gaussian observation.
    NoCompartments,
    /// Closed-form transit / inverse-Gaussian absorption that its walk declines, on a model
    /// with no ODE twin. The up-front checks (`check_absorption_closed_form_support`,
    /// `check_absorption_flip_flop_no_twin`) catch this at the typical values only, so
    /// [`individual_predictions_at`] returns it for a subject that is flip-flop at its own
    /// η̂ but not at η = 0; the fit already flags that subject
    /// (`absorption_flip_flop_ebe_warning`: its `IPRED` is the clamped 0). [`dense_support`]
    /// is parameter-free and never returns it, so such a subject's `NaN` grid read is not
    /// counted in `W_DERIVED_DENSE_UNSUPPORTED`.
    ClosedFormAbsorption,
    /// An analytic `y = <expr>` output, `[initial_conditions]` on a closed form, or `[frem]`.
    OutputTransform,
    /// Observations on more than one compartment, and a column that names none with
    /// `cmt = N` (#3443): which one a readout reads is ambiguous.
    SeveralObservedCompartments,
}

impl DenseUnsupported {
    pub(crate) fn engine(self) -> &'static str {
        match self {
            DenseUnsupported::NoCompartments => "compartment-free (algebraic) prediction",
            DenseUnsupported::ClosedFormAbsorption => "closed-form transit/IG absorption",
            DenseUnsupported::OutputTransform => {
                "closed-form output expression, initial amounts or FREM"
            }
            DenseUnsupported::SeveralObservedCompartments => "several observed compartments",
        }
    }
}

/// Whether [`individual_predictions_at`] serves `subject` for a column naming compartment `cmt`
/// (`cmt = N`, #3443), and the 1-based CMT its readouts read: `cmt`, else the subject's one
/// observed compartment. The one predicate it and the `W_DERIVED_DENSE_UNSUPPORTED` warning ask.
pub(crate) fn dense_support(
    model: &CompiledModel, subject: &Subject, cmt: Option<usize>,
) -> Result<usize, DenseUnsupported> {
    let analytic = model.ode_spec.is_none();
    if model.is_algebraic() || (analytic && !super::subject_feeds_analytical_pk(model, subject)) {
        return Err(DenseUnsupported::NoCompartments);
    }
    if (analytic && (model.analytic_readout.is_some() || !model.analytical_init.is_empty()))
        || model.frem_config.is_some()
    {
        return Err(DenseUnsupported::OutputTransform);
    }
    if let Some(n) = cmt {
        return Ok(n);
    }
    let first = subject.obs_cmts.first().copied().unwrap_or(0);
    if subject.obs_cmts.iter().any(|&c| c != first) {
        return Err(DenseUnsupported::SeveralObservedCompartments);
    }
    Ok(first)
}

/// `W_DERIVED_DENSE_UNSUPPORTED` (#3423): the `[derived]` columns reading `IPRED`/`PRED` on a
/// dense model grid, and per column and engine the number of subjects [`dense_support`] refuses
/// for that column's `cmt` (#3443), whose values in it are `NaN`. Columns refused alike share a
/// sentence. `None` when no column asks or every subject is served.
pub(crate) fn dense_unsupported_warning(
    model: &CompiledModel, subjects: &[Subject],
) -> Option<String> {
    use crate::types::{AggFunction, DerivedKind};
    // (refusals per engine, columns refused that way), in column order.
    let mut groups: Vec<(Vec<(DenseUnsupported, usize)>, Vec<String>)> = Vec::new();
    for spec in model.derived_exprs.iter().filter(|s| s.dense_prediction) {
        let (f, cmt) = match &spec.kind {
            DerivedKind::Aggregate { func: AggFunction::Max, cmt, .. } => ("max", *cmt),
            DerivedKind::Aggregate { func: AggFunction::Min, cmt, .. } => ("min", *cmt),
            DerivedKind::Aggregate { func: AggFunction::Tmax, cmt, .. } => ("tmax", *cmt),
            DerivedKind::Integral { cmt, .. } => ("integral", *cmt),
            DerivedKind::PerRow { .. } => ("expression", None),
        };
        let mut refused: Vec<(DenseUnsupported, usize)> = Vec::new();
        for e in subjects.iter().filter_map(|s| dense_support(model, s, cmt).err()) {
            match refused.iter_mut().find(|(r, _)| *r == e) {
                Some((_, n)) => *n += 1,
                None => refused.push((e, 1)),
            }
        }
        if refused.is_empty() {
            continue;
        }
        let column = format!("`{}` ({f})", spec.name);
        match groups.iter_mut().find(|(r, _)| *r == refused) {
            Some((_, cols)) => cols.push(column),
            None => groups.push((refused, vec![column])),
        }
    }
    if groups.is_empty() {
        return None;
    }
    let sentences: Vec<String> = groups
        .iter()
        .map(|(refused, columns)| {
            let engines: Vec<String> = refused
                .iter()
                .map(|(e, n)| {
                    format!("{n} subject{} ({})", if *n == 1 { "" } else { "s" }, e.engine())
                })
                .collect();
            format!(
                "[derived] {} read{} IPRED/PRED on a dense model grid, which the prediction \
                 engine of {} cannot evaluate between records; the value is NaN for those \
                 subjects.",
                columns.join(", "),
                if columns.len() == 1 { "s" } else { "" },
                engines.join(", "),
            )
        })
        .collect();
    let several = groups
        .iter()
        .any(|(r, _)| r.iter().any(|(e, _)| *e == DenseUnsupported::SeveralObservedCompartments));
    let hint = if several {
        " Name the compartment such a column reads with `cmt = N`, e.g. \
         `max(IPRED, step=0.1, cmt=2)`; it also restricts the observation rows to CMT N."
    } else {
        ""
    };
    Some(format!("W_DERIVED_DENSE_UNSUPPORTED: {}{hint}", sentences.join(" ")))
}

/// The individual prediction at each of `readouts` (sorted), on the observation scale the
/// sdtab `IPRED` is on: one entry, dispatching as the post-fit sdtab does (`api::postfit`). A
/// non-empty `kappas` is the IOV path (κ of the occasion of each record, `pk::predict_iov`);
/// otherwise `eta` is the full vector (`pk::compute_predictions_with_tv`). Each readout's
/// `[scaling]` reads its governing record's covariates and occasion and its own `TIME`.
///
/// The walk underneath is the subject's event walk (analytic or ODE) for every subject,
/// static ones included: with one snapshot per record it equals the static fast paths to
/// rounding, and one engine serves every subject.
pub(crate) fn individual_predictions_at<K: AsRef<[f64]>>(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64], kappas: &[K],
    cmt: Option<usize>, readouts: &[Readout],
) -> Result<Vec<f64>, DenseUnsupported> {
    let read_cmt = dense_support(model, subject, cmt)?;
    let mut out = vec![f64::NAN; readouts.len()];
    if readouts.is_empty() {
        return Ok(out);
    }

    // Each record's parameters, as the sdtab's engine evaluates them.
    let mut p = super::EventPkParams::default();
    let layout;
    let combined_for: Box<dyn Fn(u32) -> Vec<f64> + '_> = if kappas.is_empty() {
        super::compute_event_pk_params_into(model, subject, theta, eta, &mut p);
        Box::new(|_| eta.to_vec())
    } else {
        layout = crate::stats::stacked_layout::StackedLayout::new_cached(
            eta.len(),
            model.n_kappa,
            subject,
        );
        let combined_for = super::iov_occasion_eta(&layout, eta, kappas);
        super::fill_iov_record_params(
            model,
            subject,
            theta,
            &combined_for,
            &mut p.dose,
            &mut p.obs,
            &mut p.pk_only,
        );
        if model.ode_spec.is_some() {
            super::fill_iov_reset_params(model, subject, theta, &combined_for, &mut p.reset);
        }
        Box::new(combined_for)
    };

    if let Some(ode) = &model.ode_spec {
        // Under IOV the walk reads with the BSV-only vector, as `predict_iov` does.
        crate::ode::predictions::event_driven_walk(
            ode,
            subject,
            theta,
            &combined_for(u32::MAX),
            &p.dose,
            &p.obs,
            &p.pk_only,
            &p.reset,
            &super::pk_only_run_through(model, subject),
            None,
            read_cmt,
            readouts,
            &mut out,
        );
    } else if super::absorption_walk::is_absorption_closed_form(model.pk_model) {
        // The engine the sdtab `IPRED` takes for this subject at these parameters
        // (`effective_model_for_eval`, and `effective_model_for_eval_iov`'s split under IOV),
        // so a dense readout and the `IPRED` at the same time come from one engine: a
        // subject outside the walk's gradient scope (#1560) reads the twin here too, and a
        // dense `max` cannot sit below the sampled one by the twin's tolerance.
        let route = if kappas.is_empty() {
            super::effective_model_for_eval(model, subject, theta, eta)
        } else if super::absorption_walk::walk_eligible(model, subject) {
            model
        } else {
            model.effective_for(subject)
        };
        if route.ode_spec.is_some() {
            return individual_predictions_at(route, subject, theta, eta, kappas, cmt, readouts);
        }
        let walked = super::absorption_walk::walk_structural(model, subject)
            .then(|| {
                super::absorption_walk::absorption_walk_readouts(
                    model.pk_model,
                    subject,
                    &p.dose,
                    &p.obs,
                    &p.pk_only,
                    readouts,
                )
            })
            .flatten();
        match walked {
            Some(v) => out = v,
            // The walk declines a pair outside its tilting domain (`walk_domain`, e.g. an IG
            // flip-flop pair): the twin serves, as `absorption_walk_or_twin` sends the sdtab.
            None => {
                let Some(twin) = &model.absorption_ode_equivalent else {
                    return Err(DenseUnsupported::ClosedFormAbsorption);
                };
                return individual_predictions_at(
                    twin.built(),
                    subject,
                    theta,
                    eta,
                    kappas,
                    cmt,
                    readouts,
                );
            }
        }
    } else {
        let resolved =
            crate::dosing::resolve_subject_doses_with(subject, model.active_dose_attr_map(), |k| {
                &p.dose[k].values
            });
        out = super::event_driven::event_driven_predictions_with_readouts(
            model.pk_model,
            &resolved,
            &p.dose,
            &p.obs,
            &p.pk_only,
            readouts,
        )
        .1;
    }

    // `[scaling]` per readout, at its governing record's covariates and occasion.
    if !matches!(model.scaling, crate::types::ScalingSpec::None) {
        let recs = governing_records(subject, readouts).unwrap_or_default();
        for ((r, rec), v) in readouts.iter().zip(&recs).zip(out.iter_mut()) {
            let (cov, occ, _) = record_inputs(subject, *rec);
            let scale = super::obs_scale_at(
                model,
                theta,
                &combined_for(occ),
                cov,
                subject.param_time_at(r.time),
                read_cmt,
            );
            *v = super::divide_by_obs_scale(*v, scale);
        }
    }
    super::apply_log_transform(model, &mut out);
    Ok(out)
}

/// A record's `$PK` inputs: covariate snapshot, occasion label (`u32::MAX` unlabelled, κ = 0)
/// and the `TIME` its parameters read.
pub(crate) fn record_inputs(
    subject: &Subject, rec: FirstRecord,
) -> (&std::collections::HashMap<String, f64>, u32, f64) {
    let (cov, occ, t) = match rec {
        FirstRecord::Dose(k) => {
            (subject.dose_cov(k), super::dose_row_occasion(subject, k), subject.dose_param_time(k))
        }
        FirstRecord::PkOnly(m) => (
            subject.pk_only_cov(m),
            super::pk_only_row_occasion(subject, m),
            subject.param_time_pk_only(m),
        ),
        FirstRecord::Obs(j) => {
            (subject.obs_cov(j), super::obs_row_occasion(subject, j), subject.param_time_obs(j))
        }
    };
    (cov, occ.unwrap_or(u32::MAX), t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::model_parser::parse_model_string;

    /// One subject read from `csv` (unique `tag` per test: the file is per process).
    fn subject_from(tag: &str, csv: &str, iov: Option<&str>) -> Subject {
        let path =
            std::env::temp_dir().join(format!("ferx_readouts_{tag}_{}.csv", std::process::id()));
        std::fs::write(&path, csv).unwrap();
        let pop = crate::io::datareader::read_nonmem_csv(&path, None, iov).unwrap();
        std::fs::remove_file(&path).ok();
        pop.subjects.into_iter().next().unwrap()
    }

    /// q12h oral doses at 0, 12, 24 and samples, plus any `extra` rows; `col(t)` fills the
    /// last column.
    fn oral_csv(col_name: &str, col: &dyn Fn(f64) -> f64, extra_obs: &[f64]) -> String {
        let mut rows: Vec<(f64, u8, String)> = [0.0, 12.0, 24.0]
            .iter()
            .map(|&t| (t, 0, format!("1,{t},.,1,100,1,1,{}", col(t))))
            .collect();
        for &t in [1.5, 11.5, 14.0, 23.5, 25.0, 30.0].iter().chain(extra_obs) {
            rows.push((t, 1, format!("1,{t},1,0,.,1,0,{}", col(t))));
        }
        rows.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut s = format!("ID,TIME,DV,EVID,AMT,CMT,MDV,{col_name}\n");
        for (_, _, r) in rows {
            s.push_str(&r);
            s.push('\n');
        }
        s
    }

    /// T2 (#3423): the ODE event walk's readouts branch off a copy (the observations are
    /// bit-identical with them), read an observation's value at its time, and run on the
    /// record governing their interval — a Michaelis–Menten model with a Form C output and a
    /// covariate that changes at the t = 14 sample.
    #[test]
    fn ode_readouts_leave_the_walk_alone_and_read_the_governing_record() {
        let model = parse_model_string(
            "[parameters]
  theta TVCL(2.0, 0.01, 100.0)
  theta TVV(20.0, 0.1, 500.0)
  theta TVKA(1.0, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.1 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL) * (WT / 70)
  V  = TVV
  KA = TVKA
[structural_model]
  ode(states=[depot, central])
[odes]
  d/dt(depot)   = -KA * depot
  d/dt(central) = KA * depot - CL / V * central / (1 + central / (5 * V))
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  ode_reltol = 1e-11
  ode_abstol = 1e-13
",
        )
        .unwrap();
        let wt = |t: f64| if t < 14.0 { 70.0 } else { 100.0 };
        let subj = subject_from("t2", &oral_csv("WT", &wt, &[]), None);
        let (theta, eta) = (model.default_params.theta.clone(), vec![0.0]);
        let ode = model.ode_spec.as_ref().unwrap();
        let mut p = crate::pk::EventPkParams::default();
        crate::pk::compute_event_pk_params_into(&model, &subj, &theta, &eta, &mut p);
        let run_through = crate::pk::pk_only_run_through(&model, &subj);
        let walk = |rs: &[Readout], out: &mut [f64]| {
            crate::ode::predictions::event_driven_walk(
                ode,
                &subj,
                &theta,
                &eta,
                &p.dose,
                &p.obs,
                &p.pk_only,
                &p.reset,
                &run_through,
                None,
                subj.obs_cmts[0],
                rs,
                out,
            )
        };
        let plain = walk(&[], &mut []);
        let rs: Vec<Readout> = (0..=320).map(|k| Readout::after(k as f64 / 10.0)).collect();
        let mut dense = vec![f64::NAN; rs.len()];
        let preds = walk(&rs, &mut dense);
        // (a) A copy: the observations are bit-identical with the readouts.
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&preds), bits(&plain));
        assert!(dense.iter().all(|x| x.is_finite()));
        // (b) At an observation time the `After` readout reads the walk's own state there:
        // the observation's value, bit for bit.
        for (j, &t) in subj.obs_times.iter().enumerate() {
            let k = rs.iter().position(|r| r.time == t).unwrap();
            assert_eq!(dense[k].to_bits(), plain[j].to_bits(), "t = {t}");
        }
        // (c) Inside (11.5, 14] the t = 14 sample governs (WT = 100): the oracle is the same
        // walk with a sample added at 13.5 carrying that covariate. The previous record's
        // (WT = 70) is a different value, so the fixture is live.
        let at = |w: f64| {
            let s = subject_from(
                &format!("t2o{w}"),
                &oral_csv("WT", &|t| if t == 13.5 { w } else { wt(t) }, &[13.5]),
                None,
            );
            let j = s.obs_times.iter().position(|&t| t == 13.5).unwrap();
            crate::pk::compute_predictions_with_tv(&model, &s, &theta, &eta)[j]
        };
        let k = rs.iter().position(|r| r.time == 13.5).unwrap();
        let (oracle, wrong) = (at(100.0), at(70.0));
        let gap = (dense[k] - oracle).abs() / oracle;
        eprintln!(
            "T2 governing-record readout vs oracle: {gap:e}; previous record: {:e}",
            (wrong - oracle).abs() / oracle
        );
        // Measured 5.2e-14 at `ode_reltol = 1e-11` (the oracle's extra stop moves its steps),
        // against 2.6e-2 for the previous record's covariate.
        assert!(gap < 1e-12, "{} vs {oracle}", dense[k]);
        assert!((wrong - oracle).abs() / oracle > 1e-3, "fixture inert: {wrong} vs {oracle}");
    }

    /// T3 (#3423): under IOV a readout takes the κ of its governing record's occasion. At
    /// t = 23.8 the governing record is the t = 24 dose, the first record of occasion 2, so the
    /// readout carries occasion 2's κ although the walk's last record is in occasion 1.
    #[test]
    fn iov_readout_takes_the_governing_records_occasion() {
        let model = parse_model_string(
            "[parameters]
  theta TVCL(2.0, 0.01, 100.0)
  theta TVV(20.0, 0.1, 500.0)
  theta TVKA(1.0, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  kappa KAPPA_CL ~ 0.04
  sigma PROP_ERR ~ 0.1 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL + KAPPA_CL)
  V  = TVV
  KA = TVKA
[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  iov_column = OCC
",
        )
        .unwrap();
        let occ = |t: f64| if t < 24.0 { 1.0 } else { 2.0 };
        let subj = subject_from("t3", &oral_csv("OCC", &occ, &[]), Some("OCC"));
        let theta = model.default_params.theta.clone();
        let kappas = [vec![-0.3], vec![0.4]];
        let rs = [Readout::after(23.8)];
        let got = individual_predictions_at(&model, &subj, &theta, &[0.0], &kappas, None, &rs)
            .unwrap()[0];
        // The oracle: `predict_iov` with a sample added at 23.8 labelled occasion `o`.
        let at = |o: f64| {
            let csv = oral_csv("OCC", &|t| if t == 23.8 { o } else { occ(t) }, &[23.8]);
            let s = subject_from(&format!("t3o{o}"), &csv, Some("OCC"));
            let j = s.obs_times.iter().position(|&t| t == 23.8).unwrap();
            crate::pk::predict_iov(&model, &s, &theta, &[0.0], &kappas)[j]
        };
        let (oracle, wrong) = (at(2.0), at(1.0));
        let gap = (got - oracle).abs() / oracle;
        // Measured 0 (bit-equal), against 2.3e-2 for occasion 1's κ.
        assert!(gap < 1e-15, "{got} vs {oracle}");
        assert!((wrong - oracle).abs() / oracle > 1e-3, "fixture inert: {wrong} vs {oracle}");
    }

    /// A 2-cpt closed-form transit model, with one κ on the parameter `kappa_on` names
    /// (`"CL"` or `"V1"`).
    fn transit_model(kappa_on: Option<&str>) -> CompiledModel {
        let (k, iov) = if kappa_on.is_some() {
            ("  kappa KAPPA ~ 0.04\n", "[fit_options]\n  iov_column = OCC\n")
        } else {
            ("", "")
        };
        let cl = match kappa_on {
            Some("CL") => "TVCL * exp(ETA_CL + KAPPA)",
            _ => "TVCL * exp(ETA_CL)",
        };
        let v1 = if kappa_on == Some("V1") { "TVV1 * exp(KAPPA)" } else { "TVV1" };
        parse_model_string(&format!(
            "[parameters]
  theta TVCL(2.0, 0.01, 100.0)
  theta TVV1(20.0, 0.1, 500.0)
  theta TVQ(4.0, 0.01, 100.0)
  theta TVV2(40.0, 0.1, 500.0)
  theta TVMTT(1.5, 0.01, 50.0)
  omega ETA_CL ~ 0.09
{k}  sigma PROP_ERR ~ 0.1 (sd)
[individual_parameters]
  CL = {cl}
  V1 = {v1}
  Q = TVQ
  V2 = TVV2
  MTT = TVMTT
  NTR = 4
[structural_model]
  pk two_cpt_transit(cl=CL, v1=V1, q=Q, v2=V2, n=NTR, mtt=MTT)
[error_model]
  DV ~ proportional(PROP_ERR)
{iov}"
        ))
        .unwrap()
    }

    /// The closed-form transit walk's readouts (closed-form transit had none before): between
    /// records they equal the static superposition at an added sample (an independent
    /// formula), and at an observation the observation's own prediction.
    #[test]
    fn transit_walk_readouts_match_the_static_closed_form() {
        let model = transit_model(None);
        let subj = subject_from("tr1", &oral_csv("X", &|_| 0.0, &[]), None);
        assert!(super::super::absorption_walk::walk_structural(&model, &subj));
        let theta = model.default_params.theta.clone();
        let eta = [0.1];
        let rs: Vec<Readout> = (0..=340).map(|k| Readout::after(k as f64 / 10.0)).collect();
        let none: [Vec<f64>; 0] = [];
        let dense =
            individual_predictions_at(&model, &subj, &theta, &eta, &none, None, &rs).unwrap();
        let plain = crate::pk::compute_predictions_with_tv(&model, &subj, &theta, &eta);
        let mut worst = 0.0_f64;
        for (j, &t) in subj.obs_times.iter().enumerate() {
            let k = rs.iter().position(|r| r.time == t).unwrap();
            let err = (dense[k] - plain[j]).abs() / plain[j];
            assert!(err.is_finite(), "t = {t}");
            worst = worst.max(err);
        }
        // Between records (and past the last one, t = 32): an added sample on the static
        // superposition, which shares no arithmetic with the walk.
        for t in [0.7, 5.3, 12.6, 18.0, 24.4, 32.0] {
            let s = subject_from(&format!("tr1o{t}"), &oral_csv("X", &|_| 0.0, &[t]), None);
            let j = s.obs_times.iter().position(|&x| x == t).unwrap();
            let oracle = crate::pk::compute_predictions_with_tv(&model, &s, &theta, &eta)[j];
            let k = rs.iter().position(|r| r.time == t).unwrap();
            assert!(oracle > 1e-3, "t = {t}: {oracle}");
            let err = (dense[k] - oracle).abs() / oracle;
            assert!(err.is_finite(), "t = {t}");
            worst = worst.max(err);
        }
        eprintln!("transit walk readouts vs static closed form: worst rel {worst:e}");
        // Measured 2.0e-15.
        assert!(worst < 1e-12, "{worst:e}");
        assert_eq!(dense[0], 0.0, "before the first dose's absorption");
    }

    /// Under IOV a transit readout takes the κ of its governing record's occasion (the
    /// t = 24 dose opens occasion 2), as on the other walks.
    #[test]
    fn transit_iov_readout_takes_the_governing_records_occasion() {
        let model = transit_model(Some("CL"));
        let occ = |t: f64| if t < 24.0 { 1.0 } else { 2.0 };
        let subj = subject_from("tr2", &oral_csv("OCC", &occ, &[]), Some("OCC"));
        let theta = model.default_params.theta.clone();
        let kappas = [vec![-0.3], vec![0.4]];
        let rs = [Readout::after(23.8), Readout::after(31.5)];
        let got =
            individual_predictions_at(&model, &subj, &theta, &[0.0], &kappas, None, &rs).unwrap();
        let at = |t: f64, o: f64| {
            let csv = oral_csv("OCC", &|x| if x == t { o } else { occ(x) }, &[t]);
            let s = subject_from(&format!("tr2o{t}{o}"), &csv, Some("OCC"));
            let j = s.obs_times.iter().position(|&x| x == t).unwrap();
            crate::pk::predict_iov(&model, &s, &theta, &[0.0], &kappas)[j]
        };
        for (r, &g) in rs.iter().zip(&got) {
            let (oracle, wrong) = (at(r.time, 2.0), at(r.time, 1.0));
            let gap = (g - oracle).abs() / oracle;
            eprintln!("transit IOV readout t = {}: {gap:e}", r.time);
            // Measured 0 at both times.
            assert!(gap < 1e-12, "t = {}: {g} vs {oracle}", r.time);
            if r.time < 24.0 {
                // Live only before the last record: past it occasion 2 governs either way.
                assert!((wrong - oracle).abs() / oracle > 1e-3, "inert: {wrong} vs {oracle}");
            }
        }
    }

    /// A subject the walk could read but whose `IPRED` comes from the twin (24 occasions: a
    /// stacked IOV width past the walk's gradient scope, `walk_eligible`) reads its readouts
    /// from the twin too. At the observation times the twin takes no extra stop, so the two
    /// agree to rounding rather than to the twin's tolerance against the walk.
    #[test]
    fn transit_readouts_take_the_ipred_engine_outside_the_walk_scope() {
        let model = transit_model(Some("CL"));
        let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,MDV,OCC\n");
        for i in 0..24 {
            let (t, o) = (12.0 * i as f64, i + 1);
            csv += &format!("1,{t},.,1,100,1,1,{o}\n1,{},1,0,.,1,0,{o}\n", t + 2.0);
            csv += &format!("1,{},1,0,.,1,0,{o}\n", t + 8.0);
        }
        let subj = subject_from("tr5", &csv, Some("OCC"));
        assert!(super::super::absorption_walk::walk_structural(&model, &subj));
        assert!(!super::super::absorption_walk::walk_eligible(&model, &subj));
        let theta = model.default_params.theta.clone();
        let kappas: Vec<Vec<f64>> =
            (0..24).map(|i| vec![0.3 * ((i % 5) as f64 - 2.0) / 2.0]).collect();
        let rs: Vec<Readout> = subj.obs_times.iter().map(|&t| Readout::after(t)).collect();
        let dense =
            individual_predictions_at(&model, &subj, &theta, &[0.1], &kappas, None, &rs).unwrap();
        let ipred = crate::pk::predict_iov(&model, &subj, &theta, &[0.1], &kappas);
        let mut worst = 0.0_f64;
        for ((&t, d), p) in subj.obs_times.iter().zip(&dense).zip(&ipred) {
            let err = (d - p).abs() / p;
            assert!(err.is_finite(), "t = {t}: {d} vs {p}");
            worst = worst.max(err);
        }
        eprintln!("transit readouts vs twin IPRED outside the walk scope: worst rel {worst:e}");
        // Measured 0 (bit-equal). Reading this subject by the walk instead gives the walk's
        // exact value, off the twin's IPRED by its tolerance.
        assert!(worst < 1e-12, "{worst:e}");
    }

    /// An `After` readout at a record time reads that record's `V`, as the observation there
    /// does, not the `V` of the next record governing the interval after it. κ on `V1`, and
    /// the 23.5 h observation (occasion 1) is followed by the 24 h dose (occasion 2).
    #[test]
    fn transit_after_readout_at_a_record_reads_that_records_volume() {
        let model = transit_model(Some("V1"));
        let occ = |t: f64| if t < 24.0 { 1.0 } else { 2.0 };
        let subj = subject_from("tr4", &oral_csv("OCC", &occ, &[]), Some("OCC"));
        assert!(super::super::absorption_walk::walk_eligible(&model, &subj));
        let theta = model.default_params.theta.clone();
        let kappas = [vec![-0.3], vec![0.4]];
        let rs: Vec<Readout> = subj.obs_times.iter().map(|&t| Readout::after(t)).collect();
        let got =
            individual_predictions_at(&model, &subj, &theta, &[0.0], &kappas, None, &rs).unwrap();
        let ipred = crate::pk::predict_iov(&model, &subj, &theta, &[0.0], &kappas);
        let mut worst = 0.0_f64;
        for ((&t, g), p) in subj.obs_times.iter().zip(&got).zip(&ipred) {
            let err = (g - p).abs() / p;
            assert!(err.is_finite(), "t = {t}: {g} vs {p}");
            worst = worst.max(err);
        }
        eprintln!("transit After readouts vs IPRED, κ on V1: worst rel {worst:e}");
        // Measured 0 (bit-equal). Reading the next record's V instead is off by e^0.7 at
        // 23.5 h.
        assert!(worst < 1e-12, "{worst:e}");
    }

    /// A transit subject the walk does not cover (an SS dose) reads its ODE twin, as its
    /// sdtab does (#719): the readout at an observation equals that observation.
    #[test]
    fn transit_ss_subject_reads_the_twin() {
        let model = transit_model(None);
        let csv = "ID,TIME,DV,EVID,AMT,CMT,MDV,SS,II\n\
                   1,0,.,1,100,1,1,1,12\n1,1.5,1,0,.,1,0,0,0\n1,6,1,0,.,1,0,0,0\n\
                   1,11.5,1,0,.,1,0,0,0\n";
        let subj = subject_from("tr3", csv, None);
        assert!(!super::super::absorption_walk::walk_structural(&model, &subj));
        let theta = model.default_params.theta.clone();
        let rs: Vec<Readout> = (0..=115).map(|k| Readout::after(k as f64 / 10.0)).collect();
        let none: [Vec<f64>; 0] = [];
        let dense =
            individual_predictions_at(&model, &subj, &theta, &[0.0], &none, None, &rs).unwrap();
        let plain = crate::pk::compute_predictions_with_tv(&model, &subj, &theta, &[0.0]);
        let mut worst = 0.0_f64;
        for (j, &t) in subj.obs_times.iter().enumerate() {
            let k = rs.iter().position(|r| (r.time - t).abs() < 1e-12).unwrap();
            let err = (dense[k] - plain[j]).abs() / plain[j];
            assert!(err.is_finite(), "t = {t}");
            worst = worst.max(err);
        }
        eprintln!("transit SS twin readouts vs sdtab: worst rel {worst:e}");
        // Measured 7.7e-6: the twin at its default tolerances, the readouts' extra stops moving
        // its steps. The walk, which ignores SS, would read 0 before the first dose (below).
        assert!(worst < 3e-5, "{worst:e}");
        // At steady state the level before the first dose is the trough, not 0.
        assert!(dense[0] > 0.1, "{}", dense[0]);
    }

    #[test]
    fn cursor_splits_at_record_times_by_side() {
        let rs = [
            Readout::after(0.5),
            Readout::before(1.0),
            Readout::after(1.0),
            Readout::after(1.5),
            Readout::before(2.0),
            Readout::after(3.0),
        ];
        let mut c = ReadoutCursor::new(&rs);
        assert_eq!(c.take_through(0.0, false), 0..0);
        // Entering (0, 1]: nothing After at 0, then 0.5 and the left limit at 1.
        assert_eq!(c.take_through(0.0, true), 0..0);
        assert_eq!(c.take_through(1.0, false), 0..2);
        // Entering (1, 2]: the After read at 1, then 1.5 and Before at 2.
        assert_eq!(c.take_through(1.0, true), 2..3);
        assert_eq!(c.take_through(2.0, false), 3..5);
        assert_eq!(c.take_through(2.0, true), 5..5);
        assert_eq!(c.rest(), 5..6);
    }

    /// Doses into CMT 1 at 0, 12, 24; samples alternating between CMT 1 (parent) and CMT 2
    /// (metabolite), so each compartment has its own sample times.
    fn two_cmt_csv() -> String {
        let mut s = String::from("ID,TIME,DV,EVID,AMT,CMT,MDV\n");
        let obs = [(1.5, 1), (3.0, 2), (11.5, 2), (14.0, 1), (17.0, 2), (23.5, 1), (25.0, 2)];
        let mut rows: Vec<(f64, u8, String)> =
            [0.0, 12.0, 24.0].iter().map(|&t| (t, 0, format!("1,{t},.,1,100,1,1"))).collect();
        rows.extend(obs.iter().map(|&(t, c)| (t, 1, format!("1,{t},1,0,.,{c},0"))));
        rows.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (_, _, r) in rows {
            s.push_str(&r);
            s.push('\n');
        }
        s
    }

    /// 3a (#3443): on a parent + metabolite ODE (`y[CMT=1]`, `y[CMT=2]`), a column naming
    /// `cmt = N` reads compartment N's readout: at each CMT-N sample, the sample's own sdtab
    /// `IPRED`, bit for bit. Naming none refuses the subject.
    #[test]
    fn ode_readouts_read_the_named_compartment() {
        let model = parse_model_string(
            "[parameters]
  theta TVCL(2.0, 0.01, 100.0)
  theta TVV(20.0, 0.1, 500.0)
  theta TVCLM(1.0, 0.01, 100.0)
  theta TVVM(10.0, 0.1, 500.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.1 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  CLM = TVCLM
  VM = TVVM
[structural_model]
  ode(states=[parent, metab])
[odes]
  d/dt(parent) = -CL / V * parent
  d/dt(metab)  = CL / V * parent - CLM / VM * metab
[scaling]
  y[CMT=1] = parent / V
  y[CMT=2] = metab / VM
[error_model]
  DV ~ proportional(PROP_ERR)
",
        )
        .unwrap();
        let subj = subject_from("cmt3a", &two_cmt_csv(), None);
        let (theta, eta) = (model.default_params.theta.clone(), [0.1]);
        let none: [Vec<f64>; 0] = [];
        let rs: Vec<Readout> = subj.obs_times.iter().map(|&t| Readout::after(t)).collect();
        let plain = crate::pk::compute_predictions_with_tv(&model, &subj, &theta, &eta);
        let read = |c| individual_predictions_at(&model, &subj, &theta, &eta, &none, c, &rs);
        let (on1, on2) = (read(Some(1)).unwrap(), read(Some(2)).unwrap());
        for (j, &c) in subj.obs_cmts.iter().enumerate() {
            let (own, other) = if c == 1 { (on1[j], on2[j]) } else { (on2[j], on1[j]) };
            assert_eq!(own.to_bits(), plain[j].to_bits(), "t = {}, CMT {c}", subj.obs_times[j]);
            // The other compartment's readout is a different number: the fixture is live.
            assert!((other - own).abs() > 1e-3 * own.abs(), "t = {}: {other} vs {own}", rs[j].time);
        }
        assert_eq!(read(None), Err(DenseUnsupported::SeveralObservedCompartments));
    }

    /// 3c (#3443): closed-form transit reads the same walk on every compartment (only a
    /// per-compartment output or `[scaling]` tells them apart, and the closed form has none), so
    /// a subject observed on two compartments is served once the column names one; naming none
    /// refuses it.
    #[test]
    fn transit_readouts_on_two_observed_compartments_need_cmt() {
        let model = transit_model(None);
        let subj = subject_from("cmt3c", &two_cmt_csv(), None);
        assert!(super::super::absorption_walk::walk_structural(&model, &subj));
        let theta = model.default_params.theta.clone();
        let none: [Vec<f64>; 0] = [];
        let rs: Vec<Readout> = subj.obs_times.iter().map(|&t| Readout::after(t)).collect();
        let plain = crate::pk::compute_predictions_with_tv(&model, &subj, &theta, &[0.1]);
        let read = |c| individual_predictions_at(&model, &subj, &theta, &[0.1], &none, c, &rs);
        let mut worst = 0.0_f64;
        for c in [1, 2] {
            let got = read(Some(c)).unwrap();
            for (j, (g, p)) in got.iter().zip(&plain).enumerate() {
                assert!(p.is_finite() && *p > 1e-3, "t = {}", rs[j].time);
                let gap = ((g - p) / p).abs();
                assert!(gap.is_finite(), "cmt {c}, t = {}: {g} vs {p}", rs[j].time);
                worst = worst.max(gap);
            }
        }
        eprintln!("3c worst relative gap {worst:e}");
        // Measured 3.2e-16 (macOS arm64; rounding, not bit-equal): bound at ~30×.
        assert!(worst < 1e-14, "{worst:e}");
        assert_eq!(read(None), Err(DenseUnsupported::SeveralObservedCompartments));
    }

    /// The warning's input space (#3443): one row per (subject's observed compartments, the
    /// column's `cmt`). Only a subject on several compartments with a column naming none, and
    /// an engine with no readouts, warn; the `cmt = N` hint only in the first case.
    #[test]
    fn dense_unsupported_warning_input_space() {
        let ode = |derived: &str| {
            parse_model_string(&format!(
                "[parameters]
  theta TVCL(2.0, 0.01, 100.0)
  theta TVV(20.0, 0.1, 500.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.1 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
[structural_model]
  ode(states=[parent, metab])
[odes]
  d/dt(parent) = -CL / V * parent
  d/dt(metab)  = CL / V * parent - metab
[scaling]
  y[CMT=1] = parent / V
  y[CMT=2] = metab / V
[error_model]
  DV ~ proportional(PROP_ERR)
[derived]
{derived}
"
            ))
            .unwrap()
        };
        let one = subject_from("w1", &oral_csv("X", &|_| 0.0, &[]), None);
        let several = subject_from("w2", &two_cmt_csv(), None);
        assert_eq!(one.obs_cmts.iter().max(), Some(&1));
        assert!(several.obs_cmts.contains(&1) && several.obs_cmts.contains(&2));
        for (derived, subjects, warns) in [
            ("  A = max(IPRED, step=0.1)", vec![one.clone()], false),
            ("  A = max(IPRED, step=0.1, cmt=1)", vec![one.clone()], false),
            ("  A = max(IPRED, step=0.1, cmt=2)", vec![one.clone()], false),
            ("  A = max(IPRED, step=0.1, cmt=2)", vec![several.clone()], false),
            ("  A = max(IPRED, step=0.1)", vec![several.clone(), one.clone()], true),
        ] {
            let w = dense_unsupported_warning(&ode(derived), &subjects);
            assert_eq!(w.is_some(), warns, "{derived} on {} subject(s): {w:?}", subjects.len());
        }
        // Several compartments, one column naming none and one naming CMT 2: only the first is
        // refused, for the one subject on several compartments.
        let w = dense_unsupported_warning(
            &ode("  A = max(IPRED, step=0.1)\n  B = integral(IPRED, from=0, to=24, cmt=2)"),
            &[several.clone(), one.clone()],
        )
        .unwrap();
        for needle in [
            "W_DERIVED_DENSE_UNSUPPORTED: [derived] `A` (max) reads IPRED/PRED",
            "1 subject (several observed compartments)",
            "the value is NaN for those subjects.",
            "Name the compartment such a column reads with `cmt = N`",
            "restricts the observation rows to CMT N.",
        ] {
            assert!(w.contains(needle), "missing {needle:?}: {w}");
        }
        for absent in ["`B`", "initial amounts", "FREM", "compartment-free"] {
            assert!(!w.contains(absent), "must not say {absent:?}: {w}");
        }
        // r1 #2: two columns refused alike share one sentence.
        let w = dense_unsupported_warning(
            &ode("  A = max(IPRED, step=0.1)\n  B = min(IPRED, step=0.1)"),
            &[several.clone(), one.clone()],
        )
        .unwrap();
        assert!(w.contains("[derived] `A` (max), `B` (min) read IPRED/PRED"), "{w}");
        assert_eq!(w.matches("[derived]").count(), 1, "{w}");
        // A compartment-free model: its own engine, and no `cmt` hint.
        let algebraic = parse_model_string(
            "[parameters]
  theta E0(1.0, 0.01, 100.0)
  omega ETA_E0 ~ 0.09
  sigma ADD ~ 0.1 (sd)
[individual_parameters]
  E = E0 * exp(ETA_E0)
[structural_model]
  y = E * TIME
[error_model]
  DV ~ additive(ADD)
[derived]
  A = max(IPRED, step=0.1)
",
        )
        .unwrap();
        let w = dense_unsupported_warning(&algebraic, &[several]).unwrap();
        assert!(w.contains("1 subject (compartment-free (algebraic) prediction)"), "{w}");
        assert!(!w.contains("cmt"), "{w}");
    }

    /// #3443: under per-compartment `[scaling]` a `cmt = N` readout takes CMT N's divisor, so
    /// at each CMT-N sample it is that sample's sdtab `IPRED` (the closed form has one
    /// concentration; only the divisor tells the compartments apart).
    #[test]
    fn readouts_take_the_named_compartments_scale() {
        let model = parse_model_string(
            "[parameters]
  theta TVCL(2.0, 0.01, 100.0)
  theta TVV(20.0, 0.1, 500.0)
  theta TVKA(1.0, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.1 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  KA = TVKA
[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)
[scaling]
  obs_scale[CMT=1] = 1
  obs_scale[CMT=2] = 4
[error_model]
  DV ~ proportional(PROP_ERR)
",
        )
        .unwrap();
        assert!(matches!(model.scaling, crate::types::ScalingSpec::PerCmt(_)));
        let subj = subject_from("cmtsc", &two_cmt_csv(), None);
        let (theta, eta) = (model.default_params.theta.clone(), [0.1]);
        let none: [Vec<f64>; 0] = [];
        let rs: Vec<Readout> = subj.obs_times.iter().map(|&t| Readout::after(t)).collect();
        let plain = crate::pk::compute_predictions_with_tv(&model, &subj, &theta, &eta);
        let read = |c| individual_predictions_at(&model, &subj, &theta, &eta, &none, Some(c), &rs);
        let (on1, on2) = (read(1).unwrap(), read(2).unwrap());
        for (j, &c) in subj.obs_cmts.iter().enumerate() {
            let own = if c == 1 { on1[j] } else { on2[j] };
            assert!(plain[j].is_finite() && plain[j] > 1e-3, "t = {}", rs[j].time);
            let gap = ((own - plain[j]) / plain[j]).abs();
            // Measured ≤ 1.8e-16 (one rounding of the division).
            assert!(gap < 1e-14, "t = {}, CMT {c}: {own} vs {}", rs[j].time, plain[j]);
            assert!(((on1[j] / on2[j]) - 4.0).abs() < 1e-12, "t = {}", rs[j].time);
        }
    }
}
