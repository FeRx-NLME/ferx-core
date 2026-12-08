//! C1, the decision audit (#947, epic #391 S6): a declarative controller's decisions,
//! replayed from its own rules on the signal values the decision log recorded.
//!
//! The controller's state (running dose, level, interval rung, the `confirm` streak, the
//! stop) depends only on the subject's dose plan and the sequence of signals it read, so
//! the decisions it made are a function of the log. This module runs that function a
//! second time and bit-compares each decision's outcome, its doses and the interval it
//! leaves in force with what the driver logged.
//!
//! The replay is a **second orchestration** of the rule state machine (first match, the
//! `confirm` streak, level and rung saturation, the stop, points not yet due). It calls
//! only the leaves the controller calls (`AdaptiveRule::matches`, `percent_step`,
//! [`DoseGrid`]) and the driver's due test (`adaptive_point_is_due`), never the
//! controller's own decision code: a
//! verifier that reused the orchestration it checks would agree with it on any defect
//! (#1599). Same leaves, same float operations, same inputs, so any difference is a
//! defect in the state machine or in the plumbing between it and the log, never
//! round-off.
//!
//! It runs in-process, because the dose plan and the rule behind a hold or stop are in
//! no output. A closure controller has no rules, so it is not audited.

#[allow(unused_imports)]
use ferx_model::internal::*;

use crate::ode::predictions::adaptive_point_is_due;
use crate::sim::adaptive::{
    percent_step, AdaptiveAction, AdaptiveDosingSpec, AdaptiveRoute, DecisionLogEntry,
    DecisionOutcome, DoseGrid, DoseLedgerEntry, DoseStep, IntervalStep, SubjectDosePlan,
};
use crate::sim::adaptive_control::ADAPTIVE_SIGNAL;
use std::fmt::Display;
use std::sync::Arc;

/// What the audit needs of one `(subject, replicate)`: the block's rules and the dose
/// plan the controller was built from (shared across a subject's replicates).
pub(crate) struct DecisionAudit<'s> {
    pub spec: &'s AdaptiveDosingSpec,
    pub plan: Arc<SubjectDosePlan>,
}

/// Test builds only: the subject of every run the audit was called on. A correct run
/// passes the audit silently, so this is how a test sees that the audit is wired into
/// the spec path, and only under `verify`. Kept here, not in `api/adaptive.rs`, whose
/// source a test scans as production code only (`non_fit_diagnostics_tests`).
#[cfg(test)]
pub(crate) static AUDITED_SUBJECTS: std::sync::Mutex<Vec<String>> =
    std::sync::Mutex::new(Vec::new());

/// Record that `subject`'s run is being audited; a no-op outside test builds.
pub(crate) fn note_audited(subject: &str) {
    #[cfg(test)]
    AUDITED_SUBJECTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(subject.to_string());
    #[cfg(not(test))]
    let _ = subject;
}

/// One dose the replay issues: `(amt, cmt, rate)`, `rate = 0` for a bolus.
type Dose = (f64, usize, f64);

impl DecisionAudit<'_> {
    /// Replay the rules on the logged signals of `decisions` (one run's log, in schedule
    /// order) and compare with the log and `ledger`. `schedule` is the grid the driver ran:
    /// the block's `at` on the subject's engine clock, which a reset tied with the record
    /// before it moves along with every later row (#3470). `Err` names the first decision
    /// that differs and how.
    pub(crate) fn check(
        &self, schedule: &[f64], decisions: &[DecisionLogEntry], ledger: &[DoseLedgerEntry],
    ) -> Result<(), String> {
        let (spec, plan) = (self.spec, &self.plan);
        let grid = spec.dose_grid(plan.dose_bounds);
        let mut dose = grid.map_or(plan.start_dose, |g| g.place(plan.start_dose));
        let mut level = index_in(plan.levels.as_deref(), Some(plan.start_dose));
        let mut rung = index_in(spec.intervals.as_deref(), spec.start_interval);
        let mut interval = spec.start_interval;
        let mut next_due: Option<f64> = None;
        // The rule matched at the last consulted decision and how many times in a row.
        let mut armed: Option<(usize, u32)> = None;
        let mut stopped_at: Option<usize> = None;
        let mut rows = ledger.iter().peekable();

        // Every message is built only on a mismatch: the audit runs on every decision of
        // every verified run, so the passing path allocates nothing.
        for (k, d) in decisions.iter().enumerate() {
            let at = || format!("decision {k} at t={}", d.time);
            if d.decision_idx != k {
                return Err(format!("{} is logged as decision {}", at(), d.decision_idx));
            }
            if let Some(s) = stopped_at {
                return Err(format!("{} is logged after the stop at decision {s}", at()));
            }
            // The driver logs decision k at `schedule[k]`, to the bit: the due test below
            // reads `d.time`, so a decision logged at the wrong time must fail here.
            match schedule.get(k) {
                None => {
                    return Err(format!(
                        "{} is logged beyond the schedule's {} decisions",
                        at(),
                        schedule.len()
                    ))
                }
                Some(t) if t.to_bits() != d.time.to_bits() => {
                    return Err(format!(
                        "{} is logged off the schedule, which places it at t={t}",
                        at()
                    ))
                }
                Some(_) => {}
            }
            let signal = d
                .observed_signals
                .iter()
                .find(|s| s.name == ADAPTIVE_SIGNAL)
                .ok_or_else(|| format!("{} logs no `{ADAPTIVE_SIGNAL}` reading", at()))?
                .value;

            let due = adaptive_point_is_due(next_due, d.time);
            let mut doses: Option<Dose> = None;
            let mut stop = false;
            if due {
                let matched = spec.rules.iter().position(|r| r.matches(signal));
                armed = match (matched, armed) {
                    (Some(i), Some((j, n))) if i == j => Some((i, n + 1)),
                    (Some(i), _) => Some((i, 1)),
                    (None, _) => None,
                };
                match armed {
                    Some((i, n)) if n >= spec.confirm => {
                        armed = None;
                        let rule = &spec.rules[i];
                        match &rule.action {
                            AdaptiveAction::Hold => {}
                            AdaptiveAction::Stop => stop = true,
                            AdaptiveAction::Increase(s) => {
                                dose = stepped(plan, grid, dose, &mut level, s, true);
                                doses = issued(&spec.route, dose);
                            }
                            AdaptiveAction::Decrease(s) => {
                                dose = stepped(plan, grid, dose, &mut level, s, false);
                                doses = issued(&spec.route, dose);
                            }
                            AdaptiveAction::Maintain => doses = issued(&spec.route, dose),
                            // Non-exhaustive across the ferx-model boundary (#3041), like the
                            // controller's own match: a new variant must be replayed here too.
                            _ => unreachable!("an `AdaptiveAction` this audit does not replay"),
                        }
                        if let (Some(step), Some(ladder)) = (rule.interval, &spec.intervals) {
                            let to = match step {
                                IntervalStep::Lengthen => (rung + 1).min(ladder.len() - 1),
                                IntervalStep::Shorten => rung.saturating_sub(1),
                                _ => unreachable!("an `IntervalStep` this audit does not replay"),
                            };
                            if to != rung {
                                rung = to;
                                interval = Some(ladder[to]);
                            }
                        }
                    }
                    // No rule acts: the running dose is re-issued.
                    _ => doses = issued(&spec.route, dose),
                }
            }

            let n = usize::from(doses.is_some());
            let expected = if !due {
                DecisionOutcome::NotDue
            } else if stop {
                DecisionOutcome::Stop { dosed: n }
            } else if n == 0 {
                DecisionOutcome::Hold
            } else {
                DecisionOutcome::Dosed { n }
            };
            let (got, want) = (d.outcome.label(), expected.label());
            if got != want {
                return Err(mismatch(at(), "outcome", got, want));
            }
            if d.outcome.n_dosed() != n {
                return Err(mismatch(at(), "doses", d.outcome.n_dosed(), n));
            }
            let mut first: Option<&DoseLedgerEntry> = None;
            let mut n_rows = 0usize;
            while let Some(r) = rows.next_if(|r| r.decision_idx == k) {
                first = first.or(Some(r));
                n_rows += 1;
            }
            if n_rows != n {
                return Err(mismatch(at(), "ledger rows", n_rows, n));
            }
            if let (Some(r), Some((amt, cmt, rate))) = (first, doses) {
                // A controller dose is applied at its decision's time.
                if r.time.to_bits() != d.time.to_bits() {
                    return Err(mismatch(at(), "dose time", r.time, d.time));
                }
                if r.amt.to_bits() != amt.to_bits() {
                    return Err(mismatch(at(), "dose amt", r.amt, amt));
                }
                if r.cmt != cmt {
                    return Err(mismatch(at(), "dose cmt", r.cmt, cmt));
                }
                if r.rate.to_bits() != rate.to_bits() {
                    return Err(mismatch(at(), "dose rate", r.rate, rate));
                }
            }
            if d.interval.map(f64::to_bits) != interval.map(f64::to_bits) {
                return Err(mismatch(at(), "interval", shown(d.interval), shown(interval)));
            }

            if stop {
                stopped_at = Some(k);
            } else if due {
                next_due = interval.map(|i| d.time + i);
            }
        }
        if stopped_at.is_none() && decisions.len() != schedule.len() {
            return Err(format!(
                "the log ends after {} of {} decisions without a stop",
                decisions.len(),
                schedule.len()
            ));
        }
        if let Some(r) = rows.next() {
            return Err(format!(
                "ledger row {} names decision {}, which no logged decision issued",
                r.dose_idx, r.decision_idx
            ));
        }
        Ok(())
    }
}

/// The position of `x` in `ladder`, `0` without either (the controller's starting rung).
#[allow(clippy::float_cmp)] // start values are rungs, checked before any subject runs
fn index_in(ladder: Option<&[f64]>, x: Option<f64>) -> usize {
    match (ladder, x) {
        (Some(l), Some(x)) => l.iter().position(|&v| v == x).unwrap_or(0),
        _ => 0,
    }
}

/// The running dose after one step: `p%` (onto the grid with `round_to`, else clamped to
/// the bounds), or one level, saturating at both ends of the ladder.
fn stepped(
    plan: &SubjectDosePlan, grid: Option<DoseGrid>, dose: f64, level: &mut usize, step: &DoseStep,
    up: bool,
) -> f64 {
    let (lo, hi) = plan.dose_bounds;
    match (step, &plan.levels) {
        (DoseStep::Percent(p), _) => match grid {
            Some(g) => g.step_percent(dose, *p, up),
            None => percent_step(dose, *p, up).clamp(lo, hi),
        },
        (DoseStep::Level, Some(levels)) => {
            *level = if up { (*level + 1).min(levels.len() - 1) } else { level.saturating_sub(1) };
            levels[*level].clamp(lo, hi)
        }
        (DoseStep::Level, None) => dose,
    }
}

/// The dose `dose` issues on `route`: none at exactly 0 (a hold), else one.
fn issued(route: &AdaptiveRoute, dose: f64) -> Option<Dose> {
    if dose == 0.0 {
        return None;
    }
    Some(match *route {
        AdaptiveRoute::Bolus { cmt } => (dose, cmt, 0.0),
        AdaptiveRoute::Infuse { cmt, over } => (dose, cmt, dose / over),
    })
}

fn shown(interval: Option<f64>) -> String {
    interval.map_or_else(|| "none".to_string(), |i| i.to_string())
}

fn mismatch(at: String, field: &str, logged: impl Display, replay: impl Display) -> String {
    format!(
        "{at}: {field}: the controller logged {logged}, a replay of its rules on the logged \
         signal gives {replay}"
    )
}

#[cfg(test)]
#[path = "adaptive_audit_tests.rs"]
mod tests;
