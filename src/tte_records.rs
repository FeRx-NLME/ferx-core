//! The checks the TTE entry points make on the observed records of one endpoint
//! (#2935): a subject id given twice, a time that is not finite and non-negative, left
//! truncation, interval censoring, more than one record per subject on a single-event
//! endpoint, and no record at all. `vpc_tte`, `vpc_rtte`, `vpc_kmmc`, `vpc_cif` and
//! `compute_tte_npde` share them, so the same input is refused the same way by each;
//! [`Entry`] names the caller in the message and picks the code (`E_VPC_TTE_INPUT` for
//! the VPCs, `E_NPDE_TTE_INPUT` for npde). Crate-level so `stats` need not reach into
//! `api` for them.

use crate::diagnostics::EngineError;
#[allow(unused_imports)]
use ferx_model::internal::*;

use crate::types::{EventType, ObsRecord, Population};
use std::collections::HashSet;

/// The entry point a shared check refuses for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Entry {
    Tte,
    Rtte,
    Kmmc,
    Cif,
    Npde,
}

impl std::fmt::Display for Entry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Entry::Tte => "vpc_tte",
            Entry::Rtte => "vpc_rtte",
            Entry::Kmmc => "vpc_kmmc",
            Entry::Cif => "vpc_cif",
            Entry::Npde => "compute_tte_npde",
        })
    }
}

impl Entry {
    /// The refusal of `message` under this entry point's code.
    pub(crate) fn refuse(self, message: String) -> EngineError {
        match self {
            Entry::Npde => crate::entry_refusals::npde_tte_input(message),
            Entry::Tte | Entry::Rtte | Entry::Kmmc | Entry::Cif => {
                crate::entry_refusals::vpc_tte_input(message)
            }
        }
    }
}

/// The refusal for a model with no TTE endpoint.
pub(crate) fn no_tte_endpoint(who: Entry) -> EngineError {
    who.refuse(format!("{who}: the model declares no TTE endpoint ([event_model])."))
}

/// The refusal for a subject id that is in the population twice.
pub(crate) fn duplicate_id(who: Entry, id: &str) -> EngineError {
    let what = if who == Entry::Npde { "draws" } else { "rows" };
    who.refuse(format!(
        "{who}: subject id {id} appears more than once in the population. Simulated {what} \
         are matched to subjects by id."
    ))
}

/// The refusal for a population with no record on the checked endpoint.
pub(crate) fn no_record(who: Entry, cmt: usize) -> EngineError {
    who.refuse(format!("{who}: no subject has a record on cmt {cmt}."))
}

/// One record on the checked endpoint as `(time, is an event)`, after the checks every
/// entry point makes: a finite, non-negative time, no left truncation, and no interval
/// censoring.
pub(crate) fn checked_record(
    who: Entry, id: &str, cmt: usize, time: f64, entry_time: f64, event_type: &EventType,
) -> Result<(f64, bool), EngineError> {
    if !(time.is_finite() && time >= 0.0) {
        return Err(who.refuse(format!(
            "{who}: subject {id} has time {time} on cmt {cmt}, which is not a finite, \
             non-negative number."
        )));
    }
    if entry_time > 0.0 {
        let left = if who == Entry::Npde { ": left" } else { ". Left" };
        return Err(who.refuse(format!(
            "{who}: subject {id} has entry time {entry_time} on cmt {cmt}{left} truncation \
             (delayed entry) is not supported yet."
        )));
    }
    match event_type {
        EventType::Exact => Ok((time, true)),
        EventType::RightCensored => Ok((time, false)),
        EventType::IntervalCensored { .. } => {
            let needs = match who {
                Entry::Tte => ". A Kaplan–Meier curve needs exact or right-censored times.",
                Entry::Kmmc => {
                    ". A Kaplan–Meier mean covariate needs exact or right-censored times."
                }
                Entry::Rtte => ". The repeated-events curves need exact or right-censored times.",
                Entry::Cif => ". A cumulative incidence curve needs exact or right-censored times.",
                Entry::Npde => "; npde needs an exact or a right-censored time.",
            };
            Err(who.refuse(format!(
                "{who}: subject {id} has an interval-censored record on cmt {cmt}{needs}"
            )))
        }
    }
}

/// Each subject's one record on the single-event endpoint `cmt` as `(time, is an
/// event)`, on the `TIME` of the data as `simulate()` returns it (#3803), in population order;
/// `None` for a subject with none. Refuses a duplicated subject id, a record
/// [`checked_record`] refuses, more than one record on `cmt` for a subject, and a population
/// with no record on `cmt` at all.
pub(crate) fn single_event_records(
    who: Entry, population: &Population, cmt: usize,
) -> Result<Vec<Option<(f64, bool)>>, EngineError> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut out = Vec::with_capacity(population.subjects.len());
    for s in &population.subjects {
        if !seen.insert(s.id.as_str()) {
            return Err(duplicate_id(who, &s.id));
        }
        let mut on_cmt = Vec::new();
        for r in &s.obs_records {
            let ObsRecord::Event { time, event_type, entry_time, cmt: rc } = s.written_event(r)
            else {
                continue;
            };
            if rc == cmt {
                on_cmt.push(checked_record(who, &s.id, cmt, time, entry_time, &event_type)?);
            }
        }
        match on_cmt.as_slice() {
            [] => out.push(None),
            [one] => out.push(Some(*one)),
            more => {
                let curve = if who == Entry::Npde { "endpoint" } else { "Kaplan–Meier curve" };
                return Err(who.refuse(format!(
                    "{who}: subject {} has {} records on cmt {cmt}. A single-event {curve} \
                     takes one per subject.",
                    s.id,
                    more.len()
                )));
            }
        }
    }
    if out.iter().all(Option::is_none) {
        return Err(no_record(who, cmt));
    }
    Ok(out)
}
