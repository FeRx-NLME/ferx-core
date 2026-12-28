//! Discrete-time Markov model (DTMM) endpoint — `[markov_model] type = dtmm` (Phase 4b,
//! #2473).
//!
//! The probability of the state observed at scored record `k` depends on the state
//! observed at record `k − 1`. Per subject and endpoint CMT, with `s_0, s_1, …` the
//! states of its [`ObsRecord::DiscreteState`] rows in record order,
//!
//! ```text
//!   NLL = −Σ_{k ≥ 1} log P_k[s_{k−1}, s_k]
//! ```
//!
//! where `P_k` is the transition-probability matrix **at record `k`**: the declared
//! off-diagonal probabilities `P_jk` (the `transition j -> k = <expr>` right-hand sides)
//! evaluated at that record, and the stay probability `P_jj = 1 − Σ_{k≠j} P_jk` filled in.
//! "At that record" means its `TIME` as written and its covariates (the reader's per-row
//! snapshot, `Subject::record_covariate_snapshots`) — what a `$PRED` reads from the current record.
//! A probability that reads an ODE model state (a drug-driven DTMM) is refused at parse. The previous record contributes
//! only its *state*. This is the likelihood NONMEM scores with a `PREVIOUS`-DV `$PRED` under
//! `$EST … LAPLACE LIKE`.
//!
//! Conventions, each a deliberate answer to an open question of #2473:
//!
//! - **The first record is conditioned on.** It contributes nothing (as NONMEM's
//!   `PREVIOUS`-DV models do: the first record of a subject has no previous state). There
//!   is no `init` / stationary distribution scoring.
//! - **A step is a record, not a time unit.** `P_k` does not depend on `Δt`; the chain
//!   links consecutive scored records whatever their spacing, exactly as a `PREVIOUS`-DV
//!   `$PRED` does. A model that needs `Δt` can read `TIME`.
//! - **A missing state does not break the chain.** A row with a missing DV is not a
//!   scored record (the reader drops it as `MDV = 1`), so the next scored record links to
//!   the last *observed* state — again the `PREVIOUS`-DV behaviour.
//! - **Invalid probabilities are penalized, not refused.** `P_k` must be a stochastic
//!   matrix — *every* row, not only the one the step reads: a declared probability outside
//!   `[0, 1]` (or non-finite) or a row whose off-diagonals sum past 1 anywhere in `P_k`
//!   depends on the parameters, so it repels the optimizer with [`SUBJECT_SENTINEL_NLL`]. An observed transition that was never
//!   declared is a model/data mismatch no parameter value can fix, and is refused before
//!   the fit by [`validate_dtmm_records`].
//!
//! The whole module is gated behind `markov`.

use crate::math::PortableMath;
use crate::parser::model_parser::with_model_time;
use crate::stats::likelihood::SUBJECT_SENTINEL_NLL;
use crate::types::{CompiledModel, EndpointLikelihood, ObsRecord, Subject};

/// Round-off allowance on the probability bounds: a declared probability may sit this far
/// outside `[0, 1]`, and a row's off-diagonals may sum this far past 1, before the matrix is
/// treated as invalid. Matches the CTMM's off-diagonal tolerance.
pub const PROB_TOL: f64 = 1e-12;

/// One scored record of a DTMM chain.
#[derive(Clone, Copy)]
pub struct ChainRecord {
    /// Index into `Subject::obs_records` — and into an aligned covariate snapshot.
    idx: usize,
    /// The TIME the input carried (not the reader's occasion-shifted internal clock): what a probability's `TIME` reads, and what messages name.
    raw_time: f64,
    /// 0-based state index.
    state: usize,
}

/// Every `DiscreteState` row on `cmt`, in record order. `Err(code)` on a DV code outside
/// `state_codes` (refused before the fit by [`validate_dtmm_records`]).
pub fn collect_states(
    cmt: usize, state_codes: &[usize], records: &[ObsRecord],
) -> Result<Vec<ChainRecord>, usize> {
    let mut out = Vec::new();
    for (idx, r) in records.iter().enumerate() {
        if let ObsRecord::DiscreteState { raw_time, state, cmt: c, .. } = r {
            if *c != cmt {
                continue;
            }
            match state_codes.iter().position(|&code| code == *state) {
                Some(i) => out.push(ChainRecord { idx, raw_time: *raw_time, state: i }),
                None => return Err(*state),
            }
        }
    }
    Ok(out)
}

/// Whether the declared probabilities `probs` (parallel to `transitions`) define a
/// stochastic `n_states × n_states` matrix: every one finite and in `[0, 1]`, and every
/// row's off-diagonals summing to at most 1 (so every stay probability is in `[0, 1]`).
pub fn is_stochastic<T: crate::sens::num::PkNum>(
    transitions: &[(usize, usize)], probs: &[T], n_states: usize,
) -> bool {
    use crate::sens::num::BranchCmp::{Ge, Le};
    // Through the branch API: a recording type (#2786) guards each verdict.
    let mut row_sum = vec![T::from_f64(0.0); n_states];
    for (&(j, _), &p) in transitions.iter().zip(probs) {
        if !p.br_abs_lt(f64::INFINITY)
            || !p.br_cmp_c(Ge, -PROB_TOL)
            || !p.br_cmp_c(Le, 1.0 + PROB_TOL)
        {
            return false;
        }
        row_sum[j] = row_sum[j] + p;
    }
    row_sum.iter().all(|s| s.br_cmp_c(Le, 1.0 + PROB_TOL))
}

/// The probability of the observed step `from → to` in a matrix already checked by
/// [`is_stochastic`]: the declared off-diagonal, or the filled-in stay probability. `None`
/// when it is `≤ 0` — an observed step the parameters make impossible.
pub fn step_probability<T: crate::sens::num::PkNum>(
    transitions: &[(usize, usize)], probs: &[T], from: usize, to: usize,
) -> Option<T> {
    use crate::sens::num::BranchCmp::{Gt, Lt};
    let one = T::from_f64(1.0);
    let mut off_sum = T::from_f64(0.0);
    let mut p_to = T::from_f64(0.0);
    for (&(j, k), &p) in transitions.iter().zip(probs) {
        if j == from {
            off_sum = off_sum + p;
            if k == to {
                p_to = p;
            }
        }
    }
    let p = if from == to { one - off_sum } else { p_to };
    p.br_cmp_c(Gt, 0.0).then(|| T::select_if(Lt, p, one, p, one))
}

/// Negative DTMM log-likelihood for one subject on one `Dtmm` endpoint. Raw (positive);
/// the caller applies the OFV-scale factor.
#[allow(clippy::too_many_arguments)]
pub fn dtmm_endpoint_nll(
    subject: &Subject, cmt: usize, n_states: usize, state_codes: &[usize],
    transitions: &[(usize, usize)], prob_fn: &crate::types::TransitionProbFn, theta: &[f64],
    eta: &[f64],
) -> f64 {
    let Ok(chain) = collect_states(cmt, state_codes, &subject.obs_records) else {
        return SUBJECT_SENTINEL_NLL; // validated pre-fit; defensive
    };
    if chain.len() < 2 {
        return 0.0;
    }
    let snaps = subject.record_covariate_snapshots();
    let mut nll = 0.0;
    for k in 1..chain.len() {
        let (prev, rec) = (chain[k - 1], chain[k]);
        // Everything but the previous *state* comes from the current record.
        let cov = subject.record_cov(snaps, rec.idx);
        // `TIME` is the record's TIME as written, as a `$PRED` reads it — not the engine
        // clock, which the reader stacks across reset occasions.
        let probs = with_model_time(rec.raw_time, || prob_fn(theta, eta, cov));
        if !is_stochastic(transitions, &probs, n_states) {
            return SUBJECT_SENTINEL_NLL;
        }
        match step_probability(transitions, &probs, prev.state, rec.state) {
            Some(p) => nll -= p.pln(),
            None => return SUBJECT_SENTINEL_NLL,
        }
    }
    nll
}

/// The `Dtmm` endpoints of `model`, in ascending CMT order (the order `model.endpoints`,
/// a `BTreeMap`, iterates in — #2531), so a multi-endpoint sum is reproducible.
pub fn dtmm_endpoints(model: &CompiledModel) -> impl Iterator<Item = (usize, &EndpointLikelihood)> {
    model
        .dtmm_cmts()
        .into_iter()
        .filter_map(move |cmt| model.endpoints.get(&cmt).map(|ep| (cmt, ep)))
}

/// Sum the DTMM-endpoint NLL over every `Dtmm` CMT for one subject. `0.0` when the model
/// has no DTMM endpoint or the subject no records for one.
///
/// Reached through `crate::categorical::discrete_subject_nll`, the single discrete-endpoint
/// seam, so every FOCEI / IOV / SAEM / IMP path and the FD-Hessian closure score it with no
/// dispatch edit of its own.
pub fn dtmm_subject_nll(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
) -> f64 {
    if subject.obs_records.is_empty() {
        return 0.0;
    }
    let mut nll = 0.0;
    for (cmt, endpoint) in dtmm_endpoints(model) {
        if let EndpointLikelihood::Dtmm { n_states, state_codes, transitions, prob_fn, .. } =
            endpoint
        {
            nll += dtmm_endpoint_nll(
                subject,
                cmt,
                *n_states,
                state_codes,
                transitions,
                prob_fn,
                theta,
                eta,
            );
        }
    }
    nll
}

/// The transition row `P_k[from, ·]` at chain record `rec`, indexed by state: each declared
/// off-diagonal and the filled-in stay probability, from the same [`step_probability`] the
/// likelihood scores, so a prediction or a draw cannot disagree with the fit. `None` when
/// `P_k` is not a stochastic matrix (the regime the likelihood penalizes): it has no law to
/// predict or draw from.
#[allow(clippy::too_many_arguments)]
fn transition_row(
    subject: &Subject, snaps: Option<&[std::collections::HashMap<String, f64>]>, rec: ChainRecord,
    from: usize, n_states: usize, transitions: &[(usize, usize)],
    prob_fn: &crate::types::TransitionProbFn, theta: &[f64], eta: &[f64],
) -> Option<Vec<f64>> {
    let cov = subject.record_cov(snaps, rec.idx);
    let probs = with_model_time(rec.raw_time, || prob_fn(theta, eta, cov));
    if !is_stochastic(transitions, &probs, n_states) {
        return None;
    }
    Some(
        (0..n_states)
            .map(|to| step_probability(transitions, &probs, from, to).unwrap_or(0.0))
            .collect(),
    )
}

/// The state index a uniform `u ∈ (0, 1)` draws from the probability row `row`: the first
/// state whose cumulative probability exceeds `u`. A zero-probability state is never drawn;
/// when round-off leaves the row summing a few ULPs short of `u`, the last state with
/// positive probability is drawn.
fn draw_state(row: &[f64], u: f64) -> usize {
    let mut cum = 0.0;
    let mut last = 0;
    for (k, &p) in row.iter().enumerate() {
        if p > 0.0 {
            cum += p;
            last = k;
            if u < cum {
                return k;
            }
        }
    }
    last
}

/// Simulate every `Dtmm` endpoint of `subject` (#3319): the row sampler. Per endpoint CMT the
/// subject's `DiscreteState` records are the chain, in record order, as the likelihood reads
/// them. The first record is conditioned on, as in the likelihood: it keeps its data state
/// and is emitted as is. Each later record's state is drawn from `P_k[s_{k−1}, ·]`, with
/// `P_k` evaluated at that record (its covariates and written `TIME`) and `s_{k−1}` the
/// state **simulated** at the record before — one `Open01` uniform per drawn record on the
/// shared stream. Rows carry the declared state code (the data's DV), and `ipred = NaN`: a
/// record's prediction is a probability row, not a scalar.
///
/// A record whose `P_k` is not a stochastic matrix has no law to draw from: it is skipped,
/// the next record draws from the last simulated state (as the likelihood links past a
/// missing DV), and the subject gets one warning per endpoint.
#[allow(clippy::too_many_arguments)]
pub fn simulate_dtmm<R: rand::Rng>(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64], draw: usize, sim: usize,
    rng: &mut R, results: &mut Vec<crate::sim_result::SimulationResult>,
    warnings: &mut Vec<String>,
) {
    if subject.obs_records.is_empty() {
        return;
    }
    let snaps = subject.record_covariate_snapshots();
    for (cmt, endpoint) in dtmm_endpoints(model) {
        let EndpointLikelihood::Dtmm { n_states, state_codes, transitions, prob_fn, .. } = endpoint
        else {
            continue;
        };
        // Every code is declared: the simulate preconditions run `validate_dtmm_records`.
        let Ok(chain) = collect_states(cmt, state_codes, &subject.obs_records) else {
            continue;
        };
        let Some(first) = chain.first() else {
            continue;
        };
        let mut push = |rec: &ChainRecord, state: usize| {
            results.push(crate::sim_result::SimulationResult {
                draw,
                sim,
                id: subject.id.clone(),
                time: rec.raw_time,
                cmt,
                ipred: f64::NAN,
                outcome: crate::types::SimOutcome::Category { state: state_codes[state] },
                mixnum: None, // stamped by the caller that holds the class (#2372)
                row: subject.record_row(rec.idx),
            });
        };
        let mut state = first.state;
        push(first, state);
        let mut n_invalid = 0usize;
        for &rec in &chain[1..] {
            let Some(row) = transition_row(
                subject,
                snaps,
                rec,
                state,
                *n_states,
                transitions,
                prob_fn,
                theta,
                eta,
            ) else {
                n_invalid += 1;
                continue;
            };
            let u: f64 = rand::RngExt::sample(rng, rand::distr::Open01);
            state = draw_state(&row, u);
            push(&rec, state);
        }
        if n_invalid > 0 {
            warnings.push(format!(
                "[markov_model] cmt = {cmt} (type = dtmm): subject {} has {n_invalid} record(s) \
                 whose transition probabilities are not a valid probability matrix (a value \
                 outside [0, 1], or a row whose off-diagonals sum past 1) — those rows were \
                 skipped and carry no simulated state. Check the `transition` expressions and \
                 the subject's covariates.",
                subject.id
            ));
        }
    }
}

/// One-step state probabilities for every `Dtmm` record of `subject` after its first
/// (#3319): `P_k[s_{k−1}, ·]`, the row the likelihood scores record `k` from, conditioned on
/// the **observed** previous state (NONMEM's `PREVIOUS`-DV prediction). Indexed by state, in
/// `states = [...]` order; `observed` is the record's DV code. The first record is
/// conditioned on and gets no prediction, nor does a record whose `P_k` is not a stochastic
/// matrix.
pub fn predict_dtmm(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
    results: &mut Vec<crate::types::EndpointPredictionResult>,
) {
    if subject.obs_records.is_empty() {
        return;
    }
    let snaps = subject.record_covariate_snapshots();
    for (cmt, endpoint) in dtmm_endpoints(model) {
        let EndpointLikelihood::Dtmm { n_states, state_codes, transitions, prob_fn, .. } = endpoint
        else {
            continue;
        };
        // Every code is declared: `predict_categorical` runs `validate_dtmm_records`.
        let Ok(chain) = collect_states(cmt, state_codes, &subject.obs_records) else {
            continue;
        };
        for w in chain.windows(2) {
            let (prev, rec) = (w[0], w[1]);
            let Some(probs) = transition_row(
                subject,
                snaps,
                rec,
                prev.state,
                *n_states,
                transitions,
                prob_fn,
                theta,
                eta,
            ) else {
                continue;
            };
            results.push(crate::types::EndpointPredictionResult {
                id: subject.id.clone(),
                cmt,
                time: rec.raw_time,
                observed: Some(state_codes[rec.state] as f64),
                prediction: crate::types::Prediction::CatProbs { probs },
            });
        }
    }
}

/// Every `Dtmm` endpoint's data term on the subject as a function of `(θ, η)`, on any number
/// type: each record's probabilities replayed through the endpoint's program (at the record's
/// covariates and written `TIME`) and scored as `−log P_obs`, where `P_obs` is the declared
/// off-diagonal or the stay probability `1 − Σ_{k≠j} P_jk`. The `f64` instance is
/// [`dtmm_subject_nll`]; a first-order η-jet is the inner gradient, a second-order one the
/// Laplace η-Hessian, and tape leaves the outer θ-gradient, all through
/// [`crate::categorical::DiscreteTerm`].
///
/// `None` — the caller finite-differences — when an endpoint has no dual program, or in the
/// penalized regime (a non-stochastic matrix or a zero-probability step), where the value is
/// the flat sentinel and has no derivative. Validity is judged on the values alone, exactly as
/// the value path judges it.
pub struct DtmmTerm<'a> {
    pub model: &'a CompiledModel,
    pub subject: &'a Subject,
}

impl crate::survival::SubjectTerm for DtmmTerm<'_> {
    fn eval<T: crate::sens::num::vm::VmNum>(&self, th: &[T], et: &[T]) -> Option<T> {
        let (model, subject) = (self.model, self.subject);
        let mut nll = T::from_f64(0.0);
        if subject.obs_records.is_empty() {
            return Some(nll);
        }
        let snaps = subject.record_covariate_snapshots();
        for (cmt, endpoint) in dtmm_endpoints(model) {
            let EndpointLikelihood::Dtmm {
                n_states, state_codes, transitions, prob_program, ..
            } = endpoint
            else {
                continue;
            };
            let prog = prob_program.as_ref()?;
            let chain = collect_states(cmt, state_codes, &subject.obs_records).ok()?;
            for k in 1..chain.len() {
                let (from, rec) = (chain[k - 1].state, chain[k]);
                let to = rec.state;
                let cov = subject.record_cov(snaps, rec.idx);
                let probs = with_model_time(rec.raw_time, || prog.eval_g(th, et, cov))?;
                if probs.len() != transitions.len() {
                    return None;
                }
                if !is_stochastic(transitions, &probs, *n_states) {
                    return None;
                }
                step_probability(transitions, &probs, from, to)?;
                // `P_obs`: the observed off-diagonal, or one minus the row's off-diagonals.
                let mut p_obs = T::from_f64(if from == to { 1.0 } else { 0.0 });
                for (&(j, k2), &p) in transitions.iter().zip(&probs) {
                    if j != from {
                        continue;
                    }
                    if from == to {
                        p_obs = p_obs - p;
                    } else if k2 == to {
                        p_obs = p_obs + p;
                    }
                }
                nll = nll - p_obs.ln();
            }
        }
        Some(nll)
    }
}

/// Exact `∂/∂η` of [`dtmm_subject_nll`] — [`DtmmTerm`] at fixed θ on a first-order η-jet —
/// at the same 1× scale as the value. `None` as for [`DtmmTerm`].
#[cfg(any(test, feature = "test-support"))]
pub fn dtmm_subject_eta_grad(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
) -> Option<(f64, Vec<f64>)> {
    // The subject's compiled term (#2786).
    use crate::sens::ode_provider::adjoint::terms::{term_gradient_planned, TermKind};
    let term = DtmmTerm { model, subject };
    let (q, g) = term_gradient_planned(model, subject, TermKind::Dtmm, &term, theta, eta)?;
    (q.is_finite() && g.iter().all(|v| v.is_finite())).then_some((q, g))
}

/// Whether every `Dtmm` endpoint of `model` carries a dual-evaluable probability program,
/// i.e. `dtmm_subject_eta_grad` can serve it. Vacuously `true` with none.
pub fn all_dtmm_endpoints_analytic(model: &CompiledModel) -> bool {
    model.endpoints.values().all(|ep| match ep {
        EndpointLikelihood::Dtmm { prob_program, .. } => prob_program.is_some(),
        _ => true,
    })
}

/// Fail-loud check of one subject's DTMM records on `cmt`, run once at fit setup:
///
/// - every observed DV is a declared state code;
/// - observation times are non-decreasing in record order (the reader keeps observation
///   rows in file order, and the chain is the record order); and
/// - every observed change of state `j → k` is a declared `transition` — an undeclared
///   step has probability 0 for **every** parameter value, so the subject could only ever
///   score the sentinel, and no optimizer can fix that.
pub fn validate_dtmm_records(
    cmt: usize, state_codes: &[usize], transitions: &[(usize, usize)], records: &[ObsRecord],
) -> Result<(), String> {
    crate::markov::endpoint::validate_ctmm_states(cmt, state_codes, records)?;
    crate::markov::endpoint::validate_ctmm_times(cmt, records)?;
    let states = collect_states(cmt, state_codes, records)
        .expect("codes were validated just above, so every row maps to a state");
    for w in states.windows(2) {
        let (from, to, time) = (w[0].state, w[1].state, w[1].raw_time);
        if from != to && !transitions.contains(&(from, to)) {
            return Err(format!(
                "[markov_model] cmt = {cmt} (type = dtmm): the data step from state {} to state \
                 {} (at TIME {time}) is not a declared transition, so it has probability 0 \
                 whatever the parameters. Declare `transition` lines for every change of state \
                 the data contain.",
                state_codes[from], state_codes[to]
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::draw_state;

    /// `draw_state` walks the row's cumulative probabilities: the first state whose cumulative
    /// probability exceeds `u`, never a zero-probability state, and the last positive state
    /// when round-off leaves the row short of `u`.
    #[test]
    fn draw_state_inverts_the_cumulative_row() {
        let row = [0.2, 0.0, 0.5, 0.3];
        assert_eq!(draw_state(&row, 1e-9), 0);
        assert_eq!(draw_state(&row, 0.199), 0);
        assert_eq!(draw_state(&row, 0.2), 2); // strict `<`; state 1 has probability 0
        assert_eq!(draw_state(&row, 0.699), 2);
        assert_eq!(draw_state(&row, 0.7), 3);
        assert_eq!(draw_state(&[0.4, 0.6 - 1e-15, 0.0], 1.0 - 1e-16), 1);
        assert_eq!(draw_state(&[0.0, 1.0], 1e-300), 1);
    }
}
