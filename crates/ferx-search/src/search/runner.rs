// SPDX-License-Identifier: LGPL-3.0-or-later
//! The shared candidate runner (#1178): fit N candidates in parallel,
//! deduplicate, cache, journal, and report every one of them.
//!
//! Every tool in the #1175 search epic — covsearch, modelsearch, iivsearch,
//! ruvsearch — is *generate candidates → fit them → rank them*, and the middle
//! verb is the same code four times over. This is that code once.
//!
//! # What the runner is responsible for
//!
//! * **Identity.** A candidate is its rendered model text, keyed by
//!   [`ModelText::canonical_hash`](ferx_core::edit::ModelText::canonical_hash).
//!   Two candidates the search reached by different step orders render to the
//!   same canonical text and are fitted **once** — pyDarwin's "model
//!   uniqueness", for free, and the same key the journal and the fit cache use.
//! * **Parallelism that does not oversubscribe.** Candidates are embarrassingly
//!   parallel and `fit()` already `par_iter`s over subjects, so a naive outer
//!   `par_iter` nests two pools competing for the same workers. How wide each
//!   level is comes from a [`PoolPlan`] (#1115); how many candidates are
//!   *admitted* at that width comes from [`ferx_tools::lanes`] (#1329), because an
//!   outer `par_iter` bounds neither — a worker blocked on the inner pool's
//!   `install` keeps stealing candidates, so the plan's width was an average and
//!   not a ceiling. Both give the ferx worker stack rather than Rayon's 2 MiB
//!   default.
//! * **Retries before the gate.** Each candidate is fitted with
//!   [`RunOptions::n_starts`] starts, and only then judged by
//!   [`check_strictness`]. Under automation an init stall (#751) or an inner-EBE
//!   mode (#864, #891) is a *model-selection* error: it ranks a model on an OFV
//!   that says nothing about the model.
//! * **Nothing is dropped silently.** A candidate that failed to compile,
//!   failed to fit or failed the gate comes back with its reason attached and
//!   appears in `candidates.csv`.
//! * **Resume.** With a cache directory, each outcome is journalled as it
//!   finishes and a resumed run refits only what is missing — see
//!   [`super::journal`]. The directory is claimed for the length of the run
//!   ([`journal::DirLock`]), because two runs sharing one silently destroy each
//!   other's journal; a claim whose owner was hard-killed is taken over rather
//!   than needing a manual delete. What is refitted is decided by
//!   [`CandidateError::retryable`]: a model that does not compile is remembered,
//!   a fit the *machine* failed is tried again.
//! * **One cache across tools.** A run may also [`reuse_from`](Runner::reuse_from)
//!   other search directories (#1185): every journal found under them — a
//!   modelsearch's layers, a covsearch's steps, a global search's
//!   generations — is read, and a candidate whose canonical hash a fit there
//!   carries is **re-scored** under this run's criterion and gate rather than
//!   fitted again. Those directories are read-only and never locked; what
//!   makes a fit reusable is the same ferx version, dataset, start count and fit settings
//!   ([`SearchManifest::same_fits`]), and a directory that fails that test is
//!   skipped with a warning naming why.
//! * **Cancellation.** A flipped [`CancelFlag`] stops the run *between*
//!   candidates and returns what finished, with [`RunReport::cancelled`] set.
//!   Its partial rows go to `candidates.partial.csv`, never over the complete
//!   `candidates.csv` a resumed run may already have.
//! * **The results outrank the files.** The journal and the table are *derived*
//!   from the results, so a directory that cannot be written costs the resume
//!   and the report, not the fits: those failures come back in
//!   [`RunReport::warnings`] with the run intact.
//!
//! # What it is not responsible for
//!
//! Generating candidates, deciding which to keep, and the step logic on top —
//! those are the individual search tools. The runner takes a list and returns
//! the same list scored.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use ferx_core::cancel::is_cancelled;
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::{
    bind_theta_levels, check_strictness, fit, BloqMethod, CancelFlag, FitResult, PoolPlan,
    Population, StrictnessVerdict,
};

use super::candidate::{Candidate, CandidateError, CandidateResult, RunOptions};
use super::journal::{self, CandidateRecord, Journal, SearchManifest};
use super::output;

/// What one [`Runner::run`] did.
#[derive(Debug, Clone)]
pub struct RunReport {
    /// One entry per candidate, in the order they were submitted — minus any
    /// the run never reached because it was cancelled.
    pub results: Vec<CandidateResult>,
    /// The run stopped early on a flipped [`CancelFlag`]; `results` is partial.
    pub cancelled: bool,
    /// Candidates actually fitted in this run.
    pub fitted: usize,
    /// Candidates whose outcome came from the journal.
    pub reused: usize,
    /// Candidates that shared another candidate's canonical text and were
    /// therefore not fitted — the fits this run did not have to run.
    pub deduped: usize,
    /// Non-fatal problems: a journal row that could not be written, a table
    /// that could not be rewritten.
    ///
    /// Everything the cache directory holds is *derived* from `results` — the
    /// journal is a recovery log and `candidates.csv` is a report — so a
    /// failure to write one is not a reason to throw away the fits themselves.
    /// A disk that fills on candidate 3 of 500 used to lose the two that had
    /// finished and every one still running; now it costs the resume, and says
    /// so here. Collected rather than printed, per the crate's warning
    /// convention.
    pub warnings: Vec<String>,
}

impl RunReport {
    /// The eligible result with the lowest criterion — every
    /// [`Criterion`](super::Criterion) is lower-is-better — or `None` when
    /// nothing passed the gate.
    ///
    /// Ties go to the earlier candidate, so a search that generates its
    /// candidates in a deterministic order gets a deterministic winner.
    pub fn best(&self) -> Option<&CandidateResult> {
        self.results
            .iter()
            .filter(|r| r.eligible())
            .min_by(|a, b| a.criterion.total_cmp(&b.criterion))
    }
}

/// The runner: a thread budget, an optional cache directory, an optional
/// cancellation flag.
///
/// ```no_run
/// use ferx_search::search::{Candidate, RunOptions, Runner};
/// # fn demo(candidates: Vec<Candidate>, data: &ferx_core::Population) -> Result<(), String> {
/// let report = Runner::new()
///     .threads(8)
///     .cache_dir(".ferx-search")
///     .run(&candidates, data, &RunOptions::default())?;
/// println!("{} fitted, {} reused, {} deduped", report.fitted, report.reused, report.deduped);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Default)]
pub struct Runner {
    threads: usize,
    cache_dir: Option<PathBuf>,
    cancel: Option<CancelFlag>,
    reuse_from: Vec<PathBuf>,
}

impl Runner {
    /// A runner on the engine's default thread budget, with no cache directory
    /// (so no journal, no resume and no `candidates.csv`) and no cancellation.
    pub fn new() -> Self {
        Self::default()
    }

    /// Total worker threads across both levels of parallelism. `0` — the
    /// default — means the engine default, i.e. whatever an unpinned `fit()`
    /// would run on. See [`PoolPlan::from_budget`] for how the budget splits.
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }

    /// Where the journal, the fit cache and `candidates.csv` are written.
    /// Without one the run holds everything in memory and is not resumable.
    pub fn cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }

    /// The flag that stops the run between candidates. It is also handed to
    /// each `fit()`, so a long individual fit unwinds rather than running to
    /// completion after the user has asked to stop.
    pub fn cancel(mut self, flag: CancelFlag) -> Self {
        self.cancel = Some(flag);
        self
    }

    /// Another search's directory whose cached fits this run may reuse
    /// (#1185) — read recursively, so a tool's whole run directory (with its
    /// per-step subdirectories) is one argument. May be given more than
    /// once; earlier directories win a hash both hold. Independent of the
    /// cache directory and of [`RunOptions::resume`]: a run with no
    /// directory of its own still reuses, in memory.
    pub fn reuse_from(mut self, dir: impl Into<PathBuf>) -> Self {
        self.reuse_from.push(dir.into());
        self
    }

    /// Fit every candidate against `data` and return them scored.
    ///
    /// Each candidate's model text is parsed on its own, bound to the data
    /// (`theta NAME[COL]` level counts and symbolic `[covariate_model]`
    /// statistics), and fitted from its own `[fit_options]` with the runner's
    /// quiet / thread / start / cancel overrides applied on top.
    ///
    /// # Errors
    ///
    /// Only for failures of the *run*, not of a candidate: duplicate candidate
    /// ids, an unusable cache directory, an incompatible resume. A candidate
    /// that does not compile or does not fit is a [`CandidateResult`] carrying
    /// the reason.
    pub fn run(
        &self, candidates: &[Candidate], data: &Population, options: &RunOptions,
    ) -> Result<RunReport, String> {
        self.run_observed(candidates, data, options, &|_| {})
    }

    /// [`run`](Self::run), calling `on_finished` with each candidate's result
    /// as soon as it is known (#2512).
    ///
    /// A fitted candidate is reported from the lane that fitted it, right
    /// after its journal row is written — so in completion order, from
    /// whichever thread finished it. A candidate that needed no fit (reused
    /// from the journal or a [`reuse_from`](Self::reuse_from) directory, or a
    /// duplicate) is reported after the fits, in submission order. Every
    /// result the returned [`RunReport`] carries is reported exactly once;
    /// candidates a cancelled run never reached are not reported.
    pub fn run_observed(
        &self, candidates: &[Candidate], data: &Population, options: &RunOptions,
        on_finished: &(dyn Fn(&CandidateResult) + Sync),
    ) -> Result<RunReport, String> {
        self.run_with_fitter_observed(
            candidates,
            data,
            options,
            |candidate, threads_per_fit| {
                compile_and_fit(candidate, data, options, threads_per_fit, &self.cancel)
            },
            on_finished,
        )
    }

    /// The body of [`run`](Self::run), with the fit itself injected.
    ///
    /// The seam exists so the orchestration — dedup, thread budget, journal,
    /// resume, cancellation — can be tested against a fitter that counts its
    /// callers instead of against real fits, which would put every one of those
    /// tests in the slow tier and make the concurrency assertion untestable
    /// (there is no way to observe "two fits are in flight" from outside
    /// `fit()`).
    #[cfg(test)]
    fn run_with_fitter<F>(
        &self, candidates: &[Candidate], data: &Population, options: &RunOptions, fitter: F,
    ) -> Result<RunReport, String>
    where
        F: Fn(&Candidate, usize) -> Result<FitResult, CandidateError> + Sync,
    {
        self.run_with_fitter_observed(candidates, data, options, fitter, &|_| {})
    }

    /// [`run_with_fitter`](Self::run_with_fitter) with the
    /// [`run_observed`](Self::run_observed) callback.
    fn run_with_fitter_observed<F>(
        &self, candidates: &[Candidate], data: &Population, options: &RunOptions, fitter: F,
        on_finished: &(dyn Fn(&CandidateResult) + Sync),
    ) -> Result<RunReport, String>
    where
        F: Fn(&Candidate, usize) -> Result<FitResult, CandidateError> + Sync,
    {
        reject_duplicate_ids(candidates)?;

        // ── identity ────────────────────────────────────────────────────────
        // The representative of a hash is the first candidate that carries it;
        // every later one is a duplicate and is never fitted.
        let hashes: Vec<String> = candidates.iter().map(Candidate::hash).collect();
        let mut representative: HashMap<&str, usize> = HashMap::new();
        let mut duplicate_of: Vec<Option<usize>> = vec![None; candidates.len()];
        for (i, hash) in hashes.iter().enumerate() {
            match representative.get(hash.as_str()) {
                Some(&first) => duplicate_of[i] = Some(first),
                None => {
                    representative.insert(hash.as_str(), i);
                }
            }
        }
        let deduped = duplicate_of.iter().filter(|d| d.is_some()).count();

        // ── the directory ───────────────────────────────────────────────────
        // Claimed before anything is read from it, since the resume read and
        // the journal rewrite that follows it have to be one transaction with
        // respect to another run. Dropped — and the lock file removed — on
        // every path out of this function, including the early cancel below.
        let _lock = match &self.cache_dir {
            Some(dir) => Some(journal::DirLock::acquire(dir)?),
            None => None,
        };

        // ── resume ──────────────────────────────────────────────────────────
        // Built only when there is a directory to write it to: the manifest
        // fingerprints the *whole dataset* — a SHA-256 over every field of
        // every subject — so computing one for a cacheless run would hash
        // hundreds of megabytes for a value nothing reads.
        let manifest = self.cache_dir.as_ref().map(|_| SearchManifest::new(options, data));
        let (kept, mut cached_fits) = match (&self.cache_dir, &manifest, options.resume) {
            (Some(dir), Some(manifest), true) => {
                let wanted: HashSet<&str> = representative.keys().copied().collect();
                load_resumable(dir, manifest, &wanted)?
            }
            _ => (Vec::new(), HashMap::new()),
        };
        let reused: HashMap<&str, &CandidateRecord> =
            kept.iter().map(|record| (record.hash.as_str(), record)).collect();

        // ── fits from other directories ─────────────────────────────────────
        // Read after the run's own journal, which wins: a hash the resume
        // already holds is not looked for elsewhere. The manifest is built
        // here even without a cache directory, since the compatibility test
        // is what makes a foreign fit *this* run's fit.
        let mut warnings: Vec<String> = Vec::new();
        let mut foreign: HashMap<String, Foreign> = HashMap::new();
        if !self.reuse_from.is_empty() {
            let own = manifest.clone().unwrap_or_else(|| SearchManifest::new(options, data));
            let wanted: HashSet<&str> = hashes
                .iter()
                .enumerate()
                .filter(|(i, h)| duplicate_of[*i].is_none() && !reused.contains_key(h.as_str()))
                .map(|(_, h)| h.as_str())
                .collect();
            for root in &self.reuse_from {
                load_foreign(root, &own, &wanted, &mut foreign, &mut warnings);
            }
        }

        // Checked before the journal is opened, not after: opening it rewrites
        // the journal file, and a run cancelled before it started must not be
        // what truncates the previous run's recovery data.
        if is_cancelled(&self.cancel) {
            return Ok(RunReport {
                results: Vec::new(),
                cancelled: true,
                fitted: 0,
                reused: 0,
                deduped: 0,
                // What `load_foreign` just said about the reuse directories
                // is still true of a run that stops here.
                warnings,
            });
        }

        // ── the journal ─────────────────────────────────────────────────────
        // Opened before the first fit so that a kill at any point from here on
        // leaves a directory the next resume can read.
        let journal = match (&self.cache_dir, &manifest) {
            (Some(dir), Some(manifest)) => {
                let j = Journal::create(dir, &kept)?;
                manifest.write(&journal::manifest_path(dir))?;
                Some(j)
            }
            _ => None,
        };

        // ── what has to be fitted ───────────────────────────────────────────
        let todo: Vec<usize> = (0..candidates.len())
            .filter(|i| duplicate_of[*i].is_none())
            .filter(|i| !reused.contains_key(hashes[*i].as_str()))
            .filter(|i| !foreign.contains_key(hashes[*i].as_str()))
            .collect();

        // Candidates that cost alike are planned together, heaviest group
        // first (#1257) — see [`Candidate::cost`]. One group when every
        // candidate carries the default cost, which is every run that does
        // not mix engines.
        let groups = cost_groups(candidates, &todo);
        let n_fitted = AtomicUsize::new(0);
        // The first fit whose objective is not a likelihood (a SAEM fit under the default
        // `saem_ofv = saem`, #2973) ends the run: nothing it would be ranked on means
        // anything. Never ranked, never scored as 0/inf. A fit with no information criterion
        // for another reason (a non-finite objective) is judged as before.
        let no_ic: Mutex<Option<String>> = Mutex::new(None);

        let fit_one = |(i, threads_per_fit): (usize, usize)| -> Option<(usize, CandidateResult)> {
            // Between candidates, not inside one: this is the granularity the
            // cancellation contract promises, and it is why a cancelled run can
            // still return everything that finished.
            if is_cancelled(&self.cancel) || no_ic.lock().is_ok_and(|g| g.is_some()) {
                return None;
            }
            let candidate = &candidates[i];
            let started = Instant::now();
            let outcome = fitter(candidate, threads_per_fit);
            let seconds = started.elapsed().as_secs_f64();
            let result = match outcome {
                Ok(fitted) if ranks_on_no_likelihood(&fitted) => {
                    if let Ok(mut g) = no_ic.lock() {
                        g.get_or_insert_with(|| no_information_criterion_message(&candidate.id));
                    }
                    return None;
                }
                Ok(fitted) => {
                    let verdict = check_strictness(&fitted, &options.strictness);
                    let criterion = options.criterion.of(&fitted);
                    let (ofv, converged) = (Some(fitted.ofv), Some(fitted.converged));
                    CandidateResult {
                        id: candidate.id.clone(),
                        hash: hashes[i].clone(),
                        parent: candidate.parent.clone(),
                        features: candidate.features.clone(),
                        fit: Some(fitted),
                        ofv,
                        converged,
                        verdict,
                        criterion,
                        seconds,
                        error: None,
                        duplicate_of: None,
                        reused: false,
                    }
                }
                // A fit that failed while the flag was set cannot be told apart
                // from one the flag itself unwound, so it is dropped rather
                // than journalled — journalling it would make the next resume
                // carry a failure forward that was never the candidate's.
                Err(_) if is_cancelled(&self.cancel) => return None,
                Err(e) => CandidateResult {
                    id: candidate.id.clone(),
                    hash: hashes[i].clone(),
                    parent: candidate.parent.clone(),
                    features: candidate.features.clone(),
                    fit: None,
                    ofv: None,
                    converged: None,
                    verdict: failed_verdict(&e),
                    criterion: f64::NAN,
                    seconds,
                    error: Some(e),
                    duplicate_of: None,
                    reused: false,
                },
            };
            if let Some(j) = &journal {
                j.append(&record_of(&result), result.fit.as_ref());
            }
            on_finished(&result);
            n_fitted.fetch_add(1, Ordering::Relaxed);
            Some((i, result))
        };

        let mut fitted: Vec<(usize, CandidateResult)> = Vec::new();
        for group in &groups {
            if group.is_empty() {
                continue;
            }
            let plan = PoolPlan::from_budget(self.threads, group.len());
            // Fixed lanes rather than `plan.install(|| work.par_iter()…)`: each
            // candidate's `fit()` enters its own inner pool, and an outer Rayon
            // worker blocked on that nested `install` keeps stealing candidates,
            // so a width of 4 held far more than four fits — and four fit
            // stacks' worth of memory was the thing the plan was sizing (#1329).
            // `plan.replicates()` is still the width; only the admission
            // changes, and results still come back in group order.
            let done: Vec<(usize, CandidateResult)> =
                ferx_tools::lanes::run_in_lanes(plan.replicates(), group.len(), |k| {
                    fit_one((group[k], plan.threads_per_fit()))
                })?;
            fitted.extend(done);
        }
        if let Some(msg) = no_ic.into_inner().ok().flatten() {
            return Err(msg);
        }

        // ── assembly of the foreign fits, re-scored under this run ──────────
        // Journalled as this run's own rows — fit file included — so the
        // directory stands on its own afterwards and a later resume of it
        // does not need the other directory to still exist.
        let mut by_index: HashMap<usize, CandidateResult> = fitted.into_iter().collect();
        for i in (0..candidates.len()).filter(|i| duplicate_of[*i].is_none()) {
            let Some(f) = foreign.remove(hashes[i].as_str()) else {
                continue;
            };
            // A reused fit is ranked like a fresh one, so it meets the same rule (#2973).
            if let Foreign::Fit { fit, .. } = &f {
                if ranks_on_no_likelihood(fit) {
                    return Err(no_information_criterion_message(&candidates[i].id));
                }
            }
            let result = foreign_result(&candidates[i], &hashes[i], f, options);
            if let Some(j) = &journal {
                j.append(&record_of(&result), result.fit.as_ref());
            }
            by_index.insert(i, result);
        }

        // Closed before the table is written, and the point at which a write
        // failure inside the parallel loop surfaces. It is a *warning*, not a
        // run failure: the journal exists so a future run need not repeat these
        // fits, and returning `Err` here would throw away the very fits it
        // failed to protect.
        if let Some(j) = journal {
            if let Err(e) = j.into_result() {
                warnings.push(format!(
                    "the search journal could not be written, so this run is not resumable: {e}"
                ));
            }
        }

        // ── assembly, in submission order ───────────────────────────────────
        let mut outcomes: HashMap<usize, CandidateResult> = HashMap::new();
        let mut n_reused = 0usize;
        for i in (0..candidates.len()).filter(|i| duplicate_of[*i].is_none()) {
            if let Some(result) = by_index.remove(&i) {
                // A foreign fit is reported here; one this run fitted already
                // was, from its lane.
                if result.reused {
                    n_reused += 1;
                    on_finished(&result);
                }
                outcomes.insert(i, result);
            } else if let Some(record) = reused.get(hashes[i].as_str()) {
                n_reused += 1;
                let fit = cached_fits.remove(hashes[i].as_str());
                let result = reused_result(&candidates[i], record, fit, options);
                // A resumed fit is re-scored from its cached file: same rule as a fresh one.
                if result.fit.as_ref().is_some_and(ranks_on_no_likelihood) {
                    return Err(no_information_criterion_message(&candidates[i].id));
                }
                on_finished(&result);
                outcomes.insert(i, result);
            }
        }

        let mut results = Vec::with_capacity(candidates.len());
        for i in 0..candidates.len() {
            match duplicate_of[i] {
                None => {
                    if let Some(result) = outcomes.get(&i) {
                        results.push(result.clone());
                    }
                }
                // A duplicate carries the representative's verdict and
                // criterion but not its `FitResult`: the fit is one object and
                // cloning it per duplicate would cost more than the answer is
                // worth. `duplicate_of` names where to find it.
                Some(first) => {
                    if let Some(source) = outcomes.get(&first) {
                        let duplicate = CandidateResult {
                            id: candidates[i].id.clone(),
                            hash: hashes[i].clone(),
                            parent: candidates[i].parent.clone(),
                            features: candidates[i].features.clone(),
                            fit: None,
                            ofv: source.ofv,
                            converged: source.converged,
                            verdict: source.verdict.clone(),
                            criterion: source.criterion,
                            seconds: 0.0,
                            error: source.error.clone(),
                            duplicate_of: Some(source.id.clone()),
                            reused: source.reused,
                        };
                        on_finished(&duplicate);
                        results.push(duplicate);
                    }
                }
            }
        }

        // A cancelled run's rows are partial, and `candidates.csv` is rewritten
        // from scratch — so writing them there would have a run cancelled two
        // candidates into a resume replace the complete table of the run it
        // resumed with a two-row one. The partial goes to a file of its own.
        let cancelled = is_cancelled(&self.cancel);
        if let Some(dir) = &self.cache_dir {
            let written = if cancelled {
                output::write_partial_table(dir, &results)
            } else {
                output::write_table(dir, &results)
            };
            // Same reasoning as the journal above: the table is derived from
            // `results`, which the caller is about to receive either way.
            if let Err(e) = written {
                warnings.push(format!("the candidate table could not be written: {e}"));
            }
        }

        Ok(RunReport {
            results,
            cancelled,
            fitted: n_fitted.load(Ordering::Relaxed),
            reused: n_reused,
            deduped,
            warnings,
        })
    }
}

/// The starts one candidate is fitted with.
///
/// A candidate's own count is a **floor** under the run's, never a
/// replacement (#1257): it says *this candidate needs at least this many*, so
/// a run the user configured with more `retries` than a tool's per-candidate
/// guess keeps them. Always at least one, since zero starts is no fit.
fn effective_starts(candidate: &Candidate, options: &RunOptions) -> usize {
    candidate.n_starts.map_or(options.n_starts, |n| n.max(options.n_starts)).max(1)
}

/// The indices of `todo`, split into groups of equal
/// [`Candidate::cost`] and ordered heaviest group first (#1257).
///
/// Grouping on the exact value rather than on a bucketing of it is what makes
/// this predictable: a tool states a small set of costs, each group is the
/// candidates that share one, and a run whose candidates all carry the
/// default is a single group planned exactly as it was before this existed.
/// Within a group the submission order is kept, so a run stays deterministic.
fn cost_groups(candidates: &[Candidate], todo: &[usize]) -> Vec<Vec<usize>> {
    let mut costs: Vec<f64> = Vec::new();
    for &i in todo {
        let cost = candidates[i].cost;
        if !costs.iter().any(|c| *c == cost) {
            costs.push(cost);
        }
    }
    costs.sort_by(|a, b| b.total_cmp(a));
    costs
        .into_iter()
        .map(|cost| todo.iter().copied().filter(|i| candidates[*i].cost == cost).collect())
        .collect()
}

/// Ids are how a search refers back to its candidates and how the table is
/// keyed, so two candidates sharing one is a bug in the caller, not something
/// to paper over by renaming.
fn reject_duplicate_ids(candidates: &[Candidate]) -> Result<(), String> {
    let mut seen: HashSet<&str> = HashSet::with_capacity(candidates.len());
    for candidate in candidates {
        if candidate.id.trim().is_empty() {
            return Err("a candidate has an empty id".to_string());
        }
        if !seen.insert(candidate.id.as_str()) {
            return Err(format!(
                "two candidates share the id `{}`; ids must be unique within one run",
                candidate.id
            ));
        }
    }
    Ok(())
}

/// The verdict of a candidate that produced no fit at all. Not `passed`, and
/// the reason is the failure itself.
fn failed_verdict(error: &CandidateError) -> StrictnessVerdict {
    StrictnessVerdict {
        passed: false,
        failures: vec![format!("no fit: {}", error.message)],
        skipped: Vec::new(),
    }
}

fn record_of(result: &CandidateResult) -> CandidateRecord {
    CandidateRecord {
        id: result.id.clone(),
        hash: result.hash.clone(),
        parent: result.parent.clone(),
        features: result.features.clone(),
        criterion: result.criterion.is_finite().then_some(result.criterion),
        ofv: result.ofv.filter(|ofv| ofv.is_finite()),
        converged: result.converged.unwrap_or(false),
        passed: result.verdict.passed,
        failures: result.verdict.failures.clone(),
        skipped: result.verdict.skipped.clone(),
        seconds: result.seconds,
        error: result.error.as_ref().map(|e| e.message.clone()),
        retryable: result.error.as_ref().is_some_and(|e| e.retryable),
        has_fit: result.fit.is_some(),
    }
}

/// Rebuild a result from a journalled row and its cached fit, which
/// [`load_resumable`] has already loaded: a row that produced a fit is reused
/// only when that fit is still readable, and refitted otherwise.
///
/// The verdict and the criterion are **recomputed from the cached fit**,
/// exactly as [`foreign_result`] does for another directory's fit. Only a row
/// that never produced a fit (a model failure) has its verdict read off the
/// row, and it has no criterion. Both are functions of a finished
/// `FitResult` and of this run's options, so the fit is the source of truth
/// and the row is its cache. The manifest refuses a resume whose gate
/// *configuration* changed ([`SearchManifest::check_compatible`]); it cannot
/// see a change in what the same configuration *means* — #1512 made
/// `check_strictness` fail a regularized covariance step that the previous
/// build passed — and re-judging the fit is what makes such a change reach a
/// run interrupted before it, instead of a journalled `passed: true` ranking a
/// candidate the current gate excludes.
///
/// The row's journalled `criterion` is never read (#3421): its definition can
/// change under an unchanged manifest key (#3399 moved the prior penalty out
/// of `bic_mixed`), so a fit-bearing row whose fit is gone is refitted rather
/// than ranked on a number an older build computed.
fn reused_result(
    candidate: &Candidate, record: &CandidateRecord, fit: Option<FitResult>, options: &RunOptions,
) -> CandidateResult {
    let (verdict, criterion) = match &fit {
        Some(fit) => (check_strictness(fit, &options.strictness), options.criterion.of(fit)),
        None => (
            StrictnessVerdict {
                passed: record.passed,
                failures: record.failures.clone(),
                skipped: record.skipped.clone(),
            },
            f64::NAN,
        ),
    };
    CandidateResult {
        id: candidate.id.clone(),
        hash: record.hash.clone(),
        parent: candidate.parent.clone(),
        features: candidate.features.clone(),
        fit,
        ofv: record.ofv,
        converged: record.has_fit.then_some(record.converged),
        verdict,
        criterion,
        seconds: record.seconds,
        error: record
            .error
            .clone()
            .map(|message| CandidateError { message, retryable: record.retryable }),
        duplicate_of: None,
        reused: true,
    }
}

/// A fit found in another search's directory (#1185): the cached
/// `FitResult` to re-score, or — for a candidate that never produced one
/// and whose row was written under the same criterion and gate — the row
/// itself.
enum Foreign {
    Fit { fit: Box<FitResult>, seconds: f64 },
    Row(CandidateRecord),
}

/// Walk `root` for search directories and collect, for every hash in
/// `wanted` not yet found, what can be reused from them.
///
/// A directory is a search directory when it holds a manifest; it is
/// skipped, with a warning naming the field, when its fits are not this
/// run's ([`SearchManifest::same_fits`]). A row whose fit file is gone is
/// reused only when it carries no fit by nature (a model failure) *and* the
/// directory scored under the same criterion and gate; anything else is
/// left to be fitted. Bounded to a few levels deep, which covers every
/// tool's `<run>/<step>/` layout.
fn load_foreign(
    root: &Path, own: &SearchManifest, wanted: &HashSet<&str>,
    found: &mut HashMap<String, Foreign>, warnings: &mut Vec<String>,
) {
    let mut dirs: Vec<PathBuf> = Vec::new();
    collect_search_dirs(root, 0, &mut dirs);
    if dirs.is_empty() {
        warnings.push(format!(
            "no search directory found under `{}` to reuse fits from",
            root.display()
        ));
        return;
    }
    for dir in dirs {
        let disk = match SearchManifest::read(&journal::manifest_path(&dir)) {
            Ok(m) => m,
            Err(e) => {
                warnings.push(format!("not reusing fits from `{}`: {e}", dir.display()));
                continue;
            }
        };
        if let Err(e) = own.same_fits(&disk, &dir) {
            warnings.push(e);
            continue;
        }
        let same_scores = own.same_scores(&disk);
        let mut seen: HashSet<String> = HashSet::new();
        for record in journal::read_records(&journal::journal_path(&dir)) {
            if record.error.is_some() && record.retryable {
                continue;
            }
            if !seen.insert(record.hash.clone()) {
                continue;
            }
            if !wanted.contains(record.hash.as_str()) || found.contains_key(&record.hash) {
                continue;
            }
            if record.has_fit {
                if let Some(fit) = journal::load_fit(&dir, &record.hash) {
                    found.insert(
                        record.hash.clone(),
                        Foreign::Fit { fit: Box::new(fit), seconds: record.seconds },
                    );
                }
            } else if record.error.is_some() && same_scores {
                found.insert(record.hash.clone(), Foreign::Row(record));
            }
        }
    }
}

/// Every directory under `root` (itself included) that holds a manifest,
/// to `MAX_REUSE_DEPTH` levels.
fn collect_search_dirs(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    const MAX_REUSE_DEPTH: usize = 4;
    if journal::manifest_path(dir).exists() {
        out.push(dir.to_path_buf());
    }
    if depth >= MAX_REUSE_DEPTH {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut children: Vec<PathBuf> =
        entries.filter_map(Result::ok).map(|e| e.path()).filter(|p| p.is_dir()).collect();
    children.sort();
    for child in children {
        collect_search_dirs(&child, depth + 1, out);
    }
}

/// Whether `fit` reports an objective that is not a likelihood — a SAEM fit under the default
/// `saem_ofv = saem` (#2973) — so no candidate can be ranked on it, under any criterion.
fn ranks_on_no_likelihood(fit: &ferx_core::types::FitResult) -> bool {
    fit.saem_objective.as_ref().is_some_and(|o| o.kind == ferx_core::types::SaemOfv::Saem)
}

/// The run-stopping error for a candidate whose fit has no AIC/BIC (#2973).
fn no_information_criterion_message(id: &str) -> String {
    format!(
        "candidate `{id}` has no information criterion: its fit reports an objective that is \
         not a likelihood (a SAEM fit under the default `saem_ofv = saem`), so candidates \
         cannot be ranked on it. Set `saem_ofv = imp` (or `agq` / `focei`) in the \
         [fit_options] to rank on a likelihood."
    )
}

/// A foreign fit as this run's result: scored under *this* run's criterion
/// and judged by *this* run's gate, with the seconds the other run spent.
fn foreign_result(
    candidate: &Candidate, hash: &str, foreign: Foreign, options: &RunOptions,
) -> CandidateResult {
    match foreign {
        Foreign::Fit { fit, seconds } => {
            let verdict = check_strictness(&fit, &options.strictness);
            let criterion = options.criterion.of(&fit);
            CandidateResult {
                id: candidate.id.clone(),
                hash: hash.to_string(),
                parent: candidate.parent.clone(),
                features: candidate.features.clone(),
                ofv: Some(fit.ofv),
                converged: Some(fit.converged),
                fit: Some(*fit),
                verdict,
                criterion,
                seconds,
                error: None,
                duplicate_of: None,
                reused: true,
            }
        }
        // A row is reused only for a candidate that produced no fit, so there
        // is nothing to re-judge: its verdict *is* the failure.
        Foreign::Row(record) => reused_result(candidate, &record, None, options),
    }
}

/// Read an interrupted run's finished candidates back out of its directory.
///
/// Anything dropped here is simply refitted, so the read errs towards dropping.
/// The one unsafe outcome is *keeping* a row that does not belong to this run,
/// which is what [`SearchManifest::check_compatible`] rules out. A kept row is
/// not believed outright either: [`reused_result`] re-judges and re-scores its
/// cached fit under this run's options, so the row's own verdict is read only
/// for a candidate that never produced a fit.
///
/// Returns the kept rows and, keyed by hash, the cached fits of the kept rows
/// in `wanted` (this run's candidates). A `wanted` row that produced a fit
/// whose file is gone or unreadable is dropped, so the candidate is refitted
/// (#3421) — the rule [`load_foreign`] applies to another directory's rows.
/// Rows outside `wanted` are kept as they are, unread, so the rewritten
/// journal still carries them.
fn load_resumable(
    dir: &Path, manifest: &SearchManifest, wanted: &HashSet<&str>,
) -> Result<(Vec<CandidateRecord>, HashMap<String, FitResult>), String> {
    let manifest_path = journal::manifest_path(dir);
    if !manifest_path.exists() {
        // Nothing to be incompatible with — a directory that was never written
        // resumes as an empty run rather than failing.
        return Ok((Vec::new(), HashMap::new()));
    }
    let disk = SearchManifest::read(&manifest_path)?;
    manifest.check_compatible(&disk, dir)?;

    let mut seen: HashSet<String> = HashSet::new();
    let mut kept = Vec::new();
    let mut fits: HashMap<String, FitResult> = HashMap::new();
    for record in journal::read_records(&journal::journal_path(dir)) {
        // A *retryable* failure is not reused. The row says the run failed, not
        // that the candidate is bad — `install_on_fit_pool` returns `Err` when
        // the machine is briefly out of threads — and carrying that forward
        // would have one bad minute permanently mark a fittable model as
        // unfittable in every later resume. A model that does not compile is
        // kept, because it will not compile next time either.
        //
        // Filtered *before* the dedup below, or a discarded row would consume
        // the hash and hide the successful refit appended after it.
        if record.error.is_some() && record.retryable {
            continue;
        }
        // A hash appearing twice — two runs over the same directory — keeps the
        // first row, so a resume is not sensitive to the order of the log.
        if !seen.insert(record.hash.clone()) {
            continue;
        }
        if record.has_fit && wanted.contains(record.hash.as_str()) {
            match journal::load_fit(dir, &record.hash) {
                Some(fit) => {
                    fits.insert(record.hash.clone(), fit);
                }
                None => continue,
            }
        }
        kept.push(record);
    }
    Ok((kept, fits))
}

/// Compile one candidate against the data and fit it.
///
/// The population is cloned per candidate **only when binding actually mutates
/// it**: `theta NAME[COL]` synthesizes a per-record level-index column (#1064),
/// and the binder that does it takes `&mut Population`, so a shared mutable
/// population across concurrent candidates would be a data race by
/// construction. But a model with no level block is left untouched by that
/// binder — it early-returns on the same emptiness test as the `Cow` below —
/// and `bind_covariate_stats` only ever reads. Cloning unconditionally put one
/// copy of the dataset per in-flight candidate on top of the one `fit()` may
/// make for itself (`api/fit.rs` is `Cow` for the same reason), so a 16-wide
/// plan held up to 32 copies of data nothing was going to modify.
fn compile_and_fit(
    candidate: &Candidate, data: &Population, options: &RunOptions, threads_per_fit: usize,
    cancel: &Option<CancelFlag>,
) -> Result<FitResult, CandidateError> {
    // Compilation and binding are properties of the candidate and this run's
    // data, both of which the resume manifest pins — so they fail the same way
    // every time and a resumed run can trust the row rather than re-deriving
    // it. Everything below `fit()` is classified the other way; see
    // [`CandidateError`].
    let text = candidate.model.render();
    let mut parsed = parse_full_model(&text).map_err(|e| {
        CandidateError::model(format!("candidate `{}` does not compile: {e}", candidate.id))
    })?;
    let mut population = Cow::Borrowed(data);
    if !parsed.model.theta_blocks().level_blocks().is_empty() {
        bind_theta_levels(&mut parsed, &text, population.to_mut())
            .map_err(|e| CandidateError::model(e.to_string()))?;
    }
    ferx_core::api::bind_covariate_stats(&mut parsed, &text, &population)
        .map_err(|e| CandidateError::model(e.to_string()))?;

    // The caller's settings replace the file's wholesale when given; the four
    // overrides below are the runner's own and always win.
    //
    // No model stamps: `fit` reads `gradient` (#1613) and `bloq_method` (#1824) from the
    // options per call. Replacing the file's settings wholesale includes `bloq_method`, so a
    // caller's options that set none mean the default `drop` — not the candidate file's key,
    // which the parser also left on the model.
    let base = match options.fit_options.clone() {
        Some(mut given) => {
            given.bloq_method = Some(given.bloq_method.unwrap_or(BloqMethod::Drop));
            given
        }
        None => parsed.fit_options.clone(),
    };

    let init_params = parsed.model.default_params.clone();
    let mut fit_options = base.quiet();
    fit_options.n_starts = effective_starts(candidate, options);
    fit_options.threads = Some(threads_per_fit);
    fit_options.cancel = cancel.clone();

    // Retryable, because the thing `fit()` most plausibly fails on here is the
    // machine rather than the model: `install_on_fit_pool` returns `Err` when a
    // pool cannot be built, and the model-shaped bad outcome — a fit that
    // finishes without converging — is an `Ok` judged by the strictness gate,
    // not an error at all.
    fit(&parsed.model, &population, &init_params, &fit_options)
        .map_err(|e| CandidateError::environment(e.to_string()))
}

#[cfg(test)]
#[path = "runner_tests.rs"]
mod tests;
