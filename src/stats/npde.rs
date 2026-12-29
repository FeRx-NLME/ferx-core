//! Simulation-based goodness-of-fit diagnostics: NPDE and NPD.
//!
//! Unlike CWRES — which linearises the model around the conditional mode and so
//! inherits the bias of a first-order approximation — NPDE and NPD are built
//! entirely from Monte-Carlo simulation under the fitted population model. They
//! are therefore robust to model nonlinearity and to non-Gaussian random
//! effects (Brendel et al. 2006; Comets et al. 2008, the `npde` R package).
//!
//! For each observation `y_ij` we simulate `K` replicates under the fitted
//! `θ/Ω/Σ` (sampling `η ~ N(0, Ω)` and residual `ε`), evaluated at the subject's
//! own observation design:
//!
//! - **NPD** (no decorrelation): `pd_ij = F̂_sim(y_ij)` is the empirical CDF of
//!   the simulated values at observation `ij`; `npd_ij = Φ⁻¹(pd_ij)`.
//! - **NPDE** (decorrelated): within each subject, the observed and simulated
//!   vectors are decorrelated with the empirical mean and Cholesky factor of the
//!   simulated covariance (the Brendel/Comets procedure) *before* the empirical
//!   CDF and inverse-normal transform.
//!
//! - **EPRED / PWRES** (#2871), from the same replicates at no extra cost: `EPRED`
//!   is the per-observation replicate mean (NONMEM's Monte-Carlo `EPRED`), and
//!   `PWRES = Σ_sim^(-1/2) (y − EPRED)` (Monolix `PWRES`, NONMEM `EWRES`) is the
//!   simulation-based analogue of CWRES. PWRES decorrelates with the **symmetric**
//!   inverse square root, NONMEM's default for every weighted residual, while NPDE
//!   keeps the Cholesky factor; the two conventions are independent choices. PWRES
//!   uses only the first two moments, so it is N(0, 1) under the true model only
//!   when `y`'s marginal is Gaussian.
//!
//! Empirical-CDF probabilities that land at 0 or 1 are clamped to
//! `[1/(2K), 1 − 1/(2K)]` before `Φ⁻¹`, per the `npde`-package convention, so the
//! transformed scores stay finite.
//!
//! ## Censored / degenerate observations
//!
//! Observations censored **for this fit** — `CENS != 0` *and*
//! `bloq_method = m3`, the [`BloqMethod::is_censored_row`] predicate the
//! likelihood itself uses — are emitted as `NaN`, mirroring the IWRES/CWRES
//! convention (see `compute_subject_results`): their `DV` carries the LLOQ under
//! M3, not a real measurement, so an empirical-CDF score would be meaningless.
//! NPD is masked per row; for NPDE the entire subject is `NaN` when it has any
//! such row, because the within-subject decorrelation would otherwise mix the
//! LLOQ value into the *un*censored rows' scores. Under the default
//! `bloq_method = drop` a flagged row was fitted as an ordinary observation at
//! its `DV`, so it is scored as one and does not void its subject's NPDE
//! (#1499). M3/BLQ needs the predictive-CDF variant and is out of scope here
//! (issue #260; imputation is #3575); [`compute_npde_npd_diag`] counts the subjects
//! it blanks in `W_NPDE_CENSORED_SUBJECTS` (#3573).
//!
//! NPDE also requires `K > n_obs` replicates per subject for a full-rank
//! simulated covariance; with too few replicates the covariance is singular and
//! NPDE is `NaN` (NPD is still computed), counted in `W_NPDE_RANK_DEFICIENT`.
//!
//! ## Inter-occasion variability (IOV)
//!
//! For an IOV (`kappa`) model the reference distribution draws one independent
//! `κ ~ N(0, Ω_IOV)` **per occasion** and routes the replicate through
//! [`crate::pk::predict_iov`], mirroring what `simulate()` does (#723 / #734).
//! Holding every κ at zero — the pre-#734 behaviour — left the reference
//! distribution without its inter-occasion component, so the scores came out
//! over-dispersed (the diagnostic understated its own spread) for exactly the
//! models IOV was declared on. Non-IOV models keep the unchanged fast path and
//! draw no extra randoms, so their scores are byte-identical.
//!
//! The occasion groups come from the population's occasion labels. A model whose
//! occasions are derived by `iov_occasion = dose | time(...)` rather than read from
//! an `iov_column` has none in the data, so a post-hoc caller passes that rule
//! (`FitResult::iov_occasion`) and the labels are derived here, as `fit()` derives
//! them (#1980). A subject still carrying no label is scored at κ = 0, which
//! [`compute_npde_npd_diag`] reports as `W_IOV_NO_OCCASIONS`.
#[allow(unused_imports)]
use ferx_model::internal::*;

use crate::propensity_match::MatchMethod;
use crate::stats::special::normal_inv_cdf;
use crate::types::{BloqMethod, CompiledModel, IovOccasionRule, ModelParameters, Population};
use ferx_model::dist::{Distribution, StandardNormal};
use nalgebra::{DMatrix, DVector};
use rand::SeedableRng;

#[cfg(feature = "survival")]
pub use super::npde_tte::{compute_tte_npde, compute_tte_npde_for_fit, TteNpde};

/// Seed used when the caller leaves `npde_seed` unset, so the diagnostic is
/// reproducible across invocations.
const DEFAULT_NPDE_SEED: u64 = 42;

/// The seed actually used given the optional `[fit_options] npde_seed` override:
/// the explicit value when set, otherwise the built-in default. Recording this
/// resolved value (rather than the `Option`) is what lets a run be reproduced
/// from the fit output alone.
pub fn effective_seed(seed: Option<u64>) -> u64 {
    seed.unwrap_or(DEFAULT_NPDE_SEED)
}

/// Per-subject NPDE/NPD vectors, each parallel to the subject's observation list.
#[derive(Debug, Clone)]
pub struct SubjectNpde {
    /// Normalized prediction discrepancies (no decorrelation). `NaN` on censored
    /// observations.
    pub npd: Vec<f64>,
    /// Normalized prediction distribution errors (decorrelated within subject).
    /// `NaN` for the whole subject when the simulated covariance is rank-deficient
    /// (`K <= n_obs`) or when the subject has any censored observation; `npd` is
    /// still finite on the uncensored rows there.
    pub npde: Vec<f64>,
    /// Monte-Carlo expected prediction `E_sim[y]`: the per-observation mean of the
    /// simulated replicates, NONMEM's `$TABLE EPRED`. Finite on censored rows and
    /// whatever the replicate count — it scores nothing — and `NaN` only on a row
    /// whose replicates are not all finite.
    pub epred: Vec<f64>,
    /// Monte-Carlo population-weighted residual `Σ_sim^(-1/2) (y − E_sim[y])`
    /// (Monolix `PWRES`, NONMEM `EWRES`), decorrelated with the **symmetric**
    /// inverse square root of the simulated covariance, NONMEM's default. `NaN`
    /// exactly where `npde` is.
    pub pwres: Vec<f64>,
}

/// Compute NPDE and NPD for every subject by Monte-Carlo simulation under the
/// fitted parameters `params`. `nsim` is the number of replicates per subject
/// (`K`); `seed` makes the draw reproducible.
///
/// Subjects are simulated in parallel, each with its own RNG seeded from
/// `stream_seed(seed, &[subject_index])` (a hash: consecutive seeds share no stream, #3021), so the result is independent of the rayon schedule
/// and reproducible for a fixed `seed`.
///
/// For an IOV model the reference distribution draws one independent occasion
/// `κ ~ N(0, Ω_IOV)` per occasion group (#734). That needs `params.omega_iov`,
/// which every fitted or parsed `ModelParameters` of a `kappa` model carries; a
/// caller that *rebuilds* the parameters and drops it (the #1019 failure mode on
/// the R bridge) gets the κ = 0 reference instead of a panic — a post-fit
/// diagnostic is the wrong place to abort a completed fit. Use
/// `fitted_params_from_result` to keep the IOV block.
///
/// # Errors
///
/// A categorical covariate value outside its `[covariate_model]` relation's levels
/// (#1740) is an `Err` carrying `E_COV_LEVEL_UNKNOWN`'s message: the simulated
/// reference distribution would score it as the reference level. Reached from
/// `fit()`'s post-fit step this cannot fire, since the fit already refused it. A θ
/// whose length is not the model's is `E_THETA_LENGTH`'s message (#1615). A
/// `theta NAME[...]` block never bound is `E_THETA_LEVELS_UNBOUND`'s; a bound one on a
/// population never bound for it, or bound for only some of its subjects, is
/// `E_THETA_LEVELS_DATA_UNBOUND`'s (#1647, #1762); one bound for other levels is
/// `E_THETA_LEVELS_DATA_MISMATCH`'s (#1762). A covariate the data lacks is
/// `E_MISSING_COVARIATE`'s (#1763).
/// An Ω or σ whose dimension is not the model's, or an Ω_IOV of the wrong
/// dimension or on a model with no κ, is `E_PARAM_SHAPE`'s (#1764); an absent
/// Ω_IOV is the κ = 0 fallback above. `nsim = 0` is `E_NPDE_INPUT` (#3573): with no
/// replicate there is no reference distribution, and every score would be `NaN`.
///
/// # Occasions
///
/// `iov_occasion` is the model-side IOV occasion rule the fit ran under
/// (`FitResult::iov_occasion`, or the model file's `[fit_options] iov_occasion`).
/// For a `kappa` model, `Some(dose | time(...))` derives the occasion labels on a
/// copy of `population` before the κ draw, as `fit()` does (#1980); without it a
/// population read with no `iov_column` has no labels and its reference is built
/// at κ = 0. `None`, `Some(Column)` or a model with no κ uses the population's
/// labels as given. [`compute_npde_npd_diag`] also reports the subjects left
/// without a label.
///
/// # Propensity-score matching
///
/// `match_method = Some(m)` matches the reference η to the subjects' posthoc η, as
/// `SimulateOptions::match_method` does for a VPC (#396, #3388), for adaptively dosed
/// data whose design carries η. The posthoc η come from one MAP pass at `params`, the
/// pass the matched simulation runs; per replicate, one η per subject is drawn from
/// N(0, Ω) on that replicate's own stream and assigned by `m` under the Ω Mahalanobis
/// metric. Only η is matched: κ and ε are drawn as without matching, from the
/// subject's stream. A FREM model is matched on its whole η, covariate η included.
/// `None` is the unmatched reference, unchanged. Matching is refused with
/// `E_PROPENSITY_INPUT` on a `[mixture]` model, an empty population, a subject with no
/// observations or a non-finite `DV`; a non-finite posthoc η is an uncoded `Err`.
pub fn compute_npde_npd(
    model: &CompiledModel, population: &Population, params: &ModelParameters, nsim: usize,
    seed: Option<u64>, iov_occasion: Option<&IovOccasionRule>, match_method: Option<MatchMethod>,
) -> Result<Vec<SubjectNpde>, crate::diagnostics::EngineError> {
    compute_npde_npd_diag(model, population, params, nsim, seed, iov_occasion, match_method)
        .map(|(scores, _warnings)| scores)
}

/// [`compute_npde_npd`], plus its non-fatal warnings:
///
/// - `W_IOV_NO_OCCASIONS`: a `kappa` model handed subjects that carry no occasion
///   label once `iov_occasion` is applied, whose reference distribution was then
///   simulated at κ = 0, without its inter-occasion component (#1980).
/// - `W_SIMULATED_FLIP_FLOP`: on a transit / inverse-Gaussian closed form with no ODE
///   twin, some reference replicates were drawn at an η inside the flip-flop regime,
///   where the closed form clamps the dose-driven concentration to zero, so the reference
///   those subjects are scored against carries undosed profiles (#1928). One count per
///   call, of the replicates dosed before one of their observations.
/// - `W_NPDE_CENSORED_SUBJECTS`: some subjects have a row censored under
///   `bloq_method = m3`, so their NPDE and PWRES are `NaN` on every row (#3573).
/// - `W_NPDE_RANK_DEFICIENT`: some subjects without a censored row have at least `nsim`
///   observations, so their replicate covariance is singular and their NPDE and PWRES
///   are `NaN` on every row (#3573).
///
/// # Errors
///
/// As [`compute_npde_npd`].
pub fn compute_npde_npd_diag(
    model: &CompiledModel, population: &Population, params: &ModelParameters, nsim: usize,
    seed: Option<u64>, iov_occasion: Option<&IovOccasionRule>, match_method: Option<MatchMethod>,
) -> Result<(Vec<SubjectNpde>, Vec<String>), crate::diagnostics::EngineError> {
    if nsim == 0 {
        return Err(crate::entry_refusals::npde_input(
            "compute_npde_npd: `nsim` must be at least 1.",
        ));
    }
    // A model-side occasion rule's labels first (#1980), so the checks and the κ draw
    // below see them: `fit()` derives them on its own copy (`fitted_population`), and a
    // post-hoc caller re-reading the data has none.
    let derived = crate::api::with_derived_occasions(model, population, iov_occasion);
    let population: &Population = &derived;
    let mut warnings: Vec<String> = crate::api::no_occasion_warning(
        params.omega_iov.is_some(),
        population,
        "their NPDE/NPD reference distribution was simulated",
        "Label the occasions in the data (`iov_column` in [fit_options]), or pass the \
         model's `iov_occasion = dose | time(...)` rule to `compute_npde_npd` \
         (`FitResult::iov_occasion`).",
    )
    .into_iter()
    .collect();
    crate::diagnostics::first_error(&crate::model_checks::check_covariate_levels(
        model, population,
    ))?;
    // Nested levels (#1082 PR4): the κ draw groups records by their level labels, so a
    // record with none is refused as `simulate()` refuses it (review r1 #1), and a
    // derived occasion rule, which would regroup the levels, as `fit()` refuses it.
    crate::diagnostics::first_error(&crate::model_checks::check_level_labels(model, population))?;
    if let Some(levels) = model.nested_levels() {
        if iov_occasion.is_some_and(|r| *r != IovOccasionRule::Column) {
            return Err(crate::entry_refusals::level_mixed_with_iov_rule(&levels.levels[0].name));
        }
    }
    // An unbound level block gathers `NaN` on every record (#1763); before the θ length,
    // whose count is not yet the bound model's, as `predict_diag` orders them.
    crate::api::unbound_level_refusal(model, "compute_npde_npd")?;
    // θ against the model's layout (#1615): the reference distribution is simulated
    // from it, and a θ read past its end is `0.0`.
    crate::api::check_theta_length(model, &params.theta)?;
    // …and Ω / σ / Ω_IOV (#1764): a mis-sized block panicked in the draw; and the σ
    // correlations (#1838), whose index past σ scored every npd `NaN`. An absent
    // Ω_IOV is not checked: it falls back to κ = 0, as documented above.
    let [omega, sigma, omega_iov, correlations] = crate::api::ParamBlock::all_of(params);
    let blocks = if params.omega_iov.is_some() {
        vec![omega, sigma, omega_iov, correlations]
    } else {
        vec![omega, sigma, correlations]
    };
    crate::api::check_param_shape(model, &blocks)?;
    if let Some(omega_iov) = &params.omega_iov {
        crate::stats::nested_levels::check_cross_level_omega_iov(model, &omega_iov.matrix)?;
    }
    // A bound level block on a population never bound for it gathers `NaN` on every
    // record, and every npd came back `NaN` with `Ok` (#1647); one bound for other levels
    // read the wrong level's θ (#1762).
    crate::diagnostics::first_error(&crate::model_checks::check_level_index_columns(
        model,
        population,
        crate::model_checks::LevelDataEntry::Run,
    ))?;
    // A covariate the data lacks reads as 0.0 in the simulated reference (#1763).
    crate::diagnostics::first_error(&crate::api::check_covariates(model, population))?;
    // The caller's population as given: a `correlation` line's blocks are read off its
    // `by` columns here, once, as `simulate()` does (#1081 review r2). `fit()`'s post-fit
    // step passes a prepared population, which is borrowed unchanged.
    let with_blocks = crate::stats::residual_error::with_residual_blocks(model, population);
    let population: &Population = &with_blocks;
    let base_seed = effective_seed(seed);
    let normal = StandardNormal;
    let n_eta = model.n_eta;

    // A standalone caller (R, a script) is not on a Rayon worker, so this would run on
    // Rayon's global pool at machine width rather than the engine's declared count
    // (#1460); reached from inside `fit()`'s post-fit step it is a no-op.
    let kappa_draws: Vec<crate::stats::nested_levels::KappaDraw> = if model.n_kappa > 0 {
        population
            .subjects
            .iter()
            .map(|s| crate::stats::nested_levels::KappaDraw::of(model, s))
            .collect::<Result<_, _>>()?
    } else {
        Vec::new()
    };
    // Draw from the declared Ω, a zero η / κ exactly 0 (#1605). On a `[mixture]` model
    // each replicate first draws the subject's class, keyed off `base_seed` (#2163), so the
    // reference is the fitted mixture's predictive distribution rather than class 1's.
    let classes = crate::api::SimClasses::new(model, params, base_seed)?;
    // Propensity-score matching (#3388): replicate k's η are drawn as one pool for the
    // whole population and assigned to subjects by their posthoc η, so the draws are
    // made here, per replicate, before the per-subject walk reads them back.
    let matched = match match_method {
        Some(method) => Some(matched_etas(model, population, params, nsim, base_seed, method)?),
        None => None,
    };
    let scores = crate::pool::install_on_engine_pool(|| {
        crate::par::map(population.subjects.len(), |i| {
            let subject = &population.subjects[i];
            let mut rng =
                rand::rngs::StdRng::seed_from_u64(crate::rng::stream_seed(base_seed, &[i as u64]));
            let n_obs = subject.observations.len();

            // sims[(j, k)] — observation j, replicate k. Column-per-replicate
            // layout so the covariance is one D·Dᵀ gemm and decorrelation is one
            // batched triangular solve.
            let mut sims = DMatrix::<f64>::zeros(n_obs, nsim);
            // Custom residual magnitude (#484): η-independent (θ/covariate/TIME
            // only), so build the per-observation multiplier matrix once per class
            // and reuse it across replicates. It can read `MIXNUM`, so each class's
            // is built under that class's guard, on its first replicate (#2163).
            let mut ruv_mult_by_class: Vec<Option<Option<Vec<Vec<f64>>>>> =
                vec![None; classes.n_classes()];
            let draw_correlations = crate::api::draw_correlations(model, params);
            let correlated_draw = draw_correlations.is_dense()
                && n_obs > 0
                && !subject.fremtype.iter().any(|&ft| ft > 0);
            // IOV (#734): the per-occasion κ draw needs the subject's occasion
            // groups in the exact order `predict_iov` indexes its `kappas`
            // argument by. A function of the subject alone, so this side builds
            // it once instead of once per replicate. `predict_iov` still builds
            // its own copy (plus the `occ_to_k` map) on every call — the group
            // walk is not part of its signature — so the reference costs two
            // builds per replicate, not one; only the second is hoistable from
            // here. Worth plumbing through only if the walk ever shows up in a
            // profile, since the estimation hot path pays the same duplicate.
            // Empty when the subject carries no occasion labels, in which case
            // `predict_iov` falls back to κ = 0 (matching the fit-time
            // no-occasion diagnostic).
            //
            // Under nested levels (#1082 PR4) a κ is drawn once per group of its own
            // level, as `simulate()` draws it: both go through `KappaDraw`, built
            // per subject before the parallel walk so a nested subject without its
            // cells is an `Err` (review r1 #1 on #1082 PR4).
            let iov: Option<(&crate::types::OmegaMatrix, &crate::stats::nested_levels::KappaDraw)> =
                params
                    .omega_iov
                    .as_ref()
                    .filter(|_| model.n_kappa > 0)
                    .map(|om| (om, &kappa_draws[i]));
            let kappa_factor =
                iov.map(|(om, _)| crate::stats::nested_levels::KappaDraw::factor(model, om));
            // #1928: this loop draws its own η rather than going through
            // `simulate_inner_with_draw`, so it counts its own flip-flop crossers — on a
            // twin-less transit / IG closed form a replicate whose η leaves the domain
            // enters the reference as an undosed profile, silently. One tally per
            // subject (the walk is parallel), folded below.
            let mut flip_flop = crate::api::SimulatedFlipFlopTally::default();
            for k in 0..nsim {
                // The replicate's class: its `MIXNUM`, Ω and Σ (θ and the residual
                // correlations are every class's, so `draw_correlations` above
                // stands), and its residual magnitude, built under its guard.
                let class = classes.enter(subject, 1, k + 1);
                let params = class.params;
                let ruv_mult = ruv_mult_by_class[class.index]
                    .get_or_insert_with(|| model.ruv_obs_mult(subject, &params.theta));
                // Draw η from the model's prior, or use the replicate's matched draw
                // (no draw from the subject's stream then); pad zero kappas for IOV.
                let mut eta_slice = match &matched {
                    Some(etas) => etas[k][i].as_slice().to_vec(),
                    None => crate::stats::eta_density::draw_eta_latents(
                        model,
                        params,
                        class.eta_factor,
                        normal,
                        &mut rng,
                    ),
                };
                eta_slice.resize(n_eta + model.n_kappa, 0.0);
                flip_flop.observe(model, subject, &params.theta, &eta_slice);

                // IOV models (#734): κ from the model's prior per occasion or level group
                // through the occasion-aware `predict_iov`, mirroring
                // `simulate()`'s `emit_subject_rows` (#723). Holding κ at zero
                // would leave the reference distribution without its
                // inter-occasion component and over-disperse every score.
                // Non-IOV models take the TV-covariate-aware dispatcher
                // unchanged — matching simulate()/predict() (#506): a per-event
                // covariate snapshot must drive NPDE IPREDs, not the
                // baseline-only `pk_param_fn(subject.covariates)` — and draw no
                // extra randoms, so their sims are byte-identical.
                let ipreds = match &iov {
                    Some((_, kappa_draw)) => {
                        let kappa_factor =
                            kappa_factor.as_ref().expect("kappa_factor is Some whenever iov is");
                        let kappas = kappa_draw.draw_effects(
                            model,
                            params,
                            kappa_factor,
                            normal,
                            &mut rng,
                            None,
                        );
                        crate::pk::predict_iov(
                            model,
                            subject,
                            &params.theta,
                            &eta_slice[..n_eta],
                            &kappas,
                        )
                    }
                    None => crate::pk::compute_predictions_with_tv(
                        model,
                        subject,
                        &params.theta,
                        &eta_slice,
                    ),
                };

                // IIV on residual error (#409): the simulated eta draw includes
                // the residual-error eta, so scale the residual variance by
                // exp(2·η_ruv) — i.e. simulate `Y = IPRED + EPS·EXP(η_ruv)`.
                let ruv_scale = model.residual_var_scale(&eta_slice);
                // `block_sigma` (#1733): draw through `simulate()`'s own
                // correlated draw, at the parameter set's ρ. Paired rows
                // (cross-endpoint `L2` / same time) need the dense `R`; a
                // per-row draw would score them as independent, and reading
                // the model's ρ would score a fitted model at its declaration.
                // Same gate as `simulate()`: FREM covariate rows sit outside
                // `R`, so such a subject keeps the per-row draw.
                if correlated_draw {
                    let eps = crate::api::correlated_residual_draw(
                        model,
                        subject,
                        &params.sigma.values,
                        draw_correlations,
                        &ipreds,
                        ruv_scale,
                        ruv_mult.as_deref(),
                        normal,
                        &mut rng,
                    );
                    for (j, &ip) in ipreds.iter().enumerate() {
                        sims[(j, k)] = ip + eps[j];
                    }
                } else {
                    for (j, &ip) in ipreds.iter().enumerate() {
                        let var = model.sim_residual_variance(
                            subject,
                            j,
                            ip,
                            &params.sigma.values,
                            draw_correlations.pairs,
                            ruv_scale,
                            ruv_mult.as_ref().map(|m| m[j].as_slice()),
                        );
                        let eps: f64 = normal.sample(&mut rng);
                        sims[(j, k)] = ip + var.sqrt() * eps;
                    }
                }
            }

            // Read once, on this worker: the `bloq_method` override is per thread, and the
            // census below must see the value the scores were blanked under (#3573).
            let bloq = model.bloq_in_force();
            let npd = npd_scores(&subject.observations, &subject.cens, &sims, bloq);
            let Decorrelated { npde, pwres } =
                npde_scores(&subject.observations, &subject.cens, &sims, bloq);
            let epred = epred(&sims);
            // The replicate count `npde_scores` blanked by, so the census cannot drift from it.
            let voided = voided_reason(n_obs, &subject.cens, sims.ncols(), bloq);
            (SubjectNpde { npd, npde, epred, pwres }, flip_flop, (n_obs, voided))
        })
    });
    let mut flip_flop = crate::api::SimulatedFlipFlopTally::default();
    let mut census = Vec::with_capacity(scores.len());
    let scores: Vec<SubjectNpde> = scores
        .into_iter()
        .map(|(score, tally, subject)| {
            flip_flop.absorb(tally);
            census.push(subject);
            score
        })
        .collect();
    warnings.extend(flip_flop.npde_reference_warning(model));
    warnings.extend(voided_subject_warnings(&census, nsim));
    Ok((scores, warnings))
}

/// Why [`npde_scores`] left a subject with observations no NPDE or PWRES, for the two
/// reasons a user can act on (#3573). The non-PD-after-jitter case has no remedy and is
/// not counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Voided {
    /// A row censored for this fit (`CENS != 0` under `bloq_method = m3`).
    Censored,
    /// No censored row, but `nsim <= n_obs`: a singular replicate covariance.
    TooFewReplicates,
}

/// The [`Voided`] reason of a subject with `n_obs` observations, read with the same two
/// predicates [`npde_scores`] blanks it by. A censored subject is `Censored` whatever its
/// replicate count, since more replicates would not give it an NPDE. `None` when it
/// keeps its NPDE or has no observations. `nsim = 0` never reaches it:
/// [`compute_npde_npd_diag`] refuses it first.
fn voided_reason(n_obs: usize, cens: &[i8], nsim: usize, bloq: BloqMethod) -> Option<Voided> {
    if n_obs == 0 {
        None
    } else if bloq.has_censored_row(cens) {
        Some(Voided::Censored)
    } else if too_few_replicates(nsim, n_obs) {
        Some(Voided::TooFewReplicates)
    } else {
        None
    }
}

/// `K <= n_obs`: too few replicates for a full-rank within-subject covariance. Shared by
/// [`npde_scores`] and [`voided_reason`], so the count is of the subjects actually blanked.
fn too_few_replicates(nsim: usize, n_obs: usize) -> bool {
    nsim <= n_obs
}

/// `W_NPDE_CENSORED_SUBJECTS` then `W_NPDE_RANK_DEFICIENT`, each only when at least one
/// subject has that [`Voided`] reason. `census` has one `(n_obs, reason)` per subject of
/// the population the scores were computed on.
fn voided_subject_warnings(census: &[(usize, Option<Voided>)], nsim: usize) -> Vec<String> {
    let n_subjects = census.len();
    let n_obs: usize = census.iter().map(|(n, _)| n).sum();
    let mut warnings = Vec::new();
    for reason in [Voided::Censored, Voided::TooFewReplicates] {
        let hit: Vec<usize> =
            census.iter().filter(|(_, r)| *r == Some(reason)).map(|(n, _)| *n).collect();
        if hit.is_empty() {
            continue;
        }
        let held: usize = hit.iter().sum();
        let counts = format!(
            "NPDE and PWRES are blank (NaN) on every row of {k} of {n_subjects} subjects, \
             which hold {held} of {n_obs} observations ({share}).",
            k = hit.len(),
            share = share(held, n_obs),
        );
        warnings.push(match reason {
            Voided::Censored => format!(
                "W_NPDE_CENSORED_SUBJECTS: {counts} Each has a row censored under \
                 `bloq_method = m3` (`CENS != 0`), and the within-subject decorrelation \
                 cannot use a censored value. Their NPD stays on their uncensored rows and \
                 their EPRED on every row. Imputing the censored rows, so that these \
                 subjects get an NPDE, is planned for 0.6.0 (#3575)."
            ),
            Voided::TooFewReplicates => format!(
                "W_NPDE_RANK_DEFICIENT: {counts} Each has at least as many observations as \
                 there are NPDE replicates ({nsim}), so the replicates' within-subject \
                 covariance is singular. Their NPD and EPRED are still reported. Raise the \
                 number of replicates (`npde_nsim` in [fit_options], `nsim` in a post-hoc \
                 call) above {max}.",
                max = hit.iter().max().copied().unwrap_or(0),
            ),
        });
    }
    warnings
}

/// `part` of `whole` as a percentage with one decimal, never rounded to `0.0%` or
/// `100.0%` when it is neither: `<0.1%` and `>99.9%` there, `100%` when `part = whole`.
fn share(part: usize, whole: usize) -> String {
    if part == whole {
        return "100%".to_string();
    }
    let pct = 100.0 * part as f64 / whole as f64;
    if pct < 0.05 {
        "<0.1%".to_string()
    } else if pct >= 99.95 {
        ">99.9%".to_string()
    } else {
        format!("{pct:.1}%")
    }
}

/// The propensity-matched η of every replicate (#3388), `etas[k][i]` for replicate `k`
/// and subject `i`: the subjects' posthoc η from one MAP pass
/// (`crate::api::propensity_fitted_etas`, the pass `simulate_with_options` matches
/// on), then per replicate a pool drawn and assigned by
/// `crate::propensity_match::draw_matched_etas`. Replicate `k`'s pool comes from
/// `crate::propensity_match::pool_rng(base_seed, k)`, apart from the subjects' `[i]`
/// streams, so the replicates are assigned in parallel and reproducibly, and the matched
/// `simulate_with_options` at the same seed draws the same η per subject and replicate.
fn matched_etas(
    model: &CompiledModel, population: &Population, params: &ModelParameters, nsim: usize,
    base_seed: u64, method: MatchMethod,
) -> Result<Vec<Vec<DVector<f64>>>, crate::diagnostics::EngineError> {
    // The MAP pass scores the event records too, so records that count a hazard more than once
    // would move the matched η (#3797).
    #[cfg(feature = "survival")]
    crate::diagnostics::first_error(&crate::model_checks::check_tte_records(model, population))?;
    let fitted = crate::api::propensity_fitted_etas(model, population, params, "Score the NPDE")?;
    let crate::api::SimClasses::Single { eta_factor, .. } =
        crate::api::SimClasses::new(model, params, base_seed)?
    else {
        unreachable!("propensity matching is refused on a [mixture] model")
    };
    Ok(crate::pool::install_on_engine_pool(|| {
        crate::par::map(nsim, |k| {
            crate::propensity_match::draw_matched_etas(
                &mut crate::propensity_match::pool_rng(base_seed, k),
                &eta_factor,
                &fitted,
                &params.omega.inv,
                method,
                |eta, rng| {
                    crate::stats::eta_density::redraw_latents(
                        &model.eta_densities,
                        &params.omega.matrix,
                        &params.theta,
                        eta,
                        rng,
                    )
                },
            )
        })
    }))
}

/// Per-observation empirical-CDF normal scores, without decorrelation. Rows
/// censored *for this fit* (`CENS != 0` under `bloq_method = m3` only, see
/// [`BloqMethod::is_censored_row`]) and rows with a non-finite observed value
/// yield `NaN`. Under `drop` a flagged row was fitted as an ordinary observation
/// and is scored like one (#1499).
fn npd_scores(
    observed: &[f64], cens: &[i8], sims: &DMatrix<f64>, bloq_method: BloqMethod,
) -> Vec<f64> {
    (0..observed.len())
        .map(|j| {
            if bloq_method.is_censored_row(cens.get(j).copied().unwrap_or(0)) {
                return f64::NAN;
            }
            empirical_score(observed[j], sims.row(j).iter().copied())
        })
        .collect()
}

/// The decorrelated half of the per-subject scores: NPDE and PWRES share one
/// empirical mean and covariance, and differ in the factor each decorrelates
/// with and in what is done with the decorrelated vector.
#[derive(Debug, Clone, PartialEq)]
struct Decorrelated {
    /// Cholesky-decorrelated, then ranked against the decorrelated replicates.
    npde: Vec<f64>,
    /// Symmetric-root-decorrelated residual `Σ_sim^(-1/2) (y − E_sim[y])`, not
    /// ranked.
    pwres: Vec<f64>,
}

impl Decorrelated {
    fn nan(n: usize) -> Self {
        Self { npde: vec![f64::NAN; n], pwres: vec![f64::NAN; n] }
    }
}

/// Per-observation empirical mean of the simulated replicates — the `EPRED`
/// column (NONMEM's Monte-Carlo `EPRED`, not the FOCE `f0`). A row with any
/// non-finite replicate is `NaN`, as its covariance would be.
///
/// Emitted for every row, censored or not, and whatever `K`: like `PRED` it is a
/// prediction rather than a score of the observed value, so neither the LLOQ an
/// M3 row carries nor a rank-deficient covariance touches it.
fn epred(sims: &DMatrix<f64>) -> Vec<f64> {
    let k = sims.ncols();
    if k == 0 {
        return vec![f64::NAN; sims.nrows()];
    }
    sims.row_iter().map(|r| r.sum() / k as f64).collect()
}

/// Per-observation scores after decorrelating the observed and simulated vectors
/// with the empirical mean and covariance of the simulations:
///
/// - **NPDE**: decorrelated with the **Cholesky** factor `L` (`w = L⁻¹ (x − mean)`,
///   the Brendel/Comets and `npde`-package convention, NONMEM's under `WRESCHOL`),
///   then the empirical-CDF normal score of the observed `w` against the
///   replicates'.
/// - **PWRES / EWRES**: decorrelated with the **symmetric** inverse square root
///   `Σ^(-1/2) = V Λ^(-1/2) Vᵀ`, NONMEM's default for every weighted residual
///   (`CWRES` and `EWRES` alike, #1182). Not ranked: linear in `y`, so it keeps
///   the magnitude an NPDE saturates at `Φ⁻¹(1/(2K))`.
///
/// The two factors give the same per-subject norm (`‖L⁻¹r‖ = ‖Σ^(-1/2)r‖ =
/// √(rᵀΣ⁻¹r)`) and different per-observation values whenever the observations
/// are correlated, so the choice is a convention and is made independently for
/// each column.
///
/// Both are all-`NaN` when the covariance is rank-deficient (`K <= n_obs`), when
/// it stays non-PD after jitter, or when the subject has an observation censored
/// *for this fit* (decorrelation would mix the LLOQ into the uncensored rows).
/// Under `bloq_method = drop` a `CENS != 0` row is not censored for the fit, so it
/// neither loses its own score nor voids the subject's (#1499).
fn npde_scores(
    observed: &[f64], cens: &[i8], sims: &DMatrix<f64>, bloq_method: BloqMethod,
) -> Decorrelated {
    let n = observed.len();
    let k = sims.ncols();
    if n == 0 {
        return Decorrelated::nan(0);
    }
    // Need K > n_obs for a full-rank empirical covariance; censoring invalidates
    // the within-subject decorrelation entirely.
    if too_few_replicates(k, n) || bloq_method.has_censored_row(cens) {
        return Decorrelated::nan(n);
    }

    // Empirical mean (per observation = per row): the EPRED the residual is
    // centred on.
    let mean: DVector<f64> = sims.column_sum() / k as f64;

    // Centered replicates and the empirical covariance via a single gemm:
    // cov = C·Cᵀ / (K-1), where C is the column-centered n×K matrix. The K vs K-1
    // divisor only scales the decorrelation matrix uniformly, which leaves the
    // within-dimension ranking — and hence the NPDE — unchanged; it scales PWRES
    // by `√((K−1)/K)`, a 2.5e-4 relative shift at K = 2000.
    let mut centered = sims.clone();
    for mut col in centered.column_iter_mut() {
        col -= &mean;
    }
    let mut cov = &centered * centered.transpose() / (k - 1) as f64;

    // Cholesky L of the covariance; retry once with a small diagonal jitter if it
    // is only numerically (not structurally — K > n is guaranteed above) non-PD.
    // The jitter, when taken, stays in `cov` so both factors decorrelate the same
    // matrix.
    let chol = match nalgebra::Cholesky::new(cov.clone()) {
        Some(c) => Some(c),
        None => {
            let mean_diag = (0..n).map(|j| cov[(j, j)]).sum::<f64>() / n as f64;
            let jitter = if mean_diag > 0.0 { mean_diag * 1e-6 } else { 1e-12 };
            for j in 0..n {
                cov[(j, j)] += jitter;
            }
            nalgebra::Cholesky::new(cov.clone())
        }
    };
    let l = match chol {
        Some(c) => c.l(),
        None => return Decorrelated::nan(n),
    };

    // Decorrelate via forward substitution: w = L⁻¹ (x − mean). One batched solve
    // for all replicates, one for the observed vector. The Cholesky factor `l` is
    // non-singular (positive diagonal) by construction, so the triangular solve
    // never returns `None`.
    let solve = |b: &DMatrix<f64>| {
        l.solve_lower_triangular(b)
            .expect("Cholesky factor is non-singular, so the triangular solve cannot fail")
    };
    let sims_d = solve(&centered);
    let obs_centered =
        DMatrix::from_iterator(n, 1, observed.iter().zip(mean.iter()).map(|(y, m)| y - m));
    let obs_d = solve(&obs_centered);

    let npde = (0..n).map(|j| empirical_score(obs_d[j], sims_d.row(j).iter().copied())).collect();
    let pwres = symmetric_whiten(cov, &obs_centered);
    Decorrelated { npde, pwres }
}

/// `Σ^(-1/2) r` with the symmetric (eigen) inverse square root
/// `V Λ^(-1/2) Vᵀ`. `cov` has already passed a Cholesky, so it is symmetric
/// positive definite and every eigenvalue is positive up to round-off; one that
/// is not (a covariance Cholesky accepted at the edge of PD) makes the whole
/// vector `NaN` rather than amplifying round-off into the residual. A non-finite
/// residual entry (an observed `NaN`) propagates to every row, as it would
/// through the Cholesky solve.
fn symmetric_whiten(cov: DMatrix<f64>, r: &DMatrix<f64>) -> Vec<f64> {
    let n = r.nrows();
    let eig = nalgebra::SymmetricEigen::new(cov);
    if eig.eigenvalues.iter().any(|&l| !l.is_finite() || l <= 0.0) {
        return vec![f64::NAN; n];
    }
    let v = &eig.eigenvectors;
    // Vᵀ r, scaled by Λ^(-1/2), mapped back by V.
    let mut z = v.transpose() * r;
    for (zi, &li) in z.iter_mut().zip(eig.eigenvalues.iter()) {
        *zi /= li.sqrt();
    }
    (v * z).iter().copied().collect()
}

/// Empirical-CDF normal score of `y` against the simulated values `sims`:
/// `Φ⁻¹` of the clamped proportion of (finite) simulated values below `y`.
/// Returns `NaN` when `y` or all simulated values are non-finite.
fn empirical_score(y: f64, sims: impl Iterator<Item = f64>) -> f64 {
    if !y.is_finite() {
        return f64::NAN;
    }
    let mut n_less = 0usize;
    let mut n_equal = 0usize;
    let mut n_finite = 0usize;
    for v in sims {
        if !v.is_finite() {
            continue;
        }
        n_finite += 1;
        if v < y {
            n_less += 1;
        } else if v == y {
            n_equal += 1;
        }
    }
    if n_finite == 0 {
        return f64::NAN;
    }
    // Mid-rank for exact ties (rare with continuous simulations).
    let pd = (n_less as f64 + 0.5 * n_equal as f64) / n_finite as f64;
    normal_inv_cdf(clamp_prob(pd, n_finite))
}

/// Clamp an empirical-CDF probability away from 0 and 1 to `[1/(2K), 1 − 1/(2K)]`
/// so the inverse-normal transform stays finite (npde-package convention).
pub(super) fn clamp_prob(p: f64, k: usize) -> f64 {
    let lo = 1.0 / (2.0 * k as f64);
    let hi = 1.0 - lo;
    p.clamp(lo, hi)
}

#[cfg(test)]
#[path = "npde_block_sigma_tests.rs"]
mod block_sigma_tests;

#[cfg(test)]
#[path = "npde_pwres_tests.rs"]
mod pwres_tests;

#[cfg(test)]
#[path = "npde_match_tests.rs"]
mod match_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// #1740 T6. `compute_npde_npd` refuses a categorical value outside the
    /// relation's levels — the simulated reference would draw that subject under
    /// the reference level's factor and score its observations against it. The
    /// twin, whose third subject is the reference level 2 instead of 4, runs.
    #[test]
    fn compute_npde_refuses_a_categorical_value_outside_the_levels() {
        let text = "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TVV(40.0, 1.0, 500.0)\n  \
            omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.02\n[individual_parameters]\n  \
            CL = TVCL * exp(ETA_CL)\n  V  = TVV\n[structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\
            [covariates]\n  GRP categorical(levels = [1, 2, 3])\n[covariate_model]\n  \
            CL ~ GRP categorical(ref = 2)\n[error_model]\n  DV ~ proportional(PROP)\n";
        let model = crate::parser::model_parser::parse_full_model(text).expect("parse").model;
        let pop = |grp: [f64; 3]| Population {
            subjects: grp
                .iter()
                .enumerate()
                .map(|(i, g)| crate::types::Subject {
                    id: format!("{}", i + 1),
                    doses: vec![crate::types::DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
                    obs_times: vec![1.0, 6.0],
                    observations: vec![2.0, 1.0],
                    obs_cmts: vec![1, 1],
                    cens: vec![0, 0],
                    covariates: std::collections::HashMap::from([("GRP".to_string(), *g)]),
                    ..Default::default()
                })
                .collect(),
            covariate_names: vec!["GRP".into()],
            dv_column: "DV".into(),
            input_columns: Vec::new(),
            exclusions: None,
            warnings: Vec::new(),
        };
        let params = model.default_params.clone();

        let ok =
            compute_npde_npd(&model, &pop([1.0, 2.0, 2.0]), &params, 200, Some(1740), None, None)
                .expect("listed levels only");
        assert_eq!(ok.len(), 3);
        assert!(ok.iter().all(|s| s.npd.iter().all(|v| v.is_finite())));

        let e =
            compute_npde_npd(&model, &pop([1.0, 2.0, 4.0]), &params, 200, Some(1740), None, None)
                .expect_err("an unlisted level must be refused");
        assert!(e.to_string().contains("`GRP` takes [4.0] in this data"), "{e}");
        // #1746: the refusal carries `ferx check`'s code.
        assert_eq!(e.code(), Some("E_COV_LEVEL_UNKNOWN"), "{e}");
    }

    /// Regression for #506: NPDE/NPD must simulate against the time-varying
    /// covariate snapshots, like `simulate()`/`predict()`, not the baseline-only
    /// `pk_param_fn(subject.covariates)`. Each observation is placed exactly on
    /// the TV-aware IPRED, so its replicate sims center on it and NPD ≈ 0 on
    /// every row. If NPDE regressed to the baseline-only predictor, the WT
    /// 140/210 rows would sit several residual-SDs from the WT=70 sims and NPD
    /// would blow up.
    #[test]
    fn compute_npde_honours_tv_covariates() {
        let (model, mut subject) = crate::types::test_helpers::tv_cov_iv_model_and_subject();
        let params = model.default_params.clone();
        let tv_ipred = crate::pk::compute_predictions_with_tv(&model, &subject, &params.theta, &[]);
        subject.observations = tv_ipred.clone();
        let population = Population {
            subjects: vec![subject],
            covariate_names: vec!["WT".into()],
            dv_column: "DV".into(),
            input_columns: Vec::new(),
            exclusions: None,
            warnings: Vec::new(),
        };
        let out = compute_npde_npd(&model, &population, &params, 1000, Some(506), None, None)
            .expect("npde");
        assert_eq!(out.len(), 1);
        for (j, &npd) in out[0].npd.iter().enumerate() {
            assert!(npd.abs() < 0.25, "row {j}: NPD={npd} not ≈0 — TV covariate snapshot ignored?");
        }
    }

    /// Build an n_obs×k simulation matrix from a `[replicate][obs]` slice.
    fn sims_matrix(rows: &[Vec<f64>]) -> DMatrix<f64> {
        let k = rows.len();
        let n = rows.first().map(|r| r.len()).unwrap_or(0);
        let mut m = DMatrix::zeros(n, k);
        for (c, r) in rows.iter().enumerate() {
            for (j, &v) in r.iter().enumerate() {
                m[(j, c)] = v;
            }
        }
        m
    }

    #[test]
    fn clamp_prob_keeps_interior_and_clamps_edges() {
        assert_eq!(clamp_prob(0.0, 100), 1.0 / 200.0);
        assert_eq!(clamp_prob(1.0, 100), 1.0 - 1.0 / 200.0);
        assert_eq!(clamp_prob(0.5, 100), 0.5);
    }

    #[test]
    fn npd_scores_median_is_zero() {
        // Observed equals the simulated median → pd = 0.5 → Φ⁻¹(0.5) = 0.
        let sims = sims_matrix(&(0..=100).map(|v| vec![v as f64]).collect::<Vec<_>>());
        let scores = npd_scores(&[50.0], &[0], &sims, BloqMethod::Drop);
        assert_relative_eq!(scores[0], 0.0, epsilon = 0.02);
    }

    #[test]
    fn npd_scores_clamps_below_all_sims() {
        // Observed below every simulated value → pd = 0 → clamped, finite, negative.
        let sims = sims_matrix(&(1..=100).map(|v| vec![v as f64]).collect::<Vec<_>>());
        let scores = npd_scores(&[-10.0], &[0], &sims, BloqMethod::Drop);
        assert!(scores[0].is_finite());
        assert!(scores[0] < 0.0);
        // pd clamped to 1/200 → Φ⁻¹(0.005) ≈ -2.576.
        assert_relative_eq!(scores[0], normal_inv_cdf(0.005), epsilon = 1e-9);
    }

    /// #1499 straddle: a `CENS = 1` row is blanked under `m3`, where the fit
    /// scored it as censored, and scored like any other row under `drop`, where
    /// the fit scored it as an ordinary observation at its `DV`. Both legs live
    /// in one test on one fixture, so a predicate stuck on either branch reddens
    /// it (a per-branch pair would leave half of it green).
    #[test]
    fn npd_scores_blank_a_censored_row_only_under_m3() {
        // Two observations, second flagged.
        let sims = sims_matrix(&(0..=100).map(|v| vec![v as f64, v as f64]).collect::<Vec<_>>());
        let m3 = npd_scores(&[50.0, 50.0], &[0, 1], &sims, BloqMethod::M3);
        assert!(m3[0].is_finite());
        assert!(m3[1].is_nan(), "M3 must blank the flagged row");

        let drop = npd_scores(&[50.0, 50.0], &[0, 1], &sims, BloqMethod::Drop);
        assert!(
            drop[1].is_finite(),
            "under `drop` the flagged row is an ordinary observation, got {:?}",
            drop[1]
        );
        // And it scores exactly as the same row would with no flag at all.
        let unflagged = npd_scores(&[50.0, 50.0], &[0, 0], &sims, BloqMethod::Drop);
        assert_eq!(drop, unflagged);
    }

    #[test]
    fn effective_seed_resolves_default_and_override() {
        // Unset falls back to the built-in default; an explicit value passes through.
        assert_eq!(effective_seed(None), DEFAULT_NPDE_SEED);
        assert_eq!(effective_seed(Some(20240601)), 20240601);
    }

    #[test]
    fn empirical_score_nan_on_nonfinite_observed() {
        assert!(empirical_score(f64::NAN, [1.0, 2.0, 3.0].into_iter()).is_nan());
    }

    #[test]
    fn empirical_score_skips_nonfinite_sims() {
        // One NaN replicate is ignored; the score reflects only the finite ones.
        let s = empirical_score(2.5, [1.0, 2.0, f64::NAN, 3.0, 4.0].into_iter());
        assert!(s.is_finite());
        // 2 of 4 finite sims below 2.5 → pd = 0.5 → 0.
        assert_relative_eq!(s, 0.0, epsilon = 1e-9);
    }

    #[test]
    fn empirical_score_nan_when_all_sims_nonfinite() {
        assert!(empirical_score(1.0, [f64::NAN, f64::INFINITY].into_iter()).is_nan());
    }

    #[test]
    fn npde_scores_identity_when_independent_unit_variance() {
        // K replicates of a 2-vector with independent ~N(0,1) columns and near-zero
        // mean: decorrelation is ≈ identity, so decorrelated and raw scores agree.
        let k = 400;
        let rows: Vec<Vec<f64>> = (0..k)
            .map(|i| {
                let a = normal_inv_cdf((i as f64 + 0.5) / k as f64);
                let b = normal_inv_cdf(((i * 7 % k) as f64 + 0.5) / k as f64);
                vec![a, b]
            })
            .collect();
        let sims = sims_matrix(&rows);
        let observed = [0.3, -0.4];
        let raw = npd_scores(&observed, &[0, 0], &sims, BloqMethod::Drop);
        let dec = npde_scores(&observed, &[0, 0], &sims, BloqMethod::Drop).npde;
        assert!(dec.iter().all(|v| v.is_finite()));
        assert_relative_eq!(dec[0], raw[0], epsilon = 0.15);
        assert_relative_eq!(dec[1], raw[1], epsilon = 0.15);
    }

    #[test]
    fn npde_scores_nan_when_rank_deficient() {
        // K = 2 replicates but n_obs = 2 → K <= n_obs → singular covariance → NaN.
        let sims = sims_matrix(&[vec![1.0, 2.0], vec![1.5, 2.5]]);
        let out = npde_scores(&[1.0, 2.0], &[0, 0], &sims, BloqMethod::Drop);
        assert_eq!(out.npde.len(), 2);
        assert!(out.npde.iter().chain(&out.pwres).all(|v| v.is_nan()));
        // EPRED needs no covariance, so it survives the rank guard.
        assert_eq!(epred(&sims), vec![1.25, 2.25]);
    }

    #[test]
    fn npde_scores_empty_for_zero_observations() {
        let sims = DMatrix::<f64>::zeros(0, 10);
        let out = npde_scores(&[], &[], &sims, BloqMethod::Drop);
        assert!(out.npde.is_empty() && out.pwres.is_empty());
        assert!(epred(&sims).is_empty());
    }

    #[test]
    fn npde_scores_jitter_rescues_zero_variance_row() {
        // K > n_obs so the rank guard passes, but observation 0 is constant across
        // replicates → cov[0,0] = 0 → covariance is non-PD → the jitter retry must
        // rescue the Cholesky and still yield finite scores.
        let k = 20;
        let rows: Vec<Vec<f64>> = (0..k)
            .map(|i| vec![5.0, i as f64]) // row 0 constant, row 1 varies
            .collect();
        let sims = sims_matrix(&rows);
        let out = npde_scores(&[5.0, 10.0], &[0, 0], &sims, BloqMethod::Drop);
        assert_eq!(out.npde.len(), 2);
        assert!(
            out.npde.iter().chain(&out.pwres).all(|v| v.is_finite()),
            "jitter path must yield finite NPDE and PWRES, got {out:?}"
        );
    }

    #[test]
    fn npde_scores_nan_when_covariance_is_nan() {
        // A non-finite simulated value makes the covariance non-finite; Cholesky
        // fails even after jitter, so the whole subject's NPDE is NaN.
        let k = 10;
        let mut rows: Vec<Vec<f64>> = (0..k).map(|i| vec![i as f64, (k - i) as f64]).collect();
        rows[3][0] = f64::NAN;
        let sims = sims_matrix(&rows);
        let out = npde_scores(&[1.0, 2.0], &[0, 0], &sims, BloqMethod::Drop);
        assert!(out.npde.iter().chain(&out.pwres).all(|v| v.is_nan()));
        // EPRED: only the row holding the NaN replicate is lost.
        let e = epred(&sims);
        assert!(e[0].is_nan() && e[1].is_finite(), "{e:?}");
    }

    /// #1499 straddle, subject level: one flagged row voids the whole subject's
    /// NPDE under `m3` (the decorrelation would mix the LLOQ into the rest) and
    /// voids nothing under `drop`, where no row is censored for the fit. The
    /// `drop` leg also pins the *other* row against the unflagged twin, which is
    /// the part a per-row check cannot see: decorrelation mixes rows, so
    /// excluding one moves every other score.
    #[test]
    fn npde_scores_void_a_subject_with_a_flagged_row_only_under_m3() {
        let k = 50;
        let rows: Vec<Vec<f64>> = (0..k).map(|i| vec![i as f64, (k - i) as f64]).collect();
        let sims = sims_matrix(&rows);
        let m3 = npde_scores(&[10.0, 20.0], &[0, 1], &sims, BloqMethod::M3);
        assert!(
            m3.npde.iter().chain(&m3.pwres).all(|v| v.is_nan()),
            "M3: a censored row voids the subject's NPDE and PWRES, got {m3:?}"
        );

        let drop = npde_scores(&[10.0, 20.0], &[0, 1], &sims, BloqMethod::Drop);
        assert!(
            drop.npde.iter().chain(&drop.pwres).all(|v| v.is_finite()),
            "under `drop` nothing is censored for the fit, got {drop:?}"
        );
        let unflagged = npde_scores(&[10.0, 20.0], &[0, 0], &sims, BloqMethod::Drop);
        assert_eq!(drop, unflagged);
    }

    /// Log-scale SD of the one-row reference distribution in
    /// [`iov_npde_model_and_population`] when the occasion κ is sampled:
    /// `sqrt(ω²_V + ω²_κ) = sqrt(0.01 + 0.04)`. Holding κ at zero (the pre-#734
    /// behaviour) leaves `sqrt(ω²_V) = 0.1`.
    const IOV_REF_SD: f64 = 0.223_606_797_749_979;
    /// The κ-less spread the same fixture collapses to.
    const BSV_ONLY_SD: f64 = 0.1;

    /// One-subject IOV fixture for the κ-draw tests below.
    ///
    /// A bolus at `t = 0` with a single observation at the same time, so the
    /// prediction is exactly `AMT / V` (ferx applies a dose before an
    /// observation at equal TIME) and
    /// `log IPRED = log(AMT/TVV) − η_V − κ_V`. The reference distribution of
    /// that row is therefore log-normal about `log(10)` with SD
    /// [`IOV_REF_SD`] — closed form, not a second engine — plus a deliberately
    /// negligible residual (`σ = 1e-4` proportional). The observation is placed
    /// exactly `IOV_REF_SD` above the median on the log scale, so a correct
    /// reference gives `NPD ≈ Φ⁻¹(Φ(1)) = 1` and the *implied* spread
    /// `IOV_REF_SD / NPD` is directly comparable to the truth.
    fn iov_npde_model_and_population() -> (CompiledModel, Population) {
        use crate::types::{DoseEvent, Subject};
        let model = crate::parser::model_parser::parse_model_string(
            r"
[parameters]
  theta TVCL(1.0, 0.001, 100.0)
  theta TVV(10.0, 0.1, 1000.0)
  omega ETA_V ~ 0.01
  kappa KAPPA_V ~ 0.04
  sigma PROP ~ 0.0001 (sd)

[individual_parameters]
  CL = TVCL
  V  = TVV * exp(ETA_V + KAPPA_V)

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)
",
        )
        .expect("IOV npde fixture parses");
        assert_eq!(model.n_eta, 1, "one BSV eta");
        assert_eq!(model.n_kappa, 1, "one occasion kappa");

        let subject = Subject {
            id: "1".into(),
            doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
            obs_times: vec![0.0],
            observations: vec![10.0 * IOV_REF_SD.exp()],
            obs_cmts: vec![1],
            cens: vec![0],
            occasions: vec![1],
            dose_occasions: vec![1],
            ..Default::default()
        };
        let population = Population {
            subjects: vec![subject],
            covariate_names: Vec::new(),
            dv_column: "DV".into(),
            input_columns: Vec::new(),
            exclusions: None,
            warnings: Vec::new(),
        };
        (model, population)
    }

    /// The log-scale spread the NPD score implies for the fixture's single row:
    /// the observation sits `IOV_REF_SD` above the reference median, so
    /// `NPD ≈ IOV_REF_SD / sd` and `sd ≈ IOV_REF_SD / NPD`.
    fn implied_reference_sd(out: &[SubjectNpde]) -> f64 {
        assert_eq!(out.len(), 1);
        let npd = out[0].npd[0];
        assert!(npd.is_finite(), "NPD must be finite, got {npd}");
        IOV_REF_SD / npd
    }

    #[test]
    fn default_npde_reference_draws_t_densities_for_eta_and_kappa() {
        let (_, mut population) = iov_npde_model_and_population();
        let z = 2.0_f64;
        population.subjects[0].observations[0] = 10.0 * (z * 0.2).exp();
        // For t(2), F(z) = 1/2 + z / (2 sqrt(2 + z²)). At z=2 the
        // NPD is about 1.33, far from 2 under a Gaussian draw.
        let truth = crate::stats::special::normal_inv_cdf(0.5 + z / (2.0 * (2.0 + z * z).sqrt()));
        for keyword in ["omega", "kappa"] {
            let text = format!(
                "[parameters]\n  theta CL0(1.0)\n  theta V0(10.0)\n  theta NU(2.0, 1.0, 10.0, FIX)\n  \
                 omega GAUSS ~ 0 FIX\n  {keyword} Z ~ 0.04 density t(NU)\n  sigma PROP ~ 0.0001 (sd)\n\n\
                 [individual_parameters]\n  CL = CL0\n  V = V0 * exp(GAUSS + Z)\n\n\
                 [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\n[error_model]\n  DV ~ proportional(PROP)\n"
            );
            let model = crate::parser::model_parser::parse_model_string(&text).unwrap();
            let out = compute_npde_npd(
                &model,
                &population,
                &model.default_params,
                8192,
                Some(2669),
                None,
                None,
            )
            .unwrap();
            let got = out[0].npd[0];
            assert!((got - truth).abs() < 0.07, "{keyword}: {got} vs {truth}");
        }
    }

    /// **Regression for #734: the NPDE/NPD reference distribution must sample the
    /// occasion κ.**
    ///
    /// `compute_npde_npd` built its reference with every κ held at zero, so for an
    /// IOV model the reference carried no inter-occasion component and the scores
    /// came out over-dispersed — the diagnostic understating its own spread, the
    /// same bug class #723 fixed one path over in `simulate()`.
    ///
    /// The pair straddles the fix. Both arms run the *same* RNG stream (the κ
    /// draws happen either way; the control merely scales them by a zero
    /// `Ω_IOV`), so the only difference is the κ magnitude. Under the old code
    /// both arms return the κ-less spread and the first assertion fails; the
    /// control arm is asserted too, so the test cannot silently become a
    /// tautology if the reference stops depending on `Ω_IOV`.
    ///
    /// Tolerances are measured, not argued. At `K = 20_000`, swept over six
    /// seeds, the realised implied SDs span 0.22149–0.22644 (truth 0.223607;
    /// worst deviation 1.3%) and 0.09857–0.10084 (truth 0.1; worst 1.4%) — the
    /// Monte-Carlo SE of the score is ≈1% of the implied SD, and this fixture's
    /// seed (734) lands at 0.22259 / 0.09871. The 3% bands below are ≈2× the
    /// worst realised deviation, tight enough that a dropped κ (a 2.2× error on
    /// the first arm) or a wrong-scale draw cannot pass either way.
    #[test]
    fn npde_reference_spread_includes_occasion_kappa() {
        let (model, population) = iov_npde_model_and_population();
        let params = model.default_params.clone();
        assert!(params.omega_iov.is_some(), "fixture must carry a fitted Ω_IOV");
        let nsim = 20_000;
        let seed = Some(734);

        let with_iov =
            compute_npde_npd(&model, &population, &params, nsim, seed, None, None).expect("npde");
        let sd_with = implied_reference_sd(&with_iov);

        // Control: Ω_IOV forced to zero. The per-occasion κ draws still happen
        // (RNG stays aligned), but scale to zero — the pre-#734 reference.
        let mut zero_iov = params.clone();
        {
            let om = zero_iov.omega_iov.as_mut().expect("Ω_IOV present");
            om.chol.fill(0.0);
            om.matrix.fill(0.0);
        }
        let without_iov =
            compute_npde_npd(&model, &population, &zero_iov, nsim, seed, None, None).expect("npde");
        let sd_without = implied_reference_sd(&without_iov);

        eprintln!(
            "#734 implied reference SD: with Ω_IOV = {sd_with:.5} (target {IOV_REF_SD:.5}), \
             zero Ω_IOV = {sd_without:.5} (target {BSV_ONLY_SD:.5})"
        );
        assert!(
            (sd_with / IOV_REF_SD - 1.0).abs() < 0.03,
            "NPDE reference spread {sd_with:.5} does not recover sqrt(ω²_V + ω²_κ) = \
             {IOV_REF_SD:.5} — occasion κ dropped from the reference distribution?"
        );
        // The straddle: the same fixture, with Ω_IOV = 0, must land on the
        // κ-less spread. If this drifts up to IOV_REF_SD the arms no longer
        // straddle the fix and the assertion above proves nothing.
        assert!(
            (sd_without / BSV_ONLY_SD - 1.0).abs() < 0.03,
            "zero-Ω_IOV control spread {sd_without:.5} is not the κ-less \
             {BSV_ONLY_SD:.5} — the two arms no longer straddle the #734 fix"
        );
    }

    /// #3388: matching assigns only η; the occasion κ is still drawn per occasion, from
    /// the subject's own stream. With one subject the assignment is the identity, so the
    /// matched reference is the unmatched one in distribution (the degenerate oracle):
    /// its spread is `sqrt(ω²_V + ω²_κ)`, not the κ-less `ω_V`. Same 3% band as #734.
    #[test]
    fn matched_npde_still_draws_the_occasion_kappa() {
        let (model, population) = iov_npde_model_and_population();
        let out = compute_npde_npd(
            &model,
            &population,
            &model.default_params,
            20_000,
            Some(734),
            None,
            Some(MatchMethod::Optimal),
        )
        .expect("npde");
        let sd = implied_reference_sd(&out);
        assert!(
            (sd / IOV_REF_SD - 1.0).abs() < 0.03,
            "matched reference spread {sd:.5} must keep the κ: sqrt(ω²_V + ω²_κ) = \
             {IOV_REF_SD:.5}, not ω_V = {BSV_ONLY_SD:.5}"
        );
    }

    /// A caller-rebuilt `ModelParameters` that drops the IOV block (the #1019
    /// failure mode on the R bridge) must not panic the diagnostic: the
    /// reference falls back to κ = 0 — documented on `compute_npde_npd`, and the
    /// same spread the zero-`Ω_IOV` control above produces, reached by the other
    /// branch (no κ draws at all, so the RNG stream differs).
    #[test]
    fn npde_without_omega_iov_falls_back_to_zero_kappa() {
        let (model, population) = iov_npde_model_and_population();
        let mut params = model.default_params.clone();
        params.omega_iov = None;
        let out = compute_npde_npd(&model, &population, &params, 20_000, Some(734), None, None)
            .expect("npde");
        let sd = implied_reference_sd(&out);
        assert!(
            (sd / BSV_ONLY_SD - 1.0).abs() < 0.03,
            "missing Ω_IOV must fall back to κ = 0 (spread {BSV_ONLY_SD:.5}), got {sd:.5}"
        );
    }

    /// #1980, the issue's reproduction: the fixture's subject with its labels cleared, as a
    /// population read for an `iov_occasion = dose` model without an `iov_column`. Given the
    /// rule, the reference recovers the κ spread the labelled subject gets; without it, the
    /// κ-less spread (the test below).
    #[test]
    fn npde_derives_occasions_from_the_rule_on_an_unlabelled_subject() {
        let (model, mut population) = iov_npde_model_and_population();
        population.subjects[0].occasions.clear();
        population.subjects[0].dose_occasions.clear();
        let (out, warnings) = compute_npde_npd_diag(
            &model,
            &population,
            &model.default_params,
            20_000,
            Some(734),
            Some(&IovOccasionRule::PerDose),
            None,
        )
        .expect("npde");
        assert!(warnings.is_empty(), "{warnings:?}");
        let sd = implied_reference_sd(&out);
        assert!(
            (sd / IOV_REF_SD - 1.0).abs() < 0.03,
            "under `iov_occasion = dose` the reference spread {sd:.5} must recover \
             sqrt(ω²_V + ω²_κ) = {IOV_REF_SD:.5}"
        );
    }

    /// No warning for the documented κ = 0 fallback on an absent Ω_IOV: it draws no κ for
    /// any subject, labelled or not, so an unlabelled one changes nothing.
    #[test]
    fn npde_no_occasion_warning_is_silent_without_omega_iov() {
        let (model, mut population) = iov_npde_model_and_population();
        population.subjects[0].occasions.clear();
        population.subjects[0].dose_occasions.clear();
        let mut params = model.default_params.clone();
        let (_, warnings) =
            compute_npde_npd_diag(&model, &population, &params, 20, Some(1), None, None)
                .expect("npde");
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        params.omega_iov = None;
        let (_, warnings) =
            compute_npde_npd_diag(&model, &population, &params, 20, Some(1), None, None)
                .expect("npde");
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    /// An IOV model whose data carries **no occasion labels** routes through
    /// `predict_iov` with an empty `kappas` (κ = 0 everywhere) instead of the
    /// non-IOV dispatcher it used before #734. That swap must not change the
    /// prediction: `predict_iov` applied the divisive `[scaling]` block inside
    /// its per-occasion loop and so returned *unscaled* predictions on
    /// occasion-less data until #723's review caught it. The reference here is
    /// the κ-less spread, and it is reached over an unlabelled subject — the
    /// same path that bug lived on.
    #[test]
    fn npde_iov_without_occasion_labels_matches_the_kappa_less_reference() {
        let (model, mut population) = iov_npde_model_and_population();
        population.subjects[0].occasions.clear();
        population.subjects[0].dose_occasions.clear();
        let out = compute_npde_npd(
            &model,
            &population,
            &model.default_params,
            20_000,
            Some(734),
            None,
            None,
        )
        .expect("npde");
        let sd = implied_reference_sd(&out);
        assert!(
            (sd / BSV_ONLY_SD - 1.0).abs() < 0.03,
            "an occasion-less IOV subject must score against the κ-less reference \
             (spread {BSV_ONLY_SD:.5}), got {sd:.5} — a prediction-scale regression on \
             `predict_iov`'s empty-occasion path would land here"
        );
    }

    /// The warnings for subjects given as `(n_obs, cens)`, each classified by
    /// `voided_reason` as the per-subject walk classifies it.
    fn census(subjects: &[(usize, &[i8])], bloq: BloqMethod, nsim: usize) -> Vec<String> {
        let census: Vec<(usize, Option<Voided>)> =
            subjects.iter().map(|&(n, cens)| (n, voided_reason(n, cens, nsim, bloq))).collect();
        voided_subject_warnings(&census, nsim)
    }

    /// The sentences of `W_NPDE_CENSORED_SUBJECTS` after its counts, verbatim.
    const CENSORED_TAIL: &str = "Each has a row censored under `bloq_method = m3` \
        (`CENS != 0`), and the within-subject decorrelation cannot use a censored value. \
        Their NPD stays on their uncensored rows and their EPRED on every row. Imputing the \
        censored rows, so that these subjects get an NPDE, is planned for 0.6.0 (#3575).";

    /// #3573 T1: two of three subjects carry a censored row; three distinct numbers (2
    /// subjects, 7 observations, 3 censored rows), so counting rows for subjects or
    /// censored rows for observations changes the string. Then each gate from its other
    /// side: `drop` (no row is censored for the fit) and m3 with no censored row.
    #[test]
    fn censored_subjects_are_counted_with_the_observations_they_hold() {
        let subjects: [(usize, &[i8]); 3] = [(3, &[0, 1, 0]), (2, &[0, 0]), (4, &[1, 1, 0, 0])];
        assert_eq!(
            census(&subjects, BloqMethod::M3, 200),
            vec![format!(
                "W_NPDE_CENSORED_SUBJECTS: NPDE and PWRES are blank (NaN) on every row of 2 of \
                 3 subjects, which hold 7 of 9 observations (77.8%). {CENSORED_TAIL}"
            )]
        );
        assert!(census(&subjects, BloqMethod::Drop, 200).is_empty(), "drop censors no row");
        // m3 with nothing flagged: the gate is a censored row, not the method.
        let clean: [(usize, &[i8]); 2] = [(3, &[0, 0, 0]), (2, &[])];
        assert!(census(&clean, BloqMethod::M3, 200).is_empty());
    }

    /// #3573 T8: the rank-deficient count. `nsim = n_obs` is singular (the `<=`), a
    /// censored subject is counted only as censored even when it is also singular (more
    /// replicates would not score it), a subject with no observations is in the total
    /// only, and the remedy names the largest count among the subjects it lists.
    #[test]
    fn rank_deficient_subjects_are_counted_apart_from_censored_ones() {
        let subjects: [(usize, &[i8]); 5] =
            [(3, &[]), (4, &[]), (5, &[0; 5]), (6, &[0, 1, 0, 0, 0, 0]), (0, &[])];
        let rank = |k: usize, held: usize, share: &str, nsim: usize, max: usize| {
            format!(
                "W_NPDE_RANK_DEFICIENT: NPDE and PWRES are blank (NaN) on every row of {k} of 5 \
                 subjects, which hold {held} of 18 observations ({share}). Each has at least as \
                 many observations as there are NPDE replicates ({nsim}), so the replicates' \
                 within-subject covariance is singular. Their NPD and EPRED are still reported. \
                 Raise the number of replicates (`npde_nsim` in [fit_options], `nsim` in a \
                 post-hoc call) above {max}."
            )
        };
        let censored = format!(
            "W_NPDE_CENSORED_SUBJECTS: NPDE and PWRES are blank (NaN) on every row of 1 of 5 \
             subjects, which hold 6 of 18 observations (33.3%). {CENSORED_TAIL}"
        );
        // One call, both warnings, censored first.
        assert_eq!(
            census(&subjects, BloqMethod::M3, 4),
            vec![censored.clone(), rank(2, 9, "50.0%", 4, 5)]
        );
        assert_eq!(
            census(&subjects, BloqMethod::M3, 5),
            vec![censored.clone(), rank(1, 5, "27.8%", 5, 5)]
        );
        assert_eq!(census(&subjects, BloqMethod::M3, 6), vec![censored]);
        // Under `drop` the flagged subject is an ordinary one, and singular at nsim = 6.
        assert_eq!(census(&subjects, BloqMethod::Drop, 6), vec![rank(1, 6, "33.3%", 6, 6)]);
        assert!(census(&subjects, BloqMethod::Drop, 7).is_empty());
    }

    /// #3573 T2: the share never reads `0.0%` or `100.0%` for a part that is neither, and
    /// each clamp's other side prints the rounded value.
    #[test]
    fn share_is_never_rounded_to_none_or_all() {
        assert_eq!(share(1, 2001), "<0.1%"); // 0.04998 %
        assert_eq!(share(1, 1999), "0.1%"); // 0.05003 %
        assert_eq!(share(2000, 2001), ">99.9%"); // 99.95002 %
        assert_eq!(share(1998, 2000), "99.9%");
        assert_eq!(share(3, 6), "50.0%");
        assert_eq!(share(6, 6), "100%");
    }
}
