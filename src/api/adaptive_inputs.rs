//! What an adaptive run is given beyond the model, the population and the options
//! (#1594): the parameter point and, optionally, each known subject's own η.
//!
//! [`AdaptiveInputs`] carries them to [`simulate_adaptive_with_inputs`] and
//! [`simulate_adaptive_from_spec_with_inputs`]. It is `#[non_exhaustive]` and built
//! through a constructor and builder methods, so a later input (#946, #2154) is a new
//! method, not a breaking field on every caller's struct literal.
//!
//! [`simulate_adaptive_with_inputs`]: crate::simulate_adaptive_with_inputs
//! [`simulate_adaptive_from_spec_with_inputs`]: crate::simulate_adaptive_from_spec_with_inputs

use crate::diagnostics::EngineError;
use crate::estimation::uncertainty_samples::UncertaintyMethod;
use crate::types::{CompiledModel, FitResult, IovOccasionRule, ModelParameters, Population};
use ferx_model::internal::CompiledModelInternal;
use std::collections::HashMap;

/// Each known subject's between-subject random effects (η), keyed by subject ID.
///
/// A supplied subject is simulated at its own η instead of a draw from Ω. Build one
/// from a fit's empirical Bayes estimates with [`SuppliedEtas::from_fit`], or from
/// your own values with [`SuppliedEtas::from_table`]. Hand it to an adaptive run
/// with [`AdaptiveInputs::with_etas`].
///
/// A row gives every η of the model, in the model's order, a `density` ETA on its effect
/// scale (what the fit reports and the model reads). There is no partial row:
/// under a block Ω the missing η would need a draw conditional on the given ones,
/// and a marginal draw would be silently wrong.
///
/// It may also carry each subject's inter-occasion effects (κ), keyed by occasion label
/// ([`SuppliedEtas::with_kappas`], or [`SuppliedEtas::from_fit`] on an IOV fit). Only
/// [`simulate_at_etas_diag`](crate::simulate_at_etas_diag) reads them; an adaptive run
/// draws κ.
///
/// From [`SuppliedEtas::from_fit`] it also carries the fit's ODE solver settings, which every
/// run at these η integrates at (#3565). So it is not equal to the same rows from
/// [`SuppliedEtas::from_table`], which run at the model's own settings.
#[derive(Debug, Clone, PartialEq)]
pub struct SuppliedEtas {
    ids: Vec<String>,
    names: Vec<String>,
    rows: Vec<Vec<f64>>,
    index: HashMap<String, usize>,
    kappas: Option<SuppliedKappas>,
    /// The ODE settings of the fit the η came from ([`from_fit`](Self::from_fit)), which a
    /// run at them integrates at (#3565); `None` for a table. Part of the derived equality:
    /// η from a fit and the same rows from a table run differently, so they are not equal.
    pub(super) fit_ode: Option<Option<crate::ScoringSettings>>,
}

/// The κ a [`SuppliedEtas`] carries (#3424).
#[derive(Debug, Clone, PartialEq)]
enum SuppliedKappas {
    /// From a fit that carries no occasion labels for its κ̂ (e.g. a `.fitrx` written
    /// before #3424): which occasion each κ̂ belongs to is unknown, so a simulation
    /// refuses them.
    Unlabelled,
    /// Each subject's κ per occasion label, the κ named `names`. A subject with an empty
    /// list (a fit's subject whose inner solve failed) has none. `rule` is the occasion
    /// rule a fit derived the labels under (`FitResult::iov_occasion`), which the run must
    /// derive them under too; `None` for a table (`with_kappas`) or a fit that records none.
    Labelled {
        names: Vec<String>,
        by_id: HashMap<String, Vec<(u32, Vec<f64>)>>,
        rule: Option<IovOccasionRule>,
    },
}

/// One population subject's supplied random effects for `simulate_at_etas_diag` (#3424).
#[derive(Debug, Clone)]
pub(crate) struct SuppliedSubject {
    /// Every η of the model, in the model's order.
    pub(crate) eta: Vec<f64>,
    /// The κ of each of the subject's occasion groups (`iov_group_labels` order): the
    /// supplied κ of that label, or `None` to draw it. `None` overall: no κ supplied, so
    /// every group draws.
    pub(crate) kappas: Option<Vec<Option<Vec<f64>>>>,
}

/// What an adaptive run does with a simulated subject whose ID the
/// [`SuppliedEtas`] do not carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum UnmatchedSubjects {
    /// Refuse the run (`E_SUPPLIED_ETAS`), listing the unmatched IDs. The default:
    /// a population that should have been the fitted one but is keyed differently
    /// would otherwise quietly simulate every subject as a new patient.
    #[default]
    Refuse,
    /// Draw the subject's η from Ω, as for a run without supplied η: known patients
    /// and virtual ones in one population.
    Draw,
}

/// The inputs of an adaptive run besides the model, the population and the options.
///
/// ```ignore
/// let inputs = AdaptiveInputs::new(&params)
///     .with_etas(&etas)
///     .with_unmatched(UnmatchedSubjects::Draw);
/// ```
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct AdaptiveInputs<'a> {
    /// The parameter point: θ, Ω (the η draw), σ (a `Dv` monitor's assay), Ω_IOV.
    pub params: &'a ModelParameters,
    /// Each known subject's η. `None` draws every subject's η from Ω.
    pub etas: Option<&'a SuppliedEtas>,
    /// What to do with a simulated subject the supplied η do not cover.
    pub unmatched: UnmatchedSubjects,
    /// Parameter uncertainty (#946): the fit the draws come from and how many.
    pub(crate) uncertainty: Option<(&'a FitResult, UncertaintySpec)>,
    /// A test seam (#946): the parameter draws themselves, bypassing the sampler, so a
    /// draw can equal the point estimate exactly, which no public input produces.
    pub(crate) injected_draws: Option<&'a [ModelParameters]>,
}

/// How an adaptive run draws parameter uncertainty (#946): see
/// [`AdaptiveInputs::with_uncertainty`].
///
/// `Default` is the asymptotic method with `n_draws = 0`, which the run refuses: set
/// `n_draws` when spreading `Default::default()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UncertaintySpec {
    /// How the parameter sets are drawn: asymptotic MVN on the fit's covariance matrix
    /// (the default), or the fit's retained SIR resamples.
    pub method: UncertaintyMethod,
    /// Number of parameter sets. Each is simulated for every subject and every one of
    /// the run's `n_sim` replicates. Must be at least 1.
    pub n_draws: usize,
}

/// Purpose tag of the parameter-draw stream (#946), so it is disjoint from the η stream
/// and from the κ, assay and mixture-class substreams rooted at the same run seed.
pub(super) const PARAM_PURPOSE_SALT: u64 = 0x9A8A_3D8A_3D5E_0001;

impl<'a> AdaptiveInputs<'a> {
    /// Simulate at `params`, drawing every subject's η from Ω.
    pub fn new(params: &'a ModelParameters) -> Self {
        Self {
            params,
            etas: None,
            unmatched: UnmatchedSubjects::default(),
            uncertainty: None,
            injected_draws: None,
        }
    }

    /// Propagate the fit's parameter uncertainty (#946): draw `spec.n_draws` parameter
    /// sets (θ, Ω, σ, Ω_IOV) from `fit`, with the sampler `simulate_with_uncertainty`
    /// uses, and simulate every subject and replicate under each. Every row is then
    /// tagged with its real `draw`, and the result's `parameters` holds each draw.
    ///
    /// The draws are centred on the fit's point estimate, so `params` must carry the
    /// fit's values (θ, Ω, Ω_IOV, σ, residual ρ); the run refuses a `params` that
    /// differs from them. The draws come from a stream of their own, so draw 1 uses the
    /// standard normals the same seed gives without uncertainty; its η are those normals
    /// under draw 1's Ω, so a draw at the point estimate reproduces that run. The η
    /// stream continues into the next draw: each draw simulates new virtual patients.
    ///
    /// Cannot be combined with [`with_etas`](Self::with_etas): each supplied η was
    /// estimated at the fit's θ, so pairing it with a drawn θ would not describe the
    /// same patient.
    pub fn with_uncertainty(mut self, fit: &'a FitResult, spec: UncertaintySpec) -> Self {
        self.uncertainty = Some((fit, spec));
        self
    }

    /// Hand the run its parameter draws directly (#946), bypassing the sampler: the
    /// seam the degenerate oracle and the cross-check against `simulate_with_uncertainty`
    /// run through.
    #[cfg(test)]
    pub(crate) fn with_injected_draws(mut self, draws: &'a [ModelParameters]) -> Self {
        self.injected_draws = Some(draws);
        self
    }

    /// Whether the run draws parameter uncertainty, through the sampler or the seam.
    pub(crate) fn draws_uncertainty(&self) -> bool {
        self.uncertainty.is_some() || self.injected_draws.is_some()
    }

    /// The parameter draws of an uncertainty run (#946), `None` without uncertainty.
    /// `root` is the run's root seed (the run seed, or entropy for an unseeded run): the
    /// draws come from their own stream rooted there, never from the η stream.
    ///
    /// Refuses `n_draws = 0` and a `params` whose values are not the fit's
    /// (`E_ADAPTIVE_OPTIONS`), an asymptotic draw from a fit without a covariance matrix
    /// (`E_FIT_INPUT_MISSING`, naming the remedy the fit allows), and whatever
    /// `fitted_params_from_result` and the sampler refuse, with their codes.
    pub(crate) fn resolve_draws(
        &self, model: &CompiledModel, root: u64,
    ) -> Result<Option<Vec<ModelParameters>>, EngineError> {
        if let Some(draws) = self.injected_draws {
            debug_assert!(!draws.is_empty(), "the seam is handed at least one draw");
            return Ok(Some(draws.to_vec()));
        }
        let Some((fit, spec)) = self.uncertainty else {
            return Ok(None);
        };
        if spec.n_draws == 0 {
            return Err(crate::entry_refusals::adaptive_options(
                "`UncertaintySpec::n_draws` must be at least 1; omit `with_uncertainty` to \
                 simulate at the point estimate",
            ));
        }
        let template =
            crate::estimation::uncertainty_samples::fitted_params_from_result(fit, model)?;
        if let Some(what) = first_value_difference(self.params, &template, ("run", "fit")) {
            return Err(crate::entry_refusals::adaptive_options(format!(
                "`with_uncertainty` draws around the fit's point estimate, but the run's \
                 parameters differ from it: {what}. Pass the fit's parameters (for example \
                 `fitted_params_from_result(&fit, &model)`) as the run's `params`"
            )));
        }
        if spec.method == UncertaintyMethod::Asymptotic && fit.covariance_matrix.is_none() {
            let remedy = if fit.sir_resamples_packed.is_some() {
                "This fit carries a SIR resample pool: set `method` to `UncertaintyMethod::Sir` \
                 to draw from it."
            } else {
                "Refit with `covariance_fallback = sir` and `sir_keep_samples = true` to draw \
                 from the SIR pool instead (#223)."
            };
            return Err(crate::entry_refusals::fit_input_missing(format!(
                "Asymptotic uncertainty requires FitResult.covariance_matrix, and this fit has \
                 none (its covariance step did not run or did not succeed). {remedy}"
            )));
        }
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(crate::sim::adaptive::combine_seed(
            root ^ PARAM_PURPOSE_SALT,
            0,
        ));
        crate::estimation::uncertainty_samples::draw_parameter_samples_coded(
            fit,
            &template,
            spec.n_draws,
            spec.method,
            &mut rng,
        )
        .map(Some)
    }

    /// Simulate each subject the `etas` carry at its own η. A supplied η stays fixed
    /// across replicates; κ and a `Dv` monitor's assay are still drawn. Adaptive
    /// trajectories carry no residual error, so without IOV or an assay the replicates
    /// of a supplied subject are identical.
    pub fn with_etas(mut self, etas: &'a SuppliedEtas) -> Self {
        self.etas = Some(etas);
        self
    }

    /// What to do with a simulated subject the supplied η do not cover. Without
    /// supplied η it has no effect.
    pub fn with_unmatched(mut self, policy: UnmatchedSubjects) -> Self {
        self.unmatched = policy;
        self
    }

    /// Each population subject's supplied η, in population order (`None`: draw it).
    pub(crate) fn resolve(
        &self, model: &CompiledModel, population: &Population,
    ) -> Result<Vec<Option<Vec<f64>>>, EngineError> {
        let Some(etas) = self.etas else {
            return Ok(vec![None; population.subjects.len()]);
        };
        // Under either unmatched policy, ahead of every other check of the η (#946).
        if self.draws_uncertainty() {
            return Err(refusal(
                "parameter uncertainty (`with_uncertainty`) cannot be combined with supplied \
                 random effects (`with_etas`): each supplied η was estimated at the fit's θ, so \
                 pairing it with a drawn θ does not describe the same patient. Simulate the \
                 supplied subjects without uncertainty, or drop the supplied η; #2154 tracks \
                 drawing η from its posterior under each draw"
                    .to_string(),
            ));
        }
        resolve_supplied_etas(
            model,
            population,
            etas,
            &self.params.theta,
            SuppliedEtasEntry::Adaptive(self.unmatched),
        )
    }
}

/// The entry point a [`SuppliedEtas`] is resolved for: it picks the refusal wording and
/// whether an unmatched subject may be drawn.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SuppliedEtasEntry {
    /// An adaptive run, with its policy for a subject the η do not cover.
    Adaptive(UnmatchedSubjects),
    /// `predict_survival_at_etas_diag` (#1885): an individual curve needs every
    /// subject's η, so an unmatched subject is always refused.
    #[cfg(feature = "survival")]
    PredictSurvival,
    /// `simulate_at_etas_diag` (#3424): it has no policy for an unmatched subject, so one
    /// is always refused.
    Simulate,
}

/// Each population subject's supplied η, in population order (`None`: not supplied,
/// which only an adaptive run under [`UnmatchedSubjects::Draw`] returns). Refuses a
/// `[mixture]` model, η names that are not the model's, a population in which one id
/// names two subjects (#3469), and (unless the entry may draw) a population subject with
/// no row. A supplied ID the population lacks is ignored.
pub(crate) fn resolve_supplied_etas(
    model: &CompiledModel, population: &Population, etas: &SuppliedEtas, theta: &[f64],
    entry: SuppliedEtasEntry,
) -> Result<Vec<Option<Vec<f64>>>, EngineError> {
    // A mixture fit estimates each subject's η under its own class, but the adaptive
    // run draws each subject's class from the mixing probabilities (#2163), so a
    // class-2 η̂ could be simulated under class 1 (#2162 review, finding 1). A survival
    // prediction has no class at all to evaluate it under.
    if model.mixture.is_some() {
        return Err(refusal(match entry {
            SuppliedEtasEntry::Adaptive(_) => {
                "supplied η are not supported on a [mixture] model. Each subject's η was \
                 estimated under its own mixture class, and an adaptive run draws each \
                 subject's class from the mixing probabilities, so the η could be simulated \
                 under another class"
                    .to_string()
            }
            #[cfg(feature = "survival")]
            SuppliedEtasEntry::PredictSurvival => {
                "supplied η are not supported on a [mixture] model: each subject's η was \
                 estimated under its own mixture class, and `predict_survival_at_etas_diag` \
                 has no class to evaluate it under"
                    .to_string()
            }
            SuppliedEtasEntry::Simulate => {
                "supplied η are not supported on a [mixture] model: each subject's η was \
                 estimated under its own mixture class, and `simulate_at_etas_diag` draws each \
                 subject's class from the mixing probabilities, so the η could be simulated \
                 under another class"
                    .to_string()
            }
        }));
    }
    if etas.names != model.eta_names {
        return Err(refusal(format!(
            "the supplied η are named [{}] but the model's are [{}]; supply every η of \
             the model, in the model's order{}",
            etas.names.join(", "),
            model.eta_names.join(", "),
            crate::types::dropped_zero_eta_note(model)
                .map_or(String::new(), |n| format!(". Note: {n}"))
        )));
    }
    // Two subjects with one id would both take that id's row (#3469).
    crate::entry_refusals::repeated_subject_id(
        population,
        "Supplied η are matched to subjects by id, so both subjects would take the same row.",
    )?;
    // A supplied row is on the effect scale, the scale the fit reports its EBEs on
    // (#2669): a `density` ETA's effect is mapped back to the latent the model reads.
    let maps = crate::stats::eta_density::model_effect_maps(model, theta);
    let mut resolved: Vec<Option<Vec<f64>>> =
        population.subjects.iter().map(|s| etas.get(&s.id).map(<[f64]>::to_vec)).collect();
    for (s, row) in population.subjects.iter().zip(resolved.iter_mut()) {
        let Some(row) = row.as_mut() else { continue };
        for (k, d) in maps.iter().enumerate() {
            let Some(d) = d else { continue };
            let z = crate::stats::eta_density::latent_of_effect(d, row[k]);
            if !z.is_finite() {
                return Err(refusal(format!(
                    "subject '{}' has {} = {}, outside the support of its `density {}` \
                     random effect; a supplied η is the effect itself, as the fit reports it",
                    s.id, model.eta_names[k], row[k], d.kind
                )));
            }
            row[k] = z;
        }
    }
    if matches!(entry, SuppliedEtasEntry::Adaptive(UnmatchedSubjects::Draw)) {
        return Ok(resolved);
    }
    let missing: Vec<&str> = population
        .subjects
        .iter()
        .zip(&resolved)
        .filter(|(_, r)| r.is_none())
        .map(|(s, _)| s.id.as_str())
        .collect();
    if !missing.is_empty() {
        return Err(refusal(match entry {
            SuppliedEtasEntry::Adaptive(_) => format!(
                "{} simulated subject(s) have no supplied η: {}. Supply their η, or pass \
                 `UnmatchedSubjects::Draw` to draw theirs from Ω",
                missing.len(),
                list_ids(&missing)
            ),
            #[cfg(feature = "survival")]
            SuppliedEtasEntry::PredictSurvival => format!(
                "{} subject(s) in the population have no supplied η: {}. An individual \
                 curve needs each subject's η: supply theirs, drop them from the population, \
                 or call `predict_survival_diag` for the population (η = 0) curve",
                missing.len(),
                list_ids(&missing)
            ),
            SuppliedEtasEntry::Simulate => format!(
                "{} subject(s) in the population have no supplied η: {}. Supply their η, or \
                 drop them from the population",
                missing.len(),
                list_ids(&missing)
            ),
        }));
    }
    Ok(resolved)
}

/// Each population subject's supplied η and κ for `simulate_at_etas_diag` (#3424), in
/// population order. Every subject needs an η row ([`resolve_supplied_etas`]). Supplied κ
/// are matched to each subject's occasion groups **by label**: a group whose label carries
/// a κ is simulated at it, any other group draws its κ, as a new occasion of the same
/// patient. Refuses supplied κ on a nested-level model, κ names that are not the model's,
/// a fit's κ̂ without labels, a fit's κ̂ whose occasion rule is not the run's, and a subject
/// with no κ at all.
///
/// `population` is the one simulated, its occasions already derived
/// (`with_derived_occasions`) under `rule` (the run's `SimulateOptions::iov_occasion`), so
/// the labels matched are the ones the κ draw groups by.
pub(crate) fn resolve_for_simulate(
    model: &CompiledModel, population: &Population, etas: &SuppliedEtas,
    rule: Option<&IovOccasionRule>, theta: &[f64],
) -> Result<Vec<SuppliedSubject>, EngineError> {
    let resolved =
        resolve_supplied_etas(model, population, etas, theta, SuppliedEtasEntry::Simulate)?;
    let by_id = match &etas.kappas {
        None => None,
        Some(_) if model.has_nested_levels() => {
            return Err(refusal(
                "supplied κ are not supported on a model with nested levels yet: each level \
                 cell is keyed by several labels, not one occasion label. Supply the η alone, \
                 so every κ is drawn"
                    .to_string(),
            ));
        }
        Some(SuppliedKappas::Unlabelled) => {
            return Err(refusal(
                "the fit carries no occasion labels for its κ̂ (e.g. a .fitrx written before \
                 #3424), so which occasion each belongs to is unknown. Refit, or supply κ with \
                 `SuppliedEtas::with_kappas`"
                    .to_string(),
            ));
        }
        Some(SuppliedKappas::Labelled { names, by_id, rule: fit_rule }) => {
            // `None` keeps the column's labels, as `Column` does (`with_derived_occasions`).
            let run_rule = rule.cloned().unwrap_or_default();
            if let Some(fit_rule) = fit_rule.as_ref().filter(|r| **r != run_rule) {
                let dsl = crate::estimation::fit_inputs::rule_dsl;
                return Err(refusal(format!(
                    "the fit's κ̂ are keyed by the occasion labels it derived under \
                     `iov_occasion = {}`, but this run derives them under `iov_occasion = {}`, \
                     so a κ̂ would land on another occasion. Pass the fit's rule \
                     (`FitResult::iov_occasion`) as `SimulateOptions::iov_occasion`",
                    dsl(fit_rule),
                    dsl(&run_rule)
                )));
            }
            if *names != model.kappa_names {
                return Err(refusal(format!(
                    "the supplied κ are named [{}] but the model's are [{}]; supply every κ of \
                     the model, in the model's order",
                    names.join(", "),
                    model.kappa_names.join(", ")
                )));
            }
            let missing: Vec<&str> = population
                .subjects
                .iter()
                .filter(|s| by_id.get(&s.id).is_none_or(Vec::is_empty))
                .map(|s| s.id.as_str())
                .collect();
            if !missing.is_empty() {
                return Err(refusal(format!(
                    "{} subject(s) in the population have no supplied κ: {}. A fit leaves none \
                     for a subject whose inner solve failed. Refit, supply their κ, or drop \
                     them from the population",
                    missing.len(),
                    list_ids(&missing)
                )));
            }
            Some(by_id)
        }
    };
    Ok(population
        .subjects
        .iter()
        .zip(resolved)
        .map(|(s, eta)| SuppliedSubject {
            eta: eta.expect("resolve_supplied_etas refuses an unmatched subject for Simulate"),
            kappas: by_id.map(|by_id| {
                let given = &by_id[&s.id];
                crate::stats::likelihood::iov_group_labels(s)
                    .into_iter()
                    .map(|occ| given.iter().find(|(o, _)| *o == occ).map(|(_, k)| k.clone()))
                    .collect()
            }),
        })
        .collect())
}

impl SuppliedEtas {
    /// One row of η per subject: `rows[i]` is subject `ids[i]`'s η, in the order of
    /// `names`, which must be the model's η names in the model's order (checked when
    /// the run starts). A `density` ETA's value is the random effect itself, on the scale
    /// the fit reports (`CL = TVCL * ETA_CL` under `density gamma` reads it as given), and
    /// is refused when it lies outside the kind's support (#2669).
    ///
    /// # Errors
    ///
    /// `E_SUPPLIED_ETAS` when `ids` and `rows` differ in length, a row's length is
    /// not the number of `names`, an ID repeats, or a value is not finite.
    pub fn from_table(
        ids: Vec<String>, names: Vec<String>, rows: Vec<Vec<f64>>,
    ) -> Result<Self, EngineError> {
        if ids.len() != rows.len() {
            return Err(refusal(format!(
                "{} subject ID(s) but {} row(s) of η",
                ids.len(),
                rows.len()
            )));
        }
        let mut index = HashMap::with_capacity(ids.len());
        for (i, (id, row)) in ids.iter().zip(&rows).enumerate() {
            if row.len() != names.len() {
                return Err(refusal(format!(
                    "subject '{id}' has {} η but {} are named; a row gives every η",
                    row.len(),
                    names.len()
                )));
            }
            if let Some(k) = row.iter().position(|v| !v.is_finite()) {
                return Err(refusal(format!(
                    "subject '{id}' has a non-finite {} = {}",
                    names[k], row[k]
                )));
            }
            if index.insert(id.clone(), i).is_some() {
                return Err(refusal(format!("subject ID '{id}' appears more than once")));
            }
        }
        Ok(Self { ids, names, rows, index, kappas: None, fit_ode: None })
    }

    /// Each subject's κ per occasion, one row per `(id, occasion label)` (#3424): `rows[r]`
    /// is subject `ids[r]`'s κ at occasion `occasions[r]`, in the order of `names`, which
    /// must be the model's κ names in the model's order (checked when the run starts).
    /// The label is the occasion column's value, or the label `iov_occasion` derives.
    /// Replaces any κ already carried.
    ///
    /// [`simulate_at_etas_diag`](crate::simulate_at_etas_diag) simulates each occasion
    /// with a row at that κ and draws the κ of any other occasion. Every simulated subject
    /// needs at least one row.
    ///
    /// # Errors
    ///
    /// `E_SUPPLIED_ETAS` when `ids`, `occasions` and `rows` differ in length, a row's
    /// length is not the number of `names`, an `(id, occasion)` repeats, or a value is not
    /// finite.
    pub fn with_kappas(
        mut self, ids: Vec<String>, occasions: Vec<u32>, names: Vec<String>, rows: Vec<Vec<f64>>,
    ) -> Result<Self, EngineError> {
        if ids.len() != occasions.len() || ids.len() != rows.len() {
            return Err(refusal(format!(
                "{} subject ID(s), {} occasion(s) and {} row(s) of κ; give one of each per row",
                ids.len(),
                occasions.len(),
                rows.len()
            )));
        }
        let mut by_id: HashMap<String, Vec<(u32, Vec<f64>)>> = HashMap::new();
        for ((id, occ), row) in ids.into_iter().zip(occasions).zip(rows) {
            if row.len() != names.len() {
                return Err(refusal(format!(
                    "subject '{id}' occasion {occ} has {} κ but {} are named; a row gives every κ",
                    row.len(),
                    names.len()
                )));
            }
            if let Some(k) = row.iter().position(|v| !v.is_finite()) {
                return Err(refusal(format!(
                    "subject '{id}' occasion {occ} has a non-finite {} = {}",
                    names[k], row[k]
                )));
            }
            if by_id.get(&id).is_some_and(|g| g.iter().any(|(o, _)| *o == occ)) {
                return Err(refusal(format!(
                    "subject '{id}' occasion {occ} appears more than once"
                )));
            }
            by_id.entry(id).or_default().push((occ, row));
        }
        self.kappas = Some(SuppliedKappas::Labelled { names, by_id, rule: None });
        Ok(self)
    }

    /// A fit's empirical Bayes estimates, one row per fitted subject, named by
    /// `fit.eta_names`, on the effect scale every supplied row is on: a `density` ETA's
    /// row holds `m(ẑ)`, as `io::output::eta_effects` reports it (#2669).
    ///
    /// The η are the fit's point estimates: a supplied η̂ is treated as exact, which
    /// is optimistic for a subject with few observations (high shrinkage).
    ///
    /// On an IOV fit it also carries each subject's κ̂, keyed by the occasion label
    /// [`FitResult::ebe_kappa_occasions`] gives it (#3424). A fit without those labels (a
    /// `.fitrx` written before them) carries κ̂ that `simulate_at_etas_diag` refuses.
    ///
    /// # Errors
    ///
    /// `E_SUPPLIED_ETAS` when the fit's η names are not `model`'s, or as
    /// [`from_table`](Self::from_table).
    pub fn from_fit(fit: &FitResult, model: &CompiledModel) -> Result<Self, EngineError> {
        if fit.eta_names != model.eta_names {
            return Err(refusal(format!(
                "the fit's η are named [{}] but the model's are [{}]; the fit is of another \
                 model",
                fit.eta_names.join(", "),
                model.eta_names.join(", ")
            )));
        }
        let mut etas = Self::from_table(
            fit.subjects.iter().map(|s| s.id.clone()).collect(),
            fit.eta_names.clone(),
            crate::io::output::eta_effects(fit),
        )?;
        etas.fit_ode = Some(super::ode_abstol::fit_ode_record(fit).cloned());
        if !fit.kappa_names.is_empty() {
            etas.kappas = Some(if fit.ebe_kappa_occasions.is_empty() {
                SuppliedKappas::Unlabelled
            } else {
                let by_id = fit
                    .subjects
                    .iter()
                    .zip(&fit.ebe_kappas)
                    .zip(&fit.ebe_kappa_occasions)
                    .map(|((s, kappas), labels)| {
                        let given = labels
                            .iter()
                            .zip(kappas)
                            .map(|(&occ, k)| (occ, k.iter().copied().collect()))
                            .collect();
                        (s.id.clone(), given)
                    })
                    .collect();
                SuppliedKappas::Labelled {
                    names: fit.kappa_names.clone(),
                    by_id,
                    rule: fit.iov_occasion.clone(),
                }
            });
        }
        Ok(etas)
    }

    /// The recorded scoring settings of the fit these η came from, whose ODE fields a run at
    /// them integrates at (#3565): `None` for η not from a fit, `Some(None)` for a fit that
    /// records none (#3579). See `arm_fit_ode_settings`.
    pub(crate) fn fit_ode_settings(&self) -> Option<Option<&crate::ScoringSettings>> {
        self.fit_ode.as_ref().map(Option::as_ref)
    }

    /// The subject IDs, in the order given.
    pub fn ids(&self) -> &[String] {
        &self.ids
    }

    /// The η names, in the order of each row.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Subject `id`'s η, or `None` when it is not supplied.
    pub fn get(&self, id: &str) -> Option<&[f64]> {
        self.index.get(id).map(|&i| self.rows[i].as_slice())
    }
}

/// The first parameter whose **value** differs between `run` and `fit` (#946), or `None`
/// when every value is bit-equal: θ, Ω, Ω_IOV, σ and the `block_sigma` ρ. Masks, FIX
/// flags, names and bounds are not compared: ferx-r builds its `params` through
/// `OmegaMatrix::from_matrix` with the template's flags, and the draws pin FIX coordinates
/// from the fit either way. `(this, other)` name the two sides in the message: the run's
/// `params` against the fit's template (`("run", "fit")`), or the two arms of a contrast.
pub(super) fn first_value_difference(
    run: &ModelParameters, fit: &ModelParameters, (this, other): (&str, &str),
) -> Option<String> {
    let bits_eq = |a: f64, b: f64| a.to_bits() == b.to_bits();
    let first_in = |a: &[f64], b: &[f64]| -> Option<Option<usize>> {
        if a.len() != b.len() {
            return Some(None);
        }
        a.iter().zip(b).position(|(&x, &y)| !bits_eq(x, y)).map(Some)
    };
    // A vector parameter by the fit's name for the element: `θ TVCL is …`.
    let named = |kind: &str,
                 name: &dyn Fn(usize) -> String,
                 k: Option<usize>,
                 a: &[f64],
                 b: &[f64]| {
        match k {
            None => format!("{kind} has {} value(s), the {other}'s {}", a.len(), b.len()),
            Some(k) => format!("{kind} {} is {}, the {other}'s is {}", name(k), a[k], b[k]),
        }
    };
    let by_name = |names: &[String]| {
        let names = names.to_vec();
        move |k: usize| names.get(k).cloned().unwrap_or_else(|| (k + 1).to_string())
    };
    if let Some(k) = first_in(&run.theta, &fit.theta) {
        let (a, b) = (&run.theta, &fit.theta);
        return Some(named("θ", &by_name(&fit.theta_names), k, a, b));
    }
    let matrix = |name: &str, a: &nalgebra::DMatrix<f64>, b: &nalgebra::DMatrix<f64>| {
        if a.shape() != b.shape() {
            return Some(format!("{name} is {:?}, the {other}'s is {:?}", a.shape(), b.shape()));
        }
        (0..a.nrows())
            .flat_map(|i| (0..a.ncols()).map(move |j| (i, j)))
            .find(|&(i, j)| !bits_eq(a[(i, j)], b[(i, j)]))
            .map(|(i, j)| {
                format!(
                    "{name}[{}, {}] is {}, the {other}'s is {}",
                    i + 1,
                    j + 1,
                    a[(i, j)],
                    b[(i, j)]
                )
            })
    };
    if let Some(d) = matrix("Ω", &run.omega.matrix, &fit.omega.matrix) {
        return Some(d);
    }
    match (&run.omega_iov, &fit.omega_iov) {
        (Some(a), Some(b)) => {
            if let Some(d) = matrix("Ω_IOV", &a.matrix, &b.matrix) {
                return Some(d);
            }
        }
        (None, None) => {}
        (a, _) => {
            return Some(format!(
                "the {this} {} an Ω_IOV and the {other} {}",
                if a.is_some() { "has" } else { "has no" },
                if a.is_some() { "has none" } else { "has one" },
            ))
        }
    }
    if let Some(k) = first_in(&run.sigma.values, &fit.sigma.values) {
        let (a, b) = (&run.sigma.values, &fit.sigma.values);
        return Some(named("σ", &by_name(&fit.sigma.names), k, a, b));
    }
    let rho = |p: &ModelParameters| -> Vec<f64> {
        p.residual_correlations.iter().map(|c| c.rho).collect()
    };
    let (ra, rb) = (rho(run), rho(fit));
    // A ρ by the σ pair it correlates: `residual ρ (PROP, ADD)`.
    let sigma = by_name(&fit.sigma.names);
    let pair = |k: usize| {
        fit.residual_correlations.get(k).map_or_else(
            || (k + 1).to_string(),
            |c| format!("({}, {})", sigma(c.sigma_i), sigma(c.sigma_j)),
        )
    };
    first_in(&ra, &rb).map(|k| named("residual ρ", &pair, k, &ra, &rb))
}

/// At most 10 IDs, then a count of the rest.
pub(crate) fn list_ids(ids: &[&str]) -> String {
    const SHOWN: usize = 10;
    let head = ids.iter().take(SHOWN).map(|id| format!("'{id}'")).collect::<Vec<_>>().join(", ");
    if ids.len() > SHOWN {
        format!("{head} and {} more", ids.len() - SHOWN)
    } else {
        head
    }
}

fn refusal(message: String) -> EngineError {
    crate::entry_refusals::supplied_etas(message)
}
