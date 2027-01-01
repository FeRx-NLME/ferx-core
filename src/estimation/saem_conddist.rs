//! Post-fit conditional-distribution pass for SAEM (issue #257).
//!
//! After the SAEM population parameters (θ̂, Ω̂, σ̂) are fixed, this pass
//! characterises each subject's *conditional distribution* of the random
//! effects `p(η_i | y_i; θ̂)` — not just its mode. It samples with the kernel of
//! the fit. Under `saem_kernel = hmc` that is one chain of `transition`s in the
//! coordinates of the subject's `Posterior` at the final parameters, started at
//! its mode; nothing is adapted. Otherwise, and for a subject without a
//! gradient, it re-runs the same Metropolis-Hastings kernels the SAEM E-step uses (`mh_steps`,
//! `mh_steps_componentwise`, and `mh_kappa_steps` for IOV), warm-started at the
//! EBE mode, and *accumulates* the draws instead of discarding all but the
//! latest. From the accumulated chain it reports the conditional mean, the
//! conditional SD, and (optionally) the raw draws per subject.
//!
//! This mirrors the conditional-mode vs. conditional-distribution distinction
//! established by **saemix** (`map.saemix` vs `conddist.saemix`; Comets,
//! Lavenu & Lavielle, *J. Stat. Soft.* 80(3), 2017) and **Monolix** (the
//! "Conditional Mode" vs "Conditional Distribution" tasks). It is an
//! independent Rust implementation of the published algorithm (Delyon,
//! Lavielle & Moulines 1999; Kuhn & Lavielle 2004) — no saemix source (GPL) is
//! copied; only the interface convention is reused.
//!
//! Why the distribution and not just the mode: empirical Bayes estimates (the
//! mode) and conditional means are *shrunk* toward the population mean, so
//! diagnostics built on them can hide or fabricate covariate/correlation
//! relationships. Samples from the conditional distribution are not shrinkage-
//! biased and are the preferred basis for those diagnostics.

use crate::estimation::mixture::class_params;
use crate::estimation::saem::{
    mh_kappa_steps, mh_steps, mh_steps_componentwise, MhScratch, SAEM_OMEGA_DIAG_FLOOR,
};
use crate::estimation::saem_hmc::{transition, Chain, Posterior, Target};
use crate::estimation::saem_levels as levels;
use crate::parser::model_parser::MixtureClassGuard;
use crate::pk::event_driven::EventSchedule;
use crate::stats::convergence::ess_bulk;
use crate::stats::eta_density::edge_kind;
use crate::stats::likelihood::{individual_nll, individual_nll_iov, obs_nll_subject_from_preds};
use crate::types::EtaDistribution;
use crate::types::*;
use ferx_model::internal::CompiledModelInternal;
use ferx_model::math::PortableMath as _;
use nalgebra::DVector;
use rand::rngs::StdRng;
use rand::RngExt as _;
use rand::SeedableRng;

/// Purpose tag of the conditional-distribution pass so its RNG streams are reproducible
/// and independent of the SAEM E-step streams (keyed `(k, i)` and `(k, i, 999_999)`).
const CONDDIST_STREAM_TAG: u64 = 777_000_000;

/// Nudge an MH step scale toward `target` acceptance, matching the main SAEM
/// loop's multiplicative adaptation (×1.1 / ×0.9, clamped to [0.01, 5.0]).
fn adapt_scale(scale: &mut f64, accepted: usize, proposed: usize, target: f64) {
    let rate = accepted as f64 / proposed.max(1) as f64;
    if rate > target {
        *scale = (*scale * 1.1).min(5.0);
    } else {
        *scale = (*scale * 0.9).max(0.01);
    }
}

/// One subject's accumulated conditional distribution.
struct SubjResult {
    mean: Vec<f64>,
    sd: Vec<f64>,
    samples: Vec<Vec<f64>>,
    /// Bulk effective number of draws, the smallest over the η and κ.
    ess: f64,
}

/// The share of the draws below which a subject's effective number of draws is warned about:
/// the `neff / N < 0.1` of shinystan and bayesplot (Gabry et al. 2019).
const MIN_ESS_RATIO: f64 = 0.1;

/// Welford's online mean and variance over the retained draws, on the effect scale: a
/// `density` ETA's draw is reported as the effect `m(z)` the model reads (#2669).
struct Draws<'a> {
    maps: &'a [Option<EtaDistribution>],
    mean: Vec<f64>,
    m2: Vec<f64>,
    count: usize,
    samples: Vec<Vec<f64>>,
    keep: bool,
    /// The occasion effects of the draws, stacked: only their ESS is taken.
    kappas: Vec<Vec<f64>>,
}

impl<'a> Draws<'a> {
    fn new(maps: &'a [Option<EtaDistribution>], n_eta: usize, nsamp: usize, keep: bool) -> Self {
        Self {
            maps,
            mean: vec![0.0; n_eta],
            m2: vec![0.0; n_eta],
            count: 0,
            samples: Vec::with_capacity(nsamp),
            keep,
            kappas: Vec::with_capacity(nsamp),
        }
    }

    /// `eta` may carry the occasion effects behind its `n_eta` values.
    fn push(&mut self, eta: &[f64]) {
        self.kappas.push(eta[self.mean.len()..].to_vec());
        self.count += 1;
        let inv = 1.0 / self.count as f64;
        let x: Vec<f64> = (0..self.mean.len())
            .map(|j| match self.maps.get(j).and_then(Option::as_ref) {
                Some(d) => crate::stats::eta_density::effect_of_latent(d, eta[j]),
                None => eta[j],
            })
            .collect();
        for j in 0..x.len() {
            let d = x[j] - self.mean[j];
            self.mean[j] += d * inv;
            self.m2[j] += d * (x[j] - self.mean[j]);
        }
        self.samples.push(x);
    }

    /// `varies[j]`: coordinate j of `[η, κ₁..κ_K]` has a variance, so a chain that does not
    /// move in it is stuck.
    fn finish(self, varies: &[bool]) -> SubjResult {
        // Split the chain in two, so that a drift counts against it.
        let ess_of = |x: Vec<f64>| {
            if x.iter().all(|&v| v == x[0]) {
                return 0.0;
            }
            let half = x.len() / 2;
            ess_bulk(&[x[..half].to_vec(), x[x.len() - half..].to_vec()])
        };
        let n_eta = self.mean.len();
        let n_kappa = self.kappas.first().map_or(0, Vec::len);
        let ess = (0..n_eta + n_kappa)
            .filter(|&j| match j.checked_sub(n_eta) {
                None => varies[j],
                Some(k) => varies[n_eta + k % (varies.len() - n_eta)],
            })
            .map(|j| match j.checked_sub(n_eta) {
                None => ess_of(self.samples.iter().map(|s| s[j]).collect()),
                Some(k) => ess_of(self.kappas.iter().map(|s| s[k]).collect()),
            })
            .fold(f64::INFINITY, f64::min);
        let n = self.count;
        let sd = self
            .m2
            .iter()
            .map(|m2| if n > 1 { (m2 / (n - 1) as f64).sqrt() } else { 0.0 })
            .collect();
        let samples = if self.keep { self.samples } else { Vec::new() };
        SubjResult { mean: self.mean, sd, samples, ess }
    }
}

/// Names the subjects whose chain mixes too slowly, from each one's smallest ESS.
fn ess_warning(ess: impl ExactSizeIterator<Item = f64>, nsamp: usize) -> Vec<String> {
    let (n_subjects, min_ess) = (ess.len(), MIN_ESS_RATIO * nsamp as f64);
    let slow: Vec<f64> = ess.filter(|&e| e < min_ess).collect();
    if slow.is_empty() {
        return Vec::new();
    }
    let (n, smallest) = (slow.len(), slow.iter().copied().fold(f64::INFINITY, f64::min));
    vec![format!(
        "SAEM conditional-distribution pass: in {n} of {n_subjects} subjects the effective number \
         of draws is below 10% of conddist_nsamp = {nsamp} (bulk ESS, the smallest over the \
         random effects; the smallest of all is {smallest:.0}), so their conditional mean and SD \
         are less reliable than the number of draws suggests. Raise conddist_nsamp."
    )]
}

/// One subject's chain at fixed parameters under the kernel of the fit: the warm start and the
/// burn-in come with the first [`Sampler::draw`], then one draw per call.
pub(crate) struct Sampler<'a> {
    model: &'a CompiledModel,
    subject: &'a Subject,
    params: &'a ModelParameters,
    schedule: Option<EventSchedule>,
    rng: StdRng,
    warm: (Vec<f64>, Vec<Vec<f64>>),
    n_mh_steps: usize,
    n_cw_sweeps: usize,
    /// Per-coordinate componentwise proposal SDs (√marginal variance), floored to match the
    /// Ω diagonal floor.
    cw_sd: Vec<f64>,
    burnin: usize,
    adapt_interval: usize,
    sweep: usize,
    kernel: Kernel,
}

enum Kernel {
    Hmc(Chain, nalgebra::DMatrix<f64>),
    Walk(Box<Walk>),
}

/// The random walk's state: the point, its NLL, the step scales and the acceptance counts of
/// the current adaptation window.
struct Walk {
    eta: Vec<f64>,
    kappas: Vec<Vec<f64>>,
    nll: f64,
    scratch: MhScratch,
    step_block: f64,
    step_cw: Vec<f64>,
    step_kappa: f64,
    acc_b: usize,
    prop_b: usize,
    acc_c: Vec<usize>,
    prop_c: usize,
    acc_k: usize,
    prop_k: usize,
}

impl<'a> Sampler<'a> {
    /// `params` are the subject's class's; `stream` keys the chain's random numbers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        model: &'a CompiledModel, population: &'a Population, i: usize,
        params: &'a ModelParameters, warm_eta: &DVector<f64>, warm_kappas: &[DVector<f64>],
        options: &FitOptions, stream: u64,
    ) -> Self {
        let subject = &population.subjects[i];
        let n_eta = model.n_eta;
        let n_mh_steps = crate::estimation::saem::resolve_n_mh_steps(
            options.saem_n_mh_steps,
            population.n_obs(),
            population.subjects.len(),
            n_eta,
        );
        let burnin = options.saem_conddist_burnin;
        let kappas = if model.n_kappa > 0 { warm_kappas } else { &[] };
        let mut sampler = Self {
            model,
            subject,
            params,
            // The η-independent schedule, as in the SAEM E-step: built once, not per proposal.
            schedule: crate::estimation::inner_optimizer::cacheable_schedule(model, subject),
            rng: StdRng::seed_from_u64(crate::rng::stream_seed(
                options.saem_seed.unwrap_or(12345),
                &[stream, i as u64],
            )),
            warm: (
                warm_eta.iter().copied().collect(),
                kappas.iter().map(|k| k.iter().copied().collect()).collect(),
            ),
            n_mh_steps,
            // Componentwise sweep count is the main loop's, by construction — the same
            // helper, not a copy of its arithmetic.
            n_cw_sweeps: crate::estimation::saem::componentwise_sweeps(n_mh_steps, n_eta),
            cw_sd: (0..n_eta)
                .map(|j| params.omega.matrix[(j, j)].max(SAEM_OMEGA_DIAG_FLOOR).sqrt())
                .collect(),
            burnin,
            // Decouple from saem_adapt_interval: scale with burn-in so adaptation
            // fires ~10 times regardless of the user's saem_adapt_interval setting.
            // With the default burnin=20 this gives interval=2; with burnin=500 → 50
            // (matching saem_adapt_interval's default, preserving validated behaviour).
            adapt_interval: (burnin / 10).max(1),
            sweep: 0,
            kernel: Kernel::Walk(Box::new(Walk::new(n_eta))),
        };
        // A density with a positive edge keeps the walk, as in the fit.
        if options.saem_kernel == SaemKernel::Hmc && edge_kind(model).is_none() {
            let z = levels::chain_z(model, subject, &sampler.warm.0, &sampler.warm.1);
            let schedule = sampler.schedule.as_ref();
            if let Some(p) = Posterior::at(model, subject, params, Some(&z), schedule, options) {
                let chain = Chain { z: p.mode.clone(), nll: f64::NAN, at: None };
                sampler.kernel = Kernel::Hmc(chain, p.l);
                return sampler;
            }
        }
        sampler.start_walk();
        sampler
    }

    /// Start the walk at the warm start, the EBE mode.
    fn start_walk(&mut self) {
        let (model, subject, params) = (self.model, self.subject, self.params);
        let Kernel::Walk(w) = &mut self.kernel else { return };
        let (omega, sigma, theta) = (&params.omega, &params.sigma.values, &params.theta);
        // The η-independent NLL inputs and the proposal buffers are built here, not per proposal.
        w.scratch.begin_subject(model, subject, theta, model.n_eta);
        (w.eta, w.kappas) = self.warm.clone();
        // Prior + observation likelihood: the baseline the MH acceptance ratio differences.
        let iov = params.omega_iov.as_ref();
        w.nll = if model.n_kappa > 0 {
            individual_nll_iov(model, subject, theta, &w.eta, &w.kappas, omega, iov, sigma)
        } else {
            individual_nll(model, subject, theta, &w.eta, omega, sigma)
        };
    }

    /// `k` independence Metropolis steps from the effects' own distribution, which `propose`
    /// draws on the chain's axes, `effects` being its `−ln p(z)` and `nll` `−ln p(y, z)`, each
    /// up to a constant: a point is taken with the probability of its likelihood over the
    /// current one's.
    pub(crate) fn independence(
        &mut self, k: usize, mut propose: impl FnMut(&mut StdRng) -> Option<Vec<f64>>,
        effects: impl Fn(&[f64]) -> f64, nll: impl Fn(&[f64]) -> f64,
    ) {
        let (model, subject) = (self.model, self.subject);
        // A transition leaves the value at the state it ends in.
        let (from, known) = match &self.kernel {
            Kernel::Hmc(chain, _) => (chain.z.clone(), chain.at.as_ref().map(|_| chain.nll)),
            Kernel::Walk(w) => (levels::chain_z(model, subject, &w.eta, &w.kappas), None),
        };
        let mut current = known.unwrap_or_else(|| nll(&from)) - effects(&from);
        let mut taken = None;
        for _ in 0..k {
            let Some(z) = propose(&mut self.rng) else { return };
            let value = nll(&z) - effects(&z);
            // A NaN is no `<`, so it rejects.
            if self.rng.random::<f64>().pln() < current - value {
                (current, taken) = (value, Some(z));
            }
        }
        let Some(z) = taken else { return };
        match &mut self.kernel {
            Kernel::Hmc(chain, _) => (chain.z, chain.at) = (z, None),
            Kernel::Walk(_) => {
                let z = levels::stacked(model, subject, &z);
                let (eta, kappas) = z.split_at(model.n_eta);
                let cells = kappas.chunks(model.n_kappa.max(1)).map(<[f64]>::to_vec).collect();
                self.warm = (eta.to_vec(), cells);
                self.start_walk();
            }
        }
    }

    /// The next draw, the occasion effects stacked behind the η.
    pub(crate) fn draw(&mut self) -> Vec<f64> {
        while self.sweep < self.burnin {
            self.step();
        }
        self.step();
        match &self.kernel {
            // One κ vector per cell, as the random walk stores them.
            Kernel::Hmc(chain, _) => {
                levels::stacked(self.model, self.subject, &chain.z).into_owned()
            }
            Kernel::Walk(w) => w.eta.iter().chain(w.kappas.iter().flatten()).copied().collect(),
        }
    }

    /// `∂U/∂z` at the last draw, from the transition that made it; `None` under the walk,
    /// which has none.
    pub(crate) fn gradient(&self) -> Option<&[f64]> {
        let Kernel::Hmc(chain, _) = &self.kernel else { return None };
        chain.at.as_ref().map(|(gradient, _)| gradient.as_slice())
    }

    /// The data term at the last draw, at the fit's residual errors and at `sigma`.
    pub(crate) fn data_at(&self, sigma: &[f64]) -> Option<(f64, f64)> {
        let Kernel::Hmc(chain, _) = &self.kernel else { return None };
        let (_, solve) = chain.at.as_ref()?;
        let (model, subject, theta) = (self.model, self.subject, &self.params.theta);
        let preds = solve.preds();
        let eta = &chain.z[..model.n_eta];
        let cov = model.residual_cov_theta(theta);
        let at = |sigma: &[f64]| {
            obs_nll_subject_from_preds(model, subject, &preds, theta, sigma, cov, eta)
        };
        Some((at(&self.params.sigma.values), at(sigma)))
    }

    fn step(&mut self) {
        let (model, subject, params) = (self.model, self.subject, self.params);
        if let Kernel::Hmc(chain, l) = &mut self.kernel {
            let target = Target::at(model, subject, params, self.schedule.as_ref(), false);
            // A chain keeps its gradient, so only the first call can find none, and nothing has
            // been drawn then: the walk takes over.
            if transition(chain, l, &target, &mut self.rng).is_some() {
                self.sweep += 1;
                return;
            }
            self.kernel = Kernel::Walk(Box::new(Walk::new(model.n_eta)));
            self.start_walk();
        }
        let Kernel::Walk(w) = &mut self.kernel else { return };
        let (theta, omega, sigma) = (&params.theta, &params.omega, &params.sigma.values);
        let omega_iov_opt = params.omega_iov.as_ref();
        let (n_eta, n_kappa) = (model.n_eta, model.n_kappa);
        let (n_mh_steps, n_cw_sweeps) = (self.n_mh_steps, self.n_cw_sweeps);
        // Kernel 1: block random-walk move (η | κ for IOV). The
        // kappas tuple is rebuilt inline so the immutable borrow of
        // `kappas` ends before the kappa kernel mutates it below.
        let (nb, nll_b) = mh_steps(
            &mut w.eta,
            w.nll,
            subject,
            model,
            theta,
            omega,
            sigma,
            w.step_block,
            None,
            &mut self.rng,
            n_mh_steps,
            &mut w.scratch,
            self.schedule.as_ref(),
            omega_iov_opt.map(|iov| (w.kappas.as_slice(), iov)),
        );
        w.nll = nll_b;
        w.acc_b += nb;
        w.prop_b += n_mh_steps;

        // Kernel 2: componentwise decorrelating sweep. Returns per-eta
        // acceptance counts; the total-proposal count is ignored in favour
        // of the per-eta `n_cw_sweeps` so each eta adapts on its own rate.
        if n_cw_sweeps > 0 {
            let (per_eta_nc, _n_prop_cw, nll_c) = mh_steps_componentwise(
                &mut w.eta,
                w.nll,
                subject,
                model,
                theta,
                omega,
                sigma,
                &w.step_cw,
                &self.cw_sd,
                &mut self.rng,
                n_cw_sweeps,
                &mut w.scratch,
                self.schedule.as_ref(),
                omega_iov_opt.map(|iov| (w.kappas.as_slice(), iov)),
            );
            w.nll = nll_c;
            for j in 0..n_eta {
                w.acc_c[j] += per_eta_nc[j];
            }
            w.prop_c += n_cw_sweeps;
        }

        // Kernel 3: per-occasion kappa move (IOV only).
        if n_kappa > 0 {
            if let Some(iov) = omega_iov_opt {
                let (nk, pk, nll_k) = mh_kappa_steps(
                    &mut w.kappas,
                    w.nll,
                    subject,
                    model,
                    theta,
                    &w.eta,
                    omega,
                    iov,
                    sigma,
                    w.step_kappa,
                    &mut self.rng,
                    self.schedule.as_ref(),
                    w.scratch.pk(),
                );
                w.nll = nll_k;
                w.acc_k += nk;
                w.prop_k += pk;
            }
        }

        // Adapt step scales during burn-in only, then freeze so the
        // retained draws come from a fixed (time-homogeneous) kernel.
        if self.sweep < self.burnin && (self.sweep + 1) % self.adapt_interval == 0 {
            adapt_scale(&mut w.step_block, w.acc_b, w.prop_b, 0.40);
            w.acc_b = 0;
            w.prop_b = 0;
            if n_cw_sweeps > 0 {
                // Per-eta adaptation toward the 1-D optimum (~0.44; Roberts
                // & Rosenthal 2001), mirroring the main loop's componentwise
                // adaptation including its 1e-6 floor (vs 0.01 for the block
                // kernel) so near-deterministic etas aren't over-stepped.
                for j in 0..n_eta {
                    let rate = w.acc_c[j] as f64 / w.prop_c.max(1) as f64;
                    if rate > 0.44 {
                        w.step_cw[j] = (w.step_cw[j] * 1.1).min(5.0);
                    } else {
                        w.step_cw[j] = (w.step_cw[j] * 0.9).max(1e-6);
                    }
                    w.acc_c[j] = 0;
                }
                w.prop_c = 0;
            }
            if n_kappa > 0 {
                adapt_scale(&mut w.step_kappa, w.acc_k, w.prop_k, 0.40);
                w.acc_k = 0;
                w.prop_k = 0;
            }
        }
        self.sweep += 1;
    }
}

impl Walk {
    fn new(n_eta: usize) -> Self {
        Self {
            eta: Vec::new(),
            kappas: Vec::new(),
            nll: f64::NAN,
            scratch: MhScratch::default(),
            // Block init matches the main SAEM loop (0.3, not the block target 0.40).
            // The componentwise kernel adapts a *per-eta* scale (one coordinate at a
            // time), mirroring the main loop's `cw_step_scales[i]`.
            step_block: 0.3,
            step_cw: vec![1.0; n_eta],
            step_kappa: 0.3,
            acc_b: 0,
            prop_b: 0,
            acc_c: vec![0; n_eta],
            prop_c: 0,
            acc_k: 0,
            prop_k: 0,
        }
    }
}

/// Run the conditional-distribution pass at fixed population parameters.
///
/// `params` must carry the converged θ̂/Ω̂/σ̂ (and Ω̂_iov for IOV models).
/// `warm_etas[i]` is subject `i`'s EBE mode (used to warm-start its chain);
/// `warm_kappas[i]` is its per-occasion kappa EBEs (empty inner vec for
/// non-IOV models). Both must have length `n_subjects`.
pub fn run_conditional_distribution(
    model: &CompiledModel, population: &Population, params: &ModelParameters,
    warm_etas: &[DVector<f64>], warm_kappas: &[Vec<DVector<f64>>], options: &FitOptions,
) -> CondDist {
    conditional_distribution(model, population, params, None, warm_etas, warm_kappas, options).0
}

/// Distribution-based η-shrinkage: 1 - sampleSD_i(cond_mean[i][j]) / √Ω_jj.
/// Uses the N−1 sample SD of the per-subject conditional means (matches the
/// `var()` convention saemix uses for its shrinkage). NaN with < 2 subjects.
pub(crate) fn shrinkage(
    model: &CompiledModel, params: &ModelParameters, maps: &[Option<EtaDistribution>],
    cond_mean: &[Vec<f64>],
) -> Vec<f64> {
    let n_subjects = cond_mean.len();
    (0..cond_mean.first().map_or(0, Vec::len))
        .map(|j| {
            if n_subjects < 2 {
                return f64::NAN;
            }
            // Return NaN for degenerate Ω_jj — parity with mode-based shrinkage_eta, which
            // for a mixture also reads the base Ω.
            if params.omega.matrix[(j, j)] < SAEM_OMEGA_DIAG_FLOOR {
                return f64::NAN;
            }
            let m: f64 = cond_mean.iter().map(|cm| cm[j]).sum::<f64>() / n_subjects as f64;
            let var: f64 = cond_mean.iter().map(|cm| (cm[j] - m).powi(2)).sum::<f64>()
                / (n_subjects - 1) as f64;
            // A `density` ETA's means are effects: against the effect's prior SD (NaN
            // where it has none in closed form).
            let omega_sd = match maps.get(j).and_then(Option::as_ref) {
                Some(d) => crate::stats::eta_density::effect_sd(
                    d,
                    params.omega.matrix[(j, j)],
                    model,
                    &params.theta,
                ),
                None => params.omega.matrix[(j, j)].sqrt(),
            };
            1.0 - var.sqrt() / omega_sd
        })
        .collect()
}

/// [`run_conditional_distribution`] and its warnings. `mixest`: a mixture's most likely class per
/// subject, in which the subject is sampled, as its mode is reported.
pub(crate) fn conditional_distribution(
    model: &CompiledModel, population: &Population, params: &ModelParameters,
    mixest: Option<&[usize]>, warm_etas: &[DVector<f64>], warm_kappas: &[Vec<DVector<f64>>],
    options: &FitOptions,
) -> (CondDist, Vec<String>) {
    let n_eta = model.n_eta;
    let maps = crate::stats::eta_density::model_effect_maps(model, &params.theta);

    let nsamp = options.saem_conddist_nsamp.max(1);
    let burnin = options.saem_conddist_burnin;
    let keep = options.saem_conddist_keep_samples;
    let by_class: Vec<ModelParameters> = mixest.map_or_else(Vec::new, |_| {
        let n_classes = params.mixture.as_ref().map_or(0, |m| m.omega.len());
        (0..n_classes).map(|c| class_params(params, c)).collect()
    });
    let variances = |o: &OmegaMatrix| -> Vec<bool> {
        o.matrix.diagonal().iter().map(|&v| v >= SAEM_OMEGA_DIAG_FLOOR).collect()
    };
    let mut varies = variances(&params.omega);
    varies.extend(params.omega_iov.as_ref().map(variances).unwrap_or_default());

    let results: Vec<SubjResult> = crate::par::map(population.subjects.len(), |i| {
        let class = mixest.map(|c| c[i]);
        let _class = class.map(|c| MixtureClassGuard::enter(c + 1));
        let params = class.map_or(params, |c| &by_class[c]);
        let kappas = warm_kappas.get(i).map_or(&[][..], Vec::as_slice);
        #[rustfmt::skip]
        let mut chain = Sampler::new(
            model, population, i, params, &warm_etas[i], kappas, options, CONDDIST_STREAM_TAG,
        );
        let mut draws = Draws::new(&maps, n_eta, nsamp, keep);
        for _ in 0..nsamp {
            draws.push(&chain.draw());
        }
        draws.finish(&varies)
    });

    let warnings = ess_warning(results.iter().map(|r| r.ess), nsamp);

    let cond_mean: Vec<Vec<f64>> = results.iter().map(|r| r.mean.clone()).collect();
    let cond_sd: Vec<Vec<f64>> = results.iter().map(|r| r.sd.clone()).collect();
    let samples: Vec<Vec<Vec<f64>>> = results.into_iter().map(|r| r.samples).collect();

    let shrinkage = shrinkage(model, params, &maps, &cond_mean);

    (CondDist { cond_mean, cond_sd, samples, shrinkage, nsamp, burnin }, warnings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::test_helpers::analytical_model;
    use crate::types::{DoseEvent, GradientMethod, SaemKernel};

    fn one_subject() -> Subject {
        Subject {
            id: "1".into(),
            doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
            obs_times: vec![1.0, 4.0, 8.0],
            observations: vec![5.0, 3.0, 1.5],
            obs_cmts: vec![1, 1, 1],
            cens: vec![0, 0, 0],
            ..Default::default()
        }
    }

    /// With an (almost) uninformative likelihood — residual error blown up so
    /// the observation term is nearly flat in η — the conditional distribution
    /// must collapse onto the prior `N(0, Ω)`: conditional mean ≈ 0 and
    /// conditional SD ≈ √Ω_jj. This is the canonical correctness check for the
    /// accumulator (saemix uses the same prior-recovery argument).
    #[test]
    fn uninformative_likelihood_recovers_prior() {
        let model = analytical_model(GradientMethod::Auto);
        let mut params = model.default_params.clone();
        // Flatten the observation likelihood: huge residual variance ⇒ posterior
        // ≈ prior, independent of the data.
        for s in params.sigma.values.iter_mut() {
            *s = 1.0e6;
        }

        let population = Population {
            subjects: vec![one_subject()],
            covariate_names: Vec::new(),
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };

        let n_eta = model.n_eta;
        let warm_etas = vec![DVector::zeros(n_eta)];
        let warm_kappas = vec![Vec::new()];

        let mut opts = FitOptions::default();
        opts.saem_conddist = true;
        opts.saem_conddist_nsamp = 4000;
        opts.saem_conddist_burnin = 400;
        opts.saem_adapt_interval = 50;
        opts.saem_seed = Some(1);

        let cd = run_conditional_distribution(
            &model,
            &population,
            &params,
            &warm_etas,
            &warm_kappas,
            &opts,
        );

        assert_eq!(cd.cond_mean.len(), 1);
        assert_eq!(cd.cond_sd[0].len(), n_eta);
        for j in 0..n_eta {
            let prior_sd = params.omega.matrix[(j, j)].sqrt();
            // Conditional mean near the prior mean (0). Loose tolerance: a flat
            // likelihood still leaves MC error over a finite chain.
            assert!(
                cd.cond_mean[0][j].abs() < 0.35 * prior_sd.max(1.0),
                "eta {j}: conditional mean {} not near prior mean 0 (prior_sd {prior_sd})",
                cd.cond_mean[0][j]
            );
            // Conditional SD near the prior SD (within 30%).
            let rel = (cd.cond_sd[0][j] - prior_sd).abs() / prior_sd;
            assert!(
                rel < 0.30,
                "eta {j}: conditional SD {} not near prior SD {prior_sd} (rel {rel:.3})",
                cd.cond_sd[0][j]
            );
        }
    }

    /// The adaptation path must actually move step scales when burnin >= 10.
    /// Prior to the fix the conddist adapt_interval was borrowed from
    /// saem_adapt_interval (default 50), so with burnin < 50 adaptation never
    /// fired and step scales stayed at their initial values.
    #[test]
    fn step_scales_adapt_during_burnin() {
        // We can't directly observe step_block, but we can verify that the chain
        // produces finite, non-degenerate SD estimates even from a cold start —
        // which only happens when the scales actually adapt away from 0.3 for
        // an informative likelihood. Use a small burn-in that the old code
        // (adapt_interval=50, burnin=20) would never have adapted in.
        let model = analytical_model(GradientMethod::Auto);
        let params = model.default_params.clone();
        let population = Population {
            subjects: vec![one_subject()],
            covariate_names: Vec::new(),
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        let warm_etas = vec![DVector::zeros(model.n_eta)];
        let warm_kappas = vec![Vec::new()];

        let mut opts = FitOptions::default();
        opts.saem_conddist = true;
        opts.saem_conddist_nsamp = 200;
        opts.saem_conddist_burnin = 20; // adapt_interval now = max(1, 20/10) = 2
        opts.saem_adapt_interval = 50; // must NOT gate adaptation (old bug)
        opts.saem_seed = Some(3);

        let cd = run_conditional_distribution(
            &model,
            &population,
            &params,
            &warm_etas,
            &warm_kappas,
            &opts,
        );
        // All SDs must be positive (chains mixed), not NaN or zero.
        for j in 0..model.n_eta {
            assert!(
                cd.cond_sd[0][j] > 0.0 && cd.cond_sd[0][j].is_finite(),
                "eta {j}: cond_sd {} not positive-finite (adaptation may not have fired)",
                cd.cond_sd[0][j]
            );
        }
    }

    /// `keep_samples = false` (the default) must not retain any draws, while
    /// `true` retains exactly `nsamp` per subject.
    #[test]
    fn keep_samples_flag_controls_retention() {
        let model = analytical_model(GradientMethod::Auto);
        let params = model.default_params.clone();
        let population = Population {
            subjects: vec![one_subject()],
            covariate_names: Vec::new(),
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        let warm_etas = vec![DVector::zeros(model.n_eta)];
        let warm_kappas = vec![Vec::new()];

        let mut opts = FitOptions::default();
        opts.saem_conddist = true;
        opts.saem_conddist_nsamp = 100;
        opts.saem_conddist_burnin = 10;
        opts.saem_seed = Some(7);

        let cd = run_conditional_distribution(
            &model,
            &population,
            &params,
            &warm_etas,
            &warm_kappas,
            &opts,
        );
        assert!(cd.samples[0].is_empty(), "samples retained despite keep=false");

        opts.saem_conddist_keep_samples = true;
        let cd2 = run_conditional_distribution(
            &model,
            &population,
            &params,
            &warm_etas,
            &warm_kappas,
            &opts,
        );
        assert_eq!(cd2.samples[0].len(), 100, "expected nsamp retained draws");
        assert_eq!(cd2.samples[0][0].len(), model.n_eta);
    }

    /// Under `saem_kernel = hmc` the pass samples with hmc's transition: its mean and SD are
    /// those of quadrature on a sparse subject, and a subject without a gradient gets the
    /// walk's draws bit for bit.
    #[test]
    fn hmc_draws_match_quadrature_and_the_walk_serves_without_a_gradient() {
        let model = crate::types::test_helpers::parsed_analytical_model(GradientMethod::Auto);
        let params = model.default_params.clone();
        let mut subject = one_subject();
        subject.obs_times = vec![4.0, 12.0];
        subject.observations = vec![3.0, 1.5];
        subject.obs_cmts = vec![1, 1];
        subject.cens = vec![0, 0];
        let run = |subject: &Subject, kernel: SaemKernel| {
            let population = Population {
                subjects: vec![subject.clone()],
                covariate_names: Vec::new(),
                dv_column: "DV".into(),
                input_columns: vec![],
                exclusions: None,
                warnings: vec![],
            };
            let opts = FitOptions {
                saem_kernel: kernel,
                saem_conddist_nsamp: 4000,
                saem_conddist_keep_samples: true,
                saem_seed: Some(5),
                ..Default::default()
            };
            run_conditional_distribution(
                &model,
                &population,
                &params,
                &[DVector::zeros(1)],
                &[Vec::new()],
                &opts,
            )
        };

        // The posterior on a grid.
        let grid: Vec<(f64, f64)> = (-4000..=4000)
            .map(|k| {
                let e = k as f64 * 5e-4;
                let (theta, sigma) = (&params.theta, &params.sigma.values);
                (e, individual_nll(&model, &subject, theta, &[e], &params.omega, sigma))
            })
            .collect();
        // nan-ok: a NaN weight makes the moments NaN, which fails the bounds below.
        let low = grid.iter().fold(f64::INFINITY, |a, g| a.min(g.1));
        let moment = |f: &dyn Fn(f64) -> f64| {
            grid.iter().map(|&(e, nll)| f(e) * (low - nll).exp()).sum::<f64>()
        };
        let mass = moment(&|_| 1.0);
        let mean = moment(&|e| e) / mass;
        let sd = (moment(&|e| (e - mean).powi(2)) / mass).sqrt();

        let hmc = run(&subject, SaemKernel::Hmc);
        let walk = run(&subject, SaemKernel::RandomWalk);
        assert_ne!(hmc.samples, walk.samples, "hmc served by the walk");
        let (dm, ds) = ((hmc.cond_mean[0][0] - mean) / sd, hmc.cond_sd[0][0] / sd - 1.0);
        println!("mean {mean} sd {sd}: errors {dm} (in SD) and {ds} (relative)");
        assert!(dm.abs() < 0.06 && ds.abs() < 0.05, "{dm} {ds}");

        subject.id = "no gradient after 0 conddist".into();
        let without = run(&subject, SaemKernel::Hmc);
        assert_eq!(without.samples, run(&subject, SaemKernel::RandomWalk).samples);
    }

    /// A density that ends where it is positive is sampled by the walk under `saem_kernel = hmc`
    /// too, as the fit samples it.
    #[test]
    fn a_density_with_a_positive_edge_keeps_the_walk() {
        let model = crate::parser::model_parser::parse_model_string(
            "[parameters]\n  theta TVCL(0.5, 0.01, 100.0)\n  theta TVV(10.0, 0.1, 500.0)\n  \
             omega ETA_CL ~ 0.09 density uniform\n  sigma ADD ~ 0.5 (sd)\n\
             [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n\
             [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ additive(ADD)\n",
        )
        .expect("the model parses");
        let population = Population {
            subjects: vec![one_subject()],
            covariate_names: Vec::new(),
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        let run = |kernel: SaemKernel| {
            let opts = FitOptions {
                saem_kernel: kernel,
                saem_conddist_nsamp: 50,
                saem_conddist_keep_samples: true,
                saem_seed: Some(5),
                ..Default::default()
            };
            let (params, warm) = (&model.default_params, [DVector::zeros(1)]);
            run_conditional_distribution(&model, &population, params, &warm, &[Vec::new()], &opts)
                .samples
        };
        assert_eq!(run(SaemKernel::Hmc), run(SaemKernel::RandomWalk));
    }

    /// A mixture's subject is sampled in its class, under both kernels, against quadrature with
    /// that class's Ω and σ; a chain that mixes raises no warning, also at the default 200 draws.
    /// The residual error leaves the prior its say: under the base Ω the posterior is half as wide.
    #[test]
    fn mixture_subject_is_sampled_in_its_class_and_few_draws_warn() {
        let model = crate::parser::model_parser::parse_model_string(
            "[parameters]\n  theta TVCL1(0.5, 0.01, 100.0)\n  theta TVCL2(2.0, 0.01, 100.0)\n  \
             theta TVV(10.0, 0.1, 500.0)\n  theta MIXL(0.0, -10.0, 10.0)\n  omega ETA_CL ~ 0.02\n  \
             sigma ADD ~ 1.5 (sd)\n[mixture]\n  nsub = 2\n  logit(1) = MIXL\n  \
             omega(2) ETA_CL ~ 0.3\n[individual_parameters]\n  \
             CL = if (MIXNUM == 1) TVCL1 * exp(ETA_CL) else TVCL2 * exp(ETA_CL)\n  V = TVV\n\
             [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ additive(ADD)\n",
        )
        .expect("mixture model parses");
        let params = model.default_params.clone();
        let mut subject = one_subject();
        subject.obs_times = vec![2.0, 6.0];
        subject.observations = vec![6.5, 3.0];
        subject.obs_cmts = vec![1, 1];
        subject.cens = vec![0, 0];
        let population = Population {
            subjects: vec![subject.clone()],
            covariate_names: Vec::new(),
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };

        let class = class_params(&params, 1);
        let _class = MixtureClassGuard::enter(2);
        let grid: Vec<(f64, f64)> = (-6000..=6000)
            .map(|k| {
                let e = k as f64 * 5e-4;
                let sigma = &class.sigma.values;
                (e, individual_nll(&model, &subject, &class.theta, &[e], &class.omega, sigma))
            })
            .collect();
        drop(_class);
        // nan-ok: a NaN weight makes the moments NaN, which fails the bounds below.
        let low = grid.iter().fold(f64::INFINITY, |a, g| a.min(g.1));
        let moment = |f: &dyn Fn(f64) -> f64| {
            grid.iter().map(|&(e, nll)| f(e) * (low - nll).exp()).sum::<f64>()
        };
        let mass = moment(&|_| 1.0);
        let mean = moment(&|e| e) / mass;
        let sd = (moment(&|e| (e - mean).powi(2)) / mass).sqrt();

        for kernel in [SaemKernel::Hmc, SaemKernel::RandomWalk] {
            let mut opts = FitOptions {
                saem_kernel: kernel,
                saem_conddist_nsamp: 20_000,
                saem_seed: Some(5),
                ..Default::default()
            };
            let run = |opts: &FitOptions| {
                conditional_distribution(
                    &model,
                    &population,
                    &params,
                    Some(&[1]),
                    &[DVector::zeros(1)],
                    &[Vec::new()],
                    opts,
                )
            };
            let (cd, warnings) = run(&opts);
            let (dm, ds) = ((cd.cond_mean[0][0] - mean) / sd, cd.cond_sd[0][0] / sd - 1.0);
            println!("{kernel:?}: mean {mean} sd {sd}: errors {dm} {ds}");
            assert!(dm.abs() < 0.08 && ds.abs() < 0.06, "{kernel:?}: {dm} {ds}");
            assert!(warnings.is_empty(), "{warnings:?}");
            opts.saem_conddist_nsamp = 200;
            let (_, warnings) = run(&opts);
            assert!(warnings.is_empty(), "{kernel:?}: {warnings:?}");
        }
    }

    /// The warning counts the occasion effects too: an occasion effect that does not move is
    /// named although every η mixes.
    #[test]
    fn a_stuck_occasion_effect_is_warned_about() {
        use rand::RngExt;
        let mixing = |kappa_moves: bool| {
            let mut draws = Draws::new(&[], 1, 200, false);
            let mut rng = StdRng::seed_from_u64(3);
            for _ in 0..200 {
                let kappa = if kappa_moves { rng.random::<f64>() } else { 0.5 };
                draws.push(&[rng.random::<f64>(), kappa]);
            }
            draws.finish(&[true, true]).ess
        };
        let (moving, stuck) = (mixing(true), mixing(false));
        assert!(ess_warning([moving].into_iter(), 200).is_empty(), "{moving}");
        let warnings = ess_warning([moving, stuck].into_iter(), 200);
        assert!(warnings[0].contains("in 1 of 2 subjects"), "{warnings:?}");
        assert!(warnings[0].contains("the smallest of all is 0"), "{warnings:?}");
    }
}
