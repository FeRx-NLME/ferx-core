//! The FOCE/FOCEI subject objective `F` and the inner objective `l`, written once over a
//! generic numeric type, as functions of the predictions `f`, their η-sensitivities
//! `G = ∂f/∂η`, `η`, and the population parameters the likelihood reads ([`ParT`]: Ω by
//! its Cholesky factor, σ, `block_sigma` ρ, the serial ρ, θ for FREM rows).
//!
//! The adjoint gradient (`sens::ode_provider::adjoint`) records them into a kernel plan
//! (`ode_adjoint_kernel`) whose leaves are every input, so one multi-seed reverse gives
//! `Ψ = F − wᵀ∇_η l`'s partials with respect to every input, with no hand-derived seeds or
//! finite differences.
//!
//! Every formula mirrors the f64 production objective term for term:
//! * FOCEI, diagonal residual: `foce_subject_nll_interaction` / `gaussian_foce_accum`,
//!   `H̃ = Σ aᵀa/V + ½·c̃ᵀc̃ + cens_hess + Ω⁻¹` ([`focei_f_grad`]: one dual pass per row
//!   gives both `F` and `∇_η l`);
//! * FOCEI, dense residual: `foce_subject_nll_interaction_dense`,
//!   `H̃ = GᵀR⁻¹G + ½B + Ω⁻¹`, `B_kl = tr(R⁻¹∂_kR R⁻¹∂_lR)`;
//! * FOCE: `foce_subject_nll_standard_cov`'s Sheiner–Beal marginal ([`foce_f`]);
//! * the inner `l` the EBE minimises (`individual_nll_into_prepared_with_schedule_frozen`),
//!   conditional or with FOCE's frozen variance ([`inner_l`], [`inner_grad`]).
//!
//! The objective-identity, parity and reconverged-FD tests pin that correspondence. On
//! the dense path, `∂R/∂η_k` is not hand-derived: `R` is built over an η-dual whose
//! predictions carry `G`, so its tangents are exactly `Σ_m G_mk ∂R/∂f_m`.
#![allow(clippy::needless_range_loop)]

use crate::cold_sort::ColdSort;
use crate::sens::jet::DualT;
use crate::sens::linsolve::structural_zero;
#[cfg(test)]
use crate::sens::num::NonRecording;
use crate::sens::num::{wsum3, BranchCmp, PkNum};
use crate::stats::orthant::Structure;
use crate::stats::residual_error::{
    coupled_entries, couples_rows, coupling_terms, eval_fmag, slot_fmag, Coupling, LoadingForm,
    RBlocks, ResidualCov,
};
use crate::types::{CompiledModel, ModelParameters, Subject};

/// The population parameters the likelihood reads directly, as kernel values: Ω (by
/// its Cholesky factor, with the `Ω⁻¹` and `log|Ω|` built from it), σ, the
/// `block_sigma` ρ's (in `residual_correlations` order), the serial-correlation ρ, and
/// θ where it enters the likelihood directly (FREM pseudo-predictions).
#[derive(Clone)]
pub struct ParT<T> {
    pub omega: OmegaT<T>,
    pub sigma: Vec<T>,
    pub rho: Vec<T>,
    pub serial_rho: Option<T>,
    pub theta: Vec<T>,
    /// Per observation, the custom residual magnitude row (`RuvMagnitude::eval_obs`'s
    /// layout: σ-slot multipliers, then exponents under a `power(...)` form), as functions
    /// of `θ`; `None` without a custom magnitude.
    pub ruv_mult: Option<Vec<Vec<T>>>,
}

/// Ω as kernel values: the lower Cholesky factor `L` (`Ω = LLᵀ`, the packed parameters),
/// and `Ω⁻¹ = L⁻ᵀL⁻¹`, `log|Ω| = 2Σ ln L_kk` computed from it on `T`.
#[derive(Clone)]
pub struct OmegaT<T> {
    pub chol: Vec<Vec<T>>,
    pub inv: Vec<Vec<T>>,
    pub log_det: T,
}

/// Widths [`OmegaT::from_chol_cached`] keeps a factorisation for, per thread.
const OMEGA_CACHE_WIDTHS: usize = 8;

thread_local! {
    /// The Ω [`OmegaT::from_chol_cached`] last factored at each width: Ω is one matrix for a
    /// whole outer evaluation, so every subject on a thread after the first reuses its inverse
    /// — also when the subjects' stacked widths differ (IOV with unequal occasion counts), as
    /// a single entry would miss on every alternation.
    static OMEGA_CACHE: std::cell::RefCell<Vec<OmegaT<f64>>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Factorisations the cache had to compute (test seam).
    #[cfg(any(test, feature = "test-support"))]
    static OMEGA_MISSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl OmegaT<f64> {
    /// [`Self::from_chol`], reusing the `Ω⁻¹` and `log|Ω|` last formed at this width when `chol`
    /// is bit-for-bit the (square) factor they were formed from (`from_chol` is a function of
    /// `chol` alone, so the reuse returns exactly what it would compute).
    pub fn from_chol_cached(chol: Vec<Vec<f64>>) -> Option<Self> {
        OMEGA_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            let at = c.iter().position(|o| o.chol.len() == chol.len());
            if let Some(o) = at.map(|i| &c[i]).filter(|o| {
                o.chol
                    .iter()
                    .zip(&chol)
                    .all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()))
            }) {
                return Some(OmegaT { chol, inv: o.inv.clone(), log_det: o.log_det });
            }
            #[cfg(any(test, feature = "test-support"))]
            OMEGA_MISSES.with(|m| m.set(m.get() + 1));
            let o = Self::from_chol(chol)?;
            match at {
                Some(i) => c[i] = o.clone(),
                None => {
                    if c.len() == OMEGA_CACHE_WIDTHS {
                        c.swap_remove(0);
                    }
                    c.push(o.clone());
                }
            }
            Some(o)
        })
    }
}

/// `Σ a·x·y` over the terms with no structurally zero factor: across the blocks of Ω (every
/// occasion's κ, under IOV) most have one, and a recording would carry them all.
fn live_sum<T: PkNum>(terms: impl Iterator<Item = (T, T, T)>) -> T {
    wsum3(0.0, terms.filter(|&(a, x, y)| ![a, x, y].into_iter().any(structural_zero)))
}

impl<T: PkNum> OmegaT<T> {
    pub fn from_chol(chol: Vec<Vec<T>>) -> Option<Self> {
        let n = chol.len();
        let c = |x: f64| T::from_f64(x);
        // L⁻¹, lower triangular, by forward substitution.
        let mut li = vec![vec![c(0.0); n]; n];
        for i in 0..n {
            if !chol[i][i].br_cmp_c(BranchCmp::Gt, 0.0) {
                return None;
            }
            li[i][i] = c(1.0) / chol[i][i];
            for j in 0..i {
                let s = live_sum((j..i).map(|k| (c(1.0), chol[i][k], li[k][j])));
                if !structural_zero(s) {
                    li[i][j] = -s / chol[i][i];
                }
            }
        }
        let mut inv = vec![vec![c(0.0); n]; n];
        for a in 0..n {
            for b in 0..=a {
                let e = live_sum((a..n).map(|k| (c(1.0), li[k][a], li[k][b])));
                inv[a][b] = e;
                inv[b][a] = e;
            }
        }
        let mut log_det = c(0.0);
        for k in 0..n {
            log_det = log_det + c(2.0) * chol[k][k].ln();
        }
        Some(OmegaT { chol, inv, log_det })
    }
}

impl ParT<f64> {
    pub fn of(model: &CompiledModel, subject: &Subject, params: &ModelParameters) -> Self {
        let n = params.omega.chol.nrows();
        let l = &params.omega.chol;
        Self::of_with_omega(
            model,
            subject,
            params,
            OmegaT {
                chol: (0..n).map(|r| (0..n).map(|c| l[(r, c)]).collect()).collect(),
                inv: (0..n).map(|r| (0..n).map(|c| params.omega.inv[(r, c)]).collect()).collect(),
                log_det: params.omega.log_det,
            },
        )
    }

    /// [`Self::of`] with Ω given (the stacked prior's factor, [`OmegaT::from_chol`]): the
    /// params' own Ω is not copied just to be replaced.
    pub fn of_with_omega(
        model: &CompiledModel, subject: &Subject, params: &ModelParameters, omega: OmegaT<f64>,
    ) -> Self {
        ParT {
            omega,
            sigma: params.sigma.values.clone(),
            rho: params.residual_correlations.iter().map(|c| c.rho).collect(),
            serial_rho: model
                .residual_serial
                .as_ref()
                .map(|s| params.theta.get(s.rho_theta).copied().unwrap_or(f64::NAN)),
            theta: params.theta.clone(),
            ruv_mult: model.ruv_obs_mult(subject, &params.theta),
        }
    }
}

impl<T> ParT<T> {
    /// `Ω⁻¹` for `n` random effects. A [`ParT`] from [`Self::map_rows`] / [`Self::wrap_rows`]
    /// does not carry it, and reading one there would index an empty matrix (or, where the
    /// width came from it, silently loop over nothing): fail with the cause instead.
    #[inline]
    pub fn omega_inv(&self, n: usize) -> &Vec<Vec<T>> {
        assert!(
            self.omega.inv.len() >= n,
            "Ω⁻¹ has {} rows, {n} needed: a ParT from map_rows/wrap_rows carries no Ω",
            self.omega.inv.len()
        );
        &self.omega.inv
    }

    /// `L` (`Ω = LLᵀ`) for `n` random effects; see [`Self::omega_inv`].
    #[inline]
    pub fn omega_chol(&self, n: usize) -> &Vec<Vec<T>> {
        assert!(
            self.omega.chol.len() >= n,
            "Ω's factor has {} rows, {n} needed: a ParT from map_rows/wrap_rows carries no Ω",
            self.omega.chol.len()
        );
        &self.omega.chol
    }
}

impl<T: Copy> ParT<T> {
    /// The same parameters through `f` (lifting to a dual over `T`, say).
    pub fn map<U: Copy>(&self, f: impl Fn(T) -> U) -> ParT<U> {
        let mm = |m: &Vec<Vec<T>>| m.iter().map(|r| r.iter().map(|&x| f(x)).collect()).collect();
        ParT {
            omega: OmegaT {
                chol: mm(&self.omega.chol),
                inv: mm(&self.omega.inv),
                log_det: f(self.omega.log_det),
            },
            sigma: self.sigma.iter().map(|&x| f(x)).collect(),
            rho: self.rho.iter().map(|&x| f(x)).collect(),
            serial_rho: self.serial_rho.map(&f),
            theta: self.theta.iter().map(|&x| f(x)).collect(),
            ruv_mult: self
                .ruv_mult
                .as_ref()
                .map(|m| m.iter().map(|r| r.iter().map(|&x| f(x)).collect()).collect()),
        }
    }
}

impl<T: Copy> ParT<T> {
    /// [`Self::map`] without Ω's factor and inverse (only `log|Ω|` is carried): for the row
    /// passes, which read σ, ρ, θ and the RUV multipliers but never Ω (the prior is scored
    /// from the unlifted `ParT`). Saves the `2n + 2` allocations of lifting Ω at every call.
    pub fn map_rows<U: Copy>(&self, f: impl Fn(T) -> U) -> ParT<U> {
        ParT {
            omega: OmegaT { chol: Vec::new(), inv: Vec::new(), log_det: f(self.omega.log_det) },
            sigma: self.sigma.iter().map(|&x| f(x)).collect(),
            rho: self.rho.iter().map(|&x| f(x)).collect(),
            serial_rho: self.serial_rho.map(&f),
            theta: self.theta.iter().map(|&x| f(x)).collect(),
            ruv_mult: self
                .ruv_mult
                .as_ref()
                .map(|m| m.iter().map(|r| r.iter().map(|&x| f(x)).collect()).collect()),
        }
    }
}

impl<T: PkNum> ParT<T> {
    /// Lift to a first-order dual over `T` (constant in the dual's directions).
    pub fn wrap<const K: usize>(&self) -> ParT<DualT<K, T>> {
        self.map(|x| DualT { v: x, g: [T::from_f64(0.0); K] })
    }

    /// [`Self::wrap`] for the row passes ([`Self::map_rows`]): Ω is not lifted.
    pub fn wrap_rows<const K: usize>(&self) -> ParT<DualT<K, T>> {
        self.map_rows(|x| DualT { v: x, g: [T::from_f64(0.0); K] })
    }
}

/// Subject-static inputs of the kernel at one parameter set.
pub struct LikCtx<'a> {
    pub model: &'a CompiledModel,
    pub subject: &'a Subject,
    pub params: &'a ModelParameters,
    pub cov: ResidualCov<'a>,
    /// Per row, its dispatch key (`ErrorSpec::obs_keys`: borrowed from the subject unless an
    /// endpoint selector computes it). A row's σ-loading shape is a function of its key alone
    /// (`ErrorSpec::sigma_loading_shape`), read on access, so building the context allocates
    /// nothing per row — it is built for every subject at every gradient.
    keys: std::borrow::Cow<'a, [usize]>,
    /// An SDE subject: the kernel's `f`/`g` (and `q`) carry `2n` rows, the `n` predictions then
    /// the EKF's per-observation process-noise variances `p_obs` with their η-jets, and each
    /// row's variance is the residual one plus its `p_obs` (`ekf_rows`).
    pub sde: bool,
    /// The density groups over the vector the kernel's prior reads (#1716): the BSV groups,
    /// and under IOV each κ group per occasion of this subject (`stacked_groups`).
    pub(crate) densities: std::borrow::Cow<'a, [crate::stats::eta_density::EtaDensity]>,
    /// [`Self::coupled_entries`], found on first use.
    entries: std::cell::OnceCell<Option<Vec<(usize, usize, Coupling)>>>,
    couples: std::cell::OnceCell<bool>,
}

/// The most σ loadings one row has: the residual-error owner's bound.
const MAX_LOADINGS: usize = crate::stats::residual_error::MAX_SIGMA_LOADINGS;

/// [`row_loadings_g`] of a row on endpoint `key` of an SDE model, whose rows have one shape.
pub(crate) fn serial_loadings<T: PkNum>(
    model: &CompiledModel, key: usize, n_sigma: usize, f: T, mult: Option<&[T]>,
) -> Vec<(usize, T)> {
    let (loads, n) = row_loadings_g(&model.error_spec, key, n_sigma, n_sigma, f, mult);
    loads[..n].to_vec()
}

/// A row's σ loadings at prediction `f`, as generic values: a constant slot's
/// `1`, a proportional slot's `f` — raised to `sign(f)·|f|^p` under a
/// `power(...)` exponent — and a `LogCombined` additive slot's `exp(−f)` (#2729),
/// each times a prediction-reading magnitude `h(f)` when the row's tail carries one
/// (#3121) and the custom magnitude multiplier `mult` (the row from
/// `RuvMagnitude::eval_subject_obs_g`; `None` reads as all ones). The same
/// loadings as `ErrorSpec::scaled_loadings`, built in `T` arithmetic so every order
/// of derivative in `f`, `θ` and `η` is exact without a hand-written rule. Returned
/// in a fixed buffer with its length (no allocation per row).
///
/// A free function so the likelihood kernel and the SDE recorder's Kalman `R`
/// (`ode_adjoint::record_sde_rows`, #3126) share one definition of the row. `n_shape` sizes the
/// loading shape (the model's σ count), `n_sigma` the exponent half of `mult`.
pub(crate) fn row_loadings_g<T: PkNum>(
    spec: &crate::types::ErrorSpec, key: usize, n_shape: usize, n_sigma: usize, f: T,
    mult: Option<&[T]>,
) -> ([(usize, T); MAX_LOADINGS], usize) {
    let mut out = [(0usize, T::from_f64(0.0)); MAX_LOADINGS];
    let shape = spec.loading_shape(key, n_shape);
    let len = shape.len();
    for (o, &(idx, form)) in out.iter_mut().zip(shape.iter()) {
        let c = if form == LoadingForm::Prop {
            // `slot_exponent`: the exponent half of the row, when present.
            match mult.filter(|m| m.len() >= 2 * n_sigma).map(|m| m[n_sigma + idx]) {
                Some(pw) if pw.br_cmp_c(BranchCmp::Ne, 1.0) => {
                    if f.br_cmp_c(BranchCmp::Eq, 0.0) {
                        T::from_f64(0.0)
                    } else {
                        let sign = if f.br_cmp_c(BranchCmp::Lt, 0.0) { -1.0 } else { 1.0 };
                        T::from_f64(sign) * f.abs().pow(pw)
                    }
                }
                _ => form.coeff_g(f),
            }
        } else {
            form.coeff_g(f)
        };
        let m = mult.and_then(|m| m.get(idx).copied()).unwrap_or(T::from_f64(1.0));
        // A prediction-reading magnitude `h(f)` (#3121), in `T`: its `f`-, θ- and
        // η-derivatives come from the types, as every other loading's do.
        let c = match mult.and_then(|m| slot_fmag(m, n_sigma, idx)) {
            Some(prog) => eval_fmag(prog, |a| a, f) * c,
            None => c,
        };
        *o = (idx, m * c);
    }
    (out, len)
}

impl<'a> LikCtx<'a> {
    pub fn new(
        model: &'a CompiledModel, subject: &'a Subject, params: &'a ModelParameters,
    ) -> Self {
        let keys = model.error_spec.obs_keys(subject);
        let cov = model.residual_cov_with(&params.residual_correlations, &params.theta);
        let densities = crate::stats::eta_density::subject_groups(model, subject);
        LikCtx {
            model,
            subject,
            params,
            cov,
            keys,
            sde: model.is_sde(),
            densities,
            entries: Default::default(),
            couples: Default::default(),
        }
    }

    /// The same with every random effect's prior taken as normal, whatever its density.
    pub fn with_normal_prior(mut self) -> Self {
        self.densities = Default::default();
        self
    }

    /// The entries `R` couples two rows at, `None` where the subject's residual blocks are
    /// missing.
    pub(crate) fn coupled_entries(&self) -> Option<&[(usize, usize, Coupling)]> {
        let entries = self.entries.get_or_init(|| {
            let slots: Vec<_> = (0..self.n()).map(|j| self.loading_slots(j)).collect();
            coupled_entries(&slots, self.subject, self.params.sigma.values.len(), self.cov)
        });
        entries.as_deref()
    }

    /// Whether `R` couples rows. A `block_sigma` between the two σ of one row is that row's
    /// variance alone, so the row-by-row forms serve it; not under IIV on the residual, where a
    /// random effect it shares with the prediction enters `H̃` differently in the two.
    pub(crate) fn couples(&self) -> bool {
        *self.couples.get_or_init(|| {
            self.cov.serial.is_some()
                || (self.cov.is_dense()
                    && (self.model.residual_error_eta.is_some()
                        || couples_rows(|j| self.loading_slots(j), self.subject, self.cov.pairs)))
        })
    }

    /// The subject's observation rows (the kernel's `f` holds `2n` under an SDE).
    #[inline]
    pub(crate) fn n(&self) -> usize {
        self.subject.observations.len()
    }

    /// Row `j`'s EKF process-noise variance as the kernel sees it: `f[n + j]` under an SDE,
    /// else zero.
    #[inline]
    fn extra<T: PkNum>(&self, f: &[T], j: usize) -> T {
        if self.sde {
            f[self.n() + j]
        } else {
            T::from_f64(0.0)
        }
    }

    /// Whether `R` couples rows in `F` and `l`; the rows it does not hold (`own`) are
    /// scored one by one beside it.
    pub fn dense(&self) -> bool {
        self.couples() || (self.cov.is_dense() && self.any_censored())
    }

    fn any_censored(&self) -> bool {
        (0..self.subject.observations.len()).any(|j| self.censored(j).is_some())
    }

    /// Whether the subject has M3-censored rows in a correlated `R`: their probability given the
    /// quantified rows is one term (`censored_l`).
    pub fn joint(&self) -> bool {
        self.dense() && self.any_censored()
    }

    /// Whether `R`'s Gaussian block holds row `j`.
    fn held(&self, j: usize) -> bool {
        !self.own(j) && self.censored(j).is_none()
    }

    /// Whether row `j` is scored by itself: every row without a coupling `R`, and beside one a
    /// FREM row (a covariate's value, with its own variance).
    pub(crate) fn own(&self, j: usize) -> bool {
        !self.dense() || self.frem_row(j).is_some()
    }

    /// A FREM covariate pseudo-observation row: `(θ index, η index, covariate σ index)`
    /// of its prediction `θ_i + η_e` and fixed variance `σ_c²`.
    #[inline]
    pub fn frem_row(&self, j: usize) -> Option<(usize, usize, usize)> {
        let fc = self.model.frem_config.as_ref()?;
        fc.row(self.subject, j).map(|(ti, ei)| (ti, ei, fc.covariate_sigma_index))
    }

    /// Row `j`'s η-sensitivity in FOCE's marginal: its `G_j`, a FREM row's unit `η_e` column.
    pub fn marginal_g<'g, T: Copy>(
        &self, j: usize, g: &'g [Vec<T>], c: impl Fn(f64) -> T,
    ) -> std::borrow::Cow<'g, [T]> {
        match self.frem_row(j) {
            Some((_, e, _)) => (0..g[j].len())
                .map(|l| c(if l == e { 1.0 } else { 0.0 }))
                .collect::<Vec<T>>()
                .into(),
            None => g[j].as_slice().into(),
        }
    }

    /// The rows FOCE's marginal scores at their own marginal variance (M3-censored, not FREM).
    pub fn marginal_censored(&self, j: usize) -> bool {
        self.frem_row(j).is_none() && self.censored(j).is_some()
    }

    /// A FREM row's `(prediction, variance)`: `θ_i + η_e` and `max(σ_c², 1e-12)`
    /// (`build_frem_r_override`).
    fn frem_pred_var<T: PkNum>(
        &self, (ti, ei, ci): (usize, usize, usize), eta: &[T], p: &ParT<T>,
    ) -> (T, T) {
        let s = p.sigma[ci];
        (p.theta[ti] + eta[ei], (s * s).guard_floor(1e-12))
    }

    #[inline]
    fn censored(&self, j: usize) -> Option<i8> {
        // `bloq_in_force`, not the model field: a fit can arm the censoring method per call
        // (`BloqOverrideGuard`), and the objective scores rows under that.
        let c = self.subject.cens.get(j).copied().unwrap_or(0);
        self.model.bloq_in_force().is_censored_row(c).then_some(c)
    }

    /// Row `j`'s σ loadings at prediction `f` ([`row_loadings_g`] on this subject's key and
    /// magnitude row).
    fn loadings<T: PkNum>(
        &self, j: usize, f: T, p: &ParT<T>,
    ) -> ([(usize, T); MAX_LOADINGS], usize) {
        if self.frem_row(j).is_some() {
            return ([(0, T::from_f64(0.0)); MAX_LOADINGS], 0);
        }
        row_loadings_g(
            &self.model.error_spec,
            self.keys[j],
            self.params.sigma.values.len(),
            p.sigma.len(),
            f,
            p.ruv_mult.as_ref().and_then(|m| m.get(j)).map(Vec::as_slice),
        )
    }

    /// `V` of row `j` at `f`: the loadings variance, unscaled.
    fn loadings_variance<T: PkNum>(&self, j: usize, f: T, p: &ParT<T>) -> T {
        let (l, n) = self.loadings(j, f, p);
        crate::stats::residual_error::loadings_variance_g(
            &l[..n],
            &p.sigma,
            &self.params.residual_correlations,
            |k| p.rho[k],
        )
    }

    /// `(V, ∂V/∂f, ∂²V/∂f²)` of row `j` at `f`, times the RUV scale: [`Self::loadings`]
    /// over a second-order dual in `f`.
    fn variance<T: PkNum>(&self, j: usize, f: T, ruv: T, p: &ParT<T>) -> (T, T, T) {
        let v = self.loadings_variance(j, d2_seed(f), &p.map_rows(d2_const));
        (v.v.v * ruv, v.v.g[0] * ruv, v.g[0].g[0] * ruv)
    }

    /// The angle of row `j`'s two loadings `c_s·σ_s` (0 of a single one) from the one that does not read the
    /// prediction, or from the second where both do.
    fn loading_angle<T: PkNum>(&self, j: usize, f: T, p: &ParT<T>) -> Option<T> {
        let shape =
            self.model.error_spec.loading_shape(self.keys[j], self.params.sigma.values.len());
        let (l, n) = self.loadings(j, f, p);
        let l: Vec<T> = l[..n].iter().map(|&(i, c)| c * p.sigma[i]).collect();
        let (a, b) = match l[..] {
            [_] => return Some(T::from_f64(0.0)),
            [a, b] => (a, b),
            _ => return None,
        };
        let first = shape.first().is_some_and(|s| s.1 != LoadingForm::Prop);
        let (over, under) = if first { (b, a) } else { (a, b) };
        // Both orders turn alike in every row, so the angles between rows are those of one frame.
        Some((over / under).jet_unary(crate::sens::num::JetFn::Atan))
    }

    /// The correlation `C(ρ)` a `correlation` line gives rows `j` and `k`.
    fn serial_coefficient<T: PkNum>(&self, j: usize, k: usize, p: &ParT<T>) -> Option<T> {
        let pair = (j.min(k), j.max(k));
        let entry = self.coupled_entries()?.iter().find(|e| (e.0, e.1) == pair)?;
        match entry.2 {
            Coupling::Serial(shape) => Some(shape.coefficient(p.serial_rho?)),
            Coupling::Sigma => None,
        }
    }

    /// Row `j`'s σ slots, in the order of its loadings (the values are not set).
    pub(crate) fn loading_slots(&self, j: usize) -> Vec<(usize, f64)> {
        if self.frem_row(j).is_some() {
            return Vec::new();
        }
        let shape =
            self.model.error_spec.loading_shape(self.keys[j], self.params.sigma.values.len());
        shape.iter().map(|&(i, _)| (i, 0.0)).collect()
    }

    /// Row `j`'s `V` and then its loadings `c_s·σ_s` at `f`, each with its derivative in `f`:
    /// what every entry of a coupling `R`'s row is made of. With `eta`, `V` is times the RUV
    /// scale and the loadings times its root.
    pub(crate) fn covariance_row<T: PkNum>(
        &self, j: usize, f: T, eta: Option<&[T]>, p: &ParT<T>,
    ) -> Vec<DualT<1, T>> {
        let lift = |x: T| DualT { v: x, g: [T::from_f64(0.0)] };
        let pk = p.map_rows(lift);
        let fd = DualT { v: f, g: [T::from_f64(1.0)] };
        let root = match (eta, self.model.residual_error_eta) {
            (Some(eta), Some(r)) => Some(eta[r].exp()),
            _ => None,
        };
        let ruv = eta.map_or(T::from_f64(1.0), |eta| self.ruv_scale(eta));
        let (l, n) = self.loadings(j, fd, &pk);
        std::iter::once(self.variance_v(j, fd, lift(ruv), &pk))
            .chain(l[..n].iter().map(|&(i, c)| {
                let x = c * pk.sigma.get(i).copied().unwrap_or(lift(T::from_f64(f64::NAN)));
                root.map_or(x, |s| x * lift(s))
            }))
            .collect()
    }

    /// `V` of row `j` at `f` (times the RUV scale).
    fn variance_v<T: PkNum>(&self, j: usize, f: T, ruv: T, p: &ParT<T>) -> T {
        self.loadings_variance(j, f, p) * ruv
    }

    /// The IIV-on-RUV variance scale `exp(2η_r)` (`1` without RUV IIV).
    fn ruv_scale<T: PkNum>(&self, eta: &[T]) -> T {
        match self.model.residual_error_eta {
            Some(r) => (T::from_f64(2.0) * eta[r]).exp(),
            None => T::from_f64(1.0),
        }
    }

    /// `ηᵀΩ⁻¹η + log|Ω|`, plus a density group's correction `c` (#1716): `−2 ln p(η)`.
    fn prior<T: PkNum>(&self, eta: &[T], p: &ParT<T>) -> T {
        let n = eta.len();
        let oi = p.omega_inv(n);
        let gauss = live_sum(
            (0..n)
                .flat_map(|k| (0..n).map(move |l| (k, l)))
                .map(|(k, l)| (oi[k][l], eta[k], eta[l])),
        ) + p.omega.log_det;
        if self.densities.is_empty() {
            return gauss;
        }
        gauss
            + crate::stats::eta_density::correction_g(
                &self.densities,
                eta,
                |a, b| oi[a][b],
                |k| p.theta[k],
            )
    }

    /// A density group's `(½∇c, ½∇²c)` at `eta` (#1716): its share of `∇l` and of the
    /// prior curvature in `H̃`. `None` for a Gaussian model.
    /// `hessian = false` leaves the curvature empty (the inner gradient reads `½∇c` only).
    fn density_half_jets<T: PkNum>(
        &self, eta: &[T], p: &ParT<T>, hessian: bool,
    ) -> Option<(Vec<T>, Vec<Vec<T>>)> {
        if self.densities.is_empty() {
            return None;
        }
        let oi = p.omega_inv(eta.len());
        let (_, g, h) = crate::stats::eta_density::correction_jets_g(
            &self.densities,
            eta,
            |a, b| oi[a][b],
            |k| p.theta[k],
            hessian,
        );
        let half = T::from_f64(0.5);
        let h = h.unwrap_or_default();
        Some((
            g.iter().map(|&x| half * x).collect(),
            h.iter().map(|r| r.iter().map(|&x| half * x).collect()).collect(),
        ))
    }

    /// The residual covariance over `T` (the dense path), with its coupling blocks: the
    /// factorisations below work block by block ([`chol_blocks`]), never on the structural
    /// zeros between blocks (#3060).
    fn r_matrix<T: PkNum>(&self, f: &[T], p: &ParT<T>) -> (Vec<Vec<T>>, RBlocks) {
        crate::stats::residual_error::r_matrix_g(
            |j| {
                let (l, n) = self.loadings(j, f[j], p);
                l[..n].to_vec()
            },
            self.n(),
            self.subject,
            &p.sigma,
            self.cov,
            |k| p.rho[k],
            p.serial_rho,
        )
    }
}

/// `0 < x < ∞` — a variance a row can be scored with — as a branch: `false` on `NaN`.
#[inline]
fn positive_finite<T: PkNum>(x: T) -> bool {
    x.br_cmp_c(BranchCmp::Gt, 0.0) && x.br_cmp_c(BranchCmp::Lt, f64::INFINITY)
}

/// `log Φ(z)` with production's value (`log_normal_cdf`) and its exact derivatives
/// (`h = φ/Φ`, `h′ = −h(z + h)`, `h″`).
#[inline]
fn log_phi<T: PkNum>(z: T) -> T {
    // Past `h`'s underflow the row is certain and every derivative is `h` times a polynomial:
    // limit `0` (#2772). Taken here, not left to the jet evaluator (which also returns `0`):
    // at `z = +∞` the chain `0 · z′` is `0 · ∞ = NaN` for a `z` whose own derivatives overflow
    // (`z = r/w` with `r ≈ 1e308`), so the value alone is returned. A recordable test.
    if inv_mills(z).br_cmp_c(BranchCmp::Eq, 0.0) {
        return z.jet_unary(crate::sens::num::JetFn::LogNormCdf).value_only();
    }
    z.jet_unary(crate::sens::num::JetFn::LogNormCdf)
}

/// `|x| < ∞` as a branch: `false` on `NaN`.
#[inline]
fn finite<T: PkNum>(x: T) -> bool {
    x.br_cmp_c(BranchCmp::Gt, f64::NEG_INFINITY) && x.br_cmp_c(BranchCmp::Lt, f64::INFINITY)
}

/// Inverse Mills ratio `h(z) = φ/Φ` with `h′ = −h(z + h)`, lifted to fourth order so the
/// exact anchor's nested covariance dual differentiates it rather than poisoning (`lift2` left
/// `h‴` unknown, #2093 review).
#[inline]
fn inv_mills<T: PkNum>(z: T) -> T {
    z.jet_unary(crate::sens::num::JetFn::InvMills)
}

/// An M3-censored row's `ℓ = −2·log Φ(±(y − f)/√V)` (`cens` its side) at prediction `fd` with
/// variance `vd`, over any dual the caller carries: the one formula of `focei_rows`' censored
/// arm, the structured covariance rows, `row_l` and FOCE's marginal censored term (#3638).
#[inline]
fn m3_l<D: PkNum>(y: f64, cens: i8, fd: D, vd: D) -> D {
    let sgn = if cens < 0 { -1.0 } else { 1.0 };
    D::from_f64(-2.0) * log_phi(D::from_f64(sgn) * (D::from_f64(y) - fd) / vd.sqrt())
}

/// One censored row's `−2·log Φ(z)` and the `H̃` coefficients `(g2, cz, cm)` of
/// `m3_censored_outer`, generic.
fn m3_terms<T: PkNum>(y: f64, f: T, v: T, d: T, d2: T, cens: i8) -> (T, T, T, T) {
    let sgn = if cens < 0 { -1.0 } else { 1.0 };
    let c = |x: f64| T::from_f64(x);
    let w = v.sqrt();
    let r = c(y) - f;
    let z = c(sgn) * r / w;
    let h = inv_mills(z);
    // A recordable test (`val` would fail a recording).
    if h.br_cmp_c(BranchCmp::Eq, 0.0) {
        // A certain row past `h`'s underflow: `g2`, `cz` and `cm` are `h` times polynomials
        // in `z` and `m`, limit `0`, and `z²` overflows from `|z| ≈ 1.3e154` (#2772).
        // `log_phi` is the value only here (its own `h == 0` arm).
        return (c(-2.0) * log_phi(z), c(0.0), c(0.0), c(0.0));
    }
    let m = c(sgn) * (c(1.0) / w + r * d / (c(2.0) * v * w));
    let w3 = v * w;
    let w5 = v * v * w;
    let dm_df =
        c(sgn) * ((c(-2.0) * d + r * d2) / (c(2.0) * w3) - c(3.0) * r * d * d / (c(4.0) * w5));
    let g2 = h * (h + z) * m * m + h * dm_df;
    let cc = h * (z * z + h * z - c(1.0));
    (c(-2.0) * log_phi(z), g2, cc * z, cc * m)
}

/// FOCEI `F` and the conditional `∇_η l` together. On the diagonal path one dual pass per
/// row, in the directions the row reads (its prediction, and `η_r` under RUV IIV), gives
/// `ℓ_j`, `∂ℓ_j/∂f`, `∂ℓ_j/∂η_r`, `V` and `∂V/∂f` at once, and both assemble from them.
pub fn focei_f_grad<T: PkNum>(
    ctx: &LikCtx, f: &[T], g: &[Vec<T>], eta: &[T], p: &ParT<T>,
) -> Option<(T, Vec<T>)> {
    let (fv, grad, _) = focei_parts(ctx, f, g, eta, p, None, true)?;
    Some((fv, grad))
}

/// A subject's non-Gaussian data term at `η` for the FOCE/FOCEI objective — its value `q`
/// (the raw `1×` NLL of every TTE / binary / CTMM endpoint), η-gradient and η-Hessian —
/// as production folds it in (`foce_subject_nll_interaction_with_tte`): `2q` beside the
/// Gaussian `data_ll`, `∇²q` into `H̃`, so `∇_η l` gains `∇q`.
pub struct NonGauss<T> {
    pub q: T,
    pub g: Vec<T>,
    pub h: Vec<Vec<T>>,
}

/// `(F, ∇_η l)` of the objective of a subject carrying non-Gaussian records: production's
/// one form for both interaction settings — the conditional Gaussian rows plus `ng`, with
/// `H̃`'s `½·c̃ᵀc̃` and censored curvature only under `interaction` (FOCE omits them).
/// `None` on a failed factorisation.
#[cfg(feature = "survival")]
pub fn focei_f_grad_ng<T: PkNum>(
    ctx: &LikCtx, f: &[T], g: &[Vec<T>], eta: &[T], p: &ParT<T>, ng: &NonGauss<T>,
    interaction: bool,
) -> Option<(T, Vec<T>)> {
    let (fv, grad, _) = focei_parts(ctx, f, g, eta, p, Some(ng), interaction)?;
    Some((fv, grad))
}

/// FOCE's (no interaction) `(F, ∇_η l)` under a density (#1716): the conditional rows with
/// `½·c̃ᵀc̃` and the censored curvature left out of `H̃` — production's
/// `foce_subject_nll_interaction_with_tte` with no endpoint term. The Sheiner–Beal marginal
/// ([`foce_f`]) integrates η as `N(0, Ω)` and has no density form. A dense residual takes
/// the dense conditional form without `½·B`.
pub fn foce_f_grad_density<T: PkNum>(
    ctx: &LikCtx, f: &[T], g: &[Vec<T>], eta: &[T], p: &ParT<T>,
) -> Option<(T, Vec<T>)> {
    let (fv, grad, _) = focei_parts(ctx, f, g, eta, p, None, false)?;
    Some((fv, grad))
}

/// `F` of the conditional objective (`focei_parts`).
pub fn conditional_f<T: PkNum>(
    ctx: &LikCtx, f: &[T], g: &[Vec<T>], eta: &[T], p: &ParT<T>, ng: Option<&NonGauss<T>>,
    interaction: bool,
) -> Option<T> {
    Some(focei_parts(ctx, f, g, eta, p, ng, interaction)?.0)
}

/// FOCEI's Gauss–Newton Hessian `H̃` (the AGQ Gauss–Newton anchor).
pub fn focei_htilde<T: PkNum>(
    ctx: &LikCtx, f: &[T], g: &[Vec<T>], eta: &[T], p: &ParT<T>,
) -> Option<Vec<Vec<T>>> {
    Some(focei_parts(ctx, f, g, eta, p, None, true)?.2)
}

/// [`focei_htilde`] without its factorisation: the expected information of one subject over any
/// directions `g` differentiates the predictions in, positive semidefinite (singular where a
/// direction moves nothing). `eta` and Ω⁻¹ are as wide as `g`'s rows; a direction without a
/// prior has zeros in Ω⁻¹.
pub fn focei_information<T: PkNum>(
    ctx: &LikCtx, f: &[T], g: &[Vec<T>], eta: &[T], p: &ParT<T>,
) -> Option<Vec<Vec<T>>> {
    let rr = ctx.model.residual_error_eta;
    if ctx.dense() {
        let r = CoupledR::new(ctx, f, eta, p, None)?;
        let mut ht = focei_row_parts(ctx, f, eta, p, None, true)?.base;
        r.curvature(&mut ht, g, rr, true);
        if ctx.joint() {
            add_censored_curvature(ctx, f, g, eta, p, &mut ht)?;
        }
        return Some(ht);
    }
    Some(focei_row_parts(ctx, f, eta, p, None, true)?.curvature(g, rr))
}

/// `(F, ∇_η l, H̃)` of the conditional objective: the rows scored by themselves, and beside
/// them a coupling `R`'s, `½(rᵀR⁻¹r + log|R|)`. FOCE's form (`interaction = false`) leaves the
/// variance's curvature out of `H̃`.
fn focei_parts<T: PkNum>(
    ctx: &LikCtx, f: &[T], g: &[Vec<T>], eta: &[T], p: &ParT<T>, ng: Option<&NonGauss<T>>,
    interaction: bool,
) -> Option<(T, Vec<T>, Vec<Vec<T>>)> {
    let mut parts = focei_row_parts(ctx, f, eta, p, ng, interaction)?;
    let rr = ctx.model.residual_error_eta;
    if ctx.dense() {
        let r = CoupledR::new(ctx, f, eta, p, None)?;
        parts.f0 = parts.f0 + T::from_f64(0.5) * (r.quad() + r.log_det);
        r.curvature(&mut parts.base, g, rr, interaction);
        r.add_grad(ctx, &mut parts.grad);
        if ctx.joint() {
            let l = censored_l(ctx, f, eta, p)?;
            parts.f0 = parts.f0 + T::from_f64(0.5) * l;
            add_censored_grad(ctx, f, g, eta, p, &mut parts.grad)?;
            add_censored_curvature(ctx, f, g, eta, p, &mut parts.base)?;
        }
    }
    parts.reduce(g, rr)
}

/// An uncensored Gaussian row's `ℓ = r²/V + log V` at prediction `fd` with variance `vd`
/// (`r = y − f`), over any dual the caller carries: [`focei_rows`]' and the covariance
/// Hessian's structured rows' one formula (#2980).
#[inline]
fn gauss_l<D: PkNum>(y: f64, fd: D, vd: D) -> D {
    let r = D::from_f64(y) - fd;
    r * r / vd + vd.ln()
}

/// A FOCEI row's `H̃` weight `1/V + ½·(∂V/∂f / V)²` (`c̃ = (∂V/∂f / V)·g`, no RUV IIV).
#[inline]
fn focei_alpha<T: PkNum>(v: T, vf: T) -> T {
    let cs = vf / v;
    T::from_f64(1.0) / v + T::from_f64(0.5) * cs * cs
}

/// Row `j` of the FOCEI diagonal path as the structured covariance Hessian reads it (#2980):
/// `(ℓ, ∂ℓ/∂f, α)` at prediction `f` — a Gaussian or an M3-censored row (`α` then `m3_terms`'
/// `H̃` weight), no RUV IIV, no SDE, no FREM ([`structured_rows_supported`]). `T` carries the
/// derivatives the caller needs (a dual over the row's local inputs); the arithmetic is
/// `focei_rows`'.
pub fn focei_gauss_row<T: PkNum>(ctx: &LikCtx, j: usize, f: T, p: &ParT<T>) -> Option<(T, T, T)> {
    let pk = p.wrap_rows::<1>();
    let fd = DualT::<1, T> { v: f, g: [T::from_f64(1.0)] };
    if let Some(cens) = ctx.censored(j) {
        return focei_censored_row(ctx, j, cens, fd, p);
    }
    let ruv = DualT::<1, T> { v: T::from_f64(1.0), g: [T::from_f64(0.0)] };
    let vd = ctx.variance_v(j, fd, ruv, &pk);
    if !positive_finite(vd.v) {
        return None;
    }
    let lj = gauss_l(ctx.subject.observations[j], fd, vd);
    Some((lj.v, lj.g[0], focei_alpha(vd.v, vd.g[0])))
}

/// Row `j` of the FOCEI diagonal path under RUV IIV as the structured covariance Hessian reads
/// it (#3638): `(ℓ, ∂ℓ/∂f, α, ∂ℓ/∂η_r, c̃_f, 1)` at prediction `f` and RUV random effect `eta_r`
/// — an uncensored Gaussian row, no SDE, no FREM. `V = V₀(f)·exp(2η_r)`, `α = 1/V + ½c̃_f²` with
/// `c̃_f = ∂V/∂f / V`, so that `focei_rows`' `H̃` terms `g gᵀ/V + ½c̃ c̃ᵀ` (`c̃ = c̃_f·g` off `η_r`,
/// `2` at it, `g_r = 0`) sum to `α·GGᵀ + c̃_f·(e_r Gᵀ + G e_rᵀ) + 2·e_r e_rᵀ` over the rows, the
/// last scalar being the row's count.
pub fn focei_gauss_row_r<T: PkNum>(
    ctx: &LikCtx, j: usize, f: T, eta_r: T, p: &ParT<T>,
) -> Option<[T; 6]> {
    let r = ctx.model.residual_error_eta?;
    let c = T::from_f64;
    let pk = p.wrap_rows::<2>();
    let lift = |x: T| DualT::<2, T> { v: x, g: [c(0.0); 2] };
    let mut fd = lift(f);
    fd.g[0] = c(1.0);
    let ed: Vec<DualT<2, T>> = (0..=r)
        .map(|k| {
            let mut d = lift(if k == r { eta_r } else { c(0.0) });
            if k == r {
                d.g[1] = c(1.0);
            }
            d
        })
        .collect();
    let ruv = ctx.ruv_scale(&ed);
    let vd = ctx.variance_v(j, fd, ruv, &pk);
    if !positive_finite(vd.v) {
        return None;
    }
    let lj = gauss_l(ctx.subject.observations[j], fd, vd);
    let cs = vd.g[0] / vd.v;
    Some([lj.v, lj.g[0], focei_alpha(vd.v, vd.g[0]), lj.g[1], cs, c(1.0)])
}

/// An M3-censored row (`cens` its side) on the structured path: [`focei_rows`]' censored arm
/// at no RUV IIV and no SDE, `(ℓ, ∂ℓ/∂f, g2)` with `ℓ = −2·log Φ(±(y − f)/√V)` and `g2` the
/// `H̃` weight of [`m3_terms`] (#3638). `ℓ` and `∂ℓ/∂f` both come from one [`m3_l`] dual. A
/// non-finite `ℓ`, `∂ℓ/∂f` or `g2` (a limit so far into the tail that `z²` overflows) returns
/// `None`, as a non-finite `V` does, so the subject declines to the recorded kernel.
fn focei_censored_row<T: PkNum>(
    ctx: &LikCtx, j: usize, cens: i8, fd: DualT<1, T>, p: &ParT<T>,
) -> Option<(T, T, T)> {
    let c = |x: f64| T::from_f64(x);
    let y = ctx.subject.observations[j];
    let (v, d, d2) = ctx.variance(j, fd.v, c(1.0), p);
    if !positive_finite(v) {
        return None;
    }
    let (_, g2, _, _) = m3_terms(y, fd.v, v, d, d2, cens);
    let lift = |x: T| DualT::<1, T> { v: x, g: [c(0.0)] };
    let mut vk = lift(v);
    vk.g[0] = d;
    let lj = m3_l(y, cens, fd, vk);
    [lj.v, lj.g[0], g2].into_iter().all(finite).then_some((lj.v, lj.g[0], g2))
}

/// Row `j`'s `ℓ` alone at prediction `f` (`r²/V + log V` of a Gaussian row, `−2·log Φ` of an
/// M3-censored one, as [`focei_gauss_row`]): what a quadrature node's aggregate `Σℓ` reads
/// (#2980) — no derivative in `f` carried beyond `T`'s own.
pub fn gauss_row_l<T: PkNum>(ctx: &LikCtx, j: usize, f: T, p: &ParT<T>) -> Option<T> {
    if ctx.censored(j).is_some() {
        return row_l(ctx, j, f, f, T::from_f64(0.0), T::from_f64(1.0), &[], p);
    }
    let v = ctx.variance_v(j, f, T::from_f64(1.0), p);
    if !positive_finite(v) {
        return None;
    }
    Some(gauss_l(ctx.subject.observations[j], f, v))
}

/// Whether a subject's FOCEI objective is the row-and-reduce form [`focei_gauss_row`] and the
/// reduce `½·[ηᵀΩ⁻¹η + log|Ω| + log|Ω⁻¹ + Σ αGGᵀ|]` describe exactly: the diagonal path with
/// every row a Gaussian or an M3-censored one, no RUV IIV, no SDE, no FREM rows, no
/// non-Gaussian records, no custom residual magnitude, a diagonal residual covariance — asked
/// of `ResidualCov::is_dense` (`stats::residual_error`), which sees every correlation source,
/// not only `block_sigma` pairs (#1081) — and a Gaussian prior: a density group (#1716) adds
/// `½∇²c` to `H̃`, which the reduce's `Ω⁻¹ + Σ αGGᵀ` does not hold. `interaction = false`
/// (plain FOCE) also excludes every M3-censored row: FOCE scores one at the marginal variance
/// `R̃_jj = G_jΩG_jᵀ + R⁰`, which no row-local scalar holds (#3638).
pub fn structured_rows_supported(ctx: &LikCtx, interaction: bool) -> bool {
    ctx.model.residual_error_eta.is_none() && structured_rows_common(ctx, interaction)
}

/// Whether a subject with RUV IIV (`iiv_on_ruv`) has the FOCEI rows [`focei_gauss_row_r`]
/// describes: the rest of [`structured_rows_supported`]'s conditions, and no M3-censored row (the
/// censored arm's `η_r` cross terms are not derived here, #3638).
pub fn structured_rows_supported_ruv(ctx: &LikCtx) -> bool {
    ctx.model.residual_error_eta.is_some() && structured_rows_common(ctx, false)
}

/// The conditions [`structured_rows_supported`] and [`structured_rows_supported_ruv`] share;
/// `censored_ok = false` excludes every M3-censored row.
fn structured_rows_common(ctx: &LikCtx, censored_ok: bool) -> bool {
    let m = ctx.model;
    (censored_ok || !(0..ctx.n()).any(|j| ctx.censored(j).is_some()))
        && ctx.densities.is_empty()
        && !ctx.cov.is_dense()
        && !ctx.sde
        && m.frem_config.is_none()
        && !ctx.subject.fremtype.iter().any(|&ft| ft > 0)
        && ctx.subject.obs_records.is_empty()
        && !m.ruv_magnitude.as_ref().is_some_and(|rm| rm.is_active())
}

/// Row `j` of FOCE's Sheiner–Beal marginal as the structured covariance Hessian reads it
/// (#2980): `(iv·e², iv·e, iv, log V)` with `e = y − f`, `V = R⁰` at `r_eval` (the population
/// prediction under an `f`-dependent variance, else any — `V` does not read it) and `iv = 1/V`.
/// [`foce_f`]'s aggregates over these: `Σ iv·res²` with `res = e + G·η`, `b = Σ iv·G·res`,
/// `S = Σ iv·GGᵀ`, `Σ log V`.
pub fn foce_row<T: PkNum>(ctx: &LikCtx, j: usize, f: T, r_eval: T, p: &ParT<T>) -> Option<[T; 4]> {
    let v = ctx.variance_v(j, r_eval, T::from_f64(1.0), p);
    if !positive_finite(v) {
        return None;
    }
    let iv = T::from_f64(1.0) / v;
    let e = T::from_f64(ctx.subject.observations[j]) - f;
    Some([iv * e * e, iv * e, iv, v.ln()])
}

/// Row `j` of the Laplace objective as the structured covariance Hessian reads it (#2980):
/// `(ℓ, ℓ′, ℓ″)` of `row_l` in its prediction — the row term and the derivatives
/// [`inner_hessian_through_predictions`] builds the exact inner Hessian from.
pub fn laplace_row<T: PkNum>(ctx: &LikCtx, j: usize, f: T, p: &ParT<T>) -> Option<[T; 3]> {
    let pl = p.map_rows(d2_const);
    let el: [D2<T>; 1] = [d2_const(T::from_f64(0.0))];
    let fj = d2_seed(f);
    let l =
        row_l(ctx, j, fj, fj, d2_const(T::from_f64(0.0)), d2_const(T::from_f64(1.0)), &el, &pl)?;
    Some([l.v.v, l.v.g[0], l.g[0].g[0]])
}

/// Whether [`foce_f`] takes its Woodbury form at `S = LᵀGᵀD⁻¹GL` with trace `tr_s` — the
/// form the structured FOCE kernel is (#2980): otherwise it rotates the rows into `I + S` (#2988).
pub fn foce_woodbury_ok(tr_s: f64) -> bool {
    1.0 + tr_s <= WOODBURY_MAX_INFO_TRACE || woodbury_forced()
}

/// `ηᵀΩ⁻¹η + log|Ω|` (the prior the objective reads), for the structured reduce.
pub fn prior_of<T: PkNum>(ctx: &LikCtx, eta: &[T], p: &ParT<T>) -> T {
    ctx.prior(eta, p)
}

/// `focei_rows` at the dual width the subject needs: direction 0 is the prediction, then
/// `η_r` under RUV IIV, then the row's `p_obs` under an SDE.
pub fn focei_row_parts<T: PkNum>(
    ctx: &LikCtx, f: &[T], eta: &[T], p: &ParT<T>, ng: Option<&NonGauss<T>>, interaction: bool,
) -> Option<RowParts<T>> {
    let rr = ctx.model.residual_error_eta;
    match (rr.is_some(), ctx.sde) {
        (false, false) => focei_rows::<T, 1>(ctx, f, eta, p, rr, ng, interaction),
        (true, false) | (false, true) => focei_rows::<T, 2>(ctx, f, eta, p, rr, ng, interaction),
        (true, true) => focei_rows::<T, 3>(ctx, f, eta, p, rr, ng, interaction),
    }
}

/// The diagonal conditional objective with its matrix algebra left out: what the rows, the prior
/// and a non-Gaussian term give, each a scalar function of its own row's predictions and the
/// parameters. `Self::reduce` finishes it over any `T`; a compiled gradient records only these
/// and takes the matrix part in closed form (`ode_adjoint_objective`).
pub struct RowParts<T> {
    /// `F` without its `½·log|H̃|`.
    pub f0: T,
    /// `H̃ = base + Σ_j α_j·G_jG_jᵀ + Σ_j β_j·(e_r·G°_jᵀ + G°_j·e_rᵀ) + Σ_j γ_j·G°_jG°_jᵀ`, `r`
    /// the RUV random effect. `G°` is `G` with column `r` zero where `γ` is given: FOCEI's
    /// `c̃` has 2 there whatever `η_r` does to the prediction (it moves it under an SDE, whose
    /// filter reads `R`, and where a structural parameter shares the effect). Without `γ`
    /// (the exact Hessian) `G° = G`. Lower triangle read.
    pub base: Vec<Vec<T>>,
    pub alpha: Vec<T>,
    /// Empty without RUV IIV.
    pub beta: Vec<T>,
    /// Empty without RUV IIV, and for the exact Hessian.
    pub gamma: Vec<T>,
    pub grad: GradParts<T>,
}

/// `∇_η l = q + Σ_j s_j·G_j`, over the prediction rows (then an SDE's variance rows).
pub struct GradParts<T> {
    pub s: Vec<T>,
    pub q: Vec<T>,
}

impl<T: PkNum> GradParts<T> {
    /// `s` from `½·∂ℓ_j/∂f_j`, `q_k = Σ_l Ω⁻¹_kl·η_l + ½·explicit_k`, plus a density group's
    /// `½·∂c/∂η_k` (#1716).
    fn new(oi: &[Vec<T>], eta: &[T], dl: &[T], explicit: &[T], density: Option<&[T]>) -> Self {
        let (one, half) = (T::from_f64(1.0), T::from_f64(0.5));
        let q = (0..eta.len())
            .map(|k| {
                let prior = (0..eta.len()).map(|l| (oi[k][l], eta[l], one));
                let v = live_sum(prior) + half * explicit[k];
                density.map_or(v, |d| v + d[k])
            })
            .collect();
        GradParts { s: dl.iter().map(|&d| half * d).collect(), q }
    }

    pub fn assemble(&self, g: &[Vec<T>]) -> Vec<T> {
        let one = T::from_f64(1.0);
        (0..self.q.len())
            .map(|k| self.q[k] + wsum3(0.0, (0..self.s.len()).map(|j| (one, self.s[j], g[j][k]))))
            .collect()
    }
}

impl<T: PkNum> RowParts<T> {
    /// The rows' parts with the prior's, a density group's and a non-Gaussian term's: `f0` lacks
    /// only the latter's `q`, `diag` is what the rows add to the diagonal of `base`, and
    /// `(dl, explicit)` are `∂ℓ_j/∂f_j` and the rows' own η-gradient.
    #[allow(clippy::too_many_arguments)]
    fn new(
        ctx: &LikCtx, f0: T, diag: &[T], alpha: Vec<T>, [beta, gamma]: [Vec<T>; 2],
        (dl, explicit): (&[T], &[T]), eta: &[T], p: &ParT<T>, ng: Option<&NonGauss<T>>,
    ) -> Self {
        let oi = p.omega_inv(eta.len());
        let mut base: Vec<Vec<T>> = oi.clone();
        for (k, &d) in diag.iter().enumerate() {
            base[k][k] = base[k][k] + d;
        }
        // A density group's prior curvature `½∇²c` beside `Ω⁻¹`, and its `½∇c` (#1716).
        let density = ctx.density_half_jets(eta, p, true);
        if let Some((_, dh)) = &density {
            add_into(&mut base, dh);
        }
        let density = density.as_ref().map(|d| d.0.as_slice());
        let mut parts = RowParts {
            f0,
            base,
            alpha,
            beta,
            gamma,
            grad: GradParts::new(oi, eta, dl, explicit, density),
        };
        // The non-Gaussian term: `q` in the objective, `∇²q` in `H̃`, `∇q` in `∇l`.
        if let Some(ng) = ng {
            parts.f0 = parts.f0 + ng.q;
            add_into(&mut parts.base, &ng.h);
            for (q, &x) in parts.grad.q.iter_mut().zip(&ng.g) {
                *q = *q + x;
            }
        }
        parts
    }

    /// `(F, ∇_η l, H̃)`; `None` where `H̃` is not positive definite.
    fn reduce(mut self, g: &[Vec<T>], rr: Option<usize>) -> Option<(T, Vec<T>, Vec<Vec<T>>)> {
        let ht = self.curvature(g, rr);
        let ld = chol(&ht).map(|l| chol_logdet(&l))?;
        Some((self.f0 + T::from_f64(0.5) * ld, self.grad.assemble(g), ht))
    }

    /// `H̃`, from `base` (which it takes) and the rows' weights.
    fn curvature(&mut self, g: &[Vec<T>], rr: Option<usize>) -> Vec<Vec<T>> {
        let one = T::from_f64(1.0);
        let mut ht = std::mem::take(&mut self.base);
        let nn = ht.len();
        let zero = T::from_f64(0.0);
        let own = |j: usize, k: usize| {
            if Some(k) == rr && !self.gamma.is_empty() {
                zero
            } else {
                g[j][k]
            }
        };
        for a in 0..nn {
            for b in 0..=a {
                let mut e = wsum3(
                    0.0,
                    std::iter::once((ht[a][b], one, one))
                        .chain(self.alpha.iter().zip(g).map(|(&al, gj)| (al, gj[a], gj[b]))),
                );
                for (at, other) in [(a, b), (b, a)] {
                    if Some(at) == rr && !self.beta.is_empty() {
                        e = e + wsum3(
                            0.0,
                            self.beta.iter().enumerate().map(|(j, &be)| (be, own(j, other), one)),
                        );
                    }
                }
                if !self.gamma.is_empty() && Some(a) != rr && Some(b) != rr {
                    let rows = self.gamma.iter().zip(g).map(|(&ga, gj)| (ga, gj[a], gj[b]));
                    e = e + wsum3(0.0, rows);
                }
                ht[a][b] = e;
                ht[b][a] = e;
            }
        }
        ht
    }
}

/// The diagonal-path row pass behind [`focei_f_grad`], over a `K`-direction dual:
/// direction 0 is the row's prediction (or, on a FREM row, its `η_e`), direction 1 is
/// `η_r` (`K = 2` only under RUV IIV). Mirrors `foce_subject_nll_interaction` /
/// `gaussian_foce_accum` term for term, with `H̃ = Σ aᵀa/V + ½·c̃ᵀc̃ + cens_hess + Ω⁻¹`;
/// `interaction = false` drops `½·c̃ᵀc̃` and the censored curvature (production's FOCE form
/// beside a non-Gaussian term), and `ng` adds that term (see [`NonGauss`]). The rows a coupling
/// `R` holds are left out (`LikCtx::own`).
#[allow(clippy::too_many_arguments)]
fn focei_rows<T: PkNum, const K: usize>(
    ctx: &LikCtx, f: &[T], eta: &[T], p: &ParT<T>, rr: Option<usize>, ng: Option<&NonGauss<T>>,
    interaction: bool,
) -> Option<RowParts<T>> {
    let c = |x: f64| T::from_f64(x);
    let (one, half) = (c(1.0), c(0.5));
    let nn = eta.len();
    let lift = |x: T| DualT::<K, T> { v: x, g: [c(0.0); K] };
    let pk = p.wrap_rows::<K>();
    let ed: Vec<DualT<K, T>> = (0..nn)
        .map(|k| {
            let mut d = lift(eta[k]);
            if K > 1 && Some(k) == rr {
                d.g[1] = one;
            }
            d
        })
        .collect();
    let ruv = ctx.ruv_scale(&ed);
    let n = ctx.n();
    // The `p_obs` direction (an SDE's), last.
    let ip = K - 1;
    let mut data = c(0.0);
    let mut bloq = c(0.0);
    let mut dl = vec![c(0.0); f.len()];
    let mut explicit = vec![c(0.0); nn];
    let mut alpha = vec![c(0.0); n];
    let mut beta = vec![c(0.0); if interaction && rr.is_some() { n } else { 0 }];
    let mut gamma = beta.clone();
    // What the rows add to `H̃`'s diagonal: a FREM row's `1/V` at its `η_e`, `η_r`'s own terms.
    let mut diag = vec![c(0.0); nn];
    for j in (0..n).filter(|&j| ctx.own(j)) {
        let y = ctx.subject.observations[j];
        if let Some(row) = ctx.frem_row(j) {
            // FREM: prediction θ_i + η_e (unit η-sensitivity), fixed variance; no RUV
            // scale and no `c̃` column (`gaussian_foce_accum`'s `!is_pk_row`).
            let e = row.1;
            let mut el: Vec<DualT<K, T>> = eta.iter().map(|&x| lift(x)).collect();
            el[e].g[0] = one;
            let d = row_l(ctx, j, lift(f[j]), lift(f[j]), lift(c(0.0)), lift(one), &el, &pk)?;
            data = data + d.v;
            explicit[e] = explicit[e] + d.g[0];
            diag[e] = diag[e] + one / ctx.frem_pred_var(row, eta, p).1;
            continue;
        }
        let mut fd = lift(f[j]);
        fd.g[0] = one;
        let lj = match ctx.censored(j) {
            None => {
                let mut vd = ctx.variance_v(j, fd, ruv, &pk);
                if ctx.sde {
                    // `V = V_resid + p_obs` (`H̃` below holds `p_obs` η-independent, as
                    // production does: `c̃` reads `∂V/∂f` only); `∇_η l` sees its η-jet.
                    let mut pd = lift(f[n + j]);
                    pd.g[ip] = one;
                    vd = vd + pd;
                }
                if !positive_finite(vd.v) {
                    return None;
                }
                let lj = gauss_l(y, fd, vd);
                data = data + lj.v;
                // g·gᵀ/V + ½·c̃c̃ᵀ with c̃ = (∂V/∂f / V)·g, whose η_r entry is 2 under RUV IIV.
                alpha[j] = match rr {
                    None if interaction => focei_alpha(vd.v, vd.g[0]),
                    _ => one / vd.v,
                };
                if let (Some(r), true) = (rr, interaction) {
                    beta[j] = vd.g[0] / vd.v;
                    gamma[j] = half * beta[j] * beta[j];
                    diag[r] = diag[r] + c(2.0);
                }
                lj
            }
            Some(cens) => {
                let (v0, d, d2) = ctx.variance(j, f[j], ruv.v, p);
                let v = v0 + ctx.extra(f, j);
                if !positive_finite(v) {
                    return None;
                }
                let (l2, g2, cz, cm) = m3_terms(y, f[j], v, d, d2, cens);
                bloq = bloq + l2;
                // ∂ℓ/∂f, ∂ℓ/∂η_r and ∂ℓ/∂p_obs of ℓ = −2·log Φ(±(y − f)/√V), with
                // ∂V/∂η_r = 2·V_resid.
                let mut vk = lift(v);
                vk.g[0] = d;
                if rr.is_some() {
                    vk.g[1] = c(2.0) * v0;
                }
                if ctx.sde {
                    vk.g[ip] = one;
                }
                if interaction {
                    alpha[j] = g2;
                    if let Some(r) = rr {
                        diag[r] = diag[r] + cz;
                        beta[j] = cm;
                    }
                }
                m3_l(y, cens, fd, vk)
            }
        };
        dl[j] = lj.g[0];
        if let Some(r) = rr {
            explicit[r] = explicit[r] + lj.g[1];
        }
        if ctx.sde {
            dl[n + j] = lj.g[ip];
        }
    }
    let f0 = half * (data + ctx.prior(eta, p) + bloq);
    Some(RowParts::new(ctx, f0, &diag, alpha, [beta, gamma], (&dl, &explicit), eta, p, ng))
}

/// `a += b`, entry by entry: a density's `½∇²c` added to `H̃` (#1716).
fn add_into<T: PkNum>(a: &mut [Vec<T>], b: &[Vec<T>]) {
    for (ra, rb) in a.iter_mut().zip(b) {
        for (x, &y) in ra.iter_mut().zip(rb) {
            *x = *x + y;
        }
    }
}

/// The FOCE (no interaction) subject objective: the Sheiner–Beal linearised marginal
/// `½[(y−f₀)ᵀR̃⁻¹(y−f₀) + log|R̃| + M3]` with `f₀ = f − Gη̂` and `R̃ = GΩGᵀ + R⁰` over the
/// quantified rows (`foce_subject_nll_standard_cov`). `R⁰` is at the population
/// prediction `fpop = f(η = 0)` (`population_variance_preds`; `None` for an
/// `f`-independent variance, where `f₀` is used). A censored row contributes
/// `−2·log Φ` at mean `f₀` and variance `R̃_jj`; a FREM row has mean `θ_i + η_e`, unit
/// η-sensitivity and variance `σ_c²`.
///
/// A diagonal `R⁰` takes Woodbury's form, `rᵀR̃⁻¹r = rᵀR⁻¹r − bᵀA⁻¹b` and
/// `log|R̃| = log|R| + log|Ω| + log|A|` with `A = Ω⁻¹ + GᵀR⁻¹G`, `b = GᵀR⁻¹r`: `N × N`
/// work per subject instead of the `n × n` factorisation. A covariance coupling rows
/// factors `R̃` directly; past the #1498 gate the rows are rotated into `I + S` (#2988).
pub fn foce_f<T: PkNum>(
    ctx: &LikCtx, f: &[T], g: &[Vec<T>], eta: &[T], fpop: Option<&[T]>, p: &ParT<T>,
) -> Option<T> {
    let c = |x: f64| T::from_f64(x);
    let one = c(1.0);
    let n = ctx.n();
    let nn = eta.len();
    // Per row: linearised mean f₀ and LᵀG (for GΩGᵀ = (LᵀG)ᵀ(LᵀG)).
    let lch = p.omega_chol(nn);
    let mut f0: Vec<T> = Vec::with_capacity(n);
    let mut lg: Vec<Vec<T>> = Vec::with_capacity(n);
    for j in 0..n {
        let gj = ctx.marginal_g(j, g, |x| c(x));
        f0.push(f[j] - wsum3(0.0, (0..nn).map(|k| (one, gj[k], eta[k]))));
        lg.push((0..nn).map(|cc| wsum3(0.0, (cc..nn).map(|r| (one, lch[r][cc], gj[r])))).collect());
    }
    let dense = ctx.couples();
    let rm: Option<Vec<Vec<T>>> = dense.then(|| ctx.r_matrix(fpop.unwrap_or(&f0), p).0);
    let var = |j: usize| wsum3(0.0, (0..nn).map(|k| (one, lg[j][k], lg[j][k])));
    let MarginalRows { half_logs, rdiag, res, quant } =
        foce_rows(ctx, f, &f0, &var, fpop, dense, eta, p)?;
    let nq = quant.len();
    // Woodbury on a diagonal `R⁰` is a subtractive identity, accurate to `≈ eps·(1 + tr S)`
    // with `S = LᵀGᵀD⁻¹GL` (`Ω = LLᵀ`, `GL` = `lg`). A row whose `R⁰` is tiny next to its
    // `G` (a near-zero typical prediction under proportional error, with `G` O(1): FOCE's `R⁰`
    // is taken at η = 0, `G` at η̂) drives `1 + tr S` to ~1e11 and the correction loses every
    // digit (#1498): above
    // `WOODBURY_MAX_INFO_TRACE`, or when it is not finite, the rows are rotated into
    // `I + S` instead. A dense `R⁰` factors `R̃` at observation size.
    let woodbury = rm.is_none() && {
        let tr = quant.iter().zip(&rdiag).fold(c(0.0), |acc, (&j, &rd)| {
            let s = (0..nn).fold(c(0.0), |a, k| a + lg[j][k] * lg[j][k]);
            acc + s / rd
        });
        (one + tr).br_cmp_c(BranchCmp::Le, WOODBURY_MAX_INFO_TRACE) || woodbury_forced()
    };
    if rm.is_some() {
        // R̃ = R⁰_q + (LᵀG)ᵀ(LᵀG), FREM rows decoupled (`apply_frem_r_matrix_overrides`).
        let rt: Vec<Vec<T>> = (0..nq)
            .map(|a| {
                (0..nq)
                    .map(|b| {
                        let (ja, jb) = (quant[a], quant[b]);
                        let r0 = if ja == jb {
                            rdiag[a]
                        } else if ctx.frem_row(ja).is_some() || ctx.frem_row(jb).is_some() {
                            c(0.0)
                        } else {
                            rm.as_ref().map_or(c(0.0), |m| m[ja][jb])
                        };
                        wsum3(0.0, (0..nn).map(|k| (one, lg[ja][k], lg[jb][k]))) + r0
                    })
                    .collect()
            })
            .collect();
        let l = chol(&rt)?;
        let z = chol_solve(&l, &res);
        let quad = wsum3(0.0, (0..nq).map(|i| (one, res[i], z[i])));
        return Some(half_logs + c(0.5) * (quad + chol_logdet(&l)));
    }
    if !woodbury {
        // `min_w ‖w‖² + ‖D^-½(res − GL·w)‖²` (the same quadratic form) by Givens rotations of
        // each row into the triangular factor `R` of `I + S`, started at `I`: no subtraction of
        // large terms, every pivot ≥ 1, and `O(nq·nn²)` work where an `nq × nq` `R̃` costs a
        // compiled plan `O(nq³)` instructions (#2988).
        let mut r: Vec<Vec<T>> =
            (0..nn).map(|k| (0..nn).map(|l| c(if k == l { 1.0 } else { 0.0 })).collect()).collect();
        let mut z = vec![c(0.0); nn];
        let mut quad = c(0.0);
        for (i, &j) in quant.iter().enumerate() {
            let w = one / rdiag[i].sqrt();
            let mut v: Vec<T> = lg[j].iter().map(|&x| x * w).collect();
            let mut t = res[i] * w;
            for k in 0..nn {
                let h = (r[k][k] * r[k][k] + v[k] * v[k]).sqrt();
                let (cs, sn) = (r[k][k] / h, v[k] / h);
                r[k][k] = h;
                for l in k + 1..nn {
                    (r[k][l], v[l]) = (cs * r[k][l] + sn * v[l], cs * v[l] - sn * r[k][l]);
                }
                (z[k], t) = (cs * z[k] + sn * t, cs * t - sn * z[k]);
            }
            quad = quad + t * t;
        }
        let ld = (0..nn).fold(c(0.0), |a, k| a + c(2.0) * r[k][k].ln());
        // A non-finite `S` declines, as the dense factor it replaces did.
        return positive_finite(one + quad + ld).then(|| half_logs + c(0.5) * (quad + ld));
    }
    // Woodbury / determinant lemma on the diagonal R⁰, Ω-normalised: with `B = D⁻¹GL`,
    // `R̃⁻¹ = D⁻¹ − B(I + S)⁻¹Bᵀ` and `|R̃| = |D|·|I + S|`. Factoring `I + S` rather than
    // `Ω⁻¹ + GᵀD⁻¹G` keeps `cond(Ω)` (a near-rail `block_omega`) out of the subtraction,
    // which the trace gate above does not see.
    let iv: Vec<T> = rdiag.iter().map(|&rd| one / rd).collect();
    let mut a: Vec<Vec<T>> = vec![vec![c(0.0); nn]; nn];
    for k in 0..nn {
        for l in 0..=k {
            let e = wsum3(
                if k == l { 1.0 } else { 0.0 },
                (0..nq).map(|i| (iv[i], lg[quant[i]][k], lg[quant[i]][l])),
            );
            a[k][l] = e;
            a[l][k] = e;
        }
    }
    let b: Vec<T> =
        (0..nn).map(|k| wsum3(0.0, (0..nq).map(|i| (iv[i], lg[quant[i]][k], res[i])))).collect();
    let la = chol(&a)?;
    let ab = chol_solve(&la, &b);
    let quad = wsum3(0.0, (0..nq).map(|i| (iv[i], res[i], res[i])))
        - wsum3(0.0, (0..nn).map(|k| (one, b[k], ab[k])));
    Some(half_logs + c(0.5) * (quad + chol_logdet(&la)))
}

/// What the rows of FOCE's marginal give, each a scalar function of its own row: everything of
/// [`foce_f`] but its matrix algebra.
pub struct MarginalRows<T> {
    /// `½·(log|R⁰| + M3)`: `R⁰` over the quantified rows (left out where it couples them).
    pub half_logs: T,
    /// Per quantified row, `R⁰_jj` and `y_j − f₀_j`.
    pub rdiag: Vec<T>,
    pub res: Vec<T>,
    /// The quantified rows.
    pub quant: Vec<usize>,
}

/// [`MarginalRows`] at the linearised means `f0` and the rows' `G_jΩG_jᵀ` (`var`, read for a
/// censored row only). A FREM row's linearised mean is its `θ_i` (`θ_i + η_e` less `η_e`).
#[allow(clippy::too_many_arguments)]
pub fn foce_rows<T: PkNum>(
    ctx: &LikCtx, f: &[T], f0: &[T], var: &dyn Fn(usize) -> T, fpop: Option<&[T]>, coupled: bool,
    eta: &[T], p: &ParT<T>,
) -> Option<MarginalRows<T>> {
    let c = |x: f64| T::from_f64(x);
    let n = ctx.n();
    let r_eval = fpop.unwrap_or(f0);
    let (mut logs, mut bloq) = (c(0.0), c(0.0));
    let mut out =
        MarginalRows { half_logs: c(0.0), rdiag: Vec::new(), res: Vec::new(), quant: Vec::new() };
    for j in 0..n {
        let y = ctx.subject.observations[j];
        let frem = ctx.frem_row(j);
        // R⁰'s diagonal (a FREM row's own). An SDE row adds its EKF `p_obs` (at the mode, held:
        // the marginal linearises η out).
        let rd = match frem {
            Some(row) => ctx.frem_pred_var(row, eta, p).1,
            None => ctx.variance_v(j, r_eval[j], c(1.0), p) + ctx.extra(f, j),
        };
        if !positive_finite(rd) {
            return None;
        }
        match ctx.censored(j) {
            Some(cens) if frem.is_none() => bloq = bloq + m3_l(y, cens, f0[j], var(j) + rd),
            _ => {
                let mean = frem.map_or(f0[j], |(ti, ..)| p.theta[ti]);
                out.res.push(c(y) - mean);
                out.rdiag.push(rd);
                out.quant.push(j);
                if !coupled {
                    logs = logs + rd.ln();
                }
            }
        }
    }
    out.half_logs = c(0.5) * (logs + bloq);
    Some(out)
}

/// The largest `1 + tr(S)` the FOCE kernel's Woodbury branch is trusted under, `S` the
/// Ω-normalised information `LᵀGᵀD⁻¹GL` (#1498; base's `foce_rtilde_inverse`). A Cholesky
/// inverse at condition `κ` keeps `≈ eps·κ`, so `1e6` bounds the error near `2e-10`. Measured
/// on base: warfarin's worst FOCE trace 2.7e4 (error 1.6e-12); `ss_oral_q24` subject 3's
/// smallest 1.2e11 (error 0.16–0.27). Anywhere in `[1e5, 1e9]` separates them.
const WOODBURY_MAX_INFO_TRACE: f64 = 1e6;

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test switch: take the Woodbury branch whatever `1 + tr(S)` says, to show a fixture
    /// can expose the loss the gate exists for.
    pub static FORCE_WOODBURY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[inline]
fn woodbury_forced() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    return FORCE_WOODBURY.with(std::cell::Cell::get);
    #[cfg(not(any(test, feature = "test-support")))]
    false
}

/// A residual covariance `R` that couples rows, with what its derivatives read: `P = R⁻¹`,
/// `z = P·r` and, at a live variance, `U` (row `m` holds `∂R_mk/∂f_m`, half of it on the diagonal)
/// and `W = U·P`. `∂R/∂f_m = e_m·u_mᵀ + u_m·e_mᵀ`, so the trace of every pair of random effects is
/// one quadratic form in `G` (`ode_adjoint_coupled` derives it and holds the native adjoints).
/// Entries outside `R`'s blocks are structural zeros throughout.
struct CoupledR<T> {
    blk: RBlocks,
    p: Vec<Vec<T>>,
    slopes: Option<[Vec<Vec<T>>; 2]>,
    /// An SDE's filter variance per row, on `R`'s diagonal: no part of the residual scale.
    p_obs: Vec<T>,
    res: Vec<T>,
    z: Vec<T>,
    log_det: T,
    /// The rows it holds; the others are zero in all of the above.
    held: Vec<usize>,
}

impl<T: PkNum> CoupledR<T> {
    /// At the live variance, or at FOCE's `frozen` predictions without the residual scale.
    /// Under an SDE `R` adds the filter's variances (`f[n + j]`) on the diagonal.
    fn new(ctx: &LikCtx, f: &[T], eta: &[T], p: &ParT<T>, frozen: Option<&[T]>) -> Option<Self> {
        let zero = T::from_f64(0.0);
        let n = ctx.n();
        let vf = frozen.unwrap_or(f);
        let scale = frozen.is_none().then_some(eta);
        let held: Vec<usize> = (0..n).filter(|&j| ctx.held(j)).collect();
        let rows: Vec<_> = (0..n).map(|j| ctx.covariance_row(j, vf[j], scale, p)).collect();
        let mut r = vec![vec![zero; n]; n];
        let mut u = r.clone();
        let p_obs: Vec<T> = (0..n).map(|j| ctx.extra(f, j)).collect();
        for j in 0..n {
            r[j][j] = rows[j][0].v + p_obs[j];
            u[j][j] = T::from_f64(0.5) * rows[j][0].g[0];
        }
        let slots: Vec<_> = (0..n).map(|j| ctx.loading_slots(j)).collect();
        let mut blk = RBlocks::singletons(n);
        for &(j, k, coupling) in ctx.coupled_entries()? {
            blk.join(j, k);
            for (a, b, rho) in coupling_terms(coupling, &slots[j], &slots[k], ctx.cov.pairs) {
                let w = match coupling {
                    Coupling::Sigma => p.rho[rho],
                    Coupling::Serial(shape) => shape.coefficient(p.serial_rho?),
                };
                let (x, y) = (rows[j][1 + a], rows[k][1 + b]);
                r[j][k] = r[j][k] + w * x.v * y.v;
                u[j][k] = u[j][k] + w * x.g[0] * y.v;
                u[k][j] = u[k][j] + w * x.v * y.g[0];
            }
            r[k][j] = r[j][k];
        }
        let blk = blk.finish();
        let mut res = vec![zero; n];
        held.iter().for_each(|&j| res[j] = T::from_f64(ctx.subject.observations[j]) - f[j]);
        for j in (0..n).filter(|&j| !ctx.held(j)) {
            detach(&mut r, &blk, j);
            detach(&mut u, &blk, j);
            r[j][j] = T::from_f64(1.0);
        }
        let l = chol_blocks(&r, &blk)?;
        let z = chol_solve_blocks(&l, &res, &blk);
        let log_det = chol_logdet(&l);
        // `P = L⁻ᵀL⁻¹`.
        let one = T::from_f64(1.0);
        let mut li = vec![vec![zero; n]; n];
        for i in 0..n {
            li[i][i] = one / l[i][i];
            for &j in blk.rows(i).iter().take_while(|&&j| j < i) {
                let inner = blk.rows(i).iter().filter(|&&k| k >= j && k < i);
                li[i][j] = -wsum3(0.0, inner.map(|&k| (one, l[i][k], li[k][j]))) / l[i][i];
            }
        }
        let mut pm = vec![vec![zero; n]; n];
        for i in 0..n {
            for &j in blk.rows(i).iter().take_while(|&&j| j <= i) {
                let below = blk.rows(i).iter().filter(|&&k| k >= i);
                pm[i][j] = wsum3(0.0, below.map(|&k| (one, li[k][i], li[k][j])));
                pm[j][i] = pm[i][j];
            }
        }
        for j in (0..n).filter(|&j| !ctx.held(j)) {
            pm[j][j] = zero;
        }
        let slopes = frozen.is_none().then(|| {
            let w = in_blocks(&blk, |i, j| {
                wsum3(0.0, blk.rows(i).iter().map(|&k| (one, u[i][k], pm[k][j])))
            });
            [u, w]
        });
        Some(CoupledR { blk, p: pm, slopes, p_obs, res, z, log_det, held })
    }

    fn quad(&self) -> T {
        wsum3(0.0, self.res.iter().zip(&self.z).map(|(&r, &z)| (T::from_f64(1.0), r, z)))
    }

    /// `H̃` beside `base` (`Ω⁻¹` and a density's curvature): `GᵀPG`, and with `interaction`
    /// `½·tr(P·∂_aR·P·∂_bR) = [Gᵀ(W∘Wᵀ + P∘(WUᵀ))G]_ab`. The residual scale's `∂R/∂η_r = 2R`
    /// adds `2·tr(P·R₀·P·R₀)` at `rr` and `2·Σ_m (U·P·R₀·P)_mm·G_m` to its row and column,
    /// `R₀ = R − diag(p_obs)` (`2n` and `W_mm` without an SDE).
    fn curvature(&self, base: &mut [Vec<T>], g: &[Vec<T>], rr: Option<usize>, interaction: bool) {
        let (one, two) = (T::from_f64(1.0), T::from_f64(2.0));
        let blk = &self.blk;
        let (n, nn) = (blk.len(), base.len());
        let slopes = self.slopes.as_ref().filter(|_| interaction);
        let half = in_blocks(blk, |i, j| {
            let p = self.p[i][j];
            // The upper triangle doubled: `G` meets `Q` symmetrically.
            match (j > i, slopes) {
                (true, _) => T::from_f64(0.0),
                (_, None) => p,
                (_, Some([u, w])) => {
                    let k = wsum3(0.0, blk.rows(i).iter().map(|&k| (one, w[i][k], u[j][k])));
                    p + w[i][j] * w[j][i] + p * k
                }
            }
        });
        for b in 0..nn {
            // `Q·G_b`, `Q` read from its lower triangle.
            let qg: Vec<T> = (0..n)
                .map(|i| {
                    let at = |j: usize| if j <= i { half[i][j] } else { half[j][i] };
                    wsum3(0.0, blk.rows(i).iter().map(|&j| (one, at(j), g[j][b])))
                })
                .collect();
            for a in b..nn {
                let e = wsum3(0.0, (0..n).map(|i| (one, g[i][a], qg[i])));
                base[a][b] = base[a][b] + e;
                if a != b {
                    base[b][a] = base[b][a] + e;
                }
            }
        }
        if let (Some(r), Some([_, w])) = (rr, slopes) {
            // `P·R₀ = I − P·diag(p_obs)`.
            let (p, pobs) = (&self.p, &self.p_obs);
            let pr0 = in_blocks(blk, |i, j| T::from_f64((i == j) as u8 as f64) - p[i][j] * pobs[j]);
            let c: Vec<T> = (0..n)
                .map(|m| {
                    let off = blk.rows(m).iter().map(|&j| (one, w[m][j] * pobs[j], p[j][m]));
                    w[m][m] - wsum3(0.0, off)
                })
                .collect();
            for &i in &self.held {
                let tr = blk.rows(i).iter().map(|&j| (two, pr0[i][j], pr0[j][i]));
                base[r][r] = base[r][r] + wsum3(0.0, tr);
            }
            for k in 0..nn {
                let e = wsum3(0.0, (0..n).map(|m| (two, c[m], g[m][k])));
                base[r][k] = base[r][k] + e;
                base[k][r] = base[k][r] + e;
            }
        }
    }

    /// Its share of `∇_η l`: `∂l/∂f = −z − z∘(Uz) + diag W` on `G`, and `n − rᵀz` at `η_r`.
    fn add_grad(&self, ctx: &LikCtx, parts: &mut GradParts<T>) {
        let one = T::from_f64(1.0);
        for &m in &self.held {
            parts.s[m] = -self.z[m];
        }
        if let Some([u, w]) = &self.slopes {
            for &m in &self.held {
                let uz = self.blk.rows(m).iter().map(|&k| (one, u[m][k], self.z[k]));
                parts.s[m] = parts.s[m] - self.z[m] * wsum3(0.0, uz) + w[m][m];
            }
            if let Some(r) = ctx.model.residual_error_eta {
                // `tr((P − z·zᵀ)·R₀)`.
                let filter =
                    |&m: &usize| (one, self.p_obs[m], self.p[m][m] - self.z[m] * self.z[m]);
                parts.q[r] = parts.q[r] + T::from_f64(self.held.len() as f64)
                    - self.quad()
                    - wsum3(0.0, self.held.iter().map(filter));
            }
        }
        if ctx.sde {
            let half = T::from_f64(0.5);
            for &m in &self.held {
                parts.s[ctx.n() + m] = half * (self.p[m][m] - self.z[m] * self.z[m]);
            }
        }
    }
}

/// Row and column `j` of `m` zeroed within its block.
fn detach<T: PkNum>(m: &mut [Vec<T>], blk: &RBlocks, j: usize) {
    for &k in blk.rows(j) {
        m[j][k] = T::from_f64(0.0);
        m[k][j] = T::from_f64(0.0);
    }
}

/// The coupled rows' weights in `∇_η l`, on plain numbers: the quantified ones' and the censored
/// ones'.
pub fn add_coupled_weights(
    ctx: &LikCtx, f: &[f64], eta: &[f64], p: &ParT<f64>, parts: &mut GradParts<f64>,
) -> Option<()> {
    CoupledR::new(ctx, f, eta, p, None)?.add_grad(ctx, parts);
    if ctx.joint() {
        add_censored_weights(ctx, f, eta, p, parts)?;
    }
    Some(())
}

/// `−2 ln Pr(the censored rows beyond their limits | the quantified rows)` of the rows of a
/// correlated `R`: Beal's M3 (2001) where the residuals are dependent. The likelihood of a
/// subject is the density of its quantified rows times this joint probability
/// (Jacqmin-Gadda et al. 2000, *Biostatistics* 1:355); without correlation it is the product of
/// the rows' `Φ`.
fn censored_l<T: PkNum>(ctx: &LikCtx, f: &[T], eta: &[T], p: &ParT<T>) -> Option<T> {
    censored_l_with(ctx, f, eta, p, crate::stats::orthant::ln_orthant)
}

/// [`censored_l`] with `ln_p` for the probability of a run from its limits and correlations.
fn censored_l_with<T: PkNum>(
    ctx: &LikCtx, f: &[T], eta: &[T], p: &ParT<T>, mut ln_p: impl FnMut(Structure, &[T], &[T]) -> T,
) -> Option<T> {
    let (mut r, blk) = ctx.r_matrix(f, p);
    scale_blocks(&mut r, &blk, ctx.ruv_scale(eta));
    let (zero, two) = (T::from_f64(0.0), T::from_f64(2.0));
    let dot = |a: &[T], b: &[T]| a.iter().zip(b).fold(zero, |s, (&a, &b)| s + a * b);
    // A right-censored row is the left-censored one of the negated residual.
    let sign = |j: usize| T::from_f64(if ctx.censored(j) == Some(-1) { -1.0 } else { 1.0 });
    let res = |j: usize| T::from_f64(ctx.subject.observations[j]) - f[j];
    let mut l = zero;
    for run in censored_runs(ctx, &blk)? {
        let own_block = blk.rows(run.rows[0]).iter().copied();
        let given: Vec<usize> = own_block.filter(|&j| ctx.held(j)).collect();
        let sub: Vec<Vec<T>> =
            given.iter().map(|&i| given.iter().map(|&j| r[i][j]).collect()).collect();
        let lg = chol(&sub)?;
        let solve = |v: &dyn Fn(usize) -> T| -> Vec<T> {
            let mut x: Vec<T> = Vec::with_capacity(given.len());
            for (i, &j) in given.iter().enumerate() {
                let s = (0..i).fold(v(j), |s, k| s - lg[i][k] * x[k]);
                x.push(s / lg[i][i]);
            }
            x
        };
        let z = solve(&res);
        let n = run.rows.len();
        let common = matches!(run.structure, Structure::TwoCommon { .. });
        if common || matches!(run.structure, Structure::Recursion { two: true, .. }) {
            // The joint density of the quantified rows and the event, less their own density.
            let sd: Vec<T> = run.rows.iter().map(|&j| r[j][j].sqrt()).collect();
            let at = |(&j, &sd): (&usize, &T)| res(j) / sd * sign(j);
            let limits: Vec<T> = run.rows.iter().zip(&sd).map(at).collect();
            let turns: Option<Vec<T>> =
                run.rows.iter().map(|&j| ctx.loading_angle(j, f[j], p)).collect();
            let turns = turns?;
            let half_turn = |i: usize| {
                let turned = ctx.censored(run.rows[i]) == Some(-1);
                T::from_f64(if turned { std::f64::consts::PI } else { 0.0 })
            };
            let angle = |i: usize| turns[i] + half_turn(i);
            let rest: Vec<T> = if common {
                (0..n).map(angle).chain(p.serial_rho).collect()
            } else {
                let correlations: Option<Vec<T>> =
                    run.rows.windows(2).map(|w| ctx.serial_coefficient(w[0], w[1], p)).collect();
                let turn = |i: usize| angle(i + 1) - angle(i);
                correlations?.into_iter().chain((0..n - 1).map(turn)).collect()
            };
            let own = (0..given.len()).fold(dot(&z, &z), |s, i| s + two * lg[i][i].ln());
            let own =
                run.rows.iter().zip(&sd).filter(|(&j, _)| ctx.held(j)).fold(own, |s, (_, sd)| {
                    s - two * sd.ln()
                        + T::from_f64(crate::math::PortableMath::pln(2.0 * std::f64::consts::PI))
                });
            l = l - two * ln_p(run.structure, &limits, &rest) - own;
            continue;
        }
        let w: Vec<Vec<T>> = run.rows.iter().map(|&c| solve(&|j| r[j][c])).collect();
        let sd = |i: usize| (r[run.rows[i]][run.rows[i]] - dot(&w[i], &w[i])).sqrt();
        let sd: Vec<T> = (0..n).map(sd).collect();
        let limit = |(i, &c): (usize, &usize)| (res(c) - dot(&w[i], &z)) / sd[i] * sign(c);
        let limits: Vec<T> = run.rows.iter().enumerate().map(limit).collect();
        let correlation = |&(i, k): &(usize, usize)| {
            let (a, b) = (run.rows[i], run.rows[k]);
            (r[a][b] - dot(&w[i], &w[k])) / (sd[i] * sd[k]) * sign(a) * sign(b)
        };
        let pairs: Vec<T> = run.pairs().iter().map(correlation).collect();
        l = l - two * ln_p(run.structure, &limits, &pairs);
    }
    Some(l)
}

/// Censored rows whose residuals depend on each other given the quantified ones; under two
/// processes with the quantified rows between and around them.
struct CensoredRun {
    rows: Vec<usize>,
    structure: Structure,
}

/// One Markov process over censored rows alone.
const CHAIN: Structure = Structure::Recursion { observed: 0, two: false };

impl CensoredRun {
    /// The pairs of rows whose correlations the structure reads.
    fn pairs(&self) -> Vec<(usize, usize)> {
        match self.structure {
            Structure::Recursion { .. } => (1..self.rows.len()).map(|i| (i - 1, i)).collect(),
            Structure::Common | Structure::TwoCommon { .. } => vec![(0, 1)],
            Structure::Three => vec![(0, 1), (0, 2), (1, 2)],
        }
    }
}

/// The subject's [`CensoredRun`]s; `None` where one has no structure [`ln_orthant`] serves:
/// more than three rows whose residuals are neither a Markov process nor equally correlated.
///
/// The residuals of rows with one σ are that σ's process times their loadings. Under `ar1` and
/// `car1` it is Markov, so a quantified row separates the censored ones on its two sides, and
/// what lies between is Markov given both. Under `cs` the rows stay equally correlated given
/// any of them. With two σ each has a process of its own ([`same_slot_covariance`]): a
/// quantified row then fixes one combination of the two and separates nothing.
///
/// [`ln_orthant`]: crate::stats::orthant::ln_orthant
/// [`same_slot_covariance`]: crate::stats::residual_error
fn censored_runs(ctx: &LikCtx, blk: &RBlocks) -> Option<Vec<CensoredRun>> {
    use crate::types::ResidualSerialKind as Kind;
    let mut runs = Vec::new();
    let kind = ctx.model.residual_serial.as_ref().map(|s| s.kind);
    let censored = |j: usize| ctx.censored(j).is_some();
    for first in (0..ctx.n()).filter(|&j| ctx.dense() && !ctx.own(j) && blk.rows(j)[0] == j) {
        let mut rows = blk.rows(first).to_vec();
        if !rows.iter().any(|&j| censored(j)) {
            continue;
        }
        let slots = |j: usize| ctx.loading_slots(j).iter().map(|s| s.0).collect::<Vec<_>>();
        let alike = rows.iter().all(|&j| slots(j) == slots(first));
        let n_slots = if alike { slots(first).len() } else { 0 };
        let markov = n_slots > 0 && matches!(kind, Some(Kind::Ar1 | Kind::Car1));
        if markov {
            let time = |j: usize| {
                crate::types::written_time(&ctx.subject.obs_times, &ctx.subject.obs_raw_times, j)
            };
            rows.cold_sort_by(&|a: &usize, b: &usize| time(*a).total_cmp(&time(*b)).then(a.cmp(b)));
        }
        let several = rows.iter().filter(|&&j| censored(j)).count() > 3;
        let positive = |s: &crate::types::ResidualSerial| ctx.params.theta[s.rho_theta] >= 0.0;
        let equal =
            kind == Some(Kind::Cs) && ctx.model.residual_serial.as_ref().is_some_and(positive);
        let side = |j: usize| ctx.censored(j) == Some(-1);
        let of_censored = || rows.iter().copied().filter(|&j| censored(j)).map(side);
        let one_side = of_censored().all(|s| s) || !of_censored().any(|s| s);
        if ((markov && n_slots == 2) || (equal && (n_slots == 2 || (n_slots == 1 && !one_side))))
            && several
            && rows.len() <= crate::stats::orthant::MOST_ROWS
        {
            let bit = |(i, &j): (usize, &usize)| u128::from(ctx.held(j)) << i;
            let observed = rows.iter().enumerate().map(bit).fold(0, |a, b| a | b);
            let structure = match markov {
                true => Structure::Recursion { observed, two: true },
                false => Structure::TwoCommon { observed },
            };
            runs.push(CensoredRun { rows, structure });
            continue;
        }
        let one = n_slots == 1;
        let parts: Vec<Vec<usize>> = if markov && one {
            rows.split(|&j| !censored(j)).map(<[usize]>::to_vec).collect()
        } else {
            vec![rows.into_iter().filter(|&j| censored(j)).collect()]
        };
        for rows in parts.into_iter().filter(|r| !r.is_empty()) {
            let equal = equal && one && one_side;
            let structure = match rows.len() {
                0..=2 => CHAIN,
                3 => Structure::Three,
                _ if markov && one => CHAIN,
                _ if equal => Structure::Common,
                _ => return None,
            };
            runs.push(CensoredRun { rows, structure });
        }
    }
    Some(runs)
}

/// The most records of a residual block with two sigmas and more than three censored rows.
pub const MOST_TWO_SIGMA_ROWS: usize = crate::stats::orthant::MOST_ROWS;

/// Whether every censored row of the subject has its joint probability (`censored_runs`).
pub fn censored_rows_served(ctx: &LikCtx) -> bool {
    let mut blk = RBlocks::singletons(ctx.n());
    let Some(entries) = ctx.coupled_entries() else { return false };
    entries.iter().for_each(|&(j, k, _)| blk.join(j, k));
    censored_runs(ctx, &blk.finish()).is_some()
}

/// `½∇_η` of [`censored_l`], the predictions moving along `g`, into `parts.q`.
fn add_censored_grad<T: PkNum>(
    ctx: &LikCtx, f: &[T], g: &[Vec<T>], eta: &[T], p: &ParT<T>, parts: &mut GradParts<T>,
) -> Option<()> {
    let half = T::from_f64(0.5);
    let pd = p.map_rows(|x| DualT { v: x, g: [T::from_f64(0.0)] });
    for a in 0..eta.len() {
        let moved =
            |(j, &v): (usize, &T)| DualT { v, g: [g.get(j).map_or(T::from_f64(0.0), |g| g[a])] };
        let fd: Vec<DualT<1, T>> = f.iter().enumerate().map(moved).collect();
        let l = censored_l(ctx, &fd, &seed(eta, a), &pd)?;
        parts.q[a] = parts.q[a] + half * l.g[0];
    }
    Some(())
}

/// `x` with the unit jet in direction `a`.
fn seed<T: PkNum>(x: &[T], a: usize) -> Vec<DualT<1, T>> {
    let unit = |k: usize| T::from_f64((k == a) as u8 as f64);
    x.iter().enumerate().map(|(k, &v)| DualT { v, g: [unit(k)] }).collect()
}

/// `½∇` of [`censored_l`] over the predictions into `parts.s` and over the residual scale's
/// effect into `parts.q`, on plain numbers: one reverse sweep per run, and the limits' and
/// correlations' own derivatives by lanes.
fn add_censored_weights(
    ctx: &LikCtx, f: &[f64], eta: &[f64], p: &ParT<f64>, parts: &mut GradParts<f64>,
) -> Option<()> {
    const LANES: usize = 4;
    let mut swept: Vec<(f64, Vec<f64>)> = Vec::new();
    censored_l_with(ctx, f, eta, p, |structure, b, r| {
        swept.push(crate::stats::orthant::ln_orthant_gradient(structure, b, r));
        swept[swept.len() - 1].0
    })?;
    let rows: Vec<usize> = (0..ctx.n()).filter(|&j| !ctx.own(j)).collect();
    let scale = ctx.model.residual_error_eta;
    let n = rows.len() + usize::from(scale.is_some());
    let pd = p.map_rows(|x| DualT { v: x, g: [0.0; LANES] });
    for start in (0..n).step_by(LANES) {
        let still = |x: &[f64]| -> Vec<DualT<LANES, f64>> {
            x.iter().map(|&v| DualT { v, g: [0.0; LANES] }).collect()
        };
        let (mut fd, mut ed) = (still(f), still(eta));
        for l in 0..LANES.min(n - start) {
            match rows.get(start + l) {
                Some(&j) => fd[j].g[l] = 1.0,
                None => ed[scale?].g[l] = 1.0,
            }
        }
        let mut runs = swept.iter();
        let l = censored_l_with(ctx, &fd, &ed, &pd, |_, b, r| {
            let (v, by) = runs.next().expect("the same runs");
            let x = b.iter().chain(r);
            let along = |l: usize| x.clone().zip(by).map(|(x, d)| x.g[l] * d).sum();
            DualT { v: *v, g: std::array::from_fn(along) }
        })?;
        for k in 0..LANES.min(n - start) {
            match rows.get(start + k) {
                Some(&j) => parts.s[j] += 0.5 * l.g[k],
                None => parts.q[scale?] += 0.5 * l.g[k],
            }
        }
    }
    Some(())
}

/// The censored rows' part of `H̃`: `½∇²` of [`censored_l`] over the random effects, the
/// predictions taken as linear in them, as [`m3_terms`] takes a row's.
fn add_censored_curvature<T: PkNum>(
    ctx: &LikCtx, f: &[T], g: &[Vec<T>], eta: &[T], p: &ParT<T>, base: &mut [Vec<T>],
) -> Option<()> {
    let zero = T::from_f64(0.0);
    let unit = |k: usize, a: usize| T::from_f64((k == a) as u8 as f64);
    let pd = p.map_rows(d2_const);
    let along =
        |x: T, a: T, b: T| D2::<T> { v: DualT { v: x, g: [b] }, g: [DualT { v: a, g: [zero] }] };
    for a in 0..base.len() {
        for b in 0..=a {
            let fd: Vec<D2<T>> = f
                .iter()
                .enumerate()
                .map(|(j, &x)| match g.get(j) {
                    Some(g) => along(x, g[a], g[b]),
                    None => d2_const(x),
                })
                .collect();
            let ed: Vec<D2<T>> =
                eta.iter().enumerate().map(|(k, &x)| along(x, unit(k, a), unit(k, b))).collect();
            let h = T::from_f64(0.5) * censored_l(ctx, &fd, &ed, &pd)?.g[0].g[0];
            base[a][b] = base[a][b] + h;
            if a != b {
                base[b][a] = base[b][a] + h;
            }
        }
    }
    Some(())
}

/// The matrix with `f`'s entries inside `blk`'s blocks and structural zeros between them.
fn in_blocks<T: PkNum>(blk: &RBlocks, f: impl Fn(usize, usize) -> T) -> Vec<Vec<T>> {
    let n = blk.len();
    let mut m = vec![vec![T::from_f64(0.0); n]; n];
    for (i, row) in m.iter_mut().enumerate() {
        blk.rows(i).iter().for_each(|&j| row[j] = f(i, j));
    }
    m
}

/// One row's inner data term: `r²/V + ln V` (Gaussian), `−2·log Φ(z)` (M3-censored,
/// `z = ±(y − f)/√V`, `m3_logcdf`), or the FREM pseudo-observation term (prediction
/// `θ_i + η_e`, read from `eta`/`p`), with `V` evaluated at `vf` (`f` itself, or FOCE's
/// frozen population prediction) plus `extra` (an SDE row's EKF `p_obs`, else zero). The single row definition behind both the value of `l`
/// and its η-gradient.
#[allow(clippy::too_many_arguments)]
fn row_l<T: PkNum>(
    ctx: &LikCtx, j: usize, f: T, vf: T, extra: T, ruv: T, eta: &[T], p: &ParT<T>,
) -> Option<T> {
    let c = |x: f64| T::from_f64(x);
    let y = ctx.subject.observations[j];
    if let Some(row) = ctx.frem_row(j) {
        let (fp, v) = ctx.frem_pred_var(row, eta, p);
        let r = c(y) - fp;
        return Some(r * r / v + v.ln());
    }
    let v = ctx.variance_v(j, vf, ruv, p) + extra;
    if !positive_finite(v) {
        return None;
    }
    Some(match ctx.censored(j) {
        None => {
            let r = c(y) - f;
            r * r / v + v.ln()
        }
        Some(cens) => m3_l(y, cens, f, v),
    })
}

/// The inner (EBE) objective `l(η)` at the predictions `f`. `frozen` is FOCE's
/// convention (`EbeVariance::Population`): the residual variance held at the population
/// prediction, with no RUV-IIV scale; `None` is the conditional objective.
pub fn inner_l<T: PkNum>(
    ctx: &LikCtx, f: &[T], eta: &[T], p: &ParT<T>, frozen: Option<&[T]>,
) -> Option<T> {
    let data = data_l(ctx, f, eta, p, frozen)?;
    Some(T::from_f64(0.5) * (ctx.prior(eta, p) + data))
}

/// The data term of [`inner_l`], `−2 log p(y | f)` up to its constant: the residual
/// likelihood at the predictions `f` (dense or per row, censored rows by M3, FREM rows by
/// their own variance), with the random effects entering only through `f` and the
/// residual-error η's scale. `inner_l` is `½(prior + data_l)`.
pub fn data_l<T: PkNum>(
    ctx: &LikCtx, f: &[T], eta: &[T], p: &ParT<T>, frozen: Option<&[T]>,
) -> Option<T> {
    let c = |x: f64| T::from_f64(x);
    let ruv = if frozen.is_some() { c(1.0) } else { ctx.ruv_scale(eta) };
    let vf = frozen.unwrap_or(f);
    if ctx.dense() {
        let n = ctx.n();
        let (mut r, blk) = ctx.r_matrix(vf, p);
        scale_blocks(&mut r, &blk, ruv);
        let mut own = if ctx.joint() { censored_l(ctx, f, eta, p)? } else { c(0.0) };
        let mut res = vec![c(0.0); n];
        for j in 0..n {
            if !ctx.held(j) {
                if ctx.own(j) {
                    own = own + row_l(ctx, j, f[j], vf[j], c(0.0), ruv, eta, p)?;
                }
                detach(&mut r, &blk, j);
                r[j][j] = c(1.0);
            } else {
                r[j][j] = r[j][j] + ctx.extra(f, j);
                res[j] = c(ctx.subject.observations[j]) - f[j];
            }
        }
        let l = chol_blocks(&r, &blk)?;
        let z = chol_solve_blocks(&l, &res, &blk);
        let mut data = chol_logdet(&l);
        for j in 0..n {
            data = data + res[j] * z[j];
        }
        return Some(own + data);
    }
    let mut data = c(0.0);
    for j in 0..ctx.n() {
        data = data + row_l(ctx, j, f[j], vf[j], ctx.extra(f, j), ruv, eta, p)?;
    }
    Some(data)
}

/// A 1-D second-order dual: value, first and second derivative along one direction.
pub(crate) type D2<T> = DualT<1, DualT<1, T>>;

/// `x` as a [`D2`] constant.
pub(crate) fn d2_const<T: PkNum>(x: T) -> D2<T> {
    let zero = T::from_f64(0.0);
    DualT { v: DualT { v: x, g: [zero] }, g: [DualT { v: zero, g: [zero] }] }
}

/// `x` as the [`D2`] variable: unit first derivative, zero second.
pub(crate) fn d2_seed<T: PkNum>(x: T) -> D2<T> {
    let (zero, one) = (T::from_f64(0.0), T::from_f64(1.0));
    DualT { v: DualT { v: x, g: [one] }, g: [DualT { v: one, g: [zero] }] }
}

/// Whether some row of the conditional [`inner_l`] reads η other than through its own
/// prediction: the dense residual path (rows coupled through `R`), a FREM row (`θ_i + η_e`),
/// the RUV-IIV scale `exp(2η_r)`, or an SDE's `p_obs` (a second η-dependent input per row).
/// Exactly the cases the chain rule through the
/// predictions does not cover.
fn reads_eta_directly(ctx: &LikCtx) -> bool {
    ctx.dense()
        || ctx.sde
        || ctx.model.residual_error_eta.is_some()
        || (0..ctx.subject.observations.len()).any(|j| ctx.frem_row(j).is_some())
}

/// Test watch: per watched subject `(address, closed-form count, generic count)` — how many
/// times each implementation ([`inner_hessian_through_predictions`],
/// [`inner_hessian_generic`]) ran for it, on any thread. Without it the route is
/// unobservable: both give the same matrix, so a site that silently fell back to the generic
/// path (losing the speedup) would leave every test green. Counted where each runs, not at the
/// dispatch, so a fallback inside a branch is seen too; a list, so concurrent tests watching
/// their own subjects do not overwrite each other.
#[cfg(any(test, feature = "test-support"))]
pub static INNER_HESSIAN_ROUTE: std::sync::Mutex<Vec<(usize, usize, usize)>> =
    std::sync::Mutex::new(Vec::new());

/// Count one run of an implementation for `subject` if a test watches it.
#[cfg(any(test, feature = "test-support"))]
fn note_inner_hessian_route(subject: &Subject, generic: bool) {
    if let Ok(mut watch) = INNER_HESSIAN_ROUTE.lock() {
        let addr = subject as *const Subject as usize;
        if let Some(e) = watch.iter_mut().find(|e| e.0 == addr) {
            if generic {
                e.2 += 1;
            } else {
                e.1 += 1;
            }
        }
    }
}

/// The exact η-Hessian `∂²l/∂η∂ηᵀ` of the conditional [`inner_l`] (`frozen = None`) at
/// predictions with values `f`, η-gradients `G` and packed η-Hessians `Q` (the full mixed
/// partials at `tri(k, l)`), for every site that anchors on it: the Laplace/AGQ gradient
/// (taped and untaped), `exact_inner_hessian`, and the covariance step.
///
/// By the chain rule through the predictions ([`inner_hessian_through_predictions`]) unless a
/// row reads η directly (`reads_eta_directly`), and otherwise by [`inner_l`] over a
/// second-order dual — the one decline rule and the one fallback, here rather than at each
/// site. `None` only where the objective itself is undefined at these jets (a row with no
/// valid variance): the generic path fails at the same row, so it is not re-run.
///
pub fn exact_inner_hessian_kernel<T: PkNum>(
    ctx: &LikCtx, f: &[T], g: &[Vec<T>], q: &[Vec<T>], eta: &[T], p: &ParT<T>,
) -> Option<Vec<Vec<T>>> {
    // A density's prior curvature depends on η, which the through-predictions form does not
    // read: the generic route differentiates the prior, density included (#1716).
    if hessian_through_predictions(ctx) {
        inner_hessian_through_predictions(ctx, f, g, q, p)
    } else {
        inner_hessian_generic(ctx, f, g, q, eta, p)
    }
}

/// `(½ℓⱼ′, ½ℓⱼ″)`: row `j`'s term in its prediction `fj`, the weights of `Qⱼ` and of
/// `GⱼGⱼᵀ` in [`inner_hessian_through_predictions`].
fn half_row_derivs<T: PkNum>(
    ctx: &LikCtx, j: usize, fj: T, pl: &ParT<D2<T>>, el: &[D2<T>], ruv: D2<T>,
) -> Option<(T, T)> {
    let half = T::from_f64(0.5);
    let fj = d2_seed(fj);
    let l = row_l(ctx, j, fj, fj, d2_const(T::from_f64(0.0)), ruv, el, pl)?;
    Some((half * l.v.g[0], half * l.g[0].g[0]))
}

/// [`RowParts`] with the exact inner Hessian's rows in place of `H̃`'s, less its `Σ_j ½ℓ_j′·Q_j`:
/// `f0 = l(η)`, `α_j = ½·∂²ℓ_j/∂f²`, `β_j = ½·∂²ℓ_j/∂f∂η_r`, and the η-curvature a row or the
/// prior has of its own on `base`. For a diagonal residual without an SDE, whose rows read a
/// second η-dependent input.
pub fn exact_row_parts<T: PkNum>(
    ctx: &LikCtx, f: &[T], eta: &[T], p: &ParT<T>, ng: Option<&NonGauss<T>>,
) -> Option<RowParts<T>> {
    if ctx.dense() || ctx.sde {
        return None;
    }
    match ctx.model.residual_error_eta {
        None => exact_rows::<T, 1>(ctx, f, eta, p, None, ng),
        rr => exact_rows::<T, 2>(ctx, f, eta, p, rr, ng),
    }
}

/// [`exact_row_parts`] over a `K`-direction second-order dual: the row's prediction (a FREM
/// row's `η_e`), then `η_r`.
fn exact_rows<T: PkNum, const K: usize>(
    ctx: &LikCtx, f: &[T], eta: &[T], p: &ParT<T>, rr: Option<usize>, ng: Option<&NonGauss<T>>,
) -> Option<RowParts<T>> {
    let c = |x: f64| T::from_f64(x);
    let half = c(0.5);
    let nn = eta.len();
    let lift = |x: T, dir: Option<usize>| -> DualT<K, DualT<K, T>> {
        let one = |k: usize| c(if Some(k) == dir { 1.0 } else { 0.0 });
        let inner = DualT { v: x, g: std::array::from_fn(one) };
        DualT { v: inner, g: std::array::from_fn(|k| DualT { v: one(k), g: [c(0.0); K] }) }
    };
    let pl = p.wrap_rows::<K>().wrap_rows::<K>();
    let e0: Vec<_> = (0..nn).map(|k| lift(eta[k], (K > 1 && Some(k) == rr).then_some(1))).collect();
    let ruv = ctx.ruv_scale(&e0);
    let n = ctx.n();
    let mut data = c(0.0);
    let (mut dl, mut alpha) = (vec![c(0.0); n], vec![c(0.0); n]);
    let mut beta = vec![c(0.0); if rr.is_some() { n } else { 0 }];
    let (mut explicit, mut diag) = (vec![c(0.0); nn], vec![c(0.0); nn]);
    for j in 0..n {
        let zero = lift(c(0.0), None);
        if let Some((_, e, _)) = ctx.frem_row(j) {
            let mut el: Vec<_> = eta.iter().map(|&x| lift(x, None)).collect();
            el[e] = lift(eta[e], Some(0));
            let fj = lift(f[j], None);
            let l = row_l(ctx, j, fj, fj, zero, lift(c(1.0), None), &el, &pl)?;
            data = data + l.v.v;
            explicit[e] = explicit[e] + l.v.g[0];
            diag[e] = diag[e] + half * l.g[0].g[0];
            continue;
        }
        let fj = lift(f[j], Some(0));
        let l = row_l(ctx, j, fj, fj, zero, ruv, &e0, &pl)?;
        data = data + l.v.v;
        dl[j] = l.v.g[0];
        alpha[j] = half * l.g[0].g[0];
        if let Some(r) = rr {
            explicit[r] = explicit[r] + l.v.g[1];
            beta[j] = half * l.g[1].g[0];
            diag[r] = diag[r] + half * l.g[1].g[1];
        }
    }
    let f0 = half * (data + ctx.prior(eta, p));
    Some(RowParts::new(ctx, f0, &diag, alpha, [beta, Vec::new()], (&dl, &explicit), eta, p, ng))
}

/// Whether [`exact_inner_hessian_kernel`] takes the chain rule through the predictions (linear
/// in `Q`, see [`q_weights_and_slopes`]) rather than the generic route.
pub fn hessian_through_predictions(ctx: &LikCtx) -> bool {
    !(reads_eta_directly(ctx) || !ctx.densities.is_empty())
}

/// Per row `(½ℓ_j′, ½ℓ_j″)`: the coefficient of the row's η-Hessian `Q_j` in the exact inner
/// Hessian by the chain rule through the predictions, and its slope in the prediction, the
/// Gauss–Newton coefficient of [`inner_hessian_through_predictions`] — from one pass of `row_l`
/// per row. `None` where the Hessian does not run through the predictions.
pub fn q_weights_and_slopes<T: PkNum>(ctx: &LikCtx, f: &[T], p: &ParT<T>) -> Option<Vec<(T, T)>> {
    if !hessian_through_predictions(ctx) {
        return None;
    }
    let pl = p.map_rows(d2_const);
    let el: [D2<T>; 1] = [d2_const(T::from_f64(0.0))];
    let ruv = d2_const(T::from_f64(1.0));
    (0..f.len()).map(|j| half_row_derivs(ctx, j, f[j], &pl, &el, ruv)).collect()
}

/// The exact inner Hessian by the chain rule through each row's prediction:
///
/// `∂²l/∂η∂ηᵀ = ½(Ω⁻¹ + Ω⁻ᵀ) + ½·Σⱼ (ℓⱼ″·GⱼGⱼᵀ + ℓⱼ′·Qⱼ)`
///
/// with `ℓⱼ′`, `ℓⱼ″` the derivatives of the row term `row_l` in its prediction, from one
/// pass of `row_l` over a `D2`. Every row kind that reads η only through its prediction is
/// covered by that one definition — Gaussian under any error model, M3-censored. A row costs
/// one 4-component pass plus the `n(n+1)/2` assembly. The caller has established that no row
/// reads η directly ([`exact_inner_hessian_kernel`]); `None` is an undefined row.
pub fn inner_hessian_through_predictions<T: PkNum>(
    ctx: &LikCtx, f: &[T], g: &[Vec<T>], q: &[Vec<T>], p: &ParT<T>,
) -> Option<Vec<Vec<T>>> {
    #[cfg(any(test, feature = "test-support"))]
    note_inner_hessian_route(ctx.subject, false);
    let n = p.omega.inv.len();
    // The width is Ω⁻¹'s own, so a `ParT` without Ω (`map_rows`) would give `n = 0` and a
    // silently empty Hessian: the rows' η-sensitivities say how wide it must be, and a
    // mismatch declines (in every build) rather than assembling a wrong-width matrix.
    if g.first().is_some_and(|r| r.len() != n) {
        return None;
    }
    let half = T::from_f64(0.5);
    let pl = p.map_rows(d2_const);
    // A non-FREM row does not read η; the array only fills `row_l`'s signature.
    let el: [D2<T>; 1] = [d2_const(T::from_f64(0.0))];
    let ruv = d2_const(T::from_f64(1.0));
    let oi = &p.omega.inv;
    let mut h: Vec<Vec<T>> =
        (0..n).map(|a| (0..n).map(|b| half * (oi[a][b] + oi[b][a])).collect()).collect();
    for j in 0..f.len() {
        // Row invariants hoisted: `½ℓ″`, `½ℓ′`, and `½ℓ″·G_a` per `a`.
        let (hd1, hd2) = half_row_derivs(ctx, j, f[j], &pl, &el, ruv)?;
        let (gj, qj) = (&g[j], &q[j]);
        for a in 0..n {
            let ga = hd2 * gj[a];
            for b in 0..=a {
                let v = ga * gj[b] + hd1 * qj[crate::sens::jet::tri(a, b)];
                h[a][b] = h[a][b] + v;
                if a != b {
                    h[b][a] = h[b][a] + v;
                }
            }
        }
    }
    Some(h)
}

/// The exact inner Hessian as [`inner_l`] over mixed second-order duals, one per pair
/// `(a, b)`: the definition, and the route for rows that read η directly. The outer
/// direction is `η_a` and the inner `η_b`, the predictions carry `(f, G_·b, G_·a, Q_·ab)` and
/// η its two unit vectors, so `l`'s `∂²/∂η_a∂η_b` is the entry. `None` where `inner_l` is.
pub fn inner_hessian_generic<T: PkNum>(
    ctx: &LikCtx, f: &[T], g: &[Vec<T>], q: &[Vec<T>], eta: &[T], p: &ParT<T>,
) -> Option<Vec<Vec<T>>> {
    #[cfg(any(test, feature = "test-support"))]
    note_inner_hessian_route(ctx.subject, true);
    let n = eta.len();
    let (zero, one) = (T::from_f64(0.0), T::from_f64(1.0));
    let pd = p.map(d2_const);
    let mut h: Vec<Vec<T>> = vec![vec![zero; n]; n];
    for a in 0..n {
        for b in 0..=a {
            let t = crate::sens::jet::tri(a, b);
            let fh: Vec<D2<T>> = (0..f.len())
                .map(|j| DualT {
                    v: DualT { v: f[j], g: [g[j][b]] },
                    g: [DualT { v: g[j][a], g: [q[j][t]] }],
                })
                .collect();
            let eh: Vec<D2<T>> = (0..n)
                .map(|m| DualT {
                    v: DualT { v: eta[m], g: [if m == b { one } else { zero }] },
                    g: [DualT { v: if m == a { one } else { zero }, g: [zero] }],
                })
                .collect();
            let e = inner_l(ctx, &fh, &eh, &pd, None)?.g[0].g[0];
            h[a][b] = e;
            h[b][a] = e;
        }
    }
    Some(h)
}

/// `∇_η l` at `(f, G, η)`, under the conditional or FOCE's `frozen` convention (see
/// [`inner_l`]). Row-separable on the diagonal path: each row contributes
/// `½·(∂ℓ_j/∂f)·G_j` plus its explicit η-dependence (the RUV-IIV scale, or a FREM row's
/// `θ_i + η_e`), from a small dual over the row term `row_l` (the conditional case is
/// [`focei_f_grad`]'s row pass); the prior adds `Ω⁻¹η`. Coupled rows
/// take theirs from `CoupledR`.
pub fn inner_grad<T: PkNum>(
    ctx: &LikCtx, f: &[T], g: &[Vec<T>], eta: &[T], p: &ParT<T>, frozen: Option<&[T]>,
) -> Option<Vec<T>> {
    if ctx.dense() {
        let mut parts = match frozen {
            Some(fz) => frozen_grad_parts(ctx, f, eta, p, fz)?,
            None => focei_row_parts(ctx, f, eta, p, None, true)?.grad,
        };
        CoupledR::new(ctx, f, eta, p, frozen)?.add_grad(ctx, &mut parts);
        if ctx.joint() {
            add_censored_grad(ctx, f, g, eta, p, &mut parts)?;
        }
        return Some(parts.assemble(g));
    }
    let Some(fz) = frozen else {
        return Some(focei_f_grad(ctx, f, g, eta, p)?.1);
    };
    Some(frozen_grad_parts(ctx, f, eta, p, fz)?.assemble(g))
}

/// `∇_η l` under FOCE's frozen variance (the diagonal path): a row reads η only through `f`
/// (a FREM row through `η_e`).
pub fn frozen_grad_parts<T: PkNum>(
    ctx: &LikCtx, f: &[T], eta: &[T], p: &ParT<T>, fz: &[T],
) -> Option<GradParts<T>> {
    let c = |x: f64| T::from_f64(x);
    let p1 = p.wrap_rows::<1>();
    let lift = |x: T| DualT { v: x, g: [c(0.0)] };
    let n = ctx.n();
    let mut dl = vec![c(0.0); f.len()];
    let mut explicit = vec![c(0.0); eta.len()];
    for j in (0..n).filter(|&j| ctx.own(j)) {
        let mut el: Vec<DualT<1, T>> = eta.iter().map(|&x| lift(x)).collect();
        if let Some((_, e, _)) = ctx.frem_row(j) {
            el[e].g[0] = c(1.0);
            let d = row_l(ctx, j, lift(f[j]), lift(f[j]), lift(c(0.0)), lift(c(1.0)), &el, &p1)?;
            explicit[e] = explicit[e] + d.g[0];
            continue;
        }
        let px = lift(ctx.extra(f, j));
        dl[j] =
            row_l(ctx, j, DualT { v: f[j], g: [c(1.0)] }, lift(fz[j]), px, lift(c(1.0)), &el, &p1)?
                .g[0];
        if ctx.sde {
            // ∂ℓ/∂p_obs, the weight of the row's η-jet of `p_obs`.
            dl[n + j] = row_l(
                ctx,
                j,
                lift(f[j]),
                lift(fz[j]),
                DualT { v: px.v, g: [c(1.0)] },
                lift(c(1.0)),
                &el,
                &p1,
            )?
            .g[0];
        }
    }
    let density = ctx.density_half_jets(eta, p, false);
    Some(GradParts::new(
        p.omega_inv(eta.len()),
        eta,
        &dl,
        &explicit,
        density.as_ref().map(|d| d.0.as_slice()),
    ))
}

/// Cholesky factor `L` (`A = LLᵀ`), generic; `None` unless positive definite at the value.
pub fn chol<T: PkNum>(a: &[Vec<T>]) -> Option<Vec<Vec<T>>> {
    let n = a.len();
    let mut l: Vec<Vec<T>> = vec![vec![T::from_f64(0.0); n]; n];
    for j in 0..n {
        let mut d = a[j][j];
        for k in 0..j {
            d = d - l[j][k] * l[j][k];
        }
        if !d.br_cmp_c(BranchCmp::Gt, 0.0) {
            return None;
        }
        let ljj = d.sqrt();
        l[j][j] = ljj;
        for i in (j + 1)..n {
            let mut s = a[i][j];
            for k in 0..j {
                s = s - l[i][k] * l[j][k];
            }
            l[i][j] = s / ljj;
        }
    }
    Some(l)
}

pub fn chol_logdet<T: PkNum>(l: &[Vec<T>]) -> T {
    let mut ld = T::from_f64(0.0);
    for j in 0..l.len() {
        ld = ld + T::from_f64(2.0) * l[j][j].ln();
    }
    ld
}

/// `R·s` in place over `R`'s blocks: an entry between two blocks is a structural zero and
/// stays one (multiplying it would record a zero-fold guard per entry on a recording).
fn scale_blocks<T: PkNum>(r: &mut [Vec<T>], blk: &RBlocks, s: T) {
    for (i, row) in r.iter_mut().enumerate() {
        for &j in blk.rows(i) {
            row[j] = row[j] * s;
        }
    }
}

/// [`chol`] of a matrix whose entries between two of `blk`'s blocks are structural zeros:
/// the factor has the same pattern, and every entry inside a block is computed by the same
/// operations in the same order as the dense factorisation, which only adds `0·0` terms to
/// them — so the factor is the dense one's, at `Σ b³` work instead of `n³` (#3060). The
/// positive-definiteness checks run in the dense order, row by row.
pub(crate) fn chol_blocks<T: PkNum>(a: &[Vec<T>], blk: &RBlocks) -> Option<Vec<Vec<T>>> {
    let n = a.len();
    debug_assert_eq!(blk.len(), n);
    let mut l: Vec<Vec<T>> = vec![vec![T::from_f64(0.0); n]; n];
    for j in 0..n {
        let rows = blk.rows(j);
        let before = rows.partition_point(|&k| k < j);
        let mut d = a[j][j];
        for &k in &rows[..before] {
            d = d - l[j][k] * l[j][k];
        }
        if !d.br_cmp_c(BranchCmp::Gt, 0.0) {
            return None;
        }
        let ljj = d.sqrt();
        l[j][j] = ljj;
        for &i in &rows[before + 1..] {
            let mut s = a[i][j];
            for &k in &rows[..before] {
                s = s - l[i][k] * l[j][k];
            }
            l[i][j] = s / ljj;
        }
    }
    Some(l)
}

/// [`chol_solve`] with `l` from [`chol_blocks`]: each row's substitution reads its own block.
pub(crate) fn chol_solve_blocks<T: PkNum>(l: &[Vec<T>], b: &[T], blk: &RBlocks) -> Vec<T> {
    let n = l.len();
    let mut y = b.to_vec();
    for i in 0..n {
        let rows = blk.rows(i);
        let mut s = y[i];
        for &k in &rows[..rows.partition_point(|&k| k < i)] {
            s = s - l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    for i in (0..n).rev() {
        let rows = blk.rows(i);
        let mut s = y[i];
        for &k in &rows[rows.partition_point(|&k| k <= i)..] {
            s = s - l[k][i] * y[k];
        }
        y[i] = s / l[i][i];
    }
    y
}

/// `A⁻¹b` from `A = LLᵀ`.
pub fn chol_solve<T: PkNum>(l: &[Vec<T>], b: &[T]) -> Vec<T> {
    let n = l.len();
    let mut y = b.to_vec();
    for i in 0..n {
        let mut s = y[i];
        for k in 0..i {
            s = s - l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s = s - l[k][i] * y[k];
        }
        y[i] = s / l[i][i];
    }
    y
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::sens::dual2::Dual2;

    /// A symmetric positive-definite matrix with `group`'s block pattern: every entry inside a
    /// block nonzero, every entry between two blocks the structural `0.0`.
    fn block_spd(group: &[usize]) -> Vec<Vec<f64>> {
        let n = group.len();
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| match (i == j, group[i] == group[j]) {
                        (true, _) => 2.0 + 0.37 * i as f64,
                        (false, true) => 0.3 + 0.11 * (i + j) as f64 / n as f64,
                        (false, false) => 0.0,
                    })
                    .collect()
            })
            .collect()
    }

    /// The blocked factorisation and solves (#3060) give the dense ones' bits, on blocks that
    /// are not contiguous runs (interleaved, a singleton, a block of 3) — so moving the dense
    /// path onto them changes no objective. And a matrix that is not positive definite in its
    /// second block is refused, as the dense factorisation refuses it. Dies on: a row's
    /// substitution reading only its contiguous neighbours, a back substitution reading the
    /// rows before the pivot, a block's off-diagonal factor left zero.
    #[test]
    fn blocked_cholesky_is_the_dense_one_bit_for_bit() {
        let group = [0, 1, 0, 2, 1, 3, 2, 1, 0];
        let n = group.len();
        let a = block_spd(&group);
        let blk = RBlocks::from_groups(&group);
        let dense = chol(&a).expect("positive definite");
        let blocked = chol_blocks(&a, &blk).expect("positive definite");
        for i in 0..n {
            for j in 0..n {
                assert_eq!(blocked[i][j].to_bits(), dense[i][j].to_bits(), "L[{i}][{j}]");
            }
        }
        assert!(blocked[4][1] != 0.0 && blocked[8][2] != 0.0, "the blocks' factors are filled");
        let b: Vec<f64> = (0..n).map(|j| 1.0 - 0.3 * j as f64).collect();
        let want = chol_solve(&dense, &b);
        let got = chol_solve_blocks(&blocked, &b, &blk);
        for j in 0..n {
            assert_eq!(got[j].to_bits(), want[j].to_bits(), "R⁻¹b[{j}]");
        }
        // Not positive definite inside block 1 (rows 1, 4, 7).
        let mut bad = a.clone();
        bad[4][1] = 10.0;
        bad[1][4] = 10.0;
        assert!(chol(&bad).is_none());
        assert!(chol_blocks(&bad, &blk).is_none());
        // One block of every row is the dense factorisation itself.
        let full: Vec<Vec<f64>> =
            (0..n).map(|i| (0..n).map(|j| if i == j { 4.0 } else { 0.1 }).collect()).collect();
        let one = RBlocks::from_groups(&[0; 9]);
        assert_eq!(chol_blocks(&full, &one), chol(&full));
    }

    /// `from_chol_cached` returns exactly `from_chol`'s `Ω⁻¹` and `log|Ω|`, and says when it
    /// computed: on a miss, on a hit, after the factor changes (a stale entry would return the
    /// previous Ω's inverse), for a factor that differs only in the sign of a lower-triangle
    /// zero (a miss: reuse is by bit pattern), at widths 1, 2, 3 and 4, and when the widths
    /// alternate (IOV with unequal occasion counts: one entry per width, so the alternation
    /// after warm-up is all hits). Mutation: compare with `==` instead of `to_bits` → the
    /// `-0.0` row hits; keep one entry → the alternation rows miss; skip the width lookup
    /// (compare against the first entry) → a width change serves the wrong inverse.
    #[test]
    fn omega_cache_returns_exactly_what_from_chol_computes() {
        let m3 = vec![vec![0.3, 0.0, 0.0], vec![0.0, 0.5, 0.0], vec![-0.2, 0.05, 0.4]];
        let mut b = m3.clone();
        b[0][0] = 0.31;
        let mut z = m3.clone();
        z[1][0] = -0.0;
        let m1 = vec![vec![0.7]];
        let m2 = vec![vec![0.3, 0.0], vec![0.1, 0.5]];
        let m4: Vec<Vec<f64>> = (0..4)
            .map(|i| {
                (0..4).map(|j| if j <= i { 0.2 + 0.1 * (i + j) as f64 } else { 0.0 }).collect()
            })
            .collect();
        let misses = || OMEGA_MISSES.with(std::cell::Cell::get);
        let bits =
            |m: &[Vec<f64>]| -> Vec<u64> { m.iter().flatten().map(|x| x.to_bits()).collect() };
        // (factor, whether the call has to compute)
        let rows: Vec<(&str, &Vec<Vec<f64>>, bool)> = vec![
            ("first", &m3, true),
            ("again", &m3, false),
            ("other values", &b, true),
            ("back", &m3, true),
            ("sign of a lower-triangle zero", &z, true),
            ("same -0.0 again", &z, false),
            ("n = 1", &m1, true),
            ("n = 4", &m4, true),
            ("n = 4 again", &m4, false),
            ("width 3 (kept beside the others)", &z, false),
            ("n = 2", &m2, true),
            ("alternate 3", &z, false),
            ("alternate 2", &m2, false),
            ("alternate 1", &m1, false),
            ("alternate 4", &m4, false),
        ];
        for (what, chol, computes) in rows {
            let before = misses();
            let want = OmegaT::from_chol(chol.clone()).expect("positive definite");
            let got = OmegaT::from_chol_cached(chol.clone()).expect("positive definite");
            assert_eq!(misses() - before, usize::from(computes), "{what}: computed");
            assert_eq!(bits(&got.chol), bits(&want.chol), "{what}");
            assert_eq!(bits(&got.inv), bits(&want.inv), "{what}");
            assert_eq!(got.log_det.to_bits(), want.log_det.to_bits(), "{what}");
        }
        // A non-positive diagonal declines, from the cache as from `from_chol`.
        let mut bad = m3.clone();
        bad[1][1] = 0.0;
        assert!(OmegaT::from_chol_cached(bad).is_none());
        // More widths than the cache keeps evict, and every answer stays exact.
        for n in 1..=OMEGA_CACHE_WIDTHS + 2 {
            let l: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| {
                            if i == j {
                                1.0 + n as f64
                            } else if j < i {
                                0.1
                            } else {
                                0.0
                            }
                        })
                        .collect()
                })
                .collect();
            let want = OmegaT::from_chol(l.clone()).expect("positive definite");
            let got = OmegaT::from_chol_cached(l).expect("positive definite");
            assert_eq!(bits(&got.inv), bits(&want.inv), "n = {n}");
        }
    }

    /// Reading Ω from the row passes' parameters fails with the cause, in every build, not
    /// with an index panic or an empty matrix; the full parameters answer at any width up to
    /// their own. Mutation: drop the `assert!` in `omega_inv` / `omega_chol` → the `catch_unwind`
    /// rows see no panic with the cause.
    #[test]
    fn omega_readers_name_a_parameter_set_without_omega() {
        let p = ParT::<f64> {
            omega: OmegaT::from_chol(vec![vec![0.3, 0.0], vec![0.1, 0.5]]).unwrap(),
            sigma: vec![],
            rho: vec![],
            serial_rho: None,
            theta: vec![],
            ruv_mult: None,
        };
        assert_eq!(p.omega_inv(2).len(), 2);
        assert_eq!(p.omega_chol(1).len(), 2);
        let rows = p.map_rows(|x| x);
        let msg = |f: &dyn Fn()| {
            let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("panics");
            e.downcast_ref::<String>().cloned().unwrap_or_default()
        };
        assert!(msg(&|| {
            rows.omega_inv(2);
        })
        .contains("carries no Ω"));
        assert!(msg(&|| {
            rows.omega_chol(2);
        })
        .contains("carries no Ω"));
    }

    /// The row passes' lifted parameters (`map_rows`) carry every field the rows read — σ, ρ,
    /// the serial ρ, θ, the RUV multipliers, `log|Ω|` — and drop only Ω's factor and inverse.
    #[test]
    fn map_rows_keeps_what_the_rows_read_and_drops_omega() {
        let p = ParT::<f64> {
            omega: OmegaT::from_chol(vec![vec![0.3, 0.0], vec![0.1, 0.5]]).unwrap(),
            sigma: vec![0.1, 0.2],
            rho: vec![0.3],
            serial_rho: Some(0.4),
            theta: vec![1.0, 2.0, 3.0],
            ruv_mult: Some(vec![vec![1.5], vec![2.5]]),
        };
        let (full, rows) = (p.map(|x| x * 2.0), p.map_rows(|x| x * 2.0));
        assert!(rows.omega.chol.is_empty() && rows.omega.inv.is_empty());
        assert_eq!(rows.omega.log_det, full.omega.log_det);
        assert_eq!(rows.sigma, full.sigma);
        assert_eq!(rows.rho, full.rho);
        assert_eq!(rows.serial_rho, full.serial_rho);
        assert_eq!(rows.theta, full.theta);
        assert_eq!(rows.ruv_mult, full.ruv_mult);
    }

    /// #2762 on the adjoint's M3 kernel (`m3_terms`, behind the exact FOCEI gradient, `H̃`
    /// and R-matrix). It lifts the f64 `log_normal_cdf` / `inv_mills` by hand, so the value-
    /// path likelihood test never reaches it (#2767 review r1 #4). A censored limit at `±1e300`
    /// puts `z` past the `normal_cdf` overflow, where `log_normal_cdf` was `NaN`. The row is
    /// certain, so every term and its jet in `f` is exactly `0`.
    ///
    /// #2772 extends it to every term and to `z = +∞`. Past `h = φ/Φ`'s underflow the
    /// `iiv_on_ruv` cross terms `cz`/`cm` form `h·z²`, `0·∞` once `z²` overflows (`±1e300`),
    /// and at `z = +∞` (`±1e308`) `log_phi`'s own `h′ = −h(z + h)` is `0·∞` too. All their
    /// limits are `0`. The oracle is that exact `0`, not a neighbouring row: `±1e6` is
    /// `z = 1e7`, past `h`'s underflow too, so it takes the same guards and a wrong guard
    /// constant would agree with itself there (#2782 review r1 #1). `==`, not bits, so the
    /// guard's `+0` and a computed `−0` both pass while `NaN` still fails.
    #[test]
    fn m3_terms_score_a_limit_past_the_normal_cdf_overflow_as_certain() {
        // Proportional error at f = 1, σ = 0.1: v = σ²f², d = 2σ²f, d2 = 2σ², all carried
        // in the dual so the jets of the terms move with f.
        let terms = |limit: f64, cens: i8| {
            let f = Dual2::<1>::var(1.0, 0);
            let s2 = Dual2::<1>::from_f64(0.01);
            let two = Dual2::<1>::from_f64(2.0);
            m3_terms(limit, f, s2 * f * f, two * s2 * f, two * s2, cens)
        };
        let z = |limit: f64, cens: i8| (if cens < 0 { -1.0 } else { 1.0 }) * (limit - 1.0) / 0.1;
        for (near, sq_over, inf, cens) in [(1e6, 1e300, 1e308, 1), (-1e6, -1e300, -1e308, -1)] {
            // The straddles: z² finite at the control, overflowing at `sq_over`, and z
            // itself infinite at `inf`.
            assert!(z(near, cens).powi(2).is_finite(), "{near:e}");
            assert!(z(sq_over, cens).is_finite() && z(sq_over, cens).powi(2) == f64::INFINITY);
            assert_eq!(z(inf, cens), f64::INFINITY, "{inf:e}");
            for x in [near, sq_over, inf] {
                let got = terms(x, cens);
                for (name, g) in [("value", got.0), ("g2", got.1), ("cz", got.2), ("cm", got.3)] {
                    assert!(g.val() == 0.0, "{name} at {x:e}: {}", g.val());
                    assert!(g.grad[0] == 0.0, "∂{name}/∂f at {x:e}: {}", g.grad[0]);
                    assert!(g.hess[0][0] == 0.0, "∂²{name}/∂f² at {x:e}: {}", g.hess[0][0]);
                }
            }
        }
    }

    /// #2772 residual risk after the merge with #2786: `log_phi` is also called directly (the
    /// exact-anchor, the lifted nested and the value-path likelihood rows), not only through
    /// `m3_terms`. At `z = +∞` reached as `r / w` with `r ≈ 1e308`, `z`'s own derivatives
    /// overflow, so the chain `h · z′` with `h = 0` is `0 · ∞`. The oracle is the exact `0`
    /// jet; `==` so `NaN` fails. The straddle: `near` is `h > 0`-free but finite-chain
    /// (`z = 1e7`), `inf` is `z = +∞`.
    #[test]
    fn log_phi_at_a_certain_row_has_a_zero_jet_where_z_overflows() {
        for (limit, sgn) in [(1e6, 1.0), (1e300, 1.0), (1e308, 1.0), (-1e308, -1.0)] {
            let f = Dual2::<1>::var(1.0, 0);
            let s2 = Dual2::<1>::from_f64(0.01);
            let w = (s2 * f * f).sqrt();
            let z = Dual2::<1>::from_f64(sgn) * (Dual2::<1>::from_f64(limit) - f) / w;
            let g = log_phi(z);
            assert!(g.val() == 0.0, "value at {limit:e}: {}", g.val());
            assert!(g.grad[0] == 0.0, "d/df at {limit:e}: {}", g.grad[0]);
            assert!(g.hess[0][0] == 0.0, "d2/df2 at {limit:e}: {}", g.hess[0][0]);
        }
        // The straddle: the chain really is non-finite at the extreme, finite at the control.
        let f = Dual2::<1>::var(1.0, 0);
        let w = (Dual2::<1>::from_f64(0.01) * f * f).sqrt();
        let z = (Dual2::<1>::from_f64(1e308) - f) / w;
        assert!(z.val() == f64::INFINITY && !z.grad[0].is_finite());
    }
}
