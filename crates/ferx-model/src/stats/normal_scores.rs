//! A model whose random-effect densities have an edge or a kink, in normal scores: its *twin*.
//!
//! The density's prior is taken out of the objective and put into the model. The random effect
//! becomes `η = Q(Φ(z); ω, shapes)` of a standard normal `z` (`super::eta_density::quantile`),
//! the non-centred form of the hierarchy (Papaspiliopoulos et al. 2007, *Statist. Sci.* 22:59):
//! `z ~ N(0, 1)`, fixed, and `ω` a θ of its own, named `OMEGA(ETA)`. An elliptical copula's
//! `Ω` block becomes independent scores `e` and θs `c_ij`, `z_i = (Σ_{j<i} c_ij·e_j + e_i)/√(1 +
//! Σ c_ij²)`: the rows of the correlation's Cholesky factor, unconstrained. Any other copula
//! keeps its density, over normal margins.
//!
//! Every estimator then sees an ordinary model. The parser compiles the twin beside the model
//! (`to_scores`); a stage runs on it at [`NormalScores::lower`]ed parameters, and
//! [`NormalScores::lift`] and its neighbours bring back what it found, on the model's own
//! latent scale and packing.

use crate::estimation::parameterization::{packed_coords, PackedCoord};
use crate::estimation::parameterization::{
    OMEGA_CHOL_OFFDIAG_PACKED_LOWER, OMEGA_CHOL_OFFDIAG_PACKED_UPPER, OMEGA_CHOL_PACKED_LOWER,
    OMEGA_CHOL_PACKED_UPPER,
};
use crate::math::PortableMath;
use crate::parser::eta_shape::{ShapeKind, ShapeOut};
use crate::parser::model_parser::{
    BinOp, BlockOmegaSpec, CmpOp, Condition, Expression as E, OmegaSpec, ParsedKappas, ThetaSpec,
};
use crate::sens::jet::DualT;
use crate::sens::num::PkNum;
use crate::stats::eta_density::copula::CopulaSpec;
use crate::stats::eta_density::quantile::Quantile;
use crate::stats::eta_density::{Bound, DensityKind, EtaDensity};
use crate::types::{CompiledModel, MixtureClassOverride, ModelParameters, OmegaMatrix};
use nalgebra::{DMatrix, DVector};

/// One random effect in scores. θ indices are the twin's.
#[derive(Debug, Clone)]
pub(crate) struct Score {
    kappa: bool,
    slot: usize,
    q: Quantile,
    omega: usize,
    /// `(1-based class, θ)` of a `[mixture]`'s own variances.
    classes: Vec<(usize, usize)>,
    /// The quantile's arguments past `ω`.
    args: Vec<E>,
    /// The earlier effects of its copula block, with their `c_ij`.
    row: Vec<(usize, usize)>,
}

/// A model's twin in normal scores.
#[derive(Debug)]
pub struct NormalScores {
    pub model: CompiledModel,
    scores: Vec<Score>,
    /// The twin's own θs, `first..first + n`; the model's others keep their order around them.
    first: usize,
    n: usize,
}

/// Whether FOCEI and Laplace need the twin of a group: a kind of
/// [`super::eta_density::kink_kind`], or one VI's unbounded posterior needs it for, a density
/// that ends inside the latent scale.
fn needs_scores(d: &EtaDensity, thetas: &[ThetaSpec]) -> bool {
    use DensityKind::*;
    let kinds: &[DensityKind] = if d.margins.is_empty() { &[d.kind] } else { &d.margins };
    let mut at = 0;
    kinds.iter().any(|k| {
        let shape = d.shape_thetas.get(at).map(|&t| &thetas[t]);
        at += k.shapes().len();
        k.has_kink_or_edge()
            || matches!(
                k,
                Biweight | Triweight | Epanechnikov | Cosine | Semicircle | GeneralizedExtremeValue
            )
            || *k == PGeneralizedGaussian
                && shape.is_some_and(|t| t.init < 2.0 || (!t.fixed && t.lower < 2.0))
    })
}

/// What the parser holds of the random effects, for [`to_scores`] to rewrite.
pub(crate) struct Declared<'a> {
    pub(crate) thetas: &'a mut Vec<ThetaSpec>,
    pub(crate) omegas: &'a mut Vec<OmegaSpec>,
    pub(crate) blocks: &'a mut Vec<BlockOmegaSpec>,
    pub(crate) kappas: &'a mut ParsedKappas,
    pub(crate) eta_names: &'a [String],
    pub(crate) eta_densities: &'a mut Vec<EtaDensity>,
    pub(crate) kappa_densities: &'a mut Vec<EtaDensity>,
    pub(crate) class_omegas: &'a [MixtureClassOverride],
    /// Effects, the κs after the etas, that are taken whatever their density.
    pub(crate) always: &'a [usize],
}

/// Whether [`to_scores`] has anything to rewrite.
pub(crate) fn wanted(etas: &[EtaDensity], kappas: &[EtaDensity], thetas: &[ThetaSpec]) -> bool {
    etas.iter().chain(kappas).any(|d| needs_scores(d, thetas))
}

/// Rewrites the declarations into the twin's.
pub(crate) fn to_scores(d: Declared<'_>) -> Result<Vec<Score>, String> {
    let mut scores = Vec::new();
    let kappa_names = d.kappas.names_ordered.clone();
    for (kappa, names, groups) in
        [(false, d.eta_names, d.eta_densities), (true, &kappa_names[..], d.kappa_densities)]
    {
        for mut g in std::mem::take(groups) {
            let off = if kappa { d.eta_names.len() } else { 0 };
            let always = g.etas.iter().any(|k| d.always.contains(&(off + k)));
            if !always && !needs_scores(&g, d.thetas) {
                groups.push(g);
                continue;
            }
            let elliptical = g.kind == DensityKind::Copula
                && g.family.as_ref().is_none_or(CopulaSpec::elliptical);
            let mut hidden = |name: String, init: f64, fixed: bool, [lower, upper]: [f64; 2]| {
                d.thetas.push(ThetaSpec { name, init, lower, upper, fixed });
                d.thetas.len() - 1
            };
            // The variances and, for an elliptical block, its correlation's factor.
            let bounds =
                [OMEGA_CHOL_PACKED_LOWER, OMEGA_CHOL_PACKED_UPPER].map(|l| (2.0 * l).pexp());
            let etas = g.etas.clone();
            let name = |i: usize| &names[etas[i]];
            let member = |b: &[String]| etas.iter().any(|&e| b.contains(&names[e]));
            let block = if kappa {
                d.kappas
                    .block
                    .iter_mut()
                    .find(|b| member(&b.names))
                    .map(|b| (&b.names, &mut b.lower_triangle, &mut b.fixed))
            } else {
                d.blocks
                    .iter_mut()
                    .find(|b| member(&b.names))
                    .map(|b| (&b.names, &mut b.lower_triangle, &mut b.fixed))
            };
            let n = etas.len();
            let mut omega = DMatrix::zeros(n, n);
            let mut fixed = vec![false; n];
            if let Some((block_names, tri, fix)) = block {
                let at = |i: usize| block_names.iter().position(|b| b == name(i)).expect("member");
                for (i, j) in (0..n).flat_map(|i| (0..n).map(move |j| (i, j))) {
                    let (a, b) = (at(i).max(at(j)), at(i).min(at(j)));
                    omega[(i, j)] = tri[a * (a + 1) / 2 + b];
                }
                fixed.fill(*fix);
                for a in 0..n {
                    (0..=a).for_each(|b| tri[a * (a + 1) / 2 + b] = f64::from(u8::from(a == b)));
                }
                *fix = true;
            } else {
                for i in 0..n {
                    let (variance, fix) = if kappa {
                        let k = d.kappas.diagonal.iter_mut().find(|k| &k.name == name(i));
                        k.map(|k| (&mut k.variance, &mut k.fixed))
                    } else {
                        let o = d.omegas.iter_mut().find(|o| &o.name == name(i));
                        o.map(|o| (&mut o.variance, &mut o.fixed))
                    }
                    .ok_or_else(|| format!("`{}` has no variance of its own", name(i)))?;
                    omega[(i, i)] = std::mem::replace(variance, 1.0);
                    fixed[i] = std::mem::replace(fix, true);
                }
            }
            let rows = correlation_factor(&omega)
                .ok_or_else(|| format!("the block of `{}` is not positive definite", name(0)))?;
            let margins = if g.margins.is_empty() { vec![g.kind] } else { g.margins.clone() };
            g.margins.fill(DensityKind::Normal);
            let nu = (elliptical && g.family.is_some())
                .then(|| g.shape_thetas[g.shape_thetas.len() - 1]);
            let mut at = 0;
            for (i, &kind) in margins.iter().enumerate() {
                let shapes = &g.shape_thetas[at..at + kind.shapes().len()];
                at += shapes.len();
                let class_omegas: Vec<_> = d
                    .class_omegas
                    .iter()
                    .filter(|o| !kappa && &o.name == name(i))
                    .map(|o| {
                        let v = if o.as_sd { o.init * o.init } else { o.init };
                        (
                            o.class,
                            hidden(format!("OMEGA({},{})", o.name, o.class), v, o.fixed, bounds),
                        )
                    })
                    .collect();
                if n > 1 && elliptical && !class_omegas.is_empty() {
                    return Err(format!(
                        "`{}` has a class variance inside a copula block",
                        name(i)
                    ));
                }
                let mut args: Vec<E> = shapes.iter().map(|&t| E::Theta(t)).collect();
                let mut bound = |b: Bound| {
                    args.push(match b {
                        Bound::Open => return false,
                        Bound::Value(v) => E::Literal(v),
                        Bound::Shape(p) => E::Theta(g.shape_thetas[p]),
                    });
                    true
                };
                let (lo, hi) = g.trunc.map_or((false, false), |t| (bound(t.lo), bound(t.hi)));
                args.extend(nu.map(E::Theta));
                let c = [OMEGA_CHOL_OFFDIAG_PACKED_LOWER, OMEGA_CHOL_OFFDIAG_PACKED_UPPER];
                let row = (0..i).filter(|_| elliptical).map(|j| {
                    let label = format!("CORR({},{})", name(i), name(j));
                    (etas[j], hidden(label, rows[(i, j)] / rows[(i, i)], fixed[i], c))
                });
                let row = row.collect();
                scores.push(Score {
                    kappa,
                    slot: etas[i],
                    q: Quantile { kind, lo, hi, t_score: nu.is_some() },
                    row,
                    omega: hidden(format!("OMEGA({})", name(i)), omega[(i, i)], fixed[i], bounds),
                    classes: class_omegas,
                    args,
                });
            }
            let family = g.shape_thetas[at..].to_vec();
            // What is left of the group: a t copula's scores are a multivariate t, a copula of
            // its own family joins normal margins, and the rest are standard normal.
            g.trunc = None;
            if let Some(nu) = nu {
                groups.push(EtaDensity {
                    kind: DensityKind::StudentT,
                    shape_thetas: vec![nu],
                    margins: Vec::new(),
                    family: None,
                    ..g
                });
            } else if g.kind == DensityKind::Copula && !elliptical {
                groups.push(EtaDensity { shape_thetas: family, ..g });
            }
        }
    }
    Ok(scores)
}

/// The Cholesky factor of `Ω`'s correlation matrix (a zero variance reads as one).
fn correlation_factor(omega: &DMatrix<f64>) -> Option<DMatrix<f64>> {
    let sd = omega.diagonal().map(|v| if v > 0.0 { v.sqrt() } else { 1.0 });
    let mut r =
        DMatrix::from_fn(omega.nrows(), omega.nrows(), |i, j| omega[(i, j)] / (sd[i] * sd[j]));
    r.fill_diagonal(1.0);
    r.cholesky().map(|c| c.unpack())
}

impl Score {
    pub(crate) fn is_eta(&self, eta_names: &[String], name: &str) -> bool {
        !self.kappa && eta_names[self.slot] == name
    }

    /// The model expression that reads the random effect; κ `k` is `Eta(n_eta + k)`.
    pub(crate) fn read_expr(&self, n_eta: usize) -> (usize, E) {
        let bin = |l: E, op: BinOp, r: E| E::BinOp(Box::new(l), op, Box::new(r));
        let off = if self.kappa { n_eta } else { 0 };
        let mut z = E::Eta(off + self.slot);
        if !self.row.is_empty() {
            let mut norm = E::Literal(1.0);
            for &(slot, c) in &self.row {
                z = bin(z, BinOp::Add, bin(E::Theta(c), BinOp::Mul, E::Eta(off + slot)));
                norm = bin(norm, BinOp::Add, bin(E::Theta(c), BinOp::Mul, E::Theta(c)));
            }
            z = bin(z, BinOp::Div, E::UnaryFn("sqrt".into(), Box::new(norm)));
        }
        let omega = self.classes.iter().fold(E::Theta(self.omega), |other, &(class, t)| {
            let here = Condition::Compare(E::MixNum, CmpOp::Eq, E::Literal(class as f64));
            E::Conditional(Box::new(here), Box::new(E::Theta(t)), Box::new(other))
        });
        let list = std::iter::once(omega)
            .chain(self.args.iter().cloned())
            .rev()
            .reduce(|rest, first| bin(first, BinOp::Args, rest))
            .expect("ω");
        (off + self.slot, bin(z, BinOp::Shape(ShapeKind::Quantile(self.q), ShapeOut::Value), list))
    }

    /// The model's latent at the scores `z` of its η (or κ) vector.
    fn latent<T: PkNum>(&self, theta: &[f64], class: usize, z: &[T]) -> T {
        let c = T::from_f64;
        let norm = self.row.iter().fold(1.0, |s, &(_, k)| s + theta[k] * theta[k]).sqrt();
        let score = self.row.iter().fold(z[self.slot], |s, &(j, k)| s + c(theta[k]) * z[j]);
        let own = self.classes.iter().find(|&&(k, _)| k == class).map_or(self.omega, |&(_, t)| t);
        let mut args = vec![score * c(1.0 / norm), c(theta[own])];
        args.extend(self.args.iter().map(|a| match a {
            E::Literal(v) => c(*v),
            E::Theta(t) => c(theta[*t]),
            _ => unreachable!("a quantile's argument is a θ or a number"),
        }));
        let x = self.q.value(&args);
        // The inverse of the map the model reads a latent through.
        let bound = |k: usize| args[2 + self.q.kind.shapes().len() + k];
        use crate::stats::eta_density::DomainMap as D;
        match (self.q.lo, self.q.hi) {
            (true, true) => ((x - bound(0)) / (bound(1) - x)).ln(),
            (true, false) => (x - bound(0)).ln(),
            (false, true) => (bound(0) - x).ln(),
            (false, false) => match self.q.kind.map() {
                D::Identity => x,
                D::Exp => x.ln(),
                D::InvLogit => (x / (c(1.0) - x)).ln(),
            },
        }
    }
}

/// `m` with the scores' effects standard normal and independent.
fn blank<'a>(m: &OmegaMatrix, scores: impl Iterator<Item = &'a Score> + Clone) -> OmegaMatrix {
    let moved = |i: usize| scores.clone().any(|s| s.slot == i);
    let n = m.dim();
    let at = |i: usize, j: usize| i != j && (moved(i) || moved(j));
    let matrix = DMatrix::from_fn(n, n, |i, j| match (i == j && moved(i), at(i, j)) {
        (true, _) => 1.0,
        (_, true) => 0.0,
        _ => m.matrix[(i, j)],
    });
    let free = DMatrix::from_fn(n, n, |i, j| m.free_mask[(i, j)] && !at(i, j));
    OmegaMatrix::from_matrix_with_mask(matrix, m.eta_names.clone(), m.diagonal, free)
}

impl NormalScores {
    /// The twin `model` of `of`, whose priors it takes over.
    pub(crate) fn new(
        mut model: CompiledModel, scores: Vec<Score>, first: usize, of: &CompiledModel,
    ) -> Self {
        let n = scores.iter().map(|s| 1 + s.classes.len() + s.row.len()).sum();
        model.priors.clone_from(&of.priors);
        for prior in &mut model.priors {
            use crate::types::{ParameterKind as K, PriorSpread};
            let on = scores.iter().find(|s| {
                let (names, kind, sd) = match s.kappa {
                    false => (&of.eta_names, K::Omega, &of.omega_init_as_sd),
                    true => (&of.kappa_names, K::Kappa, &of.kappa_init_as_sd),
                };
                let here = prior.kind.is_none_or(|k| k == kind)
                    && prior.name.eq_ignore_ascii_case(&names[s.slot]);
                if here && sd.get(s.slot) == Some(&true) {
                    // A prior on the SD is one on the variance of twice the log spread.
                    let rse = match prior.spread {
                        PriorSpread::Rse(r) => r,
                        PriorSpread::Sd(s) => s / prior.value.abs(),
                    };
                    prior.value *= prior.value;
                    prior.spread = PriorSpread::Rse(((1.0 + rse * rse).powi(4) - 1.0).sqrt());
                }
                here
            });
            if let Some(s) = on {
                prior.name.clone_from(&model.theta_names[s.omega]);
                prior.kind = Some(K::Theta);
            }
        }
        NormalScores { model, scores, first, n }
    }

    fn of(&self, kappa: bool) -> impl Iterator<Item = &Score> + Clone {
        self.scores.iter().filter(move |s| s.kappa == kappa)
    }

    /// The twin's index of the model's θ `k`.
    pub fn theta(&self, k: usize) -> usize {
        k + if k < self.first { 0 } else { self.n }
    }

    /// The model's parameters `p` as the twin's.
    pub fn lower(&self, p: &ModelParameters) -> ModelParameters {
        let mut t = self.model.default_params.clone();
        for k in 0..p.theta.len() {
            let i = self.theta(k);
            t.theta[i] = p.theta[k];
            t.theta_lower[i] = p.theta_lower[k];
            t.theta_upper[i] = p.theta_upper[k];
            t.theta_fixed[i] = p.theta_fixed[k];
        }
        t.sigma = p.sigma.clone();
        t.sigma_fixed.clone_from(&p.sigma_fixed);
        t.residual_correlations.clone_from(&p.residual_correlations);
        t.residual_correlation_fixed.clone_from(&p.residual_correlation_fixed);
        t.omega = blank(&p.omega, self.of(false));
        t.omega_iov = p.omega_iov.as_ref().map(|m| blank(m, self.of(true)));
        t.omega_fixed.clone_from(&p.omega_fixed);
        t.kappa_fixed.clone_from(&p.kappa_fixed);
        for s in &self.scores {
            let (m, fixed) = match &p.omega_iov {
                Some(iov) if s.kappa => (iov, &mut t.kappa_fixed[s.slot]),
                _ => (&p.omega, &mut t.omega_fixed[s.slot]),
            };
            let held = std::mem::replace(fixed, true);
            let mut set = |k: usize, v: f64, held: bool| {
                t.theta[k] = v;
                t.theta_fixed[k] = held;
            };
            set(s.omega, m.matrix[(s.slot, s.slot)], held);
            let block: Vec<usize> = s.row.iter().map(|r| r.0).chain([s.slot]).collect();
            let sub =
                DMatrix::from_fn(block.len(), block.len(), |i, j| m.matrix[(block[i], block[j])]);
            let l = correlation_factor(&sub)
                .unwrap_or_else(|| DMatrix::identity(block.len(), block.len()));
            let last = block.len() - 1;
            for (j, &(_, k)) in s.row.iter().enumerate() {
                set(k, l[(last, j)] / l[(last, last)], held);
            }
            for (&(class, k), mix) in s.classes.iter().zip(std::iter::repeat(p.mixture.as_ref())) {
                let Some(mix) = mix else { continue };
                let at = mix.omega_override_addr.iter().position(|&a| a == (class - 1, s.slot));
                let held = at.is_some_and(|i| mix.omega_override_fixed[i]);
                set(k, mix.omega[class - 1].matrix[(s.slot, s.slot)], held);
            }
        }
        if let (Some(tm), Some(pm)) = (t.mixture.as_mut(), &p.mixture) {
            tm.omega = pm.omega.iter().map(|m| blank(m, self.of(false))).collect();
            tm.sigma.clone_from(&pm.sigma);
        }
        t
    }

    /// The twin's parameters `t` as the model's; `like` gives what no fit moves.
    pub fn lift(&self, t: &ModelParameters, like: &ModelParameters) -> ModelParameters {
        let mut p = like.clone();
        for k in 0..p.theta.len() {
            p.theta[k] = t.theta[self.theta(k)];
        }
        p.sigma = t.sigma.clone();
        p.residual_correlations.clone_from(&t.residual_correlations);
        let fill = |m: &OmegaMatrix, like: &OmegaMatrix, kappa: bool, class: usize| {
            let mut out = m.matrix.clone();
            for s in self.of(kappa) {
                let var = |s: &Score| {
                    let own = s.classes.iter().find(|&&(k, _)| k == class);
                    t.theta[own.map_or(s.omega, |&(_, k)| k)]
                };
                out[(s.slot, s.slot)] = var(s);
                let row = |s: &Score| {
                    let mut v: Vec<f64> =
                        s.row.iter().map(|&(_, k)| t.theta[k]).chain([1.0]).collect();
                    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                    v.iter_mut().for_each(|x| *x *= (var(s)).sqrt() / norm);
                    v
                };
                for &(j, _) in &s.row {
                    let other = self.of(kappa).find(|o| o.slot == j).expect("a block's member");
                    let cov = row(s).iter().zip(row(other)).map(|(a, b)| a * b).sum();
                    out[(s.slot, j)] = cov;
                    out[(j, s.slot)] = cov;
                }
            }
            let names = like.eta_names.clone();
            OmegaMatrix::from_matrix_with_mask(out, names, like.diagonal, like.free_mask.clone())
        };
        p.omega = fill(&t.omega, &like.omega, false, 1);
        p.omega_iov =
            t.omega_iov.as_ref().zip(like.omega_iov.as_ref()).map(|(m, l)| fill(m, l, true, 1));
        if let (Some(pm), Some(tm)) = (p.mixture.as_mut(), &t.mixture) {
            for (c, m) in pm.omega.iter_mut().enumerate() {
                *m = fill(&tm.omega[c], m, false, c + 1);
            }
            pm.sigma.clone_from(&tm.sigma);
        }
        p
    }

    /// The model's latents at the scores `z` of the η (`kappa`: of one occasion's κ), and
    /// `∂latent/∂z`, at the twin's `theta`, in 1-based mixture class `class`.
    pub fn lift_eta(
        &self, theta: &[f64], z: &DVector<f64>, kappa: bool, class: usize,
    ) -> (DVector<f64>, DMatrix<f64>) {
        let (mut at, mut jac) = (z.clone(), DMatrix::identity(z.len(), z.len()));
        for s in self.of(kappa) {
            jac[(s.slot, s.slot)] = 0.0;
            for j in s.row.iter().map(|r| r.0).chain([s.slot]) {
                let zd: Vec<DualT<1, f64>> = (0..z.len())
                    .map(|k| DualT { v: z[k], g: [f64::from(u8::from(k == j))] })
                    .collect();
                let x = s.latent(theta, class, &zd);
                at[s.slot] = x.v;
                jac[(s.slot, j)] = x.g[0];
            }
        }
        (at, jac)
    }

    /// The scores of the latents `eta`: [`Self::lift_eta`]'s inverse.
    pub fn lower_eta(
        &self, theta: &[f64], eta: &DVector<f64>, kappa: bool, class: usize,
    ) -> DVector<f64> {
        let mut z = eta.clone();
        self.of(kappa).for_each(|s| z[s.slot] = 0.0);
        // Each effect is an increasing function of its own score and those before it.
        for s in self.of(kappa) {
            let at = |v: f64| {
                let mut z = z.clone();
                z[s.slot] = v;
                s.latent(theta, class, z.as_slice())
            };
            let (mut a, mut b) = (-SCORE_REACH, SCORE_REACH);
            for _ in 0..60 {
                let m = 0.5 * (a + b);
                if at(m) < eta[s.slot] {
                    a = m;
                } else {
                    b = m;
                }
            }
            z[s.slot] = 0.5 * (a + b);
        }
        z
    }

    /// `∂x/∂x_t` of the packed parameters: the model's `x` in the twin's `x_t`, at the twin's
    /// parameters `t`. A covariance `C` of the twin is `J·C·Jᵀ` of the model.
    pub fn packed_jacobian(&self, t: &ModelParameters, like: &ModelParameters) -> DMatrix<f64> {
        let (of, to) = (coords(t), coords(like));
        let col = |c: PackedCoord| of.iter().position(|o| *o == c);
        let theta = |k: usize| col(PackedCoord::Theta(k)).expect("a θ");
        let mut jac = DMatrix::zeros(to.len(), of.len());
        for (r, &c) in to.iter().enumerate() {
            let element = match c {
                PackedCoord::Omega(i, j) => Some((false, i, j)),
                PackedCoord::Kappa(i, j) => Some((true, i, j)),
                _ => None,
            };
            let score = |kappa: bool, i: usize| self.of(kappa).find(|s| s.slot == i);
            match (c, element.and_then(|(k, i, j)| Some((score(k, i)?, i, j)))) {
                (PackedCoord::Theta(k), _) => jac[(r, theta(self.theta(k)))] = 1.0,
                (
                    PackedCoord::Override {
                        kind: crate::types::ParameterKind::Omega,
                        index,
                        class,
                    },
                    _,
                ) if score(false, index).is_some() => {
                    let s = score(false, index).expect("checked");
                    let own = s.classes.iter().find(|&&(k, _)| k == class).expect("its class θ");
                    jac[(r, theta(own.1))] = 0.5;
                }
                // `L_ij = √ω·c_ij/n`, `ln L_ii = ½ ln ω − ln n`, `n² = 1 + Σ c²`.
                (_, Some((s, i, j))) => {
                    let n2 = s.row.iter().fold(1.0, |a, &(_, k)| a + t.theta[k] * t.theta[k]);
                    let sd = (t.theta[s.omega] / n2).sqrt();
                    let own = s.row.iter().find(|r| r.0 == j);
                    let l = own.map_or(if i == j { 1.0 } else { 0.0 }, |&(_, k)| sd * t.theta[k]);
                    jac[(r, theta(s.omega))] = 0.5 * l;
                    for &(_, k) in &s.row {
                        let direct = if own.is_some_and(|o| o.1 == k) { sd } else { 0.0 };
                        jac[(r, theta(k))] = direct - l * t.theta[k] / n2;
                    }
                }
                _ => {
                    if let Some(k) = col(c) {
                        jac[(r, k)] = 1.0;
                    }
                }
            }
        }
        jac
    }
}

/// The scores [`NormalScores::lower_eta`] looks for lie inside this: `Φ(−37)` is the last tail
/// an `f64` holds.
const SCORE_REACH: f64 = 37.0;

/// The packed coordinates of `p`, in order.
pub(crate) fn coords(p: &ModelParameters) -> Vec<PackedCoord> {
    use crate::types::ParameterKind as K;
    let overrides = p.mixture.iter().flat_map(|m| {
        let omega = m.omega_override_addr.iter().map(|&(c, e)| (K::Omega, e, c + 1));
        omega.chain(m.sigma_override_addr.iter().map(|&(c, s)| (K::Sigma, s, c + 1)))
    });
    packed_coords(
        p.theta.len(),
        (p.omega.dim(), p.omega.diagonal),
        p.sigma.values.len(),
        p.omega_iov.as_ref().map(|m| (m.dim(), m.diagonal)),
        overrides,
        &p.residual_correlations,
    )
}

#[cfg(test)]
#[path = "normal_scores_tests.rs"]
mod tests;
