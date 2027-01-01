use crate::cold_sort::ColdSort;
use crate::math::PortableMath;
use crate::stats::likelihood::SUBJECT_SENTINEL_NLL;
use crate::types::{
    by_cmt, ErrorModel, ErrorSpec, ResidualCorrelation, SigmaType, Subject, SubjectResult,
};
use nalgebra::DMatrix;

/// The value a residual variance is replaced by when it cannot be scored
/// ([`variance_is_guarded`]): `NaN`, `≤ 0` or subnormal. It is **not** a floor —
/// a positive normal variance below it is scored as it is (#2441).
pub const MIN_VARIANCE: f64 = 1e-12;

/// Whether a raw residual variance cannot be scored as it is, and is replaced by
/// [`MIN_VARIANCE`]: `NaN`, `≤ 0` (`f = 0` under proportional error) or subnormal.
///
/// Every positive normal variance is valid and scored unchanged. The guard used to be
/// an absolute floor, `v.max(1e-12)`, which made the objective depend on the units of
/// `DV`: under proportional error any prediction below `~1e-6/σ` landed on it, so the
/// same data in ng/mL and in mg/L differed by more than the `2·n·ln k` a change of
/// units owes (#2441). NONMEM has no floor. Written `!(v >= …)` so a `NaN` is guarded
/// too (`f64::max` would also map it to the substitute, but say so explicitly).
///
/// The #958 derivative gates (`ErrorSpec::dvar_df` and friends, `floored_rows`) ask
/// this of the **raw** variance, so the zero-slope arm fires exactly where the value
/// function substitutes the constant.
#[inline]
pub fn variance_is_guarded(raw: f64) -> bool {
    !(raw >= f64::MIN_POSITIVE)
}

/// `Σ ε²/v + ln v` over Gaussian rows. The logarithms are one of a product, taken anew only where
/// the next factor would leave the normal numbers.
#[derive(Clone, Copy, Debug)]
pub struct GaussianRows {
    sum: f64,
    product: f64,
}

impl Default for GaussianRows {
    fn default() -> Self {
        GaussianRows { sum: 0.0, product: 1.0 }
    }
}

impl GaussianRows {
    /// A row with residual `eps` and variance `v`.
    #[inline]
    pub fn add(&mut self, eps: f64, v: f64) {
        self.sum += eps * eps / v;
        let product = self.product * v;
        if product.is_normal() && product > 0.0 {
            self.product = product;
        } else {
            self.sum += self.product.pln() + v.pln();
            self.product = 1.0;
        }
    }
    pub fn total(self) -> f64 {
        self.sum + self.product.pln()
    }
}

/// `raw` when it can be scored, else [`MIN_VARIANCE`] ([`variance_is_guarded`]).
#[inline]
pub fn guard_variance(raw: f64) -> f64 {
    if variance_is_guarded(raw) {
        MIN_VARIANCE
    } else {
        raw
    }
}

/// The `power(...)` exponent of sigma slot `slot` carried by a magnitude row (#1182), or
/// `None` when the row carries none. An exponent of exactly `1` *is* returned: it is the
/// proportional loading and the value functions take the legacy arithmetic for it bit for
/// bit (`scaled_loadings`), but the direct-θ derivative (taped by the adjoint through
/// `RuvMagDerivProgram::eval_g` into `focei_kernel`'s loadings) still owes `∂R/∂p` there (a
/// search starts every power candidate at `p = 1`; a zero gradient on the exponent axis
/// there would never move it).
///
/// Layout as [`crate::types::RuvMagnitude::eval_obs`]: a row of length `2·n_sigma` holds the
/// multipliers in `[0, n_sigma)` and the exponents in `[n_sigma, 2·n_sigma)`; a shorter row is
/// multipliers only. `n_sigma` is the flat global sigma count (`sigma.len()`).
#[inline]
pub fn slot_exponent(mult: &[f64], n_sigma: usize, slot: usize) -> Option<f64> {
    if n_sigma == 0 || mult.len() < 2 * n_sigma {
        return None;
    }
    mult.get(n_sigma + slot).copied()
}

/// One instruction of a magnitude that reads the prediction (#3121): a postfix program
/// over `f` whose operands are the expression's prediction-free subtrees, each evaluated
/// per observation by the ordinary magnitude machinery and stored as the `Push` argument.
///
/// A row carrying such a slot is `[multipliers | exponents | tail]`, the tail holding, for
/// every sigma slot in order, `len` then `len` pairs `(code, arg)` (`len = 0` for a slot
/// that does not read `f`). The program rides the row, so every consumer that already
/// receives the row reads it — no new argument anywhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FOp {
    /// Push the pair's argument (a precomputed prediction-free value).
    Push,
    /// Push `f`, the prediction the residual is scored against.
    F,
    /// Push `exp(f)`: the natural-scale prediction under LTBS, where `f` is its log.
    ExpF,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Exp,
    /// `ln(max(x, 1e-30))`, as the model language's `log`.
    Ln,
    /// `sqrt(max(x, 0))`, as the model language's `sqrt`.
    Sqrt,
    Abs,
    InvLogit,
}

impl FOp {
    const ALL: [FOp; 13] = [
        FOp::Push,
        FOp::F,
        FOp::ExpF,
        FOp::Add,
        FOp::Sub,
        FOp::Mul,
        FOp::Div,
        FOp::Pow,
        FOp::Exp,
        FOp::Ln,
        FOp::Sqrt,
        FOp::Abs,
        FOp::InvLogit,
    ];

    /// The code a row stores this op as.
    pub(crate) fn code(self) -> f64 {
        Self::ALL.iter().position(|&o| o == self).expect("FOp::ALL lists every op") as f64
    }

    /// The net stack effect: `+1` for a push, `−1` for a binary op, `0` for a unary one.
    pub(crate) fn stack_effect(self) -> i32 {
        match self {
            FOp::Push | FOp::F | FOp::ExpF => 1,
            FOp::Add | FOp::Sub | FOp::Mul | FOp::Div | FOp::Pow => -1,
            FOp::Exp | FOp::Ln | FOp::Sqrt | FOp::Abs | FOp::InvLogit => 0,
        }
    }
}

/// The deepest stack a prediction-reading magnitude may need (checked at parse time).
pub(crate) const FMAG_MAX_STACK: usize = 16;

/// The postfix program of sigma slot `slot` in a row's tail (`FOp`), as `(code, arg)`
/// pairs, or `None` when the slot does not read the prediction. Generic so the dual
/// kernel reads the same layout; the length and op codes are constants of every type.
pub fn slot_fmag<T: crate::sens::num::PkNum>(
    row: &[T], n_sigma: usize, slot: usize,
) -> Option<&[T]> {
    let mut i = 2 * n_sigma;
    if n_sigma == 0 || row.len() <= i {
        return None;
    }
    for k in 0..n_sigma {
        let len = 2 * row.get(i)?.nonrec_val()? as usize;
        if k == slot {
            return (len > 0).then(|| &row[i + 1..i + 1 + len]);
        }
        i += 1 + len;
    }
    None
}

/// Evaluate a [`slot_fmag`] program at `f`, each `Push` argument lifted into `T` by `lift`.
pub fn eval_fmag<A: crate::sens::num::PkNum, T: crate::sens::num::PkNum>(
    prog: &[A], lift: impl Fn(A) -> T, f: T,
) -> T {
    let mut st = [T::from_f64(0.0); FMAG_MAX_STACK];
    let mut sp = 0;
    for ins in prog.chunks_exact(2) {
        let code = ins[0].nonrec_val().expect("an op code is a constant") as usize;
        let op = FOp::ALL[code];
        match op {
            FOp::Push | FOp::F | FOp::ExpF => {
                st[sp] = match op {
                    FOp::Push => lift(ins[1]),
                    FOp::F => f,
                    _ => f.exp(),
                };
                sp += 1;
            }
            FOp::Add | FOp::Sub | FOp::Mul | FOp::Div | FOp::Pow => {
                sp -= 1;
                let (a, b) = (st[sp - 1], st[sp]);
                st[sp - 1] = match op {
                    FOp::Add => a + b,
                    FOp::Sub => a - b,
                    FOp::Mul => a * b,
                    FOp::Div => a / b,
                    _ => a.pow(b),
                };
            }
            FOp::Exp => st[sp - 1] = st[sp - 1].exp(),
            FOp::Ln => st[sp - 1] = st[sp - 1].guard_floor(1e-30).ln(),
            FOp::Sqrt => st[sp - 1] = st[sp - 1].guard_floor(0.0).sqrt(),
            FOp::Abs => st[sp - 1] = st[sp - 1].abs(),
            FOp::InvLogit => st[sp - 1] = st[sp - 1].inv_logit(),
        }
    }
    st[0]
}

/// Whether a magnitude row carries a prediction-reading slot ([`FOp`]).
#[inline]
pub(crate) fn row_reads_f(mult: &[f64], n_sigma: usize) -> bool {
    n_sigma > 0 && mult.len() > 2 * n_sigma
}

/// The proportional loading raised to a `power(...)` exponent (#1182):
/// `g(f) = sign(f)·|f|^p` with its first two `f`-derivatives
/// `g' = p·|f|^(p−1)` and `g'' = p(p−1)·sign(f)·|f|^(p−2)`. `p = 1` gives
/// `(f, 1, 0)`, the proportional loading.
///
/// At `f = 0` the loading is `0`; under a pure proportional model the variance is then
/// guarded to the constant `MIN_VARIANCE` ([`variance_is_guarded`]), where every
/// consumer treats it as locally constant — so the
/// derivatives are reported as `0` there (`1` for the slope when `p = 1`,
/// the proportional value) rather than the `∞` a `p < 1` power would give,
/// which would otherwise turn `0·∞` into `NaN` in the dense-`R` assembly.
#[inline]
pub fn power_loading(f: f64, p: f64) -> (f64, f64, f64) {
    let a = f.abs();
    if a == 0.0 {
        return (0.0, if p == 1.0 { 1.0 } else { 0.0 }, 0.0);
    }
    let s = if f < 0.0 { -1.0 } else { 1.0 };
    let ap1 = a.ppowf(p - 1.0);
    (s * ap1 * a, p * ap1, p * (p - 1.0) * s * ap1 / a)
}

/// One sigma slot's magnitude-scaled loading coefficient and its first two
/// `f`-derivatives: the variance contribution is `(c·σ)²`, with `c1 = ∂c/∂f`
/// and `c2 = ∂²c/∂f²`. `c2` is `0` for every loading except a `power(...)`
/// slot's (#1182).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaledLoading {
    pub idx: usize,
    pub c: f64,
    pub c1: f64,
    pub c2: f64,
}

/// An observation's sigma loadings, inline: no error model loads more than two slots
/// (`combined`), and these are built per observation per objective evaluation, where a
/// `Vec` each was a heap allocation on the inner loop's hot path (#1564). Derefs to the
/// slice of its first `len` items; consumed by value it yields them in order.
#[derive(Clone, Copy, Debug)]
pub struct Loads<T: Copy> {
    len: usize,
    items: [T; 2],
}

impl<T: Copy> Loads<T> {
    fn empty(fill: T) -> Self {
        Loads { len: 0, items: [fill; 2] }
    }

    fn push(&mut self, x: T) {
        self.items[self.len] = x;
        self.len += 1;
    }
}

impl<T: Copy> std::ops::Deref for Loads<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.items[..self.len]
    }
}

impl<T: Copy> IntoIterator for Loads<T> {
    type Item = T;
    type IntoIter = std::iter::Take<std::array::IntoIter<T, 2>>;
    fn into_iter(self) -> Self::IntoIter {
        self.items.into_iter().take(self.len)
    }
}

/// Compute residual variance for a single observation
/// sigma_values: `[sigma1]` for additive/proportional, `[sigma1, sigma2]` for combined
///
/// A variance that cannot be scored (`NaN`, `≤ 0`, subnormal) is replaced by
/// `MIN_VARIANCE`; every positive normal variance is returned as it is (#2441).
#[inline]
pub fn residual_variance(error_model: ErrorModel, f_pred: f64, sigma_values: &[f64]) -> f64 {
    guard_variance(residual_variance_raw(error_model, f_pred, sigma_values))
}

/// [`residual_variance`] before the invalid-variance guard: the variance the
/// #958 derivative gates test with [`variance_is_guarded`].
#[inline]
pub fn residual_variance_raw(error_model: ErrorModel, f_pred: f64, sigma_values: &[f64]) -> f64 {
    match error_model {
        ErrorModel::Additive => {
            // V = sigma1^2
            sigma_values[0] * sigma_values[0]
        }
        ErrorModel::Proportional => {
            // V = (f * sigma1)^2
            let fs = f_pred * sigma_values[0];
            fs * fs
        }
        ErrorModel::Combined => {
            // V = (f * sigma1)^2 + sigma2^2
            let prop = f_pred * sigma_values[0];
            prop * prop + sigma_values[1] * sigma_values[1]
        }
        ErrorModel::LogCombined => {
            // V = sigma1^2 + (sigma2 / F)^2 at the log prediction f = log(F) (#2729).
            // Associated as the loadings sum `c·c·σ·σ` (`loadings_variance_g`) so
            // the value and the generic kernel agree bit for bit.
            let e = inv_exp_loading(f_pred);
            sigma_values[0] * sigma_values[0] + e * e * sigma_values[1] * sigma_values[1]
        }
    }
}

/// How one σ slot's loading coefficient `c(f)` depends on the prediction `f` the
/// residual is scored at; the slot's variance contribution is `(c·σ)²`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadingForm {
    /// `c = 1`: an additive slot.
    Const,
    /// `c = f`: a proportional slot (raised to `sign(f)·|f|^p` when its magnitude
    /// row carries a `power(...)` exponent, #1182).
    Prop,
    /// `c = exp(−f)`: the natural-unit additive slot of [`ErrorModel::LogCombined`]
    /// (#2729). `f` is the LTBS log prediction `log(max(F, LTBS_FLOOR))`, so
    /// `c = 1/max(F, LTBS_FLOOR)` — NONMEM's `ADD/IPR` with `IPR` floored. Not affine
    /// in `f`, so the slope and curvature are `−c` and `c`.
    InvExp,
}

/// The [`LoadingForm::InvExp`] coefficient `exp(−f)`.
#[inline]
fn inv_exp_loading(f: f64) -> f64 {
    (-f).pexp()
}

impl LoadingForm {
    /// `(c, ∂c/∂f, ∂²c/∂f²)` at `f`, without a `power(...)` exponent.
    #[inline]
    fn eval(self, f: f64) -> (f64, f64, f64) {
        match self {
            LoadingForm::Const => (1.0, 0.0, 0.0),
            LoadingForm::Prop => (f, 1.0, 0.0),
            LoadingForm::InvExp => {
                let e = inv_exp_loading(f);
                (e, -e, e)
            }
        }
    }

    /// The coefficient in generic arithmetic, so the dual kernel differentiates the
    /// same function the `f64` path evaluates.
    #[inline]
    pub fn coeff_g<T: crate::sens::num::PkNum>(self, f: T) -> T {
        match self {
            LoadingForm::Const => T::from_f64(1.0),
            LoadingForm::Prop => f,
            LoadingForm::InvExp => (T::from_f64(0.0) - f).exp(),
        }
    }
}

// ── ErrorSpec residual-variance math ─────────────────────────────────────────
//
// This module is the single owner of the residual variance-and-derivatives
// math, so the `ErrorSpec` dispatch layer lives with its primitive
// (`residual_variance`, above) and its consumers (below). It previously sat in
// `types.rs`, which meant `variance_at` had to reach back across the module
// boundary for `residual_variance`; `types.rs` now keeps only the `ErrorSpec`
// data definition + `obs_key`/`obs_keys` (data/dispatch concerns).
/// The most σ loadings one observation has (combined error: a proportional and an additive
/// slot), the size of `ErrorSpec::sigma_loading_shape`'s buffer.
pub const MAX_SIGMA_LOADINGS: usize = 2;

impl ErrorSpec {
    /// Observation-level loadings onto the flat residual-error vector.
    ///
    /// For an observation with prediction `f`, additive error contributes a
    /// coefficient of `1`, proportional error contributes `f`, and combined
    /// error contributes both. Multiplying these loadings by the residual
    /// sigma covariance matrix yields the scalar variance on the diagonal and
    /// the cross-observation covariance off diagonal.
    pub fn sigma_loadings(&self, cmt: usize, f: f64, n_sigma: usize) -> Vec<(usize, f64)> {
        self.sigma_loadings_inline(cmt, f, n_sigma).to_vec()
    }

    /// `∂(sigma loading coefficient)/∂f` for each slot an observation loads on, parallel in shape
    /// to [`ErrorSpec::sigma_loadings`](crate::types::ErrorSpec::sigma_loadings).
    ///
    /// The proportional slot loads `f` (slope `1`) and the additive slot the constant `1` (slope
    /// `0`), so for every error model but `LogCombined` the slopes do not depend on `f`.
    /// `LogCombined`'s natural-unit additive slot loads `exp(−f)`, whose slope does (#2729): it
    /// is reported as `NaN` here so a caller that has not passed the prediction cannot silently
    /// use a wrong value; use [`Self::sigma_loading_slopes_at`], exact for every model.
    ///
    /// The same slot presence as `sigma_loadings` lets the dense-`R` derivative
    /// ([`crate::stats::residual_error::compute_dr_df_matrices`]) reuse the bilinear
    /// cross-covariance assembly with value loadings replaced by slopes: `∂R_jk/∂f_j =
    /// cross(slopes_j, values_k)`.
    pub fn sigma_loading_slopes(&self, cmt: usize, n_sigma: usize) -> Vec<(usize, f64)> {
        self.loading_shape(cmt, n_sigma)
            .iter()
            .map(|&(i, form)| match form {
                LoadingForm::InvExp => (i, f64::NAN),
                _ => (i, form.eval(0.0).1),
            })
            .collect()
    }

    /// [`Self::sigma_loading_slopes`] at the prediction `f`: exact for every error model,
    /// including `LogCombined`'s `exp(−f)` slot (slope `−exp(−f)`, #2729). For the other
    /// models it equals [`Self::sigma_loading_slopes`] at any `f`.
    pub fn sigma_loading_slopes_at(&self, cmt: usize, f: f64, n_sigma: usize) -> Vec<(usize, f64)> {
        self.sigma_loading_slopes_inline(cmt, f, n_sigma).to_vec()
    }

    /// The slots an observation with key `cmt` loads on, in [`Self::sigma_loadings`]'s
    /// order, each with its [`LoadingForm`]. The one shape [`Self::sigma_loadings`],
    /// [`Self::sigma_loading_slopes`], [`Self::scaled_loadings`] and the generic
    /// likelihood kernel read, without a heap allocation — the kernel reads it for every
    /// row of every subject at every gradient.
    pub(crate) fn loading_shape(&self, cmt: usize, n_sigma: usize) -> Loads<(usize, LoadingForm)> {
        let mut out = Loads::empty((0, LoadingForm::Const));
        let (model, slots) = match self {
            ErrorSpec::Single(em) => (em, [(n_sigma > 0).then_some(0), (n_sigma > 1).then_some(1)]),
            ErrorSpec::PerCmt(map) | ErrorSpec::Selected { endpoints: map, .. } => {
                match by_cmt(map, cmt) {
                    Some(ep) => (
                        &ep.error_model,
                        [ep.sigma_idx.first().copied(), ep.sigma_idx.get(1).copied()],
                    ),
                    None => return out,
                }
            }
        };
        let forms: [Option<LoadingForm>; MAX_SIGMA_LOADINGS] = match model {
            ErrorModel::Additive => [Some(LoadingForm::Const), None],
            ErrorModel::Proportional => [Some(LoadingForm::Prop), None],
            ErrorModel::Combined => [Some(LoadingForm::Prop), Some(LoadingForm::Const)],
            // On the log scale the proportional part is a constant and the
            // natural-unit additive part loads `1/F = exp(−f)` (#2729).
            ErrorModel::LogCombined => [Some(LoadingForm::Const), Some(LoadingForm::InvExp)],
        };
        for (slot, form) in slots.into_iter().zip(forms) {
            if let (Some(i), Some(form)) = (slot, form) {
                out.push((i, form));
            }
        }
        out
    }

    /// [`Self::sigma_loadings`], inline.
    pub(crate) fn sigma_loadings_inline(
        &self, cmt: usize, f: f64, n_sigma: usize,
    ) -> Loads<(usize, f64)> {
        let mut out = Loads::empty((0, 0.0));
        for (i, form) in self.loading_shape(cmt, n_sigma) {
            out.push((i, form.eval(f).0));
        }
        out
    }

    /// [`Self::sigma_loading_slopes`], inline.
    pub(crate) fn sigma_loading_slopes_inline(
        &self, cmt: usize, f: f64, n_sigma: usize,
    ) -> Loads<(usize, f64)> {
        let mut out = Loads::empty((0, 0.0));
        for (i, form) in self.loading_shape(cmt, n_sigma) {
            out.push((i, form.eval(f).1));
        }
        out
    }

    /// Whether flat sigma slot `k`'s loading for the observation with key `cmt` depends on
    /// the prediction `f` — the slot that carries `∂v/∂f` (the proportional one, or
    /// `LogCombined`'s additive one, #2729).
    pub(crate) fn slot_reads_f(&self, cmt: usize, k: usize, n_sigma: usize) -> bool {
        self.loading_shape(cmt, n_sigma)
            .iter()
            .any(|&(i, form)| i == k && form != LoadingForm::Const)
    }

    /// Whether any slot of the observation with key `cmt` loads non-affinely in `f`
    /// ([`LoadingForm::InvExp`], #2729): the closed-form `∂v/∂f` shortcuts, which assume
    /// the only `f`-dependent slot is the proportional one, do not apply.
    fn has_inv_exp_slot(&self, cmt: usize, n_sigma: usize) -> bool {
        self.loading_shape(cmt, n_sigma).iter().any(|&(_, form)| form == LoadingForm::InvExp)
    }

    /// Residual variance including fixed residual correlations from
    /// `block_sigma`.
    pub fn variance_at_with_correlations(
        &self, cmt: usize, f_pred: f64, sigma: &[f64], correlations: &[ResidualCorrelation],
    ) -> f64 {
        if correlations.is_empty() {
            return self.variance_at(cmt, f_pred, sigma);
        }
        // The correlated variance is exactly [`variance_at_scaled`] with an
        // all-ones multiplier: an empty `mult` makes every loading's multiplier
        // default to 1.0. Delegate so the loading + cross-covariance formula
        // lives in one place (#484 review #9) and the magnitude path can never
        // silently diverge from the bare-sigma path.
        self.variance_at_scaled(cmt, f_pred, sigma, correlations, &[])
    }

    /// [`variance_at_with_correlations`](Self::variance_at_with_correlations) before
    /// the invalid-variance guard ([`variance_is_guarded`]).
    pub(crate) fn variance_at_with_correlations_raw(
        &self, cmt: usize, f_pred: f64, sigma: &[f64], correlations: &[ResidualCorrelation],
    ) -> f64 {
        if correlations.is_empty() {
            return self.variance_at_raw(cmt, f_pred, sigma);
        }
        self.variance_at_scaled_raw(cmt, f_pred, sigma, correlations, &[])
    }

    /// Residual variance with a per-observation custom magnitude (#484).
    ///
    /// Like [`variance_at_with_correlations`] but scales each sigma loading by
    /// the per-observation multiplier `mult[idx]` (1-based on the flat sigma
    /// vector, supplied by [`crate::types::RuvMagnitude::eval_obs`]). A `mult`
    /// of all ones reproduces [`variance_at_with_correlations`] exactly. Cross
    /// terms from `block_sigma` scale by the product of the two loadings'
    /// multipliers.
    ///
    /// [`variance_at_with_correlations`]: ErrorSpec::variance_at_with_correlations
    pub fn variance_at_scaled(
        &self, cmt: usize, f_pred: f64, sigma: &[f64], correlations: &[ResidualCorrelation],
        mult: &[f64],
    ) -> f64 {
        let mut loadings = Loads::empty((0, 0.0));
        for l in self.scaled_loadings(cmt, f_pred, sigma.len(), mult) {
            loadings.push((l.idx, l.c));
        }
        loadings_variance_g(&loadings, sigma, correlations, |k| correlations[k].rho)
    }

    /// [`variance_at_scaled`](Self::variance_at_scaled) before the invalid-variance
    /// guard ([`variance_is_guarded`]).
    pub(crate) fn variance_at_scaled_raw(
        &self, cmt: usize, f_pred: f64, sigma: &[f64], correlations: &[ResidualCorrelation],
        mult: &[f64],
    ) -> f64 {
        let mut loadings = Loads::empty((0, 0.0));
        for l in self.scaled_loadings(cmt, f_pred, sigma.len(), mult) {
            loadings.push((l.idx, l.c));
        }
        loadings_variance_raw_g(&loadings, sigma, correlations, |k| correlations[k].rho)
    }

    /// The magnitude-scaled loading of every sigma slot this observation loads
    /// on, with its `f`-slope and curvature: `c = coeff·m` (`c1 = slope·m`,
    /// `c2 = 0`) for a plain slot — the exact association every `_scaled`
    /// function used before #1182, so a model without a power form is
    /// unchanged bit for bit — and `(m·g, m·g', m·g'')` from
    /// [`power_loading`] for a proportional-type slot whose row carries an
    /// exponent ([`slot_exponent`]). Slot presence is
    /// [`sigma_loadings`](Self::sigma_loadings)'s.
    pub(crate) fn scaled_loadings(
        &self, cmt: usize, f: f64, n_sigma: usize, mult: &[f64],
    ) -> Loads<ScaledLoading> {
        let mut out = Loads::empty(ScaledLoading { idx: 0, c: 0.0, c1: 0.0, c2: 0.0 });
        for l in self.loading_shape(cmt, n_sigma).into_iter().map(|(idx, form)| {
            let m = mult.get(idx).copied().unwrap_or(1.0);
            // Only a proportional loading is raised to a power; a constant
            // slot's loading ignores its exponent entry.
            let l = match (form == LoadingForm::Prop)
                .then(|| slot_exponent(mult, n_sigma, idx))
                .flatten()
            {
                Some(p) if p != 1.0 => {
                    let (g, g1, g2) = power_loading(f, p);
                    ScaledLoading { idx, c: m * g, c1: m * g1, c2: m * g2 }
                }
                _ => {
                    let (coeff, slope, curv) = form.eval(f);
                    ScaledLoading {
                        idx,
                        c: coeff * m,
                        c1: slope * m,
                        // An affine loading's curvature is an exact `0`, not `0·m`.
                        c2: if curv == 0.0 { 0.0 } else { curv * m },
                    }
                }
            };
            // A prediction-reading magnitude `h(f)` (#3121) multiplies the loading:
            // `(h·c)' = h'c + hc'`, `(h·c)'' = h''c + 2h'c' + hc''`.
            match slot_fmag(mult, n_sigma, idx) {
                None => l,
                Some(prog) => {
                    use crate::sens::focei_kernel::{d2_const, d2_seed};
                    let h = eval_fmag(prog, d2_const, d2_seed(f));
                    let (h0, h1, h2) = (h.v.v, h.v.g[0], h.g[0].g[0]);
                    ScaledLoading {
                        idx,
                        c: h0 * l.c,
                        c1: h1 * l.c + h0 * l.c1,
                        c2: h2 * l.c + 2.0 * h1 * l.c1 + h0 * l.c2,
                    }
                }
            }
        }) {
            out.push(l);
        }
        out
    }

    /// Whether a loading of this row is not affine in `f`, so the closed `m²`-scaled
    /// slopes do not apply and `∂v/∂f`, `∂²v/∂f²` sum over [`Self::scaled_loadings`]:
    /// `LogCombined`'s `exp(−f)` slot (#2729), a `power(...)` exponent other than `1`
    /// (#1182), or a magnitude that reads the prediction (#3121).
    fn needs_loadings_path(&self, cmt: usize, n_sigma: usize, mult: &[f64]) -> bool {
        self.has_inv_exp_slot(cmt, n_sigma)
            || row_reads_f(mult, n_sigma)
            || self.prop_slot_exponent(cmt, n_sigma, mult).is_some_and(|p| p != 1.0)
    }

    /// The `power(...)` exponent of this observation's proportional slot, when
    /// its magnitude row carries one other than `1` (#1182).
    fn prop_slot_exponent(&self, cmt: usize, n_sigma: usize, mult: &[f64]) -> Option<f64> {
        let slot = self.prop_sigma_slot(cmt)?;
        // `prop_sigma_slot` is `Some(0)` for an additive `Single` too; only a
        // proportional loading is raised to a power.
        let is_prop = self
            .loading_shape(cmt, n_sigma)
            .iter()
            .any(|&(i, form)| i == slot && form == LoadingForm::Prop);
        if !is_prop {
            return None;
        }
        slot_exponent(mult, n_sigma, slot)
    }

    /// `SigmaType` for each entry of the flat global sigma vector, as a `Vec`
    /// of length `n_sigma`, so `FitResult` can label/scale every sigma.
    ///
    /// `Single` stamps the error model's own sigma types into the leading
    /// slots and leaves any further declared sigmas as `Additive`. `PerCmt`
    /// stamps the type of every sigma index each endpoint owns; sigmas not
    /// referenced by any endpoint default to `Additive`. Either way the
    /// returned length always equals `n_sigma`.
    pub fn sigma_types(&self, n_sigma: usize) -> Vec<SigmaType> {
        self.per_sigma(n_sigma, SigmaType::Additive, ErrorModel::sigma_types)
    }

    /// Whether each entry of the flat sigma vector is an SD on the log scale, as
    /// a `Vec` of length `n_sigma`: under log-transform-both-sides
    /// (`log_transform`, all endpoints or none), an additive endpoint's σ and a
    /// `log_combined` endpoint's PROP. A `log_combined` ADD is in natural `DV`
    /// units. Its CV% is the log-normal `√(exp(σ²) − 1)`, not `σ` (#3236).
    pub(crate) fn sigma_log_scale(&self, n_sigma: usize, log_transform: bool) -> Vec<bool> {
        self.per_sigma(n_sigma, false, |em| match em {
            ErrorModel::Additive => vec![log_transform],
            ErrorModel::LogCombined => vec![log_transform, false],
            _ => vec![false; em.n_sigma()],
        })
    }

    /// One `T` per entry of the flat sigma vector: `of(error_model)` stamped into
    /// the slots each endpoint owns (`Single`: the leading ones), `default` elsewhere.
    fn per_sigma<T: Copy>(
        &self, n_sigma: usize, default: T, of: impl Fn(ErrorModel) -> Vec<T>,
    ) -> Vec<T> {
        let mut out = vec![default; n_sigma];
        match self {
            ErrorSpec::Single(em) => {
                for (i, t) in of(*em).into_iter().enumerate() {
                    if i < out.len() {
                        out[i] = t;
                    }
                }
            }
            ErrorSpec::PerCmt(map) | ErrorSpec::Selected { endpoints: map, .. } => {
                for ep in map.values() {
                    let types = of(ep.error_model);
                    for (k, &idx) in ep.sigma_idx.iter().enumerate() {
                        if idx < out.len() {
                            out[idx] = types[k];
                        }
                    }
                }
            }
        }
        out
    }

    /// `d(residual variance)/d(prediction f)` for one observation at `cmt`.
    ///
    /// The score term the SAEM M-step needs alongside the variance. Additive
    /// endpoints contribute 0; proportional/combined endpoints contribute
    /// `2·f·σ_prop²` (σ_prop is the endpoint's proportional sigma, which is the
    /// first sigma for both `Proportional` and `Combined`). `Single` ignores
    /// `cmt`; `PerCmt` dispatches on the endpoint registered for `cmt`.
    #[inline]
    pub fn dvar_df(&self, cmt: usize, f: f64, sigma: &[f64]) -> f64 {
        // `Single` without the `exp(−f)` slot, the common spec: the gate below on the raw
        // variance, then the closed slope — the very expressions of the general path
        // ([`Self::dvar_df_raw`] reads `σ₀` as `sigma.first()`), without building the
        // loading shape to learn there is no such slot. `LogCombined` takes the general one.
        if let ErrorSpec::Single(em) = self {
            if !matches!(em, ErrorModel::LogCombined) {
                if variance_is_guarded(residual_variance_raw(*em, f, sigma)) {
                    return 0.0;
                }
                let prop_sigma = sigma.first().copied().unwrap_or(0.0);
                return match em {
                    ErrorModel::Additive => 0.0,
                    _ => 2.0 * f * prop_sigma * prop_sigma,
                };
            }
        }
        self.dvar_df_general(cmt, f, sigma)
    }

    fn dvar_df_general(&self, cmt: usize, f: f64, sigma: &[f64]) -> f64 {
        // One look-up of the endpoint, not one for each question below.
        if let Some((em, own, n)) = self.endpoint(cmt, sigma) {
            return ErrorSpec::Single(em).dvar_df_general(cmt, f, &own[..n]);
        }
        // Guard-aware derivative: where `variance_at` replaces the raw variance by
        // the constant `MIN_VARIANCE` (`variance_is_guarded`: NaN, ≤ 0 or
        // subnormal — e.g. `f = 0` under proportional error) the variance is
        // locally *constant* in `f` and its `∂v/∂f` is 0, not the raw `2·f·σ²`.
        // Returning the raw slope there makes every analytic path that consumes
        // `∂R/∂f` (the inner-EBE gradient's `coef`, the FOCEI Laplace `c̃` term,
        // the outer θ-gradient) disagree with the finite-difference objective
        // (#958). The gate asks the *raw* variance, so it fires exactly where the
        // value function substitutes: a valid variance below `MIN_VARIANCE` keeps
        // its live slope (#2441). A `NaN` (unregistered `PerCmt` cmt) is guarded
        // and returns 0, as the `None` arm of `dvar_df_raw` would.
        if variance_is_guarded(self.variance_at_raw(cmt, f, sigma)) {
            return 0.0;
        }
        if self.has_inv_exp_slot(cmt, sigma.len()) {
            return self.dvar_df_loadings(cmt, f, sigma, &[]);
        }
        self.dvar_df_raw(cmt, f, sigma)
    }

    /// `∂v/∂f = Σ 2·c·c'·σ²` summed over the scaled loadings — the form every loading
    /// that is not the plain affine proportional one takes (a `power(...)` slot, #1182;
    /// `LogCombined`'s `exp(−f)` slot, #2729). Ungated: the callers gate first.
    fn dvar_df_loadings(&self, cmt: usize, f: f64, sigma: &[f64], mult: &[f64]) -> f64 {
        self.scaled_loadings(cmt, f, sigma.len(), mult)
            .iter()
            .map(|l| {
                let sg = sigma.get(l.idx).copied().unwrap_or(0.0);
                2.0 * l.c * l.c1 * sg * sg
            })
            .sum()
    }

    /// `∂²v/∂f² = Σ 2·(c'² + c·c'')·σ²` over the scaled loadings; the companion of
    /// [`Self::dvar_df_loadings`]. Ungated.
    fn d2var_df2_loadings(&self, cmt: usize, f: f64, sigma: &[f64], mult: &[f64]) -> f64 {
        self.scaled_loadings(cmt, f, sigma.len(), mult)
            .iter()
            .map(|l| {
                let sg = sigma.get(l.idx).copied().unwrap_or(0.0);
                2.0 * (l.c1 * l.c1 + l.c * l.c2) * sg * sg
            })
            .sum()
    }

    /// Raw (ungated) `∂v/∂f` — the closed-form proportional slope before the
    /// invalid-variance gate. Both floored entry points share it so the
    /// closed form lives once: [`dvar_df`](Self::dvar_df) gates it on the
    /// unscaled `variance_at`, while [`dvar_df_scaled`](Self::dvar_df_scaled)
    /// gates it on the *scaled* variance it actually pairs with. Returns 0 for
    /// additive endpoints and for an unregistered `PerCmt` cmt.
    fn dvar_df_raw(&self, cmt: usize, f: f64, sigma: &[f64]) -> f64 {
        let (em, prop_sigma) = match self {
            ErrorSpec::Single(em) => (*em, sigma.first().copied().unwrap_or(0.0)),
            ErrorSpec::PerCmt(map) | ErrorSpec::Selected { endpoints: map, .. } => {
                match by_cmt(map, cmt) {
                    Some(ep) => (
                        ep.error_model,
                        ep.sigma_idx.first().and_then(|&i| sigma.get(i)).copied().unwrap_or(0.0),
                    ),
                    None => return 0.0,
                }
            }
        };
        match em {
            ErrorModel::Additive => 0.0,
            ErrorModel::Proportional | ErrorModel::Combined => 2.0 * f * prop_sigma * prop_sigma,
            // Its `f`-dependent slot is the additive one; the callers route it to
            // `dvar_df_loadings` before reaching here.
            ErrorModel::LogCombined => {
                unreachable!("LogCombined is routed to dvar_df_loadings")
            }
        }
    }

    /// Flat sigma-vector index of `cmt`'s proportional sigma (the slot a
    /// magnitude multiplier scales for the `f`-derivative chain): slot `0` for
    /// `Single`, the endpoint's first `sigma_idx` for `PerCmt`. `None` when
    /// `PerCmt` has no endpoint registered for `cmt`, or that endpoint declares
    /// no sigma at all — both cases the `_scaled` derivative callers treat as
    /// "no residual error here" (`0.0`). Single source for
    /// [`dvar_df_scaled`](Self::dvar_df_scaled) and
    /// [`d2var_df2_scaled`](Self::d2var_df2_scaled) so the two can't resolve a
    /// different slot for the same `(cmt, mult)` (#486 review).
    fn prop_sigma_slot(&self, cmt: usize) -> Option<usize> {
        match self {
            ErrorSpec::Single(_) => Some(0),
            ErrorSpec::PerCmt(map) | ErrorSpec::Selected { endpoints: map, .. } => {
                by_cmt(map, cmt)?.sigma_idx.first().copied()
            }
        }
    }

    /// `dvar_df` with a per-observation custom magnitude (#484).
    ///
    /// The proportional loading carries the multiplier `m_prop`, so the
    /// variance's `f`-dependent term is `(f·m_prop·σ_prop)²` and its `f`
    /// derivative scales by `m_prop²`. The proportional sigma is the first sigma
    /// slot for both `Proportional` and `Combined`; `mult` is indexed on the
    /// flat sigma vector. A `mult` of all ones reproduces [`dvar_df`].
    ///
    /// [`dvar_df`]: ErrorSpec::dvar_df
    pub fn dvar_df_scaled(&self, cmt: usize, f: f64, sigma: &[f64], mult: &[f64]) -> f64 {
        let Some(prop_slot) = self.prop_sigma_slot(cmt) else {
            return 0.0;
        };
        let m = mult.get(prop_slot).copied().unwrap_or(1.0);
        // Gate the guard on the *scaled* variance this derivative pairs with —
        // `variance_at_scaled` folds the magnitude `m` into the loading *before*
        // guarding, exactly as `residual_rd`/`residual_rd2` compute the R that
        // consumes this slope. Gating on the unscaled `variance_at` (via
        // `dvar_df`) would read 0 wherever the unscaled variance is guarded but the
        // scaled one is live (e.g. `m = 0` with an additive part) — the #958
        // analytic-vs-FD gradient mismatch, on the #484 magnitude path. `&[]`: correlations force FD upstream (diagonal-R
        // only here), matching the `residual_rd` call.
        if variance_is_guarded(self.variance_at_scaled_raw(cmt, f, sigma, &[], mult)) {
            return 0.0;
        }
        // A `power(...)` slot (#1182): `R = Σ (c·σ)²` with `c = m·sign(f)|f|^p`,
        // so `∂R/∂f = Σ 2·c·c'·σ²` — the additive slot has `c' = 0` and drops
        // out, exactly as it does from `dvar_df_raw`. `LogCombined`'s `exp(−f)`
        // slot (#2729) takes the same sum: its multiplier is the additive slot's,
        // not the `m_prop` the closed form below scales by.
        if self.needs_loadings_path(cmt, sigma.len(), mult) {
            return self.dvar_df_loadings(cmt, f, sigma, mult);
        }
        self.dvar_df_raw(cmt, f, sigma) * m * m
    }

    /// `d²(residual variance)/d(prediction f)²` for one observation at `cmt`.
    ///
    /// Additive endpoints contribute 0; proportional and combined endpoints `2·σ_prop²` (the
    /// `f²·σ_prop²` term has a constant second derivative). `Single` ignores `cmt`; `PerCmt`
    /// dispatches on the endpoint registered for `cmt` (used by the Almquist Laplace FOCEI
    /// gradient's θ-axis β_j chain, so multi-endpoint models need no call-site change).
    ///
    /// Guard-aware in `f` like [`dvar_df`](Self::dvar_df): where `variance_at` replaces an
    /// invalid raw variance by `MIN_VARIANCE` (`variance_is_guarded`), the variance is locally
    /// constant in `f`, so `∂²v/∂f² = 0`, not the raw `2·σ²` (#958).
    pub fn d2var_df2(&self, cmt: usize, f: f64, sigma: &[f64]) -> f64 {
        if variance_is_guarded(self.variance_at_raw(cmt, f, sigma)) {
            return 0.0;
        }
        if self.has_inv_exp_slot(cmt, sigma.len()) {
            return self.d2var_df2_loadings(cmt, f, sigma, &[]);
        }
        self.d2var_df2_raw(cmt, sigma)
    }

    /// Raw (ungated) `∂²v/∂f²` — the constant proportional curvature before the
    /// invalid-variance gate. Shared by [`d2var_df2`](Self::d2var_df2) (gated
    /// on the unscaled variance) and [`d2var_df2_scaled`](Self::d2var_df2_scaled)
    /// (gated on the scaled variance it pairs with). `f`-independent, so it takes
    /// no `f`. Returns 0 for additive endpoints and an unregistered `PerCmt` cmt.
    fn d2var_df2_raw(&self, cmt: usize, sigma: &[f64]) -> f64 {
        let (em, prop_sigma) = match self {
            ErrorSpec::Single(em) => (*em, sigma.first().copied().unwrap_or(0.0)),
            ErrorSpec::PerCmt(map) | ErrorSpec::Selected { endpoints: map, .. } => {
                match by_cmt(map, cmt) {
                    Some(ep) => (
                        ep.error_model,
                        ep.sigma_idx.first().and_then(|&i| sigma.get(i)).copied().unwrap_or(0.0),
                    ),
                    None => return 0.0,
                }
            }
        };
        match em {
            ErrorModel::Additive => 0.0,
            ErrorModel::Proportional | ErrorModel::Combined => 2.0 * prop_sigma * prop_sigma,
            ErrorModel::LogCombined => {
                unreachable!("LogCombined is routed to d2var_df2_loadings")
            }
        }
    }

    /// `d²(residual variance)/d(prediction f)²` with a per-observation custom magnitude
    /// (#484/#576), the second-derivative analogue of [`dvar_df_scaled`].
    ///
    /// The proportional loading carries the multiplier `m_prop`, so `f²·(m_prop·σ_prop)²`
    /// differentiates twice to `2·(m_prop·σ_prop)²`, i.e. [`d2var_df2`] scaled by `m_prop²`, the
    /// same `m²` factor [`dvar_df_scaled`] applies to `dvar_df`. This keeps the M3 censored
    /// curvature and the Gauss-Newton gradient (`gauss_newton.rs`) consistent under a custom RUV
    /// magnitude. A `mult` of all ones reproduces [`d2var_df2`].
    ///
    /// [`dvar_df_scaled`]: ErrorSpec::dvar_df_scaled
    /// [`dvar_df`]: ErrorSpec::dvar_df
    /// [`d2var_df2`]: ErrorSpec::d2var_df2
    pub fn d2var_df2_scaled(&self, cmt: usize, f: f64, sigma: &[f64], mult: &[f64]) -> f64 {
        let Some(prop_slot) = self.prop_sigma_slot(cmt) else {
            return 0.0;
        };
        let m = mult.get(prop_slot).copied().unwrap_or(1.0);
        // Gate on the scaled variance this curvature is the second derivative
        // of — same reasoning as `dvar_df_scaled`. Gating on the unscaled
        // `variance_at` (via `d2var_df2`) would leave the M3 covariance Hessian a
        // spurious `2·m²·σ²` where the scaled variance is guarded constant,
        // biasing the standard errors on the #484 magnitude path.
        if variance_is_guarded(self.variance_at_scaled_raw(cmt, f, sigma, &[], mult)) {
            return 0.0;
        }
        // A `power(...)` slot (#1182): `∂²(c²σ²)/∂f² = 2·(c'² + c·c'')·σ²`; the
        // curvature `c''` is what the affine loadings never had. So is
        // `LogCombined`'s `exp(−f)` slot (#2729).
        if self.needs_loadings_path(cmt, sigma.len(), mult) {
            return self.d2var_df2_loadings(cmt, f, sigma, mult);
        }
        self.d2var_df2_raw(cmt, sigma) * m * m
    }

    /// `d(residual variance)/d(log σ_k)` for one observation at `cmt`, where
    /// `k` indexes the flat global sigma vector. Zero when `σ_k` does not enter
    /// this observation's endpoint, so the SAEM sigma-gradient can sum this over
    /// every observation and have each sigma pick up only its own endpoint's
    /// contributions. (`Proportional` slot → `2·σ_k²·f²`, `Additive` slot →
    /// `2·σ_k²`.)
    pub fn dvar_dlogsigma(&self, cmt: usize, k: usize, f: f64, sigma: &[f64]) -> f64 {
        let sk = match sigma.get(k) {
            Some(&s) => s,
            None => return 0.0,
        };
        let sk2 = sk * sk;
        // `LogCombined` (#2729): its `SigmaType`s name what the slots *mean*
        // (a proportional and an additive error), not how they load on the log
        // prediction — slot `k`'s contribution is `(c·σ_k)²`, so `2·c²·σ_k²`.
        if self.has_inv_exp_slot(cmt, sigma.len()) {
            return self
                .loading_shape(cmt, sigma.len())
                .iter()
                .find(|&&(i, _)| i == k)
                .map(|&(_, form)| {
                    let c = form.eval(f).0;
                    2.0 * c * c * sk2
                })
                .unwrap_or(0.0);
        }
        // Resolve which `SigmaType` (if any) global index `k` plays for this
        // observation's endpoint.
        let stype = match self {
            ErrorSpec::Single(em) => em.sigma_types().get(k).copied(),
            ErrorSpec::PerCmt(map) | ErrorSpec::Selected { endpoints: map, .. } => {
                match by_cmt(map, cmt) {
                    Some(ep) => ep
                        .sigma_idx
                        .iter()
                        .position(|&i| i == k)
                        .and_then(|p| ep.error_model.sigma_types().get(p).copied()),
                    None => None,
                }
            }
        };
        match stype {
            Some(SigmaType::Proportional) => 2.0 * sk2 * f * f,
            Some(SigmaType::Additive) => 2.0 * sk2,
            None => 0.0,
        }
    }

    /// [`dvar_dlogsigma`](Self::dvar_dlogsigma) with a per-observation custom
    /// magnitude (#484 / #1029).
    ///
    /// Slot `k`'s variance contribution is `(coeff · m_k · σ_k)²`, so its
    /// `log σ_k` derivative is the unscaled one times `m_k²` — the multiplier
    /// rides the loading, exactly as it does in
    /// [`variance_at_scaled`](Self::variance_at_scaled). A `mult` of all ones
    /// reproduces `dvar_dlogsigma`.
    pub fn dvar_dlogsigma_scaled(
        &self, cmt: usize, k: usize, f: f64, sigma: &[f64], mult: &[f64],
    ) -> f64 {
        let m = mult.get(k).copied().unwrap_or(1.0);
        // A `power(...)` slot (#1182): its contribution is `(c·σ_k)²` with
        // `c = m·|f|^p`, so `∂/∂log σ_k = 2·c²·σ_k²` — the unscaled `2·σ_k²·f²`
        // has the wrong power of `f`.
        // A prediction-reading magnitude (#3121) likewise: `c = h(f)·…`.
        if row_reads_f(mult, sigma.len())
            || self.prop_sigma_slot(cmt) == Some(k)
                && self.prop_slot_exponent(cmt, sigma.len(), mult).is_some_and(|p| p != 1.0)
        {
            let sk = sigma.get(k).copied().unwrap_or(0.0);
            return self
                .scaled_loadings(cmt, f, sigma.len(), mult)
                .iter()
                .find(|l| l.idx == k)
                .map(|l| 2.0 * l.c * l.c * sk * sk)
                .unwrap_or(0.0);
        }
        self.dvar_dlogsigma(cmt, k, f, sigma) * m * m
    }

    /// Residual variance for one observation, dispatching on its compartment.
    ///
    /// For `Single` the `cmt` is ignored and the full `sigma` slice is used. For `PerCmt` the
    /// endpoint registered for `cmt` selects the error model and slices `sigma` by its
    /// `sigma_idx`. Returns `NaN` when `cmt` has no registered endpoint or an endpoint's
    /// `sigma_idx` points outside `sigma` (defensive; fit-time validation and
    /// `build_error_spec` rule it out, so only a hand-constructed model reaches it).
    /// Whether the residual variance depends on the prediction `f` for any endpoint
    /// (proportional or combined). When `false` (purely additive), FOCE's choice of evaluation
    /// point (linearized `f0` vs population `f(η=0)`) is irrelevant and the cheap path stays
    /// bit-identical. Gates the FOCE population-variance (`f(η=0)`) treatment in the marginal,
    /// analytical gradient, and covariance step.
    pub fn has_f_dependent_variance(&self) -> bool {
        match self {
            ErrorSpec::Single(em) => !matches!(em, ErrorModel::Additive),
            ErrorSpec::PerCmt(map) | ErrorSpec::Selected { endpoints: map, .. } => {
                map.values().any(|ep| !matches!(ep.error_model, ErrorModel::Additive))
            }
        }
    }

    /// Global `sigma.values` indices of the additive component of every
    /// `Combined` or `LogCombined` endpoint (the second sigma slot). De-duplicated; empty when
    /// no endpoint is combined.
    pub fn combined_additive_sigma_indices(&self) -> Vec<usize> {
        match self {
            ErrorSpec::Single(ErrorModel::Combined | ErrorModel::LogCombined) => vec![1],
            ErrorSpec::Single(_) => Vec::new(),
            ErrorSpec::PerCmt(map) | ErrorSpec::Selected { endpoints: map, .. } => {
                let mut out = Vec::new();
                for endpoint in map.values() {
                    if matches!(
                        endpoint.error_model,
                        ErrorModel::Combined | ErrorModel::LogCombined
                    ) {
                        if let Some(&idx) = endpoint.sigma_idx.get(1) {
                            if !out.contains(&idx) {
                                out.push(idx);
                            }
                        }
                    }
                }
                out
            }
        }
    }

    // `Single` (one error model for every endpoint, the common spec) is read inline, so the
    // per-row dispatch the inner loop runs a million times a fit is a compare and the
    // variance expression; the per-endpoint spec stays out of line in `variance_at_by`.
    #[inline]
    pub fn variance_at(&self, cmt: usize, f_pred: f64, sigma: &[f64]) -> f64 {
        match self {
            ErrorSpec::Single(em) => residual_variance(*em, f_pred, sigma),
            _ => self.variance_at_by(cmt, f_pred, sigma, residual_variance),
        }
    }

    /// [`variance_at`](Self::variance_at) before the invalid-variance guard
    /// ([`variance_is_guarded`]). `NaN` for an unregistered `PerCmt` cmt, as there.
    #[inline]
    pub(crate) fn variance_at_raw(&self, cmt: usize, f_pred: f64, sigma: &[f64]) -> f64 {
        match self {
            ErrorSpec::Single(em) => residual_variance_raw(*em, f_pred, sigma),
            _ => self.variance_at_by(cmt, f_pred, sigma, residual_variance_raw),
        }
    }

    fn variance_at_by(
        &self, cmt: usize, f_pred: f64, sigma: &[f64], score: fn(ErrorModel, f64, &[f64]) -> f64,
    ) -> f64 {
        match self {
            ErrorSpec::Single(em) => score(*em, f_pred, sigma),
            _ => match self.endpoint(cmt, sigma) {
                Some((em, sg, n)) => score(em, f_pred, &sg[..n]),
                None => f64::NAN,
            },
        }
    }

    /// [`RowVariance`] of the rows with key `cmt`; `None` for an error model whose loadings are not
    /// affine in `f`, and where `Self::endpoint` has none.
    fn row_variance(&self, cmt: usize, sigma: &[f64]) -> Option<RowVariance> {
        let (em, sigma) = match self {
            ErrorSpec::Single(em) => {
                let mut own = [0.0; 2];
                for (k, s) in own.iter_mut().take(em.n_sigma()).enumerate() {
                    *s = *sigma.get(k)?;
                }
                (*em, own)
            }
            _ => self.endpoint(cmt, sigma).map(|(em, own, _)| (em, own))?,
        };
        (!matches!(em, ErrorModel::LogCombined)).then_some(RowVariance { em, sigma })
    }

    /// The endpoint registered for `cmt`: its error model and that model's own sigmas (one for
    /// additive and proportional, two for combined; on the stack, as it is read per observation).
    /// `None` for `Single`, an unregistered `cmt` and a malformed spec or sigma length.
    fn endpoint(&self, cmt: usize, sigma: &[f64]) -> Option<(ErrorModel, [f64; 2], usize)> {
        let (ErrorSpec::PerCmt(map) | ErrorSpec::Selected { endpoints: map, .. }) = self else {
            return None;
        };
        let ep = by_cmt(map, cmt)?;
        let n = ep.error_model.n_sigma().min(2);
        let mut own = [0.0; 2];
        for (k, slot) in own.iter_mut().take(n).enumerate() {
            *slot = *sigma.get(*ep.sigma_idx.get(k)?)?;
        }
        Some((ep.error_model, own, n))
    }
}

/// The residual variance of one endpoint's rows as a function of the prediction, its error model
/// and sigmas looked up: [`residual_rd2`] without a magnitude, bit for bit.
#[derive(Clone, Copy)]
pub struct RowVariance {
    em: ErrorModel,
    sigma: [f64; 2],
}

impl RowVariance {
    /// `R`, `∂R/∂f` and `∂²R/∂f²` at `f`.
    #[inline(always)]
    pub fn rd2(self, f: f64) -> (f64, f64, f64) {
        let raw = residual_variance_raw(self.em, f, &self.sigma);
        if variance_is_guarded(raw) {
            return (guard_variance(raw), 0.0, 0.0);
        }
        let s = self.sigma[0];
        match self.em {
            ErrorModel::Additive => (raw, 0.0, 0.0),
            _ => (raw, 2.0 * f * s * s, 2.0 * s * s),
        }
    }
}

/// The [`RowVariance`] of a subject's rows in turn: one look-up per run of rows with one endpoint.
pub struct RowVariances<'a> {
    /// `None`: the rows' variance is more than their endpoint's (a magnitude, correlations).
    of: Option<(&'a ErrorSpec, &'a [f64])>,
    last: Option<(usize, Option<RowVariance>)>,
}

impl<'a> RowVariances<'a> {
    /// For rows whose variance their endpoint and `sigma` give, when `plain`.
    pub fn new(spec: &'a ErrorSpec, sigma: &'a [f64], plain: bool) -> Self {
        RowVariances { of: plain.then_some((spec, sigma)), last: None }
    }
    /// That of a row with endpoint key `key`; `None` where the general functions must answer.
    #[inline]
    pub fn at(&mut self, key: usize) -> Option<RowVariance> {
        let (spec, sigma) = self.of?;
        match self.last {
            Some((k, r)) if k == key => r,
            _ => {
                let r = spec.row_variance(key, sigma);
                self.last = Some((key, r));
                r
            }
        }
    }
}

/// Compute the R diagonal (vector of residual variances for all observations),
/// dispatching the error model per observation by compartment. `obs_cmts` is
/// parallel to `ipreds` (`subject.obs_cmts`); for single-endpoint models the
/// CMT is ignored.
pub fn compute_r_diag(
    error_spec: &ErrorSpec, ipreds: &[f64], obs_cmts: &[usize], sigma_values: &[f64],
) -> Vec<f64> {
    ipreds
        .iter()
        .zip(obs_cmts.iter())
        .map(|(&f, &cmt)| error_spec.variance_at(cmt, f, sigma_values))
        .collect()
}

/// [`compute_r_diag`] with the optional per-observation custom-magnitude
/// multiplier (#484 / #1029): `Some(mult)` routes each observation through
/// [`ErrorSpec::variance_at_scaled`], `None` reproduces the bare
/// [`ErrorSpec::variance_at`] association exactly (the two differ by ~1 ULP
/// under IEEE-754 reassociation, so the split is preserved, not merged).
pub fn compute_r_diag_maybe_scaled(
    error_spec: &ErrorSpec, ipreds: &[f64], obs_cmts: &[usize], sigma_values: &[f64],
    ruv_mult: Option<&[Vec<f64>]>,
) -> Vec<f64> {
    let Some(mult) = ruv_mult else {
        return compute_r_diag(error_spec, ipreds, obs_cmts, sigma_values);
    };
    ipreds
        .iter()
        .zip(obs_cmts.iter())
        .enumerate()
        .map(|(j, (&f, &cmt))| error_spec.variance_at_scaled(cmt, f, sigma_values, &[], &mult[j]))
        .collect()
}

/// Gaussian observation NLL `Σ_j ½(ln V_j + (y_j − f_j)²/V_j)` from a supplied prediction
/// vector, with the per-observation custom magnitude (#484 / #1029) and the `iiv_on_ruv`
/// variance scale folded in.
///
/// Single owner of the "score these predictions against this magnitude" formula so a
/// diagonal-`R` estimator can evaluate it at a *perturbed* parameter point. SAEM's M-step θ
/// gradient forward-differences this whole quantity when a magnitude is active, capturing the
/// prediction channel and the magnitude's direct-θ channel (an analytic `∂nll/∂f` would drop
/// the second).
///
/// `frem_var[j] = Some(v)` overrides observation `j`'s variance outright (FREM covariate
/// pseudo-observations use `EPSCOV²` and carry neither the magnitude nor `ruv_scale`).
/// Variances are guarded ([`guard_variance`]) as in the callers' inline loops and predictions
/// are not floored (#2440). Censored (M3) rows are **not** handled; `BloqMethod::M3` callers
/// take their own path.
#[allow(clippy::too_many_arguments)]
pub fn gaussian_obs_nll_scaled(
    error_spec: &ErrorSpec, err_keys: &[usize], observations: &[f64], preds: &[f64],
    sigma_values: &[f64], correlations: &[ResidualCorrelation], ruv_scale: f64,
    frem_var: Option<&[Option<f64>]>, ruv_mult: Option<&[Vec<f64>]>,
) -> f64 {
    let mut nll = 0.0_f64;
    for (j, (&y, &f_raw)) in observations.iter().zip(preds.iter()).enumerate() {
        // No prediction floor (#2440): `f` may be negative (additive model, or log(c)
        // under LTBS), and flooring it here — but not in the base NLL a caller
        // differences this against — put the floor itself, over `h`, into the
        // `ruv_mult` θ gradient. Only the variance is floored.
        let f = f_raw;
        let frem_vj = frem_var.and_then(|o| o.get(j)).and_then(|x| *x);
        let v = match frem_vj {
            Some(vv) => vv.max(MIN_VARIANCE),
            None => {
                // Same dispatch as `CompiledModel::residual_variance_at_scaled`,
                // correlations and all, so a caller's base NLL and the perturbed
                // one it differences against are built by identical arithmetic.
                let raw = match ruv_mult {
                    Some(m) => error_spec.variance_at_scaled(
                        err_keys[j],
                        f,
                        sigma_values,
                        correlations,
                        &m[j],
                    ),
                    None => error_spec.variance_at(err_keys[j], f, sigma_values),
                };
                guard_variance(raw * ruv_scale)
            }
        };
        let resid = y - f;
        nll += 0.5 * (v.pln() + resid * resid / v);
    }
    // #2440: with no prediction floor a non-finite prediction makes a NaN here, and
    // the `ruv_mult` θ gradient differences this against a finite base NLL — a NaN
    // there poisons the whole gradient. Return the `1e20` sentinel instead, the value
    // `obs_nll_subject_from_preds` gives the same prediction, so this forward
    // difference behaves exactly like the full-FD path's (`obs_nll_subject_into`).
    if nll.is_finite() {
        nll
    } else {
        SUBJECT_SENTINEL_NLL
    }
}

/// The structure a subject's residual covariance `R` is built from (#1081).
///
/// Every consumer that asks "can `R` couple two observation rows?" asks
/// [`is_dense`](Self::is_dense) on one of these (directly, or through
/// `ModelParameters::residual_is_dense` / `CompiledModel::residual_is_dense`), and every
/// dense-`R` builder takes one, so a second source of off-diagonal terms is one field here
/// and one clause in `is_dense`, not ~45 call sites that would each silently score a
/// correlated model with independent residuals if missed.
/// `tests/residual_is_dense_is_the_one_predicate.rs` keeps it that way.
///
/// The per-observation *diagonal* helpers ([`ErrorSpec::variance_at_with_correlations`],
/// [`compute_r_diag_with_correlations`], [`compute_iwres_with_correlations`]) keep taking the
/// `block_sigma` pairs directly: those carry the within-observation `combined(...)` term, a
/// property of the pairs, not of `R`'s shape.
#[derive(Debug, Clone, Copy)]
pub struct ResidualCov<'a> {
    /// The `block_sigma` off-diagonal correlations (#847) — the live ones from the
    /// parameter set being scored, or the model's declaration.
    pub pairs: &'a [ResidualCorrelation],
    /// A `correlation <kind>(RHO) by COL` line resolved at the θ being scored
    /// (#1081). The blocks it couples are the subject's `obs_rgroup`.
    pub serial: Option<SerialCov>,
    /// The model's FREM block, whose pseudo-observations `R` does not hold ([`Self::holds`]).
    pub frem: Option<&'a crate::types::FremConfig>,
}

/// A `correlation` line's structure and its `ρ` at the θ being scored (#1081).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SerialCov {
    pub kind: crate::types::ResidualSerialKind,
    pub rho: f64,
}

impl<'a> ResidualCov<'a> {
    /// Whether `R` holds observation `j`: every one but a FREM pseudo-observation.
    pub fn holds(&self, subject: &Subject, j: usize) -> bool {
        self.frem.and_then(|c| c.row(subject, j)).is_none()
    }

    /// The structure carried by a bare `block_sigma` correlation list — the shape every
    /// `pub` builder taking `&[ResidualCorrelation]` describes.
    pub fn block_sigma(pairs: &'a [ResidualCorrelation]) -> Self {
        Self { pairs, serial: None, frem: None }
    }

    /// Can `R` hold an off-diagonal term? The one predicate for "take the dense-`R`
    /// path" (#1081). Whether a given subject's `R` actually couples two rows is
    /// [`has_cross_observation_residual`]'s question; this is the model-level one.
    pub fn is_dense(&self) -> bool {
        !self.pairs.is_empty() || self.serial.is_some()
    }
}

/// Compute residual variances including fixed residual correlations from
/// `block_sigma`.
pub fn compute_r_diag_with_correlations(
    error_spec: &ErrorSpec, ipreds: &[f64], obs_cmts: &[usize], sigma_values: &[f64],
    correlations: &[ResidualCorrelation],
) -> Vec<f64> {
    if correlations.is_empty() {
        return compute_r_diag(error_spec, ipreds, obs_cmts, sigma_values);
    }
    ipreds
        .iter()
        .zip(obs_cmts.iter())
        .map(|(&f, &cmt)| {
            error_spec.variance_at_with_correlations(cmt, f, sigma_values, correlations)
        })
        .collect()
}

fn observation_occasion_key(occasions: &[u32], j: usize) -> u32 {
    occasions.get(j).copied().unwrap_or(0)
}

/// Do observations `j` and `k` belong to the same correlated residual block?
///
/// When the data carries an `L2` grouping id (NONMEM's level-2 data item), it is
/// authoritative: a row with a nonzero `L2` pairs **only** with rows sharing that
/// id, so the user controls exactly which records form one correlated
/// observation unit (total/unbound of a draw, replicate assays, any paired
/// endpoints). Rows with no `L2` id (`0`, or an empty `obs_l2` when the dataset
/// has no `L2` column) fall back to the implicit `(time, occasion)` rule, where
/// "time" is one instant ([`crate::types::same_instant`]): an observation the
/// reader moved a ULP below a co-timed `MDV=1` / `EVID=2` row still pairs with
/// its co-timed twin (#1959).
fn same_residual_block(
    obs_times: &[f64], _obs_raw_times: &[f64], occasions: &[u32], obs_l2: &[i64], j: usize,
    k: usize,
) -> bool {
    let l2j = obs_l2.get(j).copied().unwrap_or(0);
    let l2k = obs_l2.get(k).copied().unwrap_or(0);
    if l2j != 0 || l2k != 0 {
        // At least one row is explicitly grouped: pair iff same L2 id.
        return l2j == l2k;
    }
    crate::types::same_instant(obs_times, j, k)
        && observation_occasion_key(occasions, j) == observation_occasion_key(occasions, k)
}

/// One observation's residual variance from its σ-loadings `(idx, c)`:
/// `Σ c²σ² + 2Σ_ρ c_i c_j ρ σ_i σ_j`, guarded by [`variance_is_guarded`]: a value
/// that cannot be scored becomes the constant `MIN_VARIANCE` (zero jet); every
/// positive normal value is kept with its jet (#2441). Loadings, σ and ρ may all be
/// dual or tape values (`rho(k)` is correlation `k`'s ρ). The single formula behind
/// [`ErrorSpec::variance_at_scaled`] (instantiated at `f64`) and the adjoint's generic
/// `R` ([`r_matrix_g`]).
pub fn loadings_variance_g<T: crate::sens::num::PkNum>(
    loadings: &[(usize, T)], sigma: &[T], correlations: &[ResidualCorrelation],
    rho: impl Fn(usize) -> T,
) -> T {
    match loadings_variance_sum(loadings, sigma, correlations, rho) {
        // `variance_is_guarded` through the branch API (a recording records it, #2786).
        Some(v) if !v.br_cmp_c(crate::sens::num::BranchCmp::Ge, f64::MIN_POSITIVE) => {
            T::from_f64(MIN_VARIANCE)
        }
        Some(v) => v,
        None => T::from_f64(f64::NAN),
    }
}

/// [`loadings_variance_g`] before the invalid-variance guard.
pub fn loadings_variance_raw_g<T: crate::sens::num::PkNum>(
    loadings: &[(usize, T)], sigma: &[T], correlations: &[ResidualCorrelation],
    rho: impl Fn(usize) -> T,
) -> T {
    loadings_variance_sum(loadings, sigma, correlations, rho).unwrap_or(T::from_f64(f64::NAN))
}

/// The loadings sum, or `None` for a malformed row (no loadings, or a σ index past the
/// slice) — which both variants report as an unguarded `NaN`, so a spec error is never
/// scored as a finite row.
fn loadings_variance_sum<T: crate::sens::num::PkNum>(
    loadings: &[(usize, T)], sigma: &[T], correlations: &[ResidualCorrelation],
    rho: impl Fn(usize) -> T,
) -> Option<T> {
    if loadings.is_empty() {
        return None;
    }
    let mut v = T::from_f64(0.0);
    for &(idx, c) in loadings {
        let &s = sigma.get(idx)?;
        v = v + c * c * s * s;
    }
    for (k, corr) in correlations.iter().enumerate() {
        let ci = loadings.iter().find(|l| l.0 == corr.sigma_i).map(|l| l.1);
        let cj = loadings.iter().find(|l| l.0 == corr.sigma_j).map(|l| l.1);
        let (Some(ci), Some(cj)) = (ci, cj) else {
            continue;
        };
        let (&si, &sj) = (sigma.get(corr.sigma_i)?, sigma.get(corr.sigma_j)?);
        v = v + T::from_f64(2.0) * ci * cj * rho(k) * si * sj;
    }
    Some(v)
}

/// `(V, ∂V/∂f, ∂²V/∂f²)` of one row *with* its `block_sigma` correlations: the shared
/// loadings formula ([`loadings_variance_g`]) over a second-order dual in `f`. The
/// row-wise FOCEI objective uses it for a correlated model whose subject has censored or
/// FREM rows, so it scores the same correlated variance the inner objective does.
pub fn residual_rd2_corr(
    error_spec: &ErrorSpec, cmt: usize, f: f64, sigma: &[f64],
    correlations: &[ResidualCorrelation], mult: Option<&[f64]>,
) -> (f64, f64, f64) {
    use crate::sens::dual2::Dual2;
    use crate::sens::num::PkNum;
    let fd = <Dual2<1> as PkNum>::var(f, 0);
    let loads: Vec<(usize, Dual2<1>)> = error_spec
        .scaled_loadings(cmt, f, sigma.len(), mult.unwrap_or(&[]))
        .into_iter()
        .map(|l| (l.idx, fd.lift2(l.c, l.c1, l.c2)))
        .collect();
    let sig: Vec<Dual2<1>> = sigma.iter().map(|&x| Dual2::<1>::constant(x)).collect();
    let v = loadings_variance_g(&loads, &sig, correlations, |k| {
        Dual2::<1>::constant(correlations[k].rho)
    });
    (v.value, v.grad[0], v.hess[0][0])
}

/// The residual covariance `R(f)` over a generic numeric type: the diagonal, the
/// `block_sigma` cross-observation pairs and the serial `correlation` terms. Built from
/// the same formulas as [`compute_r_matrix_with_correlations_scaled_cov`]
/// (`loadings_variance_g`, `cross_observation_covariance`, `same_slot_covariance`, and
/// the [`SerialShape`] coefficients), with the pair structure taken from the value
/// loadings.
///
/// `loadings(j)` gives row `j`'s σ loadings as generic values of its prediction (and of
/// any residual-magnitude parameters), and `σ`, the `block_sigma` ρ's (`rho(k)` for
/// correlation `k`) and the serial ρ are generic too, so on the adjoint's tape `R`
/// carries exact derivatives in `f` and in every residual parameter.
///
/// It also returns `R`'s coupling blocks (`RBlocks`): the connected components of the
/// pairs it wrote, read from the same pair lists, so an entry between two blocks is the
/// structural zero `T::from_f64(0.0)` it was initialised to. A factorisation that skips
/// those entries does the same arithmetic on every nonzero one (#3060).
#[allow(clippy::too_many_arguments)]
pub fn r_matrix_g<T: crate::sens::num::PkNum>(
    loadings: impl Fn(usize) -> Vec<(usize, T)>, n: usize, subject: &Subject, sigma: &[T],
    cov: ResidualCov<'_>, rho: impl Fn(usize) -> T, serial_rho: Option<T>,
) -> (Vec<Vec<T>>, RBlocks) {
    let lt: Vec<Vec<(usize, T)>> = (0..n).map(&loadings).collect();
    let mut r = vec![vec![T::from_f64(0.0); n]; n];
    for j in 0..n {
        r[j][j] = loadings_variance_g(&lt[j], sigma, cov.pairs, &rho);
    }
    let mut blocks = RBlocks::singletons(n);
    if !cov.is_dense() {
        return (r, blocks);
    }
    // The pairing reads the loadings' slots only (the value covariance it also returns is
    // recomputed below on `T`): no value of a generic number is read.
    let lf: Vec<Vec<(usize, f64)>> =
        lt.iter().map(|l| l.iter().map(|&(i, _)| (i, 0.0)).collect()).collect();
    let Some(entries) = coupled_entries(&lf, subject, sigma.len(), cov) else {
        // Every entry is written: one block.
        return (vec![vec![T::from_f64(f64::NAN); n]; n], RBlocks::one(n));
    };
    for (j, k, coupling) in entries {
        let v = match (coupling, serial_rho) {
            (Coupling::Sigma, _) => {
                cross_observation_covariance(&lt[j], &lt[k], sigma, cov.pairs, &rho)
            }
            // C_jk(ρ) on `T`, so the serial ρ is differentiated exactly to every
            // order (#2786: a recording takes the power, not a jet at ρ's value).
            (Coupling::Serial(shape), Some(rho)) => {
                shape.coefficient(rho) * same_slot_covariance(&lt[j], &lt[k], sigma)
            }
            (Coupling::Serial(_), None) => continue,
        };
        r[j][k] = r[j][k] + v;
        r[k][j] = r[k][j] + v;
        blocks.join(j, k);
    }
    (r, blocks.finish())
}

/// The coupling blocks of a residual covariance `R` ([`r_matrix_g`]): rows in different
/// blocks have a structural zero between them, so `R` is block diagonal up to a permutation
/// and its Cholesky factor, inverse and every `R⁻¹·X` with `X` sharing the pattern are too.
/// A model whose correlation couples pairs of observations (`correlation cs(RHO) by PAIR`,
/// a `block_sigma` pair at one time) has `n/2` blocks of 2 where the dense factorisation does
/// `n³/6` work and the solves behind `∂R` another `n³` per random effect (#3060).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RBlocks {
    /// Per row, its block's representative (a union–find parent until [`Self::finish`], then
    /// the block's smallest row).
    of: Vec<usize>,
    /// Per representative, the rows of its block in ascending order (after
    /// [`Self::finish`]; empty for a row that represents no block).
    rows: Vec<Vec<usize>>,
}

impl RBlocks {
    /// Every row its own block (a diagonal `R`).
    pub(crate) fn singletons(n: usize) -> Self {
        RBlocks { of: (0..n).collect(), rows: Vec::new() }.finish()
    }

    /// One block of every row (a dense `R`).
    pub(crate) fn one(n: usize) -> Self {
        RBlocks { of: vec![0; n], rows: Vec::new() }.finish()
    }

    fn root(&mut self, mut j: usize) -> usize {
        while self.of[j] != j {
            self.of[j] = self.of[self.of[j]];
            j = self.of[j];
        }
        j
    }

    pub(crate) fn join(&mut self, j: usize, k: usize) {
        let (a, b) = (self.root(j), self.root(k));
        // The smaller row is the root, so a finished block's representative is its first row.
        let (lo, hi) = (a.min(b), a.max(b));
        self.of[hi] = lo;
    }

    pub(crate) fn finish(mut self) -> Self {
        let n = self.of.len();
        for j in 0..n {
            let r = self.root(j);
            self.of[j] = r;
        }
        let mut rows: Vec<Vec<usize>> = vec![Vec::new(); n];
        for j in 0..n {
            rows[self.of[j]].push(j);
        }
        self.rows = rows;
        self
    }

    /// The rows `R` couples row `j` to, `j` included, ascending.
    pub(crate) fn rows(&self, j: usize) -> &[usize] {
        &self.rows[self.of[j]]
    }

    /// Blocks given per row as a group label (a test's fixture, no `R` built).
    #[cfg(test)]
    pub(crate) fn from_groups(group: &[usize]) -> Self {
        let mut b = RBlocks { of: (0..group.len()).collect(), rows: Vec::new() };
        for j in 0..group.len() {
            for k in 0..j {
                if group[k] == group[j] {
                    b.join(k, j);
                }
            }
        }
        b.finish()
    }

    /// Whether rows `j` and `k` are in one block (`R[j][k]` may be nonzero).
    #[cfg(test)]
    pub(crate) fn same(&self, j: usize, k: usize) -> bool {
        self.of[j] == self.of[k]
    }

    /// The number of rows.
    pub(crate) fn len(&self) -> usize {
        self.of.len()
    }
}

fn cross_observation_covariance<T: crate::sens::num::PkNum>(
    load_j: &[(usize, T)], load_k: &[(usize, T)], sigma_values: &[T],
    correlations: &[ResidualCorrelation], rho: impl Fn(usize) -> T,
) -> T {
    let mut cov = T::from_f64(0.0);
    for (a, b, c) in cross_terms(load_j, load_k, correlations) {
        let at = |i: usize| sigma_values.get(i).copied();
        let (Some(si), Some(sj)) = (at(correlations[c].sigma_i), at(correlations[c].sigma_j))
        else {
            return T::from_f64(f64::NAN);
        };
        cov = cov + load_j[a].1 * load_k[b].1 * (rho(c) * si * sj);
    }
    cov
}

/// The terms of [`cross_observation_covariance`], each `ρ_c·(a·σ)(b·σ)`: the positions of `a`
/// among row `j`'s loadings and of `b` among row `k`'s, and the correlation `c`. A row holding
/// both of a correlation's slots owns it as a within-observation term.
pub(crate) fn cross_terms<'a, T>(
    load_j: &'a [(usize, T)], load_k: &'a [(usize, T)], correlations: &'a [ResidualCorrelation],
) -> impl Iterator<Item = (usize, usize, usize)> + 'a {
    let at = |l: &[(usize, T)], slot: usize| l.iter().position(|(i, _)| *i == slot);
    correlations.iter().enumerate().flat_map(move |(c, corr)| {
        let (ji, jj) = (at(load_j, corr.sigma_i), at(load_j, corr.sigma_j));
        let (ki, kj) = (at(load_k, corr.sigma_i), at(load_k, corr.sigma_j));
        let own = (ji.is_some() && jj.is_some()) || (ki.is_some() && kj.is_some());
        let terms = if own { [None, None] } else { [ji.zip(kj), jj.zip(ki)] };
        terms.into_iter().flatten().map(move |(a, b)| (a, b, c))
    })
}

/// Whether `block_sigma`'s `correlations` pair any two rows (the first `match_partners` finds).
pub(crate) fn couples_rows(
    loadings: impl Fn(usize) -> Vec<(usize, f64)>, subject: &Subject,
    correlations: &[ResidualCorrelation],
) -> bool {
    let (times, raw) = (&subject.obs_times, &subject.obs_raw_times);
    let n = subject.observations.len();
    (0..n).any(|j| {
        (j + 1..n).any(|k| {
            same_residual_block(times, raw, &subject.occasions, &subject.obs_l2, j, k)
                && loadings_share_correlation(&loadings(j), &loadings(k), correlations)
        })
    })
}

/// How a residual covariance couples two rows (`coupled_entries`).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Coupling {
    /// A `block_sigma` pair: `cross_terms`.
    Sigma,
    /// A `correlation` line: `C(ρ)·Σ_s (a_s·σ_s)(b_s·σ_s)`.
    Serial(SerialShape),
}

/// The products `λ_ja·λ_kb` of a coupled entry `R_jk`: their loadings' positions and the
/// correlation whose `ρ` weights a `block_sigma` one (past the pairs' for a `correlation` line).
pub(crate) fn coupling_terms(
    coupling: Coupling, slots_j: &[(usize, f64)], slots_k: &[(usize, f64)],
    pairs: &[ResidualCorrelation],
) -> Vec<(usize, usize, usize)> {
    match coupling {
        Coupling::Sigma => cross_terms(slots_j, slots_k, pairs).collect(),
        Coupling::Serial(_) => (slots_j.iter().enumerate())
            .filter_map(|(a, s)| Some((a, slots_k.iter().position(|t| t.0 == s.0)?, pairs.len())))
            .collect(),
    }
}

/// Every entry `R_jk`, `j < k`, that `cov` can write for `subject`, whose rows load the σ slots
/// `loadings` names (their values are not read). A pair both kinds couple is listed twice, its
/// entry their sum. `None` for a population without its residual blocks.
pub(crate) fn coupled_entries(
    loadings: &[Vec<(usize, f64)>], subject: &Subject, n_sigma: usize, cov: ResidualCov<'_>,
) -> Option<Vec<(usize, usize, Coupling)>> {
    let mut out: Vec<(usize, usize, Coupling)> = match_partners(
        loadings,
        &subject.obs_times,
        &subject.obs_raw_times,
        &subject.occasions,
        &subject.obs_l2,
        &vec![0.0; n_sigma],
        cov.pairs,
    )
    .into_iter()
    .map(|(j, k, _)| (j, k, Coupling::Sigma))
    .collect();
    if let Some(serial) = cov.serial {
        let pairs = serial_pairs_shape(
            serial.kind,
            &subject.obs_rgroup,
            &subject.obs_times,
            &subject.obs_raw_times,
            loadings.len(),
        )?;
        out.extend(pairs.into_iter().map(|(j, k, shape)| (j, k, Coupling::Serial(shape))));
    }
    Some(out)
}

/// The covariance of two rows' residuals under a `correlation` line, over a number type: what the
/// filter of an SDE model conditions a later record's residual with. `loadings(j, f)` are row
/// `j`'s σ loadings at the prediction `f`. `None` without a line or a subject's residual blocks.
pub(crate) fn serial_covariance_g<'a, T: crate::sens::num::PkNum + 'a>(
    model: &crate::types::CompiledModel, subject: &Subject, sigma: &'a [T], rho: T, scale: T,
    loadings: impl Fn(usize, T) -> Vec<(usize, T)> + 'a,
) -> Option<impl Fn(usize, T, usize, T) -> T + 'a> {
    let n = subject.obs_times.len();
    let pairs = serial_pairs_shape(
        model.residual_serial.as_ref()?.kind,
        &subject.obs_rgroup,
        &subject.obs_times,
        &subject.obs_raw_times,
        n,
    )?;
    let shapes: std::collections::HashMap<(usize, usize), SerialShape> =
        pairs.into_iter().map(|(j, k, shape)| ((j, k), shape)).collect();
    Some(move |j: usize, fj: T, k: usize, fk: T| match shapes.get(&(j.min(k), j.max(k))) {
        None => T::from_f64(0.0),
        Some(shape) => {
            let shared = same_slot_covariance(&loadings(j, fj), &loadings(k, fk), sigma);
            shape.coefficient(rho) * shared * scale
        }
    })
}

/// Do observations `j` and `k` share at least one `block_sigma` cross
/// correlation, judged purely from which sigma slots their loadings occupy?
///
/// This mirrors the slot bookkeeping of `cross_observation_covariance`
/// (identical within-observation skip) but ignores the loading *coefficients*,
/// so the answer is independent of the prediction values. A pure proportional
/// row at `f = 0` keeps its slot (as `(idx, 0.0)`), so it still pairs with its
/// partner and the derivative builders keep emitting the nonzero slope-loading
/// cross term.
pub fn loadings_share_correlation(
    load_j: &[(usize, f64)], load_k: &[(usize, f64)], correlations: &[ResidualCorrelation],
) -> bool {
    correlations.iter().any(|corr| {
        let j_has_i = load_j.iter().any(|(idx, _)| *idx == corr.sigma_i);
        let j_has_j = load_j.iter().any(|(idx, _)| *idx == corr.sigma_j);
        let k_has_i = load_k.iter().any(|(idx, _)| *idx == corr.sigma_i);
        let k_has_j = load_k.iter().any(|(idx, _)| *idx == corr.sigma_j);
        // A row carrying both slots owns the correlation as a within-observation
        // term, not a cross-observation one (matches `cross_observation_covariance`).
        if (j_has_i && j_has_j) || (k_has_i && k_has_j) {
            return false;
        }
        (j_has_i && k_has_j) || (j_has_j && k_has_i)
    })
}

/// Match observations into cross-covariance pairs within each residual block.
///
/// [`same_residual_block`] decides which rows may pair; the grouping source sets the rule:
///
/// * **Explicit `L2` group**: the rows are one user-declared correlated unit, so **every**
///   complementary pair is correlated (all-to-all), keeping a 3+ endpoint block's full
///   cross-covariance structure. Over-grouping true replicates makes the block indefinite and
///   fails `R.cholesky()` loudly (the user's grouping is wrong, not a silent drop).
/// * **`(time, occasion)` fallback**: replicate assays cannot be told apart, so partners are
///   matched **one-to-one, greedily in row order** (each unmatched row takes the first later
///   unmatched row in its block with a nonzero cross covariance). This yields disjoint 2×2
///   pairs, so a co-temporal 4-row replicate block stays PD instead of collapsing to the
///   invalid sentinel (#827).
///
/// Returns `(j, k, cov)` triples with `j < k`. `cov` is the value-loading cross covariance
/// the two `R` builders reuse; the derivative builders take only the `(j, k)` pairing and
/// recompute with slope loadings (`loadings[j]` are observation `j`'s sigma value loadings;
/// slot presence is identical for slope loadings).
fn match_partners(
    loadings: &[Vec<(usize, f64)>], obs_times: &[f64], obs_raw_times: &[f64], occasions: &[u32],
    obs_l2: &[i64], sigma_values: &[f64], correlations: &[ResidualCorrelation],
) -> Vec<(usize, usize, f64)> {
    let n = loadings.len();
    let mut pairs = Vec::new();
    if correlations.is_empty() {
        return pairs;
    }
    // Fallback (no L2) pairing is one-to-one: once a row is matched it is
    // consumed and starts no further pairs. Explicit L2 rows are never consumed,
    // so each pairs with every complementary row in its group (all-to-all).
    let mut consumed = vec![false; n];
    for j in 0..n {
        if consumed[j] || loadings[j].is_empty() {
            continue;
        }
        for k in (j + 1)..n {
            if consumed[k]
                || loadings[k].is_empty()
                || !same_residual_block(obs_times, obs_raw_times, occasions, obs_l2, j, k)
            {
                continue;
            }
            // Gate the pairing on the *structural* slot overlap, not the value
            // covariance: a pure proportional row whose prediction is momentarily
            // `f = 0` has a zero value-loading covariance but a nonzero slope
            // (derivative) cross term. Deciding on `cov != 0.0` would drop the
            // pair — and with it that derivative term — exactly at `f ≈ 0`, and
            // would let the pairing flicker as `f` crosses 0 across iterations.
            if !loadings_share_correlation(&loadings[j], &loadings[k], correlations) {
                continue;
            }
            let cov = cross_observation_covariance(
                &loadings[j],
                &loadings[k],
                sigma_values,
                correlations,
                |c| correlations[c].rho,
            );
            pairs.push((j, k, cov));
            let explicit = obs_l2.get(j).copied().unwrap_or(0) != 0
                && obs_l2.get(k).copied().unwrap_or(0) != 0;
            if !explicit {
                // (time, occasion) fallback: consume both rows and stop scanning
                // for more partners of `j` — disjoint one-to-one pairing.
                consumed[j] = true;
                consumed[k] = true;
                break;
            }
            // Explicit L2 group: keep scanning so `j` pairs with every
            // complementary row in its group (all-to-all).
        }
    }
    pairs
}

/// Write the off-diagonal cross-covariance entries of `R` from the matched pairs
/// produced by [`match_partners`]. Shared by both `R` builders so the
/// pairing-to-matrix fill lives in one place.
fn fill_cross_covariances(r: &mut DMatrix<f64>, pairs: &[(usize, usize, f64)]) {
    for &(j, k, cov) in pairs {
        r[(j, k)] = cov;
        r[(k, j)] = cov;
    }
}

/// The residual block of each observation row of `subject` under the model's
/// `correlation … by COL` line (#1081), parallel to `obs_times`: rows with the
/// same combined value of the `by` columns share a block, numbered from 1 in
/// first-row order; a row whose `by` value is missing (absent or NaN) is in none
/// (0). Empty when the model has no `correlation` line.
///
/// The value is the row's own covariate snapshot ([`Subject::obs_cov`]), so a
/// block is a set of rows, never a time window — the IOV occasion rule does not
/// enter.
///
/// A `by` that names one nested level (#1082 PR5, [`residual_level`]) groups the rows
/// by that level's groups instead: the key is the row's label path down to the level, so
/// `by ARM` puts arm 1 of study 1 and arm 1 of study 2 in two blocks, as the level does.
pub fn residual_groups(model: &crate::types::CompiledModel, subject: &Subject) -> Vec<u32> {
    let Some(serial) = &model.residual_serial else {
        return Vec::new();
    };
    let level = residual_level(model);
    let mut keys: Vec<Vec<u64>> = Vec::new();
    (0..subject.obs_times.len())
        .map(|j| {
            // A FREM pseudo-observation is a covariate's value, with no residual of the model's.
            if model.frem_config.as_ref().is_some_and(|c| c.row(subject, j).is_some()) {
                return 0;
            }
            let cov = subject.obs_cov(j);
            let key: Option<Vec<u64>> = match level {
                Some((levels, l)) => crate::stats::nested_levels::label_path(levels, cov)
                    .map(|path| path[..=l].to_vec()),
                None => serial
                    .by
                    .iter()
                    .map(|col| cov.get(col).filter(|v| !v.is_nan()).map(|v| v.to_bits()))
                    .collect(),
            };
            match key {
                None => 0,
                Some(key) => match keys.iter().position(|k| *k == key) {
                    Some(i) => i as u32 + 1,
                    None => {
                        keys.push(key);
                        keys.len() as u32
                    }
                },
            }
        })
        .collect()
}

/// The nested level a `correlation … by L` line names (#1082 PR5), with the model's
/// levels: `by` is the one name `L`, and `L` is a declared level of a model with more than
/// one (an exact, case-sensitive match on the level's name, whatever its `by` column is
/// called). `None` for every other line, whose `by` names data columns.
///
/// A one-level model has no named level here — its level is `iov_column`, whose parent is
/// `ID`, so the column grouping within `ID` already is the level's grouping.
pub fn residual_level(
    model: &crate::types::CompiledModel,
) -> Option<(&crate::types::NestedLevels, usize)> {
    let serial = model.residual_serial.as_ref()?;
    let levels = model.nested_levels()?;
    let [name] = serial.by.as_slice() else {
        return None;
    };
    let l = levels.levels.iter().position(|level| level.name == *name)?;
    Some((levels, l))
}

/// `population` with its residual blocks assigned — borrowed when the model has no
/// `correlation` line or every subject already carries them, else a copy with
/// [`assign_residual_groups`] applied (#1081). The one entry step for every public
/// function that draws or scores a dense `R` on a population it was handed rather than
/// one `fitted_population` prepared (`simulate()`, `compute_npde_npd`): such a caller has
/// no way to assign blocks itself, and an unassigned population gets a NaN `R`.
pub fn with_residual_blocks<'a>(
    model: &crate::types::CompiledModel, population: &'a crate::types::Population,
) -> std::borrow::Cow<'a, crate::types::Population> {
    let unassigned = model.residual_serial.is_some()
        && population.subjects.iter().any(|s| s.obs_rgroup.len() != s.obs_times.len());
    if !unassigned {
        return std::borrow::Cow::Borrowed(population);
    }
    let mut p = population.clone();
    assign_residual_groups(model, &mut p);
    std::borrow::Cow::Owned(p)
}

/// Give every subject of `population` its residual blocks ([`residual_groups`]),
/// the step a population takes before a model with a `correlation` line scores
/// it (#1081). A no-op for any other model.
pub fn assign_residual_groups(
    model: &crate::types::CompiledModel, population: &mut crate::types::Population,
) {
    if model.residual_serial.is_none() {
        return;
    }
    for s in &mut population.subjects {
        s.obs_rgroup = residual_groups(model, s);
    }
}

/// The row pairs a `correlation <kind>(RHO) by COL` line couples (#1081), as
/// `(j, k, C_jk)` with `j < k`: every two rows sharing a nonzero `obs_rgroup`,
/// with `C_jk = ρ` under `cs`, `ρ^|p_j − p_k|` under `ar1`, `p` being a row's
/// position among its block's rows in time order (the data `TIME`, ties broken by
/// row order — validation refuses a tie), and `ρ^|t_j − t_k|` under `car1`, `t`
/// the data `TIME` itself (validation refuses a tie, which would make `C_jk = 1`,
/// and a negative `ρ`). A pair with `C_jk = 0` is left out, so `ρ = 0` writes
/// nothing and `R` keeps the bits of the independent model.
///
/// `None` when `obs_rgroup` is not parallel to the observations: a population
/// that was never given its residual blocks (`assign_residual_groups`). The
/// builders turn that into a NaN `R`, which fails its factorisation, instead of
/// scoring the rows as independent.
fn serial_pairs(
    serial: SerialCov, obs_rgroup: &[u32], obs_times: &[f64], obs_raw_times: &[f64], n: usize,
) -> Option<Vec<(usize, usize, f64)>> {
    use crate::types::ResidualSerialKind::{Ar1, Car1, Cs};
    if n > 0 && obs_rgroup.len() != n {
        return None;
    }
    let time = |j: usize| crate::types::written_time(obs_times, obs_raw_times, j);
    let order = serial_order(obs_rgroup, &time);
    let mut out = Vec::new();
    for rows in order.chunk_by(|&a, &b| obs_rgroup[a] == obs_rgroup[b]) {
        // The correlation of each row with the one before it.
        let step: Vec<f64> = std::iter::once(1.0)
            .chain(rows.windows(2).map(|w| match serial.kind {
                Cs | Ar1 => serial.rho,
                Car1 => serial.rho.ppowf(time(w[1]) - time(w[0])),
            }))
            .collect();
        for (a, &j) in rows.iter().enumerate() {
            let mut c = 1.0;
            for (&k, &s) in rows[a + 1..].iter().zip(&step[a + 1..]) {
                c = if serial.kind == Cs { s } else { c * s };
                if c != 0.0 {
                    out.push((j.min(k), j.max(k), c));
                }
            }
        }
    }
    Some(out)
}

/// The rows of a residual block, block by block, each in time order (ties by row).
fn serial_order(obs_rgroup: &[u32], time: &impl Fn(usize) -> f64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..obs_rgroup.len()).filter(|&j| obs_rgroup[j] != 0).collect();
    order.cold_sort_by(&|&a, &b| {
        obs_rgroup[a].cmp(&obs_rgroup[b]).then(time(a).total_cmp(&time(b))).then(a.cmp(&b))
    });
    order
}

/// How a serial pair's coefficient depends on `ρ`: `ρ` itself (`cs`), or `ρᵉ` with
/// `e = |p_j − p_k|` (`ar1`, an integer) or `e = |t_j − t_k|` (`car1`).
#[derive(Clone, Copy, Debug)]
pub enum SerialShape {
    Linear,
    Power(f64),
    IntPower(i32),
}

impl SerialShape {
    /// `C(ρ)` on `T`: `ρ`, `ρ` multiplied by itself `lag` times, or `ρᵉ` (`1` at `e = 0`).
    pub fn coefficient<T: crate::sens::num::PkNum>(self, rho: T) -> T {
        match self {
            SerialShape::Linear => rho,
            SerialShape::IntPower(lag) => {
                (1..lag).fold(if lag == 0 { T::from_f64(1.0) } else { rho }, |a, _| a * rho)
            }
            SerialShape::Power(e) if e == 0.0 => T::from_f64(1.0),
            SerialShape::Power(e) => rho.pow(T::from_f64(e)),
        }
    }

    /// `C(ρ)` and `C'(ρ)`. The slope of `ρᵉ`, `0 < e < 1`, is infinite at `ρ = 0`, which a
    /// caller's start or a profile can hold: it reads 0, as a recorded power's does, so that the
    /// subject's other derivatives stay exact.
    pub(crate) fn coefficient_d1(self, rho: f64) -> (f64, f64) {
        match self {
            SerialShape::Linear => (rho, 1.0),
            SerialShape::IntPower(0) => (1.0, 0.0),
            SerialShape::IntPower(lag) => {
                let below = rho.powi(lag - 1);
                (below * rho, lag as f64 * below)
            }
            SerialShape::Power(e) if e == 0.0 => (1.0, 0.0),
            SerialShape::Power(e) if rho == 0.0 => (0.0, if e == 1.0 { 1.0 } else { 0.0 }),
            SerialShape::Power(e) => {
                let c = rho.ppowf(e);
                (c, e * c / rho)
            }
        }
    }
}

/// Each serial pair `(j, k)` with its coefficient's [`SerialShape`]: the pairs of one
/// residual group (`obs_rgroup`, `0` none), `ar1`'s lag from each row's position in its
/// group's time order. `None` when the population lacks its residual blocks.
fn serial_pairs_shape(
    kind: crate::types::ResidualSerialKind, obs_rgroup: &[u32], obs_times: &[f64],
    obs_raw_times: &[f64], n: usize,
) -> Option<Vec<(usize, usize, SerialShape)>> {
    if n == 0 {
        return Some(Vec::new());
    }
    if obs_rgroup.len() != n {
        return None;
    }
    let time = |j: usize| crate::types::written_time(obs_times, obs_raw_times, j);
    let mut pos = vec![0usize; n];
    if kind == crate::types::ResidualSerialKind::Ar1 {
        let order = serial_order(obs_rgroup, &time);
        let mut prev = None;
        let mut p = 0usize;
        for &j in &order {
            if prev != Some(obs_rgroup[j]) {
                prev = Some(obs_rgroup[j]);
                p = 0;
            }
            pos[j] = p;
            p += 1;
        }
    }
    let mut out = Vec::new();
    for j in 0..n {
        let g = obs_rgroup[j];
        if g == 0 {
            continue;
        }
        for k in (j + 1)..n {
            if obs_rgroup[k] != g {
                continue;
            }
            let shape = match kind {
                crate::types::ResidualSerialKind::Cs => SerialShape::Linear,
                crate::types::ResidualSerialKind::Ar1 => {
                    SerialShape::IntPower(pos[j].abs_diff(pos[k]) as i32)
                }
                crate::types::ResidualSerialKind::Car1 => {
                    SerialShape::Power((time(j) - time(k)).abs())
                }
            };
            out.push((j, k, shape));
        }
    }
    Some(out)
}

/// `Σ_s a_s b_s σ_s²` over the sigma slots both loadings occupy — the same-slot
/// covariance a `correlation` line scales by `C_jk` (#1081). Bilinear in the two
/// loadings, so the derivative builders pass slope (or curvature) loadings for
/// one side, exactly as they do for [`cross_observation_covariance`].
fn same_slot_covariance<T: crate::sens::num::PkNum>(
    load_a: &[(usize, T)], load_b: &[(usize, T)], sigma_values: &[T],
) -> T {
    let mut cov = T::from_f64(0.0);
    for &(idx, a) in load_a {
        if let Some(&(_, b)) = load_b.iter().find(|(i, _)| *i == idx) {
            let sg = sigma_values.get(idx).copied().unwrap_or(T::from_f64(f64::NAN));
            cov = cov + a * b * sg * sg;
        }
    }
    cov
}

/// Add a `correlation` line's off-diagonal terms to `R` (#1081):
/// `R_jk += C_jk · Σ_s c_{j,s} c_{k,s} σ_s²` with the value loadings `loadings`.
/// A population without its residual blocks gets a NaN `R` (see [`serial_pairs`]).
#[allow(clippy::too_many_arguments)]
fn fill_serial_covariances(
    r: &mut DMatrix<f64>, cov: ResidualCov<'_>, loadings: &[Vec<(usize, f64)>], obs_rgroup: &[u32],
    obs_times: &[f64], obs_raw_times: &[f64], sigma_values: &[f64],
) {
    let Some(serial) = cov.serial else {
        return;
    };
    let Some(pairs) = serial_pairs(serial, obs_rgroup, obs_times, obs_raw_times, loadings.len())
    else {
        r.fill(f64::NAN);
        return;
    };
    for (j, k, c) in pairs {
        let v = c * same_slot_covariance(&loadings[j], &loadings[k], sigma_values);
        r[(j, k)] += v;
        r[(k, j)] += v;
    }
}

/// Build the subject-level residual covariance matrix `R`.
///
/// The diagonal is the existing per-observation residual variance, including
/// within-observation `block_sigma` terms for `combined(...)` endpoints. When a
/// `block_sigma` off-diagonal connects sigmas used by different endpoint rows,
/// rows at the same subject time and occasion receive the corresponding
/// cross-observation covariance. This mirrors NONMEM-style paired endpoint
/// records such as total/unbound assays written as separate rows.
#[allow(clippy::too_many_arguments)]
pub fn compute_r_matrix_with_correlations(
    error_spec: &ErrorSpec, ipreds: &[f64], obs_cmts: &[usize], obs_times: &[f64],
    obs_raw_times: &[f64], occasions: &[u32], obs_l2: &[i64], sigma_values: &[f64],
    correlations: &[ResidualCorrelation],
) -> DMatrix<f64> {
    compute_r_matrix_with_correlations_cov(
        error_spec,
        ipreds,
        obs_cmts,
        obs_times,
        obs_raw_times,
        occasions,
        obs_l2,
        &[],
        sigma_values,
        ResidualCov::block_sigma(correlations),
    )
}

/// [`compute_r_matrix_with_correlations`] over a resolved [`ResidualCov`] — the
/// form every in-crate caller uses (#1081).
#[allow(clippy::too_many_arguments)]
pub fn compute_r_matrix_with_correlations_cov(
    error_spec: &ErrorSpec, ipreds: &[f64], obs_cmts: &[usize], obs_times: &[f64],
    obs_raw_times: &[f64], occasions: &[u32], obs_l2: &[i64], obs_rgroup: &[u32],
    sigma_values: &[f64], cov: ResidualCov<'_>,
) -> DMatrix<f64> {
    let correlations = cov.pairs;
    // NOTE: deliberately NOT delegated to `_scaled` with an empty multiplier.
    // The diagonal here goes through `compute_r_diag` → `residual_variance`,
    // which forms the proportional variance as `(f·σ)·(f·σ)`; `variance_at_scaled`
    // (the `_scaled` diagonal) forms it as `((f·f)·σ)·σ`. The two are equal in
    // exact arithmetic but differ by ~1 ULP under IEEE-754 reassociation on the
    // f-dependent term (~55% of proportional/combined rows), so delegating would
    // silently shift the bare-sigma R — and every OFV/CWRES built on it — off
    // its current bit-for-bit value. Keep the legacy diagonal form here. (The
    // magnitude path already uses the `_scaled` association by construction.)
    let n = ipreds.len();
    let mut r = DMatrix::<f64>::zeros(n, n);
    // Write the diagonal variance directly into `r` (mirrors
    // `compute_r_diag_with_correlations`) rather than building a throwaway Vec
    // and copying it in — this runs once per subject per FOCE inner/outer
    // iteration. The empty-correlation case delegates to `variance_at`, the
    // legacy `(f·σ)·(f·σ)` association the comment above relies on.
    if !cov.is_dense() {
        for (j, (&f, &cmt)) in ipreds.iter().zip(obs_cmts.iter()).enumerate() {
            r[(j, j)] = error_spec.variance_at(cmt, f, sigma_values);
        }
        return r;
    }
    for (j, (&f, &cmt)) in ipreds.iter().zip(obs_cmts.iter()).enumerate() {
        r[(j, j)] = error_spec.variance_at_with_correlations(cmt, f, sigma_values, correlations);
    }

    let loadings: Vec<Vec<(usize, f64)>> = ipreds
        .iter()
        .zip(obs_cmts.iter())
        .map(|(&f, &cmt)| error_spec.sigma_loadings(cmt, f, sigma_values.len()))
        .collect();
    let pairs = match_partners(
        &loadings,
        obs_times,
        obs_raw_times,
        occasions,
        obs_l2,
        sigma_values,
        correlations,
    );
    fill_cross_covariances(&mut r, &pairs);
    fill_serial_covariances(
        &mut r,
        cov,
        &loadings,
        obs_rgroup,
        obs_times,
        obs_raw_times,
        sigma_values,
    );
    r
}

/// Build the subject residual covariance matrix `R` with a per-observation
/// custom magnitude (#484). `mult` is the `[obs][sigma-slot]` multiplier matrix
/// from [`crate::types::RuvMagnitude::eval_obs`]; each observation's sigma
/// loadings are scaled by its row before forming the diagonal variance and any
/// `block_sigma` cross-covariance. NOTE: a `mult` whose rows are all ones does
/// **not** reproduce [`compute_r_matrix_with_correlations`] bit-for-bit. The
/// bare path forms the diagonal as `(f·σ)·(f·σ)` whereas the scaled path uses
/// `variance_at_scaled`'s reassociated `((f·f)·σ)·σ` form, which differs by
/// ~1 ULP on ~55% of proportional/combined rows. The two diagonal builders are
/// kept separate deliberately — do NOT re-collapse the bare path into
/// `_scaled(..., &[])` (that is the exact regression this revert prevents).
#[allow(clippy::too_many_arguments)]
pub fn compute_r_matrix_with_correlations_scaled(
    error_spec: &ErrorSpec, ipreds: &[f64], obs_cmts: &[usize], obs_times: &[f64],
    obs_raw_times: &[f64], occasions: &[u32], obs_l2: &[i64], sigma_values: &[f64],
    correlations: &[ResidualCorrelation], mult: &[Vec<f64>],
) -> DMatrix<f64> {
    compute_r_matrix_with_correlations_scaled_cov(
        error_spec,
        ipreds,
        obs_cmts,
        obs_times,
        obs_raw_times,
        occasions,
        obs_l2,
        &[],
        sigma_values,
        ResidualCov::block_sigma(correlations),
        mult,
    )
}

/// [`compute_r_matrix_with_correlations_scaled`] over a resolved [`ResidualCov`] —
/// the form every in-crate caller uses (#1081).
#[allow(clippy::too_many_arguments)]
pub fn compute_r_matrix_with_correlations_scaled_cov(
    error_spec: &ErrorSpec, ipreds: &[f64], obs_cmts: &[usize], obs_times: &[f64],
    obs_raw_times: &[f64], occasions: &[u32], obs_l2: &[i64], obs_rgroup: &[u32],
    sigma_values: &[f64], cov: ResidualCov<'_>, mult: &[Vec<f64>],
) -> DMatrix<f64> {
    let correlations = cov.pairs;
    let n = ipreds.len();
    let mut r = DMatrix::<f64>::zeros(n, n);
    let ones: Vec<f64> = Vec::new();
    let row = |j: usize| -> &[f64] { mult.get(j).map(|v| v.as_slice()).unwrap_or(&ones) };
    for j in 0..n {
        let f = ipreds[j];
        let cmt = obs_cmts.get(j).copied().unwrap_or(0);
        r[(j, j)] = error_spec.variance_at_scaled(cmt, f, sigma_values, correlations, row(j));
    }
    if !cov.is_dense() {
        return r;
    }
    // Scale each observation's loadings by its multiplier row before computing
    // the cross-observation covariance.
    let scale_loadings = |j: usize| -> Vec<(usize, f64)> {
        let f = ipreds[j];
        let cmt = obs_cmts.get(j).copied().unwrap_or(0);
        error_spec
            .scaled_loadings(cmt, f, sigma_values.len(), row(j))
            .into_iter()
            .map(|l| (l.idx, l.c))
            .collect()
    };
    let loadings: Vec<Vec<(usize, f64)>> = (0..n).map(scale_loadings).collect();
    let pairs = match_partners(
        &loadings,
        obs_times,
        obs_raw_times,
        occasions,
        obs_l2,
        sigma_values,
        correlations,
    );
    fill_cross_covariances(&mut r, &pairs);
    fill_serial_covariances(
        &mut r,
        cov,
        &loadings,
        obs_rgroup,
        obs_times,
        obs_raw_times,
        sigma_values,
    );
    r
}

/// Dense residual covariance `R`, dispatching on the optional per-observation
/// custom-magnitude multiplier: `Some(mult)` routes through the `_scaled`
/// association ([`compute_r_matrix_with_correlations_scaled`]) and `None` through
/// the bare ([`compute_r_matrix_with_correlations`]) diagonal form. The two are
/// equal in exact arithmetic but differ by ~1 ULP under IEEE-754 reassociation,
/// so the split is preserved (not merged). `obs_times`/`obs_raw_times`/
/// `occasions`/`obs_l2` are pulled off `subject`. Folds the identical `match`
/// that the FOCE/FOCEI/data-term/CWRES paths each carried.
pub fn r_matrix_maybe_scaled(
    error_spec: &ErrorSpec, preds: &[f64], err_keys: &[usize], subject: &Subject,
    sigma_values: &[f64], cov: ResidualCov<'_>, ruv_mult: Option<&[Vec<f64>]>,
) -> DMatrix<f64> {
    if let Some(r) = on_pk_rows(preds, err_keys, subject, cov, ruv_mult, |f, k, s, m| {
        r_matrix_maybe_scaled(error_spec, f, k, s, sigma_values, cov, m)
    }) {
        return r;
    }
    match ruv_mult {
        Some(mult) => compute_r_matrix_with_correlations_scaled_cov(
            error_spec,
            preds,
            err_keys,
            &subject.obs_times,
            &subject.obs_raw_times,
            &subject.occasions,
            &subject.obs_l2,
            &subject.obs_rgroup,
            sigma_values,
            cov,
            mult,
        ),
        None => compute_r_matrix_with_correlations_cov(
            error_spec,
            preds,
            err_keys,
            &subject.obs_times,
            &subject.obs_raw_times,
            &subject.occasions,
            &subject.obs_l2,
            &subject.obs_rgroup,
            sigma_values,
            cov,
        ),
    }
}

/// `matrix` over the subject's rows without its FREM pseudo-observations, whose rows and columns
/// are zero: the caller adds their own variance to the diagonal. `None` without any.
fn on_pk_rows(
    preds: &[f64], err_keys: &[usize], subject: &Subject, cov: ResidualCov<'_>,
    mult: Option<&[Vec<f64>]>,
    matrix: impl FnOnce(&[f64], &[usize], &Subject, Option<&[Vec<f64>]>) -> DMatrix<f64>,
) -> Option<DMatrix<f64>> {
    let n = preds.len();
    if (0..n).all(|j| cov.holds(subject, j)) {
        return None;
    }
    let rows: Vec<usize> = (0..n).filter(|&j| cov.holds(subject, j)).collect();
    fn of<T: Clone>(rows: &[usize], v: &[T]) -> Vec<T> {
        rows.iter().filter_map(|&j| v.get(j).cloned()).collect()
    }
    let own = Subject {
        obs_times: of(&rows, &subject.obs_times),
        obs_raw_times: of(&rows, &subject.obs_raw_times),
        occasions: of(&rows, &subject.occasions),
        obs_l2: of(&rows, &subject.obs_l2),
        obs_rgroup: of(&rows, &subject.obs_rgroup),
        ..Default::default()
    };
    let mult = mult.map(|m| of(&rows, m));
    let small = matrix(&of(&rows, preds), &of(&rows, err_keys), &own, mult.as_deref());
    let mut out = DMatrix::zeros(n, n);
    for (a, &j) in rows.iter().enumerate() {
        rows.iter().enumerate().for_each(|(b, &k)| out[(j, k)] = small[(a, b)]);
    }
    Some(out)
}

/// `∂R/∂f_m` matrices of the dense residual covariance built by
/// [`compute_r_matrix_with_correlations`] (or its `_scaled` variant), one symmetric `n×n`
/// matrix per observation `m`.
///
/// `dr[m]` is nonzero only in row/column `m`: every entry of `R` depends on the predictions
/// only through the two observations it couples, and each sigma loading is affine in `f`.
///   * diagonal: `∂R_mm/∂f_m`, the `f`-derivative of `variance_at_scaled`, including any
///     within-observation `block_sigma` cross term;
///   * off-diagonal `(m,k)` in the same residual block: `∂R_mk/∂f_m`, which, as
///     `cross_observation_covariance` is bilinear in the two observations' loadings, is that
///     cross-covariance with observation `m`'s *slope* loadings
///     ([`ErrorSpec::sigma_loading_slopes`]) in place of its value loadings.
///
/// Feeds the FOCEI interaction Hessian term `B_kl = tr(R⁻¹ ∂R/∂η_k R⁻¹ ∂R/∂η_l)` with
/// `∂R/∂η_k = Σ_m H[m,k]·dr[m]`. `mult` is the #484 per-observation magnitude matrix (`None`
/// ⇒ all ones), applied identically to value and slope loadings.
#[allow(clippy::too_many_arguments)]
pub fn compute_dr_df_matrices(
    error_spec: &ErrorSpec, ipreds: &[f64], obs_cmts: &[usize], obs_times: &[f64],
    obs_raw_times: &[f64], occasions: &[u32], obs_l2: &[i64], sigma_values: &[f64],
    correlations: &[ResidualCorrelation], mult: Option<&[Vec<f64>]>,
) -> Vec<DMatrix<f64>> {
    compute_dr_df_matrices_cov(
        error_spec,
        ipreds,
        obs_cmts,
        obs_times,
        obs_raw_times,
        occasions,
        obs_l2,
        &[],
        sigma_values,
        ResidualCov::block_sigma(correlations),
        mult,
    )
}

/// [`compute_dr_df_matrices`] over a resolved [`ResidualCov`] — the form every
/// in-crate caller uses (#1081).
#[allow(clippy::too_many_arguments)]
pub fn compute_dr_df_matrices_cov(
    error_spec: &ErrorSpec, ipreds: &[f64], obs_cmts: &[usize], obs_times: &[f64],
    obs_raw_times: &[f64], occasions: &[u32], obs_l2: &[i64], obs_rgroup: &[u32],
    sigma_values: &[f64], cov: ResidualCov<'_>, mult: Option<&[Vec<f64>]>,
) -> Vec<DMatrix<f64>> {
    let n = ipreds.len();
    let mut out = vec![DMatrix::<f64>::zeros(n, n); n];
    let ok = visit_dr_df_cov(
        error_spec,
        ipreds,
        obs_cmts,
        obs_times,
        obs_raw_times,
        occasions,
        obs_l2,
        obs_rgroup,
        sigma_values,
        cov,
        mult,
        &mut |m, i, j, v| {
            out[m][(i, j)] += v;
            if i != j {
                out[m][(j, i)] += v;
            }
        },
    );
    if !ok {
        out.iter_mut().for_each(|m| m.fill(f64::NAN));
    }
    out
}

/// `U`, the `∂R/∂f_m` family in one matrix: `∂R/∂f_m = e_m·u_mᵀ + u_m·e_mᵀ`, `u_m` its row `m`.
/// `f_m` moves only row and column `m` of `R`, so `U_mj = ∂R_mj/∂f_m`, half of it at `j = m`.
/// NaN when the residual blocks of a `correlation` line are missing.
pub fn row_slopes_cov(
    error_spec: &ErrorSpec, ipreds: &[f64], err_keys: &[usize], subject: &Subject,
    sigma_values: &[f64], cov: ResidualCov<'_>, mult: Option<&[Vec<f64>]>,
) -> DMatrix<f64> {
    if let Some(u) = on_pk_rows(ipreds, err_keys, subject, cov, mult, |f, k, s, m| {
        row_slopes_cov(error_spec, f, k, s, sigma_values, cov, m)
    }) {
        return u;
    }
    let n = ipreds.len();
    let mut u = DMatrix::<f64>::zeros(n, n);
    let ok = visit_dr_df_cov(
        error_spec,
        ipreds,
        err_keys,
        &subject.obs_times,
        &subject.obs_raw_times,
        &subject.occasions,
        &subject.obs_l2,
        &subject.obs_rgroup,
        sigma_values,
        cov,
        mult,
        &mut |m, i, j, v| {
            debug_assert_eq!(m, i);
            u[(m, j)] += if i == j { 0.5 * v } else { v };
        },
    );
    if !ok {
        u.fill(f64::NAN);
    }
    u
}

/// Every nonzero entry of the `∂R/∂f_m` family, as `sink(m, i, j, v)`: add `v` at
/// `(i, j)` and, when `i ≠ j`, at `(j, i)` of `∂R/∂f_m`. `i` is always `m`.
/// Returns `false` when the residual blocks of a `correlation` line are missing (the
/// builders then fill NaN). The single home of the formulas
/// [`compute_dr_df_matrices_cov`] stores.
#[allow(clippy::too_many_arguments)]
pub fn visit_dr_df_cov(
    error_spec: &ErrorSpec, ipreds: &[f64], obs_cmts: &[usize], obs_times: &[f64],
    obs_raw_times: &[f64], occasions: &[u32], obs_l2: &[i64], obs_rgroup: &[u32],
    sigma_values: &[f64], cov: ResidualCov<'_>, mult: Option<&[Vec<f64>]>,
    sink: &mut impl FnMut(usize, usize, usize, f64),
) -> bool {
    let correlations = cov.pairs;
    let n = ipreds.len();
    let (vload, sload, _) = value_slope_loadings(error_spec, ipreds, obs_cmts, sigma_values, mult);
    let floored = floored_rows(error_spec, ipreds, obs_cmts, sigma_values, correlations, mult);

    let pairs = match_partners(
        &vload,
        obs_times,
        obs_raw_times,
        occasions,
        obs_l2,
        sigma_values,
        correlations,
    );
    for m in 0..n {
        // A guarded diagonal is locally constant in `f` (#958, `ErrorSpec::dvar_df`).
        if vload[m].is_empty() || floored[m] {
            continue;
        }
        sink(m, m, m, diag_self_deriv(&vload[m], &sload[m], sigma_values, correlations));
    }
    // ∂R_jk/∂f_j for each matched pair (mirrors the pairing that builds `R`):
    // slope loadings of the differentiated row, value loadings of its partner.
    // Each row picks up one cross term per partner (all-to-all within an L2
    // group), so `dr[j]` and `dr[k]` carry independent slopes.
    for &(j, k, _) in &pairs {
        let djk =
            cross_observation_covariance(&sload[j], &vload[k], sigma_values, correlations, |c| {
                correlations[c].rho
            });
        sink(j, j, k, djk);
        let dkj =
            cross_observation_covariance(&sload[k], &vload[j], sigma_values, correlations, |c| {
                correlations[c].rho
            });
        sink(k, k, j, dkj);
    }
    // A `correlation` line's `R_jk = C_jk · Σ_s c_j c_k σ²` (#1081), bilinear in
    // the two rows' loadings like the pairs above: `∂R_jk/∂f_j` takes `j`'s slope.
    if let Some(serial) = cov.serial {
        match serial_pairs(serial, obs_rgroup, obs_times, obs_raw_times, n) {
            Some(spairs) => {
                for (j, k, c) in spairs {
                    let djk = c * same_slot_covariance(&sload[j], &vload[k], sigma_values);
                    sink(j, j, k, djk);
                    let dkj = c * same_slot_covariance(&sload[k], &vload[j], sigma_values);
                    sink(k, k, j, dkj);
                }
            }
            None => return false,
        }
    }
    true
}

/// Per-observation value loadings (coeff·mult), slope loadings (∂coeff/∂f·mult) and
/// the full [`ScaledLoading`] rows they were read from. The slope loadings carry the
/// SAME slot presence as the value loadings (additive slots appear with slope 0), so
/// the bilinear cross-covariance and its within-observation skip logic behave
/// identically. A `power(...)` slot (#1182) supplies `sign(f)|f|^p` and `p|f|^(p−1)` in
/// place of `f` and `1` (`ErrorSpec::scaled_loadings`).
#[allow(clippy::type_complexity)]
fn value_slope_loadings(
    error_spec: &ErrorSpec, ipreds: &[f64], obs_cmts: &[usize], sigma_values: &[f64],
    mult: Option<&[Vec<f64>]>,
) -> (Vec<Vec<(usize, f64)>>, Vec<Vec<(usize, f64)>>, Vec<Vec<ScaledLoading>>) {
    let n = ipreds.len();
    let empty: Vec<f64> = Vec::new();
    let mrow = |j: usize| -> &[f64] {
        mult.and_then(|m| m.get(j)).map(|v| v.as_slice()).unwrap_or(&empty)
    };
    let cmt_at = |j: usize| -> usize { obs_cmts.get(j).copied().unwrap_or(0) };
    let scaled: Vec<Vec<ScaledLoading>> = (0..n)
        .map(|j| {
            error_spec.scaled_loadings(cmt_at(j), ipreds[j], sigma_values.len(), mrow(j)).to_vec()
        })
        .collect();
    let vload: Vec<Vec<(usize, f64)>> =
        scaled.iter().map(|row| row.iter().map(|l| (l.idx, l.c)).collect()).collect();
    let sload: Vec<Vec<(usize, f64)>> =
        scaled.iter().map(|row| row.iter().map(|l| (l.idx, l.c1)).collect()).collect();
    (vload, sload, scaled)
}

/// Which rows' diagonal residual variance the value function replaces by the constant
/// `MIN_VARIANCE` ([`variance_is_guarded`] on the raw variance), decided by the same
/// arithmetic the dense `R` builders put on the diagonal: `variance_at_scaled` under a
/// magnitude, else `variance_at_with_correlations` — whose legacy `(f·σ)·(f·σ)`
/// association (with no `block_sigma` pair) differs from `variance_at_scaled`'s by an
/// ULP. On such a row `R_mm` is locally constant in `f`, so the dense `∂R/∂f` and
/// `∂²R/∂f²` visitors drop its diagonal self-terms — the gate `ErrorSpec::dvar_df`
/// applies on the diagonal path (#958). Off-diagonal entries are never guarded and keep
/// their terms.
fn floored_rows(
    error_spec: &ErrorSpec, ipreds: &[f64], obs_cmts: &[usize], sigma_values: &[f64],
    correlations: &[ResidualCorrelation], mult: Option<&[Vec<f64>]>,
) -> Vec<bool> {
    (0..ipreds.len())
        .map(|j| {
            let cmt = obs_cmts.get(j).copied().unwrap_or(0);
            let v = match mult {
                Some(m) => {
                    let row = m.get(j).map(|v| v.as_slice()).unwrap_or(&[]);
                    error_spec.variance_at_scaled_raw(
                        cmt,
                        ipreds[j],
                        sigma_values,
                        correlations,
                        row,
                    )
                }
                None => error_spec.variance_at_with_correlations_raw(
                    cmt,
                    ipreds[j],
                    sigma_values,
                    correlations,
                ),
            };
            variance_is_guarded(v)
        })
        .collect()
}

/// `∂R_mm/∂f_m`: the `f`-derivative of the diagonal residual variance
/// [`ErrorSpec::variance_at_scaled`], built from observation `m`'s value
/// loadings and their `f`-slopes (both already magnitude-scaled).
///
/// `V_mm = Σ_s (c_s σ_s)² + Σ_corr 2 c_i c_j ρ σ_i σ_j` (the within-observation
/// `block_sigma` cross term), so with `c_s' = slope_s`:
/// `∂V_mm/∂f = Σ_s 2 c_s c_s' σ_s² + Σ_corr 2 ρ σ_i σ_j (c_i' c_j + c_i c_j')`.
/// The invalid-variance guard is not applied here: the dense visitors skip a
/// guarded row's diagonal before calling this (`floored_rows`), the gate
/// [`ErrorSpec::dvar_df`] applies on the diagonal path.
fn diag_self_deriv(
    vload: &[(usize, f64)], sload: &[(usize, f64)], sigma_values: &[f64],
    correlations: &[ResidualCorrelation],
) -> f64 {
    let coeff = |loads: &[(usize, f64)], slot: usize| -> Option<f64> {
        loads.iter().find(|(i, _)| *i == slot).map(|(_, c)| *c)
    };
    let sig = |idx: usize| -> f64 { sigma_values.get(idx).copied().unwrap_or(0.0) };
    let mut d = 0.0;
    for &(idx, c) in vload {
        let s = coeff(sload, idx).unwrap_or(0.0);
        let sg = sig(idx);
        d += 2.0 * c * s * sg * sg;
    }
    for corr in correlations {
        let (Some(ci), Some(cj)) = (coeff(vload, corr.sigma_i), coeff(vload, corr.sigma_j)) else {
            continue;
        };
        let si_s = coeff(sload, corr.sigma_i).unwrap_or(0.0);
        let sj_s = coeff(sload, corr.sigma_j).unwrap_or(0.0);
        d += 2.0 * corr.rho * sig(corr.sigma_i) * sig(corr.sigma_j) * (si_s * cj + ci * sj_s);
    }
    d
}

/// Second-order `∂²R/∂f_a∂f_b` tensor of the dense residual covariance, the curvature
/// companion to [`compute_dr_df_matrices`], returned as `d2r[a][b]`, an `n×n` symmetric
/// matrix per ordered prediction pair (`d2r[a][b] == d2r[b][a]`).
///
/// Every sigma loading is affine in `f`, so its second derivative is zero, and each `R` entry
/// couples at most two observations; two families survive:
///
/// * `d2r[m][m]` has a single nonzero entry at `(m, m)`, `∂²R_mm/∂f_m²`, the second
///   `f`-derivative of `variance_at_scaled`. With `c_s' = slope_s`, `c_s'' = 0`, the
///   within-obs `block_sigma` cross term `2 ρ σ_i σ_j c_i c_j` differentiates twice to
///   `4 ρ σ_i σ_j c_i' c_j'` (see `diag_self_second_deriv`). Off-diagonal entries have
///   `∂²R_mk/∂f_m² = cross(c_m'', c_k) = 0`.
/// * `d2r[m][k]` for `m ≠ k` in the same residual block has nonzero entries at `(m, k)` and
///   `(k, m)`: `∂²R_mk/∂f_m∂f_k`, the cross-covariance with *both* observations' slope
///   loadings, `cross(slope_m, slope_k)` (bilinearity of `cross_observation_covariance`).
///
/// Feeds the dense FOCEI outer-gradient curvature coefficients (the `β`/`α'` reservoir in
/// `sens_outer_gradient`) and the inner Hessian response correction, via
/// `∂²R/∂η_k∂η_l = Σ_{m,m'} H[m,k] H[m',l] · d2r[m][m']` (plus the
/// `Σ_m (∂²f_m/∂η_k∂η_l) · ∂R/∂f_m` term carried by [`compute_dr_df_matrices`]). `mult` is the
/// #484 magnitude matrix, applied to the slope loadings as in the first-order path.
#[allow(clippy::too_many_arguments)]
pub fn compute_d2r_df2_matrices(
    error_spec: &ErrorSpec, ipreds: &[f64], obs_cmts: &[usize], obs_times: &[f64],
    obs_raw_times: &[f64], occasions: &[u32], obs_l2: &[i64], sigma_values: &[f64],
    correlations: &[ResidualCorrelation], mult: Option<&[Vec<f64>]>,
) -> Vec<Vec<DMatrix<f64>>> {
    compute_d2r_df2_matrices_cov(
        error_spec,
        ipreds,
        obs_cmts,
        obs_times,
        obs_raw_times,
        occasions,
        obs_l2,
        &[],
        sigma_values,
        ResidualCov::block_sigma(correlations),
        mult,
    )
}

/// [`compute_d2r_df2_matrices`] over a resolved [`ResidualCov`] — the form every
/// in-crate caller uses (#1081).
#[allow(clippy::too_many_arguments)]
pub fn compute_d2r_df2_matrices_cov(
    error_spec: &ErrorSpec, ipreds: &[f64], obs_cmts: &[usize], obs_times: &[f64],
    obs_raw_times: &[f64], occasions: &[u32], obs_l2: &[i64], obs_rgroup: &[u32],
    sigma_values: &[f64], cov: ResidualCov<'_>, mult: Option<&[Vec<f64>]>,
) -> Vec<Vec<DMatrix<f64>>> {
    let n = ipreds.len();
    let mut out = vec![vec![DMatrix::<f64>::zeros(n, n); n]; n];
    let ok = visit_d2r_df2_cov(
        error_spec,
        ipreds,
        obs_cmts,
        obs_times,
        obs_raw_times,
        occasions,
        obs_l2,
        obs_rgroup,
        sigma_values,
        cov,
        mult,
        &mut |a, b, i, j, v| {
            out[a][b][(i, j)] += v;
            if i != j {
                out[a][b][(j, i)] += v;
            }
        },
    );
    if !ok {
        out.iter_mut().flat_map(|row| row.iter_mut()).for_each(|m| m.fill(f64::NAN));
    }
    out
}

/// Every nonzero entry of the `∂²R/∂f_a∂f_b` tensor, as `sink(a, b, i, j, v)`: add `v`
/// at `(i, j)` and, when `i ≠ j`, at `(j, i)` of `∂²R/∂f_a∂f_b`. For `a ≠ b`, `{i, j} =
/// {a, b}`; for `a = b`, one of `i`, `j` is `a`. Returns `false` when a `correlation`
/// line's residual blocks are missing. The single home of the formulas
/// [`compute_d2r_df2_matrices_cov`] stores.
#[allow(clippy::too_many_arguments)]
fn visit_d2r_df2_cov(
    error_spec: &ErrorSpec, ipreds: &[f64], obs_cmts: &[usize], obs_times: &[f64],
    obs_raw_times: &[f64], occasions: &[u32], obs_l2: &[i64], obs_rgroup: &[u32],
    sigma_values: &[f64], cov: ResidualCov<'_>, mult: Option<&[Vec<f64>]>,
    sink: &mut impl FnMut(usize, usize, usize, usize, f64),
) -> bool {
    let correlations = cov.pairs;
    let n = ipreds.len();
    // Value loadings gate the emptiness skip exactly as `compute_dr_df_matrices`
    // (an observation with no sigma loadings contributes nothing); slope
    // loadings carry the math — plus, for a `power(...)` slot (#1182), the
    // loading's own curvature `c''`, which an affine loading never has.
    let (vload, sload, scaled) =
        value_slope_loadings(error_spec, ipreds, obs_cmts, sigma_values, mult);
    let floored = floored_rows(error_spec, ipreds, obs_cmts, sigma_values, correlations, mult);

    let pairs = match_partners(
        &vload,
        obs_times,
        obs_raw_times,
        occasions,
        obs_l2,
        sigma_values,
        correlations,
    );
    for m in 0..n {
        // A guarded diagonal is locally constant in `f`, so its curvature is 0 too.
        if vload[m].is_empty() || floored[m] {
            continue;
        }
        // Diagonal curvature ∂²R_mm/∂f_m².
        sink(m, m, m, m, diag_self_second_deriv(&scaled[m], sigma_values, correlations));
    }
    // Curvature loadings `c''`: zero for an affine loading, live for a `power(...)`
    // slot (#1182) and `LogCombined`'s `exp(−f)` slot (#2729).
    let cload: Vec<Vec<(usize, f64)>> =
        scaled.iter().map(|row| row.iter().map(|l| (l.idx, l.c2)).collect()).collect();
    // For each matched pair, `R_jk = cross(c_j, c_k)` is bilinear in the two rows'
    // loadings: the mixed partial `∂²R_jk/∂f_j∂f_k = cross(c_j', c_k')`, and — where a
    // loading is not affine — the own-row curvatures `∂²R_jk/∂f_j² = cross(c_j'', c_k)`
    // and `∂²R_jk/∂f_k² = cross(c_j, c_k'')`.
    for &(j, k, _) in &pairs {
        let cross = |a: &[(usize, f64)], b: &[(usize, f64)]| {
            cross_observation_covariance(a, b, sigma_values, correlations, |c| correlations[c].rho)
        };
        let d = cross(&sload[j], &sload[k]);
        if d != 0.0 {
            sink(j, k, j, k, d);
            sink(k, j, j, k, d);
        }
        let djj = cross(&cload[j], &vload[k]);
        if djj != 0.0 {
            sink(j, j, j, k, djj);
        }
        let dkk = cross(&vload[j], &cload[k]);
        if dkk != 0.0 {
            sink(k, k, j, k, dkk);
        }
    }
    // A `correlation` line (#1081): `∂²R_jk/∂f_j∂f_k = C_jk · Σ c_j' c_k' σ²`, and the
    // own-row curvature `∂²R_jk/∂f_j² = C_jk · Σ c_j'' c_k σ²` of a non-affine loading.
    if let Some(serial) = cov.serial {
        match serial_pairs(serial, obs_rgroup, obs_times, obs_raw_times, n) {
            Some(spairs) => {
                for (j, k, c) in spairs {
                    let d = c * same_slot_covariance(&sload[j], &sload[k], sigma_values);
                    sink(j, k, j, k, d);
                    sink(k, j, j, k, d);
                    let djj = c * same_slot_covariance(&cload[j], &vload[k], sigma_values);
                    sink(j, j, j, k, djj);
                    let dkk = c * same_slot_covariance(&cload[k], &vload[j], sigma_values);
                    sink(k, k, j, k, dkk);
                }
            }
            None => return false,
        }
    }
    true
}

/// `∂²R_mm/∂f_m²`: the second `f`-derivative of the diagonal residual variance.
/// `∂²V_mm/∂f² = Σ_s 2 (c_s'² + c_s c_s'') σ_s² + Σ_corr 2 ρ σ_i σ_j (c_i'' c_j
/// + 2 c_i' c_j' + c_i c_j'')`, the companion of [`diag_self_deriv`]. With the
/// affine loadings (`c'' = 0`) this is the slope-only
/// `Σ 2 c'² σ² + Σ 4 ρ σ σ c_i' c_j'`; a `power(...)` slot (#1182) adds the
/// curvature terms. The loadings carry the same slot presence as the value
/// loadings (additive slots appear with slope and curvature 0), so iterating
/// them is sufficient.
fn diag_self_second_deriv(
    loads: &[ScaledLoading], sigma_values: &[f64], correlations: &[ResidualCorrelation],
) -> f64 {
    let at = |slot: usize| -> Option<&ScaledLoading> { loads.iter().find(|l| l.idx == slot) };
    let sig = |idx: usize| -> f64 { sigma_values.get(idx).copied().unwrap_or(0.0) };
    let mut d = 0.0;
    for l in loads {
        let sg = sig(l.idx);
        d += 2.0 * (l.c1 * l.c1 + l.c * l.c2) * sg * sg;
    }
    for corr in correlations {
        let (Some(li), Some(lj)) = (at(corr.sigma_i), at(corr.sigma_j)) else {
            continue;
        };
        let ss = sig(corr.sigma_i) * sig(corr.sigma_j);
        d += 4.0 * corr.rho * ss * li.c1 * lj.c1;
        if li.c2 != 0.0 || lj.c2 != 0.0 {
            d += 2.0 * corr.rho * ss * (li.c2 * lj.c + li.c * lj.c2);
        }
    }
    d
}

/// Individual weighted residual: IWRES_j = (y_j - f_j) / sqrt(V_j)
pub fn iwres(obs: f64, ipred: f64, error_model: ErrorModel, sigma_values: &[f64]) -> f64 {
    let v = residual_variance(error_model, ipred, sigma_values);
    (obs - ipred) / v.sqrt()
}

/// Compute IWRES for all observations, dispatching the error model per
/// observation by compartment (`obs_cmts` parallel to `observations`/`ipreds`).
pub fn compute_iwres(
    observations: &[f64], ipreds: &[f64], obs_cmts: &[usize], error_spec: &ErrorSpec,
    sigma_values: &[f64],
) -> Vec<f64> {
    observations
        .iter()
        .zip(ipreds.iter())
        .zip(obs_cmts.iter())
        .map(|((&y, &f), &cmt)| {
            let v = error_spec.variance_at(cmt, f, sigma_values);
            (y - f) / v.sqrt()
        })
        .collect()
}

/// Compute IWRES using residual variances that include fixed `block_sigma`
/// correlations. With no correlations and no custom magnitude this is exactly
/// [`compute_iwres`].
///
/// `ruv_mult` is the per-observation custom-magnitude multiplier matrix (#484)
/// from [`crate::types::CompiledModel::ruv_obs_mult`]; `None` reproduces the
/// legacy unscaled IWRES. When present, each observation's residual variance is
/// scaled by its multiplier row so the sdtab IWRES matches the magnitude-aware
/// OFV variance (otherwise late/covariate-varying rows are systematically
/// mis-scaled).
pub fn compute_iwres_with_correlations(
    observations: &[f64], ipreds: &[f64], obs_cmts: &[usize], error_spec: &ErrorSpec,
    sigma_values: &[f64], correlations: &[ResidualCorrelation], ruv_mult: Option<&[Vec<f64>]>,
) -> Vec<f64> {
    if let Some(mult) = ruv_mult {
        // variance_at_scaled handles empty `correlations` (no cross terms) and a
        // short/empty multiplier row (slots default to 1.0), so this one path
        // covers correlated and uncorrelated custom-magnitude models alike.
        return observations
            .iter()
            .zip(ipreds.iter())
            .zip(obs_cmts.iter())
            .enumerate()
            .map(|(j, ((&y, &f), &cmt))| {
                let m = mult.get(j).map(|v| v.as_slice()).unwrap_or(&[]);
                let v = error_spec.variance_at_scaled(cmt, f, sigma_values, correlations, m);
                (y - f) / v.sqrt()
            })
            .collect();
    }
    if correlations.is_empty() {
        return compute_iwres(observations, ipreds, obs_cmts, error_spec, sigma_values);
    }
    observations
        .iter()
        .zip(ipreds.iter())
        .zip(obs_cmts.iter())
        .map(|((&y, &f), &cmt)| {
            let v = error_spec.variance_at_with_correlations(cmt, f, sigma_values, correlations);
            (y - f) / v.sqrt()
        })
        .collect()
}

/// Compute pooled lag-1 autocorrelation diagnostics on IWRES across subjects.
///
/// Each subject's IWRES is one series (this entry has no `Population` to group by;
/// the fit's own statistic splits each subject at its residual blocks and at
/// occasions that do not run in time, #2798 / #2829). Subjects with fewer than 2 finite IWRES values are skipped.
/// Returns `(lag1_r, durbin_watson)`, the Durbin–Watson statistic pair-normalised:
/// `Σ (eₜ − eₜ₋₁)² / Σ (eₜ² + eₜ₋₁²)/2` over the same lag pairs, so independent
/// residuals give 2 whatever the series lengths.
/// Returns `(f64::NAN, f64::NAN)` when no subject has enough observations.
pub fn iwres_autocorrelation(subjects: &[SubjectResult]) -> (f64, f64) {
    residual_autocorrelation(subjects.iter().map(|s| s.iwres.as_slice()))
}

/// Whether `subject`'s occasions **run in time** (#2829): each label is one contiguous run of
/// observation rows, and every label change has a strictly later `obs_times` than the row
/// before it. True for a subject with no occasions or one.
///
/// This tells sequential occasions (the visits of one subject) from parallel ones (the arms of
/// one study, a nested model's level cells), which restart the clock; no source flag can (a
/// single `level X by COL in ID` is written into `iov_column`, so arms and visits reach the
/// fit the same way).
///
/// - **Strict** at the boundary: two arms that both start at `t = 0`, one of them a single
///   baseline row, are parallel.
/// - The **internal** clock, `obs_times`, not `obs_raw_times`: an `EVID = 4` crossover keeps
///   running across the reset.
/// - A derived `iov_occasion` rule always passes (its labels count the edges before each time).
pub fn occasions_run_in_time(subject: &crate::types::Subject) -> bool {
    labels_run_in_time(&subject.occasions, &subject.obs_times)
}

/// Whether `subject`'s **residual blocks** run in time (#2858): the rule of
/// [`occasions_run_in_time`] on `obs_rgroup`, the blocks of a `correlation … by`
/// line. Block 0, the rows in no block, is a label like any other. True for a
/// subject with no blocks or one.
///
/// A line `by` a column whose groups follow one another in time (`by OCC` over
/// visits) leaves the rows of two consecutive blocks independent, and a pair that
/// joins one block's last row to the next block's first is then a real lag pair of
/// the decorrelated residuals. Blocks that restart the clock (`by ARM`) are parallel
/// and stay apart.
pub fn residual_blocks_run_in_time(subject: &crate::types::Subject) -> bool {
    labels_run_in_time(&subject.obs_rgroup, &subject.obs_times)
}

/// The one rule behind [`occasions_run_in_time`] and
/// [`residual_blocks_run_in_time`]: every label of `labels` (one per observation
/// row) is one contiguous run, and each change of label is at a strictly later
/// `obs_times`.
fn labels_run_in_time(labels: &[u32], obs_times: &[f64]) -> bool {
    let mut closed: Vec<u32> = Vec::new();
    for j in 1..labels.len() {
        if labels[j] == labels[j - 1] {
            continue;
        }
        closed.push(labels[j - 1]);
        let later = match (obs_times.get(j), obs_times.get(j - 1)) {
            (Some(t), Some(prev)) => t > prev,
            _ => false,
        };
        if !later || closed.contains(&labels[j]) {
            return false;
        }
    }
    true
}

/// The series the fit's Durbin–Watson statistic pairs within (#2798): `values` (one per
/// observation row of `subject`) split into the rows sharing the key
/// `(occasions[j], obs_rgroup[j])`. Each part is read only when it does **not** run in time:
/// the occasions ([`occasions_run_in_time`], #2829) and the residual blocks
/// ([`residual_blocks_run_in_time`], #2858) are tested apart, by the same rule. Rows are
/// grouped **by key**, not by contiguous run, in row order; groups come out in order of first
/// appearance.
///
/// The key is what the fit grouped by: the occasions are the prepared population's (an
/// `iov_column`, a derived `iov_occasion` rule, or a nested model's level cells,
/// `assign_level_cells`), the residual blocks a `correlation … by` line's
/// (`assign_residual_groups`). Occasions in time are one residual series: a pair joining one
/// visit's last row to the next visit's first is a real lag pair (with one observation per
/// occasion the only kind; split there, a sparse TDM fit had no statistic). Parallel occasions
/// restart the clock, so the same pair would join one arm's last visit to another arm's first.
///
/// Whitened residuals split the same way: the Cholesky factor of a block-diagonal (up to
/// permutation) `R` has no fill between blocks, and under the model the whitened rows of two
/// blocks are independent, so a pair across blocks in time asks the statistic's own question
/// (dependence the line does not explain). Split there, a line `by` the visits hid the
/// cross-visit pairs and, with one row per block, gave `NaN` (#2858).
pub fn split_by_residual_group(values: &[f64], subject: &crate::types::Subject) -> Vec<Vec<f64>> {
    // A subject's vector is either empty (the key part is absent: every row `None`)
    // or one entry per row, so `get` alone reads both cases.
    let part = |v: &[u32], j: usize| v.get(j).copied();
    let occasions: &[u32] = if occasions_run_in_time(subject) { &[] } else { &subject.occasions };
    let blocks: &[u32] =
        if residual_blocks_run_in_time(subject) { &[] } else { &subject.obs_rgroup };
    let mut keys: Vec<(Option<u32>, Option<u32>)> = Vec::new();
    let mut groups: Vec<Vec<f64>> = Vec::new();
    for (j, &e) in values.iter().enumerate() {
        let key = (part(occasions, j), part(blocks, j));
        match keys.iter().position(|k| *k == key) {
            Some(g) => groups[g].push(e),
            None => {
                keys.push(key);
                groups.push(vec![e]);
            }
        }
    }
    groups
}

/// The fit's statistic on raw IWRES (#2798): [`iwres_autocorrelation`] with each
/// subject's series split by [`split_by_residual_group`] on the **prepared**
/// `population` (the one the fit scored, whose occasions and residual blocks are
/// set), so lag pairs never join one arm's or level cell's last row to the next
/// one's first. Occasions that run in time stay one series (#2829).
pub fn grouped_iwres_autocorrelation(
    population: &crate::types::Population, subjects: &[SubjectResult],
) -> (f64, f64) {
    debug_assert_eq!(population.subjects.len(), subjects.len());
    let series: Vec<Vec<f64>> = population
        .subjects
        .iter()
        .zip(subjects)
        .flat_map(|(subject, res)| split_by_residual_group(&res.iwres, subject))
        .collect();
    residual_autocorrelation(series.iter().map(Vec::as_slice))
}

/// [`iwres_autocorrelation`] under a `correlation … by COL` line (#1081): the same pooled
/// statistics on each subject's IWRES **whitened by the residual covariance the model
/// fitted**, `w = L⁻¹ D · iwres` with `R = L Lᵀ` the subject's `R` at the individual
/// predictions and `D = diag(√R_jj)` (so `D · iwres = y − f`).
///
/// With `iiv_on_ruv` this `R` is the η = 0 one and `D · iwres` is `(y − f)/s` (IWRES already
/// divides by `s = exp(η̂_ruv)`); the same `w`, since the subject's `R` is `s²·R₀` (#2656).
///
/// Under the model `w` is independent standard normal, so the statistic asks what it asks
/// of an independent-residual model: is there dependence the model does *not* explain? On
/// raw IWRES it would report the correlation the line models (Durbin–Watson 0.99 on the
/// naproxen `cs` fit). A subject whose `R` does not factor contributes nothing, as one with
/// < 2 finite IWRES does.
///
/// Split like the raw series ([`split_by_residual_group`], #2798): pairs stay within one
/// residual block when the blocks are parallel (#2858), and within one occasion when the
/// occasions are (#2829).
pub fn whitened_residual_autocorrelation(
    model: &crate::types::CompiledModel, population: &crate::types::Population,
    params: &crate::types::ModelParameters, subjects: &[SubjectResult],
) -> (f64, f64) {
    let series: Vec<Vec<f64>> = population
        .subjects
        .iter()
        .zip(subjects)
        .flat_map(|(subject, res)| {
            whitened_rows(model, subject, params, res)
                .map(|w| split_by_residual_group(&w, subject))
                .unwrap_or_default()
        })
        .collect();
    residual_autocorrelation(series.iter().map(Vec::as_slice))
}

/// One subject's residuals decorrelated by its fitted `R`: `w = L⁻¹ D · iwres`
/// (see [`whitened_residual_autocorrelation`]). `None` when the subject has a
/// non-finite IWRES, its rows do not line up, or its `R` does not factor.
fn whitened_rows(
    model: &crate::types::CompiledModel, subject: &crate::types::Subject,
    params: &crate::types::ModelParameters, res: &SubjectResult,
) -> Option<Vec<f64>> {
    let n = res.iwres.len();
    if n != subject.observations.len() || res.iwres.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let err_keys = model.error_spec.obs_keys(subject);
    let mult = model.ruv_obs_mult(subject, &params.theta);
    let r = r_matrix_maybe_scaled(
        &model.error_spec,
        &res.ipred,
        err_keys.as_ref(),
        subject,
        &params.sigma.values,
        model.residual_cov_at(params),
        mult.as_deref(),
    );
    let chol = r.clone().cholesky()?;
    let e = nalgebra::DVector::from_iterator(n, (0..n).map(|j| res.iwres[j] * r[(j, j)].sqrt()));
    chol.l().solve_lower_triangular(&e).map(|w| w.as_slice().to_vec())
}

/// The Durbin–Watson statistic over the lag pairs that **join two residual blocks** (#2858),
/// with their count: in every subject whose blocks run in time
/// ([`residual_blocks_run_in_time`]), the consecutive rows `(j − 1, j)` of the decorrelated
/// series whose blocks differ. `(0, NaN)` when there is none.
///
/// These are the pairs a `correlation … by` line over groups in time leaves independent. The
/// pooled statistic averages them with the pairs inside a block, which the line models
/// (measured on `tests/data/dw_sequential_algebraic/rich.csv` under `ar1(RHO) by OCC`: 1.36
/// across blocks, 2.11 inside, 1.94 pooled with three rows per visit). Pair-normalised like
/// the pooled one, so independent rows give 2. A pair that also crosses a parallel occasion is
/// left out, as in the pooled statistic.
pub fn whitened_cross_block_dw(
    model: &crate::types::CompiledModel, population: &crate::types::Population,
    params: &crate::types::ModelParameters, subjects: &[SubjectResult],
) -> (usize, f64) {
    let (mut pairs, mut num, mut den) = (0usize, 0.0_f64, 0.0_f64);
    for (subject, res) in population.subjects.iter().zip(subjects) {
        if !residual_blocks_run_in_time(subject) {
            continue;
        }
        let Some(w) = whitened_rows(model, subject, params, res) else {
            continue;
        };
        let occasions_joined = occasions_run_in_time(subject);
        let label = |v: &[u32], j: usize| v.get(j).copied();
        for j in 1..w.len() {
            let blocks = &subject.obs_rgroup;
            let occ = &subject.occasions;
            if label(blocks, j) == label(blocks, j - 1)
                || (!occasions_joined && label(occ, j) != label(occ, j - 1))
            {
                continue;
            }
            pairs += 1;
            num += (w[j] - w[j - 1]).powi(2);
            den += (w[j] * w[j] + w[j - 1] * w[j - 1]) / 2.0;
        }
    }
    (pairs, if pairs == 0 { f64::NAN } else { num / den })
}

/// Pooled lag-1 Pearson correlation and Durbin–Watson statistic of residual series
/// (shared by [`iwres_autocorrelation`], [`grouped_iwres_autocorrelation`] and
/// [`whitened_residual_autocorrelation`]). Both are taken over the same lag pairs:
/// consecutive finite values of one series (a non-finite value is dropped and its
/// neighbours become a pair).
///
/// The Durbin–Watson denominator is **pair-normalised** (#2798),
/// `Σ_pairs (eₜ² + eₜ₋₁²)/2`, not the classic `Σ eₜ²` over every row. Under the
/// classic form `E[DW] ≈ 2·pairs/rows` for independent residuals — 1.70 on the
/// naproxen MBMA's layout, so a correct model warned 12% of the time, and splitting
/// each subject into shorter series would pull it lower still. Pair-normalised,
/// independent residuals give 2 whatever the series lengths.
fn residual_autocorrelation<'a>(series: impl Iterator<Item = &'a [f64]>) -> (f64, f64) {
    // Accumulators for Durbin-Watson: Σ(eₜ - eₜ₋₁)², Σ(eₜ² + eₜ₋₁²)/2
    let mut dw_num = 0.0_f64;
    let mut dw_den = 0.0_f64;

    // Accumulators for pooled lag-1 Pearson r
    let mut sum_xy = 0.0_f64; // Σ e[t] * e[t+1]
    let mut sum_x = 0.0_f64; // Σ e[t]
    let mut sum_y = 0.0_f64; // Σ e[t+1]
    let mut sum_x2 = 0.0_f64; // Σ e[t]²
    let mut sum_y2 = 0.0_f64; // Σ e[t+1]²
    let mut n_pairs: usize = 0;

    for residuals in series {
        let valid: Vec<f64> = residuals.iter().copied().filter(|v| v.is_finite()).collect();
        if valid.len() < 2 {
            continue;
        }
        for w in valid.windows(2) {
            let x = w[0];
            let y = w[1];
            // DW accumulation
            let diff = y - x;
            dw_num += diff * diff;
            dw_den += 0.5 * (x * x + y * y);
            // Lag-1 Pearson accumulation
            sum_x += x;
            sum_y += y;
            sum_x2 += x * x;
            sum_y2 += y * y;
            sum_xy += x * y;
            n_pairs += 1;
        }
    }

    if n_pairs == 0 {
        return (f64::NAN, f64::NAN);
    }

    let n = n_pairs as f64;
    let lag1_r = {
        let num = n * sum_xy - sum_x * sum_y;
        let den = ((n * sum_x2 - sum_x * sum_x) * (n * sum_y2 - sum_y * sum_y)).sqrt();
        if den == 0.0 {
            0.0
        } else {
            num / den
        }
    };

    let dw = if dw_den == 0.0 { f64::NAN } else { dw_num / dw_den };

    (lag1_r, dw)
}

#[cfg(test)]
#[path = "residual_error_serial_tests.rs"]
mod serial_tests;

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::types::{EndpointError, GradientMethod};
    use approx::assert_relative_eq;
    use std::collections::HashMap;

    /// A row's variance looked up once per endpoint is the general functions', bit for bit, on rows
    /// that alternate between endpoints, at the floor, and left to them where it must be.
    /// Mutation: the first row's endpoint kept for all.
    #[test]
    fn a_rows_variance_is_the_general_functions() {
        let ep =
            |error_model, idx: &[usize]| EndpointError { error_model, sigma_idx: idx.to_vec() };
        let two = ErrorSpec::PerCmt(std::collections::HashMap::from([
            (1, ep(ErrorModel::Combined, &[2, 0])),
            (2, ep(ErrorModel::Proportional, &[1])),
            (3, ep(ErrorModel::Additive, &[3])),
            (4, ep(ErrorModel::LogCombined, &[1, 0])),
        ]));
        let sigma = [0.7, 0.13, 0.21, 1.9];
        let single = [
            ErrorModel::Additive,
            ErrorModel::Proportional,
            ErrorModel::Combined,
            ErrorModel::LogCombined,
        ]
        .map(ErrorSpec::Single);
        for spec in single.iter().chain([&two]) {
            let mut rows = RowVariances::new(spec, &sigma, true);
            for (i, f) in [3.7, 0.0, -2.5, 1e-9, 41.0, 1e6, 0.3, 2.0].into_iter().enumerate() {
                for cmt in [1 + i % 4, 1 + i % 4, 1 + (i + 1) % 4, 9] {
                    let Some(r) = rows.at(cmt) else {
                        let left = matches!(spec, ErrorSpec::Single(ErrorModel::LogCombined))
                            || matches!(spec, ErrorSpec::PerCmt(_)) && matches!(cmt, 4 | 9);
                        assert!(left, "{spec:?} {cmt}");
                        continue;
                    };
                    let (a, b) = (r.rd2(f), residual_rd2(spec, cmt, f, &sigma, None));
                    let bits = |x: (f64, f64, f64)| [x.0, x.1, x.2].map(f64::to_bits);
                    assert_eq!(bits(a), bits(b), "{spec:?} {cmt} {f}: {a:?} {b:?}");
                }
            }
        }
        assert!(RowVariances::new(&two, &sigma, false).at(1).is_none());
    }

    /// One logarithm for all rows is the sum of theirs, past the range of a product too, and a
    /// variance no row can have shows as it did.
    /// Mutation: the product dropped where it leaves the range.
    #[test]
    fn gaussian_rows_are_the_sum_of_their_terms() {
        let sum = |rows: &[(f64, f64)]| {
            let mut all = GaussianRows::default();
            rows.iter().for_each(|&(e, v)| all.add(e, v));
            (all.total(), rows.iter().map(|&(e, v)| e * e / v + v.ln()).sum::<f64>())
        };
        for (scale, n) in [(0.3, 1), (0.3, 40), (1e-9, 90), (1e12, 70), (1e-307, 5), (1e307, 5)] {
            let rows: Vec<(f64, f64)> = (1..=n)
                .map(|i| (f64::sqrt(scale) * (0.7 * i as f64).sin(), scale * i as f64 / n as f64))
                .collect();
            let (got, want) = sum(&rows);
            assert!(
                (got - want).abs() < 1e-14 * want.abs().max(n as f64),
                "{scale}: {got}, {want}"
            );
        }
        assert!(sum(&[(1.0, 0.5), (1.0, f64::NAN)]).0.is_nan());
        assert!(sum(&[(1.0, 0.5), (1.0, -0.2)]).0.is_nan());
        assert_eq!(sum(&[(1.0, 0.5), (1.0, f64::INFINITY)]).0, f64::INFINITY);
    }

    /// `∂R/∂f_m` from `compute_dr_df_matrices` against a central difference (`h = 1e-4`) of
    /// `compute_r_matrix_with_correlations`, for every observation `m` and entry of `R`.
    #[allow(clippy::too_many_arguments)]
    fn assert_dr_df_matches_fd(
        spec: &ErrorSpec, ipreds: &[f64], cmts: &[usize], times: &[f64], raw_times: &[f64],
        occasions: &[u32], obs_l2: &[i64], sigma: &[f64],
        corrs: &[crate::types::ResidualCorrelation],
    ) {
        let dr = compute_dr_df_matrices(
            spec, ipreds, cmts, times, raw_times, occasions, obs_l2, sigma, corrs, None,
        );
        let n = ipreds.len();
        let r_at = |f: &[f64]| {
            compute_r_matrix_with_correlations(
                spec, f, cmts, times, raw_times, occasions, obs_l2, sigma, corrs,
            )
        };
        let h = 1e-4;
        for m in 0..n {
            let mut fp = ipreds.to_vec();
            let mut fm = ipreds.to_vec();
            fp[m] += h;
            fm[m] -= h;
            let fd = (r_at(&fp) - r_at(&fm)) / (2.0 * h);
            for p in 0..n {
                for q in 0..n {
                    assert_relative_eq!(
                        dr[m][(p, q)],
                        fd[(p, q)],
                        epsilon = 1e-5,
                        max_relative = 1e-4
                    );
                }
            }
        }
    }

    /// `loading_shape` evaluated at `f` is exactly `sigma_loadings` and `sigma_loading_slopes`
    /// at `f` together — the two lists the likelihood kernel used to allocate per row — on
    /// every error form, every σ count a `Single` model can be declared with, every
    /// per-endpoint model (with a combined endpoint missing its second σ), and an unmapped
    /// key. (`Selected` shares the `PerCmt` arm.) Mutations, run: swapping the additive and
    /// proportional slopes, or dropping the combined model's second slot, reddens it.
    #[test]
    fn the_loading_shape_is_the_loadings_and_their_slopes() {
        const F: f64 = 0.7;
        let shape_of = |spec: &ErrorSpec, k: usize, n: usize| {
            spec.loading_shape(k, n)
                .iter()
                .map(|&(i, form)| {
                    let (c, c1, _) = form.eval(F);
                    (i, c, c1)
                })
                .collect::<Vec<_>>()
        };
        let lists_of = |spec: &ErrorSpec, k: usize, n: usize| {
            let at0 = spec.sigma_loadings(k, F, n);
            let slopes = spec.sigma_loading_slopes_at(k, F, n);
            assert_eq!(at0.len(), slopes.len(), "slot presence is shared");
            at0.iter()
                .zip(&slopes)
                .map(|(&(i, c0), &(j, sl))| {
                    assert_eq!(i, j, "the same slots in the same order");
                    (i, c0, sl)
                })
                .collect::<Vec<_>>()
        };
        for em in [
            ErrorModel::Additive,
            ErrorModel::Proportional,
            ErrorModel::Combined,
            ErrorModel::LogCombined,
        ] {
            let spec = ErrorSpec::Single(em);
            for n in 0..=3 {
                assert_eq!(shape_of(&spec, 1, n), lists_of(&spec, 1, n), "{em:?}, {n} σ");
            }
        }
        let mut map = HashMap::new();
        map.insert(1, EndpointError { error_model: ErrorModel::Additive, sigma_idx: vec![3] });
        map.insert(2, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![0] });
        map.insert(3, EndpointError { error_model: ErrorModel::Combined, sigma_idx: vec![1, 2] });
        map.insert(4, EndpointError { error_model: ErrorModel::Combined, sigma_idx: vec![5] });
        let spec = ErrorSpec::PerCmt(map);
        for k in [1, 2, 3, 4, 9] {
            assert_eq!(shape_of(&spec, k, 6), lists_of(&spec, k, 6), "endpoint key {k}");
        }
        assert!(shape_of(&spec, 9, 6).is_empty(), "an unmapped key loads nothing");
        assert_eq!(shape_of(&spec, 3, 6).len(), 2, "combined: two slots");
    }

    // ── #2729: combined error under log-transform-both-sides ─────────────

    /// `LogCombined` at the log prediction `g = log F` is NONMEM's
    /// `W² = PROP² + ADD²/IPR²`, on every value path: the bare variance, the scaled
    /// one with an all-ones row, the correlated one with no pairs, and the loadings sum.
    #[test]
    fn log_combined_variance_is_prop_squared_plus_add_over_f_squared() {
        let spec = ErrorSpec::Single(ErrorModel::LogCombined);
        let sigma = [0.15, 0.4];
        for big_f in [0.05, 0.4, 1.0, 3.0, 80.0] {
            let g = f64::ln(big_f);
            let want = 0.15 * 0.15 + 0.4 * 0.4 / (big_f * big_f);
            let v = spec.variance_at(0, g, &sigma);
            assert_relative_eq!(v, want, max_relative = 1e-14);
            assert_eq!(spec.variance_at_scaled(0, g, &sigma, &[], &[1.0, 1.0]), v);
            assert_eq!(spec.variance_at_with_correlations(0, g, &sigma, &[]), v);
            assert_eq!(
                residual_variance(ErrorModel::LogCombined, g, &sigma),
                v,
                "value and loadings paths associate identically"
            );
        }
        // The LTBS floor is the variance floor: a prediction at `LTBS_FLOOR` scores
        // `ADD/LTBS_FLOOR`, finite, and is not guarded.
        let g = crate::pk::ltbs_log_g(0.0);
        let v = spec.variance_at(0, g, &sigma);
        assert!(v.is_finite() && v > 1e20, "floored variance {v:e}");
        assert_relative_eq!(
            v,
            0.15 * 0.15 + (0.4 / crate::pk::LTBS_FLOOR).powi(2),
            max_relative = 1e-12
        );
    }

    /// `ADD → 0` is LTBS additive error at `PROP`, on the value and on every
    /// derivative the likelihood reads (the issue's degenerate check).
    #[test]
    fn log_combined_with_zero_add_is_log_additive() {
        let lc = ErrorSpec::Single(ErrorModel::LogCombined);
        let add = ErrorSpec::Single(ErrorModel::Additive);
        for g in [-2.0, 0.3, 4.0] {
            assert_eq!(lc.variance_at(0, g, &[0.2, 0.0]), add.variance_at(0, g, &[0.2]));
            assert_eq!(lc.dvar_df(0, g, &[0.2, 0.0]), 0.0);
            assert_eq!(lc.d2var_df2(0, g, &[0.2, 0.0]), 0.0);
            assert_eq!(
                lc.dvar_dlogsigma(0, 0, g, &[0.2, 0.0]),
                add.dvar_dlogsigma(0, 0, g, &[0.2])
            );
        }
    }

    /// The `f`-derivatives of `LogCombined` are those of its value function — central FD
    /// in the log prediction, bare and under a magnitude row on *each* slot. The rows put
    /// a different multiplier on each slot, so scaling `∂V/∂f` by the proportional slot's
    /// `m²` (the closed form every other model takes) reddens the scaled cases; and
    /// `dvar_df`'s non-zero value pins that the additive slot is the live one.
    #[test]
    fn log_combined_f_derivatives_match_fd() {
        let spec = ErrorSpec::Single(ErrorModel::LogCombined);
        let sigma = [0.15, 0.4];
        for row in [vec![], vec![1.0, 1.0], vec![2.0, 1.0], vec![1.0, 0.5], vec![1.7, 2.5]] {
            for g in [-1.5, 0.0, 1.2, 4.0] {
                let h = 1e-5;
                let v = |x: f64| spec.variance_at_scaled(0, x, &sigma, &[], &row);
                let fd1 = (v(g + h) - v(g - h)) / (2.0 * h);
                // A wider step for the second difference: at g = 4 the `f`-dependent
                // part is 1% of V, and `1e-5` loses it to cancellation.
                let h2 = 1e-3;
                let fd2 = (v(g + h2) - 2.0 * v(g) + v(g - h2)) / (h2 * h2);
                assert!(fd1.is_finite() && fd2.is_finite());
                let m_add = row.get(1).copied().unwrap_or(1.0);
                // Closed form: ∂V/∂g = −2·(m·ADD)²·e^{−2g}, ∂²V/∂g² = 4·(m·ADD)²·e^{−2g}.
                let e2 = (-2.0 * g).exp() * (m_add * 0.4) * (m_add * 0.4);
                let d1 = spec.dvar_df_scaled(0, g, &sigma, &row);
                let d2 = spec.d2var_df2_scaled(0, g, &sigma, &row);
                assert_relative_eq!(d1, -2.0 * e2, max_relative = 1e-12);
                assert_relative_eq!(d2, 4.0 * e2, max_relative = 1e-12);
                assert_relative_eq!(d1, fd1, max_relative = 1e-7);
                assert_relative_eq!(d2, fd2, max_relative = 1e-4);
                if row.is_empty() {
                    assert_eq!(spec.dvar_df(0, g, &sigma), d1);
                    assert_eq!(spec.d2var_df2(0, g, &sigma), d2);
                }
            }
        }
    }

    /// `∂V/∂log σ_k` of `LogCombined` against FD in `log σ_k`: the proportional slot is
    /// `2·PROP²` (constant on the log scale, not the `2·PROP²·f²` its `SigmaType`
    /// would give), the additive one `2·ADD²·e^{−2g}`.
    #[test]
    fn log_combined_dvar_dlogsigma_matches_fd() {
        let spec = ErrorSpec::Single(ErrorModel::LogCombined);
        let sigma = [0.15, 0.4];
        for row in [vec![], vec![1.6, 0.7]] {
            for g in [-1.0, 0.5, 3.0] {
                for k in 0..2 {
                    let h = 1e-6;
                    let at = |d: f64| {
                        let mut s = sigma;
                        s[k] *= d.exp();
                        spec.variance_at_scaled(0, g, &s, &[], &row)
                    };
                    let fd = (at(h) - at(-h)) / (2.0 * h);
                    let got = if row.is_empty() {
                        spec.dvar_dlogsigma(0, k, g, &sigma)
                    } else {
                        spec.dvar_dlogsigma_scaled(0, k, g, &sigma, &row)
                    };
                    assert!(fd.is_finite());
                    assert_relative_eq!(got, fd, max_relative = 1e-7);
                }
            }
        }
    }

    /// #3236: which σ is an SD on the log scale. Under LTBS an additive σ and a
    /// `log_combined` PROP are; a `log_combined` ADD (natural `DV` units), a
    /// trailing σ no endpoint owns, and every σ without LTBS are not. Per endpoint
    /// the endpoint's own slots, in its order. Mutations: `vec![true, false]` →
    /// `[true, true]` for `LogCombined` (the ADD row); ignore `log_transform` (the
    /// natural rows); default `true` (the trailing slot).
    #[test]
    fn sigma_log_scale_input_space() {
        use ErrorModel::*;
        let single = |em, n, ltbs| ErrorSpec::Single(em).sigma_log_scale(n, ltbs);
        assert_eq!(single(Additive, 1, true), vec![true]);
        assert_eq!(single(Additive, 1, false), vec![false]);
        assert_eq!(single(LogCombined, 2, true), vec![true, false]);
        assert_eq!(single(Additive, 3, true), vec![true, false, false]);
        for em in [Proportional, Combined] {
            assert_eq!(single(em, 2, false), vec![false, false], "{em:?}");
        }
        let mut map = HashMap::new();
        map.insert(1, EndpointError { error_model: Additive, sigma_idx: vec![2] });
        map.insert(2, EndpointError { error_model: LogCombined, sigma_idx: vec![3, 0] });
        let spec = ErrorSpec::PerCmt(map);
        assert_eq!(spec.sigma_log_scale(5, true), vec![false, false, true, true, false]);
        assert_eq!(spec.sigma_log_scale(5, false), vec![false; 5]);
    }

    /// Per-endpoint dispatch of the `LogCombined` loadings (the parser refuses LTBS per
    /// CMT today, but the residual-error owner must not depend on that): the endpoint's
    /// own σ slots, in order, the second one the `exp(−f)` slot; `slot_reads_f` names it.
    #[test]
    fn log_combined_endpoint_loads_its_own_slots() {
        let mut map = HashMap::new();
        map.insert(
            2,
            EndpointError { error_model: ErrorModel::LogCombined, sigma_idx: vec![3, 1] },
        );
        let spec = ErrorSpec::PerCmt(map);
        let g = 0.8;
        let l = spec.sigma_loadings(2, g, 4);
        assert_eq!(l.len(), 2);
        assert_eq!(l[0], (3, 1.0));
        assert_eq!(l[1].0, 1);
        assert_relative_eq!(l[1].1, (-g).exp(), max_relative = 1e-15);
        let sigma = [9.0, 0.4, 9.0, 0.15];
        assert_relative_eq!(
            spec.variance_at(2, g, &sigma),
            0.15 * 0.15 + 0.4 * 0.4 * (-2.0 * g).exp(),
            max_relative = 1e-14
        );
        assert!(spec.slot_reads_f(2, 1, 4) && !spec.slot_reads_f(2, 3, 4));
        assert_eq!(spec.combined_additive_sigma_indices(), vec![1]);
        assert!(spec.has_f_dependent_variance());
        assert_eq!(
            spec.sigma_types(4),
            vec![
                SigmaType::Additive,
                SigmaType::Additive,
                SigmaType::Additive,
                SigmaType::Proportional
            ]
        );
    }

    /// The two-argument `sigma_loading_slopes` keeps its pre-#2729 values for every
    /// model whose slopes do not depend on `f`, and reports the `exp(−f)` slot as `NaN`
    /// rather than a slope at some arbitrary `f`; `sigma_loading_slopes_at` is exact.
    #[test]
    fn sigma_loading_slopes_compat_and_at() {
        for em in [ErrorModel::Additive, ErrorModel::Proportional, ErrorModel::Combined] {
            let spec = ErrorSpec::Single(em);
            for f in [-2.0, 0.0, 3.5] {
                assert_eq!(
                    spec.sigma_loading_slopes(0, 2),
                    spec.sigma_loading_slopes_at(0, f, 2),
                    "{em:?} at {f}"
                );
            }
        }
        let lc = ErrorSpec::Single(ErrorModel::LogCombined);
        let compat = lc.sigma_loading_slopes(0, 2);
        assert_eq!(compat[0], (0, 0.0));
        assert_eq!(compat[1].0, 1);
        assert!(compat[1].1.is_nan(), "{compat:?}");
        let g = 0.7;
        let at = lc.sigma_loading_slopes_at(0, g, 2);
        assert_eq!(at[0], (0, 0.0));
        assert_eq!(at[1].0, 1);
        assert_relative_eq!(at[1].1, -(-g).exp(), max_relative = 1e-15);
    }

    /// The dense `∂²R/∂f²` of matched `block_sigma` pairs carries each row's own
    /// curvature when a loading is not affine: with the two endpoints' `exp(−f)` slots
    /// correlated, `∂²R_jk/∂f_j² = cross(c_j'', c_k) ≠ 0`. Against central FD of the
    /// dense `R` itself (not of `∂R/∂f`, which shares the loadings under test), every
    /// entry of the tensor, plus a pin that the own-row entry is live.
    #[test]
    fn d2r_df2_includes_own_row_curvature_of_paired_log_combined_rows() {
        let spec = ErrorSpec::PerCmt(HashMap::from([
            (1, EndpointError { error_model: ErrorModel::LogCombined, sigma_idx: vec![0, 1] }),
            (2, EndpointError { error_model: ErrorModel::LogCombined, sigma_idx: vec![2, 3] }),
        ]));
        // Log-scale predictions; the ADD slots (1 and 3) are correlated across rows
        // sampled at the same time.
        let ipreds = [1.0, -0.5, 0.3, -1.2];
        let cmts = [1usize, 2, 1, 2];
        let times = [1.0, 1.0, 2.0, 2.0];
        let sigma = [0.1, 0.4, 0.2, 0.6];
        let corr = crate::types::ResidualCorrelation { sigma_i: 1, sigma_j: 3, rho: 0.5 };
        let r_at = |f: &[f64]| {
            compute_r_matrix_with_correlations(
                &spec,
                f,
                &cmts,
                &times,
                &[],
                &[],
                &[],
                &sigma,
                &[corr],
            )
        };
        let d2r = compute_d2r_df2_matrices(
            &spec,
            &ipreds,
            &cmts,
            &times,
            &[],
            &[],
            &[],
            &sigma,
            &[corr],
            None,
        );
        let n = ipreds.len();
        let h = 2e-4;
        let mut worst = 0.0f64;
        for a in 0..n {
            for b in 0..n {
                let at = |da: f64, db: f64| {
                    let mut f = ipreds.to_vec();
                    f[a] += da;
                    f[b] += db;
                    r_at(&f)
                };
                let fd = (at(h, h) - at(h, -h) - at(-h, h) + at(-h, -h)) / (4.0 * h * h);
                for p in 0..n {
                    for q in 0..n {
                        let (got, want) = (d2r[a][b][(p, q)], fd[(p, q)]);
                        assert!(got.is_finite() && want.is_finite());
                        worst = worst.max((got - want).abs() / (1.0 + want.abs()));
                    }
                }
            }
        }
        // Measured 5.0e-8 at h = 2e-4 (Linux x86_64); 5× headroom. Without the own-row
        // curvature the gap is the missing entry itself, O(0.1).
        assert!(worst < 2.5e-7, "worst relative gap {worst:.2e}");
        // Row 0 (CMT 1, t=1) pairs with row 1 (CMT 2, t=1): its own curvature is live.
        let own = d2r[0][0][(0, 1)];
        let want = 0.5 * 0.4 * 0.6 * (-ipreds[0]).exp() * (-ipreds[1]).exp();
        assert_relative_eq!(own, want, max_relative = 1e-12);
    }

    // ── #1182: the `power(...)` exponent channel ─────────────────────────

    /// `power_loading` at `p = 1` is the proportional loading exactly; at
    /// `p = 1.5` it is `sign(f)|f|^p` with the closed-form derivatives.
    #[test]
    fn power_loading_matches_the_closed_forms() {
        assert_eq!(power_loading(2.5, 1.0), (2.5, 1.0, 0.0));
        assert_eq!(power_loading(-2.5, 1.0), (-2.5, 1.0, 0.0));
        let (g, g1, g2) = power_loading(4.0, 1.5);
        assert_relative_eq!(g, 8.0, max_relative = 1e-14);
        assert_relative_eq!(g1, 1.5 * 2.0, max_relative = 1e-14);
        assert_relative_eq!(g2, 1.5 * 0.5 * 0.5, max_relative = 1e-14);
        let (g, g1, g2) = power_loading(-4.0, 1.5);
        assert_relative_eq!(g, -8.0, max_relative = 1e-14);
        assert_relative_eq!(g1, 3.0, max_relative = 1e-14);
        assert_relative_eq!(g2, -0.375, max_relative = 1e-14);
        // f = 0: the floor owns this point; no ∞ or NaN leaks.
        assert_eq!(power_loading(0.0, 0.5), (0.0, 0.0, 0.0));
        assert_eq!(power_loading(0.0, 1.0), (0.0, 1.0, 0.0));
    }

    /// The exponent is read only from a doubled row — and `1` is reported, not
    /// folded into "none", so the θ-derivative sees the exponent axis at the
    /// search's neutral start.
    #[test]
    fn slot_exponent_reads_only_a_doubled_row() {
        assert_eq!(slot_exponent(&[2.0], 1, 0), None);
        assert_eq!(slot_exponent(&[2.0, 1.0], 1, 0), Some(1.0));
        assert_eq!(slot_exponent(&[2.0, 1.3], 1, 0), Some(1.3));
        assert_eq!(slot_exponent(&[1.0, 1.0, 1.3, 1.0], 2, 0), Some(1.3));
        assert_eq!(slot_exponent(&[1.0, 1.0, 1.3, 1.0], 2, 1), Some(1.0));
        // A row of the wrong length carries no exponent half.
        assert_eq!(slot_exponent(&[1.0, 1.0, 1.3], 2, 0), None);
        assert_eq!(slot_exponent(&[1.3], 0, 0), None);
    }

    /// A row tail program ([`FOp`]): `len`, then `(code, arg)` pairs.
    fn fmag_tail(ops: &[(FOp, f64)]) -> Vec<f64> {
        std::iter::once(ops.len() as f64)
            .chain(ops.iter().flat_map(|&(o, a)| [o.code(), a]))
            .collect()
    }

    /// #3121: a `combined` row whose proportional slot carries a `power` exponent *and*
    /// `h₀ = sqrt(1 + 0.4f)`, and whose additive slot carries `h₁ = 1.3·exp(−0.4f)`. The
    /// value is the closed form, and `∂v/∂f`, `∂²v/∂f²` (the product rule in
    /// `scaled_loadings`) match central differences of the value — the slopes every
    /// production analytic path reads. Each slot's program is found past the other's.
    #[test]
    fn prediction_reading_magnitude_value_and_slopes() {
        use FOp::*;
        let spec = ErrorSpec::Single(ErrorModel::Combined);
        let sigma = [0.1, 0.05];
        let mut row = vec![1.0, 1.0, 1.3, 1.0];
        row.extend(fmag_tail(&[
            (Push, 1.0),
            (Push, 0.4),
            (F, 0.0),
            (Mul, 0.0),
            (Add, 0.0),
            (Sqrt, 0.0),
        ]));
        row.extend(fmag_tail(&[
            (Push, 1.3),
            (Push, -0.4),
            (F, 0.0),
            (Mul, 0.0),
            (Exp, 0.0),
            (Mul, 0.0),
        ]));
        assert!(row_reads_f(&row, 2) && !row_reads_f(&row[..4], 2));
        assert_eq!(slot_fmag(&row, 2, 1).map(|p| p.len()), Some(12));
        let v = |f: f64| spec.variance_at_scaled(1, f, &sigma, &[], &row);
        let dv = |f: f64| spec.dvar_df_scaled(1, f, &sigma, &row);
        for f in [0.5f64, 2.0, 7.0] {
            let (h0, h1) = ((1.0 + 0.4 * f).sqrt(), 1.3 * (-0.4 * f).exp());
            let (c0, c1) = (h0 * f.powf(1.3), h1);
            let want = (c0 * 0.1).powi(2) + (c1 * 0.05).powi(2);
            assert!((v(f) - want).abs() < 1e-15 * want, "v({f}) {} vs {want}", v(f));
            let h = 1e-5;
            let fd1 = (v(f + h) - v(f - h)) / (2.0 * h);
            let fd2 = (dv(f + h) - dv(f - h)) / (2.0 * h);
            let d2 = spec.d2var_df2_scaled(1, f, &sigma, &row);
            eprintln!(
                "f {f}: dv rel {:.1e}, d2v rel {:.1e}",
                (dv(f) - fd1) / fd1,
                (d2 - fd2) / fd2
            );
            // Measured worst 1.3e-10 (dv) and 7.7e-11 (d2v); a dropped `h'` term is O(1).
            assert!(((dv(f) - fd1) / fd1).abs() < 1e-8, "dv({f}) {} vs FD {fd1}", dv(f));
            assert!(((d2 - fd2) / fd2).abs() < 1e-8, "d2v({f}) {d2} vs FD {fd2}");
            for (k, c) in [(0, c0), (1, c1)] {
                let got = spec.dvar_dlogsigma_scaled(1, k, f, &sigma, &row);
                let want = 2.0 * (c * sigma[k]).powi(2);
                assert!((got - want).abs() < 1e-14 * want, "slot {k}: {got} vs {want}");
            }
        }
    }

    /// The `Single` fast paths of `variance_at`, `variance_at_raw` and `dvar_df` are the
    /// per-endpoint general path bit for bit: every error model, over predictions that
    /// reach every arm (zero and subnormal and `NaN`, which the variance guard replaces and
    /// the slope gate zeroes; negative; large). A `PerCmt` spec with the same model at the
    /// one endpoint is the independent reference for the value and the slope, so a fast arm
    /// that drifts from the general one reddens here.
    ///
    /// Mutations: drop the `variance_is_guarded` return in the `dvar_df` fast arm → the
    /// `f = -0.0` row (measured: `Proportional slope at f = -0: -0 vs 0`, the live slope
    /// `2·f·σ²` keeps the zero's sign where the gated one is `+0.0`) and the rows whose raw
    /// variance underflows or is `NaN` (`1e-200`, `5e-324`, `NaN`: a live slope against `0.0`)
    /// fail; the `f = 0.0` row does not, since `2·0·σ² = 0.0` is the gated value too. Use
    /// `sigma[1]` for `prop_sigma` → the combined row differs.
    #[test]
    fn single_spec_fast_paths_match_the_per_endpoint_general_path() {
        for (em, sigma, idx) in [
            (ErrorModel::Additive, vec![0.3], vec![0usize]),
            (ErrorModel::Proportional, vec![0.2], vec![0]),
            (ErrorModel::Combined, vec![0.2, 0.7], vec![0, 1]),
            (ErrorModel::LogCombined, vec![0.2, 0.7], vec![0, 1]),
        ] {
            let single = ErrorSpec::Single(em);
            let mut map = HashMap::new();
            map.insert(1usize, EndpointError { error_model: em, sigma_idx: idx });
            let per = ErrorSpec::PerCmt(map);
            for f in [0.0, -0.0, 1e-200, 5e-324, f64::NAN, -2.5, 0.7, 13.0, 1e150, f64::INFINITY] {
                let same = |a: f64, b: f64, what: &str| {
                    assert!(
                        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                        "{em:?} {what} at f = {f}: {a} vs {b}"
                    );
                };
                same(single.variance_at(1, f, &sigma), per.variance_at(1, f, &sigma), "value");
                same(
                    single.variance_at_raw(1, f, &sigma),
                    per.variance_at_raw(1, f, &sigma),
                    "raw value",
                );
                same(single.dvar_df(1, f, &sigma), per.dvar_df(1, f, &sigma), "slope");
            }
        }
    }

    /// `variance_at_scaled` under an exponent is `m²σ²|f|^{2p}` (+ `σ_add²`
    /// for combined), and an additive slot ignores its exponent entry.
    #[test]
    fn variance_at_scaled_with_an_exponent_is_sigma_sq_f_to_the_2p() {
        let prop = ErrorSpec::Single(ErrorModel::Proportional);
        let sigma = [0.2];
        let v = prop.variance_at_scaled(0, 3.0, &sigma, &[], &[1.0, 1.4]);
        assert_relative_eq!(v, 0.04 * 3.0f64.powf(2.8), max_relative = 1e-13);
        // A multiplier composes with the exponent.
        let v = prop.variance_at_scaled(0, 3.0, &sigma, &[], &[2.0, 1.4]);
        assert_relative_eq!(v, 4.0 * 0.04 * 3.0f64.powf(2.8), max_relative = 1e-13);
        let comb = ErrorSpec::Single(ErrorModel::Combined);
        let sigma = [0.2, 0.5];
        let v = comb.variance_at_scaled(0, 3.0, &sigma, &[], &[1.0, 1.0, 1.4, 1.0]);
        assert_relative_eq!(v, 0.04 * 3.0f64.powf(2.8) + 0.25, max_relative = 1e-13);
        // The additive slot's exponent entry is inert.
        let v2 = comb.variance_at_scaled(0, 3.0, &sigma, &[], &[1.0, 1.0, 1.4, 7.0]);
        assert_eq!(v, v2);
        let add = ErrorSpec::Single(ErrorModel::Additive);
        assert_eq!(
            add.variance_at_scaled(0, 3.0, &[0.5], &[], &[1.0, 1.4]),
            add.variance_at_scaled(0, 3.0, &[0.5], &[], &[1.0])
        );
    }

    /// The analytic `f`-derivatives under an exponent are the derivatives of
    /// `variance_at_scaled`: central FD in `f`, for proportional and combined,
    /// for `p` below and above one.
    #[test]
    fn dvar_df_scaled_and_d2var_df2_scaled_match_fd_under_an_exponent() {
        for (spec, sigma, row) in [
            (ErrorSpec::Single(ErrorModel::Proportional), vec![0.2], vec![1.0, 1.4]),
            (ErrorSpec::Single(ErrorModel::Proportional), vec![0.2], vec![1.7, 0.6]),
            (ErrorSpec::Single(ErrorModel::Combined), vec![0.2, 0.5], vec![1.0, 1.0, 1.4, 1.0]),
        ] {
            for f in [0.5, 3.0, 12.0] {
                let h = 1e-5 * f;
                let v = |x: f64| spec.variance_at_scaled(0, x, &sigma, &[], &row);
                let fd1 = (v(f + h) - v(f - h)) / (2.0 * h);
                let fd2 = (v(f + h) - 2.0 * v(f) + v(f - h)) / (h * h);
                assert_relative_eq!(
                    spec.dvar_df_scaled(0, f, &sigma, &row),
                    fd1,
                    max_relative = 1e-6
                );
                assert_relative_eq!(
                    spec.d2var_df2_scaled(0, f, &sigma, &row),
                    fd2,
                    max_relative = 1e-4
                );
            }
        }
    }

    /// `∂V/∂log σ_k` under an exponent, against FD in `log σ_k`.
    #[test]
    fn dvar_dlogsigma_scaled_matches_fd_under_an_exponent() {
        let spec = ErrorSpec::Single(ErrorModel::Combined);
        let sigma = [0.2, 0.5];
        let row = [1.3, 1.0, 1.4, 1.0];
        let f = 3.0;
        for k in 0..2 {
            let h = 1e-6;
            let at = |d: f64| {
                let mut s = sigma;
                s[k] *= d.exp();
                spec.variance_at_scaled(0, f, &s, &[], &row)
            };
            let fd = (at(h) - at(-h)) / (2.0 * h);
            assert_relative_eq!(
                spec.dvar_dlogsigma_scaled(0, k, f, &sigma, &row),
                fd,
                max_relative = 1e-6
            );
        }
    }

    /// The dense `∂R/∂f` and `∂²R/∂f²` builders agree with the diagonal closed
    /// forms under an exponent (no correlations, so `R` is diagonal).
    #[test]
    fn dense_derivative_matrices_match_the_diagonal_forms_under_an_exponent() {
        let spec = ErrorSpec::Single(ErrorModel::Proportional);
        let sigma = [0.2];
        let ipreds = [0.5, 3.0, 12.0];
        let cmts = [0usize; 3];
        let times = [1.0, 2.0, 3.0];
        let occ = [1u32; 3];
        let l2: [i64; 0] = [];
        let mult = vec![vec![1.0, 1.4]; 3];
        let dr = compute_dr_df_matrices(
            &spec,
            &ipreds,
            &cmts,
            &times,
            &times,
            &occ,
            &l2,
            &sigma,
            &[],
            Some(&mult),
        );
        let d2 = compute_d2r_df2_matrices(
            &spec,
            &ipreds,
            &cmts,
            &times,
            &times,
            &occ,
            &l2,
            &sigma,
            &[],
            Some(&mult),
        );
        for j in 0..3 {
            assert_relative_eq!(
                dr[j][(j, j)],
                spec.dvar_df_scaled(0, ipreds[j], &sigma, &mult[j]),
                max_relative = 1e-12
            );
            assert_relative_eq!(
                d2[j][j][(j, j)],
                spec.d2var_df2_scaled(0, ipreds[j], &sigma, &mult[j]),
                max_relative = 1e-12
            );
        }
    }

    #[test]
    fn test_additive_variance() {
        let v = residual_variance(ErrorModel::Additive, 10.0, &[0.5]);
        assert_relative_eq!(v, 0.25, epsilon = 1e-12);
    }

    #[test]
    fn test_additive_variance_independent_of_prediction() {
        let v1 = residual_variance(ErrorModel::Additive, 1.0, &[0.5]);
        let v2 = residual_variance(ErrorModel::Additive, 100.0, &[0.5]);
        assert_relative_eq!(v1, v2, epsilon = 1e-12);
    }

    #[test]
    fn test_proportional_variance() {
        // V = (f * sigma)^2 = (10 * 0.1)^2 = 1.0
        let v = residual_variance(ErrorModel::Proportional, 10.0, &[0.1]);
        assert_relative_eq!(v, 1.0, epsilon = 1e-12);
    }

    #[test]
    fn test_proportional_variance_scales_with_prediction() {
        let v1 = residual_variance(ErrorModel::Proportional, 10.0, &[0.1]);
        let v2 = residual_variance(ErrorModel::Proportional, 20.0, &[0.1]);
        assert_relative_eq!(v2 / v1, 4.0, epsilon = 1e-12);
    }

    #[test]
    fn test_combined_variance() {
        // V = (f * sigma1)^2 + sigma2^2 = (10 * 0.1)^2 + 0.5^2 = 1.0 + 0.25 = 1.25
        let v = residual_variance(ErrorModel::Combined, 10.0, &[0.1, 0.5]);
        assert_relative_eq!(v, 1.25, epsilon = 1e-12);
    }

    #[test]
    fn test_combined_variance_with_residual_correlation() {
        let spec = ErrorSpec::Single(ErrorModel::Combined);
        let corr = crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 1, rho: 0.5 };
        // V = (10 * 0.2)^2 + 1^2 + 2 * 10 * 0.5 * 0.2 * 1 = 7.
        let v = spec.variance_at_with_correlations(1, 10.0, &[0.2, 1.0], &[corr]);
        assert_relative_eq!(v, 7.0, epsilon = 1e-12);
    }

    #[test]
    fn test_compute_r_diag_with_correlations_empty_matches_diagonal() {
        // With no correlations the helper must be identical to compute_r_diag.
        let spec = ErrorSpec::Single(ErrorModel::Combined);
        let ipreds = [10.0, 20.0];
        let cmts = [0usize, 0];
        let sigma = [0.2, 1.0];
        let plain = compute_r_diag(&spec, &ipreds, &cmts, &sigma);
        let with = compute_r_diag_with_correlations(&spec, &ipreds, &cmts, &sigma, &[]);
        assert_eq!(plain, with);
    }

    #[test]
    fn test_compute_r_diag_with_correlations_applies_cross_term() {
        // Each observation's diagonal variance gains the 2·f·ρ·σ₁·σ₂ cross term.
        let spec = ErrorSpec::Single(ErrorModel::Combined);
        let ipreds = [10.0];
        let cmts = [0usize];
        let sigma = [0.2, 1.0];
        let corr = crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 1, rho: 0.5 };
        let with = compute_r_diag_with_correlations(&spec, &ipreds, &cmts, &sigma, &[corr]);
        assert_relative_eq!(with[0], 7.0, epsilon = 1e-12);
    }

    #[test]
    fn test_compute_r_matrix_with_correlations_links_paired_endpoints() {
        let spec = ErrorSpec::PerCmt(HashMap::from([
            (1, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![1] }),
            (2, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![0] }),
        ]));
        let ipreds = [50.0, 5.0, 40.0];
        let cmts = [1usize, 2, 2];
        let times = [1.0, 1.0, 2.0];
        let sigma = [0.2, 0.3];
        let corr = crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 1, rho: 0.5 };
        let r = compute_r_matrix_with_correlations(
            &spec,
            &ipreds,
            &cmts,
            &times,
            &[],
            &[],
            &[],
            &sigma,
            &[corr],
        );
        assert_relative_eq!(r[(0, 0)], (50.0_f64 * 0.3).powi(2), epsilon = 1e-12);
        assert_relative_eq!(r[(1, 1)], (5.0_f64 * 0.2).powi(2), epsilon = 1e-12);
        assert_relative_eq!(r[(0, 1)], 50.0 * 5.0 * 0.5 * 0.3 * 0.2, epsilon = 1e-12);
        assert_relative_eq!(r[(1, 0)], r[(0, 1)], epsilon = 1e-12);
        assert_eq!(r[(0, 2)], 0.0);
    }

    /// #1959. A total/unbound pair written at `TIME = 2` pairs whether or not the reader
    /// moved the first row a ULP below 2 (an observation listed before a co-timed `MDV=1`
    /// / `EVID=2` row, #1810), and does not pair across two stacked-reset periods that
    /// both write `TIME = 2` but run at different engine times. The unmoved pair is the
    /// control, and the straddle is asserted: the moved engine times differ.
    ///
    /// Mutations — the pairing key back on `obs_times` bits: the moved pair loses its
    /// covariance. `same_instant` without its one-ULP tolerance: the same. The pairing
    /// on the written times: the reset periods pair.
    #[test]
    fn a_moved_observation_pairs_with_its_co_timed_twin_but_not_across_a_reset() {
        let spec = ErrorSpec::PerCmt(HashMap::from([
            (1, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![1] }),
            (2, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![0] }),
        ]));
        let corr = [crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 1, rho: 0.5 }];
        let r = |engine: [f64; 2]| {
            compute_r_matrix_with_correlations(
                &spec,
                &[50.0, 5.0],
                &[1, 2],
                &engine,
                &[2.0, 2.0],
                &[],
                &[],
                &[0.2, 0.3],
                &corr,
            )[(0, 1)]
        };
        let paired = 50.0 * 5.0 * 0.5 * 0.3 * 0.2;
        let moved = [2.0f64.next_down(), 2.0];
        assert_ne!(moved[0], moved[1], "the straddle");
        assert_relative_eq!(r([2.0, 2.0]), paired, epsilon = 1e-12);
        assert_relative_eq!(r(moved), paired, epsilon = 1e-12);
        // Two periods after an EVID=4 reset: written 2 and 2, engine 2 and 27.
        assert_eq!(r([2.0, 27.0]), 0.0);
    }

    // #827: two physical samples at the SAME subject time (replicate assays,
    // paired in NONMEM by the `L2` data item) must yield DISJOINT cross-covariance
    // pairs — each total row correlates with exactly one unbound row, not both.
    // An all-to-all 4×4 block would be indefinite and collapse the FOCEI objective
    // to the invalid sentinel; the disjoint pairing keeps `R` positive-definite.
    #[test]
    fn test_replicate_time_samples_pair_disjointly_and_stay_pd() {
        let spec = ErrorSpec::PerCmt(HashMap::from([
            (1, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![1] }),
            (2, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![0] }),
        ]));
        // Rows in the NONMEM-contiguous layout: (total#1, unbound#1, total#2,
        // unbound#2), all at t = 1.0 — the replicate-time collision from ID 21.
        let ipreds = [50.0, 5.0, 40.0, 4.0];
        let cmts = [1usize, 2, 1, 2];
        let times = [1.0, 1.0, 1.0, 1.0];
        let sigma = [0.671, 0.644];
        let corr = crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 1, rho: 0.93 };
        let r = compute_r_matrix_with_correlations(
            &spec,
            &ipreds,
            &cmts,
            &times,
            &[],
            &[],
            &[],
            &sigma,
            &[corr],
        );
        // Matched pairs (0,1) and (2,3) carry the cross covariance; the
        // cross-sample entries (0,3) and (1,2) must be exactly zero.
        assert!(r[(0, 1)] != 0.0 && r[(1, 0)] != 0.0);
        assert!(r[(2, 3)] != 0.0 && r[(3, 2)] != 0.0);
        assert_eq!(r[(0, 3)], 0.0);
        assert_eq!(r[(3, 0)], 0.0);
        assert_eq!(r[(1, 2)], 0.0);
        assert_eq!(r[(2, 1)], 0.0);
        // The whole matrix is PD (before the fix this cholesky failed → 2e20).
        assert!(r.cholesky().is_some(), "replicate-time residual R must be positive-definite");
    }

    // #827: an explicit `L2` grouping id is authoritative — it pairs rows the
    // user grouped even across different times, and it keeps co-temporal rows in
    // *different* groups uncorrelated. Four rows all at t = 1.0, two total
    // (cmt 1) and two unbound (cmt 2), grouped L2 = {row0,row2} and {row1,row3}
    // — i.e. the pairing crosses the file order deliberately.
    #[test]
    fn test_l2_grouping_controls_pairing_over_time_and_order() {
        let spec = ErrorSpec::PerCmt(HashMap::from([
            (1, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![1] }),
            (2, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![0] }),
        ]));
        let ipreds = [50.0, 5.0, 40.0, 4.0];
        let cmts = [1usize, 2, 2, 1];
        // Row times deliberately mixed: rows 0 and 2 share L2=10 but sit at
        // different times, proving L2 overrides the (time, occasion) fallback.
        let times = [1.0, 1.0, 9.0, 9.0];
        let obs_l2 = [10i64, 20, 10, 20];
        let sigma = [0.671, 0.644];
        let corr = crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 1, rho: 0.93 };
        let r = compute_r_matrix_with_correlations(
            &spec,
            &ipreds,
            &cmts,
            &times,
            &[],
            &[],
            &obs_l2,
            &sigma,
            &[corr],
        );
        // L2=10 pairs rows (0,2) across different times; L2=20 pairs (1,3).
        assert!(r[(0, 2)] != 0.0 && r[(2, 0)] != 0.0);
        assert!(r[(1, 3)] != 0.0 && r[(3, 1)] != 0.0);
        // Co-temporal but different-L2 (rows 0 & 1 both at t=1) stay uncorrelated,
        // as do all other cross-group entries.
        assert_eq!(r[(0, 1)], 0.0);
        assert_eq!(r[(0, 3)], 0.0);
        assert_eq!(r[(1, 2)], 0.0);
        assert_eq!(r[(2, 3)], 0.0);
        assert!(r.cholesky().is_some(), "L2-grouped residual R must be PD");
    }

    // #830: within one explicit `L2` group the rows form a single correlated
    // unit, so a genuine 3-endpoint block (parent + two metabolites, each pair
    // correlated and jointly positive-definite) must keep ALL THREE cross
    // covariances — not just one greedy pair. The disjoint greedy fallback would
    // pair only (0,1) and silently zero the (0,2)/(1,2) terms; all-to-all within
    // the L2 group restores the full block.
    #[test]
    fn test_l2_group_correlates_three_endpoints_all_to_all() {
        let spec = ErrorSpec::PerCmt(HashMap::from([
            (1, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![0] }),
            (2, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![1] }),
            (3, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![2] }),
        ]));
        let ipreds = [10.0, 20.0, 30.0];
        let cmts = [1usize, 2, 3];
        let times = [1.0, 1.0, 1.0];
        let obs_l2 = [7i64, 7, 7];
        let sigma = [0.3, 0.3, 0.3];
        // Three pairwise correlations at a mild rho so the 3×3 block stays PD.
        let corrs = [
            crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 1, rho: 0.3 },
            crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 2, rho: 0.3 },
            crate::types::ResidualCorrelation { sigma_i: 1, sigma_j: 2, rho: 0.3 },
        ];
        let r = compute_r_matrix_with_correlations(
            &spec,
            &ipreds,
            &cmts,
            &times,
            &[],
            &[],
            &obs_l2,
            &sigma,
            &corrs,
        );
        // All three off-diagonals are populated (greedy one-to-one would leave
        // row 2 unmatched, zeroing r[(0,2)] and r[(1,2)]).
        assert!(r[(0, 1)] != 0.0 && r[(1, 0)] != 0.0);
        assert!(r[(0, 2)] != 0.0 && r[(2, 0)] != 0.0);
        assert!(r[(1, 2)] != 0.0 && r[(2, 1)] != 0.0);
        assert!(r.cholesky().is_some(), "PD 3-endpoint L2 block must stay positive-definite");

        // The derivative builder must track the same all-to-all pairing: ∂R/∂f
        // matches a central difference of R for every observation.
        assert_dr_df_matches_fd(&spec, &ipreds, &cmts, &times, &[], &[], &obs_l2, &sigma, &corrs);
    }

    // #830: the pairing is structural (slot overlap), not value-based, so a
    // paired proportional row whose prediction is momentarily f = 0 keeps its
    // partner and the derivative builder still emits the (nonzero) slope-loading
    // cross term. Gating on `cov != 0.0` would drop it exactly at f ≈ 0.
    #[test]
    fn test_cross_derivative_survives_zero_prediction() {
        let spec = ErrorSpec::PerCmt(HashMap::from([
            (1, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![0] }),
            (2, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![1] }),
        ]));
        // Row 0's prediction is exactly zero — its value loading (and hence the
        // value cross covariance) vanishes, but its slope loading does not.
        let ipreds = [0.0, 5.0];
        let cmts = [1usize, 2];
        let times = [1.0, 1.0];
        let sigma = [0.3, 0.4];
        let corr = crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 1, rho: 0.5 };
        // R's off-diagonal is genuinely 0 at f = 0 (value covariance), and the
        // block stays PD.
        let r = compute_r_matrix_with_correlations(
            &spec,
            &ipreds,
            &cmts,
            &times,
            &[],
            &[],
            &[],
            &sigma,
            &[corr],
        );
        assert_eq!(r[(0, 1)], 0.0);
        // ∂R_01/∂f_0 = slope_0 · value_1 · ρ·σ0·σ1 = 1·5·0.5·0.3·0.4 = 0.3.
        let dr = compute_dr_df_matrices(
            &spec,
            &ipreds,
            &cmts,
            &times,
            &[],
            &[],
            &[],
            &sigma,
            &[corr],
            None,
        );
        assert_relative_eq!(dr[0][(0, 1)], 0.3, epsilon = 1e-12);
        assert_relative_eq!(dr[0][(1, 0)], 0.3, epsilon = 1e-12);
        assert!(dr[0][(0, 1)] != 0.0, "cross derivative must survive a zero prediction");
    }

    // The derivative builders must use the SAME disjoint pairing as
    // `compute_r_matrix_with_correlations`, or `∂R/∂f` would not match a finite
    // difference of `R`. Exercises the replicate-time (all-same-time) layout.
    #[test]
    fn test_compute_dr_df_matrices_matches_fd_replicate_time() {
        let spec = ErrorSpec::PerCmt(HashMap::from([
            (1, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![1] }),
            (2, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![0] }),
        ]));
        let ipreds = [50.0, 5.0, 40.0, 4.0];
        let cmts = [1usize, 2, 1, 2];
        let times = [1.0, 1.0, 1.0, 1.0];
        let sigma = [0.671, 0.644];
        let corr = crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 1, rho: 0.93 };
        assert_dr_df_matches_fd(&spec, &ipreds, &cmts, &times, &[], &[], &[], &sigma, &[corr]);
    }

    // Central-difference check: ∂R/∂f_m from `compute_dr_df_matrices` must match
    // a finite-difference perturbation of `compute_r_matrix_with_correlations` for
    // every observation, on a paired-endpoint cross-correlated model.
    #[test]
    fn test_compute_dr_df_matrices_matches_finite_difference_paired() {
        let spec = ErrorSpec::PerCmt(HashMap::from([
            (1, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![1] }),
            (2, EndpointError { error_model: ErrorModel::Combined, sigma_idx: vec![0, 2] }),
        ]));
        let ipreds = [50.0, 5.0, 40.0, 4.0];
        let cmts = [1usize, 2, 1, 2];
        let times = [1.0, 1.0, 2.0, 2.0];
        let sigma = [0.2, 0.3, 1.5];
        let corr = crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 1, rho: 0.4 };
        assert_dr_df_matches_fd(&spec, &ipreds, &cmts, &times, &[], &[], &[], &sigma, &[corr]);
    }

    // With a #484 per-observation magnitude matrix, ∂R/∂f must track the
    // *scaled* covariance `compute_r_matrix_with_correlations_scaled`.
    #[test]
    fn test_compute_dr_df_matrices_matches_finite_difference_scaled() {
        let spec = ErrorSpec::PerCmt(HashMap::from([
            (1, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![1] }),
            (2, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![0] }),
        ]));
        let ipreds = [50.0, 5.0, 40.0, 4.0];
        let cmts = [1usize, 2, 1, 2];
        let times = [1.0, 1.0, 2.0, 2.0];
        let sigma = [0.2, 0.3];
        let corr = crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 1, rho: 0.4 };
        // Non-trivial per-observation, per-slot multipliers.
        let mult = vec![vec![1.0, 1.2], vec![0.8, 1.0], vec![1.1, 0.9], vec![1.3, 1.0]];
        let dr = compute_dr_df_matrices(
            &spec,
            &ipreds,
            &cmts,
            &times,
            &[],
            &[],
            &[],
            &sigma,
            &[corr],
            Some(&mult),
        );
        let n = ipreds.len();
        let r_at = |f: &[f64]| {
            compute_r_matrix_with_correlations_scaled(
                &spec,
                f,
                &cmts,
                &times,
                &[],
                &[],
                &[],
                &sigma,
                &[corr],
                &mult,
            )
        };
        let h = 1e-4;
        for m in 0..n {
            let mut fp = ipreds.to_vec();
            let mut fm = ipreds.to_vec();
            fp[m] += h;
            fm[m] -= h;
            let fd = (r_at(&fp) - r_at(&fm)) / (2.0 * h);
            for p in 0..n {
                for q in 0..n {
                    assert_relative_eq!(
                        dr[m][(p, q)],
                        fd[(p, q)],
                        epsilon = 1e-5,
                        max_relative = 1e-4
                    );
                }
            }
        }
    }

    // ∂²R/∂f_a∂f_b must match a central difference of the first-order
    // ∂R/∂f machinery: d2r[a][b] ≈ (dr(f+h·e_b)[a] − dr(f−h·e_b)[a]) / 2h.
    // Mixed CMTs (proportional + combined) and a cross-endpoint block_sigma
    // correlation exercise both the diagonal-curvature and the bilinear
    // off-diagonal mixed-partial branches.
    #[test]
    fn test_compute_d2r_df2_matrices_matches_finite_difference_paired() {
        let spec = ErrorSpec::PerCmt(HashMap::from([
            (1, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![1] }),
            (2, EndpointError { error_model: ErrorModel::Combined, sigma_idx: vec![0, 2] }),
        ]));
        let ipreds = [50.0, 5.0, 40.0, 4.0];
        let cmts = [1usize, 2, 1, 2];
        let times = [1.0, 1.0, 2.0, 2.0];
        let sigma = [0.2, 0.3, 1.5];
        let corr = crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 1, rho: 0.4 };
        let d2r = compute_d2r_df2_matrices(
            &spec,
            &ipreds,
            &cmts,
            &times,
            &[],
            &[],
            &[],
            &sigma,
            &[corr],
            None,
        );
        let n = ipreds.len();
        let dr_at = |f: &[f64]| {
            compute_dr_df_matrices(&spec, f, &cmts, &times, &[], &[], &[], &sigma, &[corr], None)
        };
        let h = 1e-4;
        for b in 0..n {
            let mut fp = ipreds.to_vec();
            let mut fm = ipreds.to_vec();
            fp[b] += h;
            fm[b] -= h;
            let drp = dr_at(&fp);
            let drm = dr_at(&fm);
            for a in 0..n {
                let fd = (&drp[a] - &drm[a]) / (2.0 * h);
                for p in 0..n {
                    for q in 0..n {
                        assert_relative_eq!(
                            d2r[a][b][(p, q)],
                            fd[(p, q)],
                            epsilon = 1e-5,
                            max_relative = 1e-4
                        );
                    }
                }
            }
        }
    }

    // Same FD check with a #484 per-observation magnitude matrix: ∂²R/∂f²
    // must track the *scaled* covariance through `compute_dr_df_matrices`.
    #[test]
    fn test_compute_d2r_df2_matrices_matches_finite_difference_scaled() {
        let spec = ErrorSpec::PerCmt(HashMap::from([
            (1, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![1] }),
            (2, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![0] }),
        ]));
        let ipreds = [50.0, 5.0, 40.0, 4.0];
        let cmts = [1usize, 2, 1, 2];
        let times = [1.0, 1.0, 2.0, 2.0];
        let sigma = [0.2, 0.3];
        let corr = crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 1, rho: 0.4 };
        let mult = vec![vec![1.0, 1.2], vec![0.8, 1.0], vec![1.1, 0.9], vec![1.3, 1.0]];
        let d2r = compute_d2r_df2_matrices(
            &spec,
            &ipreds,
            &cmts,
            &times,
            &[],
            &[],
            &[],
            &sigma,
            &[corr],
            Some(&mult),
        );
        let n = ipreds.len();
        let dr_at = |f: &[f64]| {
            compute_dr_df_matrices(
                &spec,
                f,
                &cmts,
                &times,
                &[],
                &[],
                &[],
                &sigma,
                &[corr],
                Some(&mult),
            )
        };
        let h = 1e-4;
        for b in 0..n {
            let mut fp = ipreds.to_vec();
            let mut fm = ipreds.to_vec();
            fp[b] += h;
            fm[b] -= h;
            let drp = dr_at(&fp);
            let drm = dr_at(&fm);
            for a in 0..n {
                let fd = (&drp[a] - &drm[a]) / (2.0 * h);
                for p in 0..n {
                    for q in 0..n {
                        assert_relative_eq!(
                            d2r[a][b][(p, q)],
                            fd[(p, q)],
                            epsilon = 1e-5,
                            max_relative = 1e-4
                        );
                    }
                }
            }
        }
    }

    // The diagonal self-derivative must include a *within-observation*
    // `block_sigma` cross term (combined error with σ_prop ↔ σ_add correlated),
    // which `dvar_df` alone omits.
    #[test]
    fn test_compute_dr_df_matrices_within_obs_cross_term() {
        let spec = ErrorSpec::Single(ErrorModel::Combined);
        let sigma = [0.3, 1.2];
        let corr = crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 1, rho: 0.5 };
        let ipreds = [40.0];
        let cmts = [1usize];
        let times = [1.0];
        let dr = compute_dr_df_matrices(
            &spec,
            &ipreds,
            &cmts,
            &times,
            &[],
            &[],
            &[],
            &sigma,
            &[corr],
            None,
        );
        // V = (f·σ0)² + σ1² + 2·f·1·ρ·σ0·σ1; ∂V/∂f = 2·f·σ0² + 2·ρ·σ0·σ1.
        let expected = 2.0 * 40.0 * 0.3 * 0.3 + 2.0 * 0.5 * 0.3 * 1.2;
        assert_relative_eq!(dr[0][(0, 0)], expected, epsilon = 1e-10);
    }

    #[test]
    fn test_compute_r_matrix_with_correlations_uses_shifted_time_after_reset() {
        let spec = ErrorSpec::PerCmt(HashMap::from([
            (1, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![1] }),
            (2, EndpointError { error_model: ErrorModel::Proportional, sigma_idx: vec![0] }),
        ]));
        let ipreds = [50.0, 5.0, 40.0, 4.0];
        let cmts = [1usize, 2, 1, 2];
        let shifted_times = [1.0, 1.0, 101.0, 101.0];
        let raw_times = [1.0, 1.0, 1.0, 1.0];
        let sigma = [0.2, 0.3];
        let corr = crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 1, rho: 0.5 };

        let r = compute_r_matrix_with_correlations(
            &spec,
            &ipreds,
            &cmts,
            &shifted_times,
            &raw_times,
            &[],
            &[],
            &sigma,
            &[corr],
        );

        assert_relative_eq!(r[(0, 1)], 50.0 * 5.0 * 0.5 * 0.3 * 0.2, epsilon = 1e-12);
        assert_relative_eq!(r[(2, 3)], 40.0 * 4.0 * 0.5 * 0.3 * 0.2, epsilon = 1e-12);
        assert_eq!(r[(0, 3)], 0.0);
        assert_eq!(r[(1, 2)], 0.0);
    }

    #[test]
    fn test_min_variance_guard() {
        // Proportional with f=0 gives V=0, which cannot be scored: guarded to MIN_VARIANCE.
        let v = residual_variance(ErrorModel::Proportional, 0.0, &[0.1]);
        assert_eq!(v, MIN_VARIANCE);
        // A NaN variance is guarded too, rather than propagating.
        assert_eq!(residual_variance(ErrorModel::Additive, 0.0, &[f64::NAN]), MIN_VARIANCE);
        // A subnormal one (here 2.25e-322) cannot be divided by safely either.
        let v = residual_variance(ErrorModel::Proportional, 1e-160, &[0.15]);
        assert_eq!(v, MIN_VARIANCE);
        // #2441: a positive normal variance below the old 1e-12 floor is kept as it is.
        let v = residual_variance(ErrorModel::Proportional, 1e-8, &[0.2]);
        assert_eq!(v, (1e-8_f64 * 0.2) * (1e-8 * 0.2));
        assert!(v < MIN_VARIANCE);
        let v = residual_variance(ErrorModel::Additive, 0.0, &[1e-9]);
        assert_eq!(v, 1e-9 * 1e-9);
    }

    /// The −2LL of a dataset whose DV and predictions are rescaled by `k` (a change of
    /// units, σ_add rescaled with them) must shift by exactly `2·n·ln k`: each row's
    /// `ln V` gains `2 ln k` and its `(y−f)²/V` is unchanged (#2441). An absolute variance
    /// floor broke this — a row whose valid variance sat below 1e-12 was scored at the
    /// constant `ln 1e-12` at one scale and at its true variance at the other — and
    /// two NONMEM translations missed NONMEM's OFV by 51.3 and 1.32 through it.
    ///
    /// Checked on both arithmetic paths that score a Gaussian row: the shared
    /// `gaussian_obs_nll_scaled`, and the inline FOCE/FOCEI loop's
    /// `variance_at_with_correlations · ruv_scale` then `resid²/v + ln v`.
    #[test]
    fn neg2ll_shift_under_a_change_of_units_is_2_n_ln_k() {
        // Predictions spanning ten decades (the issue's reproduction less its
        // 1e-10 row: at k = 1e-3 that row is 1e-13, under the shared scorer's separate
        // *prediction* floor of 1e-12, which is #2440 and not this test's object). Every
        // row is ≥ 1e-11 at every k, and the proportional variances reach 4e-24.
        let f1 = [1e-8, 1e-6, 1e-4, 1e-2, 1.0, 1e2];
        let n = f1.len();
        let keys = vec![1usize; n];
        let cases: [(ErrorModel, [f64; 2], [bool; 2]); 3] = [
            // (model, σ at k = 1, which σ slots carry the units of DV)
            (ErrorModel::Proportional, [0.2, 0.0], [false, false]),
            // σ_add = 1e-5 is off the old floor at k = 1 and on it (V ≤ 1e-14) at k ≤ 1e-1.
            (ErrorModel::Additive, [1e-5, 0.0], [true, false]),
            (ErrorModel::Combined, [0.2, 1e-8], [false, true]),
        ];
        let mut worst = 0.0_f64;
        for (em, sig1, in_units) in cases {
            let spec = ErrorSpec::Single(em);
            let n_sig = em.n_sigma();
            let neg2ll = |k: f64| -> (f64, f64) {
                let f: Vec<f64> = f1.iter().map(|x| x * k).collect();
                let sig: Vec<f64> =
                    (0..n_sig).map(|i| if in_units[i] { sig1[i] * k } else { sig1[i] }).collect();
                // A residual of 1.3 SD on every row, so no row's (y−f)²/V swamps the
                // ln V terms the test is about (it is unit-free, so it scales with k).
                let y: Vec<f64> = f
                    .iter()
                    .map(|&x| x + 1.3 * residual_variance_raw(em, x, &sig).sqrt())
                    .collect();
                let shared =
                    2.0 * gaussian_obs_nll_scaled(&spec, &keys, &y, &f, &sig, &[], 1.0, None, None);
                let inline: f64 = f
                    .iter()
                    .zip(&y)
                    .map(|(&fj, &yj)| {
                        let v = spec.variance_at_with_correlations(1, fj, &sig, &[]) * 1.0;
                        (yj - fj) * (yj - fj) / v + v.ln()
                    })
                    .sum();
                (shared, inline)
            };
            let (base_s, base_i) = neg2ll(1.0);
            assert!(base_s.is_finite() && base_i.is_finite(), "{em:?}");
            for k in [1e-3, 1e-1, 1e3, 1e6] {
                let want = 2.0 * n as f64 * f64::ln(k);
                let (s_k, i_k) = neg2ll(k);
                assert!(s_k.is_finite() && i_k.is_finite(), "{em:?} k={k}");
                for (path, got) in [("shared", s_k - base_s), ("inline", i_k - base_i)] {
                    let rel = (got - want).abs() / want.abs();
                    worst = worst.max(rel);
                    assert!(
                        rel < 1e-8,
                        "{em:?} {path} k={k}: -2LL shifted by {got}, a change of units owes \
                         2·n·ln k = {want} (relative error {rel:e})"
                    );
                }
            }
        }
        // Measured worst relative error with the guard: ~4e-16 (macOS arm64). With the old
        // `max(1e-12)` floor it was 1e-1 … 5e-1, so the 1e-8 bound sits far from both.
        assert!(worst < 1e-8);
    }

    /// #958: where `variance_at` replaces an invalid raw variance by the constant
    /// `MIN_VARIANCE` (`f = 0` under proportional error, a subnormal), the variance is
    /// *constant* in `f` and its exact `∂v/∂f` / `∂²v/∂f²` are 0. The derivative
    /// accessors must reflect that — the raw `2·f·σ²` / `2·σ²` there would make every
    /// analytic path that consumes `∂R/∂f` disagree with the finite-difference
    /// objective. #2441: the gate reads the **raw** variance, so a valid variance below
    /// 1e-12 — and one at exactly 1e-12 — keeps its live slope.
    #[test]
    fn dvar_df_and_d2var_df2_are_guard_aware() {
        let spec = ErrorSpec::Single(ErrorModel::Proportional);
        let sigma = [0.15];
        // Guarded: f = 0 (V = 0) and a subnormal V = 2.25e-322.
        for f in [0.0, 1e-160] {
            assert_eq!(spec.variance_at(1, f, &sigma), MIN_VARIANCE, "f={f}");
            assert_eq!(spec.dvar_df(1, f, &sigma), 0.0, "f={f}");
            assert_eq!(spec.d2var_df2(1, f, &sigma), 0.0, "f={f}");
        }

        // Below the old floor: V = 2.25e-14 is scored as it is, so its slope is live and
        // matches central FD of `variance_at` itself.
        let fd_check = |f: f64, sigma: &[f64]| {
            let h = f * 1e-4;
            let v = |x: f64| spec.variance_at(1, x, sigma);
            let fd1 = (v(f + h) - v(f - h)) / (2.0 * h);
            let fd2 = (v(f + h) - 2.0 * v(f) + v(f - h)) / (h * h);
            let d1 = spec.dvar_df(1, f, sigma);
            let d2 = spec.d2var_df2(1, f, sigma);
            assert_relative_eq!(d1, 2.0 * f * sigma[0] * sigma[0], max_relative = 1e-12);
            assert_relative_eq!(d1, fd1, max_relative = 1e-6);
            assert_relative_eq!(d2, fd2, max_relative = 1e-4);
        };
        let f_small = 1e-6_f64;
        assert!(spec.variance_at(1, f_small, &sigma) < MIN_VARIANCE);
        fd_check(f_small, &sigma);

        // A variance at (or just under, by rounding) exactly 1e-12: the old
        // `variance_at(..) <= MIN_VARIANCE` gate zeroed it, the raw-variance gate does not.
        let unit = [1.0];
        let f_edge = 1e-6_f64;
        assert!(spec.variance_at_raw(1, f_edge, &unit) <= MIN_VARIANCE);
        assert_ne!(spec.dvar_df(1, f_edge, &unit), 0.0);
        assert_ne!(spec.d2var_df2(1, f_edge, &unit), 0.0);
        fd_check(f_edge, &unit);

        // Well above it, unchanged.
        fd_check(10.0, &sigma);
    }

    /// #958 on the #484 custom-magnitude path: the `_scaled` derivative accessors gate on
    /// the *scaled* raw variance they pair with (`variance_at_scaled_raw`), not the
    /// unscaled one; with `m = 100` a valid scaled variance far below 1e-12 keeps its
    /// live slope (#2441).
    #[test]
    fn dvar_df_scaled_gates_on_the_scaled_raw_variance() {
        let spec = ErrorSpec::Single(ErrorModel::Proportional);
        let sigma = [0.15];
        let mult = [100.0]; // m = 100 on the proportional sigma slot
        let corr: [ResidualCorrelation; 0] = [];

        // Guarded under the magnitude too: f = 0 and a subnormal scaled V.
        for f in [0.0, 1e-162] {
            assert_eq!(spec.variance_at_scaled(1, f, &sigma, &corr, &mult), MIN_VARIANCE);
            assert_eq!(spec.dvar_df_scaled(1, f, &sigma, &mult), 0.0, "f={f}");
            assert_eq!(spec.d2var_df2_scaled(1, f, &sigma, &mult), 0.0, "f={f}");
        }

        // Scaled V = (1e-9·100·0.15)² = 2.25e-16 — below the old floor, live, FD-exact.
        for f in [1e-9_f64, 1e-6, 10.0] {
            let h = f * 1e-4;
            let v = |x: f64| spec.variance_at_scaled(1, x, &sigma, &corr, &mult);
            let fd1 = (v(f + h) - v(f - h)) / (2.0 * h);
            let fd2 = (v(f + h) - 2.0 * v(f) + v(f - h)) / (h * h);
            let d1 = spec.dvar_df_scaled(1, f, &sigma, &mult);
            assert_relative_eq!(
                d1,
                2.0 * f * (100.0 * 0.15) * (100.0 * 0.15),
                max_relative = 1e-12
            );
            assert_relative_eq!(d1, fd1, max_relative = 1e-6);
            assert_relative_eq!(
                spec.d2var_df2_scaled(1, f, &sigma, &mult),
                fd2,
                max_relative = 1e-4
            );
        }
    }

    #[test]
    fn test_iwres_perfect_prediction() {
        let r = iwres(10.0, 10.0, ErrorModel::Additive, &[1.0]);
        assert_relative_eq!(r, 0.0, epsilon = 1e-12);
    }

    #[test]
    fn test_iwres_known_value() {
        // IWRES = (y - f) / sqrt(V) = (12 - 10) / sqrt(1) = 2.0
        let r = iwres(12.0, 10.0, ErrorModel::Additive, &[1.0]);
        assert_relative_eq!(r, 2.0, epsilon = 1e-12);
    }

    #[test]
    fn test_compute_r_diag_length() {
        // Single-endpoint model (Additive): CMT is ignored.
        let model = crate::types::test_helpers::analytical_model(GradientMethod::Auto);
        let ipreds = vec![1.0, 2.0, 3.0];
        let obs_cmts = vec![1, 1, 1];
        let r = compute_r_diag(&model.error_spec, &ipreds, &obs_cmts, &[0.5]);
        assert_eq!(r.len(), 3);
        // Additive variance is sigma^2 regardless of prediction/CMT.
        for v in &r {
            assert_relative_eq!(*v, 0.25, epsilon = 1e-12);
        }
    }

    #[test]
    fn test_compute_iwres_vectorized() {
        let model = crate::types::test_helpers::analytical_model(GradientMethod::Auto);
        let obs = vec![12.0, 22.0];
        let ipreds = vec![10.0, 20.0];
        let obs_cmts = vec![1, 1];
        let result = compute_iwres(&obs, &ipreds, &obs_cmts, &model.error_spec, &[1.0]);
        assert_eq!(result.len(), 2);
        assert_relative_eq!(result[0], 2.0, epsilon = 1e-12);
        assert_relative_eq!(result[1], 2.0, epsilon = 1e-12);
    }

    #[test]
    fn test_compute_iwres_with_correlations_applies_cross_term() {
        let spec = ErrorSpec::Single(ErrorModel::Combined);
        let corr = crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 1, rho: 0.5 };
        // V = (10 * 0.2)^2 + 1^2 + 2 * 10 * 0.5 * 0.2 * 1 = 7.
        let result = compute_iwres_with_correlations(
            &[12.0],
            &[10.0],
            &[1],
            &spec,
            &[0.2, 1.0],
            &[corr],
            None,
        );
        assert_relative_eq!(result[0], 2.0 / 7.0_f64.sqrt(), epsilon = 1e-12);
    }

    #[test]
    fn test_compute_iwres_with_correlations_empty_matches_diagonal() {
        let spec = ErrorSpec::Single(ErrorModel::Additive);
        let obs = [12.0, 22.0];
        let ipreds = [10.0, 20.0];
        let obs_cmts = [1, 1];
        let plain = compute_iwres(&obs, &ipreds, &obs_cmts, &spec, &[1.0]);
        let with =
            compute_iwres_with_correlations(&obs, &ipreds, &obs_cmts, &spec, &[1.0], &[], None);
        assert_eq!(plain, with);
    }

    #[test]
    fn compute_r_matrix_diagonal_keeps_legacy_association() {
        // Bit-reproducibility guard. The bare-sigma R diagonal must keep
        // `residual_variance`'s `(f·σ)·(f·σ)` association, NOT the
        // `((f·f)·σ)·σ` form `variance_at_scaled` uses. The two are equal in
        // exact arithmetic but differ by ~1 ULP under IEEE-754 on ~55% of
        // proportional/combined rows — so delegating `compute_r_matrix_with_correlations`
        // to `_scaled` with an empty multiplier would silently shift every
        // proportional/combined FOCE OFV and CWRES off its bit-for-bit value.
        // `f = 32.451, σ = 0.159` is one such divergent pair.
        let spec = ErrorSpec::Single(ErrorModel::Proportional);
        let f = 32.451_f64;
        let s = 0.159_f64;
        let legacy = (f * s) * (f * s);
        let reassociated = ((f * f) * s) * s;
        assert_ne!(
            legacy.to_bits(),
            reassociated.to_bits(),
            "fixture must be a pair where the two associations differ"
        );
        let r =
            compute_r_matrix_with_correlations(&spec, &[f], &[1], &[0.0], &[], &[], &[], &[s], &[]);
        assert_eq!(
            r[(0, 0)].to_bits(),
            legacy.to_bits(),
            "R diagonal must use the legacy (f·σ)·(f·σ) association"
        );
    }

    #[test]
    fn test_compute_iwres_with_correlations_applies_custom_magnitude() {
        // #484 review #4: the sdtab IWRES must use the per-observation magnitude
        // multiplier, so a row whose multiplier ≠ 1 is scaled by it. Proportional
        // error: V = (f·m·σ)², so IWRES = (y−f)/(f·m·σ).
        let spec = ErrorSpec::Single(ErrorModel::Proportional);
        let obs = [12.0, 22.0];
        let ipreds = [10.0, 20.0];
        let obs_cmts = [1, 1];
        let sigma = [0.2];
        // Row 0 bare (mult 1), row 1 inflated by 2.
        let mult = vec![vec![1.0], vec![2.0]];
        let scaled = compute_iwres_with_correlations(
            &obs,
            &ipreds,
            &obs_cmts,
            &spec,
            &sigma,
            &[],
            Some(&mult),
        );
        assert_relative_eq!(scaled[0], 2.0 / (10.0 * 1.0 * 0.2), epsilon = 1e-12);
        assert_relative_eq!(scaled[1], 2.0 / (20.0 * 2.0 * 0.2), epsilon = 1e-12);

        // An all-ones multiplier reproduces the unscaled IWRES exactly.
        let ones = vec![vec![1.0], vec![1.0]];
        let unit = compute_iwres_with_correlations(
            &obs,
            &ipreds,
            &obs_cmts,
            &spec,
            &sigma,
            &[],
            Some(&ones),
        );
        let bare =
            compute_iwres_with_correlations(&obs, &ipreds, &obs_cmts, &spec, &sigma, &[], None);
        assert_relative_eq!(unit[0], bare[0], epsilon = 1e-12);
        assert_relative_eq!(unit[1], bare[1], epsilon = 1e-12);
    }

    pub fn make_subject(iwres: Vec<f64>) -> SubjectResult {
        use nalgebra::DVector;
        SubjectResult {
            id: "1".to_string(),
            eta: DVector::zeros(0),
            ipred: vec![0.0; iwres.len()],
            pred: vec![0.0; iwres.len()],
            iwres,
            cwres: vec![],
            npde: vec![],
            npd: vec![],
            epred: vec![],
            pwres: vec![],
            ofv_contribution: 0.0,
            cens: vec![],
            n_obs: 0,
            pmix: None,
            mixest: None,
            extra_columns: vec![],
            per_obs_tad: vec![],
            per_discrete_tad: vec![],
            #[cfg(feature = "survival")]
            per_tte_tad: vec![],
            compartment_states: vec![],
            discrete_rows: Vec::new(),
            #[cfg(feature = "survival")]
            tte_rows: Vec::new(),
        }
    }

    #[test]
    fn test_dw_monotone_positive_autocorrelation() {
        // Monotonically increasing → strong positive autocorrelation → DW near 0
        let subj = make_subject(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let (r, dw) = iwres_autocorrelation(&[subj]);
        assert!(dw < 1.5, "expected DW < 1.5 for monotone sequence, got {dw}");
        assert!(r > 0.5, "expected positive lag-1 r, got {r}");
    }

    #[test]
    fn test_dw_alternating_negative_autocorrelation() {
        // Alternating signs → strong negative autocorrelation → DW near 4
        let subj = make_subject(vec![1.0, -1.0, 1.0, -1.0, 1.0, -1.0]);
        let (_r, dw) = iwres_autocorrelation(&[subj]);
        assert!(dw > 2.5, "expected DW > 2.5 for alternating sequence, got {dw}");
    }

    #[test]
    fn test_dw_uncorrelated_near_two() {
        // White-noise-like residuals → DW near 2 (no autocorrelation). Pair-normalised
        // DW 2.217 (#2798); the earlier sequence [1, −0.5, 0.2, 0.8, −0.3, −0.7, 0.4,
        // 0.1] sat in the band only under the classic ÷Σe² (2.15) and reads 2.65 here
        // — its lag-1 r is negative, which the classic form's downward bias hid.
        let subj = make_subject(vec![1.0, 0.3, -0.8, 0.5, 0.9, -0.4, -0.2, 0.6]);
        let (_r, dw) = iwres_autocorrelation(&[subj]);
        assert!(dw > 1.5 && dw < 2.5, "expected DW near 2 for white-noise sequence, got {dw}");
    }

    #[test]
    fn test_nan_iwres_skipped() {
        let subj = make_subject(vec![f64::NAN, 1.0, 2.0, f64::NAN, 3.0]);
        let (_r, dw) = iwres_autocorrelation(&[subj]);
        // Should not panic and should produce a finite result based on valid values
        assert!(dw.is_finite(), "DW should be finite after skipping NaN entries");
    }

    #[test]
    fn test_single_observation_subject_skipped() {
        let single = make_subject(vec![1.0]);
        let multi = make_subject(vec![1.0, 2.0, 3.0]);
        let (r, dw) = iwres_autocorrelation(&[single, multi]);
        assert!(dw.is_finite());
        assert!(r.is_finite());
    }

    #[test]
    fn test_no_valid_subjects_returns_nan() {
        let subj = make_subject(vec![1.0]); // < 2 valid
        let (r, dw) = iwres_autocorrelation(&[subj]);
        assert!(r.is_nan());
        assert!(dw.is_nan());
    }

    // ── #2798 PR B: pair-normalised, grouped Durbin–Watson ─────────────────────────

    /// A subject whose rows carry `occasions` at `obs_times`.
    fn subject_at(occasions: Vec<u32>, obs_times: Vec<f64>) -> crate::types::Subject {
        let n = obs_times.len();
        crate::types::Subject {
            obs_times,
            observations: vec![0.0; n],
            obs_cmts: vec![1; n],
            occasions,
            ..Default::default()
        }
    }

    fn population_of(subjects: Vec<crate::types::Subject>) -> crate::types::Population {
        crate::types::Population {
            subjects,
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        }
    }

    /// The clock of a **parallel** layout (#2829): each occasion restarts at 0, as
    /// the arms of an MBMA study do. Row `j`'s time is the number of earlier rows of
    /// its own occasion.
    fn restarting_times(occasions: &[u32]) -> Vec<f64> {
        (0..occasions.len())
            .map(|j| occasions[..j].iter().filter(|o| **o == occasions[j]).count() as f64)
            .collect()
    }

    /// A one-subject population whose rows carry `occasions` (empty = none, four
    /// rows), each occasion restarting the clock: the parallel layout the split is
    /// for.
    fn population_with_occasions(occasions: Vec<u32>) -> crate::types::Population {
        let times = if occasions.is_empty() {
            (0..4).map(f64::from).collect()
        } else {
            restarting_times(&occasions)
        };
        population_of(vec![subject_at(occasions, times)])
    }

    /// B3: the denominator is pair-normalised. `e = [1, 2]` is one pair:
    /// `(2 − 1)² / ((1² + 2²)/2) = 1 / 2.5 = 0.4`, where the classic `Σ e²`
    /// denominator gives `1 / 5 = 0.2`.
    ///
    /// Mutation that must redden this: the denominator back to `Σ e²` over every row.
    #[test]
    fn dw_denominator_is_pair_normalised() {
        let (_r, dw) = iwres_autocorrelation(&[make_subject(vec![1.0, 2.0])]);
        assert!(dw.is_finite(), "{dw}");
        assert!(
            (dw - 0.4).abs() < 1e-15,
            "pair-normalised DW of [1, 2] is 0.4 (classic 0.2), got {dw}"
        );
    }

    /// B1: the fit's statistic pairs rows of one **parallel** occasion only (each
    /// restarts the clock, #2829). `e = [1, 1, −1, −1]` whole is three pairs,
    /// `(0 + 4 + 0) / (1 + 1 + 1) = 4/3`; split at occasions `[1, 1, 2, 2]` it is the
    /// two flat pairs, `0 / 2 = 0`.
    ///
    /// Mutation that must redden this: a key that ignores `occasions`.
    #[test]
    fn grouped_dw_splits_at_occasions() {
        let res = make_subject(vec![1.0, 1.0, -1.0, -1.0]);
        let pop = population_with_occasions(vec![1, 1, 2, 2]);
        assert!(!occasions_run_in_time(&pop.subjects[0]));
        let (r, dw) = grouped_iwres_autocorrelation(&pop, std::slice::from_ref(&res));
        assert!(dw.is_finite() && r.is_finite(), "({r}, {dw})");
        assert!(dw.abs() < 1e-15, "split at the occasion: DW 0, got {dw}");
        // The lag-1 r over the same two pairs: x = [1, −1], y = [1, −1], r = 1.
        assert!((r - 1.0).abs() < 1e-12, "lag-1 r over the split pairs, got {r}");
        let (_, whole) = iwres_autocorrelation(std::slice::from_ref(&res));
        assert!(whole.is_finite());
        assert!((whole - 4.0 / 3.0).abs() < 1e-15, "whole subject: 4/3, got {whole}");
    }

    /// B2: the split is a function of the occasions, neither a no-op nor always on.
    /// One occasion (or none) is the whole series, bit for bit the public ungrouped
    /// [`iwres_autocorrelation`]; two occasions differ from it.
    ///
    /// Mutations that must redden this: the split made a no-op; every row its own
    /// group (no pairs, `NaN`).
    #[test]
    fn grouped_dw_is_the_ungrouped_one_on_a_single_occasion() {
        let res = make_subject(vec![1.0, 1.0, -1.0, -1.0]);
        let ungrouped = iwres_autocorrelation(std::slice::from_ref(&res));
        assert!(ungrouped.0.is_finite() && ungrouped.1.is_finite());
        for occ in [vec![1, 1, 1, 1], vec![]] {
            let label = format!("{occ:?}");
            let pop = population_with_occasions(occ);
            let got = grouped_iwres_autocorrelation(&pop, std::slice::from_ref(&res));
            assert!(got.0.is_finite() && got.1.is_finite(), "{label}: {got:?}");
            assert_eq!(got.0.to_bits(), ungrouped.0.to_bits(), "{label}: lag-1 r");
            assert_eq!(got.1.to_bits(), ungrouped.1.to_bits(), "{label}: DW");
        }
        let split = grouped_iwres_autocorrelation(
            &population_with_occasions(vec![1, 1, 2, 2]),
            std::slice::from_ref(&res),
        );
        assert!(split.1.is_finite());
        assert!(
            (split.1 - ungrouped.1).abs() > 1.0,
            "two occasions must move DW: {} vs {}",
            split.1,
            ungrouped.1
        );
    }

    /// Exit condition of #2798: white noise on the naproxen MBMA's layout (18 studies
    /// of two arms, arm lengths 2×8, 3×12, 4×10, 5×6 = 122 rows, each arm an
    /// occasion) gives the grouped, pair-normalised statistic a mean of 2 and a
    /// false-warning rate near 1% per side. Under the classic `÷ Σ e²` the same draws gave a
    /// mean of 1.70 and warned 12% of the time unsplit, 71.5% split (plan §0.3,
    /// 20 000 draws in Python; this test re-runs it on the kernel with 4 000).
    ///
    /// Realised (seed 2798, 4 000 draws, macOS arm64): mean 1.9940, P(DW < 1.5)
    /// 0.0085, P(DW > 2.5) 0.0075. Bounds: mean within 0.03 of 2 (its Monte-Carlo SE
    /// is ≈ 0.004), each tail's rate below 3% (≈ 1% ± 0.15%); the upper tail is the
    /// one the classic form never reached (0.0% on this layout).
    /// The classic split would fail both by an order of magnitude.
    #[test]
    fn grouped_dw_is_calibrated_on_white_noise_at_the_naproxen_layout() {
        use crate::dist::{Distribution, StandardNormal};
        use rand::SeedableRng;
        let mut lengths: Vec<usize> = Vec::new();
        for (len, count) in [(2usize, 8usize), (3, 12), (4, 10), (5, 6)] {
            lengths.extend(std::iter::repeat_n(len, count));
        }
        assert_eq!(lengths.len(), 36);
        assert_eq!(lengths.iter().sum::<usize>(), 122);
        // Study i holds arms 2i and 2i+1, labelled occasions 1 and 2.
        let mut subjects = Vec::new();
        for study in lengths.chunks(2) {
            let occ: Vec<u32> = study
                .iter()
                .enumerate()
                .flat_map(|(a, &len)| std::iter::repeat_n(a as u32 + 1, len))
                .collect();
            // Each arm restarts the clock, as the naproxen arms do. Without that the
            // two arms would be sequential occasions and joined (#2829), and joined
            // white noise is calibrated too: the test would pass without the split.
            let times = restarting_times(&occ);
            subjects.push(subject_at(occ, times));
        }
        let pop = population_of(subjects);
        assert!(
            pop.subjects.iter().all(|s| !occasions_run_in_time(s)),
            "every study must be split at its arms, or this no longer tests the split"
        );
        let n_series: usize = pop
            .subjects
            .iter()
            .map(|s| split_by_residual_group(&vec![0.0; s.occasions.len()], s).len())
            .sum();
        assert_eq!(n_series, 36, "one series per arm");
        let mut rng = rand::rngs::SmallRng::seed_from_u64(2798);
        let normal = StandardNormal;
        let n_draws = 4000;
        let (mut sum, mut below, mut above) = (0.0, 0usize, 0usize);
        for _ in 0..n_draws {
            let results: Vec<SubjectResult> = pop
                .subjects
                .iter()
                .map(|s| {
                    make_subject((0..s.occasions.len()).map(|_| normal.sample(&mut rng)).collect())
                })
                .collect();
            let (_, dw) = grouped_iwres_autocorrelation(&pop, &results);
            assert!(dw.is_finite(), "{dw}");
            sum += dw;
            below += usize::from(dw < 1.5);
            above += usize::from(dw > 2.5);
        }
        let mean = sum / n_draws as f64;
        let rate = below as f64 / n_draws as f64;
        let rate_hi = above as f64 / n_draws as f64;
        eprintln!(
            "white noise, naproxen layout: mean DW {mean:.4}, P(DW < 1.5) {rate:.4}, \
             P(DW > 2.5) {rate_hi:.4}"
        );
        assert!((mean - 2.0).abs() < 0.03, "mean DW {mean}");
        assert!(rate < 0.03, "P(DW < 1.5) = {rate}");
        assert!(rate_hi < 0.03, "P(DW > 2.5) = {rate_hi}");
    }

    // ── #2829: occasions that run in time are one series ───────────────────────────

    /// `(lag-1 r, DW)` of one subject's `iwres` under `occasions` at `obs_times`.
    fn grouped_at(occasions: Vec<u32>, obs_times: Vec<f64>, iwres: Vec<f64>) -> (f64, f64) {
        grouped_iwres_autocorrelation(
            &population_of(vec![subject_at(occasions, obs_times)]),
            &[make_subject(iwres)],
        )
    }

    /// T1 / T2, the straddle: the same labels `[1, 1, 2, 2]` and the same residuals
    /// `[1, 1, −1, −1]`, differing in `obs_times` alone. In time (`0, 1, 2, 3`) the
    /// occasions are one series, bit for bit the ungrouped statistic, `4/3`. With the
    /// clock restarting (`0, 1, 0, 1`) they are split, the B1 value `0`.
    ///
    /// Mutations that must redden this: `occasions_run_in_time` always `false` (the
    /// in-time arm becomes 0); always `true` (the restarting arm becomes 4/3).
    #[test]
    fn grouped_dw_joins_occasions_that_run_in_time_and_splits_parallel_ones() {
        let e = vec![1.0, 1.0, -1.0, -1.0];
        let ungrouped = iwres_autocorrelation(&[make_subject(e.clone())]);
        let in_time = grouped_at(vec![1, 1, 2, 2], vec![0.0, 1.0, 2.0, 3.0], e.clone());
        let parallel = grouped_at(vec![1, 1, 2, 2], vec![0.0, 1.0, 0.0, 1.0], e);
        assert!(in_time.1.is_finite() && parallel.1.is_finite() && ungrouped.1.is_finite());
        assert_eq!(in_time.1.to_bits(), ungrouped.1.to_bits(), "DW in time");
        assert_eq!(in_time.0.to_bits(), ungrouped.0.to_bits(), "lag-1 r in time");
        assert!((in_time.1 - 4.0 / 3.0).abs() < 1e-15, "{}", in_time.1);
        assert!(parallel.1.abs() < 1e-15, "parallel: 0, got {}", parallel.1);
        // The straddle itself: only the clock differs, and the statistic moves.
        assert!((in_time.1 - parallel.1).abs() > 1.0, "{} vs {}", in_time.1, parallel.1);
    }

    /// T3: the boundary is **strict**. Occasions `[1, 2, 2]` at times `0, 0, 1`: the
    /// second starts at the time the first ended, as a second arm starting at
    /// baseline beside a one-row arm does, so they are parallel. `e = [1, −1, −1]`
    /// split is the one flat pair, DW 0; joined it would be `(4 + 0) / (1 + 1) = 2`.
    ///
    /// Mutation that must redden this: `>` → `>=` at the label change.
    #[test]
    fn occasions_tied_in_time_at_the_boundary_are_parallel() {
        let s = subject_at(vec![1, 2, 2], vec![0.0, 0.0, 1.0]);
        assert!(!occasions_run_in_time(&s));
        let (_, dw) = grouped_at(vec![1, 2, 2], vec![0.0, 0.0, 1.0], vec![1.0, -1.0, -1.0]);
        assert!(dw.is_finite(), "{dw}");
        assert!(dw.abs() < 1e-15, "tie at the boundary splits: 0, got {dw}");
    }

    /// T4: a label that comes back is not a run in time, however the clock moves.
    /// Occasions `[1, 2, 1]` at increasing times split by key (B5): `e = [1, −1, 1]`
    /// is the series `[1, 1]` and `[−1]`, DW 0; joined it would be `8 / 2 = 4`.
    ///
    /// Mutation that must redden this: the "label seen before" check dropped.
    #[test]
    fn an_occasion_label_that_returns_is_parallel() {
        let s = subject_at(vec![1, 2, 1], vec![0.0, 1.0, 2.0]);
        assert!(!occasions_run_in_time(&s));
        let (_, dw) = grouped_at(vec![1, 2, 1], vec![0.0, 1.0, 2.0], vec![1.0, -1.0, 1.0]);
        assert!(dw.is_finite(), "{dw}");
        assert!(dw.abs() < 1e-15, "interleaved labels split by key: 0, got {dw}");
    }

    /// T5: the predicate reads the **internal** clock. An `EVID = 4` crossover with
    /// one occasion per period has `obs_times` running on across the reset while
    /// `obs_raw_times` (the `TIME` the file wrote) restarts; the periods are in
    /// time and joined, `4/3`.
    ///
    /// Mutation that must redden this: the predicate reading `obs_raw_times` (0).
    #[test]
    fn occasions_in_time_are_read_off_the_internal_clock() {
        let mut s = subject_at(vec![1, 1, 2, 2], vec![0.0, 1.0, 2.0, 3.0]);
        s.obs_raw_times = vec![0.0, 1.0, 0.0, 1.0];
        assert!(occasions_run_in_time(&s));
        let (_, dw) = grouped_iwres_autocorrelation(
            &population_of(vec![s]),
            &[make_subject(vec![1.0, 1.0, -1.0, -1.0])],
        );
        assert!(dw.is_finite(), "{dw}");
        assert!((dw - 4.0 / 3.0).abs() < 1e-15, "joined: 4/3, got {dw}");
    }

    /// Review round 1, finding 1 (#2857): the clock is read **only where the label
    /// changes**. Inside one occasion the time may tie (two endpoints or replicate
    /// samples at one time) or even fall, and the occasions still run in time.
    /// `[1, 1, 2, 2]` with `e = [1, 1, −1, −1]` is joined, `4/3`, at `0, 0, 1, 1` (a tie
    /// inside each run) and at `1, 0, 2, 3` (a fall inside the first).
    ///
    /// Mutation that must redden this: the predicate also requiring a strictly
    /// later time inside a run (both layouts split, DW 0).
    #[test]
    fn time_inside_an_occasion_may_tie_or_fall() {
        for times in [vec![0.0, 0.0, 1.0, 1.0], vec![1.0, 0.0, 2.0, 3.0]] {
            let label = format!("{times:?}");
            let s = subject_at(vec![1, 1, 2, 2], times.clone());
            assert!(occasions_run_in_time(&s), "{label}");
            let (_, dw) = grouped_at(vec![1, 1, 2, 2], times, vec![1.0, 1.0, -1.0, -1.0]);
            assert!(dw.is_finite(), "{label}: {dw}");
            assert!((dw - 4.0 / 3.0).abs() < 1e-15, "{label}: joined 4/3, got {dw}");
        }
    }

    /// Review round 1, finding 2 (#2857): the clock is read at **every** label
    /// change, not the first alone. `[1, 1, 2, 2, 3, 3]` at `0, 1, 2, 3, 0, 1`: the
    /// first boundary is in time, the second restarts, and no label comes back, so
    /// only the time at the second boundary makes the subject parallel.
    /// `e = [1, 1, −1, −1, 1, 1]` split is three flat pairs, DW 0; joined it would be
    /// `(0 + 4 + 0 + 4 + 0) / 5 = 1.6`.
    ///
    /// Mutation that must redden this: the time checked at the first label change
    /// only.
    #[test]
    fn a_later_occasion_that_restarts_the_clock_is_parallel() {
        let (occ, times) = (vec![1, 1, 2, 2, 3, 3], vec![0.0, 1.0, 2.0, 3.0, 0.0, 1.0]);
        assert!(!occasions_run_in_time(&subject_at(occ.clone(), times.clone())));
        let (_, dw) = grouped_at(occ, times, vec![1.0, 1.0, -1.0, -1.0, 1.0, 1.0]);
        assert!(dw.is_finite(), "{dw}");
        assert!(dw.abs() < 1e-15, "split at every occasion: 0, got {dw}");
    }

    /// T6: the decision is per subject. Subject A's occasions run in time and B's
    /// restart, both `[1, 1, 2, 2]`. A, `e = [1, 1, −1, −1]`, is joined: steps
    /// `0 + 4 + 0` over pair means `1 + 1 + 1`. B, `e = [1, 2, 3, 1]`, is split: pairs
    /// (1, 2) and (3, 1), steps `1 + 4` over `2.5 + 5`. DW = `9 / 10.5`.
    ///
    /// Mutations that must redden this: one decision for the population — split
    /// everyone when any subject is parallel (`5 / 9.5`), or join everyone unless all
    /// are (`10 / 17`).
    #[test]
    fn occasions_in_time_are_decided_per_subject() {
        let pop = population_of(vec![
            subject_at(vec![1, 1, 2, 2], vec![0.0, 1.0, 2.0, 3.0]),
            subject_at(vec![1, 1, 2, 2], vec![0.0, 1.0, 0.0, 1.0]),
        ]);
        let res =
            [make_subject(vec![1.0, 1.0, -1.0, -1.0]), make_subject(vec![1.0, 2.0, 3.0, 1.0])];
        let (_, dw) = grouped_iwres_autocorrelation(&pop, &res);
        assert!(dw.is_finite(), "{dw}");
        assert!((dw - 9.0 / 10.5).abs() < 1e-15, "per subject: 9/10.5, got {dw}");
    }
}

/// Residual variance `R` and its `f`-derivative `d = ∂R/∂f` for one observation,
/// dispatching on whether a custom σ-magnitude is active (`mult_row = Some`): the
/// scaled closed forms when it is, the legacy ones when it is not (`None` keeps
/// the exact `variance_at`/`dvar_df` association bit-for-bit — the `_scaled`
/// variants reassociate the `f`-dependent term by ~1 ULP). Callers apply
/// `ruv_scale` (and any FD combination) at the call site so float association is
/// unchanged. Diagonal-`R` only (`block_sigma` correlations force FD upstream).
#[inline]
pub fn residual_rd(
    es: &ErrorSpec, cmt: usize, f: f64, sigma: &[f64], mult_row: Option<&[f64]>,
) -> (f64, f64) {
    match mult_row {
        Some(m) => {
            (es.variance_at_scaled(cmt, f, sigma, &[], m), es.dvar_df_scaled(cmt, f, sigma, m))
        }
        None => (es.variance_at(cmt, f, sigma), es.dvar_df(cmt, f, sigma)),
    }
}

/// [`residual_rd`] plus the second `f`-derivative `d2 = ∂²R/∂f²`.
#[inline]
pub fn residual_rd2(
    es: &ErrorSpec, cmt: usize, f: f64, sigma: &[f64], mult_row: Option<&[f64]>,
) -> (f64, f64, f64) {
    match mult_row {
        Some(m) => (
            es.variance_at_scaled(cmt, f, sigma, &[], m),
            es.dvar_df_scaled(cmt, f, sigma, m),
            es.d2var_df2_scaled(cmt, f, sigma, m),
        ),
        None => {
            (es.variance_at(cmt, f, sigma), es.dvar_df(cmt, f, sigma), es.d2var_df2(cmt, f, sigma))
        }
    }
}

/// Does this subject's residual covariance `R` couple two different observation rows?
///
/// True when `match_partners` finds at least one cross-observation pair, i.e. a
/// `block_sigma` correlation links the sigmas of two rows in one residual block (paired
/// total/unbound assays at one time and occasion, or one explicit `L2` group). This is the
/// pairing [`compute_r_matrix_with_correlations`] and the derivative builders fill, found
/// by the same function, so the predicate cannot disagree with the `R` the objective uses.
///
/// The answer depends on the **data and the correlation structure only**, never on `f` or
/// θ: pairing is decided by the rows' residual block and by which sigma slots they occupy
/// ([`loadings_share_correlation`]), and slot presence does not depend on the prediction —
/// which is why `f = 1` stands in for it. A subject this is true for therefore keeps an
/// off-diagonal `R` at every parameter point of a fit (#1536).
pub fn has_cross_observation_residual(
    error_spec: &ErrorSpec, subject: &Subject, sigma_values: &[f64], cov: ResidualCov<'_>,
) -> bool {
    if !cov.is_dense() {
        return false;
    }
    let loadings: Vec<Vec<(usize, f64)>> = error_spec
        .obs_keys(subject)
        .iter()
        .map(|&cmt| error_spec.sigma_loadings(cmt, 1.0, sigma_values.len()))
        .collect();
    // A `correlation` line couples any two rows of one block (#1081). Value-free
    // like the `block_sigma` arm below: `ρ` does not enter, so a fit whose `ρ`
    // starts at 0 still routes the subject the way it will need at `ρ ≠ 0`. A
    // population without its residual blocks answers `true` too — its `R` is NaN.
    if cov.serial.is_some() {
        let g = &subject.obs_rgroup;
        if g.len() != loadings.len() {
            return !loadings.is_empty();
        }
        let mut seen = std::collections::HashSet::new();
        for (j, &k) in g.iter().enumerate() {
            if k != 0 && !loadings[j].is_empty() && !seen.insert(k) {
                return true;
            }
        }
    }
    !match_partners(
        &loadings,
        &subject.obs_times,
        &subject.obs_raw_times,
        &subject.occasions,
        &subject.obs_l2,
        sigma_values,
        cov.pairs,
    )
    .is_empty()
}
