//! The vector a SAEM chain moves in, and the occasion effects the predictions read.
//!
//! The chain's `z = [η, κ blocks]` holds one block per random effect drawn: per occasion, or,
//! under nested levels, per group of each level ([`crate::stats::nested_levels`]). The state
//! and the predictions hold one κ vector per occasion (per level cell), so cells of one group
//! agree. Without nested levels the two are the same numbers in the same order.

use crate::stats::stacked_layout::StackedLayout;
use crate::types::{CompiledModel, OmegaMatrix, Subject};
use ferx_model::internal::CompiledModelInternal as _;
use ferx_model::math::PortableMath;
use std::borrow::Cow;

/// The layout of a subject of a model with nested levels, `None` without them.
fn nested(model: &CompiledModel, subject: &Subject) -> Option<std::sync::Arc<StackedLayout>> {
    model.has_nested_levels().then(|| {
        StackedLayout::sens_of_cached(model, subject).expect("a fit assigns the level cells")
    })
}

/// `z` of a state: `eta` and the per-cell `kappas`.
pub(crate) fn chain_z(
    model: &CompiledModel, subject: &Subject, eta: &[f64], kappas: &[Vec<f64>],
) -> Vec<f64> {
    compact(model, subject, eta.iter().chain(kappas.iter().flatten()).copied().collect())
}

/// `z` of the stacked `[η, κ per cell]`.
pub(crate) fn compact(model: &CompiledModel, subject: &Subject, stacked: Vec<f64>) -> Vec<f64> {
    match nested(model, subject) {
        Some(lay) => lay.to_axes(&stacked).expect("one κ vector per cell"),
        None => stacked,
    }
}

/// The stacked `[η, κ per cell]` of `z`, which the predictions read.
pub(crate) fn stacked<'z>(
    model: &CompiledModel, subject: &Subject, z: &'z [f64],
) -> Cow<'z, [f64]> {
    let Some(lay) = nested(model, subject) else {
        return Cow::Borrowed(z);
    };
    let n = lay.nested().expect("nested levels");
    let mut out = z[..model.n_eta].to_vec();
    out.extend(n.expand(z).into_iter().flatten());
    Cow::Owned(out)
}

/// Write `z` into a state.
pub(crate) fn set_state(
    model: &CompiledModel, subject: &Subject, z: &[f64], eta: &mut [f64], kappas: &mut [Vec<f64>],
) {
    eta.copy_from_slice(&z[..model.n_eta]);
    let cells = stacked(model, subject, z);
    for (kap, v) in kappas.iter_mut().zip(cells[model.n_eta..].chunks(model.n_kappa.max(1))) {
        kap.copy_from_slice(v);
    }
}

/// The κ blocks of a `z` of length `len`: each one's κs (model order) and first index.
pub(crate) fn kappa_blocks(
    model: &CompiledModel, subject: &Subject, len: usize,
) -> Vec<(Vec<usize>, usize)> {
    match nested(model, subject) {
        Some(lay) => lay.kappa_blocks(),
        None => (model.n_eta..len)
            .step_by(model.n_kappa.max(1))
            .map(|at| ((0..model.n_kappa).collect(), at))
            .collect(),
    }
}

/// The prior of a block of the κs `ks`: Ω_iov itself where they are all of them, else its rows
/// and columns (no `block_kappa` spans two levels, so these invert on their own).
pub(crate) struct BlockPrior<'a> {
    pub(crate) inv: Cow<'a, nalgebra::DMatrix<f64>>,
    pub(crate) log_det: f64,
}

pub(crate) fn block_prior<'a>(iov: &'a OmegaMatrix, ks: &[usize]) -> BlockPrior<'a> {
    if ks.len() == iov.matrix.nrows() {
        return BlockPrior { inv: Cow::Borrowed(&iov.inv), log_det: iov.log_det };
    }
    BlockPrior {
        inv: Cow::Owned(iov.inv.select_rows(ks).select_columns(ks)),
        log_det: ks.iter().map(|&k| 2.0 * iov.chol[(k, k)].pln()).sum(),
    }
}
