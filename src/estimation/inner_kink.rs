//! Inner searches on a **non-smooth** individual objective (#3159).
//!
//! A prediction clipped at a threshold (`y = if (x − TH < 0) 0 else x − TH`) puts a kink in the
//! individual objective wherever a record crosses it. Two things go wrong there, and each has
//! its own remedy here. The kicks are behind `[fit_options] inner_kick` ([`kicks_allowed`]: by
//! default on a flagged model, #3219); the escape also runs by default where the parser found a
//! kink on the prediction path ([`kink_escape_allowed`]: a smooth ODE objective can stall at a
//! large gradient too, where the escape's moves made a BOBYQA fit non-smooth):
//!
//! * **A stall at a kink** ([`stall_escape`]). BFGS arrives on the kink's valley floor, where the
//!   gradient is large and points *across* the valley, every step along it raises the objective
//!   by more than the descent along the valley gains, and the objective-stall stop certifies the
//!   point at ‖g‖ ≈ 10. A large gradient is not what is wrong: the *true* minimum of such an
//!   objective is itself a kink minimum, certified at a large gradient. The right test is
//!   Clarke stationarity, `0 ∈ conv{∇f near x}` (gradient sampling, Burke–Lewis–Overton): when it
//!   holds the point is a minimum; when it does not, the hull's minimum-norm element is a descent
//!   direction along the valley.
//! * **A second mode** ([`kick_restarts`]). A clipped record that crosses the threshold
//!   between two points makes a second local minimum a barrier away from the first, close to it
//!   in distance (0.01) and not reachable by any descent from the incumbent. A descent from a
//!   small kick of each coordinate reaches it.

use crate::types::{CompiledModel, InnerKick, Subject};

/// The gradient norm above which a stall is examined. The objective-stall stop's noise floor on
/// a smooth ODE objective is at most about 6e-3 (measured on a 40-subject fit); a kink's is
/// 5 and up, so nothing below this, which is every smooth objective, pays for a check.
pub(super) const STALL_GNORM: f64 = 1.0;
/// The radius of the gradient samples around a stalled point.
const SAMPLE_RADIUS: f64 = 1e-5;
/// The most escapes one inner solve attempts, so a pathological objective cannot spin.
pub(super) const MAX_STALL_ESCAPES: usize = 25;
/// Doublings of the first step along the descent direction: the longest step is
/// `SAMPLE_RADIUS · 2^17` ≈ 1.3 in η, a few prior SDs, so an escape cannot adopt a far-off point
/// that is not a local descent (#3159 review).
const MAX_DOUBLINGS: usize = 17;
/// A hull element this small contains zero for this purpose: the point is stationary.
const HULL_STATIONARY: f64 = 1e-6;
/// A neighbour lower than a point on a kink by more than this, relative to `1 + |f|`, means a
/// maximum or saddle on the kink, or the edge of a drop ([`onto_kink`]). A slope left along the
/// kink is for the walk to find.
const KINK_FTOL: f64 = 1e-8;
/// Halvings of the bracket around a kink: from `2·SAMPLE_RADIUS` to 2e-11 ([`onto_kink`]).
const KINK_HALVINGS: usize = 20;
/// How much of the gradient's change over the first bracket the last one still holds on a kink.
/// A smooth change shrinks to 1e-6 of it; two equal kinks inside the bracket leave a half.
const KINK_KEEPS: f64 = 0.1;
/// The kick of a restart, in prior standard deviations. 0.25 is the smallest radius that found
/// every second mode on the benchmark's clipped model; 0.5 and 1.0 found the same ones.
const KICK_FRAC: f64 = 0.25;
/// A coordinate whose prior SD is below this carries no information (a `0 FIX` placeholder).
const KICK_MIN_SD: f64 = 1e-3;
/// The most coordinates one subject's kicks visit (two descents each), the widest priors first,
/// so a model with many occasions cannot make a solve cost a descent per coordinate pair.
const MAX_KICK_COORDS: usize = 16;
/// The iterations of one kick's descent. A descent that reaches a lower mode does so within a
/// handful (12 found every second mode on the fixture; 6 missed one by 2e-4, 3 missed two),
/// and one that has not got there by then is not worth finishing.
pub(super) const KICK_MAX_ITER: usize = 12;

/// Whether `inner_kick` asks for the kicks, the stall escape and the kink-aware steps on every
/// model, flagged or not: `true` only. The one reading of it the escape and #3282's verified
/// step make, so `auto` cannot widen them on any site (#3219).
pub(super) fn everywhere(kick: InnerKick) -> bool {
    kick == InnerKick::Always
}

/// Whether an inner solve runs [`kick_restarts`] (#3219): `true` always, `false` never, `auto`
/// where the stall escape runs by default ([`kink_escape_allowed`] without `inner_kick`: an
/// analytic inner gradient on a model with a flagged kink), except in a settlement re-score
/// (`settling`). That check re-scores fixed EBEs at a tighter tolerance; it measures
/// tolerance sensitivity, not multimodality, and its passes start from the kicked modes. The
/// one gate both primary solves (`find_ebe_solve`, `find_ebe_iov_seeded`) read.
pub(super) fn kicks_allowed(
    model: &CompiledModel, analytic: bool, kick: InnerKick, settling: bool,
) -> bool {
    match kick {
        InnerKick::Always => true,
        InnerKick::Never => false,
        InnerKick::Auto => !settling && kink_escape_allowed(model, analytic, false),
    }
}

/// Whether an inner solve may run [`stall_escape`] (#3210): on an analytic inner gradient
/// (`analytic`), where the model has a kink on its prediction path
/// ([`CompiledModel::prediction_has_kink`]) or `inner_kick` (`kick`) asks for it everywhere. The
/// one gate both primary solves (`find_ebe_solve`, `find_ebe_iov_seeded`) read.
pub(super) fn kink_escape_allowed(model: &CompiledModel, analytic: bool, kick: bool) -> bool {
    analytic && kink_suspected(model, kick)
}

/// Whether the inner objective may be kinked, so that a gradient that halves is not evidence of
/// progress toward the minimum: a flagged kink on the prediction path, or `inner_kick` asking
/// for every model to be treated as one. Read on its own by the gradient-verified ODE step
/// (#3282), whatever the gradient route: an IOV subject with correlated residual rows takes the
/// kernel's exact gradient outside the analytic route [`kink_escape_allowed`] reads, so it
/// gets no escape but must not take verified steps across a kink either.
///
/// Why off where the escape runs (#3282, CI): the escape runs from the stall stop, which
/// verified steps carry the solve past. Measured on Linux on the clipped readout of
/// `tests/inner_kink_nonsmooth.rs`: with the steps on there, its one-iteration kicked fit
/// ended at −4831.005 instead of −4835.241, above the unkicked one.
pub(super) fn kink_suspected(model: &CompiledModel, kick: bool) -> bool {
    kick || model.prediction_has_kink
}

/// Whether the individual objective of `subject` can have a kink: a random effect moves a dose
/// time across an observation, or the model is flagged ([`kink_suspected`]). Test 4 of
/// `FallbackCertifier` runs only there.
pub(super) fn may_kink(model: &CompiledModel, subject: &Subject, kick: InnerKick) -> bool {
    model.random_effect_moves_a_dose_time(subject) || kink_suspected(model, everywhere(kick))
}

/// The minimum-norm point of the convex hull of `gs` (Frank–Wolfe with an exact line search).
pub(super) fn min_norm_hull(gs: &[Vec<f64>]) -> Vec<f64> {
    let n = gs[0].len();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut v = gs[0].clone();
    for _ in 0..500 {
        let (mut best, mut best_dot) = (0, f64::INFINITY);
        for (i, g) in gs.iter().enumerate() {
            let d = dot(g, &v);
            if d < best_dot {
                (best, best_dot) = (i, d);
            }
        }
        let vv = dot(&v, &v);
        if best_dot >= vv - 1e-14 * (1.0 + vv) {
            break;
        }
        let diff: Vec<f64> = (0..n).map(|k| gs[best][k] - v[k]).collect();
        let dd = dot(&diff, &diff);
        if dd <= 0.0 {
            break;
        }
        let t = (-dot(&v, &diff) / dd).clamp(0.0, 1.0);
        for k in 0..n {
            v[k] += t * diff[k];
        }
    }
    v
}

/// Where a stall escape moved the search: the new point, its objective and its gradient.
pub(super) struct StallEscape {
    pub(super) x: Vec<f64>,
    pub(super) f: f64,
    pub(super) g: Vec<f64>,
}

/// What [`stall_escape`] made of a stall.
pub(super) enum Stall {
    /// A small gradient at `x`, a Clarke-stationary point, or one with no lower point along the
    /// hull's descent direction: certified as before.
    Clean,
    /// A lower point along the hull's descent direction.
    Escape(StallEscape),
    /// The check did not decide: it declined on a small `g_prev` without reading ∇f(x), or
    /// non-finite gradient samples or objective values stopped it. Certified; the caller reads
    /// ∇f(x) itself and flags a large one in `W_EBE_NOT_STATIONARY` (#3205).
    Unchecked,
}

/// The search stalled at `x` (objective `f0`), stepping from a point whose raw gradient was
/// `g_prev`. [`Stall::Clean`] when the gradient at `x` is below [`STALL_GNORM`], `x` is
/// stationary in Clarke's sense, or no lower point was found; [`Stall::Unchecked`] when it
/// declined on `g_prev` or a non-finite sample or objective stopped the check; otherwise a lower
/// point reached along the descent direction of the gradients sampled `±SAMPLE_RADIUS` along each
/// axis, from which the caller restarts its metric.
///
/// `‖g_prev‖ < STALL_GNORM` declines without a gradient evaluation, so a stall on a smooth
/// objective costs no gradient here; the caller's own check reuses the line search's gradient at
/// `x` where it has one. The gate itself is the stalled point's own raw ‖∇f(x)‖, the quantity
/// `STALL_GNORM` was calibrated on (#3159 review).
pub(super) fn stall_escape(
    obj: &dyn Fn(&[f64]) -> f64, grad: &dyn Fn(&[f64]) -> Vec<f64>, x: &[f64], f0: f64,
    g_prev: &[f64],
) -> Stall {
    if !(l2(g_prev) >= STALL_GNORM) {
        return Stall::Unchecked;
    }
    let g0 = grad(x);
    if !(l2(&g0) >= STALL_GNORM) {
        return Stall::Clean;
    }
    let Some(Around { hull, .. }) = gradients_around(grad, x, g0) else {
        return Stall::Unchecked;
    };
    if l2(&hull) < HULL_STATIONARY {
        return Stall::Clean;
    }
    match descend_hull(obj, x, f0, &hull) {
        // No lower point along the descent direction: at the objective's resolution, a minimum,
        // unless a non-finite value stopped the walk.
        Err(blocked) => {
            if blocked {
                Stall::Unchecked
            } else {
                Stall::Clean
            }
        }
        Ok((p, f)) => {
            let g = grad(&p);
            Stall::Escape(StallEscape { x: p, f, g })
        }
    }
}

/// The gradients at a point and `±SAMPLE_RADIUS` along each axis.
struct Around {
    /// The minimum-norm element of their convex hull.
    hull: Vec<f64>,
    /// The axis whose two samples differ most.
    axis: usize,
}

/// `g0 = ∇f(x)` and the gradients around it; `None` where one is not finite.
fn gradients_around(grad: &dyn Fn(&[f64]) -> Vec<f64>, x: &[f64], g0: Vec<f64>) -> Option<Around> {
    let mut gs = vec![g0];
    for k in 0..x.len() {
        for sgn in [1.0, -1.0] {
            let mut p = x.to_vec();
            p[k] += sgn * SAMPLE_RADIUS;
            gs.push(grad(&p));
        }
    }
    if gs.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let across = |k: usize| distance(&gs[2 * k + 1], &gs[2 * k + 2]);
    Some(Around {
        hull: min_norm_hull(&gs),
        axis: (0..x.len()).max_by(|&a, &b| across(a).total_cmp(&across(b)))?,
    })
}

/// The lowest point on a doubling walk from `x` against `hull`, and its objective; `Err` where
/// none is lower than `f0`, with whether a non-finite value stopped the walk.
fn descend_hull(
    obj: &dyn Fn(&[f64]) -> f64, x: &[f64], f0: f64, hull: &[f64],
) -> Result<(Vec<f64>, f64), bool> {
    let (n, norm) = (x.len(), l2(hull));
    let lower = |f: f64| f < f0 - 1e-9 * (1.0 + f0.abs());
    let at = |t: f64| -> Vec<f64> { (0..n).map(|k| x[k] - t * hull[k]).collect() };
    let (mut best_t, mut best_f, mut blocked) = (0.0, f0, false);
    let mut t = SAMPLE_RADIUS / norm;
    for _ in 0..MAX_DOUBLINGS {
        let f = obj(&at(t));
        if !f.is_finite() {
            blocked = true;
            break;
        }
        if lower(f) && f < best_f {
            (best_t, best_f) = (t, f);
        } else if best_t > 0.0 {
            break;
        }
        t *= 2.0;
    }
    if best_t == 0.0 {
        return Err(blocked);
    }
    Ok((at(best_t), best_f))
}

/// The minimum **on a kink** of `obj` that a search ended at or just short of, which a gradient
/// or Newton test often cannot certify (#3774): where a sample time meets the end of an
/// estimated infusion, say, and the slope in the duration jumps from one sign to the other.
/// Walks down from `x` against the hull's descent direction, first to the kink and then along
/// it. Every step starts on the kink: one from beside it crosses the kink, and the walk creeps.
/// Accepted where the walk finds nothing lower and no neighbour is.
///
/// Refused though a minimum: on a sharply curved kink, or a crossing of two, the walk can run
/// out of steps; and a smooth coordinate so stiff that its gradient changes by more than the
/// kink's jump within [`SAMPLE_RADIUS`] hides the kink.
pub(super) fn kink_minimum(
    obj: &dyn Fn(&[f64]) -> f64, grad: &dyn Fn(&[f64]) -> Vec<f64>, x: &[f64],
) -> Option<Vec<f64>> {
    let mut x = x.to_vec();
    for _ in 0..MAX_STALL_ESCAPES {
        let Around { mut hull, axis } = gradients_around(grad, &x, grad(&x))?;
        let mut lowest = false;
        if let Some(kink) = onto_kink(obj, grad, &x, axis) {
            (x, hull, lowest) = (kink.at, min_norm_hull(&kink.sides), kink.lowest);
        }
        let lower = (l2(&hull) >= HULL_STATIONARY)
            .then(|| descend_hull(obj, &x, obj(&x), &hull).ok())
            .flatten();
        match lower {
            Some((p, _)) => x = p,
            None => return lowest.then_some(x),
        }
    }
    None
}

/// A point on a kink.
struct OnKink {
    at: Vec<f64>,
    /// The gradients on its two sides.
    sides: [Vec<f64>; 2],
    /// No point at `±SAMPLE_RADIUS` along an axis is lower.
    lowest: bool,
}

/// The point on the kink that lies within [`SAMPLE_RADIUS`] of `x` along `axis`. The bracket is
/// halved toward the larger change of the gradient; `None` where the change shrinks with it, as
/// around a smooth mode or saddle, which are for the other tests to judge. A saddle that is
/// smooth along the kink reads as a minimum on its ridge, where the slope along the kink is zero.
fn onto_kink(
    obj: &dyn Fn(&[f64]) -> f64, grad: &dyn Fn(&[f64]) -> Vec<f64>, x: &[f64], axis: usize,
) -> Option<OnKink> {
    let moved = |from: &[f64], k: usize, t: f64| {
        let mut p = from.to_vec();
        p[k] += t;
        p
    };
    let side = |t: f64| (t, grad(&moved(x, axis, t)));
    let (mut lo, mut hi) = (side(-SAMPLE_RADIUS), side(SAMPLE_RADIUS));
    let jump = distance(&lo.1, &hi.1);
    for _ in 0..KINK_HALVINGS {
        let mid = side(0.5 * (lo.0 + hi.0));
        if distance(&lo.1, &mid.1) > distance(&mid.1, &hi.1) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    if !(distance(&lo.1, &hi.1) > KINK_KEEPS * jump) {
        return None;
    }
    let (f, at) = [0.0, lo.0, hi.0]
        .map(|t| moved(x, axis, t))
        .into_iter()
        .map(|p| (obj(&p), p))
        .min_by(|a, b| a.0.total_cmp(&b.0))?;
    let floor = f - KINK_FTOL * (1.0 + f.abs());
    let lowest = (0..x.len())
        .all(|k| [SAMPLE_RADIUS, -SAMPLE_RADIUS].iter().all(|&t| obj(&moved(&at, k, t)) >= floor));
    Some(OnKink { at, sides: [lo.1, hi.1], lowest })
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    l2(&a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>())
}

fn l2(v: &[f64]) -> f64 {
    v.iter().map(|c| c * c).sum::<f64>().sqrt()
}

/// Restarts from a kick of each informative coordinate of the incumbent `x` (objective `nll`)
/// by `±KICK_FRAC` prior SDs, `probe`ing each with a short, capped descent (cheap: this runs
/// up to `2 · MAX_KICK_COORDS` times) and walking on from whichever drops the objective by more
/// than `1e-9`. At most [`MAX_KICK_COORDS`] coordinates are visited, the widest priors first.
///
/// `None` when no kick ever dropped the objective — the common case, and the only one that
/// costs nothing beyond the probes. Otherwise the walk's end point is handed to `finish`, an
/// **uncapped** re-descend to the search's own tolerance (#3159 review): `probe`'s
/// [`KICK_MAX_ITER`] cap can stop short of a converged mode, which would otherwise report the
/// adopted EBE `unconverged` and take its `H` off a point whose gradient has not settled, and a
/// candidate still short of full convergence is closer to the incumbent's own basin, where the
/// `1e-9` test is more exposed to the same non-move noise the guarded multi-start's distance
/// gate exists for. The final decision compares `finish`'s fully-converged objective against
/// `nll`, not `probe`'s: `None` when that comparison no longer clears `1e-9` either.
///
/// `E` is whatever `finish` reports about how its search ended — the `EbeResult::converged` /
/// `H` / `used_fallback` the caller reports are read off that call alone.
pub(super) fn kick_restarts<E>(
    x: &[f64], nll: f64, sds: &[f64], obj: &dyn Fn(&[f64]) -> f64,
    mut probe: impl FnMut(&mut Vec<f64>), mut finish: impl FnMut(&mut Vec<f64>) -> E,
) -> Option<(Vec<f64>, f64, E)> {
    let mut best: Option<(Vec<f64>, f64)> = None;
    let mut coords: Vec<(usize, f64)> =
        sds.iter().copied().enumerate().filter(|&(_, sd)| sd >= KICK_MIN_SD).collect();
    coords.sort_by(|a, b| b.1.total_cmp(&a.1));
    coords.truncate(MAX_KICK_COORDS);
    for (j, sd) in coords {
        for sgn in [1.0, -1.0] {
            let (from, f_from) = best.as_ref().map_or((x, nll), |(p, f)| (p.as_slice(), *f));
            let mut cand = from.to_vec();
            cand[j] += sgn * KICK_FRAC * sd;
            probe(&mut cand);
            if cand.iter().all(|v| v.is_finite()) {
                let f = obj(&cand);
                if f + 1e-9 < f_from {
                    best = Some((cand, f));
                }
            }
        }
    }
    let (mut p, _) = best?;
    let exit = finish(&mut p);
    let f = p.iter().all(|v| v.is_finite()).then(|| obj(&p))?;
    (f + 1e-9 < nll).then_some((p, f, exit))
}
