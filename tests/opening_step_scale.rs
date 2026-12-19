//! #3153 — the opening step's objective scale.
//!
//! SLSQP and L-BFGS start from `H = I`, so the opening step is `−∇f`; the cap that keeps it
//! inside the box (`outer_optimizer::cap_factor`) divides the first gradient by a scalar `c`
//! (5.1e5 on the issue's data). When only the gradient was divided, NLopt's first line
//! search and first secant pair compared a raw objective with a `c`-times-smaller slope. On a
//! one-state turnover model with no random effects, L-BFGS's first pair came out with
//! `sᵀy < 0`, Luksan's PLIS restarted on the *raw* gradient, and the step ran to the first
//! bound: `TH_KIN` on its 1e-10 guard, `TH_KOUT` ×1400, `TH_SD` ×18000, and the fit ended
//! 1887 OFV above its optimum reporting `Converged: YES`. SLSQP, capped on every evaluation,
//! ended at a degenerate point at 8192.7 reported plain `CONVERGED`.
//!
//! Both optimizers now minimise `f / c` with gradient `∇f / c` for the first leg, so the
//! first step is the same and every later pair is consistent.
//!
//! The fixture (`tests/fixtures/turnover_collapse/`) is the issue's generator at 40 subjects,
//! seed 4: on it `main` ended at 98.13 with L-BFGS (`TH_KIN` on the guard) and at 581.86 with
//! SLSQP, both reported converged, and `trust_region` and `bobyqa` reach −30.7341. The per-PR
//! tests stop after four outer iterations, where `main` is already off the optimum (OFV 58.5
//! with `TH_KIN` 0.0036 under L-BFGS; 581.9 with `TH_KIN` 0 under SLSQP) and the fix is not
//! (−28.4 / −27.4, `TH_KIN` 0.021 against 0.0195 true). The convergence checks are Tier 3.
//! Numbers measured on Linux x86_64.

use ferx_core::types::{EstimationMethod, FitOptions, Optimizer};

/// The optimum `trust_region`, `bobyqa` and both optimizers below reach.
const OPTIMUM: f64 = -30.7341;
/// The internal log-packing guard a collapsed θ sits on.
const GUARD: f64 = 1e-10;

fn fit_with(optimizer: Optimizer, outer_maxiter: usize) -> ferx_core::FitResult {
    let p = ferx_core::prepare_run(
        "tests/fixtures/turnover_collapse/turnover.ferx",
        Some("tests/fixtures/turnover_collapse/turnover.csv"),
    )
    .expect("the turnover fixture loads");
    let options = FitOptions {
        method: EstimationMethod::FoceI,
        optimizer,
        outer_maxiter,
        run_covariance_step: false,
        threads: Some(1),
        verbose: false,
        ..p.parsed.fit_options.clone()
    };
    ferx_core::fit(&p.parsed.model, &p.population, &p.init_params, &options)
        .expect("the turnover fit returns a result")
}

/// After four outer iterations the fit is descending towards the optimum, not collapsing:
/// `TH_KIN` (θ 0) stays off its guard and below `max_kin`, and the objective is below
/// `max_ofv`, which neither `main` fit reached at this budget (`main`: 58.5 / 581.9).
fn assert_not_collapsing(optimizer: Optimizer, max_kin: f64, max_ofv: f64) {
    let r = fit_with(optimizer, 4);
    assert!(
        r.theta[0] > 0.01 && r.theta[0] < max_kin && r.ofv < max_ofv,
        "{optimizer:?}: θ_KIN {} and OFV {} after four iterations (main: ≤ 0.0036 and ≥ 58); θ = {:?}",
        r.theta[0],
        r.ofv,
        r.theta
    );
}

fn assert_converges_to_the_optimum(optimizer: Optimizer) {
    let r = fit_with(optimizer, 20);
    // Realised |Δ| 1e-5 or below on Linux x86_64 under both; `main` ended at 98.13 and 581.86.
    assert!(
        (r.ofv - OPTIMUM).abs() < 1e-3,
        "{optimizer:?}: expected the optimum {OPTIMUM}, got {} (θ = {:?})",
        r.ofv,
        r.theta
    );
    // No θ on its guard, which is where the collapsed fits sat (KIN = KOUT = 1e-10).
    assert!(
        r.theta.iter().all(|&t| t > 1e3 * GUARD),
        "{optimizer:?}: a θ on the guard: {:?}",
        r.theta
    );
    assert!(r.converged, "{optimizer:?}: {:?}", r.warnings);
}

/// L-BFGS, the default path.
#[test]
fn the_default_lbfgs_descends_from_the_turnover_start_instead_of_collapsing_onto_the_guard() {
    assert_not_collapsing(Optimizer::NloptLbfgs, 0.04, 0.0);
}

/// SLSQP, which `main` capped on every evaluation.
#[test]
fn slsqp_descends_from_the_turnover_start_instead_of_collapsing() {
    // `optimizer = slsqp` under `auto` scaling steps in the curvature-scaled coordinates
    // (#2975), so its fourth iterate is a different point on the way down than the
    // magnitude-scaled one the bound above was measured on: θ_KIN 0.080 at OFV 56.7 (Linux
    // may differ slightly) against `main`'s collapsed 0 / 581.9. It is still far from the guard and
    // below `main`'s collapsed objective, and `slsqp_reaches_the_turnover_optimum` pins that it
    // arrives at the optimum within twenty.
    assert_not_collapsing(Optimizer::Slsqp, 0.2, 100.0);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn the_default_lbfgs_reaches_the_turnover_optimum() {
    assert_converges_to_the_optimum(Optimizer::NloptLbfgs);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn slsqp_reaches_the_turnover_optimum() {
    assert_converges_to_the_optimum(Optimizer::Slsqp);
}

// ---- #2976: the first probe, on the turnover fixture and a PD indirect-response analogue ----
//
// A collaborator's PD turnover ODE model (FOCEI, 1-cpt PK + indirect response) ended 0.075 OFV
// above its reference at the default ODE tolerance and 0.302 above at 1e-9 / 1e-12, "converged"
// at a wrong stationary point, and put the cause in L-BFGS's first line-search probe, which stepped
// 1e3-1e4x in log-packed coordinates. The model is not available; `tests/fixtures/pd_turnover/`
// is the nearest analogue (generator beside it), and on it every optimizer ends at one optimum,
// so what discriminates is the opening move, read from the optimizer trace: row 1 is the start,
// row 2 the next point evaluated. Measured on Linux x86_64 (largest factor any value moved by,
// and the change of the objective, start to row 2; `main` is the commit before #2976):
//
// | fixture     | `main` L-BFGS | this branch, L-BFGS |
// |-------------|---------------|---------------------|
// | turnover    | 12.05x, +59202 | 1.01x, -78          |
// | pd_turnover | 12.16x, -16875 | 1.01x, -1123        |

/// The largest factor any traced value moved by, and the objective's change, from the trace's
/// first row to its second.
fn opening_move(trace_path: &str) -> (f64, f64) {
    let text = std::fs::read_to_string(trace_path).expect("the trace is written");
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().expect("a header").split(',').collect();
    let rows: Vec<Vec<f64>> = lines
        .take(2)
        .map(|l| l.split(',').map(|v| v.parse::<f64>().unwrap_or(f64::NAN)).collect())
        .collect();
    assert_eq!(rows.len(), 2, "the trace has a start row and a next point");
    let ofv = header.iter().position(|h| *h == "ofv").expect("an ofv column");
    let mut factor = 1.0_f64;
    for (c, name) in header.iter().enumerate().filter(|(_, n)| n.starts_with("val:")) {
        let (a, b) = (rows[0][c].abs(), rows[1][c].abs());
        assert!(a.is_finite() && b.is_finite(), "{name}: {a} -> {b}");
        if a > 0.0 && b > 0.0 {
            // nan-ok: a and b asserted finite above
            factor = factor.max(a / b).max(b / a);
        }
    }
    (factor, rows[1][ofv] - rows[0][ofv])
}

fn first_probe(ferx: &str, csv: &str, optimizer: Optimizer, outer_maxiter: usize) -> (f64, f64) {
    let p = ferx_core::prepare_run(ferx, Some(csv)).expect("the fixture loads");
    let options = FitOptions {
        method: EstimationMethod::FoceI,
        optimizer,
        outer_maxiter,
        run_covariance_step: false,
        optimizer_trace: true,
        threads: Some(1),
        verbose: false,
        ..p.parsed.fit_options.clone()
    };
    let r = ferx_core::fit(&p.parsed.model, &p.population, &p.init_params, &options)
        .expect("the fit returns a result");
    opening_move(r.trace_path.as_deref().expect("optimizer_trace writes a trace"))
}

const TURNOVER: (&str, &str) = (
    "tests/fixtures/turnover_collapse/turnover.ferx",
    "tests/fixtures/turnover_collapse/turnover.csv",
);
const PD_TURNOVER: (&str, &str) =
    ("tests/fixtures/pd_turnover/pd_turnover.ferx", "tests/fixtures/pd_turnover/pd_turnover.csv");

/// L-BFGS's opening move stays within a factor of 3 of the start: curvature scaling (#2975)
/// divides each packed coordinate by `1/sqrt|d2 OFV/dx2|`, so the identity-Hessian first step is
/// the diagonal Newton step. Under the magnitude rules it was 12x, and on the turnover fixture it
/// raised the objective by 59202. `parameter_scaling = abs` (the old rule) reddens it. Per-PR on
/// the one-state fixture (0.2 s in release); the PD analogue's copy is below.
fn assert_first_lbfgs_probe_stays_near_the_start((ferx, csv): (&str, &str), name: &str) {
    let (factor, d_ofv) = first_probe(ferx, csv, Optimizer::NloptLbfgs, 1);
    assert!(factor < 3.0, "{name}: the first probe moved a value {factor}x (measured 1.01x)");
    assert!(d_ofv < 0.0, "{name}: the first probe raised the objective by {d_ofv}");
}

#[test]
fn the_first_lbfgs_probe_stays_near_the_start_on_the_turnover_fixture() {
    assert_first_lbfgs_probe_stays_near_the_start(TURNOVER, "turnover");
}

/// The PD analogue's copy: an ODE with four random effects, about two minutes in a debug build.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn the_first_lbfgs_probe_stays_near_the_start_on_the_pd_turnover_analogue() {
    assert_first_lbfgs_probe_stays_near_the_start(PD_TURNOVER, "pd_turnover");
}

/// The trust region's second iterate is bounded by its radius on the turnover fixture
/// (measured 1.55x, objective -1586). Not asserted on the PD analogue: its first step moves the
/// additive PD σ 59x (1.0 → 58.7) because the start leaves a residual that large, a move that
/// takes the objective down by 16354.
#[test]
fn the_trust_regions_opening_step_is_bounded_on_the_turnover_fixture() {
    let (factor, d_ofv) = first_probe(TURNOVER.0, TURNOVER.1, Optimizer::TrustRegion, 2);
    assert!(factor < 4.0, "turnover: the opening step moved a value {factor}x");
    assert!(d_ofv < 0.0, "turnover: the opening step raised the objective by {d_ofv}");
}

/// Tier 3: on the PD analogue `auto` (the trust region), `trust_region` and `nlopt_lbfgs`
/// all end at one optimum, at the default ODE tolerance and at 1e-9 / 1e-12 (the matched
/// tolerances of the collaborator's report), converged and without a stationarity warning.
/// Measured on Linux x86_64: OFV 254.6264 at the default tolerance and 254.6271 at the tight
/// one under all three.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn every_optimizer_reaches_one_optimum_on_the_pd_turnover_analogue() {
    for (reltol, abstol, optimum) in [(None, None, 254.6264), (Some(1e-9), Some(1e-12), 254.6271)] {
        for optimizer in [Optimizer::Auto, Optimizer::TrustRegion, Optimizer::NloptLbfgs] {
            let p = ferx_core::prepare_run(PD_TURNOVER.0, Some(PD_TURNOVER.1))
                .expect("the fixture loads");
            let mut options = FitOptions {
                method: EstimationMethod::FoceI,
                optimizer,
                run_covariance_step: false,
                threads: Some(1),
                verbose: false,
                ..p.parsed.fit_options.clone()
            };
            if let (Some(r), Some(a)) = (reltol, abstol) {
                options.ode_reltol = r;
                options.ode_abstol = a;
            }
            let r = ferx_core::fit(&p.parsed.model, &p.population, &p.init_params, &options)
                .expect("the fit returns a result");
            assert!(
                (r.ofv - optimum).abs() < 2e-3 && r.converged,
                "{optimizer:?} at ode_reltol {reltol:?}: OFV {} (expected {optimum}), converged {}, warnings {:?}",
                r.ofv,
                r.converged,
                r.warnings
            );
            assert!(
                !r.warnings.iter().any(|w| w.contains("W_NON_STATIONARY_OPTIMUM")),
                "{optimizer:?}: {:?}",
                r.warnings
            );
        }
    }
}
