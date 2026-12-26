//! #1565 — a fit must not report `converged` at parameters it optimized under trapped EBEs.
//!
//! Every evaluation of the outer loop warm-starts the inner loop from the incumbent's
//! EBEs (#1297). When some subjects enter a secondary individual mode early — at the
//! poor initial estimates — that start carries them there for the whole trajectory, and
//! the optimizer minimises a surrogate lying *above* the FOCE(I) objective. The final cold
//! re-solve (#751 / #833) finds the lower modes, but before #1565 its consistency check
//! was one-sided: a cold objective materially *better* than best-seen passed as
//! "consistent", and the fit reported `converged = true` at the surrogate's optimum.
//!
//! The fixture is the #1564 benchmark kit's Michaelis–Menten ODE model, from its own
//! perturbed initial estimates (`tests/fixtures/mm_basin_shift/`). On the full
//! 200-subject dataset `main` reported OFV 784.33 converged; the optimum is 775.39
//! (8.94 lower, with materially different θ). NONMEM 7.6 FOCEI agrees on both numbers
//! when its inner search is given enough starts (`MCETA = 200`): 784.349 at the
//! reported point and 775.414 at the optimum, a gap of 8.935 against ferx's 8.938.
//! Without `MCETA`, NONMEM's own cold η search lands subject 54 in the higher mode at the
//! optimum (+13.78 there, every other subject within 0.012 of ferx), and its estimation
//! from these starts stops with rounding errors at 814.84. The control streams are in
//! `tests/nonmem/mm_basin_shift_*.ctl`.
//!
//! The two Tier-2 tests use a 10-subject subset on which the same trap reproduces in a
//! few seconds. Every number below was measured on Linux x86_64.
//!
//! **The subset changed with #1527.** The original one — subjects 1–5 plus the five the
//! issue names as trapped — trapped only because the inner loop's Nelder–Mead fallback
//! certified two of its EBEs as converged at gradient norms of 57.8 and 19.0 early in the
//! fit, and the warm start carried them. With that fallback certified on stationarity the
//! same fit goes straight to its optimum (−148.6795) and never traps, so it can no longer
//! exercise the restart. Subjects 5, 20, 40, 74, 83, 106, 159, 167, 175 and 199 (one of
//! 3 traps in 60 random 10-subject draws from `mm_n200.csv`) trap on a genuine secondary
//! mode instead. The trapped leg and both tests' warnings are identical before and after
//! #1527 to every digit quoted below; the restarted leg ends at −79.1679 with #1527 and at
//! −79.1691 without it.
//!
//! **And again with #2093.** Since a curvature-free inner first step is bounded and fallback
//! EBEs meet `inner_tol`, that subset goes straight to its optimum (−79.1679) and never traps.
//! Subjects 5, 9, 49, 69, 106, 115, 130, 142, 156 and 174 — the one trap in 60 seeded
//! 10-subject draws from `mm_n200.csv` (`random.Random(1565)`) — do: a genuine secondary mode,
//! caught by the mid-leg basin probe at the trapped leg's 33rd evaluation.
//!
//! **And again with #2441.** With the absolute `1e-12` residual-variance floor gone, the #2093
//! subset no longer traps on either platform — no row sits on the floor at the initial
//! estimates, so it is a search-path effect, not a change to the trap the gate exists for.
//! The current subset is subjects 7, 52, 59, 75, 86, 126, 129, 175, 176 and 193: draw 32 of
//! 80 seeded 10-subject draws from `mm_n200.csv` (`random.Random(2441)`, `sample(ids, 10)`
//! sorted). 8 of the 80 trapped on Linux x86_64 and 8 on native macOS arm64, 7 on both, and
//! of those this draw (with draw 48) agreed between the platforms in every printed digit:
//! restart notice cold OFV 68.083107 (macOS) / 68.083108 (Linux) at the 33rd evaluation,
//! restarted OFV 63.287990 on both; at `maxiter = 3` best-seen 75.1577, cold 68.0963, gap
//! 7.0614, one subject, on both. Measured at `72e1c6ef` + #2441, macOS in `release`, Linux
//! in `ci-test` via `tools/linux-test.sh`.
//!
//! **And again with #3153.** The opening step's objective scale (`outer_optimizer::cap_factor`) changes
//! the first leg's path, and the #2441 subset no longer traps. The current subset is subjects 16, 34,
//! 46, 85, 88, 159, 163, 179, 190 and 196: draw 70 of 120 seeded 10-subject draws from `mm_n200.csv`
//! (`random.Random(3153)`, `sample(ids, 10)` sorted), 7 of which trapped and restarted as both tests
//! need. Measured on Linux x86_64, with the predictor off: restart notice cold OFV -25.180160 at
//! the 33rd evaluation, restarted OFV -43.185843 (17.99 below the trapped leg's cold objective); at
//! `maxiter = 3` best-seen -8.8642, cold -25.1831, gap 16.3189, one subject. The digits move with the
//! CPU's libm (glibc picks FMA / AVX variants): on CI's runners the trapped leg's cold objective is
//! -24.8866 and the `maxiter = 3` gap 16.40, so the two tests assert bands (±0.5 and ±0.2) that hold on
//! both. A macOS intersection is still to be measured.
//!
//! **#3701: the tests assert the trap, not its digits.** The path to the trapped point follows the
//! rounding of the first gradient: with `TVVMAX`'s start moved by at most 2e-15 relative, 8 fits each
//! before and after #3701 put the probe's cold objective at -25.0 to -25.3, one of each 8 outside
//! that (-27.2 before, -19.1 after), and the evaluation-27 objective with it. Every one of the 16
//! trapped, restarted and ended at -43.186. So the tests bound how far the trapped point is from
//! what the cold solve or the restart reaches, which no rounding closes, and quote no digits of it.
//!
//! **#3702: the two Tier-2 tests start at `TVV = 10.8`.** The inner search on the exact expected
//! Hessian goes from the fixture's own start straight to -43.186, untrapped. Starts moved in one
//! typical value by 0.5 to 2 still trap it (5 of 24), and from 10.8 (0.72 of the fixture's) and
//! 10.65 it traps at both budgets with one subject: cold -26.1 against best-seen -11.7 at 33
//! evaluations, -26.3 against -11.6 at `maxiter = 3`. The numbers above are the old start's.
//!
//! **#2549: the two Tier-2 tests run with the warm-start predictor off.** #2549 starts every
//! FOCE(I) inner solve at the mode predicted for the new point,
//! `η̂ + (dη̂/dx)·Δx`, so a subject's start tracks the branch its mode is on instead of the
//! previous parameters' mode. Under it none of 320 seeded 10-subject draws from `mm_n200.csv`
//! traps (`random.Random(2549)`; 0 of 320 at full budget and at `maxiter = 3`), against 8 of
//! #2441's 80 under the unpredicted start. The trap is the unpredicted warm start's, and the
//! gate and the restart still serve every fit that starts that way (Laplace, AGQ, IOV,
//! covariate networks, derivative-free BOBYQA, `FERX_EBE_PREDICTOR=0`). So the two tests below switch the
//! predictor off (`FERX_EBE_PREDICTOR=0`) and keep the #2441 subset and its numbers; the
//! Tier-3 benchmark runs with it, the default. The switch is process-wide, so every test in
//! this file holds [`PREDICTOR_ENV`] while it fits.
//!
//! **The #2093 subset trapped on macOS arm64 too (#2070).** The #1527 subset did not: native macOS
//! went straight to −79.1679 on its first leg (the #1688 libm split, not a defect in the
//! gate), so both tests were red there and the restart path ran only on Linux. The #2093
//! subset was re-measured natively on macOS arm64 at `3909a294`, debug and release: both
//! tests pass, and every quoted digit matches the Linux numbers — cold 17.064785 at the 33rd
//! evaluation, restarted OFV 11.5047986; at `maxiter = 3` best-seen 26.9989, cold 17.0007,
//! gap 9.9982. Both tests pass on Linux aarch64 (`tools/linux-test.sh`, glibc 2.41) at the
//! same commit. Linux stays the reference for the bands; if a future re-pick is needed,
//! intersect the trapping draws on both platforms rather than taking a Linux-only one.
//!
//! **#2976: the trap tests pin `optimizer = nlopt_lbfgs`.** The gate and the mid-leg probe they
//! exercise are the NLopt leg's. Since #2976 `auto` resolves to `trust_region`, which on the
//! #2441 subset does not trap at all: it goes straight to the optimum (63.2880).
//! [`the_default_trust_region_reaches_the_optimum_on_the_trapping_subset`] pins that.
//!
//! The unit tests in `outer_optimizer_tests.rs` own the gate itself
//! (`cold_solve_beats_best_seen`, the restart resolver's tie rule, the message); this
//! file pins what a fit publishes.

use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::types::{FitResult, WarningCode};
use ferx_core::{fit, read_nonmem_csv};
use std::path::Path;

const MODEL: &str = "tests/fixtures/mm_basin_shift/mm.ferx";

/// Serialises this file's fits around the process-wide `FERX_EBE_PREDICTOR` switch.
static PREDICTOR_ENV: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// [`fit_fixture`] with the EBE warm-start predictor switched off (`predicted = false`) or
/// on, holding [`PREDICTOR_ENV`] for the fit.
fn fit_fixture_with(data: &str, outer_maxiter: Option<usize>, predicted: bool) -> FitResult {
    // Where the unpredicted fits trap (#3702, module docs).
    let tvv = (!predicted).then_some(10.8);
    let _env = PREDICTOR_ENV.lock().unwrap_or_else(|e| e.into_inner());
    if predicted {
        std::env::remove_var("FERX_EBE_PREDICTOR");
    } else {
        std::env::set_var("FERX_EBE_PREDICTOR", "0");
    }
    let result = fit_fixture(data, outer_maxiter, tvv);
    std::env::remove_var("FERX_EBE_PREDICTOR");
    result
}

fn fit_fixture(data: &str, outer_maxiter: Option<usize>, tvv: Option<f64>) -> FitResult {
    let text = std::fs::read_to_string(MODEL).expect("fixture model must exist");
    let parsed = parse_full_model(&text).expect("fixture model must parse");
    let population = read_nonmem_csv(Path::new(data), None, None).expect("fixture data must load");
    let mut opts = parsed.fit_options.clone();
    opts.verbose = false;
    // The NLopt leg's gate and probe are under test (see the module docs).
    opts.optimizer = ferx_core::types::Optimizer::NloptLbfgs;
    opts.parameter_scaling = ferx_core::types::ParameterScaling::Abs;
    if let Some(m) = outer_maxiter {
        opts.outer_maxiter = m;
    }
    let mut start = parsed.model.default_params.clone();
    if let Some(v) = tvv {
        assert_eq!(start.theta_names[2], "TVV");
        start.theta[2] = v;
    }
    fit(&parsed.model, &population, &start, &opts).expect("the fixture fit returns a result")
}

/// The OFV a `W_EBE_START_DEPENDENT` basin-shift message quotes as the cold re-solve:
/// `({cold:.4} vs {best_seen:.4})`.
fn quoted_pair(message: &str) -> (f64, f64) {
    let open = message.find(" there (").expect("message quotes the two objectives") + 8;
    let close = open + message[open..].find(')').unwrap();
    let mut it = message[open..close].split(" vs ");
    let cold = it.next().unwrap().trim().parse().unwrap();
    let best = it.next().unwrap().trim().parse().unwrap();
    (cold, best)
}

/// The restart path. The trapped leg is stopped by the mid-leg basin probe after 33
/// evaluations, at a point whose cold re-solve scores -26.11, below what the optimizer saw
/// there; the run is restarted from it — its first inner solve is cold — and converges at
/// -43.1858, 17.1 below the trapped leg's cold objective, with no gap left for the end-of-leg
/// check to find.
#[test]
fn a_trapped_fit_is_restarted_to_the_lower_objective() {
    let result = fit_fixture_with("tests/fixtures/mm_basin_shift/mm_basin10.csv", None, false);

    // The straddle: this fixture must actually have trapped, or the remaining
    // assertions test a fit that never needed the fix. The adopted restart says so.
    let notice = result
        .warnings_structured
        .iter()
        .find(|w| w.message.contains("higher individual mode"))
        .unwrap_or_else(|| {
            panic!(
                "expected the basin-shift restart notice — the fixture no longer traps, or \
                 the restart did not run (OFV = {}, warnings: {:?})",
                result.ofv, result.warnings
            )
        });
    assert_eq!(notice.category, WarningCode::OptimizerHealth);
    // How far the trapped leg's cold objective is above the optimum, not its digits (#3701, module
    // docs): 17.1 at -26.1.
    let cold = notice
        .message
        .split("cold OFV = ")
        .nth(1)
        .and_then(|t| t.split_whitespace().next())
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or_else(|| panic!("the notice quotes the cold objective: {}", notice.message));
    assert!(
        cold - result.ofv > 10.0,
        "the restart leaves the trapped point far behind (got {}): {}",
        result.ofv,
        notice.message
    );

    assert!(
        result.ofv < -43.0,
        "expected the restart to reach the optimum (-43.1858); the trapped leg's cold \
         objective is ≈ -26.1. Got {}",
        result.ofv
    );
    assert!(result.converged, "the restarted leg converged on its own terms");
    // The gap was resolved, so it must not be reported as surviving.
    assert!(
        !result.warnings_structured.iter().any(|w| w.category == WarningCode::EbeStartDependent),
        "no start-dependence warning once the restart resolved the gap: {:?}",
        result.warnings
    );
}

/// The no-restart path. At `maxiter = 3` (a 27-evaluation budget, under the probe's first
/// check at 32) the first leg spends its budget at a trapped point — one subject in the
/// higher mode — so there is no budget left to restart on. Before #1565 such a fit reported
/// `converged = true`; the gap must surface as a warning and a non-converged fit.
#[test]
fn a_basin_shift_with_no_budget_left_is_not_reported_converged() {
    let result = fit_fixture_with("tests/fixtures/mm_basin_shift/mm_basin10.csv", Some(3), false);

    let warning = result
        .warnings_structured
        .iter()
        .find(|w| w.category == WarningCode::EbeStartDependent)
        .unwrap_or_else(|| {
            panic!(
                "expected W_EBE_START_DEPENDENT for the surviving gap (OFV = {}, \
                 converged = {}, warnings: {:?})",
                result.ofv, result.converged, result.warnings
            )
        });
    assert!(
        warning.message.contains("OFV units *lower*"),
        "the basin-shift arm, not #833's worse-cold arm: {}",
        warning.message
    );
    assert!(
        warning.message.contains("1 subject's EBEs"),
        "one subject is trapped on this fixture: {}",
        warning.message
    );
    let (cold, best) = quoted_pair(&warning.message);
    assert!(
        (cold - result.ofv).abs() < 1e-4,
        "the quoted cold objective is the reported one ({cold} vs {})",
        result.ofv
    );
    assert!(
        // Measured 14.7 (best-seen -11.63, cold -26.34): the path's digits (module docs). A fit that is not trapped has no gap.
        best - cold > 10.0,
        "the surviving gap is the trapped mode's: got {best} vs {cold}"
    );
    assert!(!result.converged, "a fit optimized under trapped EBEs must not report converged");
}

/// Tier 3: the benchmark the issue was found on, 200 subjects. `main` reported 784.33
/// converged; the optimum is 775.39 (NONMEM, `MCETA = 200`: 775.414).
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn mm_benchmark_reaches_the_optimum() {
    let result = fit_fixture_with("tests/fixtures/mm_basin_shift/mm_n200.csv", None, true);
    assert!(
        result.ofv <= 775.40,
        "expected the FOCEI optimum 775.39 (pre-#1565: 784.33 reported converged), got {}",
        result.ofv
    );
    assert!(result.converged);
}

/// The default optimizer on the same trapping subset and the same unpredicted warm start:
/// `trust_region` (#2976) does not trap. It reaches the optimum the NLopt leg needs its
/// restart for, and reports it converged with no start-dependence warning.
#[test]
fn the_default_trust_region_reaches_the_optimum_on_the_trapping_subset() {
    let _env = PREDICTOR_ENV.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("FERX_EBE_PREDICTOR", "0");
    let text = std::fs::read_to_string(MODEL).expect("fixture model must exist");
    let parsed = parse_full_model(&text).expect("fixture model must parse");
    let population =
        read_nonmem_csv(Path::new("tests/fixtures/mm_basin_shift/mm_basin10.csv"), None, None)
            .expect("fixture data must load");
    let mut opts = parsed.fit_options.clone();
    opts.verbose = false;
    let result = fit(&parsed.model, &population, &parsed.model.default_params, &opts)
        .expect("the fixture fit returns a result");
    std::env::remove_var("FERX_EBE_PREDICTOR");
    assert_eq!(result.optimizer, "auto (trust_region)");
    assert!(
        result.ofv < 63.4,
        "the optimum is 63.2880; the NLopt leg's trapped cold objective is 68.083. Got {}",
        result.ofv
    );
    assert!(result.converged, "warnings: {:?}", result.warnings);
    assert!(
        !result.warnings_structured.iter().any(|w| w.category == WarningCode::EbeStartDependent),
        "no start-dependence warning: {:?}",
        result.warnings
    );
}
