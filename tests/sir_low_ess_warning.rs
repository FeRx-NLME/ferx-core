//! Tier 3 (#1723): SIR's low-ESS warning and `sir_scale = natural`, on fits to
//! convergence.
//!
//! * `warfarin_iov` fitted with **FOCEI** is the degenerate case: ESS 3.5 of
//!   1000, one draw holding 53% of the weight, and ETA_KA's variance on a
//!   likelihood shelf down to the box floor (conditional ΔOFV 1.56 there).
//! * `warfarin_iov` fitted with FOCE (ESS 405) and the `mbma_placebo` BTAV shape
//!   (ESS 143, `tests/data/mbma_placebo/`) are the healthy controls: no warning.
//! * Under `sir_scale = natural` the two swap: `warfarin_iov` FOCEI samples well
//!   (ESS 140) and `mbma_placebo` trips the warning (ESS 35), which then points
//!   back to `packed`.
//!
//! Every ESS literal below is the **Linux** value (AGENTS.md: Linux is the
//! reference platform for fit numbers), measured on Linux aarch64
//! (`tools/linux-test.sh`) and, for the three packed ones, identical in all
//! printed digits on the CI x86_64 `slow-tests.yml` dispatch. `ESS_REL_TOL` is
//! round-off headroom, not noise: the seed is fixed, so a changed ESS is a
//! changed computation. Native macOS arm64 stops its fits at slightly
//! different points (the OS libm, #1688) and differs by up to 1.04e-6 relative
//! (FOCEI packed: 3.5482961137825115), so these tests are red on macOS by
//! design; the regressions they exist for move the ESS by ≥ 12%.
//!
//! The per-PR tests of the same objects are in `estimation::sir::low_ess_tests`
//! (the message's input space, the probe's coordinates and floors, the
//! re-centre) and `estimation::uncertainty_samples::tests` (the Jacobian).

use ferx_core::types::{EstimationMethod, FitOptions, FitResult, SirScale, WarningCode};
use ferx_core::{fit, prepare_run, run_sir, PreparedRun};
use std::path::PathBuf;

const ESS_REL_TOL: f64 = 1e-9;

/// Print every ESS a test computes before any assertion can stop it, so one
/// run on a new platform reports all of them.
fn report(values: &[(&str, Option<f64>)]) {
    for (what, v) in values {
        eprintln!("MEASURED {what}: ESS {v:?}");
    }
}

fn assert_ess(got: Option<f64>, want: f64, what: &str) {
    let got = got.unwrap_or_else(|| panic!("{what}: no ESS"));
    assert!(
        got.is_finite() && ((got - want) / want).abs() < ESS_REL_TOL,
        "{what}: ESS {got}, measured {want}"
    );
}

fn sir_warnings(f: &FitResult) -> Vec<&String> {
    f.warnings.iter().filter(|w| w.starts_with("SIR")).collect()
}

/// The low-ESS warning reached `warnings_structured` too, classified `sir`.
fn assert_structured_sir(f: &FitResult) {
    assert!(
        f.warnings_structured.iter().any(|w| {
            w.category == WarningCode::Sir && w.message.starts_with("SIR: effective sample size")
        }),
        "{:?}",
        f.warnings_structured
    );
}

fn low_ess(f: &FitResult) -> Option<&String> {
    f.warnings.iter().find(|w| w.starts_with("SIR: effective sample size"))
}

/// A fit with `sir = true` (1000 draws, 250 resamples, seed 1705) and the
/// covariance step, plus what `run_sir` needs to re-run SIR on it.
fn fit_with_sir(
    model: &str, data: &str, tweak: impl Fn(&mut FitOptions),
) -> (FitResult, FitOptions, PreparedRun) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let prep =
        prepare_run(root.join(model).to_str().unwrap(), Some(root.join(data).to_str().unwrap()))
            .expect("prepare");
    let mut opts = FitOptions {
        verbose: false,
        run_covariance_step: true,
        sir: true,
        sir_samples: 1000,
        sir_resamples: 250,
        sir_seed: Some(1705),
        ..prep.parsed.fit_options.clone()
    };
    tweak(&mut opts);
    let f = fit(&prep.parsed.model, &prep.population, &prep.init_params, &opts).expect("fit");
    assert!(f.covariance_matrix.is_some(), "covariance step failed");
    (f, opts, prep)
}

fn rerun(f: &FitResult, opts: &FitOptions, prep: &PreparedRun, scale: SirScale) -> FitResult {
    let o = FitOptions { sir_scale: scale, ..opts.clone() };
    run_sir(f, Some(&prep.parsed.model), Some(&prep.population), &o).expect("run_sir")
}

/// S3 + the natural half on the same fit.
///
/// Packed (the default): exactly one low-ESS warning, ESS 3.548298659125534 since #3711 (3.5479887691410457 from #3702; 3.5481303756950853 from #3153; 3.5490362066474397 from #2549; 3.548297330244159 from #2462; 3.5482973258418737 from #2261 PR 2; 3.5482972046685566 from #2261 PR 1; 3.5482966766833135 from #2093;
/// 3.548442767315493 before it; 3.5482998071095064 before #1527, whose stationarity-certified fallback EBEs move this fit by ~4e-5 relative).
/// It names the heaviest draw's move (ETA_CL, −6.36 sd) and flags **only**
/// ETA_KA (ΔOFV 1.56): ETA_CL 9.31, ETA_V 18.09 and KAPPA_CL 76.78 are above
/// χ²₁(0.95) and must not be named in the shelf sentence. Mutations: drop the
/// warning push → `expect` dies; flag by the heaviest draw's coordinate instead
/// of the floor ΔOFV → "ETA_CL (ΔOFV" appears.
///
/// Natural, through `run_sir` on the fitted result: ESS 139.784828325836 since #3711 (139.77768802097927 from #3702; 139.7778909080844 from #3153; 139.80453936305366 from #2549; 139.7847413424257 from #2462; 139.7847410544588 from #2261 PR 2; 139.78474632269376 from #2261 PR 1; 139.78477472131414 from #2093; 139.78747287250602; 139.78474460042662
/// before #1527) and
/// no low-ESS warning — the packed run's is replaced, not kept beside it. Dropping the re-centre
/// reads 57.3 (#1723 amendment A0), so the ESS assertion is the re-centre's
/// run-level kill.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn warfarin_iov_focei_warns_and_names_the_shelf_variance_and_natural_does_not() {
    let (f, opts, prep) =
        fit_with_sir("examples/warfarin_iov.ferx", "data/warfarin_iov.csv", |o| {
            o.method = EstimationMethod::FoceI;
            o.interaction = true;
        });
    // `run_sir` on the fitted result replaces the packed run's warning rather
    // than keeping it beside the new ESS.
    let nat = rerun(&f, &opts, &prep, SirScale::Natural);
    report(&[("FOCEI packed", f.sir_ess), ("FOCEI natural", nat.sir_ess)]);
    // #2039 moved both FOCEI literals (from 3.548_442_767_315_493 and
    // 139.787_472_872_506_02, 7.3e-7 and 3.6e-7 relative): a few inner trials with
    // V at 1e-93 or 1e169 overflow the closed form to a NaN amount, which the readout
    // used to serve as 0 and now serves as NaN, so those trials score differently.
    // Those NaN amounts are the only readouts that changed, and swapping
    // the old readout back in on one build moves the ESS by the same order (macOS
    // arm64: 3.548458 new, 3.548303 old). The new literals are the CI x86_64
    // `slow-tests.yml` value, identical in all printed digits in the core and nn jobs.
    // #2093 moved every ESS literal in this file: the fit reaches the same optimum (OFV equal
    // to six decimals on all three fits, worst θ 4.8e-6 relative, measured against `main`), but the
    // inner solver's step-scaled first iterate stops the EBEs at a slightly different point
    // and the fixed-seed SIR proposal is built from the covariance there.
    // #2261 moved both FOCEI literals (3.548_296_676_683_313_5 → 3.548_297_204_668_556_6,
    // +1.5e-7; 139.784_774_721_314_14 → 139.784_746_322_693_76, −2.0e-7; Linux aarch64): every
    // outer cache now hands the IOV inner solve each occasion's κ̂ with η̂, instead of κ = 0,
    // so the inner solves stop at a different point inside `inner_tol` and the covariance the
    // SIR proposal is built from moves with them. The same optimum: see the FOCE note below.
    // #2261 PR 2 moved both again (3.548_297_204_668_556_6 → 3.548_297_325_841_873_7, +3.4e-8;
    // 139.784_746_322_693_76 → 139.784_741_054_458_8, −3.8e-8; Linux aarch64): the SIR draws
    // and the covariance step now start each IOV re-solve at κ̂, not κ = 0 (see the FOCE note).
    // #2462 moved both (3.548_297_325_841_873_7 → 3.548_297_330_244_159, +1.2e-9;
    // 139.784_741_054_458_8 → 139.784_741_342_425_7, +2.1e-9; Linux aarch64): the fit's
    // L-BFGS stop now takes a verification leg at a tight inner tolerance, which ends at the
    // same optimum (OFV 308.830464798 with and without it, worst estimate 2.0e-10 relative)
    // in 67 evaluations instead of 46, so the covariance the proposal is built from moves
    // with it.
    // #3153 moved both (3.549_036_206_647_439_7 → 3.548_130_375_695_085_3, −2.6e-4;
    // 139.804_539_363_053_66 → 139.777_890_908_084_4, −1.9e-4; Linux x86_64, where `main`
    // 0f9058d8 reproduces every pin in this file): L-BFGS's first leg minimises `f / c` with
    // `∇f / c`, so it takes another path to the same optimum (OFV 308.830464799 →
    // 308.830464798, worst θ 6.6e-7 relative, 62 → 46 iterations), and the covariance the
    // proposal is built from moves with it.
    // #3702 moved both by -4.0e-5 and -1.5e-6 relative: the inner search takes other steps and
    // stops at other digits of the same modes.
    // #3711 moved both by +8.7e-5 and +5.1e-5 relative (x86_64 CI slow-tests run 51569289911): the
    // fit starts each IOV inner solve at the predicted joint mode and takes another path to the
    // same optimum (OFV 308.830465 on both, 43 → 38 iterations).
    assert_ess(f.sir_ess, 3.548_298_659_125_534, "FOCEI packed");
    let w = low_ess(&f).unwrap_or_else(|| panic!("no low-ESS warning: {:?}", f.warnings));
    assert_eq!(
        f.warnings.iter().filter(|x| x.starts_with("SIR: effective")).count(),
        1,
        "{:?}",
        f.warnings
    );
    for s in [
        "effective sample size is 3.5 of 1000 draws",
        "it moves ETA_CL by -6.36 proposal standard deviations",
        "The data do not bound ETA_KA (ΔOFV 1.56 at variance",
        "`sir_scale = natural` makes these lower limits independent of the box.",
    ] {
        assert!(w.contains(s), "missing {s:?} in {w}");
    }
    for s in ["ETA_CL (ΔOFV", "ETA_V (ΔOFV", "KAPPA_CL (ΔOFV", "sir_scale = packed"] {
        assert!(!w.contains(s), "unexpected {s:?} in {w}");
    }

    assert_structured_sir(&f);

    assert_ess(nat.sir_ess, 139.784_828_325_836, "FOCEI natural");
    assert!(low_ess(&nat).is_none(), "{:?}", nat.warnings);
}

/// S4: the healthy `warfarin_iov` FOCE fit (ESS 402.38201837763694 since #3711; 402.3819204642332 from #3702; 402.39355312601725 from #3701; 402.3883440281194 from #3153; 402.3820622609698 from #3019; 402.3820667781389 from #2786's last wave; 402.3883345788064 from #2706; 402.38098512621974 from #2549; 402.38186322963156 from #2462; 402.38245815217266 from #2443; 402.34727326791347 from #2261 PR 2; 402.3472759966188 from #2261 PR 1; 402.3856724693695 from #2280; 402.38107815756786 from #2210; 402.3820222439373 from #2217; 402.38567292526295 from #2202; 402.3856723316291 from #2093; 404.59 from #1722's frozen-variance FOCE EBEs; 396.21 before)
/// carries no SIR warning at all.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn warfarin_iov_foce_carries_no_sir_warning() {
    let (f, _, _) = fit_with_sir("examples/warfarin_iov.ferx", "data/warfarin_iov.csv", |_| {});
    report(&[("FOCE packed", f.sir_ess)]);
    // #2093 moved every ESS literal in this file: the fit reaches the same optimum (OFV equal
    // to six decimals on all three fits, worst θ 4.8e-6 relative, measured against `main`), but the
    // inner solver's step-scaled first iterate stops the EBEs at a slightly different point
    // and the fixed-seed SIR proposal is built from the covariance there.
    // #2202 moved it again, by 1.5e-9 relative (402.3856723316291 → 402.38567292526295, Linux
    // aarch64 and the x86_64 CI dispatch agree to every printed digit): the first outer
    // evaluation now warm-starts from the pre-flight EBEs, so the inner solves stop at a
    // slightly different point. The FOCEI literals above stayed inside `ESS_REL_TOL`.
    // #2217 moved it by −9.1e-6 relative (402.38567292526295 → 402.3820222439373; Linux
    // aarch64 and the x86_64 CI dispatch, run 39559756945, agree to every printed digit): the first outer evaluation now starts every occasion's κ at the pre-flight's
    // κ̂ instead of 0, so its inner solves stop at a different point inside `inner_tol`, the
    // outer path from there differs, and the fixed-seed SIR proposal is built from the
    // covariance at a slightly different point of the same optimum. Measured base against
    // head on one machine (macOS arm64, so for attribution only): the first OFV moves
    // 332.264851 → 332.264852, the optimizer stops at OFV 205.09032950834 → 205.09032950484
    // (−3.5e-9), worst θ TVKA 2.7e-6 relative, |g|∞ 1.5e-3 → 1.8e-4. The FOCEI literals
    // stayed inside `ESS_REL_TOL` again.
    // #2210 moved it by −2.3e-6 relative (402.3820222439373 → 402.38107815756786; Linux
    // x86_64 with CI's `ci-test` profile and `ci,slow-tests` features reproduces the old pin
    // to every printed digit at the base and the new value at `main` ebd20c6e, matching the
    // CI dispatches since): `div_taped` stopped recording a node for a constant zero over a
    // taped value, so the θ-gradient's reverse sweep sums in a different order. Its last bits
    // move the L-BFGS path, which stops at the same optimum: OFV 205.090329609855 →
    // 205.090329605773 (−2.0e-11 relative) after 44 → 48 evaluations, worst θ TVKA 5.5e-7
    // relative, measured base (fe129ea5) against #2210 (15041af3). The fixed-seed SIR
    // proposal is built from the covariance at that slightly different point. The FOCEI
    // literals above stayed inside `ESS_REL_TOL`.
    // #2280 moved it by +1.1e-5 relative (402.38107815756786 → 402.3856724693695; Linux
    // aarch64 via `tools/linux-test.sh` and the x86_64 CI slow-tests run 40075963990 agree to
    // every printed digit; `main` 2b1879b3 still reproduced the old pin): an exact objective's
    // inner BFGS now updates its metric on a relative curvature gate and takes
    // gradient-verified sub-resolution steps next to the mode, so the warm-started inner solves
    // stop at a slightly different point inside `inner_tol` and the fixed-seed SIR proposal is
    // built from the covariance there. The FOCEI literals above stayed inside `ESS_REL_TOL`.
    // #2261 then moved it by −9.5e-5 relative (402.3856724693695 → 402.3472759966188, Linux
    // aarch64): every outer cache hands the IOV inner solve κ̂ with η̂, so each solve after the
    // first starts at the previous mode instead of κ = 0 and stops at a different point inside
    // `inner_tol`. The same optimum, measured base (291cd9fe) against head on macOS arm64 (so
    // for attribution only): OFV 205.090330 on both, worst estimate KAPPA_CL 0.042580 →
    // 0.042578 (4.7e-5 relative), IOV objective evaluations 176,583 → 148,483.
    // #2261 PR 2 moved it by −6.8e-9 relative (402.3472759966188 → 402.34727326791347, Linux
    // aarch64): the SIR draws now re-solve from each subject's κ̂ rather than κ = 0, and the
    // covariance step the proposal is built from starts its re-solves there too, so both stop
    // at slightly different points inside their tolerances. The fit itself is unchanged.
    // #2443 moved it by +8.7e-5 relative (402.34727326791347 → 402.38245815217266; Linux
    // aarch64 via `tools/linux-test.sh` and the x86_64 CI slow-tests runs since dbd2ee61 agree
    // to every printed digit, and its parent 1af8cecf reproduces the old pin): the residual
    // variance is no longer floored at 1e-12, and this fit scores ~1.3e5 positive variances
    // below it (as small as 5e-27), so the objective itself changed and the fixed-seed SIR
    // proposal is built from the covariance of a different fit. A changed objective, not a
    // regression: the ESS stays 4× above the warning threshold. The FOCEI literals above
    // stayed inside `ESS_REL_TOL`.
    // #2462 moved it by −1.5e-6 relative (402.38245815217266 → 402.38186322963156, Linux
    // aarch64): the L-BFGS stop now takes a verification leg at a tight inner tolerance,
    // which ends at the same optimum (OFV 205.090329604 with and without it, worst estimate
    // 2.1e-8 relative) in 70 evaluations instead of 49, so the proposal's covariance moves.
    // #2706 moved it by +1.8e-5 relative (402.38098512621974 → 402.3883345788064; the x86_64
    // CI slow-tests runs 42060576223 and 42078936113 agree to every printed digit, and `main`
    // b9867c13 reproduces the old pin): this FOCE fit's θ are all mu-referenced, so its outer
    // gradient reads them off the η-jets instead of the taped solve — the same derivatives to
    // round-off (≤ 2.8e-14 relative) summed in another order. The last bits move the L-BFGS
    // path to the same optimum (OFV 205.0903 on both, 55 → 64 iterations measured base
    // 0dabda75 against head), and the fixed-seed SIR proposal is built from the covariance
    // there. The FOCEI literals above stayed inside `ESS_REL_TOL`.
    // #2786's last wave (edea3b69..dc3d1ccc) moved it by −1.6e-5
    // relative (402.3883345788064 → 402.3820667781389; x86_64 CI slow-tests run 43794969148):
    // the range adds the off-mode polish, EBE adoption and the coincident-break walk; which of
    // them moves this fit's L-BFGS path (and the covariance the fixed-seed proposal is built
    // from) was not isolated. The ESS stays 4× above the warning threshold.
    // #3019 moved it by −1.1e-8 relative (402.3820667781389 → 402.3820622609698; x86_64 CI
    // slow-tests runs 45805889208, 45806068784, 45806208547 and 45806553120 on `main` agree to
    // every printed digit, as does Linux aarch64 at 0054d726, and its parent e70846f6 reproduces
    // the old pin): past the Woodbury gate `foce_f` rotates the rows into `I + S` instead of
    // factoring the dense `R̃`, the same objective rounded differently, so the L-BFGS path and
    // the covariance the fixed-seed proposal is built from move in their last bits.
    // #3153 moved it by +1.6e-5 relative (402.382_062_260_969_8 → 402.388_344_028_119_4, CI's
    // x86_64 `slow-tests.yml` digits): the same optimum (OFV 205.090329604 → 205.090329605,
    // worst θ 1.1e-6 relative, 66 → 86 iterations) on another first-leg path. A Linux x86_64
    // host whose four #3167 tests fail reads 402.384_543_284_375_8 here; the other four pins
    // in this file match CI there.
    // #3701 moved it by +1.3e-5 relative (402.388_344_028_119_4 → 402.393_553_126_017_25; CI's
    // x86_64 `slow-tests.yml` run 51157059081 and a Linux x86_64 host agree to every printed
    // digit): the same optimum (OFV 205.090330, worst estimate 2.5e-5 relative, 76 → 64 iterations) on another L-BFGS path, the outer gradient's mode-response
    // rows rounding differently (1e-13 relative) in one curvature sweep. The other four pins hold.
    // #3702 moved it by -2.9e-5: the inner search's other steps to the same modes.
    // #3711 moved it by +2.4e-7: see the FOCEI note (OFV 205.090330 on both, 55 → 50 iterations).
    assert_ess(f.sir_ess, 402.382_018_377_636_94, "FOCE packed");
    assert!(sir_warnings(&f).is_empty(), "{:?}", f.warnings);
}

/// S4 + S10 on the MBMA BTAV shape, both halves in one test.
///
/// Packed (default): ESS 159.03326232439517 since #3711 (159.0333024598569 from #3100; 159.03323565195842 from #3153; 159.03340958544695 from #2549's warm verification legs; 159.03342968405167 from #2549 with #2544; 159.0334071602698 from #2549 alone; 159.03319612992476 from #2544 alone; 159.03323734232006 from #2462; 159.0331768009516 from #2261 PR 2; 159.03317704270248 from #2261 PR 1; 159.03342053931178 from #2093; 143.22 before it), 1.59× the threshold, and no SIR
/// warning — the closest healthy fixture to the threshold, so moving it to
/// `sir_resamples` (250) reddens this half. Natural: ESS 43.099409241284235 since #3711 (43.099407013202985 from #3100; 43.099372142114724 from #3153; 43.099436650396704 from #2786's last wave; 43.099436598567785 from #2549's warm verification legs; 43.09944471640555 from #2549 with #2544; 43.099435640565254 from #2549 alone; 43.099283326146214 from #2544 alone; 43.09929454157046 from #2462; 43.09925605709212 from #2261; 43.09944242607953 from #2093; 35.19 before it),
/// **with** the warning, which points back to `packed` and carries no box
/// sentence. Flipping the default to natural reddens the packed half.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn mbma_placebo_is_healthy_under_packed_and_warns_under_natural() {
    let (f, opts, prep) = fit_with_sir(
        "tests/data/mbma_placebo/mbma_placebo.ferx",
        "tests/data/mbma_placebo/mbma_placebo.csv",
        |_| {},
    );
    let nat = rerun(&f, &opts, &prep, SirScale::Natural);
    report(&[("MBMA packed", f.sir_ess), ("MBMA natural", nat.sir_ess)]);
    // #2093 moved every ESS literal in this file: the fit reaches the same optimum (OFV equal
    // to six decimals on all three fits, worst θ 4.8e-6 relative, measured against `main`), but the
    // inner solver's step-scaled first iterate stops the EBEs at a slightly different point
    // and the fixed-seed SIR proposal is built from the covariance there.
    // #2261 moved both MBMA literals (159.033_420_539_311_78 → 159.033_177_042_702_48, −1.5e-6;
    // 43.099_442_426_079_53 → 43.099_256_057_092_12, −4.3e-6; Linux aarch64): the IOV inner
    // solves now warm-start κ̂ as well as η̂ (see the FOCE note above). Same optimum on
    // macOS arm64: OFV 97.070036 on both, worst estimate KAPPA_ARM 4.6e-7 relative.
    // #2261 PR 2 moved the packed literal by −1.5e-9 (159.033_177_042_702_48 →
    // 159.033_176_800_951_6, Linux aarch64), for the reason in the FOCE note; the natural one
    // moved −2.7e-10, inside `ESS_REL_TOL`, and is unchanged.
    // #2462 moved both (159.033_176_800_951_6 → 159.033_237_342_320_06, +3.8e-7;
    // 43.099_256_057_092_12 → 43.099_294_541_570_46, +8.9e-7; Linux aarch64): the L-BFGS
    // stop now takes a verification leg at a tight inner tolerance, which ends at the same
    // optimum (OFV 97.070036151 with and without it, worst estimate 8.5e-9 relative) in 75
    // evaluations instead of 69.
    // #2544 moved both (159.033_237_342_320_06 → 159.033_196_129_924_76, −2.6e-7;
    // 43.099_294_541_570_46 → 43.099_283_326_146_214, −2.6e-7; Linux aarch64, the packed one
    // equal in every digit to the x86_64 slow-tests dispatch 41298213245): the one-line
    // `BASE = TVE0 + PLACEBO + ETA_E0 + KAPPA_ARM` is now an additive mu-reference, so the FOCE
    // inner loop runs in `ψ = η + TVE0` and stops the EBEs at a slightly different point.
    // Same optimum: FOCEI OFV against the split spelling 1.3e-12, worst θ 5.7e-8 relative
    // (`tests/additive_mu_one_line_mbma.rs`).
    // #2549 merged over #2544 moved both (159.033_196_129_924_76 → 159.033_429_684_051_67,
    // +1.5e-6; 43.099_283_326_146_214 → 43.099_444_716_405_55, +3.7e-6; Linux x86_64): the
    // predicted EBE warm start ends the FOCE inner solves at a slightly different point, as in
    // the FOCE note above. Both stay on their side of the threshold.
    // #2549's warm verification legs moved both again (159.033_429_684_051_67 →
    // 159.033_409_585_446_95, −1.3e-7; 43.099_444_716_405_55 → 43.099_436_598_567_785,
    // −1.9e-7; Linux x86_64): the #2462 leg now starts at the incumbent's own modes rather
    // than cold, so it stops at a slightly different point of the same optimum.
    // #2786's last wave (edea3b69..dc3d1ccc) moved the natural one by +1.2e-9
    // (43.099_436_598_567_785 → 43.099_436_650_396_704; x86_64 CI slow-tests run 43794969148):
    // the same range as the FOCE note, cause not isolated. The packed one stayed inside
    // `ESS_REL_TOL` (159.033_409_686_987_88 measured).
    // #3153 moved both (159.033_409_585_446_95 → 159.033_235_651_958_42, −1.1e-6;
    // 43.099_436_650_396_704 → 43.099_372_142_114_724, −1.5e-6; Linux x86_64, see the FOCEI
    // note): the same optimum (OFV 97.070036151 on both, worst θ 3.0e-6 relative, 77 → 62
    // iterations) on another first-leg path.
    // #3100 moved both (159.033_235_651_958_42 → 159.033_302_459_856_9, +4.2e-7;
    // 43.099_372_142_114_724 → 43.099_407_013_202_985, +8.1e-7; x86_64 CI slow-tests run
    // 50158814718, and Linux aarch64 at 20bd1785 in every digit, whose parent cbd7d1eb
    // reproduces the old pins): a #2462 verification leg predicted to gain nothing now ends
    // at its first point, so the fit stops at a slightly different point.
    // #3711 moved both by -2.5e-7 and +5.2e-8: see the FOCEI note above (OFV 97.070036 on both,
    // 58 → 59 iterations).
    assert_ess(f.sir_ess, 159.033_262_324_395_17, "MBMA packed");
    assert!(sir_warnings(&f).is_empty(), "{:?}", f.warnings);

    assert_ess(nat.sir_ess, 43.099_409_241_284_235, "MBMA natural");
    let w = low_ess(&nat).unwrap_or_else(|| panic!("no low-ESS warning: {:?}", nat.warnings));
    assert!(w.contains("`sir_scale = packed` may sample it better"), "{w}");
    assert!(!w.contains("parameter box"), "{w}");
    // Through `run_sir`, whose result rebuilds the structured list.
    assert_structured_sir(&nat);
}
