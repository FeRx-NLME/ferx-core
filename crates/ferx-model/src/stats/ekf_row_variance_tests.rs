//! #3126: the EKF's Kalman `R` is the row's scored residual variance
//! (`row_residual_variance`) — magnitude row, `weight =`, `power` exponent, `block_sigma`'s ρ
//! and `exp(2η_r)` — not the bare `residual_variance(error_model, f, σ)`.
//!
//! There is no equivalent NONMEM run to anchor against. NONMEM 7.2+ ships an EKF plug-in
//! (`sde.f90`, present in our `nonmem:7.6.0-anchor` image), but it updates the state mean with
//! the innovations, and ferx's filter does not (#1285): it propagates and shrinks `P` only, so
//! the two filters are different objects and their objectives differ. The oracles are
//! (a) degenerate pairs whose two spellings are the same row variance by algebra (T1–T3, T9a),
//! each with a straddling control that the pre-#3126 filter cannot pass, (b) an exact closed
//! form outside both engines (T4: the scalar Riccati recursion of a 1-state linear SDE), and
//! (c) bit-identity of the plain path with the pre-#3126 formula (T5).
//!
//! Every assertion here runs at fixed η on `ekf_rows` / `individual_nll` (the value path); the
//! dual twin is pinned by `sens::ode_adjoint_tests` (`sde_row_variance_*`).

use super::*;
use crate::parser::model_parser::parse_model_string;
use crate::types::DoseEvent;
use approx::assert_relative_eq;

/// The two-state SDE fixture of `sens::ode_adjoint_tests::SDE_ONE_CPT`, with the error line,
/// extra `[parameters]` lines and an optional trailing block substituted.
fn sde_src(params: &str, error: &str) -> String {
    format!(
        "[parameters]\n  theta TVCL(0.134, 0.001, 10.0)\n  theta TVV(8.1, 0.1, 500.0)\n  \
         theta TVKA(1.0, 0.01, 50.0)\n  omega ETA_CL ~ 0.07\n  omega ETA_V ~ 0.02\n  \
         omega ETA_KA ~ 0.40\n{params}[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  \
         V = TVV * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)\n[structural_model]\n  \
         ode(obs_cmt=central, states=[depot, central])\n[odes]\n  d/dt(depot) = -KA * depot\n  \
         d/dt(central) = KA * depot / V - (CL / V) * central\n[diffusion]\n  central ~ 0.02\n\
         [error_model]\n  {error}\n"
    )
}

fn model(params: &str, error: &str) -> CompiledModel {
    let m = parse_model_string(&sde_src(params, error)).expect("parse");
    assert!(m.is_sde(), "premise: an SDE model");
    m
}

/// Two doses, the second on residual drug, six records — so every record after the first
/// carries a posterior built by a Kalman update whose `R` is under test.
fn subject_for(m: &CompiledModel) -> Subject {
    let times = [0.5, 1.0, 2.0, 6.0, 13.0, 18.0];
    let n = times.len();
    let mut s = Subject {
        id: "1".to_string(),
        doses: vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0),
        ],
        obs_times: times.to_vec(),
        observations: vec![0.0; n],
        obs_cmts: vec![1; n],
        cens: vec![0; n],
        ..Default::default()
    };
    s.covariates.insert("W".to_string(), 2.0);
    let eta = vec![0.0; m.n_eta];
    let preds = crate::pk::compute_predictions_with_tv(m, &s, &m.default_params.theta, &eta);
    s.observations =
        preds.iter().enumerate().map(|(j, p)| p * (1.0 + 0.15 * (1.3 * j as f64).sin())).collect();
    s
}

/// The variance half of `ekf_rows` as every production caller invokes it: the caller's own
/// magnitude matrix and the parameter set's live correlations.
fn p_obs(m: &CompiledModel, s: &Subject, eta: &[f64], sigma: &[f64]) -> Vec<f64> {
    let p = &m.default_params;
    let mult = m.ruv_obs_mult(s, &p.theta);
    ekf_rows(m, s, &p.theta, eta, sigma, &p.residual_correlations, mult.as_deref()).1
}

/// Worst relative gap between two `p_obs` vectors, finite-asserted before the fold.
fn worst_rel(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite(), "{x} vs {y}");
            (x - y).abs() / y.abs()
        })
        .fold(0.0, f64::max) // nan-ok: finite asserted in the map
}

const ETA: [f64; 3] = [0.08, -0.06, 0.1];

/// T1: `proportional(PROP_ERR * 2)` at σ is the same row variance as `proportional(PROP_ERR)`
/// at 2σ, so the filter's `p_obs` must agree at every record. Straddle: the magnitude model at
/// σ against the plain one at σ — which is what the pre-#3126 filter computed for it — must
/// differ after the first record and be bit-equal at it (the first record is pre-update, so no
/// `R` has reached it). Dies when the row is dropped from the value closure.
#[test]
fn ekf_p_obs_reads_the_magnitude_row() {
    let sig = "  sigma PROP_ERR ~ 0.1 (sd)\n";
    let mag = model(sig, "DV ~ proportional(PROP_ERR * 2)");
    let plain = model(sig, "DV ~ proportional(PROP_ERR)");
    assert!(mag.ruv_obs_mult(&subject_for(&mag), &mag.default_params.theta).is_some());
    let s = subject_for(&plain);
    let sigma = plain.default_params.sigma.values.clone();
    let doubled: Vec<f64> = sigma.iter().map(|v| 2.0 * v).collect();
    let a = p_obs(&mag, &s, &ETA, &sigma);
    let want = p_obs(&plain, &s, &ETA, &doubled);
    let unscaled = p_obs(&plain, &s, &ETA, &sigma);
    let gap = worst_rel(&a, &want);
    let control = worst_rel(&a[1..], &unscaled[1..]);
    eprintln!("T1 magnitude: gap {gap:.3e}, straddle control {control:.3e}");
    // Measured 0 (doubling σ is exact in binary); bound at 1e-12.
    assert!(gap <= 1e-12, "magnitude row: {gap:.3e}");
    assert_eq!(a[0], unscaled[0], "the first record is pre-update");
    assert!(control > 1e-3, "straddle: the row must move p_obs ({control:.3e})");
}

/// T2: `additive(ADD_ERR) weight = W` with `W ≡ 2` is `additive` at 2σ. Dies when the row
/// (which here carries only the weight) is dropped.
#[test]
fn ekf_p_obs_reads_the_weight() {
    let sig = "  sigma ADD_ERR ~ 0.5 (sd)\n";
    let w = model(sig, "DV ~ additive(ADD_ERR) weight = W\n[covariates]\n  W continuous");
    let plain = model(sig, "DV ~ additive(ADD_ERR)");
    let s = subject_for(&plain);
    let sigma = plain.default_params.sigma.values.clone();
    let doubled: Vec<f64> = sigma.iter().map(|v| 2.0 * v).collect();
    let a = p_obs(&w, &s, &ETA, &sigma);
    let want = p_obs(&plain, &s, &ETA, &doubled);
    let control = worst_rel(&a[1..], &p_obs(&plain, &s, &ETA, &sigma)[1..]);
    let gap = worst_rel(&a, &want);
    eprintln!("T2 weight: gap {gap:.3e}, straddle control {control:.3e}");
    // Measured (macOS arm64): gap 0 (doubling an SD is exact), straddle control 2.8e-1.
    assert!(gap <= 1e-12, "weight: {gap:.3e}");
    assert!(control > 1e-3, "straddle: the weight must move p_obs ({control:.3e})");
}

/// T3: under `iiv_on_ruv = ETA_RUV`, `p_obs` at `η_r = 0.5` equals `p_obs` at `η_r = 0` with σ
/// scaled by `e^0.5` (an SD: the variance scales by `e^{2η_r}`). Straddle: at `η_r = 0.5` vs
/// `η_r = 0` at the same σ they must differ. Dies when `residual_var_scale` is dropped from the
/// closure.
#[test]
fn ekf_p_obs_reads_the_iiv_on_ruv_scale() {
    let params = "  omega ETA_RUV ~ 0.1\n  sigma PROP_ERR ~ 0.1 (sd)\n";
    let m = model(params, "DV ~ proportional(PROP_ERR)\n  iiv_on_ruv = ETA_RUV");
    assert_eq!(m.residual_error_eta, Some(3), "premise: η_r is the fourth BSV η");
    let s = subject_for(&m);
    let sigma = m.default_params.sigma.values.clone();
    let scaled: Vec<f64> = sigma.iter().map(|v| v * 0.5f64.exp()).collect();
    let at = |er: f64| [ETA[0], ETA[1], ETA[2], er];
    let a = p_obs(&m, &s, &at(0.5), &sigma);
    let want = p_obs(&m, &s, &at(0.0), &scaled);
    let control = worst_rel(&a[1..], &p_obs(&m, &s, &at(0.0), &sigma)[1..]);
    let gap = worst_rel(&a, &want);
    eprintln!("T3 iiv_on_ruv: gap {gap:.3e}, straddle control {control:.3e}");
    // `exp(2·0.5)` against `(e^0.5)²`: a few ULP apart, not bits.
    assert!(gap <= 1e-12, "iiv_on_ruv: {gap:.3e}");
    assert!(control > 1e-3, "straddle: η_r must move p_obs ({control:.3e})");
}

/// A 1-state linear SDE (`d/dt(central) = −ke·central`, bolus 100 at 0, diffusion `q`), whose
/// filter is exact in closed form: between records the mean decays, `x ← x·e^{−keΔ}`, and
/// `P ← P·e^{−2keΔ} + q/(2ke)·(1 − e^{−2keΔ})` (the scalar Riccati solution); at a record
/// `y` with `R = r(x)` the gain `K = P/(P + R)` moves the mean, `x ← x + K·(y − x)`, and
/// `P⁺ = P·R/(P + R)` (#1285). Returns the pre-update `(x, P)` at each record — computed
/// here, outside both engines.
fn riccati_closed_form(
    ke: f64, q: f64, times: &[f64], ys: &[f64], r: impl Fn(f64) -> f64,
) -> (Vec<f64>, Vec<f64>) {
    let (mut x, mut p, mut t0) = (100.0f64, 0.0f64, 0.0f64);
    let (mut xs, mut ps) = (Vec::new(), Vec::new());
    for (&t, &y) in times.iter().zip(ys) {
        x *= (-ke * (t - t0)).exp();
        let d = (-2.0 * ke * (t - t0)).exp();
        p = p * d + q / (2.0 * ke) * (1.0 - d);
        xs.push(x);
        ps.push(p);
        let rv = r(x);
        x += p / (p + rv) * (y - x);
        p = p * rv / (p + rv);
        t0 = t;
    }
    (xs, ps)
}

fn linear_sde(params: &str, error: &str) -> (CompiledModel, Subject) {
    let src = format!(
        "[parameters]\n  theta TVCL(5.0, 0.1, 50.0)\n  theta TVV(100.0, 1.0, 500.0)\n  \
         omega ETA_CL ~ 0.09\n{params}[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  \
         V = TVV\n[structural_model]\n  ode(obs_cmt=central, states=[central])\n[odes]\n  \
         d/dt(central) = -(CL/V) * central\n[diffusion]\n  central ~ 20.0\n[error_model]\n  \
         {error}\n"
    );
    let mut m = parse_model_string(&src).expect("parse");
    m.ode_spec.as_mut().unwrap().solver_opts.reltol = 1e-12;
    m.ode_spec.as_mut().unwrap().solver_opts.abstol = 1e-12;
    assert!(m.is_sde());
    let times = [1.0, 4.0, 8.0];
    let s = Subject {
        id: "1".to_string(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: times.to_vec(),
        observations: vec![90.0, 80.0, 65.0],
        obs_cmts: vec![1; 3],
        cens: vec![0; 3],
        ..Default::default()
    };
    (m, s)
}

/// T4: the filter against the closed-form recursion, for the three row terms the plain
/// `residual_variance` dropped — a `power` exponent (`R = σ²·f`), `block_sigma`'s ρ
/// (`R = σp²f² + 2ρσpσa·f + σa²`), and a θ-dependent magnitude (`R = (1.7·σ·f)²`). Each case's
/// control is the closed form with that term removed, which is what the pre-#3126 filter
/// computed: it must be farther from the filter than the bound. Dies when the exponent, ρ or
/// the row is dropped, each separately.
#[test]
fn ekf_p_obs_matches_the_closed_form_riccati_per_row_term() {
    let ke = 0.05;
    let times = [1.0, 4.0, 8.0];
    let cases: [(&str, &str, &str, Box<dyn Fn(f64) -> f64>, Box<dyn Fn(f64) -> f64>); 3] = [
        (
            "power",
            "  theta POW(0.5, 0.1, 2.0) FIX\n  sigma PROP_ERR ~ 0.1 (sd)\n",
            "DV ~ power(PROP_ERR, POW)",
            Box::new(|f| 0.01 * f),
            Box::new(|f| 0.01 * f * f),
        ),
        (
            "block_sigma",
            // σp = 0.1, σa = 8, ρ = 0.8: σp·f ≈ σa over these predictions (f ≈ 67–95), so
            // the cross term 2ρσpσa·f is ~40% of R rather than a rounding of it.
            "  block_sigma (PROP_ERR, ADD_ERR) = [0.01, 0.64, 64.0]\n",
            "DV ~ combined(PROP_ERR, ADD_ERR)",
            Box::new(|f| 0.01 * f * f + 2.0 * 0.64 * f + 64.0),
            Box::new(|f| 0.01 * f * f + 64.0),
        ),
        (
            "magnitude",
            "  theta THM(1.7, 0.1, 5.0) FIX\n  sigma PROP_ERR ~ 0.1 (sd)\n",
            "DV ~ proportional(PROP_ERR * THM)",
            Box::new(|f| (1.7 * 0.1 * f) * (1.7 * 0.1 * f)),
            Box::new(|f| (0.1 * f) * (0.1 * f)),
        ),
    ];
    for (name, params, error, r, r_old) in cases {
        let (m, s) = linear_sde(params, error);
        let got = p_obs(&m, &s, &[0.0], &m.default_params.sigma.values);
        let want = riccati_closed_form(ke, 20.0, &times, &s.observations, &r).1;
        let old = riccati_closed_form(ke, 20.0, &times, &s.observations, &r_old).1;
        let gap = worst_rel(&got, &want);
        let control = worst_rel(&got, &old);
        eprintln!("T4 {name}: gap {gap:.3e}, pre-#3126 control {control:.3e}, {got:?}");
        // The filter's Crank–Nicolson Riccati step is the floor (`ekf.rs`'s free-drift test
        // measured 2.7e-5..5e-5 at these times). Measured (macOS arm64): gap 4.95e-5 in all
        // three cases, at the first record's free drift; pre-#3126 controls 2.4e-1 (power),
        // 5.5e-2 (block_sigma), 1.2e-1 (magnitude). Bound 2e-4: 4x the floor, and each
        // control at least 27x it.
        assert!(gap < 2e-4, "{name}: {gap:.3e}");
        assert!(control > 10.0 * 2e-4, "{name}: the term must be live ({control:.3e})");
    }
}

/// T5: with no row, no ρ and no `iiv_on_ruv`, the filter's `R` and `p_obs` are bit-identical to
/// the pre-#3126 formula — the public `ode_predictions_ekf_with_diffusion` fed
/// `residual_variance(error_model, f, σ)`, the closure `ekf_rows` used to pass. Proportional
/// and diagonal combined.
///
/// `R` is asserted directly, over a sweep of `f`: a 1-ULP change in `R` does not reach `p_obs`
/// here (`P ≪ R`, so `P·R/(P + R)` rounds it away), which is how a plain path routed through
/// `variance_at_scaled` with an all-ones row (`((f·f)·σ)·σ` against the legacy `(f·σ)·(f·σ)`)
/// survived the `p_obs`-only version of this test in the mutation sweep. The straddle asserts
/// that spelling really differs at some swept `f`, so the bit assertion can fail.
#[test]
fn ekf_p_obs_plain_path_is_bit_identical_to_the_pre_3126_formula() {
    for (params, error) in [
        ("  sigma PROP_ERR ~ 0.1 (sd)\n", "DV ~ proportional(PROP_ERR)"),
        (
            "  sigma PROP_ERR ~ 0.1 (sd)\n  sigma ADD_ERR ~ 0.3 (sd)\n",
            "DV ~ combined(PROP_ERR, ADD_ERR)",
        ),
    ] {
        let m = model(params, error);
        let s = subject_for(&m);
        let p = &m.default_params;
        let got = p_obs(&m, &s, &ETA, &p.sigma.values);
        let ode = m.ode_spec.as_ref().unwrap();
        let mut diffusion = vec![0.0; ode.n_states];
        let start = m.diffusion_theta_start.unwrap();
        for (k, &i) in m.diffusion_state_indices.iter().enumerate() {
            diffusion[i] = p.theta[start + k].max(0.0);
        }
        let pk = (m.pk_param_fn)(&p.theta, &ETA, &s.covariates, 0.0);
        let em = m.error_model;
        let (_, want) =
            crate::ode::ode_predictions_ekf_with_diffusion(ode, &pk.values, &s, &diffusion, |f| {
                crate::stats::residual_error::residual_variance(em, f, &p.sigma.values)
            });
        assert_eq!(got, want, "{error}");
        assert!(got[1..].iter().all(|v| *v > 0.0));
        let sig = &p.sigma.values;
        let mut differs = false;
        for k in 0..200 {
            let f = 0.37 + 0.913 * k as f64;
            let r = row_residual_variance(&m, 1, f, sig, &[], None, 1.0);
            let legacy = crate::stats::residual_error::residual_variance(em, f, sig);
            assert_eq!(r.to_bits(), legacy.to_bits(), "{error}: R at f = {f}");
            let all_ones = m.error_spec.variance_at_scaled(1, f, sig, &[], &[]);
            differs |= all_ones.to_bits() != legacy.to_bits();
        }
        assert!(differs, "{error}: straddle — the all-ones spelling must differ somewhere");
    }
}

/// T9a: the whole subject objective (`individual_nll`, prior + data term with `V = v_resid +
/// p_obs`) at fixed η agrees on both degenerate pairs of the issue — `proportional(S*2)` at σ
/// vs `proportional(S)` at 2σ, and `additive(S) weight = W` (W ≡ 2) vs `additive` at 2S. The
/// scoring already applied the row before #3126, so only the filter's `R` moved these; at the
/// CLI the same pairs were 3.60 and 1.04 OFV apart. Dies when the row is dropped from the value
/// closure.
#[test]
fn individual_nll_agrees_on_the_degenerate_row_pairs() {
    for (sig, a_err, b_err) in [
        (
            "  sigma PROP_ERR ~ 0.1 (sd)\n",
            "DV ~ proportional(PROP_ERR * 2)",
            "DV ~ proportional(PROP_ERR)",
        ),
        (
            "  sigma ADD_ERR ~ 0.5 (sd)\n",
            "DV ~ additive(ADD_ERR) weight = W\n[covariates]\n  W continuous",
            "DV ~ additive(ADD_ERR)",
        ),
    ] {
        let a = model(sig, a_err);
        let b = model(sig, b_err);
        let s = subject_for(&b);
        let p = &a.default_params;
        let doubled: Vec<f64> = p.sigma.values.iter().map(|v| 2.0 * v).collect();
        let la = individual_nll(&a, &s, &p.theta, &ETA, &p.omega, &p.sigma.values);
        let lb = individual_nll(&b, &s, &p.theta, &ETA, &p.omega, &doubled);
        assert!(la.is_finite() && lb.is_finite());
        eprintln!("T9a {a_err}: {la} vs {lb} (|Δ| {:.3e})", (la - lb).abs());
        // Measured (macOS arm64): |Δ| 0 on both pairs; with the row dropped from the filter's
        // `R`, 4.4e-4 on the magnitude pair.
        assert!((la - lb).abs() <= 1e-12 * lb.abs().max(1.0), "{a_err}: {la} vs {lb}");
    }
}

/// The other three `ekf_rows` callers on the same degenerate pair (review round 1, finding
/// 1): the IOV linearized FOCEI marginal (`foce_subject_nll_iov_cov` →
/// `foce_subject_nll_iov_linearized_split`), the IOV inner objective (`individual_nll_iov` →
/// `individual_nll_iov_frozen_in`) and the post-fit per-record terms
/// (`conditional_obs_neg2ll_terms`). Each passes its own magnitude matrix and pairs to the
/// filter; dropping them at one call site left every other test green. Asserted per caller,
/// so the failure names the one that drifted. Dies when any of the three passes `&[], None`.
#[test]
fn iov_and_postfit_callers_read_the_row() {
    let iov = |sig: &str, err: &str| {
        let src = sde_src(&format!("  kappa KAPPA_CL ~ 0.04\n{sig}"), err)
            .replace("CL = TVCL * exp(ETA_CL)", "CL = TVCL * exp(ETA_CL + KAPPA_CL)")
            + "[fit_options]\n  iov_column = OCC\n";
        let m = parse_model_string(&src).expect("parse");
        assert!(m.is_sde() && m.n_kappa == 1, "premise: an IOV SDE model");
        m
    };
    let sig = "  sigma PROP_ERR ~ 0.1 (sd)\n";
    let a = iov(sig, "DV ~ proportional(PROP_ERR * 2)");
    let b = iov(sig, "DV ~ proportional(PROP_ERR)");
    let mut s = subject_for(&b);
    s.occasions = s.obs_times.iter().map(|&t| if t < 12.0 { 1 } else { 2 }).collect();
    s.dose_occasions = vec![1, 2];
    let p = &a.default_params;
    let oi = p.omega_iov.as_ref().expect("Ω_IOV");
    let sa = p.sigma.values.clone();
    let sb: Vec<f64> = sa.iter().map(|v| 2.0 * v).collect();
    let kappas = vec![DVector::from_vec(vec![0.05]), DVector::from_vec(vec![-0.04])];
    let eta = DVector::from_vec(ETA.to_vec());
    // The η-Jacobian of the predictions (`n_obs × n_eta`): any fixed matrix serves, as both
    // spellings receive the same one.
    let h = DMatrix::from_fn(s.obs_times.len(), 3, |j, c| 0.1 * (j + 1) as f64 - 0.05 * c as f64);
    let close = |x: f64, y: f64| {
        x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-12 * y.abs().max(1.0)
    };

    let marg = |m: &CompiledModel, sig: &[f64]| {
        let cov = m.residual_cov_theta(&p.theta);
        foce_subject_nll_iov_cov(m, &s, &p.theta, &eta, &h, &p.omega, sig, cov, true, &kappas, oi)
    };
    let (ma, mb) = (marg(&a, &sa), marg(&b, &sb));
    eprintln!("IOV marginal: {ma} vs {mb}");
    assert!(close(ma, mb), "IOV linearized marginal drops the row: {ma} vs {mb}");

    let ks: Vec<Vec<f64>> = kappas.iter().map(|k| k.as_slice().to_vec()).collect();
    let inner = |m: &CompiledModel, sig: &[f64]| {
        individual_nll_iov(m, &s, &p.theta, &ETA, &ks, &p.omega, Some(oi), sig)
    };
    let (ia, ib) = (inner(&a, &sa), inner(&b, &sb));
    eprintln!("IOV inner: {ia} vs {ib}");
    assert!(close(ia, ib), "IOV inner objective drops the row: {ia} vs {ib}");

    // Post-fit terms, on the non-IOV pair (the caller does not branch on IOV).
    let a1 = model(sig, "DV ~ proportional(PROP_ERR * 2)");
    let b1 = model(sig, "DV ~ proportional(PROP_ERR)");
    let s1 = subject_for(&b1);
    let ipreds = model_predictions(&b1, &s1, &p.theta, &ETA);
    let terms = |m: &CompiledModel, sig: &[f64]| {
        let cov = m.residual_cov_theta(&p.theta);
        conditional_obs_neg2ll_terms(m, &s1, &p.theta, &ipreds, &ETA, sig, cov)
    };
    let (ta, tb) = (terms(&a1, &sa), terms(&b1, &sb));
    eprintln!("post-fit terms: {ta:?} vs {tb:?}");
    assert_eq!(ta.len(), tb.len());
    for (j, (x, y)) in ta.iter().zip(&tb).enumerate() {
        assert!(
            close(*x, *y),
            "conditional_obs_neg2ll_terms drops the row at record {j}: {x} vs {y}"
        );
    }
}

/// #1285's straddle: two subjects with the same residuals about the ODE path in magnitude,
/// and different autocorrelation (`+a, +a, +a` against `+a, −a, +a`). On this linear model
/// with an additive `R` the filter's `p_obs` does not depend on the data, so the
/// variance-inflated objective that scored `y − f_ode` against `R + P` gives the pair **the
/// same** value — it could not see the serial correlation the `[diffusion]` term models. The
/// state-space objective scores the innovations `y − ŷ`, where `ŷ` carries the previous
/// records' corrections, so a persistent deviation is predicted and an alternating one is not:
/// the pair must differ.
///
/// Measured (macOS arm64): old form 14.1626 for both (bit-equal); `individual_nll` 5.355
/// (persistent) against 6.962 (alternating), a gap of 1.61. Bound: a gap above 1. Mutation: deleting the mean correction in `kalman_update`
/// makes the new pair equal and fails the second assertion.
#[test]
fn ekf_objective_sees_autocorrelation_the_variance_inflated_one_did_not() {
    let (m, base) = linear_sde("  sigma ADD_ERR ~ 2.0 (sd)\n", "DV ~ additive(ADD_ERR)");
    let p = &m.default_params;
    let ode: Vec<f64> = base.obs_times.iter().map(|t| 100.0 * (-0.05 * t).exp()).collect();
    let with = |signs: [f64; 3]| {
        let mut s = base.clone();
        s.observations = ode.iter().zip(signs).map(|(f, g)| f + 6.0 * g).collect();
        s
    };
    let (a, b) = (with([1.0, 1.0, 1.0]), with([1.0, -1.0, 1.0]));
    let rows = |s: &Subject| p_obs(&m, s, &[0.0], &p.sigma.values);
    let (pa, pb) = (rows(&a), rows(&b));
    // Premise: on a linear additive model `p_obs` sees the data through the solver's steps alone.
    pa.iter().zip(&pb).for_each(|(a, b)| assert_relative_eq!(a, b, max_relative = 1e-9));
    let r = p.sigma.values[0] * p.sigma.values[0];
    let old = |s: &Subject, pv: &[f64]| -> f64 {
        s.observations
            .iter()
            .zip(&ode)
            .zip(pv)
            .map(|((y, f), pj)| (r + pj).ln() + (y - f).powi(2) / (r + pj))
            .sum()
    };
    let (oa, ob) = (old(&a, &pa), old(&b, &pb));
    let na = individual_nll(&m, &a, &p.theta, &[0.0], &p.omega, &p.sigma.values);
    let nb = individual_nll(&m, &b, &p.theta, &[0.0], &p.omega, &p.sigma.values);
    eprintln!("#1285 straddle: old {oa} / {ob}, new {na} / {nb}");
    assert!(na.is_finite() && nb.is_finite(), "{na} {nb}");
    assert!((oa - ob).abs() <= 1e-12 * oa.abs(), "the old form is blind: {oa} vs {ob}");
    assert!((na - nb).abs() > 1.0, "the filter must see the autocorrelation: {na} vs {nb}");
    assert!(na < nb, "a persistent deviation is the one the filter predicts: {na} vs {nb}");
}
