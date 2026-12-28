#![allow(unexpected_cfgs)]
#[allow(unused_imports)]
use ferx_model::internal::*;

use super::*;

/// The objective-stall predicate for a test that exercises an *exact* objective: the
/// historical `enable_stall = false`, spelled as the predicate the cores now take. A test
/// that wants the stop on passes its own closure.
fn never_stall(_: &[f64]) -> bool {
    false
}
use std::collections::HashMap;
#[cfg(profiling_allocations)]
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicUsize, Ordering},
};

#[cfg(profiling_allocations)]
struct CountingAllocator;

#[cfg(profiling_allocations)]
static ALLOCATION_CALLS: AtomicUsize = AtomicUsize::new(0);
#[cfg(profiling_allocations)]
static ALLOCATED_BYTES: AtomicUsize = AtomicUsize::new(0);

#[cfg(profiling_allocations)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATION_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATION_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(new_size, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
#[cfg(profiling_allocations)]
static TEST_ALLOCATOR: CountingAllocator = CountingAllocator;

/// An endpoint-only mixed-effects CTMM (#759): no `[structural_model]`, so no Gaussian
/// data term and no PK provider — the inner objective is `½(η'Ω⁻¹η + log|Ω|) + D_ctmm(η)`.
#[cfg(feature = "markov")]
mod ctmm_inner {
    use crate::types::{ObsRecord, Subject};
    #[allow(unused_imports)]
    use ferx_model::internal::*;

    const MIXED_CTMM: &str = crate::test_models::MODEL_1;

    fn subject() -> Subject {
        Subject {
            id: "1".into(),
            obs_records: [(0.0, 0), (1.0, 0), (2.3, 1), (3.1, 1), (5.0, 0)]
                .iter()
                .map(|&(time, state)| ObsRecord::DiscreteState {
                    time,
                    raw_time: time,
                    state,
                    cmt: 5,
                })
                .collect(),
            ..Default::default()
        }
    }

    /// The route must actually change. Before #759 every subject with `obs_records`
    /// declined the analytic inner gradient outright, so this predicate was `false` and
    /// the EBE search finite-differenced the whole objective.
    #[test]
    fn endpoint_only_ctmm_reports_and_takes_the_analytic_inner_route() {
        let model = crate::parser::model_parser::parse_model_string(MIXED_CTMM).unwrap();
        // Model-level: what `build_info::gradient_method_inner` reports.
        assert!(
            super::super::analytic_inner_grad_supported_model(&model),
            "an endpoint-only CTMM must report an analytic inner gradient"
        );
        // Subject-level: what `find_ebe` actually runs.
        assert!(
            super::super::analytic_inner_grad_supported(&model, &subject()),
            "a CTMM subject must now take the analytic inner route"
        );
    }

    /// An endpoint-only CTMM whose generator has **no** dual-evaluable program (the shape of
    /// a hand-built Rust-closure endpoint: a parsed one always has it) must stay on FD, on *both* the model-level predicate `build_info` reports and the per-subject gate
    /// `find_ebe` runs. The two must agree, or the fit reports a gradient method it does not
    /// use. (A wide generator no longer lacks one — the η-only dual has no width cap — so
    /// the program is removed here explicitly; `a_wide_ctmm_generator_is_served` is the
    /// other side.)
    ///
    /// This pins the ordering inside `analytic_inner_grad_supported`: the survival-record
    /// guard runs first and rejects a program-less CTMM subject, so it never reaches the
    /// `obs_times.is_empty()` branch (which would otherwise wave it through on the
    /// strength of having no Gaussian block). Swap those two and this test fails.
    #[test]
    fn program_less_endpoint_only_ctmm_stays_fd() {
        let mut model =
            crate::parser::model_parser::parse_model_string(&wide_ctmm_src()).expect("parse");
        for ep in model.endpoints.values_mut() {
            if let crate::types::EndpointLikelihood::Ctmm { generator_program, .. } = ep {
                *generator_program = None;
            }
        }
        assert!(
            !super::super::analytic_inner_grad_supported_model(&model),
            "a CTMM without a generator program must report FD"
        );
        assert!(
            !super::super::analytic_inner_grad_supported(&model, &subject()),
            "…and must actually take FD, not fall through the no-Gaussian-block branch"
        );
    }

    /// A generator over 25 θ and one η — past the old 24-axis first-order cap — is served:
    /// the η-gradient runs on a dual over η alone, θ adding no lanes.
    #[test]
    fn a_wide_ctmm_generator_is_served() {
        let model =
            crate::parser::model_parser::parse_model_string(&wide_ctmm_src()).expect("parse");
        assert_eq!(model.n_theta + model.n_eta, 26);
        assert!(super::super::analytic_inner_grad_supported_model(&model));
        assert!(super::super::analytic_inner_grad_supported(&model, &subject()));
        let theta = &model.default_params.theta;
        let (_, g) =
            crate::markov::endpoint::ctmm_subject_eta_grad(&model, &subject(), theta, &[0.1])
                .expect("served");
        assert!(g[0].is_finite());
    }

    fn wide_ctmm_src() -> String {
        let n_th = 25;
        let mut src = String::from("[parameters]\n");
        for i in 1..=n_th {
            src += &format!("  theta T{i}(0.1, -6.0, 3.0)\n");
        }
        src += "  omega ETA_Q ~ 0.1\n[markov_model]\n  type   = ctmm\n  cmt    = 5\n  \
                    states = [awake=0, asleep=1]\n  transition awake  -> asleep = exp(ETA_Q + ";
        src += &(1..=n_th).map(|i| format!("T{i}")).collect::<Vec<_>>().join(" + ");
        src += ")\n  transition asleep -> awake  = exp(T1)\n";
        src
    }

    /// The whole inner gradient — prior + CTMM data term — against a central difference
    /// of `individual_nll`, the exact objective the EBE search minimizes. This is the
    /// contract that matters: the two must agree, or BFGS converges on one function
    /// while descending another.
    #[test]
    fn analytic_inner_gradient_matches_fd_of_individual_nll() {
        let model = crate::parser::model_parser::parse_model_string(MIXED_CTMM).unwrap();
        let subject = subject();
        let params = &model.default_params;
        let theta = &params.theta;

        for &eta0 in &[-0.4_f64, 0.0, 0.55] {
            let err_keys = model.error_spec.obs_keys(&subject);
            let g = super::super::analytic_eta_nll_gradient_with_schedule(
                &model,
                &subject,
                theta,
                &[eta0],
                &params.omega,
                &params.sigma.values,
                model.residual_cov_at(params),
                None,
                None,
                err_keys.as_ref(),
                &mut Vec::new(),
                &mut nalgebra::DVector::zeros(model.n_eta),
                &mut nalgebra::DVector::zeros(model.n_eta),
                None,
            )
            .expect("endpoint-only CTMM is in analytic scope");

            let nll = |e: f64| {
                crate::stats::likelihood::individual_nll(
                    &model,
                    &subject,
                    theta,
                    &[e],
                    &params.omega,
                    &params.sigma.values,
                )
            };
            let h = 1e-6;
            let fd = (nll(eta0 + h) - nll(eta0 - h)) / (2.0 * h);
            assert!((g[0] - fd).abs() < 1e-6, "η = {eta0}: analytic {}, FD {fd}", g[0]);
        }
    }
}

/// The M3 censored coefficient `∂/∂f[−logΦ((y−f)/√v)]` must equal a central
/// finite difference of that data term — across additive (`dv_df = 0`) and
/// f-dependent (`dv_df ≠ 0`, e.g. proportional/combined) variance, and across
/// the regimes `f < LLOQ`, `f ≈ LLOQ`, and `f ≫ LLOQ` (deep tail, where the
/// inverse Mills ratio's log-domain evaluation matters).
#[test]
fn m3_censored_dterm_df_matches_fd() {
    // Per-row censored data term −logΦ(z), z = (y−f)/√v(f), with v(f) a
    // generic affine-in-f² residual variance: v = sig_add² + (sig_prop·f)².
    let term = |y: f64, f: f64, sig_add: f64, sig_prop: f64| -> f64 {
        let v = sig_add * sig_add + sig_prop * sig_prop * f * f;
        let z = (y - f) / v.sqrt();
        -crate::stats::special::log_normal_cdf(z)
    };
    let lloq = 1.0_f64;
    let cases = [
        // (f, sig_add, sig_prop)
        (0.6, 0.2, 0.0),  // additive, f below LLOQ
        (1.0, 0.2, 0.0),  // additive, f at LLOQ
        (0.8, 0.0, 0.25), // proportional, dv_df ≠ 0
        (0.7, 0.15, 0.2), // combined, dv_df ≠ 0
        (3.0, 0.2, 0.0),  // f ≫ LLOQ: deep tail (Φ(z)→0)
    ];
    for (f, sig_add, sig_prop) in cases {
        let v = sig_add * sig_add + sig_prop * sig_prop * f * f;
        let dv_df = 2.0 * sig_prop * sig_prop * f; // ∂v/∂f
        let analytic = m3_censored_dterm_df(lloq, f, v, dv_df, 1);
        // `normal_cdf` is a rational approximation (~1.5e-7 abs error); a tiny
        // FD step amplifies that noise (noise/h), so use a moderate step where
        // truncation and approximation error both sit well under the band.
        let h = 1e-3;
        let fd = (term(lloq, f + h, sig_add, sig_prop) - term(lloq, f - h, sig_add, sig_prop))
            / (2.0 * h);
        assert!(
            (analytic - fd).abs() < 1e-3 * (1.0 + fd.abs()),
            "f={f}, sig_add={sig_add}, sig_prop={sig_prop}: analytic {analytic} vs FD {fd}"
        );
    }
}

/// #2772 on the inner gradient's censored row (`residual_inner_obs`): `coef = h·m` and the
/// `iiv_on_ruv` column `h·z`. Past `h = φ/Φ`'s underflow both limits are `0`, but at a limit
/// far enough out that `z = +∞` the factors are infinite, and `0·∞` was `NaN`. Both tails,
/// plus the `±1e300` row, where `z` is still finite. Both rows are past `h`'s underflow, so
/// the oracle is the exact limit `0`, not the `±1e300` row.
#[test]
fn residual_inner_obs_is_zero_where_inv_mills_underflows() {
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(0.2,0.001,10.0)\n  theta TVV(10.0,0.1,500.0)\n  omega ETA_CL ~ 0.09\n  omega ETA_RUV ~ 0.05\n  sigma PROP_ERR ~ 0.2 (sd)\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n[structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ proportional(PROP_ERR)\n  iiv_on_ruv = ETA_RUV\n",
    )
    .expect("parse");
    let sigma = &model.default_params.sigma.values;
    let (f, ruv_scale) = (1.0, 1.1);
    let v = ruv_scale * model.residual_variance_at(1, f, sigma);
    let d = ruv_scale * model.error_spec.dvar_df(1, f, sigma);
    for (near, far, cens) in [(1e300, 1e308, 1), (-1e300, -1e308, -1)] {
        let (_, z, _) = crate::stats::special::m3_censored_kernel(near, f, v, d, cens);
        assert!(z.is_finite(), "control {near:e}: z={z}");
        let (h, z, m) = crate::stats::special::m3_censored_kernel(far, f, v, d, cens);
        assert!(h == 0.0 && z == f64::INFINITY && m.is_infinite(), "{far:e}: z={z}, m={m}");
        for y in [near, far] {
            let (coef, ruv_term, ..) = residual_inner_obs(
                &model, 1, y, f, sigma, None, ruv_scale, true, cens, None, 0.0, None,
            )
            .expect("positive variance");
            assert!(coef == 0.0, "h·m at y={y:e}, cens={cens}: {coef}");
            assert!(ruv_term == 0.0, "h·z at y={y:e}, cens={cens}: {ruv_term}");
        }
    }
}

/// The variance the gradient pass hands to the objective's sum is the whole of the row's: the
/// residual one under its random effect's scale, plus a stochastic state's. Mutation: without the
/// latter.
#[test]
fn residual_inner_obs_returns_the_rows_whole_variance() {
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(0.2,0.001,10.0)\n  theta TVV(10.0,0.1,500.0)\n  omega ETA_CL ~ 0.09\n  omega ETA_RUV ~ 0.05\n  sigma PROP_ERR ~ 0.2 (sd)\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n[structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ proportional(PROP_ERR)\n  iiv_on_ruv = ETA_RUV\n",
    )
    .expect("parse");
    let sigma = &model.default_params.sigma.values;
    let (.., v) =
        residual_inner_obs(&model, 1, 2.1, 2.0, sigma, None, 1.5, true, 0, None, 0.25, None)
            .expect("positive variance");
    let want = 1.5 * 0.04 * 4.0 + 0.25;
    assert!((v - want).abs() < 1e-15, "{v} vs {want}");
}

#[test]
fn find_ebe_uses_fd_h_matrix_when_inner_gradient_forced_fd() {
    use crate::parser::model_parser::parse_model_string;

    let mut model = parse_model_string(
        r#"
[parameters]
  theta TVCL(0.15, 0.01, 10.0)
  theta TVV(5.0, 0.1, 100.0)
  theta TVIMAX(-0.3, -10.0, 10.0)
  theta TVTI50(100.0, 1.0, 700.0)
  theta TVHILL(3.0, 0.1, 10.0)
  omega ETA_CL ~ 0.1
  omega ETA_V  ~ 0.01
  sigma PROP_ERR ~ 0.04

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  IMAX = TVIMAX
  TI50 = TVTI50
  HILL = TVHILL

[structural_model]
  ode(obs_cmt=central, states=[central])

[odes]
  d/dt(central) = -(CL * exp(IMAX * TIME^HILL / (TI50^HILL + TIME^HILL)) / V) * central

[scaling]
  obs_scale = V

[error_model]
  DV ~ proportional(PROP_ERR)

[fit_options]
  gradient = fd
"#,
    )
    .expect("parse");
    model.gradient_method = GradientMethod::Fd;

    let subject = Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 200.0, 1, 9600.0, false, 0.0)],
        obs_times: vec![20.0],
        observations: vec![12.0],
        obs_cmts: vec![1],
        cens: vec![0],
        ..Default::default()
    };

    let result = find_ebe(&model, &subject, &model.default_params, 50, 1e-5, None, None, 0);

    assert!(
        result.h_matrix.iter().all(|v| v.is_finite()),
        "forced-FD inner route must not consume a non-finite analytic h_matrix: {:?}",
        result.h_matrix
    );
}

/// End-to-end: the analytic M3 inner η-gradient must match a central finite
/// difference of the inner objective (`individual_nll_into_with_schedule`,
/// which carries the `−2·logΦ(z)` censored term) on the real warfarin BLOQ
/// model + data — exercising the full wiring (provider, cens lookup, coef
/// dispatch), not just the isolated coefficient.
#[test]
fn analytic_inner_gradient_m3_matches_fd_on_warfarin_bloq() {
    use std::cell::RefCell;
    use std::path::Path;
    let model =
        crate::parser::model_parser::parse_model_file(Path::new("examples/warfarin_bloq.ferx"))
            .expect("warfarin BLOQ model parses");
    assert!(matches!(model.bloq_method, crate::types::BloqMethod::M3), "model must be M3");
    let pop =
        crate::io::datareader::read_nonmem_csv(Path::new("data/warfarin_bloq.csv"), None, None)
            .expect("warfarin BLOQ data loads");
    let subject = pop
        .subjects
        .iter()
        .find(|s| s.cens.iter().any(|&c| c != 0))
        .expect("at least one subject with a censored row");

    let theta = &model.default_params.theta;
    let omega = &model.default_params.omega;
    let sigma = &model.default_params.sigma.values;
    let eta = vec![0.12, -0.05, 0.2];

    let analytic = analytic_eta_nll_gradient(&model, subject, theta, &eta, omega, sigma)
        .expect("analytic M3 inner gradient must be supported");

    let scratch = RefCell::new(pk::EventPkParams::with_capacity_for(subject));
    let obj = |e: &[f64]| -> f64 {
        let mut s = scratch.borrow_mut();
        individual_nll_into_with_schedule(
            &model,
            subject,
            theta,
            e,
            omega,
            sigma,
            &model.residual_correlations,
            &mut s,
            None,
        )
    };
    let fd = gradient_fd(&obj, &eta, model.n_eta);

    for k in 0..model.n_eta {
        assert!(
            (analytic[k] - fd[k]).abs() < 1e-4 * (1.0 + fd[k].abs()),
            "η[{k}]: analytic {} vs FD {}",
            analytic[k],
            fd[k]
        );
    }
}

/// #958, as reported: a two-state target-binding ODE with a **parameter-
/// dependent initial condition** (`init(RTOT) = RBASE`) and a `sqrt` binding
/// quadratic in the RHS, observed at two endpoints under proportional error.
/// The analytic ODE inner η-gradient must match a central FD of `individual_nll`
/// at a non-zero η that pushes the drug endpoint's late sample into the
/// variance floor. This is the exact scenario the issue bisected to; the raw
/// four-cell design isolates it to `init(θ)` + `sqrt`, but the mechanism is the
/// floor-unaware `∂R/∂f`, so the reproduction is the analytic-vs-FD inner
/// gradient here (the prediction sensitivities themselves were never wrong).
#[test]
fn analytic_inner_gradient_ode_init_theta_sqrt_matches_fd() {
    use std::cell::RefCell;
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta KEL(0.05,0.001,10)\n  theta VC(5,0.5,100)\n  theta RBASE(20,1,400)\n  theta KINT(0.2,0.001,20)\n  theta KDEG(0.02,0.0001,5)\n  theta KM(10,0.1,1000)\n  omega IIV_KEL   ~ 0.09\n  omega IIV_RBASE ~ 0.09\n  sigma PROP_DRUG ~ 0.15 (sd)\n  sigma PROP_TGT  ~ 0.15 (sd)\n[individual_parameters]\n  KEL   = KEL * exp(IIV_KEL)\n  RBASE = RBASE * exp(IIV_RBASE)\n  VC    = VC\n  KINT  = KINT\n  KDEG  = KDEG\n  KM    = KM\n  KSYN  = RBASE * KDEG\n[structural_model]\n  ode(states=[CENT, RTOT])\n[odes]\n  init(RTOT) = RBASE\n  ct = CENT / VC\n  bb = ct - RTOT - KM\n  cf = 0.5 * (bb + sqrt(bb*bb + 4*KM*ct))\n  fb = cf / (KM + cf)\n  d/dt(CENT) = -KEL * cf * VC - KINT * fb * RTOT * VC\n  d/dt(RTOT) =  KSYN - KDEG * RTOT - KINT * fb * RTOT\n[scaling]\n  y[CMT=1] = CENT / VC\n  y[CMT=2] = RTOT\n[error_model]\n  CMT=1: DV ~ proportional(PROP_DRUG)\n  CMT=2: DV ~ proportional(PROP_TGT)\n[fit_options]\n  method     = focei\n  ode_reltol = 1e-9\n  ode_abstol = 1e-9\n",
    )
    .expect("parse binding-quadratic ODE with parameter-dependent init");

    // Drug (CMT 1) at 4 times incl. a far-tail sample where drug ~ 0 (floored
    // proportional variance), then total target (CMT 2) at the same times.
    let tms = [1.0, 7.0, 28.0, 120.0];
    let mut obs_times = Vec::new();
    let mut obs_cmts = Vec::new();
    for &t in &tms {
        obs_times.push(t);
        obs_cmts.push(1usize);
    }
    for &t in &tms {
        obs_times.push(t);
        obs_cmts.push(2usize);
    }
    let n = obs_times.len();
    let subject = Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 300.0, 1, 0.0, false, 0.0)],
        obs_times,
        // Rough noise-free-ish values; exact magnitudes are immaterial — the
        // analytic gradient is checked against FD of the objective on the SAME
        // data, so the assertion is a self-consistency (gradient-path) check.
        observations: vec![
            30.0, 5.0, 0.5, 0.0, // drug
            16.0, 10.0, 6.0, 15.0, // target
        ],
        obs_cmts,
        cens: vec![0; n],
        occasions: vec![1; n],
        ..Default::default()
    };

    let theta = &model.default_params.theta;
    let omega = &model.default_params.omega;
    let sigma = &model.default_params.sigma.values;
    let eta = vec![0.5, -0.15];

    // Precondition: the drug tail sample really does hit the variance floor.
    let preds = crate::pk::compute_predictions_with_tv(&model, &subject, theta, &eta);
    assert!(
        model.residual_variance_at(1, preds[3], sigma) <= 1e-12,
        "drug tail prediction {} must drive its proportional variance to the floor",
        preds[3]
    );

    let analytic = analytic_eta_nll_gradient(&model, &subject, theta, &eta, omega, sigma)
        .expect("analytic ODE inner gradient must be supported");
    let scratch = RefCell::new(pk::EventPkParams::with_capacity_for(&subject));
    let obj = |e: &[f64]| -> f64 {
        let mut s = scratch.borrow_mut();
        individual_nll_into_with_schedule(
            &model,
            &subject,
            theta,
            e,
            omega,
            sigma,
            &model.residual_correlations,
            &mut s,
            None,
        )
    };
    let fd = gradient_fd(&obj, &eta, model.n_eta);
    for k in 0..model.n_eta {
        assert!(
            (analytic[k] - fd[k]).abs() < 1e-3 * (1.0 + fd[k].abs()),
            "η[{k}]: analytic {} vs FD {}",
            analytic[k],
            fd[k]
        );
    }
}

/// Closed-form `iiv_on_ruv` + M3 BLOQ (#4c): the analytic non-IOV inner
/// η-gradient must match central FD of `individual_nll`, exercising the censored
/// `η_ruv` data column `h·z` and the `exp(2·η_ruv)` variance scaling on the
/// censored rows (which previously forced FD).
#[test]
fn analytic_inner_gradient_iiv_on_ruv_m3_matches_fd() {
    use std::cell::RefCell;

    let mut model = crate::parser::model_parser::parse_model_string(
            "[parameters]\n  theta TVCL(0.2,0.001,10.0)\n  theta TVV(10.0,0.1,500.0)\n  theta TVKA(1.5,0.01,50.0)\n  omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.04\n  omega ETA_KA ~ 0.30\n  omega ETA_RUV ~ 0.05\n  sigma PROP_ERR ~ 0.2 (sd)\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)\n[structural_model]\n  pk one_cpt_oral(cl=CL, v=V, ka=KA)\n[error_model]\n  DV ~ proportional(PROP_ERR)\n  iiv_on_ruv = ETA_RUV\n[fit_options]\n  method = focei\n",
        )
        .expect("parse closed-form iiv_on_ruv");
    model.bloq_method = crate::types::BloqMethod::M3;
    assert_eq!(model.residual_error_eta, Some(3));

    let subject = Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![0.5, 1.0, 2.0, 4.0, 8.0, 24.0],
        // The last two rows are below the LLOQ = 2.0 (carried in `observations`).
        observations: vec![8.0, 7.0, 5.0, 3.0, 2.0, 2.0],
        obs_cmts: vec![1; 6],
        cens: vec![0, 0, 0, 0, 1, 1],
        occasions: vec![1; 6],
        ..Default::default()
    };

    let theta = &model.default_params.theta;
    let omega = &model.default_params.omega;
    let sigma = &model.default_params.sigma.values;
    let eta = vec![0.12, -0.05, 0.2, 0.15]; // non-zero η_ruv

    let analytic = analytic_eta_nll_gradient(&model, &subject, theta, &eta, omega, sigma)
        .expect("analytic closed-form M3 + iiv_on_ruv inner gradient");

    let scratch = RefCell::new(pk::EventPkParams::with_capacity_for(&subject));
    let obj = |e: &[f64]| -> f64 {
        let mut s = scratch.borrow_mut();
        individual_nll_into_with_schedule(
            &model,
            &subject,
            theta,
            e,
            omega,
            sigma,
            &model.residual_correlations,
            &mut s,
            None,
        )
    };
    let fd = gradient_fd(&obj, &eta, model.n_eta);
    for k in 0..model.n_eta {
        assert!(
            (analytic[k] - fd[k]).abs() < 1e-4 * (1.0 + fd[k].abs()),
            "η[{k}]: analytic {} vs FD {}",
            analytic[k],
            fd[k]
        );
    }
}

/// ODE counterpart of [`analytic_inner_gradient_m3_matches_fd_on_warfarin_bloq`]:
/// the analytic M3 inner η-gradient produced via the **event-driven ODE
/// sensitivity walk** (not the closed-form provider) must match a central FD of
/// the inner objective on the warfarin BLOQ data — confirming non-IOV ODE+M3 is
/// served analytically on the inner loop (the censored `−logΦ` coefficient rides
/// the same provider-agnostic `apply_*_inner` path as the closed-form engine).
#[test]
fn analytic_inner_gradient_m3_matches_fd_on_warfarin_ode_bloq() {
    use std::cell::RefCell;
    use std::path::Path;
    let model =
        crate::parser::model_parser::parse_model_file(Path::new("examples/warfarin_ode_bloq.ferx"))
            .expect("warfarin ODE BLOQ model parses");
    assert!(matches!(model.bloq_method, crate::types::BloqMethod::M3), "model must be M3");
    assert!(model.is_ode_based(), "model must be on the ODE path for this probe");
    let pop =
        crate::io::datareader::read_nonmem_csv(Path::new("data/warfarin_bloq.csv"), None, None)
            .expect("warfarin BLOQ data loads");
    let subject = pop
        .subjects
        .iter()
        .find(|s| s.cens.iter().any(|&c| c != 0))
        .expect("at least one subject with a censored row");

    let theta = &model.default_params.theta;
    let omega = &model.default_params.omega;
    let sigma = &model.default_params.sigma.values;
    let eta = vec![0.12, -0.05, 0.2];

    let analytic = analytic_eta_nll_gradient(&model, subject, theta, &eta, omega, sigma)
        .expect("analytic M3 inner gradient must be supported on ODE path");

    let scratch = RefCell::new(pk::EventPkParams::with_capacity_for(subject));
    let obj = |e: &[f64]| -> f64 {
        let mut s = scratch.borrow_mut();
        individual_nll_into_with_schedule(
            &model,
            subject,
            theta,
            e,
            omega,
            sigma,
            &model.residual_correlations,
            &mut s,
            None,
        )
    };
    let fd = gradient_fd(&obj, &eta, model.n_eta);

    for k in 0..model.n_eta {
        assert!(
            (analytic[k] - fd[k]).abs() < 1e-4 * (1.0 + fd[k].abs()),
            "η[{k}]: analytic {} vs FD {}",
            analytic[k],
            fd[k]
        );
    }
}

/// **Non-IOV ODE** M3 BLOQ + `iiv_on_ruv` (#486 — the last `iiv_on_ruv` holdout):
/// the ODE counterpart of [`analytic_inner_gradient_iiv_on_ruv_m3_matches_fd`]. The
/// censored residual-eta data column `h·z` and the `exp(2·η_ruv)` variance scaling are
/// applied by the provider-agnostic `residual_inner_obs` over the **event-driven ODE
/// walk's** `ObsSens` (not the closed-form provider), so the analytic inner η-gradient
/// must match central FD of `individual_nll` — the non-IOV ODE M3 + `iiv_on_ruv` combo
/// the inner loop now admits (#623).
#[test]
fn analytic_inner_gradient_m3_iiv_on_ruv_matches_fd_on_ode() {
    use std::cell::RefCell;

    let mut model = crate::parser::model_parser::parse_model_string(
            "[parameters]\n  theta TVCL(0.2,0.001,10.0)\n  theta TVV(10.0,0.1,500.0)\n  theta TVKA(1.5,0.01,50.0)\n  omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.04\n  omega ETA_KA ~ 0.30\n  omega ETA_RUV ~ 0.05\n  sigma PROP_ERR ~ 0.2 (sd)\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)\n[structural_model]\n  ode(obs_cmt=central, states=[depot, central])\n[odes]\n  d/dt(depot)   = -KA * depot\n  d/dt(central) =  KA * depot / V - (CL/V) * central\n[error_model]\n  DV ~ proportional(PROP_ERR)\n  iiv_on_ruv = ETA_RUV\n[fit_options]\n  method = focei\n  ode_reltol = 1e-10\n  ode_abstol = 1e-12\n",
        )
        .expect("parse ODE iiv_on_ruv");
    model.bloq_method = crate::types::BloqMethod::M3;
    assert_eq!(model.residual_error_eta, Some(3));
    assert!(model.is_ode_based(), "model must be on the ODE path");

    let subject = Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![0.5, 1.0, 2.0, 4.0, 8.0, 24.0],
        // The last two rows are below the LLOQ (carried in `cens`).
        observations: vec![8.0, 7.0, 5.0, 3.0, 2.0, 2.0],
        obs_cmts: vec![1; 6],
        cens: vec![0, 0, 0, 0, 1, 1],
        occasions: vec![1; 6],
        ..Default::default()
    };

    let theta = &model.default_params.theta;
    let omega = &model.default_params.omega;
    let sigma = &model.default_params.sigma.values;
    let eta = vec![0.12, -0.05, 0.2, 0.15]; // non-zero η_ruv

    let analytic = analytic_eta_nll_gradient(&model, &subject, theta, &eta, omega, sigma)
        .expect("analytic non-IOV ODE M3 + iiv_on_ruv inner gradient");

    let scratch = RefCell::new(pk::EventPkParams::with_capacity_for(&subject));
    let obj = |e: &[f64]| -> f64 {
        let mut s = scratch.borrow_mut();
        individual_nll_into_with_schedule(
            &model,
            &subject,
            theta,
            e,
            omega,
            sigma,
            &model.residual_correlations,
            &mut s,
            None,
        )
    };
    let fd = gradient_fd(&obj, &eta, model.n_eta);
    for k in 0..model.n_eta {
        assert!(
            (analytic[k] - fd[k]).abs() < 1e-4 * (1.0 + fd[k].abs()),
            "η[{k}]: analytic {} vs FD {}",
            analytic[k],
            fd[k]
        );
    }
}

/// Dense BFGS vs L-BFGS scaling with inner dimension `n`, on an
/// ill-conditioned 1-D-Laplacian quadratic `½xᵀLx − 1ᵀx` (cond ≈ (n/π)², so
/// the solve needs ~O(n) curvature updates — representative of a curved inner
/// NLL). Both use the **analytic** gradient `Lx − 1` so the per-iteration cost
/// is dominated by the solver's linear algebra, not the gradient: dense is
/// `O(n²)`/step (matvec + rank-2 update), L-BFGS `O(m·n)`/step. Isolates the
/// solver, unlike a real fit where the prediction/FD cost dominates.
#[test]
#[ignore = "bench: cargo test --release ... -- --ignored --nocapture inner_solver_scaling_bench"]
fn inner_solver_scaling_bench() {
    use std::time::Instant;
    eprintln!("inner-solver scaling (analytic-gradient Laplacian quadratic):");
    for &n in &[4usize, 8, 16, 32, 64, 128, 256] {
        // f(x) = ½ Σ_i (x_i − x_{i-1})² + ½ x_0²  −  Σ_i x_i   (x_{-1}=0).
        let obj = move |x: &[f64]| -> f64 {
            let mut f = 0.5 * x[0] * x[0];
            for i in 1..n {
                let d = x[i] - x[i - 1];
                f += 0.5 * d * d;
            }
            f - x.iter().sum::<f64>()
        };
        // grad = L x − 1, L the Dirichlet 1-D Laplacian (tridiag 2,−1).
        let grad = move |x: &[f64]| -> Vec<f64> {
            let mut g = vec![0.0; n];
            for i in 0..n {
                let mut v = 2.0 * x[i];
                if i > 0 {
                    v -= x[i - 1];
                }
                if i + 1 < n {
                    v -= x[i + 1];
                }
                g[i] = v - 1.0;
            }
            g
        };
        let runs = 50;
        let time_it = |solver: &dyn Fn(&mut [f64]) -> bool| -> f64 {
            let t0 = Instant::now();
            for _ in 0..runs {
                let mut x = vec![0.0; n];
                std::hint::black_box(solver(&mut x));
            }
            t0.elapsed().as_secs_f64() * 1e3 / runs as f64
        };
        let t_dense = time_it(&|x| {
            dense_bfgs_core(&obj, &grad, x, n, 2000, 1e-8, None, None, None, &never_stall, false)
        });
        let t_lbfgs = time_it(&|x| {
            lbfgs_core(&obj, &grad, x, n, 2000, 1e-8, None, None, &never_stall, false)
        });
        eprintln!(
            "  n={n:4}  dense={t_dense:8.3} ms  lbfgs={t_lbfgs:8.3} ms  dense/lbfgs={:.2}x",
            t_dense / t_lbfgs
        );
    }
}

/// Pre-scratch-reuse dense BFGS, retained only as a bitwise regression oracle.
fn legacy_dense_bfgs(
    obj: &dyn Fn(&[f64]) -> f64, grad: &dyn Fn(&[f64]) -> Vec<f64>, x: &mut [f64], n: usize,
    max_iter: usize, tol: f64,
) -> bool {
    let mut h_inv = DMatrix::identity(n, n);
    let mut g = grad(x);
    let mut f_cur = obj(x);
    let mut first_step = true;

    for _ in 0..max_iter {
        let gnorm = grad_norm_metric(&g, None);
        if first_step && gnorm > 1.0 {
            h_inv *= 1.0 / gnorm;
            first_step = false;
        }
        if gnorm < tol {
            return true;
        }

        let g_vec = DVector::from_column_slice(&g);
        let d_vec = -&h_inv * &g_vec;
        let d: Vec<f64> = d_vec.iter().copied().collect();
        if d.iter().zip(&g).map(|(di, gi)| di * gi).sum::<f64>() >= 0.0 {
            h_inv = DMatrix::identity(n, n);
            let d: Vec<f64> = (-&h_inv * &g_vec).iter().copied().collect();
            let (alpha, f_new, verified_g) = legacy_step(obj, grad, x, &d, &g, n, f_cur);
            if alpha == 0.0 {
                return false;
            }
            for i in 0..n {
                x[i] += alpha * d[i];
            }
            f_cur = f_new;
            g = verified_g.unwrap_or_else(|| grad(x));
            continue;
        }

        let (alpha, f_new, verified_g) = legacy_step(obj, grad, x, &d, &g, n, f_cur);
        if alpha == 0.0 {
            return false;
        }
        let s: Vec<f64> = (0..n).map(|i| alpha * d[i]).collect();
        for i in 0..n {
            x[i] += s[i];
        }
        f_cur = f_new;

        let g_new = verified_g.unwrap_or_else(|| grad(x));
        let y: Vec<f64> = (0..n).map(|i| g_new[i] - g[i]).collect();
        let s_vec = DVector::from_column_slice(&s);
        let y_vec = DVector::from_column_slice(&y);
        let sy = s_vec.dot(&y_vec);
        if curvature_pair_accepted(sy, s_vec.norm(), y_vec.norm(), false) {
            let rho = 1.0 / sy;
            let eye = DMatrix::identity(n, n);
            let s_yt = rho * &s_vec * y_vec.transpose();
            let y_st = rho * &y_vec * s_vec.transpose();
            let s_st = rho * &s_vec * s_vec.transpose();
            h_inv = (&eye - &s_yt) * &h_inv * (&eye - &y_st) + s_st;
        }
        g = g_new;
    }
    false
}

/// The step rule both drivers apply since #2270: a gradient-verified step below the objective's
/// resolution first, else the line search. A verified step hands back the gradient it took at
/// its end point, which the driver uses instead of evaluating it again.
fn legacy_step(
    obj: &dyn Fn(&[f64]) -> f64, grad: &dyn Fn(&[f64]) -> Vec<f64>, x: &[f64], d: &[f64],
    g: &[f64], n: usize, f0: f64,
) -> (f64, f64, Option<Vec<f64>>) {
    match exact_step_verified_by_gradient(obj, None, grad, x, d, f0, g, None, false, &|| false) {
        Some(Verdict::Verified(fc, gc)) => (1.0, fc, Some(gc)),
        verdict => {
            let g_full = match verdict {
                Some(Verdict::Rejected(g_full)) => g_full,
                _ => None,
            };
            let (alpha, f) = legacy_line_search(obj, x, d, g, n, f0);
            (alpha, f, if alpha == 1.0 { g_full } else { None })
        }
    }
}

fn legacy_line_search(
    obj: &dyn Fn(&[f64]) -> f64, x: &[f64], d: &[f64], g: &[f64], n: usize, f0: f64,
) -> (f64, f64) {
    let c1 = 1e-4;
    let dg: f64 = d.iter().zip(g.iter()).map(|(di, gi)| di * gi).sum();
    if !(dg < 0.0) || !dg.is_finite() {
        return (0.0, f0);
    }
    let mut alpha = 1.0;
    let mut x_new = vec![0.0; n];
    for _ in 0..MAX_LINE_SEARCH_TRIALS {
        for i in 0..n {
            x_new[i] = x[i] + alpha * d[i];
        }
        let f_new = obj(&x_new);
        if f_new.is_finite() && f_new <= f0 + c1 * alpha * dg {
            return (alpha, f_new);
        }
        let denom = 2.0 * (f_new - f0 - dg * alpha);
        let alpha_quad = if f_new.is_finite() && denom > 0.0 {
            -dg * alpha * alpha / denom
        } else {
            0.5 * alpha
        };
        alpha = alpha_quad.clamp(0.1 * alpha, 0.5 * alpha);
        if alpha < 1e-16 {
            break;
        }
    }
    (0.0, f0)
}

fn legacy_nelder_mead(
    obj: &dyn Fn(&[f64]) -> f64, x: &mut [f64], n: usize, max_iter: usize, tol: f64,
) -> bool {
    let mut simplex = Vec::with_capacity(n + 1);
    simplex.push(x.to_vec());
    for i in 0..n {
        let mut point = x.to_vec();
        let delta = if point[i].abs() > 1e-8 { 0.05 * point[i].abs() } else { 0.00025 };
        point[i] += delta;
        simplex.push(point);
    }
    let mut fvals: Vec<f64> = simplex.iter().map(|p| obj(p)).collect();

    for _ in 0..max_iter {
        let mut indices: Vec<usize> = (0..=n).collect();
        indices.sort_by(|&a, &b| {
            fvals[a].partial_cmp(&fvals[b]).unwrap_or(std::cmp::Ordering::Greater)
        });
        let best = indices[0];
        let worst = indices[n];
        let second_worst = indices[n - 1];
        if fvals[worst] - fvals[best] < tol {
            x.copy_from_slice(&simplex[best]);
            return true;
        }

        let mut centroid = vec![0.0; n];
        for &idx in &indices[..n] {
            for j in 0..n {
                centroid[j] += simplex[idx][j];
            }
        }
        for value in &mut centroid {
            *value /= n as f64;
        }

        let reflected: Vec<f64> =
            (0..n).map(|j| centroid[j] + (centroid[j] - simplex[worst][j])).collect();
        let fr = obj(&reflected);
        if fr < fvals[second_worst] && fr >= fvals[best] {
            simplex[worst] = reflected;
            fvals[worst] = fr;
            continue;
        }
        if fr < fvals[best] {
            let expanded: Vec<f64> =
                (0..n).map(|j| centroid[j] + 2.0 * (reflected[j] - centroid[j])).collect();
            let fe = obj(&expanded);
            if fe < fr {
                simplex[worst] = expanded;
                fvals[worst] = fe;
            } else {
                simplex[worst] = reflected;
                fvals[worst] = fr;
            }
            continue;
        }

        let contracted: Vec<f64> =
            (0..n).map(|j| centroid[j] + 0.5 * (simplex[worst][j] - centroid[j])).collect();
        let fc = obj(&contracted);
        if fc < fvals[worst] {
            simplex[worst] = contracted;
            fvals[worst] = fc;
            continue;
        }

        let best_point = simplex[best].clone();
        for i in 0..=n {
            if i != best {
                for j in 0..n {
                    simplex[i][j] = best_point[j] + 0.5 * (simplex[i][j] - best_point[j]);
                }
                fvals[i] = obj(&simplex[i]);
            }
        }
    }
    let best = fvals
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Greater))
        .map(|(i, _)| i)
        .unwrap();
    x.copy_from_slice(&simplex[best]);
    false
}

fn run_dense_scratch_fixture(n: usize, legacy: bool) -> (bool, Vec<u64>, u64, usize, usize) {
    let obj_evals = std::cell::Cell::new(0usize);
    let grad_evals = std::cell::Cell::new(0usize);
    let obj = |x: &[f64]| {
        obj_evals.set(obj_evals.get() + 1);
        x.iter()
            .enumerate()
            .map(|(i, &xi)| {
                let target = (i + 1) as f64 / n as f64;
                let residual = xi - target;
                0.5 * (i + 1) as f64 * residual * residual + 0.01 * residual.powi(4)
            })
            .sum::<f64>()
    };
    let grad = |x: &[f64]| {
        grad_evals.set(grad_evals.get() + 1);
        x.iter()
            .enumerate()
            .map(|(i, &xi)| {
                let target = (i + 1) as f64 / n as f64;
                let residual = xi - target;
                (i + 1) as f64 * residual + 0.04 * residual.powi(3)
            })
            .collect::<Vec<_>>()
    };
    let mut x = vec![1.5; n];
    let converged = if legacy {
        legacy_dense_bfgs(&obj, &grad, &mut x, n, 200, 1e-10)
    } else {
        dense_bfgs_core(&obj, &grad, &mut x, n, 200, 1e-10, None, None, None, &never_stall, false)
    };
    let final_objective = obj(&x).to_bits();
    (
        converged,
        x.iter().map(|v| v.to_bits()).collect(),
        final_objective,
        obj_evals.get(),
        grad_evals.get(),
    )
}

#[test]
fn dense_bfgs_scratch_reuse_is_bitwise_identical_to_legacy() {
    for n in [2, 4, 8] {
        assert_eq!(
            run_dense_scratch_fixture(n, false),
            run_dense_scratch_fixture(n, true),
            "dense BFGS changed its path at eta dimension {n}"
        );
    }
}

#[test]
fn nelder_mead_scratch_reuse_is_bitwise_identical_to_legacy() {
    for n in [2, 4, 8] {
        let run = |legacy: bool| {
            let evals = std::cell::Cell::new(0usize);
            let obj = |x: &[f64]| {
                evals.set(evals.get() + 1);
                x.iter()
                    .enumerate()
                    .map(|(i, &xi)| {
                        let residual = xi - (i + 1) as f64 / n as f64;
                        (i + 1) as f64 * residual * residual + 0.01 * residual.powi(4)
                    })
                    .sum::<f64>()
            };
            let mut x = vec![1.5; n];
            let converged = if legacy {
                legacy_nelder_mead(&obj, &mut x, n, 2_000, 1e-12)
            } else {
                nelder_mead_minimize(&obj, &mut x, n, 2_000, 1e-12)
            };
            let final_objective = obj(&x).to_bits();
            (
                converged,
                x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                final_objective,
                evals.get(),
            )
        };
        assert_eq!(run(false), run(true), "Nelder-Mead changed its path at eta dimension {n}");
    }
}

#[test]
#[cfg(profiling_allocations)]
#[ignore = "allocation microbenchmark: run alone with --ignored --nocapture"]
fn dense_bfgs_scratch_allocation_bench() {
    for n in [2, 4, 8] {
        ALLOCATION_CALLS.store(0, Ordering::Relaxed);
        ALLOCATED_BYTES.store(0, Ordering::Relaxed);
        std::hint::black_box(run_dense_scratch_fixture(n, false));
        let current =
            (ALLOCATION_CALLS.load(Ordering::Relaxed), ALLOCATED_BYTES.load(Ordering::Relaxed));

        ALLOCATION_CALLS.store(0, Ordering::Relaxed);
        ALLOCATED_BYTES.store(0, Ordering::Relaxed);
        std::hint::black_box(run_dense_scratch_fixture(n, true));
        let legacy =
            (ALLOCATION_CALLS.load(Ordering::Relaxed), ALLOCATED_BYTES.load(Ordering::Relaxed));
        eprintln!(
            "n={n}: scratch={} allocs/{} bytes; legacy={} allocs/{} bytes",
            current.0, current.1, legacy.0, legacy.1
        );
        assert!(current.0 < legacy.0, "scratch reuse must reduce allocations");
        assert!(current.1 < legacy.1, "scratch reuse must reduce bytes");
    }
}

/// The interpolating backtracking line search returns a step that satisfies
/// the Armijo sufficient-decrease test and strictly lowers the objective,
/// using only a handful of trial evaluations (the property the FOCEI inner
/// loop relies on — fixed halving used ~20 here and frequently hit the cap).
#[test]
fn line_search_finds_armijo_step_quickly() {
    // f(x) = (x − 3)²; at x = 0 the unit Newton-less step −g overshoots the
    // minimiser, so a fixed-halving search would backtrack repeatedly.
    let obj = |x: &[f64]| -> f64 { (x[0] - 3.0) * (x[0] - 3.0) };
    let x = [0.0];
    let g = [2.0 * (x[0] - 3.0)]; // = −6
    let d = [-g[0]]; // steepest descent, dg = −36 < 0
    let f0 = obj(&x);
    let evals = std::cell::Cell::new(0usize);
    let counting = |xx: &[f64]| {
        evals.set(evals.get() + 1);
        obj(xx)
    };
    let mut trial = [0.0];
    let (alpha, f_new) =
        backtracking_line_search(&counting, None, &x, &d, &g, f0, &mut trial, false, false);
    let evals = evals.get();
    assert!(alpha > 0.0, "a descent step must be found");
    let c1 = 1e-4;
    let dg: f64 = d.iter().zip(g.iter()).map(|(a, b)| a * b).sum();
    assert!(f_new <= f0 + c1 * alpha * dg, "returned step must satisfy Armijo");
    assert!(f_new < f0, "objective must strictly decrease");
    assert!(evals <= 5, "interpolation should converge in a few evals, got {evals}");
}

#[test]
fn short_line_search_is_an_explicit_policy() {
    assert_eq!(inner_line_search_trials(true), 10);
    assert_eq!(inner_line_search_trials(false), MAX_LINE_SEARCH_TRIALS);
}

/// A non-descent direction (dg ≥ 0) yields `alpha == 0` and leaves the
/// objective baseline untouched — the signal the inner BFGS uses to stop /
/// fall back rather than step uphill.
#[test]
fn line_search_rejects_non_descent_direction() {
    let obj = |x: &[f64]| -> f64 { (x[0] - 3.0) * (x[0] - 3.0) };
    let x = [0.0];
    let g = [2.0 * (x[0] - 3.0)]; // = −6
    let d = [g[0]]; // SAME sign as g → dg = +36 ≥ 0 (ascent)
    let f0 = obj(&x);
    let mut trial = [0.0];
    let (alpha, f_new) =
        backtracking_line_search(&obj, None, &x, &d, &g, f0, &mut trial, false, false);
    assert_eq!(alpha, 0.0);
    assert_eq!(f_new, f0);
}

/// A trial point where the objective goes **non-finite** — an out-of-domain η
/// where an absorption closed form leaves its convergence region and returns
/// ±inf/NaN — must not crash the line search. The quadratic safeguard has no
/// finite sample to interpolate, so it falls back to plain halving and
/// eventually reports "no step" (`alpha == 0`). Regression for the
/// `clamp(NaN, NaN)` SIGABRT surfaced by the transit multi-dose + covariate
/// anchor (#719 close-out): a non-finite `f_new` used to poison `alpha`, and
/// the next trial's `clamp(0.1·α, 0.5·α)` — bounds both NaN — aborted.
#[test]
fn line_search_survives_non_finite_objective() {
    let x = [0.0];
    let g = [-6.0];
    let d = [6.0]; // dg = −36 < 0 (a genuine descent direction)
    let f0 = 10.0;
    // Every trial step returns NaN — must not panic, must report no step.
    let nan_obj = |_: &[f64]| -> f64 { f64::NAN };
    let mut trial = [0.0];
    let (alpha, f_new) =
        backtracking_line_search(&nan_obj, None, &x, &d, &g, f0, &mut trial, false, false);
    assert_eq!(alpha, 0.0, "a never-finite objective yields no step");
    assert_eq!(f_new, f0, "baseline objective is returned unchanged");
    // +inf trials behave identically (never accepted, never a panic).
    let inf_obj = |_: &[f64]| -> f64 { f64::INFINITY };
    let (alpha, f_new) =
        backtracking_line_search(&inf_obj, None, &x, &d, &g, f0, &mut trial, false, false);
    assert_eq!(alpha, 0.0);
    assert_eq!(f_new, f0);
}

/// A **non-finite search direction** (`dg = ±inf`, from a blown-up BFGS
/// update) is rejected up front rather than driving `−dg·α²/denom` to
/// `inf/inf = NaN`. Companion regression to the clamp-panic fix.
#[test]
fn line_search_rejects_non_finite_direction() {
    let obj = |x: &[f64]| -> f64 { (x[0] - 3.0) * (x[0] - 3.0) };
    let x = [0.0];
    let g = [-6.0];
    let d = [f64::INFINITY]; // dg = −inf: a non-finite "descent" direction
    let f0 = obj(&x);
    let mut trial = [0.0];
    let (alpha, f_new) =
        backtracking_line_search(&obj, None, &x, &d, &g, f0, &mut trial, false, false);
    assert_eq!(alpha, 0.0);
    assert_eq!(f_new, f0);
}

/// The refactored dense BFGS (objective-tracked line search) still drives a
/// well-conditioned quadratic to its analytic minimiser.
#[test]
fn dense_bfgs_converges_on_quadratic() {
    // f(x) = (x0−1)² + 4(x1+2)², minimiser (1, −2).
    let obj =
        |x: &[f64]| -> f64 { (x[0] - 1.0) * (x[0] - 1.0) + 4.0 * (x[1] + 2.0) * (x[1] + 2.0) };
    let grad = |x: &[f64]| -> Vec<f64> { vec![2.0 * (x[0] - 1.0), 8.0 * (x[1] + 2.0)] };
    let mut x = vec![0.0, 0.0];
    let ok =
        dense_bfgs_core(&obj, &grad, &mut x, 2, 200, 1e-10, None, None, None, &never_stall, false);
    assert!(ok, "BFGS should report convergence");
    assert!((x[0] - 1.0).abs() < 1e-6, "x0 = {}", x[0]);
    assert!((x[1] + 2.0).abs() < 1e-6, "x1 = {}", x[1]);
}

#[test]
fn test_inner_loop_stats_default() {
    let s = InnerLoopStats::default();
    assert_eq!(s.n_unconverged, 0);
    assert_eq!(s.n_fallback, 0);
}

// ── FREM inner-loop preconditioner (issue #406) ──────────────────────────

#[test]
fn preconditioner_scales_each_dim_by_its_own_curvature() {
    // 4 etas: 2 PK (dims 0,1; no FREM pseudo-obs) and 2 covariate (dims 2,3;
    // FREMTYPE 100→eta2, 200→eta3). The covariate pseudo-obs precision is
    // 1/R = 1/(EPSCOV²) = 1e6; PK dims have no data term and fall back to the
    // prior conditional scale 1/Ω⁻¹ᵢᵢ.
    let mut fremtype_to_indices = std::collections::HashMap::new();
    fremtype_to_indices.insert(100u16, (5usize, 2usize));
    fremtype_to_indices.insert(200u16, (6usize, 3usize));
    let fc = FremConfig { fremtype_to_indices, covariate_sigma_index: 1 };
    // Ω⁻¹: PK precisions 10 and 4; covariate prior precisions tiny (0.01).
    let omega_inv = DMatrix::from_diagonal(&DVector::from_column_slice(&[10.0, 4.0, 0.01, 0.01]));
    // sigma[1] = EPSCOV = 1e-3 (SD) → R = 1e-6 → data precision 1e6.
    let sigma = [0.3, 1e-3];
    // One PK obs row (ft=0) plus one pseudo-obs row per covariate.
    let fremtype = [0u16, 100, 200];

    let p = preconditioner_from_parts(&fc, &fremtype, &omega_inv, &sigma, 4)
        .expect("Some for n_eta > 0");

    // PK dims: 1/Ω⁻¹ᵢᵢ.
    assert!((p[0] - 0.1).abs() < 1e-9, "p0 = {}", p[0]);
    assert!((p[1] - 0.25).abs() < 1e-9, "p1 = {}", p[1]);
    // Covariate dims: 1/(0.01 + 1e6) ≈ 1e-6 — sharply smaller than PK.
    assert!(p[2] < 1.1e-6 && p[2] > 0.9e-6, "p2 = {}", p[2]);
    assert!(p[3] < 1.1e-6 && p[3] > 0.9e-6, "p3 = {}", p[3]);
    // The whole point: covariate dims get a step scale ~1e5× tighter than PK,
    // so a single preconditioned BFGS step is near-Newton for them.
    assert!(p[0] / p[2] > 1e4);
}

#[test]
fn preconditioner_is_none_for_zero_eta() {
    let fc = FremConfig {
        fremtype_to_indices: std::collections::HashMap::new(),
        covariate_sigma_index: 0,
    };
    let omega_inv = DMatrix::<f64>::zeros(0, 0);
    assert!(preconditioner_from_parts(&fc, &[], &omega_inv, &[1e-3], 0).is_none());
}

/// The general (non-FREM) inner preconditioner inverts the Ω⁻¹ diagonal so
/// each BFGS dimension is scaled by its prior conditional variance, giving a
/// well-scaled H0 for multi-scale / correlated Ω.
#[test]
fn inner_precond_from_omega_inverts_diagonal() {
    // Diagonal Ω⁻¹ = diag(10, 2, 0.5) → precond = diag(0.1, 0.5, 2.0).
    let omega_inv = DMatrix::from_diagonal(&DVector::from_column_slice(&[10.0, 2.0, 0.5]));
    let p = inner_preconditioner_from_omega(&omega_inv, 3).expect("usable diagonal");
    assert!((p[0] - 0.1).abs() < 1e-12);
    assert!((p[1] - 0.5).abs() < 1e-12);
    assert!((p[2] - 2.0).abs() < 1e-12);
    // n_eta == 0 → None (identity H0).
    assert!(inner_preconditioner_from_omega(&DMatrix::<f64>::zeros(0, 0), 0).is_none());
    // A non-positive diagonal entry is skipped but a usable one still yields Some.
    let mixed = DMatrix::from_diagonal(&DVector::from_column_slice(&[0.0, 4.0]));
    let pm = inner_preconditioner_from_omega(&mixed, 2).expect("one usable entry");
    assert_eq!(pm[0], 1.0); // untouched default for the zero diagonal
    assert!((pm[1] - 0.25).abs() < 1e-12);
}

#[test]
fn test_ebe_result_converged_flag() {
    // Verify EbeResult struct has the expected fields.
    let r = EbeResult {
        eta: nalgebra::DVector::zeros(2),
        h_matrix: nalgebra::DMatrix::identity(2, 2),
        fd_h_redone: false,
        terminal_hessian: None,
        ipreds: None,
        converged: true,
        used_fallback: false,
        nm_polished: false,
        nll: 1.5,
        kappas: Vec::new(),
        hard_reject: false,
        screen_moved: false,
        twin_moved: false,
        kink_stall: false,
        iov_scan_moved: false,
    };
    assert!(r.converged);
    assert!(!r.used_fallback);
}

#[test]
fn analytic_partial_certification_honors_requested_tolerance() {
    assert!(certifies_analytic_partial(1e-8, 1e-8));
    assert!(!certifies_analytic_partial(1e-7, 1e-8));
    assert!(!certifies_analytic_partial(0.05, 1e-5));
    assert!(!certifies_analytic_partial(f64::NAN, 1e-5));
}

#[test]
fn hessian_seed_is_applied_through_a_cholesky_solve() {
    let h = DMatrix::from_row_slice(2, 2, &[4.0, 1.0, 1.0, 3.0]);
    let got = seed_h_inv(2, Some(&h)).expect("SPD seed is accepted");
    let identity = &h * &got;
    assert!((identity - DMatrix::identity(2, 2)).norm() < 1e-12);
    assert_eq!(init_h_inv(2, None, Some(&got)), got);
    // An accepted seed outranks the diagonal preconditioner.
    assert_eq!(init_h_inv(2, Some(&[10.0, 20.0]), Some(&got)), got);

    // An indefinite analytical seed is *rejected* — `None`, so the caller can tell — and the
    // metric falls back to the legacy identity / preconditioner.
    let bad = DMatrix::from_diagonal(&DVector::from_column_slice(&[1.0, -1.0]));
    assert_eq!(seed_h_inv(2, Some(&bad)), None);
    assert_eq!(init_h_inv(2, None, None), DMatrix::identity(2, 2));
    assert_eq!(
        init_h_inv(2, Some(&[10.0, 20.0]), None),
        DMatrix::from_diagonal(&DVector::from_column_slice(&[10.0, 20.0]))
    );
    // Wrong shape and a non-finite entry are rejected the same way.
    let wrong_shape = DMatrix::identity(3, 3);
    assert_eq!(seed_h_inv(2, Some(&wrong_shape)), None);
    let nan = DMatrix::from_row_slice(2, 2, &[f64::NAN, 0.0, 0.0, 1.0]);
    assert_eq!(seed_h_inv(2, Some(&nan)), None);
}

/// A seed that fails the SPD gate must reproduce the **unseeded** dense BFGS exactly — same
/// iterates, same number of objective evaluations. The gate lives in `seed_h_inv`, but the
/// `1/gnorm` first-step scaling is keyed separately; when it was keyed on `hessian_seed.
/// is_some()` rather than on the seed being *accepted*, a rejected seed produced an
/// unscaled identity first step (`−g` at full length) and a different trajectory from the
/// baseline it claims to preserve. Start with `‖g‖ ≈ 16 > 1` so the scaling is live.
#[test]
fn rejected_hessian_seed_reproduces_the_unseeded_solve() {
    use std::cell::Cell;
    let n_obj = Cell::new(0usize);
    let obj = |x: &[f64]| -> f64 {
        n_obj.set(n_obj.get() + 1);
        (x[0] - 1.0) * (x[0] - 1.0) + 4.0 * (x[1] + 2.0) * (x[1] + 2.0)
    };
    let grad = |x: &[f64]| -> Vec<f64> { vec![2.0 * (x[0] - 1.0), 8.0 * (x[1] + 2.0)] };
    let run = |seed: Option<&DMatrix<f64>>| {
        n_obj.set(0);
        let mut x = vec![0.0, 0.0];
        let ok = dense_bfgs_core(
            &obj,
            &grad,
            &mut x,
            2,
            200,
            1e-10,
            None,
            seed,
            None,
            &never_stall,
            false,
        );
        assert!(ok);
        (x, n_obj.get())
    };
    let (x_unseeded, evals_unseeded) = run(None);
    let bad = DMatrix::from_diagonal(&DVector::from_column_slice(&[1.0, -1.0]));
    let (x_rejected, evals_rejected) = run(Some(&bad));
    assert_eq!(x_rejected, x_unseeded, "rejected seed changed the iterate path");
    assert_eq!(
        evals_rejected, evals_unseeded,
        "rejected seed changed the objective-evaluation count"
    );

    // Control: an *accepted* exact seed (`H = diag(2, 8)`) is a different — one-step — solve,
    // so the equality above is not vacuous.
    let exact = DMatrix::from_diagonal(&DVector::from_column_slice(&[2.0, 8.0]));
    let (x_seeded, evals_seeded) = run(Some(&exact));
    assert!((x_seeded[0] - 1.0).abs() < 1e-9 && (x_seeded[1] + 2.0).abs() < 1e-9);
    assert!(
        evals_seeded < evals_unseeded,
        "accepted seed {evals_seeded} vs unseeded {evals_unseeded} objective evaluations"
    );
}

/// Under the default `bloq_method = drop` a `CENS` flag on a row is *not* a censored kernel —
/// `analytic_eta_nll_gradient_with_schedule` scores the row Gaussian (`cens = if m3 {..} else
/// {0}`). The fused first gradient must apply the same rule; passing the raw flag through
/// hands BFGS `−log Φ` rows against an `obj` that scores them Gaussian, so a warm start at the
/// mode fails `gnorm < tol` and takes a non-descent first step. Both arms are asserted: the
/// Gaussian rule under `drop`, and the censored kernel under `m3`, each bit-identical to the
/// ordinary gradient at the same point.
#[test]
fn light_seed_gradient_applies_cens_only_under_m3() {
    let (mut model, mut subject) = wellidentified_oral_fixture();
    // Row 5 (the 1.5 at t = 12) becomes a BLOQ row with LLOQ = 1.5 held in `observations`.
    subject.cens[5] = 1;
    let params = model.default_params.clone();
    let err_keys = model.error_spec.obs_keys(&subject);
    let eta = vec![0.05, -0.02, 0.1];
    for bloq in [crate::types::BloqMethod::Drop, crate::types::BloqMethod::M3] {
        model.bloq_method = bloq;
        let (_, fused) = analytic_inner_seed_hessian(
            &model,
            &subject,
            &params,
            &eta,
            None,
            None,
            &err_keys,
            &mut Vec::new(),
            false,
            None,
        )
        .expect("fixture supports the light seed");
        let ordinary = analytic_eta_nll_gradient(
            &model,
            &subject,
            &params.theta,
            &eta,
            &params.omega,
            &params.sigma.values,
        )
        .expect("fixture supports the ordinary gradient");
        assert_eq!(
            fused.expect("light path fuses the gradient"),
            ordinary,
            "{}: fused first gradient diverged from the ordinary inner gradient",
            bloq.label()
        );
    }
    // The two arms genuinely differ on the CENS row, so agreement in each is not a tautology.
    model.bloq_method = crate::types::BloqMethod::Drop;
    let g_drop = analytic_eta_nll_gradient(
        &model,
        &subject,
        &params.theta,
        &eta,
        &params.omega,
        &params.sigma.values,
    )
    .unwrap();
    model.bloq_method = crate::types::BloqMethod::M3;
    let g_m3 = analytic_eta_nll_gradient(
        &model,
        &subject,
        &params.theta,
        &eta,
        &params.omega,
        &params.sigma.values,
    )
    .unwrap();
    assert_ne!(g_drop, g_m3, "test premise: the CENS row must be live under m3");
}

/// `gradient = fd` (like `FERX_NO_ANALYTIC_INNER`) promises the historical FD inner solve.
/// The seed is a provider product too, so it must decline under that hatch: without the gate
/// the fused gradient was correctly dropped (`use_analytic` false) but the provider's `H̃` was
/// still accepted as the BFGS metric whenever it was SPD, and the FD solve no longer
/// reproduced the unseeded path. Asserted on the seed helper (both the light and the exact
/// arm) and end to end: under `fd` a seeded policy must be bit-identical to the unseeded one,
/// while under the default `analytic` routing the two solves genuinely differ.
#[test]
fn hessian_seed_declines_under_the_fd_inner_gradient_hatch() {
    let (mut model, subject) = wellidentified_oral_fixture();
    let params = model.default_params.clone();
    let err_keys = model.error_spec.obs_keys(&subject);
    let eta = vec![0.05, -0.02, 0.1];
    let seed = |model: &CompiledModel, exact: bool| {
        analytic_inner_seed_hessian(
            model,
            &subject,
            &params,
            &eta,
            None,
            None,
            &err_keys,
            &mut Vec::new(),
            exact,
            None,
        )
    };
    assert!(seed(&model, false).is_some(), "premise: light seed in scope");
    assert!(seed(&model, true).is_some(), "premise: exact seed in scope");

    // Warm-started, off-mode: the seed is gated to genuinely warm-started solves since
    // #1504, and a start already at the mode would converge identically under any metric,
    // so the premise is exercised from a nonzero start away from the solution.
    let warm = vec![0.5, -0.4, 0.6];
    let carried = seed(&model, true).expect("premise: exact seed in scope").0;
    let solve_from = |model: &CompiledModel, seed: InnerHessianSeed, h: Option<&DMatrix<f64>>| {
        let r = find_ebe_cached_from(
            model,
            &subject,
            &params,
            100,
            1e-8,
            Some(&warm),
            None,
            0,
            None,
            InnerSolvePolicy { seed, ebe_variance: EbeVariance::Conditional, ..Default::default() },
            h.map(|h| PredictedFrom { mode: &warm, seed: Some(h) }),
        );
        (r.eta, r.h_matrix, r.nll)
    };
    let solve = |model: &CompiledModel, seed: InnerHessianSeed| solve_from(model, seed, None);
    let analytic_off = solve(&model, InnerHessianSeed::None);
    let analytic_on = solve(&model, InnerHessianSeed::GaussNewton);
    assert_ne!(
        analytic_off, analytic_on,
        "premise: the seed must change the analytic solve, or the fd identity is vacuous"
    );
    assert_ne!(
        analytic_off,
        solve_from(&model, InnerHessianSeed::Exact, Some(&carried)),
        "premise: a carried seed must change the analytic solve too"
    );

    model.gradient_method = crate::types::GradientMethod::Fd;
    assert!(seed(&model, false).is_none(), "light seed ignored `gradient = fd`");
    assert!(seed(&model, true).is_none(), "exact seed ignored `gradient = fd`");
    let fd_off = solve(&model, InnerHessianSeed::None);
    for kind in [InnerHessianSeed::GaussNewton, InnerHessianSeed::Exact] {
        let fd_on = solve(&model, kind);
        assert_eq!(fd_on, fd_off, "{kind:?} seed changed the `gradient = fd` inner solve");
    }
    // A Hessian carried from the outer gradient pass honours the hatch as well (#2585 review
    // #1): under Laplace the outer adjoint forms one whatever the inner loop's route.
    assert_eq!(
        solve_from(&model, InnerHessianSeed::Exact, Some(&carried)),
        fd_off,
        "a carried seed changed the `gradient = fd` inner solve"
    );
}

/// The seed is a *local* model of the individual objective: it accelerates a solve
/// started near the mode it describes, but from a cold start its Newton-scaled first
/// step selects the eta basin (#1474, #1504). A cold start under a seeded policy
/// therefore runs both metrics and keeps the lower objective, with ties going to the
/// unseeded solve — so on this unimodal subject, where both reach the same mode, the
/// cold solve must reproduce the historical unseeded one bit-for-bit, while a nonzero
/// warm start under the same policy is seeded and takes a different (faster) path.
/// Zero-vector "warm" starts are cold placeholders (`freeze_flat_thetas` passes zeros
/// as `prev_etas`). The bimodal cases live in
/// `cold_seeded_solve_keeps_the_lower_of_both_metrics`.
#[test]
fn hessian_seed_applies_only_to_genuinely_warm_started_solves() {
    let (model, subject) = wellidentified_oral_fixture();
    let params = model.default_params.clone();
    let solve = |eta_init: Option<&[f64]>, seed: InnerHessianSeed| {
        let r = find_ebe_cached(
            &model,
            &subject,
            &params,
            100,
            1e-8,
            eta_init,
            None,
            0,
            None,
            InnerSolvePolicy { seed, ebe_variance: EbeVariance::Conditional, ..Default::default() },
        );
        (r.eta, r.h_matrix, r.nll)
    };
    let cold_unseeded = solve(None, InnerHessianSeed::None);
    for kind in [InnerHessianSeed::GaussNewton, InnerHessianSeed::Exact] {
        // Premise: the forced-seed cold solve really ran and took another path to the
        // same mode — otherwise the tie arm below is never exercised.
        let schedule = cacheable_schedule(&model, &subject);
        let forced = find_ebe_solve(
            &model,
            &subject,
            &params,
            100,
            1e-8,
            None,
            None,
            0,
            schedule.as_ref(),
            InnerSolvePolicy {
                seed: kind,
                ebe_variance: EbeVariance::Conditional,
                ..Default::default()
            },
            true,
            None,
            None,
        )
        .expect("premise: the seed is in scope on this fixture");
        assert_ne!(
            (&forced.eta, forced.nll),
            (&cold_unseeded.0, cold_unseeded.2),
            "premise: the {kind:?}-seeded cold solve must differ in its last bits"
        );
        assert!(
            (forced.nll - cold_unseeded.2).abs() < 1e-9,
            "premise: both metrics reach the same mode ({} vs {})",
            forced.nll,
            cold_unseeded.2
        );
        assert_eq!(
            solve(None, kind),
            cold_unseeded,
            "{kind:?} seed changed a unimodal COLD solve — a tie must keep the unseeded one"
        );
        assert_eq!(
            solve(Some(&[0.0; 3]), kind),
            cold_unseeded,
            "{kind:?} seed changed a ZERO-placeholder warm start"
        );
    }
    // Premise: a genuine warm start is seeded, so the trajectory (and its terminal
    // point at this tolerance) differs from the unseeded one.
    let warm = [0.5, -0.4, 0.6];
    assert_ne!(
        solve(Some(&warm), InnerHessianSeed::GaussNewton),
        solve(Some(&warm), InnerHessianSeed::None),
        "premise: the seed must change a warm-started solve, or the gate is vacuous"
    );
}

/// A cold start under a seeded policy keeps whichever of the unseeded and seeded solves
/// reaches the lower objective (#1504). Neither metric picks the right η̂ basin everywhere,
/// and `examples/warfarin_if.ferx` has a subject on each side (FOCEI's Gauss–Newton seed,
/// cold start, realised −log L):
///
/// | θ | subject | unseeded | seeded | kept |
/// |---|---|---|---|---|
/// | `TVCL × 5` | ID 9 | −18.608 | −27.055 | seeded (8.45 lower) |
/// | `TVV2 × 5` | ID 11 | −24.772 | −12.653 | unseeded (12.1 lower) |
///
/// The case this was found on was ID 6 at the initial θ (unseeded −29.134, seeded −35.915).
/// Under the warm-only gate this replaced, ID 6 took the worse mode on the first outer
/// evaluation and every warm solve stayed there: the L-BFGS fit converged at −1185.250,
/// 3.3 OFV above the seeded-everywhere −1188.527. Since #2093 bounds a curvature-free first
/// step (`cap_curvature_free_step`) the *unseeded* solve reaches −35.915 there too, so ID 6
/// no longer straddles; ID 9 at `TVCL × 5` does, with the same values on both sides of that
/// change. Each case asserts its own straddle, so a policy that always keeps one side
/// reddens exactly one of them.
#[test]
fn cold_seeded_solve_keeps_the_lower_of_both_metrics() {
    // Two plain searches end apart here; the structured one ends at one mode from either seed.
    let _plain = crate::estimation::inner_optimizer::plain_metric();
    use std::path::Path;
    let model =
        crate::parser::model_parser::parse_model_file(Path::new("examples/warfarin_if.ferx"))
            .expect("warfarin_if parses");
    let pop = crate::io::datareader::read_nonmem_csv(
        Path::new("data/warfarin_if.csv"),
        Some(&["WT"]),
        None,
    )
    .expect("warfarin_if data loads");
    let policy = |seed| InnerSolvePolicy {
        seed,
        ebe_variance: EbeVariance::Conditional,
        accelerate_exact_outer: true,
        ..Default::default()
    };
    let cases = [
        // (subject id, theta index to scale, factor, seeded side should win)
        ("9", 0, 5.0, true),
        ("11", 3, 5.0, false),
    ];
    for (id, k, factor, seeded_wins) in cases {
        let subject = pop.subjects.iter().find(|s| s.id == id).expect("subject");
        let mut params = model.default_params.clone();
        params.theta[k] *= factor;
        let schedule = cacheable_schedule(&model, subject);
        let run = |eta_init: Option<&[f64]>, seed| {
            find_ebe_cached(
                &model,
                subject,
                &params,
                500,
                1e-6,
                eta_init,
                None,
                0,
                schedule.as_ref(),
                policy(seed),
            )
        };
        let unseeded = run(None, InnerHessianSeed::None);
        let forced = find_ebe_solve(
            &model,
            subject,
            &params,
            500,
            1e-6,
            None,
            None,
            0,
            schedule.as_ref(),
            policy(InnerHessianSeed::GaussNewton),
            true,
            None,
            None,
        )
        .expect("premise: the seed is in scope");
        assert!(
            unseeded.nll.is_finite() && forced.nll.is_finite(),
            "ID {id}: non-finite cold solve ({} / {})",
            unseeded.nll,
            forced.nll
        );
        // Straddle: the two metrics land in different modes, on the side this case pins.
        let gap = forced.nll - unseeded.nll;
        assert!(
            if seeded_wins { gap < -1.0 } else { gap > 1.0 },
            "premise, ID {id}: seeded − unseeded cold −log L = {gap:.4} \
             (realised −8.447 for ID 9, +12.119 for ID 11)"
        );
        let expected = if seeded_wins { &forced } else { &unseeded };
        for (label, eta_init) in [("None", None), ("zero placeholder", Some(&[0.0; 5][..]))] {
            let got = run(eta_init, InnerHessianSeed::GaussNewton);
            assert_eq!(
                (&got.eta, got.nll),
                (&expected.eta, expected.nll),
                "ID {id}, cold start {label}: kept the {} solve, expected the {} one",
                if seeded_wins { "unseeded" } else { "seeded" },
                if seeded_wins { "seeded" } else { "unseeded" },
            );
        }
    }
}

/// The stage seed is a pure function of the stage's options — no process state, so two
/// concurrent fits cannot flip each other's seed and a post-fit `predict()` cannot inherit one.
/// Pins the mapping: one-node Laplace → exact; any multi-node quadrature (either anchor) →
/// Gauss–Newton; the FO family → Gauss–Newton; everything else (SAEM, Bayes, VI, …) → none.
#[test]
fn inner_hessian_seed_is_a_pure_function_of_the_stage_options() {
    use crate::types::{EstimationMethod, FitOptions};
    let seed = |method: EstimationMethod, n_agq: usize| {
        InnerHessianSeed::for_options(&FitOptions { method, n_agq, ..FitOptions::default() })
    };
    assert_eq!(seed(EstimationMethod::Laplace, 1), InnerHessianSeed::Exact);
    assert_eq!(seed(EstimationMethod::Laplace, 3), InnerHessianSeed::GaussNewton);
    assert_eq!(seed(EstimationMethod::FoceI, 3), InnerHessianSeed::GaussNewton);
    for m in [
        EstimationMethod::Foce,
        EstimationMethod::FoceI,
        EstimationMethod::FoceGn,
        EstimationMethod::FoceGnHybrid,
    ] {
        assert_eq!(seed(m, 1), InnerHessianSeed::GaussNewton, "{m:?}");
    }
    assert_eq!(seed(EstimationMethod::Saem, 1), InnerHessianSeed::None);
    assert_eq!(InnerSolvePolicy::default().seed, InnerHessianSeed::None);
    assert!(!InnerSolvePolicy::default().capture_terminal_hessian);
}

#[test]
fn test_inner_loop_stats_min_obs_filter() {
    // min_obs filter: subjects with fewer obs than min_obs are excluded
    // from n_unconverged count. We exercise this logic by constructing
    // InnerLoopStats manually (simulating what run_inner_loop_warm does).
    let results = vec![
        EbeResult {
            eta: nalgebra::DVector::zeros(1),
            h_matrix: nalgebra::DMatrix::identity(1, 1),
            fd_h_redone: false,
            terminal_hessian: None,
            ipreds: None,
            converged: false, // unconverged
            used_fallback: false,
            nm_polished: false,
            nll: 1.0,
            kappas: Vec::new(),
            hard_reject: false,
            screen_moved: false,
            twin_moved: false,
            kink_stall: false,
            iov_scan_moved: false,
        },
        EbeResult {
            eta: nalgebra::DVector::zeros(1),
            h_matrix: nalgebra::DMatrix::identity(1, 1),
            fd_h_redone: false,
            terminal_hessian: None,
            ipreds: None,
            converged: false, // also unconverged
            used_fallback: true,
            nm_polished: false,
            nll: 2.0,
            kappas: Vec::new(),
            hard_reject: false,
            screen_moved: false,
            twin_moved: false,
            kink_stall: false,
            iov_scan_moved: false,
        },
    ];
    // Simulate filter: first subject has 1 obs (below min_obs=2), second has 3 obs.
    let obs_counts = [1_usize, 3_usize];
    let min_obs = 2_usize;
    let n_unconverged = results
        .iter()
        .zip(obs_counts.iter())
        .filter(|(r, &n_obs)| !r.converged && n_obs >= min_obs.max(1))
        .count();
    let n_fallback = results.iter().filter(|r| r.used_fallback).count();
    // Only second subject counts (3 obs >= 2); first is filtered out.
    assert_eq!(n_unconverged, 1);
    // Both fallback counts regardless of min_obs.
    assert_eq!(n_fallback, 1);
}

/// #603 review #1/#2: a hard-rejected subject must be counted even with a short record,
/// so a single one forces the outer guard to reject the trial. Mirrors the `n_start_rejected`
/// derivation in `run_inner_loop_warm` (no `min_obs` filter, unlike `n_unconverged`).
#[test]
fn test_inner_loop_stats_counts_hard_reject_regardless_of_obs() {
    let make = |hard_reject: bool| EbeResult {
        eta: nalgebra::DVector::zeros(1),
        h_matrix: nalgebra::DMatrix::zeros(1, 1),
        fd_h_redone: false,
        terminal_hessian: None,
        ipreds: None,
        converged: false,
        used_fallback: false,
        nm_polished: false,
        nll: 1.0,
        kappas: Vec::new(),
        hard_reject,
        screen_moved: false,
        twin_moved: false,
        kink_stall: false,
        iov_scan_moved: false,
    };
    // One hard-rejected subject with a single observation, one normal subject.
    let results = [make(true), make(false)];
    let obs_counts = [1_usize, 5_usize];
    let min_obs = 3_usize;

    // The `min_obs` filter would drop the 1-obs subject from `n_unconverged` …
    let n_unconverged = results
        .iter()
        .zip(obs_counts.iter())
        .filter(|(r, &n_obs)| !r.converged && n_obs >= min_obs.max(1))
        .count();
    assert_eq!(n_unconverged, 1); // only the 5-obs subject

    // … but `n_start_rejected` counts the hard reject regardless of obs count.
    let n_start_rejected = results.iter().filter(|r| r.hard_reject).count();
    assert_eq!(n_start_rejected, 1);
}

/// A minimal FREM model + subject: 3 etas (CL, V, COV_WT), and a subject with two PK
/// observations plus one covariate pseudo-observation (`FREMTYPE = 100`, value 90,
/// mapping to `theta[2]` = `TV_WT` and `eta[2]` = `ETA_WT_FREM`).
///
/// `default_params.theta[2]` is 90, i.e. the same value as the pseudo-observation, so a
/// caller testing anything that reads `cov_obs − TV` must move one of the two first —
/// at the default they are equal and a wrong answer is indistinguishable from a right one.
///
/// Shared by the Jacobian-override test and the cold-seed tests so the FREM shape is
/// declared once: a `CompiledModel` literal is ~50 fields wide and a second copy would
/// have to be edited on every field addition.
fn frem_model_and_subject() -> (CompiledModel, Subject) {
    use crate::types::{DoseEvent, ErrorModel, GradientMethod, OmegaMatrix, PkParams, SigmaVector};
    use std::collections::HashMap;

    // Build a minimal model with 3 etas: CL, V, COV_WT(FREM)
    let omega = OmegaMatrix::from_diagonal(
        &[0.09, 0.09, 100.0],
        vec!["ETA_CL".into(), "ETA_V".into(), "ETA_WT_FREM".into()],
    );
    let default_params = crate::types::ModelParameters {
        theta: vec![10.0, 100.0, 90.0],
        theta_names: vec!["TVCL".into(), "TVV".into(), "TV_WT".into()],
        theta_lower: vec![0.01, 1.0, 0.0],
        theta_upper: vec![100.0, 500.0, 200.0],
        theta_fixed: vec![false, false, true],
        omega_fixed: vec![false, false, false],
        sigma: SigmaVector { values: vec![0.05], names: vec!["RUV".into()] },
        kappa_fixed: vec![],
        ..crate::types::test_helpers::bare_params(omega)
    };
    let model = CompiledModel {
        name: "frem_jac_test".into(),
        error_model: ErrorModel::Additive,
        error_spec: crate::types::ErrorSpec::Single(ErrorModel::Additive),
        pk_param_fn: Box::new(|theta: &[f64], eta: &[f64], _: &HashMap<String, f64>, _t: f64| {
            let mut p = PkParams::default();
            p.values[0] = theta[0] * eta[0].exp(); // CL
            p.values[1] = theta[1] * eta[1].exp(); // V
            p
        }),
        n_theta: 3,
        n_eta: 3,
        kappa_names: vec![],
        theta_names: vec!["TVCL".into(), "TVV".into(), "TV_WT".into()],
        eta_names: vec!["ETA_CL".into(), "ETA_V".into(), "ETA_WT_FREM".into()],
        indiv_param_names: vec!["CL".into(), "V".into(), "COV_WT".into()],
        omega_init_as_sd: vec![false; 3],
        kappa_init_as_sd: vec![],
        eta_map: vec![0, 1, 2],
        bloq_method: crate::types::BloqMethod::Drop,
        gradient_method: GradientMethod::default(),
        scaling: crate::types::ScalingSpec::None,
        frem_config: Some(crate::types::FremConfig {
            fremtype_to_indices: {
                let mut m = std::collections::HashMap::new();
                m.insert(100u16, (2usize, 2usize)); // TV_WT / ETA_WT_FREM
                m
            },
            covariate_sigma_index: 0,
        }),
        ..crate::types::test_helpers::bare_model(default_params)
    };

    // Subject: 2 PK obs + 1 FREM obs
    let subject = Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![1.0, 2.0, 0.0],
        observations: vec![5.0, 3.0, 90.0],
        obs_cmts: vec![1, 1, 1],
        cens: vec![0, 0, 0],
        fremtype: vec![0, 0, 100],
        ..Default::default()
    };

    (model, subject)
}

#[test]
fn test_frem_jacobian_overrides_fd_with_exact_values() {
    let (model, subject) = frem_model_and_subject();

    let theta = [10.0, 100.0, 90.0];
    let eta = [0.1, -0.05, 2.5];

    let mut scratch = pk::EventPkParams::default();
    let jac = compute_jacobian_fd(&model, &subject, &theta, &eta, &mut scratch, None);

    // Row 2 (FREM obs) must be exactly [0, 0, 1]
    assert_eq!(jac[(2, 0)], 0.0, "FREM row: ∂Y/∂η_CL must be exactly 0");
    assert_eq!(jac[(2, 1)], 0.0, "FREM row: ∂Y/∂η_V must be exactly 0");
    assert_eq!(jac[(2, 2)], 1.0, "FREM row: ∂Y/∂η_COV must be exactly 1");

    // PK rows should be non-zero for at least CL (row 0, col 0)
    assert!(jac[(0, 0)].abs() > 1e-10, "PK row: ∂Y/∂η_CL should be nonzero");
}

// ── FREM-aware cold seed (#406 / #1349) ────────────────────────────

/// The cold seed places each FREM covariate eta at its data-implied mode `cov_obs − TV`
/// and leaves every other eta at zero.
#[test]
fn cold_seed_places_frem_covariate_etas_at_their_data_implied_mode() {
    let (model, subject) = frem_model_and_subject();
    let mut params = model.default_params.clone();
    // The fixture ships `TV_WT` equal to the pseudo-observation, where the seed is 0 and
    // indistinguishable from the plain zero vector this test exists to reject. Move it.
    params.theta[2] = 72.0;

    let seed = cold_eta_seed(&model, &subject, &params, 3);

    // Non-degeneracy first: the quantity under test must not be zero, or the assertion
    // below passes against the very behaviour it is meant to catch.
    assert_eq!(subject.observations[2], 90.0);
    assert!(
        seed[2].abs() > 1.0,
        "the seeded value must be far from 0, or this test passes under the \
         pre-#1349 plain zero vector"
    );
    assert!(
        (seed[2] - 18.0).abs() < 1e-12,
        "covariate eta seeded at cov_obs − TV = 90 − 72 = 18, got {}",
        seed[2]
    );
    // PK etas carry no pseudo-observation and stay at 0.
    assert_eq!(seed[0], 0.0);
    assert_eq!(seed[1], 0.0);
}

/// #1349 — the *fallback* has to use the same seed, not a plain zero vector.
///
/// This is the call site the fix is about: when the inner BFGS does not certify
/// convergence, the FREM arm re-centres with a Nelder–Mead restart, and that restart used
/// to start at η = 0. NM's initial simplex step at zero is 0.00025 per coordinate, so it
/// cannot travel the 18 units this subject's covariate eta needs — it returned a point
/// with the covariate eta still at ~0 and the PK etas carrying the block-Ω⁻¹ force that
/// produces.
///
/// `max_iter = 1` is what forces the fallback: one BFGS iteration cannot reach a gradient
/// norm below `tol`, so `bfgs_converged` is false and the restart runs. The assertion is
/// on the covariate eta, which is the coordinate the two seeds disagree about.
#[test]
fn the_frem_nelder_mead_fallback_restarts_from_the_data_implied_seed() {
    let (model, subject) = frem_model_and_subject();
    let mut params = model.default_params.clone();
    params.theta[2] = 72.0; // pseudo-obs is 90 → the covariate eta's mode is 18

    let result = find_ebe(&model, &subject, &params, 1, 1e-12, None, None, 0);

    // Precondition: the fallback must actually have run, or this test is an assertion
    // about the ordinary BFGS path and the seed it exercises is the cold-start one.
    assert!(
        result.used_fallback,
        "max_iter = 1 must leave the inner BFGS uncertified so the NM restart runs"
    );
    assert!(
        (result.eta[2] - 18.0).abs() < 1.0,
        "covariate eta should stay at its data-implied mode 18, got {} — a restart from \
         a plain zero vector cannot travel there (#1349)",
        result.eta[2]
    );
}

/// A model with no `[frem]` config gets the plain zero vector, so every non-FREM caller
/// (the cold start *and* the Nelder–Mead fallback seed) is bit-identical to the
/// pre-#1349 `vec![0.0; n_eta]`.
#[test]
fn cold_seed_is_all_zeros_without_frem() {
    let (mut model, subject) = frem_model_and_subject();
    model.frem_config = None;
    let params = model.default_params.clone();

    let seed = cold_eta_seed(&model, &subject, &params, 3);

    assert_eq!(seed, vec![0.0, 0.0, 0.0]);
}

#[test]
fn test_nelder_mead_nan_objective_does_not_panic() {
    // Regression for issue #97: when a simplex vertex evaluates to a NaN
    // objective (e.g. an ODE prediction blowing up during the EBE search),
    // the `partial_cmp().unwrap()` sort used to panic — and, unwinding
    // through the non-unwinding optimizer callback, abort the whole fit.
    // NaN must now sort as worst and get reflected away instead.
    let obj = |x: &[f64]| -> f64 {
        if x[0] < 0.0 {
            // The "blow-up" region: objective is non-finite here.
            f64::NAN
        } else {
            (x[0] - 1.0).powi(2) + (x[1] - 1.0).powi(2)
        }
    };
    // Seed the simplex entirely inside the NaN region so the very first
    // sort encounters only NaN vertices.
    let mut x = vec![-1.0, -1.0];
    // The contract under test is "does not panic"; the return flag and
    // final point are secondary. Coordinates must stay finite.
    let _converged = nelder_mead_minimize(&obj, &mut x, 2, 200, 1e-8);
    assert!(x.iter().all(|v| v.is_finite()), "Nelder-Mead must leave the point finite, got {x:?}");
}

// ── #891: weakly-identified-coordinate detector for the guarded multi-start ──

/// The flatness probe flags a coordinate whose individual objective is flat
/// (data adds no curvature beyond the prior — the #891 weakly-identified case)
/// and leaves a sharply-curved, well-informed coordinate unscanned. Both share
/// the same prior (Ω = I ⇒ prior curvature 1.0), so the only difference is the
/// data curvature the probe measures.
#[test]
fn weakly_identified_coords_flags_flat_not_sharp() {
    use crate::types::OmegaMatrix;
    let omega = OmegaMatrix::from_diagonal(&[1.0, 1.0], vec!["SHARP".into(), "FLAT".into()]);
    // obj already carries the prior term, so these coefficients are the *total*
    // posterior curvature: coord 0 is sharply informed (10 ≫ 2·prior), coord 1
    // carries prior curvature only (1.0 < 2·prior ⇒ weakly identified).
    let obj = |e: &[f64]| -> f64 { 0.5 * 10.0 * e[0] * e[0] + 0.5 * 1.0 * e[1] * e[1] };
    let eta = vec![0.0, 0.0];
    let nll = obj(&eta);
    let flags = weakly_identified_coords(&obj, &eta, nll, &omega, 2);
    assert_eq!(
        flags,
        vec![false, true],
        "sharp coordinate must be skipped, flat coordinate must be scanned"
    );
}

/// A fixed (zero-variance) effect can't move, so it is never scanned even when
/// flat; and a non-finite objective at the mode disables the probe entirely
/// (returns all-false) rather than dividing by a bogus curvature.
#[test]
fn weakly_identified_coords_skips_fixed_and_nonfinite() {
    use crate::types::OmegaMatrix;
    let omega = OmegaMatrix::from_diagonal(&[0.0, 1.0], vec!["FIXED".into(), "FLAT".into()]);
    let flat = |e: &[f64]| -> f64 { 0.5 * e[1] * e[1] };
    let eta = vec![0.0, 0.0];
    // Fixed coord 0 skipped despite flat objective; flat free coord 1 flagged.
    let flags = weakly_identified_coords(&flat, &eta, flat(&eta), &omega, 2);
    assert_eq!(flags, vec![false, true]);
    // Non-finite objective at the mode → probe declines (all-false), no scan.
    let flags_bad = weakly_identified_coords(&flat, &eta, f64::INFINITY, &omega, 2);
    assert_eq!(flags_bad, vec![false, false]);
}

/// One-compartment oral fixture with six informative observations across the profile, so
/// every η is well identified and the light seed path (`analytic_inner_seed_hessian`) is in
/// scope. Shared by the restart, seed and fused-gradient tests below.
fn wellidentified_oral_fixture() -> (CompiledModel, Subject) {
    use crate::types::{DoseEvent, Subject};

    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(0.2,0.001,10.0)\n  theta TVV(10.0,0.1,500.0)\n  theta TVKA(1.5,0.01,50.0)\n  omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.04\n  omega ETA_KA ~ 0.30\n  sigma PROP_ERR ~ 0.2 (sd)\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)\n[structural_model]\n  pk one_cpt_oral(cl=CL, v=V, ka=KA)\n[error_model]\n  DV ~ proportional(PROP_ERR)\n[fit_options]\n  method = focei\n",
    )
    .expect("parse one_cpt_oral model");

    // Six informative observations across the profile ⇒ all etas well identified.
    let subject = Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0],
        observations: vec![8.0, 12.0, 10.0, 6.0, 3.0, 1.5],
        obs_cmts: vec![1; 6],
        cens: vec![0; 6],
        ..Default::default()
    };
    assert!(
        !subject.has_resets() && !subject.has_tv_covariates(),
        "test premise: subject must exercise the #891 (non reset/TV) probe path"
    );

    (model, subject)
}

/// No-regression: a well-identified, unimodal subject (no resets / TV-covariates)
/// must return a bit-identical EBE with the guarded multi-start on
/// (`inner_restarts = 3`) and off (`inner_restarts = 0`). The #891 probe may scan
/// weakly-informed coordinates, but every alternate seed reconverges to the same
/// basin and is rejected by the `+1e-9` improvement guard, so the returned η̂ and
/// its objective are unchanged — the added cost buys no spurious mode change.
#[test]
fn inner_restarts_bit_identical_on_wellidentified_subject() {
    let (model, subject) = wellidentified_oral_fixture();
    let params = &model.default_params;
    let off = find_ebe(&model, &subject, params, 100, 1e-8, None, None, 0);
    let on = find_ebe(&model, &subject, params, 100, 1e-8, None, None, 3);

    // Bit-identical is the exact contract, not mere closeness: for a unimodal
    // subject no alternate seed beats the improvement guard (`cand_nll + 1e-9 <
    // nll`), so `eta`/`nll` are never reassigned — `on` returns the very same
    // f64s the base solve produced. The two solves are deterministic (pure
    // objective, no RNG), so assert exact equality.
    assert!(off.nll.is_finite() && on.nll.is_finite());
    assert_eq!(
        on.nll, off.nll,
        "objective must be bit-identical on a unimodal subject: on {} vs off {}",
        on.nll, off.nll
    );
    for k in 0..model.n_eta {
        assert_eq!(
            on.eta[k], off.eta[k],
            "η[{k}] must be bit-identical on a unimodal subject: on {} vs off {}",
            on.eta[k], off.eta[k]
        );
    }
}

/// `ebe_prior_maha` is the runaway guard's detector: the squared Mahalanobis distance
/// `ηᵀΩ⁻¹η` under the prior. Pinned on a diagonal Ω where the value is hand-computable,
/// and on the non-finite η a diverged search can return — which must report `INFINITY`
/// so it *trips* the guard rather than comparing false against the threshold.
#[test]
fn ebe_prior_maha_is_the_omega_inverse_quadratic_form() {
    let omega =
        crate::types::OmegaMatrix::from_diagonal(&[0.04, 0.09], vec!["A".into(), "B".into()]);
    // (0.4²/0.04) + (0.9²/0.09) = 4 + 9 = 13 — i.e. 2 SD and 3 SD.
    assert!((ebe_prior_maha(&[0.4, 0.9], &omega) - 13.0).abs() < 1e-9);
    assert_eq!(ebe_prior_maha(&[0.0, 0.0], &omega), 0.0);
    assert!(ebe_prior_maha(&[f64::NAN, 0.0], &omega).is_infinite());
    assert!(ebe_prior_maha(&[f64::INFINITY, 0.0], &omega).is_infinite());
}

/// Subject 7 of the #958 gist reproducer (`synthetic_tmdd_init_sqrt`): a quasi-steady-state
/// target-binding ODE whose terminal drug sample is `4.7e-5` while the prediction at η = 0 is
/// ~`7.5e-9`. Under proportional error that row's variance is clamped to `MIN_VARIANCE`
/// (1e-12), so its residual term `(y−f)²/R` amplifies the ODE solver's local error
/// (`ode_abstol = 1e-9`) by ~1e8 — and the **finite-difference** inner gradient, which
/// differences that objective, comes back with the wrong *sign*.
///
/// The inner BFGS then marched to η ≈ `[2.49, 16.20, 14.52]` — `ηᵀΩ⁻¹η ≈ 9000`, ~80 prior SDs
/// on two axes — and *certified* it, because a noise-driven search satisfies the
/// objective-stall stop exactly like a converged one (the objective stops improving and the
/// gradient norm plateaus). Nothing downstream re-checked it, so `gradient = fd` and
/// `gradient = auto` reported first-evaluation objectives of `6082.24` and `−5.48` for the
/// same model at the same estimates, making ΔOFV model selection gradient-path-dependent.
///
/// This EBE is **not** multimodal — eight seeds under the analytic gradient (itself verified
/// against FD of the predictor to 2.6e-7) all reach the same mode — so the two routes must
/// return it. Fails without the runaway guard: the FD route returns the runaway instead.
///
/// Not under `inner_optimizer = nelder_mead` (#2588): there the cold primary search is the
/// same derivative-free Nelder–Mead from η = 0 the guard recovers with, and the certificate's
/// move keeps it inside the runaway limit. Measured on this fixture under NM, both routes end
/// `NmMoved` at
/// `ηᵀΩ⁻¹η = 5.13` against the limit of 300, so the guard never runs and its exit swap
/// (`ebe_exit = certified(cold_ok)`, which clears `nm_polished`) has no NM fixture. Reaching
/// it would need a warm start past the limit inside a far, higher basin; none is cheap.
#[test]
fn fd_inner_ebe_runaway_on_floored_row_is_recovered() {
    let model_src = "[parameters]\n  theta KEL(0.05, 0.001, 5.0)\n  theta VC(3, 0.1, 100.0)\n  theta KSS(10, 0.1, 500.0)\n  theta KINT(0.5, 0.01, 50.0)\n  theta KDEG(0.05, 0.001, 5.0)\n  theta RBASE(20, 0.5, 500.0)\n  omega IIV_KEL   ~ 0.09\n  omega IIV_VC    ~ 0.04\n  omega IIV_RBASE ~ 0.09\n  sigma PROP_DRUG ~ 0.15 (sd)\n  sigma PROP_TGT  ~ 0.20 (sd)\n[individual_parameters]\n  KEL   = KEL * exp(IIV_KEL)\n  VC    = VC * exp(IIV_VC)\n  RBASE = RBASE * exp(IIV_RBASE)\n  KSS   = KSS\n  KINT  = KINT\n  KDEG  = KDEG\n  KSYN  = RBASE * KDEG\n[structural_model]\n  ode(states=[CENT, RTOT])\n[odes]\n  init(RTOT) = RBASE\n  CT = CENT / VC\n  RT = RTOT\n  BB = CT - RT - KSS\n  CF = 0.5 * (BB + sqrt(BB*BB + 4*KSS*CT))\n  FB = CF / (KSS + CF)\n  d/dt(CENT) = -KEL * CF * VC - RT * KINT * FB * VC\n  d/dt(RTOT) = KSYN - KDEG * RT - (KINT - KDEG) * RT * FB\n[scaling]\n  y[CMT=1] = CENT / VC\n  y[CMT=3] = RTOT\n[error_model]\n  CMT=1: DV ~ proportional(PROP_DRUG)\n  CMT=3: DV ~ proportional(PROP_TGT)\n[fit_options]\n  method     = focei\n  ode_reltol = 1e-9\n  ode_abstol = 1e-9\n";

    // (time, cmt, DV) exactly as the gist's subject 7 — the `112 / cmt 1 / 4.7e-05` row is
    // the one whose proportional variance floors.
    let rows: [(f64, usize, f64); 23] = [
        (0.083, 1, 183.756742),
        (0.083, 3, 15.161013),
        (0.25, 1, 204.703415),
        (0.25, 3, 14.124375),
        (1.0, 1, 194.836064),
        (1.0, 3, 11.059003),
        (3.0, 1, 189.142239),
        (3.0, 3, 5.061678),
        (7.0, 1, 112.589072),
        (7.0, 3, 2.117357),
        (14.0, 1, 121.725206),
        (14.0, 3, 1.917394),
        (28.0, 1, 72.126391),
        (28.0, 3, 2.068264),
        (42.0, 1, 25.918106),
        (42.0, 3, 2.43914),
        (56.0, 1, 15.509434),
        (56.0, 3, 3.649646),
        (84.0, 1, 0.161923),
        (84.0, 3, 12.591933),
        (112.0, 1, 4.7e-05),
        (112.0, 3, 18.294563),
        (126.0, 3, 17.544296),
    ];
    let n = rows.len();
    let subject = Subject {
        id: "7".into(),
        doses: vec![DoseEvent::new(0.0, 600.0, 1, 0.0, false, 0.0)],
        obs_times: rows.iter().map(|r| r.0).collect(),
        observations: rows.iter().map(|r| r.2).collect(),
        obs_cmts: rows.iter().map(|r| r.1).collect(),
        cens: vec![0; n],
        occasions: vec![1; n],
        ..Default::default()
    };

    let base = crate::parser::model_parser::parse_model_string(model_src)
        .expect("QSS TMDD model with a parameter-dependent init parses");
    let params = base.default_params.clone();

    // Precondition: the terminal drug row really is at the variance floor at η = 0. Without
    // this the test would pass vacuously if the model or data ever drifted out of the regime
    // that produces the runaway.
    let preds = crate::pk::compute_predictions_with_tv(&base, &subject, &params.theta, &[0.0; 3]);
    assert!(
        base.residual_variance_at(1, preds[20], &params.sigma.values) <= 1e-12,
        "terminal drug prediction {} must drive its proportional variance to the floor",
        preds[20]
    );

    let solve = |gm: GradientMethod| -> Vec<f64> {
        let mut m = crate::parser::model_parser::parse_model_string(model_src).unwrap();
        m.gradient_method = gm;
        find_ebe(&m, &subject, &params, 50, 1e-5, None, None, 0).eta.iter().copied().collect()
    };
    let eta_auto = solve(GradientMethod::Auto);
    let eta_fd = solve(GradientMethod::Fd);

    // Both routes must land in the prior-plausible region — the runaway sat at ~9000.
    for (label, eta) in [("auto", &eta_auto), ("fd", &eta_fd)] {
        let maha = ebe_prior_maha(eta, &params.omega);
        assert!(
            maha < RUNAWAY_EBE_MAHA_PER_ETA * base.n_eta as f64,
            "{label} EBE {eta:?} is a prior runaway (ηᵀΩ⁻¹η = {maha})"
        );
    }
    // …and on the *same* mode, since this subject's individual objective is unimodal.
    for k in 0..base.n_eta {
        assert!(
            (eta_auto[k] - eta_fd[k]).abs() < 1e-3,
            "η[{k}]: analytic {} vs FD {} — the FOCEI objective must not depend on the \
             gradient route",
            eta_auto[k],
            eta_fd[k]
        );
    }
}

/// A subject with an `EVID 3/4` reset makes `cacheable_schedule` return `Some`; a plain
/// subject with neither a reset nor a time-varying covariate makes it return `None` (see
/// `cacheable_schedule`'s guard). `run_inner_loop_warm_map_cached` must produce results
/// bit-identical to the uncached `run_inner_loop_warm` in both cases — including when
/// `build_schedule_cache`'s per-subject `Some`/`None` entries are mixed in the same
/// population, which is the scenario that would expose an index misalignment between the
/// cache and `population.subjects`.
#[test]
fn cached_schedule_inner_loop_matches_uncached() {
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(0.2, 0.001, 10.0)\n  theta TVV(10.0, 0.1, 500.0)\n  omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.04\n  sigma PROP_ERR ~ 0.04\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV * exp(ETA_V)\n[structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ proportional(PROP_ERR)\n",
    )
    .expect("parse one_cpt_iv model");
    let params = &model.default_params;

    let obs_times = vec![1.0, 4.0, 8.0, 24.0];
    let n = obs_times.len();
    let no_reset_subject = Subject {
        id: "no-reset".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: obs_times.clone(),
        observations: vec![8.0, 5.0, 3.0, 1.0],
        obs_cmts: vec![1; n],
        cens: vec![0; n],
        occasions: vec![1; n],
        ..Default::default()
    };
    let reset_subject = Subject {
        id: "reset".into(),
        doses: vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            // Steady state at the reset: that pair takes the event walk, so a schedule.
            DoseEvent::new(12.0, 100.0, 1, 0.0, true, 12.0),
        ],
        obs_times: vec![1.0, 4.0, 8.0, 13.0, 16.0, 20.0],
        observations: vec![8.0, 5.0, 3.0, 8.0, 5.0, 3.0],
        obs_cmts: vec![1; 6],
        reset_times: vec![12.0],
        cens: vec![0; 6],
        occasions: vec![1; 6],
        ..Default::default()
    };
    assert!(!no_reset_subject.has_resets());
    assert!(reset_subject.has_resets());

    let population = Population {
        subjects: vec![
            no_reset_subject.clone(),
            reset_subject.clone(),
            no_reset_subject,
            reset_subject,
        ],
        covariate_names: Vec::new(),
        dv_column: "DV".to_string(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let schedules = build_schedule_cache(&model, &population);
    assert!(schedules[0].is_none());
    assert!(schedules[1].is_some());
    assert!(schedules[2].is_none());
    assert!(schedules[3].is_some());

    let uncached = run_inner_loop_warm(&model, &population, params, 50, 1e-8, None, None, 0, 0);
    let cached = run_inner_loop_warm_map_cached(
        &model,
        &population,
        params,
        50,
        1e-8,
        None,
        None,
        0,
        0,
        &schedules,
        InnerSolvePolicy::default(),
        None,
        None,
        |_, _| (),
    );

    for i in 0..population.subjects.len() {
        assert_eq!(
            uncached.0[i].as_slice(),
            cached.0[i].as_slice(),
            "subject {i}: η̂ diverged between the cached and uncached inner loop"
        );
        assert_eq!(
            uncached.1[i].as_slice(),
            cached.1[i].as_slice(),
            "subject {i}: Jacobian diverged between the cached and uncached inner loop"
        );
    }
    assert_eq!(uncached.2.n_unconverged, cached.2.n_unconverged);
    assert_eq!(uncached.2.n_fallback, cached.2.n_fallback);
    assert_eq!(uncached.2.n_start_rejected, cached.2.n_start_rejected);
}

// ── #1519: the flip-flop reroute must switch the inner stall stop on ────────────────
//
// A transit closed form is rerouted to its ODE twin whenever `ke = CL/V` reaches the
// tilting abscissa `KTR = (n+1)/MTT` (`crate::pk::effective_model_for_eval`). That reroute
// is decided per `(θ, η)`, so `CompiledModel::effective_for` — which sees only the
// subject-static reroutes — cannot see it, and the objective-stall stop was left off for
// exactly the subjects whose objective had become an RK45 integration.

/// A transit model whose `[parameters]` block is spelled by the caller, so the only thing
/// that differs between the two sides of the flip-flop gate is `(TVCL, TVV, TVMTT, TVN)`.
fn flip_flop_transit_model(cl: f64, v: f64, mtt: f64, n: f64) -> CompiledModel {
    crate::parser::model_parser::parse_model_string(&flip_flop_transit_src(cl, v, mtt, n))
        .expect("1-cpt transit model with a proportional error parses")
}

/// [`flip_flop_transit_model`]'s source.
fn flip_flop_transit_src(cl: f64, v: f64, mtt: f64, n: f64) -> String {
    format!(
        "[parameters]
  theta TVCL({cl}, 0.1, 100.0)
  theta TVV({v}, 5.0, 500.0)
  theta TVMTT({mtt}, 0.05, 24.0)
  theta TVN({n}, 0.0, 30.0)
  omega ETA_CL ~ 0.307804
  omega ETA_V  ~ 0.00001
  sigma PROP_ERR ~ 1.161107 (sd)

[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V   = TVV  * exp(ETA_V)
  MTT = TVMTT
  NTR = TVN

[structural_model]
  pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT)

[error_model]
  DV ~ proportional(PROP_ERR)

[fit_options]
  method = focei
"
    )
}

/// [`flip_flop_transit_model`] as inverse-Gaussian absorption, `MAT = mat`, `CV² = cv2`
/// (abscissa `1/(2·MAT·CV²)`): since #3258 transit has no flip-flop reroute, so the switch
/// these tests pin is IG's.
fn flip_flop_ig_model(cl: f64, v: f64, mat: f64, cv2: f64) -> CompiledModel {
    flip_flop_ig_model_with(cl, v, mat, cv2, "")
}

/// [`flip_flop_ig_model`] with `extra` appended to its `[fit_options]`.
fn flip_flop_ig_model_with(cl: f64, v: f64, mat: f64, cv2: f64, extra: &str) -> CompiledModel {
    let src = flip_flop_transit_src(cl, v, mat, cv2).replace(
        "pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT)",
        "pk one_cpt_ig(cl=CL, v=V, mat=MTT, cv2=NTR)",
    ) + extra;
    crate::parser::model_parser::parse_model_string(&src).expect("1-cpt IG model parses")
}

/// The IG crossing fixture: [`flip_flop_ig_model`] at `(TVCL, 110, MAT 24, CV² 0.5)` —
/// abscissa `1/(2·24·0.5) = 0.0417`, so `ke = TVCL/110` is in domain at `η = 0` for
/// `TVCL ≤ 4.5` — with a subject whose six observations are the model's own prediction at
/// `η_CL = 0.3`, so the mode lands past the abscissa (`η̂_CL ≈ 0.54` at `TVCL = 4`) and a cold
/// solve crosses into the ODE twin partway through its search (#3258: IG's reroute is the one
/// left; the transit #1521 fixture no longer crosses anything).
fn ig_crossing_fixture(tvcl: f64) -> (CompiledModel, Subject) {
    let m = flip_flop_ig_model(tvcl, 110.0, 24.0, 0.5);
    let mut subject = flip_flop_transit_subject();
    subject.obs_times = vec![1.1, 4.29, 8.0, 15.06, 27.78, 48.0];
    let n = subject.obs_times.len();
    subject.obs_cmts = vec![1; n];
    subject.cens = vec![0; n];
    subject.occasions = vec![1; n];
    subject.observations =
        crate::pk::compute_predictions_with_tv(&m, &subject, &m.default_params.theta, &[0.3, 0.0]);
    (m, subject)
}

/// Subject 2 of `data/datsim_oral.csv`, verbatim — one of the 16 subjects that #1519
/// measured declining to the FD outer-gradient salvage on `examples/one_cpt_transit.ferx`.
fn flip_flop_transit_subject() -> Subject {
    let rows: &[(f64, f64)] =
        &[(1.1, 4.843084), (4.29, 3.051025), (15.06, -3.107715), (27.78, -12.149598)];
    let n = rows.len();
    Subject {
        id: "2".into(),
        doses: vec![DoseEvent::new(0.0, 10000.0, 1, 0.0, false, 0.0)],
        obs_times: rows.iter().map(|r| r.0).collect(),
        observations: rows.iter().map(|r| r.1).collect(),
        obs_cmts: vec![1; n],
        cens: vec![0; n],
        occasions: vec![1; n],
        ..Default::default()
    }
}

/// The gate itself, asserted on **both** sides in one test so forcing either branch reddens
/// it — and with the straddle asserted on the underlying predicate, so the pair cannot
/// silently drift onto one side of the abscissa and become a tautology.
///
/// The regression: `inner_stall_enabled` keys on `CompiledModel::effective_for`, which is
/// blind to the parameter-dependent flip-flop reroute. That blindness is asserted directly
/// (it reads `false` on *both* sides), so a reader cannot mistake the old spelling for one
/// that merely needed different parameters.
///
/// Since #3258 the reroute is IG's alone, so the fixture is IG; the same flipped point as
/// transit is served in closed form and must keep `gnorm < tol` (the negative, last).
#[test]
fn inner_stall_enabled_at_straddles_the_flip_flop_abscissa() {
    // ke = 5/50 = 0.1 against 1/(2·1·0.25) = 2 — in domain, closed form.
    let in_domain = flip_flop_ig_model(5.0, 50.0, 1.0, 0.25);
    // ke = 80/110 = 0.727 against 1/(2·24·1) = 0.0208 — flip-flop, ODE twin.
    let flipped = flip_flop_ig_model(80.0, 110.0, 24.0, 1.0);
    let subject = flip_flop_transit_subject();
    let eta = [0.0, 0.0];

    // The straddle, on the predicate the reroute is built from.
    assert!(
        !crate::pk::absorption_flip_flop_at(
            &in_domain,
            &subject,
            &in_domain.default_params.theta,
            &eta
        ),
        "fixture drift: the in-domain arm must satisfy ke < KTR"
    );
    assert!(
        crate::pk::absorption_flip_flop_at(&flipped, &subject, &flipped.default_params.theta, &eta),
        "fixture drift: the flipped arm must violate ke < KTR"
    );

    // Neither model carries an `[odes]` block, and the subject has no TV covariate and no
    // occasion, so the subject-static reroute reads `false` on both sides — it is not that it
    // needed better parameters, it cannot see this reroute at all.
    assert!(!inner_stall_enabled(&in_domain, &subject));
    assert!(!inner_stall_enabled(&flipped, &subject));

    // Both sides of the gate under test.
    assert!(
        !inner_stall_enabled_at(&in_domain, &subject, &in_domain.default_params.theta, &eta),
        "an in-domain closed-form subject has an exact objective and must keep `gnorm < tol`"
    );
    assert!(
        inner_stall_enabled_at(&flipped, &subject, &flipped.default_params.theta, &eta),
        "a flip-flop subject's objective is an RK45 solve and must get the stall stop"
    );
    // ke = 0.727 against KTR = (0+1)/24 = 0.0417: transit flip-flop, served in closed form.
    let transit = flip_flop_transit_model(80.0, 110.0, 24.0, 0.0);
    assert!(
        !inner_stall_enabled_at(&transit, &subject, &transit.default_params.theta, &eta),
        "#3258: a transit flip-flop subject is exact and must keep `gnorm < tol`"
    );
}

/// The behavioural regression: a flip-flop-rerouted subject's inner solve must terminate on the
/// objective-stall stop rather than exhausting its budget and buying the Nelder-Mead recovery
/// -- which does not merely cost time, it *moves* the returned eta_hat to a worse point.
///
/// #1519 measured it on a transit subject; since #3258 transit flip-flop is a closed form, so the
/// fixture is the IG crossing fixture (`TVCL = 4.5`) solved from a start already past the
/// abscissa (`η_CL = 0.4`), where the objective is the twin's RK45 solve from iteration 0. IG's
/// `igd()` twin is non-stiff, so at default tolerance its noise never blocks `gnorm < tol` and the
/// gate cannot be seen; the twin here runs at `ode_reltol = 1e-2`, which restores the noise
/// floor the stall stop exists for. Measured, `inner_tol = 1e-6`:
///
/// | | `used_fallback` | gradient L2 norm at the returned eta_hat |
/// |---|---|---|
/// | with the flip-flop-aware gate | `false` | **8.1e-3** |
/// | gate blind to the reroute (`EvalRoute::at` keyed on `effective_for`) | `true` | **9.3e-2** |
///
/// so the norm bound is `2e-2`: 2.5x over the realised value, 4.6x under the mutation's.
///
/// `used_fallback` is asserted because it names the mechanism; the norm because a future
/// recovery that happened not to set that flag would still have to land somewhere sane.
///
/// The in-domain arm is asserted in the same test so a mutation that switches the stall stop
/// on *unconditionally* -- which would silence the flipped arm just as well -- reddens it
/// too: an exact closed-form objective must still stop on `gnorm < tol`, not on a plateau.
#[test]
fn a_flip_flop_subject_stops_instead_of_falling_back_to_nelder_mead() {
    let (_, subject) = ig_crossing_fixture(4.5);
    let flipped = flip_flop_ig_model_with(
        4.5,
        110.0,
        24.0,
        0.5,
        "  ode_reltol = 1e-2\n  ode_abstol = 1e-4\n",
    );
    let gnorm_at = |m: &CompiledModel, p: &crate::types::ModelParameters, eta: &[f64]| -> f64 {
        let g = analytic_eta_nll_gradient(m, &subject, &p.theta, eta, &p.omega, &p.sigma.values)
            .expect("the analytic eta-gradient is in scope for a 1-cpt IG subject");
        let n = grad_norm_metric(&g, None);
        assert!(n.is_finite(), "the gradient at the returned eta_hat must be finite");
        n
    };

    let flipped_params = flipped.default_params.clone();
    let start = [0.4_f64, 0.0];
    assert!(
        crate::pk::absorption_flip_flop_at(&flipped, &subject, &flipped_params.theta, &start),
        "fixture drift: the start must be past the abscissa"
    );
    let res = find_ebe(&flipped, &subject, &flipped_params, 200, 1e-6, Some(&start), None, 0);
    eprintln!(
        "#3258 stall: fallback {} gnorm {:e}",
        res.used_fallback,
        gnorm_at(&flipped, &flipped_params, res.eta.as_slice())
    );
    assert!(
        !res.used_fallback,
        "the flip-flop subject's inner solve ran out of budget and recovered with \
         Nelder-Mead (eta_hat = {:?}); the stall stop did not fire",
        res.eta.as_slice()
    );
    assert!(res.converged, "the stall stop must report a terminated solve");
    let flipped_gnorm = gnorm_at(&flipped, &flipped_params, res.eta.as_slice());
    assert!(
        flipped_gnorm < 2e-2,
        "the stall stop must return the BFGS descent point, not a Nelder-Mead excursion \
         (norm = {flipped_gnorm:e})"
    );

    // The other side of the gate: an in-domain closed-form subject is exact, reaches
    // `gnorm < tol`, and must not be handed the stall stop by this change.
    let in_domain = flip_flop_ig_model(5.0, 50.0, 1.0, 0.25);
    let in_params = in_domain.default_params.clone();
    let exact = find_ebe(&in_domain, &subject, &in_params, 200, 1e-6, None, None, 0);
    assert!(
        exact.converged && !exact.used_fallback,
        "an in-domain closed-form subject must still converge on the exact `gnorm < tol` test"
    );
    let exact_gnorm = gnorm_at(&in_domain, &in_params, exact.eta.as_slice());
    assert!(
        exact_gnorm < 1e-6,
        "the in-domain arm must still stop on stationarity, not on a plateau \
         (norm = {exact_gnorm:e})"
    );
}

/// The crossing case, found in review of PR #1521: a solve that **starts in domain and
/// enters the flip-flop regime partway through the search**. Since #3258 it is the IG crossing
/// fixture ([`ig_crossing_fixture`]); the table below is #1521's transit measurement, and the
/// IG one: returned `η_CL` 0.5446694 / 0.5600088, `used_fallback` `false` / `false` with the
/// latched gate; with the gate blind to the reroute the `TVCL = 4` solve falls back (`true`),
/// which is the kill. Against the forced-stall-on reference: 4.7e-5 (`TVCL = 4`, the two
/// solves' different plateau stops) and 1.1e-9; the bound below is `1e-4`.
///
/// The first cut of this fix read the reroute once, at the solve's start point, so a
/// subject whose `eta` walks across the abscissa mid-search kept the exact `gnorm < tol`
/// criterion against an objective that had already become an RK45 integration — the very
/// thing the fix exists to stop. Both of the earlier tests use cold starts that stay on
/// their initial side of the boundary, so neither could see it.
///
/// Fixture: `KTR = (0+1)/24 = 0.041667`. At `TVCL = 4.0` the start point sits at
/// `ke = 4.0/110 = 0.0364` — in domain — and the search walks `ETA_CL` to `+0.255`, where
/// `ke = 0.0364 e^{0.255} = 0.0470 > KTR`. `TVCL = 4.5` (`ke_0 = 0.0409`, within 2% of the
/// abscissa) is the tighter of the pair. Both were the reviewer's own reproduction.
///
/// | | `used_fallback` | returned `ETA_CL` |
/// |---|---|---|
/// | latched per-iterate gate (`TVCL = 4.0` / `4.5`) | `false` / `false` | 0.25499040 / 0.27412893 |
/// | start-point gate only | **`true`** / **`true`** | 0.25499040 / 0.27412893 |
///
/// **`used_fallback` is the assertion that dies under that mutation; the `eta` bound does
/// not** — the Nelder-Mead recovery returns the same point here, to 2e-16. The `eta` bound
/// is therefore not a second kill but a guard on the cheaper exit: it pins that stopping on
/// the stall instead of grinding to the budget did not move the answer, measured against a
/// forced-stall-on reference. That reference is the same production `find_ebe` on the same
/// model and theta, warm-started at `eta = [0.40, 0]` — already past the abscissa, asserted
/// below — so its start-point gate is on from iteration 0 whatever the latch does.
///
/// Realised max-abs agreement against that reference (#1521, transit): **3.708e-7** and
/// **2.660e-6**; on the IG fixture (#3258): 4.7e-5 and 1.1e-9, so the bound is `1e-4` (2x).
/// The residual is the two solves' different start points, not the stall policy.
#[test]
fn a_solve_that_crosses_the_flip_flop_abscissa_mid_search_still_stalls() {
    // Already past the abscissa at every `TVCL` below, so the reference solve has the stall
    // stop on from its own start point.
    let past_the_boundary = [0.40_f64, 0.0];

    for tvcl in [4.0_f64, 4.5] {
        let (m, subject) = ig_crossing_fixture(tvcl);
        let p = m.default_params.clone();
        let cold = vec![0.0; m.n_eta];

        let res = find_ebe(&m, &subject, &p, 200, 1e-6, None, None, 0);

        // The straddle, asserted so the fixture cannot silently stop crossing.
        assert!(
            !crate::pk::absorption_flip_flop_at(&m, &subject, &p.theta, &cold),
            "TVCL = {tvcl}: fixture drift, the start point must be *in* the closed form's \
             domain or this is not the crossing case"
        );
        assert!(
            crate::pk::absorption_flip_flop_at(&m, &subject, &p.theta, res.eta.as_slice()),
            "TVCL = {tvcl}: fixture drift, the solve must end *past* the abscissa \
             (eta_hat = {:?})",
            res.eta.as_slice()
        );

        assert!(
            !res.used_fallback,
            "TVCL = {tvcl}: a solve that entered the ODE regime mid-search still ran out of \
             budget and recovered with Nelder-Mead; the stall policy did not follow the \
             iterate (eta_hat = {:?})",
            res.eta.as_slice()
        );
        assert!(res.converged, "TVCL = {tvcl}: the stall stop must terminate the solve");

        // Forced-stall-on reference: same model, same theta, start already rerouted.
        assert!(
            crate::pk::absorption_flip_flop_at(&m, &subject, &p.theta, &past_the_boundary),
            "TVCL = {tvcl}: fixture drift, the reference start must itself be rerouted or it \
             is not a forced-stall-on run"
        );
        let forced = find_ebe(&m, &subject, &p, 200, 1e-6, Some(&past_the_boundary), None, 0);
        assert!(
            !forced.used_fallback,
            "TVCL = {tvcl}: the reference run is supposed to have the stall stop on throughout"
        );
        let worst = res.eta.iter().zip(forced.eta.iter()).fold(0.0f64, |acc, (a, b)| {
            assert!(
                a.is_finite() && b.is_finite(),
                "TVCL = {tvcl}: a non-finite eta cannot be folded into a max"
            );
            acc.max((a - b).abs())
        });
        eprintln!("#3258 crossing TVCL = {tvcl}: {worst:e} from the forced-stall-on reference");
        assert!(
            worst < 1e-4,
            "TVCL = {tvcl}: the crossing solve landed {worst:e} from the forced-stall-on \
             reference"
        );
    }
}

/// Non-interaction FOCE EBE search: the residual variance held at `f(η = 0)` (#1722).
mod frozen_ebe_variance {
    use super::*;
    use crate::stats::likelihood::{
        individual_nll_into_prepared_with_schedule_frozen, individual_nll_iov_frozen,
        population_variance_preds, population_variance_preds_iov,
    };
    use crate::types::EstimationMethod;

    /// `warfarin_iov` at NONMEM's FOCE estimates (σ ≈ 19%, `nonmem_anchor/foce_ebe_freeze_iov`).
    pub(crate) fn iov_fixture() -> (CompiledModel, Population, ModelParameters) {
        let prep = crate::prepare_run("examples/warfarin_iov.ferx", Some("data/warfarin_iov.csv"))
            .expect("prepare");
        let mut p = prep.init_params.clone();
        p.theta = vec![0.315410, 8.38248, 2.64431];
        p.omega =
            OmegaMatrix::from_diagonal(&[0.446654, 0.0125169, 1.07769], p.omega.eta_names.clone());
        let names = p.omega_iov.as_ref().unwrap().eta_names.clone();
        p.omega_iov = Some(OmegaMatrix::from_diagonal(&[0.04258], names));
        p.sigma.values = vec![0.0370648_f64.sqrt()];
        (prep.parsed.model, prep.population, p)
    }

    /// The non-IOV twin (`nonmem_anchor/foce_ebe_freeze_noiov_fit.ferx`), at NONMEM's
    /// estimates (σ ≈ 21%), optionally with the error model swapped.
    pub(crate) fn noiov_fixture(
        error: Option<&str>,
    ) -> (CompiledModel, Population, ModelParameters) {
        let mut src = std::fs::read_to_string("nonmem_anchor/foce_ebe_freeze_noiov_fit.ferx")
            .expect("model file");
        if let Some(e) = error {
            let sigmas = if e.contains("additive") {
                "sigma ADD_ERR ~ 0.8 (sd)"
            } else {
                "sigma PROP_ERR ~ 0.2 (sd)\n  sigma ADD_ERR ~ 0.3 (sd)"
            };
            src = src
                .replace("DV ~ proportional(PROP_ERR)", e)
                .replace("sigma PROP_ERR ~ 0.2 (sd)", sigmas);
        }
        let model = crate::parser::model_parser::parse_model_string(&src).expect("parse");
        let pop = crate::io::datareader::read_nonmem_csv(
            std::path::Path::new("data/warfarin_iov.csv"),
            None,
            None,
        )
        .expect("data");
        let mut p = model.default_params.clone();
        p.theta = vec![0.143657, 8.83827, 1.22791];
        p.omega = OmegaMatrix::from_diagonal(
            &[0.0831907, 0.00812141, 0.0233209],
            p.omega.eta_names.clone(),
        );
        p.sigma.values[0] = 0.0450339_f64.sqrt();
        (model, pop, p)
    }

    fn nll(
        model: &CompiledModel, s: &Subject, p: &ModelParameters, eta: &[f64],
        frozen: Option<&[f64]>,
    ) -> f64 {
        let keys = model.error_spec.obs_keys(s);
        let mult = model.ruv_obs_mult(s, &p.theta);
        individual_nll_into_prepared_with_schedule_frozen(
            model,
            s,
            &p.theta,
            eta,
            &p.omega,
            &p.sigma.values,
            model.residual_cov_at(p),
            &mut pk::EventPkParams::default(),
            None,
            keys.as_ref(),
            mult.as_deref(),
            &mut Vec::new(),
            &mut DVector::zeros(eta.len()),
            &mut DVector::zeros(eta.len()),
            frozen,
        )
    }

    /// Stacked `[η, κ₁, κ₂]` for an IOV subject.
    fn nll_iov(
        model: &CompiledModel, s: &Subject, p: &ModelParameters, b: &[f64], frozen: Option<&[f64]>,
    ) -> f64 {
        let (n_eta, n_k) = (model.n_eta, model.n_kappa);
        let kappas: Vec<Vec<f64>> = b[n_eta..].chunks(n_k).map(|c| c.to_vec()).collect();
        individual_nll_iov_frozen(
            model,
            s,
            &p.theta,
            &b[..n_eta],
            &kappas,
            &p.omega,
            p.omega_iov.as_ref(),
            &p.sigma.values,
            &mut pk::EventPkParams::default(),
            None,
            frozen,
        )
    }

    fn fd(f: impl Fn(&[f64]) -> f64, x: &[f64]) -> Vec<f64> {
        (0..x.len())
            .map(|k| {
                let h = 1e-6 * (1.0 + x[k].abs());
                let (mut a, mut b) = (x.to_vec(), x.to_vec());
                a[k] += h;
                b[k] -= h;
                (f(&a) - f(&b)) / (2.0 * h)
            })
            .collect()
    }

    fn assert_close(label: &str, got: &[f64], want: &[f64], rel: f64) {
        assert_eq!(got.len(), want.len(), "{label}: length");
        for (k, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(g.is_finite() && w.is_finite(), "{label}[{k}]: {g} / {w}");
            assert!((g - w).abs() <= rel * (1.0 + w.abs()), "{label}[{k}]: analytic {g} vs FD {w}");
        }
    }

    /// T3 (objective): the frozen objective is the closed form
    /// `½[ηᵀΩ⁻¹η + log|Ω| + Σ (y − f(η))²/V⁰ + log V⁰]` with `V⁰ = (f(0)·σ)²`; it equals
    /// the conditional objective at `η = 0` (where `f(η) = f(0)`) and differs from it away
    /// from zero. Both halves in one test, so neither "ignore the frozen point" nor "freeze
    /// unconditionally" can pass it.
    #[test]
    fn frozen_objective_is_the_closed_form_and_straddles_the_conditional() {
        let (model, pop, p) = noiov_fixture(None);
        let s = &pop.subjects[9];
        let f0 = population_variance_preds(&model, s, &p.theta, 3).expect("proportional ⇒ Some");
        let zero = [0.0; 3];
        let at0 = (nll(&model, s, &p, &zero, Some(&f0)), nll(&model, s, &p, &zero, None));
        assert!(
            (at0.0 - at0.1).abs() <= 1e-12 * at0.1.abs(),
            "η = 0: frozen {} vs conditional {}",
            at0.0,
            at0.1
        );
        let eta = [0.3, -0.2, 0.4];
        let frozen = nll(&model, s, &p, &eta, Some(&f0));
        let cond = nll(&model, s, &p, &eta, None);
        let preds = crate::pk::compute_predictions_with_tv(&model, s, &p.theta, &eta);
        let sig = p.sigma.values[0];
        let mut data = 0.0;
        for ((y, f), f0j) in s.observations.iter().zip(&preds).zip(&f0) {
            let v0 = (f0j * sig).powi(2);
            data += (y - f).powi(2) / v0 + v0.ln();
        }
        let prior: f64 = (0..3).map(|k| eta[k] * eta[k] / p.omega.matrix[(k, k)]).sum();
        let want = 0.5 * (prior + p.omega.log_det + data);
        assert!(
            (frozen - want).abs() <= 1e-10 * want.abs(),
            "frozen objective {frozen} vs closed form {want}"
        );
        assert!(
            (frozen - cond).abs() > 1e-2,
            "fixture must separate the conventions at η ≠ 0 (frozen {frozen}, conditional {cond})"
        );
        // IOV twin: same straddle on the stacked [η, κ₁, κ₂].
        let (model, pop, p) = iov_fixture();
        let s = &pop.subjects[9];
        let f0 = population_variance_preds_iov(&model, s, &p.theta, 3, 1, 2).expect("Some");
        let zero = [0.0; 5];
        let (a, b) =
            (nll_iov(&model, s, &p, &zero, Some(&f0)), nll_iov(&model, s, &p, &zero, None));
        assert!((a - b).abs() <= 1e-12 * b.abs(), "IOV η = 0: {a} vs {b}");
        let bvec = [0.3, -0.05, -0.6, 0.15, -0.1];
        let (a, b) =
            (nll_iov(&model, s, &p, &bvec, Some(&f0)), nll_iov(&model, s, &p, &bvec, None));
        assert!((a - b).abs() > 1e-2, "IOV fixture must separate the conventions ({a}, {b})");
    }

    /// T3 (solve): under `Population` every subject's EBE is a stationary point of the
    /// *frozen* objective, and the policy moves it against the conditional solve. A policy
    /// that never reaches the solve leaves the two EBE sets identical; a solve that ignores
    /// the frozen point stops at the conditional mode, where the frozen gradient is O(1).
    #[test]
    fn population_policy_solves_the_frozen_objective() {
        for (label, (model, pop, p)) in [("noiov", noiov_fixture(None)), ("iov", iov_fixture())] {
            let mut moved = 0.0_f64;
            for s in &pop.subjects {
                let solve = |v| find_ebe_with_variance(&model, s, &p, 500, 1e-10, None, None, 0, v);
                let (pop_e, cond_e) =
                    (solve(EbeVariance::Population), solve(EbeVariance::Conditional));
                assert!(pop_e.converged, "{label} {}: frozen solve converged", s.id);
                let stack = |e: &EbeResult| {
                    let mut b = e.eta.as_slice().to_vec();
                    for k in &e.kappas {
                        b.extend_from_slice(k.as_slice());
                    }
                    b
                };
                let (bp, bc) = (stack(&pop_e), stack(&cond_e));
                for (x, y) in bp.iter().zip(&bc) {
                    assert!(x.is_finite() && y.is_finite());
                    moved = moved.max((x - y).abs());
                }
                let g = if model.n_kappa > 0 {
                    let f0 = population_variance_preds_iov(&model, s, &p.theta, 3, 1, 2).unwrap();
                    fd(|b| nll_iov(&model, s, &p, b, Some(&f0)), &bp)
                } else {
                    let f0 = population_variance_preds(&model, s, &p.theta, 3).unwrap();
                    fd(|b| nll(&model, s, &p, b, Some(&f0)), &bp)
                };
                let gmax = g.iter().fold(0.0_f64, |m, v| {
                    assert!(v.is_finite());
                    m.max(v.abs())
                });
                eprintln!("MEASURE {label} {}: frozen |g|max at EBE {gmax:.3e}", s.id);
                assert!(
                    gmax < 1e-4,
                    "{label} {}: frozen-objective gradient {gmax:e} at the EBE",
                    s.id
                );
            }
            eprintln!("MEASURE {label}: max |EBE Population − Conditional| {moved:.3e}");
            assert!(
                moved > 1e-2,
                "{label}: Population EBEs must differ from Conditional ({moved:e})"
            );
        }
    }

    /// T4: the frozen analytic η-gradient against central FD of the frozen objective —
    /// proportional, combined, and IOV — at a point where it differs from the conditional
    /// gradient, so dropping the `∂V/∂η` freeze (or the frozen point) cannot pass.
    #[test]
    fn frozen_analytic_inner_gradient_matches_fd() {
        for (label, err) in
            [("proportional", None), ("combined", Some("DV ~ combined(PROP_ERR, ADD_ERR)"))]
        {
            let (model, pop, p) = noiov_fixture(err);
            assert!(model.has_f_dependent_variance());
            for s in pop.subjects.iter().take(4) {
                let f0 = population_variance_preds(&model, s, &p.theta, 3).unwrap();
                let eta = [0.25, -0.15, 0.35];
                let keys = model.error_spec.obs_keys(s);
                let grad = |frozen: Option<&[f64]>| {
                    analytic_eta_nll_gradient_with_schedule(
                        &model,
                        s,
                        &p.theta,
                        &eta,
                        &p.omega,
                        &p.sigma.values,
                        model.residual_cov_at(&p),
                        None,
                        None,
                        keys.as_ref(),
                        &mut Vec::new(),
                        &mut DVector::zeros(3),
                        &mut DVector::zeros(3),
                        frozen,
                    )
                    .expect("in scope")
                };
                let (g, gc) = (grad(Some(&f0)), grad(None));
                assert_close(label, &g, &fd(|e| nll(&model, s, &p, e, Some(&f0)), &eta), 1e-5);
                let sep = g.iter().zip(&gc).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
                assert!(sep > 1e-2, "{label} {}: frozen vs conditional gradient {sep:e}", s.id);
            }
        }
        let (model, pop, p) = iov_fixture();
        let omega_iov = p.omega_iov.as_ref().unwrap();
        for s in pop.subjects.iter().take(4) {
            let f0 = population_variance_preds_iov(&model, s, &p.theta, 3, 1, 2).unwrap();
            let b = [0.25, -0.05, -0.4, 0.12, -0.08];
            let grad = |frozen: Option<&[f64]>| {
                analytic_eta_nll_gradient_iov_frozen(
                    &model,
                    s,
                    &crate::stats::stacked_layout::StackedLayout::sens_of(&model, s).unwrap(),
                    &p.theta,
                    &b,
                    &p.omega,
                    omega_iov,
                    &p.sigma.values,
                    None,
                    frozen,
                    &mut Vec::new(),
                )
                .expect("IOV in scope")
            };
            let (g, gc) = (grad(Some(&f0)), grad(None));
            assert_close("iov", &g, &fd(|x| nll_iov(&model, s, &p, x, Some(&f0)), &b), 1e-5);
            let sep = g.iter().zip(&gc).fold(0.0_f64, |m, (a, c)| m.max((a - c).abs()));
            assert!(sep > 1e-2, "iov {}: frozen vs conditional gradient {sep:e}", s.id);
        }
    }

    /// The #2656 anchor twin `twin` on its data, with its first subject's residual blocks.
    fn ruv_dense_twin(twin: &str) -> (CompiledModel, Subject) {
        let dir = format!("{}/nonmem_anchor/iiv_ruv_dense", env!("CARGO_MANIFEST_DIR"));
        let src = std::fs::read_to_string(format!("{dir}/{twin}.ferx")).unwrap();
        let parsed = crate::parser::model_parser::parse_full_model(&src).unwrap();
        let (pop, _) = crate::api::read_population_for(
            &parsed.model,
            &parsed.covariate_decls,
            &format!("{dir}/{twin}.csv"),
            None,
            None,
            None,
            &parsed.column_map,
        )
        .unwrap();
        let mut s = pop.subjects[0].clone();
        s.obs_rgroup = crate::stats::residual_error::residual_groups(&parsed.model, &s);
        (parsed.model, s)
    }

    /// #2656: the dense-`R` inner gradient under `iiv_on_ruv`, against central FD of the
    /// objective it steers, at an `η_r` far from 0. `R` couples rows on both fixtures, and
    /// proportional error keeps `∂R/∂f` live, so the scale reaches `R⁻¹`, `∂R/∂η_k` and the
    /// `η_r` column separately. A frozen `R` is `R⁰`, with no scale and no `η_r` data term.
    #[test]
    fn dense_residual_inner_gradient_carries_iiv_on_ruv() {
        for twin in ["pair", "triple"] {
            let (model, s) = ruv_dense_twin(twin);
            let p = model.default_params.clone();
            let r_idx = model.residual_error_eta.expect("iiv_on_ruv");
            let eta = [0.12, -0.08, 0.55];
            let keys = model.error_spec.obs_keys(&s);
            let f0 = population_variance_preds(&model, &s, &p.theta, 3).unwrap();
            let grad = |frozen: Option<&[f64]>| {
                analytic_eta_nll_gradient_with_schedule(
                    &model,
                    &s,
                    &p.theta,
                    &eta,
                    &p.omega,
                    &p.sigma.values,
                    model.residual_cov_at(&p),
                    None,
                    None,
                    keys.as_ref(),
                    &mut Vec::new(),
                    &mut DVector::zeros(3),
                    &mut DVector::zeros(3),
                    frozen,
                )
                .expect("dense in scope")
            };
            let got = grad(None);
            assert_close(twin, &got, &fd(|e| nll(&model, &s, &p, e, None), &eta), 1e-5);
            let frozen = grad(Some(&f0));
            assert_close(twin, &frozen, &fd(|e| nll(&model, &s, &p, e, Some(&f0)), &eta), 1e-5);
            // Under a frozen `R` only the prior reads `η_r`.
            let prior = p.omega.inv[(r_idx, r_idx)] * eta[r_idx];
            assert!((frozen[r_idx] - prior).abs() < 1e-10, "{twin}: {frozen:?}");
        }
    }

    /// T4, dense-`R` branch (`block_sigma`, #627): under a frozen `R` the gradient is
    /// `−aₖᵀR⁻¹r + Ω⁻¹η` — no `∂R/∂η` trace term.
    #[test]
    fn frozen_dense_residual_inner_gradient_matches_fd() {
        let model = crate::parser::model_parser::parse_model_string(
            "[parameters]\n  theta TVCL(1.0, 0.01, 10.0) FIX\n  theta TVV(10.0, 0.1, 100.0) FIX\n  omega ETA_CL ~ 0.09 FIX\n  block_sigma (PROP_ERR, ADD_ERR) = [0.04, 0.10, 1.00] FIX\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V  = TVV\n[structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ combined(PROP_ERR, ADD_ERR)\n[fit_options]\n  method = foce\n",
        )
        .expect("parse");
        assert!(!model.residual_correlations.is_empty());
        let mut s = Subject {
            id: "1".into(),
            doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
            obs_times: vec![0.5, 1.0, 2.0, 4.0, 8.0],
            observations: vec![0.0; 5],
            obs_cmts: vec![1; 5],
            cens: vec![0; 5],
            occasions: vec![1; 5],
            ..Default::default()
        };
        let p = model.default_params.clone();
        let preds = crate::pk::compute_predictions_with_tv(&model, &s, &p.theta, &[0.1]);
        s.observations = preds.iter().map(|v| v * 1.15 + 0.3).collect();
        let f0 = population_variance_preds(&model, &s, &p.theta, 1).unwrap();
        let eta = [-0.2];
        let keys = model.error_spec.obs_keys(&s);
        let grad = |frozen: Option<&[f64]>| {
            analytic_eta_nll_gradient_with_schedule(
                &model,
                &s,
                &p.theta,
                &eta,
                &p.omega,
                &p.sigma.values,
                model.residual_cov_at(&p),
                None,
                None,
                keys.as_ref(),
                &mut Vec::new(),
                &mut DVector::zeros(1),
                &mut DVector::zeros(1),
                frozen,
            )
            .expect("dense in scope")
        };
        let (g, gc) = (grad(Some(&f0)), grad(None));
        assert_close("dense", &g, &fd(|e| nll(&model, &s, &p, e, Some(&f0)), &eta), 1e-5);
        assert!((g[0] - gc[0]).abs() > 1e-3, "dense: frozen {} vs conditional {}", g[0], gc[0]);
    }

    /// #1081 T6: the inner η-gradient on the dense path under a `correlation` line,
    /// against central FD of the individual NLL — conditional (the `∂R/∂η` trace
    /// term, through the serial `∂R/∂f`) and frozen. Combined error, so the serial
    /// off-diagonal moves with `f`; two arms of 3 and 2 rows, interleaved, at time
    /// gaps 1.5, 6 and 3, so `car1`'s `ρ^Δt` differs from `ar1`'s `ρ^lag`.
    #[test]
    fn serial_residual_inner_gradient_matches_fd() {
        for kind in ["cs", "ar1", "car1"] {
            let model = crate::parser::model_parser::parse_model_string(&format!(
                "[parameters]\n  theta TVCL(1.0, 0.01, 10.0) FIX\n  theta TVV(10.0, 0.1, 100.0) FIX\n  theta RHO(0.6, -0.4, 0.95) FIX\n  omega ETA_CL ~ 0.09 FIX\n  sigma PROP_ERR ~ 0.2 (sd) FIX\n  sigma ADD_ERR ~ 1.0 (sd) FIX\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V  = TVV\n[structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ combined(PROP_ERR, ADD_ERR)\n  correlation {kind}(RHO) by ARM\n[fit_options]\n  method = focei\n",
            ))
            .expect("parse");
            assert!(model.residual_serial.is_some());
            let arms = [1.0, 2.0, 1.0, 2.0, 1.0];
            let mut s = Subject {
                id: "1".into(),
                doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
                obs_times: vec![0.5, 1.0, 2.0, 4.0, 8.0],
                observations: vec![0.0; 5],
                obs_cmts: vec![1; 5],
                obs_covariates: arms
                    .iter()
                    .map(|a| HashMap::from([("ARM".to_string(), *a)]))
                    .collect(),
                cens: vec![0; 5],
                ..Default::default()
            };
            s.obs_rgroup = crate::stats::residual_error::residual_groups(&model, &s);
            assert_eq!(s.obs_rgroup, vec![1, 2, 1, 2, 1]);
            let p = model.default_params.clone();
            let preds = crate::pk::compute_predictions_with_tv(&model, &s, &p.theta, &[0.1]);
            s.observations = preds.iter().map(|v| v * 1.15 + 0.3).collect();
            let f0 = population_variance_preds(&model, &s, &p.theta, 1).unwrap();
            let eta = [-0.2];
            let keys = model.error_spec.obs_keys(&s);
            let grad = |frozen: Option<&[f64]>| {
                analytic_eta_nll_gradient_with_schedule(
                    &model,
                    &s,
                    &p.theta,
                    &eta,
                    &p.omega,
                    &p.sigma.values,
                    model.residual_cov_at(&p),
                    None,
                    None,
                    keys.as_ref(),
                    &mut Vec::new(),
                    &mut DVector::zeros(1),
                    &mut DVector::zeros(1),
                    frozen,
                )
                .expect("dense in scope")
            };
            for frozen in [None, Some(f0.as_slice())] {
                assert_close(
                    kind,
                    &grad(frozen),
                    &fd(|e| nll(&model, &s, &p, e, frozen), &eta),
                    1e-6,
                );
            }
            // ρ is live in the objective: the gradient at ρ = 0.6 is not the one an
            // independent `R` gives.
            let mut p0 = p.clone();
            p0.theta[2] = 0.0;
            let indep = fd(|e| nll(&model, &s, &p0, e, None), &eta);
            assert!((grad(None)[0] - indep[0]).abs() > 1e-3, "{kind}: ρ moves the gradient");
        }
    }

    /// T4, M3-censored rows: the censored kernel at `dv_df = 0` and `V = V⁰`.
    #[test]
    fn frozen_m3_inner_gradient_matches_fd() {
        let src = std::fs::read_to_string("examples/warfarin_bloq.ferx")
            .unwrap()
            .replace("sigma PROP_ERR ~ 0.02 (sd)", "sigma PROP_ERR ~ 0.2 (sd)");
        let model = crate::parser::model_parser::parse_model_string(&src).expect("parse");
        let pop = crate::io::datareader::read_nonmem_csv(
            std::path::Path::new("data/warfarin_bloq.csv"),
            None,
            None,
        )
        .unwrap();
        let s = pop.subjects.iter().find(|s| s.cens.iter().any(|&c| c != 0)).unwrap();
        let p = model.default_params.clone();
        let f0 = population_variance_preds(&model, s, &p.theta, 3).unwrap();
        let eta = [0.12, -0.05, 0.2];
        let keys = model.error_spec.obs_keys(s);
        let grad = |frozen: Option<&[f64]>| {
            analytic_eta_nll_gradient_with_schedule(
                &model,
                s,
                &p.theta,
                &eta,
                &p.omega,
                &p.sigma.values,
                model.residual_cov_at(&p),
                None,
                None,
                keys.as_ref(),
                &mut Vec::new(),
                &mut DVector::zeros(3),
                &mut DVector::zeros(3),
                frozen,
            )
            .expect("M3 in scope")
        };
        let (g, gc) = (grad(Some(&f0)), grad(None));
        assert_close("m3", &g, &fd(|e| nll(&model, s, &p, e, Some(&f0)), &eta), 1e-4);
        let sep = g.iter().zip(&gc).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(sep > 1e-3, "m3: frozen vs conditional gradient {sep:e}");
    }

    /// `R⁰` is the variance at every random effect zero, `η_ruv` included (`fit` refuses
    /// `iiv_on_ruv` under a non-interaction stage, so this guards the convention, not a
    /// reachable fit): under a frozen variance `η_ruv` moves only the prior — objective
    /// and analytic gradient alike — while the conditional objective's data term moves.
    #[test]
    fn frozen_variance_carries_no_ruv_eta_data_term() {
        let src = std::fs::read_to_string("nonmem_anchor/foce_ebe_freeze_noiov_fit.ferx")
            .unwrap()
            .replace("omega ETA_KA ~ 0.30", "omega ETA_KA ~ 0.30\n  omega ETA_RUV ~ 0.10")
            .replace(
                "DV ~ proportional(PROP_ERR)",
                "DV ~ proportional(PROP_ERR)\n  iiv_on_ruv = ETA_RUV",
            );
        let model = crate::parser::model_parser::parse_model_string(&src).expect("parse");
        assert_eq!(model.residual_error_eta, Some(3), "fixture: η_ruv is the 4th eta");
        let (_, pop, base) = noiov_fixture(None);
        let mut p = model.default_params.clone();
        p.theta = base.theta.clone();
        p.sigma.values = base.sigma.values.clone();
        let s = &pop.subjects[2];
        let f0 = population_variance_preds(&model, s, &p.theta, 4).unwrap();
        let (lo, hi) = ([0.1, -0.1, 0.2, 0.0], [0.1, -0.1, 0.2, 0.3]);
        let prior = 0.5 * 0.3 * 0.3 / p.omega.matrix[(3, 3)];
        let frozen = nll(&model, s, &p, &hi, Some(&f0)) - nll(&model, s, &p, &lo, Some(&f0));
        assert!((frozen - prior).abs() < 1e-9, "frozen: Δ {frozen} vs prior-only {prior}");
        let cond = nll(&model, s, &p, &hi, None) - nll(&model, s, &p, &lo, None);
        assert!((cond - prior).abs() > 1e-2, "conditional data term must move ({cond})");
        let keys = model.error_spec.obs_keys(s);
        let g = analytic_eta_nll_gradient_with_schedule(
            &model,
            s,
            &p.theta,
            &hi,
            &p.omega,
            &p.sigma.values,
            model.residual_cov_at(&p),
            None,
            None,
            keys.as_ref(),
            &mut Vec::new(),
            &mut DVector::zeros(4),
            &mut DVector::zeros(4),
            Some(&f0),
        )
        .expect("in scope");
        assert_close("ruv", &g, &fd(|e| nll(&model, s, &p, e, Some(&f0)), &hi), 1e-5);
    }

    /// The production FOCE path is the **seeded** one (`InnerHessianSeed::GaussNewton`), and
    /// its light seed fuses BFGS's first gradient. That gradient must be the frozen
    /// objective's: handing BFGS the conditional one sent its first step the wrong way, and
    /// on `warfarin_iov` at a mid-fit point 4–8 of 10 subjects then failed BFGS and fell back
    /// to Nelder–Mead at every outer evaluation — noise the outer L-BFGS stalled on, 1.15
    /// OFV above NONMEM's optimum. The unseeded solve (the tests above) cannot see this.
    #[test]
    fn seeded_population_solve_fuses_the_frozen_gradient() {
        let (model, pop, _) = noiov_fixture(None);
        // ferx's stall point before the fix (θ = 0.13736, 8.73095, 1.64160; ω² = 0.099555,
        // 0.006699, 0.233339; σ = 0.193088).
        let mut p = model.default_params.clone();
        p.theta = vec![0.137360, 8.730946, 1.641600];
        p.omega =
            OmegaMatrix::from_diagonal(&[0.099555, 0.006699, 0.233339], p.omega.eta_names.clone());
        p.sigma.values = vec![0.193088];
        let s = &pop.subjects[0];
        let f0 = population_variance_preds(&model, s, &p.theta, 3).unwrap();
        let keys = model.error_spec.obs_keys(s);
        let eta = [0.2, -0.1, 0.3];
        let fused = |frozen: Option<&[f64]>| {
            analytic_inner_seed_hessian(
                &model,
                s,
                &p,
                &eta,
                None,
                None,
                keys.as_ref(),
                &mut Vec::new(),
                false,
                frozen,
            )
            .expect("light seed in scope")
            .1
            .expect("light seed fuses a gradient")
        };
        let want = analytic_eta_nll_gradient_with_schedule(
            &model,
            s,
            &p.theta,
            &eta,
            &p.omega,
            &p.sigma.values,
            model.residual_cov_at(&p),
            None,
            None,
            keys.as_ref(),
            &mut Vec::new(),
            &mut DVector::zeros(3),
            &mut DVector::zeros(3),
            Some(&f0),
        )
        .unwrap();
        let (gf, gc) = (fused(Some(&f0)), fused(None));
        assert_close("fused", &gf, &want, 1e-12);
        let sep = gf.iter().zip(&gc).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(sep > 1e-2, "frozen vs conditional fused gradient {sep:e}");

        // The production warm, seeded solve: warm-started from the conditional modes, as an
        // outer evaluation after a step is. Every subject converges on the frozen mode, and
        // none falls back.
        let warm: Vec<DVector<f64>> = pop
            .subjects
            .iter()
            .map(|s| {
                find_ebe_with_variance(
                    &model,
                    s,
                    &p,
                    200,
                    1e-8,
                    None,
                    None,
                    0,
                    EbeVariance::Conditional,
                )
                .eta
            })
            .collect();
        let (etas, _, stats, _) = run_inner_loop_warm_seeded(
            &model,
            &pop,
            &p,
            200,
            1e-6,
            Some(&warm),
            None,
            0,
            0,
            InnerHessianSeed::GaussNewton,
            &crate::types::FitOptions {
                method: EstimationMethod::Foce,
                interaction: false,
                ..Default::default()
            },
            PrevEtas::Placeholder,
        );
        assert_eq!(stats.n_fallback, 0, "no frozen solve may fall back to Nelder–Mead");
        assert_eq!(stats.n_unconverged, 0, "every frozen solve converges");
        for (s, e) in pop.subjects.iter().zip(&etas) {
            let f0 = population_variance_preds(&model, s, &p.theta, 3).unwrap();
            let g = fd(|b| nll(&model, s, &p, b, Some(&f0)), e.as_slice());
            let gmax = g.iter().fold(0.0_f64, |m, v| {
                assert!(v.is_finite());
                m.max(v.abs())
            });
            assert!(gmax < 1e-4, "{}: frozen gradient {gmax:e} at the seeded EBE", s.id);
        }
    }

    /// T7: the EBEs every estimator *reports* under `interaction = false` are modes of the
    /// frozen objective — the Sheiner–Beal marginal they are scored under — and under
    /// `interaction = true` modes of the conditional one. One fixture, one fit per stage, each
    /// asserted separately so a failure names the path: the FOCE final inner loop, the
    /// Gauss–Newton driver, SAEM's final OFV pass, VI's final EBE pass, and the standalone
    /// IMP evaluation stage. Both sides of the gate per method where the method takes both,
    /// so a path that ignores the convention fails one half whichever way it is wired.
    #[test]
    fn reported_ebes_follow_the_marginal_of_every_stage() {
        let (model, pop, p) = noiov_fixture(None);
        let base = crate::types::FitOptions {
            outer_maxiter: 0,
            run_covariance_step: false,
            verbose: false,
            saem_n_exploration: 2,
            saem_n_convergence: 0,
            saem_n_mh_steps: 1,
            saem_seed: Some(7),
            vi_iters: 5,
            ..Default::default()
        };
        let cases: Vec<(&str, crate::types::FitOptions)> = vec![
            (
                "foce",
                crate::types::FitOptions {
                    method: EstimationMethod::Foce,
                    interaction: false,
                    ..base.clone()
                },
            ),
            (
                "focei",
                crate::types::FitOptions {
                    method: EstimationMethod::FoceI,
                    interaction: true,
                    ..base.clone()
                },
            ),
            (
                "gn",
                crate::types::FitOptions {
                    method: EstimationMethod::FoceGn,
                    interaction: false,
                    ..base.clone()
                },
            ),
            (
                "saem",
                crate::types::FitOptions {
                    method: EstimationMethod::Saem,
                    interaction: false,
                    ..base.clone()
                },
            ),
            (
                "saem+inter",
                crate::types::FitOptions {
                    method: EstimationMethod::Saem,
                    interaction: true,
                    ..base.clone()
                },
            ),
            (
                "vi",
                crate::types::FitOptions {
                    method: EstimationMethod::Vi,
                    interaction: false,
                    ..base.clone()
                },
            ),
            (
                "vi+inter",
                crate::types::FitOptions {
                    method: EstimationMethod::Vi,
                    interaction: true,
                    ..base.clone()
                },
            ),
            (
                "imp-eval",
                crate::types::FitOptions {
                    method: EstimationMethod::Imp,
                    imp_eval_only: true,
                    interaction: false,
                    ..base.clone()
                },
            ),
            (
                "imp-eval+inter",
                crate::types::FitOptions {
                    method: EstimationMethod::Imp,
                    imp_eval_only: true,
                    interaction: true,
                    ..base.clone()
                },
            ),
        ];
        for (label, opts) in cases {
            let r = crate::fit(&model, &pop, &p, &opts).unwrap_or_else(|e| panic!("{label}: {e}"));
            let fp = r_params(&model, &r);
            let frozen_expected = !opts.interaction;
            let (mut worst_own, mut worst_other) = (0.0_f64, f64::INFINITY);
            for (s, sr) in pop.subjects.iter().zip(&r.subjects) {
                let eta = sr.eta.as_slice();
                let f0 = population_variance_preds(&model, s, &fp.theta, 3).unwrap();
                let gmax = |frozen: Option<&[f64]>| {
                    fd(|e| nll(&model, s, &fp, e, frozen), eta).iter().fold(0.0_f64, |m, v| {
                        assert!(v.is_finite(), "{label}: non-finite gradient");
                        m.max(v.abs())
                    })
                };
                let (gf, gc) = (gmax(Some(&f0)), gmax(None));
                let (own, other) = if frozen_expected { (gf, gc) } else { (gc, gf) };
                worst_own = worst_own.max(own);
                worst_other = worst_other.min(other);
            }
            eprintln!(
                "MEASURE {label}: own-objective |g| {worst_own:.2e}, other {worst_other:.2e}"
            );
            assert!(
                worst_own < 1e-3,
                "{label}: reported EBEs are not modes of the {} objective (|g| {worst_own:e})",
                if frozen_expected { "frozen" } else { "conditional" }
            );
            assert!(
                worst_other > 1e-2,
                "{label}: the two objectives must separate here (|g| {worst_other:e})"
            );
        }
    }

    /// `find_ebe_for_stage` — the covariance stencil's, the per-subject FD salvage's and the
    /// mixture class solve's entry point — solves under its stage's convention: bit-identical
    /// to the explicit `Population` solve for a FOCE stage and to the `Conditional` one for a
    /// FOCEI stage, which differ on this fixture.
    #[test]
    fn find_ebe_for_stage_reads_the_stage() {
        let (model, pop, p) = noiov_fixture(None);
        let s = &pop.subjects[9];
        let stage = |interaction: bool| crate::types::FitOptions {
            method: if interaction { EstimationMethod::FoceI } else { EstimationMethod::Foce },
            interaction,
            ..Default::default()
        };
        let solve = |v| find_ebe_with_variance(&model, s, &p, 200, 1e-10, None, None, 0, v);
        let (pop_e, cond_e) = (solve(EbeVariance::Population), solve(EbeVariance::Conditional));
        assert!((&pop_e.eta - &cond_e.eta).amax() > 1e-2, "fixture must separate the modes");
        for (interaction, want) in [(false, &pop_e), (true, &cond_e)] {
            let got =
                find_ebe_for_stage(&model, s, &p, 200, 1e-10, None, None, 0, &stage(interaction));
            for (a, b) in got.eta.iter().zip(want.eta.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "interaction = {interaction}");
            }
        }
    }

    /// T7, covariance FD stencil (#1722 review finding 1): the EBEs `reconverge_population`
    /// re-solves at every stencil point are the stage's convention — bit-identical to the
    /// frozen solve under a FOCE stage and to the conditional one under FOCEI, which differ
    /// here. Every FOCE + proportional/combined covariance step now runs this stencil.
    #[test]
    fn covariance_stencil_reconverges_the_stage_convention() {
        let (model, pop, p) = noiov_fixture(None);
        let x = crate::estimation::parameterization::pack_params(&p);
        // The stencil solves at the unpacked point, which round-trips θ/Ω by ~1 ULP.
        let p = crate::estimation::parameterization::unpack_params(&x, &p);
        let warm: Vec<DVector<f64>> = pop.subjects.iter().map(|_| DVector::zeros(3)).collect();
        let mut sep = 0.0_f64;
        for interaction in [false, true] {
            let stage = crate::types::FitOptions {
                method: if interaction { EstimationMethod::FoceI } else { EstimationMethod::Foce },
                interaction,
                ..Default::default()
            };
            let (_, ehs, _, _) = crate::estimation::covariance::reconverge_population(
                &x, &model, &pop, &p, &warm, &stage, 1e-8, false,
            );
            let want = if interaction { EbeVariance::Conditional } else { EbeVariance::Population };
            let other =
                if interaction { EbeVariance::Population } else { EbeVariance::Conditional };
            let mu = crate::estimation::parameterization::compute_mu_k(
                &model,
                &p.theta,
                stage.mu_referencing,
            );
            for (i, s) in pop.subjects.iter().enumerate() {
                let solve = |v| {
                    find_ebe_with_variance(
                        &model,
                        s,
                        &p,
                        stage.inner_maxiter,
                        1e-8,
                        Some(warm[i].as_slice()),
                        Some(&mu),
                        0,
                        v,
                    )
                    .eta
                };
                let (w, o) = (solve(want), solve(other));
                for (a, b) in ehs[i].iter().zip(w.iter()) {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "interaction {interaction}, subject {}",
                        s.id
                    );
                }
                sep = sep.max((&w - &o).amax());
            }
        }
        assert!(sep > 1e-2, "the conventions must separate on this fixture ({sep:e})");
    }

    /// The fitted parameters of `r` on `model`'s template.
    fn r_params(model: &CompiledModel, r: &crate::types::FitResult) -> ModelParameters {
        let mut p = model.default_params.clone();
        p.theta = r.theta.clone();
        p.omega =
            OmegaMatrix::from_matrix(r.omega.clone(), p.omega.eta_names.clone(), p.omega.diagonal);
        p.sigma.values = r.sigma.clone();
        p
    }

    /// T6: the one decision. `Population` exactly for a Sheiner–Beal stage (FOCE family,
    /// interaction off, no quadrature) with a prediction-dependent error model.
    #[test]
    fn ebe_variance_truth_table() {
        use EstimationMethod::*;
        let (prop, _, _) = noiov_fixture(None);
        let (comb, _, _) = noiov_fixture(Some("DV ~ combined(PROP_ERR, ADD_ERR)"));
        let (add, _, _) = noiov_fixture(Some("DV ~ additive(ADD_ERR)"));
        assert!(!add.error_spec.has_f_dependent_variance(), "fixture: additive");
        // Keyed on the marginal, not the estimator: every method whose EBEs feed the
        // Sheiner–Beal marginal (interaction off, no quadrature) — including a
        // non-interaction SAEM/IMP/Bayes/VI fit's OFV, covariance and SIR evaluations —
        // takes the frozen variance; interaction on, or a quadrature anchor, never does.
        let all = [Foce, FoceI, FoceGn, FoceGnHybrid, Saem, Imp, Impmap, Bayes, Vi];
        for m in [&prop, &comb] {
            for method in all {
                assert_eq!(
                    EbeVariance::for_stage(method, false, 1, m),
                    EbeVariance::Population,
                    "{method:?}"
                );
                assert_eq!(
                    EbeVariance::for_stage(method, true, 1, m),
                    EbeVariance::Conditional,
                    "{method:?} + interaction"
                );
            }
            // Quadrature (Laplace at any node count, FOCEI with n_agq > 1) scores its own
            // marginal at the conditional mode, interaction flag or not.
            for (method, n_agq) in [(Laplace, 1), (Laplace, 3), (FoceI, 3)] {
                for interaction in [false, true] {
                    assert_eq!(
                        EbeVariance::for_stage(method, interaction, n_agq, m),
                        EbeVariance::Conditional,
                        "{method:?} n_agq {n_agq} interaction {interaction}"
                    );
                }
            }
        }
        for method in all {
            assert_eq!(
                EbeVariance::for_stage(method, false, 1, &add),
                EbeVariance::Conditional,
                "additive {method:?}"
            );
        }
        let opts =
            crate::types::FitOptions { method: Foce, interaction: false, ..Default::default() };
        assert_eq!(EbeVariance::for_options(&opts, &prop), EbeVariance::Population);
        assert_eq!(
            EbeVariance::for_options(
                &crate::types::FitOptions { interaction: true, ..opts },
                &prop
            ),
            EbeVariance::Conditional
        );
    }

    /// T6: additive error has no frozen point (`population_variance_preds` is `None`), so a
    /// `Population` solve is the conditional solve bit for bit.
    #[test]
    fn additive_population_solve_is_bit_identical() {
        let (model, pop, mut p) = noiov_fixture(Some("DV ~ additive(ADD_ERR)"));
        p.sigma.values = vec![0.8];
        for s in &pop.subjects {
            assert!(population_variance_preds(&model, s, &p.theta, 3).is_none());
            let a = find_ebe_with_variance(
                &model,
                s,
                &p,
                200,
                1e-8,
                None,
                None,
                0,
                EbeVariance::Population,
            );
            let b = find_ebe_with_variance(
                &model,
                s,
                &p,
                200,
                1e-8,
                None,
                None,
                0,
                EbeVariance::Conditional,
            );
            assert_eq!(a.nll.to_bits(), b.nll.to_bits(), "{}", s.id);
            for (x, y) in a.eta.iter().zip(b.eta.iter()) {
                assert_eq!(x.to_bits(), y.to_bits(), "{}", s.id);
            }
        }
    }
}

/// A subject carrying a TTE record on a drug-driven (ODE-accumulated) hazard resolves its
/// inner η-gradient to **analytic**: the hazard's curves on the η-dual
/// (`cumhaz_hazard_from_states`), off the static walk, or — under a steady-state dose, whose
/// run-in holds the accumulator (#1210) — off the event-driven walk. The control is the same
/// subject without its event record.
#[cfg(feature = "survival")]
#[test]
fn an_ode_hazard_subject_resolves_its_inner_gradient_by_the_walks_scope() {
    use crate::types::{DoseEvent, EventType, ObsRecord};
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]
  theta TVCL(1.0, FIX)
  theta TVV(10.0, FIX)
  theta TVKA(1.0, FIX)
  theta TVH0(0.02, FIX)
  theta TVBETA(0.1, FIX)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.01
[individual_parameters]
  CL   = TVCL * exp(ETA_CL)
  V    = TVV
  KA   = TVKA
  H0   = TVH0
  BETA = TVBETA
[structural_model]
  ode(obs_cmt=central, states=[depot, central])
[odes]
  d/dt(depot)   = -KA * depot
  d/dt(central) = KA * depot - (CL/V) * central
[scaling]
  obs_scale = V
[event_model]
  cmt    = 3
  hazard = H0 * exp(BETA * (central / V))
[error_model]
  DV ~ proportional(PROP_ERR)
",
    )
    .expect("parse the drug-driven joint PK-TTE model");
    let pk_only = Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(1.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![8.0],
        observations: vec![5.0],
        obs_cmts: vec![2],
        cens: vec![0],
        ..Default::default()
    };
    let mut with_event = pk_only.clone();
    with_event.obs_records = vec![ObsRecord::Event {
        time: 20.0,
        event_type: EventType::Exact,
        entry_time: 0.0,
        cmt: 3,
    }];
    assert_eq!(
        resolve_gradient_method(&model, &pk_only),
        InnerGradientMethod::Analytic,
        "control: the PK-only subject is in the analytic provider's scope"
    );
    assert_eq!(
        resolve_gradient_method(&model, &with_event),
        InnerGradientMethod::Analytic,
        "a TTE record on a drug-driven hazard is served by the dual walk"
    );
    let mut ss = with_event.clone();
    ss.doses = vec![DoseEvent::new(1.0, 100.0, 1, 0.0, true, 12.0)];
    assert_eq!(
        resolve_gradient_method(&model, &ss),
        InnerGradientMethod::Analytic,
        "under a steady-state dose the event-driven walk serves the hazard"
    );
}

/// #1861: the FD-fallback warning names each cause with its own count, and the model-level
/// `gradient_method_inner` label stops claiming analytic on a TTE model.
///
/// One model, three subject shapes: `a` (PK only, bolus) runs analytic; `b` (`a` plus an
/// event record) declines on its survival record; `c` (`a` with its bolus replaced by a
/// steady-state infusion into the lagged depot, which the event walk does not serve) declines
/// on its shape. Each population straddles one sentence of the message, so deleting either
/// sentence — or crediting a subject to the wrong one — reddens an arm here; `[a, a]` is the
/// silent control. `[b, b]` must warn although the label already reads FD (the survival
/// cause lifts the all-FD guard), while `[c, c]` under the same FD label stays silent. The label pair is the same model with and without `[event_model]`.
#[cfg(feature = "survival")]
#[test]
fn fd_fallback_warning_names_the_survival_cause_and_the_label_reports_fd() {
    use crate::types::{DoseEvent, EventType, ObsRecord, RateMode};
    const PK: &str = "[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  theta TVF(0.7, 0.05, 1.0)
  theta TVLAMBDA(0.01, 0.0001, 10.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.02 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  KA = TVKA
  F  = TVF
  ALAG = 0.5
[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA, f=F, lagtime=ALAG)
[error_model]
  DV ~ proportional(PROP_ERR)
";
    let tte_src = format!(
        "{PK}[event_model]\n  cmt    = 3\n  family = exponential\n  scale  = TVLAMBDA * exp(ETA_CL)\n"
    );
    let parse = |src: &str| crate::parser::model_parser::parse_model_string(src).expect("parses");
    // The hazard without a program: a TTE term with no exact η-channel, the case whose
    // survival cause the warning names (an analytic hazard *with* one is served).
    let (pk_model, tte_model) =
        (parse(PK), crate::survival::strip_hazard_programs(parse(&tte_src)));

    // Label: the TTE endpoint alone flips it.
    assert!(inner_reports_analytic_model(&pk_model), "control: PK-only is analytic");
    assert!(
        !inner_reports_analytic_model(&tte_model),
        "a TTE model's subjects with event records all run FD"
    );
    assert_eq!(
        crate::build_info::gradient_method_inner(&crate::build_info::BUILD_INFO, &tte_model),
        crate::build_info::GradientMethodKind::FiniteDifferences
    );

    let a = Subject {
        id: "a".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![2.0, 8.0],
        observations: vec![5.0, 3.0],
        obs_cmts: vec![2, 2],
        cens: vec![0, 0],
        ..Default::default()
    };
    let mut b = a.clone();
    b.id = "b".into();
    b.obs_records = vec![ObsRecord::Event {
        time: 20.0,
        event_type: EventType::Exact,
        entry_time: 0.0,
        cmt: 3,
    }];
    let mut c = a.clone();
    c.id = "c".into();
    let mut ss = DoseEvent::new(0.0, 100.0, 1, 50.0, true, 24.0);
    ss.rate_mode = RateMode::Fixed;
    c.doses = vec![ss];
    // Every plan of `c` fails: no regular-path shape declines since #2786.
    crate::parser::model_parser::rhs_regcode::kernel_jit::fail_plans_of(&c);
    let theta = &tte_model.default_params.theta;
    let zeros = [0.0];
    assert_eq!(subject_inner_fd_reason(&tte_model, &a, theta, &zeros), None);
    assert_eq!(
        subject_inner_fd_reason(&tte_model, &b, theta, &zeros),
        Some(InnerFdReason::Survival)
    );
    assert_eq!(
        subject_inner_fd_reason(&tte_model, &c, theta, &zeros),
        Some(InnerFdReason::Shape),
        "fixture precondition: a subject whose plans fail is a shape decline"
    );

    let warn = |subjects: Vec<Subject>| {
        fd_fallback_warning(
            &tte_model,
            &Population {
                subjects,
                covariate_names: Vec::new(),
                dv_column: "DV".into(),
                input_columns: vec![],
                exclusions: None,
                warnings: vec![],
            },
            theta,
        )
    };
    const TTE: &str = "carry a time-to-event (or other non-Gaussian) record whose likelihood \
                       term has no analytic η-gradient";
    const SHAPE: &str = "have a shape no analytic recorder serves";

    assert_eq!(warn(vec![a.clone(), a.clone()]), None, "all-analytic is silent");

    let w = warn(vec![a.clone(), b.clone()]).expect("a mixed TTE population warns");
    assert!(w.starts_with("1 of 2 subjects use finite-difference inner gradients (1 "), "{w}");
    assert!(w.contains(TTE) && !w.contains(SHAPE), "{w}");

    // All-TTE: the label already reads FD, but the warning still fires to name the cause.
    let w = warn(vec![b.clone(), b.clone()]).expect("an all-TTE population warns");
    assert!(
        w.starts_with(&format!("2 of 2 subjects use finite-difference inner gradients (2 {TTE})")),
        "{w}"
    );
    // All-shape under the FD label stays silent: only the survival cause lifts that guard.
    assert_eq!(warn(vec![c.clone(), c.clone()]), None, "all-shape under an FD label");

    let w = warn(vec![a.clone(), c.clone()]).expect("a mixed shape population warns");
    assert!(w.contains(&format!("(1 {SHAPE}")) && !w.contains(TTE), "{w}");

    let w = warn(vec![a, b, c]).expect("both causes warn");
    assert!(
        w.contains(&format!(
            "2 of 3 subjects use finite-difference inner gradients (1 {TTE}; 1 {SHAPE}"
        )),
        "{w}"
    );
}

/// Flip-flop one-compartment oral subject (#2013, #2014). The data are noiseless from
/// CL = 1, V = 10, ka = 0.02 — absorption slower than elimination (k = 0.1) — and swapping
/// ka and k with V' = V·k/ka reproduces the curve exactly, so the individual objective has
/// two modes that differ only in the Ω penalty: the deeper one at η ≈ (0, 0, −3.90) and a
/// twin at η ≈ (0, +1.58, −2.34) (ka = 0.1, V = 50). BFGS from η = 0 lands in the twin. The
/// twin is well curved, so `weakly_identified_coords` does not flag it (#2013); `reset`
/// adds a reset after the data, which changes no prediction, so the subject takes the
/// scan-every-coordinate arm.
/// NONMEM 7.5.1 at the same estimates agrees on both modes (#2013's comparison).
fn flipflop_fixture(reset: bool) -> (CompiledModel, Subject) {
    use crate::types::{DoseEvent, Subject};
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(1.0,0.01,100)\n  theta TVV(10.0,0.1,1000)\n  theta TVKA(1.0,0.001,100)\n  omega ETA_CL ~ 0.04\n  omega ETA_V ~ 0.1\n  omega ETA_KA ~ 1.0\n  sigma PROP_ERR ~ 0.05 (sd)\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)\n[structural_model]\n  pk one_cpt_oral(cl=CL, v=V, ka=KA)\n[error_model]\n  DV ~ proportional(PROP_ERR)\n[fit_options]\n  method = focei\n",
    )
    .expect("parse the flip-flop model");
    let obs_times =
        vec![0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 36.0, 48.0, 72.0, 96.0];
    let (cl, v, ka) = (1.0_f64, 10.0_f64, 0.02_f64);
    let k = cl / v;
    let observations: Vec<f64> = obs_times
        .iter()
        .map(|&t| 100.0 * ka / (v * (ka - k)) * ((-k * t).exp() - (-ka * t).exp()))
        .collect();
    let n = obs_times.len();
    let subject = Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times,
        observations,
        obs_cmts: vec![1; n],
        // After the last observation: a reset on the first record is a no-op and takes no
        // reset arm (#2081), and one after the data changes no prediction.
        reset_times: if reset { vec![100.0] } else { Vec::new() },
        cens: vec![0; n],
        ..Default::default()
    };
    assert_eq!(subject.has_effective_resets(), reset, "test premise: reset arm");
    assert!(!subject.has_tv_covariates());
    (model, subject)
}

/// #2081: a reset on the subject's first record is a no-op, so the subject multi-starts as
/// one with no reset does, not on the scan-every-coordinate arm a reset after the data takes.
/// On the flip-flop fixture the two arms end in different modes (the scan finds the deeper
/// one, #2013), so agreeing with the no-reset solve is not both arms agreeing. A reset sends
/// the predictions down the event-driven walk, so the objectives agree to rounding, not bits.
#[test]
fn a_first_record_reset_multistarts_like_no_reset() {
    let (model, plain) = flipflop_fixture(false);
    let (_, after) = flipflop_fixture(true);
    let first = Subject { reset_times: vec![0.0], ..plain.clone() };
    assert!(first.has_resets() && !first.has_effective_resets());
    let solve = |s: &Subject| find_ebe(&model, s, &model.default_params, 200, 1e-8, None, None, 1);
    let (none, inert, scanned) = (solve(&plain), solve(&first), solve(&after));
    assert!(
        none.eta[2] > -3.0 && scanned.eta[2] < -3.5,
        "premise: the two arms end in different modes; η_KA {} and {}",
        none.eta[2],
        scanned.eta[2]
    );
    let gap = (inert.eta.clone() - none.eta.clone()).amax();
    assert!(gap < 1e-6, "the first-record reset took the scan arm: η gap {gap:e}");
    assert!((inert.nll - none.nll).abs() < 1e-8, "{} vs {}", inert.nll, none.nll);
}

/// #2014: every estimating fit hands the inner loop `Some(zeros)` on its first evaluation
/// (`new_nlopt_state`'s cache, the pre-flight solve), and the guarded multi-start tested
/// `eta_init.is_none()`, so it never ran before the final cold re-solve. An all-zero start
/// must multi-start exactly as `None` does, and a genuine warm start must not.
#[test]
fn an_all_zero_start_runs_the_guarded_multistart_like_none() {
    assert!(!is_warm_start(None, false));
    assert!(!is_warm_start(Some(&[0.0, 0.0, 0.0]), false));
    assert!(is_warm_start(Some(&[0.0, 0.5, 0.0]), false));
    // #2076: a certified mode is warm even when it is exactly zero, and `None` stays cold.
    assert!(is_warm_start(Some(&[0.0, 0.0, 0.0]), true));
    assert!(!is_warm_start(None, true));

    let (model, subject) = flipflop_fixture(true);
    let params = &model.default_params;
    let zeros = vec![0.0; model.n_eta];
    let trapped = find_ebe(&model, &subject, params, 200, 1e-8, None, None, 0);
    let from_none = find_ebe(&model, &subject, params, 200, 1e-8, None, None, 1);
    let from_zeros = find_ebe(&model, &subject, params, 200, 1e-8, Some(&zeros), None, 1);

    // The straddle: on this fixture the multi-start moves the mode, so the equality below
    // cannot hold merely because the multi-start is a no-op.
    assert!(
        trapped.eta[2] > -3.0 && from_none.eta[2] < -3.5,
        "premise: restarts=0 must sit in the twin and the cold multi-start in the deeper \
         mode; got η_KA {} and {}",
        trapped.eta[2],
        from_none.eta[2]
    );
    assert!(
        from_none.nll + 5.0 < trapped.nll,
        "premise: the deeper mode is lower ({} vs {})",
        from_none.nll,
        trapped.nll
    );

    assert_eq!(
        from_zeros.eta.as_slice(),
        from_none.eta.as_slice(),
        "an all-zero start skipped the guarded multi-start (#2014)"
    );
    assert_eq!(from_zeros.nll.to_bits(), from_none.nll.to_bits());

    // A genuine warm start at the twin is the previous evaluation's mode carried forward,
    // and is not re-scanned: the multi-start runs once per optimizer leg, not per evaluation.
    let warm = find_ebe(&model, &subject, params, 200, 1e-8, Some(trapped.eta.as_slice()), None, 1);
    assert!(
        warm.eta[2] > -3.0,
        "a genuine warm start re-ran the multi-start: η_KA {}",
        warm.eta[2]
    );
}

/// #2026: `ebe_h_matrices_at` rebuilds the `H` the inner loop reports from the EBEs alone,
/// bit for bit, on every route `H` takes — the closed-form and ODE analytic Jacobians, the
/// FD fallback, and the IOV solve's BSV block (analytic and FD) — and to one ULP the
/// Jacobian an `analytic_terminal_work` capture supplies instead. `run_covariance` hands it to the score cross-product for a
/// fit whose reported EBEs are not a cold solve, so any drift from the solve's own `H` is a
/// wrong `s` / `rsr` covariance. The init parameters put every fixture's EBEs off zero
/// (asserted), and a second call at moved EBEs must change `H`, so a rebuild that ignored
/// its `etas` (or `kappas`) could not pass. Each row also asserts the route it names:
/// mutation — drop `GradientMethod::forced_fd` from `analytic_inner_common_bail` → the
/// `warfarin fd` row dies on its premise instead of passing as a second analytic row.
#[test]
fn ebe_h_matrices_at_rebuilds_the_inner_loops_h() {
    let cases = [
        ("warfarin closed form", "examples/warfarin.ferx", "data/warfarin.csv", false, false),
        ("warfarin captured", "examples/warfarin.ferx", "data/warfarin.csv", false, true),
        ("warfarin fd", "examples/warfarin.ferx", "data/warfarin.csv", true, false),
        ("warfarin_ode", "examples/warfarin_ode.ferx", "data/warfarin.csv", false, false),
        ("warfarin_iov", "examples/warfarin_iov.ferx", "data/warfarin_iov.csv", false, false),
        ("warfarin_iov fd", "examples/warfarin_iov.ferx", "data/warfarin_iov.csv", true, false),
    ];
    for (what, model_path, data, fd, capture) in cases {
        let prep = crate::prepare_run(model_path, Some(data)).expect("prepare");
        let (mut model, population, params) =
            (prep.parsed.model, prep.population, prep.init_params);
        if fd {
            model.gradient_method = crate::types::GradientMethod::Fd;
        }
        let policy =
            InnerSolvePolicy { capture_terminal_hessian: capture, ..InnerSolvePolicy::default() };
        let (etas, hs, _, kappas, captured) = run_inner_loop_warm_map(
            &model,
            &population,
            &params,
            200,
            1e-8,
            None,
            None,
            0,
            0,
            policy,
            None,
            |_, r| r.terminal_hessian.is_some(),
        );
        assert!(
            etas.iter().any(|e| e.iter().any(|v| *v != 0.0)),
            "{what}: premise — the EBEs must be off zero"
        );
        assert_eq!(
            captured.iter().all(|c| *c),
            capture,
            "{what}: premise — the terminal capture (and its Jacobian) ran exactly when asked"
        );
        let is_iov = model.n_kappa > 0;
        assert_eq!(
            is_iov,
            kappas.iter().any(|k| !k.is_empty()),
            "{what}: premise — κ̂ present exactly on the IOV fixtures"
        );
        // The predicates `ebe_h_matrix` / `iov_ebe_h_matrix` branch on, so an `fd` row
        // that stopped reaching the FD Jacobian would fail here, not pass as a second
        // analytic row.
        for subject in &population.subjects {
            let analytic = if is_iov {
                analytic_iov_inner_supported(&model, subject, &params)
            } else {
                analytic_inner_grad_supported(&model, subject)
            };
            assert_eq!(
                analytic,
                !fd,
                "{what}: premise — subject {} takes the {} H route",
                subject.id,
                if fd { "FD" } else { "analytic" }
            );
        }
        let rebuilt = ebe_h_matrices_at(&model, &population, &params, &etas, &kappas);
        if capture {
            // The captured Jacobian comes out of the terminal `exact_eta_jacobian` recording,
            // the rebuild out of `exact_obs_grads`: the same `∂f/∂η`, not the
            // same rounding. Measured on macOS arm64: 4.8e-16 relative (5.3e-15 absolute),
            // one ULP; the bound leaves 20× headroom.
            let mut worst = 0.0f64;
            for (a, b) in rebuilt.iter().zip(&hs) {
                assert!(a.iter().chain(b.iter()).all(|v| v.is_finite()), "{what}: non-finite H");
                // An all-zero `b` makes the ratio `0/0`, which `f64::max` would drop.
                let rel = (a - b).abs().max() / b.abs().max();
                assert!(rel.is_finite(), "{what}: relative H error {rel}");
                worst = worst.max(rel);
            }
            assert!(worst <= 1e-14, "{what}: rebuilt H off by {worst:e} relative");
        } else {
            assert!(rebuilt == hs, "{what}: rebuilt H differs from the solve's");
        }

        let moved: Vec<DVector<f64>> = etas.iter().map(|e| e.add_scalar(0.1)).collect();
        assert!(
            ebe_h_matrices_at(&model, &population, &params, &moved, &kappas) != hs,
            "{what}: H must depend on the EBEs it is rebuilt at"
        );
        if is_iov {
            let moved_k: Vec<Vec<DVector<f64>>> =
                kappas.iter().map(|ks| ks.iter().map(|k| k.add_scalar(0.1)).collect()).collect();
            assert!(
                ebe_h_matrices_at(&model, &population, &params, &etas, &moved_k) != hs,
                "{what}: the IOV H must depend on the κ̂ it is rebuilt at"
            );
        }
    }
}

/// #2093 review (round 2): `gradient = fd` keeps the inner search and the `H` matrix off
/// the adjoint kernel. `find_ebe`'s non-analytic arm returned `exact_inner_gradient`
/// whenever it served the subject, and `ebe_h_matrix` fell through to the exact
/// η-Jacobian, so a forced-FD fit ran analytic derivatives under an FD label. The
/// mutation this catches is dropping `inner_analytic_opted_out` from either route: the
/// `fd` arm's exact count goes non-zero, or its `H` equals the exact Jacobian's bits.
#[test]
fn gradient_fd_keeps_the_inner_search_and_h_off_the_exact_routes() {
    use std::path::Path;
    let mut model =
        crate::parser::model_parser::parse_model_file(Path::new("examples/warfarin.ferx"))
            .expect("warfarin parses");
    let pop = crate::read_nonmem_csv(Path::new("data/warfarin.csv"), None, None)
        .expect("warfarin data loads");
    let subj = &pop.subjects[0];
    let params = model.default_params.clone();
    model.gradient_method = GradientMethod::Fd;
    INNER_AGRAD_ROUTE.with(|c| c.set((0, 0, 0)));
    let ebe = find_ebe(&model, subj, &params, 200, 1e-8, None, None, 0);
    let (analytic, exact, fd) = INNER_AGRAD_ROUTE.with(|c| c.get());
    assert!(ebe.nll.is_finite(), "{}", ebe.nll);
    assert!(
        analytic == 0 && exact == 0 && fd > 0,
        "gradient = fd: {analytic} analytic / {exact} exact / {fd} FD steps"
    );
    // H at the same EBE: the FD Jacobian, not the exact one bit for bit.
    let exact_j = crate::sens::ode_provider::adjoint::exact_eta_jacobian(
        &model,
        subj,
        &params.theta,
        &[],
        ebe.eta.as_slice(),
    )
    .expect("the adjoint serves warfarin");
    let h = &ebe.h_matrix;
    assert_eq!((h.nrows(), h.ncols()), (exact_j.nrows(), exact_j.ncols()));
    assert!(
        h.iter().zip(exact_j.iter()).any(|(a, b)| a.to_bits() != b.to_bits()),
        "gradient = fd must build H by finite differences"
    );
    let gap = h
        .iter()
        .zip(exact_j.iter())
        .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
        .fold(0.0, f64::max);
    assert!(gap < 1e-4, "the FD H must still be the same matrix: gap {gap:.2e}");
}

/// An SDE subject's inner search runs on the per-row assembler, which reads the EKF variance
/// rows off the subject's plan: every step on the analytic route, none on the kernel's
/// fallback or on finite differences, and no plan failure (`W_PLAN_FD_FALLBACK` counts none).
/// The seed's fused first gradient is that same gradient. Dies when `analytic_inner_grad_supported`
/// declines the model again (the steps move to the kernel route) or when the seed or the
/// assembler drops the variance rows (the seed's gradient parts from the assembler's).
#[test]
fn sde_inner_search_runs_on_the_per_row_assembler() {
    use std::path::Path;
    let model =
        crate::parser::model_parser::parse_model_file(Path::new("examples/warfarin_sde.ferx"))
            .expect("warfarin_sde parses");
    let pop = crate::read_nonmem_csv(Path::new("data/warfarin_sde.csv"), None, None)
        .expect("warfarin_sde data loads");
    let subj = &pop.subjects[0];
    let params = model.default_params.clone();
    assert!(model.is_sde());
    INNER_AGRAD_ROUTE.with(|c| c.set((0, 0, 0)));
    let ebe = find_ebe(&model, subj, &params, 200, 1e-8, None, None, 0);
    let (analytic, exact, fd) = INNER_AGRAD_ROUTE.with(|c| c.get());
    assert!(ebe.nll.is_finite() && ebe.converged, "{} {}", ebe.nll, ebe.converged);
    assert!(
        analytic > 0 && exact == 0 && fd == 0,
        "{analytic} analytic / {exact} exact / {fd} FD steps"
    );
    assert!(
        crate::parser::model_parser::rhs_regcode::kernel_jit::plan_failures(
            &model,
            std::slice::from_ref(subj)
        )
        .is_none(),
        "a plan failed"
    );
    let eta = [0.08, -0.06, 0.1];
    let keys = model.error_spec.obs_keys(subj);
    let (_, seed_g) = analytic_inner_seed_hessian(
        &model,
        subj,
        &params,
        &eta,
        None,
        None,
        keys.as_ref(),
        &mut Vec::new(),
        false,
        None,
    )
    .expect("the seed serves an SDE subject");
    let seed_g = seed_g.expect("the light seed fuses the first gradient");
    let g = analytic_eta_nll_gradient(
        &model,
        subj,
        &params.theta,
        &eta,
        &params.omega,
        &params.sigma.values,
    )
    .expect("served");
    for (a, b) in seed_g.iter().zip(&g) {
        assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "seed {a} vs assembler {b}");
    }
}

/// A cold start on a steep objective takes a bounded first step (`cap_curvature_free_step`).
///
/// `examples/warfarin_ode_lagtime.ferx`, subject 3: the 0.5 h observation coincides with the
/// lagged arrival at the default `TVLAG = 0.5`, so at η = 0 its prediction is 0, its
/// proportional variance sits on the floor, the objective is 1.2e12 and ‖g‖ is 9.5e12.
/// Unbounded, the Ω-preconditioned first step `−Ω·g` put η_LAG at −800; the exact gradient
/// then followed a genuine descent to `KA = e^42`, where every ODE solve is stiff, and the
/// runaway guard's Nelder–Mead found the mode at the end anyway (0.96 s for this subject).
/// Measured in ODE stepper attempts across the whole solve: 311 bounded, with no fallback;
/// 2,038,257 with the cap removed (run), through the Nelder–Mead fallback. The mode is the
/// same either way, so this pins the cost: the bound of 20,000 is ~64× over the fix and
/// ~100× under the mutant.
#[test]
fn a_cold_start_on_a_variance_floor_takes_a_bounded_first_step() {
    use std::path::Path;
    let parsed = crate::parse_full_model_file(Path::new("examples/warfarin_ode_lagtime.ferx"))
        .expect("warfarin_ode_lagtime parses");
    let mut model = parsed.model;
    model.sync_ode_solver_opts(&parsed.fit_options);
    let pop = crate::io::datareader::read_nonmem_csv(
        Path::new("data/warfarin_ode_lagtime.csv"),
        None,
        None,
    )
    .expect("warfarin_ode_lagtime data loads");
    let subject = pop.subjects.iter().find(|s| s.id == "3").expect("subject 3");
    let params = model.default_params.clone();

    // Precondition: at η = 0 the first observation is on the variance floor.
    let preds = crate::pk::compute_predictions_with_tv(&model, subject, &params.theta, &[0.0; 4]);
    assert_eq!(preds[0], 0.0, "the 0.5 h observation must sit at the lagged arrival");

    let scope = crate::ode::solver::SolverStatsScope::enter();
    let r = find_ebe(
        &model,
        subject,
        &params,
        parsed.fit_options.inner_maxiter,
        parsed.fit_options.inner_tol,
        None,
        None,
        0,
    );
    let attempts = scope.collected().attempted_steps;
    drop(scope);
    assert!((r.nll - (-16.751285)).abs() < 1e-5, "EBE objective {} is not the mode", r.nll);
    assert!(
        ebe_prior_maha(r.eta.as_slice(), &params.omega) < RUNAWAY_EBE_MAHA_PER_ETA * 4.0,
        "EBE {:?} is a runaway",
        r.eta.as_slice()
    );
    assert!(
        !r.used_fallback,
        "the bounded first step should reach the mode without the Nelder–Mead fallback"
    );
    assert!(
        attempts < 20_000,
        "{attempts} ODE step attempts: the first step left the plausible region and the \
         search marched into a stiff one"
    );
}

/// `cap_curvature_free_step` leaves a step inside the runaway radius bit-identical and
/// shortens one outside it to exactly that radius, along the same direction. Radius for
/// `n = 2`: `√(RUNAWAY_EBE_MAHA_PER_ETA·2)` in the `diag(p)` metric.
#[test]
fn the_curvature_free_step_cap_keeps_shape_and_bounds_length() {
    let p = [0.09, 1e-4];
    let r2 = RUNAWAY_EBE_MAHA_PER_ETA * 2.0;
    let metric = |d: &[f64]| d.iter().zip(&p).map(|(di, pi)| di * di / pi).sum::<f64>();

    let inside = vec![0.5, 0.01];
    assert!(metric(&inside) < r2);
    let mut d = inside.clone();
    cap_curvature_free_step(&mut d, Some(&p));
    assert_eq!(d, inside, "a step inside the radius is untouched");

    let outside = vec![-0.09 * 9.5e12, 1e-4 * 2.7];
    let mut d = outside.clone();
    cap_curvature_free_step(&mut d, Some(&p));
    assert!((metric(&d) - r2).abs() < 1e-9 * r2, "capped to the radius: {}", metric(&d));
    assert!(
        ((d[0] / d[1]) - (outside[0] / outside[1])).abs() < 1e-9 * (outside[0] / outside[1]).abs(),
        "the direction is kept"
    );

    let mut d = outside.clone();
    cap_curvature_free_step(&mut d, None);
    assert_eq!(d, outside, "the identity path is bounded by `h0_step_scale`, not here");
}

/// Both drivers' first trial point from a steep, Ω-preconditioned start lies within the
/// runaway radius (#2080, #2099). Fixture: `f = ½·1e12·(x₀ − 1)² + ½x₁²` from 0, so
/// ‖g‖ ≈ 1e12 and the unbounded first step `−diag(p)·g` is ~3e12 prior SDs long.
/// Mutation: removing the cap from `dense_bfgs_core`'s first iterate reddens the dense half;
/// removing it from `lbfgs_core`'s empty-history direction reddens the L-BFGS half.
#[test]
fn a_steep_preconditioned_start_takes_a_bounded_first_trial() {
    use std::cell::RefCell;
    let p = [0.09, 0.04];
    let r2 = RUNAWAY_EBE_MAHA_PER_ETA * 2.0;
    let never = |_: &[f64]| false;
    for dense in [true, false] {
        let first: RefCell<Option<Vec<f64>>> = RefCell::new(None);
        let calls = RefCell::new(0usize);
        let obj = |x: &[f64]| {
            let mut c = calls.borrow_mut();
            *c += 1;
            if *c == 2 {
                *first.borrow_mut() = Some(x.to_vec());
            }
            0.5e12 * (x[0] - 1.0).powi(2) + 0.5 * x[1] * x[1]
        };
        let grad = |x: &[f64]| vec![1e12 * (x[0] - 1.0), x[1]];
        let mut x = vec![0.0, 0.0];
        if dense {
            dense_bfgs_core(&obj, &grad, &mut x, 2, 3, 1e-8, Some(&p), None, None, &never, false);
        } else {
            lbfgs_core(&obj, &grad, &mut x, 2, 3, 1e-8, Some(&p), None, &never, false);
        }
        let t = first.borrow().clone().expect("a first trial was evaluated");
        let m: f64 = t.iter().zip(&p).map(|(ti, pi)| ti * ti / pi).sum();
        assert!(
            m <= r2 * (1.0 + 1e-9),
            "{}: first trial {t:?} is {m:.3e} in the prior metric, radius² {r2}",
            if dense { "dense BFGS" } else { "L-BFGS" }
        );
    }
}

// ---- #2080 / #2091 outcome fixtures, ported from @carldelfin's #2091 ---------------------
//
// #2091 fixes the far-seed case with a rescaled retry on a failed first line search; #2093
// bounds every curvature-free first step instead (`cap_curvature_free_step`). These are
// #2091's outcome assertions — the deeper mode is reached from the seed, by BFGS, and the
// cold multi-start keeps it — without its retry counter, which pins #2091's mechanism.

fn flip_flop_oral_fixture(v: f64, omega: [f64; 3]) -> (CompiledModel, Subject) {
    use crate::types::{DoseEvent, Subject};
    let times = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 36.0, 48.0, 72.0, 96.0];
    let (cl, ka) = (1.0f64, 0.02f64);
    let k = cl / v;
    let observations: Vec<f64> = times
        .iter()
        .map(|&t| {
            let c = 100.0 * ka / (v * (ka - k)) * ((-k * t).exp() - (-ka * t).exp());
            format!("{c:.10e}").parse().unwrap()
        })
        .collect();
    let model = crate::parser::model_parser::parse_model_string(&format!(
        "[parameters]\n  theta TVCL(1.0, 0.01, 100)\n  theta TVV(10.0, 0.1, 1000)\n  theta TVKA(1.0, 0.001, 100)\n  omega ETA_CL ~ {}\n  omega ETA_V ~ {}\n  omega ETA_KA ~ {}\n  sigma PROP_ERR ~ 0.05 (sd)\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)\n[structural_model]\n  pk one_cpt_oral(cl=CL, v=V, ka=KA)\n[error_model]\n  DV ~ proportional(PROP_ERR)\n[fit_options]\n  method = focei\n",
        omega[0], omega[1], omega[2]
    ))
    .expect("parse the flip-flop model");
    let n = times.len();
    let subject = Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: times.to_vec(),
        observations,
        obs_cmts: vec![1; n],
        cens: vec![0; n],
        ..Default::default()
    };
    (model, subject)
}

/// Solve from η = 0, then again from that η̂ with η_V moved to −2 sd (the seed
/// `inner_restarts = 1` tries). Returns `(from η = 0, from the seed)`.
fn flip_flop_eta_v_minus_2sd(v: f64, omega: [f64; 3]) -> (EbeResult, EbeResult) {
    let (model, subject) = flip_flop_oral_fixture(v, omega);
    let params = &model.default_params;
    let trapped = find_ebe(&model, &subject, params, 200, 1e-5, Some(&[0.0; 3]), None, 0);
    let mut seed = trapped.eta.as_slice().to_vec();
    seed[1] = -2.0 * omega[1].sqrt();
    let from_seed = find_ebe(&model, &subject, params, 200, 1e-5, Some(&seed), None, 0);
    (trapped, from_seed)
}

/// #2080. On config 2 (V = 5, Ω = diag(0.04, 0.04, 2.0)) the η_V −2 sd seed starts at an
/// objective of ~1.3e10 with ‖g‖ ~ 3.8e11. The Ω-preconditioned path skips the first-step
/// scaling, so the first step is ~1.6e11 long and 30 halvings never bring a trial back
/// below the start: BFGS failed, the fallback restarted from η = 0, and the solve returned
/// the trapped mode. With the first step bounded, BFGS reaches the deeper mode from the seed.
#[test]
fn far_seed_reaches_the_deeper_mode_from_a_bounded_first_step() {
    let (trapped, r) = flip_flop_eta_v_minus_2sd(5.0, [0.04, 0.04, 2.0]);
    eprintln!(
        "config 2: trapped {:.6}, from seed {:.6}, fallback {}",
        trapped.nll, r.nll, r.used_fallback
    );
    assert!(trapped.nll.is_finite() && r.nll.is_finite());
    assert!(
        !r.used_fallback,
        "BFGS must converge from the seed itself, not through the Nelder–Mead fallback"
    );
    assert!(
        r.nll < trapped.nll - 1.0,
        "the seed must reach the deeper mode: {} vs trapped {}",
        r.nll,
        trapped.nll
    );
}

/// The symptom #2080 was filed for: the cold multi-start drops that seed. The multi-start has
/// no Nelder–Mead fallback of its own, so on `main` config 2 at `inner_restarts = 1` kept the
/// twin at −21.073865. A per-row covariate the model never reads puts the subject on the
/// scan-all arm (`has_tv_covariates`), which tries the η_V −2 sd seed; the predictions do
/// not depend on it.
#[test]
fn cold_multi_start_keeps_the_far_seed() {
    let (model, mut subject) = flip_flop_oral_fixture(5.0, [0.04, 0.04, 2.0]);
    subject.obs_covariates = (0..subject.obs_times.len())
        .map(|i| HashMap::from([("WT".to_string(), 70.0 + i as f64)]))
        .collect();
    assert!(
        subject.has_tv_covariates() && !subject.has_resets(),
        "test premise: the subject is on the scan-all arm through its covariates"
    );
    let params = &model.default_params;
    let single = find_ebe(&model, &subject, params, 200, 1e-5, None, None, 0);
    let multi = find_ebe(&model, &subject, params, 200, 1e-5, None, None, 1);
    eprintln!("config 2 multi-start: r=0 {:.6}, r=1 {:.6}", single.nll, multi.nll);
    assert!(single.nll.is_finite() && multi.nll.is_finite());
    assert!(
        multi.nll < single.nll - 1.0,
        "inner_restarts = 1 must keep the deeper mode: {} vs r = 0 {}",
        multi.nll,
        single.nll
    );
}

/// The control: on config 1 (V = 10, Ω = diag(0.04, 0.1, 1.0)) the same seed's first line
/// search already succeeded before #2080, and the solve still reaches the deeper mode.
#[test]
fn far_seed_on_config_1_still_reaches_the_deeper_mode() {
    let (trapped, r) = flip_flop_eta_v_minus_2sd(10.0, [0.04, 0.1, 1.0]);
    eprintln!(
        "config 1: trapped {:.6}, from seed {:.6}, fallback {}",
        trapped.nll, r.nll, r.used_fallback
    );
    assert!(trapped.nll.is_finite() && r.nll.is_finite());
    assert!(!r.used_fallback);
    assert!(r.nll < trapped.nll - 1.0, "{} vs trapped {}", r.nll, trapped.nll);
}

/// The identity path's first-step scaling is decided once, at the first iterate (#2093).
/// Fixture: `f = −eˣ` from `x₀ = −0.2`, so ‖g₀‖ = 0.82 (below 1: no scaling) and after the
/// unit first step ‖g₁‖ = 1.86. The function is concave, so `sᵀy < 0` and BFGS skips its
/// update: `h_inv` is still the identity at iteration 2 and its first trial is `x₁ + 1.86`.
/// Before, the flag cleared only when the scaling fired, so iteration 2 rescaled by 1/‖g₁‖
/// and tried `x₁ + 1` (mutation, run: restoring `first_step = false` inside the `if`).
#[test]
fn the_identity_first_step_scaling_is_decided_once() {
    use std::cell::RefCell;
    let trials = RefCell::new(Vec::new());
    let obj = |x: &[f64]| {
        trials.borrow_mut().push(x[0]);
        -x[0].exp()
    };
    let grad = |x: &[f64]| vec![-x[0].exp()];
    let never = |_: &[f64]| false;
    let mut x = vec![-0.2];
    dense_bfgs_core(&obj, &grad, &mut x, 1, 2, 1e-12, None, None, None, &never, false);
    let t = trials.borrow();
    // trials[0] is the start's own objective; [1] the first iteration's α = 1 trial.
    let x0 = -0.2f64;
    // ‖g₀‖ < 1, so the identity step is −g₀ = +e^{x₀}, accepted at α = 1 (f is decreasing).
    let x1 = x0 + x0.exp();
    assert!((t[1] - x1).abs() < 1e-12, "first trial {} vs {x1}", t[1]);
    let g1 = x1.exp();
    assert!(g1 > 1.0, "fixture premise: ‖g₁‖ = {g1} must exceed 1");
    let second = t[2];
    assert!(
        (second - (x1 + g1)).abs() < 1e-12,
        "iteration 2's first trial is {second}: expected the unscaled x₁ + ‖g₁‖ = {}, not \
         the rescaled x₁ + 1 = {}",
        x1 + g1,
        x1 + 1.0
    );
}

/// A BFGS started next to the mode of an ill-conditioned objective learns its curvature (#2270).
/// Fixture: `f = ½(1e6·x₀² + x₁²)` from the steepest-descent worst case, `g ∝ (1, 1)` with
/// ‖g‖ = 25·`tol`. Every accepted step is short there, so `sᵀy = sᵀHs` is ~1e-13: under the
/// absolute `sᵀy > 1e-12` gate alone no pair updated the identity metric, and the search
/// zigzagged (each step shrinking ‖g‖ by about `1 − 2/κ`) to `max_iter` — in both drivers.
#[test]
fn bfgs_started_next_to_the_mode_learns_its_curvature() {
    let lambda = [1e6, 1.0];
    let tol = 1e-5;
    let obj = |x: &[f64]| 0.5 * x.iter().zip(&lambda).map(|(v, l)| l * v * v).sum::<f64>();
    let grad = |x: &[f64]| x.iter().zip(&lambda).map(|(v, l)| l * v).collect::<Vec<_>>();
    let never = |_: &[f64]| false;
    let start: Vec<f64> = lambda.iter().map(|l| 25.0 * tol / 2f64.sqrt() / l).collect();
    let gn = |x: &[f64]| grad(x).iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!((gn(&start) / tol - 25.0).abs() < 1e-9, "fixture premise");
    for (label, lbfgs) in [("dense", false), ("lbfgs", true)] {
        let calls = std::cell::Cell::new(0usize);
        let counted = |x: &[f64]| {
            calls.set(calls.get() + 1);
            obj(x)
        };
        let mut x = start.clone();
        let ok = if lbfgs {
            lbfgs_core(&counted, &grad, &mut x, 2, 200, tol, None, None, &never, false)
        } else {
            dense_bfgs_core(&counted, &grad, &mut x, 2, 200, tol, None, None, None, &never, false)
        };
        assert!(
            ok && gn(&x) < tol,
            "{label}: not converged from 25·tol (‖g‖ = {:.3e} after {} objective calls)",
            gn(&x),
            calls.get()
        );
    }
}

/// On an exact objective, a step whose gain is below what the objective resolves is taken on
/// the gradient's word (#2270). Fixture: `f = 10 + ½(1e5·x₀² + 1e3·x₁²) + e(x)`, where `e` is a
/// deterministic ±5e-11 evaluation error (a hash of `x`'s bits) and the gradient is exact, as
/// the analytic inner gradient is. From eight starts at ‖g‖ = 25·`tol` the seeded Newton step
/// gains ~1.6e-11, under the error, so the Armijo test reads noise. Without the gradient
/// verification the line search collapsed and the solve ran to `max_iter` from some of them.
#[test]
fn a_step_below_the_objective_resolution_is_verified_by_the_gradient() {
    let lambda = [1e5, 1e3];
    let tol = 1e-5;
    let error = |x: &[f64]| {
        let mut h = x[0].to_bits() ^ x[1].to_bits().rotate_left(32);
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        1e-10 * ((h >> 11) as f64 / (1u64 << 53) as f64 - 0.5)
    };
    let obj = |x: &[f64]| {
        10.0 + 0.5 * x.iter().zip(&lambda).map(|(v, l)| l * v * v).sum::<f64>() + error(x)
    };
    let grad = |x: &[f64]| x.iter().zip(&lambda).map(|(v, l)| l * v).collect::<Vec<_>>();
    let gn = |x: &[f64]| grad(x).iter().map(|v| v * v).sum::<f64>().sqrt();
    let never = |_: &[f64]| false;
    let seed = DMatrix::from_diagonal(&DVector::from_column_slice(&lambda));
    let mut stuck = Vec::new();
    for k in 0..8 {
        let angle = std::f64::consts::PI * (k as f64 + 0.5) / 8.0;
        let g0 = [angle.cos(), angle.sin()].map(|c| 25.0 * tol * c);
        let start: Vec<f64> = g0.iter().zip(&lambda).map(|(g, l)| g / l).collect();
        // The premise: the Newton step's gain is below the evaluation error's spread.
        let gain = 0.5 * g0.iter().zip(&lambda).map(|(g, l)| g * g / l).sum::<f64>();
        assert!(gain < 1e-10 && gain > 0.0, "fixture premise: gain {gain:.3e}");
        for driver in ["dense", "lbfgs"] {
            let mut x = start.clone();
            let points = std::cell::RefCell::new(Vec::new());
            let logged = |x: &[f64]| {
                points.borrow_mut().push([x[0].to_bits(), x[1].to_bits()]);
                grad(x)
            };
            let ok = if driver == "dense" {
                dense_bfgs_core(
                    &obj,
                    &logged,
                    &mut x,
                    2,
                    200,
                    tol,
                    None,
                    Some(&seed),
                    None,
                    &never,
                    false,
                )
            } else {
                lbfgs_core(&obj, &logged, &mut x, 2, 200, tol, None, None, &never, false)
            };
            // Convergence is asserted for the seeded dense driver, whose first step is Newton's.
            // Unseeded L-BFGS starts from the identity metric, whose first steps gain less than
            // this fixture's (deliberately large) evaluation error, and from start 2 it stops
            // unverified at ‖g‖ = 2.3e-4 (measured): a property of the fixture's noise, not of
            // the rule. It is here for the reuse below.
            if driver == "dense" && !(ok && gn(&x) < tol) {
                stuck.push((k, gn(&x)));
            }
            // A gradient the driver already took at a point is reused there, whether a verified
            // step took it or a rejected verification did and the line search then accepted the
            // full step: no point has its gradient evaluated twice. Before the rejected case was
            // reused, L-BFGS evaluated 6 gradients at 5 points from start 0, 9 at 7 from start 1.
            let mut seen = points.borrow().clone();
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(
                seen.len(),
                points.borrow().len(),
                "{driver}, start {k}: a gradient was evaluated twice at one point"
            );
        }
    }
    assert!(stuck.is_empty(), "dense: starts that did not converge (index, final ‖g‖): {stuck:?}");
}

/// A step that lands on an ODE objective (`stall_at` turns true there, a transit/IG subject
/// crossing onto its ODE twin) has its curvature pair judged as an ODE pair: the latch is updated
/// at the accepted point before the pair test (#2280 review, finding 6). Fixture: the
/// `bfgs_started_next_to_the_mode_learns_its_curvature` quadratic, where every pair's `sᵀy` is
/// ~1e-13, so the relative arm alone decides whether it updates the metric. Run A is an ODE
/// objective everywhere; run B everywhere but the start point. From the first accepted point on
/// both are ODE objectives, so their pairs and paths must agree bit for bit. With the latch read
/// only before each step, B's first pair was judged exact, taken by the relative arm, and B's
/// path left A's.
#[test]
fn a_step_onto_an_ode_objective_has_its_pair_judged_as_ode() {
    let lambda = [1e6, 1.0];
    let tol = 1e-5;
    let obj = |x: &[f64]| 0.5 * x.iter().zip(&lambda).map(|(v, l)| l * v * v).sum::<f64>();
    let grad = |x: &[f64]| x.iter().zip(&lambda).map(|(v, l)| l * v).collect::<Vec<_>>();
    let start: Vec<f64> = lambda.iter().map(|l| 25.0 * tol / 2f64.sqrt() / l).collect();
    let start_bits: Vec<u64> = start.iter().map(|v| v.to_bits()).collect();
    for (label, lbfgs) in [("dense", false), ("lbfgs", true)] {
        let run = |stall: &dyn Fn(&[f64]) -> bool| {
            let trials = std::cell::RefCell::new(Vec::new());
            let logged = |x: &[f64]| {
                trials.borrow_mut().push(x.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                obj(x)
            };
            let mut x = start.clone();
            if lbfgs {
                lbfgs_core(&logged, &grad, &mut x, 2, 4, tol, None, None, stall, false);
            } else {
                dense_bfgs_core(&logged, &grad, &mut x, 2, 4, tol, None, None, None, stall, false);
            }
            trials.into_inner()
        };
        let a = run(&|_| true);
        let b = run(&|x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>() != start_bits);
        assert!(a.len() > 3, "{label}: fixture premise, the search takes several steps");
        assert_eq!(
            a, b,
            "{label}: the pair of a step onto an ODE objective was judged as an exact one"
        );
    }
}

/// Every arm of [`choose_step`], the one step rule of both BFGS drivers and the dense
/// driver's steepest-descent reset (#2280 review), on one 1-D fixture:
/// `f = 10 + ½·256·x² + e(x)` from `x₀ = 2⁻²³`, where `e` adds 5e-11 (inside the resolution
/// `1e-11·(1 + |f|)`) at the end point of the step under test. The full Newton step `d = −x₀`
/// lands on `0`, where ∇ = 0; the short step `d = −x₀/4` lands on `¾x₀`, where ∇ falls by a
/// quarter only.
///
/// | objective | gradient at the end point | arm |
/// |---|---|---|
/// | exact | 0 | gradient-verified step, its gradient reused |
/// | ODE at its noise floor (not improving) | 0 | noise-floor verified step, its gradient reused |
/// | ODE, gradient still improving | 0 | ordinary line search, shorter step, nothing reused |
/// | ODE at its noise floor | ¾ of the start's | converged at the floor |
/// | ODE, exact gradient, still improving | 0 | gradient-verified step, its gradient reused |
/// | ODE, exact gradient, at its noise floor | ¾ of the start's | converged at the floor, one gradient |
/// | ODE, exact gradient here, FD at the end point | 0 | ordinary line search, shorter step |
/// | exact, ascent direction | — | failed |
///
/// The exact-gradient ODE rows are #3282's: without them the improving row's shorter step is
/// the one the warm re-solve took, and the floor row asks the gradient twice at one point.
#[test]
fn choose_step_takes_each_arm() {
    let lambda = 256.0;
    let x0 = 2f64.powi(-23);
    let g0 = [lambda * x0];
    let f0 = 10.0 + 0.5 * lambda * x0 * x0;
    let grads = std::cell::Cell::new(0usize);
    let grad = |x: &[f64]| {
        grads.set(grads.get() + 1);
        vec![lambda * x[0]]
    };
    let run_with =
        |end: f64, d: f64, stall: bool, exact_grad: &dyn Fn() -> bool, improving: bool| {
            let obj = move |x: &[f64]| {
                10.0 + 0.5 * lambda * x[0] * x[0] + if x[0] == end { 5e-11 } else { 0.0 }
            };
            let mut buf = [0.0];
            grads.set(0);
            choose_step(
                &obj,
                None,
                &grad,
                &[x0],
                &[d],
                &g0,
                f0,
                None,
                stall,
                exact_grad,
                improving,
                &mut buf,
                false,
            )
        };
    let run = |end: f64, d: f64, stall: bool, improving: bool| {
        run_with(end, d, stall, &|| false, improving)
    };
    let newton = -x0;
    match run(0.0, newton, false, false) {
        StepChoice::Step { alpha, g_new, .. } => {
            assert_eq!(alpha, 1.0, "exact: the verified full step");
            assert_eq!(g_new, Some(vec![0.0]), "exact: the end point's gradient is handed back");
        }
        _ => panic!("exact: the verified step must be taken"),
    }
    match run(0.0, newton, true, false) {
        StepChoice::Step { alpha, g_new, .. } => {
            assert_eq!(alpha, 1.0, "ODE floor: the verified full step");
            assert_eq!(
                g_new,
                Some(vec![0.0]),
                "ODE floor: the end point's gradient is handed back"
            );
        }
        _ => panic!("ODE floor: the verified step must be taken"),
    }
    match run(0.0, newton, true, true) {
        StepChoice::Step { alpha, g_new, .. } => {
            assert!(alpha > 0.0 && alpha < 1.0, "ODE, improving: a shorter step, α = {alpha}");
            assert_eq!(g_new, None, "ODE, improving: no gradient to reuse");
        }
        _ => panic!("ODE, improving: the line search must take a step"),
    }
    let short = -0.25 * x0;
    assert!(
        matches!(run(0.75 * x0, short, true, false), StepChoice::ConvergedAtFloor),
        "ODE floor, ∇ not halved: converged at the floor"
    );
    assert_eq!(grads.get(), 1, "ODE floor: the full step's gradient, once");
    match run_with(0.0, newton, true, &|| true, true) {
        StepChoice::Step { alpha, g_new, .. } => {
            assert_eq!(alpha, 1.0, "ODE, exact gradient, improving: the verified full step");
            assert_eq!(
                g_new,
                Some(vec![0.0]),
                "ODE, exact gradient, improving: the end point's gradient is handed back"
            );
        }
        _ => panic!("ODE, exact gradient, improving: the verified step must be taken"),
    }
    assert!(
        matches!(run_with(0.75 * x0, short, true, &|| true, false), StepChoice::ConvergedAtFloor),
        "ODE floor, exact gradient, ∇ not halved: converged at the floor"
    );
    assert_eq!(grads.get(), 1, "ODE floor, exact gradient: the full step's gradient, once");
    // Provenance (#3282 review): exact at the start, finite differences at the end point (the
    // first gradient this call takes). Not a verification: the line search's shorter step.
    match run_with(0.0, newton, true, &|| grads.get() == 0, true) {
        StepChoice::Step { alpha, .. } => {
            assert!(alpha < 1.0, "ODE, FD at the end point: not verified, α = {alpha}");
        }
        _ => panic!("ODE, FD at the end point: the line search must take a step"),
    }
    assert!(
        matches!(run(0.0, x0, false, false), StepChoice::Failed),
        "an ascent direction: failed"
    );
}

/// A sub-resolution step the objective cannot verify is taken only when the gradient norm at
/// least **halves** there (#2270, PR #2280 review). The same geometry as
/// `only_an_exact_objective_takes_the_gradient_verified_step` with the seed's curvature four times
/// too high (1024 = 32², so it inverts exactly): the full step lands on `x₀·3/4`, where `f` is
/// higher by ~4.9e-11 (inside the resolution) and the gradient is ¾ of the start's, lower but not
/// halved. The verification must refuse it, and the line search, which rejects the rise, takes a
/// shorter step instead. With the halving test weakened to "any decrease", the step was taken.
#[test]
fn a_verified_step_must_halve_the_gradient() {
    let lambda = 256.0;
    let x0 = 2f64.powi(-23);
    let cand = 0.75 * x0;
    let obj =
        |x: &[f64]| 10.0 + 0.5 * lambda * x[0] * x[0] + if x[0] == cand { 5e-11 } else { 0.0 };
    let grad = |x: &[f64]| vec![lambda * x[0]];
    let seed = DMatrix::from_element(1, 1, 4.0 * lambda);
    // The premise: the step's gain is below the resolution, its end point lies within the
    // resolution above the start, and the gradient there falls by a quarter, not a half.
    let f0 = obj(&[x0]);
    let resolution = INNER_FTOL_REL * (1.0 + f0.abs());
    assert!(obj(&[cand]) > f0 && obj(&[cand]) <= f0 + resolution, "fixture premise: f");
    assert_eq!(grad(&[cand])[0] / grad(&[x0])[0], 0.75, "fixture premise: ‖∇‖");
    let mut x = vec![x0];
    dense_bfgs_core(&obj, &grad, &mut x, 1, 1, 1e-14, None, Some(&seed), None, &|_| false, false);
    assert!(
        x[0] != cand && x[0] > cand && x[0] < x0,
        "a step that lowers ‖∇‖ by a quarter must go to the line search, which shortens it: \
         x = {:e}, the unverified end point {cand:e}",
        x[0]
    );
}

/// The gradient-verified step of #2270 is for exact objectives only; an ODE objective
/// (`enable_stall`) keeps its line search and its own noise-floor exit. A differential pair
/// across the gate: `f = 10 + ½·256·x² + e(x)` with `e(0) = 5e-11` and `e = 0` elsewhere,
/// started at `x₀ = 2⁻²³`, Newton-seeded (256 = 16², so the seed inverts exactly) so the full
/// step lands exactly on `0`. There `f` is
/// higher by ~4.8e-11, inside the resolution `1e-11·(1 + |f|)`, while the gradient is 0. One
/// iteration: the exact objective takes the step (x = 0), the line search rejects it and takes a
/// shorter one (x ≠ 0).
#[test]
fn only_an_exact_objective_takes_the_gradient_verified_step() {
    let lambda = 256.0;
    let obj = |x: &[f64]| 10.0 + 0.5 * lambda * x[0] * x[0] + if x[0] == 0.0 { 5e-11 } else { 0.0 };
    let grad = |x: &[f64]| vec![lambda * x[0]];
    let seed = DMatrix::from_element(1, 1, lambda);
    let x0 = 2f64.powi(-23);
    let run = |stall: &dyn Fn(&[f64]) -> bool| {
        let mut x = vec![x0];
        dense_bfgs_core(&obj, &grad, &mut x, 1, 1, 1e-14, None, Some(&seed), None, stall, false);
        x[0]
    };
    let exact = run(&|_| false);
    let ode = run(&|_| true);
    assert_eq!(exact, 0.0, "the exact objective must take the gradient-verified step");
    assert!(
        ode != 0.0 && ode.abs() < x0,
        "the ODE objective must leave the step to its line search, which shortens it: x = {ode:e}"
    );
}

/// L-BFGS's empty-history direction on the identity path takes the same 1/‖g‖ first-step
/// scaling dense BFGS always had (#2099): from a steep start the first trial point is one unit
/// along `−g/‖g‖`.
#[test]
fn lbfgs_scales_its_identity_first_step_like_dense_bfgs() {
    use std::cell::RefCell;
    let trials = RefCell::new(Vec::new());
    let obj = |x: &[f64]| {
        trials.borrow_mut().push(x.to_vec());
        0.5e6 * (x[0] - 1.0).powi(2) + 0.5e6 * (x[1] + 2.0).powi(2)
    };
    let grad = |x: &[f64]| vec![1e6 * (x[0] - 1.0), 1e6 * (x[1] + 2.0)];
    let never = |_: &[f64]| false;
    let mut x = vec![0.0, 0.0];
    lbfgs_core(&obj, &grad, &mut x, 2, 1, 1e-8, None, None, &never, false);
    let t = &trials.borrow()[1];
    let step = (t[0].powi(2) + t[1].powi(2)).sqrt();
    assert!((step - 1.0).abs() < 1e-12, "first trial {t:?} is {step} from the start, not 1");
    let g0 = [-1e6f64, 2e6];
    let gn = (g0[0] * g0[0] + g0[1] * g0[1]).sqrt();
    assert!((t[0] + g0[0] / gn).abs() < 1e-12 && (t[1] + g0[1] / gn).abs() < 1e-12);
}

/// The two #2080 outcome fixtures above, under `inner_optimizer = lbfgs` (#2099). Three
/// random effects take dense BFGS under `auto`, so those tests never reach `lbfgs_core`;
/// on the #2091 branch, before L-BFGS's empty-history direction was bounded, this seed
/// went through the Nelder–Mead fallback and the multi-start kept the twin at −21.073865.
/// Mutation: deleting the `s_hist.is_empty()` bound in `lbfgs_core` reddens both.
fn armed_lbfgs() -> InnerSettingsGuard {
    arm_inner_settings(InnerSettings { mode: crate::types::InnerOptimizer::Lbfgs, warm: false })
}

#[test]
fn lbfgs_far_seed_reaches_the_deeper_mode_from_a_bounded_first_step() {
    let _lbfgs = armed_lbfgs();
    let (trapped, r) = flip_flop_eta_v_minus_2sd(5.0, [0.04, 0.04, 2.0]);
    eprintln!(
        "config 2, lbfgs: trapped {:.6}, from seed {:.6}, fallback {}",
        trapped.nll, r.nll, r.used_fallback
    );
    assert!(trapped.nll.is_finite() && r.nll.is_finite());
    assert!(
        !r.used_fallback,
        "L-BFGS must converge from the seed itself, not through the Nelder–Mead fallback"
    );
    assert!(
        r.nll < trapped.nll - 1.0,
        "the seed must reach the deeper mode: {} vs trapped {}",
        r.nll,
        trapped.nll
    );
}

#[test]
fn lbfgs_cold_multi_start_keeps_the_far_seed() {
    let _lbfgs = armed_lbfgs();
    let (model, mut subject) = flip_flop_oral_fixture(5.0, [0.04, 0.04, 2.0]);
    subject.obs_covariates = (0..subject.obs_times.len())
        .map(|i| HashMap::from([("WT".to_string(), 70.0 + i as f64)]))
        .collect();
    assert!(
        subject.has_tv_covariates() && !subject.has_resets(),
        "test premise: the subject is on the scan-all arm through its covariates"
    );
    let params = &model.default_params;
    let single = find_ebe(&model, &subject, params, 200, 1e-5, None, None, 0);
    let multi = find_ebe(&model, &subject, params, 200, 1e-5, None, None, 1);
    eprintln!("config 2 multi-start, lbfgs: r=0 {:.6}, r=1 {:.6}", single.nll, multi.nll);
    assert!(single.nll.is_finite() && multi.nll.is_finite());
    assert!(
        multi.nll < single.nll - 1.0,
        "inner_restarts = 1 must keep the deeper mode: {} vs r = 0 {}",
        multi.nll,
        single.nll
    );
}

/// Dense BFGS's steepest-descent reset is bounded like its first step (#2099). The reset
/// needs `dᵀg ≥ 0` from a BFGS-updated `h_inv`, which in exact arithmetic is PD and never
/// produces one; this fixture gets it from rounding. A fake gradient returns
/// `g₀ = (2⁻⁵, 2⁻⁵)` at the start and `g₁ ≈ (2.1e7, −4.8e7)` everywhere else, so the
/// accepted unit first step `s = −diag(p)·g₀` and `y = g₁ − g₀` are nearly orthogonal
/// (`sᵀy ≈ 5.7e-3` against `‖s‖‖y‖ ≈ 2e5`) and `g₁` lies almost along `y`, where the true
/// quadratic form `g₁ᵀH₁g₁` is tiny; the computed one comes out negative. Found by a
/// float-for-float search of the update; the premise is asserted below rather than assumed.
/// The reset direction `−diag(p)·g₁` is ~2e8 prior SDs long, so its first trial must sit on
/// the runaway radius, and so must the step after it: the reset arm skips the BFGS update,
/// so the third iteration's direction comes from the same unshaped metric. Mutations:
/// deleting the reset's `cap_curvature_free_step` call reddens the first bound; dropping
/// `h_unshaped` (capping only the first iterate) reddens the second. (L-BFGS's non-descent fallback is bounded the same way; the same
/// search over its two-loop recursion found no such fixture.)
#[test]
fn dense_bfgs_steepest_descent_reset_takes_a_bounded_first_trial() {
    use std::cell::RefCell;
    let p = [0.09, 0.04];
    let g0 = [0.03125, 0.03125];
    let g1 = [21474834.48, -48318382.064375];
    let r2 = RUNAWAY_EBE_MAHA_PER_ETA * 2.0;
    let never = |_: &[f64]| false;
    let trials: RefCell<Vec<Vec<f64>>> = RefCell::new(Vec::new());
    // Steep enough that the first step and the reset step both pass Armijo, so the solve
    // reaches a third iteration from the still-unshaped reset metric.
    let obj = |x: &[f64]| {
        trials.borrow_mut().push(x.to_vec());
        -1e9 * (x[0] * x[0] + x[1] * x[1]).sqrt()
    };
    let grad = |x: &[f64]| {
        if x == [0.0, 0.0] {
            g0.to_vec()
        } else {
            g1.to_vec()
        }
    };
    let mut x = vec![0.0, 0.0];
    dense_bfgs_core(&obj, &grad, &mut x, 2, 3, 1e-8, Some(&p), None, None, &never, false);
    let t = trials.borrow();
    // trials[0] is the start; [1] the first iteration's accepted unit step.
    let x1 = [-p[0] * g0[0], -p[1] * g0[1]];
    assert_eq!(t[1], x1, "fixture premise: the first step is −diag(p)·g₀ at α = 1");
    // Premise: the BFGS direction at x₁ is not a descent direction, so the solve resets.
    // The same update `dense_bfgs_core` applies, in the same operation order.
    let s = DVector::from_column_slice(&x1);
    let y = DVector::from_column_slice(&[g1[0] - g0[0], g1[1] - g0[1]]);
    let rho = 1.0 / s.dot(&y);
    let eye = DMatrix::<f64>::identity(2, 2);
    let h0 = DMatrix::from_diagonal(&DVector::from_column_slice(&p));
    let h1 = (&eye - rho * &s * y.transpose()) * &h0 * (&eye - rho * &y * s.transpose())
        + rho * &s * s.transpose();
    let g1v = DVector::from_column_slice(&g1);
    let d_bfgs = -(&h1 * &g1v);
    assert!(
        d_bfgs.dot(&g1v) >= 0.0,
        "fixture premise: the BFGS direction must be non-descent, dᵀg = {}",
        d_bfgs.dot(&g1v)
    );
    let reset = &t[2];
    let step = [reset[0] - x1[0], reset[1] - x1[1]];
    let m: f64 = step.iter().zip(&p).map(|(si, pi)| si * si / pi).sum();
    assert!(
        m.is_finite() && m <= r2 * (1.0 + 1e-9),
        "the reset's first trial {reset:?} is {m:.3e} from x₁ in the prior metric, radius² {r2}"
    );
    // The direction is still steepest descent in the preconditioned metric.
    let sd = [-p[0] * g1[0], -p[1] * g1[1]];
    assert!(
        (step[0] / step[1] - sd[0] / sd[1]).abs() < 1e-9 * (sd[0] / sd[1]).abs(),
        "the reset step {step:?} must keep −diag(p)·g₁'s direction {sd:?}"
    );
    // The reset step is accepted with no BFGS update (the reset arm skips it), so the third
    // iteration's `−h_inv·g₁` is the same curvature-free direction and must be bounded too.
    assert!(t.len() >= 4, "fixture premise: the reset step is accepted and a third iteration runs");
    let next = [t[3][0] - t[2][0], t[3][1] - t[2][1]];
    let m: f64 = next.iter().zip(&p).map(|(si, pi)| si * si / pi).sum();
    assert!(
        m.is_finite() && m <= r2 * (1.0 + 1e-9),
        "the step after the reset, {next:?}, is {m:.3e} in the prior metric, radius² {r2}"
    );
}

/// The identity-metric twin of the test above: the IOV inner solve passes `precond = None`,
/// where `cap_curvature_free_step` is a no-op and the reset must take `h0_step_scale`
/// instead (#2099 review). Fixture, from the same float-for-float search with `H₀ = I`:
/// `g₀ = (−2⁻¹⁰, 2⁻¹⁰)` (‖g₀‖ < 1, so the first step is the unscaled `−g₀`) and
/// `g₁ = (2²³, 2²³)` everywhere else, for which the computed `H₁·g₁` gives `dᵀg = 0`. The
/// reset's first trial must then be exactly one unit along `−g₁/‖g₁‖`, not the
/// 1.2e7-long `−g₁`, and so must the next iteration's, which steps from the same reset
/// metric. Mutations: dropping the reset's scaling reddens the first; scaling only the
/// reset's direction, not `h_inv` (#2099 review 2), reddens the second.
#[test]
fn dense_bfgs_identity_steepest_descent_reset_takes_a_scaled_first_trial() {
    use std::cell::RefCell;
    let g0 = [-0.0009765625, 0.0009765625];
    let g1 = [8388608.0, 8388608.0];
    let never = |_: &[f64]| false;
    let trials: RefCell<Vec<Vec<f64>>> = RefCell::new(Vec::new());
    // Steep enough that the first step and the reset step both pass Armijo, so the solve
    // reaches a third iteration from the still-unshaped reset metric.
    let obj = |x: &[f64]| {
        trials.borrow_mut().push(x.to_vec());
        -1e9 * (x[0] * x[0] + x[1] * x[1]).sqrt()
    };
    let grad = |x: &[f64]| {
        if x == [0.0, 0.0] {
            g0.to_vec()
        } else {
            g1.to_vec()
        }
    };
    let mut x = vec![0.0, 0.0];
    dense_bfgs_core(&obj, &grad, &mut x, 2, 3, 1e-8, None, None, None, &never, false);
    let t = trials.borrow();
    let x1 = [-g0[0], -g0[1]];
    assert_eq!(t[1], x1, "fixture premise: the first step is −g₀ at α = 1");
    // Premise: the BFGS direction at x₁ is not a descent direction, so the solve resets.
    let s = DVector::from_column_slice(&x1);
    let y = DVector::from_column_slice(&[g1[0] - g0[0], g1[1] - g0[1]]);
    let rho = 1.0 / s.dot(&y);
    let eye = DMatrix::<f64>::identity(2, 2);
    let h1 = (&eye - rho * &s * y.transpose()) * &eye * (&eye - rho * &y * s.transpose())
        + rho * &s * s.transpose();
    let g1v = DVector::from_column_slice(&g1);
    let d_bfgs = -(&h1 * &g1v);
    assert!(
        d_bfgs.dot(&g1v) >= 0.0,
        "fixture premise: the BFGS direction must be non-descent, dᵀg = {}",
        d_bfgs.dot(&g1v)
    );
    let gn = (g1[0] * g1[0] + g1[1] * g1[1]).sqrt();
    let want = [x1[0] - g1[0] / gn, x1[1] - g1[1] / gn];
    let reset = &t[2];
    assert!(
        (reset[0] - want[0]).abs() < 1e-12 && (reset[1] - want[1]).abs() < 1e-12,
        "the reset's first trial {reset:?} must be x₁ − g₁/‖g₁‖ = {want:?}"
    );
    // The reset step is accepted with no BFGS update, so the third iteration steps from the
    // same reset metric: the scaling must live in `h_inv`, not only in the reset's direction.
    assert!(t.len() >= 4, "fixture premise: the reset step is accepted and a third iteration runs");
    let x2 = &t[2];
    let want = [x2[0] - g1[0] / gn, x2[1] - g1[1] / gn];
    assert!(
        (t[3][0] - want[0]).abs() < 1e-12 && (t[3][1] - want[1]).abs() < 1e-12,
        "the trial after the reset {:?} must be x₂ − g₁/‖g₁‖ = {want:?}",
        t[3]
    );
}

/// #2209: a residual magnitude (`weight =`, or a θ in the magnitude) combined with a dense
/// `R` (`correlation`, `block_sigma`) is served exactly by the dense-`R` inner kernel,
/// which has threaded the per-observation multiplier since #627. The model-level label,
/// the banner and the route all read one predicate, so they must agree on it.
mod weighted_dense_residual_inner {
    use super::*;
    use crate::build_info::{gradient_method_inner, GradientMethodKind, BUILD_INFO};
    use crate::types::{DoseEvent, Population, Subject};

    const BASE: &str = "[parameters]\n  theta TVCL(1.0, 0.01, 10.0) FIX\n  theta TVV(10.0, 0.1, 100.0) FIX\n  theta RHO(0.5, -0.4, 0.95) FIX\n  theta TH_M(1.7, 0.1, 10.0) FIX\n  omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.04\n  sigma PROP_ERR ~ 0.2 (sd)\n  sigma ADD_ERR ~ 0.5 (sd)\n[covariates]\n  W continuous\n  ARM continuous\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V  = TVV * exp(ETA_V)\n[structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ combined(PROP_ERR, ADD_ERR)\n[fit_options]\n  method = focei\n";

    /// `(cell, error-model lines, gradient = fd)`. The first three are the weighted dense
    /// cells #2209 is about; then the two single-feature controls; then the forced-FD twin.
    const CELLS: &[(&str, &str, bool)] = &[
        (
            "weight x correlation",
            "  DV ~ combined(PROP_ERR, ADD_ERR) weight = W\n  correlation ar1(RHO) by ARM\n",
            false,
        ),
        ("weight x block_sigma", "  DV ~ combined(PROP_ERR, ADD_ERR) weight = W\n", false),
        (
            "theta-magnitude x correlation",
            "  DV ~ combined(PROP_ERR * TH_M, ADD_ERR)\n  correlation ar1(RHO) by ARM\n",
            false,
        ),
        (
            "correlation alone",
            "  DV ~ combined(PROP_ERR, ADD_ERR)\n  correlation ar1(RHO) by ARM\n",
            false,
        ),
        ("weight alone", "  DV ~ combined(PROP_ERR, ADD_ERR) weight = W\n", false),
        (
            "weight x correlation, gradient = fd",
            "  DV ~ combined(PROP_ERR, ADD_ERR) weight = W\n  correlation ar1(RHO) by ARM\n",
            true,
        ),
    ];

    fn model_for(cell: &str, error: &str, fd: bool) -> CompiledModel {
        let mut src = BASE.replace("  DV ~ combined(PROP_ERR, ADD_ERR)\n", error);
        if cell.contains("block_sigma") {
            src = src.replace(
                "  sigma PROP_ERR ~ 0.2 (sd)\n  sigma ADD_ERR ~ 0.5 (sd)\n",
                "  block_sigma (PROP_ERR, ADD_ERR) = [0.04, 0.05, 0.25] FIX\n",
            );
        }
        let mut model = crate::parser::model_parser::parse_model_string(&src)
            .unwrap_or_else(|e| panic!("{cell}: parse: {e}"));
        if fd {
            // What `fit()` sets from `gradient = fd` before the inner loop runs.
            model.gradient_method = GradientMethod::Fd;
        }
        model
    }

    /// One-cpt IV, doses at 0 and 12 (residual drug present at the second), two
    /// interleaved arms, and a per-row weight that is live in the objective.
    fn subject_for(model: &CompiledModel) -> Subject {
        let times = [0.5, 2.0, 6.0, 12.5, 14.0, 18.0, 24.0];
        let arms = [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0];
        let ws = [1.0, 2.0, 3.0, 4.0, 5.0, 2.5, 1.5];
        let n = times.len();
        let mut s = Subject {
            id: "1".into(),
            doses: vec![
                DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
                DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0),
            ],
            obs_times: times.to_vec(),
            observations: vec![0.0; n],
            obs_cmts: vec![1; n],
            obs_covariates: arms
                .iter()
                .zip(ws)
                .map(|(a, w)| HashMap::from([("ARM".to_string(), *a), ("W".to_string(), w)]))
                .collect(),
            cens: vec![0; n],
            ..Default::default()
        };
        s.obs_rgroup = crate::stats::residual_error::residual_groups(model, &s);
        let theta = &model.default_params.theta;
        let preds = crate::pk::compute_predictions_with_tv(model, &s, theta, &[0.1, -0.05]);
        s.observations = preds
            .iter()
            .enumerate()
            .map(|(i, v)| v * 1.15 + if i % 2 == 0 { 0.3 } else { -0.3 })
            .collect();
        s
    }

    /// T1: label, banner and route per cell, in one test so a gate stuck on either
    /// value fails. Kills: re-adding the magnitude × dense clause to
    /// `analytic_inner_common_bail` (label FD, `exact > 0`); `inner_reports_analytic_model`
    /// forced `true` (the `gradient = fd` cell); dropping the analytic-arm increment
    /// (`analytic == 0`).
    #[test]
    fn weighted_dense_residual_reports_and_runs_the_analytic_inner_gradient() {
        for &(cell, error, fd) in CELLS {
            let model = model_for(cell, error, fd);
            let s = subject_for(&model);
            if cell.contains("weight") || cell.contains("magnitude") {
                assert!(model.has_custom_ruv_magnitude(), "{cell}: magnitude live");
            }
            if cell.contains("correlation") || cell.contains("block_sigma") {
                assert!(model.residual_is_dense(), "{cell}: dense R");
            }
            let label = gradient_method_inner(&BUILD_INFO, &model);
            let pop = Population {
                subjects: vec![s.clone()],
                covariate_names: Vec::new(),
                dv_column: "DV".to_string(),
                input_columns: vec![],
                exclusions: None,
                warnings: Vec::new(),
            };
            let requested = if fd { GradientMethod::Fd } else { GradientMethod::Auto };
            let banner = gradient_route_summary(&model, &pop, requested);
            INNER_AGRAD_ROUTE.with(|c| c.set((0, 0, 0)));
            let ebe = find_ebe_for_stage(
                &model,
                &s,
                &model.default_params,
                200,
                1e-8,
                None,
                None,
                0,
                &crate::types::FitOptions::default(),
            );
            let (analytic, exact, fdn) = INNER_AGRAD_ROUTE.with(|c| c.get());
            assert!(ebe.nll.is_finite(), "{cell}: nll {}", ebe.nll);
            if fd {
                assert_eq!(label, GradientMethodKind::FiniteDifferences, "{cell}");
                assert!(banner.starts_with("FD  [requested: FD]"), "{cell}: {banner}");
                assert!(
                    analytic == 0 && exact == 0 && fdn > 0,
                    "{cell}: {analytic} analytic / {exact} exact / {fdn} FD steps"
                );
            } else {
                assert_eq!(label, GradientMethodKind::Analytic, "{cell}");
                assert!(banner.starts_with("analytic  [requested: auto]"), "{cell}: {banner}");
                assert!(
                    analytic > 0 && exact == 0 && fdn == 0,
                    "{cell}: {analytic} analytic / {exact} exact / {fdn} FD steps"
                );
            }
        }
    }

    /// T2: the dense-`R` inner kernel against central FD of `individual_nll` at a
    /// nonzero η, on the three weighted dense cells. Kills: building the kernel's `R`
    /// without the magnitude multiplier (`mult → None`).
    #[test]
    fn weighted_dense_residual_inner_gradient_matches_fd() {
        let eta = [0.17, -0.11];
        let mut worst = 0.0_f64;
        for &(cell, error, fd) in &CELLS[..3] {
            assert!(!fd);
            let model = model_for(cell, error, false);
            let s = subject_for(&model);
            let p = &model.default_params;
            let g =
                analytic_eta_nll_gradient(&model, &s, &p.theta, &eta, &p.omega, &p.sigma.values)
                    .unwrap_or_else(|| panic!("{cell}: the dense kernel serves the subject"));
            let nll = |e: &[f64]| {
                crate::stats::likelihood::individual_nll(
                    &model,
                    &s,
                    &p.theta,
                    e,
                    &p.omega,
                    &p.sigma.values,
                )
            };
            for k in 0..eta.len() {
                let h = 1e-5;
                let (mut a, mut b) = (eta.to_vec(), eta.to_vec());
                a[k] += h;
                b[k] -= h;
                let want = (nll(&a) - nll(&b)) / (2.0 * h);
                // Finite first: `f64::max` would discard a NaN and keep the rows that worked.
                assert!(g[k].is_finite() && want.is_finite(), "{cell}[{k}]");
                let rel = (g[k] - want).abs() / (1.0 + want.abs());
                eprintln!("{cell}[{k}]: kernel {} FD {want} rel {rel:.3e}", g[k]);
                worst = worst.max(rel);
            }
        }
        // Measured worst 6.1e-10 (θ-magnitude × correlation, macOS arm64); 1e-7 is
        // ~160× headroom. With `mult` dropped from the kernel's `R` it fails.
        eprintln!("worst relative gap {worst:.3e}");
        assert!(worst < 1e-7, "worst relative gap {worst:.3e}");
    }

    /// T3 (#2220): T2 under non-interaction FOCE. With `frozen = Some(f(η = 0))` the
    /// dense kernel takes its frozen branch (#1722) — `R⁰` built once at the population
    /// predictions, `∂R/∂η = 0` — and is checked against central FD of the frozen
    /// objective (`individual_nll_into_prepared_with_schedule_frozen`, which applies the
    /// same `mult`) at a nonzero η, on the three weighted dense cells. A straddle per
    /// cell asserts the frozen gradient is not the conditional one, so the FD half
    /// cannot pass on a kernel that ignores `frozen`. Kills: dropping `mult` from the
    /// frozen-branch `R⁰` build only — the conditional branch, and so T2, stays green.
    #[test]
    fn weighted_dense_residual_frozen_inner_gradient_matches_fd() {
        use crate::stats::likelihood::{
            individual_nll_into_prepared_with_schedule_frozen, population_variance_preds,
        };
        let eta = [0.17, -0.11];
        let (mut worst, mut min_sep) = (0.0_f64, f64::INFINITY);
        for &(cell, error, fd) in &CELLS[..3] {
            assert!(!fd);
            let model = model_for(cell, error, false);
            let s = subject_for(&model);
            let p = &model.default_params;
            let mult = model.ruv_obs_mult(&s, &p.theta);
            assert!(mult.is_some(), "{cell}: magnitude multiplier live");
            let keys = model.error_spec.obs_keys(&s);
            let f0 = population_variance_preds(&model, &s, &p.theta, model.n_eta)
                .unwrap_or_else(|| panic!("{cell}: combined error has an f-dependent R"));
            let grad = |frozen: Option<&[f64]>| {
                analytic_eta_nll_gradient_with_schedule(
                    &model,
                    &s,
                    &p.theta,
                    &eta,
                    &p.omega,
                    &p.sigma.values,
                    model.residual_cov_at(p),
                    None,
                    mult.as_deref(),
                    keys.as_ref(),
                    &mut Vec::new(),
                    &mut DVector::zeros(model.n_eta),
                    &mut DVector::zeros(model.n_eta),
                    frozen,
                )
                .unwrap_or_else(|| panic!("{cell}: the dense kernel serves the subject"))
            };
            let nll = |e: &[f64]| {
                individual_nll_into_prepared_with_schedule_frozen(
                    &model,
                    &s,
                    &p.theta,
                    e,
                    &p.omega,
                    &p.sigma.values,
                    model.residual_cov_at(p),
                    &mut pk::EventPkParams::default(),
                    None,
                    keys.as_ref(),
                    mult.as_deref(),
                    &mut Vec::new(),
                    &mut DVector::zeros(e.len()),
                    &mut DVector::zeros(e.len()),
                    Some(&f0),
                )
            };
            let (g, gc) = (grad(Some(&f0)), grad(None));
            for k in 0..eta.len() {
                let h = 1e-5;
                let (mut a, mut b) = (eta.to_vec(), eta.to_vec());
                a[k] += h;
                b[k] -= h;
                let want = (nll(&a) - nll(&b)) / (2.0 * h);
                // Finite first: `f64::max` would discard a NaN and keep the rows that worked.
                assert!(g[k].is_finite() && gc[k].is_finite() && want.is_finite(), "{cell}[{k}]");
                let rel = (g[k] - want).abs() / (1.0 + want.abs());
                eprintln!(
                    "{cell}[{k}]: frozen {} conditional {} FD {want} rel {rel:.3e}",
                    g[k], gc[k]
                );
                worst = worst.max(rel);
            }
            let sep = g.iter().zip(&gc).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            assert!(sep > 1e-2, "{cell}: frozen vs conditional gradient {sep:e}");
            min_sep = min_sep.min(sep);
        }
        // Measured worst 8.6e-10 (weight × block_sigma, macOS arm64); 1e-7 is ~115×
        // headroom. With `mult` dropped from the frozen `R⁰` only, the worst gap is 1.2.
        // Smallest frozen/conditional separation measured 2.7, so the 1e-2 straddle
        // bound above sits ~270× below it.
        eprintln!("worst relative gap {worst:.3e}, smallest frozen/conditional gap {min_sep:.3e}");
        assert!(worst < 1e-7, "worst relative gap {worst:.3e}");
    }
}

/// `[binary_model]` on the analytic inner route (#2024 phase 1): the logit data term's
/// exact η-gradient `(p − y)·∂lp/∂η`, its routing, and its fold into the full inner gradient.
#[cfg(feature = "survival")]
mod binary_inner {
    use crate::types::{CompiledModel, EventType, ObsRecord, Population, Subject};
    #[allow(unused_imports)]
    use ferx_model::internal::*;

    /// Endpoint-only mixed-effects logistic with **two** live η: an intercept on the log-odds
    /// scale (`ETA_I`) and one inside a log-normal slope on `TIME` (`ETA_S`), so `∂lp/∂η_S`
    /// differs per record and the per-record model-time scoping is on the path. `X` is a
    /// baseline covariate (the predictor takes no time-varying one). An endpoint-only model
    /// takes no `[individual_parameters]`; the joint fixture below covers that route.
    const ENDPOINT_ONLY: &str = r"
[parameters]
  theta TH0(-0.3, -10.0, 10.0)
  theta THX(0.6, -10.0, 10.0)
  theta THT(0.4, -10.0, 10.0)
  omega ETA_I ~ 0.3
  omega ETA_S ~ 0.2

[binary_model]
  cmt   = 3
  logit = TH0 + THX * X + THT * exp(ETA_S) * TIME + ETA_I
";

    fn parse(src: &str) -> CompiledModel {
        crate::parser::model_parser::parse_model_string(src).expect("parse")
    }

    fn binary_records() -> Vec<ObsRecord> {
        [(0.5, 0), (1.0, 1), (2.0, 1), (3.0, 0), (4.5, 1)]
            .iter()
            .map(|&(time, state)| ObsRecord::DiscreteState { time, raw_time: time, state, cmt: 3 })
            .collect()
    }

    fn subject() -> Subject {
        Subject {
            id: "1".into(),
            obs_records: binary_records(),
            covariates: [("X".to_string(), 1.3)].into_iter().collect(),
            ..Default::default()
        }
    }

    fn inner_grad(model: &CompiledModel, subject: &Subject, eta: &[f64]) -> Option<Vec<f64>> {
        let params = &model.default_params;
        let err_keys = model.error_spec.obs_keys(subject);
        super::super::analytic_eta_nll_gradient_with_schedule(
            model,
            subject,
            &params.theta,
            eta,
            &params.omega,
            &params.sigma.values,
            model.residual_cov_at(params),
            None,
            None,
            err_keys.as_ref(),
            &mut Vec::new(),
            &mut nalgebra::DVector::zeros(model.n_eta),
            &mut nalgebra::DVector::zeros(model.n_eta),
            None,
        )
    }

    /// Central FD of `individual_nll` — the exact objective the EBE search minimizes —
    /// asserted coordinate by coordinate against the analytic inner gradient. The worst
    /// realised gap is printed so the bound below stays measured.
    fn assert_inner_grad_matches_fd(model: &CompiledModel, subject: &Subject, eta: &[f64]) {
        let params = &model.default_params;
        let g = inner_grad(model, subject, eta).expect("subject is in analytic scope");
        let nll = |e: &[f64]| {
            crate::stats::likelihood::individual_nll(
                model,
                subject,
                &params.theta,
                e,
                &params.omega,
                &params.sigma.values,
            )
        };
        let h = 1e-6;
        let mut worst = 0.0_f64;
        for k in 0..eta.len() {
            let mut ep = eta.to_vec();
            let mut em = eta.to_vec();
            ep[k] += h;
            em[k] -= h;
            let fd = (nll(&ep) - nll(&em)) / (2.0 * h);
            assert!(g[k].is_finite() && fd.is_finite(), "η[{k}]: {} vs {fd}", g[k]);
            let gap = (g[k] - fd).abs();
            worst = worst.max(gap);
            // FD truncation + cancellation at h = 1e-6 on an O(1) objective is ~1e-9;
            // measured worst 5.1e-9 (joint fixture), so 1e-6 is ~200× headroom.
            assert!(gap < 1e-6, "η = {eta:?}, axis {k}: analytic {}, FD {fd}", g[k]);
        }
        eprintln!("binary inner grad worst |analytic − FD| at η = {eta:?}: {worst:.3e}");
    }

    /// The endpoint kernel alone: value equals `discrete_subject_nll` (same sum, other
    /// evaluator) and the η-gradient matches a central FD of it, on both η.
    #[test]
    fn discrete_subject_eta_grad_matches_fd() {
        let model = parse(ENDPOINT_ONLY);
        let s = subject();
        let theta = &model.default_params.theta;
        for eta in [[0.0, 0.0], [-0.4, 0.35], [0.7, -0.5]] {
            let (v, g) = crate::categorical::discrete_subject_eta_grad(&model, &s, theta, &eta)
                .expect("binary endpoint has a dual program");
            let want = crate::categorical::discrete_subject_nll(&model, &s, theta, &eta);
            assert!((v - want).abs() <= 1e-12 * want.abs().max(1.0), "{v} vs {want}");
            let h = 1e-6;
            for k in 0..2 {
                let mut ep = eta;
                let mut em = eta;
                ep[k] += h;
                em[k] -= h;
                let fd = (crate::categorical::discrete_subject_nll(&model, &s, theta, &ep)
                    - crate::categorical::discrete_subject_nll(&model, &s, theta, &em))
                    / (2.0 * h);
                assert!(fd.abs() > 1e-3, "η[{k}] must be live on the term: FD {fd}");
                assert!(
                    (g[k] - fd).abs() < 1e-7,
                    "η = {eta:?}, axis {k}: analytic {}, FD {fd}",
                    g[k]
                );
            }
        }
    }

    /// An overflowed predictor scores the flat `1e20` repellent, which has no derivative:
    /// the kernel must decline (→ FD for that point) rather than return the score of an
    /// infinite `lp`. The finite twin at the same η is served, so the decline is the
    /// predictor's doing.
    #[test]
    fn an_overflowed_predictor_declines_instead_of_scoring() {
        let model = parse(ENDPOINT_ONLY);
        let s = subject();
        let mut theta = model.default_params.theta.clone();
        assert!(crate::categorical::discrete_subject_eta_grad(&model, &s, &theta, &[0.0, 0.0])
            .is_some());
        theta[2] = 1e308; // THT · TIME overflows to +∞
        assert!(
            crate::categorical::discrete_subject_nll(&model, &s, &theta, &[0.0, 0.0]) >= 1e20,
            "fixture precondition: the value path repels"
        );
        assert!(crate::categorical::discrete_subject_eta_grad(&model, &s, &theta, &[0.0, 0.0])
            .is_none());
    }

    /// The route must actually change: before #2024 every subject with a binary record
    /// declined the analytic inner gradient, on both the model-level report and the
    /// per-subject gate.
    #[test]
    fn endpoint_only_binary_takes_the_analytic_inner_route() {
        let model = parse(ENDPOINT_ONLY);
        assert!(super::super::analytic_inner_grad_supported_model(&model));
        assert!(super::super::analytic_inner_grad_supported(&model, &subject()));
        assert_eq!(
            super::super::resolve_gradient_method(&model, &subject()),
            super::super::InnerGradientMethod::Analytic
        );
    }

    #[test]
    fn endpoint_only_inner_gradient_matches_fd_of_individual_nll() {
        let model = parse(ENDPOINT_ONLY);
        let s = subject();
        for eta in [[0.0, 0.0], [-0.4, 0.35], [0.7, -0.5]] {
            assert_inner_grad_matches_fd(&model, &s, &eta);
        }
    }

    /// Joint PK + binary: the same η (`ETA_CL`) is live on the Gaussian concentration rows
    /// *and* on the log-odds (through `CL`), and a second η sits only on the binary term.
    /// The full inner gradient — prior + Gaussian + binary — must match FD of the joint
    /// objective, which is what fails if the binary block is dropped or double-counted.
    #[test]
    fn joint_pk_binary_inner_gradient_matches_fd_of_individual_nll() {
        let src = "[parameters]\n  theta TVCL(1.0, 0.01, 100.0)\n  theta TVV(10.0, 0.1, 500.0)\n  \
            theta TH0(-0.4, -10.0, 10.0)\n  theta THC(0.8, -10.0, 10.0)\n  \
            omega ETA_CL ~ 0.09\n  omega ETA_B ~ 0.25\n  sigma PROP ~ 0.1 (sd)\n\
            [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V  = TVV\n\
            [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[binary_model]\n  cmt   = 3\n  \
            logit = TH0 + THC * log(CL) + ETA_B\n[error_model]\n  DV ~ proportional(PROP)\n";
        let model = parse(src);
        let pop = joint_population(&model);
        let s = &pop.subjects[0];
        assert!(!s.obs_times.is_empty() && !s.obs_records.is_empty());
        assert!(super::super::analytic_inner_grad_supported(&model, s));
        for eta in [[0.0, 0.0], [0.25, -0.3], [-0.3, 0.6]] {
            assert_inner_grad_matches_fd(&model, s, &eta);
        }
    }

    fn joint_population(model: &CompiledModel) -> Population {
        let dir = tempfile::tempdir().expect("tempdir");
        let csv = dir.path().join("joint.csv");
        let mut body = String::from("ID,TIME,DV,EVID,AMT,CMT,MDV\n");
        body.push_str("1,0,.,1,100,1,1\n");
        for (t, y) in [(1.0, 1), (2.0, 0), (4.0, 1), (8.0, 0)] {
            let conc = 10.0 * (-0.1_f64 * t).exp() * 1.05;
            body.push_str(&format!("1,{t},{conc},0,.,1,0\n"));
            body.push_str(&format!("1,{t},{y},0,.,3,0\n"));
        }
        std::fs::write(&csv, body).expect("write csv");
        crate::api::read_population_for(model, &None, csv.to_str().unwrap(), None, None, None, &[])
            .expect("routed read")
            .0
    }

    /// A model carrying both a `[binary_model]` and an `[event_model]`, as parsed: both terms
    /// served (the analytic hazard compiles to a dual-evaluable program).
    fn binary_plus_tte_parsed() -> CompiledModel {
        parse(
            "[parameters]\n  theta TH0(-0.3, -10.0, 10.0)\n  theta TVLAMBDA(0.05, 0.001, 10.0)\n  \
             omega ETA_I ~ 0.3\n[binary_model]\n  cmt   = 3\n  logit = TH0 + ETA_I\n\
             [event_model]\n  cmt    = 4\n  family = exponential\n  \
             scale  = TVLAMBDA * exp(ETA_I)\n",
        )
    }

    /// [`binary_plus_tte_parsed`] with the hazard's program dropped: the TTE term has no
    /// exact η-channel — the shape of an ODE-accumulated hazard or a hand-built
    /// `param_fn` — while the binary term is still served.
    fn binary_plus_tte() -> CompiledModel {
        crate::survival::strip_hazard_programs(binary_plus_tte_parsed())
    }

    /// A joint PK-TTE model (drug-driven, ODE-accumulated hazard) takes the analytic inner
    /// route: the Gaussian rows by the recorder, the hazard by the dual walk's curves; the
    /// whole gradient matches the difference quotient of the individual NLL.
    #[test]
    fn a_joint_pk_tte_subject_takes_the_analytic_route() {
        let root = env!("CARGO_MANIFEST_DIR");
        let mut prep = crate::api::prepare_run(
            &format!("{root}/examples/pktte_joint.ferx"),
            Some(&format!("{root}/data/pktte_joint.csv")),
        )
        .unwrap();
        // Tight solver tolerances, so the difference quotient resolves the gradient to the
        // helper's 1e-7: at the defaults the quotient's own solver noise (tol/h) is ~1e-6.
        let ode = prep.parsed.model.ode_spec.as_mut().expect("an ODE model");
        ode.solver_opts.reltol = 1e-12;
        ode.solver_opts.abstol = 1e-14;
        let model = &prep.parsed.model;
        assert!(super::super::analytic_inner_grad_supported_model(model));
        let mut checked = 0;
        for s in prep.population.subjects.iter().take(4) {
            if s.obs_records.is_empty() || s.obs_times.is_empty() {
                continue;
            }
            assert!(super::super::analytic_inner_grad_supported(model, s));
            for eta in [[0.0], [0.2]] {
                assert_inner_grad_matches_fd(model, s, &eta);
            }
            checked += 1;
        }
        assert!(checked > 0);
    }

    /// A model without random effects has nothing to solve: the inner solve returns the
    /// empty mode and the objective there without running a gradient (the seed, BFGS and the
    /// `H` passes each used to, per subject per evaluation, on an empty η). The value is the
    /// individual NLL itself, bit for bit, so fits are unchanged.
    #[test]
    fn a_model_without_random_effects_skips_the_inner_search() {
        let root = env!("CARGO_MANIFEST_DIR");
        let prep = crate::api::prepare_run(
            &format!("{root}/examples/binary_logistic.ferx"),
            Some(&format!("{root}/data/binary_logistic.csv")),
        )
        .unwrap();
        let model = &prep.parsed.model;
        assert_eq!(model.n_eta, 0);
        let p = &model.default_params;
        for s in prep.population.subjects.iter().take(5) {
            super::super::INNER_AGRAD_ROUTE.with(|c| c.set((0, 0, 0)));
            let r = super::super::find_ebe(model, s, p, 200, 1e-8, None, None, 0);
            assert_eq!(super::super::INNER_AGRAD_ROUTE.with(|c| c.get()), (0, 0, 0));
            assert!(r.eta.is_empty() && r.converged && !r.used_fallback);
            assert_eq!(r.h_matrix.shape(), (s.obs_times.len(), 0));
            let want = crate::stats::likelihood::individual_nll(
                model,
                s,
                &p.theta,
                &[],
                &p.omega,
                &p.sigma.values,
            );
            assert_eq!(r.nll.to_bits(), want.to_bits(), "{} vs {want}", r.nll);
        }
    }

    /// An endpoint-only subject is not seeded with the Gauss–Newton metric (it has no Gaussian
    /// rows to build one from, and the full pass cost more than it saved), while Laplace's
    /// exact seed — the anchor it reuses — still serves it.
    #[test]
    fn an_endpoint_only_subject_takes_no_gauss_newton_seed() {
        let model = parse(ENDPOINT_ONLY);
        let s = subject();
        assert!(s.obs_times.is_empty() && !s.obs_records.is_empty());
        let seed = |exact: bool| {
            super::super::analytic_inner_seed_hessian(
                &model,
                &s,
                &model.default_params,
                &[0.1, -0.2],
                None,
                None,
                &[],
                &mut Vec::new(),
                exact,
                None,
            )
        };
        assert!(seed(false).is_none());
        assert!(seed(true).is_some());
    }

    /// The pktte_joint example at its FOCEI estimates (ω has shrunk to 0.005, so every η̂
    /// is small and the start sits close to the mode): the regime where #2482's review A/B
    /// saw 467 of 617 outer evaluations send a subject to Nelder–Mead.
    fn pktte_joint_at_its_estimates() -> crate::api::PreparedRun {
        let root = env!("CARGO_MANIFEST_DIR");
        let mut prep = crate::api::prepare_run(
            &format!("{root}/examples/pktte_joint.ferx"),
            Some(&format!("{root}/data/pktte_joint.csv")),
        )
        .unwrap();
        let m = &mut prep.parsed.model;
        m.default_params.theta = vec![1.153790, 10.83457, 0.9299280, 0.1128111, -0.2881378];
        m.default_params.omega =
            crate::types::OmegaMatrix::from_diagonal(&[4.996755e-3], vec!["ETA_CL".into()]);
        m.default_params.sigma.values = vec![3.086882e-2];
        prep
    }

    /// The seed pass fuses BFGS's first gradient, so it must be the inner gradient — the
    /// non-Gaussian blocks included. It once folded the Gaussian rows and the prior only, so
    /// a joint PK-TTE subject's warm start began off the hazard term (#2482). Checked on a
    /// drug-driven hazard and on a joint PK + binary subject (the block the light path used to
    /// decline outright). Measured worst relative gap: 0 (the same helpers, summed in another
    /// order, can differ by an ULP — hence the 1e-12).
    #[test]
    fn the_seed_gradient_is_the_inner_gradient_with_endpoints() {
        let check = |model: &CompiledModel, s: &Subject, eta: &[f64]| -> f64 {
            assert!(!s.obs_records.is_empty() && !s.obs_times.is_empty());
            let params = &model.default_params;
            let keys = model.error_spec.obs_keys(s);
            let (_, fused) = super::super::analytic_inner_seed_hessian(
                model,
                s,
                params,
                eta,
                None,
                None,
                &keys,
                &mut Vec::new(),
                false,
                None,
            )
            .expect("the light seed serves the subject");
            let fused = fused.expect("the light path fuses a gradient");
            let g = inner_grad(model, s, eta).expect("analytic inner gradient");
            let mut worst = 0.0_f64;
            for (k, (a, b)) in fused.iter().zip(&g).enumerate() {
                assert!(a.is_finite() && b.is_finite(), "η[{k}]: {a} vs {b}");
                let rel = (a - b).abs() / b.abs().max(1.0);
                assert!(rel < 1e-12, "η = {eta:?}, axis {k}: seed {a}, inner {b}");
                worst = worst.max(rel);
            }
            worst
        };
        let prep = pktte_joint_at_its_estimates();
        let mut worst = 0.0_f64;
        for s in prep.population.subjects.iter().take(3) {
            for eta in [[0.0], [0.05], [-0.1]] {
                worst = worst.max(check(&prep.parsed.model, s, &eta));
            }
        }
        let src = "[parameters]\n  theta TVCL(1.0, 0.01, 100.0)\n  theta TVV(10.0, 0.1, 500.0)\n  \
            theta TH0(-0.4, -10.0, 10.0)\n  theta THC(0.8, -10.0, 10.0)\n  \
            omega ETA_CL ~ 0.09\n  omega ETA_B ~ 0.25\n  sigma PROP ~ 0.1 (sd)\n\
            [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V  = TVV\n\
            [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[binary_model]\n  cmt   = 3\n  \
            logit = TH0 + THC * log(CL) + ETA_B\n[error_model]\n  DV ~ proportional(PROP)\n";
        let model = parse(src);
        let pop = joint_population(&model);
        for eta in [[0.0, 0.0], [0.25, -0.3]] {
            worst = worst.max(check(&model, &pop.subjects[0], &eta));
        }
        eprintln!("seed vs inner gradient, worst relative gap: {worst:.3e}");
    }

    /// End to end through the fit's own policy (`InnerSolvePolicy::for_stage`: the
    /// Gauss–Newton seed with its fused gradient): warm solves after a small θ step from the
    /// converged modes never fall back. Before the fix 46 of these 150 solves went to
    /// Nelder–Mead, and none did with the seed switched off — so the count, not convergence
    /// alone, is what this pins.
    #[test]
    fn warm_seeded_solves_on_a_joint_pk_tte_subject_do_not_fall_back() {
        let prep = pktte_joint_at_its_estimates();
        let (model, pop, opts) = (&prep.parsed.model, &prep.population, &prep.parsed.fit_options);
        let policy = super::super::InnerSolvePolicy::for_stage(opts, model);
        assert_eq!(policy.seed, super::super::InnerHessianSeed::GaussNewton);
        let (imax, itol) = (opts.inner_maxiter, opts.inner_tol);
        let p0 = model.default_params.clone();
        let (e0, _, st0, _, _) = super::super::run_inner_loop_warm_map(
            model,
            pop,
            &p0,
            imax,
            itol,
            None,
            None,
            0,
            0,
            policy,
            None,
            |_, _| (),
        );
        assert_eq!(st0.n_fallback, 0);
        let (mut fallbacks, mut solves) = (0, 0);
        for k in 0..p0.theta.len() {
            for d in [1e-4, -1e-4, 1e-3, -1e-3, 1e-2] {
                let mut p1 = p0.clone();
                p1.theta[k] *= 1.0 + d;
                let (_, _, st, _, _) = super::super::run_inner_loop_warm_map(
                    model,
                    pop,
                    &p1,
                    imax,
                    itol,
                    Some(&e0),
                    None,
                    0,
                    0,
                    policy,
                    None,
                    |_, _| (),
                );
                fallbacks += st.n_fallback;
                solves += pop.subjects.len();
            }
        }
        assert_eq!(fallbacks, 0, "{fallbacks} of {solves} warm solves fell back");
    }

    /// The parsed analytic hazard is served: a subject carrying binary rows and an event
    /// takes the analytic inner route, and its gradient — the binary and TTE blocks folded
    /// with the prior — matches the difference quotient of the individual NLL.
    #[test]
    fn a_subject_with_an_analytic_hazard_takes_the_analytic_route() {
        let model = binary_plus_tte_parsed();
        let mut recs = binary_records();
        recs.push(event_record());
        let s = Subject { id: "1".into(), obs_records: recs, ..Default::default() };
        assert!(super::super::non_gaussian_eta_grad_served(&model, &s));
        assert!(super::super::analytic_inner_grad_supported(&model, &s));
        for eta in [[0.0], [0.4], [-0.5]] {
            assert_inner_grad_matches_fd(&model, &s, &eta);
        }
    }

    fn event_record() -> ObsRecord {
        ObsRecord::Event { time: 6.0, event_type: EventType::Exact, entry_time: 0.0, cmt: 4 }
    }

    /// "Every term served" is per record: binary-only rows are admitted on a model that
    /// also declares a TTE endpoint, while a subject carrying one event record — alone or
    /// beside binary rows — declines to FD. Mutating the predicate to admit any
    /// `DiscreteState`-or-other record turns the mixed arm red; admitting every record
    /// turns the event-only arm red too.
    #[test]
    fn a_subject_with_an_unserved_term_declines_to_fd() {
        let model = binary_plus_tte();
        let served = |recs: Vec<ObsRecord>| {
            let s = Subject { id: "1".into(), obs_records: recs, ..Default::default() };
            (
                super::super::non_gaussian_eta_grad_served(&model, &s),
                super::super::analytic_inner_grad_supported(&model, &s),
            )
        };
        assert_eq!(served(binary_records()), (true, true), "binary-only");
        let mut mixed = binary_records();
        mixed.push(event_record());
        assert_eq!(served(mixed), (false, false), "binary + event");
        assert_eq!(served(vec![event_record()]), (false, false), "event-only");
    }

    /// HMC and VI call `analytic_eta_nll_gradient` directly, without the inner loop's up-front
    /// routing check. For an endpoint-only subject carrying a TTE record, the function used to
    /// return the Ω prior alone (no Gaussian rows, so nothing for the provider to compute) — a
    /// gradient missing the whole hazard term. It must decline instead. The binary-only twin
    /// on the same model straddles the gate.
    #[test]
    fn direct_callers_cannot_get_a_gradient_missing_the_tte_term() {
        let model = binary_plus_tte();
        let params = &model.default_params;
        let mk = |recs: Vec<ObsRecord>| Subject {
            id: "1".into(),
            obs_records: recs,
            ..Default::default()
        };
        let direct = |s: &Subject| {
            super::super::analytic_eta_nll_gradient(
                &model,
                s,
                &params.theta,
                &[0.1],
                &params.omega,
                &params.sigma.values,
            )
        };
        assert!(direct(&mk(binary_records())).is_some(), "binary-only is served");
        assert!(direct(&mk(vec![event_record()])).is_none(), "TTE must decline");
    }

    /// The FD-fallback warning counts the route `find_ebe` takes, not the Gaussian
    /// recorder's verdict alone. On this endpoint-only model the recorder serves no
    /// subject (there is no structural model), so the old probe reported "2 of 2" — both
    /// the binary-only subject that runs analytic and the TTE subject that runs FD. It must
    /// count only the TTE subject, and stay silent for an all-binary population.
    #[test]
    fn fd_fallback_warning_counts_the_route_that_runs() {
        let model = binary_plus_tte();
        let theta = &model.default_params.theta;
        let mk = |recs: Vec<ObsRecord>| Subject {
            id: "1".into(),
            obs_records: recs,
            ..Default::default()
        };
        let pop = |subjects| Population {
            subjects,
            covariate_names: Vec::new(),
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        let w = super::super::fd_fallback_warning(
            &model,
            &pop(vec![mk(binary_records()), mk(vec![event_record()])]),
            theta,
        )
        .expect("a population with one TTE subject warns");
        assert!(w.contains("1 of 2"), "got: {w}");
        assert!(super::super::fd_fallback_warning(
            &model,
            &pop(vec![mk(binary_records()), mk(binary_records())]),
            theta
        )
        .is_none());
    }

    /// A binary predictor over 24 θ and one η — past the old first-order dispatch cap — is
    /// served: the η-gradient runs on a dual over η alone, so θ adds no lanes and no width
    /// limit applies. Reported and run routes agree, and the gradient matches the
    /// individual NLL's difference quotient.
    #[test]
    fn a_wide_binary_predictor_is_served() {
        let model = parse(&wide_binary_src());
        assert_eq!(model.n_theta + model.n_eta, 25);
        assert!(crate::categorical::all_binary_endpoints_analytic(&model));
        assert!(super::super::analytic_inner_grad_supported_model(&model));
        let s = Subject { id: "1".into(), obs_records: binary_records(), ..Default::default() };
        assert!(super::super::analytic_inner_grad_supported(&model, &s));
        for eta in [[0.0], [0.3]] {
            assert_inner_grad_matches_fd(&model, &s, &eta);
        }
    }

    /// A binary endpoint with no program reports FD on the model-level predicate and takes
    /// FD on the per-subject gate, so the reported route cannot drift from the one that runs.
    #[test]
    fn program_less_binary_stays_fd() {
        let mut model = parse(&wide_binary_src());
        for ep in model.endpoints.values_mut() {
            if let crate::types::EndpointLikelihood::Binary { lp_program, .. } = ep {
                *lp_program = None;
            }
        }
        let subject =
            || Subject { id: "1".into(), obs_records: binary_records(), ..Default::default() };
        assert!(!crate::categorical::all_binary_endpoints_analytic(&model));
        assert!(!super::super::analytic_inner_grad_supported_model(&model));
        assert!(!super::super::analytic_inner_grad_supported(&model, &subject()));
        assert!(inner_grad(&model, &subject(), &[0.0]).is_none());
    }

    fn wide_binary_src() -> String {
        let n_th = 24;
        let mut src = String::from("[parameters]\n");
        for i in 1..=n_th {
            src += &format!("  theta T{i}(0.01, -6.0, 3.0)\n");
        }
        src += "  omega ETA_I ~ 0.1\n[binary_model]\n  cmt   = 3\n  logit = ETA_I + ";
        src += &(1..=n_th).map(|i| format!("T{i}")).collect::<Vec<_>>().join(" + ");
        src += "\n";
        src
    }
}

/// #2379: a recorded closure that panics still restores the handle the thread wrote to
/// before. Without the restore, a cached pool worker would keep the panicked fit's `Arc`,
/// and the enclosing `record_inner_solves` — whose `f` caught that panic, as production's
/// `catch_unwind` sites do — would fail with "the recording outlives `f`", naming the
/// wrong cause.
#[test]
fn a_panicking_recorded_closure_restores_the_previous_recording_handle() {
    let outer = RecordingHandle::default();
    let inner = RecordingHandle::default();
    with_recording_handle(Some(outer.clone()), || {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_recording_handle(Some(inner.clone()), || panic!("a recorded fit panics"))
        }));
        assert!(caught.is_err(), "fixture: the closure panicked");
        let now = recording_handle().expect("the outer handle is armed again");
        assert!(
            std::sync::Arc::ptr_eq(&now, &outer),
            "the thread still writes to the panicked closure's handle"
        );
    });
    assert!(recording_handle().is_none(), "the outer handle outlived its call");
    assert_eq!(
        std::sync::Arc::strong_count(&inner),
        1,
        "the thread kept the panicked closure's handle"
    );
}

/// #2497: `exact_search_stuck` counts only accepted steps that leave an exact objective
/// bit-for-bit unchanged **and** its gradient vector within `INNER_NON_MOVE_GRAD_REL`, and fires
/// on the `INNER_NON_MOVE_LIMIT`-th in a row. Each gate is pinned by the case that breaks it: a
/// one-ulp decrease of `f`, a gradient that falls by 0.05%, one that rotates at constant norm,
/// and one that grows each reset the count; an ODE objective (`enable_stall`, which has its own
/// stall stop) never counts.
#[test]
fn exact_search_stuck_counts_only_consecutive_exact_non_moves() {
    let f = 4.110790687247176_f64;
    let below = f64::from_bits(f.to_bits() - 1);
    let g = vec![3.0e-7, -4.0e-7];
    // ~1e-9 of the norm: what the measured non-moves did.
    let g_same = vec![3.0e-7 + 4e-16, -4.0e-7];
    let g_down = vec![3.0e-7 * 0.9995, -4.0e-7 * 0.9995];
    let g_rot = vec![4.0e-7, -3.0e-7];
    let g_up = vec![3.0e-7 * 1.01, -4.0e-7 * 1.01];
    let x = vec![0.4, 3.6];
    let tiny = vec![1e-17, 0.0];
    let run = |steps: &[(bool, f64, &Vec<f64>)]| {
        let mut k = NonMoveStreak::default();
        steps
            .iter()
            .map(|&(stall, f_new, g_new)| {
                exact_search_stuck(stall, f, f_new, &g, g_new, &tiny, &x, &mut k)
            })
            .collect::<Vec<_>>()
    };
    let non_move = (false, f, &g_same);
    let limit = INNER_NON_MOVE_LIMIT as usize;
    let fires = run(&vec![non_move; limit]);
    assert_eq!(fires.iter().filter(|&&b| b).count(), 1, "{fires:?}");
    assert!(fires[limit - 1], "the {limit}-th non-move ends the search: {fires:?}");
    for (reset, why) in [
        ((false, below, &g_same), "a one-ulp decrease is a move"),
        ((false, f, &g_down), "a gradient 0.05% lower is a move"),
        ((false, f, &g_rot), "a gradient rotated at constant norm is a move"),
        ((false, f, &g_up), "a gradient 1% higher is a move"),
    ] {
        let mut steps = vec![non_move; limit - 1];
        steps.push(reset);
        steps.extend(vec![non_move; limit - 1]);
        assert!(!run(&steps).iter().any(|&b| b), "{why}, so the count restarts");
    }
    assert!(
        !run(&vec![(true, f, &g_same); 4 * limit]).iter().any(|&b| b),
        "an ODE objective is left to its own stall stop"
    );
}

/// #2497: both inner drivers give up on an exact objective whose accepted steps no longer move
/// it, its iterate or its gradient, and say so ([`InnerExit::Stuck`]), instead of repeating the
/// same non-move to `max_iter`. Fixture: a constant objective with a constant gradient of norm
/// ~1e-7 and a `1e-20` metric (`precond`), so every step is ~1e-27 — the shape measured at
/// `inner_tol = 1e-10` next to an IOV mode, where the Armijo slack `c1·α·∇f·d` is below ulp(f),
/// so the step is accepted with `f_new == f`, it moves `x` by 1e-18 … 3e-16 of `1 + ‖x‖`, the
/// gradient does not change, and the curvature pair is empty. Before the fix each driver spent all 200
/// iterations there (one gradient per iteration) and reported a plain failure. The real-objective
/// version of this, where the end point is a mode, is
/// `non_iov_solve_at_a_tight_tolerance_certifies_a_partial_at_its_mode` and its IOV twin.
#[test]
fn inner_drivers_stop_on_repeated_exact_non_moves() {
    use std::cell::Cell;
    const MAX_ITER: usize = 200;
    let obj = |_: &[f64]| 4.110790687247176;
    for dense in [true, false] {
        let grads = Cell::new(0usize);
        let grad = |_: &[f64]| {
            grads.set(grads.get() + 1);
            vec![1e-7, -5e-8]
        };
        let mut x = vec![0.3, -0.2];
        let metric = [1e-20, 1e-20];
        let exit = if dense {
            dense_bfgs_run(
                &obj,
                None,
                &grad,
                &mut x,
                2,
                MAX_ITER,
                1e-10,
                Some(&metric),
                None,
                None,
                &never_stall,
                false,
                &|| false,
                false,
                None,
            )
        } else {
            lbfgs_run(
                &obj,
                None,
                &grad,
                &mut x,
                2,
                MAX_ITER,
                1e-10,
                Some(&metric),
                None,
                &never_stall,
                false,
                &|| false,
                false,
            )
        };
        let name = if dense { "dense BFGS" } else { "L-BFGS" };
        assert_eq!(exit, InnerExit::Stuck, "{name}");
        assert!(
            grads.get() <= 4 * INNER_NON_MOVE_LIMIT as usize,
            "{name}: {} gradients for a search that cannot move (max_iter {MAX_ITER})",
            grads.get()
        );
    }
}

/// #2497, the other side of `inner_drivers_stop_on_repeated_exact_non_moves`: a search whose
/// objective rounds to the same value at every step but whose gradient keeps moving is not
/// stuck. Two gradients, both under a constant objective: one that falls by 0.05% per
/// evaluation — under the stall stop's 0.1% plateau guard (`INNER_FTOL_GNORM_PLATEAU`), so a
/// norm-plateau rule calls every step flat — and one that rotates at constant norm. Neither driver may return
/// `Stuck`; each runs to its own end.
#[test]
fn inner_drivers_do_not_call_a_moving_gradient_stuck() {
    use std::cell::Cell;
    let obj = |_: &[f64]| 4.110790687247176;
    for (case, step) in [("falls 0.05%", 0usize), ("rotates", 1)] {
        for dense in [true, false] {
            let calls = Cell::new(0usize);
            let grad = |_: &[f64]| {
                let k = calls.get();
                calls.set(k + 1);
                if step == 0 {
                    let a = 1e-7 * 0.9995f64.powi(k as i32);
                    vec![a, -0.5 * a]
                } else {
                    let t = 0.3 * k as f64;
                    vec![1e-7 * t.cos(), 1e-7 * t.sin()]
                }
            };
            let mut x = vec![0.3, -0.2];
            let exit = if dense {
                dense_bfgs_run(
                    &obj,
                    None,
                    &grad,
                    &mut x,
                    2,
                    60,
                    1e-10,
                    None,
                    None,
                    None,
                    &never_stall,
                    false,
                    &|| false,
                    false,
                    None,
                )
            } else {
                lbfgs_run(
                    &obj,
                    None,
                    &grad,
                    &mut x,
                    2,
                    60,
                    1e-10,
                    None,
                    None,
                    &never_stall,
                    false,
                    &|| false,
                    false,
                )
            };
            let name = if dense { "dense BFGS" } else { "L-BFGS" };
            assert_ne!(exit, InnerExit::Stuck, "{name}: a gradient that {case} is moving");
        }
    }
}

/// #2497, round 4: an exact objective so shallow that `f` rounds to the same value for several
/// steps, with a constant (exact) gradient, is not stuck while the steps move the iterate — the
/// reviewer's `f = 1 + 1e-17·x₀` under a `1e17` metric (`precond`), so each step moves `x₀` by
/// ~1 and `f` changes by an ulp only every ~11 steps. Its gradient and objective read the same at
/// every step, so only the step-length gate (`INNER_NON_MOVE_STEP_REL`) tells it from a non-move;
/// dropping that gate turns this red. Neither driver may return `Stuck`.
#[test]
fn inner_drivers_do_not_call_a_moving_iterate_stuck() {
    let obj = |x: &[f64]| 1.0 + 1e-17 * x[0];
    let grad = |_: &[f64]| vec![1e-17, 0.0];
    for dense in [true, false] {
        let mut x = vec![0.0, 0.0];
        let metric = [1e17, 1e17];
        let m = Some(&metric[..]);
        let exit = if dense {
            dense_bfgs_run(
                &obj,
                None,
                &grad,
                &mut x,
                2,
                60,
                1e-20,
                m,
                None,
                None,
                &never_stall,
                false,
                &|| false,
                false,
                None,
            )
        } else {
            lbfgs_run(
                &obj,
                None,
                &grad,
                &mut x,
                2,
                60,
                1e-20,
                m,
                None,
                &never_stall,
                false,
                &|| false,
                false,
            )
        };
        let name = if dense { "dense BFGS" } else { "L-BFGS" };
        assert_ne!(exit, InnerExit::Stuck, "{name}: the iterate moved to {x:?}");
        assert!(x[0] < -10.0, "{name}: fixture premise, the steps must move x, got {x:?}");
    }
}

/// #2497, round 5: steps that are each under the step gate but add up to a real move are not a
/// non-move — the gate bounds the run's summed step length, not each step. The reviewer's
/// boundary case: `f = 1 + 1.1e-7·x₀`, constant gradient, a `8.1818e-4` metric, so each step
/// moves `x₀` by ~9e-11 (under `INNER_NON_MOVE_STEP_REL`) and `f` first changes on the sixth.
/// A per-step gate returned `Stuck` on the fifth; neither driver may.
#[test]
fn inner_drivers_do_not_call_a_cumulative_drift_stuck() {
    let obj = |x: &[f64]| 1.0 + 1.1e-7 * x[0];
    let grad = |_: &[f64]| vec![1.1e-7, 0.0];
    for dense in [true, false] {
        let mut x = vec![0.0, 0.0];
        let metric = [8.1818e-4, 8.1818e-4];
        let m = Some(&metric[..]);
        let exit = if dense {
            dense_bfgs_run(
                &obj,
                None,
                &grad,
                &mut x,
                2,
                30,
                1e-20,
                m,
                None,
                None,
                &never_stall,
                false,
                &|| false,
                false,
                None,
            )
        } else {
            lbfgs_run(
                &obj,
                None,
                &grad,
                &mut x,
                2,
                30,
                1e-20,
                m,
                None,
                &never_stall,
                false,
                &|| false,
                false,
            )
        };
        let name = if dense { "dense BFGS" } else { "L-BFGS" };
        assert_ne!(exit, InnerExit::Stuck, "{name}: the iterate drifted to {x:?}");
        assert!(x[0] < -1e-9, "{name}: fixture premise, more than ten ~9e-11 steps, got {x:?}");
    }
}

/// #2497: `certified_stuck_partial` certifies only a [`InnerExit::Stuck`] end point. On the bowl
/// `f = 1 + 50·(x − 1)²`, 1e-9 from its mode:
/// - handed in as `Failed` (out of `max_iter`, no acceptable step), the same at-mode point is not
///   certified and does not move — the fallback and its cold-restart comparison keep it;
/// - `Stuck` at `tol = 1e-12`: certified, the Newton steps reaching `‖∇‖ < tol`;
/// - `Stuck` at `tol = 0`, which no gradient norm can meet: certified by the resolution arm, as
///   a Nelder–Mead fallback point would be (#2539) — no restart runs.
#[test]
fn certified_stuck_partial_takes_only_the_stuck_exit() {
    let bowl = |x: &[f64]| 1.0 + 50.0 * (x[0] - 1.0).powi(2);
    let bowl_grad = |x: &[f64]| vec![100.0 * (x[0] - 1.0)];
    let cert = |tol: f64| FallbackCertifier {
        grad: &bowl_grad,
        precond: None,
        stop_precond: None,
        stall_at: &never_stall,
        may_kink: true,
        n: 1,
        max_iter: 200,
        tol,
    };
    let start = 1.0 + 1e-9;
    let mut failed = vec![start];
    assert!(
        !certified_stuck_partial(InnerExit::Failed, &cert(1e-12), &bowl, &mut failed),
        "a Failed exit is not certified"
    );
    assert_eq!(failed, vec![start], "an uncertified point is left as it was");
    let mut stuck = vec![start];
    assert!(certified_stuck_partial(InnerExit::Stuck, &cert(1e-12), &bowl, &mut stuck));
    assert!(bowl_grad(&stuck)[0].abs() < 1e-12, "at {stuck:?}");
    let mut at_resolution = vec![start];
    assert!(
        certified_stuck_partial(InnerExit::Stuck, &cert(0.0), &bowl, &mut at_resolution),
        "ended at {at_resolution:?}, ‖∇‖ = {:e}",
        bowl_grad(&at_resolution)[0].abs()
    );
}

/// #2497, the non-IOV twin of `iov_solve_at_a_tight_tolerance_certifies_a_partial_at_its_mode`:
/// `find_ebe` takes the same `certified_stuck_partial` rule as `find_ebe_iov`, so a solve stuck at
/// its mode is converged without the Nelder–Mead fallback. Fixture: `examples/three_cpt_iv` at its
/// initial estimates, each subject solved at `1e-5`, then re-solved from that mode at `1e-10`.
/// With the certificate off (`STUCK_PARTIAL_CERT_OFF`) 13 of 15 re-solves fall back (measured);
/// with it on none does, all converge, and each returns the fallback's NLL and η̂.
#[test]
fn non_iov_solve_at_a_tight_tolerance_certifies_a_partial_at_its_mode() {
    // Only a plain search restarts here: the structured one reaches 1e-10 without the certificate.
    let _plain = crate::estimation::inner_optimizer::plain_metric();
    use crate::estimation::inner_optimizer::{NM_FALLBACKS, STUCK_PARTIAL_CERT_OFF};
    const TOL: f64 = 1e-10;
    let prep = crate::prepare_run("examples/three_cpt_iv.ferx", Some("data/three_cpt_iv.csv"))
        .expect("prepare");
    let p = prep.init_params.clone();
    let (model, pop) = (prep.parsed.model, prep.population);
    let run = |cert_off: bool| {
        STUCK_PARTIAL_CERT_OFF.with(|o| o.set(cert_off));
        let out: Vec<(String, bool, f64, Vec<f64>, usize)> = pop
            .subjects
            .iter()
            .map(|s| {
                let start: Vec<f64> =
                    find_ebe(&model, s, &p, 200, 1e-5, None, None, 0).eta.iter().copied().collect();
                let nm0 = NM_FALLBACKS.with(|c| c.get());
                let r = find_ebe(&model, s, &p, 200, TOL, Some(&start), None, 0);
                let nm = NM_FALLBACKS.with(|c| c.get()) - nm0;
                assert!(r.converged, "subject {}: re-solve did not converge", s.id);
                (s.id.clone(), r.used_fallback, r.nll, r.eta.iter().copied().collect(), nm)
            })
            .collect();
        STUCK_PARTIAL_CERT_OFF.with(|o| o.set(false));
        out
    };
    let without = run(true);
    let with = run(false);
    let restarts = |rs: &[(String, bool, f64, Vec<f64>, usize)]| {
        rs.iter().filter(|r| r.4 > 0).map(|r| r.0.clone()).collect::<Vec<_>>()
    };
    assert!(
        !restarts(&without).is_empty(),
        "fixture premise: with the certificate off no re-solve at tol {TOL:e} restarted"
    );
    assert!(
        restarts(&with).is_empty(),
        "re-solves at tol {TOL:e} from their own mode ran the Nelder–Mead restart: {:?} \
         (without the certificate: {:?})",
        restarts(&with),
        restarts(&without)
    );
    // No restart ran, so none is reported.
    for (a, b) in with.iter().zip(&without) {
        assert!(!a.1, "subject {}: used_fallback with no restart run", a.0);
        assert!(
            a.2.to_bits() == b.2.to_bits() && a.3 == b.3,
            "subject {}: the certificate returned NLL {} at {:?}, the restart NLL {} at {:?}",
            a.0,
            a.2,
            a.3,
            b.2,
            b.3
        );
    }
}

/// #2497: a FREM solve stuck at its mode still takes the Nelder–Mead restart — the FREM arm's
/// restart is what re-centres the proposal (#1349), so `find_ebe` leaves FREM out of
/// `certified_stuck_partial`. Fixture: `frem_model_and_subject` with `TV_WT` from 60 to 84,
/// each solved at `1e-5` and re-solved from that mode at `1e-10`, the verification leg's shape.
/// Whether a search ends `Stuck` there is a matter of the objective's last bits, so the premise
/// is that some of the 25 do (asserted), and every one that does must have run the Nelder–Mead
/// recovery (counted, not read off `used_fallback`), converged and reported it; dies when the
/// FREM exclusion is dropped or the restart is skipped.
#[test]
fn frem_solve_stuck_at_its_mode_keeps_the_nelder_mead_restart() {
    use crate::estimation::inner_optimizer::{NM_FALLBACKS, STUCK_EXITS};
    let (model, subject) = frem_model_and_subject();
    let mut stuck_solves = 0;
    for tv_wt in 60..=84 {
        let mut params = model.default_params.clone();
        params.theta[2] = f64::from(tv_wt);
        let start = find_ebe(&model, &subject, &params, 200, 1e-5, None, None, 0).eta;
        STUCK_EXITS.with(|c| c.set(0));
        let nm0 = NM_FALLBACKS.with(|c| c.get());
        let r = find_ebe(&model, &subject, &params, 200, 1e-10, Some(start.as_slice()), None, 0);
        if STUCK_EXITS.with(|c| c.get()) == 0 {
            continue;
        }
        stuck_solves += 1;
        let restarts = NM_FALLBACKS.with(|c| c.get()) - nm0;
        assert!(restarts >= 1, "TV_WT {tv_wt}: the FREM re-centring restart did not run");
        assert!(r.converged, "TV_WT {tv_wt}: the restart's certificate converges it");
        assert!(r.used_fallback, "TV_WT {tv_wt}: the restart that ran was not reported");
    }
    assert!(stuck_solves >= 1, "fixture premise: no FREM search ended Stuck");
}

/// #1564: the terminal η-Jacobian `find_ebe` builds `H` from reuses the last analytic
/// gradient's rows when they were taken at exactly the returned mode, and that is the same
/// matrix a fresh recording there gives — bit for bit, on every warfarin subject.
#[test]
fn the_terminal_jacobian_from_the_last_gradient_is_the_fresh_one() {
    let prep =
        crate::prepare_run("examples/warfarin.ferx", Some("data/warfarin.csv")).expect("prepare");
    let (model, pop, params) = (prep.parsed.model, prep.population, prep.init_params);
    for subject in &pop.subjects {
        let r = find_ebe(&model, subject, &params, 200, 1e-8, None, None, 0);
        let fresh = ebe_h_matrix(
            &model,
            subject,
            &params,
            r.eta.as_slice(),
            None,
            &mut pk::EventPkParams::default(),
            None,
        );
        assert_eq!(r.h_matrix.shape(), fresh.shape(), "subject {}", subject.id);
        assert!(
            r.h_matrix.iter().zip(fresh.iter()).all(|(a, b)| a.to_bits() == b.to_bits()),
            "subject {}: {} vs {}",
            subject.id,
            r.h_matrix,
            fresh
        );
    }
}

/// The light seed's rows serve the terminal Jacobian too. A seeded warm solve takes its first
/// gradient fused from the seed, whose recording at the start is the one `ebe_h_matrix`
/// would repeat. When the solve returns that start (the warm start is already a mode),
/// `find_ebe` must build `H` from those rows, not record the subject again, and the matrix is
/// the fresh one bit for bit. On warfarin, every subject re-solved from its own mode at a
/// looser tolerance returns its start. Before the fix the seed cleared the held key, and
/// each of these solves recorded a second Jacobian. Mutation: clear the key after a fused
/// seed → `fresh_jacobians` lists every subject.
#[test]
fn a_seeded_warm_solve_that_returns_its_start_reuses_the_seeds_rows() {
    let prep =
        crate::prepare_run("examples/warfarin.ferx", Some("data/warfarin.csv")).expect("prepare");
    let (model, pop, params) = (prep.parsed.model, prep.population, prep.init_params);
    let modes: Vec<DVector<f64>> = pop
        .subjects
        .iter()
        .map(|s| find_ebe(&model, s, &params, 200, 1e-10, None, None, 0).eta)
        .collect();
    let policy = InnerSolvePolicy {
        seed: InnerHessianSeed::GaussNewton,
        init_is_warm: true,
        ..InnerSolvePolicy::default()
    };
    let (results, rec) = record_inner_solves(|| {
        pop.subjects
            .iter()
            .zip(&modes)
            .map(|(s, m)| {
                find_ebe_impl(
                    &model,
                    s,
                    &params,
                    200,
                    1e-5,
                    Some(m.as_slice()),
                    None,
                    0,
                    None,
                    policy,
                )
            })
            .collect::<Vec<_>>()
    });
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for ((s, m), r) in pop.subjects.iter().zip(&modes).zip(&results) {
        assert_eq!(
            bits(r.eta.as_slice()),
            bits(m.as_slice()),
            "premise: subject {} returns its start",
            s.id
        );
        let fresh = ebe_h_matrix(
            &model,
            s,
            &params,
            r.eta.as_slice(),
            None,
            &mut pk::EventPkParams::default(),
            None,
        );
        assert_eq!(
            bits(r.h_matrix.as_slice()),
            bits(fresh.as_slice()),
            "subject {}: the held rows are the fresh Jacobian",
            s.id
        );
    }
    assert!(
        rec.fresh_jacobians.is_empty(),
        "recorded the Jacobian again for {:?}",
        rec.fresh_jacobians
    );
}

/// A predicted start whose objective is undefined starts at the mode it was predicted from,
/// and a solve that fails outright is retried there (#2549 review r2 #3): the two decisions,
/// on every kind of value the objective can report. A usable start is kept and a usable end
/// is not a failure, so the fallback changes nothing where a prediction works.
#[test]
fn an_unusable_predicted_start_or_end_takes_the_mode() {
    use crate::stats::likelihood::SUBJECT_SENTINEL_NLL;
    let fallback = [0.1, -0.2];
    for (at_start, replaced) in [
        (f64::NAN, true),
        (f64::INFINITY, true),
        (SUBJECT_SENTINEL_NLL, true),
        (2.0 * SUBJECT_SENTINEL_NLL, true),
        (3.5e7, false),
        (-24.07, false),
    ] {
        let mut eta = [40.0, 40.0];
        let given_up = start_at_fallback_if_unusable(at_start, &mut eta, &fallback);
        assert_eq!((given_up, eta == fallback), (replaced, replaced), "start {at_start:e}");
        let end = EbeResult {
            eta: DVector::from_vec(vec![0.0; 2]),
            h_matrix: DMatrix::zeros(0, 2),
            fd_h_redone: false,
            terminal_hessian: None,
            ipreds: None,
            converged: false,
            used_fallback: true,
            nm_polished: false,
            nll: at_start,
            kappas: Vec::new(),
            hard_reject: false,
            screen_moved: false,
            twin_moved: false,
            kink_stall: false,
            iov_scan_moved: false,
        };
        // Unconverged and rescued by Nelder–Mead is not an outright failure (on an ODE model
        // that is the gradient-noise floor at a genuine mode); only the objective decides.
        assert_eq!(solve_failed(&end), replaced, "end objective {at_start:e}");
        assert!(solve_failed(&EbeResult { hard_reject: true, nll: -24.07, ..end }));
    }
}

/// The inner solve is robust to a wildly extrapolated predicted start (#2549 review r2 #3):
/// from `η = ±1000` on one warfarin subject — far past any first-order step a line search
/// makes — it returns the solve from the subject's mode, to rounding, with no Nelder–Mead
/// recovery; the other subjects are bit-identical to the plain pass. So the prediction needs
/// no bound for the inner solve's sake, and the fallback above is reserved for an objective
/// that is undefined at the start.
#[test]
fn an_extrapolated_predicted_start_still_reaches_the_mode() {
    use crate::parser::model_parser::parse_model_file;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let model = parse_model_file(Path::new("examples/warfarin.ferx")).expect("warfarin parses");
    let pop = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None).expect("data loads");
    let params = &model.default_params;
    let (modes, _, _, _) = run_inner_loop_warm(&model, &pop, params, 500, 1e-8, None, None, 0, 0);
    let policy = InnerSolvePolicy::default();
    let outcome = |_: &Subject, e: &EbeResult| {
        (e.used_fallback, std::iter::once(e.nll).chain(e.eta.iter().copied()).collect::<Vec<f64>>())
    };
    let from_modes = run_inner_loop_warm_map(
        &model,
        &pop,
        params,
        500,
        1e-8,
        Some(&modes),
        None,
        0,
        0,
        policy,
        None,
        outcome,
    )
    .4;
    let mut worst = 0.0f64;
    for far in [-1e3, 1e3] {
        let mut predicted = modes.clone();
        predicted[2].fill(far);
        let (_, _, _, _, got) = run_inner_loop_predicted_map_cached(
            &model,
            &pop,
            params,
            500,
            1e-8,
            &predicted,
            PredictedFromAll { modes: &modes, seeds: None },
            None,
            0,
            0,
            None,
            policy,
            None,
            None,
            outcome,
        );
        // Past η ≈ 400 every prediction is 0 and the objective about 3e14, with a wall of 1e20 and
        // more between there and the mode. A descent does not cross it but by a lucky long step,
        // so from +1000 the recovery may be what reaches the mode; from −750 and below none was needed.
        assert!(far > 0.0 || !got[2].0, "η = {far}: no Nelder–Mead recovery needed");
        for (&a, &b) in got[2].1.iter().zip(&from_modes[2].1) {
            assert!(a.is_finite() && b.is_finite(), "η = {far}: {a} vs {b}");
            worst = worst.max((a - b).abs() / (1.0 + b.abs()));
        }
        for i in (0..pop.subjects.len()).filter(|&i| i != 2) {
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got[i].1), bits(&from_modes[i].1), "subject {i} moved");
        }
    }
    eprintln!("extrapolated start vs the solve from the mode: {worst:.3e}");
    // Measured 9.9e-14 (Linux x86_64): two converged searches of one mode, from different
    // starts, stopped at `inner_tol = 1e-8`; 1e-10 leaves room for another path's rounding
    // while a different mode would be O(1) away.
    assert!(worst < 1e-10, "extrapolated start vs the mode: {worst:.3e}");
}

/// A warm solve under the exact-seed policy (Laplace) takes the carried exact inner Hessian
/// at the mode its start was predicted from as its BFGS seed, in place of forming one at the
/// start (#2549), and ends at the same mode. Warfarin subjects at moved parameters, started
/// from their modes at the defaults, each solved twice: with the carried Hessian (no fresh
/// seed formed) and without (one per subject).
#[test]
fn a_carried_exact_seed_replaces_the_fresh_one_and_reaches_the_same_mode() {
    use crate::parser::model_parser::parse_model_file;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let model = parse_model_file(Path::new("examples/warfarin.ferx")).expect("warfarin parses");
    let pop = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None).expect("data loads");
    let old = &model.default_params;
    let (modes, _, _, _) = run_inner_loop_warm(&model, &pop, old, 500, 1e-8, None, None, 0, 0);
    let mut moved = old.clone();
    for t in moved.theta.iter_mut() {
        *t *= 1.03;
    }
    let policy = InnerSolvePolicy { seed: InnerHessianSeed::Exact, ..InnerSolvePolicy::default() };
    let mut worst = 0.0f64;
    let mut carried_any = 0;
    for (i, s) in pop.subjects.iter().enumerate() {
        let Some(h) = crate::sens::ode_provider::adjoint::exact_inner_hessian(
            &model,
            s,
            old,
            modes[i].as_slice(),
        ) else {
            continue;
        };
        let solve = |carried: Option<&DMatrix<f64>>| {
            FRESH_SEEDS_FORMED.with(|n| n.set(0));
            let r = find_ebe_cached_from(
                &model,
                s,
                &moved,
                500,
                1e-8,
                Some(modes[i].as_slice()),
                None,
                0,
                None,
                policy,
                carried.map(|h| PredictedFrom { mode: modes[i].as_slice(), seed: Some(h) }),
            );
            (r, FRESH_SEEDS_FORMED.with(|n| n.get()))
        };
        let (with, fresh_with) = solve(Some(&h));
        // The search started from this subject's carried Hessian itself, bit for bit: not
        // unseeded, not a fresh one, not another subject's (#2585 review #2).
        let used = LAST_INITIAL_HESSIAN.with(|c| c.borrow_mut().take());
        assert_eq!(
            used.as_ref(),
            Some(&h),
            "subject {}: the search's metric is the carried seed",
            s.id
        );
        let (without, fresh_without) = solve(None);
        let used = LAST_INITIAL_HESSIAN.with(|c| c.borrow_mut().take());
        assert!(
            used.is_some_and(|f| f != h),
            "subject {}: a fresh seed, not the carried one",
            s.id
        );
        assert_eq!(fresh_with, 0, "subject {}: the carried seed was used", s.id);
        assert_eq!(fresh_without, 1, "subject {}: the fresh seed is formed", s.id);
        assert!(with.converged && without.converged, "subject {}", s.id);
        for (a, b) in with.eta.iter().zip(without.eta.iter()) {
            assert!(a.is_finite() && b.is_finite());
            worst = worst.max((a - b).abs());
        }
        carried_any += 1;
    }
    assert_eq!(carried_any, pop.subjects.len(), "every subject carries a seed");
    eprintln!("carried vs fresh seed, η̂: {worst:.3e}");
    // Measured 1.24e-12 (Linux x86_64): two converged searches of one mode from one start,
    // stopped at `inner_tol = 1e-8` on the gradient norm. 1e-10 keeps two decades of headroom
    // and still fails a carried seed that stops the search loosely (#2585 review #9).
    assert!(worst < 1e-10, "carried vs fresh seed reach different modes ({worst:.3e})");
}

/// The full-TMDD fixture of #2845 / #2868, read from the files `tests/ode_auto_tmdd_one_way.rs`
/// pins (one copy, #3169): subject 13 alone, at `TVKON = 1.342` and pinned `rodas4` at the
/// default tolerances.
fn tmdd_2868_fixture() -> (CompiledModel, Subject, ModelParameters) {
    let mut model = crate::parser::model_parser::parse_model_string(include_str!(
        "../../tests/fixtures/tmdd_auto_2845/model.ferx"
    ))
    .expect("TMDD parses");
    model.ode_spec.as_mut().expect("an ODE model").solver_opts.method =
        crate::ode::OdeMethod::Rodas4;
    let csv = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tmdd_auto_2845/data.csv");
    let pop = crate::read_nonmem_csv(&csv, None, None).expect("TMDD data loads");
    let subject = pop.subjects.into_iter().find(|s| s.id == "13").expect("subject 13");
    let mut params = model.default_params.clone();
    let k = model.theta_names.iter().position(|n| n == "TVKON").expect("TVKON");
    params.theta[k] = 1.342;
    (model, subject, params)
}

/// #2868: the FD inner gradient on an integrating objective must find the mode the analytic
/// gradient finds. At the roundoff step `h = 1e-7·(1 + |η|)` the difference read the jump
/// between two adaptive step sequences as slope, and before #2939 this subject's search stopped
/// 0.30 in nll short of the mode; since #2939 the gap at the roundoff step is 1.9e-5 (see the
/// closing comment), so the regression this exists to catch — the ODE branch of `ebe_gradient_fd`
/// stepping by `FD_GRADIENT_STEP` again — is caught by the step assertions, not the nll bound.
/// Both solves are asserted on their own route, so the pair cannot collapse onto one engine.
#[test]
fn an_fd_inner_search_on_an_ode_subject_reaches_the_analytic_mode() {
    let (model, subject, params) = tmdd_2868_fixture();
    INNER_AGRAD_ROUTE.with(|c| c.set((0, 0, 0)));
    let an = find_ebe(&model, &subject, &params, 200, 1e-5, None, None, 0);
    let (a, e, f) = INNER_AGRAD_ROUTE.with(|c| c.get());
    assert!(a + e > 0 && f == 0, "analytic: {a} analytic / {e} exact / {f} FD");

    let (mut fd_model, _, _) = tmdd_2868_fixture();
    fd_model.gradient_method = GradientMethod::Fd;
    INNER_AGRAD_ROUTE.with(|c| c.set((0, 0, 0)));
    arm_ebe_fd_calls();
    let fd = find_ebe(&fd_model, &subject, &params, 200, 1e-5, None, None, 0);
    let (a, e, f) = INNER_AGRAD_ROUTE.with(|c| c.get());
    assert!(a == 0 && e == 0 && f > 0, "fd: {a} analytic / {e} exact / {f} FD");
    let calls = take_ebe_fd_calls();
    assert!(
        calls.len() == f && calls.iter().all(|c| *c == (Some(1e-3), None)),
        "every FD step of an ODE solve at the default tolerance takes the 1e-3 step from η: \
         {calls:?}"
    );
    // The fit's tolerance reaches the step through its thread override, as `fit` arms it.
    {
        let _fit =
            crate::ode::solver::arm_ode_solver_override(crate::ode::solver::OdeSolverOverride {
                reltol: Some(1e-6),
                abstol: Some(1e-9),
                ..Default::default()
            });
        arm_ebe_fd_calls();
        find_ebe(&fd_model, &subject, &params, 200, 1e-5, None, None, 0);
    }
    let tight_calls = take_ebe_fd_calls();
    assert!(
        !tight_calls.is_empty()
            && tight_calls
                .iter()
                .all(|c| c.0.is_some_and(|h| (h / 2.154_434_690_031_884e-4 - 1.0).abs() < 1e-12)
                    && c.1.is_none()),
        "at ode_reltol = 1e-6 the integrating step is 1e-3·(1e-2)^(1/3): {tight_calls:?}"
    );
    // The other side of the gate: a closed-form subject keeps the roundoff step.
    let (mut cf_model, cf_subject) = wellidentified_oral_fixture();
    cf_model.gradient_method = GradientMethod::Fd;
    let cf_params = cf_model.default_params.clone();
    arm_ebe_fd_calls();
    find_ebe(&cf_model, &cf_subject, &cf_params, 200, 1e-5, None, None, 0);
    let cf_calls = take_ebe_fd_calls();
    assert!(
        !cf_calls.is_empty() && cf_calls.iter().all(|c| *c == (None, None)),
        "every FD step of a closed-form solve takes the roundoff step: {cf_calls:?}"
    );
    // And an `[odes]` model on the exact matrix-exponential path keeps it too, while the same
    // model integrated by `rk45` does not: one model, both sides of the gate.
    for (method, resolved, want) in [
        (None, crate::ode::OdeMethod::Linear, None),
        (Some(crate::ode::OdeMethod::Rk45), crate::ode::OdeMethod::Rk45, Some(1e-3)),
    ] {
        let mut lin_model = crate::parser::model_parser::parse_model_string(
            "[parameters]\n  theta TVCL(0.3, 0.001, 10.0)\n  theta TVV(3.0, 0.1, 100.0)\n  \
             omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.04\n  sigma PROP_ERR ~ 0.04 (sd)\n\
             [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV * exp(ETA_V)\n\
             [structural_model]\n  ode(obs_cmt=drug, states=[drug])\n\
             [odes]\n  d/dt(drug) = -(CL / V) * drug\n\
             [scaling]\n  y = drug / V\n\
             [error_model]\n  DV ~ proportional(PROP_ERR)\n",
        )
        .expect("one-compartment ODE parses");
        lin_model.gradient_method = GradientMethod::Fd;
        let _fit =
            crate::ode::solver::arm_ode_solver_override(crate::ode::solver::OdeSolverOverride {
                method,
                ..Default::default()
            });
        let spec = lin_model.integrator_spec().expect("an ODE model");
        assert_eq!(spec.effective_solver_opts().method, resolved, "method {method:?}");
        let lin_params = lin_model.default_params.clone();
        arm_ebe_fd_calls();
        find_ebe(&lin_model, &subject, &lin_params, 200, 1e-5, None, None, 0);
        let lin_calls = take_ebe_fd_calls();
        assert!(
            !lin_calls.is_empty() && lin_calls.iter().all(|c| *c == (want, None)),
            "method {method:?} resolving to {resolved:?}: want step {want:?}, {lin_calls:?}"
        );
    }

    assert!(an.nll.is_finite() && fd.nll.is_finite(), "{} / {}", an.nll, fd.nll);
    let gap = fd.nll - an.nll;
    let eta_gap = (&fd.eta - &an.eta).abs().max();
    eprintln!("#2868 subject 13: nll fd − analytic {gap:.3e}, η̂ gap {eta_gap:.3e}");
    // Measured at the integrating step on macOS arm64: 8.909e-6 in nll and 1.489e-5 in η̂. With
    // `ODE_FD_GRADIENT_STEP` set back to 1e-7: 1.925e-5 and 8.293e-5, inside both bounds, so
    // these two sanity bounds no longer catch the roundoff step on this subject (the step
    // assertions above do; before #2939 it was 3.043e-1 and 1.320e-2). The full-TMDD sweep in
    // `docs/estimation/foce.qmd` is where the stall still shows.
    assert!(gap.abs() < 1e-4, "FD inner search stopped {gap:.3e} in nll from the mode");
    assert!(eta_gap < 1e-3, "FD inner search stopped {eta_gap:.3e} in η̂ from the mode");
}

/// #2868: the integrating step is `1e-3` at the default `ode_reltol = 1e-4`, shrinks as
/// `reltol^(1/3)` below it, and is clamped to `[1e-7, 1e-3]`. One point per regime, so each
/// of the scaling, the exponent and either clamp has a value that dies when it changes.
#[test]
fn the_integrating_fd_step_scales_with_the_cube_root_of_reltol() {
    let cases = [(1e-4, 1e-3), (1e-7, 1e-4), (1e-10, 1e-5), (1e-2, 1e-3), (1e-20, 1e-7)];
    for (reltol, want) in cases {
        let got = integrating_fd_step(reltol);
        assert!(
            ((got - want) / want).abs() < 1e-12,
            "reltol {reltol:e}: step {got:e}, want {want:e}"
        );
    }
    assert_eq!(integrating_fd_step(1e-4), 1e-3, "exactly 1e-3 at the default");
}

/// #2868: `ebe_gradient_fd` probes `x ± step·(1 + |x − origin|)`, the roundoff step when the
/// objective does not integrate and the given integrating step when it does, the latter
/// scaled from `origin` (μ, in the IOV search) and the former not. Read off the probes
/// themselves, so the gate, the step and the origin each have an assertion of their own; the
/// coordinates are chosen so that `|ψ|` and `|η|` differ on the shifted ones, and the third
/// lies past the end of `origin`, as κ does past μ.
#[test]
fn ebe_gradient_fd_steps_by_the_integrator_and_scales_from_the_origin() {
    let probes = RefCell::new(Vec::<Vec<f64>>::new());
    let obj = |x: &[f64]| {
        probes.borrow_mut().push(x.to_vec());
        x.iter().map(|v| v * v).sum::<f64>()
    };
    let x = [2.5, -1.5, 0.3];
    let mu = [2.0, -1.0];
    let half_steps = |origin: Option<&[f64]>, integrating_step: Option<f64>| {
        probes.borrow_mut().clear();
        let g = ebe_gradient_fd(&obj, &x, origin, 3, integrating_step);
        let p = probes.borrow();
        assert_eq!(p.len(), 6);
        let h: Vec<f64> = (0..3).map(|i| (p[2 * i][i] - p[2 * i + 1][i]) / 2.0).collect();
        (g, h)
    };
    let close = |what: &str, got: &[f64], want: &[f64]| {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(((g - w) / w).abs() < 1e-6, "{what}: coordinate {i} stepped {g:e}, want {w:e}");
        }
    };

    let (g, h) = half_steps(Some(&mu), None);
    close("roundoff", &h, &[3.5e-7, 2.5e-7, 1.3e-7]);
    // The difference before #2868, written out: `1e-7·(1 + |x|)`, origin ignored.
    let quadratic = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>();
    let before: Vec<f64> = (0..3)
        .map(|i| {
            let h = 1e-7 * (1.0 + x[i].abs());
            let (mut plus, mut minus) = (x.to_vec(), x.to_vec());
            plus[i] = x[i] + h;
            minus[i] = x[i] - h;
            (quadratic(&plus) - quadratic(&minus)) / (2.0 * h)
        })
        .collect();
    assert_eq!(g, before, "roundoff: bit-identical to the difference before #2868");
    let (_, h) = half_steps(Some(&mu), Some(1e-3));
    close("integrating, from μ", &h, &[1.5e-3, 1.5e-3, 1.3e-3]);
    let (_, h) = half_steps(Some(&mu), Some(2e-4));
    close("integrating, the step given", &h, &[3e-4, 3e-4, 2.6e-4]);
    let (g, h) = half_steps(None, Some(1e-3));
    close("integrating, from 0", &h, &[3.5e-3, 2.5e-3, 1.3e-3]);
    // Central differences of a quadratic are exact up to roundoff at any step.
    close("gradient", &g, &[5.0, -3.0, 0.6]);
}

/// #3145: one evaluation of the integrating difference that leaves a segment unfinished sends
/// the whole gradient to the roundoff step, and none keeps it. The unfinished solve is placed on
/// one probe at a time, so a check of only the first or the last evaluation dies.
#[test]
fn ebe_gradient_fd_takes_the_roundoff_step_where_a_solve_is_unfinished() {
    use crate::ode::{solve_ode, OdeMethod, OdeSolverOptions};
    let rhs = |u: &[f64], _p: &[f64], _t: f64, du: &mut [f64]| du[0] = -u[0];
    let opts = |max_steps| OdeSolverOptions {
        max_steps,
        initial_dt: 0.1,
        method: OdeMethod::Rk45,
        ..OdeSolverOptions::default()
    };
    let x = [2.5, -1.5];
    let quadratic = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>();
    for unfinished_at in [None, Some(0), Some(1), Some(2), Some(3)] {
        let n_eval = std::cell::Cell::new(0usize);
        let obj = |x: &[f64]| {
            let k = n_eval.replace(n_eval.get() + 1);
            let budget = if Some(k) == unfinished_at { 1 } else { 10_000 };
            solve_ode(&rhs, &[1.0], (0.0, 1.0), &[], &[1.0], &opts(budget));
            quadratic(x)
        };
        arm_ebe_fd_calls();
        let g = ebe_gradient_fd(&obj, &x, None, 2, Some(1e-3));
        let calls = take_ebe_fd_calls();
        let (step, evals, want) = match unfinished_at {
            None => (Some(1e-3), 4, gradient_fd_step(&quadratic, &x, None, 2, 1e-3)),
            Some(_) => (None, 8, gradient_fd(&quadratic, &x, 2)),
        };
        assert_eq!(calls, vec![(step, None)], "unfinished at {unfinished_at:?}");
        assert_eq!(n_eval.get(), evals, "unfinished at {unfinished_at:?}");
        assert_eq!(g, want, "unfinished at {unfinished_at:?}");
    }
    // An `auto` escalation the guard discarded and re-solved left no unfinished trajectory.
    let obj = |x: &[f64]| {
        crate::ode::solver::record_to_stats_sink(&crate::ode::OdeSolverStats {
            unfinished_segments: 1,
            discarded_unfinished_segments: 1,
            ..Default::default()
        });
        quadratic(x)
    };
    arm_ebe_fd_calls();
    ebe_gradient_fd(&obj, &x, None, 2, Some(1e-3));
    assert_eq!(take_ebe_fd_calls(), vec![(Some(1e-3), None)], "a discarded attempt");
}

/// #3145 through the production objective: the counters the gate reads are the ones a subject's
/// own inner solve leaves. One model, one subject, both sides: at the default step budget every
/// FD gradient takes the integrating step, and on a budget no segment can finish within the
/// objective has no value, so none is taken.
#[test]
fn an_fd_inner_search_takes_the_integrating_step_only_where_the_solve_finishes() {
    let (_, subject, _) = tmdd_2868_fixture();
    let mut model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(0.3, 0.001, 10.0)\n  theta TVV(3.0, 0.1, 100.0)\n  \
         omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.04\n  sigma PROP_ERR ~ 0.04 (sd)\n\
         [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV * exp(ETA_V)\n\
         [structural_model]\n  ode(obs_cmt=drug, states=[drug])\n\
         [odes]\n  d/dt(drug) = -(CL / V) * drug\n\
         [scaling]\n  y = drug / V\n\
         [error_model]\n  DV ~ proportional(PROP_ERR)\n",
    )
    .expect("one-compartment ODE parses");
    model.gradient_method = GradientMethod::Fd;
    let params = model.default_params.clone();
    for (max_steps, finishes) in [(None, true), (Some(1), false)] {
        let _fit =
            crate::ode::solver::arm_ode_solver_override(crate::ode::solver::OdeSolverOverride {
                method: Some(crate::ode::OdeMethod::Rk45),
                max_steps,
                ..Default::default()
            });
        assert_eq!(model_integrating_fd_step(&model), Some(1e-3), "the model gate is open");
        arm_ebe_fd_calls();
        find_ebe(&model, &subject, &params, 20, 1e-5, None, None, 0);
        let calls = take_ebe_fd_calls();
        assert!(
            calls.is_empty() != finishes && calls.iter().all(|c| *c == (Some(1e-3), None)),
            "max_steps {max_steps:?}: {calls:?}"
        );
    }
}

/// #2868 on a closed form with an ODE twin: an IG subject (transit's since #3258 never reaches
/// its twin by flip-flop) earns the integrating step only
/// at an iterate the twin serves. The fixture is the crossing case above, whose search starts
/// in the closed form's domain and ends past the flip-flop abscissa, so one solve has a
/// roundoff leg and an integrating leg. The model-level gate is open throughout (asserted), so
/// the first call's roundoff step is the per-iterate filter's alone: dropping it hands every
/// call `1e-3`, and a filter that never opens hands none of them `1e-3`.
#[test]
fn an_ig_fd_search_takes_the_integrating_step_only_past_the_flip_flop_abscissa() {
    let (mut m, subject) = ig_crossing_fixture(4.0);
    m.gradient_method = GradientMethod::Fd;
    let p = m.default_params.clone();
    assert_eq!(
        model_integrating_fd_step(&m),
        Some(1e-3),
        "the IG model counts its ODE twin as its integrator"
    );

    arm_ebe_fd_calls();
    let res = find_ebe(&m, &subject, &p, 200, 1e-6, None, None, 0);
    let calls = take_ebe_fd_calls();

    // The straddle, asserted so the fixture cannot silently stop crossing.
    assert!(
        !crate::pk::absorption_flip_flop_at(&m, &subject, &p.theta, &[0.0, 0.0]),
        "fixture drift: the cold start must be in the closed form's domain"
    );
    assert!(
        crate::pk::absorption_flip_flop_at(&m, &subject, &p.theta, res.eta.as_slice()),
        "fixture drift: the FD solve must end past the abscissa (eta_hat = {:?})",
        res.eta.as_slice()
    );

    assert_eq!(
        calls.first(),
        Some(&(None, None)),
        "the in-domain start is a closed-form solve and keeps the roundoff step"
    );
    assert!(
        calls.contains(&(Some(1e-3), None)),
        "once past the abscissa the twin integrates and the step is 1e-3: {calls:?}"
    );
    assert!(
        calls.iter().all(|c| *c == (None, None) || *c == (Some(1e-3), None)),
        "one of the two steps, from η: {calls:?}"
    );
}

/// Value/gradient fusion: the value [`analytic_eta_nll_value_gradient_with_schedule`] scores off
/// the recorder's predictions is the objective's own value, and its gradient the plain
/// gradient's, bit for bit — the line search compares one with the other, so a rounding gap
/// between the two sources would be read as a step's gain. The worst relative gap is printed
/// (`--nocapture`) per model class; the bound is the measured gap with headroom.
#[test]
fn fused_value_is_the_native_objective_value() {
    use std::path::Path;
    // (model, data, bound): closed form and a nonlinear (Michaelis-Menten) ODE.
    let cases = [
        ("examples/warfarin.ferx", "data/warfarin.csv", 1e-12),
        // Non-Gaussian random effects (#1716): the fused value carries the density's
        // correction, as the native objective does.
        ("examples/warfarin_eta_density.ferx", "data/warfarin.csv", 1e-12),
        ("examples/two_cpt_iv_ode.ferx", "data/two_cpt_iv.csv", 1e-12),
        ("examples/mm_oral.ferx", "data/mm_oral.csv", 1e-6),
        ("examples/mm_iv.ferx", "data/mm_iv.csv", 1e-6),
    ];
    for (mf, df, bound) in cases {
        let model = crate::parser::model_parser::parse_model_file(Path::new(mf)).expect("model");
        let pop = crate::read_nonmem_csv(Path::new(df), None, None).expect("data");
        let params = model.default_params.clone();
        let mut worst = 0.0_f64;
        let mut n_fused = 0usize;
        let mut n_bits = 0usize;
        for subj in pop.subjects.iter().take(6) {
            for scale in [0.0, 0.3, -0.5] {
                let eta: Vec<f64> =
                    (0..model.n_eta).map(|k| scale * (1.0 + 0.1 * k as f64)).collect();
                let keys = model.error_spec.obs_keys(subj);
                let mult = model.ruv_obs_mult(subj, &params.theta);
                let mut v = PassExtras::default();
                let g = analytic_eta_nll_value_gradient_with_schedule(
                    &model,
                    subj,
                    &params.theta,
                    &eta,
                    &params.omega,
                    &params.sigma.values,
                    model.residual_cov_at(&params),
                    None,
                    mult.as_deref(),
                    keys.as_ref(),
                    &mut Vec::new(),
                    &mut DVector::zeros(model.n_eta),
                    &mut DVector::zeros(model.n_eta),
                    None,
                    Some(&mut v),
                )
                .expect("in scope");
                let g0 = analytic_eta_nll_gradient(
                    &model,
                    subj,
                    &params.theta,
                    &eta,
                    &params.omega,
                    &params.sigma.values,
                )
                .expect("in scope");
                assert_eq!(
                    g.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    g0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "the fused pass must return the plain gradient bit for bit"
                );
                let v = v.value.expect("a plain Gaussian subject is scored");
                n_fused += 1;
                let want = individual_nll_into_prepared_with_schedule_frozen(
                    &model,
                    subj,
                    &params.theta,
                    &eta,
                    &params.omega,
                    &params.sigma.values,
                    model.residual_cov_at(&params),
                    &mut pk::EventPkParams::default(),
                    None,
                    keys.as_ref(),
                    mult.as_deref(),
                    &mut Vec::new(),
                    &mut DVector::zeros(eta.len()),
                    &mut DVector::zeros(eta.len()),
                    None,
                );
                assert!(v.is_finite() && want.is_finite());
                n_bits += usize::from(v.to_bits() == want.to_bits());
                let gap = (v - want).abs() / (1.0 + want.abs());
                assert!(gap.is_finite());
                worst = worst.max(gap); // nan-ok: gap asserted finite above
            }
        }
        eprintln!(
            "fused value vs native objective, {mf}: {n_fused} points ({n_bits} bit-equal), worst relative gap {worst:.3e}"
        );
        assert!(worst < bound, "{mf}: fused value gap {worst:.3e} >= {bound:.0e}");
        // The inner solve memoises this value next to native ones (`obj`'s memo), so the line
        // search compares one engine's values only if they are bit-equal. Measured on Linux
        // x86_64: every point of all four classes (closed form, linear ODE, nonlinear ODE
        // oral and IV) is bit-equal at the gradient pass's first-order layout.
        assert_eq!(n_bits, n_fused, "{mf}: the memoised fused value must be bit-equal");
    }
}

/// The plan values one [`find_ebe`] each of `subjects` put in its objective memo at an ODE
/// objective, every one of them checked to be the native objective's bits, and how many it put
/// in all.
fn memoised_ode_values(
    model: &CompiledModel, subjects: &[Subject], p: &ModelParameters,
) -> [usize; 2] {
    let before = MEMO_PLAN_PUTS.with(|c| c.get());
    let mut n = 0;
    for subj in subjects {
        MEMO_ODE_PUTS.with(|c| c.borrow_mut().clear());
        let _ = find_ebe(model, subj, p, 500, 1e-8, None, None, 0);
        for (e, v) in MEMO_ODE_PUTS.with(|c| c.take()) {
            let native = crate::stats::likelihood::individual_nll(
                model,
                subj,
                &p.theta,
                &e,
                &p.omega,
                &p.sigma.values,
            );
            assert!(v == native, "{}: {v:e} was memoised for {native:e} at {e:?}", subj.id);
            n += 1;
        }
    }
    [n, MEMO_PLAN_PUTS.with(|c| c.get()) - before]
}

/// The objective memo of one inner solve is one engine's values. The gradient pass's fused value
/// ([`analytic_eta_nll_value_gradient_with_schedule`]) is the native objective bit for bit where
/// no implicit step was taken, and only to ~1e-15 where one was (measured: 69 of 600 points over
/// mm thetas x1..x10): `x3` and `x10` make `auto` probe its way to the Rosenbrock stepper, so both
/// sides of the gate are met, and a method that is implicit throughout memoises none.
#[test]
fn an_ode_objective_memoises_the_plan_value_of_explicit_runs_only() {
    use std::path::Path;
    let read = |mf: &str, df: &str| {
        let model = crate::parser::model_parser::parse_model_file(Path::new(mf)).expect("model");
        let mut pop = crate::read_nonmem_csv(Path::new(df), None, None).expect("data");
        pop.subjects.truncate(8);
        (model, pop.subjects)
    };
    let (mut mm, subjects) = read("examples/mm_oral.ferx", "data/mm_oral.csv");
    for ts in [1.0, 3.0, 10.0] {
        let mut p = mm.default_params.clone();
        for (k, th) in p.theta.iter_mut().enumerate() {
            *th *= if k % 2 == 0 { ts } else { 1.0 / ts };
        }
        let [ode, _] = memoised_ode_values(&mm, &subjects, &p);
        assert!(ode > 0 || ts > 1.0, "no explicit run left its value at x{ts}");
    }
    let p = mm.default_params.clone();
    mm.ode_spec.as_mut().expect("odes").solver_opts.method = crate::ode::OdeMethod::Rodas4;
    assert_eq!(memoised_ode_values(&mm, &subjects, &p)[0], 0, "an implicit run's value");
    let (wf, subjects) = read("examples/warfarin.ferx", "data/warfarin.csv");
    let [ode, all] = memoised_ode_values(&wf, &subjects, &wf.default_params);
    assert!(ode == 0 && all > 0, "the closed-form route stopped memoising the fused value");
}

/// The value a gradient pass leaves for the line search is the native objective's bits: with powers,
/// functions and a Hill term in the right-hand side, and for every kind of record. Two that were
/// not made the search compare two functions, fail, and fall back to the simplex: an exponent that
/// an effect moves was `exp(e·ln x)` in the pass and `powf` in the native walk (last digits), and
/// after a reset the pass took other steps (5e-6 of the value).
#[test]
fn an_explicit_run_memoises_the_native_value_for_every_function_and_record() {
    use std::io::Write;
    // Per subject: time, observation, EVID, amount, rate, covariate.
    let subjects: [(&str, &[[f64; 6]]); 11] = [
        (
            "doses",
            &[
                [0., 0., 1., 100., 0., 70.],
                [1., 1.2, 0., 0., 0., 70.],
                [12., 0., 1., 80., 0., 70.],
                [14., 1.6, 0., 0., 0., 70.],
                [30., 0.4, 0., 0., 0., 70.],
            ],
        ),
        (
            "infusion",
            &[
                [0., 0., 1., 110., 40., 70.],
                [1.1, 1.6, 0., 0., 0., 70.],
                [4.1, 1.4, 0., 0., 0., 70.],
                [16., 0.6, 0., 0., 0., 70.],
            ],
        ),
        (
            "overlapping infusions",
            &[
                [0., 0., 1., 110., 10., 70.],
                [5., 0., 1., 90., 20., 70.],
                [6., 1.6, 0., 0., 0., 70.],
                [16., 0.6, 0., 0., 0., 70.],
            ],
        ),
        (
            "reset",
            &[
                [0., 0., 1., 110., 0., 70.],
                [1.1, 1.6, 0., 0., 0., 70.],
                [3., 0., 3., 0., 0., 70.],
                [3.5, 0., 1., 70., 0., 70.],
                [4.1, 1.4, 0., 0., 0., 70.],
                [16., 0.6, 0., 0., 0., 70.],
            ],
        ),
        (
            "reset and dose",
            &[
                [0., 0., 1., 110., 0., 70.],
                [1.1, 1.6, 0., 0., 0., 70.],
                [3., 0., 4., 90., 0., 70.],
                [4.1, 1.4, 0., 0., 0., 70.],
                [16., 0.6, 0., 0., 0., 70.],
            ],
        ),
        (
            "reset in an infusion",
            &[
                [0., 0., 1., 110., 20., 70.],
                [1.1, 1.6, 0., 0., 0., 70.],
                [3., 0., 3., 0., 0., 70.],
                [3.5, 0., 1., 70., 0., 70.],
                [4.1, 1.4, 0., 0., 0., 70.],
            ],
        ),
        (
            "covariate moves",
            &[
                [0., 0., 1., 110., 0., 70.],
                [1.1, 1.6, 0., 0., 0., 74.],
                [4.1, 1.4, 0., 0., 0., 81.],
                [16., 0.6, 0., 0., 0., 60.],
            ],
        ),
        (
            "covariate moves over doses",
            &[
                [0., 0., 1., 110., 0., 70.],
                [1.1, 1.6, 0., 0., 0., 74.],
                [6., 0., 1., 80., 0., 85.],
                [16., 0.6, 0., 0., 0., 60.],
            ],
        ),
        (
            "covariate moves over an infusion",
            &[
                [0., 0., 1., 110., 20., 70.],
                [1.1, 1.6, 0., 0., 0., 74.],
                [4.1, 1.4, 0., 0., 0., 81.],
                [16., 0.6, 0., 0., 0., 60.],
            ],
        ),
        (
            "other record",
            &[
                [0., 0., 1., 110., 0., 70.],
                [1.1, 1.6, 0., 0., 0., 70.],
                [3., 0., 2., 0., 0., 90.],
                [4.1, 1.4, 0., 0., 0., 90.],
                [16., 0.6, 0., 0., 0., 90.],
            ],
        ),
        (
            "observation with a dose",
            &[
                [0., 0., 1., 100., 0., 70.],
                [12., 0.8, 0., 0., 0., 70.],
                [12., 0., 1., 80., 0., 70.],
                [14., 1.6, 0., 0., 0., 70.],
                [14., 1.5, 0., 0., 0., 70.],
            ],
        ),
    ];
    let mut data = tempfile::NamedTempFile::new().expect("temp");
    writeln!(data, "ID,TIME,DV,EVID,AMT,CMT,RATE,WT").expect("written");
    for (id, (_, rows)) in subjects.iter().enumerate() {
        for [t, dv, evid, amt, rate, wt] in *rows {
            let cmt = if *evid == 0.0 { 2 } else { 1 };
            writeln!(data, "{},{t},{dv},{evid},{amt},{cmt},{rate},{wt}", id + 1).expect("written");
        }
    }
    let pop = crate::read_nonmem_csv(data.path(), None, None).expect("data");
    assert_eq!(pop.subjects.len(), subjects.len());
    for out in [
        "CL/V*c*(1+c/V)^(CL/10)",
        "CL/V*c^1.3/(1+c^0.4)",
        "CL/V*c*(1+(c/V)^KA/(2^KA+(c/V)^KA))",
        "CL/V*c*(1+exp(-c/V))",
        "CL/V*c*log(2+c/V)",
        "CL/V*c*sqrt(1+c/V)",
        "CL/V*c*(1+0.2*exp(-TIME/10))",
        "CL/V*c*(1+0.2*exp(-TAD/10))",
    ] {
        for method in ["rk45", "vern7", "auto"] {
            let text = format!(
                "[parameters]\n  theta TCL(5,0.1,250)\n  theta TV(50,1,2500)\n  theta TKA(1.2,0.02,60)\n  \
                 omega ECL ~ 0.09\n  omega EV ~ 0.09\n  sigma S ~ 0.15 (sd)\n\
                 [individual_parameters]\n  CL = TCL*(WT/70)^0.75*exp(ECL)\n  V = TV*exp(EV)\n  KA = TKA\n\
                 [structural_model]\n  ode(obs_cmt=c, states=[d,c])\n\
                 [odes]\n  d/dt(d) = -KA*d\n  d/dt(c) = KA*d - {out}\n\
                 [scaling]\n  obs_scale = V\n[covariates]\n  WT continuous\n\
                 [error_model]\n  DV ~ proportional(S)\n\
                 [fit_options]\n  method = laplace\n  ode_method = {method}\n"
            );
            let model = crate::parser::model_parser::parse_model_string(&text).expect("model");
            for (one, (label, _)) in pop.subjects.iter().zip(&subjects) {
                let n = [1.0, 0.5, 2.0].map(|scale| {
                    let mut p = model.default_params.clone();
                    p.theta[0] *= scale;
                    memoised_ode_values(&model, std::slice::from_ref(one), &p)[0]
                });
                assert!(n.iter().sum::<usize>() > 0, "{label}, {out}, {method}: none memoised");
            }
        }
    }
}

/// A lagged closed-form model's plan value is the native walk's bits (`plan_value_bit_equal`),
/// so its solves memoise the fused value as the lag-free control of the same shape does; those of
/// a lagged `[odes]` model are checked against the native walk's.
#[test]
fn a_lagged_model_memoises_the_fused_value() {
    use std::path::Path;
    let puts = |mf: &str| {
        let model = crate::parser::model_parser::parse_model_file(Path::new(mf)).expect("model");
        let mut pop =
            crate::read_nonmem_csv(Path::new("data/one_cpt_oral_lagtime.csv"), None, None)
                .expect("data");
        pop.subjects.truncate(8);
        memoised_ode_values(&model, &pop.subjects, &model.default_params)
    };
    assert!(puts("examples/oral_with_lagtime.ferx")[1] > 0, "a lagged closed form");
    assert!(puts("examples/warfarin.ferx")[1] > 0, "the lag-free control");
    puts("examples/warfarin_ode_lagtime.ferx");
}

/// The effective model is decided at each evaluation, not once per solve: an IG solve that
/// starts in the closed form's domain and crosses into its ODE twin ([`ig_crossing_fixture`];
/// transit has no such crossing since #3258) memoises there what the twin's own walk returns.
#[test]
fn memo_holds_the_twins_values_once_a_solve_crosses_into_it() {
    for tvcl in [4.0_f64, 4.5] {
        let (m, subject) = ig_crossing_fixture(tvcl);
        let p = m.default_params.clone();
        let res = find_ebe(&m, &subject, &p, 200, 1e-6, None, None, 0);
        // The straddle: the solve starts in the closed form and ends in the twin.
        assert!(!crate::pk::absorption_flip_flop_at(&m, &subject, &p.theta, &vec![0.0; m.n_eta]));
        assert!(crate::pk::absorption_flip_flop_at(&m, &subject, &p.theta, res.eta.as_slice()));
        memoised_ode_values(&m, std::slice::from_ref(&subject), &p);
    }
}

/// The size of what the gate above avoids: at stiff thetas the plan's value differs from the
/// native objective in the last bits only (measured worst 2e-15 relative; bound with headroom).
#[test]
fn fused_value_gap_to_native_at_stiff_points_is_last_bits() {
    use std::path::Path;
    let (mf, df) = ("examples/mm_oral.ferx", "data/mm_oral.csv");
    let model = crate::parser::model_parser::parse_model_file(Path::new(mf)).expect("model");
    let pop = crate::read_nonmem_csv(Path::new(df), None, None).expect("data");
    let (mut n, mut n_bad) = (0usize, 0usize);
    let mut worst = 0.0_f64;
    for ts in [1.0, 3.0, 10.0, 0.3, 0.1] {
        let mut params = model.default_params.clone();
        for (k, th) in params.theta.iter_mut().enumerate() {
            *th *= if k % 2 == 0 { ts } else { 1.0 / ts };
        }
        for subj in pop.subjects.iter().take(20) {
            for scale in [0.0, 0.3, -0.5, 1.0, -1.5, 2.5] {
                let eta: Vec<f64> =
                    (0..model.n_eta).map(|k| scale * (1.0 + 0.1 * k as f64)).collect();
                let keys = model.error_spec.obs_keys(subj);
                let mult = model.ruv_obs_mult(subj, &params.theta);
                let mut v = PassExtras::default();
                analytic_eta_nll_value_gradient_with_schedule(
                    &model,
                    subj,
                    &params.theta,
                    &eta,
                    &params.omega,
                    &params.sigma.values,
                    model.residual_cov_at(&params),
                    None,
                    mult.as_deref(),
                    keys.as_ref(),
                    &mut Vec::new(),
                    &mut DVector::zeros(model.n_eta),
                    &mut DVector::zeros(model.n_eta),
                    None,
                    Some(&mut v),
                )
                .expect("in scope");
                let Some(v) = v.value else { continue };
                let want = individual_nll_into_prepared_with_schedule_frozen(
                    &model,
                    subj,
                    &params.theta,
                    &eta,
                    &params.omega,
                    &params.sigma.values,
                    model.residual_cov_at(&params),
                    &mut pk::EventPkParams::default(),
                    None,
                    keys.as_ref(),
                    mult.as_deref(),
                    &mut Vec::new(),
                    &mut DVector::zeros(eta.len()),
                    &mut DVector::zeros(eta.len()),
                    None,
                );
                assert!(v.is_finite() && want.is_finite());
                n += 1;
                n_bad += usize::from(v.to_bits() != want.to_bits());
                let gap = (v - want).abs() / (1.0 + want.abs());
                assert!(gap.is_finite());
                worst = worst.max(gap); // nan-ok: gap asserted finite above
            }
        }
    }
    eprintln!("{n} points, {n_bad} differ in bits, worst relative gap {worst:.3e}");
    assert!(n > 0 && worst < 1e-12, "fused value gap {worst:.3e}");
}

/// #2709: [`GuardStop`] counts exactly what the end-of-pass [`InnerLoopStats`] counts, and
/// stops at exactly the count `outer_optimizer::ebe_guard_rejects` rejects on. Each case is
/// one input that flips the answer from its neighbour.
mod guard_stop {
    use super::*;

    /// A subject with `n_obs` scored rows.
    fn subject(n_obs: usize) -> Subject {
        Subject { id: format!("S{n_obs}"), observations: vec![1.0; n_obs], ..Default::default() }
    }

    /// An EBE result with the given verdict.
    fn result(converged: bool, hard_reject: bool) -> EbeResult {
        EbeResult {
            eta: DVector::zeros(1),
            h_matrix: DMatrix::zeros(1, 1),
            fd_h_redone: false,
            terminal_hessian: None,
            converged,
            used_fallback: false,
            nm_polished: false,
            nll: 0.0,
            kappas: Vec::new(),
            hard_reject,
            screen_moved: false,
            twin_moved: false,
            kink_stall: false,
            iov_scan_moved: false,
            ipreds: None,
        }
    }

    #[test]
    fn the_fraction_arm_stops_one_past_the_threshold() {
        // 10 subjects at `max_unconverged_frac = 0.1`: the guard rejects 2 unconverged
        // (0.2 > 0.1), not 1 (0.1 is not > 0.1).
        let stop = GuardStop::new(10, 1, 0.1);
        stop.record(&subject(5), &result(false, false));
        assert!(!stop.stopped(), "1 of 10 is not past 0.1");
        stop.record(&subject(5), &result(true, false));
        assert!(!stop.stopped(), "a converged subject adds nothing");
        stop.record(&subject(5), &result(false, false));
        assert!(stop.stopped(), "2 of 10 is past 0.1");
        assert_eq!(stop.solved(), 3);
        let s = stop.observed_stats();
        assert_eq!((s.n_unconverged, s.n_start_rejected), (2, 0));
    }

    #[test]
    fn a_hard_rejection_stops_at_once_and_counts_without_the_min_obs_filter() {
        // A subject below `min_obs`, hard-rejected: the guard's hard-reject arm takes it,
        // whatever its row count; its unconverged flag does not count.
        let stop = GuardStop::new(10, 3, 0.5);
        stop.record(&subject(1), &result(false, true));
        assert!(stop.stopped());
        let s = stop.observed_stats();
        assert_eq!((s.n_unconverged, s.n_start_rejected), (0, 1));
    }

    #[test]
    fn an_unconverged_subject_below_min_obs_is_not_counted() {
        // `min_obs = 3`: the 2-row subjects are left out of the fraction, the 3-row one counts.
        let stop = GuardStop::new(4, 3, 0.0);
        stop.record(&subject(2), &result(false, false));
        stop.record(&subject(2), &result(false, false));
        assert!(!stop.stopped(), "below min_obs: not counted");
        assert_eq!(stop.observed_stats().n_unconverged, 0);
        stop.record(&subject(3), &result(false, false));
        assert!(stop.stopped(), "at min_obs: counted, 1 of 4 > 0.0");
    }

    #[test]
    fn a_negative_fraction_disables_the_fraction_arm_but_not_a_hard_rejection() {
        let stop = GuardStop::new(2, 1, -1.0);
        stop.record(&subject(5), &result(false, false));
        stop.record(&subject(5), &result(false, false));
        assert!(!stop.stopped(), "every subject unconverged, fraction arm off");
        stop.record(&subject(5), &result(false, true));
        assert!(stop.stopped(), "a hard rejection still rejects");
    }

    /// The token reproduces the end-of-pass guard verdict on any record sequence: once it
    /// has stopped, `ebe_guard_rejects` on the counts of *all* subjects rejects too
    /// (counts only grow), and a sequence that never stops it is one the guard accepts.
    #[test]
    fn its_verdict_matches_the_guard_on_the_whole_pass() {
        use crate::estimation::outer_optimizer::ebe_guard_rejects;
        let verdicts = [(true, false), (false, false), (false, true)];
        // Every 4-subject sequence of the three verdicts, at three thresholds.
        for frac in [0.0, 0.25, 0.5] {
            for code in 0..81usize {
                let seq: Vec<(bool, bool)> =
                    (0..4).map(|k| verdicts[(code / 3usize.pow(k)) % 3]).collect();
                let stop = GuardStop::new(4, 1, frac);
                let mut stopped_at = None;
                for (i, &(c, h)) in seq.iter().enumerate() {
                    stop.record(&subject(5), &result(c, h));
                    if stop.stopped() && stopped_at.is_none() {
                        stopped_at = Some(i);
                    }
                }
                let whole = InnerLoopStats {
                    n_unconverged: seq.iter().filter(|(c, _)| !c).count(),
                    n_start_rejected: seq.iter().filter(|(_, h)| *h).count(),
                    ..Default::default()
                };
                let rejects = ebe_guard_rejects(&whole, 4, -100.0, frac);
                assert_eq!(
                    stopped_at.is_some(),
                    rejects,
                    "frac {frac}, sequence {seq:?}: stopped at {stopped_at:?}, guard {rejects}"
                );
            }
        }
    }
}

/// `FERX_TIME_GRADIENTS` is read per fit, not once per process: a second fit in one session
/// follows the variable's value then (the first printed timings, the second's counters stayed
/// zero because the span flag was cached). Mutation: cache the flag in a `OnceLock` again ->
/// the second `arm` does not turn timing off / on.
#[test]
fn gradient_timing_follows_each_fits_reading_of_the_variable() {
    let t = GradientTimings::new();
    assert!(t.start().is_none(), "off until a fit arms it");
    assert!(t.arm(Some("1")));
    assert!(t.start().is_some());
    // The next fit reads the variable unset: no spans.
    assert!(!t.arm(None));
    assert!(t.start().is_none());
    // And set again, in either spelling.
    assert!(t.arm(Some("TRUE")));
    assert!(t.start().is_some());
    assert!(!t.arm(Some("0")));
    assert!(t.start().is_none());
}

/// The mode's predictions are handed back bit for bit from the walks kept per solve, also
/// where the search's last walk was another point (a trial beside the mode). Mutation: drop the kept walk's
/// read-back at the end of the solve -> `ipreds` is `None` for the solves counted below.
#[test]
fn the_kept_walk_returns_the_modes_predictions_bit_for_bit() {
    // Of the solves here only a plain search's has its last walk at a point other than its end.
    let _plain = crate::estimation::inner_optimizer::plain_metric();
    use std::path::Path;
    let model = crate::parser::model_parser::parse_model_file(Path::new("examples/mm_oral.ferx"))
        .expect("model");
    let pop = crate::read_nonmem_csv(Path::new("data/mm_oral.csv"), None, None).expect("data");
    let params = model.default_params.clone();
    let before = BEST_WALK_RESTORES.with(|c| c.get());
    let mut n_some = 0;
    for subj in pop.subjects.iter().take(8) {
        let r = find_ebe(&model, subj, &params, 500, 1e-8, None, None, 0);
        let Some(ip) = r.ipreds.as_ref() else {
            continue;
        };
        n_some += 1;
        let eta: Vec<f64> = r.eta.iter().copied().collect();
        let keys = model.error_spec.obs_keys(subj);
        let mult = model.ruv_obs_mult(subj, &params.theta);
        let mut want = Vec::new();
        let _ = individual_nll_into_prepared_with_schedule_frozen(
            &model,
            subj,
            &params.theta,
            &eta,
            &params.omega,
            &params.sigma.values,
            model.residual_cov_at(&params),
            &mut pk::EventPkParams::default(),
            None,
            keys.as_ref(),
            mult.as_deref(),
            &mut want,
            &mut DVector::zeros(eta.len()),
            &mut DVector::zeros(eta.len()),
            None,
        );
        assert_eq!(
            ip.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "subject {}: the mode's predictions",
            subj.id
        );
    }
    let restored = BEST_WALK_RESTORES.with(|c| c.get()) - before;
    eprintln!("{n_some} solves returned ipreds, {restored} from the kept walk");
    assert_eq!(n_some, 8, "every ODE solve hands its predictions back");
    assert!(restored > 0, "fixture: a solve whose last walk was another point");
}

/// The mode is kept whether it ties a point walked before it or one walked after it (#3042):
/// the tie the test above meets on macOS arm64 only, forced here on every platform. Mutations:
/// keep only the first of a tie (`<`) -> the first case fails; only the latest (`<=`) -> the
/// second fails; `held` reads slot 0 only -> the `held` assert fails; drop the guard on
/// non-finite and sentinel values -> the last three fail.
#[test]
fn kept_walks_hold_the_mode_on_either_side_of_a_tie() {
    use crate::stats::likelihood::SUBJECT_SENTINEL_NLL as S;
    let take = |walks: &[([f64; 1], f64)], mode: f64| {
        let mut kept = KeptWalks::default();
        for (e, v) in walks {
            kept.offer(e, *v, &[e[0] * 10.0]);
        }
        kept.take_at(&[mode], 1)
    };
    let (a, m, b) = (([1.0], 2.0), ([2.0], 2.0), ([3.0], 2.0));
    assert_eq!(take(&[a, m], 2.0), Some(vec![20.0]), "the mode ties an earlier point");
    assert_eq!(take(&[m, b], 2.0), Some(vec![20.0]), "a later trial ties the mode");
    assert_eq!(take(&[m, ([5.0], f64::NAN)], 2.0), Some(vec![20.0]), "NaN is never kept");
    assert_eq!(take(&[([5.0], f64::NAN), m], 2.0), Some(vec![20.0]), "NaN does not block");
    let inf = ([6.0], f64::NEG_INFINITY);
    assert_eq!(take(&[inf, m], 2.0), Some(vec![20.0]), "-inf is never kept");
    assert_eq!(take(&[([5.0], S), ([6.0], S)], 6.0), None, "the sentinel is never kept");
    let mut kept = KeptWalks::default();
    kept.offer(&[2.0], 2.0, &[20.0]);
    kept.offer(&[3.0], 2.0, &[30.0]);
    assert_eq!(kept.held(&[3.0]), Some(2.0), "`held` reads the tie slot");
}

/// A point walked before is not integrated again, unless its walk kept an unfinished segment or a
/// clamped step, or abandoned a timeline: the finite-difference gradient decides on the first two
/// and the fit reports the third, so each is met at every pass. Mutations: hold every walk, or
/// those of any one of the three -> its case fails; hold none -> the first; drop the
/// bound -> the length; hold a linear model's -> the last assert.
#[test]
fn a_clean_walk_is_held_and_an_unfinished_one_is_not() {
    use crate::ode::solver::{record_to_stats_sink, with_solver_stats, OdeSolverStats};
    let parse = |f: &str| {
        crate::parser::model_parser::parse_model_file(std::path::Path::new(f)).expect("parses")
    };
    let [model, linear] = ["examples/mm_oral.ferx", "examples/two_cpt_iv_ode.ferx"].map(parse);
    let clean = OdeSolverStats::default();
    let unfinished = OdeSolverStats { unfinished_segments: 1, ..clean };
    let clamped = OdeSolverStats { min_step_clamped_steps: 1, ..clean };
    let abandoned = OdeSolverStats { abandoned_non_finite_timeline: 1, ..clean };
    for (stats, runs) in [(clean, 1), (unfinished, 2), (clamped, 2), (abandoned, 2)] {
        let (walked, n) = (Walked::default(), std::cell::Cell::new(0));
        let at = |e: f64| {
            with_solver_stats(|| {
                walked.or_walk(&model, &Subject::default(), &[e], || {
                    n.set(n.get() + 1);
                    record_to_stats_sink(&stats);
                    3.0 + e
                })
            })
        };
        let (first, again) = (at(0.0), at(0.0));
        assert_eq!((first.0, again.0, n.get()), (3.0, 3.0, runs));
        assert_eq!(again.1.kept_unfinished_segments(), stats.kept_unfinished_segments());
        assert_eq!(again.1.kept_clamped_steps(), stats.kept_clamped_steps());
        assert_eq!(again.1.abandoned_non_finite_timeline, stats.abandoned_non_finite_timeline);
        at(-0.0);
        assert_eq!(n.get(), runs + 1, "another point, to the bit");
    }
    let walked = Walked::default();
    for i in 0..Walked::MAX + 5 {
        assert_eq!(walked.or_walk(&model, &Subject::default(), &[i as f64], || i as f64), i as f64);
    }
    assert_eq!(walked.0.borrow().len(), Walked::MAX);
    let walked = Walked::default();
    walked.or_walk(&linear, &Subject::default(), &[0.0], || 1.0);
    assert!(walked.0.borrow().is_empty(), "an exact linear value drives no solver");
}

/// A subject with no observations (doses only) has a prior-only inner problem and no data term
/// to differentiate: it is not a finite-difference subject, and the warning must not count it
/// (reported on #2939's benchmark: "N of M subjects use finite-difference inner gradients" with N
/// exactly the dose-only subjects). The data is the reporter's reprex. Mutation: drop the
/// no-observation guard in `subject_inner_runs_fd` -> the warning reads "1 of 2 subjects".
#[test]
fn a_dose_only_subject_is_not_counted_as_finite_differences() {
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(1.0, 0.01, 100.0)\n  theta TVV1(20.0, 1.0, 500.0)\n  \
         theta TVQ(2.0, 0.01, 100.0)\n  theta TVV2(40.0, 1.0, 1000.0)\n  \
         omega ETA_CL ~ 0.09\n  omega ETA_V1 ~ 0.09\n  sigma PROP ~ 0.1 (sd)\n\
         [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V1 = TVV1 * exp(ETA_V1)\n  \
         Q = TVQ\n  V2 = TVV2\n\
         [structural_model]\n  pk two_cpt_iv(cl=CL, v1=V1, q=Q, v2=V2)\n\
         [error_model]\n  DV ~ proportional(PROP)\n",
    )
    .expect("model parses");
    let dir = std::env::temp_dir().join(format!("ferx-dose-only-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let csv = dir.join("d.csv");
    std::fs::write(
        &csv,
        "ID,TIME,EVID,MDV,DV,AMT,RATE,CMT\n1,0,1,1,0,1000,1000,1\n1,4,0,0,20,0,0,1\n\
         1,10,0,0,10,0,0,1\n2,0,1,1,0,1000,1000,1\n2,12,1,1,0,1000,1000,1\n",
    )
    .unwrap();
    let pop = crate::io::datareader::read_nonmem_csv(&csv, None, None).expect("data reads");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(pop.subjects.len(), 2, "fixture precondition: two subjects");
    assert!(
        pop.subjects[1].obs_times.is_empty() && pop.subjects[1].obs_records.is_empty(),
        "fixture precondition: subject 2 has no observations"
    );
    let theta = &model.default_params.theta;
    assert_eq!(fd_fallback_warning(&model, &pop, theta), None);
    // The observed subject alone stays analytic (the control: the warning reads the route).
    assert!(!subject_inner_runs_fd(&model, &pop.subjects[0], theta, &[0.0, 0.0]));
}

/// A whole dense-BFGS solve at `n = BFGS_SMALL_DIM` (in-place update) and at `n = BFGS_SMALL_DIM
/// + 1` (the operand-matrix buffers) is bit-identical to the same solve forced down the
/// operand-matrix path (the pre-change implementation): every objective value the line search
/// sees, and the minimiser. Mutation: route `n = BFGS_SMALL_DIM + 1` to the in-place update
/// (`n > BFGS_SMALL_DIM + 1`) → its `rs[i]` / the update's debug assertion fails; change a
/// term's order in `bfgs_update_small` → the `n = 5` trace differs.
#[test]
fn a_dense_bfgs_solve_matches_the_operand_matrix_update_either_side_of_the_small_width() {
    let solve = |n: usize, force: bool| {
        FORCE_BFGS_BUFFERS.with(|f| f.set(force));
        let trace = std::cell::RefCell::new(Vec::<u64>::new());
        let f = |x: &[f64]| {
            let v: f64 = (0..x.len())
                .map(|i| {
                    let nxt = x[(i + 1) % x.len()];
                    (1.0 - x[i]).powi(2) + 5.0 * (nxt - x[i] * x[i]).powi(2) + 0.1 * x[i] * nxt
                })
                .sum();
            trace.borrow_mut().push(v.to_bits());
            v
        };
        let grad = |x: &[f64]| {
            let n = x.len();
            let mut g = vec![0.0; n];
            for i in 0..n {
                let j = (i + 1) % n;
                let r = x[j] - x[i] * x[i];
                g[i] += -2.0 * (1.0 - x[i]) - 20.0 * r * x[i] + 0.1 * x[j];
                g[j] += 10.0 * r + 0.1 * x[i];
            }
            g
        };
        let mut x: Vec<f64> = (0..n).map(|i| -0.8 + 0.37 * i as f64).collect();
        let ok =
            dense_bfgs_core(&f, &grad, &mut x, n, 200, 1e-10, None, None, None, &|_| false, false);
        FORCE_BFGS_BUFFERS.with(|f| f.set(false));
        (ok, x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), trace.into_inner())
    };
    for n in [BFGS_SMALL_DIM, BFGS_SMALL_DIM + 1] {
        let (ok, x, trace) = solve(n, false);
        let (ok_ref, x_ref, trace_ref) = solve(n, true);
        assert!(trace.len() > 10, "n={n}: fixture runs several BFGS updates");
        assert_eq!(ok, ok_ref, "n={n}");
        assert_eq!(trace, trace_ref, "n={n}: the objective sequence");
        assert_eq!(x, x_ref, "n={n}: the minimiser");
    }
}

/// The in-place dense BFGS update ([`bfgs_update_small`]) and direction ([`neg_gemv`]) are the
/// operations `nalgebra`'s `mul_to` / `gemv` ran before, bit for bit: every width up to
/// [`BFGS_SMALL_DIM`] (the update) and beyond it (the direction), on values with mixed signs and
/// magnitudes so a reordered sum or a dropped rounding shows. Mutation: add the terms of a
/// product in reverse column order, or fold `eye − p` to `−p` off the diagonal (it differs in
/// the sign of a zero) → the compared bits differ.
#[test]
fn small_bfgs_update_and_direction_match_nalgebra_bit_for_bit() {
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        // Mixed signs, magnitudes over several decades, and the odd exact zero.
        let u = (seed >> 11) as f64 / (1u64 << 53) as f64;
        if seed % 17 == 0 {
            0.0
        } else {
            (u - 0.5) * 10f64.powi((seed % 7) as i32 - 3)
        }
    };
    for n in 1..=8usize {
        for _ in 0..200 {
            let h = DMatrix::from_fn(n, n, |_, _| next());
            let g: Vec<f64> = (0..n).map(|_| next()).collect();
            // The direction.
            let mut want = DVector::zeros(n);
            want.gemv(-1.0, &h, &DVector::from_column_slice(&g), 0.0);
            let mut got = vec![0.0; n];
            neg_gemv(&h, &g, &mut got);
            for i in 0..n {
                assert_eq!(got[i].to_bits(), want[i].to_bits(), "direction n={n} i={i}");
            }
            if n > BFGS_SMALL_DIM {
                continue;
            }
            // The update, against the operand-matrix form it replaced.
            let s: Vec<f64> = (0..n).map(|_| next()).collect();
            let y: Vec<f64> = (0..n).map(|_| next()).collect();
            let rho = 1.0 / next().max(1e-3);
            let (s_vec, y_vec) = (DVector::from_column_slice(&s), DVector::from_column_slice(&y));
            let eye = DMatrix::identity(n, n);
            let mut upd = BfgsUpdateBuffers::new(n);
            let mut h_ref = h.clone();
            upd.rs.copy_from(&s_vec);
            upd.rs *= rho;
            upd.ry.copy_from(&y_vec);
            upd.ry *= rho;
            upd.yt.tr_copy_from(&y_vec);
            upd.st.tr_copy_from(&s_vec);
            upd.rs.mul_to(&upd.yt, &mut upd.outer_a);
            upd.ry.mul_to(&upd.st, &mut upd.outer_b);
            upd.left.copy_from(&eye);
            upd.left -= &upd.outer_a;
            upd.right.copy_from(&eye);
            upd.right -= &upd.outer_b;
            upd.left.mul_to(&h_ref, &mut upd.t);
            upd.t.mul_to(&upd.right, &mut h_ref);
            upd.rs.mul_to(&upd.st, &mut upd.outer_a);
            h_ref += &upd.outer_a;
            let mut h_new = h.clone();
            bfgs_update_small(&mut h_new, &s, &y, rho);
            for (a, b) in h_new.iter().zip(h_ref.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "update n={n}");
            }
        }
    }
}

/// #3004: a parsed non-Gaussian endpoint always carries its dual-evaluable program, and the
/// program evaluates the same function as the `f64` closure (value equality, per kind). The
/// fixtures read a data covariate and an `[individual_parameters]` value beside θ / η, so a
/// binder that drops either to a constant disagrees with the closure here. The model reports
/// and takes the exact route, and the exact inner gradient matches a central FD of
/// `individual_nll`.
#[cfg(feature = "markov")]
mod endpoint_programs_are_total {
    use super::*;
    use crate::types::{EndpointLikelihood, EventType, ObsRecord};

    /// A data-covariate term (`X = 1.3` on the fixtures' subjects).
    const EPS: &str = "X * 0.4";

    fn parse(src: &str) -> CompiledModel {
        crate::parser::model_parser::parse_model_string(src).expect("parse")
    }

    fn discrete_subject(cmt: usize, states: &[(f64, usize)]) -> Subject {
        Subject {
            id: "1".into(),
            obs_records: states
                .iter()
                .map(|&(time, state)| ObsRecord::DiscreteState { time, raw_time: time, state, cmt })
                .collect(),
            covariates: [("X".to_string(), 1.3)].into_iter().collect(),
            ..Default::default()
        }
    }

    fn tte_subject() -> Subject {
        Subject {
            id: "1".into(),
            obs_records: vec![ObsRecord::Event {
                time: 7.0,
                event_type: EventType::Exact,
                entry_time: 0.0,
                cmt: 3,
            }],
            covariates: [("X".to_string(), 1.3)].into_iter().collect(),
            ..Default::default()
        }
    }

    /// The endpoint-only inner gradient (prior + the one data term).
    fn analytic_grad(model: &CompiledModel, s: &Subject, eta: &[f64]) -> Option<Vec<f64>> {
        let p = &model.default_params;
        let keys = model.error_spec.obs_keys(s);
        super::super::analytic_eta_nll_gradient_with_schedule(
            model,
            s,
            &p.theta,
            eta,
            &p.omega,
            &p.sigma.values,
            model.residual_cov_at(p),
            None,
            None,
            keys.as_ref(),
            &mut Vec::new(),
            &mut nalgebra::DVector::zeros(model.n_eta),
            &mut nalgebra::DVector::zeros(model.n_eta),
            None,
        )
    }

    /// The route the model reports and the subject takes, and the gradient against FD.
    fn assert_served_and_matches_fd(model: &CompiledModel, s: &Subject, etas: &[&[f64]]) {
        assert!(
            super::super::non_gaussian_endpoints_served(model),
            "model-level: every endpoint has an exact channel"
        );
        assert!(super::super::analytic_inner_grad_supported_model(model));
        assert!(super::super::analytic_inner_grad_supported(model, s));
        let p = &model.default_params;
        for eta in etas {
            let g = analytic_grad(model, s, eta).expect("served exactly");
            let nll = |e: &[f64]| {
                crate::stats::likelihood::individual_nll(
                    model,
                    s,
                    &p.theta,
                    e,
                    &p.omega,
                    &p.sigma.values,
                )
            };
            for k in 0..eta.len() {
                let (mut ep, mut em) = (eta.to_vec(), eta.to_vec());
                ep[k] += 1e-6;
                em[k] -= 1e-6;
                let fd = (nll(&ep) - nll(&em)) / 2e-6;
                assert!(g[k].is_finite() && fd.is_finite());
                assert!(
                    (g[k] - fd).abs() < 1e-6,
                    "η = {eta:?} axis {k}: exact {} vs FD {fd}",
                    g[k]
                );
            }
        }
    }

    #[test]
    fn binary_reads_a_covariate() {
        let model = parse(&format!(
            "[parameters]\n  theta TH0(-0.3, -10.0, 10.0)\n  omega ETA_I ~ 0.3\n\
             [binary_model]\n  cmt = 3\n  logit = TH0 + ETA_I + {EPS}\n"
        ));
        let s = discrete_subject(3, &[(0.5, 0), (1.0, 1), (2.0, 1), (3.0, 0)]);
        let EndpointLikelihood::Binary { lp_fn, lp_program, .. } = &model.endpoints[&3] else {
            panic!("binary")
        };
        let theta = &model.default_params.theta;
        let eta = [0.2];
        let want = lp_fn(theta, &eta, &s.covariates);
        let got = lp_program.as_ref().expect("program").eval_g(theta, &eta, &s.covariates);
        assert!((got.expect("width ok")[0] - want).abs() < 1e-15);
        assert_served_and_matches_fd(&model, &s, &[&[0.0], &[0.3]]);
    }

    #[test]
    fn dtmm_reads_a_covariate() {
        let model = parse(&format!(
            "[parameters]\n  theta A_AS(-0.8, -6.0, 3.0)\n  theta A_SA(-1.3, -6.0, 3.0)\n  \
             omega ETA_AS ~ 0.3\n[markov_model]\n  type = dtmm\n  cmt = 5\n  \
             states = [awake=0, asleep=1]\n  \
             transition awake -> asleep = inv_logit(A_AS + ETA_AS + {EPS})\n  \
             transition asleep -> awake = inv_logit(A_SA)\n"
        ));
        let s = discrete_subject(5, &[(0.0, 0), (1.0, 0), (2.0, 1), (3.0, 1), (4.0, 0)]);
        let EndpointLikelihood::Dtmm { prob_fn, prob_program, .. } = &model.endpoints[&5] else {
            panic!("dtmm")
        };
        let theta = &model.default_params.theta;
        let eta = [0.2];
        let want = prob_fn(theta, &eta, &s.covariates);
        let got = prob_program
            .as_ref()
            .expect("program")
            .eval_g(theta, &eta, &s.covariates)
            .expect("width ok");
        assert_eq!(got.len(), want.len());
        // Bytecode against the tree walk: equal to the last bit or two, not pinned bitwise.
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-15, "{g} vs {w}");
        }
        assert_served_and_matches_fd(&model, &s, &[&[0.0], &[0.3]]);
    }

    #[test]
    fn ctmm_reads_a_covariate() {
        let model = parse(&format!(
            "[parameters]\n  theta LQ01(-0.7, -6.0, 3.0)\n  theta LQ10(-1.2, -6.0, 3.0)\n  \
             omega ETA_Q ~ 0.1\n[markov_model]\n  type = ctmm\n  cmt = 5\n  \
             states = [awake=0, asleep=1]\n  \
             transition awake -> asleep = exp(LQ01 + ETA_Q) + {EPS}\n  \
             transition asleep -> awake = exp(LQ10)\n"
        ));
        let s = discrete_subject(5, &[(0.0, 0), (1.0, 0), (2.3, 1), (3.1, 1), (5.0, 0)]);
        let EndpointLikelihood::Ctmm { generator_fn, generator_program, .. } = &model.endpoints[&5]
        else {
            panic!("ctmm")
        };
        let theta = &model.default_params.theta;
        let eta = [0.2];
        let want = generator_fn(theta, &eta, &s.covariates, &[]);
        // The closure's generator is column-major, the program's row-major twin is its transpose.
        let got = generator_program
            .as_ref()
            .expect("program")
            .eval_generator_colmajor_g(theta, &eta, &s.covariates)
            .expect("width ok");
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-14, "{g} vs {w}");
        }
        assert_served_and_matches_fd(&model, &s, &[&[0.0], &[0.3]]);
    }

    #[test]
    fn tte_hazard_reads_a_covariate() {
        let model = parse(&format!(
            "[parameters]\n  theta TL(-2.0, -8.0, 3.0)\n  omega ETA_L ~ 0.3\n\
             [event_model]\n  cmt = 3\n  family = exponential\n  \
             scale = exp(TL + ETA_L) + {EPS}\n"
        ));
        let s = tte_subject();
        let EndpointLikelihood::Tte {
            hazard: crate::types::HazardSpec::Analytic { param_fn, .. },
            hazard_program,
            ..
        } = &model.endpoints[&3]
        else {
            panic!("tte")
        };
        let theta = &model.default_params.theta;
        let eta = [0.2];
        let want = param_fn(theta, &eta, &s.covariates);
        let got = hazard_program
            .as_ref()
            .expect("program")
            .eval_g(theta, &eta, &s.covariates)
            .expect("width ok");
        assert!((got[0] - want[0]).abs() < 1e-15);
        assert_served_and_matches_fd(&model, &s, &[&[0.0], &[0.3]]);
    }

    /// The same through an `[individual_parameters]` value, the one place a `Variable` leaf
    /// reaches an endpoint expression.
    #[test]
    fn tte_hazard_through_an_individual_parameter() {
        let model = parse(&format!(
            "[parameters]\n  theta TL(-2.0, -8.0, 3.0)\n  theta DC(0.2, 0.01, 5.0)\n  \
             theta DV(5.0, 0.1, 50.0)\n  omega ETA_L ~ 0.3\n  sigma S ~ 0.1\n\
             [individual_parameters]\n  LAM = exp(TL + ETA_L) + {EPS}\n  CL = DC\n  V = DV\n\
             [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\
             [error_model]\n  DV ~ additive(S)\n\
             [event_model]\n  cmt = 3\n  family = exponential\n  scale = LAM\n"
        ));
        let s = tte_subject();
        let EndpointLikelihood::Tte {
            hazard: crate::types::HazardSpec::Analytic { param_fn, .. },
            hazard_program,
            ..
        } = &model.endpoints[&3]
        else {
            panic!("tte")
        };
        let theta = &model.default_params.theta;
        let eta = [0.2];
        let want = param_fn(theta, &eta, &s.covariates);
        let got = hazard_program
            .as_ref()
            .expect("program")
            .eval_g(theta, &eta, &s.covariates)
            .expect("width ok");
        assert!((want[0] - ((theta[0] + 0.2).exp() + 0.52)).abs() < 1e-14);
        assert!((got[0] - want[0]).abs() < 1e-15);
        assert_served_and_matches_fd(&model, &s, &[&[0.0], &[0.3]]);
    }
}

/// The gradient pass's value stands for the native objective only where it is that, bit for bit:
/// under fixed event times, a forcing window that moves included, and not under a steady state, a
/// lag or an infusion whose end moves (measured without the rule: off by 5e-5, 9e-13).
/// Mutation: `fixed_timeline` answering `true`.
#[test]
fn a_gradient_pass_scores_for_the_objective_only_on_a_fixed_timeline() {
    let model = |given: &str, input: &str| {
        crate::parser::model_parser::parse_model_string(&format!(
            "[parameters]\n  theta TVCL(10.0, 1.0, 100.0)\n  theta TVV(50.0, 5.0, 500.0)\n  \
             theta TVX(0.7, 0.01, 8.0)\n  omega ETA_CL ~ 0.09\n  omega ETA_X ~ 0.02\n  \
             sigma PROP_ERR ~ 0.1 (sd)\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  \
             V = TVV\n  X = TVX * exp(ETA_X)\n{given}[structural_model]\n  \
             ode(obs_cmt=central, states=[central])\n[odes]\n  \
             d/dt(central) = {input} - (CL/V) * central / (1 + central / 900)\n[scaling]\n  \
             obs_scale = V\n[error_model]\n  DV ~ proportional(PROP_ERR)\n"
        ))
        .unwrap()
    };
    let bolus = DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0);
    let infusion = DoseEvent::new(0.0, 100.0, 1, 25.0, false, 0.0);
    let steady = DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0);
    let modeled = DoseEvent::modeled(0.0, 100.0, 1, false, 0.0, RateMode::ModeledDuration);
    for (label, given, input, dose, fixed) in [
        ("bolus", "", "0", bolus.clone(), true),
        ("infusion", "", "0", infusion.clone(), true),
        ("bolus under F", "  F1 = X\n", "0", bolus.clone(), true),
        ("window", "", "zero_order(dur=X)", bolus.clone(), true),
        ("steady state", "", "0", steady, false),
        ("lag", "  ALAG1 = X\n", "0", bolus.clone(), false),
        ("route lag", "", "zero_order(dur=V, lag=X)", bolus, false),
        ("infusion under F", "  F1 = X\n", "0", infusion, false),
        ("modelled duration", "  D1 = X\n", "0", modeled, false),
    ] {
        let m = model(given, input);
        let times = [0.4, 1.0, 3.0, 4.6, 6.0, 9.0, 11.9, 13.0, 15.0, 17.5, 20.0, 24.0];
        let subj = Subject {
            id: "1".into(),
            doses: vec![dose, DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0)],
            obs_times: times.to_vec(),
            observations: (0..times.len()).map(|j| 1.0 + 0.1 * j as f64).collect(),
            obs_cmts: vec![1; times.len()],
            cens: vec![0; times.len()],
            ..Default::default()
        };
        let p = &m.default_params;
        let (mut taken, mut worst) = (0, 0.0f64);
        for k in 0..40 {
            let e: Vec<f64> = (0..2).map(|i| 0.25 * ((5 * k + 11 * i + 1) as f64).sin()).collect();
            let native = crate::stats::likelihood::individual_nll(
                &m,
                &subj,
                &p.theta,
                &e,
                &p.omega,
                &p.sigma.values,
            );
            let mut x = PassExtras::default();
            let pass = || {
                analytic_eta_nll_value_gradient_with_schedule(
                    &m,
                    &subj,
                    &p.theta,
                    &e,
                    &p.omega,
                    &p.sigma.values,
                    m.residual_cov_at(p),
                    None,
                    None,
                    m.error_spec.obs_keys(&subj).as_ref(),
                    &mut Vec::new(),
                    &mut DVector::zeros(2),
                    &mut DVector::zeros(2),
                    None,
                    Some(&mut x),
                )
            };
            let (g, is_native) = EvalRoute::at(&m, &subj, &p.theta, &e).value_is_native(pass);
            assert!(g.is_some() && native.is_finite(), "{label}");
            let v = x.value.expect("a value");
            let gap = (v - native).abs() / native.abs();
            assert!(gap.is_finite(), "{label}");
            worst = worst.max(gap);
            if is_native {
                taken += 1;
                assert_eq!(v.to_bits(), native.to_bits(), "{label} at {e:?}");
            }
        }
        eprintln!("{label}: {taken} of 40 taken, worst gap {worst:.1e}");
        assert_eq!(taken, if fixed { 40 } else { 0 }, "{label}");
    }
}
