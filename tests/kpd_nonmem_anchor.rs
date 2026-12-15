//! NONMEM anchors for K-PD models (#2970).
//!
//! A K-PD (kinetic-pharmacodynamic) model fits response-time data without drug
//! concentrations: the dose goes into a virtual compartment whose amount drives the
//! response. ferx needs no K-PD feature for it. The linear form is a closed-form
//! `one_cpt_iv` with `V` fixed to 1 plus a Form C readout; the nonlinear form is an
//! `[odes]` model with an `init(...)` baseline. These anchors check that both fit the
//! way NONMEM fits them. The equivalences between the forms (closed form against its
//! ODE twin, EDK50 against A50) are pinned in `tests/kpd_models.rs`.
//!
//! ## The kit (`nonmem_anchor/`)
//!
//! - **Design** (`make_kpd_templates.py`, stdlib, deterministic): 36 subjects in
//!   three dose groups (10, 30 and 100 mg, 12 each), two IV boluses into the virtual
//!   compartment, responses only, none on a dose time. The second dose lands on a
//!   residual amount, so the dose event is not degenerate on its incoming side.
//! - **Data**: DV comes from **NONMEM's own `$SIMULATION`** (`kpd_*_sim.ctl`, seed
//!   2970), not from ferx; `kpd_from_sim.py` writes `kpd_linear.csv` and
//!   `kpd_nonlinear_idr.csv`. The shipped examples fit byte-identical copies in
//!   `data/` (pinned below).
//! - **Linear K-PD** (`kpd_linear.ctl`, ferx twin `examples/kpd_linear_emax.ferx`):
//!   ADVAN1 with `CL = KDE`, `V = 1`; `E = E0 + EMAX·KDE·A/(EDK50 + KDE·A)`.
//! - **Nonlinear K-PD** (`kpd_nonlinear_idr.ctl`, ferx twin
//!   `examples/kpd_nonlinear_a50.ferx`): ADVAN13, Michaelis-Menten virtual
//!   compartment with `KM*` fixed to 1, inhibiting the production of a turnover
//!   response through `A/(A50 + A)` (Ooi et al. 2020). The response starts at its
//!   baseline `R(0) = KIN/KOUT` (`A_0(2)` in NONMEM, `init(resp)` in ferx), so
//!   neither side of a dose sees a zero state.
//! - **Reference** (`results/kpd_*.{nm.json,ext,phi}`): NONMEM 7.5.1 FOCEI
//!   (`INTERACTION`, `$COV MATRIX=R`) from starts deliberately off the truth. Both
//!   runs stop with `ROUNDING ERRORS (ERROR=134)`, the usual outcome on a perfectly
//!   specified simulated fit. The linear run's `$COV` succeeds; the nonlinear one's
//!   aborts, so no nonlinear SEs are anchored.
//!
//! ## Result
//!
//! | | ferx | NONMEM 7.5.1 |
//! |---|---|---|
//! | **linear** OFV | 1157.962888 | 1157.962898 |
//! | TVKDE / TVE0 / TVEMAX / TVEDK50 | 0.103499 / 50.5379 / 39.2300 / 1.85562 | 0.103501 / 50.5376 / 39.2300 / 1.85566 |
//! | ω² KDE / E0 / EDK50 | 0.059937 / 0.069045 / 0.146796 | 0.059908 / 0.069041 / 0.147043 |
//! | σ (SD) | 1.959697 | 1.959650 |
//! | **nonlinear** OFV | 2011.928025 | 2011.928413 |
//! | TVVMAX / TVA50 / TVBASE | 1.04215 / 8.70409 / 100.231 | 1.04232 / 8.70613 / 100.198 |
//! | TVKOUT / TVIMAX | 0.098822 / 0.783471 | 0.098816 / 0.783503 |
//! | ω² VMAX / A50 / BASE | 0.093357 / 0.058877 / 0.041432 | 0.093362 / 0.058491 / 0.041432 |
//! | σ (SD) | 3.082758 | 3.083039 |
//!
//! At NONMEM's final estimates ferx's objective is within 1.4e-7 (linear) and 9.2e-6
//! (nonlinear) of NONMEM's, and every EBE within 4e-6. The nonlinear example pins
//! `ode_reltol = 1e-8`: at the default 1e-4 its objective is 0.0116 high. The free fits
//! take 0.03 s and 0.3 s. The measured gaps are recorded next to each assertion.

use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::types::FitResult;
use ferx_core::{fit, read_nonmem_csv, EstimationMethod, FitOptions};
use std::path::Path;

struct Anchor {
    model_file: &'static str,
    nm_data: &'static str,
    ferx_data: &'static str,
    phi: &'static str,
    /// `(line in the model file, the same line at NONMEM's final estimate)`.
    swaps: &'static [(&'static str, &'static str)],
}

/// NONMEM 7.5.1, `results/kpd_linear.ext`'s `-1000000000` row.
const LIN_OFV: f64 = 1157.96289776666;
const LIN_THETA: [f64; 4] = [0.103501, 50.5376, 39.2300, 1.85566];
const LIN_OMEGA: [f64; 3] = [0.0599077, 0.0690413, 0.147043];
const LIN_SIGMA_VAR: f64 = 3.84023;
/// SEs, `-1000000001` row (`$COV MATRIX=R`); the residual one is the `-1000000005`
/// (SE of the SD) row, to match ferx's SD-scale report.
const LIN_SE_THETA: [f64; 4] = [6.30895e-3, 2.27450, 1.59548, 0.175286];
const LIN_SE_OMEGA: [f64; 3] = [2.16437e-2, 1.66857e-2, 8.28348e-2];
const LIN_SE_SIGMA_SD: f64 = 8.73789e-2;

const LINEAR: Anchor = Anchor {
    model_file: "examples/kpd_linear_emax.ferx",
    nm_data: "nonmem_anchor/kpd_linear.csv",
    ferx_data: "data/kpd_linear_emax.csv",
    phi: "nonmem_anchor/results/kpd_linear.phi",
    swaps: &[
        ("theta TVKDE(0.05, 0.001, 10)", "theta TVKDE(0.103501, 0.001, 10)"),
        ("theta TVE0(40, 1, 500)", "theta TVE0(50.5376, 1, 500)"),
        ("theta TVEMAX(30, 0.1, 500)", "theta TVEMAX(39.2300, 0.1, 500)"),
        ("theta TVEDK50(4, 0.01, 100)", "theta TVEDK50(1.85566, 0.01, 100)"),
        ("omega ETA_KDE   ~ 0.05", "omega ETA_KDE   ~ 0.0599077"),
        ("omega ETA_E0    ~ 0.05", "omega ETA_E0    ~ 0.0690413"),
        ("omega ETA_EDK50 ~ 0.05", "omega ETA_EDK50 ~ 0.147043"),
        ("sigma ADD ~ 9 (variance)", "sigma ADD ~ 3.84023 (variance)"),
    ],
};

/// NONMEM 7.5.1, `results/kpd_nonlinear_idr.ext`'s `-1000000000` row.
const NL_OFV: f64 = 2011.92841261927;
const NL_THETA: [f64; 5] = [1.04232, 8.70613, 100.198, 0.0988163, 0.783503];
const NL_OMEGA: [f64; 3] = [0.0933616, 0.0584906, 0.0414318];
const NL_SIGMA_VAR: f64 = 9.50513;

const NONLINEAR: Anchor = Anchor {
    model_file: "examples/kpd_nonlinear_a50.ferx",
    nm_data: "nonmem_anchor/kpd_nonlinear_idr.csv",
    ferx_data: "data/kpd_nonlinear_a50.csv",
    phi: "nonmem_anchor/results/kpd_nonlinear_idr.phi",
    swaps: &[
        ("theta TVVMAX(0.7, 0.01, 100)", "theta TVVMAX(1.04232, 0.01, 100)"),
        ("theta TVA50(6, 0.1, 1000)", "theta TVA50(8.70613, 0.1, 1000)"),
        ("theta TVBASE(80, 1, 1000)", "theta TVBASE(100.198, 1, 1000)"),
        ("theta TVKOUT(0.15, 0.001, 10)", "theta TVKOUT(0.0988163, 0.001, 10)"),
        ("theta TVIMAX(0.6, 0.01, 1)", "theta TVIMAX(0.783503, 0.01, 1)"),
        ("omega ETA_VMAX ~ 0.05", "omega ETA_VMAX ~ 0.0933616"),
        ("omega ETA_A50  ~ 0.05", "omega ETA_A50  ~ 0.0584906"),
        ("omega ETA_BASE ~ 0.05", "omega ETA_BASE ~ 0.0414318"),
        ("sigma ADD ~ 16 (variance)", "sigma ADD ~ 9.50513 (variance)"),
    ],
};

impl Anchor {
    fn source(&self) -> String {
        std::fs::read_to_string(self.model_file).expect("anchor model file")
    }

    /// The ferx twin with its initial estimates replaced by NONMEM's final ones. Each
    /// replaced line is asserted present, so an edit to the example cannot silently
    /// leave a parameter at its starting value.
    fn source_at_nonmem_optimum(&self) -> String {
        let mut out = self.source();
        for (from, to) in self.swaps {
            assert_eq!(out.matches(from).count(), 1, "anchor model line not found: {from}");
            out = out.replace(from, to);
        }
        out
    }

    /// Fits `src` on the example's data, after pinning that data byte-equal to the copy
    /// NONMEM fitted. `outer_maxiter = Some(0)` evaluates once at the model's values.
    fn fit(&self, src: &str, outer_maxiter: Option<usize>, covariance: bool) -> FitResult {
        let nm = std::fs::read_to_string(self.nm_data).expect("NONMEM's copy of the data");
        let ferx = std::fs::read_to_string(self.ferx_data).expect("the example's copy");
        assert_eq!(nm, ferx, "{} and {} have diverged", self.nm_data, self.ferx_data);

        let model = parse_full_model(src).expect("anchor model must parse").model;
        let pop = read_nonmem_csv(Path::new(self.ferx_data), None, None).expect("anchor data");
        let mut opts = FitOptions {
            method: EstimationMethod::FoceI,
            run_covariance_step: covariance,
            verbose: false,
            ..Default::default()
        };
        if let Some(n) = outer_maxiter {
            opts.outer_maxiter = n;
        }
        fit(&model, &pop, &model.default_params, &opts).expect("anchor fit must run")
    }

    /// NONMEM's POSTHOC EBEs at its final estimates, `(ID, [η₁, η₂, η₃])`, from `.phi`.
    fn nonmem_ebes(&self) -> Vec<(String, [f64; 3])> {
        let text = std::fs::read_to_string(self.phi).expect("NONMEM .phi");
        text.lines()
            .skip(2)
            .map(|l| {
                let v: Vec<&str> = l.split_whitespace().collect();
                let eta = |i: usize| v[2 + i].parse::<f64>().expect("eta");
                (v[1].to_string(), [eta(0), eta(1), eta(2)])
            })
            .collect()
    }

    /// At NONMEM's final estimates, ferx's FOCEI objective and every subject's EBE must
    /// match NONMEM's: one evaluation, no outer iterations.
    fn assert_matches_at_nonmem_optimum(&self, nm_ofv: f64, ofv_tol: f64, eta_tol: f64) {
        let result = self.fit(&self.source_at_nonmem_optimum(), Some(0), false);
        // The anchor speaks for the analytic route only if that is the route it ran on.
        assert_eq!(result.gradient_method_inner, "analytic", "{}", self.model_file);
        assert!(
            !result.warnings.iter().any(|w| w.contains("finite-difference")),
            "{}: no subject may fall back to FD: {:?}",
            self.model_file,
            result.warnings
        );
        assert!(
            result.ofv.is_finite() && (result.ofv - nm_ofv).abs() < ofv_tol,
            "{}: ferx OFV {:.6} at NONMEM's optimum vs NONMEM {nm_ofv:.6}",
            self.model_file,
            result.ofv
        );
        let nm = self.nonmem_ebes();
        assert_eq!(nm.len(), result.subjects.len());
        let mut worst = 0.0_f64;
        for ((id, nm_eta), s) in nm.iter().zip(&result.subjects) {
            assert_eq!(*id, s.id, "subject order must match NONMEM's");
            for k in 0..3 {
                let d = (s.eta[k] - nm_eta[k]).abs();
                assert!(
                    d.is_finite() && d < eta_tol,
                    "{}: subject {id} eta {k}: ferx {} vs NONMEM {}",
                    self.model_file,
                    s.eta[k],
                    nm_eta[k]
                );
                worst = worst.max(d); // nan-ok: d asserted finite just above
            }
        }
        eprintln!(
            "{}: OFV gap {:.3e}, worst EBE gap {worst:.3e}",
            self.model_file,
            (result.ofv - nm_ofv).abs()
        );
    }
}

fn assert_rel(name: &str, got: f64, want: f64, tol: f64) {
    let rel = (got - want).abs() / want.abs();
    assert!(
        rel.is_finite() && rel < tol,
        "{name}: ferx {got:.6} vs NONMEM {want:.6} (relative gap {rel:.2e}, bound {tol:.0e})"
    );
}

/// The closed-form K-PD (`one_cpt_iv` with `V = 1` and a Form C readout on `central`)
/// must score NONMEM's ADVAN1 fit the way NONMEM does.
#[test]
fn kpd_linear_matches_nonmem_at_their_optimum() {
    let model = parse_full_model(&LINEAR.source()).expect("parse").model;
    assert!(!model.is_ode_based(), "the linear anchor must exercise the closed form");
    // Measured: OFV gap 1.4e-7, worst EBE gap 1.2e-6 (36 subjects x 3 etas). The
    // parameters are NONMEM's to the 6 digits `.ext` prints, which is the floor here.
    LINEAR.assert_matches_at_nonmem_optimum(LIN_OFV, 1e-5, 2e-5);
}

/// The nonlinear K-PD (`[odes]`, Michaelis-Menten virtual compartment, turnover
/// response with an `init(...)` baseline) must score NONMEM's ADVAN13 fit the way
/// NONMEM does.
#[test]
fn kpd_nonlinear_matches_nonmem_at_their_optimum() {
    // Measured at the example's `ode_reltol = 1e-8`: OFV gap 9.2e-6, worst EBE gap
    // 3.8e-6. At the default `ode_reltol = 1e-4` the gap is 0.0116, which is why the
    // example pins the tolerance; a lost pin fails here.
    NONLINEAR.assert_matches_at_nonmem_optimum(NL_OFV, 1e-4, 4e-5);
}

/// A free fit of the linear K-PD from NONMEM's starts must land on NONMEM's optimum,
/// with the same `R⁻¹` standard errors.
#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: full FOCEI convergence fit (#2970); opt in with --features slow-tests"
)]
fn kpd_linear_fit_matches_nonmem() {
    let r = LINEAR.fit(&LINEAR.source(), None, true);
    // Measured gaps, ferx against NONMEM (both stop on a flat optimum; NONMEM at
    // ERROR=134):
    //   OFV 1157.962888 vs 1157.962898 (ferx 1.0e-5 lower);
    //   θ: largest relative gap 2.3e-5 (TVEDK50); σ: 2.4e-5;
    //   ω²: largest 1.7e-3 (EDK50, the least informed eta: 26 % shrinkage);
    //   SE θ: largest 8.6e-3 (TVEMAX); SE ω²: 3.0e-3; SE σ: 4.0e-3.
    // NONMEM's R matrix is a finite-difference one; ferx's is analytic.
    assert!(
        r.ofv.is_finite() && (r.ofv - LIN_OFV).abs() < 1e-4,
        "ferx OFV {:.6} vs NONMEM {LIN_OFV:.6}",
        r.ofv
    );
    for (i, name) in ["TVKDE", "TVE0", "TVEMAX", "TVEDK50"].iter().enumerate() {
        assert_rel(name, r.theta[i], LIN_THETA[i], 2e-4);
    }
    for (k, name) in ["omega KDE", "omega E0", "omega EDK50"].iter().enumerate() {
        assert_rel(name, r.omega[(k, k)], LIN_OMEGA[k], 5e-3);
    }
    assert_rel("sigma (SD)", r.sigma[0], LIN_SIGMA_VAR.sqrt(), 2e-4);

    let se_theta = r.se_theta.as_ref().expect("covariance step must succeed");
    for (i, name) in ["TVKDE", "TVE0", "TVEMAX", "TVEDK50"].iter().enumerate() {
        assert_rel(&format!("SE {name}"), se_theta[i], LIN_SE_THETA[i], 2e-2);
    }
    let se_omega = r.se_omega.as_ref().expect("omega SEs");
    for (k, name) in ["omega KDE", "omega E0", "omega EDK50"].iter().enumerate() {
        assert_rel(&format!("SE {name}"), se_omega[k], LIN_SE_OMEGA[k], 1e-2);
    }
    let se_sigma = r.se_sigma.as_ref().expect("sigma SEs");
    assert_rel("SE sigma (SD)", se_sigma[0], LIN_SE_SIGMA_SD, 1e-2);
}

/// A free fit of the nonlinear K-PD from NONMEM's starts must land on NONMEM's optimum.
#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: full FOCEI convergence fit (#2970); opt in with --features slow-tests"
)]
fn kpd_nonlinear_fit_matches_nonmem() {
    // NONMEM's `$COV` aborts on this run, so there are no SEs to compare.
    let r = NONLINEAR.fit(&NONLINEAR.source(), None, false);
    // Measured gaps, ferx against NONMEM (NONMEM stops at ERROR=134):
    //   OFV 2011.928025 vs 2011.928413 (ferx 3.9e-4 lower);
    //   θ: largest relative gap 3.3e-4 (TVBASE); σ: 9.1e-5;
    //   ω²: largest 6.6e-3 (A50, the least informed eta: 26 % shrinkage).
    assert!(
        r.ofv.is_finite() && (r.ofv - NL_OFV).abs() < 4e-3,
        "ferx OFV {:.6} vs NONMEM {NL_OFV:.6}",
        r.ofv
    );
    for (i, name) in ["TVVMAX", "TVA50", "TVBASE", "TVKOUT", "TVIMAX"].iter().enumerate() {
        assert_rel(name, r.theta[i], NL_THETA[i], 2e-3);
    }
    for (k, name) in ["omega VMAX", "omega A50", "omega BASE"].iter().enumerate() {
        assert_rel(name, r.omega[(k, k)], NL_OMEGA[k], 2e-2);
    }
    assert_rel("sigma (SD)", r.sigma[0], NL_SIGMA_VAR.sqrt(), 1e-3);
}
