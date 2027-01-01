//! The closed-form typical-value step under a `block_omega` whose other typical value is held
//! (`FIX`, or on a bound): SAEM, IMP and IMPMAP reach the maximum of the likelihood, with and
//! without a `[mixture]` (#3717).
//!
//! The records are `log A` and `log B` with additive error, `A = TVA·exp(ETA_A)` and
//! `B = TVB·exp(ETA_B)`, balanced, so the marginal is a bivariate normal with a free covariance.
//! With `log TVB = b` held its maximum is a closed form: `log TVA` is the intercept of the
//! regression of the subjects' mean `log A` record on their mean `log B` record less `b` — with
//! separated classes, one intercept per class and a common slope. No engine is the reference.

use ferx_core::parser::model_parser::parse_full_model;
use std::io::Write;

const REPS: usize = 4;
const HELD_B: f64 = 6.0;

/// Per subject the class and the two records' means; and the data file.
fn data(classes: usize) -> (Vec<(usize, f64, f64)>, tempfile::NamedTempFile) {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(3717);
    let mut normal = || -> f64 {
        let (u, v): (f64, f64) = (rng.random(), rng.random());
        (-2.0 * (1.0 - u).ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    };
    let mut file = tempfile::Builder::new().suffix(".csv").tempfile().expect("temp file");
    writeln!(file, "ID,TIME,DV,EVID,MDV").expect("write");
    let mut subjects = Vec::new();
    for i in 0..60 {
        let class = i % classes;
        let (z1, z2) = (normal(), normal());
        let a = [2.0f64, 40.0][class].ln() + 0.3 * (0.7 * z1 + 0.51f64.sqrt() * z2);
        let b = 8.0f64.ln() + 0.3 * z1;
        let mut means = [0.0; 2];
        for (k, level) in [a, b].into_iter().enumerate() {
            for r in 0..REPS {
                let dv = level + 0.1 * normal();
                means[k] += dv / REPS as f64;
                writeln!(file, "{},{},{dv},0,0", i + 1, 10 * k + r).expect("write");
            }
        }
        subjects.push((class, means[0], means[1]));
    }
    file.flush().expect("flush");
    (subjects, file)
}

/// The maximum-likelihood `log TVA` per class at `log TVB = b`, and the slope.
fn exact(subjects: &[(usize, f64, f64)], classes: usize, b: f64) -> (Vec<f64>, f64) {
    let mean = |c: usize| {
        let of: Vec<_> = subjects.iter().filter(|s| s.0 == c).collect();
        let n = of.len() as f64;
        (of.iter().map(|s| s.1).sum::<f64>() / n, of.iter().map(|s| s.2).sum::<f64>() / n)
    };
    let means: Vec<_> = (0..classes).map(mean).collect();
    let (mut xy, mut xx) = (0.0, 0.0);
    for &(c, a, x) in subjects {
        xy += (a - means[c].0) * (x - means[c].1);
        xx += (x - means[c].1).powi(2);
    }
    let slope = xy / xx;
    (means.iter().map(|m| m.0 - slope * (m.1 - b)).collect(), slope)
}

/// Short runs: the model is linear in η on the log scale, so the chains mix at once. IMP is
/// within 1.1e-2 of the maximum here and within 1.1e-4 after 150 iterations.
fn short(method: &str) -> String {
    match method {
        "saem" => "  n_exploration = 60\n  n_convergence = 100\n  saem_ofv = focei\n".to_string(),
        m => format!("  {m}_iterations = 40\n  {m}_samples = 100\n"),
    }
}

fn check(method: &str, classes: usize, tva: &str, tvb: &str, tol: f64) {
    let (subjects, file) = data(classes);
    let (want, slope) = exact(&subjects, classes, HELD_B.ln());
    let (thetas, mixture, a) = match classes {
        1 => (format!("  theta TVA1{tva}\n"), "", "TVA1 * exp(ETA_A)"),
        _ => (
            "  theta TVA1(3.0, 0.01, 500.0)\n  theta TVA2(30.0, 0.01, 500.0)\n  \
             theta MIXL(0.1, -10.0, 10.0)\n"
                .to_string(),
            "[mixture]\n  nsub = 2\n  logit(1) = MIXL\n",
            "if (MIXNUM == 1) TVA1 * exp(ETA_A) else TVA2 * exp(ETA_A)",
        ),
    };
    let short = short(method);
    let text = format!(
        "[parameters]\n{thetas}  theta TVB{tvb}\n  \
         block_omega (ETA_A, ETA_B) = [0.1, 0.03, 0.1]\n  sigma ADD ~ 0.1 (sd)\n{mixture}\
         [individual_parameters]\n  A = {a}\n  B = TVB * exp(ETA_B)\n\
         [structural_model]\n  y = if (TIME < 10) log(A) else log(B)\n\
         [error_model]\n  DV ~ additive(ADD)\n\
         [fit_options]\n  method = {method}\n  covariance = false\n{short}"
    );
    let parsed = parse_full_model(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    let population =
        ferx_core::read_nonmem_csv(file.path(), None, None).expect("the data are well formed");
    let options = ferx_core::types::FitOptions { verbose: false, ..parsed.fit_options.clone() };
    let fit = ferx_core::fit(&parsed.model, &population, &parsed.model.default_params, &options)
        .expect("the fit runs");
    let what = format!("{method}, {classes} class(es), TVB{tvb}");
    let held = fit.theta[fit.theta_names.iter().position(|n| n == "TVB").expect("TVB")];
    assert!((held - HELD_B).abs() < 1e-6, "{what}: TVB is held at {HELD_B}, got {held}");
    for (c, want) in want.iter().enumerate() {
        let got = fit.theta[c].ln();
        // Where the free effect's own mean is zero, which is what the step used to solve.
        let own = subjects.iter().filter(|s| s.0 == c);
        let own = own.clone().map(|s| s.1).sum::<f64>() / own.count() as f64;
        assert!((own - want).abs() > 0.15, "{what}: the fixture separates the two ({slope:.2})");
        println!("{what}: class {c} got {got:.5} want {want:.5} own {own:.5}");
        assert!(got.is_finite() && (got - want).abs() < tol, "{what}: log TVA {got}, not {want}");
    }
}

const FIXED: &str = "(6.0, 0.1, 100.0) FIX";
const WIDE: &str = "(3.0, 0.01, 100.0)";
const BOUNDED: &str = "(5.5, 0.1, 6.0)";

#[test]
fn saem_beside_a_fixed_typical_value() {
    check("saem", 1, WIDE, FIXED, 0.02);
}

#[test]
fn saem_beside_a_bounded_typical_value() {
    check("saem", 1, WIDE, BOUNDED, 0.02);
}

#[test]
fn imp_beside_a_fixed_typical_value() {
    check("imp", 1, WIDE, FIXED, 0.02);
}

#[test]
fn imp_beside_a_bounded_typical_value() {
    check("imp", 1, WIDE, BOUNDED, 0.02);
}

#[test]
fn impmap_beside_a_fixed_typical_value() {
    check("impmap", 1, WIDE, FIXED, 0.02);
}

#[test]
fn a_saem_mixture_beside_a_fixed_typical_value() {
    check("saem", 2, WIDE, FIXED, 0.02);
}

#[test]
fn an_imp_mixture_beside_a_fixed_typical_value() {
    check("imp", 2, WIDE, FIXED, 0.02);
}

/// TVA's own bound lies between its maximum (1.51) and the free effect's own mean (1.83): a step
/// that meets the bound on the way must come off it.
#[test]
fn imp_leaves_a_bound_met_on_the_way() {
    check("imp", 1, "(1.2, 0.01, 1.65)", FIXED, 0.02);
}

#[test]
fn saem_leaves_a_bound_met_on_the_way() {
    check("saem", 1, "(1.2, 0.01, 1.65)", FIXED, 0.02);
}

/// `B = TVB·(X/70)^TH·exp(ETA_B)`, a covariate mu-reference group, correlated with the plain
/// `A = TVA·exp(ETA_A)`. With `TVB` free the maximum has `log TVA` at the mean `log A` record;
/// with it held, `log TVA` and `TH` maximise the bivariate normal likelihood jointly.
fn check_group(method: &str, tvb_fixed: bool, tol: f64) {
    let (subjects, file) = data(1);
    let x = |i: usize| (50.0 + ((i * 37) % 60) as f64) / 70.0;
    let rows = std::fs::read_to_string(file.path()).expect("read");
    let mut with_x = tempfile::Builder::new().suffix(".csv").tempfile().expect("temp file");
    let mut shifted = Vec::new();
    for (i, &(_, a, b)) in subjects.iter().enumerate() {
        shifted.push((a, b + 0.5 * x(i).ln(), x(i).ln()));
    }
    for (k, line) in rows.lines().enumerate() {
        if k == 0 {
            writeln!(with_x, "{line},X").expect("write");
            continue;
        }
        let f: Vec<f64> = line.split(',').map(|v| v.parse().expect("number")).collect();
        let xi = x(f[0] as usize - 1);
        let dv = f[2] + if f[1] >= 10.0 { 0.5 * xi.ln() } else { 0.0 };
        writeln!(with_x, "{},{},{dv},0,0,{xi}", f[0], f[1], xi = 70.0 * xi).expect("write");
    }
    with_x.flush().expect("flush");
    let n = shifted.len() as f64;
    // At slope `h`: the maximising `log TVA` and the generalised variance.
    let at = |h: f64| {
        let r: Vec<(f64, f64)> =
            shifted.iter().map(|&(a, b, lx)| (a, b - HELD_B.ln() - h * lx)).collect();
        let (ma, mr) =
            (r.iter().map(|v| v.0).sum::<f64>() / n, r.iter().map(|v| v.1).sum::<f64>() / n);
        let sxy: f64 = r.iter().map(|v| (v.0 - ma) * (v.1 - mr)).sum();
        let sxx: f64 = r.iter().map(|v| (v.1 - mr).powi(2)).sum();
        let (slope, saa) = (sxy / sxx, r.iter().map(|v| (v.0 - ma).powi(2)).sum::<f64>());
        (ma - slope * mr, r.iter().map(|v| v.1 * v.1).sum::<f64>() * (saa - slope * sxy))
    };
    let own = shifted.iter().map(|v| v.0).sum::<f64>() / n;
    let want = if tvb_fixed {
        let (mut lo, mut hi) = (-5.0f64, 5.0f64);
        for _ in 0..200 {
            let (p, q) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
            if at(p).1 < at(q).1 {
                hi = q;
            } else {
                lo = p;
            }
        }
        at(lo).0
    } else {
        own
    };
    let short = short(method);
    let fix = if tvb_fixed { " FIX" } else { "" };
    let text = format!(
        "[parameters]\n  theta TVA(3.0, 0.01, 100.0)\n  theta TVB(6.0, 0.1, 100.0){fix}\n  \
         theta TH(0.1, -10.0, 10.0)\n  block_omega (ETA_A, ETA_B) = [0.1, 0.03, 0.1]\n  \
         sigma ADD ~ 0.1 (sd)\n[covariates]\n  X continuous\n[individual_parameters]\n  \
         A = TVA * exp(ETA_A)\n  B = TVB * (X / 70)^TH * exp(ETA_B)\n\
         [structural_model]\n  y = if (TIME < 10) log(A) else log(B)\n\
         [error_model]\n  DV ~ additive(ADD)\n\
         [fit_options]\n  method = {method}\n  covariance = false\n{short}"
    );
    let parsed = parse_full_model(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    let population = ferx_core::read_nonmem_csv(with_x.path(), None, None).expect("well formed");
    let options = ferx_core::types::FitOptions { verbose: false, ..parsed.fit_options.clone() };
    let fit = ferx_core::fit(&parsed.model, &population, &parsed.model.default_params, &options)
        .expect("the fit runs");
    let got = fit.theta[0].ln();
    println!("{method}, TVB fixed {tvb_fixed}: got {got:.5} want {want:.5} own {own:.5}");
    if tvb_fixed {
        assert!((own - want).abs() > 0.1, "the fixture separates the two: {own}, {want}");
    }
    assert!(got.is_finite() && (got - want).abs() < tol, "log TVA {got}, not {want}");
}

#[test]
fn imp_beside_a_covariate_group() {
    check_group("imp", false, 0.02);
}

#[test]
fn saem_beside_a_covariate_group() {
    check_group("saem", false, 0.02);
}

#[test]
fn imp_beside_a_covariate_group_with_a_fixed_typical_value() {
    check_group("imp", true, 0.03);
}

#[test]
fn saem_beside_a_covariate_group_with_a_fixed_typical_value() {
    check_group("saem", true, 0.03);
}
