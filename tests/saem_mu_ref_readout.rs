//! A θ is mu-referenced only where the data read it and its η through `φ = g(θ) + η` alone: the
//! closed-form M-step holds `φ`, which is the likelihood's score only then.

use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::{fit, read_nonmem_csv, EstimationMethod, FitOptions};
use ferx_model::internal::*;

const MODEL: &str = r"
[parameters]
  theta TVCL(3.0, 0.1, 100.0)
  theta TVV(20.0, 2.0, 200.0)
  omega ETA_CL ~ 0.04
  omega ETA_V ~ 0.09
  sigma PROP ~ 0.2 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV * exp(ETA_V)

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
SCALING
[error_model]
  DV ~ proportional(PROP)
";

fn referenced(text: &str) -> Vec<String> {
    let model = parse_full_model(text).expect("parses").model;
    let beside = model.indiv_param_partials.beside_phi();
    let all = model.mu_refs.keys().chain(model.kappa_mu_refs.keys());
    let mut etas: Vec<String> = all.filter(|e| !beside.contains(*e)).cloned().collect();
    etas.sort();
    etas
}

#[test]
fn a_second_reader_drops_the_mu_reference() {
    let scaled =
        |scale: &str| MODEL.replace("SCALING", &format!("\n[scaling]\n  obs_scale = {scale}\n"));
    let both = ["ETA_CL", "ETA_V"];
    let cl = ["ETA_CL"];
    assert_eq!(referenced(&MODEL.replace("SCALING", "")), both);
    // Through the individual parameter: a function of φ.
    assert_eq!(referenced(&scaled("V")), both);
    assert_eq!(referenced(&scaled("exp(ETA_V)")), cl);
    assert_eq!(referenced(&scaled("if (ETA_V > 0) 1.25 else 1.0")), cl);
    assert_eq!(referenced(&scaled("TVV")), cl);

    let plain = MODEL.replace("SCALING", "");
    let with = |line: &str| plain.replace("TVV * exp(ETA_V)", &format!("TVV * exp(ETA_V)\n{line}"));
    // A second parameter reads the effect with another form, a condition on it, or the θ: it
    // counts where the data read what it gives.
    for q in ["2.0 * exp(0.5 * ETA_V)", "if (ETA_V > 0) 2.0 else 1.0", "TVV * 0.1"] {
        let unread = with(&format!("  Q = {q}"));
        assert_eq!(referenced(&unread), both, "{q}");
        let read = unread.replace("[error_model]", "[scaling]\n  obs_scale = Q\n[error_model]");
        assert_eq!(referenced(&read), cl, "{q}");
    }
    // A condition with the same constant on both sides reads nothing.
    let flat = with("  Q = if (ETA_V > 0) 1.0 else 1.0")
        .replace("[error_model]", "[scaling]\n  obs_scale = Q\n[error_model]");
    assert_eq!(referenced(&flat), both);
    // One θ under two effects: the two φ carry it, and the shared-θ rule decides.
    let shared = plain.replace("TVV * exp", "TVCL * exp");
    assert_eq!(referenced(&shared), both);
}

const PK: &str = "[structural_model]\n  pk one_cpt_iv(cl=CL, v=V)";
const PK2: &str = "[structural_model]\n  pk two_cpt_iv(cl=CL, v1=V, q=Q, v2=V2)";
const ODE: &str = "[structural_model]\n  ode(obs_cmt=central, states=[central])\n[odes]\n";
const MIX: &str = "[mixture]\n  nsub = 2\n  logit(1) = 0.3";
const LINE: &str = "  V = TVV * exp(ETA_V)";

/// A model from its lines for `V`, its structural blocks and whatever follows them.
fn model_of(v: &str, structure: &str, extra: &str, omega: &str) -> String {
    format!(
        "[parameters]\n  theta TVCL(3.0, 0.1, 100.0)\n  theta TVV(20.0, 2.0, 200.0)\n  \
         theta TV2(25.0, 2.0, 200.0)\n  omega ETA_CL ~ 0.04\n  omega ETA_V ~ 0.09\n{omega}  \
         sigma PROP ~ 0.2 (sd)\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n{v}\n\
         {structure}\n{extra}\n[error_model]\n  DV ~ proportional(PROP)\n"
    )
}

/// The effects with a closed-form step, class-switched and covariate-group ones included.
fn kept(text: &str) -> Vec<String> {
    let model = parse_full_model(text).unwrap_or_else(|e| panic!("{e}\n{text}")).model;
    let mix = model.mixture.iter().flat_map(|m| &m.mu_refs).map(|r| r.eta_name.clone());
    let groups = model.covariate_mu_refs.iter().map(|c| c.eta_name.clone());
    let beside = model.indiv_param_partials.beside_phi();
    let plain = model.mu_refs.keys().chain(model.kappa_mu_refs.keys());
    plain.filter(|e| !beside.contains(*e)).cloned().chain(mix).chain(groups).collect()
}

#[test]
fn the_data_read_beside_phi() {
    let then = |more: &str| format!("{LINE}\n{more}");
    let v = |line: &str| model_of(line, PK, "", "");
    let after = |more: &str| v(&then(more));
    let two = |lines: &str| model_of(lines, PK2, "", "");
    let ode = |rhs: &str| model_of(LINE, &format!("{ODE}{rhs}"), "", "");
    let cases = [
        after("  if (SEX == 1) { V = TV2 * exp(ETA_V) }"),
        after("  if (SEX == 1) { V = V * exp(0.5 * ETA_V) }"),
        after("  V = V * exp(0.5 * ETA_V)"),
        after("  V = V + 0.1 * TVV"),
        after("  if (SEX == 1) { V = TVV }"),
        two(&format!("  V = 2 * TVV\n  Q = 0.1 * V\n{LINE}\n  V2 = TV2")),
        two(&format!("  V = 2 * exp(ETA_V)\n  Q = 0.1 * V\n{LINE}\n  V2 = TV2")),
        two(&then("  V2 = TV2 * exp(ETA_V)\n  Q = 2")),
        two("  E = ETA_V\n  V = TVV * exp(E)\n  Q = exp(E)\n  V2 = TV2"),
        v("  V = TVV * exp(ETA_V) + 0.1 * TVV"),
        v("  V = TVV * exp(ETA_V) * (1 + 0.01 * TVV)"),
        v("  V = TVV * exp(ETA_V) * (1 + 0.3 * ETA_V)"),
        v("  V = TVV * exp(ETA_V * WT / 70)"),
        v("  if (SEX == 1) { V = TVV * exp(ETA_V) } else { V = TV2 * exp(ETA_V) }"),
        v("  F1 = inv_logit(TVV + ETA_V)\n  V = TV2 * exp(0.3 * ETA_V)"),
        after("  F1 = 1 / (1 + exp(-ETA_V))"),
        after("  F1 = TVV / 30"),
        // An ODE right-hand side reads them through a parameter.
        model_of(
            &then("  KV = exp(ETA_V)"),
            &format!("{ODE}  d/dt(central) = -CL/V * central * KV"),
            "",
            "",
        ),
        model_of(
            &then("  KT = TVV"),
            &format!("{ODE}  d/dt(central) = -CL/V * central * KT"),
            "",
            "",
        ),
        model_of(
            &then("  B0 = 5 * exp(ETA_V)"),
            &format!("{ODE}  init(central) = B0\n  d/dt(central) = -CL/V * central"),
            "",
            "",
        ),
        model_of(LINE, PK, "[scaling]\n  obs_scale = exp(ETA_V)", ""),
        model_of(&then("  S = exp(ETA_V)"), PK, "[scaling]\n  obs_scale = S", ""),
        model_of(
            "  V = if (MIXNUM == 1) TVV * exp(ETA_V) else TV2 * exp(ETA_V)\n  Q = exp(ETA_V)\n  \
             V2 = 10",
            PK2,
            MIX,
            "",
        ),
        model_of(
            "  V = if (MIXNUM == 1) TVV * exp(ETA_V) else TV2 * exp(ETA_V)\n  \
             if (SEX == 1) { V = V * exp(ETA_V) }",
            PK,
            MIX,
            "",
        ),
    ];
    let error = |line: &str| v(LINE).replace("DV ~ proportional(PROP)", line);
    let on_ruv = |eta: &str| error(&format!("DV ~ proportional(PROP)\n  iiv_on_ruv = {eta}"));
    let ruv = "  omega ETA_R ~ 0.1\n";
    let more = [error("DV ~ proportional(PROP * TVV)"), on_ruv("ETA_V")];
    // A θ that moves a jump is named too: a score at a draw misses what crosses it.
    let stepped = |text: &str| {
        let model = parse_full_model(text).expect("parses").model;
        model.indiv_param_partials.stepped_thetas().contains("TVV")
    };
    let cut =
        after("  F1 = if (TVV > 25) 1.0 else 0.9").replace(PK, &PK.replace("v=V", "v=V, f=F1"));
    assert!(stepped(&cut), "{cut}");
    assert!(stepped(&model_of(LINE, PK, "[scaling]\n  obs_scale = if (TVV > 25) 1 else 2", "")));
    assert!(!stepped(&model_of(LINE, PK, "[scaling]\n  obs_scale = TVV", "")));

    // A declined group's line is no φ either: the group that shares TV2 with it keeps the data
    // in its step.
    let pair = "  V = TV2 * TVV * exp(ETA_V)\n  CL = TV2 * TVCL * exp(ETA_CL)";
    let outside = |text: &str| {
        let model = parse_full_model(text).expect("parses").model;
        let groups = model.covariate_mu_refs.iter();
        groups.map(|g| (g.eta_name.clone(), g.read_outside_groups().to_vec())).collect::<Vec<_>>()
    };
    assert!(outside(&v(pair)).iter().all(|g| g.1.is_empty()));
    let declined = v(&format!("{pair}\n  F1 = if (ETA_V > 0) 1.0 else 0.9"))
        .replace(PK, &PK.replace("v=V", "v=V, f=F1"));
    assert_eq!(outside(&declined), [("ETA_CL".to_string(), vec!["TV2".to_string()])]);

    // The θ whose closed form is withheld are named, for SAEM to step them on their score.
    let withheld = |text: &str| {
        let model = parse_full_model(text).expect("parses").model;
        let mut names: Vec<String> =
            model.indiv_param_partials.withheld_thetas().iter().cloned().collect();
        names.sort();
        names
    };
    assert!(withheld(&v(LINE)).is_empty());
    assert_eq!(withheld(&after("  V = V * exp(0.5 * ETA_V)")), ["TVV"]);

    // A line written over before the live one is no φ: the other block reads TVV beside.
    let dead = model_of(&format!("  V = TVV\n{LINE}"), PK, "[scaling]\n  obs_scale = TVV", "");
    for text in cases.iter().chain(&more).chain([&dead]) {
        assert!(!kept(text).contains(&"ETA_V".to_string()), "kept:\n{text}");
    }

    // A covariate group holds φ only while it stands. Retired by a branch, or declined for a
    // condition on its η, its line reads TVCL beside `CL`'s.
    let group = "  V = TVCL * TV2 * exp(ETA_V)";
    let stands = v(group);
    assert_eq!(kept(&stands), ["ETA_CL", "ETA_V"], "{stands}");
    for more in ["  if (SEX == 1) { V = V * 1.2 }", "  F1 = if (ETA_V > 0) 1.0 else 0.9"] {
        let text = v(&format!("{group}\n{more}"));
        let read = text.replace(PK, &PK.replace("v=V", "v=V, f=F1"));
        let text = if more.contains("F1") { read } else { text };
        assert!(kept(&text).is_empty(), "{:?}:\n{text}", kept(&text));
    }

    let cases = [
        v(LINE),
        after("  ET2 = ETA_V"),
        after("  VPOP = TVV"),
        after("  KE = CL / V"),
        after("  if (SEX == 1) { V = V * 1.2 }"),
        after("  ECL = exp(ETA_CL)"),
        after("  FLAG = if (ETA_V > 0) 1 else 0"),
        v("  TV = TVV\n  V = TV * exp(ETA_V)"),
        v("  V = TVV * (WT / 70) * exp(ETA_V)"),
        v("  F1 = inv_logit(TVV + ETA_V)\n  V = TV2"),
        v("  V = TVV * (WT / 70)^TV2 * exp(ETA_V)"),
        v("  V = TVV * (WT / 70)^TV2 * exp(ETA_V)\n  FLAG = if (ETA_V > 0) 1 else 0"),
        model_of(LINE, PK, "[scaling]\n  obs_scale = V", ""),
        model_of(LINE, PK, "[derived]\n  RATIO = V / TVV\n  E2 = ETA_V", ""),
        model_of(&then("  ET2 = ETA_V"), PK, "[output]\n  ET2", ""),
        ode("  # ETA_V and TVV act on the volume\n  d/dt(central) = -CL/V * central"),
        ode("  d/dt(central) = -CL/V * central # TVV exp(ETA_V)"),
        model_of("  V = if (MIXNUM == 1) TVV * exp(ETA_V) else TV2 * exp(ETA_V)", PK, MIX, ""),
        model_of(
            "  V = if (MIXNUM == 1) TVV * exp(ETA_V) else TV2 * exp(ETA_V)\n  ET2 = ETA_V",
            PK,
            MIX,
            "",
        ),
    ];
    let more = [
        model_of(LINE, PK, "", ruv).replace("(PROP)\n", "(PROP)\n  iiv_on_ruv = ETA_R\n"),
        // A group keeps an η a second line reads, and moves its θ with the data.
        two("  V = TVV * (WT / 70)^TV2 * exp(ETA_V)\n  Q = exp(ETA_V)\n  V2 = 10"),
        model_of(
            "  V = TVV * exp(ETA_V + KAPPA_V)\n  Q = exp(KAPPA_V)\n  V2 = TV2",
            PK2,
            "",
            "  kappa KAPPA_V ~ 0.01\n",
        ),
    ];
    for text in cases.iter().chain(&more) {
        assert!(kept(text).contains(&"ETA_V".to_string()), "dropped:\n{text}");
    }
    let kappa = "  kappa KAPPA_V ~ 0.01\n";
    let own = model_of("  V = TVV * exp(KAPPA_V)", PK, "", kappa);
    assert!(kept(&own).contains(&"KAPPA_V".to_string()), "{own}");
    let read = model_of("  V = TVV * exp(KAPPA_V)\n  Q = exp(KAPPA_V)\n  V2 = TV2", PK2, "", kappa);
    assert!(!kept(&read).contains(&"KAPPA_V".to_string()), "{read}");
}

/// `scale = TVLAMBDA * exp(ETA_LAMBDA)` in `[event_model]` writes `φ` out again.
#[cfg(feature = "survival")]
#[test]
fn a_term_written_out_again_reads_phi() {
    let text = include_str!("../examples/tte_exponential.ferx");
    assert!(kept(text).contains(&"ETA_LAMBDA".to_string()));
    let other = text.replace("scale  = TVLAMBDA * exp(", "scale  = TVLAMBDA * exp(0.5 * ");
    assert_ne!(other, text);
    assert!(!kept(&other).contains(&"ETA_LAMBDA".to_string()));
}

#[test]
fn an_occasion_effect_read_directly_drops_its_reference() {
    let text = MODEL
        .replace("  sigma PROP", "  kappa KAPPA_CL ~ 0.01\n  sigma PROP")
        .replace("exp(ETA_CL)", "exp(ETA_CL + KAPPA_CL)");
    let plain = referenced(&text.replace("SCALING", ""));
    let read = referenced(&text.replace("SCALING", "\n[scaling]\n  obs_scale = exp(KAPPA_CL)\n"));
    assert!(read.iter().all(|e| e != "KAPPA_CL"), "{read:?}");
    assert!(read.contains(&"ETA_CL".to_string()), "{plain:?} {read:?}");
}

const TIMES: [f64; 4] = [0.5, 2.0, 6.0, 12.0];
const SUBJECTS: usize = 40;

/// A standard normal from the `i`-th point of an irrational rotation.
fn normal(i: usize, step: f64) -> f64 {
    let p = ((i as f64 + 0.5) * step).fract();
    // Acklam's inverse of the normal distribution, to 1e-4: enough to make data.
    let t = (-2.0 * p.min(1.0 - p).ln()).sqrt();
    let x = t
        - (2.515517 + t * (0.802853 + t * 0.010328))
            / (1.0 + t * (1.432788 + t * (0.189269 + t * 0.001308)));
    if p < 0.5 {
        -x
    } else {
        x
    }
}

fn predicted(cl: f64, v: f64, t: f64) -> f64 {
    100.0 / v * (-cl / v * t).exp()
}

/// The volume the model fixes where `SEX` is 1, whatever TVV is.
const V_FIXED: f64 = 30.0;
/// The volume those subjects' data come from. Being another one, their η average away from zero,
/// which a step that reads it into TVV turns into a bias.
const V_FIXED_DATA: f64 = 22.0;

/// `−ln L` of the data at `(TVCL, TVV)` by quadrature over both effects. Odd rows have `SEX = 1`.
fn neg_log_likelihood(y: &[[f64; 4]], theta: [f64; 2], omega: [f64; 2], sigma: f64) -> f64 {
    const N: usize = 121;
    let node = |k: usize, var: f64| (-6.0 + 12.0 * k as f64 / (N - 1) as f64) * var.sqrt();
    let mut total = 0.0;
    for (i, subject) in y.iter().enumerate() {
        let mut terms = Vec::with_capacity(N * N);
        for a in 0..N {
            for b in 0..N {
                let (c, e) = (node(a, omega[0]), node(b, omega[1]));
                let typical = if i % 2 == 1 { V_FIXED } else { theta[1] };
                let (cl, v) = (theta[0] * c.exp(), typical * e.exp());
                let mut l = -0.5 * (c * c / omega[0] + e * e / omega[1]);
                for (t, obs) in TIMES.iter().zip(subject) {
                    let f = predicted(cl, v, *t);
                    let sd = sigma * f;
                    l += -0.5 * ((obs - f) / sd).powi(2) - sd.ln();
                }
                terms.push(l);
            }
        }
        // `total_cmp` puts a NaN on top, so that it reaches the assertion.
        let top = terms.iter().copied().max_by(f64::total_cmp).expect("a node");
        let cell = 12.0 / (N - 1) as f64;
        let sum: f64 = terms.iter().map(|l| (l - top).exp()).sum();
        total -= top + (sum * cell * cell / (2.0 * std::f64::consts::PI)).ln();
    }
    total
}

/// The fitted TVV is where the likelihood's slope in it vanishes, where a covariate replaces the
/// volume and the η stays on it. The mu-referenced step, which averages that η into TVV for every
/// subject, stops near 12.9 here, three standard errors below the maximum at 17.4. Three seeds are
/// averaged: one seed's TVV has a standard deviation of 0.25 here.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn saem_stops_where_the_likelihood_is_flat_in_tvv() {
    let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,MDV,SEX\n");
    let mut y = Vec::new();
    for i in 0..SUBJECTS {
        let sex = i % 2;
        let cl = 3.0 * (0.2 * normal(i, 0.618_033_988_749_895)).exp();
        let e = 0.3 * normal(i, 0.414_213_562_373_095);
        let v = if sex == 1 { V_FIXED_DATA } else { 18.0 } * e.exp();
        csv += &format!("{},0,.,1,100,1,1,{sex}\n", i + 1);
        let mut row = [0.0; 4];
        for (j, t) in TIMES.iter().enumerate() {
            let noise = normal(4 * i + j, 0.732_050_807_568_877);
            row[j] = predicted(cl, v, *t) * (1.0 + 0.2 * noise);
            csv += &format!("{},{t},{},0,.,1,0,{sex}\n", i + 1, row[j]);
        }
        y.push(row);
    }
    let path = std::env::temp_dir().join("ferx_mu_ref_readout.csv");
    std::fs::write(&path, csv).expect("writes");
    let text = MODEL
        .replace("SCALING", "")
        .replace(
            "[individual_parameters]",
            "[covariates]\n  SEX categorical\n[individual_parameters]",
        )
        .replace(
            "TVV * exp(ETA_V)",
            &format!("TVV * exp(ETA_V)\n  if (SEX == 1) {{ V = {V_FIXED} * exp(ETA_V) }}"),
        );
    let parsed = parse_full_model(&text).expect("parses");
    let population = read_nonmem_csv(&path, None, None).expect("reads");
    // TVCL, TVV, both variances and sigma, averaged over the seeds.
    let mut mean = [0.0; 5];
    for seed in 1..=3 {
        let options = FitOptions {
            method: EstimationMethod::Saem,
            saem_n_exploration: 300,
            saem_n_convergence: 700,
            saem_seed: Some(seed),
            run_covariance_step: false,
            ..FitOptions::default()
        };
        let fitted =
            fit(&parsed.model, &population, &parsed.model.default_params, &options).expect("fits");
        // TVV lost its closed form, and the fit says how it is moved.
        let about_tvv: Vec<&String> =
            fitted.warnings.iter().filter(|w| w.contains("[TVV]")).collect();
        assert!(
            matches!(about_tvv[..], [w] if w.contains("stepped on the likelihood's score")),
            "{about_tvv:?}"
        );
        let omega = &fitted.omega;
        let values =
            [fitted.theta[0], fitted.theta[1], omega[(0, 0)], omega[(1, 1)], fitted.sigma[0]];
        for (m, v) in mean.iter_mut().zip(values) {
            *m += v / 3.0;
        }
    }
    let [tvcl, tvv, om_cl, om_v, sigma] = mean;
    let (theta, omega) = ([tvcl, tvv], [om_cl, om_v]);
    let at = |d: f64| neg_log_likelihood(&y, [theta[0], theta[1] * d.exp()], omega, sigma);
    let h = 0.02;
    let (down, mid, up) = (at(-h), at(0.0), at(h));
    let slope = (up - down) / (2.0 * h);
    let curvature = (up - 2.0 * mid + down) / (h * h);
    println!(
        "TVV {:.3} TVCL {:.3} omega {omega:?} sigma {:.4}: slope {slope:.3}, curvature {curvature:.1}, \
         {:.2} standard errors off",
        theta[1],
        theta[0],
        sigma,
        slope / curvature.sqrt()
    );
    assert!(curvature > 0.0 && (slope / curvature.sqrt()).abs() < 0.5);
}
