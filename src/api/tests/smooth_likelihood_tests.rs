//! `W_LIKELIHOOD_NOT_SMOOTH`: per kind of place and per method, what is said and what is not.
use super::check_smooth_likelihood;
use crate::parser::model_parser::parse_model_string;
use crate::types::{
    CompiledModel, DoseEvent, EstimationMethod, FitOptions, Population, RateMode, Subject,
};
use EstimationMethod::{Bayes, Foce, FoceGn, FoceGnHybrid, FoceI, Imp, Impmap, Laplace, Saem, Vi};

fn model(individual: &str, structural: &str) -> CompiledModel {
    let text = format!(
        "[parameters]\n  theta TVCL(3.0, 0.5, 30.0)\n  theta TVV(20.0, 2.0, 200.0)\n  \
         theta TVLAG(1.0, 0.1, 20.0)\n  omega ETA_CL ~ 0.09\n  omega ETA_LAG ~ 0.09\n  \
         sigma ADD ~ 0.25\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n\
         {individual}\n[structural_model]\n  {structural}\n[error_model]\n  DV ~ additive(ADD)\n"
    );
    parse_model_string(&text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

const LAG: &str = "  KA = 2\n  ALAG = TVLAG * exp(ETA_LAG)";
const IV: &str = "pk one_cpt_iv(cl=CL, v=V, lagtime=ALAG)";
const ORAL: &str = "pk one_cpt_oral(cl=CL, v=V, ka=KA, lagtime=ALAG)";

fn population(rate: f64) -> Population {
    let subject = Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, rate, false, 0.0)],
        obs_times: vec![1.0, 4.0],
        observations: vec![4.0, 2.5],
        obs_cmts: vec![1; 2],
        cens: vec![0; 2],
        occasions: vec![1; 2],
        dose_occasions: vec![1],
        ..Default::default()
    };
    Population {
        subjects: vec![subject],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    }
}

fn said(m: &CompiledModel, pop: &Population, methods: &[EstimationMethod]) -> Option<String> {
    let options =
        FitOptions { methods: methods.to_vec(), run_covariance_step: true, ..Default::default() };
    check_smooth_likelihood(m, pop, &options).map(|d| d.message)
}

#[test]
fn every_method_that_assumes_a_smooth_likelihood_warns_of_a_jump() {
    let (m, pop) = (model(LAG, IV), population(0.0));
    for method in [Foce, FoceI, FoceGn, FoceGnHybrid, Laplace, Vi] {
        let got = said(&m, &pop, &[method]).expect("a warning");
        let start = "W_LIKELIHOOD_NOT_SMOOTH: ETA_LAG moves the lag time ALAG of a bolus dose, so \
                     the likelihood jumps. ";
        assert!(got.starts_with(start), "{got}");
        assert!(got.contains(&format!("{} assumes", method.label())), "{got}");
        assert!(got.contains("can be far off. Use method = saem"), "{got}");
        assert_eq!(got.contains("the OFV"), method != Vi, "VI reports none: {got}");
        // The last stage that estimates is the one that counts.
        assert!(said(&m, &pop, &[Saem, method]).is_some_and(|w| w.contains("Use method = saem")));
        let after = said(&m, &pop, &[method, Saem]).expect("SAEM's standard errors");
        assert!(after.contains("The estimates of SAEM allow"), "{after}");
        assert!(!after.contains("Use method = saem"), "{after}");
    }
    for method in [Saem, Imp, Impmap] {
        let got = said(&m, &pop, &[method]).expect("its standard errors");
        assert!(got.contains("its standard errors do not"), "{got}");
        let options =
            FitOptions { methods: vec![method], run_covariance_step: false, ..Default::default() };
        assert!(check_smooth_likelihood(&m, &pop, &options).is_none(), "no standard errors");
    }
    assert_eq!(said(&m, &pop, &[Bayes]), None);
}

/// A trailing evaluation gives the OFV, not the estimates.
#[test]
fn a_trailing_evaluation_is_only_an_ofv() {
    let (m, pop) = (model(LAG, IV), population(0.0));
    let options = |methods: &[EstimationMethod]| FitOptions {
        methods: methods.to_vec(),
        run_covariance_step: false,
        agq_eval_only: true,
        imp_eval_only: true,
        ..Default::default()
    };
    let said = |methods| check_smooth_likelihood(&m, &pop, &options(methods)).map(|d| d.message);
    for chain in [&[Saem, Laplace][..], &[Laplace]] {
        let got = said(chain).expect("the OFV");
        assert!(got.contains("The OFV is evaluated by"), "{got}");
        assert!(!got.contains("estimates") && !got.contains("standard errors"), "{got}");
    }
    assert_eq!(said(&[Saem, Imp]), None);
    assert_eq!(said(&[FoceI, Saem, Imp]), None);
    let got = said(&[FoceI, Imp]).expect("FOCEI's estimates");
    assert!(got.contains("the estimates and the standard errors can be far off"), "{got}");
}

/// `lag=` and `dur=` of a built-in input: each arrival or end steps its rate. A dose that such an
/// input takes is no bolus, and a transit input rises smoothly.
#[test]
fn a_built_in_input_has_a_kink() {
    let ode = |input: &str| {
        format!(
            "ode(obs_cmt=central, states=[central])\n[odes]\n  \
             d/dt(central) = {input} - CL / V * central"
        )
    };
    let (x, pop) = ("  KA = 2\n  X = TVLAG * exp(ETA_LAG)", population(0.0));
    for (input, what) in [
        ("first_order(ka=KA, lag=X)", "the lag time X of an absorbed"),
        ("zero_order(dur=X)", "the duration X of an infusion or a zero-order input"),
        ("zero_order(dur=KA, lag=X)", "the lag time X of an absorbed"),
    ] {
        let got = said(&model(x, &ode(input)), &pop, &[FoceI]).expect(input);
        assert!(got.contains(what) && got.contains("has a kink"), "{got}");
    }
    let lagged = x.replace("X =", "ALAG1 =");
    let got = said(&model(&lagged, &ode("first_order(ka=KA)")), &pop, &[FoceI]).expect("a lag");
    assert!(got.contains("ALAG1 of an absorbed") && got.contains("has a kink"), "{got}");
    for (individual, input) in [
        (x, "transit(n=KA, mtt=TVLAG, lag=X)"),
        (&lagged, "transit(n=KA, mtt=TVLAG)"),
        (x, "first_order(ka=X)"),
    ] {
        let (individual, input) = (format!("{individual}\n  M = 1"), input.replace("TVLAG", "M"));
        assert_eq!(said(&model(&individual, &ode(&input)), &pop, &[FoceI]), None, "{input}");
    }
    let mut elsewhere = population(0.0);
    elsewhere.subjects[0].doses.clear();
    assert_eq!(said(&model(x, &ode("zero_order(dur=X)")), &elsewhere, &[FoceI]), None);
}

#[test]
fn an_absorbed_or_infused_dose_has_a_kink() {
    for (m, pop) in [(model(LAG, ORAL), population(0.0)), (model(LAG, IV), population(50.0))] {
        let got = said(&m, &pop, &[FoceI]).expect("a warning");
        assert!(got.contains("ALAG of an absorbed or infused dose"), "{got}");
        assert!(got.contains("has a kink"), "{got}");
        assert_eq!(said(&m, &pop, &[Saem]), None, "only a jump is said of standard errors");
    }
}

/// The end of an infusion moves with its modeled duration or rate, where a dose asks for it.
#[test]
fn a_modeled_duration_or_rate_has_a_kink() {
    let iv = "ode(obs_cmt=central, states=[central])\n[odes]\n  d/dt(central) = -CL / V * central";
    let modes =
        [("D1", RateMode::ModeledDuration, "duration"), ("R1", RateMode::ModeledRate, "rate")];
    for (name, mode, word) in modes {
        let m = model(&format!("  {name} = TVLAG * exp(ETA_LAG)"), iv);
        let mut pop = population(0.0);
        assert_eq!(said(&m, &pop, &[FoceI]), None, "a bolus does not read {name}");
        pop.subjects[0].doses[0].rate_mode = mode;
        let got = said(&m, &pop, &[FoceI]).expect("a warning");
        let what = format!("ETA_LAG moves the {word} {name} of an infusion");
        assert!(got.contains(&what) && got.contains("has a kink"), "{got}");
    }
}

/// A lag moves `TAD` only in a right-hand side, where its restart bends the state: the dose
/// into the depot stays a kink. In `[error_model]` the clock is the data's.
#[test]
fn a_condition_on_the_time_after_dose_is_no_jump() {
    let (lag, pop) = (LAG.replace("ALAG", "LAGTIME"), population(0.0));
    let ode =
        "ode(obs_cmt=central, states=[depot, central])\n[odes]\n  d/dt(depot) = -KA * depot\n  \
               d/dt(central) = KA * depot - CL / V * central * (if (TAD > 2) 0.5 else 1)";
    let got = said(&model(&lag, ode), &pop, &[FoceI]).expect("a warning");
    assert!(got.contains("LAGTIME of an absorbed") && got.contains("has a kink"), "{got}");
}

#[test]
fn a_condition_names_its_effect() {
    let iv = "pk one_cpt_iv(cl=CL, v=V, f=F)";
    let pop = population(0.0);
    for f in ["if (ETA_LAG > 0.1) 1.4 else 1", "1 + floor(TVLAG * exp(ETA_LAG))"] {
        let got = said(&model(&format!("  F = {f}"), iv), &pop, &[FoceI]).expect("a warning");
        assert!(got.contains("ETA_LAG moves a condition or a rounding, so"), "{got}");
    }
    let both = model("  F = if (ETA_CL + ETA_LAG > 0.1) 1.4 else 1", iv);
    let got = said(&both, &pop, &[FoceI]).expect("a warning");
    assert!(got.contains("ETA_CL, ETA_LAG move a condition or a rounding, so"), "{got}");
    let lag = model(
        &format!("{LAG}\n  F = if (ETA_CL > 0.1) 1.4 else 1"),
        "pk one_cpt_iv(cl=CL, v=V, f=F, lagtime=ALAG)",
    );
    let got = said(&lag, &pop, &[FoceI]).expect("a warning");
    assert!(got.contains("ALAG of a bolus dose, among others, so"), "{got}");
}

/// No random effect at the place, a function that only bends, or no dose that the lag delays.
#[test]
fn a_smooth_likelihood_is_left_alone() {
    let (iv, pop) = ("pk one_cpt_iv(cl=CL, v=V, f=F)", population(0.0));
    let quiet = |m: CompiledModel, pop: &Population| {
        assert_eq!(said(&m, pop, &[FoceI, Saem]), None);
    };
    quiet(model("  ALAG = TVLAG", IV), &pop);
    quiet(model("  F = if (TVLAG > 2) 1.4 else exp(ETA_LAG)", iv), &pop);
    quiet(model("  F = max(0.1, exp(ETA_LAG))", iv), &pop);
    // The sign of a log-normal parameter is fixed; any other bound is not.
    let guard = |bound: &str| {
        let x = "  X = TVLAG * exp(ETA_LAG)";
        model(&format!("{x}\n  F = if (X > {bound}) X else 0.001"), iv)
    };
    quiet(guard("0"), &pop);
    assert!(said(&guard("1"), &pop, &[FoceI]).is_some());
    // A condition that no prediction reads.
    quiet(model("  F = 1\n  GRP = if (ETA_CL > 0) 1 else 0", iv), &pop);
    let through = model("  GRP = if (ETA_CL > 0) 1 else 0\n  F = 1 + GRP", iv);
    assert!(said(&through, &pop, &[FoceI]).is_some());
    // A state, or the clock in a right-hand side, passes its place on the way: a bend.
    for rate in ["if (central > 40 * ALAGX) 0.5 else 1", "if (TIME > ALAG) 0.5 else 1"] {
        let ode = format!(
            "ode(obs_cmt=central, states=[central])\n[odes]\n  \
             d/dt(central) = -CL / V * central * ({rate})"
        );
        quiet(model("  ALAGX = TVLAG * exp(ETA_LAG)", &ode.replace("ALAG)", "ALAGX)")), &pop);
    }
    let mut undosed = population(0.0);
    undosed.subjects[0].doses.clear();
    quiet(model(LAG, IV), &undosed);
}

/// `fit()` carries it once, with its own category.
#[test]
fn a_fit_reports_it_once() {
    let (m, pop) = (model(LAG, IV), population(0.0));
    let options = FitOptions {
        methods: vec![FoceI],
        outer_maxiter: 0,
        run_covariance_step: false,
        verbose: false,
        ..Default::default()
    };
    let fit = crate::fit(&m, &pop, &m.default_params, &options).expect("evaluates");
    let own = |w: &&String| w.contains("W_LIKELIHOOD_NOT_SMOOTH");
    assert_eq!(fit.warnings.iter().filter(own).count(), 1, "{:?}", fit.warnings);
    let message = fit.warnings.iter().find(own).expect("counted");
    let category = crate::types::classify_warning(message).category;
    assert_eq!(category, crate::types::WarningCode::OptimizerConfig);
}
