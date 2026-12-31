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
        // The stage counts wherever it stands in the chain.
        assert!(said(&m, &pop, &[Saem, method]).is_some_and(|w| w.contains("Use method = saem")));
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

#[test]
fn an_absorbed_or_infused_dose_has_a_kink() {
    for (m, pop) in [(model(LAG, ORAL), population(0.0)), (model(LAG, IV), population(50.0))] {
        let got = said(&m, &pop, &[FoceI]).expect("a warning");
        assert!(got.contains("ALAG of an absorbed or infused dose"), "{got}");
        assert!(got.contains("has a kink") && got.contains("fast absorption"), "{got}");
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
        let what =
            format!("ETA_LAG moves the {word} {name} of an infusion, so the likelihood has a kink");
        assert!(got.contains(&what) && !got.contains("absorption"), "{got}");
    }
}

/// `TAD` restarts at the arrival, which moves with the lag; in a right-hand side it only bends.
#[test]
fn a_condition_on_the_time_after_dose_moves_with_the_lag() {
    let tad = format!("{LAG}\n  F = if (TAD > 2) 1.4 else 1");
    let oral = "pk one_cpt_oral(cl=CL, v=V, ka=KA, lagtime=ALAG, f=F)";
    let pop = population(0.0);
    let got = said(&model(&tad, oral), &pop, &[FoceI]).expect("a warning");
    assert!(got.contains("so the likelihood jumps"), "{got}");
    let no_effect = tad.replace(" * exp(ETA_LAG)", "");
    assert_eq!(said(&model(&no_effect, oral), &pop, &[FoceI]), None);
    let ode =
        "ode(obs_cmt=central, states=[depot, central])\n[odes]\n  d/dt(depot) = -KA * depot\n  \
               d/dt(central) = KA * depot - CL / V * central * (if (TAD > 2) 0.5 else 1)";
    let lag = LAG.replace("ALAG", "LAGTIME");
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
    assert!(got.contains("ETA_CL, ETA_LAG move a condition"), "{got}");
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
