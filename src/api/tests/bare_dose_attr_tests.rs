//! `W_BARE_DOSE_ATTR_NOT_CMT1` (#3620): a bare `F` / `lagtime` is compartment 1's, so a
//! dataset with no dose into compartment 1 (or `CMT=0`) leaves it reaching no dose. One
//! finding per attribute; silent when any dose takes the bare value.
use crate::api::validation::check_model_data_warnings;
use crate::parser::model_parser::parse_model_string;
use crate::types::{CompiledModel, DoseEvent, Population, Subject};

/// A one-compartment oral `pk` model with the given `pk(...)` extras, or the ODE twin with the
/// bare names declared in `[individual_parameters]`.
fn model(ode: bool, f: bool, lag: bool) -> CompiledModel {
    let mut indiv = String::from("  CL = TVCL\n  V = TVV\n  KA = TVKA\n");
    let mut call = String::from("cl=CL, v=V, ka=KA");
    if f {
        indiv += "  F = TVF\n";
        call += ", f=F";
    }
    if lag {
        indiv += if ode { "  LAGTIME = TVLAG\n" } else { "  LAG = TVLAG\n" };
        call += ", lagtime=LAG";
    }
    let structure = if ode {
        "  ode(states=[depot, central])\n[odes]\n  d/dt(depot) = -KA * depot\n  \
         d/dt(central) = KA * depot - CL/V * central\n[scaling]\n  y = central / V\n"
            .to_string()
    } else {
        format!("  pk one_cpt_oral({call})\n")
    };
    parse_model_string(&format!(
        "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TVV(30.0, 1.0, 500.0)\n  \
         theta TVKA(1.2, 0.05, 20.0)\n  theta TVF(0.6, 0.01, 1.0)\n  theta TVLAG(0.5, 0.01, 5.0)\n  \
         sigma PROP ~ 0.1 (sd)\n[individual_parameters]\n{indiv}[structural_model]\n{structure}\
         [error_model]\n  DV ~ proportional(PROP)\n"
    ))
    .expect("fixture parses")
}

fn population(cmts: &[&[usize]]) -> Population {
    Population {
        subjects: cmts
            .iter()
            .enumerate()
            .map(|(i, cs)| Subject {
                id: format!("{}", i + 1),
                doses: cs.iter().map(|&c| DoseEvent::new(0.0, 100.0, c, 0.0, false, 0.0)).collect(),
                obs_times: vec![1.0],
                observations: vec![1.0],
                obs_cmts: vec![2],
                cens: vec![0],
                ..Default::default()
            })
            .collect(),
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    }
}

fn hits(model: &CompiledModel, pop: &Population) -> Vec<String> {
    check_model_data_warnings(model, pop, &model.default_params)
        .into_iter()
        .filter(|d| d.code == "W_BARE_DOSE_ATTR_NOT_CMT1")
        .map(|d| d.message)
        .collect()
}

#[test]
fn a_bare_f_and_lag_with_no_compartment_1_dose_warn_once_each() {
    for ode in [false, true] {
        let msgs = hits(&model(ode, true, true), &population(&[&[2], &[2, 2]]));
        assert_eq!(msgs.len(), 2, "ode={ode}: one per attribute, got {msgs:?}");
        let (f, lag) = (&msgs[0], &msgs[1]);
        assert!(f.contains("bioavailability") && f.contains("`F1`") && f.contains("`F2`"), "{f}");
        assert!(!f.contains("ALAG"), "the F finding must not name the lag: {f}");
        assert!(lag.contains("lag time") && lag.contains("`ALAG1`") && lag.contains("`ALAG2`"));
        assert!(f.contains("compartment(s) 2,"), "names the dosed compartments: {f}");
    }
    // Only the attribute the model sets is reported.
    let msgs = hits(&model(false, true, false), &population(&[&[2]]));
    assert!(msgs.len() == 1 && msgs[0].contains("bioavailability"), "{msgs:?}");
}

#[test]
fn a_dose_that_takes_the_bare_value_silences_it() {
    for ode in [false, true] {
        let m = model(ode, true, true);
        // A compartment-1 dose in one subject, a `CMT=0` dose (compartment 1's) in another,
        // a dose-free population, and a model without the bare attributes.
        assert!(hits(&m, &population(&[&[2], &[1, 2]])).is_empty());
        assert!(hits(&m, &population(&[&[2], &[0]])).is_empty());
        assert!(hits(&m, &population(&[&[]])).is_empty());
        assert!(hits(&model(ode, false, false), &population(&[&[2]])).is_empty());
    }
}
