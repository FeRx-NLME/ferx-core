//! An infusion that ends as the next one starts, their times equal only up to rounding: the
//! objective of a closed form with random effects on `F1` and the lag against its `[odes]` twin,
//! at the initial estimates. From 20.7 h (0.9 h later is an ULP off 21.6 h) the closed form had
//! -6.374428 for -7.786994, with `PRED` right; from 20 h, where the times are equal, both agreed.

use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::{fit, read_nonmem_csv};

fn ofv(structure: &str, options: &str, start: f64) -> f64 {
    let src = format!(
        "[parameters]\n  theta TVCL(5.0, 0.1, 100.0)\n  theta TVV(50.0, 1, 1000.0)\n  \
         theta TVKA(1.0, 0.01, 20.0)\n  theta TVF(1.0, 0.01, 5.0)\n  \
         theta TVLAG(0.5, 0.01, 5.0)\n  omega ETA_CL ~ 0.09\n  omega ETA_F ~ 0.09\n  \
         omega ETA_LAG ~ 0.09\n  sigma ADD ~ 0.1 (sd)\n[individual_parameters]\n  \
         CL = TVCL * exp(ETA_CL)\n  V = TVV\n  KA = TVKA\n  F1 = TVF * exp(ETA_F)\n  \
         ALAG1 = TVLAG * exp(ETA_LAG)\n[structural_model]\n  {structure}\n[error_model]\n  \
         DV ~ additive(ADD)\n[fit_options]\n  method = focei\n  maxiter = 0\n  \
         covariance = false\n{options}"
    );
    let parsed = parse_full_model(&src).expect("the model parses");
    // As a data set writes them, in tenths.
    let at = |h: f64| format!("{:.1}", start + h);
    let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,RATE,MDV\n1,0,.,1,100,1,0,1\n");
    for h in [0.0, 0.9] {
        csv += &format!("1,{},.,1,90,1,100,1\n", at(h));
    }
    for (h, dv) in [(2.0, 1.6), (4.0, 2.2), (8.0, 1.7), (12.0, 1.1)] {
        csv += &format!("1,{},{dv},0,.,2,0,0\n", at(h));
    }
    let name = format!("ferx_tie_{}_{start}_{}.csv", std::process::id(), options.len());
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, csv).expect("written");
    let pop = read_nonmem_csv(&path, None, None).expect("the data read");
    let _ = std::fs::remove_file(&path);
    let init = &parsed.model.default_params;
    fit(&parsed.model, &pop, init, &parsed.fit_options).expect("a fit").ofv
}

#[test]
fn a_tie_up_to_rounding_leaves_the_objective_alone() {
    let ode = "ode(obs_cmt=central, states=[depot, central])\n[odes]\n  \
               d/dt(depot) = -KA*depot\n  d/dt(central) = KA*depot - CL/V*central\n[scaling]\n  \
               y = central / V";
    for (start, want) in [(20.0, -7.875665), (20.7, -7.786994)] {
        let closed = ofv("pk one_cpt_oral(cl=CL, v=V, ka=KA)", "", start);
        let twin = ofv(ode, "  ode_reltol = 1e-10\n  ode_abstol = 1e-10\n", start);
        println!("from {start}: closed form {closed:.9}, [odes] {twin:.9}");
        assert!((twin - want).abs() < 2e-6, "from {start}: [odes] {twin}");
        assert!((closed - twin).abs() < 2e-6, "from {start}: {closed} against {twin}");
    }
}
