//! An infusion that ends one rounding step before the next dose arrives (#3764).
//!
//! `20.7 + 0.9` is `3.6e-15` h below `21.6`, so the first infusion's end and the second one's
//! arrival are a tie on paper and two instants in the arithmetic. With an estimated lag the
//! closed-form walk took them for one group of breaks but kept the interval between them, and
//! crossed the group once on each side of it: the FOCEI objective at the initial values was
//! -6.374428 instead of -7.786994 at 20.7 h and -6.225769 instead of -7.697441 at 21.4 h, with
//! predictions that were right.
//!
//! Two references, neither of which has the tie's arithmetic in common with that walk: the same
//! model as `[odes]`, and the same data with the second dose `1e-6` h later, far from the tie in
//! the arithmetic, which moves the objective itself by no more than about `1e-5`. The control
//! (`20 + 0.9`, an exact tie) was right before.

use ferx_core::{fit, parse_model_string, FitOptions};

const MODEL: &str = "
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 1, 1000.0)
  theta TVKA(1.0, 0.01, 20.0)
  theta TVF(1.0, 0.01, 5.0)
  theta TVLAG(0.5, 0.01, 5.0)
  omega ETA_CL ~ 0.09
  omega ETA_F ~ 0.09
  omega ETA_LAG ~ 0.09
  sigma ADD ~ 0.1 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV
  KA = TVKA
  F1 = TVF * exp(ETA_F)
  ALAG1 = TVLAG * exp(ETA_LAG)
[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)
[error_model]
  DV ~ additive(ADD)
";

/// FOCEI at the initial values: a dose at 0, then two 0.9 h infusions into the depot at `s` and
/// `next`, and four samples after them.
fn objective(ode: bool, s: f64, next: f64) -> f64 {
    let source = if ode {
        MODEL.replace(
            "  pk one_cpt_oral(cl=CL, v=V, ka=KA)\n",
            "  ode(obs_cmt=central, states=[depot, central])\n[odes]\n  d/dt(depot) = -KA*depot\n  \
             d/dt(central) = KA*depot - CL/V*central\n[scaling]\n  y = central / V\n",
        )
    } else {
        MODEL.to_string()
    };
    let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,RATE,MDV\n1,0,.,1,100,1,0,1\n");
    csv += &format!("1,{s},.,1,90,1,100,1\n1,{next},.,1,90,1,100,1\n");
    for (after, dv) in [(2.0, 1.6), (4.0, 2.2), (8.0, 1.7), (12.0, 1.1)] {
        csv += &format!("1,{},{dv},0,.,2,0,0\n", s + after);
    }
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("d.csv");
    std::fs::write(&path, csv).expect("write");
    let data = ferx_core::read_nonmem_csv(&path, None, None).expect("data");
    let model = parse_model_string(&source).expect("parse");
    let options = FitOptions {
        outer_maxiter: 0,
        run_covariance_step: false,
        threads: Some(1),
        verbose: false,
        ode_reltol: 1e-10,
        ode_abstol: 1e-10,
        ..FitOptions::default()
    };
    fit(&model, &data, &model.default_params, &options).expect("fit").ofv
}

#[test]
fn an_infusion_end_one_rounding_step_before_the_next_arrival_scores_like_the_ode() {
    for (s, next, gap) in [(20.0f64, 20.9f64, 0), (20.7, 21.6, 1), (21.4, 22.3, 1)] {
        let end = s + 90.0 / 100.0;
        assert_eq!(next.to_bits() - end.to_bits(), gap, "the fixture's tie at {s}");
        let (pk, ode) = (objective(false, s, next), objective(true, s, next));
        let apart = objective(false, s, next + 1e-6);
        eprintln!("{s}: pk {pk:.9}, odes {ode:.9}, 1e-6 h apart {apart:.9}");
        // Measured (macOS): the ODE to within 1e-9, the shifted data 1.4e-5; the defect was 1.41 at
        // 20.7 h and 1.47 at 21.4 h.
        assert!(pk.is_finite() && (pk - ode).abs() < 1e-6, "{s}: pk {pk}, odes {ode}");
        assert!((pk - apart).abs() < 1e-4, "{s}: pk {pk}, 1e-6 h apart {apart}");
    }
}
