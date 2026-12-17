//! A time-varying column read only by `[derived]`, or echoed only by `[output]`, reads
//! each row's value (#3456). `fit()` prunes per-row snapshots of covariates the model's
//! parameters never read, so the subject routes through the fast engine; the
//! `[derived]`/`[output]` pass reads covariate *values* from the population as read and
//! keeps the pruned population for the route. The prune decides the route, never a value.
//!
//! Each fit is paired with a twin: the same model with the `[derived]`/`[output]` blocks
//! deleted, so nothing reads the column. OFV and every IPRED must be bit-identical to the
//! twin. That pins the design: pruning on what `[derived]` reads (keeping the snapshots)
//! sends the subject down the event-driven engine and moves OFV by 1–2 ulp (measured at
//! `f1a79fde5`, plan on #3456), and routing the output pass on the unpruned population
//! turns a compartment grid integral into NaN.
//!
//! Engines: T3 (analytical one-cpt oral) and T5 run the analytical superposition path for
//! both subjects (no referenced covariate varies, so the prune clears the snapshots);
//! T4 runs the ODE single-pass solve; T6 runs the analytical IOV path (`iov_column`).

use ferx_core::{fit_from_files, parse_full_model_file, FitResult};
use std::path::{Path, PathBuf};

const HEAD: &str = "
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.02 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  KA = TVKA
";

const ANALYTICAL: &str = "
[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)
[error_model]
  DV ~ proportional(PROP_ERR)
";

const ODE: &str = "
[structural_model]
  ode(obs_cmt=central, states=[depot, central])
[odes]
  d/dt(depot)   = -KA * depot
  d/dt(central) =  KA * depot / V - (CL/V) * central
[error_model]
  DV ~ proportional(PROP_ERR)
";

/// Two subjects, `WT` 70 before t = 24 and 80 from t = 24, multi-dose so drug is on board
/// at every later dose. Subject 1 has a zero-order (`RATE`) dose into the depot, so its
/// compartment outputs are NaN in every design (`W_DERIVED_CMT_ORAL_DEPOT_INFUSION_ANALYTICAL`);
/// the compartment assertions read subject 2 only. Subject 2's trailing dose at t = 60,
/// after its last observation, turns on the scoring-horizon view (`scored_population`).
const DATA_WT: &str = "ID,TIME,DV,EVID,AMT,CMT,RATE,II,SS,ADDL,MDV,WT
1,0,.,1,100,1,0,0,0,0,1,70
1,1,5.0,0,.,1,.,.,.,.,0,70
1,4,8.0,0,.,1,.,.,.,.,0,70
1,24,.,1,200,1,0,0,0,0,1,80
1,25,9.0,0,.,1,.,.,.,.,0,80
1,30,12.0,0,.,1,.,.,.,.,0,80
1,48,.,1,50,1,25,0,0,0,1,80
1,49,8.0,0,.,1,.,.,.,.,0,80
1,52,7.0,0,.,1,.,.,.,.,0,80
1,72,.,1,100,1,0,12,0,2,1,80
1,73,6.0,0,.,1,.,.,.,.,0,80
1,90,6.0,0,.,1,.,.,.,.,0,80
1,100,5.0,0,.,1,.,.,.,.,0,80
2,0,.,1,300,1,0,0,0,0,1,70
2,1,10.0,0,.,1,.,.,.,.,0,70
2,4,15.0,0,.,1,.,.,.,.,0,70
2,24,.,1,150,1,0,24,1,0,1,80
2,25,9.0,0,.,1,.,.,.,.,0,80
2,30,8.0,0,.,1,.,.,.,.,0,80
2,60,.,1,100,1,0,0,0,0,1,90
";

/// Per observation row, the `WT` the data carries: 70 before t = 24, 80 from t = 24.
const WT_ROWS: [f64; 13] = [70., 70., 80., 80., 80., 80., 80., 80., 80., 70., 70., 80., 80.];

/// Write `body` to a per-process temp file; tests in one binary run on threads, so every
/// caller passes its own `tag`.
fn temp(tag: &str, ext: &str, body: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("ferx_3456_{tag}_{}.{ext}", std::process::id()));
    std::fs::write(&p, body).unwrap();
    p
}

/// Fit `model` on `data` with the file's own `[fit_options]` (`fit_from_files(.., None)`
/// would ignore them).
fn fit_text(tag: &str, model: &str, data: &Path) -> FitResult {
    let m = temp(tag, "ferx", model);
    let opts = parse_full_model_file(&m).unwrap().fit_options;
    let r = fit_from_files(m.to_str().unwrap(), Some(data.to_str().unwrap()), None, Some(opts));
    std::fs::remove_file(&m).ok();
    r.unwrap_or_else(|e| panic!("{tag}: {e}"))
}

/// The column `name` of every subject, concatenated in sdtab order.
fn column(r: &FitResult, name: &str) -> Vec<f64> {
    r.subjects
        .iter()
        .flat_map(|s| {
            let c = s.extra_columns.iter().find(|(n, _)| n == name);
            c.unwrap_or_else(|| panic!("no column `{name}`")).1.clone()
        })
        .collect()
}

/// The individual-parameter echo both a fit and its twin carry, so the twin has sdtab
/// columns to compare (#3460 review: without it the column loop below compared nothing).
const OUT_CLV: &str = "[output]\n  CL\n  V\n";

/// OFV and every IPRED, plus every column the twin emits (`CL`, `V`), bit-identical
/// between `r` and its `twin`.
fn assert_bits_equal_twin(r: &FitResult, twin: &FitResult) {
    assert_eq!(r.ofv.to_bits(), twin.ofv.to_bits(), "OFV {} vs twin {}", r.ofv, twin.ofv);
    for (s, t) in r.subjects.iter().zip(&twin.subjects) {
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&s.ipred), bits(&t.ipred), "IPRED bits, subject {}", s.id);
        let names: Vec<&str> = t.extra_columns.iter().map(|(n, _)| n.as_str()).collect();
        assert!(names.contains(&"CL") && names.contains(&"V"), "twin columns {names:?}");
        for (name, tv) in &t.extra_columns {
            let (_, sv) = s.extra_columns.iter().find(|(n, _)| n == name).unwrap();
            assert_eq!(bits(sv), bits(tv), "column `{name}` bits, subject {}", s.id);
        }
    }
}

/// T3: analytical, `maxiter = 0`, with the scoring-horizon view on.
#[test]
fn analytical_derived_and_output_read_each_rows_value_with_twin_bits() {
    let data = temp("t3", "csv", DATA_WT);
    let opts = "[fit_options]\n  method = foce\n  maxiter = 0\n  covariance = false\n";
    let blocks = "
[derived]
  XW = WT
  IW = integral(WT, from=0, to=100, step=1)
  C1 = compartments[1]
  AC = integral(compartments[1], from=0, to=100, step=0.5)
[output]
  WT
  CL
  V
";
    let r = fit_text("t3", &format!("{HEAD}{ANALYTICAL}{opts}{blocks}"), &data);
    let twin = fit_text("t3twin", &format!("{HEAD}{ANALYTICAL}{opts}{OUT_CLV}"), &data);
    std::fs::remove_file(&data).ok();

    assert_eq!(column(&r, "XW"), WT_ROWS, "[derived] XW");
    assert_eq!(column(&r, "WT"), WT_ROWS, "[output] WT");
    // Closed form: trapezoid on a step = 1 grid over [0, 100]. A grid point reads the WT
    // of the record that governs it, the next record at or after it (NONMEM's rule: a
    // record's covariates hold over the interval that ends at it). The points 0…4 are
    // governed by the records up to the t = 4 sample (WT 70); the points 5…100 by the
    // records from the t = 24 dose on (WT 80). Subject 1: 4 intervals at 70, [4, 5] at
    // (70 + 80)/2 = 75 and 95 intervals at 80: 70·4 + 75 + 80·95 = 7955. Subject 2's
    // trailing dose at t = 60 carries WT 90 and governs the points 31…100: 70·4 + 75 +
    // 80·25 + (80 + 90)/2 + 90·69 = 280 + 75 + 2000 + 85 + 6210 = 8650. Reading the
    // pruned population gives 70 everywhere, 7000.
    let iw = column(&r, "IW");
    let want_iw = [vec![7955.0; 9], vec![8650.0; 4]].concat();
    assert_eq!(iw, want_iw, "IW, closed form");

    // Subject 2 (rows 9..13): the compartment readout and the compartment grid integral
    // equal, to the bit, the same columns on the data with `WT` dropped, where no column
    // varies and nothing is pruned. Under design A `C1` is NaN; routing the output pass on
    // the unpruned population makes `AC` NaN and fires `W_DERIVED_CMT_TV_ANALYTICAL`.
    let no_wt: String =
        DATA_WT.lines().map(|l| l.rsplit_once(',').unwrap().0.to_owned() + "\n").collect();
    let data_no_wt = temp("t3nowt", "csv", &no_wt);
    let cmt_blocks = "
[derived]
  C1 = compartments[1]
  AC = integral(compartments[1], from=0, to=100, step=0.5)
";
    let base = fit_text("t3cmt", &format!("{HEAD}{ANALYTICAL}{opts}{cmt_blocks}"), &data_no_wt);
    std::fs::remove_file(&data_no_wt).ok();
    for name in ["C1", "AC"] {
        let (got, want) = (&column(&r, name)[9..], &column(&base, name)[9..]);
        assert!(got.iter().all(|x| x.is_finite() && *x > 0.0), "subject 2 {name} = {got:?}");
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(got), bits(want), "subject 2 {name}: {got:?} vs no-WT {want:?}");
    }
    assert!(
        !r.warnings.iter().any(|w| w.contains("W_DERIVED_CMT_TV_ANALYTICAL")),
        "no time-varying-covariate compartment warning: {:?}",
        r.warnings
    );
    assert_bits_equal_twin(&r, &twin);
}

/// T4: the ODE twin of T3, one outer iteration. At `maxiter = 0` an event-driven ODE walk
/// and the single-pass solve agree to the bit on this fixture, so only an iteration count
/// of at least 1 lets a re-routed subject show (measured at `d5feef17c`: equal at 0,
/// different at 1, 2, 3, 5 and 10).
#[test]
fn ode_derived_reads_each_rows_value_with_twin_bits() {
    let data = temp("t4", "csv", DATA_WT);
    let opts =
        format!("[fit_options]\n  method = foce\n  maxiter = 1\n  covariance = false\n{OUT_CLV}");
    let r = fit_text("t4", &format!("{HEAD}{ODE}{opts}[derived]\n  XW = WT\n"), &data);
    let twin = fit_text("t4twin", &format!("{HEAD}{ODE}{opts}"), &data);
    std::fs::remove_file(&data).ok();
    assert_eq!(r.outer_maxiter, 1, "the fixture must run past the maxiter = 0 evaluation");
    assert_eq!(column(&r, "XW"), WT_ROWS, "[derived] XW");
    assert_bits_equal_twin(&r, &twin);
}

/// T5: a declared `AMT` read by `[derived]` carries the last dose forward on observation
/// rows, as NONMEM's `IF (AMT.GT.0) LDOSE = AMT` does (13/13 rows equal, #3455 plan
/// comment 7460703255). Subject 1's ADDL doses at 72, 84 and 96 are 100 each. Reading the
/// pruned population gives each subject's first dose on every row.
#[test]
fn declared_amt_carries_the_last_dose_forward() {
    let data = temp("t5", "csv", DATA_WT);
    let opts = "[fit_options]\n  method = foce\n  maxiter = 0\n  covariance = false\n";
    let blocks = "[covariates]\n  AMT continuous\n[derived]\n  XA = AMT\n";
    let r = fit_text("t5", &format!("{HEAD}{ANALYTICAL}{opts}{blocks}"), &data);
    std::fs::remove_file(&data).ok();
    let want = [100., 100., 200., 200., 50., 50., 100., 100., 100., 300., 300., 150., 150.];
    assert_eq!(column(&r, "XA"), want);
}

/// T6: a declared `iov_column` read by `[derived]` reads each row's occasion; the OFV
/// and IPRED bits equal the twin's. `warfarin_iov.csv` switches every subject from
/// occasion 1 to 2 at t = 120.
#[test]
fn iov_column_read_by_derived_reads_each_rows_occasion() {
    let head = HEAD
        .replace("  sigma", "  kappa KAPPA_CL ~ 0.01\n  sigma")
        .replace("exp(ETA_CL)", "exp(ETA_CL + KAPPA_CL)");
    let opts = format!(
        "[fit_options]\n  method = foce\n  iov_column = OCC\n  maxiter = 0\n  \
         covariance = false\n[covariates]\n  OCC categorical\n{OUT_CLV}"
    );
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/warfarin_iov.csv");
    let r = fit_text("t6", &format!("{head}{ANALYTICAL}{opts}[derived]\n  XO = OCC\n"), &data);
    let twin = fit_text("t6twin", &format!("{head}{ANALYTICAL}{opts}"), &data);

    // The data's OCC on each observation row (MDV = 0), in file order.
    let csv = std::fs::read_to_string(&data).unwrap();
    let mut lines = csv.lines();
    let cols: Vec<&str> = lines.next().unwrap().split(',').collect();
    let at = |name: &str| cols.iter().position(|c| *c == name).unwrap();
    let (mdv, occ) = (at("MDV"), at("OCC"));
    let want: Vec<f64> = lines
        .map(|l| l.split(',').collect::<Vec<_>>())
        .filter(|f| f[mdv] == "0")
        .map(|f| f[occ].parse().unwrap())
        .collect();
    assert!(want.contains(&1.0) && want.contains(&2.0), "the fixture must span two occasions");
    assert_eq!(column(&r, "XO"), want);
    assert_bits_equal_twin(&r, &twin);
}
