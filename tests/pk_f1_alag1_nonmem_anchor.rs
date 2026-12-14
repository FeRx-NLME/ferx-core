//! NONMEM anchor for #3620: **F and lag belong to the compartment a dose enters.**
//!
//! A bare `f=` / `lagtime=` on a `pk(...)` line (or the bare `F` / `LAGTIME` of an ODE model)
//! is compartment 1's, NONMEM's `F1` / `ALAG1`. A dose into compartment n takes `F{n}` /
//! `ALAG{n}` when the model declares it, else F = 1 and no lag. Before #3620 the bare value
//! also scaled and delayed doses into every other compartment.
//!
//! ## Reference values
//!
//! `PRED` from **NONMEM 7.6.0**, `$ESTIMATION MAXEVAL=0`, `$TABLE ... FORMAT=,1PE17.10`, read
//! from the committed `nonmem_anchor/results/dose_attr_cmt_{advan2,advan4,advan3}_{bare,full}.tab`.
//! Streams, datasets and the generator (`dose_attr_cmt_gen.py`, which lists the seven
//! subjects) are under `nonmem_anchor/`. Each dataset mixes doses into CMT 0, 1, 2 and (where
//! the topology has it) 3: boluses, `ADDL`, an `SS` bolus and infusions, so the doses that must
//! *not* take the bare value sit beside the ones that must. `bare` sets `F1`/`ALAG1` only;
//! `full` sets every dosed compartment's own value, all different.
//!
//! ## What is pinned
//!
//! 1. The bare value is compartment 1's only (`*_bare`), on the default dispatch and the
//!    forced event walk, for `pk` and for an `[odes]` twin. The old contract (bare F on every
//!    dose) is off by up to a factor 1/F1 = 2 on the subjects with a CMT 2/3 dose.
//! 2. `pk` models accept `F{n}` / `ALAG{n}` by name (`*_full`), lifting the #725 refusal, and
//!    `F1` / `ALAG1` spell the same slot as bare `f=` / `lagtime=`.
//! 3. The ORAL-flag workaround of ferx-r #878 (`F = ORAL*F_ORAL + (1-ORAL)`) now equals the
//!    plain model.

use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::{predict, read_nonmem_csv, CompiledModel, Population};
use std::path::{Path, PathBuf};

fn anchor_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("nonmem_anchor")
}

/// Observation-row `PRED`s of a committed NONMEM table, in data order. The table has one row
/// per data record (`ADDL` adds none), so its rows pair with the dataset's.
fn nonmem_pred(advan: &str, variant: &str) -> Vec<f64> {
    let tab = std::fs::read_to_string(
        anchor_dir().join(format!("results/dose_attr_cmt_{advan}_{variant}.tab")),
    )
    .expect("NONMEM table");
    let csv = std::fs::read_to_string(anchor_dir().join(format!("dose_attr_cmt_{advan}.csv")))
        .expect("dataset");
    let evid: Vec<u8> =
        csv.lines().skip(1).map(|l| l.split(',').nth(5).unwrap().parse().unwrap()).collect();
    let pred: Vec<f64> =
        tab.lines().skip(2).map(|l| l.split(',').nth(4).unwrap().trim().parse().unwrap()).collect();
    assert_eq!(evid.len(), pred.len(), "{advan}_{variant}: one table row per data row");
    evid.iter().zip(&pred).filter(|(&e, _)| e == 0).map(|(_, &p)| p).collect()
}

/// The dataset, read as is (default dispatch) or with an added `WT` column that varies by row
/// and that no model reads: the reader then flags it as a time-varying covariate, which
/// routes an analytical subject to the event walk.
fn population(advan: &str, walk: bool) -> Population {
    let src = anchor_dir().join(format!("dose_attr_cmt_{advan}.csv"));
    if !walk {
        return read_nonmem_csv(&src, None, None).expect("dataset loads");
    }
    let csv = std::fs::read_to_string(&src).unwrap();
    let mut lines = csv.lines();
    let mut out = format!("{},WT\n", lines.next().unwrap());
    for (i, l) in lines.enumerate() {
        out.push_str(&format!("{l},{}\n", 60 + i % 7));
    }
    // A directory per call: the tests run in parallel and read the same `advan`, so a
    // path shared across calls is rewritten and removed under a concurrent reader
    // (`Missing ID column`, PR #3628 CI).
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(format!("{advan}_walk.csv"));
    std::fs::write(&path, out).unwrap();
    read_nonmem_csv(&path, None, None).expect("dataset loads")
}

fn preds(model: &CompiledModel, pop: &Population) -> Vec<f64> {
    predict(model, pop, &model.default_params).unwrap().into_iter().map(|p| p.pred).collect()
}

/// `(F, ALAG)` per compartment, as in `dose_attr_cmt_gen.py`.
const ATTRS: [(usize, f64, f64); 3] = [(1, 0.5, 0.4), (2, 0.7, 0.9), (3, 0.6, 0.3)];

/// `theta` lines and `[individual_parameters]` lines for the dose attributes: compartment 1's
/// under `bare1` (`F`/`LAG` bound to `f=`/`lagtime=`), or as `F1`/`ALAG1` when `bare1` is
/// false; compartments 2..=`n_full` by their indexed name.
fn attr_lines(bare1: bool, n_full: usize, ode: bool) -> (String, String) {
    let (mut thetas, mut indiv) = (String::new(), String::new());
    for &(c, f, lag) in &ATTRS {
        if c > 1 && c > n_full {
            continue;
        }
        let (fname, lname) = match (c, bare1) {
            (1, true) if ode => ("F".to_string(), "LAGTIME".to_string()),
            (1, true) => ("FB".to_string(), "LAGB".to_string()),
            _ => (format!("F{c}"), format!("ALAG{c}")),
        };
        thetas +=
            &format!("  theta T{fname}({f}, 0.01, 1.0)\n  theta T{lname}({lag}, 0.01, 5.0)\n");
        indiv += &format!("  {fname} = T{fname}\n  {lname} = T{lname}\n");
    }
    (thetas, indiv)
}

/// An analytical model of the topology. `n_full` = 1 gives the `bare` stream's model.
fn pk_model(advan: &str, bare1: bool, n_full: usize) -> CompiledModel {
    let (thetas, indiv) = attr_lines(bare1, n_full, false);
    let bare_args = if bare1 { ", f=FB, lagtime=LAGB" } else { "" };
    let (disp_theta, disp_indiv, pk) = match advan {
        "advan2" => ("", "", format!("one_cpt_oral(cl=CL, v=V, ka=KA{bare_args})")),
        "advan4" => (
            "  theta TQ(0.5, 0.01, 10)\n  theta TV2(20, 1, 100)\n",
            "  Q = TQ\n  V2 = TV2\n",
            format!("two_cpt_oral(cl=CL, v=V, q=Q, v2=V2, ka=KA{bare_args})"),
        ),
        "advan3" => (
            "  theta TQ(0.5, 0.01, 10)\n  theta TV2(20, 1, 100)\n",
            "  Q = TQ\n  V2 = TV2\n",
            format!("two_cpt_iv(cl=CL, v=V, q=Q, v2=V2{bare_args})"),
        ),
        _ => unreachable!(),
    };
    let src = format!(
        "[parameters]\n  theta TCL(1, 0.01, 10)\n  theta TV(10, 1, 100)\n  theta TKA(1, 0.01, 10)\n\
         {disp_theta}{thetas}  omega ETA_CL ~ 0.0\n  sigma ADD ~ 0.1 (sd)\n\
         [individual_parameters]\n  CL = TCL * exp(ETA_CL)\n  V = TV\n  KA = TKA\n{disp_indiv}{indiv}\
         [structural_model]\n  pk {pk}\n[error_model]\n  DV ~ additive(ADD)\n"
    );
    parse_full_model(&src).unwrap_or_else(|e| panic!("{advan} pk model parses: {e}\n{src}")).model
}

/// The ADVAN2 topology as a hand-written `[odes]` model: depot (CMT 1) and central (CMT 2),
/// amounts, observed as `central / V`.
fn ode_model_advan2(bare1: bool, n_full: usize) -> CompiledModel {
    let (thetas, indiv) = attr_lines(bare1, n_full, true);
    let src = format!(
        "[parameters]\n  theta TCL(1, 0.01, 10)\n  theta TV(10, 1, 100)\n  theta TKA(1, 0.01, 10)\n\
         {thetas}  omega ETA_CL ~ 0.0\n  sigma ADD ~ 0.1 (sd)\n\
         [individual_parameters]\n  CL = TCL * exp(ETA_CL)\n  V = TV\n  KA = TKA\n{indiv}\
         [structural_model]\n  ode(states=[depot, central])\n\
         [odes]\n  d/dt(depot) = -KA * depot\n  d/dt(central) = KA * depot - CL/V * central\n\
         [scaling]\n  y = central / V\n[error_model]\n  DV ~ additive(ADD)\n\
         [fit_options]\n  ode_reltol = 1e-12\n  ode_abstol = 1e-14\n"
    );
    parse_full_model(&src).unwrap_or_else(|e| panic!("ode model parses: {e}\n{src}")).model
}

/// Worst relative gap (absolute below 1e-6, where `PRED` is 0 before a lagged first dose).
fn worst_gap(got: &[f64], nm: &[f64]) -> f64 {
    assert_eq!(got.len(), nm.len(), "row count");
    got.iter()
        .zip(nm)
        .map(|(&g, &n)| {
            assert!(g.is_finite(), "non-finite prediction");
            (g - n).abs() / n.abs().max(1e-6)
        })
        // nan-ok: each prediction is asserted finite above; the NONMEM digits parse finite
        .fold(0.0, f64::max)
}

/// Closed forms land on NONMEM's to the table's last printed digit (11 significant figures).
/// Measured worst gap over every leg (superposition and walk, bare and full, ADVAN2/4/3):
/// 3.51e-11 (ADVAN3 bare), macOS arm64. About 3x headroom.
const PK_TOL: f64 = 1e-10;

fn assert_pk(advan: &str, variant: &str, model: &CompiledModel) {
    let nm = nonmem_pred(advan, variant);
    for walk in [false, true] {
        let gap = worst_gap(&preds(model, &population(advan, walk)), &nm);
        eprintln!("{advan}_{variant} walk={walk}: worst rel gap {gap:.2e}");
        assert!(gap < PK_TOL, "{advan}_{variant} walk={walk}: worst rel gap {gap:.2e}");
    }
}

#[test]
fn bare_f_and_lag_are_compartment_1s_on_pk() {
    for advan in ["advan2", "advan4", "advan3"] {
        assert_pk(advan, "bare", &pk_model(advan, true, 1));
    }
}

#[test]
fn pk_reads_f_n_and_alag_n_by_name() {
    for (advan, n) in [("advan2", 2), ("advan4", 3), ("advan3", 2)] {
        // bare f=/lagtime= for compartment 1 and F{n}/ALAG{n} for the others
        assert_pk(advan, "full", &pk_model(advan, true, n));
        // F1/ALAG1 spell the bare slot
        assert_pk(advan, "full", &pk_model(advan, false, n));
    }
}

/// The old contract (bare F and lag on every dose) is far from the bare stream: the test above
/// could not pass on it. Pinned so the anchor keeps discriminating.
#[test]
fn bare_and_full_streams_differ_on_the_non_cmt1_subjects() {
    for advan in ["advan2", "advan4", "advan3"] {
        let gap = worst_gap(&nonmem_pred(advan, "full"), &nonmem_pred(advan, "bare"));
        assert!(gap > 0.1, "{advan}: bare and full streams differ by only {gap:.2e}");
    }
}

/// The ODE twin integrates at `ode_reltol = 1e-12`. Measured worst gap 3.36e-11 (`full`),
/// the table's own resolution, macOS arm64. About 3x headroom.
const ODE_TOL: f64 = 1e-10;

#[test]
fn bare_f_and_lag_are_compartment_1s_on_odes() {
    for (variant, n) in [("bare", 1), ("full", 2)] {
        for bare1 in [true, false] {
            let model = ode_model_advan2(bare1, n);
            let gap = worst_gap(
                &preds(&model, &population("advan2", false)),
                &nonmem_pred("advan2", variant),
            );
            eprintln!("odes {variant} bare1={bare1}: worst rel gap {gap:.2e}");
            assert!(gap < ODE_TOL, "odes {variant} bare1={bare1}: worst rel gap {gap:.2e}");
        }
    }
}

/// The ADVAN2 dataset with an `ORAL` column: `oral(cmt)` on dose rows, 1 on observations.
fn population_with_oral(oral: fn(u32) -> u8) -> Population {
    let csv = std::fs::read_to_string(anchor_dir().join("dose_attr_cmt_advan2.csv")).unwrap();
    let mut lines = csv.lines();
    let mut out = format!("{},ORAL\n", lines.next().unwrap());
    for l in lines {
        let f: Vec<&str> = l.split(',').collect();
        let flag = if f[5] == "1" { oral(f[4].parse().unwrap()) } else { 1 };
        out.push_str(&format!("{l},{flag}\n"));
    }
    let path = std::env::temp_dir().join(format!("ferx_3620_oral_{}.csv", std::process::id()));
    std::fs::write(&path, out).unwrap();
    let pop = read_nonmem_csv(&path, None, None).expect("dataset loads");
    let _ = std::fs::remove_file(&path);
    pop
}

/// The ferx-r #878 workaround, `F = ORAL*F_ORAL + (1-ORAL)`: before #3620 it kept the bare F
/// off the IV doses. Now the bare F reaches compartment 1 only, so the workaround is the plain
/// model, and a dose into compartment 2 that the data mislabel `ORAL=1` still gets F = 1.
#[test]
fn the_oral_flag_workaround_equals_the_plain_model() {
    let src = "[parameters]\n  theta TCL(1, 0.01, 10)\n  theta TV(10, 1, 100)\n  theta TKA(1, 0.01, 10)\n\
               theta TF(0.5, 0.01, 1.0)\n  theta TLAG(0.4, 0.01, 5.0)\n  omega ETA_CL ~ 0.0\n\
               sigma ADD ~ 0.1 (sd)\n[individual_parameters]\n  CL = TCL * exp(ETA_CL)\n  V = TV\n\
               KA = TKA\n  F = ORAL * TF + (1 - ORAL)\n  LAG = TLAG\n[covariates]\n  ORAL continuous\n\
               [structural_model]\n  pk one_cpt_oral(cl=CL, v=V, ka=KA, f=F, lagtime=LAG)\n\
               [error_model]\n  DV ~ additive(ADD)\n";
    let model = parse_full_model(src).expect("workaround model parses").model;
    let nm = nonmem_pred("advan2", "bare");
    let plain = preds(&pk_model("advan2", true, 1), &population("advan2", false));
    for (label, oral) in [
        ("ORAL marks compartment 1", (|c| u8::from(c <= 1)) as fn(u32) -> u8),
        ("every dose mislabelled ORAL=1", |_| 1),
    ] {
        let got = preds(&model, &population_with_oral(oral));
        let gap = worst_gap(&got, &nm);
        eprintln!("workaround / {label}: worst rel gap to NONMEM {gap:.2e}");
        assert!(gap < PK_TOL, "workaround / {label}: {gap:.2e}");
        assert!(worst_gap(&got, &plain) < PK_TOL, "workaround / {label} vs the plain model");
    }
}
