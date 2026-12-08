//! #3156's NONMEM anchor: `method = laplace` with `interaction = false` is NONMEM `LAPLACE`
//! without `INTERACTION`, against `nonmem_anchor/laplace_{prop,cmb}_{inter,nointer}.ctl`
//! (`$EST METHOD=1 LAPLACE [INTERACTION] MAXEVAL=0` at the warfarin example's values, NONMEM
//! 7.5.1 on `data/warfarin.csv`; `nonmem_anchor/results/laplace_*.{ext,nm.json}`).
//!
//! Without interaction the EBE search and the Laplace marginal hold each row's residual
//! variance at the population prediction `R⁰ = V(f(η = 0))`, with the exact Hessian of that
//! objective. On a proportional and a combined error model the two objectives are 34.6 and
//! 28.3 OFV units apart, so each cell separates them.
//!
//! **Tier 2** (every PR): eight evaluations (`maxiter = 0`) and one short fit, all on 10 subjects.

use ferx_core::run_model_with_data;
use ferx_core::types::FitResult;

const DATA: &str = "data/warfarin.csv";

/// NONMEM's `OBJ` (the `-1000000000` row's last column) of `nonmem_anchor/results/<name>.ext`.
fn nonmem_obj(name: &str) -> f64 {
    let path = format!("nonmem_anchor/results/{name}.ext");
    let text = std::fs::read_to_string(&path).unwrap();
    let row: Vec<&str> = text
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>())
        .find(|f| f.first() == Some(&"-1000000000"))
        .unwrap_or_else(|| panic!("{path}: no estimate row"));
    row.last().unwrap().parse().unwrap()
}

/// The warfarin example's model (`theta` and `omega` as the control streams'), with the error
/// model `error` and its sigmas `sigmas`, under `method = laplace` and `interaction`.
fn model(sigmas: &str, error: &str, interaction: bool, maxiter: usize) -> String {
    format!(
        "[parameters]
  theta TVCL(0.2, 0.001, 10)
  theta TVV(10, 0.1, 500)
  theta TVKA(1.5, 0.01, 50)
  omega ETA_CL ~ 0.09
  omega ETA_V ~ 0.04
  omega ETA_KA ~ 0.30
{sigmas}
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)
[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)
[error_model]
  DV ~ {error}
[fit_options]
  method = laplace
  interaction = {interaction}
  maxiter = {maxiter}
  covariance = false
"
    )
}

fn run(name: &str, src: &str) -> FitResult {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(format!("{name}.ferx"));
    std::fs::write(&path, src).unwrap();
    let (fit, _) = run_model_with_data(path.to_str().unwrap(), Some(DATA))
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    fit
}

const PROP: (&str, &str) = ("  sigma PROP ~ 0.15 (sd)", "proportional(PROP)");
const CMB: (&str, &str) =
    ("  sigma PROP ~ 0.15 (sd)\n  sigma ADD ~ 0.2 (sd)", "combined(PROP, ADD)");

/// Each cell against NONMEM at the same values. Measured (Linux x86_64): 2.9e-7 / 1.6e-9
/// (proportional, with / without interaction) and 3.7e-7 / −3.9e-9 (combined); each bound is
/// about 5× over its worst. The two objectives of one model are 28–35 units apart.
#[test]
fn laplace_with_and_without_interaction_matches_nonmem() {
    for (tag, (sigmas, error)) in [("prop", PROP), ("cmb", CMB)] {
        let mut ofv = Vec::new();
        for interaction in [true, false] {
            let name = format!("laplace_{tag}_{}", if interaction { "inter" } else { "nointer" });
            let fit = run(&name, &model(sigmas, error, interaction, 0));
            let want = nonmem_obj(&name);
            eprintln!("{name}: ferx {:.9} NONMEM {want:.9} diff {:e}", fit.ofv, fit.ofv - want);
            let bound = if interaction { 2e-6 } else { 2e-8 };
            assert!((fit.ofv - want).abs() < bound, "{name}: {} vs NONMEM {want}", fit.ofv);
            ofv.push(fit.ofv);
        }
        assert!(ofv[0] - ofv[1] > 20.0, "{tag}: the two objectives {ofv:?}");
    }
}

/// An additive variance does not read the prediction, so the frozen objective is the
/// interaction one: the same OFV bit for bit, and the analytic route.
#[test]
fn an_additive_error_without_interaction_is_the_interaction_objective() {
    let additive = ("  sigma ADD ~ 0.3 (sd)", "additive(ADD)");
    let [on, off] = [true, false].map(|i| run("add", &model(additive.0, additive.1, i, 0)));
    assert_eq!(on.ofv.to_bits(), off.ofv.to_bits(), "{} vs {}", on.ofv, off.ofv);
}

/// A fit from the control streams' values converges on the frozen objective, on its analytic
/// outer gradient (no subject falls back to finite differences), and ends below the start.
#[test]
fn a_fit_without_interaction_converges() {
    let start = run("start", &model(PROP.0, PROP.1, false, 0)).ofv;
    let fit = run("fit", &model(PROP.0, PROP.1, false, 300));
    assert!(fit.converged, "{:?}", fit.warnings);
    assert!(!fit.warnings.iter().any(|w| w.contains("finite-difference")), "{:?}", fit.warnings);
    assert!(fit.ofv < start - 1.0, "{} vs the start's {start}", fit.ofv);
}

/// A non-interaction `agq_eval_only` readout after `gn` (#3156 review): the GN stage keeps its
/// own (interaction) flag, and the contributions are the readout's terms at its own modes, so
/// they sum to its OFV. Before, the key reached GN and the terms were taken at GN's EBEs.
#[test]
fn a_readout_without_interaction_leaves_gn_alone_and_sums_to_its_ofv() {
    let src = model(PROP.0, PROP.1, false, 0)
        .replace("method = laplace", "method = [gn, laplace]\n  agq_eval_only = true");
    let fit = run("chain", &src);
    assert!(fit.interaction, "the GN stage's flag");
    let sum: f64 = fit.subjects.iter().map(|s| s.ofv_contribution).sum();
    assert!((sum - fit.ofv).abs() < 1e-8, "contributions {sum} vs OFV {}", fit.ofv);
}
