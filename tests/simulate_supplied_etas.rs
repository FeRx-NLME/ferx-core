//! Simulating a fit's subjects at supplied random effects (#3424).
//!
//! T0 freezes today's seeded `simulate_with_options` stream — DV and IPRED, bit for
//! bit — on an IOV model and a time-varying-covariate model, before any simulate
//! code changes. A run without supplied η must stay byte-identical: the η draw, the κ
//! draw and the residual draw keep their order.
//!
//! The frozen values are FNV-1a hashes of each row's `(DV, IPRED)` bits. They depend
//! on the OS math library (`exp`), so each reference platform has its own constant,
//! measured there (Linux via `tools/linux-test.sh`, the reference; macOS natively).
//!
//! Tier 2: no fit, the model's own initial values.

use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::types::{CompiledModel, Population};
use ferx_core::{read_nonmem_csv, simulate_with_options, SimulateOptions, SimulationResult};

/// The `tvcov_convergence.rs` model: WT steps twice per subject in `tvcov_oral_wt.csv`.
const TV: &str = r#"
[parameters]
  theta TVCL(0.3, 0.01, 10.0)
  theta TVV(15.0, 1.0, 200.0)
  theta TVKA(1.8, 0.05, 20.0)
  theta THETA_WT(0.4, 0.01, 2.0)
  omega ETA_CL ~ 0.05
  omega ETA_V  ~ 0.05
  sigma PROP_ERR ~ 0.01 (sd)
[individual_parameters]
  CL = TVCL * (WT/70)^THETA_WT * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA
[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)
[covariates]
  WT continuous
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

fn iov_case() -> (CompiledModel, Population) {
    let src = std::fs::read_to_string("examples/warfarin_iov.ferx").unwrap();
    let model = parse_full_model(&src).unwrap().model;
    let pop =
        read_nonmem_csv(std::path::Path::new("data/warfarin_iov.csv"), None, Some("OCC")).unwrap();
    (model, pop)
}

fn tv_case() -> (CompiledModel, Population) {
    let model = parse_full_model(TV).unwrap().model;
    let pop = read_nonmem_csv(std::path::Path::new("data/tvcov_oral_wt.csv"), None, None).unwrap();
    (model, pop)
}

/// FNV-1a over the row count and each row's `(DV, IPRED)` bits, in row order.
fn stream_hash(rows: &[SimulationResult]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |x: u64| {
        for b in x.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    eat(rows.len() as u64);
    for r in rows {
        let dv = r.outcome.continuous_value();
        assert!(dv.is_finite() && r.ipred.is_finite(), "non-finite row {r:?}");
        eat(dv.to_bits());
        eat(r.ipred.to_bits());
    }
    h
}

fn seeded_hash(model: &CompiledModel, pop: &Population) -> (usize, u64) {
    let opts = SimulateOptions { seed: Some(3424), ..Default::default() };
    let rows = simulate_with_options(model, pop, &model.default_params, 2, &opts).unwrap();
    (rows.len(), stream_hash(&rows))
}

/// T0. Catches any change to the draw order of a run without supplied η (draw κ before
/// η, skip the η normals, move the residual draw): the hash moves.
#[test]
fn t0_seeded_stream_without_supplied_etas_is_frozen() {
    let (iov_model, iov_pop) = iov_case();
    let (tv_model, tv_pop) = tv_case();
    let iov = seeded_hash(&iov_model, &iov_pop);
    let tv = seeded_hash(&tv_model, &tv_pop);
    eprintln!("T0 iov = ({}, {:#018x}), tv = ({}, {:#018x})", iov.0, iov.1, tv.0, tv.1);
    // Linux measured at 9ce26639e on aarch64 and x86_64 (glibc 2.41): the same bits.
    let (want_iov, want_tv) = if cfg!(target_os = "macos") {
        ((440, 0x3947_84ed_6ce6_19d4u64), (144, 0x8ba2_7d23_3993_edfcu64))
    } else {
        ((440, 0xad00_6390_06f7_f296u64), (144, 0x18b9_0714_ff60_6b3eu64))
    };
    assert_eq!(iov, want_iov, "warfarin_iov seeded stream moved");
    assert_eq!(tv, want_tv, "tvcov_oral_wt seeded stream moved");
}
