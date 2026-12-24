//! NONMEM anchor for SAEM's additive mu-reference (#2540), split and inline (#2544).
//!
//! `nonmem_anchor/saem_additive_mu.ferx` is `level_se_mbma_fit.ferx` with every θ but
//! TVE0 held at NONMEM `level_se_a`'s optimum, so only TVE0 and ω² are free and η
//! enters linearly with a fixed residual: FOCEI is the exact likelihood, and
//! `level_se_a`'s objective (165.826023) is the MLE of this model too.
//!
//! - `saem_additive_mu.ctl`: NONMEM SAEM with `MU_1 = THETA(1)`, `E0 = MU_1 + ETA(1)`,
//!   then `METHOD=1 MAXEVAL=0` to score the estimate. It reaches the MLE: 165.826056
//!   at seed 12345, and 165.8260–165.8261 over seeds 12345, 2, 3, 7, 11.
//! - `saem_additive_mu_inline.ctl`: the mu-reference written on one line, `BASE = MU_1 +
//!   PLA + ETA(1)`. Its final `.ext` rows are bit-identical to `saem_additive_mu.ctl`'s:
//!   NONMEM does not care how the line is spelled.
//! - `saem_additive_mu_nomu.ctl`: the same without `MU_1`. 171.417778 at seed 12345,
//!   167.41–174.32 over the five seeds. The un-mu-referenced shape is off in NONMEM
//!   too, which is what makes this a defect of the shape and not of ferx's sampler.
//!
//! ferx before #2540 took no additive mu-reference at all, so `E0 = TVE0 + ETA_E0`
//! landed where NONMEM's no-`MU` run does (168.54–172.76 over the same five seeds).
//! With the natural-scale shift it reaches 165.8260–165.8266. TVE0's lower bound is
//! 0, so it packs as `log θ`: this fixture runs the repacking arm of the shift, the
//! one the shipped MBMA example needs.
//!
//! Since #2544 the inline spelling (`BASE = TVE0 + PLAFIX + ETA_E0`,
//! `saem_additive_mu_inline.ferx`) is the same mu-reference, and gives the split
//! spelling's fit bit for bit under the kernels that take no gradient. The control is `saem_additive_mu_shared.ferx`: the
//! inline line with TVE0 also read in `[structural_model]` (`+ 0 * TVE0`), the same
//! likelihood, which is not a mu-reference and must stay off the MLE. Before #2544 the
//! inline spelling sat where the control does (168.54–172.76 over the five seeds).

use std::collections::HashMap;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The final row (`ITERATION = -1000000000`) of the **last** table in a NONMEM `.ext`,
/// by column name. In these streams that is the `MAXEVAL=0` FOCEI step, whose `OBJ`
/// is the exact −2 log L at the SAEM estimate.
fn ext_last(name: &str) -> HashMap<String, f64> {
    let text = std::fs::read_to_string(root().join("nonmem_anchor/results").join(name)).unwrap();
    let mut names: Vec<String> = Vec::new();
    let mut last = HashMap::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        match fields.first() {
            Some(&"TABLE") | None => continue,
            Some(&"ITERATION") => names = fields.iter().map(|s| s.to_string()).collect(),
            Some(&"-1000000000") => {
                last = names
                    .iter()
                    .cloned()
                    .zip(fields.iter().map(|v| v.parse::<f64>().unwrap()))
                    .collect();
            }
            Some(_) => {}
        }
    }
    assert!(!last.is_empty(), "{name}: no final estimates");
    last
}

fn fit(model: &str) -> ferx_core::types::FitResult {
    fit_with(model, |_| {})
}

fn fit_with(
    model: &str, edit: impl FnOnce(&mut ferx_core::types::FitOptions),
) -> ferx_core::types::FitResult {
    let prep = ferx_core::prepare_run(
        root().join("nonmem_anchor").join(model).to_str().unwrap(),
        Some(root().join("nonmem_anchor/saem_additive_mu.csv").to_str().unwrap()),
    )
    .expect("prepare");
    let mut opts = ferx_core::types::FitOptions {
        verbose: false,
        // NONMEM scored these estimates with FOCEI (`METHOD=1 MAXEVAL=0`), so the oracle is the
        // FOCE/Laplace readout, not the importance-sampled default of #2973.
        saem_ofv: ferx_core::types::SaemOfv::Focei,
        ..prep.parsed.fit_options.clone()
    };
    edit(&mut opts);
    ferx_core::fit(&prep.parsed.model, &prep.population, &prep.init_params, &opts).expect("fit")
}

#[test]
fn saem_additive_mu_reference_reaches_the_mle_like_nonmem_mu() {
    let mle = ext_last("level_se_a.ext")["OBJ"];
    let nm_mu = ext_last("saem_additive_mu.ext");
    let nm_nomu = ext_last("saem_additive_mu_nomu.ext");
    // The oracle itself: NONMEM with MU reaches the MLE, NONMEM without it does not.
    assert!((nm_mu["OBJ"] - mle).abs() < 1e-3, "NONMEM MU {} vs MLE {mle}", nm_mu["OBJ"]);
    assert!(nm_nomu["OBJ"] > mle + 1.0, "NONMEM no-MU {} vs MLE {mle}", nm_nomu["OBJ"]);

    // NONMEM is spelling-invariant: the inline `MU_1` stream ends bit-identical to the
    // split one, in the SAEM table and the scored one alike.
    let nm_inline = ext_last("saem_additive_mu_inline.ext");
    for key in ["THETA1", "OMEGA(1,1)", "OBJ"] {
        assert_eq!(
            nm_inline[key].to_bits(),
            nm_mu[key].to_bits(),
            "NONMEM inline vs split {key}: {} vs {}",
            nm_inline[key],
            nm_mu[key]
        );
    }

    let split = fit("saem_additive_mu.ferx");
    let inline = fit("saem_additive_mu_inline.ferx");
    // The control runs the pre-#2986 E-step and schedule (the random-walk kernels, 150 + 250
    // iterations, one chain), where the margins below were measured: it shows what
    // mu-referencing buys at a fixed budget. At the current defaults (HMC, automatic
    // exploration, 1000 accumulation iterations, two chains) the non-mu-referenced spelling
    // also gets close (measured 166.12, MLE + 0.30), and HMC alone at the old schedule
    // reaches MLE + 0.024 at the default seed (Linux CI).
    let shared = fit_with("saem_additive_mu_shared.ferx", |o| {
        o.saem_kernel = ferx_core::types::SaemKernel::RandomWalk;
        o.saem_n_exploration = Some(150);
        o.saem_n_convergence = 250;
        o.saem_n_chains = 1;
    });
    assert!(split.ofv.is_finite() && inline.ofv.is_finite() && shared.ofv.is_finite());
    // The realised gaps, so a passing run on another platform still records its digits.
    eprintln!(
        "saem_additive_mu: split OFV - MLE {:.3e}, TVE0 - NONMEM {:.3e}, omega2 - NONMEM \
         {:.3e}, inline - split OFV {:.3e}, shared OFV - MLE {:.3}",
        split.ofv - mle,
        split.theta[0] - nm_mu["THETA1"],
        split.omega[(0, 0)] - nm_mu["OMEGA(1,1)"],
        inline.ofv - split.ofv,
        shared.ofv - mle
    );

    // Measured: 1.571e-4 above the MLE at the default seed, the same printed digits on
    // macOS arm64 and Linux x86_64 (slow-tests run 41222935329), and at most 6.3e-4
    // above it over seeds 12345, 2, 3, 7, 11 (macOS). The bound is 8× that spread, so a platform
    // whose chain takes a different path still passes, while the pre-#2540 behaviour
    // (≥ 2.7 above on every seed) fails by three orders of magnitude.
    assert!(
        (split.ofv - mle).abs() < 5e-3,
        "split E0 = TVE0 + ETA_E0: OFV {} vs MLE {mle}",
        split.ofv
    );
    // TVE0 48.767 against NONMEM 48.758 (five-seed ferx 48.759–48.781); ω² 5.174
    // against 5.164 (ferx 5.135–5.210). Bounds about twice the worst five-seed gap.
    assert!(
        (split.theta[0] - nm_mu["THETA1"]).abs() < 0.05,
        "TVE0: ferx {} vs NONMEM MU {}",
        split.theta[0],
        nm_mu["THETA1"]
    );
    assert!(
        (split.omega[(0, 0)] - nm_mu["OMEGA(1,1)"]).abs() < 0.15,
        "omega2: ferx {} vs NONMEM MU {}",
        split.omega[(0, 0)],
        nm_mu["OMEGA(1,1)"]
    );

    // #2544: the inline spelling is the split one's mu-reference, so SAEM takes the same path.
    // Asserted on the kernels that read the likelihood alone, where it holds bit for bit
    // (seeds 1..=10 too); the OFV sums the same terms in a different association for the two
    // spellings and is held to 1e-12 relative (measured: 3.4e-16). The default's gradient
    // kernel moves along those sums, and a chain amplifies a difference in the last bit: from
    // 1e-15 it grows smoothly to at most 1.1e-5 (TVE0) and 5.0e-4 (ω²) relative over seeds
    // 1..=10, under a twentieth of the five-seed ranges above. There each is held to NONMEM.
    let path = |m: &str| fit_with(m, |o| o.saem_kernel = ferx_core::types::SaemKernel::Nonmem);
    let (a, b) = (path("saem_additive_mu_inline.ferx"), path("saem_additive_mu.ferx"));
    for (what, a, b) in
        [("TVE0", a.theta[0], b.theta[0]), ("omega2", a.omega[(0, 0)], b.omega[(0, 0)])]
    {
        assert_eq!(a.to_bits(), b.to_bits(), "inline vs split {what}: {a} vs {b}");
    }
    let ofv_rel = (a.ofv - b.ofv).abs() / b.ofv.abs();
    assert!(ofv_rel < 1e-12, "inline vs split OFV: {} vs {} ({ofv_rel:e})", a.ofv, b.ofv);
    assert!((inline.ofv - mle).abs() < 5e-3, "inline: OFV {} vs MLE {mle}", inline.ofv);
    assert!(
        (inline.omega[(0, 0)] - nm_inline["OMEGA(1,1)"]).abs() < 0.15,
        "omega2: ferx inline {} vs NONMEM inline MU {}",
        inline.omega[(0, 0)],
        nm_inline["OMEGA(1,1)"]
    );
    assert!(
        (inline.theta[0] - nm_inline["THETA1"]).abs() < 0.05,
        "TVE0: ferx inline {} vs NONMEM inline MU {}",
        inline.theta[0],
        nm_inline["THETA1"]
    );

    // The control: TVE0 also read in [structural_model], so it is not mu-referenced and
    // stays off the MLE. Before #3021 it measured 172.663 at the default seed and
    // 168.54–172.76 over five (what the inline spelling gave before #2544). On the hashed
    // streams (#3021) its distance above the MLE scatters widely: 0.845 at the default
    // seed and 0.233–13.65 over seeds 1..=20, while the split mu-reference sits at most
    // 0.00034 above (macOS aarch64; the default seed matches Linux x86_64 CI to the
    // printed digit). 0.05 is 4.7x below the lowest control and ~150x above the highest
    // mu-referenced fit, so it still separates the shapes on every seed measured.
    // The control runs main's former 150 + 250 single-chain schedule (pinned above), where
    // these numbers were measured; at the #2986 defaults it reaches MLE + 0.30.
    assert!(
        shared.ofv > mle + 0.05,
        "shared BASE = TVE0 + PLAFIX + ETA_E0 with TVE0 read elsewhere must stay off the \
         MLE: {}",
        shared.ofv
    );

    // What each spelling is told. Neither mu-referenced one is warned. The control names
    // BASE and says why splitting would not help, since its theta is read elsewhere.
    let not_mu = |f: &ferx_core::types::FitResult| {
        f.warnings.iter().find(|w| w.contains("not mu-referenced:")).cloned()
    };
    assert_eq!(not_mu(&split), None, "split: {:?}", split.warnings);
    assert_eq!(not_mu(&inline), None, "inline: {:?}", inline.warnings);
    let w = not_mu(&shared).expect("shared: non-mu-referenced warning");
    assert!(w.contains("not mu-referenced: BASE."), "{w}");
    assert!(
        w.contains("That THETA and that ETA must reach the model only through that line"),
        "{w}"
    );
    assert!(w.contains("splitting the line does not help"), "{w}");
    assert!(!w.contains("a line of their own"), "{w}");
}
