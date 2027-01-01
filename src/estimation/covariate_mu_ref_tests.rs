use super::*;
use crate::types::{MuTransform, Population};
#[allow(unused_imports)]
use ferx_model::internal::*;
use nalgebra::DMatrix;
use std::io::Write;

const ADDITIVE_MODEL: &str = crate::test_models::ONE_CPT_IV_19;

fn model(src: &str) -> CompiledModel {
    crate::parser::model_parser::parse_model_string(src).expect("model parses")
}

/// One subject per CRCL value: a dose at 0 and one observation at 1 h.
fn pop_with_crcl(crcl: &[f64]) -> Population {
    let mut csv = String::from("ID,TIME,DV,AMT,EVID,CMT,CRCL\n");
    for (i, c) in crcl.iter().enumerate() {
        let id = i + 1;
        csv.push_str(&format!("{id},0,0,100,1,1,{c}\n{id},1,5.0,0,0,1,{c}\n"));
    }
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(csv.as_bytes()).unwrap();
    crate::io::datareader::read_nonmem_csv(f.path(), Some(&["CRCL"]), None).unwrap()
}

/// Two-record subject whose CRCL changes between the dose and the sample.
fn pop_time_varying() -> Population {
    let csv = "ID,TIME,DV,AMT,EVID,CMT,CRCL\n1,0,0,100,1,1,60\n1,1,5.0,0,0,1,80\n2,0,0,100,1,1,100\n2,1,4.0,0,0,1,100\n";
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(csv.as_bytes()).unwrap();
    crate::io::datareader::read_nonmem_csv(f.path(), Some(&["CRCL"]), None).unwrap()
}

const CRCL_GRID: [f64; 12] =
    [40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0, 150.0];

fn diag_omega(vars: &[f64]) -> DMatrix<f64> {
    DMatrix::from_diagonal(&nalgebra::DVector::from_column_slice(vars))
}

fn only_group<'m>(
    m: &'m CompiledModel, pop: &Population, omega: &DMatrix<f64>,
) -> CovariateMuGroup<'m> {
    let fixed = vec![false; m.theta_names.len()];
    let (mut groups, notes) = resolve_covariate_mu_groups(m, pop, &[], &fixed, omega);
    assert!(notes.is_empty(), "unexpected notes: {notes:?}");
    assert_eq!(groups.len(), 1, "exactly one group expected");
    groups.remove(0)
}

/// Etas that place every subject's φ exactly at the planted typical value:
/// `η_i = g(A_i(θ_true)) − g(A_i(θ_start))`, so the exact solver's optimum *is*
/// θ_true and the test has a closed-form answer, not a tolerance story.
fn planted_etas(
    g: &CovariateMuGroup<'_>, pop: &Population, start: &[f64], truth: &[f64],
) -> Vec<Vec<f64>> {
    let mu_s = g.members[0].mus(start, pop);
    let mu_t = g.members[0].mus(truth, pop);
    (0..pop.subjects.len()).map(|i| vec![mu_t[i] - mu_s[i], 0.0]).collect()
}

/// [`ADDITIVE_MODEL`] with `TH_CRCL` also feeding bioavailability, so the
/// observation likelihood still depends on it once `φ_CL` is preserved.
const SHARED_THETA_MODEL: &str = r"
[parameters]
  theta TVCL(150.0, 0.0, 1000.0)
  theta TH_CRCL(2.0, 0.0, 50.0)
  theta TVV(10.0, 0.1, 1000.0)
  omega ETA_CL ~ 0.2
  omega ETA_V ~ 0.1
  sigma EPS ~ 0.04 FIX

[individual_parameters]
  CL = (TVCL + (CRCL - 90.0) * TH_CRCL) * exp(ETA_CL)
  V  = TVV * exp(ETA_V)
  FR = TH_CRCL * 0.01

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=1.0, f=FR)

[error_model]
  DV ~ proportional(EPS)
";

/// The exact engine drops the data term. That is only legitimate when the
/// group's thetas reach the data through this typical value alone — here
/// `TH_CRCL` also sets `FR`, so the group must keep the term instead.
/// [`additive_group_is_detected_and_time_constant`] is the control: the same
/// covariate model with an unshared `TH_CRCL` does take the exact engine.
#[test]
fn a_theta_the_rest_of_the_model_reads_keeps_the_data_term() {
    let m = model(SHARED_THETA_MODEL);
    assert_eq!(m.covariate_mu_refs.len(), 1);
    assert_eq!(m.covariate_mu_refs[0].shared_thetas, vec!["TH_CRCL"]);

    let pop = pop_with_crcl(&CRCL_GRID);
    let omega = diag_omega(&[0.2, 0.1]);
    let free = vec![false; m.theta_names.len()];
    let (groups, notes) = resolve_covariate_mu_groups(&m, &pop, &[], &free, &omega);
    assert_eq!(groups.len(), 1, "the group is still estimated, just differently");
    assert!(groups[0].needs_data_term);
    assert!(
        notes.iter().any(|n| n.contains("TH_CRCL")),
        "the user is told which theta forced it: {notes:?}"
    );

    // A FIXed theta never moves, so no term can be mis-maximised in it and the
    // exact engine stays available. Without this the check above is satisfied by
    // routing on the mere presence of a name in `shared_thetas`.
    let mut fixed = vec![false; m.theta_names.len()];
    fixed[m.theta_names.iter().position(|t| t == "TH_CRCL").expect("TH_CRCL is declared")] = true;
    let (groups, _) = resolve_covariate_mu_groups(&m, &pop, &[], &fixed, &omega);
    assert_eq!(groups.len(), 1);
    assert!(!groups[0].needs_data_term);
}

#[test]
fn additive_group_is_detected_and_time_constant() {
    let m = model(ADDITIVE_MODEL);
    assert_eq!(m.covariate_mu_refs.len(), 1);
    let spec = &m.covariate_mu_refs[0];
    assert_eq!(spec.eta_name, "ETA_CL");
    assert_eq!(spec.theta_names, vec!["TVCL", "TH_CRCL"]);
    assert_eq!(spec.transform, MuTransform::Log);
    assert_eq!(spec.covariate_names, vec!["CRCL"]);
    // The additive form matches no single-anchor pattern, so `mu_refs` is
    // exactly what it was before #619: V only.
    assert!(!m.mu_refs.contains_key("ETA_CL"));
    assert!(m.mu_refs.contains_key("ETA_V"));

    let pop = pop_with_crcl(&CRCL_GRID);
    let g = only_group(&m, &pop, &diag_omega(&[0.2, 0.1]));
    assert_eq!(g.members[0].eta_idx, 0);
    assert_eq!(g.theta_idx, vec![0, 1]);
    assert!(!g.needs_data_term);
}

#[test]
fn mu_is_log_of_the_typical_value_per_subject() {
    let m = model(ADDITIVE_MODEL);
    let pop = pop_with_crcl(&[40.0, 140.0]);
    let g = only_group(&m, &pop, &diag_omega(&[0.2, 0.1]));
    let theta = [120.0, 1.4, 10.0];
    let mus = g.members[0].mus(&theta, &pop);
    assert!((mus[0] - (120.0 + (40.0 - 90.0) * 1.4f64).ln()).abs() < 1e-12);
    assert!((mus[1] - (120.0 + (140.0 - 90.0) * 1.4f64).ln()).abs() < 1e-12);
    // A non-positive lognormal typical value is inadmissible, not log(1e-30).
    assert!(g.members[0].mu(&[10.0, 2.0, 10.0], &pop.subjects[0]).is_nan());
}

#[test]
fn exact_solver_recovers_planted_thetas() {
    let m = model(ADDITIVE_MODEL);
    let pop = pop_with_crcl(&CRCL_GRID);
    let omega = diag_omega(&[0.2, 0.1]);
    let g = only_group(&m, &pop, &omega);
    let start = [150.0, 2.0, 10.0];
    let truth = [120.0, 1.4, 10.0];
    let etas = planted_etas(&g, &pop, &start, &truth);
    let fixed = [false, false, false];
    let input = GroupStepInput {
        theta: &start,
        theta_lower: &m.default_params.theta_lower,
        theta_upper: &m.default_params.theta_upper,
        theta_fixed: &fixed,
        theta_packs_log: &[true, true, true],
        omega: &omega,
        etas: &etas,
    };
    let out = g.solve_exact(&pop, &input).expect("solvable");
    assert!((out[0] - 120.0).abs() < 1e-6, "TVCL = {}", out[0]);
    assert!((out[1] - 1.4).abs() < 1e-8, "TH_CRCL = {}", out[1]);
    assert_eq!(out[2], 10.0, "a theta outside the group is untouched");
}

#[test]
fn exact_solver_leaves_a_fixed_theta_alone() {
    let m = model(ADDITIVE_MODEL);
    let pop = pop_with_crcl(&CRCL_GRID);
    let omega = diag_omega(&[0.2, 0.1]);
    let g = only_group(&m, &pop, &omega);
    let start = [150.0, 2.0, 10.0];
    let truth = [120.0, 1.4, 10.0];
    let etas = planted_etas(&g, &pop, &start, &truth);
    let fixed = [true, false, false];
    let input = GroupStepInput {
        theta: &start,
        theta_lower: &m.default_params.theta_lower,
        theta_upper: &m.default_params.theta_upper,
        theta_fixed: &fixed,
        theta_packs_log: &[true, true, true],
        omega: &omega,
        etas: &etas,
    };
    let out = g.solve_exact(&pop, &input).expect("solvable");
    assert_eq!(out[0], 150.0, "FIXed TVCL must not move");
    assert!(out[1] < 2.0, "the free slope compensates: {}", out[1]);
    // With every group theta FIXed there is nothing to solve.
    let all_fixed = [true, true, false];
    let input2 = GroupStepInput { theta_fixed: &all_fixed, ..input };
    assert!(g.solve_exact(&pop, &input2).is_none());
}

#[test]
fn exact_solver_clamps_to_the_declared_bounds() {
    let src =
        ADDITIVE_MODEL.replace("theta TH_CRCL(2.0, 0.0, 50.0)", "theta TH_CRCL(0.5, 0.0, 1.0)");
    let m = model(&src);
    let pop = pop_with_crcl(&CRCL_GRID);
    let omega = diag_omega(&[0.2, 0.1]);
    let g = only_group(&m, &pop, &omega);
    let start = [150.0, 0.5, 10.0];
    let truth = [120.0, 1.4, 10.0]; // slope truth above the upper bound 1.0
    let etas = planted_etas(&g, &pop, &start, &truth);
    let fixed = [false; 3];
    let input = GroupStepInput {
        theta: &start,
        theta_lower: &m.default_params.theta_lower,
        theta_upper: &m.default_params.theta_upper,
        theta_fixed: &fixed,
        theta_packs_log: &[true, true, true],
        omega: &omega,
        etas: &etas,
    };
    let out = g.solve_exact(&pop, &input).expect("solvable");
    assert!(out[1] <= 1.0 + 1e-12, "slope must respect the bound: {}", out[1]);
    assert!(out[1] > 0.99, "and sit at it: {}", out[1]);
}

#[test]
fn exact_solver_declines_an_inadmissible_start() {
    let m = model(ADDITIVE_MODEL);
    let pop = pop_with_crcl(&[40.0, 140.0]);
    let omega = diag_omega(&[0.2, 0.1]);
    let g = only_group(&m, &pop, &omega);
    // 10 + (40 − 90)·2 < 0: the subject's lognormal typical value is not positive.
    let start = [10.0, 2.0, 10.0];
    let etas = vec![vec![0.0, 0.0]; 2];
    let fixed = [false; 3];
    let input = GroupStepInput {
        theta: &start,
        theta_lower: &m.default_params.theta_lower,
        theta_upper: &m.default_params.theta_upper,
        theta_fixed: &fixed,
        theta_packs_log: &[true, true, true],
        omega: &omega,
        etas: &etas,
    };
    assert!(g.solve_exact(&pop, &input).is_none());
}

/// With a block Ω the other component's residual enters the target through
/// `W_kl / W_kk`. Plant etas so that the *corrected* target sits exactly at
/// θ_true: the solver must land there, and would not if it ignored the cross
/// term.
#[test]
fn exact_solver_folds_the_block_omega_cross_term() {
    let m = model(ADDITIVE_MODEL);
    let pop = pop_with_crcl(&CRCL_GRID);
    let omega = DMatrix::from_row_slice(2, 2, &[0.2, 0.08, 0.08, 0.1]);
    let g = only_group(&m, &pop, &omega);
    let w = omega.clone().try_inverse().unwrap();
    let c = w[(0, 1)] / w[(0, 0)];
    assert!(c.abs() > 0.1, "the fixture must have a live cross term: {c}");
    let start = [150.0, 2.0, 10.0];
    let truth = [120.0, 1.4, 10.0];
    let mu_s = g.members[0].mus(&start, &pop);
    let mu_t = g.members[0].mus(&truth, &pop);
    let etas: Vec<Vec<f64>> = (0..pop.subjects.len())
        .map(|i| {
            let eta_v = 0.3 * ((i as f64) - 5.5); // a V residual with non-zero mean structure
            vec![mu_t[i] - mu_s[i] - c * eta_v, eta_v]
        })
        .collect();
    let fixed = [false; 3];
    let input = GroupStepInput {
        theta: &start,
        theta_lower: &m.default_params.theta_lower,
        theta_upper: &m.default_params.theta_upper,
        theta_fixed: &fixed,
        theta_packs_log: &[true, true, true],
        omega: &omega,
        etas: &etas,
    };
    let out = g.solve_exact(&pop, &input).expect("solvable");
    assert!((out[0] - 120.0).abs() < 1e-5, "TVCL = {}", out[0]);
    assert!((out[1] - 1.4).abs() < 1e-7, "TH_CRCL = {}", out[1]);

    // Control: the same etas under a *diagonal* Ω solve to a different point,
    // so the assertion above cannot be satisfied by ignoring the cross term.
    let diag = diag_omega(&[0.2, 0.1]);
    let g2 = only_group(&m, &pop, &diag);
    let input2 = GroupStepInput { omega: &diag, ..input };
    let out2 = g2.solve_exact(&pop, &input2).expect("solvable");
    assert!((out2[1] - 1.4).abs() > 1e-3, "control must differ: {}", out2[1]);
}

/// The numerical engine's prior term must reproduce the exact engine when the
/// data term is constant — that is the check on its quadratic form.
#[test]
fn numerical_solver_matches_exact_when_the_data_term_is_constant() {
    let m = model(ADDITIVE_MODEL);
    let pop = pop_with_crcl(&CRCL_GRID);
    let omega = diag_omega(&[0.2, 0.1]);
    let g = only_group(&m, &pop, &omega);
    let start = [150.0, 2.0, 10.0];
    let truth = [120.0, 1.4, 10.0];
    let etas = planted_etas(&g, &pop, &start, &truth);
    let fixed = [false; 3];
    let input = GroupStepInput {
        theta: &start,
        theta_lower: &m.default_params.theta_lower,
        theta_upper: &m.default_params.theta_upper,
        theta_fixed: &fixed,
        theta_packs_log: &[true, true, true],
        omega: &omega,
        etas: &etas,
    };
    let out = g.solve_numerical(&pop, &input, 200, &|_theta, _shift| 0.0).expect("solvable");
    assert!((out[0] - 120.0).abs() < 0.5, "TVCL = {}", out[0]);
    assert!((out[1] - 1.4).abs() < 0.01, "TH_CRCL = {}", out[1]);
}

#[test]
fn numerical_solver_passes_the_phi_preserving_shift_to_the_data_term() {
    let m = model(ADDITIVE_MODEL);
    let pop = pop_with_crcl(&CRCL_GRID);
    let omega = diag_omega(&[0.2, 0.1]);
    let g = only_group(&m, &pop, &omega);
    let start = [150.0, 2.0, 10.0];
    let etas = vec![vec![0.0, 0.0]; pop.subjects.len()];
    let fixed = [false; 3];
    let input = GroupStepInput {
        theta: &start,
        theta_lower: &m.default_params.theta_lower,
        theta_upper: &m.default_params.theta_upper,
        theta_fixed: &fixed,
        theta_packs_log: &[true, true, true],
        omega: &omega,
        etas: &etas,
    };
    let mu_old = g.members[0].mus(&start, &pop);
    let seen = std::cell::Cell::new(false);
    // Recorded, not asserted, inside the callback: it runs under NLopt's C
    // frame, where a panic cannot unwind and aborts the whole test binary.
    let wrong: std::cell::RefCell<Option<String>> = std::cell::RefCell::new(None);
    let pop_ref = &pop;
    let g_ref = &g;
    let data = |theta: &[f64], shifts: &[Vec<f64>]| -> f64 {
        let mu_new = g_ref.members[0].mus(theta, pop_ref);
        if shifts.len() != 1 {
            wrong.replace(Some(format!("{} shifts for one member", shifts.len())));
        } else {
            for i in 0..shifts[0].len() {
                if (shifts[0][i] - (mu_old[i] - mu_new[i])).abs() >= 1e-12 {
                    wrong.replace(Some(format!("subject {i}: shift {}", shifts[0][i])));
                }
            }
        }
        seen.set(true);
        0.0
    };
    g.solve_numerical(&pop, &input, 5, &data).expect("solvable");
    assert!(seen.get(), "the data term must have been evaluated");
    assert_eq!(wrong.into_inner(), None);
}

#[test]
fn time_varying_covariate_keeps_the_data_term() {
    let m = model(ADDITIVE_MODEL);
    let pop = pop_time_varying();
    let g = only_group(&m, &pop, &diag_omega(&[0.2, 0.1]));
    assert!(g.needs_data_term);
}

// ── a group colliding with another eta's single-anchor pair (#1630) ─────────

/// `CL`'s typical value reads `TVV1`, the plain single-anchor mu-reference of
/// `ETA_V1` (sub-case B of #1630). Both mu's are linear in
/// `β = (log TVV1, log TH_R, TH_WT)`: `mu_V1 = log TVV1`,
/// `mu_CL = log TVV1 + log TH_R + TH_WT·log(WT/70)` — so the joint step has a
/// closed-form answer to check against. `{tvv1_lo}` is `TVV1`'s lower bound,
/// `{v1}` the right-hand side of `V1`.
fn anchor_collision_model(tvv1_lo: &str, v1: &str) -> CompiledModel {
    model(&format!(
        r"
[parameters]
  theta TVV1(40.0, {tvv1_lo}, 500.0)
  theta TH_R(0.1, 0.001, 10.0)
  theta TH_WT(0.6, -5.0, 5.0)
  omega ETA_V1 ~ 0.15
  omega ETA_CL ~ 0.2
  sigma EPS ~ 0.04 FIX

[individual_parameters]
  V1 = {v1}
  CL = TVV1 * TH_R * (WT / 70)^TH_WT * exp(ETA_CL)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V1, ka=1.0)

[error_model]
  DV ~ proportional(EPS)
"
    ))
}

/// The plain model of [`anchor_collision_model`].
fn plain_anchor_collision_model() -> CompiledModel {
    anchor_collision_model("1.0", "TVV1 * exp(ETA_V1)")
}

/// The pairs SAEM and IMP/IMPMAP hand the resolver, built the way they build
/// them — not written by hand, so a change to the pair classification that
/// stops listing the collision fails the premise assertions below instead of
/// making these tests vacuous.
fn estimator_pairs(m: &CompiledModel) -> Vec<(usize, usize)> {
    let split = crate::estimation::saem::classify_mu_ref_pairs(m, &m.default_params.theta_lower);
    crate::estimation::saem::mu_ref_pairs_for_cov_groups(&split)
}

const ABSORBED_JOINT_NOTE: &str = "mu-references on ETA_CL (reads TVV1, TH_R, TH_WT) and ETA_V1 \
                                   (anchored on TVV1) share TVV1 and take one joint M-step that \
                                   re-centres both (#1620, #1630).";

/// Sub-case B of #1630. The collision is with a pair that **runs**, so the
/// group does not decline any more: the pair joins it as a one-theta member,
/// its closed-form shift is dropped (`group_etas` lists `ETA_V1`), and the one
/// step moves `TVV1` with both etas re-centred. Before #1630 the group was
/// declined and its covariate exponent sat on the η-frozen numerical M-step —
/// measured on `two_cpt_oral_cov` at 150/250, `THETA_WT_V1` 0.68 / 1.07 / 0.63
/// over three seeds against FOCEI's 0.577.
///
/// `TVV1` reaches the data through the two members only, so once both `φ_i`
/// are frozen the data are constant in the group's thetas and the **exact**
/// engine runs: the parser stops its reachability walk at the anchor's
/// statement too (`read_outside_groups_and_anchors`). On `two_cpt_oral_cov`
/// that reproduces the reparameterised control (`V1 = TVV1·…`) to every printed
/// digit of OFV, where the prior-plus-data engine left `THETA_WT_V1` ~0.05 low.
/// The notes are pinned whole: the generic "reaches the data outside these
/// typical values" note would be false here, so it must not fire.
#[test]
fn a_running_anchor_sharing_a_theta_joins_the_group() {
    let m = plain_anchor_collision_model();
    let pairs = estimator_pairs(&m);
    assert!(pairs.contains(&(0, 0)), "premise: (TVV1, ETA_V1) is a declared pair, got {pairs:?}");
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let (groups, notes) =
        resolve_covariate_mu_groups(&m, &pop, &pairs, &[false; 3], &diag_omega(&[0.15, 0.2]));
    assert_eq!(groups.len(), 1, "{notes:?}");
    let g = &groups[0];
    assert_eq!(g.eta_indices(), vec![1, 0]);
    assert_eq!(group_etas(&groups), vec![1, 0]);
    assert_eq!(g.theta_idx, vec![0, 1, 2]);
    assert!(!g.needs_data_term, "{notes:?}");
    assert_eq!(notes, vec![ABSORBED_JOINT_NOTE.to_string()]);
    // The absorbed member's mu is `log TVV1`, whatever the covariates.
    let theta = [37.0, 0.2, 0.7];
    for s in &pop.subjects {
        assert_eq!(g.members[1].mu(&theta, s), 37.0f64.ln());
    }
}

/// The joint step with an absorbed anchor, against the generalised-least-
/// squares optimum of the two prior terms computed here from the normal
/// equations — a third computation, outside the engine. The group takes the
/// exact engine (see [`a_running_anchor_sharing_a_theta_joins_the_group`]),
/// which *is* that GLS fit. A step without the absorbed member's prior term (the group
/// alone, as before #1630) cannot tell `log TVV1` from `log TH_R` — they enter
/// `mu_CL` only as a sum — and lands elsewhere.
#[test]
fn the_absorbed_anchor_takes_the_joint_gls_step() {
    let m = plain_anchor_collision_model();
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let omega = diag_omega(&[0.15, 0.2]);
    let fixed = [false; 3];
    let (groups, _) = resolve_covariate_mu_groups(&m, &pop, &estimator_pairs(&m), &fixed, &omega);
    let g = &groups[0];
    let start: [f64; 3] = [40.0, 0.1, 0.6];
    let etas: Vec<Vec<f64>> = (0..pop.subjects.len())
        .map(|i| {
            let x = i as f64;
            vec![0.3 * (x + 1.0).sin() + 0.1, 0.25 * (2.0 * x + 1.0).cos() - 0.2]
        })
        .collect();
    // GLS over β = (log TVV1, log TH_R, TH_WT), rows (V1, CL), W = diag(1/ω²).
    let (w_v, w_c) = (1.0 / 0.15, 1.0 / 0.2);
    let mut a = DMatrix::<f64>::zeros(3, 3);
    let mut b = nalgebra::DVector::<f64>::zeros(3);
    for (s, eta) in pop.subjects.iter().zip(&etas) {
        let wl = (s.covariates["WT"] / 70.0).ln();
        let phi_v = start[0].ln() + eta[0];
        let phi_c = start[0].ln() + start[1].ln() + start[2] * wl + eta[1];
        let xv = nalgebra::DVector::from_vec(vec![1.0, 0.0, 0.0]);
        let xc = nalgebra::DVector::from_vec(vec![1.0, 1.0, wl]);
        a += w_v * &xv * xv.transpose() + w_c * &xc * xc.transpose();
        b += w_v * phi_v * &xv + w_c * phi_c * &xc;
    }
    let beta = a.cholesky().unwrap().solve(&b);
    let want = [beta[0].exp(), beta[1].exp(), beta[2]];
    assert!(
        (want[0] - start[0]).abs() > 1.0 && (want[2] - start[2]).abs() > 0.05,
        "premise: the optimum is away from the start, got {want:?}"
    );
    let input = GroupStepInput {
        theta: &start,
        theta_lower: &m.default_params.theta_lower,
        theta_upper: &m.default_params.theta_upper,
        theta_fixed: &fixed,
        theta_packs_log: &[true, true, false],
        omega: &omega,
        etas: &etas,
    };
    let got = g.solve_exact(&pop, &input).expect("solvable");
    for (j, name) in ["TVV1", "TH_R", "TH_WT"].iter().enumerate() {
        assert!(got[j].is_finite(), "{name} is not finite: {}", got[j]);
        let rel = (got[j] - want[j]).abs() / want[j].abs().max(1.0);
        assert!(
            rel < ABSORBED_GLS_REL,
            "{name}: step {} vs GLS {} (rel {rel:.2e})",
            got[j],
            want[j]
        );
    }
}

/// Relative agreement of the exact engine with the closed-form GLS optimum in
/// [`the_absorbed_anchor_takes_the_joint_gls_step`]. Measured worst at the time
/// of writing: 1.9e-11 (`TH_WT`; `TVV1` 8.9e-13, `TH_R` 3.6e-14), so 1e-9 keeps
/// ~50× headroom. The pre-#1630 alternative of no anchor member is
/// unidentified in `log TVV1` vs `log TH_R`, orders of magnitude outside it.
const ABSORBED_GLS_REL: f64 = 1e-9;

/// Sub-case A of #1630. `V1` reads `TVCL`, the anchor of `ETA_CL` — but
/// `ETA_CL` has a covariate mu-reference of its own, which supersedes that
/// pair, so the pair never runs and there is nothing to collide with. The two
/// groups share the free `TVCL` and #1620's merge makes them one joint step
/// with the exact engine (`TVCL` reaches the data through the two members
/// only). Before #1630 the `V1` group was declined over the non-running pair
/// and the `CL` group's step moved `TVCL` with `ETA_V1` frozen — 10–29 OFV
/// units on `two_cpt_oral_cov`, `THETA_CRCL` 0.16–0.24 against 0.556.
///
/// The member list pins that the superseded pair is not also absorbed: a
/// second `ETA_CL` member would re-centre that eta twice.
#[test]
fn a_superseded_anchor_is_not_a_collision() {
    let m = model(
        r"
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TH_WT(0.6, 0.01, 5.0)
  theta TH_R(10.0, 0.01, 500.0)
  theta TH_WTV(0.6, 0.01, 5.0)
  omega ETA_CL ~ 0.15
  omega ETA_V1 ~ 0.15
  sigma EPS ~ 0.04 FIX

[individual_parameters]
  CL = TVCL * (WT / 70)^TH_WT * exp(ETA_CL)
  V1 = TVCL * TH_R * (WT / 70)^TH_WTV * exp(ETA_V1)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V1, ka=1.0)

[error_model]
  DV ~ proportional(EPS)
",
    );
    let pairs = estimator_pairs(&m);
    assert!(pairs.contains(&(0, 0)), "premise: (TVCL, ETA_CL) is a declared pair, got {pairs:?}");
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let (groups, notes) =
        resolve_covariate_mu_groups(&m, &pop, &pairs, &[false; 4], &diag_omega(&[0.15, 0.15]));
    assert_eq!(groups.len(), 1, "{notes:?}");
    assert_eq!(groups[0].eta_indices(), vec![0, 1]);
    assert_eq!(groups[0].theta_idx, vec![0, 1, 2, 3]);
    assert!(!groups[0].needs_data_term, "{notes:?}");
    assert_eq!(
        notes,
        vec!["covariate mu-references on ETA_CL (reads TVCL, TH_WT) and ETA_V1 (reads TVCL, \
             TH_R, TH_WTV) share TVCL and take one joint M-step that re-centres both (#1620)."
            .to_string()]
    );
}

/// A running pair that cannot join still declines the group, and says why —
/// each reason on both sides of its gate, so a reason stuck on or off fails:
///
/// - `ETA_V1`'s variance below the floor declines; on the floor's other side
///   the pair joins ([`a_running_anchor_sharing_a_theta_joins_the_group`]);
/// - an additive anchor (`TVV1 + ETA_V1`, no log or logit scale, so the parser
///   records no anchor for it) declines;
/// - a `FIX`ed shared theta is no collision at all: no step moves it, so the
///   group runs alone and nothing is absorbed.
#[test]
fn an_anchor_that_cannot_join_declines_the_group() {
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let m = plain_anchor_collision_model();
    let pairs = estimator_pairs(&m);

    let (groups, notes) =
        resolve_covariate_mu_groups(&m, &pop, &pairs, &[false; 3], &diag_omega(&[1e-4, 0.2]));
    assert!(groups.is_empty(), "{notes:?}");
    assert_eq!(
        notes,
        vec!["covariate mu-reference on ETA_CL (typical value of CL reads TVV1, TH_R, TH_WT) is \
             not used: TVV1 is also the mu-reference anchor of ETA_V1, whose random effect has \
             negligible variance (ω² < 1e-3), so the two cannot take one joint M-step; TVV1, \
             TH_R, TH_WT are estimated as if this mu-reference were absent (#619, #1630)."
            .to_string()]
    );

    let additive = anchor_collision_model("1.0", "TVV1 + ETA_V1");
    assert!(
        additive.covariate_mu_refs[0].colliding_anchors().is_empty(),
        "premise: no anchor is recorded for the additive form"
    );
    let (groups, notes) = resolve_covariate_mu_groups(
        &additive,
        &pop,
        &[(0, 0)],
        &[false; 3],
        &diag_omega(&[0.15, 0.2]),
    );
    assert!(groups.is_empty(), "{notes:?}");
    assert_eq!(notes.len(), 1, "{notes:?}");
    assert!(
        notes[0].contains(
            "TVV1 is also the mu-reference anchor of ETA_V1, whose typical value is not a log- \
             or logit-scale function of TVV1 alone, so the two cannot take one joint M-step"
        ),
        "{}",
        notes[0]
    );

    // FIXed `TVV1`, on both sides of the anchor's own admissibility: with a
    // joinable anchor nothing is absorbed, and with an unjoinable one (weak IIV)
    // nothing is declined. Each cell kills a different one of the two FIX gates.
    for var_v1 in [0.15, 1e-4] {
        let (groups, notes) = resolve_covariate_mu_groups(
            &m,
            &pop,
            &pairs,
            &[true, false, false],
            &diag_omega(&[var_v1, 0.2]),
        );
        assert_eq!(groups.len(), 1, "ω²(V1) = {var_v1}: {notes:?}");
        assert_eq!(groups[0].eta_indices(), vec![1], "ω²(V1) = {var_v1}");
        assert!(notes.is_empty(), "ω²(V1) = {var_v1}: {notes:?}");
    }
}

/// Declines cascade. `V`'s group reads `TH_VWT`, which is also `KA`'s plain
/// anchor, and `ETA_KA` has negligible IIV, so the group is declined — and that un-supersedes `ETA_V`'s own
/// pair on `TVV`, which now runs. `CL`'s group reads `TVV` too, and the pair
/// it now collides with cannot join (its statement is `V`'s two-theta typical
/// value, not a single anchor), so `CL` must decline as well. Deciding
/// collisions in one pass against the *initial* group set keeps `CL` and leaves
/// `TVV` moved by both the group and the closed-form shift.
#[test]
fn a_declined_group_can_decline_another() {
    let m = model(
        r"
[parameters]
  theta TVV(40.0, 1.0, 500.0)
  theta TH_VWT(0.6, 0.01, 5.0)
  theta TH_C(0.1, 0.001, 10.0)
  theta TH_CR(0.5, 0.01, 5.0)
  omega ETA_V ~ 0.15
  omega ETA_KA ~ 0.0001
  omega ETA_CL ~ 0.15
  sigma EPS ~ 0.04 FIX

[individual_parameters]
  V  = TVV * (WT / 70)^TH_VWT * exp(ETA_V)
  KA = TH_VWT * exp(ETA_KA)
  CL = TVV * TH_C * (CRCL / 100)^TH_CR * exp(ETA_CL)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(EPS)
",
    );
    let pairs = estimator_pairs(&m);
    assert!(
        pairs.contains(&(0, 0)) && pairs.contains(&(1, 1)),
        "premise: (TVV, ETA_V) and (TH_VWT, ETA_KA) are declared pairs, got {pairs:?}"
    );
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let (groups, notes) = resolve_covariate_mu_groups(
        &m,
        &pop,
        &pairs,
        &[false; 4],
        &diag_omega(&[0.15, 1e-4, 0.15]),
    );
    assert!(
        groups.is_empty(),
        "both groups decline: {:?}",
        groups.iter().map(|g| g.eta_indices()).collect::<Vec<_>>()
    );
    assert_eq!(notes.len(), 2, "{notes:?}");
    assert!(
        notes[0].starts_with("covariate mu-reference on ETA_V ")
            && notes[0].contains(
                "TH_VWT is also the mu-reference anchor of ETA_KA, whose random \
                                  effect has negligible variance"
            ),
        "{}",
        notes[0]
    );
    assert!(
        notes[1].starts_with("covariate mu-reference on ETA_CL ")
            && notes[1].contains(
                "TVV is also the mu-reference anchor of ETA_V, whose typical \
                                  value is not a log- or logit-scale function of TVV alone"
            ),
        "{}",
        notes[1]
    );
}

/// Two covariate mu-references that both read the plain anchor's theta: one
/// joint group of three, with the anchor taken in **once** — a second copy
/// would re-centre `ETA_V2` twice per step.
#[test]
fn an_anchor_two_groups_collide_with_joins_once() {
    let m = model(
        r"
[parameters]
  theta TVV2(80.0, 1.0, 500.0)
  theta TH_R(0.5, 0.01, 50.0)
  theta TH_WT(0.6, 0.01, 5.0)
  theta TH_C(0.05, 0.001, 5.0)
  theta TH_CR(0.5, 0.01, 5.0)
  omega ETA_V2 ~ 0.08
  omega ETA_V1 ~ 0.15
  omega ETA_CL ~ 0.15
  sigma EPS ~ 0.04 FIX

[individual_parameters]
  V2 = TVV2 * exp(ETA_V2)
  V1 = TVV2 * TH_R * (WT / 70)^TH_WT * exp(ETA_V1)
  CL = TVV2 * TH_C * (CRCL / 100)^TH_CR * exp(ETA_CL)

[structural_model]
  pk two_cpt_iv(cl=CL, v1=V1, q=1.0, v2=V2)

[error_model]
  DV ~ proportional(EPS)
",
    );
    let pairs = estimator_pairs(&m);
    assert!(pairs.contains(&(0, 0)), "premise: {pairs:?}");
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let (groups, notes) = resolve_covariate_mu_groups(
        &m,
        &pop,
        &pairs,
        &[false; 5],
        &diag_omega(&[0.08, 0.15, 0.15]),
    );
    assert_eq!(groups.len(), 1, "{notes:?}");
    assert_eq!(groups[0].eta_indices(), vec![1, 2, 0]);
    assert!(!groups[0].needs_data_term, "{notes:?}");
}

/// An absorbed anchor whose eta a second parameter also reads keeps the data
/// term — re-centring `ETA_V1` to hold `φ_V1` moves `KA` — and the note names
/// it as the anchor it is, not as a covariate mu-reference. The estimators hand no such pair over
/// (`ETA_V1` is read beside `φ`): the group then keeps the data term for `TVV1` alone.
#[test]
fn an_absorbed_anchor_with_a_shared_eta_keeps_the_data_term() {
    let m = model(
        r"
[parameters]
  theta TVV1(40.0, 1.0, 500.0)
  theta TH_R(0.1, 0.001, 10.0)
  theta TH_WT(0.6, -5.0, 5.0)
  omega ETA_V1 ~ 0.15
  omega ETA_CL ~ 0.2
  sigma EPS ~ 0.04 FIX

[individual_parameters]
  V1 = TVV1 * exp(ETA_V1)
  CL = TVV1 * TH_R * (WT / 70)^TH_WT * exp(ETA_CL)
  KA = 1.0 * exp(0.5 * ETA_V1)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V1, ka=KA)

[error_model]
  DV ~ proportional(EPS)
",
    );
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    assert!(estimator_pairs(&m).is_empty(), "{:?}", estimator_pairs(&m));
    let (alone, _) =
        resolve_covariate_mu_groups(&m, &pop, &[], &[false; 3], &diag_omega(&[0.15, 0.2]));
    assert_eq!((alone[0].eta_indices(), alone[0].needs_data_term), (vec![1], true));
    let (groups, notes) =
        resolve_covariate_mu_groups(&m, &pop, &[(0, 0)], &[false; 3], &diag_omega(&[0.15, 0.2]));
    assert_eq!(groups.len(), 1, "{notes:?}");
    assert_eq!(groups[0].eta_indices(), vec![1, 0]);
    assert!(groups[0].needs_data_term, "{notes:?}");
    assert_eq!(
        notes,
        vec![
            ABSORBED_JOINT_NOTE.to_string(),
            "mu-reference on ETA_V1 (anchored on TVV1) keeps the observation term in its \
             M-step: ETA_V1 is also read by another individual parameter, so re-centring it to \
             hold this typical value's φ fixed changes that parameter's prediction (#619)."
                .to_string()
        ]
    );
}

/// The add-back half of the reachability rule. `TVV1` declared with a negative
/// lower bound is identity-packed, so its lognormal pair is not eligible for the
/// closed form and SAEM / IMP never hand it to the resolver: no collision, no
/// absorption, and the `CL` group runs alone. Then `V1`'s statement is **not**
/// held by any frozen `φ_i`, `TVV1` reaches the data through it, and the group
/// must keep the data term — although the parser's anchor-stopped walk
/// (`read_outside_groups_and_anchors`) does not list `TVV1`. Without the
/// add-back the group would take the exact engine and drop a live term.
#[test]
fn an_anchor_left_out_of_the_group_keeps_the_data_term() {
    let m = anchor_collision_model("-1.0", "TVV1 * exp(ETA_V1)");
    let spec = &m.covariate_mu_refs[0];
    assert!(
        spec.read_outside_groups_and_anchors().is_empty(),
        "premise: the anchor-stopped walk sees no other route"
    );
    assert_eq!(spec.colliding_anchors().len(), 1, "premise: the anchor is recorded");
    let pairs = estimator_pairs(&m);
    assert!(
        !pairs.iter().any(|&(_, e)| e == 0),
        "premise: the identity-packed pair is not handed over, got {pairs:?}"
    );
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let (groups, notes) =
        resolve_covariate_mu_groups(&m, &pop, &pairs, &[false; 3], &diag_omega(&[0.15, 0.2]));
    assert_eq!(groups.len(), 1, "{notes:?}");
    assert_eq!(groups[0].eta_indices(), vec![1]);
    assert!(groups[0].needs_data_term, "{notes:?}");
    assert_eq!(
        notes,
        vec!["covariate mu-reference on ETA_CL (reads TVV1, TH_R, TH_WT) keeps the observation \
             term in its M-step: TVV1 also appear(s) elsewhere in the model, so freezing the \
             individual parameter does not make the data independent of them (#619)."
            .to_string()]
    );
}

#[test]
fn resolve_drops_weak_iiv_and_all_fixed_groups() {
    let m = model(ADDITIVE_MODEL);
    let pop = pop_with_crcl(&[60.0, 90.0]);
    let (groups, notes) = resolve_covariate_mu_groups(
        &m,
        &pop,
        &[],
        &[false, false, false],
        &diag_omega(&[1e-4, 0.1]),
    );
    assert!(groups.is_empty());
    assert_eq!(notes.len(), 1);
    assert!(notes[0].contains("negligible variance"), "{}", notes[0]);

    let (groups, notes) =
        resolve_covariate_mu_groups(&m, &pop, &[], &[true, true, false], &diag_omega(&[0.2, 0.1]));
    assert!(groups.is_empty());
    assert!(notes.is_empty(), "an all-FIX group is silently inert: {notes:?}");
}

#[test]
fn logit_group_mu_is_the_typical_value_itself() {
    let src = r"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta LOGIT_F(0.4, -10.0, 10.0)
  theta TH_SEX(0.5, -5.0, 5.0)
  omega ETA_CL ~ 0.09
  omega ETA_F ~ 0.04
  sigma EPS ~ 0.04 FIX

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  F  = inv_logit(LOGIT_F + TH_SEX * CRCL + ETA_F)
  V  = 10.0 * F

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(EPS)
";
    let m = model(src);
    assert_eq!(m.covariate_mu_refs.len(), 1);
    assert_eq!(m.covariate_mu_refs[0].transform, MuTransform::Logit);
    let pop = pop_with_crcl(&[1.0]);
    let g = only_group(&m, &pop, &diag_omega(&[0.09, 0.04]));
    assert_eq!(g.members[0].eta_idx, 1);
    let mu = g.members[0].mu(&[1.0, 0.4, 0.5], &pop.subjects[0]);
    assert!((mu - 0.9).abs() < 1e-12, "logit-scale mu = LOGIT_F + TH_SEX·CRCL: {mu}");
}

// ── #918 review follow-ups ───────────────────────────────────────────────────

/// [`ADDITIVE_MODEL`] with a second typical value reading the *same* eta. The
/// exact engine drops the observation term on the argument that freezing `φ_CL`
/// freezes the individual parameter — but the step re-centres `η_CL`, and that
/// moves `V` as well, so the data term is live in `TVCL`/`TH_CRCL` after all.
///
/// `retire_superseded_group` does not catch it: it is keyed on
/// `split_typical_and_eta`, which returns `None` for `TVV * exp(0.5 * ETA_CL)`
/// (the exp factor must be exactly `exp(ETA)`), so nothing is retired.
const SHARED_ETA_MODEL: &str = r"
[parameters]
  theta TVCL(150.0, 0.0, 1000.0)
  theta TH_CRCL(2.0, 0.0, 50.0)
  theta TVV(10.0, 0.1, 1000.0)
  omega ETA_CL ~ 0.2
  sigma EPS ~ 0.04 FIX

[individual_parameters]
  CL = (TVCL + (CRCL - 90.0) * TH_CRCL) * exp(ETA_CL)
  V  = TVV * exp(0.5 * ETA_CL)

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(EPS)
";

/// A second typical value reading the group's eta forces the prior-plus-data
/// engine. Control: [`ADDITIVE_MODEL`], whose `V` carries its own `ETA_V`, is
/// still exact — so the flag tracks eta sharing, not merely "the model has two
/// individual parameters".
#[test]
fn an_eta_a_second_typical_value_reads_keeps_the_data_term() {
    let shared = model(SHARED_ETA_MODEL);
    assert_eq!(shared.covariate_mu_refs.len(), 1, "the group survives");
    assert!(shared.covariate_mu_refs[0].eta_shared(), "ETA_CL is read by V as well");

    let pop = pop_with_crcl(&CRCL_GRID);
    let free = vec![false; shared.theta_names.len()];
    let (groups, notes) =
        resolve_covariate_mu_groups(&shared, &pop, &[], &free, &diag_omega(&[0.2]));
    assert_eq!(groups.len(), 1, "estimated, just by the other engine");
    assert!(
        groups[0].needs_data_term,
        "re-centring ETA_CL moves V, so the data term is not constant"
    );
    assert!(
        notes.iter().any(|n| n.contains("ETA_CL")),
        "the user is told which eta forced it: {notes:?}"
    );

    let control = model(ADDITIVE_MODEL);
    assert!(!control.covariate_mu_refs[0].eta_shared(), "V has its own ETA_V there");
    let g = only_group(&control, &pop, &diag_omega(&[0.2, 0.1]));
    assert!(!g.needs_data_term, "control still takes the exact engine");
}

/// `can_step` is the predicate IMP/IMPMAP must ask *before* pinning a group's
/// thetas out of the weighted M-step, so it has to agree exactly with the
/// condition under which both engines return `None`. Asserted on both arms of
/// the additive model: a θ whose typical value stays positive for every subject
/// versus one that goes negative for the lowest-CRCL subject.
#[test]
fn can_step_agrees_with_both_engines_returning_none() {
    let m = model(ADDITIVE_MODEL);
    let pop = pop_with_crcl(&CRCL_GRID);
    let omega = diag_omega(&[0.2, 0.1]);
    let g = only_group(&m, &pop, &omega);
    let fixed = [false; 3];
    let etas = vec![vec![0.0, 0.0]; pop.subjects.len()];
    let input_for = |theta: &[f64; 3]| -> ([f64; 3], Vec<Vec<f64>>) { (*theta, etas.clone()) };

    // Admissible: TVCL + (CRCL−90)·TH_CRCL > 0 for CRCL = 40 (150 − 100 = 50).
    let ok = [150.0, 2.0, 10.0];
    // Inadmissible: at TH_CRCL = 4, CRCL = 40 gives 150 − 200 = −50, so `mu`
    // is NaN for that subject and the lognormal link has nothing to take a log
    // of. Every other subject is fine — one bad subject is enough.
    let bad = [150.0, 4.0, 10.0];
    let mus_bad = g.members[0].mus(&bad, &pop);
    assert!(
        mus_bad.iter().any(|m| !m.is_finite()),
        "premise: the fixture actually produces a non-finite mu, got {mus_bad:?}"
    );

    for (label, theta, want) in [("admissible", ok, true), ("inadmissible", bad, false)] {
        let (t, e) = input_for(&theta);
        let input = GroupStepInput {
            theta: &t,
            theta_lower: &m.default_params.theta_lower,
            theta_upper: &m.default_params.theta_upper,
            theta_fixed: &fixed,
            theta_packs_log: &[true, true, true],
            omega: &omega,
            etas: &e,
        };
        assert_eq!(g.can_step(&t, &pop, &fixed), want, "[{label}] can_step disagreed");
        assert_eq!(
            g.solve_exact(&pop, &input).is_some(),
            want,
            "[{label}] solve_exact disagreed with can_step"
        );
        assert_eq!(
            g.solve_numerical(&pop, &input, 5, &|_t, _s| 0.0).is_some(),
            want,
            "[{label}] solve_numerical disagreed with can_step"
        );
    }

    // The other half of the predicate: an all-FIXed group has nothing to move,
    // whatever the typical value does.
    let all_fixed = [true; 3];
    assert!(!g.can_step(&ok, &pop, &all_fixed));
}

/// The group step returns the best point the objective was *evaluated* at, not
/// whatever `nlopt::optimize` happens to leave in its output buffer.
///
/// Honest scope: this pins a postcondition, it is not a regression test — the
/// reviewer's scenario (BOBYQA wandering a `1e20` sentinel plateau and handing
/// back a point worse than θ_old) could not be reproduced through this API,
/// because BOBYQA evaluates θ_old first and returns its own best. The tracking
/// makes the result independent of that library guarantee at zero extra
/// objective evaluations, and this test fails if a future edit returns the raw
/// `x` after post-processing it, or stops recording the start.
#[test]
fn numerical_solver_returns_the_best_evaluated_point() {
    let m = model(ADDITIVE_MODEL);
    let pop = pop_with_crcl(&CRCL_GRID);
    let omega = diag_omega(&[0.2, 0.1]);
    let g = only_group(&m, &pop, &omega);
    let start = [150.0, 2.0, 10.0];
    let etas = vec![vec![0.0, 0.0]; pop.subjects.len()];
    let fixed = [false; 3];
    let input = GroupStepInput {
        theta: &start,
        theta_lower: &m.default_params.theta_lower,
        theta_upper: &m.default_params.theta_upper,
        theta_fixed: &fixed,
        theta_packs_log: &[true, true, true],
        omega: &omega,
        etas: &etas,
    };
    // Record every (theta, data-term) the optimiser asked about. The prior term
    // is added by the solver on top, so the ranking below is reconstructed from
    // the *total*, recomputed here from the same pieces.
    let seen: std::cell::RefCell<Vec<Vec<f64>>> = std::cell::RefCell::new(Vec::new());
    let seen_ref = &seen;
    // A deceptive objective: lowest far from the start, so the answer is not
    // trivially θ_old, and rugged enough that BOBYQA's last trial point is not
    // its best one.
    let data = |theta: &[f64], _shifts: &[Vec<f64>]| -> f64 {
        seen_ref.borrow_mut().push(theta.to_vec());
        1e3 * ((theta[1] - 1.2) * (theta[1] - 1.2) + 0.001 * (theta[0] - 120.0).abs())
    };
    let out = g.solve_numerical(&pop, &input, 50, &data).expect("solvable");
    let evaluated = seen.into_inner();
    assert!(
        evaluated.len() > 2,
        "premise: the objective ran more than once, got {}",
        evaluated.len()
    );
    // The returned point must be one of the evaluated ones …
    assert!(
        evaluated.iter().any(|t| (t[0] - out[0]).abs() < 1e-9 && (t[1] - out[1]).abs() < 1e-9),
        "returned θ = ({}, {}) was never evaluated",
        out[0],
        out[1]
    );
    // … and none of them may beat it on the data term the test controls. (The
    // prior term is a function of the same θ through the shift, so a strict
    // total ordering on the data term alone is not guaranteed; what is checked
    // is that the return is not an *unevaluated* or a late-trial point, which
    // is how a raw-`x` return fails.)
    let out_data = 1e3 * ((out[1] - 1.2) * (out[1] - 1.2) + 0.001 * (out[0] - 120.0).abs());
    let best_data = evaluated
        .iter()
        .map(|t| 1e3 * ((t[1] - 1.2) * (t[1] - 1.2) + 0.001 * (t[0] - 120.0).abs()))
        .fold(f64::INFINITY, f64::min);
    assert!(
        out_data.is_finite() && best_data.is_finite(),
        "a non-finite fold would hide a diverged solve: out={out_data}, best={best_data}"
    );
    assert!(
        out_data <= best_data + 1e-6,
        "returned a point worse than one already evaluated: {out_data} vs {best_data}"
    );
}

// ── typical values sharing a free theta: one joint group (#1620) ─────────────

/// One subject per `(WT, CRCL)` pair: a dose at 0 and one observation at 1 h.
fn pop_with_wt_crcl(rows: &[(f64, f64)]) -> Population {
    let mut csv = String::from("ID,TIME,DV,AMT,EVID,CMT,WT,CRCL\n");
    for (i, (wt, crcl)) in rows.iter().enumerate() {
        let id = i + 1;
        csv.push_str(&format!("{id},0,0,100,1,1,{wt},{crcl}\n{id},1,5.0,0,0,1,{wt},{crcl}\n"));
    }
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(csv.as_bytes()).unwrap();
    crate::io::datareader::read_nonmem_csv(f.path(), Some(&["WT", "CRCL"]), None).unwrap()
}

fn wt_crcl_grid() -> Vec<(f64, f64)> {
    [50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0, 95.0, 100.0, 110.0]
        .iter()
        .zip(CRCL_GRID.iter())
        .map(|(&w, &c)| (w, c))
        .collect()
}

/// The `[individual_parameters]` of `examples/two_cpt_oral_cov.ferx` on a
/// one-compartment shell: `CL` and `V1` both read `TH_WT`. `{extra}` is spliced
/// into `[individual_parameters]` and `{f}` into the `pk` call.
fn shared_wt_model(extra: &str, f: &str) -> CompiledModel {
    model(&format!(
        r"
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV1(40.0, 1.0, 500.0)
  theta TH_WT(0.6, 0.01, 5.0)
  theta TH_CRCL(0.3, 0.01, 5.0)
  omega ETA_CL ~ 0.15
  omega ETA_V1 ~ 0.15
  sigma EPS ~ 0.04 FIX

[individual_parameters]
  CL = TVCL * (WT / 70)^TH_WT * (CRCL / 100)^TH_CRCL * exp(ETA_CL)
  V1 = TVV1 * (WT / 70)^TH_WT * exp(ETA_V1)
{extra}

[structural_model]
  pk one_cpt_oral(cl=CL, v=V1, ka=1.0{f})

[error_model]
  DV ~ proportional(EPS)
"
    ))
}

const NOTE_A: &str = "covariate mu-references on ETA_CL (reads TVCL, TH_WT, TH_CRCL) and \
                      ETA_V1 (reads TVV1, TH_WT) share TH_WT and take one joint M-step that \
                      re-centres both (#1620).";

/// T1 + T2, cells A and B of the message table — one test, both sides of the
/// `read_outside_groups` gate.
///
/// A: `CL` and `V1` share the free `TH_WT` and nothing else reads it. They are
/// one group with both etas, and because freezing both `φ_i` leaves the data
/// constant in every group theta, the **exact** engine. Before #1620 the second
/// mu-reference was declined ("already belongs") and the first kept the data
/// term, which is the drift.
///
/// B: the same plus `FR = TH_WT * 0.01` feeding bioavailability — a reader
/// outside every group — so the joint group keeps the data term. A resolver
/// computing `needs_data_term` from member overlap alone passes A and fails B;
/// one that keeps the old per-group `shared_thetas` passes B and fails A.
#[test]
fn groups_sharing_a_free_theta_merge_into_one() {
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let omega = diag_omega(&[0.15, 0.15]);
    let free = [false; 4];

    let m = shared_wt_model("", "");
    let (groups, notes) = resolve_covariate_mu_groups(&m, &pop, &[], &free, &omega);
    assert_eq!(groups.len(), 1, "one joint group, got {notes:?}");
    let g = &groups[0];
    assert_eq!(g.eta_indices(), vec![0, 1]);
    assert_eq!(g.theta_idx, vec![0, 1, 2, 3]);
    assert!(!g.needs_data_term, "cell A takes the exact engine");
    assert_eq!(notes, vec![NOTE_A.to_string()]);

    let m = shared_wt_model("  FR = TH_WT * 0.01", ", f=FR");
    let (groups, notes) = resolve_covariate_mu_groups(&m, &pop, &[], &free, &omega);
    assert_eq!(groups.len(), 1, "one joint group, got {notes:?}");
    assert_eq!(groups[0].eta_indices(), vec![0, 1]);
    assert!(groups[0].needs_data_term, "cell B keeps the data term");
    assert_eq!(
        notes,
        vec![
            NOTE_A.to_string(),
            "covariate mu-references on ETA_CL and ETA_V1 keep the observation term in their \
             joint M-step: TH_WT also reach(es) the data outside these typical values, so \
             freezing the individual parameters does not make the data independent of it \
             (#1620)."
                .to_string(),
        ]
    );
}

/// T3, cell C. `ETA_V1`'s variance is negligible, so its mu-reference is
/// dropped and `CL` is a group of one. `read_outside_groups` is empty — the
/// parser stopped the taint at `V1`, a recorded owner — but `V1` is no longer
/// held by any `φ_i` the step freezes, so `TH_WT` is still live in the data and
/// the group must keep the term. A resolver that counted every recorded
/// mu-reference as a member would send `CL` to the exact engine.
#[test]
fn a_dropped_groups_read_keeps_the_data_term() {
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let m = shared_wt_model("", "");
    let (groups, notes) =
        resolve_covariate_mu_groups(&m, &pop, &[], &[false; 4], &diag_omega(&[0.15, 1e-4]));
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].eta_indices(), vec![0]);
    assert!(groups[0].needs_data_term);
    assert_eq!(notes.len(), 2, "{notes:?}");
    assert!(notes[0].contains("negligible variance"), "{}", notes[0]);
    assert_eq!(
        notes[1],
        "covariate mu-reference on ETA_CL (reads TVCL, TH_WT, TH_CRCL) keeps the observation \
         term in its M-step: TH_WT is also read by the typical value of ETA_V1, whose covariate \
         mu-reference is not used (#1620)."
    );
}

/// T4, cell D. A shared `FIX`ed theta links nothing — no step moves it, so it
/// cannot drift — and the second mu-reference is no longer declined either.
#[test]
fn a_fixed_shared_theta_does_not_link() {
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let m = shared_wt_model("", "");
    let fixed = [false, false, true, false];
    let (groups, notes) =
        resolve_covariate_mu_groups(&m, &pop, &[], &fixed, &diag_omega(&[0.15, 0.15]));
    assert_eq!(groups.len(), 2, "{notes:?}");
    assert_eq!(groups[0].eta_indices(), vec![0]);
    assert_eq!(groups[1].eta_indices(), vec![1]);
    assert!(groups.iter().all(|g| !g.needs_data_term));
    assert!(notes.is_empty(), "{notes:?}");
}

/// T5, cell F. `A{T1}`, `B{T2}`, `C{T1, T2}`: `A` and `B` share nothing, but
/// `C` bridges them, so all three are one group. Merging each mu-reference
/// into the first group it shares with (no union-find) leaves `B` alone.
#[test]
fn a_group_bridging_two_groups_merges_all_three() {
    let m = model(
        r"
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV(40.0, 1.0, 500.0)
  theta TVKA(1.0, 0.01, 10.0)
  theta T1(0.6, 0.01, 5.0)
  theta T2(0.3, 0.01, 5.0)
  omega ETA_CL ~ 0.15
  omega ETA_V ~ 0.15
  omega ETA_KA ~ 0.15
  sigma EPS ~ 0.04 FIX

[individual_parameters]
  CL = TVCL * (WT / 70)^T1 * exp(ETA_CL)
  V  = TVV * (CRCL / 100)^T2 * exp(ETA_V)
  KA = TVKA * (WT / 70)^T1 * (CRCL / 100)^T2 * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(EPS)
",
    );
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let (groups, notes) =
        resolve_covariate_mu_groups(&m, &pop, &[], &[false; 5], &diag_omega(&[0.15, 0.15, 0.15]));
    assert_eq!(groups.len(), 1, "{notes:?}");
    assert_eq!(groups[0].eta_indices(), vec![0, 1, 2]);
    assert_eq!(groups[0].theta_idx, vec![0, 1, 2, 3, 4]);
    assert!(!groups[0].needs_data_term);
    assert_eq!(
        notes,
        vec![
            "covariate mu-references on ETA_CL (reads TVCL, T1), ETA_V (reads TVV, T2) and ETA_KA \
             (reads TVKA, T1, T2) share T1, T2 and take one joint M-step that re-centres all 3 \
             of them (#1620)."
                .to_string()
        ]
    );
}

/// Cell G. A member whose eta a second typical value reads keeps its own
/// #918 note, and the joint group the data term; the share note is unchanged.
#[test]
fn a_joint_member_with_a_shared_eta_keeps_its_note() {
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let m = shared_wt_model("  KA = 1.0 * exp(0.5 * ETA_V1)", "");
    let (groups, notes) =
        resolve_covariate_mu_groups(&m, &pop, &[], &[false; 4], &diag_omega(&[0.15, 0.15]));
    assert_eq!(groups.len(), 1);
    assert!(groups[0].needs_data_term);
    assert_eq!(notes.len(), 2, "{notes:?}");
    assert_eq!(notes[0], NOTE_A);
    assert!(
        notes[1].starts_with("covariate mu-reference on ETA_V1 (reads TVV1, TH_WT) keeps")
            && notes[1].contains("ETA_V1 is also read by another individual parameter"),
        "{}",
        notes[1]
    );
}

/// T9 (helper half). The estimators drop the single-anchor pair of every eta
/// in this list; a list of first members only would leave `(TVV1, ETA_V1)` —
/// the power form's own anchor — shifting `TVV1` in closed form on top of the
/// joint step that re-centres `ETA_V1`.
#[test]
fn group_etas_lists_every_member() {
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let m = shared_wt_model("", "");
    assert!(m.mu_refs.contains_key("ETA_V1"), "premise: V1 also has a single-anchor pair");
    let (groups, _) =
        resolve_covariate_mu_groups(&m, &pop, &[], &[false; 4], &diag_omega(&[0.15, 0.15]));
    assert_eq!(group_etas(&groups), vec![0, 1]);
}

/// A model whose two group mu's are **linear** in `β = (log TVCL, log TVV1,
/// TH_WT)`: `mu_CL = log TVCL + TH_WT·w`, `mu_V1 = log TVV1 + TH_WT·w`,
/// `w = log(WT/70)`. `KA` is a plain mu-reference — a non-member eta that a
/// block Ω couples to `ETA_CL`.
const LINEAR_SHARED_MODEL: &str = r"
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV1(40.0, 1.0, 500.0)
  theta TH_WT(0.6, -5.0, 5.0)
  theta TVKA(1.0, 0.01, 10.0)
  omega ETA_CL ~ 0.15
  omega ETA_V1 ~ 0.15
  omega ETA_KA ~ 0.2
  sigma EPS ~ 0.04 FIX

[individual_parameters]
  CL = TVCL * (WT / 70)^TH_WT * exp(ETA_CL)
  V1 = TVV1 * (WT / 70)^TH_WT * exp(ETA_V1)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V1, ka=KA)

[error_model]
  DV ~ proportional(EPS)
";

/// Deterministic, non-centred etas: the M-step has somewhere to go.
fn spread_etas(n: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|i| {
            let x = i as f64;
            vec![
                0.3 * (x + 1.0).sin() + 0.1,
                0.25 * (2.0 * x + 1.0).cos() - 0.05,
                0.2 * (3.0 * x + 2.0).sin(),
            ]
        })
        .collect()
}

/// The generalised-least-squares optimum of the joint prior term, computed here
/// from the normal equations — a third computation, outside the engine:
/// `Σ X_iᵀ W_mm X_i β = Σ X_iᵀ (W_mm φ_i + W_mc c_i)`, with `φ_i` the members'
/// individual values at the start, `c_i = η_i,KA` the non-member eta and
/// `W = Ω⁻¹`.
fn gls_beta(pop: &Population, start: &[f64], etas: &[Vec<f64>], omega: &DMatrix<f64>) -> [f64; 3] {
    let w = omega.clone().try_inverse().unwrap();
    let wmm = w.view((0, 0), (2, 2)).into_owned();
    let wmc = w.view((0, 2), (2, 1)).into_owned();
    let mut a = DMatrix::<f64>::zeros(3, 3);
    let mut b = nalgebra::DVector::<f64>::zeros(3);
    for (s, eta) in pop.subjects.iter().zip(etas) {
        let wl = (s.covariates["WT"] / 70.0).ln();
        let x = DMatrix::from_row_slice(2, 3, &[1.0, 0.0, wl, 0.0, 1.0, wl]);
        let mu0 = nalgebra::DVector::from_vec(vec![
            start[0].ln() + start[2] * wl,
            start[1].ln() + start[2] * wl,
        ]);
        let phi = mu0 + nalgebra::DVector::from_vec(vec![eta[0], eta[1]]);
        a += x.transpose() * &wmm * &x;
        b += x.transpose() * (&wmm * &phi + &wmc * eta[2]);
    }
    let beta = a.cholesky().unwrap().solve(&b);
    [beta[0], beta[1], beta[2]]
}

/// T6. The joint exact engine against the closed-form GLS optimum, on a
/// diagonal Ω and on a block Ω coupling `ETA_CL` to both the other member and
/// the non-member `ETA_KA`. Dropping the second member's residual moves
/// `TH_WT`; weighting by the diagonal of Ω⁻¹ alone fails the block leg.
#[test]
fn exact_multi_matches_the_closed_form_gls() {
    let m = model(LINEAR_SHARED_MODEL);
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let start = [4.0, 40.0, 0.6, 1.0];
    let etas = spread_etas(pop.subjects.len());
    let fixed = [false; 4];
    let diag = diag_omega(&[0.15, 0.15, 0.2]);
    let block = DMatrix::from_row_slice(3, 3, &[0.15, 0.06, 0.04, 0.06, 0.15, 0.0, 0.04, 0.0, 0.2]);
    for (label, omega) in [("diagonal", &diag), ("block", &block)] {
        let (groups, notes) = resolve_covariate_mu_groups(&m, &pop, &[], &fixed, omega);
        assert_eq!(groups.len(), 1, "{notes:?}");
        let g = &groups[0];
        assert_eq!(g.eta_indices(), vec![0, 1]);
        assert!(!g.needs_data_term);
        let input = GroupStepInput {
            theta: &start,
            theta_lower: &m.default_params.theta_lower,
            theta_upper: &m.default_params.theta_upper,
            theta_fixed: &fixed,
            theta_packs_log: &[true, true, false, true],
            omega,
            etas: &etas,
        };
        let out = g.solve_exact(&pop, &input).expect("solvable");
        let beta = gls_beta(&pop, &start, &etas, omega);
        let want = [beta[0].exp(), beta[1].exp(), beta[2], start[3]];
        assert!(
            (want[2] - start[2]).abs() > 0.05,
            "[{label}] premise: the optimum is away from the start ({} vs {})",
            want[2],
            start[2]
        );
        for (j, name) in ["TVCL", "TVV1", "TH_WT", "TVKA"].iter().enumerate() {
            let rel = (out[j] - want[j]).abs() / want[j].abs().max(1.0);
            assert!(
                rel < 1e-7,
                "[{label}] {name}: engine {} vs GLS {} (rel {rel:.2e})",
                out[j],
                want[j]
            );
        }
    }
}

/// BOBYQA (`ftol_rel = 1e-5`) against the exact optimum on T6's diagonal leg.
/// Measured worst relative gap 1.9e-5 (`TH_WT`; TVCL 6.1e-6, TVV1 3.6e-6), so
/// 1e-4 is ~5x headroom.
const NUMERICAL_VS_EXACT_REL: f64 = 1e-4;

/// T7. The numerical engine hands the data term one shift per member, each
/// the amount that holds that member's `φ_i`; and with a constant data term it
/// lands where the exact engine does (the T6 optimum).
#[test]
fn numerical_multi_passes_every_members_shift() {
    let m = model(LINEAR_SHARED_MODEL);
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let start = [4.0, 40.0, 0.6, 1.0];
    let etas = spread_etas(pop.subjects.len());
    let fixed = [false; 4];
    let omega = diag_omega(&[0.15, 0.15, 0.2]);
    let (groups, _) = resolve_covariate_mu_groups(&m, &pop, &[], &fixed, &omega);
    let g = &groups[0];
    let input = GroupStepInput {
        theta: &start,
        theta_lower: &m.default_params.theta_lower,
        theta_upper: &m.default_params.theta_upper,
        theta_fixed: &fixed,
        theta_packs_log: &[true, true, false, true],
        omega: &omega,
        etas: &etas,
    };
    let mu_old = g.mus(&start, &pop);
    let calls = std::cell::Cell::new(0usize);
    let moved = std::cell::Cell::new(false);
    // Recorded, not asserted, inside the callback: it runs under NLopt's C
    // frame, where a panic cannot unwind and aborts the whole test binary.
    let wrong: std::cell::RefCell<Option<String>> = std::cell::RefCell::new(None);
    let data = |theta: &[f64], shifts: &[Vec<f64>]| -> f64 {
        let mu_new = g.mus(theta, &pop);
        if shifts.len() != 2 {
            wrong.replace(Some(format!("{} shifts for two members", shifts.len())));
        }
        for (m, shift) in shifts.iter().enumerate().take(2) {
            for i in 0..pop.subjects.len() {
                let want = mu_old[m][i] - mu_new[m][i];
                let got = shift.get(i).copied().unwrap_or(f64::NAN);
                if !((got - want).abs() < 1e-12) {
                    wrong.replace(Some(format!("member {m}, subject {i}: shift {got} vs {want}")));
                }
                moved.set(moved.get() || want.abs() > 1e-3);
            }
        }
        calls.set(calls.get() + 1);
        0.0
    };
    let out = g.solve_numerical(&pop, &input, 200, &data).expect("solvable");
    assert!(calls.get() > 2, "the data term must have been evaluated");
    assert_eq!(wrong.into_inner(), None);
    assert!(moved.get(), "premise: the search left the start");
    let exact = g.solve_exact(&pop, &input).expect("solvable");
    for (j, name) in ["TVCL", "TVV1", "TH_WT"].iter().enumerate() {
        let rel = (out[j] - exact[j]).abs() / exact[j].abs().max(1.0);
        assert!(
            rel < NUMERICAL_VS_EXACT_REL,
            "{name}: numerical {} vs exact {} (rel {rel:.2e})",
            out[j],
            exact[j]
        );
    }
}

/// T8. After a step, every member's `φ_i = g(A_i(θ)) + η_i` is where it was —
/// the bookkeeping that makes the joint step a step in φ-coordinates, through
/// the same two helpers SAEM and IMP call. Either one covering only the first
/// member leaves `φ_V1` moved by `V1`'s half of the `TH_WT` change. (No fit-level
/// fixture observes this: with the second member's re-centring removed from
/// either estimator the NONMEM anchors of `tests/saem_covariate_mu_ref.rs` stay
/// green, because the joint prior term alone already holds `THETA_WT`. This test
/// is what pins it.)
#[test]
fn recentre_preserves_every_members_phi() {
    let m = shared_wt_model("", "");
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let (groups, _) =
        resolve_covariate_mu_groups(&m, &pop, &[], &[false; 4], &diag_omega(&[0.15, 0.15]));
    let g = &groups[0];
    let old = [4.0, 40.0, 0.6, 0.3];
    let new = [5.0, 45.0, 0.8, 0.4];
    let etas = spread_etas(pop.subjects.len());
    let deltas = g.recentre_deltas(&old, &new, &pop);
    assert_eq!(deltas.len(), 2, "one delta per member");
    let mut after = etas.clone();
    for (i, e) in after.iter_mut().enumerate() {
        assert!(g.recentre_eta(e, &deltas, i), "subject {i} must move");
    }
    let mu_old = g.mus(&old, &pop);
    let mu_new = g.mus(&new, &pop);
    for (mi, member) in g.members.iter().enumerate() {
        let k = member.eta_idx;
        for i in 0..pop.subjects.len() {
            let phi_old = mu_old[mi][i] + etas[i][k];
            let phi_new = mu_new[mi][i] + after[i][k];
            assert!(
                (phi_old - phi_new).abs() < 1e-12,
                "member {mi} subject {i}: φ {phi_old} → {phi_new}"
            );
            if mi == 1 {
                assert!(
                    (mu_new[mi][i] - mu_old[mi][i]).abs() > 1e-3,
                    "premise: V1's mu moved for subject {i}"
                );
            }
        }
    }
}

/// The data-term shift every numerical-engine caller applies: each member's
/// coordinate moves by its own shift, the non-member coordinate not at all.
#[test]
fn shift_eta_moves_every_member() {
    let m = model(LINEAR_SHARED_MODEL);
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let (groups, _) =
        resolve_covariate_mu_groups(&m, &pop, &[], &[false; 4], &diag_omega(&[0.15, 0.15, 0.2]));
    let g = &groups[0];
    let shifts = vec![vec![0.0, 0.25], vec![0.0, -0.5]];
    let mut eta = vec![0.1, 0.2, 0.3];
    g.shift_eta(&mut eta, &shifts, 1);
    assert_eq!(eta, vec![0.35, -0.3, 0.3]);
}

/// A non-finite delta leaves that member's coordinate alone and does not count
/// as a move — IMP skips the second-moment update on exactly that answer.
#[test]
fn recentre_eta_skips_a_non_finite_delta() {
    let m = model(LINEAR_SHARED_MODEL);
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let (groups, _) =
        resolve_covariate_mu_groups(&m, &pop, &[], &[false; 4], &diag_omega(&[0.15, 0.15, 0.2]));
    let g = &groups[0];
    let mut eta = vec![0.1, 0.2, 0.3];
    assert!(!g.recentre_eta(&mut eta, &[vec![f64::NAN], vec![f64::INFINITY]], 0));
    assert_eq!(eta, vec![0.1, 0.2, 0.3]);
    assert!(g.recentre_eta(&mut eta, &[vec![f64::NAN], vec![0.5]], 0));
    assert_eq!(eta, vec![0.1, -0.3, 0.3]);
}

/// Cell (a) of the parser's
/// `covariate_mu_ref_taint_stops_at_the_defining_statement_not_the_name`, end to
/// end through the resolver (the #1632 review's probe). `V` is assigned from
/// `TH_X` and read by `Q` before it becomes the `ETA_V` group, so `TH_X` reaches
/// the data by a route no frozen `φ` pins and the `CL` group must keep the data
/// term. At `a1bbf83a` it took the exact engine.
#[test]
fn an_earlier_assignment_to_another_groups_name_keeps_the_data_term() {
    let m = model(
        r"
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TH_X(0.01, -1.0, 1.0)
  theta TVV(40.0, 1.0, 500.0)
  theta TH_VWT(0.1, 0.0, 5.0)
  omega ETA_CL ~ 0.15
  omega ETA_V ~ 0.15
  sigma EPS ~ 0.04 FIX

[individual_parameters]
  V = 40.0 + TH_X * 100.0
  Q = V * 0.5
  CL = (TVCL + (CRCL - 90.0) * TH_X) * exp(ETA_CL)
  V = (TVV + (WT - 70.0) * TH_VWT) * exp(ETA_V)

[structural_model]
  pk two_cpt_iv(cl=CL, v1=V, q=Q, v2=50.0)

[error_model]
  DV ~ proportional(EPS)
",
    );
    let pop = pop_with_wt_crcl(&wt_crcl_grid());
    let (groups, notes) =
        resolve_covariate_mu_groups(&m, &pop, &[], &[false; 4], &diag_omega(&[0.15, 0.15]));
    assert_eq!(groups.len(), 2, "{notes:?}");
    assert_eq!(groups[0].eta_indices(), vec![0]);
    assert!(groups[0].needs_data_term, "{notes:?}");
    assert!(!groups[1].needs_data_term, "{notes:?}");
}

/// A typical value that is a sum of θ and their logarithms, or the exponential of one, is read off
/// each subject's row: the same mu as the expression's at any θ. Any other keeps the expression.
#[test]
fn a_design_gives_the_mu_of_the_expression() {
    let of = |cl: &str| {
        let text = format!(
            "[parameters]\n  theta TVCL(4.0, 0.1, 50.0)\n  theta TH_WT(0.75, -3.0, 3.0)\n  \
             theta TH_X(0.2, -3.0, 3.0)\n  theta TVV(20.0, 1.0, 200.0)\n  omega ETA_CL ~ 0.09\n  \
             omega ETA_V ~ 0.04\n  sigma PROP ~ 0.01\n[covariates]\n  WT continuous\n  \
             SEX continuous\n[individual_parameters]\n{cl}\n  V = TVV * exp(ETA_V)\n\
             [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  \
             DV ~ proportional(PROP)\n"
        );
        model(&text)
    };
    let subjects = (0..6)
        .map(|i| Subject {
            id: i.to_string(),
            covariates: [("WT".into(), 48.0 + 9.0 * i as f64), ("SEX".into(), (i % 2) as f64)]
                .into_iter()
                .collect(),
            ..Default::default()
        })
        .collect();
    let population = Population {
        subjects,
        covariate_names: vec!["WT".into(), "SEX".into()],
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let thetas = [[4.0, 0.75, 0.2, 20.0], [1.3, -0.4, 0.9, 7.0], [22.0, 1.9, -1.1, 90.0]];
    for (cl, designed) in [
        ("  CL = TVCL * (WT/70)^TH_WT * exp(ETA_CL)", true),
        ("  CL = TVCL * (WT/70)^TH_WT * (1.4^TH_X)^SEX * exp(ETA_CL)", true),
        ("  CL = TVCL * exp(TH_WT * (WT - 70) / 10 + TH_X * SEX) * exp(ETA_CL)", true),
        ("  CL = TVCL / 2 * sqrt((WT/70)^TH_WT) / exp(TH_X) * exp(ETA_CL)", true),
        ("  S = (WT/70)^TH_WT\n  CL = TVCL * S * exp(TH_X - S * 0) * exp(ETA_CL)", false),
        ("  CL = (if (SEX == 1) TVCL * (WT/70)^TH_WT else TVCL * exp(TH_X)) * exp(ETA_CL)", true),
        ("  CL = TVCL^2 / TVCL * (WT/70)^TH_WT * exp(ETA_CL)", true),
        ("  CL = TVCL * exp(log(TH_X)) / TH_X * (WT/70)^TH_WT * exp(ETA_CL)", false),
        ("  CL = (TVCL + TH_WT * WT / 70) * exp(ETA_CL)", false),
        ("  CL = TVCL * (1 + TH_X * SEX) * exp(ETA_CL)", false),
        ("  CL = TVCL * (WT/70)^(TH_WT * TH_X) * exp(ETA_CL)", false),
        ("  CL = TVCL * (if (TH_X > 0.5) 2 else 1) * (WT/70)^TH_WT * exp(ETA_CL)", false),
    ] {
        let model = of(cl);
        let omega = &model.default_params.omega.matrix;
        let (groups, notes) =
            resolve_covariate_mu_groups(&model, &population, &[], &[false; 4], omega);
        assert_eq!(groups.len(), 1, "{cl}: {notes:?}");
        let member = &groups[0].members[0];
        assert_eq!(member.design.is_some(), designed, "{cl}");
        for theta in &thetas {
            for (s, got) in population.subjects.iter().zip(member.mus(theta, &population)) {
                let want = member.mu(theta, s);
                let same = (got - want).abs() < 1e-13 * (1.0 + want.abs());
                assert!(same || got.is_nan() && want.is_nan(), "{cl}, {theta:?}: {got}, {want}");
            }
        }
        // No logarithm of a negative scale: the expression says what that is.
        let negative = [-4.0, 0.75, 0.2, 20.0];
        let got = member.mus(&negative, &population);
        assert!(got.iter().zip(&population.subjects).all(|(g, s)| {
            let want = member.mu(&negative, s);
            g.to_bits() == want.to_bits() || g.is_nan() && want.is_nan()
        }));
    }
}

/// Where a condition reads a θ or η of the group, or a dose attribute does, the step moves the
/// predictions: no solve made before it holds. The step itself does not look there. A covariate
/// that picks a branch moves nothing.
#[test]
fn a_condition_or_a_dose_attribute_on_the_group_moves_the_predictions() {
    let branch = |c: &str| format!("if ({c}) {{\n    S = 1.0\n  }} else {{\n    S = 2.0\n  }}");
    for (extra, keeps) in [
        (branch("WT > 70"), Some(true)),
        (branch("TH_X > 0.02"), Some(false)),
        (branch("ETA_CL > 0"), None),
        ("S = 1.0\n  LAGTIME = 0.5 + TH_X".to_string(), Some(false)),
    ] {
        let m = model(&format!(
            "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TH_X(0.01, -1.0, 1.0)\n  \
             omega ETA_CL ~ 0.15\n  sigma EPS ~ 0.04 FIX\n[individual_parameters]\n  \
             CL = (TVCL + (CRCL - 90.0) * TH_X) * exp(ETA_CL)\n  {extra}\n  V = 40.0 * S\n\
             [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  \
             DV ~ proportional(EPS)\n"
        ));
        let pop = pop_with_wt_crcl(&wt_crcl_grid());
        let (groups, notes) =
            resolve_covariate_mu_groups(&m, &pop, &[], &[false; 2], &diag_omega(&[0.15]));
        // A condition on the η reads it beside φ: no group.
        assert_eq!(groups.len(), usize::from(keeps.is_some()), "{extra}: {notes:?}");
        let got = groups.first().map(|g| (g.needs_data_term, g.keeps_predictions));
        assert_eq!(got, keeps.map(|k| (false, k)), "{extra}: {notes:?}");
    }
}

/// `model.mu_refs` is every anchoring line, a form; a closed-form step may only take the ones whose
/// data read θ and η through `φ` (`closed_form_mu_ref`). A step that reads the list itself brings
/// back a biased update, so the estimators may not.
#[test]
fn closed_form_steps_read_mu_refs_through_one_accessor() {
    // (file, reads): the accessor, the mixture's parse-filtered list, and Bayes's row for a
    // log η it has to move by Metropolis. `score_step_mu_refs` is allowed by name: it reads the
    // references the accessor withholds, for a step that takes the data's own score of θ.
    let allowed = [("saem.rs", 2), ("bayes_mu_design.rs", 1)];
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/estimation");
    let mut dirs = vec![dir];
    let mut files = 0;
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).expect("readable").flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            if path.is_dir() {
                dirs.push(path);
                continue;
            }
            if !name.ends_with(".rs") || name.ends_with("_tests.rs") {
                continue;
            }
            files += 1;
            let text = std::fs::read_to_string(&path).expect("readable");
            let code = text.split("#[cfg(test)]\nmod ").next().unwrap_or(&text);
            let by_name = code.split_once("\nfn score_step_mu_refs").map(|(head, tail)| {
                let body_ends = tail.find("\n}\n").expect("its body ends");
                format!("{head}{}", &tail[body_ends..])
            });
            let code = by_name.as_deref().unwrap_or(code);
            let reads = code
                .lines()
                .filter(|l| !l.trim_start().starts_with("//"))
                .map(|l| l.matches(".mu_refs.").count())
                .sum::<usize>();
            let most = allowed.iter().find(|a| a.0 == name).map_or(0, |a| a.1);
            assert!(reads <= most, "{name} reads `mu_refs` itself: use `closed_form_mu_ref`");
        }
    }
    assert!(files > 20, "the walk found {files} files");
}
