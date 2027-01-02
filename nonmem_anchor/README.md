# NONMEM anchors — catalogue

Reference NONMEM runs committed to satisfy the AGENTS.md "compare with NONMEM
output" rule. They are committed so the next person can tell what already has an
external anchor without re-running NONMEM — which only works if they can find
them, so **this table is the index of every control stream in this directory**:
every `*.ctl` here and in its subdirectories (except the copies under `results/`)
is named by a row, directly or through a `*` / `{a,b}` pattern in the control-stream
column. `tests/nonmem_anchor_index.rs` fails when one is not, so **a new anchor gets
a row in the same PR**. The row is only the pointer: the measured comparison and its
interpretation live in the test file it names (and, for some families, in a section
further down this file). Run outputs (`.ext`, `.phi`, `.tab`, …) are in `results/`.
Listings (`.lst`) are not committed: `tools/nonmem-extract.py run.lst --out-dir results` writes
their numbers to `results/run.nm.json` (#3182).

| Anchors | ferx feature | NONMEM control stream | ferx model |
|---------|--------------|-----------------------|------------|
| **Parameter-scale OMEGA correlation by ETA type** | `omega_param_corr` / `omega_iov_param_corr` chosen from each ETA's type: log-normal × additive `ω_ij/√(ω_jj(e^{ω_ii}−1))`, log-normal × log-normal the bivariate log-normal identity — [#3256](https://github.com/FeRx-NLME/ferx-core/issues/3256) (NONMEM 7.6.0 `$PRED`, `$SIMULATION ONLYSIMULATION SUBPROBLEMS=20` of 100 000 subjects; run from `nonmem_anchor/`: `python3 param_corr_sim_gen.py`, `nmfe76 param_corr_sim.ctl param_corr_sim.lst`, `python3 param_corr_sim_gen.py sim.tab`; numbers in `results/param_corr_sim.summary.txt`). Empirical Pearson correlation, mean of 20 subproblems: at `[[1, 0.4], [0.4, 1]]` CL log-normal × V additive 0.303720 (SE 8.9e-4; ferx 0.305150) and log-normal × log-normal 0.284278 (SE 2.3e-3; ferx 0.286231), eta-level 0.4; at `[[0.5, 0.3], [0.3, 1.5]]` log-normal × additive 0.303593 (SE 6.0e-4; ferx 0.304121), against 0.2274 for the swapped orientation and 0.3464 eta-level, so the unequal block pins which variance sits in the exponent. It **cannot see the kappa move** (`exp(ETA + KAPPA)`, 0.2 → 0.199201 at `[0.01, 0.002, 0.01]`, a gap of 8e-4 far below the Monte Carlo SE at a variance of 0.01); that row's oracle is a 2-D quadrature (gap 3e-11). NONMEM reports no parameter-scale correlation of its own | `param_corr_sim.ctl` | *(in `src/api/tests/tests_param_corr.rs`)* |
| **Parameter-scale OMEGA correlation of a negated ETA or a negative factor** | `omega_param_corr` reads `a_i·a_j·f(s_i·s_j·ω_ij)`, with `s = −1` for an ETA that enters negated (`exp(-ETA)`, `THETA - ETA`) and `a = −1` for a log-normal parameter with a negative η-free factor (`-THETA*EXP(ETA)`) — [#3262](https://github.com/FeRx-NLME/ferx-core/issues/3262) (NONMEM 7.6.0 `$PRED`, `$SIMULATION ONLYSIMULATION SUBPROBLEMS=20` of 100 000 subjects on the `param_corr_sim.csv` dataset; run from `nonmem_anchor/`: `python3 param_corr_sim_gen.py`, `nm3 param_corr_neg_sim.ctl` (it reports "anchor run failed" because a simulation-only run has no OFV), `python3 param_corr_sim_gen.py nm3/anchor/simneg.tab neg`; numbers in `results/param_corr_neg_sim.summary.txt`). A sibling of `param_corr_sim.ctl`, so that stream's random draws and committed numbers stay as they are. Empirical Pearson correlation, mean of 20 subproblems, at `[[1, 0.4], [0.4, 1]]`: CL log-normal × V `THETA*EXP(-ETA)` −0.191347 (SE 7.6e-4; ferx −0.191866, 0.7 SE), CL log-normal × V `THETA - ETA` −0.303275 (SE 9.2e-4; ferx −0.305150, 2.0 SE), CL log-normal × V `-THETA*EXP(ETA)` −0.284604 (SE 1.2e-3; ferx −0.286231, 1.4 SE), against +0.286231, +0.305150 and +0.286231 without the signs. NONMEM reports no parameter-scale correlation of its own | `param_corr_neg_sim.ctl` | *(in `src/api/tests/tests_param_corr.rs`)* |
| **Covariance `S` matrix (score convention)** | `covariance_method = s` / `rsr`: each subject's score is the total derivative of its objective, η̂ re-estimated, NONMEM's `MATRIX=S` convention — [#2974](https://github.com/FeRx-NLME/ferx-core/issues/2974) (NONMEM 7.6.0; `*_est` estimates the MLE, `*_cov_{s,r0,r12,rsr}` evaluate it at six significant figures with `MAXEVAL=0` under `MATRIX=S`, `MATRIX=R`, `MATRIX=R SIGL=12` ([#2201](https://github.com/FeRx-NLME/ferx-core/issues/2201)) and the default `R⁻¹SR⁻¹`; data `data/warfarin.csv`, `data/warfarin_iov.csv`). Warfarin FOCEI, FOCE and IOV (FOCEI). `r12` is also the reference of the converged-fit SE anchors | `wf_{focei,foce,iov}_{est,cov_s,cov_r0,cov_r12,cov_rsr}.ctl` | *(in `tests/covariance_s_nonmem_eval_anchor.rs`, `tests/warfarin_covariance_nonmem.rs`)* |
| **Block-Ω parameter correlation** | `parameter_correlation` reads the natural-scale covariance, so a `block_omega`'s ω correlations are NONMEM's `.cor` ones, not those of the stored Cholesky-scale matrix — [#3605](https://github.com/FeRx-NLME/ferx-core/issues/3605) (NONMEM 7.6.0, warfarin FOCE-I, `$OMEGA BLOCK(2)` on CL, V plus a diagonal KA; `wf_block_est` estimates the MLE (MINIMIZATION SUCCESSFUL, OFV −286.136338753), `wf_block_cov_r12` evaluates it at six significant figures with `MAXEVAL=0`, `$COV MATRIX=R SIGL=12 PRINT=E`; data `data/warfarin.csv`). ferx at the same point, `outer_maxiter = 0`, analytic R: ΔOFV 1e-9; every pair with an Ω within 1.15e-5 (r(ω11, ω21) 0.161662 both), θ/σ pairs within 2.42e-3 (TVKA, NONMEM's FD noise). The packed reading gives r(ω11, ω21) = 0.081947. ferx numbers macOS arm64 and Linux | `wf_block_{est,cov_r12}.ctl` | *(in `tests/block_omega_correlation_nonmem_anchor.rs`)* |
| **Compartment on/off** | `EVID=2`, `CMT=-N` / `CMT=N` on `[odes]` models, one subject per measured case — [#2732](https://github.com/FeRx-NLME/ferx-core/issues/2732) (`ADVAN6 TOL=12`, `MAXEVAL=0`; dataset from `cmt_toggle_gen.py`) | `cmt_toggle.ctl` | `cmt_toggle.ferx`, `tests/cmt_toggle_nonmem_anchor.rs` |
| **Magnitude expression per endpoint** | `CMT=1: DV ~ additive(S * (1.0 + (TPF - 1.0) * EARLY))` and the same in `if/else` branches — [#2731](https://github.com/FeRx-NLME/ferx-core/issues/2731) (`ADVAN6 TOL=9`, `MAXEVAL=0`, all parameters `FIX`; data simulated by `ruv_endpoint_magnitude_sim.ctl`, `ruv_endpoint_magnitude.csv`) | `ruv_endpoint_magnitude_{cmt,cmt_b,workaround,mixed,shared,ifelse,sim}.ctl` | *(in `tests/ruv_endpoint_magnitude_nonmem_anchor.rs`)* |
| **Magnitude that reads `IPRED`** | `DV ~ additive(EPS * A * exp(B * IPRED) / sqrt(NIND))`, a residual SD non-affine in the prediction — [#3121](https://github.com/FeRx-NLME/ferx-core/issues/3121) (NONMEM 7.6.0 `$PRED`, `$SIGMA 1 FIX`; natural-scale naproxen arm means `ipred_magnitude.csv` = `DV·WPSE` of `data/mbma_naproxen.csv`). FOCEI fit, `MAXEVAL=0` at the initial estimates, FOCE without `INTER` (`EMAX` log-normal, so `f(η̂) − Hη̂ ≠ f(η = 0)`), a no-random-effects fit, and POSTHOC η̂ / IPRED / IWRES / CWRES at the optimum | `ipred_magnitude{,_init,_foce_init,_nore,_post}.ctl` | `ipred_magnitude_fit.ferx` *(in `tests/ipred_magnitude_nonmem_anchor.rs`)* |
| **Held covariance at the internal guard** | a variance collapsed onto ferx's internal lower guard (ω = e⁻¹² = 6.1442123533282098e-6) is held by the covariance step, every other SE conditional on it — [#2797](https://github.com/FeRx-NLME/ferx-core/issues/2797) (`ADVAN2 TRANS2`, FOCE-I `$EST MAXEVAL=0 POSTHOC SIGL=12`, `$COV MATRIX=R SIGL=12`, the KA variance `FIX` on the rail; fixture A from `tests/data/guard_hold/sim_oral_no_ka_iiv.py`, observations re-keyed to `CMT=2` in `guard_hold.csv`). "Held" means `FIX` at the estimate, which NONMEM computes. OFV Δ 5.2e-8; SEs within 1.25e-3 relative (TVV; FD `$COV` vs ferx's analytic R). Does **not** separate held from unheld at this point (they differ by ≤ 5.4e-6); that is `tests/guard_hold.rs`'s FIX-clone and poor-σ straddle | `guard_hold.ctl` | *(in `tests/guard_hold_nonmem_anchor.rs`)* |
| **Mixture under Laplace** | a two-class `[mixture]` model scored with the Laplace subject objective at each class mode, exact gradient and R-matrix — [#3025](https://github.com/FeRx-NLME/ferx-core/issues/3025) (`$MIX NSPOP=2`, `$EST METHOD=COND LAPLACIAN INTER`, `$COV MATRIX=R`, NONMEM 7.5.1, on `mixture_iv.csv`, a copy of `tests/nonmem/mixture_iv.csv`; the FOCEI counterpart is `tests/nonmem/mixture_iv.ctl`). NONMEM: MINIMIZATION SUCCESSFUL, OFV 301.772953, TVCL1 0.949834 (SE 0.103901), TVCL2 2.81952 (SE 0.253250), V 10.0110 (SE 0.186752), P(1) 0.470531 (SE 0.102098). ferx (`mixture_laplace.ferx`, `logit(1) = MIXL`, SE mapped by `p(1−p)·SE(MIXL)`) evaluated at NONMEM's optimum: ΔOFV **−3.8e-7**; SEs (exact R vs NONMEM's finite-difference R) 2.7e-3 / 7.0e-3 / 4.1e-4 / 1.7e-4 relative (TVCL2's 0.7 % is the same gap as on the FOCEI anchor `mixture_iv_cov.ctl`). A free ferx fit from the model file's starts lands at ΔOFV −4.8e-7 with every θ within 2.4e-5. Scoring the point with the FOCEI objective instead moves it by ~0.19, so the anchor separates the two objectives. ferx numbers macOS arm64 | `mixture_laplace.ctl` | `mixture_laplace.ferx` *(in `tests/mixture_laplace_nonmem_anchor.rs`)* |
| **Held `[mixture]` override at the internal guard** | a per-class `omega(2)` override collapsed onto ferx's internal lower guard is held and listed with `class: 2`, every other SE conditional on it — [#2809](https://github.com/FeRx-NLME/ferx-core/issues/2809) (`ADVAN1 TRANS2`, `$MIX NSPOP=2`, the override as a second ETA used only for `MIXNUM.EQ.2`, `FIX` on the rail; FOCE-I `$EST MAXEVAL=0 POSTHOC SIGL=12`, `$COV MATRIX=R SIGL=12`; data from `tests/data/guard_hold/mix_override_collapse.py`, copied unchanged as `guard_hold_mix_override.csv`). OFV Δ 2.2e-8; SEs within 4.0e-4 relative (σ), each SE against its own bound (2× its measured gap, floor 2e-5). **Does** separate held from unheld on 5 of 6 SEs — e.g. TVCL2 (unheld moves it 5.37e-3, NONMEM gap 4e-7) and σ (9.3e-3 vs 4.0e-4); not on TVCL1 (3.2e-4) | `guard_hold_mix_override.ctl` | *(in `tests/guard_hold_mix_override_nonmem_anchor.rs`)* |
| **`[mixture]` per-class override SEs** | the estimate, SE and label of interior `omega(2)` / `sigma(2)` overrides (`se_mixture_overrides`, `mixture_override_params`) — [#2833](https://github.com/FeRx-NLME/ferx-core/issues/2833) (`ADVAN1 TRANS2`, `$MIX NSPOP=2`, each override a second ETA / EPS used only for `MIXNUM.EQ.2`; FOCE-I `$EST MAXEVAL=0 POSTHOC SIGL=8`, `$COV MATRIX=R SIGL=8` at ferx's FOCEI estimate; data from `tests/data/mixture/mix_override_se.py`, copied unchanged as `mix_override_se.csv`). OFV Δ 9e-8. Analytic R: all 8 SEs within 7.2e-5 relative (overrides 3.8e-6 Ω, 4.1e-5 σ); FD R within 3.75e-3; each SE against its own bound (2× its gap, floor 2e-5), Linux aarch64 = macOS arm64. **SIGL sweep:** SIGL=12 moves TVCL2 by 1.0 % and `EPS_MIX2` by 0.66 %, SIGL=14 TVCL2 by 9 % — NONMEM's FD step, not ferx (ferx analytic and FD R agree with SIGL=8) | `mix_override_se.ctl` | *(in `tests/mixture_override_se_nonmem_anchor.rs`)* |
| **Savic transit** | `transit(n, mtt)` — PR [#343](https://github.com/FeRx-NLME/ferx-core/pull/343) | `savic_transit.ctl` | `transit_savic_fit.ferx` |
| **Freijer & Post IG** | `igd(mat, cv2)` — issue [#347](https://github.com/FeRx-NLME/ferx-core/issues/347) | `freijer_ig.ctl` | *(in `tests/igd_nonmem_anchor.rs`)* |
| **Weibull** | `weibull(td, beta)` — [#322](https://github.com/FeRx-NLME/ferx-core/issues/322) Phase 2 | `weibull_absorption.ctl` | `weibull_absorption_fit.ferx` |
| **Biphasic IG** | `FR1*igd(...) + FR2*igd(...)` — [#388](https://github.com/FeRx-NLME/ferx-core/issues/388) | `freijer_biphasic_ig.ctl` | `biphasic_ig_fit.ferx` |
| **Parallel** | `FR1*first_order(ka=KA1) + FR2*first_order(ka=KA2)` — [#505](https://github.com/FeRx-NLME/ferx-core/issues/505) | `parallel_first_order.ctl` | `parallel_first_order_fit.ferx` |
| **Mixed** | `FZO1*first_order(ka=KA) + FZO*zero_order(dur=DUR)` — [#505](https://github.com/FeRx-NLME/ferx-core/issues/505) | `mixed_zero_first.ctl` | `mixed_zero_first_fit.ferx` |
| **Per-route lag** | `FR1*first_order(ka=KA1) + FR2*first_order(ka=KA2, lag=LAG2)` (IR + delayed-release) | `per_route_lag.ctl` | `per_route_lag_fit.ferx` |
| **Steady-state absorption** | `SS=1` into `first_order(ka)` — [#719](https://github.com/FeRx-NLME/ferx-core/issues/719) gap 1 (`ADVAN2` exact analytic SS; `KA` slow so the absorption tail spans `II`) | `ss_first_order.ctl` | *(in `tests/ss_absorption_nonmem_anchor.rs`)* |
| **Infusion into absorption** | `RATE>0` into `first_order(ka)` — [#719](https://github.com/FeRx-NLME/ferx-core/issues/719) gap 2 (`ADVAN2` native zero-order-into-depot = the kernel convolution `R_in_inf`) | `inf_first_order.ctl` | *(in `tests/infusion_absorption_nonmem_anchor.rs`)* |
| **Dose compartment** | any `CMT` on the six analytical disposition models — [#375](https://github.com/FeRx-NLME/ferx-core/issues/375) (`ADVAN1/2/3/4/11/12`, `MAXEVAL=0`, `$TABLE FORMAT=,1PE17.10`) | `dose_cmt_*.ctl` (13) | *(in `tests/nonmem_dose_compartment_anchor.rs`)* |
| **Zero-`FIX` placeholder ηs** | four live ηs next to six `omega NAME ~ 0 FIX`: the objective and the EBEs are those of the model without them — [#3150](https://github.com/FeRx-NLME/ferx-core/issues/3150) (`ADVAN3 TRANS4`, `METHOD=1 INTERACTION MAXEVAL=0 POSTHOC`; NONMEM 7.5.1 gives 744.72835307525645 with and without the placeholders; `data/three_cpt_iv.csv` as `zero_fix_eta.csv`; the null stream reads the same file) | `zero_fix_eta.ctl`, `zero_fix_eta_null.ctl` | *(in `tests/zero_fix_eta_nonmem_anchor.rs`)* |
| **SDE state-space filter** | a `[diffusion]` fit scores the extended Kalman filter's one-step-ahead innovations, the mean corrected at each record — [#1285](https://github.com/FeRx-NLME/ferx-core/issues/1285) (NONMEM 7.5.1 `$PRED`: the scalar filter of a 1-cpt IV SDE unrolled over each row's earlier records, carried as data columns, so NONMEM's ETA-derivatives are exact; `MAXEVAL=0`, `INTERACTION`; data drawn from the SDE by `sde_kalman_gen.py`, which writes every stream). FOCEI ΔOFV −5.5e-4 (ferx's `H̃` holds `p_obs` η-independent), Laplace −1.9e-7. The control `sde_kalman_nomean.ctl` drops the mean update, ferx's filter before #1285, and sits 3.69 above | `sde_kalman_{focei,laplace,nomean}.ctl` | `sde_kalman_fit.ferx` *(in `tests/sde_kalman_nonmem_anchor.rs`)* |
| **`TIME` in the structural readout** | `[scaling] y = <expr>` referencing the `TIME` built-in — [#1028](https://github.com/FeRx-NLME/ferx-core/issues/1028) (`ADVAN13 TOL=9`, `MAXEVAL=0`, all `$THETA` `FIX`; the ferx readout and NONMEM's `$ERROR IPRED` are the same per-record object) | `scaling_time_readout.ctl` | *(in `tests/scaling_time_readout_nonmem_anchor.rs`)* |
| **IMP M-step, no closed-form step** | every θ and σ on the weighted M-step, 14 coordinates, non-mu-referenced — [#2718](https://github.com/FeRx-NLME/ferx-core/issues/2718). Measured comparison in `docs/estimation/impmap.qmd` | `imp_non_mu_ref_mstep.ctl` | `imp_non_mu_ref_mstep_fit.ferx` |
| **Dose attributes by compartment** | F and lag belong to the compartment a dose enters: a bare `f=` / `lagtime=` (or the bare `F` / `LAGTIME` of an ODE model) is `F1` / `ALAG1` only, and `pk` models read `F{n}` / `ALAG{n}` by name — [#3620](https://github.com/FeRx-NLME/ferx-core/issues/3620) (NONMEM 7.6.0, `MAXEVAL=0`, `$TABLE FORMAT=,1PE17.10`; `ADVAN2`, `ADVAN4`, `ADVAN3`; seven subjects mixing `CMT` 0/1/2/3 boluses, `ADDL`, an `SS` dose and infusions, from `python3 dose_attr_cmt_gen.py`). `*_bare` sets `F1`/`ALAG1` only, `*_full` every dosed compartment's own. ferx `pk` (superposition and event walk) and an `[odes]` twin: worst relative gap 3.5e-11 over every leg; the old contract (bare F and lag on every dose) fails the `bare` legs | `dose_attr_cmt_advan{2,4,3}_{bare,full}.ctl` | *(in `tests/pk_f1_alag1_nonmem_anchor.rs`)* |
| **Oral central infusion** | `RATE>0` into an oral model's central `CMT=2` (depot bypass) at `F=1` and `F2=0.6` — [#376](https://github.com/FeRx-NLME/ferx-core/issues/376) (the #350 event-driven fix, directly anchored; the dose_cmt anchors cover oral infusion into the *peripheral* only) | `oral_central_inf_advan{2,4}_f{1,06}.ctl` (4) | *(in `tests/oral_central_infusion_nonmem_anchor.rs`)* |
| **Dose attribute in an init seed** | `[odes] init(state) = F * …` / `= LAGTIME * …` — [#1046](https://github.com/FeRx-NLME/ferx-core/issues/1046) (`ADVAN13 TOL=9`, `MAXEVAL=0`, all `$THETA` `FIX`). Each pair holds the *value* fixed and varies only whether the seeded name is a dose attribute (`A_0(1) = F1*100` vs an ordinary `FSEED` of equal value), isolating the one question: does an initial condition treat `F1`/`ALAG1` as an attribute or as a number? **A and B are byte-identical**, so the seed reads the raw value — bioavailability is not applied to it and lag does not shift it. Note NONMEM deposits `A_0(n)` at the **first data record**, not `t = 0`, so the dataset carries an explicit `t = 0` observation to match ferx's convention (and to read the seed off directly as `IPRED(0) = seed/V`) | `odes_init_dose_attr_{f,lag}_{A,B}.ctl` (4) | *(in `tests/odes_init_dose_attr_nonmem_anchor.rs`)* |
| **TV covariates × IIV lagtime** | an estimated `ALAG1` whose lagged dose arrival lands past a time-varying covariate change — [#1060](https://github.com/FeRx-NLME/ferx-core/issues/1060) (`ADVAN13 TOL=9`, oral 1-cpt, `$EST MAXEVAL=0 POSTHOC`, so one evaluation at fixed θ). `WT` is allometric on **both** `CL` and `KA`: with a plain `KA` the depot's own velocity carries no covariate, the post-arrival field does not jump, and the defect does not reproduce. **A** is single-dose (every dose a *first* dose, so `g(x⁻) = 0` and only the post-arrival snapshot is under test); **B** adds a second dose landing with residual drug, so the pre side is live too; **D** is B with the dose row carrying the next record's `WT`, one number apart from B; **C** is B plus a record between the dose row and the arrival. A and D match NONMEM (Δ 5e-6 / 2e-6); B diverges by 14.89 OFV on `PRED`, which D isolates to the interval `[dose record, lagged arrival]` and C attributes to ferx not breaking the timeline at the dose record's own time — a predictor question tracked separately | `tvcov_lag_saltation{,_multidose,_md_control,_md_shrink}.ctl` (4) | `tvcov_lag_saltation_fit.ferx` |
| **Dense `[derived]` grid** | `integral(IPRED, step=)` and `max(IPRED, step=)` read the model between records, each grid point under the record that ends its interval — [#3423](https://github.com/FeRx-NLME/ferx-core/issues/3423) (NONMEM 7.6.0 `nonmem:7.6.0-anchor`, `ADVAN2 TRANS2`, FOCE-I `MAXEVAL=0 POSTHOC` at fixed parameters; six sparse q12h subjects with `WT` 70 → 100 at the t = 30 sample; NONMEM's dataset adds an `EVID=2` row every 0.5 h carrying the next record's `WT` (NOCB), ferx reads the records only; data from `derived_dense_grid_gen.py`). OFV 49.55866943. Anchors the time-varying-covariate case only: NONMEM runs `$PK` at an `EVID=2` row with that row's `TIME`, so a `TIME`-reading parameter has no NONMEM spelling of this readout (that case rests on the closed form in `tests/derived_output.rs`) | `derived_dense_grid.ctl` | `derived_dense_grid_fit.ferx` *(in `tests/derived_dense_grid_nonmem_anchor.rs`)* |
| **Dense `[derived]` grid with `[initial_conditions]`** | `integral(IPRED, window=12, step=)` and `min(IPRED, window=12, step=)`, and the same on `PRED` (η-free, to the table's 13 digits), on a closed form with `init(central) = CONC0 * V`, across an `EVID=4` reset that re-lays the amount — [#3441](https://github.com/FeRx-NLME/ferx-core/issues/3441) (NONMEM 7.6.0 `nonmem:7.6.0-anchor`, `ADVAN2 TRANS2` with `A_0(2)`, FOCE-I `MAXEVAL=0 POSTHOC` at fixed parameters; the #3423 sparse q12h design with a static per-subject `CONC0` and the t = 36 dose as `EVID=4`; NONMEM's dataset adds an `EVID=2` row every 0.5 h, two at a dose time (before and after it), ferx reads the records only; data from `derived_dense_init_gen.py`). OFV 137.71739261. The window `[24, 36)` ends on the reset, so its right edge reads the residue plus the first amount, not the fresh one. Static covariates only: the init pass decays under its lay-down record's parameters | `derived_dense_init.ctl` | `derived_dense_init_fit.ferx` *(in `tests/derived_dense_init_nonmem_anchor.rs`)* |
| **Dense `[derived]` grid, Form C output** | the same grid readouts through a closed-form `y = <expr>` output: depot amount and `TIME` at the readout, `WT` of the governing record — [#3442](https://github.com/FeRx-NLME/ferx-core/issues/3442) (NONMEM 7.6.0 `nonmem:7.6.0-anchor`, `ADVAN2 TRANS2`, FOCE-I `MAXEVAL=0 POSTHOC` at fixed parameters; the #3423 row's data plus an `EVID=2` row ahead of each dose, for the left limit an `integral` window closes on; `$ERROR` `IPRED = A(2)/V + 0.01*A(1) + 0.5*TIME/(TIME+4) + 0.002*WT`; data from `derived_dense_grid_gen.py`). OFV 52.23050955 | `derived_dense_formc.ctl` | `derived_dense_formc_fit.ferx` *(in `tests/derived_dense_grid_nonmem_anchor.rs`)* |
| **Dense `[derived]` grid on several observed compartments** | `integral(IPRED, step=, cmt=N)` and `max(IPRED, step=, cmt=N)` read compartment N's output between records on a subject observed on two compartments — [#3443](https://github.com/FeRx-NLME/ferx-core/issues/3443) (NONMEM 7.6.0 `nonmem:7.6.0-anchor`, `ADVAN13 TOL=12`, depot → parent (CMT 2) → metabolite (CMT 3), `IPRED = A(2)/V`, or `A(3)/VM` when `CMT = 3`, FOCE-I `MAXEVAL=0 POSTHOC` at fixed parameters; six q12h oral subjects whose samples alternate between parent and metabolite, `WT` 70 → 100 at the t = 30 sample on the parent's clearance; NONMEM's dataset adds, for each CMT, an `EVID=2` row every 0.5 h carrying the next record's `WT` (NOCB), ferx reads the records only; data from `derived_dense_cmt_gen.py`). OFV 80.76615827. Agreement η 2.9e-8, window AUC 3.1e-8, CMAX 2.0e-8 (macOS arm64); the other compartment's grid is 8.2e-2 away | `derived_dense_cmt.ctl` | `derived_dense_cmt_fit.ferx` *(in `tests/derived_dense_cmt_nonmem_anchor.rs`)* |
| **`TAD`-reading RHS × estimated lagtime** | an `[odes]` right-hand side that reads the `TAD` built-in while the model carries an estimated `LAGTIME` — [#1070](https://github.com/FeRx-NLME/ferx-core/issues/1070) (`ADVAN13 TOL=9`, `$EST MAXEVAL=0 POSTHOC INTERACTION`). `TAD` is injected into the RHS as a constant, but its anchor *is* the lagged arrival, so the analytic gradient dropped `∂TAD/∂ALAG = −1`; predictions stayed exact, and only the FOCEI `h` matrix — hence the reported OFV — moved. **A** is single dose, **B** adds a second dose so the `TAD` anchor also *switches* mid-record-interval. NONMEM has no `TAD` built-in in `$DES`, so `TDOS` is derived from `T` with `MTIME(1)` placing the break at the second arrival; two other constructions were measured wrong first (`MPAST` bookkeeping → 40 % IPRED error; `MTIME` inside an `IF` → NM WARNING 3, no execution), and omitting `MTDIFF = 1` is only a warning yet moves the OFV 41 units — see `tad_lag_deterministic_truth.py`, the independent RK4 reference used to settle it. `WT` carries a **FIXED-zero** exponent purely to route ferx to its event-driven predictor (#1110), so it cannot affect any prediction — **obsolete since [#1124](https://github.com/FeRx-NLME/ferx-core/issues/1124)**, which routes a model-time-reading RHS there directly; kept only so a passing anchor is not perturbed, and deliberately not repeated in `mr_tad.ctl` | `tad_lag_{A,B}.ctl` (2) | `tad_lag_{A,B}_fit.ferx` |
| **`TAD`-reading RHS on a closed-form-eligible model** | an `[odes]` right-hand side that reads the `TAD` built-in on a model whose absorption ferx can serve in **closed form** (one built-in `first_order` forcing into a linear 1-cpt disposition) — [#1124](https://github.com/FeRx-NLME/ferx-core/issues/1124) (`ADVAN13 TOL=9`, `$EST MAXEVAL=0 POSTHOC INTERACTION`). That fast path never evaluates the right-hand side, so the `TAD` term was **absent from the predictions**, not approximated — output was bit-identical to the same model with the term deleted. Unlike #1070 this is a *value* defect and needs no lagtime. Two doses, so the `TAD` anchor switches strictly inside the observation range with records on both sides (11.5 / 12.5) and the second dose lands on residual drug (22.90 against an eventual peak of 91.21) — a single dose would make `TAD == TAFD` and could not tell the two apart. No `MTIME` is needed here precisely because there is no lag: `TDOS` switches *at* a dose record, which NONMEM already breaks on — verified, not assumed, against `mr_tad_deterministic_truth.py` (independent stdlib RK4) via `mr_tad_det.ctl` (`$OMEGA 0 FIX`), agreeing to **1.7e-5**, i.e. `$TABLE` print precision. No `WT` column: #1124 routes a model-time-reading RHS to the event-driven predictor directly, so the #1110 workaround the `tad_lag` streams need is obsolete. ferx **−12.4832** before the fix vs NONMEM **−234.478426** (222 OFV units), **−234.478426** after (2.5e-7) | `mr_tad.ctl`, `mr_tad_det.ctl` (2) | `mr_tad_fit.ferx` |
| **Lagged zero-order absorption into the states engines** | `zero_order(dur=DUR, lag=LAG)` read back through the *states* paths, not the objective — [#1171](https://github.com/FeRx-NLME/ferx-core/issues/1171) (`ADVAN13 TOL=9`, `$EST MAXEVAL=0 POSTHOC`, all `$THETA` `FIX`). A zero-order route is delivered as a per-segment *constant rate* admitted only when the segment is fully inside the window, so the timeline must break at the route's onset as well as its end; two of the four break-time builders pushed only the end, and the rate was dropped for the whole window — a model whose only input is a lagged `zero_order` read **exactly zero** on the sdtab / dense / hazard / simulate paths. Two design points: the input is NONMEM's own duration-modeled dose (`RATE=-2` + `D1=DUR`, shifted by `ALAG1=LAG`), **not** `mixed_zero_first.ctl`'s `PODO`/`F1=0` `$DES` trick — `PODO` tracks only the most recent dose, and this fixture needs the second window to open with drug from the first still present; and the target is **`PRED`/`IPRED`, not the OFV** — ferx's objective path was already correct, so an OFV anchor passes vacuously in both directions. Setup validated before use: NONMEM `PRED` at t=2.3 is `7.6884E-01` against `0.768837` hand-computed from the closed form. Only the `lag_cmt = 0` case is expressible (`ALAGn` is per-compartment). ferx **0.0 at every observation** before the fix, **2.8e-5** after, i.e. `$TABLE` print precision. `#OBJV = -264.65083533221622` | `lagged_zo.ctl` | `lagged_zo_fit.ferx` |
| **Time-dependent hazard on an autonomous PK block** | a joint PK-TTE `[event_model] hazard =` that reads `TIME` (Gompertz baseline × exposure) while the `[odes]` PK block is time-invariant — [#1166](https://github.com/FeRx-NLME/ferx-core/issues/1166) (`ADVAN13 TOL=9`, `$OMEGA 0 FIX`, `$EST MAXEVAL=0 POSTHOC`, all `$THETA` `FIX`, `$TABLE FORMAT=s1PE15.8`). The injected `d/dt(__chz_<cmt>)` line made the whole model read as non-autonomous, so it declined #570's single shared solve and integrated twice per subject. This is the first anchor with `TIME` **live** in a hazard at all: a grep for a time-reading `hazard =` over `src/ tests/ examples/ docs/` was empty, and the identity trick `× (1.0 + 0.0*TIME)` used by the routing oracle proves routing only. Non-degeneracy is the run's own `GAM = 0` twin (`~/NONMEMruns/pktte-engine-split/pktte_eta0.ctl`, same data, same THETA): `H(t)` differs by **0.55 %** at the earliest event record and **85 %** at the latest, against a 5e-8 bound. Two objects compared — `A(3)` (constant-free) and per-subject `.phi` `OBJ`; the second is sound because the ferx↔NONMEM constant was *measured* to be **zero** on the twin (`2 × individual_nll` **is** `OBJ`, no `n·log 2π`). Needs ferx `ode_reltol = 1e-9 / ode_abstol = 1e-11`: at ferx's defaults the same comparison is good only to ~8e-4 per subject. ferx matches to **3.6e-9** (`H`), **4.3e-9** (`h`), **6.0e-8** (per-subject objective). `#OBJV = 1912.025` | `pktte_tdep.ctl` | `pktte_tdep_fit.ferx` |
| **Clock-forward RTTE on a drug-driven ODE hazard** | `type = rtte, clock = forward` with an ODE-accumulated `hazard =` that reads the concentration, each gap scored as `H(tₖ) − H(tₖ₋₁)` — [#3152](https://github.com/FeRx-NLME/ferx-core/issues/3152) (NONMEM 7.5.1 `ADVAN13 TOL=9`, a `$DES` CHZ state differenced across records in `$ERROR`, `$EST LAPLACE LIKELIHOOD MAXEVAL=0 POSTHOC`, all `$THETA` `FIX`, `$OMEGA 0 FIX`; 8 subjects, doses at 0/12/24, events on both sides of each dose). Per-subject `OBJ` within 1.1e-8 of `2 × individual_nll` | `pkrtte_fwd.ctl` | `pkrtte_fwd_fit.ferx`, `tests/pkrtte_fwd_nonmem_anchor.rs` |
| **Clock-reset RTTE on a drug-driven ODE hazard (gap clock)** | `type = rtte, clock = reset` with an ODE-accumulated `hazard =` reading the gap clock `TSLE` and the concentration, each gap scored as `H(tₖ) − H(tₖ₋₁)` with `h(tₖ)` on the closing gap's clock — [#3507](https://github.com/FeRx-NLME/ferx-core/issues/3507) (NONMEM 7.5.1 `ADVAN13 TOL=9`, `$DES` reading `T − TL` with `TL` the previous event's time carried in `$PK`, `$EST LAPLACE LIKELIHOOD MAXEVAL=0 POSTHOC`, all `$THETA` `FIX`, `$OMEGA 0 FIX`; `pkrtte_fwd.csv`). Per-subject `OBJ` within 1.5e-8 of `2 × individual_nll` | `pkrtte_reset.ctl` | `pkrtte_reset_fit.ferx`, `tests/pkrtte_reset_nonmem_anchor.rs` |
| **`TIME`-dependent disposition under an ODE-accumulated hazard** | a joint PK-TTE `[event_model] hazard =` that reads a state whose `[odes]` RHS reads a `TIME`-dependent individual parameter, `CL = TVCL·(1 + KT·TIME)` — [#1920](https://github.com/FeRx-NLME/ferx-core/issues/1920) (`ADVAN13 TOL=10`, `$OMEGA 0 FIX`, `$EST METHOD=1 LAPLACE INTER MAXEVAL=0 POSTHOC`, all `$THETA` `FIX`, `$TABLE FORMAT=s1PE23.16`). NONMEM runs `$PK` at every record and advances to it under that record's values, the TTE row and an `EVID=2` row included; ferx's hazard pass held `CL` at its `TIME = 0` value until #1920, and #1853 refused the model. Four subjects: 1 is the closed form of `tests/survival_time_dependent_pk.rs` (NONMEM `H(20)` = 0.577304587502 against a Simpson quadrature's 0.577304587464, 6.5e-11; the frozen pass read 0.6356), 2 a second dose on residual drug and a censored row, 3 an `EVID=2` record, 4 no Gaussian observation. Compared: `A(2)` and `HAZ` at every post-dose record, and per-subject `.phi` `OBJ` against `2 × individual_nll`: ferx (reltol 1e-10) matches to **1.4e-10** (`H`), **4.2e-11** (`h`) and **2.0e-9** (per-subject objective), macOS arm64. **Provenance: NONMEM 7.5.1 (`nmfe75`), image `pharma_ai_r:issue-230`, 2026-11-30.** `#OBJV = 37.326` | `pktte_tdep_pk.ctl` | `pktte_tdep_pk_fit.ferx` (in `tests/pktte_tdep_pk_nonmem_anchor.rs`) |
| **`SS=1` dose × ODE-accumulated hazard** | a joint PK-TTE `[event_model] hazard =` on a subject whose dose carries `SS=1` — [#1210](https://github.com/FeRx-NLME/ferx-core/issues/1210) (`ADVAN13 TOL=9`, `$OMEGA 0 FIX`, `$EST MAXEVAL=0 POSTHOC`, all `$THETA` `FIX`, `$TABLE FORMAT=s1PE15.8`). The steady-state equilibration cycled the injected `d/dt(__chz_<cmt>)` accumulator along with the PK states, so `H(0)` held the run-in's own hazard instead of 0. **This family has no native NONMEM comparator, and that is a measured result, not an assumption** — `ss_chz_r1_*.ctl` hand NONMEM's own SS routine the augmented system and it returns `A(3) = −2.39e7` with `#OBJV = +INF` (const) or `NUMERICAL DIFFICULTIES WITH STEADY STATE SOLUTION` / `PROGRAM TERMINATED BY OBJ` (drug). The anchor is instead the construction a NONMEM user must write by hand: `ss_chz_r2_*.ctl`, an explicit 51-dose pulse train (0, 12, …, 600) whose `$DES` gates the hazard on `T ≥ 600`, so the PK is at its periodic steady state and `A(3)` restarts at the record. Three arms, in the order that makes them trustworthy: `const` (`BETA = 0`) reproduces the closed form `H(t) = H0·t` to the printed digits, which certifies the train itself; `drug` is then the oracle for what no closed form sees; `tdep` (Gompertz `EXP(GAM·(T−600))`) pins the model clock, the quantity an SS run-in displaces. The PK side was never wrong — ferx's `PRED` already matched `IPRED` to 8 digits before the fix | `ss_chz_r1_{const,drug}.ctl`, `ss_chz_r2_{const,drug,tdep}.ctl`, `ss_chz_r3_{const,drug}.ctl`, `ss_chz_r4_const.ctl`, `ss_chz_r5_drug_lag.ctl` ([#1220](https://github.com/FeRx-NLME/ferx-core/issues/1220)) (9) | `ss_chz_{const,drug,tdep}_fit.ferx` |
| **Level block read by a TTE-only subject** | a `theta PLACEBO[STUDY, contrast = ref]` block read by a joint PK-TTE hazard, on data with two subjects that carry **no Gaussian observation** — [#1797](https://github.com/FeRx-NLME/ferx-core/issues/1797) (`ADVAN13 TOL=9`, `$OMEGA 0 FIX`, `$EST MAXEVAL=0 POSTHOC`, all `$THETA` `FIX`, `FORMAT=s1PE23.16`). Before the fix ferx indexed every such subject at level 1, so subject 99 (`STUDY=3`) read `STUDY=1`'s θ in its hazard. NONMEM has no level-index object — `$PK` reads the record's own `STUDY` — so its value *is* the closed form. Non-degeneracy: 98 (`STUDY=1`, level 1 either way) and 99 straddle the fix; their hazards differ by e¹, a **0.797202** gap in per-subject `OBJ`. Each TTE-only subject has a `t = 0` `EVID=2` row so NONMEM starts integrating `CHZ` at 0, as ferx does. Compared: per-subject `.phi` `OBJ` vs `2 × individual_nll` (constant measured zero on `pktte_tdep`). ferx matches to **0** (TTE-only pair, a closed form on both sides) and **9.3e-8** (joint subjects, ODE tolerance), macOS arm64. `#OBJV = 50.593` | `level_no_gaussian.ctl` | `level_no_gaussian_fit.ferx` (in `tests/level_no_gaussian_nonmem_anchor.rs`) |
| **`TIME` after a reset that restarts it, outside `$PK`** | what `TIME` reads inside `[odes]`, in a `[binary_model]` linear predictor and in an `[event_model] hazard =` once an `EVID=3/4` row restarts `TIME` - [#1978](https://github.com/FeRx-NLME/ferx-core/issues/1978). **A measurement, taken before any code, and a measured defect:** ferx's reader shifts a restarted period past the previous one, and those three surfaces read the shifted clock. Three two-period fixtures, period 2 restarting `TIME` at 0 (`make_reset_clock_fixtures.py`, seeded), each fitted by NONMEM; then at its optimum with `MAXEVAL=0` (`make_reset_clock_arms.py`) a **`shifted`** arm (the data moved exactly as ferx's reader moves it: the objective NONMEM would give if the clock kept running) and a **`control`** arm (the time term zeroed, so nothing reads either clock). The TTE arms run at η = 0 (`eval` is the written data), because with the η live this joint PK-TTE model shows a 0.12 OFV ferx/NONMEM gap with no reset and no time term at all, which is not #1978's. **What NONMEM reads, from its own tables:** `$DES`'s `T` restarts at the reset row (compartment 2 of the ode stream integrates `T`; it holds `TIME²/2` in both periods, to 1e-8), the binary log-odds and the TTE hazard in `$ERROR` read the written `TIME` (to 1e-12), and the TTE cumulative hazard is the hazard integrated on the restarted clock (to 8e-11, by an independent quadrature). **ferx main at NONMEM's optimum**, written / NONMEM written / NONMEM shifted: ode 6205.4986098 / −1442.1814208 / 6205.4986098; cat 914.1576717 / 779.5259695 / 914.1576675; tte 4271.4439361 / 4032.7939587 / 4271.4439368. So ferx reproduces the running clock (4.9e-8, 4.2e-6, 6.2e-7) and misses NONMEM by 7648, 135 and 239. Controls agree to 4.7e-8, 6.6e-5, 4.5e-7; the cat control is 7.4e-10 since the exact η-Hessian of [#2437](https://github.com/FeRx-NLME/ferx-core/issues/2437). ferx numbers are Linux aarch64 (`tools/linux-test.sh`); macOS arm64 is within 7.8e-5 of every one. Fixed by [#3609](https://github.com/FeRx-NLME/ferx-core/pull/3609): the `*_matches_nonmem_written` tests assert NONMEM's written objective, met to 7.6e-11 (ode), 5.8e-10 (cat) and 4.6e-7 (tte) on macOS arm64. **ADVAN6, not ADVAN13:** in the image below, ADVAN13 aborts with `ERROR IN LSODA: CODE -3` on the first record whenever an ETA is live. The committed `evid_reset_lag_advan13.ctl` does too once its `$OMEGA` is unfixed, and reproduces its committed OBJ with it fixed. `T` comes from PREDPP, not from the solver; ADVAN14 gives every arm to <= 2e-5. **Provenance: NONMEM 7.5.1 (`nmfe75`, `/opt/NONMEM/nm751/run/nmfe75`), `pmx` image `872eb1f3b96d` with a current license mounted, 2026-10-14. That setup reproduces #1969's `param_time_reset` 7.6.0 `nm3` OBJ (−2227.0626095681) to every printed digit.** | `reset_clock_{ode,cat,tte}.ctl`, `reset_clock_{ode,cat}_{shifted,control}.ctl`, `reset_clock_tte_{eval,shifted,control}.ctl` (10) | `reset_clock_{ode,cat}{,_control}.ferx`, `reset_clock_tte_{eval,control}.ferx` *(tests in `tests/reset_clock_nonmem_anchor.rs`)* |
| **Built-in hazard families after a reset that restarts `TIME`** | an `[event_model] family =` endpoint reads the `TIME` of the data, so a first period does not move the hazard of the second — [#3803](https://github.com/FeRx-NLME/ferx-core/issues/3803) (NONMEM 7.6.0, `METHOD=0 LIKELIHOOD MAXEVAL=0`, η = 0, closed-form `H` and `h` of `TIME` in `$ERROR`). 48 IDs, one per case: exponential, Weibull and Gompertz × one event, an interval-censored event, repeated events under `clock = forward` and `clock = reset` × no reset, a restart after 10 or 100, and records in both periods with `TENTRY` in the second. ferx is within 3.6e-15 of every ID's objective; before the fix the Weibull event at 20 scored 8.60 and 33.14 after a restart at 10 and 100, against 7.18. Data from `make_reset_tte_family_fixtures.py` | `reset_tte_family.ctl` | `tests/tte_reset_written_time.rs` |
| **`TAFD` and `TAD` in `[odes]` after a reset that restarts `TIME`** | a reset that restarts `TIME` starts a new dose history for `TAFD` and `TAD`: inside a restart period both read only that period's doses - [#3612](https://github.com/FeRx-NLME/ferx-core/issues/3612), [#3611](https://github.com/FeRx-NLME/ferx-core/issues/3611). Two periods per subject, two IV boluses per period (so `TAD` differs from `TAFD`), a constant input `KIN` so the amount is non-zero before a period's first dose. IDs 1-10 restart with an `EVID=4` dose; IDs 11-20 restart with an `EVID=3` row and the period's first dose 3 h later, with two observations before it (both clocks read negative there, ferx's pre-first-dose convention). `$DES` spells both clocks from per-record anchor columns `FDT` / `LDT` (`make_reset_clock_tad.py`, seeded); `$PK` values apply over the interval ending at their record, so both are constant over every interval, and `T` restarts at the reset row (measured for #1978 above). `STF`/`STD`, not `S1`/`S2`, which PREDPP reads as compartment scales. NONMEM **-337.14022777827** (fitted, `METHOD=1 INTER`); ferx at NONMEM's optimum (`maxiter = 0`) **-337.14022777** (ΔOFV 6.6e-9 in magnitude), worst relative IPRED gap 4.5e-9, macOS arm64. Before the fix ferx read per-subject clocks: ΔOFV 9.68, IPRED up to 12.4% off. ADVAN6 as for `reset_clock_ode`. **Provenance: NONMEM 7.6.0, `nm3` (`nonmem:7.6.0-anchor`), 2026-12-13; arm64 and arm64-nofma configs agree to 1e-8.** | `reset_clock_tad.ctl` (1) | `reset_clock_tad.ferx` *(test `tad_matches_nonmem_across_a_restart` in `tests/reset_clock_nonmem_anchor.rs`)* |
| **Two level blocks, one absorbing** | `theta B2[OCC]` (three arms, absorbing nothing) next to `theta PLACEBO[STUDY]` (one study per subject, absorbing `ETA_E0`), both sum-to-zero, with no intercept — [#1963](https://github.com/FeRx-NLME/ferx-core/issues/1963) (`$PRED`, FOCE-I `$EST MAXEVAL=0 POSTHOC FORMAT=s1PE23.16`). Before the fix the binder counted B2 with all its levels, which sum to a constant, and refused the model; NONMEM has no level block, so both blocks are written out as `THETA`s of their coding, the last level minus the left-folded sum of the others. Non-degeneracy: within each block every level, dependent ones included, is nonzero and ≥ 0.05 from the others; six distinct η̂. `nm3` cannot baseline a `MAXEVAL=0` run (it greps a line only estimation prints), so the committed results are its `anchor`-image run alone. Compared: OFV, η̂, PRED and IPRED of the bound level spelling at NONMEM's θ — \|ΔOFV\| **5.3e-15**, η̂ **5.6e-17**, PRED **0**, IPRED **1.8e-15**, Linux aarch64 and macOS arm64 alike — and the ferx hand spelling (`level_two_block_hand.ferx`) **bit-identical** to the level spelling. `#OBJV = -11.028` | `level_two_block.ctl` | `level_two_block_fit.ferx` (in `tests/level_two_block_nonmem_anchor.rs`) |
| **Level block on the residual SD × IIV on RUV** | `theta ERRSCALE[STUDY, OCC]` read in `proportional(PROP * exp(ERRSCALE))` next to `iiv_on_ruv = ETA_RUV`, one study per subject, three occasions each — [#1879](https://github.com/FeRx-NLME/ferx-core/issues/1879) (`$PRED`, FOCE-I `$EST MAXEVAL=0 POSTHOC FORMAT=s1PE23.16`). `ETA_RUV` is the common shift of a subject's three levels; before the fix the span certificate read the predictions alone, where `ETA_RUV` has a zero column, so auto bound global sum-to-zero with that shift free and `ETA_RUV`'s ω went to the optimizer's floor. Now auto binds sum-to-zero within each study, the fit this anchors: NONMEM writes it out as `THETA`s, the third occasion minus the sum of the first two, with `Y = IPRED + IPRED*EXP(L)*EXP(ETA(2))*EPS(1)`. Non-degeneracy: every level, dependent ones included, nonzero and ≥ 0.05 from the others; four distinct nonzero `ETA_RUV` η̂. Run by hand on the `anchor` image (`nm3` cannot baseline `MAXEVAL=0`). Compared at NONMEM's θ: the binder's contrast, OFV, both η̂ and IPRED — \|ΔOFV\| **6.6e-8**, η̂ **2.0e-8**, IPRED **1.7e-10**, Linux aarch64 and macOS arm64 alike. `#OBJV = -57.738` | `level_ruv.ctl` | `level_ruv_fit.ferx` (in `tests/level_ruv_nonmem_anchor.rs`) |
| **Derived break-time collision** | a dose whose own break lands within the event-match tolerance of a *derived* break — a per-route onset `dose.time + ALAG + lag`, or an infusion end `dose.time + AMT/RATE` — [#1186](https://github.com/FeRx-NLME/ferx-core/issues/1186) (`ADVAN13 TOL=9`, `MAXEVAL=0`, every `$THETA` `FIX`, `$OMEGA 0 FIX`, `$TABLE FORMAT=s1PE15.8`). **The oracle is not that NONMEM reproduces the coincidence — no control stream can express "two break times 1.78e-15 apart". It is that NONMEM's event handling is typed**, so it applies each dose record exactly once whatever the arithmetic does, which makes its `PRED` an independent statement of the right answer while ferx was out by a whole 100 mg dose. The stream is an exact twin: it hand-writes `RIN = PODO·KA·EXP(−KA·(T−ONSET))` with `ONSET = TDOS + LAGC + LAGR`, forming the same three-term float sum (`8.200000000000001`) on both sides; it needs one extra inert carrier compartment (`F1 = 0`) to capture `PODO`/`TDOS`, which is why the ferx dataset is keyed one compartment lower. Two arms, failing on different engines: the **bolus** arm doubles the `F·AMT` jump on the objective *and* both gated engines (ferx `244.04` vs `144.041725` at 8.2001, `239.11` vs `170.725636` at 12), while the **infusion** arm doubles the `active_infusions` push — the rate for the entire window — on the two `Gated` engines *only*, so the objective agreed with NONMEM to 8 digits (`99.52498572` vs `99.5249857`) while sdtab, the joint PK-TTE hazard, `[derived]` and `simulate()` read `148.30`. That asymmetry is the reason an OFV anchor alone could never have caught it | `break_collision.ctl`, `break_collision_inf.ctl` (2) | `break_collision_fit.ferx` |
| **Observation vs lagged dose arrival, both signs** | an observation whose time sits within the event-match tolerance of a lagged dose arrival — [#1226](https://github.com/FeRx-NLME/ferx-core/issues/1226) (`ADVAN1 TRANS2` and an `ADVAN13 TOL=9` twin, `MAXEVAL=0`, every `$THETA` `FIX`, `$OMEGA 0 FIX`, `$TABLE FORMAT=s1PE23.16`). Unlike #1186, **the coincidence is expressible**: `ALAG1` is passed as a 17-digit literal, and each stream tables `ARR = TDOS + ALAG1` and `SEP = 8.2 - ARR` so the comparison is verified to be on identical doubles — `8.1999999999998678` / `+1.3145040611561853E-13` in the `before` pair, `8.2000000000000011` / `-1.7763568394002505E-15` in the `after` pair. Two signs, and NONMEM's typed event handling settles both: the arrival `1.3e-13` **before** the sample is applied first (`PRED = 1.4538447952823367E+02`), the one `1.8e-15` **after** it is not (`4.5384479528235588E+01`) — a whole 100 mg apart on a fixture whose earlier dose leaves 45.38 in central, so the incoming side of the event is live. ferx read the *pre*-dose 45.38 on the objective, sdtab and the dense/hazard engines in the `before` case, and the *post*-dose 145.38 on the #570 shared solve's CHZ read in the `after` case — opposite signs, one root cause. `ADVAN1` is the exact analytic reference; the `ADVAN13` twin (`IPRED = A(1)/V`, so `×V` to compare) shows the same ordering survives NONMEM's own integrator, agreeing with `ADVAN1` to 6.2e-10 relative | `lag_arrival_read_{before,after}_advan{1,13}.ctl` (4) | *(in `src/ode/predictions_tests.rs::lag_arrival_read_1226`)* |
| **Record ordering at a two-year timescale** | a dose and a sample on the same record time at `TIME = 17520` — [#1226](https://github.com/FeRx-NLME/ferx-core/issues/1226) review (`ADVAN1 TRANS2`, `MAXEVAL=0`, `$THETA` `FIX`, `$OMEGA 0 FIX`, `$TABLE FORMAT=s1PE23.16`). The four anchors above all sit at `t ≈ 8.2`, where `ulp` is 1.78e-15 and the `EVENT_MATCH_TOL` recording band is 563 ulp wide. At `t ≥ 16384` — 17520 h is two years — `ulp` (3.638e-12) exceeds the tolerance, so a band written as the sum `t < t_break + TOL` rounds back and matches **nothing**, not even bit equality. This run pins the answer in that regime: `PRED = 1.4404316545059672E+02`, post-dose, exactly as at `t ≈ 8.2`. It does double duty as the ordering anchor for a **dose landing on the same time as an observation**, which is what `provider_reads_a_dose_landing_on_the_last_observation` checks the analytic-sensitivity walk against — that walk skipped its final break entirely and never applied such a dose (3.79 against production's 1003.79) | `lag_arrival_read_largetime.ctl` | *(in `src/ode/predictions_tests.rs::lag_arrival_read_1226`)* |
| **`SS=1` dose × a model-time-reading `[odes]` RHS** | a steady-state dose on a right-hand side that reads the `TAD` built-in — [#1139](https://github.com/FeRx-NLME/ferx-core/issues/1139) (`ADVAN13 TOL=9`, `MAXEVAL=0 METHOD=0 POSTHOC`, every `$THETA` `FIX`, `$OMEGA 0 FIX`, `$TABLE FORMAT=,1PE20.13`). The steady-state run-in handed the compiled RHS a parameter array two slots short, so `TAD` read `NaN` for the whole run-in and `0.0*TAD` was `NaN` too — merely *mentioning* the built-in broke an ordinary `SS=1` model. **NONMEM has no `TAD` built-in in `$DES`**, so the cycle clock is written by hand as `TADX = MOD(T + 120.0, 12.0)`; that is exactly `TAD` here because the pulses sit at multiples of 12 and 120 is one too. It raises NONMEM's `WARNING 68` (`MOD` outside a simulation block), which concerns gradients and is inert at `MAXEVAL=0`. Three statements make the anchor trustworthy and none of them is ferx-against-ferx: the `TAD` train **converges** (`train_tad_n21` vs `train_tad`, 3.5e-7 over a doubling) while its absolute-clock twin does **not** (`train_tabs_n21` vs `train_tabs`, 0.294) — which is why only `TAD` is anchored and `TAFD`/`T`/`TIME` are a separate question; NONMEM's own SS routine reproduces NONMEM's own 41-dose train to **1.28e-9**; and a **closed form outside both engines** (`A* = D·Φ(II)/(1−Φ(II))`, `Φ(s) = exp(−k(s + c·s²/2))`) reproduces NONMEM to 7.7e-9 and ferx to **3.0e-10** — so NONMEM's uniform 8e-9 offset is its own `TOL=9`/print floor, not ferx drift, and the closed form is the *tighter* reference. ferx **`NaN` at every observation** before the fix, `8.8902009677` against NONMEM's `8.8902010334` after (7.4e-9), asserted separately on the objective engine (`ode_predictions_event_driven`) and the states engine (`ode_dense_solve_states`) — two engines here, not two callers, because the model-time reroute (#1124) sends them to different walkers than the autonomous twin. `ss_tabs*` is committed as the **parity guard** for the absolute-clock half: ferx and NONMEM agree to 1.5e-9 on a value that is *not* a steady state, and a change to the run-in must not move it silently | `ss_tad.ctl`, `train_tad.ctl`, `train_tad_n21.ctl`, `ss_tabs.ctl`, `train_tabs.ctl`, `train_tabs_n21.ctl` (6) | `ss_tad_fit.ferx`, `ss_tabs_fit.ferx` |
| **`TAD` past `II` after a lone `SS=1` dose** | what `TAD` reads in `[odes]` more than one interval after an `SS=1` record with no later dose - [#3786](https://github.com/FeRx-NLME/ferx-core/issues/3786) (`ADVAN13 TOL=9`, `MAXEVAL=0`, η = 0; the model of the row above, sampled 2 to 30 h after the record). `$DES` has no `TAD`, so both streams write it by hand. `train_tad_past` is 41 ordinary doses with the time since the last dose record (set one record late, because `$PK` runs at the record that *ends* an interval); `ss_tad_past` is one `SS=1` record, on the cycle clock before it and the time since it after it. The two agree to 1.5e-9 and lie within 1.4e-8 of the closed form `(trough + D)·Φ(t)/V`; both objectives print 264.788. ferx restarted `TAD` at every multiple of `II`, but only where a sample or another event fell there | `ss_tad_past.ctl`, `train_tad_past.ctl` (2) | `ss_tad_fit.ferx` |
| **Covariate thetas × the EBE warm start** | a two-compartment oral model carrying three covariate thetas, fitted to convergence — [#1290](https://github.com/FeRx-NLME/ferx-core/issues/1290) (`ADVAN4 TRANS4`, `$EST METHOD=1 INTERACTION MAXEVAL=9999`, `$COV MATRIX=R`). Unlike the rest of this table this is an **estimation** anchor, not a prediction one: the question is where the optimizer lands, so nothing is fixed and both engines start from the same initial estimates. ferx stalled on evaluation 1 at the initial point's **-1026.350403** with every theta unchanged; after the fix it reaches **-1195.304253** on its default optimizer and **-1199.429664** on the built-in BFGS, against NONMEM's MINIMIZATION SUCCESSFUL **-1199.4297842339142** — 1.2e-4 OFV, and thetas agreeing to ~4 significant figures (`4.94250/4.94183`, `48.5638/48.5627`, `0.729/0.7296`, `0.5549/0.5549`, `0.5810/0.5774`). The residual **4.13** between ferx's default (NLopt L-BFGS) and the optimum is *not* the stall and is tracked separately: that path stops on `FtolReached` against a warm-started objective reading -1178.09 at a point whose cold-start value is -1195.30. The dataset is `data/two_cpt_oral_cov.csv`, whose observations are on `CMT=2`, central under `ADVAN4` (depot 1) as in ferx's `two_cpt_oral` ([#3621](https://github.com/FeRx-NLME/ferx-core/issues/3621); the run predates that and used a copy recoded 1 → 2) | `covmodel_stall.ctl` | `examples/two_cpt_oral_covmodel.ferx` |
| **Additive (`+`) covariate effects** | a `[covariate_model]` relation *added* to a parameter instead of multiplied into it — [#1313](https://github.com/FeRx-NLME/ferx-core/issues/1313) (`ADVAN4 TRANS4`, `$EST METHOD=1 INTERACTION MAXEVAL=0 POSTHOC`, `$TABLE FORMAT=s1PE23.16`, on `covmodel_stall.csv`). Two arms: **lin** is the additive combination alone (`CL = THETA(1)*EXP(ETA(1)) + THETA(6)*(WT-70)`), **mixed** carries a multiplicative *and* an additive relation on the same `CL`, which is the placement rule the block gains with the operator — `TVCL*f*EXP(ETA) + t` is neither `TVCL*f*(EXP(ETA) + t)` nor `(TVCL*EXP(ETA) + t)*f`, so NONMEM's own spelling settles it. Non-degeneracy is in the data: `WT` 45.0 .. 93.7 about a centre of 70 and `CRCL` 46.5 .. 150.0 about 100, so **both** terms take both signs and move `CL` by up to 25 % of `TVCL`; zeroing the slope makes the same comparison miss by 39 % / 43 %. `PRED` matches to **3.08e-15** / **2.65e-15** relative (print precision). **The objective is compared as a difference against each arm's `*_null.ctl` twin** (the same stream with the additive slope `0 FIX`), because ferx and NONMEM disagree by **16.02** on this dataset *with no covariate model at all* — measured, not assumed: `additive_cov_lin_null.ctl` **is** that model, and ferx holds its own value to 1e-9 across `inner_tol` 1e-10 .. 1e-14 and `inner_restarts` 0 .. 8, so it is not an inner-EBE tolerance. The offset is stable in the slope (16.0246 at 0, 16.0247 at 0.04), so the difference cancels it: ΔOFV agrees to **1.13e-4** on −4.0855 (lin) and **3.15e-4** on +1.0076 (mixed). The baseline offset itself is pre-existing and belongs to the FOCEI-vs-NONMEM work (#864), not to #1313 | `additive_cov_lin.ctl`, `additive_cov_lin_null.ctl`, `additive_cov_mixed.ctl`, `additive_cov_mixed_null.ctl` (4) | *(in `tests/additive_covariate_nonmem_anchor.rs`)* |
| **Logit-normal mu-referencing** | `FR1 = 1/(1+exp(-(LOGIT_FR1 + ETA_FR1)))` under SAEM — [#918](https://github.com/FeRx-NLME/ferx-core/issues/918) (NONMEM's explicit `MU_3 = THETA(3)`, `METHOD=SAEM`) | `logit_fraction_saem.ctl` | `logit_fraction_saem_fit.ferx` |
| **Covariate mu-referencing, additive** | `CL = (TVCL + (CRCL-90)*TH_CRCL) * exp(ETA_CL)` under SAEM — [#619](https://github.com/FeRx-NLME/ferx-core/issues/619) (NONMEM's *nonlinear* `MU_1 = LOG(THETA(1) + (CRCL-90)*THETA(2))`, `METHOD=SAEM`; data `data/covmuref_additive.csv` from `simulate_covmuref_data.py`, CRCL constant per subject) | `covmuref_additive_saem.ctl` | `covmuref_additive_saem_fit.ferx` |
| **Covariate mu-referencing, power** | `CL = TVCL * (WT/70)^TH_WT * exp(ETA_CL)` under SAEM — [#619](https://github.com/FeRx-NLME/ferx-core/issues/619) (NONMEM's linear `MU_1 = LOG(THETA(1)) + THETA(2)*LOG(WT/70)`; data `data/covmuref_power.csv`) | `covmuref_power_saem.ctl` | `covmuref_power_saem_fit.ferx` |
| **Covariate mu-referencing through an `if`/`else` local** | `if (WT > 0) { WTN = WT/70 } else { WTN = 1 }` then `CL = TVCL * WTN^TH_WT * exp(ETA_CL)` under SAEM — [#1422](https://github.com/FeRx-NLME/ferx-core/issues/1422). Same NONMEM run as the power row: every subject has `WT > 0`, so the NONMEM model is the same `MU_1 = LOG(THETA(1)) + THETA(2)*LOG(WT/70)` and the reference is `results/covmuref_power_saem.ext`; what this row checks is that ferx folds the local into the group and lands where the direct form lands | *(shares `covmuref_power_saem.ctl`)* | `covmuref_power_ifelse_saem_fit.ferx` |
| **Covariate mu-referencing, shared theta** | `CL` and `V1` of `examples/two_cpt_oral_cov.ferx` both reading `THETA_WT`, under SAEM and IMPMAP — [#1620](https://github.com/FeRx-NLME/ferx-core/issues/1620) (NONMEM 7.6.0 `METHOD=SAEM` / `METHOD=IMPMAP`, each followed by an `EONLY` IMP objective; `MU_1`, `MU_2` both linear in `THETA(6)`; data `covmuref_shared.csv` = the bundled `data/two_cpt_oral_cov.csv` with observations on `CMT=2`, checked by FOCEI: NONMEM and ferx both −1199.3264; results in `results/covmuref_shared_{saem,impmap}.{ext,nm.json}`) | `covmuref_shared_saem.ctl`, `covmuref_shared_impmap.ctl` | `covmuref_shared_saem_fit.ferx` |
| **IMPMAP with inter-occasion variability** | `method = impmap` (and `imp`) estimating a `kappa` model: joint (η, κ) importance sampling and the closed-form Ω~IOV~ M-step — [#2301](https://github.com/FeRx-NLME/ferx-core/issues/2301) (NONMEM 7.6.0 `METHOD=IMPMAP INTERACTION NITER=200 ISAMPLE=300 SEED=12345 PRINT=1`; same model, data and initial estimates as the FOCEI reference `tests/nonmem/warfarin_iov.ctl`, whose OFV 308.830 the same container reproduces; data `data/warfarin_iov.csv` = `tests/nonmem/warfarin_iov.csv`). ferx reports its last-50-iterate mean, NONMEM its last iterate, so the test compares against NONMEM's **last-50 mean** in units of NONMEM's own last-50 SD: every parameter and the IS −2LL within 0.83 SD (Ω~IOV~ 0.035446 vs 0.035404, +0.06 SD), Linux aarch64 and macOS arm64 alike. Ω~IOV~ moves 34 SDs from its 0.01 start. Results in `results/warfarin_iov_impmap.{ext,nm.json}` | `warfarin_iov_impmap.ctl` | `examples/warfarin_iov.ferx` (in `tests/warfarin_iov_impmap_nonmem.rs`) |
| **IMP with inter-occasion variability** | `method = imp` estimating a `kappa` model: the IMPMAP row's joint sampling and Ω~IOV~ M-step, plus IMP's own sample-moment proposal recentre (stacked `S − m mᵀ` capped by the block-diagonal joint prior) — [#2301](https://github.com/FeRx-NLME/ferx-core/issues/2301), review of PR #2322 (NONMEM 7.6.0 `METHOD=IMP INTERACTION NITER=200 ISAMPLE=300 PRINT=1`, same model, data and initial estimates as the IMPMAP row, run at **five seeds**, 12345 and 1001–1004, direct `nmfe76` in `nonmem:7.6.0-anchor` since `nm3` cannot run `$OMEGA … SAME`). IMP's iterates are autocorrelated, so one run's within-run SD understates how far a last-50 mean moves (σ²: 6.6e-5 within the 12345 run, 2.4e-4 across seeds); the reference is the mean of the five last-50 means, and each scale the larger of the mean within-run SD and the across-seed SD. Every parameter and the IS −2LL within 0.78 scale units (Ω~IOV~ 0.035458 vs 0.035538, −0.12), Linux aarch64 and macOS arm64 alike. Results in `results/warfarin_iov_imp.{ext,nm.json}` and `results/warfarin_iov_imp_seed100{1..4}.ext` | `warfarin_iov_imp.ctl` | `examples/warfarin_iov.ferx` (in `tests/warfarin_iov_imp_estimation_nonmem.rs`) |
| **`[parameters]` rejects what it cannot parse** | a scale tag - or any other trailing text - on a `block_omega` / `block_sigma` / `block_kappa` declaration, and a line matching no declaration form at all - [#1377](https://github.com/FeRx-NLME/ferx-core/issues/1377). **Not a fit anchor, and the only row here that is not: the object under test is a parse outcome, so there is no number to compare.** What the two streams record is that the comparator also treats these shapes as errors rather than ignoring them, which is the whole question #1377 asks - ferx used to drop both in silence and report the file VALID. Each stream is a valid warfarin `ADVAN2` `MAXEVAL=0` evaluation differing from an accepted one by exactly one token, in the same vary-one-input-at-a-time discipline as the rest of this table, so neither needs a separate baseline file: arm A appends `FOO` to the `$OMEGA BLOCK` record, arm B puts `BANANA` on a line of its own. NM-TRAN rejects both with `AN ERROR WAS FOUND IN THE CONTROL STATEMENTS.`, the offending record echoed under a caret, ` THE CHARACTERS IN ERROR ARE: FOO` / `: BANANA`, and the reason code `   20  UNKNOWN OPTION.` (nmfe exit 107); each control - the same stream with that one token deleted - is accepted with `OBJECTIVE FUNCTION VALUE: 213.51174651518426`. **Read the asymmetry before quoting this pair: it is two cases for ferx and one for NM-TRAN.** A NONMEM record runs to the next `$`, so arm B's own-line `BANANA` is parsed as one more option on the `$OMEGA` record and fails with the same error 20 as arm A's trailing `FOO`; NM-TRAN has no notion of "a line matching no declaration form" because it has no notion of a line there at all. What the pair supports is the narrower claim that **an unknown token anywhere in the `$OMEGA` region is an error** - not that the comparator separates the two halves the way ferx's line-oriented `[parameters]` does. **Provenance: measured first-hand at `9a7d79c` - `nmfe76` (`/opt/NONMEM/nm760/run/nmfe76`), `NONMEM VERSION 7.6.0 (nm760)`, docker image `nonmemdocker:V0.1` (`sha256:2ee46060f1e0`), run from `nonmem_anchor/` against `../data/warfarin.csv`.** Measured in the same session and deliberately **not** anchored here: NM-TRAN *accepts* `$OMEGA BLOCK(2) SD 0.3 0.02 0.2`, squaring the diagonal only (0.3 -> 0.09, 0.2 -> 0.04) and leaving the off-diagonal 0.02 a covariance - its `run.ext` is byte-identical to the plain `0.09 0.02 0.04` control's, and the SD/correlation row reports `OMEGA(2,1) = 3.33333E-01 = 0.02/(0.3*0.2)`, which a correlation reading would have shown as 0.02. A widening tracked as [#1387](https://github.com/FeRx-NLME/ferx-core/issues/1387), not part of this change. **A third stream, from the PR's round-3 review:** a `$THETA` bound that is present but not a number. ferx used to replace `theta TVCL(50, 0.001-10.0)`'s joined lower bound with its default and report VALID; it now reports `Bad theta lower bound`. NM-TRAN refuses the same shape: `$THETA (0.001-10.0, 0.134) FIX` is rejected (exit 107) with ` THE CHARACTERS IN ERROR ARE: 0.001-` and `   18  INCORRECTLY FORMED VALUE, OPTION, OR RESERVED WORD.`, and its one-edit control `(0.001, 0.134, 10.0) FIX` is accepted at `OBJECTIVE FUNCTION VALUE: 213.51174651518426`. A bare `-` is rejected with error 22 (`UNKNOWN SYMBOL`), and `1e` as either bound with error 18. Measured first-hand on the committed file, same image and driver. **One deliberate divergence, not NONMEM-backed:** in NM-TRAN `;` starts a comment (these streams carry `; CL V KA` and run), while `.ferx` comments are `#` and `//` only, so ferx rejects a `;` line in `[parameters]` with a message naming `#`. That follows ferx's own grammar; making `;` a comment is tracked in [#1393](https://github.com/FeRx-NLME/ferx-core/issues/1393) | `parameters_reject_trailing_token.ctl`, `parameters_reject_stray_line.ctl`, `parameters_reject_theta_bound.ctl` (3) | *(in `tests/check_command.rs` and `src/parser/model_parser_tests.rs`)* |
| **`[fit_options]` and `[error_model]` reject what they cannot parse** | a `[fit_options]` line that is not a `key = value` pair, and an `[error_model]` line matching no statement form - [#1390](https://github.com/FeRx-NLME/ferx-core/issues/1390). **Not a fit anchor, for the same reason as the `[parameters]` row above: the object under test is a parse outcome, so there is no number to compare.** Both streams are the same valid warfarin `ADVAN2` `MAXEVAL=0` evaluation, differing from the accepted control by exactly one edit. **Arm B is the one that supports the ferx rule**: `BANANA` on its own line in `$ERROR`, *beside a complete `Y = IPRED * (1 + EPS(1))`*, is rejected with `AN ERROR WAS FOUND IN THE CONTROL STATEMENTS.`, the offending line echoed under a caret, and `  202  FORTRAN SYNTAX IS INCORRECT OR INAPPROPRIATE IN THIS CONTEXT.` (nmfe exit 107). The *beside a complete statement* part is the whole point - a block with only the stray line already failed in ferx, late and unhelpfully, with "No error model found"; the defect was only visible when a valid statement was there to be fitted instead. **Arm A is a measured NEGATIVE result and must not be quoted as backing the `[fit_options]` rule**: `$ESTIMATION MAXEVAL 0` - the `=` left out - is *accepted*, exit 0, and *honoured*, NONMEM reporting `ESTIMATION STEP OMITTED:                 YES`. A NONMEM record is a token stream running to the next `$` in which whitespace and `=` are both separators, while ferx's `[fit_options]` is a line-oriented `key = value` block, so NM-TRAN simply cannot express the object; that half is anchored on ferx's own terms instead (an exact message plus a `parse_full_model` control that `method = saem` still selects SAEM). **Read the asymmetry on arm B too**: `$ERROR` is Fortran, so NM-TRAN rejects `BANANA` as a syntax error rather than as "a line matching no error-model form" - it has no notion of a declaration form there. The claim supported is the narrower one, that a stray line in the residual-error region is an error and not something to drop. The control - arm B with the `BANANA` line deleted, which is also arm A with the `=` restored - is accepted at `OBJECTIVE FUNCTION VALUE: 215.06724369784769`. As with `[parameters]`, ferx's rejection of a `;` line is a deliberate divergence and not NONMEM-backed ([#1393](https://github.com/FeRx-NLME/ferx-core/issues/1393)). **Provenance: measured first-hand on the committed files - `nmfe75` (`/opt/NONMEM/nm751/run/nmfe75`), NONMEM 7.5.1, licensed `pmx` container image `a8b78e6253e5`, 2026-09-15, run against `../data/warfarin.csv`.** | `error_model_reject_stray_line.ctl`, `fit_options_reject_missing_equals.ctl` (2) | *(in `tests/check_command.rs` and `src/parser/model_parser_tests.rs`)* |
| **Absorption parameters fixed at the dose record** | `pk one_cpt_transit` / `one_cpt_ig` with IOV on `CL` **and** on the absorption parameter (`MTT` / `MAT`), served by the ODE twin — [#1569](https://github.com/FeRx-NLME/ferx-core/issues/1569) (`ADVAN13 TOL=12`, FOCEI from the simulation truth, `FORMAT=s1PE23.16` so ferx reads the optimum, EBEs and IPRED at full precision). Each dose keeps the kernel of its own dose record: NM-TRAN zeroes an ETA-dependent variable whose `IF` fails and rejects one set in a nested `IF`, so `$PK` captures each dose's **occasion** instead and rebuilds its `MTT`/`MAT` from that occasion's ETA through Lagrange weights, and `$DES` superposes all four doses. **Non-degenerate by design**: q6h doses, occasion 2 begins at an *observation* record while dose 2 is ~85 % unabsorbed and occasion 3 at a *dose* record while dose 3 is ~15 % unabsorbed; a live κ on the kernel. `transit_iov.ctl` (IOV on `CL` only, one dose per washed-out occasion) cannot see the rule at all. Measured, ferx at NONMEM's optimum: IPRED at NONMEM's EBEs **6.0e-12 / 8.6e-12** max rel over 360 observations each, FOCEI OFV **1.0e-6 / 2.2e-6**, per-subject objective ≤ 9.0e-7. The pre-#1569 engine (kernel re-read per interval) missed by **56 % / 46 %** in IPRED and **128.6 / 7.8** OFV units. arm64 cross-checks within 1e-6 OFV of the `anchor` config | `transit_iov_mtt.ctl`, `ig_iov_mat.ctl` (2) | *(in `tests/absorption_iov_carryover_nonmem_anchor.rs`; data from `simulate_absorption_iov_carryover_data.py`)* |
| **`SS=1` resets the system at its record** | a mid-timeline `SS=1` record on analytic superposition and on an ODE absorption *forcing* — [#1576](https://github.com/FeRx-NLME/ferx-core/issues/1576) (`ADVAN2 TRANS2` and `ADVAN13 TOL=12`, `$EST MAXEVAL=0`, all `$THETA` `FIX`, `$TABLE FORMAT=s1PE23.16`). NONMEM resets the system at an `SS=1` record in **(time, row order)**: an earlier dose contributes nothing at or after it, and the `SS=1` dose's implied pulse train contributes nothing before it. `ss_reset` (ADVAN2, `CL = 2, V = 20, KA = 0.15, II = 12`) holds a later `SS=1` at 120 and at 400 (D1: the forcing leaked it backwards, up to 4.7e3×), a later non-SS dose (control), a bolus before a mid-timeline `SS=1` (D2), `SS=1` on every dose record (ID 41, the TDM idiom: analytic superposition read +91 %, D4), and a bolus row before (ID 51, wiped) / after (ID 52, superposes) a co-timed `SS=1` row — the pair that shows row order is load-bearing. `ss_reset_transit` (ADVAN13, an explicit depot→3 transit→central chain equal to ferx `transit(n=3, mtt=6)`) holds a non-SS regimen in flight at a mid-interval `SS=1` dose change. Both were checked a third way, against a Python closed form of the rule outside both engines: **2.7e-15** (ADVAN2) and **2.2e-12** (ADVAN13). ferx: analytic 2.7e-15, ODE `first_order` forcing 2.1e-9, ODE transit 9.6e-12, and the explicit-depot control 3.1e-9 (unchanged by the fix; ID 51 asserted since #1588). Out of scope and not in the data: a running infusion (#1586) and a pending lagged dose (#1587) at the record | `ss_reset.ctl`, `ss_reset_transit.ctl` (2) | *(in `tests/ss_reset_nonmem_anchor.rs`)* |
| **`SS=1` resets co-timed doses by row order, on every state engine** | a dose row before / after a co-timed `SS=1` row, and a lagged dose still pending at an `SS=1` record, on the ODE static / event-driven / single-pass-states walkers, the adaptive driver, the dual ODE walk, and the analytic superposition and event-driven walks — [#1588](https://github.com/FeRx-NLME/ferx-core/issues/1588) (`ADVAN2 TRANS2`, `$EST MAXEVAL=0`, all `$THETA` `FIX`, `$TABLE FORMAT=s1PE23.16`; run as `tie.ctl`, so the `.nm.json` echoes `$DATA tie.csv`). `CL = 2, V = 20, KA = 0.15`, `II = 12`, `AMT = 100`, `ALAG1 = 0` (`ss_reset_tie.ctl`) and `ALAG1 = 2` on depot doses only (`ss_reset_tie_lag.ctl`), 13 IDs: a bolus into central / the depot before (IDs 1, 3, 7: wiped) or after (IDs 2, 4, 8: superposes) a co-timed `SS=1` row, a later central bolus (ID 5), `SS=1` alone (ID 6), an `SS=1` dose change an hour later (ID 9) and co-timed (ID 11), a depot bolus the hour before whose lagged arrival follows the record (ID 10), a depot bolus at 8 whose lagged arrival lands **exactly on** the record (ID 12, the edge of "reached"; PR #1601 review), and an unlagged central `SS=1` row wiped by a co-timed lagged depot `SS=1` row (ID 13, the one shape where only the arrival re-equilibration gate decides). The row-order rule holds in all 26 NONMEM cells; the wiped and replaced cells (IDs 1, 3, 6, 7, 9 after 11, 10, 11, 12, 13) equal the surviving `SS=1` regimen's closed form (an independent Python pulse-train sum, outside both engines) to **8.8e-16**. Before the fix: static walker / adaptive +127 % (lag 0), and at lag 2 every state engine +125 % on the tie, including the dual walk. ferx after: ODE ≤ 2.2e-12, analytic ≤ 1.5e-15, adaptive 3.1e-4 (the driver's own floor, unattributed). IDs 2, 5, 8 at lag 2 were skipped on the non-event-driven ODE paths (−51 … −54 %) until #1275 removed their arrival overwrite; every ID is now asserted on every ODE engine. analytic at lag 2 is asserted on the depot-only IDs (its single `lagtime` would lag a central dose). Out of scope: an infusion running at the record (#1586), an EVID=3/4 reset (#1587) | `ss_reset_tie.ctl`, `ss_reset_tie_lag.ctl` (2) | *(in `tests/ss_reset_tie_nonmem_anchor.rs`)* |
| **A lagged `SS=1` dose's arrival adds only the pulse** | a dose landing between a lagged `SS=1` record and its arrival, on the ODE static walker, the adaptive driver, `ode_predictions_with_states` and `ode_dense_solve_states` (the three dense arrival sites), with the ODE event-driven walks, the dual ODE walk and the analytic engines as the twins that already flowed — [#1275](https://github.com/FeRx-NLME/ferx-core/issues/1275) (**`ADVAN13 TOL=12`**, `$EST MAXEVAL=0`, all `$THETA` `FIX`, `$TABLE FORMAT=s1PE23.16`). `CL = 2, V = 20, KA = 0.15`, `II = 12`, `AMT = 100`, `SS=1` depot dose at t = 10, `ALAG1` on the depot (`ALAG2` on central for ID 6 only) and the lag the **one** input varied: 11, 12, 13 (`ss_arrival_flow_lag{11,12,13}.ctl`). 6 IDs: a central bolus at 11 (ID 1) or 15 (ID 3) inside the window, `SS=1` alone (ID 2), a depot dose at 0 wiped by the record then as ID 1 (ID 4), and an `SS=1` depot **infusion** (`RATE = 50`, 2 h) with a central bolus at 14 (ID 5; at lags 11 and 12 the previous cycle's infusion is still running at the record), and an `SS=1` **central** dose lagged by `ALAG2` with an unlagged depot bolus at 11 whose mass reaches central — the `SS` dose's own compartment — inside the window (ID 6, PR #1607 review F2: a half-fix restoring only the dosed compartment passed IDs 1–5 and reads −23 % here). NONMEM equals an independent closed form (`ss_arrival_flow_closed_form.py`) to **≤ 7.1e-12** on every cell except ID 5 at lag 13, where NONMEM infuses the record cycle for `T_inf + (lag − II)` hours (matches that reading to 4.0e-12; the documented `lag > II` infusion divergence, skipped by name). Before the fix: the dense engines −32 % (lag 11) / −30 % (lag 12) on ID 1 and −39 % / −37 % on ID 5; lag 13 already flowed and matched — the straddle. ferx after: ODE ≤ 8.8e-12, dual ≤ 8.8e-12, analytic 5.8e-12 (ID 2; ADVAN13's own solver floor), adaptive 2.9e-4 (#1603). ADVAN13, not ADVAN2: ADVAN2 is 17 % off both at lag 13 (#1604) | `ss_arrival_flow_lag11.ctl`, `ss_arrival_flow_lag12.ctl`, `ss_arrival_flow_lag13.ctl` (3) | *(in `tests/ss_arrival_flow_nonmem_anchor.rs`)* |
| **An EVID=3/4 reset cancels a dose recorded before it, however late its lagged arrival** | a lagged bolus, a lagged infusion and a lagged `SS=1` dose (lag < `II` and lag ≥ `II`) whose record precedes an EVID=3 or EVID=4 reset but whose arrival follows it, on the ODE `predict` / with-states / dual walks, the adaptive driver, and the analytic event walk and dual — [#1587](https://github.com/FeRx-NLME/ferx-core/issues/1587) (`ADVAN2 TRANS2` and `ADVAN13 TOL=12`, `$EST MAXEVAL=0`, all `$THETA` `FIX`, additive error so a cancelled `PRED = 0` stays finite, `$TABLE FORMAT=s1PE23.16`). `CL = 2, V = 20, KA = 0.15`, `AMT = 100` into the depot, `ALAG1` from the `LAGC` column, 23 IDs: the record before / after the reset at the same arrival (IDs 2 / 3, and 5 / 6 for EVID=4), co-timed dose and reset rows in both orders at lag 2 and lag 0 (7–10, 15), an arrival landing exactly on the reset (20, 21), lagged infusions (11, 17, 18 / 19), a lagged `SS=1` dose with and without the reset (13 / 14; lag ≥ `II`: 22 / 23), and controls (4, 12, 16). NONMEM cancels every such dose: 0 after the reset on the cancelled cells. `ADVAN2` = `ADVAN13` to 2.8e-11 on every ID but 23 (lag ≥ `II`, no reset: up to 0.20 apart, #1604); the surviving cells equal an independent Python Bateman sum to 4.2e-15. Before the fix every engine kept the dose (+270 % on ID 1). ferx after: ODE ≤ 3.7e-12, analytic ≤ 2.1e-15, adaptive 2.7e-4 (its own floor). ID 23 is judged against `ADVAN13`, and the analytic dual asserts it on both sides of its arrival (#1353) | `evid_reset_lag.ctl`, `evid_reset_lag_advan13.ctl` (2) | *(in `tests/evid_reset_lag_nonmem_anchor.rs`)* |
| **An in-order EVID=3/4 reset inside a running infusion or `ADDL` train stays at its written time** | the reader leaves a reset whose `TIME` follows every earlier record where it is written, and drops the `ADDL` doses due at or after it; `t` in `[odes]` (NONMEM's `$DES` `T`) then reads the written clock — [#1609](https://github.com/FeRx-NLME/ferx-core/issues/1609) (NONMEM 7.6.0 `nm3` anchor build, `$EST MAXEVAL=0`, all `$THETA` `FIX`, `FORMAT=s1PE23.16`; `CL = 2, V = 20, KA = 0.15`, `AMT = 100` into the depot; data from `reset_window_gen.py`). 10 IDs, each multi-dose with drug in the body and a dose after the reset: an `ADDL` train running at an EVID=3 / EVID=4 reset (1, 4), the reset on an implied dose (5), a depot / central infusion running at the reset (12, 14), an `ADDL` infusion train (15), controls whose train or infusion ended before the reset (2, 13), no reset (3), and a restart (16, asserted on every `$DES` arm since #1978). `reset_window.ctl` puts `TIME` in `$PK` (reads the written clock since #1969: cannot see #1609, kept as the twin); `reset_window_des.ctl` (`ADVAN6 TOL=12`) puts `T` in `$DES`; `reset_window_focei.ctl` is the `$DES` model with `ω²_CL = 0.09`, FOCE-I `MAXEVAL=0 POSTHOC`, on `DV` simulated once by `reset_window_focei_sim.ctl` (seed 16091609; ID 16 left out), OBJ −378.07557422700853. NONMEM reads IDs 1 / 2 identically, and 12 / 13 from the reset on. Before the fix: `$DES` arm off by up to 1.4e-1 on every engine (IDs 1, 4, 5, 12, 14, 15), FOCE-I OBJ −335.6016 | `reset_window.ctl`, `reset_window_des.ctl`, `reset_window_focei.ctl`, `reset_window_focei_sim.ctl` (4) | *(in `tests/reset_window_nonmem_anchor.rs`)* |
| **An `SS=1` record cancels the `ADDL` doses still due** | every additional dose due after the `SS=1` record's `TIME`, from any dose row before it and in any compartment, is dropped by the reader; one due at that `TIME` is seen only by records listed before the `SS=1` row; the record decides, not a lagged arrival — [#3762](https://github.com/FeRx-NLME/ferx-core/issues/3762) (NONMEM 7.6.0, `$EST MAXEVAL=0`, all `$THETA` `FIX`, `FORMAT=s1PE23.16`; `CL = 5, V = 50, KA = 0.8`; data from `addl_ss1_gen.py`, whose `ARMS` lists the 26 IDs). Cases: `SS=1` inside a bolus train (1, 14) and on an additional dose (2), a dose due between the record and a lagged `SS=1` arrival (3), a dose due before the record and arriving after it (4, 5), a due time tied with the record but lagged (6), depot / central crossed (7, 8), an infusion train running or lagged at the record (9, 10, 11), two trains (12), an `SS=1` train against a second `SS=1` row with its own `ADDL` (13), a train row tied before the `SS=1` row (15), a restart after it (22), and records at the `SS=1` `TIME` on both sides of the row, on an additional dose: a bolus train (23), after an `EVID=2` (24), lagged (25), an infusion train (26). Controls: a train row tied after it (16) or later (17), an explicit dose tied before / after it (18, 19) or in flight (20), and no `SS=1` row (21). `addl_ss1.ctl` is `ADVAN2`, `addl_ss1_des.ctl` `ADVAN13 TOL=12`; they agree to 8e-11 | `addl_ss1.ctl`, `addl_ss1_des.ctl` (2) | *(in `tests/addl_ss1_nonmem_anchor.rs`)* |
| **An EVID=3/4 reset at the same `TIME` as the record before it stays at that time, after the tied records** | the reader runs a reset tied with the latest earlier record 1e-10 h after it (`RESET_TIE_GAP`) instead of moving it past the latest event, so it still cuts a running infusion or `ADDL` train; `t` in `[odes]` (NONMEM's `$DES` `T`) then reads the written clock, and `simulate_adaptive` runs a decision at the reset's `TIME` after it — [#3470](https://github.com/FeRx-NLME/ferx-core/issues/3470) (NONMEM 7.6.0 `nm3` anchor build, `$EST MAXEVAL=0`, all `$THETA` `FIX`, `FORMAT=s1PE23.16`; `CL = 2, V = 20, KA = 0.15`, `AMT = 100` into the depot unless noted; data from `reset_tie_gen.py`, rows in file order). 17 IDs, each multi-dose with drug in the body at the reset and a dose after it: the issue's `ADDL` train with an observation then `EVID=3` at 18 (1) and `EVID=4` (2), the in-order control (3), no reset (4), a reset tied with a dose record (5), with an observation on an implied dose (6, 13 / control 14), inside a depot / central infusion (7, 8) and an infusion train (9), rows and a dose after the reset at the same `TIME` (10, 11), dose then observation then reset (15), the same at `TIME` 1 below the 1e-15 break dedup (16, 17), and a restart then a tie (12, asserted on every `$DES` arm since #1978). `reset_tie.ctl` puts `TIME` in `$PK` (reads the written clock since #1969: cannot see #3470, kept as the twin); `reset_tie_des.ctl` (`ADVAN6 TOL=12`) puts `T` in `$DES`; `reset_tie_focei.ctl` is the `$DES` model with `ω²_CL = 0.09`, FOCE-I `MAXEVAL=0 POSTHOC`, on `DV` simulated once by `reset_tie_focei_sim.ctl` (seed 34703470; ID 12 left out), OBJ −707.22810443627009. NONMEM reads IDs 1, 5, 7, 8 and 10 identically to ID 3 after the reset. Before the fix: `$DES` arm off by up to 1.2e-1 (`\|Δ\|/(1+\|PRED\|)`) on the ODE predict, dual and adaptive engines, FOCE-I OBJ −646.39; a 1-ULP gap instead of 1e-10 h put the ODE dual walk and the adaptive driver off by up to 4.75 (IDs 6, 13, 15, 17) and the FOCE-I OBJ at −705.30. ferx after: analytic value and dual 3.2e-14, ODE predict 2.7e-12, ODE dual and adaptive 2.7e-12, FOCE-I \|ΔOBJ\| 2.0e-7 | `reset_tie.ctl`, `reset_tie_des.ctl`, `reset_tie_focei.ctl`, `reset_tie_focei_sim.ctl` (4) | *(in `tests/reset_tie_nonmem_anchor.rs`)* |
| **An `SS=1` record stops every infusion and zero-order window recorded before it** | an infusion or `zero_order(...)` window whose dose record precedes a mid-timeline `SS=1` record — running across it, co-timed in an earlier row, behind a lag, or the #1121 tail of an earlier `SS=1` infusion — on the ODE `predict` (dense and event-driven) / with-states / dual walks, the adaptive driver, the EKF, and the analytic superposition, event walk and dual — [#1586](https://github.com/FeRx-NLME/ferx-core/issues/1586) (`ADVAN2 TRANS2` and `ADVAN13 TOL=12`, `$EST MAXEVAL=0`, all `$THETA` `FIX`, additive error, `$TABLE FORMAT=s1PE23.16`; run as `ss_inf.ctl` on `d.csv`, so the `.nm.json` echoes those names). `CL = 2, V = 20, KA = 0.15`, the `SS=1` record q12h `AMT = 100` into the depot at 10 h unless noted, `ALAG2` from the `LAG2` column, `D1 = 8` for the `RATE = -2` zero-order rows. 18 cells, each twice (IDs + 100 add a leading EVID=3 at 0 to route the event-driven walkers): a depot / central infusion running across the record (2 / 3), an infusion row before / after a co-timed `SS=1` row (4 / 5, depot 6), controls ending before / starting after (7 / 8), a second `SS=1` record stopping an infusion started after the first (9), an earlier infusion and an `SS=1` **infusion** at the record (10), a lagged central infusion cancelled / stopped (12 / 13), the #1121 residual of a lagged `SS=1` infusion with / without a later `SS=1` record (14 / 15), and a zero-order window running across (20), ending before (21), and before / after a co-timed `SS=1` row (22 / 23). Non-degenerate: every stop lands on residual drug from a multi-dose `SS=1` regimen, ID 9 has two records, and the three straddle pairs (4/5, 14/15, 22/23) are asserted apart on NONMEM's own table. `ADVAN2` equals a pure-Python closed form of the rule (exact two-state propagation, 800-cycle `SS` run-in, outside both engines) to **4.4e-15** on all 36 IDs; `ADVAN13` agrees with it to 3.2e-11. Before the fix every state engine kept the window running (+14 % to +175 %), and on analytic models the dual walk did too (43–93 %) while the value was exact. ferx after (`\|Δ\|/(1+\|PRED\|)`): ODE predict / with-states / dual / EKF ≤ 2.6e-12, analytic value and dual ≤ 9.8e-16, adaptive 3.1e-4 (its own floor, #1603). The analytic legs run the lag-0 infusion IDs (its single `lagtime` slot would lag the depot `SS=1` dose), the EKF the lag-0 infusion IDs without the EVID=3 twin (it has no reset, lag or forcing support), and the zero-order IDs run ferx `zero_order(dur = 8)` from `ss_infusion_stop_zo.csv` | `ss_infusion_stop.ctl`, `ss_infusion_stop_advan13.ctl` (2) | *(in `tests/ss_infusion_stop_nonmem_anchor.rs`)* |
| **ODE model past 12 individual parameters** | a sequential PK/PD `[odes]` model with 14 individual parameters on 4 θ + 3 η — [#1661](https://github.com/FeRx-NLME/ferx-core/issues/1661). The parameters are 2-cpt PK copied from data columns, a 4-transit myelosuppression chain, and `F3..F7 = BAS` baseline doses. Before #1661 the static ODE walk's 12-parameter cap declined the whole model, so it ran on finite differences. **The data is NONMEM's own `$SIMULATION`** (`wide_ode_myelo_sim.ctl`, seed 1661, on the stdlib-seeded design `wide_ode_myelo_template.csv`), and the fit is `ADVAN13 TOL=10` FOCEI with `INTERACTION` from off-truth starts. NONMEM stops at `ERROR=134` with `#OBJV = 95.685257`; its `$COV MATRIX=R` step aborts (R non-PSD), so SEs are not anchored. ferx at NONMEM's estimates: OFV gap 1.9e-5, worst EBE gap 1.7e-6 against `.phi`. ferx's free fit: OFV 95.685274, θ within 1.3e-5 relative, ω² within 5.6e-4. It takes 7.6 s on the analytic route, and 92 s with `gradient = fd`. **Provenance: NONMEM 7.5.1 (`/opt/NONMEM/nm751/util/nmfe75`), `pharma_ai_r:issue-230` image, 2026-10-04.** | `wide_ode_myelo_sim.ctl`, `wide_ode_myelo.ctl` (2) | `wide_ode_myelo_fit.ferx` *(tests in `tests/wide_ode_nonmem_anchor.rs`)* |
| **FOCE (no interaction) sdtab CWRES** | the post-fit residual pass of a `method = foce` fit — [#1710](https://github.com/FeRx-NLME/ferx-core/issues/1710) (`ADVAN2 TRANS2`, `$EST METHOD=1` *without* `INTER`, `POSTHOC`, `FORMAT=s1PE23.16`; `$TABLE ID TIME EVID CWRES PRED FORMAT=s1PE23.16`). `examples/warfarin.ferx` on `data/warfarin.csv` (10 subjects, 110 observations). A real estimation from the model file's starts, not `MAXEVAL=0`, because nm3 cannot baseline an evaluation-only run; ferx is then evaluated at NONMEM's estimates with `outer_maxiter = 0`, so both engines score one point. `MINIMIZATION SUCCESSFUL` with `PROBLEMS OCCURRED` (3.2 significant digits, NSIG=3), `#OBJV = −280.35950111582304`; arm64 and arm64-nofma agree to 2e-9. ferx at that point: OFV −280.3639550 (\|Δ\| 4.5e-3), θ-only PRED to 4e-16 relative, worst CWRES \|Δ\| **6.06e-3** — against **0.679** before #1710, when the residual pass scored the FOCEI marginal because `method = foce` left `interaction` at its `true` default. It is also the **low-σ anchor of #1722** (the FOCE EBE search's residual variance): the 4.5e-3 OFV and 6.06e-3 CWRES gaps above were that convention, not optimizer noise — since #1722 ferx gives OFV −280.3595011188 (\|Δ\| **3.0e-9**) and worst CWRES \|Δ\| **3.9e-9** (macOS arm64), and the test bounds are 1e-7. **Provenance: NONMEM 7.6.0, `nm3` anchor build (`nonmem:7.6.0-anchor`), 2026-10-06.** | `warfarin_foce_cwres.ctl` | `examples/warfarin.ferx` *(tests in `tests/warfarin_foce_cwres_nonmem_anchor.rs`)* |
| **FOCE (no interaction) EBE search, residual variance at f(η=0)** | non-interaction FOCE holds the inner objective's residual variance at the population prediction (`R⁰`, NONMEM `METHOD=1` without `INTER`) — [#1722](https://github.com/FeRx-NLME/ferx-core/issues/1722), #319 Part 1 (`ADVAN2 TRANS2`, `$EST METHOD=1 POSTHOC`, no `INTER`; `$TABLE ID TIME CWRES ETA1 ETA2 ETA3`). `foce_ebe_freeze_noiov_fit.ferx` (warfarin_iov without the κ) on `data/warfarin_iov.csv` (10 subjects, 220 observations), proportional error at σ ≈ 21%. A real estimation from the model file's starts; ferx is evaluated at NONMEM's estimates with `outer_maxiter = 0`. `MINIMIZATION SUCCESSFUL`, `#OBJV = 390.91305651859278`; anchor, arm64 and arm64-nofma agree to 1e-8. ferx at that point (Linux aarch64 = macOS arm64 in every printed digit): OFV 390.913056532 (\|Δ\| **1.4e-8**), η̂ vs `.phi` 6.2e-7, per-subject OBJ 2.4e-5, CWRES 3.1e-6 — against OFV **390.173257** (Δ −0.740) before #1722, when the EBE search scored the variance at f(η̂). A free FOCE fit from the model file's starts now reaches **390.9131** (it stalled at 392.06 until the inner seed's fused first gradient was made frozen too). An independent Python reimplementation (exact 1-cpt oral, scipy BFGS mode, FD `H`) gives 390.913057 with the variance frozen and 390.173258 without. **Provenance: NONMEM 7.6.0, `nm3` anchor build (`nonmem:7.6.0-anchor`), 2026-10-06.** | `foce_ebe_freeze_noiov.ctl` | `foce_ebe_freeze_noiov_fit.ferx` *(tests in `tests/foce_ebe_variance_nonmem_anchor.rs`)* |
| **FOCE + IOV EBE search, residual variance at f(η=0, κ=0)** | the IOV twin of the row above — [#1722](https://github.com/FeRx-NLME/ferx-core/issues/1722) (`$OMEGA BLOCK(1)` κ with `SAME` per occasion, `$EST METHOD=1`, no `INTER`). `examples/warfarin_iov.ferx` on `data/warfarin_iov.csv`, σ ≈ 19%. Not degenerate on a dose's incoming side: occasion 2's dose lands on residual drug. `MINIMIZATION SUCCESSFUL` with `PROBLEMS OCCURRED`, `#OBJV = 205.09053792965955`; arm64 and arm64-nofma agree to 2e-6. ferx at NONMEM's estimates (Linux aarch64 = macOS arm64 in every printed digit): OFV 205.090538163 (\|Δ\| **2.3e-7**), η̂ 4.9e-6 and κ̂ 4.9e-7 vs `.phi`, per-subject OBJ 7.3e-5 — against **203.806423** (Δ −1.284) before #1722, with subject 10's ETA_KA at −0.542 against NONMEM's −1.272. Python: 205.090543 frozen, 203.806424 not. **Provenance: NONMEM 7.6.0, `nm3` anchor build, the #1710 warfarin_iov FOCE run (2026-10-06).** | `foce_ebe_freeze_iov.ctl` | `examples/warfarin_iov.ferx` *(tests in `tests/foce_ebe_variance_nonmem_anchor.rs`)* |
| **A pk-only row runs under its own occasion** | on IOV data, an `EVID=2` row (or its `EVID=0, MDV=1` spelling) runs `$PK` under its own `OCC`, and under the end-of-interval rule that occasion's κ governs the interval ending at the row — [#1876](https://github.com/FeRx-NLME/ferx-core/issues/1876) (`ADVAN2 TRANS2`, `$EST METHOD=1` with and without `INTER`, `MAXEVAL=0`, at `warfarin_iov`'s initial estimates). **A** is `data/warfarin_iov.csv`; **E** adds an `EVID=2` row at TIME 30 / OCC 1 and at 150 / OCC 2 on every subject; **X** adds one at TIME 110 / **OCC 2** between two OCC-1 records, the case that tells the row's own label from a neighbour lookup; **XM** is X with the row written as `EVID=0, MDV=1`. NONMEM gives XM the same OBJ as X to every digit, so XM has no `.ext` of its own and is tested against X's. Each run has wrong-convention twins: `_k0` (`IF(EVID.EQ.2) KAPPA = 0`, the κ = 0 convention ferx had before #1876) and, on X, `_prev` (`KAPPA = ETA(4)`, the previous record's occasion, which equals A to 4e-11). NONMEM OBJ, FOCE / FOCEI: E 332.26485166 / 340.50988983, X 333.38539700 / 341.52149272. The nearest wrong convention is 0.788 away (X_k0, FOCEI). ferx, analytical and `[odes]`, on dual inner gradients, Linux x86_64: worst \|ΔOFV\| **5.0e-8**, bound 1e-6. Under that convention (PR #1875 at `e1249c08`), ferx equalled `_k0` to every printed digit. **Provenance: NONMEM 7.6.0, `nonmem:7.6.0-anchor`, run by @TeunP on PR #1875, 2026-10-10.** | `iov_pk_only_{foce,focei}_{A,E,E_k0,X,X_k0,X_prev}.ctl` (12) | `iov_pk_only_{an,ode}_{foce,focei}.ferx` *(tests in `tests/iov_pk_only_nonmem_anchor.rs`)* |
| **An occasion only a pk-only row carries gets its own κ** | the row above, labelled with an occasion that no dose or scored observation of the subject carries: NONMEM gives that occasion an `ETA` of its own; ferx before this change gave it no κ, so the row ran under κ = 0. **X3** is X with the TIME 110 row labelled **OCC 3**, and the streams add `IF(OCC.EQ.3) KAPPA = ETA(6)` and a third `$OMEGA BLOCK(1) SAME`; **XM3** is X3 with the row as `EVID=0, MDV=1` (equal OBJ, to every digit); **AT** is A plus one `EVID=2` row per subject 24 h after its last record, under OCC 3, so ETA(6) is uninformed and the OBJ equals A's (to every digit in NONMEM): the degenerate oracle for the extra κ. The wrong-convention twin `X3_k0` is X's two-ETA stream on X3 data, i.e. κ = 0 at the row; it reproduces X_k0 to 1.1e-8, as it must. NONMEM OBJ, FOCE / FOCEI: X3 332.40613584 / 340.82908578, AT 332.26485164 / 340.50988980. X3 sits 0.119 / 0.095 from X3_k0, 0.141 / 0.319 from A, 0.979 / 0.692 from X. ferx on Linux x86_64, both engines: worst \|ΔOFV\| 4.04e-8 on these (`ode_focei` on AT). Generated by `make_iov_pk_only_slot_fixtures.py`. **Provenance: NONMEM 7.5.1 under PsN `execute`, 2026-10-12; the same run reproduced TeunP's 7.6.0 A and X OBJs to 3.3e-8.** | `iov_pk_only_{foce,focei}_{X3,XM3,X3_k0,AT}.ctl` (8) | `iov_pk_only_{an,ode}_{foce,focei}.ferx` *(same test)* |
| **A pk-only record starts the clock, and a tie follows file order** | an `EVID=2` or `EVID=0, MDV=1` row is a record. At `TIME 0` it starts the subject's clock, as NONMEM's first record of any type does ([#1809](https://github.com/FeRx-NLME/ferx-core/issues/1809)). In a co-timed tie, the first record in file order governs the interval ending at the tie ([#1810](https://github.com/FeRx-NLME/ferx-core/issues/1810)). The comparison is `PRED` at η = 0 (`METHOD=0 MAXEVAL=0`). `evid2_clock` (`ADVAN13 TOL=9`): an `[odes]` model whose state moves on its own (`PLB·exp(−TF·T)` in `$DES`), on constant- and varying-covariate subjects and on one with a later bolus. `tied_evid2` / `tied_evid2_advan1`: #1810's seven tie cases on `ADVAN13` and on `ADVAN1`. ferx `predict()` against the `.tab`'s `PRED` (11 significant figures), Linux x86_64: worst **2.8e-9** / **0** / **4.7e-11**, bound 1e-7. On the merge-base `9a12c915`, before both fixes, the worst errors were **3.90 / 4.00 / 2.47**. **Provenance: NONMEM 7.6.0, `nonmem:7.6.0-anchor`, run by @TeunP on PR #1875, 2026-10-10; each `.ctl` equals its `.nm.json` echo.** | `evid2_clock.ctl`, `tied_evid2.ctl`, `tied_evid2_advan1.ctl` | `evid2_clock_fit.ferx`, `tied_evid2_fit.ferx`, `tied_evid2_advan1_fit.ferx` *(tests in `tests/record_clock_nonmem_anchor.rs`)* |
| **An `ADDL`-implied dose runs under the record that ends its interval** | NONMEM does not run `$PK` at a dose implied by `ADDL`. The advance across it uses the next record at or after it in (`TIME`, file order), and its mass lands before a co-timed observation ([#1909](https://github.com/FeRx-NLME/ferx-core/issues/1909)). ferx gave an implied dose its parent row's covariates. `ADVAN1 TRANS2` with `CL = TVCL·X`, X stepping from 1 to 2 after the dose row, 100 every 12 h with `ADDL=3`, so every implied dose lands on residual drug. Fourteen subjects. IDs 1–9: an `EVID=2` row, an `EVID=0, MDV=1` row, an observation, or nothing at the first implied dose's `TIME 12`; constant X (the control); explicit doses with an `EVID=2` row tied at 12, in both file orders; an `ADDL` infusion; and an `EVID=2` row at 24 with nothing at 12. IDs 10–14 give the record at the implied dose's time a different X from the record after it, so each rule of the selection shows in `PRED`: a co-timed record governs (10), co-timed records resolve by file order in both orders (11, 12), and an explicit dose governs, after the implied one (13) or tied with it (14). `PRED` at η = 0 (`METHOD=0 MAXEVAL=0`, `.tab` to 17 significant figures), on the analytic twin and on an `[odes]` twin at `ode_reltol = ode_abstol = 1e-12`. Linux x86_64 (at `5998edf2`) and macOS arm64 alike: worst **3.6e-15** / **7.1e-15**, bound 1e-7. Before the fix, the worst error was **2.34** (30 %, ID 9 at `TIME 30`); taking the first record strictly *after* the dose instead is **0.55** off (ID 10 at `TIME 18`). A closed form outside both engines (a sum of exponentials over the records) reproduces the `.tab` under this rule and pre-fix ferx under the parent-row rule. **Provenance: NONMEM 7.5.1, run by @carldelfin for #1909, 2026-10-22; the `.ctl` equals the `.nm.json` echo up to layout.** | `addl_tie.ctl` | `addl_tie_fit.ferx`, `addl_tie_ode_fit.ferx` *(test in `tests/record_clock_nonmem_anchor.rs`)* |
| **An `ADDL`-implied dose takes `F` and `TIME` from the record that ends its interval, and its lag from its parent row** | which of an implied dose's attributes follow the governing record ([#1909](https://github.com/FeRx-NLME/ferx-core/issues/1909)). `ADVAN2 TRANS2`, `CL = 0.5, V = 10, KA = 1`, 100 into the depot q12h, on one dataset (`addl_dose.csv`) of four subjects with X stepping 1 → 2 → 4 after the dose row: the implied dose at 12 falls between records (ID 1), ties with an `EVID=2` row (2) or with an observation (3), and ID 4 holds X constant (the control). One input varies per control stream: `F1 = 1/X` (`addl_f`), `ALAG1 = 0.25·X` (`addl_lag`), and `F1 = 0.5` from `TIME 13` (`addl_ftime`). NONMEM takes `F1` and the `TIME` its `$PK` sees from the governing record and `ALAG1` from the parent row. `PRED` at η = 0 (`METHOD=0 MAXEVAL=0`, `.tab` to 17 significant figures), analytic and `[odes]` twins. Linux x86_64 (at `5998edf2`) and macOS arm64 alike: worst **1.1e-14**, bound 1e-7. Under the parent-row rule ferx was off by **11.8** (`addl_f`) and **4.05** (`addl_ftime`); under a governing-record lag it is off by **1.67** on `addl_lag` (13 %, ID 1 at `TIME 14`). A third `addl_lag` twin, `addl_lag_route` ([#2367](https://github.com/FeRx-NLME/ferx-core/issues/2367)), writes `ALAG1` as a route's own lag, `first_order(ka=KA, lag=0.25·X)` on a dose into central. A first-order route lagged by L is a depot dosed with `ALAG = L`, so the twin is compared against the same `.tab`. It integrates the absorbed input as a forcing, so its own RK error is larger. macOS arm64: worst **9.6e-10** at `ode_reltol = 1e-12`, scaling with the tolerance, bound 1e-8. Reading the route lag at the governing record is off by **1.67** at the same row. **Provenance: NONMEM 7.5.1, run by @carldelfin for #1909, 2026-10-22.** | `addl_f.ctl`, `addl_lag.ctl`, `addl_ftime.ctl` (3) | `addl_{f,lag,ftime}_fit.ferx`, `addl_{f,lag,ftime}_ode_fit.ferx`, `addl_lag_route_fit.ferx` *(test in `tests/record_clock_nonmem_anchor.rs`)* |
| **An `ADDL`-implied dose reads its lag at its parent row's `TIME`, and an implied infusion its `D1` from the record that ends its interval** | the `TIME` an implied dose's `$PK` sees, per attribute, and where a modelled duration comes from ([#1909](https://github.com/FeRx-NLME/ferx-core/issues/1909)). `addl_lagt`: `ADVAN2 TRANS2` on `addl_dose.csv` (the row above's data) with `ALAG1 = 0.25 + 0.05·TIME`. `addl_dx` / `addl_dt`: `ADVAN1 TRANS2`, `CL = 0.5, V = 10`, 100 q12h with `ADDL=2` on `addl_inf.csv`, `D1 = X` / `D1 = 0.5 + 0.1·TIME`, with X stepping after the dose row. IDs 1, 2 and 5 code `RATE=-2`: the implied dose falls between records (1), ties with `EVID=2` rows at 12 and 24 (2), or sees a constant X (5, the control). NONMEM reads `ALAG1` at the parent row's `TIME` and `D1` from the governing record, X and `TIME` alike. `PRED` at η = 0 (`METHOD=0 MAXEVAL=0`, `.tab` to 17 significant figures), analytic and `[odes]` twins. macOS arm64: worst **3.2e-14**, bound 1e-7. A closed form outside both engines reproduces each `.tab` to rounding under this rule. Reading the lag at the governing `TIME` instead is **3.78** off (35 %, ID 2 at `TIME 13`); a parent-row `D1` is **6.50** (`addl_dx`) and **6.97** (`addl_dt`) off, and `D1` at the implied dose's own `TIME` **0.53** (`addl_dt`, ID 1 at `TIME 27`). IDs 3, 4 and 6 code `RATE=-1` and are not compared: NONMEM re-reads `R1` on every advance, so a modelled-rate infusion's rate follows the record ending each advance, implied dose or not. ferx fixes the rate at the dose and is up to 11 % off there, a separate, pre-existing defect ([#2332](https://github.com/FeRx-NLME/ferx-core/issues/2332)). `addl_ft2` (`F1 = 1/(1 + 0.05·TIME)`) was run in the same batch and confirms `addl_ftime`'s governing `TIME` for `F`; it is not committed. **Provenance: NONMEM 7.5.1, run by @carldelfin for #1909, 2026-10-23; each `.ctl` equals its `.nm.json` echo up to layout.** | `addl_lagt.ctl`, `addl_dx.ctl`, `addl_dt.ctl` (3) | `addl_{lagt,dx,dt}_fit.ferx`, `addl_{lagt,dx,dt}_ode_fit.ferx` *(test in `tests/record_clock_nonmem_anchor.rs`)* |
| **An endpoint row, or a row skipped for its missing DV, governs an `ADDL`-implied dose** | such a row is a record of the PK model, as `addl_tie`'s rows are ([#2368](https://github.com/FeRx-NLME/ferx-core/issues/2368)). The `addl_tie` model with a binary endpoint on CMT 3, in seven cases (listed in the `.ctl`); NONMEM reads those rows as `MDV=1` records. `PRED` at η = 0 (`.tab` to 17 significant figures), analytic and `[odes]` twins, macOS arm64: exact over the 28 scored observations. With those rows not records, a closed form is up to **2.03** off. **Provenance: NONMEM 7.5.1, run by @carldelfin for #2368, 2026-11-14.** | `addl_endpoint.ctl` | `addl_endpoint_fit.ferx`, `addl_endpoint_ode_fit.ferx` *(test in `tests/record_clock_nonmem_anchor.rs`)* |
| **An `ADDL`-implied dose at a trough listed before an explicit dose** | an observation listed before an explicit dose at an implied dose's `TIME` sees the implied dose and not the explicit one ([#2369](https://github.com/FeRx-NLME/ferx-core/issues/2369), folded into #2568's reader pass). The `addl_tie` model, `ADDL=1` from 0, nine cases (listed in the `.ctl`): the observation then the explicit dose at 12, the mirror, observations on both sides of the explicit dose, the first case in a second period opened by `EVID=4` with `TIME` restarting at 0, X changing at the tie, the first case at `II = 6` (below `TIME 8`, where two events one ULP apart merge in the `[odes]` walks; moving the implied dose one ULP down left the `[odes]` twin 10.0 off there), and an `EVID=2` row at the tie listed first (X from it, then X from the observation) and between the observation and the dose. `PRED` at η = 0 (`.tab` to 17 significant figures), analytic and `[odes]` twins, macOS arm64: worst **7.2e-11** on both twins over the 29 scored observations (the records before the explicit dose move down `RESET_TIE_GAP`, 1e-10), bound 2e-10. On `main` ferx gave the observation both doses: **10.0** off at `TIME 12`. **Provenance: NONMEM 7.5.1, IDs 1–5, run by @carldelfin for #2369 (PR #3453), 2026-12-06; all nine IDs rerun on NONMEM 7.6.0, `nonmem:7.6.0-anchor`, by @TeunP, 2026-12-11, IDs 1–5 bit-identical.** | `addl_trough.ctl` | `addl_trough_fit.ferx`, `addl_trough_ode_fit.ferx` *(test in `tests/record_clock_nonmem_anchor.rs`)* |
| **Two observations the reader splits one ULP apart are both predicted** | when an `EVID=2` row or a dose follows the first observation of a tie, the reader moves that observation one ULP below the tie (#614, #1810). The ODE engines used to dedup their `saveat` at `1e-15`, which merges the pair at any `TIME ≤ 8`, so the second observation kept a `NaN` prediction and the objective was `NaN` ([#2010](https://github.com/FeRx-NLME/ferx-core/issues/2010)). Five subjects, one per tie shape at `TIME 4`: obs/`EVID=2`/obs, obs/obs/`EVID=2`, obs/obs, obs/lagged dose/obs, obs/obs/lagged dose; the test asserts which of them the reader splits. `ADVAN1 TRANS2` with `ALAG1`, `METHOD=1 MAXEVAL=0 POSTHOC`, against an `[odes]` twin at `maxiter = 0`. Linux aarch64 and macOS arm64, the same in every printed digit: \|ΔOFV\| **1.1e-8** (bound 1e-6), worst \|ΔPRED\| **9.7e-11** (1e-8), \|Δη\| **4.0e-8** (5e-7), \|ΔIPRED\| **1.9e-7** (2e-6). Before the fix, the objective and three `PRED`s were `NaN`. **Provenance: NONMEM 7.6.0, `nonmem:7.6.0-anchor`, run by @TeunP on PR #2011, 2026-10-15; the `.ctl` equals the `.nm.json` echo. NONMEM 7.5.1 (run by @carldelfin) gave the same `.tab` byte for byte and an OBJ 4.4e-15 away.** | `tied_obs_split.ctl` | `tied_obs_split_fit.ferx` *(test in `tests/tied_obs_split_nonmem_anchor.rs`)* |
| **`init()` is seeded from the first record in file order** | a covariate-dependent `init(state) = expr` reads the `$PK` of the subject's first record **in file order, of any kind** (observation, `EVID=2`, dose) — [#2121](https://github.com/FeRx-NLME/ferx-core/issues/2121) (`ADVAN13 TOL=9`, `A_0(1) = 10·WT`, CL/V fixed, so `IPRED(0)` reads the seed: 14 for WT = 70, 28 for 140). `init_seed_tie`: 14 subjects, obs/obs, `EVID=2`/obs and dose/obs tied at the first instant in both file orders, a dose with no tie, TV covariates later and co-timed resets; `init_seed_tie_cells`: an `EVID=3` row and an `SS=1` dose at the first instant, and the dose/`EVID=2` pair in both orders (IDs 19, 20), so every pair of the three record kinds is anchored in both orders (ID 15, an observation before a co-timed `SS=1` dose, reads the seed 28 since #2567: #2126). `init_seed_tie_ofv_{a,b}`: 20 subjects with an `EVID=2` row then an observation at `TIME 0`, η on the seed, `METHOD=1 INTER MAXEVAL=0 POSTHOC`; arm b (both rows the observation's WT) is the control. ferx `predict()`, the dual walk and the no-op adaptive driver against the `.tab`'s `IPRED`, and `fit()` at `maxiter = 0` against `#OBJV` (172.84328734 / 222.41002725). Worst `IPRED` error **2.6e-8** on all three engines and 8.2e-9 on the cells (bound 1e-6), OFV **1.1e-6 / 1.4e-6** (bound 1e-5), Linux aarch64 (the same digits on macOS arm64). On the merge-base `925f3b02`: `predict` 28 on ID 3 (NONMEM 14), adaptive 28 / 30 / 27.1 on IDs 3 / 5 / 7 (verify passing), OFV 222.41 on arm a. **Provenance: NONMEM 7.6.0, `nonmem:7.6.0-anchor`, run by @TeunP for #2121, 2026-10-18; each `.ctl` equals its `.nm.json` echo.** | `init_seed_tie.ctl`, `init_seed_tie_cells.ctl`, `init_seed_tie_ofv_a.ctl`, `init_seed_tie_ofv_b.ctl` | `init_seed_tie_fit.ferx`, `init_seed_tie_ofv_fit.ferx` *(tests in `tests/init_seed_tie_nonmem_anchor.rs`)* |
| **A leading endpoint row starts the integration clock** | a count row (`[count_model]`) ahead of every other record of a subject that has other records is a record, so the `[odes]` system starts at it, as NONMEM starts at its first record of any kind — [#3095](https://github.com/FeRx-NLME/ferx-core/issues/3095) (`ADVAN13 TOL=10`, `MAXEVAL=0`, all `$THETA` `FIX`; a turnover state seeded at `A_0(2) = 20`, off its equilibrium 10, and a dose at `TIME 2`). NONMEM reads `endpoint_lead_clock_nm.csv`, the ferx file with each count row as `EVID=2`. 5 subjects: count row at 0 (ID 1), at 1 (ID 2), two leading count rows (ID 5); controls with an `EVID=2` row at 0 (ID 3) and the count row after the dose (ID 4). NONMEM `IPRED(4)`: 4.33997 / 4.49666 / 4.66981 for a clock started at 0 / 1 / 2. ferx `predict()` worst \|ΔIPRED\| **9.1e-10** (bound 1e-8), macOS arm64; before the fix IDs 1, 2, 5 read 4.66981. **Provenance: NONMEM 7.6.0 (`nmfe76`), `pharma_ai_r:issue-230` image, 2026-11-30.** | `endpoint_lead_clock.ctl` | `endpoint_lead_clock.ferx` *(in `tests/endpoint_lead_clock_nonmem_anchor.rs`)* |
| **An observation listed before a co-timed dose or `EVID=2` row reads pre-dose, at every instant** | the reader moves such an observation one ULP below the tie, and a dose matches a break symmetrically within 1e-12, so wherever the observation's time is a break of its own (the subject's first record time, its last observation, every observation on the adaptive time-varying path) the dose was applied first — [#2124](https://github.com/FeRx-NLME/ferx-core/issues/2124), [#2123](https://github.com/FeRx-NLME/ferx-core/issues/2123) (`init_seed_tie`'s model, `A_0(1) = 10·WT`, CL/V fixed, so every `IPRED` is a closed form). 15 subjects in tied pairs, both file orders: first instant at 0 and at 10, later doses at 4 / 8.2 / 24, the last observation at 6 and 20, `EVID=2` at 4, and a time-varying subject at 4. NONMEM reads every observation-first cell pre-dose (ID 8: 14, ID 10: 8.7810, ID 12: 2.1654, ID 14: 10.7251); worst NONMEM vs closed form **2.6e-8** (bound 1e-7). The engines (`predict()`, the dual walk, the state pass, the no-op adaptive driver) are judged against the closed forms on the same file. On `65e9d6f8`: ID 8 16, ID 10 10.781, ID 12 4.165 (`predict`, dual), ID 14 12.725 (adaptive), ID 7 refused. **Provenance: NONMEM 7.6.0, `nonmem:7.6.0-anchor`, run by @TeunP for #2485, 2026-10-31; the `.ctl` equals its `.nm.json` echo.** | `trough_tie.ctl` | `nonmem_anchor/trough_tie.csv` (read by both); `init_seed_tie_analytic_fit.ferx`, the closed-form `[initial_conditions]` twin, laid down at the first record ([#3142](https://github.com/FeRx-NLME/ferx-core/issues/3142); IDs 8 / 9 start at `TIME 10`, worst 1.8e-15 vs the closed forms, 5.15 against 14 before the fix) *(tests in `tests/trough_tie.rs`)* |
| **A trough listed before a co-timed dose reads pre-dose when an infusion end or a lag arrival lands one ULP below the dose** | `5.1 + 2.96` is `8.06` one ULP down, which is where the reader moves the trough; a dose at `8.06` fired at that derived break, so the trough read post-dose — [#2534](https://github.com/FeRx-NLME/ferx-core/issues/2534) (`ADVAN13 TOL=9`, depot + central, K = 0.1, KA = 1, `ALAG1 = 2.96`, every `$THETA` `FIX`, `METHOD=1 INTER MAXEVAL=0`). 4 subjects in tied pairs, both file orders: an infusion of 2.96 at `RATE` 1 from 5.1 (IDs 1 / 2) and a depot dose at 5.1 under the lag (IDs 3 / 4), each with an IV 100 at 0 and at 8.06. NONMEM reads ID 1 **47.2262** and ID 3 **44.6641**; worst NONMEM vs closed form **9.5e-8**, `#OBJV` 821.99393. On `8391287e` ID 3 read 144.664 on `predict()` and the state pass (the dual walk 44.664), and `fit()` at `maxiter = 0` 827.394; now `predict()`, the dual walk and the state pass match the closed forms to 1.7e-13 and `fit()` the `#OBJV` to 3.1e-8 (macOS arm64). **Provenance: NONMEM 7.5.1 (PsN `execute`), run for #2534 on 2026-11-19; the `.ctl` matches the echo in `results/derived_break_tie.nm.json` (`control_stream_as_run`) up to PsN's reformatting.** | `derived_break_tie.ctl` | `derived_break_tie_fit.ferx`, `nonmem_anchor/derived_break_tie.csv` (read by both) *(tests in `tests/trough_tie.rs`)* |
| **A decision before the subject's first record** | adaptive simulation: a decision earlier than the subject's first record (the frozen-replay verifier used to refuse the run unless the controller dosed there) — [#2125](https://github.com/FeRx-NLME/ferx-core/issues/2125) (`init_seed_tie`'s model, `A_0(1) = 10·WT`, CL/V fixed). NONMEM itself has no adaptive dosing, so the dataset is each subject's **realized** regimen: the controller's doses are written as dose rows, each carrying the first record's WT so `A_0` is seeded from the same value as in ferx. 8 subjects: constant WT with two holds (21), a hold then a dose with residual drug (22), and a hold then a dose both before the first record (28); WT 70 → 140 with a dose at the pre-start decision and a second dose (23), a hold then a dose before the first record (24), a hold then a later dose (25), a base dose as the first record (26), and #2125's own subject (27). ferx strips the controller rows, re-emits them from a controller with the verifier on, and compares `IPRED` against the `.tab`: worst **3.1e-8** (constant, 12 observations) / **4.5e-8** (time-varying, 19), bound 1e-6, macOS arm64. The same runs equal `predict()` on the full dataset bit for bit. With both replays' old `> 0.0` filter restored, the verifier refuses IDs 21, 22 and 24–28, each run alone (ID 23, whose first decision doses, passes); the reactive values already matched. **Provenance: NONMEM 7.6.0, `nonmem:7.6.0-anchor`, run by @TeunP for #2125, 2026-11-03 (ID 28 added in review round 1, the other rows byte-identical); the `.ctl` equals its `.nm.json` echo.** | `adaptive_prestart_decision.ctl` | `nonmem_anchor/adaptive_prestart_decision.csv` (read by both) with `init_seed_tie_fit.ferx` *(tests in `tests/adaptive_prestart_decision.rs`)* |
| **An observation listed before a co-timed `SS=1` dose reads the carried state** | the reader's #614 record-order pass skipped steady-state doses, so a Gaussian observation listed before a same-`TIME` `SS=1` row read the post-dose steady state, 14.3101276, in every case — [#2510](https://github.com/FeRx-NLME/ferx-core/issues/2510). The anchor was run during #2473 for DTMM state rows (`ADVAN1 TRANS2`, `CL = 1`, `V = 10`, every `$THETA` `FIX`, `$EST MAXEVAL=0`, `$TABLE FORMAT=s1PE23.16`) and is reused unchanged. A record listed **before** an `SS=1` dose reads the amounts carried from the previous record (**0** before a first SS dose; **4.3101276** on its own prior steady state; **5.4881164** on a non-SS history), and one listed after it reads the steady state (**14.3101276**). ferx `predict()` and the dual walk on the closed form and an `[odes]` twin, plus the ODE state pass, match to **2.7e-15** (the same digits on Linux x86_64 and macOS arm64). **Provenance: NONMEM 7.5.1, run for #2473 on `5b42209e`, 2026-10-30.** | `dtmm_ss_record_order.ctl` | `ss_record_order_fit.ferx`, `ss_record_order_ode_fit.ferx` *(tests in `tests/ss_record_order_nonmem_anchor.rs`)* |
| **An observation between a co-timed `EVID=3` reset and a dose reads the reset state** | the reader's #614 pass moved an observation listed before a co-timed dose one ULP below the tie, and below a reset listed before it too, so it read the state from **before** the reset — [#2728](https://github.com/FeRx-NLME/ferx-core/issues/2728) (`ADVAN6 TOL=9`, every `$THETA` `FIX`, `A_0(1)` re-seeded at each reset and doubling at `TIME ≥ 30`, `METHOD=1 INTER MAXEVAL=0 POSTHOC`, `$TABLE FORMAT=s1PE23.16`). 6 IDs at a `TIME 30` tie: `EVID=3`/obs/dose (ID 1, the issue's case: **10**), obs/`EVID=3`/dose (ID 2, the control: the pre-reset **0.7468**), `EVID=3`/dose/obs (ID 3, **20**), `EVID=3`/obs without a dose (ID 4), two troughs (ID 5), and ID 1's tie in a second period that restarts `TIME` (ID 6). The `TIME` step makes the reset's `$PK` time load-bearing: the reset now moves one ULP with the trough, and reading that engine time instead of the written 30 seeds 5, not 10. On the merge-base `c32f1be9` ID 1 read 0.7468 and the OFV was 18315 (NONMEM −72.4632025). ferx `predict()` and the dual walk match `PRED` to **8.3e-11**, `fit()` at `maxiter = 0` the `#OBJV` to **4.0e-9** (Linux x86_64). **Provenance: NONMEM 7.6.0 (`nmfe76`, local Linux), run for #2728 on 2026-11-05; the `.ctl` equals the `.nm.json` echo.** | `reset_trough_tie.ctl` | `reset_trough_tie_fit.ferx` *(tests in `tests/reset_trough_tie_nonmem_anchor.rs`)* |
| **An observation between two co-timed doses sees only the first** | the reader's #614 pass moves an observation one ULP below a tie only when every co-timed dose follows it, so an observation listed between two doses sorted after both and read them both — [#2568](https://github.com/FeRx-NLME/ferx-core/issues/2568) (`ADVAN1 TRANS2`, CL = 2, V = 20 `FIX`, `METHOD=1 INTER MAXEVAL=0 POSTHOC`, `$TABLE FORMAT=s1PE23.16`). 8 IDs, each case paired with a control listing the observation after both doses: dose 100 / obs / dose 50 at the first instant (ID 1: **5**, control 7.5) and at `TIME 12` on residual drug (ID 3: **6.506**, control 9.006), an `ADDL`-implied dose / obs / `SS=1` dose (ID 5: **6.506**, control 3.578), implied / obs / plain dose (ID 7), and dose / obs / dose / obs (ID 8: 6.506 then 9.006). The records before the later dose now run `RESET_TIE_GAP` (1e-10) ahead of the tie, keeping their written `TIME` for `$PK`. On the merge-base `e99c6322` the OFV was 2398.68 (NONMEM −13.1592122). ferx `predict()` and the dual walk, on the closed form and an `[odes]` twin, match `PRED` to **5.0e-11** (the gap's own cost), `fit()` at `maxiter = 0` the `#OBJV` to **2.5e-9** (macOS arm64). **Provenance: NONMEM 7.6.0 (`nmfe76`, `pharma_ai_r:issue-230` container), run for #2568 on 2026-12-09; the `.ctl` equals the `.nm.json` echo.** | `interleaved_tie.ctl` | `interleaved_tie_fit.ferx`, `interleaved_tie_ode_fit.ferx` *(tests in `tests/interleaved_tie_nonmem_anchor.rs`)* |
| **A lagged dose of an interleaved tie reaches a record written at its arrival** | the record order at an interleaved tie (above) must not move a lagged dose's arrival: moving the second dose up 1e-10 put its arrival `t + ALAG` past a record written at exactly that instant, which then read the first dose alone — [#2568](https://github.com/FeRx-NLME/ferx-core/issues/2568), review round 1 of PR #3545 (`interleaved_tie`'s model with `ALAG1 = 1`, same `$EST`). 4 IDs: dose 100 / obs / dose 100 at the first instant with records at 1 and 2 (ID 1), and the same tie at `TIME 12` on residual drug with records at 13 and 14 (ID 3), each paired with a control listing the observation after both doses (IDs 2, 4). At the arrival NONMEM reads both doses (ID 1: **10.0**, equal to its control); the up-move gave **5.0** (`fit()` OFV 4121.6 vs 54.6827). The records before the later dose now move down instead. ferx `predict()` and the dual walk, closed form and `[odes]` twin, match `PRED` to **5.0e-11**, `fit()` at `maxiter = 0` the `#OBJV` to **1.0e-9**, dual-vs-FD ∂f/∂η to 5.5e-11 (macOS arm64). **Provenance: NONMEM 7.6.0, `nonmem:7.6.0-anchor` via `nm3`, run by @TeunP for #2568 on 2026-12-12; the `.ctl` equals the `.nm.json` echo.** | `lagged_tie.ctl` | `lagged_tie_fit.ferx`, `lagged_tie_ode_fit.ferx` *(tests in `tests/interleaved_tie_nonmem_anchor.rs`)* |
| **A time-to-event record listed before a co-timed dose does not see it** | non-Gaussian records had no record-order handling, so an event at a dose's `TIME` read the post-dose hazard whatever the file said — [#2568](https://github.com/FeRx-NLME/ferx-core/issues/2568) (`ADVAN13 TOL=9`, one-compartment IV bolus, exact event on CMT 2 with hazard `H0·exp(β·C)`, every parameter `FIX`, `METHOD=1 LAPLACE INTER MAXEVAL=0 POSTHOC`). 4 IDs at a `TIME 6` tie: event / dose 100 (ID 1) against dose / event (ID 2), and dose 100 / event / dose 50 (ID 3) against both doses / event (ID 4). Only `h(6)` sees the bolus, so each pair differs by `2·β·dose/V` in −2LL; a likelihood carries other constants in NONMEM than in ferx, so the compared object is that within-pair difference of the `.phi` `OBJ`: NONMEM **2.0000000000** and **1.0000000000**, ferx's `ofv_contribution` (Laplace) to **8.9e-16** on the first pair (the event moves one ULP below the tie, as a Gaussian trough does) and **1.3e-10** on the second (the 100 and the event move down 1e-10, the gap's own cost) (macOS arm64). On the merge-base `e99c6322` both differences were 0. **Provenance: NONMEM 7.6.0 (`nmfe76`, `pharma_ai_r:issue-230` container), run for #2568 on 2026-12-09; the `.ctl` equals the `.nm.json` echo.** | `tte_dose_tie.ctl` | `tte_dose_tie_fit.ferx` *(test in `tests/tte_dose_tie_nonmem_anchor.rs`)* |
| **A time-to-event record between a co-timed reset and a dose reads the reset state** | the reader moved a non-Gaussian record listed before every co-timed dose one ULP below the tie but left a reset listed before it at the tie, so the event ran before the reset and its hazard read the drug from before it — [#3593](https://github.com/FeRx-NLME/ferx-core/issues/3593) (`ADVAN13 TOL=9`, the `tte_dose_tie` model, every parameter `FIX`, `METHOD=1 LAPLACE INTER MAXEVAL=0 POSTHOC`). 5 IDs at a `TIME 6` tie on drug left from a dose at 0: `EVID=3` / event / dose 100 (ID 1, the case) against `EVID=3` / event (ID 2), `EVID=4` AMT 50 / event / dose 100 (ID 3, `h(6)` reads `50/V`: NONMEM ID 3 − ID 1 = **−1.0000000000**), and ID 1's tie in a second period that restarts `TIME` (ID 4) against its control (ID 5). Within each pair the history before the reset is the same and the event follows it, so the cumulative hazards are equal and only `h(6)` differs. NONMEM: 0, −1, 0; ferx's `ofv_contribution` (Laplace) **0.0** off on all three (macOS arm64): the record and the reset run 1e-10 below the tie. On the merge-base `d66a146d8`: +0.2154, −1.2154, +0.1898. With record and reset one ULP below the tie instead: −2, +1, −2, because the dense hazard pass and the dual walk read a hazard on the reset's time after the dose one ULP later. **Provenance: NONMEM 7.6.0 (`nmfe76`, `nm3` anchor build `nonmem:7.6.0-anchor`), run for #3593 on 2026-12-13; `nm3` stops before its arm64 cross-checks at `MAXEVAL=0` (no `WITHOUT CONSTANT` line), so only the anchor build ran; the `.ctl` equals the `.nm.json` echo.** | `reset_record_tie.ctl` | `reset_record_tie_fit.ferx` *(test in `tests/reset_record_tie_nonmem_anchor.rs`)* |
| **A read on a reset ignores a dose 1e-13 later in its band** | the static dual walk (`integrate_g`, the objective) matched resets and doses by the `EVENT_MATCH_TOL` band alone, so a dose later in the band fired at the reset's break and an event at the reset read it — [#3595](https://github.com/FeRx-NLME/ferx-core/issues/3595) / [#3601](https://github.com/FeRx-NLME/ferx-core/issues/3601) (`ADVAN13 TOL=9`, the `reset_record_tie` model, every parameter `FIX`, `METHOD=1 LAPLACE INTER MAXEVAL=0 POSTHOC`). Written in the data, no reader forcing: `EVID=3` at `TIME 6`, a dose of 100 at `TIME 6.0000000000001` (NONMEM's table keeps `6.0000000000001004`). ID 1 (event at 6, dose 1e-13 later) against ID 2 (no dose): the event reads the reset, `h = H0`, NONMEM ID 1 − ID 2 = **0**; ID 3 (dose 1e-13 after the reset, event at 7) against ID 4 (no dose): the dose raises `h` on `(6, 7]`, NONMEM **−1.6380778651**. ferx's `ofv_contribution` (Laplace): 0.0 off on the first pair (macOS arm64); −1.6380787177 on the second, 2.9e-13 from the exact value computed outside both engines by `reset_band_dose_exact.py` (mpmath at 40 digits, second derivative by `mpmath.diff`; −1.6380787176836889) and 8.5e-7 from NONMEM, whose Laplace Hessian is numerical (NM-TRAN supplies `NUMERICAL SLOW`). With #3599's successor bound reverted (B): ID 1 − ID 2 = −2 (the event read the dose, `h = H0·e`). On the merge-base `a7e73f863^1`: −2 and −9.8e-15, ID 3 lost the dose (it fired at the reset's break, B, and the reset fired again at the dose's own break and wiped it, C); C alone reddens neither pair (one dose; C needs two, G5 in `reset_band_tests.rs`). **Provenance: NONMEM 7.6.0 (`nmfe76`, `nm3` anchor build `nonmem:7.6.0-anchor`), run for #3601 on 2026-12-13; `nm3` stops before its arm64 cross-checks at `MAXEVAL=0`, so only the anchor build ran; the `.ctl` equals the `.nm.json` echo.** | `reset_band_dose.ctl` | `reset_band_dose_fit.ferx` *(test in `tests/reset_band_dose_nonmem_anchor.rs`)* |
| **Canakinumab MBMA** | bounded-endpoint MBMA on real literature data: weighted logit readout (`weight = 1/sqrt(NARM)`, σ estimated), `kappa … weight = NARM`; the published `clamp` is present but never binds on these data, so it is not covered — [#1913](https://github.com/FeRx-NLME/ferx-core/issues/1913). Data: `tests/data/mbma_canakinumab/mbma_canakinumab.csv`, by permission of the authors; see [Canakinumab MBMA](#canakinumab-mbma-1913). | `mbma_canakinumab.ctl` | `tests/data/mbma_canakinumab/mbma_canakinumab.ferx` *(tests in `tests/mbma_canakinumab_case_study.rs`)* |
| **Within-arm residual correlation** | `correlation cs(RHO) by ARM` / `ar1(RHO)` / `car1(RHO)`: `R_arm = σ² W C(ρ) W` on the naproxen MBMA with `weight = WPSE` — [#1081](https://github.com/FeRx-NLME/ferx-core/issues/1081). NONMEM has no residual-correlation record: `L2 = ARM` shares `EPS(1..5)` across an arm and each visit mixes them through the closed-form Cholesky factor of `C(ρ)`, `ρ = THETA(8)`. Seven `MAXEVAL=0` probes (`cs_r0`, `cs_p05`, `cs_m02`, `ar1_p05`, `ar1_m04`, `car_p08`, `car_p03`), six combined-error ones (`comb_*`) and three estimations (`cs_est`, `ar1_est`, `car_est`); see [Within-arm residual correlation](#within-arm-residual-correlation-1081). | `residual_correlation/*.ctl` | `residual_correlation/napx_cs.ferx` *(tests in `tests/residual_correlation_nonmem_anchor.rs`)* |
| **Nested variability levels** | `level STUDY by STUDY in ID`, `level ARM by ARM in STUDY`, `kappa … at STUDY` and a weighted `kappa … at ARM` (sponsor → study → arm, arm labels local to a study) — [#1082](https://github.com/FeRx-NLME/ferx-core/issues/1082) PR2. NONMEM codes the levels as occasion-style `ETA` slots with `$OMEGA BLOCK(1) SAME` (the design note's `exact3`), FOCEI; `_eval` is that optimum at `MAXEVAL=0 POSTHOC`, OBJ 107.04357106164440. ferx at the same point: \|ΔOFV\| 9.9e-8, worst \|ΔEBE\| 8.5e-6 | `nested_levels_3.ctl`, `nested_levels_3_eval.ctl` | `nested_levels_3.ferx` *(in `tests/nested_levels_nonmem_anchor.rs`)* |
| **Nested levels: R-matrix SEs** | the same model's `$COVARIANCE MATRIX=R` SEs against ferx's analytic R — [#2177](https://github.com/FeRx-NLME/ferx-core/issues/2177). `_cov` is `nested_levels_3.ctl` with only `$COV MATRIX=R SIGL=12 PRINT=E` (no `$TABLE`): same OBJ 107.04357104523862 to the bit. Stock `nmfe76` (`nm3` rejects `$OMEGA SAME`). ferx within 1.02% on all 8 SEs (worst ED50); the committed run's default-precision `$COV` is 11–27% off its own `SIGL=12` result on four of them | `nested_levels_3_cov.ctl` | `nested_levels_3.ferx` *(in `tests/nested_levels_nonmem_anchor.rs`)* |
| **IIV on residual error** | `Y = IPRED + EPS*EXP(ETA)`, the `iiv_on_ruv` declaration — [#409](https://github.com/FeRx-NLME/ferx-core/issues/409); see "IIV on residual error" below | `iiv_on_ruv.ctl` | `iiv_on_ruv_fit.ferx` *(in `tests/gen_iiv_anchor.rs`)* |
| **First-order absorption + estimated lag** | `first_order(ka)` with an estimated `ALAG1` — [#486](https://github.com/FeRx-NLME/ferx-core/issues/486) PR2 (`ADVAN2`); see "`first_order(ka)` + estimated lagtime" below | `first_order_alag.ctl` | `first_order_alag_fit.ferx` *(in `tests/first_order_alag_nonmem_anchor.rs`)* |
| **Multi-dose transit** | `one_cpt_transit` (N = 3) over multiple doses, with a `WT`-on-`CL` covariate (analytic path) and with lagtime + `F` (ODE-twin path) — [#719](https://github.com/FeRx-NLME/ferx-core/issues/719) close-out; see "Multi-dose transit" below | `transit_multidose_{cov,lag_f}.ctl` | *(in `tests/transit_multidose_{cov,lag_f}_nonmem_anchor.rs`)* |
| **Transit absorption × IOV** | `pk one_cpt_transit` with IOV on `CL`, served by the `transit()` ODE twin, and the regression guard on the inner-EBE fix that closed #810's gap — [#719](https://github.com/FeRx-NLME/ferx-core/issues/719) (FOCEI, NONMEM's optimum evaluated by ferx) | `transit_iov.ctl` | *(in `tests/transit_iov_nonmem_anchor.rs`)* |
| **Dose attribute read on the prediction path (ODE)** | a dose attribute (`F`) read both at the dose and inside the structural model — [#993](https://github.com/FeRx-NLME/ferx-core/issues/993). `_A` is the modern convention (`F1` at the dose only), `_B` the legacy one (`F1` also folded into the absorption flux); `ADVAN13 TOL=9` | `dose_attr_double_use_{A,B}.ctl` | *(in `tests/dose_attr_double_use_nonmem_anchor.rs`)* |
| **Dose attribute read on the prediction path (analytical)** | the #993 pair on the analytical engine — [#1004](https://github.com/FeRx-NLME/ferx-core/issues/1004): `ADVAN2` library routine, `F1` at the dose only (`S2 = V`) vs also in the scale (`S2 = V/F1`) | `analytical_dose_attr_double_use_{A,B}.ctl` | *(in `tests/dose_attr_double_use_nonmem_anchor.rs`)* |
| **Correlated combined residual error** | a fixed `block_sigma` correlation between the proportional and additive halves of a combined error (`ADVAN1`), and its twin at `rho = -0.999`, past ferx's Fisher-z estimation rail — [#1307](https://github.com/FeRx-NLME/ferx-core/issues/1307) | `correlated_residual_combined.ctl`, `correlated_residual_rho999.ctl` | `correlated_residual_rho999_fit.ferx` *(in `tests/correlated_residual_rho_nonmem_anchor.rs`)* |
| **`iiv_on_ruv` × dense `R`** | `iiv_on_ruv` next to a `block_sigma` across a total / unbound pair and next to `correlation cs` / `ar1` over three-row blocks, so `R_i(η) = exp(2η_r)·R_i(0)` — [#2656](https://github.com/FeRx-NLME/ferx-core/issues/2656). Seven `MAXEVAL=0 POSTHOC` probes (ρ of either sign, 30 subjects, \|η̂_ruv\| to 1.3): OFV within 2.2e-6, every η̂ within 2.4e-7, every CWRES within 3.1e-7. `bs_est` / `cs_est` are full FOCEI fits, ferx within 6.0e-7. NPDE is pinned to `npde_oracle.py`, not to NONMEM's `$TABLE NPDE`, which misses the exact reference (see the test file) | `iiv_ruv_dense/*.ctl` | `iiv_ruv_dense/pair.ferx`, `iiv_ruv_dense/triple.ferx` *(in `tests/iiv_ruv_dense_nonmem_anchor.rs`)* |
| **Guarded multi-start on an IOV subject** | `inner_restarts` on the flat vector `[η, κ_1, …, κ_K]`: a mode in one occasion's κ that a descent from κ = 0 misses, on a reset subject (every coordinate scanned) and on a no-reset one (the barrier probe) — [#2730](https://github.com/FeRx-NLME/ferx-core/issues/2730) (`ADVAN2`, `METHOD=1 INTER MAXEVAL=0`, all parameters `FIX`; `MCETA=200` finds the mode unaided, `$ETAS` + `MCETA=1` starts the search at ferx's EBEs). Not degenerate on a dose's incoming side in the no-reset data: occasion 2's dose lands on residual drug. NONMEM 7.5.1, `pharma_ai_r:issue-230`. Measured comparison in the test file. | `iov_kappa_two_mode{,_mceta,_start,_noreset,_noreset_mceta}.ctl` | `iov_kappa_two_mode.ferx` *(tests in `tests/iov_kappa_two_mode_nonmem_anchor.rs`)* |
| **`block_sigma` × IOV** | an estimated `block_sigma` across a total / unbound pair sharing an `L2` id, on a model with an occasion κ on CL (three occasions, each opened by a dose landing on residual drug), FOCEI — [#979](https://github.com/FeRx-NLME/ferx-core/issues/979). `_eval` is the fit's estimates at `MAXEVAL=0 POSTHOC`: ferx's OFV within 5.3e-8 and every η̂, κ̂ within 1.5e-7; the full ferx fit from the stream's initial estimates reaches NONMEM's OBJ within 2.2e-7 and ρ̂ = 0.617 | `block_sigma_iov.ctl`, `block_sigma_iov_eval.ctl` | `block_sigma_iov.ferx` *(in `tests/block_sigma_iov_nonmem_anchor.rs`)* |
| **IOV simulation, and IOV × `[scaling]`** | IOV on `V`, 1-cpt IV bolus, an observation at each occasion's `t = 0` after an `EVID=4` reset — [#723](https://github.com/FeRx-NLME/ferx-core/issues/723); the `_scaling` twin runs the IOV model occasion-less (`OCC = 0`, so κ = 0) with `obs_scale` applied | `iov_anchor.ctl`, `iov_scaling_anchor.ctl` | `tests/fixtures/iov_anchor.ferx`, `tests/fixtures/iov_scaling_anchor.ferx` *(in `tests/simulate_iov_kappa.rs`)* |
| **NPDE / NPD under IOV** | the Monte-Carlo reference distribution of `compute_npde_npd` with occasion κ drawn — [#734](https://github.com/FeRx-NLME/ferx-core/issues/734). `_chol` adds `WRESCHOL`, NONMEM's Cholesky decorrelation, which is what ferx implements | `npde_iov_anchor.ctl`, `npde_iov_chol.ctl` | `tests/fixtures/npde_iov_anchor.ferx` *(in `tests/npde_iov_nonmem_anchor.rs`)* |
| **EPRED / EWRES (PWRES)** | the Monte-Carlo expected prediction and population-weighted residual `Σ_sim^(-1/2)(y − EPRED)` from `compute_npde_npd`, on the NPDE IOV anchor's model and data — [#2871](https://github.com/FeRx-NLME/ferx-core/issues/2871). The default table is the symmetric-root `EWRES` ferx's `PWRES` matches; `_chol` adds `WRESCHOL` as the control it must *not* match | `pwres_iov_anchor.ctl`, `pwres_iov_chol.ctl` | `tests/fixtures/npde_iov_anchor.ferx` *(in `tests/pwres_iov_nonmem_anchor.rs`)* |
| **Flip-flop transit** | `pk one_cpt_transit` in the flip-flop regime (`ke ≥ ktr`), rerouted to the ODE twin — PR [#776](https://github.com/FeRx-NLME/ferx-core/pull/776); served by the closed form itself since [#3258](https://github.com/FeRx-NLME/ferx-core/issues/3258), which matches the table to **3.6e-5** (its five-figure rounding), with the hand-written ODE kept as the twin's leg (`MAXEVAL=0`, zero `$OMEGA`/`$SIGMA`, so `PRED` is the typical profile) | `flip_flop_transit.ctl` | `flip_flop_transit_fit.ferx` *(in `tests/transit_analytic_equivalence.rs`)* |
| **`[covariate_model]` on the transit walk and twin** | `pk two_cpt_transit` with `[covariate_model]` relations on `CL` (WT power, SEX categorical), `V1` (WT power) and `MTT` (FORM categorical). `FORM = 1` (MTT × 20) puts four of the eight subjects in flip-flop, which until [#3258](https://github.com/FeRx-NLME/ferx-core/issues/3258) were served by the ODE twin; since #3258 the closed-form walk serves all eight (route asserted per subject) and the twin is evaluated on the flip-flop four directly — [#3243](https://github.com/FeRx-NLME/ferx-core/issues/3243) (`ADVAN13 TOL=12`, an explicit n = 3 Erlang chain, all θ `FIX`, zero `$OMEGA`/`$SIGMA`, `$SIMULATION ONLYSIMULATION`, `FORMAT=s1PE23.16`; deterministic design from `make_transit_covmodel_twin_data.py`, three doses 12 h apart). Measured, typical IPRED over 120 observations: walk **6.7e-12**, twin **4.3e-10** max rel; the walk on the flip-flop subjects (#3258) **4.3e-10**, equal to the twin there, so it is NONMEM's own error. With the #3243 fix reverted, the twin applied every relation twice and missed by **1.0** relative, while the walk stayed at 6.7e-12. NONMEM 7.6.0, `anchor` image, 2026-11-28 | `transit_covmodel_twin.ctl` | *(in `src/pk/absorption_walk_tests.rs`, `covariate_model_on_both_routes_matches_nonmem`)* |
| **In-domain inverse-Gaussian (analytic)** | `pk one_cpt_ig` inside the exponential-tilting closed form's convergence domain, so the closed form runs instead of the flip-flop reroute — [#790](https://github.com/FeRx-NLME/ferx-core/issues/790) (FOCEI; `_sim` simulated the data) | `ig_indomain.ctl`, `ig_indomain_sim.ctl` | *(in `tests/ig_analytic_nonmem_anchor.rs`)* |
| **Steady state × Michaelis-Menten** | `SS=1` into a first-order depot feeding saturable elimination: ferx's nonlinear periodic steady state against NONMEM's general-ODE SS solver — [#867](https://github.com/FeRx-NLME/ferx-core/issues/867) (`MAXEVAL=0`, `PRED`) | `ss_mm.ctl` | *(in `tests/ss_absorption_nonmem_anchor.rs`)* |
| **`obs_scale = V1` under a time-varying WT** | `[scaling] obs_scale = V1` with `V1 ∝ WT` and WT changing on every record (doubling over 96 h), against NONMEM's `S5 = V1` (compartment 5 scaled by V1 on the current record) — [#3248](https://github.com/FeRx-NLME/ferx-core/issues/3248). Two ferx models: a plain `[odes]` explicit chain on all eight subjects, and `pk two_cpt_transit`, all of whose subjects the closed-form walk serves (route asserted per subject; the `FORM = 1` flip-flop subjects went to the ODE twin until [#3258](https://github.com/FeRx-NLME/ferx-core/issues/3258), and the twin is still evaluated on them directly) (`ADVAN13 TOL=12`, an explicit n = 3 Erlang chain, all θ `FIX`, zero `$OMEGA`/`$SIGMA`, `$SIMULATION ONLYSIMULATION`, `FORMAT=s1PE23.16`; deterministic design from `make_obs_scale_tv_wt_data.py`, three doses 12 h apart). Measured, typical IPRED over 120 observations: ODE **4.2e-10**, walk **8.6e-12**, twin **4.2e-10** max rel; the walk on the flip-flop subjects (#3258) **4.2e-10**, equal to the twin there. With the value path put back on the baseline snapshot, the ODE and twin missed by **1.0** relative, the walk unchanged. NONMEM 7.6.0, `anchor` image, 2026-11-28 | `obs_scale_tv_wt.ctl` | *(in `src/pk/absorption_walk_tests.rs`, `obs_scale_under_a_time_varying_v1_matches_nonmem_on_every_route`)* |
| **Exact linear-ODE path (`ADVAN5`)** | depot → two transits → liver ⇄ central ⇄ peripheral as rate constants, defective (repeated transit rate) and stiff — [#852](https://github.com/FeRx-NLME/ferx-core/issues/852). `_sim` simulated the DV; the anchor is FOCEI at fixed parameters | `advan5_liver.ctl`, `advan5_liver_sim.ctl` | *(in `tests/advan5_linear_nonmem_anchor.rs`)* |
| **Compartment-free structural model** | an algebraic `[structural_model]` (Emax time course, no doses) against `$PRED` — [#811](https://github.com/FeRx-NLME/ferx-core/issues/811) | `algebraic_emax.ctl` | *(in `tests/algebraic_pred_nonmem_anchor.rs`)* |
| **Concentration-QTc (`$PRED`) on real data** | the Garnett 2018 Eq. 1 white-paper model (treatment, slope with IIV, categorical TIME as 14 indicator covariates, centred baseline, 2×2 Ω block) on dofetilide and verapamil ΔQTcF, and the placebo-subtracted ΔΔQTcF variant, with the delta-method 90% CI at GM Cmax — [#3163](https://github.com/FeRx-NLME/ferx-core/issues/3163). PhysioNet ECGRDVQ data; nlme is the third engine. See [Concentration-QTc](#concentration-qtc-3163) below | `cqtc_eq1_{dofetilide,verapamil}.ctl`, `cqtc_dd.ctl` | `cqtc_eq1_fit.ferx`, `cqtc_dd_fit.ferx` *(in `tests/cqtc_nonmem_anchor.rs`)* |
| **`sin` / `cos` with η in the argument** | a circadian baseline `BASE·(1 + AMP1·cos(2π(TIME + SHIFT)/24 − PHS1) + AMP2·sin(4π(TIME + SHIFT)/24 − PHS2))` with a phase η (`SHIFT`) inside both functions and an η on the amplitude — [#2720](https://github.com/FeRx-NLME/ferx-core/issues/2720) (`$PRED`, FOCE-I). Three runs: `MAXEVAL=0 POSTHOC` at initial estimates off the truth (objective, η̂, PRED, IPRED), a fit to convergence, and `$COV MATRIX=R` alone at that optimum at tight `SIGL`/`TOL` — the default-precision `$COV` put the phase SEs ~30 % above the Hessian of the objective, which ferx's exact and FD Hessians both measure. Data: `circadian_cos.csv` (`simulate_circadian_cos.py`, seed 2720). | `circadian_cos{,_est,_cov}.ctl` | `circadian_cos_fit.ferx` *(in `tests/circadian_cos_nonmem_anchor.rs`)* |
| **Covariate mu-referencing, a typical value reading another eta's anchor** | `examples/two_cpt_oral_cov.ferx` under SAEM with `V1`'s typical value reading `TVCL` (case A) or `TVV2` (case B) — [#1630](https://github.com/FeRx-NLME/ferx-core/issues/1630) | `covmuref_anchor_{a,b}_saem.ctl` | `covmuref_anchor_{a,b}_saem_fit.ferx` *(in `tests/saem_covariate_mu_ref.rs`)* |
| **Dosing forms × lagtime × time-varying covariate** | the #1060 record convention when what crosses the covariate change is not an oral bolus: a lagged infusion, an `EVID=4` reset, and `SS=1` with and without lag / with a flat `WT` control — [#1073](https://github.com/FeRx-NLME/ferx-core/issues/1073); the `SS=1` infusion, a mid-stream `SS=1` record and a sample inside the pre-arrival window — [#1121](https://github.com/FeRx-NLME/ferx-core/issues/1121) | `dose_form_lag_{infusion,reset}.ctl`, `dose_form_lag_ss{,_flatwt,_nolag,_infusion,_midstream,_prearrival}.ctl` | `dose_form_lag_*_fit.ferx` *(in `tests/dose_form_lag_nonmem_anchor.rs`)* |
| **Edges of the steady-state record seed** | an `SS=1` bolus with `ALAG ≥ II` (the pre-arrival window holds a virtual pulse) and an `SS=1` infusion whose previous cycle is still running at the record, each with a flat-`WT` control — [#1121](https://github.com/FeRx-NLME/ferx-core/issues/1121) review | `ss_lag_ge_ii{,_flatwt}.ctl`, `ss_lag_infusion{,_flatwt}.ctl` | *(in `tests/ss_lagtime_edge_nonmem_anchor.rs`)* |
| **`ALAG > II` on the closed-form ADVANs** | `ss_lag_ge_ii.ctl` (IV bolus) rerun on `ADVAN1 TRANS2` and `ss_arrival_flow_lag13.ctl` (depot bolus) rerun on `ADVAN2 TRANS2`, nothing else changed — [#1604](https://github.com/FeRx-NLME/ferx-core/issues/1604) (NONMEM 7.6.0, `MAXEVAL=0`; `results/ss_lag_ge_ii_advan1.tab`, `results/ss_arrival_flow_lag13_advan2.sdtab`). At `ALAG ≤ II` they equal their `ADVAN13` twins; at `ALAG > II` they evaluate the steady-state closed form at the negative phase `t − record − (ALAG − II)` (reproduced to the printed digits), not the clamp ferx and `ADVAN13` share: `ADVAN1` +82 % before the arrival (factor `exp(k·(ALAG − II))`), `ADVAN2` −15 % at t = 10.5 and +5.7 % after the arrival. A documented NONMEM divergence, not a ferx target ([Lagtime](../docs/model-file/lagtime.qmd)) | `ss_lag_ge_ii_advan1.ctl`, `ss_arrival_flow_lag13_advan2.ctl` (2) | *(none: ferx follows the `ADVAN13` rows above)* |
| **Overlapping steady-state infusions** | an `SS=1` infusion longer than `II` — `T_inf = 1.5·II`, `2.5·II` and exactly `2·II`, with `ALAG = 3` (record-seeded) and a `WT` step (the event walk), each followed by a non-SS infusion on residual drug — on the analytic superposition, the closed-form event walk and the ODE engine, 1- and 2-cpt (#2786; `ADVAN1 TRANS2` / `ADVAN3 TRANS4`, `MAXEVAL=0`). Compared: `PRED` at every observation row, against NONMEM's table and against `ss_infusion_overlap_ref_{1cpt,2cpt}.csv`, an exact pulse-train superposition outside ferx (`ss_infusion_overlap_ref.py`; dataset from `ss_infusion_overlap_gen.py`). **NONMEM agrees with the reference** to 6.1e-16 (1-cpt) and 1.2e-14 (2-cpt, uniform over IDs: ADVAN3's own round-off), so it places the still-running SS pulses, the lag on an SS infusion and the record-time `WT` exactly as the reference does; NONMEM accepted every record without a message. **ferx vs NONMEM** (Linux x86_64): superposition 6.1e-16 / 8.3e-15 (1-/2-cpt), event walk 0 / 6.7e-15, ODE (`ode_reltol = ode_abstol = 1e-12`) 5.8e-13 / 3.1e-13. Before the fix the event walk and the ODE engine read 98% low. **Provenance: NONMEM 7.6.0 beta 1 (`nm760b1`), `nmfe76`, native Windows 11 AMD64 gfortran build, run on the committed files at `4339dde5`, 2026-11-14; results in `results/ss_infusion_overlap_{1cpt,2cpt}.{tab,nm.json,ext}`.** | `ss_infusion_overlap_{1cpt,2cpt}.ctl` (2) | `ss_infusion_overlap_{1cpt,2cpt}{,_ode}_fit.ferx` *(in `tests/ss_infusion_overlap_anchor.rs`)* |
| **Steady state into an absorption input, with and without a lag** | an `SS=1` dose into a `zero_order()` window (duration below, at and above `II`; lag 0, below `II`, lag + duration past `II`, `= II` and `> II`) and into a lagged first-order absorption (bolus at lag 0 / 2 / 5 / `= II` / `> II`, and an infusion into the depot longer than `II`), each with a `WT` step on some subjects and a non-SS dose on residual drug — the two combinations `E_ABSORPTION_SS_ZERO_ORDER` / `E_ABSORPTION_SS_LAG` refused (#2786; `ADVAN1` with `RATE=-2`/`D1` and `ADVAN2`, `ALAG1`, `MAXEVAL=0`). NONMEM 7.6.0 (`results/ss_zero_order_lag.tab`, `results/ss_first_order_lag.tab`, FO evaluation) agrees with the independent pulse-train reference `ss_absorption_lag_ref.py` (`ss_absorption_lag_ref_{zo,fo}.csv`) to rounding on every ID but the two with `lag > II` (zero-order ID 7, first-order ID 15), where NONMEM's analytic `ADVAN1`/`ADVAN2` follow the unclamped periodic train from `t = lag - II` on (`ss_absorption_lag_ref_{zo,fo}_wrap.csv`, `wrap` mode) and are not a concentration before it, while ferx follows the documented clamp (see also `ss_lag_ge_ii.ctl`, `ADVAN13`). ferx twins: `ss_{zero,first}_order_lag{,_alag}_fit.ferx`. Dataset from `ss_absorption_lag_gen.py`. | `ss_zero_order_lag.ctl`, `ss_first_order_lag.ctl` (2) | `tests/ss_absorption_lag_anchor.rs` |
| **Pre-arrival `TAD` of a lagged steady-state dose** | a lagged `SS=1` bolus / infusion on a `$DES` that reads the cycle's `TAD`, against an explicit lagged dose train (`train_*`), with an autonomous control (`*_lag_auto`) — [#1126](https://github.com/FeRx-NLME/ferx-core/issues/1126) | `ss_{tadlag,inf_tadlag,inf_tadlag_resid,lag_auto}.ctl`, `train_{tadlag,tadlag_n21,inf_tadlag,inf_tadlag_resid,lag_auto}.ctl` | *(in `tests/ss_prearrival_tad_nonmem_anchor.rs`)* |
| **Whose `$PK` snapshot re-seeds `init(...)` at a reset** | an `EVID=3/4` reset re-seeding `A_0` while a covariate (or `OCC`) steps across it — [#1133](https://github.com/FeRx-NLME/ferx-core/issues/1133). Arms A–E, G, H pin the value path (`MAXEVAL=0`); F puts an `ETA` inside `A_0` and reads `#OBJV`; J moves only the occasion; K gives an occasion only the reset row carries its own `ETA` ([#1153](https://github.com/FeRx-NLME/ferx-core/issues/1153)), K_k0 is its κ = 0 control | `reset_init_snapshot_{A,B,C,D,E,F,G,H,J,K,K_k0}.ctl` | *(in `tests/reset_init_snapshot_nonmem_anchor.rs`)* |
| **Derived `iov_occasion` at a reset row** | the occasion an `EVID=4` (A) or `EVID=3` + `EVID=1` (B) reset row re-seeds `A_0` under when the occasion is derived by `iov_occasion = dose \| time(...)` — [#1944](https://github.com/FeRx-NLME/ferx-core/issues/1944) | `iov_rule_reset_{A,B}.ctl` | `iov_rule_reset.ferx` *(in `tests/iov_rule_reset_nonmem_anchor.rs`)* |
| **Closed-form `A_0` re-seed reading the reset row** | an analytical `[initial_conditions]` baseline re-seeded at an `EVID=4` reset from the reset row's own covariates: `A_0(1)` reads `WT` through its amount and `CL ~ WT` through its decay, `WT` 1.6× at the reset — [#3304](https://github.com/FeRx-NLME/ferx-core/issues/3304) (`ADVAN1 TRANS2`, FOCEI fit by NONMEM 7.6.0 on data it simulated, seed 3304). ferx at NONMEM's optimum: ΔOFV 3.5e-10 (closed form) / 3.4e-10 (`[odes]`), against 215.0 for the closed form before (macOS arm64) | `reset_init_cf_cov.ctl` | `reset_init_cf_cov_{analytic,ode}.ferx` *(in `tests/reset_init_cf_cov_nonmem_anchor.rs`)* |
| **The `TIME` an individual parameter reads at a record** | a `$PK` step on `TIME` at a dose-tied trough, for every record kind (control, moved, pk-only, reset), and `F1` / an `A_0` re-seed reading `TIME` after an `EVID=4` restart — [#1969](https://github.com/FeRx-NLME/ferx-core/issues/1969) | `param_time_{control,moved,pkonly,reset,reset_f,reset_seed}.ctl` | `param_time_*_{analytic,ode}.ferx` *(in `tests/param_time_written_nonmem_anchor.rs`)* |
| **Joint PK-TTE, infusion into absorption** | the cumulative hazard under a `RATE>0` dose into a built-in absorption compartment — [#1187](https://github.com/FeRx-NLME/ferx-core/issues/1187) (`ADVAN13 TOL=9`, `MAXEVAL=0 POSTHOC`; `A(3)` is compared, not the OFV) | `pktte_inf.ctl` | *(in `src/stats/likelihood.rs`, `joint_pktte_cumulative_hazard_matches_nonmem_for_infusion_into_absorption`)* |
| **Individual survival curves at the EBEs** | `predict_survival_at_etas_diag` at each subject's η̂ — [#1885](https://github.com/FeRx-NLME/ferx-core/issues/1885): a joint PK-TTE model with a **live** IIV on CL (`pktte_ebe`, `ADVAN13 TOL=9`, oral 100 at 0/12/24; data from `pktte_ebe_gen.py`) and the analytic exponential hazard at the `_focei` optimum (`tte_exponential_ebe`). Both `MAXEVAL=0 POSTHOC` with everything FIX, so ETA1 is the conditional mode; `CHZ`/`HAZ` on `EVID=2` grid rows are the individual curves | `pktte_ebe.ctl`, `tte_exponential_ebe.ctl` | `pktte_ebe_fit.ferx` *(in `tests/pktte_ebe_nonmem_anchor.rs`, `tests/tte_exponential_ebe_nonmem_anchor.rs`; the per-record TTE residuals of [#901](https://github.com/FeRx-NLME/ferx-core/issues/901) against the same tables in `tests/tte_residuals_nonmem_anchor.rs`)* |
| **Parameter priors** | a theta prior against `$PRIOR NWPRI` — [#254](https://github.com/FeRx-NLME/ferx-core/issues/254): a null run with no prior, the priored run, and a centred run differing in one `$THETAP` entry; see "Parameter priors vs `$PRIOR NWPRI`" below | `prior_theta_null.ctl`, `prior_theta_nwpri.ctl`, `prior_theta_nwpri_centered.ctl` | `prior_theta_{null,nwpri}.ferx` *(in `tests/parameter_priors.rs`)* |
| **SAEM additive half of a combined error, sparse data** | `combined(PROP, ADD)` under SAEM on sparse 2-cpt infusion data with `BLOCK(3)` IIV — [#1445](https://github.com/FeRx-NLME/ferx-core/issues/1445) (NONMEM 7.5.1 `METHOD=SAEM`) | `saem_sparse_combined_saem.ctl` | *(in `tests/saem_combined_error.rs`)* |
| **Single-endpoint sigma binding** | which `$SIGMA` slot a single-endpoint `[error_model] DV ~ proportional(S_SMALL)` binds — [#1001](https://github.com/FeRx-NLME/ferx-core/issues/1001): the intended fit (`_small`) and the one the mis-ordered binding silently ran (`_big`) | `sigma_order_{small,big}.ctl` | *(in `tests/sigma_order_nonmem_anchor.rs`)* |
| **Signed ODE readout** | a Form C `[scaling]` readout that crosses zero (`Y = A(1)/V - BASE`); NONMEM applies no non-negativity guard — [#1020](https://github.com/FeRx-NLME/ferx-core/issues/1020) | `signed_readout.ctl` | *(in `tests/signed_readout_nonmem_anchor.rs`)* |
| **Covariance step on a TTE model** | standard errors after Laplace and IMP on `examples/tte_exponential.ferx` — [#1781](https://github.com/FeRx-NLME/ferx-core/issues/1781): the default sandwich, `MATRIX=R` (`_imp_r`) and `MATRIX=S` (`_imp_s`); the `.ext` SE rows are what `docs/estimation/saem.qmd` quotes | `tte_exponential_cov_{focei,imp,imp_r,imp_s}.ctl` | *(in `tests/sampler_covariance_non_gaussian.rs`)* |
| **An individual parameter no `pk(...)` role binds** | an analytical model's `init` amount (A) and Form B `obs_scale` (B) reading an ordinary `$PK` variable — [#1898](https://github.com/FeRx-NLME/ferx-core/issues/1898) (`ADVAN2 TRANS2`) | `unbound_reader_{init,scale}.ctl` | *(in `tests/unbound_reader_nonmem_anchor.rs`)* |
| **`DEFDOSE` vs a dataset that does not say** | where a dose with no `CMT` (or a float `CMT`) lands on a 1-cpt oral ODE with `DEFDOSE` on the second compartment — [#1009](https://github.com/FeRx-NLME/ferx-core/issues/1009); see the section below | `defdose_{no_cmt,cmt2,cmt2float}.ctl` | `defdose_depot_second_fit.ferx` *(in `tests/defdose_no_cmt_nonmem_anchor.rs`)* |
| **Unit invariance under proportional error** | the FOCEI objective with IPRED below `1e-6` (the old absolute `1e-12` residual-variance floor), on one dataset in two units — [#2441](https://github.com/FeRx-NLME/ferx-core/issues/2441) | `unit_invariance_prop_{k1,k1e6}.ctl` | `unit_invariance_prop_fit.ferx` *(in `tests/unit_invariance_prop_nonmem_anchor.rs`)* |
| **Slow-accumulation steady state** | `SS=1` at `λ·II = 0.024` on `ADVAN1` and its oral `ADVAN2` twin — [#908](https://github.com/FeRx-NLME/ferx-core/issues/908); see the section below | `ss_slow_advan{1,2}.ctl` | *(in `tests/nonmem_dose_compartment_anchor.rs`)* |
| **Profile likelihood on a level block** | an unstructured placebo with a BTAV κ and a drug effect nonlinear in `ETA` — [#1065](https://github.com/FeRx-NLME/ferx-core/issues/1065); bounded, one level `FIX`ed at the bound the profiled box holds it on — [#2112](https://github.com/FeRx-NLME/ferx-core/issues/2112); from a start that puts TVE0 on ferx's log-packing floor — [#2339](https://github.com/FeRx-NLME/ferx-core/issues/2339); under `METHOD=1 LAPLACE` — [#2107](https://github.com/FeRx-NLME/ferx-core/issues/2107); see the section below | `profile_mbma.ctl`, `profile_mbma_bound.ctl`, `profile_mbma_tve0_55.ctl`, `profile_mbma_laplace.ctl` (4) | `profile_mbma_fit.ferx` *(in `tests/profiled_levels.rs`)* |
| **Profile likelihood through a logit link** | a bounded proportion whose unstructured placebo and study `ETA` sit inside `inv_logit`, under `METHOD=1 INTER` and `METHOD=1 LAPLACE INTER` — [#2111](https://github.com/FeRx-NLME/ferx-core/issues/2111); see the section below | `profile_logit_b2_focei.ctl`, `profile_logit_b2_laplace.ctl` (2) | `profile_logit_b2.ferx` *(in `tests/profiled_logit_levels.rs`)* |
| **A level block in a binary predictor** | 2400 Bernoulli rows whose unstructured placebo and study `ETA` are read on the log-odds, each record at its own visit and arm, under `METHOD=COND LAPLACE LIKE`, unprofiled ([#2562](https://github.com/FeRx-NLME/ferx-core/issues/2562)) and profiled (the binary half of [#2111](https://github.com/FeRx-NLME/ferx-core/issues/2111)); see the section below | `profile_logit_b1_laplace.ctl` | `profile_logit_b1.ferx` *(in `tests/binary_logit_levels.rs`)* |
| **A probit link for a binary predictor** | `[binary_model] probit =` (`P = PHI(LP)`) on B1-probit, 2400 Bernoulli rows with an unstructured placebo and a study `ETA` on the probit scale, under `METHOD=COND LAPLACE LIKE`, unprofiled and profiled, plus a `MAXEVAL=0` tail point and a tabulation of NONMEM's `PHI` itself — [#2603](https://github.com/FeRx-NLME/ferx-core/issues/2603); see the section below | `probit_b1_laplace.ctl`, `probit_b1_tail.ctl`, `probit_phi_probe.ctl` (3) | `probit_b1.ferx` *(in `tests/binary_probit_nonmem_anchor.rs`)* |
| **Poisson / negative-binomial count endpoint** | `[count_model]` `type = poisson` / `negbin` on 60 subjects × 6 records (mean reads between-subject `WT` and within-subject `TRT`), `Y = −2·log PMF` with `GAMLN` under `METHOD=COND LAPLACE -2LL`: random intercept, fixed effects (`$OMEGA 0 FIX`, = R `glm` / `glm.nb`), and `MAXEVAL=0` at the `lme4::glmer` / `glmer.nb` optima — [#2877](https://github.com/FeRx-NLME/ferx-core/issues/2877) | `count_pois_laplace.ctl`, `count_nb_laplace.ctl`, `count_pois_fixed.ctl`, `count_nb_fixed.ctl`, `count_pois_glmer.ctl`, `count_nb_glmer.ctl` (6) | `count_pois.ferx`, `count_nb.ferx` *(in `tests/count_nonmem_anchor.rs`)* |
| **Nested levels × residual correlation** | `exact3` with each arm's residuals correlated, `correlation ar1\|car1(RHO) by ARM` — [#1082](https://github.com/FeRx-NLME/ferx-core/issues/1082) PR5 (`MAXEVAL=0`, FOCEI; `gen_ctl.py` writes the streams) | `nested_levels_3_ar1/{ar1_r0,ar1_p05,ar1_m04,car1_p06}.ctl` | *(in `tests/nested_levels_correlation_nonmem_anchor.rs`)* |
| **Nested levels under Laplace** | `nested_levels_3` with `LAPLACIAN` ([#1082](https://github.com/FeRx-NLME/ferx-core/issues/1082)) | `nested_levels_3_laplace.ctl` (data `nested_levels_3.csv`) | *(not yet run)* |
| **Residual correlation under Laplace** | `ar1` within an arm at ρ = 0.5, `nested_levels_3_ar1/ar1_p05.ctl` with `LAPLACIAN`, `MAXEVAL=0` ([#1081](https://github.com/FeRx-NLME/ferx-core/issues/1081)) | `nested_levels_3_ar1/ar1_p05_laplace.ctl` | *(not yet run)* |
| **`block_sigma` × IOV under Laplace** | `block_sigma_iov` with `LAPLACIAN` ([#979](https://github.com/FeRx-NLME/ferx-core/issues/979)) | `block_sigma_iov_laplace.ctl` (data `block_sigma_iov.csv`) | *(not yet run)* |
| **NPDE / NPD with a correlated residual** | a `block_sigma` correlation inside one combined error (A, ρ = −0.9) and across an `L2` total/unbound pair (B, ρ = −0.8) — [#1733](https://github.com/FeRx-NLME/ferx-core/issues/1733) | `npde_block_sigma_{a,b}.ctl` | `tests/fixtures/npde_block_sigma_{a,b}.ferx` *(in `tests/npde_block_sigma_nonmem_anchor.rs`)* |
| **SAEM additive mu-reference** | SAEM on `E0 = MU_1 + ETA(1)` (additive mu-ref) against the same model without `MU_`, TVE0 and ω² free, every other θ `FIX` at `level_se_a`'s optimum; each estimate scored by `METHOD=1 MAXEVAL=0` — [#2540](https://github.com/FeRx-NLME/ferx-core/issues/2540); the one-line `BASE = MU_1 + PLA + ETA(1)` as a mu-reference — [#2544](https://github.com/FeRx-NLME/ferx-core/issues/2544); see the section below | `saem_additive_mu.ctl`, `saem_additive_mu_inline.ctl`, `saem_additive_mu_nomu.ctl` | `saem_additive_mu.ferx`, `saem_additive_mu_inline.ferx`, `saem_additive_mu_shared.ferx` *(in `tests/saem_additive_mu_nonmem_anchor.rs`)* |
| **Level-block standard errors** | the per-level SEs of a `sum_to_zero_within` θ level block, with the dependent level last (a, ferx's own layout) or first (b, so it is a `THETA`) — [#1890](https://github.com/FeRx-NLME/ferx-core/issues/1890) | `level_se_{a,b}.ctl` | `level_se_mbma_fit.ferx` *(in `tests/level_se_nonmem_anchor.rs`)* |
| **Mixture simulation draws the class** | `simulate_with_seed()` on a `[mixture]` model draws each subject's class at its mixing probability (covariate-dependent) and simulates it under that class's `MIXNUM`, Ω and Σ — [#2163](https://github.com/FeRx-NLME/ferx-core/issues/2163) (`$SIMULATION ONLYSIM`; distributional: quantiles per WT tercile, written by `make_mixture_sim_class.py`) | `mixture_sim_class.ctl` | `mixture_sim_class.ferx` *(in `tests/mixture_simulate_nonmem_anchor.rs`)* |
| **Discrete-time Markov model** | `[markov_model] type = dtmm`, the probability of the state at a record given the previous observed state — [#2473](https://github.com/FeRx-NLME/ferx-core/issues/2473) (`$PRED` reading the previous observed DV from a `PDV` column, `$EST METHOD=COND LAPLACE LIKE SIGL=9 NSIG=3`). Two seeded fixtures (`make_dtmm_fixtures.py`): a 2-state model with a time-constant covariate and an η per transition, and a 3-state ordered model as a cumulative logit conditioned on the previous state, so the stay probabilities are the diagonal ferx fills in. Both datasets space records irregularly and carry `MDV = 1` rows inside the chains, so "a step is a record" and "a missing state links to the last observed one" are live on both sides. Compared: ferx's OFV evaluated once at NONMEM's final estimates — 3-state **5.7e-5**; 2-state **4.6e-3**, traced with `dtmm_2state_exact_laplace.py` (the 2-state model is separable, so its Laplace objective is exact outside both engines: 1049.40799, **2.0e-4** from ferx and 4.8e-3 from NONMEM, the gap on two subjects with a prior-dominated η, i.e. NONMEM's numerical second derivatives). Dropping the previous-state shift moves the 3-state OFV by ~300. The 3-state run stops on rounding errors (`ERROR=134`) with a gradient near zero; the comparison is at a fixed θ, so it is unaffected. ferx numbers Linux x86_64 (`tools/linux-test.sh`); macOS arm64 agrees to the 7th significant figure | `dtmm_{2,3}state.ctl` (2) | `dtmm_{2,3}state_fit.ferx` (in `tests/dtmm_nonmem_anchor.rs`) |
| **An infusion end that moves across observations** | a duration-modeled infusion (`RATE=-2`, `D1 = TVD1·exp(η)`) on a linear `[odes]` model, whose ends ferx walks inside their dosing interval instead of sorting them against the observations — [#3010](https://github.com/FeRx-NLME/ferx-core/issues/3010) (`ADVAN1 TRANS2`, `METHOD=1 INTERACTION`). 60 subjects, four doses q12h, sampled 1, 2, 2.5, 3, 6 and 11.5 h after each, simulated from the closed form outside both engines (`moving_infusion_end_gen.py`); at the EBEs 32 ends fall before the 2 h sample and 14 after the 2.5 h one. The anchor is the objective **at NONMEM's estimates, per subject**: the individual objectives have more than one mode in η_D1, and NONMEM's cold `MAXEVAL=0` search stops in a higher one on five subjects (−2192.6846 against ferx's −2204.3061, the other 55 equal to 3.5e-8); started from ferx's EBEs (`$ETAS` + `MCETA=1`) it reaches **−2204.3060691562**, and ferx agrees on every subject to **3.6e-8** (total 4.6e-9, Linux x86_64). NONMEM's estimation ends `ERROR=134` in the same higher modes (`results/moving_infusion_end.ext`), so it is not compared. **Closed-form twin (#3033):** the same model as `pk one_cpt_iv` — the `ADVAN1` model itself, walked by the analytic event walk — agrees on 58 subjects to **9.8e-8** (Linux x86_64) and stops *below* NONMEM's evaluated point on two (ID 32 in a lower mode, −0.164; ID 27 by 1.7e-6 at a corner mode whose infusion end sits on the 3 h sample). **Provenance: NONMEM 7.6.0 (`nmfe76`, local Linux), run for #3010 on 2026-11-18.** | `moving_infusion_end.ctl`, `moving_infusion_end_eval.ctl` (2) | `moving_infusion_end_fit.ferx` *(tests in `tests/moving_infusion_end_nonmem_anchor.rs`: the `[odes]` model and its closed-form twin)* |
| **Random-effect shape transforms** | `boxcox(η, λ)` / `tdist(η, ν)` and the `[eta_shape]` block — [#1716](https://github.com/FeRx-NLME/ferx-core/issues/1716) (Pharmpy's `$PK` spelling, `$EST METHOD=1 INTER MAXEVAL=0 POSTHOC`, 30 subjects × 3 doses in `eta_shape.csv`; each arm differs from the null by its transform alone) | `eta_shape_{null,bc_pos,bc_neg,td}.ctl` | *(in `tests/eta_shape_nonmem_anchor.rs`)* |
| **Random-effect densities (reductions)** | the omega-line `density` priors, as NONMEM can spell them with a standard-normal η (`$OMEGA 1 FIX`) — [#1716](https://github.com/FeRx-NLME/ferx-core/issues/1716), review of #1721. `density lognormal_mean` (called `lognormal` when the stream ran; today's `lognormal` is the median-1 kind, i.e. the classic `TV·EXP(η)`) is the Gaussian `TVCL·EXP(SQRT(SLN)*ETA(1) − SLN/2)`, an affine map of η under which the FOCEI objective is invariant (`METHOD=1 INTER MAXEVAL=0 POSTHOC`): OFV −197.92620002543802, ferx \|Δ\| **6.4e-8**, worst EBE vs `.phi` **2.4e-8**. `density logistic` is `F⁻¹(PHI(ETA(1)))` under `METHOD=IMP EONLY=1`: compared net of a Gaussian null under the same IMP (`eta_density_imp_null.ctl`), since the two IMP engines differ by ≈ 0.06 on the null itself; logistic − null agreed to 0.007 (NONMEM SE ≈ 0.025) in the review run. **Provenance: NONMEM 7.6.0, `nonmem:7.6.0-anchor`, `nmfe76` directly, 2026-11-04.** The null's output (`results/eta_density_imp_null.*`) was produced from the identical stream under its earlier name `eta_shape_null_imp` (only `$PROBLEM` differs) | `eta_density_{lognormal,logistic,imp_null}.ctl` | *(in `tests/eta_density_nonmem_anchor.rs`)* |
| **K-PD models (no concentrations)** | a linear K-PD (closed-form `one_cpt_iv` with `V = 1` and a Form C Emax readout driven by `KDE·A`) and a nonlinear K-PD (Michaelis–Menten virtual compartment, `KM*` fixed to 1, inhibiting a turnover response through `A/(A50 + A)`, baseline `init(resp) = KIN/KOUT`) — [#2970](https://github.com/FeRx-NLME/ferx-core/issues/2970). **The data is NONMEM's own `$SIMULATION`** (`kpd_*_sim.ctl`, seed 2970) on the deterministic design of `make_kpd_templates.py` (36 subjects, 10/30/100 mg, two doses, the second on a residual amount), turned into `kpd_linear.csv` / `kpd_nonlinear_idr.csv` by `kpd_from_sim.py`; the examples fit byte-identical copies in `data/`. FOCEI `INTERACTION` from off-truth starts; both stop at `ERROR=134`, the linear `$COV MATRIX=R` succeeds and the nonlinear one aborts. At NONMEM's estimates ferx's OFV is within 1.4e-7 (linear, ADVAN1) and 9.2e-6 (nonlinear, ADVAN13 `TOL=10`), every EBE within 4e-6; the free fits land 1.0e-5 and 3.9e-4 OFV *below* NONMEM, θ within 3.3e-4 relative. The nonlinear twin needs `ode_reltol = 1e-8` (0.0116 OFV high at the default). **Provenance: NONMEM 7.5.1 (`/opt/NONMEM/nm751/util/nmfe75`), `pharma_ai_r:issue-230` image, 2026-12-04.** | `kpd_linear_sim.ctl`, `kpd_linear.ctl`, `kpd_nonlinear_idr_sim.ctl`, `kpd_nonlinear_idr.ctl` (4) | `examples/kpd_linear_emax.ferx`, `examples/kpd_nonlinear_a50.ferx` *(tests in `tests/kpd_nonmem_anchor.rs`)* |
| **FREM with inter-occasion variability (NOT YET RUN)** | FOCEI, Laplace and AGQ on a FREM model with `kappa` on CL — [#3829](https://github.com/FeRx-NLME/ferx-core/pull/3829). Control stream and data (`frem_iov.csv`, generator `frem_iov_gen.py`) are ready; no NONMEM result is recorded and no test compares with one. Validated by quadrature and by reductions to anchored models instead | `frem_iov.ctl` | `frem_iov.ferx` |

The **`TIME`-readout** control runs on its own tiny `scaling_time_readout.csv`
(one subject, 100 mg IV bolus, seven samples over 24 h) — see
"`TIME` in the structural readout" below.

# Built-in absorption models (transit / inverse-Gaussian)

Reference runs for the built-in absorption input-rate functions — the first rows of
the catalogue above (Savic transit through biphasic IG, parallel, mixed).

The transit control runs on `transit_oral.csv`; the IG and Weibull controls run
on `igd_oral.csv` (the same data re-keyed to a 1-compartment layout — every record
on CMT 1 — so the dose feeds the absorption compartment directly). The **biphasic
IG**, **parallel**, and **mixed** controls each run on their own matched dataset
(`biphasic_ig_oral.csv`, `parallel_oral.csv`, `mixed_oral.csv`), simulated from the
respective model (see below).

> **Parallel / mixed run status — DONE (#505).** Both licensed NONMEM runs landed
> (`results/parallel_first_order.{ext,nm.json,cov,cor,coi,phi,tab}`,
> `results/mixed_zero_first.{ext,nm.json,phi,tab}`, NONMEM 7.6.0 / `ADVAN13 TOL=9`,
> both MINIMIZATION SUCCESSFUL — the mixed run flagged its covariance step). The
> slow-gated `tests/parallel_mixed_nonmem_anchor.rs` pins the verified comparison
> (ferx FOCEI marginal OFV at NONMEM's optimum). Both ship their own **matched**
> (well-specified) datasets, simulated from the model itself
> (`simulate_{parallel,mixed}_data.py`), so NONMEM also **recovers** the truths.
> Re-run with `nmfe75 parallel_first_order.ctl parallel_first_order.lst` /
> `nmfe75 mixed_zero_first.ctl mixed_zero_first.lst`. The value path is *additionally*
> anchored by the license-free **in-engine superposition oracle** in
> `tests/parallel_mixed_absorption.rs` (a dual-pathway curve equals the
> fraction-weighted sum of its single-pathway curves, exactly, by ODE linearity).
>
> | Anchor | NONMEM `#OBJV` | ferx FOCEI OFV at NONMEM optimum | Agreement |
> |--------|---------------:|---------------------------------:|----------:|
> | Parallel (dual first-order) | −688.019 | −688.0194 | ~1e-5 |
> | Mixed (zero + first-order) | −698.966 | −698.9662 | ~1e-4 |
>
> Parallel recovers FR1 0.639 / KA1 1.367 / KA2 0.255 (truths 0.6 / 1.5 / 0.3);
> mixed recovers FZO 0.293 / KA 0.864 / DUR 3.044 (truths 0.4 / 1.0 / 3.0). The
> mixed agreement is looser than the smooth parallel/biphasic anchors (the
> zero-order hard `tad ≤ DUR` cutoff integrates slightly differently under ferx's
> per-segment break vs NONMEM's adaptive `$DES`), but still far inside any
> model-discrepancy scale.

> **Weibull run status — DONE (#503).** The licensed NONMEM run landed
> (`results/weibull_absorption.{ext,nm.json,tab,…}`, MINIMIZATION SUCCESSFUL,
> `#OBJV = −943.833`) and the slow-gated `tests/weibull_nonmem_anchor.rs` pins the
> verified comparison below. Re-run with
> `nmfe75 weibull_absorption.ctl weibull_absorption.lst`.

> **Biphasic IG run status — DONE (#388).** The licensed NONMEM run landed
> (`results/freijer_biphasic_ig.{ext,nm.json,cov,cor,coi,phi,ctl}` + `biphasic_ig.tab`,
> MINIMIZATION SUCCESSFUL, `#OBJV = −754.211`) and the slow-gated
> `tests/biphasic_igd_nonmem_anchor.rs` pins the verified comparison below. Unlike
> the others, the biphasic anchor ships its own **matched** (well-specified)
> dataset, simulated from the biphasic model itself (`simulate_biphasic_ig_data.py`),
> so NONMEM also **recovers** the truths. Re-run with
> `nmfe75 freijer_biphasic_ig.ctl freijer_biphasic_ig.lst`.

> **Logit mu-referencing run status — DONE (#918).** The licensed NONMEM run
> landed (`results/logit_fraction_saem.{ext,nm.json}`, NONMEM 7.5.1,
> `METHOD=SAEM INTERACTION NBURN=2000 NITER=1000 ISAMPLE=10 SEED=918` followed by
> `METHOD=IMP EONLY=1`). Unlike the OFV-at-optimum anchors above, this one
> compares **estimates**: the model is fitted from the same starting values by
> both engines on the same matched dataset (`simulate_logit_fraction_data.py`),
> and the slow-gated `tests/saem_logit_mu_ref.rs` pins the fraction. Re-run with
> `nmfe75 logit_fraction_saem.ctl logit_fraction_saem.lst`; the ferx side is
> `cargo run --release -p ferx-cli -- nonmem_anchor/logit_fraction_saem_fit.ferx --data data/logit_fraction_oral.csv`.
>
> | Parameter | truth | NONMEM SAEM | ferx SAEM |
> |---|---:|---:|---:|
> | `CL` (L/h) | 5.0 | 5.291 | 5.308 |
> | `V` (L) | 50.0 | 55.72 | 54.57 |
> | `FR1` (fast fraction) | 0.600 | 0.604 | 0.594 |
> | `LOGIT_FR1` | 0.4055 | 0.4219 | 0.3793 |
> | `KA1` (1/h) | 2.0 | 2.056 | 2.057 |
> | `KA2` (1/h) | 0.2 | 0.2225 | 0.2356 |
> | ω²(CL), ω²(V) | 0.09, 0.09 | 0.0902, 0.1157 | 0.0881, 0.1198 |
> | ω²(logit FR1) | 0.25 | 0.1828 | 0.1861 |
> | σ proportional (SD) | 0.08 | 0.0809 | 0.0823 |
>
> Note the design: 60 subjects × 16 samples, dose split between a fast and a slow
> first-order pathway, so the fraction is identified by the **shape** of the curve
> rather than by exposure magnitude (a bioavailability `F` would be confounded
> with `CL`/`V` in oral-only data). Both engines start at `FR1 = 0.4`.
>
> **Listing truncation.** This NONMEM 7.5.1 build aborts while printing the final
> report section of the SAEM+IMP chain — after both estimation stages finish and
> after every output file is written. The listing therefore ends at
> `#TERM` and the committed `.nm.json` carries no `final` block; read the estimates from
> `results/logit_fraction_saem.ext` instead (the last `-1000000000` row of each
> `TABLE NO.` block — table 1 is SAEM, table 2 the IMP objective, `#OBJV`
> equivalent −3698.448). The abort is not the fit failing: the two runs performed
> while preparing this anchor (with and without `$COVARIANCE`) produced
> bit-identical `.ext` trajectories. The table above is what `.ext` reports.

> **SAEM reported objective (#2973).** The six SAEM anchors that end in `METHOD=IMP EONLY=1`
> (`covmuref_{shared,additive,power}_saem`, `covmuref_anchor_{a,b}_saem`, `logit_fraction_saem`)
> also anchor ferx's default reported OFV: `tests/saem_objective_2973.rs` evaluates ferx's
> importance sampler (K = 3000) at NONMEM's SAEM estimates (the SAEM table of the `.ext`) and
> compares it with the `EONLY` objective (the last row of the IMP table; the spread of its ten
> iterations is NONMEM's Monte-Carlo SE). All six agree within 1.2 combined SEs, worst 0.26 OFV
> units, while NONMEM's own SAEM-table objective (`SAEMOBJ`) sits 700–1000 units away. No new
> control stream; the numbers are in `docs/estimation/saem.qmd#saem-ofv-nonmem`.

## The dataset

`transit_oral.csv` — a single-dose oral PK dataset, generated by
`simulate_transit_data.py` (pure stdlib, deterministic seed=7; re-run to reproduce
byte-for-byte). It is simulated from the **Savic transit model** with the same
truths as `examples/transit_savic.ferx`:

- 20 subjects, 100 mg oral dose into **CMT 1** at t=0, observations on **CMT 2**
  at 0.25–24 h (12 samples/subject, 240 obs).
- Truths: `TVCL=5`, `TVV=50`, `TVKA=1`, `TVMTT=1`, `TVN=3`; IIV on CL & V
  (ω²=0.09); proportional residual SD 0.15.
- Layout matches the 1-cpt built-ins: **depot = CMT 1, central = CMT 2**. (The
  repo's `data/transit_2cpt.csv` is *not* reused: it is the explicit 3-transit +
  **2-cpt** chain with observations on CMT 4, whose compartment layout doesn't map
  onto the 1-cpt Savic/IG built-ins.)

`DV` is the central **concentration** (mg/L). The dose feeds the absorption
function over time and is **not** added as a bolus — the ferx `transit()`
convention and the NONMEM `F1=0` + `PODO` trick (see notes).

## Run it

NONMEM (adjust to your install / PsN):

```bash
nmfe75 savic_transit.ctl savic_transit.lst
nmfe75 freijer_ig.ctl    freijer_ig.lst
# or:  execute savic_transit.ctl ;  execute freijer_ig.ctl
```

ferx — Savic transit (needs the #343 branch, where `transit()` exists):

```bash
cargo run --release -p ferx-cli -- nonmem_anchor/transit_savic_fit.ferx \
  --data nonmem_anchor/transit_oral.csv
# -> transit_savic_fit-fit.yaml (OFV + theta/omega/sigma + SEs)
```

ferx — IG (`igd()`): once #347 lands, add a `freijer_igd_fit.ferx` mirroring
`freijer_ig.ctl` (CL, V, MAT, CV2; `d/dt(central) = igd(mat=MAT, cv2=CV2) - CL/V*central`)
and fit it on the same data.

## What to compare

### Savic transit — RESULT (FOCEI, 20 subj / 240 obs)

NONMEM run: `results/savic_transit.*` (ferx `nmfe75`; final estimates in
`results/savic_transit.ext`, iteration 17). ferx run:
`results/ferx_savic_fit.yaml` (`transit_savic_fit.ferx`, `--features ci`, ferx
v0.1.6).

| Quantity | Truth | NONMEM | ferx | Δ (ferx vs NM) |
|----------|-------|--------|------|----------------|
| OFV (min objective) | — | −1077.13 | −1069.07 | +8.05 |
| TVCL | 5.0 | 5.386 (RSE 5.1%) | 5.240 (6.5%) | −2.7% |
| TVV  | 50.0 | 56.169 (5.1%) | 52.563 (8.0%) | −6.4% |
| TVKA | 1.0 | 0.952 (8.0%) | 1.018 (13.6%) | +6.9% |
| TVMTT | 1.0 | 0.965 (4.5%) | 1.007 (6.2%) | +4.3% |
| TVN  | 3.0 | 3.133 (3.8%) | 3.033 (4.3%) | −3.2% |
| ω²(CL) | 0.09 | 0.0480 | 0.0783 | +63% |
| ω²(V)  | 0.09 | 0.0431 | 0.0950 | +120% |
| σ² (prop) | 0.0225 | 0.0255 | 0.0253 | −0.6% |

**Verdict.** Structural model validated: all five fixed effects agree with
NONMEM within ~7% and both engines recover the simulation truths — the
`transit()` input-rate function + Lanczos `ln_gamma` are correct. Residual
error matches to <1%.

The ω² gap above (ferx +60–120% high) and the ~8-unit OFV offset are **an ODE
solver-tolerance artifact, not a FOCEI/marginal-likelihood issue.** The ferx
defaults (`ode_reltol=1e-4`, `ode_abstol=1e-6`) are far looser than NONMEM's
`TOL=9` (~1e-9); the resulting integration noise propagates into the FOCEI
gradient/Hessian and biases the variance components high. Re-fitting with
NONMEM-equivalent accuracy closes the gap entirely:

| Quantity | NONMEM | ferx (default 1e-4) | ferx (`ode_reltol/abstol=1e-9`, `inner_tol=1e-6`) |
|----------|--------|---------------------|---------------------------------------------------|
| OFV   | −1077.13 | −1069.07 (+8.05) | −1076.67 (**+0.46**) |
| TVCL  | 5.386 | 5.240 | 5.453 (+1.2%) |
| TVV   | 56.169 | 52.563 | 55.759 (−0.7%) |
| TVKA  | 0.952 | 1.018 | 0.950 (−0.2%) |
| TVMTT | 0.965 | 1.007 | 0.966 (+0.1%) |
| TVN   | 3.133 | 3.033 | 3.128 (−0.2%) |
| ω²(CL) | 0.0480 | 0.0783 | 0.0409 (−15%) |
| ω²(V)  | 0.0431 | 0.0950 | 0.0489 (+14%) |
| σ² (prop) | 0.0255 | 0.0253 | 0.0254 (−0.4%) |

With tight tolerances OFV agrees to **0.46**, thetas to **~1%**, and the ω²
bracket NONMEM at ±15% (n=20 sampling noise). Cost: ~5 min vs 67 s. Takeaway:
for variance-component accuracy on transit/stiff ODE models, set
`ode_reltol`/`ode_abstol` near `1e-9`; the loose defaults are fine for point
estimates of fixed effects but visibly inflate ω².

For Savic, also check parameter **recovery** vs the truths above (the data were
simulated from this model). For IG, recovery is not meaningful (mis-specified vs
the transit DGP); the test there is **NONMEM-igd ≈ ferx-igd**, not recovery.

### Freijer & Post IG — RESULT (FOCEI, 20 subj / 240 obs)

NONMEM run: `results/freijer_ig.*` (ferx `nmfe75`; final estimates in
`results/freijer_ig.ext`, MINIMIZATION SUCCESSFUL, `#OBJV = −899.38`). ferx anchor:
`tests/igd_nonmem_anchor.rs` on `data/igd_oral.csv` (the shared dataset re-keyed to
a 1-compartment layout — every record on CMT 1 — so the dose feeds the `igd()`
compartment directly; see the dose-routing note below).

**The check is NONMEM-igd ≈ ferx-igd at the same parameters.** Recovery is *not*
meaningful here: the data were simulated from the Savic transit model, so the IG
fit is mildly mis-specified (both engines fit the same approximate shape). On that
mis-specified objective the likelihood surface has a long flat ridge — NONMEM's
gradient FOCEI climbs it from `MAT≈2` to `MAT≈6.07` over ~30 iterations, while
ferx's derivative-free outer optimiser (BOBYQA, the default when this anchor was recorded) takes small steps and
stalls partway up (full-fit OFV ≈ −881). The optimiser *path* on a flat surface is
not the implementation check; the **objective at the optimum** is. (The stall is
the ODE analogue of the fixed-EBE gradient bias the analytic FOCE/FOCEI gradient
work — ferx-core #367 / #381 — removes for analytical models; an exact ODE
gradient via sensitivity equations is the path to converging such fits.) Evaluating
ferx's full FOCEI objective (inner EBEs + Laplace + ODE integration of the `igd`
forcing) at NONMEM's reported optimum, at NONMEM-equivalent ODE accuracy
(`ode_reltol = ode_abstol = 1e-9`, matching `TOL=9`):

| Quantity | NONMEM | ferx (at NONMEM's optimum) |
|----------|--------|----------------------------|
| FOCEI objective | −899.38 | **−899.39** (Δ 0.02) |

evaluated at `CL 5.612`, `V 33.95`, `MAT 6.071`, `CV2 1.868`, `ω²(CL) 0.0401`,
`ω²(V) 0.0484`, `σ²(prop) 0.0583`. Agreement to **0.02 units** confirms the `igd()`
density and its ODE machinery (forcing, dose routing, bolus suppression,
superposition) reproduce the NONMEM `$DES` inverse-Gaussian input.

**Dose routing.** NONMEM doses CMT 1 (an inert depot, `F1=0`) and drives `R_in`
into central (CMT 2) from `PODO`. ferx instead keys the dose to the `igd()`
compartment (the plan's dose-routing rule: the dose feeds the function on its
`d/dt` line), so `data/igd_oral.csv` re-keys the central observations to CMT 1 —
a single central compartment carrying both the IG-driven dose and the
observations. The two are likelihood-identical (NONMEM's depot is inert), so they
share the same objective.

### Weibull — RESULT (FOCEI, 20 subj / 240 obs)

NONMEM run: `results/weibull_absorption.*` (`nmfe75`, `ADVAN13 TOL=9`,
MINIMIZATION SUCCESSFUL, `#OBJV = −943.833`). ferx anchor:
`tests/weibull_nonmem_anchor.rs` on `data/igd_oral.csv` (same all-CMT-1 re-key as
the igd anchor). As with `igd`, the data are transit-truth, so this is an
**implementation** check (`NONMEM-weibull ≈ ferx-weibull at the shared optimum`),
not parameter recovery.

**The check is the objective at the shared optimum.** Evaluating ferx's full
FOCEI marginal objective (inner EBEs + Laplace + ODE integration of the `weibull`
forcing) at NONMEM's reported optimum:

| Quantity | NONMEM | ferx (at NONMEM's optimum) |
|----------|--------|----------------------------|
| FOCEI objective | −943.833 | **−943.845** (Δ 0.01) |

evaluated at `CL 5.39758`, `V 63.0166`, `TD 1.65572`, `BETA 3.47905`,
`ω²(CL) 0.0506751`, `ω²(V) 0.0420421`, `σ²(prop) 0.0479645`. Agreement to **0.01
units** (tighter than igd's 0.02) confirms the `weibull()` density and its ODE
machinery (forcing, dose routing, bolus suppression, superposition) reproduce the
NONMEM `$DES` Weibull input. Unlike the stiffer transit/IG forcings, the smooth
Weibull density matches to 0.01 even at default ODE tolerances.

**A free ferx fit also converges — and doubles as optimiser verification.** A free
fit from generic initials (`weibull_absorption_fit.ferx`) under the default `auto`
optimiser lands essentially **on** NONMEM's optimum. `auto` (#490) picks
gradient-based NLopt L-BFGS whenever the exact analytic outer gradient is
available, and the `weibull()` forcing now provides it via the live `Dual2`
ODE-sensitivity path (#430 generic forcing + #498 `supported_over_dual`). The
legacy derivative-free `bobyqa` (the pre-#490 default) is shown for contrast:

| Quantity | NONMEM | `auto` → L-BFGS (default) | Δ vs NM | legacy `optimizer = bobyqa` |
|----------|--------|---------------------------|---------|-----------------------------|
| OFV (min objective) | −943.8326 | **−943.8326** | ~1e-6 | −942.359 (+1.47) |
| TVCL  | 5.39758 | 5.39762 | +0.007 % | 5.4237 |
| TVV   | 63.0166 | 63.0172 | +0.001 % | 63.868 |
| TVTD (scale)  | 1.65572 | 1.65571 | −0.001 % | 1.6581 |
| TVBETA (shape) | 3.47905 | 3.47907 | +0.001 % | 3.4750 |
| ω²(CL) | 0.050675 | 0.050671 | −0.008 % | 0.0343 |
| ω²(V)  | 0.042042 | 0.042046 | +0.010 % | 0.0493 |
| σ² (prop) | 0.0479645 | 0.047964 | −0.001 % | 0.0490 |

Under `auto` → L-BFGS, OFV matches NONMEM to **~1e-6** and every fixed effect and
variance component to **< 0.01 %** — a free-fit reproduction of the NONMEM optimum,
not merely the shared-optimum evaluation above. The legacy `bobyqa` instead stalls
~1.47 OFV units short: on the flat mis-specified ridge its interpolation model can't
resolve the shallow descent direction from function values alone (the trust radius
hits `rhoend` before convergence). That is a pure **optimiser** artefact, not a
density issue — the shared-optimum check above independently rules out a density bug
at 0.01 units, and the analytic `Dual2` gradient (which NONMEM-style gradient FOCEI
also relies on) closes the gap. This run therefore also verifies that `auto` + the
analytic ODE-forcing gradient resolve and converge end-to-end on a `weibull()` model.

### Biphasic IG — RESULT (FOCEI, 20 subj / 240 obs)

NONMEM run: `results/freijer_biphasic_ig.*` (`nmfe75`, `ADVAN13 TOL=9`,
MINIMIZATION SUCCESSFUL, `#OBJV = −754.211`). ferx anchor:
`tests/biphasic_igd_nonmem_anchor.rs` on `data/biphasic_ig_oral.csv` (the all-CMT-1
re-key) — `FR1*igd(...) + FR2*igd(...)` with `FR2 = 1 - FR1`.

Unlike the igd / Weibull anchors, the data are **matched** (simulated from this
biphasic model), so this is both an **implementation** check (`NONMEM ≈ ferx at the
shared optimum`) **and** a **recovery** check. NONMEM recovers the data-generating
values, with the `MAT1 < MAT2` bounds holding the fast/slow pathway labels:

| Param | NONMEM | Truth |
|-------|-------:|------:|
| TVCL  | 5.366  | 5.0   |
| TVV   | 56.94  | 50.0  |
| **FR1** (fast-pathway fraction) | **0.6435** | **0.6** |
| MAT1 (fast) | 0.5281 | 0.5 |
| MAT2 (slow) | 4.124  | 4.0 |
| CV2_1 | 0.2188 | 0.2 |
| CV2_2 | 0.3453 | 0.5 |
| ω²(CL) | 0.0480 | 0.09 |
| ω²(V)  | 0.0429 | 0.09 |
| σ² (prop) | 0.02493 | 0.0225 |

Evaluating ferx's FOCEI objective at NONMEM's optimum gives **−754.2113** vs
NONMEM `#OBJV −754.211` — agreement to **~1e-5** (tighter than igd's 0.02 and
Weibull's 0.01), confirming the **pathway-fraction superposition** (`FR1·R_in1 +
FR2·R_in2`) and the IG density reproduce the NONMEM `$DES` biphasic input. The
fixed effects (CL, V, FR1, MAT1/2, CV2_1/2) recover tightly; the variance
components carry the usual finite-sample (N=20) noise.

## Implementation notes (why the streams look the way they do)

- **Lanczos `ln_gamma`.** `savic_transit.ctl` computes `ln Γ(N+1)` with the exact
  g=7/n=9 Lanczos coefficients from ferx `src/stats/special.rs::ln_gamma`, in
  `$PK` (N is constant over time). This removes the gamma special-function as a
  source of ferx-vs-NONMEM discrepancy — bare Stirling errs ~8% at N=1 and would
  bias the absorption peak / the TVN estimate.
- **Dose routing (`F1=0` + `PODO`).** `PODO` (last oral dose amount) is **not** a
  NONMEM reserved variable — it is captured in `$PK` with
  `IF(AMT.GT.0.AND.CMT.EQ.1) PODO=AMT` (likewise `TDOS=TIME`), and NONMEM carries
  it forward across records so `$DES` can read it on observation rows. `F1=0` then
  suppresses the depot bolus and `PODO` drives `R_in` — the NONMEM analogue of
  ferx delivering the whole dose as `R_in(tad)` and suppressing the instantaneous
  bolus (∫R_in dt = dose; no double counting). With bioavailability use `BIO*PODO`
  in `$DES` (`F1=0` removes the normal F path).
- **Time-after-dose `TAD = T - TDOS`.** `T` in `$DES` is absolute integration time;
  `TDOS` (captured in `$PK`) is the dose time, so `TAD = T - TDOS` is the
  time-after-dose (= `T` here, the dose being at t=0). For overlapping multi-dose
  data, `R_in` would additionally need superposing across doses (single dose here).
- **Concentration.** NONMEM tracks `A(2)` as an amount; `IPRED = A(2)/V` is the
  concentration, matching ferx's concentration-form central ODE. Estimates are
  identical to a `S2=V` scaling.

## Regenerating / variants

- Reproduce the dataset: `python3 simulate_transit_data.py`.
- **IG-truth dataset** (matched data for a clean IG anchor): change the input rate
  in `simulate_transit_data.py` to the inverse-Gaussian density
  `R_in = dose·sqrt(MAT/(2π·CV2·t³))·exp(-(t-MAT)²/(2·CV2·MAT·t))` driving central
  directly (drop the depot/KA step), pick `MAT≈2`, `CV2≈0.3`, and write a second
  CSV. Then `freijer_ig.ctl` recovers its truths.

These files are validation tooling run locally; they are **not** wired into CI
(NONMEM isn't available there).

---

# IIV on residual error (`iiv_on_ruv`, #409)

Cross-engine anchor for the residual-error random effect
(NONMEM `Y = IPRED + EPS*EXP(ETA)`): each subject gets a log-normally scaled
residual SD.

| File | Role |
|------|------|
| `iiv_on_ruv.csv` | 50-subject 1-cpt oral dataset, simulated with **true ω²(ETA_RUV) = 0.30** |
| `iiv_on_ruv.ctl` | NONMEM FOCEI INTER control stream (ADVAN2 TRANS2; `Y = IPRED + IPRED*EPS(1)*EXP(ETA(4))`) |
| `iiv_on_ruv.nm.json` | NONMEM 7.5.1 reference output |
| `iiv_on_ruv_fit.ferx` | ferx model |
| `../tests/gen_iiv_anchor.rs` | deterministic regenerator (seed 409409) + the ferx fit |

## The dataset

Simulated from `iiv_on_ruv_fit.ferx` over a 5×-replicated warfarin design
(50 subjects, ~11 obs each). Truths: `TVCL=0.13`, `TVV=8`, `TVKA=1`; IIV on
CL/V/KA (ω² = 0.09 / 0.04 / 0.30); proportional residual SD 0.1 **with
ω²(ETA_RUV)=0.30 scaling the residual variance**. NONMEM ADVAN2 convention:
depot = CMT 1, central = CMT 2 (observations are labelled CMT 2 on disk; ferx's
`one_cpt_oral` observes its own central CMT 1 — same DV values).

## Run it

```bash
nmfe75 iiv_on_ruv.ctl iiv_on_ruv.lst                          # NONMEM
cargo test --test gen_iiv_anchor --no-default-features \
  --features ci,slow-tests -- --nocapture                     # ferx (FOCEI) + regenerate CSV
```

## RESULT — FOCEI, 50 subj / ~550 obs

| Quantity | Truth | NONMEM 7.5.1 | ferx v0.1.6 | Δ (ferx vs NM) |
|----------|-------|--------------|-------------|----------------|
| OFV (no constant) | — | 567.372 | 567.389 | **+0.017** |
| TVCL | 0.13 | 0.12627 | 0.12639 | +0.1% |
| TVV  | 8.0  | 7.7440  | 7.74376 | −0.0% |
| TVKA | 1.0  | 0.85956 | 0.86131 | +0.2% |
| ω²(ETA_CL) | 0.09 | 0.09643 | 0.09689 | +0.5% |
| ω²(ETA_V)  | 0.04 | 0.03173 | 0.03119 | −1.7% |
| ω²(ETA_KA) | 0.30 | 0.22737 | 0.22937 | +0.9% |
| **ω²(ETA_RUV)** | **0.30** | **0.19018** | **0.18563** | **−2.4%** |
| σ²(prop) | 0.01 | 0.008056 | 0.008049 | −0.1% |

**Verdict.** ferx FOCEI with IIV-on-RUV reproduces NONMEM to **ΔOFV = 0.017**;
every fixed effect, variance component, and the residual sigma agree within
~2.5%. Critically, **both engines recover the same ETA_RUV variance (~0.19)** —
each shrinks the true 0.30 by the same amount (the FOCEI Laplace marginal's
known shrinkage of a variance-of-variance term, identical across engines). This
validates the `c̃_{j,ruv}=2` interaction-curvature column and the `exp(2·η_ruv)`
variance scaling. NONMEM soft-terminated on rounding errors (ERROR=134, near-zero
gradients) — a converged result.

(The issue-#409 acceptance also names a FREM-workshop run6 IMPMAP −2LL ≈ 6869
cross-check. That dataset is not in this repo; this self-contained FOCEI anchor
is the in-repo NONMEM comparison.)

---

# `first_order(ka)` + estimated lagtime (`ALAG1`), PR2 of #486

Cross-engine anchor for the **new rate-on saltation** the event-driven ODE
sensitivity walk injects when a built-in absorption input-rate forcing is
combined with an **estimated lagtime**: the forcing's onset (`R_in(0⁺)`, a
discontinuity in `du/dt` at the dose's lagged arrival) needed a new saltation
term beyond the existing lagged-infusion / `zero_order` rate-boundary injections
(see `docs/model-file/absorption.qmd`). `first_order`'s onset is *always*
finite and nonzero (`dose·ka`) — unlike `igd` (identically zero) or `transit`
at `n > 0` (also zero) — so it is the sharpest available check of that new code.

| File | Role |
|------|------|
| `simulate_first_order_alag.py` | Deterministic simulator (seed 486): 30 subjects, single 100 mg dose, IIV on CL/KA, proportional error; observations restricted to `t > TVLAG` (a `t < lag` point is an exact-zero-variance singularity for a proportional error model on either engine). |
| `first_order_alag.ctl` | NONMEM control — plain `ADVAN2 TRANS2` + `ALAG1`, **no `$DES`**. |
| `first_order_alag_nm.csv` | NONMEM's copy (dose `CMT=1`=depot, obs `CMT=2`=central). |
| `../data/first_order_alag.csv` | Same simulation re-keyed to `CMT=1` throughout (ferx's single `central` state fed directly by the forcing) — likelihood-equivalent to the NONMEM layout. |
| `first_order_alag_fit.ferx` | The matching ferx model. |
| `results/first_order_alag.{ext,nm.json}` | Committed NONMEM output (`MINIMIZATION SUCCESSFUL`). |
| `../tests/first_order_alag_nonmem_anchor.rs` | Slow-gated acceptance test. |

## Why `ADVAN2`, not `ADVAN13 $DES`

ferx's `d/dt(central) = first_order(ka=KA) - CL/V*central` (the dose feeds the
forcing directly — no separate depot state) is mathematically **identical** to
the classic depot→central first-order absorption: the "input into central" from
an exponentially-decaying depot IS exactly `R_in(tad) = dose·ka·e^{-ka·tad}`. So
this anchors against a plain `ADVAN2 TRANS2 + ALAG1` control — no `$DES`,
no `PODO`/`TDOS` bookkeeping, no ODE solver on the NONMEM side at all.

An `ADVAN13 $DES` control combining `igd()` with a manually-shifted `TDOS` (the
same trick `freijer_ig.ctl` uses for the no-lag anchor) was tried first and
**abandoned**: NONMEM's `LSODA` integrator choked (`ERROR IN LSODA: CODE -3`) on
the hand-rolled `IF/THEN/ELSE` discontinuity at the lagged arrival, even after
declaring `ALAG1` (with `F1=0`, so the dose amount itself is zero) specifically
to force a segment break there. `igd`'s onset is identically zero anyway (no
saltation-jump risk), so `first_order` + a closed-form `ADVAN2` control is both
the higher-value and the more tractable anchor.

## Run it

```bash
python3 nonmem_anchor/simulate_first_order_alag.py   # regenerate the two CSVs
nmfe75 first_order_alag.ctl first_order_alag.lst      # NONMEM (from nonmem_anchor/)
cargo test --test first_order_alag_nonmem_anchor \
  --features slow-tests -- --nocapture                # ferx (independent FOCEI fit)
```

## RESULT — independently converged, not evaluated at a shared point

Unlike the `igd`/`transit`/`weibull` anchors above (mis-specified vs their
shared transit-simulated dataset, so evaluated at NONMEM's optimum to sidestep
a flat-ridge optimiser-path difference), this dataset is simulated from the
*matched* model — both engines converge cleanly from their own defaults.

| Quantity | NONMEM 7.5.1 | ferx v0.1.6 | Δ (ferx vs NM) |
|----------|-------------:|------------:|----------------|
| OFV | −1046.6853 | −1046.6853 | **0.0000** |
| CL | 5.17325 | 5.173217 | −0.0006% |
| V | 49.71960 | 49.719630 | +0.00006% |
| KA | 1.02497 | 1.024977 | +0.0007% |
| ALAG1 | 0.49929 | 0.499291 | +0.0002% |
| ω²(CL) | 0.066478 | 0.066477 | −0.001% |
| ω²(KA) | 0.024357 | 0.024362 | +0.02% |
| σ²(prop) | 0.009762 | 0.009761 (0.098799² SD) | −0.01% |

**Verdict.** Both engines land at the same optimum to ~1e-4 relative on every
fixed effect and variance component, and the OFV matches to 8 decimal places.
This confirms the event-driven walk's new rate-on onset saltation (`Δr =
R_in(0⁺)`) is exact — the ongoing `∂R_in/∂lag` chain rule through the dual
time-after-dose alone (no jump correction) would have under-counted the lagtime
gradient and pulled `ALAG1` off its true value under FOCEI's gradient-based
inner/outer loops.

---

# Multi-dose transit — lagtime / F / TV-covariate (#719 close-out)

Direct NONMEM anchors that exercise the cross-cutting functionalities on the built-in
**transit** absorption model under **multiple overlapping doses** (100 mg q6h × 5) — the
combinations the earlier single-dose structural anchors (`savic_transit.ctl` etc.) did not
cover. Two anchors split the two engine paths:

| Anchor | ferx path | Exercises | Control | ferx model / test |
|--------|-----------|-----------|---------|-------------------|
| **transit + multi-dose + covariate** | analytic closed form | multi-dose superposition + an estimated **WT-on-CL** power covariate | `transit_multidose_cov.ctl` | `tests/transit_multidose_cov_nonmem_anchor.rs` |
| **transit + multi-dose + lag + F** | ODE twin (#735) | multi-dose superposition + estimated **lagtime** + fixed **bioavailability F** | `transit_multidose_lag_f.ctl` | `tests/transit_multidose_lag_f_nonmem_anchor.rs` |

## Explicit integer-N chain = native multi-dose

Both controls deliver `one_cpt_transit(n = 3)` as an **explicit 4-transit-compartment Erlang
chain** (dose → t1 → t2 → t3 → t4 → central, every transfer rate `ktr = (n+1)/MTT`, elimination
`k10 = CL/V` from central). For **integer** `n` this chain's input rate into central *is* the
Savic density `R_in = D·ktr·(ktr·t)^n·e^{-ktr·t}/n!` exactly, so NONMEM reproduces ferx's
`one_cpt_transit(n = 3 FIX)` — and, because the chain is linear, NONMEM's **native** dose
bookkeeping superposes the five q6h doses automatically. That sidesteps the multi-dose weakness
of a `$DES` Savic density (which via `PODO`/`TDOS` sees only the most-recent dose), and lagtime /
bioavailability become the NONMEM-native compartment-1 dose attributes `ALAG1` / `F1` — no
hand-coded `$DES` time shift (which choked LSODA in the `first_order_alag` experiment).

`MTT = 3 h` (density tail ≈ 8 h) with `ke = CL/V ≈ 0.15/h` (t½ ≈ 4.6 h, ~1.7× accumulation at
q6h) makes the five doses genuinely overlap in both absorption and elimination, so the
cross-dose superposition is exercised, not a sequence of washed-out single doses.

Both datasets are simulated **from ferx** (`tests/gen_transit_multidose_{cov,lag_f}_anchor.rs`),
so both engines also recover the truths. ferx observes CMT 1 (its single disposition
compartment); the committed `data/…csv` re-keys the obs CMT from the NONMEM copy's CMT 5 (the
chain's central) — likelihood-identical.

Both anchors pin ferx's FOCEI **objective at NONMEM's optimum** (every parameter FIXed at
NONMEM's MLE) — the igd/weibull/transit_iov evaluate-at-optimum pattern, which isolates objective
agreement from any optimiser-path difference and stays fast/deterministic.

## RESULT — transit + multi-dose + WT-on-CL covariate (analytic path, FOCEI, 24 subj / 600 obs)

NONMEM run: `results/transit_multidose_cov.*` (`ADVAN13 TOL=9`, MINIMIZATION SUCCESSFUL,
`#OBJV = −2055.172`), recovering:

| Quantity | NONMEM | Truth |
|----------|-------:|------:|
| TVCL | 9.31957 | 9.0 |
| TVV | 61.3411 | 60.0 |
| TVMTT | 2.98576 | 3.0 |
| **dWTCL** (WT-on-CL power) | **0.509006** | 0.75 |
| ω²(CL) | 0.0137998 | 0.01 |
| ω²(V) | 0.0667750 | 0.09 |
| σ² (prop) | 0.0110428 | 0.01 |

| Quantity | NONMEM `#OBJV` | ferx FOCEI objective at NONMEM optimum | Agreement |
|----------|---------------:|---------------------------------------:|----------:|
| FOCEI objective | −2055.1716 | **−2055.1716** | **0.0000** |

**Verdict.** ferx's analytic multi-dose transit + WT-on-CL-covariate FOCEI objective reproduces
NONMEM's to **0.0000 OFV units** at the shared optimum. `dWTCL` recovers to **0.509** (not the
simulated 0.75) on this 24-subject realization — an accidental η_CL–WT sample correlation, **not**
a ferx artifact: NONMEM independently lands at the same 0.509. The design uses small CL IIV
(ω² = 0.01) and a wide WT range (42–134 kg) so `dWTCL` is identifiable and exercised at a material
non-zero value rather than absorbed into η.

## RESULT — transit + multi-dose + lagtime + F (ODE-twin path, FOCEI, 24 subj / 600 obs)

NONMEM run: `results/transit_multidose_lag_f.*` (`ADVAN13 TOL=9` + `ALAG1`/`F1`, MINIMIZATION
SUCCESSFUL, `#OBJV = −2463.833`). Because the transit **ODE twin** free fit at `TOL=9`-equivalent
tolerances is expensive, the ferx anchor (`tests/transit_multidose_lag_f_nonmem_anchor.rs`) pins
ferx's FOCEI **objective at NONMEM's optimum** (the igd/weibull/transit_iov evaluate-at-optimum
pattern), which isolates objective agreement from any optimiser-path difference:

| Quantity | NONMEM | Truth |
|----------|-------:|------:|
| OFV (no constant) | −2463.833 | — |
| TVCL | 8.9556 | 9.0 |
| TVV | 53.999 | 60.0 |
| TVMTT | 3.0101 | 3.0 |
| **TVLAG** (absorption lagtime) | **0.50142** | **0.5** |
| F (bioavailability, FIXed) | 0.70 | 0.7 |
| ω²(CL) | 0.06697 | 0.09 |
| ω²(V) | 0.07293 | 0.09 |
| σ² (prop) | 0.009776 | 0.01 |

| Quantity | NONMEM `#OBJV` | ferx FOCEI objective at NONMEM optimum | Agreement |
|----------|---------------:|---------------------------------------:|----------:|
| FOCEI objective | −2463.8329 | **−2463.8329** | **0.0000** |

F is FIXed at 0.70 in both engines (structurally non-identifiable on single-route oral data —
only CL/F, V/F are), so this anchors that ferx **applies** F (scales the absorbed amount)
identically to NONMEM, not that it estimates it. A fixed allometric `CL = TVCL·(WT/70)^0.75`
composes on the twin path.

**Verdict.** ferx's transit ODE-twin FOCEI objective under an estimated lagtime, a fixed
bioavailability, and multiple overlapping doses reproduces NONMEM's to **0.0000 OFV units** at the
shared optimum, and NONMEM recovers the lagtime (0.501 vs truth 0.5) and disposition parameters.
Together with the analytic covariate anchor above, lagtime, F, TV-covariates, and multi-dose
superposition are now each NONMEM-anchored on the transit absorption model across both the analytic
and ODE-twin engines.

## Dose-compartment anchors (#375)

`dose_cmt_*.ctl` — 13 evaluation-only runs (`$ESTIMATION MAXEVAL=0`, `$OMEGA 0 FIX`,
structural values hard-coded in `$PK`) pinning how NONMEM places a dose into a
**non-default compartment**, and how it treats `SS` with `CMT=0`. One subject, a
100 mg dose at `t = 0`, observations at `t = 1, 4, 8 h`, and throughout
`CL = 5, V/V1 = 50, Q = 3, V2 = 80, Q3 = 1, V3 = 120, KA = 1`. Note that NONMEM's
`TRANS4` parameter *names* are per-ADVAN, so the same physical values are renumbered in
the control streams: `ADVAN4` reads `V2 = 50` (central) / `V3 = 80` (peripheral), and
`ADVAN12` reads `V2 = 50`, `Q3 = 3`, `V3 = 80`, `Q4 = 1`, `V4 = 120`. Each run has its own
matched dataset (`dose_cmt_<case>.csv`) differing only in the dose record's `CMT`
(and `RATE` / `SS`+`II` where the case needs it).

| case | ADVAN | what it pins |
|------|-------|--------------|
| `ss_cmt0`, `ss_cmt1` | 1 | `SS=1 II=12`: NONMEM prints **identical** `PRED` for `CMT=0` and `CMT=1`, so `CMT=0` is the *default dose compartment* and must equilibrate like any other |
| `advan2_bolus_cmt2` | 2 | oral model, bolus straight into central |
| `advan3_bolus_cmt2` | 3 | 2-cpt IV, bolus into the peripheral |
| `advan4_bolus_cmt3` | 4 | 2-cpt oral, bolus into the peripheral |
| `advan11_bolus_cmt3` | 11 | 3-cpt IV, bolus into peripheral-2 |
| `advan12_bolus_cmt2` | 12 | 3-cpt oral, bolus into central |
| `advan3_inf_cmt2` | 3 | `RATE=20` into an IV peripheral |
| `advan4_inf_cmt3` | 4 | `RATE=20` into an **oral** peripheral — prints the same `PRED` as `advan3_inf_cmt2`, confirming the oral propagator may reuse the IV forced response (the depot is empty throughout) |
| `advan12_inf_cmt3`, `advan12_inf_cmt4` | 12 | `RATE=20` into an oral 3-cpt peripheral-1 / peripheral-2 |
| `advan11_inf_cmt2`, `advan11_inf_cmt3` | 11 | the IV twins of the two above — anchored separately so a discrepancy is attributed to the shared 3-cpt forced response rather than the oral wiring |

**On the 3-cpt infusion tolerance.** `tests/nonmem_dose_compartment_anchor.rs` compares
the `ADVAN11`/`ADVAN12` infusion cases at `3e-5` rather than the `1e-9` / `1e-8` used
elsewhere, and the bound is set by *NONMEM's* accuracy, not ferx's: NONMEM's 3-cpt forced
response differs from a `1e-12` RK45 integration of the same ODE system by 2.15e-6
(1.09e-5 on the smallest-magnitude case), while ferx's closed form agrees with that same
reference to ~2e-11 (1.8e-12 on the largest-magnitude case). Bolus cases on identical
eigenvalues match to <1e-8, so the discrepancy is
specific to NONMEM's infusion path. `tests/oral_peripheral_infusion.rs` is the tight
oracle (1e-9 against an ODE twin), so the looser cross-tool bound cannot hide a regression.

### Run it

From this directory (the `$TABLE FILE=` paths are relative), then move the output into
`results/`:

```bash
for f in dose_cmt_*.ctl; do nmfe76 "$f" "${f%.ctl}.lst"; done
../tools/nonmem-extract.py dose_cmt_*.lst --out-dir results
mv dose_cmt_*.tab results/
```

> **Run status — DONE (#375).** All 13 runs executed on NONMEM 7.6.0 via
> `nmfe76` under the committed filenames; `results/dose_cmt_*.{nm.json,tab}` come from
> the committed `.ctl`. Every value
> transcribed into `tests/nonmem_dose_compartment_anchor.rs` reproduces at **zero**
> relative deviation, so the committed anchors are re-derivable rather than
> taken on trust.

## `DEFDOSE` vs a dataset that does not say (#1009)

`defdose_no_cmt.ctl` / `defdose_cmt2.ctl` / `defdose_cmt2float.ctl` — three
evaluation-only runs (`$ESTIMATION METHOD=1 INTERACTION MAXEVAL=0`) on the same
model and the same 10 warfarin subjects, differing only in how the dataset spells
`CMT`. `ADVAN13 TOL=9`, `$MODEL COMP=(CENTRAL, DEFOBS) COMP=(DEPOT, DEFDOSE)` —
the dosed compartment is the **second** one, which is the shape in which a
missing `CMT` column is not recoverable. `$SIGMA 0.0004` = ferx
`sigma PROP_ERR ~ 0.02 (sd)`. ferx twin: `defdose_depot_second_fit.ferx`
(`states = [central, depot]`, `maxiter = 0`, `ode_reltol 1e-9 / ode_abstol 1e-11`).

| run / dataset | `CMT` on dose rows | NONMEM doses | NONMEM OBJV | ferx doses |
|---|---|---|---|---|
| `defdose_cmt2` | `2` | DEPOT | **−182.66670816329514** | depot |
| `defdose_cmt2float` | `2.0` | DEPOT | **−182.66670816329514** | depot — compartment 1 before #1009 |
| `defdose_no_cmt` | *(no column)* | DEPOT (`DEFDOSE`) | **−182.66670816329514** | compartment 1 = central (OFV 154050.610450) |

The point of the third row is that NM-TRAN resolves an undecorated dose against
the model's declared `DEFDOSE`, and ferx has no such declaration — so the
compartment really is ambiguous rather than merely unstated. #1009 fixes the
*second* row (a float-formatted cell is now read as its integer) and makes the
third audible (`W_CMT_DEFAULTED`) rather than silently resolved.

Consumed by `tests/defdose_no_cmt_nonmem_anchor.rs`, ungated (`MAXEVAL = 0` on 10
subjects is sub-second, so it runs on every PR). Realised |Δ OFV| against NONMEM
on the two agreeing datasets: **4.084e-8**, relative 2.2e-10; the test's bound is
`5e-7`.

### Run it

From this directory, then move the output into `results/`:

```bash
for f in defdose_no_cmt defdose_cmt2 defdose_cmt2float; do nmfe76 "$f.ctl" "$f.lst"; done
../tools/nonmem-extract.py defdose_*.lst --out-dir results
mv defdose_*.tab defdose_*.ext defdose_*.phi results/
```

> **Run status — DONE (#1009), re-derived.** Each `.ctl` names **its own** dataset
> (`$DATA defdose_<case>.csv`) and its own `$TABLE FILE=`, so the loop above is the
> whole recipe and each run's `.nm.json` records which dataset produced it. That
> matters here more than usual: the three runs return the *same* OBJV by design, so
> without per-run filenames the committed evidence could not distinguish "the float
> dataset was run" from "the integer dataset was run twice" — and the float arm is
> the one the fix is about. An earlier revision of this anchor had exactly that
> hole (all three `$DATA data.csv`, no `data.csv` committed); it was caught in
> review and all three runs were re-executed from the committed files on NONMEM
> 7.6.0, each returning `-182.66670816329514`.
>
> The committed `.csv` files are the exact bytes NONMEM read (CRLF line endings
> included), so the ferx side is fed the same dataset and not a re-export of it.

## Slow-accumulation steady-state anchors (#908)

`ss_slow_advan1.ctl` / `ss_slow_advan2.ctl` — two evaluation-only runs pinning `SS=1` for a
**slowly-accumulating** model, the regime the existing `ss_cmt0` / `ss_cmt1` anchors cannot see.
Both use `CL = 0.1`, `V = 50` (t½ ≈ 347 h), `KA = 1` for the oral case, `AMT = 100` at `t = 0` with
`SS=1 II=12`, and observations at `t = 1, 4, 8 h`.

| case | ADVAN | what it pins |
|------|-------|--------------|
| `ss_slow_advan1` | 1 | 1-cpt IV, `λ·II = 0.024` — accumulation factor `1/(1 − e^{−0.024}) = 42.17` |
| `ss_slow_advan2` | 2 | the oral twin, so the depot's own periodic state is anchored too |

Why they exist: NONMEM's `ADVAN` steady state is the **exact** periodic closed form, so `PRED` at
`t = 0` for `ss_slow_advan1` is `84.337333295 = (100/50)/(1 − e^{−0.024})` to every printed digit.
ferx's analytical event-driven walk used to sum a truncated 50-cycle pulse train, which lands 29.4 %
below that — invisible to `ss_cmt0` / `ss_cmt1` (`CL = 5`, where the truncation residual is `1e-26`).
These two runs are what make the truncation observable cross-tool; `tests/nonmem_dose_compartment_anchor.rs`
asserts the walk, the default dispatch, and NONMEM all agree at `1e-9`.

### Run it

```bash
for f in ss_slow_advan*.ctl; do nmfe76 "$f" "${f%.ctl}.lst"; done
../tools/nonmem-extract.py ss_slow_advan*.lst --out-dir results
mv ss_slow_advan*.tab results/
```

> **Run status — DONE (#908).** Both runs executed on NONMEM 7.6.0 via `nmfe76`;
> `results/ss_slow_advan*.{nm.json,tab}` come from the committed `.ctl`.


## `TIME` in the structural readout (#1028)

ferx's `[scaling] y = <expr>` and NONMEM's `$ERROR IPRED = ...` are the same
object — the structural prediction handed to the residual error model, evaluated
once per observation record — and NONMEM has always had `TIME` in scope there. So
a response-versus-time readout translates line for line, which makes this the
right reference for the `TIME` built-in ferx restored in #1028.

| File | What it is |
|------|------------|
| `scaling_time_readout.ctl` | **NONMEM control** — `ADVAN13 TOL=9`, 1-cpt IV, `$ERROR IPRED = A(1)/V + BETA*TIME/(TIME + T50)`. |
| `scaling_time_readout.csv` | Dataset: one subject, 100 mg bolus into CMT 1, samples at 0.5–24 h. |
| `results/scaling_time_readout.{nm.json,tab}` | The committed NONMEM outputs (NONMEM 7.6.0). |
| `tests/scaling_time_readout_nonmem_anchor.rs` | The ferx twin + the comparison. |

Every `$THETA` is `FIX` and `$OMEGA 0 FIX` with `MAXEVAL=0`, so this is a pure
evaluation at known parameters (`CL = 5`, `V = 50`, `BETA = 3`, `T50 = 4`) — no
optimiser on either side.

### Run NONMEM

```bash
cd nonmem_anchor
nmfe76 scaling_time_readout.ctl scaling_time_readout.lst
```

### Run ferx (cross-check)

```bash
cargo test --test scaling_time_readout_nonmem_anchor
```

### Expected

| t (h) | NONMEM `IPRED` | `A(1)/V` alone | `BETA·t/(t+T50)` |
|------:|---------------:|---------------:|-----------------:|
| 0.5 | 2.2358 | 1.9025 | 0.3333 |
| 1.0 | 2.4097 | 1.8097 | 0.6000 |
| 2.0 | 2.6375 | 1.6375 | 1.0000 |
| 4.0 | 2.8406 | 1.3406 | 1.5000 |
| 8.0 | 2.8987 | 0.8987 | 2.0000 |
| 12.0 | 2.8524 | 0.6024 | 2.2500 |
| 24.0 | 2.7529 | 0.1814 | 2.5714 |

ferx reproduces the `IPRED` column to <1e-4 relative (NONMEM's table carries five
significant figures). The middle column is what a readout stuck at `TIME = 0`
would return — 1.18x off at the first sample and 15x off by 24 h — so the anchor
discriminates the bug by three orders of magnitude more than the tolerance.

## `SS=1` dose × ODE-accumulated hazard (#1210)

A joint PK-TTE model injects `d/dt(__chz_<cmt>)` — a pure integrator with no
elimination term — into the ODE system. [#1210](https://github.com/FeRx-NLME/ferx-core/issues/1210)
is that row being fed through steady-state equilibration along with the PK states:
the accumulator never reaches a steady state, it just counts up, so `H(0)` came out
holding the run-in's own hazard rather than 0.

This family is unusual in that **NONMEM has no native answer to compare against**, and
that is itself one of the committed runs.

### r1 — the negative result: native `SS=1` on the augmented system

`ss_chz_r1_{const,drug}.ctl` are the obvious control streams — the same three-compartment
system (`DEPOT`, `CENTRAL`, `CHZ`) with `SS=1, II=12` on the dose record, handed to
NONMEM's own steady-state routine. Both fail, and neither fails loudly enough to be safe:

| run | `A(3)` | outcome |
|-----|-------:|---------|
| `ss_chz_r1_const` (`BETA = 0`) | **−2.38842166E+07** at every record | `#OBJV: +INF` — the table is still written |
| `ss_chz_r1_drug` (`BETA = 0.5`) | — | `NUMERICAL DIFFICULTIES WITH STEADY STATE SOLUTION`, `PROGRAM TERMINATED BY OBJ`, `PRDERR` |

So "what NONMEM does here" is not an anchor: a NONMEM user has to gate the hazard
themselves. `H(0) = 0` is therefore a **ferx definition** — the cumulative hazard is
measured from the start of the subject's record — and the anchor below is the
construction that expresses that definition in NONMEM.

The const run is worth keeping precisely because it *does* produce a table. The PK
columns in it are fine (its `IPRED` agrees with r2's periodic steady state to 5e-7);
only `A(3)` is garbage. A reviewer reaching for the native stream would get numbers
back, and they would be wrong by seven orders of magnitude.

### r2 — the anchor: explicit gated pulse train

`ss_chz_r2_{const,drug,tdep}.ctl` replace `SS=1` with what it means: 51 doses at
0, 12, …, 600, with the hazard gated off until the last of them.

```
$PK   TREC = 600
$DES  GATE = 0
      IF (T.GE.TREC) GATE = 1
      DADT(3) = GATE*H0*EXP(BETA*CONCD)
```

At `T = 600` the PK is at its periodic steady state (trough `4.78896241`) and `A(3)`
restarts from zero — `8.1e-13` in the const run, i.e. integrator noise, which is the
run's own check that the gate holds. NONMEM `T = 600 + t` is ferx `t`, so `A(3)` at
601/604/608/612 is exactly ferx's `H(1/4/8/12)` after an `SS=1` dose at 0, and `IPRED`
at the same records is ferx's SS `PRED`.

Three arms, in the order that makes them trustworthy:

| File | What it is |
|------|------------|
| `ss_chz_r2_const.ctl` | `BETA = 0` — the hazard collapses to the constant `H0`, so `A(3)` must equal the closed form `H0·t`. This arm certifies the pulse-train construction; it needs no engine to check. |
| `ss_chz_r2_drug.ctl` | `BETA = 0.5` — the hazard rides `A(2)/V`. No closed form; this is the oracle for the part the const arm cannot see. |
| `ss_chz_r2_tdep.ctl` | drug × Gompertz baseline `EXP(GAM·(T−600))`, `GAM = 0.15`. The baseline is anchored on the record start, so it pins the model clock — the one quantity an SS run-in displaces. |
| `ss_chz_train.csv` | The 51-dose dataset the r2 streams run on (PK obs at 601/604/608, TTE record at 612). |
| `ss_chz_ss.csv` | The `SS=1, II=12` dataset — r1's input, and ferx's own (PK obs at 1/4/8, TTE record at 12). |
| `ss_chz_r3_{const,drug}.ctl` | The mid-record second-SS-dose anchor: one uninterrupted 56-dose train through `T = 660`, no SS record anywhere. |
| `ss_chz_train3.csv` | The 56-dose dataset the r3 streams run on (PK obs at 612/647.9/648.1/660, TTE record at 660). |
| `ss_chz_ss2.csv` | ferx's r3 twin: `SS=1` at `t = 0` **and** `t = 48`, with explicit doses at 12/24/36/60 between them. |
| `results/ss_chz_r{1,2,3}_*.{nm.json,tab}` | The committed NONMEM outputs (NONMEM 7.6.0). |
| `ss_chz_{const,drug,tdep}_fit.ferx` | The three ferx twins. r3 reuses `const` and `drug` unchanged and swaps only the records, which is what makes it a test of the dose semantics rather than of a second model. |

### Run NONMEM

```bash
cd nonmem_anchor
nmfe76 ss_chz_r2_const.ctl ss_chz_r2_const.lst
nmfe76 ss_chz_r2_drug.ctl  ss_chz_r2_drug.lst
nmfe76 ss_chz_r2_tdep.ctl  ss_chz_r2_tdep.lst
nmfe76 ss_chz_r3_const.ctl ss_chz_r3_const.lst
nmfe76 ss_chz_r3_drug.ctl  ss_chz_r3_drug.lst
```

`ss_chz_r1_{const,drug}.ctl` run the same way; they are committed for their failure,
not for their numbers.

### Run ferx (cross-check)

```bash
cargo test --test ss_chz_nonmem_anchor --no-default-features --features ci,survival
```

### Expected

`A(3)`, from `results/ss_chz_r2_*.tab`:

| NONMEM `T` | ferx `t` | `r2_const` (= `0.02·t`) | `r2_drug` | `r2_tdep` |
|-----------:|---------:|------------------------:|----------:|----------:|
| 601 | 1 | 0.02 | 1.50356118 | 1.66704849 |
| 604 | 4 | 0.08 | 17.4316438 | 24.8746770 |
| 608 | 8 | 0.16 | 24.5093214 | 41.1505197 |
| 612 | 12 | 0.24 | 26.1185123 | 48.0540176 |

`IPRED`, identical across all three arms (the PK does not depend on the hazard):

| ferx `t` | 1 | 4 | 8 | 12 |
|---|---:|---:|---:|---:|
| NONMEM `IPRED` | 10.2994688 | 10.4546754 | 7.14066685 | 4.78896241 |

Two things this table settles. The const arm landing on `0.02·t` to the printed digits
is what makes the other two believable — the train, the gate and the `T − 600`
alignment are all checked by a number computed without an integrator. And the `IPRED`
row was **already matched before the fix** (ferx `10.29946878 / 10.45467542 /
7.14066685`, 8 digits): the SS equilibration was doing the right thing for the PK
compartments all along, which localises #1210 to the accumulator row alone.

Before the fix ferx's `H` on this fixture was displaced by exactly its own `H(0)` —
`+12.000000` (const), `+1268.972` (drug), `+4.5360222e10` (tdep) at every record.

## r3 — a *second* `SS=1` dose, anchored without any SS record at all

r1 and r2 settle what an `SS=1` dose at the **start** of a record means. They cannot reach the
rule that separates #1210's fix from the issue's own suggested one — that a **later** `SS=1`
dose *keeps* the hazard accrued so far rather than zeroing it. It first looks un-anchorable:
r1 is precisely the measurement that NONMEM's SS routine cannot be handed this system.

The r2 construction generalises, and the generalisation needs no SS record on the NONMEM side.
A second `SS=1` dose at `t = 48`, on the regimen the subject is already at steady state under,
asserts exactly two things: the compartments re-equilibrate to that same periodic trough, and
the accumulated hazard is a fact about the record that survives the re-equilibration. **A
subject who has simply been dosed every 12 h without interruption satisfies both by
construction.** So `ss_chz_r3_{const,drug}.ctl` is one uninterrupted 56-dose train through
`T = 660`, same gate at `T = 600`, and ferx's `SS@0 + SS@48` must reproduce it record for
record.

The ferx twin (`ss_chz_ss2.csv`) therefore carries **explicit** doses at 12/24/36/60 alongside
the two `SS=1` records. That is not decoration: an `SS=1` dose means "the infinite past was
periodic *up to here*", not "keep dosing", so a twin without them decays from `t = 0` and reads
`PRED = 0.132` against the train's `4.837` at `t = 47.9`. The first draft of this anchor had
exactly that bug, and the `IPRED` control is what caught it.

| NONMEM `T` | ferx `t` | `r3_const` (= `0.02·t`) | `r3_drug` | `IPRED` |
|-----------:|---------:|------------------------:|----------:|--------:|
| 612   | 12   | 0.240 | 26.1185123 | 4.78896241 |
| 647.9 | 47.9 | 0.958 | 104.451859 | 4.83708578 |
| 648.1 | 48.1 | 0.962 | 104.501853 | 5.68812187 |
| 660   | 60   | 1.200 | 130.592562 | 4.78896241 |

`r3_drug` at `t = 12` reproducing r2's `26.1185123` is a free consistency check between the two
constructions. `IPRED` reading `4.83708578` just before the second dose and `4.78896241` at the
dose times is the non-degeneracy the dose-event rule requires: drug from the preceding interval
is genuinely present when that dose lands.

The discrimination is wide. Zeroing the accumulator at the second dose gives `0.002` and `0.240`
where the train says `0.962` and `1.200` — every record after `t = 48` short by `H(48)`.
Mutation-verified: with `restore_chz` writing `0.0` the arm fails at **99.8% relative
disagreement** on `H`.
The shape was right; only the origin was wrong.

---

## Parameter priors vs `$PRIOR NWPRI` (#254)

`prior_theta_null.{ctl,ferx}` · `prior_theta_nwpri.{ctl,ferx}` ·
`prior_theta_nwpri_centered.ctl` · test `the_prior_penalty_matches_nonmem_nwpri`
(`tests/parameter_priors.rs`)

Anchors the penalty ferx adds for an inline `prior(...)` against NONMEM's
`$PRIOR NWPRI`, on the warfarin dataset.

### The construction

The two engines do not agree on a priored objective by construction — they
disagree about parameterisation, about which normalisation constants the
objective carries, and about the optimizer path. Three choices remove all three:

- **Same coordinate.** Both sides write the model on the log scale
  (`CL = EXP(THETA(1) + ETA(1))`), and the ferx θ is declared with a *negative*
  lower bound so ferx packs it as the identity. Both engines then put a normal
  prior on the same number with the same mean and SD, and nothing rests on ferx's
  packing conventions.
- **Same point.** `MAXEVAL=0` / `maxiter = 0`. The quantity under test is the
  objective, not a minimizer's path to it.
- **A null control, run first.** Same model, no prior, both engines. If that
  disagreed, an agreeing prior term would only mean two compensating errors.

A third NONMEM run puts the prior mean *exactly on* `THETA(1)`. It reproduces the
null objective, which establishes that NWPRI — like ferx — omits the prior's
normalisation constant. That is what lets the absolute values be compared rather
than only their difference.

### Measured

| | NONMEM 7.5.1 | ferx |
|---|---|---|
| null (no prior) | 177.82632978040530 | 177.826330 |
| prior centred on θ | 177.826 (== null) | — |
| prior offset from θ | 177.94393305151641 | 177.943933 |
| **prior contribution** | **0.11760327111** | **0.117603** |

Worst realised disagreement **5.2e-8** (priored objective) and 2.2e-7 (null) —
both at the limit of the six decimals ferx's fit YAML prints, not a real gap. The
closed form is `((-2.0 + 1.89712) / 0.30)² = 0.117603266`, which both engines
reproduce, so the arm pins ferx against NONMEM *and* against arithmetic. The test
bound is 1e-6: two orders above the realised error, and far below the 1e-3 that
would let a dropped constant or a factor-of-two scale error through.

### Two NWPRI traps worth recording

- `NTHETA` / `NETA` must match the **estimation problem's** counts, not the
  number of parameters you actually want to prior. `NTHETA=1` on a three-θ model
  fails with `NOT ENOUGH INITIAL THETAS DEFINED FOR COMPUTATIONS: CHECK PRIORS`.
  The two θ not under test are given prior means equal to their own values (zero
  quadratic contribution) and a flat variance, so they cancel between the paired
  runs.
- `$THETAPV` must use the `BLOCK(n) FIX` form. Per-element `FIX` is rejected with
  `INPUTS SPECIFIED TO ROUTINE NWPRI ARE INAPPROPRIATE`, a message that names
  neither the offending record nor the reason.

### What this arm does *not* cover

The Ω prior. ferx puts a lognormal prior on the **variance** (a normal on
`½·ln(variance)`, its packed coordinate); NWPRI's Ω prior is an inverse-Wishart.
They are genuinely different priors, so there is no NONMEM run to difference
against — the Ω scale is pinned instead by the Tier-1 closed forms in
`src/estimation/priors_tests.rs`, including the variance-vs-`(sd)` differential
pair whose penalties must differ by exactly 4×. Anchoring Ω would need the
`$OMEGA 1 FIX` + `EXP(THETA(k))·ETA(1)` reparameterisation, which rests on FOCE's
marginal being invariant under a linear rescaling of η; that is a separate null
control and is not yet run.

## NPDE with a correlated `block_sigma` (#1733)

`compute_npde_npd` drew every simulated residual at the model's **declared**
`block_sigma` ρ, one row at a time. A fit that estimated ρ was scored at its
starting value, and a cross-endpoint pair as if its residuals were independent.
Each ferx twin declares ρ = 0.5 (free) and is scored at the fitted ρ; each NONMEM
stream FIXes the fitted ρ in `$SIGMA BLOCK(2)` and tables `NPDE NPD` with
`ESAMPLE=2000 SEED=1733 WRESCHOL` (the Cholesky decorrelation ferx uses).

| Arm | What is correlated | NONMEM | ferx twin | Data |
|---|---|---|---|---|
| A | `combined(PROP, ADD)` within one observation, fitted ρ = −0.9 | `npde_block_sigma_a.ctl` | `tests/fixtures/npde_block_sigma_a.ferx` | `npde_block_sigma_a.csv` |
| B | total / unbound pair across an `L2` record, fitted ρ = −0.8 | `npde_block_sigma_b.ctl` | `tests/fixtures/npde_block_sigma_b.ferx` | `npde_block_sigma_b.csv` |

Data: `simulate_npde_block_sigma_data.py` (stdlib), 30 subjects, two doses (the
second on residual drug). Results: `results/npde_block_sigma_{a,b}.{tab,nm.json,ext}`
from the `nonmem:7.6.0-anchor` image. `nm3`'s verdict line cannot parse a
`MAXEVAL=0` listing (no `OBJECTIVE FUNCTION VALUE WITHOUT CONSTANT`), so it exits 1
after a successful run. The anchor outputs are used directly (#OBJV A 217.0685,
B 179.2387).

Worst |Δ| against NONMEM (`tests/npde_block_sigma_nonmem_anchor.rs`, bounds 2×):

| Arm | ρ ferx draws at | NPD | NPDE |
|---|---|---|---|
| A | fitted −0.9 | **0.43894** | **0.28557** |
| A | declared 0.5 / 0 (controls) | 1.69 / 1.43 | 1.75 / 1.63 |
| B | fitted −0.8 | **0.11838** (`FREE = 0`) | **0.28835** |
| B | declared 0.5 / 0 (controls) | — | 2.55 / 1.73 |

Two measured results:

- **NONMEM's `$TABLE NPDE` simulation honours `L2`.** Its NPDE matches ferx's joint
  draw at the fitted ρ and disagrees with an independent one (1.73).
- **NONMEM's NPD on the second row of an `L2` record is not the row's marginal.**
  It tracks the partner row's score, and differs from ferx's by 2.13 at every ρ
  tried. ferx's NPD is the row's own marginal (Brendel/Comets). The test pins the
  gap, so a change toward NONMEM's convention has to be deliberate.

## Per-level standard errors of a θ level block (#1890)

`theta_level_values` gives each level of a bound θ level block a standard error. A
free level's is its `se_theta` entry. A `sum_to_zero_within` dependent level's is the
delta-method `sqrt(dᵀ C_g d)` over its study's free θ. NONMEM has no direct spelling of
a dependent level's SE, so the anchor **reparameterises**: the same contrast coded by
hand twice, with a different level dependent each time.

| Stream | Dependent level per study | Compared with ferx's |
|---|---|---|
| `level_se_a.ctl` | the last visit, ferx's own layout | free-level SEs; ferx is evaluated at this run's optimum |
| `level_se_b.ctl` | the first visit, so ferx's dependent level is a `THETA` | dependent-level SEs, against that `THETA`'s `$COV` SE |

Model: `level_se_mbma_fit.ferx`, `mbma_placebo` without the between-arm kappa (one
`ETA` on the study, `Y = IPRED + SE·EPS(1)` with `$SIGMA 1 FIX`, `$COV MATRIX=R` to
match ferx's default `R⁻¹`). Data: `level_se_mbma.csv`, the
`tests/data/mbma_placebo/mbma_placebo.csv` rows with an `@` header. Generated by a
short script from the ferx data, with level inits at 0.1 because NONMEM refuses a
zero initial `THETA`. Results: `results/level_se_{a,b}.{nm.json,ext,cov}`, `nm3` anchor
image. All three configurations agree to |ΔOFV| < 1e-6.

| | OFV | Worst relative SE gap |
|---|---|---|
| NONMEM (a) vs (b): delta method on (a)'s `.cov` against (b)'s `$COV` | 165.826023 / 165.826024 | 5.5e-5 (NONMEM's own floor) |
| ferx at (a)'s optimum vs NONMEM, 18 free levels | Δ < 1e-3 | **3.44e-3** |
| ferx at (a)'s optimum vs NONMEM (b), 6 dependent levels | | **4.22e-3** |
| the same, with the dependent rule reading the diagonal only (mutation) | | 0.70 |

The dependent-level gap is the size of the free-level one. So the rule adds nothing
measurable on top of the covariance step's own distance from NONMEM. The level θ are
bounded below by −50, so they are identity-packed and the packing Jacobian is 1
throughout. The log-packed path (`d = θ`) is pinned only inside ferx (U3's
log-packed FD arm and U2's bit-parity with `se_theta`), not by this anchor.
`tests/level_se_nonmem_anchor.rs` evaluates ferx at NONMEM (a)'s optimum
(`outer_maxiter = 0` plus the covariance step, Tier 2, 2.6 s in debug). It bounds both
gaps at 1e-2, 2.4× the worst (Linux aarch64 = macOS arm64 in every printed digit).

## SAEM additive mu-reference (#2540, #2544)

`level_se_a.ctl` with every `THETA` but TVE0 `FIX` at its own optimum, so only TVE0
and ω² are free and FOCEI is the exact likelihood (MLE 165.826023, `level_se_a`'s
objective). Each stream runs `METHOD=SAEM NBURN=150 NITER=250 SEED=12345`, then
`METHOD=1 INTER MAXEVAL=0` to score the SAEM estimate. Data: `level_se_mbma.csv`.
Results: `results/saem_additive_mu{,_inline,_nomu}.{ext,nm.json}`, `nm3` anchor image (arm64
agrees to 2e-7 with `MU_1` and 0.019 without).

| Stream | TVE0 | ω² | OFV at seed 12345 | OFV, seeds 12345, 2, 3, 7, 11 |
|---|---|---|---|---|
| `saem_additive_mu.ctl` (`MU_1 = THETA(1)`, `E0 = MU_1 + ETA(1)`) | 48.7575 | 5.164 | 165.826056 | 165.8260 – 165.8261 |
| `saem_additive_mu_inline.ctl` (`MU_1 = THETA(1)`, `BASE = MU_1 + PLA + ETA(1)`) | 48.7575 | 5.164 | 165.826056 | — |
| `saem_additive_mu_nomu.ctl` (`BASE = TVE0 + PLA + ETA(1)`) | 45.9293 | 13.30 | 171.417778 | 167.41 – 174.32 |

NONMEM is spelling-invariant: `saem_additive_mu_inline.ctl` (#2544) differs from
`saem_additive_mu.ctl` only in writing the mu-reference inline, and its final `.ext`
rows are bit-identical to it (SAEM objective 151.75461466519272, scored
165.82605565533083) on the anchor image, arm64 and arm64-nofma.

The ferx side is `saem_additive_mu.ferx` (`E0 = TVE0 + ETA_E0`, TVE0 bounded below by
0, so log-packed), `saem_additive_mu_inline.ferx` (folded into `BASE = TVE0 + PLAFIX +
ETA_E0`) and the control `saem_additive_mu_shared.ferx` (the inline line, with TVE0
also read in `[structural_model]` through a `+ 0*TVE0`: the same likelihood, but not a
mu-reference, since TVE0 no longer enters only through `BASE`), on
`saem_additive_mu.csv`: the same rows with the fixed level values as a `PLAFIX`
column. Over the same five seeds ferx gives 165.8260–165.8266 for the split spelling.
Before #2544 the inline spelling gave 168.54–172.76 (172.66 at seed 12345), what the
`_shared` control still gives; since #2544 it is mu-referenced and equals the split
spelling in every printed digit on all five seeds. Before #2540 the split spelling
gave the inline numbers too, since ferx took no additive mu-reference.
`tests/saem_additive_mu_nonmem_anchor.rs` (Tier 2, 3 s in debug) asserts the split
fit within 5e-3 of the MLE (8× the five-seed spread), TVE0 and ω² against
`saem_additive_mu.ctl` and `saem_additive_mu_inline.ctl`, the inline fit equal to the
split one, and the `_shared` control more than 1 above the MLE. On the
full 22-θ model NONMEM SAEM is not a reference: with 21 un-mu-referenced θ it
degenerates on every seed tried, mu-referenced or not.

## Canakinumab MBMA (#1913)

Bracis et al., CPT:PSP 2026;15:e70158, Case Study 2, final model r03: 9 studies, 15
arms, 140 ACR20 proportions. `mbma_canakinumab.ctl` is the NONMEM twin of
`tests/data/mbma_canakinumab/mbma_canakinumab.ferx`: κ written out as one `ETA` per
arm (`$OMEGA BLOCK(1) … SAME`) divided by `SQRT(NARM)`, residual SD `THETA(7)/SQRT(NARM)`
with `$SIGMA 1 FIX`, so the objective includes the same Jacobian ferx's
`weight =` does and the two OFVs compare directly.

**Data:** `tests/data/mbma_canakinumab/mbma_canakinumab.csv`, committed by permission
of the authors (source, licence and derivation in the `NOTICE.md` beside it). Copy it
next to the `.ctl` to run the anchor.

**Fit** (`nm3`, 2026-10-12): `MINIMIZATION SUCCESSFUL` with `PROBLEMS OCCURRED`,
`#OBJV = −277.86235425800453`; arm64 and arm64-nofma agree to 2e-9. ferx's converged
FOCE-I fit (Linux aarch64 = macOS arm64 in every printed digit): |ΔOFV| **3.7e-8**,
worst relative parameter error **1.19e-5** (ω²). The published Monolix SAEM estimates
are a different optimum — the exact likelihood, not FOCE's — 1.82 OFV above this one
on ferx's objective. At that published point ferx reproduces Monolix's linearised
−2LL 684.263422 to **3.9e-7** after adding back `Σ ln N_j` = 703.0047 and `n·ln 2π`.

**Standard errors.** NONMEM's `$COV MATRIX=R` is not the SE reference here: it gives
SE(T50_POP) = 0.110 where ferx gives 0.227 and the profile below gives 0.227, and
SE(B_T50_ADA) = 0.087 against 0.120. The reference is instead a NONMEM **profile**:
each parameter `FIX`ed at θ̂ ± δ, δ = SE_ferx/2, all others re-estimated (18 runs, `nm3`,
anchor image), and `SE = δ·√(2/(ΔOFV₋ + ΔOFV₊))`, the symmetric second difference.

| Parameter | ferx `R⁻¹` SE | ΔOFV₋ / ΔOFV₊ | profile SE | NONMEM `$COV` SE |
|---|---|---|---|---|
| EMAX_POP | 0.032993 | 0.2545 / 0.2406 | 0.033156 | 0.039931 |
| B_EMAX_ABA | 0.144107 | 0.3085 / 0.1946 | 0.143654 | 0.126369 |
| B_EMAX_ADA | 0.132640 | 0.2155 / 0.2723 | 0.134293 | 0.134237 |
| B_EMAX_CAN | 0.372044 | 0.2541 / 0.2425 | 0.373343 | 0.372701 |
| T50_POP | 0.226947 | 0.2545 / 0.2453 | 0.226998 | 0.110257 |
| B_T50_ADA | 0.120021 | 0.2463 / 0.2531 | 0.120086 | 0.086622 |
| ADD_ERR (SD) | 0.155422 | 0.2637 / 0.2373 | 0.155258 | 0.139667 |
| ω² BSV | 0.076222 | 0.3189 / 0.1949 | 0.075198 | 0.077372 |
| γ² KAPPA | 1.871683 | 0.4679 / 0.1586 | *(1.672, not quadratic)* | 1.871254 |

γ²'s profile is 3× asymmetric even at ±SE/2 (its SE exceeds the estimate), so it has
no curvature to read; the test compares γ² with the `$COV` SE instead. Worst
`|ln(SE_ferx/SE_ref)|` over the nine: **0.0135** (ω²). Several profile refits end
`TERMINATED` (rounding errors), which puts a few 1e-3 of noise on the ΔOFVs; the test
bound (0.03) is set above that, not at the realised gap. A first pass at δ = SE_ferx,
averaging one-sided SEs, gave ferx/profile ratios 0.94–1.00 on the θ; halving δ and
taking the symmetric difference moved them to 0.988–1.003, the convergence towards
`R⁻¹` the profile should show.
Run folders: `~/NONMEMruns/mbma_canakinumab/profile05_*` (δ = SE/2) and `profile_*`
(δ = SE).

## Within-arm residual correlation (#1081)

Directory `residual_correlation/`. Data: `napx1081.csv`, derived by `make_data.py`
from `data/mbma_naproxen.csv` (Boucher & Bennetts 2018, **CC BY-NC 4.0** — see
`data/mbma_naproxen.LICENSE`, which applies to this copy too): `DV` on the natural
scale (`DV·WPSE`), `L2` = arm (1..36), `VIS` = visit index within the arm, `T1..T5`
= the arm's visit times. `gen_ctl.py` writes the control streams; `oracle.py` is an
independent closed form of the same `−2LL` (the model is linear in η, so FOCE is
exact), which agrees with NONMEM to ≤ 2e-13 on every evaluation probe.

| Probe | ρ | NONMEM OBJ | ferx (`outer_maxiter = 0`) |
|---|---|---|---|
| `cs_r0` | 0 | −173.507683912 | −173.507683911 |
| `cs_p05` | 0.5 | −198.095096125 | −198.095096126 |
| `cs_m02` | −0.2 | −109.372389054 | −109.372389053 |
| `ar1_p05` | 0.5 | −202.052628694 | −202.052628695 |
| `ar1_m04` | −0.4 | −121.386775570 | −121.386775567 |
| `car_p08` | 0.8 | −181.691383297 | −181.691383296 |
| `car_p03` | 0.3 | −176.591803241 | −176.591803240 |

Worst `|Δ|` 2.8e-9 (the FOCE inner tolerance on η̂). `car_*` is `car1`,
`C_jk = ρ^|t_j − t_k|`: its Cholesky factor reads the arm's visit times `T1..T5`,
`L_jk = ρ^(t_j − t_k) · √(1 − ρ^(2(t_k − t_(k−1))))`, so `0 < ρ < 1` in the stream.

**Combined error** (`gen_comb.py`, `comb_*.ctl`): `Y = F + F·θ₉·RESP + WPSE·RESA` with
`θ₉ = 0.03`, each part mixed through the same Cholesky factor of `C(ρ)` from its own
`EPS` set, i.e. `R_jk = C_jk (f_j f_k θ₉² + w_j w_k)`; `METHOD=1 INTER MAXEVAL=0`. Here
`R` depends on `f(η)`, so the serial `∂R/∂f` enters the FOCEI inner search.

| Probe | ρ | NONMEM OBJ | ferx (FOCEI) |
|---|---|---|---|
| `comb_cs_r0` | 0 | −161.469171371 | −161.469171329 |
| `comb_cs_p05` | 0.5 | −189.777337517 | −189.777337456 |
| `comb_ar1_m04` | −0.4 | −130.742944154 | −130.742944113 |
| `comb_ar1_p05` | 0.5 | −189.944415907 | −189.944415889 |
| `comb_car_p03` | 0.3 | −164.480733698 | −164.480733720 |
| `comb_car_p08` | 0.8 | −179.360463309 | −179.360463338 |

Worst `|Δ|` 6.2e-8. Estimation (`METHOD=1`, every
θ and ω free, ρ from 0.3 — `car_est` from 0.5 — `$COV MATRIX=R`; all three
`MINIMIZATION SUCCESSFUL`):

| | NONMEM OBJ | NONMEM ρ̂ (SE) | ferx OBJ | ferx ρ̂ (SE) |
|---|---|---|---|---|
| `cs_est` | −199.734575 | 0.509450 (0.077592) | −199.734563 | 0.509389 (0.077557) |
| `ar1_est` | −205.932728 | 0.597282 (0.063339) | −205.932727 | 0.597276 (0.063273) |
| `car_est` | −195.027166 | 0.813375 (0.037249) | −195.027165 | 0.813378 (0.037137) |

ferx numbers are Linux aarch64, the reference platform (macOS arm64: −199.734574 /
0.509408 / 0.077553 and −205.932665 / 0.597259 / 0.063279), with `outer_ftol = 1e-10`,
`outer_xtol = 1e-8`; at the
default tolerances BOBYQA stops ~0.03 OFV short on this dataset's flat
TVEMAX / B_EMAX_FLARE ridge, and ferx scores NONMEM's own optimum at −199.734575.

Run folder: `~/NONMEMruns/ferx-1081-residual-correlation/`; every stream run with
`nm3` (NONMEM 7.6.0); `results/` holds the `anchor` build's `.ext` / `.nm.json`.

## The `TIME` individual parameters read (#1969)

`param_time_<case>.ctl`: a `$PK` step on `TIME` (`IF (TIME.GE.24)`) read at records whose
TIME as written and engine time sit on opposite sides of 24. NONMEM's `$PK` reads the TIME
as written. Before #1969 ferx read its internal clock, which is one ULP below the written
time at a record the reader moves to keep file order (#614, #1810), and shifted past the
previous period in a reset period that restarts `TIME`. 30 subjects each, FOCEI
(`METHOD=1 INTER`) fits by the `anchor` build (the arm64 builds agree to < 1e-8 OFV);
`$TABLE FORMAT=s1PE23.16`. ferx is evaluated at NONMEM's optimum (`maxiter = 0`) on a closed
form and an `[odes]` twin, `param_time_<case>_{analytic,ode}.ferx`, by
`tests/param_time_written_nonmem_anchor.rs`.

| case | data | reads `TIME` | NONMEM OBJ | ferx before (944ca32d) | ferx after |
|---|---|---|---|---|---|
| `moved` | trough at 24/48 listed before its dose | `CL` | −1018.2145288 | −11.291786 | −1018.2145288 |
| `pkonly` | `EVID=2` row at 24/48 listed before the dose | `CL` | −609.3845042 | −588.790560 | −609.3845042 |
| `reset` | `moved` + a second `EVID=4` period from `TIME 0` | `CL` | −2227.0626096 | +7572.676829 | −2227.0626096 |
| `control` | dose listed first (nothing moved) | `CL` | −626.4938747 | −626.493875 | −626.4938747 |
| `reset_f` | two periods, oral; `F1` read only at a dose | `F1` | −938.2909435 | +2436.046323 | −938.2909435 |
| `reset_seed` | two periods; `A_0(1) = BASE` re-seeded at the reset row | `BASE` | −455.4794675 | +466.222177 | −455.4794675 |

IV (or oral) 100 at 0/24/48 (`reset_f`, `reset_seed`: 0/24 per period), so every later dose
lands on residual drug. Worst `|ΔOFV|` over the twelve cells 1.7e-8 on Linux aarch64 (2.1e-8
on macOS arm64), worst relative `IPRED` gap against the `.tab` 2.2e-8 on Linux (7.4e-8 on
macOS). `reset_seed` fixes the step size (`THETA(4)
FIX`): `BASE` is read only at a period start, so no record identifies it. Its closed-form
twin (`param_time_reset_seed_analytic.ferx`, `[initial_conditions]`) came with #3140, which
lays the baseline down again at the reset as ADVAN1 does: `|ΔOFV|` 8.9e-9 on Linux x86_64,
against 801.8 before (the baseline dropped at the reset). Run folder:
`~/NONMEMruns/issue1969-param-time/` (`RUN.md`, generators `gen.py` / `gen2.py`).

## Profiled level blocks (#1065)

A `profile`d θ level block is not searched by the optimizer: ferx solves its levels at
every outer evaluation, by Newton on the total gradient with each EBE re-solved. NONMEM
has no such solve, so the anchor fits the **same model with every level a `THETA`**, and
ferx is evaluated at NONMEM's *structural* optimum only (TVE0, EMAX, ET50, Ω, Ω_IOV). ferx
then finds the 36 free levels itself. One evaluation therefore checks the profile solve,
the objective, the profiled `R` and the level SEs, against a reference that profiles
nothing.

`profile_mbma.ctl` / `profile_mbma_fit.ferx`, data `profile_mbma.csv`, all written by
`simulate_profile_mbma.py` (synthetic, fixed seed): 12 studies × 2 arms × 4 visits, ID =
study, `y = TVE0 + PLACEBO[study, visit] + κ_arm − TRT·EMAX·exp(η)·t/(t + ET50)`,
`weight = SE` (`Y = IPRED + SE·EPS(1)`, `$SIGMA 1 FIX`). The block is `sum_to_zero_within`:
each study's last visit is `−(sum of the other three)` in NONMEM, as ferx lays it out.
What the existing level-SE anchor (#1890) does not have, and this one does:

- **a κ on the block's rows**: the between-arm κ is an occasion `ETA` (`$OMEGA BLOCK(1)`
  + `SAME`), so the levels' GLS step goes through `C̃ = HΩHᵀ + R` with κ in `H`;
- **a prediction nonlinear in η**: `EMAX·exp(η)` on the drug arm, whose sensitivity
  varies by visit. A random effect whose sensitivity is the same on every row of a study
  is orthogonal to a within-study sum-to-zero contrast, so the EBE would not move with the
  levels and the frozen-EBE shortcut the solve avoids would be exact (measured on a
  first draft with `TVE0·exp(η)`: 1.8e-5 OFV).

NONMEM OBJ **101.911514106** (`anchor`); arm64 101.911514121. `$ESTIMATION … SIGL=12
NSIG=4` and `$COVARIANCE MATRIX=R SIGL=12`. `nm3` cannot run a `SAME` stream
(prsame.set), so both configs ran through `nmfe76` directly
(`~/NONMEMruns/ferx-1065-profile-mbma/`). Results: `results/profile_mbma.{nm.json,ext,cov,phi}`.

| | NONMEM | ferx (profiled, at NONMEM's structural point) | gap |
|---|---|---|---|
| OFV | 101.911514106 | 101.911514155 | 4.9e-8 |
| 36 free levels | `THETA4–39` | solved | ≤ 8.2e-6 NONMEM SEs |
| SE TVE0 / EMAX / ET50 | profile likelihood 0.3182 / 0.8692 / 0.5758 | 0.3175 / 0.8627 / 0.5788 | ≤ 7.5e-3 |
| SE, 36 free levels | `$COV` | profiled `R` level block | ≤ 4.0e-3 |
| SE, 12 dependent levels | delta method on `$COV` | delta method on the profiled `R` | ≤ 6.4e-3 |

**The structural SEs are compared with NONMEM's profile likelihood, not with its
`$COV`.** `$COV` here is a finite-difference `R`, and its accuracy follows the
estimation's precision; ET50 is weakly identified (34% RSE). The first run of this
stream used `SIGDIGITS=4`, and its `$COV` gave TVE0 / EMAX / ET50 = 0.311 / 0.804 /
**0.234**. At `SIGL=12` (the committed run, found in review of #2130) it gives 0.3125 /
0.8514 / 0.5232. The profile is the reference that does not move: NONMEM refits with
each THETA FIXed at its estimate ±δ and ±2δ, every other parameter re-estimated
(`results/profile_mbma_profiles.txt`, 15 objectives at `SIGDIGITS=4`, their centre row
the first run's OBJ). For ET50, ±0.1 and ±0.2 give 0.575 and 0.572, Richardson 0.576; an
incomplete re-estimation could only bias these low. ferx's unprofiled `R` at the same point
agrees with its profiled one to 4.7e-3 (`tests/profiled_levels.rs`, C1), so no remaining
gap is the profile's. The level SEs are compared with the `SIGL=12` `$COV`.

`tests/profiled_levels.rs` (Tier 2, evaluations only) holds the comparison:
ΔOFV < 2e-7, levels < 1e-4 SE, structural SEs < 2e-2, level SEs < 2e-2. Its
`profiled_levels_fits.rs` twin (`slow-tests`) fits from the model file's inits and lands
on NONMEM's OBJ.

**A2 from TVE0 = 55 (#2339).** `profile_mbma_tve0_55.ctl` is `profile_mbma.ctl` with only
the TVE0 / EMAX / ET50 inits changed, to 55 / 9 / 2.4. From TVE0 ≥ 52 ferx's first L-BFGS
step put TVE0 on its internal `1e-10` log-packing floor, where the packed gradient
`θ·∂OFV/∂θ` vanishes, and the fit stopped `converged: true` at OFV 273.848987, profiled and
unprofiled. The question was whether that is a second minimum of the model. It is not:
NONMEM reaches **101.911514161** from this start (`anchor`; arm64 101.911514127), 5.5e-8
from its own optimum above, and starts (55, 5, 1.2) and (55, 12, 3.2) land there too
(101.911514153, 101.911514135). NONMEM's objective at ferx's collapsed point (TVE0 = 0.001,
`MAXEVAL=0`) is 273.847933, the value ferx's TVE0 cut interpolates to there, so the
two engines agree on the object and differ only in the path. Run with `nmfe76` directly
(the `SAME` record again); results `results/profile_mbma_tve0_55.{nm.json,ext,cov,phi}`; the
investigation's other runs are in `~/NONMEMruns/issue2339-tve0-55/`. Its ferx twin is
`profiled_levels_fits.rs`, `a2_a_start_that_floors_tve0_reaches_nonmems_optimum`
(`slow-tests`), which pins this OBJ against A2's and fits from (55, 8, 2) and (52, 8, 2)
profiled and (55, 8, 2) unprofiled, each through the floor escape. A separate, genuine mode of
the model sits at OFV ≈ 104.68 with ω(ETA_EM) collapsed onto its variance rail: NONMEM
stops there (104.678188) when started from ferx's collapsed point, and ferx does
(104.677558) from that point with TVE0 reset to 1.

**A3, a bounded profiled block (#2112).** `profile_mbma_bound.ctl` is `profile_mbma.ctl`
with THETA24 (`PLACEBO[STUDY=7,TIME=4]`) `FIX`ed at 2.5: the exact object a profiled box
`(0.0, -10.0, 2.5)` holds there, since at the box-constrained optimum that level, and only
that one, sits on its upper bound (unbounded it goes to 2.83). A `FIX`ed THETA rather than
a bounded one, because what NONMEM does at a bounded THETA's edge is not the object under
test. NONMEM OBJ **102.484421356** (`anchor`); arm64 102.484421357. `nm3` cannot run a
`SAME` record (its `/tmp` copy of `nmfe76` misses `prsame.set`), so each image ran `nmfe76`
directly, from a folder holding the `.ctl` and `profile_mbma.csv`:
`docker run --rm -v "$PWD":/work -w /work nonmem:7.6.0-anchor bash -c "bash /opt/NONMEM/nm760/run/nmfe76 profile_mbma_bound.ctl profile_mbma_bound.lst"`
(and `nonmem:7.6.0-arm64` for the second image). Results:
`results/profile_mbma_bound.{nm.json,ext,cov,phi}`. ferx is handed NONMEM's structural optimum
with the block declared `(0.0, -10.0, 2.5) profile`; the bounded solve pins THETA24 at
exactly 2.5 itself and solves the other 35 free levels: ΔOFV 3.3e-8, levels within 2.6e-5
NONMEM SEs (`tests/profiled_levels.rs`,
`a_bounded_profiled_evaluation_reproduces_nonmem_with_the_level_fixed`). Its slow twin
(`profiled_levels_fits.rs`, A3) fits from the model file's inits and lands on this OBJ.
The same evaluation runs the covariance step, which holds THETA24 as NONMEM's `$COV` holds
the FIXed THETA (zero row): the free levels' SEs are NONMEM's to 3.4e-3 and the dependent
levels' delta-method SEs, over NONMEM's `.cov`, to 4.3e-3 (macOS arm64). The structural
SEs against this `$COV` (1.0e-2, 1.5e-2, 6.3e-2 on ET50) are printed, not asserted: A2
measured this `R` the imprecise side on ET50. `a_held_level_is_the_unprofiled_step_with_that_level_fixed`
ties them to ferx's unprofiled step with THETA24 `FIX`ed instead.

**A2-L, the profile under `METHOD=1 LAPLACE` (#2107).** `profile_mbma_laplace.ctl` is
`profile_mbma.ctl` with `$ESTIMATION METHOD=1 LAPLACE INTER` (and the `$PROBLEM` line);
nothing else changes. NONMEM OBJ **101.974094188** (`anchor`); arm64 101.974094158. That
is 0.0626 above A2's FOCEI optimum, so Laplace is live on this data. The anchor image's
run prints NONMEM's "PROBLEMS OCCURRED WITH THE MINIMIZATION" caveat (4.0 significant
digits); the covariance step succeeds on both images. Run with `nmfe76` directly, as A3.
Results: `results/profile_mbma_laplace.{nm.json,ext,cov,phi}`. The structural SEs' reference
is NONMEM's own LAPLACE profile likelihood, `results/profile_mbma_laplace_profiles.txt`
(12 LAPLACE fits with one THETA `FIX`ed at ±δ, ±2δ, the δ of A2, `SIGL=12 NSIG=4`; every
one `MINIMIZATION SUCCESSFUL`; runs in `~/NONMEMruns/ferx-2107-profile-laplace/profiles`),
not `$COV`, which is 1.0% / 1.9% / 6.7% below it on TVE0 / EMAX / ET50 (A2's ET50
imprecision again). ferx under `method = laplace` is handed NONMEM's structural optimum and
solves the 36 free levels: ΔOFV 1.5e-8, levels within 2.4e-5 NONMEM SEs, structural SEs
within 5.3e-4 of the profile likelihood, free / dependent level SEs within 3.0e-3 / 4.2e-3
of `$COV` (macOS arm64; `tests/profiled_levels.rs`, `a2_l_a_profiled_laplace_evaluation_reproduces_nonmem`).
Before #2538 ferx sat 9.03e-5 above NONMEM at that point, profiled and unprofiled alike:
the Laplace `½log|H|` took the proposal's jittered matrix. Its slow twin
(`profiled_levels_fits.rs`, A2-L) fits from (45, 8, 2), (45, 6, 2) and (40, 6, 2) and
lands 3.9e-8 below this OBJ, converged.

**A1, the level-SE anchor profiled.** The same file also evaluates
`level_se_mbma_fit.ferx` (#1890, above) with its block declared `profile`, at
`level_se_a`'s structural optimum, its 18 free levels solved by ferx: ΔOFV −1.1e-6 (ferx
below, NONMEM's levels being the end of a three-significant-digit fit), free-level SEs
within 2.2e-3 of (a), dependent ones within 2.8e-3 of (b) — inside the 3.4e-3 / 4.2e-3
the unprofiled anchor shows at the same point. Dropping the covariance step's
`D⁻¹BᵀCov(θ)BD⁻¹` term fails it.

**A-B1, a level block read by a binary predictor (#2562).** `profile_logit_b1_laplace.ctl`
codes `profile_logit_b1.ferx` with every level a `THETA` (each study's last visit
dependent, as ferx lays it out). Data `profile_logit_b1.csv`, written by
`simulate_profile_logit_b1.py` (synthetic, seed 2111, the draws A-B2 aggregates): 10
studies × 4 visits × 2 arms × 30 Bernoulli rows, ID = study, `LP = TVL + PLACEBO +
ETA(1) + EMAX·TRT`. The level changes at every visit and `TRT` between the arms of one
study, so each record is read at its own level and arm. `$ESTIMATION METHOD=COND LAPLACE
LIKE … SIGL=12 NSIG=4`: `MINIMIZATION SUCCESSFUL`, 4.0 significant digits. `$COV` runs but
reports the S matrix algorithmically singular — a sum of 10 per-study outer products, rank
≤ 10 against 33 parameters — so the anchor pins the objective only. Run with `nm3`
(`~/NONMEMruns/ferx-2111-profile-logit/committed/b1/`). Results:
`results/profile_logit_b1_laplace.{nm.json,ext,phi}`.

| | OBJ |
|---|---|
| NONMEM, anchor image | 3092.1034924813175 |
| arm64 / arm64-nofma | 3092.1034924742189 / 3092.1034924760779 |
| an independent Python Laplace at the same point | 3092.1034924799 |
| ferx at NONMEM's optimum, `laplace` / `focei` / `foce`, ΔOFV | −1.4e-9 each |
| ferx **profiled** at NONMEM's structural point, levels solved, each method (#2111) | −4.5e-9 each; levels within 7.0e-6 |
| ferx profiled fit from the inits, `laplace` (`slow-tests`) | −9.2e-9 |

ferx is handed all 32 θ and Ω and evaluates once (`tests/binary_logit_levels.rs`, Tier 2),
on the exact discrete η-Hessian. FOCE and FOCEI give the Laplace objective on a binary row
(#2437), so all three match the one NONMEM run. An earlier run of the same stream at
`SIGDIGITS=6` ended `ERROR=134` 9.8e-8 higher.

The same anchor holds the profiled block (#2111): ferx is handed TVL, EMAX and Ω only and
solves the 30 free levels itself through the predictor's implicit logit link, on the
adjoint's exact Newton matrix (no finite-difference warning, which the test asserts).

**A-B1-probit, a probit link (#2603).** `probit_b1_laplace.ctl` codes `probit_b1.ferx`
(the A-B1 layout above, every level a `THETA`) with `P = PHI(LP)`. Data `probit_b1.csv`,
written by `simulate_probit_b1.py` (synthetic, seed 2603): 10 studies × 4 visits × 2 arms ×
30 Bernoulli rows, ID = study, drawn under `P = Φ(LP)` with TVL −0.3, EMAX 0.6, SD(η) 0.3,
so the arm-visit probabilities run from 0.17 to 0.87. `$ESTIMATION METHOD=COND LAPLACE LIKE
… SIGL=12 NSIG=4`: `MINIMIZATION SUCCESSFUL`, 4.3 significant digits; `$COV` reports S singular, as for A-B1.
`probit_b1_tail.ctl` evaluates the same model (`MAXEVAL=0`) at TVL = −2.8, every level 0,
where most records sit near `Φ = 3e-3`. Run with `nm3`
(`~/NONMEMruns/ferx-2603-probit/`); the arm64 images land 2.4e-8 below it on the fit. Results:
`results/probit_b1_{laplace,tail}.{nm.json,ext,phi}`.

| | at NONMEM's optimum | at the tail point |
|---|---|---|
| NONMEM, anchor image | 3019.7507361661319 | 3882.8338506867021 |
| independent Laplace with an exact `Φ` (`laplace_b1_check.py`) | 3019.7507340385255 | 3882.8338559211643 |
| ferx `laplace` / `focei` / `foce` − exact `Φ` | 1.4e-12 each | 2.3e-12 each |
| ferx − NONMEM | −2.13e-6 | +5.23e-6 |
| ferx **profiled** at NONMEM's structural point − NONMEM | −2.16e-6; levels within 1.24e-5 | — |

ferx numbers are macOS arm64 and Linux aarch64 (`tools/linux-test.sh`) alike, in every printed digit
but the tail point's exact-`Φ` gap (2.3e-12 / 2.7e-12).

**The ferx–NONMEM gap is NONMEM's `PHI`.** The same `laplace_b1_check.py` reproduces the
logit twin A-B1 to −1.41e-9, so it computes NONMEM's objective; with an exact `Φ` it lands
on ferx, not on NONMEM. `probit_phi_probe.ctl` tabulates `PHI(X)` at 25 points
(`results/probit_phi_probe.tab`): against `erfc` it is off by 1e-8 to 3e-6 relative for
|x| ≤ 2 (3.1e-6 at −2), 2.3e-6 at −2.5, 5e-5 at −3, 4.7e-4 at −4 and 1.0e-2 at −8. So the anchor holds ferx
to the exact-`Φ` objective at 1e-10 and to NONMEM at 2e-5, with 4× headroom over the
larger measured gap. Scoring the same point under the logit link moves the objective by
37.7, which neither bound could miss. A NONMEM probit model whose predictor reaches the
lower tail inherits that error, and ferx will not reproduce it: below about −3 the two
differ by more than NONMEM's printed precision.

**A-B2, a profiled block through a logit link (#2111).** `profile_logit_b2_focei.ctl` and
`profile_logit_b2_laplace.ctl` code `profile_logit_b2.ferx` with every level a `THETA`
(each study's last visit dependent, as ferx lays it out). Data `profile_logit_b2.csv`,
written by `simulate_profile_logit_b2.py` (synthetic, seed 2111): 10 studies × 4 visits ×
2 arms, ID = study, DV the observed proportion of 30 Bernoulli draws per arm-visit, and
`Y = 1/(1 + EXP(−LP)) + EPS(1)` with `LP = TVL + PLACEBO + ETA(1) + EMAX·TRT`. Both the
block and the study `ETA` sit inside the link, so the prediction is nonlinear in both and
the profile solve's least-squares matrix no longer applies; ferx takes the adjoint's exact
Newton matrix there. The arm-visit probabilities run from about 0.2 to 0.8, so the link
is live on every row. `$ESTIMATION … SIGL=12 NSIG=4`, `$COVARIANCE MATRIX=R SIGL=12`, both
`MINIMIZATION SUCCESSFUL` (4.1 / 4.5 significant digits) with the covariance step complete.
Run with `nm3` (`~/NONMEMruns/ferx-2111-profile-logit/committed/`). Results:
`results/profile_logit_b2_{focei,laplace}.{nm.json,ext,cov,phi}`.

| | FOCEI (`METHOD=1 INTER`) | LAPLACE (`METHOD=1 LAPLACE INTER`) |
|---|---|---|
| NONMEM OBJ, anchor image | −344.413016237 | −344.385100318 |
| arm64 / arm64-nofma | −344.413015951 | −344.385100494 |
| ferx profiled at NONMEM's structural point, ΔOFV | −7.1e-8 | −2.0e-7 |
| 30 free levels, solved by ferx | ≤ 9.5e-5 NONMEM SEs | ≤ 1.8e-4 NONMEM SEs |
| free-level SEs vs `$COV` | ≤ 4.1e-5 | ≤ 1.5e-5 |
| TVL / EMAX SEs vs `$COV` | 2.7e-5 / 1.9e-5 | 2.4e-5 / 4.8e-6 |
| ferx profiled fit from the inits (`slow-tests`), ΔOFV | −7.5e-8 | −2.1e-7 |

ferx is handed TVL, EMAX, Ω and σ and solves the 30 free levels itself
(`tests/profiled_logit_levels.rs`, Tier 2), every level gradient and Newton matrix on the
adjoint; ferx sits below NONMEM both times, whose levels are the end of a 4.1 / 4.5
significant-digit fit. `$COV` at `SIGL=12` is precise here, so the structural SEs are
compared with it directly. The same file's `slow-tests` twin fits from the model file's
inits and lands on each OBJ. Numbers are macOS arm64; the Linux run agrees.

## Concentration-QTc (#3163)

The models of `docs/examples/concentration-qtc.qmd`. **Data:** PhysioNet ECGRDVQ
(Johannesen et al., *Clin Pharmacol Ther* 2014;96:549; doi:10.13026/C2HP45), licensed
under the [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/).
`cqtc_eq1_dofetilide.csv`, `cqtc_eq1_verapamil.csv` and `cqtc_dd_dofetilide.csv` are
aggregates derived from `SCR-002.Clinical.Data.csv` (v1.0.0) by `cqtc_prep.R`
(triplicate-mean QTcF, period-baseline change, placebo matching; the script's header
lists every step). Verapamil concentrations are in units of 100 ng/mL, so one set of
initial estimates serves both drugs.

**Engines:** NONMEM 7.5.1 (`pharma_ai_r:issue-230` image, `nmfe75`, 2026-12-01), results
in `results/cqtc_*.{ext,cov,phi,nm.json}`; nlme 3.1.168 under R 4.5.3 (`cqtc_nlme.R`,
`method = "ML"`). Every model is linear in η with additive error, so the FOCE objective is
the exact −2 log-likelihood in all three engines. NONMEM needs `SLOW`: plain `METHOD=1`
stops at iteration 0 with `NUMERICAL HESSIAN OF OBJ. FUNC. FOR COMPUTING CONDITIONAL
ESTIMATE IS NON POSITIVE DEFINITE`. Every run ends `ROUNDING ERRORS (ERROR=134)` at the
optimum (gradients ≤ 6e-3). A `$OMEGA BLOCK` initial covariance of exactly 0 stayed at
0 in NONMEM (verapamil then sat 2.2 OFV above the optimum), hence the −1.

| | OFV ferx / NONMEM / nlme | ΔΔQTcF at GM Cmax, 90% CI (ferx) |
|---|---|---|
| Eq. 1 dofetilide (2.71 ng/mL) | 3700.2346 / 3700.2346 / 3700.2346 | 71.1 (65.0–77.3) ms |
| Eq. 1 verapamil (113.6 ng/mL) | 3090.9101 / 3090.9109 / 3090.9100 | 4.4 (1.2–7.5) ms |
| ΔΔQTcF dofetilide (2.71 ng/mL) | 2028.7943 / 2028.7943 / 2028.7943 | 73.7 (67.6–79.7) ms |

Evaluated at NONMEM's estimates, ferx reproduces its OFV to 4e-8 and its CI to 5e-6 ms
(Tier 2); fitted from the inits, it reaches nlme's optimum (θ, Ω, σ² to 2.5e-5 relative)
(`slow-tests`). Tolerances and the expected-vs-observed-information gap to nlme's CI are
in `tests/cqtc_nonmem_anchor.rs`.
