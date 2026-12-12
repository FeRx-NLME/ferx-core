# Multiple Dosing (ADDL Column)

This example shows how the `ADDL` and `II` dataset columns are used to represent multiple-dose designs without repeating every dose row. The complete model file is [`examples/warfarin_addl.ferx`](https://github.com/FeRx-NLME/ferx-core/blob/main/examples/warfarin_addl.ferx).

## When to use

Use `ADDL` / `II` when: - Subjects receive multiple doses on a regular schedule and you do not want to list every dose row explicitly - You are converting a NONMEM dataset that already uses `ADDL` / `II` - TAD should reset at every dose event (ferx expands ADDL internally, so TAD is always relative to the most recent expanded dose)

## Dataset

The dataset (`data/warfarin_addl.csv`) has one explicit dose row per subject followed by observation rows:

``` csv
ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,II,ADDL
1,0,.,1,100,1,0,1,24,6
1,0.5,4.90,0,.,1,0,0,0,0
1,1.0,8.21,0,.,1,0,0,0,0
...
```

`ADDL=6` with `II=24` means the dose at TIME=0 is followed by 6 additional doses at TIME=24, 48, 72, 96, 120, and 144 h — 7 daily doses total. The engine expands these internally; no model changes are needed.

## Model file

This is the contents of [`examples/warfarin_addl.ferx`](https://github.com/FeRx-NLME/ferx-core/blob/main/examples/warfarin_addl.ferx):

    [parameters]
      theta TVCL(0.2, 0.001, 10.0)
      theta TVV(10.0, 0.1, 500.0)
      theta TVKA(1.5, 0.01, 50.0)

      omega ETA_CL ~ 0.09
      omega ETA_V  ~ 0.04
      omega ETA_KA ~ 0.30

      sigma PROP_ERR ~ 0.02 (sd)

    [individual_parameters]
      CL = TVCL * exp(ETA_CL)
      V  = TVV  * exp(ETA_V)
      KA = TVKA * exp(ETA_KA)

    [structural_model]
      pk one_cpt_oral(cl=CL, v=V, ka=KA)

    [error_model]
      DV ~ proportional(PROP_ERR)

    [derived]
      KE     = CL / V
      T_HALF = 0.6931472 / KE

      DAY    = floor(TAFD / 24) + 1

      CMAX        = max(IPRED)
      CMIN_TAU    = min(IPRED, window=24, anchor=0, step=0.1)
      CMIN_LATE   = min(IPRED, TAD > 20)
      AUC_TAU     = integral(IPRED, window=24, anchor=0, step=0.1)

    [output]
      CL V KA

    [fit_options]
      method  = foce
      maxiter = 300

`CMIN_TAU` reads the model’s prediction on a `0.1` h grid over each 24 h dosing interval and gives each row the lowest predicted level of its own interval: at steady state the level just before the next dose, including the expanded `ADDL` doses, which have no record. The first interval of this oral model reads `0`, the empty central compartment at the first dose. It does not depend on where the trough samples sit or on their record order. The row filter `min(IPRED, TAD < 1e-10)` is narrower: `TAD` resets to 0 at each expanded dose, but it catches a sample at a dose time only when the dose comes first, and misses a sample just ahead of an implied dose whose computed time rounds above it (`3·0.1 > 0.3`). See [`[derived]` filters](../model-file/derived.llms.md#on-the-model-grid-step-window).

## Time-varying covariates across an ADDL train

An implied dose has no record of its own, so no row’s covariates belong to it. Like NONMEM, ferx evaluates the implied dose’s individual parameters at the **governing record**, the first record at or after the dose time. Records are ordered by `TIME`, then by file order, and a record of any `EVID` counts. From that record the dose takes:

- its covariates, `TIME` and occasion;
- its bioavailability `F`;
- its modelled infusion duration `D{n}` (`RATE=-2`).

The **lag** is the exception. An implied dose keeps the lag of the row that carried `ADDL`, evaluated at that row’s covariates and `TIME`. This applies to both kinds of lag: the compartment lag (`lagtime`, NONMEM’s `ALAG`) and a route’s own lag, `first_order(ka=…, lag=L)`. A first-order route lagged by `L` with constant `KA` is a depot dosed with `ALAG = L`, so the two follow the same row. Before [\#2367](https://github.com/FeRx-NLME/ferx-core/issues/2367), ferx read the route lag at the governing record. Only the lag itself follows the parent row: in `first_order(ka=L, lag=L)` the implied dose reads `ka` at the governing record, as NONMEM reads `KA` there ([\#2873](https://github.com/FeRx-NLME/ferx-core/issues/2873)). A dose implied after the subject’s last record has no governing record, so it keeps the parent row’s values for everything.

**A modelled infusion rate `R{n}` (`RATE=-1`) on an implied dose still differs from NONMEM.** NONMEM re-reads `R1` on every advance, so the rate follows the record that ends each advance. ferx fixes the rate when the dose starts ([\#2332](https://github.com/FeRx-NLME/ferx-core/issues/2332)).

So a dose row at `TIME 0` with `ADDL=2, II=12`, followed by an observation at `TIME 14` where `WT` changes, gives the dose at 12 the `WT` and `F` of the record at 14 and the lag of the row at 0. Before \#1909 every implied dose used the parent row’s values, which differs from NONMEM whenever a covariate changes along the train. The NONMEM comparison is `addl_tie`, `addl_f`, `addl_lag`, `addl_ftime`, `addl_lagt`, `addl_dx` and `addl_dt` in [`nonmem_anchor/`](https://github.com/FeRx-NLME/ferx-core/tree/main/nonmem_anchor). `addl_lag` also has a twin that writes its `ALAG1` as a route lag.

## Running the fit

``` bash
ferx examples/warfarin_addl.ferx --data data/warfarin_addl.csv
```

Or via the Rust API:

``` rust
let result = fit_from_files("examples/warfarin_addl.ferx", "data/warfarin_addl.csv")?;
```

## Interpreting output

The sdtab includes the standard diagnostics plus the derived columns:

    ID,TIME,DV,PRED,IPRED,CWRES,IWRES,EBE_OFV,N_OBS,TAFD,TAD,KE,T_HALF,DAY,CMAX,CMIN_TAU,CMIN_LATE,AUC_TAU,CL,V,KA

`DAY` cycles 1, 2, … across dosing intervals; `CMAX` and `AUC_TAU` are per-subject aggregates broadcast to all observation rows.

## Tips

- **`ADDL` with `II`**: `ADDL` is the number of *additional* doses after the one on the record. Total doses = 1 + ADDL.
- **Dose timing**: expanded dose times are `TIME + k * II` for `k = 1, ..., ADDL`. All must be before the first observation that needs them.
- **Analytical superposition**: the analytical 1-cpt and 2-cpt solvers handle ADDL via superposition; no `[odes]` block is needed for standard compartment models.
- **ODE models with ADDL**: the ODE solver handles ADDL by replaying the expanded dose sequence. Ensure that `II` is large enough that the ODE state between doses does not need mid-interval resets.
