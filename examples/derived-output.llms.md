# Derived Columns and Output

This example demonstrates the `[derived]` and `[output]` blocks, which add post-fit computed columns and individual PK parameter columns to the sdtab. The complete model file is [`examples/warfarin_derived.ferx`](https://github.com/FeRx-NLME/ferx-core/blob/main/examples/warfarin_derived.ferx).

## When to use

Use `[derived]` when you need columns in the sdtab that are not observations or predictions — for example, elimination half-life, NCA metrics (AUC, Cmax), or dosing-day labels. Use `[output]` when you want individual parameter estimates (CL, V, …) or covariates echoed directly into the sdtab alongside diagnostics.

## Model file

This is the contents of [`examples/warfarin_derived.ferx`](https://github.com/FeRx-NLME/ferx-core/blob/main/examples/warfarin_derived.ferx):

    # One-compartment oral PK model (warfarin) with [derived] and [output]
    #
    # Demonstrates post-fit column computation on single-dose data
    # (data/warfarin.csv):
    #   - per-row values and per-subject exposure metrics via [derived]
    #   - individual parameters echoed into the sdtab via [output]
    # For multi-dose windows (dosing day, AUC per dosing interval, trough via
    # TAD) see examples/warfarin_addl.ferx.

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

    [fit_options]
      method     = foce
      maxiter    = 300
      covariance = true

    [derived]
      # Per-row: elimination rate and half-life
      KE     = CL / V
      T_HALF = 0.6931472 / KE

      # Subject-level aggregates (one scalar per subject, repeated across rows)
      CMAX    = max(IPRED)
      TMAX    = tmax(IPRED)
      CTROUGH = min(IPRED, TIME > 12)

      # AUC over the first 120 h from the predicted curve
      AUC_0_120 = integral(IPRED, from=0, to=120)

      # DV-based AUC (observation times only -- no interpolation)
      AUC_DV_120 = integral(DV, from=0, to=120)

    [output]
      CL V KA

Key points:

- **`[derived]`** expressions are evaluated for each observation row after the fit. They can reference individual-parameter names (`CL`, `V`), theta names (`TVCL`), eta names (`ETA_CL`), covariate names, `IPRED`, `PRED`, `DV`, `TAFD`, `TAD`, and `TIME`.
- **Per-row** expressions like `KE = CL / V` produce one value per observation.
- **Aggregate** expressions (`max`, `min`, `tmax`) produce one value per subject, broadcast to all of that subject’s observation rows.
- **Integral** expressions compute AUC. Use `from=/to=` for a fixed window or `window=` for periodic (per-dose) AUC. A `step=` argument causes evaluation on a uniform grid (useful for time-above-threshold or dense AUC). This example uses `from=/to=` only; `window=` and `step=` appear in [Multiple dosing](../examples/multiple-dosing.llms.md).
- **`[output]`** echoes individual parameters (`CL V KA`) and covariates as additional sdtab columns. Derived columns (from `[derived]`) are already written automatically — no need to list them again in `[output]`.

## Running the fit

``` bash
ferx examples/warfarin_derived.ferx --data data/warfarin.csv
```

Or via the Rust API:

``` rust
let result = ferx_core::fit_from_files(
    "examples/warfarin_derived.ferx",
    Some("data/warfarin.csv"),
    None, // covariate columns: read from the model
    None, // fit options: the defaults
)?;
// The [derived] and [output] columns of subject i: result.subjects[i].extra_columns
// (the CLI also writes them to the sdtab CSV)
```

## Interpreting output

The sdtab gains extra columns after the mandatory minimum (`ID, TIME, DV, PRED, IPRED, …`):

    ID,TIME,DV,PRED,IPRED,CWRES,IWRES,EBE_OFV,N_OBS,TAFD,TAD,KE,T_HALF,CMAX,TMAX,CTROUGH,AUC_0_120,AUC_DV_120,CL,V,KA

Subject-level aggregates (`CMAX`, `TMAX`, `AUC_0_120`, etc.) repeat the same value on every observation row for a given subject, making them easy to join to per-subject summaries.

## Tips

- **Sequential scoping**: a derived expression may reference any derived name defined earlier in the same `[derived]` block. `T_HALF = 0.6931472 / KE` is valid because `KE` is defined one line above.
- **AUC step size** (not used in this example; see [Multiple dosing](../examples/multiple-dosing.llms.md)): `step=0.1` (6-minute grid) is sufficient for most PK curves. Reduce to `step=0.01` only if the half-life is very short relative to the dosing interval.
- **Trough per dosing interval** (multiple dosing, as in [Multiple dosing](../examples/multiple-dosing.llms.md)): `min(IPRED, window=II, step=0.1)` reads the level just before each next dose on the model grid, whatever the record order. The row filter `min(IPRED, TAD < 1e-10)` catches a dose-time sample only when the dose record comes first; a trough listed before its dose reads the time since the previous dose and is missed.
- **Covariate shadowing**: listing a covariate name in `[derived]` replaces the raw covariate with your computed value. A `W_DERIVED_COVARIATE_SHADOW` warning is emitted; this is intentional if you want a transformed covariate in the sdtab.
- Names that clash with mandatory sdtab columns (`ID`, `TIME`, `DV`, `PRED`, `IPRED`, `CWRES`, `IWRES`, `EBE_OFV`, `N_OBS`, `TAFD`, `TAD`, `CENS`, `OCC`, `CMT`) are rejected at parse time.
