# Data Selection (IGNORE / ACCEPT)

This example shows the `[data_selection]` block, which filters dataset rows at read time without modifying the CSV. The complete model file is [`examples/warfarin_data_selection.ferx`](https://github.com/FeRx-NLME/ferx-core/blob/main/examples/warfarin_data_selection.ferx).

## When to use

Use `[data_selection]` when you want to: - Exclude observations below a lower limit of quantification (LLOQ surrogate) - Restrict the analysis to a specific study part, occasion, or compartment - Mirror a NONMEM `$DATA IGNORE=` or `ACCEPT=` statement in the model file instead of pre-processing the data

## Model file

This is the contents of [`examples/warfarin_data_selection.ferx`](https://github.com/FeRx-NLME/ferx-core/blob/main/examples/warfarin_data_selection.ferx):

    # One-compartment oral PK model (warfarin) with data-selection filtering

    [parameters]
      theta TVCL(0.134, 0.001, 10.0)
      theta TVV(8.1, 0.1, 500.0)
      theta TVKA(1.0, 0.01, 50.0)

      omega ETA_CL ~ 0.07
      omega ETA_V  ~ 0.02
      omega ETA_KA ~ 0.40

      sigma PROP_ERR ~ 0.01 (sd)

    [individual_parameters]
      CL = TVCL * exp(ETA_CL)
      V  = TVV  * exp(ETA_V)
      KA = TVKA * exp(ETA_KA)

    [structural_model]
      pk one_cpt_oral(cl=CL, v=V, ka=KA)

    [error_model]
      DV ~ proportional(PROP_ERR)

    [data_selection]
      # Drop observations below a surrogate LLOQ of 1.0 mg/L.
      ignore = DV < 1.0

    [fit_options]
      method   = foce
      maxiter  = 300

The `[data_selection]` block accepts two optional directives:

| Key               | Effect                                              |
|-------------------|-----------------------------------------------------|
| `ignore = <expr>` | Drop any row for which `<expr>` evaluates to true   |
| `accept = <expr>` | Keep only rows for which `<expr>` evaluates to true |

Only one of `ignore` / `accept` may be specified per model.

The filter expression can reference any column in the dataset (`DV`, `TIME`, `OCC`, `CMT`, covariates, …). Dose rows (`EVID = 1`) are filtered like any other row: a dose row that matches an `ignore` rule, or fails an `accept` rule, is dropped and counted as an excluded dose in the exclusion summary. A subject left with observations but no dose gets a warning that its predictions will be undefined.

The example’s `ignore = DV < 1.0` keeps the doses only because their `DV` is missing (`.`), and a comparison on a missing cell never matches. If your dose rows carry `DV = 0`, guard the rule with `ignore = EVID == 0 && DV < 1.0`; see [Missing and unreadable cells](../model-file/data-selection.llms.md#missing-and-unreadable-cells).

## Running the fit

``` bash
ferx examples/warfarin_data_selection.ferx --data data/warfarin.csv
```

Or via the Rust API:

``` rust
let result = fit_from_files("examples/warfarin_data_selection.ferx", "data/warfarin.csv")?;
println!("Excluded observations: {:?}", result.warnings);
```

## Interpreting output

The console summary reports how many observations were excluded:

    Data: 32 subjects, 192 observations (12 excluded by data_selection)

Excluded rows do not contribute to the OFV, EBE optimisation, or sdtab output. An excluded dose row is removed from the subject’s dose history, so later predictions no longer include it.

## Tips

- **Prefer `ignore` for LLOQ exclusion** — `ignore = DV < lloq` is the direct analogue of NONMEM `IGNORE=(DV.LT.lloq)`.
- **Standard column names are case-insensitive** — `ignore = dv < 1.0` and `ignore = DV < 1.0` are equivalent. A covariate column reads the header spelt as written, else its one all-upper- or all-lower-case spelling ([Supported columns](../model-file/data-selection.llms.md#supported-columns)).
- **Combine with `[data_selection]` for study-design subsets**: `accept = OCC == 1` restricts the fit to the first occasion without touching the data file.
- **Dose rows are filtered too**: a rule meant for observations can remove doses. Restrict it with `EVID == 0 && …` when it should touch observations only. An `accept` rule keeps only the rows it matches, doses included, so `accept = OCC == 1` also drops the doses of later occasions.
- **LOQ-censored observations**: if you use the M3 method (`[fit_options] bloq = m3`) alongside `[data_selection]`, set the filter so censored rows (`CENS != 0`) are *not* excluded — the M3 likelihood uses them. Use a tighter filter or remove the `ignore` entirely and rely on M3 alone.
