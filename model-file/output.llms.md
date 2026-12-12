# Output Columns (`[output]`)

> **Maturity: beta** — see [Feature Maturity](../maturity.llms.md) for what this means.

The optional `[output]` block lists additional columns to include in the sdtab beyond the mandatory minimum. Each entry is a bare name, one or more per line (whitespace or newlines between names).

    [output]
      WT AGE SEX
      CLi

## What can be listed

| Category | Example names | Notes |
|----|----|----|
| Covariates | `WT`, `AGE`, `SEX` | Written as-is from the data |
| Individual parameters | `CL`, `V` | EBE-derived per-subject value |
| Derived column names | `AUC`, `Cmax` | Defined in the `[derived]` block |
| Eta names | `ETA_CL`, `ETA_V` | ETAs are not sdtab columns; declaration is ignored with `W_OUTPUT_DUPLICATE` |
| `MIXNUM` | `MIXNUM` | `[mixture]` models only: the subject’s class — simulated, else the fitted `MIXEST` — never a data column of that name ([mixture output](../estimation/mixture.llms.md#output)) |

### Mandatory minimum (always present)

The following columns are always written to sdtab regardless of `[output]`:

`ID`, `ROW`, `TIME`, `DV`, `CENS`, `OCC`, `CMT`, `PRED`, `IPRED`, `CWRES`, `IWRES`, `EBE_OFV`, `N_OBS`, `TAFD`, `TAD`

`ROW` is the record’s data-file row ([sdtab columns](../output.llms.md#columns-sdtab)). A data column named `ROW` cannot be echoed under that name; before \#3591 `[output] ROW` echoed it. Rename it in `[data]` (`SRCROW = ROW`) and list `SRCROW`. An `[output] ROW` is ignored with a `W_OUTPUT_DUPLICATE` that says so.

Listing any of these in `[output]` is harmless but will emit `W_OUTPUT_DUPLICATE`.

`CWRES` is the conditional weighted residual of Hooker et al. (2007) as NONMEM tables it: the FOCE-linearized residual `y − f0` (`f0 = IPRED − H·η̂`) decorrelated by the symmetric inverse square root of its covariance `HΩHᵀ + R`, with `R` evaluated at `IPRED` under an interaction fit and at the population prediction `f(η = 0)` under FOCE. Rebuilt from NONMEM 7.5.1’s own tabled `G`, `ETA`, `IPRED` and `PRED`, that recipe reproduces its `CWRES` column to 1e-4 (#1182). `IWRES` is `(y − IPRED) / SD(IPRED)`, the individual weighted residual. Both are `NaN` on censored records.

## Name matching

A covariate or individual-parameter name matches as `[derived]` reads it ([derived](../model-file/derived.llms.md)): as written, in all upper case or in all lower case. `wt` echoes a `WT` column; `Wt` echoes neither `WT` nor `wt`, and is refused with `E_OUTPUT_UNKNOWN_COLUMN` naming the column it matches only in case. When two names of one source match, the one spelt exactly as written wins: with data columns `WT` and `wt`, `WT` echoes `WT` and `wt` echoes `wt`. Two matches and none spelt as written (columns `Wt` and `wT`, listed as `WT`) are refused with `E_OUTPUT_AMBIGUOUS_COLUMN`. Data columns come before individual parameters. Both refusals happen before the run, by `fit()`, `simulate()` and `ferx check` (#3476). A `[derived]` name matches in any case.

## Diagnostics

| Code | Severity | Cause |
|----|----|----|
| `E_OUTPUT_UNKNOWN_COLUMN` | error | A name is not a covariate, individual parameter, or derived expression, or matches one only in case |
| `E_OUTPUT_AMBIGUOUS_COLUMN` | error | A name matches two data columns of one subject, or two individual parameters, only by case, none spelt as written |
| `W_OUTPUT_DUPLICATE` | warning | A name is already in the mandatory minimum |
| `W_OUTPUT_MIXNUM_IS_CLASS` | warning | `MIXNUM` on a `[mixture]` model whose data also carry a `MIXNUM` column: the sdtab column is the class, not that data |

## Interaction with `[derived]`

A name defined in `[derived]` is automatically available in `[output]` without needing to be listed again — it is written to sdtab as soon as it appears in `[derived]`. Use `[output]` for covariates and individual parameters that are not computed by `[derived]`.
