# Within-group residual correlation

# Within-group residual correlation

> **Maturity: beta** ([\#1081](https://github.com/FeRx-NLME/ferx-core/issues/1081)).

Repeated measurements of one trial arm are not independent draws. When a model-based meta-analysis (MBMA) fits arm means visit by visit, the residuals of one arm share whatever the structural model leaves out of that arm, and scoring them as independent overstates how much the data know. (For the rest of an MBMA model, see [MBMA: start here](../model-file/mbma.llms.md).) A `correlation` line in `[error_model]` lets the residuals of the rows of one group correlate:

    [parameters]
      theta RHO(0.3, -0.2, 0.95)        # an ordinary theta: bounds, FIX, priors and SE apply
      sigma ADD_ERR ~ 1.0 (variance) FIX

    [error_model]
      DV ~ additive(ADD_ERR) weight = WPSE
      correlation cs(RHO) by ARM         # or ar1(RHO), car1(RHO)

## What it means

Rows of one subject (`ID`) with the same value of the `by` column form one **residual block**. Within a block the residual covariance is

    R_jk = C_jk(ρ) · Σ_s c_j,s c_k,s σ_s²

where `c` are the row’s own sigma loadings — the same ones its variance uses, so they carry the [`weight =`](../model-file/error-model.llms.md#residual-weighting-weight-...) scaling and any [custom magnitude](../model-file/error-model.llms.md#time-varying-covariate-dependent-magnitude). For a weighted additive endpoint that is `R = σ² · W C W` with `W = diag(weight)`: the diagonal is exactly the variance the row has without the line, and the correlation sits off it. Rows in different blocks, or of different subjects, are independent; a block never spans two subjects.

For one arm with visits at `t = 0, 2, 12`:

    cs:   C = [[1, ρ, ρ],      ar1:  C = [[1,  ρ,  ρ²],    car1:  C = [[1,   ρ²,  ρ¹²],
               [ρ, 1, ρ],                 [ρ,  1,  ρ ],                [ρ²,  1,   ρ¹⁰],
               [ρ, ρ, 1]]                 [ρ², ρ,  1 ]]                [ρ¹², ρ¹⁰, 1  ]]

- `cs` — **compound symmetry** (nlme’s `corCompSymm`): every two rows of a block correlate by `ρ`.
- `ar1` — **first-order autoregressive** (nlme’s `corAR1`): rows `a` positions apart in the block’s **time order** correlate by `ρ^a`, whatever the time between them. The order is the data’s `TIME`, not the row order of the file.
- `car1` — **continuous-time first-order autoregressive** (nlme’s `corCAR1`): rows at times `t_a` and `t_b` correlate by `ρ^|t_a − t_b|`, so the correlation decays with the time between them, in the units of the data’s `TIME`. `ρ` is the correlation of two rows one time unit apart. On a regular visit grid one unit apart, `car1` is `ar1`; on irregular visits they differ.

With a combined error, both the proportional and the additive component correlate by the same `C`: `R_jk = C_jk (f_j f_k σ_p² + w_j w_k σ_a²)`.

## Syntax and rules

    correlation <structure>(THETA) by COLUMN
    correlation <structure>(THETA) by (COLUMN1, COLUMN2)

- `<structure>` is `cs`, `ar1` or `car1`. At most one `correlation` line per model.
- The argument is a θ declared in `[parameters]`, and **only** the `correlation` line may read it: a θ that also appears in a model expression is refused, since its gradient would then split across two channels.
- `by` names one or more data columns; their combined value names the block, within `ID`. A row whose `by` value is missing is in no block. The columns are required data columns, like any covariate the model reads. On a model with nested levels, `by` may name one level instead ([below](#with-kappa-and-nested-levels)).
- `ρ` `FIX`ed at `0` drops the line, as a `FIX` zero `block_sigma` off-diagonal is dropped: the model is then the independent one, bit for bit. A free `ρ` starting at 0 keeps the line.

Admissible values are checked against the data before the fit (`E_RESIDUAL_CORRELATION_RANGE`):

| Structure | `ρ` must lie in | Why |
|----|----|----|
| `cs` | `(−1/(n_max − 1), 1)`, `n_max` the largest block | compound symmetry over `n` rows is a valid covariance only there |
| `ar1` | `(−1, 1)` |  |
| `car1` | `[0, 1)` | `ρ^Δt` is undefined for a negative `ρ` and a non-integer `Δt`; for a negative correlation between consecutive rows use `ar1` |
| any, `ρ` free | also within ±0.995 | as `|ρ| → 1` the rows of a block become collinear and `R` numerically singular |

A free `ρ` is checked on its θ **bounds**, a `FIX`ed one on its value, so `FIX` lifts the ±0.995 rail. An unbounded θ keeps the default upper bound of `1e9` and is refused: bound it. A `car1` θ with a lower bound of 0 is estimated on the log scale, like any θ bounded below by 0, so it stays positive. Two rows of one block at the same `TIME` are refused under `ar1`, where they have no order, and under `car1`, where they correlate by `ρ⁰ = 1` and make `R` singular (`E_RESIDUAL_CORRELATION_TIES`). Under both, a block may not span a stacked reset occasion (an `EVID=3/4` record that restarts `TIME`): its rows’ times are then on two clocks, so their order and the time between them are undefined. Add the occasion column to `by`, or use `cs` (`E_RESIDUAL_CORRELATION_RESET`). A line under which every block is a single row couples nothing; `ρ` is then not in the likelihood and ferx says so (`W_RESIDUAL_CORRELATION_INERT`).

`simulate()` refuses the same inputs with the same codes (#1976): `ρ` is checked on the value it draws at, as a `FIX`ed one is at fit time (so the ±0.995 rail does not apply), and the `TIES` and `RESET` data checks run on the population it is handed.

## Scope

The line is fitted by `method = focei` and `laplace`, at any `n_agq`, and by `method = foce` and `saem`. SAEM estimates `ρ` in its numerical M-step, as a θ without a random effect. Refused, each with `E_RESIDUAL_CORRELATION_SCOPE` naming the method or feature:

- every other method (`imp`, `impmap`, `vi`, `gn`, `bayes`, and a chain that passes through one);
- under `foce` and `saem` only: `bloq_method = m3`, FREM, time-to-event / binary / categorical / Markov endpoints, `[mixture]`, and SDE (`[diffusion]`) models.

FREM pseudo-observations and event records are independent of the residuals given the random effects, so their terms stand beside the correlated rows’ one.

**Censored rows.** Beal’s M3 gives each censored row the probability of lying beyond its limit, on its own, which assumes independent residuals. Under a `correlation` line or a `block_sigma` the likelihood of a subject is the density of its quantified rows times the *joint* probability of its censored rows given the quantified ones (Jacqmin-Gadda et al., 2000, *Biostatistics* 1:355). At correlation 0 it is Beal’s product. The probability is computed by iterated one-dimensional quadrature: a nested integral for up to three rows, and beyond that a forward recursion along an `ar1` or `car1` process or one integral over the common part of a `cs` group (Dunnett and Sobel, 1955, *Biometrika* 42:258). With a combined error model each sigma has its own process with the same `ρ`, and the recursion and the integral run over the two together, which takes longer. The covariance step takes differences of the exact gradient for these subjects. The same standard deviation written with one sigma, `additive(EPS * sqrt((B * IPRED)^2 + A^2))`, is one process and fast, but another correlation model: two rows then correlate by the structure’s value whatever their predictions. More than three censored rows of one subject are refused with `E_CENSORED_CORRELATION` in these cases:

- two sigmas and a residual block of more than 104 records.
- `cs` with a correlation that may fall below 0.
- a `block_sigma` over more than three endpoints.

With four or more censored rows two things depend on how strongly neighbouring rows correlate:

- *Time.* With two sigmas under `ar1` or `car1`, one evaluation of one subject with five censored rows took 0.1 s at a correlation of 0.5, 0.5 s at 0.9 and 1.5 s at 0.99, and a fit evaluates every subject many times. One sigma is faster; otherwise give `ρ` an upper bound, such as `theta RHO(0.5, 0, 0.9)`.
- *Accuracy*, where the rows also lie many standard deviations beyond their limits: `-2 log L` was off by up to 4e-5 at a correlation of 0.9 and by up to 1e-3 at 0.97.

`cs` with two sigmas, limits on both sides and `ρ` above about 0.9999 can exceed the work ferx allows. Such a subject scores as impossible, and if it still does at the final estimates, `W_NONFINITE_OBJECTIVE` names it.

In an SDE model the extended Kalman filter conditions each residual on the records before it, together with the state it is correlated with after an update (the coloured-noise filter of Bryson and Johansen, 1965, *IEEE Trans. Autom. Control* 10:4, written through the innovations so that it holds for every structure). `IPRED` is then the one-step-ahead prediction of the record, with the part of its residual that the earlier records predict. For a linear model the objective is that of the joint normal density of the records. Process noise and serial correlation both make neighbouring records alike, so sparse data may not tell them apart.

The parser refuses it with a per-CMT or covariate-selected (`if … else`) error model, and next to a `block_sigma`, which is a different residual correlation (between sigmas of one record, or of paired records).

`iiv_on_ruv` is supported next to the line, under `method = focei`. See [below](#with-iiv-on-the-residual).

Inter-occasion random effects (`kappa`) and nested levels are supported, with the one refusal [below](#with-kappa-and-nested-levels).

## With kappa and nested levels

A model with `kappa`, at one level (`iov_column`, or a single `level`) or at nested levels, fits the line by FOCE, FOCEI and Laplace (#1082). The marginal linearizes over every random effect of the subject, so `R̃ = H Σ_b Hᵀ + R` holds each level’s block of `Σ_b` and the line’s dense `R`.

**Naming a level in `by`.** On a model with nested levels, `by ARM` naming the level `ARM` groups the rows by that level’s groups, nested by key: arm 1 of study 1 and arm 1 of study 2 are two blocks, as they are two groups of the level. A data column groups by its value within `ID`, which would merge them. Where the two readings could differ, the line is refused with `E_RESIDUAL_CORRELATION_GROUPING_AMBIGUOUS`, which says what to write:

| `by` | Reads |
|----|----|
| a level’s name (`by ARM`) | that level’s groups |
| a column no level reads (`by ARMID`) | the column within `ID`, as without levels |
| the column of the first level, whose parent is `ID` | the column; both readings agree |
| a level inside a list (`by (STUDY, ARM)`) | refused: write `by ARM` |
| a level’s name that is also a different data column | refused: rename one |
| the column of a nested level under another name | refused: write the level’s name |

**`cs` and a kappa at the same grouping are refused.** A kappa gives the rows of each of its groups one shared random effect, which is the correlation `cs` estimates (see [Choosing a structure](#choosing-a-structure)). So `cs` whose blocks group the observation rows exactly as a kappa-carrying level does is refused with `E_RESIDUAL_CORRELATION_CONFOUNDED_KAPPA`, whatever the kappa’s form. The blocks are compared as partitions in every subject, so `cs by ARMID` next to `kappa … at ARM` is caught too. `ar1` and `car1` are never refused, and neither is `cs` over a grouping no kappa is at.

When the blocks match a kappa-carrying level’s groups in **some** subjects but not all, the model is identified, from the subjects where they differ, and fits. ferx says how many matched, with `W_RESIDUAL_CORRELATION_PARTLY_CONFOUNDED_KAPPA`, since ρ and the kappa variance are then separated by the other subjects alone. `cs by STUDY` next to a kappa at `ARM` is the usual case: the two coincide in every subject whose studies each have one arm. A `by` column with a typo that splits one group would otherwise switch the refusal off without a word. A subject where the two agree only trivially (one observation, or every row its own block) couples no rows under `cs` and counts on neither side.

**Validation.** ferx scores NONMEM’s own `exact3` optimum (`nonmem_anchor/nested_levels_3_ar1/`, sponsor → study → arm, `ARM` repeating across studies) with `ar1` at ρ = 0.5 and −0.4, `car1` at 0.6 and a ρ = 0 control, NONMEM writing the arm’s residuals through `L2` and a hand-built Cholesky factor: the worst OFV difference is 5.7e-8 and the worst EBE difference 1.7e-7 (Linux).

## With IIV on the residual

An [`iiv_on_ruv`](../model-file/error-model.llms.md#iiv-on-residual-error-iiv_on_ruv) random effect scales every residual SD of a subject by the same factor, so it scales the subject’s whole `R` and leaves the correlation matrix unchanged:

    R_i(η) = exp(2·η_ruv) · R_i(η = 0)

This is the NONMEM model with one `EPS` shared within a group through `L2` and an `ETA` on the residual magnitude, common for paired readouts from one device:

    [error_model]
      DV ~ proportional(PROP_ERR)
      correlation cs(RHO) by SAMPLE
      iiv_on_ruv = ETA_RUV

`iiv_on_ruv` needs an interaction method, so the combination is fitted by `method = focei`, `laplace` and `saem`: `foce` refuses with `E_IIV_ON_RUV_METHOD`, and the other methods with `E_RESIDUAL_CORRELATION_SCOPE`. `kappa` and nested levels compose with it. Both loops and the covariance step stay exact and analytic. CWRES and NPDE use the scaled `R`, and IWRES divides by the subject’s factor.

The objective, each η̂ and each CWRES match NONMEM at `MAXEVAL=0` on 30 subjects with `|η̂_ruv|` up to 1.3, for `cs` and `ar1` with ρ of either sign (`nonmem_anchor/iiv_ruv_dense/`, `tests/iiv_ruv_dense_nonmem_anchor.rs`).

## With a profiled level block

A `profile`d θ level block ([Parameters](../model-file/parameters.llms.md)) fits next to the line (#2110), with kappas and nested levels. The profile solve does not build a covariance of its own: its Newton matrix `2XᵀR̃⁻¹X` and its gradient are differences of the subject objective, so `R̃` is the one the objective scores, dense `R` included. `ρ` is a structural θ and stays in the outer search.

The line’s refusals come before the profile’s, so `cs` over a kappa-carrying level is still `E_RESIDUAL_CORRELATION_CONFOUNDED_KAPPA`. Every `covariance_method` works next to the line (#2108): `rsr` scores `S` and re-profiles `R` through the line’s dense `R̃`.

**Validation.** On ferx-r’s `mbma_placebo` example with `correlation car1(RHO) by OCC` next to the arm kappa, and again with `ar1`, the profiled fit and the unprofiled fit started at its optimum agree. The car1 profiled fit reaches OFV 89.451279 (the unprofiled fit’s optimum), the unprofiled restart gains 7.5e-7, the structural θ move by at most 2.5e-4 relative and ρ by 2.8e-6, and the standard errors of the structural θ and ρ agree to 0.45% (Linux). On `nested_levels_3` (sponsor → study → arm) with a profiled per-study `PLACEBO[STUDYID]` block and `ar1(RHO) by ARM`, the OFV agrees to 2e-8, the unprofiled restart moves no estimate, and the standard errors agree to 0.52%. At ρ = 0 the profiled fit is the fit without the line to a few ULP, the same gap the objective itself has there, since the line keeps the dense marginal at any ρ.

## Estimation

`ρ` reaches the objective through `R` alone. A subject with a block of two or more rows takes the exact analytic outer gradient of the dense-`R` objective (#1960), `∂R/∂ρ` included, under both `method = focei` and `method = foce`, and a subject whose blocks are all single rows keeps the scalar analytic one (for it `∂/∂ρ = 0`, correctly). A model that also uses `weight =` takes the exact analytic outer gradient as well (#2093), with the weight in `R`, and its EBE search runs on, and reports, the exact inner gradient (#2209). A model with `kappa` (one level or nested) takes the exact analytic gradient too (#2101): its IOV marginal is the dense-`R` objective over the stacked `[η, κ]` system, which the adjoint gradient differentiates as it does a model without `kappa`, on FOCE and FOCEI, and the covariance step takes the exact analytic R-matrix. Its EBE search runs on the exact gradient of the dense inner objective. Checked against central differences of the reconverged OFV and of the gradient, and against the NONMEM anchor above. None of these paths approximates the objective. The dense gradient’s `σ` and `block_sigma` `ρ` terms are central differences of `R`, exact because `R` is quadratic in `σ` and linear in that `ρ` (a stencil that straddles the variance floor declines instead), and the finite-difference paths are only slower.

On the naproxen MBMA below, the default outer tolerances stop BOBYQA about 0.03 OFV short of the optimum along a flat TVEMAX / B_EMAX_FLARE ridge. That is the optimizer, not the objective — ferx scores NONMEM’s optimum at NONMEM’s OFV — and `outer_ftol = 1e-10`, `outer_xtol = 1e-8`, `stagnation_guard = false` reach it.

## Choosing a structure

- **`cs` and an arm random intercept are the same covariance.** On a weighted additive endpoint, `cs` with `ρ ≥ 0` is exactly a `kappa` intercept on the arm, loaded by `W`, with variance `ρσ²`, plus a residual of variance `(1 − ρ)σ²`: measured equal to 2e-10 in OFV. The two are confounded, not complementary, which is why a model may not carry both: `cs` over the groups of a kappa-carrying level is refused (`E_RESIDUAL_CORRELATION_CONFOUNDED_KAPPA`), for a multiplicative kappa too, whose time course only nearly separates it from `cs`. Use `cs` when you want the correlation, and negative values, without declaring a random effect; with a kappa at the grouping, use `ar1` or `car1`.

- **`cs` over whole subjects and an additive subject η are the same covariance** too. When every block is a whole subject (`by ID`, or any column with one value per subject) and an η moves the prediction by a constant multiple `c` of itself (`E0 = TVE0 + ETA_E0`, `y = E0 + SL * TIME`, where `c = 1`) under an additive error, the η adds `c²ω²` to every pair of a subject’s rows, as `cs` adds `ρσ²`: only the sum is identified. On `tests/data/dw_sequential_algebraic/rich.csv` the objective was −132.318001 with and without the line, while σ and ω² both moved.

  The check runs on the model’s own predictions, not its syntax. At the initial θ and at two points with every free θ and σ moved (so one starting at 0 counts), moving the η must shift every observation of every subject by the same amount per unit of η, from a dozen baselines and step sizes alike (so `exp(η)`, `|η|` and polynomials in η are not flagged), and the residual variance must be one number on every observation and at every baseline (so a proportional error is not flagged, even on a flat mean; under a log-transformed error the shift is read on the log scale). The size of the shift must also be the same in every subject; its sign may differ (`c = ±1` adds the same `ω²`), and it may be zero at one point (a free `SCALE * ETA_E0` starting at 0 is flagged). Slopes are compared relative to their own size, so an additive η on an intercept more than about 10⁶ times its slope is not flagged. A log-normal η on a mean that varies, an η through a state whose dynamics change its shift from row to row (a constant state such as `init(BASE) = TVE0 + ETA_E0`, `d/dt(BASE) = 0` carries the same shift and is flagged), scaled by `TIME` or by a covariate whose size differs between subjects, a `weight =` that reads a row value, a free `iiv_on_ruv` (which rescales `cs` subject by subject and not the η), and `ar1`/`car1` are not flagged: there the two covariances differ row by row (for `ar1`/`car1`, once the data hold more than one lag; two rows per subject at one common lag confound too). Nor is a model that holds ρ, every σ that enters the variance, or the η’s ω (`FIX`): the other two are then identified.

  What happens to a flagged model depends on how plain its error is. With `additive(σ)` and no magnitude or `weight =`, no log transform, no `iiv_on_ruv`, no kappa (the check holds kappas at 0), no η-dependent `if`, `min`, `max` or similar kink in the prediction, no prior, every θ estimated, and no ω held inside a correlated Ω (whose coordinates tie the covariance to the free variance), the variance is `σ²` on every row by construction, and the fit is refused with `E_RESIDUAL_CORRELATION_CONFOUNDED_ETA`. Any other flagged model (`weight = 1`, `additive(ADD_ERR * SCALE)`, `combined` with its proportional σ held at 0, `log_additive`, a held θ, a kappa, a floor, a prior, a held ω in a `block_omega`) gets `W_RESIDUAL_CORRELATION_CONFOUNDED_ETA` and fits: the probe samples such a model rather than proving it, so it does not block one. Blocks that are whole subjects in only some subjects warn with `W_RESIDUAL_CORRELATION_PARTLY_CONFOUNDED_ETA`.

- **`ar1`** is for serial dependence: the correlation decays with the number of visits between two rows. On the naproxen data it fits 6 OFV points better than `cs` for the same one parameter.

- **`car1`** is serial dependence that decays with elapsed time rather than visit count, which is what irregularly spaced MBMA timepoints call for in principle. Which of the two fits better is an empirical question: on the naproxen data (visits between week 0 and week 13) `ar1` fits 10.9 OFV points better than `car1`, for the same one parameter.

- A `factor()` effect on the visit absorbs mean structure, not residual dependence; it is not a substitute.

## Diagnostics

The pooled Durbin–Watson statistic and lag-1 correlation (`dw_statistic`, `iwres_lag1_r`) are taken on each subject’s residuals decorrelated by the fitted `R`, `L⁻¹(y − IPRED)` with `R = L Lᵀ`, and paired within each `by` block when the blocks are parallel ([IWRES autocorrelation](../output.llms.md#iwres-autocorrelation), [Occasions in time](#occasions-in-time)). Under the model these are independent, so a value outside `[1.5, 2.5]` reports dependence the line does **not** explain. On the naproxen data at NONMEM’s optima:

|       | raw IWRES, whole subject | decorrelated, per arm |
|-------|--------------------------|-----------------------|
| `cs`  | 1.11                     | 1.63 — silent         |
| `ar1` | 1.06                     | 1.96 — silent         |

Compound symmetry correlates every two visits of an arm equally, and what is left is the decay with distance that `ar1` carries: `cs` leaves more of it (1.63 against 1.96), though no longer past the 1.5 threshold. Through 0.4.0 the statistic paired across arms and divided by every row’s square (1.43 and 1.69, so `cs` warned). When `cs` does warn, the warning names `ar1`. Under `car1` a warning names `ar1` as the alternative that decays with the visit order instead of the time. The `IWRES` column is unchanged (per-row standardised).

### Occasions in time

When a subject’s occasions follow one another in time (visits, dosing intervals, study periods), the statistic of a model without a `correlation` line is taken across them, and a warning reports dependence between consecutive rows of the subject. A line `by` the occasion column does not model that dependence: a block never joins rows of two occasions. Write the line `by` a column with one value per subject. `by ID` works when `ID` is numeric, since a `by` column is read as a number; with a text `ID`, use a numeric column that repeats it. `by` is case-sensitive: write the subject column as the file spells it (`by id` for a header `id`), or as `ID` when a `[data] ID = …` line maps it. The warning on a compartment-free model names this line ([\#2858](https://github.com/FeRx-NLME/ferx-core/issues/2858)).

The statistic under a `correlation` line follows the same rule as for occasions. Blocks that follow one another in time are one series, so a pair joins one block’s last row to the next block’s first; blocks that restart the clock, such as arms, stay apart. Under the model the decorrelated rows of two blocks are independent, so those pairs report dependence the line leaves out. A warning then says that the statistic paired rows of consecutive blocks and names the line `by ID`. Split at every block, `by OCC` with one row per occasion would leave no pair at all.

Measured on 24 subjects with AR(1) residuals (ρ = 0.7 across the subject), a line in time with a subject intercept and a kappa per occasion, fitted with `focei` (macOS arm64; `tests/dw_advice_sequential_occasions.rs`):

| Rows per occasion | Line | OFV | `ρ̂` | Durbin–Watson |
|----|----|----|----|----|
| 1 | none | −37.74 |  | 0.97, warns |
| 1 | `ar1(RHO) by OCC` | −37.74 | stays at its initial value | 0.97, warns and names `by ID`; `W_RESIDUAL_CORRELATION_INERT` |
| 1 | `ar1(RHO) by ID` | −124.23 | 0.82 | 2.16, silent |

With three rows per occasion, `by OCC` is not inert (OFV −211.83 against −206.45 without a line), but `by ID` fits 35 points better (−246.65). The pooled statistic does not show this: under `by OCC` it is 2.18, inside the band. Only three of a subject’s eleven pairs cross an occasion, and it averages them with the eight the line models.

So when blocks run in time, the fit also takes the statistic over the pairs that **join two blocks** alone. If that is below 1.5 while the pooled one is not, a second warning reports both values and names the line `by ID`:

| Fit of `ar1(RHO) by OCC`, three rows per occasion | Pooled | Across blocks (72 pairs) | Warning |
|----|----|----|----|
| with a kappa per occasion | 2.18 | 1.48 | cross-block |
| without a kappa | 1.94 | 1.36 | cross-block |
| `ar1(RHO) by ID` instead | 2.36 | no such pair | none |

Under `cs` both warnings name `ar1(RHO) by ID`, not `cs(RHO) by ID`: compound symmetry over a whole subject is the covariance a subject-level random effect already gives, so next to one it adds nothing (measured on the same data without a kappa: `cs(RHO) by ID` converged to the objective of the model without a line, and is now refused with `E_RESIDUAL_CORRELATION_CONFOUNDED_ETA`; see [Choosing a structure](#choosing-a-structure)).

The check needs at least 62 such pairs. Over `n` independent pairs the statistic has a standard deviation of about `2/√n`, so with fewer pairs a value below 1.5 is too often chance (13% of simulated data sets at 20 pairs, 2% at 62). With fewer pairs, compare the objective of the two lines; a silent Durbin–Watson statistic is not evidence that the grouping is right. The statistic over those pairs is in the warning only; `dw_statistic` stays the pooled one.

A `by` column that no model expression reads is a required data column but is not listed in the “used in model expressions but not declared in `[covariates]`” warning: its type changes nothing.

## Simulation

`simulate()` and the NPDE reference simulation draw the residual vector of a subject from the same `R`, reading the blocks from the `by` columns of the data they are given.

## Comparison with NONMEM

NONMEM has no residual-correlation record, so the anchor spells the same `R` by hand: `L2 = ARM` makes `EPS(1..5)` one shared vector per arm, and each visit mixes them through the closed-form Cholesky factor of `C(ρ)`, with `ρ = THETA(8)`. On the naproxen MBMA (Boucher & Bennetts 2018: 18 studies, 36 arms, 2–5 visits per arm at irregular times), at fixed parameters:

| Probe           | NONMEM 7.6.0 OBJ | ferx           |         |
|-----------------|------------------|----------------|---------|
| `cs`, ρ = 0     | −173.507683912   | −173.507683911 | 1.1e-9  |
| `cs`, ρ = 0.5   | −198.095096125   | −198.095096126 | 8.1e-10 |
| `cs`, ρ = −0.2  | −109.372389054   | −109.372389053 | 1.6e-9  |
| `ar1`, ρ = 0.5  | −202.052628694   | −202.052628695 | 9.7e-10 |
| `ar1`, ρ = −0.4 | −121.386775570   | −121.386775567 | 2.8e-9  |
| `car1`, ρ = 0.8 | −181.691383297   | −181.691383296 | 1.2e-9  |
| `car1`, ρ = 0.3 | −176.591803241   | −176.591803240 | 1.0e-9  |

For `car1` the NONMEM factor reads each arm’s visit times from the data, `L_jk = ρ^(t_j − t_k) · √(1 − ρ^(2(t_k − t_(k−1))))`.

With a combined error (`combined(PROP_ERR, ADD_ERR) weight = WPSE`, proportional SD 0.03), where `R` depends on the prediction and FOCEI’s inner search sees the correlation’s `∂R/∂f`, six probes (`cs` ρ = 0, 0.5; `ar1` ρ = −0.4, 0.5; `car1` ρ = 0.3, 0.8) agree with NONMEM’s `METHOD=1 INTER` to 6.2e-8 at worst.

Estimated, every θ and ω free (`METHOD=1`, `$COV MATRIX=R`); ferx on Linux aarch64, the reference platform for fit numbers:

|        | NONMEM OBJ  | NONMEM ρ̂ (SE)       | ferx OBJ    | ferx ρ̂ (SE)         |
|--------|-------------|---------------------|-------------|---------------------|
| `cs`   | −199.734575 | 0.509450 (0.077592) | −199.734563 | 0.509389 (0.077557) |
| `ar1`  | −205.932728 | 0.597282 (0.063339) | −205.932727 | 0.597276 (0.063273) |
| `car1` | −195.027166 | 0.813375 (0.037249) | −195.027165 | 0.813378 (0.037137) |

against −173.508 for independent residuals: 26, 32 and 22 OFV points for one parameter. `car1`’s ρ̂ is per week, the data’s `TIME` unit, started at 0.5 with a lower bound of 0. The control streams, results and an independent closed-form oracle are in `nonmem_anchor/residual_correlation/`; the tests are `tests/residual_correlation_nonmem_anchor.rs`.
