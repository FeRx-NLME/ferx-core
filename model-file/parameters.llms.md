# Parameters

> **Maturity: stable** — see [Feature Maturity](../maturity.llms.md) for what this means.

The `[parameters]` block defines all model parameters: fixed effects (theta), between-subject variability (omega), and residual error (sigma).

Every line in the block must be consumed end to end by exactly one declaration form — both ends. Text *after* a complete declaration (a stray word, a misspelt `(sdx)`, a scale tag on a form that takes none) is a parse error quoting the offending line, and so is text *before* one: `block_sigma PROP ~ 0.04` used to declare a diagonal `sigma` and `; theta TVCL(1, 0.1, 100)` a live theta, because `;` is not a comment marker here (only `#` and `//` are). Nor does `;` separate declarations: write one per line. So is a line matching no form at all, and a `theta` bound that is present but not a number (`theta TVCL(50, 0.001-10.0)`), which used to take the default bound instead. Before 0.4.0 all of it was silently dropped, which is how an SD-coded `block_omega` came to fit as variances with `ferx check` reporting the file VALID.

## Theta (Fixed Effects)

    theta NAME(initial_value, lower_bound, upper_bound)

- **NAME**: Parameter name (used in `[individual_parameters]` expressions)
- **initial_value**: Starting value for estimation
- **lower_bound**: Lower bound constraint. Thetas with `lower_bound >= 0` are log-transformed internally (so the optimiser sees `log(theta)`); thetas with `lower_bound < 0` are estimated on the natural scale. This lets covariate exponents like `theta THETA_AGE_CL(-0.01, -1, 1)` pass through unchanged while still allowing CL/V/KA to be positivity- constrained via the log transform. **Edge case:** `lower_bound = 0.0` still picks the log transform with an internal `1e-10` floor, so a parameter that genuinely needs to reach 0 should declare a small negative `lower_bound` (e.g. `-1e-6`) to switch to identity packing.
- **upper_bound**: Upper bound constraint

Example:

    theta TVCL(0.134, 0.001, 10.0)
    theta TVV(8.1, 0.1, 500.0)
    theta TVKA(1.0, 0.01, 50.0)

## Theta level blocks

> **Maturity: beta** ([\#1064](https://github.com/FeRx-NLME/ferx-core/issues/1064)).

Some models need *hundreds* of fixed effects that share one declaration. The motivating case is an **unstructured placebo effect** in a model-based meta-analysis: every (study × timepoint) cell gets its own fixed effect, so that no parametric placebo time-course can bias the drug-effect estimate. A hundred studies at eight timepoints each is 800 thetas, and that is not an unusual size. For the rest of an MBMA model, see [MBMA: start here](../model-file/mbma.llms.md).

Writing 800 `theta` lines is the visible problem. The deeper one is that 800 *separate individual parameters* do not fit the engine’s fixed parameter-slot layout at all. Both fall away once you notice that an unstructured effect is **indexed**: for any given observation row, exactly one of the 800 thetas is active — the one for that row’s `(study, time)`. So it is a **gather**: one parameter slot, one contiguous block of thetas, one index per record.

### Counted form: `theta NAME[N]`

    [parameters]
      theta PLACEBO[800](0.0, -10.0, 10.0)

    [individual_parameters]
      PL = PLACEBO[PLA_IDX]          # PLA_IDX is a data column, 1-based

`theta NAME[N](...)` declares **N** thetas named `NAME[1]`…`NAME[N]`, all sharing the one `(init, lower, upper)` triple — and `FIX`, if given. `NAME[COLUMN]` reads the level that record’s `COLUMN` selects.

- The index is **1-based**. An index that is missing, non-integral, or outside `1..=N` is rejected before the fit starts, naming the column and the offending value. (A silent `0` would be indistinguishable from a legitimately estimated level, so it is never treated as one.)
- A **literal** index (`PLACEBO[3]`) is resolved at parse time and costs nothing at runtime; an out-of-range literal is a parse error.
- A **bare** `PLACEBO` is an error — there is nothing to gather on. Index it.

In R, `ferx_mbma_data()` builds and checks a summary-level MBMA dataset and emits the `LEVEL_IDX` index column for this form ([FeRx-NLME/ferx-r#418](https://github.com/FeRx-NLME/ferx-r/pull/418)).

### Data-driven form: `theta NAME[COL, ...]`

    [parameters]
      theta PLACEBO[STUDY, TIME](0.0, -10.0, 10.0)

    [individual_parameters]
      PL = TVPL + PLACEBO            # the index is implicit

Put **data columns** in the brackets instead of a count and the block declares **one level per observed combination** of them, discovered when the data is bound. With `contrast = none`, the `(init, lower, upper)` triple broadcasts to every level. Constrained forms estimate contrast coefficients and derive one level per contrast group, so they require `init = 0` and bounds with 0 strictly inside them: a bound *at* 0, as in `(0.0, 0.0, 5.0)`, would hold every coefficient to one sign and is refused, unless the block is `FIX`, whose bounds do nothing. `FIX` fixes the whole block at zero. Without written bounds a constrained block takes `-1e9` to `1e9`, since a contrast coefficient has no sign, so `(0.0)` and `(0.0) FIX` are complete declarations; `contrast = none` keeps the positive default θ box. Bounds apply to the free coefficients, not to a derived negative sum, which can lie outside them. Free coefficients are named after their combination, so estimates report as `PLACEBO[STUDY=7,TIME=4]`. A column named `TIME` is the record time as written in the data, the `TIME` NONMEM’s `$PRED` sees: a dose, `MDV=1` or `EVID=2` row co-timed with an observation adds no level, and after an `EVID=3`/`4` reset that restarts `TIME` the later period shares the earlier period’s levels. Anything else is a covariate column, which the reader loads automatically.

The two forms cannot be confused: brackets containing only digits are a level count, anything else is a column list. A data-driven block is read bare, as `PLACEBO` ([Where a block may be read](#where-a-block-may-be-read)).

Only combinations the data actually shows become parameters — an unbalanced design does not acquire cells nobody measured.

Because the level count is a property of the *dataset*, the block has to be bound to the data before it can be fitted or simulated. The file entry points (the CLI, `run_model_with_data`, `fit_from_files`, `prepare_run`, and `--simulate`) read the data and bind the block for you. A caller that reads the data itself, through the Rust API, calls `bind_theta_levels` between reading the population and `fit`. See [Assembling the inputs yourself](../api/fitting.llms.md#assembling-the-inputs-yourself). A model that reaches `fit()` unbound is refused, naming the block, rather than silently predicting `NaN`. The simulate paths and `predict` report the same problem as `E_THETA_LEVELS_UNBOUND`. A bound model handed a population that was never bound for its block is `E_THETA_LEVELS_DATA_UNBOUND`, which names the binder. A population bound for *other* levels — bound on its own, for another dataset’s studies or times — is `E_THETA_LEVELS_DATA_MISMATCH`: each record’s index is checked against the level its own columns name in the model’s levels, so it is refused rather than read at another level’s θ. To simulate a design with a fit’s θ, bind it with `bind_from_fit` and the fit’s `data_bindings`, so the design keeps the fit’s θ layout. See [Simulating with a fit’s θ](../api/fitting.llms.md#simulate-with-fit-theta).

Levels are discovered from **Gaussian observation records**, and from the records of a `[binary_model]` predictor, a [`[count_model]`](../model-file/count.llms.md) mean (#2877) or a DTMM `[markov_model]` that reads the block (#2562). Those endpoints evaluate each record on its own, so each record is a level of the block and carries its own index, keyed on its `TIME` as written. A subject with neither — only time-to-event or CTMM records, or records of an endpoint that does not read the block — reads the level its own baseline columns name (the first non-missing value of each, as for any covariate its hazard or logit reads). So a TTE-only subject in study 3 reads `PLACEBO[STUDY=3]`. When its columns name no level the block has (a study with no Gaussian records, a study the fit never saw, no value in a level column, or any block keyed on `TIME`, since such a subject has no observation time), binding is refused with `E_THETA_LEVEL_BINDING` if anything that subject is scored on reads the block, and binds otherwise. Whether it reads the block is measured on its likelihood at two points, with the same θ as [Levels with no effect](#levels-with-no-effect): the initial estimates with the random effects at 0, and every non-`FIX` θ moved, with each random effect moved by a different amount from 0.05 (so a gate on a difference of two random effects does not cancel). So a read that another θ or a random effect switches off at the initial estimates is refused when the moved point opens it, and the same caveat applies: a read that is switched off at both points looks like no read. Earlier versions indexed every such subject at the first level, whatever its columns said (#1797).

### Where a block may be read

Read a level block in `[individual_parameters]`, or directly in the prediction: a `[scaling] y = ...` readout, or the `y = ...` equation of a compartment-free model. These two spellings fit identically:

    [individual_parameters]
      S = SCALE[STUDY]
    [scaling]
      y = central / V * S

    [scaling]
      y = central / V * SCALE[STUDY]

ferx moves a block read in the prediction into an individual parameter for you, the same way it handles a θ written there by name. Both keep the analytic gradient. An index that reads anything other than data columns, numbers and individual parameters (a compartment amount such as `SCALE[central]`, `TIME` or `T`, a θ or η, another block, or an `if`) stays in the readout, as does a read in a model with no spare parameter slot left for it; the adjoint reads such a block from the θ it records and selects the level at every evaluation, so the gradient is analytic there too.

A block is readable exactly where a θ written by name is. Besides the two places above, that is a residual-error magnitude (`DV ~ proportional(PROP_ERR * ERRSCALE[STUDY])`) and `[derived]`. A kappa `weight` may read a block only if it is `FIX`, as it may a θ.

Four places cannot read a θ, so they refuse a level block when the model is parsed:

- the `[odes]` right-hand side,
- `init(...)`,
- an ODE-accumulated `[event_model] hazard`,
- an error-model selector condition, `if (...)`.

For the first three, assign the block in `[individual_parameters]` (`KM_I = KM[K]`, or `KM_I = KM` for a data-driven block) and use `KM_I`. A selector condition reads per-row data columns only, so put the grouping in a data column and select on that.

The subscripted reads above (`SCALE[STUDY]`, `KM[K]`) are of the counted form, where the index is yours. A data-driven block is read **bare**, as `PLACEBO`, in every one of these places, and each record reads the level its own columns select. A subscript on it (`PLACEBO[STUDY]`, `PLACEBO[TIME]`, `PLACEBO[STUDY + 0]`, `PLACEBO[2]`) is a parse error, since it would index the block by the number it evaluates to, which matches a level only by coincidence (#2744). To supply the index yourself, use the counted form.

### Identifiability

`PLACEBO[STUDY, TIME]` alongside an intercept is rank-deficient — the levels sum to the intercept. It is *also* rank-deficient against a **random** effect at the same or a coarser grouping: a study’s `eta` is, by construction, the mean of that study’s own timepoint levels. That second case is not an edge case; it is the model this feature exists to serve. A convention is therefore always applied, and it is chosen by looking at both the model and the data:

| Situation | Default |
|----|----|
| The block’s levels each lie within one subject (within one occasion of one subject, for a kappa) **and** the block absorbs one random effect (see [Which random effects count](#which-random-effects-count)) | sum-to-zero **within** each leading-column group |
| A **one-column** block whose levels each lie within one subject (occasion, for a kappa) absorbs a random effect | refused under `none`; under any other contrast only when another θ carries the direction that contrast removes (typically an intercept) (see [When nothing carries the levels’ mean](#when-nothing-carries-the-levels-mean)) |
| The block absorbs **two** random effects | refused, under every contrast (see [Two random effects](#two-random-effects)) |
| A level has no effect on the likelihood | `auto` takes a contrast that carries it; an explicit contrast that cannot is refused (see [Levels with no effect](#levels-with-no-effect)) |
| Otherwise | sum-to-zero over **all** levels |

Within-group sum-to-zero leaves each study’s `eta` carrying that study’s mean and the levels carrying deviations from it, which is what the model intends and what makes the two separately interpretable.

Override with `contrast = ...`:

    theta PLACEBO[STUDY, TIME, contrast = sum_to_zero](0.0, -10.0, 10.0)
    theta PLACEBO[STUDY, TIME, contrast = sum_to_zero_within](...)
    theta PLACEBO[STUDY, TIME, contrast = ref](...)   # first level held at 0
    theta PLACEBO[STUDY, TIME, contrast = none](...)  # no intercept beside it

Whichever you pick, one degree of freedom has to go: *L* levels alongside an intercept is *L + 1* parameters for *L* cells, and the block and the intercept would otherwise slide against each other forever. The conventions differ only in *where* it goes. `none` drops none of them, so the binder refuses it next to an intercept, naming the intercept (see [Every block keeps its rank](#every-block-keeps-its-rank)).

**`sum_to_zero`** makes the levels deviations *around* the grand mean, which stays in the intercept. The levels are symmetric, none is special, and the block is better conditioned — right when nobody reads the individual levels, which is the unstructured-placebo case.

**`ref`** is dummy coding (R’s `contr.treatment`, what `lm(y ~ factor(study))` does): one level is pinned at exactly 0 and every other θ is that level’s *difference from it*, with the intercept absorbing the reference level’s own value. So `PLACEBO[STUDY=1,TIME=4] = 0.3` reads as “0.3 above study 1’s first timepoint”, not “0.3 above the average”. Use it when the coefficients are meant to be *read* rather than merely absorbed.

Two limits on `ref` as it stands:

- The reference is always the **first level in sort order** (the smallest column-value tuple). There is no way to name a different one.
- It is a **single** reference for the whole block, not one per group — only `sum_to_zero_within` splits the levels into contrast groups. So `contrast = ref` on `[STUDY, TIME]` pins one cell globally rather than each study’s own first timepoint.

A contrast that would leave a nested group’s mean free while a random effect also carries it is a hard error, not a warning. So is a one-column block that absorbs a random effect, under any contrast (below).

A block must estimate at least one θ, whatever its contrast. One left with none after its contrast is applied — a single level under any contrast but `none`, or groups of one level each under `sum_to_zero_within` — is refused, and the message names a contrast that would estimate something. When a random effect already carries each group’s value, the advice is to remove the block. A *single* group of one level inside a block that has others still binds: within-group sum-to-zero pins it at 0, and a random effect at that grouping carries the group’s value.

Both conventions are implemented as contrast coding, so the optimizer needs no constraint machinery: a group of *L* levels estimates *L − 1* thetas and the remaining level is derived (minus the sum of the others under sum-to-zero, or a constant 0 under `ref`). A derived level is not a parameter, so it does not appear in the estimate table; its value follows from the others.

#### Which random effects count

A random effect is per subject, so a block can absorb one only when each of its levels lies within one subject: every observation record of a level belongs to the same subject. `[STUDY, TIME]` with one subject per study does that, and so does `[STUDY, TIME]` with two subjects per study observed at different times, even though the two then share each `STUDY` value. Given that, a random effect counts when either holds:

- **The block takes a level at every observation.** Each level holds one observation time of one subject, as `[STUDY, TIME]` does with one subject per study. The block is then a free curve per subject at the observed times, so it reproduces any per-subject effect: every random effect that reaches `y` counts, whether through an individual parameter, the readout, or a compartment state (`ETA_CL` on `CL`, read as `central / V`). Two records of a subject at one time that share a level count as one observation only when the data cannot tell them apart: the same occasion, compartment and record covariates, and no dose, reset or (on a model with a lag time) lagged arrival between a trough listed first and the sample after it. Two arms of a study at one visit, keyed as occasions or by `TRT`, differ: an η on the drug effect alone (`DRUG = TRT * EMAX * exp(ETA_EM) * ...`) is no shift common to both arms, which is all a level is, so it does not count. ferx then measures the block on the data, as described below.
- **The block and the random effect reach `y` only together**, through one expression that is constant within a subject apart from the block itself. That is an individual parameter (`E0 = TVE0 + PLACEBO + ETA_E0`, or `TVPL = BASE + PLACEBO` followed by `PL = TVPL * exp(ETA_PL)`), or a sum or product in the readout (`y = E0 + PLACEBO + ...` with `E0 = TVE0 + ETA_E0`). Their effects on `y` are then proportional within each subject. What has to be constant is the smallest sum or product that collects every read of the two: it may read a data covariate only if that covariate is constant within every subject in the data, and it may not read `TIME`, `TAD`, `TAFD` or a state. A factor, term or function around it that reads neither does not matter, since it scales both effects alike: `E0 = (TVE0 + PLACEBO + ETA_E0) * (1 + 0.1 * OCC)` counts even though `OCC` changes within a subject, while `E0 = TVE0 + PLACEBO * (1 + 0.1 * OCC) + ETA_E0` does not, because there the factor sits inside the sum, on the block alone.

A parameter assigned more than once is read at the assignments that reach the read, in statement order. Inside `E0 = E0 * (1 + 0.1 * OCC)`, the `E0` on the right is the value assigned before that line, so writing `E0 = TVE0 + PLACEBO + ETA_E0` and then `E0 = E0 * (1 + 0.1 * OCC)` counts exactly as the one-line form above does, and so does the same model written through a fresh name (`E0A = ...`, then `E0 = E0A * ...`). Each assignment is judged on its own: it is the shared expression when it is constant within a subject and every route of the block and the random effect to `y` passes through it. So `E0 = TVE0 + PLACEBO + ETA_E0` counts even when a later line doubles `E0` on a condition that varies within a subject. An earlier assignment that a later one overwrites before anything reads it is on no route and does not matter. One that another parameter reads first is a route of its own: with `C2 = E0` written before `E0` is reassigned, and `y` reading `C2`, the reassigned `E0` alone is not the shared expression. When every branch of an `if` assigns the parameter, the branch assignments are also judged together, and a branch condition that varies within a subject keeps them from counting as one shared expression.

A random effect on a parameter that `y` never reads does not count. Nor does one that enters `y` only through a time-varying term, such as `EMAX` in `EMAX * TIME / (TIME + ET50)`, when the block does not take a level at every observation: on `[STUDY, VISIT]` with several times per visit, it stays identified.

A nested block that absorbs a random effect defaults to `sum_to_zero_within`. An explicit `none` is refused. So is an explicit `sum_to_zero` or `ref` when another θ carries the direction that contrast removes, which is typically an intercept (see [When nothing carries the levels’ mean](#when-nothing-carries-the-levels-mean)). A **one-column** block has no within-group rescue. `PLACEBO[STUDY]` with one subject per study, next to `E0 = TVE0 + PLACEBO + ETA_E0`, makes each level the same quantity as that subject’s random effect, under every contrast, so it is refused, with the advice to remove the block or drop the random effect. Fitted anyway, ω collapses to 0. With two or more subjects per study the same model binds, since the random effect is then identified from the spread within each study.

##### When nothing carries the levels’ mean

The refusals above assume the model has an intercept. Under `none` the levels reproduce the random effect outright. Sum-to-zero takes one direction away from the levels, their common mean, and `ref` takes the reference level. The random effect keeps that direction unless another θ carries it: a `TVE0` read on every record, or any θ whose effect is a combination of the levels’. Some models have no such θ. In `E0 = TVE0 * (1 + 0.1 * OCC) + PLACEBO + ETA_E0`, with `OCC` varying within each subject, `TVE0` moves every record by a different amount. Sum-to-zero and `ref` then bind the one-column block, `auto` takes sum-to-zero, and `none` alone is refused. The random effect is identified, but only through that one direction, however many subjects there are, so expect ω to collapse. On a simulated design of 20 subjects with ω² = 0.5, ferx and NONMEM 7.6.0 both estimate ω² ≈ 0. Their estimates agree, and ferx warns that ω reached its lower guard. Such a fit says the data cannot inform this random effect next to the block; it does not estimate ω.

The binder does not guess which case applies; it **measures** it (#1840). It checks whether each subject’s (or occasion’s) random-effect column, over the whole population, lies in the span of the other θ, the levels coded by the contrast, and the coarser random effects. It uses central differences at the two points the other checks use. The block binds under a contrast only when, at both points, everything is finite and some unit keeps a direction outside that span by at least `1e-6` (relative). Anything inconclusive keeps the refusal. The measurement reads the predictions only, so it runs on a model with a hazard, Markov or binary endpoint, or a `[diffusion]` block too; under a mixture it reads every class’s predictions, and holds a random effect only where every class holds it (#2421).

###### When the levels duplicate another θ

A θ whose effect is itself a combination of the levels rescues nothing (#1977). `TVB * D2`, on study 2’s records alone, carries the levels’ sum but not study 1’s reference level. Under `ref` it is then one of the coded levels’ own sums, so the model is aliased there too. The binder refuses a contrast whose coded levels are not independent of the other θ, by the same `1e-6`. So `TVB * D2` is refused under every contrast. So is an Emax term `EMAX * TIME / (TIME + ET50)` under global sum-to-zero and `ref` on `[STUDY, TIME]`, and a hand-coded region effect `TVB1 * (R1 - R2)` over two equal-size regions under sum-to-zero.

That refusal names the θ and the contrast it is aliased under (#1991). For `TVB * D2`, under every contrast, it says that under `contrast = ref` the coded levels move `y` exactly as `TVB` does. It adds that dropping the random effect would leave `TVB` aliased there, and advises removing `TVB` or the block. The random effect is not the cause, so the message does not suggest dropping it. The rank is checked even where the other θ already carry the random effect, as in `TVB * D1 + TVC * D2` with one subject per study. The θ named are gathered at both points the check uses. Where only two θ together carry the combination, as in `TVB * D2 + TVC * D2`, the refusal names both. There it does not advise removing the block: the two θ would still duplicate each other without it, so it advises removing them. When the sum-to-zero and `ref` contrasts alias different θ, the refusal says which θ each one leaves aliased. When the model cannot be evaluated at one of the two points, the refusal names no θ, since a removal checked at one point is not checked at the other.

A nested block refused under a global contrast keeps its refusal. When its coded levels are also aliased with other θ, the refusal names them. It then advises `sum_to_zero_within` or removing the block, not dropping the random effect. When the other θ duplicate each other without the block, it advises removing the named θ and dropping the random effect instead. A level at every observation is aliased with almost any θ.

The binder checks `sum_to_zero_within` before advising it. Next to an intercept, or `EMAX` next to `ET50`, a time course shared by every study, such as `EMAX * TIME / (TIME + ET50)`, is a combination of the within-study levels. The refusal then names those θ and advises removing them before using the within-group contrast, or removing the block. A nested block that resolves to `sum_to_zero_within` under `auto` is checked the same way, and refused naming those θ. Real data usually avoids this, because the drug term acts only on the treated arms.

A one-column block under `none` next to an intercept keeps its refusal too. It adds that a model without the random effect needs a global contrast, since under `none` the levels are aliased with the intercept.

The two contrasts can still disagree when a coarser random effect shares a direction with a θ. In `TVC * TIME * D2 + ETA_B * (1 + TIME)`, study 2’s `ETA_B` column minus `TVC`‘s is study 2’s level. That carries the levels’ sum but not the reference, so sum-to-zero is refused and `ref` binds; `auto` takes `ref`. The refusal names the contrast that binds.

Another level block counts as it will be coded (#1963). In `E0 = TVE0 * (1 + 0.01 * TIME * TIME) + B2 + PLACEBO + ETA_E0`, with `theta B2[OCC]` over three arms, B2 under sum-to-zero or `ref` carries none of the levels’ mean, so `PLACEBO[STUDY]` binds as it would without B2, exactly as for B2 written out as θ of that coding. Under `contrast = none` B2’s levels add up to a constant, which carries the mean, and `PLACEBO` is refused. A block that absorbs a random effect itself counts with every level.

###### Every block keeps its rank

Any model with a level block gets one rank check at bind time (#2421). The binder takes the Jacobian of every value the likelihood reads with respect to every free θ, each block coded under the contrast it resolves to, and refuses the model when that Jacobian is rank-deficient. `TVE0 + PLACEBO` under `contrast = none` is the common case: the levels sum to the intercept. The refusal names a minimal set of aliased θ and blocks, with each block’s contrast, and advises removing one of them or changing the block’s contrast. It names a contrast for one of those blocks when that alone gives the model its rank:

    `TVE0` and the levels of `theta PLACEBO[STUDY]` (`contrast = none`) are aliased: …
    Remove one of them, or change the contrast of `theta PLACEBO[STUDY]`.
    Under `contrast = sum_to_zero` on `theta PLACEBO[STUDY]` the model keeps its rank.

The advice does not promise that the model it leads to is identified. Whatever you change goes through the same check, so a second dependency is refused next, by name. In `LEVEL + Z + X * TIME + Y * TIME` under `none`, the refusal names `Z` and the levels; without `Z` the model is refused again, naming `X` and `Y`. The check is global, so it also refuses θ outside every block that alias each other, as `X` and `Y` do here, in any model with a block. A refusal’s advice to drop a random effect leads to the same check: drop the random effect from `TVB * D2` under `ref`, and the model is refused naming `TVB` and the levels.

Under `auto`, a block that absorbs nothing moves, when the model is rank-deficient, to the first contrast under which the whole model keeps its rank, in the order `sum_to_zero`, `sum_to_zero_within` (nested blocks), `ref`, `none`. The blocks are tried one by one, in declaration order, so of two `auto` blocks that alias each other only the first moves. A move that does not give the model its rank is still kept when it removes some of the deficiency, so two independent aliases, each cured by moving a different block, are cured in turn. A block that absorbs a random effect keeps its contrast; its certificate is then measured again against the moved layout, since a moved contrast changes what the other θ can carry. With `TVCL` fixed, `TVB * (STUDY - 2)` on three studies has levels summing to zero, so `auto` takes `ref`.

The values the check reads are the predictions, the residual-magnitude multipliers, the log-likelihood of each hazard, categorical or Markov record, and an SDE’s EKF process variance at each observation, all under each class of a mixture, and the mixing probabilities. Each record counts on its own, so a time slope a subject’s own records identify is not aliased with one level per subject. A block read only in `proportional(PROP * exp(TVERR + ERRSCALE))` is refused next to a free `TVERR`, and a model with a hazard or a mixture is checked like any other.

A model is refused only when it is rank-deficient at both points the check uses, as for a dead level. A block switched off at the initial estimates, such as `exp(PLACEBO * ETA_CL)` at η = 0, still binds. So does a model the check cannot evaluate at one point. A free θ that moves no value at either point, or a level no value reads at either point, is a rank the model lacks and is refused on its own: a θ alone is told to be removed or fixed, and a block whose level nothing reads to be removed or given another contrast. That catches a dead level in a model with a hazard, a mixture or a diffusion term, which the dead-level check does not measure. In a model without a level block, a θ that moves nothing is still frozen by the fit with a warning instead.

##### When no single expression reads both

Where no single expression collects the two, the binder **measures** instead (#1834). Proportional branches on a condition that varies within a subject (`if (OCC > 1) { E0 = S } else { E0 = 2 * (S) }`, with `S = TVE0 + PLACEBO + ETA_E0`), or a factor distributed over a sum (`(TVE0 + PLACEBO) * F + ETA_E0 * F`), still make the two effects on `y` proportional within each subject, but no rule on how the model is written can see every such case. So for each random effect the walk above does not settle, the binder computes, subject by subject (occasion by occasion, for a kappa), how much of the random effect’s effect on the predictions lies outside the span of the effects of the block’s levels there, by central differences at the initial estimates (random effects 0) and at a nearby point (each θ moved inside its bounds, the random effects near 0.05 and distinct from one another, so a term in `ETA_A - ETA_B` does not cancel). The random effect counts when that relative residual is below `1e-6` in every subject at both points; on the models in the test suite, absorbed ones come out below `1e-10` and identified ones above `5e-3`, on macOS and on Linux. Both points are needed: with `E0 = S + ETA_E0 * ETA_E0 * OCC` the random effect’s derivative is 1 at 0, and proportional there by accident. A subject observed once is the plainest case: with each level within one subject, a random effect that moves its single record is a multiple of the level there, whatever the model, and is refused. A kappa’s effect is taken over every record of its subject, though, against all of the subject’s levels (#1877): on an ODE model an occasion’s kappa also moves the next occasion’s records through the drug it leaves behind, so an occasion sampled once is not refused on that alone when the carry-over identifies it. The refusal says the absorption was measured, not where it sits.

###### Combinations of random effects

The measurement is joint over the random effects it measures at one unit — a subject’s ηs, an occasion’s kappas (#1878): the block can absorb a combination of two that neither reaches alone. With `E0 = S + (ETA_E0 - ETA_X) * (ETA_E0 - ETA_X) * OCC` and `ETA_X` read nowhere else, either random effect alone moves `y` with `OCC`, which the subject’s one level cannot follow; shifted together they leave the square unchanged and move `y` by a constant the level takes up. So each random effect is measured against the levels and the other measured random effects together, and the refusal names its partners (`` `ETA_E0`, moved together with `ETA_X`, ``). On a one-column block it says to drop one random effect from each combination: unlike two random effects each absorbed alone, dropping one breaks the combination it is part of. On a nested block each contrast is judged on the combination, so `sum_to_zero_within` binds when what the combination leaves the levels is a shift common to each group, as with `ETA_A + (ETA_A - ETA_B) * W` on `[STUDY, OCC]`. The others join only where they do not reproduce it on their own: two random effects that only duplicate each other are not the block’s to absorb. Read `ETA_X` anywhere else as well (`EMAX = TVEMAX * exp(ETA_X)`) and the joint shift moves `EMAX` too: the model binds.

Random effects at different units are not combined. On `[STUDY, OCC]`, `E0 = TVE0 + PLACEBO + ETA_E0 * W + KAPPA_E0 * (W + 1)` moves `y`, shifting the η by `c` and every occasion’s kappa by `-c`, exactly as a shift of every level by `c`, yet the block binds: that combination moves the kappa by the same amount on every occasion, and a shift common to several units is pinned by the random effect’s prior, as the same trade between an η and its kappas is in any model with both. It is the reason the block’s levels must lie within one unit of a random effect for it to be absorbed at all: with `E0 = TVE0 + PLACEBO + KAPPA_E0` on a `[STUDY]` block whose subjects each have several occasions, a level and every kappa of its subject shifted against it leave `y` unchanged too, and the block binds.

On a nested block the measurement also decides whether `sum_to_zero_within` rescues it. That contrast removes each group’s mean, so it helps only when the random effect moves `y` like a shift common to the subject’s levels. `ETA_E0 * (OCC - 2)` on `[STUDY, OCC]` moves it like the third occasion’s level minus the first’s, a combination that sums to zero within the group: the within contrast leaves that free too, so the block is refused under every contrast.

Like the shared-expression rule, the measurement judges the predictions: a block that also scales the residual error is refused when its effect on the predictions absorbs the random effect. The random effect on the residual error itself is the one exception ([below](#the-random-effect-on-the-residual-error)). Unlike the [dead-level check](#levels-with-no-effect), it runs on a model with a hazard, Markov or binary endpoint, a mixture, or an EKF diffusion term too (#2421): it judges the predictions, which those do not take away, every class’s under a mixture. A random effect that reaches only such a channel moves no prediction, and is not measured.

###### The random effect on the residual error

An `iiv_on_ruv` random effect scales the residual SD of every record of its subject by `exp(ETA_RUV)` and moves no prediction, so the predictions alone cannot see it (#1879). It is measured on each record’s prediction together with the log of its residual variance, and the levels with it. A block absorbs it where some combination of the subject’s levels scales the residual error as `ETA_RUV` does and leaves every prediction where it is. With one study per subject, `DV ~ proportional(PROP_ERR * exp(ERRSCALE))` on a `[STUDY]` block is refused under every contrast: each level and its subject’s `ETA_RUV` are the same number, and the fit would push `ETA_RUV`’s ω to zero, informed only by its prior. The refusal says that `ETA_RUV` scales the residual error and moves no prediction. A record whose variance the likelihood cannot score as written, such as a proportional error at prediction 0 on a sample before the dose, is left out of the comparison: the likelihood puts a fixed floor there, which no level and no random effect moves. The verdict does not depend on the units of `y`.

Two models that look alike bind. A block on the additive part alone, `combined(PROP_ERR, ADD_ERR * exp(ERRSCALE))`, changes the variance by an amount that follows the prediction, which a constant `exp(ETA_RUV)` scale cannot follow. A block on the prediction, `y = central / V * exp(ERRSCALE)` under a proportional error, scales the residual SD exactly as `ETA_RUV` does, but it also moves the prediction, which `ETA_RUV` does not. On a nested `[STUDY, OCC]` block, `ETA_RUV` is a shift common to the subject’s levels, so `sum_to_zero_within` leaves it identified, and auto takes that contrast.

#### Kappas

A kappa (an inter-occasion random effect) follows the same rule, with an **occasion of one subject** in place of the subject. It counts only when each of the block’s levels lies within one occasion, and a covariate in the shared expression must be constant within each occasion rather than within the subject.

So the layout of the occasions decides it. In the MBMA layout the arms of a study are the occasions and each arm carries the study’s full visit grid; a `[STUDY, TIME]` level then holds one record of every arm, and the between-arm kappa does not count. `PLACEBO[STUDY, TIME]` with `ETA_E0` and `KAPPA_ARM` on the same baseline binds within-study, the kappa estimated from the spread between arms. When the occasions split a subject’s records into periods instead, or the block is keyed on the occasion itself (`PLACEBO[STUDY, OCC]`), the levels nest in the occasions and the kappa counts.

The occasions are the ones the fit uses: the `iov_column` data column, or the ones `iov_occasion = dose` or `time(...)` derives. Data with no occasions gives a kappa nowhere to count; the fit then refuses the missing occasions itself.

A kappa can also sit inside the shared expression of an η, as in `E0 = TVE0 + PLACEBO + ETA_E0 + KAPPA_ARM`. The check reads it as constant within the subject. That is exact when the kappa is added to the expression, or multiplies all of it (`(TVE0 + PLACEBO) * exp(KAPPA_ARM) / (1 + ETA_E0 * X)`). When it does not separate from the block, as in `TVE0 + PLACEBO * exp(KAPPA_ARM) + ETA_E0`, the η is identified only through the spread of the kappas between a subject’s occasions, and the block is refused as if that spread were zero. The check never binds a block that leaves the model unidentified this way.

#### Two random effects

When the block absorbs two random effects — an η and a kappa, or two η on different parameters — it is refused under every contrast. Within-group sum-to-zero leaves each subject’s mean to one of them, and the levels then reproduce the other: on `[STUDY, TIME]` with one subject per study, `ETA_E0` on `E0` and `ETA_EM` on `EMAX` are each fine alone, but not together. Drop one of the random effects, or remove the block.

A **one-column** block that absorbs two random effects has neither rescue. It is a single group, so there is no within-group contrast, and each of its levels lies within one subject (one occasion, for kappas), so it absorbs each random effect on its own: dropping one leaves the other absorbed. The message says to remove the block or drop all of them (#1880).

One case is named differently. When every subject has a single occasion and the kappa is read by the same parameters as the η, the kappa *is* the η by another name: the model is unidentified with or without the block, and the message says so. On a one-column block it adds that the block has to go as well, since either random effect left alone is the same quantity as each level.

#### Levels with no effect

A level whose θ changes nothing the likelihood reads cannot be estimated on its own. The typical case is a level that holds only records at `TIME = 0`, where the block is read through a factor that vanishes there: `PLACEBO * TIME`, an Emax term `EMAX * TIME / (TIME + ET50)` with the block on `EMAX`, an ODE state that starts at its initial value, or a clearance read at its own dose time.

Whether that costs the model anything depends on the contrast. A contrast that codes such a level through the others loses nothing: the reference level under `ref`, and one level per group under sum-to-zero, whose value is then minus the sum of the rest. One that gives it a θ of its own does: any such level under `none`, one outside the reference under `ref`, two in one group under sum-to-zero. On `PLACEBO[STUDY, TIME]` with a `TIME = 0` level in each study, global sum-to-zero, `ref` and `none` are refused, and `auto` takes `sum_to_zero_within`, which has one such level per study. One more case is refused: when the block absorbs a random effect that does not read those records either, the level takes its study’s within-group constraint, and the other levels are left free to reproduce the random effect.

A refusal lists the levels, names a contrast that would carry them when there is one, and — when they hold only `TIME = 0` records — suggests keying the block so those records share a level with a later time, or reading the block where it acts at `TIME = 0`.

The check compares every record’s prediction and residual magnitude after a step in each level’s θ, at two points: the initial estimates, and a nearby point with every non-`FIX` θ moved inside its bounds and each random effect moved by a different amount from 0.05, the same two points the other level checks use, so a block read through a difference of random effects (`exp(PLACEBO * (ETA_CL - ETA_V))`) is live (#1852). A level counts as having no effect only when nothing changes at both. A block that acts only through a θ initialised at 0 therefore binds; one whose θ is fixed at 0 does not. Two points are not a proof: a θ that switches the block off near its initial estimate (a lag, a threshold) can make a live level look dead at both, which the refusal says. A point where anything evaluates non-finite says nothing, and the level counts as live. A model with a hazard, Markov or binary endpoint, a mixture or a `[diffusion]` block is not checked, since those read the block through channels the check does not compare.

### Fitting at this scale

Two defaults are tuned for the handful-of-parameters models everything else in this engine is, and switch automatically once a block makes the problem large:

- **Optimizer.** `optimizer = auto` picks BOBYQA when no analytic gradient is available. BOBYQA interpolates a quadratic over the whole parameter space, so its model grows quadratically in the parameter count; above 64 free coordinates `auto` takes `nlopt_lbfgs` instead, whose finite-difference cost is linear. An explicit `optimizer = bobyqa` is still honoured, with a warning.
- **Covariance.** The default `covariance_method = r` builds the exact analytic R-matrix, one pass per subject, wherever it is in scope (see [Covariance step warnings](../warnings.llms.md#codes-covariance)), and keeps it at any parameter count. Outside that scope `R` is a finite-difference Hessian that re-converges every subject’s EBEs at each of `2n²` objective evaluations — around 1.3 million population objectives at 800 parameters — so above 100 free coordinates a *defaulted* covariance method routes to the score cross-product (`covariance_method = s`, one pass) with a warning. Setting `covariance_method = r` explicitly forces it, and says what it costs. An explicit `covariance_method = rsr` builds the same `R`, is never routed, and is told the same.

A block of 20 or more coefficients also leaves the main estimate table and gets its own compact summary (count, min, median, max) on the console. Every θ the block has counts toward the 20, `FIX` or not; a dependent level of a constrained contrast has no θ and does not. The fit YAML writes every independently estimated coefficient under `theta_blocks:`; constrained dependent levels are derived values, not estimates. A `FIX` coefficient is never counted as free: a fixed block reports `PLACEBO 0 free, 21 FIX coefficients`, and the YAML’s `n_free_coefficients` and `n_fixed_coefficients` split the count the same way, with each fixed coefficient listed as `fixed: true` and no SE. The min, median and max cover every coefficient, fixed or not, because a fixed level is still the value the model predicts with. A block is usually fixed as a whole by its `FIX`, but a single θ can be fixed too (from the Rust API, through `ModelParameters::theta_fixed`, or when ferx freezes a θ with no effect on the objective), so a block can also be partly fixed (#1891). To read a dependent level’s value, standard error or SIR interval, use `theta_level_values` ([Level labels and values](../api/fitting.llms.md#level-labels-values)).

Analytic sensitivities pass straight through a gather — `∂f/∂θ_k` is exact on the adjoint’s tape — and the adjoint’s cost does not grow with the number of θ, so a level block of any size keeps the exact gradient (#2093). Before that, a block past the forward provider’s 24-axis dual dispatch fell back to finite differences per subject; the guards above still matter for the size of the estimation problem.

#### Profiled level blocks

> **Maturity: beta** ([\#1065](https://github.com/FeRx-NLME/ferx-core/issues/1065)).

A block marked `profile` takes its levels out of the optimizer’s search. They are solved for instead:

    theta PLACEBO[STUDY, TIME, contrast = sum_to_zero_within](0.0) profile
    theta PLACEBO[800](0.0) profile

At every outer evaluation, ferx sets the levels to the exact minimiser of the FOCE/FOCEI objective over the block, for the structural parameters being tried. It does this by Newton on the **total** gradient, which includes the levels’ effect on η̂. Where the outer gradient is analytic, that gradient is the adjoint’s exact one, one recording per subject per Newton step. Elsewhere, and under `gradient = fd`, it is a central difference with each subject’s EBE re-solved at every point (#2109). On the 100-study placebo fit with `sum_to_zero_within` levels (8 visits per study, 700 levels), the adjoint removed 87,906 of the 91,160 EBE re-solves in the outer optimizer’s profile solves. The fit with its covariance step took 1.0 s instead of 1.9–2.0 s, at the same OFV and with the same 31 evaluations (Linux aarch64, one thread, \#2405). With `verbose`, a profiled fit prints these counts when its outer optimizer stops, before the covariance step. The count covers the optimizer’s evaluations only: the flat-θ pre-flight’s solves and the covariance step’s are not in it. The optimizer then searches only the structural θ, Ω, Ω_IOV and Σ. A placebo model with 800 levels and 5 structural parameters becomes a 5-dimensional search, and the default covariance stays `r`. Under `optimizer = auto` a profiled fit runs L-BFGS: at the solved levels the gradient over the structural parameters is the ordinary outer gradient with the levels held (envelope theorem), and the profile objective is smooth enough for it, where BOBYQA stopped early on the test fixture. `bobyqa` and `slsqp` can be chosen explicitly; `nlopt_lbfgs`, `lbfgs` and `bfgs` all run the same NLopt L-BFGS (from the model file they always do, profiled or not). `trust_region` and `mma` are refused. With no `outer_ftol` set, a profiled L-BFGS or SLSQP fit stops on a relative objective change of `1e-8`, not the unprofiled `1e-6`, and its `xtol_rel` is `outer_xtol` capped at `1e-6`. Both are tests on one iteration, which L-BFGS can meet while still descending: from a nearby start of the profiled MBMA anchor, a fit reported `converged: true` 2.2e-5 above NONMEM’s optimum, and fits that had reached it were reported not converged on NLopt `Failure`. So a stop is then verified: a fresh run from the best point must lower the OFV by no more than `1e-6`, or another follows (up to four). The fit is `converged` when one does, whatever NLopt’s status, and not converged if four runs still improve it (#2285). An explicit `bobyqa` keeps the unprofiled stops for its first run, and a tolerance stop is then polished as an unprofiled BOBYQA fit’s is: restarted from the best point at `xtol_rel = min(outer_xtol, 1e-7)` and `ftol_rel = min(outer_ftol, 1e-10)`, under the same `1e-6` rule (#2336). Before, its first stop was reported converged: on the MBMA anchor, from 18 starts around the model file’s, up to 32 OFV above NONMEM’s optimum. With the polish each landed within 2e-6 of it, reported converged, for 2.4 times the objective evaluations over the grid (1.4 to 10 times per start; macOS arm64).

##### What the profiled outer loop shares with the unprofiled one

The profiled outer loop is a separate driver, but it does the same housekeeping as the unprofiled one (#2136):

- **Flat θ.** A structural θ the objective never reads (an unmapped parameter) is frozen at its initial value, with the same `has no effect on the objective` warning as an unprofiled fit, and reported as `FIX`. The check uses the profile objective, with the levels solved.
- **Checkpoints.** `checkpoint` writes the best point so far with the levels at their solved values, so a resumed fit starts its first profile solve from them.
- **Optimizer trace.** `optimizer_trace = true` writes one row per evaluation. The `val:` columns show the levels at their solved values. Their `grad:` columns are `NA`, because the optimizer does not search over the levels. The `method` column names the objective the levels are solved under: `foce`, `focei`, `laplace` or `agq`. A quadrature stage is traced `laplace` at one node and `agq` above one, `focei` with `n_agq > 1` included — the same labels as an unprofiled fit’s trace.
- **Per-subject gradient fallback.** If a subject cannot get the analytic outer gradient at some trial point, its finite-difference replacement re-solves its EBE (the reconverged gradient), whatever `reconverge_gradient_interval` says. The fixed-EBE replacement leaves out how η̂ moves with θ, and that error is enough to stop the profiled L-BFGS early. The same holds inside the profile solve: a subject the adjoint cannot serve, or whose inner solve stopped short of its mode (the adjoint gradient is exact only at a mode), gets the re-solved central difference for its level gradient. A Nelder–Mead fallback counts as stopped short only when it was not certified stationary; a certified one keeps the adjoint, as a converged BFGS solve does (#2539). `W_PROFILE_FD_GRADIENT` gives the number of such subjects, once for the fit and once for the covariance step (#2109, \#2405). The covariance step’s exact level Hessians fall back the same way, with a warning of their own. A subject with fewer rows (Gaussian observations plus time-to-event, binary and Markov records, \#2111) than `min_obs_for_convergence_check` whose inner solve stopped short (an uncertified Nelder–Mead fallback included) still takes the re-solved differences, but these warnings do not count it, as the fit’s unconverged-EBE count does not (#2408).
- **The log-packing floor.** A structural θ that the optimizer drives onto ferx’s internal `1e-10` floor while the objective still falls as it rises is restarted from its start, or the fit is reported not converged (#2339, [A THETA on the log-packing floor](../estimation/optimizers.llms.md#log-packing-floor)). On the profiled MBMA anchor, every start with the baseline at 52 or more used to stop there, `converged = true`, 171.9 OFV above NONMEM’s optimum. The same anchor has a genuine second mode at OFV ≈ 104.68, where ω(ETA_EM) has collapsed, and both ferx and NONMEM report it as converged from a start near it. Try more than one start when the baseline’s start is uncertain.
- **A collapsed variance.** A free variance that the optimizer leaves below 1/1000 of its initial value while the objective still falls as it rises is re-inflated to its initial value and the fit resumed, or the fit is reported not converged (#3005, [A variance collapsed far below its start](../estimation/optimizers.llms.md#variance-collapsed-below-start)).
- **A variance short of its guard.** A free variance that the optimizer leaves just above its internal lower guard while the objective is lower on the guard is resumed from the guard, or the fit is reported not converged (#2832, [A variance stopped short of its guard](../estimation/optimizers.llms.md#variance-short-of-guard)).
- **Ending above its start.** A fit whose reported objective is materially above the one its first evaluation scored is reported not converged, with `W_ABOVE_START` (#2519, [When the fit ends above its start](../estimation/foce.llms.md#above-start)). Both are profile objectives, with the levels solved. A start whose profile solve fails outright at a small `inner_maxiter` is first re-scored at `inner_maxiter = 200` (#2619, [When the start cannot be scored](../estimation/foce.llms.md#above-start-unscored)).

##### Agreement with the unprofiled fit

Nothing about the model changes. The objective is the one the unprofiled block minimises, so a likelihood-ratio test against an unprofiled model is valid, and the OFV and the structural estimates agree with the unprofiled fit’s to the optimizer’s tolerance. Where the outer gradient is analytic, the standard errors agree too: both steps are exact Hessians of one objective (#2109). At one shared point (`tests/profiled_levels.rs`, C1) they differ by at most 1.3e-8 relative on any SE.

Off that route (`gradient = fd` or `analytic_cov_hessian = false`), the profiled step differences the profile objective over the structural parameters, re-solving the levels at every point, and the standard errors agree only to that stencil’s accuracy. Its error is about ten times what the unprofiled stencil makes at the same step, so a profiled fit steps its structural (`A_p`) stencil at `3e-3`, not the global default `1e-2`, unless you set `fd_hessian_step`, in which case it uses yours (#2414). At the C1 point, against the exact unprofiled R-matrix, the stencil gives 7.4e-4 relative on a structural SE, 3.6e-5 on a level SE and 9.6e-4 on the Ω and κ SEs; at `1e-2` the structural gap was 7.5e-3. A smaller step helps only until the re-solved objectives’ noise takes over, and that point depends on the inner tolerance. On a nested fixture with a `correlation` line, at `inner_tol = 1e-8` the gap is 2.3e-4 at `2e-3`, 8.6e-3 at `1e-3` and 7.0e-2 at `5e-4`. At the default `inner_tol` it is 5.2e-3 at `1e-2`, 1.3e-3 at `3e-3` and already 2.5e-3 at `2e-3` (macOS arm64). Two separate fits also stop at slightly different optima, which adds to it: on ferx-r’s `mbma_placebo` example the structural SEs differed by up to 0.4% and the OFV by 6.6e-7 (macOS arm64, core `5bd862b8`, before \#2109).

The levels are still estimated parameters: they stay in `theta`, count in `n_parameters` and BIC, and get standard errors. `FitResult.profiled_blocks` and the YAML’s `theta_blocks.<name>.profiled: true` name the block.

##### When to profile

`profile` pays off when a block has many levels, since they leave the outer search. On a small model it can be slower than the unprofiled fit, because every outer evaluation re-solves the levels and every EBE with them. On ferx-r’s `mbma_placebo` example (6 studies) the profiled fit takes 1.7 s and the unprofiled one 0.1 s, both reaching OFV 97.0700 (Linux aarch64, one thread, core `a481f002`).

A global `contrast = sum_to_zero` costs about the same as `sum_to_zero_within`. Its dependent level is minus the sum of every other level, so in θ a subject that reads it reads the whole block. ferx instead solves the dependent level as a coordinate of its own, tied to the others by one constraint, so each subject is still differenced over its own levels only (#2135). On the 100-study × 8-visit placebo fixture (`tests/data/profile_mbma/s1_profile.ferx` without its `ETA_E0`, with `contrast = sum_to_zero`, on its data before \#2326), one profile evaluation took 85 s before this change and takes 1.5 s now. The whole fit, covariance step included, takes 108 s (macOS arm64, 8 threads). Before, it did not finish in 5,400 s on Linux CI.

##### Standard errors

`covariance_method = r` needs the Hessian of the profile objective over the structural parameters, which gives the structural block of the full `R⁻¹`, and the objective’s Hessian in the levels (`D`) and its mixed θ-level Hessian (`B`) for the level blocks. Where the outer gradient is analytic, all three are exact (#2109). Each subject’s Hessian over the structural parameters and its own levels comes from one adjoint pass, and the profile Hessian is the Schur complement `A − BD⁻¹Bᵀ`. A subject the adjoint cannot serve, or whose inner solve stopped short of its mode, takes central differences of its own term for its three blocks, its EBE re-solved at every point, and a warning reports it; the Schur complement is kept (#2417). Otherwise (`gradient = fd`, `analytic_cov_hessian = false`) the profile objective is differenced over the structural parameters, the levels re-solved at every point, and `D` and `B` by central differences with the EBEs re-solved. On the 100-study × 8-visit placebo fixture the exact route takes the covariance step from 2.25 s to 0.09 s, and from 3.56 s to 0.16 s under a global `sum_to_zero` (Linux aarch64, one thread).

`s` and `rsr` work as they do unprofiled (#2108), over every parameter, levels included. `rsr` is `R⁻¹SR⁻¹` with the profiled `R⁻¹` above and the unprofiled score cross-product `S`. Its structural block is the sandwich of the efficient scores `sᵢθ − BD⁻¹sᵢβ`, where `D` and `B` are the level and θ-level Hessians, so it is the structural block of the unprofiled sandwich. `s` is `S⁻¹` and needs no Hessian, so the step is one pass over the subjects. Like the unprofiled `s`, it needs more subjects than free parameters. A level per study (an MBMA block over `[STUDY, TIME]` with one subject per study) leaves `S` rank-deficient, and `s` then reports no SEs and says so. With the exact profiled `R⁻¹` the profiled and unprofiled `rsr` agree to 1.4e-8 relative on every SE at one shared point (`tests/profiled_levels.rs`, C4), on a model nonlinear in η, next to an arm κ, and next to a `car1` line. On the finite-difference route the profiled `R⁻¹` is the stencil above, so `rsr` carries its error twice: a profiled `rsr` structural SE is 4.7e-3 relative from the exact value at the profiled default step `3e-3`, 4.1% at `1e-2` and 6.3e-4 at `fd_hessian_step = 1e-3`. A smaller step helps only while the profile objective’s noise stays below its truncation error. With nested levels and a `correlation` line, `1e-3` is past that point. `s` builds no Hessian and agrees to 3e-10.

On a block whose levels are each read by one subject, such as one subject per study, `rsr`’s level SEs are not usable. At `β̂` each such level’s own score is zero, or nearly so on a model nonlinear in η. So the sandwich carries almost none of the level’s own variability. On ferx-r’s `mbma_placebo` example, the `rsr` level SEs are 1.5–4.8× smaller than `r`’s. The unprofiled `rsr` gives the same numbers: this is the estimator, not the profile. Read level SEs from `r` there. A fit or `run_covariance` that reports `rsr` SEs for such levels says so with `W_COV_RSR_ONE_SUBJECT_LEVELS`, naming each block, how many of its levels a single subject reads, and one of them.

If the Hessian of the profile objective is not positive definite, the step reports no standard errors and lists its eigenvalues. `covariance_fallback = sir` then gets the same \|λ\|-rectified proposal the unprofiled step builds, inflated 4×. That proposal is extended over the levels by the same block formulas, so the SIR draws include them (#2136). `run_covariance` on a profiled fit, in memory or reloaded from a `.fitrx` bundle, repeats this step bit for bit (#2173). The step starts by re-solving the levels at the estimates. That solve goes through the same EBE guard as an optimizer evaluation. If it leaves more than `max_unconverged_frac` of the subjects unconverged, or rejects any subject at its inner start (whatever `max_unconverged_frac` is), the step reports no standard errors and names the counts. `covariance_wall_time_secs` includes that solve (#2214).

##### When it applies

The solve is a least-squares step, so the block must enter every prediction as `c × block` plus terms that do not read it, with `c` taken from the data alone (`/ WPSE` is fine). Each of the following is refused, never fitted some other way:

- the block reached through a function (other than one logit or probit link around the whole prediction or the implicit one of a `[binary_model]` predictor, see [Through a link](#through-a-link)), a power, a state, a divisor, a parameter coefficient, or an `if` whose condition reads more than data; two reads multiplied or divided; read with a second profiled block; or read by no prediction at all (`E_PROFILE_NOT_LINEAR`);
- `FIX` on the block, which leaves nothing to solve, and a box that is a point, is empty or does not hold the init (see [Bounds on a profiled block](#bounds-on-a-profiled-block));
- any method other than `foce`, `focei` or `laplace`, a non-additive or log-transformed residual error, M3, a time-to-event or `[markov_model]` endpoint, a `[mixture]`, `[diffusion]` or FREM model, `optimizer = trust_region` or `mma`, `global_search`, or a parameter prior (`E_PROFILE_SCOPE`).

Under `method = laplace` (one node) the levels minimise the Laplace objective the fit reports, with each subject scored by its own `½log|H|` term (#2107). The Newton step keeps the least-squares matrix. That matrix is exact for a model linear in its random effects, so such a model still profiles in one step, at the same levels as `focei`. On a model nonlinear in them it converges at the same rate as under `focei`. Under adaptive quadrature (`n_agq > 1`, with `laplace` or `focei`) the levels minimise that stage’s quadrature objective in the same way. `n_agq = 1` is the Laplace solve above, and a profiled quadrature fit reaches the unprofiled one’s optimum and standard errors (#2107). A grid too large to evaluate is refused for every quadrature fit, profiled or not (`E_AGQ_GRID_TOO_LARGE`).

Random effects on the block’s rows are fine (the binder’s identifiability rules apply as they do unprofiled), and so is a prediction nonlinear in them. So is a residual `correlation cs|ar1|car1(RHO) by …` line, with kappas and nested levels (#2110): the solve’s Newton matrix is a difference of the objective itself, and its gradient is the adjoint’s over the same marginal (or a difference of the objective), so both read the line’s dense residual covariance as the objective does. The line keeps its own refusals, which come first, such as `cs` over the groups of a kappa-carrying level ([Residual correlation](../model-file/residual-correlation.llms.md#with-a-profiled-level-block)).

An `if` on data and a sum of reads are affine too, and are accepted (#2114):

    if (WT > 70) {
      B = PLACEBO * 2
    } else {
      B = PLACEBO
    }
    C = if (WT > 70) PLACEBO * 2 else PLACEBO
    D = PLACEBO * X + PLACEBO * Z

Each is `c × PLACEBO` with `c` from the data: `if (WT > 70) 2 else 1` for `B` and `C`, `X + Z` for `D`. A branch may also leave the block out, which is `c = 0` on its rows. The condition must read data only. One that reads a θ, an η or the block itself is refused, and so is every `max`, `min` or `clamp` of the block, since each compares the block. Every branch must itself be affine: a branch giving `PLACEBO` under one condition and `exp(PLACEBO)` under the other is refused, naming the `exp`.

##### Through a link

A bounded endpoint, such as an observed proportion, can read the block through one logit or probit link, as long as the link is the whole prediction (#2111, \#2603):

    [individual_parameters]
      LP = TVL + PLACEBO + ETA_S + EMAX * TRT

    [structural_model]
      y = inv_logit(LP)

`expit` is the same link, and `pnorm` is the probit one (`y = pnorm(LP)`, `Φ(LP)`). Either may also be written inline (`y = inv_logit(TVL + PLACEBO + …)`), through a parameter (`P = inv_logit(LP)`, `y = P`), or on every branch of an `if` on data (`P = if (TRT > 0) inv_logit(LP) else inv_logit(LP2)`, or the same as two assignments). Inside the link the rule above applies unchanged: the argument must read the block as `c × block` plus terms that do not read it. A function inside the link is refused by name, as it is anywhere. So is a link that is not the whole prediction, such as `100 * inv_logit(LP)`, `inv_logit(LP) + E`, a link inside a link, or a link on only some branches of an `if`. The refusal says so.

The solve is then a generalised linear model, not least squares, so the least-squares Newton matrix no longer fits it. The solve takes the exact Hessian of the fit’s own objective from the adjoint instead, so it converges quadratically (three steps per study on the test fixture). Where the adjoint cannot serve a subject, or under `gradient = fd`, it takes the second differences of the objective with the random effects re-solved at every point, which converge as fast and cost `2k²` EBE re-solves for a subject reading `k` levels. Away from the optimum that Hessian can be indefinite; the solve then damps it until it is positive definite, which costs steps but keeps each one a descent step. `verbose` reports how many matrices of each kind it took. The profiled levels reach the unprofiled fit’s optimum under `foce`, `focei`, `laplace` and adaptive quadrature, and NONMEM’s, with every level a `THETA`, under FOCEI and LAPLACE (see `nonmem_anchor/README.md`). Under `pnorm` the profiled and unprofiled objectives agree at the same point, as they do under `inv_logit`.

A `[binary_model]` predictor reads a profiled block the same way, its link implicit (#2111), and that holds for `probit =` as for `logit =` (#2603):

    [binary_model]
      cmt   = 1
      logit = TVL + PLACEBO + ETA_S + EMAX * TRT

The predictor must read the block as `c × block` plus terms that do not read it; a function there is refused by name, as in `y`. Each binary record is scored at its own level, and the solve takes the exact Newton matrix as above. On a binary row `foce`, `focei` and `laplace` are one objective, the Laplace form, and adaptive quadrature is another; the profiled levels reach the unprofiled objective under each, and NONMEM’s `METHOD=COND LAPLACE LIKE` objective with every level a `THETA` (see `nonmem_anchor/README.md`). A model may mix Gaussian and binary rows. A block in a model with a time-to-event or `[markov_model]` endpoint is refused with `E_PROFILE_SCOPE`, which names that endpoint.

##### Bounds on a profiled block

A profiled block takes bounds like any θ block (#2112):

    theta PLACEBO[STUDY, TIME, contrast = sum_to_zero_within](0.0, -10.0, 2.5) profile
    theta PLACEBO[STUDY, TIME](0.0, -10.0) profile

The levels are then, at every outer evaluation, the exact minimiser **over the box** of the same objective the bounded unprofiled block minimises. The Newton step becomes a box-constrained quadratic step per group of coupled levels: a level the step would carry past its bound stops on it, and the other levels re-solve with it held there, which is not the same as clamping the unconstrained step when levels are coupled. A level that ends on its bound is written as the bound value itself. A box no level reaches leaves the fit bit for bit as it is without one.

The bounds apply to the block’s free θ, as for an unprofiled block, so under a sum-to-zero contrast they bound the free coefficients and not the dependent level, which has no θ and is never held. An upper bound alone is written `(init, -1e9, upper)`. The box must hold the init (the solve’s first iterate) and must not be a point; under a constrained contrast it must contain 0 without a bound at 0, as unprofiled. A profiled level with `lower = 0` can reach exactly 0: unlike an unprofiled θ it is never log-packed.

A level the solve holds on its bound is reported with a `BoundaryEstimate` warning (`Profiled level(s) on a declared bound: …`), so `estimate_near_boundary`, bootstrap’s skip and strict mode treat it as they treat a θ on its bound. The outer gradient needs no change: the box does not depend on the structural parameters, so the envelope theorem still holds with a level on its bound.

The covariance step holds a level on its bound there, as it holds a `FIX` θ: the step re-profiles only the free levels, the held level’s row and column of the covariance are zero, and its standard error is printed as not available (`se: ~` with `at_bound: true` in the YAML, `N/A` on the console). Every other standard error is computed with it held, and the warning then adds a sentence saying so. `FitResult.profiled_levels_at_bound` lists the held levels’ θ indices. This is not what the same block **unprofiled** reports: the unprofiled step differences straight through the bound, as if the level were free, and on the anchor below its SE for the held level’s study-mate is 7.8% larger. Every `covariance_method` (`r`, `s`, `rsr`) holds the level the same way, and `run_covariance` on a saved fit holds the same levels, since they follow from the estimates and the box alone. The uncertainty samplers hold it too: every asymptotic draw and every SIR resample has the held level at its bound, as they keep a `FIX` θ.

`run_covariance` re-profiles the levels from the estimates it is handed before it runs. When those are not the profile solve’s (edited after the fit), the levels move, and the step runs where they moved to. It then reports those re-solved levels as the estimates, with their standard errors, so a level moved onto its bound shows the bound next to `at_bound: true`. A `W_COV_PROFILED_LEVELS_RESOLVED` warning says how many levels moved and names the largest move. The objective and the EBEs stay the incoming fit’s.

On the profiled MBMA anchor with `(0.0, -10.0, 2.5)`, which holds one level on its upper bound, NONMEM fits the same model with that `THETA` `FIX`ed at 2.5. ferx, handed NONMEM’s structural optimum, pins the level itself and matches NONMEM’s OFV to 4e-8, the other levels to 3e-5 standard errors, and NONMEM’s `$COV` level SEs to 0.5% (`nonmem_anchor/README.md`, *Profiled level blocks*).

##### Validation

On a synthetic 12-study set where the drug effect is nonlinear in η and a between-arm κ shares the block’s rows, NONMEM fits every level as a `THETA`. ferx is given only NONMEM’s structural optimum, and solves the levels itself. Its OFV is NONMEM’s to 5e-8, its levels are NONMEM’s to 1e-5 standard errors, its structural SEs are within 1% of NONMEM’s profile likelihood, and its level SEs are within 1% of NONMEM’s `$COV` (`nonmem_anchor/README.md`, *Profiled level blocks*).

## Omega (Between-Subject Variability)

### Diagonal omega

    omega NAME ~ value          # value interpreted as variance (default)
    omega NAME ~ value (sd)     # value interpreted as standard deviation
    omega NAME ~ value (variance)   # explicit no-op equivalent to no annotation

- **NAME**: Random effect name (used in `[individual_parameters]` as `ETA_XXX`)
- **value**: Initial value. Default scale is **variance** (the diagonal element of the omega matrix). Append `(sd)` to specify a standard deviation instead — the parser squares it before storing. The optimizer always works on the variance scale internally.

Example (variance scale, default):

    omega ETA_CL ~ 0.07
    omega ETA_V  ~ 0.02
    omega ETA_KA ~ 0.40

Equivalent declaration using SD coding (`(sd)` annotation):

    omega ETA_CL ~ 0.265 (sd)    # ≡ ~ 0.0702
    omega ETA_V  ~ 0.141 (sd)    # ≡ ~ 0.0200
    omega ETA_KA ~ 0.632 (sd)    # ≡ ~ 0.400

#### Choosing the scale: variance or SD

Each variance represents the between-subject variability for that parameter. For a log-normally distributed parameter the coefficient of variation is `sqrt(exp(variance) - 1) * 100`, which is what ferx reports as CV% (#1858). For a small variance it is close to `sqrt(variance) * 100`: `omega ETA_CL ~ 0.09` is a 30.7% CV (30% by the approximation), while a variance of 1 is 131% (not 100%).

The `(sd)` form is convenient when you’re setting initial values from expected CV%, e.g. “I expect ~25% CV on CL” → `omega ETA_CL ~ 0.25 (sd)`. The fit result records which form you used so that downstream printers can annotate the estimate with `[initial specified as SD]`.

Block omega (`block_omega (...) = [...]`) is variance-only, and a scale tag on one is **rejected** with `E_BLOCK_VARIANCE_ONLY`: the lower-triangle list mixes variances and covariances, so a single tag cannot say which entry is on which scale. What to do about it depends on the tag you wrote. After `(sd)`, square each SD into a variance and write the off-diagonals as covariances - the numbers change. After `(variance)` or `(var)`, delete the tag and leave the numbers alone: the lower triangle is always variances and covariances, so the tag was already saying nothing.

> **IMPORTANT:**
>
> To declare that a parameter carries **no** between-subject variability, the zero has to be fixed:
>
>     omega ETA_CL ~ 0.0 FIX      # correct: no IIV on CL
>     omega ETA_CL ~ 0.0          # rejected: E_OMEGA_INIT_AT_RAIL
>
> A *free* zero asks the optimizer to estimate a variance from a start it cannot leave. The optimizer works on `ln(L_ii)` (the log Cholesky diagonal), bounded below at `-6`; a free declared zero is regularised to a variance of `1e-8`, which packs to `ln(L) = -9.21` — below its own bound — so the start is clamped onto the rail. From there the coordinate either stays collapsed or runs away to the opposite rail (variance ≈ 1.6e5), and the **theta** estimates move with it: on a one-subject fixture the same model gave `TVCL` 48% low free versus 0.09% low `FIX`-ed. NM-TRAN refuses the equivalent stream outright (error 76, `INITIAL ESTIMATE OF VARIANCE CANNOT BE ZERO UNLESS FIXED`).
>
> The check is on the **variance the optimizer starts from**, not on the literal zero: any free variance ≤ 6.1e-6 (`ln(√v) ≤ -6`) lands on the same rail. Start such a parameter at ≥ 1e-5 if you do want to estimate it.
>
> In a `block_omega` the quantity tested is the Cholesky diagonal `L_ii`, which is what remains of that eta’s variance once the off-diagonals are accounted for — so a *near-singular* block trips this even when every declared variance is ordinary, and the fix there is to lower the declared covariances (or `FIX` the block), not to raise a variance that is already fine.
>
> Two things are deliberately outside the check. **Sigma**: a free `sigma ~ 0.0 (sd)` is clamped onto its own `-8` rail and still reaches the optimum, so it is not rejected. **Runs where nothing searches**: with `maxiter = 0` (NONMEM `MAXEVAL=0`) a zero variance is accepted — which is what lets `ferx gam --no-fit`, and any evaluation at fixed parameters, keep working. `saem`, `imp`, `impmap`, `bayes` and `vi` carry their own iteration counts, so all five are checked regardless of `maxiter`.
>
> > **WARNING:**
> >
> > An evaluation-only run clamps the packed start to the bounds exactly like a fitting run does — what it does not do is *hold* it there through a search, and that stickiness is what the check is about. The consequence is worth knowing: with `maxiter = 0`, a free `omega ETA_CL ~ 0.0` is **evaluated at the rail variance `exp(-12) ≈ 6.14e-6`**, not at the `1e-8` it is stored as, and nothing says so. Write `omega ETA_CL ~ 0.0 FIX` if you want the objective evaluated at the variance you declared — a fixed coordinate is pinned at its own packed start, so the clamp cannot move it. (A fixed zero the model removes is held at 0, not evaluated: see [individual parameters](../model-file/individual-parameters.llms.md).)
> >
> > This is not specific to variances: a `theta TVCL(0.05, 0.1, 10.0)` is scored at `0.1`, a factor of two. The `theta` case is reported at `maxiter = 0`: the run carries a `W_THETA_INIT_OUTSIDE_BOUNDS` warning naming the declared start and the value scored, and `ferx check` shows the same warning. With `maxiter > 0` the declaration is refused — see [Bounds](../estimation/parameterization.llms.md#the-same-box-on-the-way-in).
>
> `predict()` and `simulate()` never apply the check, so a simulation-only fixture with a free zero keeps working — but `ferx check` reports what `fit()` would refuse, so it will flag such a file. Add `maxiter = 0` to `[fit_options]` if the model is genuinely simulation-only. See [\#1229](https://github.com/FeRx-NLME/ferx-core/issues/1229) and [`E_OMEGA_INIT_AT_RAIL`](../file-formats/check-report.llms.md#codes-parameters-and-random-effects).

### No omega at all — fixed-effects-only (naive-pooled) fits

The `omega` block is **optional**. A model may declare no random effects, giving a fixed-effects-only (naive-pooled) fit in which every subject shares one set of parameters and `sigma` alone carries the spread:

    [parameters]
      theta TVCL(4.0,  0.1, 100.0)
      theta TVV(40.0,  1.0, 500.0)
      sigma PROP_ERR ~ 0.02 (sd)

    [individual_parameters]
      CL = TVCL
      V  = TVV

With `n_eta = 0` there is no inner empirical-Bayes problem and no `log|Ω|` term, so FOCE/FOCEI collapse to the plain maximum-likelihood objective. `PRED` and `IPRED` coincide, and so do `CWRES` and `IWRES`. No `OMEGA` section is printed and no ETA columns are written to the sdtab. See `examples/one_cpt_iv_pooled.ferx`.

Useful for naive-pooled analyses, single-subject fits, reduced models where a variance component has collapsed to the boundary and should be removed rather than fixed near zero, and for isolating a diagnostic by removing the inner problem entirely.

**`sigma` is still required.** “No random effects” and “no residual error” are separate capabilities: a continuous endpoint has no likelihood without a `sigma`, so omitting the `[error_model]` or its `sigma` remains an error. (A pure `[event_model]` / `[binary_model]` endpoint legitimately has neither — that is a different case, not this one.)

**Which estimators apply.** `foce`, `focei`, `laplace` and `gn_hybrid` all reduce correctly and agree to the last printed digit — all four land on OFV −269.6370 on the anchor below. `saem`, `imp`, `impmap` and `bayes` are all rejected by `ferx check` before the fit starts (`E_SAEM_NO_RANDOM_EFFECTS` / `E_METHOD_NO_RANDOM_EFFECTS`, \#1002 / \#1007). Each of the four integrates over the random effects, and with none declared there is nothing to integrate.

**`gn` is not recommended at `n_eta = 0`.** Pure Gauss-Newton reduces correctly in principle, but its BHHH Hessian badly over-estimates curvature far from the optimum and there is no inner loop to keep it close. On this page’s own example it stops at OFV 8670 with `Converged: NO` and 6900% RSEs — a result that is wrong rather than merely imprecise. Use `gn_hybrid`, whose FOCEI polish recovers it, or `focei`. Since \#1006 `ferx check` warns about the combination (`W_GN_NO_RANDOM_EFFECTS`), and a pure-GN run that ends unconverged at `n_eta = 0` adds a warning saying the result may be wrong rather than imprecise. See [Gauss-Newton — fixed-effects-only models](../estimation/gauss-newton.llms.md#fixed-effects-only-models).

**Starting values matter more.** Without random effects there is no inner loop to absorb a poor `sigma` start, so a start that a mixed-effects model shrugs off can stall a fixed-effects one. On `examples/one_cpt_iv_pooled.ferx`’s own `0.02 (sd)` start `gn` does not converge within `maxiter`; from `0.13 (sd)` it reaches the optimum. If a fixed-effects fit stalls, check `sigma` first.

For the NONMEM equivalent — and why simply omitting `$OMEGA` is *not* it — see [the FAQ](../faq.llms.md#fixed-effects-only-fits-vs-nonmem).

### Block omega (correlated random effects)

To estimate correlations between random effects, use `block_omega`:

    block_omega (NAME1, NAME2, ...) = [lower_triangle_values]

The values are the lower triangle of the covariance matrix, specified row-wise. For a 2x2 block:

    block_omega (ETA_CL, ETA_V) = [var_CL, cov_CL_V, var_V]

For a 3x3 block:

    block_omega (ETA_CL, ETA_V, ETA_KA) = [var_CL, cov_CL_V, var_V, cov_CL_KA, cov_V_KA, var_KA]

#### Visualising the lower triangle

For an N×N block you supply `N·(N+1)/2` values, walked row by row through the lower triangle (row 1 has 1 value, row 2 has 2, …, row N has N). Drawing it out as a matrix makes the layout obvious:

              ETA_1   ETA_2   ETA_3   ETA_4
            ┌                                ┐
    ETA_1   │  v[0]                          │
    ETA_2   │  v[1]   v[2]                   │
    ETA_3   │  v[3]   v[4]    v[5]           │
    ETA_4   │  v[6]   v[7]    v[8]    v[9]   │
            └                                ┘

The diagonal entries are the variances; the off-diagonals are the covariances (which the optimiser estimates — set them to `0.0` as initial values and the fit will recover correlations from the data).

#### Converting diagonal omegas to a block

A common pattern: you have all-diagonal omegas and want to replace them with a single fully-correlated block. Each `omega` variance becomes a diagonal entry; off-diagonals start at `0.0`. For example:

    omega ETA_CL ~ 0.1
    omega ETA_V1 ~ 0.1
    omega ETA_Q  ~ 0.1
    omega ETA_V2 ~ 0.1

becomes a 4×4 block (10 values: `1+2+3+4`):

    block_omega (ETA_CL, ETA_V1, ETA_Q, ETA_V2) = [
      0.1,
      0.0, 0.1,
      0.0, 0.0, 0.1,
      0.0, 0.0, 0.0, 0.1
    ]

(Multi-line and single-line layouts are equivalent — line breaks inside `[ ... ]` are ignored.) Reading the rows: row 1 is `var(CL)`, row 2 is `cov(CL,V1) var(V1)`, row 3 is `cov(CL,Q) cov(V1,Q) var(Q)`, row 4 is `cov(CL,V2) cov(V1,V2) cov(Q,V2) var(V2)`.

Block omega regularises poorly-identified parameters by letting them share variability — see the [optimisation FAQ](../faq.llms.md) for a worked example where switching from diagonal to `block_omega(3)` rescues a fit that diagonal-omega couldn’t converge.

#### Mixing diagonal and block

You can mix diagonal and block omega specifications. Diagonal omegas specify uncorrelated random effects, while block omegas estimate the full covariance sub-matrix:

    block_omega (ETA_CL, ETA_V) = [0.09, 0.02, 0.04]
    omega ETA_KA ~ 0.40

This estimates a 3x3 omega where ETA_CL and ETA_V are correlated (2x2 block), but ETA_KA is uncorrelated with both.

### Declaration order — omegas

The order of `omega` and `block_omega` lines in the `[parameters]` block determines the ETA indexing throughout the model: in the omega matrix and all output. For example:

    block_omega (ETA_CL, ETA_V) = [0.09, 0.02, 0.04]
    omega ETA_KA ~ 0.40

produces ETA order `[ETA_CL, ETA_V, ETA_KA]` (indices 1, 2, 3), while:

    omega ETA_KA ~ 0.40
    block_omega (ETA_CL, ETA_V) = [0.09, 0.02, 0.04]

produces `[ETA_KA, ETA_CL, ETA_V]` (indices 1, 2, 3). The `[individual_parameters]` block should list assignments in the same order for clarity, though the parameter mapping is by name, not position.

## Kappa (Inter-Occasion Variability)

Inter-Occasion Variability (IOV) is declared with `kappa` (independent per-parameter) or `block_kappa` (correlated across parameters). Kappa parameters must be paired with `iov_column` in `[fit_options]` and an occasion column in the dataset.

### Diagonal kappa — Option A

    kappa NAME ~ value              # value interpreted as variance (default)
    kappa NAME ~ value (sd)         # value interpreted as standard deviation
    kappa NAME ~ value FIX
    kappa NAME ~ value weight = W   # kappa ~ N(0, value / W) — sample-size-weighted IOV

Each `kappa` line adds one diagonal element to the IOV omega matrix. Occasions are independent. The `(sd)` annotation is accepted with the same semantics as for `omega`. `block_kappa` is variance-only, and rejects a scale tag with `E_BLOCK_VARIANCE_ONLY` exactly as `block_omega` does.

The optional `weight = <expr>` modifier declares a **sample-size-weighted** kappa, `κ ~ N(0, value / W)` — the between-treatment-arm variability of a longitudinal MBMA, which scales with the number of subjects in the arm. See [Sample-size-weighted IOV](../model-file/iov.llms.md#sample-size-weighted-iov-weight-...).

Example:

    kappa KAPPA_CL ~ 0.05
    kappa KAPPA_V  ~ 0.03
    kappa KAPPA_CL ~ 0.02 FIX

A free `kappa NAME ~ 0.0` is rejected for the same reason a free `omega NAME ~ 0.0` is — Ω_IOV goes through the same builder and the same `-6` lower rail — so a kappa that should carry no variability needs `FIX` too. See [A free `omega NAME ~ 0.0` is rejected](#diagonal-omega) above.

### Block kappa — Option B (correlated IOV)

    block_kappa (NAME1, NAME2, ...) = [lower_triangle_values]
    block_kappa (NAME1, NAME2, ...) = [lower_triangle_values] FIX

Mirrors the `block_omega` syntax — values are the lower triangle of the IOV covariance matrix, row-wise. Use this when IOV effects are expected to be correlated (e.g. correlated occasion shifts in CL and V).

Example (2×2 block):

    block_kappa (KAPPA_CL, KAPPA_V) = [0.05, 0.01, 0.03]

where `0.05` = Var(KAPPA_CL), `0.01` = Cov(KAPPA_CL, KAPPA_V), `0.03` = Var(KAPPA_V).

### Using kappas in individual parameters

Reference kappa names exactly like BSV etas in `[individual_parameters]`:

    [individual_parameters]
      CL = TVCL * exp(ETA_CL + KAPPA_CL)
      V  = TVV  * exp(ETA_V  + KAPPA_V)
      KA = TVKA * exp(ETA_KA)           # no IOV on absorption

Kappas can be combined freely — a parameter can carry BSV only, IOV only, or both.

### Mixed diagonal and block kappa

You can mix `kappa` (uncorrelated) and `block_kappa` (correlated) declarations in the same model:

    block_kappa (KAPPA_CL, KAPPA_V) = [0.05, 0.01, 0.03]
    kappa KAPPA_KA ~ 0.10

A name may not appear in both `kappa` and `block_kappa` — this is a parse error.

### Declaration order — kappas

Kappa declaration order determines the IOV omega matrix layout and the kappa column order in output. Kappas follow all BSV etas in the internal indexing: if a model has 3 BSV etas and 2 kappas, the kappas sit at indices 4 and 5.

## Parameter-level correlation in output

When a `block_omega` (or `block_kappa`) is estimated, ferx reports a **parameter-level correlation** for each off-diagonal pair in the console and YAML output. This differs from the eta-level (normal-scale) correlation `ω_ij / √(ω_ii · ω_jj)`. The formula is chosen from each ETA’s type, the type the OMEGA rows report:

| ETA `i` × ETA `j` | Reported correlation |
|----|----|
| `log_normal` × `log_normal` (`THETA * exp(ETA)`, also `exp(ETA + KAPPA)`) | `(exp(ω_ij) − 1) / √((exp(ω_ii) − 1)(exp(ω_jj) − 1))` |
| `additive` × `additive` (`THETA + ETA`) | `ω_ij / √(ω_ii · ω_jj)` (same as eta-level) |
| `log_normal` (`i`) × `additive` (`j`) | `ω_ij / √(ω_jj (exp(ω_ii) − 1))` (the log-normal index sits in the exponent) |
| any pair with a `logit`, `logit_probability`, `custom` or unknown type | Eta-level; a warning in `FitResult.warnings` names each ETA’s type, e.g. `ETA_V × ETA_CL are not both log-normal (ETA_V is log_normal, ETA_CL is custom)` |

For log-normal and additive ETAs the value is the correlation of each parameter’s η factor: `exp(±η)` for a log-normal one, `±η` for an additive one.

### A negated ETA

An ETA can enter its parameter with a minus sign: `TVV * exp(-ETA_V)`, `TVV / exp(ETA_V)`, `exp(TVV - ETA_V)` or `TVV - ETA_V`. Its factor is then `exp(−η)` or `−η`, so its covariance with the other ETA’s factor is `−ω_ij`. Every formula in the table reads `s_i · s_j · ω_ij` in place of `ω_ij`, with `s = −1` for a negated ETA and `+1` otherwise. Two negated ETAs give the same value as two plain ones. The type, and so the CV% or SD, does not change.

An ETA that enters with both signs has no single factor. Examples: `+ETA_V` in one `if` branch and `-ETA_V` in another (an `if` without an `else` counts), or `exp(ETA_CL)` in `CL` and `exp(-ETA_CL)` in `Q`. Its pairs are reported eta-level, with a warning that names it: `ETA_V × ETA_CL: ETA_V enters with both signs (+η and −η); falling back to eta-level correlation`. A pair whose type has no closed form gets only the type warning above.

### A negative typical value

A log-normal parameter whose η-free part is negative, `P = −A · exp(η)` (`-TVV * exp(ETA_V)`, `TVV * -exp(ETA_V)`, a θ estimated below zero), is minus a log-normal factor, so the whole correlation flips sign. After the fit, ferx evaluates every parameter at the estimated θ, `η = 0` and each subject’s covariates at each of its observation records (its baseline covariates when it has none), in every mixture class. It takes the sign of the parameters each ETA is log-normal on (those with `∂ log|P| / ∂η = ±1`, the [\#1724](https://github.com/FeRx-NLME/ferx-core/issues/1724) definition), and multiplies the log-normal formulas by it; an ETA on no such parameter counts as positive. The parameters are the variables the ETA reaches that a consuming block reads, or that nothing reads, as for its η sign; a variable assigned inside an `if` that nothing reads is dead code and is not measured. An additive parameter `A ± η` correlates as `±η` whatever the sign of `A`, so its sign is not used.

An ETA has no single factor sign when its parameter values are positive in some places and negative in others: across subjects or records, as for `(WT - 70) * exp(ETA_V)` on a dataset with weights on both sides of 70, or across its parameters, as for `CL = TVCL * exp(ETA_CL)` beside `Q = -TVQ * exp(ETA_CL)`. So does an ETA with a parameter ferx does not evaluate: one assigned in both branches of an `if` and read only by `[binary_model]`, `[count_model]` or `[markov_model]`. Its pairs are reported eta-level with the warning `ETA_V has no single parameter sign on the data`.

### Which parameter

Signs, like the type, are read **by use**: on the variable the structural model, `[odes]` or another consuming block reads. With `MTT = TVMTT * exp(ETA_MTT)` and `[odes]` reading only `KTR = 4 / MTT`, the parameter is `KTR = (4 / TVMTT) · exp(−ETA_MTT)`: the reported correlation is that of `CL` and `KTR` (negative for a positive `ω_ij`), not of `CL` and `MTT`, though the OMEGA row is named after `ETA_MTT`. The same holds for a micro-constant `K21 = Q / V2` or a rate `K = 0.693 / THALF`. The CV% is the same either way.

NONMEM check (#3262, `nonmem_anchor/param_corr_neg_sim.ctl`): NONMEM 7.6.0 `$SIMULATION`, the mean empirical correlation of 20 subproblems of 100 000 subjects at `ω = [[1, 0.4], [0.4, 1]]`.

| Pair | NONMEM (SE) | ferx | Without the sign |
|----|----|----|----|
| `THETA * exp(ETA_1)` × `THETA * exp(-ETA_2)` | −0.191347 (7.6e-4) | −0.191866 | +0.286231 |
| `THETA * exp(ETA_1)` × `THETA - ETA_2` | −0.303275 (9.2e-4) | −0.305150 | +0.305150 |
| `THETA * exp(ETA_1)` × `-THETA * exp(ETA_2)` | −0.284604 (1.2e-3) | −0.286231 | +0.286231 |

### What the value means

The reported value equals the correlation of the parameters (e.g. CL and V) when each parameter carries only that ETA, unconditionally. A second random effect in the same `exp` (`exp(ETA_CL + KAPPA_CL)`) dilutes the parameter correlation toward zero relative to the reported one. For a conditional parameter such as `if (WT > 70) TVCL * exp(ETA) else TVCL`, it is the correlation within the branch that carries the ETA. For a `block_kappa` it is the within-subject, between-occasion correlation of the kappa factors. The log-normal × log-normal formula is the bivariate log-normal identity; the log-normal × additive one follows from Stein’s lemma. Neither depends on the size of a positive typical value. A logit or shaped ETA has no such closed form: its parameter-scale correlation depends on the typical value, so ferx reports the eta-level number and says so.

The result is exposed as `FitResult.omega_param_corr` (BSV) and `FitResult.omega_iov_param_corr` (IOV), and is used wherever ferx prints a `corr` or `correlation` value for a block omega pair.

## Sigma (Residual Error)

    sigma NAME ~ value              # value interpreted as variance (default)
    sigma NAME ~ value (sd)         # value interpreted as standard deviation
    sigma NAME ~ value (variance)   # explicit no-op equivalent to no annotation

- **NAME**: Residual error parameter name (referenced in `[error_model]`)
- **value**: Initial value. Default scale is **variance**, matching omega. Append `(sd)` to specify a standard deviation; the parser converts it to the internal representation. This unifies the user-facing scale across omega and sigma — see [issue \#56](https://github.com/FeRx-NLME/ferx-core/issues/56).

Example (variance scale, default):

    sigma PROP_ERR ~ 0.0004     # variance 0.0004  →  SD = 0.02  →  2% CV
    sigma ADD_ERR  ~ 1.0        # variance 1.0     →  SD = 1.0

Equivalent declarations using SD coding:

    sigma PROP_ERR ~ 0.02 (sd)
    sigma ADD_ERR  ~ 1.0  (sd)

The interpretation of sigma’s role in the residual-error model depends on the error model:

| Error Model | Sigma component |
|----|----|
| Additive | Variance (or SD with `(sd)`) of additive error |
| Proportional | Variance (or SD with `(sd)`) of the proportional coefficient |
| Combined | First sigma = proportional coefficient, second = additive component |

For a **single-endpoint** `[error_model]` (“first” and “second” above) these roles are read from the `[parameters]` **declaration order**, and the names written in the `[error_model]` arguments must match that order — a mismatch is rejected with `E_SIGMA_ORDER_MISMATCH`. Per-CMT and covariate-selected error models bind by name instead. See [Sigma order](../model-file/error-model.llms.md#sigma-order).

> **Migration note** (pre-issue-#56 models): `sigma NAME ~ value` was previously interpreted as a standard deviation. The new default is **variance**, so a pre-#56 value `v` becomes either `v² (variance)` or `v (sd)`. The `examples/` directory uses the `(sd)` form to preserve the prior initial values verbatim.

## Priors

Any `theta`, `omega`, `sigma` or `kappa` declaration may carry a trailing `prior(...)`, which adds a penalty to the objective and turns the fit into penalized maximum likelihood (MAP) — the simple alternative to NONMEM’s `$PRIOR`:

    [parameters]
      theta TVCL(0.2, 0.001, 10.0)  prior(0.15, rse = 25%)
      omega ETA_CL ~ 0.09           prior(0.09, rse = 40%)

The central value and the RSE are always on the scale the parameter was declared on — a variance for a bare `omega X ~ v`, an SD under `(sd)`.

To update a model from a previous run instead of transcribing its parameter table, a `[priors]` block builds the priors from that run’s output:

    [priors]
      from_fit = "parent-model-fit.yaml"

See [Parameter priors](../estimation/priors.llms.md) for the full rules, what the fit report shows, and which estimation methods apply them.

## Complete Examples

Diagonal omega (no correlations):

    [parameters]
      theta TVCL(0.134, 0.001, 10.0)
      theta TVV(8.1, 0.1, 500.0)
      theta TVKA(1.0, 0.01, 50.0)

      omega ETA_CL ~ 0.07
      omega ETA_V  ~ 0.02
      omega ETA_KA ~ 0.40

      sigma PROP_ERR ~ 0.01

Block omega (correlated CL and V):

    [parameters]
      theta TVCL(0.134, 0.001, 10.0)
      theta TVV(8.1, 0.1, 500.0)
      theta TVKA(1.0, 0.01, 50.0)

      block_omega (ETA_CL, ETA_V) = [0.09, 0.02, 0.04]
      omega ETA_KA ~ 0.40

      sigma PROP_ERR ~ 0.01
