# Adaptive (Feedback) Dosing

> **Maturity: beta** — see [Feature Maturity](../maturity.llms.md) for what this means.

Adaptive dosing simulates regimens where **future doses depend on the simulated state** — therapeutic-drug-monitoring (TDM) target attainment, oncology toxicity-driven dose reduction, biomarker titration, target-controlled infusion. A plain [simulation](../model-file/simulation.llms.md) is a pure forward pass: every dose is fixed before integration. Here a *controller* is consulted at a schedule of decision times, reads the current state, and chooses what to do next.

There are two ways to drive a controller, and they compile to the **same** reactive engine — the same dose ledger, decision log, RNG substreams, and frozen-replay verifier (epic \#391):

- the declarative **`[adaptive_dosing]` model-file block**, run with [`simulate_adaptive_from_spec()`](https://docs.rs/ferx-core) — the file-driven path, documented next;
- the **programmatic** [`simulate_adaptive()`](https://docs.rs/ferx-core), which takes a hand-written controller closure — the lower-level path, documented under [The controller](#the-controller).

**Scope of this release.** One model drives the controller: there is no composition of several models (PK + PD + safety) into one decision, and no imperative `[dose_control]` block (a model file containing one is rejected with `E_UNKNOWN_BLOCK`). Inputs a controller cannot handle are refused with a coded error, listed under the sections below.

## The declarative `[adaptive_dosing]` block

Put the policy in the model file and run it with [`simulate_adaptive_from_spec()`](https://docs.rs/ferx-core). The block is **declarative** — a fixed dosing *policy* (trough \< target → increase, grade 4 → stop), not a script — that rides with the run, never with a fitted model’s parameters.

    [adaptive_dosing]
      observe     = central / V              # monitored signal: a derived expression
      at          = every 24 from 0 to 168   # decision schedule (or an explicit list)
      start_dose  = 100                      # dose issued at the first decision
      route       = bolus(cmt=1)             # or: infuse(cmt=1, over=2)
      dose_bounds = [0, 400]                 # every emitted dose is clamped here
      confirm     = 2                        # act only after 2 consecutive breaches
      when signal < 10 : increase 25%        # first matching rule wins
      when signal > 20 : decrease 25%

### Keys

| Key | Required | Meaning |
|----|:--:|----|
| `observe` | signal¹ | The **latent** monitored signal — a free-form expression over states + individual parameters (e.g. `central / V` for concentration), titrated on with **no** measurement noise. Provide this *or* `with_assay_error`, never both. The `when` rules compare the keyword `signal` to its value. |
| `at` | ✓ | Decision schedule on the subject clock: an explicit list `[0, 24, 48]` or an arithmetic sequence `every <Δ> from <t0> to <t1>` (inclusive). |
| `start_dose` | ✓ | The dose issued at the first decision; seeds the running dose. A number, or an expression evaluated per subject (e.g. `15 * WT`, or `400 * CL` for a subject whose η are supplied); see [Dose expressions](#dose-expressions). |
| `route` | ✓ | `bolus(cmt=N)` or `infuse(cmt=N, over=T)` (zero-order over duration `T`). |
| `dose_bounds` | ✓ | Inclusive `[low, high]` clamp applied to every emitted dose. Each side is a number or a per-subject expression (e.g. `[0, min(30 * WT, 4000)]`). |
| `confirm` |  | Debounce: act only after this many *consecutive* matches of the same rule (default `1` = act on the first breach). |
| `levels` |  | Discrete titration ladder `[d1, d2, …]` (oncology). With `levels`, bare `increase`/`decrease` step one rung; without it, use `increase N%` / `decrease N%`. Each rung is a number or a per-subject expression. |
| `round_to` |  | Dose grid step, a number `> 0` (e.g. `250` for 250 mg vials): every dose the controller sets is rounded to the nearest multiple, then clamped to the multiples inside `dose_bounds`. Not with `levels`. See [Rounding doses to a grid](#rounding-doses-to-a-grid). |
| `dose_knowledge` |  | `known` (default) or `oracle`: whether a dose expression may read a drawn subject’s individual parameters. See [Which subjects’ values are known](#which-subjects-values-are-known). |
| `decision_covariates` |  | `locf` (default) or `nocb`: the covariate row each decision carries as a record, for the interval that ends at it. See [Every decision is a record](#decision-records). |
| `intervals` |  | Dosing-interval ladder `[d1, d2, …]`, strictly increasing and positive. Rules step it with `lengthen` / `shorten`. Requires `start_interval`. See [Changing the dosing interval](#changing-the-dosing-interval). |
| `start_interval` |  | The dosing interval in force from the first decision; one of `intervals`, and required with it. |
| `target_window` |  | Therapeutic band `[low, high]` for the monitored signal, used **only** to report the `pct_readings_in_window` outcome metric (the fraction of decision readings whose *latent* signal is in the band, see [Outcome metrics read the latent signal](#outcome-metrics-read-the-latent-signal)) — it does **not** influence dosing (the `when` rules do). `high` may be `inf` for a one-sided “at or above `low`” target. Omit it to leave `pct_readings_in_window` unreported, rather than guessing a band from the rule thresholds. |
| `auc_target` |  | Exposure band `[low, high]` for the **area under the monitored signal** over each inter-decision window (e.g. vancomycin AUC₂₄ when decisions are daily), used **only** to report the `auc_target_attainment` outcome metric — like `target_window` it does **not** influence dosing. `low` must be `≥ 0`; `high` may be `inf`. Declaring it makes the reactive driver integrate the signal over each window as it simulates — any pre-scheduled base regimen (#702) together with the realized controller doses, on the run’s own trajectory; omit it to skip that integral and leave `auc_target_attainment` unreported. |
| `with_assay_error` | signal¹ | Titrate on the **noised measurement** of a model output (named by `assay_cmt`) instead of a latent expression (default `false`). The signal’s value comes from that output’s `[scaling]` readout and its σ from that output’s `[error_model]`, so the two are always on the same scale — there is no re-typed `observe` expression to mis-scale. Mutually exclusive with `observe`. |
| `assay_cmt` |  | The 1-based compartment of the model output measured under `with_assay_error` — its `[scaling]` readout is the signal value and its `[error_model]` σ the noise. **Required** with `with_assay_error`. |

¹ **The signal source is exactly one of `observe` (a latent expression, un-noised) or `with_assay_error = true` + `assay_cmt` (a noised model output).** Setting both, or neither, is a parse error. Titrating on a *measured* quantity uses the model’s own output (so its value and σ can never disagree on scale); titrating on a *derived latent* quantity (effect-site, a ratio — anything with no error model) uses `observe`.

#### Writing an `observe` expression

> **IMPORTANT:**
>
> `observe` is a prediction path, so the same rule applies as in `[odes]` and `[scaling]`: a parameter the engine already applies **at the dose event** — on an ODE model `F`, `LAGTIME`/`ALAG`, or an indexed `F{n}`/`ALAG{n}`/`LAGTIME{n}`; on an analytical model whatever the `pk(..., f=…)` / `lagtime=…` mapping binds — must not be read back here. Writing `observe = central / (V * F)` applies `F` once to the dose and once to the signal, so the value the `when` rules compare against is wrong by exactly `F` — and unlike a mis-scaled readout this biases the **titration decision**, and every dose the controller goes on to emit. Such a model is rejected at parse time with `E_DOSE_ATTR_DOUBLE_USE` ([\#993](https://github.com/FeRx-NLME/ferx-core/issues/993), [\#1004](https://github.com/FeRx-NLME/ferx-core/issues/1004)); see [Reading a dose attribute is an error, not a warning](../model-file/ode-models.llms.md#reading-a-dose-attribute-is-an-error-not-a-warning).
>
> `D{n}`/`R{n}` are the exception, as everywhere: the engine only consults them for a dose that codes `RATE=-2`/`-1`, so an `R1` in `observe` is reported against the **dataset** rather than the model file, and only when such a dose lands on it.

`observe` compiles through the same expression compiler as a `[scaling]` Form C readout, so it shares that block’s name scope — including the `TIME` built-in (spelled `TIME` or `T`), which resolves to **the decision’s own time**. A protocol-time-dependent target such as `observe = central / V - TARGET * TIME / (TIME + T50)` therefore titrates against the intended ramp ([\#1028](https://github.com/FeRx-NLME/ferx-core/issues/1028)). It is the `TIME` as written at the decision, which is what an observation record there reads. After a reset that restarts `TIME`, that is the restarted value, not the engine clock the decision times are given on. The same holds for a monitor without `observe` whose `[scaling]` readout reads `TIME`, and for every point of an `auc_target` window ([\#2756](https://github.com/FeRx-NLME/ferx-core/issues/2756)).

The shared name scope includes the `T` precedence rule: a `T` (or `t`) declared in `[covariates]` is the **data column**, in `observe` exactly as in `[scaling]`, so one model can never read the column in one block and the clock in the other. When `T` does fold into the built-in, the warning is reported at parse time — `observe` itself is compiled at simulate time, where there is no warnings channel. See [Scaling](../model-file/scaling.llms.md#if-your-dataset-has-a-column-named-t).

### Dose expressions

`start_dose`, each side of `dose_bounds` and each rung of `levels` can be an expression instead of a number, so one block can dose by weight, by renal function or by any other column in the data ([\#944](https://github.com/FeRx-NLME/ferx-core/issues/944)):

      start_dose  = 15 * WT                  # 15 mg/kg
      dose_bounds = [0, min(30 * WT, 4000)]  # at most 30 mg/kg, never above 4000 mg

A value that reads as a number is a number, checked when the file is parsed, exactly as before — also against the other numbers of a block that mixes in expressions, so `start_dose = 5` with `dose_bounds = [10, 30 * WT]` is a parse error, not a refusal of the first subject. Anything else is an expression, compiled with the same expression language as `observe` (`min`, `max`, `exp`, `if (…) … else …`, …).

Each expression is evaluated **once per subject, at the first decision** (`at[0]`), from θ, the covariates in force there and, for a subject whose values are known, its individual parameters there (see [Which subjects’ values are known](#which-subjects-values-are-known)). The covariates are the row of the record in force at `at[0]`, the same row a programmatic controller reads in `ctx.covariates` at that decision. A covariate that changes before `at[0]` is read at its new value; one that changes after `at[0]` does not change the plan. When `at[0]` is before the subject’s first record, it is the subject’s first value of each covariate, as in the driver. The resulting start dose, bounds and ladder then work exactly as the numbers would: rules step from that start dose and clamp to those bounds.

Every subject’s values are checked before any subject is simulated (except an oracle subject, checked in each replicate after its draw; see [Which subjects’ values are known](#which-subjects-values-are-known)), with the same rules as the numbers: finite and `>= 0`, `low <= high`, the start dose inside the bounds (and on the ladder, with `levels`), every rung inside the bounds, and the ladder strictly increasing. The first subject that fails is refused with `E_ADAPTIVE_DOSE_VALUE`, naming the subject, the expression, the values it evaluated to and the covariate and individual-parameter values it read (and, for an oracle subject, checked in each replicate, the replicate):

    [adaptive_dosing] subject 2: start_dose = 15 * WT - 1000 evaluates to -250; a dose
    must be finite and >= 0. The dose expressions read WT = 50, at the first decision
    (t = 0).

A covariate the data lack is refused when the run starts, with `E_MISSING_COVARIATE`, as for `observe`. Example: `examples/adaptive_vanco_mgkg.ferx`.

### What a dose expression may read

| Name | Allowed | Why |
|----|----|----|
| A number, θ | yes | The same for every subject. |
| A data covariate | yes | Known when the dose is written. Read at `at[0]`. |
| An individual parameter that no random effect reaches (`TVCLW = TVCL * (WT / 70)`) | yes | A function of θ, covariates and `TIME` alone, so known for every subject. Read at `at[0]`. Under [parameter uncertainty](#parameter-uncertainty) it is read at the point estimate θ̂ in every draw. |
| An individual parameter that a random effect reaches (`CL = TVCLW * exp(ETA_CL)`, or any parameter computed from one), or a random effect (`ETA_CL`) | for a supplied subject; for a drawn one only under `dose_knowledge = oracle` | Known at dosing time only when the subject’s η come from input; see [Which subjects’ values are known](#which-subjects-values-are-known). A parameter counts as reached when an η, a κ or `MIXNUM` enters it through any intermediate or `if` condition. |
| A state (`CENT`) | no | The expression runs once; to follow the drug level, write a `when signal …` rule. |
| `TIME` (or `T`) | no | It would always be `at[0]`; write the value. |
| A κ (IOV) | no | Drawn for each occasion, so never known at dosing time. Read the individual parameter instead: a supplied subject reads it at κ = 0. |
| `MIXNUM` | only under `dose_knowledge = oracle` | The simulation draws the class, and supplied η refuse a `[mixture]` model, so no subject’s class is known. |

The refusals are raised when the model is parsed, so `ferx check` reports them, with a message that names the key and the name read. A spec built in code is checked again when the run starts. Whether a subject may read its individual parameters depends on whether its η are supplied, so that is decided when the run starts.

### Which subjects’ values are known

A subject’s individual parameters are known at dosing time when they come from input: its η are supplied (`etas` in R, `AdaptiveInputs::with_etas` in Rust; see [Supplied individual values](#supplied-individual-values)). When the simulation draws the η, the individual parameters are the simulated truth, which no prescriber knows. The rule is decided per subject, so a run under `UnmatchedSubjects::Draw` that mixes known and virtual patients treats each by its own source ([\#944](https://github.com/FeRx-NLME/ferx-core/issues/944)):

| Subject | `dose_knowledge = known` (default) | `dose_knowledge = oracle` |
|----|----|----|
| η supplied | reads its supplied η, with κ = 0 | the same; `dose_oracle` is `false` |
| η drawn | the run is refused (`E_ADAPTIVE_DOSE_KNOWLEDGE`), listing the drawn subjects | reads its drawn η and the κ of the first decision’s occasion, in each replicate; `dose_oracle` is `true` |

The refusal names the three routes to a dose computed from an individual value:

    [adaptive_dosing] start_dose reads CL, an individual parameter, but the random effects
    of 1 of 2 subject(s) are drawn by the simulation ('2'), so CL is the simulated truth,
    which no prescriber knows at dosing time. To dose from it: carry the known value as a
    data column (e.g. CL_KNOWN) and read that; supply each subject's random effects (e.g. a
    previous fit's estimates, as `etas` in R, or through `AdaptiveInputs::with_etas` and
    `simulate_adaptive_from_spec_with_inputs` in Rust); or set dose_knowledge = oracle for a
    perfect-information comparison arm, which is flagged in the results.

The individual parameters are evaluated at the first decision: at the covariates in force there and at `TIME` as written there, the same point the driver evaluates the first decision’s PK at. κ is drawn per occasion, so a supplied subject reads κ = 0. An oracle subject reads the κ of the first decision’s occasion, the one the driver resolves the first dose’s attributes under. The disposition over the first window runs under the next decision’s occasion from its last record on ([\#943](https://github.com/FeRx-NLME/ferx-core/issues/943), [\#2895](https://github.com/FeRx-NLME/ferx-core/issues/2895)), so the oracle’s κ and the κ its first trough reflects can differ (see [Which κ a decision window runs under](#window-kappa)).

**The oracle is never silent.** `dose_knowledge = oracle` is a perfect-information comparison arm, a standard benchmark in model-informed dosing studies. Each subject dosed from its drawn values has `dose_oracle = true` in its metrics (`AdaptiveSubjectMetrics::dose_oracle` in Rust), and the run warns:

    W_ADAPTIVE_DOSE_ORACLE: 1 of 2 subject(s) were dosed from their simulated individual
    values (dose_knowledge = oracle; start_dose reads CL). This is a perfect-information
    arm: no prescriber has these values. Each such subject's metrics have dose_oracle =
    true.

A run in which every subject is supplied doses no subject from its drawn values, so it flags none and does not warn. A block whose dose expressions read no individual parameter that a random effect reaches, no random effect and no `MIXNUM` has nothing for the oracle to apply to, so `dose_knowledge = oracle` there is refused when the model is parsed.

**Supplied values are taken as exact.** A supplied subject’s η are both its simulated truth and its dosing input, so the run assumes the dose was computed from perfect estimates, which is optimistic. To represent estimation error, let the simulation draw the truth and pass the estimate as a data column (e.g. `CL_KNOWN`), which a dose expression reads as a covariate. The full treatment, where the controller estimates the individual values from the observations it sees, is the MAP-Bayes controller (#391, Part F).

On a FREM model, a dose expression that reads a covariate doses from the value in the data, while a subject whose η is drawn has PK that follows its drawn covariate η — unless the model’s own expressions read that column directly. The `W_FREM_DRAWN_ETA` warning then names the covariates the dose expressions read and the model does not, each with the first key that reads it.

### Rounding doses to a grid

`round_to = <step>` puts every dose the controller sets on a grid of multiples of `<step>` — the vial or tablet size a real order is written in ([\#944](https://github.com/FeRx-NLME/ferx-core/issues/944)):

      start_dose  = 15 * WT
      dose_bounds = [250, min(30 * WT, 4000)]
      round_to    = 250

The step is one number for every subject, finite and `> 0`. Each dose — the start dose, and the dose after each percentage step — goes through the same three steps:

1.  **Round** to the nearest multiple of the step. A value exactly halfway goes **up** (375 → 500 with a step of 250). The halfway test allows for decimal steps, whose quotients are rarely exact in binary (`0.35 / 0.1` is `3.4999999999999996`, and still rounds up to 0.4).
2.  **Clamp** to the multiples inside `dose_bounds`: the lowest multiple at or above the low bound and the highest at or below the high bound. With `dose_bounds = [250, 1150]` and a step of 250, a step to 1300 rounds to 1250 and is clamped to 1000; a dose never leaves the bounds as written. Rounding comes first: clamping first would give 1150, which rounds to 1250, above the bound.
3.  **Carry** the rounded dose. The next step starts from the dose actually given: 500 +30% is 650, given as 750; the next +30% starts from 750 and gives 1000 (from 650 it would be 845, given as 750).

The rounded dose is what every later decision re-issues when no rule fires; it is rounded once, when it is set.

**An absorbed step looks like a clamped step.** A step the grid absorbs (500 +10% is 550, which rounds back to 500) leaves the dose unchanged. The dose ledger records the rule that fired (`rule_fired`) and the unchanged `amt` — exactly the record a step clamped at a bound produces — and the metrics count it as neither an increase nor a decrease, since they count realized changes. There is no separate field for it.

**A small step can be absorbed every time.** The rounded dose is carried, so a `p%` step moves a dose `d` only when it changes it by at least half a step (`d · p / 100 ≥ step / 2` on the way up; strictly more on the way down, since ties go up). Below that, the same rule fires at every decision and the dose never moves: with a step of 250, `increase 25%` from 250 gives 312.5, which rounds back to 250, so a subject held at 250 stays there. Likewise, because ties go up, 500 `decrease 25%` gives 375, which rounds back to 500. Choose the step and the percentages together so the lowest doses can still move, or check `rule_fired` against the realized `amt` in the ledger.

The run warns (`W_ADAPTIVE_STEP_ABSORBED`) when the smallest `increase N%` is absorbed at a dose a subject can be at: its start dose, or the lowest dose the decrease rules bring it to. The warning names those subjects with the dose, and the lowest dose that step can raise. A dose at the upper bound, and a dose that only cannot go down, do not warn.

`round_to` does not combine with `levels`: a ladder is already discrete, so write the rounded doses as the rungs. Without `round_to`, nothing changes: doses are clamped to `dose_bounds` only, as before.

### When a grid is refused

Bounds can be expressions, so the grid is checked for each subject before any subject runs (an oracle subject in each replicate, after its draw), and for numeric bounds when the file is parsed. Each refusal is `E_ADAPTIVE_DOSE_VALUE` and names the subject (and the replicate, for an oracle subject):

- **No multiple inside the bounds.** With `dose_bounds = [10 * WT, 12 * WT]` and a step of 250, a 20 kg subject’s bounds are `[200, 240]`, which hold no multiple of 250.
- **A low bound of 0, with percentage steps.** A dose could then round to 0, a dose of 0 is a hold, and a running dose of 0 cannot rise again under percentage steps. Set the low bound above 0: any positive value up to the step is lifted to the step, so `dose_bounds = [1e-6, …]` and `[250, …]` both give a lowest dose of 250. A block whose rules take no percentage step is not refused.

&nbsp;

    [adaptive_dosing] subject 1: with round_to = 250, dose_bounds = [WT - 20, 4000]
    evaluate to [0, 4000]: a low of 0 lets a dose round to 0, and a running dose of 0
    cannot rise again under percentage steps; set the lower bound above 0 (any value up
    to 250 raises it to 250). The dose expressions read WT = 20, at the first decision
    (t = 0).

A step that is not a finite number `> 0`, and `round_to` together with `levels`, are parse errors. Example: `examples/adaptive_vanco_mgkg_rounded.ferx`.

### Rules — `when signal <op> <value> : <action>`

Rules are evaluated top to bottom and the **first match wins**, so order the most specific / most severe condition first. `<op>` is one of `< <= > >= ==`.

| Action | Meaning |
|----|----|
| `increase N%` / `decrease N%` | Scale the running dose by ±N % (continuous titration). |
| `increase` / `decrease` | Step one rung up / down a `levels` ladder. |
| `hold` | Skip this decision’s dose. |
| `stop` | Discontinue all future dosing. |
| `lengthen` / `shorten` | Step one rung up / down the `intervals` ladder. |

A rule carries at most one **dose effect** (the first four rows) and at most one **interval effect** (`lengthen` / `shorten`), separated by a comma in either order: `when signal > 20 : decrease 25%, lengthen`. A rule with only an interval effect re-issues the running dose. `stop` cannot be combined with an interval effect.

A dose change is clamped to `dose_bounds` (with `round_to`, rounded first; see [Rounding doses to a grid](#rounding-doses-to-a-grid)); a level step saturates at the ends of the ladder. When no rule matches (or a matched rule has not yet `confirm`-ed), the running dose is **re-issued** unchanged — the regimen continues, an explicit no-op rather than a silent skip.

### Running it

``` rust
use ferx_core::estimation::uncertainty_samples::fitted_params_from_result;
use ferx_core::io::fitrx::load_fit;
use ferx_core::{parse_full_model_file, simulate_adaptive_from_spec, AdaptiveSimulateOptions};
use std::path::Path;

let parsed = parse_full_model_file(Path::new("titration.ferx"))?;
let spec = parsed
    .adaptive_dosing
    .as_ref()
    .ok_or("model has no [adaptive_dosing] block")?;

// The fitted estimates: θ, Ω, σ (and Ω_IOV) from a saved fit of this model.
let fit = load_fit(Path::new("run1.fitrx"))?.fit;
let params = fitted_params_from_result(&fit, &parsed.model)?;

// The block owns the schedule and the monitor, so leave `decision_times` and
// `monitors` empty here (setting either is a typed error); `seed` / `verify` /
// `max_decisions` still apply. The struct is `#[non_exhaustive]`: start from
// `default()` and set fields.
let mut opts = AdaptiveSimulateOptions::default();
opts.seed = Some(42);

let result = simulate_adaptive_from_spec(&parsed.model, &population, &params, 100, spec, &opts)?;
```

The simulation runs on whatever parameters you pass. `parsed.model.default_params` are the **initial estimates** from `[parameters]`, not a fit’s; passing them simulates the model as written before estimation. To simulate a fitted model, pass `fitted_params_from_result(&fit, &model)`. It takes a `FitResult` from [`load_fit`](../file-formats/fitrx.llms.md#loading-a-bundle) or straight from `fit()`. It returns an error when the fit does not match the model: an Ω, σ or Ω_IOV of the wrong shape (`E_PARAM_SHAPE`), or, on a `[mixture]` model with class overrides, a fit that does not carry its packed estimate.

On a model with a `theta NAME[...]` level block, or a `[covariate_model]` centre taken from the data (`center = median`), first bind the model and the simulated population to the fit with `bind_from_fit` and the fit’s `data_bindings`. Otherwise the fitted θ is read at the wrong level positions, or each covariate is centred on the simulated population’s statistic instead of the fit’s. See [Simulating with a fit’s θ](../api/fitting.llms.md#simulate-with-fit-theta).

Each subject’s η is still drawn from the fitted Ω. To simulate known patients at their own fitted η instead, see [Supplied individual values](#supplied-individual-values).

On a FREM model that draw includes the covariate η, so a subject’s PK does not follow its own covariate values, while a controller reading `ControllerCtx::covariates` doses on them. The result reports this as `W_FREM_DRAWN_ETA`; supply the FREM fit’s EBEs instead. See [FREM: Limitations](../estimation/frem.llms.md#limitations).

The block compiles to exactly the controller, monitor, and engine described below, so every guarantee in [Monitors](#monitors) and [Verification](#verification-on-by-default) applies unchanged, and `result` is the same bundled `trajectories` / `ledger` / `decisions`. The lower-level programmatic API follows.

### Supplied individual values

A run can simulate known patients at their own η rather than a draw from Ω, for example to try a dosing rule on the patients a model was fitted to. Build the η with `SuppliedEtas` and hand them to the run through `AdaptiveInputs`:

``` rust
use ferx_core::{simulate_adaptive_from_spec_with_inputs, AdaptiveInputs, SuppliedEtas};

// The fit's empirical Bayes estimates, one row per fitted subject.
let etas = SuppliedEtas::from_fit(&fit, &parsed.model)?;
// Or your own: IDs, η names in the model's order, one row per subject.
// let etas = SuppliedEtas::from_table(ids, names, rows)?;

let inputs = AdaptiveInputs::new(&params).with_etas(&etas);
let result = simulate_adaptive_from_spec_with_inputs(
    &parsed.model, &population, &inputs, 100, spec, &opts,
)?;
```

`simulate_adaptive_with_inputs` is the same for a programmatic controller. The two entry points without `_with_inputs` are `AdaptiveInputs::new(params)` with no η supplied.

How supplied η are used:

| Rule | Behaviour |
|----|----|
| Matching | By subject ID. A supplied subject that is not in the simulated population is ignored. |
| A simulated subject with no supplied η | Refused (`E_SUPPLIED_ETAS`), listing the IDs. With `.with_unmatched(UnmatchedSubjects::Draw)` its η is drawn from Ω instead, so known and virtual patients can share one run. |
| A row | Every η of the model, named and ordered as the model’s. There is no partial row: under a block Ω the missing η would need a draw conditional on the given ones. |
| Replicates | A supplied η is the same in every replicate. κ and the controller’s assay (a `Dv` monitor) are still drawn, even when the `SuppliedEtas` carry κ̂ (`from_fit` on an IOV fit): only [`simulate_at_etas_diag()`](../api/simulation.llms.md#simulate-at-etas) reads them. Adaptive trajectories carry no residual error, so without IOV or an assay the replicates of a supplied subject are identical. |
| The η stream | Each subject’s η is drawn on a stream of its own, keyed by its ID, so every other subject gets the η the same seed gives without supplied η. |
| The metrics | `AdaptiveSubjectMetrics::eta_supplied` is `true` for a supplied subject. |
| A `[mixture]` model | Refused. A mixture fit estimates each subject’s η under its own class, and an adaptive run draws each subject’s class from the mixing probabilities ([\#2163](https://github.com/FeRx-NLME/ferx-core/issues/2163)), so the η could be simulated under another class. |

A refusal names its cause: IDs and rows that differ in count, a row with the wrong number of values or a non-finite one, a repeated ID, η names that are not the model’s, a fit of another model (`from_fit`), a `[mixture]` model, or an unmatched subject.

A supplied η̂ is a point estimate, and the run treats it as exact. For a subject with few observations (high shrinkage) that understates how uncertain the patient’s parameters are, so the spread across replicates is optimistic. Drawing η from its posterior instead is [\#2154](https://github.com/FeRx-NLME/ferx-core/issues/2154); re-estimating η from the simulated assays inside the run (a MAP-Bayesian controller) is [\#2155](https://github.com/FeRx-NLME/ferx-core/issues/2155).

The test that ties this to the fit: with a holding controller and the fit’s own doses, the run’s IPRED at the supplied η̂ equals the fit’s IPRED bit for bit, on a population ordered differently from the fit’s.

## The controller

A controller is a closure consulted at each decision time. It receives a read-only [`ControllerCtx`](https://docs.rs/ferx-core) — the decision time, the live ODE state, the subject’s covariates, the realized dose history, and the resolved value of every declared *monitor* — and returns a list of [`DoseAction`](https://docs.rs/ferx-core)s:

| Action | Meaning |
|----|----|
| `Bolus { amt, cmt }` | Instantaneous dose into 1-based compartment `cmt`. |
| `Infuse { amt, cmt, rate }` | Zero-order infusion; duration is `amt / rate`. |
| `Hold` | Skip this decision — no dose now, the regimen continues. |
| `Stop` | Discontinue all **future controller** dosing. An infusion already in flight runs to its scheduled end, and a pre-scheduled base regimen (#702) keeps dosing — `Stop` ends the controller’s augmentation, not the patient’s standing prescription. |
| `SetInterval { interval }` | Change the dosing interval from this decision on (#945); see [Changing the dosing interval](#changing-the-dosing-interval). Composes with one dose or `Hold`. |

A `Stop` must be the final action in a decision’s list; issuing work after a `Stop` is a typed error, not a silently dropped dose.

### What a decision reads

At a decision at time `t`, one data record supplies the covariates the controller reads: `ctx.covariates`, and the covariates of the PK parameters behind every monitored signal and behind the bioavailability `F` of any dose it issues there. That record is the **latest data record at or before `t`**: an observation, an EVID=2 row, a pre-scheduled dose row or an EVID=3/4 reset row. When several records share that time, the observation wins over an EVID=2 row, which wins over a dose row, which wins over a reset row. Among several rows of the same kind at that time, the one listed last in the file wins.

The parameters are evaluated at the **decision’s own `TIME`**, as written there (after a reset that restarts `TIME`, the restarted value), with or without IOV ([\#3482](https://github.com/FeRx-NLME/ferx-core/issues/3482)). A dose issued there is a dose record of that `TIME` in the static dataset that reproduces the run, and NONMEM runs `$PK` at a dose record’s own `TIME`.

| Decision at `t` | Reads |
|----|----|
| before the subject’s first record | the baseline covariates, parameters at the decision’s `TIME` |
| after an observation, EVID=2 or dose row | that row’s covariates, parameters at the decision’s `TIME` |
| after an EVID=3/4 reset, with no record in between | the reset row’s covariates, parameters at the decision’s `TIME` |
| on an IOV model | the same, under the κ of the decision’s own occasion |

A subject whose covariates never change, and whose parameters do not read `TIME`, reads the same values at every decision.

The state a decision reads (`ctx.state`) follows the rule `predict()` uses: an interval is integrated under the record that ends it, and every decision is a record ([Every decision is a record](#decision-records)). So the piece just before a decision runs under the decision’s own parameters unless a data record ends it first.

A reset row’s own `$PK` is anchored to NONMEM (`reset_init_snapshot_J`). NONMEM has no feedback dosing, so the decision rule itself has no NONMEM counterpart. It is tested against `predict()` on the realized doses and against closed forms.

### Every decision is a record

A decision ends the interval before it, the way a dose row or an `EVID=2` row does in a static dataset. This holds whether the controller doses or holds: the piece that ends at a decision is integrated before the controller chooses. The piece runs under the parameters of the decision’s record:

- the κ of the decision’s own occasion (IOV);
- `TIME` as written at the decision (a PK that reads `TIME`);
- a covariate row chosen by `decision_covariates`.

| `decision_covariates` | The decision’s covariate row |
|----|----|
| `locf` (default) | The row in force at the decision: the latest data record at or before it. This is the row the controller reads, and the row ferx’s reader fills a blank cell with. |
| `nocb` | The row of the next data record at or after the decision. Past the last data record, the row in force (LOCF). |

What the controller reads (`ctx.covariates`, the parameters behind its signals) is the LOCF row under both settings. A controller cannot read a covariate that has not been recorded yet. The setting only chooses the row the piece *before* the decision runs under.

A data record at the decision’s time keeps priority, so a layout with a data record on every decision runs the same under both settings. Every scheduled decision is a record, including a decision after a `Stop`. An `ADDL`-implied dose takes its governing record’s covariates, `TIME` and occasion. Its governing record is the first record at or after it, and that can now be a decision.

A model with constant parameters has nothing to choose and runs the same under both settings. Through the programmatic API, set `AdaptiveSimulateOptions::decision_covariates`. With a declarative block, set the block’s key; `simulate_adaptive_from_spec` refuses the option there.

**The static equivalent of a run** is its realized doses plus an `EVID=2` record at every decision. Fill each record’s blank covariate cells by the run’s `decision_covariates` rule, and give it the decision’s occasion. `predict()` (or `predict_iov` with the run’s η and κ) on that dataset gives the run’s trajectory to the bit. This is tested on four record layouts, with and without a held decision (`the_run_equals_predict_iov_on_the_realized_doses_plus_a_record_per_decision`, `each_decision_covariates_rule_equals_predict_on_its_own_fill`, \#2895). The `EVID=2` row’s own `OCC` governing the interval it ends is anchored to NONMEM (`nonmem_anchor/iov_pk_only_*`, \#1876).

`predict_iov` takes its κ vectors in the order of the subject’s occasion groups, not in decision order: first the occasions that own an observation, in the order they appear, then those only a dose, an `EVID=2` row or a reset carries (`iov_occasion_groups`). Hand it the run’s κ in decision order and any layout where some occasion owns no observation gets the wrong κ. That mistake made the gaps first reported on \#2895 look 25–50 times larger than they were.

Before \#2895 a decision was not a record, so a piece ran under the next *data* record, however many decisions later. Under IOV that was a later occasion’s κ. With a `TIME`-reading PK it was a later `TIME`. With a time-varying covariate it was a row that only a NOCB-filled dataset reproduces: `decision_covariates = nocb` keeps that covariate rule, but not the old κ or `TIME`.

### Which κ a decision window runs under

On an IOV model the driver draws one κ per decision. Occasion `g` starts at decision `g`, and a data record belongs to the occasion of the latest decision at or before its time. A record on a decision (within 1e-9) belongs to that decision’s occasion. A record before the first decision belongs to none and runs under κ = 0.

Between records the driver applies the rule every ferx engine uses, which is also NONMEM’s: **an interval runs under the record that ends it** (see [Occasions](../model-file/iov.llms.md#occasions)). A decision is a record ([Every decision is a record](#decision-records)). So each piece of a window runs under the κ of the first data record or decision at or after its end. The window after decision `g` runs under κ\_{g+1} from its last record on, and under the κ of its own records before that.

With a dose at every decision, the clearance in force is:

| Decisions at | Data records at | Clearance |
|----|----|----|
| 0, 24 | 0, 24, 48 | κ₁ over (0, 24\] |
| 0, 24 | 0, 12, 24 | κ₀ over (0, 12\], κ₁ over (12, 24\] |
| 0, 24 | 0, 23, 47 | κ₀ over (0, 23\], κ₁ over (23, 24\] |
| 0, 24 | 0, 23, 24, 48 | the same as the row above |
| 0, 24, 48 | 0, 12, 48 | κ₀ over (0, 12\], κ₁ over (12, 24\], κ₂ over (24, 48\] |
| 0, 24, 48, 72 | 0, 72 | κ₁ over (0, 24\], κ₂ over (24, 48\], κ₃ over (48, 72\] |
| 0, 24, 48 | 0, 23 | κ₀ over (0, 23\], κ₁ over (23, 24\], κ₂ over (24, 48\] |

Each row is tested against the clearance backed out of the simulated concentrations (`a_decision_window_runs_under_the_kappa_of_the_record_that_ends_each_piece`, \#2771, \#2895). The first row is the layout the mrgsolve anchors use: day `g` on occasion `g+1` (#943). Before \#2895 the last three rows differed: a piece ran under the next data record’s κ, so with records only at 0 and 72 all three windows ran under κ₃.

### Placing records under IOV

Where you put data records no longer changes which κ a window runs under, except inside the window: a record at 12 in the window from 0 to 24 splits it into a piece under κ₀ and a piece under κ₁. A record on the decision changes nothing.

- A record carries the covariates for the interval it ends, so a moved or added record changes where a time-varying covariate takes effect.
- With no record on a decision, there is no trajectory row at that time. The pre-dose value is still in the decision log (`observed_signals`), which is what the controller read.

Some quantities are read at the decision, under the decision’s own κ (κ of occasion `g` at decision `g`):

| Quantity | κ it reads |
|----|----|
| The parameters behind the monitored signal (a `V` in `observe = central / V`) | the decision’s own |
| The bioavailability `F` of a dose the controller issues, and the infusion window `F` scales | the decision’s own |
| The lag check on a controller dose (a non-zero lag is refused, see [Current scope and limits](#current-scope-and-limits)) | the decision’s own |
| A `dose_knowledge = oracle` dose | the first decision’s, κ₀ ([Which subjects’ values are known](#which-subjects-values-are-known)) |
| The `F` of a pre-scheduled base dose | the occasion of the dose’s own time: κ = 0 before the first decision. For an `ADDL`-implied dose, the occasion of the record that governs it, which can be a decision |

A controller infusion carries its own rate, so no modeled `D{n}` or `R{n}` is read for it.

### One controller per subject

`simulate_adaptive()` takes a **factory** (`Fn() -> FnMut(...)`), not a single shared closure. A fresh controller is built for each `(subject, replicate)`. Real controllers carry per-subject state — a debounce counter, a windowed AUC, the current rung of a titration ladder — and a single shared closure would leak that state from one subject to the next. The factory makes the isolation structural: a stateless rule is just a factory whose closure ignores its environment.

## Changing the dosing interval

The decision schedule (`decision_times`) is a fixed **review grid**: the times at which a decision *may* be taken. A controller can change how often it doses without changing that grid (#945). It holds a current **dosing interval**, and a grid point is **due** once that interval has passed since the last decision the controller was consulted at. The controller is consulted only at due points.

- **Starting interval.** `AdaptiveSimulateOptions::start_interval` sets the interval in force at the first decision. Left at `None` (the default), every grid point is due, which is the behaviour without this feature.
- **Changing it.** `DoseAction::SetInterval { interval }` takes effect from the decision that issues it. On a q12 grid, lengthening from 24 to 36 at t = 24 makes the next due point t = 60. It composes with one dose or a `Hold`; two in one decision, or one together with `Stop`, is refused.
- **What counts as consulted.** A dose, a `Hold` (or an empty action list) and an interval change all start the next interval: a hold at a due point consumes that slot.
- **The controller can read it.** `ctx.interval` is the interval in force before the decision.

### In the `[adaptive_dosing]` block

The block declares the interval as a ladder, like `levels` for the dose, and its rules move along it:

    [adaptive_dosing]
      at             = every 12 from 0 to 336   # the review grid
      intervals      = [12, 24, 36, 48]         # the interval ladder
      start_interval = 24                       # in force from the first decision
      when signal > 20 : decrease 25%, lengthen
      when signal > 15 : lengthen
      when signal < 10 : shorten

`lengthen` and `shorten` step one rung and saturate at both ends; a step at an end changes nothing. A rule with only an interval effect re-issues the running dose, and `hold, lengthen` skips the dose and lengthens. The `confirm` debounce gates both effects of a rule together, and its streak counts consulted decisions only, since the controller is not called at a not-due point. `intervals` and `start_interval` come together, and `lengthen` / `shorten` need both.

On an `at = every S …` grid, every interval must be a whole multiple of `S`, or its due times would fall between review times; the parse error names the interval and the step. With an explicit `at` list that check is the run’s: an off-grid due time is refused as described under [Grid alignment](#grid-alignment). The block is the only source of the interval on [`simulate_adaptive_from_spec()`](https://docs.rs/ferx-core): setting `opts.start_interval` there is refused (`E_ADAPTIVE_OPTIONS`), as for `opts.decision_times`.

### Not-due points

At a grid point that is not due, the controller is not called and no dose is given, but the monitors are still read. The decision log records the point with the outcome `NotDue`, distinct from `Hold`, and with what the monitors read, so the signal summaries (`signal_min` / `signal_max` / `signal_mean`, `pct_readings_in_window`) still cover every grid point. The metrics count these points as `n_not_due`, never as holds. Every decision-log row also carries the interval in force after it. `auc_target` windows stay the review-grid windows: with a q24 grid each window is a daily AUC, whatever the dosing interval.

Data records never move the due clock. A pre-scheduled base dose (EVID=1), a reset (EVID=3) and a reset with a dose (EVID=4) are applied when they fall on a not-due point, and the controller is still not consulted there. A controller that wants to restart its interval after a reset can read `ctx.history` and issue `SetInterval`.

### Grid alignment

Every due time must land on a grid point, or past the last one: a dose cannot be scheduled between two review times. An interval is checked once, where it is set: every due time it produces from there to the end of the grid is walked, since until it changes each due point is consulted exactly when it falls due. A `start_interval` that would send one off the grid is refused before any subject runs (`E_ADAPTIVE_OPTIONS`). A `SetInterval` that does is refused at the decision that issued it (`E_ADAPTIVE_CONTROLLER_ACTION`), never at a later decision that took no interval action, naming the subject, the decision, the due time and the two grid points it falls between. An interval too short to move past its own decision within the grid’s matching tolerance is refused the same way. A decision that stops schedules nothing and is never refused for its interval.

**Known limit.** Not-due points do not consult the controller, so a safety rule is not evaluated between doses; a toxicity check that must act between doses is not in this release (#1592).

## Monitors

A controller reads named signals declared as [`MonitorSpec`](https://docs.rs/ferx-core)s. Each monitor observes a 1-based compartment/endpoint under an [`ObserveMode`](https://docs.rs/ferx-core):

- `Ipred` — the latent individual prediction (no measurement noise).
- `Dv` — the realized, assay-noised measurement: `IPRED + ε·√(residual variance)`, clamped at 0, with the residual variance taken from the endpoint’s own `[error_model]`. This is the realistic TDM / titration signal — a clinician titrates on a *measured* value, not the latent truth. A residual-error magnitude applies, evaluated at the decision ([magnitudes and adaptive dosing](../model-file/error-model.llms.md#magnitude-adaptive)).

Mode is chosen **per monitor**, so a PK exposure target can run on `Ipred` while a safety marker (e.g. ANC → CTCAE grade) runs on `Dv` in the same simulation.

The engine — not the controller — resolves every monitor and draws any assay noise, on a dedicated **controller-assay RNG substream** keyed by `(subject, replicate, decision, analyte)`. That identity keying makes the assay draws (under a fixed `seed`):

- **deterministic** — re-running reproduces them exactly;
- **permutation-invariant** — a subject’s draws do not depend on iteration order;
- **non-perturbing** — adding a monitor never shifts another monitor’s (or η’s) draws, so the frozen-replay verifier stays exact.

A `Dv` monitor on a compartment with no `[error_model]` is a typed error (never a fabricated σ), and a noised reading below zero is clamped to 0 — but **only on the default bare-state readout**, where non-negativity is a physical property of the quantity. Since \#1039 a Form C `[scaling] y = <expr>` readout is exempt: the expression may be legitimately signed (a change from baseline, a z-score, a difference from comparator), so its negative samples reach the controller unchanged, exactly as they do under `Ipred`. See [Scaling](../model-file/scaling.llms.md#signed-readouts-since-1020). With `sigma → 0` a `Dv` monitor therefore reproduces the `Ipred` monitor sample for sample on a Form C readout, negative samples included; on the bare-state readout the floor still applies, so the two agree only where the latent value is non-negative.

### Monitors and trajectories are on the model’s scale

A monitor with no `observe` expression — every programmatic [`MonitorSpec`](https://docs.rs/ferx-core), and the declarative block under `with_assay_error` — reads the model’s readout for its compartment **including** a Form A / Form B `[scaling]` divisor (`obs_scale = V`, `obs_scale[CMT=n] = …`), the same value an observation on that compartment reports in `predict()` / `simulate()`. A `Dv` monitor draws its σ on that scaled value, and the `auc_target` exposure metric integrates it. The trajectory rows carry the same divisor, so a controller that holds reproduces `simulate()` row for row. An `observe` expression names its own signal and is never divided again: under `obs_scale = V`, `observe = central / V` is the concentration.

The divisor is the one `predict()` uses: evaluated per subject at the baseline covariates, and — under IOV — with the κ of the decision window the reading falls in. Before \#2129 the adaptive path skipped Forms A and B entirely: every trajectory row and every observe-less signal came back as the bare amount (×`V` for `obs_scale = V`), so a controller titrated against a value `V` times too high, with no warning. Form C (`y = central / V`) was always honoured.

A log-transformed error model — `log(DV) ~ additive(…)` / `DV ~ log_additive(…)` (LTBS) — is refused (`E_ADAPTIVE_UNSUPPORTED`). `simulate()` reports such a model’s predictions as `ln(IPRED)`, but the reactive driver reads, noises and returns the linear readout, so its trajectories and a `Dv` signal would not be on the model’s scale.

## Example

``` rust
use ferx_core::{
    simulate_adaptive, AdaptiveSimulateOptions, ControllerCtx, DoseAction, MonitorSpec, ObserveMode,
};

// `#[non_exhaustive]`: start from `default()` (verify = true,
// max_decisions = 10_000) and set fields.
let mut opts = AdaptiveSimulateOptions::default();
opts.seed = Some(42);
opts.decision_times = vec![0.0, 24.0, 48.0, 72.0, 96.0];
// Titrate on the noisy assay (DV), as in real TDM. Use `ObserveMode::Ipred`
// to titrate on the latent prediction instead.
opts.monitors = vec![MonitorSpec::new("CONC", 1, ObserveMode::Dv)];

// A fresh controller per subject: titrate a trough toward the [10, 20] window.
let make_controller = || {
    move |ctx: &ControllerCtx| match ctx.signal("CONC") {
        Some(c) if c < 10.0 => vec![DoseAction::Bolus { amt: 150.0, cmt: 1 }],
        Some(c) if c > 20.0 => vec![DoseAction::Hold],
        _ => vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }],
    }
};

let result = simulate_adaptive(&model, &population, &params, 100, make_controller, &opts)?;
```

The result bundles four tidy, long-form artifacts — each tagged by `(draw, sim, id)` so they join cleanly:

- `trajectories` — per-observation predictions (`Vec<SimulationResult>`).
- `ledger` — every realized dose, with provenance (the decision that produced it, observed signals, applied bioavailability).
- `decisions` — one row per decision **including holds**, so non-events are on the record rather than inferred from gaps in the ledger.
- `metrics` — one per-subject `AdaptiveSubjectMetrics` row per realized run: cumulative dose, dose-increase / -decrease / hold / discontinuation counts, time-to-discontinuation, the signal summary (min / max / mean), `pct_readings_in_window` when the block declares a `target_window`, and `auc_target_attainment` when it declares an `auc_target`. The point fields are derived from `ledger` + `decisions` alone, so they are auditable against those rows (no re-integration). Increases / decreases are counted by realized dose change, not by which rule fired — a `decrease` clamped at the lower bound re-issues the same dose and is not counted. The signal summary is over the troughs/peaks the controller saw at the decision times (a decision-grid summary, not a dense-trajectory extremum). `auc_target_attainment` is the one integrated-exposure field: the fraction of inter-decision windows whose area under the monitored signal falls in the `auc_target` band. The driver integrates it on the run’s own trajectory: a 128-panel trapezoid per window read off the solver’s accepted steps, plus a node on each side of every dose, reset or infusion end inside the window — and, under a time-varying covariate, `TIME` in the PK or IOV, every data record, where the PK snapshot changes — so a discontinuity integrates exactly; each segment is read under the PK, κ and covariate row of the record that governs it (the `[scaling]` divisor too, as `simulate()` divides each observation by its record’s, \#3248). Requesting it leaves the run bit-identical (#943). It is scored over the windows between **realized** decisions, so if a run discontinues (a `Stop`) the later, dose-free scheduled windows are not counted — discontinuation is already its own metric, and folding it in here too would double-count it; this keeps `auc_target_attainment` on the same realized basis as `pct_readings_in_window`. To summarise these rows over the population, with bands across parameter draws, see [Population summary and bands](#population-summary-and-bands).

### Outcome metrics read the latent signal

Each monitor reading is recorded twice in `observed_signals`: `value`, what the controller saw, and `latent`, the noise-free readout it was taken from. Under `Ipred` the two are the same number. Under `Dv`, `value` carries the assay draw (and the clamp at 0 where the readout cannot be negative), and `latent` does not.

The outcome metrics `signal_min`, `signal_max`, `signal_mean` and `pct_readings_in_window` are scored on `latent`, like `auc_target_attainment` (#946). Whether the patient was in the window is an outcome, and measurement error is not part of it. A `Dv` monitor’s noise still reaches the metrics, but only through the doses it changed. `value` stays in the ledger, so every decision can still be audited against the reading that drove it.

`pct_readings_in_window` is the fraction of **decision readings** whose latent value lies in `target_window`. It counts readings, not elapsed time: on an uneven decision grid each reading weighs the same, whatever the interval around it. Despite the `pct_` prefix it is a fraction in `[0, 1]`, like `auc_target_attainment`.

Before \#946 these four metrics were scored on `value`. For `Dv` monitors that counted the assay noise twice, once through the doses and once through the score. The window metric was also called `pct_time_in_window` until \#946 renamed it, because it never measured time.

## Parameter uncertainty

A run can also propagate a fit’s **parameter uncertainty** ([\#946](https://github.com/FeRx-NLME/ferx-core/issues/946)): it draws parameter sets (θ, Ω, σ, Ω_IOV) from the fit and simulates every subject and replicate under each. In Rust, add `AdaptiveInputs::with_uncertainty` to the inputs of `simulate_adaptive_with_inputs` or `simulate_adaptive_from_spec_with_inputs`:

``` rust
let params = fitted_params_from_result(&fit, &model)?;
let inputs = AdaptiveInputs::new(&params).with_uncertainty(
    &fit,
    UncertaintySpec { method: UncertaintyMethod::Asymptotic, n_draws: 200 },
);
let res = simulate_adaptive_from_spec_with_inputs(&model, &pop, &inputs, n_sim, &spec, &opts)?;
```

The run simulates `n_draws × n_sim` replicates of every subject. Every trajectory, ledger, decision and metrics row carries its real `draw` (1 to `n_draws`), and `AdaptiveSimulationResult::parameters` holds each draw’s parameter set, in draw order. A run without uncertainty tags every row `draw = 1` and returns no `parameters`. The R wrapper does not expose this in this release.

### What each draw changes

The parameter sets come from the sampler `simulate_with_uncertainty` uses: a multivariate normal on the fit’s covariance matrix (`UncertaintyMethod::Asymptotic`, the default), or the fit’s retained SIR resamples (`UncertaintyMethod::Sir`). FIX and held-at-bound parameters stay at their estimates.

| Stream | Across draws |
|----|----|
| Parameter draws | A stream of their own, rooted at the run seed. Asking for more draws leaves the earlier ones, and every row simulated under them, unchanged. |
| η | Each subject’s η stream is keyed by the draw, so each draw simulates new virtual patients. Draw 1 uses the standard normals the same seed gives without uncertainty, scaled by draw 1’s Ω. |
| κ, `Dv` assay | Keyed by subject, draw, sim and assay replicate (`rep`, see [Assay replicates](#assay-replicates)). Draw 1, rep 1 keeps the keys of a run without uncertainty. |
| Mixture class | Keyed by subject, draw and sim (never an assay replicate), under the draw’s mixing probabilities. |

So a draw at the point estimate reproduces the run without uncertainty, row for row. `simulate_with_uncertainty` differs here: it draws its parameter sets from the same stream as η, so its draw-1 rows change with the number of draws.

The draw loop is the outermost. Each draw’s κ, assay, σ and class follow that draw’s parameters. A failure in any draw stops the run, as a failure in any replicate does today: dropping a draw would bias the uncertainty distribution. Messages then name the draw as well as the replicate, `subject '7' (draw 3, sim 2): …`. Without uncertainty they keep `(sim 2)`. With assay replicates they add the rep, `(sim 2, rep 3)`.

### Dose knowledge under a drawn θ

A dose expression that reads only θ, covariates and individual parameters no random effect reaches is the prescriber’s rule. It is evaluated once, at the point estimate θ̂ the run is given, and gives the same plan in every draw: the run asks how that rule performs when the true θ is uncertain. An `oracle` subject reads its drawn values, and so the draw’s θ, in each replicate, as it reads its drawn η.

### What is refused

| Input | Outcome |
|----|----|
| `n_draws = 0` | `E_ADAPTIVE_OPTIONS`. Omit `with_uncertainty` to simulate at the point estimate. |
| `params` whose θ, Ω, Ω_IOV, σ or residual ρ differ from the fit’s | `E_ADAPTIVE_OPTIONS`, naming the first that differs. The draws centre on the fit’s estimate, so the run’s parameters must be that estimate. FIX flags, masks and bounds are not compared. |
| `Asymptotic` on a fit with no covariance matrix | `E_FIT_INPUT_MISSING`. The message points to `UncertaintyMethod::Sir` when the fit kept a SIR pool, and to a refit with `covariance_fallback = sir` and `sir_keep_samples = true` when it did not. The run never switches method by itself. |
| `Sir` on a fit with no SIR pool | `E_FIT_INPUT_MISSING`, as in `simulate_with_uncertainty`. |
| Supplied η (`with_etas`), under either `UnmatchedSubjects` policy | `E_SUPPLIED_ETAS`. Each supplied η was estimated at the fit’s θ, so pairing it with a drawn θ would not describe the same patient. \#2154 tracks drawing η from its posterior under each draw. |

There is no NONMEM run to compare with: NONMEM has no feedback dosing. The path is validated by the degenerate oracle (draws at the point estimate reproduce the run without uncertainty, bit for bit) and by a cross-check against `simulate_with_uncertainty` on the same draws under a fixed regimen (IPRED equal to the bit).

### Population summary and bands

`summarize_adaptive(&result, &AdaptiveSummaryOptions::default())` turns a run’s `metrics` and `decisions` rows into three tables ([\#946](https://github.com/FeRx-NLME/ferx-core/issues/946)). It only borrows the result, so it cannot change it, and the same run can be summarised again with other options.

| Table | One entry per | What it holds |
|----|----|----|
| `rows` | metric, statistic, draw | The statistic over that draw’s runs, `n_runs`, `n_missing` and its Monte Carlo SE `mc_se` |
| `bands` | metric, statistic | Quantiles of the per-draw statistic **across draws** |
| `prediction_intervals` | metric | Quantiles of the individual value **pooled over every run** |

The metrics are the `AdaptiveSubjectMetrics` fields, with `discontinued` as 1 or 0, and the latent signal of every monitored analyte at each `decision_idx`. `time_to_discontinuation` is left out: it is censored, and `discontinued` covers it. Every metric gets a `Mean` and a `Median`. `AdaptiveSummaryOptions::thresholds` adds a `FractionAtLeast(a)` row, e.g. `(PctReadingsInWindow, 0.8)` for the fraction of patients with at least 80 % of their decision readings in the window; there is none by default. The mean of `Discontinued` is the fraction discontinued.

Each metric, statistic and band status has a stable `label()`, the spelling ferx-r writes: the metric’s `metrics` column (`CUM_DOSE`, `PCT_READINGS_IN_WINDOW`, …, and `SIGNAL` for a signal, whose analyte and decision are its fields), and lower-case tokens such as `fraction_at_least` and `not_drawn`. `AdaptiveSummaryMetric::from_label` reads a scalar metric back from its label, and `AdaptiveSummaryMetric::SCALARS` lists them. The variance decomposition’s scope, layer and status have a `label()` too.

#### How runs are pooled

- A draw’s statistic is over all its runs, `n_sim × n_reps × subjects`, each run weighted the same: assay replicates only lengthen the run count. Supplied-η subjects (`with_etas`, without uncertainty) count like any other.
- A run that carries no value for a metric, such as `pct_readings_in_window` without a `target_window` or the signal at a decision after a `Stop`, is skipped and counted in `n_missing`, never imputed. A metric no run carries has `value = None`.
- Every statistic, `FractionAtLeast` included, is over the runs that carry the value (`n_runs − n_missing`). For the signal at a decision after some runs stopped, it is a statistic of the runs still going at that decision.
- A non-finite value makes every statistic, band and interval it enters `NaN`.

#### Monte Carlo standard error of a row

Each row’s `mc_se` says how far the statistic could move with another seed at the same `n_sim` ([\#3215](https://github.com/FeRx-NLME/ferx-core/issues/3215)). It is a delete-one jackknife over the draw’s sims. A sim is the independent replicate: each subject’s η and mixture class are drawn once per sim and shared by its `n_reps` replicates, so treating each run as independent would understate the error.

- `Mean` and `FractionAtLeast` rows get one. A `Median` row has `mc_se = None`: the delete-one jackknife is not consistent for a quantile.
- With `S` sims carrying the metric, read it with a t on `S − 1` degrees of freedom. At `n_sim = 5`, ±1.96 SE covers 88 %, as t₄ predicts.
- It is `None` with fewer than two such sims, which includes a row whose `value` is `None`. Otherwise it is `NaN` when the value is.
- It is the error of that draw’s statistic. Parameter uncertainty is the band’s.

Over 300 seeds on the contrast’s analytic fixture below, the SE was 0.96 to 1.07 of the empirical SD of `Mean` and `FractionAtLeast` rows from `n_sim = 5` to 200, and 0.99 to 1.02 of the analytic Monte Carlo SD of the mean. A jackknife over runs instead of sims gave 0.67 to 0.81 at `n_reps = 2`. For the median the jackknife’s own spread did not shrink as `n_sim` grew.

#### Band versus prediction interval

The **band** answers “how sure are we of the population outcome”: the quantiles across draws of, say, the fraction attaining target. It reflects parameter uncertainty only. The **prediction interval** answers “where does one patient fall”: it pools every run, so it holds between-patient and within-patient variability as well, and it is wider. The two are separate types and never share a table.

Quantiles are type 7 (R’s default), as in the VPC bands, at `AdaptiveSummaryOptions::probs` (default 0.05 / 0.5 / 0.95). A quantile at `p` is only reported once there are `⌈1 / min(p, 1 − p)⌉ − 1` values (19 for 5 % and 95 %, 1 for the median); below that it is `None`. A run with a single draw, which includes every run without uncertainty, has no band: its status is `NotDrawn`, not a zero-width band. Its rows and prediction intervals are still there. Per-trial quantities such as the probability of success are computed from `metrics` grouped by `(draw, sim)`.

The band is checked against a conditional oracle. With Ω fixed at 0 and a fixed regimen, every run of a draw is the same patient, so each draw’s statistic is a closed form of that draw’s θ. The band equals the type-7 quantiles of those closed forms to 1e-13.

### Variance decomposition

`decompose_adaptive(&result)` splits the variance of each outcome metric into the layers of randomness it comes from ([\#946](https://github.com/FeRx-NLME/ferx-core/issues/946)). For a metric `Y` of subject `i`:

    Var(Y | i) = Var_Θ E[Y|Θ]  +  E_Θ Var_η E[Y|Θ,η]  +  E_{Θ,η} Var_W(Y|Θ,η)
                 parameter        BSV                    within

Θ is the parameter draw, η the between-subject random effects (and the mixture class), and W the within-subject randomness: IOV κ and the `Dv` assay noise. Interactions go to the inner layer, so a Θ × η interaction counts as BSV. The metrics are the ones [`summarize_adaptive`](#population-summary-and-bands) reads, with the same rule for missing values.

`components` holds one row per metric, scope and layer. The scope is a subject or the `Population`. A population row averages that layer over the subjects. `BetweenRow`, the variance of the subject means (covariates and design), exists only at population scope. `Total` is `Var(Y | i)` for a subject, the sum of its layers. For the population it is the pooled variance, `mean_i Var(Y | i) + Var_i E[Y | i]`, which is the sum of the population lines unless some subject’s η was supplied (see below). Each estimate carries a Monte Carlo standard error (`mc_se`).

#### Assay replicates

The within layer can only be told apart from BSV if the same patient is run more than once. `AdaptiveSimulateOptions::n_reps = R` does that. Each subject’s η and mixture class are drawn once per `(draw, sim)`. κ and the assay noise are then redrawn `R` times, and the controller runs again on each. This costs `R` times the runs. `ledger`, `decisions` and `metrics` carry each row’s `rep`. `trajectories` holds rep 1 only, since its row type has no `rep` field. `R = 1`, the default, gives exactly the run without replicates, and rep 1 of any run is that run.

The metrics are scored on the latent signal ([Outcome metrics read the latent signal](#outcome-metrics-read-the-latent-signal)). So with a fixed regimen and no IOV the within layer is exactly 0: assay noise reaches an outcome only through the doses a controller reading a `Dv` monitor chooses.

#### What each layer needs

| Design | Outcome |
|----|----|
| `n_reps = 1` | Refused (`E_ADAPTIVE_OPTIONS`): within is confounded with BSV |
| `n_sim = 1` | Refused: BSV is confounded with the parameter layer |
| Uncertainty with `n_draws = 1` | Refused: one draw cannot estimate the parameter layer |
| No uncertainty | `Parameter` is `NotDrawn`, not 0 |
| Supplied η (`with_etas`) | That subject’s `Bsv` is `Supplied`, and its `Total` has no BSV. The population BSV averages the drawn subjects; within and `BetweenRow` average all of them. So the population `Total`, the pooled variance, is then less than the sum of the population lines. |
| A metric missing in a run | Skipped for that subject and counted in `skipped`, never imputed |

#### Estimator and standard error

The estimator is the balanced nested ANOVA over `D` draws × `S` sims × `R` reps: `(MS_D − MS_S)/(SR)`, `(MS_S − MS_E)/R` and `MS_E`. It is unbiased. A small layer can come out **negative**, and it is reported as it is, never cut to 0. Cutting it would bias the estimate upwards.

`mc_se` is a delete-one jackknife over draws, or over sims when there is one draw. On the analytic fixture below and on two 0/1 metrics, over 300 seeds, its mean was 0.90 to 1.08 of the empirical SD in all 30 cells (four designs, three layers). The normal-theory formula, `Var(MS) = 2 MS²/df`, gave 0.51 to 1.67: the metrics are skewed or discrete, so it is not used. `mc_se` is `None` when a delete-one replicate cannot form the layer (`Parameter` with two draws, `Bsv` with two sims and no uncertainty), and for the `Total` that includes it.

The parameter layer’s error is about `2/√D`: draws, not sims, buy its precision.

#### How it is checked

There is no NONMEM run: NONMEM has no feedback dosing. On a one-compartment model with log-normal θ, BSV and IOV on clearance and a fixed regimen, each layer is compared with its quadrature at the run’s own draws: parameter, BSV and within come out within 0.6 SD of the Monte Carlo error. IOV reaches the readings through [the record convention](#window-kappa), so that quadrature integrates three κ, not two. Two cases need no tolerance. With no IOV and an `Ipred` monitor, within is exactly 0. With Ω = 0 as well, BSV is exactly 0. Each is paired with a live case.

### Controller effect: a contrast against a reference regimen

The controller is a deterministic map from the random inputs to doses, so it has no variance layer of its own. Its effect is a **contrast** ([\#946](https://github.com/FeRx-NLME/ferx-core/issues/946)). You run the same model and population twice, with the same seed: once under the controller (the adaptive arm) and once under a reference regimen. Then you report each outcome summary for both arms and for their difference, adaptive − reference.

- `decompose_contrast(&adaptive, &reference, &labels)` returns the [variance decomposition](#variance-decomposition) of both arms and of the difference, per metric, scope and layer. It needs what `decompose_adaptive` needs (`n_reps ≥ 2`, `n_sim ≥ 2`).
- `summarize_contrast(&adaptive, &reference, &labels, &opts)` returns the [population summary](#population-summary-and-bands) of both arms and of the per-run differences: the mean effect per draw with its paired Monte Carlo SE (`mc_se`), its band across draws, and the prediction interval of one patient’s effect. It works on any design, including `n_reps = 1`.

Both return an `AdaptiveContrast { labels, adaptive, reference, difference }`. Each arm’s summary is exactly what that arm alone gives. `AdaptiveArmLabels` names both arms, and neither label may be empty: the reference is never implicit.

#### Worked example: how much variability does the controller remove?

``` rust
let opts = AdaptiveSimulateOptions { seed: Some(2026), n_reps: 2, ..Default::default() };
let tdm = simulate_adaptive_from_spec(&model, &pop, &params, 200, &spec, &opts)?;
let fixed = simulate_adaptive_from_spec(&model, &pop, &params, 200, &spec.fixed_reference(), &opts)?;
let labels = AdaptiveArmLabels::new("TDM rule", "start dose every due point");

let v = decompose_contrast(&tdm, &fixed, &labels)?;          // variance, per layer
let m = summarize_contrast(&tdm, &fixed, &labels, &Default::default())?;  // mean effect
```

In `v.difference` a negative `Bsv` row at population scope is between-patient variance the controller removed; divide it by the reference arm’s `Bsv` for the fraction. A positive `Within` row is variance it added by acting on noisy readings. `m.difference`’s `Mean` rows are the mean effect on each metric (on `PctReadingsInWindow`, the change in the fraction of readings in the window).

A threshold in the summary options applies to each summary’s own values. So on `m.difference` a `FractionAtLeast(a)` row is the fraction of runs whose **effect** is at least `a`, P(A − R ≥ a). The change in attainment, P(A ≥ a) − P(R ≥ a), is the `adaptive` row minus the `reference` row.

On the analytic fixture below (a proportional controller acting on a `Dv` reading against the fixed dose it starts from), the controller removed about 26 % of the BSV and of the parameter layer, and added a within layer the fixed regimen does not have (exactly 0 there). That pattern is typical: with `Ipred` monitors the controller compensates for patients, so BSV shrinks; with a `Dv` monitor, noise moves doses, so the within layer grows. The parameter layer is what the controller cannot see.

#### Common random numbers

The two runs share their random numbers when they have the same seed, parameters and decision grid. That holds whatever the controllers do. η is drawn once per `(draw, sim, subject)`, keyed by the subject’s ID, before the controller runs. κ and the assay noise are keyed by the decision’s grid index, so a `Stop`, a hold, an interval change or an extra dose shifts no other draw. The run records these inputs in `AdaptiveSimulationResult::manifest` (`seed`, `point_parameters`, `decision_times`). Both functions refuse (`E_ADAPTIVE_OPTIONS`) a pair that does not share them, and name the first difference:

| Difference | Why it breaks the pairing |
|----|----|
| A label is empty | The reference must be named |
| An arm has no seed | Its random numbers came from entropy |
| Different seeds | Every stream differs |
| Different parameters, draw count, or a draw’s values | Other η scales, other draws |
| Different decision grid | κ occasions and assay draws are keyed by grid index |
| Different `n_sim` or `n_reps` | The runs cannot be matched one to one |
| Different subject count or order | Subjects are paired by position |
| A supplied η in one arm only | One arm’s η is not drawn |

The model, the covariates, the base regimen in the data and the supplied η values (`with_etas`) are not recorded, so they cannot be checked. Pass the same ones to both runs.

#### The reference regimen

On the spec entry, `AdaptiveDosingSpec::fixed_reference()` returns the block with its rules removed. With no rule to fire, the controller gives its start dose at every due point. The schedule, monitor, route and metric bands are unchanged, so the grid matches by construction. “The start dose” is what the adaptive arm itself starts from:

| `start_dose` | The reference gives |
|----|----|
| A number | That number |
| A covariate expression ([dose expressions](#dose-expressions)) | Each subject’s own value |
| A θ-only expression, under parameter uncertainty | Its value at θ̂, the prescriber’s knowledge, as in the adaptive arm |
| With `dose_knowledge = oracle` | Its value at the draw’s θ |
| With `round_to` | The start dose placed on the dose grid |

A rule-free spec is allowed only in Rust. A `.ferx` block still needs a rule; a fixed regimen there belongs in the data’s dose records. The reference is not a fair one for a controller with a loading dose. On the programmatic entry, pass any fixed controller as the reference, with the same options.

#### Standard error and how it is checked

The arms share their outer units (draws, or sims with one draw), so the difference’s `mc_se` is a **paired** jackknife: the same unit is left out of both arms at once. Combining the arms’ own SEs as `√(se_A² + se_R²)` ignores their correlation. Over 300 seeds on the analytic fixture, the paired SE was 0.95 to 1.07 of the empirical SD of the difference, and the unpaired one 4.2 to 4.9. The summary difference’s `mc_se` is paired the same way, by sim: 0.99 to 1.09 of the empirical SD of the mean effect without parameter uncertainty, against 8.7 to 9.9 unpaired.

No NONMEM run exists for feedback dosing. Two cases need no tolerance: a controller contrasted with itself gives bit-identical runs and every difference exactly 0, and a fixed controller on the programmatic entry equals `fixed_reference()` on the spec entry bit for bit. The difference is then compared with quadrature at the run’s own draws, on a one-compartment model with log-normal θ and a controller `100 − 0.5 × reading`, whose layers have closed forms. Each layer agrees within the test’s tolerance of 4 SD of its Monte Carlo error (2.3 SD at the test’s seed).

## Verification (on by default)

Adaptive dosing is bookkeeping-heavy (event ordering, bioavailability/lag, segment carry-over). `simulate_adaptive()` runs a **frozen-schedule replay verifier** after every run (`verify = true`): it rebuilds a static subject from the realized dose ledger, re-integrates it through the trusted static engine, and checks the reactive trajectory against it. Because the reactive driver and the static engine are different code, agreement proves the driver applied every dose identically to the static engine. A divergence is a typed error that taints the result — never a silent wrong number.

Before any subject runs, a population in which one subject id names two subjects is refused with `E_DUPLICATE_SUBJECT_ID` (#3469). The data reader starts a new subject wherever `ID` changes, so IDs `1, 2, 1` are three subjects, and a run draws each subject’s assay noise, κ and mixture class, and matches supplied η, by id.

### The frozen-schedule replay

The replay reproduces the reactive driver’s *segment structure* — the driver restarts the integrator at every decision time (holds included), so the replay feeds those same decision times back in as no-op breaks. It builds the rest of that structure — a dose’s lag-shifted arrival, an infusion’s bioavailability-scaled end, a per-route absorption onset, and a `zero_order()` window’s **two** edges — through the *same* break-time builder the driver folds its pre-scheduled base regimen in with, rather than a second copy of the rule (#1188). That matters because a `zero_order()` window’s constant rate is only applied to a segment the window fully contains: a builder that failed to break at an edge would drop the rate for every segment straddling it, and the replay would then report a dose-bookkeeping mismatch that was its own artifact. One builder, so the two sides of the oracle cannot segment the timeline differently. Both engines then walk the same segments through the same integrator, so the comparison sits at the solver’s true round-off floor (a small multiple of its error control) rather than a wide held-decision slack. A real bookkeeping bug — a dropped dose, a wrong compartment, a dose’s bioavailability applied twice or differently from what the ledger records — moves a prediction by orders of magnitude more, so the tight check still catches it without ever false-positiving on a legitimate run.

The replay reads each controller dose’s bioavailability `F` from the ledger, so it cannot see an `F` that is wrong but recorded the same way it was applied. The check in [Each dose’s bioavailability](#each-doses-bioavailability) covers that.

### Re-derived snapshots

On the time-varying-covariate and IOV paths the driver and the replay share precomputed per-event / per-occasion PK snapshots, so replay agreement alone would only prove the two *consumed* them identically — not that the snapshots were built correctly. The verifier therefore also **independently re-derives** each snapshot (the per-occasion `kappa`, the per-decision PK at the decision’s covariate, the per-record PK) from the run’s primitives and bit-checks it against what the driver used, so a mis-resolved covariate or occasion fails loudly rather than being applied by both sides and slipping through unnoticed (#748). Which record a decision reads ([What a decision reads](#what-a-decision-reads)) is checked the same way: the verifier works it out again from the subject’s data rows with code of its own, and fails the run if the driver read a different row (#1599).

### Each dose’s bioavailability

The verifier re-derives every controller dose’s `F` from the PK its decision reads and compares it, to the bit, with the ledger’s `f_applied` (#947). The PK a decision reads is:

- with IOV, time-varying covariates or a `TIME`-dependent PK, the decision’s own PK: the covariate row in force, the decision’s `TIME`, and under IOV its window’s κ (#3482);
- otherwise, the t=0 baseline.

The check runs in the subject’s `[mixture]` class and with any supplied η. It also checks that each decision’s ledger rows number the doses its log entry reports. A mismatch fails the run and names the subject, the decision, the compartment and both values of `F`.

### Decision audit

The checks above verify what each dose did. The decision audit verifies that the block’s rules chose it (#947). A declarative controller’s state (the running dose, the level, the interval rung, the `confirm` streak, a `stop`) depends only on the subject’s dose plan and the signal values it read, and the decision log records each value the controller saw. So after every run the verifier replays the block’s rules on the logged values, from the subject’s own dose plan, with code of its own: first match, the `confirm` streak, level and interval saturation, `stop`, and points not yet due. It shares only the leaf steps with the controller (the rule comparison, the percentage step and the dose grid) and the driver’s test for a point being due. For each decision it compares, to the bit, its time against the block’s `at`, the outcome, the number of doses, each dose’s time, amount, compartment and rate, and the interval left in force. A mismatch fails the run and names the subject and the decision. Where a logged value differs from the replayed one, the message also names the field and both values.

The audit is exact because both sides take the same inputs through the same float operations, so a mismatch is a defect, never round-off. It runs with each subject’s own plan, under a `[mixture]` class and with supplied η.

What it cannot see:

- **A closure controller.** A controller passed to `simulate_adaptive()` has no rules to replay, so it is not audited. The other checks still run.
- **A wrong signal that was logged as used.** The audit replays the value the log records. If the engine computed the signal wrongly (a wrong readout, a wrong assay draw) and handed the controller the same wrong value it logged, the replay agrees. It sees a signal defect only where the controller’s input and the log differ, for example the controller reading the latent value while the log records the assay draw.
- **A defect in what both sides share.** The audit replays from the same dose plan the controller was built from, so a dose plan resolved wrongly (for example a wrong `2 * WT` bound) goes into both sides and passes. The same holds for a defect in a shared leaf step or in the due test.

## Validation

NONMEM has **no native feedback dosing**, so there is no equivalent NONMEM run to anchor against — the standard NONMEM comparison does not apply to this feature family. It is validated instead by:

- a **degenerate oracle** — at supplied η (`with_etas`), a controller that re-emits a fixed regimen reproduces a plain simulation of that regimen (`simulate_at_etas_diag`), bit-for-bit. A drawn η is not shared with `simulate()`: the adaptive run keys each subject’s η by its ID, so a subject’s η does not depend on which subjects run beside it or in what order;
- the **frozen-schedule replay** verifier above (an exact internal bookkeeping anchor);
- the **three-witnesses** check — a declarative `[adaptive_dosing]` block and a hand-written controller closure with the identical ladder realize the identical ledger, decision log, and trajectory, byte-for-byte (so the block compiles to exactly the engine the programmatic API exercises);
- a **closed-loop** check — a titration that starts below its target band drives the trough into the band and holds it there;
- for genuinely reactive behaviour, reproduction of external **mrgsolve** dynamic-dosing runs (the apples-to-apples external comparator, since mrgsolve does do feedback dosing) — one for each titration mode: the discrete `levels` ladder, in [The platelet-ladder anchor](#the-platelet-ladder-anchor), and continuous (percentage) titration plus the AUC-exposure metric, in [The vancomycin AUC-TDM anchor](#the-vancomycin-auc-tdm-anchor); and schedule adaptation (#945), in [The vancomycin interval-extension anchor](#the-vancomycin-interval-extension-anchor).

Schedule adaptation has one more internal oracle: a state-independent controller on a lengthened interval equals the static engine on the realized doses plus a zero-amount dose at every not-due grid point, bit for bit. The zero doses give the static engine the same segment breaks, and unlike the frozen replay this shares no code with the driver’s break builder.

### The platelet-ladder anchor

The `levels` ladder is cross-checked against **mrgsolve 1.7.2** on an oncology dose-modification scenario — a Friberg semi-mechanistic myelosuppression model (Friberg et al., *J Clin Oncol* 2002) driven by a 1-compartment IV drug. Circulating platelets are read at the start of each weekly cycle; the dose steps down a discrete ladder (100 → 75 → 50 → 25 mg) on thrombocytopenia, with a severe floor that stops treatment. ferx (RK45) and mrgsolve (LSODA) integrate the identical ODE system and an R loop mirrors the controller semantics exactly, so the two engines must reach the same decisions. Under the top dose the platelets fall, the controller de-escalates two levels (100 → 75 → 50 mg), and platelets recover and hold:

| Cycle | Platelet (×10⁹/L) | Dose (mg) | Action       |
|------:|------------------:|----------:|:-------------|
|     0 |             250.0 |       100 | start        |
|     1 |             169.6 |       100 | continue     |
|     2 |              94.3 |        75 | **decrease** |
|     3 |              98.7 |        50 | **decrease** |
|     4 |             151.3 |        50 | continue     |
|   5–9 |           158–179 |        50 | continue     |

ferx reproduces every dose **exactly** and every platelet value to \< 0.01 ×10⁹/L — a cross-solver difference ~3 × 10⁻⁵ relative, far below the ~25-unit margin from each decision to its rule threshold, so every dose decision is robust. The model is `examples/adaptive_platelet_ladder.ferx`; the mrgsolve model, R driver, and frozen output live in `tests/reference/platelet_mrgsolve/`, exercised on every PR by `tests/adaptive_platelet_anchor.rs`.

### The vancomycin AUC-TDM anchor

Continuous (percentage) titration **and** the `auc_target` exposure metric are cross-checked against **mrgsolve 2.0.1** on a vancomycin TDM scenario — a 1-compartment IV model dosed once daily by a 1-h infusion. At the start of each day the controller reads the pre-dose trough and titrates the dose ±25 % to hold the trough in `[10, 15]` mg/L (the control law), while the *reported* outcome is AUC₂₄ attainment against the guideline band `[400, 600]` mg·h/L — the real trough-vs-AUC vancomycin tension, where dosing follows a single timed level but efficacy is judged on the daily exposure. The empiric start is subtherapeutic, so the dose climbs (seven 25 % steps) and holds once the trough enters the band:

|  Day | Trough (mg/L) | Dose (mg) | AUC₂₄ (mg·h/L) | On AUC target |
|-----:|--------------:|----------:|---------------:|:-------------:|
|    0 |           0.0 |       625 |            108 |      no       |
|    4 |           6.2 |      1526 |            350 |      no       |
|    5 |           7.8 |      1907 |            438 |    **yes**    |
|    6 |           9.7 |      2384 |            548 |    **yes**    |
|    7 |          12.1 |      2384 |            581 |    **yes**    |
| 8–12 |     12.9–13.2 |      2384 |        592–596 |    **yes**    |

The anchor runs at a supplied η = 0, the typical-value patient mrgsolve simulates; the model’s `omega ~ 1e-10` would otherwise draw an η of order 1e-5 on CL and offset every trough one-sidedly. ferx then reproduces every dose **exactly** (the titration is exact `f64` arithmetic shared with the R loop), every trough to within 5e-9 mg/L, and the AUC-target attainment fraction (**8 of 13 daily windows**) exactly. The worst trough gap, 1.0e-9 mg/L, is the mrgsolve table’s own error: against the exact one-compartment closed form, ferx’s troughs sit on it and the frozen LSODA values carry the whole gap. ferx integrates the daily exposure by a 128-panel trapezoid per window while mrgsolve uses an AUC compartment; the two agree to within 2.8e-6 relative on every one of the 13 daily AUC₂₄ values (all of it the trapezoid’s own error), which the anchor asserts window by window, far inside the margin from each AUC₂₄ to the band edges, so the in/out classification — hence attainment — is identical. (The exact AUC accuracy is pinned separately by analytic unit tests against closed forms, including a bolus and a reset inside a window.) The model is `examples/adaptive_vanco_auc.ferx`; the mrgsolve model, R driver, and frozen output live in `tests/reference/vanco_mrgsolve/`, exercised on every PR by `tests/adaptive_vanco_anchor.rs`.

### The vancomycin interval-extension anchor

Schedule adaptation is cross-checked against **mrgsolve** on a 1-compartment IV vancomycin model with a fixed 1000 mg 1-h infusion and clearance scaled by a per-subject renal fraction. The review grid is every 12 h, and the controller moves the dosing interval on the ladder 12 / 24 / 36 / 48 h: at a due point it holds and lengthens above a trough of 25 mg/L, doses and lengthens above 14, doses and shortens below 9, and otherwise doses. The mrgsolve R loop applies the same due mask. Of the two subjects, one climbs to the top rung and holds there, and the other lengthens, shortens and lengthens again; both saturate at the bottom rung at the first decision. Every consulted trough is at least 0.13 mg/L from its nearest threshold, so the outcome (dosed / hold / not due) and the interval at every one of the 50 grid points match mrgsolve exactly, and the troughs agree within the cross-solver band. Each subject runs at a supplied η = 0, the typical-value patient mrgsolve simulates: the model’s `omega ~ 1e-10` would otherwise draw an η large enough to show as a one-sided trough drift. The kit lives in `tests/reference/vanco_interval_mrgsolve/`, exercised on every PR by `tests/adaptive_vanco_interval_anchor.rs`. The same controller written as an `[adaptive_dosing]` block (`intervals = [12, 24, 36, 48]`, `hold, lengthen`, `lengthen`, `shorten`) reproduces the programmatic run bit for bit: ledger, decision log and trajectories.

### The weight-based (mg/kg) vancomycin anchor

Dose expressions are cross-checked against **mrgsolve** on a 1-compartment IV vancomycin model whose clearance and volume both scale with weight (`examples/adaptive_vanco_mgkg.ferx`). One block doses every patient by weight: `start_dose = 15 * WT` and `dose_bounds = [0, min(30 * WT, 4000)]`, with ±25% steps on the second consecutive breach of a 15–25 mg/L trough band. The R loop computes each subject’s start dose and bounds from its own weight. The 50 kg patient starts at 750 mg and is capped at 30 mg/kg (1500 mg); the 150 kg patient starts at 2250 mg and is capped at 4000 mg, below its 30 mg/kg, so the `min` binds for that patient only and the two ledgers part again at t = 60 h. At the cap an increase is absorbed: the rule fires and the dose stays. Every dose matches mrgsolve exactly, and the troughs agree within the cross-solver band at a supplied η = 0. The kit lives in `tests/reference/vanco_mgkg_mrgsolve/`, exercised on every PR by `tests/adaptive_vanco_mgkg_anchor.rs`. Beside it, a constant expression (`25 * WT` at `WT = 40`) reproduces the literal block (`1000`) bit for bit, and a block whose rules never fire matches `predict()` on each subject’s frozen weight-based regimen.

### The rounded-dose vancomycin anchor

`round_to` is cross-checked against the same mrgsolve kit, in a second arm (`examples/adaptive_vanco_mgkg_rounded.ferx`, `expected_round_to.md`): the same model and rules with `round_to = 250` and `dose_bounds = [250, min(30 * WT, 4000)]`, on a 40 kg and an 80 kg patient. The R loop rounds with the same rule (nearest multiple, ties up, then clamp to the multiples inside the bounds, then carry). Between them the two patients exercise each part of it: the 40 kg start dose of 600 mg is given as 500 mg; a tie goes up (625 → 750 at 40 kg, 1875 → 2000 at 80 kg); the 30 mg/kg cap needs aligning (1200 → 1000, 2400 → 2250), where clamping before rounding would give a dose above the cap; and the 40 kg patient’s second step starts from the carried 750 mg and gives 1000 mg, where the unrounded 625 mg would give 750 mg. Every dose matches mrgsolve exactly, and the troughs agree within the same cross-solver band. Beside it, every shipped adaptive example runs bit-identically with and without this feature in the engine when `round_to` is absent, and a `round_to` whose grid already holds every dose the controller would set reproduces the run without it.

## Model time in a reactive run

### Decision times at a reset

Decision times are on the engine clock. A reset written after every earlier record runs at its written `TIME`, inside a running infusion or `ADDL` train too: it cuts the infusion and cancels the `ADDL` doses still due, as in NONMEM (#1609). A reset written at the `TIME` of the record before it also stays at that `TIME`, after the tied records, as in NONMEM: the data reader runs it 1e-10 h after that record, and every later row with it (#3470).

A decision at or after a tied reset’s written `TIME` moves with the rows after it. At the reset’s own `TIME` it runs after the reset, as an `EVID=4` row’s own dose does, so its dose survives the reset. With an observation at 18 followed by `EVID=3` at 18, a decision at 18 runs at the reset’s engine time, 18 + 1e-10, and a decision at 24 runs with the rows written at 24, so it reads their covariates. The ledger and decision log report each at its written time; the controller’s `t` is the engine time. Two neighbouring decision times that the move rounds onto one engine time are refused.

A reset whose `TIME` goes back (a restarting period) moves onto a new period with every later row, and no decision is mapped there or after it. A written decision time is ambiguous there, since that `TIME` exists in both periods, so write every decision from that period onward on the engine clock.

### Where a reactive run starts

A reactive run starts where `predict()` starts on the same realized schedule: at the subject’s **first record** (observation, PK-only row, base dose or reset) or at the controller’s first realized dose, whichever is earlier — NONMEM’s first-record convention. Before that origin the state is its `init(...)` value and does not evolve, so a decision placed earlier reads the `init` state. A dataset whose first record is at t = 6 is not integrated over a phantom `[0, 6]` window.

A dose the controller gives at such an earlier decision moves the origin to that decision. The `init(...)` value is still computed from the first *data* record’s covariates, because a controller dose has no row of its own. Running the same regimen through NONMEM, with the controller’s doses written as dose rows carrying the first record’s covariates, gives the same predictions (`nonmem_anchor/adaptive_prestart_decision`). The [verifier](#verification-on-by-default) starts its replay at the same origin. Up to \#2125 it refused a run whose first decision came before the first record without a dose there: it started integrating at that decision instead.

### Compartment on/off records

A reactive run honours `EVID=2` rows that turn a compartment off (`CMT=-N`) and back on (`CMT=N`), with the rules of [Compartment on/off](../data-format.llms.md#compartment-onoff-evid2-cmt-n) on the static path (#2753). Four points are specific to a controller:

- **A decision at the same time as an on/off row comes after it.** The monitors read the state the row leaves, and a dose decided there is a record after the row: it lands. This is the order of a reset and a decision, and the order the reader gives a dose row written after the off row. One exception follows file order: a row written *after* a dose row at the same `TIME` takes effect after that dose, and a decision reads before the doses at its time, so a decision there comes before the row. Its monitors read the amount, and a dose it gives into that compartment is wiped by the row. Write the row before the dose row, or give it its own `TIME`, to have the decision see it.
- **A controller dose into an off compartment turns it on** when it arrives, as a recorded dose does. A controller infusion running when an off row on its compartment arrives stops there and does not resume when the compartment comes back.
- **A monitor on an off compartment reads 0**, the amount held there. The static path refuses an observation row of an off compartment (`E_OBS_CMT_OFF`), but a monitor is not a data record. A `Dv` monitor there under a proportional error model reads a draw of σ = 1e-6 around 0, possibly negative. That σ is the floor the residual-error variance is held at to keep the likelihood finite, not a modelled assay error, so a controller should not treat the reading as an assay result.
- **`E_OBS_CMT_OFF` is checked on the data alone.** An observation row of a compartment that only a controller dose would turn back on is still refused. Write an `EVID=2` on row before it.

The [verifier](#verification-on-by-default) replays the rows on the realized schedule, and the window AUC of an `auc_target` integrates the held zero over an off interval.

### Dose clocks before the first dose

A `[odes]` RHS may read the dose clocks `TAD` (time since the last dose) and `TAFD` (time after the first dose) — a natural shape for a PD controller, where time since the last dose drives an effect compartment. Both are supported reactively and match `predict()` on the realized schedule.

They are anchored **at a dose**, which is the one thing a reactive run does not know in advance. Before the controller’s first dose — and with no pre-scheduled base regimen to anchor them — `TAD` and `TAFD` have no referent at all. Where the record *does* contain a dose, `predict()` fills that window by looking ahead to the first one, which is a peek a causal simulation has not earned: that dose has not been decided yet, and may never be. (On a record with no dose anywhere, `predict()` has no anchor either and returns `NaN` in that window too.)

So `simulate_adaptive()` **refuses the window with a typed error** rather than hand you an unanchored trajectory. The message names the segment, the spelling that is unanchored (`TAD` or `TAFD`), and the two fixes:

- give the subject a **pre-scheduled base regimen** — base dose times *are* known up front, so they anchor the window exactly as `predict()` does; or
- have the controller **dose at a decision at or before the subject’s first record**, so no segment is integrated before the first dose.

Neither fix helps a controller that *never* doses: such a run has no anchor at any point. A window whose clock read made the state non-finite is still refused, and the message says so. A window whose state stayed finite runs, since `predict()` on that record has no anchor either and takes the same branch.

The refusal covers the whole pre-dose window, not only the observations inside it: what an unanchored clock does to the derivative is integrated into the **state** — as a `NaN`, or as the wrong branch — so a read taken later, even after the first dose has landed, would inherit it.

#### How the check decides

It is gated on what the clock does, not on the text of your model. The check asks whether the right-hand side’s derivative over a pre-dose window depends on the missing anchor. It evaluates the `[odes]` right-hand side at 17 evenly spaced times across the window, once as the window ran and once with the clock anchored, and refuses only if some derivative differs. Nothing is re-solved. Which states it reads, and which anchor it uses, depend on how the window ended:

- **The state went non-finite.** The window is judged at once, so when the clock’s missing value is what made the state diverge, the refusal names the clock rather than the diverged state the next decision would see. The check reads the state the window started from and the one it ended at (each only when every compartment in it is finite) at every sample time, and anchors the clock at the window’s end. That is the earliest anchor a schedule can give.
- **The state stayed finite.** The window is held until the controller gives the run’s first dose, and is judged then, with the clock anchored at that dose. This is the anchor `predict()` gives the window on the realized schedule. The check reads the state the run actually had at each sample time, interpolated within the solver’s steps. The refusal arrives at that dose and names its time. If the controller never doses, nothing is judged.

That covers both ways a clock gets in:

- through **arithmetic**, as in `(1 + KT * TAD)`: the `NaN` reaches the state and the message says the segment “integrated to a non-finite state”;
- through a **comparison** — `if (TAD < 5)`, `min(TAD, 24)`, `min(TAD, 0)`: an ordering comparison against the unanchored clock is false, so the window silently takes one branch and the state stays finite, but the answer depends on which way the comparison fell. The message says the derivative changes when the clock is anchored.

A comparison that only switches for a *positive* clock — `if (TAD > 5)`, `max(TAD, 0)` — is not refused, and needs no refusal: the unanchored clock takes the same branch that every clock a schedule can give the window takes, so the run already matches `predict()`.

A `TAD` that appears in a branch the pre-dose window does not take, or only in a condition on an empty compartment (where every branch gives the same zero derivative), is left alone. So is a compartment that diverges for its own reasons on a model that merely mentions `TAD` somewhere — it is not refused, and not blamed on the clock. A RHS that reads only `TIME` / `T` is unaffected in every case, since that clock is the integration axis and is anchored everywhere.

Not being refused by this check is not the same as being accepted. A model whose *other* compartment has run away is caught elsewhere, and named for what it is:

- every prediction past the point where a state went non-finite is `NaN`, never a frozen last value;
- the solver warning says a state became non-finite, rather than blaming stiffness or the step budget;
- a decision taken on a non-finite state is refused, naming the compartments that diverged, before the controller sees it;
- the frozen-schedule replay verifier refuses to certify `NaN` predictions as agreement.

#### What the check cannot see

It samples, so a dependence confined between two of its 17 points can slip through. A comparison whose threshold lies within the solver’s tolerance of the interpolated state can come out either way.

A window whose state went non-finite is still judged with the clock anchored at the window’s end. If the state would have stayed finite only under a later anchor, the check does not see it: `if (TAD < -20 || TIME > 12)` guarding an otherwise divergent compartment, with the first dose at 36, diverges under the window-end anchor too. The run is then refused at the next decision for its diverged state, and the clock is not named, although `predict()` on the realized schedule stays finite. No number is returned either way. Such a window is also judged on its start state at every sample time (its end state is non-finite, so it is not evidence), so it can in principle be blamed on a pairing of state and time the run never reached. No known model shows that.

Two consequences of judging a finite window at the dose that came:

- the controller has already run on the decisions before that dose, which is harmless because the run then ends in an error;
- if the state diverges *between* such a window and the first dose, the decision on the diverged state is refused first, naming the state. Fix that, and the clock’s refusal follows.

The **frozen-schedule replay verifier**, on by default, remains the net for what the check misses, with two limits of its own: it fires only when an effect exceeds its tolerance band — `8 × ode_reltol`, and at least `1e-9`, relative — and the two engines it compares share the ODE solver, so it cannot see a failure in the solver itself.

## Current scope and limits

- **ODE models only** (the reactive driver runs on the ODE engine).
- **A non-empty decision schedule is required** — an empty `decision_times` never consults the controller, so it is rejected rather than run as a silent dose-free simulation.
- **Pre-scheduled base regimens are supported** (#702) — the base subject may carry a loading / maintenance regimen, including a steady-state (`SS=1`) dose and doses into lagged or built-in input-rate (transit / zero-order absorption) compartments, which the driver integrates and the controller augments at the decision schedule (the real TDM / MIPD workflow: start on a fixed regimen, then titrate on measured levels). Base doses flow through the same dose-resolution, break-timeline, and steady-state machinery as `predict()` / `simulate()`, and they appear in the controller’s dose `history`; the frozen-replay verifier rebuilds the base regimen alongside the realized ledger, so the pre-scheduled + reactive bookkeeping is checked bit-for-bit each run. The `auc_target` exposure metric likewise integrates the base doses, wherever they land, not just the controller’s, so `auc_target_attainment` is not biased low on a base-regimen run (constant-covariate; the `auc_target` caveat below still applies). A base dose that **shares a time with a decision is observed pre-dose** (the trough), symmetric with the controller’s own doses — the controller reads the level *before* the scheduled dose lands, then that dose is applied (#933); for a steady-state base dose the pre-dose readout is the steady-state trough. A base dose scheduled **past a controller `Stop` still lands** — the base regimen is the patient’s standing prescription, which the controller discontinues its *own* augmentation of but does not cancel. (Base doses into lagged / input-rate compartments are supported because they run the exact pre-resolved static machinery; *controller-issued* doses into those compartments are still rejected at injection: no TAD-anchor bookkeeping for a dose found mid-run.) *Scope:* supported on constant-covariate models, on **time-varying-covariate models** (since \#930), and on **IOV models** (since \#931), for a plain bolus / infusion base dose, whose bioavailability `F` is resolved from its own snapshot — the covariate active at, and (under IOV) the occasion κ of, the dose’s administration time (symmetric with a controller dose, whose `F` is fixed at injection) — and which is then integrated under the per-segment PK, matching independent mrgsolve loading-dose runs (renal-decline \#930, per-occasion κ \#931). An `ADDL`-implied dose takes both from the record that governs it, and is no record for what a decision reads (#2371, \#2528). A base regimen also **composes with system resets** (EVID=3/4), under constant covariates, time-varying covariates and IOV alike (#932): the reset zeros the state and turns off a base infusion opened before it, and an EVID=4 reset+dose row’s dose lands after its own reset — see *System resets* below. Still a typed error, never a silent mis-integration of a delivered dose: under a time-varying covariate or IOV, a steady-state, lagged, built-in input-rate, or modeled-`RATE` base dose (#930 / \#931: the frozen-replay engine does not reproduce their per-dose SS / lag / input-rate / rate bookkeeping).
- **Time-varying covariates are supported** — the driver recomputes PK per segment under the record that ends it (the end-of-interval convention of `predict()` / `simulate()`; every decision is a record, see [Every decision is a record](#decision-records)), so a covariate that changes over the horizon drives CL/V/KA, the monitored signal and every decision; the frozen-replay verifier validates the per-event bookkeeping. A model whose PK reads the `TIME` built-in is covered the same way, `auc_target` included (#943).
- **System resets (EVID=3) are supported** — the reactive driver zeros the compartments at each reset time (re-seeding any `init(state)=expr`) and turns off controller-issued infusions opened before the reset, exactly as `predict()` / `simulate()` do on the event-driven path; the frozen-replay verifier is reset-aware, so the reset is honored *and* checked each run. A reset also composes with a **pre-scheduled base regimen** (#932): it zeros the base regimen’s state and turns off a base infusion opened before it (the reset floor), and an **EVID=4** reset+dose row — which records both a reset and a dose — reaches the adaptive path as a base dose landing *after* its own reset (Reset \< Dose), matching `predict()`. Decision times are on the engine clock (see [Decision times at a reset](#decision-times-at-a-reset)). `auc_target` composes with resets (#943): the window that straddles a reset carries a node at the state the reset found and one at the state it left, so the drop integrates exactly.
- **Inter-occasion variability (IOV) is supported** — a fresh occasion `kappa` is drawn per **decision** (occasion `g` starts at decision `g`) and threaded through the per-event PK. A piece runs under the κ of the record or decision that ends it, see [Which κ a decision window runs under](#window-kappa). The frozen-replay verifier validates the per-occasion bookkeeping. A **pre-scheduled base regimen** (a loading dose) composes with IOV (#931): each base dose’s `F` resolves under the κ of the occasion active at its administration time — see *Pre-scheduled base regimens* above. It also composes with time-varying covariates — the composition (`CL = TVCL·(CRCL/100)·exp(η + κ)` under a declining covariate *and* a per-occasion κ) is cross-validated dose-for-dose against an independent **mrgsolve** run (`tests/reference/vanco_renal_iov_mrgsolve/`). `kappa` is drawn on a dedicated per-(subject, replicate) substream (disjoint from the η and assay streams), so a non-IOV run is unchanged and enabling a `Dv` monitor never shifts the draws. `auc_target` reads each segment under the κ it was integrated with (#943).
- **Deterministic ODE only** — a stochastic (`[diffusion]` / SDE) model is rejected (the reactive integrator carries no process noise).
- **Diagonal assay noise** — each `Dv` monitor draws independently; correlated cross-endpoint (`block_sigma`) assay noise is not in this release.
- **One monitored signal per block** — the declarative block titrates on a single `observe`; multiple named per-analyte monitors (already supported by the programmatic engine) are not in the declarative block.
- **Not in this release** — the imperative `[dose_control]` block (rejected with `E_UNKNOWN_BLOCK`), and PK + PD + safety model composition.
